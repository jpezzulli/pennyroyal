//! Mistral5 (tekken v15) chat prompt construction and output parsing for the
//! native Rust chat path.
//!
//! The prompt is built to a **token-id sequence** (not a rescanned string): text
//! runs are encoded raw by the tek tokenizer and structural tokens (`[INST]`,
//! `[SYSTEM_PROMPT]`, `[TOOL_CALLS]`, `[ARGS]`, `[MODEL_SETTINGS]`, …) are
//! spliced by construction. A user turn containing a literal `[/INST]` therefore
//! stays ordinary text instead of becoming a role delimiter — the failure mode a
//! render-then-retokenize design reintroduces.
//!
//! Output parsing covers the v15 `[THINK]…[/THINK]` reasoning span and the v15
//! `[TOOL_CALLS]<name>[ARGS]<json>` tool-call format (mistral-common
//! `InstructTokenizerV15` semantics; the dynamo `mistral` tool parser is the
//! older JSON-array form and does not match v15), for both unary and streamed
//! responses.
//!
//! Semantics are a port of `mistral_common.tokens.tokenizers.instruct`
//! (V15→V13→V7→V2), Apache-2.0/MIT (Mistral AI), verified against mistral-common
//! v1.13.0's `InstructTokenizerV13/V15` encoders.

use dynamo_parsers::{ToolChoice, ToolDefinition};
use serde_json::{Map, Value, json};

use crate::tokenizer_manager::tekken::{ctrl, special};
use crate::tokenizer_manager::tokenizer::TextTokenizer;

/// The tool-call start marker (`[TOOL_CALLS]`).
pub const TOOL_CALLS_OPEN: &str = "[TOOL_CALLS]";
/// The tool-call arguments marker (`[ARGS]`).
pub const ARGS_OPEN: &str = "[ARGS]";
/// Reasoning delimiters (`[THINK]` / `[/THINK]`).
pub const THINK_OPEN: &str = "[THINK]";
pub const THINK_CLOSE: &str = "[/THINK]";

/// Match by token ID, so typing the spelling of a control in prose or a
/// string argument never opens a tool call. The entire call is one tag,
/// with a separate name + [ARGS] + JSON alternative per selected function.
pub(super) fn tool_grammar(
    choice: &ToolChoice,
    tools: &[ToolDefinition],
    parallel: Option<bool>,
) -> Result<Option<String>, String> {
    let required = matches!(choice, ToolChoice::Required | ToolChoice::Named(_));
    if *choice == ToolChoice::None || (!required && !tools.iter().any(|t| t.strict == Some(true))) {
        return Ok(None);
    }
    let mut names = std::collections::HashSet::new();
    let mut alternatives = Vec::new();
    for tool in tools {
        if matches!(choice, ToolChoice::Named(name) if name != &tool.name) {
            continue;
        }
        if tool.name.is_empty()
            || tool.name.trim() != tool.name
            || tool.name.chars().any(char::is_control)
            || !names.insert(tool.name.as_str())
        {
            return Err("Constrained Mistral5 tools need distinct, nonempty names without control characters or surrounding whitespace.".into());
        }
        let schema = tool_arguments_schema(tool)?;
        alternatives.push(json!({"type":"sequence", "elements":[
            {"type":"const_string", "value":tool.name},
            {"type":"token", "token":special::ARGS},
            {"type":"json_schema", "json_schema":schema}
        ]}));
    }
    let calls = json!({
        "type":"token_triggered_tags",
        "trigger_tokens":[special::TOOL_CALLS],
        "tags":[{
            "type":"tag",
            "begin":{"type":"token", "token":special::TOOL_CALLS},
            "content":{"type":"or", "elements":alternatives},
            "end":""
        }],
        "at_least_one":required,
        "stop_after_first":parallel == Some(false)
    });
    // Required mode starts at the first call. Permit native reasoning before
    // it, including the implicit close at TOOL_CALLS understood by the splitter.
    // Auto already permits free text and reasoning before a call.
    let format = if required {
        let thought = json!({"type":"sequence", "elements":[
            {"type":"token", "token":special::BEGIN_THINK},
            {"type":"any_tokens", "exclude_tokens":[
                special::BEGIN_THINK, special::END_THINK, special::TOOL_CALLS, special::ARGS
            ]},
            {"type":"optional", "content":{"type":"token", "token":special::END_THINK}}
        ]});
        json!({"type":"sequence","elements":[{"type":"optional","content":thought},calls]})
    } else {
        calls
    };
    // Only this internal payload needs the native-control vocabulary.
    // The Python grammar backend consumes the marker before compilation.
    Ok(Some(
        json!({
            "type":"structural_tag", "format":format, "sglang_v15_tools":true
        })
        .to_string(),
    ))
}

// complete_arg only promotes JSON objects to executable calls. A grammar
// allowing any JSON value could satisfy a required call with a scalar.
fn tool_arguments_schema(tool: &ToolDefinition) -> Result<Value, String> {
    if tool.strict != Some(true) {
        return Ok(json!({"type":"object","additionalProperties":true}));
    }
    let Some(mut schema) = tool.parameters.clone() else {
        return Ok(json!({"type":"object","properties":{},"additionalProperties":false}));
    };
    // XGrammar 0.2.1 can follow a root union or reference instead of a
    // sibling type constraint. Only accept a direct object at the root.
    // Property schemas, including nested references, pass through intact.
    let direct = schema.is_object()
        && schema.get("type").is_none_or(|kind| kind == "object")
        && !["$ref", "anyOf", "oneOf", "allOf", "const", "enum"]
            .iter()
            .any(|key| schema.get(*key).is_some());
    if !direct {
        return Err("Strict Mistral5 tools require a direct object schema for their arguments. Put references and alternatives inside properties.".into());
    }
    schema["type"] = json!("object");
    Ok(schema)
}

/// A reasoning-effort tier the v15 model settings accept (`low | high | max`),
/// with the model default (`high`) and an explicit "off" (no settings block).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    Low,
    High,
    Max,
    None,
}

impl Effort {
    /// Map an OpenAI-style effort string onto a v15 tier. The v15 model settings
    /// accept exactly `none | low | high | max`; the OpenAI alias spellings
    /// (`minimal`/`medium`/`xhigh`) fold into the nearest tier, and **anything
    /// else is `None`** — the caller rejects it as a 400 instead of silently
    /// collapsing it (a silent default hid the numeric-effort bug review #5).
    pub fn from_request(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" => Some(Effort::None),
            "low" | "minimal" => Some(Effort::Low),
            "medium" | "high" => Some(Effort::High),
            "max" | "xhigh" => Some(Effort::Max),
            _ => None,
        }
    }

    /// Map the normalized numeric effort the shared request pipeline accepts
    /// (`[0.0, 0.99]`, `protocol.ReasoningEffortType`'s float arm) onto a tier:
    /// monotone thirds `low | high | max` (default high at the midpoint, no
    /// `none` — numeric zero is the *lowest* tier, not reasoning-off).
    pub fn from_normalized(value: f64) -> Option<Self> {
        if !value.is_finite() || !(0.0..=0.99).contains(&value) {
            return None;
        }
        Some(if value < 1.0 / 3.0 {
            Effort::Low
        } else if value < 2.0 / 3.0 {
            Effort::High
        } else {
            Effort::Max
        })
    }

    fn wire(self) -> &'static str {
        match self {
            Effort::Low => "low",
            Effort::High => "high",
            Effort::Max => "max",
            Effort::None => "none",
        }
    }
}

/// A tool call parsed from the model's v15 output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// The raw JSON arguments text, exactly as emitted (a `{}`-balanced value).
    pub arguments: String,
}

/// The role a message plays in the v15 prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
    /// Validated Responses context. Only the adapter can set this role.
    StandaloneContext,
}

/// A message prepared for rendering. `prefix` marks a generation-continuation
/// turn (no EOS). `tool_call_id` (tool role) pairs a result with the assistant
/// call it answers.
#[derive(Debug, Clone)]
pub struct Msg {
    pub role: Role,
    pub content: Option<String>,
    /// Ordered text and image/video slots for user/tool turns, or assistant
    /// reasoning and text. Each assistant message contributes reasoning before
    /// its text, and merging adjacent assistants preserves that interleaving.
    pub segments: Vec<Seg>,
    pub tool_calls: Vec<Call>,
    pub tool_call_id: Option<String>,
    pub prefix: bool,
}

/// One content segment (order preserved across merges).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Seg {
    /// Replayed as structural 34/35 around the ordinary BPE of the body.
    /// An EMPTY reasoning still renders the empty block (`[34, 35]`).
    Reasoning(String),
    Text(String),
    /// A validated image whose source travels separately in MmData.
    Image,
    /// A validated user clip; it emits the same structural IMG id as a still,
    /// with the parallel media kinds distinguishing it downstream.
    Video,
}

impl Seg {
    fn append_ids(
        &self,
        ids: &mut Vec<i32>,
        enc: &dyn TextTokenizer,
        trim_spaces: bool,
    ) -> Result<(), String> {
        match self {
            Seg::Reasoning(text) => {
                ids.push(special::BEGIN_THINK);
                ids.extend(raw(enc, text)?);
                ids.push(special::END_THINK);
            }
            Seg::Text(text) => {
                let text = if trim_spaces {
                    text.trim_end_matches(' ')
                } else {
                    text
                };
                ids.extend(raw(enc, text)?);
            }
            Seg::Image | Seg::Video => ids.push(special::IMG),
        }
        Ok(())
    }
}

/// One assistant tool call. The OpenAI `id` is dropped from the v15 encoding
/// (the model was not trained to restate it) but is what orders the following
/// `[TOOL_RESULTS]` blocks: the result blocks carry **no ids**, so
/// mistral-common pairs them with calls in assistant-call order — rendering
/// them in arrival order instead would silently mis-pair a history whose
/// replies came back reordered (review #3).
#[derive(Debug, Clone)]
pub struct Call {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

impl Msg {
    #[cfg(test)]
    fn new(role: Role, content: Option<String>) -> Self {
        let segments = match (role, &content) {
            (Role::Assistant | Role::User, Some(text)) => vec![Seg::Text(text.clone())],
            _ => vec![],
        };
        Self {
            role,
            content,
            segments,
            tool_calls: vec![],
            tool_call_id: None,
            prefix: false,
        }
    }
}

/// Parse normalized OpenAI messages into [`Msg`]s. The chat route validates
/// media sources before parsing; user/tool images and user videos create slots.
pub fn parse_messages(messages: &Value) -> Result<Vec<Msg>, String> {
    let rows = messages
        .as_array()
        .ok_or("chat messages must be an array")?;
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let role = match row.get("role").and_then(Value::as_str) {
            Some("system") | Some("developer") => Role::System,
            Some("user") => Role::User,
            Some("assistant") => Role::Assistant,
            Some("tool") => Role::Tool,
            Some(other) => return Err(format!("unsupported role `{other}` in Mistral5 template")),
            None => return Err("message without a role".into()),
        };
        let value = row.get("content");
        let (content, mut segments) = match role {
            Role::User => (None, user_segments(value)?),
            Role::Tool => {
                let segments = user_segments(value)?;
                let content = if segments
                    .iter()
                    .any(|segment| matches!(segment, Seg::Image | Seg::Video))
                {
                    None
                } else {
                    content_text(value)?
                };
                (content, segments)
            }
            _ => (content_text(value)?, Vec::new()),
        };
        let mut tool_calls = Vec::new();
        if let Some(calls) = row.get("tool_calls").and_then(Value::as_array) {
            for call in calls {
                let Some(function) = call.get("function") else {
                    continue;
                };
                let name = function
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let arguments = match function.get("arguments") {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => "{}".to_string(),
                };
                let id = call
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                tool_calls.push(Call {
                    id,
                    name,
                    arguments,
                });
            }
        }
        let tool_call_id = match role {
            Role::Tool => match row.get("tool_call_id") {
                // An EXPLICIT empty id is not an absent legacy field: it is a
                // keyed result that can pair with nothing (the reference
                // rejects it), so fail before generation instead of silently
                // falling through to the unkeyed path.
                Some(Value::String(id)) if id.is_empty() => {
                    return Err("tool message tool_call_id must not be empty".to_string());
                }
                Some(Value::String(id)) => Some(id.clone()),
                _ => None,
            },
            _ => None,
        };
        // `ChatCompletionRequest.from_openai` accepts either spelling of the
        // reasoning field; an assistant history WITH reasoning replays the
        // think block, not a silent drop — and an EXPLICIT EMPTY reasoning is
        // the empty block `[34, 35]`, so the empty string must survive.
        // normalize.py's content aggregation: EMPTY text strings drop out
        // (including the `content: ""` that rides a tool call), while an
        // explicit empty reasoning is a real (empty) ThinkChunk -> [34, 35].
        let content =
            content.filter(|text| !text.is_empty() || matches!(role, Role::Tool | Role::System));
        if role == Role::Assistant {
            if let Some(Value::String(text)) = row
                .get("reasoning_content")
                .or_else(|| row.get("reasoning"))
            {
                segments.push(Seg::Reasoning(text.clone()));
            }
            if let Some(text) = &content {
                segments.push(Seg::Text(text.clone()));
            }
        }
        out.push(Msg {
            role,
            content,
            segments,
            tool_calls,
            tool_call_id,
            prefix: false,
        });
    }
    Ok(same_role_merge(out))
}

/// mistral-common normalizes a request BEFORE encoding: adjacent same-role
/// text turns collapse into one turn, their texts joined with a blank line
/// (two consecutive users are ONE `[INST]a\n\nb[/INST]`, two assistants are
/// `a\n\nb</s>` — one EOS for the whole turn, also when the second message
/// only carries the tool call). Systems and tool results keep their own
/// blocks: v15 role semantics, not a chatml flatten.
fn same_role_merge(msgs: Vec<Msg>) -> Vec<Msg> {
    let mergeable = |role: Role| matches!(role, Role::User | Role::Assistant);
    let join = |a: &Option<String>, b: &Option<String>| match (a, b) {
        (Some(x), Some(y)) => Some(format!("{x}\n\n{y}")),
        (Some(_), None) => a.clone(),
        (None, Some(_)) => b.clone(),
        (None, None) => None,
    };
    let mut out: Vec<Msg> = Vec::with_capacity(msgs.len());
    for m in msgs {
        match out.last_mut() {
            Some(prev) if prev.role == m.role && mergeable(m.role) => {
                prev.content = join(&prev.content, &m.content);
                // User and assistant turns merge their chunk streams. The blank-line
                // joiner belongs only to a text|text boundary — and it is
                // folded into ONE text segment, because the reference joins
                // the strings before encoding (one BPE run, not two).
                let text_boundary = matches!(
                    (prev.segments.last(), m.segments.first()),
                    (Some(Seg::Text(_)), Some(Seg::Text(_)))
                );
                let mut incoming = m.segments.into_iter();
                if text_boundary
                    && let Some(Seg::Text(last)) = prev.segments.last_mut()
                    && let Some(Seg::Text(head)) = incoming.next()
                {
                    // ONE string before the BPE, not two runs glued at render
                    // time (the fixture's byte tokens can hide that
                    // difference; the reference model's cannot).
                    last.push_str("\n\n");
                    last.push_str(&head);
                }
                prev.segments.extend(incoming);
                prev.tool_calls.extend(m.tool_calls);
                // The turn's shape is decided by its LAST message (a trailing
                // prefix turn must not grow an EOS).
                prev.prefix = m.prefix;
            }
            _ => out.push(m),
        }
    }
    out
}

fn user_segments(value: Option<&Value>) -> Result<Vec<Seg>, String> {
    let Some(Value::Array(parts)) = value else {
        return Ok(content_text(value)?
            .filter(|text| !text.is_empty())
            .map(Seg::Text)
            .into_iter()
            .collect());
    };
    let mut segments = Vec::new();
    for part in parts {
        match part.get("type").and_then(Value::as_str) {
            Some("image_url") => segments.push(Seg::Image),
            Some("video_url") | Some("video") => segments.push(Seg::Video),
            _ => {
                let text = content_part_text(part)?;
                if text.is_empty() {
                    continue;
                }
                if let Some(Seg::Text(run)) = segments.last_mut() {
                    // Adjacent text within one message is one BPE run. A media
                    // segment ends that run; text after it starts a new one.
                    run.push_str(text);
                } else {
                    segments.push(Seg::Text(text.to_owned()));
                }
            }
        }
    }
    Ok(segments)
}

fn content_part_text(part: &Value) -> Result<&str, String> {
    match part.get("type").and_then(Value::as_str) {
        Some("text") | Some("input_text") | None => {
            Ok(part.get("text").and_then(Value::as_str).unwrap_or_default())
        }
        Some(other) => Err(format!(
            "{other} content is not supported by the Mistral5 template"
        )),
    }
}

fn content_text(value: Option<&Value>) -> Result<Option<String>, String> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                text.push_str(content_part_text(part)?);
            }
            Ok(Some(text))
        }
        Some(_) => Err("invalid message content".into()),
    }
}

/// Render the message list to the exact v15 token-id sequence (mistral-common
/// `InstructTokenizerV15`). `tools` is the request's `tools` array; it (with the
/// model-settings block) is prepended to the **first** user message, matching
/// `_message_position_to_encode_tools_settings = first`.
pub fn render_prompt_ids(
    messages: &[Msg],
    tools: Option<&Value>,
    effort: Effort,
    enc: &dyn TextTokenizer,
) -> Result<Vec<i32>, String> {
    render_prompt_ids_with_media_order(messages, tools, effort, enc).map(|(ids, _)| ids)
}

/// Render native IDs and the validated media-source indices in emission order.
/// Tool results are reordered by their calls, so their images must be reordered
/// with them rather than left in client arrival order.
pub fn render_prompt_ids_with_media_order(
    messages: &[Msg],
    tools: Option<&Value>,
    effort: Effort,
    enc: &dyn TextTokenizer,
) -> Result<(Vec<i32>, Vec<usize>), String> {
    // Mistral-common validates a tool result carries an id and a call carries a
    // name; the prompt is defined only for well-formed histories.
    let last_user = messages.iter().rposition(|m| m.role == Role::User);
    let mut media_indices = Vec::with_capacity(messages.len());
    let mut media_count = 0usize;
    for message in messages {
        let mut indices = Vec::new();
        for segment in &message.segments {
            if matches!(segment, Seg::Image | Seg::Video) {
                indices.push(media_count);
                media_count += 1;
            }
        }
        media_indices.push(indices);
    }
    let mut media_order = Vec::with_capacity(media_count);
    let mut ids: Vec<i32> = vec![special::BOS];
    let mut tools_json = tools
        .cloned()
        .and_then(normalize_tools)
        .filter(|v| v.as_array().is_some_and(|a| !a.is_empty()))
        .map(|v| compact_json(&v));
    let mut settings = settings_json(effort);
    let first_user = messages.iter().position(|m| m.role == Role::User);

    // (call id, emission slot, answered) for the CURRENT assistant turn: the
    // result blocks carry no ids, so the call order is the pairing key.
    let mut call_order: Vec<(String, u64, bool)> = Vec::new();
    let mut next_seq = 0u64;
    let mut i = 0usize;
    while i < messages.len() {
        let m = &messages[i];
        match m.role {
            Role::System => {
                // A user/system boundary ends the turn whose calls a result
                // may answer: a result from an older turn must not attach
                // (mistral-common rejects `tool` after `user` outright).
                call_order.clear();
                ids.push(special::BEGIN_SYSTEM);
                ids.extend(raw(enc, m.content.as_deref().unwrap_or(""))?);
                ids.push(special::END_SYSTEM);
            }
            Role::User => {
                call_order.clear();
                if Some(i) == first_user {
                    if let Some(json) = tools_json.take() {
                        ids.push(special::BEGIN_TOOLS);
                        ids.extend(raw(enc, &json)?);
                        ids.push(special::END_TOOLS);
                    }
                    if let Some(json) = settings.take() {
                        ids.push(special::BEGIN_MODEL_SETTINGS);
                        ids.extend(raw(enc, &json)?);
                        ids.push(special::END_MODEL_SETTINGS);
                    }
                }
                ids.push(special::BEGIN_INST);
                media_order.extend(media_indices[i].iter().copied());
                let mut segments = m.segments.as_slice();
                // mistral-common's force_img_first moves a single trailing
                // image ahead of a text-only prefix after normalization.
                // All other interleavings retain the order of their chunks.
                if matches!(segments, [Seg::Text(_), Seg::Image]) {
                    ids.push(special::IMG);
                    segments = &segments[..1];
                }
                for seg in segments {
                    seg.append_ids(&mut ids, enc, false)?;
                }
                ids.push(special::END_INST);
            }
            Role::Assistant => {
                // V13: reasoning (a ThinkChunk encodes first: structural
                // BEGIN/END_THINK around the ordinary BPE of the body — a
                // literal "[THINK]" in it is text, never re-scanned), then
                // content (trailing spaces stripped), then tool calls, then
                // EOS unless a prefix. Tool history is always encoded (V13
                // ignores the before-last-user skip that older versions applied).
                // Chunk-list vs plain-string content (normalize.py): once ANY
                // ThinkChunk is in play the turn's content is a chunk list and
                // EVERY text chunk encodes VERBATIM — including final trailing
                // ASCII spaces. Only a plain-string assistant turn (no
                // reasoning anywhere) is rstripped of ASCII spaces, once, at
                // its end.
                let verbatim = m
                    .segments
                    .iter()
                    .any(|seg| matches!(seg, Seg::Reasoning(_)));
                let last_text = m
                    .segments
                    .iter()
                    .rposition(|seg| matches!(seg, Seg::Text(_)));
                for (pos, seg) in m.segments.iter().enumerate() {
                    seg.append_ids(&mut ids, enc, !verbatim && Some(pos) == last_text)?;
                }
                if m.segments.is_empty()
                    && let Some(content) = &m.content
                {
                    ids.extend(raw(enc, content.trim_end_matches(' '))?);
                }
                call_order.clear();
                for call in &m.tool_calls {
                    ids.push(special::TOOL_CALLS);
                    ids.extend(raw(enc, &call.name)?);
                    ids.push(special::ARGS);
                    ids.extend(raw(enc, &normalize_arguments(&call.arguments))?);
                    call_order.push((call.id.clone(), next_seq, false));
                    next_seq += 1;
                }
                if !m.prefix {
                    ids.push(special::EOS);
                }
            }
            Role::Tool | Role::StandaloneContext => {
                let _ = last_user;
                // Only real results participate in pairing. Keep attached
                // context in its original slots, even among parallel results.
                let mut end = i + 1;
                while end < messages.len()
                    && matches!(messages[end].role, Role::Tool | Role::StandaloneContext)
                {
                    end += 1;
                }
                let run = &messages[i..end];
                let mut keyed: Vec<(u64, usize, usize, &Msg)> = Vec::with_capacity(run.len());
                let results = || run.iter().enumerate().filter(|(_, t)| t.role == Role::Tool);
                let all_unkeyed = results().all(|(_, t)| t.tool_call_id.is_none());
                if all_unkeyed {
                    // No ids anywhere (legacy clients): positional pairing,
                    // only when every result can claim a still-pending call.
                    let pending: Vec<u64> = call_order
                        .iter()
                        .filter(|(_, _, used)| !*used)
                        .map(|(_, seq, _)| *seq)
                        .collect();
                    for (pos, (offset, t)) in results().enumerate() {
                        // Pair with the earliest still-pending call; a result
                        // with nothing left to pair with keeps arrival order
                        // (a lone [TOOL_RESULTS] turn is its own group).
                        let seq = if pos < pending.len() {
                            pending[pos]
                        } else {
                            next_seq += 1;
                            next_seq
                        };
                        if let Some((_, _, used)) =
                            call_order.iter_mut().find(|(_, s, _)| *s == seq)
                        {
                            *used = true;
                        }
                        keyed.push((seq, pos, i + offset, t));
                    }
                } else {
                    for (pos, (offset, t)) in results().enumerate() {
                        let Some(id) = t.tool_call_id.as_deref() else {
                            // A run mixing keyed and unkeyed results cannot be
                            // ordered without guessing (review #3: reject the
                            // ambiguous history, never mis-render it).
                            return Err(
                                "tool results mixing tool_call_id and id-less messages are                                  ambiguous for Mistral5"
                                    .into(),
                            );
                        };
                        let hit = call_order.iter_mut().find(|(cid, _, _)| cid == id);
                        match hit {
                            Some(entry) if !entry.2 => {
                                entry.2 = true;
                                keyed.push((entry.1, pos, i + offset, t));
                            }
                            // The native validator rejects a `tool` message no
                            // assistant call answers (InvalidMessageStructure:
                            // unexpected role 'tool' after 'user'), so a keyed
                            // orphan is a 400 BEFORE generation — never a
                            // silently reordered guess (review #2 restores the
                            // r5 rejection; no trimmed-history policy).
                            _ => {
                                return Err(format!(
                                    "tool result references unknown or already-answered tool_call_id `{id}`"
                                ));
                            }
                        }
                    }
                }
                keyed.sort_by_key(|(seq, pos, _, _)| (*seq, *pos));
                let mut ordered = keyed.into_iter();
                for (offset, slot) in run.iter().enumerate() {
                    let (t, message_index) = if slot.role == Role::StandaloneContext {
                        (slot, i + offset)
                    } else {
                        let (_, _, message_index, t) =
                            ordered.next().expect("one paired result per tool slot");
                        (t, message_index)
                    };
                    media_order.extend(media_indices[message_index].iter().copied());
                    ids.push(special::BEGIN_TOOL_RESULTS);
                    if t.segments.is_empty() {
                        ids.extend(raw(enc, t.content.as_deref().unwrap_or(""))?);
                    } else {
                        for segment in &t.segments {
                            segment.append_ids(&mut ids, enc, false)?;
                        }
                    }
                    ids.push(special::END_TOOL_RESULTS);
                }
                i = end;
                continue;
            }
        }
        i += 1;
    }
    Ok((ids, media_order))
}

/// Encode raw text to tekken BPE ids via the loaded tokenizer. A tool/model
/// settings JSON or a name with no `[`-prefix meaning is still ordinary text.
fn raw(enc: &dyn TextTokenizer, text: &str) -> Result<Vec<i32>, String> {
    if text.is_empty() {
        return Ok(Vec::new());
    }
    enc.encode(text).map_err(|e| e.to_string())
}

fn settings_json(effort: Effort) -> Option<String> {
    if effort == Effort::None {
        return None;
    }
    // Only reasoning_effort is emitted; a response-format json_schema is folded
    // in by the caller out of scope here (see module docs). Top-level keys are
    // sorted so the bytes are stable regardless of insertion order.
    Some(format!("{{\"reasoning_effort\": \"{}\"}}", effort.wire()))
}

/// Re-shape the OpenAI `tools` array to mistral-common's tool dump for the
/// prompt: each becomes `{"type": "function", "function": {"name", "description",
/// "parameters"}}` — `strict` dropped, `description` default `""`, `parameters`
/// default `{}` — in that fixed key order (the bytes the model was trained on).
fn normalize_tools(tools: Value) -> Option<Value> {
    let array = tools.as_array()?;
    let mut out = Vec::with_capacity(array.len());
    for tool in array {
        let function = tool
            .get("function")
            .or(tool.get("parameters").map(|_| tool))?;
        let mut f = Map::new();
        f.insert(
            "name".into(),
            function
                .get("name")
                .cloned()
                .unwrap_or(Value::String(String::new())),
        );
        f.insert(
            "description".into(),
            function
                .get("description")
                .cloned()
                .unwrap_or(Value::String(String::new())),
        );
        f.insert(
            "parameters".into(),
            function
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| Value::Object(Map::new())),
        );
        let mut wrapper = Map::new();
        wrapper.insert("type".into(), Value::String("function".into()));
        wrapper.insert("function".into(), Value::Object(f));
        out.push(Value::Object(wrapper));
    }
    Some(Value::Array(out))
}

/// Reparse + re-serialize a tool-call `arguments` value so the prompt bytes
/// match the training format (`_parse_json_content` then `json.dumps`); a
/// non-JSON argument is emitted verbatim.
fn normalize_arguments(args: &str) -> String {
    match serde_json::from_str::<Value>(args) {
        Ok(v) => compact_json(&v),
        Err(_) => args.to_string(),
    }
}

/// Serialize like Python's `json.dumps`: `", "`/`": "` separators and
/// non-ASCII preserved (`ensure_ascii=False`).
pub(crate) fn compact_json(value: &Value) -> String {
    fn esc(s: &str, o: &mut String) {
        for c in s.chars() {
            match c {
                '"' => o.push_str("\\\""),
                '\\' => o.push_str("\\\\"),
                '\n' => o.push_str("\\n"),
                '\r' => o.push_str("\\r"),
                '\t' => o.push_str("\\t"),
                c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
                c => o.push(c),
            }
        }
    }
    fn w(o: &mut String, v: &Value) {
        match v {
            Value::Null => o.push_str("null"),
            Value::Bool(b) => o.push_str(if *b { "true" } else { "false" }),
            Value::Number(n) => o.push_str(&n.to_string()),
            Value::String(s) => {
                o.push('"');
                esc(s, o);
                o.push('"');
            }
            Value::Array(a) => {
                o.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        o.push_str(", ");
                    }
                    w(o, x);
                }
                o.push(']');
            }
            Value::Object(map) => {
                o.push('{');
                for (i, (k, x)) in map.iter().enumerate() {
                    if i > 0 {
                        o.push_str(", ");
                    }
                    o.push('"');
                    esc(k, o);
                    o.push_str("\": ");
                    w(o, x);
                }
                o.push('}');
            }
        }
    }
    let mut s = String::new();
    w(&mut s, value);
    s
}

// ---------------------------------------------------------------------------
// Unary output: v15 tool-call extraction. (Reasoning is split by the streaming
// `Mistral5Splitter` wired in `reasoning.rs`, for both unary and streamed.)
// ---------------------------------------------------------------------------
/// Extract v15 tool calls from a completed **control-marked** generation (the
/// detokenizer's `ctrl` stream: ESC+T / ESC+A are the structural delimiters, ESC
/// ESC an escaped introducer). Returns `(content_without_calls, calls)`;
/// `parallel_tool_calls=false` releases every call after the first as literal
/// content (the same rule the streaming path applies — both drive one
/// [`StreamToolParser`]). A truncated or non-object-argument call is not
/// executable and comes back as content. `allowed` restricts which advertised
/// names execute; an unadvertised name cannot be executed and re-enters content
/// verbatim.
pub fn parse_output(
    text: &str,
    parallel_tool_calls: bool,
    allowed: Option<&[String]>,
) -> (String, Vec<ToolCall>) {
    let mut parser = StreamToolParser::new(allowed.map(<[String]>::to_vec), parallel_tool_calls);
    let (mut content, mut calls) = parser.feed(text);
    let (tail, more) = parser.finish();
    content.push_str(&tail);
    calls.extend(more);
    (
        content,
        calls
            .into_iter()
            .map(|c| ToolCall {
                id: c.id,
                name: c.name,
                arguments: c.arguments,
            })
            .collect(),
    )
}

/// A tool-call fragment the streaming parser completed in one step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallDelta {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Streaming (per-choice) v15 tool-call parser over the detokenizer's
/// control-marked stream. A call *executable* requires all of:
/// a non-empty name; a name listed in `allowed` (the advertised tools — a name
/// the client never offered cannot run); and a **complete JSON object**
/// argument (assistant history replay requires `function.arguments` to re-parse
/// as an object, so `[]`, `null`, scalars, and values truncated at EOS are
/// released as content instead). With `parallel = false` only the first
/// executable call runs; later well-formed calls are released as their literal
/// `[TOOL_CALLS]<name>[ARGS]<json>` text — identical on the unary and streamed
/// paths because both feed this one machine. A marker split across frames is
/// held (one introducer char); it never leaks, and it never re-groups into a
/// control boundary out of ordinary text (literals arrive as `[TOOL_CALLS]`
/// *text*, which has no introducer).
pub struct StreamToolParser {
    allowed: Option<Vec<String>>,
    parallel: bool,
    state: ParseState,
    name: String,
    args: String,
    // Incremental JSON boundary scan of `args` (review #4): re-deserializing
    // the whole buffer after EVERY character made a long `write_file` argument
    // quadratic on the HTTP worker. The scanner tracks containers, strings
    // (with escapes) and primitives in one pass; the completed value is
    // deserialized EXACTLY ONCE to validate.
    scan_started: bool,
    arg_depth: i32,
    arg_in_str: bool,
    arg_esc: bool,
    arg_primitive: bool,
    /// The first character ruled out any valid JSON value: never completes
    /// (the raw span is released as literal content at the call's end).
    arg_invalid: bool,
    /// A trailing introducer held for the next frame's marker byte.
    esc: bool,
    emitted: usize,
}

#[derive(PartialEq, Eq)]
enum ParseState {
    Text,
    Name,
    Args,
}

impl StreamToolParser {
    pub fn new(allowed: Option<Vec<String>>, parallel: bool) -> Self {
        Self {
            allowed,
            parallel,
            state: ParseState::Text,
            name: String::new(),
            args: String::new(),
            scan_started: false,
            arg_depth: 0,
            arg_in_str: false,
            arg_esc: false,
            arg_primitive: false,
            arg_invalid: false,
            esc: false,
            emitted: 0,
        }
    }

    /// Feed one content delta. Returns `(content_delta, completed_calls)`.
    pub fn feed(&mut self, delta: &str) -> (String, Vec<ToolCallDelta>) {
        let mut out = (String::new(), Vec::new());
        for c in delta.chars() {
            if self.esc {
                self.esc = false;
                self.marker(c, &mut out);
                continue;
            }
            if c == ctrl::ESC {
                self.esc = true;
                continue;
            }
            self.text_char(c, &mut out);
        }
        out
    }

    /// End of stream: release held bytes. A call that never completed is not
    /// executable and returns as content (a truncated call ≠ a tool call).
    pub fn finish(&mut self) -> (String, Vec<ToolCallDelta>) {
        let mut out = (String::new(), Vec::new());
        if self.esc {
            // Defensive: the encoder never leaves a dangling introducer.
            self.esc = false;
            self.text_char(ctrl::ESC, &mut out);
        }
        if self.state == ParseState::Args
            && self.arg_primitive
            && !self.arg_invalid
            && self.scan_started
        {
            let end = self.args.len();
            self.complete_arg(end, &mut out);
        } else if self.state != ParseState::Text {
            self.truncate_call(&mut out);
        }
        out
    }

    fn text_char(&mut self, c: char, out: &mut (String, Vec<ToolCallDelta>)) {
        match self.state {
            ParseState::Text => out.0.push(c),
            ParseState::Name => self.name.push(c),
            ParseState::Args => self.arg_char(c, out),
        }
    }

    fn marker(&mut self, m: char, out: &mut (String, Vec<ToolCallDelta>)) {
        match m {
            ctrl::TOOL_CALLS => {
                if self.state != ParseState::Text {
                    // A call opened before the previous one completed: the
                    // earlier fragment is truncated, hence content.
                    self.truncate_call(out);
                }
                self.state = ParseState::Name;
                self.name.clear();
            }
            ctrl::ARGS => match self.state {
                ParseState::Name => {
                    self.state = ParseState::Args;
                    self.reset_args();
                }
                // A stray [ARGS] outside/inside a call is ordinary text.
                ParseState::Text => out.0.push_str(ARGS_OPEN),
                ParseState::Args => {
                    for ch in ARGS_OPEN.chars() {
                        self.arg_char(ch, out);
                    }
                }
            },
            // Reasoning delimiters belong to the reasoning stage; if one is
            // seen here it was unmatched content — release its literal text.
            ctrl::THINK => self.text_run(THINK_OPEN, out),
            ctrl::END_THINK => self.text_run(THINK_CLOSE, out),
            ctrl::ESC => self.text_run(&ctrl::ESC.to_string(), out),
            other => {
                // Defensive: unknown two-char sequence — visible verbatim.
                self.text_run(&format!("\u{E000}{other}"), out);
            }
        }
    }

    /// Push literal text into whatever channel is currently open.
    fn text_run(&mut self, lit: &str, out: &mut (String, Vec<ToolCallDelta>)) {
        match self.state {
            ParseState::Text => out.0.push_str(lit),
            ParseState::Name => self.name.push_str(lit),
            ParseState::Args => {
                for ch in lit.chars() {
                    self.arg_char(ch, out);
                }
            }
        }
    }

    /// One character of the arguments span, tracked incrementally.
    fn arg_char(&mut self, c: char, out: &mut (String, Vec<ToolCallDelta>)) {
        if self.arg_invalid {
            self.args.push(c);
            return;
        }
        if !self.scan_started {
            self.args.push(c);
            if c.is_whitespace() {
                return;
            }
            self.scan_started = true;
            match c {
                '{' | '[' => self.arg_depth = 1,
                '"' => self.arg_in_str = true,
                'n' | 't' | 'f' | '-' | '0'..='9' => self.arg_primitive = true,
                _ => self.arg_invalid = true,
            }
            return;
        }
        if self.arg_primitive {
            self.args.push(c);
            // A primitive ends at the first character that cannot continue
            // it (primitives never execute, so this always literalizes).
            // Everything from that character on is ALREADY decoded literal
            // text — a real control marker is intercepted by `marker` before
            // it ever reaches the argument buffer, and a model-text
            // introducer arrived unfolded (ESC ESC -> ESC). Re-feeding it
            // through `feed` would reinterpret a text U+E000 + 'T' as a fresh
            // call (review #3); it is emitted verbatim instead.
            if !matches!(c, 'a'..='z' | '0'..='9' | '+' | '-' | '.' | 'E') {
                let end = self.args.len() - c.len_utf8();
                let value = self.args[..end].to_string();
                let rest = self.args[end..].to_string();
                // The literal fallback reproduces the model's bytes: the
                // function name goes back UNMODIFIED (never a trimmed copy —
                // review 8 #2; only executable calls carry the trimmed name).
                let name = std::mem::take(&mut self.name);
                self.reset_args();
                self.state = ParseState::Text;
                out.0.push_str(TOOL_CALLS_OPEN);
                out.0.push_str(&name);
                out.0.push_str(ARGS_OPEN);
                out.0.push_str(&value);
                out.0.push_str(&rest);
            }
            return;
        }
        self.args.push(c);
        if self.arg_in_str {
            if self.arg_esc {
                self.arg_esc = false;
            } else if c == '\\' {
                self.arg_esc = true;
            } else if c == '"' {
                self.arg_in_str = false;
                if self.arg_depth == 0 {
                    let end = self.args.len();
                    self.complete_arg(end, out);
                }
            }
            return;
        }
        match c {
            '{' | '[' => self.arg_depth += 1,
            '}' | ']' => {
                self.arg_depth -= 1;
                if self.arg_depth <= 0 {
                    let end = self.args.len();
                    self.complete_arg(end, out);
                }
            }
            '"' => self.arg_in_str = true,
            _ => {}
        }
    }

    /// Clear the argument buffer and every scanner flag (a call's args start
    /// fresh, and a truncated/literalized call forgets its partial scan).
    fn reset_args(&mut self) {
        self.args.clear();
        self.scan_started = false;
        self.arg_depth = 0;
        self.arg_in_str = false;
        self.arg_esc = false;
        self.arg_primitive = false;
        self.arg_invalid = false;
    }

    /// The scanner saw a complete candidate value ending at byte `end` of the
    /// argument buffer (a primitive's terminator is already in the buffer and
    /// re-enters as `rest`). Deserialize EXACTLY ONCE to validate, then decide
    /// the call. Only a JSON OBJECT can execute; anything else — including
    /// syntactically closed but invalid JSON — is literal content, byte-exact.
    fn complete_arg(&mut self, end: usize, out: &mut (String, Vec<ToolCallDelta>)) {
        let value = self.args[..end].to_string();
        let rest = self.args[end..].to_string();
        self.reset_args();
        self.state = ParseState::Text;
        // Matching (allowed list, empty-name, the emitted call) uses the
        // trimmed name; the literal fallback must carry the model's RAW bytes.
        let raw_name = std::mem::take(&mut self.name);
        let name = raw_name.trim().to_string();
        let is_object = matches!(serde_json::from_str::<Value>(&value), Ok(Value::Object(_)));
        let advertised = self
            .allowed
            .as_ref()
            .is_none_or(|names| names.contains(&name));
        let executable =
            is_object && !name.is_empty() && advertised && (self.parallel || self.emitted == 0);
        if executable {
            out.1.push(ToolCallDelta {
                index: self.emitted,
                id: format!("call_{}", uuid::Uuid::new_v4().simple()),
                name,
                arguments: value,
            });
            self.emitted += 1;
        } else {
            // Not executable: the model's own literal call text is content.
            out.0.push_str(TOOL_CALLS_OPEN);
            out.0.push_str(&raw_name);
            out.0.push_str(ARGS_OPEN);
            out.0.push_str(&value);
        }
        let (rest_content, rest_calls) = self.feed(&rest);
        out.0.push_str(&rest_content);
        out.1.extend(rest_calls);
    }

    /// A call whose arguments never formed a complete JSON value: content, with
    /// the fragments released as the literal v15 call text.
    fn truncate_call(&mut self, out: &mut (String, Vec<ToolCallDelta>)) {
        out.0.push_str(TOOL_CALLS_OPEN);
        out.0.push_str(&self.name);
        if self.state == ParseState::Args {
            out.0.push_str(ARGS_OPEN);
            out.0.push_str(&self.args);
        }
        self.name.clear();
        self.reset_args();
        self.state = ParseState::Text;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer_manager::tekken::Tekkenizer;

    fn tek() -> Tekkenizer {
        Tekkenizer::from_json(include_str!("../../tokenizer_manager/tekken_fixture.json")).unwrap()
    }

    /// Structural specials land at their fixed ids and the user text between the
    /// delimiters is contiguous raw BPE — never re-split on a `[/INST]` that
    /// happens to occur inside user content.
    #[test]
    fn literal_role_delimiter_in_text_is_ordinary() {
        let t = tek();
        // A user turn whose text contains the literal [/INST] substring.
        let ids = render_prompt_ids(
            &[Msg::new(Role::User, Some("abc[/INST]".into()))],
            None,
            Effort::None,
            &t,
        )
        .unwrap();
        let expected_text = t.encode_text("abc[/INST]");
        assert_eq!(ids[0], special::BOS);
        assert_eq!(ids[1], special::BEGIN_INST);
        assert_eq!(
            &ids[2..ids.len() - 1],
            &expected_text[..],
            "literal [/INST] must stay ordinary text, not split into END_INST"
        );
        assert_eq!(*ids.last().unwrap(), special::END_INST);
        // The whole prompt is exactly one role-delimited turn: END_INST appears
        // once, as the last id, never in the middle (a rescan would inject it).
        assert_eq!(ids.iter().filter(|&&id| id == special::END_INST).count(), 1);
    }

    #[test]
    fn user_image_chunks_follow_native_turn_normalization() {
        use serde_json::json;

        let t = tek();
        let image =
            json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}});
        let he = json!({"type": "text", "text": "he"});
        let empty = json!({"type": "text", "text": ""});
        let llo = json!({"type": "text", "text": "llo"});
        let cases = [
            (
                json!([{"role": "user", "content": [he, empty, llo, image]}]),
                vec![Seg::Text("hello".into()), Seg::Image],
                [vec![special::IMG], t.encode_text("hello")].concat(),
            ),
            (
                json!([
                    {"role": "user", "content": [he, image]},
                    {"role": "user", "content": "llo"}
                ]),
                vec![Seg::Text("he".into()), Seg::Image, Seg::Text("llo".into())],
                [
                    t.encode_text("he"),
                    vec![special::IMG],
                    t.encode_text("llo"),
                ]
                .concat(),
            ),
            (
                json!([
                    {"role": "user", "content": [he, llo]},
                    {"role": "user", "content": [empty]},
                    {"role": "user", "content": "there"}
                ]),
                vec![Seg::Text("hello\n\nthere".into())],
                t.encode_text("hello\n\nthere"),
            ),
        ];
        for (rows, segments, content_ids) in cases {
            let msgs = parse_messages(&rows).unwrap();
            assert_eq!(msgs.len(), 1, "adjacent user messages form one turn");
            assert_eq!(msgs[0].segments, segments);
            let mut expected = vec![special::BOS, special::BEGIN_INST];
            expected.extend(content_ids);
            expected.push(special::END_INST);
            assert_eq!(
                render_prompt_ids(&msgs, None, Effort::None, &t).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn renders_default_effort_and_single_turn() {
        let t = tek();
        let ids = render_prompt_ids(
            &[Msg::new(Role::User, Some("hi".into()))],
            None,
            Effort::High,
            &t,
        )
        .unwrap();
        // <s>[MODEL_SETTINGS]{...}[/MODEL_SETTINGS][INST]hi[/INST]
        assert_eq!(ids[0], special::BOS);
        assert_eq!(ids[1], special::BEGIN_MODEL_SETTINGS);
        assert_eq!(*ids.last().unwrap(), special::END_INST);
        assert!(ids.contains(&special::END_MODEL_SETTINGS));
        assert_eq!(
            ids.iter().filter(|&&id| id == special::BEGIN_INST).count(),
            1
        );
    }

    #[test]
    fn system_and_tools_and_multiturn_layout() {
        let t = tek();
        let tools = serde_json::json!([{"type":"function","function":{"name":"tool1","description":"1","parameters":{}}}]);
        let msgs = vec![
            Msg::new(Role::System, Some("SYSTEM".into())),
            Msg::new(Role::User, Some("a".into())),
            Msg::new(Role::Assistant, Some("b".into())),
            Msg::new(Role::User, Some("c".into())),
        ];
        let ids = render_prompt_ids(&msgs, Some(&tools), Effort::High, &t).unwrap();
        // Order: BOS, SYSTEM.., TOOLS.., SETTINGS.., INST a /INST, b EOS, INST c /INST
        assert_eq!(ids[0], special::BOS);
        assert_eq!(ids[1], special::BEGIN_SYSTEM);
        let sys_end = ids
            .iter()
            .position(|&id| id == special::END_SYSTEM)
            .unwrap();
        let tools_start = ids
            .iter()
            .position(|&id| id == special::BEGIN_TOOLS)
            .unwrap();
        let settings_start = ids
            .iter()
            .position(|&id| id == special::BEGIN_MODEL_SETTINGS)
            .unwrap();
        let first_inst = ids
            .iter()
            .position(|&id| id == special::BEGIN_INST)
            .unwrap();
        assert!(
            sys_end < tools_start && tools_start < settings_start && settings_start < first_inst
        );
        // Tools on the FIRST user message only (second turn has no tools again).
        assert_eq!(
            ids.iter().filter(|&&id| id == special::BEGIN_TOOLS).count(),
            1
        );
        // assistant 'b' is followed by EOS then a second [INST].
        assert_eq!(
            ids.iter().filter(|&&id| id == special::BEGIN_INST).count(),
            2
        );
    }

    #[test]
    fn minimal_tool_fills_default_description_and_parameters() {
        let t = tek();
        let tools = serde_json::json!([{"type":"function","function":{"name":"f"}}]);
        let ids = render_prompt_ids(
            &[Msg::new(Role::User, Some("a".into()))],
            Some(&tools),
            Effort::None,
            &t,
        )
        .unwrap();
        // The tools JSON body, decoded, must carry description "" and parameters {}.
        let s = ids
            .iter()
            .position(|&id| id == special::BEGIN_TOOLS)
            .unwrap();
        let e = ids.iter().position(|&id| id == special::END_TOOLS).unwrap();
        let body = t.decode(&ids[s + 1..e], false);
        assert_eq!(
            body,
            "[{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"\", \"parameters\": {}}}]"
        );
    }

    #[test]
    fn assistant_tool_calls_and_results_use_name_args_format() {
        let t = tek();
        let mut call = Msg::new(Role::Assistant, None);
        call.tool_calls = vec![
            Call {
                id: "c0".into(),
                name: "f".into(),
                arguments: "{\"x\": \"é\"}".into(),
            },
            Call {
                id: "c1".into(),
                name: "g".into(),
                arguments: "{\"y\":2}".into(),
            },
        ];
        let ids = render_prompt_ids(
            &[Msg::new(Role::User, Some("a".into())), call],
            None,
            Effort::None,
            &t,
        )
        .unwrap();
        // decode back to text and check the exact serialized form (Python separators,
        // ensure_ascii=False), ordered, closed by EOS.
        let text = t.decode(&ids, false);
        assert!(text.contains("[TOOL_CALLS]f[ARGS]{\"x\": \"é\"}"), "{text}");
        assert!(text.contains("[TOOL_CALLS]g[ARGS]{\"y\": 2}"), "{text}");
        assert!(text.ends_with("</s>"), "{text}");
    }

    #[test]
    fn assistant_trailing_spaces_are_stripped() {
        let t = tek();
        let plain = Msg::new(Role::Assistant, Some("hi  ".into()));
        let ids = render_prompt_ids(&[plain], None, Effort::None, &t).unwrap();
        let text = t.decode(&ids, false);
        // V13 rstrips trailing spaces; only BOS + content + EOS remain.
        assert_eq!(text, "<s>hi</s>");
    }

    #[test]
    fn tool_result_block_uses_raw_content() {
        let t = tek();
        let ids = render_prompt_ids(
            &[Msg::new(Role::Tool, Some("R1".into()))],
            None,
            Effort::None,
            &t,
        )
        .unwrap();
        let text = t.decode(&ids, false);
        assert_eq!(text, "<s>[TOOL_RESULTS]R1[/TOOL_RESULTS]");
    }

    #[test]
    fn effort_none_emits_no_settings_block() {
        let t = tek();
        let ids = render_prompt_ids(
            &[Msg::new(Role::User, Some("a".into()))],
            None,
            Effort::None,
            &t,
        )
        .unwrap();
        assert!(!ids.contains(&special::BEGIN_MODEL_SETTINGS));
        assert_eq!(Effort::from_request("medium"), Some(Effort::High));
        assert_eq!(Effort::from_request(" MAX "), Some(Effort::Max));
        // Anything outside the tiers is refused, not silently defaulted.
        assert_eq!(Effort::from_request(""), None);
        assert_eq!(Effort::from_request("banana"), None);
        // Normalized numeric efforts map through monotone thirds; out of range
        // is refused (the pre-fix `as_i64` turned every float into `max`).
        assert_eq!(Effort::from_normalized(0.1), Some(Effort::Low));
        assert_eq!(Effort::from_normalized(0.5), Some(Effort::High));
        assert_eq!(Effort::from_normalized(0.99), Some(Effort::Max));
        assert_eq!(Effort::from_normalized(1.0), None);
    }

    /// Test-only spelling of the control stream: literal marker names become
    /// the ESC+marker pairs the tekken detokenizer emits for structural ids.
    const ESC: &str = "\u{E000}";

    fn mark(s: &str) -> String {
        let t = s.replace("[TOOL_CALLS]", "\u{E000}T");
        let t = t.replace("[/THINK]", "\u{E000}h");
        let t = t.replace("[THINK]", "\u{E000}H");
        t.replace("[ARGS]", "\u{E000}A")
    }

    #[test]
    fn parses_ordered_calls_with_unicode_and_parallel_flag() {
        let text = mark(
            "Hi [TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris, TX\"} then [TOOL_CALLS]convert[ARGS]{\"u\": \"\u{e9}\"}",
        );
        let (content, calls) = parse_output(&text, true, None);
        assert_eq!(calls.len(), 2, "{calls:?}");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, "{\"city\": \"Paris, TX\"}");
        assert_eq!(calls[1].arguments, "{\"u\": \"\u{e9}\"}");
        assert!(
            content.contains("Hi ") && content.contains(" then "),
            "{content}"
        );
        let (_, calls) = parse_output(&text, false, None);
        assert_eq!(calls.len(), 1);
    }

    #[test]
    fn ordinary_response_and_invalid_or_unadvertised_calls() {
        // Ordinary marked text with no calls passes through untouched.
        let (content, calls) = parse_output("plain answer.", true, None);
        assert!(calls.is_empty());
        assert_eq!(content, "plain answer.");
        // Prose *describing* a call (all BPE text, no control ids) is content,
        // never a call — the marker bytes alone do not open one.
        let prose = "[TOOL_CALLS]echo[ARGS]{} in plain prose";
        let (content, calls) = parse_output(prose, true, Some(&[]));
        assert!(calls.is_empty());
        assert_eq!(content, prose);
        // Truncated call (args never a complete value) → content, not executable.
        let (content, calls) = parse_output(&mark("[TOOL_CALLS]foo[ARGS]{"), true, None);
        assert!(calls.is_empty());
        assert_eq!(
            content, "[TOOL_CALLS]foo[ARGS]{",
            "truncated call restores literal"
        );
        // Unadvertised name → literal content, not a call.
        let (content, calls) = parse_output(
            &mark("[TOOL_CALLS]ghost[ARGS]{}"),
            true,
            Some(&["real".to_string()]),
        );
        assert!(calls.is_empty());
        assert_eq!(content, "[TOOL_CALLS]ghost[ARGS]{}");
        // Empty name is never executable either.
        let (content, calls) = parse_output(&mark("[TOOL_CALLS][ARGS]{\"a\":1}"), true, None);
        assert!(calls.is_empty());
        assert_eq!(content, "[TOOL_CALLS][ARGS]{\"a\":1}");
    }

    #[test]
    fn non_object_arguments_are_content_not_executable() {
        // History replay requires object arguments (chat.rs normalize_arguments),
        // so `[]` / `null` / scalars must never execute — as here, or streamed.
        for args in ["[]", "null", "123", "\"str\""] {
            let (content, calls) = parse_output(&format!("{ESC}Techo{ESC}A{args}"), true, None);
            assert!(calls.is_empty(), "args {args:?} must not execute");
            assert_eq!(content, format!("[TOOL_CALLS]echo[ARGS]{args}"));
        }
    }

    #[test]
    fn literal_delimiters_inside_arguments_survive_exact() {
        // The reviewer's case: a JSON *string value* containing literal
        // [THINK]/[/THINK] must round-trip exactly (no reasoning split, no
        // truncated args). The literals arrive as BPE text; only the control
        // ESC-h could close a span, and there is none in this frame.
        let text = format!(
            "{ESC}Hbecause{ESC}hpreface{ESC}Techo{ESC}A{{\"text\":\"[THINK]literal[/THINK]\"}}"
        );
        let mut split = MistralSplitHarness::new();
        let (content, calls) = split.run(&text);
        assert_eq!(split.reasoning, "because");
        assert_eq!(content, "preface");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "echo");
        assert_eq!(calls[0].arguments, "{\"text\":\"[THINK]literal[/THINK]\"}");
    }

    /// Test harness mirroring the production stage order (reasoning split,
    /// then tool parsing) without an AppState.
    struct MistralSplitHarness {
        reasoning: String,
    }
    impl MistralSplitHarness {
        fn new() -> Self {
            Self {
                reasoning: String::new(),
            }
        }
        fn run(&mut self, marked: &str) -> (String, Vec<ToolCall>) {
            // Stage 1: reasoning split (same machine the streaming pipeline runs).
            let mut sp = crate::api_server::openai::reasoning::Mistral5Splitter::new(false);
            let (r, normal) = sp.push(marked);
            let (r2, n2) = sp.finish();
            self.reasoning.push_str(&r);
            self.reasoning.push_str(&r2);
            let normal = normal + &n2;
            // Stage 2: tool parse.
            parse_output(&normal, true, None)
        }
    }

    #[test]
    fn stream_unary_parity_grouping_invariance() {
        // One payload, every chunking: single frames, one char, and splits
        // *inside* markers/escapes must all agree with the unary parse.
        let marked = mark(
            "Hi [TOOL_CALLS]f[ARGS]{\"x\": \"\u{e9}\"} mid [TOOL_CALLS]g[ARGS]{\"y\": [1,2]} [TOOL_CALLS]t[ARGS]{",
        );
        let want = parse_output(&marked, true, None);
        for chunk in [marked.chars().count(), 7, 3, 1] {
            let mut p = StreamToolParser::new(None, true);
            let mut content = String::new();
            let mut calls = Vec::new();
            for frame in marked.chars().collect::<Vec<char>>().chunks(chunk.max(1)) {
                let (c, k) = p.feed(&frame.iter().collect::<String>());
                content.push_str(&c);
                calls.extend(k);
            }
            let (c, k) = p.finish();
            content.push_str(&c);
            calls.extend(k);
            assert_eq!(content, want.0, "chunk {chunk}");
            assert_eq!(calls.len(), want.1.len(), "chunk {chunk}");
            assert_eq!(
                calls
                    .iter()
                    .map(|c| (c.name.clone(), c.arguments.clone()))
                    .collect::<Vec<_>>(),
                want.1
                    .iter()
                    .map(|c| (c.name.clone(), c.arguments.clone()))
                    .collect::<Vec<_>>(),
                "chunk {chunk}"
            );
        }
    }

    #[test]
    fn stream_tool_parser_truncated_call_is_content_not_executable() {
        let mut p = StreamToolParser::new(None, true);
        let mut content = String::new();
        for ch in mark("[TOOL_CALLS]foo[ARGS]{").chars() {
            let (c, k) = p.feed(&ch.to_string());
            assert!(k.is_empty()); // never emit until the JSON value is complete
            content.push_str(&c);
        }
        let (c, k) = p.finish();
        content.push_str(&c);
        assert!(k.is_empty(), "truncated call is not executable");
        assert_eq!(content, "[TOOL_CALLS]foo[ARGS]{");
    }

    #[test]
    fn stream_tool_parser_respects_parallel_and_allowed_names() {
        // parallel=false -> only the first call is executable; the second is
        // released as literal content (exactly what the unary path does).
        let (content, calls) = parse_output(
            &mark("[TOOL_CALLS]a[ARGS]{}[TOOL_CALLS]b[ARGS]{}"),
            false,
            None,
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(content, "[TOOL_CALLS]b[ARGS]{}");
        // allowed set: unadvertised name falls back to content, once (no
        // preface duplication).
        let (content, calls) = parse_output(
            &mark("pre [TOOL_CALLS]unknown[ARGS]{}"),
            true,
            Some(&["echo".to_string()]),
        );
        assert!(calls.is_empty());
        assert_eq!(content, "pre [TOOL_CALLS]unknown[ARGS]{}");
    }

    /// Review #1 end-to-end: REAL structural ids through the tekken stream →
    /// reasoning split → tool parse. The JSON argument carries the literal
    /// `[THINK]`/`[/THINK]` text; only the ids are delimiters, so the exact
    /// argument must survive and no reasoning may leak into it. Decoded one id
    /// per frame (worst-case marker framing) and in one frame: identical.
    #[test]
    fn real_ids_stream_to_unforgeable_events() {
        use crate::api_server::openai::reasoning::Mistral5Splitter;
        use crate::tokenizer_manager::tekken::{TekkenStream, special};
        let tekken = std::sync::Arc::new(tek());
        let json = "{\"text\":\"[THINK]literal[/THINK]\"}";
        let mut ids: Vec<i32> = vec![special::BEGIN_THINK];
        ids.extend(tekken.encode_text("because"));
        ids.push(special::END_THINK);
        ids.extend(tekken.encode_text("preface"));
        ids.push(special::TOOL_CALLS);
        ids.extend(tekken.encode_text("echo"));
        ids.push(special::ARGS);
        ids.extend(tekken.encode_text(json));

        let marked = {
            let mut s = TekkenStream::new(tekken.clone());
            let mut out = String::new();
            for id in &ids {
                out.push_str(&s.push(&[*id]));
            }
            out.push_str(&s.finish());
            out
        };
        // Whole-buffer decode agrees with the frame-by-frame stream.
        let mut one = TekkenStream::new(tekken.clone());
        let alone = {
            let mut t = one.push(&ids);
            t.push_str(&one.finish());
            t
        };
        assert_eq!(marked, alone, "frame-boundary invariant");

        let mut split = Mistral5Splitter::new(false);
        let (mut reasoning, mut normal) = split.push(&marked);
        let (r, n) = split.finish();
        reasoning.push_str(&r);
        normal.push_str(&n);
        assert_eq!(
            reasoning, "because",
            "literal [/THINK] in JSON is not a closer"
        );
        let (content, calls) = parse_output(&normal, true, Some(&["echo".to_string()]));
        assert_eq!(content, "preface");
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert_eq!(calls[0].name, "echo");
        assert_eq!(calls[0].arguments, json, "exact JSON survives");

        // Prose *describing* a call (no control ids at all) never executes.
        let mut prose_ids = tekken.encode_text("use ");
        prose_ids.extend(tekken.encode_text("[TOOL_CALLS]echo[ARGS]{}"));
        let prose = {
            let mut s = TekkenStream::new(tekken.clone());
            let mut t = s.push(&prose_ids);
            t.push_str(&s.finish());
            t
        };
        let (content, calls) = parse_output(&prose, true, Some(&["echo".to_string()]));
        assert!(calls.is_empty());
        assert_eq!(content, "use [TOOL_CALLS]echo[ARGS]{}");

        // A model output containing the PUA introducer itself round-trips
        // escaped through BOTH stages (the reasoning stage must not collapse
        // the pair — that is what let prose "a\u{E000}Techo..." forge a call
        // in review #1) and unfolds exactly once, at the tool stage.
        let pua = {
            let mut s = TekkenStream::new(tekken.clone());
            let mut t = s.push(&tekken.encode_text("a\u{E000}Techo\u{E000}A{}"));
            t.push_str(&s.finish());
            t
        };
        assert_eq!(pua, "a\u{E000}\u{E000}Techo\u{E000}\u{E000}A{}");
        let mut split = Mistral5Splitter::new(false);
        let (r, marked) = split.push(&pua);
        let (r2, m2) = split.finish();
        assert_eq!(r + &r2, "", "escaped text must not open a think block");
        let (content, calls) = parse_output(&(marked + &m2), true, Some(&["echo".into()]));
        assert!(calls.is_empty(), "prose must not create a structured call");
        assert_eq!(content, "a\u{E000}Techo\u{E000}A{}");
    }

    /// Review #3 (Heretic, mistral-common 1.13.0): v15 `[TOOL_RESULTS]` blocks
    /// carry NO ids, so a history whose replies arrived out of call order must
    /// be re-ordered to the assistant call sequence — pairing by arrival would
    /// attach beta's text to alpha's call. Exact expected trailing ids.
    #[test]
    fn tool_results_are_ordered_by_the_calls_they_answer() {
        let t = tek();
        let msgs = parse_messages(&serde_json::json!([
            {"role": "assistant", "tool_calls": [
                {"id": "call_0", "function": {"name": "alpha", "arguments": "{}"}},
                {"id": "call_1", "function": {"name": "beta", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "result for beta"},
            {"role": "tool", "tool_call_id": "call_0", "content": "result for alpha"}
        ]))
        .unwrap();
        let ids = render_prompt_ids(&msgs, None, Effort::None, &t).unwrap();
        let mut want = vec![special::BEGIN_TOOL_RESULTS];
        want.extend(t.encode_text("result for alpha"));
        want.push(special::END_TOOL_RESULTS);
        want.push(special::BEGIN_TOOL_RESULTS);
        want.extend(t.encode_text("result for beta"));
        want.push(special::END_TOOL_RESULTS);
        assert_eq!(
            &ids[ids.len() - want.len()..],
            &want[..],
            "reversed replies must re-order by call sequence"
        );
    }

    #[test]
    fn irreconcilable_tool_histories_are_rejected() {
        let t = tek();
        let one_call = serde_json::json!([
            {"role": "assistant", "tool_calls": [
                {"id": "call_0", "function": {"name": "alpha", "arguments": "{}"}},
                {"id": "call_1", "function": {"name": "beta", "arguments": "{}"}}
            ]}
        ]);
        let render = |extra: serde_json::Value| {
            let mut rows = one_call.as_array().unwrap().clone();
            rows.extend(extra.as_array().unwrap().iter().cloned());
            let msgs = parse_messages(&serde_json::Value::Array(rows)).unwrap();
            render_prompt_ids(&msgs, None, Effort::None, &t)
        };
        // Result for a call the history never made.
        let err = render(serde_json::json!([
            {"role": "tool", "tool_call_id": "call_9", "content": "x"}
        ]))
        .unwrap_err();
        assert!(err.contains("unknown"), "{err}");
        // Two results answering the same call: the second cannot be placed.
        let err = render(serde_json::json!([
            {"role": "tool", "tool_call_id": "call_0", "content": "x"},
            {"role": "tool", "tool_call_id": "call_0", "content": "y"}
        ]))
        .unwrap_err();
        assert!(err.contains("already-answered"), "{err}");
        // A run mixing keyed and id-less results cannot be ordered without
        // guessing which call the unkeyed one answers.
        let err = render(serde_json::json!([
            {"role": "tool", "tool_call_id": "call_1", "content": "x"},
            {"role": "tool", "content": "y"}
        ]))
        .unwrap_err();
        assert!(err.contains("ambiguous"), "{err}");
        // Fully id-less runs keep their (positional) arrival order — a lone
        // result stays legal even with no call in the window at all, and
        // unpairable surplus results keep the order the client sent.
        render(serde_json::json!([{"role": "tool", "content": "x"}])).unwrap();
        let ids = render(serde_json::json!([
            {"role": "tool", "content": "second"},
            {"role": "tool", "content": "first-pair"}
        ]))
        .unwrap();
        let mut want = vec![special::BEGIN_TOOL_RESULTS];
        want.extend(t.encode_text("second"));
        want.push(special::END_TOOL_RESULTS);
        want.push(special::BEGIN_TOOL_RESULTS);
        want.extend(t.encode_text("first-pair"));
        want.push(special::END_TOOL_RESULTS);
        assert_eq!(&ids[ids.len() - want.len()..], &want[..]);
    }

    /// Review R6 #1: coalescing must match normalize.py's aggregation, not
    /// merely resemble it: empty texts drop out (no empty run, no second
    /// joiner), adjacent non-empty texts fold into ONE string before the BPE
    /// (inspect the merged segments — a two-run fold survives a fixture of
    /// byte tokens but dies on the model's vocabulary), and any ThinkChunk in
    /// the turn makes ALL text chunks verbatim, trailing spaces included;
    /// only plain-string turns rstrip.
    #[test]
    fn merged_assistants_keep_reasoning_and_text_interleaved() {
        let t = tek();
        let enc = |s: &str| t.encode_text(s);
        // a) user, "a", "\nb", user — one run enc("a\n\n\nb"), one EOS.
        let msgs = parse_messages(&serde_json::json!([
            {"role": "user", "content": "do both"},
            {"role": "assistant", "content": "a"},
            {"role": "assistant", "content": "\nb"},
            {"role": "user", "content": "do both"}
        ]))
        .unwrap();
        assert_eq!(
            msgs[1].segments,
            vec![Seg::Text("a\n\n\nb".into())],
            "ONE text segment"
        );
        let ids = render_prompt_ids(&msgs, None, Effort::None, &t).unwrap();
        let mut want = vec![special::BOS, special::BEGIN_INST];
        want.extend(enc("do both"));
        want.extend([special::END_INST]);
        want.extend(enc("a\n\n\nb"));
        want.extend([special::EOS, special::BEGIN_INST]);
        want.extend(enc("do both"));
        want.push(special::END_INST);
        assert_eq!(ids, want);
        // b) "a", "", "b" — the empty text contributes neither a run nor a
        //    second joiner: exactly enc("a\n\nb").
        let msgs = parse_messages(&serde_json::json!([
            {"role": "assistant", "content": "a"},
            {"role": "assistant", "content": ""},
            {"role": "assistant", "content": "b"}
        ]))
        .unwrap();
        assert_eq!(msgs[0].segments, vec![Seg::Text("a\n\nb".into())]);
        let ids = render_prompt_ids(&msgs, None, Effort::None, &t).unwrap();
        let mut want = vec![special::BOS];
        want.extend(enc("a\n\nb"));
        want.push(special::EOS);
        assert_eq!(ids, want, "not two 1266s: a single merged run");
        // c) reasoning r + content "b ": chunk list => the trailing space
        //    survives (r6 expects ...,35,<b>,<space>,2).
        let msgs = parse_messages(&serde_json::json!(
            [{"role": "assistant", "reasoning_content": "r", "content": "b "}]
        ))
        .unwrap();
        let ids = render_prompt_ids(&msgs, None, Effort::None, &t).unwrap();
        let mut want = vec![special::BOS, special::BEGIN_THINK];
        want.extend(enc("r"));
        want.extend([special::END_THINK]);
        want.extend(enc("b "));
        want.push(special::EOS);
        assert_eq!(ids, want, "verbatim trailing space with a ThinkChunk");
        // d) plain "a " then a reasoning+call message: the turn HAS chunks, so
        //    "a " is verbatim too — expected a,space,34,... (R5 probe).
        let msgs = parse_messages(&serde_json::json!([
            {"role": "assistant", "content": "a "},
            {"role": "assistant", "content": null, "reasoning_content": "I need to look this up",
             "tool_calls": [{"id": "call_0", "function": {"name": "alpha", "arguments": "{}"}}]}
        ]))
        .unwrap();
        let ids = render_prompt_ids(&msgs, None, Effort::None, &t).unwrap();
        let mut want = vec![special::BOS];
        want.extend(enc("a "));
        want.push(special::BEGIN_THINK);
        want.extend(enc("I need to look this up"));
        want.extend([special::END_THINK, special::TOOL_CALLS]);
        want.extend(enc("alpha"));
        want.extend([special::ARGS]);
        want.extend(enc("{}"));
        want.push(special::EOS);
        assert_eq!(ids, want, "text|reasoning boundary: no joiner, no strip");
        // e) an empty reasoning is the empty block; empty content alongside a
        //    call is dropped (no phantom text run).
        let msgs = parse_messages(&serde_json::json!(
            [{"role": "assistant", "content": "", "reasoning_content": "",
              "tool_calls": [{"id": "c", "function": {"name": "f", "arguments": "{}"}}]}]
        ))
        .unwrap();
        assert_eq!(msgs[0].segments, vec![Seg::Reasoning(String::new())]);
        let ids = render_prompt_ids(&msgs, None, Effort::None, &t).unwrap();
        assert_eq!(
            ids,
            vec![
                special::BOS,
                special::BEGIN_THINK,
                special::END_THINK,
                special::TOOL_CALLS
            ]
            .into_iter()
            .chain(enc("f"))
            .chain([special::ARGS])
            .chain(enc("{}"))
            .chain([special::EOS])
            .collect::<Vec<i32>>()
        );
        // f) a PLAIN-string turn (no reasoning) still rstrips, once, at the end.
        let msgs = parse_messages(&serde_json::json!([
            {"role": "assistant", "content": "hi  "}
        ]))
        .unwrap();
        let ids = render_prompt_ids(&msgs, None, Effort::None, &t).unwrap();
        let mut want = vec![special::BOS];
        want.extend(enc("hi"));
        want.push(special::EOS);
        assert_eq!(ids, want);
    }

    /// Review #4: the incremental argument scanner must agree with whole-buffer
    /// parsing — nested containers, escaped quotes/braces/unicode inside
    /// strings, and long arguments split at every kind of boundary (mid
    /// escape, mid \uXXXX, mid token) all complete once, byte-exact, and only
    /// objects execute.
    #[test]
    fn arg_scanner_splits_invariance() {
        let arg = "{\"text\": \"café \\\" { [ } \\u0078\", \"nested\": { \"arr\": [1, {\"k\": null}] }, \"tail\": \"}<>\"}";
        let marked = format!("pre{ESC}Twrite_file{ESC}A{arg} post");
        let want = parse_output(&marked, true, None);
        assert_eq!(want.1.len(), 1, "{:?}", want.1);
        assert_eq!(want.1[0].arguments, arg, "exact bytes");
        assert_eq!(want.0, "pre post");
        for chunk in [1usize, 2, 3, 7, 13, 64] {
            let mut p = StreamToolParser::new(None, true);
            let mut content = String::new();
            let mut calls = Vec::new();
            for frame in marked.chars().collect::<Vec<char>>().chunks(chunk) {
                let (c, k) = p.feed(&frame.iter().collect::<String>());
                content.push_str(&c);
                calls.extend(k);
            }
            let (c, k) = p.finish();
            content.push_str(&c);
            calls.extend(k);
            assert_eq!(content, want.0, "chunk {chunk}");
            assert_eq!(
                calls
                    .iter()
                    .map(|c| c.arguments.clone())
                    .collect::<Vec<_>>(),
                vec![arg.to_string()],
                "chunk {chunk}"
            );
        }
        // A primitive argument ends at the next control marker or at stream
        // end — and still never executes.
        let primitive = "null";
        let (content, calls) = parse_output(
            &format!("{ESC}Ta{ESC}A{primitive}{ESC}Tb{ESC}A{{}}"),
            true,
            None,
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "b");
        assert_eq!(content, "[TOOL_CALLS]a[ARGS]null");
        let (content, calls) = parse_output(&format!("{ESC}Ta{ESC}A123"), true, None);
        assert!(calls.is_empty());
        assert_eq!(content, "[TOOL_CALLS]a[ARGS]123");
        // Syntactically closed but invalid JSON stays literal, not a call.
        let (content, calls) = parse_output(&format!("{ESC}Ta{ESC}A{{'a':1}}"), true, None);
        assert!(calls.is_empty());
        assert_eq!(content, "[TOOL_CALLS]a[ARGS]{'a':1}");
    }

    /// Review 8 #2: every NON-EXECUTABLE fallback (primitive terminator, EOF
    /// truncation, completed-but-invalid value, unadvertised name) re-emits
    /// the model's bytes — the function name UNMODIFIED, spaces and all.
    /// Executable matching keeps using the trimmed name.
    #[test]
    fn literal_fallbacks_keep_raw_name_bytes() {
        let mk = |rest: &str| format!("{ESC}T echo {ESC}A{rest}");
        // Primitive terminated by literal (escaped) text.
        let (content, calls) = parse_output(&mk(&format!("123{ESC}{ESC}T")), true, None);
        assert!(calls.is_empty());
        assert_eq!(content, "[TOOL_CALLS] echo [ARGS]123\u{E000}T");
        // Primitive at end of stream.
        let (content, calls) = parse_output(&mk("123"), true, None);
        assert!(calls.is_empty());
        assert_eq!(content, "[TOOL_CALLS] echo [ARGS]123");
        // Completed non-object value.
        let (content, calls) = parse_output(&mk("[]"), true, None);
        assert!(calls.is_empty());
        assert_eq!(content, "[TOOL_CALLS] echo [ARGS][]");
        // Unadvertised name (a valid object that simply may not execute).
        let (content, calls) = parse_output(
            &format!("{ESC}T missing {ESC}A{{}}"),
            true,
            Some(&["echo".to_string()]),
        );
        assert!(calls.is_empty());
        assert_eq!(content, "[TOOL_CALLS] missing [ARGS]{}");
        // The executable path still reports the trimmed name and no spaces.
        let (content, calls) = parse_output(&mk("{}"), true, None);
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert_eq!(calls[0].name, "echo");
        assert!(content.is_empty(), "{content}");
    }
}
