//! Anthropic Messages endpoints (`POST /v1/messages`,
//! `POST /v1/messages/count_tokens`) over the shared Chat path.
//!
//! The wire types are the already-installed `dynamo-protocols` Anthropic module
//! (`types::anthropic`), so nothing here redeclares the protocol: the request,
//! every content block, the reply, the SSE events and the error envelope are
//! those types. `entrypoints/anthropic/serving.py` is the behavioural reference
//! (the translation, the event sequence and its error handling) and upstream
//! !49744 the structural one (an adapter next to the HTTP routes, no gRPC).
//!
//! # One path
//!
//! An Anthropic turn becomes the OpenAI chat request this same server would
//! answer, and then runs the chat route's own pieces — nothing is a second copy:
//! [`prepare_chat_with_media`] renders it (template, stops, reasoning
//! kwargs, tool declarations), [`ChatPrompt::reasoning`] picks the parser
//! the *rendered* prompt asks for, [`chat_sampling`] resolves sampling including
//! the tool-choice constraint, one [`submit_generation`] carries the
//! [`AbortGuard`] so a dropped client aborts like a dropped chat stream,
//! [`unary_chat`] folds a unary turn (reasoning split, tool parser, usage) and
//! [`chat_event_stream`] produces the streamed deltas (tool-call jail included).
//! What lives here is the translation in both directions, plus `count_tokens`,
//! which counts the same rendered input, including any native prompt IDs.
//!
//! # Coverage
//!
//! Text, inline GIF/PNG/JPEG/WEBP (user or tool result), prior thinking, custom tools
//! including deferred references, and constrained JSON all use the shared
//! renderer and sampler. Provider-side tools, redacted thinking and external
//! media sources are refused before the typed read can discard information.
//! The client can suppress thinking on both wires without changing generation.
//!
//! Text counts use the same render, tokenizer and auto-special prefix strip as
//! generation. Image counts use the serving worker's own processor and final
//! token layout without scheduling generation or parking image features.
//! Prompt cache reporting follows the operator's `--enable-cache-report`.
//! Streaming uses continuous usage snapshots: `message_start` states the prompt,
//! `message_delta` the final output count.

use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::sync::Arc;

use axum::{
    Json, Router,
    extract::{Extension, State, rejection::JsonRejection},
    http::StatusCode,
    response::{
        IntoResponse, Response,
        sse::{Event, Sse},
    },
    routing::post,
};
use dynamo_parsers::{ToolChoice as DynamoToolChoice, ToolDefinition};
use dynamo_protocols::types::ChatCompletionToolChoiceOption;
use dynamo_protocols::types::CreateChatCompletionRequest;
use dynamo_protocols::types::anthropic::{
    AnthropicContentBlock, AnthropicCountTokensResponse, AnthropicCreateMessageRequest,
    AnthropicDelta, AnthropicErrorBody, AnthropicErrorResponse, AnthropicImageSource,
    AnthropicMessageContent, AnthropicMessageDeltaBody, AnthropicMessageResponse,
    AnthropicResponseContentBlock, AnthropicRole, AnthropicStopReason, AnthropicStreamEvent,
    AnthropicToolChoice, AnthropicToolChoiceMode, AnthropicUsage, ToolResultContent,
    ToolResultContentBlock,
};
use futures::{Stream, StreamExt};
use serde_json::{Map, Value, json};
use tokio::sync::{Semaphore, mpsc, oneshot};

use super::app::AppState;
use super::guard::AbortGuard;
use super::openai::{
    ChatPrompt, SamplingDefaults, body_lax_float, chat_event_stream, chat_parser, chat_sampling,
    chat_tools, dynamo_tool_choice, prepare_chat_with_media, submit_generation, unary_chat,
    unix_seconds_u32,
};
use crate::message::finish_reason::{FinishReason, Matched};
use crate::message::ids::Rid;
use crate::message::request::{GenerateRequest, MmWorkItem, apply_thinking_budget};
use crate::message::response::ResponseItem;
use crate::multi_modality::worker::ContextSlot;

/// Concurrency bound on the count route's blocking tokenizer encode, shared by
/// every request one mounted router serves. Two uses more than one core while
/// keeping a flood of large counts from monopolising the blocking pool or the
/// HTTP workers; it lives on the count route as an extension, not on `AppState`,
/// so it costs the rest of the API nothing.
const COUNT_TOKENS_CONCURRENCY: usize = 2;

/// The routes this module owns, mounted by `api_server::serve`.
pub(super) fn routes() -> Router<Arc<AppState>> {
    // One shared bound per mounted router, handed to the count handler as a
    // route-local extension so `count_tokens` can admission-control its encode
    // without touching `AppState` or the messages route.
    let counts = Arc::new(Semaphore::new(COUNT_TOKENS_CONCURRENCY));
    Router::new().route("/v1/messages", post(messages)).route(
        "/v1/messages/count_tokens",
        post(count_tokens).layer(Extension(counts)),
    )
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// A failure in Anthropic terms: the status, the documented `error.type` for
/// it, and the message a client may see. Python replaces 5xx messages so no
/// internal detail leaks; the same rule applies here.
#[derive(Debug)]
struct Failure {
    status: StatusCode,
    kind: &'static str,
    message: String,
}

impl Failure {
    fn invalid(message: impl Into<String>) -> Self {
        Self::from_status(StatusCode::BAD_REQUEST, message)
    }

    fn from_status(status: StatusCode, message: impl Into<String>) -> Self {
        let message = if status.is_server_error() {
            "Internal server error".to_string()
        } else {
            message.into()
        };
        Self {
            status,
            kind: error_type(status),
            message,
        }
    }

    /// A refusal the shared chat path already formed an OpenAI error response
    /// for (the template gate, a render failure, a submit 503): keep its status
    /// and message, restate them in the Anthropic envelope, as Python's
    /// `_convert_openai_error_response` does.
    async fn from_openai(response: Response) -> Self {
        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), 1 << 16)
            .await
            .unwrap_or_default();
        let parsed: Value = serde_json::from_slice(&body).unwrap_or_default();
        let message = parsed
            .get("error")
            .and_then(|error| error.get("message"))
            .and_then(Value::as_str)
            .unwrap_or("generation failed")
            .to_owned();
        Self::from_status(status, message)
    }

    fn respond(self) -> Response {
        (
            self.status,
            Json(AnthropicErrorResponse {
                object_type: "error".to_string(),
                error: AnthropicErrorBody {
                    error_type: self.kind.to_string(),
                    message: self.message,
                },
            }),
        )
            .into_response()
    }
}

/// Python's `ERROR_TYPE_MAP`, plus the two its HTTP exception handler adds.
fn error_type(status: StatusCode) -> &'static str {
    match status.as_u16() {
        400 | 422 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        408 => "request_timeout_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        503 => "overloaded_error",
        _ => "api_error",
    }
}

// ---------------------------------------------------------------------------
// Routes
// ---------------------------------------------------------------------------

async fn messages(
    State(state): State<Arc<AppState>>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let Json(raw) = match body {
        Ok(body) => body,
        // A body that does not decode is Python's 400 `invalid_request_error`.
        Err(rejection) => return Failure::invalid(rejection.body_text()).respond(),
    };
    let request = match decode(raw) {
        Ok(request) => request,
        Err(failure) => return failure.respond(),
    };
    let stream = request.request.stream;
    let turn = match run(&state, &request, stream).await {
        Ok(turn) => turn,
        Err(failure) => return failure.respond(),
    };
    if !stream {
        return turn.unary().await;
    }
    Sse::new(
        turn.events()
            .map(|event| Ok::<_, Infallible>(sse_event(&event))),
    )
    .into_response()
}

async fn count_tokens(
    Extension(counts): Extension<Arc<Semaphore>>,
    mm_context: Option<Extension<ContextSlot>>,
    State(state): State<Arc<AppState>>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let Json(mut raw) = match body {
        Ok(body) => body,
        Err(rejection) => return Failure::invalid(rejection.body_text()).respond(),
    };
    // The same translation and the same render as a real turn, with the
    // `max_tokens` the messages request type filled in as Python does: a dummy,
    // because nothing generates here.
    if let Some(object) = raw.as_object_mut() {
        object.entry("max_tokens").or_insert_with(|| json!(1));
    }
    let request = match decode(raw) {
        Ok(request) => request,
        Err(failure) => return failure.respond(),
    };
    match count(&state, &counts, &request, mm_context.map(|slot| slot.0)).await {
        Ok(response) => Json(response).into_response(),
        Err(failure) => failure.respond(),
    }
}

/// The typed request, and the two things the wire body carries that its model
/// cannot hold: `top_k` (that field is unsigned, so the shared sampling sentinel
/// would not survive it) and the raw body itself, which is what the refusals and
/// the untyped kwargs are read from. A body that does not fit is Anthropic's own
/// 400 — the `invalid request:` prefix the OpenAI route uses would be the wrong
/// envelope here — and a body carrying input this slice cannot serve is refused
/// BEFORE that read, by [`reject_input`]: reading it first would already have
/// lost the text beside the unsupported part.
struct Decoded {
    request: AnthropicCreateMessageRequest,
    top_k: Option<i64>,
    raw: Value,
}

fn decode(mut raw: Value) -> Result<Decoded, Failure> {
    accommodate_image_urls(&mut raw)?;
    reject_input(&raw)?;
    accommodate_thinking(&mut raw);
    // A null `top_k` is an omitted one, exactly as the shared Chat route reads it.
    let top_k = raw
        .as_object_mut()
        .and_then(|object| object.remove("top_k"))
        .filter(|value| !value.is_null())
        .map(parse_top_k)
        .transpose()?;
    let request: AnthropicCreateMessageRequest = serde_json::from_value(raw.clone())
        .map_err(|error| Failure::invalid(format!("invalid request: {error}")))?;
    Ok(Decoded {
        request,
        top_k,
        raw,
    })
}

/// `top_k` as the shared Chat sampling chain takes it: an integer, or a numeric
/// string (pydantic's lax `Optional[int]` accepts both), including the `-1`
/// "whole vocabulary" sentinel Python and this server's own default carry.
/// Anything else — a float, a boolean, a word — is the 400, never a silent drop.
fn parse_top_k(value: Value) -> Result<i64, Failure> {
    value
        .as_i64()
        .or_else(|| {
            value
                .as_str()
                .and_then(|text| text.trim().parse::<i64>().ok())
        })
        .ok_or_else(|| Failure::invalid("top_k must be an integer"))
}

/// Every input shape this slice cannot serve, refused off the raw body. The
/// content model is a tagged union whose `tool_result` content parses leniently:
/// an image with a hosted URL source, or any other part it does not model, yields
/// *no content at all*, so a result carrying text beside it would otherwise reach
/// the template with its content quietly gone.
fn reject_input(raw: &Value) -> Result<(), Failure> {
    match raw.get("system").filter(|value| !value.is_null()) {
        None | Some(Value::String(_)) => {}
        Some(Value::Array(parts)) => {
            for part in parts {
                if part.get("type").and_then(Value::as_str) != Some("text") {
                    return Err(unsupported(part_kind(part)));
                }
            }
        }
        Some(_) => {
            return Err(Failure::invalid(
                "system must be a string or a list of blocks",
            ));
        }
    }
    match raw.get("messages") {
        Some(Value::Array(messages)) => {
            for message in messages {
                let system = message.get("role").and_then(Value::as_str) == Some("system");
                let parts = match message.get("content") {
                    None | Some(Value::Null) | Some(Value::String(_)) => continue,
                    Some(Value::Array(parts)) => parts,
                    Some(_) => {
                        return Err(Failure::invalid(
                            "messages.content must be a string or a list of blocks",
                        ));
                    }
                };
                for part in parts {
                    let kind = part_kind(part);
                    // An inline system turn carries text and nothing else: a tool
                    // call or a redacted trace inside it has no place in a system
                    // message, and would be dropped rather than rendered.
                    if system && kind != "text" {
                        return Err(unsupported(kind));
                    }
                    if !SUPPORTED_BLOCKS.contains(&kind) {
                        return Err(unsupported(kind));
                    }
                    if matches!(kind, "image" | "tool_result") && message["role"] != "user" {
                        return Err(Failure::invalid(format!("{kind} requires a user turn")));
                    }
                    if kind != "tool_result" {
                        continue;
                    }
                    check_flag(part, "is_error")?;
                    match part.get("content") {
                        None | Some(Value::Null) | Some(Value::String(_)) => {}
                        Some(Value::Array(nested)) => {
                            for item in nested {
                                // A malformed part otherwise makes Dynamo's entire optional
                                // tool_result.content disappear, including any adjacent text.
                                // A `url` source only reaches these mandatory strings through
                                // `accommodate_image_urls`, which validated `source.url` first.
                                match part_kind(item) {
                                    "text" if item["text"].is_string() => {}
                                    "image"
                                        if (item["source"]["type"] == "base64"
                                            || item["source"]["type"] == "url")
                                            && item["source"]["media_type"].is_string()
                                            && item["source"]["data"].is_string() => {}
                                    "tool_reference" => {}
                                    kind => return Err(unsupported(kind)),
                                }
                            }
                        }
                        Some(_) => {
                            return Err(Failure::invalid(
                                "tool_result.content must be a string or a list of blocks",
                            ));
                        }
                    }
                }
            }
        }
        Some(_) => return Err(Failure::invalid("messages must be a list")),
        None => {}
    }
    for tool in raw
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        check_flag(tool, "defer_loading")?;
        check_flag(tool, "strict")?;
        // A local tool is one whose type is absent, null or `custom`. Any other
        // type names a tool the provider implements (search, fetch, computer,
        // bash, a text editor, …), which nothing here can invoke: forwarded as an
        // ordinary function it would be advertised to the model and then
        // unanswered, so it is named and refused instead.
        match tool.get("type") {
            None | Some(Value::Null) => {}
            Some(Value::String(kind)) if kind == "custom" => {}
            Some(Value::String(kind)) => return Err(unsupported(kind)),
            Some(other) => {
                return Err(Failure::invalid(format!(
                    "tools[].type: unexpected value {other}"
                )));
            }
        }
    }
    Ok(())
}

fn check_flag(object: &Value, key: &str) -> Result<(), Failure> {
    if object
        .get(key)
        .is_some_and(|v| !v.is_null() && !v.is_boolean())
    {
        return Err(Failure::invalid(format!("{key} must be a boolean")));
    }
    Ok(())
}

/// The content model's thinking variant requires a signature string; the Python
/// protocol layer's does not, and this adapter's own replies — which a client
/// replays as history on the next turn — carry no signature at all. Filling the
/// absent field at this private input boundary is what keeps a round trip of the
/// server's own answer from being refused. A signature that did arrive is left
/// exactly as it came, and nothing here invents one for the wire: the reply keeps
/// omitting the field.
fn accommodate_thinking(raw: &mut Value) {
    for message in raw
        .get_mut("messages")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        for part in parts {
            if part.get("type").and_then(Value::as_str) != Some("thinking") {
                continue;
            }
            let Some(object) = part.as_object_mut() else {
                continue;
            };
            if object.get("signature").is_none_or(Value::is_null) {
                object.insert("signature".to_string(), Value::String(String::new()));
            }
        }
    }
}

/// Block types the message walk accepts. Anything else is named back to the
/// client rather than dropped; `redacted_thinking` gets as far as here and is
/// refused where the history is read, so the message says what is wrong with it.
const SUPPORTED_BLOCKS: [&str; 6] = [
    "image",
    "text",
    "tool_use",
    "tool_result",
    "thinking",
    "redacted_thinking",
];

fn part_kind(part: &Value) -> &str {
    part.get("type")
        .and_then(Value::as_str)
        .unwrap_or("unknown block")
}

// ---------------------------------------------------------------------------
// Request translation
// ---------------------------------------------------------------------------

/// The chat request an Anthropic turn becomes, with what the render and the
/// sampling resolution need alongside it (both travel outside the typed request
/// because the Dynamo request type drops them).
struct Translation {
    chat: CreateChatCompletionRequest,
    /// The template kwargs the `thinking` switch sets.
    kwargs: Option<Map<String, Value>>,
    /// The wire `tools` array, which is the template's declaration source.
    raw_tools: Option<Value>,
    /// Lifted past the Dynamo request type, which has no `top_k`.
    top_k: Option<i64>,
    /// Enforced thinking budget, distinct from the template hint kwargs.
    thinking_budget: Option<u64>,
}

/// Python's `_convert_to_chat_completion_request`.
fn translate(
    state: &AppState,
    request: &AnthropicCreateMessageRequest,
    decoded: &Decoded,
) -> Result<Translation, Failure> {
    let raw = &decoded.raw;
    if request.model.is_empty() {
        return Err(Failure::invalid("Model is required"));
    }
    if request.model != state.server_args.served_model_name {
        return Err(Failure::invalid(format!(
            "The model `{}` does not exist",
            request.model
        )));
    }
    if request.messages.is_empty() {
        return Err(Failure::invalid("messages cannot be empty"));
    }
    if request.max_tokens == 0 {
        return Err(Failure::invalid("max_tokens must be positive"));
    }

    let mut messages: Vec<Value> = Vec::new();
    let mut references = HashSet::new();
    // The top-level `system` becomes the leading system turn; an inline system
    // turn stays WHERE the client put it. The maintained Flash-Next template
    // renders a mid-conversation system message (Python's inline-system probe
    // finds it there, and so does not merge either), and hoisting it would
    // reorder history the model was shown: a later request's prompt would stop
    // being an extension of the one before it.
    if let Some(system) = &request.system {
        let text = system.text.trim();
        if !text.is_empty() {
            messages.push(json!({"role": "system", "content": text}));
        }
    }

    for message in &request.messages {
        let role = match message.role {
            AnthropicRole::System => "system",
            AnthropicRole::User => "user",
            AnthropicRole::Assistant => "assistant",
        };
        let blocks = match &message.content {
            AnthropicMessageContent::Text { content } => {
                messages.push(json!({"role": role, "content": content}));
                continue;
            }
            AnthropicMessageContent::Blocks { content } => content.as_slice(),
        };
        if role == "system" {
            // A system turn carries text (anything else was refused off the raw
            // body). Several text parts fold into ONE string with no separator,
            // which is what the maintained template renders from a list of parts
            // and what the shared renderer does with a string — a list forwarded
            // as-is would gain that renderer's own newline between the parts, and
            // the turn would cost ids it should not. Whitespace inside each part
            // is kept exactly as it arrived.
            let text = match &message.content {
                AnthropicMessageContent::Text { content } => content.clone(),
                AnthropicMessageContent::Blocks { content } => content
                    .iter()
                    .filter_map(|block| match block {
                        AnthropicContentBlock::Text { text, .. } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<String>(),
            };
            messages.push(json!({"role": "system", "content": text}));
            continue;
        }
        let mut parts: Vec<Value> = Vec::new();
        let mut calls: Vec<Value> = Vec::new();
        let mut converted = json!({"role": role});
        if role == "assistant"
            && let Some(reasoning) = thinking_history(blocks)
        {
            // The same channel the Chat route takes for an OpenAI request with
            // a reasoning history — the template owns rendering it.
            converted["reasoning_content"] = json!(reasoning);
        }
        for block in blocks {
            match block {
                // Carried as `reasoning_content` above.
                AnthropicContentBlock::Thinking { .. } => {}
                // Encrypted bytes no local parser can interpret: replaying them
                // would answer with a trace the model never reasoned in this
                // server's own words, and dropping them silently would lose the
                // turn the client sent, so it is refused, as Python does.
                AnthropicContentBlock::RedactedThinking { .. } => {
                    return Err(Failure::invalid(
                        "Anthropic redacted_thinking history is not supported",
                    ));
                }
                AnthropicContentBlock::Text { text, .. } => {
                    parts.push(json!({"type": "text", "text": text}));
                }
                AnthropicContentBlock::Image { source } => parts.push(image_part(source)?),
                AnthropicContentBlock::ToolUse {
                    id, name, input, ..
                } => {
                    if !input.is_object() {
                        return Err(Failure::invalid("tool_use.input must be an object"));
                    }
                    calls.push(json!({
                        "id": if id.is_empty() { new_call_id() } else { id.clone() },
                        "type": "function",
                        "function": {"name": name, "arguments": input.to_string()},
                    }));
                }
                AnthropicContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    is_error,
                    ..
                } => {
                    flush_parts(&mut messages, &mut parts);
                    let result =
                        tool_result_content(content, is_error.unwrap_or(false), &mut references)?;
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": tool_use_id,
                        "content": result,
                    }));
                }
                // Everything else was named back by the raw-body walk before the
                // typed read; reaching here means a shape it does not model.
                _ => return Err(unsupported(block_type(block))),
            }
        }
        if !calls.is_empty() {
            converted["tool_calls"] = Value::Array(calls);
            if !parts.is_empty() {
                converted["content"] = collapse_parts(&parts);
            }
            messages.push(converted);
        } else if !parts.is_empty() {
            converted["content"] = collapse_parts(&parts);
            messages.push(converted);
        } else if role == "assistant" {
            // An empty assistant turn still needs its placeholder, or a strict
            // template sees no turn where the history says there was one.
            converted["content"] = json!("");
            messages.push(converted);
        }
        // A user turn made only of tool results is already out, as tool messages.
    }

    order_tool_results(&mut messages)?;
    let mut body = json!({
        "messages": messages,
        "model": request.model,
        "max_tokens": request.max_tokens,
        "stream": request.stream,
    });
    if let Some(temperature) = request.temperature {
        body["temperature"] = json!(temperature);
    }
    if let Some(top_p) = request.top_p {
        body["top_p"] = json!(top_p);
    }
    if let Some(stop) = &request.stop_sequences {
        body["stop"] = json!(stop);
    }
    let tools = convert_tools(request, raw, references)?;
    let has_tools = !tools.is_empty();
    if has_tools {
        body["tools"] = Value::Array(tools.clone());
    }
    if let Some(choice) = &request.tool_choice {
        apply_tool_choice(&mut body, choice, &tools)?;
    } else if has_tools {
        body["tool_choice"] = json!("auto");
    }

    apply_output_format(&mut body, raw, has_tools)?;

    // Claude 4.7 `output_config`: `effort` rides the OpenAI `reasoning_effort`
    // field the Chat route already resolves, so `xhigh` stays `xhigh` rather
    // than collapsing (Python must, its OpenAI literal has no such tier).
    if let Some(effort) = raw
        .get("output_config")
        .and_then(|config| config.get("effort"))
        // A null effort is an absent one, as Python reads it.
        .filter(|effort| !effort.is_null())
    {
        match effort.as_str() {
            Some(effort @ ("minimal" | "low" | "medium" | "high" | "xhigh" | "max")) => {
                body["reasoning_effort"] = json!(effort);
            }
            Some(other) => {
                return Err(Failure::invalid(format!(
                    "output_config.effort: unexpected value {other:?}"
                )));
            }
            None => {
                return Err(Failure::invalid("output_config.effort must be a string"));
            }
        }
    }
    if let Some(budget) = raw
        .get("output_config")
        .and_then(|config| config.get("task_budget"))
    {
        tracing::info!(
            budget = %budget,
            "Anthropic output_config.task_budget is a hint only; max_tokens stays the cap"
        );
    }
    if let Some(betas) = raw.get("betas").filter(|betas| !betas.is_null()) {
        tracing::info!(betas = %betas, "Anthropic betas are accepted and are no-ops here");
    }

    let chat: CreateChatCompletionRequest = serde_json::from_value(body)
        .map_err(|error| Failure::invalid(format!("invalid request: {error}")))?;

    let (kwargs, thinking_budget) = thinking_kwargs(state, request, raw)?;
    Ok(Translation {
        chat,
        kwargs,
        thinking_budget,
        raw_tools: has_tools.then_some(Value::Array(tools)),
        top_k: decoded.top_k,
    })
}

/// Anthropic's `tool_choice` as the OpenAI field the Chat route resolves.
fn apply_tool_choice(
    body: &mut Value,
    choice: &AnthropicToolChoice,
    tools: &[Value],
) -> Result<(), Failure> {
    let (mode, name, no_parallel) = match choice {
        AnthropicToolChoice::Simple(simple) => (
            simple.choice_type.clone(),
            None,
            simple.disable_parallel_tool_use,
        ),
        AnthropicToolChoice::Named(named) => (
            named.choice_type.clone(),
            Some(named.name.as_str()),
            named.disable_parallel_tool_use,
        ),
    };
    let has_tools = !tools.is_empty();
    match mode {
        // A choice that needs a tool, with nothing to choose between: downgrading
        // to "no tool" would deceive the caller.
        AnthropicToolChoiceMode::Any | AnthropicToolChoiceMode::Tool if !has_tools => {
            return Err(Failure::invalid(format!(
                "tool_choice={mode:?} requires at least one custom tool"
            )));
        }
        AnthropicToolChoiceMode::None => body["tool_choice"] = json!("none"),
        AnthropicToolChoiceMode::Auto => body["tool_choice"] = json!("auto"),
        AnthropicToolChoiceMode::Any => body["tool_choice"] = json!("required"),
        AnthropicToolChoiceMode::Tool => {
            let name = name.ok_or_else(|| {
                Failure::invalid("tool_choice.name is required when tool_choice.type is 'tool'")
            })?;
            if !tools
                .iter()
                .any(|tool| tool["function"]["name"].as_str() == Some(name))
            {
                return Err(Failure::invalid(format!(
                    "tool_choice references tool {name:?} but it is not in the forwarded \
                     tools list"
                )));
            }
            body["tool_choice"] = json!({"type": "function", "function": {"name": name}});
        }
    }
    if no_parallel == Some(true) {
        body["parallel_tool_calls"] = json!(false);
    }
    Ok(())
}

/// The `thinking` switch, as the template kwargs the Chat route already takes
/// for its own Anthropic-style `reasoning` dict. Display controls the wire
/// only, so hiding reasoning cannot change the rendered prompt or its count.
fn thinking_kwargs(
    state: &AppState,
    request: &AnthropicCreateMessageRequest,
    raw: &Value,
) -> Result<(Option<Map<String, Value>>, Option<u64>), Failure> {
    let Some(thinking) = &request.thinking else {
        return Ok((None, None));
    };
    let (enabled, thinking_budget) = match thinking.thinking_type.as_str() {
        "enabled" => {
            if let Some(budget) = thinking.budget_tokens {
                if budget < 1024 {
                    return Err(Failure::invalid(format!(
                        "thinking.budget_tokens must be >= 1024 (got {budget})"
                    )));
                }
            }
            (true, thinking.budget_tokens.map(u64::from))
        }
        "adaptive" => {
            if thinking.budget_tokens.is_some() {
                return Err(Failure::invalid(
                    "thinking.budget_tokens is not allowed when thinking.type is 'adaptive'",
                ));
            }
            (true, None)
        }
        "disabled" => {
            if thinking.budget_tokens.is_some() {
                return Err(Failure::invalid(
                    "thinking.budget_tokens is not allowed when thinking.type is 'disabled'",
                ));
            }
            // Native v15 has no reasoning-off prompt. Reject before either
            // Messages or count_tokens silently renders the default effort.
            if state.mistral5 {
                return Err(Failure::invalid(
                    "thinking.type 'disabled' is not supported by Mistral5 (NemoChonk): reasoning is always on",
                ));
            }
            (false, None)
        }
        other => {
            return Err(Failure::invalid(format!(
                "thinking.type: unexpected value {other:?}"
            )));
        }
    };
    if !raw["thinking"]["display"].is_null()
        && !matches!(
            raw["thinking"]["display"].as_str(),
            Some("omitted" | "summarized" | "updates")
        )
    {
        return Err(Failure::invalid(
            "thinking.display must be omitted, summarized or updates",
        ));
    }
    if enabled && state.server_args.reasoning_parser.is_none() {
        return Err(Failure::invalid(
            "Anthropic thinking is not supported for models without a reasoning parser",
        ));
    }
    let toggle = Value::Bool(enabled);
    Ok((
        Some(Map::from_iter([
            ("thinking".to_string(), toggle.clone()),
            ("enable_thinking".to_string(), toggle),
        ])),
        thinking_budget,
    ))
}

/// Python's `_convert_assistant_thinking_blocks`, minus the re-wrap path: the
/// trace joins into the reasoning channel the served template reads (the same
/// one an OpenAI request with a reasoning history uses), and the redacted block
/// that channel cannot carry is refused where the blocks are walked.
fn thinking_history(blocks: &[AnthropicContentBlock]) -> Option<String> {
    let parts: Vec<&str> = blocks
        .iter()
        .filter_map(|block| match block {
            AnthropicContentBlock::Thinking { thinking, .. } if !thinking.is_empty() => {
                Some(thinking.as_str())
            }
            _ => None,
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join("\n"))
}

/// Anthropic URL image sources (`{"type":"url","url":"https://..."}`) have no
/// field that survives the typed `AnthropicImageSource` decode, which carries
/// mandatory `type`, `media_type` and `data` strings only, so recognized
/// http(s) sources are rewritten onto `data` in the raw JSON before the decode
/// and the route prefetches them before submitting. Only image blocks in the
/// positions where images are allowed are rewritten — user turns and nested
/// tool results, so the existing role guard still decides placement — and a
/// `url` source without a string http(s) `url` is refused outright even when
/// `media_type`/`data` are already supplied: the post-normalization shape is
/// not an input an outside caller can inject. File URLs, disk paths and
/// standard base64 sources are left exactly as the checks above already
/// treat them. No marker keys are injected.
fn accommodate_image_urls(raw: &mut Value) -> Result<(), Failure> {
    let Some(messages) = raw.get_mut("messages").and_then(Value::as_array_mut) else {
        return Ok(());
    };
    for message in messages {
        let user = message.get("role").and_then(Value::as_str) == Some("user");
        let Some(content) = message.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        for part in content {
            // Compared eagerly so no borrow of `part` is held across the rewrite.
            let image = user && part.get("type").and_then(Value::as_str) == Some("image");
            let tool_result = part.get("type").and_then(Value::as_str) == Some("tool_result");
            if image {
                normalize_url_source(part)?;
            } else if tool_result {
                let Some(nested) = part.get_mut("content").and_then(Value::as_array_mut) else {
                    continue;
                };
                for item in nested {
                    if item.get("type").and_then(Value::as_str) == Some("image") {
                        normalize_url_source(item)?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Rewrites one recognized source in place: `{"type":"url","url":<http(s)>}`
/// becomes `{"type":"url","media_type":<given or "">,"data":<url>}`. A missing,
/// non-string or non-http(s) `url` on a `type: "url"` source is a 400 —
/// whatever else the source carries. Anything else is left to the checks
/// that already existed.
fn normalize_url_source(part: &mut Value) -> Result<(), Failure> {
    let Some(source) = part.get_mut("source").and_then(Value::as_object_mut) else {
        return Ok(());
    };
    if source.get("type").and_then(Value::as_str) != Some("url") {
        return Ok(());
    }
    let url = source
        .get("url")
        .and_then(Value::as_str)
        .filter(|url| super::openai::is_http_image_url(url))
        .map(str::to_owned)
        .ok_or_else(|| Failure::invalid("image URL source must carry an http(s) `url`"))?;
    if !source.get("media_type").is_some_and(Value::is_string) {
        source.insert("media_type".to_owned(), Value::from(""));
    }
    source.insert("data".to_owned(), Value::from(url));
    source.remove("url");
    Ok(())
}

fn image_part(source: &AnthropicImageSource) -> Result<Value, Failure> {
    // A URL source reached here only through `accommodate_image_urls`, which
    // validated `source.url` and parked it in `data`; the route fetches it
    // (and the worker applies its format policy to the bytes) before
    // submitting.
    if source.source_type == "url" {
        if !super::openai::is_http_image_url(&source.data) {
            return Err(Failure::invalid("image URL source must be an http(s) URL"));
        }
        return Ok(json!({"type":"image_url", "image_url":{"url":source.data}}));
    }
    if source.source_type != "base64"
        || !matches!(
            source.media_type.as_str(),
            "image/gif" | "image/png" | "image/jpeg" | "image/webp"
        )
        || source.data.is_empty()
    {
        return Err(Failure::invalid(
            "image requires inline base64 GIF, PNG, JPEG or WEBP data",
        ));
    }
    Ok(json!({"type":"image_url", "image_url":{
        "url":format!("data:{};base64,{}", source.media_type, source.data)
    }}))
}

/// Keep Python's space join for text-only results. Mixed results stay ordered
/// parts so the renderer, image-slot mask and worker see the same image order.
fn tool_result_content(
    content: &Option<ToolResultContent>,
    is_error: bool,
    references: &mut HashSet<String>,
) -> Result<Value, Failure> {
    let mut parts = Vec::new();
    if is_error {
        parts.push(json!({"type":"text", "text":"Tool error:"}));
    }
    match content {
        None => {}
        Some(ToolResultContent::Text(text)) => parts.push(json!({"type":"text","text":text})),
        Some(ToolResultContent::Blocks(blocks)) => {
            for block in blocks {
                match block {
                    ToolResultContentBlock::Text { text } if !text.is_empty() => {
                        parts.push(json!({"type":"text","text":text}));
                    }
                    ToolResultContentBlock::Text { .. } => {}
                    ToolResultContentBlock::Image { source } => parts.push(image_part(source)?),
                    ToolResultContentBlock::Other(item) if part_kind(item) == "tool_reference" => {
                        let name = item
                            .get("tool_name")
                            .or_else(|| item.get("name"))
                            .and_then(Value::as_str)
                            .filter(|name| !name.is_empty())
                            .ok_or_else(|| {
                                Failure::invalid("tool_reference.tool_name is required")
                            })?;
                        references.insert(name.to_owned());
                        // Froggeric has no native tool_reference block. Use the
                        // Python fallback here and expose the schema in tools.
                        parts.push(json!({"type":"text","text":format!("Tool reference: {name}")}));
                    }
                    ToolResultContentBlock::Other(item) => {
                        return Err(unsupported(part_kind(item)));
                    }
                }
            }
        }
    }
    if parts.iter().all(|part| part["type"] == "text") {
        let text = parts
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect::<Vec<_>>()
            .join(" ");
        return Ok(Value::String(text));
    }
    Ok(Value::Array(parts))
}

/// The served template renders parallel replies by position and omits both
/// sets of IDs. Bind each reply to the matching call before that information
/// disappears. Move whole messages so errors and images follow their call.
fn order_tool_results(messages: &mut [Value]) -> Result<(), Failure> {
    let mut remaining = messages;
    while let Some((message, tail)) = remaining.split_first_mut() {
        remaining = tail;
        let Some(calls) = message["tool_calls"].as_array() else {
            continue;
        };
        if calls.len() < 2 {
            continue;
        }
        let positions: HashMap<_, _> = calls
            .iter()
            .enumerate()
            .map(|(i, call)| (call["id"].as_str().unwrap_or_default(), i))
            .collect();
        let count = remaining.iter().take_while(|m| m["role"] == "tool").count();
        let results = &mut remaining[..count];
        let mut seen = HashSet::new();
        if positions.len() != calls.len()
            || count != calls.len()
            || results.iter().any(|result| {
                let id = result["tool_call_id"].as_str().unwrap_or_default();
                !positions.contains_key(id) || !seen.insert(id)
            })
        {
            return Err(Failure::invalid(
                "parallel tool_use blocks require one matching tool_result per ID",
            ));
        }
        results
            .sort_by_key(|result| positions[result["tool_call_id"].as_str().unwrap_or_default()]);
    }
    Ok(())
}

/// Only discovered client tools enter the template and sampling grammar.
/// A named choice is itself an explicit selection of the named tool.
fn convert_tools(
    request: &AnthropicCreateMessageRequest,
    raw: &Value,
    mut references: HashSet<String>,
) -> Result<Vec<Value>, Failure> {
    let mut tools = Vec::new();
    for (index, tool) in request.tools.iter().flatten().enumerate() {
        let settings = &raw["tools"][index];
        let Some(mut schema) = tool.input_schema.clone() else {
            return Err(Failure::invalid("tools[].input_schema is required"));
        };
        let Some(object) = schema.as_object_mut() else {
            return Err(Failure::invalid("input_schema must be a dictionary"));
        };
        object
            .entry("type")
            .or_insert_with(|| Value::String("object".into()));
        let referenced = references.remove(&tool.name);
        if settings["defer_loading"] == true
            && !referenced
            && !(raw["tool_choice"]["type"] == "tool" && raw["tool_choice"]["name"] == tool.name)
        {
            continue;
        }
        let mut declaration = json!({
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description.clone().unwrap_or_default(),
                "parameters": schema,
            },
        });
        if let Some(strict) = settings["strict"].as_bool() {
            declaration["function"]["strict"] = json!(strict);
        }
        tools.push(declaration);
    }
    if let Some(name) = references.into_iter().next() {
        return Err(Failure::invalid(format!(
            "tool_reference names undeclared tool {name:?}"
        )));
    }
    Ok(tools)
}

fn apply_output_format(body: &mut Value, raw: &Value, has_tools: bool) -> Result<(), Failure> {
    if !raw["output_config"].is_null() && !raw["output_config"].is_object() {
        return Err(Failure::invalid("output_config must be an object"));
    }
    let current = raw["output_config"].get("format").filter(|v| !v.is_null());
    let legacy = raw.get("output_format").filter(|v| !v.is_null());
    if current.is_some() && legacy.is_some() {
        return Err(Failure::invalid(
            "specify only one of output_config.format and output_format",
        ));
    }
    let Some(format) = current.or(legacy) else {
        return Ok(());
    };
    if format["type"] != "json_schema" || !format["schema"].is_object() {
        return Err(Failure::invalid(
            "output_config.format requires type json_schema and a schema object",
        ));
    }
    // The scheduler chooses one grammar. A tool constraint could otherwise
    // silently replace the response schema, or the reverse.
    if has_tools && body["tool_choice"] != "none" {
        return Err(unsupported("output_config.format with active tools"));
    }
    body["response_format"] = json!({"type":"json_schema","json_schema":{
        "name":"response","schema":format["schema"],"strict":true
    }});
    Ok(())
}

fn unsupported(what: &str) -> Failure {
    Failure::invalid(format!("{what} is not supported by the Anthropic adapter"))
}

/// The wire name of a block's tag, for a refusal that says which one it means.
fn block_type(block: &AnthropicContentBlock) -> &'static str {
    match block {
        AnthropicContentBlock::Text { .. } => "text",
        AnthropicContentBlock::Image { .. } => "image",
        AnthropicContentBlock::ToolUse { .. } => "tool_use",
        AnthropicContentBlock::ToolResult { .. } => "tool_result",
        AnthropicContentBlock::Thinking { .. } => "thinking",
        AnthropicContentBlock::RedactedThinking { .. } => "redacted_thinking",
        AnthropicContentBlock::ServerToolUse { .. } => "server_tool_use",
        AnthropicContentBlock::WebSearchToolResult { .. } => "web_search_tool_result",
        AnthropicContentBlock::Other(_) => "unknown",
    }
}

fn flush_parts(messages: &mut Vec<Value>, parts: &mut Vec<Value>) {
    if parts.is_empty() {
        return;
    }
    messages.push(json!({"role": "user", "content": collapse_parts(parts)}));
    parts.clear();
}

/// A lone text part is a plain string content, as Python sends it.
fn collapse_parts(parts: &[Value]) -> Value {
    match parts {
        [part] if part.get("type").and_then(Value::as_str) == Some("text") => {
            part.get("text").cloned().unwrap_or_default()
        }
        _ => Value::Array(parts.to_vec()),
    }
}

fn message_id() -> String {
    format!("msg_{}", uuid::Uuid::new_v4().simple())
}

fn new_call_id() -> String {
    format!("call_{}", uuid::Uuid::new_v4().simple())
}

fn new_tool_id() -> String {
    format!("toolu_{}", uuid::Uuid::new_v4().simple())
}

// ---------------------------------------------------------------------------
// Render, submit, reply
// ---------------------------------------------------------------------------

/// Values from the request that the shared generation path cannot infer.
struct ReplyOptions {
    omit_thinking: bool,
    stop_sequences: Vec<String>,
}

/// One submitted turn and what its reply shaping needs.
struct Turn {
    options: ReplyOptions,
    id: String,
    model: String,
    created: u32,
    rid: Rid,
    rx: mpsc::Receiver<ResponseItem>,
    guard: AbortGuard,
    parser: Option<String>,
    reasoning_parser: Option<String>,
    tools: Option<Vec<ToolDefinition>>,
    tool_choice: Option<ChatCompletionToolChoiceOption>,
    uses_tool_call_structural_tag: bool,
    parallel_tool_calls: bool,
    /// Whether `usage` may name the prompt-cache hit. This is the chat route's own
    /// policy (the operator's `--enable-cache-report`), read here rather than
    /// restated, so a Messages reply splits its prompt exactly when a chat reply
    /// from the same launch does.
    report_prompt_cache: bool,
}

/// Render and submit the turn, exactly as the chat route does for `n = 1`.
async fn run(state: &AppState, decoded: &Decoded, stream: bool) -> Result<Turn, Failure> {
    let min_p = body_lax_float(&decoded.raw, "min_p")
        .map_err(|()| Failure::invalid("min_p must be a number"))?;
    if state.chat_formatter.is_none() {
        return Err(Failure::invalid("this model has no usable chat template"));
    }
    let Translation {
        chat,
        kwargs,
        raw_tools,
        top_k,
        thinking_budget,
    } = translate(state, &decoded.request, decoded)?;
    let prepared = prepare_chat_with_media(state, chat, kwargs, raw_tools);
    let (chat, prompt, mut mm) = match prepared {
        Ok(prepared) => prepared,
        Err(response) => return Err(Failure::from_openai(response).await),
    };
    // Read after the render: the template layer decides which reasoning parser a
    // composed prompt asks for (the chat route's own rule).
    let (reasoning_parser, require_reasoning) =
        prompt.reasoning(state.server_args.reasoning_parser.as_deref());
    let tools = chat_tools(&chat);
    let tool_choice = dynamo_tool_choice(&chat.tool_choice);
    let tools_enabled = tools.is_some() && tool_choice != DynamoToolChoice::None;
    let parser = chat_parser(state, tools_enabled).map_err(Failure::invalid)?;
    let mut sampling = chat_sampling(
        &chat,
        SamplingDefaults::CHAT,
        parser.as_deref(),
        &tool_choice,
        tools.as_deref().unwrap_or_default(),
        chat.parallel_tool_calls,
        top_k,
        min_p,
        &state.server_args,
    )
    .map_err(Failure::invalid)?;
    if let Err(error) = apply_thinking_budget(&mut sampling, thinking_budget) {
        return Err(Failure::invalid(error.to_string()));
    }
    if tools_enabled
        && tools.iter().flatten().any(|tool| tool.strict == Some(true))
        && sampling.structural_tag.is_none()
        && sampling.json_schema.is_none()
    {
        return Err(unsupported("strict tools without a tool grammar"));
    }
    // Every cheap rejection has run by now; fetch URL image sources before
    // anything is submitted. A failed fetch is this route's 400.
    if let Some(mm) = mm.as_mut()
        && let Err(error) = crate::api_server::prefetch::prefetch(mm).await
    {
        return Err(Failure::invalid(error));
    }
    let uses_tool_call_structural_tag = sampling.structural_tag.is_some();
    let parallel_tool_calls = chat.parallel_tool_calls.unwrap_or(true);
    let tool_choice = chat.tool_choice.clone();
    let model = chat.model.clone();
    let id = message_id();
    let rid = Rid::from_client(&format!("{id}-0"));
    let (text, input_ids) = prompt.into_inputs();
    let native = GenerateRequest {
        rid: rid.clone(),
        text,
        input_ids,
        tekken_output_controls: state.mistral5,
        mm,
        // The rendered template owns its special tokens (the chat rule).
        skip_special_tokens: true,
        require_reasoning,
        sampling_params: sampling,
        stream,
        ..Default::default()
    };
    let mut guard = AbortGuard::new_empty(state.senders.clone());
    // `stream: false` here picks only the error shape: nothing is committed
    // until the SSE body starts, so a shutting-down inbox answers as a plain
    // HTTP 503 (`overloaded_error`) rather than a 200 plus an error frame. The
    // submitted request keeps its own stream flag.
    let rx = match submit_generation(state, native, false, &mut guard).await {
        Ok(rx) => rx,
        Err(response) => return Err(Failure::from_openai(response).await),
    };
    Ok(Turn {
        options: ReplyOptions {
            // Claude Code requests progress updates, a distinct channel that
            // Flash-Next does not emit. Never substitute its raw reasoning.
            omit_thinking: matches!(
                decoded.raw["thinking"]["display"].as_str(),
                Some("omitted" | "updates")
            ),
            stop_sequences: decoded.request.stop_sequences.clone().unwrap_or_default(),
        },
        id,
        model,
        created: unix_seconds_u32(),
        rid,
        rx,
        guard,
        parser,
        reasoning_parser,
        tool_choice,
        uses_tool_call_structural_tag,
        parallel_tool_calls,
        tools,
        report_prompt_cache: state.server_args.enable_cache_report,
    })
}

impl Turn {
    /// The unary reply: the chat route's own fold, restated as an Anthropic
    /// message — trace block, then text, then one `tool_use` block per call.
    async fn unary(self) -> Response {
        let mut response = unary_chat(
            vec![(0usize, self.rid, self.rx)],
            self.guard,
            self.id.clone(),
            self.model.clone(),
            self.created,
            false,
            self.parser,
            self.reasoning_parser,
            self.tools,
            self.parallel_tool_calls,
            None,
            self.report_prompt_cache,
            // No token-id echo on the Anthropic route: chat's response fields.
            false,
            Vec::new(),
        )
        .await;
        if !response.status().is_success() {
            return Failure::from_openai(response).await.respond();
        }
        let native = response.extensions_mut().remove::<FinishReason>();
        // No limit of this adapter's own: this is the server's OWN successful
        // chat reply being read back, and a long answer is not a reason to answer
        // 500. `Limited` grows as frames arrive, so the bound is a formality, and
        // what a client may still SEND stays under the router's own body limit.
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap_or_default();
        let Ok(chat) = serde_json::from_slice::<Value>(&body) else {
            return Failure::from_status(StatusCode::INTERNAL_SERVER_ERROR, "unreadable reply")
                .respond();
        };
        Json(convert_message(
            &chat,
            &self.id,
            &self.model,
            &self.options,
            native.as_ref(),
        ))
        .into_response()
    }

    /// The streamed reply: the chat chunk stream re-shaped into the Anthropic
    /// event sequence. A failure after the first event rides the stream as an
    /// `error` event, and the sequence still closes.
    fn events(self) -> impl Stream<Item = AnthropicStreamEvent> + Send + 'static {
        let (tx, rx) = oneshot::channel::<FinishReason>();
        let chunks = chat_event_stream(
            vec![(0usize, self.rid, self.rx)],
            self.guard,
            self.id.clone(),
            self.model.clone(),
            self.created,
            false,
            // The terminal event always carries usage, so the chat stream is
            // asked for it: the reply has no usage-less form.
            true,
            // Python's adapter sets `continuous_usage_stats` on the turn it builds
            // (`serving.py`), so the snapshot rides every content frame and
            // `message_start` can state the prompt the scheduler measured.
            true,
            self.parser,
            self.reasoning_parser,
            self.tools,
            self.tool_choice,
            self.uses_tool_call_structural_tag,
            self.parallel_tool_calls,
            None,
            Some(tx.into()),
            self.report_prompt_cache,
        );
        anthropic_events(chunks, self.id, self.model, self.options, rx)
    }
}

/// The chat usage payload → Anthropic usage. A null (or absent) payload states
/// nothing, and so answers as nothing said rather than as a bill of zero. Python
/// subtracts the cached prompt tokens from `input_tokens` and reports them as
/// `cache_read_input_tokens`. The chat route puts those tokens in
/// `prompt_tokens_details` only under `--enable-cache-report` (see
/// `completion_usage`), which is why this reads the split out of the payload
/// rather than assuming it: with the flag off it is absent here too, and
/// `input_tokens` stays the whole prompt.
fn usage_from_chat(usage: Option<&Value>, force_zero_output: bool) -> AnthropicUsage {
    // A null column is the wire's way of saying nothing (`usage` is not skipped
    // when absent), and nothing must not read as a measured zero.
    let Some(usage) = usage.filter(|usage| !usage.is_null()) else {
        return AnthropicUsage::default();
    };
    let read = |key: &str| usage.get(key).and_then(Value::as_u64).unwrap_or(0) as u32;
    let cached = usage
        .get("prompt_tokens_details")
        .and_then(|details| details.get("cached_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32;
    AnthropicUsage {
        input_tokens: read("prompt_tokens").saturating_sub(cached),
        output_tokens: if force_zero_output {
            0
        } else {
            read("completion_tokens")
        },
        cache_creation_input_tokens: None,
        cache_read_input_tokens: (cached > 0).then_some(cached),
    }
}

impl ReplyOptions {
    /// A tool parser may recover a call even from a truncated response. Keep
    /// the native cap and explicit client stops ahead of Chat's tool_calls.
    /// Template stops and EOS tokens retain the ordinary Chat interpretation.
    fn stop(
        &self,
        finish: Option<&str>,
        native: Option<&FinishReason>,
    ) -> (AnthropicStopReason, Option<String>) {
        if native.and_then(FinishReason::kind_name) == Some("length") || finish == Some("length") {
            return (AnthropicStopReason::MaxTokens, None);
        }
        if let Some(Matched::Str(sequence)) = native.and_then(FinishReason::matched)
            && self.stop_sequences.contains(sequence)
        {
            return (AnthropicStopReason::StopSequence, Some(sequence.clone()));
        }
        let reason = if finish == Some("tool_calls") {
            AnthropicStopReason::ToolUse
        } else {
            AnthropicStopReason::EndTurn
        };
        (reason, None)
    }
}

/// Python's `_convert_response`.
fn convert_message(
    chat: &Value,
    id: &str,
    model: &str,
    options: &ReplyOptions,
    native: Option<&FinishReason>,
) -> AnthropicMessageResponse {
    let choice = chat.get("choices").and_then(|choices| choices.get(0));
    let message = choice.and_then(|choice| choice.get("message"));
    let mut content = Vec::new();
    let reasoning = message
        .and_then(|message| message.get("reasoning_content"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !options.omit_thinking && !reasoning.is_empty() {
        content.push(thinking_block(reasoning));
    }
    let text = match message.and_then(|message| message.get("content")) {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    };
    if !text.is_empty() {
        content.push(AnthropicResponseContentBlock::Text {
            text,
            citations: None,
        });
    }
    for call in message
        .and_then(|message| message.get("tool_calls"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let function = call.get("function");
        let name = function
            .and_then(|function| function.get("name"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let arguments = function
            .and_then(|function| function.get("arguments"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        content.push(AnthropicResponseContentBlock::ToolUse {
            id: call
                .get("id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
                .map_or_else(new_tool_id, str::to_owned),
            name: name.clone(),
            input: tool_input(&name, arguments),
        });
    }
    if content.is_empty() {
        content.push(AnthropicResponseContentBlock::Text {
            text: String::new(),
            citations: None,
        });
    }
    let finish = choice.and_then(|choice| choice["finish_reason"].as_str());
    let (reason, stop_sequence) = options.stop(finish, native);
    AnthropicMessageResponse {
        id: id.to_owned(),
        object_type: "message".to_string(),
        role: "assistant".to_string(),
        content,
        model: model.to_owned(),
        stop_reason: Some(reason),
        stop_sequence,
        usage: usage_from_chat(chat.get("usage"), false),
    }
}

/// Tool arguments as an object; invalid JSON becomes `{}` with a warning, as
/// Python does, so a broken call is never mistaken for a real one.
fn tool_input(name: &str, arguments: &str) -> Value {
    serde_json::from_str::<Value>(arguments)
        .ok()
        .filter(Value::is_object)
        .unwrap_or_else(|| {
            tracing::warn!(
                tool = name,
                "tool emitted invalid JSON arguments; defaulting to empty input"
            );
            json!({})
        })
}

// ---------------------------------------------------------------------------
// count_tokens
// ---------------------------------------------------------------------------

/// The rendered prompt's token count, without generating: the same translation,
/// the same render, and the same tokenizer the tokenizer pool would encode with.
async fn count(
    state: &Arc<AppState>,
    counts: &Arc<Semaphore>,
    decoded: &Decoded,
    mm_context: Option<ContextSlot>,
) -> Result<AnthropicCountTokensResponse, Failure> {
    let Some(tokenizer) = state.tokenizer.as_ref() else {
        // `skip_tokenizer_init` already disabled chat, so this is the refusal
        // the messages route makes at its own template gate.
        return Err(Failure::invalid("this model has no usable chat template"));
    };
    let Translation {
        chat,
        kwargs,
        raw_tools,
        ..
    } = translate(state, &decoded.request, decoded)?;
    // The encode is CPU-bound work, like the tokenizer pool's own, so it runs on
    // the blocking pool rather than the async HTTP worker: a large prompt must
    // not stall the runtime that answers the rest of the API. Take the shared
    // slot BEFORE the render, so a crowd of counts queues on cheap translated
    // requests rather than on prompts already rendered and resident, and move the
    // owned permit into the blocking task so it is held to the encode's real
    // completion — even if this handler is dropped on a client disconnect while
    // that encode still runs.
    let permit = counts
        .clone()
        .acquire_owned()
        .await
        .expect("the count semaphore is never closed");
    // Native rendering does the encode itself. Keep that CPU work under
    // the same blocking-pool and cancellation rules as text tokenization.
    let (permit, prepared) = if state.mistral5 {
        let state = Arc::clone(state);
        tokio::task::spawn_blocking(move || {
            (
                permit,
                prepare_chat_with_media(&state, chat, kwargs, raw_tools),
            )
        })
        .await
        .map_err(|_| Failure::from_status(StatusCode::INTERNAL_SERVER_ERROR, "count failed"))?
    } else {
        (
            permit,
            prepare_chat_with_media(state, chat, kwargs, raw_tools),
        )
    };
    let (_chat, prompt, mut mm) = match prepared {
        Ok(prepared) => prepared,
        Err(response) => return Err(Failure::from_openai(response).await),
    };
    // The native sequence includes its own BOS. Submission bypasses the
    // text tokenizer and never strips that prefix.
    if mm.is_none()
        && let ChatPrompt::NativeIds(ids) = &prompt
    {
        return Ok(AnthropicCountTokensResponse {
            input_tokens: u32::try_from(ids.len()).unwrap_or(u32::MAX),
        });
    }
    // Images count only against a ready processor, and it is taken before any
    // network I/O so a doomed request never fetches. Text requests never
    // touch it. The permit stays held across the fetch and the blocking
    // encode, exactly as before.
    let processor = mm_context
        .as_ref()
        .and_then(|slot| slot.get())
        .and_then(std::sync::Weak::upgrade);
    if mm.is_some() && processor.is_none() {
        return Err(Failure::invalid(
            "count_tokens requires a ready image processor for images",
        ));
    }
    // URL sources must be in memory before counting, exactly as before a
    // generation; a failed fetch is this route's 400.
    if let Some(mm) = mm.as_mut()
        && let Err(error) = crate::api_server::prefetch::prefetch(mm).await
    {
        return Err(Failure::invalid(error));
    }
    let tokenizer = tokenizer.clone();
    let counted = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        if let Some(mm) = mm {
            let context = processor.expect("checked against `mm` before the fetch above");
            // The adapter accepts inline and prefetched images. The worker's
            // output is already the final token sequence, including any
            // automatic prefix.
            let (text, input_ids) = prompt.into_inputs();
            let output = context
                .preprocess(MmWorkItem {
                    text,
                    input_ids,
                    image_data: mm.image_data,
                    image_slots: mm.image_slots,
                    prefetched: mm.prefetched,
                    ..Default::default()
                })
                .map_err(Failure::invalid)?;
            return Ok(AnthropicCountTokensResponse {
                input_tokens: u32::try_from(output.input_ids.len()).unwrap_or(u32::MAX),
            });
        }
        let ChatPrompt::Text(prompt) = prompt else {
            unreachable!("native prompts were counted before text tokenization");
        };
        let ids = tokenizer.encode(&prompt).map_err(|error| {
            let status =
                StatusCode::from_u16(error.http_status()).unwrap_or(StatusCode::BAD_REQUEST);
            Failure::from_status(status, error.to_string())
        })?;
        // What a generation of this same prompt is charged: the pool strips the
        // post-processor's auto-added specials from a template-rendered prompt
        // (`skip_special_tokens`), so the count has to strip them too.
        // ponytail: probes `encode("")` per call; cache it on the state if this
        // route ever earns a field for it.
        let specials = tokenizer.auto_specials();
        let stripped = usize::from(ids.starts_with(&specials)) * specials.len();
        Ok::<_, Failure>(AnthropicCountTokensResponse {
            input_tokens: u32::try_from(ids.len() - stripped).unwrap_or(u32::MAX),
        })
    })
    .await
    // The blocking worker panicked: Anthropic's generic 500, never the detail.
    .map_err(|_| Failure::from_status(StatusCode::INTERNAL_SERVER_ERROR, "count failed"))?;
    counted
}

// ---------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------

/// A thinking block with no signature field: the typed variant always serializes
/// one, and an absent signature is what Anthropic reads as unsigned thinking,
/// while an empty string is a signature that verifies to nothing (Python omits it
/// for exactly that reason). The union's pass-through arm carries the wire shape.
fn thinking_block(thinking: &str) -> AnthropicResponseContentBlock {
    AnthropicResponseContentBlock::Other(json!({"type": "thinking", "thinking": thinking}))
}

/// One frame of the Anthropic event stream: the event's `type` is its SSE event
/// name. The one thing the typed shape cannot say is trimmed here, at the wire:
/// Python's terminal `message_delta` usage carries the output count alone (its
/// `_anthropic_usage_from_openai(usage, include_input=False)` plus
/// `exclude_none`), because `message_start` already stated the prompt and a client
/// folds usage across frames. The pinned `AnthropicUsage` requires `input_tokens`,
/// so the JSON object is narrowed at this boundary rather than by the type or by
/// a serializer change that would reach every other frame.
fn sse_event(event: &AnthropicStreamEvent) -> Event {
    let mut payload = serde_json::to_value(event).expect("an Anthropic event serializes");
    let name = payload
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("error")
        .to_owned();
    if name == "message_delta" {
        if let Some(usage) = payload.get_mut("usage").and_then(Value::as_object_mut) {
            usage.retain(|key, _| key == "output_tokens");
        }
    }
    Event::default().event(name).data(payload.to_string())
}

/// The state of one streamed message: Python's closure variables.
struct StreamState {
    options: ReplyOptions,
    id: String,
    model: String,
    index: u32,
    open: Option<&'static str>,
    started: bool,
    had_content: bool,
    finish_reason: Option<String>,
    final_usage: Option<AnthropicUsage>,
}

impl StreamState {
    fn message_start(&self, usage: Option<&Value>) -> AnthropicStreamEvent {
        AnthropicStreamEvent::MessageStart {
            message: AnthropicMessageResponse {
                id: self.id.clone(),
                object_type: "message".to_string(),
                role: "assistant".to_string(),
                content: Vec::new(),
                model: self.model.clone(),
                stop_reason: None,
                stop_sequence: None,
                // The usage on this frame is the snapshot the shared stream
                // attaches to it, so the prompt count here is the scheduler's own;
                // only the OUTPUT stays zero, because the turn is not over and the
                // `message_delta` carries the real count.
                usage: usage_from_chat(usage, true),
            },
        }
    }

    fn ensure_started(&mut self, usage: Option<&Value>) -> Vec<AnthropicStreamEvent> {
        if self.started {
            return Vec::new();
        }
        self.started = true;
        vec![self.message_start(usage)]
    }

    fn close_block(&mut self) -> Vec<AnthropicStreamEvent> {
        if self.open.take().is_none() {
            return Vec::new();
        }
        let stop = AnthropicStreamEvent::ContentBlockStop { index: self.index };
        self.index += 1;
        vec![stop]
    }

    /// Open a block of `kind`, closing the current one when it differs or when
    /// `force_new` — every tool call owns its own block, or the second call's
    /// argument fragments would append to the first call's JSON.
    fn ensure_block(
        &mut self,
        kind: &'static str,
        block: AnthropicResponseContentBlock,
        force_new: bool,
    ) -> Vec<AnthropicStreamEvent> {
        let mut events = Vec::new();
        if self.open.is_some() && (force_new || self.open != Some(kind)) {
            events.extend(self.close_block());
        }
        if self.open.is_none() {
            events.push(AnthropicStreamEvent::ContentBlockStart {
                index: self.index,
                content_block: block,
            });
            self.open = Some(kind);
        }
        events
    }

    fn delta(&self, delta: AnthropicDelta) -> AnthropicStreamEvent {
        AnthropicStreamEvent::ContentBlockDelta {
            index: self.index,
            delta,
        }
    }

    /// A terminal sequence that leaves the wire valid: `message_start` if
    /// missing, the open block closed, then `error` and `message_stop`. A strict
    /// SDK client rejects a `content_block_start` with no matching stop.
    fn flush_on_error(&mut self, kind: &str, message: &str) -> Vec<AnthropicStreamEvent> {
        let mut events = self.ensure_started(None);
        events.extend(self.close_block());
        events.push(AnthropicStreamEvent::Error {
            error: AnthropicErrorBody {
                error_type: kind.to_owned(),
                message: message.to_owned(),
            },
        });
        events.push(AnthropicStreamEvent::MessageStop {});
        events
    }

    /// The `[DONE]` handling: close, then `message_delta` and `message_stop`.
    fn finish(&mut self, native: Option<&FinishReason>) -> Vec<AnthropicStreamEvent> {
        let mut events = self.ensure_started(None);
        if !self.had_content && self.finish_reason.is_none() {
            // The backend dropped the stream silently: say so, rather than
            // reporting an empty message a client would read as an answer.
            tracing::warn!("stream produced no content and no finish_reason; emitting api_error");
            events.push(AnthropicStreamEvent::Error {
                error: AnthropicErrorBody {
                    error_type: "api_error".to_owned(),
                    message: "Backend produced no content".to_owned(),
                },
            });
            events.push(AnthropicStreamEvent::MessageStop {});
            return events;
        }
        events.extend(self.close_block());
        let (reason, stop_sequence) = self.options.stop(self.finish_reason.as_deref(), native);
        events.push(AnthropicStreamEvent::MessageDelta {
            delta: AnthropicMessageDeltaBody {
                stop_reason: Some(reason),
                stop_sequence,
            },
            usage: self
                .final_usage
                .take()
                .unwrap_or_else(|| usage_from_chat(None, true)),
        });
        events.push(AnthropicStreamEvent::MessageStop {});
        events
    }

    /// One OpenAI chat chunk's events. The chunk is read as JSON because it IS
    /// the chat stream's own serialized frame — re-typing it would make the
    /// shared path a copy of the wire rather than the source of it.
    fn chunk(&mut self, chunk: &Value) -> Vec<AnthropicStreamEvent> {
        let mut events = Vec::new();
        // Not merely `get`: every chat frame carries the key, with null in it when
        // the scheduler said nothing, and a null read as usage would both start
        // `message_start` on the role-only opener and fix its prompt count at zero.
        let usage = chunk.get("usage").filter(|usage| !usage.is_null());
        if usage.is_some() {
            self.final_usage = Some(usage_from_chat(usage, false));
        }
        // A frame with no choice can still carry the turn's measured usage — the
        // usage-only terminal frame of a stream that produced no content — and
        // that reading, not the empty delta, is what must open the message.
        let choice = chunk.get("choices").and_then(|choices| choices.get(0));
        if let Some(finish) = choice
            .as_ref()
            .and_then(|choice| choice.get("finish_reason"))
            .and_then(Value::as_str)
        {
            self.finish_reason = Some(finish.to_owned());
        }
        let delta = choice.as_ref().and_then(|choice| choice.get("delta"));
        // Content can ride the same chunk as the finish reason: returning on the
        // finish reason alone would drop the last fragment.
        let text = delta
            .and_then(|delta| delta.get("content"))
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty());
        let reasoning = delta
            .and_then(|delta| delta.get("reasoning_content"))
            .and_then(Value::as_str)
            .filter(|text| !self.options.omit_thinking && !text.is_empty());
        let calls = delta
            .and_then(|delta| delta.get("tool_calls"))
            .and_then(Value::as_array);
        let has_payload = text.is_some()
            || reasoning.is_some()
            || calls.as_ref().is_some_and(|calls| !calls.is_empty())
            || usage.is_some();
        // `message_start` waits for the first chunk that says something — a
        // payload or a measured usage — so neither a role-only opener nor a
        // finish-only frame (which carries no usage) fixes `input_tokens` at
        // zero for the whole reply. An immediate EOS's choice-less usage frame
        // therefore still opens the message with the prompt it measured; the
        // finish reason it arrived beside rides `message_delta`.
        if (has_payload || usage.is_some()) && !self.started {
            events.push(self.message_start(usage));
            self.started = true;
        }
        if !has_payload || choice.is_none() {
            return events;
        }
        if let Some(reasoning) = reasoning {
            events.extend(self.ensure_block("thinking", thinking_block(""), false));
            events.push(self.delta(AnthropicDelta::ThinkingDelta {
                thinking: reasoning.to_owned(),
            }));
            self.had_content = true;
        }
        for call in calls.into_iter().flatten() {
            let function = call.get("function");
            let name = function
                .and_then(|function| function.get("name"))
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty());
            let arguments = function
                .and_then(|function| function.get("arguments"))
                .and_then(Value::as_str)
                .filter(|arguments| !arguments.is_empty());
            if let Some(name) = name {
                let id = call
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|id| !id.is_empty())
                    .map_or_else(new_tool_id, str::to_owned);
                events.extend(self.ensure_block(
                    "tool_use",
                    AnthropicResponseContentBlock::ToolUse {
                        id,
                        name: name.to_owned(),
                        input: json!({}),
                    },
                    true,
                ));
                self.had_content = true;
                if let Some(arguments) = arguments {
                    events.push(self.delta(AnthropicDelta::InputJsonDelta {
                        partial_json: arguments.to_owned(),
                    }));
                }
            } else if let Some(arguments) = arguments {
                if self.open != Some("tool_use") {
                    tracing::warn!(
                        arguments,
                        "dropping tool_call argument delta with no open tool_use block"
                    );
                    continue;
                }
                events.push(self.delta(AnthropicDelta::InputJsonDelta {
                    partial_json: arguments.to_owned(),
                }));
                self.had_content = true;
            }
        }
        if let Some(text) = text {
            events.extend(self.ensure_block(
                "text",
                AnthropicResponseContentBlock::Text {
                    text: String::new(),
                    citations: None,
                },
                false,
            ));
            events.push(self.delta(AnthropicDelta::TextDelta {
                text: text.to_owned(),
            }));
            self.had_content = true;
        }
        events
    }
}

/// Python's `_generate_anthropic_stream`, over the chat stream's frames.
fn anthropic_events(
    chunks: impl Stream<Item = String> + Send + 'static,
    id: String,
    model: String,
    options: ReplyOptions,
    mut termination: oneshot::Receiver<FinishReason>,
) -> impl Stream<Item = AnthropicStreamEvent> + Send + 'static {
    async_stream::stream! {
        let mut state = StreamState {
            options,
            id,
            model,
            index: 0,
            open: None,
            started: false,
            had_content: false,
            finish_reason: None,
            final_usage: None,
        };
        futures::pin_mut!(chunks);
        while let Some(frame) = chunks.next().await {
            if frame == "[DONE]" {
                // The shared producer sent this before yielding the terminal
                // frame. A missing reason must never block a closing stream.
                let native = termination.try_recv().ok();
                for event in state.finish(native.as_ref()) {
                    yield event;
                }
                continue;
            }
            let Ok(payload) = serde_json::from_str::<Value>(&frame) else {
                let (kind, message) = upstream_error(&Value::Null);
                for event in state.flush_on_error(&kind, &message) {
                    yield event;
                }
                return;
            };
            // The chat stream's own error frame is a JSON object too, and it has
            // no `choices` to walk: forward its type and message rather than
            // closing over it as a chunk with nothing in it.
            if payload.get("error").is_some() {
                let (kind, message) = upstream_error(&payload);
                for event in state.flush_on_error(&kind, &message) {
                    yield event;
                }
                return;
            }
            for event in state.chunk(&payload) {
                yield event;
            }
        }
    }
}

/// The chat stream's error frame, `{"error": {"message", "code", …}}`.
fn upstream_error(payload: &Value) -> (String, String) {
    let Some(error) = payload.get("error").and_then(Value::as_object) else {
        // Unreadable, and so not an error the backend named for us.
        return ("api_error".to_owned(), "Stream processing error".to_owned());
    };
    let message = error
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("generation failed")
        .to_owned();
    let status = error
        .get("code")
        .and_then(Value::as_u64)
        .and_then(|code| u16::try_from(code).ok())
        .and_then(|code| StatusCode::from_u16(code).ok());
    let kind = status.map(error_type).unwrap_or("api_error");
    // A 5xx message is the scrubbed one, so no internal detail leaks.
    let message = if status.is_some_and(|status| status.is_server_error()) {
        "Internal server error".to_owned()
    } else {
        message
    };
    (kind.to_owned(), message)
}

#[cfg(test)]
mod tests;
