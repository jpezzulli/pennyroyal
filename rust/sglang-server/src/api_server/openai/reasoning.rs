//! Reasoning-content splitting for Chat Completions (`--reasoning-parser`).
//!
//! Mirrors the Python frontend (`sglang.srt.parser.reasoning_parser` +
//! `serving_chat._process_reasoning_stream`): when the
//! server was launched with `--reasoning-parser <name>` and the request keeps
//! `separate_reasoning=true`, the model's reasoning is delivered separately from
//! `content`. `stream_reasoning=false` holds that separate block to its boundary.
//!
//! The parser lifecycle (lazy build, per-frame incremental split, terminal
//! flush of *both* buffered columns) lives here so the endpoint cannot drop
//! the tail half.

use dynamo_parsers::reasoning::{
    ReasoningParser as _, ReasoningParserType, ReasoningParserWrapper,
};

/// A parser selection with the quote state of a continued Qwen3 reasoning
/// span. The prefix itself belongs to prompt preparation, never the output.
pub(in crate::api_server) struct ReasoningMode {
    name: Option<String>,
    initial_quotes: QuoteTracker,
    delivery: ReasoningDelivery,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum ReasoningDelivery {
    #[default]
    Live,
    Buffered,
    Content,
}

impl From<Option<String>> for ReasoningMode {
    fn from(name: Option<String>) -> Self {
        Self {
            name,
            initial_quotes: QuoteTracker::default(),
            delivery: ReasoningDelivery::Live,
        }
    }
}

impl ReasoningMode {
    pub(super) fn with_chat_delivery(
        mut self,
        separate: bool,
        stream: bool,
        tools_armed: bool,
    ) -> Self {
        if !separate {
            self.delivery = ReasoningDelivery::Content;
            if !tools_armed {
                self.name = None;
            }
        } else if !stream && self.enabled() {
            self.delivery = ReasoningDelivery::Buffered;
        }
        self
    }

    pub(super) fn deliver_as_content(&self) -> bool {
        self.delivery == ReasoningDelivery::Content
    }

    pub(super) fn suppress_empty_deltas(&self) -> bool {
        self.delivery != ReasoningDelivery::Live
    }

    pub(super) fn buffers_reasoning(&self) -> bool {
        self.delivery == ReasoningDelivery::Buffered
    }

    pub(super) fn continued_qwen3(prefix: &str) -> Self {
        let mut mode = Self::from(Some(QWEN3_PROMPT_OPENED.to_owned()));
        mode.initial_quotes.consume(prefix);
        mode
    }

    /// The Mistral5 v15 reasoning split: an OPTIONAL `[THINK]` opener (the model
    /// may answer with no reasoning block at all). Selected by the chat route for
    /// a Nano-v15 server in place of the Dynamo `mistral` parser, which forces
    /// reasoning from the first token (wrong for v15's optional block).
    pub(super) fn mistral5() -> Self {
        Self::from(Some(MISTRAL5_OPTIONAL.to_owned()))
    }

    pub(super) fn enabled(&self) -> bool {
        self.name.is_some()
    }

    pub(super) fn splitter(&self) -> ReasoningStreamSplitter {
        ReasoningStreamSplitter::with_delivery(
            self.name.as_deref(),
            self.initial_quotes.clone(),
            self.delivery,
        )
    }

    pub(super) fn split_unary(&self, text: &str, token_ids: &[i32]) -> (String, String) {
        split_unary(
            self.name.as_deref(),
            &self.initial_quotes,
            text,
            token_ids,
            self.deliver_as_content(),
        )
    }
}

/// Build the parser the Python `--reasoning-parser` name selects.
///
/// The names come from Python's `ReasoningParser.DetectorMap`, which differs
/// from the dynamo-parsers registry keys in a few spellings (deepseek-r1 vs
/// deepseek_r1, kimi_k2 vs kimi_k25, …) and has a few entries that Python maps
/// onto a forced-reasoning `<think>` parser (qwen3-thinking, minimax). Names
/// dynamo does not know (hunyuan, inkling, apertus2509, mimo, poolside_v1,
/// cohere_command4 — all tokenizer-driven parsers) fall through to the
/// registry, which warns and falls back to the non-forced Basic parser.
pub(super) fn build_reasoning_parser(server_name: &str) -> ReasoningParserWrapper {
    let name = match server_name {
        // Python DetectorMap spellings that differ from the dynamo registry keys.
        "deepseek-r1" | "step3p5" => "deepseek_r1",
        "kimi_k2" => "kimi_k25",
        "gpt-oss" => "gpt_oss",
        "nemotron_3" => "nemotron3",
        "interns1" => "qwen3",
        // Python forces reasoning for these; the R1 parser is the same
        // `<think>` / `</think>` configuration with `force_reasoning=true`.
        "qwen3-thinking" | "minimax" => "deepseek_r1",
        _ => server_name,
    };
    ReasoningParserType::get_reasoning_parser_from_name(name)
}

/// Split a completed generation's text into `(reasoning_text, normal_text)`
/// when `--reasoning-parser` selects a parser; otherwise the text passes
/// through untouched as normal text. Chat splits before tool-call parsing.
pub(super) fn split_reasoning_unary(
    name: Option<&str>,
    text: &str,
    token_ids: &[i32],
) -> (String, String) {
    split_unary(name, &QuoteTracker::default(), text, token_ids, false)
}

fn split_unary(
    name: Option<&str>,
    quotes: &QuoteTracker,
    text: &str,
    token_ids: &[i32],
    preserve_markers: bool,
) -> (String, String) {
    let Some(name) = name else {
        return (String::new(), text.to_owned());
    };
    if name == QWEN3_PROMPT_OPENED {
        // Same incremental state machine as streaming, fed in one frame.
        let mut opened = Qwen3PromptOpened::with_quotes(quotes.clone(), preserve_markers);
        let (mut reasoning, mut normal) = opened.push(text);
        let (tail_reasoning, tail_normal) = opened.finish();
        reasoning.push_str(&tail_reasoning);
        normal.push_str(&tail_normal);
        return (reasoning, normal);
    }
    if name == MISTRAL5_OPTIONAL {
        // v15 optional-[THINK] split, fed in one frame + terminal flush. A
        // content-delivery split keeps the think block's literal delimiters in
        // the content (streaming parity; review #2).
        let mut m = Mistral5Splitter::new(preserve_markers);
        let (mut reasoning, mut normal) = m.push(text);
        let (tr, tn) = m.finish();
        reasoning.push_str(&tr);
        normal.push_str(&tn);
        return (reasoning, normal);
    }
    let mut parser = build_reasoning_parser(name);
    let token_ids = token_ids
        .iter()
        .filter_map(|&id| u32::try_from(id).ok())
        .collect::<Vec<_>>();
    let split = parser.detect_and_parse_reasoning(text, &token_ids);
    let protected = if preserve_markers {
        restore_raw_reasoning(
            &mut text.to_owned(),
            split.reasoning_text,
            &split.normal_text,
            true,
        )
    } else {
        split.reasoning_text
    };
    (protected, split.normal_text)
}

/// Stateful reasoning split for one streaming response. Mirrors Python's
/// `reasoning_parser_dict` entries: the parser is built lazily on the first
/// content delta, each frame is split into `(reasoning, normal)` deltas, and
/// [`finish`](Self::finish) flushes the parser-buffered tail — *both* columns,
/// since the buffered text can sit in either one (e.g. MiniMax M3's
/// implicit-tool-start recovery holds the leading answer text until the think
/// opener or a tool marker establishes the mode, and releases it as normal
/// text at EOF).
#[derive(Default)]
pub(super) struct ReasoningStreamSplitter {
    name: Option<String>,
    parser: Option<ReasoningParserWrapper>,
    opened: Option<Qwen3PromptOpened>,
    mistral5: Option<Mistral5Splitter>,
    delivery: ReasoningDelivery,
    pending: String,
    close_prefix: usize,
}

impl ReasoningStreamSplitter {
    #[cfg(test)]
    fn new(name: Option<&str>) -> Self {
        Self::with_delivery(name, QuoteTracker::default(), ReasoningDelivery::Live)
    }

    fn with_delivery(
        name: Option<&str>,
        quotes: QuoteTracker,
        delivery: ReasoningDelivery,
    ) -> Self {
        Self {
            name: name.map(str::to_owned),
            opened: (name == Some(QWEN3_PROMPT_OPENED)).then(|| {
                Qwen3PromptOpened::with_quotes(quotes, delivery == ReasoningDelivery::Content)
            }),
            mistral5: (name == Some(MISTRAL5_OPTIONAL))
                .then(|| Mistral5Splitter::new(delivery == ReasoningDelivery::Content)),
            delivery,
            ..Self::default()
        }
    }

    /// Split one frame's text into `(reasoning_text, normal_text)` deltas.
    pub(super) fn split(&mut self, text: &str, token_ids: &[i32]) -> (String, String) {
        let (reasoning, normal) = self.split_live(text, token_ids);
        match self.delivery {
            ReasoningDelivery::Buffered => {
                let closed = match (self.opened.as_ref(), self.mistral5.as_ref()) {
                    (Some(opened), _) => !opened.in_reasoning,
                    (_, Some(m)) => !m.in_reasoning,
                    _ => self.conventional_think_closed(text, &reasoning),
                };
                self.pending.push_str(&reasoning);
                if closed || !normal.is_empty() {
                    (std::mem::take(&mut self.pending), normal)
                } else {
                    (String::new(), normal)
                }
            }
            ReasoningDelivery::Content
                if self.opened.is_none() && self.mistral5.is_none() && self.parser.is_some() =>
            {
                self.pending.push_str(text);
                let protected = restore_raw_reasoning(&mut self.pending, reasoning, &normal, false);
                (protected, normal)
            }
            _ => (reasoning, normal),
        }
    }

    fn split_live(&mut self, text: &str, token_ids: &[i32]) -> (String, String) {
        if let Some(opened) = self.opened.as_mut() {
            return opened.push(text);
        }
        if let Some(m) = self.mistral5.as_mut() {
            return m.push(text);
        }
        let Some(name) = self.name.as_deref() else {
            return (String::new(), text.to_owned());
        };
        let parser = self
            .parser
            .get_or_insert_with(|| build_reasoning_parser(name));
        let token_ids = token_ids
            .iter()
            .filter_map(|&id| u32::try_from(id).ok())
            .collect::<Vec<_>>();
        let split = parser.parse_reasoning_streaming_incremental(text, &token_ids);
        (split.reasoning_text, split.normal_text)
    }

    /// Flush the parser-buffered tail at stream end, releasing both columns.
    pub(super) fn finish(&mut self) -> (String, String) {
        if let Some(opened) = self.opened.take() {
            let (reasoning, normal) = opened.finish();
            return (self.finish_reasoning(reasoning, &normal), normal);
        }
        if let Some(m) = self.mistral5.take() {
            let (reasoning, normal) = m.finish();
            return (self.finish_reasoning(reasoning, &normal), normal);
        }
        let tail = self
            .parser
            .as_mut()
            .map(|parser| parser.finish_reasoning_stream())
            .unwrap_or_default();
        let reasoning = self.finish_reasoning(tail.reasoning_text, &tail.normal_text);
        (reasoning, tail.normal_text)
    }

    fn finish_reasoning(&mut self, reasoning: String, normal: &str) -> String {
        match self.delivery {
            ReasoningDelivery::Buffered => {
                self.pending.push_str(&reasoning);
                std::mem::take(&mut self.pending)
            }
            ReasoningDelivery::Content if self.parser.is_some() => {
                restore_raw_reasoning(&mut self.pending, reasoning, normal, true)
            }
            _ => reasoning,
        }
    }

    // Dynamo reports both text columns without a boundary event. Recognize
    // a conventional close on a marker-only step when the parser swallowed it.
    // The local Qwen parser reports its transition directly.
    fn conventional_think_closed(&mut self, text: &str, reasoning: &str) -> bool {
        let remaining = &THINK_CLOSE[self.close_prefix..];
        let closed = text.ends_with(THINK_CLOSE) || (self.close_prefix != 0 && text == remaining);
        self.close_prefix = if remaining.starts_with(text) && text.len() < remaining.len() {
            self.close_prefix + text.len()
        } else {
            (1..=text.len().min(THINK_CLOSE.len() - 1))
                .rev()
                .find(|&length| text.as_bytes().ends_with(&THINK_CLOSE.as_bytes()[..length]))
                .unwrap_or(0)
        };
        closed && !reasoning.ends_with(THINK_CLOSE)
    }
}

/// Preserve the bytes surrounding a verbatim reasoning prefix for parsers
/// whose API returns text rather than source spans. Only their original
/// `normal` output is eligible for tool parsing. The local prompt-opened
/// Qwen parser preserves markers directly at its authoritative boundaries.
fn restore_raw_reasoning(
    pending: &mut String,
    reasoning: String,
    normal: &str,
    end: bool,
) -> String {
    let past_open = if pending.starts_with(THINK_OPEN) && !reasoning.starts_with(THINK_OPEN) {
        THINK_OPEN.len()
    } else {
        0
    };
    let reasoning_end = if reasoning.is_empty() {
        0
    } else if let Some(offset) = pending[past_open..].find(&reasoning) {
        past_open + offset + reasoning.len()
    } else {
        pending.clear();
        return reasoning;
    };
    if !normal.is_empty() {
        let remaining = &pending[reasoning_end..];
        let rest = remaining.strip_prefix(THINK_CLOSE).unwrap_or(remaining);
        let offset = rest
            .find(normal)
            .map(|offset| remaining.len() - rest.len() + offset);
        let Some(offset) = offset.or_else(|| remaining.find(normal)) else {
            pending.clear();
            return reasoning;
        };
        let start = reasoning_end + offset;
        let rest = pending.split_off(start + normal.len());
        pending.truncate(start);
        return std::mem::replace(pending, rest);
    }
    if end || matches!(&pending[reasoning_end..], THINK_OPEN | THINK_CLOSE) {
        return std::mem::take(pending);
    }
    let rest = pending.split_off(reasoning_end);
    std::mem::replace(pending, rest)
}

/// Internal selector for the prompt-prefilled Qwen3 path: the generation
/// suffix already emitted the reasoning opener, so reasoning starts ON, and
/// a genuine tool envelope may interrupt it without an explicit reasoning
/// close. Chosen by the chat route's `reasoning_for_prompt`; the
/// existing named parsers and this module's public behavior are unchanged.
pub(super) const QWEN3_PROMPT_OPENED: &str = "qwen3-prompt-opened";
/// Selector for the Mistral5 v15 optional-`[THINK]` reasoning split.
pub(super) const MISTRAL5_OPTIONAL: &str = "mistral5-optional";

pub(super) const THINK_OPEN: &str = "\x3cthink\x3e";
pub(super) const THINK_CLOSE: &str = "\x3c/think\x3e";
const TOOL_CALL_OPEN: &str = "\x3ctool_call\x3e";
const FUNCTION_HEADER: &str = "\x3cfunction=";

/// Narrow port of the Python detector family's prompt-prefilled mode: a
/// streaming split of (reasoning, normal) that starts inside reasoning and
/// leaves reasoning on either an explicit close or a CONFIRMED tool-call
/// envelope (implicit close), never on a bare tag. A delimiter or function
/// header split across frames is held, and an envelope that never confirms —
/// bare tag, incomplete header, unterminated quoted example — stays reasoning
/// through `finish`. Markdown code spans and fences are tracked so a quoted
/// example tag cannot close the real block. The confirmed envelope (from the
/// tool opener onward) is emitted whole on the normal channel.
#[derive(Default)]
pub(super) struct Qwen3PromptOpened {
    buffer: String,
    in_reasoning: bool,
    quotes: QuoteTracker,
    preserve_markers: bool,
    /// Until decided, the buffer may still be a strict prefix of the opening
    /// delimiter (e.g. an empty or split first frame), and the swallow must
    /// wait — emitting early would leak a re-emitted opener.
    opener_swallowed: bool,
}

impl Qwen3PromptOpened {
    #[cfg(test)]
    fn new() -> Self {
        Self::with_quotes(QuoteTracker::default(), false)
    }

    fn with_quotes(quotes: QuoteTracker, preserve_markers: bool) -> Self {
        Self {
            buffer: String::new(),
            in_reasoning: true,
            quotes,
            preserve_markers,
            opener_swallowed: false,
        }
    }

    pub(super) fn push(&mut self, chunk: &str) -> (String, String) {
        let (mut reasoning, mut normal) = (String::new(), String::new());
        self.buffer.push_str(chunk);
        if self.in_reasoning && !self.opener_swallowed {
            if let Some(decision) = opener_swallow_decision(&self.buffer) {
                self.opener_swallowed = true;
                if decision {
                    // A model that re-emits the opener the prompt already wrote.
                    if self.preserve_markers {
                        reasoning.push_str(&self.buffer[..THINK_OPEN.len()]);
                    }
                    self.buffer = self.buffer[THINK_OPEN.len()..].to_owned();
                }
            }
        }
        loop {
            if !self.in_reasoning {
                normal.push_str(&std::mem::take(&mut self.buffer));
                break;
            }
            let quoted = self.quoted_flags();
            let buf = std::mem::take(&mut self.buffer);
            // Only tool starts are quote-masked. The explicit reasoning close
            // is real even right after a lone backtick, but never a payload's
            // own text; and it wins over an implicit tool transition (Python
            // `_find_think_end` + `_detect_and_parse_impl` order).
            let (tool_idx, confirmed) = scan_tool_start(&buf, &quoted);
            if let Some(end) = find_close_outside_payloads(&buf, tool_idx) {
                let prefix = buf[..end].to_owned();
                self.quotes.consume(&prefix);
                reasoning.push_str(&prefix);
                if self.preserve_markers {
                    reasoning.push_str(&buf[end..end + THINK_CLOSE.len()]);
                }
                self.buffer.push_str(&buf[end + THINK_CLOSE.len()..]);
                self.in_reasoning = false;
                continue;
            }
            match (tool_idx, confirmed) {
                // Confirmed envelope with no close: implicit close at the
                // opening tag, which belongs to the normal channel.
                (Some(idx), Some(true)) => {
                    let prefix = buf[..idx].to_owned();
                    self.quotes.consume(&prefix);
                    reasoning.push_str(&prefix);
                    self.buffer.push_str(&buf[idx..]);
                    self.in_reasoning = false;
                    continue;
                }
                // Payload undecided (split or incomplete header): hold from
                // the opening tag; it flushes as reasoning at EOF.
                (Some(idx), None) => {
                    let prefix = buf[..idx].to_owned();
                    self.quotes.consume(&prefix);
                    reasoning.push_str(&prefix);
                    self.buffer.push_str(&buf[idx..]);
                    break;
                }
                // Rejected tags are plain reasoning content; fall through and
                // emit them (minus a partial sentinel tail).
                _ => {
                    let hold = tail_marker_hold(&buf);
                    let cut = buf.len() - hold;
                    let prefix = buf[..cut].to_owned();
                    self.quotes.consume(&prefix);
                    reasoning.push_str(&prefix);
                    self.buffer.push_str(&buf[cut..]);
                    break;
                }
            }
        }
        (reasoning, normal)
    }

    pub(crate) fn finish(self) -> (String, String) {
        if self.in_reasoning {
            (self.buffer, String::new())
        } else {
            (String::new(), self.buffer)
        }
    }

    /// Byte-indexed quote flags for the current buffer, computed from a
    /// snapshot: buffered-but-unevaluated text must not commit quote state
    /// until it is emitted.
    fn quoted_flags(&self) -> Vec<bool> {
        let mut tracker = self.quotes.clone();
        let mut flags = vec![false; self.buffer.len()];
        for (index, ch) in self.buffer.char_indices() {
            if tracker.advance(ch) {
                for slot in &mut flags[index..index + ch.len_utf8()] {
                    *slot = true;
                }
            }
        }
        flags
    }
}

/// Tri-state payload check after the tool opener (Python
/// `Qwen3Detector._tool_start_confirmed`): Some(true) genuine envelope,
/// Some(false) reject (keep reasoning), None undecided (hold). A JSON payload
/// is decided on the FIRST value in the remainder — `raw_decode` semantics —
/// so a completed example object followed by the closing tool tag rejects
/// instead of being held; only an unfinished value (`is_eof`) may buffer.
fn confirm_payload(after: &str) -> Option<bool> {
    let after = after.trim_start_matches([' ', '\t', '\r', '\n']);
    if after.is_empty() {
        return None;
    }
    if after.starts_with('{') {
        let mut values = serde_json::Deserializer::from_str(after).into_iter::<serde_json::Value>();
        return match values.next() {
            Some(Ok(serde_json::Value::Object(map))) => Some(
                map.get("name")
                    .and_then(|value| value.as_str())
                    .is_some_and(|name| !name.is_empty()),
            ),
            Some(Ok(_)) => Some(false),
            Some(Err(error)) if error.is_eof() => None,
            Some(Err(_)) => Some(false),
            None => None,
        };
    }
    function_header_confirmed(after)
}

fn function_header_confirmed(after: &str) -> Option<bool> {
    // Byte-prefix compare in both directions: a UTF-8 multi-byte character
    // may straddle the header's length, and slicing `after` there would
    // panic on a character boundary.
    let header = FUNCTION_HEADER.as_bytes();
    let bytes = after.as_bytes();
    let common = bytes.len().min(header.len());
    if bytes[..common] != header[..common] {
        return Some(false);
    }
    if bytes.len() < header.len() {
        return None;
    }
    let rest = &after[header.len()..];
    let name_end = rest.find('\x3e');
    let partial = &rest[..name_end.unwrap_or(rest.len())];
    if partial.is_empty() {
        return if name_end.is_none() {
            None
        } else {
            Some(false)
        };
    }
    if partial
        .chars()
        .any(|c| c.is_whitespace() || matches!(c, '\x3c' | '\x3e' | '='))
    {
        return Some(false);
    }
    name_end.map(|_| true)
}

/// A confirmed envelope's payload extent (Python `_tool_payload_spans`): a
/// complete function body up to and including its closing marker, or a
/// complete JSON value. `None` end means the payload is still growing (or was
/// undecided), so everything from `start` on is still payload.
fn tool_payload_end(remainder: &str) -> Option<usize> {
    let bytes = remainder.as_bytes();
    let mut start = TOOL_CALL_OPEN.len();
    while start < bytes.len() && matches!(bytes[start], b' ' | b'\t' | b'\r' | b'\n') {
        start += 1;
    }
    let after = &remainder[start..];
    if after.starts_with('{') {
        let mut values = serde_json::Deserializer::from_str(after).into_iter::<serde_json::Value>();
        return match values.next() {
            Some(Ok(_)) => Some(start + values.byte_offset()),
            // Unfinished (or undecided) payload: the span runs to the end.
            _ => None,
        };
    }
    let function_end = after.find("\x3c/function\x3e")?;
    Some(start + function_end + "\x3c/function\x3e".len())
}

/// First tool opening whose payload is not rejected (Python
/// `_find_tool_start`): returns the index with its tri-state confirmation.
fn scan_tool_start(text: &str, quoted: &[bool]) -> (Option<usize>, Option<bool>) {
    let mut search = 0usize;
    while let Some(idx) = find_unquoted(text, quoted, TOOL_CALL_OPEN, search) {
        let confirmed = confirm_payload(&text[idx + TOOL_CALL_OPEN.len()..]);
        if confirmed == Some(false) {
            search = idx + TOOL_CALL_OPEN.len();
            continue;
        }
        return (Some(idx), confirmed);
    }
    (None, None)
}

/// Payload spans from the first viable tool opening onward (Python
/// `_tool_payload_spans`). Markdown masking applies to that first opening
/// only (the caller's quote-masked scan found it); later tool tags are
/// located plainly, so backticks inside a real parameter value cannot hide a
/// following call.
fn payload_spans(text: &str, search_from: usize) -> Vec<(usize, Option<usize>)> {
    let mut spans = Vec::new();
    let mut search = search_from;
    while let Some(start) = find_plain(text, TOOL_CALL_OPEN, search) {
        let remainder = &text[start..];
        match confirm_payload(&remainder[TOOL_CALL_OPEN.len()..]) {
            Some(false) => {
                search = start + TOOL_CALL_OPEN.len();
                continue;
            }
            confirmed => {
                let end = confirmed
                    .filter(|confirmed| *confirmed)
                    .and_then(|_| tool_payload_end(remainder))
                    .map(|relative| start + relative);
                spans.push((start, end));
                let Some(absolute) = end else {
                    return spans;
                };
                search = absolute;
            }
        }
    }
    spans
}

fn find_close_outside_payloads(text: &str, first_tool: Option<usize>) -> Option<usize> {
    let Some(tool_idx) = first_tool else {
        return find_plain(text, THINK_CLOSE, 0);
    };
    let spans = payload_spans(text, tool_idx);
    let mut search = 0usize;
    while let Some(idx) = find_plain(text, THINK_CLOSE, search) {
        // Both span bounds must hold: a close BEFORE any completed payload is
        // authoritative (no `start <= idx` alone with a dangling open span).
        let inside = spans
            .iter()
            .any(|(start, end)| *start <= idx && end.is_none_or(|limit| idx < limit));
        if !inside {
            return Some(idx);
        }
        search = idx + THINK_CLOSE.len();
    }
    None
}

/// Whether a reasoning frame starts with a re-emitted opening delimiter.
/// `None` while the buffer is still a strict prefix of it (or empty): the
/// swallow waits rather than risking a leak.
fn opener_swallow_decision(buffer: &str) -> Option<bool> {
    let bytes = buffer.as_bytes();
    let open = THINK_OPEN.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    if bytes.len() < open.len() {
        // Still a strict prefix of the delimiter: the decision must wait.
        return if open.starts_with(bytes) {
            None
        } else {
            Some(false)
        };
    }
    Some(bytes[..open.len()] == *open)
}

/// Longest buffer tail that is a strict prefix of one of the sentinels; held
/// back so a delimiter split across frames cannot leak into either channel.
fn tail_marker_hold(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut best = 0usize;
    for marker in [THINK_CLOSE, TOOL_CALL_OPEN, THINK_OPEN, FUNCTION_HEADER] {
        let m = marker.as_bytes();
        for n in 1..=bytes.len().min(m.len() - 1) {
            if bytes[bytes.len() - n..] == m[..n] {
                best = best.max(n);
            }
        }
    }
    best
}

fn find_unquoted(text: &str, quoted: &[bool], needle: &str, from: usize) -> Option<usize> {
    let mut search = from;
    while let Some(offset) = text.get(search..)?.find(needle) {
        let start = search + offset;
        let end = start + needle.len();
        if quoted[start..end].iter().any(|&is_quoted| is_quoted) {
            search = start + needle.len();
            continue;
        }
        return Some(start);
    }
    None
}

fn find_plain(text: &str, needle: &str, from: usize) -> Option<usize> {
    text.get(from..)
        .and_then(|rest| rest.find(needle).map(|at| from + at))
}

#[derive(Clone, Default)]
struct QuoteTracker {
    inline_ticks: usize,
    fence: Option<char>,
    fence_length: usize,
    closing_fence: bool,
    line_indent: usize,
    escaped: bool,
    run_marker: Option<char>,
    run_length: usize,
    run_at_line_start: bool,
}

impl QuoteTracker {
    fn advance(&mut self, c: char) -> bool {
        if let Some(marker) = self.run_marker {
            if c != marker {
                // An active fence only considers its matching closing run:
                // no nested inline spans, no fence replacement.
                if self.fence.is_some() {
                    if marker == self.fence.unwrap()
                        && self.run_at_line_start
                        && self.run_length >= self.fence_length
                    {
                        self.closing_fence = true;
                    }
                } else if self.inline_ticks != 0 {
                    if marker == '`' && self.run_length == self.inline_ticks {
                        self.inline_ticks = 0;
                    }
                } else if self.run_at_line_start && self.run_length >= 3 {
                    self.fence = Some(marker);
                    self.fence_length = self.run_length;
                } else if marker == '`' {
                    self.inline_ticks = self.run_length;
                }
                self.run_marker = None;
                self.run_length = 0;
            }
        }
        if self.closing_fence && !(c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            self.closing_fence = false;
        }
        let mut quoted = self.inline_ticks != 0 || self.fence.is_some();
        if (c == '`' || c == '~') && !(self.escaped && !quoted) {
            // Python's run-start rule verbatim: extend the active run, else
            // start one on a backtick (always) or a tilde (only outside an
            // inline span and, for a fence-less line-indented context, per
            // the indent rule); a tilde fence must be able to start a fresh
            // run so it can still close. Nested-state suppression lives in
            // the run-RESOLUTION chain above, which inside an active fence
            // only considers the matching closing marker.
            if self.run_marker == Some(c) {
                self.run_length += 1;
            } else if c == '`'
                || (self.inline_ticks == 0 && (self.fence == Some('~') || self.line_indent <= 3))
            {
                self.run_marker = Some(c);
                self.run_length = 1;
                self.run_at_line_start = self.line_indent <= 3;
            }
            quoted = quoted || self.run_marker.is_some();
        }
        // Backslashes escape an opener only outside code.
        self.escaped = c == '\\' && !self.escaped && !quoted;
        if c == '\n' {
            if self.closing_fence {
                self.fence = None;
                self.closing_fence = false;
            }
            self.line_indent = 0;
        } else if c == ' ' && self.line_indent <= 3 {
            self.line_indent += 1;
        } else {
            self.line_indent = 4;
        }
        quoted
    }

    fn consume(&mut self, text: &str) {
        for c in text.chars() {
            self.advance(c);
        }
    }
}

/// Mistral5 v15 optional-`[THINK]…[/THINK]` reasoning split, streamed over the
/// detokenizer's control-marked output (`tekken::ctrl`).
///
/// The delimiters are **control events** (ESC+`H` / ESC+`h`, emitted only for
/// the structural token ids), not string matches: a model-produced literal
/// `[THINK]` — in prose or inside a JSON tool argument, which the BPE encodes
/// as plain text — can neither open nor close a reasoning span (review #1).
/// Unlike the Dynamo `mistral` parser (forced reasoning from the first token)
/// or the prompt-opened Qwen machine, v15 starts OUTSIDE reasoning and enters
/// only on an explicit opener. It leaves on a closer, or implicitly on a
/// `[TOOL_CALLS]` control marker, which is passed through to the tool stage.
/// A split marker can only ever be the two-char introducer, held across
/// frames; escaped introducers in text (`ESC ESC`) unfold to one literal ESC
/// in both columns.
pub(crate) struct Mistral5Splitter {
    /// A trailing introducer held for the next frame's marker byte.
    esc: bool,
    in_reasoning: bool,
    /// `separate_reasoning=false`: the think block is delivered *inside* the
    /// content as literal `[THINK]`/`[/THINK]` text (what a non-splitting
    /// client reads from every other parser's raw text), so the delimiters are
    /// not consumed here — they flow to the tool stage, which releases them as
    /// the model's own literal spellings (review #2).
    preserve_markers: bool,
}

impl Mistral5Splitter {
    pub(crate) fn new(preserve_markers: bool) -> Self {
        Self {
            esc: false,
            in_reasoning: false,
            preserve_markers,
        }
    }

    /// Consume one control-marked delta.
    ///
    /// **The content lane keeps the escaped encoding verbatim.** This stage is
    /// not its final consumer — the tool jail is — and the jail unfolds
    /// `ESC`-pairs exactly once. Collapsing `ESC ESC` here (the first cut did)
    /// re-exposed `ESC T` to the jail and let model *text* merely containing
    /// U+E000 + "Techo..." forge a structured call (review #1). The reasoning
    /// lane is terminal here, so only its escapes unfold.
    pub(crate) fn push(&mut self, chunk: &str) -> (String, String) {
        use super::mistral5::ARGS_OPEN;
        use crate::tokenizer_manager::tekken::ctrl;
        let mut reasoning = String::new();
        let mut normal = String::new();
        for c in chunk.chars() {
            if self.esc {
                self.esc = false;
                let open = !self.preserve_markers;
                match (self.in_reasoning, c) {
                    // Explicit delimiters: consumed only when the reasoning
                    // column is separate (an unmatched closer, preserved-mode
                    // opener and all other sequences reach the tool stage).
                    (false, ctrl::THINK) if open => self.in_reasoning = true,
                    (true, ctrl::END_THINK) => self.in_reasoning = false,
                    // A call marker closes reasoning implicitly and must reach
                    // the tool stage either way.
                    (_, ctrl::TOOL_CALLS) => {
                        self.in_reasoning = false;
                        normal.push(ctrl::ESC);
                        normal.push(ctrl::TOOL_CALLS);
                    }
                    // Stray ARGS: content for the tool stage, literal text
                    // inside a think body. A nested opener inside a body is a
                    // no-op (mistral-common: first closer wins).
                    (false, ctrl::ARGS) => {
                        normal.push(ctrl::ESC);
                        normal.push(ctrl::ARGS);
                    }
                    (true, ctrl::ARGS) => reasoning.push_str(ARGS_OPEN),
                    (true, ctrl::THINK) if open => {}
                    // An escaped introducer unfolds only in the terminal
                    // reasoning lane; the content lane keeps the pair for the
                    // single unfolding in the tool stage. Any other pair is
                    // released verbatim (defensive — the encoder emits neither).
                    (true, ctrl::ESC) => reasoning.push(ctrl::ESC),
                    (false, ctrl::ESC) => {
                        normal.push(ctrl::ESC);
                        normal.push(ctrl::ESC);
                    }
                    (true, other) => {
                        reasoning.push(ctrl::ESC);
                        reasoning.push(other);
                    }
                    (false, other) => {
                        normal.push(ctrl::ESC);
                        normal.push(other);
                    }
                }
                continue;
            }
            if c == ctrl::ESC {
                self.esc = true;
                continue;
            }
            if self.in_reasoning {
                reasoning.push(c);
            } else {
                normal.push(c);
            }
        }
        (reasoning, normal)
    }

    pub(super) fn finish(self) -> (String, String) {
        // The body of an unclosed think has already streamed as reasoning; only
        // a dangling introducer (defensive — the encoder completes every one)
        // needs releasing into the current column.
        let tail = if self.esc {
            String::from(crate::tokenizer_manager::tekken::ctrl::ESC)
        } else {
            String::new()
        };
        if self.in_reasoning {
            (tail, String::new())
        } else {
            (String::new(), tail)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        QWEN3_PROMPT_OPENED, Qwen3PromptOpened, ReasoningDelivery, ReasoningMode,
        ReasoningStreamSplitter, build_reasoning_parser, split_reasoning_unary,
    };
    use dynamo_parsers::reasoning::ReasoningParser;

    #[test]
    fn python_deepseek_r1_name_splits_forced_reasoning() {
        let mut parser = build_reasoning_parser("deepseek-r1");
        // Forced: text before any marker is reasoning.
        let split = parser.detect_and_parse_reasoning("think hard</think>Paris", &[]);
        assert_eq!(split.reasoning_text, "think hard");
        assert_eq!(split.normal_text, "Paris");
        let split = parser.detect_and_parse_reasoning("<think>yes</think>answer", &[]);
        assert_eq!(split.reasoning_text, "yes");
        assert_eq!(split.normal_text, "answer");
    }

    #[test]
    fn python_kimi_k2_name_maps_to_kimi_k25() {
        let mut parser = build_reasoning_parser("kimi_k2");
        let split = parser.detect_and_parse_reasoning("<think>k</think>out", &[]);
        assert_eq!(split.reasoning_text, "k");
        assert_eq!(split.normal_text, "out");
        // Kimi-K2.5 interrupts reasoning at the tool-call section marker.
        let mut parser = build_reasoning_parser("kimi_k2");
        let split =
            parser.detect_and_parse_reasoning("reasons<|tool_calls_section_begin|>calls", &[]);
        assert_eq!(split.reasoning_text, "reasons");
        assert_eq!(split.normal_text, "<|tool_calls_section_begin|>calls");
    }

    #[test]
    fn qwen3_thinking_forces_reasoning_like_python() {
        let mut parser = build_reasoning_parser("qwen3-thinking");
        let split = parser.detect_and_parse_reasoning("plain text", &[]);
        assert_eq!(split.reasoning_text, "plain text");
        assert_eq!(split.normal_text, "");
    }

    #[test]
    fn streaming_split_keeps_markers_out_of_both_columns() {
        let mut parser = build_reasoning_parser("deepseek-r1");
        let mut reasoning = String::new();
        let mut normal = String::new();
        for chunk in ["<think>rea", "son</think>an", "swer"] {
            let split = parser.parse_reasoning_streaming_incremental(chunk, &[]);
            reasoning.push_str(&split.reasoning_text);
            normal.push_str(&split.normal_text);
        }
        let tail = parser.finish_reasoning_stream();
        reasoning.push_str(&tail.reasoning_text);
        normal.push_str(&tail.normal_text);
        assert_eq!(reasoning, "reason");
        assert_eq!(normal, "answer");
    }

    #[test]
    fn buffered_reasoning_releases_on_a_close_without_answer_text() {
        for name in [QWEN3_PROMPT_OPENED, "deepseek-r1", "qwen3"] {
            let mut splitter = ReasoningStreamSplitter::with_delivery(
                Some(name),
                Default::default(),
                ReasoningDelivery::Buffered,
            );
            for part in ["<think>", "reason", "ing", "</th", "in"] {
                assert_eq!(
                    splitter.split(part, &[]),
                    (String::new(), String::new()),
                    "{name}: {part}"
                );
            }
            assert_eq!(
                splitter.split("k>", &[]),
                ("reasoning".into(), String::new()),
                "{name}"
            );
            assert_eq!(
                splitter.split("answer", &[]),
                (String::new(), "answer".into()),
                "{name}"
            );
        }
    }

    #[test]
    fn unary_split_passes_text_through_without_a_parser() {
        let (reasoning, normal) = split_reasoning_unary(None, "<think>kept as text</think>", &[1]);
        assert_eq!(reasoning, "");
        assert_eq!(normal, "<think>kept as text</think>");
    }

    /// REASONING_P1: MiniMax M3's implicit-tool-start recovery buffers the
    /// answer text until a boundary establishes the mode; with no opener the
    /// whole buffer is released as normal text only at `finish`. The chat
    /// terminal flush must emit the normal half of the tail.
    #[test]
    fn streaming_tail_releases_normal_text_only_at_finish() {
        let mut splitter = ReasoningStreamSplitter::new(Some("minimax_m3"));
        let (reasoning, normal) = splitter.split("The answer is", &[]);
        assert_eq!(reasoning, "");
        assert_eq!(normal, "", "M3 holds the ambiguous prefix until a boundary");
        let (reasoning, normal) = splitter.split(" 42", &[]);
        assert_eq!(reasoning, "");
        assert_eq!(normal, "");
        let (reasoning, normal) = splitter.finish();
        assert_eq!(reasoning, "");
        assert_eq!(normal, "The answer is 42");
    }

    #[test]
    fn streaming_tail_releases_reasoning_after_marker_boundary() {
        let mut splitter = ReasoningStreamSplitter::new(Some("minimax_m3"));
        let (reasoning, normal) = splitter.split("<mm:think>think", &[]);
        assert_eq!(reasoning, "think");
        assert_eq!(normal, "");
        let (reasoning, normal) = splitter.split(" hard</mm:think>", &[]);
        assert_eq!(reasoning, " hard");
        assert_eq!(normal, "");
        let (reasoning, normal) = splitter.finish();
        assert_eq!(reasoning, "");
        assert_eq!(normal, "");
    }

    /// Prompt-opened Qwen: an explicit close routes the remainder to normal
    /// across frames (the existing closed-answer behavior must survive).
    #[test]
    fn prompt_opened_closed_answer_routes_remainder() {
        let mut opened = Qwen3PromptOpened::new();
        assert_eq!(
            opened.push("plan it"),
            ("plan it".to_string(), String::new())
        );
        assert_eq!(
            opened.push("\x3c/think\x3eThe answer"),
            (String::new(), "The answer".to_string())
        );
        assert_eq!(opened.finish(), (String::new(), String::new()));
    }

    /// A genuine coder envelope confirms implicit close — opener and header
    /// split across three frames, with the whole tool opening emitted on the
    /// normal channel once confirmed.
    #[test]
    fn prompt_opened_implicit_close_across_chunks() {
        let mut opened = Qwen3PromptOpened::new();
        assert_eq!(
            opened.push("think this\x3ctool"),
            ("think this".to_string(), String::new())
        );
        assert_eq!(
            opened.push("_call>\n\x3cfunctio"),
            (String::new(), String::new()),
            "an incomplete header must not leak"
        );
        let (reasoning, normal) = opened.push("n=calc\x3e\n\x3cparameter=x\x3e42");
        assert_eq!(reasoning, "");
        assert_eq!(
            normal,
            "\x3ctool_call\x3e\n\x3cfunction=calc\x3e\n\x3cparameter=x\x3e42"
        );
        assert_eq!(opened.finish(), (String::new(), String::new()));
    }

    /// Bare or malformed tags are reasoning content, never an implicit close;
    /// an envelope that never confirms stays reasoning through the terminal
    /// flush (unary takes the same path).
    #[test]
    fn prompt_opened_bare_tag_and_incomplete_header_stay_reasoning() {
        let (reasoning, normal) = split_reasoning_unary(
            Some(QWEN3_PROMPT_OPENED),
            "note \x3ctool_call\x3e here is plain prose",
            &[],
        );
        assert_eq!(reasoning, "note \x3ctool_call\x3e here is plain prose");
        assert_eq!(normal, "");
        let mut opened = Qwen3PromptOpened::new();
        // The text before an undecided candidate streams early; the held
        // candidate itself is released as reasoning at the terminal flush.
        let (mut reasoning, _) = opened.push("why\x3ctool_call>\n\x3cfunction=na");
        let (tail, normal) = opened.finish();
        reasoning.push_str(&tail);
        assert_eq!(reasoning, "why\x3ctool_call\x3e\n\x3cfunction=na");
        assert_eq!(normal, "");
    }

    /// A quoted example of an envelope inside reasoning must not close it;
    /// a re-emitted opener the prompt already wrote is swallowed.
    #[test]
    fn prompt_opened_quoted_examples_do_not_close() {
        let (reasoning, normal) = split_reasoning_unary(
            Some(QWEN3_PROMPT_OPENED),
            "see `\x3ctool_call\x3e\n\x3cfunction=x\x3e\x3c/function\x3e` for the shape\x3c/think\x3eanswer",
            &[],
        );
        assert_eq!(
            reasoning,
            "see `\x3ctool_call\x3e\n\x3cfunction=x\x3e\x3c/function\x3e` for the shape"
        );
        assert_eq!(normal, "answer");
        let mut opened = Qwen3PromptOpened::new();
        assert_eq!(
            opened.push("\x3cthink\x3emore"),
            ("more".to_string(), String::new())
        );
    }

    /// R4#1: a multi-byte character straddling the function header's length
    /// must not panic the byte-slice compare.
    #[test]
    fn prompt_opened_header_compare_is_utf8_safe() {
        let (reasoning, normal) = split_reasoning_unary(
            Some(QWEN3_PROMPT_OPENED),
            "note \x3ctool_call\x3eabcdefghi\u{e9} is not a header at all",
            &[],
        );
        assert_eq!(
            reasoning,
            "note \x3ctool_call\x3eabcdefghi\u{e9} is not a header at all"
        );
        assert_eq!(normal, "");
    }

    /// R4#2: an empty then split first frame must not leak a re-emitted
    /// opening delimiter into either channel.
    #[test]
    fn prompt_opened_swallows_opener_split_across_frames() {
        let mut opened = Qwen3PromptOpened::new();
        assert_eq!(opened.push(""), (String::new(), String::new()));
        assert_eq!(opened.push("\x3cthi"), (String::new(), String::new()));
        assert_eq!(opened.push("nk>more"), ("more".to_string(), String::new()));
        assert_eq!(opened.finish(), (String::new(), String::new()));
    }

    /// R4#3: quote masking applies to tool starts only, and an active fence
    /// takes no nested inline span; a lone backtick before the real close
    /// must not swallow the answer.
    #[test]
    fn prompt_opened_lone_backtick_before_close_keeps_answer() {
        let (reasoning, normal) = split_reasoning_unary(
            Some(QWEN3_PROMPT_OPENED),
            "see this`\x3c/think\x3eAnswer",
            &[],
        );
        assert_eq!(reasoning, "see this`");
        assert_eq!(normal, "Answer");
    }

    /// R4#4: a completed JSON example is rejected by the FIRST-value decode,
    /// not by parsing the whole suffix, so reasoning continues past it and
    /// the real close still routes the answer.
    #[test]
    fn prompt_opened_completed_json_example_then_real_close() {
        let (reasoning, normal) = split_reasoning_unary(
            Some(QWEN3_PROMPT_OPENED),
            "Example: \x3ctool_call\x3e{\"name\":\"ping\"}\x3c/tool_call\x3e but no call\x3c/think\x3eAnswer",
            &[],
        );
        assert_eq!(
            reasoning,
            "Example: \x3ctool_call\x3e{\"name\":\"ping\"}\x3c/tool_call\x3e but no call"
        );
        assert_eq!(normal, "Answer");
    }

    /// R4#5 (pinned): a completed function example before a real close stays
    /// reasoning; the close is authoritative and the example is not an
    /// implicit transition.
    #[test]
    fn prompt_opened_function_example_then_real_close_stays_reasoning() {
        let (reasoning, normal) = split_reasoning_unary(
            Some(QWEN3_PROMPT_OPENED),
            "Example: \x3ctool_call\x3e\x3cfunction=ping\x3e\n\x3c/function\x3e\n\x3c/tool_call\x3e but do not call it.\x3c/think\x3eAnswer",
            &[],
        );
        assert_eq!(
            reasoning,
            "Example: \x3ctool_call\x3e\x3cfunction=ping\x3e\n\x3c/function\x3e\n\x3c/tool_call\x3e but do not call it."
        );
        assert_eq!(normal, "Answer");
    }

    /// R4#5 counterpart: a literal close inside a later payload is the
    /// payload's own text; with no outside close the first confirmed
    /// envelope still interrupts.
    #[test]
    fn prompt_opened_literal_close_in_payload_still_interrupts() {
        let calls = "\x3ctool_call\x3e\x3cfunction=ping\x3e\n\x3c/function\x3e\n\x3c/tool_call\x3e\n\x3ctool_call\x3e\x3cfunction=echo\x3e\n\x3cparameter=text\x3eliteral \x3c/think\x3e marker\x3c/parameter\x3e\n\x3c/function\x3e\n\x3c/tool_call\x3e";
        let (reasoning, normal) = split_reasoning_unary(
            Some(QWEN3_PROMPT_OPENED),
            &format!("use the tools\n{calls}"),
            &[],
        );
        assert_eq!(reasoning, "use the tools\n");
        assert_eq!(normal, calls);
    }

    #[test]
    fn finish_without_a_parser_is_empty() {
        let mut splitter = ReasoningStreamSplitter::new(None);
        let (reasoning, normal) = splitter.split("plain", &[]);
        assert_eq!(reasoning, "");
        assert_eq!(normal, "plain");
        let (reasoning, normal) = splitter.finish();
        assert_eq!(reasoning, "");
        assert_eq!(normal, "");
    }

    /// The Mistral5 v15 split does NOT force reasoning: a plain reply stays
    /// content (the Dynamo `mistral` parser wrongly put it all in reasoning).
    #[test]
    fn mistral5_reasoning_is_optional() {
        let mode = ReasoningMode::mistral5();
        let (r, n) = mode.split_unary("Hello, world", &[]);
        assert_eq!((r.as_str(), n.as_str()), ("", "Hello, world"));
    }

    /// Streaming v15: the control delimiters (ESC+H / ESC+h) split across
    /// frames must not leak into either column, and the reasoning→content
    /// transition is real.
    #[test]
    fn mistral5_reasoning_stream_splits_delimiters() {
        let mut s = ReasoningMode::mistral5().splitter();
        // opener introducer/closer split across frames (the only way a v15
        // marker can divide: between the introducer and its byte).
        assert_eq!(s.split("\u{E000}", &[]), (String::new(), String::new()));
        assert_eq!(
            s.split("Hbecause\u{E000}", &[]),
            ("because".to_string(), String::new())
        );
        assert_eq!(s.split("hBye", &[]), (String::new(), "Bye".to_string()));
        let (r, n) = s.finish();
        assert_eq!((r.as_str(), n.as_str()), ("", ""));
    }

    /// A tool marker closes an open think implicitly, and reaches the content
    /// channel (with its control pair intact) for the tool stage. Literal
    /// `[THINK]` *text* — no introducer — never opens a reasoning span.
    #[test]
    fn mistral5_reasoning_implicit_tool_close() {
        let mut s = ReasoningMode::mistral5().splitter();
        assert_eq!(
            s.split("\u{E000}Hwhy", &[]),
            ("why".to_string(), String::new())
        );
        assert_eq!(
            s.split("\u{E000}Tf\u{E000}A{}", &[]),
            (String::new(), "\u{E000}Tf\u{E000}A{}".to_string())
        );
        // Prose that merely mentions the literal delimiters stays content.
        let mut s = ReasoningMode::mistral5().splitter();
        let (r, n) = s.split("docs say use [THINK]...[/THINK] blocks", &[]);
        assert_eq!(
            (r.as_str(), n.as_str()),
            ("", "docs say use [THINK]...[/THINK] blocks")
        );
    }
}
