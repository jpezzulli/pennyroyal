//! Mistral tekken tokenizer (Mistral5 / NemoChonk) for the native Rust chat path.
//!
//! The `mistralai/NemoChonk-Nano-95B-A7B-Preview` family ships `tekken.json`
//! only (no HF `tokenizer.json`) with a 262 144-token vocabulary. Tekken's id
//! space reserves the first `num_special_tokens` (1000 for v15) ids for special
//! tokens and puts the byte-level BPE vocabulary at `rank + num_special_tokens`.
//! A naive `tokenizer.json` conversion re-ranks the BPE from 0, shifting every
//! id and producing garbage at generation — the exact failure the Python side
//! guards with `is_bare_tekken_checkpoint`. It also cannot match tiktoken's regex
//! /byte pre-tokenizer, so it is not merely "off by the special slots."
//!
//! This module drives the *same* tiktoken `CoreBPE` algorithm the Python tokenizer
//! (`mistral_common.tokens.tokenizers.tekken`) uses, from the original
//! `tekken.json`, and adds the special-token layer on top. The result is
//! model-native ids with no shift and byte-exact text segmentation.
//!
//! The v15 prompt is built to a token-id **sequence** (see `api_server::openai::
//! mistral5`) — text runs are encoded raw and structural tokens are spliced by
//! construction, so caller text is never rescanned for special-token substrings.
//!
//! Special-token ids, the `[INST]`/`[SYSTEM_PROMPT]`/`[TOOL_CALLS]`/`[THINK]`
//! table, and the `encode`/`decode` semantics are a port of `mistral_common`
//! (v15), Apache-2.0/MIT (Mistral AI). Attribution kept per the borrowed-code rule.

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;
use tiktoken_rs::CoreBPE;

use crate::message::detok::TekkenDecodeMode;
use crate::message::types::TokenIds;
use crate::tokenizer_manager::tokenizer::TextTokenizer;
use crate::utils::error::Error;

/// The fixed special-token ids of a Mistral **v15** tekkenizer (verified against
/// the model's `tekken.json`). Ranks are independent of `num_special_tokens`;
/// only the BPE offset is `num_special_tokens`. The full table is kept (vision,
/// tool-content, FIM call-id) so a later boot phase reaches for an existing id
/// rather than re-deriving it.
#[allow(dead_code)]
pub mod special {
    pub const UNK: i32 = 0;
    pub const BOS: i32 = 1; // <s>
    pub const EOS: i32 = 2; // </s>
    pub const BEGIN_INST: i32 = 3; // [INST]
    pub const END_INST: i32 = 4; // [/INST]
    pub const BEGIN_TOOLS: i32 = 5; // [AVAILABLE_TOOLS]
    pub const END_TOOLS: i32 = 6; // [/AVAILABLE_TOOLS]
    pub const BEGIN_TOOL_RESULTS: i32 = 7; // [TOOL_RESULTS]
    pub const END_TOOL_RESULTS: i32 = 8; // [/TOOL_RESULTS]
    pub const TOOL_CALLS: i32 = 9; // [TOOL_CALLS]
    pub const IMG: i32 = 10; // [IMG]
    pub const PAD: i32 = 11; // <pad>
    pub const IMG_BREAK: i32 = 12; // [IMG_BREAK]
    pub const IMG_END: i32 = 13; // [IMG_END]
    pub const BEGIN_SYSTEM: i32 = 17; // [SYSTEM_PROMPT]
    pub const END_SYSTEM: i32 = 18; // [/SYSTEM_PROMPT]
    pub const BEGIN_TOOL_CONTENT: i32 = 19; // [TOOL_CONTENT]
    pub const ARGS: i32 = 32; // [ARGS]
    pub const CALL_ID: i32 = 33; // [CALL_ID]
    pub const BEGIN_THINK: i32 = 34; // [THINK]
    pub const END_THINK: i32 = 35; // [/THINK]
    pub const BEGIN_MODEL_SETTINGS: i32 = 36; // [MODEL_SETTINGS]
    pub const END_MODEL_SETTINGS: i32 = 37; // [/MODEL_SETTINGS]
}

// ---------------------------------------------------------------------------
// tekken.json model
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct TekkenFile {
    config: TekkenConfig,
    vocab: Vec<TokenInfo>,
    #[serde(default)]
    special_tokens: Option<Vec<SpecialTokenInfo>>,
}

#[derive(Deserialize)]
struct TekkenConfig {
    pattern: String,
    #[serde(rename = "default_num_special_tokens")]
    num_special_tokens: u32,
}

#[derive(Deserialize)]
struct TokenInfo {
    rank: u32,
    #[serde(rename = "token_bytes")]
    token_bytes: String,
}

#[derive(Deserialize)]
struct SpecialTokenInfo {
    rank: u32,
    #[serde(rename = "token_str")]
    token_str: String,
}

/// Minimal RFC4648 standard-alphabet decoder with padding, tolerant of
/// `\n`/`\r`/space between lines. Avoids pulling a base64 crate for one use.
fn b64_decode(input: &str) -> Result<Vec<u8>, String> {
    fn val(c: u8) -> Result<u8, String> {
        match c {
            b'A'..=b'Z' => Ok(c - b'A'),
            b'a'..=b'z' => Ok(c - b'a' + 26),
            b'0'..=b'9' => Ok(c - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(format!("invalid base64 byte {c:#04x}")),
        }
    }
    let mut out = Vec::with_capacity(input.len() / 4 * 3);
    let mut acc: u32 = 0;
    let mut bits = 0u32;
    for &b in input.as_bytes() {
        match b {
            b'\n' | b'\r' | b' ' | b'\t' => continue,
            b'=' => break,
            _ => {
                acc = (acc << 6) | u32::from(val(b)?);
                bits += 6;
                if bits >= 8 {
                    bits -= 8;
                    out.push((acc >> bits) as u8);
                }
            }
        }
    }
    Ok(out)
}

/// A loaded Mistral tekken tokenizer. Shared read-only (in an `Arc`) across the
/// pinned tokenizer pool and detok shards — the same contract as
/// [`DynamoTokenizer`](super::tokenizer::DynamoTokenizer).
pub struct Tekkenizer {
    bpe: CoreBPE,
    /// Reserved special-token slots at the head of the id space; the BPE offset.
    num_special_tokens: u32,
    /// Named special token string -> its tekken id (the exact `rank`). Consumed
    /// when building `ctrl_markers`; kept for the special-id accessors/tests.
    #[allow(dead_code)]
    special_ids: HashMap<String, u32>,
    /// Output-control table: the ids of the four tokens the v15 output parsers
    /// key on (`[TOOL_CALLS]`/`[ARGS]`/`[THINK]`/`[/THINK]`) mapped to their
    /// single-char control markers. This is what lets the detokenizer mark a
    /// *structural* occurrence (by id) distinctly from the same bytes arriving
    /// as ordinary BPE text — a model-emitted literal `[/THINK]` inside a JSON
    /// tool argument must not read as a delimiter (review #1: control vs text
    /// on OUTPUT, not just on the prompt side).
    ctrl_markers: rustc_hash::FxHashMap<u32, char>,
    /// Byte piece of every id, dense by id: index `id` holds the raw bytes of a
    /// BPE token (id >= num_special) or the UTF-8 of a named special (id <
    /// num_special). Fillers/unknown ids hold an empty piece. Drives decoding
    /// (including the incremental detok stream) without re-running the BPE.
    pieces: Vec<Vec<u8>>,
}

impl Tekkenizer {
    /// Load from a `tekken.json` file (the original, unmodified model asset).
    pub fn from_file(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
        Self::from_json(&text)
    }

    /// Load from the `tekken.json` text — split out so a unit test can feed a
    /// fixture without touching the filesystem.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let file: TekkenFile =
            serde_json::from_str(text).map_err(|e| format!("tekken.json: {e}"))?;
        let num_special_tokens = file.config.num_special_tokens;

        let mut encoder: rustc_hash::FxHashMap<Vec<u8>, tiktoken_rs::Rank> =
            rustc_hash::FxHashMap::default();
        // Dense, rank-ordered raw bytes: tekken asserts `vocab[i].rank == i`.
        let mut regular: Vec<Vec<u8>> = Vec::with_capacity(file.vocab.len());
        for tok in &file.vocab {
            let bytes = b64_decode(&tok.token_bytes)?;
            encoder.insert(bytes.clone(), tok.rank as tiktoken_rs::Rank);
            regular.push(bytes);
        }

        let mut special_ids: HashMap<String, u32> = HashMap::new();
        // Piece table: specials [0, num_special) then BPE [num_special, ..).
        let mut pieces: Vec<Vec<u8>> = vec![Vec::new(); num_special_tokens as usize];
        for t in file.special_tokens.unwrap_or_default() {
            let is_filler = t.token_str.starts_with("<SPECIAL_");
            if !is_filler {
                special_ids.insert(t.token_str.clone(), t.rank);
            }
            // A named special decodes to its own text; a filler decodes to "".
            if (t.rank as usize) < pieces.len() {
                pieces[t.rank as usize] = if is_filler {
                    Vec::new()
                } else {
                    t.token_str.as_bytes().to_vec()
                };
            }
        }
        pieces.extend(regular);

        // Control table for the four parser-relevant specials, by the ids THIS
        // checkpoint assigns them (never a hardcoded number: a shifted special
        // slot still maps to its name).
        let ctrl_markers: rustc_hash::FxHashMap<u32, char> = [
            ("[TOOL_CALLS]", ctrl::TOOL_CALLS),
            ("[ARGS]", ctrl::ARGS),
            ("[THINK]", ctrl::THINK),
            ("[/THINK]", ctrl::END_THINK),
        ]
        .into_iter()
        .filter_map(|(name, marker)| special_ids.get(name).map(|&id| (id, marker)))
        .collect();

        // tiktoken is built WITHOUT special tokens (mistral_common passes `{}`
        // and handles them itself); the offset is applied in `encode_text`
        // exactly as `Tekkenizer.encode` does. This keeps `encode_ordinary`
        // byte-exact and caller text free of special-token rescanning.
        let bpe = CoreBPE::new(
            encoder,
            rustc_hash::FxHashMap::default(),
            &file.config.pattern,
        )
        .map_err(|e| format!("tekken BPE init: {e}"))?;

        Ok(Self {
            bpe,
            num_special_tokens,
            special_ids,
            ctrl_markers,
            pieces,
        })
    }

    #[cfg(test)]
    fn special_id(&self, s: &str) -> Option<u32> {
        self.special_ids.get(s).copied()
    }

    /// Encode one plain-text run to tekken BPE ids (rank offset applied). The
    /// text is encoded *raw* — any `[INST]`-like substring inside it is ordinary
    /// text, never a structural token, exactly as mistral-common's
    /// `tokenizer.encode(..., bos=False, eos=False)` treats message content.
    pub(crate) fn encode_text(&self, text: &str) -> Vec<i32> {
        let off = self.num_special_tokens as i32;
        self.bpe
            .encode_ordinary(text)
            .into_iter()
            .map(|r| r as i32 + off)
            .collect()
    }

    /// The byte piece of a single id (special → its literal text; BPE token → its
    /// raw bytes; filler/out-of-range → empty). Used by the incremental decoder.
    #[inline]
    pub fn piece_bytes(&self, id: i32) -> &[u8] {
        if id < 0 {
            return &[];
        }
        self.pieces
            .get(id as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Size of the reserved special-token slot block = the BPE id offset.
    #[inline]
    #[allow(dead_code)] // API accessor (used by id-mapping tests/helpers).
    pub fn num_special_tokens(&self) -> u32 {
        self.num_special_tokens
    }

    /// Is `id` a reserved special-token slot (structural, not message text)?
    #[inline]
    pub fn is_special(&self, id: i32) -> bool {
        id >= 0 && (id as u32) < self.num_special_tokens
    }

    /// The v15 output-control marker for a *structural* id (the token the output
    /// parsers key on), or `None` for ordinary text and non-parser specials.
    #[inline]
    pub fn control_marker(&self, id: i32) -> Option<char> {
        if id < 0 {
            return None;
        }
        self.ctrl_markers.get(&(id as u32)).copied()
    }

    /// Decode a whole id sequence to text. `skip_special` mirrors HF's
    /// `skip_special_tokens` (drop every reserved id); otherwise specials decode
    /// to their literal text.
    pub fn decode(&self, ids: &[i32], skip_special: bool) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if skip_special && self.is_special(id) {
                continue;
            }
            bytes.extend_from_slice(self.piece_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

impl TextTokenizer for Tekkenizer {
    fn encode(&self, text: &str) -> Result<TokenIds, Error> {
        if text.is_empty() {
            return Err(Error::Validation("prompt cannot be empty".into()));
        }
        Ok(self.encode_text(text))
    }

    /// Chat prompts render their own specials; tekken's `encode` never
    /// auto-prepends BOS/EOS (mistral-common adds BOS in `start()`), so the
    /// request pool must strip nothing.
    fn auto_specials(&self) -> Vec<i32> {
        Vec::new()
    }
}

/// `true` iff `path` is a bare-tekken tokenizer source: it resolves to a
/// `tekken.json` and there is no sibling `tokenizer.json` (mirrors Python
/// `is_bare_tekken_checkpoint`, so the Rust and Python detections agree).
/// `path` may be a model dir, a `tekken.json`, or a `tokenizer.json` filename.
pub fn is_bare_tekken(path: &str) -> bool {
    let p = Path::new(path);
    let dir = if p.is_dir() {
        p.to_path_buf()
    } else {
        match p.parent() {
            Some(d) => d.to_path_buf(),
            None => return p.file_name().is_some_and(|n| n == "tekken.json") && p.is_file(),
        }
    };
    dir.join("tekken.json").is_file() && !dir.join("tokenizer.json").is_file()
}

/// Resolve the sibling `tekken.json` for a bare-tekken source (a dir, a file's
/// directory, or an HF repo id via the local-cache lookup).
pub fn tekken_file_for(path: &str, revision: Option<&str>) -> Option<String> {
    let p = Path::new(path);
    let candidate = if p.is_dir() {
        Some(p.join("tekken.json"))
    } else if p.is_file() {
        p.parent().map(|d| d.join("tekken.json"))
    } else {
        None
    };
    candidate
        .filter(|f| f.is_file())
        .map(|f| f.to_string_lossy().into_owned())
        .or_else(|| super::tokenizer::resolve_model_file(path, revision, "tekken.json"))
}

/// `true` iff `path` is a bare-tekken checkpoint whose tekken `config.version`
/// is `v15` (the Mistral5 / NemoChonk line). Used to select the native v15
/// renderer and parser behaviour; a bare-tekken v7/v11/v13 model is a different
/// template and is left to the existing (Dynamo) paths.
pub fn is_mistral5_checkpoint(path: &str) -> bool {
    if !is_bare_tekken(path) {
        return false;
    }
    let Some(file) = tekken_file_for(path, None) else {
        return false;
    };
    let Ok(text) = std::fs::read_to_string(&file) else {
        return false;
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    value
        .get("config")
        .and_then(|c| c.get("version"))
        .and_then(|v| v.as_str())
        == Some("v15")
}

#[cfg(test)]
pub(crate) fn tests_fixture_for_detok() -> &'static str {
    include_str!("tekken_fixture.json")
}

/// Output-side control encoding for the tekken stream (see [`TekkenStream`]).
///
/// A structural `[TOOL_CALLS]`/`[ARGS]`/`[THINK]`/`[/THINK]` *id* is emitted as
/// `ESC` + a one-char marker; everything else (ordinary text and other specials)
/// is ordinary bytes with `ESC` itself escaped as `ESC ESC`. A model-produced
/// literal `[TOOL_CALLS]` inside message text or JSON arguments therefore stays
/// plain text and can never forge a control boundary — the distinction is by
/// token id, not by string matching. Parsers pair-unescape before delivery.
pub mod ctrl {
    /// The escape/marker-introducer character (Unicode Private Use Area; it can
    /// appear in real text but is then doubled, so it cannot be forged).
    pub const ESC: char = '\u{E000}';
    pub const TOOL_CALLS: char = 'T';
    pub const ARGS: char = 'A';
    pub const THINK: char = 'H';
    pub const END_THINK: char = 'h';
}

/// Append `s` to `out`, escaping the control-introducer (`ESC` → `ESC ESC`).
fn escape_into(out: &mut String, s: &str) {
    if !s.contains(ctrl::ESC) {
        out.push_str(s);
        return;
    }
    for c in s.chars() {
        if c == ctrl::ESC {
            out.push(ctrl::ESC);
        }
        out.push(c);
    }
}

/// Incremental tekken decoder for plain text or the control-marked output the
/// v15 reasoning/tool parsers consume. An invalid byte is replaced
/// where it sits, and an *incomplete* multi-byte sequence — even one that
/// follows an invalid byte in the same frame — is kept for the next frame so
/// regrouping is frame-boundary invariant; [`finish`](Self::finish) flushes a
/// still-incomplete tail as replacements (a truncated-by-length EOS must not
/// silently drop bytes). In parser mode a control id ENDS the pending byte segment:
/// bytes never regroup across a control boundary — whatever is still incomplete
/// is flushed as replacements before the marker is emitted, so the marker can
/// never overtake (or be overtaken by) the text it cut off.
pub struct TekkenStream {
    tekken: std::sync::Arc<Tekkenizer>,
    mode: TekkenDecodeMode,
    /// Undelivered bytes whose UTF-8 sequence is not yet complete.
    pending: Vec<u8>,
}

impl TekkenStream {
    #[cfg(test)]
    pub fn new(tekken: std::sync::Arc<Tekkenizer>) -> Self {
        Self::with_mode(tekken, TekkenDecodeMode::Parser)
    }

    pub fn with_mode(tekken: std::sync::Arc<Tekkenizer>, mode: TekkenDecodeMode) -> Self {
        Self {
            tekken,
            mode,
            pending: Vec::new(),
        }
    }

    /// Decode one frame's ids into a text delta.
    pub fn push(&mut self, ids: &[i32]) -> String {
        let mut out = String::new();
        for &id in ids {
            if matches!(
                self.mode,
                TekkenDecodeMode::Text {
                    skip_special_tokens: true
                }
            ) && self.tekken.is_special(id)
            {
                // Mistral's decoder treats runs of ordinary tokens on either
                // side of a skipped special as separate UTF-8 byte segments.
                self.flush_pending(&mut out);
                continue;
            }
            if matches!(self.mode, TekkenDecodeMode::Parser)
                && let Some(marker) = self.tekken.control_marker(id)
            {
                // A control token ENDS the current byte segment: what is still
                // incomplete can no longer complete (bytes never join across a
                // control boundary), so it is flushed as replacements HERE,
                // before the marker — the marker must not overtake the text
                // that was cut off by it.
                self.drain(&mut out);
                self.flush_pending(&mut out);
                out.push(ctrl::ESC);
                out.push(marker);
                continue;
            }
            self.pending.extend_from_slice(self.tekken.piece_bytes(id));
            self.drain(&mut out);
        }
        out
    }

    fn append_text(&self, out: &mut String, text: &str) {
        match self.mode {
            TekkenDecodeMode::Parser => escape_into(out, text),
            TekkenDecodeMode::Text { .. } => out.push_str(text),
        }
    }

    /// Terminal flush: the pending tail (invalid or truncated bytes → U+FFFD,
    /// Python's error handler parity) — a stream cut by the length cap or a
    /// trimmed EOS still surfaces every byte it received.
    pub fn finish(&mut self) -> String {
        let mut out = String::new();
        self.drain(&mut out);
        self.flush_pending(&mut out);
        out
    }

    /// Lossy-flush bytes that a control boundary or stream end has frozen.
    fn flush_pending(&mut self, out: &mut String) {
        if !self.pending.is_empty() {
            let tail = String::from_utf8_lossy(&self.pending).into_owned();
            self.pending.clear();
            self.append_text(out, &tail);
        }
    }

    /// Release valid runs and one U+FFFD per *complete* invalid sequence. A
    /// trailing incomplete sequence stays pending.
    fn drain(&mut self, out: &mut String) {
        while !self.pending.is_empty() {
            match std::str::from_utf8(&self.pending) {
                Ok(text) => {
                    self.append_text(out, text);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    if valid > 0 {
                        self.append_text(
                            out,
                            std::str::from_utf8(&self.pending[..valid])
                                .expect("valid_up_to prefix"),
                        );
                        self.pending.drain(..valid);
                        continue;
                    }
                    match err.error_len() {
                        // Complete-but-invalid sequence: exactly one replacement,
                        // and keep scanning past it (the tail may be an
                        // incomplete valid prefix for the *next* frame).
                        Some(len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..len);
                        }
                        // Incomplete trailing sequence: wait for more bytes.
                        None => break,
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = include_str!("tekken_fixture.json");

    fn fixture() -> Tekkenizer {
        Tekkenizer::from_json(FIXTURE).expect("fixture loads")
    }

    /// Golden ids for the fixture, produced by the Python reference tokenizer
    /// (`tiktoken.Encoding` over the same `tekken.json` pattern + ranks). A
    /// mismatch here means the Rust tekken shifted or re-segmented text ids.
    #[test]
    fn encode_matches_the_python_reference_tokenizer() {
        let gold: HashMap<String, Vec<i64>> =
            serde_json::from_str(include_str!("tekken_golden.json")).expect("golden");
        let t = fixture();
        let corpus = [
            ("ascii", "The capital of France is"),
            ("unicode", "héllo wörld 你好 🚀 café résumé naïve"),
            ("digits", "123456789 42 7 2026-01-02"),
            ("tool_json", "{\"city\": \"Paris, TX\", \"unit\": \"c\"}"),
            ("tool_name", "get_weather"),
            ("think", "first I should check"),
            ("system", "You are a helpful assistant."),
            ("user", "2 + 2 = 4?"),
            ("ws", "   spaced\nout\ttext"),
            ("emoji_kc", "日本語テキスト 🇯🇵"),
        ];
        for (key, text) in corpus {
            let want: Vec<i32> = gold[key].iter().map(|&v| v as i32).collect();
            assert_eq!(
                t.encode_text(text),
                want,
                "BPE id parity failed for {key:?} / {text:?}"
            );
        }
    }

    /// Special ids are fixed regardless of the fixture's (smaller) reserved-slot
    /// count: role delimiters, tools, think and model-settings must land exactly.
    #[test]
    fn v15_special_id_table_is_exact() {
        // These ranks come straight from NemoChonk's real tekken.json.
        assert_eq!(special::BOS, 1);
        assert_eq!(special::EOS, 2);
        assert_eq!(special::BEGIN_INST, 3);
        assert_eq!(special::END_INST, 4);
        assert_eq!(special::BEGIN_TOOLS, 5);
        assert_eq!(special::END_TOOLS, 6);
        assert_eq!(special::BEGIN_TOOL_RESULTS, 7);
        assert_eq!(special::END_TOOL_RESULTS, 8);
        assert_eq!(special::TOOL_CALLS, 9);
        assert_eq!(special::BEGIN_SYSTEM, 17);
        assert_eq!(special::END_SYSTEM, 18);
        assert_eq!(special::ARGS, 32);
        assert_eq!(special::BEGIN_THINK, 34);
        assert_eq!(special::END_THINK, 35);
        assert_eq!(special::BEGIN_MODEL_SETTINGS, 36);
        assert_eq!(special::END_MODEL_SETTINGS, 37);
        let t = fixture();
        for (s, want) in [
            ("[INST]", special::BEGIN_INST),
            ("[/INST]", special::END_INST),
            ("[TOOL_CALLS]", special::TOOL_CALLS),
            ("[ARGS]", special::ARGS),
            ("[THINK]", special::BEGIN_THINK),
            ("[/THINK]", special::END_THINK),
            ("[MODEL_SETTINGS]", special::BEGIN_MODEL_SETTINGS),
            ("[/MODEL_SETTINGS]", special::END_MODEL_SETTINGS),
        ] {
            assert_eq!(t.special_id(s), Some(want as u32), "{s}");
        }
    }

    /// A structural special decodes to its literal text and a reserved id is a
    /// special; round-tripping (specials kept vs skipped) is the contract the
    /// output parsers and the `skip_special_tokens` client option rely on.
    #[test]
    fn decode_keeps_or_skips_specials() {
        let t = fixture();
        let mut ids = vec![special::BEGIN_INST];
        ids.extend(t.encode_text("hello"));
        ids.push(special::END_INST);
        let kept = t.decode(&ids, false);
        assert!(
            kept.starts_with("[INST]") && kept.contains("hello") && kept.ends_with("[/INST]"),
            "{kept:?}"
        );
        assert_eq!(t.decode(&ids, true), "hello");
        assert!(t.is_special(special::BEGIN_INST));
        assert!(!t.is_special(t.encode_text("hello")[0]));
    }

    #[test]
    fn empty_encode_is_a_validation_error() {
        let t = fixture();
        assert!(matches!(t.encode(""), Err(Error::Validation(_))));
    }

    #[test]
    fn is_bare_tekken_requires_tekken_and_forbids_tokenizer_json() {
        let dir = std::env::temp_dir().join(format!("pr-tekken-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        assert!(!is_bare_tekken(dir.to_str().unwrap()));
        std::fs::write(dir.join("tekken.json"), "{}").unwrap();
        assert!(is_bare_tekken(dir.to_str().unwrap()));
        std::fs::write(dir.join("tokenizer.json"), "{}").unwrap();
        assert!(!is_bare_tekken(dir.to_str().unwrap()));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
