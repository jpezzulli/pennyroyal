//! OpenAI Chat Completions endpoint and chat-template preparation.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::Arc;

use axum::{
    Json, Router,
    extract::{State, rejection::JsonRejection},
    http::StatusCode,
    response::{
        IntoResponse, Response,
        sse::{Event, Sse},
    },
    routing::post,
};
use dynamo_parsers::tool_calling::jail::Annotated;
use dynamo_parsers::{ToolChoice as DynamoToolChoice, ToolDefinition};
use dynamo_protocols::types::{
    ChatChoice, ChatChoiceLogprobs, ChatChoiceStream, ChatCompletionMessageContent,
    ChatCompletionRequestMessage, ChatCompletionResponseMessage, ChatCompletionStreamOptions,
    ChatCompletionTokenLogprob, ChatCompletionToolChoiceOption, CreateChatCompletionRequest,
    CreateChatCompletionResponse, CreateChatCompletionStreamResponse,
    FinishReason as OpenAIFinishReason, ReasoningEffort, ResponseFormat, Role,
    ServiceTier as ChatServiceTier, Stop, TopLogprobs,
};
use dynamo_renderer::{OAIChatLikeRequest, PromptInput, TextInput};
use futures::StreamExt;
use minijinja::Value as JinjaValue;
use serde_json::{Map, Value};
use sglang_mm::driver::MAX_ITEMS_PER_REQUEST;
use std::sync::OnceLock;
use tokio::sync::{mpsc, oneshot};

use super::super::guard::AbortGuard;
use super::completions::completion_usage;
use super::reasoning::{QWEN3_PROMPT_OPENED, ReasoningMode, THINK_CLOSE, THINK_OPEN};
use super::tools::{
    apply_tool_calling_jail, apply_tool_constraint, chat_delta, chat_finish_reason,
    dynamo_parser_name, dynamo_tool_choice, parse_chat_tool_calls,
};
use super::{
    AppState, ChatFormatter, add_sglang_usage_reasoning, collect_output, contains_media,
    error_payload, indexed_decode_stream, openai_error, submit_generation, unix_seconds_u32,
};
use crate::message::config::{DefaultSamplingParams, ServerArgs};
use crate::message::finish_reason::{FinishReason, Matched};
use crate::message::ids::Rid;
use crate::message::request::{
    GenerateRequest, HeapBytes, MediaKind, MmData, VideoPlan, apply_thinking_budget,
    check_broadcast_budget, thinking_budget_from_custom_params,
};
use crate::message::response::{ChunkExtras, ResponseItem};
use crate::message::sampling::SamplingParams;
use crate::message::types::OneOrMany;

const IMAGE_PAD: &str = "<|image_pad|>";
const VIDEO_PAD: &str = "<|video_pad|>";

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new().route("/v1/chat/completions", post(chat_completions))
}

/// Take one of the chat body's non-OpenAI boolean flags out of it
/// (`return_token_ids`, `return_prompt_token_ids`, `no_stop_trim`,
/// `continue_final_message`). An absent
/// flag defaults to false in `protocol.py`. Pydantic's lax bool coercion rejects
/// `null`, `2`, `"maybe"`, and padded strings. The caller returns a 400 for those
/// values. Remove the field before the Dynamo request is deserialized.
fn take_body_flag(body: &mut Value, name: &str) -> Option<bool> {
    let value = match body.as_object_mut().and_then(|fields| fields.remove(name)) {
        None => return Some(false),
        Some(value) => value,
    };
    match &value {
        // Pydantic rejects `null` for a bool field.
        Value::Null => None,
        // `pydantic_bool` trims; Pydantic does not, so `" true"` stays invalid.
        Value::String(text) if text.trim() != text.as_str() => None,
        _ => pydantic_bool(&value),
    }
}

/// The reasoning delivery fields use the same Python bool coercion and default to true.
fn take_reasoning_switch(body: &mut Value, name: &str) -> Option<bool> {
    if body.get(name).is_none() {
        Some(true)
    } else {
        take_body_flag(body, name)
    }
}

/// Read a nullable sampling field before the typed request drops it.
pub(in crate::api_server) fn body_lax_float(body: &Value, name: &str) -> Result<Option<f64>, ()> {
    match body.get(name).filter(|value| !value.is_null()) {
        None => Ok(None),
        Some(value) => value
            .as_f64()
            .or_else(|| {
                value
                    .as_str()
                    .and_then(|text| text.trim().parse::<f64>().ok())
            })
            .map(Some)
            .ok_or(()),
    }
}

fn chat_integer(value: &Value) -> Option<i64> {
    value.as_i64().or_else(|| {
        value
            .as_str()
            .and_then(|text| text.trim().parse::<i64>().ok())
    })
}

/// The lax integer inputs used by Python's `min_tokens` and `stop_token_ids`.
fn generation_control_integer(value: &Value) -> Option<i64> {
    chat_integer(value).or_else(|| match value {
        Value::Bool(flag) => Some(i64::from(*flag)),
        Value::Number(number) if number.is_f64() => {
            let number = number.as_f64()?;
            // The positive i64 limit rounds up to 2^63 as f64 and is exclusive.
            let limit = -(i64::MIN as f64);
            (number.fract() == 0.0 && (-limit..limit).contains(&number)).then(|| number as i64)
        }
        Value::String(text) => {
            let text = text.trim();
            let whole = match text.split_once('.') {
                Some((whole, fraction))
                    if !fraction.is_empty() && fraction.bytes().all(|digit| digit == b'0') =>
                {
                    whole
                }
                Some(_) => return None,
                None => text,
            };
            if !whole.contains('_') {
                return whole.parse().ok();
            }
            // Pydantic permits a single underscore between whole-part digits.
            let digits = whole.trim_start_matches(['+', '-']);
            if !digits
                .split('_')
                .all(|group| !group.is_empty() && group.bytes().all(|digit| digit.is_ascii_digit()))
            {
                return None;
            }
            whole.replace('_', "").parse().ok()
        }
        _ => None,
    })
}

/// Sampling controls from Python's ChatCompletionRequest that Dynamo drops.
#[derive(Default)]
struct ChatGenerationControls {
    stop_token_ids: Option<Vec<i64>>,
    stop_regex: Option<OneOrMany<String>>,
    regex: Option<String>,
    min_tokens: i64,
    no_stop_trim: bool,
}

impl ChatGenerationControls {
    fn take(body: &mut Value) -> Result<Self, &'static str> {
        let no_stop_trim =
            take_body_flag(body, "no_stop_trim").ok_or("no_stop_trim must be a boolean")?;
        let Some(fields) = body.as_object_mut() else {
            return Ok(Self::default());
        };
        let min_tokens = fields
            .remove("min_tokens")
            .map(|value| generation_control_integer(&value).ok_or("min_tokens must be an integer"))
            .transpose()?
            .unwrap_or_default();
        let stop_token_ids = match fields.remove("stop_token_ids") {
            None | Some(Value::Null) => None,
            Some(Value::Array(ids)) => Some(
                ids.iter()
                    .map(|id| {
                        generation_control_integer(id).ok_or("stop_token_ids must contain integers")
                    })
                    .collect::<Result<_, _>>()?,
            ),
            Some(_) => return Err("stop_token_ids must be an array of integers"),
        };
        let stop_regex = serde_json::from_value(fields.remove("stop_regex").unwrap_or_default())
            .map_err(|_| "stop_regex must be a string or an array of strings")?;
        let regex =
            serde_json::from_value::<Option<String>>(fields.remove("regex").unwrap_or_default())
                .map_err(|_| "regex must be a string")?
                .filter(|regex| !regex.is_empty());
        Ok(Self {
            stop_token_ids,
            stop_regex,
            regex,
            min_tokens,
            no_stop_trim,
        })
    }

    fn apply(self, sampling: &mut SamplingParams) {
        if let Some(ids) = self.stop_token_ids {
            // The typed OpenAI `stop` field also accepts an integer array.
            sampling
                .stop_token_ids
                .get_or_insert_with(Vec::new)
                .extend(ids);
        }
        sampling.stop_regex = self.stop_regex;
        sampling.regex = self.regex;
        sampling.min_new_tokens = self.min_tokens;
        sampling.no_stop_trim = self.no_stop_trim;
    }
}

/// One of the chat body's two radix-cache namespaces (`cache_salt`, `extra_key`),
/// read the way Python's chat route read them before the native server dropped
/// them: `ChatCompletionRequest` declares each as
/// `Optional[Union[List[str], str]] = None` and hands the value to
/// `GenerateReqInput`, whose normalizers (`_normalize_single_inputs` for one
/// choice, `_normalize_extra_key` / `_normalize_cache_salt` for several) are what
/// decides these shapes:
///
/// * absent or `null` → no namespace, exactly the 3.3.0 default path;
/// * `""` → no namespace too (`value or None` in the normalizers) — NOT a
///   namespace named "empty", which `RadixKey.child_key` keeps distinct from an
///   unset `extra_key`;
/// * a list is one namespace per prompt and one chat request is exactly one
///   prompt, so a single-choice request takes a string only (`"{name} should be a
///   string for a single request."`) and a parallel one takes a one-element list,
///   which Python expands over `n` — every choice of a request shares one
///   namespace, and any other list length is Python's own batch-size error;
/// * anything else is a 400, the answer pydantic's rejected value became.
///
/// The name is quoted in every message, never the value: a salt is caller data
/// this server does not log.
fn cache_namespace(
    body: Option<&Value>,
    name: &str,
    choices: usize,
) -> Result<Option<String>, String> {
    let Some(value) = body.filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let text = match value {
        Value::String(text) => text,
        Value::Array(items) => {
            if choices == 1 {
                return Err(format!("{name} should be a string for a single request."));
            }
            let [Value::String(text)] = items.as_slice() else {
                return Err(if items.len() == 1 {
                    format!("Every {name} should be a string.")
                } else {
                    format!("The length of {name} should be equal to the batch size.")
                });
            };
            text
        }
        _ => return Err(format!("{name} should be a list or a string.")),
    };
    Ok((!text.is_empty()).then(|| text.to_owned()))
}

/// Python `_convert_to_internal_request`: the token-id echo is unary-only, so a
/// stream that asks for either flag is rejected — with Python's own message —
/// before anything is submitted.
fn token_ids_stream_rejection(
    stream: bool,
    return_token_ids: bool,
    return_prompt_token_ids: bool,
) -> Option<String> {
    if !stream {
        return None;
    }
    if return_prompt_token_ids {
        let message = "return_prompt_token_ids is not supported with streaming. Please set \
                       stream=false when using return_prompt_token_ids=true.";
        return Some(message.to_string());
    }
    if return_token_ids {
        let message = "return_token_ids is not supported with streaming on /v1/chat/completions. \
                       Please set stream=false when using return_token_ids=true.";
        return Some(message.to_string());
    }
    None
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    // Parse from the raw JSON so the request's `chat_template_kwargs` survive:
    // the Dynamo request type has no such field and would silently drop it.
    let mut body = match body {
        Ok(Json(body)) => body,
        Err(rejection) => {
            return openai_error(StatusCode::BAD_REQUEST, rejection.body_text(), false);
        }
    };
    // Chat has no top-level budget alias. Read only the upstream custom key
    // before the typed request drops unknown fields; other custom parameters
    // remain template/unrelated data and are not forwarded here.
    let thinking_budget = match thinking_budget_from_custom_params(body.get("custom_params")) {
        Ok(budget) => budget,
        Err(error) => return openai_error(StatusCode::BAD_REQUEST, error.to_string(), false),
    };
    let mut request_template_kwargs = match body
        .as_object_mut()
        .and_then(|fields| fields.remove("chat_template_kwargs"))
    {
        None | Some(Value::Null) => None,
        Some(Value::Object(kwargs)) => Some(kwargs),
        // Python pydantic rejects a non-dict `chat_template_kwargs`.
        Some(_) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "chat_template_kwargs must be a JSON object",
                false,
            );
        }
    };
    // The Anthropic-style `reasoning` dict rewrites the top-level effort,
    // fine-grained numeric efforts lift into the template kwargs, and the
    // toggles arm before the typed parse (`protocol.normalize_reasoning_inputs`
    // + `ReasoningEffortType`) — a nested `"none"` must beat a sibling
    // `"xhigh"`, and a `[0, 0.99]` float must reach the template instead of
    // dying on the Dynamo enum. Unknown to the Dynamo request type.
    if let Some(fields) = body.as_object_mut() {
        if let Err(message) = apply_reasoning_overrides(fields, &mut request_template_kwargs) {
            return openai_error(StatusCode::BAD_REQUEST, message, false);
        }
    }
    // The raw `tools` array is the template's `Tool.model_dump()` source
    // (`defer_loading` never reaches the typed value); the typed list stays
    // intact for sampling/validation.
    let raw_tools = body.get("tools").cloned();
    // `top_k` is an SRT extension the Dynamo request type also drops; the
    // sampling chain below needs it (`get_param("top_k")` in Python
    // `to_sampling_params`). Integers and numeric strings accept, as
    // pydantic's lax `Optional[int]` does; anything else (incl. booleans)
    // rejects.
    let request_top_k = match body.get("top_k").filter(|value| !value.is_null()) {
        None => None,
        Some(value) => match chat_integer(value) {
            Some(top_k) => Some(top_k),
            None => {
                return openai_error(StatusCode::BAD_REQUEST, "top_k must be an integer", false);
            }
        },
    };
    let request_min_p = match body_lax_float(&body, "min_p") {
        Ok(value) => value,
        Err(()) => {
            return openai_error(StatusCode::BAD_REQUEST, "min_p must be a number", false);
        }
    };
    let request_repetition_penalty = match body_lax_float(&body, "repetition_penalty") {
        Ok(value) => value,
        Err(()) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "repetition_penalty must be a number",
                false,
            );
        }
    };
    // The token-id echo flags come off the RAW body, for the same reason as
    // `chat_template_kwargs` above: the Dynamo request type has no such field, so
    // the typed parse below would drop it.
    let Some(return_token_ids) = take_body_flag(&mut body, "return_token_ids") else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "return_token_ids must be a boolean",
            false,
        );
    };
    let Some(return_prompt_token_ids) = take_body_flag(&mut body, "return_prompt_token_ids") else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "return_prompt_token_ids must be a boolean",
            false,
        );
    };
    let Some(continue_final_message) = take_body_flag(&mut body, "continue_final_message") else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "continue_final_message must be a boolean",
            false,
        );
    };
    let Some(separate_reasoning) = take_reasoning_switch(&mut body, "separate_reasoning") else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "separate_reasoning must be a boolean",
            false,
        );
    };
    let Some(stream_reasoning) = take_reasoning_switch(&mut body, "stream_reasoning") else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "stream_reasoning must be a boolean",
            false,
        );
    };
    let generation_controls = match ChatGenerationControls::take(&mut body) {
        Ok(controls) => controls,
        Err(message) => return openai_error(StatusCode::BAD_REQUEST, message, false),
    };
    // The two cache namespaces come off the raw body for the same reason:
    // neither is a Dynamo field, and a chat request that loses them is answered
    // from whichever tenant's prefix the radix tree happened to hold.
    let cache_salt = body.get("cache_salt").cloned();
    let extra_key = body.get("extra_key").cloned();
    // Normalize Python-compatible inputs before Dynamo checks required and duplicate fields.
    default_stream_options(&mut body);
    fold_assistant_reasoning_alias(&mut body);
    let request: CreateChatCompletionRequest = match serde_json::from_value(body) {
        Ok(request) => request,
        Err(error) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                format!("Invalid request: {error}"),
                false,
            );
        }
    };
    if request.model != state.server_args.served_model_name {
        return openai_error(
            StatusCode::BAD_REQUEST,
            format!("The model `{}` does not exist", request.model),
            false,
        );
    }
    if request.messages.is_empty() {
        return openai_error(StatusCode::BAD_REQUEST, "messages cannot be empty", false);
    }
    if request.n == Some(0) {
        return openai_error(StatusCode::BAD_REQUEST, "n must be at least 1", false);
    }
    #[allow(deprecated)]
    let max_tokens = request.max_completion_tokens.or(request.max_tokens);
    if max_tokens == Some(0) {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "max_completion_tokens must be positive",
            false,
        );
    }
    if request.modalities.as_ref().is_some_and(|modalities| {
        serde_json::to_value(modalities).is_ok_and(|value| value.to_string().contains("\"audio\""))
    }) || request.audio.is_some()
        || request.prediction.is_some()
        || request.web_search_options.is_some()
        || request.mm_processor_kwargs.is_some()
    {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "audio, prediction, web search, and multimodal inputs are not supported",
            false,
        );
    }
    #[allow(deprecated)]
    if request.function_call.is_some() || request.functions.is_some() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "deprecated function_call/functions are not supported; use tools and tool_choice",
            false,
        );
    }

    let tool_choice = dynamo_tool_choice(&request.tool_choice);
    // `tool_choice: none` on v15 must omit the declarations from the prompt and
    // leave nothing executable (a hallucinated call re-enters as content text).
    let v15_no_tools = state.mistral5 && tool_choice == DynamoToolChoice::None;
    let tools_enabled = request
        .tools
        .as_ref()
        .is_some_and(|tools| !tools.is_empty())
        && tool_choice != DynamoToolChoice::None;
    let parser = match chat_parser(&state, tools_enabled) {
        Ok(parser) => parser,
        Err(message) => return openai_error(StatusCode::BAD_REQUEST, message, false),
    };
    let tools = chat_tools(&request);
    let tools_slice = tools.as_deref().unwrap_or_default();

    let RenderedChat {
        request,
        mut prompt,
        mut assistant_prefix,
        image_data,
        mut image_slots,
        mut video_plan,
    } = match render_chat_request(
        &state,
        request,
        request_template_kwargs,
        if v15_no_tools { None } else { raw_tools },
        ImageRoles::User,
        continue_final_message,
        &[],
    ) {
        Ok(prepared) => prepared,
        Err(response) => return response,
    };

    // Rendering decides the parser's initial state and scheduler requirement.
    // The request switches affect only delivery, after that choice is made.
    let (reasoning_parser, require_reasoning) = match &prompt {
        // v15: reasoning is an OPTIONAL `[THINK]` block (handled natively, not by
        // the Dynamo `mistral` parser which forces reasoning from the first token).
        ChatPrompt::NativeIds(_) => (ReasoningMode::mistral5(), false),
        ChatPrompt::Text(text) => reasoning_for_chat_continuation(
            state.server_args.reasoning_parser.as_deref(),
            text,
            assistant_prefix.as_deref(),
        ),
    };
    let reasoning_parser =
        reasoning_parser.with_chat_delivery(separate_reasoning, stream_reasoning, tools_enabled);

    // Python sends a text prompt back through the tokenizer for multimodal
    // models, even when the request has no image. Only media from the rendered
    // history can consume image slots; placeholder text in the prefix is literal.
    if state.server_args.model_is_multimodal()
        && let ChatPrompt::Text(prompt) = &mut prompt
        && let Some(prefix) = assistant_prefix.take()
    {
        let image_count = video_plan.as_ref().map_or_else(
            || {
                image_data
                    .as_ref()
                    .and_then(rmpv::Value::as_array)
                    .map_or(0, |sources| sources.len())
            },
            |plan| {
                plan.kinds
                    .iter()
                    .filter(|&&kind| kind == MediaKind::Image)
                    .count()
            },
        );
        let literal_slots = prefix.matches(IMAGE_PAD).count();
        if literal_slots != 0 {
            let slots = image_slots.get_or_insert_with(|| vec![true; image_count]);
            slots.resize(slots.len() + literal_slots, false);
        }
        let literal_video_slots = prefix.matches(VIDEO_PAD).count();
        if literal_video_slots != 0
            && let Some(plan) = video_plan.as_mut()
        {
            let plan = Arc::get_mut(plan).expect("video plan is uniquely owned before fanout");
            let video_count = plan
                .kinds
                .iter()
                .filter(|&&kind| kind == MediaKind::Video)
                .count();
            let slots = plan
                .video_slots
                .get_or_insert_with(|| vec![true; video_count]);
            slots.resize(slots.len() + literal_video_slots, false);
        }
        prompt.push_str(&prefix);
    }

    // Resolve Chat's raw sampling extensions at intake. Only repetition_penalty
    // remains Chat-only; chat_sampling resolves min_p for translated routes too.
    let model_defaults = &state.server_args.model_config.default_sampling_params;
    let defaults = SamplingDefaults {
        min_p: request_min_p.or(model_defaults.min_p).unwrap_or(0.0),
        repetition_penalty: request_repetition_penalty
            .or(model_defaults.repetition_penalty)
            .unwrap_or(1.0),
        ..SamplingDefaults::CHAT
    }
    .with_model_defaults(model_defaults);
    let mut sampling =
        match chat_sampling_params(&request, &defaults, request_top_k).and_then(|mut sampling| {
            generation_controls.apply(&mut sampling);
            finish_chat_sampling(
                sampling,
                parser.as_deref(),
                &tool_choice,
                tools_slice,
                request.parallel_tool_calls,
                &state.server_args,
            )
        }) {
            Ok(sampling) => sampling,
            Err(message) => {
                return openai_error(StatusCode::BAD_REQUEST, message, false);
            }
        };
    if let Err(error) = apply_thinking_budget(&mut sampling, thinking_budget) {
        return openai_error(StatusCode::BAD_REQUEST, error.to_string(), false);
    }

    let stream = request.stream.unwrap_or(false);
    if let Some(message) =
        token_ids_stream_rejection(stream, return_token_ids, return_prompt_token_ids)
    {
        return openai_error(StatusCode::BAD_REQUEST, message, false);
    }
    let n = request.n.unwrap_or(1) as usize;
    // Resolved before the first submission, so a malformed namespace is a 400
    // with nothing in flight. Every choice of the request gets the one value,
    // because Python expanded the single prompt's namespace over `n`.
    let (cache_salt, extra_key) = match (
        cache_namespace(cache_salt.as_ref(), "cache_salt", n),
        cache_namespace(extra_key.as_ref(), "extra_key", n),
    ) {
        (Ok(salt), Ok(key)) => (salt, key),
        (Err(message), _) | (_, Err(message)) => {
            return openai_error(StatusCode::BAD_REQUEST, message, false);
        }
    };
    // Every choice carries its own copy of the media, so this is a broadcast and
    // pays the native path's clone budget — `n == 1` is not a broadcast and is
    // never charged. Checked once, before the first submission.
    if let Some(image_data) = image_data.as_ref()
        && let Err(error) = check_broadcast_budget(image_data.heap_bytes(), n, "image_data")
    {
        return openai_error(StatusCode::BAD_REQUEST, error.to_string(), false);
    }
    let want_logprobs = request.logprobs.unwrap_or(false);
    let parallel_tool_calls = request.parallel_tool_calls.unwrap_or(true);
    let stream_tool_choice = request.tool_choice.clone();
    let uses_tool_call_structural_tag = sampling.structural_tag.is_some();
    let service_tier = request.service_tier;
    let response_id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let created = unix_seconds_u32();
    let model = request.model;
    let (include_usage, continuous_usage) = should_include_usage(
        request.stream_options,
        state.server_args.stream_response_default_include_usage,
    );
    let mut guard = AbortGuard::new_empty(state.senders.clone());
    let mut submitted = Vec::with_capacity(n);
    // Prompt-id cells, one per choice, in `submitted` order: the flags are
    // request-level, so a request either fills every slot or none does. Unrequested
    // leaves this empty and untouched — no allocation, no merge, no wire change.
    let mut prompt_token_ids = Vec::new();

    let mut prompt = Some(prompt);
    // One fetch per request, whatever `n` is. `image_data` and `image_slots`
    // move into the base copy — no second clone of the inline payload — every
    // choice below still gets its own `MmData`, and cloning `prefetched`
    // bumps `Bytes` refcounts rather than copying buffers. Runs after the
    // budget check and validation, before the first submission; a failed
    // fetch is this route's plain 400.
    let mut base_mm = image_data.map(|data| chat_mm(data, image_slots, video_plan));
    if let Some(mm) = base_mm.as_mut()
        && let Err(error) = crate::api_server::prefetch::prefetch(mm).await
    {
        return openai_error(StatusCode::BAD_REQUEST, error, false);
    }
    for index in 0..n {
        let rid = Rid::from_client(&format!("{response_id}-{index}"));
        let choice_prompt = if index + 1 == n {
            prompt.take().expect("last chat choice owns the prompt")
        } else {
            prompt
                .as_ref()
                .expect("chat prompt exists until the last choice")
                .clone()
        };
        // The choice's prompt-id cell, filled by the intake stage with the ids it
        // actually submits (see `to_scheduler::push_to_ring`). `None` when the
        // client asked for no echo: no allocation, no write, no wire change.
        let cell = (return_token_ids || return_prompt_token_ids).then(|| Arc::new(OnceLock::new()));
        let (text, input_ids) = choice_prompt.into_inputs();
        let native = GenerateRequest {
            rid: rid.clone(),
            text,
            input_ids,
            tekken_output_controls: state.mistral5,
            assistant_prefix: if index + 1 == n {
                assistant_prefix.take()
            } else {
                assistant_prefix.clone()
            },
            prompt_token_ids: cell.clone(),
            // Rendered templates own their special tokens — the pool must not
            // add another BOS/EOS (Python's `add_special_tokens=False`).
            skip_special_tokens: true,
            // The same `image_data` a native `/generate` call would carry, so the
            // request enters the pipeline through the one door that exists; URL
            // sources in it were fetched once for the whole request above.
            mm: base_mm.as_ref().map(|mm| copy_mm(mm)),
            sampling_params: sampling.clone(),
            stream,
            require_reasoning,
            return_logprob: want_logprobs,
            logprob_start_len: -1,
            top_logprobs_num: request.top_logprobs.unwrap_or(0) as i64,
            return_text_in_logprobs: want_logprobs.then_some(true),
            cache_salt: cache_salt.clone(),
            extra_key: extra_key.clone(),
            ..Default::default()
        };
        let rx = match submit_generation(&state, native, stream, &mut guard).await {
            Ok(rx) => rx,
            Err(response) => return response,
        };
        submitted.push((index, rid, rx));
        if let Some(cell) = cell {
            prompt_token_ids.push(cell);
        }
    }

    if stream {
        let event_stream = chat_event_stream(
            submitted,
            guard,
            response_id,
            model,
            created,
            want_logprobs,
            include_usage,
            continuous_usage,
            parser,
            reasoning_parser,
            tools,
            stream_tool_choice,
            uses_tool_call_structural_tag,
            parallel_tool_calls,
            service_tier,
            None,
            state.server_args.enable_cache_report,
        )
        .map(|data| Ok::<_, Infallible>(Event::default().data(data)));
        Sse::new(event_stream).into_response()
    } else {
        unary_chat(
            submitted,
            guard,
            response_id,
            model,
            created,
            want_logprobs,
            parser,
            reasoning_parser,
            // v15 `none` executes nothing: no advertised names (the jail's
            // streaming counterpart enforces the same through `choice`).
            if v15_no_tools { None } else { tools },
            parallel_tool_calls,
            service_tier,
            state.server_args.enable_cache_report,
            return_token_ids,
            prompt_token_ids,
        )
        .await
    }
}

/// Chat Completions accepts user images. The Responses and Anthropic
/// adapters also translate image observations returned by tools.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ImageRoles {
    User,
    UserAndTool,
}

/// Image-only compatibility walk used by the existing image helpers and
/// tests. Typed Chat uses [`chat_media_data`] so images and clips share one
/// ordered source array.
#[cfg(test)]
fn chat_image_data(messages: &Value, roles: ImageRoles) -> Result<Vec<String>, String> {
    chat_media_data(messages, roles, false, usize::MAX).map(|(sources, _)| sources)
}

/// Walk the serialized messages once in render order. The returned sources are
/// packed into the existing `image_data` array; `kinds` has one entry per source.
/// Videos are enabled only for the typed Chat route, never for Responses or
/// Anthropic translations or for the image-only helper above.
fn chat_media_data(
    messages: &Value,
    roles: ImageRoles,
    allow_videos: bool,
    item_limit: usize,
) -> Result<(Vec<String>, Vec<MediaKind>), String> {
    let mut sources = Vec::new();
    let mut kinds = Vec::new();
    if !contains_media(messages) {
        return Ok((sources, kinds));
    }
    for message in messages.as_array().into_iter().flatten() {
        let parts = match message.get("content") {
            Some(serde_json::Value::Array(parts)) => parts.as_slice(),
            _ => continue,
        };
        let role = message.get("role").and_then(Value::as_str);
        for part in parts {
            let Some(part) = part.as_object() else {
                continue;
            };
            let kind = part
                .get("type")
                .and_then(serde_json::Value::as_str)
                .filter(|kind| *kind != "text")
                .or_else(|| {
                    ["image_url", "image"]
                        .into_iter()
                        .find(|key| part.contains_key(*key))
                        .or_else(|| {
                            if allow_videos {
                                ["video_url", "video"]
                                    .into_iter()
                                    .find(|key| part.contains_key(*key))
                            } else {
                                None
                            }
                        })
                })
                .unwrap_or("text");
            if kind == "text" {
                continue;
            }
            let media_kind = match kind {
                "image_url" | "image" => MediaKind::Image,
                "video_url" | "video" if allow_videos => MediaKind::Video,
                _ => return Err(format!("{kind} message content is not supported")),
            };
            if media_kind == MediaKind::Image {
                if role != Some("user")
                    && !(roles == ImageRoles::UserAndTool && role == Some("tool"))
                {
                    return Err(match roles {
                        ImageRoles::User => "images are only supported in user messages",
                        ImageRoles::UserAndTool => {
                            "images are only supported in user messages and tool results"
                        }
                    }
                    .into());
                }
            } else if role != Some("user") {
                return Err("videos are only supported in user messages".into());
            }
            let url = match media_kind {
                MediaKind::Image => part
                    .get("image_url")
                    .and_then(|image| image.get("url"))
                    .or_else(|| part.get("image"))
                    .and_then(serde_json::Value::as_str),
                MediaKind::Video => part
                    .get("video_url")
                    .and_then(|video| {
                        video
                            .get("url")
                            .and_then(serde_json::Value::as_str)
                            .or_else(|| video.as_str())
                    })
                    .or_else(|| {
                        part.get("video").and_then(|video| {
                            video
                                .get("url")
                                .and_then(serde_json::Value::as_str)
                                .or_else(|| video.as_str())
                        })
                    }),
            };
            let Some(url) = url else {
                return Err(match media_kind {
                    MediaKind::Image => "image message content must carry a URL".into(),
                    // Keep the legacy empty-object rejection wording.
                    MediaKind::Video => format!("{kind} message content is not supported"),
                });
            };
            if media_kind == MediaKind::Video && url.is_empty() {
                return Err(format!("{kind} message content is not supported"));
            }
            match media_kind {
                MediaKind::Image => {
                    if !is_inline_image_data_url(url) && !is_http_image_url(url) {
                        return Err(
                            "unsupported image source: only inline data:image/gif, data:image/jpeg, \
                             data:image/png and data:image/webp base64 URLs and http(s) URLs are \
                             supported; file URLs are never fetched"
                                .to_string(),
                        );
                    }
                }
                MediaKind::Video => {
                    let inline = inline_video_data_url(url);
                    if inline.is_none() && !is_http_image_url(url) {
                        return Err("unsupported video source: only inline data:video/mp4 or \
                             data:video/webm base64 URLs and http(s) URLs are supported; \
                             file URLs are never fetched"
                            .to_string());
                    }
                    // Charge the encoded size before cloning the source into
                    // image_data and then into each n-choice request. This is
                    // the same pre-decode ceiling used by media fetch.
                    if let Some(encoded) = inline
                        && encoded.len() as u64 / 4 * 3 > sglang_mm::common::fetch::MAX_FETCH_BYTES
                    {
                        return Err(format!(
                            "video source exceeds the inline media size limit of {} bytes",
                            sglang_mm::common::fetch::MAX_FETCH_BYTES
                        ));
                    }
                }
            }
            // Reject the next source before cloning a potentially large URL.
            if sources.len() >= item_limit {
                return Err(format!(
                    "multimodal request exceeds {item_limit} media items"
                ));
            }
            sources.push(url.to_owned());
            kinds.push(media_kind);
        }
    }
    Ok((sources, kinds))
}

fn validated_chat_media(
    state: &AppState,
    messages: &Value,
    roles: ImageRoles,
    allow_videos: bool,
) -> Result<(Vec<String>, Vec<MediaKind>), Response> {
    let (sources, kinds) = chat_media_data(messages, roles, allow_videos, MAX_ITEMS_PER_REQUEST)
        .map_err(|message| openai_error(StatusCode::BAD_REQUEST, message, false))?;
    if !sources.is_empty() && !state.server_args.model_is_multimodal() {
        let has_videos = kinds.iter().any(|kind| *kind == MediaKind::Video);
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            if has_videos {
                "video content requires a multimodal model"
            } else {
                "image content requires a multimodal model"
            },
            false,
        ));
    }
    Ok((sources, kinds))
}

/// An in-memory GIF/PNG/JPEG/WEBP `data:` URL — the only image source this endpoint
/// decodes without I/O (the MM worker decodes the base64 inline).
pub(super) fn is_inline_image_data_url(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("data:image/") else {
        return false;
    };
    let Some(mime) = rest.split([';', ',']).next() else {
        return false;
    };
    matches!(mime, "gif" | "png" | "jpeg" | "jpg" | "webp")
        && rest[mime.len()..]
            .strip_prefix(";base64,")
            .is_some_and(|base64| !base64.is_empty())
}

/// Return the nonempty base64 payload of an allowed inline video URL.
fn inline_video_data_url(url: &str) -> Option<&str> {
    let rest = url.strip_prefix("data:video/")?;
    let mime = rest.split([';', ',']).next()?;
    if !matches!(mime, "mp4" | "webm") {
        return None;
    }
    rest[mime.len()..]
        .strip_prefix(";base64,")
        .filter(|base64| !base64.is_empty())
}

/// The ordered image sources in the shape a native `/generate` body's
/// `image_data` takes — an `rmpv` array of the source strings, `None` for the
/// text-only case — so the chat route feeds the existing MM worker pool instead
/// of a text-only stand-in and the request reaches the scheduler with its media
/// attached. Packed once per request; each choice takes its own copy, exactly as
/// `into_requests` broadcasts one scalar `image_data` across a batch.
fn chat_image_payload(images: Vec<String>) -> Option<rmpv::Value> {
    (!images.is_empty())
        .then(|| rmpv::Value::Array(images.into_iter().map(rmpv::Value::from).collect()))
}

/// A remote image source — the only image source that needs I/O: the route
/// fetches it once through the prefetch step before submitting anything.
/// Re-exported by `openai.rs` for the Anthropic route, which funnels URL
/// sources into the same message walk.
pub(in crate::api_server) fn is_http_image_url(url: &str) -> bool {
    url.starts_with("http://") || url.starts_with("https://")
}

/// One choice's packed sources. A text request keeps `mm` unset. URL sources
/// are still plain strings here; the route's prefetch step fills `prefetched`
/// before the request is submitted.
fn chat_mm(
    image_data: rmpv::Value,
    image_slots: Option<Vec<bool>>,
    video_plan: Option<Arc<VideoPlan>>,
) -> Box<MmData> {
    Box::new(MmData {
        image_data: Some(image_data),
        image_slots,
        video_plan,
        ..Default::default()
    })
}

/// Another choice's copy of the fetched sources. Cloning `prefetched` bumps
/// `Bytes` refcounts — downloaded bytes are not re-copied per choice.
fn copy_mm(mm: &MmData) -> Box<MmData> {
    Box::new(MmData {
        image_data: mm.image_data.clone(),
        image_slots: mm.image_slots.clone(),
        video_plan: mm.video_plan.clone(),
        prefetched: mm.prefetched.clone(),
        ..Default::default()
    })
}

/// All three chat-shaped routes consume the same control-marked v15 stream.
/// Even without tools, the v15 parser must unescape literal content.
pub(in crate::api_server) fn chat_parser(
    state: &AppState,
    tools_enabled: bool,
) -> Result<Option<String>, &'static str> {
    let parser = state.server_args.tool_call_parser.as_deref();
    if tools_enabled && parser.is_none() {
        return Err("tool calls require --tool-call-parser");
    }
    Ok(if state.mistral5 {
        Some(super::tools::MISTRAL5_PARSER.to_owned())
    } else if tools_enabled {
        parser.map(str::to_owned)
    } else {
        None
    })
}

/// A template produces exactly one input. Tekken structural IDs cannot be
/// round-tripped through text without reinterpreting literal user content.
#[derive(Clone, Debug)]
pub(in crate::api_server) enum ChatPrompt {
    Text(String),
    NativeIds(Vec<i32>),
}

impl ChatPrompt {
    pub(in crate::api_server) fn into_inputs(self) -> (Option<String>, Option<Vec<i32>>) {
        match self {
            Self::Text(text) => (Some(text), None),
            Self::NativeIds(ids) => (None, Some(ids)),
        }
    }

    pub(in crate::api_server) fn reasoning(&self, name: Option<&str>) -> (Option<String>, bool) {
        match self {
            Self::Text(text) => reasoning_for_prompt(name, text),
            Self::NativeIds(_) => (Some(super::reasoning::MISTRAL5_OPTIONAL.to_owned()), false),
        }
    }
}

/// Render translated Responses and Anthropic histories for one generation.
/// Keep the template and native media payload bound to the same ordered
/// history, including image parts within individual tool responses.
pub(in crate::api_server) fn prepare_chat_with_media(
    state: &AppState,
    request: CreateChatCompletionRequest,
    request_template_kwargs: Option<Map<String, Value>>,
    raw_tools: Option<Value>,
) -> Result<(CreateChatCompletionRequest, ChatPrompt, Option<Box<MmData>>), Response> {
    prepare_chat_with_context(state, request, request_template_kwargs, raw_tools, &[])
}

pub(super) fn prepare_chat_with_context(
    state: &AppState,
    mut request: CreateChatCompletionRequest,
    request_template_kwargs: Option<Map<String, Value>>,
    mut raw_tools: Option<Value>,
    standalone_outputs: &[bool],
) -> Result<(CreateChatCompletionRequest, ChatPrompt, Option<Box<MmData>>), Response> {
    if state.mistral5 {
        let choice = dynamo_tool_choice(&request.tool_choice);
        if choice == DynamoToolChoice::None {
            request.tools = None;
            raw_tools = None;
        }
    }
    let RenderedChat {
        request,
        prompt,
        image_data,
        image_slots,
        video_plan,
        ..
    } = render_chat_request(
        state,
        request,
        request_template_kwargs,
        raw_tools,
        ImageRoles::UserAndTool,
        false,
        standalone_outputs,
    )?;
    let mm = image_data.map(|data| chat_mm(data, image_slots, video_plan));
    Ok((request, prompt, mm))
}

struct RenderedChat {
    request: CreateChatCompletionRequest,
    prompt: ChatPrompt,
    assistant_prefix: Option<String>,
    image_data: Option<rmpv::Value>,
    image_slots: Option<Vec<bool>>,
    video_plan: Option<Arc<VideoPlan>>,
}

/// Render the chat template for an OpenAI request, mapping a missing
/// formatter or a render failure to the standard 400. Only text prompts
/// need a pass through the tokenizer pool.
/// `request_template_kwargs` is the raw `chat_template_kwargs` object lifted
/// out of the request body before the typed parse; it is merged with the
/// server's `--default-chat-template-kwargs` per
/// [`resolve_chat_template_kwargs`] and reaches the template through
/// [`TemplatedChatRequest`]. `raw_tools` is the wire `tools` array (the
/// Python-shaped template declarations are rebuilt from it, per
/// [`chat_template_tool_declarations`]); `None` falls back to the typed
/// request value.
fn render_chat_request(
    state: &AppState,
    mut request: CreateChatCompletionRequest,
    request_template_kwargs: Option<Map<String, Value>>,
    raw_tools: Option<Value>,
    roles: ImageRoles,
    continue_final_message: bool,
    standalone_outputs: &[bool],
) -> Result<RenderedChat, Response> {
    let Some(formatter) = state.chat_formatter.clone() else {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "this model has no usable chat template",
            false,
        ));
    };
    // Native Mistral5 v15: build the prompt as a token-id sequence (raw text runs
    // + structural specials by construction) and hand it to the request already
    // tokenized, so the tokenizer pool never re-tokenizes (and re-splits) caller
    // text. The native renderer also keeps a continued assistant turn open.
    if matches!(formatter, ChatFormatter::Mistral5) {
        return render_mistral5_request(
            state,
            request,
            request_template_kwargs,
            raw_tools,
            roles,
            continue_final_message,
            standalone_outputs,
        );
    }
    let template_kwargs = resolve_chat_template_kwargs(
        &request,
        request_template_kwargs,
        state
            .server_args
            .default_chat_template_kwargs
            .as_ref()
            .map(|kwargs| &kwargs.0),
    )
    .map_err(|message| openai_error(StatusCode::BAD_REQUEST, message, false))?;
    // Python `_apply_jinja_template` runs `normalize_assistant_tool_call_arguments`
    // over the history before rendering; malformed assistant tool-call arguments
    // 400 rather than reaching the template raw.
    let mut history_messages = normalized_chat_messages(&request, true)
        .map_err(|message| openai_error(StatusCode::BAD_REQUEST, message, false))?;
    let assistant_prefix =
        if continue_final_message && matches!(formatter, ChatFormatter::HuggingFace(_)) {
            take_final_assistant_text(&mut history_messages)
        } else {
            None
        };
    let (sources, kinds) =
        validated_chat_media(state, &history_messages, roles, roles == ImageRoles::User)?;
    // Template stops first, then the request's own — Python
    // `_apply_conversation_template` (`conv.stop_str` + `request.stop`). A
    // token-id stop cannot be merged into the string list (Python has no such
    // field), so it is kept alone.
    merge_template_stops(&mut request, &formatter);
    let mut input = TemplatedChatRequest {
        request: &request,
        template_kwargs: template_kwargs.into_iter().collect(),
        messages: history_messages,
        tool_declarations: chat_template_tool_declarations(&request, raw_tools.as_ref()),
    };
    let prompt = formatter.render(&input).map_err(|error| {
        openai_error(
            StatusCode::BAD_REQUEST,
            format!("chat template render failed: {error}"),
            false,
        )
    })?;
    // With tool truncation a media marker can be dropped while an equal number
    // of literal placeholders survive. Count alone cannot prove association.
    let check_truncation = !sources.is_empty()
        && roles == ImageRoles::UserAndTool
        && input
            .template_kwargs
            .get("max_tool_response_chars")
            .and_then(Value::as_u64)
            .is_some_and(|limit| limit > 0);
    let image_count = kinds
        .iter()
        .filter(|&&kind| kind == MediaKind::Image)
        .count();
    let video_count = kinds
        .iter()
        .filter(|&&kind| kind == MediaKind::Video)
        .count();
    let has_videos = video_count != 0;
    let (image_slots, video_slots) = if has_videos {
        video_slot_masks(&formatter, &mut input, &prompt, &kinds)
            .map_err(|message| openai_error(StatusCode::BAD_REQUEST, message, false))?
    } else {
        let image_slots = image_slot_mask(
            &formatter,
            &mut input,
            &prompt,
            image_count,
            check_truncation,
        )
        .map_err(|message| openai_error(StatusCode::BAD_REQUEST, message, false))?;
        (image_slots, None)
    };
    let video_plan = has_videos.then(|| Arc::new(VideoPlan { kinds, video_slots }));
    Ok(RenderedChat {
        request,
        prompt: ChatPrompt::Text(prompt),
        assistant_prefix,
        image_data: chat_image_payload(sources),
        image_slots,
        video_plan,
    })
}

/// Build the native Mistral5 v15 token-id prompt for a chat request.
fn render_mistral5_request(
    state: &AppState,
    request: CreateChatCompletionRequest,
    request_template_kwargs: Option<Map<String, Value>>,
    raw_tools: Option<Value>,
    roles: ImageRoles,
    continue_final_message: bool,
    standalone_outputs: &[bool],
) -> Result<RenderedChat, Response> {
    let messages = normalized_chat_messages(&request, false)
        .map_err(|message| openai_error(StatusCode::BAD_REQUEST, message, false))?;
    let (mut sources, mut kinds) =
        validated_chat_media(state, &messages, roles, roles == ImageRoles::User)?;
    let mut msgs = super::mistral5::parse_messages(&messages)
        .map_err(|message| openai_error(StatusCode::BAD_REQUEST, message, false))?;
    for (msg, standalone) in msgs
        .iter_mut()
        .filter(|msg| msg.role == super::mistral5::Role::Tool)
        .zip(standalone_outputs)
    {
        if *standalone {
            msg.role = super::mistral5::Role::StandaloneContext;
        }
    }
    if continue_final_message
        && let Some(last) = msgs.last_mut()
        && last.role == super::mistral5::Role::Assistant
    {
        // The v15 prefix is an intact assistant turn without its final EOS.
        last.prefix = true;
    }
    let enc = state
        .tokenizer
        .as_ref()
        .ok_or_else(|| openai_error(StatusCode::BAD_REQUEST, "tokenizer unavailable", false))?;
    // Reasoning effort follows the SAME precedence as every other template
    // kwarg (`resolve_chat_template_kwargs`, mirroring Python 3.3.1's
    // `resolve_chat_template_kwargs`): explicit non-null
    // `chat_template_kwargs.reasoning_effort` > the request field >
    // `default_chat_template_kwargs` > the native default (high). A JSON null
    // counts as absent (Python pops it) and cannot mask an explicit field
    // (review #4). Outside the v15 tiers the request is rejected — a silent
    // default hid the numeric-effort bug (review #5).
    let kwargs = resolve_chat_template_kwargs(
        &request,
        request_template_kwargs,
        state
            .server_args
            .default_chat_template_kwargs
            .as_ref()
            .map(|kwargs| &kwargs.0),
    )
    .map_err(|message| openai_error(StatusCode::BAD_REQUEST, message, false))?;
    let effort = kwargs
        .get("reasoning_effort")
        .cloned()
        .map(mistral5_effort)
        .transpose()
        .map_err(|message| openai_error(StatusCode::BAD_REQUEST, message, false))?
        .unwrap_or(super::mistral5::Effort::High);
    let (ids, media_order) = super::mistral5::render_prompt_ids_with_media_order(
        &msgs,
        raw_tools.as_ref(),
        effort,
        enc.as_ref(),
    )
    .map_err(|message| openai_error(StatusCode::BAD_REQUEST, message, false))?;
    if media_order.len() != sources.len() || media_order.len() != kinds.len() {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "native media order does not match validated sources",
            false,
        ));
    }
    let mut source_slots = sources.into_iter().map(Some).collect::<Vec<_>>();
    let mut kind_slots = kinds.into_iter().map(Some).collect::<Vec<_>>();
    let mut ordered_sources = Vec::with_capacity(media_order.len());
    let mut ordered_kinds = Vec::with_capacity(media_order.len());
    for index in media_order {
        let source = source_slots.get_mut(index).and_then(|slot| slot.take());
        let kind = kind_slots.get_mut(index).and_then(|slot| slot.take());
        let (Some(source), Some(kind)) = (source, kind) else {
            return Err(openai_error(
                StatusCode::BAD_REQUEST,
                "native media order is not a permutation of validated sources",
                false,
            ));
        };
        ordered_sources.push(source);
        ordered_kinds.push(kind);
    }
    sources = ordered_sources;
    kinds = ordered_kinds;
    let has_videos = kinds.iter().any(|kind| *kind == MediaKind::Video);
    let video_plan = has_videos.then(|| {
        Arc::new(VideoPlan {
            kinds,
            // Native Mistral5 emits one structural IMG per typed source, in
            // source order; unlike Qwen's text render there are no literal
            // textual pads to mask here.
            video_slots: None,
        })
    });
    Ok(RenderedChat {
        request,
        prompt: ChatPrompt::NativeIds(ids),
        assistant_prefix: None,
        // The native renderer inserts structural IMG ids directly, so every
        // slot belongs to its corresponding source without a literal mask.
        image_data: chat_image_payload(sources),
        image_slots: None,
        video_plan,
    })
}

/// Map a request effort value onto the v15 tiers. `low|high|max` (plus the
/// OpenAI alias spellings) map directly; the normalized numeric effort the
/// shared pipeline accepts (`[0.0, 0.99]`) maps through monotone thirds;
/// anything else is a 400, never a silent default (the old `as_i64` on floats
/// turned every numeric effort into `max`). **`none` is rejected**: this
/// checkpoint's v15 settings accept only the three tiers (mistral-common's
/// `V15Effort`), so reasoning cannot be switched off — omitting the settings
/// block must not be sold as "off" (review #4).
fn mistral5_effort(value: Value) -> Result<super::mistral5::Effort, String> {
    use super::mistral5::Effort;
    match &value {
        Value::String(s) if matches!(s.trim().to_ascii_lowercase().as_str(), "none" | "false") => {
            Err(
                "reasoning_effort 'none' is not supported by Mistral5 (NemoChonk): reasoning is                  always on, valid tiers are low|high|max"
                    .to_string(),
            )
        }
        Value::String(s) => Effort::from_request(s).ok_or_else(|| {
            format!("unsupported reasoning_effort {s:?} for Mistral5: use low|high|max")
        }),
        Value::Number(n) => n.as_f64().and_then(Effort::from_normalized).ok_or_else(|| {
            "numeric reasoning_effort for Mistral5 must be a float in [0.0, 0.99]".to_string()
        }),
        Value::Null => Ok(Effort::None),
        other => Err(format!("invalid reasoning_effort {other}")),
    }
}

fn take_final_assistant_text(messages: &mut Value) -> Option<String> {
    let rows = messages.as_array_mut()?;
    let last = rows.last_mut()?;
    if last.get("role").and_then(Value::as_str) != Some("assistant") {
        return None;
    }
    let Value::String(text) = last.get_mut("content")? else {
        return None;
    };
    let text = std::mem::take(text);
    rows.pop();
    (!text.is_empty()).then_some(text)
}

/// The template emits the same spelling that a code sample can quote.
/// When association is ambiguous, render a second time with a tag for
/// each typed image. Only the original, unmodified render is tokenized.
fn image_slot_mask(
    formatter: &ChatFormatter,
    input: &mut TemplatedChatRequest<'_>,
    prompt: &str,
    image_count: usize,
    check_truncation: bool,
) -> Result<Option<Vec<bool>>, String> {
    const IMAGE: &str = "<|vision_start|><|image_pad|><|vision_end|>";
    const AMBIGUOUS: &str = "cannot associate rendered image placeholders with image parts";
    if image_count == 0 || (!check_truncation && prompt.matches(IMAGE_PAD).count() <= image_count) {
        return Ok(None);
    }

    // In a length-limited tool response an appended tag can push an
    // otherwise valid image across the cutoff. Substitute a tag of exactly
    // the placeholder width instead. Numbered images must retain the
    // template's own counter, so keep the append-and-verify probe there.
    let substitute = check_truncation
        && input
            .template_kwargs
            .get("add_vision_id")
            .and_then(Value::as_bool)
            != Some(true);
    let mut tag = uuid::Uuid::new_v4().simple().to_string();
    if substitute {
        tag = format!("{tag:_<width$}", width = IMAGE.len());
    }
    for message in input.messages.as_array_mut().ok_or(AMBIGUOUS)? {
        let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        let image_part =
            |part: &Value| part.get("image_url").is_some() || part.get("image").is_some();
        if substitute && parts.iter().any(image_part) {
            // Dynamo joins an all-text array with newlines. Build the exact
            // concatenation emitted for the original mixed parts instead.
            let mut text = String::new();
            for part in parts {
                text.push_str(if image_part(part) {
                    &tag
                } else {
                    part.get("text").and_then(Value::as_str).ok_or(AMBIGUOUS)?
                });
            }
            message["content"] = Value::String(text);
        } else {
            for i in (0..parts.len()).rev() {
                if image_part(&parts[i]) {
                    parts.insert(i + 1, serde_json::json!({"type":"text", "text":tag}));
                }
            }
        }
    }
    let probe = formatter.render(input).map_err(|_| AMBIGUOUS)?;
    // Never guess from order if the template handles the added text differently.
    if probe.replace(&tag, if substitute { IMAGE } else { "" }) != prompt {
        return Err(AMBIGUOUS.into());
    }
    let mut slots = Vec::new();
    let mut rest = probe.as_str();
    while let Some((before, after)) = rest.split_once(&tag) {
        let text = if substitute {
            before
        } else {
            before.strip_suffix(IMAGE).ok_or(AMBIGUOUS)?
        };
        slots.extend(text.matches(IMAGE_PAD).map(|_| false));
        slots.push(true);
        rest = after;
    }
    slots.extend(rest.matches(IMAGE_PAD).map(|_| false));
    if slots.iter().filter(|&&real| real).count() != image_count {
        return Err(AMBIGUOUS.into());
    }
    Ok((slots.len() > image_count).then_some(slots))
}

/// Bind all typed media in one tagged render. Tags are distinct and appear in
/// source order; removing them must reproduce the original prompt exactly.
fn video_slot_masks(
    formatter: &ChatFormatter,
    input: &mut TemplatedChatRequest<'_>,
    prompt: &str,
    kinds: &[MediaKind],
) -> Result<(Option<Vec<bool>>, Option<Vec<bool>>), String> {
    const AMBIGUOUS: &str = "cannot associate rendered media placeholders with typed sources";
    const IMAGE: &str = "<|vision_start|><|image_pad|><|vision_end|>";
    const VIDEO: &str = "<|vision_start|><|video_pad|><|vision_end|>";
    if kinds.is_empty() {
        return Ok((None, None));
    }

    let mut tags = Vec::with_capacity(kinds.len());
    for _ in kinds {
        tags.push(uuid::Uuid::new_v4().simple().to_string());
    }
    let tag_len = tags[0].len();
    let mut tag_indices = std::collections::HashMap::with_capacity(tags.len());
    for (index, tag) in tags.iter().enumerate() {
        tag_indices.insert(tag.as_str().to_owned(), index);
    }
    let media_part = |part: &Value| {
        if part.get("image_url").is_some() || part.get("image").is_some() {
            Some(MediaKind::Image)
        } else if part.get("video_url").is_some() || part.get("video").is_some() {
            Some(MediaKind::Video)
        } else {
            None
        }
    };
    let mut source_index = 0;
    for message in input.messages.as_array_mut().ok_or(AMBIGUOUS)? {
        let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        let mut i = 0;
        while i < parts.len() {
            if let Some(kind) = media_part(&parts[i]) {
                if kinds.get(source_index) != Some(&kind) {
                    return Err(AMBIGUOUS.into());
                }
                let tag = &tags[source_index];
                parts.insert(i + 1, serde_json::json!({"type":"text", "text":tag}));
                source_index += 1;
                i += 2;
            } else {
                i += 1;
            }
        }
    }
    if source_index != kinds.len() {
        return Err(AMBIGUOUS.into());
    }

    let probe = formatter.render(input).map_err(|_| AMBIGUOUS)?;
    // Scan once for all tags, reconstructing the original prompt at the same
    // time. This avoids one full find/replace pass per media source.
    let mut reconstructed = String::with_capacity(prompt.len());
    let mut found = Vec::with_capacity(tags.len());
    let mut cursor = 0;
    let mut offset = 0;
    while offset + tag_len <= probe.len() {
        if let Some(tag) = probe.get(offset..offset + tag_len)
            && let Some(&source) = tag_indices.get(tag)
        {
            reconstructed.push_str(&probe[cursor..offset]);
            found.push((offset, source));
            cursor = offset + tag_len;
            offset = cursor;
        } else {
            offset += 1;
        }
    }
    reconstructed.push_str(&probe[cursor..]);
    if reconstructed != prompt
        || found.len() != tags.len()
        || !found
            .iter()
            .enumerate()
            .all(|(expected, (_, actual))| expected == *actual)
    {
        return Err(AMBIGUOUS.into());
    }

    let mut image_slots = Vec::new();
    let mut video_slots = Vec::new();
    let mut cursor = 0;
    for (position, source) in found {
        let before = &probe[cursor..position];
        let kind = kinds[source];
        let marker = match kind {
            MediaKind::Image => IMAGE,
            MediaKind::Video => VIDEO,
        };
        let text = before.strip_suffix(marker).ok_or(AMBIGUOUS)?;
        image_slots.extend(text.matches(IMAGE_PAD).map(|_| false));
        video_slots.extend(text.matches(VIDEO_PAD).map(|_| false));
        match kind {
            MediaKind::Image => image_slots.push(true),
            MediaKind::Video => video_slots.push(true),
        }
        cursor = position + tag_len;
    }
    let rest = &probe[cursor..];
    image_slots.extend(rest.matches(IMAGE_PAD).map(|_| false));
    video_slots.extend(rest.matches(VIDEO_PAD).map(|_| false));

    let image_count = kinds
        .iter()
        .filter(|&&kind| kind == MediaKind::Image)
        .count();
    let video_count = kinds.len() - image_count;
    if image_slots.iter().filter(|&&real| real).count() != image_count
        || video_slots.iter().filter(|&&real| real).count() != video_count
        || image_slots.len() != prompt.matches(IMAGE_PAD).count()
        || video_slots.len() != prompt.matches(VIDEO_PAD).count()
    {
        return Err(AMBIGUOUS.into());
    }
    Ok((
        (image_slots.len() > image_count).then_some(image_slots),
        (video_slots.len() > video_count).then_some(video_slots),
    ))
}

/// The request's function tools as Dynamo definitions — the shape the
/// tool-choice constraint, the unary parser and the streaming jail all take.
/// Shared with `/v1/responses`, which reaches the same parser through the
/// chat request it is translated into.
pub(in crate::api_server) fn chat_tools(
    request: &CreateChatCompletionRequest,
) -> Option<Vec<ToolDefinition>> {
    request.tools.as_ref().map(|tools| {
        tools
            .iter()
            .map(|tool| ToolDefinition {
                name: tool.function.name.clone(),
                parameters: tool.function.parameters.clone(),
                strict: tool.function.strict,
            })
            .collect::<Vec<_>>()
    })
}

/// Python's `normalize_tool_content` (`serving_chat.py`), applied to the same
/// serialized history: a tool result sent as a list of pure text parts reaches
/// the template as one plain string joined by a single space. The shared
/// renderer flattens text-only arrays too, but with a newline, so the join has
/// to happen here — Chat's Jinja context only, tool role only, exactly as
/// Python. A string stays a string, a list holding a non-text part stays a
/// list (some templates iterate it), and every other role is untouched.
/// A text part's `text` is required by the request type, so an all-text list
/// always flattens; Python's `" ".join([])` on the empty list is `""`.
fn flatten_tool_content(message: &mut Value) {
    let Some(parts) = message
        .get("content")
        .and_then(Value::as_array)
        .map(|parts| {
            parts
                .iter()
                .map(|part| {
                    (part.get("type").and_then(Value::as_str) == Some("text")).then(|| {
                        part.get("text")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned()
                    })
                })
                .collect::<Option<Vec<String>>>()
        })
    else {
        return;
    };
    if let Some(texts) = parts {
        message["content"] = Value::String(texts.join(" "));
    }
}

/// Python's `normalize_assistant_tool_call_arguments` (strict — the mode
/// `_apply_jinja_template` runs for non-`kimi_k3` encodings), applied to the
/// serialized history: an assistant tool call's `function.arguments` must be
/// a JSON object. A string holding one is replaced by the parsed object, so
/// the template renders per-key parameter elements exactly as the Python
/// serving path does — Dynamo's own pre-parse is skipped for templates that
/// branch on `arguments` being a string (`dynamo-renderer` `oai.rs`), which
/// the Penny template does, so the correction is this adapter's job. Invalid
/// JSON or a non-object value is a 400, never a silently raw render; a
/// non-string value passes through untouched, as in Python. `typed_messages`
/// deliberately keeps the unnormalized typed view — only the Jinja context
/// carries the corrected history (legacy templates render no tool history).
/// Tool results carry [`flatten_tool_content`] on the way through.
fn normalized_chat_messages(
    request: &CreateChatCompletionRequest,
    flatten_tool_parts: bool,
) -> Result<Value, String> {
    let mut messages = serde_json::to_value(&request.messages)
        .map_err(|error| format!("failed to serialize request messages: {error}"))?;
    let Value::Array(rows) = &mut messages else {
        return Ok(messages);
    };
    for message in rows {
        let role = message.get("role").and_then(Value::as_str);
        if role == Some("tool") {
            // The space-join is the JINJA layer's rendering of tool parts.
            // Mistral5 encodes them at the token layer, where mistral-common
            // concatenates verbatim (`abcd`, not `ab cd`) — the v15 route
            // passes false and `parse_messages`'s native content fold applies.
            if flatten_tool_parts {
                flatten_tool_content(message);
            }
            continue;
        }
        if role != Some("assistant") {
            continue;
        }
        // Python ignores non-list `tool_calls` and non-object `function`s.
        let Some(Value::Array(tool_calls)) = message.get_mut("tool_calls") else {
            continue;
        };
        for tool_call in tool_calls {
            let Some(function) = tool_call.get_mut("function").and_then(Value::as_object_mut)
            else {
                continue;
            };
            let Some(arguments) = function.get("arguments").and_then(Value::as_str) else {
                continue;
            };
            let replacement = match serde_json::from_str::<Value>(arguments) {
                Ok(object @ Value::Object(_)) => object,
                Ok(_) => {
                    return Err(
                        "Assistant tool call function.arguments must be a JSON object.".to_string(),
                    );
                }
                Err(_) => {
                    return Err(
                        "Assistant tool call function.arguments must be valid JSON.".to_string()
                    );
                }
            };
            function.insert("arguments".to_string(), replacement);
        }
    }
    Ok(messages)
}

/// The tool declarations Python's `_process_messages` hands the template
/// (`serving_chat.py:1185-1193`): one `Tool.model_dump()` per advertised tool,
/// in pydantic's declared key order with Python defaults — `{"type",
/// "function": {"description": null-able, "name", "parameters": null-able,
/// "strict": false[, "defer_loading"], "defer_loading"}`. NOT Dynamo's
/// `may_be_fix_tool_schema`, which backfills an empty description and an
/// empty-object parameters schema — a token-visible difference against the
/// Python tokenizer. Selection mirrors Python: no tools or
/// `tool_choice: "none"` → nothing; a named choice → only the named tool
/// (empty match → nothing); `auto`/`required` → all. The full typed list
/// still drives sampling/validation untouched.
///
/// Prefers the raw wire array (the typed value has already dropped
/// `defer_loading` and pydantic would keep an explicit one); falls back to
/// the typed serialization for callers without the raw body. An item the
/// typed parse accepted but that is not a `function` object here degrades to
/// skipping (pydantic would have 400ed first).
fn chat_template_tool_declarations(
    request: &CreateChatCompletionRequest,
    raw_tools: Option<&Value>,
) -> Option<Value> {
    let named = match dynamo_tool_choice(&request.tool_choice) {
        DynamoToolChoice::None => return None,
        DynamoToolChoice::Named(name) => Some(name),
        _ => None,
    };
    let items: Vec<Value> = match raw_tools {
        Some(Value::Array(items)) => items.clone(),
        _ => match serde_json::to_value(request.tools.as_deref().unwrap_or_default()) {
            Ok(Value::Array(items)) => items,
            _ => return None,
        },
    };
    let mut declared = Vec::new();
    for item in items {
        let object = item.as_object()?;
        let function = object.get("function")?.as_object()?;
        let name = function.get("name")?.as_str()?;
        if named.as_deref().is_some_and(|selected| selected != name) {
            continue;
        }
        let mut dumped = Map::new();
        dumped.insert(
            "description".to_string(),
            function.get("description").cloned().unwrap_or(Value::Null),
        );
        dumped.insert("name".to_string(), Value::String(name.to_string()));
        dumped.insert(
            "parameters".to_string(),
            function.get("parameters").cloned().unwrap_or(Value::Null),
        );
        dumped.insert(
            "strict".to_string(),
            function
                .get("strict")
                .cloned()
                .filter(|value| value.is_boolean())
                .unwrap_or(Value::Bool(false)),
        );
        let tool_defer = object
            .get("defer_loading")
            .filter(|value| !value.is_null())
            .and_then(pydantic_bool);
        // `_propagate_defer_loading`: a tool-level value fills an unset
        // function-level one; the Function serializer then pops a null
        // `defer_loading` but keeps a set one after `strict`.
        if let Some(defer) = function
            .get("defer_loading")
            .filter(|value| !value.is_null())
            .and_then(pydantic_bool)
            .or(tool_defer)
        {
            dumped.insert("defer_loading".to_string(), Value::Bool(defer));
        }
        let mut tool = Map::new();
        tool.insert(
            "type".to_string(),
            object
                .get("type")
                .cloned()
                .unwrap_or(Value::String("function".to_string())),
        );
        tool.insert("function".to_string(), Value::Object(dumped));
        tool.insert(
            "defer_loading".to_string(),
            tool_defer.map_or(Value::Null, Value::Bool),
        );
        declared.push(Value::Object(tool));
    }
    // Python's `... or None`: an empty selection renders no tools section.
    (!declared.is_empty()).then(|| Value::Array(declared))
}

/// pydantic's lax bool coercion (v2): bools pass, numbers must be exactly
/// 0/1, and the accepted true/false spellings (case- and whitespace-tolerant)
/// map like `BeforeValidator(bool)` — the value `Tool.model_dump()` renders
/// is the coerced boolean, never the wire text. `None` for anything else
/// (pydantic would reject it upstream of the template; the typed request
/// parse does not see `defer_loading`, so this prototype drops it).
fn pydantic_bool(value: &Value) -> Option<bool> {
    match value {
        Value::Bool(b) => Some(*b),
        Value::String(text) => match text.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "f" | "false" | "n" | "no" => Some(false),
            "1" | "on" | "t" | "true" | "y" | "yes" => Some(true),
            _ => None,
        },
        Value::Number(number) => number
            .as_i64()
            .map(|i| matches!(i, 0 | 1).then_some(i == 1))
            .unwrap_or_else(|| {
                number.as_f64().and_then(|f| {
                    if f == 0.0 {
                        Some(false)
                    } else if f == 1.0 {
                        Some(true)
                    } else {
                        None
                    }
                })
            }),
        _ => None,
    }
}

/// Context keys the renderer owns: `dynamo-renderer`'s `render` builds
/// `messages`/`tools`/token/`add_generation_prompt` (plus the mixin-provided
/// `datetime`) itself, and the transformers-side `apply_chat_template` pins
/// the rest of these as its own parameters. A `chat_template_kwargs` entry —
/// request-supplied or a pinned default — trying to replace one is rejected
/// rather than silently overriding the real history or tool schemas.
const RESERVED_TEMPLATE_KWARGS: &[&str] = &[
    "messages",
    "tools",
    "chat_template",
    "add_generation_prompt",
    "bos_token",
    "eos_token",
    "unk_token",
    "datetime",
    "documents",
    "continue_final_message",
    "return_assistant_tokens_mask",
];

/// The server default enables the final usage frame. Only the request can
/// enable per-chunk snapshots, as in Python's `should_include_usage`.
fn should_include_usage(
    stream_options: Option<ChatCompletionStreamOptions>,
    stream_response_default_include_usage: bool,
) -> (bool, bool) {
    match stream_options {
        Some(options) => (
            options.include_usage || stream_response_default_include_usage,
            options.continuous_usage_stats,
        ),
        None => (stream_response_default_include_usage, false),
    }
}

/// Dynamo requires `include_usage`. Python treats a missing or null flag
/// as false. Leave malformed values for the typed parser to reject.
fn default_stream_options(body: &mut Value) {
    let Some(Value::Object(options)) = body.get_mut("stream_options") else {
        return;
    };
    for toggle in ["include_usage", "continuous_usage_stats"] {
        let flag = match options.get(toggle) {
            None | Some(Value::Null) => Some(false),
            // As in `take_body_flag`: `pydantic_bool` trims, Pydantic does not.
            Some(Value::String(text)) if text.trim() != text.as_str() => None,
            Some(value) => pydantic_bool(value),
        };
        if let Some(flag) = flag {
            options.insert(toggle.to_string(), Value::Bool(flag));
        }
    }
}

/// Dynamo treats both spellings as one field and rejects duplicates.
/// On replay, Python keeps even an empty `reasoning_content` string.
/// Only a null canonical field can yield to a string alias.
fn fold_assistant_reasoning_alias(body: &mut Value) {
    let Some(Value::Array(messages)) = body.get_mut("messages") else {
        return;
    };
    for message in messages {
        let Some(fields) = message.as_object_mut() else {
            continue;
        };
        let assistant = fields.get("role").is_some_and(|role| {
            role.as_str()
                .is_some_and(|role| role.eq_ignore_ascii_case("assistant"))
        });
        if !assistant
            || !fields.contains_key("reasoning")
            || !fields.contains_key("reasoning_content")
        {
            continue;
        }
        let canonical_is_null = fields
            .get("reasoning_content")
            .is_some_and(|value| value.is_null());
        let alias_is_string = fields.get("reasoning").is_some_and(Value::is_string);
        if canonical_is_null && alias_is_string {
            fields.remove("reasoning_content");
        } else {
            fields.remove("reasoning");
        }
    }
}

/// The Anthropic-style `reasoning` dict handling from
/// `protocol.normalize_reasoning_inputs`, applied to the raw body before the
/// typed parse (the Dynamo request type has no `reasoning` field and would
/// drop it): `effort` (or its `reasoning_effort` alias) OVERRIDES the
/// top-level `reasoning_effort` — a nested `"none"` beats a sibling
/// `"xhigh"` — accepting the wire tiers or numeric strings/numbers (numbers
/// then hit the typed field's documented tier-only limit, like a top-level
/// float does); anything else is the Python `invalid reasoning effort`
/// 400. A truthy `enabled`/`enable` (strings `1/true/yes/y/on`, case-
/// insensitive, as Python coerces) arms thinking only when no effort is in
/// play — Python recomputes `thinking = effort != "none"` last, and an
/// effort always wins over `enabled`. The toggles are setdefault into the
/// request's template kwargs (a request-supplied toggle keeps precedence),
/// matching the `ctk.setdefault` step running before the defaults merge.
fn apply_reasoning_overrides(
    body: &mut Map<String, Value>,
    template_kwargs: &mut Option<Map<String, Value>>,
) -> Result<(), String> {
    // Python only reads the dict form; a scalar `reasoning` is ignored.
    if let Some(Value::Object(reasoning)) = body.get("reasoning").cloned() {
        let nested_effort = reasoning
            .get("effort")
            .filter(|value| !value.is_null())
            .or_else(|| reasoning.get("reasoning_effort"))
            .filter(|value| !value.is_null());
        if let Some(effort) = nested_effort {
            let replacement = match effort {
                Value::String(text) => {
                    match serde_json::from_value::<ReasoningEffort>(Value::String(text.clone())) {
                        Ok(tier) => serde_json::to_value(tier)
                            .expect("reasoning effort re-serializes to its wire tier"),
                        Err(_) => {
                            Value::from(validated_numeric_effort(text.trim().parse::<f64>().ok())?)
                        }
                    }
                }
                Value::Number(number) => Value::from(validated_numeric_effort(number.as_f64())?),
                other => return Err(format!("invalid reasoning effort: {other}")),
            };
            body.insert("reasoning_effort".to_string(), replacement);
        }
        let enabled = match reasoning
            .get("enabled")
            .filter(|value| !value.is_null())
            .or_else(|| reasoning.get("enable"))
        {
            Some(Value::String(text)) => {
                ["1", "true", "yes", "y", "on"].contains(&text.trim().to_ascii_lowercase().as_str())
            }
            Some(value) => value.is_boolean() && value.as_bool().unwrap_or(false),
            None => false,
        };
        // Effort (raw wire value — strings outside the tiers count as thinking,
        // as `!= "none"` in Python) decides; `enabled` only lights thinking when
        // no effort is in play.
        let thinking = match body
            .get("reasoning_effort")
            .filter(|value| !value.is_null())
        {
            Some(effort) => Some(effort != &Value::String("none".to_string())),
            None if enabled => Some(true),
            None => None,
        };
        if let Some(thinking) = thinking {
            let kwargs = template_kwargs.get_or_insert_with(Map::new);
            let thinking = Value::Bool(thinking);
            kwargs
                .entry("thinking".to_string())
                .or_insert_with(|| thinking.clone());
            kwargs
                .entry("enable_thinking".to_string())
                .or_insert(thinking);
        }
    }

    // Fine-grained numeric effort (`protocol.ReasoningEffortType`'s float arm:
    // `[0.0, 0.99]`, `allow_inf_nan=False`, lax numeric-string coercion) is
    // outside the Dynamo enum's reach — lift it out of the body BEFORE the
    // typed parse and carry it verbatim through the template kwargs, which
    // reach the Jinja context as `reasoning_effort` (Python renders
    // `extra_template_kwargs["reasoning_effort"] = <float>`). A
    // `chat_template_kwargs.reasoning_effort` still wins — Python pops the
    // kwargs effort over the field — hence `entry`. A numeric effort is never
    // `"none"`, so the thinking toggles default true here (the typed-field
    // path of `resolve_chat_template_kwargs` cannot see it once lifted). A
    // boolean stays in the body and fails the typed parse, as Python's
    // before-validator rejects it.
    let coerced = match body.get("reasoning_effort") {
        Some(Value::Number(number)) => Some(validated_numeric_effort(number.as_f64())?),
        Some(Value::String(text)) => text
            .trim()
            .parse::<f64>()
            .ok()
            .map(|parsed| validated_numeric_effort(Some(parsed)))
            .transpose()?,
        _ => None,
    };
    if let Some(effort) = coerced {
        body.remove("reasoning_effort");
        let kwargs = template_kwargs.get_or_insert_with(Map::new);
        // A kwargs `reasoning_effort` wins only when actually set: Python
        // pops it and assigns the field only past a `is not None` guard, so
        // an explicit JSON null counts as absent and the numeric field
        // survives (over a pinned default too).
        if !kwargs
            .get("reasoning_effort")
            .is_some_and(|value| !value.is_null())
        {
            kwargs.insert("reasoning_effort".to_string(), Value::from(effort));
        }
        kwargs
            .entry("thinking".to_string())
            .or_insert(Value::Bool(true));
        kwargs
            .entry("enable_thinking".to_string())
            .or_insert(Value::Bool(true));
    }
    Ok(())
}

/// Python's `Annotated[float, Field(ge=0.0, le=0.99, allow_inf_nan=False)]`
/// for numeric reasoning effort: a missing, non-finite, or out-of-range value
/// is the pydantic 400, with the nested-dict path raising Python's
/// `invalid reasoning effort` wording.
fn validated_numeric_effort(value: Option<f64>) -> Result<f64, String> {
    match value {
        Some(effort) if effort.is_finite() && (0.0..=0.99).contains(&effort) => Ok(effort),
        Some(effort) => Err(format!(
            "reasoning_effort {effort} must be a float in [0.0, 0.99]"
        )),
        None => Err("invalid reasoning effort".to_string()),
    }
}

/// Merge the request's `chat_template_kwargs` with the server's
/// `--default-chat-template-kwargs`, mirroring the Python chat flow's
/// precedence (`serving_chat.py` / `protocol.py`):
///
/// 1. `normalize_reasoning_inputs`: an explicit `reasoning_effort` defaults
///    the `thinking`/`enable_thinking` template toggles (false only for
///    `"none"`), and a lone bool toggle mirrors to its sibling key.
/// 2. `_convert_to_internal_request`: `reasoning_effort` inside the request's
///    kwargs overrides the top-level field.
/// 3. `_process_messages(…, request_first_reasoning_effort=True)`: the
///    defaults only fill keys the request left unset, and never overwrite a
///    `reasoning_effort` the caller already chose (explicit field or kwargs).
/// 4. The winning effort reaches the template verbatim — incl. `xhigh`/`max`,
///    which the locked `dynamo-protocols` round-trips lowercased (they are
///    neither dropped nor flattened to `medium`).
///
/// Unlike Python, the typed `reasoning_effort` field rejects values outside
/// the wire tiers (e.g. the Python-only float levels) before this point —
/// pre-existing behavior of the Dynamo request type. Float/string efforts
/// sent *inside* `chat_template_kwargs` are untyped and pass through, as in
/// Python. The returned map is the renderer context: Dynamo merges
/// `chat_template_args` last, matching Python's
/// `apply_chat_template(**extra_template_kwargs)` (explicit field first,
/// kwargs updating over it — the same resolved values).
///
/// (5) A key the renderer owns (see [`RESERVED_TEMPLATE_KWARGS`]) in either
/// side is an error — surfaced as a 400 by the caller, including one a
/// pinned server default smuggles in.
fn resolve_chat_template_kwargs(
    request: &CreateChatCompletionRequest,
    request_kwargs: Option<Map<String, Value>>,
    defaults: Option<&Map<String, Value>>,
) -> Result<Map<String, Value>, String> {
    let mut merged = request_kwargs.unwrap_or_default();

    // (1) An explicit effort sets the thinking toggles unless the request
    // already picked them (`effort != "none"` → thinking).
    if let Some(effort) = &request.reasoning_effort {
        let thinking = Value::Bool(!matches!(effort, ReasoningEffort::None));
        merged
            .entry("thinking".to_string())
            .or_insert_with(|| thinking.clone());
        merged
            .entry("enable_thinking".to_string())
            .or_insert(thinking);
    }
    // A single bool toggle mirrors to the sibling key (other templates read
    // the other name).
    let mirrored = match (merged.get("thinking"), merged.get("enable_thinking")) {
        (Some(value @ Value::Bool(_)), None) => Some(("enable_thinking", value.clone())),
        (None, Some(value @ Value::Bool(_))) => Some(("thinking", value.clone())),
        _ => None,
    };
    if let Some((key, value)) = mirrored {
        merged.insert(key.to_string(), value);
    }

    // (2) The kwargs effort supersedes the explicit field; a JSON null is
    // "not set" (Python pops and only assigns non-None).
    let effort = merged
        .remove("reasoning_effort")
        .filter(|value| !value.is_null());
    let effort = effort.or_else(|| {
        request
            .reasoning_effort
            .as_ref()
            .and_then(|effort| serde_json::to_value(effort).ok())
    });

    // (3) Defaults fill the gaps only.
    if let Some(defaults) = defaults {
        for (key, value) in defaults {
            if key == "reasoning_effort" && effort.is_some() {
                continue;
            }
            merged.entry(key.clone()).or_insert_with(|| value.clone());
        }
    }

    // (4) The chosen effort — kwargs > explicit field; when neither is set,
    // (3) already left the default in place, and with no default at all the
    // key stays absent and the template picks its own default.
    if let Some(effort) = effort {
        merged.insert("reasoning_effort".to_string(), effort);
    }

    // (5) Renderer-owned keys are rejected, never merged.
    for key in merged.keys() {
        if RESERVED_TEMPLATE_KWARGS.contains(&key.as_str()) {
            return Err(format!(
                "chat_template_kwargs key `{key}` is reserved by the chat renderer"
            ));
        }
    }
    Ok(merged)
}

/// The request as the renderer sees it: Dynamo's bare chat request plus the
/// resolved chat-template kwargs and the normalized message history. Every
/// other field delegates to the bare request's own [`OAIChatLikeRequest`]
/// impl (`dynamo_renderer::template::oai`); the overrides are
/// `chat_template_args`, the renderer's hook for extra Jinja context (merged
/// last, over the standard keys), and `messages` — the renderer reads the
/// Jinja history through that method (`oai.rs`), so it carries the parsed
/// assistant tool-call arguments while `typed_messages` stays the raw typed
/// view for the legacy formatter.
struct TemplatedChatRequest<'a> {
    request: &'a CreateChatCompletionRequest,
    template_kwargs: std::collections::HashMap<String, Value>,
    /// Output of [`normalized_chat_messages`] for `request`.
    messages: Value,
    /// Output of [`chat_template_tool_declarations`]; `None` renders without
    /// a tools section.
    tool_declarations: Option<Value>,
}

impl OAIChatLikeRequest for TemplatedChatRequest<'_> {
    fn model(&self) -> String {
        <CreateChatCompletionRequest as OAIChatLikeRequest>::model(self.request)
    }

    fn messages(&self) -> JinjaValue {
        // Same conversion shape as the bare impl (serde_json view ->
        // minijinja value), just the normalized copy.
        JinjaValue::from_serialize(&self.messages)
    }

    fn typed_messages(&self) -> Option<&[ChatCompletionRequestMessage]> {
        <CreateChatCompletionRequest as OAIChatLikeRequest>::typed_messages(self.request)
    }

    fn tools(&self) -> Option<JinjaValue> {
        // Python-shaped declarations, not the renderer's repaired typed view
        // (see [`chat_template_tool_declarations`]).
        self.tool_declarations
            .as_ref()
            .map(JinjaValue::from_serialize)
    }

    fn tool_choice(&self) -> Option<JinjaValue> {
        <CreateChatCompletionRequest as OAIChatLikeRequest>::tool_choice(self.request)
    }

    fn response_format(&self) -> Option<JinjaValue> {
        <CreateChatCompletionRequest as OAIChatLikeRequest>::response_format(self.request)
    }

    fn reasoning_effort(&self) -> Option<JinjaValue> {
        <CreateChatCompletionRequest as OAIChatLikeRequest>::reasoning_effort(self.request)
    }

    fn should_add_generation_prompt(&self) -> bool {
        <CreateChatCompletionRequest as OAIChatLikeRequest>::should_add_generation_prompt(
            self.request,
        )
    }

    fn prompt_input_type(&self) -> PromptInput {
        <CreateChatCompletionRequest as OAIChatLikeRequest>::prompt_input_type(self.request)
    }

    fn extract_text(&self) -> Option<TextInput> {
        <CreateChatCompletionRequest as OAIChatLikeRequest>::extract_text(self.request)
    }

    fn mm_processor_kwargs(&self) -> Option<&Value> {
        <CreateChatCompletionRequest as OAIChatLikeRequest>::mm_processor_kwargs(self.request)
    }

    fn chat_template_args(&self) -> Option<&std::collections::HashMap<String, Value>> {
        Some(&self.template_kwargs)
    }
}

/// Full sampling resolution for an OpenAI request, mirroring the Python
/// handler: endpoint defaults → tool-choice validation + constraint → clamp.
/// The tool-choice checks run regardless of whether a parser is configured
/// (see `apply_tool_constraint`).
pub(in crate::api_server) fn chat_sampling(
    request: &CreateChatCompletionRequest,
    defaults: SamplingDefaults,
    parser: Option<&str>,
    tool_choice: &DynamoToolChoice,
    tools: &[ToolDefinition],
    parallel_tool_calls: Option<bool>,
    request_top_k: Option<i64>,
    request_min_p: Option<f64>,
    server_args: &ServerArgs,
) -> Result<SamplingParams, String> {
    let model_defaults = &server_args.model_config.default_sampling_params;
    let defaults = defaults.with_model_defaults(model_defaults);
    let defaults = SamplingDefaults {
        min_p: request_min_p
            .or(model_defaults.min_p)
            .unwrap_or(defaults.min_p),
        ..defaults
    };
    let sampling = chat_sampling_params(request, &defaults, request_top_k)?;
    finish_chat_sampling(
        sampling,
        parser,
        tool_choice,
        tools,
        parallel_tool_calls,
        server_args,
    )
}

fn finish_chat_sampling(
    mut sampling: SamplingParams,
    parser: Option<&str>,
    tool_choice: &DynamoToolChoice,
    tools: &[ToolDefinition],
    parallel_tool_calls: Option<bool>,
    server_args: &ServerArgs,
) -> Result<SamplingParams, String> {
    // Resolve a tool constraint separately when the client supplied a regex.
    // This also preserves any client JSON schema for normal mutual-exclusion validation.
    let mut tool_sampling = (sampling.regex.is_some()
        && parser != Some(super::tools::MISTRAL5_PARSER))
    .then(SamplingParams::default);
    apply_tool_constraint(
        tool_sampling.as_mut().unwrap_or(&mut sampling),
        parser,
        tool_choice,
        tools,
        parallel_tool_calls,
    )?;
    if tool_sampling.is_some_and(|tool| tool.structural_tag.is_some() || tool.json_schema.is_some())
    {
        if matches!(
            tool_choice,
            DynamoToolChoice::Required | DynamoToolChoice::Named(_)
        ) {
            return Err(
                "tool_choice 'required' or a named tool cannot be combined with \
                response_format, regex, or ebnf: the tool-call constraint and the output \
                constraint cannot both be honored."
                    .into(),
            );
        }
        tracing::warn!("Constrained decoding is not compatible with tool calls.");
    }
    sampling
        .normalize(
            server_args.skip_tokenizer_init,
            server_args.model_config.vocab_size,
        )
        .map_err(|error| error.to_string())?;
    Ok(sampling)
}

/// Merge the formatter's template stops into the request's `stop`.
///
/// Python `_apply_conversation_template`: `stop = copy.copy(conv.stop_str or [])
/// + request.stop` (a string request stop appends as one entry). Without this,
/// generation with a legacy/builtin template would run past the template's own
/// delimiters (e.g. chatml's `<|im_end|>`) whenever they are not model EOS ids.
fn merge_template_stops(request: &mut CreateChatCompletionRequest, formatter: &ChatFormatter) {
    let Some(template_stops) = formatter.stop_strs() else {
        return;
    };
    let mut stops = match template_stops {
        OneOrMany::One(one) => vec![one],
        OneOrMany::Many(many) => many,
    };
    if let Some(request_stop) = &request.stop {
        let Some(request_stops) = request_stop.strings() else {
            return;
        };
        stops.extend(request_stops);
    }
    request.stop = Some(Stop::StringArray(stops));
}

/// Where an omitted `temperature` / `top_p` / `top_k` gets its value. Mirrors
/// Python's `to_sampling_params` priority (`get_param`): user value > model
/// generation_config (when `--sampling-defaults model`) > OpenAI terminal
/// default (`_DEFAULT_SAMPLING_PARAMS`: chat uses 1.0/1.0, and `top_k` -1,
/// which `SamplingParams::post_init` maps to the whole vocabulary).
pub(in crate::api_server) struct SamplingDefaults {
    /// Model defaults; `None` when the model config doesn't set them or when
    /// `--sampling-defaults openai` (the Python dump is then empty).
    temperature: Option<f64>,
    top_p: Option<f64>,
    /// e.g. a generation config's `top_k: 20` — carried and now consumed, so
    /// a Chat request that omits `top_k` inherits it instead of sampling the
    /// full vocabulary.
    top_k: Option<i64>,
    /// The `min_p` terminal. `chat_sampling` replaces it with the request >
    /// generation config > terminal chain; Chat's direct intake does the same.
    min_p: f64,
    /// Chat-only extension, resolved at Chat intake. Translated routes retain
    /// the terminal, and `with_model_defaults` deliberately leaves it alone.
    repetition_penalty: f64,
    /// OpenAI terminal defaults for chat completions.
    fallback_temperature: f64,
    fallback_top_p: f64,
}

impl SamplingDefaults {
    /// `protocol.py` chat `_DEFAULT_SAMPLING_PARAMS`: temperature 1.0, top_p 1.0,
    /// `top_k` -1 (handled by `SamplingParams::post_init`), min_p 0.0,
    /// repetition_penalty 1.0.
    pub(in crate::api_server) const CHAT: SamplingDefaults = SamplingDefaults {
        temperature: None,
        top_p: None,
        top_k: None,
        min_p: 0.0,
        repetition_penalty: 1.0,
        fallback_temperature: 1.0,
        fallback_top_p: 1.0,
    };
    /// `protocol.py` responses `_DEFAULT_SAMPLING_PARAMS`: temperature 0.7,
    /// top_p 1.0 — the terminal defaults `/v1/responses` falls back to (its
    /// min_p / repetition_penalty terminals match chat's, and like
    /// `SamplingParams::default()` they never moved).
    pub(super) const RESPONSES: SamplingDefaults = SamplingDefaults {
        temperature: None,
        top_p: None,
        top_k: None,
        min_p: 0.0,
        repetition_penalty: 1.0,
        fallback_temperature: 0.7,
        fallback_top_p: 1.0,
    };
    /// Model defaults for temperature, top_p and top_k (empty in
    /// `--sampling-defaults openai` mode), between the user values and terminals.
    pub(super) fn with_model_defaults(mut self, model: &DefaultSamplingParams) -> SamplingDefaults {
        self.temperature = model.temperature;
        self.top_p = model.top_p;
        self.top_k = model.top_k;
        self
    }
}

#[allow(deprecated)]
pub(super) fn chat_sampling_params(
    request: &CreateChatCompletionRequest,
    defaults: &SamplingDefaults,
    request_top_k: Option<i64>,
) -> Result<SamplingParams, String> {
    let mut stop = None;
    let mut stop_token_ids = None;
    match request.stop.as_ref() {
        Some(Stop::String(value)) => stop = Some(OneOrMany::One(value.clone())),
        Some(Stop::StringArray(values)) => stop = Some(OneOrMany::Many(values.clone())),
        Some(Stop::TokenIdArray(values)) => {
            stop_token_ids = Some(values.iter().map(|&id| id as i64).collect())
        }
        None => {}
    }
    let mut logit_bias = BTreeMap::new();
    if let Some(values) = request.logit_bias.as_ref() {
        for (token, bias) in values {
            let bias = bias
                .as_f64()
                .ok_or_else(|| format!("logit_bias[{token:?}] must be a number"))?;
            logit_bias.insert(token.clone(), bias);
        }
    }
    let json_schema = match request.response_format.as_ref() {
        Some(ResponseFormat::JsonSchema { json_schema }) => Some(json_schema.schema.to_string()),
        Some(ResponseFormat::JsonObject) => Some(r#"{"type":"object"}"#.into()),
        _ => None,
    };

    Ok(SamplingParams {
        max_new_tokens: request
            .max_completion_tokens
            .or(request.max_tokens)
            .map(i64::from),
        stop,
        stop_token_ids,
        temperature: request
            .temperature
            .map(f64::from)
            .or(defaults.temperature)
            .unwrap_or(defaults.fallback_temperature),
        top_p: request
            .top_p
            .map(f64::from)
            .or(defaults.top_p)
            .unwrap_or(defaults.fallback_top_p),
        // The Dynamo request type has no `top_k`; the caller lifts it from the
        // raw body (`get_param("top_k")` priority: request > generation config
        // > -1, which `post_init` turns into "whole vocabulary"; greedy keeps
        // its existing override to 1).
        top_k: request_top_k
            .or(defaults.top_k)
            .unwrap_or(crate::message::sampling::TOP_K_DISABLED),
        // The caller resolves min_p through request > generation config >
        // terminal. repetition_penalty remains Chat-only; translated routes
        // retain its terminal.
        min_p: defaults.min_p,
        repetition_penalty: defaults.repetition_penalty,
        frequency_penalty: request.frequency_penalty.unwrap_or(0.0) as f64,
        presence_penalty: request.presence_penalty.unwrap_or(0.0) as f64,
        n: 1,
        logit_bias: (!logit_bias.is_empty()).then_some(logit_bias),
        sampling_seed: request.seed,
        json_schema,
        ..Default::default()
    })
}

#[allow(clippy::too_many_arguments)]
pub(in crate::api_server) async fn unary_chat(
    submitted: Vec<(usize, Rid, mpsc::Receiver<ResponseItem>)>,
    mut guard: AbortGuard,
    response_id: String,
    model: String,
    created: u32,
    want_logprobs: bool,
    parser: Option<String>,
    reasoning_parser: impl Into<ReasoningMode>,
    tools: Option<Vec<ToolDefinition>>,
    parallel_tool_calls: bool,
    service_tier: Option<ChatServiceTier>,
    // Whether `usage` may expose the prompt-cache hit: chat asks the operator
    // (`--enable-cache-report`), `/v1/responses` always reports it (see the call
    // site in `responses.rs` and `enable_prompt_tokens_details` in `http_server.py`).
    report_prompt_cache: bool,
    // Python's non-streaming token-id echo. `return_token_ids` additionally asks
    // for the choice's own output ids; the prompt ids ride in the cells handed to
    // the intake stage, one per choice, in `submitted` order (the flags are
    // request-level, so a request either fills every slot or none does). A caller
    // that asks for no echo (the Anthropic adapter) passes `false` and no cells,
    // and pays nothing for the feature: `wants_echo` gates every step below.
    return_token_ids: bool,
    prompt_token_ids: Vec<Arc<OnceLock<Vec<i32>>>>,
) -> Response {
    let reasoning_parser = reasoning_parser.into();
    let mut choices = Vec::with_capacity(submitted.len());
    // `ChatChoice` (Dynamo) has no token-id fields, so the requested arrays ride
    // on the serialized choices — see the merge after `to_value`.
    let mut choice_token_ids = Vec::new();
    let mut native_finish = None;
    let wants_echo = return_token_ids || !prompt_token_ids.is_empty();
    let mut completion_tokens = 0u64;
    // A prompt's cache hit is reported once, for the lowest-numbered choice of that
    // prompt — Python folds every `n_choices`-th per-index snapshot. The reasoning
    // split belongs to each choice, so it sums over all of them.
    let mut canonical = (usize::MAX, 0u32, 0u32); // (choice, prompt_tokens, cached_tokens)
    let mut reasoning_tokens = 0u32;

    for (slot, (index, rid, rx)) in submitted.into_iter().enumerate() {
        let output = match collect_output(rx, &mut guard, &rid).await {
            Ok(output) => output,
            Err((status, message)) => {
                return openai_error(status, message, false);
            }
        };

        if index < canonical.0 {
            canonical = (index, output.prompt_tokens, output.cached_tokens);
        }
        completion_tokens = completion_tokens.saturating_add(output.completion_tokens);
        reasoning_tokens = reasoning_tokens.saturating_add(output.reasoning_tokens);
        let logprobs = want_logprobs.then(|| chat_logprobs(output.extras.as_deref()));
        // Messages needs the native length limit or matched stop string even
        // when the chat tool parser later changes the public finish reason.
        if index == 0
            && let Some(reason) = output.finish_reason.as_ref()
            && (reason.kind_name() == Some("length")
                || matches!(reason.matched(), Some(Matched::Str(_))))
        {
            native_finish = Some(reason.clone());
        }
        let finish_reason = chat_finish_reason(&output);
        // Split reasoning markers out of the content first (Python splits
        // before tool-call parsing too), then parse tool calls on the clean
        // normal text.
        let (mut reasoning_text, text) =
            reasoning_parser.split_unary(&output.text, &output.token_ids);
        let (mut content, tool_calls) = parse_chat_tool_calls(
            text,
            parser.as_deref(),
            tools.as_deref(),
            parallel_tool_calls,
        )
        .await;
        if reasoning_parser.deliver_as_content() {
            content = if parser.as_deref() == Some(super::tools::MISTRAL5_PARSER) {
                // v15: the split + jail chain re-literalizes the think block and
                // unfolds the control encoding exactly once; the raw-text
                // override below would leak the internal U+E000 markers to the
                // client (review #2). Non-splitting clients get the model's own
                // `[THINK]…[/THINK]` spelling, as on the stream path.
                content
            } else if tool_calls.is_some() {
                std::mem::take(&mut reasoning_text) + &content
            } else {
                reasoning_text.clear();
                output.text
            };
        }
        // The public `stop` also covers scheduler fallbacks. Promote only native stops.
        let finish_reason = if tool_calls.is_some()
            && output
                .finish_reason
                .as_ref()
                .and_then(FinishReason::kind_name)
                == Some("stop")
        {
            Some(OpenAIFinishReason::ToolCalls)
        } else {
            finish_reason
        };
        #[allow(deprecated)]
        let message = ChatCompletionResponseMessage {
            content: (!content.is_empty()).then_some(ChatCompletionMessageContent::Text(content)),
            refusal: None,
            tool_calls,
            role: Role::Assistant,
            function_call: None,
            audio: None,
            // Python: `reasoning_text if reasoning_text else None`.
            reasoning_content: (!reasoning_text.is_empty()).then_some(reasoning_text),
        };
        if wants_echo {
            // Nothing here re-tokenizes: the prompt ids were reported by the intake
            // stage, the output ids are the detok frame already in hand.
            let mut token_ids = Map::new();
            if let Some(prompt_ids) = prompt_token_ids.get(slot).and_then(|cell| cell.get()) {
                token_ids.insert(
                    "prompt_token_ids".into(),
                    serde_json::to_value(prompt_ids).expect("OpenAI response must serialize"),
                );
            }
            if return_token_ids {
                // Python's echo is the scheduler's `output_ids_through_stop`, which
                // INCLUDES the terminal stop token, while this build's detok drops
                // that token from `token_ids` yet still counts it in
                // `completion_tokens`. Restore exactly that one id — into this array
                // only: not the text, not the reasoning split.
                let mut ids = output.token_ids.clone();
                let matched = output
                    .finish_reason
                    .as_ref()
                    .and_then(|reason| reason.matched());
                // The one-off count is the proof the stop was trimmed: no last-id
                // equality check (an id can repeat), and no extra for a string stop, a
                // length finish, a metadata-only terminal or ids never trimmed at all.
                if ids.len() as u64 + 1 == output.completion_tokens
                    && let Some(&crate::message::finish_reason::Matched::Token(id)) = matched
                    && id > 0
                {
                    ids.push(id as i32);
                }
                token_ids.insert(
                    "response_token_ids".into(),
                    serde_json::to_value(ids).expect("OpenAI response must serialize"),
                );
            }
            choice_token_ids.push(token_ids);
        }
        choices.push(ChatChoice {
            index: u32::try_from(index).unwrap_or(u32::MAX),
            message,
            finish_reason,
            logprobs,
        });
    }

    let (_, prompt_tokens, cached_tokens) = canonical;
    let mut response = serde_json::to_value(CreateChatCompletionResponse {
        id: response_id,
        choices,
        created,
        model,
        service_tier,
        system_fingerprint: None,
        object: "chat.completion".into(),
        usage: Some(completion_usage(
            prompt_tokens,
            u32::try_from(completion_tokens).unwrap_or(u32::MAX),
            cached_tokens,
            reasoning_tokens,
            report_prompt_cache,
        )),
    })
    .expect("OpenAI response must serialize");
    // The echo is not part of `ChatChoice`, so it is merged in here — position by
    // position with the choices as they were pushed (i.e. `submitted` order). The
    // ordinary request never gets this far.
    if wants_echo
        && let Some(serialized) = response.get_mut("choices").and_then(Value::as_array_mut)
    {
        for (choice, token_ids) in serialized.iter_mut().zip(choice_token_ids) {
            if let Some(choice) = choice.as_object_mut() {
                choice.extend(token_ids);
            }
        }
    }
    add_sglang_usage_reasoning(&mut response);
    let mut wire = Json(response).into_response();
    if let Some(reason) = native_finish {
        wire.extensions_mut().insert(reason);
    }
    wire
}

/// The public Chat stream loses the distinction between a matched string
/// and EOS. Deliver the original termination to the single-choice adapters.
pub(in crate::api_server) enum Termination {
    Responses(oneshot::Sender<String>),
    Messages(oneshot::Sender<FinishReason>),
}

impl From<oneshot::Sender<String>> for Termination {
    fn from(tx: oneshot::Sender<String>) -> Self {
        Self::Responses(tx)
    }
}

impl From<oneshot::Sender<FinishReason>> for Termination {
    fn from(tx: oneshot::Sender<FinishReason>) -> Self {
        Self::Messages(tx)
    }
}

impl Termination {
    fn send(self, reason: Option<&FinishReason>) {
        match self {
            Self::Responses(tx) => {
                let _ = tx.send(
                    reason
                        .and_then(FinishReason::kind_name)
                        .unwrap_or("stop")
                        .to_owned(),
                );
            }
            Self::Messages(tx) => {
                if let Some(reason) = reason {
                    let _ = tx.send(reason.clone());
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::api_server) fn chat_event_stream(
    submitted: Vec<(usize, Rid, mpsc::Receiver<ResponseItem>)>,
    mut guard: AbortGuard,
    response_id: String,
    model: String,
    created: u32,
    want_logprobs: bool,
    include_usage: bool,
    // `stream_options.continuous_usage_stats`: a cumulative snapshot on every
    // content frame, which Python sends whether or not the terminal usage frame was
    // asked for (`_generate_stream_content`).
    continuous_usage: bool,
    parser: Option<String>,
    reasoning_parser: impl Into<ReasoningMode>,
    tools: Option<Vec<ToolDefinition>>,
    tool_choice: Option<ChatCompletionToolChoiceOption>,
    uses_tool_call_structural_tag: bool,
    parallel_tool_calls: bool,
    service_tier: Option<ChatServiceTier>,
    // Where to report the scheduler's own termination kind (`length`, `abort`,
    // …) before it is mapped onto the OpenAI wire value, for a protocol with a
    // status vocabulary of its own (`/v1/responses`). Chat passes `None` and its
    // output is unchanged.
    mut termination: Option<Termination>,
    // Whether `usage` may expose the prompt-cache hit; see `unary_chat`.
    report_prompt_cache: bool,
) -> impl futures::Stream<Item = String> {
    let count = submitted.len();
    let reasoning_parser = reasoning_parser.into();
    let deliver_reasoning_as_content = reasoning_parser.deliver_as_content();
    let suppress_empty_deltas = reasoning_parser.suppress_empty_deltas();
    // v15 only: the tool-call finish promotion must see the scheduler's NATIVE
    // kind (the mapped wire reason collapses bare abort and the unknown
    // fallback onto `stop`), so the raw loop tags the terminal frame's
    // annotation and the wire loop promotes on `"stop"` — matching the unary
    // check (`chat.rs` native-kind == "stop") exactly.
    let v15_promotion = parser.as_deref() == Some(super::tools::MISTRAL5_PARSER);
    let raw = async_stream::stream! {
        let count = submitted.len();
        let mut rids = Vec::with_capacity(count);
        let mut streams = Vec::with_capacity(count);
        let mut completion_tokens = 0u64;
        // One LATEST snapshot per choice, exactly as Python's per-index usage dicts
        // (`prompt_tokens[index]`, `cached_tokens[index]`, …) are folded when the
        // stream ends: the last frame of a choice wins however the choices
        // interleaved, and a count a request repeats across frames is never summed.
        // `completion_*` is the exception — those really are per-step deltas.
        let mut latest_by_choice = vec![(0u32, 0u32); count]; // (prompt, cached)
        let mut completion_by_choice = vec![0u64; count];
        let mut reasoning_by_choice = vec![0u32; count];
        // Whether the producer ever received an OUTPUT (a Frame or a Done) — one that
        // carries counters, whatever their values. A stream ended by a transport error
        // or a closed channel before any output has no measurement at all, and an
        // all-zero aggregate invented from initialized state would read as a bill of
        // zero rather than as nothing said.
        let mut observed_output = false;
        // The choice that speaks for the prompt in the final usage: the lowest index
        // submitted, i.e. choice 0 of this turn's single prompt (Python sums every
        // `n_choices`-th choice). Decided up front, so a choice that merely streamed
        // first cannot set the prompt's numbers.
        let canonical = submitted.iter().map(|(index, ..)| *index).min().unwrap_or(0);
        // One stateful reasoning splitter per choice (Python keeps a
        // `reasoning_parser_dict` per index).
        let mut reasoning_splitters: Vec<_> =
            if reasoning_parser.enabled() {
                (0..count)
                    .map(|_| reasoning_parser.splitter())
                    .collect()
            } else {
                vec![]
            };
        let reasoning_enabled = !reasoning_splitters.is_empty();
        let mut deferred_logprobs = if reasoning_parser.buffers_reasoning() && want_logprobs {
            vec![Vec::new(); count]
        } else {
            Vec::new()
        };

        for (index, rid, rx) in submitted {
            rids.push(rid);
            streams.push(indexed_decode_stream(index, rx));
            yield Annotated {
                data: Some(CreateChatCompletionStreamResponse {
                    id: response_id.clone(),
                    choices: vec![ChatChoiceStream {
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(None, Some(Role::Assistant), None, None),
                        finish_reason: None,
                        logprobs: None,
                    }],
                    created,
                    model: model.clone(),
                    service_tier: service_tier.clone(),
                    system_fingerprint: None,
                    object: "chat.completion.chunk".into(),
                    usage: None,
                }),
                id: None,
                event: None,
                comment: None,
                error: None,
            };
        }

        let mut events = futures::stream::select_all(streams);
        while let Some((index, item)) = events.next().await {
            let Some(item) = item else {
                // A channel that closed without a terminal output is terminal for the
                // whole turn, like the status abort below: the error stands, nothing
                // later is billed or emitted, and a sibling that has yet to speak is
                // left to the guard rather than waited on.
                yield Annotated {
                    data: None,
                    id: None,
                    event: None,
                    comment: None,
                    error: Some(error_payload(StatusCode::INTERNAL_SERVER_ERROR, "response truncated before completion").to_string()),
                };
                break;
            };
            let output = match item {
                ResponseItem::Frame(output) => output,
                ResponseItem::Done(output) => {
                    guard.disarm(&rids[index]);
                    if let Some(termination) = termination.take() {
                        termination.send(output.finish_reason.as_ref());
                    }
                    output
                }
                ResponseItem::Error(error) => {
                    // Terminal for the turn, not for this choice alone: the first error
                    // is unchanged and no sibling output follows it, whether the sibling
                    // already queued one or is still generating (the guard aborts it).
                    guard.disarm(&rids[index]);
                    yield Annotated {
                        data: None,
                        id: None,
                        event: None,
                        comment: None,
                        error: Some(error_payload(StatusCode::from_u16(error.http_status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), error.to_string()).to_string()),
                    };
                    break;
                }
                ResponseItem::Control(_) | ResponseItem::Data(_) => continue,
            };
            // The counters fold BEFORE the abort is examined: an aborted step still
            // billed what it produced, and Python updates its per-index usage dicts at
            // the head of the loop, before the abort branch (`serving_chat.py`
            // `_handle_streaming_response`, `serving_completions.py` likewise). The
            // error frame below is unchanged — only the usage numbers see this chunk.
            observed_output = true;
            latest_by_choice[index] = (output.prompt_tokens, output.cached_tokens);
            reasoning_by_choice[index] = output.reasoning_tokens;
            completion_by_choice[index] = completion_by_choice[index]
                .saturating_add(output.completion_tokens);
            completion_tokens = completion_tokens.saturating_add(output.completion_tokens);
            // A scheduler abort that carries a status code is a system error, and it
            // ENDS the turn: Python yields the error and breaks out of its loop
            // (`serving_chat.py`), so no sibling output and no sibling billing follows
            // and a sibling that never finishes is not waited on. Disarm this rid (it
            // is terminal) and let the guard drop abort whatever is still generating.
            // The requested terminal usage frame and `[DONE]` still follow below.
            // A graceful abort (no status) is a normal finish and falls through.
            if let Some((code, message)) = output
                .finish_reason
                .as_ref()
                .and_then(|reason| reason.abort_status())
            {
                guard.disarm(&rids[index]);
                yield Annotated {
                    data: None,
                    id: None,
                    event: None,
                    comment: None,
                    error: Some(error_payload(StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), message).to_string()),
                };
                break;
            }

            let finish_reason = chat_finish_reason(&output);
            let native_stop = output
                .finish_reason
                .as_ref()
                .and_then(|reason| reason.kind_name())
                == Some("stop");
            // Split the step's text into (reasoning, normal) deltas when
            // `--reasoning-parser` is set. Mirrors Python's per-step emission:
            // reasoning chunk first (logprobs ride it), then the content chunk.
            let mut emitted = Vec::with_capacity(2);
            if reasoning_enabled {
                let (reasoning_text, normal_text) =
                    reasoning_splitters[index].split(&output.text, &output.token_ids);
                let mut remaining_logprobs =
                    want_logprobs.then(|| chat_logprobs(output.extras.as_deref()));
                if let Some(deferred) = deferred_logprobs.get_mut(index)
                    && let Some(logprobs) = remaining_logprobs.take()
                {
                    deferred.extend(logprobs.content.unwrap_or_default());
                }
                if !reasoning_text.is_empty() {
                    emitted.push(ChatChoiceStream {
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(None, None, None, Some(reasoning_text)),
                        finish_reason: None,
                        logprobs: remaining_logprobs.clone(),
                    });
                    remaining_logprobs = None;
                }
                if !normal_text.is_empty() {
                    emitted.push(ChatChoiceStream {
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(Some(normal_text), None, None, None),
                        finish_reason: None,
                        logprobs: remaining_logprobs,
                    });
                } else {
                    // Nothing took the logprobs this step — the parser still holds the
                    // text (or the step had no text at all). The positions are real,
                    // so they ride their own frame rather than being dropped; a step
                    // with NO new positions keeps producing nothing at all, which is
                    // what Python's end-of-step flush amounts to (`serving_chat.py`).
                    let unattached = remaining_logprobs
                        .filter(|logprobs| {
                            logprobs
                                .content
                                .as_ref()
                                .is_some_and(|tokens| !tokens.is_empty())
                        })
                        .map(|logprobs| ChatChoiceStream {
                            index: u32::try_from(index).unwrap_or(u32::MAX),
                            delta: chat_delta(None, None, None, None),
                            finish_reason: None,
                            logprobs: Some(logprobs),
                        });
                    emitted.extend(unattached);
                }
            } else {
                let logprobs = want_logprobs.then(|| chat_logprobs(output.extras.as_deref()));
                let has_logprobs = logprobs.as_ref().is_some_and(|logprobs| {
                    logprobs.content.as_ref().is_some_and(|tokens| !tokens.is_empty())
                });
                if !suppress_empty_deltas || !output.text.is_empty() || has_logprobs {
                    emitted.push(ChatChoiceStream {
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(
                            (!output.text.is_empty()).then_some(output.text),
                            None,
                            None,
                            None,
                        ),
                        finish_reason: None,
                        logprobs,
                    });
                }
            };
            // Flush the choice's buffered reasoning tail before its terminal
            // frame (Python `parse_stream_end`, which skips aborts — abort
            // frames already became error chunks above). Both columns flush:
            // some parsers buffer the answer text until EOF.
            if reasoning_enabled && finish_reason.is_some() {
                let (reasoning_tail, normal_tail) = reasoning_splitters[index].finish();
                if !reasoning_tail.is_empty() {
                    emitted.push(ChatChoiceStream {
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(None, None, None, Some(reasoning_tail)),
                        finish_reason: None,
                        logprobs: None,
                    });
                }
                if !normal_tail.is_empty() {
                    emitted.push(ChatChoiceStream {
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(Some(normal_tail), None, None, None),
                        finish_reason: None,
                        logprobs: None,
                    });
                }
            }
            if let Some(deferred) = deferred_logprobs.get_mut(index)
                && !deferred.is_empty()
                && (!emitted.is_empty() || finish_reason.is_some())
            {
                let logprobs = Some(ChatChoiceLogprobs {
                    content: Some(std::mem::take(deferred)),
                    refusal: None,
                });
                if let Some(first) = emitted.first_mut() {
                    first.logprobs = logprobs;
                } else {
                    emitted.push(ChatChoiceStream {
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(None, None, None, None),
                        finish_reason: None,
                        logprobs,
                    });
                }
            }
            // The finish reason rides the last emitted chunk (the wire format
            // the equivalence tests pin); a step whose text was entirely
            // buffered inside the parser still gets a finish-only frame.
            match emitted.last_mut() {
                Some(last) => last.finish_reason = finish_reason,
                None if suppress_empty_deltas && finish_reason.is_none() => {},
                None => emitted.push(ChatChoiceStream {
                    index: u32::try_from(index).unwrap_or(u32::MAX),
                    delta: chat_delta(None, None, None, None),
                    finish_reason,
                    logprobs: None,
                }),
            }
            // A `continuous_usage_stats` snapshot rides the frames carrying this
            // step's payload — Python attaches it to the reasoning chunk, the content
            // chunk, tool-argument fragments and any logprob flush, but NOT to a bare
            // finish-reason frame (`_generate_stream_content` sends a chunk with no
            // delta and no usage when the text had already been streamed).
            let snapshot = continuous_usage.then(|| {
                let (choice_prompt, choice_cached) = latest_by_choice[index];
                completion_usage(
                    choice_prompt,
                    u32::try_from(completion_by_choice[index]).unwrap_or(u32::MAX),
                    choice_cached,
                    reasoning_by_choice[index],
                    report_prompt_cache,
                )
            });
            for choice in emitted {
                // A frame with nothing in it — no text, no trace, no call fragment,
                // and a logprobs object with no new positions — is not content, and
                // Python sends no snapshot on it.
                let carries_payload = choice.delta.content.is_some()
                    || choice.delta.reasoning_content.is_some()
                    || choice.delta.tool_calls.is_some()
                    || choice.logprobs.as_ref().is_some_and(|logprobs| {
                        logprobs
                            .content
                            .as_ref()
                            .is_some_and(|tokens| !tokens.is_empty())
                    });
                let finish_marker = (v15_promotion && choice.finish_reason.is_some())
                    .then(|| if native_stop { "stop" } else { "other" }.to_string());
                yield Annotated {
                    data: Some(CreateChatCompletionStreamResponse {
                        id: response_id.clone(),
                        choices: vec![choice],
                        created,
                        model: model.clone(),
                        service_tier: service_tier.clone(),
                        system_fingerprint: None,
                        object: "chat.completion.chunk".into(),
                        usage: snapshot.clone().filter(|_| carries_payload),
                    }),
                    id: None,
                    event: finish_marker,
                    comment: None,
                    error: None,
                };
            }
        }

        // Only report usage for a turn that produced output: an early error or a cut
        // channel has no counters to state, and zeros here would be a claim, not a gap.
        if include_usage && observed_output {
            let (prompt_tokens, cached_tokens) = latest_by_choice[canonical];
            yield Annotated {
                data: Some(CreateChatCompletionStreamResponse {
                    id: response_id,
                    choices: vec![],
                    created,
                    model,
                    service_tier,
                    system_fingerprint: None,
                    object: "chat.completion.chunk".into(),
                    usage: Some(completion_usage(
                        prompt_tokens,
                        u32::try_from(completion_tokens).unwrap_or(u32::MAX),
                        cached_tokens,
                        // Summed over the choices (each reported its own trace),
                        // never over the frames each choice streamed.
                        reasoning_by_choice
                            .into_iter()
                            .fold(0u32, u32::saturating_add),
                        report_prompt_cache,
                    )),
                }),
                id: None,
                event: None,
                comment: None,
                error: None,
            };
        }
    };

    let parsed: std::pin::Pin<
        Box<dyn futures::Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send>,
    > = if let Some(parser) = parser {
        Box::pin(apply_tool_calling_jail(
            Some(dynamo_parser_name(&parser).to_owned()),
            tool_choice,
            tools,
            uses_tool_call_structural_tag,
            raw,
            parallel_tool_calls,
        ))
    } else {
        Box::pin(raw)
    };

    async_stream::stream! {
        let mut tool_calls_seen = vec![false; count];
        // After the terminal error the turn's CLIENT CONTENT is over. The parser
        // wrapper can still hand out a synthesised choice, or flush a buffered opener
        // fragment at end of stream, and none of that may reach a client that was just
        // told the request failed. Termination is owned by the real stream boundary, not
        // by counting trailing frames: the producer has already left its event loop, so
        // draining what it queued waits on nothing — and only the choice-less frame
        // carrying the requested usage passes, once, after the single original error.
        let mut failed = false;
        futures::pin_mut!(parsed);
        while let Some(mut item) = parsed.next().await {
            let carries_usage = item
                .data
                .as_ref()
                .is_some_and(|response| response.usage.is_some() && response.choices.is_empty());
            if failed && !carries_usage {
                continue;
            }
            if let Some(response) = item.data.as_mut() {
                if deliver_reasoning_as_content {
                    // Protected bytes travel on their own lane until the tool
                    // jail has seen the eligible normal text.
                    for choice in &mut response.choices {
                        if let Some(mut protected) = choice.delta.reasoning_content.take() {
                            if let Some(ChatCompletionMessageContent::Text(content)) =
                                &choice.delta.content
                            {
                                protected.push_str(content);
                            }
                            choice.delta.content = Some(ChatCompletionMessageContent::Text(protected));
                        }
                    }
                }
                if !parallel_tool_calls {
                    for choice in &mut response.choices {
                        let index = choice.index as usize;
                        if let Some(calls) = choice.delta.tool_calls.as_mut() {
                            if tool_calls_seen.get(index).copied().unwrap_or(false) {
                                calls.clear();
                            } else {
                                calls.truncate(1);
                                if !calls.is_empty()
                                    && let Some(seen) = tool_calls_seen.get_mut(index)
                                {
                                    *seen = true;
                                }
                            }
                            if calls.is_empty() {
                                choice.delta.tool_calls = None;
                            }
                        }
                    }
                } else {
                    for choice in &mut response.choices {
                        let index = choice.index as usize;
                        if choice.delta.tool_calls.as_ref().is_some_and(|c| !c.is_empty())
                            && let Some(seen) = tool_calls_seen.get_mut(index)
                        {
                            *seen = true;
                        }
                    }
                }
                // Promote AFTER the frame's actual calls were filtered and
                // recorded (review #1): a complete call can ride the terminal
                // frame itself, and `parallel_tool_calls: false` records its
                // first call in the block above — same frame, same promotion.
                if v15_promotion && item.event.as_deref() == Some("stop") {
                    for choice in &mut response.choices {
                        let index = choice.index as usize;
                        if matches!(choice.finish_reason, Some(OpenAIFinishReason::Stop))
                            && tool_calls_seen.get(index).copied().unwrap_or(false)
                        {
                            choice.finish_reason = Some(OpenAIFinishReason::ToolCalls);
                        }
                    }
                }
                yield serialize_chat_stream_response(response.clone());
            } else if let Some(error) = item.error {
                failed = true;
                yield error;
            }
        }
        yield "[DONE]".to_string();
    }
}

/// The chat wire's own shaping of a streamed frame; the usage compatibility field is
/// added by `add_sglang_usage_reasoning`.
fn serialize_chat_stream_response(response: CreateChatCompletionStreamResponse) -> String {
    let mut response = serde_json::to_value(response).expect("OpenAI response must serialize");
    if let Some(delta) = response
        .pointer_mut("/choices/0/delta")
        .and_then(serde_json::Value::as_object_mut)
    {
        delta
            .entry("reasoning_content")
            .or_insert(serde_json::Value::Null);
    }
    add_sglang_usage_reasoning(&mut response);
    response.to_string()
}

#[allow(deprecated)]
pub(super) fn chat_logprobs(extras: Option<&ChunkExtras>) -> ChatChoiceLogprobs {
    let mut content = Vec::new();
    let Some(extras) = extras else {
        return ChatChoiceLogprobs {
            content: Some(content),
            refusal: None,
        };
    };
    let mut top_offset = 0usize;
    for (position, (&logprob, &token_id)) in
        extras.out_lp_val.iter().zip(&extras.out_lp_idx).enumerate()
    {
        let token = extras
            .out_lp_txt
            .get(position)
            .cloned()
            .unwrap_or_else(|| format!("token_id:{token_id}"));
        let top_len = extras.out_top_lens.get(position).copied().unwrap_or(0) as usize;
        let top_logprobs = extras.out_top_val[top_offset..]
            .iter()
            .zip(&extras.out_top_idx[top_offset..])
            .take(top_len)
            .enumerate()
            .map(|(offset, (&logprob, &id))| {
                let text = extras
                    .out_top_txt
                    .get(top_offset + offset)
                    .cloned()
                    .unwrap_or_else(|| format!("token_id:{id}"));
                TopLogprobs {
                    bytes: Some(text.as_bytes().to_vec()),
                    token: text,
                    logprob,
                }
            })
            .collect();
        top_offset = top_offset.saturating_add(top_len);
        content.push(ChatCompletionTokenLogprob {
            bytes: Some(token.as_bytes().to_vec()),
            token,
            logprob,
            token_id: u32::try_from(token_id).ok(),
            top_logprobs,
        });
    }
    ChatChoiceLogprobs {
        content: Some(content),
        refusal: None,
    }
}

/// The output parser and scheduler reasoning requirement for a rendered prompt.
/// An open `qwen3` suffix means generation starts inside reasoning. The
/// scheduler uses that disposition for token accounting and to defer any
/// structured-output grammar until the reasoning close.
pub(in crate::api_server) fn reasoning_for_prompt(
    name: Option<&str>,
    prompt: &str,
) -> (Option<String>, bool) {
    match name {
        Some("qwen3") if prompt.trim_end().ends_with(THINK_OPEN) => {
            // Internal selector (see `reasoning::QWEN3_PROMPT_OPENED`): the
            // forced R1 fallback would swallow a genuine tool envelope that
            // arrives without a reasoning close.
            (Some(QWEN3_PROMPT_OPENED.to_owned()), true)
        }
        _ => (name.map(str::to_owned), false),
    }
}

fn reasoning_for_chat_continuation(
    name: Option<&str>,
    prompt: &str,
    assistant_prefix: Option<&str>,
) -> (ReasoningMode, bool) {
    if let (Some("qwen3"), Some(prefix)) = (name, assistant_prefix) {
        // Python initializes the detector from previous assistant content.
        // An explicit close wins even if the template already opened reasoning.
        if prefix.contains(THINK_CLOSE) {
            return (name.map(str::to_owned).into(), false);
        }
        if prefix.contains(THINK_OPEN) || prompt.trim_end().ends_with(THINK_OPEN) {
            return (ReasoningMode::continued_qwen3(prefix), true);
        }
    }
    let (parser, required) = reasoning_for_prompt(name, prompt);
    (parser.into(), required)
}

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use super::super::AppState;
    use super::super::template::ChatFormatter;
    use super::super::test_utils::{
        body_json, chat_submitted, chatml_formatter, chunk, chunk_counted, chunk_finishing,
        mock_scheduler, post_json, senders, server_args, take_generate,
    };
    use super::{
        ImageRoles, SamplingDefaults, apply_reasoning_overrides, chat_event_stream,
        chat_image_data, chat_image_payload, chat_logprobs, chat_sampling_params,
        chat_template_tool_declarations, default_stream_options, fold_assistant_reasoning_alias,
        merge_template_stops, normalized_chat_messages, resolve_chat_template_kwargs, routes,
        should_include_usage, take_body_flag, token_ids_stream_rejection, unary_chat,
    };
    use crate::message::config::{ModelConfig, ServerArgs};
    use crate::message::request::RequestKind;
    use crate::message::request::{HeapBytes, MAX_BROADCAST_CLONE_BYTES, check_broadcast_budget};
    use crate::message::response::{ChunkEvent, ResponseItem};
    use crate::utils::error::Error;

    /// Exactly what the route does with the packed payload before submitting.
    fn chat_over_budget(per_choice: usize, choices: usize) -> Option<String> {
        check_broadcast_budget(per_choice, choices, "image_data")
            .err()
            .map(|error| error.to_string())
    }
    use super::TemplatedChatRequest;
    use crate::api_server::guard::AbortGuard;
    use crate::message::config::DefaultSamplingParams;
    use crate::message::response::ChunkExtras;
    use crate::tokenizer_manager::wiring::{AbortSource, Senders, TmEvent};
    use axum::http::StatusCode;
    use dynamo_parsers::ToolDefinition;
    use dynamo_protocols::types::{CreateChatCompletionRequest, Stop};
    use futures::StreamExt;
    use serde_json::{Map, Value, json};
    use sglang_mm::driver::MAX_ITEMS_PER_REQUEST;
    use std::path::Path;
    use std::sync::Arc;

    fn request() -> CreateChatCompletionRequest {
        serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap()
    }

    /// Python `to_sampling_params` priority: user value > model generation
    /// config (`--sampling-defaults model`) > OpenAI terminal default.
    #[test]
    fn sampling_defaults_follow_python_priority_chain() {
        let model = DefaultSamplingParams {
            temperature: Some(0.6),
            top_p: Some(0.9),
            top_k: Some(20),
            ..Default::default()
        };
        // Omitted → model defaults, not the 1.0 OpenAI terminals.
        let sampling = chat_sampling_params(
            &request(),
            &SamplingDefaults::CHAT.with_model_defaults(&model),
            None,
        )
        .unwrap();
        assert_eq!(sampling.temperature, 0.6);
        assert_eq!(sampling.top_p, 0.9);
        // The generation config's top_k (the real Orca sets 20) carries —
        // without it this route would sample the whole vocabulary the
        // checkpoint was not tuned for.
        assert_eq!(sampling.top_k, 20);
        // Explicit request values win. `Option<f32>` loses precision in f64 —
        // compare with tolerance.
        let mut request = request();
        request.temperature = Some(0.2);
        request.top_p = Some(0.5);
        let sampling = chat_sampling_params(
            &request,
            &SamplingDefaults::CHAT.with_model_defaults(&model),
            None,
        )
        .unwrap();
        assert!((sampling.temperature - 0.2).abs() < 1e-6);
        assert!((sampling.top_p - 0.5).abs() < 1e-6);
        // An explicit request top_k wins over the generation config, and no
        // value on either side leaves the -1 "disable" sentinel (which
        // post_init maps to the whole vocabulary — Python
        // `_DEFAULT_SAMPLING_PARAMS`).
        let sampling = chat_sampling_params(
            &request,
            &SamplingDefaults::CHAT.with_model_defaults(&model),
            Some(40),
        )
        .unwrap();
        assert_eq!(sampling.top_k, 40);
        let sampling = chat_sampling_params(&request, &SamplingDefaults::CHAT, None).unwrap();
        assert_eq!(sampling.top_k, crate::message::sampling::TOP_K_DISABLED);
    }

    /// `--sampling-defaults openai` resolves an empty model-config slice, so the
    /// conversion falls back to the OpenAI terminal defaults.
    #[test]
    fn sampling_defaults_fall_back_to_openai_terminals_in_openai_mode() {
        let openai_mode = DefaultSamplingParams::default();
        let sampling = chat_sampling_params(
            &request(),
            &SamplingDefaults::CHAT.with_model_defaults(&openai_mode),
            None,
        )
        .unwrap();
        assert_eq!(sampling.temperature, 1.0);
        assert_eq!(sampling.top_p, 1.0);
    }

    async fn chat_generation_request(
        extra: Value,
        parser: Option<&str>,
    ) -> Result<super::GenerateRequest, axum::response::Response> {
        let mut body = json!({
            "model": "model",
            "messages": [{"role": "user", "content": "hi"}],
        });
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        chat_turn_with_args(
            body,
            Arc::new(ServerArgs {
                served_model_name: "model".into(),
                tool_call_parser: parser.map(str::to_owned),
                ..Default::default()
            }),
        )
        .await
    }

    async fn chat_turn_with_args(
        body: Value,
        args: Arc<ServerArgs>,
    ) -> Result<super::GenerateRequest, axum::response::Response> {
        let (senders, mock) = mock_scheduler();
        let app = routes().with_state(Arc::new(AppState {
            senders,
            response_buf: 8,
            server_args: args,
            chat_formatter: Some(chatml_formatter()),
            mistral5: false,
            tokenizer: None,
            response_activity: Default::default(),
        }));
        tokio::time::timeout(RECV_TIMEOUT, async {
            tokio::select! {
                (_, _, request) = take_generate(&mock) => Ok(request),
                response = post_json(app, "/v1/chat/completions", body) => Err(response),
            }
        })
        .await
        .expect("the route must submit or return an error")
    }

    #[tokio::test]
    async fn chat_generation_controls_reach_the_scheduler() {
        let sampling = chat_generation_request(
            json!({
                "max_tokens": 8,
                "stop": "END",
                "stop_token_ids": [21, "10.00", 12.0, true, false, "1_3"],
                "stop_regex": ["BLUE", "GREEN"],
                "regex": "Z",
                "min_tokens": 1.0,
                "no_stop_trim": true,
            }),
            None,
        )
        .await
        .unwrap()
        .sampling_params;
        assert_eq!(
            sampling.stop_token_ids.as_deref(),
            Some(&[21, 10, 12, 1, 0, 13][..])
        );
        assert_eq!(sampling.stop_strs, ["<|endoftext|>", "<|im_end|>", "END"]);
        assert_eq!(sampling.stop_regex_strs, ["BLUE", "GREEN"]);
        assert_eq!(sampling.stop_regex_max_len, 5);
        assert_eq!(sampling.regex.as_deref(), Some("Z"));
        assert_eq!(sampling.min_new_tokens, 1);
        assert!(sampling.no_stop_trim);
    }

    #[tokio::test]
    async fn chat_generation_controls_preserve_existing_stops_and_defaults() {
        let defaults = chat_generation_request(json!({"stop": ["END"]}), None)
            .await
            .unwrap()
            .sampling_params;
        assert_eq!(defaults.stop_strs, ["<|endoftext|>", "<|im_end|>", "END"]);
        assert!(defaults.stop_token_ids.is_none());
        assert!(defaults.stop_regex_strs.is_empty());
        assert!(defaults.regex.is_none());
        assert_eq!(defaults.min_new_tokens, 0);
        assert!(!defaults.no_stop_trim);

        let legacy = chat_generation_request(json!({"stop": [10, 11]}), None)
            .await
            .unwrap()
            .sampling_params;
        assert_eq!(legacy.stop_token_ids.as_deref(), Some(&[10, 11][..]));
        assert!(legacy.stop_strs.is_empty());

        let both = chat_generation_request(
            json!({"stop": [10, 11], "stop_token_ids": [12], "stop_regex": "BLUE"}),
            None,
        )
        .await
        .unwrap()
        .sampling_params;
        assert_eq!(both.stop_token_ids.as_deref(), Some(&[10, 11, 12][..]));
        assert!(both.stop_strs.is_empty());
        assert_eq!(both.stop_regex_strs, ["BLUE"]);
    }

    #[tokio::test]
    async fn chat_generation_controls_reject_invalid_values() {
        for (extra, message) in [
            (
                json!({"min_tokens": 9, "max_completion_tokens": 8}),
                "min_new_tokens must be in [0, max_new_tokens(8)]",
            ),
            (
                json!({"min_tokens": -1}),
                "min_new_tokens must be non-negative",
            ),
            (json!({"min_tokens": null}), "min_tokens"),
            (json!({"min_tokens": 2.3}), "min_tokens"),
            (json!({"min_tokens": "1e3"}), "min_tokens"),
            (json!({"regex": 5}), "regex"),
            (json!({"stop_token_ids": 5}), "stop_token_ids"),
            (json!({"stop_token_ids": ["x"]}), "stop_token_ids"),
            (
                json!({"stop_token_ids": [9223372036854775808.0]}),
                "stop_token_ids",
            ),
            (
                json!({"stop_token_ids": ["9223372036854775808.00"]}),
                "stop_token_ids",
            ),
            (json!({"stop_regex": ["BLUE", 3]}), "stop_regex"),
            (json!({"stop_regex": "("}), "is invalid"),
            (json!({"no_stop_trim": "maybe"}), "no_stop_trim"),
            (json!({"no_stop_trim": null}), "no_stop_trim"),
        ] {
            let response = chat_generation_request(extra.clone(), None)
                .await
                .unwrap_err();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{extra}");
            let body = body_json(response).await;
            assert!(
                body["error"]["message"].as_str().unwrap().contains(message),
                "{body}"
            );
        }
    }

    #[tokio::test]
    async fn chat_generation_regex_handles_active_tool_constraints() {
        let parser = Some("qwen3_coder");
        let mut extra = json!({
            "tools": [{"type": "function", "function": {"name": "weather", "strict": true,
                "parameters": {"type": "object", "properties": {}}}}],
            "tool_choice": "auto",
        });
        let control = chat_generation_request(extra.clone(), parser)
            .await
            .unwrap()
            .sampling_params;
        assert!(control.structural_tag.is_some());

        extra["regex"] = json!("");
        let empty = chat_generation_request(extra.clone(), parser)
            .await
            .unwrap()
            .sampling_params;
        assert!(empty.regex.is_none());
        assert_eq!(empty.structural_tag, control.structural_tag);

        extra["regex"] = json!("Z");
        let auto = chat_generation_request(extra.clone(), parser)
            .await
            .unwrap()
            .sampling_params;
        assert_eq!(auto.regex.as_deref(), Some("Z"));
        assert!(auto.structural_tag.is_none());
        assert!(auto.json_schema.is_none());

        for choice in [
            json!("required"),
            json!({"type": "function", "function": {"name": "weather"}}),
        ] {
            extra["tool_choice"] = choice;
            let response = chat_generation_request(extra.clone(), parser)
                .await
                .unwrap_err();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{extra}");
            let body = body_json(response).await;
            assert!(
                body["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("cannot be combined"),
                "{body}"
            );
        }
    }

    #[tokio::test]
    async fn chat_generation_regex_conflicts_with_a_request_json_schema() {
        let response = chat_generation_request(
            json!({"regex": "Z", "response_format": {"type": "json_schema", "json_schema": {
                "name": "result", "schema": {"type": "object"}, "strict": true,
            }}}),
            None,
        )
        .await
        .unwrap_err();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = body_json(response).await;
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("Only one of regex, json_schema")
        );
    }

    /// Python `_apply_conversation_template`: template `stop_str` first, then
    /// the request's own stops.
    #[test]
    fn template_stops_merge_before_request_stops() {
        let chatml = super::super::template::builtin_template("chatml").unwrap();
        let formatter = super::super::ChatFormatter::Legacy(Box::new(
            super::super::template::LegacyFormatter { spec: chatml },
        ));
        assert_eq!(
            formatter.stop_strs(),
            Some(crate::message::types::OneOrMany::Many(vec![
                "<|endoftext|>".into(),
                "<|im_end|>".into()
            ]))
        );
        // No request stop → the template's delimiters alone.
        let mut req = request();
        merge_template_stops(&mut req, &formatter);
        assert_eq!(
            req.stop,
            Some(Stop::StringArray(vec![
                "<|endoftext|>".into(),
                "<|im_end|>".into()
            ]))
        );
        // A string request stop appends as one entry.
        let mut req = request();
        req.stop = Some(Stop::String("<stop>".into()));
        merge_template_stops(&mut req, &formatter);
        assert_eq!(
            req.stop,
            Some(Stop::StringArray(vec![
                "<|endoftext|>".into(),
                "<|im_end|>".into(),
                "<stop>".into()
            ]))
        );
        // A list request stop extends the list.
        let mut req = request();
        req.stop = Some(Stop::StringArray(vec!["a".into(), "b".into()]));
        merge_template_stops(&mut req, &formatter);
        assert_eq!(
            req.stop,
            Some(Stop::StringArray(vec![
                "<|endoftext|>".into(),
                "<|im_end|>".into(),
                "a".into(),
                "b".into()
            ]))
        );
        // Token-id stops cannot be merged (Python has no such field) — kept alone.
        let mut req = request();
        req.stop = Some(Stop::TokenIdArray(vec![2, 3]));
        merge_template_stops(&mut req, &formatter);
        assert_eq!(req.stop, Some(Stop::TokenIdArray(vec![2, 3])));
    }

    /// The HuggingFace renderer carries no template stops (Python's jinja path
    /// keeps only the request's stops), so the request is left unchanged.
    #[test]
    fn huggingface_formatter_leaves_request_stops_alone() {
        let mut req = request();
        req.stop = Some(Stop::String("x".into()));
        // A prompt formatter is not constructible here without a tokenizer; the
        // empty-legacy-spec twin proves the merge is formatter-gated, and the
        // `HuggingFace` arm returns `None` by construction (see `stop_strs`).
        let legacy = super::super::ChatFormatter::Legacy(Box::new(
            super::super::template::LegacyFormatter {
                spec: super::super::template::LegacySpec::default(),
            },
        ));
        assert!(legacy.stop_strs().is_none());
        merge_template_stops(&mut req, &legacy);
        assert_eq!(req.stop, Some(Stop::String("x".into())));
    }

    /// A request with no `max_tokens`/`max_completion_tokens` stays unbounded —
    /// no terminal default is imposed.
    #[test]
    fn chat_without_a_token_limit_stays_unbounded() {
        let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap();
        assert_eq!(
            chat_sampling_params(&request, &SamplingDefaults::CHAT, None)
                .unwrap()
                .max_new_tokens,
            None
        );
    }

    /// Two ordered images with interleaved text, straight off the OpenAI wire
    /// shape: the sources come back in placeholder order, text parts ignored.
    #[test]
    fn chat_image_data_keeps_interleaved_order() {
        let png = "data:image/png;base64,iVBORw0KGgo=";
        let jpeg = "data:image/jpeg;base64,/9j/4AAQSkZJRg==";
        let messages = serde_json::json!([{
            "role": "user",
            "content": [
                {"type": "text", "text": "before"},
                {"type": "image_url", "image_url": {"url": jpeg}},
                {"type": "text", "text": "between"},
                {"type": "image_url", "image_url": {"url": png, "detail": "high"}},
                {"type": "text", "text": "after"}
            ]
        }]);
        assert_eq!(
            chat_image_data(&messages, ImageRoles::User).unwrap(),
            vec![jpeg, png]
        );

        // A plain string turn and an image-free multi-turn conversation (tool
        // turns included) carry no images and stay an error-free no-op.
        let text_only = serde_json::json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "content": "42", "tool_call_id": "c1"}
        ]);
        assert!(
            chat_image_data(&text_only, ImageRoles::User)
                .unwrap()
                .is_empty()
        );
    }

    /// URL sources join inline data URLs, in message order, with role rules
    /// unchanged (only user content is walked here).
    #[test]
    fn chat_image_data_accepts_http_urls_in_order() {
        let images = chat_image_data(
            &serde_json::json!([
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "http://x.example/a.png"}},
                    {"type": "text", "text": "between"},
                    {"type": "image_url", "image_url": {"url": "https://x.example/b.jpg"}},
                ]},
                {"role": "assistant", "content": "plain text"}
            ]),
            ImageRoles::User,
        )
        .unwrap();
        assert_eq!(
            images,
            vec![
                "http://x.example/a.png".to_owned(),
                "https://x.example/b.jpg".to_owned()
            ],
        );
    }

    /// Anything the pipeline would have to read from disk, decode as another
    /// media type, or hang on another mime is rejected at the route, before a
    /// token is spent — except http(s), which the route fetches.
    #[test]
    fn chat_image_data_rejects_file_and_other_media() {
        let with =
            |part: serde_json::Value| serde_json::json!([{"role": "user", "content": [part]}]);
        let err = chat_image_data(
            &with(serde_json::json!(
                {"type": "image_url", "image_url": {"url": "file:///x.example/y.png"}}
            )),
            ImageRoles::User,
        )
        .err()
        .unwrap();
        assert!(err.contains("unsupported image source"), "{err}");

        // Other schemes and mimes are the same rejection; only inline
        // GIF/PNG/JPEG/WEBP and http(s) survive.
        for url in [
            "ftp://x/y.png",
            "file:///tmp/y.png",
            "data:image/tiff;base64,R0lGOD",
            "data:image/png;charset=utf8,R0lGOD",
            "data:image/png;base64,",
            "iVBORw0KGgo",
        ] {
            let err = chat_image_data(
                &with(serde_json::json!(
                    {"type": "image_url", "image_url": {"url": url}}
                )),
                ImageRoles::User,
            )
            .err()
            .unwrap();
            assert!(err.contains("unsupported image source"), "{url}: {err}");
        }

        // Non-image media and non-user turns keep the blanket rejection.
        for kind in ["video_url", "input_audio", "audio_url", "file"] {
            let err = chat_image_data(
                &with(serde_json::json!({"type": kind, kind: {}})),
                ImageRoles::User,
            )
            .err()
            .unwrap();
            assert!(err.contains("not supported"), "{kind}: {err}");
        }
        let system_image = serde_json::json!([{
            "role": "system",
            "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
        }]);
        let err = chat_image_data(&system_image, ImageRoles::User)
            .err()
            .unwrap();
        assert!(err.contains("user messages"), "{err}");
    }

    /// The Froggeric profile the Qwen3.8 Flash-Next configs select, loaded
    /// through the same `--chat-template` file path the server uses, so the
    /// placeholders the route must preserve are the model's real ones rather
    /// than a fixture's approximation of them.
    const FROGGERIC: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../configs/pennyroyal/templates/froggeric-v22.5.jinja"
    );

    fn vision_formatter() -> ChatFormatter {
        // `--chat-template <file>.jinja` still reads a tokenizer config first,
        // so the test supplies the empty one a bare model path would provide.
        let config =
            std::env::temp_dir().join(format!("sglang-chat-image-{}.json", uuid::Uuid::new_v4()));
        std::fs::write(&config, "{}").unwrap();
        let formatter = super::super::template::load_chat_formatter(
            Some(config.to_str().unwrap()),
            None,
            Some(FROGGERIC),
        )
        .unwrap();
        std::fs::remove_file(&config).ok();
        formatter
    }

    /// The image placeholder of that template, read back out of its own source:
    /// the single-quoted literal of the image branch that is not the `Picture N`
    /// label. Hardcoding the token here would only ever restate the template.
    fn vision_placeholder() -> String {
        let source = std::fs::read_to_string(FROGGERIC).unwrap();
        let image_branch = source
            .split("item.type == 'image'")
            .nth(1)
            .and_then(|rest| rest.split("item.type == 'video'").next())
            .expect("the template's image branch");
        image_branch
            .split("{{- '")
            .skip(1)
            .filter_map(|rest| rest.split('\'').next())
            .find(|literal| literal.starts_with('<'))
            .expect("the image placeholder literal")
            .to_string()
    }

    /// The served model must be multimodal or the route rejects images: the
    /// scheduler's own config slice is what the route reads.
    fn mm_server_args() -> Arc<ServerArgs> {
        Arc::new(ServerArgs {
            served_model_name: "model".into(),
            model_config: ModelConfig {
                is_multimodal: true,
                ..Default::default()
            },
            ..Default::default()
        })
    }

    /// A real 1x1 PNG, so the payload the route forwards is one a decoder accepts.
    const PNG_1X1: &str = concat!(
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8",
        "z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
    );

    /// The two mimes the allowlist widened to cover, as the same kind of fixture
    /// rather than a truncated stand-in: bytes the MM worker's decoder takes (it
    /// is built with the gif/png/jpeg/webp/bmp decoders, and
    /// `sglang_mm::common::tests::decodes_webp_gif_bmp` pins that), so a test
    /// that forwards one forwards an image the pipeline can resample. Both
    /// fixtures are stills; an animated source of either mime resolves to its
    /// first frame, as the Python `AnthropicServing` path resolves it.
    const GIF_1X1: &str = concat!(
        "data:image/gif;base64,R0lGODdhAQABAIEAAH",
        "goyAAAAAAAAAAAACwAAAAAAQABAAAIBAABBAQAOw==",
    );
    const WEBP_1X1: &str = concat!(
        "data:image/webp;base64,UklGRjoAAABXRUJQVlA4IC4AAACwAQCdASoBAAEAAUAmJaACdLoABdQAAP",
        "7xTa/9lY/9Kx/6Vj9kj/cGZ9XX+AAA",
    );

    /// How long a route test waits for the submission before calling a hang.
    const RECV_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

    /// A served model whose generation config sets the two fields (the real
    /// `--sampling-defaults model` slice the route merges).
    fn model_args(min_p: Option<f64>, repetition_penalty: Option<f64>) -> Arc<ServerArgs> {
        Arc::new(ServerArgs {
            served_model_name: "model".into(),
            model_config: ModelConfig {
                default_sampling_params: DefaultSamplingParams {
                    min_p,
                    repetition_penalty,
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        })
    }

    #[tokio::test]
    async fn chat_route_restores_min_p_and_repetition_penalty_to_the_scheduler() {
        let generate = chat_generation_request(
            json!({
                "min_p": 0.1,
                "repetition_penalty": 1.12,
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 40,
                "seed": 7,
                "frequency_penalty": 0.5,
                "presence_penalty": -0.5,
            }),
            None,
        )
        .await
        .expect("the route submits the request");
        let sampling = &generate.sampling_params;
        assert!(
            (sampling.min_p - 0.1).abs() < 1e-9,
            "min_p: {}",
            sampling.min_p
        );
        assert!(
            (sampling.repetition_penalty - 1.12).abs() < 1e-9,
            "repetition_penalty: {}",
            sampling.repetition_penalty
        );
        assert!((sampling.temperature - 0.7).abs() < 1e-6);
        assert!((sampling.top_p - 0.9).abs() < 1e-6);
        assert_eq!(sampling.top_k, 40);
        assert_eq!(sampling.sampling_seed, Some(7));
        assert!((sampling.frequency_penalty - 0.5).abs() < 1e-6);
        assert!((sampling.presence_penalty + 0.5).abs() < 1e-6);
    }

    #[tokio::test]
    async fn chat_route_defaults_min_p_and_repetition_penalty_like_python() {
        for body in [
            json!({
                "temperature": 0.0,
            }),
            json!({
                "temperature": 0.0,
                "min_p": null,
                "repetition_penalty": null,
            }),
        ] {
            let sampling = &chat_generation_request(body, None)
                .await
                .expect("omitted and null sampling fields submit")
                .sampling_params;
            assert_eq!(sampling.min_p, 0.0);
            assert_eq!(sampling.repetition_penalty, 1.0);
            assert_eq!(sampling.temperature, 1.0, "greedy keeps its mapping");
            assert_eq!(sampling.top_k, 1, "greedy keeps its top_k");
        }
        let sampling = &chat_generation_request(
            json!({
                "min_p": "0.25",
                "repetition_penalty": "2",
            }),
            None,
        )
        .await
        .expect("numeric strings accept, as pydantic lax floats")
        .sampling_params;
        assert_eq!(sampling.min_p, 0.25);
        assert_eq!(sampling.repetition_penalty, 2.0);
    }

    #[tokio::test]
    async fn chat_route_inherits_model_defaults_for_min_p_and_repetition_penalty() {
        for mut body in [
            json!({
                "model": "model",
                "messages": [{"role": "user", "content": "hi"}],
            }),
            json!({
                "model": "model",
                "messages": [{"role": "user", "content": "hi"}],
                "min_p": null,
                "repetition_penalty": null,
            }),
        ] {
            let sampling = &chat_turn_with_args(body.clone(), model_args(Some(0.15), Some(1.2)))
                .await
                .expect("the generation config's values submit")
                .sampling_params;
            assert_eq!(sampling.min_p, 0.15);
            assert_eq!(sampling.repetition_penalty, 1.2);
            body["min_p"] = json!(0.1);
            body["repetition_penalty"] = json!(1.12);
            let sampling = &chat_turn_with_args(body, model_args(Some(0.75), Some(1.9)))
                .await
                .expect("a request value beats the generation config")
                .sampling_params;
            assert!((sampling.min_p - 0.1).abs() < 1e-9);
            assert!((sampling.repetition_penalty - 1.12).abs() < 1e-9);
        }
    }

    #[tokio::test]
    async fn chat_route_rejects_invalid_min_p_and_repetition_penalty() {
        for (field, value, want) in [
            ("min_p", Value::from(2.0), "min_p must be in [0, 1], got 2"),
            (
                "min_p",
                Value::from(-0.1),
                "min_p must be in [0, 1], got -0.1",
            ),
            (
                "repetition_penalty",
                Value::from(0.0),
                "repetition_penalty must be in (0, 2], got 0",
            ),
            (
                "repetition_penalty",
                Value::from(2.5),
                "repetition_penalty must be in (0, 2], got 2.5",
            ),
            ("min_p", Value::from(true), "min_p must be a number"),
            (
                "repetition_penalty",
                Value::from("fast"),
                "repetition_penalty must be a number",
            ),
            ("min_p", json!([0.5]), "min_p must be a number"),
        ] {
            let label = value.to_string();
            let response = chat_generation_request(json!({(field): value}), None)
                .await
                .expect_err("an invalid value must not submit");
            assert_eq!(
                response.status(),
                StatusCode::BAD_REQUEST,
                "{field}: {label}"
            );
            let message = body_json(response).await["error"]["message"].to_string();
            assert!(message.contains(want), "{field}: {message}");
        }
    }

    async fn assert_reasoning_header(
        path: &'static str,
        body: Value,
        parser: Option<&str>,
        generation_suffix: &str,
        require_reasoning: bool,
    ) {
        let (senders, mock) = mock_scheduler();
        let state = Arc::new(AppState {
            senders,
            response_buf: 8,
            server_args: Arc::new(ServerArgs {
                served_model_name: "model".into(),
                chat_template: Some(FROGGERIC.into()),
                reasoning_parser: parser.map(str::to_owned),
                default_chat_template_kwargs: Some(
                    crate::message::config::DefaultChatTemplateKwargs(penny_defaults()),
                ),
                ..Default::default()
            }),
            chat_formatter: Some(vision_formatter()),
            mistral5: false,
            tokenizer: None,
            response_activity: Default::default(),
        });
        let task = tokio::spawn(async move {
            post_json(super::super::routes().with_state(state), path, body).await
        });
        let (_, _, request) = tokio::time::timeout(RECV_TIMEOUT, take_generate(&mock))
            .await
            .expect("the route must submit a generation request");
        task.abort();

        let prompt = request.text.as_deref().expect("a rendered prompt");
        assert!(prompt.ends_with(generation_suffix), "{prompt}");
        assert_eq!(
            request.sampling_params.json_schema.as_deref(),
            Some(r#"{"type":"object"}"#),
        );
        let bytes = request.encode_header().unwrap();
        let header = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
        let fields = header.as_array().unwrap();
        assert_eq!(fields[3].as_str(), Some(prompt));
        assert_eq!(fields.len(), 45);
        assert!(
            fields[32].is_nil(),
            "routing_key must precede require_reasoning"
        );
        assert_eq!(fields[33].as_bool(), Some(require_reasoning));
    }

    #[tokio::test]
    async fn chat_reasoning_ingress_uses_the_rendered_generation_suffix() {
        let opened = "<|im_start|>assistant\n<think>\n";
        let closed = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        for (content, effort, parser, suffix, required) in [
            ("hello", Value::Null, Some("qwen3"), opened, true),
            (
                "literal <think>",
                "none".into(),
                Some("qwen3"),
                closed,
                false,
            ),
            ("<|think_off|>", "high".into(), Some("qwen3"), closed, false),
            ("<|think_on|>", "none".into(), Some("qwen3"), opened, true),
            ("hello", Value::Null, Some("qwen3-thinking"), opened, false),
            ("hello", Value::Null, None, opened, false),
        ] {
            assert_reasoning_header(
                "/v1/chat/completions",
                serde_json::json!({
                    "model": "model",
                    "messages": [{"role": "user", "content": content}],
                    "reasoning_effort": effort,
                    "response_format": {"type": "json_object"},
                }),
                parser,
                suffix,
                required,
            )
            .await;
        }
    }

    #[tokio::test]
    async fn responses_reasoning_ingress_uses_the_rendered_generation_suffix() {
        let opened = "<|im_start|>assistant\n<think>\n";
        let closed = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        for (content, effort, suffix, required) in [
            ("hello", "high", opened, true),
            ("literal <think>", "none", closed, false),
            ("<|think_off|>", "high", closed, false),
            ("<|think_on|>", "none", opened, true),
        ] {
            assert_reasoning_header(
                "/v1/responses",
                serde_json::json!({
                    "model": "model",
                    "input": content,
                    "reasoning": {"effort": effort},
                    "text": {"format": {"type": "json_object"}},
                }),
                Some("qwen3"),
                suffix,
                required,
            )
            .await;
        }
    }

    fn vision_state() -> AppState {
        AppState {
            senders: senders(),
            response_buf: 8,
            server_args: mm_server_args(),
            chat_formatter: Some(vision_formatter()),
            mistral5: false,
            tokenizer: None,
            response_activity: Default::default(),
        }
    }

    #[test]
    fn translated_tool_image_truncation_cannot_rebind_a_literal_placeholder() {
        let chat: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "model",
            "messages": [
                {"role":"user", "content":format!("quoted {}", vision_placeholder())},
                {"role":"tool", "tool_call_id":"call_1", "content":[
                    {"type":"text", "text":"before "},
                    {"type":"image_url", "image_url":{"url":PNG_1X1}}
                ]}
            ]
        }))
        .unwrap();
        let state = vision_state();
        let mut kwargs = Map::new();
        let fits = "before ".len() + vision_placeholder().len();
        kwargs.insert("max_tool_response_chars".into(), Value::from(fits));
        let (_, _, mm) =
            super::prepare_chat_with_media(&state, chat.clone(), Some(kwargs.clone()), None)
                .expect("a marker probe must not push the real image past the tool limit");
        assert_eq!(mm.unwrap().image_slots.unwrap(), [false, true]);

        kwargs.insert("max_tool_response_chars".into(), Value::from(6));
        let response = super::prepare_chat_with_media(&state, chat, Some(kwargs), None).expect_err(
            "tool image lost to truncation must not overwrite a literal in the user turn",
        );
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[test]
    fn translated_tool_images_use_the_native_media_limits() {
        let mut state = vision_state();
        let with = |url: &str, count: usize| {
            let image = serde_json::json!({"type":"image_url","image_url":{"url":url}});
            serde_json::from_value(serde_json::json!({
                "model":"model",
                "messages":[{"role":"tool","tool_call_id":"t","content":vec![image;count]}]
            }))
            .unwrap()
        };
        let rejected = |state: &AppState, chat| {
            let response = super::prepare_chat_with_media(state, chat, None, None).unwrap_err();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        };
        rejected(&state, with("file:///tmp/never-read.png", 1));
        rejected(&state, with("ftp://example.com/never-fetch.png", 1));
        rejected(&state, with("data:image/tiff;base64,R0lGOD", 1));
        rejected(&state, with(PNG_1X1, MAX_ITEMS_PER_REQUEST + 1));
        state.server_args = server_args();
        rejected(&state, with(PNG_1X1, 1));
    }

    #[test]
    fn translated_images_preserve_tool_and_user_order() {
        let marker = vision_placeholder();
        let jpeg = "data:image/jpeg;base64,/9j/4AAQSkZJRg==";
        let chat: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "model",
            "messages": [
                {"role": "user", "content": [
                    {"type":"text", "text":format!("quoted {marker} real ")},
                    {"type":"image_url","image_url":{"url":PNG_1X1}}
                ]},
                {"role":"assistant", "tool_calls":[
                    {"id":"call_1", "type":"function", "function":{"name":"capture","arguments":"{}"}}
                ]},
                {"role":"tool", "tool_call_id":"call_1", "content":[
                    {"type":"text", "text":"before "},
                    {"type":"image_url","image_url":{"url":jpeg}},
                    {"type":"text", "text":" after <|image_pad|>"}
                ]}
            ]
        })).unwrap();
        let messages = serde_json::to_value(&chat.messages).unwrap();
        assert!(chat_image_data(&messages, ImageRoles::User).is_err());
        assert_eq!(
            chat_image_data(&messages, ImageRoles::UserAndTool).unwrap(),
            [PNG_1X1, jpeg]
        );
        let (chat, prompt, mm) =
            super::prepare_chat_with_media(&vision_state(), chat, None, None).unwrap();
        let super::ChatPrompt::Text(prompt) = prompt else {
            panic!("the template should render text");
        };
        let rendered = serde_json::to_value(chat.messages).unwrap();
        assert_eq!(rendered[2]["tool_call_id"], "call_1");
        assert!(
            prompt.contains(&format!("quoted {marker} real {marker}")),
            "{prompt}"
        );
        assert!(
            prompt.contains(&format!(
                "<tool_response>\nbefore {marker} after <|image_pad|>\n</tool_response>"
            )),
            "{prompt}"
        );
        assert!(!prompt.contains("data:image/"));
        let mm = mm.unwrap();
        assert_eq!(mm.image_slots.unwrap(), [false, true, true, false]);
        assert_eq!(
            mm.image_data.unwrap(),
            rmpv::Value::Array(vec![PNG_1X1.into(), jpeg.into()])
        );
    }

    async fn submit_image_chat(body: Value) -> Box<super::GenerateRequest> {
        Box::new(submit_chat_choices(body, 1).await.remove(0))
    }

    /// A state with the model's real template loaded, so a chat body reaches the
    /// scheduler unless the route's own validation stops it.
    fn chat_state(senders: Senders) -> Arc<AppState> {
        Arc::new(AppState {
            senders,
            response_buf: 8,
            server_args: mm_server_args(),
            chat_formatter: Some(vision_formatter()),
            mistral5: false,
            tokenizer: None,
            response_activity: Default::default(),
        })
    }

    #[tokio::test]
    async fn chat_final_message_continuation_reaches_the_tokenizer_for_every_choice() {
        use crate::runtime::Runnable;
        use crate::tokenizer_manager::tokenizer::{TextTokenizer, TokenizerWorker};
        use crate::utils::fsm::RequestState;

        struct NewlineTokenizer;

        impl TextTokenizer for NewlineTokenizer {
            fn encode(&self, text: &str) -> Result<Vec<i32>, Error> {
                match text {
                    "\nHello" => Ok(vec![198, 9419]),
                    "short stop" => Ok(vec![20, 21]),
                    _ if text.ends_with("\n\nHello") => Ok(vec![271, 9419]),
                    _ => panic!("unexpected raw tokenization input: {text:?}"),
                }
            }

            fn encode_rendered(&self, text: &str) -> Option<Result<Vec<i32>, Error>> {
                assert!(text.ends_with(&format!("{}\n", super::THINK_OPEN)));
                Some(Ok(vec![198]))
            }
        }

        let (senders, mock) = mock_scheduler();
        let state = Arc::new(AppState {
            senders,
            response_buf: 8,
            server_args: Arc::new(ServerArgs {
                served_model_name: "model".into(),
                reasoning_parser: Some("qwen3".into()),
                ..Default::default()
            }),
            chat_formatter: Some(vision_formatter()),
            mistral5: false,
            tokenizer: None,
            response_activity: Default::default(),
        });
        let body = json!({
            "model": "model", "n": 2, "continue_final_message": true,
            "return_prompt_token_ids": true, "stop": "short stop",
            "messages": [
                {"role": "user", "content": "Finish the reply."},
                {"role": "assistant", "content": "\nHello"}
            ]
        });
        let task = tokio::spawn(post_json(
            routes().with_state(state),
            "/v1/chat/completions",
            body,
        ));
        let (req_tx, req_rx) = flume::unbounded();
        let (tm_tx, tm_rx) = flume::unbounded();
        for _ in 0..2 {
            let TmEvent::Intake(mut req) =
                tokio::time::timeout(RECV_TIMEOUT, mock.intake.recv_async())
                    .await
                    .unwrap()
                    .unwrap()
            else {
                panic!("expected an intake request")
            };
            let RequestKind::Generate(g) = &req.kind else {
                panic!("expected generate")
            };
            assert_eq!(g.assistant_prefix.as_deref(), Some("\nHello"));
            assert!(g.require_reasoning);
            assert!(g.prompt_token_ids.is_some());
            req.state = RequestState::Tokenizing;
            req_tx.send(req).unwrap();
        }
        drop(req_tx);
        TokenizerWorker::new(req_rx, tm_tx, Arc::new(NewlineTokenizer)).run();
        for _ in 0..2 {
            let TmEvent::Tokenized(req) = tm_rx.try_recv().unwrap() else {
                panic!("expected tokenized request")
            };
            let RequestKind::Generate(g) = req.kind else {
                panic!("expected generate")
            };
            assert_eq!(g.input_ids.unwrap(), [198, 198, 9419]);
            assert_eq!(g.sampling_params.stop_str_max_len, 2);
        }
        task.abort();
    }

    #[tokio::test]
    async fn chat_final_message_continuation_keeps_prefix_image_pad_literal() {
        let marker = vision_placeholder();
        let prefix = format!("\nThe marker is {marker}");
        let mut g = submit_image_chat(json!({
            "model": "model", "continue_final_message": true,
            "messages": [
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": PNG_1X1}}
                ]},
                {"role": "assistant", "content": prefix}
            ]
        }))
        .await;
        let work = g.take_mm_work();
        assert!(work.text.unwrap().ends_with(&prefix));
        assert_eq!(work.image_slots.unwrap(), [true, false]);
        assert_eq!(work.image_data.unwrap().as_array().unwrap().len(), 1);
        assert!(work.input_ids.is_none());
    }

    #[test]
    fn chat_final_message_continuation_uses_the_assistant_reasoning_state() {
        let open_prompt = format!("assistant\n{}\n", super::THINK_OPEN);
        let closed_prefix = format!("Done thinking{}\n\nAnswer", super::THINK_CLOSE);
        let (parser, required) = super::reasoning_for_chat_continuation(
            Some("qwen3"),
            &open_prompt,
            Some(&closed_prefix),
        );
        assert!(!required);
        assert_eq!(
            parser.split_unary("continued", &[]),
            (String::new(), "continued".into())
        );
        let mut splitter = parser.splitter();
        assert_eq!(
            splitter.split("continued", &[]),
            (String::new(), "continued".into())
        );

        let open_prefix = format!("{}still thinking", super::THINK_OPEN);
        let (parser, required) = super::reasoning_for_chat_continuation(
            Some("qwen3"),
            "closed stub",
            Some(&open_prefix),
        );
        assert!(required);
        assert_eq!(
            parser.split_unary("continued", &[]),
            ("continued".into(), String::new())
        );
    }

    #[test]
    fn chat_final_message_continuation_preserves_an_open_code_span() {
        let prefix = format!("{}Discuss `", super::THINK_OPEN);
        let (parser, required) =
            super::reasoning_for_chat_continuation(Some("qwen3"), "stub", Some(&prefix));
        assert!(required);
        let call = "\x3ctool_call\x3e\x3cfunction=ping\x3e\x3c/function\x3e\x3c/tool_call\x3e";
        let reasoning = format!("{call}` literally.");
        assert_eq!(
            parser.split_unary(&reasoning, &[]),
            (reasoning, String::new())
        );

        let mut stream = parser.splitter();
        assert_eq!(stream.split(call, &[]), (call.into(), String::new()));
        let end = format!("` literally.{}Answer.", super::THINK_CLOSE);
        assert_eq!(
            stream.split(&end, &[]),
            ("` literally.".into(), "Answer.".into())
        );
        assert_eq!(stream.finish(), (String::new(), String::new()));
    }

    /// Every choice one chat body submits, in submission order. Nothing answers
    /// the choices, so the handler is stopped once they are in hand.
    async fn submit_chat_choices(body: Value, choices: usize) -> Vec<super::GenerateRequest> {
        let (tm_tx, tm_rx) = flume::unbounded::<TmEvent>();
        let task = tokio::spawn(post_json(
            routes().with_state(chat_state(Senders {
                tok_manager_tx: tm_tx,
                ..senders()
            })),
            "/v1/chat/completions",
            body,
        ));
        let mut submitted = Vec::with_capacity(choices);
        for _ in 0..choices {
            let intake = tokio::time::timeout(RECV_TIMEOUT, tm_rx.recv_async())
                .await
                .expect("the route submits or the test hangs")
                .expect("the tm inbox stays open");
            let TmEvent::Intake(request) = intake else {
                panic!("chat must submit a request");
            };
            let RequestKind::Generate(generated) = request.kind else {
                panic!("chat must submit a generate request");
            };
            submitted.push(*generated);
        }
        task.abort();
        submitted
    }

    /// The namespaces of a submitted choice as the scheduler's msgspec struct
    /// reads them: `(extra_key, cache_salt)` at wire indices 35 and 44.
    fn header_namespaces(generated: &super::GenerateRequest) -> (Option<String>, Option<String>) {
        let bytes = generated.encode_header().unwrap();
        let fields = rmpv::decode::read_value(&mut &bytes[..])
            .unwrap()
            .as_array()
            .expect("a positional header")
            .clone();
        assert_eq!(fields.len(), 45, "header ends at cache_salt");
        (
            fields[35].as_str().map(str::to_owned),
            fields[44].as_str().map(str::to_owned),
        )
    }

    /// Both cache namespaces reach the scheduler request, each in its own slot
    /// and nowhere else: not concatenated, not in the prompt, not in the rid.
    #[tokio::test]
    async fn chat_route_forwards_the_cache_namespaces() {
        // (case, extra fields on the body, expected (extra_key, cache_salt) slots)
        for (case, extra, expected) in [
            (
                "both",
                serde_json::json!({"cache_salt": "salt-B", "extra_key": "tenant-A"}),
                (Some("tenant-A"), Some("salt-B")),
            ),
            (
                "cache_salt alone",
                serde_json::json!({"cache_salt": "salt-B"}),
                (None, Some("salt-B")),
            ),
            (
                "extra_key alone",
                serde_json::json!({"extra_key": "tenant-A"}),
                (Some("tenant-A"), None),
            ),
            // The 3.2.2 default: absent, or an explicit null, namespaces nothing.
            ("omitted", serde_json::json!({}), (None, None)),
            (
                "null",
                serde_json::json!({"cache_salt": null}),
                (None, None),
            ),
            // An empty value is no namespace, not a namespace named "".
            (
                "empty",
                serde_json::json!({"cache_salt": "", "extra_key": ""}),
                (None, None),
            ),
        ] {
            let mut body = Map::new();
            body.insert("model".into(), Value::from("model"));
            body.insert(
                "messages".into(),
                serde_json::json!([{"role": "user", "content": "hi"}]),
            );
            body.extend(
                extra
                    .as_object()
                    .expect("an object of extra fields")
                    .clone(),
            );
            let generated = submit_chat_choices(Value::Object(body), 1)
                .await
                .into_iter()
                .next()
                .unwrap_or_else(|| panic!("{case}: one choice must be submitted"));
            assert_eq!(
                header_namespaces(&generated),
                (expected.0.map(str::to_owned), expected.1.map(str::to_owned)),
                "{case}"
            );
            let prompt = generated.text.expect("a rendered prompt");
            assert!(
                !prompt.contains("salt-B") && !prompt.contains("tenant-A"),
                "{case}: a namespace must not reach the prompt: {prompt}"
            );
            assert!(
                !generated.rid.client_facing().contains("salt-B"),
                "{case}: a namespace must not reach the rid"
            );
        }
    }

    /// Parallel sampling expands one prompt's namespace over its choices
    /// (Python `_normalize_extra_key`: `[value] * batch * n`), so EVERY choice
    /// carries it — a choice that missed it would read another tenant's prefix.
    #[tokio::test]
    async fn chat_cache_namespaces_reach_every_choice() {
        let choices = submit_chat_choices(
            serde_json::json!({
                "model": "model",
                "messages": [{"role": "user", "content": "hi"}],
                "n": 3,
                // One chat request is one prompt, so the list form carries one
                // namespace for the whole request.
                "cache_salt": ["salt-B"],
                "extra_key": "tenant-A",
            }),
            3,
        )
        .await;
        assert_eq!(choices.len(), 3);
        for (index, generated) in choices.iter().enumerate() {
            assert_eq!(
                header_namespaces(generated),
                (Some("tenant-A".into()), Some("salt-B".into())),
                "choice {index}"
            );
        }
    }

    /// A namespace the Python route rejected is a 400 here too, before anything
    /// is submitted — never a request answered from an unpartitioned cache.
    #[tokio::test]
    async fn chat_route_rejects_malformed_cache_namespaces() {
        for (case, field, value, choices, message) in [
            (
                "a number",
                "cache_salt",
                serde_json::json!(7),
                1,
                "list or a string",
            ),
            (
                "an object",
                "extra_key",
                serde_json::json!({"t": "salt-B"}),
                1,
                "list or a string",
            ),
            (
                "a list",
                "cache_salt",
                serde_json::json!(["salt-B"]),
                1,
                "for a single request",
            ),
            (
                "a list at n=1",
                "extra_key",
                serde_json::json!(["salt-B", "tenant-A"]),
                1,
                "for a single request",
            ),
            (
                "two namespaces",
                "extra_key",
                serde_json::json!(["salt-B", "tenant-A"]),
                3,
                "batch size",
            ),
            (
                "empty list",
                "cache_salt",
                serde_json::json!([]),
                3,
                "batch size",
            ),
            (
                "a non-string",
                "cache_salt",
                serde_json::json!([7]),
                3,
                "should be a string",
            ),
        ] {
            let response = chat_generation_request(json!({"n": choices, (field): value}), None)
                .await
                .expect_err("a rejected namespace must not reach the scheduler");
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{case}");
            let body = body_json(response).await;
            let error = body["error"]["message"].as_str().expect("a message");
            assert!(error.contains(message), "{case}: {error}");
            assert!(error.contains(field), "{case}: {error}");
            assert!(
                !error.contains("salt-B"),
                "{case}: a salt is named, never logged: {error}"
            );
        }
    }

    /// The route lowering of a real typed Chat request: the rendered prompt
    /// keeps the template's image placeholders — interleaved with the text
    /// parts, in order, one per image — and the scheduler payload carries the
    /// same sources in `image_data`, exactly as a native `/generate` body would
    /// (not a text-only stand-in), with the earlier tool turn intact.
    #[tokio::test]
    async fn chat_route_submits_images_through_the_native_mm_path() {
        let jpeg = concat!(
            "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEAYABgAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQN",
            "DAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEB",
            "AREA/8QAFAABAAAAAAAAAAAAAAAAAAAAAv/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AVN//2Q==",
        );
        let png = PNG_1X1;
        let body = serde_json::json!({
            "model": "model",
            "messages": [
                {"role": "tool", "tool_call_id": "c1", "content": "weather-tool said sunny"},
                {"role": "user", "content": [
                    {"type": "text", "text": "first: "},
                    {"type": "image_url", "image_url": {"url": jpeg}},
                    {"type": "text", "text": " then: "},
                    {"type": "image_url", "image_url": {"url": png, "detail": "high"}}
                ]}
            ]
        });
        let generated = submit_image_chat(body).await;
        let prompt = generated.text.expect("a rendered prompt");
        assert!(prompt.contains("weather-tool said sunny"), "{prompt}");
        let markers: Vec<usize> = prompt
            .match_indices(vision_placeholder().as_str())
            .map(|(index, _)| index)
            .collect();
        assert_eq!(markers.len(), 2, "one placeholder per image: {prompt}");
        assert!(
            markers[0] > prompt.find("first: ").unwrap()
                && markers[0] < prompt.find(" then: ").unwrap()
                && markers[1] > prompt.find(" then: ").unwrap(),
            "placeholders stay where the parts were: {prompt}"
        );

        let mm = generated.mm.expect("images ride the mm path");
        assert!(mm.image_slots.is_none());
        assert!(mm.video_data.is_none() && mm.audio_data.is_none());
        let image_data = mm.image_data.expect("image_data");
        let urls: Vec<&str> = image_data
            .as_array()
            .expect("a list of sources")
            .iter()
            .map(|url| url.as_str().expect("a string source"))
            .collect();
        assert_eq!(urls, vec![jpeg, png], "ordered, unmodified data URLs");
        assert!(generated.skip_special_tokens, "the template owns specials");
    }

    /// The GIF/WebP widening at the route, not only at the allowlist: real bytes
    /// of both mimes take the same inline path as PNG/JPEG, one placeholder
    /// each, and reach the scheduler as unmodified sources.
    #[tokio::test]
    async fn chat_route_submits_gif_and_webp_images() {
        let generated = submit_image_chat(serde_json::json!({
            "model": "model",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "two stills"},
                {"type": "image_url", "image_url": {"url": GIF_1X1}},
                {"type": "image_url", "image_url": {"url": WEBP_1X1, "detail": "high"}}
            ]}]
        }))
        .await;
        let prompt = generated.text.expect("a rendered prompt");
        assert!(prompt.contains("two stills"), "{prompt}");
        assert_eq!(
            prompt.matches(vision_placeholder().as_str()).count(),
            2,
            "one placeholder per image: {prompt}"
        );
        let mm = generated.mm.expect("images ride the mm path");
        let image_data = mm.image_data.expect("image_data");
        let urls: Vec<&str> = image_data
            .as_array()
            .expect("a list of sources")
            .iter()
            .map(|url| url.as_str().expect("a string source"))
            .collect();
        assert_eq!(
            urls,
            vec![GIF_1X1, WEBP_1X1],
            "ordered, unmodified data URLs"
        );
        assert!(generated.skip_special_tokens, "the template owns specials");
    }

    #[tokio::test]
    async fn chat_image_slots_preserve_quoted_markers() {
        let marker = vision_placeholder();
        let image = serde_json::json!({"type": "image_url", "image_url": {"url": PNG_1X1}});
        let code = format!("literal = \"{marker}\"");
        let mut req = submit_image_chat(serde_json::json!({
            "model": "model",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": code}, image,
                {"type": "text", "text": marker}, image,
                {"type": "text", "text": "trailing <|image_pad|>"}
            ]}]
        }))
        .await;
        let work = req.take_mm_work();
        let prompt = work.text.unwrap();
        assert!(prompt.contains(&code));
        assert!(prompt.contains("trailing <|image_pad|>"));
        assert_eq!(prompt.matches(&marker).count(), 4);
        assert_eq!(work.image_slots.unwrap(), [false, true, false, true, false]);

        let mut history = submit_image_chat(serde_json::json!({
            "model": "model",
            "messages": [
                {"role": "user", "content": code},
                {"role": "assistant", "content": "Understood."},
                {"role": "user", "content": [image, {"type": "text", "text": "Read it."}]}
            ]
        }))
        .await;
        let work = history.take_mm_work();
        assert!(work.text.unwrap().contains(&code));
        assert_eq!(work.image_slots.unwrap(), [false, true]);
    }

    #[tokio::test]
    async fn chat_route_preserves_mixed_video_order_and_quoted_slot_masks() {
        use crate::message::request::MediaKind;

        let mp4 = "data:video/mp4;base64,AAAA";
        let still = "data:image/png;base64,AA==";
        let webm = "data:video/webm;base64,AAEC";
        let mut generated = submit_chat_choices(
            serde_json::json!({
                "model": "model",
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "quoted <|vision_start|><|video_pad|><|vision_end|>"},
                    {"type": "video_url", "video_url": {"url": mp4}},
                    {"type": "image_url", "image_url": {"url": still}},
                    {"type": "text", "text": format!("quoted {}", vision_placeholder())},
                    {"type": "video_url", "video_url": {"url": webm}}
                ]}]
            }),
            1,
        )
        .await
        .remove(0);
        let work = generated.take_mm_work();

        assert_eq!(
            work.image_data.unwrap(),
            rmpv::Value::Array(vec![mp4.into(), still.into(), webm.into()])
        );
        let plan = work.video_plan.unwrap();
        assert_eq!(
            plan.kinds,
            [MediaKind::Video, MediaKind::Image, MediaKind::Video]
        );
        assert_eq!(plan.video_slots, Some(vec![false, true, true]));
        assert_eq!(work.image_slots.unwrap(), [true, false]);
    }

    /// A text model gets a 400, not a silent downgrade: the scheduler ignores
    /// `image_data` when the served model is not multimodal, so the only
    /// honest answer is a rejection, and it must happen before submission.
    #[tokio::test]
    async fn chat_route_rejects_images_for_a_text_model() {
        let (tm_tx, tm_rx) = flume::unbounded::<TmEvent>();
        let state = Arc::new(AppState {
            senders: Senders {
                tok_manager_tx: tm_tx,
                abort_tx: flume::unbounded().0,
                tokenizer_tx: flume::unbounded().0,
                detokenizer_tx: vec![],
            },
            response_buf: 8,
            server_args: server_args(),
            chat_formatter: Some(vision_formatter()),
            mistral5: false,
            tokenizer: None,
            response_activity: Default::default(),
        });
        let response = post_json(
            routes().with_state(state),
            "/v1/chat/completions",
            serde_json::json!({"model": "model", "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": PNG_1X1}}
            ]}]}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let value = body_json(response).await;
        assert_eq!(
            value["error"]["message"],
            "image content requires a multimodal model"
        );
        assert!(
            tm_rx.try_recv().is_err(),
            "a rejected request never reaches the scheduler"
        );
    }

    /// A normal text request is unaffected: prompt rendered, no mm payload.
    #[tokio::test]
    async fn chat_route_leaves_a_text_request_mm_free() {
        let (tm_tx, tm_rx) = flume::unbounded::<TmEvent>();
        let state = Arc::new(AppState {
            senders: Senders {
                tok_manager_tx: tm_tx,
                abort_tx: flume::unbounded().0,
                tokenizer_tx: flume::unbounded().0,
                detokenizer_tx: vec![],
            },
            response_buf: 8,
            server_args: mm_server_args(),
            chat_formatter: Some(vision_formatter()),
            mistral5: false,
            tokenizer: None,
            response_activity: Default::default(),
        });
        let task = tokio::spawn(post_json(
            routes().with_state(state),
            "/v1/chat/completions",
            serde_json::json!({"model": "model", "messages": [{"role": "user", "content": "hi"}]}),
        ));
        let intake = tokio::time::timeout(RECV_TIMEOUT, tm_rx.recv_async())
            .await
            .expect("the route submits or the test hangs")
            .expect("the tm inbox stays open");
        let TmEvent::Intake(request) = intake else {
            panic!("chat must submit a request");
        };
        task.abort();
        let RequestKind::Generate(generated) = request.kind else {
            panic!("chat must submit a generate request");
        };
        assert!(generated.text.as_deref().unwrap().contains("hi"));
        assert!(generated.mm.is_none(), "a text turn gets no mm payload");
    }

    /// Parallel choices broadcast the packed media, so they pay the native
    /// broadcast budget — the same ceiling, the same heap walk, no new knob.
    /// Bounded on purpose: a small payload times enough choices trips it, so the
    /// test never has to allocate the 64 MiB itself.
    #[test]
    fn image_choices_pay_the_native_broadcast_budget() {
        let images = vec!["u".repeat(1 << 12), "v".repeat(1 << 12)];
        let payload = chat_image_payload(images).expect("both sources pack");
        let per_choice = payload.heap_bytes();
        // The shared walk, not a route-side estimate.
        assert!(per_choice >= 1 << 13);

        // One choice is not a broadcast, so it is never charged at all.
        assert!(chat_over_budget(per_choice, 1).is_none());
        // The largest number of copies that still fits, and one more past it:
        // the ceiling is the native "MAX_BROADCAST_CLONE_BYTES", quoted not re-derived.
        let fits = MAX_BROADCAST_CLONE_BYTES / per_choice;
        assert!(chat_over_budget(per_choice, fits).is_none());
        let message = chat_over_budget(per_choice, fits + 2).expect("extra copies overflow");
        assert!(message.contains("image_data"), "{message}");
        assert!(message.contains("broadcast"), "{message}");
    }

    /// The item budget is admission, not a worker error: one request carrying a
    /// source past the pipeline constant is a 400 with nothing submitted, so no
    /// render, no decode, no stream. Sized off the constant, so the payload the
    /// test builds stays tiny.
    #[tokio::test]
    async fn chat_route_rejects_too_many_images_before_submitting() {
        let (tm_tx, tm_rx) = flume::unbounded::<TmEvent>();
        let state = Arc::new(AppState {
            senders: Senders {
                tok_manager_tx: tm_tx,
                abort_tx: flume::unbounded().0,
                tokenizer_tx: flume::unbounded().0,
                detokenizer_tx: vec![],
            },
            response_buf: 8,
            server_args: mm_server_args(),
            chat_formatter: Some(vision_formatter()),
            mistral5: false,
            tokenizer: None,
            response_activity: Default::default(),
        });
        let images: Vec<serde_json::Value> = (0..=MAX_ITEMS_PER_REQUEST)
            .map(|index| {
                serde_json::json!({
                    "type": "image_url",
                    "image_url": {"url": format!("data:image/png;base64,AA{index}=")}
                })
            })
            .collect();
        // Bounded, and asked for the two shapes that would make an accidental
        // admission hang rather than fail: a stream this test never drains, and
        // two choices, so a missed cap would park on a responder that does not
        // exist instead of returning 200.
        let response = tokio::time::timeout(
            RECV_TIMEOUT,
            post_json(
                routes().with_state(state),
                "/v1/chat/completions",
                serde_json::json!({"model": "model", "stream": true, "n": 2,
                                  "messages": [{"role": "user", "content": images}]}),
            ),
        )
        .await
        .expect("bounded admission");
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let value = body_json(response).await;
        assert_eq!(
            value["error"]["message"],
            format!("multimodal request exceeds {MAX_ITEMS_PER_REQUEST} media items")
        );
        assert!(
            tm_rx.try_recv().is_err(),
            "an over-budget request never reaches the scheduler"
        );
    }

    #[test]
    fn chat_logprobs_use_dynamo_wire_types() {
        let extras = ChunkExtras {
            out_lp_val: vec![-0.25],
            out_lp_idx: vec![7],
            out_lp_txt: vec!["x".into()],
            out_top_val: vec![-0.25, -1.0],
            out_top_idx: vec![7, 8],
            out_top_lens: vec![2],
            out_top_txt: vec!["x".into(), "y".into()],
            ..Default::default()
        };
        let logprobs = chat_logprobs(Some(&extras));
        let token = &logprobs.content.unwrap()[0];
        assert_eq!(token.token, "x");
        assert_eq!(token.token_id, Some(7));
        assert_eq!(token.top_logprobs.len(), 2);
        assert_eq!(token.top_logprobs[1].token, "y");
    }

    /// A non-streaming choice with `return_token_ids=true` carries BOTH arrays, as
    /// Python's `ChatCompletionResponseChoice` does: the prompt ids the intake
    /// stage reported and the detok output ids already in hand (stop-trimmed, so
    /// the prompt is never tokenized a second time).
    #[tokio::test]
    async fn unary_chat_returns_prompt_and_response_token_ids() {
        let (choice, tx) = chat_submitted(0, "r0");
        tx.send(chunk_counted("r0", "Paris", true, 3, 2))
            .await
            .unwrap();
        let cell = Arc::new(OnceLock::new());
        cell.set(vec![10, 11, 12]).unwrap();

        let response = unary_chat(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            None,
            None,
            None,
            true,
            None,
            false,
            true,
            vec![cell],
        )
        .await;
        let value = body_json(response).await;
        assert_eq!(
            value["choices"][0]["prompt_token_ids"],
            serde_json::json!([10, 11, 12])
        );
        assert_eq!(
            value["choices"][0]["response_token_ids"],
            serde_json::json!([1])
        );
    }

    /// `return_prompt_token_ids=true` alone is the prompt array ONLY: no
    /// `response_token_ids`, and no `token_ids` alias (which the original protocol
    /// explicitly forbids).
    #[tokio::test]
    async fn unary_chat_returns_prompt_token_ids_alone() {
        let (choice, tx) = chat_submitted(0, "r0");
        tx.send(chunk_counted("r0", "Paris", true, 3, 2))
            .await
            .unwrap();
        let cell = Arc::new(OnceLock::new());
        cell.set(vec![10, 11]).unwrap();

        let response = unary_chat(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            None,
            None,
            None,
            true,
            None,
            false,
            false,
            vec![cell],
        )
        .await;
        let value = body_json(response).await;
        assert_eq!(
            value["choices"][0]["prompt_token_ids"],
            serde_json::json!([10, 11])
        );
        assert!(value["choices"][0].get("response_token_ids").is_none());
        assert!(value["choices"][0].get("token_ids").is_none());
    }

    /// Each choice gets ITS OWN cell (the arrays are per-choice, in choice order),
    /// and a choice that asked for nothing keeps the shape it had before: no empty
    /// arrays, no `null`s — including when the caller passes no cells at all, the
    /// way the Anthropic adapter does.
    #[tokio::test]
    async fn unary_chat_echoes_ids_choice_by_choice() {
        let (choice0, tx0) = chat_submitted(0, "r0");
        let (choice1, tx1) = chat_submitted(1, "r1");
        tx0.send(chunk_counted("r0", "Paris", true, 3, 2))
            .await
            .unwrap();
        tx1.send(chunk_counted("r1", "Rome", true, 3, 1))
            .await
            .unwrap();
        let first = Arc::new(OnceLock::new());
        first.set(vec![1, 2]).unwrap();
        let second = Arc::new(OnceLock::new());
        second.set(vec![3, 4, 5]).unwrap();

        let response = unary_chat(
            vec![choice0, choice1],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            None,
            None,
            None,
            true,
            None,
            false,
            true,
            vec![first, second],
        )
        .await;
        let value = body_json(response).await;
        assert_eq!(
            value["choices"][0]["prompt_token_ids"],
            serde_json::json!([1, 2])
        );
        assert_eq!(
            value["choices"][1]["prompt_token_ids"],
            serde_json::json!([3, 4, 5])
        );
        assert_eq!(
            value["choices"][1]["response_token_ids"],
            serde_json::json!([1])
        );

        let (choice, tx) = chat_submitted(0, "r2");
        tx.send(chunk_counted("r2", "Paris", true, 3, 2))
            .await
            .unwrap();
        let response = unary_chat(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            None,
            None,
            None,
            true,
            None,
            false,
            false,
            Vec::new(),
        )
        .await;
        let value = body_json(response).await;
        assert!(value["choices"][0].get("prompt_token_ids").is_none());
        assert!(value["choices"][0].get("response_token_ids").is_none());
    }

    /// Either flag on a stream is a 400 before submission, with Python's own
    /// message; neither flag (or no stream) is not an error.
    #[test]
    fn token_id_flags_reject_streaming_either_way() {
        assert_eq!(
            token_ids_stream_rejection(true, false, true).unwrap(),
            "return_prompt_token_ids is not supported with streaming. Please set stream=false \
             when using return_prompt_token_ids=true."
        );
        assert_eq!(
            token_ids_stream_rejection(true, true, false).unwrap(),
            "return_token_ids is not supported with streaming on /v1/chat/completions. Please \
             set stream=false when using return_token_ids=true."
        );
        assert!(token_ids_stream_rejection(true, false, false).is_none());
        assert!(token_ids_stream_rejection(false, true, true).is_none());
    }

    /// The flags are this route's own body fields, so they get this route's own
    /// Pydantic-lax-bool reader: absent is false, and what the tagged Python
    /// rejects (`null`, an out-of-set word, a padded string, any other type) is
    /// invalid. Taken, not peeked: the typed parse never sees them.
    #[test]
    fn take_body_flag_follows_pydantic_lax_bools() {
        let mut body = serde_json::json!({
            "flag": true, "word": "yes", "caps": "OFF", "int": 1, "float": 0.0,
            "padded": " true", "maybe": "maybe", "nothing": null, "number": 2,
        });
        assert_eq!(take_body_flag(&mut body, "flag"), Some(true));
        assert_eq!(take_body_flag(&mut body, "word"), Some(true));
        assert_eq!(take_body_flag(&mut body, "caps"), Some(false));
        assert_eq!(take_body_flag(&mut body, "int"), Some(true));
        assert_eq!(take_body_flag(&mut body, "float"), Some(false));
        assert_eq!(take_body_flag(&mut body, "missing"), Some(false));
        assert_eq!(take_body_flag(&mut body, "padded"), None);
        assert_eq!(take_body_flag(&mut body, "maybe"), None);
        assert_eq!(take_body_flag(&mut body, "nothing"), None);
        assert_eq!(take_body_flag(&mut body, "number"), None);
        // Removed, not read: a second look sees the field absent.
        assert_eq!(take_body_flag(&mut body, "flag"), Some(false));
    }

    /// Apply the two input normalizers before the real typed request parser.
    fn repaired(body: Value) -> CreateChatCompletionRequest {
        try_repaired(body).expect("a request the typed parse takes")
    }

    fn try_repaired(body: Value) -> Result<CreateChatCompletionRequest, serde_json::Error> {
        let mut body = body;
        default_stream_options(&mut body);
        fold_assistant_reasoning_alias(&mut body);
        serde_json::from_value(body)
    }

    fn usage(body: Value, server_default: bool) -> (bool, bool) {
        should_include_usage(repaired(body).stream_options, server_default)
    }

    #[test]
    fn stream_options_takes_pythons_optional_bool_defaults() {
        for (options, default, expected) in [
            (json!({}), false, (false, false)),
            (json!({}), true, (true, false)),
            (
                json!({"continuous_usage_stats": true}),
                false,
                (false, true),
            ),
            (json!({"include_usage": null}), true, (true, false)),
            (
                json!({"continuous_usage_stats": null}),
                false,
                (false, false),
            ),
            (json!({"include_usage": true}), false, (true, false)),
            (json!({"include_usage": false}), true, (true, false)),
            (
                json!({"include_usage": true, "continuous_usage_stats": true}),
                false,
                (true, true),
            ),
            (
                json!({"include_usage": "yes", "continuous_usage_stats": "OFF"}),
                false,
                (true, false),
            ),
            (json!({"include_usage": 1}), false, (true, false)),
            // Unknown keys stay the ignorable extras they have always been.
            (json!({"future_toggle": true}), true, (true, false)),
        ] {
            let body = json!({
                "model": "test",
                "messages": [{"role": "user", "content": "hi"}],
                "stream_options": options,
            });
            assert_eq!(usage(body, default), expected, "{options}");
        }

        for sent in [Value::Null, json!({"include_usage": false})] {
            let request = json!({
                "model": "test",
                "messages": [{"role": "user", "content": "hi"}],
                "stream_options": sent,
            });
            assert_eq!(
                should_include_usage(repaired(request).stream_options, true),
                (true, false),
                "{sent}"
            );
        }

        for rejected in [
            json!({"include_usage": "maybe"}),
            json!({"include_usage": " padded"}),
            json!({"include_usage": 2}),
            json!({"continuous_usage_stats": 7}),
            json!({"include_usage": []}),
            json!("yes"),
            json!(5),
            json!([]),
        ] {
            let body = json!({
                "model": "test",
                "messages": [{"role": "user", "content": "hi"}],
                "stream_options": rejected,
            });
            let mut body = body;
            default_stream_options(&mut body);
            assert!(
                serde_json::from_value::<CreateChatCompletionRequest>(body).is_err(),
                "{rejected} is still a 400"
            );
        }
    }

    #[test]
    fn assistant_history_folds_one_reasoning_spelling_into_the_canonical_field() {
        let history = |turn: Value| {
            normalized_chat_messages(
                &repaired(json!({"model": "test", "messages": [turn]})),
                true,
            )
            .unwrap()[0]
                .clone()
        };
        assert_eq!(
            history(
                json!({"role": "assistant", "reasoning_content": "canon", "reasoning": "alias"})
            ),
            json!({"role": "assistant", "reasoning_content": "canon"})
        );
        assert_eq!(
            history(json!({"role": "assistant", "reasoning_content": "", "reasoning": "alias"})),
            json!({"role": "assistant", "reasoning_content": ""}),
            "an explicit empty canonical is history, not an absent one"
        );
        assert_eq!(
            history(json!({"role": "assistant", "reasoning_content": null, "reasoning": "alias"})),
            json!({"role": "assistant", "reasoning_content": "alias"})
        );
        assert_eq!(
            history(json!({
                "role": "assistant",
                "reasoning_content": null,
                "reasoning": ["before", "after"]
            })),
            json!({"role": "assistant"}),
            "a list alias is not a str, so Python ignores it and the turn has no history"
        );
        assert_eq!(
            history(json!({
                "role": "assistant",
                "reasoning_content": null,
                "reasoning": {"text": "not mine to replay"}
            })),
            json!({"role": "assistant"})
        );
        assert_eq!(
            history(json!({"role": "assistant", "reasoning_content": null, "reasoning": 5})),
            json!({"role": "assistant"})
        );
        assert_eq!(
            history(json!({"role": "assistant", "reasoning_content": null, "reasoning": null})),
            json!({"role": "assistant"})
        );
        assert_eq!(
            history(json!({
                "role": "assistant",
                "reasoning_content": "canon",
                "reasoning": ["before", "after"]
            })),
            json!({"role": "assistant", "reasoning_content": "canon"}),
            "a non-string alias cannot outvote a canonical that is set"
        );
        assert_eq!(
            history(json!({"role": "assistant", "reasoning": "alias"})),
            json!({"role": "assistant", "reasoning_content": "alias"})
        );
        assert_eq!(
            history(json!({"role": "assistant", "reasoning_content": "canon"})),
            json!({"role": "assistant", "reasoning_content": "canon"})
        );
        assert_eq!(
            history(json!({
                "role": "tool",
                "tool_call_id": "c1",
                "content": "42",
                "reasoning_content": "canon",
                "reasoning": "alias"
            })),
            json!({"role": "tool", "content": "42", "tool_call_id": "c1"})
        );
        assert_eq!(
            history(json!({
                "role": "system",
                "content": "be brief",
                "reasoning": "not mine to replay"
            })),
            json!({"role": "system", "content": "be brief"})
        );
        // A malformed alias sent alone still fails typed validation.
        for alias in [
            json!(5),
            json!({"text": "not mine to replay"}),
            json!([1, 2]),
        ] {
            assert!(
                try_repaired(json!({
                    "model": "test",
                    "messages": [json!({"role": "assistant", "reasoning": alias})]
                }))
                .is_err(),
                "{alias} is not a reasoning history"
            );
        }
    }

    /// Python's echo is `output_ids_through_stop` — INCLUSIVE of the terminal stop
    /// token — while this build's detok drops that token from `token_ids` and still
    /// counts it. So exactly one id comes back, and only when the ACCUMULATED count
    /// proves the trim and the finish names a token stop: the count is the proof, not
    /// the last id (the same id can repeat), and a string stop has no id to restore.
    #[tokio::test]
    async fn response_token_ids_restore_only_a_trimmed_token_stop() {
        // (frames of (text, ids shipped by detok, ids counted), meta_info `matched`,
        // expected `response_token_ids`). The last frame is the terminal one.
        for (frames, matched, echo) in [
            // Trimmed: 3 ids counted, 2 arrived.
            (
                vec![("Hi", vec![1, 2], 2), ("!", vec![], 1)],
                serde_json::json!(9),
                serde_json::json!([1, 2, 9]),
            ),
            // Trimmed AND the stop repeats the id before it — no last-id dedup.
            (
                vec![("", vec![1, 9, 9], 3), ("!", vec![], 1)],
                serde_json::json!(9),
                serde_json::json!([1, 9, 9, 9]),
            ),
            // Never trimmed: the accumulated counts already agree, so nothing invented.
            (
                vec![("Hi!", vec![1, 2, 9], 3)],
                serde_json::json!(9),
                serde_json::json!([1, 2, 9]),
            ),
            // A string stop is not a token id.
            (
                vec![("Hi", vec![1, 2], 2), ("!", vec![], 1)],
                serde_json::json!("</s>"),
                serde_json::json!([1, 2]),
            ),
        ] {
            let (choice, tx) = chat_submitted(0, "r0");
            let text = frames.iter().map(|(text, _, _)| *text).collect::<String>();
            let counted = frames.iter().map(|(_, _, count)| count).sum::<u64>();
            let last = frames.len() - 1;
            for (index, (text, token_ids, completion_tokens)) in frames.into_iter().enumerate() {
                let reason = serde_json::json!({ "type": "stop", "matched": matched });
                let event = ChunkEvent {
                    rid: "r0".into(),
                    text: text.to_string(),
                    token_ids,
                    completion_tokens,
                    // Only the terminal frame carries one; the fold keeps it.
                    finish_reason: (index == last).then(|| serde_json::from_value(reason).unwrap()),
                    ..Default::default()
                };
                tx.send(if index == last {
                    ResponseItem::Done(event)
                } else {
                    ResponseItem::Frame(event)
                })
                .await
                .unwrap();
            }

            let response = unary_chat(
                vec![choice],
                AbortGuard::new_empty(senders()),
                "chatcmpl-test".into(),
                "model".into(),
                1,
                false,
                None,
                None,
                None,
                true,
                None,
                false,
                true,
                Vec::new(),
            )
            .await;
            let value = body_json(response).await;
            // The echo touches that one array and nothing else: the same text and
            // usage the request would have had without either flag, and no prompt
            // key when the caller handed out no cells.
            assert_eq!(value["choices"][0]["message"]["content"], text);
            assert_eq!(value["usage"]["completion_tokens"], counted);
            assert!(value["choices"][0].get("prompt_token_ids").is_none());
            assert_eq!(value["choices"][0]["response_token_ids"], echo);
        }
    }

    #[tokio::test]
    async fn unary_chat_fans_in_choices_and_usage() {
        let (choice0, tx0) = chat_submitted(0, "r0");
        let (choice1, tx1) = chat_submitted(1, "r1");
        // Two choices of ONE prompt, each with its own reasoning trace: the cache
        // hit is the prompt's (reported once), the trace is the choice's (summed).
        tx0.send(chunk_counted("r0", "Paris", true, 3, 2))
            .await
            .unwrap();
        tx1.send(chunk_counted("r1", "Paris", true, 3, 1))
            .await
            .unwrap();

        let response = unary_chat(
            vec![choice0, choice1],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            None,
            None,
            None,
            true,
            None,
            true,
            false,
            Vec::new(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["choices"][0]["message"]["role"], "assistant");
        assert_eq!(value["choices"][0]["message"]["content"], "Paris");
        assert_eq!(value["choices"][1]["index"], 1);
        assert_eq!(value["usage"]["prompt_tokens"], 5);
        assert_eq!(value["usage"]["completion_tokens"], 2);
        assert_eq!(
            value["usage"]["prompt_tokens_details"]["cached_tokens"], 3,
            "one prompt's cache hit, not one per choice"
        );
        // SGLang's chat usage states the split twice: the OpenAI details object and
        // the top-level field Python's `UsageInfo` always serializes.
        assert_eq!(
            value["usage"]["completion_tokens_details"]["reasoning_tokens"],
            3
        );
        assert_eq!(value["usage"]["reasoning_tokens"], 3);
    }

    /// Same request, launched without `--enable-cache-report`: the cache hit
    /// disappears from `usage` while the reasoning split stays, which is Python's
    /// split exactly (`_details_if_cached` is gated, `reasoning_tokens` is not).
    #[tokio::test]
    async fn unary_usage_without_cache_report_withholds_only_the_cache_hit() {
        let (choice, tx) = chat_submitted(0, "r0");
        tx.send(chunk_counted("r0", "Paris", true, 3, 2))
            .await
            .unwrap();

        let response = unary_chat(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            None,
            None,
            None,
            true,
            None,
            false,
            false,
            Vec::new(),
        )
        .await;
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(value["usage"]["prompt_tokens_details"].is_null());
        assert_eq!(
            value["usage"]["completion_tokens_details"]["reasoning_tokens"],
            2
        );
        assert_eq!(
            value["usage"]["reasoning_tokens"], 2,
            "gated away is not unstated"
        );
        assert_eq!(
            value["usage"]["total_tokens"], 6,
            "the bill itself never changes"
        );
    }

    #[tokio::test]
    async fn unary_chat_only_promotes_native_stops_with_tool_calls() {
        let call = "<tool_call>\n<function=weather>\n<parameter=city>\nParis\n</parameter>\n\
                    </function>\n</tool_call>";
        let tool = ToolDefinition {
            name: "weather".into(),
            parameters: Some(json!({"type": "object", "properties": {"city": {"type": "string"}}})),
            strict: None,
        };

        for (text, finish, expected) in [
            (call, json!({"type": "stop"}), "tool_calls"),
            ("Paris", json!({"type": "stop"}), "stop"),
            (call, json!({"type": "length", "length": 16}), "length"),
            (call, json!({"type": "content_filter"}), "content_filter"),
            (call, json!({"type": "abort"}), "stop"),
        ] {
            let (choice, tx) = chat_submitted(0, "r0");
            tx.send(ResponseItem::Done(ChunkEvent {
                rid: "r0".into(),
                text: text.into(),
                finish_reason: Some(serde_json::from_value(finish.clone()).unwrap()),
                ..Default::default()
            }))
            .await
            .unwrap();

            let response = unary_chat(
                vec![choice],
                AbortGuard::new_empty(senders()),
                "chatcmpl-test".into(),
                "model".into(),
                1,
                false,
                Some("qwen3_coder".into()),
                None,
                Some(vec![tool.clone()]),
                true,
                None,
                false,
                false,
                Vec::new(),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            let value = body_json(response).await;
            let choice = &value["choices"][0];
            let message = &choice["message"];
            if text == call {
                let calls = message["tool_calls"].as_array().unwrap();
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0]["function"]["name"], "weather");
                let arguments = calls[0]["function"]["arguments"].as_str().unwrap();
                assert_eq!(
                    serde_json::from_str::<Value>(arguments).unwrap(),
                    json!({"city": "Paris"})
                );
            } else {
                assert_eq!(message["content"], "Paris");
                assert!(message["tool_calls"].is_null());
            }
            assert_eq!(choice["finish_reason"], expected, "native finish: {finish}");
        }
    }

    #[tokio::test]
    async fn unary_chat_separates_reasoning_content_with_parser_configured() {
        let (choice, tx) = chat_submitted(0, "r0");
        tx.send(chunk(
            "r0",
            "<think>because Paris is famous</think>Paris",
            true,
        ))
        .await
        .unwrap();

        let response = unary_chat(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            None,
            Some("deepseek-r1".into()),
            None,
            true,
            None,
            false,
            false,
            Vec::new(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            value["choices"][0]["message"]["reasoning_content"],
            "because Paris is famous"
        );
        assert_eq!(value["choices"][0]["message"]["content"], "Paris");
        assert!(value["choices"][0]["message"]["reasoning_content"].is_string());
    }

    async fn reasoning_delivery_response(extra: Value, parts: &[&str]) -> Vec<Value> {
        let (senders, mock) = mock_scheduler();
        let state = Arc::new(AppState {
            senders,
            response_buf: 16,
            server_args: Arc::new(ServerArgs {
                served_model_name: "model".into(),
                reasoning_parser: Some("qwen3".into()),
                tool_call_parser: Some("qwen3_coder".into()),
                ..Default::default()
            }),
            chat_formatter: Some(vision_formatter()),
            mistral5: false,
            tokenizer: None,
            response_activity: Default::default(),
        });
        let mut body = json!({
            "model": "model", "reasoning_effort": "high",
            "messages": [{"role": "user", "content": "hi"}],
        });
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let streaming = body["stream"] == true;
        let thinking = body["reasoning_effort"] != "none";
        let task = tokio::spawn(post_json(
            routes().with_state(state),
            "/v1/chat/completions",
            body,
        ));
        let (rid, sink, generation) = tokio::time::timeout(RECV_TIMEOUT, take_generate(&mock))
            .await
            .expect("route submits generation");
        assert_eq!(generation.require_reasoning, thinking);
        for (index, part) in parts.iter().enumerate() {
            sink.try_send(chunk(rid.as_str(), part, index + 1 == parts.len()))
                .unwrap();
        }
        let response = task.await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        if !streaming {
            return vec![body_json(response).await];
        }
        let bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let sse = std::str::from_utf8(&bytes).unwrap();
        assert!(sse.ends_with("data: [DONE]\n\n"), "{sse}");
        sse.lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|data| *data != "[DONE]")
            .map(|data| serde_json::from_str(data).unwrap())
            .collect()
    }

    #[tokio::test]
    async fn chat_reasoning_delivery_stream_switches() {
        let parts = ["<thi", "nk>Al", "pha", "</th", "ink>", "An", "swer"];
        for (flags, reasoning, content) in [
            (
                json!({"stream": true}),
                vec!["Al", "pha"],
                vec!["An", "swer"],
            ),
            (
                json!({"stream": true, "stream_reasoning": false}),
                vec!["Alpha"],
                vec!["An", "swer"],
            ),
            (
                json!({"stream": true, "separate_reasoning": false, "stream_reasoning": false}),
                vec![],
                parts.to_vec(),
            ),
        ] {
            let frames = reasoning_delivery_response(flags.clone(), &parts).await;
            let text_frames = frames
                .iter()
                .skip(1)
                .filter(|frame| {
                    let delta = &frame["choices"][0]["delta"];
                    delta["reasoning_content"].is_string() || delta["content"].is_string()
                })
                .collect::<Vec<_>>();
            assert_eq!(
                text_frames.len(),
                reasoning.len() + content.len(),
                "{flags}: {frames:?}"
            );
            if flags["stream_reasoning"] == false {
                assert_eq!(frames.len(), text_frames.len() + 1, "{flags}: {frames:?}");
            }
            let expected = reasoning
                .into_iter()
                .map(|text| ("reasoning_content", text))
                .chain(content.into_iter().map(|text| ("content", text)));
            for (frame, (key, expected)) in text_frames.into_iter().zip(expected) {
                let delta = &frame["choices"][0]["delta"];
                assert_eq!(delta[key], expected, "{frame}");
            }
            assert_eq!(
                frames.last().unwrap()["choices"][0]["finish_reason"],
                "stop"
            );
        }
    }

    #[tokio::test]
    async fn chat_reasoning_delivery_keeps_qwen_examples_out_of_tool_parser() {
        let call = "<tool_call>\n<function=ping>\n</function>\n</tool_call>";
        for (effort, actual_call) in [("high", false), ("high", true), ("none", true)] {
            for streaming in [false, true] {
                let frames = reasoning_delivery_response(json!({
                    "stream": streaming, "separate_reasoning": false,
                    "reasoning_effort": effort,
                    "tools": [{"type":"function", "function":{"name":"ping", "parameters":{"type":"object", "properties":{}}}}],
                }), &[
                    "<thi", "nk>Example `", call, "`.", "</th", "ink>",
                    if actual_call { call } else { "Answer" },
                ]).await;
                let choices = frames.iter().filter_map(|frame| frame["choices"].get(0));
                let mut content = String::new();
                let mut names = Vec::new();
                for choice in choices {
                    let payload = &choice[if streaming { "delta" } else { "message" }];
                    assert!(payload["reasoning_content"].is_null(), "{choice}");
                    if let Some(fragment) = payload["content"].as_str() {
                        content.push_str(fragment);
                    }
                    if let Some(calls) = payload["tool_calls"].as_array() {
                        names.extend(
                            calls
                                .iter()
                                .filter_map(|call| call["function"]["name"].as_str()),
                        );
                    }
                }
                let answer = if actual_call { "" } else { "Answer" };
                assert_eq!(
                    content,
                    format!("<think>Example `{call}`.</think>{answer}"),
                    "{effort}, stream={streaming}: {frames:?}"
                );
                assert_eq!(names, if actual_call { vec!["ping"] } else { vec![] });
                assert_eq!(
                    frames.last().unwrap()["choices"][0]["finish_reason"],
                    if actual_call { "tool_calls" } else { "stop" }
                );
            }
        }
    }

    #[tokio::test]
    async fn streaming_chat_separates_reasoning_into_own_deltas() {
        let (choice, tx) = chat_submitted(0, "r0");
        // Force mode starts in reasoning, so the opener is stripped and the first
        // reasoning fragment streams immediately.
        tx.send(chunk("r0", "<think>be", false)).await.unwrap();
        tx.send(chunk("r0", "cause</think>Par", false))
            .await
            .unwrap();
        tx.send(chunk("r0", "is", true)).await.unwrap();

        let stream = chat_event_stream(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            true,
            false,
            None,
            Some("deepseek-r1".into()),
            None,
            None,
            false,
            true,
            None,
            None,
            false,
        );
        futures::pin_mut!(stream);
        let frames: Vec<String> = stream.collect().await;
        let role: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
        let first_reasoning: serde_json::Value = serde_json::from_str(&frames[1]).unwrap();
        let second_reasoning: serde_json::Value = serde_json::from_str(&frames[2]).unwrap();
        let content: serde_json::Value = serde_json::from_str(&frames[3]).unwrap();
        let terminal: serde_json::Value = serde_json::from_str(&frames[4]).unwrap();
        assert_eq!(role["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(
            first_reasoning["choices"][0]["delta"]["reasoning_content"],
            "be"
        );
        assert!(first_reasoning["choices"][0]["delta"]["content"].is_null());
        assert_eq!(
            second_reasoning["choices"][0]["delta"]["reasoning_content"],
            "cause"
        );
        assert_eq!(content["choices"][0]["delta"]["content"], "Par");
        assert!(content["choices"][0]["delta"]["reasoning_content"].is_null());
        assert_eq!(terminal["choices"][0]["delta"]["content"], "is");
        assert_eq!(terminal["choices"][0]["finish_reason"], "stop");
        assert_eq!(frames.len(), 7);
    }

    #[tokio::test]
    async fn streaming_chat_emits_role_deltas_usage_and_done() {
        let (choice, tx) = chat_submitted(0, "r0");
        // The counters ride BOTH frames and are cumulative for the request, so a
        // reader that added them per frame would report 3 cached / 4 reasoning here
        // instead of 3 / 3. The hit only appears on the terminal frame, so a reader
        // that latched the first value it saw reports no details at all.
        tx.send(chunk_counted("r0", "Par", false, 0, 1))
            .await
            .unwrap();
        tx.send(chunk_counted("r0", "is", true, 3, 3))
            .await
            .unwrap();

        let stream = chat_event_stream(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            true,
            false,
            None,
            None,
            None,
            None,
            false,
            true,
            None,
            None,
            true,
        );
        futures::pin_mut!(stream);
        let frames: Vec<String> = stream.collect().await;
        assert_eq!(frames.len(), 5);
        let role: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
        let delta: serde_json::Value = serde_json::from_str(&frames[1]).unwrap();
        let terminal: serde_json::Value = serde_json::from_str(&frames[2]).unwrap();
        let usage: serde_json::Value = serde_json::from_str(&frames[3]).unwrap();
        assert_eq!(role["choices"][0]["delta"]["role"], "assistant");
        assert!(role["choices"][0]["delta"]["reasoning_content"].is_null());
        assert_eq!(delta["choices"][0]["delta"]["content"], "Par");
        assert!(delta["choices"][0]["delta"]["reasoning_content"].is_null());
        assert_eq!(terminal["choices"][0]["delta"]["content"], "is");
        assert!(terminal["choices"][0]["delta"]["reasoning_content"].is_null());
        assert_eq!(terminal["choices"][0]["finish_reason"], "stop");
        assert_eq!(usage["usage"]["completion_tokens"], 2);
        // The usage chunk is terminal-only: no frame before it carried any usage.
        assert!(role["usage"].is_null() && delta["usage"].is_null() && terminal["usage"].is_null());
        assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
        assert_eq!(
            usage["usage"]["completion_tokens_details"]["reasoning_tokens"], 3,
            "the terminal frame's cumulative count, not 1 + 3"
        );
        assert_eq!(usage["usage"]["reasoning_tokens"], 3);
        assert_eq!(frames[4], "[DONE]");
    }

    /// `n=2`, and the SECOND choice streams first with a different cache hit: the
    /// prompt is still reported from choice 0 — the canonical choice is fixed before
    /// the first frame arrives — while each choice's own trace counts once.
    #[tokio::test]
    async fn streaming_usage_reports_the_canonical_choice_whatever_the_arrival_order() {
        let (choice0, tx0) = chat_submitted(0, "r0");
        let (choice1, tx1) = chat_submitted(1, "r1");

        let stream = chat_event_stream(
            vec![choice0, choice1],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            true,
            false,
            None,
            None,
            None,
            None,
            false,
            true,
            None,
            None,
            true,
        );
        futures::pin_mut!(stream);
        // The two role frames, then choice 1's content is sent AND consumed while
        // choice 0 has nothing queued at all: the reversal is real arrival order, not
        // two messages sitting in a channel up front.
        for _ in 0..2 {
            assert!(stream.next().await.is_some(), "one role frame per choice");
        }
        tx1.send(chunk_counted("r1", "Berlin", true, 8, 2))
            .await
            .unwrap();
        let early = stream.next().await.expect("choice 1 streams first");
        assert!(early.contains("Berlin"), "{early}");
        tx0.send(chunk_counted("r0", "Paris", true, 3, 1))
            .await
            .unwrap();
        let frames: Vec<String> = stream.collect().await;

        let usage: serde_json::Value = serde_json::from_str(&frames[frames.len() - 2]).unwrap();
        assert_eq!(
            usage["usage"]["prompt_tokens_details"]["cached_tokens"], 3,
            "choice 0 speaks for the prompt although choice 1 (hit 8) finished first"
        );
        assert_eq!(usage["usage"]["completion_tokens"], 2);
        assert_eq!(
            usage["usage"]["completion_tokens_details"]["reasoning_tokens"],
            3
        );
    }

    /// An abort that carries a status code ends the turn with an error frame, but the
    /// step it reported still billed what it produced: the counters fold before the
    /// abort branch, so the requested final usage is the terminal one (2 deltas, cache
    /// hit 3, trace 2), not the values of the last normal frame.
    #[tokio::test]
    async fn streaming_usage_counts_an_aborted_final_step() {
        let (choice, tx) = chat_submitted(0, "r0");
        tx.send(chunk_counted("r0", "Par", false, 1, 1))
            .await
            .unwrap();
        tx.send(ResponseItem::Done(ChunkEvent {
            rid: "r0".into(),
            text: "is".into(),
            token_ids: vec![1],
            prompt_tokens: 5,
            completion_tokens: 1,
            cached_tokens: 3,
            reasoning_tokens: 2,
            finish_reason: Some(
                serde_json::from_value(serde_json::json!({
                    "type": "abort",
                    "status_code": 504,
                    "message": "timed out",
                }))
                .unwrap(),
            ),
            ..Default::default()
        }))
        .await
        .unwrap();

        let stream = chat_event_stream(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            true,
            false,
            None,
            None,
            None,
            None,
            false,
            true,
            None,
            None,
            true,
        );
        futures::pin_mut!(stream);
        let frames: Vec<String> = stream.collect().await;
        let error: serde_json::Value = serde_json::from_str(&frames[2]).unwrap();
        let usage: serde_json::Value = serde_json::from_str(&frames[3]).unwrap();
        // The error frame stands, and it carries no content of its own.
        assert_eq!(error["error"]["code"], 504, "{error}");
        assert!(error.get("choices").is_none());
        assert_eq!(usage["usage"]["completion_tokens"], 2, "both steps counted");
        assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
        assert_eq!(
            usage["usage"]["completion_tokens_details"]["reasoning_tokens"],
            2
        );
        assert_eq!(usage["usage"]["reasoning_tokens"], 2);
        assert_eq!(frames[4], "[DONE]");
    }

    /// `continuous_usage_stats` is the request's own choice and does not depend on a
    /// terminal usage frame: the content deltas carry that choice's cumulative
    /// snapshot, the role delta carries none — and neither does a bare finish frame,
    /// whose delta holds no text, reasoning, call fragment or logprobs at all.
    #[tokio::test]
    async fn streaming_continuous_usage_snapshots_deltas_without_a_final_frame() {
        let (choice, tx) = chat_submitted(0, "r0");
        tx.send(chunk_counted("r0", "Par", false, 3, 1))
            .await
            .unwrap();
        tx.send(chunk_counted("r0", "is", false, 3, 3))
            .await
            .unwrap();
        // Terminal, empty: the text is already out, so this step ships a finish only.
        tx.send(chunk_counted("r0", "", true, 3, 3)).await.unwrap();

        let stream = chat_event_stream(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            false, // no terminal usage frame
            true,  // …but continuous snapshots were asked for
            None,
            None,
            None,
            None,
            false,
            true,
            None,
            None,
            true,
        );
        futures::pin_mut!(stream);
        let frames: Vec<String> = stream.collect().await;
        assert_eq!(frames.len(), 5, "{frames:?}"); // role, two deltas, finish, [DONE]
        let role: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
        let first: serde_json::Value = serde_json::from_str(&frames[1]).unwrap();
        let second: serde_json::Value = serde_json::from_str(&frames[2]).unwrap();
        let finish: serde_json::Value = serde_json::from_str(&frames[3]).unwrap();
        assert_eq!(role["choices"][0]["delta"]["role"], "assistant");
        assert!(role["usage"].is_null(), "the role frame precedes any usage");
        assert_eq!(first["usage"]["completion_tokens"], 1);
        assert_eq!(first["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
        assert_eq!(
            first["usage"]["completion_tokens_details"]["reasoning_tokens"],
            1
        );
        assert_eq!(first["usage"]["reasoning_tokens"], 1);
        // Cumulative per choice, not per frame: the trace grew to 3, it did not add up.
        assert_eq!(second["usage"]["completion_tokens"], 2);
        assert_eq!(
            second["usage"]["completion_tokens_details"]["reasoning_tokens"],
            3
        );
        assert_eq!(second["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
        // A finish-only frame has no payload, so Python sends no snapshot on it.
        assert_eq!(finish["choices"][0]["finish_reason"], "stop");
        assert!(finish["choices"][0]["delta"]["content"].is_null());
        assert!(finish["usage"].is_null(), "no usage on a bare finish frame");
        assert_eq!(frames[4], "[DONE]");
    }

    /// A 503 abort on choice 0 ends the whole turn: the sibling that starts
    /// producing only AFTER the error is neither emitted nor billed, the stream does
    /// not wait for it, the requested usage frame and `[DONE]` still arrive, and the
    /// unfinished sibling is cancelled through the guard.
    #[tokio::test]
    async fn streaming_abort_ends_the_turn_without_billing_a_sibling() {
        let (abort_tx, abort_rx) = flume::unbounded();
        let senders = Senders {
            tok_manager_tx: flume::unbounded().0,
            abort_tx,
            tokenizer_tx: flume::unbounded().0,
            detokenizer_tx: vec![],
        };
        // As the handler does: every submitted rid is armed, and stays armed until it
        // reaches a terminal frame.
        let mut guard = AbortGuard::new(senders, "r0".into());
        guard.arm("r1".into());
        let (choice0, tx0) = chat_submitted(0, "r0");
        let (choice1, tx1) = chat_submitted(1, "r1");
        tx0.send(ResponseItem::Done(ChunkEvent {
            rid: "r0".into(),
            text: "Par".into(),
            token_ids: vec![1],
            prompt_tokens: 5,
            completion_tokens: 1,
            cached_tokens: 3,
            reasoning_tokens: 2,
            finish_reason: Some(
                serde_json::from_value(serde_json::json!({
                    "type": "abort",
                    "status_code": 503,
                    "message": "timed out",
                }))
                .unwrap(),
            ),
            ..Default::default()
        }))
        .await
        .unwrap();

        let stream = chat_event_stream(
            vec![choice0, choice1],
            guard,
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            true,
            false,
            None,
            None,
            None,
            None,
            false,
            true,
            None,
            None,
            true,
        );
        futures::pin_mut!(stream);
        for _ in 0..2 {
            assert!(stream.next().await.is_some(), "one role frame per choice");
        }
        let error: serde_json::Value =
            serde_json::from_str(&stream.next().await.expect("the error frame")).unwrap();
        assert_eq!(error["error"]["code"], 503, "{error}");
        // The sibling starts only now, with the turn already over.
        tx1.send(chunk_counted("r1", "Berlin", true, 8, 4))
            .await
            .unwrap();

        let rest: Vec<String> = stream.collect().await;
        assert_eq!(
            rest.len(),
            2,
            "usage then DONE, never the sibling: {rest:?}"
        );
        let usage: serde_json::Value = serde_json::from_str(&rest[0]).unwrap();
        assert_eq!(
            usage["usage"]["completion_tokens"], 1,
            "the sibling is not billed"
        );
        assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
        assert_eq!(
            usage["usage"]["completion_tokens_details"]["reasoning_tokens"],
            2
        );
        assert_eq!(rest[1], "[DONE]");
        let abort = abort_rx.try_recv();
        assert!(
            matches!(&abort, Ok(AbortSource::Guard(rid)) if rid.as_str() == "r1"),
            "the unfinished sibling must be cancelled, not left generating: {abort:?}"
        );
        assert!(
            abort_rx.try_recv().is_err(),
            "exactly one abort: the finished choice was disarmed"
        );
    }

    /// A stream the producer aborts BEFORE any output reports no usage at all: the
    /// aggregate would otherwise be an assertion of zeros built from state that never
    /// saw a request, which `/v1/responses` would then fold in as measured counts. And
    /// an error ENDS the turn: measured counts survive once, no sibling is waited on
    /// or billed, and no content reaches a client that was just told it failed.
    #[tokio::test]
    async fn streaming_error_before_any_output_reports_no_usage() {
        let (choice, tx) = chat_submitted(0, "r0");
        drop(tx);

        let stream = chat_event_stream(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            true,
            false,
            None,
            None,
            None,
            None,
            false,
            true,
            None,
            None,
            true,
        );
        futures::pin_mut!(stream);
        let frames: Vec<String> = stream.collect().await;
        // role, the closed-channel error, DONE — and no usage frame claiming anything.
        assert_eq!(frames.len(), 3, "{frames:?}");
        let truncated: serde_json::Value = serde_json::from_str(&frames[1]).unwrap();
        assert_eq!(
            truncated["error"]["message"],
            "response truncated before completion"
        );

        // The same for an error item, and a sibling that speaks up afterwards: its
        // counters fold (what the turn really did is kept) while its text is not sent
        // to a client that has already been told the request failed.
        let (choice0, tx0) = chat_submitted(0, "r0");
        let (choice1, tx1) = chat_submitted(1, "r1");
        tx0.send(chunk_counted("r0", "Par", false, 3, 2))
            .await
            .unwrap();
        tx0.send(ResponseItem::Error(Error::Internal("backend died".into())))
            .await
            .unwrap();
        let stream = chat_event_stream(
            vec![choice0, choice1],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            true,
            false,
            None,
            None,
            None,
            None,
            false,
            true,
            None,
            None,
            true,
        );
        futures::pin_mut!(stream);
        for _ in 0..2 {
            assert!(stream.next().await.is_some(), "one role frame per choice");
        }
        // The failed choice's own content reached the client BEFORE the failure.
        let before: serde_json::Value =
            serde_json::from_str(&stream.next().await.expect("content frame")).unwrap();
        assert!(
            serde_json::to_string(&before).unwrap().contains("Par"),
            "pre-failure content still streams: {before}"
        );
        let error: serde_json::Value =
            serde_json::from_str(&stream.next().await.expect("the error frame")).unwrap();
        assert!(
            error["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains("backend died")),
            "the reported error is passed through: {error}"
        );
        // The sibling reports only now, after the turn has already failed, and stays
        // alive with a queued frame: the stream must still end at once, and that work
        // must not be billed. (With the sibling silent instead of queued the same
        // holds — the guidance stays at the ONE completion the failed choice produced.)
        tx1.send(chunk_counted("r1", "late", true, 8, 9))
            .await
            .unwrap();
        let rest = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            stream.collect::<Vec<String>>(),
        )
        .await
        .expect("the error ends the stream without waiting for the pending sibling");
        assert_eq!(rest.len(), 2, "usage then DONE: {rest:?}");
        assert!(
            !rest[0].contains("late"),
            "no content after the error: {}",
            rest[0]
        );
        let usage: serde_json::Value = serde_json::from_str(&rest[0]).unwrap();
        // The measured counts survive, once: the failed choice's own step, prompt and
        // hit, exactly as it reported them before the error.
        assert_eq!(usage["usage"]["completion_tokens"], 1, "one measured step");
        assert_eq!(usage["usage"]["prompt_tokens"], 5);
        assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
        assert_eq!(
            usage["usage"]["completion_tokens_details"]["reasoning_tokens"],
            2
        );
        assert_eq!(rest[1], "[DONE]");
    }

    /// A tokenless finish whose only payload is an EMPTY logprobs object is still not
    /// content, so no snapshot rides it; the real logprob flush before it does carry
    /// one.
    #[tokio::test]
    async fn streaming_continuous_usage_ignores_an_empty_logprobs_object() {
        let (choice, tx) = chat_submitted(0, "r0");
        tx.send(ResponseItem::Frame(ChunkEvent {
            rid: "r0".into(),
            text: "a".into(),
            token_ids: vec![1],
            prompt_tokens: 5,
            completion_tokens: 1,
            cached_tokens: 3,
            reasoning_tokens: 1,
            extras: Some(Box::new(ChunkExtras {
                out_lp_val: vec![-0.5],
                out_lp_idx: vec![7],
                ..Default::default()
            })),
            ..Default::default()
        }))
        .await
        .unwrap();
        // Terminal, tokenless, and no new logprob positions at all.
        tx.send(chunk_counted("r0", "", true, 3, 1)).await.unwrap();

        let stream = chat_event_stream(
            vec![choice],
            AbortGuard::new_empty(senders()),
            "chatcmpl-test".into(),
            "model".into(),
            1,
            true, // logprobs requested, so every frame carries a logprobs object
            false,
            true,
            None,
            None,
            None,
            None,
            false,
            true,
            None,
            None,
            true,
        );
        futures::pin_mut!(stream);
        let frames: Vec<String> = stream.collect().await;
        let content: serde_json::Value = serde_json::from_str(&frames[1]).unwrap();
        let finish: serde_json::Value = serde_json::from_str(&frames[2]).unwrap();
        assert_eq!(
            content["choices"][0]["logprobs"]["content"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            content["usage"]["completion_tokens"], 1,
            "a real flush snapshots"
        );
        assert_eq!(
            finish["choices"][0]["logprobs"]["content"],
            serde_json::json!([])
        );
        assert_eq!(finish["choices"][0]["finish_reason"], "stop");
        assert!(
            finish["usage"].is_null(),
            "an empty logprobs object is not payload"
        );
    }

    /// With a reasoning parser active, a step whose text the parser did not release
    /// still has REAL logprob positions, and they must not be dropped: they ride their
    /// own frame (here the terminal one, so it carries the finish reason too). Python
    /// flushes unattached positions at the end of the step for the same reason.
    #[tokio::test]
    async fn streaming_reasoning_parser_keeps_unattached_logprob_positions() {
        let step = |text: &str, token: i32, done: bool| {
            let output = ChunkEvent {
                rid: "r0".into(),
                text: text.into(),
                token_ids: vec![token],
                prompt_tokens: 5,
                completion_tokens: 1,
                cached_tokens: 3,
                reasoning_tokens: 2,
                extras: Some(Box::new(ChunkExtras {
                    out_lp_val: vec![-0.5],
                    out_lp_idx: vec![token],
                    ..Default::default()
                })),
                finish_reason: done.then(|| {
                    serde_json::from_value(serde_json::json!({"type": "stop", "matched": "x"}))
                        .unwrap()
                }),
                ..Default::default()
            };
            if done {
                ResponseItem::Done(output)
            } else {
                ResponseItem::Frame(output)
            }
        };
        for (live, positions, terminal, final_pos) in
            [(true, vec![1, 1], 2, 0), (false, vec![2], 1, 1)]
        {
            let (choice, tx) = chat_submitted(0, "r0");
            tx.send(step("a", 7, false)).await.unwrap();
            // Terminal step: one token, one logprob, and no text the parser would release.
            tx.send(step("", 8, true)).await.unwrap();

            let stream = chat_event_stream(
                vec![choice],
                AbortGuard::new_empty(senders()),
                "chatcmpl-test".into(),
                "model".into(),
                1,
                true, // logprobs requested
                false,
                false,
                None,
                super::ReasoningMode::from(Some("deepseek-r1".into()))
                    .with_chat_delivery(true, live, false),
                None,
                None,
                false,
                true,
                None,
                None,
                true,
            );
            futures::pin_mut!(stream);
            let frames: Vec<String> = stream.collect().await;
            let observed: Vec<usize> = frames
                .iter()
                .filter_map(|frame| serde_json::from_str::<serde_json::Value>(frame).ok())
                .filter_map(|frame| {
                    frame["choices"][0]["logprobs"]["content"]
                        .as_array()
                        .map(|tokens| tokens.len())
                })
                .collect();
            assert_eq!(
                observed, positions,
                "both steps reported, none swallowed: {frames:?}"
            );
            let terminal: serde_json::Value = serde_json::from_str(&frames[terminal]).unwrap();
            assert_eq!(terminal["choices"][0]["finish_reason"], "stop");
            assert_eq!(
                terminal["choices"][0]["logprobs"]["content"][final_pos]["token_id"],
                8
            );
            if !live {
                assert_eq!(terminal["choices"][0]["delta"]["reasoning_content"], "a");
                assert_eq!(
                    terminal["choices"][0]["logprobs"]["content"][0]["token_id"],
                    7
                );
            }
        }
    }

    // ------------------------------------------------------------------
    // `--default-chat-template-kwargs` bridge, exercised on the real
    // Penny profile template (configs/pennyroyal/templates/
    // froggeric-v22.5.jinja). The exact expected prompts are the byte
    // output of the Python chat-template path (HF transformers' Jinja
    // renderer, as driven by `tokenizer.apply_chat_template`); regenerate
    // them with `python scripts/froggeric_render_baseline.py` at the repo
    // root and diff before updating these constants.
    // ------------------------------------------------------------------

    /// The pinned launcher default (`configs/pennyroyal/reasoning-effort.sh`).
    fn penny_defaults() -> Map<String, Value> {
        serde_json::from_value(serde_json::json!({
            "enable_thinking": true,
            "preserve_thinking": true,
            "reasoning_effort": "medium",
        }))
        .unwrap()
    }

    /// The real profile template through the route's own loader (the same
    /// `--chat-template <file.jinja>` path a Penny launch takes). A unique
    /// config dir per call: the suite runs tests in parallel, so a shared
    /// path would let one test truncate another's `tokenizer_config.json`
    /// mid-load (observed as an EOF error under `--test-threads=4`).
    fn froggeric_formatter() -> super::super::ChatFormatter {
        let dir =
            std::env::temp_dir().join(format!("sglang-froggeric-render-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = dir.join("tokenizer_config.json");
        std::fs::write(&config, r#"{"chat_template": "unused"}"#).unwrap();
        let template = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../configs/pennyroyal/templates/froggeric-v22.5.jinja")
            .canonicalize()
            .unwrap();
        super::super::template::load_chat_formatter(config.to_str(), None, template.to_str())
            .unwrap()
    }

    /// What `chat_completions` does with one body: lift the raw
    /// `chat_template_kwargs`, parse the typed request, merge the kwargs,
    /// render.
    fn froggeric_render(body: Value, defaults: Option<&Map<String, Value>>) -> String {
        let mut body = body;
        let mut request_kwargs = match body
            .as_object_mut()
            .and_then(|fields| fields.remove("chat_template_kwargs"))
        {
            None | Some(Value::Null) => None,
            Some(Value::Object(kwargs)) => Some(kwargs),
            Some(_) => panic!("chat_template_kwargs must be an object"),
        };
        if let Some(fields) = body.as_object_mut() {
            apply_reasoning_overrides(fields, &mut request_kwargs).unwrap();
        }
        // Mirror the route: the raw wire `tools` array is the declaration
        // source; the typed list still drives everything else.
        let raw_tools = body.get("tools").cloned();
        let request: CreateChatCompletionRequest = serde_json::from_value(body).unwrap();
        let template_kwargs =
            resolve_chat_template_kwargs(&request, request_kwargs, defaults).unwrap();
        let messages = normalized_chat_messages(&request, true).unwrap();
        let formatter = froggeric_formatter();
        formatter
            .render(&TemplatedChatRequest {
                request: &request,
                template_kwargs: template_kwargs.into_iter().collect(),
                messages,
                tool_declarations: chat_template_tool_declarations(&request, raw_tools.as_ref()),
            })
            .unwrap()
    }

    /// A plain chat with no per-request kwargs renders with the pinned
    /// defaults (thinking on, medium effort → no effort instruction line).
    #[test]
    fn froggeric_plain_chat_uses_pinned_defaults() {
        let prompt = froggeric_render(
            serde_json::json!({
                "model": "test",
                "messages": [
                    {"role": "system", "content": "You are Penny."},
                    {"role": "user", "content": "Hello."}
                ]
            }),
            Some(&penny_defaults()),
        );
        assert_eq!(
            prompt,
            "<|im_start|>system
You are Penny.<|im_end|>
<|im_start|>user
Hello.<|im_end|>
<|im_start|>assistant
<think>
"
        );
    }

    /// The launcher tier raised (``PENNY_REASONING_EFFORT=xhigh`` rewrites the
    /// pinned default): a plain chat with those defaults must render the
    /// xhigh reasoning instruction — the server-side xhigh default reaches
    /// the template intact, not silently held at medium.
    #[test]
    fn froggeric_pinned_xhigh_default_renders_xhigh() {
        let mut defaults = penny_defaults();
        defaults.insert("reasoning_effort".to_string(), serde_json::json!("xhigh"));
        let prompt = froggeric_render(
            serde_json::json!({
                "model": "test",
                "messages": [
                    {"role": "system", "content": "You are Penny."},
                    {"role": "user", "content": "Hello."}
                ]
            }),
            Some(&defaults),
        );
        assert_eq!(
            prompt,
            "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\nYou are Penny.<|im_end|>\n<|im_start|>user\nHello.<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
    }

    /// Tool history with explicit overrides: the request's
    /// `chat_template_kwargs` beat the pinned defaults (xhigh effort,
    /// thinking from history dropped), while `enable_thinking` still
    /// comes from the defaults. Exact-text baseline comparison point for
    /// the Python tokenizer.
    #[test]
    fn froggeric_tool_history_with_explicit_overrides() {
        let prompt = froggeric_render(
            serde_json::json!({
                "model": "test",
                "messages": [
                    {"role": "system", "content": "Call tools when needed."},
                    {"role": "user", "content": "What is 2+2?"},
                    {
                        "role": "assistant",
                        "content": "The answer is 4.",
                        "reasoning_content": "Adding two small integers.",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "calculator",
                                "arguments": "{\"expression\": \"2+2\"}"
                            }
                        }]
                    },
                    {"role": "tool", "content": "4", "tool_call_id": "call_1"},
                    {"role": "user", "content": "thanks"}
                ],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "description": "Compute an arithmetic expression.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "expression": {
                                    "description": "The expression to evaluate",
                                    "type": "string"
                                }
                            },
                            "required": ["expression"]
                        }
                    }
                }],
                "chat_template_kwargs": {
                    "reasoning_effort": "xhigh",
                    "preserve_thinking": false
                }
            }),
            Some(&penny_defaults()),
        );
        assert_eq!(prompt, "<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.

# Tools

You have access to the following functions:

<tools>
{\"type\": \"function\", \"function\": {\"description\": \"Compute an arithmetic expression.\", \"name\": \"calculator\", \"parameters\": {\"type\": \"object\", \"properties\": {\"expression\": {\"description\": \"The expression to evaluate\", \"type\": \"string\"}}, \"required\": [\"expression\"]}, \"strict\": false}, \"defer_loading\": null}
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<think>
Brief explanation of tool call
</think>
<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- You can use the <think></think> block to plan your next tool call OR to synthesize data and formulate your final response to the user.
- ALL explanation and reasoning MUST be placed strictly inside the <think></think> block.
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags.
- If you choose to call a tool, you MUST output the <tool_call> block IMMEDIATELY after thinking, with NO conversational text before it.
- The <tool_call> and <function> tags MUST be at the very beginning of a new line, with NO spaces or indentation before them.
- To call multiple functions, output a separate, completely closed <tool_call></tool_call> block for EACH function. Do NOT nest <tool_call> blocks.
- If you have all necessary data, provide your final answer directly to the user without any tool call.
</IMPORTANT>

Call tools when needed.<|im_end|>
<|im_start|>user
What is 2+2?<|im_end|>
<|im_start|>assistant
The answer is 4.

<tool_call>
<function=calculator>
<parameter=expression>
2+2
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
4
</tool_response><|im_end|>
<|im_start|>user
thanks<|im_end|>
<|im_start|>assistant
<think>
");
    }

    /// An explicit top-level `reasoning_effort: "none"` normalizes to the
    /// false thinking toggles, which the pinned `enable_thinking: true`
    /// default must not undo; the trailer carries an empty think block.
    ///
    /// Two advertised tools and a named `tool_choice`: `_process_messages`
    /// passes the template ONLY the named tool's dump (the full list still
    /// drives sampling/validation). Same expected prompt as the single-tool
    /// case — the second tool must vanish from the rendered section.
    #[test]
    fn froggeric_named_tool_choice_advertises_only_the_named_tool() {
        let prompt = froggeric_render(
            serde_json::json!({
                "model": "test",
                "messages": [
                    {"role": "system", "content": "Call tools when needed."},
                    {"role": "user", "content": "What is 2+2?"},
                    {
                        "role": "assistant",
                        "content": "The answer is 4.",
                        "reasoning_content": "Adding two small integers.",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "calculator",
                                "arguments": "{\"expression\": \"2+2\"}"
                            }
                        }]
                    },
                    {"role": "tool", "content": "4", "tool_call_id": "call_1"},
                    {"role": "user", "content": "thanks"}
                ],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "description": "Compute an arithmetic expression.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "expression": {
                                    "description": "The expression to evaluate",
                                    "type": "string"
                                }
                            },
                            "required": ["expression"]
                        }
                    }
                }, {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Fetch current weather for a city.",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"]
                        }
                    }
                }],
                "tool_choice": {"type": "function", "function": {"name": "calculator"}},
                "chat_template_kwargs": {
                    "reasoning_effort": "xhigh",
                    "preserve_thinking": false
                }
            }),
            Some(&penny_defaults()),
        );
        assert_eq!(
            prompt,
            "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"description\": \"Compute an arithmetic expression.\", \"name\": \"calculator\", \"parameters\": {\"type\": \"object\", \"properties\": {\"expression\": {\"description\": \"The expression to evaluate\", \"type\": \"string\"}}, \"required\": [\"expression\"]}, \"strict\": false}, \"defer_loading\": null}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<think>\nBrief explanation of tool call\n</think>\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- You can use the <think></think> block to plan your next tool call OR to synthesize data and formulate your final response to the user.\n- ALL explanation and reasoning MUST be placed strictly inside the <think></think> block.\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags.\n- If you choose to call a tool, you MUST output the <tool_call> block IMMEDIATELY after thinking, with NO conversational text before it.\n- The <tool_call> and <function> tags MUST be at the very beginning of a new line, with NO spaces or indentation before them.\n- To call multiple functions, output a separate, completely closed <tool_call></tool_call> block for EACH function. Do NOT nest <tool_call> blocks.\n- If you have all necessary data, provide your final answer directly to the user without any tool call.\n</IMPORTANT>\n\nCall tools when needed.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\nThe answer is 4.\n\n<tool_call>\n<function=calculator>\n<parameter=expression>\n2+2\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n4\n</tool_response><|im_end|>\n<|im_start|>user\nthanks<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        assert!(prompt.contains("calculator") && !prompt.contains("get_weather"));
    }

    /// A fine-grained numeric effort (the `ReasoningEffortType` float arm)
    /// reaches the template verbatim: lifted before the typed parse (the
    /// Dynamo enum cannot hold it), then carried through the kwargs merge.
    #[test]
    fn froggeric_numeric_effort_reaches_template() {
        let prompt = froggeric_render(
            serde_json::json!({
                "model": "test",
                "messages": [
                    {"role": "system", "content": "You are Penny."},
                    {"role": "user", "content": "Hello."}
                ],
                "reasoning_effort": 0.5
            }),
            Some(&penny_defaults()),
        );
        assert_eq!(
            prompt,
            "<|im_start|>system\nYou are Penny.<|im_end|>\n<|im_start|>user\nHello.<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
    }

    /// The whole lift -> typed-parse -> resolve chain for numeric efforts:
    /// the typed field stays unset (no enum 400), the value lands in the
    /// template kwargs, thinking arms, and a kwargs effort still wins.
    #[test]
    fn numeric_effort_survives_the_typed_parse_into_kwargs() {
        for (wire, expected) in [
            (serde_json::json!(0.5), serde_json::json!(0.5)),
            (serde_json::json!("0.5"), serde_json::json!(0.5)),
            (serde_json::json!(0), serde_json::json!(0.0)),
            (serde_json::json!(0.99), serde_json::json!(0.99)),
        ] {
            let mut body = serde_json::json!({
                "model": "test",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": wire
            });
            let mut kwargs = None;
            apply_reasoning_overrides(body.as_object_mut().unwrap(), &mut kwargs).unwrap();
            let request: CreateChatCompletionRequest =
                serde_json::from_value(body.clone()).unwrap();
            assert_eq!(
                request.reasoning_effort, None,
                "{wire} must not reach the enum"
            );
            let merged =
                resolve_chat_template_kwargs(&request, kwargs, Some(&penny_defaults())).unwrap();
            assert_eq!(merged.get("reasoning_effort"), Some(&expected));
            assert_eq!(merged.get("thinking"), Some(&serde_json::json!(true)));
        }
        // Explicit kwargs effort wins over the lifted field value (Python pops
        // the kwargs copy over the field).
        let mut body = serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": 0.5,
            "chat_template_kwargs": {"reasoning_effort": "high"}
        });
        let mut kwargs = body
            .as_object_mut()
            .and_then(|fields| fields.remove("chat_template_kwargs"))
            .and_then(|value| value.as_object().cloned());
        apply_reasoning_overrides(body.as_object_mut().unwrap(), &mut kwargs).unwrap();
        let request: CreateChatCompletionRequest = serde_json::from_value(body).unwrap();
        // The lifted field left the body before the parse, so the typed enum
        // stays unset; the kwargs effort — the one Python assigns to the
        // field — carries into the context regardless.
        assert_eq!(request.reasoning_effort, None);
        let merged =
            resolve_chat_template_kwargs(&request, kwargs, Some(&penny_defaults())).unwrap();
        assert_eq!(
            merged.get("reasoning_effort"),
            Some(&serde_json::json!("high"))
        );
        // A boolean effort stays for the typed parse, which rejects it (both
        // sides 400, as Python's before-validator does).
        let mut body = serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": true
        });
        let mut kwargs = None;
        apply_reasoning_overrides(body.as_object_mut().unwrap(), &mut kwargs).unwrap();
        assert!(serde_json::from_value::<CreateChatCompletionRequest>(body).is_err());
    }

    #[test]
    fn froggeric_explicit_effort_none_disables_thinking() {
        let prompt = froggeric_render(
            serde_json::json!({
                "model": "test",
                "messages": [{"role": "user", "content": "Hello."}],
                "reasoning_effort": "none"
            }),
            Some(&penny_defaults()),
        );
        assert_eq!(
            prompt,
            "<|im_start|>user
Hello.<|im_end|>
<|im_start|>assistant
<think>

</think>

"
        );
    }

    /// `xhigh` (and `max`) survive the Dynamo request type: the locked
    /// `dynamo-protocols` parses and re-serializes them lowercased — no
    /// drop, no reject, no silent fall-back to `medium`.
    #[test]
    fn resolved_kwargs_keep_xhigh_effort_verbatim() {
        let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "xhigh"
        }))
        .unwrap();
        let merged = resolve_chat_template_kwargs(&request, None, Some(&penny_defaults())).unwrap();
        assert_eq!(
            merged.get("reasoning_effort"),
            Some(&serde_json::json!("xhigh"))
        );
        // An explicit effort sets the thinking toggles; unrelated defaults
        // still fill the gaps.
        assert_eq!(merged.get("thinking"), Some(&serde_json::json!(true)));
        assert_eq!(
            merged.get("enable_thinking"),
            Some(&serde_json::json!(true))
        );
        assert_eq!(
            merged.get("preserve_thinking"),
            Some(&serde_json::json!(true))
        );
    }

    /// The full precedence chain against the pinned defaults.
    #[test]
    fn resolved_kwargs_follow_python_precedence() {
        let defaults = penny_defaults();
        let base = serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}]
        });

        // No request input at all → defaults verbatim (the pinned medium).
        let request: CreateChatCompletionRequest = serde_json::from_value(base.clone()).unwrap();
        let merged = resolve_chat_template_kwargs(&request, None, Some(&defaults)).unwrap();
        assert_eq!(merged, defaults);

        // A request kwarg overrides its default key-for-key.
        let request: CreateChatCompletionRequest = serde_json::from_value(base.clone()).unwrap();
        let kwargs: Map<String, Value> =
            serde_json::from_value(serde_json::json!({"preserve_thinking": false})).unwrap();
        let merged = resolve_chat_template_kwargs(&request, Some(kwargs), Some(&defaults)).unwrap();
        assert_eq!(
            merged.get("preserve_thinking"),
            Some(&serde_json::json!(false))
        );
        assert_eq!(
            merged.get("enable_thinking"),
            Some(&serde_json::json!(true))
        );

        // `reasoning_effort` in the kwargs wins over the explicit field
        // (`_convert_to_internal_request` pops it first).
        let mut with_effort_field = base.clone();
        with_effort_field
            .as_object_mut()
            .unwrap()
            .insert("reasoning_effort".into(), serde_json::json!("low"));
        let request: CreateChatCompletionRequest =
            serde_json::from_value(with_effort_field).unwrap();
        let kwargs: Map<String, Value> =
            serde_json::from_value(serde_json::json!({"reasoning_effort": "high"})).unwrap();
        let merged = resolve_chat_template_kwargs(&request, Some(kwargs), Some(&defaults)).unwrap();
        assert_eq!(
            merged.get("reasoning_effort"),
            Some(&serde_json::json!("high"))
        );

        // An explicit field beats the default effort (request-first), and
        // sets the thinking toggles.
        let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "minimal"
        }))
        .unwrap();
        let merged = resolve_chat_template_kwargs(&request, None, Some(&defaults)).unwrap();
        assert_eq!(
            merged.get("reasoning_effort"),
            Some(&serde_json::json!("minimal"))
        );
        assert_eq!(
            merged.get("enable_thinking"),
            Some(&serde_json::json!(true))
        );

        // A JSON-null effort is "not set" → the default fills it.
        let request: CreateChatCompletionRequest = serde_json::from_value(base.clone()).unwrap();
        let kwargs: Map<String, Value> =
            serde_json::from_value(serde_json::json!({"reasoning_effort": null})).unwrap();
        let merged = resolve_chat_template_kwargs(&request, Some(kwargs), Some(&defaults)).unwrap();
        assert_eq!(
            merged.get("reasoning_effort"),
            Some(&serde_json::json!("medium"))
        );

        // A lone bool toggle mirrors to its sibling key and the default
        // cannot override the mirrored value.
        let request: CreateChatCompletionRequest = serde_json::from_value(base.clone()).unwrap();
        let kwargs: Map<String, Value> =
            serde_json::from_value(serde_json::json!({"thinking": false})).unwrap();
        let merged = resolve_chat_template_kwargs(&request, Some(kwargs), Some(&defaults)).unwrap();
        assert_eq!(merged.get("thinking"), Some(&serde_json::json!(false)));
        assert_eq!(
            merged.get("enable_thinking"),
            Some(&serde_json::json!(false))
        );

        // Normalization never overwrites a toggle the request chose: effort
        // "none" leaves an explicit enable_thinking=true in place (the
        // template's own effort gate still turns thinking off).
        let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": true}
        }))
        .unwrap();
        let kwargs: Map<String, Value> =
            serde_json::from_value(serde_json::json!({"enable_thinking": true})).unwrap();
        let merged = resolve_chat_template_kwargs(&request, Some(kwargs), Some(&defaults)).unwrap();
        assert_eq!(
            merged.get("enable_thinking"),
            Some(&serde_json::json!(true))
        );
        assert_eq!(merged.get("thinking"), Some(&serde_json::json!(false)));
        assert_eq!(
            merged.get("reasoning_effort"),
            Some(&serde_json::json!("none"))
        );
    }

    /// Without a server default (no `--default-chat-template-kwargs`) the
    /// request kwargs pass through untouched apart from the effort
    /// normalization the Python request type itself applies.
    #[test]
    fn resolved_kwargs_without_server_defaults() {
        let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "xhigh"
        }))
        .unwrap();
        let kwargs: Map<String, Value> =
            serde_json::from_value(serde_json::json!({"tool_call_format": "json"})).unwrap();
        let merged = resolve_chat_template_kwargs(&request, Some(kwargs), None).unwrap();
        assert_eq!(
            merged.get("tool_call_format"),
            Some(&serde_json::json!("json"))
        );
        assert_eq!(
            merged.get("reasoning_effort"),
            Some(&serde_json::json!("xhigh"))
        );
        assert_eq!(merged.get("thinking"), Some(&serde_json::json!(true)));
    }

    /// A `reasoning` dict drives the effort/toggles exactly like
    /// `protocol.normalize_reasoning_inputs` before the typed parse.
    #[test]
    fn reasoning_dict_matches_python_before_parse() {
        let apply = |body: Value| {
            let mut body = body;
            let mut kwargs = body
                .as_object_mut()
                .and_then(|fields| fields.remove("chat_template_kwargs"))
                .and_then(|value| value.as_object().cloned());
            let outcome = apply_reasoning_overrides(body.as_object_mut().unwrap(), &mut kwargs);
            let effort = body
                .as_object_mut()
                .and_then(|fields| fields.remove("reasoning_effort"));
            (outcome, effort, kwargs)
        };
        // Nested effort overrides the top-level field; nested "none" beats a
        // sibling "xhigh" and disables thinking (review 1 point 3).
        let (outcome, effort, kwargs) = apply(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "xhigh",
            "reasoning": {"effort": "none"}
        }));
        assert!(outcome.is_ok());
        assert_eq!(effort, Some(serde_json::json!("none")));
        assert_eq!(
            kwargs.unwrap().get("thinking"),
            Some(&serde_json::json!(false))
        );
        // An alias key and a numeric-string effort coerce like Python
        // (`float(effort)`) and then lift: the fine-grained value leaves the
        // body for the template kwargs (the typed enum cannot hold it, and
        // Python carries floats to the template), with thinking armed.
        let (outcome, effort, kwargs) = apply(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning": {"reasoning_effort": "0.5"}
        }));
        assert!(outcome.is_ok());
        assert_eq!(effort, None);
        let kwargs = kwargs.unwrap();
        assert_eq!(
            kwargs.get("reasoning_effort"),
            Some(&serde_json::json!(0.5))
        );
        assert_eq!(kwargs.get("thinking"), Some(&serde_json::json!(true)));
        // Out of the `[0.0, 0.99]` range (pydantic `confloat`) rejects.
        let (outcome, _, _) = apply(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": 1.5
        }));
        assert!(outcome.unwrap_err().contains("[0.0, 0.99]"));
        // No effort anywhere, but `enabled` (string coercion) arms thinking.
        let (outcome, effort, kwargs) = apply(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning": {"enabled": "yes"}
        }));
        assert!(outcome.is_ok());
        assert_eq!(effort, None);
        assert_eq!(
            kwargs.unwrap().get("enable_thinking"),
            Some(&serde_json::json!(true))
        );
        // A request-supplied toggle keeps precedence over the derived one
        // (`ctk.setdefault` in Python).
        let (outcome, _, kwargs) = apply(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning": {"effort": "none"},
            "chat_template_kwargs": {"thinking": true}
        }));
        assert!(outcome.is_ok());
        assert_eq!(
            kwargs.unwrap().get("thinking"),
            Some(&serde_json::json!(true))
        );
        // Non-dict `reasoning` is ignored; a present-but-unknown effort is
        // the Python ValueError.
        let (outcome, _, _) = apply(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning": "xhigh"
        }));
        assert!(outcome.is_ok());
        let (outcome, _, _) = apply(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning": {"effort": "sideways"}
        }));
        assert!(outcome.unwrap_err().contains("invalid reasoning effort"));
    }

    /// A renderer-owned key in either side of the merge is a 400 naming it —
    /// never a silent override of the real history or tool schemas.
    #[test]
    fn renderer_owned_kwargs_are_rejected() {
        let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        for key in [
            "messages",
            "tools",
            "chat_template",
            "add_generation_prompt",
        ] {
            let kwargs: Map<String, Value> =
                serde_json::from_value(serde_json::json!({ (key): [] })).unwrap();
            let error = resolve_chat_template_kwargs(&request, Some(kwargs), None)
                .unwrap_err()
                .to_string();
            assert!(error.contains(key) && error.contains("reserved"), "{error}");
        }
        // A pinned default smuggling one in is refused too (the launch config,
        // not the caller, gets the 400).
        let mut defaults = penny_defaults();
        defaults.insert("messages".to_string(), serde_json::json!([]));
        let error = resolve_chat_template_kwargs(&request, None, Some(&defaults))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("messages") && error.contains("reserved"),
            "{error}"
        );
    }

    /// Python's strict `normalize_assistant_tool_call_arguments`: a string
    /// holding a JSON object is replaced by that object (so the template
    /// renders per-key parameter elements like the Python serving path),
    /// invalid JSON and a parsed non-object are 400s, and a non-string value
    /// passes through untouched.
    #[test]
    fn assistant_history_tool_call_arguments_are_normalized_or_rejected() {
        let history = |arguments: Value| {
            let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "model": "test",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "calc", "arguments": arguments}
                    }]}
                ]
            }))
            .unwrap();
            normalized_chat_messages(&request, true)
        };
        let arguments_of =
            |normalized: Value| normalized[1]["tool_calls"][0]["function"]["arguments"].clone();
        assert_eq!(
            arguments_of(history(serde_json::json!("{\"a\": 1}")).unwrap()),
            serde_json::json!({"a": 1})
        );
        assert!(
            history(serde_json::json!("[1, 2]"))
                .unwrap_err()
                .contains("JSON object")
        );
        assert!(
            history(serde_json::json!("nope"))
                .unwrap_err()
                .contains("valid JSON")
        );
        // The Dynamo request type already re-serializes an object sent over
        // the wire back into its canonical string; normalization parses it
        // again, so the template still sees an object.
        assert_eq!(
            arguments_of(history(serde_json::json!({"a": 1})).unwrap()),
            serde_json::json!({"a": 1})
        );
    }

    /// A tool result sent as two text parts must render the paired tool-use /
    /// tool-response exchange byte-for-byte like the single string Python
    /// flattens it to — one joining space, the parts' own whitespace intact —
    /// rather than the newline the shared renderer's text-only flatten uses.
    #[test]
    fn froggeric_multipart_tool_result_joins_with_one_space() {
        let body = |content: Value| {
            serde_json::json!({
                "model": "test",
                "messages": [
                    {"role": "user", "content": "Two fragments?"},
                    {"role": "assistant", "content": "Computing.", "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "calc", "arguments": "{\"a\": 1}"}
                    }]},
                    {"role": "tool", "content": content, "tool_call_id": "call_1"}
                ]
            })
        };
        let multipart = froggeric_render(
            body(serde_json::json!([
                {"type": "text", "text": "Alpha "},
                {"type": "text", "text": " Beta"}
            ])),
            None,
        );
        assert!(multipart.contains("Alpha   Beta\n"), "{multipart}");
        assert_eq!(
            multipart,
            froggeric_render(body(serde_json::json!("Alpha   Beta")), None)
        );
    }

    /// The same rule from [`normalized_chat_messages`]'s side, with the
    /// controls: ordinary string content untouched, a non-tool role's all-text
    /// list untouched (Python rewrites the tool role alone), a tool list
    /// holding a media part kept as a list, `tool_call_id` preserved.
    #[test]
    fn only_pure_text_tool_parts_are_joined() {
        let message = |role: &str, content: Value| {
            let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "model": "test",
                "messages": [{"role": role, "content": content, "tool_call_id": "call_1"}]
            }))
            .unwrap();
            normalized_chat_messages(&request, true).unwrap()[0].clone()
        };
        let parts = serde_json::json!([
            {"type": "text", "text": "a"},
            {"type": "text", "text": "b"}
        ]);
        assert_eq!(
            message("tool", parts.clone())["content"],
            serde_json::json!("a b")
        );
        assert_eq!(
            message("tool", serde_json::json!([]))["content"],
            serde_json::json!("")
        );
        assert_eq!(
            message("tool", serde_json::json!("a b"))["content"],
            serde_json::json!("a b")
        );
        assert_eq!(
            message("user", parts.clone())["content"],
            parts,
            "untouched"
        );
        assert!(
            serde_json::from_value::<CreateChatCompletionRequest>(serde_json::json!({
                "model": "test",
                "messages": [{
                    "role": "tool",
                    "tool_call_id": "c",
                    "content": [{"name": "func", "output": "result"}]
                }]
            }))
            .is_err(),
            "an untyped tool part is a request-type 400, as on base"
        );
        let mixed = serde_json::json!([
            {"type": "text", "text": "a"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}
        ]);
        let tool = message("tool", mixed);
        let Value::Array(kept) = &tool["content"] else {
            panic!(
                "a mixed tool list must reach the template as a list: {}",
                tool["content"]
            );
        };
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[1]["type"], serde_json::json!("image_url"));
        assert_eq!(tool["tool_call_id"], serde_json::json!("call_1"));
    }

    #[test]
    fn v15_effort_maps_tiers_and_refuses_the_rest() {
        use super::super::mistral5::Effort;
        use super::mistral5_effort;
        // Default tiers map; the normalized numeric field maps through thirds
        // (the pre-fix code sent every float to `max`).
        assert_eq!(mistral5_effort(Value::from(0.1)).unwrap(), Effort::Low);
        assert_eq!(mistral5_effort(Value::from(0.5)).unwrap(), Effort::High);
        assert_eq!(mistral5_effort(Value::from(0.9)).unwrap(), Effort::Max);
        assert_eq!(
            mistral5_effort(Value::String("max".into())).unwrap(),
            Effort::Max
        );
        assert_eq!(mistral5_effort(Value::Null).unwrap(), Effort::None);
        // Unknown strings, out-of-range numbers and non-scalars are 400s.
        assert!(mistral5_effort(Value::String("ultra".into())).is_err());
        assert!(mistral5_effort(Value::from(3)).is_err());
        assert!(mistral5_effort(Value::Bool(true)).is_err());
    }

    // ---- Mistral5 v15 route probes (review round 4) ------------------------------------

    fn v15_tekken() -> crate::tokenizer_manager::tekken::Tekkenizer {
        crate::tokenizer_manager::tekken::Tekkenizer::from_json(
            crate::tokenizer_manager::tekken::tests_fixture_for_detok(),
        )
        .unwrap()
    }

    fn v15_image_state(senders: Senders, multimodal: bool) -> Arc<AppState> {
        Arc::new(AppState {
            senders,
            response_buf: 8,
            server_args: if multimodal {
                mm_server_args()
            } else {
                server_args()
            },
            chat_formatter: Some(ChatFormatter::Mistral5),
            mistral5: true,
            tokenizer: Some(Arc::new(v15_tekken())),
            response_activity: Default::default(),
        })
    }

    #[tokio::test]
    async fn v15_chat_submits_images_in_native_token_order() {
        use crate::message::config::MmSpec;
        use crate::message::request::MmRequest;
        use crate::multi_modality::sidecar::{FeatureStore, Sidecar};
        use crate::multi_modality::worker::{Context, MmWorker};
        use crate::tokenizer_manager::tekken::special;
        use crate::utils::runtime::Runnable;

        // Different colors, orientations and grid sizes expose both a source
        // swap and accidentally padding a batch to a common feature shape.
        const RED: &str = concat!(
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAADgAAAA4CAIAAAAn5KxJAAAAQUlEQVR42u3O",
            "AQ0AMAjAsHH/nkHHk1ZBZ/vDS1RUVFRUVFRUVFRUVFRUVFRUVFRUVFRUVFRUVFRUVFRUVFRUtKoDD+QB",
            "b364+IoAAAAASUVORK5CYII=",
        );
        const BLUE: &str = concat!(
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAADkAAAAUCAIAAAC4SAI6AAAAKUlEQVR42u3O",
            "AQ0AAAgDoGv/zprjGyRgkkuJTQ9XV1dXV1dXV1dXV9cHepUBJ4Y4sY0AAAAASUVORK5CYII=",
        );

        let (senders, mock) = mock_scheduler();
        let _keep_intake_open = senders.tok_manager_tx.clone();
        let mut task = tokio::spawn(post_json(
            routes().with_state(v15_image_state(senders, true)),
            "/v1/chat/completions",
            json!({"model": "model", "messages": [
                {"role": "system", "content": "Compare the pictures."},
                {"role": "user", "content": [
                    {"type": "text", "text": "Literal [IMG], then first: "},
                    {"type": "image_url", "image_url": {"url": RED}},
                    {"type": "text", "text": " and second: "},
                    {"type": "image_url", "image_url": {"url": BLUE, "detail": "high"}},
                    {"type": "text", "text": " What differs?"}
                ]}
            ]}),
        ));
        let (rid, _, mut generation) = tokio::select! {
            result = tokio::time::timeout(RECV_TIMEOUT, take_generate(&mock)) => {
                result.expect("the image request must submit")
            }
            response = &mut task => {
                let response = response.unwrap();
                panic!("image request returned {}: {}", response.status(), body_json(response).await);
            }
        };
        task.abort();

        let tek = v15_tekken();
        let mut expected = vec![special::BOS, special::BEGIN_SYSTEM];
        expected.extend(tek.encode_text("Compare the pictures."));
        expected.extend([special::END_SYSTEM, special::BEGIN_MODEL_SETTINGS]);
        expected.extend(tek.encode_text(r#"{"reasoning_effort": "high"}"#));
        expected.extend([special::END_MODEL_SETTINGS, special::BEGIN_INST]);
        expected.extend(tek.encode_text("Literal [IMG], then first: "));
        let first = expected.len();
        expected.push(special::IMG);
        expected.extend(tek.encode_text(" and second: "));
        let second = expected.len();
        expected.push(special::IMG);
        expected.extend(tek.encode_text(" What differs?"));
        expected.push(special::END_INST);
        assert_eq!(generation.input_ids.as_ref().unwrap(), &expected);
        assert!(generation.text.is_none());
        assert!(generation.skip_special_tokens);
        assert!(generation.mm.as_ref().unwrap().image_slots.is_none());

        // The native worker needs no tokenizer. Pass the actual submitted
        // request through the same extraction and sidecar used at runtime.
        let sidecar = Sidecar::default();
        let ctx = Context::new(
            MmSpec::mistral5(false, 10, 12, 13, 14, 2, 1540),
            None,
            sidecar.clone(),
        )
        .unwrap();
        let (tx, rx) = flume::unbounded();
        let (events, results) = flume::unbounded();
        tx.send(MmRequest {
            rid: rid.clone(),
            work: generation.take_mm_work(),
        })
        .unwrap();
        drop(tx);
        MmWorker::new(rx, events, Arc::new(ctx)).run();
        let input_ids = match results.try_recv().unwrap() {
            TmEvent::MmEncoded { input_ids, .. } => input_ids,
            TmEvent::MmFailed { message, .. } => panic!("{message}"),
            _ => panic!("expected a multimodal result"),
        };
        expected.splice(second..=second, [10, 10, 10, 13]);
        expected.splice(first..=first, [10, 10, 12, 10, 10, 13]);
        assert_eq!(input_ids, expected);
        let entry = sidecar.take(rid.as_str()).unwrap();
        assert_eq!(entry.grids, [[3, 56, 56], [3, 28, 84]]);
        assert_eq!(entry.image_sizes, [(56, 56), (20, 57)]);
        let (a, b) = (first as u32, second as u32 + 5);
        assert_eq!(
            entry.row_offsets,
            [vec![(a, a + 1), (a + 3, a + 4)], vec![(b, b + 2)]]
        );
        assert!(entry.mrope.is_empty());
        let FeatureStore::Inline(pixels) = entry.features else {
            panic!("expected inline pixels")
        };
        assert!(pixels[0] > 1. && pixels[3 * 56 * 56] < 0.);
    }

    #[tokio::test]
    async fn v15_chat_rejects_images_disallowed_by_media_policy() {
        let image = json!({"type": "image_url", "image_url": {"url": PNG_1X1}});
        for (multimodal, message, expected) in [
            (
                false,
                json!({"role": "user", "content": [image]}),
                "image content requires a multimodal model".to_owned(),
            ),
            (
                true,
                json!({"role": "tool", "tool_call_id": "c1", "content": [image]}),
                "images are only supported in user messages".to_owned(),
            ),
            (
                true,
                json!({"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "file:///unused.png"}}
                ]}),
                "unsupported image source:".to_owned(),
            ),
            (
                true,
                json!({"role": "user", "content": vec![image.clone(); MAX_ITEMS_PER_REQUEST + 1]}),
                format!("multimodal request exceeds {MAX_ITEMS_PER_REQUEST} media items"),
            ),
        ] {
            let (senders, mock) = mock_scheduler();
            let response = tokio::time::timeout(
                RECV_TIMEOUT,
                post_json(
                    routes().with_state(v15_image_state(senders, multimodal)),
                    "/v1/chat/completions",
                    json!({"model": "model", "messages": [message]}),
                ),
            )
            .await
            .expect("a rejected image request must finish without submission");
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let body = body_json(response).await;
            assert!(
                body["error"]["message"]
                    .as_str()
                    .unwrap()
                    .starts_with(&expected),
                "{body}"
            );
            assert!(mock.intake.try_recv().is_err());
        }
    }

    #[test]
    fn v15_translated_requests_preserve_native_image_order() {
        const JPEG: &str = "data:image/jpeg;base64,/9j/4AAQSkZJRg==";
        const JPEG_2: &str =
            "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEAYABgAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQN";
        const RED: &str = concat!(
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAADgAAAA4CAIAAAAn5KxJAAAAQUlEQVR42u3O",
            "AQ0AMAjAsHH/nkHHk1ZBZ/vDS1RUVFRUVFRUVFRUVFRUVFRUVFRUVFRUVFRUVFRUtKoDD+QB",
            "b364+IoAAAAASUVORK5CYII=",
        );
        const BLUE: &str = concat!(
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAADkAAAAUCAIAAAC4SAI6AAAAKUlEQVR42u3O",
            "AQ0AAAgDoGv/zprjGyRgkkuJTQ9XV1dXV1dXV1dXV9cHepUBJ4Y4sY0AAAAASUVORK5CYII=",
        );
        let request = serde_json::from_value(json!({
            "model": "model",
            "messages": [
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": JPEG}},
                    {"type": "image_url", "image_url": {"url": PNG_1X1}}
                ]},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_a", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                    {"id": "call_b", "type": "function", "function": {"name": "b", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_b", "content": [
                    {"type": "text", "text": "beta"},
                    {"type": "image_url", "image_url": {"url": JPEG_2}}
                ]},
                {"role": "tool", "tool_call_id": "page", "content": [
                    {"type": "text", "text": "page"},
                    {"type": "image_url", "image_url": {"url": BLUE}}
                ]},
                {"role": "tool", "tool_call_id": "call_a", "content": [
                    {"type": "text", "text": "alpha"},
                    {"type": "image_url", "image_url": {"url": RED}}
                ]}
            ]
        }))
        .unwrap();
        let state = v15_image_state(senders(), true);
        let (_, prompt, mm) =
            super::prepare_chat_with_context(&state, request, None, None, &[false, true, false])
                .expect("translated user, tool and standalone images must be accepted");
        let super::ChatPrompt::NativeIds(ids) = prompt else {
            panic!("the native v15 renderer must emit token IDs");
        };

        // Build the expected structure independently: the native renderer owns
        // these control IDs, while the tokenizer owns only the text runs.
        let tek = v15_tekken();
        use crate::tokenizer_manager::tekken::special;
        let mut expected = vec![special::BOS, special::BEGIN_MODEL_SETTINGS];
        expected.extend(tek.encode_text(r#"{"reasoning_effort": "high"}"#));
        expected.extend([
            special::END_MODEL_SETTINGS,
            special::BEGIN_INST,
            special::IMG,
            special::IMG,
            special::END_INST,
        ]);
        for name in ["a", "b"] {
            expected.push(special::TOOL_CALLS);
            expected.extend(tek.encode_text(name));
            expected.push(special::ARGS);
            expected.extend(tek.encode_text("{}"));
        }
        expected.push(special::EOS);
        for text in ["alpha", "page", "beta"] {
            expected.push(special::BEGIN_TOOL_RESULTS);
            expected.extend(tek.encode_text(text));
            expected.push(special::IMG);
            expected.push(special::END_TOOL_RESULTS);
        }
        assert_eq!(ids, expected);

        let mm = mm.expect("images must use the native multimodal path");
        assert!(mm.image_slots.is_none());
        assert_eq!(
            mm.image_data.unwrap(),
            rmpv::Value::Array(vec![
                JPEG.into(),
                PNG_1X1.into(),
                RED.into(),
                BLUE.into(),
                JPEG_2.into(),
            ])
        );
    }

    #[tokio::test]
    async fn v15_raw_ids_cannot_bypass_chat_image_intake() {
        for stream in [false, true] {
            let (senders, mock) = mock_scheduler();
            let _keep_intake_open = senders.tok_manager_tx.clone();
            let app =
                crate::api_server::native_api::routes().with_state(v15_image_state(senders, true));
            let request = json!({"input_ids":[1,3,10,4], "image_data": PNG_1X1, "stream":stream});
            let response = tokio::select! {
                response = post_json(app,"/generate",request) => response,
                _ = mock.intake.recv_async() => panic!("raw image request reached intake"),
            };
            let bytes = axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
            let wire = std::str::from_utf8(&bytes).unwrap();
            assert!(
                wire.contains("Chat Completions") && wire.contains("400"),
                "{wire}"
            );
            assert!(mock.intake.is_empty());
        }
    }

    /// Decode id frames EXACTLY as the tekken detokenizer would (the shared
    /// `TekkenStream` engine), one response delta per id frame, minus the
    /// terminal flush which folds into the last frame.
    fn v15_detok(chunks: &[Vec<i32>]) -> Vec<String> {
        use crate::tokenizer_manager::tekken::TekkenStream;
        let mut stream = TekkenStream::new(Arc::new(v15_tekken()));
        let mut frames: Vec<String> = Vec::new();
        for ids in chunks {
            frames.push(stream.push(ids));
        }
        let tail = stream.finish();
        if !tail.is_empty() {
            frames.last_mut().expect("frames").push_str(&tail);
        }
        let one = frames.len() == 1;
        frames.retain(|f| !f.is_empty() || one);
        frames
    }

    async fn v15_response(
        extra: Value,
        parts: &[String],
        default_kwargs: Option<Value>,
    ) -> (Vec<Value>, Vec<i32>, StatusCode) {
        v15_response_finishing(extra, parts, default_kwargs, None).await
    }

    async fn v15_response_finishing(
        extra: Value,
        parts: &[String],
        default_kwargs: Option<Value>,
        finish: Option<Value>,
    ) -> (Vec<Value>, Vec<i32>, StatusCode) {
        let (senders, mock) = mock_scheduler();
        let state = Arc::new(AppState {
            senders,
            response_buf: 16,
            server_args: Arc::new(ServerArgs {
                served_model_name: "model".into(),
                reasoning_parser: Some("mistral".into()),
                tool_call_parser: Some("mistral".into()),
                default_chat_template_kwargs: default_kwargs.and_then(|v| {
                    serde_json::from_value(v)
                        .ok()
                        .map(crate::message::config::DefaultChatTemplateKwargs)
                }),
                ..Default::default()
            }),
            chat_formatter: Some(ChatFormatter::Mistral5),
            mistral5: true,
            tokenizer: Some(Arc::new(v15_tekken())
                as Arc<dyn crate::tokenizer_manager::tokenizer::TextTokenizer>),
            response_activity: Default::default(),
        });
        let mut body = json!({
            "model": "model",
            "messages": [{"role": "user", "content": "hi"}],
        });
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let streaming = body["stream"] == true;
        let task = tokio::spawn(post_json(
            routes().with_state(state),
            "/v1/chat/completions",
            body,
        ));
        let intake = tokio::time::timeout(RECV_TIMEOUT, mock.intake.recv_async()).await;
        let Ok(Ok(TmEvent::Intake(request))) = intake else {
            // The route rejected the request before scheduling: hand back the
            // error body and the status (review #4: `none` must 400, not
            // schedule).
            let response = task.await.unwrap();
            let status = response.status();
            return (vec![body_json(response).await], Vec::new(), status);
        };
        let rid = request.rid.clone();
        let sink = request.sink.clone();
        let generation = match request.kind {
            RequestKind::Generate(g) => *g,
            other => panic!("expected a generate request, got {other:?}"),
        };
        assert!(!generation.require_reasoning, "v15 [THINK] is optional");
        let prompt_ids = generation.input_ids.unwrap_or_default();
        for (index, part) in parts.iter().enumerate() {
            let last = index + 1 == parts.len();
            let item = if last && finish.is_some() {
                chunk_finishing(rid.as_str(), part, finish.clone())
            } else {
                chunk(rid.as_str(), part, last)
            };
            sink.try_send(item).unwrap();
        }
        let response = task.await.unwrap();
        let status = response.status();
        if status != StatusCode::OK {
            return (vec![body_json(response).await], prompt_ids, status);
        }
        if !streaming {
            return (vec![body_json(response).await], prompt_ids, status);
        }
        let bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let sse = std::str::from_utf8(&bytes).unwrap();
        assert!(sse.ends_with("data: [DONE]\n\n"), "{sse}");
        (
            sse.lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|data| *data != "[DONE]")
                .map(|data| serde_json::from_str(data).unwrap())
                .collect(),
            prompt_ids,
            status,
        )
    }

    fn streamed_text(frames: &[Value], key: &str) -> String {
        frames
            .iter()
            .filter_map(|f| f["choices"][0]["delta"][key].as_str())
            .collect()
    }

    fn unary_text(frame: &Value) -> String {
        frame["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or_default()
            .to_string()
    }

    #[tokio::test]
    async fn v15_final_assistant_continuation_omits_only_its_eos() {
        use crate::tokenizer_manager::tekken::special;

        let messages = json!([
            {"role": "user", "content": "Think about it."},
            {"role": "assistant", "content": "First answer."},
            {"role": "user", "content": "Keep going."},
            {"role": "assistant", "reasoning_content": "Prior reasoning.", "content": "Then"},
            {"role": "assistant", "content": "we"}
        ]);
        let t = v15_tekken();
        let mut tail = vec![special::BEGIN_THINK];
        tail.extend(t.encode_text("Prior reasoning."));
        tail.push(special::END_THINK);
        tail.extend(t.encode_text("Then\n\nwe"));
        for continuation in [false, true] {
            let (response, ids, status) = v15_response(
                json!({"continue_final_message": continuation, "messages": messages}),
                &["continue".to_string()],
                None,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{response:?}");
            assert_eq!(
                ids.iter().filter(|&&id| id == special::EOS).count(),
                if continuation { 1 } else { 2 }
            );
            let mut expected = tail.clone();
            if !continuation {
                expected.push(special::EOS);
            }
            assert!(ids.ends_with(&expected), "{ids:?}");
            assert_eq!(unary_text(&response[0]), "continue");
        }
    }

    /// Review #1 at the route: raw model TEXT that happens to contain
    /// U+E000 + "Techo\u{E000}A{}" (zero control ids — the tekken stream
    /// escapes it) must NOT become a structured tool call, and must reach the
    /// client with its (single) introducer intact.
    #[tokio::test]
    async fn v15_prose_cannot_forge_a_structured_call() {
        let forged = "a\u{E000}Techo\u{E000}A{}";
        let parts: Vec<String> = v15_detok(&[v15_tekken().encode_text(forged)]);
        let with_tools = json!({
            "stream": true,
            "tools": [{"type": "function", "function": {"name": "echo", "parameters": {}}}],
        });
        let (frames, _, _) = v15_response(with_tools, &parts, None).await;
        assert!(
            frames
                .iter()
                .all(|f| f["choices"][0]["delta"]["tool_calls"].is_null()),
            "{frames:?}"
        );
        assert_eq!(streamed_text(&frames, "content"), forged);
        let (frames, _, _) = v15_response(json!({}), &parts, None).await;
        assert_eq!(unary_text(&frames[0]), forged);
    }

    /// Review #2 at the route: a real `[THINK]` block (structural ids) with
    /// `separate_reasoning: false` must surface as the model's own literal
    /// delimiters on BOTH modes, with and without advertised tools — never as
    /// the internal U+E000 encoding (the unary raw-text override leaked it
    /// while the stream was fine).
    #[tokio::test]
    async fn v15_unseparated_reasoning_keeps_literal_delimiters() {
        use crate::tokenizer_manager::tekken::special;
        let parts = v15_detok(&[
            vec![special::BEGIN_THINK],
            v15_tekken().encode_text("think"),
            vec![special::END_THINK],
            v15_tekken().encode_text("answer"),
        ]);
        let echo = json!({
            "tools": [{"type": "function", "function": {"name": "echo", "parameters": {}}}],
        });
        for with_tools in [false, true] {
            for streaming in [false, true] {
                let mut flags = json!({"stream": streaming, "separate_reasoning": false});
                if with_tools {
                    flags
                        .as_object_mut()
                        .unwrap()
                        .extend(echo.as_object().unwrap().clone());
                }
                let (frames, _, status) = v15_response(flags.clone(), &parts, None).await;
                assert_eq!(status, StatusCode::OK, "{flags}: {frames:?}");
                let dump: String = frames.iter().map(Value::to_string).collect();
                assert!(!dump.contains('\u{E000}'), "private markers leaked: {dump}");
                let content = if streaming {
                    streamed_text(&frames, "content")
                } else {
                    unary_text(&frames[0])
                };
                assert_eq!(content, "[THINK]think[/THINK]answer", "{flags}");
            }
        }
        // With separate reasoning the block lands in its own column instead.
        let (frames, _, _) = v15_response(json!({"stream": true}), &parts, None).await;
        assert_eq!(streamed_text(&frames, "reasoning_content"), "think");
        assert_eq!(streamed_text(&frames, "content"), "answer");
    }

    /// Review #4 at the route: effort precedence is the shared
    /// `resolve_chat_template_kwargs` order — explicit non-null kwargs >
    /// request field > `default_chat_template_kwargs` > native high; a null
    /// kwargs entry is absent, not a mask. `none` is refused outright (this
    /// checkpoint has no reasoning-off mode).
    #[tokio::test]
    async fn v15_effort_precedence_and_none_rejected() {
        let settings =
            |tier: &str| v15_tekken().encode_text(&format!("{{\"reasoning_effort\": \"{tier}\"}}"));
        let has = |ids: &Vec<i32>, tier: &str| {
            let needle = settings(tier);
            ids.windows(needle.len()).any(|w| w == needle)
        };
        // Field low over a server default of max; a null kwargs entry must not
        // mask the field.
        let (_, ids, status) = v15_response(
            json!({"reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": null}}),
            &["ok".to_string()],
            Some(json!({"reasoning_effort": "max"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(has(&ids, "low") && !has(&ids, "max"), "{ids:?}");
        // Explicit kwargs beats the field.
        let (_, ids, _) = v15_response(
            json!({"reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "max"}}),
            &["ok".to_string()],
            None,
        )
        .await;
        assert!(has(&ids, "max") && !has(&ids, "low"), "{ids:?}");
        // Server default applies when the request says nothing.
        let (_, ids, _) = v15_response(
            json!({}),
            &["ok".to_string()],
            Some(json!({"reasoning_effort": "max"})),
        )
        .await;
        assert!(has(&ids, "max") && !has(&ids, "high"), "{ids:?}");
        // Nothing anywhere: the native default is high.
        let (_, ids, _) = v15_response(json!({}), &["ok".to_string()], None).await;
        assert!(has(&ids, "high"), "{ids:?}");
        // `none` is a 400 with a clear reason, not an omitted settings block.
        let (frames, ids, status) = v15_response(
            json!({"reasoning_effort": "none"}),
            &["x".to_string()],
            None,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{frames:?}");
        let message = frames[0]["error"]["message"].as_str().unwrap_or_default();
        assert!(message.contains("always on"), "{message}");
        assert!(ids.is_empty(), "rejected before scheduling");
    }

    /// Review #3 at the route: promotion to `tool_calls` follows the NATIVE
    /// finish kind — a complete call plus `stop` promotes, `length` stays
    /// `length`, and a graceful (status-less) abort stays `stop` (the wire
    /// mapping collapses it; the jail must not promote on that coincidence).
    /// Unary parity: an aborted complete call reports `stop` + tool_calls.
    #[tokio::test]
    async fn v15_finish_promotion_follows_the_native_kind() {
        let parts = v15_detok(&[
            vec![crate::tokenizer_manager::tekken::special::TOOL_CALLS],
            v15_tekken().encode_text("echo"),
            vec![crate::tokenizer_manager::tekken::special::ARGS],
            v15_tekken().encode_text("{}"),
        ]);
        let body = json!({
            "stream": true,
            "tools": [{"type": "function", "function": {"name": "echo", "parameters": {}}}],
        });
        let call_frame = |frames: &[Value]| {
            frames
                .iter()
                .any(|f| !f["choices"][0]["delta"]["tool_calls"].is_null())
        };
        for (finish, want) in [
            (json!({"type": "stop"}), "tool_calls"),
            (json!({"type": "length"}), "length"),
            (json!({"type": "abort"}), "stop"),
        ] {
            let (frames, _, status) =
                v15_response_finishing(body.clone(), &parts, None, Some(finish.clone())).await;
            assert_eq!(status, StatusCode::OK, "{finish}");
            assert!(call_frame(&frames), "{finish}: the call must stream");
            let terminal = frames
                .iter()
                .rev()
                .find(|f| !f["choices"][0]["finish_reason"].is_null())
                .unwrap_or_else(|| panic!("{finish}: terminal frame"));
            assert_eq!(terminal["choices"][0]["finish_reason"], want, "{finish}");
        }
        // Unary parity (no stream): abort + complete call -> stop + tool_calls.
        let unary = json!({
            "tools": [{"type": "function", "function": {"name": "echo", "parameters": {}}}],
        });
        let (frames, _, status) =
            v15_response_finishing(unary, &parts, None, Some(json!({"type": "abort"}))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(frames[0]["choices"][0]["finish_reason"], "stop");
        assert_eq!(
            frames[0]["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "echo"
        );
    }

    #[tokio::test]
    async fn v15_tool_call_ids_differ_across_fresh_requests() {
        use crate::tokenizer_manager::tekken::special;

        let parts = v15_detok(&[
            vec![special::TOOL_CALLS],
            v15_tekken().encode_text("echo"),
            vec![special::ARGS],
            v15_tekken().encode_text("{\"city\":"),
            v15_tekken().encode_text("\"Paris\"}"),
        ]);
        let tools = json!([{"type": "function", "function": {"name": "echo", "parameters": {}}}]);
        for stream in [true, false] {
            let mut ids = Vec::new();
            for _ in 0..2 {
                let (frames, _, status) = v15_response(
                    json!({"stream": stream, "tools": tools.clone()}),
                    &parts,
                    None,
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{frames:?}");
                let calls: Vec<&Value> = if stream {
                    frames
                        .iter()
                        .flat_map(|frame| {
                            frame["choices"][0]["delta"]["tool_calls"]
                                .as_array()
                                .into_iter()
                                .flatten()
                        })
                        .collect()
                } else {
                    frames[0]["choices"][0]["message"]["tool_calls"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .collect()
                };
                assert_eq!(calls.len(), 1, "stream={stream}: {frames:?}");
                let call = calls[0];
                assert_eq!(call["function"]["name"], "echo");
                let arguments = call["function"]["arguments"].as_str().unwrap();
                assert_eq!(
                    serde_json::from_str::<Value>(arguments).unwrap(),
                    json!({"city": "Paris"})
                );
                let id = call["id"].as_str().unwrap_or_default();
                assert!(!id.is_empty(), "stream={stream}: {frames:?}");
                if stream {
                    assert_eq!(call["index"], 0);
                }
                ids.push(id.to_owned());
            }
            assert_ne!(ids[0], ids[1], "stream={stream}: {ids:?}");
        }
    }

    /// Review #1: an assistant history carrying `reasoning_content` replays as
    /// the model's own `[THINK]…[/THINK]` block (structural 34/35, the body a
    /// plain BPE run) BEFORE the call, and the tool result still pairs by call
    /// order. Exact token-id match against the reference tail.
    #[tokio::test]
    async fn v15_assistant_reasoning_replays_as_think_block() {
        use crate::tokenizer_manager::tekken::special;
        let body = json!({
            "chat_template_kwargs": {"reasoning_effort": "low"},
            "messages": [
                {"role": "user", "content": "do both"},
                {"role": "assistant", "content": null, "reasoning_content": "I need to look this up",
                 "tool_calls": [{"id": "call_0", "type": "function",
                                 "function": {"name": "alpha", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call_0", "content": "result for alpha"}
            ],
        });
        let (_, ids, status) = v15_response(body, &["done".to_string()], None).await;
        assert_eq!(status, StatusCode::OK, "{ids:?}");
        let t = v15_tekken();
        let mut want = vec![special::BOS, special::BEGIN_MODEL_SETTINGS];
        want.extend(t.encode_text("{\"reasoning_effort\": \"low\"}"));
        want.extend([special::END_MODEL_SETTINGS, special::BEGIN_INST]);
        want.extend(t.encode_text("do both"));
        want.push(special::END_INST);
        want.push(special::BEGIN_THINK);
        want.extend(t.encode_text("I need to look this up"));
        want.extend([special::END_THINK, special::TOOL_CALLS]);
        want.extend(t.encode_text("alpha"));
        want.extend([special::ARGS]);
        want.extend(t.encode_text("{}"));
        want.extend([special::EOS, special::BEGIN_TOOL_RESULTS]);
        want.extend(t.encode_text("result for alpha"));
        want.push(special::END_TOOL_RESULTS);
        assert_eq!(ids, want, "reference tail");
    }

    /// Review #2: adjacent same-role text turns are normalized (joined with a
    /// blank line into ONE turn, one delimiter pair, one EOS) before
    /// tokenizing; systems and tool results keep their own blocks.
    #[tokio::test]
    async fn v15_adjacent_same_role_turns_merge() {
        use crate::tokenizer_manager::tekken::special;
        let t = v15_tekken();
        let low = json!({"reasoning_effort": "low"});
        // Two users -> one [INST]a\n\nb[/INST].
        let (_, ids, _) = v15_response(
            json!({"chat_template_kwargs": low.clone(), "messages": [
                {"role": "user", "content": "do both"},
                {"role": "user", "content": "more"}
            ]}),
            &["ok".to_string()],
            None,
        )
        .await;
        let mut want = vec![special::BOS, special::BEGIN_MODEL_SETTINGS];
        want.extend(t.encode_text("{\"reasoning_effort\": \"low\"}"));
        want.extend([special::END_MODEL_SETTINGS, special::BEGIN_INST]);
        want.extend(t.encode_text("do both\n\nmore"));
        want.push(special::END_INST);
        assert_eq!(ids, want, "adjacent users merge");
        // Two assistants -> one text turn, ONE EOS; a following assistant call
        // joins the same turn (still a single trailing EOS).
        let (_, ids, _) = v15_response(
            json!({"chat_template_kwargs": low.clone(), "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"},
                {"role": "assistant", "content": "b"},
                {"role": "assistant", "tool_calls": [
                    {"id": "c0", "function": {"name": "alpha", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c0", "content": "r"}
            ]}),
            &["ok".to_string()],
            None,
        )
        .await;
        assert_eq!(
            ids.iter().filter(|id| **id == special::EOS).count(),
            1,
            "one EOS for the merged assistant turn: {ids:?}"
        );
        let mut merged = vec![special::END_INST];
        merged.extend(t.encode_text("a\n\nb"));
        let start = ids
            .windows(merged.len())
            .position(|w| w == merged)
            .expect("merged assistant text after the user's [/INST]");
        assert_eq!(
            &ids[start..],
            {
                let mut tail = merged.clone();
                tail.extend([special::TOOL_CALLS]);
                tail.extend(t.encode_text("alpha"));
                tail.extend([special::ARGS]);
                tail.extend(t.encode_text("{}"));
                tail.extend([special::EOS, special::BEGIN_TOOL_RESULTS]);
                tail.extend(t.encode_text("r"));
                tail.push(special::END_TOOL_RESULTS);
                tail
            },
            "merged assistant turn layout"
        );
        // Systems do NOT merge: two system messages keep two blocks.
        let (_, ids, _) = v15_response(
            json!({"chat_template_kwargs": low, "messages": [
                {"role": "system", "content": "s1"},
                {"role": "system", "content": "s2"},
                {"role": "user", "content": "q"}
            ]}),
            &["ok".to_string()],
            None,
        )
        .await;
        assert_eq!(
            ids.iter().filter(|id| **id == special::END_SYSTEM).count(),
            2
        );
    }

    /// Review #1: the full promotion matrix on the route — parallel × stream ×
    /// native kind × an extra (call-free) terminal frame. Promotion must land
    /// whenever a call was ACTUALLY delivered for the choice (including a call
    /// riding the terminal frame under `parallel_tool_calls: false`), on
    /// native stop only.
    #[tokio::test]
    async fn v15_promotion_matrix_all_frame_layouts() {
        use crate::tokenizer_manager::tekken::special;
        let parts = v15_detok(&[
            vec![special::TOOL_CALLS],
            v15_tekken().encode_text("echo"),
            vec![special::ARGS],
            v15_tekken().encode_text("{}"),
        ]);
        for parallel in [true, false] {
            for stream in [true, false] {
                for (kind, want) in [
                    ("stop", serde_json::json!("tool_calls")),
                    ("length", serde_json::json!("length")),
                    ("abort", serde_json::json!("stop")),
                ] {
                    for extra_frame in [false, true] {
                        let mut body = json!({
                            "stream": stream,
                            "parallel_tool_calls": parallel,
                            "tools": [{"type": "function",
                                       "function": {"name": "echo", "parameters": {}}}],
                        });
                        let mut frames_in = parts.clone();
                        if extra_frame {
                            frames_in.push(String::new());
                        }
                        let (frames, _, status) = v15_response_finishing(
                            body.clone(),
                            &frames_in,
                            None,
                            Some(json!({"type": kind})),
                        )
                        .await;
                        body["x"].take();
                        assert_eq!(status, StatusCode::OK, "{kind} {frames:?}");
                        let delivered = frames.iter().any(|f| {
                            f["choices"][0]["delta"]["tool_calls"]
                                .as_array()
                                .is_some_and(|a| !a.is_empty())
                                || f["choices"][0]["message"]["tool_calls"]
                                    .as_array()
                                    .is_some_and(|a| !a.is_empty())
                        });
                        assert!(delivered, "call must be delivered: {kind} {frames:?}");
                        let terminal = frames
                            .iter()
                            .rev()
                            .find(|f| {
                                f["choices"]
                                    .get(0)
                                    .is_some_and(|c| !c["finish_reason"].is_null())
                            })
                            .expect("terminal frame");
                        assert_eq!(
                            terminal["choices"][0]["finish_reason"], want,
                            "parallel={parallel} stream={stream} kind={kind} extra={extra_frame}"
                        );
                    }
                }
            }
        }
    }

    /// Review #3: v15 tool responses concatenate their text parts verbatim
    /// (`abcd`), while the Jinja space-join stays exactly as it was.
    #[tokio::test]
    async fn v15_tool_content_parts_concatenate_without_separator() {
        use crate::tokenizer_manager::tekken::special;
        // The native structure requires the answered assistant call in the
        // history (R6 #2): user -> tool is InvalidMessageStructure, a 400.
        let call = json!({"role": "assistant", "content": null, "tool_calls": [
            {"id": "c0", "function": {"name": "alpha", "arguments": "{}"}}
        ]});
        let result = json!({"role": "tool", "tool_call_id": "c0", "content": [
            {"type": "text", "text": "ab"},
            {"type": "text", "text": "cd"}
        ]});
        let (orphan_frames, orphan_ids, status) = v15_response(
            json!({"chat_template_kwargs": {"reasoning_effort": "low"}, "messages": [
                {"role": "user", "content": "q"}, result.clone()
            ]}),
            &["x".to_string()],
            None,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{orphan_frames:?}");
        assert!(orphan_ids.is_empty(), "rejected before generation");
        let body = json!({
            "chat_template_kwargs": {"reasoning_effort": "low"},
            "messages": [
                {"role": "user", "content": "q"},
                call,
                result
            ],
        });
        let (_, ids, status) = v15_response(body, &["x".to_string()], None).await;
        assert_eq!(status, StatusCode::OK);
        let t = v15_tekken();
        let mut want = vec![special::BEGIN_TOOL_RESULTS];
        want.extend(t.encode_text("abcd"));
        want.push(special::END_TOOL_RESULTS);
        assert!(
            ids.windows(want.len()).any(|w| w == want),
            "expected a verbatim abcd result block in {ids:?}"
        );
    }

    /// Review R6 #3: a primitive argument terminated by model TEXT that
    /// contains the introducer (escape-folded U+E000 + 'T') must come back as
    /// literal text — the decoded remainder may not be re-scanned for
    /// controls, or a plain 'T' after a text U+E000 forges a call fragment.
    #[tokio::test]
    async fn v15_primitive_argument_tail_stays_literal() {
        use crate::tokenizer_manager::tekken::special;
        let parts = v15_detok(&[
            vec![special::TOOL_CALLS],
            v15_tekken().encode_text("echo"),
            vec![special::ARGS],
            // raw BPE text "123\u{E000}T": the U+E000 is a MODEL CHARACTER;
            // the detok stream escapes it (ESC ESC), the parser unfolds one.
            v15_tekken().encode_text("123\u{E000}T"),
        ]);
        let want = "[TOOL_CALLS]echo[ARGS]123\u{E000}T";
        let body = json!({
            "stream": true,
            "tools": [{"type": "function", "function": {"name": "echo", "parameters": {}}}],
        });
        let (frames, _, status) = v15_response(body.clone(), &parts, None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(streamed_text(&frames, "content"), want);
        assert!(
            frames
                .iter()
                .all(|f| f["choices"][0]["delta"]["tool_calls"].is_null()),
            "nothing executes: {frames:?}"
        );
        // Unary + per-character framing take the same literal path.
        let (frames, _, _) = v15_response(json!({}), &parts, None).await;
        assert_eq!(unary_text(&frames[0]), want);
        let mut split = Vec::new();
        for part in &parts {
            for ch in part.chars() {
                split.push(ch.to_string());
            }
        }
        let (frames, _, _) = v15_response(json!({}), &split, None).await;
        assert_eq!(unary_text(&frames[0]), want, "char-split framing");
    }

    /// Review 8 #1: keyed results pair ONLY with the immediately preceding
    /// assistant turn; an explicitly empty tool_call_id is a pre-generation
    /// 400 (distinct from an absent legacy field); legitimate same-turn and
    /// later-turn-reuse shapes stay accepted.
    #[tokio::test]
    async fn v15_tool_pairing_window_and_empty_id() {
        let call = |args: Vec<serde_json::Value>| {
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_0", "function": {"name": "alpha", "arguments": "{}"}}
            ], "_extra": args.len()})
        };
        let _ = call;
        let asst = json!({"role": "assistant", "content": null, "tool_calls": [
            {"id": "call_0", "function": {"name": "alpha", "arguments": "{}"}}
        ]});
        let result = |id: Option<&str>, text: &str| {
            let mut m = json!({"role": "tool", "content": text});
            if let Some(id) = id {
                m["tool_call_id"] = json!(id);
            }
            m
        };
        let post = |messages: Vec<serde_json::Value>| {
            let messages = json!(messages);
            async move {
                v15_response(
                    json!({"chat_template_kwargs": {"reasoning_effort": "low"}, "messages": messages}),
                    &["x".to_string()],
                    None,
                )
                .await
            }
        };
        // (a) A result for a call from an OLDER turn (user boundary between):
        //     rejected before scheduling, like the reference.
        let (frames, ids, status) = post(vec![
            json!({"role": "user", "content": "do both"}),
            asst.clone(),
            json!({"role": "user", "content": "q2"}),
            result(Some("call_0"), "result for alpha"),
        ])
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{frames:?}");
        assert!(ids.is_empty(), "no submission: {ids:?}");
        assert!(
            frames[0]["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("tool_call_id"),
            "{frames:?}"
        );
        // (b) Explicitly empty id: 400, distinct message.
        let (frames, ids, status) = post(vec![
            json!({"role": "user", "content": "q"}),
            asst.clone(),
            result(Some(""), "r"),
        ])
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{frames:?}");
        assert!(ids.is_empty());
        assert!(
            frames[0]["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("empty"),
            "{frames:?}"
        );
        // (c) Same id legitimately reused in a LATER assistant turn.
        let (_, _, status) = post(vec![
            json!({"role": "user", "content": "q1"}),
            asst.clone(),
            result(Some("call_0"), "r1"),
            json!({"role": "user", "content": "q2"}),
            asst.clone(),
            result(Some("call_0"), "r2"),
        ])
        .await;
        assert_eq!(status, StatusCode::OK, "later-turn reuse is legitimate");
        // (d) A call answered by no result at all is fine (user follows).
        let (_, _, status) = post(vec![
            json!({"role": "user", "content": "q"}),
            asst.clone(),
            json!({"role": "user", "content": "next"}),
        ])
        .await;
        assert_eq!(status, StatusCode::OK);
        // (e) On this wire model an absent id never reaches the template at
        //     all (serde requires `tool_call_id` on a tool message); the
        //     unkeyed path stays for internally normalized histories (unit
        //     tests below), while the EXPLICIT empty id is the new, distinct
        //     pre-generation rejection.
        let (frames, ids, status) = post(vec![
            json!({"role": "user", "content": "q"}),
            asst,
            result(None, "r"),
        ])
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{frames:?}");
        assert!(ids.is_empty());
        assert!(
            frames[0]["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("tool_call_id"),
            "{frames:?}"
        );
    }

    /// Review 8 #2 at the route: the spaced function name comes back with its
    /// bytes intact in the streamed literal fallback, every framing.
    #[tokio::test]
    async fn v15_spaced_name_literal_fallback_route() {
        use crate::tokenizer_manager::tekken::special;
        let parts = v15_detok(&[
            vec![special::TOOL_CALLS],
            v15_tekken().encode_text(" echo "),
            vec![special::ARGS],
            v15_tekken().encode_text("123\u{E000}T"),
        ]);
        let want = "[TOOL_CALLS] echo [ARGS]123\u{E000}T";
        let body = json!({
            "stream": true,
            "tools": [{"type": "function", "function": {"name": "echo", "parameters": {}}}],
        });
        let (frames, _, status) = v15_response(body, &parts, None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(streamed_text(&frames, "content"), want);
        let mut split = Vec::new();
        for part in &parts {
            for ch in part.chars() {
                split.push(ch.to_string());
            }
        }
        let (frames, _, _) = v15_response(json!({}), &split, None).await;
        assert_eq!(unary_text(&frames[0]), want, "1-token framing");
    }
}
