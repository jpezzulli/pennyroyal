//! Shared HTTP test harness and `openai.rs`-level handler tests.
//!
//! Submodule tests live next to the code they cover: `chat`, `completions`,
//! `tools`, and `reasoning` each carry their own
//! `#[cfg(test)] mod tests`. This module keeps the fixtures they all share —
//! channel fixtures (`senders`, `chunk`, `submitted`, `chat_submitted`) and the
//! full-router harness (`server_args`, `app_state`,
//! `oneshot`, `post_json`, `body_json`) — plus the handler-level tests that
//! exercise [`routes`] end to end. The helpers a sibling test module outside
//! this tree needs (the fixtures the Anthropic adapter's tests share) are
//! `pub(crate)`; the rest stay `pub(super)`.

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::response::Response;
use serde_json::json;
use tower::util::ServiceExt;

use super::{openai_error, routes};
use crate::message::config::ServerArgs;
use crate::message::ids::Rid;
use crate::message::request::{GenerateRequest, RequestKind};
use crate::message::response::{ChunkEvent, ResponseItem, ResponseSink};
use crate::tokenizer_manager::wiring::{AbortSource, Senders, TmEvent};

pub(super) fn senders() -> Senders {
    Senders {
        tok_manager_tx: flume::unbounded().0,
        abort_tx: flume::unbounded().0,
        tokenizer_tx: flume::unbounded().0,
        detokenizer_tx: vec![],
    }
}

pub(crate) fn chunk(rid: &str, text: &str, done: bool) -> ResponseItem {
    chunk_counted(rid, text, done, 0, 0)
}

/// [`chunk`] with the scheduler's per-request counters set, so a `usage` test can
/// tell a count the pipeline stated from one it never reported. Both are
/// cumulative for the request — every frame of it repeats them.
pub(crate) fn chunk_counted(
    rid: &str,
    text: &str,
    done: bool,
    cached_tokens: u32,
    reasoning_tokens: u32,
) -> ResponseItem {
    let output = ChunkEvent {
        rid: rid.into(),
        text: text.into(),
        token_ids: vec![1],
        prompt_tokens: 5,
        completion_tokens: 1,
        cached_tokens,
        reasoning_tokens,
        finish_reason: done.then(|| {
            serde_json::from_value(serde_json::json!({
                "type": "stop",
                "matched": "</s>"
            }))
            .unwrap()
        }),
        ..Default::default()
    };
    if done {
        ResponseItem::Done(output)
    } else {
        ResponseItem::Frame(output)
    }
}

/// A submitted legacy completion choice.
pub(super) fn submitted(
    index: usize,
    prompt_index: usize,
    rid: &str,
) -> (
    super::completions::SubmittedChoice,
    tokio::sync::mpsc::Sender<ResponseItem>,
) {
    let (tx, rx) = tokio::sync::mpsc::channel(8);
    (
        super::completions::SubmittedChoice {
            index,
            prompt_index,
            rid: rid.into(),
            echo: String::new(),
            rx,
        },
        tx,
    )
}

/// A submitted chat choice (the tuple `chat_event_stream` consumes).
pub(super) fn chat_submitted(
    index: usize,
    rid: &str,
) -> (
    (usize, Rid, tokio::sync::mpsc::Receiver<ResponseItem>),
    tokio::sync::mpsc::Sender<ResponseItem>,
) {
    let (tx, rx) = tokio::sync::mpsc::channel(8);
    ((index, rid.into(), rx), tx)
}

pub(super) fn server_args() -> Arc<ServerArgs> {
    Arc::new(ServerArgs {
        served_model_name: "model".into(),
        ..Default::default()
    })
}

pub(super) fn app_state(senders: Senders) -> Arc<super::AppState> {
    Arc::new(super::AppState {
        senders,
        response_buf: 8,
        server_args: server_args(),
        chat_formatter: None,
        mistral5: false,
        tokenizer: None,
        response_activity: Default::default(),
    })
}

/// The chatml built-in template, so a test clears the template gate and reaches
/// the scheduler without a tokenizer on disk.
pub(super) fn chatml_formatter() -> super::ChatFormatter {
    let spec = super::template::builtin_template("chatml").unwrap();
    super::ChatFormatter::Legacy(Box::new(super::template::LegacyFormatter { spec }))
}

/// A router-side mock of the scheduler pipeline: the [`Senders`] an
/// [`AppState`] submits through, plus the two lanes a fake tokenizer manager
/// reads — intake (with each request's response sink) and aborts.
pub(crate) struct MockScheduler {
    pub(crate) intake: flume::Receiver<TmEvent>,
    pub(crate) aborts: flume::Receiver<AbortSource>,
}

pub(crate) fn mock_scheduler() -> (Senders, MockScheduler) {
    let (tok_manager_tx, intake) = flume::unbounded();
    let (abort_tx, aborts) = flume::unbounded();
    (
        Senders {
            tok_manager_tx,
            abort_tx,
            tokenizer_tx: flume::unbounded().0,
            detokenizer_tx: vec![],
        },
        MockScheduler { intake, aborts },
    )
}

/// The next request the route handed to the scheduler, as the generate it must
/// be: its rid, the sink to answer on, and the request as submitted.
pub(crate) async fn take_generate(mock: &MockScheduler) -> (Rid, ResponseSink, GenerateRequest) {
    let intake = mock.intake.recv_async().await.unwrap();
    let TmEvent::Intake(request) = intake else {
        let name = match intake {
            TmEvent::Tokenized(_) => "Tokenized",
            TmEvent::MmEncoded { .. } => "MmEncoded",
            TmEvent::MmFailed { .. } => "MmFailed",
            TmEvent::Intake(_) => "Intake(behind let-else)",
        };
        unreachable!("intake carries only Intake events, got {name}");
    };
    let RequestKind::Generate(generate) = request.kind else {
        panic!("expected a generate request");
    };
    (request.rid, request.sink, *generate)
}

/// A terminal frame with an explicit finish reason (`{"type":"length"}`, …).
pub(crate) fn chunk_finishing(
    rid: &str,
    text: &str,
    finish: Option<serde_json::Value>,
) -> ResponseItem {
    ResponseItem::Done(ChunkEvent {
        rid: rid.into(),
        text: text.into(),
        token_ids: vec![1],
        prompt_tokens: 5,
        completion_tokens: 1,
        finish_reason: finish.map(|finish| serde_json::from_value(finish).unwrap()),
        ..Default::default()
    })
}

pub(super) fn senders_closed() -> Senders {
    // Dropping the receivers disconnects the channels; the senders stay
    // valid (moveable) but every send reports `Err`, the shutdown state
    // `submit` surfaces as a 503.
    let (tm_tx, tm_rx) = flume::unbounded();
    drop(tm_rx);
    let (abort_tx, abort_rx) = flume::unbounded();
    drop(abort_rx);
    let (tok_tx, tok_rx) = flume::unbounded();
    drop(tok_rx);
    Senders {
        tok_manager_tx: tm_tx,
        abort_tx,
        tokenizer_tx: tok_tx,
        detokenizer_tx: vec![],
    }
}

/// Serve one request through the full router (extractors, auth, routing).
/// `with_state` consumes the state into a `Router<()>`, which is what
/// implements `tower::Service`.
pub(crate) async fn oneshot(app: Router<()>, req: Request<Body>) -> Response {
    app.oneshot(req).await.unwrap()
}

pub(crate) async fn post_json(app: Router<()>, path: &str, body: serde_json::Value) -> Response {
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    oneshot(app, req).await
}

pub(crate) async fn body_json(response: Response) -> serde_json::Value {
    let bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
        .await
        .unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

/// The common StatusCode→error helper follows `error_response`'s shape:
/// unary requests get the JSON error with its status; a committed stream gets
/// 200 + one SSE error frame + `[DONE]`, and the frame carries the OpenAI
/// error fields (`type`, `param`, `code`) that the SDKs dispatch on.
#[tokio::test]
async fn openai_error_response_covers_unary_and_sse() {
    let unary = openai_error(StatusCode::BAD_REQUEST, "bad input", false);
    assert_eq!(unary.status(), StatusCode::BAD_REQUEST);
    let value = body_json(unary).await;
    assert_eq!(value["error"]["message"], "bad input");
    assert_eq!(value["error"]["type"], "BadRequestError");
    assert_eq!(value["error"]["code"], 400);
    assert!(value["error"]["param"].is_null());

    let streamed = openai_error(StatusCode::BAD_REQUEST, "bad input", true);
    assert_eq!(streamed.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(streamed.into_body(), 64 * 1024)
        .await
        .unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    let frame = text
        .split("\n\n")
        .next()
        .unwrap()
        .strip_prefix("data: ")
        .unwrap();
    let frame: serde_json::Value = serde_json::from_str(frame).unwrap();
    assert_eq!(frame["error"]["message"], "bad input");
    assert_eq!(frame["error"]["type"], "BadRequestError");
    assert!(text.contains("[DONE]"));
}

#[tokio::test]
async fn completions_handler_validates_before_submit() {
    let app = routes().with_state(app_state(senders()));
    let cases = [
        (json!({"model": "other", "prompt": "hi"}), "unknown model"),
        (json!({"model": "model", "prompt": "hi", "n": 0}), "n=0"),
        (
            json!({"model": "model", "prompt": "hi", "max_tokens": 0}),
            "max_tokens=0",
        ),
        (json!({"model": "model", "prompt": ""}), "empty prompt"),
        (
            json!({"model": "model", "prompt": "hi", "best_of": 2}),
            "best_of>1",
        ),
        (
            json!({"model": "model", "prompt": "hi", "suffix": "x"}),
            "suffix",
        ),
        (
            json!({"model": "model", "prompt": "hi", "prompt_embeds": [[1.0]]}),
            "prompt_embeds",
        ),
    ];
    for (body, label) in cases {
        let response = post_json(app.clone(), "/v1/completions", body).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{label}");
    }
    // Malformed JSON → 400 (JsonRejection path).
    let req = Request::builder()
        .method("POST")
        .uri("/v1/completions")
        .header("content-type", "application/json")
        .body(Body::from("not json"))
        .unwrap();
    let response = oneshot(app.clone(), req).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    // A closed tm inbox (shutdown) surfaces as 503.
    let app = routes().with_state(app_state(senders_closed()));
    let response = post_json(
        app.clone(),
        "/v1/completions",
        json!({"model": "model", "prompt": "hi"}),
    )
    .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn chat_handler_validates_before_submit() {
    let app = routes().with_state(app_state(senders()));
    let cases = [
        (
            json!({"model": "other", "messages": [{"role": "user", "content": "hi"}]}),
            "unknown model",
        ),
        (json!({"model": "model", "messages": []}), "empty messages"),
        (
            json!({"model": "model", "messages": [{"role": "user", "content": "hi"}], "n": 0}),
            "n=0",
        ),
        (
            json!({"model": "model", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://example.com/x.png"}}]}]}),
            "media content",
        ),
        (
            json!({"model": "model", "messages": [{"role": "user", "content": "hi"}], "function_call": "auto"}),
            "deprecated function_call",
        ),
        (
            json!({"model": "model", "messages": [{"role": "user", "content": "hi"}], "audio": {"input_audio": {"data": "x", "format": "wav"}}}),
            "audio",
        ),
        (
            json!({"model": "model", "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 0}),
            "max_completion_tokens=0",
        ),
    ];
    for (body, label) in cases {
        let response = post_json(app.clone(), "/v1/chat/completions", body).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{label}");
    }
    // A valid request with no loaded chat template → 400 (template gate).
    let response = post_json(
        app.clone(),
        "/v1/chat/completions",
        json!({"model": "model", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn responses_api_shares_the_openai_router() {
    // The route is mounted on the same router as chat, so it answers through
    // the same pipeline — and with no chat template loaded it refuses on the
    // template gate, exactly as `/v1/chat/completions` does (never 404).
    let app = routes().with_state(app_state(senders()));
    let response = post_json(app, "/v1/responses", json!({"input": "hi"})).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let value = body_json(response).await;
    assert_eq!(
        value["error"]["message"],
        "this model has no usable chat template"
    );
}

/// A closed tm inbox with a *streaming* request must answer inside the
/// committed stream: 200 + one OpenAI-shaped SSE error frame + `[DONE]` (the
/// same `error_response` rule the native API applies), not a unary 503.
#[tokio::test]
async fn streaming_submit_failure_answers_inside_the_stream() {
    let app = routes().with_state(app_state(senders_closed()));
    let response = post_json(
        app,
        "/v1/completions",
        json!({"model": "model", "prompt": "hi", "stream": true}),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
        .await
        .unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    let frame = text
        .split("\n\n")
        .next()
        .unwrap()
        .strip_prefix("data: ")
        .unwrap();
    let frame: serde_json::Value = serde_json::from_str(frame).unwrap();
    assert_eq!(frame["error"]["message"], "service unavailable");
    assert_eq!(frame["error"]["type"], "InternalServerError");
    assert_eq!(frame["error"]["code"], 503);
    assert!(text.contains("[DONE]"));
}

#[tokio::test]
async fn fenced_qwen_example_stays_literal_across_http_routes() {
    use crate::api_server::app::build_app;
    use crate::message::config::ApiKey;
    use serde_json::Value;

    let pieces = [
        "Example:\n`",
        "``xml\n<tool_",
        "call>\n<function=get_weather><parameter=city>Paris</parameter></function>\n</tool_call>\n``",
        "`",
    ];
    let example = pieces.concat();
    let messages = json!([{"role": "user", "content": "Show a weather tool example."}]);
    let schema = json!({"type": "object", "properties": {"city": {"type": "string"}}});
    let cases = [
        (
            "/v1/chat/completions",
            json!({"messages": messages, "tools": [{"type": "function", "function": {
                "name": "get_weather", "parameters": schema
            }}]}),
        ),
        (
            "/v1/responses",
            json!({"input": messages, "tools": [{"type": "function", "name": "get_weather",
                "parameters": schema
            }]}),
        ),
        (
            "/v1/messages",
            json!({"messages": messages, "max_tokens": 64, "tools": [{"name": "get_weather",
                "input_schema": schema
            }]}),
        ),
    ];

    for (path, request) in cases {
        for streaming in [false, true] {
            let (senders, mock) = mock_scheduler();
            let mut state = app_state(senders);
            let inner = Arc::get_mut(&mut state).unwrap();
            inner.chat_formatter = Some(chatml_formatter());
            Arc::get_mut(&mut inner.server_args)
                .unwrap()
                .tool_call_parser = Some("qwen3_coder".into());
            let mut body = request.clone();
            body["model"] = json!("model");
            body["stream"] = json!(streaming);
            let unary_text = example.clone();
            tokio::spawn(async move {
                let (rid, sink, _) = take_generate(&mock).await;
                if streaming {
                    for text in pieces {
                        sink.try_send(chunk(rid.as_str(), text, false)).unwrap();
                    }
                    sink.try_send(chunk(rid.as_str(), "", true)).unwrap();
                } else {
                    sink.try_send(chunk(rid.as_str(), &unary_text, true))
                        .unwrap();
                }
            });
            // The listener supplies the peer address used by the access log.
            let peer = std::net::SocketAddr::from(([127, 0, 0, 1], 1));
            let app = build_app(state, None, ApiKey::new(None))
                .layer(axum::Extension(axum::extract::ConnectInfo(peer)));
            let response = post_json(app, path, body).await;
            if response.status() != StatusCode::OK {
                let status = response.status();
                let error = axum::body::to_bytes(response.into_body(), 64 * 1024)
                    .await
                    .unwrap();
                panic!(
                    "{path}, stream={streaming}: {status} {}",
                    String::from_utf8_lossy(&error)
                );
            }

            if !streaming {
                let value = body_json(response).await;
                let text = match path {
                    "/v1/chat/completions" => {
                        let choice = &value["choices"][0];
                        assert_eq!(choice["finish_reason"], "stop");
                        assert!(choice["message"]["tool_calls"].is_null());
                        &choice["message"]["content"]
                    }
                    "/v1/responses" => {
                        assert_eq!(value["status"], "completed");
                        assert_eq!(value["output"].as_array().unwrap().len(), 1);
                        assert_eq!(value["output"][0]["type"], "message");
                        &value["output"][0]["content"][0]["text"]
                    }
                    _ => {
                        assert_eq!(value["stop_reason"], "end_turn");
                        assert_eq!(value["content"].as_array().unwrap().len(), 1);
                        assert_eq!(value["content"][0]["type"], "text");
                        &value["content"][0]["text"]
                    }
                };
                assert_eq!(text.as_str(), Some(example.as_str()), "{path} unary");
                continue;
            }

            let bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
                .await
                .unwrap();
            let wire = std::str::from_utf8(&bytes).unwrap();
            let events: Vec<Value> = wire
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|data| *data != "[DONE]")
                .map(|data| serde_json::from_str(data).unwrap())
                .collect();
            let terminal = events.last().unwrap();
            let text: String = match path {
                "/v1/chat/completions" => {
                    assert!(wire.trim_end().ends_with("data: [DONE]"));
                    assert_eq!(terminal["choices"][0]["finish_reason"], "stop");
                    events
                        .iter()
                        .filter_map(|event| {
                            let delta = &event["choices"][0]["delta"];
                            assert!(delta["tool_calls"].is_null(), "{event}");
                            delta["content"].as_str()
                        })
                        .collect()
                }
                "/v1/responses" => {
                    assert_eq!(terminal["type"], "response.completed");
                    assert_eq!(terminal["response"]["status"], "completed");
                    events
                        .iter()
                        .filter_map(|event| {
                            let kind = event["type"].as_str().unwrap();
                            assert!(
                                !kind.starts_with("response.function_call_arguments."),
                                "{event}"
                            );
                            assert_ne!(event["item"]["type"], "function_call");
                            (kind == "response.output_text.delta")
                                .then(|| event["delta"].as_str().unwrap())
                        })
                        .collect()
                }
                _ => {
                    assert_eq!(terminal["type"], "message_stop");
                    let finish = events
                        .iter()
                        .find(|event| event["type"] == "message_delta")
                        .unwrap();
                    assert_eq!(finish["delta"]["stop_reason"], "end_turn");
                    events
                        .iter()
                        .filter_map(|event| {
                            assert_ne!(event["content_block"]["type"], "tool_use");
                            assert_ne!(event["delta"]["type"], "input_json_delta");
                            event["delta"]["text"].as_str()
                        })
                        .collect()
                }
            };
            assert_eq!(text, example, "{path} SSE");
        }
    }
}
