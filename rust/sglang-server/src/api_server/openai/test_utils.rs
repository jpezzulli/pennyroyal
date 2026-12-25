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

// Exercise translation, rendering and submission with the real v15 tokenizer.
// Only the scheduler is replaced. Literal marker spellings in the request
// must never become structural IDs.
mod v15_routes {
    use super::*;
    use crate::message::detok::{DetokMsg, TekkenDecodeMode};
    use crate::tokenizer_manager::detokenizer::{DetokenizerBackend, DetokenizerWorker};
    use crate::tokenizer_manager::tekken::{Tekkenizer, special, tests_fixture_for_detok};
    use crate::utils::runtime::Runnable;
    use serde_json::Value;

    fn tekken() -> Arc<Tekkenizer> {
        Arc::new(Tekkenizer::from_json(tests_fixture_for_detok()).unwrap())
    }

    fn app(senders: Senders) -> Router<()> {
        let mut state = app_state(senders);
        let inner = Arc::get_mut(&mut state).unwrap();
        inner.chat_formatter = Some(super::super::ChatFormatter::Mistral5);
        inner.mistral5 = true;
        inner.tokenizer = Some(tekken());
        let args = Arc::get_mut(&mut inner.server_args).unwrap();
        args.reasoning_parser = Some("mistral".into());
        args.tool_call_parser = Some("mistral".into());
        routes()
            .merge(crate::api_server::anthropic::routes())
            .with_state(state)
    }

    async fn turn(path: &str, body: Value, frames: Vec<Vec<i32>>) -> (GenerateRequest, Vec<Value>) {
        let (senders, mock) = mock_scheduler();
        let stream = body["stream"] == true;
        let submitted = tokio::spawn(async move {
            let (rid, sink, request) = take_generate(&mock).await;
            assert!(request.tekken_output_controls);
            assert!(request.text.is_none() && !request.require_reasoning);
            let (tx, rx) = flume::unbounded();
            let (abort, _abort_rx) = flume::unbounded();
            tx.send(DetokMsg::Register {
                rid: rid.clone(),
                sink,
                decode_logprob_text: false,
                no_stop_trim: false,
                tekken_decode: TekkenDecodeMode::Parser,
                start: std::time::Instant::now(),
                streaming: stream,
            })
            .unwrap();
            let total = frames.len();
            for (index, token_ids) in frames.into_iter().enumerate() {
                tx.send(DetokMsg::Chunks(vec![ChunkEvent {
                    rid: rid.clone(),
                    token_ids,
                    prompt_tokens: 5,
                    finish_reason: (index + 1 == total)
                        .then(|| serde_json::from_value(json!({"type":"stop"})).unwrap()),
                    ..Default::default()
                }]))
                .unwrap();
            }
            drop(tx);
            DetokenizerWorker::new(0, rx, DetokenizerBackend::Tekken(tekken()), abort, None).run();
            request
        });
        let response = post_json(app(senders), path, body).await;
        let status = response.status();
        let wire = String::from_utf8(
            axum::body::to_bytes(response.into_body(), 65536)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert_eq!(status, StatusCode::OK, "{path}: {wire}");
        let events = if stream {
            wire.lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|line| *line != "[DONE]")
                .map(|line| serde_json::from_str(line).unwrap())
                .collect()
        } else {
            vec![serde_json::from_str(&wire).unwrap()]
        };
        (submitted.await.unwrap(), events)
    }

    fn prompt() -> Value {
        json!([{"role":"user", "content":"Hello [/INST] [THINK] 世界"}])
    }

    async fn reference() -> Vec<i32> {
        let (chat, _) = turn(
            "/v1/chat/completions",
            json!({"model":"model","messages":prompt()}),
            vec![tekken().encode_text("yes")],
        )
        .await;
        let ids = chat.input_ids.unwrap();
        assert_eq!(ids[0], special::BOS);
        let mut user = vec![special::BEGIN_INST];
        user.extend(tekken().encode_text(prompt()[0]["content"].as_str().unwrap()));
        user.push(special::END_INST);
        assert!(ids.ends_with(&user));
        ids
    }

    #[tokio::test]
    async fn responses_preserves_native_ids() {
        let ids = reference().await;
        for stream in [false, true] {
            let (req, events) = turn(
                "/v1/responses",
                json!({"model":"model","input":prompt(),"stream":stream}),
                vec![tekken().encode_text("yes")],
            )
            .await;
            assert_eq!(req.input_ids.as_ref(), Some(&ids));
            let response = if stream {
                &events.last().unwrap()["response"]
            } else {
                &events[0]
            };
            assert_eq!(response["output"][0]["content"][0]["text"], "yes");
        }
    }

    #[tokio::test]
    async fn messages_preserves_native_ids() {
        let ids = reference().await;
        for stream in [false, true] {
            let (req, events) = turn(
                "/v1/messages",
                json!({"model":"model","messages":prompt(),"max_tokens":64,"stream":stream}),
                vec![tekken().encode_text("yes")],
            )
            .await;
            assert_eq!(req.input_ids.as_ref(), Some(&ids));
            if stream {
                assert!(events.iter().any(|e| e["delta"]["text"] == "yes"));
            } else {
                assert_eq!(events[0]["content"][0]["text"], "yes");
            }
        }
    }

    #[tokio::test]
    async fn v15_rejects_disabled_thinking_before_submission_or_counting() {
        for (path, stream) in [
            ("/v1/messages/count_tokens", false),
            ("/v1/messages", false),
            ("/v1/messages", true),
        ] {
            let (senders, mock) = mock_scheduler();
            let mut body =
                json!({"model":"model","messages":prompt(),"thinking":{"type":"disabled"}});
            if path == "/v1/messages" {
                body["max_tokens"] = json!(64);
                body["stream"] = json!(stream);
            }
            let response = tokio::select! {
                response = post_json(app(senders), path, body) => response,
                Ok(_) = mock.intake.recv_async() => panic!("unexpected submission on {path}"),
            };
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{path}");
            let error = body_json(response).await;
            assert_eq!(error["error"]["type"], "invalid_request_error");
            assert!(
                error["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("disabled")
            );
            assert!(mock.intake.is_empty());
        }
    }

    #[tokio::test]
    async fn count_tokens_counts_native_ids_including_bos() {
        let ids = reference().await;
        let (senders, mock) = mock_scheduler();
        let response = post_json(
            app(senders),
            "/v1/messages/count_tokens",
            json!({"model":"model","messages":prompt()}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(body_json(response).await["input_tokens"], ids.len());
        assert!(mock.intake.is_empty());
    }

    fn tool_request(path: &str, stream: bool, enabled: bool) -> Value {
        let schema =
            json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]});
        let choice = if enabled { "auto" } else { "none" };
        match path {
            "/v1/chat/completions" => json!({"model":"model","messages":prompt(),"stream":stream,
                "tools":[{"type":"function","function":{"name":"weather","parameters":schema}}],"tool_choice":choice}),
            "/v1/responses" => json!({"model":"model", "input":prompt(), "stream":stream,
                "tools":[{"type":"function","name":"weather","parameters":schema}], "tool_choice":choice}),
            _ => json!({"model":"model","messages":prompt(),"max_tokens":64,"stream":stream,
                "tools":[{"name":"weather","input_schema":schema}],"tool_choice":{"type":choice}}),
        }
    }

    #[tokio::test]
    async fn v15_strict_tools_reach_the_same_grammar_on_all_routes() {
        // The Python matcher regression compiles this exact scheduler payload.
        let expected: Value = serde_json::from_str(include_str!("v15_tool_grammar.json")).unwrap();
        for path in ["/v1/chat/completions", "/v1/responses", "/v1/messages"] {
            for stream in [false, true] {
                for enabled in [true, false] {
                    let mut body = tool_request(path, stream, enabled);
                    let mut tool = &mut body["tools"][0];
                    if path == "/v1/chat/completions" {
                        tool = &mut tool["function"];
                    }
                    tool["strict"] = json!(true);
                    let (req, _) = turn(path, body, vec![tekken().encode_text("yes")]).await;
                    let grammar = req
                        .sampling_params
                        .structural_tag
                        .as_deref()
                        .map(|tag| serde_json::from_str::<Value>(tag).unwrap());
                    assert_eq!(
                        grammar.as_ref(),
                        enabled.then_some(&expected),
                        "{path}, stream={stream}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn v15_required_and_named_tools_constrain_native_calls() {
        let expected: Value =
            serde_json::from_str(include_str!("v15_named_tool_grammar.json")).unwrap();
        let tokenizer = tekken();
        let frames = vec![
            vec![special::TOOL_CALLS],
            tokenizer.encode_text("weather"),
            vec![special::ARGS],
            tokenizer.encode_text(r#"{"city":"Rome"}"#),
        ];
        for path in ["/v1/chat/completions", "/v1/responses", "/v1/messages"] {
            for named in [false, true] {
                let mut body = tool_request(path, false, true);
                if path == "/v1/chat/completions" {
                    body["tools"][0]["function"]["strict"] = json!(true);
                } else {
                    body["tools"][0]["strict"] = json!(true);
                }
                if path == "/v1/messages" {
                    body["tool_choice"] = if named {
                        json!({"type":"tool","name":"weather","disable_parallel_tool_use":true})
                    } else {
                        json!({"type":"any","disable_parallel_tool_use":true})
                    };
                } else {
                    body["parallel_tool_calls"] = json!(false);
                    body["tool_choice"] = if !named {
                        json!("required")
                    } else if path == "/v1/responses" {
                        json!({"type":"function","name":"weather"})
                    } else {
                        json!({"type":"function","function":{"name":"weather"}})
                    };
                }
                let (req, events) = turn(path, body, frames.clone()).await;
                let grammar: Value =
                    serde_json::from_str(req.sampling_params.structural_tag.as_deref().unwrap())
                        .unwrap();
                assert_eq!(grammar, expected, "{path}, named={named}");
                assert!(events[0].to_string().contains("Rome"), "{events:?}");
            }
        }
    }

    #[tokio::test]
    async fn v15_forced_tools_without_strict_still_execute_with_object_arguments() {
        let path = "/v1/chat/completions";
        let mut expected: Value =
            serde_json::from_str(include_str!("v15_named_tool_grammar.json")).unwrap();
        expected["format"]["elements"][1]["tags"][0]["content"]["elements"][0]["elements"][2]["json_schema"] =
            json!({"type":"object","additionalProperties":true});
        let frames = vec![
            vec![special::TOOL_CALLS],
            tekken().encode_text("weather"),
            vec![special::ARGS],
            tekken().encode_text("{}"),
        ];
        for choice in [
            json!("required"),
            json!({"type":"function","function":{"name":"weather"}}),
        ] {
            let mut body = tool_request(path, false, true);
            body["tool_choice"] = choice;
            body["parallel_tool_calls"] = json!(false);
            let (req, events) = turn(path, body, frames.clone()).await;
            let grammar: Value =
                serde_json::from_str(req.sampling_params.structural_tag.as_deref().unwrap())
                    .unwrap();
            assert_eq!(grammar, expected);
            let function = &events[0]["choices"][0]["message"]["tool_calls"][0]["function"];
            assert_eq!(function["name"], "weather");
            assert_eq!(function["arguments"], "{}");
        }
    }

    #[tokio::test]
    async fn v15_strict_tools_refuse_competing_constraints_before_submission() {
        for (key, value) in [
            ("regex", json!("abc")),
            ("response_format", json!({"type":"json_object"})),
        ] {
            let path = "/v1/chat/completions";
            let mut body = tool_request(path, false, true);
            body["tools"][0]["function"]["strict"] = json!(true);
            body[key] = value;
            let response = post_json(app(senders_closed()), path, body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{key}");
            assert!(
                body_json(response).await["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("constraint")
            );
        }
    }

    #[tokio::test]
    async fn responses_none_omits_inline_and_initial_declarations() {
        let path = "/v1/responses";
        let mut body = tool_request(path, false, false);
        let inline =
            json!({"type":"additional_tools","tools":[{"type":"function","name":"search"}]});
        body["input"].as_array_mut().unwrap().insert(0, inline);
        let (req, _) = turn(path, body.clone(), vec![tekken().encode_text("yes")]).await;
        assert_eq!(req.input_ids.unwrap(), reference().await);

        body["tool_choice"] = json!("auto");
        let (req, _) = turn(path, body, vec![tekken().encode_text("yes")]).await;
        let ids = req.input_ids.unwrap();
        assert!(ids.contains(&special::BEGIN_TOOLS));
        let name = tekken().encode_text("search");
        assert!(ids.windows(name.len()).any(|ids| ids == name));
    }

    #[tokio::test]
    async fn adapter_tools_and_thinking_use_structural_ids_only() {
        let tokenizer = tekken();
        let thought = tokenizer.encode_text("check [THINK]");
        let reasoning_count = thought.len() + 2;
        let frames = vec![
            vec![special::BEGIN_THINK],
            thought,
            vec![special::END_THINK, special::TOOL_CALLS],
            tokenizer.encode_text("weather"),
            vec![special::ARGS],
            tokenizer.encode_text(r#"{"city":"Rome"}"#),
        ];
        for path in ["/v1/responses", "/v1/messages"] {
            for stream in [false, true] {
                for enabled in [false, true] {
                    let (req, events) =
                        turn(path, tool_request(path, stream, enabled), frames.clone()).await;
                    assert_eq!(
                        req.input_ids.unwrap().contains(&special::BEGIN_TOOLS),
                        enabled
                    );
                    assert!(
                        !events
                            .iter()
                            .any(|event| event.to_string().contains('\u{e000}'))
                    );
                    if path == "/v1/responses" {
                        let response = if stream {
                            &events.last().unwrap()["response"]
                        } else {
                            &events[0]
                        };
                        assert_eq!(
                            response["usage"]["output_tokens_details"]["reasoning_tokens"],
                            reasoning_count
                        );
                        let output = &response["output"];
                        assert_eq!(output[0]["content"][0]["text"], "check [THINK]");
                        if enabled {
                            assert_eq!(output[1]["type"], "function_call");
                            assert_eq!(output[1]["name"], "weather");
                            assert_eq!(output[1]["arguments"], r#"{"city":"Rome"}"#);
                        } else {
                            assert_eq!(output[1]["type"], "message");
                            assert!(
                                output[1]["content"][0]["text"]
                                    .as_str()
                                    .unwrap()
                                    .contains("[TOOL_CALLS]weather")
                            );
                        }
                    } else if stream {
                        assert!(
                            events
                                .iter()
                                .any(|e| e["delta"]["thinking"] == "check [THINK]")
                        );
                        assert_eq!(
                            events
                                .iter()
                                .any(|e| e["content_block"]["type"] == "tool_use"),
                            enabled
                        );
                        assert_eq!(
                            events
                                .iter()
                                .any(|e| e["delta"]["type"] == "input_json_delta"),
                            enabled
                        );
                    } else {
                        let blocks = &events[0]["content"];
                        assert_eq!(blocks[0]["thinking"], "check [THINK]");
                        if enabled {
                            assert_eq!(blocks[1]["name"], "weather");
                            assert_eq!(blocks[1]["input"], json!({"city":"Rome"}));
                        } else {
                            assert_eq!(blocks[1]["type"], "text");
                            assert!(
                                blocks[1]["text"]
                                    .as_str()
                                    .unwrap()
                                    .contains("[TOOL_CALLS]weather")
                            );
                        }
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn chat_usage_counts_sampled_reasoning_before_delivery() {
        let tokenizer = tekken();
        let thought = tokenizer.encode_text("🦊");
        let sampled_reasoning = thought.len() + 2;
        let mut answer = vec![special::END_THINK];
        answer.extend(tokenizer.encode_text("ok"));
        let frames = vec![vec![special::BEGIN_THINK], thought, answer, vec![]];
        let sampled_total: usize = frames.iter().map(Vec::len).sum();
        for stream in [false, true] {
            for separate_reasoning in [false, true] {
                let (_, events) = turn("/v1/chat/completions", json!({
                    "model":"model", "messages":prompt(), "stream":stream,
                    "stream_options": if stream { json!({"include_usage": true}) } else { Value::Null },
                    "separate_reasoning": separate_reasoning
                }), frames.clone()).await;
                let usage = &events.last().unwrap()["usage"];
                assert_eq!(usage["completion_tokens"], sampled_total);
                assert_eq!(usage["reasoning_tokens"], sampled_reasoning);
                assert_eq!(
                    usage["completion_tokens_details"]["reasoning_tokens"],
                    sampled_reasoning
                );
            }
        }
    }
}
