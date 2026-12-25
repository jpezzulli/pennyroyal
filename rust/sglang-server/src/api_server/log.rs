//! HTTP access logging, content-matching the Python server's uvicorn access
//! log. Gated exactly like uvicorn's (`--log-level-http warning` turns it off,
//! see `ServerArgs::http_access_log_enabled`); when disabled the middleware is
//! not installed at all — zero cost.
//!
//! Successful GET polls of exactly `/metrics` or `/metrics/` without a query
//! are aggregated: the first is logged normally, then a count and actual
//! elapsed-time summary is logged about once per minute while polls continue.
//! There is no timer or shutdown flush, so a final partial window remains
//! pending until another successful poll. `--suppress-metrics-access-log`
//! instead suppresses every successful GET of exactly those paths, including
//! query variants, without updating the counters. Non-200 responses and every
//! other request are still logged individually.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::{ConnectInfo, State};
use axum::http::{Method, StatusCode};
use axum::{Router, response::Response};

use crate::message::config::ServerArgs;

const METRICS_REPORT_INTERVAL: Duration = Duration::from_secs(60);

#[derive(Default)]
struct MetricsLogState {
    count: u64,
    window_start: Option<Instant>,
}

/// Install the access-log middleware when `server_args` enables it; identity
/// otherwise (the layer is never installed, so disabled stays zero-cost).
pub(super) fn apply(app: Router, server_args: &ServerArgs) -> Router {
    if server_args.http_access_log_enabled() {
        app.layer(axum::middleware::from_fn_with_state(
            (
                Arc::new(Mutex::new(MetricsLogState::default())),
                server_args.suppress_metrics_access_log,
            ),
            access_log,
        ))
    } else {
        app
    }
}

/// Logged requests use uvicorn's
/// `127.0.0.1:54232 - "GET /model_info HTTP/1.1" 200 OK` format. Logging happens
/// when the response head is ready (stream start for SSE), as before.
async fn access_log(
    State((state, suppress_metrics)): State<(Arc<Mutex<MetricsLogState>>, bool)>,
    ConnectInfo(peer): ConnectInfo<std::net::SocketAddr>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let method = req.method().clone();
    let uri = req.uri().clone();
    let version = req.version();
    let metrics_request = method == Method::GET && matches!(uri.path(), "/metrics" | "/metrics/");
    let res = next.run(req).await;
    let status = res.status();

    // Suppression bypasses the aggregation state entirely, including queries.
    if suppress_metrics && metrics_request && status == StatusCode::OK {
        return res;
    }

    let metrics_poll = metrics_request && uri.query().is_none();
    if metrics_poll && status == StatusCode::OK {
        let mut state = state.lock().unwrap();
        let now = Instant::now();
        if let Some(start) = state.window_start {
            state.count += 1;
            let elapsed = now.duration_since(start);
            if elapsed >= METRICS_REPORT_INTERVAL {
                let count = state.count;
                state.count = 0;
                state.window_start = Some(now);
                drop(state);
                tracing::info!("metrics polls: {count} in {:.3}s", elapsed.as_secs_f64());
            }
            return res;
        }
        // The first success is logged normally; later polls are counted.
        state.window_start = Some(now);
    }

    tracing::info!(
        "{peer} - \"{method} {uri} {version:?}\" {} {}",
        status.as_u16(),
        status.canonical_reason().unwrap_or("")
    );
    res
}
