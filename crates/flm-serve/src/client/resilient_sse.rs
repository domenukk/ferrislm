//! Resilient SSE stream reader with `Last-Event-ID` / `x-flm-resume-completion-id` reconnect
//! and transparent multi-member `gzip` decompression (`L104.A.1`, `P1-5`, `P2-4`).

#![forbid(unsafe_code)]
#![cfg(not(target_arch = "wasm32"))]

use futures::StreamExt as _;

use super::{
    backend::{RemoteBackend, elapsed_millis_u64},
    error::RemoteClientError,
    gzip_stream::into_decoded_sse_byte_stream,
    stream::{
        RemoteStream, RemoteTokenEvent, SseLineDecoder, decode_chunk_to_events,
        wrap_platform_stream,
    },
};

pub(super) struct ResilientSseStreamState {
    pub(super) backend: RemoteBackend,
    pub(super) url: String,
    pub(super) body: String,
    pub(super) byte_stream: futures::stream::BoxStream<'static, Result<Vec<u8>, RemoteClientError>>,
    pub(super) decoder: SseLineDecoder,
    pub(super) done: bool,
    pub(super) pending: std::collections::VecDeque<RemoteTokenEvent>,
    pub(super) completion_id: Option<String>,
    pub(super) events_emitted: u64,
    pub(super) attempt: u32,
    pub(super) prev_delay_ms: u64,
    pub(super) start_instant: tokio::time::Instant,
    pub(super) idle_timeout: std::time::Duration,
    pub(super) upload_and_ttft_timeout: std::time::Duration,
}

pub(super) fn create_resilient_remote_event_stream(
    state: ResilientSseStreamState,
) -> RemoteStream<Result<RemoteTokenEvent, RemoteClientError>> {
    let stream = futures::stream::unfold(state, next_resilient_sse_step);
    wrap_platform_stream(stream)
}

async fn try_reconnect_sse_stream(st: &mut ResilientSseStreamState) -> bool {
    let resume_id = st
        .decoder
        .last_event_id()
        .map(ToOwned::to_owned)
        .or_else(|| {
            if st.events_emitted > 0 {
                st.completion_id
                    .as_ref()
                    .map(|cid| format!("{cid}:{}", st.events_emitted))
            } else {
                None
            }
        });
    if resume_id.is_none() && st.events_emitted > 0 {
        return false;
    }

    let policy = st.backend.config().retry_policy;
    loop {
        let elapsed_ms = elapsed_millis_u64(st.start_instant);
        let seed = elapsed_ms
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(u64::from(st.attempt));
        let Some(delay_ms) =
            policy.compute_next_delay_ms(st.attempt, st.prev_delay_ms, elapsed_ms, None, seed)
        else {
            return false;
        };
        st.attempt = st.attempt.saturating_add(1);
        st.prev_delay_ms = delay_ms;
        if delay_ms > 0 {
            tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
        }

        let mut req = st
            .backend
            .apply_auth(st.backend.http_client().post(&st.url))
            .body(st.body.clone());
        if let Some(ref last_id) = resume_id {
            req = req.header(crate::api::chat_stream::HEADER_LAST_EVENT_ID, last_id);
        }
        if let Some(ref cid) = st.completion_id {
            req = req.header(crate::api::replay_hub::HEADER_RESUME_COMPLETION_ID, cid);
        }
        let resp = match tokio::time::timeout(st.upload_and_ttft_timeout, req.send()).await {
            Ok(Ok(resp)) => resp,
            Ok(Err(err)) => {
                tracing::debug!(error = %err, attempt = st.attempt, "SSE reconnect request failed");
                continue;
            }
            Err(_elapsed) => {
                tracing::debug!(attempt = st.attempt, "SSE reconnect request timed out");
                continue;
            }
        };
        let status_code = resp.status().as_u16();
        if matches!(
            status_code,
            400 | 401 | 402 | 403 | 404 | 405 | 406 | 409 | 410 | 413 | 414 | 415 | 422 | 431 | 451
        ) {
            tracing::debug!(
                status = status_code,
                completion_id = ?st.completion_id,
                "SSE stream reconnect rejected with non-retryable status; halting reconnect"
            );
            return false;
        }
        if !resp.status().is_success() {
            tracing::debug!(
                status = status_code,
                attempt = st.attempt,
                "SSE reconnect received retryable non-success status"
            );
            continue;
        }
        if let Some(ref expected_cid) = st.completion_id
            && let Some(resp_cid_hdr) = resp
                .headers()
                .get(crate::api::chat_stream::HEADER_COMPLETION_ID)
                .or_else(|| {
                    resp.headers()
                        .get(crate::api::chat_stream::HEADER_STREAM_ID)
                })
        {
            let Ok(resp_cid_str) = resp_cid_hdr.to_str() else {
                tracing::warn!(
                    expected = %expected_cid,
                    "Refusing SSE reconnect response with non-UTF-8 completion ID header"
                );
                return false;
            };
            if !resp_cid_str.trim().is_empty() && resp_cid_str.trim() != expected_cid {
                tracing::warn!(
                    expected = %expected_cid,
                    got = %resp_cid_str.trim(),
                    "Refusing cross-completion SSE reconnect response"
                );
                return false;
            }
        }
        st.decoder.reset_for_reconnect();
        st.byte_stream = into_decoded_sse_byte_stream(resp);
        return true;
    }
}

async fn next_resilient_sse_step(
    mut st: ResilientSseStreamState,
) -> Option<(
    Result<RemoteTokenEvent, RemoteClientError>,
    ResilientSseStreamState,
)> {
    if let Some(ev) = st.pending.pop_front() {
        st.events_emitted = st.events_emitted.saturating_add(1);
        return Some((Ok(ev), st));
    }
    if st.done {
        return None;
    }

    loop {
        let next_chunk = tokio::time::timeout(st.idle_timeout, st.byte_stream.next()).await;
        match next_chunk {
            Ok(Some(Ok(chunk_bytes))) => {
                if let Err(e) = decode_chunk_to_events(
                    chunk_bytes.as_slice(),
                    &mut st.decoder,
                    &mut st.done,
                    &mut st.pending,
                ) {
                    st.done = true;
                    return Some((Err(e), st));
                }
                if let Some(ev) = st.pending.pop_front() {
                    st.events_emitted = st.events_emitted.saturating_add(1);
                    return Some((Ok(ev), st));
                }
                if st.done {
                    return None;
                }
            }
            Ok(Some(Err(RemoteClientError::Http(req_err)))) => {
                if try_reconnect_sse_stream(&mut st).await {
                    continue;
                }
                st.done = true;
                return Some((Err(RemoteClientError::Http(req_err)), st));
            }
            Ok(Some(Err(fatal_err))) => {
                st.done = true;
                return Some((Err(fatal_err), st));
            }
            Err(_idle_elapsed) => {
                if try_reconnect_sse_stream(&mut st).await {
                    continue;
                }
                st.done = true;
                return Some((
                    Err(RemoteClientError::HttpStatus {
                        status: 408,
                        message: format!(
                            "SSE chunk idle timeout after {} ms",
                            st.idle_timeout.as_millis()
                        ),
                        error_response: None,
                    }),
                    st,
                ));
            }
            Ok(None) => {
                match st.decoder.take_trailing_done_or_discard() {
                    Ok(true) => {
                        st.done = true;
                        st.events_emitted = st.events_emitted.saturating_add(1);
                        return Some((
                            Ok(RemoteTokenEvent::Done {
                                finish_reason: None,
                            }),
                            st,
                        ));
                    }
                    Ok(false) => {}
                    Err(trunc_err) => {
                        if try_reconnect_sse_stream(&mut st).await {
                            continue;
                        }
                        st.done = true;
                        return Some((Err(trunc_err), st));
                    }
                }
                if st.done {
                    return None;
                }
                if try_reconnect_sse_stream(&mut st).await {
                    continue;
                }
                st.done = true;
                return Some((
                    Err(RemoteClientError::StreamTruncated(
                        "Remote SSE stream reached EOF before [DONE]".to_owned(),
                    )),
                    st,
                ));
            }
        }
    }
}
