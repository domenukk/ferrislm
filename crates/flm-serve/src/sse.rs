//! Server-Sent Events (SSE) stream framing, serialization, and keepalive management.
//!
//! Enforces `docs/design/serve.md` §16.6 and TODO L14.5, L14.21: standard SSE framing (`data: ...\n\n`),
//! keepalive frames, terminal `[DONE]` marker, and cancellation on client disconnect.

#![forbid(unsafe_code)]

use std::{
    io::{self, Write},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use serde::Serialize;

use crate::names;

/// RAII guard setting a shared atomic cancellation token to true upon being dropped.
#[derive(Debug, Clone)]
pub struct CancelOnDrop(pub Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Format and serialize an SSE event chunk into a wire-ready string.
///
/// # Errors
/// Returns an [`io::Error`] if JSON serialization fails.
pub fn format_sse_event<T: Serialize>(data: &T) -> io::Result<String> {
    let json =
        serde_json::to_string(data).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let mut out = String::with_capacity(names::SSE_DATA_PREFIX.len() + json.len() + 2);
    out.push_str(names::SSE_DATA_PREFIX);
    out.push_str(&json);
    out.push('\n');
    out.push('\n');
    Ok(out)
}

/// Write a serialized SSE event chunk to a stream and flush.
///
/// # Errors
/// Returns an [`io::Error`] if formatting or writing to the stream fails.
pub fn send_sse_event<T: Serialize, W: Write>(writer: &mut W, data: &T) -> io::Result<()> {
    let payload = format_sse_event(data)?;
    writer.write_all(payload.as_bytes())?;
    writer.flush()?;
    Ok(())
}

/// Write the standard SSE completion marker (`data: [DONE]\n\n`) to a stream and flush.
///
/// # Errors
/// Returns an [`io::Error`] if writing to the stream fails.
pub fn send_sse_done<W: Write>(writer: &mut W) -> io::Result<()> {
    writer.write_all(names::SSE_DONE_MARKER.as_bytes())?;
    writer.flush()?;
    Ok(())
}

/// Write an SSE keepalive comment line (`: keepalive\n\n`) to prevent connection timeouts.
///
/// # Errors
/// Returns an [`io::Error`] if writing to the stream fails.
pub fn send_sse_keepalive<W: Write>(writer: &mut W) -> io::Result<()> {
    writer.write_all(names::SSE_KEEPALIVE_MARKER.as_bytes())?;
    writer.flush()?;
    Ok(())
}

/// Format a named SSE event (`event: <event_name>\ndata: <json>\n\n`) (`L92.B.2`).
///
/// # Errors
/// Returns an [`io::Error`] if `event_name` contains CR/LF characters or JSON serialization fails.
pub fn format_sse_named_event<T: Serialize>(event_name: &str, data: &T) -> io::Result<String> {
    if event_name.contains(['\r', '\n']) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "SSE event name must not contain CR or LF characters",
        ));
    }
    let json =
        serde_json::to_string(data).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(format!(
        "event: {event_name}\n{}{json}\n\n",
        names::SSE_DATA_PREFIX
    ))
}

/// Write a named SSE event (`event: <event_name>\ndata: <json>\n\n`) to `writer` and flush (`L92.B.2`).
///
/// # Errors
/// Returns an [`io::Error`] if serialization or writing fails.
pub fn send_sse_named_event<T: Serialize, W: Write>(
    writer: &mut W,
    event_name: &str,
    data: &T,
) -> io::Result<()> {
    let frame = format_sse_named_event(event_name, data)?;
    writer.write_all(frame.as_bytes())?;
    writer.flush()?;
    Ok(())
}

/// Format a [`flm_chat::ChatEvent`] (`TerminalBlockStarted`, `TerminalOutputDelta`, `TerminalBlockFinished`, etc.)
/// into a named SSE frame (`event: <event_type>\ndata: <json>\n\n`) (`L92.B.2`).
///
/// # Errors
/// Returns an [`io::Error`] if JSON serialization fails.
#[cfg(not(target_arch = "wasm32"))]
pub fn format_chat_event_sse(event: &flm_chat::ChatEvent) -> io::Result<String> {
    format_sse_named_event(event.event_type(), event)
}

/// Default bounded poll slice (`10 ms`) while waiting for a full streaming `mpsc::Sender` channel.
#[cfg(not(target_arch = "wasm32"))]
pub const STREAM_BACKPRESSURE_POLL_SLICE: std::time::Duration =
    std::time::Duration::from_millis(10);

/// Maximum wall-clock wait (`30 s`) before aborting a wedged/unresponsive streaming receiver.
#[cfg(not(target_arch = "wasm32"))]
pub const MAX_STREAM_BACKPRESSURE_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

/// Outcome returned by [`send_blocking_with_bounded_backpressure`].
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BackpressureSendOutcome {
    /// Item was enqueued onto `tx`.
    Sent,
    /// `is_cancelled` became `true` before or during enqueue.
    Cancelled,
    /// Receiver closed `tx`.
    Closed,
    /// Channel stayed `Full` past `max_wait` (stalled slow-reader protection).
    TimedOut,
}

/// Attempts to enqueue `item` onto `tx` from a synchronous/blocking generation callback with
/// `poll_slice` backpressure sleeps, `is_cancelled` polling, and a hard `max_wait` deadline.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn send_blocking_with_bounded_backpressure<T>(
    tx: &tokio::sync::mpsc::Sender<T>,
    mut item: T,
    poll_slice: std::time::Duration,
    max_wait: std::time::Duration,
    mut is_cancelled: impl FnMut() -> bool,
) -> BackpressureSendOutcome {
    let start = std::time::Instant::now();
    loop {
        if is_cancelled() {
            return BackpressureSendOutcome::Cancelled;
        }
        match tx.try_send(item) {
            Ok(()) => return BackpressureSendOutcome::Sent,
            Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => {
                return BackpressureSendOutcome::Closed;
            }
            Err(tokio::sync::mpsc::error::TrySendError::Full(returned)) => {
                if start.elapsed() >= max_wait {
                    return BackpressureSendOutcome::TimedOut;
                }
                item = returned;
                std::thread::sleep(poll_slice);
            }
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod backpressure_tests {
    use std::time::Duration;

    use super::{BackpressureSendOutcome, send_blocking_with_bounded_backpressure};

    #[test]
    fn bounded_backpressure_handles_sent_closed_cancelled_and_timeout() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<u32>(1);
        assert_eq!(
            send_blocking_with_bounded_backpressure(
                &tx,
                1,
                Duration::from_millis(1),
                Duration::from_millis(10),
                || false,
            ),
            BackpressureSendOutcome::Sent
        );
        assert_eq!(
            send_blocking_with_bounded_backpressure(
                &tx,
                2,
                Duration::from_millis(1),
                Duration::from_millis(5),
                || false,
            ),
            BackpressureSendOutcome::TimedOut
        );
        assert_eq!(
            send_blocking_with_bounded_backpressure(
                &tx,
                3,
                Duration::from_millis(1),
                Duration::from_millis(10),
                || true,
            ),
            BackpressureSendOutcome::Cancelled
        );
        assert_eq!(rx.try_recv().ok(), Some(1));
        drop(rx);
        assert_eq!(
            send_blocking_with_bounded_backpressure(
                &tx,
                4,
                Duration::from_millis(1),
                Duration::from_millis(10),
                || false,
            ),
            BackpressureSendOutcome::Closed
        );
    }
}
