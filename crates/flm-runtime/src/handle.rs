//! Cancellable generation handle returned from runtime submission.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use flm_agent::TurnId;
use tokio::sync::mpsc;

use crate::types::TokenEvent;

/// Handle representing an active or enqueued generation stream.
///
/// Dropping this handle triggers immediate cancellation of the generation
/// on the worker thread within at most one token boundary.
#[derive(Debug)]
#[must_use = "dropping the handle cancels the generation"]
pub struct GenerationHandle {
    turn_id: TurnId,
    events: mpsc::Receiver<TokenEvent>,
    cancel_token: Arc<AtomicBool>,
}

impl GenerationHandle {
    /// Construct a new `GenerationHandle`.
    pub const fn new(
        turn_id: TurnId,
        events: mpsc::Receiver<TokenEvent>,
        cancel_token: Arc<AtomicBool>,
    ) -> Self {
        Self {
            turn_id,
            events,
            cancel_token,
        }
    }

    /// Return the turn identifier associated with this generation.
    #[must_use]
    pub const fn turn_id(&self) -> &TurnId {
        &self.turn_id
    }

    /// Access the shared atomic cancellation token.
    #[must_use]
    pub const fn cancel_token(&self) -> &Arc<AtomicBool> {
        &self.cancel_token
    }

    /// Asynchronously receive the next token event from the stream.
    pub async fn recv(&mut self) -> Option<TokenEvent> {
        self.events.recv().await
    }

    /// Synchronously receive the next token event from the stream without requiring or conflicting with a Tokio runtime.
    pub fn blocking_recv(&mut self) -> Option<TokenEvent> {
        let waker = std::task::Waker::from(Arc::new(ThreadWaker {
            thread: std::thread::current(),
        }));
        let mut cx = std::task::Context::from_waker(&waker);
        let mut fut = std::pin::pin!(self.events.recv());
        loop {
            match fut.as_mut().poll(&mut cx) {
                std::task::Poll::Ready(ev) => return ev,
                std::task::Poll::Pending => std::thread::park(),
            }
        }
    }

    /// Check if this generation has been cancelled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancel_token.load(Ordering::Relaxed)
    }

    /// Signal immediate cancellation on the shared atomic cancellation token (`L76.F.3`).
    pub fn cancel(&self) {
        self.cancel_token.store(true, Ordering::Release);
    }

    /// Explicitly abort/cancel generation.
    pub fn abort(&mut self) {
        self.cancel_token.store(true, Ordering::Release);
        self.events.close();
    }
}

struct ThreadWaker {
    thread: std::thread::Thread,
}

impl std::task::Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.thread.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.thread.unpark();
    }
}

impl Drop for GenerationHandle {
    fn drop(&mut self) {
        // Set cancellation token so worker stops within one token
        self.cancel_token.store(true, Ordering::Release);
        // Explicitly close the receiver to fail any in-flight blocking_send
        self.events.close();
    }
}
