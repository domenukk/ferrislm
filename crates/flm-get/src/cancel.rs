//! Cooperative cancellation and pause token for repository downloads (`L84.D.1`).
//!
//! The transfer loop in [`crate::client::HubClient`] observes a [`DownloadCancel`] between files,
//! while waiting for response headers, between streamed chunks and during retry back-off. When the
//! token fires, cooperative pause preserves partial `.part` and `.part.meta` files for resumption,
//! while full cancellation discards in-progress partial files and returns [`crate::error::HubError::Cancelled`].

use tokio::sync::watch;

/// Cooperative cancellation signal kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DownloadSignal {
    /// Download is running normally.
    #[default]
    Running,
    /// Download was paused cooperatively; partial `.part` and `.part.meta` files must be preserved.
    Paused,
    /// Download was aborted/cancelled; in-progress partial files may be cleaned up.
    Cancelled,
}

/// Cooperative cancellation signal backed by a `tokio::sync::watch` channel.
#[derive(Debug, Clone)]
pub enum DownloadCancel {
    /// Signal-based cancellation supporting Pause and Cancel.
    Signal(watch::Receiver<DownloadSignal>),
    /// Legacy boolean cancellation token (`true` = Cancelled).
    Bool(watch::Receiver<bool>),
}

impl DownloadCancel {
    /// Wraps an existing `watch` receiver of boolean; the download is cancelled once the value becomes `true`.
    #[must_use]
    pub const fn from_watch(rx: watch::Receiver<bool>) -> Self {
        Self::Bool(rx)
    }

    /// Wraps an existing `watch` receiver of [`DownloadSignal`].
    #[must_use]
    pub const fn from_signal_watch(rx: watch::Receiver<DownloadSignal>) -> Self {
        Self::Signal(rx)
    }

    /// A token that never fires.
    #[must_use]
    pub fn never() -> Self {
        let (_never_sent, rx) = watch::channel(false);
        Self::Bool(rx)
    }

    /// Returns `true` once cancellation or pause has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        match self {
            Self::Bool(rx) => *rx.borrow(),
            Self::Signal(rx) => matches!(
                *rx.borrow(),
                DownloadSignal::Paused | DownloadSignal::Cancelled
            ),
        }
    }

    /// Returns `true` if paused.
    #[must_use]
    pub fn is_paused(&self) -> bool {
        match self {
            Self::Bool(_) => false,
            Self::Signal(rx) => matches!(*rx.borrow(), DownloadSignal::Paused),
        }
    }

    /// Resolves once cancellation or pause is requested.
    ///
    /// Never resolves if the sender is dropped without cancelling, so this future is safe to use
    /// as a `tokio::select!` branch next to the actual transfer.
    pub async fn cancelled(&mut self) {
        match self {
            Self::Bool(rx) => loop {
                if *rx.borrow_and_update() {
                    return;
                }
                if let Err(_closed) = rx.changed().await {
                    std::future::pending::<()>().await;
                }
            },
            Self::Signal(rx) => loop {
                if matches!(
                    *rx.borrow_and_update(),
                    DownloadSignal::Paused | DownloadSignal::Cancelled
                ) {
                    return;
                }
                if let Err(_closed) = rx.changed().await {
                    std::future::pending::<()>().await;
                }
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_never_token_is_not_cancelled() {
        let token = DownloadCancel::never();
        assert!(!token.is_cancelled());
        assert!(!token.is_paused());
    }

    #[tokio::test]
    async fn test_watch_token_fires_on_true_and_ignores_false() {
        let (tx, rx) = watch::channel(false);
        let mut token = DownloadCancel::from_watch(rx);
        assert!(!token.is_cancelled());
        let _prev = tx.send_replace(false);
        assert!(!token.is_cancelled());
        let _prev = tx.send_replace(true);
        assert!(token.is_cancelled());
        assert!(!token.is_paused());
        token.cancelled().await;
    }

    #[tokio::test]
    async fn test_signal_token_distinguishes_pause_and_cancel() {
        let (tx, rx) = watch::channel(DownloadSignal::Running);
        let mut token = DownloadCancel::from_signal_watch(rx);
        assert!(!token.is_cancelled());
        assert!(!token.is_paused());

        let _prev = tx.send_replace(DownloadSignal::Paused);
        assert!(token.is_cancelled());
        assert!(token.is_paused());
        token.cancelled().await;

        let (tx2, rx2) = watch::channel(DownloadSignal::Running);
        let mut token2 = DownloadCancel::from_signal_watch(rx2);
        let _prev = tx2.send_replace(DownloadSignal::Cancelled);
        assert!(token2.is_cancelled());
        assert!(!token2.is_paused());
        token2.cancelled().await;
    }

    #[tokio::test]
    async fn test_dropped_sender_never_resolves() {
        let mut token = DownloadCancel::never();
        let outcome =
            tokio::time::timeout(std::time::Duration::from_millis(50), token.cancelled()).await;
        assert!(
            matches!(outcome, Err(_elapsed)),
            "a dropped sender must not be reported as cancellation"
        );
    }
}
