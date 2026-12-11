#![cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
//! Stdin registration and interactive streaming pipe registry for desktop shell tasks (`L126.B.1`).

use std::{
    collections::BTreeMap,
    sync::{Mutex, OnceLock},
};

use tokio::sync::mpsc::UnboundedSender;

/// Error returned when delivering stdin to a shell task fails.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum StdinDeliveryError {
    /// No `task_id` was provided to identify the owning shell process.
    #[error("stdin delivery requires an explicit task_id owning an active shell pipe")]
    MissingTaskId,
    /// The given `task_id` does not directly own an open `ChildStdin` pipe.
    #[error("task '{task_id}' does not own an active shell stdin pipe")]
    NoActivePipeForTask {
        /// Task identifier that attempted stdin delivery.
        task_id: String,
    },
    /// The owning task's stdin channel closed before delivery completed.
    #[error("shell stdin pipe for task '{task_id}' is closed: {reason}")]
    PipeClosed {
        /// Task identifier whose pipe closed.
        task_id: String,
        /// Underlying channel send error.
        reason: String,
    },
}

#[derive(Default)]
struct ActiveShellStdinRegistry {
    next_seq: u64,
    by_task_id: BTreeMap<String, (Option<u64>, UnboundedSender<String>)>,
}

fn shell_stdin_registry() -> &'static Mutex<ActiveShellStdinRegistry> {
    static REG: OnceLock<Mutex<ActiveShellStdinRegistry>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(ActiveShellStdinRegistry::default()))
}

/// Registers an active `tokio::process::ChildStdin` forwarder `tx` channel for `task_hint`.
pub fn register_active_shell_stdin(task_hint: Option<&str>, tx: UnboundedSender<String>) -> u64 {
    let mut guard = match shell_stdin_registry().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    guard.next_seq = guard.next_seq.saturating_add(1);
    let seq = guard.next_seq;
    guard.by_task_id.retain(|_, (_, s)| !s.is_closed());
    let previous = if let Some(hint) = task_hint
        && !hint.is_empty()
    {
        guard.by_task_id.insert(hint.to_owned(), (Some(seq), tx))
    } else {
        None
    };
    drop(guard);
    if let (Some(hint), Some((_, prev))) = (task_hint, previous) {
        tracing::trace!(hint = %hint, replaced = !prev.is_closed(), "replaced previous task stdin sender");
    }
    seq
}

/// Unregisters the active stdin forwarder with registration sequence `seq`.
pub fn unregister_active_shell_stdin(seq: u64) {
    let mut guard = match shell_stdin_registry().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    guard
        .by_task_id
        .retain(|_, (entry_seq, tx)| *entry_seq != Some(seq) && !tx.is_closed());
}

/// Attempts to deliver `input` directly to the active child `ChildStdin` pipe owned by `task_id`.
///
/// Never falls back to another task's or session's active shell process.
///
/// # Errors
/// Returns [`StdinDeliveryError`] if `task_id` is missing/empty, does not directly own an
/// active stdin pipe, or its pipe has closed.
pub fn try_deliver_stdin_to_active_shell(
    task_id: Option<&str>,
    input: &str,
) -> Result<(), StdinDeliveryError> {
    let Some(id) = task_id.filter(|id| !id.is_empty()) else {
        return Err(StdinDeliveryError::MissingTaskId);
    };
    let sender = {
        let mut guard = match shell_stdin_registry().lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.by_task_id.retain(|_, (_, tx)| !tx.is_closed());
        guard.by_task_id.get(id).map(|(_, tx)| tx.clone())
    };
    let Some(tx) = sender else {
        return Err(StdinDeliveryError::NoActivePipeForTask {
            task_id: id.to_owned(),
        });
    };
    tx.send(input.to_owned())
        .map_err(|err| StdinDeliveryError::PipeClosed {
            task_id: id.to_owned(),
            reason: err.to_string(),
        })
}

/// Delivers `input` directly to the active child `ChildStdin` pipe owned by `task_id`.
///
/// Returns `false` if `task_id` is missing or does not directly own an active stdin pipe
/// (never falls back to unrelated active shell processes).
#[must_use]
pub fn deliver_stdin_to_active_shell(task_id: Option<&str>, input: &str) -> bool {
    match try_deliver_stdin_to_active_shell(task_id, input) {
        Ok(()) => true,
        Err(err) => {
            tracing::debug!(error = %err, "shell stdin delivery declined");
            false
        }
    }
}

impl crate::inbox::AsyncToolRuntime {
    /// Registers an active `ChildStdin` channel sender for `task_id` (`L126.B.1`).
    pub fn register_stdin_sender(
        &self,
        task_id: impl Into<String>,
        sender: UnboundedSender<String>,
    ) {
        let task_key = task_id.into();
        let mut guard = match shell_stdin_registry().lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let previous = guard.by_task_id.insert(task_key, (None, sender));
        drop(guard);
        if let Some((_, prev)) = previous {
            tracing::trace!(
                replaced = !prev.is_closed(),
                "replaced previous task stdin sender in AsyncToolRuntime"
            );
        }
    }

    /// Attempts to deliver `input` to the active child process stdin pipe directly owned by `task_id` (`L126.B.1`).
    ///
    /// # Errors
    /// Returns [`StdinDeliveryError`] if `task_id` does not directly own an active stdin pipe.
    pub fn try_deliver_stdin_to_child(
        &self,
        task_id: &str,
        input: &str,
    ) -> Result<(), StdinDeliveryError> {
        try_deliver_stdin_to_active_shell(Some(task_id), input)
    }

    /// Delivers `input` to the active child process stdin pipe directly owned by `task_id` (`L126.B.1`).
    #[must_use]
    pub fn deliver_stdin_to_child(&self, task_id: &str, input: &str) -> bool {
        deliver_stdin_to_active_shell(Some(task_id), input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deliver_stdin_never_falls_back_to_unrelated_active_shell() {
        let (owner_tx, mut owner_rx) = tokio::sync::mpsc::unbounded_channel();
        let seq = register_active_shell_stdin(Some("shell_stdin_unit_owner"), owner_tx);

        // Unrelated task_id must return Err and must NOT hijack owner's active pipe.
        let cross_err =
            try_deliver_stdin_to_active_shell(Some("shell_stdin_unit_stranger"), "hijack\n");
        assert!(matches!(
            cross_err,
            Err(StdinDeliveryError::NoActivePipeForTask { ref task_id })
                if task_id == "shell_stdin_unit_stranger"
        ));
        assert!(!deliver_stdin_to_active_shell(
            Some("shell_stdin_unit_stranger"),
            "hijack2\n"
        ));
        assert!(matches!(
            try_deliver_stdin_to_active_shell(None, "anonymous\n"),
            Err(StdinDeliveryError::MissingTaskId)
        ));
        assert!(!deliver_stdin_to_active_shell(None, "anonymous2\n"));
        assert!(
            owner_rx.try_recv().is_err(),
            "unrelated task_id or None must never inject bytes into owner stdin pipe"
        );

        // Owning task_id delivers directly.
        try_deliver_stdin_to_active_shell(Some("shell_stdin_unit_owner"), "ok\n")
            .expect("owning task_id must succeed");
        assert_eq!(owner_rx.try_recv().expect("owner received"), "ok\n");

        unregister_active_shell_stdin(seq);
        assert!(matches!(
            try_deliver_stdin_to_active_shell(Some("shell_stdin_unit_owner"), "after\n"),
            Err(StdinDeliveryError::NoActivePipeForTask { .. })
        ));
    }
}
