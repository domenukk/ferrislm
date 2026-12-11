//! Speculative background prefill while typing in composer (`Track L153.H.4`).
//!
//! Prefills the stable prefix (history + system prompt) in the background while the composer
//! is focused. When the user eventually submits their turn, all history tokens are already
//! device-resident / cached in [`flm_runtime::SessionRegistry`], eliminating TTFT overhead for
//! conversational context.
//!
//! If the user edits a prior message, switches branch, or un-focuses the composer, the
//! background speculative task is cancelled.
//! Normative references: `docs/design/time_to_first_token.md` §11, `TODO.md` `L153.H.4`.
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use flm_agent::{GenerateRequest, TokenEvent};

use crate::{
    app::ChatAppInner,
    error::ChatError,
    tree::ConversationTree,
    types::{ConversationId, SessionId},
};

/// Gate R flag to disable speculative background prefill during typing (`L153.H.4`).
pub static GATE_R_DISABLE_SPECULATIVE_PREFILL: AtomicBool = AtomicBool::new(false);

/// Represents an in-flight speculative prefill background task.
#[derive(Debug)]
pub struct SpeculativePrefillTask {
    /// Target conversation identifier.
    pub conv_id: ConversationId,
    /// Associated session identifier for prefix cache resolution.
    pub session_id: SessionId,
    /// Cooperative cancellation token.
    pub cancel_token: Arc<AtomicBool>,
    /// Number of tokens successfully prefilled into the prefix cache.
    pub prefilled_tokens: Arc<AtomicU64>,
    /// Whether the background task is currently active.
    pub is_active: Arc<AtomicBool>,
    /// Background task join handle.
    pub join_handle: Option<tokio::task::JoinHandle<()>>,
}

/// Outcome receipt of speculative background prefill upon turn submission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculativePrefillReceipt {
    /// Target conversation identifier.
    pub conv_id: ConversationId,
    /// Session identifier.
    pub session_id: SessionId,
    /// Number of tokens prefilled before submission.
    pub prefilled_tokens: u64,
    /// Whether speculative prefill completed prior to submission.
    pub completed: bool,
}

/// Coordinates background speculative prefill while the user is typing in the composer (`L153.H.4`).
#[derive(Debug, Default)]
pub struct SpeculativePrefillManager {
    tasks: Mutex<HashMap<ConversationId, SpeculativePrefillTask>>,
    last_receipts: Mutex<HashMap<ConversationId, SpeculativePrefillReceipt>>,
}

impl SpeculativePrefillManager {
    /// Creates a new `SpeculativePrefillManager`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            tasks: Mutex::new(HashMap::new()),
            last_receipts: Mutex::new(HashMap::new()),
        }
    }

    /// Triggers speculative background prefill for `conv_id` using the current stable history of `tree`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if backend submission fails.
    pub async fn start_speculative_prefill(
        &self,
        app: &Arc<ChatAppInner>,
        conv_id: &ConversationId,
        tree: &ConversationTree,
    ) -> Result<bool, ChatError> {
        if GATE_R_DISABLE_SPECULATIVE_PREFILL.load(Ordering::Relaxed) {
            tracing::debug!("Speculative prefill suppressed by GATE_R_DISABLE_SPECULATIVE_PREFILL");
            return Ok(false);
        }

        let raw_messages = tree.active_messages_with_resolved_refs();

        // Cancel any existing task for this conversation
        self.cancel_speculative_prefill(conv_id);

        let resolved = crate::turn_prompt::derive_turn_session(app, &tree.preset, tree, None).await;
        let preset = resolved.preset;
        let session_id = resolved.scoped_session_id;
        let request_session_id = resolved.request_session_id;
        let backend = resolved.turn_backend;

        let stripped = crate::turn_prompt::normalize_and_strip_history(
            raw_messages,
            crate::turn_prompt::HistoryReasoning::of(backend.as_ref()),
        );
        let (active_messages, turn_tools) =
            crate::turn_prompt::inject_and_compact_turn_messages_with_backend(
                app, &preset, tree, &backend, stripped,
            )
            .await;

        if active_messages.is_empty() {
            return Ok(false);
        }

        let cancel_token = Arc::new(AtomicBool::new(false));
        let is_active = Arc::new(AtomicBool::new(true));
        let prefilled_tokens = Arc::new(AtomicU64::new(0));

        let active_msg_tokens: u64 = active_messages
            .iter()
            .map(|m| {
                m.content
                    .iter()
                    .map(|p| match p {
                        flm_agent::ContentPart::Text(t) | flm_agent::ContentPart::Reasoning(t) => {
                            (t.len() as u64).div_euclid(4).saturating_add(1)
                        }
                        _ => 1,
                    })
                    .sum::<u64>()
            })
            .sum();

        let tool_choice = (!turn_tools.callable.is_empty()).then_some(flm_agent::ToolChoice::Auto);

        let req = GenerateRequest {
            messages: active_messages,
            temperature: preset.temperature,
            top_p: preset.top_p,
            repetition_penalty: None,
            top_k: None,
            min_p: None,
            max_tokens: Some(flm_agent::TokenCount::new(0)),
            session_id: request_session_id,
            priority: flm_agent::RunPriority::Background,
            mode: resolved.mode,
            enable_thinking: None,
            reasoning_budget: None,
            seed: None,
            partial_token_ids: None,
            tools: turn_tools.rendered,
            tool_choice,
            grammar_schema: None,
        };

        let cancel_flag = Arc::clone(&cancel_token);
        let active_flag = Arc::clone(&is_active);
        let tokens_counter = Arc::clone(&prefilled_tokens);

        let join_handle = tokio::spawn(async move {
            let mut handle = match backend.generate(req).await {
                Ok(h) => h,
                Err(err) => {
                    tracing::debug!(error = %err, "Speculative prefill submit failed");
                    active_flag.store(false, Ordering::Release);
                    return;
                }
            };

            while let Some(event) = handle.next_event().await {
                if cancel_flag.load(Ordering::Acquire) {
                    tracing::debug!("Speculative prefill cancelled");
                    handle.abort();
                    break;
                }
                match event {
                    TokenEvent::Finish => {
                        tokens_counter.store(active_msg_tokens.max(1), Ordering::Release);
                        break;
                    }
                    TokenEvent::Content(_) | TokenEvent::Reasoning(_) => {
                        tokens_counter.fetch_add(1, Ordering::Release);
                    }
                    TokenEvent::Error(err) => {
                        tracing::debug!(error = %err, "Speculative prefill error event");
                        break;
                    }
                    TokenEvent::Queued { .. } | TokenEvent::Prefill { .. } => {}
                }
            }
            active_flag.store(false, Ordering::Release);
        });

        let task = SpeculativePrefillTask {
            conv_id: conv_id.clone(),
            session_id,
            cancel_token,
            prefilled_tokens,
            is_active,
            join_handle: Some(join_handle),
        };

        self.tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(conv_id.clone(), task);
        Ok(true)
    }

    /// Cancels speculative prefill for `conv_id` (e.g. user edits previous message or un-focuses composer).
    pub fn cancel_speculative_prefill(&self, conv_id: &ConversationId) -> bool {
        self.last_receipts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(conv_id);
        let mut guard = self
            .tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(task) = guard.remove(conv_id) {
            task.cancel_token.store(true, Ordering::Release);
            task.is_active.store(false, Ordering::Release);
            if let Some(handle) = task.join_handle {
                handle.abort();
            }
            true
        } else {
            false
        }
    }

    /// Cancels and drains all in-flight speculative prefill tasks across all conversations
    /// (e.g. before unmounting or switching the active local model).
    pub fn cancel_all(&self) -> usize {
        self.last_receipts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        let drained = std::mem::take(
            &mut *self
                .tasks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        let count = drained.len();
        for (_, task) in drained {
            task.cancel_token.store(true, Ordering::Release);
            task.is_active.store(false, Ordering::Release);
            if let Some(handle) = task.join_handle {
                handle.abort();
            }
        }
        count
    }

    /// Cancels all in-flight speculative prefill tasks and awaits their aborted `JoinHandle`s up
    /// to a short bounded grace window so backend `Arc` clones are dropped before model teardown.
    pub async fn cancel_all_and_drain(&self) -> usize {
        const DRAIN_GRACE: std::time::Duration = std::time::Duration::from_millis(500);
        self.last_receipts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        let drained = std::mem::take(
            &mut *self
                .tasks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        let count = drained.len();
        let mut handles = Vec::with_capacity(count);
        for (_, task) in drained {
            task.cancel_token.store(true, Ordering::Release);
            task.is_active.store(false, Ordering::Release);
            if let Some(handle) = task.join_handle {
                handle.abort();
                handles.push(handle);
            }
        }
        for handle in handles {
            if tokio::time::timeout(DRAIN_GRACE, handle).await.is_err() {
                tracing::debug!("aborted speculative prefill task still unwinding during teardown");
            }
        }
        count
    }

    /// Returns `true` if speculative prefill is actively running for `conv_id`.
    #[must_use]
    pub fn is_active(&self, conv_id: &ConversationId) -> bool {
        let guard = self
            .tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .get(conv_id)
            .is_some_and(|t| t.is_active.load(Ordering::Acquire))
    }

    /// Returns the number of tokens prefilled so far for `conv_id`.
    #[must_use]
    pub fn prefilled_tokens(&self, conv_id: &ConversationId) -> u64 {
        let guard = self
            .tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .get(conv_id)
            .map_or(0, |t| t.prefilled_tokens.load(Ordering::Acquire))
    }

    /// Extracts receipt on turn submit, detaching the speculative task and cancelling any background
    /// speculative prefill tasks on other conversations so they do not compete with the active turn.
    pub fn on_turn_submitted(&self, conv_id: &ConversationId) -> Option<SpeculativePrefillReceipt> {
        let mut guard = self
            .tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let target_task = guard.remove(conv_id);
        for (_, other_task) in guard.drain() {
            other_task.cancel_token.store(true, Ordering::Release);
            other_task.is_active.store(false, Ordering::Release);
            if let Some(handle) = other_task.join_handle {
                handle.abort();
            }
        }
        drop(guard);
        if let Some(task) = target_task {
            let prefilled = task.prefilled_tokens.load(Ordering::Acquire);
            let still_active = task.is_active.load(Ordering::Acquire);
            if still_active {
                task.cancel_token.store(true, Ordering::Release);
                task.is_active.store(false, Ordering::Release);
                if let Some(handle) = task.join_handle {
                    handle.abort();
                }
            }
            let receipt = SpeculativePrefillReceipt {
                conv_id: task.conv_id,
                session_id: task.session_id,
                prefilled_tokens: prefilled,
                completed: !still_active && prefilled > 0,
            };
            self.last_receipts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(conv_id.clone(), receipt.clone());
            Some(receipt)
        } else {
            self.last_receipts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(conv_id)
        }
    }

    /// Returns the most recently detached (or pending) speculative prefill receipt for `conv_id`, if any.
    #[must_use]
    pub fn last_receipt(&self, conv_id: &ConversationId) -> Option<SpeculativePrefillReceipt> {
        let detached = self
            .last_receipts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(conv_id)
            .cloned();
        if let Some(rec) = detached {
            return Some(rec);
        }
        let guard = self
            .tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get(conv_id).map(|task| {
            let prefilled = task.prefilled_tokens.load(Ordering::Acquire);
            let still_active = task.is_active.load(Ordering::Acquire);
            SpeculativePrefillReceipt {
                conv_id: task.conv_id.clone(),
                session_id: task.session_id.clone(),
                prefilled_tokens: prefilled,
                completed: !still_active && prefilled > 0,
            }
        })
    }
}
