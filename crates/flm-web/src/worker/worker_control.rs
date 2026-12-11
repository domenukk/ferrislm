//! Per-turn and per-request pause, resume, abort, and OPFS chat store control handlers for [`super::WorkerHost`].

use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

use flm_agent::{
    ContentPart, Message, MessageId, MessageMeta, Role, inbox_compaction::BoundedInboxBatch,
};

use crate::{
    chat_store::{WebControlRequest, WebControlResponse},
    error::Result,
    protocol::WorkerRequest,
    worker::WorkerHost,
};

const TURN_ID_PREFIX: &str = "turn_";

#[cfg(target_arch = "wasm32")]
const WASM_PAGE_BYTES: u64 = 65_536;

#[cfg(target_arch = "wasm32")]
#[must_use]
pub(super) fn current_wasm_linear_memory_bytes() -> u64 {
    (core::arch::wasm32::memory_size(0) as u64).saturating_mul(WASM_PAGE_BYTES)
}

#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub(super) const fn current_wasm_linear_memory_bytes() -> u64 {
    0
}

/// Per-request and per-turn abort and pause state registry for concurrent web conversations.
#[derive(Debug, Default)]
pub(crate) struct WorkerTurnControlRegistry {
    pub(crate) active_aborts: HashMap<u64, Arc<AtomicBool>>,
    pub(crate) active_pauses: HashMap<u64, Arc<AtomicBool>>,
    pub(crate) turn_to_request: HashMap<String, u64>,
    pub(crate) pre_aborted_requests: HashSet<u64>,
    pub(crate) pre_paused_requests: HashSet<u64>,
    pub(crate) pre_paused_turns: HashSet<String>,
}

impl WorkerTurnControlRegistry {
    fn clear_pre_paused_for_request(&mut self, request_id: u64) {
        self.pre_paused_requests.remove(&request_id);
        let default_turn_key = format!("{TURN_ID_PREFIX}{request_id}");
        self.pre_paused_turns.remove(&default_turn_key);
        for (turn_key, &mapped_id) in &self.turn_to_request {
            if mapped_id == request_id {
                self.pre_paused_turns.remove(turn_key);
            }
        }
    }

    fn unregister(&mut self, request_id: u64) {
        self.active_aborts.remove(&request_id);
        self.active_pauses.remove(&request_id);
        self.pre_aborted_requests.remove(&request_id);
        self.pre_paused_requests.remove(&request_id);
        let default_turn_key = format!("{TURN_ID_PREFIX}{request_id}");
        self.pre_paused_turns.remove(&default_turn_key);
        let pre_paused_turns = &mut self.pre_paused_turns;
        self.turn_to_request.retain(|turn_key, &mut rid| {
            if rid == request_id {
                pre_paused_turns.remove(turn_key);
                false
            } else {
                true
            }
        });
    }
}

pub(crate) fn shared_turn_control_registry() -> Arc<Mutex<WorkerTurnControlRegistry>> {
    static REGISTRY: OnceLock<Arc<Mutex<WorkerTurnControlRegistry>>> = OnceLock::new();
    Arc::clone(REGISTRY.get_or_init(|| Arc::new(Mutex::new(WorkerTurnControlRegistry::default()))))
}

fn parse_turn_id_request_number(turn_id: &str) -> Option<u64> {
    let rest = turn_id.trim().strip_prefix(TURN_ID_PREFIX)?;
    match rest.parse::<u64>() {
        Ok(id) => Some(id),
        Err(err) => {
            tracing::trace!(turn_id, error = %err, "non-numeric turn_id suffix");
            None
        }
    }
}

/// Out-of-band synchronous control and terminal signal dispatcher for the Dedicated Web Worker.
///
/// Handles `pause_turn`, `resume_turn`, `query_turn_paused`, `abort` (when a request is already
/// active in flight), and `try_dispatch_web_terminal_rpc` without borrowing `BrowserWorkerRuntime`
/// mutably across an `async` WebGPU generation turn.
#[must_use]
pub fn try_dispatch_worker_control_signal_json(request_json: &str) -> Option<String> {
    let rpc_req = match crate::rpc::parse_worker_rpc_request(request_json) {
        Ok(req) => req,
        Err(err) => {
            tracing::trace!(error = %err, "payload is not a recognized WorkerRpcRequest");
            return None;
        }
    };

    match rpc_req.into_dispatch() {
        crate::rpc::WorkerRpcDispatch::AppSsot(ssot_req) => {
            Some(crate::terminal::execute_app_ssot_rpc(&ssot_req))
        }
        crate::rpc::WorkerRpcDispatch::SandboxedTerminal => {
            flm_agent::terminal::sandboxed_session::try_dispatch_web_terminal_rpc(request_json)
        }
        crate::rpc::WorkerRpcDispatch::Control(control_req) => {
            let host = WorkerHost::with_shared_controls();
            let resp = match *control_req {
                WebControlRequest::PauseTurn {
                    request_id,
                    turn_id,
                } => {
                    if let Some(req_id) = request_id {
                        host.pause_request(req_id);
                    }
                    if let Some(ref tid) = turn_id {
                        host.pause_turn(tid);
                    }
                    WebControlResponse::TurnPauseState {
                        request_id: match request_id.as_ref() {
                            Some(&val) => val,
                            None => 0,
                        },
                        turn_id,
                        paused: true,
                    }
                }
                WebControlRequest::ResumeTurn {
                    request_id,
                    turn_id,
                } => {
                    if let Some(req_id) = request_id {
                        host.resume_request(req_id);
                    }
                    if let Some(ref tid) = turn_id {
                        host.resume_turn(tid);
                    }
                    WebControlResponse::TurnPauseState {
                        request_id: match request_id.as_ref() {
                            Some(&val) => val,
                            None => 0,
                        },
                        turn_id,
                        paused: false,
                    }
                }
                WebControlRequest::QueryTurnPaused {
                    request_id,
                    target_request_id,
                    turn_id,
                } => {
                    let paused = target_request_id.is_some_and(|id| host.is_request_paused(id))
                        || turn_id
                            .as_deref()
                            .is_some_and(|tid| host.is_turn_paused(tid));
                    WebControlResponse::TurnPauseState {
                        request_id,
                        turn_id,
                        paused,
                    }
                }
                _ => return None,
            };
            match serde_json::to_string(&resp) {
                Ok(json) => Some(json),
                Err(err) => {
                    tracing::warn!(error = %err, "failed serializing WebControlResponse");
                    None
                }
            }
        }
        crate::rpc::WorkerRpcDispatch::Worker(WorkerRequest::Abort { request_id }) => {
            let host = WorkerHost::with_shared_controls();
            if host.is_request_active(request_id) {
                let was_active = host.abort_request(request_id);
                tracing::debug!(
                    request_id,
                    was_active,
                    "Dispatched out-of-band abort signal"
                );
                Some(String::new())
            } else {
                None
            }
        }
        crate::rpc::WorkerRpcDispatch::Worker(_) => None,
    }
}

impl WorkerHost {
    /// Creates a lightweight [`WorkerHost`] handle sharing the process-wide turn control registry.
    #[must_use]
    pub fn with_shared_controls() -> Self {
        Self {
            turn_controls: shared_turn_control_registry(),
            opfs_multiplexer: crate::storage::shared_worker_opfs_multiplexer(),
            model_name: None,
            device: None,
            backend: None,
            pending_requests: Arc::new(Mutex::new(std::collections::VecDeque::new())),
            config_engine: None,
            chat_store: None,
            session_pinned_tools: Arc::new(Mutex::new(
                crate::worker::tool_loop::SessionPinnedToolsCache::default(),
            )),
        }
    }

    /// Returns `true` if `request_id` is currently registered as an active in-flight generation or download request.
    #[must_use]
    pub fn is_request_active(&self, request_id: u64) -> bool {
        let reg = match self.turn_controls.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        reg.active_aborts.contains_key(&request_id)
    }

    /// Associates a turn or conversation identifier with a generation `request_id` so turn-scoped
    /// pause, resume, and abort calls target the exact request without affecting other conversations.
    pub fn register_turn_request(&self, turn_id: impl Into<String>, request_id: u64) {
        let turn_key = turn_id.into();
        let mut reg = match self.turn_controls.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let was_pre_paused = reg.pre_paused_turns.remove(&turn_key);
        reg.turn_to_request.insert(turn_key, request_id);
        if was_pre_paused {
            if let Some(pause_flag) = reg.active_pauses.get(&request_id) {
                pause_flag.store(true, Ordering::SeqCst);
            } else {
                reg.pre_paused_requests.insert(request_id);
            }
        }
    }

    /// Signals cooperative cancellation for `request_id` (or pre-registers it if generation has not yet started).
    /// Returns `true` if `request_id` was actively in flight at the time of the call.
    #[must_use]
    pub fn abort_request(&self, request_id: u64) -> bool {
        let mut reg = match self.turn_controls.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        reg.clear_pre_paused_for_request(request_id);
        if let Some(flag) = reg.active_aborts.get(&request_id) {
            flag.store(true, Ordering::SeqCst);
            if let Some(pause_flag) = reg.active_pauses.get(&request_id) {
                pause_flag.store(false, Ordering::SeqCst);
            }
            true
        } else {
            reg.pre_aborted_requests.insert(request_id);
            false
        }
    }

    /// Aborts the generation request associated with `turn_id`, if any, returning its `request_id`.
    #[must_use]
    pub fn abort_turn(&self, turn_id: &str) -> Option<u64> {
        let req_id = {
            let mut reg = match self.turn_controls.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            reg.pre_paused_turns.remove(turn_id);
            reg.turn_to_request
                .get(turn_id)
                .copied()
                .or_else(|| parse_turn_id_request_number(turn_id))
        };
        if let Some(id) = req_id {
            let was_active = self.abort_request(id);
            tracing::debug!(request_id = id, was_active, "Aborted turn request");
        }
        req_id
    }

    /// Pauses token emission for `request_id` without affecting other concurrent requests.
    pub fn pause_request(&self, request_id: u64) {
        let mut reg = match self.turn_controls.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(flag) = reg.active_pauses.get(&request_id) {
            flag.store(true, Ordering::SeqCst);
        } else {
            reg.pre_paused_requests.insert(request_id);
        }
    }

    /// Resumes token emission for `request_id`.
    pub fn resume_request(&self, request_id: u64) {
        let mut reg = match self.turn_controls.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        reg.clear_pre_paused_for_request(request_id);
        if let Some(flag) = reg.active_pauses.get(&request_id) {
            flag.store(false, Ordering::SeqCst);
        }
    }

    /// Returns whether `request_id` is currently paused.
    #[must_use]
    pub fn is_request_paused(&self, request_id: u64) -> bool {
        let reg = match self.turn_controls.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(flag) = reg.active_pauses.get(&request_id) {
            flag.load(Ordering::Acquire)
        } else {
            reg.pre_paused_requests.contains(&request_id)
        }
    }

    /// Pauses token emission for the request mapped to `turn_id` (or pre-registers the pause before start).
    pub fn pause_turn(&self, turn_id: &str) {
        let mut reg = match self.turn_controls.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        reg.pre_paused_turns.insert(turn_id.to_owned());
        let resolved_req_id = reg
            .turn_to_request
            .get(turn_id)
            .copied()
            .or_else(|| parse_turn_id_request_number(turn_id));
        if let Some(req_id) = resolved_req_id {
            if let Some(flag) = reg.active_pauses.get(&req_id) {
                flag.store(true, Ordering::SeqCst);
            } else {
                reg.pre_paused_requests.insert(req_id);
            }
        }
    }

    /// Resumes token emission for the request mapped to `turn_id`.
    pub fn resume_turn(&self, turn_id: &str) {
        let mut reg = match self.turn_controls.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        reg.pre_paused_turns.remove(turn_id);
        let resolved_req_id = reg
            .turn_to_request
            .get(turn_id)
            .copied()
            .or_else(|| parse_turn_id_request_number(turn_id));
        if let Some(req_id) = resolved_req_id {
            reg.pre_paused_requests.remove(&req_id);
            if let Some(flag) = reg.active_pauses.get(&req_id) {
                flag.store(false, Ordering::SeqCst);
            }
        }
    }

    /// Returns whether `turn_id` is currently paused.
    #[must_use]
    pub fn is_turn_paused(&self, turn_id: &str) -> bool {
        let reg = match self.turn_controls.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if reg.pre_paused_turns.contains(turn_id) {
            return true;
        }
        let resolved_req_id = reg
            .turn_to_request
            .get(turn_id)
            .copied()
            .or_else(|| parse_turn_id_request_number(turn_id));
        let is_paused = resolved_req_id.is_some_and(|req_id| {
            reg.active_pauses
                .get(&req_id)
                .is_some_and(|flag| flag.load(Ordering::Acquire))
                || reg.pre_paused_requests.contains(&req_id)
        });
        drop(reg);
        is_paused
    }

    pub(crate) fn register_request_controls(
        &self,
        request_id: u64,
    ) -> (Arc<AtomicBool>, Arc<AtomicBool>, bool) {
        let default_turn_key = format!("{TURN_ID_PREFIX}{request_id}");
        let mut reg = match self.turn_controls.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let was_pre_aborted = reg.pre_aborted_requests.remove(&request_id);
        let was_pre_paused = reg.pre_paused_requests.remove(&request_id)
            || reg.pre_paused_turns.remove(&default_turn_key);
        reg.turn_to_request.insert(default_turn_key, request_id);
        let abort_flag = Arc::new(AtomicBool::new(was_pre_aborted));
        let pause_flag = Arc::new(AtomicBool::new(was_pre_paused));
        reg.active_aborts
            .insert(request_id, Arc::clone(&abort_flag));
        reg.active_pauses
            .insert(request_id, Arc::clone(&pause_flag));
        drop(reg);
        (abort_flag, pause_flag, was_pre_aborted)
    }

    pub(crate) fn unregister_request_controls(&self, request_id: u64) {
        let mut reg = match self.turn_controls.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        reg.unregister(request_id);
    }

    /// Snapshot live engine residency, OPFS multiplexer, and Tier-2 `PreadBundleCache` diagnostics (`L185.C`).
    #[must_use]
    pub fn diagnostics(&self) -> crate::chat_store::WebEngineDiagnostics {
        let active_backend = self.backend();
        let engine_loaded = active_backend.is_some_and(crate::backend::WebLocalBackend::is_loaded);
        let cached_sessions_count =
            active_backend.map_or(0, crate::backend::WebLocalBackend::cached_sessions_count);
        let pread_bundle_cache =
            active_backend.and_then(crate::backend::WebLocalBackend::pread_cache_stats);
        let (is_fully_resident, gpu_slot_resident_experts, gpu_slot_capacity) = active_backend
            .and_then(crate::backend::WebLocalBackend::engine)
            .map_or((false, 0, 0), |eng| {
                let resident = eng.current_residency().map_or(0, |res| res.num_resident());
                let cap = eng.slot_pool().map_or(0, |pool| pool.num_slots());
                (eng.is_fully_resident(), resident, cap)
            });
        crate::chat_store::WebEngineDiagnostics {
            model_name: self.model_name.clone(),
            engine_loaded,
            is_fully_resident,
            cached_sessions_count,
            gpu_slot_resident_experts,
            gpu_slot_capacity,
            pread_bundle_cache,
            opfs_multiplexer: self.opfs_multiplexer.stats(),
            wasm_linear_memory_bytes: current_wasm_linear_memory_bytes(),
        }
    }

    /// Processes a [`WebControlRequest`] for per-turn pause/resume, OPFS chat store persistence,
    /// or Hugging Face Hub model search.
    ///
    /// # Errors
    /// Returns [`crate::WebError`] if opening or updating [`crate::OpfsChatStore`] fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture and worker callbacks are !Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn handle_control_request(
        &mut self,
        request: WebControlRequest,
        mut on_response: impl FnMut(WebControlResponse),
    ) -> Result<()> {
        match request {
            WebControlRequest::PauseTurn {
                request_id,
                turn_id,
            } => {
                if let Some(req_id) = request_id {
                    self.pause_request(req_id);
                }
                if let Some(ref tid) = turn_id {
                    self.pause_turn(tid);
                }
                on_response(WebControlResponse::TurnPauseState {
                    request_id: match request_id.as_ref() {
                        Some(&val) => val,
                        None => 0,
                    },
                    turn_id,
                    paused: true,
                });
                Ok(())
            }
            WebControlRequest::ResumeTurn {
                request_id,
                turn_id,
            } => {
                if let Some(req_id) = request_id {
                    self.resume_request(req_id);
                }
                if let Some(ref tid) = turn_id {
                    self.resume_turn(tid);
                }
                on_response(WebControlResponse::TurnPauseState {
                    request_id: match request_id.as_ref() {
                        Some(&val) => val,
                        None => 0,
                    },
                    turn_id,
                    paused: false,
                });
                Ok(())
            }
            WebControlRequest::QueryTurnPaused {
                request_id,
                target_request_id,
                turn_id,
            } => {
                let paused = target_request_id.is_some_and(|id| self.is_request_paused(id))
                    || turn_id
                        .as_deref()
                        .is_some_and(|tid| self.is_turn_paused(tid));
                on_response(WebControlResponse::TurnPauseState {
                    request_id,
                    turn_id,
                    paused,
                });
                Ok(())
            }
            WebControlRequest::SearchHubModels { request_id, params } => {
                let models = super::worker_hub_search::execute_web_hub_search(params).await?;
                on_response(WebControlResponse::HubModelsList { request_id, models });
                Ok(())
            }
            WebControlRequest::EngineDiagnostics { request_id } => {
                on_response(WebControlResponse::EngineDiagnosticsReady {
                    request_id,
                    diagnostics: self.diagnostics(),
                });
                Ok(())
            }
            chat_store_req => {
                let resp = if let Some(explicit_store) = &self.chat_store {
                    explicit_store
                        .execute_control_request(chat_store_req)
                        .await?
                } else {
                    crate::chat_store::dispatch_shared_chat_store_request(chat_store_req).await?
                };
                on_response(resp);
                Ok(())
            }
        }
    }
}

fn append_wakeup_batch(
    message_id: String,
    batch: &BoundedInboxBatch,
    messages: &mut Vec<Message>,
) -> usize {
    if batch.items.is_empty() || batch.formatted_prompt_block.is_empty() {
        return 0;
    }
    messages.push(Message {
        id: MessageId::new(message_id),
        role: Role::User,
        content: vec![ContentPart::Text(batch.formatted_prompt_block.clone())],
        meta: MessageMeta::default(),
    });
    batch.items.len()
}

/// Ticks the shared browser [`flm_agent::terminal::sandboxed_session::WebTerminalSession`] timer
/// wheel and appends any fired timer/task/subagent wakeup prompt block before a generation step.
pub(super) fn append_shared_terminal_wakeups(
    request_id: u64,
    step: usize,
    messages: &mut Vec<Message>,
) -> usize {
    let batch = flm_agent::terminal::sandboxed_session::tick_shared_web_terminal_timers(None);
    append_wakeup_batch(
        format!("timer_wakeup_{request_id}_{step}"),
        &batch,
        messages,
    )
}

/// Ticks the shared browser terminal timer wheel after a tool-free generation step.
///
/// When due wakeups exist, preserves `step_text` as an assistant turn and appends the wakeup
/// message so the worker loop continues and handles the fired event.
pub(super) fn continue_with_post_step_wakeups(
    request_id: u64,
    step: usize,
    step_text: &str,
    messages: &mut Vec<Message>,
) -> bool {
    let batch = flm_agent::terminal::sandboxed_session::tick_shared_web_terminal_timers(None);
    append_post_step_wakeup_batch(request_id, step, step_text, &batch, messages)
}

fn append_post_step_wakeup_batch(
    request_id: u64,
    step: usize,
    step_text: &str,
    batch: &BoundedInboxBatch,
    messages: &mut Vec<Message>,
) -> bool {
    if batch.items.is_empty() || batch.formatted_prompt_block.is_empty() {
        return false;
    }
    if !step_text.is_empty() {
        messages.push(Message {
            id: MessageId::new(format!("asst_wakeup_{request_id}_{step}")),
            role: Role::Assistant,
            content: vec![ContentPart::Text(step_text.to_owned())],
            meta: MessageMeta::default(),
        });
    }
    append_wakeup_batch(
        format!("timer_wakeup_post_{request_id}_{step}"),
        batch,
        messages,
    ) > 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pre_paused_turns_cleaned_up_on_register_resume_and_unregister() {
        let host = WorkerHost {
            turn_controls: Arc::new(Mutex::new(WorkerTurnControlRegistry::default())),
            opfs_multiplexer: Arc::new(crate::storage::OpfsHandleMultiplexer::new()),
            model_name: None,
            device: None,
            backend: None,
            pending_requests: Arc::new(Mutex::new(std::collections::VecDeque::new())),
            config_engine: None,
            chat_store: None,
            session_pinned_tools: Arc::new(Mutex::new(
                crate::worker::tool_loop::SessionPinnedToolsCache::default(),
            )),
        };

        // 1. Pre-pause via default turn_id ("turn_9001"), then register, then resume_request(9001)
        host.pause_turn("turn_9001");
        assert!(host.is_turn_paused("turn_9001"));
        let (abort_flag, pause_flag, was_pre_aborted) = host.register_request_controls(9001);
        assert!(!was_pre_aborted);
        assert!(!abort_flag.load(Ordering::Acquire));
        assert!(pause_flag.load(Ordering::Acquire));
        assert!(host.is_turn_paused("turn_9001"));

        host.resume_request(9001);
        assert!(!pause_flag.load(Ordering::Acquire));
        assert!(
            !host.is_turn_paused("turn_9001"),
            "is_turn_paused must be false after resume_request"
        );
        host.unregister_request_controls(9001);

        // 2. Pre-pause custom turn_id ("conv_alpha"), register, and unregister without explicit resume
        host.pause_turn("conv_alpha");
        assert!(host.is_turn_paused("conv_alpha"));
        let (abort_flag2, pause_flag2, was_pre_aborted2) = host.register_request_controls(9002);
        assert!(!was_pre_aborted2);
        assert!(!abort_flag2.load(Ordering::Acquire));
        host.register_turn_request("conv_alpha", 9002);
        assert!(pause_flag2.load(Ordering::Acquire));
        assert!(host.is_turn_paused("conv_alpha"));

        host.unregister_request_controls(9002);
        assert!(
            !host.is_turn_paused("conv_alpha"),
            "is_turn_paused must be false after unregister_request_controls"
        );
    }

    #[test]
    fn test_is_mutating_browser_tool_covers_all_state_changing_tools() {
        for tool in [
            "batch",
            "todowrite",
            "memory_put",
            "bookmark_add",
            "bookmark_remove",
            "schedule",
            "manage_tasks",
            "spawn_subagent",
            "send_message",
            "config_set",
            "plan_enter",
            "plan_exit",
            "write_file",
            "edit_file",
        ] {
            assert!(
                super::super::is_mutating_browser_tool(tool),
                "expected '{tool}' to be classified as mutating"
            );
        }
        assert!(!super::super::is_mutating_browser_tool("read_file"));
        assert!(!super::super::is_mutating_browser_tool("list_dir"));
    }

    #[test]
    fn test_post_step_wakeup_batch_appends_assistant_and_timer_prompt() {
        #[derive(serde::Serialize)]
        struct ScheduleArgs {
            delay_seconds: u64,
            prompt: &'static str,
        }
        #[derive(serde::Deserialize)]
        struct ScheduleReply {
            status: String,
            fire_at_unix_ms: u64,
        }

        let mut session = flm_agent::terminal::sandboxed_session::WebTerminalSession::new();
        let params = serde_json::to_value(ScheduleArgs {
            delay_seconds: 5,
            prompt: "verify web timer wakeup",
        })
        .expect("serialize schedule args");
        let reply: ScheduleReply =
            serde_json::from_value(session.execute_tool_call("schedule", &params))
                .expect("deserialize schedule reply");
        assert_eq!(reply.status, "ok");

        let mut messages = Vec::new();
        let empty = session.tick_timers_bounded(Some(reply.fire_at_unix_ms.saturating_sub(1)));
        assert!(!append_post_step_wakeup_batch(
            42,
            0,
            "Waiting for timer.",
            &empty,
            &mut messages,
        ));
        assert_eq!(messages.len(), 0);

        let fired = session.tick_timers_bounded(Some(reply.fire_at_unix_ms + 100));
        assert_eq!(fired.items.len(), 1);
        assert!(append_post_step_wakeup_batch(
            42,
            0,
            "Waiting for timer.",
            &fired,
            &mut messages,
        ));
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, Role::Assistant);
        assert_eq!(messages[1].role, Role::User);
        let ContentPart::Text(ref body) = messages[1].content[0] else {
            panic!("expected text wakeup part");
        };
        assert!(body.contains("verify web timer wakeup"), "body: {body}");
    }
}
