//! Submodule `app_tail` extracted from `mod.rs` (`L113.B`).

pub(super) use super::*;

const MODEL_PROVIDER_LOCAL: &str = "local";
const MODEL_PROVIDER_CLOUD: &str = "cloud";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SendModelRoutingKind {
    AutoOrUnpinned,
    ExplicitPinned,
}

#[derive(Debug, Clone, Copy)]
enum NonAutoSelector<'a> {
    ModelOverride(&'a str),
    PresetModel(&'a str),
    Unpinned,
}

#[derive(Debug)]
struct ResolvedSendModel {
    model_id: String,
    routing_kind: SendModelRoutingKind,
    direct_reply_shortcut: Option<flm_runtime::DirectReplyShortcut>,
}

/// Explicit host interaction mode distinguishing true headless sessions from interactive UI hosts
/// (which consume per-turn `stream_tx` channels rather than subscribing to global `event_tx`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum SessionInteractionMode {
    /// Non-interactive background/CLI/daemon execution subject to `TaintedHeadlessAutoApprover`.
    #[default]
    Headless = 0,
    /// Interactive human-in-the-loop UI session (e.g. Flutter FFI) with per-turn approval dialogs.
    Interactive = 1,
}

impl SessionInteractionMode {
    /// Encodes the mode as its atomic wire byte.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Decodes an atomic wire byte into [`Self`], defaulting unknown values to [`Self::Headless`].
    #[must_use]
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Interactive,
            _ => Self::Headless,
        }
    }
}

impl ChatAppInner {
    /// Returns the configured [`SessionInteractionMode`] for this app instance.
    #[must_use]
    pub fn interaction_mode(&self) -> SessionInteractionMode {
        SessionInteractionMode::from_u8(
            self.interaction_mode
                .load(std::sync::atomic::Ordering::Acquire),
        )
    }

    /// Returns `true` when this app was initialized by an interactive UI host.
    #[must_use]
    pub fn is_interactive_session(&self) -> bool {
        self.interaction_mode() == SessionInteractionMode::Interactive
    }

    /// Sets the [`SessionInteractionMode`] for this app instance.
    pub fn set_interaction_mode(&self, mode: SessionInteractionMode) {
        self.interaction_mode
            .store(mode.as_u8(), std::sync::atomic::Ordering::Release);
    }

    /// Resolves the effective [`Policy`] for `conv_id`, overlaying any per-conversation or
    /// active-session [`SessionExecutionMode`] override (e.g. `Auto-Approve` / `Yolo`) onto
    /// `self.policy` while preserving explicit `Deny` overrides, active workspace scope,
    /// skill/subagent allowlists, and dynamic conversation + durable permission grants.
    pub async fn effective_policy_for_conversation(&self, conv_id: &ConversationId) -> Policy {
        let base_policy = self.policy.read().await.clone();
        let Some(override_mode) = self.effective_execution_mode_override(conv_id) else {
            return base_policy;
        };
        if override_mode == base_policy.execution_mode {
            return base_policy;
        }
        let mut cfg = match self.config_service.snapshot() {
            Ok(snap) => snap.config,
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "config_service snapshot unavailable for session mode policy override"
                );
                self.config.agent_config.clone()
            }
        };
        cfg.execution.default_mode = override_mode;
        let mut mode_policy = Policy::from_flm_config(&cfg);
        for (denied_tool, decision) in &base_policy.overrides {
            if *decision == flm_agent::Decision::Deny {
                mode_policy.set_override(denied_tool.clone(), flm_agent::Decision::Deny);
            }
        }
        mode_policy.conversation_grants = base_policy.conversation_grants;
        mode_policy.active_workspace = base_policy.active_workspace;
        mode_policy.skill_allowed_tools = base_policy.skill_allowed_tools;
        mode_policy.subagent_allowed_tools = base_policy.subagent_allowed_tools;
        mode_policy.load_permission_grants(base_policy.persisted_grants);
        mode_policy
    }

    /// Builds a [`ModelRef`] inferring `"cloud"` vs `"local"` provider from the target model ID
    /// and configured remote catalogue entries.
    #[must_use]
    pub fn model_ref_for_target(&self, target_model: &str) -> ModelRef {
        let in_remote_catalogue = match self.config_service.snapshot() {
            Ok(snap) => snap
                .config
                .model_tiers
                .find_remote_model(target_model)
                .is_some(),
            Err(err) => {
                tracing::trace!(error = %err, "config_service snapshot unavailable for model_ref_for_target");
                false
            }
        };
        let is_cloud = flm_config::has_cloud_model_prefix(target_model)
            || in_remote_catalogue
            || self.backend_for_model(target_model).caps().execution_path
                == flm_agent::ExecutionPath::Remote;
        let provider = if is_cloud {
            MODEL_PROVIDER_CLOUD
        } else {
            MODEL_PROVIDER_LOCAL
        };
        ModelRef::new(provider, target_model.to_owned())
    }
}

impl ChatApp {
    /// Sets the [`SessionInteractionMode`] (`Interactive` for GUI/FFI hosts, `Headless` for background tasks).
    pub fn set_interaction_mode(&self, mode: SessionInteractionMode) {
        self.inner.set_interaction_mode(mode);
    }

    /// Returns the active [`SessionInteractionMode`].
    #[must_use]
    pub fn interaction_mode(&self) -> SessionInteractionMode {
        self.inner.interaction_mode()
    }
}

fn scoped_loop_exec_context(
    inner: &ChatAppInner,
    conv: &ConversationId,
) -> flm_agent::delivery_guard::AsyncExecutionContext {
    let mut ctx = (*inner.execution_context).clone();
    conv.as_str().clone_into(&mut ctx.run_id);
    ctx
}

type SendLocksMap = HashMap<(u64, ConversationId), Arc<Mutex<()>>>;

fn send_locks_map() -> &'static std::sync::Mutex<SendLocksMap> {
    static SEND_LOCKS: std::sync::OnceLock<std::sync::Mutex<SendLocksMap>> =
        std::sync::OnceLock::new();
    SEND_LOCKS.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

pub(super) fn purge_conversation_send_locks_for_app(app_id: u64) {
    let mut guard = send_locks_map()
        .lock()
        .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
    guard.retain(|(id, _conv), _lock| *id != app_id);
}

/// Model that served the most recent assistant message on the active branch of `tree`, if any.
fn last_assistant_model_id(tree: &ConversationTree) -> Option<String> {
    tree.active_messages()
        .into_iter()
        .rev()
        .find(|m| m.role == flm_agent::Role::Assistant)
        .and_then(|m| m.meta.model)
}

fn conversation_send_lock(inner: &Arc<ChatAppInner>, conv: &ConversationId) -> Arc<Mutex<()>> {
    let mut guard = send_locks_map()
        .lock()
        .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
    let key = (inner.app_id, conv.clone());
    Arc::clone(guard.entry(key).or_insert_with(|| Arc::new(Mutex::new(()))))
}

impl ChatApp {
    async fn call_store_actor<T>(
        &self,
        make_cmd: impl FnOnce(oneshot::Sender<Result<T, ChatError>>) -> ActorCommand,
    ) -> Result<T, ChatError> {
        let (reply, rx) = oneshot::channel();
        self.inner
            .actor_tx
            .send(make_cmd(reply))
            .await
            .map_err(|e| ChatError::Store {
                details: format!("store actor channel closed: {e}"),
            })?;
        rx.await.map_err(|e| ChatError::Internal {
            details: format!("oneshot response dropped: {e}"),
        })?
    }

    /// Retrieves the persisted session state, if any was saved.
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading from the store encounters an error.
    pub async fn get_session_state(&self) -> Result<Option<SessionState>, ChatError> {
        self.call_store_actor(|reply| ActorCommand::GetSessionState { reply })
            .await
    }

    /// Persists the UI session state across application reboots.
    ///
    /// # Errors
    /// Returns [`ChatError`] if writing to the store encounters an error.
    pub async fn put_session_state(&self, state: &SessionState) -> Result<(), ChatError> {
        self.inner.sync_runtime_session_mode(state);
        self.call_store_actor(|reply| ActorCommand::PutSessionState {
            state: Box::new(state.clone()),
            reply,
        })
        .await
    }

    /// Retrieves a persisted generation checkpoint for a turn, if one exists.
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading from the store encounters an error.
    pub async fn get_checkpoint(
        &self,
        turn_id: &str,
    ) -> Result<Option<DurableGenerationCheckpoint>, ChatError> {
        self.call_store_actor(|reply| ActorCommand::GetCheckpoint {
            turn_id: turn_id.to_owned(),
            reply,
        })
        .await
    }

    /// Persists a generation checkpoint for an active turn.
    ///
    /// # Errors
    /// Returns [`ChatError`] if writing to the store encounters an error.
    pub async fn put_checkpoint(
        &self,
        turn_id: &str,
        checkpoint: &DurableGenerationCheckpoint,
    ) -> Result<(), ChatError> {
        self.call_store_actor(|reply| ActorCommand::PutCheckpoint {
            turn_id: turn_id.to_owned(),
            checkpoint: Box::new(checkpoint.clone()),
            reply,
        })
        .await
    }

    /// Deletes a generation checkpoint for a completed turn.
    ///
    /// # Errors
    /// Returns [`ChatError`] if deleting from the store encounters an error.
    pub async fn delete_checkpoint(&self, turn_id: &str) -> Result<(), ChatError> {
        self.call_store_actor(|reply| ActorCommand::DeleteCheckpoint {
            turn_id: turn_id.to_owned(),
            reply,
        })
        .await
    }

    /// Resumes any in-flight turns from a previous session according to [`flm_config::AutoresumePolicy`].
    ///
    /// # Errors
    /// Returns [`ChatError`] if resuming turns fails.
    pub async fn resume_in_flight_turns(
        &self,
    ) -> Result<Vec<crate::resume::ResumedTurn>, ChatError> {
        Box::pin(crate::resume::resume_in_flight_turns(self)).await
    }

    /// Enforces conversation retention policy, pruning trajectories older than `retention_days`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if enforcing retention fails.
    pub async fn enforce_retention(&self, retention_days: Option<u32>) -> Result<usize, ChatError> {
        let days = match retention_days.or(self.inner.config.retention_days) {
            Some(d) => d,
            None => match self.inner.config_service.snapshot() {
                Ok(snap) => match snap.config.storage.retention_days {
                    Some(d) => d,
                    None => return Ok(0),
                },
                Err(err) => {
                    tracing::warn!("failed to snapshot config for retention enforcement: {err}");
                    return Ok(0);
                }
            },
        };
        self.call_store_actor(|reply| ActorCommand::EnforceRetention {
            retention_days: days,
            now_secs: crate::types::current_timestamp_secs(),
            reply,
        })
        .await
    }

    /// Updates the default preset's active model identifier (`L111.A.2`).
    pub async fn set_default_preset_model(&self, model_id: &str) {
        let default_id = self.inner.config.default_preset.clone();
        let mut presets = self.inner.presets.write().await;
        if let Some(preset) = presets.get_mut(&default_id) {
            preset.model = Some(model_id.to_owned());
        }
    }

    fn is_anonymous_mock_test_harness(&self) -> bool {
        let router = &self.inner.backend_router;
        router.caps().execution_path == flm_agent::ExecutionPath::Mock
            && router.model_id().trim().is_empty()
            && router.local_backends_snapshot().is_empty()
    }

    pub(crate) async fn resolve_target_model(&self, preset_id: &PresetId) -> String {
        let preset_model = self
            .inner
            .presets
            .read()
            .await
            .get(preset_id)
            .and_then(|p| p.model.clone());
        if let Some(ref raw_preset) = preset_model {
            let trimmed = raw_preset.trim();
            if !tier_sync::is_unpinned_or_auto_model_selector(trimmed) {
                if let Some(slot_raw) =
                    trimmed.strip_prefix(crate::backend::MODEL_SELECTOR_TIER_PREFIX)
                {
                    return match slot_raw.trim().parse::<flm_config::ModelTierSlot>() {
                        Ok(slot) => self
                            .inner
                            .effective_tier_config()
                            .model_tiers
                            .active
                            .get(slot)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map_or_else(|| trimmed.to_owned(), str::to_owned),
                        Err(err) => {
                            tracing::trace!(
                                selector = %trimmed,
                                error = %err,
                                "unrecognized tier selector on preset; preserving literal selector"
                            );
                            trimmed.to_owned()
                        }
                    };
                }
                if self.model_status(trimmed).await.is_ready()
                    || !self.is_anonymous_mock_test_harness()
                {
                    return trimmed.to_owned();
                }
            }
        }
        self.resolve_unpinned_target_model(preset_model).await
    }

    async fn resolve_unpinned_target_model(&self, fallback_model: Option<String>) -> String {
        // Keep using the model that is already mounted before falling back to tier slots or an
        // arbitrary ready catalogue entry, so a plain turn never silently swaps models.
        let has_configured_tiers = self.inner.config_service.snapshot().is_ok_and(|s| {
            let active = &s.config.model_tiers.active;
            flm_config::ModelTierSlot::ALL
                .into_iter()
                .any(|slot| active.get(slot).is_some())
        });
        let router = &self.inner.backend_router;
        let mounted = router.model_id().trim();
        if !mounted.is_empty() && mounted != crate::names::MODEL_ID_UNCONFIGURED {
            if router.caps().execution_path == flm_agent::ExecutionPath::Remote {
                if !has_configured_tiers {
                    return mounted.to_owned();
                }
            } else if self.model_status(mounted).await.is_ready() {
                return mounted.to_owned();
            }
        }
        match self.inner.config_service.snapshot() {
            Ok(snap) => {
                let active = &snap.config.model_tiers.active;
                for slot in [
                    flm_config::ModelTierSlot::Small,
                    flm_config::ModelTierSlot::Large,
                    flm_config::ModelTierSlot::Tiny,
                    flm_config::ModelTierSlot::SmallCloud,
                    flm_config::ModelTierSlot::LargeCloud,
                ] {
                    if let Some(id) = active.get(slot)
                        && self.model_status(id).await.is_ready()
                    {
                        return id.to_owned();
                    }
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "config snapshot unavailable while resolving target model");
            }
        }
        {
            let cat = self.inner.catalogue.read().await;
            if let Some(ready_entry) = cat.list_models().into_iter().find(|e| e.status.is_ready()) {
                return ready_entry.id;
            }
        }
        match fallback_model {
            Some(m) => m,
            None => crate::catalogue::DEFAULT_MODEL_NAME.to_owned(),
        }
    }

    /// Binds [`flm_agent::ObservationStore::with_scope`] via [`flm_agent::AgentLoop::with_conversation_id`]
    /// for `conv` on a conversation-scoped [`ToolRegistry`] (`L83.C.1`).
    ///
    /// Updates the default shared `self.inner.tools` observation scope only when no other turn is
    /// currently active, preventing concurrent turns from clobbering each other's scope.
    #[must_use]
    pub fn bind_conversation_observation_scope(
        &self,
        conv: &ConversationId,
    ) -> flm_agent::AgentLoop {
        let scoped_reg = (*self.inner.tools_for_conversation(conv)).clone();
        let scoped_loop = flm_agent::AgentLoop::new(scoped_reg)
            .with_execution_context(scoped_loop_exec_context(&self.inner, conv))
            .with_conversation_id(conv.clone());
        let no_active_turns = self
            .inner
            .active_turns
            .try_lock()
            .is_ok_and(|g| g.is_empty());
        if no_active_turns {
            let mut base = (*self.inner.tools()).clone();
            let store = base.observation_store().with_scope(conv.clone());
            base.register_observation_tool(store);
            let updated_reg = Arc::new(base);
            match self.inner.tools.write() {
                Ok(mut guard) => *guard = updated_reg,
                Err(poisoned) => *poisoned.into_inner() = updated_reg,
            }
        }
        scoped_loop
    }

    /// Appends user input and starts a generation turn, validating model readiness.
    ///
    /// If a turn is already active on `conv`, this method never cancels or overwrites the
    /// in-flight turn; instead it serializes the follow-up turn behind the active turn on `conv`
    /// and reloads the updated [`ConversationTree`] once the active turn finishes (`L171.D.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if target model is not ready or turn initiation fails.
    pub async fn send(
        &self,
        conv: ConversationId,
        mut input: UserInput,
    ) -> Result<TurnStream, ChatError> {
        if input.attachments.is_empty() && input.text.trim().starts_with('/') {
            return Box::pin(self.execute_slash_command_turn(conv, input)).await;
        }
        let send_lock = conversation_send_lock(&self.inner, &conv);
        match send_lock.clone().try_lock_owned() {
            Ok(guard) => {
                if self
                    .find_active_turn_for_conversation(&conv)
                    .await
                    .is_none()
                {
                    let stream = Box::pin(self.send_prepared_turn(conv, input)).await?;
                    drop(guard);
                    return Ok(stream);
                }
                drop(guard);
            }
            Err(err) => {
                tracing::debug!(
                    conv_id = %conv,
                    error = %err,
                    "Conversation send_lock is currently held; queueing follow-up turn"
                );
            }
        }
        let initial_tree = self.get_conversation(&conv).await?;
        let history_tokens = Self::estimate_tree_history_tokens(&initial_tree);
        let conversation_last_model = last_assistant_model_id(&initial_tree);
        let resolved_send = self
            .resolve_send_model_and_shortcut(
                &initial_tree.preset,
                &mut input,
                history_tokens,
                conversation_last_model.as_deref(),
            )
            .await?;
        let target_model = match self.evaluate_turn_device_policy(&resolved_send.model_id) {
            Some(eval) => eval.routing.selected_model,
            None => resolved_send.model_id,
        };
        self.validate_model_ready(&target_model).await?;
        if resolved_send.routing_kind == SendModelRoutingKind::ExplicitPinned
            && !self.model_status(&target_model).await.is_ready()
        {
            let verified = self.inner.try_resolve_strict_model_backend(&target_model)?;
            tracing::trace!(
                target_model = %target_model,
                resolved_backend_model = %verified.model_id(),
                "verified explicit pinned model backend before deferred turn dispatch"
            );
        }

        let (tx, rx) = mpsc::channel(256);
        let app = self.clone();
        crate::ownership::spawn_managed(crate::ownership::AsyncTaskKind::Turn, async move {
            let guard = send_lock.lock_owned().await;
            while app.find_active_turn_for_conversation(&conv).await.is_some() {
                if tx.is_closed() {
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            if tx.is_closed() {
                return;
            }
            match Box::pin(app.send_prepared_turn(conv, input)).await {
                Ok(mut inner_stream) => {
                    drop(guard);
                    while let Some(ev) = inner_stream.next().await {
                        if tx.send(ev).await.is_err() {
                            break;
                        }
                    }
                }
                Err(err) => {
                    drop(guard);
                    if let Err(send_err) = tx.send(ChatEvent::Error(err)).await {
                        tracing::trace!("deferred turn subscriber dropped receiver: {send_err}");
                    }
                }
            }
        });
        Ok(TurnStream::new(rx))
    }

    async fn ensure_target_local_model_mounted(
        &self,
        target_model: &mut String,
        routing_kind: SendModelRoutingKind,
    ) -> Result<(), ChatError> {
        let turn_scoped_is_remote = match self.inner.try_resolve_strict_model_backend(target_model)
        {
            Ok(resolved) => resolved.caps().execution_path == flm_agent::ExecutionPath::Remote,
            Err(err) => {
                tracing::trace!(
                    target_model = %target_model,
                    error = %err,
                    "target model not yet strictly resolved prior to local mount check"
                );
                false
            }
        };
        let is_non_local_target = flm_config::is_os_system_model_id(target_model)
            || self.resolve_remote_or_peer_backend(target_model).is_some()
            || turn_scoped_is_remote;
        let is_resident_locally = |id: &str| {
            self.inner
                .backend_router
                .registered_backend_for_model(id)
                .is_some()
                || self
                    .inner
                    .backend_router
                    .mounted_local_model_id()
                    .is_some_and(|mid| mid.eq_ignore_ascii_case(id.trim()))
        };
        if !is_non_local_target
            && !is_resident_locally(target_model)
            && self.inner.active_turns.lock().await.is_empty()
            && let Some(mounter) = self.local_model_mounter()
        {
            let mounted_by_host = match mounter.mount_local_model(self, target_model).await {
                Ok(flag) => flag,
                Err(err) => {
                    if routing_kind == SendModelRoutingKind::ExplicitPinned {
                        let err_msg = err.to_string();
                        return Err(if err_msg.contains(target_model.as_str()) {
                            err
                        } else {
                            ChatError::BackendError {
                                details: format!(
                                    "failed to mount explicitly pinned local model '{target_model}': {err_msg}"
                                ),
                            }
                        });
                    }
                    if let Some(actual) = self.inner.backend_router.mounted_local_model_id()
                        && !actual.trim().is_empty()
                    {
                        tracing::warn!(
                            requested = %target_model,
                            actual = %actual,
                            error = %err,
                            "mounting target local model failed; falling back to currently mounted model"
                        );
                        false
                    } else {
                        return Err(err);
                    }
                }
            };
            if !mounted_by_host && !is_resident_locally(target_model) {
                match routing_kind {
                    SendModelRoutingKind::ExplicitPinned => {
                        if !self.is_anonymous_mock_test_harness() {
                            let mounted_note =
                                match self.inner.backend_router.mounted_local_model_id() {
                                    Some(actual) if !actual.trim().is_empty() => {
                                        format!("currently mounted model is '{actual}'")
                                    }
                                    _ => String::from("no local model is currently mounted"),
                                };
                            return Err(ChatError::BackendError {
                                details: format!(
                                    "host mounter declined or failed to mount explicitly pinned local model '{target_model}' ({mounted_note})"
                                ),
                            });
                        }
                    }
                    SendModelRoutingKind::AutoOrUnpinned => {
                        if self.backend().caps().execution_path != crate::ExecutionPath::Mock
                            && let Some(actual) = self.inner.backend_router.mounted_local_model_id()
                            && !actual.trim().is_empty()
                            && !actual.eq_ignore_ascii_case(target_model)
                        {
                            tracing::warn!(
                                requested = %target_model,
                                actual = %actual,
                                "requested local model was not mounted by host; binding turn to actually mounted model"
                            );
                            *target_model = actual;
                        }
                    }
                }
            }
        }
        if routing_kind == SendModelRoutingKind::ExplicitPinned {
            let verified = self.inner.try_resolve_strict_model_backend(target_model)?;
            tracing::trace!(
                target_model = %target_model,
                resolved_backend_model = %verified.model_id(),
                "verified strict backend for explicitly pinned turn"
            );
        }
        Ok(())
    }

    async fn send_prepared_turn(
        &self,
        conv: ConversationId,
        mut input: UserInput,
    ) -> Result<TurnStream, ChatError> {
        let mut tree = self.get_conversation(&conv).await?;
        crate::commands::rewind::with_conversation_redo_stack(&conv, |stack| {
            stack.clear_redo();
        });
        if !self.has_pending_approval_for_conversation(&conv).await {
            self.resume_queue(&conv).await;
        }
        let mut st = self
            .get_session_state()
            .await?
            .unwrap_or_else(SessionState::default);
        if st.active_conversation_id.as_ref() != Some(&conv) {
            st.active_conversation_id = Some(conv.clone());
            if self.is_conversation_ephemeral(&conv) {
                self.inner.sync_runtime_session_mode(&st);
            } else {
                self.put_session_state(&st).await?;
            }
        }
        let history_tokens = Self::estimate_tree_history_tokens(&tree);
        let conversation_last_model = last_assistant_model_id(&tree);
        let resolved_send = self
            .resolve_send_model_and_shortcut(
                &tree.preset,
                &mut input,
                history_tokens,
                conversation_last_model.as_deref(),
            )
            .await?;
        let routing_kind = resolved_send.routing_kind;
        let direct_reply_shortcut = resolved_send.direct_reply_shortcut;
        let mut target_model = match self.evaluate_turn_device_policy(&resolved_send.model_id) {
            Some(eval) => eval.routing.selected_model,
            None => resolved_send.model_id,
        };
        self.validate_model_ready(&target_model).await?;
        self.ensure_target_local_model_mounted(&mut target_model, routing_kind)
            .await?;
        if self.compact_tree_after_model_switch(&conv, &mut tree).await {
            self.save_tree(&conv, tree.clone(), Vec::new()).await?;
        }
        let priority = if self.inner.foreground_conversation.read().await.as_ref() == Some(&conv) {
            RunPriority::Interactive
        } else {
            RunPriority::Background
        };
        let branch = tree.active_branch();
        let effective_text = input.effective_prompt_text();
        tree.append_user_message_with_store(
            effective_text,
            input.attachments,
            Some(&self.inner.attachments),
        )?;
        let asst_msg_id = tree.append_assistant_placeholder(Some(target_model.clone()))?;
        let mode = self.inner.effective_session_mode(&conv);
        let model_ref = self.inner.model_ref_for_target(&target_model);
        let spec = RunSpec {
            conversation: conv,
            branch,
            model: model_ref,
            priority,
            mode,
            parent: None,
            enable_thinking_override: input.enable_thinking,
        };
        Ok(Box::pin(self.start_turn_for_run_with_shortcut(
            spec,
            tree,
            asst_msg_id,
            direct_reply_shortcut,
        ))
        .await?
        .stream)
    }

    /// Stops the active turn scoped to `conv` when `Some`, or the foreground/any active turn when `None` (`L171.D.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if stopping the turn fails.
    pub async fn stop_active_turn_for_conversation(
        &self,
        conv: Option<&ConversationId>,
    ) -> Result<(), ChatError> {
        crate::turn_control::stop_active_turn_for_conversation(&self.inner, conv).await
    }

    /// Returns all currently active [`TurnId`]s across all conversations (`L171.D.1`).
    pub async fn active_turn_ids(&self) -> Vec<TurnId> {
        self.inner
            .active_turns
            .lock()
            .await
            .keys()
            .cloned()
            .collect()
    }

    /// Returns `true` if `conv` currently has an in-flight generation turn (`L171.D.1`).
    pub async fn is_conversation_streaming(&self, conv: &ConversationId) -> bool {
        self.find_active_turn_for_conversation(conv).await.is_some()
    }

    async fn has_pending_approval_for_conversation(&self, conv: &ConversationId) -> bool {
        let active_turn = self.find_active_turn_for_conversation(conv).await;
        let pending = self.inner.pending_approvals.lock().await;
        if pending.is_empty() {
            return false;
        }
        if pending.values().any(|p| {
            p.turn_id.as_str() == conv.as_str() || active_turn.as_ref() == Some(&p.turn_id)
        }) {
            return true;
        }
        let pending_ids: std::collections::HashSet<String> =
            pending.keys().map(|k| k.as_str().to_owned()).collect();
        drop(pending);
        match self
            .inner
            .runtime_persistence
            .redb_store
            .load_pending_approvals()
            .await
        {
            Ok(records) => records
                .iter()
                .any(|r| r.conversation_id == *conv && pending_ids.contains(&r.approval_id)),
            Err(err) => {
                tracing::debug!(error = %err, "failed checking redb pending approvals in send");
                false
            }
        }
    }

    fn estimate_tree_history_tokens(tree: &ConversationTree) -> usize {
        const CHARS_PER_ESTIMATED_TOKEN: usize = 4;
        const MESSAGE_FRAMING_OVERHEAD_TOKENS: usize = 4;
        tree.active_messages()
            .iter()
            .map(|m| {
                m.content
                    .iter()
                    .map(|p| match p {
                        flm_agent::ContentPart::Text(t) | flm_agent::ContentPart::Reasoning(t) => {
                            t.len().div_ceil(CHARS_PER_ESTIMATED_TOKEN)
                        }
                        flm_agent::ContentPart::ToolCall {
                            name, arguments, ..
                        } => name
                            .len()
                            .saturating_add(arguments.len())
                            .div_ceil(CHARS_PER_ESTIMATED_TOKEN),
                        flm_agent::ContentPart::ToolResult { output, .. } => {
                            output.len().div_ceil(CHARS_PER_ESTIMATED_TOKEN)
                        }
                    })
                    .sum::<usize>()
                    .saturating_add(MESSAGE_FRAMING_OVERHEAD_TOKENS)
            })
            .sum()
    }

    const fn apply_plan_thinking_mode_if_unset(
        input: &mut UserInput,
        mode: flm_config::tiers::RecommendedThinkingMode,
    ) {
        if input.enable_thinking.is_none() {
            input.enable_thinking = match mode {
                flm_config::tiers::RecommendedThinkingMode::Off => Some(false),
                flm_config::tiers::RecommendedThinkingMode::Deep
                | flm_config::tiers::RecommendedThinkingMode::Max => Some(true),
                flm_config::tiers::RecommendedThinkingMode::Light
                | flm_config::tiers::RecommendedThinkingMode::Normal => None,
            };
        }
    }

    async fn resolve_non_auto_send_model(
        &self,
        preset_id: &PresetId,
        selector: NonAutoSelector<'_>,
        input: &mut UserInput,
        est_tokens: usize,
    ) -> Result<ResolvedSendModel, ChatError> {
        let (raw, from_override) = match selector {
            NonAutoSelector::ModelOverride(m) => (m, true),
            NonAutoSelector::PresetModel(m) => (m, false),
            NonAutoSelector::Unpinned => {
                return Ok(ResolvedSendModel {
                    model_id: self.resolve_target_model(preset_id).await,
                    routing_kind: SendModelRoutingKind::AutoOrUnpinned,
                    direct_reply_shortcut: None,
                });
            }
        };
        if raw.starts_with(crate::backend::MODEL_SELECTOR_TIER_PREFIX) {
            let slot_str = raw
                .trim_start_matches(crate::backend::MODEL_SELECTOR_TIER_PREFIX)
                .trim();
            return match slot_str.parse::<flm_config::ModelTierSlot>() {
                Ok(slot) => {
                    let plan = self
                        .schedule_turn_with_pre_agent_for_input(
                            input,
                            flm_config::tiers::TurnRoutingDirective::PinTier {
                                tier: slot,
                                thinking_override: None,
                            },
                            est_tokens,
                        )
                        .await?;
                    Self::apply_plan_thinking_mode_if_unset(input, plan.applied_thinking_mode);
                    Ok(ResolvedSendModel {
                        model_id: plan.final_model_id,
                        routing_kind: SendModelRoutingKind::ExplicitPinned,
                        direct_reply_shortcut: plan.direct_reply_shortcut,
                    })
                }
                Err(err) => {
                    tracing::debug!(error = %err, slot = slot_str, "unrecognized tier slot override; treating as literal model id");
                    Ok(ResolvedSendModel {
                        model_id: raw.to_owned(),
                        routing_kind: SendModelRoutingKind::ExplicitPinned,
                        direct_reply_shortcut: None,
                    })
                }
            };
        }
        if tier_sync::is_unpinned_or_auto_model_selector(raw) {
            return Ok(ResolvedSendModel {
                model_id: self.resolve_unpinned_target_model(None).await,
                routing_kind: SendModelRoutingKind::AutoOrUnpinned,
                direct_reply_shortcut: None,
            });
        }
        if from_override
            || !self.is_anonymous_mock_test_harness()
            || self.model_status(raw).await.is_ready()
        {
            return Ok(ResolvedSendModel {
                model_id: raw.to_owned(),
                routing_kind: SendModelRoutingKind::ExplicitPinned,
                direct_reply_shortcut: None,
            });
        }
        Ok(ResolvedSendModel {
            model_id: self
                .resolve_unpinned_target_model(Some(raw.to_owned()))
                .await,
            routing_kind: SendModelRoutingKind::AutoOrUnpinned,
            direct_reply_shortcut: None,
        })
    }

    async fn resolve_send_model_and_shortcut(
        &self,
        preset_id: &PresetId,
        input: &mut UserInput,
        history_tokens: usize,
        conversation_last_model: Option<&str>,
    ) -> Result<ResolvedSendModel, ChatError> {
        const CHARS_PER_ESTIMATED_TOKEN: usize = 4;
        const MIN_ESTIMATED_PROMPT_TOKENS: usize = 16;
        const MAX_ESTIMATED_CONTEXT_TOKENS: u32 = 16_777_216;
        const MIN_AUTO_PICK_MODELS: usize = 2;
        const FALLBACK_REASON_PREFIX: &str = "fallback";
        let est_tokens = input
            .text
            .len()
            .div_ceil(CHARS_PER_ESTIMATED_TOKEN)
            .max(MIN_ESTIMATED_PROMPT_TOKENS);
        let est_total_tokens = history_tokens.saturating_add(est_tokens);
        let est_total_u32 = match u32::try_from(est_total_tokens) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, "clamping estimated context tokens to domain cap");
                MAX_ESTIMATED_CONTEXT_TOKENS
            }
        };
        let mut direct_reply_shortcut: Option<flm_runtime::DirectReplyShortcut> = None;
        let (default_cloud_policy, has_configured_tiers) = self
            .inner
            .config_service
            .snapshot()
            .map_or((flm_config::TurnCloudPolicy::Auto, false), |s| {
                let active = &s.config.model_tiers.active;
                let any_tier = flm_config::ModelTierSlot::ALL
                    .into_iter()
                    .any(|slot| active.get(slot).is_some());
                (s.config.model_tiers.default_cloud_policy, any_tier)
            });
        let override_selector = input
            .model_override
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let preset_selector = if override_selector.is_none() {
            self.inner
                .presets
                .read()
                .await
                .get(preset_id)
                .and_then(|p| p.model.clone())
                .map(|m| m.trim().to_owned())
                .filter(|m| !m.is_empty())
        } else {
            None
        };
        let has_override = override_selector.is_some();
        let effective_selector = override_selector.or(preset_selector);
        let auto_policy = effective_selector.as_deref().and_then(|raw| {
            if raw.eq_ignore_ascii_case(crate::backend::MODEL_SELECTOR_AUTO)
                || raw.eq_ignore_ascii_case(crate::backend::MODEL_SELECTOR_TIER_AUTO)
            {
                Some(default_cloud_policy)
            } else {
                match flm_config::tiers::ModelSelector::parse(raw) {
                    Ok(flm_config::tiers::ModelSelector::Auto(policy)) => Some(policy),
                    Ok(_) => None,
                    Err(err) => {
                        tracing::trace!(selector = %raw, error = %err, "non-auto model selector");
                        None
                    }
                }
            }
        });
        let Some(cloud_policy) = auto_policy else {
            let selector = match effective_selector.as_deref() {
                Some(raw) if has_override => NonAutoSelector::ModelOverride(raw),
                Some(raw) => NonAutoSelector::PresetModel(raw),
                None => NonAutoSelector::Unpinned,
            };
            return self
                .resolve_non_auto_send_model(preset_id, selector, input, est_tokens)
                .await;
        };
        let try_auto_pick = |prompt_text: &str| {
            let router = &self.inner.backend_router;
            if router.registered_models_sorted_by_capacity().len() >= MIN_AUTO_PICK_MODELS {
                router.auto_pick_model_for_turn(prompt_text, est_total_u32)
            } else {
                None
            }
        };
        let is_preset_auto_without_override = !has_override
            && effective_selector
                .as_deref()
                .is_some_and(|sel| sel.eq_ignore_ascii_case(crate::backend::MODEL_SELECTOR_AUTO));
        if !has_configured_tiers && is_preset_auto_without_override {
            let router = &self.inner.backend_router;
            if router.caps().execution_path == flm_agent::ExecutionPath::Remote {
                let mounted_remote = router.model_id().trim();
                if !mounted_remote.is_empty()
                    && mounted_remote != crate::names::MODEL_ID_UNCONFIGURED
                {
                    return Ok(ResolvedSendModel {
                        model_id: mounted_remote.to_owned(),
                        routing_kind: SendModelRoutingKind::AutoOrUnpinned,
                        direct_reply_shortcut: None,
                    });
                }
            }
            if let Some(auto_picked) = try_auto_pick(&input.text) {
                return Ok(ResolvedSendModel {
                    model_id: auto_picked,
                    routing_kind: SendModelRoutingKind::AutoOrUnpinned,
                    direct_reply_shortcut: None,
                });
            }
        }
        let requested_model = match self
            .schedule_conversation_turn_with_pre_agent(
                input,
                conversation_last_model,
                flm_config::tiers::TurnRoutingDirective::SmartSchedule { cloud_policy },
                est_tokens,
            )
            .await
        {
            Ok(plan) => {
                direct_reply_shortcut = plan.direct_reply_shortcut;
                let is_format_fallback = matches!(
                    plan.trace.triage_decision,
                    Some(flm_config::TriageDecision::ContinueWithTools { ref reason, .. })
                        if reason.starts_with(FALLBACK_REASON_PREFIX)
                );
                if !is_format_fallback {
                    Self::apply_plan_thinking_mode_if_unset(input, plan.applied_thinking_mode);
                }
                if is_format_fallback && let Some(auto_picked) = try_auto_pick(&input.text) {
                    auto_picked
                } else {
                    plan.final_model_id
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "pre-agent turn schedule failed; falling back to auto_pick or unpinned target model");
                if let Some(auto_picked) = try_auto_pick(&input.text) {
                    auto_picked
                } else {
                    self.resolve_unpinned_target_model(None).await
                }
            }
        };
        Ok(ResolvedSendModel {
            model_id: requested_model,
            routing_kind: SendModelRoutingKind::AutoOrUnpinned,
            direct_reply_shortcut,
        })
    }

    /// Gracefully shuts down the chat application runtime (`L80.I.3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if durable ledger or app state snapshot persistence fails.
    pub async fn shutdown(&self) -> Result<(), ChatError> {
        self.shutdown_mcp().await;
        app_mount::shutdown_chat_app(self).await
    }

    /// Switches the active branch for a conversation and persists the updated tree state.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the conversation or branch does not exist or saving fails.
    pub async fn switch_branch(
        &self,
        conv: &ConversationId,
        branch: &BranchId,
    ) -> Result<(), ChatError> {
        let mut tree = self.get_conversation(conv).await?;
        tree.switch_to_branch(branch)?;
        self.sync_workspace_to_tree_cursor(&tree).await?;
        if self.is_conversation_ephemeral(conv) {
            self.inner.save_ephemeral_tree(conv, tree);
            return Ok(());
        }
        self.call_store_actor(|reply| ActorCommand::SaveConversation {
            id: conv.clone(),
            tree: Box::new(tree),
            events: Vec::new(),
            reply,
        })
        .await
    }

    /// Submits a user message turn for `id`, detaching and returning any speculative prefill receipt (`L153.H.4`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if turn initiation fails.
    pub async fn send_message(
        &self,
        id: &ConversationId,
        input: UserInput,
    ) -> Result<
        (
            TurnStream,
            Option<crate::speculative_prefill::SpeculativePrefillReceipt>,
        ),
        ChatError,
    > {
        let stream = self.send(id.clone(), input).await?;
        let receipt = self.inner.speculative_prefill.last_receipt(id);
        Ok((stream, receipt))
    }

    /// Explicitly sets and persists the sticky thinking mode for `id` (`L153.A.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if loading or saving the conversation fails.
    pub async fn set_thinking_mode_for_conversation(
        &self,
        id: &ConversationId,
        mode: bool,
    ) -> Result<crate::turn_prompt::ThinkingResolution, ChatError> {
        let mut tree = self.get_conversation(id).await?;
        let turn = tree.nodes.len();
        crate::turn_prompt::set_conversation_thinking_mode(self, id, mode, turn);
        let res = crate::turn_prompt::ThinkingResolution {
            mode,
            decided_at_turn: turn,
        };
        tree.set_thinking_resolution(Some(res));
        self.save_conversation(id, tree).await?;
        Ok(res)
    }
}

// Domain submodule re-exports (`L113.B.2`).
