use std::{collections::HashMap, fmt, sync::Arc};

use flm_agent::{
    BackendCaps, InferenceBackend, Policy, ToolRegistry, durable::DurableGenerationCheckpoint,
};
use tokio::sync::{Mutex, RwLock, broadcast, mpsc, oneshot};

pub use crate::app_mount::{ChatConfig, RegeneratedTurn, StartedTurn, StatsHandle, TurnStream};
use crate::{
    attachments::{AttachmentStore, GcReport},
    catalogue::ModelCatalogue,
    error::ChatError,
    events::ChatEvent,
    presets::PresetRegistry,
    queue::TurnQueueController,
    run::{ModelRef, RunHandle, RunId, RunPriority, RunRegistry, RunSpec, SessionExecutionMode},
    search::{ConversationSearchIndex, ConversationSearchResult},
    session_state::SessionState,
    stats::{AggregateStats, StatsTracker},
    store::ConversationStore,
    store_actor::ActorCommand,
    tree::ConversationTree,
    types::{
        AttachmentRef, BranchId, ConversationId, ConversationSummary, Page, PresetId, StatsFrame,
        TurnId, UserInput,
    },
};

/// Boxed future returned by [`LocalModelMounter::mount_local_model`].
pub type LocalModelMountFuture<'a> =
    std::pin::Pin<Box<dyn Future<Output = Result<bool, ChatError>> + Send + 'a>>;

/// Callback trait allowing host runtimes (such as `flm-ffi`) to mount an installed local weight
/// model on demand when `Auto` or tier routing selects a local model that is not yet loaded in RAM.
pub trait LocalModelMounter: Send + Sync {
    /// Mounts `model_id` onto `app` and returns `Ok(true)` if the model is now active.
    fn mount_local_model<'a>(
        &'a self,
        app: &'a ChatApp,
        model_id: &'a str,
    ) -> LocalModelMountFuture<'a>;
}

static NEXT_CHAT_APP_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub(crate) fn allocate_next_chat_app_id() -> u64 {
    NEXT_CHAT_APP_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Internal shared state for [`ChatApp`].
pub struct ChatAppInner {
    /// Monotonic process-unique instance identifier preventing ABA pointer reuse (`BUG-04`).
    pub app_id: u64,
    /// Active runtime configuration.
    pub config: ChatConfig,
    /// Connected inference backend.
    pub backend: Arc<dyn InferenceBackend>,
    /// Backend router for switching.
    pub backend_router: Arc<crate::backend::BackendRouter>,
    /// Thread-safe preset registry.
    pub presets: RwLock<PresetRegistry>,
    /// Tool registry with registered capabilities.
    pub tools: std::sync::RwLock<Arc<ToolRegistry>>,
    /// Active host device bridge handle for querying telemetry, sensors, and native OS intents.
    pub host_device_bridge:
        std::sync::RwLock<Option<Arc<dyn flm_agent::tools::device::HostDeviceBridge>>>,
    /// Most recent autonomous model routing decision based on hardware telemetry.
    pub active_device_routing:
        std::sync::RwLock<Option<flm_agent::tools::device::ModelRoutingDecision>>,
    /// Whether hands-free auto-TTS is currently enabled for incoming turns.
    pub active_auto_tts_enabled: std::sync::atomic::AtomicBool,
    /// Dynamic security policy engine.
    pub policy: Arc<RwLock<Policy>>,
    /// Telemetry broadcasting handle.
    pub stats: StatsHandle,
    /// Statistics coordinator and sliding window tracker.
    pub stats_tracker: Arc<StatsTracker>,
    /// Installed model catalogue.
    pub catalogue: Arc<RwLock<ModelCatalogue>>,
    /// Content-addressed attachment store.
    pub attachments: Arc<AttachmentStore>,
    /// In-memory conversation and message search index.
    pub search_index: Arc<RwLock<ConversationSearchIndex>>,
    /// Store actor command channel.
    pub actor_tx: mpsc::Sender<ActorCommand>,
    /// Spawned turn tasks keyed by turn; detached on normal completion, aborted as a last
    /// resort by [`ChatApp::stop`].
    pub active_turns: Arc<Mutex<HashMap<TurnId, crate::turn_control::TurnTaskHandle>>>,
    /// Snapshots of turns currently frozen between tool emission and tool execution (`L81.L`).
    pub paused_turns: Arc<Mutex<HashMap<TurnId, crate::turn_control::PausedToolCallSnapshot>>>,
    /// Turns marked to freeze before their next tool execution (`L81.L`).
    pub pre_paused_turns: Arc<Mutex<std::collections::HashSet<TurnId>>>,
    /// Pending interactive tool approval channels, tagged with the turn parked on each.
    pub pending_approvals:
        Arc<Mutex<HashMap<crate::types::ApprovalId, crate::turn_control::PendingApproval>>>,
    /// Per-conversation dual-mode message queues.
    pub queues: Arc<Mutex<HashMap<ConversationId, TurnQueueController>>>,
    /// Active multi-agent run handles and cancellation triggers.
    pub active_runs: Arc<Mutex<HashMap<RunId, RunHandle>>>,
    /// Registry and telemetry aggregator for agent runs.
    pub run_registry: Arc<RunRegistry>,
    /// Focused foreground conversation identifier for scheduling priority elevation.
    pub foreground_conversation: Arc<RwLock<Option<ConversationId>>>,
    /// Shared bookmark store preserved across context compactions.
    pub bookmarks: flm_agent::BookmarkStore,
    /// Draft-preserving prompt history navigator.
    pub prompt_history: Arc<RwLock<crate::prompt_history::PromptHistoryState>>,
    /// Broadcast channel for application-level events such as context compaction.
    pub event_tx: broadcast::Sender<ChatEvent>,
    /// Most recent context compaction event recorded per conversation.
    pub last_compaction_events: std::sync::RwLock<HashMap<ConversationId, ChatEvent>>,
    /// Active configuration service managing schema persistence and hot-reload.
    pub config_service: Arc<crate::config_service::ConfigService>,
    /// Optional attached Jujutsu workspace engine for branch checkouts and swarm merges.
    pub workspace_vcs: Arc<RwLock<Option<flm_vcs::JjWorkspaceEngine>>>,
    /// Durable ledger, cold-start recovery, and app-state snapshot persistence (`L72.D.1`, `L72.D.2`, `L75.J.1`, `L75.J.3`).
    pub runtime_persistence: Arc<crate::cold_start::RuntimePersistenceState>,
    /// Shared asynchronous execution context (`L73.D.2`, `L73.D.3`).
    pub execution_context: Arc<flm_agent::delivery_guard::AsyncExecutionContext>,
    /// Background deadline-sleeping timer wheel driver (`L80.I.1`, `L80.I.3`).
    pub timer_driver: flm_agent::tools::schedule::TimerWheelDriver,
    /// Shared MCP client manager, progressive skill loader, and hook registry (`L79.A.1`, `L79.A.2`, `L79.B.1`).
    pub subsystems: Arc<crate::agent_subsystems::AgentSubsystemState>,
    /// Content-addressed workspace checkpoint manager for `/undo` and `/rewind` (`L27.11`, `L78.A.1`).
    pub checkpoint_manager: Arc<crate::checkpoint::WorkspaceCheckpointManager>,
    /// Multiplexed workspace terminal hub implementing `TerminalExecutionSink` (`L92.B.1`).
    pub terminal_hub: Arc<crate::terminal::TerminalSessionHub>,
    /// Rust-owned conversation overview index and unread badge state (`L95.A.1`, `L95.C.1`).
    pub overview_index: Arc<crate::overview::ConversationOverviewIndex>,
    /// App-wide decision & attention alert hub and OS notification dispatcher (`L95.D.1`).
    pub attention_hub: Arc<crate::attention::DecisionAndAttentionHub>,
    /// Last observed `RedbTrajectoryStore::store_generation` for automatic cross-process (`Flutter <-> CLI`) sync (`L95.F.1`).
    pub last_seen_store_generation: std::sync::atomic::AtomicU64,
    /// Shared multi-session lifecycle, prefix cache and tiering registry (`L83.B.5`).
    #[cfg(feature = "local-inference")]
    pub session_registry: Arc<std::sync::Mutex<flm_runtime::SessionRegistry>>,
    /// Shared yield handler for automatic parent session demotion (`L83.B.5`).
    #[cfg(feature = "local-inference")]
    pub yield_handler: Arc<flm_runtime::SessionRegistryYieldHandler>,
    /// Background speculative prefill manager while typing in composer (`L153.H.4`).
    pub speculative_prefill: Arc<crate::speculative_prefill::SpeculativePrefillManager>,
    /// Step-boundary Deficit Round-Robin (`DRR`) local step scheduler (`L178.C.2`).
    pub step_scheduler: Arc<crate::step_scheduler::LocalStepScheduler>,
    /// Optional host callback for mounting installed local weight models on demand.
    pub local_model_mounter: std::sync::RwLock<Option<Arc<dyn LocalModelMounter>>>,
    /// Registered runtime secret resolver (`vault:<wire_key>` / `env:<VAR>`) (`Wave R3`).
    pub secret_resolver: std::sync::RwLock<Option<SecretResolver>>,
    /// Programmatic `[model_tiers]` overrides passed on [`ChatConfig`] prior to file hydration.
    pub caller_model_tiers: std::sync::RwLock<flm_config::ModelTiersConfig>,
    /// Explicit programmatic/CLI override for `[model_tiers].orchestrator_subagent_mode` that
    /// takes strict precedence over `agent.toml` (`None` defers to `agent.toml`).
    pub caller_orchestrator_mode_override:
        std::sync::RwLock<Option<flm_config::OrchestratorSubagentMode>>,
    /// Programmatic `[backends.remote]` overrides passed on [`ChatConfig`] prior to file hydration.
    pub caller_remote_backends: std::sync::RwLock<Vec<flm_config::RemoteBackendConfig>>,
    /// Live `[sampling]` user overrides updated synchronously on every config hot-reload.
    pub live_sampling: std::sync::RwLock<crate::radix_cache::LiveSamplingOverrides>,
    /// Explicitly configured session interaction mode (`Headless` by default; `Interactive` for GUI/FFI hosts).
    pub interaction_mode: std::sync::atomic::AtomicU8,
}

impl ChatAppInner {
    /// Returns the active `[sampling]` user overrides without heap allocation.
    #[must_use]
    pub fn live_sampling(&self) -> crate::radix_cache::LiveSamplingOverrides {
        match self.live_sampling.read() {
            Ok(guard) => *guard,
            Err(poisoned) => *poisoned.into_inner(),
        }
    }

    /// Resolves effective sampling overrides for `active_model_id`, overlaying any matching
    /// `[sampling.per_model.<model_id>]` entry on top of global `[sampling]` overrides.
    #[must_use]
    pub fn live_sampling_for_model(
        &self,
        active_model_id: &str,
    ) -> crate::radix_cache::LiveSamplingOverrides {
        match self.config_service.snapshot() {
            Ok(snap) => {
                let mut resolved = crate::radix_cache::LiveSamplingOverrides::for_model(
                    &snap,
                    None,
                    active_model_id,
                );
                resolved.fill_unset_from(self.live_sampling());
                if snap
                    .config
                    .sampling
                    .override_for_model(active_model_id)
                    .is_none()
                    && let Some(cold_ov) = self
                        .config
                        .agent_config
                        .sampling
                        .override_for_model(active_model_id)
                {
                    resolved.apply_model_override(cold_ov);
                }
                resolved
            }
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    model = %active_model_id,
                    "config_service snapshot unavailable for per-model sampling; using cold-start"
                );
                crate::radix_cache::LiveSamplingOverrides::from_cold_start_for_model(
                    &self.config.agent_config.sampling,
                    active_model_id,
                )
            }
        }
    }

    /// Refreshes [`Self::live_sampling`] from a hot-reloaded [`flm_config::ConfigOverviewSnapshot`].
    pub fn update_live_sampling_from_snapshot(&self, snap: &flm_config::ConfigOverviewSnapshot) {
        let updated = crate::radix_cache::LiveSamplingOverrides::from_snapshot(snap, None);
        match self.live_sampling.write() {
            Ok(mut guard) => *guard = updated,
            Err(poisoned) => *poisoned.into_inner() = updated,
        }
    }

    /// Returns the currently active tool registry snapshot.
    #[must_use]
    pub fn tools(&self) -> Arc<ToolRegistry> {
        match self.tools.read() {
            Ok(guard) => Arc::clone(&guard),
            Err(poisoned) => Arc::clone(&poisoned.into_inner()),
        }
    }

    /// Synchronizes live per-conversation and active-session [`SessionExecutionMode`] overrides
    /// whenever the host persists [`SessionState`].
    pub fn sync_runtime_session_mode(&self, state: &SessionState) {
        {
            let mut session_guard = self
                .runtime_persistence
                .session_state
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *session_guard = state.clone();
        }
        if let Some(conv_id) = &state.active_conversation_id {
            let mut modes = self
                .runtime_persistence
                .execution_modes
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(mode) = state.session_mode_override {
                modes.insert(conv_id.clone(), mode);
            } else {
                modes.remove(conv_id);
            }
        }
    }

    /// Resolves any explicit per-conversation or active-session [`SessionExecutionMode`] override.
    #[must_use]
    pub fn effective_execution_mode_override(
        &self,
        conv_id: &ConversationId,
    ) -> Option<SessionExecutionMode> {
        let explicit_mode = self
            .runtime_persistence
            .execution_modes
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(conv_id)
            .copied();
        if let Some(explicit) = explicit_mode {
            return Some(explicit);
        }
        let session = self
            .runtime_persistence
            .session_state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if session
            .active_conversation_id
            .as_ref()
            .is_none_or(|active| active == conv_id)
        {
            session.session_mode_override
        } else {
            None
        }
    }

    /// Returns a conversation-scoped tool registry snapshot without overwriting the shared
    /// `self.tools` scope across concurrent turns, applying any per-conversation
    /// [`SessionExecutionMode`] override (e.g. `Auto-Approve` / `PlanReadOnly` / `Anonymous`).
    #[must_use]
    pub fn tools_for_conversation(&self, conv_id: &ConversationId) -> Arc<ToolRegistry> {
        let live_policy = match self.policy.try_read() {
            Ok(guard) => Some(guard.clone()),
            Err(err) => {
                tracing::debug!(error = %err, "policy write lock contended during sync tools_for_conversation");
                None
            }
        };
        self.tools_for_conversation_with_broker(conv_id, live_policy, None)
    }

    /// Forks the active [`ToolRegistry`] for `conv_id`, syncing the live session [`Policy`] and
    /// optionally attaching a turn-scoped [`flm_agent::PermissionBroker`] so nested tool calls
    /// (such as embedded Python VFS writes) route through interactive user approval.
    #[must_use]
    pub fn tools_for_conversation_with_broker(
        &self,
        conv_id: &ConversationId,
        live_policy: Option<Policy>,
        broker: Option<Arc<dyn flm_agent::PermissionBroker>>,
    ) -> Arc<ToolRegistry> {
        let base = self.tools();
        let mut forked =
            base.fork_for_conversation(conv_id.clone(), base.execution_control().clone());
        if let Some(policy_snap) = live_policy {
            forked.set_policy(policy_snap);
        }
        if let Some(override_mode) = self.effective_execution_mode_override(conv_id)
            && override_mode != forked.policy().execution_mode
        {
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
            for (denied_tool, decision) in &base.policy().overrides {
                if *decision == flm_agent::Decision::Deny {
                    mode_policy.set_override(denied_tool.clone(), flm_agent::Decision::Deny);
                }
            }
            forked.set_policy(mode_policy);
        }
        if let Some(permission_broker) = broker {
            forked.set_permission_broker(permission_broker);
        }
        if self.is_conversation_ephemeral(conv_id) {
            forked.register_memory_tools(flm_agent::MemoryStore::new());
        }
        Arc::new(forked)
    }

    /// Returns the active store directory path.
    #[must_use]
    pub fn store_dir(&self) -> &std::path::Path {
        self.config.store_dir.as_path()
    }

    /// Returns the active default model identifier.
    #[must_use]
    pub fn active_model_id(&self) -> String {
        match &self.config.agent_config.backends.local.default_model {
            Some(m) => m.clone(),
            None => String::new(),
        }
    }

    /// Synchronizes a [`ConversationTree`]'s active trajectory, model lineage, and parent/fork
    /// provenance into [`flm_agent::mailbox::AgentMailboxHub`] so `list_trajectories`,
    /// `grep_trajectories`, `read_trajectory_slice`, and `send_message(to="parent")` can
    /// introspect top-level, branched, and forked conversations.
    pub fn sync_tree_to_mailbox_hub(&self, tree: &ConversationTree) {
        let default_model = {
            let m = self.active_model_id();
            if m.is_empty() {
                crate::catalogue::DEFAULT_MODEL_NAME.to_owned()
            } else {
                m
            }
        };
        let active_msgs = tree.active_messages();
        let mut models_used = Vec::new();
        let mut active_model_id = default_model.clone();
        let mut turns = Vec::with_capacity(active_msgs.len());
        for (idx, msg) in active_msgs.into_iter().enumerate() {
            let model_id = msg
                .meta
                .model
                .clone()
                .filter(|m| !m.trim().is_empty())
                .unwrap_or_else(|| default_model.clone());
            active_model_id.clone_from(&model_id);
            if !models_used.contains(&model_id) {
                models_used.push(model_id.clone());
            }
            let content = msg
                .content
                .iter()
                .filter_map(|p| match p {
                    flm_agent::ContentPart::Text(t) => Some(t.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n");
            let role = flm_agent::tools::TurnSpeakerRole::from(msg.role).as_str();
            turns.push(flm_agent::mailbox::IntrospectedTurnSlice {
                turn_index: idx,
                role: role.to_owned(),
                model_id,
                content,
                timestamp_ms: match msg.meta.created_at {
                    Some(ts) => ts,
                    None => tree.updated_at,
                }
                .saturating_mul(1000),
            });
        }
        if models_used.is_empty() {
            models_used.push(active_model_id.clone());
        }
        let parent_trajectory_id = tree
            .parent_conversation_id
            .as_ref()
            .or(tree.forked_from_conversation_id.as_ref())
            .map(ToString::to_string);
        self.execution_context
            .history_index
            .replace_trajectory_turns(
                tree.conversation_id.to_string(),
                turns
                    .iter()
                    .map(|t| (t.role.as_str().into(), t.content.clone(), t.timestamp_ms)),
            );
        self.execution_context.mailbox_hub.register_trajectory(
            flm_agent::mailbox::IntrospectedTrajectoryRecord {
                trajectory_id: tree.conversation_id.to_string(),
                parent_trajectory_id,
                title: tree.title.clone(),
                active_model_id,
                models_used,
                turns,
            },
        );
        self.sync_tree_sibling_branches_to_inspection_tool(tree);
    }

    fn sync_tree_sibling_branches_to_inspection_tool(&self, tree: &ConversationTree) {
        let mut branch_leaves: std::collections::BTreeMap<String, &crate::tree::MessageNode> =
            std::collections::BTreeMap::new();
        for node in tree.nodes.values() {
            if node.message.role == flm_agent::Role::Assistant {
                let bid = node.branch_id.as_str().to_owned();
                let replace = branch_leaves
                    .get(&bid)
                    .is_none_or(|prev| node.created_at >= prev.created_at);
                if replace {
                    branch_leaves.insert(bid, node);
                }
            }
        }
        let parent_id = tree
            .parent_conversation_id
            .as_ref()
            .or(tree.forked_from_conversation_id.as_ref())
            .map(ToString::to_string);
        let related_trajectories: Vec<(String, String, String)> = self
            .execution_context
            .mailbox_hub
            .list_trajectory_records()
            .into_iter()
            .filter(|rec| {
                rec.trajectory_id != tree.conversation_id.as_str()
                    && (rec.parent_trajectory_id.as_deref() == Some(tree.conversation_id.as_str())
                        || parent_id.as_deref() == Some(rec.trajectory_id.as_str())
                        || (parent_id.is_some() && rec.parent_trajectory_id == parent_id))
            })
            .map(|rec| {
                let last_summary = rec
                    .turns
                    .iter()
                    .rev()
                    .find(|t| t.role == "assistant")
                    .or_else(|| rec.turns.last())
                    .map_or_else(String::new, |t| t.content.clone());
                (rec.trajectory_id, rec.title, last_summary)
            })
            .collect();
        if branch_leaves.len() <= 1
            && related_trajectories.is_empty()
            && tree.ensemble_turns.is_empty()
        {
            return;
        }
        let mut inspect_ctx = flm_agent::tools::EnsembleInspectionContext::new(
            tree.conversation_id.to_string(),
            flm_vcs::CommitId(flm_vcs::ROOT_COMMIT_ID_HEX.to_owned()),
        );
        inspect_ctx.enforce_turn_group_membership = false;
        for (bid, leaf_node) in branch_leaves {
            inspect_ctx.register_branch(flm_agent::tools::SiblingBranchRecord {
                branch_id: bid.clone(),
                agent_role: format!("branch:{bid}"),
                final_summary: leaf_node.content_text(),
                raw_tool_transcripts: Vec::new(),
                commit_id: leaf_node
                    .jj_commit_id()
                    .map(|s| flm_vcs::CommitId(s.to_owned())),
                vcs_attribution: None,
                modified_files: Vec::new(),
            });
        }
        for (traj_id, title, last_summary) in related_trajectories {
            inspect_ctx.register_branch(flm_agent::tools::SiblingBranchRecord {
                branch_id: traj_id,
                agent_role: title,
                final_summary: last_summary,
                raw_tool_transcripts: Vec::new(),
                commit_id: None,
                vcs_attribution: None,
                modified_files: Vec::new(),
            });
        }
        let mut updated_tools = (*self.tools()).clone();
        updated_tools
            .register_ensemble_inspection_tool(Arc::new(std::sync::Mutex::new(inspect_ctx)));
        let updated_arc = Arc::new(updated_tools);
        match self.tools.write() {
            Ok(mut guard) => *guard = updated_arc,
            Err(poisoned) => *poisoned.into_inner() = updated_arc,
        }
    }
}

impl Drop for ChatAppInner {
    fn drop(&mut self) {
        app_queue::cancel_all_active_watchers_for_app(self.app_id);
        app_tail::purge_conversation_send_locks_for_app(self.app_id);
    }
}

impl fmt::Debug for ChatAppInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatAppInner")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

/// Primary façade for conversation management, attachments, model catalogues, and streaming inference.
#[derive(Clone)]
pub struct ChatApp {
    pub(crate) inner: Arc<ChatAppInner>,
}

impl fmt::Debug for ChatApp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatApp")
            .field("config", &self.inner.config)
            .finish()
    }
}

impl ChatApp {
    /// Returns the root storage directory for this chat application.
    #[must_use]
    pub fn store_dir(&self) -> &std::path::Path {
        &self.inner.config.store_dir
    }

    /// Returns a reference to the inner application state (`L80.E.3`).
    #[must_use]
    pub const fn inner(&self) -> &Arc<ChatAppInner> {
        &self.inner
    }

    /// Returns a snapshot of the active [`flm_config::FlmConfig`].
    #[must_use]
    pub fn config_snapshot(&self) -> flm_config::FlmConfig {
        self.inner
            .config_service
            .hot_reload()
            .current_snapshot()
            .config
    }

    /// Returns the shared [`flm_agent::inbox::AgentInbox`] wired to `SubagentSupervisor` (`L75.D.2`).
    #[must_use]
    pub fn inbox(&self) -> &flm_agent::inbox::AgentInbox {
        &self.inner.execution_context.inbox
    }

    /// Accesses the multi-session lifecycle, prefix cache, and tiering registry (`L83.B.5`).
    #[cfg(feature = "local-inference")]
    #[must_use]
    pub fn session_registry(&self) -> &Arc<std::sync::Mutex<flm_runtime::SessionRegistry>> {
        &self.inner.session_registry
    }

    /// Accesses the shared session registry yield handler (`L83.B.5`).
    #[cfg(feature = "local-inference")]
    #[must_use]
    pub fn yield_handler(&self) -> &Arc<flm_runtime::SessionRegistryYieldHandler> {
        &self.inner.yield_handler
    }

    /// Attaches an explicit yield handler to this chat application's supervisor (`L83.B.5`).
    #[cfg(feature = "local-inference")]
    #[must_use]
    pub fn with_yield_handler(
        self,
        handler: Arc<flm_runtime::SessionRegistryYieldHandler>,
    ) -> Self {
        self.inner
            .execution_context
            .subagent_supervisor
            .set_yield_handler(handler);
        self
    }

    /// Switches the active inference backend target.
    ///
    /// # Errors
    /// Returns [`ChatError`] if switching fails.
    pub fn switch_backend(&self, target: crate::backend::BackendTarget) -> Result<(), ChatError> {
        self.inner.backend_router.switch_backend(target)?;
        self.inner
            .sync_model_tier_and_subagent_backends(&self.config_snapshot());
        Ok(())
    }

    /// Registers a named local backend for `model_id` without immediately switching the active backend.
    pub fn register_local_model_backend(&self, model_id: &str, local: Arc<dyn InferenceBackend>) {
        self.inner
            .backend_router
            .register_local_model_backend(model_id, local);
        self.inner
            .sync_model_tier_and_subagent_backends(&self.config_snapshot());
    }

    /// Configures a host callback for mounting installed local weight models on demand.
    pub fn set_local_model_mounter(&self, mounter: Option<Arc<dyn LocalModelMounter>>) {
        let mut guard = self
            .inner
            .local_model_mounter
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        *guard = mounter;
    }

    /// Returns the configured [`LocalModelMounter`], if any.
    #[must_use]
    pub fn local_model_mounter(&self) -> Option<Arc<dyn LocalModelMounter>> {
        self.inner
            .local_model_mounter
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone()
    }

    /// Resolves a turn-isolated [`InferenceBackend`] for `model_id` so concurrent turns on
    /// different models never clobber each other's active backend across multi-step loops.
    #[must_use]
    pub fn backend_for_model(&self, model_id: &str) -> Arc<dyn InferenceBackend> {
        self.inner.backend_for_model(model_id)
    }

    /// Clears all retained local backend references on the internal [`crate::backend::BackendRouter`]
    /// and installs `replacement` so previous on-device `Engine` and `SlotPool` buffers are dropped
    /// before mounting a new model.
    ///
    /// # Errors
    /// Returns [`ChatError`] if an internal lock is poisoned.
    pub fn clear_local_backends(
        &self,
        replacement: Arc<dyn InferenceBackend>,
    ) -> Result<(), ChatError> {
        self.inner
            .backend_router
            .clear_local_backends(replacement)?;
        self.inner
            .sync_model_tier_and_subagent_backends(&self.config_snapshot());
        Ok(())
    }

    /// Registers all tools from `manager` into this `ChatApp`'s live [`ToolRegistry`].
    ///
    /// # Errors
    /// Returns [`flm_agent::RegistryError`] if tool registration fails.
    pub fn register_mcp_manager(
        &self,
        manager: &flm_agent::mcp::McpClientManager,
    ) -> Result<Vec<String>, flm_agent::RegistryError> {
        let mut current = (*self.inner.tools()).clone();
        let registered = manager.register_into_tool_registry(&mut current)?;
        self.inner
            .execution_context
            .subagent_supervisor
            .set_parent_registry(current.clone());
        let updated_arc = Arc::new(current);
        match self.inner.tools.write() {
            Ok(mut guard) => *guard = updated_arc,
            Err(poisoned) => *poisoned.into_inner() = updated_arc,
        }
        Ok(registered)
    }

    /// Returns the active [`flm_config::MemoryConfig`] from the live hot-reload configuration snapshot (`L115.E.2`).
    #[must_use]
    pub fn active_memory_config(&self) -> flm_config::MemoryConfig {
        self.config_snapshot().memory
    }

    /// Accesses the active [`crate::config_service::ConfigService`].
    #[must_use]
    pub fn config_service(&self) -> &Arc<crate::config_service::ConfigService> {
        &self.inner.config_service
    }

    /// Accesses the shared bookmark store for this chat app session.
    #[must_use]
    pub fn bookmarks(&self) -> &flm_agent::BookmarkStore {
        &self.inner.bookmarks
    }

    /// Accesses the draft-preserving prompt history navigator.
    #[must_use]
    pub fn prompt_history(&self) -> &Arc<RwLock<crate::prompt_history::PromptHistoryState>> {
        &self.inner.prompt_history
    }

    /// Subscribes to application-level [`ChatEvent`] broadcasts (including [`ChatEvent::ContextCompacted`]
    /// and durable restored [`ChatEvent::ApprovalRequest`] events).
    #[must_use]
    pub fn subscribe_events(&self) -> broadcast::Receiver<ChatEvent> {
        let rx = self.inner.event_tx.subscribe();
        app_mount::reemit_pending_approvals_background(&self.inner);
        rx
    }

    /// Returns the most recent [`ChatEvent::ContextCompacted`] emitted for a conversation, if any.
    #[must_use]
    pub fn last_compaction_event(&self, conv_id: &ConversationId) -> Option<ChatEvent> {
        let guard = match self.inner.last_compaction_events.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.get(conv_id).cloned()
    }

    /// Accesses backend capabilities.
    #[must_use]
    pub fn capabilities(&self) -> &BackendCaps {
        self.inner.backend.caps()
    }

    /// Accesses the underlying inference backend.
    #[must_use]
    pub fn backend(&self) -> &Arc<dyn InferenceBackend> {
        &self.inner.backend
    }

    /// Accesses a thread-safe snapshot of the tool registry.
    #[must_use]
    pub fn tools(&self) -> Arc<ToolRegistry> {
        self.inner.tools()
    }

    /// Returns a conversation-scoped clone of the tool registry (`L80.H.2`).
    #[must_use]
    pub fn tools_for_conversation(&self, conv_id: &ConversationId) -> Arc<ToolRegistry> {
        self.inner.tools_for_conversation(conv_id)
    }

    /// Accesses the security policy.
    #[must_use]
    pub fn policy(&self) -> &Arc<RwLock<Policy>> {
        &self.inner.policy
    }

    /// Accesses the preset registry.
    #[must_use]
    pub fn presets(&self) -> &RwLock<PresetRegistry> {
        &self.inner.presets
    }

    /// Accesses the model catalogue coordinator.
    #[must_use]
    pub fn catalogue(&self) -> &Arc<RwLock<ModelCatalogue>> {
        &self.inner.catalogue
    }

    /// Accesses the attachment storage coordinator.
    #[must_use]
    pub fn attachments(&self) -> &Arc<AttachmentStore> {
        &self.inner.attachments
    }

    /// Accesses the thread-safe in-memory conversation search index.
    #[must_use]
    pub fn search_index(&self) -> &Arc<RwLock<ConversationSearchIndex>> {
        &self.inner.search_index
    }

    /// Accesses the multi-agent run registry.
    #[must_use]
    pub fn run_registry(&self) -> &Arc<RunRegistry> {
        &self.inner.run_registry
    }

    /// Performs full-text search across all conversations and message trees.
    ///
    /// Returns ranked [`ConversationSearchResult`] entries with context snippets and highlight offsets.
    ///
    /// # Errors
    /// Returns [`ChatError`] if query execution encounters an internal failure.
    pub async fn search(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<ConversationSearchResult>, ChatError> {
        let guard = self.inner.search_index.read().await;
        Ok(guard.search(query, limit))
    }

    /// Stores a new attachment blob content-addressed by its SHA-256 digest.
    ///
    /// # Errors
    /// Returns [`ChatError`] if size exceeds limit or storage fails.
    pub async fn save_attachment(
        &self,
        name: String,
        data: Vec<u8>,
        mime_type: Option<String>,
    ) -> Result<AttachmentRef, ChatError> {
        self.inner
            .attachments
            .store(&name, &data, mime_type.as_deref())
            .await
    }

    /// Loads an attachment blob by its SHA-256 hex digest.
    ///
    /// # Errors
    /// Returns [`ChatError::AttachmentNotFound`] if the blob is missing, or [`ChatError::Io`] on read failure.
    pub async fn load_attachment(&self, hash: &str) -> Result<Vec<u8>, ChatError> {
        self.inner.attachments.read(hash).await
    }

    /// Executes garbage collection to delete unreferenced attachment blobs.
    ///
    /// # Errors
    /// Returns [`ChatError`] if scanning or deletion fails.
    pub async fn gc_attachments(&self) -> Result<GcReport, ChatError> {
        let (reply, rx) = oneshot::channel();
        self.inner
            .actor_tx
            .send(ActorCommand::GcAttachments { reply })
            .await
            .map_err(|e| ChatError::Store {
                details: format!("store actor channel closed: {e}"),
            })?;
        rx.await.map_err(|e| ChatError::Internal {
            details: format!("oneshot response dropped: {e}"),
        })?
    }

    /// Queries the lifecycle status of a model.
    /// Retrieves cumulative lifetime performance counters.
    pub async fn lifetime_stats(&self) -> AggregateStats {
        self.inner.stats_tracker.lifetime_stats().await
    }

    /// Retrieves aggregate performance statistics for a single conversation.
    ///
    /// # Errors
    /// Returns [`ChatError`] if loading the conversation fails.
    pub async fn conversation_stats(
        &self,
        id: &ConversationId,
    ) -> Result<AggregateStats, ChatError> {
        let tree = self.get_conversation(id).await?;
        Ok(tree.stats)
    }

    /// Retrieves current live telemetry snapshot.
    pub async fn live_stats_frame(&self) -> StatsFrame {
        let active_turns = self.inner.active_turns.lock().await.len();
        let active_runs = self.inner.run_registry.active_count().await;
        let total_active = active_turns.max(active_runs);
        self.inner.stats_tracker.live_frame(total_active, 0).await
    }

    /// Lists conversation summaries with pagination, automatically synchronizing with
    /// `RedbTrajectoryStore::store_generation` (`L95.A.1`, `L95.F.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the store actor fails to read the index.
    pub async fn conversations(&self, page: Page) -> Result<Vec<ConversationSummary>, ChatError> {
        if let Err(err) = self.sync_if_store_generation_changed().await {
            tracing::debug!(
                error = %err,
                "sync_if_store_generation_changed failed during conversations list"
            );
        }
        let (reply, rx) = oneshot::channel();
        self.inner
            .actor_tx
            .send(ActorCommand::ListConversations {
                page: Page {
                    offset: 0,
                    limit: usize::MAX,
                },
                reply,
            })
            .await
            .map_err(|e| ChatError::Store {
                details: format!("store actor channel closed: {e}"),
            })?;
        let actor_list = rx.await.map_err(|e| ChatError::Internal {
            details: format!("oneshot response dropped: {e}"),
        })??;
        let valid_ids: std::collections::HashSet<_> =
            actor_list.iter().map(|item| item.id.clone()).collect();
        self.inner
            .overview_index
            .retain(|id| valid_ids.contains(id));
        for item in actor_list {
            let merged = self.inner.overview_index.upsert_from_store(item);
            tracing::trace!(id = %merged.id, "upserted conversation summary into overview index");
        }
        let sorted = self.inner.overview_index.list_sorted();
        let total = sorted.len();
        if page.offset >= total {
            Ok(Vec::new())
        } else {
            let end = (page.offset.saturating_add(page.limit)).min(total);
            match sorted.get(page.offset..end) {
                Some(slice) => Ok(slice.to_vec()),
                None => Err(ChatError::Internal {
                    details: format!(
                        "overview index pagination slice {}..{} out of bounds for len {}",
                        page.offset, end, total
                    ),
                }),
            }
        }
    }

    /// Creates a new conversation initialized with the specified preset.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the store actor fails to persist the new conversation.
    pub async fn create(&self, preset: PresetId) -> Result<ConversationId, ChatError> {
        let default_mode = self
            .inner
            .effective_session_mode(&ConversationId::new("new"));
        if self.is_session_ephemeral(&ConversationId::new("new"), default_mode) {
            let (conv, tree) = self.inner.create_ephemeral_tree(preset);
            let _scoped_loop = self.bind_conversation_observation_scope(&conv);
            self.inner.sync_tree_to_mailbox_hub(&tree);
            let _sum = self
                .inner
                .replace_and_broadcast_ephemeral_summary(tree.summary());
            app_queue::spawn_reactive_inbox_wakeup_watcher(Arc::clone(&self.inner), conv.clone());
            return Ok(conv);
        }
        let (reply, rx) = oneshot::channel();
        self.inner
            .actor_tx
            .send(ActorCommand::CreateConversation { preset, reply })
            .await
            .map_err(|e| ChatError::Store {
                details: format!("store actor channel closed: {e}"),
            })?;
        let conv = rx.await.map_err(|e| ChatError::Internal {
            details: format!("oneshot response dropped: {e}"),
        })??;
        let scoped_loop = self.bind_conversation_observation_scope(&conv);
        tracing::trace!(
            id = %conv,
            ?scoped_loop,
            "bound conversation observation scope"
        );
        match self.get_conversation(&conv).await {
            Ok(tree) => {
                self.inner.sync_tree_to_mailbox_hub(&tree);
                if let Err(save_err) = self.persist_and_broadcast_summary(tree.summary()).await {
                    tracing::debug!(error = %save_err, "persist_and_broadcast_summary skipped");
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "load_conversation skipped during summary refresh");
            }
        }
        app_queue::spawn_reactive_inbox_wakeup_watcher(Arc::clone(&self.inner), conv.clone());
        Ok(conv)
    }

    /// Retrieves the full conversation tree for an ID, automatically refreshing from
    /// `RedbTrajectoryStore` when `store_generation` has advanced across processes (`L95.F.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the conversation is not found or fails to load.
    pub async fn get_conversation(
        &self,
        id: &ConversationId,
    ) -> Result<ConversationTree, ChatError> {
        if let Some(mut tree) = self.inner.load_ephemeral_tree(id) {
            tree.set_attachment_store(Arc::clone(&self.inner.attachments));
            self.inner
                .runtime_persistence
                .sync_tree_metadata_on_load(&mut tree);
            return Ok(tree);
        }
        let generation_changed = match self.sync_if_store_generation_changed().await {
            Ok(changed) => changed,
            Err(err) => {
                tracing::debug!(error = %err, "sync_if_store_generation_changed failed; assuming unchanged");
                false
            }
        };
        if generation_changed {
            match self
                .inner
                .runtime_persistence
                .redb_store
                .load_conversation(id)
                .await
            {
                Ok(mut fresh_tree) => {
                    fresh_tree.set_attachment_store(Arc::clone(&self.inner.attachments));
                    self.inner
                        .runtime_persistence
                        .sync_tree_metadata_on_load(&mut fresh_tree);
                    return Ok(fresh_tree);
                }
                Err(err) => tracing::debug!(?err, "redb load_conversation fallback to actor"),
            }
        }
        let (reply, rx) = oneshot::channel();
        self.inner
            .actor_tx
            .send(ActorCommand::GetConversation {
                id: id.clone(),
                reply,
            })
            .await
            .map_err(|e| ChatError::Store {
                details: format!("store actor channel closed: {e}"),
            })?;
        let mut tree = match rx.await.map_err(|e| ChatError::Internal {
            details: format!("oneshot response dropped: {e}"),
        })? {
            Ok(t) => t,
            Err(err) => self
                .inner
                .runtime_persistence
                .redb_store
                .load_conversation(id)
                .await
                .or(Err(err))?,
        };
        tree.set_attachment_store(Arc::clone(&self.inner.attachments));
        self.inner
            .runtime_persistence
            .sync_tree_metadata_on_load(&mut tree);
        Ok(tree)
    }

    /// Persists an updated conversation tree snapshot directly.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the store actor fails to save the conversation.
    pub async fn save_conversation(
        &self,
        id: &ConversationId,
        tree: ConversationTree,
    ) -> Result<(), ChatError> {
        self.save_conversation_impl(id, tree).await
    }

    /// Deletes a conversation by ID, triggering garbage collection of orphaned attachments.
    ///
    /// # Errors
    /// Returns [`ChatError`] if deletion fails.
    pub async fn delete_conversation(&self, id: &ConversationId) -> Result<(), ChatError> {
        self.delete_conversation_impl(id).await
    }

    /// Loads a paginated slice of the active branch trajectory for `id` (`[start_index..end_index)`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the conversation cannot be loaded.
    pub async fn load_messages_page(
        &self,
        id: &ConversationId,
        before_index: Option<usize>,
        limit: usize,
    ) -> Result<crate::store::MessagePage, ChatError> {
        let tree = self.get_conversation(id).await?;
        Ok(crate::store::build_message_page(
            &tree.active_messages(),
            before_index,
            limit,
        ))
    }

    /// Loads the full un-truncated [`flm_agent::Message`] payload for `message_id` on demand.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the conversation cannot be loaded.
    pub async fn load_message_full_payload(
        &self,
        id: &ConversationId,
        message_id: &str,
    ) -> Result<Option<flm_agent::Message>, ChatError> {
        let tree = self.get_conversation(id).await?;
        Ok(tree
            .active_messages()
            .into_iter()
            .find(|m| m.id.as_str() == message_id))
    }

    /// Starts background speculative prefill for `id` (`L153.H.4`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if conversation retrieval or prefill initiation fails.
    pub async fn start_speculative_prefill(&self, id: &ConversationId) -> Result<bool, ChatError> {
        let tree = self.get_conversation(id).await?;
        self.inner
            .speculative_prefill
            .start_speculative_prefill(&self.inner, id, &tree)
            .await
    }

    /// Cancels background speculative prefill for `id` (`L153.H.4`).
    #[must_use]
    pub fn cancel_speculative_prefill(&self, id: &ConversationId) -> bool {
        self.inner
            .speculative_prefill
            .cancel_speculative_prefill(id)
    }

    /// Focuses the composer on `id`, cancelling any previous speculative prefill and warming `id` (`L153.H.4`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if conversation retrieval or speculative prefill fails.
    pub async fn on_composer_focused(&self, id: &ConversationId) -> Result<bool, ChatError> {
        let prev = self
            .inner
            .foreground_conversation
            .write()
            .await
            .replace(id.clone());
        if let Some(prev_id) = prev
            && &prev_id != id
            && self.cancel_speculative_prefill(&prev_id)
        {
            tracing::trace!(%prev_id, "cancelled speculative prefill on previous conversation");
        }
        self.start_speculative_prefill(id).await
    }

    /// Updates the composer draft for `id` and triggers background speculative prefill while typing (`L153.H.4`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if updating the composer draft or speculative prefill fails.
    pub async fn update_composer_draft_with_prefill(
        &self,
        id: &ConversationId,
        draft: impl Into<String>,
    ) -> Result<bool, ChatError> {
        let draft_str = draft.into();
        let is_empty = draft_str.trim().is_empty();
        self.set_conversation_composer_draft(id, draft_str).await?;
        if is_empty {
            if self.cancel_speculative_prefill(id) {
                tracing::trace!(%id, "cancelled speculative prefill on empty composer draft");
            }
            Ok(false)
        } else if self.inner.speculative_prefill.is_active(id) {
            Ok(true)
        } else {
            self.start_speculative_prefill(id).await
        }
    }
}

mod app_open;

mod app_tail;
pub mod secret_vault;
mod send_routing;
pub mod tier_sync;

pub use app_tail::SessionInteractionMode;
pub use secret_vault::SecretResolver;

use crate::{app_mount, app_queue};
