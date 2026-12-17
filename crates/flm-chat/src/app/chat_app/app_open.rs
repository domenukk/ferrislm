//! Initialization, configuration preparation, and application opening logic (`ChatApp::open`).

use std::{future::Future, pin::Pin, sync::Arc};

use flm_agent::{InferenceBackend, Policy, ToolRegistry};
use tokio::sync::{Mutex, RwLock, broadcast, mpsc};

use super::{ChatApp, ChatAppInner, app_mount, app_mount::resolve_store_cipher};
use crate::{
    attachments::AttachmentStore, catalogue::ModelCatalogue, error::ChatError,
    presets::PresetRegistry, run::RunRegistry, stats::StatsTracker, store::ConversationStore,
    store_actor::run_store_actor, types::DEFAULT_CHANNEL_CAPACITY,
};

struct BuiltExecutionAndRouter {
    execution_context: Arc<flm_agent::delivery_guard::AsyncExecutionContext>,
    router: Arc<crate::backend::BackendRouter>,
    #[cfg(feature = "local-inference")]
    session_registry: Arc<std::sync::Mutex<flm_runtime::SessionRegistry>>,
    #[cfg(feature = "local-inference")]
    yield_handler: Arc<flm_runtime::SessionRegistryYieldHandler>,
}

struct OpenAppComponents {
    cfg: app_mount::ChatConfig,
    caller_model_tiers: flm_config::ModelTiersConfig,
    caller_orchestrator_mode_override: Option<flm_config::OrchestratorSubagentMode>,
    caller_remote_backends: Vec<flm_config::RemoteBackendConfig>,
    backend: Arc<dyn InferenceBackend>,
    config_service: Arc<crate::config_service::ConfigService>,
    runtime_persistence: Arc<crate::cold_start::RuntimePersistenceState>,
    search_index: Arc<RwLock<crate::search::ConversationSearchIndex>>,
    actor_tx: mpsc::Sender<crate::store_actor::ActorCommand>,
    catalogue: Arc<RwLock<ModelCatalogue>>,
    initial_policy: Policy,
    policy: Arc<RwLock<Policy>>,
}

impl ChatApp {
    pub(super) fn prepare_open_config(
        mut cfg: app_mount::ChatConfig,
    ) -> Result<
        (
            app_mount::ChatConfig,
            Arc<crate::config_service::ConfigService>,
        ),
        ChatError,
    > {
        let def_app_local_root = flm_config::FlmConfig::default().sandbox.app_local_root;
        let caller_app_local_root = cfg.agent_config.sandbox.app_local_root.clone();
        let fallback_wd = cfg.store_dir.join(flm_agent::FALLBACK_WORKSPACE_DIR_NAME);
        if (cfg.workdir.as_os_str().is_empty() || cfg.workdir == fallback_wd)
            && !cfg.agent_config.sandbox.app_local_root.is_empty()
            && cfg.agent_config.sandbox.app_local_root != def_app_local_root
        {
            cfg.workdir = flm_agent::config::expand_tilde(std::path::Path::new(
                &cfg.agent_config.sandbox.app_local_root,
            ));
        } else if cfg.workdir.as_os_str().is_empty() {
            cfg.workdir = fallback_wd;
            cfg.agent_config.sandbox.app_local_root = cfg.workdir.to_string_lossy().into_owned();
        } else {
            cfg.agent_config.sandbox.app_local_root = cfg.workdir.to_string_lossy().into_owned();
        }
        let config_service = if let Some(svc) = cfg.config_service.clone() {
            svc
        } else {
            let user_cfg_path = cfg.store_dir.join(flm_config::CONFIG_FILE_NAME);
            let config_store = Arc::new(flm_config::FsConfigStore::new(
                flm_config::LayerPaths::user_only(user_cfg_path),
            ));
            let loader = flm_config::ConfigLoader::with_store(config_store)
                .with_workdir(cfg.workdir.clone());
            Arc::new(crate::config_service::ConfigService::new(loader)?)
        };
        if cfg.config_service.is_none() {
            cfg.config_service = Some(Arc::clone(&config_service));
        }
        match config_service.snapshot() {
            Ok(snap) => {
                cfg.hydrate_from_snapshot(&snap, &caller_app_local_root);
            }
            Err(err) => {
                tracing::warn!(error = %err, "failed to snapshot config service during ChatApp init");
            }
        }
        // SECURITY (SEC-06): Workspace `mcp.json` files must ONLY flow through the trust-enforced
        // `ConfigLoader` + `WorkspaceSecurityBaseline` pipeline. Here we import only user-store
        // `mcp.json` (and skip completely when `bare_mode` is active).
        if !cfg.bare_mode {
            for candidate in [
                cfg.store_dir.join(".ferrislm").join("mcp.json"),
                cfg.store_dir.join("mcp.json"),
            ] {
                if candidate.is_file() {
                    match std::fs::read_to_string(&candidate) {
                        Ok(raw_json) => {
                            let mut file_mcp = flm_config::mcp::McpConfig::default();
                            match file_mcp.import_mcp_json(&raw_json) {
                                Ok(imported_count) => {
                                    tracing::trace!(
                                        imported_count,
                                        "imported user-store mcp.json servers"
                                    );
                                    for (srv_id, srv_cfg) in file_mcp.servers {
                                        cfg.agent_config
                                            .mcp
                                            .servers
                                            .entry(srv_id)
                                            .or_insert(srv_cfg);
                                    }
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        path = %candidate.display(),
                                        error = %err,
                                        "failed to parse mcp.json during ChatApp init"
                                    );
                                }
                            }
                        }
                        Err(err) => {
                            tracing::warn!(
                                path = %candidate.display(),
                                error = %err,
                                "failed reading mcp.json during ChatApp init"
                            );
                        }
                    }
                }
            }
        }
        Ok((cfg, config_service))
    }

    /// Initializes and opens the chat runtime against the given inference backend.
    ///
    /// # Errors
    /// Returns [`ChatError`] if storage initialization fails.
    pub fn open(
        cfg: app_mount::ChatConfig,
        backend: Arc<dyn InferenceBackend>,
    ) -> Pin<Box<dyn Future<Output = Result<Self, ChatError>> + Send>> {
        Box::pin(Self::open_inner(cfg, backend))
    }

    async fn open_inner(
        cfg: app_mount::ChatConfig,
        backend: Arc<dyn InferenceBackend>,
    ) -> Result<Self, ChatError> {
        if ::rustls::crypto::CryptoProvider::get_default().is_none()
            && let Err(err) = ::rustls::crypto::aws_lc_rs::default_provider().install_default()
        {
            tracing::debug!(error = ?err, "Rustls ring CryptoProvider was already installed");
        }
        tokio::fs::create_dir_all(&cfg.store_dir).await?;
        let caller_model_tiers = cfg.agent_config.model_tiers.clone();
        let caller_orchestrator_mode_override = cfg.orchestrator_mode_override;
        let caller_remote_backends = cfg.agent_config.backends.remote.clone();
        let (cfg, config_service) = Self::prepare_open_config(cfg)?;

        let cipher = resolve_store_cipher(&cfg)?;
        let (store, redb_store) = app_mount::open_native_redb_store(&cfg, cipher).await?;
        let runtime_persistence = crate::cold_start::RuntimePersistenceState::initialize(
            Arc::clone(&store),
            redb_store.clone(),
            &cfg.store_dir,
            crate::scripts::now_unix_ms(),
        )?;

        crate::maintenance::run_startup_maintenance(&*store, &cfg, &config_service).await;

        let search_index = Arc::new(RwLock::new(crate::search::ConversationSearchIndex::new()));

        let (actor_tx, actor_rx) = mpsc::channel(DEFAULT_CHANNEL_CAPACITY);
        drop(tokio::spawn(run_store_actor(
            actor_rx,
            Arc::clone(&store),
            Some(Arc::clone(&search_index)),
            cfg.store_dir.clone(),
            cfg.snapshot_interval_turns,
        )));

        let catalogue = Self::init_open_catalogue(&cfg).await?;
        let mut initial_policy = Policy::from_flm_config(&cfg.agent_config);
        initial_policy.set_active_workspace(Some(cfg.workdir.clone()));
        initial_policy.load_permission_grants(redb_store.list_permission_grants()?);
        initial_policy.apply_live_flm_config(&cfg.agent_config);
        let policy = Arc::new(RwLock::new(initial_policy.clone()));

        let app = Self::assemble_chat_app(OpenAppComponents {
            cfg,
            caller_model_tiers,
            caller_orchestrator_mode_override,
            caller_remote_backends,
            backend,
            config_service,
            runtime_persistence,
            search_index,
            actor_tx,
            catalogue,
            initial_policy,
            policy,
        })?;
        app.finish_open(&redb_store).await?;
        Ok(app)
    }

    async fn init_open_catalogue(
        cfg: &app_mount::ChatConfig,
    ) -> Result<Arc<RwLock<ModelCatalogue>>, ChatError> {
        let models_dir = cfg
            .models_dir
            .clone()
            .unwrap_or_else(|| cfg.store_dir.join(crate::catalogue::DIR_MODELS));
        tokio::fs::create_dir_all(&models_dir).await?;
        let is_default_shared_store = cfg.store_dir == flm_config::resolve_shared_store_dir(None);
        let mut initial_catalogue = if is_default_shared_store {
            ModelCatalogue::with_shared_host_roots(models_dir)
        } else {
            ModelCatalogue::new(models_dir)
        };
        if let Err(err) = initial_catalogue.scan().await {
            tracing::warn!(error = %err, "Failed initial catalogue scan");
        }
        Ok(Arc::new(RwLock::new(initial_catalogue)))
    }

    fn build_presets_for_open(
        router: &crate::backend::BackendRouter,
        subsystems: &crate::agent_subsystems::AgentSubsystemState,
    ) -> RwLock<PresetRegistry> {
        let mut preset_reg = PresetRegistry::with_defaults();
        let is_local_backend = matches!(
            router.caps().execution_path,
            flm_agent::ExecutionPath::GpuVulkan
                | flm_agent::ExecutionPath::WebGpu
                | flm_agent::ExecutionPath::CpuReference
        );
        if !is_local_backend && !subsystems.zone_0c_skills.injected_skills.is_empty() {
            let zone_0c = match subsystems.skill_loader.read() {
                Ok(loader) => {
                    loader.render_zone_0c_catalog(&subsystems.zone_0c_skills.injected_skills)
                }
                Err(poisoned) => poisoned
                    .into_inner()
                    .render_zone_0c_catalog(&subsystems.zone_0c_skills.injected_skills),
            };
            let mut default_preset = crate::presets::Preset::default_assistant();
            default_preset.system_prompt = format!("{}\n\n{zone_0c}", default_preset.system_prompt);
            preset_reg.register(default_preset);
        }
        RwLock::new(preset_reg)
    }

    fn build_execution_and_router(
        cfg: &app_mount::ChatConfig,
        backend: Arc<dyn InferenceBackend>,
        runtime_persistence: &Arc<crate::cold_start::RuntimePersistenceState>,
        terminal_hub: &Arc<crate::terminal::TerminalSessionHub>,
    ) -> BuiltExecutionAndRouter {
        let terminal_sink: Arc<dyn flm_agent::TerminalExecutionSink> = terminal_hub.clone();
        let mut exec_ctx = flm_agent::delivery_guard::AsyncExecutionContext::with_orchestrator(
            "app_root",
            Arc::clone(&runtime_persistence.durable_orchestrator),
        )
        .with_terminal_sink(terminal_sink);
        {
            let orch_for_hook = Arc::clone(&runtime_persistence.durable_orchestrator);
            let store_for_hook = runtime_persistence.redb_store.clone();
            exec_ctx
                .timer_wheel
                .set_durable_change_hook(Arc::new(move || {
                    let guard = match orch_for_hook.lock() {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    if let Err(err) = guard.commit_to_ledger_store(&store_for_hook) {
                        tracing::warn!(
                            error = %err,
                            "failed persisting TimerWheelService change to redb_store"
                        );
                    }
                }));
        }
        match flm_agent::DurableGoalLedger::open(cfg.store_dir.join("goal_ledger.json")) {
            Ok(goal_ledger) => {
                exec_ctx = exec_ctx.with_goal_ledger(goal_ledger, crate::scripts::now_unix_ms());
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "failed opening goal_ledger.json during ChatApp::open"
                );
            }
        }
        let execution_context = Arc::new(exec_ctx);
        #[cfg(feature = "local-inference")]
        let (router, session_registry, yield_handler) = {
            let tiering_cfg = flm_runtime::StateTieringConfig {
                spill_dir: Some(cfg.store_dir.join(flm_runtime::SESSION_SPILL_DIR_NAME)),
                ..flm_runtime::StateTieringConfig::default()
            };
            let session_registry = Arc::new(std::sync::Mutex::new(
                flm_runtime::SessionRegistry::default().with_tiering(tiering_cfg),
            ));
            let yield_handler = Arc::new(flm_runtime::SessionRegistryYieldHandler::new(
                session_registry.clone(),
            ));
            let router = Arc::new(
                crate::backend::BackendRouter::new(backend)
                    .with_session_registry(session_registry.clone()),
            );
            execution_context
                .subagent_supervisor
                .set_yield_handler(yield_handler.clone());
            (router, session_registry, yield_handler)
        };
        #[cfg(not(feature = "local-inference"))]
        let router = Arc::new(crate::backend::BackendRouter::new(backend));
        execution_context.set_backend(router.clone());
        BuiltExecutionAndRouter {
            execution_context,
            router,
            #[cfg(feature = "local-inference")]
            session_registry,
            #[cfg(feature = "local-inference")]
            yield_handler,
        }
    }

    fn assemble_chat_app(comp: OpenAppComponents) -> Result<Self, ChatError> {
        let OpenAppComponents {
            cfg,
            caller_model_tiers,
            caller_orchestrator_mode_override,
            caller_remote_backends,
            backend,
            config_service,
            runtime_persistence,
            search_index,
            actor_tx,
            catalogue,
            initial_policy,
            policy,
        } = comp;
        let stats = app_mount::StatsHandle {
            tx: broadcast::channel(DEFAULT_CHANNEL_CAPACITY).0,
        };
        let stats_tracker = Arc::new(StatsTracker::with_backend_caps(backend.caps()));
        let attachments = Arc::new(AttachmentStore::new(
            &cfg.store_dir,
            cfg.max_attachment_bytes,
        ));
        let bookmarks = flm_agent::BookmarkStore::new();
        let terminal_hub = Arc::new(crate::terminal::TerminalSessionHub::new(
            crate::terminal::SharedWorkspaceCwd::new(&cfg.workdir),
            Some(cfg.store_dir.clone()),
        ));
        let BuiltExecutionAndRouter {
            execution_context,
            router,
            #[cfg(feature = "local-inference")]
            session_registry,
            #[cfg(feature = "local-inference")]
            yield_handler,
        } = Self::build_execution_and_router(&cfg, backend, &runtime_persistence, &terminal_hub);
        let (tools, subsystems) = Self::build_tools_and_subsystems(
            &cfg,
            &initial_policy,
            &execution_context,
            &runtime_persistence,
            &bookmarks,
            &config_service,
            router.active_backend(),
        );
        let presets = Self::build_presets_for_open(&router, &subsystems);
        let timer_driver = flm_agent::tools::schedule::TimerWheelDriver::spawn(
            execution_context.timer_wheel.clone(),
        );
        let notification_cfg = cfg.agent_config.notifications.clone();
        let is_anonymous_mode = cfg.agent_config.execution.default_mode
            == flm_config::SessionExecutionMode::Anonymous
            || flm_config::ext_registry::is_session_ephemeral_enabled(&cfg.agent_config.ext);
        let initial_live_sampling = match config_service.snapshot() {
            Ok(ref snap) => crate::radix_cache::LiveSamplingOverrides::from_snapshot(
                snap,
                Some(&cfg.agent_config.sampling),
            ),
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "using cold-start sampling config for initial LiveSamplingOverrides"
                );
                crate::radix_cache::LiveSamplingOverrides::from_cold_start(
                    &cfg.agent_config.sampling,
                )
            }
        };
        let checkpoint_manager = Arc::new(
            crate::checkpoint::WorkspaceCheckpointManager::new(
                cfg.store_dir.join("checkpoints"),
                crate::checkpoint::RetentionPolicy::default(),
            )
            .map_err(|e| ChatError::Store {
                details: format!("workspace checkpoint manager init failed: {e}"),
            })?,
        );
        let host_bridge: Arc<dyn flm_agent::tools::device::HostDeviceBridge> =
            Arc::new(flm_agent::SystemHostDeviceBridge::shared());
        let default_secret_resolver =
            super::secret_vault::build_store_dir_secret_resolver(&cfg.store_dir);
        #[cfg(not(target_arch = "wasm32"))]
        let initial_workspace_vcs = {
            if !cfg.workdir.exists()
                && let Err(err) = std::fs::create_dir_all(&cfg.workdir)
            {
                tracing::warn!(
                    path = %cfg.workdir.display(),
                    error = %err,
                    "failed creating workspace directory prior to JjWorkspaceEngine init"
                );
            }
            let workdir_str = cfg.workdir.to_string_lossy().into_owned();
            match flm_vcs::JjWorkspaceEngine::new_native_colocated(
                &workdir_str,
                flm_agent::tools::python_stdlib::VIRTUAL_WORKSPACE_ROOT,
            ) {
                Ok(engine) => Some(engine),
                Err(err) => {
                    tracing::warn!(
                        path = %cfg.workdir.display(),
                        error = %err,
                        "failed initializing JjWorkspaceEngine during ChatApp::open; continuing without workspace VCS"
                    );
                    None
                }
            }
        };
        #[cfg(target_arch = "wasm32")]
        let initial_workspace_vcs: Option<flm_vcs::JjWorkspaceEngine> = None;
        Ok(Self {
            inner: Arc::new(ChatAppInner {
                app_id: super::allocate_next_chat_app_id(),
                config: cfg,
                backend: router.clone(),
                backend_router: router,
                presets,
                tools: std::sync::RwLock::new(tools),
                host_device_bridge: std::sync::RwLock::new(Some(host_bridge)),
                active_device_routing: std::sync::RwLock::new(None),
                active_auto_tts_enabled: std::sync::atomic::AtomicBool::new(false),
                policy,
                stats,
                stats_tracker,
                catalogue,
                attachments,
                search_index,
                actor_tx,
                active_turns: Arc::new(Mutex::new(std::collections::HashMap::new())),
                paused_turns: Arc::new(Mutex::new(std::collections::HashMap::new())),
                pre_paused_turns: Arc::new(Mutex::new(std::collections::HashSet::new())),
                pending_approvals: Arc::new(Mutex::new(std::collections::HashMap::new())),
                queues: Arc::new(Mutex::new(std::collections::HashMap::new())),
                active_runs: Arc::new(Mutex::new(std::collections::HashMap::new())),
                run_registry: Arc::new(RunRegistry::new()),
                foreground_conversation: Arc::new(RwLock::new(None)),
                bookmarks,
                prompt_history: Arc::new(RwLock::new(
                    crate::prompt_history::PromptHistoryState::new(),
                )),
                event_tx: broadcast::channel(DEFAULT_CHANNEL_CAPACITY).0,
                last_compaction_events: std::sync::RwLock::new(std::collections::HashMap::new()),
                config_service,
                workspace_vcs: Arc::new(RwLock::new(initial_workspace_vcs)),
                runtime_persistence,
                execution_context,
                timer_driver,
                subsystems,
                checkpoint_manager,
                terminal_hub,
                overview_index: Arc::new(crate::overview::ConversationOverviewIndex::new()),
                attention_hub: Arc::new(crate::attention::DecisionAndAttentionHub::new(
                    notification_cfg,
                    is_anonymous_mode,
                    Arc::new(crate::attention::InMemoryNotificationSink::new()),
                )),
                last_seen_store_generation: std::sync::atomic::AtomicU64::new(0),
                #[cfg(feature = "local-inference")]
                session_registry,
                #[cfg(feature = "local-inference")]
                yield_handler,
                speculative_prefill: Arc::new(
                    crate::speculative_prefill::SpeculativePrefillManager::new(),
                ),
                step_scheduler: Arc::new(crate::step_scheduler::LocalStepScheduler::new()),
                local_model_mounter: std::sync::RwLock::new(None),
                secret_resolver: std::sync::RwLock::new(Some(default_secret_resolver)),
                caller_model_tiers: std::sync::RwLock::new(caller_model_tiers),
                caller_orchestrator_mode_override: std::sync::RwLock::new(
                    caller_orchestrator_mode_override,
                ),
                caller_remote_backends: std::sync::RwLock::new(caller_remote_backends),
                live_sampling: std::sync::RwLock::new(initial_live_sampling),
                interaction_mode: std::sync::atomic::AtomicU8::new(
                    super::SessionInteractionMode::Headless.as_u8(),
                ),
            }),
        })
    }

    pub(super) async fn finish_open(
        &self,
        redb_store: &crate::RedbTrajectoryStore,
    ) -> Result<(), ChatError> {
        self.inner.install_advisor_backend_resolver();
        self.inner
            .sync_model_tier_and_subagent_backends(&self.config_snapshot());
        self.install_config_hot_reload_hook();
        if let Some(snap) = redb_store.load_app_state_snapshot()? {
            self.restore_app_state_snapshot(snap).await;
        }
        self.install_app_state_mutation_hooks();
        self.bind_storage_recovery_tool();
        app_mount::recover_durable_controls_on_mount(self).await?;
        self.reconcile_conversations_on_open(redb_store).await;
        self.spawn_store_generation_watcher();
        let mcp_statuses = self.connect_configured_mcp_servers().await;
        if !mcp_statuses.is_empty() {
            tracing::debug!(
                servers = mcp_statuses.len(),
                "MCP servers processed and registered into ToolRegistry at open"
            );
        }
        Ok(())
    }

    async fn reconcile_conversations_on_open(&self, redb_store: &crate::RedbTrajectoryStore) {
        let summaries = match self.sync_overview_from_store().await {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "Failed to sync conversation overview from store during app open"
                );
                return;
            }
        };
        let in_flight_convs: std::collections::HashSet<crate::types::ConversationId> =
            match self.get_session_state().await {
                Ok(Some(s)) => s
                    .all_in_flight_turns()
                    .into_iter()
                    .map(|r| r.conv_id)
                    .collect(),
                Ok(None) => std::collections::HashSet::new(),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "failed getting session state when checking in-flight conversations"
                    );
                    std::collections::HashSet::new()
                }
            };
        for summary in &summaries {
            match redb_store.load_conversation(&summary.id).await {
                Ok(mut tree) => {
                    self.inner
                        .runtime_persistence
                        .sync_tree_metadata_on_load(&mut tree);
                    self.inner.sync_tree_to_mailbox_hub(&tree);
                    let mut reconciled_streaming = false;
                    if !in_flight_convs.contains(&summary.id) {
                        super::app_queue::spawn_idle_inbox_wakeup_watcher(
                            Arc::clone(&self.inner),
                            summary.id.clone(),
                        );
                        for node in tree.nodes.values_mut() {
                            if node.execution_status
                                == Some(crate::types::TurnExecutionStatus::Streaming)
                            {
                                node.execution_status =
                                    Some(crate::types::TurnExecutionStatus::Interrupted);
                                reconciled_streaming = true;
                            }
                        }
                    }
                    if reconciled_streaming {
                        if let Err(err) = self
                            .inner
                            .runtime_persistence
                            .store
                            .save_snapshot(&summary.id, &tree)
                            .await
                        {
                            tracing::warn!(
                                conversation_id = %summary.id,
                                error = %err,
                                "Failed to persist reconciled Interrupted status during app open"
                            );
                        } else {
                            let merged =
                                self.inner.overview_index.upsert_from_store(tree.summary());
                            tracing::trace!(conv = %merged.id, "hydrated conversation summary into overview index");
                        }
                    }
                    self.inner.search_index.write().await.index_tree(&tree);
                }
                Err(err) => {
                    tracing::warn!(
                        conversation_id = %summary.id,
                        error = %err,
                        "Failed to load conversation for metadata sync during app open"
                    );
                }
            }
        }
    }

    pub(super) fn build_tools_and_subsystems(
        cfg: &app_mount::ChatConfig,
        initial_policy: &Policy,
        execution_context: &Arc<flm_agent::delivery_guard::AsyncExecutionContext>,
        runtime_persistence: &crate::cold_start::RuntimePersistenceState,
        bookmarks: &flm_agent::BookmarkStore,
        config_service: &Arc<crate::config_service::ConfigService>,
        backend: Arc<dyn InferenceBackend>,
    ) -> (
        Arc<ToolRegistry>,
        Arc<crate::agent_subsystems::AgentSubsystemState>,
    ) {
        let mut tools_reg =
            ToolRegistry::with_builtins_and_config(initial_policy.clone(), &cfg.agent_config)
                .with_execution_context((**execution_context).clone());
        let obs_store = flm_agent::ObservationStore::new(flm_agent::ObservationStoreConfig {
            mode: cfg.agent_config.execution.default_mode,
            spill_root: Some(cfg.store_dir.clone()),
            ..flm_agent::ObservationStoreConfig::default()
        });
        tools_reg.register_observation_tool(obs_store);
        tools_reg.register_bookmark_tools(bookmarks.clone());
        tools_reg.register_memory_tools(runtime_persistence.memory_store.clone());
        let cfg_h =
            flm_agent::ConfigHandle::from_engine(Arc::new(config_service.hot_reload().clone()));
        if let Err(err) =
            tools_reg.register_or_replace_llm_tool(flm_agent::ConfigGetTool::new(cfg_h.clone()))
        {
            tracing::warn!("failed registering config_get tool: {err}");
        }
        if let Err(err) =
            tools_reg.register_or_replace_llm_tool(flm_agent::ConfigSetTool::new(cfg_h))
        {
            tracing::warn!("failed registering config_set tool: {err}");
        }
        let subsystems = Arc::new(crate::agent_subsystems::AgentSubsystemState::initialize(
            &cfg.workdir,
            &cfg.agent_config.mcp,
            &mut tools_reg,
            cfg.bare_mode,
        ));
        let workspace_trusted = flm_config::WorkspaceTrustStore::load_default()
            .is_workdir_and_root_trusted(&cfg.workdir);
        subsystems.hydrate_hooks_and_plugins(
            &cfg.agent_config.hooks,
            &cfg.workdir,
            &cfg.store_dir,
            backend,
            cfg.bare_mode,
            workspace_trusted,
        );
        tools_reg.attach_hot_reload_engine(config_service.hot_reload());
        execution_context
            .subagent_supervisor
            .set_parent_registry(tools_reg.clone());
        (Arc::new(tools_reg), subsystems)
    }

    fn install_config_hot_reload_hook(&self) {
        let weak_inner = Arc::downgrade(&self.inner);
        self.inner
            .config_service
            .hot_reload()
            .on_update(move |snap: &flm_config::ConfigOverviewSnapshot| {
                let Some(inner) = weak_inner.upgrade() else {
                    return;
                };
                inner.update_live_sampling_from_snapshot(snap);
                inner
                    .attention_hub
                    .update_config(snap.config.notifications.clone());
                inner.attention_hub.set_anonymous_mode(
                    snap.config.execution.default_mode
                        == flm_config::SessionExecutionMode::Anonymous
                        || flm_config::ext_registry::is_session_ephemeral_enabled(&snap.config.ext),
                );
                inner
                    .execution_context
                    .timer_wheel
                    .set_background_python_heap_limit_mb(u64::from(
                        snap.config.execution.background_python_heap_limit_mb,
                    ));
                inner.sync_model_tier_and_subagent_backends(&snap.config);
                let current_tools = inner.tools();
                current_tools.apply_live_config(&snap.config);
                current_tools.apply_live_web_sandbox_config(&snap.config.web_sandbox);
                match inner.policy.try_write() {
                    Ok(mut guard) => {
                        guard.apply_live_flm_config(&snap.config);
                        current_tools.update_live_policy(guard.clone());
                    }
                    Err(err) => {
                        tracing::debug!(
                            target: "flm_chat",
                            error = %err,
                            "policy_sync write lock busy during synchronous hot-reload callback; updating live policy snapshot directly"
                        );
                        let mut updated = current_tools.effective_policy();
                        updated.apply_live_flm_config(&snap.config);
                        current_tools.update_live_policy(updated);
                    }
                }
                crate::turn_prompt::bump_runtime_prompt_epoch();
                if inner.subsystems.needs_mcp_config_sync(&snap.config.mcp) {
                    let mcp_cfg = snap.config.mcp.clone();
                    let app_for_mcp = Self {
                        inner: Arc::clone(&inner),
                    };
                    match tokio::runtime::Handle::try_current() {
                        Ok(handle) => {
                            drop(handle.spawn(async move {
                                let statuses =
                                    app_for_mcp.sync_mcp_servers_from_config(&mcp_cfg).await;
                                tracing::debug!(
                                    servers = statuses.len(),
                                    "synchronized MCP servers after config hot-reload"
                                );
                            }));
                        }
                        Err(err) => {
                            tracing::debug!(
                                error = %err,
                                "no active Tokio runtime during config hot-reload callback; MCP sync deferred to /mcp reload"
                            );
                        }
                    }
                }
            });
    }
}
