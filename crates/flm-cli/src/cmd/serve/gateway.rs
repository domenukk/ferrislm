//! Background channel gateway and scheduled-script ticker workers for `flm serve` (`L138.G.1`, `L174.D.1`).

#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_common::Result;
use flm_serve::InferenceBackend;

use super::run_daemon_scheduled_script_tick;

const CHANNEL_TURN_MAX_TOKENS: usize = 256;

pub(super) fn start_serve_channel_gateway_worker(
    flm_cfg: &flm_config::FlmConfig,
    serve_backend: &Arc<dyn InferenceBackend>,
    webhook_hub: Arc<flm_serve::api::webhooks::WebhookHub>,
    shutdown: Arc<std::sync::atomic::AtomicBool>,
) -> Result<std::thread::JoinHandle<()>> {
    let registered_webhooks = flm_serve::sync_webhooks_from_config(flm_cfg, &webhook_hub);
    let channel_gateway = Arc::new(
        flm_serve::ChannelGatewayRuntime::from_flm_config(flm_cfg, Arc::clone(serve_backend))
            .map_err(|e| flm_common::Error::Config(e.to_string()))?,
    );
    let enabled_channels = channel_gateway.enabled_channel_count();
    let gateway_inbox = flm_agent::AgentInbox::default();
    webhook_hub.attach_inbox(gateway_inbox.clone());
    if registered_webhooks > 0 || enabled_channels > 0 {
        tracing::info!(
            registered_webhooks,
            enabled_channels,
            "Initialized flm serve inbound webhooks and messaging channel gateways"
        );
    }
    Ok(spawn_background_channel_gateway_worker_cancellable(
        channel_gateway,
        webhook_hub,
        gateway_inbox,
        std::time::Duration::from_millis(250),
        shutdown,
    ))
}

fn build_background_tokio_runtime(worker_name: &'static str) -> Option<tokio::runtime::Runtime> {
    match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => Some(rt),
        Err(err) => {
            tracing::warn!(worker = worker_name, error = %err, "Failed building tokio runtime");
            None
        }
    }
}

async fn send_receipt_via_channel_adapter(
    gateway: &flm_serve::ChannelGatewayRuntime,
    receipt: &flm_serve::ChannelTurnExecutionReceipt,
) {
    use flm_serve::{ChannelAdapter as _, ChannelKind};
    let card = &receipt.final_card;
    let send_res = match receipt.kind {
        ChannelKind::Telegram => match gateway.telegram() {
            Some(a) => Some(a.send_card(card).await),
            None => None,
        },
        ChannelKind::Slack => match gateway.slack() {
            Some(a) => Some(a.send_card(card).await),
            None => None,
        },
        ChannelKind::Discord => match gateway.discord() {
            Some(a) => Some(a.send_card(card).await),
            None => None,
        },
        ChannelKind::WebhookChat => match gateway.webhook_chat() {
            Some(a) => Some(a.send_card(card).await),
            None => None,
        },
    };
    if let Some(Err(err)) = send_res {
        tracing::debug!(channel = %receipt.kind, error = %err, "Failed sending outbound channel card");
    }
}

/// Executes a single poll and dispatch cycle across `gateway` and `hub` using monotonic `u64` sequence cursors (`L174.D.1`).
pub async fn poll_channel_gateway_since_seq(
    gateway: &flm_serve::ChannelGatewayRuntime,
    hub: &flm_serve::api::webhooks::WebhookHub,
    inbox: &flm_agent::AgentInbox,
    last_webhook_seq: &mut u64,
    last_routed_seq: &mut u64,
) -> usize {
    gateway.router().attach_inbox(inbox.clone());
    let mut executed = 0usize;
    if let Some(tg) = gateway.telegram()
        && tg.config().api_base_url.is_some()
        && let Err(err) = tg.poll_once().await
    {
        tracing::debug!(error = %err, "Telegram getUpdates poll cycle returned error");
    }

    let (latest_routed_seq, new_turns) = gateway.router().routed_turns_since(*last_routed_seq);
    *last_routed_seq = latest_routed_seq;
    for turn in &new_turns {
        match gateway.execute_routed_channel_turn(turn, CHANNEL_TURN_MAX_TOKENS) {
            Ok(receipt) => {
                executed += 1;
                send_receipt_via_channel_adapter(gateway, &receipt).await;
            }
            Err(err) => {
                tracing::debug!(channel = %turn.conversation_key.kind, error = %err, "Routed turn failed");
            }
        }
    }

    let (latest_webhook_seq, new_events) = hub.events_since(*last_webhook_seq);
    *last_webhook_seq = latest_webhook_seq;
    for envelope in &new_events {
        match gateway.execute_queued_webhook_turn(envelope, inbox, CHANNEL_TURN_MAX_TOKENS) {
            Ok(_resp) => executed += 1,
            Err(err) => {
                tracing::debug!(hook_id = %envelope.hook_id, error = %err, "Webhook turn failed");
            }
        }
    }
    executed
}

/// Executes a single poll and dispatch cycle across `gateway` and `hub` (`L168.A.5`, `L174.D.1`).
pub async fn poll_channel_gateway_once(
    gateway: &flm_serve::ChannelGatewayRuntime,
    hub: &flm_serve::api::webhooks::WebhookHub,
    inbox: &flm_agent::AgentInbox,
    processed_events: &mut usize,
    processed_routed_turns: &mut usize,
) -> usize {
    let mut last_webhook_seq = *processed_events as u64;
    let mut last_routed_seq = *processed_routed_turns as u64;
    let executed = poll_channel_gateway_since_seq(
        gateway,
        hub,
        inbox,
        &mut last_webhook_seq,
        &mut last_routed_seq,
    )
    .await;
    *processed_events = match usize::try_from(last_webhook_seq) {
        Ok(val) => val,
        Err(err) => {
            tracing::warn!(error = %err, "webhook sequence cursor overflowed usize");
            *processed_events
        }
    };
    *processed_routed_turns = match usize::try_from(last_routed_seq) {
        Ok(val) => val,
        Err(err) => {
            tracing::warn!(error = %err, "routed turn sequence cursor overflowed usize");
            *processed_routed_turns
        }
    };
    executed
}

fn sleep_until_interval_or_shutdown(
    interval: std::time::Duration,
    shutdown: &std::sync::atomic::AtomicBool,
) -> bool {
    let step = std::time::Duration::from_millis(50);
    let started = std::time::Instant::now();
    while started.elapsed() < interval {
        if shutdown.load(std::sync::atomic::Ordering::Acquire) {
            return false;
        }
        let rem = interval.saturating_sub(started.elapsed());
        std::thread::sleep(rem.min(step));
    }
    !shutdown.load(std::sync::atomic::Ordering::Acquire)
}

/// Spawns a background worker thread inside `flm serve` (`L138.G.1`, `L168.A.5`, `L174.D.1`).
#[must_use]
pub fn spawn_background_channel_gateway_worker(
    gateway: Arc<flm_serve::ChannelGatewayRuntime>,
    hub: Arc<flm_serve::api::webhooks::WebhookHub>,
    inbox: flm_agent::AgentInbox,
    interval: std::time::Duration,
) -> std::thread::JoinHandle<()> {
    spawn_background_channel_gateway_worker_cancellable(
        gateway,
        hub,
        inbox,
        interval,
        Arc::new(std::sync::atomic::AtomicBool::new(false)),
    )
}

pub(super) fn spawn_background_channel_gateway_worker_cancellable(
    gateway: Arc<flm_serve::ChannelGatewayRuntime>,
    hub: Arc<flm_serve::api::webhooks::WebhookHub>,
    inbox: flm_agent::AgentInbox,
    interval: std::time::Duration,
    shutdown: Arc<std::sync::atomic::AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let Some(rt) = build_background_tokio_runtime("channel_gateway") else {
            return;
        };
        let mut last_webhook_seq = hub.latest_seq();
        let mut last_routed_seq = gateway.router().latest_seq();
        while sleep_until_interval_or_shutdown(interval, &shutdown) {
            let executed = rt.block_on(poll_channel_gateway_since_seq(
                &gateway,
                &hub,
                &inbox,
                &mut last_webhook_seq,
                &mut last_routed_seq,
            ));
            if executed > 0 {
                tracing::trace!(executed, "channel gateway worker dispatched turns");
            }
        }
    })
}

/// Spawns the desktop background scheduled-script ticker thread inside `flm serve` (`L109.D.1`).
#[must_use]
pub fn spawn_background_scheduled_script_ticker(
    store_dir: std::path::PathBuf,
    interval: std::time::Duration,
) -> std::thread::JoinHandle<()> {
    spawn_background_scheduled_script_ticker_cancellable(
        store_dir,
        interval,
        Arc::new(std::sync::atomic::AtomicBool::new(false)),
    )
}

fn spawn_background_scheduled_script_ticker_cancellable(
    store_dir: std::path::PathBuf,
    interval: std::time::Duration,
    shutdown: Arc<std::sync::atomic::AtomicBool>,
) -> std::thread::JoinHandle<()> {
    spawn_background_scheduled_script_ticker_with_app(store_dir, None, None, interval, shutdown)
}

pub(super) fn spawn_background_scheduled_script_ticker_with_app(
    store_dir: std::path::PathBuf,
    attached_app: Option<Arc<flm_chat::ChatApp>>,
    shared_rt_handle: Option<tokio::runtime::Handle>,
    interval: std::time::Duration,
    shutdown: Arc<std::sync::atomic::AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let fallback_rt = if shared_rt_handle.is_none() {
            build_background_tokio_runtime("scheduled_script_ticker")
        } else {
            None
        };
        let Some(handle) =
            shared_rt_handle.or_else(|| fallback_rt.as_ref().map(|rt| rt.handle().clone()))
        else {
            return;
        };
        while sleep_until_interval_or_shutdown(interval, &shutdown) {
            if let Some(ref app) = attached_app {
                match flm_chat::scripts::ScriptScheduler::open(&store_dir) {
                    Ok(scheduler) => {
                        let now_ms = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map_or(0_u64, |d| {
                                d.as_secs()
                                    .saturating_mul(1000)
                                    .saturating_add(u64::from(d.subsec_millis()))
                            });
                        if let Err(err) =
                            handle.block_on(app.tick_unified_scheduled_tasks(&scheduler, now_ms))
                        {
                            tracing::debug!(
                                error = %err,
                                store_dir = %store_dir.display(),
                                "Shared ChatApp scheduled task tick error"
                            );
                        }
                    }
                    Err(err) => {
                        tracing::debug!(
                            error = %err,
                            store_dir = %store_dir.display(),
                            "Failed opening ScriptScheduler for serve tick"
                        );
                    }
                }
            } else if let Err(err) = handle.block_on(run_daemon_scheduled_script_tick(&store_dir)) {
                tracing::debug!(error = %err, store_dir = %store_dir.display(), "Daemon tick error");
            }
        }
    })
}

/// Host [`flm_chat::app::LocalModelMounter`] for standalone `flm serve` that rebinds the
/// already-loaded served backend without reloading or mounts installed local checkpoints on demand.
pub(super) struct ServeLocalModelMounter {
    served_backend: Arc<dyn flm_agent::InferenceBackend>,
    backend_kind: crate::backend::BackendKind,
    no_prerouter: bool,
    slots: Option<usize>,
}

impl ServeLocalModelMounter {
    #[must_use]
    pub(super) const fn new(
        served_backend: Arc<dyn flm_agent::InferenceBackend>,
        backend_kind: crate::backend::BackendKind,
        no_prerouter: bool,
        slots: Option<usize>,
    ) -> Self {
        Self {
            served_backend,
            backend_kind,
            no_prerouter,
            slots,
        }
    }
}

impl flm_chat::app::LocalModelMounter for ServeLocalModelMounter {
    fn mount_local_model<'a>(
        &'a self,
        app: &'a flm_chat::ChatApp,
        model_id: &'a str,
    ) -> flm_chat::app::LocalModelMountFuture<'a> {
        Box::pin(async move {
            let trimmed = model_id.trim();
            if trimmed.is_empty() {
                return Ok(false);
            }
            if self
                .served_backend
                .model_id()
                .trim()
                .eq_ignore_ascii_case(trimmed)
            {
                app.switch_backend(flm_chat::BackendTarget::Local(Arc::clone(
                    &self.served_backend,
                )))?;
                return Ok(true);
            }
            let resolved = crate::backend::resolve_model_dir(std::path::Path::new(trimmed));
            let is_strata = super::super::strata_cmd::is_strata_pack(&resolved);
            let is_loadable = is_strata
                || flm_chat::catalogue::has_valid_model_config(&resolved)
                || flm_get::CheckpointPackKind::from_local_path(&resolved).is_some();
            if !is_loadable {
                return Ok(false);
            }
            let backend_kind = self.backend_kind;
            let no_prerouter = self.no_prerouter;
            let slots = self.slots;
            let loaded_res: std::result::Result<
                Arc<dyn flm_agent::InferenceBackend>,
                flm_common::Error,
            > = tokio::task::spawn_blocking(move || {
                if is_strata {
                    let strata =
                        super::super::strata_cmd::load_strata_backend(&resolved, backend_kind)?;
                    let dyn_backend: Arc<dyn flm_agent::InferenceBackend> = strata;
                    Ok(dyn_backend)
                } else {
                    let engine = crate::backend::load_engine_with_slots(
                        &resolved,
                        None,
                        backend_kind,
                        no_prerouter,
                        slots,
                    )?;
                    let (local_backend, _plan) =
                        crate::backend::build_local_runtime_backend_from_engine(
                            engine, slots, None, false,
                        )?;
                    let dyn_backend: Arc<dyn flm_agent::InferenceBackend> = local_backend;
                    Ok(dyn_backend)
                }
            })
            .await
            .map_err(|join_err| flm_chat::ChatError::Internal {
                details: format!("serve local model mount task failed: {join_err}"),
            })?;
            let loaded = loaded_res.map_err(|err| flm_chat::ChatError::Internal {
                details: format!("failed mounting local model `{trimmed}` in flm serve: {err}"),
            })?;
            app.switch_backend(flm_chat::BackendTarget::Local(loaded))?;
            app.set_model_status(trimmed, flm_chat::ModelStatus::Ready, None)
                .await;
            Ok(true)
        })
    }
}

/// Active background workers, banners, webhook hub, and attached `ChatApp` trajectory store
/// shared identically across `SafeTensors`, GGUF, Strata, and BERT `flm serve` modes.
pub(super) struct ServeUnifiedStartup {
    pub(super) webhook_hub: Arc<flm_serve::api::webhooks::WebhookHub>,
    pub(super) trajectory_store: flm_serve::state::TrajectoryStoreAttachment,
    pub(super) serve_state_dir: std::path::PathBuf,
    pub(super) pairing_uri: Option<flm_chat::universal_mesh::MeshPairingUri>,
    bg_shutdown: Arc<std::sync::atomic::AtomicBool>,
    channel_gateway_worker: std::thread::JoinHandle<()>,
    daemon_ticker: std::thread::JoinHandle<()>,
}

impl ServeUnifiedStartup {
    /// Signals all background workers to stop and joins their threads cleanly.
    pub(super) fn shutdown_and_join(self) {
        self.bg_shutdown
            .store(true, std::sync::atomic::Ordering::Release);
        if let Err(join_err) = self.channel_gateway_worker.join() {
            tracing::warn!(?join_err, "channel_gateway_worker panicked on shutdown");
        }
        if let Err(join_err) = self.daemon_ticker.join() {
            tracing::warn!(?join_err, "scheduled_script_ticker panicked on shutdown");
        }
    }
}

/// Inputs for [`start_serve_unified_startup`].
pub(super) struct ServeUnifiedStartupContext<'a> {
    pub(super) args: &'a super::ServeArgs<'a>,
    pub(super) flm_cfg: &'a flm_config::FlmConfig,
    pub(super) workdir: &'a std::path::Path,
    pub(super) config: &'a flm_serve::ServeConfig,
    pub(super) layer_range_role: &'a super::super::serve_layer_range::LayerRangeRole,
    pub(super) shared_store_dir: &'a std::path::Path,
    pub(super) serve_backend: &'a Arc<dyn InferenceBackend>,
    pub(super) agent_backend: Arc<dyn flm_agent::InferenceBackend>,
    pub(super) rt_handle: tokio::runtime::Handle,
}

/// Initializes auth + pairing banners, webhook hub, `channel_gateway_worker`, live-backend
/// `ChatApp` trajectory store, and `daemon_ticker` identically for every served model format.
///
/// # Errors
/// Returns [`flm_common::Error`] if pairing URI generation or channel gateway initialization fails.
pub(super) fn start_serve_unified_startup(
    ctx: ServeUnifiedStartupContext<'_>,
) -> Result<ServeUnifiedStartup> {
    let pairing_uri = super::print_serve_auth_and_pairing_banners(
        ctx.args,
        ctx.config,
        ctx.serve_backend.model_name(),
        ctx.layer_range_role,
    )?;
    let bg_shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let webhook_hub = Arc::new(flm_serve::api::webhooks::WebhookHub::new());
    let channel_gateway_worker = start_serve_channel_gateway_worker(
        ctx.flm_cfg,
        ctx.serve_backend,
        Arc::clone(&webhook_hub),
        Arc::clone(&bg_shutdown),
    )?;
    let local_mounter: Arc<dyn flm_chat::app::LocalModelMounter> =
        Arc::new(ServeLocalModelMounter::new(
            Arc::clone(&ctx.agent_backend),
            ctx.args.backend,
            ctx.args.no_prerouter,
            ctx.args.slots,
        ));
    let orchestrator_override = super::super::agent::cli_orchestrator_mode_override();
    let (trajectory_store, serve_state_dir) =
        ctx.rt_handle
            .block_on(super::open_serve_trajectory_store_async(
                ctx.shared_store_dir,
                ctx.workdir,
                ctx.flm_cfg,
                orchestrator_override,
                Some(ctx.agent_backend),
                Some(local_mounter),
            ));
    let attached_app = match &trajectory_store {
        flm_serve::state::TrajectoryStoreAttachment::Attached(app) => Some(Arc::clone(app)),
        flm_serve::state::TrajectoryStoreAttachment::NotAttached => None,
    };
    let daemon_ticker = spawn_background_scheduled_script_ticker_with_app(
        serve_state_dir.clone(),
        attached_app,
        Some(ctx.rt_handle),
        std::time::Duration::from_secs(5),
        Arc::clone(&bg_shutdown),
    );
    Ok(ServeUnifiedStartup {
        webhook_hub,
        trajectory_store,
        serve_state_dir,
        pairing_uri,
        bg_shutdown,
        channel_gateway_worker,
        daemon_ticker,
    })
}
