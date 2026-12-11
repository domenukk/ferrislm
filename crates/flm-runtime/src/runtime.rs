#![forbid(unsafe_code)]
//! Runtime managing multi-session scheduling and the dedicated GPU worker thread.

use std::sync::{
    Arc, Mutex, RwLock,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};

use flm_agent::TurnId;
use flm_engine::Engine;
use tokio::sync::mpsc;

use crate::{
    config::RuntimeOptions,
    error::{Result, RuntimeError},
    handle::GenerationHandle,
    memory_pressure::{MemoryTrimLevel, MemoryTrimReport, RuntimeMemoryController},
    prefix_cache::{BoundPrefixCompatibilityKey, PrefixCache},
    stats::StatsCollector,
    types::{
        GenerateRequest, MemoryPressure, SessionId, StatsFrame, ThermalState, TokenEvent,
        YieldRequest,
    },
    worker::{PrefillAdmissionStats, PrefillAdmissionTracker, WorkerCommand, run_worker},
};

static NEXT_TURN_ID: AtomicU64 = AtomicU64::new(1);

/// OS thread name for the dedicated inference worker.
pub const WORKER_THREAD_NAME: &str = "flm-runtime-worker";

/// Prefix prepended to auto-generated turn identifiers.
pub const TURN_ID_PREFIX: &str = "turn-";

/// Minimum channel buffer capacity for streaming token events.
pub const MIN_EVENT_QUEUE_CAPACITY: usize = 32;

/// Default stack size in bytes for the dedicated inference worker thread (`32 MiB`).
pub const WORKER_THREAD_STACK_SIZE_BYTES: usize = 32 * 1024 * 1024;

/// Default minimum cooldown interval between automatic worker thread respawns (`L149.B.1`).
pub const DEFAULT_WORKER_RESTART_INTERVAL: std::time::Duration = std::time::Duration::from_secs(5);

/// Maximum wait time in milliseconds for synchronous worker session demotion count during trim.
const TRIM_WORKER_REPLY_TIMEOUT_MS: u64 = 50;

/// Scripted thinking+completion token inserted into dummy test vocabularies (`L76.F.3`).
const DUMMY_SCRIPTED_COMPLETION_TOKEN: &str = "<think>step</think>ok";

/// Subdirectory of the configured spill directory holding runtime prefix cache files (`L164.E.4`).
pub const PREFIX_CACHE_SUBDIR: &str = "prefix-cache";

/// Build the runtime [`PrefixCache`] for `engine` (`L164.E.4`).
///
/// With a configured `state_tiering.spill_dir` the cache is zero-`RssAnon` disk/mmap-backed under
/// [`PREFIX_CACHE_SUBDIR`] and keyed by the loaded model's configuration; without one it is
/// host-RAM-only. There is no shared system-temp fallback directory and no placeholder key.
fn runtime_prefix_cache(engine: &Engine, options: &RuntimeOptions) -> PrefixCache {
    match &options.state_tiering.spill_dir {
        Some(spill_dir) => {
            let config = &engine.model.config;
            PrefixCache::new_zero_anon(
                spill_dir.join(PREFIX_CACHE_SUBDIR),
                BoundPrefixCompatibilityKey::for_model(config, config.max_position_embeddings),
            )
        }
        None => PrefixCache::host_only(),
    }
}

/// Multi-session inference runtime coordinating the GPU execution worker.
///
/// `Runtime` owns a dedicated OS worker thread that holds the [`Engine`]
/// instance exclusively. Cross-boundary communication happens through bounded
/// [`tokio::sync::mpsc`] channels, ensuring backpressure and zero `.await` inside
/// the model decode loop.
#[derive(Debug)]
pub struct Runtime {
    registry_id: u64,
    command_tx: Mutex<Option<mpsc::Sender<WorkerCommand>>>,
    worker_handle: Mutex<Option<std::thread::JoinHandle<()>>>,
    worker_restart_interval: Mutex<std::time::Duration>,
    last_worker_spawn: Mutex<Option<std::time::Instant>>,
    shutting_down: AtomicBool,
    options: RuntimeOptions,
    engine: Arc<RwLock<Arc<Engine>>>,
    stats: Arc<StatsCollector>,
    in_flight: Arc<AtomicUsize>,
    prefill_tracker: Arc<PrefillAdmissionTracker>,
    memory_controller: Arc<RuntimeMemoryController>,
    lora_manager: Arc<crate::lora::AdapterHotSwapManager>,
    flight_recorder: Arc<crate::telemetry::FlightRecorder>,
}

impl Runtime {
    /// Create a `Runtime` and its bounded [`WorkerCommand`] receiver without spawning the background worker thread (`L97.B.3`).
    #[must_use]
    pub fn with_command_channel(
        engine: Arc<Engine>,
        options: RuntimeOptions,
    ) -> (Self, mpsc::Receiver<WorkerCommand>) {
        let initial_slots = engine
            .slot_pool
            .as_ref()
            .map_or(engine.stream_options.slots, |p| p.num_slots());
        let prefix_cache = Arc::new(Mutex::new(runtime_prefix_cache(&engine, &options)));
        let memory_controller = Arc::new(RuntimeMemoryController::new(prefix_cache, initial_slots));
        let (command_tx, command_rx) = mpsc::channel(options.max_queue_depth);
        let shared_engine = Arc::new(RwLock::new(engine));
        let stats = Arc::new(StatsCollector::new());
        let in_flight = Arc::new(AtomicUsize::new(0));
        let prefill_tracker = Arc::new(PrefillAdmissionTracker::new(
            options.effective_prefill_slots(),
        ));
        let lora_manager = Arc::new(crate::lora::AdapterHotSwapManager::new());
        let flight_recorder = Arc::new(crate::telemetry::FlightRecorder::new(
            crate::telemetry::DEFAULT_FLIGHT_RECORDER_CAPACITY,
        ));

        let registry_id = crate::session::SessionRegistry::allocate_registry_id();
        (
            Self {
                registry_id,
                command_tx: Mutex::new(Some(command_tx)),
                worker_handle: Mutex::new(None),
                worker_restart_interval: Mutex::new(DEFAULT_WORKER_RESTART_INTERVAL),
                last_worker_spawn: Mutex::new(None),
                shutting_down: AtomicBool::new(false),
                options,
                engine: shared_engine,
                stats,
                in_flight,
                prefill_tracker,
                memory_controller,
                lora_manager,
                flight_recorder,
            },
            command_rx,
        )
    }

    fn spawn_worker_thread(
        &self,
        command_rx: mpsc::Receiver<WorkerCommand>,
    ) -> Result<std::thread::JoinHandle<()>> {
        let registry_id = self.registry_id;
        let worker_engine = Arc::clone(&self.engine);
        let worker_options = self.options.clone();
        let worker_stats = Arc::clone(&self.stats);
        let worker_in_flight = Arc::clone(&self.in_flight);
        let worker_memory_controller = Arc::clone(&self.memory_controller);
        let worker_flight_recorder = Arc::clone(&self.flight_recorder);
        let worker_prefill_tracker = Arc::clone(&self.prefill_tracker);
        let worker_lora_manager = Arc::clone(&self.lora_manager);

        std::thread::Builder::new()
            .name(WORKER_THREAD_NAME.to_owned())
            .stack_size(WORKER_THREAD_STACK_SIZE_BYTES)
            .spawn(move || {
                run_worker(crate::worker::WorkerLaunchParams {
                    registry_id,
                    shared_engine: &worker_engine,
                    command_rx,
                    options: &worker_options,
                    stats: &worker_stats,
                    in_flight: &worker_in_flight,
                    memory_controller: &worker_memory_controller,
                    flight_recorder: &worker_flight_recorder,
                    prefill_tracker: &worker_prefill_tracker,
                    lora_manager: &worker_lora_manager,
                });
            })
            .map_err(|e| RuntimeError::Internal(format!("Failed to spawn worker thread: {e}")))
    }

    /// Create a new `Runtime` backed by the given engine and runtime options.
    ///
    /// Spawns a dedicated OS thread named [`WORKER_THREAD_NAME`].
    ///
    /// # Errors
    /// Returns [`RuntimeError::Internal`] if spawning the worker thread fails.
    pub fn new(engine: Arc<Engine>, options: RuntimeOptions) -> Result<Self> {
        let (runtime, command_rx) = Self::with_command_channel(engine, options);
        let handle = runtime.spawn_worker_thread(command_rx)?;

        let mut handle_guard = runtime
            .worker_handle
            .lock()
            .map_err(|poison_err| RuntimeError::LockPoisoned(poison_err.to_string()))?;
        *handle_guard = Some(handle);
        drop(handle_guard);

        let mut spawn_guard = runtime
            .last_worker_spawn
            .lock()
            .map_err(|poison_err| RuntimeError::LockPoisoned(poison_err.to_string()))?;
        *spawn_guard = Some(std::time::Instant::now());
        drop(spawn_guard);

        Ok(runtime)
    }

    /// Configure the minimum interval between automatic worker respawns (`L149.B.1`).
    #[must_use]
    pub fn with_worker_restart_interval(self, interval: std::time::Duration) -> Self {
        self.set_worker_restart_interval(interval);
        self
    }

    /// Set the minimum interval between automatic worker respawns (`L149.B.1`).
    pub fn set_worker_restart_interval(&self, interval: std::time::Duration) {
        let mut guard = self.worker_restart_interval.lock().unwrap_or_else(|poison| {
            tracing::warn!(
                error = %poison,
                "worker_restart_interval mutex poisoned in set_worker_restart_interval; recovering"
            );
            poison.into_inner()
        });
        *guard = interval;
    }

    /// Return the configured minimum interval between automatic worker respawns (`L149.B.1`).
    #[must_use]
    pub fn worker_restart_interval(&self) -> std::time::Duration {
        match self.worker_restart_interval.lock() {
            Ok(guard) => *guard,
            Err(poison) => {
                tracing::warn!(
                    error = %poison,
                    "worker_restart_interval mutex poisoned in worker_restart_interval; recovering"
                );
                *poison.into_inner()
            }
        }
    }

    /// Return the unique monotonic identifier isolating this runtime's session registry.
    #[must_use]
    pub const fn registry_id(&self) -> u64 {
        self.registry_id
    }

    /// Return the cumulative number of automatic worker restarts (`L149.B.1`).
    #[must_use]
    pub fn worker_restarts_total(&self) -> u64 {
        self.stats.worker_restarts_total()
    }

    /// Create a new `Runtime` deriving [`RuntimeOptions`] from the [`Engine`]'s [`flm_common::ExecutionPlan`].
    ///
    /// # Errors
    /// Returns [`RuntimeError::Internal`] if spawning the worker thread fails.
    pub fn from_engine(engine: Arc<Engine>) -> Result<Self> {
        let shape = flm_common::SessionShape::from_memory_config(
            &flm_common::policy::MemoryConfig::default(),
        );
        let plan = engine.derive_execution_plan(&shape).map_err(|err| {
            RuntimeError::Internal(format!("Failed to derive execution plan: {err}"))
        })?;
        let options = RuntimeOptions::from_plan(&plan);
        Self::new(engine, options)
            .map(|rt| rt.with_worker_restart_interval(DEFAULT_WORKER_RESTART_INTERVAL))
    }

    /// Construct a lightweight `Runtime` backed by a tiny dummy [`Engine`] for integration tests (`L76.F.3`).
    #[must_use]
    pub fn with_dummy_engine(config_json: &str, options: RuntimeOptions) -> Option<Arc<Self>> {
        Self::with_dummy_engine_for_preference(
            config_json,
            options,
            flm_engine::device::DevicePreference::Auto,
        )
    }

    /// Construct a lightweight `Runtime` backed by a tiny CPU-forced dummy [`Engine`] (`engine.force_cpu == true`) for integration tests (`L175.A.1`).
    #[must_use]
    pub fn with_dummy_cpu_engine(config_json: &str, options: RuntimeOptions) -> Option<Arc<Self>> {
        Self::with_dummy_engine_for_preference(
            config_json,
            options,
            flm_engine::device::DevicePreference::Cpu,
        )
    }

    fn with_dummy_engine_for_preference(
        config_json: &str,
        options: RuntimeOptions,
        preference: flm_engine::device::DevicePreference,
    ) -> Option<Arc<Self>> {
        let context = match flm_engine::device::select_compute_device(preference) {
            Ok(ctx) => ctx,
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    ?preference,
                    "select_compute_device failed in with_dummy_engine_for_preference"
                );
                return None;
            }
        };
        let config = match flm_model::ModelConfig::from_json_str(config_json) {
            Ok(cfg) => cfg,
            Err(err) => {
                tracing::debug!(error = %err, "ModelConfig::from_json_str failed in with_dummy_engine_for_preference");
                return None;
            }
        };
        let mut vocab = flm_tokenizer::bpe_constants::dummy_tokens::build_mock_vocab();
        let target_vocab_u32 = u32::try_from(config.vocab_size)
            .unwrap_or(flm_tokenizer::bpe_constants::dummy_tokens::MOCK_VOCAB_SIZE);
        for extra_id in
            flm_tokenizer::bpe_constants::dummy_tokens::MOCK_VOCAB_SIZE..target_vocab_u32
        {
            vocab.insert(format!("<mock_{extra_id}>"), extra_id);
        }
        vocab.retain(|_, &mut id| id != flm_tokenizer::bpe_constants::dummy_tokens::UNK_ID.get());
        vocab.insert(
            DUMMY_SCRIPTED_COMPLETION_TOKEN.to_owned(),
            flm_tokenizer::bpe_constants::dummy_tokens::UNK_ID.get(),
        );
        // The vocabulary holds no byte symbols: prompt bytes encode to the scripted token.
        let tokenizer = match flm_tokenizer::BpeTokenizer::from_vocab(
            vocab,
            Some(flm_tokenizer::bpe_constants::dummy_tokens::ROLE_END_ID.get()),
            Some(flm_tokenizer::bpe_constants::dummy_tokens::BOS_ID.get()),
        )
        .with_unk_token(flm_tokenizer::bpe_constants::dummy_tokens::UNK_ID)
        {
            Ok(tok) => Arc::new(tok),
            Err(err) => {
                tracing::debug!(error = %err, "with_unk_token failed in with_dummy_engine_for_preference");
                return None;
            }
        };
        let engine = match Engine::with_dummy(context, &config, tokenizer) {
            Ok(eng) => Arc::new(eng),
            Err(err) => {
                tracing::debug!(error = %err, "Engine::with_dummy failed in with_dummy_engine_for_preference");
                return None;
            }
        };
        match Self::new(engine, options) {
            Ok(rt) => Some(Arc::new(rt)),
            Err(err) => {
                tracing::debug!(error = %err, "Runtime::new failed in with_dummy_engine_for_preference");
                None
            }
        }
    }

    /// Return the currently active engine.
    #[must_use]
    pub fn engine(&self) -> Arc<Engine> {
        match self.engine.read() {
            Ok(guard) => Arc::clone(&guard),
            Err(poison) => {
                tracing::error!(error = %poison, "Engine lock poisoned during read");
                Arc::clone(&poison.into_inner())
            }
        }
    }

    /// Return a reference to the active runtime options.
    #[must_use]
    pub const fn options(&self) -> &RuntimeOptions {
        &self.options
    }

    /// Produce a live snapshot telemetry [`StatsFrame`].
    #[must_use]
    pub fn stats(&self) -> StatsFrame {
        self.stats.snapshot()
    }

    /// Access the shared telemetry [`StatsCollector`].
    #[must_use]
    pub const fn stats_collector(&self) -> &Arc<StatsCollector> {
        &self.stats
    }

    /// Format a human-readable summary of current runtime telemetry and divergence statistics (`L153.F.2`).
    #[must_use]
    pub fn format_stats_summary(&self) -> String {
        self.stats.format_stats_summary()
    }

    /// Query the current in-flight task count.
    #[must_use]
    pub fn in_flight_count(&self) -> usize {
        self.in_flight.load(Ordering::Relaxed)
    }

    /// Snapshot prefill admission queue and gated execution slot metrics (`L76.F.1`).
    #[must_use]
    pub fn prefill_admission_stats(&self) -> PrefillAdmissionStats {
        self.prefill_tracker.snapshot()
    }

    /// Return the ordered sequence of [`SessionId`]s admitted to prefill slots (`L76.F.1`).
    #[must_use]
    pub fn admitted_prefill_sessions(&self) -> Vec<SessionId> {
        self.prefill_tracker.admitted_sessions()
    }

    /// Dispatch a command to the dedicated worker thread (`L80.C.2`).
    ///
    /// # Errors
    /// Returns [`RuntimeError::WorkerChannelClosed`] or [`RuntimeError::QueueFull`].
    pub fn send_command(&self, cmd: WorkerCommand) -> Result<()> {
        let pressure_update = match &cmd {
            WorkerCommand::MemoryPressure(level) | WorkerCommand::SetMemoryPressure { level } => {
                Some(*level)
            }
            _ => None,
        };
        let tx = self.acquire_command_sender()?;

        let send_res = match tx.try_send(cmd) {
            Err(mpsc::error::TrySendError::Closed(returned_cmd)) => {
                let retry_tx = self.try_respawn_dead_worker()?;
                retry_tx.try_send(returned_cmd)
            }
            other => other,
        };

        match send_res {
            Ok(()) => {
                if let Some(level) = pressure_update {
                    let admitted = self
                        .engine()
                        .apply_memory_pressure(level.to_core_pressure());
                    tracing::debug!(
                        ?level,
                        admitted,
                        "Applied memory pressure through runtime send_command"
                    );
                }
                Ok(())
            }
            Err(mpsc::error::TrySendError::Full(_)) => {
                Err(RuntimeError::QueueFull(self.options.max_queue_depth))
            }
            Err(mpsc::error::TrySendError::Closed(_)) => Err(RuntimeError::WorkerChannelClosed),
        }
    }

    /// Signal a yield for an active session entering an idle tool execution gap (`docs/design/serve.md` §16.4.3).
    ///
    /// # Errors
    /// Returns [`RuntimeError::WorkerChannelClosed`] or [`RuntimeError::QueueFull`].
    pub fn yield_slot(&self, req: YieldRequest) -> Result<()> {
        self.send_command(WorkerCommand::YieldSlot { req })
    }

    /// Signal a memory pressure level change triggering automatic tier demotion (`docs/design/serve.md` §16.4.5, `L80.C.2`).
    ///
    /// # Errors
    /// Returns [`RuntimeError::WorkerChannelClosed`] or [`RuntimeError::QueueFull`].
    pub fn set_memory_pressure(&self, level: MemoryPressure) -> Result<()> {
        self.send_command(WorkerCommand::MemoryPressure(level))
    }

    /// Signal a thermal throttling state change restricting concurrency (`docs/design/serve.md` §16.4.5).
    ///
    /// # Errors
    /// Returns [`RuntimeError::WorkerChannelClosed`] or [`RuntimeError::QueueFull`].
    pub fn set_thermal_state(&self, state: ThermalState) -> Result<()> {
        self.send_command(WorkerCommand::SetThermalState { state })
    }

    /// Access the underlying [`RuntimeMemoryController`].
    #[must_use]
    pub const fn memory_controller(&self) -> &Arc<RuntimeMemoryController> {
        &self.memory_controller
    }

    /// Access the managed [`PrefixCache`].
    #[must_use]
    pub fn prefix_cache(&self) -> &Arc<Mutex<PrefixCache>> {
        self.memory_controller.prefix_cache()
    }

    /// Query the current target `SlotPool` residency cap (in slots).
    #[must_use]
    pub fn slot_pool_cap(&self) -> usize {
        self.memory_controller.slot_pool_cap()
    }

    /// Set the target `SlotPool` residency cap (in slots).
    pub fn set_slot_pool_cap(&self, slots: usize) {
        self.memory_controller.set_slot_pool_cap(slots);
    }

    /// Register an open [`flm_safetensors::source::MmapSource`] shard for `MADV_DONTNEED` reclamation.
    pub fn register_mmap_source(&self, source: Arc<flm_safetensors::source::MmapSource>) {
        self.memory_controller.register_mmap_source(source);
    }

    /// Access the [`crate::lora::AdapterHotSwapManager`].
    #[must_use]
    pub const fn lora_manager(&self) -> &Arc<crate::lora::AdapterHotSwapManager> {
        &self.lora_manager
    }

    /// Access the [`crate::telemetry::FlightRecorder`].
    #[must_use]
    pub const fn flight_recorder(&self) -> &Arc<crate::telemetry::FlightRecorder> {
        &self.flight_recorder
    }

    /// Perform a speculative verification round with candidate draft tokens (`L76.C.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if verification execution fails.
    pub fn verify_draft_tokens(
        &self,
        drafts: &[u32],
        state: &mut flm_engine::SessionState,
        sampling_options: &flm_engine::sampling::SamplingOptions,
    ) -> flm_common::Result<flm_engine::SpeculativeRoundResult> {
        let engine = self.engine();
        let mut ws = flm_engine::SpeculativeVerifyWorkspace::new(engine.model.config.vocab_size);
        let res = ws.verify_draft_tokens(&engine.model, drafts, state, sampling_options)?;
        self.flight_recorder
            .record(crate::telemetry::FlightEventKind::SpeculativeRound {
                drafted: res.drafts_proposed,
                accepted: res.drafts_accepted,
            });
        Ok(res)
    }

    /// Handle an Android `onTrimMemory(level)` lifecycle callback (`docs/android.md` §1.3.4, `L43.3`).
    #[must_use]
    pub fn on_trim_memory(&self, level: MemoryTrimLevel) -> MemoryTrimReport {
        let mut extra_evicted = 0usize;
        let tx_opt = match self.acquire_command_sender() {
            Ok(tx) => Some(tx),
            Err(err) => {
                tracing::debug!(error = %err, "Command queue unavailable during trim memory");
                None
            }
        };
        if let Some(tx) = tx_opt {
            let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
            match tx.try_send(WorkerCommand::TrimMemory {
                level,
                reply_tx: Some(reply_tx),
            }) {
                Ok(()) => {
                    match reply_rx.recv_timeout(std::time::Duration::from_millis(
                        TRIM_WORKER_REPLY_TIMEOUT_MS,
                    )) {
                        Ok(demoted) => {
                            extra_evicted = demoted;
                        }
                        Err(timeout_err) => {
                            tracing::debug!(
                                error = %timeout_err,
                                "Worker busy during trim memory; proceeding with immediate controller trim"
                            );
                        }
                    }
                }
                Err(send_err) => {
                    tracing::debug!(error = %send_err, "Could not enqueue TrimMemory worker notification");
                }
            }
        }
        let engine = self.engine();
        self.memory_controller
            .execute_trim(level, Some(&engine), extra_evicted)
    }

    /// Acquire a cloned sender from `self.command_tx`, releasing the mutex guard immediately (`L97.B.3`, `L149.B.1`).
    fn acquire_command_sender(&self) -> Result<mpsc::Sender<WorkerCommand>> {
        if self.shutting_down.load(Ordering::Acquire) {
            return Err(RuntimeError::WorkerChannelClosed);
        }
        let tx_opt = {
            let tx_guard = self.command_tx.lock().map_err(|poison_err| {
                tracing::error!(
                    error = %poison_err,
                    "Command queue mutex was poisoned during submit"
                );
                RuntimeError::LockPoisoned(poison_err.to_string())
            })?;
            tx_guard.as_ref().cloned()
        };
        let Some(tx) = tx_opt else {
            return Err(RuntimeError::WorkerChannelClosed);
        };
        let handle_finished = match self.worker_handle.lock() {
            Ok(guard) => guard
                .as_ref()
                .is_some_and(std::thread::JoinHandle::is_finished),
            Err(poison_err) => {
                return Err(RuntimeError::LockPoisoned(poison_err.to_string()));
            }
        };
        if tx.is_closed() || handle_finished {
            return self.try_respawn_dead_worker();
        }
        Ok(tx)
    }

    fn try_respawn_dead_worker(&self) -> Result<mpsc::Sender<WorkerCommand>> {
        if self.shutting_down.load(Ordering::Acquire) {
            return Err(RuntimeError::WorkerChannelClosed);
        }
        let interval = self.worker_restart_interval();
        let mut tx_guard = self
            .command_tx
            .lock()
            .map_err(|poison_err| RuntimeError::LockPoisoned(poison_err.to_string()))?;
        if self.shutting_down.load(Ordering::Acquire) {
            return Err(RuntimeError::WorkerChannelClosed);
        }
        let mut spawn_guard = self
            .last_worker_spawn
            .lock()
            .map_err(|poison_err| RuntimeError::LockPoisoned(poison_err.to_string()))?;
        let Some(last_spawn) = *spawn_guard else {
            return Err(RuntimeError::WorkerChannelClosed);
        };
        let mut handle_guard = self
            .worker_handle
            .lock()
            .map_err(|poison_err| RuntimeError::LockPoisoned(poison_err.to_string()))?;
        let handle_alive = handle_guard.as_ref().is_some_and(|h| !h.is_finished());
        if let Some(ref existing_tx) = *tx_guard
            && !existing_tx.is_closed()
            && handle_alive
        {
            return Ok(existing_tx.clone());
        }
        if last_spawn.elapsed() < interval {
            tracing::warn!(
                elapsed_ms = last_spawn.elapsed().as_millis(),
                interval_ms = interval.as_millis(),
                restarts = self.worker_restarts_total(),
                "Runtime worker exited unexpectedly within restart interval; deferring respawn"
            );
            return Err(RuntimeError::WorkerChannelClosed);
        }
        if let Some(old_handle) = handle_guard.take() {
            match old_handle.join() {
                Ok(()) => {
                    tracing::warn!(
                        "Joined unexpectedly exited runtime worker thread before respawn"
                    );
                }
                Err(join_err) => {
                    tracing::error!(
                        ?join_err,
                        "Joined panicked runtime worker thread before respawn"
                    );
                }
            }
        }
        self.in_flight.store(0, Ordering::SeqCst);
        self.stats.set_queue_depth(0);
        let (new_tx, new_rx) = mpsc::channel(self.options.max_queue_depth);
        let new_handle = self.spawn_worker_thread(new_rx)?;
        *handle_guard = Some(new_handle);
        drop(handle_guard);
        *tx_guard = Some(new_tx.clone());
        drop(tx_guard);
        *spawn_guard = Some(std::time::Instant::now());
        drop(spawn_guard);
        let restarts = self.stats.record_worker_restart();
        tracing::warn!(
            worker_restarts = restarts,
            "Respawned runtime worker thread after unexpected exit"
        );
        Ok(new_tx)
    }

    /// Produce an `AnchorSnapshot` for a session that is actively running or cached (`L85.B.1`, `L97.B.3`).
    ///
    /// Clones the sender out of `self.command_tx.lock` and explicitly drops `tx_guard` before
    /// `reply_rx.recv` so the command mutex is never held across a blocking wait.
    #[must_use]
    pub fn snapshot_anchor(
        &self,
        session_id: &SessionId,
    ) -> Option<crate::session::AnchorSnapshot> {
        let tx = {
            let tx_guard = match self.command_tx.lock() {
                Ok(guard) => guard,
                Err(e) => {
                    tracing::error!("Failed to lock command_tx: {}", e);
                    return None;
                }
            };
            let cloned_tx = tx_guard.as_ref().cloned();
            drop(tx_guard);
            cloned_tx?
        };
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        let cmd = WorkerCommand::SnapshotAnchor {
            session_id: session_id.clone(),
            reply_tx,
        };
        let send_ok = match tx.try_send(cmd) {
            Ok(()) => true,
            Err(mpsc::error::TrySendError::Full(deferred_cmd)) => {
                std::thread::spawn(move || match tx.blocking_send(deferred_cmd) {
                    Ok(()) => true,
                    Err(err) => {
                        tracing::debug!(error = %err, "deferred SnapshotAnchor channel closed");
                        false
                    }
                })
                .join()
                .unwrap_or_else(|join_err| {
                    tracing::debug!(?join_err, "deferred SnapshotAnchor sender thread panicked");
                    false
                })
            }
            Err(mpsc::error::TrySendError::Closed(_)) => false,
        };
        if send_ok {
            return reply_rx.recv().unwrap_or_else(|err| {
                tracing::debug!(error = %err, "snapshot_anchor reply channel closed before response");
                None
            });
        }
        None
    }

    /// Asynchronously produce an `AnchorSnapshot` for `session_id` using `tx.send(...).await` (`L85.B.1`, `L97.B.3`).
    pub async fn snapshot_anchor_async(
        &self,
        session_id: &SessionId,
    ) -> Option<crate::session::AnchorSnapshot> {
        let tx = match self.acquire_command_sender() {
            Ok(tx) => tx,
            Err(e) => {
                tracing::error!("Failed to acquire command_tx: {}", e);
                return None;
            }
        };
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        let msg = WorkerCommand::SnapshotAnchor {
            session_id: session_id.clone(),
            reply_tx,
        };
        if tx.send(msg).await.is_err() {
            return None;
        }
        match tokio::task::spawn_blocking(move || {
            reply_rx.recv().unwrap_or_else(|err| {
                tracing::debug!(error = %err, "snapshot_anchor_async reply channel closed before response");
                None
            })
        })
        .await
        {
            Ok(snapshot) => snapshot,
            Err(join_err) => {
                tracing::debug!(error = %join_err, "snapshot_anchor_async blocking recv join error");
                None
            }
        }
    }

    /// Return the 32-byte SHA-256 [`crate::prefix_cache::AdapterIdentity`] for the currently active `LoRA` adapters (`L83.B.3`, `L145.D.2`).
    #[must_use]
    pub fn active_adapter_identity(&self) -> crate::prefix_cache::AdapterIdentity {
        match self.lora_manager.compute_adapter_identity(None, None) {
            Ok(identity) => identity,
            Err(err) => {
                tracing::warn!(error = %err, "Failed to compute active adapter identity; falling back to none");
                crate::prefix_cache::AdapterIdentity::none()
            }
        }
    }

    /// Submit a generation request to the runtime queue.
    ///
    /// # Errors
    /// Returns [`RuntimeError::QueueFull`] if pending requests exceed `max_queue_depth`,
    /// [`RuntimeError::LockPoisoned`] if the command lock is poisoned,
    /// or [`RuntimeError::WorkerChannelClosed`] if the worker thread is no longer running.
    pub fn submit(&self, req: GenerateRequest) -> Result<GenerationHandle> {
        if req.lora_adapters.is_some() || self.lora_manager.active_count() > 0 {
            let resolved = self
                .lora_manager
                .resolve_effective_adapters(req.lora_adapters.as_deref())
                .map_err(|err| RuntimeError::InvalidRequest(err.to_string()))?;
            if !resolved.is_empty() {
                let engine = self.engine();
                crate::lora::validate_resolved_for_model(&engine.model, &resolved)
                    .map_err(|err| RuntimeError::InvalidRequest(err.to_string()))?;
            }
        }
        let turn_id = req.turn_id.clone().unwrap_or_else(|| {
            let id = NEXT_TURN_ID.fetch_add(1, Ordering::Relaxed);
            TurnId::new(format!("{TURN_ID_PREFIX}{id}"))
        });

        let cancel_token = Arc::new(AtomicBool::new(false));
        let event_capacity = self.options.max_queue_depth.max(MIN_EVENT_QUEUE_CAPACITY);
        let (event_tx, event_rx) = mpsc::channel(event_capacity);
        let tx = self.acquire_command_sender()?;

        let prev_in_flight = self.in_flight.fetch_add(1, Ordering::SeqCst);
        if prev_in_flight > self.options.max_queue_depth {
            match self
                .in_flight
                .try_update(Ordering::SeqCst, Ordering::SeqCst, |curr| {
                    Some(curr.saturating_sub(1))
                }) {
                Ok(prev) => tracing::trace!(prev, "Decremented in_flight on max_queue_depth cap"),
                Err(prev) => {
                    tracing::trace!(prev, "Failed to decrement in_flight on max_queue_depth cap");
                }
            }
            return Err(RuntimeError::QueueFull(self.options.max_queue_depth));
        }
        let queue_pos = match u32::try_from(prev_in_flight) {
            Ok(pos) => pos,
            Err(conv_err) => {
                tracing::error!(
                    error = %conv_err,
                    prev_in_flight,
                    "In-flight queue depth exceeded u32 range, clamping"
                );
                u32::MAX
            }
        };
        let emitted_accepted = queue_pos > 0;

        let command = WorkerCommand::Generate {
            turn_id: turn_id.clone(),
            req: Box::new(req),
            event_tx: event_tx.clone(),
            cancel_token: Arc::clone(&cancel_token),
            emitted_accepted,
        };

        let send_res = match tx.try_send(command) {
            Err(mpsc::error::TrySendError::Closed(returned_cmd)) => {
                match self.try_respawn_dead_worker() {
                    Ok(retry_tx) => retry_tx.try_send(returned_cmd),
                    Err(err) => {
                        match self.in_flight.try_update(
                            Ordering::SeqCst,
                            Ordering::SeqCst,
                            |curr| Some(curr.saturating_sub(1)),
                        ) {
                            Ok(prev) => {
                                tracing::trace!(prev, "Decremented in_flight on closed channel");
                            }
                            Err(prev) => {
                                tracing::trace!(
                                    prev,
                                    "Failed to decrement in_flight on closed channel"
                                );
                            }
                        }
                        return Err(err);
                    }
                }
            }
            other => other,
        };

        match send_res {
            Ok(()) => {
                if emitted_accepted {
                    let snap = self.stats.snapshot();
                    let per_req_ms = if snap.ttft_ms > 1.0 && snap.ttft_ms.is_finite() {
                        let dur = std::time::Duration::from_secs_f32(
                            (snap.ttft_ms / 1000.0).clamp(0.0, 86_400.0),
                        );
                        let ms = match u64::try_from(dur.as_millis()).as_ref() {
                            Ok(&val) => val,
                            Err(_overflow) => 86_400_000,
                        };
                        ms.max(crate::types::DEFAULT_ESTIMATED_WAIT_PER_REQUEST_MS)
                    } else {
                        crate::types::DEFAULT_ESTIMATED_WAIT_PER_REQUEST_MS
                    };
                    let estimated_wait_ms = u64::from(queue_pos).saturating_mul(per_req_ms);
                    match event_tx.try_send(TokenEvent::accepted(queue_pos, estimated_wait_ms)) {
                        Ok(()) => {}
                        Err(send_err) => {
                            tracing::trace!(
                                error = %send_err,
                                "Client dropped receiver on Accepted"
                            );
                        }
                    }
                }
                self.stats.set_queue_depth(prev_in_flight);
                Ok(GenerationHandle::new(turn_id, event_rx, cancel_token))
            }
            Err(mpsc::error::TrySendError::Full(_)) => {
                match self
                    .in_flight
                    .try_update(Ordering::SeqCst, Ordering::SeqCst, |curr| {
                        Some(curr.saturating_sub(1))
                    }) {
                    Ok(prev) => {
                        tracing::trace!(prev, "Decremented in_flight on full queue");
                    }
                    Err(prev) => {
                        tracing::trace!(prev, "Failed to decrement in_flight on full queue");
                    }
                }
                Err(RuntimeError::QueueFull(self.options.max_queue_depth))
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                match self
                    .in_flight
                    .try_update(Ordering::SeqCst, Ordering::SeqCst, |curr| {
                        Some(curr.saturating_sub(1))
                    }) {
                    Ok(prev) => {
                        tracing::trace!(prev, "Decremented in_flight on closed channel");
                    }
                    Err(prev) => {
                        tracing::trace!(prev, "Failed to decrement in_flight on closed channel");
                    }
                }
                Err(RuntimeError::WorkerChannelClosed)
            }
        }
    }

    /// Gracefully shutdown the runtime worker thread and join.
    pub fn shutdown(&self) {
        self.shutting_down.store(true, Ordering::SeqCst);
        let maybe_tx = match self.command_tx.lock() {
            Ok(mut tx_guard) => tx_guard.take(),
            Err(poison_err) => {
                tracing::error!(
                    error = %poison_err,
                    "Command queue mutex was poisoned during shutdown"
                );
                None
            }
        };
        if let Some(tx) = maybe_tx {
            match tx.try_send(WorkerCommand::Shutdown) {
                Ok(()) => {}
                Err(mpsc::error::TrySendError::Full(_)) => {
                    tracing::warn!("Command queue full during shutdown, dropped sender");
                }
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    tracing::trace!("Worker command channel already closed");
                }
            }
        }

        let maybe_handle = match self.worker_handle.lock() {
            Ok(mut guard) => guard.take(),
            Err(poison_err) => {
                tracing::error!(
                    error = %poison_err,
                    "Worker handle mutex was poisoned during shutdown"
                );
                None
            }
        };

        if let Some(handle) = maybe_handle {
            match handle.join() {
                Ok(()) => {
                    tracing::debug!("Worker thread joined cleanly");
                }
                Err(join_err) => {
                    tracing::warn!("Worker thread panicked during join: {join_err:?}");
                }
            }
        }
        crate::checkpoint::flush_pending_pregen_anchor_persist();
        crate::checkpoint::clear_registry_ctx_checkpoints(self.registry_id);
        match self.memory_controller.prefix_cache().lock() {
            Ok(mut pc) => pc.clear(),
            Err(poisoned) => poisoned.into_inner().clear(),
        }
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        self.shutdown();
    }
}
