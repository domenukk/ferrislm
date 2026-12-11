#![forbid(unsafe_code)]
//! Real GPU `LocalBackend`, `StrataEngine`, and `LocalModelMounter` adapters for `Track L193.C`.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Role, TokenCount, TokenEvent, types::SessionId,
};
use flm_chat::{
    BackendTarget, ChatApp,
    app::{LocalModelMountFuture, LocalModelMounter},
};
use flm_common::{
    SamplingConfig,
    memory_budget::{ResolvedStrataResidency, StrataResidencyMode},
};
use flm_engine::{
    StreamOptions,
    strata_exec::{
        StrataEngine, StrataGenerateRequest, StrataLoadOptions, StrataSamplingParams,
        StrataSession, StrataStreamKind,
    },
};
use flm_model::strata::{
    StrataChatMessage, StrataChatRole, StrataGpuAccel, StrataReasoningEffort,
    format_strata_chat_prompt,
};
use flm_runtime::{LocalBackend, MemoryTrimLevel};
use gpu_compute::ComputeDevice;

use super::CONFIG_JSON_FILE;

const STREAM_CHANNEL_CAP: usize = 128;

type ForkPairList = Vec<(String, String)>;

pub(crate) fn lock_unpoisoned<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

#[derive(Debug, Clone)]
pub(crate) struct StrataTurnTelemetry {
    pub(crate) prompt_tokens: usize,
    pub(crate) generated_tokens: usize,
    pub(crate) ttft_ms: f64,
    pub(crate) pp_tok_s: f64,
    pub(crate) tg_tok_s: f64,
    pub(crate) gpu_dispatches_delta: u64,
    pub(crate) gpu_vram_bytes: u64,
    pub(crate) residency: ResolvedStrataResidency,
}

#[derive(Debug)]
struct StrataStreamGenHandle {
    rx: tokio::sync::mpsc::Receiver<TokenEvent>,
    cancelled: Arc<AtomicBool>,
}

impl GenerationHandle for StrataStreamGenHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.rx.recv().await })
    }

    fn abort(&mut self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

/// Real [`StrataEngine`] wrapper implementing [`InferenceBackend`] with GPU + SIMD telemetry.
#[derive(Debug)]
pub(crate) struct LiveStrataAgentBackend {
    engine: Arc<StrataEngine>,
    session: Arc<Mutex<StrataSession>>,
    gpu_device: Arc<dyn ComputeDevice>,
    model_id: String,
    caps: BackendCaps,
    default_max_tokens: usize,
    last_turn: Arc<Mutex<Option<StrataTurnTelemetry>>>,
}

impl LiveStrataAgentBackend {
    pub(crate) fn load(
        model_id: &str,
        pack_dir: &Path,
        gpu_device: Arc<dyn ComputeDevice>,
        max_context_len: usize,
        residency_mode: StrataResidencyMode,
        default_max_tokens: usize,
    ) -> Result<Arc<Self>, String> {
        let engine = StrataEngine::load(
            pack_dir,
            StrataLoadOptions {
                residency_mode,
                max_context_len,
                gpu_device: Some(Arc::clone(&gpu_device)),
                ..StrataLoadOptions::default()
            },
        )
        .map_err(|e| e.to_string())?;
        let session = engine.new_session().map_err(|e| e.to_string())?;
        let ctx_u32 = u32::try_from(engine.fit_plan().context_len)
            .map_err(|e| format!("strata context_len overflowed u32: {e}"))?;
        let has_gpu = engine
            .model()
            .gpu()
            .is_some_and(StrataGpuAccel::has_any_gpu_weights);
        let execution_path = if has_gpu {
            ExecutionPath::GpuVulkan
        } else {
            ExecutionPath::CpuReference
        };
        Ok(Arc::new(Self {
            engine: Arc::new(engine),
            session: Arc::new(Mutex::new(session)),
            gpu_device,
            model_id: model_id.to_owned(),
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(ctx_u32),
                execution_path,
            },
            default_max_tokens,
            last_turn: Arc::new(Mutex::new(None)),
        }))
    }

    pub(crate) fn has_gpu_weights(&self) -> bool {
        self.engine
            .model()
            .gpu()
            .is_some_and(StrataGpuAccel::has_any_gpu_weights)
    }

    pub(crate) fn allocated_vram_bytes(&self) -> u64 {
        self.gpu_device.memory_usage().map_or_else(
            || self.engine.fit_plan().gpu_hot_weight_budget_bytes,
            |m| m.allocated_bytes,
        )
    }

    pub(crate) fn last_turn_telemetry(&self) -> Option<StrataTurnTelemetry> {
        lock_unpoisoned(&self.last_turn).clone()
    }

    pub(crate) fn reclaim_memory(&self) -> u64 {
        self.engine.trim_memory()
    }
}

const fn map_agent_role_to_strata(role: Role) -> StrataChatRole {
    match role {
        Role::System => StrataChatRole::System,
        Role::User => StrataChatRole::User,
        Role::Assistant => StrataChatRole::Assistant,
        Role::Tool => StrataChatRole::Tool,
    }
}

fn flatten_agent_message_text(msg: &flm_agent::Message) -> String {
    let mut out = String::new();
    for part in &msg.content {
        if let ContentPart::Text(t) = part {
            out.push_str(t);
        }
    }
    out
}

fn run_strata_blocking_turn(
    engine: &StrataEngine,
    session: &Mutex<StrataSession>,
    gpu_device: &dyn ComputeDevice,
    last_turn: &Mutex<Option<StrataTurnTelemetry>>,
    prompt_ids: &[u32],
    (max_new_tokens, enable_thinking): (usize, bool),
    (tx, cancelled_bg): (&tokio::sync::mpsc::Sender<TokenEvent>, &AtomicBool),
) {
    let dispatches_before = engine
        .model()
        .gpu()
        .map_or(0, StrataGpuAccel::gpu_dispatch_count);
    let total_prompt_u32 = u32::try_from(prompt_ids.len()).expect("prompt_ids within u32");
    let mut sess = lock_unpoisoned(session);
    sess.reset();
    if let Err(err) = tx.blocking_send(TokenEvent::Prefill {
        cached_tokens: 0,
        processed_tokens: 0,
        total_tokens: total_prompt_u32,
    }) {
        tracing::trace!(error = %err, "strata stream closed before Prefill");
        return;
    }
    let gen_req = StrataGenerateRequest {
        max_new_tokens,
        sampling: StrataSamplingParams::greedy(),
        starts_in_thinking: enable_thinking,
        collect_stage_profile: false,
    };
    let result = sess.generate_tokens(prompt_ids, &gen_req, |kind, piece| {
        if cancelled_bg.load(Ordering::Acquire) {
            return false;
        }
        let ev = match kind {
            StrataStreamKind::Thinking => TokenEvent::Reasoning(piece.to_owned()),
            StrataStreamKind::Content => TokenEvent::Content(piece.to_owned()),
        };
        match tx.blocking_send(ev) {
            Ok(()) => true,
            Err(err) => {
                tracing::trace!(error = %err, "strata stream closed mid-turn");
                false
            }
        }
    });
    drop(sess);
    match result {
        Ok(out) => {
            let dispatches_after = engine
                .model()
                .gpu()
                .map_or(0, StrataGpuAccel::gpu_dispatch_count);
            let vram_bytes = gpu_device.memory_usage().map_or_else(
                || engine.fit_plan().gpu_hot_weight_budget_bytes,
                |m| m.allocated_bytes,
            );
            *lock_unpoisoned(last_turn) = Some(StrataTurnTelemetry {
                prompt_tokens: out.prompt_tokens,
                generated_tokens: out.generated_tokens,
                ttft_ms: out.ttft_ms,
                pp_tok_s: out.pp_tok_s,
                tg_tok_s: out.tg_tok_s,
                gpu_dispatches_delta: dispatches_after.saturating_sub(dispatches_before),
                gpu_vram_bytes: vram_bytes,
                residency: engine.fit_plan().residency,
            });
            if let Err(err) = tx.blocking_send(TokenEvent::Finish) {
                tracing::trace!(error = %err, "strata stream closed before Finish");
            }
        }
        Err(err) => {
            if let Err(send_err) = tx.blocking_send(TokenEvent::Error(err.to_string())) {
                tracing::trace!(error = %send_err, "strata stream closed before Error");
            }
        }
    }
}

impl InferenceBackend for LiveStrataAgentBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn default_thinking_enabled(&self) -> bool {
        false
    }

    fn streams_weights_from_storage(&self) -> Option<bool> {
        Some(self.engine.fit_plan().residency == ResolvedStrataResidency::LowRamStream)
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn measured_throughput(&self) -> Option<(f32, f32)> {
        let tel = self.last_turn_telemetry()?;
        if tel.pp_tok_s.is_finite()
            && tel.tg_tok_s.is_finite()
            && tel.pp_tok_s > 0.0
            && tel.tg_tok_s > 0.0
        {
            Some((
                flm_common::sampling::f64_to_f32_lossy(tel.pp_tok_s, 0.0),
                flm_common::sampling::f64_to_f32_lossy(tel.tg_tok_s, 0.0),
            ))
        } else {
            None
        }
    }

    fn tokenize(&self, text: &str) -> Vec<u32> {
        match self.engine.tokenizer().encode(text) {
            Ok(ids) => ids,
            Err(err) => {
                tracing::warn!(error = %err, "LiveStrataAgentBackend::tokenize failed");
                Vec::new()
            }
        }
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let engine = Arc::clone(&self.engine);
        let session = Arc::clone(&self.session);
        let gpu_device = Arc::clone(&self.gpu_device);
        let last_turn = Arc::clone(&self.last_turn);
        let fallback_max = self.default_max_tokens;
        let max_new_tokens = req
            .max_tokens
            .map_or(fallback_max, |c| (c.get() as usize).min(fallback_max))
            .max(1);
        let enable_thinking = matches!(req.enable_thinking, Some(true));
        let strata_msgs: Vec<StrataChatMessage> = req
            .messages
            .iter()
            .map(|m| StrataChatMessage {
                role: map_agent_role_to_strata(m.role),
                content: flatten_agent_message_text(m),
                reasoning_content: None,
            })
            .collect();

        Box::pin(async move {
            let prompt = format_strata_chat_prompt(
                &strata_msgs,
                enable_thinking,
                StrataReasoningEffort::Medium,
                true,
            )
            .map_err(|e| e.to_string())?;
            let prompt_ids = engine
                .tokenizer()
                .encode(&prompt)
                .map_err(|e| e.to_string())?;
            let (tx, rx) = tokio::sync::mpsc::channel(STREAM_CHANNEL_CAP);
            let cancelled = Arc::new(AtomicBool::new(false));
            let cancelled_bg = Arc::clone(&cancelled);
            let join_handle = tokio::task::spawn_blocking(move || {
                run_strata_blocking_turn(
                    &engine,
                    &session,
                    gpu_device.as_ref(),
                    &last_turn,
                    &prompt_ids,
                    (max_new_tokens, enable_thinking),
                    (&tx, &cancelled_bg),
                );
            });
            drop(join_handle);
            let handle: Box<dyn GenerationHandle> =
                Box::new(StrataStreamGenHandle { rx, cancelled });
            Ok(handle)
        })
    }
}

/// Transparent wrapper around a real GPU [`LocalBackend`] recording `fork_session_prefix` calls
/// and exposing live `Engine` / `StatsCollector` prefix-reuse counters (`0` mocks).
#[derive(Debug)]
pub(crate) struct ObservedLocalGpuBackend {
    inner: Arc<LocalBackend>,
    fork_calls: Mutex<ForkPairList>,
    warmup_calls: AtomicUsize,
}

impl ObservedLocalGpuBackend {
    pub(crate) fn load_on_gpu(
        gpu_device: Arc<dyn ComputeDevice>,
        model_id: &str,
        model_dir: &Path,
        max_context_tokens: usize,
        explicit_slots: Option<usize>,
        max_new_tokens_cap: Option<usize>,
    ) -> Result<Arc<Self>, String> {
        gpu_device.reset_transient_caches();
        let mut engine = match explicit_slots {
            Some(slots) => {
                let mut opts =
                    StreamOptions::from_core_options(&flm_common::StreamOptions::baseline());
                opts.set_explicit_slots(slots);
                flm_engine::Engine::load_with_arch_and_options(gpu_device, model_dir, None, opts)
                    .map_err(|e| e.to_string())?
            }
            None => flm_engine::Engine::load(gpu_device, model_dir).map_err(|e| e.to_string())?,
        };
        let max_pages = max_context_tokens
            .div_ceil(flm_common::policy::DEFAULT_TOKENS_PER_PAGE)
            .max(1);
        engine.policy.kv_pages = flm_common::policy::PageBudget::Auto {
            max_pages,
            tokens_per_page: flm_common::policy::DEFAULT_TOKENS_PER_PAGE,
        };
        let runtime =
            flm_runtime::Runtime::from_engine(Arc::new(engine)).map_err(|e| e.to_string())?;
        let user_sampling = SamplingConfig {
            temperature: Some(0.0),
            max_new_tokens: max_new_tokens_cap,
            ..SamplingConfig::default()
        };
        let local = LocalBackend::new(Arc::new(runtime))
            .with_model_id(model_id)
            .with_user_sampling_config(user_sampling)
            .with_max_context_override(Some(max_context_tokens));
        assert_ne!(
            InferenceBackend::caps(&local).execution_path,
            ExecutionPath::CpuReference,
            "model '{model_id}' must execute on GPU (Vulkan/WebGPU), not scalar CPU"
        );
        Ok(Arc::new(Self {
            inner: Arc::new(local),
            fork_calls: Mutex::new(Vec::new()),
            warmup_calls: AtomicUsize::new(0),
        }))
    }

    pub(crate) fn total_reused_tokens(&self) -> u64 {
        self.inner.stats_collector().total_reused_tokens()
    }

    pub(crate) fn total_prefix_divergences(&self) -> u64 {
        self.inner.stats_collector().total_prefix_divergences()
    }

    pub(crate) fn fork_call_count(&self) -> usize {
        lock_unpoisoned(&self.fork_calls).len()
    }

    pub(crate) fn warmup_call_count(&self) -> usize {
        self.warmup_calls.load(Ordering::Relaxed)
    }

    pub(crate) fn shutdown_and_reclaim(&self) {
        let trim_report = self.inner.on_trim_memory(MemoryTrimLevel::RunningCritical);
        tracing::debug!(?trim_report, "reclaimed LocalBackend memory on swap");
        let reclaimed_st = self.inner.engine().model.release_safetensors_page_cache();
        tracing::debug!(reclaimed_st, "released safetensors page cache");
        if let Some(ref store) = self.inner.engine().model.expert_store {
            let reclaimed_exp = store.release_page_cache();
            tracing::debug!(reclaimed_exp, "released expert store page cache");
        }
        self.inner.shutdown();
        *lock_unpoisoned(&self.inner.engine().model.cached_gpu_decode_state) = None;
        flm_engine::prefill::clear_gemma4_prefill_batch_pool();
        flm_engine::decode::replay::reset_decode_replay_cache();
        self.inner.engine().model.context.reset_transient_caches();
    }
}

impl InferenceBackend for ObservedLocalGpuBackend {
    fn caps(&self) -> &BackendCaps {
        InferenceBackend::caps(self.inner.as_ref())
    }

    fn default_thinking_enabled(&self) -> bool {
        InferenceBackend::default_thinking_enabled(self.inner.as_ref())
    }

    fn streams_weights_from_storage(&self) -> Option<bool> {
        InferenceBackend::streams_weights_from_storage(self.inner.as_ref())
    }

    fn preserves_historical_reasoning(&self) -> bool {
        InferenceBackend::preserves_historical_reasoning(self.inner.as_ref())
    }

    fn model_id(&self) -> &str {
        InferenceBackend::model_id(self.inner.as_ref())
    }

    fn measured_throughput(&self) -> Option<(f32, f32)> {
        InferenceBackend::measured_throughput(self.inner.as_ref())
    }

    fn count_tokens(&self, text: &str) -> Option<TokenCount> {
        InferenceBackend::count_tokens(self.inner.as_ref(), text)
    }

    fn tokenize(&self, text: &str) -> Vec<u32> {
        InferenceBackend::tokenize(self.inner.as_ref(), text)
    }

    fn snapshot_anchor(&self, session_id: &SessionId) -> Option<flm_agent::backend::PrefixAnchor> {
        InferenceBackend::snapshot_anchor(self.inner.as_ref(), session_id)
    }

    fn fork_session_prefix(&self, parent: &SessionId, child: &SessionId) -> bool {
        lock_unpoisoned(&self.fork_calls)
            .push((parent.as_str().to_owned(), child.as_str().to_owned()));
        true
    }

    fn create_yield_handler(
        &self,
        session_id: &SessionId,
    ) -> Option<Arc<dyn flm_agent::YieldHandler>> {
        InferenceBackend::create_yield_handler(self.inner.as_ref(), session_id)
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        if req.max_tokens.is_some_and(|t| t.get() == 0) {
            self.warmup_calls.fetch_add(1, Ordering::Relaxed);
        }
        InferenceBackend::generate(self.inner.as_ref(), req)
    }
}

#[derive(Debug, Clone)]
pub(crate) enum MountedLiveHandle {
    Local(Arc<ObservedLocalGpuBackend>),
    Strata(Arc<LiveStrataAgentBackend>),
}

impl MountedLiveHandle {
    fn teardown(&self) {
        match self {
            Self::Local(local) => local.shutdown_and_reclaim(),
            Self::Strata(strata) => {
                let bytes = strata.reclaim_memory();
                tracing::debug!(bytes, "reclaimed StrataEngine memory on swap");
            }
        }
    }
}

/// Real on-demand [`LocalModelMounter`] swapping GPU `LocalBackend` and `StrataEngine` checkpoints.
#[derive(Debug)]
pub(crate) struct LiveOnDemandLocalMounter {
    gpu_device: Arc<dyn ComputeDevice>,
    model_paths: HashMap<String, PathBuf>,
    max_context_tokens: usize,
    mobile_moe_slots: Option<usize>,
    strata_residency: StrataResidencyMode,
    strata_max_tokens: usize,
    pub(crate) active_handle: Mutex<Option<MountedLiveHandle>>,
    mounted_history: Mutex<Vec<String>>,
    last_strata_telemetry: Mutex<Option<StrataTurnTelemetry>>,
}

pub(crate) struct MounterConfig {
    pub(crate) gpu_device: Arc<dyn ComputeDevice>,
    pub(crate) model_paths: HashMap<String, PathBuf>,
    pub(crate) max_context_tokens: usize,
    pub(crate) mobile_moe_slots: Option<usize>,
    pub(crate) strata_residency: StrataResidencyMode,
    pub(crate) strata_max_tokens: usize,
}

impl LiveOnDemandLocalMounter {
    pub(crate) fn new(cfg: MounterConfig) -> Arc<Self> {
        Arc::new(Self {
            gpu_device: cfg.gpu_device,
            model_paths: cfg.model_paths,
            max_context_tokens: cfg.max_context_tokens,
            mobile_moe_slots: cfg.mobile_moe_slots,
            strata_residency: cfg.strata_residency,
            strata_max_tokens: cfg.strata_max_tokens,
            active_handle: Mutex::new(None),
            mounted_history: Mutex::new(Vec::new()),
            last_strata_telemetry: Mutex::new(None),
        })
    }

    fn record_outgoing_strata_telemetry(&self, outgoing: &MountedLiveHandle) {
        if let MountedLiveHandle::Strata(strata) = outgoing
            && let Some(tel) = strata.last_turn_telemetry()
        {
            *lock_unpoisoned(&self.last_strata_telemetry) = Some(tel);
        }
    }

    pub(crate) fn current_or_last_strata_telemetry(&self) -> Option<StrataTurnTelemetry> {
        if let Some(MountedLiveHandle::Strata(s)) = lock_unpoisoned(&self.active_handle).as_ref()
            && let Some(tel) = s.last_turn_telemetry()
        {
            return Some(tel);
        }
        lock_unpoisoned(&self.last_strata_telemetry).clone()
    }

    pub(crate) fn mounted_history_snapshot(&self) -> Vec<String> {
        lock_unpoisoned(&self.mounted_history).clone()
    }

    pub(crate) fn active_local_telemetry(&self) -> Option<(u64, u64, usize, usize)> {
        if let Some(MountedLiveHandle::Local(local)) = lock_unpoisoned(&self.active_handle).as_ref()
        {
            return Some((
                local.total_reused_tokens(),
                local.total_prefix_divergences(),
                local.fork_call_count(),
                local.warmup_call_count(),
            ));
        }
        None
    }

    pub(crate) fn teardown_current(&self) {
        let taken = lock_unpoisoned(&self.active_handle).take();
        if let Some(handle) = taken {
            self.record_outgoing_strata_telemetry(&handle);
            handle.teardown();
        }
        flm_chat::tier_router::global_triage_prefix_cache().clear();
        self.gpu_device.reset_transient_caches();
    }

    pub(crate) fn load_handle_blocking(
        &self,
        model_id: &str,
        dir: &Path,
    ) -> Result<(MountedLiveHandle, Arc<dyn InferenceBackend>), String> {
        if StrataEngine::is_strata_pack_dir(dir) {
            let strata = LiveStrataAgentBackend::load(
                model_id,
                dir,
                Arc::clone(&self.gpu_device),
                self.max_context_tokens,
                self.strata_residency,
                self.strata_max_tokens,
            )?;
            let dyn_b: Arc<dyn InferenceBackend> = strata.clone();
            Ok((MountedLiveHandle::Strata(strata), dyn_b))
        } else {
            let explicit_slots = self.mobile_moe_slots.filter(|&slots| {
                slots > 0
                    && match std::fs::read_to_string(dir.join(CONFIG_JSON_FILE)) {
                        Ok(s) => s.contains("moe") || s.contains("experts"),
                        Err(_err) => false,
                    }
            });
            let local = ObservedLocalGpuBackend::load_on_gpu(
                Arc::clone(&self.gpu_device),
                model_id,
                dir,
                self.max_context_tokens,
                explicit_slots,
                None,
            )?;
            let dyn_b: Arc<dyn InferenceBackend> = local.clone();
            Ok((MountedLiveHandle::Local(local), dyn_b))
        }
    }
}

#[derive(Debug)]
struct TransientUnmountedBackend {
    caps: BackendCaps,
    model_id: String,
}

impl TransientUnmountedBackend {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: false,
                max_context_length: TokenCount::new(4_096),
                execution_path: ExecutionPath::GpuVulkan,
            },
            model_id: String::new(),
        })
    }
}

impl InferenceBackend for TransientUnmountedBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async { Err("transient unmounted placeholder during swap".to_owned()) })
    }
}

impl LocalModelMounter for LiveOnDemandLocalMounter {
    fn mount_local_model<'a>(
        &'a self,
        app: &'a ChatApp,
        model_id: &'a str,
    ) -> LocalModelMountFuture<'a> {
        Box::pin(async move {
            let Some(dir) = self.model_paths.get(model_id).cloned() else {
                return Ok(false);
            };
            let placeholder: Arc<dyn InferenceBackend> = TransientUnmountedBackend::new();
            app.clear_local_backends(Arc::clone(&placeholder))?;
            app.switch_backend(BackendTarget::Local(placeholder))?;

            let prev = lock_unpoisoned(&self.active_handle).take();
            if let Some(outgoing) = prev {
                self.record_outgoing_strata_telemetry(&outgoing);
                flm_chat::tier_router::global_triage_prefix_cache().clear();
                tokio::task::spawn_blocking(move || {
                    outgoing.teardown();
                    drop(outgoing);
                })
                .await
                .map_err(|e| flm_chat::ChatError::Internal {
                    details: format!("outgoing teardown join failed: {e}"),
                })?;
            }
            self.gpu_device.reset_transient_caches();

            let mid_owned = model_id.to_owned();
            let tmp = Self::new(MounterConfig {
                gpu_device: Arc::clone(&self.gpu_device),
                model_paths: HashMap::new(),
                max_context_tokens: self.max_context_tokens,
                mobile_moe_slots: self.mobile_moe_slots,
                strata_residency: self.strata_residency,
                strata_max_tokens: self.strata_max_tokens,
            });
            let (new_handle, dyn_backend) =
                tokio::task::spawn_blocking(move || tmp.load_handle_blocking(&mid_owned, &dir))
                    .await
                    .map_err(|e| flm_chat::ChatError::Internal {
                        details: format!("mount spawn_blocking join failed: {e}"),
                    })?
                    .map_err(|details| {
                        eprintln!("[L193.C MOUNT_ERROR] model={model_id} details={details}");
                        flm_chat::ChatError::Internal { details }
                    })?;

            app.clear_local_backends(Arc::clone(&dyn_backend))?;
            app.register_local_model_backend(model_id, Arc::clone(&dyn_backend));
            app.switch_backend(BackendTarget::Local(dyn_backend))?;
            *lock_unpoisoned(&self.active_handle) = Some(new_handle);
            lock_unpoisoned(&self.mounted_history).push(model_id.to_owned());
            Ok(true)
        })
    }
}
