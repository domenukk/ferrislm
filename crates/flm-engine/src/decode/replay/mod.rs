//! Decode command replay cache and parameter decoupling (`L142.A.1`, `L172.A.1`).

#[cfg(all(not(target_arch = "wasm32"), any(feature = "vulkan", feature = "wgpu")))]
mod capture;
#[cfg(all(not(target_arch = "wasm32"), any(feature = "vulkan", feature = "wgpu")))]
mod indirect;
#[cfg(all(not(target_arch = "wasm32"), any(feature = "vulkan", feature = "wgpu")))]
mod kernels;
#[cfg(all(not(target_arch = "wasm32"), any(feature = "vulkan", feature = "wgpu")))]
mod key;
#[cfg(test)]
mod tests;
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
mod wgpu_replay;
#[cfg(all(not(target_arch = "wasm32"), any(feature = "vulkan", feature = "wgpu")))]
mod wht_indirect;

use std::{
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
    sync::{
        Arc, Mutex, MutexGuard, OnceLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

use flm_common::{Result, policy::ExecutionPolicy};
use flm_model::model::Model;
use gpu_compute::ComputeDevice;

use crate::{
    state::SessionState,
    state_machine::{DecodeStateMachine, DecodeStep},
};

const ENV_DECODE_REPLAY: &str = "FLM_DECODE_REPLAY";
const ENV_VAL_ZERO: &str = "0";
const ENV_VAL_FALSE: &str = "false";
const UNKNOWN_ARCH_NAME: &str = "unknown";
const ACTIVE_LORA_ADAPTER_ID: &str = "active_lora";

static DECODE_REPLAY_INVALIDATIONS_TOTAL: AtomicU64 = AtomicU64::new(0);
static DECODE_REPLAY_ENABLED: AtomicBool = AtomicBool::new(true);
static DECODE_REPLAY_EXPLICIT: AtomicBool = AtomicBool::new(false);
static ENV_REPLAY_OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
static LAST_STEP_RECORDED_DISPATCHES: AtomicUsize = AtomicUsize::new(0);
static LAST_STEP_SUBMISSIONS: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_SESSION_ADAPTER_ARMED: AtomicBool = AtomicBool::new(false);
static ACTIVE_SESSION_ADAPTER: Mutex<Option<AdapterSet>> = Mutex::new(None);
static GLOBAL_REPLAY_CACHE: Mutex<Option<DecodeReplayCache>> = Mutex::new(None);
#[cfg(test)]
pub(crate) static REPLAY_UNIT_TEST_MUTEX: Mutex<()> = Mutex::new(());

pub(super) fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Device-side parameter buffer holding per-token scalars (`DecodeTokenParams`).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DecodeTokenParams {
    /// Token position within the context sequence ($p$).
    pub position: u32,
    /// Number of active tokens resident in KV cache ($L$).
    pub kv_len: u32,
    /// Input token ID ($t$).
    pub token_id: u32,
    /// Sampling pseudo-random seed (low 32-bit word).
    pub seed_lo: u32,
    /// Sampling pseudo-random seed (high 32-bit word).
    pub seed_hi: u32,
    /// Indirect dispatch X dimension.
    pub indirect_grid_x: u32,
    /// Indirect dispatch Y dimension.
    pub indirect_grid_y: u32,
    /// Indirect dispatch Z dimension.
    pub indirect_grid_z: u32,
}

impl DecodeTokenParams {
    /// Constructs default parameters for a token step.
    #[must_use]
    pub const fn new(position: u32, kv_len: u32, token_id: u32, seed: u64) -> Self {
        let [b0, b1, b2, b3, b4, b5, b6, b7] = seed.to_le_bytes();
        Self {
            position,
            kv_len,
            token_id,
            seed_lo: u32::from_le_bytes([b0, b1, b2, b3]),
            seed_hi: u32::from_le_bytes([b4, b5, b6, b7]),
            indirect_grid_x: 1,
            indirect_grid_y: 1,
            indirect_grid_z: 1,
        }
    }
}

/// Strongly typed identifier for a loaded model checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct ModelId(pub String);

impl ModelId {
    /// Derive canonical identifier from model metadata and pointer address.
    #[must_use]
    pub fn for_model(model: &Model) -> Self {
        if let Some(dir) = &model.model_dir {
            return Self(dir.to_string_lossy().into_owned());
        }
        let arch = match model.config.architectures.first() {
            Some(name) => name.as_str(),
            None => UNKNOWN_ARCH_NAME,
        };
        let weights_ptr = model.word_embeddings.w_q.as_slice().as_ptr();
        Self(format!(
            "{arch}-{}-{weights_ptr:p}",
            model.config.num_hidden_layers
        ))
    }
}

/// Zero-allocation stack digest uniquely identifying a loaded [`Model`] on the replay hot path (`L176.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ModelReplayDigest(pub u64);

impl ModelReplayDigest {
    /// Compute the zero-allocation 64-bit identity digest for `model`.
    #[must_use]
    pub fn for_model(model: &Model) -> Self {
        let mut hasher = DefaultHasher::new();
        if let Some(dir) = &model.model_dir {
            dir.as_os_str().hash(&mut hasher);
        }
        let arch = match model.config.architectures.first() {
            Some(name) => name.as_str(),
            None => UNKNOWN_ARCH_NAME,
        };
        arch.hash(&mut hasher);
        (
            model.instance_id(),
            model.config.vocab_size,
            model.config.hidden_size,
            model.config.num_hidden_layers,
            model.word_embeddings.w_q.as_slice().as_ptr() as usize,
        )
            .hash(&mut hasher);
        Self(hasher.finish())
    }
}

/// Geometry and stride descriptor for streaming expert weight slots (`SlotLayout`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SlotLayout {
    /// Number of assignable expert slots.
    pub num_slots: usize,
    /// Total allocated slots including overflow zero slot.
    pub total_slots: usize,
    /// Usable byte size of one expert slot.
    pub slot_bytes: usize,
    /// Stride in bytes between adjacent slots.
    pub stride_bytes: usize,
    /// Number of backing arena chunks (`1` for single-buffer, `>= 2` for `MultiChunkSlotPool`).
    pub num_chunks: usize,
    /// Maximum number of slots packed into a single arena chunk.
    pub slots_per_chunk: usize,
}

impl SlotLayout {
    /// Derive slot layout from an optional streaming slot pool.
    #[must_use]
    pub fn from_slot_pool(slot_pool: Option<&Arc<dyn flm_stream::SlotPool>>) -> Self {
        match slot_pool {
            Some(sp) => Self {
                num_slots: sp.num_slots(),
                total_slots: sp.total_slots(),
                slot_bytes: sp.slot_bytes(),
                stride_bytes: sp.stride_bytes(),
                num_chunks: sp.num_chunks(),
                slots_per_chunk: sp.slots_per_chunk(),
            },
            None => Self::default(),
        }
    }
}

/// Set of active `LoRA` or fine-tuning adapters attached to a model (`AdapterSet`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct AdapterSet {
    /// Ordered list of active adapter identifiers.
    pub adapter_ids: Vec<String>,
    /// SHA-256 digest of active adapter parameters (`L158.C.1`).
    pub digest: [u8; 32],
}

impl AdapterSet {
    /// Constructs an adapter set from a list of identifiers.
    #[must_use]
    pub fn new(adapter_ids: Vec<String>) -> Self {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        for id in &adapter_ids {
            hasher.update((id.len() as u64).to_le_bytes());
            hasher.update(id.as_bytes());
        }
        Self {
            adapter_ids,
            digest: hasher.finalize().into(),
        }
    }

    /// Constructs an adapter set from a single adapter identifier.
    #[must_use]
    pub fn with_adapter_id(id: impl Into<String>) -> Self {
        Self::new(vec![id.into()])
    }

    /// Derive active adapter set from model state and session overrides.
    #[must_use]
    pub fn for_model(model: &Model) -> Self {
        if ACTIVE_SESSION_ADAPTER_ARMED.load(Ordering::Acquire)
            && let Some(active) = lock_unpoisoned(&ACTIVE_SESSION_ADAPTER).clone()
        {
            return active;
        }
        if model.has_active_lora() {
            Self {
                adapter_ids: vec![ACTIVE_LORA_ADAPTER_ID.to_owned()],
                digest: effective_adapter_digest_fast(model),
            }
        } else {
            Self::default()
        }
    }
}

fn update_lora_delta_sha256(
    hasher: &mut sha2::Sha256,
    delta: Option<&flm_model::modules::lora::LoraDelta>,
) {
    use sha2::Digest;
    let Some(d) = delta else {
        hasher.update([0_u8]);
        return;
    };
    hasher.update([1_u8]);
    hasher.update((d.rank as u64).to_le_bytes());
    hasher.update((d.in_features as u64).to_le_bytes());
    hasher.update((d.out_features as u64).to_le_bytes());
    hasher.update(d.scale.to_bits().to_le_bytes());
    hasher.update((d.lora_a.as_ptr() as usize as u64).to_le_bytes());
    hasher.update((d.lora_b.as_ptr() as usize as u64).to_le_bytes());
}

fn compute_model_lora_digest_zero_alloc(model: &Model) -> [u8; 32] {
    use flm_model::model::{AttentionModule, MlpModule};
    use sha2::{Digest, Sha256};

    let mut hasher = Sha256::new();
    hasher.update(ACTIVE_LORA_ADAPTER_ID.as_bytes());
    hasher.update(model.instance_id().to_le_bytes());
    update_lora_delta_sha256(&mut hasher, model.lm_head_lora.as_ref());
    for layer in &model.layers {
        match &layer.attention {
            AttentionModule::Mla(mla) => {
                for l in [
                    mla.q_b_lora.as_ref(),
                    mla.kv_b_lora.as_ref(),
                    mla.g_lora.as_ref(),
                    mla.dense_lora.as_ref(),
                ] {
                    update_lora_delta_sha256(&mut hasher, l);
                }
            }
            AttentionModule::Kda(kda) => {
                for l in [
                    kda.q_lora.as_ref(),
                    kda.k_lora.as_ref(),
                    kda.v_lora.as_ref(),
                    kda.f_lora.as_ref(),
                    kda.b_lora.as_ref(),
                    kda.g_lora.as_ref(),
                    kda.o_lora.as_ref(),
                ] {
                    update_lora_delta_sha256(&mut hasher, l);
                }
            }
            AttentionModule::Gqa(gqa) => {
                for l in [
                    gqa.q_lora.as_ref(),
                    gqa.k_lora.as_ref(),
                    gqa.v_lora.as_ref(),
                    gqa.o_lora.as_ref(),
                ] {
                    update_lora_delta_sha256(&mut hasher, l);
                }
            }
            AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => {}
        }
        match &layer.mlp {
            MlpModule::Dense(dense) => {
                for l in [
                    dense.gate_lora.as_ref(),
                    dense.up_lora.as_ref(),
                    dense.down_lora.as_ref(),
                ] {
                    update_lora_delta_sha256(&mut hasher, l);
                }
            }
            MlpModule::Moe(moe) => {
                for l in [
                    moe.shared_gate_lora.as_ref(),
                    moe.shared_up_lora.as_ref(),
                    moe.shared_down_lora.as_ref(),
                ] {
                    update_lora_delta_sha256(&mut hasher, l);
                }
                match moe.paged_lora_bank.as_ref() {
                    None => hasher.update([0_u8]),
                    Some(bank) => {
                        hasher.update([1_u8]);
                        update_lora_delta_sha256(&mut hasher, Some(&bank.router_gate_lora));
                        hasher.update((bank.expert_adapters.len() as u64).to_le_bytes());
                        for adapter in &bank.expert_adapters {
                            update_lora_delta_sha256(&mut hasher, Some(adapter));
                        }
                    }
                }
            }
        }
    }
    hasher.finalize().into()
}

/// Returns the effective SHA-256 `LoRA` adapter digest for `model` and the active session without
/// heap allocation (`L176.C.1`, `L179.A`).
#[must_use]
pub fn effective_adapter_digest_fast(model: &Model) -> [u8; 32] {
    if ACTIVE_SESSION_ADAPTER_ARMED.load(Ordering::Acquire)
        && let Some(ref active) = *lock_unpoisoned(&ACTIVE_SESSION_ADAPTER)
    {
        return active.digest;
    }
    if model.lora_adapter_digest != [0_u8; 32] {
        return model.lora_adapter_digest;
    }
    if model.has_active_lora() {
        compute_model_lora_digest_zero_alloc(model)
    } else {
        [0_u8; 32]
    }
}

/// Cache key uniquely identifying recorded decode configuration (`L142.A.1`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DecodeReplayKey {
    /// Model checkpoint identity.
    pub model_id: ModelId,
    /// Streaming expert slot pool layout.
    pub slot_layout: SlotLayout,
    /// Active adapter set.
    pub adapter_set: AdapterSet,
    /// Active execution and memory scheduling policy.
    pub policy: Option<ExecutionPolicy>,
}

impl Eq for DecodeReplayKey {}

impl Hash for DecodeReplayKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (&self.model_id, &self.slot_layout, &self.adapter_set).hash(state);
        if let Some(ref p) = self.policy {
            (p.slots, p.kv_pages, p.attention, p.quant).hash(state);
            (p.scheduling, p.floor, p.io_threads).hash(state);
        }
    }
}

/// Full topology, Split-K regime bucket, adapter, and device-buffer binding key (`L172.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ReplayGraphKey {
    /// Base model, slot layout, adapter set, and execution policy key.
    pub decode_key: DecodeReplayKey,
    /// Allocated GPU KV capacity (in tokens) when the command graph was captured.
    pub kv_capacity: usize,
    /// Attention Split-K dispatch regime bucket (`0` below 256 tokens, split count at `>= 256`).
    pub splitk_bucket: u32,
    /// Digest of bound session device buffers (`Context`, `Model`, `GpuDecodeState`, layer KV/KDA).
    pub state_binding_digest: u64,
}

impl ReplayGraphKey {
    /// Construct a [`ReplayGraphKey`] from its resolved components (`L172.A.1`).
    #[must_use]
    pub const fn new(
        decode_key: DecodeReplayKey,
        kv_capacity: usize,
        splitk_bucket: u32,
        state_binding_digest: u64,
    ) -> Self {
        Self {
            decode_key,
            kv_capacity,
            splitk_bucket,
            state_binding_digest,
        }
    }
}

/// Categorization of reasons triggering cache invalidation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvalidationReason {
    /// GPU KV cache capacity grew to accommodate larger context.
    CapacityGrowth,
    /// Execution policy altered scheduling or quantization parameters.
    PolicyChange,
    /// Active `LoRA` adapter switched or detached.
    AdapterSwitch,
    /// Slot pool geometry or capacity modified.
    SlotLayoutChange,
    /// Explicit manual cache clear.
    ManualReset,
}

/// Cache storing reusable decode command streams (`DecodeReplayCache`).
#[derive(Debug, Default)]
pub struct DecodeReplayCache {
    #[cfg(all(not(target_arch = "wasm32"), any(feature = "vulkan", feature = "wgpu")))]
    vk: capture::CacheState,
    last_invalidation: Option<InvalidationReason>,
}

impl DecodeReplayCache {
    /// Enables or disables decode command replay globally (`L176.C.1`).
    pub fn set_enabled(enabled: bool) {
        set_decode_replay_enabled(enabled);
    }

    /// Returns whether decode command replay is currently enabled (`L176.C.1`).
    #[must_use]
    pub fn is_enabled() -> bool {
        is_decode_replay_enabled()
    }

    /// Returns the most recent [`InvalidationReason`] recorded on this cache instance (`L177.A.2`).
    #[must_use]
    pub const fn last_invalidation_reason(&self) -> Option<InvalidationReason> {
        self.last_invalidation
    }

    pub(super) fn invalidate(&mut self, reason: InvalidationReason) {
        tracing::info!(?reason, "Invalidating DecodeReplayCache");
        self.last_invalidation = Some(reason);
        #[cfg(all(not(target_arch = "wasm32"), any(feature = "vulkan", feature = "wgpu")))]
        {
            self.vk.entries.clear();
            self.vk.negative_keys.clear();
            self.vk.active = None;
            if reason == InvalidationReason::ManualReset {
                self.vk.per_gpu_state.clear();
            } else if reason == InvalidationReason::CapacityGrowth {
                for (_, kv_caps) in self.vk.per_gpu_state.values_mut() {
                    *kv_caps = capture::ReplayKvCaps::default();
                }
            }
        }
        record_decode_replay_invalidation();
    }
}

/// Evicts any cached replay plans associated with `gpu_ptr` when its [`crate::state::GpuDecodeState`] drops.
pub(crate) fn evict_replay_for_gpu_state_ptr(gpu_ptr: usize) {
    #[cfg(all(not(target_arch = "wasm32"), any(feature = "vulkan", feature = "wgpu")))]
    {
        let mut cache_guard = lock_unpoisoned(&GLOBAL_REPLAY_CACHE);
        if let Some(ref mut cache) = *cache_guard {
            capture::evict_for_gpu_ptr(&mut cache.vk, gpu_ptr);
        }
    }
    #[cfg(not(all(not(target_arch = "wasm32"), any(feature = "vulkan", feature = "wgpu"))))]
    tracing::trace!(
        gpu_ptr,
        "evict_replay_for_gpu_state_ptr is a no-op without native GPU replay"
    );
}

/// Evicts any cached replay command buffers bound to `gpu_ptr` when its active `GraphWeights`
/// rebinds across base and `LoRA`/`aLoRA` overlays (`L179.A`).
pub(crate) fn invalidate_replay_for_adapter_switch(gpu_ptr: usize) {
    #[cfg(all(not(target_arch = "wasm32"), any(feature = "vulkan", feature = "wgpu")))]
    {
        let mut cache_guard = lock_unpoisoned(&GLOBAL_REPLAY_CACHE);
        if let Some(ref mut cache) = *cache_guard {
            let before = cache.vk.entries.len();
            capture::evict_for_gpu_ptr(&mut cache.vk, gpu_ptr);
            if cache.vk.entries.len() < before {
                cache.last_invalidation = Some(InvalidationReason::AdapterSwitch);
                record_decode_replay_invalidation();
            }
        }
    }
    #[cfg(not(all(not(target_arch = "wasm32"), any(feature = "vulkan", feature = "wgpu"))))]
    tracing::trace!(
        gpu_ptr,
        "invalidate_replay_for_adapter_switch is a no-op without native GPU replay"
    );
}

/// Returns the current cumulative invalidation count.
#[must_use]
pub fn decode_replay_invalidations_total() -> u64 {
    DECODE_REPLAY_INVALIDATIONS_TOTAL.load(Ordering::Relaxed)
}

/// Resets the cumulative invalidation counter to 0.
pub fn reset_decode_replay_invalidations_total() {
    DECODE_REPLAY_INVALIDATIONS_TOTAL.store(0, Ordering::Relaxed);
}

/// Atomically increments the cumulative invalidation counter.
pub fn record_decode_replay_invalidation() {
    DECODE_REPLAY_INVALIDATIONS_TOTAL.fetch_add(1, Ordering::Relaxed);
}

/// Clears the global replay cache and resets its execution statistics.
pub fn reset_decode_replay_cache() {
    let mut cache_guard = lock_unpoisoned(&GLOBAL_REPLAY_CACHE);
    if let Some(ref mut cache) = *cache_guard {
        *cache = DecodeReplayCache::default();
    }
}

/// Returns the number of dispatches newly recorded on the host in the most recent decode step.
#[must_use]
pub fn dispatches_recorded_last_step() -> usize {
    LAST_STEP_RECORDED_DISPATCHES.load(Ordering::Relaxed)
}

/// Returns the number of GPU command buffer submissions executed in the most recent decode step.
#[must_use]
pub fn submissions_last_step() -> usize {
    LAST_STEP_SUBMISSIONS.load(Ordering::Relaxed)
}

/// Records the number of GPU command buffer submissions executed during the current decode step.
pub fn record_submissions_for_step(count: usize) {
    LAST_STEP_SUBMISSIONS.store(count, Ordering::Relaxed);
}

/// Enables or disables decode command replay globally.
pub fn set_decode_replay_enabled(enabled: bool) {
    DECODE_REPLAY_EXPLICIT.store(true, Ordering::Relaxed);
    DECODE_REPLAY_ENABLED.store(enabled, Ordering::Relaxed);
}

fn cached_env_replay_override() -> Option<bool> {
    *ENV_REPLAY_OVERRIDE.get_or_init(|| match std::env::var(ENV_DECODE_REPLAY) {
        Ok(val) => {
            let trimmed = val.trim();
            Some(!(trimmed == ENV_VAL_ZERO || trimmed.eq_ignore_ascii_case(ENV_VAL_FALSE)))
        }
        Err(err) => {
            tracing::trace!(error = %err, "FLM_DECODE_REPLAY unset; using default");
            None
        }
    })
}

/// Returns whether decode command replay is currently enabled (`true` by default, `L172.A.1`, `L176.C.1`).
#[must_use]
pub fn is_decode_replay_enabled() -> bool {
    if DECODE_REPLAY_EXPLICIT.load(Ordering::Relaxed) {
        return DECODE_REPLAY_ENABLED.load(Ordering::Relaxed);
    }
    match cached_env_replay_override() {
        Some(enabled) => enabled,
        None => DECODE_REPLAY_ENABLED.load(Ordering::Relaxed),
    }
}

/// Configures an explicit active adapter set for the active session.
pub fn set_session_active_adapter(adapter: Option<AdapterSet>) {
    let armed = adapter
        .as_ref()
        .is_some_and(|a| !a.adapter_ids.is_empty() || a.digest != [0_u8; 32]);
    *lock_unpoisoned(&ACTIVE_SESSION_ADAPTER) = adapter;
    ACTIVE_SESSION_ADAPTER_ARMED.store(armed, Ordering::Release);
}

/// Returns the effective adapter set for a model and active session.
#[must_use]
pub fn effective_adapter_set(model: &Model) -> AdapterSet {
    AdapterSet::for_model(model)
}

/// Checks whether `context` is a browser WebGPU (`wasm32`) backend (`L142.A.1`, `L196.A`).
#[must_use]
pub fn is_webgpu_context(context: &dyn ComputeDevice) -> bool {
    cfg!(target_arch = "wasm32") && context.backend_kind() != gpu_compute::BackendKind::Vulkan
}

/// Returns `true` when `context` supports native decode replay (`Vulkan` or non-`wasm32` `wgpu`, `L196.A`).
#[must_use]
pub(crate) fn context_supports_decode_replay(context: &dyn ComputeDevice) -> bool {
    if is_webgpu_context(context) || context.as_any().is::<flm_ops::CpuDevice>() {
        return false;
    }
    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    if context.backend_kind() == gpu_compute::BackendKind::Vulkan
        && context.as_any().is::<gpu_compute::vulkan::Context>()
    {
        return true;
    }
    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    if context.backend_kind() == gpu_compute::BackendKind::Wgpu
        && context.as_any().is::<gpu_compute::wgpu::WgpuDevice>()
    {
        return true;
    }
    false
}

/// Checks capacity growth and invalidates the cache if an already-allocated capacity increased.
pub fn check_capacity_growth_and_invalidate(prev_cap: Option<usize>, new_cap: Option<usize>) {
    if let (Some(prev), Some(new)) = (prev_cap, new_cap)
        && prev > 0
        && new > prev
    {
        let mut cache_guard = lock_unpoisoned(&GLOBAL_REPLAY_CACHE);
        if let Some(ref mut cache) = *cache_guard {
            #[cfg(all(not(target_arch = "wasm32"), any(feature = "vulkan", feature = "wgpu")))]
            if let Some(ref agk) = cache.vk.active
                && !agk.kv_caps.should_invalidate_min_cap_growth(prev, new)
            {
                return;
            }
            cache.invalidate(InvalidationReason::CapacityGrowth);
        } else {
            drop(cache_guard);
            record_decode_replay_invalidation();
        }
    }
}

/// Evicts cached replay graphs owned by `gpu_ptr` when that session's KV capacity grows,
/// preserving replay entries belonging to other concurrent sessions.
pub fn invalidate_replay_for_session_capacity_growth(
    gpu_ptr: Option<usize>,
    prev_cap: Option<usize>,
    new_cap: Option<usize>,
) {
    let (Some(ptr), Some(prev), Some(new)) = (gpu_ptr, prev_cap, new_cap) else {
        return;
    };
    if prev == 0 || new <= prev {
        return;
    }
    #[cfg(all(not(target_arch = "wasm32"), any(feature = "vulkan", feature = "wgpu")))]
    {
        let mut cache_guard = lock_unpoisoned(&GLOBAL_REPLAY_CACHE);
        if let Some(ref mut cache) = *cache_guard {
            let before = cache.vk.entries.len();
            capture::evict_for_gpu_ptr(&mut cache.vk, ptr);
            if cache.vk.entries.len() < before {
                cache.last_invalidation = Some(InvalidationReason::CapacityGrowth);
                record_decode_replay_invalidation();
            }
        }
    }
    #[cfg(not(all(not(target_arch = "wasm32"), any(feature = "vulkan", feature = "wgpu"))))]
    tracing::trace!(
        ptr,
        prev,
        new,
        "invalidate_replay_for_session_capacity_growth is a no-op without native GPU replay"
    );
}

fn record_fallback_counts(dispatches: usize, submissions: u32) {
    LAST_STEP_RECORDED_DISPATCHES.store(dispatches.max(1), Ordering::Relaxed);
    let sub_count = match usize::try_from(submissions.max(1)) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, "submission count overflowed usize");
            1
        }
    };
    record_submissions_for_step(sub_count);
}

/// Executes a decode step with cached command replay on native Vulkan and `wgpu` backends
/// (`L172.A.1`, `L196.A`).
///
/// # Errors
/// Returns [`flm_common::Error`] if GPU capacity allocation, command capture, or replay fails.
pub fn decode_step_with_replay(
    model: &Model,
    token: u32,
    state: &mut SessionState,
    out_logits: &mut [f32],
) -> Result<()> {
    let has_unloaded_moe_experts = model
        .layers
        .iter()
        .any(|l| matches!(&l.mlp, flm_model::model::MlpModule::Moe(m) if m.experts.is_empty()));
    if model.expert_store.is_some()
        && has_unloaded_moe_experts
        && !state.is_fully_resident
        && state.slot_pool.is_none()
        && state.coordinator.is_none()
    {
        crate::decode_step_native(model, token, state, out_logits)?;
        record_fallback_counts(model.layers.len(), 1);
        return Ok(());
    }

    let mut sm = DecodeStateMachine::new(model, token, state, out_logits)?;
    #[cfg(all(not(target_arch = "wasm32"), any(feature = "vulkan", feature = "wgpu")))]
    if !sm.is_cpu_fallback
        && let Some(gpu) = sm.gpu.as_ref().map(Arc::clone)
        && capture::eligible(sm.model, sm.state, &gpu)?
    {
        let mut lock = lock_unpoisoned(&GLOBAL_REPLAY_CACHE);
        let cache = lock.get_or_insert_with(DecodeReplayCache::default);
        let outcome = capture::step_locked(cache, &mut sm, &gpu)?;
        drop(lock);
        if let capture::ReplayStepOutcome::Submitted {
            entry: in_flight_entry,
            #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
            pending_wait,
            #[cfg(not(all(feature = "wgpu", not(target_arch = "wasm32"))))]
                pending_wait: capture::PendingReplayWait::None,
        } = outcome
        {
            #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
            if let Err(err) = pending_wait.wait(sm.model) {
                drop(in_flight_entry);
                return Err(err);
            }
            let wait_res = sm.wait_token_sync();
            drop(in_flight_entry);
            return wait_res;
        }
    }
    while !sm.is_done() {
        match sm.step() {
            DecodeStep::Record(_) => sm.advance_record()?,
            DecodeStep::AwaitRouting(layer) => sm.wait_routing_sync(layer)?,
            DecodeStep::AwaitToken => sm.wait_token_sync()?,
            DecodeStep::Done(_) => break,
        }
    }
    let actual = match sm.cmd_stream.as_ref() {
        Some(cmd) => cmd.dispatch_access_log().len(),
        None => sm.model.layers.len(),
    };
    record_fallback_counts(actual, sm.submissions);
    Ok(())
}
