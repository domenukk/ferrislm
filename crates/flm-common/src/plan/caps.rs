//! Host hardware capability measurement, single-buffer ceiling calculations, and KV cache budgeting.

use core::ops::Range;

use serde::{Deserialize, Serialize};

use super::HostTier;

/// Byte width of one `f32` scalar element in GPU KV/indexer buffers (`4` bytes).
const KV_F32_ELEM_BYTES: u64 = 4;
/// Number of tensors (`K` and `V`) packed into one combined GQA GPU storage buffer (`2`).
const GQA_COMBINED_KV_TENSORS: u64 = 2;
/// Elements per GQA `Q8_0` KV quantization block (`32`).
const GQA_Q8_0_BLOCK_ELEMS: usize = 32;
/// Packed bytes per GQA `Q8_0` KV block (`36` = `4`B scale word + `32`B quants).
const GQA_Q8_0_BLOCK_BYTES: u64 = 36;
/// Elements per GQA `Q4_0` / `IQ4_NL` / `WHT-KV4` superblock (`64`).
const GQA_Q4_SUPERBLOCK_ELEMS: usize = 64;
/// Packed bytes per GQA `Q4_0` / `IQ4_NL` / `WHT-KV4` superblock (`36` = `9` `u32` words).
const GQA_Q4_SUPERBLOCK_BYTES: u64 = 36;
/// Alignment granularity (in tokens) for sliding-window GQA ring KV physical capacity (`256`).
pub const KV_RING_CAPACITY_ALIGNMENT: usize = 256;

/// Returns the smaller of `a` and `b`, ignoring a zero (unset) operand when the other is positive.
#[must_use]
pub const fn min_nonzero_u64(a: u64, b: u64) -> u64 {
    match (a, b) {
        (0, other) | (other, 0) => other,
        (lhs, rhs) => {
            if lhs < rhs {
                lhs
            } else {
                rhs
            }
        }
    }
}

/// Exact single-buffer combined `[K | V]` bytes per token for a GQA layer stored in `Q8_0`.
#[must_use]
pub const fn gqa_q8_0_combined_kv_bytes_per_token(kv_dim: usize) -> u64 {
    let blocks = kv_dim.div_ceil(GQA_Q8_0_BLOCK_ELEMS) as u64;
    blocks
        .saturating_mul(GQA_Q8_0_BLOCK_BYTES)
        .saturating_mul(GQA_COMBINED_KV_TENSORS)
}

/// Exact single-buffer combined `[K | V]` bytes per token for a GQA layer stored in `Q4_0`,
/// `IQ4_NL`, or `WHT-KV4`.
#[must_use]
pub const fn gqa_q4_combined_kv_bytes_per_token(kv_dim: usize) -> u64 {
    let blocks = kv_dim.div_ceil(GQA_Q4_SUPERBLOCK_ELEMS) as u64;
    blocks
        .saturating_mul(GQA_Q4_SUPERBLOCK_BYTES)
        .saturating_mul(GQA_COMBINED_KV_TENSORS)
}

/// Exact single-buffer combined `[K | V]` bytes per token for a GQA layer at `kv_precision`.
#[must_use]
pub const fn gqa_combined_kv_bytes_per_token(
    kv_dim: usize,
    kv_precision: crate::policy::KvPrecision,
) -> u64 {
    match kv_precision {
        crate::policy::KvPrecision::F32 => (kv_dim as u64)
            .saturating_mul(KV_F32_ELEM_BYTES)
            .saturating_mul(GQA_COMBINED_KV_TENSORS),
        crate::policy::KvPrecision::Bf16 | crate::policy::KvPrecision::Fp8E4m3 => {
            (kv_precision.bytes_for_elements(kv_dim) as u64).saturating_mul(GQA_COMBINED_KV_TENSORS)
        }
        crate::policy::KvPrecision::WhtKv4 => gqa_q4_combined_kv_bytes_per_token(kv_dim),
    }
}

/// Exact worst-case single GPU KV/indexer storage buffer bytes per token across all attention
/// layers in `layer_range` (or all layers of `spec` when `layer_range` is `None`).
///
/// Mirrors the real GPU allocations:
/// - **MLA `WhtKv4`**: `max(ceil(kv_lora_rank / 64) * 36 + qk_rope_head_dim * 2, dsa_index_head_dim * 4)`
/// - **MLA non-`WhtKv4`** (`Bf16`/`F32`/`Fp8E4m3`): `max((kv_lora_rank + qk_rope_head_dim) * 4, dsa_index_head_dim * 4)`
/// - **GQA combined `[K | V]`**: `F32` -> `8 * kv_dim`, `Bf16` -> `4 * kv_dim` (word-aligned),
///   `Fp8E4m3` -> `2 * kv_dim` (word-aligned), `WhtKv4` -> `2 * ceil(kv_dim / 64) * 36`.
#[must_use]
pub fn max_single_kv_buffer_bytes_per_token(
    spec: &crate::spec::ModelSpec,
    kv_precision: crate::policy::KvPrecision,
    dsa_index_head_dim: Option<usize>,
    layer_range: Option<Range<usize>>,
) -> u64 {
    use crate::spec::AttentionSpec;

    let dsa_bytes_per_token =
        dsa_index_head_dim.map_or(0_u64, |dim| (dim as u64).saturating_mul(KV_F32_ELEM_BYTES));
    let total_layers = spec.layers.len();
    let layers_slice = match layer_range {
        Some(range) => {
            let start = range.start.min(total_layers);
            let end = range.end.min(total_layers).max(start);
            match spec.layers.get(start..end) {
                Some(slice) => slice,
                None => &[],
            }
        }
        None => spec.layers.as_slice(),
    };
    let mut max_bytes = 0_u64;
    for plan in layers_slice {
        let Some(attn) = spec.attn_cfgs.get(plan.attn_cfg.get()) else {
            continue;
        };
        let layer_bytes = match attn {
            AttentionSpec::Mla(mla) => {
                let latent_bytes = if kv_precision == crate::policy::KvPrecision::WhtKv4 {
                    crate::policy::mla_wht_kv4_bytes_per_token(
                        mla.kv_lora_rank,
                        mla.qk_rope_head_dim,
                    ) as u64
                } else {
                    (mla.kv_lora_rank as u64)
                        .saturating_add(mla.qk_rope_head_dim as u64)
                        .saturating_mul(KV_F32_ELEM_BYTES)
                };
                latent_bytes.max(dsa_bytes_per_token)
            }
            AttentionSpec::Gqa(gqa) => {
                let kv_dim = gqa.kv_heads.get().saturating_mul(gqa.head_dim);
                gqa_combined_kv_bytes_per_token(kv_dim, kv_precision)
            }
            AttentionSpec::Kda(_) | AttentionSpec::Mamba2(_) | AttentionSpec::Rwkv7(_) => 0,
        };
        max_bytes = max_bytes.max(layer_bytes);
    }
    max_bytes
}

/// Exact worst-case single GPU KV/indexer storage buffer size in bytes for `context_tokens`,
/// respecting GQA sliding-window caps per layer.
#[must_use]
pub fn max_single_kv_buffer_bytes_for_context(
    spec: &crate::spec::ModelSpec,
    context_tokens: usize,
    kv_precision: crate::policy::KvPrecision,
    dsa_index_head_dim: Option<usize>,
    layer_range: Option<Range<usize>>,
) -> u64 {
    use crate::spec::AttentionSpec;

    let total_layers = spec.layers.len();
    let (start, end) = match layer_range {
        Some(range) => {
            let s = range.start.min(total_layers);
            let e = range.end.min(total_layers).max(s);
            (s, e)
        }
        None => (0, total_layers),
    };
    let mut max_bytes = 0_u64;
    for idx in start..end {
        let Some(plan) = spec.layers.get(idx) else {
            continue;
        };
        let Some(attn) = spec.attn_cfgs.get(plan.attn_cfg.get()) else {
            continue;
        };
        let per_tok = max_single_kv_buffer_bytes_per_token(
            spec,
            kv_precision,
            dsa_index_head_dim,
            Some(idx..idx.saturating_add(1)),
        );
        let eff_tokens = match attn {
            AttentionSpec::Gqa(gqa) => match gqa.sliding_window {
                Some(win) => {
                    let bounded = (context_tokens as u64).min(win.get() as u64);
                    if bounded == 0 {
                        0
                    } else {
                        let align = KV_RING_CAPACITY_ALIGNMENT as u64;
                        bounded.div_ceil(align).saturating_mul(align)
                    }
                }
                None => context_tokens as u64,
            },
            AttentionSpec::Mla(_) => context_tokens as u64,
            AttentionSpec::Kda(_) | AttentionSpec::Mamba2(_) | AttentionSpec::Rwkv7(_) => 0,
        };
        max_bytes = max_bytes.max(per_tok.saturating_mul(eff_tokens));
    }
    max_bytes
}

/// Measured host hardware capabilities used to derive an [`super::ExecutionPlan`] (`DESIGN.md` §1.6.4, `L41.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HostCapabilities {
    /// Measured available device memory budget for model weights and state in bytes.
    pub device_memory_bytes: u64,
    /// Maximum single storage buffer binding range supported by the device (`maxStorageBufferBindingSize`).
    pub max_storage_buffer_binding_size: u64,
    /// Maximum single buffer allocation size supported by the device (`maxBufferSize`).
    pub max_buffer_size: u64,
    /// Whether the device shares unified physical memory with the host CPU.
    pub unified_memory: bool,
}

impl HostCapabilities {
    /// Construct a new [`HostCapabilities`] from measured device parameters.
    #[must_use]
    pub const fn new(
        device_memory_bytes: u64,
        max_storage_buffer_binding_size: u64,
        max_buffer_size: u64,
        unified_memory: bool,
    ) -> Self {
        Self {
            device_memory_bytes,
            max_storage_buffer_binding_size,
            max_buffer_size,
            unified_memory,
        }
    }

    /// Construct [`HostCapabilities`] honestly from measured device memory and [`gpu_compute::caps::DeviceCaps`] (`L41.3`).
    #[must_use]
    pub const fn from_device_caps(
        device_memory_bytes: u64,
        caps: &gpu_compute::caps::DeviceCaps,
    ) -> Self {
        let max_buffer = if caps.max_buffer_size > 0 {
            caps.max_buffer_size
        } else {
            caps.max_storage_buffer_range
        };
        Self {
            device_memory_bytes,
            max_storage_buffer_binding_size: min_nonzero_u64(
                caps.max_storage_buffer_range,
                max_buffer,
            ),
            max_buffer_size: max_buffer,
            unified_memory: matches!(
                caps.upload_strategy,
                gpu_compute::caps::UploadStrategy::DirectUnified
            ),
        }
    }

    /// Effective single storage buffer limit: `min_nonzero(max_storage_buffer_binding_size, max_buffer_size)`.
    #[must_use]
    pub const fn effective_single_buffer_limit_bytes(&self) -> u64 {
        min_nonzero_u64(self.max_storage_buffer_binding_size, self.max_buffer_size)
    }

    /// Derive the [`HostTier`] corresponding to `self.device_memory_bytes`.
    #[must_use]
    pub const fn tier(&self) -> HostTier {
        HostTier::from_weight_memory_bytes(self.device_memory_bytes)
    }

    /// Override `device_memory_bytes` to simulate a target [`HostTier`] in CI matrix tests (`L41.7`).
    #[must_use]
    pub const fn with_capped_memory_tier(mut self, tier: HostTier) -> Self {
        self.device_memory_bytes = tier.representative_memory_bytes();
        self
    }

    /// Construct [`HostCapabilities`] from a probed [`crate::policy::DeviceProfile`] (`L76.E.6`).
    #[must_use]
    pub fn from_device_profile(profile: &crate::policy::DeviceProfile) -> Self {
        let max_b = if profile.limits.max_buffer_size > 0 {
            profile.limits.max_buffer_size
        } else {
            profile.limits.max_storage_buffer_range
        };
        let max_s = min_nonzero_u64(profile.limits.max_storage_buffer_range, max_b);
        let unified = matches!(
            profile.memory.architecture,
            crate::policy::MemoryArchitecture::Unified
        );
        let total = profile.memory.total_ram_bytes;
        let ceiling = total.saturating_sub(crate::memory_budget::default_host_reserve_bytes(total));
        let mem = if unified {
            if profile.memory.available_budget_bytes > 0 {
                profile.memory.available_budget_bytes.min(ceiling)
            } else {
                ceiling
            }
        } else {
            profile.memory.effective_device_local_budget_bytes()
        };
        Self::new(mem, max_s, max_b, unified)
    }

    /// Credits file-backed `mmap` (`RssFile`) and OS swap headroom on unified-memory hosts (`L165.E.2`).
    ///
    /// On unified-memory systems (Apple macOS/iOS, Linux/Android, Windows), read-only weight pages
    /// (`non_expert_resident_bytes`) are mapped via `mmap` (`RssFile`) and paged by the OS without
    /// counting against Android `RssAnon` / `lmkd` or iOS Jetsam dirty memory limits. When the host's
    /// physical budget covers the anonymous runtime floor (`kv_floor + activation_arena + io_staging + min_slots`),
    /// this credits the `mmap`-backed weight spine so `FitPlan::solve` and [`super::ExecutionPlan::derive`] step down
    /// to minimum parameters or `ExecutionClass::S` streaming rather than falsely refusing the model.
    #[must_use]
    pub fn with_mmap_swap_headroom(
        mut self,
        model: &crate::spec::ModelSpec,
        shape: &crate::policy::SessionShape,
    ) -> Self {
        if !self.unified_memory {
            return self;
        }
        let floor = crate::policy::compute_feasibility_floor(
            model,
            shape,
            crate::policy::DEFAULT_IO_THREADS,
        );
        let session_kv_bytes = (model.session_state_bytes(shape.max_context_tokens) as u64)
            .saturating_mul(shape.active_sessions.max(1) as u64);
        let prefill_scratch_bytes = (crate::memory_budget::PREFILL_CHUNK_CLASS_S_MIN as u64)
            .saturating_mul(model.dims.hidden_size as u64)
            .saturating_mul(16);
        let min_slots_bytes = if self.max_storage_buffer_binding_size >= (u64::MAX >> 2) {
            0
        } else {
            floor.min_slots_bytes
        };
        let anon_floor_bytes = floor
            .recurrent_state_bytes
            .max(session_kv_bytes.div_ceil(2))
            .saturating_add(floor.activation_arena_bytes)
            .saturating_add(floor.io_staging_bytes)
            .saturating_add(min_slots_bytes)
            .saturating_add(prefill_scratch_bytes);
        let fit_floor_bytes = floor
            .total_floor_bytes
            .saturating_add(session_kv_bytes)
            .saturating_add(prefill_scratch_bytes);
        if self.device_memory_bytes >= anon_floor_bytes
            && self.device_memory_bytes < fit_floor_bytes
        {
            self.device_memory_bytes = fit_floor_bytes;
        }
        self
    }
}

/// Measure [`HostCapabilities`] honestly from a compute `device` (`DESIGN.md` §1.6.4, `L41.3`, `L76.E.6`, `L165.E.2`).
#[must_use]
pub fn host_capabilities(device: &dyn gpu_compute::ComputeDevice) -> HostCapabilities {
    let caps = device.caps();
    let max_buffer_size = if caps.max_buffer_size > 0 {
        caps.max_buffer_size
    } else {
        caps.max_storage_buffer_range
    };
    let max_storage_buffer_binding_size =
        min_nonzero_u64(caps.max_storage_buffer_range, max_buffer_size);
    let unified_memory = caps.upload_strategy == gpu_compute::caps::UploadStrategy::DirectUnified
        || matches!(
            caps.kind_hint,
            gpu_compute::DeviceKindHint::IntegratedGpu
                | gpu_compute::DeviceKindHint::Cpu
                | gpu_compute::DeviceKindHint::VirtualGpu
        )
        || caps.architecture == gpu_compute::caps::GpuArchitecture::AppleM;
    let sys_mem = crate::sys_mem::probe_host_memory();
    let host_ram_bytes = sys_mem.map_or(crate::sys_mem::BASELINE_FALLBACK_TOTAL_RAM_BYTES, |s| {
        s.total_bytes
    });
    let host_uma_ceiling = host_ram_bytes.saturating_sub(
        crate::memory_budget::default_host_reserve_bytes(host_ram_bytes),
    );
    let device_allocated_bytes = device.memory_usage().map_or(0, |u| u.allocated_bytes);
    let use_live_available = crate::sys_mem::simulated_mem_available().is_some()
        || !unified_memory
        || !cfg!(target_os = "macos");
    let host_avail_with_model = sys_mem.map_or(host_uma_ceiling, |s| {
        if use_live_available {
            s.available_bytes
                .saturating_add(device_allocated_bytes)
                .saturating_sub(crate::memory_budget::live_headroom_bytes(
                    s.available_bytes,
                    host_ram_bytes,
                ))
                .min(host_uma_ceiling)
        } else {
            host_uma_ceiling
        }
    });
    let raw_device_memory_bytes = device
        .memory_usage()
        .and_then(|u| {
            u.available_bytes
                .filter(|&a| a > 0)
                .map(|a| a.saturating_add(u.allocated_bytes))
        })
        .unwrap_or(host_uma_ceiling);
    let gtt_spillover_bytes = if unified_memory {
        0
    } else {
        device
            .gtt_available_bytes()
            .map_or(0, |gtt| gtt.min(host_avail_with_model))
    };
    let device_memory_bytes = if unified_memory {
        host_avail_with_model
    } else {
        raw_device_memory_bytes.saturating_add(gtt_spillover_bytes)
    };
    HostCapabilities::new(
        device_memory_bytes,
        max_storage_buffer_binding_size,
        max_buffer_size,
        unified_memory,
    )
}

/// Compute the largest single buffer allocation required by `model` and `shape` (`L41.2`).
#[must_use]
pub fn max_required_single_buffer_bytes(
    model: &crate::spec::ModelSpec,
    shape: &crate::policy::SessionShape,
) -> u64 {
    max_required_single_buffer_bytes_for_kv(model, shape, crate::policy::KvPrecision::Bf16)
}

/// Compute the largest single buffer allocation for `model`, `shape`, and active `kv_precision`.
#[must_use]
pub(super) fn max_required_single_buffer_bytes_for_kv(
    model: &crate::spec::ModelSpec,
    shape: &crate::policy::SessionShape,
    kv_precision: crate::policy::KvPrecision,
) -> u64 {
    use crate::spec::{AttentionSpec, MlpSpec};

    let hidden = model.dims.hidden_size;
    let vocab_bytes = (model.dims.vocab_size as u64)
        .saturating_mul(model.quant.max_single_tensor_row_bytes(hidden) as u64);
    let bundle_bytes = model.expert_bundle_bytes() as u64;

    let mut max_layer_weight_bytes = 0_u64;
    let max_layer_kv_bytes = max_single_kv_buffer_bytes_for_context(
        model,
        shape.max_context_tokens,
        kv_precision,
        None,
        None,
    );

    for plan in &model.layers {
        if let Some(attn) = model.attn_cfgs.get(plan.attn_cfg.get()) {
            match attn {
                AttentionSpec::Gqa(gqa) => {
                    let q_dim = gqa.q_heads.get().saturating_mul(gqa.head_dim);
                    let q_bytes = (q_dim as u64)
                        .saturating_mul(model.quant.max_single_tensor_row_bytes(hidden) as u64);
                    let o_bytes = (hidden as u64)
                        .saturating_mul(model.quant.max_single_tensor_row_bytes(q_dim) as u64);
                    max_layer_weight_bytes = max_layer_weight_bytes.max(q_bytes).max(o_bytes);
                }
                AttentionSpec::Mla(mla) => {
                    let q_nope_rope = mla.qk_nope_head_dim.saturating_add(mla.qk_rope_head_dim);
                    let q_b_dim = mla.num_heads.get().saturating_mul(q_nope_rope);
                    let dim_kv_b = mla
                        .num_heads
                        .get()
                        .saturating_mul(mla.qk_nope_head_dim.saturating_add(mla.v_head_dim));
                    let v_total = mla.num_heads.get().saturating_mul(mla.v_head_dim);

                    let qb = (q_b_dim as u64).saturating_mul(
                        model.quant.max_single_tensor_row_bytes(mla.q_lora_rank) as u64,
                    );
                    let kvb = (dim_kv_b as u64).saturating_mul(
                        model.quant.max_single_tensor_row_bytes(mla.kv_lora_rank) as u64,
                    );
                    let dense = (hidden as u64)
                        .saturating_mul(model.quant.max_single_tensor_row_bytes(v_total) as u64);
                    max_layer_weight_bytes = max_layer_weight_bytes.max(qb).max(kvb).max(dense);
                }
                AttentionSpec::Kda(kda) => {
                    let conv_dim = kda.conv_dim;
                    let q_bytes = (conv_dim as u64)
                        .saturating_mul(model.quant.max_single_tensor_row_bytes(hidden) as u64);
                    let o_bytes = (hidden as u64)
                        .saturating_mul(model.quant.max_single_tensor_row_bytes(conv_dim) as u64);
                    max_layer_weight_bytes = max_layer_weight_bytes.max(q_bytes).max(o_bytes);
                }
                AttentionSpec::Mamba2(m) => {
                    let d_inner = m.num_heads.get().saturating_mul(m.head_dim);
                    let in_rows = d_inner
                        .saturating_mul(2)
                        .saturating_add(
                            m.num_heads
                                .get()
                                .saturating_mul(m.d_state)
                                .saturating_mul(2),
                        )
                        .saturating_add(m.num_heads.get());
                    let in_bytes = (in_rows as u64)
                        .saturating_mul(model.quant.max_single_tensor_row_bytes(hidden) as u64);
                    let out_bytes = (hidden as u64)
                        .saturating_mul(model.quant.max_single_tensor_row_bytes(d_inner) as u64);
                    max_layer_weight_bytes = max_layer_weight_bytes.max(in_bytes).max(out_bytes);
                }
                AttentionSpec::Rwkv7(r) => {
                    let channels = r.num_heads.get().saturating_mul(r.head_dim);
                    let proj_bytes = (channels as u64)
                        .saturating_mul(model.quant.max_single_tensor_row_bytes(hidden) as u64);
                    max_layer_weight_bytes = max_layer_weight_bytes.max(proj_bytes);
                }
            }
        }

        if let Some(mlp) = model.mlp_cfgs.get(plan.mlp_cfg.get()) {
            match mlp {
                MlpSpec::Dense(dense) => {
                    let gate = (dense.intermediate as u64)
                        .saturating_mul(model.quant.max_single_tensor_row_bytes(hidden) as u64);
                    let down = (hidden as u64).saturating_mul(
                        model.quant.max_single_tensor_row_bytes(dense.intermediate) as u64,
                    );
                    max_layer_weight_bytes = max_layer_weight_bytes.max(gate).max(down);
                }
                MlpSpec::Moe(moe) => {
                    if let Some(ref shared) = moe.shared {
                        let up = (shared.intermediate as u64)
                            .saturating_mul(model.quant.max_single_tensor_row_bytes(hidden) as u64);
                        let down = (hidden as u64).saturating_mul(
                            model.quant.max_single_tensor_row_bytes(shared.intermediate) as u64,
                        );
                        max_layer_weight_bytes = max_layer_weight_bytes.max(up).max(down);
                    }
                }
            }
        }
    }

    vocab_bytes
        .max(bundle_bytes)
        .max(max_layer_weight_bytes)
        .max(max_layer_kv_bytes)
}

/// Compute the largest single storage buffer binding required by `model` and `shape` (`L41.2`).
///
/// Unlike [`max_required_single_buffer_bytes`], full `QuantLinear` weight matrices (such as
/// `lm_head` and layer projections) are tiled across row blocks via `BindingSlice` whenever they
/// exceed `max_storage_buffer_range`, so only a single weight row, an expert bundle, and a single
/// layer's KV buffer must fit within `caps.max_storage_buffer_binding_size`.
#[must_use]
pub fn max_required_single_binding_bytes(
    model: &crate::spec::ModelSpec,
    shape: &crate::policy::SessionShape,
) -> u64 {
    max_required_single_binding_bytes_for_kv(model, shape, crate::policy::KvPrecision::Bf16)
}

/// Compute the largest single storage buffer binding for `model`, `shape`, and `kv_precision`.
#[must_use]
pub(super) fn max_required_single_binding_bytes_for_kv(
    model: &crate::spec::ModelSpec,
    shape: &crate::policy::SessionShape,
    kv_precision: crate::policy::KvPrecision,
) -> u64 {
    use crate::spec::{AttentionSpec, MlpSpec};

    let hidden = model.dims.hidden_size;
    let bundle_bytes = model.expert_bundle_bytes() as u64;
    let mut max_weight_row_bytes = model.quant.max_single_tensor_row_bytes(hidden) as u64;
    let max_layer_kv_bytes = max_single_kv_buffer_bytes_for_context(
        model,
        shape.max_context_tokens,
        kv_precision,
        None,
        None,
    );

    for plan in &model.layers {
        if let Some(attn) = model.attn_cfgs.get(plan.attn_cfg.get()) {
            match attn {
                AttentionSpec::Gqa(gqa) => {
                    let q_dim = gqa.q_heads.get().saturating_mul(gqa.head_dim);
                    let q_row = model.quant.max_single_tensor_row_bytes(q_dim) as u64;
                    max_weight_row_bytes = max_weight_row_bytes.max(q_row);
                }
                AttentionSpec::Mla(mla) => {
                    let v_total = mla.num_heads.get().saturating_mul(mla.v_head_dim);
                    let q_lora_row =
                        model.quant.max_single_tensor_row_bytes(mla.q_lora_rank) as u64;
                    let kv_lora_row =
                        model.quant.max_single_tensor_row_bytes(mla.kv_lora_rank) as u64;
                    let dense_row = model.quant.max_single_tensor_row_bytes(v_total) as u64;
                    max_weight_row_bytes = max_weight_row_bytes
                        .max(q_lora_row)
                        .max(kv_lora_row)
                        .max(dense_row);
                }
                AttentionSpec::Kda(kda) => {
                    let conv_row = model.quant.max_single_tensor_row_bytes(kda.conv_dim) as u64;
                    max_weight_row_bytes = max_weight_row_bytes.max(conv_row);
                }
                AttentionSpec::Mamba2(m) => {
                    let d_inner = m.num_heads.get().saturating_mul(m.head_dim);
                    let row = model.quant.max_single_tensor_row_bytes(d_inner) as u64;
                    max_weight_row_bytes = max_weight_row_bytes.max(row);
                }
                AttentionSpec::Rwkv7(r) => {
                    let channels = r.num_heads.get().saturating_mul(r.head_dim);
                    let row = model.quant.max_single_tensor_row_bytes(channels) as u64;
                    max_weight_row_bytes = max_weight_row_bytes.max(row);
                }
            }
        }

        if let Some(mlp) = model.mlp_cfgs.get(plan.mlp_cfg.get()) {
            match mlp {
                MlpSpec::Dense(dense) => {
                    let down_row =
                        model.quant.max_single_tensor_row_bytes(dense.intermediate) as u64;
                    max_weight_row_bytes = max_weight_row_bytes.max(down_row);
                }
                MlpSpec::Moe(moe) => {
                    if let Some(ref shared) = moe.shared {
                        let down_row =
                            model.quant.max_single_tensor_row_bytes(shared.intermediate) as u64;
                        max_weight_row_bytes = max_weight_row_bytes.max(down_row);
                    }
                }
            }
        }
    }

    bundle_bytes
        .max(max_layer_kv_bytes)
        .max(max_weight_row_bytes)
}

/// Compute the allocated byte budget for the Key/Value cache.
#[must_use]
pub fn compute_kv_budget_bytes(
    model: &crate::spec::ModelSpec,
    policy: &crate::policy::ExecutionPolicy,
    shape: &crate::policy::SessionShape,
) -> u64 {
    use crate::spec::AttentionSpec;

    let kv_precision = policy.quant.kv;
    let total_paged_tokens = (policy.kv_pages.max_pages() as u64)
        .saturating_mul(policy.kv_pages.tokens_per_page() as u64);
    let mut paged_kv_bytes = 0_u64;
    for layer_plan in &model.layers {
        if let Some(attn) = model.attn_cfgs.get(layer_plan.attn_cfg.get()) {
            match attn {
                AttentionSpec::Gqa(gqa) => {
                    let tokens = match gqa.sliding_window {
                        Some(w) => {
                            let bounded = (w.get() as u64).min(total_paged_tokens);
                            if bounded == 0 {
                                0
                            } else {
                                let align = KV_RING_CAPACITY_ALIGNMENT as u64;
                                bounded.div_ceil(align).saturating_mul(align)
                            }
                        }
                        None => total_paged_tokens,
                    };
                    let kv_dim = gqa.kv_heads.get().saturating_mul(gqa.head_dim);
                    let per_tok_bytes =
                        (kv_precision.bytes_for_elements(kv_dim) as u64).saturating_mul(2);
                    let layer_bytes = per_tok_bytes.saturating_mul(tokens);
                    paged_kv_bytes = paged_kv_bytes.saturating_add(layer_bytes);
                }
                AttentionSpec::Mla(mla) => {
                    let per_tok_bytes = if kv_precision == crate::policy::KvPrecision::WhtKv4 {
                        crate::policy::mla_wht_kv4_bytes_per_token(
                            mla.kv_lora_rank,
                            mla.qk_rope_head_dim,
                        ) as u64
                    } else {
                        (kv_precision
                            .bytes_for_elements(mla.kv_lora_rank)
                            .saturating_add(kv_precision.bytes_for_elements(mla.qk_rope_head_dim)))
                            as u64
                    };
                    let layer_bytes = per_tok_bytes.saturating_mul(total_paged_tokens);
                    paged_kv_bytes = paged_kv_bytes.saturating_add(layer_bytes);
                }
                AttentionSpec::Kda(_) | AttentionSpec::Mamba2(_) | AttentionSpec::Rwkv7(_) => {}
            }
        }
    }
    let recurrent_bytes =
        (model.recurrent_state_bytes() as u64).saturating_mul(shape.active_sessions as u64);
    paged_kv_bytes.saturating_add(recurrent_bytes)
}
