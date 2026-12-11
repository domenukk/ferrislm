//! Compacted GPU CSR-bucketed MoE prefill kernels (`moe_csr.tmpl.wgsl`, `L192.A`).
//!
//! Eliminates empty-bucket workgroup launches and minimizes `var<workgroup>` storage across
//! Vulkan, native `wgpu`/Metal, and browser `wasm32` WebGPU:
//! - [`compile_moe_csr_build_buckets_kernel`]: builds CSR `bucket_offsets[0..=E]`,
//!   `token_slot_indices[0..M*top_k]`, compacted non-empty `active_tiles` (`(expert_id, valid_m,
//!   csr_start)`), and exact 3-word `DispatchIndirectArgs` for both `gate+up` and `down` on GPU
//!   with zero host readback (`512` / `1,024` / `2,048` B workgroup storage for `E <= 128 / 256 / 512`).
//! - [`compile_gather_qmm_csr_swiglu_kernel`]: fused `SiLU(x @ W_gate^T) * (x @ W_up^T)` over
//!   compacted active M-tiles via `dispatch_indirect` (`2,128` B workgroup storage, `0` B weight LDS).
//! - [`compile_gather_qmm_csr_kernel`]: compacted single-projection CSR 4-bit GEMM (`down_proj`
//!   and unpacked `SeparateF32` `gate`/`up`) via `dispatch_indirect` (`2,128` B workgroup storage).
//! - [`compile_moe_csr_filter_chunk_tiles_kernel`]: zero-workgroup-memory (`0` B) per-chunk active
//!   tile + indirect grid filter for `MultiChunkSlotPool` prefill.

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_common::{Error, Result};
use gpu_compute::{Binding, CommandStream, ComputeDevice, ComputeKernel, Dispatch, KernelId};

/// Maximum routed expert count supported by on-device GPU CSR bucket compaction (`L192.A`).
pub const MOE_CSR_MAX_EXPERTS: usize = 512;

/// Token tile height (`M`) of compacted CSR MoE GEMM workgroups (`L192.A`).
pub const MOE_CSR_TILE_M: u32 = 16;

/// Output-feature tile width (`N`) of compacted CSR MoE GEMM workgroups (`L192.A`).
pub const MOE_CSR_TILE_N: u32 = 32;

/// Reduction tile depth (`K`) staged in `sh_csr_x` per CSR MoE GEMM step (`L192.A`).
pub const MOE_CSR_TILE_K: u32 = 32;

/// Workgroup size of `moe_csr_build_buckets_kernel`.
pub const MOE_CSR_BUILD_WORKGROUP_SIZE: u32 = 256;

/// Workgroup size of `gather_qmm_csr_4bit_kernel` and `gather_qmm_csr_swiglu_4bit_kernel`.
pub const MOE_CSR_QMM_WORKGROUP_SIZE: u32 = 128;

/// WebGPU maximum workgroups per dispatch dimension (`maxComputeWorkgroupsPerDimension = 65535`).
pub const MOE_CSR_MAX_WG_PER_DIM: u32 = 65_535;

/// Number of `u32` words stored per compacted [`MoeCsrActiveTile`] in `active_tiles`.
pub const MOE_CSR_WORDS_PER_ACTIVE_TILE: usize = 2;

/// Number of `u32` words written into `indirect_args` (`[gu_x, gu_y, gu_z, dn_x, dn_y, dn_z, active_tiles, active_experts]`).
pub const MOE_CSR_INDIRECT_WORDS: usize = 8;

/// Byte offset of `[gate_up_x, gate_up_y, gate_up_z]` in `indirect_args`.
pub const MOE_CSR_GATE_UP_INDIRECT_OFFSET_BYTES: u64 = 0;

/// Byte offset of `[down_x, down_y, down_z]` in `indirect_args` (`3 * size_of::<u32>()`).
pub const MOE_CSR_DOWN_INDIRECT_OFFSET_BYTES: u64 = 12;

/// Word index of `active_tile_count` inside `indirect_args`.
pub const MOE_CSR_ACTIVE_TILES_WORD_INDEX: usize = 6;

/// Word index of `active_expert_count` inside `indirect_args`.
pub const MOE_CSR_ACTIVE_EXPERTS_WORD_INDEX: usize = 7;

/// Exact static `var<workgroup>` byte footprint of `gather_qmm_csr_4bit_kernel` and
/// `gather_qmm_csr_swiglu_4bit_kernel` (`sh_csr_x[128 * 16] + sh_csr_slots[16 * 4] + sh_csr_meta[16] = 2,128` B).
pub const MOE_CSR_QMM_WORKGROUP_BYTES: usize = 2_128;

/// Exact static `var<workgroup>` byte footprint of `moe_csr_filter_chunk_tiles_kernel` (`0` B).
pub const MOE_CSR_FILTER_WORKGROUP_BYTES: usize = 0;

/// Kernel ID for `moe_csr_build_buckets_kernel` (`MODE = 1`).
pub const ID_MOE_CSR_BUILD_BUCKETS: KernelId = KernelId::new("moe_csr_build_buckets");
/// Kernel ID for `gather_qmm_csr_4bit_kernel` (`MODE = 2`).
pub const ID_GATHER_QMM_CSR_4BIT: KernelId = KernelId::new("gather_qmm_csr_4bit");
/// Kernel ID for `gather_qmm_csr_swiglu_4bit_kernel` (`MODE = 3`).
pub const ID_GATHER_QMM_CSR_SWIGLU_4BIT: KernelId = KernelId::new("gather_qmm_csr_swiglu_4bit");
/// Kernel ID for `moe_csr_filter_chunk_tiles_kernel` (`MODE = 4`).
pub const ID_MOE_CSR_FILTER_CHUNK_TILES: KernelId = KernelId::new("moe_csr_filter_chunk_tiles");

const MODE_BUILD_BUCKETS: u32 = 1;
const MODE_CSR_QMM: u32 = 2;
const MODE_CSR_FUSED_SWIGLU: u32 = 3;
const MODE_FILTER_CHUNK_TILES: u32 = 4;

const ENTRY_BUILD_BUCKETS: &str = "moe_csr_build_buckets_kernel";
const ENTRY_CSR_QMM: &str = "gather_qmm_csr_4bit_kernel";
const ENTRY_CSR_FUSED_SWIGLU: &str = "gather_qmm_csr_swiglu_4bit_kernel";
const ENTRY_FILTER_CHUNK_TILES: &str = "moe_csr_filter_chunk_tiles_kernel";

const DEFAULT_QUANT_GROUP_SIZE: u32 = 64;
const TILE_EXPERT_MASK: u32 = 0xFFFF;
const TILE_COUNT_SHIFT: u32 = 16;
const BYTES_PER_U32: usize = size_of::<u32>();
const ROUTER_GROUP_SCRATCH_BYTES: usize = 32 * BYTES_PER_U32 + BYTES_PER_U32;
const ERR_CACHE_POISONED: &str = "MoE CSR kernel cache poisoned";
const ERR_INVALID_GROUP_SIZE: &str = "MoE CSR requires group_size in {32, 64}";
const ERR_INDIRECT_WORDS_SHORT: &str = "MoE CSR indirect_args buffer shorter than 8 u32 words";

/// Specialized expert-count tier bounding `var<workgroup>` histogram and router arrays (`L192.A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MoeCsrExpertCap {
    /// Models with `1..=128` experts (`edge0-8b`, `Qwen3-MoE-128`): `512` B bucket-build LDS.
    E128,
    /// Models with `129..=256` experts (`edge0-35b`, `DeepSeek-V3`): `1,024` B bucket-build LDS.
    E256,
    /// Models with `257..=512` experts (`Qwen3.5-397B`): `2,048` B bucket-build LDS.
    E512,
}

impl MoeCsrExpertCap {
    /// Selects the tightest expert-capacity tier supporting `num_experts` (`1..=512`).
    #[must_use]
    pub const fn for_num_experts(num_experts: usize) -> Option<Self> {
        if num_experts == 0 || num_experts > MOE_CSR_MAX_EXPERTS {
            None
        } else if num_experts <= 128 {
            Some(Self::E128)
        } else if num_experts <= 256 {
            Some(Self::E256)
        } else {
            Some(Self::E512)
        }
    }

    /// Numeric `MAX_EXPERTS` specialization parameter (`128`, `256`, or `512`).
    #[must_use]
    pub const fn max_experts_u32(self) -> u32 {
        match self {
            Self::E128 => 128,
            Self::E256 => 256,
            Self::E512 => 512,
        }
    }

    /// Exact static `var<workgroup>` footprint (bytes) of `moe_csr_build_buckets_kernel`.
    #[must_use]
    pub const fn build_workgroup_bytes(self) -> usize {
        (self.max_experts_u32() as usize) * BYTES_PER_U32
    }

    /// Exact static `var<workgroup>` footprint (bytes) of `moe_batched_router_topk_kernel`.
    #[must_use]
    pub const fn router_workgroup_bytes(self) -> usize {
        2 * (self.max_experts_u32() as usize) * BYTES_PER_U32 + ROUTER_GROUP_SCRATCH_BYTES
    }
}

/// Decoded compacted non-empty CSR M-tile descriptor (`L192.A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeCsrActiveTile {
    /// Routed expert ID (`0..num_experts`).
    pub expert_id: u32,
    /// Starting offset inside `token_slot_indices`.
    pub tile_start: u32,
    /// Number of valid routed `(token, slot)` entries in this tile (`1..=MOE_CSR_TILE_M`).
    pub tile_count: u32,
}

impl MoeCsrActiveTile {
    /// Encodes this descriptor into the 2-word `[expert_id | (tile_count << 16), tile_start]` layout.
    #[must_use]
    pub const fn encode_pair(self) -> [u32; 2] {
        [
            (self.expert_id & TILE_EXPERT_MASK) | (self.tile_count << TILE_COUNT_SHIFT),
            self.tile_start,
        ]
    }

    /// Decodes a 2-word entry written by `moe_csr_build_buckets_kernel`.
    #[must_use]
    pub const fn decode_pair(word0: u32, word1: u32) -> Self {
        Self {
            expert_id: word0 & TILE_EXPERT_MASK,
            tile_start: word1,
            tile_count: word0 >> TILE_COUNT_SHIFT,
        }
    }
}

/// Decoded 8-word GPU `indirect_args` buffer produced by `moe_csr_build_buckets_kernel` (`L192.A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeCsrIndirectSummary {
    /// Indirect workgroup grid `[x, y, z]` for `gate` / `up` / fused `gate+up+SwiGLU`.
    pub gate_up_grid: [u32; 3],
    /// Indirect workgroup grid `[x, y, z]` for `down_proj`.
    pub down_grid: [u32; 3],
    /// Exact number of compacted non-empty M-tiles (`sum_{count[e] > 0} ceil(count[e] / TILE_M)`).
    pub active_tile_count: u32,
    /// Exact number of non-empty expert buckets (`|{e : count[e] > 0}|`).
    pub active_expert_count: u32,
}

impl MoeCsrIndirectSummary {
    /// Parses the 8-word `indirect_args` slice read back from GPU in diagnostics or tests.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `words.len() < MOE_CSR_INDIRECT_WORDS`.
    pub fn from_words(words: &[u32]) -> Result<Self> {
        let &[g0, g1, g2, d0, d1, d2, tiles, experts, ..] = words else {
            return Err(Error::InvalidShape(format!(
                "{ERR_INDIRECT_WORDS_SHORT}: got {}",
                words.len()
            )));
        };
        Ok(Self {
            gate_up_grid: [g0, g1, g2],
            down_grid: [d0, d1, d2],
            active_tile_count: tiles,
            active_expert_count: experts,
        })
    }
}

/// Tight global upper bound on non-empty [`MOE_CSR_TILE_M`]-tiles across all possible routing
/// distributions for `(num_tokens, top_k, num_experts)` (`L192.A`).
///
/// For `R = num_tokens * top_k` and `K_max = min(R, num_experts)`, every distribution satisfies
/// `sum_{count[e] > 0} ceil(count[e] / TILE_M) <= K_max + (R - K_max) / TILE_M`.
/// For example, `M = 4, top_k = 8, E = 128` yields `32` (never exceeding `M * top_k`), and
/// `M = 512, top_k = 8, E = 256` yields `496` (`3,968` bytes of `active_tiles` storage).
#[must_use]
pub const fn max_csr_active_tiles(num_tokens: usize, top_k: usize, num_experts: usize) -> usize {
    if num_tokens == 0 || top_k == 0 || num_experts == 0 {
        return 0;
    }
    let total_routes = num_tokens.saturating_mul(top_k);
    let max_non_empty = if total_routes < num_experts {
        total_routes
    } else {
        num_experts
    };
    let remaining = total_routes.saturating_sub(max_non_empty);
    max_non_empty.saturating_add(remaining.div_euclid(MOE_CSR_TILE_M as usize))
}

/// Exact CPU reference computing `(bucket_offsets, token_slot_indices, active_tiles)` for
/// verification against `moe_csr_build_buckets_kernel` (`L192.A`).
#[must_use]
pub fn compute_csr_buckets_and_tiles_cpu(
    selected_indices: &[u32],
    num_tokens: usize,
    top_k: usize,
    router_tok_stride: usize,
    num_experts: usize,
) -> (Vec<u32>, Vec<u32>, Vec<MoeCsrActiveTile>) {
    let n_exp = num_experts.min(MOE_CSR_MAX_EXPERTS);
    if num_tokens == 0 || top_k == 0 || n_exp == 0 {
        return (vec![0u32; n_exp + 1], Vec::new(), Vec::new());
    }
    let stride = router_tok_stride.max(top_k);
    let mut counts = vec![0u32; n_exp];
    for tok in 0..num_tokens {
        for slot in 0..top_k {
            if let Some(&exp_u32) = selected_indices.get(tok * stride + slot)
                && let Some(c) = counts.get_mut(exp_u32 as usize)
            {
                *c = c.saturating_add(1);
            }
        }
    }
    let mut offsets = Vec::with_capacity(n_exp + 1);
    let mut heads = Vec::with_capacity(n_exp);
    let mut active_tiles = Vec::new();
    let mut running = 0u32;
    for (e, &cnt) in counts.iter().enumerate() {
        offsets.push(running);
        heads.push(running);
        if cnt > 0
            && let Ok(exp_id) = u32::try_from(e)
        {
            let mut off = 0u32;
            while off < cnt {
                let valid_m = MOE_CSR_TILE_M.min(cnt - off);
                active_tiles.push(MoeCsrActiveTile {
                    expert_id: exp_id,
                    tile_start: running + off,
                    tile_count: valid_m,
                });
                off += MOE_CSR_TILE_M;
            }
        }
        running = running.saturating_add(cnt);
    }
    offsets.push(running);
    let mut token_slots = vec![0u32; num_tokens * top_k];
    for tok in 0..num_tokens {
        for slot in 0..top_k {
            if let Some(&exp_u32) = selected_indices.get(tok * stride + slot)
                && let Some(head) = heads.get_mut(exp_u32 as usize)
            {
                let dst = *head as usize;
                *head = head.saturating_add(1);
                if let Some(out) = token_slots.get_mut(dst)
                    && let Ok(route_u32) = u32::try_from(tok * top_k + slot)
                {
                    *out = route_u32;
                }
            }
        }
    }
    (offsets, token_slots, active_tiles)
}

/// Push constants for `moe_csr_build_buckets_kernel` (`MODE = 1`, `L192.A`).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MoeCsrBuildBucketsParams {
    /// Number of tokens in the macro-block (`M`).
    pub num_tokens: u32,
    /// Routed experts per token (`top_k`).
    pub top_k: u32,
    /// Total routed experts in the layer (`E <= 512`).
    pub num_experts: u32,
    /// Element stride between consecutive tokens in `selected_indices`.
    pub router_tok_stride: u32,
    /// Output N-tile blocks (`inter_dim.div_ceil(MOE_CSR_TILE_N)`) for `gate`/`up`/fused SwiGLU.
    pub gate_up_n_blocks: u32,
    /// Output N-tile blocks (`hidden_dim.div_ceil(MOE_CSR_TILE_N)`) for `down_proj`.
    pub down_n_blocks: u32,
    /// Maximum tile descriptors writable into `active_tiles`.
    pub max_active_tiles: u32,
    /// Explicit 16-byte alignment padding (`0`).
    pub pad0: u32,
}

/// Push constants for `gather_qmm_csr_4bit_kernel` (`MODE = 2`, `L192.A`).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GatherQmmCsrParams {
    /// Output rows per expert (`N`).
    pub out_features: u32,
    /// Input columns per expert (`K`).
    pub in_features: u32,
    /// Routed experts per token (`top_k`).
    pub top_k: u32,
    /// Total routed experts in the layer (`E`).
    pub num_experts: u32,
    /// `1` when `in_x` is indexed by `token_slot / top_k` (`gate`/`up`), `0` for `token_slot` (`down`).
    pub input_is_token: u32,
    /// Slot-pool overflow sentinel (`total_slots`) or `num_experts` for flat weights.
    pub overflow_slot_idx: u32,
    /// Layer index into `expert_to_slot_buf` LUT.
    pub layer_idx: u32,
    /// Per-layer stride in `expert_to_slot_buf` (`0` for flat indexing).
    pub lut_stride: u32,
    /// Slots per chunk in a multi-chunk `SlotPool`.
    pub slots_per_chunk: u32,
    /// Word stride between slots in `SlotPool` arena (`0` for flat stacked weights).
    pub slot_stride_words: u32,
    /// Projection `w_q` word offset inside a slot bundle.
    pub proj_w_offset_words: u32,
    /// Projection `scales` byte offset inside a slot bundle.
    pub proj_s_offset_bytes: u32,
    /// Projection `biases` byte offset inside a slot bundle.
    pub proj_b_offset_bytes: u32,
    /// First global slot owned by this chunk window.
    pub window_base_slot: u32,
    /// Number of slots owned by this chunk window.
    pub window_slot_count: u32,
    /// `1` on single-chunk or first multi-chunk pass to zero soft-miss unmapped routes.
    pub zero_unmapped: u32,
}

/// Push constants for fused `gather_qmm_csr_swiglu_4bit_kernel` (`MODE = 3`, `L192.A`).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GatherQmmCsrSwigluParams {
    /// Intermediate features per expert (`N = moe_intermediate_size`).
    pub out_features: u32,
    /// Hidden features per token (`K = hidden_size`).
    pub in_features: u32,
    /// Routed experts per token (`top_k`).
    pub top_k: u32,
    /// Total routed experts in the layer (`E`).
    pub num_experts: u32,
    /// Slot-pool overflow sentinel (`total_slots`) or `num_experts` for flat weights.
    pub overflow_slot_idx: u32,
    /// Layer index into `expert_to_slot_buf` LUT.
    pub layer_idx: u32,
    /// Per-layer stride in `expert_to_slot_buf` (`0` for flat indexing).
    pub lut_stride: u32,
    /// Word stride between slots in `SlotPool` arena (`0` for flat stacked weights).
    pub slot_stride_words: u32,
    /// `gate_proj` `w_q` word offset inside a slot bundle.
    pub gate_w_offset_words: u32,
    /// `gate_proj` `scales` byte offset inside a slot bundle.
    pub gate_s_offset_bytes: u32,
    /// `gate_proj` `biases` byte offset inside a slot bundle.
    pub gate_b_offset_bytes: u32,
    /// `up_proj` `w_q` word offset inside a slot bundle.
    pub up_w_offset_words: u32,
    /// `up_proj` `scales` byte offset inside a slot bundle.
    pub up_s_offset_bytes: u32,
    /// `up_proj` `biases` byte offset inside a slot bundle.
    pub up_b_offset_bytes: u32,
    /// First global slot owned by this chunk window.
    pub window_base_slot: u32,
    /// Number of slots owned by this chunk window.
    pub window_slot_count: u32,
    /// `1` on single-chunk or first multi-chunk pass to zero soft-miss unmapped routes.
    pub zero_unmapped: u32,
    /// Explicit alignment padding (`0`).
    pub pad0: u32,
}

/// Push constants for `moe_csr_filter_chunk_tiles_kernel` (`MODE = 4`, `L192.A`).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MoeCsrFilterChunkParams {
    /// Total routed experts in the layer (`E`).
    pub num_experts: u32,
    /// Output N-tile blocks (`inter_dim.div_ceil(MOE_CSR_TILE_N)`) for `gate+up`.
    pub gate_up_n_blocks: u32,
    /// Output N-tile blocks (`hidden_dim.div_ceil(MOE_CSR_TILE_N)`) for `down_proj`.
    pub down_n_blocks: u32,
    /// Maximum tile descriptors writable into `active_tiles`.
    pub max_active_tiles: u32,
    /// Layer index into `expert_to_slot_buf` LUT.
    pub layer_idx: u32,
    /// Per-layer stride in `expert_to_slot_buf`.
    pub lut_stride: u32,
    /// First global slot owned by this chunk window.
    pub window_base_slot: u32,
    /// Number of slots owned by this chunk window.
    pub window_slot_count: u32,
    /// Slot-pool overflow sentinel (`total_slots`).
    pub overflow_slot_idx: u32,
    /// `1` on the first active chunk to include soft-miss globally unmapped routes for zeroing.
    pub zero_unmapped: u32,
    /// Explicit alignment padding (`0`).
    pub pad0: u32,
    /// Explicit alignment padding (`0`).
    pub pad1: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MoeCsrCacheKey {
    mode: u32,
    group_size: u32,
    max_experts: u32,
    with_slot_pool: bool,
    packed_sb: bool,
}

struct CachedMoeCsrKernel {
    device: Weak<dyn ComputeDevice>,
    key: MoeCsrCacheKey,
    kernel: Arc<dyn ComputeKernel>,
}

fn validate_group_size(group_size: u32) -> Result<u32> {
    if group_size == 32 || group_size == 64 {
        Ok(group_size)
    } else {
        Err(Error::Config(format!(
            "{ERR_INVALID_GROUP_SIZE}: got {group_size}"
        )))
    }
}

fn compile_moe_csr_cached(
    device: &Arc<dyn ComputeDevice>,
    key: MoeCsrCacheKey,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: OnceLock<Mutex<Vec<CachedMoeCsrKernel>>> = OnceLock::new();
    let mutex = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    {
        let mut guard = mutex
            .lock()
            .map_err(|e| Error::Compute(format!("{ERR_CACHE_POISONED}: {e}")))?;
        guard.retain(|e| e.device.strong_count() > 0);
        if let Some(hit) = guard
            .iter()
            .find(|e| e.key == key && e.device.upgrade().is_some_and(|d| Arc::ptr_eq(&d, device)))
        {
            return Ok(Arc::clone(&hit.kernel));
        }
    }

    let (id, entry) = match key.mode {
        MODE_BUILD_BUCKETS => (ID_MOE_CSR_BUILD_BUCKETS, ENTRY_BUILD_BUCKETS),
        MODE_CSR_QMM => (ID_GATHER_QMM_CSR_4BIT, ENTRY_CSR_QMM),
        MODE_CSR_FUSED_SWIGLU => (ID_GATHER_QMM_CSR_SWIGLU_4BIT, ENTRY_CSR_FUSED_SWIGLU),
        _ => (ID_MOE_CSR_FILTER_CHUNK_TILES, ENTRY_FILTER_CHUNK_TILES),
    };
    let tpl = crate::shader::moe_csr::Params::builder()
        .scalar(crate::shader::moe_csr::Scalar::F32)
        .mode(key.mode)
        .quant_group_size(key.group_size)
        .max_experts(key.max_experts)
        .with_slot_pool(key.with_slot_pool)
        .packed_sb(key.packed_sb)
        .build()
        .template();
    let spec =
        crate::embedded_spirv::resolve_kernel_spec(device.as_ref(), id, entry, Some(&tpl), None);
    let compiled = device
        .compile(&spec)
        .map_err(|e| Error::Compute(format!("compile {entry}: {e}")))?;

    let mut guard = mutex
        .lock()
        .map_err(|e| Error::Compute(format!("{ERR_CACHE_POISONED}: {e}")))?;
    guard.retain(|e| e.device.strong_count() > 0);
    if let Some(hit) = guard
        .iter()
        .find(|e| e.key == key && e.device.upgrade().is_some_and(|d| Arc::ptr_eq(&d, device)))
    {
        return Ok(Arc::clone(&hit.kernel));
    }
    guard.push(CachedMoeCsrKernel {
        device: Arc::downgrade(device),
        key,
        kernel: Arc::clone(&compiled),
    });
    drop(guard);
    Ok(compiled)
}

/// Compiles (or fetches from cache) `moe_csr_build_buckets_kernel` specialized for `cap` (`L192.A`).
///
/// # Errors
/// Returns [`Error::Compute`] if shader compilation fails.
pub fn compile_moe_csr_build_buckets_kernel(
    device: &Arc<dyn ComputeDevice>,
    cap: MoeCsrExpertCap,
) -> Result<Arc<dyn ComputeKernel>> {
    compile_moe_csr_cached(
        device,
        MoeCsrCacheKey {
            mode: MODE_BUILD_BUCKETS,
            group_size: DEFAULT_QUANT_GROUP_SIZE,
            max_experts: cap.max_experts_u32(),
            with_slot_pool: false,
            packed_sb: true,
        },
    )
}

/// Compiles (or fetches from cache) compacted `gather_qmm_csr_4bit_kernel` (`L192.A`).
///
/// # Errors
/// Returns [`Error`] if `group_size` is not `32` or `64` or compilation fails.
pub fn compile_gather_qmm_csr_kernel(
    device: &Arc<dyn ComputeDevice>,
    group_size: u32,
    with_slot_pool: bool,
    packed_sb: bool,
) -> Result<Arc<dyn ComputeKernel>> {
    let gs = validate_group_size(group_size)?;
    compile_moe_csr_cached(
        device,
        MoeCsrCacheKey {
            mode: MODE_CSR_QMM,
            group_size: gs,
            max_experts: MoeCsrExpertCap::E512.max_experts_u32(),
            with_slot_pool,
            packed_sb,
        },
    )
}

/// Compiles (or fetches from cache) fused `gather_qmm_csr_swiglu_4bit_kernel` (`L192.A`).
///
/// # Errors
/// Returns [`Error`] if `group_size` is not `32` or `64` or compilation fails.
pub fn compile_gather_qmm_csr_swiglu_kernel(
    device: &Arc<dyn ComputeDevice>,
    group_size: u32,
    with_slot_pool: bool,
) -> Result<Arc<dyn ComputeKernel>> {
    let gs = validate_group_size(group_size)?;
    compile_moe_csr_cached(
        device,
        MoeCsrCacheKey {
            mode: MODE_CSR_FUSED_SWIGLU,
            group_size: gs,
            max_experts: MoeCsrExpertCap::E512.max_experts_u32(),
            with_slot_pool,
            packed_sb: true,
        },
    )
}

/// Compiles (or fetches from cache) zero-LDS `moe_csr_filter_chunk_tiles_kernel` (`L192.A`).
///
/// # Errors
/// Returns [`Error::Compute`] if shader compilation fails.
pub fn compile_moe_csr_filter_chunk_tiles_kernel(
    device: &Arc<dyn ComputeDevice>,
) -> Result<Arc<dyn ComputeKernel>> {
    compile_moe_csr_cached(
        device,
        MoeCsrCacheKey {
            mode: MODE_FILTER_CHUNK_TILES,
            group_size: DEFAULT_QUANT_GROUP_SIZE,
            max_experts: MoeCsrExpertCap::E512.max_experts_u32(),
            with_slot_pool: false,
            packed_sb: true,
        },
    )
}

/// Bindings for [`record_moe_csr_build_buckets`] (`L192.A`).
#[derive(Debug, Clone, Copy)]
pub struct MoeCsrBuildBindings<'a> {
    /// Selected routed expert IDs (`[num_tokens, router_tok_stride]`).
    pub selected_indices: &'a dyn Binding,
    /// Per-expert CSR prefix offsets (`[num_experts + 1]`).
    pub bucket_offsets: &'a dyn Binding,
    /// Grouped flat route indices `tok * top_k + slot` (`[num_tokens * top_k]`).
    pub token_slot_indices: &'a dyn Binding,
    /// Compacted non-empty 2-word active M-tile descriptors (`[2 * max_active_tiles]`).
    pub active_tiles: &'a dyn Binding,
    /// 8-word GPU indirect dispatch arguments and tile/expert summary (`[8]`).
    pub indirect_args: &'a dyn Binding,
}

/// Records `moe_csr_build_buckets_kernel` (`1` workgroup, zero host readback; `L192.A`).
///
/// # Errors
/// Returns [`Error::Compute`] if command recording fails.
pub fn record_moe_csr_build_buckets(
    cmd: &mut CommandStream,
    build_kernel: &dyn ComputeKernel,
    bindings: &MoeCsrBuildBindings<'_>,
    params: &MoeCsrBuildBucketsParams,
) -> Result<()> {
    cmd.dispatch_with(
        build_kernel,
        Dispatch::new(1, 1, 1),
        &[
            bindings.selected_indices,
            bindings.bucket_offsets,
            bindings.token_slot_indices,
            bindings.active_tiles,
            bindings.indirect_args,
        ],
        bytemuck::bytes_of(params),
    )
    .map_err(|e| Error::Compute(e.to_string()))?;
    cmd.barrier_compute()
        .map_err(|e| Error::Compute(e.to_string()))
}

/// Records `moe_csr_filter_chunk_tiles_kernel` (`1` workgroup, `0` B LDS) for a `MultiChunkSlotPool`
/// chunk window (`L192.A`).
///
/// # Errors
/// Returns [`Error::Compute`] if command recording fails.
pub fn record_moe_csr_filter_chunk_tiles(
    cmd: &mut CommandStream,
    filter_kernel: &dyn ComputeKernel,
    bindings: [&dyn Binding; 4],
    params: &MoeCsrFilterChunkParams,
) -> Result<()> {
    cmd.dispatch_with(
        filter_kernel,
        Dispatch::new(1, 1, 1),
        &bindings,
        bytemuck::bytes_of(params),
    )
    .map_err(|e| Error::Compute(e.to_string()))?;
    cmd.barrier_compute()
        .map_err(|e| Error::Compute(e.to_string()))
}
