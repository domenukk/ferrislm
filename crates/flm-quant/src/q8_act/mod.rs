//! CPU activation quantization (`BlockQ8_1`) and 4-row integer SIMD GEMV/GEMM (`L110.A.1`, `L190.C`).
//!
//! Quantizes an `f32` activation vector `x` **once** (`O(K)`) into 32-element [`BlockQ8_1`] blocks
//! (`d: f32`, `sum: f32 = d * sum(qs[0..32])`, `qs: [i8; 32]`) and evaluates 1-row and 4-row
//! matrix-vector / matrix-matrix products against 4-bit [`crate::matmul::QuantizedMatrix`] weights through
//! [`flm_cpu_kernels::active_table`] (`Avx512Vnni` / `AvxVnni` / `Avx2Fma` / `NeonDotprod` /
//! `NeonI8mm`), applying the floating-point scale `scale_w * d_x` and precomputed bias term
//! `bias_w * sum_x` only once per block.

use std::{
    cell::RefCell,
    sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};

use flm_cpu_kernels::kernels::tile_qmv::{ROW_BLOCK_WORDS, TILE_LANES, TileBlockWords, TileLanes};
pub use flm_cpu_kernels::{
    self,
    blocks::{BLOCK_Q8_1_BYTES, BlockQ8_1, BlockQ8_1F16},
};
use flm_simd::Int8DotIsa;
pub use flm_simd::Q8_BLOCK_ELEMS;

pub use crate::matmul::qgemm;
use crate::{
    k_quants::BlockQ4_K,
    matmul::{QuantizedRow, ScaleBiasParam},
};

mod codec;
mod cpu_dispatch;
mod dot;
mod qmm;

pub use codec::{
    compute_qmv_repacked_4x8_row_range, decode_iq4_nl_block, decode_iq4_nl_blocks_from_bytes,
    decode_q4_k_block, decode_q4_k_blocks_from_bytes, encode_iq4_nl_block_into,
    encode_iq4_nl_blocks_to_bytes, encode_q4_k_block_into, encode_q4_k_blocks_to_bytes,
};
pub use cpu_dispatch::{CpuQuantWeights, qmv_cpu};
pub use dot::{
    compute_qmv_with_q8_1_isa, quant_row_dot_q8_1_isa, quant_row_dot_q8_1_x4_isa,
    vec_dot_iq4_nl_q8_1, vec_dot_q4_k_q8_k, vec_dot_q4_k_q8_k_4row, vec_dot_q8_0_q8_1,
};
#[cfg(not(target_arch = "wasm32"))]
pub use qmm::qgemm_q8_1_parallel;
pub use qmm::{
    compute_qmm_rows_staged_q8_1, compute_qmm_rows_staged_q8_1_isa, qgemm_q8_1, qmm_q8_1, qmv_q8_1,
    qmv_q8_1_tls,
};

/// Maximum signed 8-bit quantization magnitude (`127.0`).
pub const Q8_1_MAX_MAG: f32 = 127.0;

/// Inverse of [`Q8_1_MAX_MAG`] (`1.0 / 127.0`).
pub const Q8_1_INV_MAX_MAG: f32 = 1.0 / Q8_1_MAX_MAG;

/// Look-ahead distance in bytes of the streaming row kernels (2 cache lines = 128 bytes,
/// `L152.A.1`); the rows are read sequentially, so the hardware prefetchers cover it.
pub const L1D_PREFETCH_STRIDE_BYTES: usize = 128;

/// Number of output rows processed simultaneously in a 4-row integer dot tile (`4`).
pub(crate) const ROW_TILE_X4: usize = TILE_LANES;

/// Minimum `K` for integer dot dispatch on Scalar tier (`L141.B.2`).
pub const Q8_ACT_MIN_K_SCALAR: usize = 256;
/// Minimum `K` for integer dot dispatch on AVX2+FMA tier (`L141.B.2`).
pub const Q8_ACT_MIN_K_AVX2: usize = 256;
/// Minimum `K` for integer dot dispatch on AVX-VNNI tier (`L141.B.2`).
pub const Q8_ACT_MIN_K_AVX_VNNI: usize = 256;
/// Minimum `K` for integer dot dispatch on AVX-512 tier (`L141.B.2`).
pub const Q8_ACT_MIN_K_AVX512: usize = 256;
/// Minimum `K` for integer dot dispatch on AVX-512 VNNI tier (`L141.B.2`).
pub const Q8_ACT_MIN_K_AVX512_VNNI: usize = 256;
/// Minimum `K` for integer dot dispatch on ARM NEON `DotProd` tier (`L141.B.2`).
pub const Q8_ACT_MIN_K_NEON_DOTPROD: usize = 256;
/// Minimum `K` for integer dot dispatch on ARM NEON I8MM tier (`L141.B.2`).
pub const Q8_ACT_MIN_K_NEON_I8MM: usize = 256;

/// Minimum `K` (`in_features >= 256`) default baseline for CPU `qmv` / `qgemm` (`L137.B.1`).
pub const Q8_ACT_MIN_K: usize = 256;

const DEFAULT_TLS_Q8_BLOCKS: usize = 16_384;
const DEFAULT_TLS_TILE_BLOCKS: usize = 512;
const DEFAULT_TLS_Q4K_TILE_BLOCKS: usize = 64;
const ZERO_TILE_WORDS: TileBlockWords = [0_u32; TILE_LANES * ROW_BLOCK_WORDS];
const ZERO_TILE_LANES: TileLanes = [0.0_f32; TILE_LANES];

pub(crate) static Q8_ACT_DOT_INVOCATIONS: AtomicU64 = AtomicU64::new(0);
static FORCE_SCALAR_FLOAT_MATMUL: AtomicBool = AtomicBool::new(false);
static EXACT_F32_ACTIVATION_DEPTH: AtomicUsize = AtomicUsize::new(0);

pub(crate) struct TileStageScratch {
    pub(crate) words: Vec<TileBlockWords>,
    pub(crate) scales: Vec<TileLanes>,
    pub(crate) biases: Vec<TileLanes>,
    pub(crate) q4k_tiles: Vec<[BlockQ4_K; ROW_TILE_X4]>,
}

impl TileStageScratch {
    fn new() -> Self {
        Self {
            words: vec![ZERO_TILE_WORDS; DEFAULT_TLS_TILE_BLOCKS],
            scales: vec![ZERO_TILE_LANES; DEFAULT_TLS_TILE_BLOCKS],
            biases: vec![ZERO_TILE_LANES; DEFAULT_TLS_TILE_BLOCKS],
            q4k_tiles: vec![[BlockQ4_K::default(); ROW_TILE_X4]; DEFAULT_TLS_Q4K_TILE_BLOCKS],
        }
    }

    fn ensure_affine4_capacity(&mut self, num_blocks: usize, num_groups: usize) {
        if self.words.len() < num_blocks {
            self.words.resize(num_blocks, ZERO_TILE_WORDS);
        }
        if self.scales.len() < num_groups {
            self.scales.resize(num_groups, ZERO_TILE_LANES);
        }
        if self.biases.len() < num_groups {
            self.biases.resize(num_groups, ZERO_TILE_LANES);
        }
    }

    fn ensure_q4k_capacity(&mut self, num_blocks: usize) {
        if self.q4k_tiles.len() < num_blocks {
            self.q4k_tiles
                .resize(num_blocks, [BlockQ4_K::default(); ROW_TILE_X4]);
        }
    }
}

std::thread_local! {
    static Q8_TLS_SCRATCH: RefCell<Vec<BlockQ8_1>> =
        RefCell::new(vec![BlockQ8_1::zeroed(); DEFAULT_TLS_Q8_BLOCKS]);
    static Q8_TILE_STAGE_SCRATCH: RefCell<TileStageScratch> =
        RefCell::new(TileStageScratch::new());
}

/// Resolve the [`flm_cpu_kernels::CpuKernelTable`] selected by `isa` (`L190.C`).
#[inline]
#[must_use]
pub(crate) fn kernel_table_for_isa(isa: Int8DotIsa) -> &'static flm_cpu_kernels::CpuKernelTable {
    match isa {
        Int8DotIsa::PortableScalar => flm_cpu_kernels::CpuKernelTable::scalar(),
        Int8DotIsa::PortableWideSimd => flm_cpu_kernels::active_table(),
    }
}

/// Pack 4 un-repacked row slices into an L1D-resident interleaved [`TileBlockWords`] view for
/// whole-tile hoisted `Avx512Vnni` / `AvxVnni` / `Avx2Fma` / `NeonDotprod` / `NeonI8mm` execution.
#[inline]
pub(crate) fn with_packed_4row_tile<S: ScaleBiasParam, B: ScaleBiasParam, R>(
    rows: &[QuantizedRow<'_, S, B>; ROW_TILE_X4],
    num_blocks: usize,
    blocks_per_group: usize,
    f: impl FnOnce(&[TileBlockWords], &[TileLanes], &[TileLanes]) -> R,
) -> R {
    let eff_bpg = blocks_per_group.max(1);
    let num_groups = num_blocks.div_ceil(eff_bpg);
    Q8_TILE_STAGE_SCRATCH.with_borrow_mut(|scratch| {
        scratch.ensure_affine4_capacity(num_blocks, num_groups);
        let tile_words = scratch.words.get_mut(..num_blocks).unwrap_or(&mut []);
        let tile_scales = scratch.scales.get_mut(..num_groups).unwrap_or(&mut []);
        let tile_biases = scratch.biases.get_mut(..num_groups).unwrap_or(&mut []);

        let [r0, r1, r2, r3] = rows;
        for (g, (sc_dst, bi_dst)) in tile_scales
            .iter_mut()
            .zip(tile_biases.iter_mut())
            .enumerate()
        {
            *sc_dst = [r0, r1, r2, r3]
                .map(|r| r.s_row.get(g).copied().map_or(0.0, ScaleBiasParam::to_f32));
            *bi_dst = [r0, r1, r2, r3]
                .map(|r| r.b_row.get(g).copied().map_or(0.0, ScaleBiasParam::to_f32));
        }

        let row_chunks = [r0, r1, r2, r3].map(|r| r.w_row.as_chunks::<ROW_BLOCK_WORDS>().0);
        for (blk_idx, dst) in tile_words.iter_mut().enumerate() {
            let w0 = row_chunks[0]
                .get(blk_idx)
                .copied()
                .unwrap_or([0_u32; ROW_BLOCK_WORDS]);
            let w1 = row_chunks[1]
                .get(blk_idx)
                .copied()
                .unwrap_or([0_u32; ROW_BLOCK_WORDS]);
            let w2 = row_chunks[2]
                .get(blk_idx)
                .copied()
                .unwrap_or([0_u32; ROW_BLOCK_WORDS]);
            let w3 = row_chunks[3]
                .get(blk_idx)
                .copied()
                .unwrap_or([0_u32; ROW_BLOCK_WORDS]);
            *dst = [
                w0[0], w0[1], w0[2], w0[3], w1[0], w1[1], w1[2], w1[3], w2[0], w2[1], w2[2], w2[3],
                w3[0], w3[1], w3[2], w3[3],
            ];
        }

        f(tile_words, tile_scales, tile_biases)
    })
}

/// Pack 4 `BlockQ4_K` rows into an L1D-resident interleaved 4-row tile for hoisted SIMD `Q4_K` evaluation.
#[inline]
pub(crate) fn with_packed_q4k_4row_tile<R>(
    rows: [&[BlockQ4_K]; ROW_TILE_X4],
    num_blocks: usize,
    f: impl FnOnce(&[[BlockQ4_K; ROW_TILE_X4]]) -> R,
) -> R {
    Q8_TILE_STAGE_SCRATCH.with_borrow_mut(|scratch| {
        scratch.ensure_q4k_capacity(num_blocks);
        let tile = scratch.q4k_tiles.get_mut(..num_blocks).unwrap_or(&mut []);
        let [w0, w1, w2, w3] = rows;
        for (idx, dst) in tile.iter_mut().enumerate() {
            let mut lanes = [BlockQ4_K::default(); ROW_TILE_X4];
            for (lane, row) in lanes.iter_mut().zip([w0, w1, w2, w3]) {
                if let Some(&blk) = row.get(idx) {
                    *lane = blk;
                }
            }
            *dst = lanes;
        }
        f(tile)
    })
}

/// Quantize a row of `f32` activations into a pre-allocated slice of [`BlockQ8_1`] blocks (`L110.A.1`).
#[inline]
pub fn quantize_row_q8_1(x: &[f32], out: &mut [BlockQ8_1]) {
    let (chunks, rem) = x.as_chunks::<Q8_BLOCK_ELEMS>();
    let quantize = flm_cpu_kernels::kernels::quant_q8_1::block_quantizer();
    for (dst, chunk) in out.iter_mut().zip(chunks.iter()) {
        let parts = quantize(chunk);
        *dst = BlockQ8_1 {
            d: parts.d,
            sum: parts.sum,
            qs: parts.qs,
        };
    }
    if !rem.is_empty()
        && let Some(last_dst) = out.get_mut(chunks.len())
    {
        *last_dst = BlockQ8_1::from_slice(rem);
    }
}

/// Allocate and return a `Vec<BlockQ8_1>` containing the quantized representation of `x`.
#[inline]
#[must_use]
pub fn quantize_vec_q8_1(x: &[f32]) -> Vec<BlockQ8_1> {
    let n_blocks = BlockQ8_1::blocks_for_len(x.len());
    let mut blocks = vec![BlockQ8_1::zeroed(); n_blocks];
    quantize_row_q8_1(x, &mut blocks);
    blocks
}

/// Resolve the minimum `K` required for integer dot dispatch on the given kernel tier (`L141.B.2`).
#[inline]
#[must_use]
pub const fn q8_act_min_k_for_tier(tier: flm_cpu_kernels::CpuKernelTier) -> usize {
    match tier {
        flm_cpu_kernels::CpuKernelTier::Scalar => Q8_ACT_MIN_K_SCALAR,
        flm_cpu_kernels::CpuKernelTier::Avx2Fma => Q8_ACT_MIN_K_AVX2,
        flm_cpu_kernels::CpuKernelTier::AvxVnni => Q8_ACT_MIN_K_AVX_VNNI,
        flm_cpu_kernels::CpuKernelTier::Avx512 => Q8_ACT_MIN_K_AVX512,
        flm_cpu_kernels::CpuKernelTier::Avx512Vnni => Q8_ACT_MIN_K_AVX512_VNNI,
        flm_cpu_kernels::CpuKernelTier::NeonDotprod => Q8_ACT_MIN_K_NEON_DOTPROD,
        flm_cpu_kernels::CpuKernelTier::NeonI8mm => Q8_ACT_MIN_K_NEON_I8MM,
    }
}

struct ExactF32ActivationsGuard {
    armed: bool,
}

impl Drop for ExactF32ActivationsGuard {
    fn drop(&mut self) {
        if self.armed {
            let prev = EXACT_F32_ACTIVATION_DEPTH.fetch_sub(1, Ordering::AcqRel);
            debug_assert!(prev > 0, "EXACT_F32_ACTIVATION_DEPTH underflow");
        }
    }
}

/// Returns `true` when an active [`with_exact_f32_activations`] scope forces exact `f32`
/// activation evaluation across all threads (`L173.C.1`, `L173.D.1`).
#[inline]
#[must_use]
pub fn is_exact_f32_activations_forced() -> bool {
    EXACT_F32_ACTIVATION_DEPTH.load(Ordering::Acquire) > 0
}

/// Execute `f` with integer activation quantization disabled process-wide.
///
/// Disables [`BlockQ8_1`] and [`crate::k_quants::BlockQ8_K`] activation quantization across all
/// threads (including spawned worker threads) so CPU quantized projections evaluate exact `f32`
/// activations (`L173.C.1`, `L173.D.1`).
///
/// # Panics
/// Panics if nested [`with_exact_f32_activations`] depth overflows `usize::MAX`.
pub fn with_exact_f32_activations<R>(f: impl FnOnce() -> R) -> R {
    let prev = EXACT_F32_ACTIVATION_DEPTH.fetch_add(1, Ordering::AcqRel);
    assert!(prev < usize::MAX, "EXACT_F32_ACTIVATION_DEPTH overflow");
    let mut guard = ExactF32ActivationsGuard { armed: true };
    let out = f();
    guard.armed = false;
    let unwound = EXACT_F32_ACTIVATION_DEPTH.fetch_sub(1, Ordering::AcqRel);
    debug_assert!(unwound > 0, "EXACT_F32_ACTIVATION_DEPTH underflow");
    out
}

/// Number of integer dot-product kernel dispatches (`BlockQ8_1` / `BlockQ8_K`) recorded (`L137.B.1`).
#[must_use]
pub fn q8_act_dot_invocations() -> u64 {
    Q8_ACT_DOT_INVOCATIONS.load(Ordering::Acquire)
}

/// Reset the [`q8_act_dot_invocations`] counter to zero (`L137.B.1`).
pub fn reset_q8_act_telemetry() {
    Q8_ACT_DOT_INVOCATIONS.store(0, Ordering::Release);
    set_force_scalar_float_matmul(false);
}

/// Force CPU `qmv_generic` / `qmm` to bypass [`BlockQ8_1`] integer dot dispatch when `force_float = true` (`L137.B.1`).
pub fn set_force_scalar_float_matmul(force_float: bool) {
    FORCE_SCALAR_FLOAT_MATMUL.store(force_float, Ordering::Release);
}

/// Returns `true` when the active CPU backend supports SIMD integer dot products (`Int8DotIsa::PortableWideSimd`)
/// and scalar-float override is not enabled (`L137.B.1`).
#[inline]
#[must_use]
pub fn cpu_has_int8_dot_isa() -> bool {
    !FORCE_SCALAR_FLOAT_MATMUL.load(Ordering::Acquire)
        && matches!(Int8DotIsa::detect(), Int8DotIsa::PortableWideSimd)
}

/// Returns `true` when a [`crate::matmul::QuantizedShape`] qualifies for [`BlockQ8_1`] integer dot dispatch (`L141.B.2`).
#[inline]
#[must_use]
pub fn should_dispatch_q8_act(shape: crate::matmul::QuantizedShape) -> bool {
    if is_exact_f32_activations_forced() {
        return false;
    }
    let min_k = q8_act_min_k_for_tier(flm_cpu_kernels::active_tier());
    shape.in_features >= min_k
        && shape.in_features.is_multiple_of(Q8_BLOCK_ELEMS)
        && shape.group_size.is_multiple_of(Q8_BLOCK_ELEMS)
        && cpu_has_int8_dot_isa()
}

/// Pre-warm thread-local [`BlockQ8_1`] activation and 4-row tile scratch to `max_blocks` so
/// hot-path `qmv` / `qmm` perform `0` heap allocations (`L137.B.1`, `L190.C`).
pub fn warm_q8_1_thread_local_scratch(max_blocks: usize) {
    Q8_TLS_SCRATCH.with_borrow_mut(|buf| {
        if buf.len() < max_blocks {
            buf.resize(max_blocks, BlockQ8_1::zeroed());
        }
    });
    Q8_TILE_STAGE_SCRATCH.with_borrow_mut(|scratch| {
        scratch.ensure_affine4_capacity(max_blocks, max_blocks);
    });
}

/// Execute `f` with a thread-local `&mut [BlockQ8_1]` slice of length `num_blocks` (`0` heap allocations on warm path).
pub fn with_q8_1_tls_scratch<R>(num_blocks: usize, f: impl FnOnce(&mut [BlockQ8_1]) -> R) -> R {
    Q8_TLS_SCRATCH.with_borrow_mut(|buf| {
        if buf.len() < num_blocks {
            buf.resize(num_blocks, BlockQ8_1::zeroed());
        }
        let slice = match buf.get_mut(..num_blocks) {
            Some(v) => v,
            None => &mut [],
        };
        f(slice)
    })
}

#[cfg(test)]
mod tests;
