//! Interleaved 8-row `Q4_0 × Q8_1` GEMV/GEMM micro-kernels.
//!
//! [`BlockQ4_0x8`] holds one 32-column `Q4_0` block for 8 consecutive output rows: eight `f16`
//! scales followed by the eight rows' nibble bytes interleaved at 4-byte granularity. Chunk `c`
//! (32 bytes) stores row `r`'s source bytes `4c..4c + 4` at bytes `4r..4r + 4`, so the low
//! nibbles of a chunk hold columns `4c..4c + 4` and the high nibbles hold columns
//! `16 + 4c..16 + 4c + 4` of all eight rows. A 4-way byte dot against a broadcast activation
//! dword therefore yields one partial sum per output row without any horizontal reduction, and
//! the same unpacked weights are reused for up to [`MAX_GEMM_TOKENS`] tokens.
//!
//! One safe `wide` implementation serves every target; only the integer dot strategy differs
//! (`crate::kernels::simd::IntDot`: portable widening multiplies, or `sdot` on `AArch64`).
//! Every strategy computes `dot = Σ code · q` exactly in `i32` and shares the float epilogue
//! `acc = fma(fma(dot, d_x, −8 · s_x), d_w, acc)`, so all tiers are bit-identical to
//! [`gemm_scalar`].
#![forbid(unsafe_code)]

use half::f16;
use wide::{bytemuck::cast, f32x8, i8x16, i32x4, i32x8};

use crate::{
    blocks::Q8_BLOCK_ELEMS,
    features::CpuFeatureSet,
    kernels::{
        simd::{BestDot, IntDot, Portable, load_u8x32, split_nibbles},
        tile_qmv::Q8_1Block,
    },
    tier::CpuKernelTier,
};

/// Output rows interleaved per [`BlockQ4_0x8`].
pub const Q4_0X8_ROWS: usize = 8;
/// Packed nibble bytes of one row's 32-column `Q4_0` block.
pub const Q4_0_ROW_BLOCK_BYTES: usize = Q8_BLOCK_ELEMS.div_euclid(2);
/// Packed nibble bytes of one [`BlockQ4_0x8`].
pub const Q4_0X8_QS_BYTES: usize = Q4_0X8_ROWS * Q4_0_ROW_BLOCK_BYTES;
/// Most tokens one micro-kernel call evaluates against the same unpacked weights.
pub const MAX_GEMM_TOKENS: usize = 4;
/// Code that `Q4_0` maps to zero (`w = d · (code − 8)`).
const ZERO_CODE_F32: f32 = 8.0;
/// Code that pads unused rows (`code − 8 = 0`, with a zero scale).
const ZERO_CODE_BYTE: u8 = 0x88;
/// Bytes per interleaved column group of one row.
const DWORD_BYTES: usize = 4;
/// Bytes per interleaved chunk (one dword per row).
const CHUNK_BYTES: usize = Q4_0X8_ROWS * DWORD_BYTES;
/// Columns held by the low nibbles of one block (the high nibbles hold the rest).
const HALF_BLOCK_COLS: usize = Q8_BLOCK_ELEMS.div_euclid(2);
/// Column groups (of [`DWORD_BYTES`] columns) per block.
const COLUMN_GROUPS: usize = Q8_BLOCK_ELEMS.div_euclid(DWORD_BYTES);
/// Column groups held by the low nibbles of one block.
const LOW_COLUMN_GROUPS: usize = COLUMN_GROUPS.div_euclid(2);
/// Mask selecting one 4-bit code.
const NIBBLE_MASK: u8 = 0x0F;
/// Bit width of one 4-bit code.
const NIBBLE_BITS: u32 = 4;

/// One 32-column `Q4_0` block for 8 interleaved output rows (144 bytes, same as 8 × 18 B).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockQ4_0x8 {
    /// Per-row scale `d`.
    pub d: [f16; Q4_0X8_ROWS],
    /// Interleaved nibbles; see the module docs for the layout.
    pub qs: [u8; Q4_0X8_QS_BYTES],
}

impl BlockQ4_0x8 {
    /// A block whose every row dequantizes to zero (padding rows past `out_features`).
    pub const ZERO: Self = Self {
        d: [f16::ZERO; Q4_0X8_ROWS],
        qs: [ZERO_CODE_BYTE; Q4_0X8_QS_BYTES],
    };

    /// Store one row from a raw `Q4_0` block (`d`, then 16 bytes with column `j` in the low
    /// nibble and column `j + 16` in the high nibble of byte `j`). Rows `>= 8` are ignored.
    pub fn set_row(&mut self, row: usize, d: f16, row_qs: &[u8; Q4_0_ROW_BLOCK_BYTES]) {
        let Some(slot) = self.d.get_mut(row) else {
            return;
        };
        *slot = d;
        for (chunk, src) in self
            .qs
            .as_chunks_mut::<CHUNK_BYTES>()
            .0
            .iter_mut()
            .zip(row_qs.as_chunks::<DWORD_BYTES>().0.iter())
        {
            if let Some(dst) = chunk.get_mut(row * DWORD_BYTES..(row + 1) * DWORD_BYTES) {
                dst.copy_from_slice(src);
            }
        }
    }

    /// The 4-bit code of `row` at `col` (`0..32`), or `None` when out of range.
    #[must_use]
    pub fn code(&self, row: usize, col: usize) -> Option<u8> {
        if row >= Q4_0X8_ROWS || col >= Q8_BLOCK_ELEMS {
            return None;
        }
        let in_half = col % HALF_BLOCK_COLS;
        let byte = *self.qs.get(
            in_half.div_euclid(DWORD_BYTES) * CHUNK_BYTES
                + row * DWORD_BYTES
                + in_half % DWORD_BYTES,
        )?;
        Some(if col < HALF_BLOCK_COLS {
            byte & NIBBLE_MASK
        } else {
            byte >> NIBBLE_BITS
        })
    }

    /// Dequantized weight `d · (code − 8)` of `row` at `col`, or `None` when out of range.
    #[must_use]
    pub fn weight(&self, row: usize, col: usize) -> Option<f32> {
        let d = self.d.get(row)?.to_f32();
        Some(d * (f32::from(self.code(row, col)?) - ZERO_CODE_F32))
    }
}

/// One `f32` value per interleaved output row.
pub type RowLanes = [f32; Q4_0X8_ROWS];

/// Micro-kernel implementation selected once per matrix call by [`Q4_0x8Kernel::select`].
///
/// The x86 variants share the portable `wide` kernel, which the compiler lowers to AVX2/FMA when
/// the build enables those target features; [`Self::Neon`] adds the runtime-detected `sdot` dot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q4_0x8Kernel {
    /// Portable reference ([`gemm_scalar`]).
    Scalar,
    /// AVX2 + FMA + F16C tier.
    Avx2,
    /// AVX-VNNI tier.
    AvxVnni,
    /// AVX-512 VNNI + VL tier.
    Avx512Vnni,
    /// `AArch64` NEON with the `sdot` 4-way byte dot product.
    Neon,
    /// `AArch64` NEON with `FEAT_I8MM` (`usmmla` 2×8×2 unsigned-signed matrix multiply).
    NeonI8mm,
}

impl Q4_0x8Kernel {
    /// Pick the fastest implementation `tier` allows on a CPU with `features`.
    #[must_use]
    pub const fn select(tier: CpuKernelTier, features: CpuFeatureSet) -> Self {
        match tier {
            CpuKernelTier::Avx2Fma | CpuKernelTier::Avx512 => {
                if features.f16c() && features.fma() {
                    Self::Avx2
                } else {
                    Self::Scalar
                }
            }
            CpuKernelTier::AvxVnni => {
                if features.f16c() && features.fma() {
                    Self::AvxVnni
                } else {
                    Self::Scalar
                }
            }
            CpuKernelTier::Avx512Vnni => {
                if features.f16c() && features.fma() {
                    Self::Avx512Vnni
                } else {
                    Self::Scalar
                }
            }
            CpuKernelTier::NeonI8mm => {
                if features.neon() && features.dotprod() && features.i8mm() {
                    Self::NeonI8mm
                } else if features.neon() {
                    Self::Neon
                } else {
                    Self::Scalar
                }
            }
            CpuKernelTier::NeonDotprod => {
                if features.neon() {
                    Self::Neon
                } else {
                    Self::Scalar
                }
            }
            CpuKernelTier::Scalar => Self::Scalar,
        }
    }

    /// [`Self::select`] for the active tier on the host CPU.
    #[must_use]
    pub fn active() -> Self {
        Self::select(crate::active_tier(), CpuFeatureSet::detect())
    }

    /// The integer dot strategy this kernel runs with on the host CPU.
    fn int_dot(self) -> BestDot {
        match self {
            Self::NeonI8mm => BestDot::for_tier(CpuKernelTier::NeonI8mm),
            Self::Neon => BestDot::for_tier(CpuKernelTier::NeonDotprod),
            Self::Avx2 => BestDot::for_tier(CpuKernelTier::Avx2Fma),
            Self::AvxVnni => BestDot::for_tier(CpuKernelTier::AvxVnni),
            Self::Avx512Vnni => BestDot::for_tier(CpuKernelTier::Avx512Vnni),
            Self::Scalar => BestDot::Portable(Portable),
        }
    }

    /// Evaluate one row tile against `NT` activation rows: `out[t][r] = Σ_k w[r][k] · x[t][k]`.
    ///
    /// `blocks[b]` is column block `b` of the tile and `x[t][b]` the matching activation block of
    /// token `t`; blocks past the shortest slice contribute nothing, so callers validate shapes.
    #[inline]
    #[must_use]
    pub fn gemm<X: Q8_1Block, const NT: usize>(
        self,
        blocks: &[BlockQ4_0x8],
        x: [&[X]; NT],
    ) -> [RowLanes; NT] {
        let blocks = blocks.get(..shortest_len(blocks.len(), &x)).unwrap_or(&[]);
        match self.int_dot() {
            BestDot::Portable(dot) => dot.run_tile(|d| gemm_with(d, blocks, x)),
            BestDot::Avx2(dot) => dot.run_tile(|d| gemm_with(d, blocks, x)),
            BestDot::AvxVnni(dot) => dot.run_tile(|d| gemm_with(d, blocks, x)),
            BestDot::Avx512Vnni(dot) => dot.run_tile(|d| gemm_with(d, blocks, x)),
            BestDot::Sdot(dot) => dot.run_tile(|d| gemm_with(d, blocks, x)),
            BestDot::I8mm(dot) => dot.run_tile(|d| gemm_with(d, blocks, x)),
        }
    }

    /// Evaluate two row tiles (`blocks_a`, `blocks_b`) against the same `NT` activation rows in a
    /// single pass over `x`, sharing activation loads, broadcasts, and scale/sum setup across both
    /// tiles. Every output lane is bit-identical to `(self.gemm(blocks_a, x), self.gemm(blocks_b, x))`.
    #[inline]
    #[must_use]
    pub fn gemm_pair<X: Q8_1Block, const NT: usize>(
        self,
        blocks_a: &[BlockQ4_0x8],
        blocks_b: &[BlockQ4_0x8],
        x: [&[X]; NT],
    ) -> ([RowLanes; NT], [RowLanes; NT]) {
        match self.int_dot() {
            BestDot::Portable(dot) => dot.run_tile(|d| gemm_pair_with(d, blocks_a, blocks_b, x)),
            BestDot::Avx2(dot) => dot.run_tile(|d| gemm_pair_with(d, blocks_a, blocks_b, x)),
            BestDot::AvxVnni(dot) => dot.run_tile(|d| gemm_pair_with(d, blocks_a, blocks_b, x)),
            BestDot::Avx512Vnni(dot) => dot.run_tile(|d| gemm_pair_with(d, blocks_a, blocks_b, x)),
            BestDot::Sdot(dot) => dot.run_tile(|d| gemm_pair_with(d, blocks_a, blocks_b, x)),
            BestDot::I8mm(dot) => dot.run_tile(|d| gemm_pair_with(d, blocks_a, blocks_b, x)),
        }
    }
}

#[inline]
fn shortest_len<X, const NT: usize>(blocks: usize, x: &[&[X]; NT]) -> usize {
    let mut len = blocks;
    for xs in x {
        if xs.len() < len {
            len = xs.len();
        }
    }
    len
}

/// Unpack a block into its eight column groups: `cols[j] = (rows 0..4, rows 4..8)` codes of
/// columns `4j..4j + 4`, one dword per row.
#[inline]
fn unpack_cols(block: &BlockQ4_0x8) -> [(i8x16, i8x16); COLUMN_GROUPS] {
    let mut cols = [(i8x16::ZERO, i8x16::ZERO); COLUMN_GROUPS];
    let (low, high) = cols.split_at_mut(LOW_COLUMN_GROUPS);
    let (chunks, _) = block.qs.as_chunks::<CHUNK_BYTES>();
    for ((chunk, lo), hi) in chunks.iter().zip(low).zip(high) {
        let [r03, r47] = load_u8x32(chunk);
        let (lo03, hi03) = split_nibbles(r03);
        let (lo47, hi47) = split_nibbles(r47);
        *lo = (lo03, lo47);
        *hi = (hi03, hi47);
    }
    cols
}

/// Broadcast activation dword `j` (`qs[4j..4j + 4]`) to every row lane.
#[inline]
fn broadcast_dwords<X: Q8_1Block>(xb: &X) -> [i8x16; COLUMN_GROUPS] {
    let (dwords, _) = xb.qs().as_chunks::<DWORD_BYTES>();
    let mut out = [i8x16::ZERO; COLUMN_GROUPS];
    for (dst, dw) in out.iter_mut().zip(dwords) {
        *dst = cast(i32x4::splat(i32::from_ne_bytes(dw.map(i8::cast_unsigned))));
    }
    out
}

/// Per-row scales of a block.
#[inline]
fn row_scales(block: &BlockQ4_0x8) -> f32x8 {
    f32x8::new(block.d.map(f16::to_f32))
}

/// `acc + d_w · (dot · d_x − 8 · s_x)` with two fused roundings.
#[inline]
fn accumulate<X: Q8_1Block>(acc: f32x8, dots: i32x8, d_w: f32x8, xb: &X) -> f32x8 {
    let corrected = dots.round_float().mul_add(
        f32x8::splat(xb.d()),
        f32x8::splat(-(ZERO_CODE_F32 * xb.sum())),
    );
    corrected.mul_add(d_w, acc)
}

#[inline]
fn gemm_with<D: IntDot, X: Q8_1Block, const NT: usize>(
    dot: D,
    blocks: &[BlockQ4_0x8],
    x: [&[X]; NT],
) -> [RowLanes; NT] {
    let mut acc = [f32x8::ZERO; NT];
    for (b, block) in blocks.iter().enumerate() {
        let cols = unpack_cols(block);
        let d_w = row_scales(block);
        for (acc_t, xs) in acc.iter_mut().zip(&x) {
            let Some(xb) = xs.get(b) else {
                continue;
            };
            let dots = dot.dot_rows8(&cols, &broadcast_dwords(xb));
            *acc_t = accumulate(*acc_t, dots, d_w, xb);
        }
    }
    acc.map(f32x8::to_array)
}

#[inline]
fn gemm_pair_with<D: IntDot, X: Q8_1Block, const NT: usize>(
    dot: D,
    blocks_a: &[BlockQ4_0x8],
    blocks_b: &[BlockQ4_0x8],
    x: [&[X]; NT],
) -> ([RowLanes; NT], [RowLanes; NT]) {
    let len = shortest_len(blocks_a.len().min(blocks_b.len()), &x);
    let mut acc_a = [f32x8::ZERO; NT];
    let mut acc_b = [f32x8::ZERO; NT];
    for (b, (blk_a, blk_b)) in blocks_a.iter().zip(blocks_b).take(len).enumerate() {
        let (cols_a, cols_b) = (unpack_cols(blk_a), unpack_cols(blk_b));
        let (scale_a, scale_b) = (row_scales(blk_a), row_scales(blk_b));
        for ((xs, acc_ta), acc_tb) in x.iter().zip(acc_a.iter_mut()).zip(acc_b.iter_mut()) {
            let Some(xb) = xs.get(b) else {
                continue;
            };
            let acts = broadcast_dwords(xb);
            *acc_ta = accumulate(*acc_ta, dot.dot_rows8(&cols_a, &acts), scale_a, xb);
            *acc_tb = accumulate(*acc_tb, dot.dot_rows8(&cols_b, &acts), scale_b, xb);
        }
    }
    (acc_a.map(f32x8::to_array), acc_b.map(f32x8::to_array))
}

/// Portable reference: the bit-exact specification of every tier.
#[must_use]
#[inline]
pub fn gemm_scalar<X: Q8_1Block, const NT: usize>(
    blocks: &[BlockQ4_0x8],
    x: [&[X]; NT],
) -> [RowLanes; NT] {
    let blocks = blocks.get(..shortest_len(blocks.len(), &x)).unwrap_or(&[]);
    gemm_with(Portable, blocks, x)
}

/// Portable single-pass pair evaluation of two 8-row tiles (`blocks_a`, `blocks_b`).
#[must_use]
#[inline]
pub fn gemm_pair_scalar<X: Q8_1Block, const NT: usize>(
    blocks_a: &[BlockQ4_0x8],
    blocks_b: &[BlockQ4_0x8],
    x: [&[X]; NT],
) -> ([RowLanes; NT], [RowLanes; NT]) {
    gemm_pair_with(Portable, blocks_a, blocks_b, x)
}
