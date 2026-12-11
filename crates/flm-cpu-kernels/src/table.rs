//! Dispatch table of CPU kernel function pointers (`L141.B.1`, `L141.B.2`).
#![forbid(unsafe_code)]

use crate::{
    blocks::{BlockIQ4_NL, BlockQ4_K, BlockQ8_0, BlockQ8_1, BlockQ8_K},
    kernels::{
        avx2, avx2_attention, avx512,
        gdn_simd::{self, GdnHeadStepParams},
        neon, scalar, strata_q3k, tile_bf16,
        tile_gguf::{
            self, Iq4NlBlock, Iq4XsBlock, Q2kBlock, Q3kBlock, Q4_0Block, Q4kBlock, Q5kBlock,
            Q6kBlock, Q8_0Block, Q8kBlock,
        },
        tile_qmv::{self, Q8_1Block, TileBlockWords, TileLanes},
        vnni,
    },
    tier::CpuKernelTier,
};

/// Function pointer signature for 32-bit floating point dot product.
pub type VecDotF32Fn = fn(a: &[f32], b: &[f32]) -> f32;

/// Function pointer signature for 8-bit signed integer dot product.
pub type VecDotI8Fn = fn(a: &[i8], b: &[i8]) -> i32;

/// Function pointer signature for Root Mean Square Normalization.
pub type RmsNormFn = fn(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32);

/// Function pointer signature for in-place numerically stable softmax.
pub type SoftmaxFn = fn(x: &mut [f32]);

/// Function pointer signature for `SiLU` activation (`x * sigmoid(x)`).
pub type SiluFn = fn(out: &mut [f32], x: &[f32]);

/// Function pointer signature for `SiLU`-mul gated activation (`silu(x) * y`).
pub type SiluMulFn = fn(out: &mut [f32], x: &[f32], y: &[f32]);

/// Function pointer signature for in-place `SiLU`-mul gated activation (`x = silu(x) * y`).
pub type SiluMulInplaceFn = fn(x: &mut [f32], y: &[f32]);

/// Function pointer signature for a softmax numerator: `x[i] = exp(x[i] - shift)`, returning the sum.
pub type ExpShiftedFn = fn(x: &mut [f32], shift: f32) -> f32;

/// Function pointer signature for attention scores over transposed keys (`scalar::score_span`).
pub type ScoreSpanFn =
    fn(scores: &mut [f32], q: &[f32], keys_t: &[f32], plane_len: usize, first: usize);

/// Function pointer signature for a weighted sum of strided rows (`scalar::weighted_row_sum`).
pub type WeightedRowSumFn = fn(out: &mut [f32], weights: &[f32], rows: &[f32], row_stride: usize);

/// Function pointer signature for GELU activation (tanh approximation).
pub type GeluFn = fn(out: &mut [f32], x: &[f32]);

/// Function pointer signature for Rotary Position Embedding (RoPE).
pub type RopeFn =
    fn(out: &mut [f32], x: &[f32], cos: &[f32], sin: &[f32], n_heads: usize, head_dim: usize);

/// Function pointer signature for single-block dot product of 4-bit nibbles with signed 8-bit activations.
pub type DotAffine4Q8_1Fn = fn(qs: &[i8], packed_u4: &[u32]) -> i32;

/// Function pointer signature for 4-row simultaneous block dot product of 4-bit nibbles with signed 8-bit activations.
pub type DotAffine4Q8_1X4Fn =
    fn(qs: &[i8], w0: &[u32], w1: &[u32], w2: &[u32], w3: &[u32]) -> [i32; 4];

/// Function pointer signature for single `Q4_K` subblock integer dot product with `Q8_K` subblock.
pub type DotQ4KQ8KSubblockFn = fn(qs: &[i8], packed_u4: &[u32]) -> i32;

/// Function pointer signature for full `Q4_K` superblock dot product with `Q8_K` superblock.
pub type VecDotQ4KQ8KFn = fn(
    w_d: f32,
    w_dmin: f32,
    w_scales: &[u8],
    w_qs: &[u8],
    x_d: f32,
    x_qs: &[i8],
    x_bsums: &[i16],
) -> f32;

/// Function pointer signature for integer dot product of `IQ4_NL` codebook weights with `Q8_1` activations.
pub type DotIq4NlQ8_1Fn = fn(codes: &[i8], qs: &[i8], q_sum: i32) -> i32;

/// Function pointer signature for full `IQ4_NL` block dot product with `Q8_1` block.
pub type VecDotIq4NlQ8_1Fn = fn(w_d: f32, codes: &[i8], x_d: f32, x_sum: f32, x_qs: &[i8]) -> f32;

/// Function pointer signature for integer dot product of `Q8_0` weights with `Q8_1` activations.
pub type DotQ8_0Q8_1Fn = fn(w_qs: &[i8], x_qs: &[i8], q_sum: i32) -> i32;

/// Function pointer signature for full `Q8_0` block dot product with `Q8_1` block.
pub type VecDotQ8_0Q8_1Fn = fn(w_d: f32, w_qs: &[i8], x_d: f32, x_sum: f32, x_qs: &[i8]) -> f32;

/// Safe runtime dispatch table mapping kernel function pointers for a specific tier.
#[derive(Clone, Copy, Debug)]
pub struct CpuKernelTable {
    /// Active tier represented by this dispatch table.
    pub tier: CpuKernelTier,
    /// 32-bit float vector dot product.
    pub vec_dot_f32: VecDotF32Fn,
    /// 8-bit signed integer vector dot product.
    pub vec_dot_i8: VecDotI8Fn,
    /// Root Mean Square Normalization.
    pub rmsnorm: RmsNormFn,
    /// In-place softmax normalization.
    pub softmax: SoftmaxFn,
    /// `SiLU` activation.
    pub silu: SiluFn,
    /// `SiLU`-mul gated product activation.
    pub silu_mul: SiluMulFn,
    /// In-place `SiLU`-mul gated product activation.
    pub silu_mul_inplace: SiluMulInplaceFn,
    /// In-place `GeGLU` (`gelu(x) * y`) gated product activation.
    pub geglu_mul_inplace: SiluMulInplaceFn,
    /// Softmax numerator `exp(x - shift)` with its sum.
    pub exp_shifted: ExpShiftedFn,
    /// Attention scores over transposed keys.
    pub score_span: ScoreSpanFn,
    /// Weighted sum of strided rows (attention values).
    pub weighted_row_sum: WeightedRowSumFn,
    /// GELU activation.
    pub gelu: GeluFn,
    /// Rotary Position Embedding rotation.
    pub rope: RopeFn,
    /// `Affine4 × Q8_1` integer dot product.
    pub dot_affine4_q8_1: DotAffine4Q8_1Fn,
    /// `Affine4 × Q8_1` 4-row integer dot product.
    pub dot_affine4_q8_1_x4: DotAffine4Q8_1X4Fn,
    /// `Q4_K × Q8_K` subblock integer dot product.
    pub dot_q4_k_q8_k_subblock: DotQ4KQ8KSubblockFn,
    /// `Q4_K × Q8_K` superblock dot product.
    pub vec_dot_q4_k_q8_k: VecDotQ4KQ8KFn,
    /// `IQ4_NL × Q8_1` integer dot product.
    pub dot_iq4_nl_q8_1: DotIq4NlQ8_1Fn,
    /// `IQ4_NL × Q8_1` block dot product.
    pub vec_dot_iq4_nl_q8_1: VecDotIq4NlQ8_1Fn,
    /// `Q8_0 × Q8_1` integer dot product.
    pub dot_q8_0_q8_1: DotQ8_0Q8_1Fn,
    /// `Q8_0 × Q8_1` block dot product.
    pub vec_dot_q8_0_q8_1: VecDotQ8_0Q8_1Fn,
}

static TABLE_SCALAR: CpuKernelTable = CpuKernelTable {
    tier: CpuKernelTier::Scalar,
    vec_dot_f32: scalar::vec_dot_f32,
    vec_dot_i8: scalar::vec_dot_i8,
    rmsnorm: scalar::rmsnorm,
    softmax: scalar::softmax,
    silu: scalar::silu,
    silu_mul: scalar::silu_mul,
    silu_mul_inplace: scalar::silu_mul_inplace,
    geglu_mul_inplace: scalar::geglu_mul_inplace,
    exp_shifted: scalar::exp_shifted,
    score_span: scalar::score_span,
    weighted_row_sum: scalar::weighted_row_sum,
    gelu: scalar::gelu,
    rope: scalar::rope,
    dot_affine4_q8_1: scalar::dot_affine4_q8_1,
    dot_affine4_q8_1_x4: scalar::dot_affine4_q8_1_x4,
    dot_q4_k_q8_k_subblock: scalar::dot_q4_k_q8_k_subblock,
    vec_dot_q4_k_q8_k: scalar::vec_dot_q4_k_q8_k,
    dot_iq4_nl_q8_1: scalar::dot_iq4_nl_q8_1,
    vec_dot_iq4_nl_q8_1: scalar::vec_dot_iq4_nl_q8_1,
    dot_q8_0_q8_1: scalar::dot_q8_0_q8_1,
    vec_dot_q8_0_q8_1: scalar::vec_dot_q8_0_q8_1,
};

static TABLE_AVX2: CpuKernelTable = CpuKernelTable {
    tier: CpuKernelTier::Avx2Fma,
    vec_dot_f32: avx2::avx2_vec_dot_f32,
    vec_dot_i8: avx2::avx2_vec_dot_i8,
    rmsnorm: avx2::avx2_rmsnorm,
    softmax: avx2::avx2_softmax,
    silu: avx2::avx2_silu,
    silu_mul: avx2::avx2_silu_mul,
    silu_mul_inplace: avx2::avx2_silu_mul_inplace,
    geglu_mul_inplace: avx2::avx2_geglu_mul_inplace,
    exp_shifted: avx2::avx2_exp_shifted,
    score_span: avx2_attention::avx2_score_span,
    weighted_row_sum: avx2_attention::avx2_weighted_row_sum,
    gelu: avx2::avx2_gelu,
    rope: avx2::avx2_rope,
    dot_affine4_q8_1: avx2::avx2_dot_affine4_q8_1,
    dot_affine4_q8_1_x4: avx2::avx2_dot_affine4_q8_1_x4,
    dot_q4_k_q8_k_subblock: avx2::avx2_dot_q4_k_q8_k_subblock,
    vec_dot_q4_k_q8_k: avx2::avx2_vec_dot_q4_k_q8_k,
    dot_iq4_nl_q8_1: avx2::avx2_dot_iq4_nl_q8_1,
    vec_dot_iq4_nl_q8_1: avx2::avx2_vec_dot_iq4_nl_q8_1,
    dot_q8_0_q8_1: avx2::avx2_dot_q8_0_q8_1,
    vec_dot_q8_0_q8_1: avx2::avx2_vec_dot_q8_0_q8_1,
};

static TABLE_AVX_VNNI: CpuKernelTable = CpuKernelTable {
    tier: CpuKernelTier::AvxVnni,
    vec_dot_f32: avx2::avx2_vec_dot_f32,
    vec_dot_i8: avx2::avx2_vec_dot_i8,
    rmsnorm: avx2::avx2_rmsnorm,
    softmax: avx2::avx2_softmax,
    silu: avx2::avx2_silu,
    silu_mul: avx2::avx2_silu_mul,
    silu_mul_inplace: avx2::avx2_silu_mul_inplace,
    geglu_mul_inplace: avx2::avx2_geglu_mul_inplace,
    exp_shifted: avx2::avx2_exp_shifted,
    score_span: avx2_attention::avx2_score_span,
    weighted_row_sum: avx2_attention::avx2_weighted_row_sum,
    gelu: avx2::avx2_gelu,
    rope: avx2::avx2_rope,
    dot_affine4_q8_1: vnni::avx_vnni_dot_affine4_q8_1,
    dot_affine4_q8_1_x4: vnni::avx_vnni_dot_affine4_q8_1_x4,
    dot_q4_k_q8_k_subblock: vnni::avx_vnni_dot_q4_k_q8_k_subblock,
    vec_dot_q4_k_q8_k: vnni::avx_vnni_vec_dot_q4_k_q8_k,
    dot_iq4_nl_q8_1: vnni::avx_vnni_dot_iq4_nl_q8_1,
    vec_dot_iq4_nl_q8_1: vnni::avx_vnni_vec_dot_iq4_nl_q8_1,
    dot_q8_0_q8_1: vnni::avx_vnni_dot_q8_0_q8_1,
    vec_dot_q8_0_q8_1: vnni::avx_vnni_vec_dot_q8_0_q8_1,
};

static TABLE_AVX512: CpuKernelTable = CpuKernelTable {
    tier: CpuKernelTier::Avx512,
    vec_dot_f32: avx512::avx512_vec_dot_f32,
    vec_dot_i8: avx512::avx512_vec_dot_i8,
    rmsnorm: avx512::avx512_rmsnorm,
    softmax: avx512::avx512_softmax,
    silu: avx512::avx512_silu,
    silu_mul: avx512::avx512_silu_mul,
    silu_mul_inplace: avx512::avx512_silu_mul_inplace,
    geglu_mul_inplace: avx512::avx512_geglu_mul_inplace,
    exp_shifted: avx512::avx512_exp_shifted,
    score_span: avx2_attention::avx512_score_span,
    weighted_row_sum: avx2_attention::avx512_weighted_row_sum,
    gelu: avx512::avx512_gelu,
    rope: avx512::avx512_rope,
    dot_affine4_q8_1: avx512::avx512_dot_affine4_q8_1,
    dot_affine4_q8_1_x4: avx512::avx512_dot_affine4_q8_1_x4,
    dot_q4_k_q8_k_subblock: avx512::avx512_dot_q4_k_q8_k_subblock,
    vec_dot_q4_k_q8_k: avx512::avx512_vec_dot_q4_k_q8_k,
    dot_iq4_nl_q8_1: avx512::avx512_dot_iq4_nl_q8_1,
    vec_dot_iq4_nl_q8_1: avx512::avx512_vec_dot_iq4_nl_q8_1,
    dot_q8_0_q8_1: avx512::avx512_dot_q8_0_q8_1,
    vec_dot_q8_0_q8_1: avx512::avx512_vec_dot_q8_0_q8_1,
};

static TABLE_AVX512_VNNI: CpuKernelTable = CpuKernelTable {
    tier: CpuKernelTier::Avx512Vnni,
    vec_dot_f32: avx512::avx512_vec_dot_f32,
    vec_dot_i8: avx512::avx512_vec_dot_i8,
    rmsnorm: avx512::avx512_rmsnorm,
    softmax: avx512::avx512_softmax,
    silu: avx512::avx512_silu,
    silu_mul: avx512::avx512_silu_mul,
    silu_mul_inplace: avx512::avx512_silu_mul_inplace,
    geglu_mul_inplace: avx512::avx512_geglu_mul_inplace,
    exp_shifted: avx512::avx512_exp_shifted,
    score_span: avx2_attention::avx512_score_span,
    weighted_row_sum: avx2_attention::avx512_weighted_row_sum,
    gelu: avx512::avx512_gelu,
    rope: avx512::avx512_rope,
    dot_affine4_q8_1: vnni::avx512_vnni_dot_affine4_q8_1,
    dot_affine4_q8_1_x4: vnni::avx512_vnni_dot_affine4_q8_1_x4,
    dot_q4_k_q8_k_subblock: vnni::avx512_vnni_dot_q4_k_q8_k_subblock,
    vec_dot_q4_k_q8_k: vnni::avx512_vnni_vec_dot_q4_k_q8_k,
    dot_iq4_nl_q8_1: vnni::avx512_vnni_dot_iq4_nl_q8_1,
    vec_dot_iq4_nl_q8_1: vnni::avx512_vnni_vec_dot_iq4_nl_q8_1,
    dot_q8_0_q8_1: vnni::avx512_vnni_dot_q8_0_q8_1,
    vec_dot_q8_0_q8_1: vnni::avx512_vnni_vec_dot_q8_0_q8_1,
};

static TABLE_NEON_DOTPROD: CpuKernelTable = CpuKernelTable {
    tier: CpuKernelTier::NeonDotprod,
    vec_dot_f32: neon::neon_vec_dot_f32,
    vec_dot_i8: neon::neon_vec_dot_i8,
    rmsnorm: neon::neon_rmsnorm,
    softmax: neon::neon_softmax,
    silu: neon::neon_silu,
    silu_mul: neon::neon_silu_mul,
    silu_mul_inplace: neon::neon_silu_mul_inplace,
    geglu_mul_inplace: neon::neon_geglu_mul_inplace,
    exp_shifted: neon::neon_exp_shifted,
    score_span: avx2_attention::neon_score_span,
    weighted_row_sum: avx2_attention::neon_weighted_row_sum,
    gelu: neon::neon_gelu,
    rope: neon::neon_rope,
    dot_affine4_q8_1: neon::neon_dotprod_dot_affine4_q8_1,
    dot_affine4_q8_1_x4: neon::neon_dotprod_dot_affine4_q8_1_x4,
    dot_q4_k_q8_k_subblock: neon::neon_dotprod_dot_q4_k_q8_k_subblock,
    vec_dot_q4_k_q8_k: neon::neon_dotprod_vec_dot_q4_k_q8_k,
    dot_iq4_nl_q8_1: neon::neon_dotprod_dot_iq4_nl_q8_1,
    vec_dot_iq4_nl_q8_1: neon::neon_dotprod_vec_dot_iq4_nl_q8_1,
    dot_q8_0_q8_1: neon::neon_dotprod_dot_q8_0_q8_1,
    vec_dot_q8_0_q8_1: neon::neon_dotprod_vec_dot_q8_0_q8_1,
};

static TABLE_NEON_I8MM: CpuKernelTable = CpuKernelTable {
    tier: CpuKernelTier::NeonI8mm,
    vec_dot_f32: neon::neon_vec_dot_f32,
    vec_dot_i8: neon::neon_vec_dot_i8,
    rmsnorm: neon::neon_rmsnorm,
    softmax: neon::neon_softmax,
    silu: neon::neon_silu,
    silu_mul: neon::neon_silu_mul,
    silu_mul_inplace: neon::neon_silu_mul_inplace,
    geglu_mul_inplace: neon::neon_geglu_mul_inplace,
    exp_shifted: neon::neon_exp_shifted,
    score_span: avx2_attention::neon_score_span,
    weighted_row_sum: avx2_attention::neon_weighted_row_sum,
    gelu: neon::neon_gelu,
    rope: neon::neon_rope,
    dot_affine4_q8_1: neon::neon_i8mm_dot_affine4_q8_1,
    dot_affine4_q8_1_x4: neon::neon_i8mm_dot_affine4_q8_1_x4,
    dot_q4_k_q8_k_subblock: neon::neon_i8mm_dot_q4_k_q8_k_subblock,
    vec_dot_q4_k_q8_k: neon::neon_i8mm_vec_dot_q4_k_q8_k,
    dot_iq4_nl_q8_1: neon::neon_i8mm_dot_iq4_nl_q8_1,
    vec_dot_iq4_nl_q8_1: neon::neon_i8mm_vec_dot_iq4_nl_q8_1,
    dot_q8_0_q8_1: neon::neon_i8mm_dot_q8_0_q8_1,
    vec_dot_q8_0_q8_1: neon::neon_i8mm_vec_dot_q8_0_q8_1,
};

impl CpuKernelTable {
    /// Static dispatch table for portable scalar operations.
    #[must_use]
    pub const fn scalar() -> &'static Self {
        &TABLE_SCALAR
    }

    /// Retrieve the dispatch table corresponding to a specific tier.
    #[must_use]
    pub const fn for_tier(tier: CpuKernelTier) -> &'static Self {
        match tier {
            CpuKernelTier::Scalar => &TABLE_SCALAR,
            CpuKernelTier::Avx2Fma => &TABLE_AVX2,
            CpuKernelTier::AvxVnni => &TABLE_AVX_VNNI,
            CpuKernelTier::Avx512 => &TABLE_AVX512,
            CpuKernelTier::Avx512Vnni => &TABLE_AVX512_VNNI,
            CpuKernelTier::NeonDotprod => &TABLE_NEON_DOTPROD,
            CpuKernelTier::NeonI8mm => &TABLE_NEON_I8MM,
        }
    }

    /// Single-block dot product of unsigned 4-bit nibbles with signed 8-bit activations.
    #[inline]
    #[must_use]
    pub fn dot_affine4_q8_1(&self, qs: &[i8], packed_u4: &[u32]) -> i32 {
        (self.dot_affine4_q8_1)(qs, packed_u4)
    }

    /// 4-row simultaneous block dot product of 4-bit nibbles with signed 8-bit activations.
    #[inline]
    #[must_use]
    pub fn dot_affine4_q8_1_x4(
        &self,
        qs: &[i8],
        w0: &[u32],
        w1: &[u32],
        w2: &[u32],
        w3: &[u32],
    ) -> [i32; 4] {
        (self.dot_affine4_q8_1_x4)(qs, w0, w1, w2, w3)
    }

    /// Fused evaluation of one interleaved 4-row tile against every activation block.
    ///
    /// See [`tile_qmv::qmv_tile_affine4_q8_1_with`] for the operand layout and reference.
    #[inline]
    #[must_use]
    pub fn qmv_tile_affine4_q8_1<S: tile_qmv::TileParam, B: tile_qmv::TileParam, X: Q8_1Block>(
        &self,
        tile_words: &[TileBlockWords],
        scales: &[[S; tile_qmv::TILE_LANES]],
        biases: &[[B; tile_qmv::TILE_LANES]],
        blocks_per_group: usize,
        x: &[X],
    ) -> TileLanes {
        tile_qmv::qmv_tile_affine4_q8_1_for_tier(
            self.tier,
            self.dot_affine4_q8_1_x4,
            tile_words,
            scales,
            biases,
            blocks_per_group,
            x,
        )
    }

    /// Fused multi-token evaluation of one interleaved 4-row tile across `NT` activation rows.
    #[inline]
    #[must_use]
    pub fn qmm_tile_affine4_q8_1<
        const NT: usize,
        S: tile_qmv::TileParam,
        B: tile_qmv::TileParam,
        X: Q8_1Block,
    >(
        &self,
        tile_words: &[TileBlockWords],
        scales: &[[S; tile_qmv::TILE_LANES]],
        biases: &[[B; tile_qmv::TILE_LANES]],
        blocks_per_group: usize,
        x: [&[X]; NT],
    ) -> [TileLanes; NT] {
        tile_qmv::qmm_tile_affine4_q8_1_for_tier(
            self.tier,
            self.dot_affine4_q8_1_x4,
            tile_words,
            scales,
            biases,
            blocks_per_group,
            x,
        )
    }

    /// Fused single-token evaluation of two interleaved 4-row tiles (`tile_a` and `tile_b`).
    #[inline]
    #[must_use]
    pub fn qmv_tile_pair_affine4_q8_1<
        S: tile_qmv::TileParam,
        B: tile_qmv::TileParam,
        X: Q8_1Block,
    >(
        &self,
        tile_a: (
            &[TileBlockWords],
            &[[S; tile_qmv::TILE_LANES]],
            &[[B; tile_qmv::TILE_LANES]],
        ),
        tile_b: (
            &[TileBlockWords],
            &[[S; tile_qmv::TILE_LANES]],
            &[[B; tile_qmv::TILE_LANES]],
        ),
        blocks_per_group: usize,
        x: &[X],
    ) -> (TileLanes, TileLanes) {
        tile_qmv::qmv_tile_pair_affine4_q8_1_for_tier(
            self.tier,
            self.dot_affine4_q8_1_x4,
            tile_a,
            tile_b,
            blocks_per_group,
            x,
        )
    }

    /// Integer dot product of a `Q4_K` 32-weight subblock with a `Q8_K` subblock.
    #[inline]
    #[must_use]
    pub fn dot_q4_k_q8_k_subblock(&self, qs: &[i8], packed_u4: &[u32]) -> i32 {
        (self.dot_q4_k_q8_k_subblock)(qs, packed_u4)
    }

    /// Full `Q4_K` superblock dot product with a `Q8_K` superblock.
    #[inline]
    #[must_use]
    pub fn vec_dot_q4_k_q8_k_block(&self, w: &BlockQ4_K, x: &BlockQ8_K) -> f32 {
        (self.vec_dot_q4_k_q8_k)(
            w.d_f32(),
            w.dmin_f32(),
            &w.scales,
            &w.qs,
            x.d,
            &x.qs,
            &x.bsums,
        )
    }

    /// Dot product of a slice of `Q4_K` superblocks with `Q8_K` superblocks.
    #[inline]
    #[must_use]
    pub fn vec_dot_q4_k_q8_k_blocks(&self, w_blocks: &[BlockQ4_K], x_blocks: &[BlockQ8_K]) -> f32 {
        let mut total = 0.0f32;
        for (w, x) in w_blocks.iter().zip(x_blocks.iter()) {
            total += self.vec_dot_q4_k_q8_k_block(w, x);
        }
        total
    }

    /// Integer dot product of `IQ4_NL` codebook weights with `Q8_1` activations.
    #[inline]
    #[must_use]
    pub fn dot_iq4_nl_q8_1(&self, codes: &[i8], qs: &[i8], q_sum: i32) -> i32 {
        (self.dot_iq4_nl_q8_1)(codes, qs, q_sum)
    }

    /// Full `IQ4_NL` block dot product with a `Q8_1` block.
    #[inline]
    #[must_use]
    pub fn vec_dot_iq4_nl_q8_1_block(&self, w: &BlockIQ4_NL, x: &BlockQ8_1) -> f32 {
        let codes = w.unpack_codebook_i8();
        (self.vec_dot_iq4_nl_q8_1)(w.d_f32(), &codes, x.d, x.sum, &x.qs)
    }

    /// Dot product of a slice of `IQ4_NL` blocks with `Q8_1` blocks.
    #[inline]
    #[must_use]
    pub fn vec_dot_iq4_nl_q8_1_blocks(
        &self,
        w_blocks: &[BlockIQ4_NL],
        x_blocks: &[BlockQ8_1],
    ) -> f32 {
        let mut total = 0.0f32;
        for (w, x) in w_blocks.iter().zip(x_blocks.iter()) {
            total += self.vec_dot_iq4_nl_q8_1_block(w, x);
        }
        total
    }

    /// Integer dot product of `Q8_0` weights with `Q8_1` activations.
    #[inline]
    #[must_use]
    pub fn dot_q8_0_q8_1(&self, w_qs: &[i8], x_qs: &[i8], q_sum: i32) -> i32 {
        (self.dot_q8_0_q8_1)(w_qs, x_qs, q_sum)
    }

    /// Full `Q8_0` block dot product with a `Q8_1` block.
    #[inline]
    #[must_use]
    pub fn vec_dot_q8_0_q8_1_block(&self, w: &BlockQ8_0, x: &BlockQ8_1) -> f32 {
        (self.vec_dot_q8_0_q8_1)(w.d_f32(), &w.qs, x.d, x.sum, &x.qs)
    }

    /// Dot product of a slice of `Q8_0` blocks with `Q8_1` blocks.
    #[inline]
    #[must_use]
    pub fn vec_dot_q8_0_q8_1_blocks(&self, w_blocks: &[BlockQ8_0], x_blocks: &[BlockQ8_1]) -> f32 {
        let mut total = 0.0f32;
        for (w, x) in w_blocks.iter().zip(x_blocks.iter()) {
            total += self.vec_dot_q8_0_q8_1_block(w, x);
        }
        total
    }

    /// Fused evaluation of one 4-row `Q8_0` tile against `Q8_1` activation blocks.
    #[inline]
    #[must_use]
    pub fn qmv_tile_q8_0_q8_1<W: Q8_0Block, X: Q8_1Block>(
        &self,
        tile_blocks: &[[W; tile_qmv::TILE_LANES]],
        x: &[X],
    ) -> TileLanes {
        tile_gguf::qmv_tile_q8_0_q8_1_for_tier(self.tier, tile_blocks, x)
    }

    /// Fused evaluation of two 4-row `Q8_0` tiles against `Q8_1` activation blocks in a single pass.
    #[inline]
    #[must_use]
    pub fn qmv_tile_pair_q8_0_q8_1<W: Q8_0Block, X: Q8_1Block>(
        &self,
        tile_a: &[[W; tile_qmv::TILE_LANES]],
        tile_b: &[[W; tile_qmv::TILE_LANES]],
        x: &[X],
    ) -> (TileLanes, TileLanes) {
        tile_gguf::qmv_tile_pair_q8_0_q8_1_for_tier(self.tier, tile_a, tile_b, x)
    }

    /// Fused evaluation of one 4-row `IQ4_NL` tile against `Q8_1` activation blocks.
    #[inline]
    #[must_use]
    pub fn qmv_tile_iq4_nl_q8_1<W: Iq4NlBlock, X: Q8_1Block>(
        &self,
        tile_blocks: &[[W; tile_qmv::TILE_LANES]],
        x: &[X],
    ) -> TileLanes {
        tile_gguf::qmv_tile_iq4_nl_q8_1_for_tier(self.tier, tile_blocks, x)
    }

    /// Fused evaluation of one 4-row `Q4_K` tile against `Q8_K` activation super-blocks.
    #[inline]
    #[must_use]
    pub fn qmv_tile_q4_k_q8_k<W: Q4kBlock, X: Q8kBlock>(
        &self,
        tile_blocks: &[[W; tile_qmv::TILE_LANES]],
        x: &[X],
    ) -> TileLanes {
        tile_gguf::qmv_tile_q4_k_q8_k_for_tier(self.tier, tile_blocks, x)
    }

    /// Full `Q6_K` super-block dot product with a `Q8_K` super-block.
    #[inline]
    #[must_use]
    pub fn vec_dot_q6_k_q8_k<W: Q6kBlock, X: Q8kBlock>(&self, w_blk: &W, x_blk: &X) -> f32 {
        tile_gguf::vec_dot_q6_k_q8_k_for_tier(self.tier, w_blk, x_blk)
    }

    /// Fused evaluation of one 4-row `Q6_K` tile against `Q8_K` activation super-blocks.
    #[inline]
    #[must_use]
    pub fn qmv_tile_q6_k_q8_k<W: Q6kBlock, X: Q8kBlock>(
        &self,
        tile_blocks: &[[W; tile_qmv::TILE_LANES]],
        x: &[X],
    ) -> TileLanes {
        tile_gguf::qmv_tile_q6_k_q8_k_for_tier(self.tier, tile_blocks, x)
    }

    /// Fused evaluation of one 4-row `Q5_K` tile against `Q8_K` activation super-blocks (`L180.B`).
    #[inline]
    #[must_use]
    pub fn qmv_tile_q5_k_q8_k<W: Q5kBlock, X: Q8kBlock>(
        &self,
        tile_blocks: &[[W; tile_qmv::TILE_LANES]],
        x: &[X],
    ) -> TileLanes {
        tile_gguf::qmv_tile_q5_k_q8_k_for_tier(self.tier, tile_blocks, x)
    }

    /// Fused evaluation of one 4-row `Q3_K` tile against `Q8_K` activation super-blocks (`L180.B`).
    #[inline]
    #[must_use]
    pub fn qmv_tile_q3_k_q8_k<W: Q3kBlock, X: Q8kBlock>(
        &self,
        tile_blocks: &[[W; tile_qmv::TILE_LANES]],
        x: &[X],
    ) -> TileLanes {
        tile_gguf::qmv_tile_q3_k_q8_k_for_tier(self.tier, tile_blocks, x)
    }

    /// Fused evaluation of one 4-row `Q2_K` tile against `Q8_K` activation super-blocks (`L180.B`).
    #[inline]
    #[must_use]
    pub fn qmv_tile_q2_k_q8_k<W: Q2kBlock, X: Q8kBlock>(
        &self,
        tile_blocks: &[[W; tile_qmv::TILE_LANES]],
        x: &[X],
    ) -> TileLanes {
        tile_gguf::qmv_tile_q2_k_q8_k_for_tier(self.tier, tile_blocks, x)
    }

    /// Fused evaluation of one 4-row `IQ4_XS` tile against `Q8_K` activation super-blocks (`L180.B`).
    #[inline]
    #[must_use]
    pub fn qmv_tile_iq4_xs_q8_k<W: Iq4XsBlock, X: Q8kBlock>(
        &self,
        tile_blocks: &[[W; tile_qmv::TILE_LANES]],
        x: &[X],
    ) -> TileLanes {
        tile_gguf::qmv_tile_iq4_xs_q8_k_for_tier(self.tier, tile_blocks, x)
    }

    /// Fused evaluation of two 4-row `Q3_K` tiles (`tile_a`, `tile_b`) against `Q8_K` super-blocks (`L195.C`).
    #[inline]
    #[must_use]
    pub fn qmv_tile_pair_q3_k_q8_k<W: Q3kBlock, X: Q8kBlock>(
        &self,
        tile_a: &[[W; tile_qmv::TILE_LANES]],
        tile_b: &[[W; tile_qmv::TILE_LANES]],
        x: &[X],
    ) -> (TileLanes, TileLanes) {
        strata_q3k::qmv_tile_pair_q3_k_q8_k_direct(self.tier, tile_a, tile_b, x)
    }

    /// Single-row `Q3_K × Q8_K` dot product for tail rows (`L195.C`).
    #[inline]
    #[must_use]
    pub fn vec_dot_q3_k_q8_k<W: Q3kBlock, X: Q8kBlock>(
        &self,
        w_blocks: &[W],
        x_blocks: &[X],
    ) -> f32 {
        strata_q3k::vec_dot_q3_k_q8_k_for_tier(self.tier, w_blocks, x_blocks)
    }

    /// Zero-copy 4-row `Q4_0` tile evaluation against `Q8_1` activation blocks (`L195.C`).
    #[inline]
    #[must_use]
    pub fn qmv_tile_q4_0_q8_1<W: Q4_0Block, X: Q8_1Block>(
        &self,
        tile_blocks: &[[W; tile_qmv::TILE_LANES]],
        x: &[X],
    ) -> TileLanes {
        tile_gguf::qmv_tile_q4_0_q8_1_for_tier(self.tier, tile_blocks, x)
    }

    /// Zero-copy 8-row (`tile_a`, `tile_b`) `Q4_0` tile evaluation against `Q8_1` blocks (`L195.C`).
    #[inline]
    #[must_use]
    pub fn qmv_tile_pair_q4_0_q8_1<W: Q4_0Block, X: Q8_1Block>(
        &self,
        tile_a: &[[W; tile_qmv::TILE_LANES]],
        tile_b: &[[W; tile_qmv::TILE_LANES]],
        x: &[X],
    ) -> (TileLanes, TileLanes) {
        tile_gguf::qmv_tile_pair_q4_0_q8_1_for_tier(self.tier, tile_a, tile_b, x)
    }

    /// Hardware-dispatched `BF16` dot-product capability check for this tier (`L196.C`).
    #[inline]
    #[must_use]
    pub fn has_hw_bf16_dot(&self) -> bool {
        tile_bf16::has_hw_bf16_dot_for_tier(self.tier)
    }

    /// Hardware-dispatched `F32 -> BF16` round-to-nearest-even conversion (`L196.C`).
    #[inline]
    pub fn quantize_f32_to_bf16(&self, src: &[f32], dst: &mut [u16]) {
        tile_bf16::quantize_f32_to_bf16_for_tier(self.tier, src, dst);
    }

    /// Hardware-dispatched dual-term `F32 -> (BF16_hi, BF16_lo)` decomposition (`L196.C`).
    #[inline]
    pub fn split_f32_to_bf16_pair(&self, src: &[f32], dst_hi: &mut [u16], dst_lo: &mut [u16]) {
        tile_bf16::split_f32_to_bf16_pair_for_tier(self.tier, src, dst_hi, dst_lo);
    }

    /// Register-fused single-row `BF16 × F32 -> F32` dot product (`L195.C`, `L196.C`).
    #[inline]
    #[must_use]
    pub fn dot_bf16_f32(&self, row_bytes: &[u8], x: &[f32]) -> f32 {
        tile_bf16::dot_bf16_f32_for_tier(self.tier, row_bytes, x)
    }

    /// Register-fused 4-row `BF16 × F32 -> [f32; 4]` GEMV tile (`L195.C`, `L196.C`).
    #[inline]
    #[must_use]
    pub fn qmv_tile_bf16_f32(&self, rows: [&[u8]; tile_qmv::TILE_LANES], x: &[f32]) -> TileLanes {
        tile_bf16::qmv_tile_bf16_f32_for_tier(self.tier, rows, x)
    }

    /// Register-fused 8-row `BF16 × F32 -> [f32; 8]` GEMV tile (`L196.C`).
    #[inline]
    #[must_use]
    pub fn qmv_tile8_bf16_f32(
        &self,
        rows: [&[u8]; tile_bf16::BF16_TILE8_LANES],
        x: &[f32],
    ) -> [f32; tile_bf16::BF16_TILE8_LANES] {
        tile_bf16::qmv_tile8_bf16_f32_for_tier(self.tier, rows, x)
    }

    /// Single-row dual-term `BF16 × (BF16_hi, BF16_lo) -> f32` dot product (`L196.C`).
    #[inline]
    #[must_use]
    pub fn dot_bf16_pair(&self, row_bytes: &[u8], x: &[f32], x_hi: &[u16], x_lo: &[u16]) -> f32 {
        tile_bf16::dot_bf16_pair_for_tier(self.tier, row_bytes, x, x_hi, x_lo)
    }

    /// 4-row dual-term `BF16 × (BF16_hi, BF16_lo) -> [f32; 4]` GEMV tile (`L196.C`).
    #[inline]
    #[must_use]
    pub fn qmv_tile_bf16_pair(
        &self,
        rows: [&[u8]; tile_qmv::TILE_LANES],
        x: &[f32],
        x_hi: &[u16],
        x_lo: &[u16],
    ) -> TileLanes {
        tile_bf16::qmv_tile_bf16_pair_for_tier(self.tier, rows, x, x_hi, x_lo)
    }

    /// 8-row dual-term `BF16 × (BF16_hi, BF16_lo) -> [f32; 8]` GEMV tile (`L196.C`).
    #[inline]
    #[must_use]
    pub fn qmv_tile8_bf16_pair(
        &self,
        rows: [&[u8]; tile_bf16::BF16_TILE8_LANES],
        x: &[f32],
        x_hi: &[u16],
        x_lo: &[u16],
    ) -> [f32; tile_bf16::BF16_TILE8_LANES] {
        tile_bf16::qmv_tile8_bf16_pair_for_tier(self.tier, rows, x, x_hi, x_lo)
    }

    /// Register-fused 4-row × `NT`-token `BF16 × F32 -> [[f32; 4]; NT]` GEMM tile (`L195.C`, `L196.C`).
    #[inline]
    #[must_use]
    pub fn qmm_tile_bf16_f32<const NT: usize>(
        &self,
        rows: [&[u8]; tile_qmv::TILE_LANES],
        x_rows: [&[f32]; NT],
    ) -> [TileLanes; NT] {
        tile_bf16::qmm_tile_bf16_f32_for_tier(self.tier, rows, x_rows)
    }

    /// Single-row pre-converted `BF16 × BF16 -> f32` dot product (`VDPBF16PS` / `BFDOT`, `L196.C`).
    #[inline]
    #[must_use]
    pub fn dot_bf16_bf16(&self, row_bytes: &[u8], x_bf16: &[u16]) -> f32 {
        tile_bf16::dot_bf16_bf16_for_tier(self.tier, row_bytes, x_bf16)
    }

    /// 4-row pre-converted `BF16 × BF16 -> [f32; 4]` GEMV tile (`VDPBF16PS` / `BFDOT`, `L196.C`).
    #[inline]
    #[must_use]
    pub fn qmv_tile_bf16_bf16(
        &self,
        rows: [&[u8]; tile_qmv::TILE_LANES],
        x_bf16: &[u16],
    ) -> TileLanes {
        tile_bf16::qmv_tile_bf16_bf16_for_tier(self.tier, rows, x_bf16)
    }

    /// 8-row pre-converted `BF16 × BF16 -> [f32; 8]` GEMV tile (`VDPBF16PS` / `BFDOT`, `L196.C`).
    #[inline]
    #[must_use]
    pub fn qmv_tile8_bf16_bf16(
        &self,
        rows: [&[u8]; tile_bf16::BF16_TILE8_LANES],
        x_bf16: &[u16],
    ) -> [f32; tile_bf16::BF16_TILE8_LANES] {
        tile_bf16::qmv_tile8_bf16_bf16_for_tier(self.tier, rows, x_bf16)
    }

    /// 4-row × `NT`-token pre-converted `BF16 × BF16 -> [[f32; 4]; NT]` GEMM tile (`L196.C`).
    #[inline]
    #[must_use]
    pub fn qmm_tile_bf16_bf16<const NT: usize>(
        &self,
        rows: [&[u8]; tile_qmv::TILE_LANES],
        x_rows: [&[u16]; NT],
    ) -> [TileLanes; NT] {
        tile_bf16::qmm_tile_bf16_bf16_for_tier(self.tier, rows, x_rows)
    }

    /// Zero-copy contiguous single-row `Q8_0 × Q8_1 -> f32` dot product (`L196.C`).
    #[inline]
    #[must_use]
    pub fn dot_row_q8_0_q8_1<X: Q8_1Block>(&self, row: &[u8], x: &[X]) -> f32 {
        tile_gguf::dot_row_q8_0_q8_1_for_tier(self.tier, row, x)
    }

    /// Zero-copy contiguous 4-row `Q8_0 × Q8_1 -> [f32; 4]` GEMV tile (`L196.C`).
    #[inline]
    #[must_use]
    pub fn qmv_rows4_q8_0_q8_1<X: Q8_1Block>(
        &self,
        rows: [&[u8]; tile_qmv::TILE_LANES],
        x: &[X],
    ) -> TileLanes {
        tile_gguf::qmv_rows4_q8_0_q8_1_for_tier(self.tier, rows, x)
    }

    /// Zero-copy contiguous 8-row `Q8_0 × Q8_1 -> [f32; 8]` GEMV tile (`L196.C`).
    #[inline]
    #[must_use]
    pub fn qmv_rows8_q8_0_q8_1<X: Q8_1Block>(
        &self,
        rows: [&[u8]; tile_gguf::Q8_TILE8_LANES],
        x: &[X],
    ) -> [f32; tile_gguf::Q8_TILE8_LANES] {
        tile_gguf::qmv_rows8_q8_0_q8_1_for_tier(self.tier, rows, x)
    }

    /// Zero-copy register-blocked 4-row × 4-token `Q8_0 × Q8_1 -> [[f32; 4]; 4]` GEMM tile.
    #[inline]
    #[must_use]
    pub fn qmm_rows4_tok4_q8_0_q8_1<X: Q8_1Block>(
        &self,
        rows: [&[u8]; tile_qmv::TILE_LANES],
        xs: [&[X]; tile_gguf::Q8_GEMM_TOK_LANES],
    ) -> [[f32; tile_qmv::TILE_LANES]; tile_gguf::Q8_GEMM_TOK_LANES] {
        tile_gguf::qmm_rows4_tok4_q8_0_q8_1_for_tier(self.tier, rows, xs)
    }

    /// Zero-copy register-blocked 4-row × 4-token `Q8_0 × Q8_1` accumulating GEMM micro-kernel.
    #[inline]
    pub fn qmm_rows4_tok4_q8_0_q8_1_acc<X: Q8_1Block>(
        &self,
        rows: [&[u8]; tile_qmv::TILE_LANES],
        xs: [&[X]; tile_gguf::Q8_GEMM_TOK_LANES],
        acc: &mut [[f32; tile_qmv::TILE_LANES]; tile_gguf::Q8_GEMM_TOK_LANES],
    ) {
        tile_gguf::qmm_rows4_tok4_q8_0_q8_1_acc_for_tier(self.tier, rows, xs, acc);
    }

    /// Zero-copy contiguous single-row `IQ4_NL × Q8_1 -> f32` dot product.
    #[inline]
    #[must_use]
    pub fn dot_row_iq4_nl_q8_1<X: Q8_1Block>(&self, row: &[u8], x: &[X]) -> f32 {
        tile_gguf::dot_row_iq4_nl_q8_1_for_tier(self.tier, row, x)
    }

    /// Zero-copy contiguous 4-row `IQ4_NL × Q8_1 -> [f32; 4]` GEMV tile.
    #[inline]
    #[must_use]
    pub fn qmv_rows4_iq4_nl_q8_1<X: Q8_1Block>(
        &self,
        rows: [&[u8]; tile_qmv::TILE_LANES],
        x: &[X],
    ) -> TileLanes {
        tile_gguf::qmv_rows4_iq4_nl_q8_1_for_tier(self.tier, rows, x)
    }

    /// Zero-copy contiguous 8-row `IQ4_NL × Q8_1 -> [f32; 8]` GEMV tile.
    #[inline]
    #[must_use]
    pub fn qmv_rows8_iq4_nl_q8_1<X: Q8_1Block>(
        &self,
        rows: [&[u8]; tile_gguf::IQ4_TILE8_LANES],
        x: &[X],
    ) -> [f32; tile_gguf::IQ4_TILE8_LANES] {
        tile_gguf::qmv_rows8_iq4_nl_q8_1_for_tier(self.tier, rows, x)
    }

    /// Zero-copy register-blocked 4-row × 4-token `IQ4_NL × Q8_1 -> [[f32; 4]; 4]` GEMM tile.
    #[inline]
    #[must_use]
    pub fn qmm_rows4_tok4_iq4_nl_q8_1<X: Q8_1Block>(
        &self,
        rows: [&[u8]; tile_qmv::TILE_LANES],
        xs: [&[X]; tile_gguf::IQ4_GEMM_TOK_LANES],
    ) -> [[f32; tile_qmv::TILE_LANES]; tile_gguf::IQ4_GEMM_TOK_LANES] {
        tile_gguf::qmm_rows4_tok4_iq4_nl_q8_1_for_tier(self.tier, rows, xs)
    }

    /// Zero-copy register-blocked 4-row × 4-token `IQ4_NL × Q8_1` accumulating GEMM micro-kernel.
    #[inline]
    pub fn qmm_rows4_tok4_iq4_nl_q8_1_acc<X: Q8_1Block>(
        &self,
        rows: [&[u8]; tile_qmv::TILE_LANES],
        xs: [&[X]; tile_gguf::IQ4_GEMM_TOK_LANES],
        acc: &mut [[f32; tile_qmv::TILE_LANES]; tile_gguf::IQ4_GEMM_TOK_LANES],
    ) {
        tile_gguf::qmm_rows4_tok4_iq4_nl_q8_1_acc_for_tier(self.tier, rows, xs, acc);
    }

    /// Zero-copy contiguous single-row `Q4_0 × Q8_1 -> f32` dot product (`L196.C`).
    #[inline]
    #[must_use]
    pub fn dot_row_q4_0_q8_1<X: Q8_1Block>(&self, row: &[u8], x: &[X]) -> f32 {
        tile_gguf::dot_row_q4_0_q8_1_for_tier(self.tier, row, x)
    }

    /// Zero-copy contiguous 4-row `Q4_0 × Q8_1 -> [f32; 4]` GEMV tile (`L196.C`).
    #[inline]
    #[must_use]
    pub fn qmv_rows4_q4_0_q8_1<X: Q8_1Block>(
        &self,
        rows: [&[u8]; tile_qmv::TILE_LANES],
        x: &[X],
    ) -> TileLanes {
        tile_gguf::qmv_rows4_q4_0_q8_1_for_tier(self.tier, rows, x)
    }

    /// Zero-copy contiguous 8-row `Q4_0 × Q8_1 -> [f32; 8]` GEMV tile (`L196.C`).
    #[inline]
    #[must_use]
    pub fn qmv_rows8_q4_0_q8_1<X: Q8_1Block>(
        &self,
        rows: [&[u8]; tile_gguf::Q8_TILE8_LANES],
        x: &[X],
    ) -> [f32; tile_gguf::Q8_TILE8_LANES] {
        tile_gguf::qmv_rows8_q4_0_q8_1_for_tier(self.tier, rows, x)
    }

    /// Contiguous single-row `Q8_0 × F32 -> f32` dot product (`L196.C`).
    #[inline]
    #[must_use]
    pub fn dot_row_q8_0_f32(&self, row: &[u8], x: &[f32]) -> f32 {
        tile_gguf::dot_row_q8_0_f32_for_tier(self.tier, row, x)
    }

    /// Contiguous 4-row `Q8_0 × F32 -> [f32; 4]` GEMV tile (`L196.C`).
    #[inline]
    #[must_use]
    pub fn qmv_rows4_q8_0_f32(&self, rows: [&[u8]; tile_qmv::TILE_LANES], x: &[f32]) -> TileLanes {
        tile_gguf::qmv_rows4_q8_0_f32_for_tier(self.tier, rows, x)
    }

    /// Contiguous single-row `Q4_0 × F32 -> f32` dot product (`L196.C`).
    #[inline]
    #[must_use]
    pub fn dot_row_q4_0_f32(&self, row: &[u8], x: &[f32]) -> f32 {
        tile_gguf::dot_row_q4_0_f32_for_tier(self.tier, row, x)
    }

    /// Contiguous 4-row `Q4_0 × F32 -> [f32; 4]` GEMV tile (`L196.C`).
    #[inline]
    #[must_use]
    pub fn qmv_rows4_q4_0_f32(&self, rows: [&[u8]; tile_qmv::TILE_LANES], x: &[f32]) -> TileLanes {
        tile_gguf::qmv_rows4_q4_0_f32_for_tier(self.tier, rows, x)
    }

    /// L1D-tiled `S = 128` Gated `DeltaNet` head recurrence step (`L195.C`, `L196.C`).
    #[inline]
    pub fn gdn_update_head_s128(
        &self,
        state_h: &mut [f32],
        params: GdnHeadStepParams<'_>,
        y_h: &mut [f32],
    ) {
        gdn_simd::gdn_update_head_s128_for_tier(self.tier, state_h, params, y_h);
    }

    /// Vectorized GDN head L2-normalization (`f64` sum-of-squares, `L196.C`).
    #[inline]
    pub fn gdn_l2_norm_heads(
        &self,
        data: &mut [f32],
        rows: usize,
        cols: usize,
        eps: f32,
        post_scale: f32,
    ) {
        gdn_simd::gdn_l2_norm_heads_for_tier(self.tier, data, rows, cols, eps, post_scale);
    }

    /// Vectorized single-stream Hyper-Connection gated accumulation (`L196.C`).
    #[inline]
    pub fn hc_mix_accum_stream(&self, xn_s: &[f32], up_s: &[f32], inv_hc: f32, acc: &mut [f32]) {
        gdn_simd::hc_mix_accum_stream_for_tier(self.tier, xn_s, up_s, inv_hc, acc);
    }

    /// Vectorized Hyper-Connection stream mixing (`L195.C`, `L196.C`).
    #[inline]
    pub fn hc_mix_streams(
        &self,
        xn: &[f32],
        up: &[f32],
        streams: usize,
        width: usize,
        inv_hc: f32,
        mixed_out: &mut [f32],
    ) {
        gdn_simd::hc_mix_streams_for_tier(self.tier, xn, up, streams, width, inv_hc, mixed_out);
    }
}
