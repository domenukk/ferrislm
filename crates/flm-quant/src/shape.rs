//! Dimensions, shape calculations, and parameter traits for quantized tensors.

use flm_common::{Error, ExpertId, Result};
pub use flm_cpu_kernels::kernels::tile_qmv::{
    ScaleBiasParam, ScaleBiasParam as QuantParam, TileParam,
};

use crate::{
    format::{NIBBLES_PER_U32, packed_row_words},
    matmul::QuantizedMatrix,
};

/// Maximum number of group sums allocated on the stack to prevent heap allocation in hot loops.
pub const MAX_STACK_GROUPS: usize = 256;

/// Dimensions and grouping parameters for a 4-bit affine quantized matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantizedShape {
    /// Number of output features (rows of the matrix).
    pub out_features: usize,
    /// Number of input features (columns of the matrix).
    pub in_features: usize,
    /// Elements per quantization group (typically 64).
    pub group_size: usize,
}

impl QuantizedShape {
    /// Create a new quantized matrix shape.
    #[inline]
    #[must_use]
    pub const fn new(out_features: usize, in_features: usize, group_size: usize) -> Self {
        Self {
            out_features,
            in_features,
            group_size,
        }
    }

    /// Try to create a new quantized matrix shape, verifying that `group_size > 0`.
    ///
    /// # Errors
    /// Returns [`crate::error::QuantError::InvalidGroupSize`] if `group_size == 0`.
    pub const fn try_new(
        out_features: usize,
        in_features: usize,
        group_size: usize,
    ) -> Result<Self, crate::error::QuantError> {
        if group_size == 0 {
            return Err(crate::error::QuantError::InvalidGroupSize(0));
        }
        Ok(Self {
            out_features,
            in_features,
            group_size,
        })
    }

    /// Number of packed 32-bit words per row (`ceil(in_features / 8)`).
    #[inline]
    #[must_use]
    pub const fn words_per_row(self) -> usize {
        packed_row_words(self.in_features)
    }

    /// Number of scale/bias groups per row (`ceil(in_features / group_size)`).
    #[inline]
    #[must_use]
    pub const fn groups_per_row(self) -> usize {
        if self.group_size == 0 {
            0
        } else {
            self.in_features.div_ceil(self.group_size)
        }
    }

    /// Number of packed 32-bit words per quantization group (`ceil(group_size / 8)`).
    #[inline]
    #[must_use]
    pub const fn words_per_group(self) -> usize {
        self.group_size.div_ceil(NIBBLES_PER_U32)
    }

    /// Total number of unquantized float elements (`out_features * in_features`).
    #[inline]
    #[must_use]
    pub const fn total_elements(self) -> Option<usize> {
        self.out_features.checked_mul(self.in_features)
    }

    /// Total packed 32-bit words across all rows.
    #[inline]
    #[must_use]
    pub const fn total_words(self) -> usize {
        self.out_features.saturating_mul(self.words_per_row())
    }

    /// Total scale/bias parameters across all rows.
    #[inline]
    #[must_use]
    pub const fn total_groups(self) -> usize {
        self.out_features.saturating_mul(self.groups_per_row())
    }

    /// Number of completely full quantization groups per row.
    #[inline]
    #[must_use]
    pub const fn full_groups(self) -> usize {
        if self.group_size == 0 {
            0
        } else {
            self.in_features.div_euclid(self.group_size)
        }
    }
}

/// Smallest `weight_bytes * num_tokens` work per participating pool thread (`128 KiB`).
pub const MIN_WORK_BYTES_PER_THREAD: usize = 128 * 1024;
/// Column blocks per pool thread; several per thread let fast threads absorb slow ones.
pub const BLOCKS_PER_THREAD: usize = 4;
/// Work items per pool thread when a matrix has too few weight tiles for [`BLOCKS_PER_THREAD`]
/// column blocks per thread and its tokens are split as well.
pub const TOKEN_SPLIT_ITEMS_PER_THREAD: usize = 8;
/// Fewest tokens per work item of a token split, so each item still reuses its weight tiles.
pub const MIN_TOKENS_PER_ITEM: usize = 16;
/// Tokens whose activations stay L2-resident while a column block's weight tiles stream past.
pub const TOKEN_BLOCK: usize = 64;
/// Tokens quantized per parallel chunk of the activation quantization.
pub const QUANT_TOKENS_PER_CHUNK: usize = 8;

/// Row tiles (columns of `Y`) by tokens (rows of `Y`) of one dynamically claimed work item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileBlockShape {
    /// Number of weight row tiles per claimed column block.
    pub tiles: usize,
    /// Number of tokens per claimed row block.
    pub tokens: usize,
}

impl TileBlockShape {
    /// Splits the row-major `[tokens, out_features]` output `data` into blocks of this shape
    /// where each weight tile covers `tile_rows` output columns.
    #[inline]
    #[must_use]
    pub const fn split(
        self,
        data: &mut [f32],
        out_features: usize,
        tile_rows: usize,
    ) -> flm_common::parallel_scoped::ColumnSplit<'_, f32> {
        flm_common::parallel_scoped::ColumnSplit {
            data,
            row_len: out_features,
            block_cols: self.tiles * tile_rows,
            block_rows: self.tokens,
        }
    }

    /// Computes the dynamically claimed work-item shape for a `num_tokens`-token product.
    ///
    /// Caps participating threads to `group_work_bytes / MIN_WORK_BYTES_PER_THREAD` so small
    /// single-token projections run inline or on a few threads instead of waking the whole pool,
    /// while large or multi-token dispatches use [`BLOCKS_PER_THREAD`] blocks per thread.
    #[must_use]
    pub fn for_group(
        row_tiles: usize,
        num_tokens: usize,
        group_work_bytes: usize,
        group_mats: usize,
        max_gemm_tokens: usize,
    ) -> Self {
        if group_work_bytes < MIN_WORK_BYTES_PER_THREAD {
            return Self {
                tiles: row_tiles,
                tokens: flm_common::parallel_scoped::ColumnSplit::<f32>::ALL_ROWS,
            };
        }
        let pool_threads = flm_common::parallelism::CpuThreadPool::global_num_threads();
        let active_threads = group_work_bytes
            .div_euclid(MIN_WORK_BYTES_PER_THREAD)
            .clamp(1, pool_threads);
        if active_threads <= 1 {
            return Self {
                tiles: row_tiles,
                tokens: flm_common::parallel_scoped::ColumnSplit::<f32>::ALL_ROWS,
            };
        }
        if active_threads < pool_threads {
            let blocks_for_mat = active_threads.div_ceil(group_mats.max(1)).max(1);
            return Self {
                tiles: row_tiles.div_ceil(blocks_for_mat).max(1),
                tokens: flm_common::parallel_scoped::ColumnSplit::<f32>::ALL_ROWS,
            };
        }
        let column_target = pool_threads * BLOCKS_PER_THREAD;
        let tiles = row_tiles.div_ceil(column_target).max(1);
        let column_blocks = row_tiles.div_ceil(tiles);
        if column_blocks >= column_target {
            return Self {
                tiles,
                tokens: flm_common::parallel_scoped::ColumnSplit::<f32>::ALL_ROWS,
            };
        }
        let token_blocks =
            (pool_threads * TOKEN_SPLIT_ITEMS_PER_THREAD).div_ceil(column_blocks.max(1));
        let tokens = num_tokens
            .div_ceil(token_blocks.max(1))
            .next_multiple_of(max_gemm_tokens.max(1))
            .max(MIN_TOKENS_PER_ITEM);
        Self { tiles, tokens }
    }
}

/// Borrowed view of packed 4-bit weights, scales, and biases across stacked experts.
#[derive(Clone, Copy, Debug)]
pub struct StackedQuantizedWeights<'a, S = f32, B = f32> {
    /// Packed 4-bit weights for all experts.
    pub w_q: &'a [u32],
    /// Scales for all experts.
    pub scales: &'a [S],
    /// Biases for all experts.
    pub biases: &'a [B],
    /// Number of experts stacked in the buffers.
    pub num_experts: usize,
    /// Matrix dimensions and quantization grouping per expert.
    pub shape: QuantizedShape,
}

impl<'a, S, B> StackedQuantizedWeights<'a, S, B> {
    /// Create a new stacked quantized weights view.
    #[inline]
    #[must_use]
    pub const fn new(
        w_q: &'a [u32],
        scales: &'a [S],
        biases: &'a [B],
        num_experts: usize,
        shape: QuantizedShape,
    ) -> Self {
        Self {
            w_q,
            scales,
            biases,
            num_experts,
            shape,
        }
    }

    /// Create a new stacked quantized weights view from dimensions.
    #[inline]
    #[must_use]
    pub const fn from_dims(
        w_q: &'a [u32],
        scales: &'a [S],
        biases: &'a [B],
        num_experts: usize,
        out_features: usize,
        in_features: usize,
        group_size: usize,
    ) -> Self {
        Self {
            w_q,
            scales,
            biases,
            num_experts,
            shape: QuantizedShape::new(out_features, in_features, group_size),
        }
    }

    /// Validate that stacked buffers are large enough for `num_experts` and `shape`.
    /// # Errors
    /// Returns [`Error::Quant`] if `group_size == 0` or any buffer is too small.
    pub fn validate(&self) -> Result<()> {
        if self.shape.group_size == 0 {
            return Err(Error::Quant(
                "Stacked weights group_size cannot be 0".to_owned(),
            ));
        }
        let (req_words, req_groups) = (
            self.num_experts.saturating_mul(self.shape.total_words()),
            self.num_experts.saturating_mul(self.shape.total_groups()),
        );
        if self.w_q.len() < req_words {
            return Err(Error::Quant(format!(
                "Stacked weights buffer too small: have {}, need {req_words}",
                self.w_q.len()
            )));
        }
        if self.scales.len() < req_groups {
            return Err(Error::Quant(format!(
                "Stacked scales buffer too small: have {}, need {req_groups}",
                self.scales.len()
            )));
        }
        if self.biases.len() < req_groups {
            return Err(Error::Quant(format!(
                "Stacked biases buffer too small: have {}, need {req_groups}",
                self.biases.len()
            )));
        }
        Ok(())
    }

    /// Slice out a single expert's quantized matrix.
    /// # Errors
    /// Returns [`Error::Quant`] if `expert` is out of bounds or slice bounds fail.
    pub fn expert_matrix(&self, expert: impl Into<ExpertId>) -> Result<QuantizedMatrix<'a, S, B>> {
        let exp_id = expert.into().0;
        if exp_id >= self.num_experts {
            return Err(Error::Quant(format!(
                "Expert index {exp_id} out of bounds for {} experts",
                self.num_experts
            )));
        }
        let words_per_expert = self.shape.out_features * self.shape.words_per_row();
        let groups_per_expert = self.shape.out_features * self.shape.groups_per_row();
        let w_slice = self
            .w_q
            .get(exp_id * words_per_expert..(exp_id + 1) * words_per_expert)
            .ok_or_else(|| Error::Quant(format!("Expert {exp_id} w_q slice out of bounds")))?;
        let s_slice = self
            .scales
            .get(exp_id * groups_per_expert..(exp_id + 1) * groups_per_expert)
            .ok_or_else(|| Error::Quant(format!("Expert {exp_id} scales slice out of bounds")))?;
        let b_slice = self
            .biases
            .get(exp_id * groups_per_expert..(exp_id + 1) * groups_per_expert)
            .ok_or_else(|| Error::Quant(format!("Expert {exp_id} biases slice out of bounds")))?;
        Ok(QuantizedMatrix {
            w_q: w_slice,
            scales: s_slice,
            biases: b_slice,
            shape: self.shape,
        })
    }
}

/// Computes the dot product between an 8-element float slice and 8 unpacked 4-bit nibbles.
#[inline]
#[must_use]
pub fn dot_product_nibbles_chunk(x_chunk: &[f32; 8], word: u32) -> f32 {
    (wide::f32x8::new(*x_chunk) * flm_simd::unpack_word_f32x8(word)).reduce_add()
}

/// Computes the dot product between a partial float slice (length < 8) and unpacked 4-bit nibbles.
#[inline]
#[must_use]
pub fn dot_product_nibbles_partial(x_tail: &[f32], word: u32) -> f32 {
    let mut padded = [0.0f32; 8];
    for (dst, &src) in padded.iter_mut().zip(x_tail.iter()) {
        *dst = src;
    }
    dot_product_nibbles_chunk(&padded, word)
}

/// Computes `\sum x_i * w_i` for a single full quantization group using [`flm_simd::group_dot_u4`].
#[inline]
#[must_use]
pub fn compute_full_group_dot(x_group: &[f32], w_group: &[u32]) -> f32 {
    flm_simd::group_dot_u4(x_group, w_group)
}

/// Computes `\sum x_i * w_i` for a tail quantization group.
#[must_use]
pub fn compute_tail_group_dot(
    x: &[f32],
    w_row: &[u32],
    shape: QuantizedShape,
    group_idx: usize,
) -> f32 {
    let group_elem_start = group_idx * shape.group_size;
    let group_word_start = group_idx * shape.words_per_group();
    if group_elem_start >= shape.in_features || group_word_start >= shape.words_per_row() {
        return 0.0;
    }
    let rem_elems = (shape.in_features - group_elem_start).min(shape.group_size);
    let full_words = rem_elems
        .div_euclid(NIBBLES_PER_U32)
        .min(shape.words_per_row() - group_word_start);
    let full_elems = full_words * NIBBLES_PER_U32;

    let mut q_dot_x = if let (Some(x_full), Some(w_full)) = (
        x.get(group_elem_start..group_elem_start + full_elems),
        w_row.get(group_word_start..group_word_start + full_words),
    ) {
        compute_full_group_dot(x_full, w_full)
    } else {
        0.0
    };

    if rem_elems > full_elems
        && let (Some(x_tail), Some(&word)) = (
            x.get(group_elem_start + full_elems..group_elem_start + rem_elems),
            w_row.get(group_word_start + full_words),
        )
    {
        q_dot_x += dot_product_nibbles_partial(x_tail, word);
    }

    q_dot_x
}

/// Computes the sum of elements in `x` for each quantization group.
pub fn compute_x_group_sums(
    x: &[f32],
    in_features: usize,
    group_size: usize,
    group_sums: &mut [f32],
) {
    const LANES: usize = 8;
    for (g, sum_slot) in group_sums.iter_mut().enumerate() {
        let start = g * group_size;
        let end = (start + group_size).min(in_features);
        if let Some(x_slice) = x.get(start..end) {
            let (chunks8, rem8) = x_slice.as_chunks::<LANES>();
            let acc = chunks8
                .iter()
                .fold(wide::f32x8::ZERO, |acc, &c| acc + wide::f32x8::new(c));
            *sum_slot = rem8.iter().fold(acc.reduce_add(), |s, &v| s + v);
        }
    }
}
