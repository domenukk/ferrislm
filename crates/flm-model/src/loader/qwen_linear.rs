//! Geometry of Qwen's fused linear-attention (KDA) tensors, derived per checkpoint.
//!
//! Qwen3.5-style checkpoints store the KDA query, key and value projections **fused** into a
//! single `linear_attn.in_proj_qkv` matrix, and they use fewer key/query heads than value heads.
//! The in-memory [`KdaAttention`](crate::modules::kda::KdaAttention) is uniform: one head count,
//! one head dimension, three separate projections. Loading therefore has to split the fused
//! matrix and replicate every query/key head `expand_factor` times.
//!
//! The geometry that governs that split is a property of the *checkpoint*, not of a particular
//! model tier, so it is read from the safetensors header rather than hardcoded.

use std::sync::Arc;

use flm_common::{Error, Result};
use flm_safetensors::SafeTensors;

use crate::{
    constants::KDA_CONV_KERNEL_SIZE,
    loader::constants::{
        PREFIX_LAYERS, PREFIX_QWEN_LINEAR_ATTN, PROJ_IN_QKV, SUFFIX_A_LOG, SUFFIX_CONV1D_WEIGHT,
        SUFFIX_LINEAR_NORM_WEIGHT, SUFFIX_WEIGHT,
    },
};

/// Number of fused query/key blocks in `in_proj_qkv`: one for Q and one for K.
pub(super) const FUSED_QK_BLOCKS: usize = 2;

/// Prefix for Qwen linear attention tensors at layer `layer`.
#[must_use]
pub(super) fn qwen_linear_prefix(layer: usize) -> String {
    format!("{PREFIX_LAYERS}{layer}{PREFIX_QWEN_LINEAR_ATTN}")
}

/// Prefix for Qwen linear attention tensors at layer `layer`, probing `language_model.model.layers.`
/// and `model.language_model.layers.` (`Qwen4`) when present.
#[must_use]
pub(super) fn qwen_linear_prefix_for(header: &impl QwenLinearHeader, layer: usize) -> String {
    let lm_prefix = format!("language_model.model.layers.{layer}{PREFIX_QWEN_LINEAR_ATTN}");
    if header
        .leading_dim(&format!("{lm_prefix}{PROJ_IN_QKV}{SUFFIX_WEIGHT}"))
        .is_ok()
    {
        return lm_prefix;
    }
    let qwen4_prefix = format!("model.language_model.layers.{layer}{PREFIX_QWEN_LINEAR_ATTN}");
    if header
        .leading_dim(&format!("{qwen4_prefix}{PROJ_IN_QKV}{SUFFIX_WEIGHT}"))
        .is_ok()
    {
        return qwen4_prefix;
    }
    qwen_linear_prefix(layer)
}

/// Per-checkpoint geometry of one Qwen fused linear-attention layer.
///
/// All fields are read from the safetensors header of the layer being loaded; nothing here is
/// specific to a model tier. The invariant that ties them together is
/// `key_heads * expand_factor == value_heads`, which is what lets the loader present a uniform
/// `value_heads x head_dim` projection to the rest of the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct QwenLinearAttnLayout {
    /// Number of query/key heads stored in the checkpoint.
    key_heads: usize,
    /// Number of value heads, which is also the head count of the in-memory module.
    value_heads: usize,
    /// Dimension of a single head, shared by queries, keys and values.
    head_dim: usize,
    /// How many times each stored query/key head is replicated to reach `value_heads`.
    expand_factor: usize,
    /// Depthwise causal short-convolution kernel width.
    conv_kernel_size: usize,
}

impl QwenLinearAttnLayout {
    /// Number of query/key heads stored in the checkpoint.
    #[must_use]
    pub(super) const fn key_heads(self) -> usize {
        self.key_heads
    }

    /// Number of value heads, which is also the head count of the in-memory module.
    #[must_use]
    pub(super) const fn value_heads(self) -> usize {
        self.value_heads
    }

    /// Dimension of a single head.
    #[must_use]
    pub(super) const fn head_dim(self) -> usize {
        self.head_dim
    }

    /// Replication factor applied to every stored query/key head.
    #[must_use]
    pub(super) const fn expand_factor(self) -> usize {
        self.expand_factor
    }

    /// Depthwise causal short-convolution kernel width.
    #[must_use]
    pub(super) const fn conv_kernel_size(self) -> usize {
        self.conv_kernel_size
    }

    /// Floats per head in the depthwise convolution weight.
    #[must_use]
    pub(super) const fn conv_floats_per_head(self) -> usize {
        self.head_dim.saturating_mul(self.conv_kernel_size)
    }

    /// Rows of one expanded projection, i.e. the uniform `proj_dim` of the in-memory module.
    #[must_use]
    pub(super) const fn expanded_rows(self) -> usize {
        self.value_heads.saturating_mul(self.head_dim)
    }

    /// Rows occupied by the stored query (or key) block inside `in_proj_qkv`.
    #[must_use]
    pub(super) const fn stored_qk_rows(self) -> usize {
        self.key_heads.saturating_mul(self.head_dim)
    }

    /// Total rows of the fused `in_proj_qkv` matrix: Q, K and V stacked.
    #[must_use]
    pub(super) const fn fused_rows(self) -> usize {
        self.value_block_start()
            .saturating_add(self.expanded_rows())
    }

    /// Row at which the value block starts inside the fused `in_proj_qkv` matrix.
    #[must_use]
    pub(super) const fn value_block_start(self) -> usize {
        self.stored_qk_rows().saturating_mul(FUSED_QK_BLOCKS)
    }

    /// Derive the layout from four header quantities.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] when the quantities are mutually inconsistent, which means the
    /// checkpoint does not describe a layout this loader can flatten into a uniform module.
    pub(super) fn from_dims(
        fused_rows: usize,
        value_heads: usize,
        head_dim: usize,
        conv_kernel_size: usize,
    ) -> Result<Self> {
        if value_heads == 0 || head_dim == 0 {
            return Err(Error::Tensor(format!(
                "qwen linear attention: degenerate geometry (value_heads={value_heads}, head_dim={head_dim})"
            )));
        }
        if conv_kernel_size != KDA_CONV_KERNEL_SIZE {
            return Err(Error::Tensor(format!(
                "qwen linear attention: conv kernel width {conv_kernel_size} is unsupported, \
                 the recurrent state is built for {KDA_CONV_KERNEL_SIZE}"
            )));
        }
        let value_rows = value_heads.saturating_mul(head_dim);
        let qk_rows = fused_rows.checked_sub(value_rows).ok_or_else(|| {
            Error::Tensor(format!(
                "qwen linear attention: fused in_proj_qkv has {fused_rows} rows, fewer than the \
                 {value_rows} value rows implied by A_log and norm.weight"
            ))
        })?;
        if !qk_rows.is_multiple_of(FUSED_QK_BLOCKS) {
            return Err(Error::Tensor(format!(
                "qwen linear attention: {qk_rows} query+key rows are not divisible into \
                 {FUSED_QK_BLOCKS} equal blocks"
            )));
        }
        let stored_qk_rows = qk_rows.checked_div(FUSED_QK_BLOCKS).ok_or_else(|| {
            Error::Tensor("qwen linear attention: FUSED_QK_BLOCKS cannot be zero".to_owned())
        })?;
        if stored_qk_rows == 0 || !stored_qk_rows.is_multiple_of(head_dim) {
            return Err(Error::Tensor(format!(
                "qwen linear attention: {stored_qk_rows} stored query rows are not a multiple of \
                 head_dim {head_dim}"
            )));
        }
        let key_heads = stored_qk_rows.checked_div(head_dim).ok_or_else(|| {
            Error::Tensor("qwen linear attention: head_dim cannot be zero".to_owned())
        })?;
        if key_heads == 0 || !value_heads.is_multiple_of(key_heads) {
            return Err(Error::Tensor(format!(
                "qwen linear attention: {value_heads} value heads are not a whole multiple of \
                 {key_heads} query heads"
            )));
        }
        let expand_factor = value_heads.checked_div(key_heads).ok_or_else(|| {
            Error::Tensor("qwen linear attention: key_heads cannot be zero".to_owned())
        })?;
        Ok(Self {
            key_heads,
            value_heads,
            head_dim,
            expand_factor,
            conv_kernel_size,
        })
    }
}

/// Read the layout of layer `layer` from a safetensors header.
///
/// `A_log` carries one entry per value head, `norm.weight` one entry per head channel,
/// `in_proj_qkv.weight` one row per fused projection row, and `conv1d.weight` one kernel per
/// fused row — four independent header facts that pin the geometry down completely.
///
/// # Errors
/// Returns [`Error::Tensor`] when any of those tensors is missing or the four disagree.
pub(super) fn read_qwen_linear_layout(
    header: &impl QwenLinearHeader,
    layer: usize,
) -> Result<QwenLinearAttnLayout> {
    let prefix = qwen_linear_prefix_for(header, layer);
    let fused_rows = header.leading_dim(&format!("{prefix}{PROJ_IN_QKV}{SUFFIX_WEIGHT}"))?;
    let value_heads = header.element_count(&format!("{prefix}{SUFFIX_A_LOG}"))?;
    let head_dim = header.element_count(&format!("{prefix}{SUFFIX_LINEAR_NORM_WEIGHT}"))?;
    let conv_elements = header.element_count(&format!("{prefix}{SUFFIX_CONV1D_WEIGHT}"))?;
    if fused_rows == 0 || !conv_elements.is_multiple_of(fused_rows) {
        return Err(Error::Tensor(format!(
            "qwen linear attention: conv1d.weight has {conv_elements} elements, not a whole \
             number of kernels over {fused_rows} fused rows"
        )));
    }
    let kernel_size = conv_elements.checked_div(fused_rows).ok_or_else(|| {
        Error::Tensor("qwen linear attention: fused_rows cannot be zero".to_owned())
    })?;
    QwenLinearAttnLayout::from_dims(fused_rows, value_heads, head_dim, kernel_size)
}

/// The header facts [`read_qwen_linear_layout`] needs, so it can be exercised without a file.
pub(super) trait QwenLinearHeader {
    /// Size of the first dimension of `name`.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if `name` is absent or has rank 0.
    fn leading_dim(&self, name: &str) -> Result<usize>;

    /// Total number of elements of `name`.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if `name` is absent.
    fn element_count(&self, name: &str) -> Result<usize>;
}

impl QwenLinearHeader for SafeTensors {
    fn leading_dim(&self, name: &str) -> Result<usize> {
        let desc = self
            .desc(name)
            .ok_or_else(|| Error::Tensor(format!("missing tensor {name}")))?;
        desc.shape
            .as_slice()
            .first()
            .copied()
            .ok_or_else(|| Error::Tensor(format!("tensor {name} has rank 0")))
    }

    fn element_count(&self, name: &str) -> Result<usize> {
        let desc = self
            .desc(name)
            .ok_or_else(|| Error::Tensor(format!("missing tensor {name}")))?;
        desc.shape
            .numel()
            .map_err(|e| Error::Tensor(format!("tensor {name}: {e}")))
    }
}

impl<T: QwenLinearHeader + ?Sized> QwenLinearHeader for &T {
    fn leading_dim(&self, name: &str) -> Result<usize> {
        (**self).leading_dim(name)
    }

    fn element_count(&self, name: &str) -> Result<usize> {
        (**self).element_count(name)
    }
}

impl<T: QwenLinearHeader + ?Sized> QwenLinearHeader for Arc<T> {
    fn leading_dim(&self, name: &str) -> Result<usize> {
        (**self).leading_dim(name)
    }

    fn element_count(&self, name: &str) -> Result<usize> {
        (**self).element_count(name)
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, sync::Arc};

    use flm_common::Error;

    use super::{
        FUSED_QK_BLOCKS, QwenLinearAttnLayout, QwenLinearHeader, qwen_linear_prefix,
        read_qwen_linear_layout,
    };
    use crate::constants::KDA_CONV_KERNEL_SIZE;

    /// Geometry of the 35B preview checkpoint, used as a realistic reference point.
    const REF_FUSED_ROWS: usize = 8192;
    const REF_VALUE_HEADS: usize = 32;
    const REF_HEAD_DIM: usize = 128;

    struct FakeHeader(BTreeMap<String, Vec<usize>>);

    impl QwenLinearHeader for FakeHeader {
        fn leading_dim(&self, name: &str) -> Result<usize, Error> {
            self.0
                .get(name)
                .and_then(|s| s.first().copied())
                .ok_or_else(|| Error::Tensor(format!("missing tensor {name}")))
        }

        fn element_count(&self, name: &str) -> Result<usize, Error> {
            self.0
                .get(name)
                .map(|s| s.iter().product())
                .ok_or_else(|| Error::Tensor(format!("missing tensor {name}")))
        }
    }

    fn fake_header(fused_rows: usize, value_heads: usize, head_dim: usize) -> FakeHeader {
        let p = qwen_linear_prefix(0);
        let mut map = BTreeMap::new();
        assert!(
            map.insert(format!("{p}in_proj_qkv.weight"), vec![fused_rows, 1])
                .is_none()
        );
        assert!(map.insert(format!("{p}A_log"), vec![value_heads]).is_none());
        assert!(
            map.insert(format!("{p}norm.weight"), vec![head_dim])
                .is_none()
        );
        assert!(
            map.insert(
                format!("{p}conv1d.weight"),
                vec![fused_rows, KDA_CONV_KERNEL_SIZE, 1],
            )
            .is_none()
        );
        FakeHeader(map)
    }

    #[test]
    fn derives_reference_checkpoint_geometry() {
        let layout = read_qwen_linear_layout(
            &fake_header(REF_FUSED_ROWS, REF_VALUE_HEADS, REF_HEAD_DIM),
            0,
        )
        .expect("reference geometry is self-consistent");
        assert_eq!(layout.value_heads(), REF_VALUE_HEADS);
        assert_eq!(layout.head_dim(), REF_HEAD_DIM);
        assert_eq!(layout.key_heads(), 16);
        assert_eq!(layout.expand_factor(), 2);
        assert_eq!(layout.conv_kernel_size(), KDA_CONV_KERNEL_SIZE);
        assert_eq!(layout.expanded_rows(), REF_VALUE_HEADS * REF_HEAD_DIM);
        assert_eq!(layout.fused_rows(), REF_FUSED_ROWS);
        assert_eq!(layout.stored_qk_rows(), 16 * REF_HEAD_DIM);
        assert_eq!(
            layout.value_block_start(),
            16 * REF_HEAD_DIM * FUSED_QK_BLOCKS
        );
        assert_eq!(
            layout.conv_floats_per_head(),
            REF_HEAD_DIM * KDA_CONV_KERNEL_SIZE
        );
    }

    #[test]
    fn derives_tiny_checkpoint_geometry() {
        // 4 value heads of 8 channels, 2 stored query heads: nothing like the 35B tier.
        let layout = read_qwen_linear_layout(&fake_header(2 * 2 * 8 + 4 * 8, 4, 8), 0)
            .expect("tiny geometry is self-consistent");
        assert_eq!(layout.key_heads(), 2);
        assert_eq!(layout.value_heads(), 4);
        assert_eq!(layout.head_dim(), 8);
        assert_eq!(layout.expand_factor(), 2);
        assert_eq!(layout.expanded_rows(), 32);
        assert_eq!(layout.conv_kernel_size(), KDA_CONV_KERNEL_SIZE);
    }

    #[test]
    fn supports_equal_query_and_value_head_counts() {
        let layout = read_qwen_linear_layout(&fake_header(3 * 4 * 16, 4, 16), 0)
            .expect("1:1 head mapping is self-consistent");
        assert_eq!(layout.key_heads(), 4);
        assert_eq!(layout.expand_factor(), 1);
    }

    #[test]
    fn rejects_fused_matrix_smaller_than_value_block() {
        let err = QwenLinearAttnLayout::from_dims(64, 32, 128, KDA_CONV_KERNEL_SIZE)
            .expect_err("value block alone exceeds the fused matrix");
        assert!(matches!(err, Error::Tensor(_)), "unexpected error: {err}");
    }

    #[test]
    fn rejects_query_rows_that_do_not_split_into_heads() {
        let err = QwenLinearAttnLayout::from_dims(4 * 8 + 20, 4, 8, KDA_CONV_KERNEL_SIZE)
            .expect_err("10 stored query rows are not a multiple of head_dim 8");
        assert!(matches!(err, Error::Tensor(_)), "unexpected error: {err}");
    }

    #[test]
    fn rejects_head_counts_that_do_not_divide() {
        // 3 stored query heads cannot be replicated to 4 value heads.
        let err = QwenLinearAttnLayout::from_dims(2 * 3 * 8 + 4 * 8, 4, 8, KDA_CONV_KERNEL_SIZE)
            .expect_err("4 is not a multiple of 3");
        assert!(matches!(err, Error::Tensor(_)), "unexpected error: {err}");
    }

    #[test]
    fn rejects_unsupported_conv_kernel_width() {
        let err = QwenLinearAttnLayout::from_dims(REF_FUSED_ROWS, REF_VALUE_HEADS, REF_HEAD_DIM, 3)
            .expect_err("the recurrent state is built for a fixed kernel width");
        assert!(matches!(err, Error::Tensor(_)), "unexpected error: {err}");
    }

    #[test]
    fn rejects_zero_dimensions() {
        let err_vh = QwenLinearAttnLayout::from_dims(100, 0, 128, KDA_CONV_KERNEL_SIZE)
            .expect_err("value_heads cannot be zero");
        assert!(
            matches!(err_vh, Error::Tensor(_)),
            "unexpected error: {err_vh}"
        );

        let err_hd = QwenLinearAttnLayout::from_dims(100, 32, 0, KDA_CONV_KERNEL_SIZE)
            .expect_err("head_dim cannot be zero");
        assert!(
            matches!(err_hd, Error::Tensor(_)),
            "unexpected error: {err_hd}"
        );
    }

    #[test]
    fn rejects_conv_elements_not_divisible_by_fused_rows() {
        let p = qwen_linear_prefix(1);
        let mut map = BTreeMap::new();
        assert!(
            map.insert(format!("{p}in_proj_qkv.weight"), vec![100, 1])
                .is_none()
        );
        assert!(map.insert(format!("{p}A_log"), vec![4]).is_none());
        assert!(map.insert(format!("{p}norm.weight"), vec![8]).is_none());
        // 250 is not divisible by 100
        assert!(map.insert(format!("{p}conv1d.weight"), vec![250]).is_none());
        let header = FakeHeader(map);
        let err = read_qwen_linear_layout(&header, 1)
            .expect_err("conv elements must be a multiple of fused_rows");
        assert!(matches!(err, Error::Tensor(_)), "unexpected error: {err}");
    }

    #[test]
    fn works_with_arc_header() {
        let header = Arc::new(fake_header(REF_FUSED_ROWS, REF_VALUE_HEADS, REF_HEAD_DIM));
        let layout = read_qwen_linear_layout(&header, 0).expect("Arc header works");
        assert_eq!(layout.value_heads(), REF_VALUE_HEADS);
    }

    #[test]
    fn reports_missing_tensors() {
        let empty = FakeHeader(BTreeMap::new());
        let err = read_qwen_linear_layout(&empty, 0).expect_err("header has no tensors at all");
        assert!(matches!(err, Error::Tensor(_)), "unexpected error: {err}");
    }
}
