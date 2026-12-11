//! Zero-copy GGUF-mapped and owned `MXFP4` (`WeightScheme::Mxfp4`) tile storage (`L203.F(1)`).

use std::{mem::size_of, ops::Range, sync::Arc};

use flm_common::{Error, Result};
use flm_quant::{
    BYTES_PER_U32, GGUF_MXFP4_BLOCK_BYTES, MXFP4_GROUP_SIZE, Mxfp4QuantizedMat, dequant_gguf_mxfp4,
    dequant_mxfp4_row, gguf_mxfp4_to_quantized_mat, pack_e8m0_scales_zero_padded_into,
    qmm_gguf_mxfp4, qmm_mxfp4, qmv_gguf_mxfp4, qmv_mxfp4, repack_gguf_mxfp4_into_packed_u32,
    repack_gguf_mxfp4_into_slot_bytes,
};

use super::row_span;
use crate::constants::NIBBLES_PER_U32;

const ERR_DIM_MISMATCH: &str = "MXFP4 projection activation/output slice length mismatch";
const ERR_INVALID_SHAPE: &str = "invalid GGUF MXFP4 mapped matrix shape or byte length";
const ERR_SLOT_WQ_OOB: &str = "MXFP4 slot copy w_q range out of bounds";
const ERR_SLOT_SCALES_OOB: &str = "MXFP4 slot copy scales range out of bounds";
const ERR_REPACK_LEN: &str = "MXFP4 repack destination slice length mismatch";
const LOG_DONTNEED_SKIPPED: &str = "MXFP4 mapped DontNeed advice skipped";
const LOG_EQ_LOOKUP_FAILED: &str = "MappedGgufMxfp4Mat equality raw_bytes lookup failed";

/// Zero-copy view of a `GGML_TYPE_MXFP4` (`39`) matrix borrowed directly from an open
/// [`flm_safetensors::GgufMappedStore`] (`L203.F(1)`).
///
/// Holds `0 B` of duplicate `RssAnon` weight/scale heap buffers; CPU inference (`qmv`/`qmm`/
/// `dequant_row`), GPU `GraphWeights` bank upload, and `SlotPool` expert streaming read directly
/// from the mapped sub-range and release `RssFile` pages via `madvise(MADV_DONTNEED)`.
#[derive(Debug, Clone)]
pub struct MappedGgufMxfp4Mat {
    /// Keep-alive handle to the mapped or slice-backed GGUF archive.
    pub store: Arc<flm_safetensors::GgufMappedStore>,
    /// Tensor key inside `store` (e.g. `blk.0.ffn_gate_exps.weight`).
    pub tensor_name: Arc<str>,
    /// Byte offset of this matrix (e.g. one expert slice) within `tensor_name`.
    pub byte_offset: usize,
    /// Exact raw `GGML_TYPE_MXFP4` byte length (`out_features * (in_features / 32) * 17`).
    pub byte_len: usize,
    /// Output rows (`N`).
    pub out_features: usize,
    /// Input columns (`K`, positive multiple of `32`).
    pub in_features: usize,
}

impl MappedGgufMxfp4Mat {
    /// Construct and bounds-validate a zero-copy `GGML_TYPE_MXFP4` view without touching payload
    /// pages in `store`.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if dimensions are invalid, `byte_range` mismatches the expected
    /// packed byte length, or `tensor_name` / `byte_range` is out of bounds in `store`.
    pub fn try_new(
        store: &Arc<flm_safetensors::GgufMappedStore>,
        tensor_name: &str,
        byte_range: Range<usize>,
        (out_features, in_features): (usize, usize),
    ) -> Result<Self> {
        if out_features == 0 || in_features == 0 || !in_features.is_multiple_of(MXFP4_GROUP_SIZE) {
            return Err(Error::Tensor(format!(
                "GGUF '{tensor_name}': {ERR_INVALID_SHAPE} ([{out_features}, {in_features}])"
            )));
        }
        let groups_per_row = in_features.div_euclid(MXFP4_GROUP_SIZE);
        let total_groups = out_features
            .checked_mul(groups_per_row)
            .ok_or_else(|| Error::Tensor(format!("GGUF '{tensor_name}': {ERR_INVALID_SHAPE}")))?;
        let expected_bytes = total_groups
            .checked_mul(GGUF_MXFP4_BLOCK_BYTES)
            .ok_or_else(|| Error::Tensor(format!("GGUF '{tensor_name}': {ERR_INVALID_SHAPE}")))?;
        let byte_len = byte_range.end.saturating_sub(byte_range.start);
        if byte_range.start > byte_range.end || byte_len != expected_bytes {
            return Err(Error::Tensor(format!(
                "GGUF '{tensor_name}': {ERR_INVALID_SHAPE} (range {byte_range:?}, expected {expected_bytes} B)"
            )));
        }
        let checked = store.tensor_byte_range(tensor_name, byte_range.start, byte_len)?;
        if checked.len() != expected_bytes {
            return Err(Error::Tensor(format!(
                "GGUF '{tensor_name}': {ERR_INVALID_SHAPE} (got {} B, expected {expected_bytes} B)",
                checked.len()
            )));
        }
        Ok(Self {
            store: Arc::clone(store),
            tensor_name: Arc::from(tensor_name),
            byte_offset: byte_range.start,
            byte_len,
            out_features,
            in_features,
        })
    }

    /// Borrow the raw zero-copy `GGML_TYPE_MXFP4` byte slice for this matrix (`0 B` copy).
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if the mapped range cannot be borrowed from `store`.
    pub fn raw_bytes(&self) -> Result<&[u8]> {
        self.store
            .tensor_byte_range(&self.tensor_name, self.byte_offset, self.byte_len)
    }

    /// Issue page-safe `madvise(MADV_DONTNEED)` on this matrix's mapped byte sub-range.
    pub fn advise_dontneed(&self) {
        if let Err(err) = self.store.advise_tensor_range_dontneed(
            &self.tensor_name,
            self.byte_offset,
            self.byte_len,
        ) {
            tracing::debug!(
                tensor = %self.tensor_name,
                byte_offset = self.byte_offset,
                byte_len = self.byte_len,
                error = %err,
                "{LOG_DONTNEED_SKIPPED}"
            );
        }
    }

    /// Raw wire bytes per output row (`(in_features / 32) * 17`).
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        self.in_features
            .div_euclid(MXFP4_GROUP_SIZE)
            .saturating_mul(GGUF_MXFP4_BLOCK_BYTES)
    }

    /// Unpacked `w_q` word count (`out_features * (in_features / 8)`).
    #[must_use]
    pub const fn w_q_word_len(&self) -> usize {
        self.out_features
            .saturating_mul(self.in_features.div_euclid(NIBBLES_PER_U32))
    }

    /// Per-group `E8M0` scale byte count (`out_features * (in_features / 32)`).
    #[must_use]
    pub const fn scales_byte_len(&self) -> usize {
        self.out_features
            .saturating_mul(self.in_features.div_euclid(MXFP4_GROUP_SIZE))
    }
}

impl PartialEq for MappedGgufMxfp4Mat {
    fn eq(&self, other: &Self) -> bool {
        if self.out_features != other.out_features
            || self.in_features != other.in_features
            || self.byte_len != other.byte_len
        {
            return false;
        }
        if Arc::ptr_eq(&self.store, &other.store)
            && self.tensor_name == other.tensor_name
            && self.byte_offset == other.byte_offset
        {
            return true;
        }
        match (self.raw_bytes(), other.raw_bytes()) {
            (Ok(lhs), Ok(rhs)) => lhs == rhs,
            (Err(err), _) | (_, Err(err)) => {
                tracing::warn!(
                    tensor = %self.tensor_name,
                    error = %err,
                    "{LOG_EQ_LOOKUP_FAILED}"
                );
                false
            }
        }
    }
}

impl Eq for MappedGgufMxfp4Mat {}

/// Native `4.25 bpw` OCP `MXFP4` (`E2M1` + `E8M0`) tile storage (`L203.A`, `L203.F(1)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mxfp4Tile {
    /// Heap-owned repacked `MXFP4` buffers (`SafeTensors` checkpoints, synthetic fixtures, or
    /// empty metadata shells left after `trim_gpu_uploaded_repacked_host_copies`).
    Owned(Mxfp4QuantizedMat),
    /// Zero-copy raw `GGML_TYPE_MXFP4` (`39`) slice borrowed directly from a [`flm_safetensors::GgufMappedStore`].
    MappedGguf(MappedGgufMxfp4Mat),
}

impl From<Mxfp4QuantizedMat> for Mxfp4Tile {
    fn from(mat: Mxfp4QuantizedMat) -> Self {
        Self::Owned(mat)
    }
}

impl Mxfp4Tile {
    /// Output rows (`N`).
    #[must_use]
    pub const fn out_features(&self) -> usize {
        match self {
            Self::Owned(mat) => mat.out_features,
            Self::MappedGguf(mat) => mat.out_features,
        }
    }

    /// Input columns (`K`).
    #[must_use]
    pub const fn in_features(&self) -> usize {
        match self {
            Self::Owned(mat) => mat.in_features,
            Self::MappedGguf(mat) => mat.in_features,
        }
    }

    /// Returns `true` when borrowing zero-copy directly from a [`flm_safetensors::GgufMappedStore`].
    #[must_use]
    pub const fn is_zero_copy_mapped(&self) -> bool {
        matches!(self, Self::MappedGguf(_))
    }

    /// Returns `true` when this tile retains no weight payload (e.g. post-GPU-upload empty shell).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        match self {
            Self::Owned(mat) => mat.w_q.is_empty() && mat.scales_e8m0.is_empty(),
            Self::MappedGguf(mat) => mat.byte_len == 0,
        }
    }

    /// Heap-allocated `RssAnon` bytes owned directly by this tile (`0` for [`Self::MappedGguf`]).
    #[must_use]
    pub const fn host_heap_bytes(&self) -> usize {
        match self {
            Self::Owned(mat) => mat
                .w_q
                .len()
                .saturating_mul(size_of::<u32>())
                .saturating_add(mat.scales_e8m0.len()),
            Self::MappedGguf(_) => 0,
        }
    }

    /// Logical resident weight bytes in the source encoding.
    #[must_use]
    pub const fn resident_weight_bytes(&self) -> usize {
        match self {
            Self::Owned(mat) => mat.w_q.len() * size_of::<u32>() + mat.scales_e8m0.len(),
            Self::MappedGguf(mat) => mat.byte_len,
        }
    }

    /// Packed nibble `u32` word count (`out_features * in_features / 8`).
    #[must_use]
    pub const fn w_q_word_len(&self) -> usize {
        match self {
            Self::Owned(mat) => mat.w_q.len(),
            Self::MappedGguf(mat) => mat.w_q_word_len(),
        }
    }

    /// Per-group `E8M0` scale byte count (`out_features * in_features / 32`).
    #[must_use]
    pub const fn scales_byte_len(&self) -> usize {
        match self {
            Self::Owned(mat) => mat.scales_e8m0.len(),
            Self::MappedGguf(mat) => mat.scales_byte_len(),
        }
    }

    /// Total 4-byte-aligned byte span required to stage this projection inside a `SlotPool` slot.
    #[must_use]
    pub const fn slot_proj_bytes(&self) -> usize {
        let w_bytes = self.w_q_word_len().saturating_mul(BYTES_PER_U32);
        let s_bytes = self.scales_byte_len().next_multiple_of(BYTES_PER_U32);
        w_bytes.saturating_add(s_bytes)
    }

    /// Release OS page-cache frames (`Advice::DontNeed`) for this tile when GGUF-mapped.
    pub fn advise_dontneed(&self) {
        if let Self::MappedGguf(mat) = self {
            mat.advise_dontneed();
        }
    }

    /// Materialize an owned [`Mxfp4QuantizedMat`] (cloning when owned, repacking on demand when mapped).
    ///
    /// # Errors
    /// Returns [`Error`] if borrowing or repacking the mapped slice fails.
    pub fn to_owned_mat(&self) -> Result<Mxfp4QuantizedMat> {
        match self {
            Self::Owned(mat) => Ok(mat.clone()),
            Self::MappedGguf(mat) => {
                gguf_mxfp4_to_quantized_mat(mat.raw_bytes()?, mat.out_features, mat.in_features)
            }
        }
    }

    /// Stream this projection into `dst[*offset..]` in canonical `SlotPool` layout (`w_q` bytes
    /// followed by 4-byte-aligned zero-padded `scales_e8m0`), releasing mapped `RssFile` pages
    /// immediately via `Advice::DontNeed`.
    ///
    /// # Errors
    /// Returns [`Error`] if `dst` is too small or reading/repacking the mapped slice fails.
    pub fn copy_into_slot_bytes(&self, dst: &mut [u8], offset: &mut usize) -> Result<()> {
        let w_len = self.w_q_word_len().saturating_mul(BYTES_PER_U32);
        let s_raw_len = self.scales_byte_len();
        let s_aligned = s_raw_len.next_multiple_of(BYTES_PER_U32);
        let w_end = offset.saturating_add(w_len);
        let s_end = w_end.saturating_add(s_aligned);
        let total_slice = dst
            .get_mut(*offset..s_end)
            .ok_or_else(|| Error::Tensor(ERR_SLOT_SCALES_OOB.to_owned()))?;
        let (w_dst, s_dst) = total_slice.split_at_mut(w_len);
        match self {
            Self::Owned(mat) => {
                let w_bytes: &[u8] = bytemuck::cast_slice(&mat.w_q);
                if w_bytes.len() != w_dst.len() {
                    return Err(Error::Tensor(ERR_SLOT_WQ_OOB.to_owned()));
                }
                w_dst.copy_from_slice(w_bytes);
                let (s_active, s_pad) = s_dst.split_at_mut(s_raw_len);
                s_active.copy_from_slice(&mat.scales_e8m0);
                s_pad.fill(0);
            }
            Self::MappedGguf(mat) => {
                repack_gguf_mxfp4_into_slot_bytes(
                    mat.raw_bytes()?,
                    mat.out_features,
                    mat.in_features,
                    w_dst,
                    s_dst,
                )?;
                mat.advise_dontneed();
            }
        }
        *offset = s_end;
        Ok(())
    }

    /// Stream this projection into caller-provided GPU upload slices (`dst_w_q` and 4-byte-packed
    /// `dst_scales_u32` with zero-padded tail) with zero intermediate heap allocations.
    ///
    /// # Errors
    /// Returns [`Error`] if slice lengths mismatch or mapped byte access fails.
    pub fn repack_into_packed_u32(
        &self,
        dst_w_q: &mut [u32],
        dst_scales_u32: &mut [u32],
    ) -> Result<()> {
        match self {
            Self::Owned(mat) => {
                if dst_w_q.len() != mat.w_q.len() {
                    return Err(Error::Tensor(format!(
                        "{ERR_REPACK_LEN}: w_q {} != {}",
                        dst_w_q.len(),
                        mat.w_q.len()
                    )));
                }
                dst_w_q.copy_from_slice(&mat.w_q);
                pack_e8m0_scales_zero_padded_into(&mat.scales_e8m0, dst_scales_u32)
            }
            Self::MappedGguf(mat) => repack_gguf_mxfp4_into_packed_u32(
                mat.raw_bytes()?,
                mat.out_features,
                mat.in_features,
                dst_w_q,
                dst_scales_u32,
            ),
        }
    }

    /// Evaluate `y = W * x` for one activation row with zero heap allocation.
    ///
    /// # Errors
    /// Returns [`Error`] on shape mismatch or mapped slice lookup failure.
    pub fn qmv(&self, x: &[f32], y: &mut [f32]) -> Result<()> {
        match self {
            Self::Owned(mat) => qmv_mxfp4(
                &mat.w_q,
                &mat.scales_e8m0,
                x,
                mat.out_features,
                mat.in_features,
                y,
            ),
            Self::MappedGguf(mat) => {
                qmv_gguf_mxfp4(mat.raw_bytes()?, x, mat.out_features, mat.in_features, y)
            }
        }
    }

    /// Evaluate `out = W[start_row..start_row + num_rows, :] * x` with zero heap allocation.
    ///
    /// # Errors
    /// Returns [`Error`] on row bounds or shape mismatch.
    pub fn qmv_row_range(
        &self,
        start_row: usize,
        num_rows: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let end_row = start_row.saturating_add(num_rows);
        match self {
            Self::Owned(mat) => {
                let wpr = mat.in_features.div_ceil(NIBBLES_PER_U32);
                let gpr = mat.in_features.div_ceil(MXFP4_GROUP_SIZE);
                qmv_mxfp4(
                    row_span(&mat.w_q, start_row, end_row, wpr)?,
                    row_span(&mat.scales_e8m0, start_row, end_row, gpr)?,
                    x,
                    num_rows,
                    mat.in_features,
                    out,
                )
            }
            Self::MappedGguf(mat) => {
                let raw_slice = row_span(mat.raw_bytes()?, start_row, end_row, mat.row_bytes())?;
                qmv_gguf_mxfp4(raw_slice, x, num_rows, mat.in_features, out)
            }
        }
    }

    /// Evaluate `Y = X @ W^T` for `num_tokens` rows with zero heap allocation.
    ///
    /// # Errors
    /// Returns [`Error`] on shape mismatch or mapped slice lookup failure.
    pub fn qmm(&self, x: &[f32], num_tokens: usize, y: &mut [f32]) -> Result<()> {
        match self {
            Self::Owned(mat) => qmm_mxfp4(
                &mat.w_q,
                &mat.scales_e8m0,
                x,
                mat.out_features,
                mat.in_features,
                num_tokens,
                y,
            ),
            Self::MappedGguf(mat) => qmm_gguf_mxfp4(
                mat.raw_bytes()?,
                x,
                mat.out_features,
                mat.in_features,
                num_tokens,
                y,
            ),
        }
    }

    /// Dequantize row `row` directly into `out` (`[in_features]`) with zero heap allocation.
    ///
    /// # Errors
    /// Returns [`Error`] if `row` is out of range or `out.len() != in_features`.
    pub fn dequant_row(&self, row: usize, out: &mut [f32]) -> Result<()> {
        if out.len() != self.in_features() {
            return Err(Error::InvalidShape(ERR_DIM_MISMATCH.to_owned()));
        }
        match self {
            Self::Owned(mat) => {
                let wpr = mat.in_features.div_ceil(NIBBLES_PER_U32);
                let gpr = mat.in_features.div_ceil(MXFP4_GROUP_SIZE);
                dequant_mxfp4_row(
                    row_span(&mat.w_q, row, row + 1, wpr)?,
                    row_span(&mat.scales_e8m0, row, row + 1, gpr)?,
                    out,
                );
                Ok(())
            }
            Self::MappedGguf(mat) => {
                let rb = row_span(mat.raw_bytes()?, row, row + 1, mat.row_bytes())?;
                dequant_gguf_mxfp4(rb, out)
            }
        }
    }
}
