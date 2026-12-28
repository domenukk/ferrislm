//! Compact zero-bloat `PrismML` `Ternary-Bonsai` (`Q1_0` / `Q2_0` / `PQ2_0` / `PTQ1_0`) tile
//! storage with optional runtime Sylvester Walsh-Hadamard input rotation (`Track L207.C`).
//!
//! Stores raw `1.125..2.25 bpw` GGUF bytes directly (zero-copy mapped from `GgufMappedStore`
//! when backed by a contiguous store sub-slice, or compact `Arc<[u8]>` when split/permuted),
//! eliminating the 5–6× `Affine8` RAM blowup while preserving exact CPU and GPU numerical parity.

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_common::{Error, Result};
use flm_ops::kernels::bonsai::{
    BonsaiKernelFormat, BonsaiQmvBindings, HadamardRotateBindings, HadamardRotateSpec,
    bonsai_qmv_gpu, compile_bonsai_qmv_kernel, compile_hadamard_rotate_kernel, hadamard_rotate_gpu,
    pack_bonsai_weight_bytes_to_u32,
};
use flm_quant::{
    BYTES_PER_U32, GgufTranscode, PrismHadamardMetadata,
    bonsai_ternary::{
        dequant_pq2_0_row, dequant_ptq1_0_row, dequant_q1_0_row, dequant_q2_0_row, qmv_bonsai_f32,
    },
    matmul, repack_ternary_gguf,
};
use flm_safetensors::{GgufMappedStore, GgufTensorType};
use gpu_compute::{Binding, ComputeDevice, ComputeKernel, TypedBuffer};

use super::{
    super::GgufStoreSubslice, ERR_DIM_MISMATCH, ERR_ROW_OUT_OF_RANGE, gguf::permute_heads_2_rows,
    row_span,
};
#[cfg(not(target_arch = "wasm32"))]
use super::{record_first_err, take_first_err};

const ERR_INVALID_TYPE: &str = "unsupported GGUF tensor type for BonsaiTernaryMat";
const ERR_INVALID_SHAPE: &str = "invalid BonsaiTernaryMat shape or byte length";
const ERR_MISSING_GPU_WEIGHTS: &str = "missing uploaded BonsaiTernaryMat GPU weight buffer";
const LOG_DONTNEED_SKIPPED: &str = "BonsaiTernary mapped DontNeed advice skipped";
const LOG_EQ_LOOKUP_FAILED: &str = "BonsaiRawBytes equality raw_bytes lookup failed";
const MAX_ROT_STACK_ELEMS: usize = 4096;
const MIN_GPU_HADAMARD_BLOCK: usize = 64;
const BYTES_PER_F32: usize = 4;
#[cfg(not(target_arch = "wasm32"))]
const MIN_PARALLEL_BONSAI_ROWS: usize = 64;

/// Returns `true` when `ggml_type` is stored as a compact `PrismML` `Ternary-Bonsai` matrix.
///
/// That covers `Q1_0` (`41`), `Q2_0` (`42`), `PQ2_0` (`142`) and `PTQ1_0` (`143`), plus `TQ1_0` and
/// `TQ2_0`, which a value-preserving repack at load turns into one of them.
#[must_use]
pub const fn is_bonsai_ternary_type(ggml_type: GgufTensorType) -> bool {
    matches!(
        ggml_type,
        GgufTensorType::Q1_0
            | GgufTensorType::Q2_0
            | GgufTensorType::Pq2_0
            | GgufTensorType::Ptq1_0
    ) || matches!(
        GgufTranscode::for_type(ggml_type),
        Some(GgufTranscode::Repack(_))
    )
}

/// Compact backing storage for raw `Q1_0` / `Q2_0` / `PQ2_0` / `PTQ1_0` block bytes.
#[derive(Debug, Clone)]
pub enum BonsaiRawBytes {
    /// Zero-copy raw byte slice borrowed directly from an open [`GgufMappedStore`] (`0 B` heap copy).
    Mapped {
        /// Keep-alive handle to the mapped GGUF archive.
        store: Arc<GgufMappedStore>,
        /// Tensor key inside `store`.
        tensor_name: Arc<str>,
        /// Byte offset of this matrix within `tensor_name`.
        byte_offset: usize,
        /// Exact raw block payload byte length (`out_features * row_bytes`).
        byte_len: usize,
    },
    /// Compact owned byte buffer (`1.125..2.25 bpw`, e.g. split QKV, permuted heads, or tests).
    Owned(Arc<[u8]>),
}

impl BonsaiRawBytes {
    /// Returns `true` when borrowing zero-copy from a [`GgufMappedStore`].
    #[must_use]
    pub const fn is_zero_copy_mapped(&self) -> bool {
        matches!(self, Self::Mapped { .. })
    }

    /// Exact logical compact payload byte length.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Mapped { byte_len, .. } => *byte_len,
            Self::Owned(bytes) => bytes.len(),
        }
    }

    /// Heap-allocated `RssAnon` bytes owned directly (`0` when zero-copy mapped).
    #[must_use]
    pub fn host_heap_bytes(&self) -> usize {
        match self {
            Self::Mapped { .. } => 0,
            Self::Owned(bytes) => bytes.len(),
        }
    }

    /// Borrows the raw compact block payload bytes.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if a mapped byte range lookup fails.
    pub fn raw_bytes(&self) -> Result<&[u8]> {
        match self {
            Self::Mapped {
                store,
                tensor_name,
                byte_offset,
                byte_len,
            } => store.tensor_byte_range(tensor_name, *byte_offset, *byte_len),
            Self::Owned(bytes) => Ok(bytes),
        }
    }

    /// Releases OS page-cache frames (`Advice::DontNeed`) when zero-copy mapped.
    pub fn advise_dontneed(&self) {
        if let Self::Mapped {
            store,
            tensor_name,
            byte_offset,
            byte_len,
        } = self
            && let Err(err) =
                store.advise_tensor_range_dontneed(tensor_name, *byte_offset, *byte_len)
        {
            tracing::debug!(
                tensor = %tensor_name,
                byte_offset = *byte_offset,
                byte_len = *byte_len,
                error = %err,
                "{LOG_DONTNEED_SKIPPED}"
            );
        }
    }
}

impl PartialEq for BonsaiRawBytes {
    fn eq(&self, other: &Self) -> bool {
        if self.byte_len() != other.byte_len() {
            return false;
        }
        if let (
            Self::Mapped {
                store: ls,
                tensor_name: ln,
                byte_offset: lo,
                ..
            },
            Self::Mapped {
                store: rs,
                tensor_name: rn,
                byte_offset: ro,
                ..
            },
        ) = (self, other)
            && Arc::ptr_eq(ls, rs)
            && ln == rn
            && lo == ro
        {
            return true;
        }
        match (self.raw_bytes(), other.raw_bytes()) {
            (Ok(lhs), Ok(rhs)) => lhs == rhs,
            (Err(err), _) | (_, Err(err)) => {
                tracing::warn!(error = %err, "{LOG_EQ_LOOKUP_FAILED}");
                false
            }
        }
    }
}

impl Eq for BonsaiRawBytes {}

/// Compact native `PrismML` `Ternary-Bonsai` matrix (`Q1_0` / `Q2_0` / `PQ2_0` / `PTQ1_0`) with
/// optional Sylvester Walsh-Hadamard metadata (`Track L207.C`).
#[derive(Debug, Clone, PartialEq)]
pub struct BonsaiTernaryMat {
    /// Exact GGUF quantization format (`Q1_0`, `Q2_0`, `Pq2_0`, or `Ptq1_0`).
    pub ggml_type: GgufTensorType,
    /// Output rows (`N`).
    pub out_features: usize,
    /// Input columns (`K`).
    pub in_features: usize,
    /// Exact compact byte stride of one row (`(K / block_elems) * block_bytes`).
    pub row_bytes: usize,
    /// Exact compact payload byte length (`out_features * row_bytes`).
    pub byte_len: usize,
    /// Compact raw block payload bytes (`Mapped` zero-copy or `Owned`).
    pub bytes: BonsaiRawBytes,
    /// Optional shared `prism.hadamard.*` rotation metadata when this tensor is Hadamard-folded.
    pub hadamard: Option<Arc<PrismHadamardMetadata>>,
    /// `true` when this tensor is listed in `prism.hadamard.inverse_weight_names` (e.g. tied `token_embd.weight`).
    pub is_inverse: bool,
}

impl BonsaiTernaryMat {
    /// Constructs and validates a compact [`BonsaiTernaryMat`], preserving zero-copy GGUF mapping
    /// whenever `store_slice` matches `raw`.
    ///
    /// `TQ1_0` and `TQ2_0` have no kernel, so they are repacked into `PTQ1_0` and `Q2_0` first and
    /// own their bytes instead of mapping them.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] or [`Error::InvalidShape`] on unsupported format, shape/byte
    /// mismatch, or missing Hadamard sign vector for `in_features`.
    pub(crate) fn from_gguf_subslice(
        store_slice: Option<GgufStoreSubslice<'_>>,
        nm: &str,
        (ggml_type, raw): (GgufTensorType, &[u8]),
        (in_features, out_features): (usize, usize),
        hadamard: Option<Arc<PrismHadamardMetadata>>,
        is_inverse: bool,
    ) -> Result<Self> {
        if !is_bonsai_ternary_type(ggml_type) {
            return Err(Error::Tensor(format!(
                "GGUF '{nm}' ({ggml_type:?}): {ERR_INVALID_TYPE}"
            )));
        }
        if in_features == 0 || out_features == 0 {
            return Err(Error::Tensor(format!(
                "GGUF '{nm}': {ERR_INVALID_SHAPE} ([{out_features}, {in_features}])"
            )));
        }
        if matches!(
            GgufTranscode::for_type(ggml_type),
            Some(GgufTranscode::Repack(_))
        ) {
            let (compact_type, compact) = repack_ternary_gguf(ggml_type, raw)
                .map_err(|e| Error::Tensor(format!("GGUF '{nm}': {e}")))?;
            return Self::from_gguf_subslice(
                None,
                nm,
                (compact_type, &compact),
                (in_features, out_features),
                hadamard,
                is_inverse,
            );
        }
        let row_bytes = ggml_type
            .byte_len_for_numel(in_features)
            .map_err(|e| Error::Tensor(format!("GGUF '{nm}': {e}")))?;
        let expected_bytes = row_bytes.checked_mul(out_features).ok_or_else(|| {
            Error::Tensor(format!("GGUF '{nm}': {ERR_INVALID_SHAPE} (byte overflow)"))
        })?;
        if raw.len() != expected_bytes {
            return Err(Error::Tensor(format!(
                "GGUF '{nm}': {ERR_INVALID_SHAPE} (got {} B, expected {expected_bytes} B)",
                raw.len()
            )));
        }
        if let Some(ref h) = hadamard {
            if !in_features.is_multiple_of(h.block_size) {
                return Err(Error::InvalidShape(format!(
                    "GGUF Hadamard '{nm}': in_features {in_features} not divisible by block_size {}",
                    h.block_size
                )));
            }
            let _signs = h.signs_for_width(in_features)?;
        }
        let bytes = match store_slice {
            Some(slice_ref) => {
                let mapped = slice_ref.store.tensor_byte_range(
                    slice_ref.tensor_name,
                    slice_ref.byte_offset,
                    raw.len(),
                )?;
                if std::ptr::eq(mapped.as_ptr(), raw.as_ptr()) && mapped.len() == raw.len() {
                    BonsaiRawBytes::Mapped {
                        store: Arc::clone(slice_ref.store),
                        tensor_name: Arc::from(slice_ref.tensor_name),
                        byte_offset: slice_ref.byte_offset,
                        byte_len: raw.len(),
                    }
                } else {
                    BonsaiRawBytes::Owned(Arc::from(raw))
                }
            }
            None => BonsaiRawBytes::Owned(Arc::from(raw)),
        };
        Ok(Self {
            ggml_type,
            out_features,
            in_features,
            row_bytes,
            byte_len: expected_bytes,
            bytes,
            hadamard,
            is_inverse,
        })
    }

    /// Block element count (`64` for `Q2_0`, `128` for `Q1_0` / `PQ2_0` / `PTQ1_0`).
    #[must_use]
    pub const fn group_size(&self) -> usize {
        self.ggml_type.block_traits().0
    }

    /// Returns `true` when borrowing zero-copy from a [`GgufMappedStore`].
    #[must_use]
    pub const fn is_zero_copy_mapped(&self) -> bool {
        self.bytes.is_zero_copy_mapped()
    }

    /// Exact logical compact payload byte length (`1.125..2.25 bpw`).
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Heap-allocated `RssAnon` bytes owned directly (`0` when zero-copy mapped).
    #[must_use]
    pub fn host_heap_bytes(&self) -> usize {
        self.bytes.host_heap_bytes()
    }

    /// Logical resident weight bytes in the compact source encoding.
    #[must_use]
    pub const fn resident_weight_bytes(&self) -> usize {
        self.byte_len
    }

    /// Word count for little-endian `u32` GPU weight buffer upload.
    #[must_use]
    pub const fn packed_u32_word_len(&self) -> usize {
        let words = self.byte_len.div_ceil(BYTES_PER_U32);
        if words == 0 { 1 } else { words }
    }

    /// Packs the compact raw bytes into little-endian `u32` words for `bonsai_q2_0.tmpl.wgsl`.
    ///
    /// # Errors
    /// Propagates mapped range lookup errors.
    pub fn packed_u32_words(&self) -> Result<Vec<u32>> {
        Ok(pack_bonsai_weight_bytes_to_u32(self.raw_bytes()?))
    }

    /// Borrows the compact raw block bytes.
    ///
    /// # Errors
    /// Propagates mapped range lookup errors.
    pub fn raw_bytes(&self) -> Result<&[u8]> {
        self.bytes.raw_bytes()
    }

    /// Releases OS page-cache frames (`Advice::DontNeed`) when zero-copy mapped.
    pub fn advise_dontneed(&self) {
        self.bytes.advise_dontneed();
    }

    /// Evaluates `y = W x` on CPU, rotating `x` once when `hadamard` is attached.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::Tensor`] on shape/codec errors.
    pub fn qmv(&self, x: &[f32], y: &mut [f32]) -> Result<()> {
        self.qmv_row_range(0, self.out_features, x, y)?;
        matmul::record_qmv_invocations(1);
        Ok(())
    }

    /// Evaluates `out = W[start_row..start_row + num_rows, :] * x` on CPU using compact bytes.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::Tensor`] on bounds or rotation mismatch.
    pub fn qmv_row_range(
        &self,
        start_row: usize,
        num_rows: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        if num_rows == 0 {
            return Ok(());
        }
        let end_row = start_row.saturating_add(num_rows);
        if end_row > self.out_features || out.len() != num_rows || x.len() != self.in_features {
            return Err(Error::InvalidShape(ERR_ROW_OUT_OF_RANGE.to_owned()));
        }
        let raw = self.raw_bytes()?;
        let raw_slice = row_span(raw, start_row, end_row, self.row_bytes)?;
        let mut stack_rot = [0.0_f32; MAX_ROT_STACK_ELEMS];
        let mut heap_rot = Vec::new();
        let x_eff: &[f32] = if let Some(ref h) = self.hadamard {
            let rot_buf: &mut [f32] = if let Some(slot) = stack_rot.get_mut(..self.in_features) {
                slot
            } else {
                heap_rot.resize(self.in_features, 0.0_f32);
                &mut heap_rot
            };
            rot_buf.copy_from_slice(x);
            h.rotate_input_row_inplace(rot_buf)?;
            rot_buf
        } else {
            x
        };
        self.eval_raw_rows_parallel(raw_slice, x_eff, out)
    }

    fn eval_raw_rows_parallel(
        &self,
        raw_slice: &[u8],
        x_eff: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let num_rows = out.len();
            if num_rows >= MIN_PARALLEL_BONSAI_ROWS
                && flm_common::parallelism::active_parallel_scopes() == 0
            {
                let threads = flm_common::parallelism::CpuThreadPool::global_num_threads();
                let chunk_rows = num_rows.div_ceil(threads.max(1)).max(1);
                if threads > 1 && num_rows > chunk_rows {
                    let first_err: Mutex<Option<Error>> = Mutex::new(None);
                    flm_common::parallel_scoped::scoped_chunks_mut(
                        out,
                        chunk_rows,
                        |chunk_idx, out_chunk| {
                            let guard = matmul::enter_matmul_worker();
                            let row_start = chunk_idx.saturating_mul(chunk_rows);
                            let row_end = row_start.saturating_add(out_chunk.len());
                            let res = row_span(raw_slice, row_start, row_end, self.row_bytes)
                                .and_then(|sub_raw| {
                                    qmv_bonsai_f32(self.ggml_type, sub_raw, x_eff, out_chunk)
                                });
                            if let Err(err) = res {
                                record_first_err(&first_err, err);
                            }
                            drop(guard);
                        },
                    );
                    if let Some(err) = take_first_err(&first_err) {
                        return Err(err);
                    }
                    return Ok(());
                }
            }
        }
        qmv_bonsai_f32(self.ggml_type, raw_slice, x_eff, out)
    }

    /// Evaluates `y = X W^T` for `num_tokens` rows on CPU using compact bytes.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::Tensor`] on dimension/codec errors.
    pub fn qmm(&self, x: &[f32], num_tokens: usize, y: &mut [f32]) -> Result<()> {
        let in_f = self.in_features;
        let out_f = self.out_features;
        if x.len() < num_tokens.saturating_mul(in_f) || y.len() < num_tokens.saturating_mul(out_f) {
            return Err(Error::InvalidShape(ERR_DIM_MISMATCH.to_owned()));
        }
        for tok in 0..num_tokens {
            let x_row = x
                .get(tok * in_f..(tok + 1) * in_f)
                .ok_or_else(|| Error::InvalidShape(ERR_DIM_MISMATCH.to_owned()))?;
            let y_row = y
                .get_mut(tok * out_f..(tok + 1) * out_f)
                .ok_or_else(|| Error::InvalidShape(ERR_DIM_MISMATCH.to_owned()))?;
            self.qmv_row_range(0, out_f, x_row, y_row)?;
        }
        if num_tokens == 1 {
            matmul::record_qmv_invocations(1);
        } else if num_tokens > 1 {
            matmul::record_qmm_invocations(1);
        }
        Ok(())
    }

    /// Dequantizes a single row `row` into primal `f32` coordinates (`unrotate_inverse_row_inplace`
    /// applied when `hadamard` is attached, e.g. `token_embd.weight` `embed_gather`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::Tensor`] on bounds or codec failure.
    pub fn dequant_row(&self, row: usize, out: &mut [f32]) -> Result<()> {
        if row >= self.out_features || out.len() != self.in_features {
            return Err(Error::InvalidShape(ERR_ROW_OUT_OF_RANGE.to_owned()));
        }
        let raw = self.raw_bytes()?;
        let row_raw = row_span(raw, row, row + 1, self.row_bytes)?;
        match self.ggml_type {
            GgufTensorType::Q1_0 => dequant_q1_0_row(row_raw, out)?,
            GgufTensorType::Q2_0 => dequant_q2_0_row(row_raw, out)?,
            GgufTensorType::Pq2_0 => dequant_pq2_0_row(row_raw, out)?,
            GgufTensorType::Ptq1_0 => dequant_ptq1_0_row(row_raw, out)?,
            other => {
                return Err(Error::InvalidArgument(format!(
                    "{ERR_INVALID_TYPE}: {other:?}"
                )));
            }
        }
        if let Some(ref h) = self.hadamard {
            h.unrotate_inverse_row_inplace(out)?;
        }
        Ok(())
    }

    /// Permutes rows from interleaved `[q_0, gate_0, ...]` into `[q_0, ..., gate_0, ...]` while
    /// keeping the compact `1.125..2.25 bpw` raw block layout intact.
    ///
    /// # Errors
    /// Returns [`Error`] if raw bytes cannot be borrowed.
    pub fn deinterleave_heads_2(&self, num_heads: usize, head_dim: usize) -> Result<Self> {
        let permuted = permute_heads_2_rows(self.raw_bytes()?, self.row_bytes, num_heads, head_dim);
        let byte_len = permuted.len();
        Ok(Self {
            ggml_type: self.ggml_type,
            out_features: self.out_features,
            in_features: self.in_features,
            row_bytes: self.row_bytes,
            byte_len,
            bytes: BonsaiRawBytes::Owned(Arc::from(permuted)),
            hadamard: self.hadamard.clone(),
            is_inverse: self.is_inverse,
        })
    }

    /// Dispatches native compact GPU execution via `hadamard_rotate.tmpl.wgsl` +
    /// `bonsai_q2_0.tmpl.wgsl` (`Q2_0`, `PQ2_0`, `PTQ1_0`, `Q1_0`), reusing `preuploaded_w_q`
    /// when available.
    ///
    /// # Errors
    /// Returns [`Error`] on shape mismatch, GPU allocation failure, or kernel dispatch error.
    pub fn dispatch_gpu(
        &self,
        registry: &flm_ops::KernelRegistry,
        preuploaded_w_q: Option<&Arc<TypedBuffer<u32>>>,
        x_batch: &[f32],
        m: usize,
        out_batch: &mut [f32],
    ) -> Result<flm_ops::registry::MatmulPlan> {
        let dev = &registry.device;
        let scheme = flm_common::WeightScheme::Affine4 {
            group: self.group_size(),
        };
        let plan = flm_ops::registry::MatmulPlan::resolve(m, scheme, dev.caps());
        if dev.as_any().downcast_ref::<flm_ops::CpuDevice>().is_some() {
            self.qmm(x_batch, m, out_batch)?;
            return Ok(plan);
        }
        let in_f = self.in_features;
        let out_f = self.out_features;
        if x_batch.len() < m.saturating_mul(in_f) || out_batch.len() < m.saturating_mul(out_f) {
            return Err(Error::InvalidShape(ERR_DIM_MISMATCH.to_owned()));
        }
        if m == 0 {
            return Ok(plan);
        }
        let format = BonsaiKernelFormat::from_gguf_type(self.ggml_type)?;
        let expected_words = self.packed_u32_word_len();
        let reused_w_q = preuploaded_w_q.filter(|b| b.len() == expected_words);
        let owned_w_q = if reused_w_q.is_some() {
            None
        } else {
            let words = self.packed_u32_words()?;
            let uploaded = TypedBuffer::<u32>::storage_from(dev.as_ref(), &words)
                .map_err(|err| Error::Compute(err.to_string()))?;
            flm_ops::registry::record_gpu_weight_upload_bytes(uploaded.size_bytes());
            Some(uploaded)
        };
        let w_ref: &TypedBuffer<u32> = match (reused_w_q, owned_w_q.as_ref()) {
            (Some(buf), _) => buf.as_ref(),
            (None, Some(buf)) => buf,
            (None, None) => return Err(Error::Compute(ERR_MISSING_GPU_WEIGHTS.to_owned())),
        };
        let x_slice = x_batch
            .get(..m.saturating_mul(in_f))
            .ok_or_else(|| Error::InvalidShape(ERR_DIM_MISMATCH.to_owned()))?;
        let x_eff_gpu = self.prepare_gpu_input(dev, x_slice, m)?;
        let qmv_kernel = get_or_compile_bonsai_qmv_kernel(dev, format)?;

        if m == 1 {
            let out_gpu = TypedBuffer::<f32>::storage(dev.as_ref(), out_f)
                .map_err(|err| Error::Compute(err.to_string()))?;
            bonsai_qmv_gpu(
                dev.as_ref(),
                qmv_kernel.as_ref(),
                format,
                BonsaiQmvBindings {
                    in_weights_words: w_ref,
                    in_x: &x_eff_gpu,
                    out_y: &out_gpu,
                },
                out_f,
                in_f,
            )?;
            let dst = out_batch
                .get_mut(..out_f)
                .ok_or_else(|| Error::InvalidShape(ERR_DIM_MISMATCH.to_owned()))?;
            out_gpu
                .read_into(dst)
                .map_err(|err| Error::Compute(err.to_string()))?;
        } else {
            let align = usize::try_from(dev.caps().min_storage_buffer_offset_alignment.max(1))
                .map_err(|err| Error::Compute(format!("alignment overflow: {err}")))?;
            let row_byte_stride = in_f.saturating_mul(BYTES_PER_F32);
            let can_sub_view = row_byte_stride.is_multiple_of(align);
            let host_x_eff = if can_sub_view {
                None
            } else {
                let mut buf = vec![0.0_f32; m.saturating_mul(in_f)];
                x_eff_gpu
                    .read_into(&mut buf)
                    .map_err(|err| Error::Compute(err.to_string()))?;
                Some(buf)
            };
            let out_tok_gpu = TypedBuffer::<f32>::storage(dev.as_ref(), out_f)
                .map_err(|err| Error::Compute(err.to_string()))?;
            for tok in 0..m {
                let tok_view = if let Some(ref host_x) = host_x_eff {
                    let row = host_x
                        .get(tok * in_f..(tok + 1) * in_f)
                        .ok_or_else(|| Error::InvalidShape(ERR_DIM_MISMATCH.to_owned()))?;
                    TypedBuffer::<f32>::storage_from(dev.as_ref(), row)
                        .map_err(|err| Error::Compute(err.to_string()))?
                } else {
                    x_eff_gpu
                        .sub_view(tok * in_f..(tok + 1) * in_f)
                        .map_err(|err| Error::Compute(err.to_string()))?
                };
                bonsai_qmv_gpu(
                    dev.as_ref(),
                    qmv_kernel.as_ref(),
                    format,
                    BonsaiQmvBindings {
                        in_weights_words: w_ref,
                        in_x: &tok_view,
                        out_y: &out_tok_gpu,
                    },
                    out_f,
                    in_f,
                )?;
                let dst = out_batch
                    .get_mut(tok * out_f..(tok + 1) * out_f)
                    .ok_or_else(|| Error::InvalidShape(ERR_DIM_MISMATCH.to_owned()))?;
                out_tok_gpu
                    .read_into(dst)
                    .map_err(|err| Error::Compute(err.to_string()))?;
            }
        }
        flm_ops::registry::record_gpu_matmul_plan_selected(
            flm_ops::registry::MatmulProjectionKind::LmHead,
            m,
            plan,
        );
        Ok(plan)
    }

    fn prepare_gpu_input(
        &self,
        dev: &Arc<dyn ComputeDevice>,
        x_slice: &[f32],
        m: usize,
    ) -> Result<TypedBuffer<f32>> {
        let Some(ref h) = self.hadamard else {
            return TypedBuffer::<f32>::storage_from(dev.as_ref(), x_slice)
                .map_err(|err| Error::Compute(err.to_string()));
        };
        if h.block_size < MIN_GPU_HADAMARD_BLOCK {
            let mut host_rot = x_slice.to_vec();
            for row in host_rot.chunks_exact_mut(self.in_features) {
                h.rotate_input_row_inplace(row)?;
            }
            return TypedBuffer::<f32>::storage_from(dev.as_ref(), &host_rot)
                .map_err(|err| Error::Compute(err.to_string()));
        }
        let signs = h.signs_for_width(self.in_features)?;
        let spec = HadamardRotateSpec {
            block_size: h.block_size,
            has_signs: signs.is_some(),
            direction: h.sign_mode.input_direction(),
        };
        let rot_kernel = get_or_compile_hadamard_kernel(dev, spec)?;
        let x_in_gpu = TypedBuffer::<f32>::storage_from(dev.as_ref(), x_slice)
            .map_err(|err| Error::Compute(err.to_string()))?;
        let x_rot_gpu =
            TypedBuffer::<f32>::storage(dev.as_ref(), m.saturating_mul(self.in_features))
                .map_err(|err| Error::Compute(err.to_string()))?;
        let signs_gpu = match signs {
            Some(s) => Some(
                TypedBuffer::<f32>::storage_from(dev.as_ref(), s)
                    .map_err(|err| Error::Compute(err.to_string()))?,
            ),
            None => None,
        };
        let in_signs: Option<&dyn Binding> = match &signs_gpu {
            Some(buf) => Some(buf),
            None => None,
        };
        hadamard_rotate_gpu(
            dev.as_ref(),
            rot_kernel.as_ref(),
            HadamardRotateBindings {
                in_x: &x_in_gpu,
                in_signs,
                out_y: &x_rot_gpu,
            },
            m,
            self.in_features,
            h.block_size,
        )?;
        Ok(x_rot_gpu)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BonsaiCacheKey {
    Qmv(BonsaiKernelFormat),
    Hadamard(HadamardRotateSpec),
}

type BonsaiCacheEntry = (
    Weak<dyn ComputeDevice>,
    BonsaiCacheKey,
    Arc<dyn ComputeKernel>,
);

static BONSAI_KERNEL_CACHE: OnceLock<Mutex<Vec<BonsaiCacheEntry>>> = OnceLock::new();

fn lock_bonsai_cache() -> std::sync::MutexGuard<'static, Vec<BonsaiCacheEntry>> {
    let mutex = BONSAI_KERNEL_CACHE.get_or_init(|| Mutex::new(Vec::new()));
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn get_or_compile_cached(
    dev: &Arc<dyn ComputeDevice>,
    key: BonsaiCacheKey,
    compile: impl FnOnce() -> Result<Arc<dyn ComputeKernel>>,
) -> Result<Arc<dyn ComputeKernel>> {
    let target_weak = Arc::downgrade(dev);
    {
        let mut cache = lock_bonsai_cache();
        cache.retain(|(weak, _, _)| weak.strong_count() > 0);
        if let Some((_, _, kernel)) = cache
            .iter()
            .find(|(weak, k, _)| *k == key && Weak::ptr_eq(weak, &target_weak))
        {
            return Ok(Arc::clone(kernel));
        }
    }
    let compiled = compile()?;
    let mut cache = lock_bonsai_cache();
    if let Some((_, _, existing)) = cache
        .iter()
        .find(|(weak, k, _)| *k == key && Weak::ptr_eq(weak, &target_weak))
    {
        return Ok(Arc::clone(existing));
    }
    cache.push((target_weak, key, Arc::clone(&compiled)));
    drop(cache);
    Ok(compiled)
}

fn get_or_compile_bonsai_qmv_kernel(
    dev: &Arc<dyn ComputeDevice>,
    format: BonsaiKernelFormat,
) -> Result<Arc<dyn ComputeKernel>> {
    get_or_compile_cached(dev, BonsaiCacheKey::Qmv(format), || {
        compile_bonsai_qmv_kernel(dev.as_ref(), format)
    })
}

fn get_or_compile_hadamard_kernel(
    dev: &Arc<dyn ComputeDevice>,
    spec: HadamardRotateSpec,
) -> Result<Arc<dyn ComputeKernel>> {
    get_or_compile_cached(dev, BonsaiCacheKey::Hadamard(spec), || {
        compile_hadamard_rotate_kernel(dev.as_ref(), spec)
    })
}
