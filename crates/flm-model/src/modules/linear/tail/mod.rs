//! CPU/GPU forward execution and unit tests for [`QuantLinear`] and [`QuantBuffer`].

mod record;
mod streamed;

use std::sync::Arc;

use flm_quant::{Q4_0x8Matrix, QuantizedMatrix, matmul::qmv_generic};
use gpu_compute::Binding;
pub use record::{Linear, QmvRecordBindings};

use super::{QuantLinear, RepackedTiles};
use crate::constants::NIBBLES_PER_U32;

const ERR_INPUT_DIM_MISMATCH: &str = "Input vector dimension mismatch";
const ERR_OUTPUT_DIM_MISMATCH: &str = "Output vector dimension mismatch";
const ERR_ROW_BOUNDS: &str = "Row index out of bounds";
const ERR_QMV_FAILED: &str = "qmv failed in QuantLinear::forward";
const ERR_DEQUANT_ROW_FAILED: &str = "tile row dequantization failed in QuantLinear::dequant_row";
const ERR_EMBED_CAPACITY: &str = "output buffer capacity is too small for gathered embedding rows";
const LOG_READ_DEVICE_WEIGHTS_ERR: &str =
    "failed reading back device_weights in QuantLinear host fallback";
const LOG_GROUP_COUNT_MISMATCH: &str = "QuantLinear::forward_group tile count mismatch";

impl QuantLinear {
    fn with_host_weights_slice<R>(&self, f: impl FnOnce(&[u32]) -> R) -> R {
        let slice = self.w_q.as_slice();
        if !slice.is_empty() {
            return f(slice);
        }
        if let Some(dev_buf) = &self.device_weights {
            let elem_count = dev_buf.element_count();
            let mut temp = vec![0u32; elem_count];
            match dev_buf
                .buffer()
                .read_bytes(dev_buf.offset_bytes(), bytemuck::cast_slice_mut(&mut temp))
            {
                Ok(()) => return f(&temp),
                Err(err) => {
                    tracing::debug!(error = %err, "{LOG_READ_DEVICE_WEIGHTS_ERR}");
                }
            }
        }
        f(slice)
    }

    /// Compute matrix-vector multiplication on CPU: `out = x @ W^T`.
    ///
    /// # Panics
    /// Panics if `x.len != self.in_features` or `out.len != self.out_features`.
    pub fn forward(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.in_features, "{ERR_INPUT_DIM_MISMATCH}");
        assert_eq!(out.len(), self.out_features, "{ERR_OUTPUT_DIM_MISMATCH}");
        if let Some(repacked) = self.repacked_tile_4x8() {
            if let Err(e) = repacked.qmv(x, out) {
                tracing::error!("{ERR_QMV_FAILED}: {e}");
            }
            return;
        }
        if self.can_stream_unmapped_host_rows() {
            self.forward_rows_streamed(0, self.out_features, x, 1, out, self.out_features);
            return;
        }
        self.with_host_weights_slice(|w_slice| {
            let matrix = QuantizedMatrix::from_dims(
                w_slice,
                self.scales.as_slice(),
                self.biases.as_slice(),
                self.out_features,
                self.in_features,
                self.group_size,
            );
            if let Err(e) = flm_quant::matmul::qmv_with_optional_repacked_4x8(x, &matrix, None, out)
            {
                tracing::error!("{ERR_QMV_FAILED}: {e}");
            }
        });
    }

    /// Compute batched matrix-matrix multiplication on CPU: `out_batch = x_batch @ W^T`.
    ///
    /// # Panics
    /// Panics if `x_batch.len != num_tokens * self.in_features` or `out_batch.len != num_tokens * self.out_features`.
    pub fn forward_batch(&self, x_batch: &[f32], num_tokens: usize, out_batch: &mut [f32]) {
        assert_eq!(
            x_batch.len(),
            num_tokens.saturating_mul(self.in_features),
            "{ERR_INPUT_DIM_MISMATCH}"
        );
        assert_eq!(
            out_batch.len(),
            num_tokens.saturating_mul(self.out_features),
            "{ERR_OUTPUT_DIM_MISMATCH}"
        );
        if num_tokens == 0 {
            return;
        }
        if num_tokens == 1 {
            self.forward(x_batch, out_batch);
            return;
        }
        if flm_ops::registry::MatmulPlan::resolve(
            num_tokens,
            flm_common::WeightScheme::Affine4 {
                group: self.group_size,
            },
            &flm_ops::device::cpu::CPU_DEVICE_CAPS,
        ) == flm_ops::registry::MatmulPlan::Mmv
        {
            self.forward(x_batch, out_batch);
            return;
        }
        if let Some(repacked) = self.repacked_tile_4x8() {
            if let Err(e) = repacked.qmm(x_batch, num_tokens, out_batch) {
                tracing::error!("{ERR_QMV_FAILED}: {e}");
            }
            return;
        }
        if self.can_stream_unmapped_host_rows() {
            self.forward_rows_streamed(
                0,
                self.out_features,
                x_batch,
                num_tokens,
                out_batch,
                self.out_features,
            );
            return;
        }
        self.with_host_weights_slice(|w_slice| {
            let matrix = QuantizedMatrix::from_dims(
                w_slice,
                self.scales.as_slice(),
                self.biases.as_slice(),
                self.out_features,
                self.in_features,
                self.group_size,
            );
            if let Err(e) = flm_quant::matmul::qmm_with_optional_repacked_4x8(
                x_batch, &matrix, None, num_tokens, out_batch,
            ) {
                tracing::error!("{ERR_QMV_FAILED}: {e}");
            }
        });
    }

    /// The lossless GGUF `Q4_0` tiles of this projection, if it was loaded from them.
    #[must_use]
    pub fn q4_0_tiles(&self) -> Option<&Q4_0x8Matrix> {
        if flm_quant::q8_act::is_exact_f32_activations_forced() {
            return None;
        }
        match self.repacked_tile_4x8() {
            Some(RepackedTiles::Q4_0(matrix)) => Some(matrix),
            Some(
                RepackedTiles::Affine4Bf16(_)
                | RepackedTiles::Gguf(_)
                | RepackedTiles::Kquant(_)
                | RepackedTiles::Affine8(_)
                | RepackedTiles::AffineBits(_)
                | RepackedTiles::Mxfp4(_)
                | RepackedTiles::Fp8E4m3(_)
                | RepackedTiles::BonsaiTernary(_),
            )
            | None => None,
        }
    }

    /// The 4-row affine 4-bit `bf16` tiles of this projection, if it was repacked into them.
    #[must_use]
    pub fn affine4_bf16_tiles(
        &self,
    ) -> Option<&flm_quant::Q4Tile4x8Matrix<half::bf16, half::bf16>> {
        if flm_quant::q8_act::is_exact_f32_activations_forced() {
            return None;
        }
        match self.repacked_tile_4x8() {
            Some(RepackedTiles::Affine4Bf16(matrix)) => Some(matrix),
            Some(
                RepackedTiles::Q4_0(_)
                | RepackedTiles::Gguf(_)
                | RepackedTiles::Kquant(_)
                | RepackedTiles::Affine8(_)
                | RepackedTiles::AffineBits(_)
                | RepackedTiles::Mxfp4(_)
                | RepackedTiles::Fp8E4m3(_)
                | RepackedTiles::BonsaiTernary(_),
            )
            | None => None,
        }
    }

    /// The lossless GGUF `Q4_K`/`IQ4_NL`/`Q8_0`/`Q6_K` 4-row tiles of this projection, if loaded from them.
    #[must_use]
    pub fn gguf_tiles(&self) -> Option<&flm_quant::GgufTile4x8Matrix> {
        if flm_quant::q8_act::is_exact_f32_activations_forced() {
            return None;
        }
        match self.repacked_tile_4x8() {
            Some(RepackedTiles::Gguf(matrix)) => Some(matrix),
            Some(
                RepackedTiles::Q4_0(_)
                | RepackedTiles::Affine4Bf16(_)
                | RepackedTiles::Kquant(_)
                | RepackedTiles::Affine8(_)
                | RepackedTiles::AffineBits(_)
                | RepackedTiles::Mxfp4(_)
                | RepackedTiles::Fp8E4m3(_)
                | RepackedTiles::BonsaiTernary(_),
            )
            | None => None,
        }
    }

    /// Evaluate projections that share one activation (`q`/`k`/`v`).
    ///
    /// # Panics
    /// Panics if `x_batch` or any `outs[i]` disagrees with `num_tokens` and the projection shape.
    pub fn forward_group<const N: usize>(
        projs: [&Self; N],
        x_batch: &[f32],
        num_tokens: usize,
        outs: [&mut [f32]; N],
    ) {
        let record_group_telemetry = || {
            if num_tokens == 0 || N == 0 {
                return;
            }
            let count = match u64::try_from(N) {
                Ok(v) => v,
                Err(err) => {
                    tracing::debug!(error = %err, "{LOG_GROUP_COUNT_MISMATCH}");
                    u64::MAX
                }
            };
            if num_tokens == 1 {
                flm_quant::matmul::record_qmv_invocations(count);
            } else {
                flm_quant::matmul::record_qmm_invocations(count);
            }
        };
        let q4_tiles: Option<Vec<&Q4_0x8Matrix>> = projs.iter().map(|p| p.q4_0_tiles()).collect();
        if let Some(vec_q4) = q4_tiles {
            match <[&Q4_0x8Matrix; N]>::try_from(vec_q4) {
                Ok(mats) => {
                    for (proj, out) in projs.iter().zip(&outs) {
                        assert_eq!(
                            x_batch.len(),
                            num_tokens * proj.in_features,
                            "{ERR_INPUT_DIM_MISMATCH}"
                        );
                        assert_eq!(
                            out.len(),
                            num_tokens * proj.out_features,
                            "{ERR_OUTPUT_DIM_MISMATCH}"
                        );
                    }
                    record_group_telemetry();
                    let mut outs_mut = outs;
                    match Q4_0x8Matrix::qmm_group(
                        mats,
                        x_batch,
                        num_tokens,
                        outs_mut.each_mut().map(|s| &mut **s),
                    ) {
                        Ok(()) => return,
                        Err(e) => {
                            tracing::error!("{ERR_QMV_FAILED}: {e}");
                        }
                    }
                    let outs = outs_mut;
                    for (proj, out) in projs.iter().zip(outs) {
                        if num_tokens == 1 {
                            proj.forward(x_batch, out);
                        } else {
                            proj.forward_batch(x_batch, num_tokens, out);
                        }
                    }
                    return;
                }
                Err(rejected) => {
                    tracing::debug!("{LOG_GROUP_COUNT_MISMATCH}: {}", rejected.len());
                }
            }
        }
        let affine_tiles: Option<Vec<&flm_quant::Q4Tile4x8Matrix<half::bf16, half::bf16>>> =
            projs.iter().map(|p| p.affine4_bf16_tiles()).collect();
        if let Some(vec_aff) = affine_tiles {
            match <[&flm_quant::Q4Tile4x8Matrix<half::bf16, half::bf16>; N]>::try_from(vec_aff) {
                Ok(mats) => {
                    for (proj, out) in projs.iter().zip(&outs) {
                        assert_eq!(
                            x_batch.len(),
                            num_tokens * proj.in_features,
                            "{ERR_INPUT_DIM_MISMATCH}"
                        );
                        assert_eq!(
                            out.len(),
                            num_tokens * proj.out_features,
                            "{ERR_OUTPUT_DIM_MISMATCH}"
                        );
                    }
                    record_group_telemetry();
                    let mut outs_mut = outs;
                    match flm_quant::Q4Tile4x8Matrix::qmm_group(
                        mats,
                        x_batch,
                        num_tokens,
                        outs_mut.each_mut().map(|s| &mut **s),
                    ) {
                        Ok(()) => return,
                        Err(e) => {
                            tracing::error!("{ERR_QMV_FAILED}: {e}");
                        }
                    }
                    let outs = outs_mut;
                    for (proj, out) in projs.iter().zip(outs) {
                        if num_tokens == 1 {
                            proj.forward(x_batch, out);
                        } else {
                            proj.forward_batch(x_batch, num_tokens, out);
                        }
                    }
                    return;
                }
                Err(rejected) => {
                    tracing::debug!("{LOG_GROUP_COUNT_MISMATCH}: {}", rejected.len());
                }
            }
        }
        let gguf_tiles: Option<Vec<&flm_quant::GgufTile4x8Matrix>> =
            projs.iter().map(|p| p.gguf_tiles()).collect();
        if let Some(vec_mats) = gguf_tiles {
            match <[&flm_quant::GgufTile4x8Matrix; N]>::try_from(vec_mats) {
                Ok(mats) => {
                    for (proj, out) in projs.iter().zip(&outs) {
                        assert_eq!(
                            x_batch.len(),
                            num_tokens * proj.in_features,
                            "{ERR_INPUT_DIM_MISMATCH}"
                        );
                        assert_eq!(
                            out.len(),
                            num_tokens * proj.out_features,
                            "{ERR_OUTPUT_DIM_MISMATCH}"
                        );
                    }
                    record_group_telemetry();
                    let mut outs_mut = outs;
                    match flm_quant::GgufTile4x8Matrix::qmm_group(
                        mats,
                        x_batch,
                        num_tokens,
                        outs_mut.each_mut().map(|s| &mut **s),
                    ) {
                        Ok(()) => return,
                        Err(e) => {
                            tracing::error!("{ERR_QMV_FAILED}: {e}");
                        }
                    }
                    let outs = outs_mut;
                    for (proj, out) in projs.iter().zip(outs) {
                        if num_tokens == 1 {
                            proj.forward(x_batch, out);
                        } else {
                            proj.forward_batch(x_batch, num_tokens, out);
                        }
                    }
                    return;
                }
                Err(rejected) => {
                    tracing::debug!("{LOG_GROUP_COUNT_MISMATCH}: {}", rejected.len());
                }
            }
        }
        let mut outs = outs;
        if Self::try_forward_group_streamed(
            projs,
            x_batch,
            num_tokens,
            outs.each_mut().map(|s| &mut **s),
        ) {
            return;
        }
        for (proj, out) in projs.iter().zip(outs) {
            if num_tokens == 1 {
                proj.forward(x_batch, out);
            } else {
                proj.forward_batch(x_batch, num_tokens, out);
            }
        }
    }

    /// Compute single-threaded batched matrix-matrix multiplication on CPU: `out_batch = x_batch @ W^T`,
    /// propagating dimension or quantization kernel errors as [`flm_common::Result`].
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dimensions mismatch or quantized GEMM fails.
    pub fn try_forward_batch_single_thread(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        out_batch: &mut [f32],
    ) -> flm_common::Result<()> {
        if x_batch.len() != num_tokens.saturating_mul(self.in_features) {
            return Err(flm_common::Error::InvalidShape(
                ERR_INPUT_DIM_MISMATCH.to_owned(),
            ));
        }
        if out_batch.len() != num_tokens.saturating_mul(self.out_features) {
            return Err(flm_common::Error::InvalidShape(
                ERR_OUTPUT_DIM_MISMATCH.to_owned(),
            ));
        }
        if num_tokens == 0 {
            return Ok(());
        }
        if num_tokens == 1 {
            return self.try_forward_single_token(x_batch, out_batch);
        }
        if let Some(repacked) = self.repacked_tile_4x8() {
            return repacked
                .qmm(x_batch, num_tokens, out_batch)
                .map_err(|e| flm_common::Error::Compute(format!("{ERR_QMV_FAILED}: {e}")));
        }
        if self.can_stream_unmapped_host_rows() {
            self.forward_rows_streamed(
                0,
                self.out_features,
                x_batch,
                num_tokens,
                out_batch,
                self.out_features,
            );
            return Ok(());
        }
        let mut qmm_res = Ok(());
        self.with_host_weights_slice(|w_slice| {
            let matrix = QuantizedMatrix::from_dims(
                w_slice,
                self.scales.as_slice(),
                self.biases.as_slice(),
                self.out_features,
                self.in_features,
                self.group_size,
            );
            if let Err(e) = flm_quant::matmul::qmm_with_optional_repacked_4x8(
                x_batch, &matrix, None, num_tokens, out_batch,
            ) {
                qmm_res = Err(flm_common::Error::Compute(format!("{ERR_QMV_FAILED}: {e}")));
            }
        });
        qmm_res
    }

    fn try_forward_single_token(&self, x: &[f32], out: &mut [f32]) -> flm_common::Result<()> {
        if let Some(repacked) = self.repacked_tile_4x8() {
            return repacked
                .qmv(x, out)
                .map_err(|e| flm_common::Error::Compute(format!("{ERR_QMV_FAILED}: {e}")));
        }
        if self.can_stream_unmapped_host_rows() {
            self.forward_rows_streamed(0, self.out_features, x, 1, out, self.out_features);
            return Ok(());
        }
        let mut qmv_res = Ok(());
        self.with_host_weights_slice(|w_slice| {
            let matrix = QuantizedMatrix::from_dims(
                w_slice,
                self.scales.as_slice(),
                self.biases.as_slice(),
                self.out_features,
                self.in_features,
                self.group_size,
            );
            if let Err(e) = flm_quant::matmul::qmv_with_optional_repacked_4x8(x, &matrix, None, out)
            {
                qmv_res = Err(flm_common::Error::Compute(format!("{ERR_QMV_FAILED}: {e}")));
            }
        });
        qmv_res
    }

    /// Compute single-threaded batched matrix-matrix multiplication on CPU: `out_batch = x_batch @ W^T`.
    ///
    /// # Panics
    /// Panics if `x_batch.len != num_tokens * self.in_features` or `out_batch.len != num_tokens * self.out_features`.
    pub fn forward_batch_single_thread(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        out_batch: &mut [f32],
    ) {
        assert_eq!(
            x_batch.len(),
            num_tokens.saturating_mul(self.in_features),
            "{ERR_INPUT_DIM_MISMATCH}"
        );
        assert_eq!(
            out_batch.len(),
            num_tokens.saturating_mul(self.out_features),
            "{ERR_OUTPUT_DIM_MISMATCH}"
        );
        if let Err(err) = self.try_forward_batch_single_thread(x_batch, num_tokens, out_batch) {
            tracing::error!(error = %err, "{ERR_QMV_FAILED}");
            for (tok_idx, out_row) in out_batch.chunks_exact_mut(self.out_features).enumerate() {
                if let Some(x_row) =
                    x_batch.get(tok_idx * self.in_features..(tok_idx + 1) * self.in_features)
                {
                    self.forward(x_row, out_row);
                }
            }
        }
    }

    /// Compute matrix-vector multiplication for a contiguous range of rows.
    ///
    /// # Panics
    /// Panics if `x.len != self.in_features`, `out.len != num_rows`, or row bounds are exceeded.
    pub fn forward_row_range(&self, start_row: usize, num_rows: usize, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.in_features, "{ERR_INPUT_DIM_MISMATCH}");
        assert_eq!(out.len(), num_rows, "{ERR_OUTPUT_DIM_MISMATCH}");
        assert!(
            start_row + num_rows <= self.out_features,
            "{ERR_ROW_BOUNDS}"
        );
        if start_row == 0 && num_rows == self.out_features {
            self.forward(x, out);
            return;
        }
        if let Some(repacked) = self.repacked_tile_4x8() {
            if let Err(e) = repacked.qmv_row_range(start_row, num_rows, x, out) {
                tracing::error!("{ERR_QMV_FAILED}: {e}");
            }
            return;
        }
        if self.can_stream_unmapped_host_rows() {
            self.forward_rows_streamed(start_row, num_rows, x, 1, out, num_rows);
            return;
        }

        let words_per_row = self.in_features.div_euclid(NIBBLES_PER_U32);
        let groups_per_row = self.in_features.div_euclid(self.group_size);
        let w_start = start_row * words_per_row;
        let w_end = (start_row + num_rows) * words_per_row;
        let g_start = start_row * groups_per_row;
        let g_end = (start_row + num_rows) * groups_per_row;

        self.with_host_weights_slice(|full_w| {
            let (Some(w_slice), Some(s_slice), Some(b_slice)) = (
                full_w.get(w_start..w_end),
                self.scales.get(g_start..g_end),
                self.biases.get(g_start..g_end),
            ) else {
                return;
            };

            let matrix = QuantizedMatrix::from_dims(
                w_slice,
                s_slice,
                b_slice,
                num_rows,
                self.in_features,
                self.group_size,
            );
            if let Err(e) = qmv_generic(x, &matrix, None, out) {
                tracing::error!("{ERR_QMV_FAILED}: {e}");
            }
        });
    }

    /// Dequantize a single row into an output slice: `out = W[row, :]`.
    ///
    /// # Panics
    /// Panics if `row >= self.out_features` or `out.len != self.in_features`.
    pub fn dequant_row(&self, row: usize, out: &mut [f32]) {
        assert!(row < self.out_features, "{ERR_ROW_BOUNDS}");
        assert_eq!(out.len(), self.in_features, "{ERR_OUTPUT_DIM_MISMATCH}");
        if let Some(repacked) = self.repacked_tile_4x8() {
            if let Err(e) = repacked.dequant_row(row, out) {
                tracing::error!("{ERR_DEQUANT_ROW_FAILED}: {e}");
            }
            return;
        }

        let words_per_row = self.in_features.div_euclid(NIBBLES_PER_U32);
        let groups_per_row = self.in_features.div_euclid(self.group_size);
        if self.scales.is_f16_source() && self.biases.is_f16_source() {
            const F16_SCALE_BYTES: usize = 2;
            let mut w_row = vec![0u32; words_per_row];
            let mut s_raw = vec![0u8; groups_per_row * F16_SCALE_BYTES];
            let mut b_raw = vec![0u8; groups_per_row * F16_SCALE_BYTES];
            let w_range = row * words_per_row..(row + 1) * words_per_row;
            let g_byte_off = row * groups_per_row * F16_SCALE_BYTES;
            let read_res = self
                .w_q
                .copy_elem_range(w_range, &mut w_row)
                .and_then(|()| self.scales.copy_raw_zero_copy_bytes(g_byte_off, &mut s_raw))
                .and_then(|s_ok| {
                    self.biases
                        .copy_raw_zero_copy_bytes(g_byte_off, &mut b_raw)
                        .map(|b_ok| s_ok && b_ok)
                });
            match read_res {
                Ok(true) => {
                    let bundle = flm_common::BundleView::new(
                        vec![bytemuck::cast_slice(&w_row), &s_raw, &b_raw],
                        flm_common::ExpertLayout::PerExpert,
                        flm_common::QuantScheme::Affine4Bit {
                            group_size: self.group_size,
                        },
                    );
                    if let Err(err) = flm_quant::dequant_row_with_scale_dtype(
                        &bundle,
                        flm_common::DType::F16,
                        0,
                        out,
                    ) {
                        tracing::error!("{ERR_DEQUANT_ROW_FAILED}: {err}");
                    }
                    return;
                }
                Ok(false) => {}
                Err(err) => {
                    tracing::error!("{ERR_DEQUANT_ROW_FAILED}: {err}");
                    return;
                }
            }
        }
        if !self.w_q.is_mapped() || !self.scales.is_mapped() || !self.biases.is_mapped() {
            let mut w_row = vec![0u32; words_per_row];
            let mut s_row = vec![half::bf16::ZERO; groups_per_row];
            let mut b_row = vec![half::bf16::ZERO; groups_per_row];
            let w_range = row * words_per_row..(row + 1) * words_per_row;
            let g_range = row * groups_per_row..(row + 1) * groups_per_row;
            if let Err(err) = self
                .w_q
                .copy_elem_range(w_range, &mut w_row)
                .and_then(|()| self.scales.copy_elem_range(g_range.clone(), &mut s_row))
                .and_then(|()| self.biases.copy_elem_range(g_range, &mut b_row))
            {
                tracing::error!("{ERR_DEQUANT_ROW_FAILED}: {err}");
                return;
            }
            flm_quant::dequant_row_bf16(
                &w_row,
                bytemuck::cast_slice(&s_row),
                bytemuck::cast_slice(&b_row),
                self.in_features,
                self.group_size,
                out,
            );
            return;
        }
        let (Some(w_row), Some(s_row), Some(b_row)) = (
            self.w_q.get(row * words_per_row..(row + 1) * words_per_row),
            self.scales
                .get(row * groups_per_row..(row + 1) * groups_per_row),
            self.biases
                .get(row * groups_per_row..(row + 1) * groups_per_row),
        ) else {
            return;
        };

        flm_quant::dequant_row_bf16(
            w_row,
            bytemuck::cast_slice(s_row),
            bytemuck::cast_slice(b_row),
            self.in_features,
            self.group_size,
            out,
        );
    }

    /// Batched embedding gather and dequantization for prefill tokens.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if any token id exceeds vocabulary bounds or if output slice capacity is insufficient.
    pub fn embed_gather(
        &self,
        tokens: &[u32],
        positions: Option<&[u32]>,
        out: &mut [f32],
    ) -> flm_common::Result<()> {
        if let Some(repacked) = self.repacked_tile_4x8() {
            return repacked.embed_gather(tokens, positions, out);
        }
        if !self.w_q.is_mapped() || !self.scales.is_mapped() || !self.biases.is_mapped() {
            let num_tokens = tokens.len();
            if num_tokens == 0 || self.in_features == 0 {
                return Ok(());
            }
            let words_per_row = self.in_features.div_ceil(NIBBLES_PER_U32);
            let groups_per_row = self.in_features.div_ceil(self.group_size);
            let mut w_row = vec![0u32; words_per_row];
            let mut s_row = vec![half::bf16::ZERO; groups_per_row];
            let mut b_row = vec![half::bf16::ZERO; groups_per_row];
            for (i, &token_u32) in tokens.iter().enumerate() {
                let token_id = token_u32 as usize;
                if self.out_features > 0 && token_id >= self.out_features {
                    return Err(flm_common::Error::Tensor(format!(
                        "token id exceeds vocabulary table bounds: token={token_id} vocab_size={}",
                        self.out_features
                    )));
                }
                let out_row = match positions {
                    Some(pos_slice) => {
                        let pos_val = pos_slice.get(i).copied().ok_or_else(|| {
                            flm_common::Error::InvalidShape(format!(
                                "positions slice length {} shorter than tokens length {num_tokens}",
                                pos_slice.len()
                            ))
                        })?;
                        pos_val as usize
                    }
                    None => i,
                };
                let out_start = out_row.saturating_mul(self.in_features);
                let out_end = out_start.saturating_add(self.in_features);
                let out_slice = out.get_mut(out_start..out_end).ok_or_else(|| {
                    flm_common::Error::InvalidShape(ERR_EMBED_CAPACITY.to_owned())
                })?;
                let w_start = token_id.saturating_mul(words_per_row);
                let g_start = token_id.saturating_mul(groups_per_row);
                self.w_q
                    .copy_elem_range(w_start..w_start + words_per_row, &mut w_row)?;
                self.scales
                    .copy_elem_range(g_start..g_start + groups_per_row, &mut s_row)?;
                self.biases
                    .copy_elem_range(g_start..g_start + groups_per_row, &mut b_row)?;
                flm_quant::dequant_row_bf16(
                    &w_row,
                    bytemuck::cast_slice(&s_row),
                    bytemuck::cast_slice(&b_row),
                    self.in_features,
                    self.group_size,
                    out_slice,
                );
            }
            return Ok(());
        }
        let mut inputs = flm_ops::kernels::embed_gather::EmbedGatherBf16CpuInputs {
            tokens,
            positions,
            w_q: &self.w_q,
            scales_bf16: bytemuck::cast_slice(&self.scales),
            biases_bf16: bytemuck::cast_slice(&self.biases),
            hidden_dim: self.in_features,
            vocab_size: self.out_features,
            out,
        };
        flm_ops::kernels::embed_gather::embed_gather_4bit_bf16_cpu(&mut inputs)
    }

    /// Resolves [`flm_ops::registry::MatmulPlan`] for `m` tokens via `registry.matmul_plan(...)` (`L137.A.1`).
    /// Returns the native [`flm_common::WeightScheme`] of this quantized linear projection.
    #[must_use]
    pub fn weight_scheme(&self) -> flm_common::WeightScheme {
        match self.repacked_tile_4x8() {
            Some(tile) => tile.weight_scheme(),
            None => flm_common::WeightScheme::Affine4 {
                group: self.group_size,
            },
        }
    }

    /// Resolves the [`flm_ops::registry::MatmulPlan`] for `m` activation rows (`L137.A.1`).
    #[must_use]
    pub fn matmul_plan(
        &self,
        registry: &flm_ops::KernelRegistry,
        m: usize,
    ) -> flm_ops::registry::MatmulPlan {
        registry.matmul_plan(m, self.weight_scheme())
    }

    /// Resolves and dispatches GPU quantized matrix multiplication (`M = 1` decode or `M > 1` prefill)
    /// via [`flm_ops::KernelRegistry::matmul_plan`] (`L137.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if tensor allocation or kernel execution fails.
    pub fn forward_gpu(
        &self,
        registry: &flm_ops::KernelRegistry,
        x_batch: &[f32],
        m: usize,
        out_batch: &mut [f32],
    ) -> flm_common::Result<flm_ops::registry::MatmulPlan> {
        if let Some(repacked) = self.repacked_tile_4x8()
            && let Some(plan) = repacked.forward_gpu_non_affine4_with_device(
                registry,
                self.device_weights.as_ref(),
                x_batch,
                m,
                out_batch,
            )?
        {
            return Ok(plan);
        }
        let dev = &registry.device;
        let words_per_row = self.in_features.div_euclid(NIBBLES_PER_U32);
        let groups_per_row = self.in_features.div_euclid(self.group_size);
        let scales_f32: Vec<f32> = self.scales.as_slice().iter().map(|v| v.to_f32()).collect();
        let biases_f32: Vec<f32> = self.biases.as_slice().iter().map(|v| v.to_f32()).collect();
        let a_gpu = flm_ops::GpuTensor::from_f32(
            Arc::clone(dev),
            flm_common::Shape::from([m, self.in_features]),
            x_batch,
        )?;
        let w_gpu = flm_ops::GpuTensor::from_u32(
            Arc::clone(dev),
            flm_common::Shape::from([self.out_features, words_per_row]),
            self.w_q.as_slice(),
        )?;
        let s_gpu = flm_ops::GpuTensor::from_f32(
            Arc::clone(dev),
            flm_common::Shape::from([self.out_features, groups_per_row]),
            &scales_f32,
        )?;
        let b_gpu = flm_ops::GpuTensor::from_f32(
            Arc::clone(dev),
            flm_common::Shape::from([self.out_features, groups_per_row]),
            &biases_f32,
        )?;
        let out_gpu = flm_ops::GpuTensor::alloc_f32(
            Arc::clone(dev),
            flm_common::Shape::from([m, self.out_features]),
        )?;
        let uploaded_weight_bytes = w_gpu
            .buffer()
            .size_bytes()
            .saturating_add(s_gpu.buffer().size_bytes())
            .saturating_add(b_gpu.buffer().size_bytes());
        flm_ops::registry::record_gpu_weight_upload_bytes(uploaded_weight_bytes);
        let tensors = flm_ops::kernels::gemm::GemmTensors {
            a: &a_gpu,
            w_q: &w_gpu,
            scales: &s_gpu,
            biases: &b_gpu,
            out_c: &out_gpu,
            proj_bias: None,
        };
        let plan = registry.dispatch_matmul_plan(
            &tensors,
            m,
            self.out_features,
            self.in_features,
            flm_common::WeightScheme::Affine4 {
                group: self.group_size,
            },
        )?;
        flm_ops::registry::record_gpu_matmul_plan_selected(
            flm_ops::registry::MatmulProjectionKind::LmHead,
            m,
            plan,
        );
        let host_out = out_gpu.read_f32()?;
        out_batch.copy_from_slice(&host_out);
        Ok(plan)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use flm_common::{DType, Shape};
    use flm_safetensors::{DeclaredTensor, SafeTensors, SafeTensorsWriter};

    use super::super::QuantBuffer;

    fn write_test_shard(
        path: &std::path::Path,
        name: &str,
        words: &[u32],
    ) -> flm_common::Result<()> {
        let shape = Shape::new(&[2, 4])?;
        let decl = DeclaredTensor::new(name, DType::U32, shape)?;
        let file = std::fs::File::create(path)?;
        let mut writer =
            SafeTensorsWriter::new(file, vec![decl], std::collections::BTreeMap::new())?;
        writer.write_tensor(name, bytemuck::cast_slice(words))?;
        let receipt = writer.finish()?;
        assert_eq!(receipt.tensor_offsets.len(), 1);
        Ok(())
    }

    #[test]
    fn test_sharded_safetensors_quant_buffer_is_zero_copy() -> flm_common::Result<()> {
        let dir = std::env::temp_dir().join(format!("flm_sharded_zc_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;

        let shard1_name = "model-00001-of-00002.safetensors";
        let shard2_name = "model-00002-of-00002.safetensors";
        write_test_shard(
            &dir.join(shard1_name),
            "layer0.weight",
            &[1, 2, 3, 4, 5, 6, 7, 8],
        )?;
        write_test_shard(
            &dir.join(shard2_name),
            "layer1.weight",
            &[9, 10, 11, 12, 13, 14, 15, 16],
        )?;

        let index_json = r#"{"metadata":{"total_size":64},"weight_map":{"layer0.weight":"model-00001-of-00002.safetensors","layer1.weight":"model-00002-of-00002.safetensors"}}"#;
        let index_path = dir.join("model.safetensors.index.json");
        std::fs::write(&index_path, index_json)?;

        let st = Arc::new(SafeTensors::open(&index_path)?);
        assert!(
            st.source().as_slice().is_none(),
            "Multi-file ShardedSource must have as_slice() == None"
        );

        let buf0: QuantBuffer<u32> = QuantBuffer::from_safetensors(&st, "layer0.weight")?;
        let buf1: QuantBuffer<u32> = QuantBuffer::from_safetensors(&st, "layer1.weight")?;

        assert!(matches!(buf0, QuantBuffer::ZeroCopy { .. }));
        assert!(matches!(buf1, QuantBuffer::ZeroCopy { .. }));
        assert!(!buf0.has_fallback());
        assert!(!buf1.has_fallback());
        assert_eq!(&*buf0, &[1u32, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(&*buf1, &[9u32, 10, 11, 12, 13, 14, 15, 16]);

        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_quant_buffer_virtual_sharded_offset_above_4gib() -> flm_common::Result<()> {
        const FIVE_GIB_OFFSET: u64 = 5_u64 * 1024 * 1024 * 1024;
        let build_shard_bytes = |name: &str, words: &[u32]| -> flm_common::Result<Vec<u8>> {
            let shape = Shape::new(&[2, 4])?;
            let decl = DeclaredTensor::new(name, DType::U32, shape)?;
            let mut out = Vec::new();
            let mut writer =
                SafeTensorsWriter::new(&mut out, vec![decl], std::collections::BTreeMap::new())?;
            writer.write_tensor(name, bytemuck::cast_slice(words))?;
            let _receipt = writer.finish()?;
            Ok(out)
        };
        let s0 = flm_safetensors::SliceSource::new(build_shard_bytes(
            "layer0.weight",
            &[1, 2, 3, 4, 5, 6, 7, 8],
        )?);
        let s1 = flm_safetensors::SliceSource::new(build_shard_bytes(
            "high_offset.weight",
            &[11, 22, 33, 44, 55, 66, 77, 88],
        )?);
        let st = Arc::new(SafeTensors::from_virtual_sharded_sources(
            vec![(0, s0), (FIVE_GIB_OFFSET, s1)],
            std::collections::BTreeMap::new(),
        )?);
        let range = st.tensor_file_range_u64("high_offset.weight")?;
        assert!(
            range.start > u64::from(u32::MAX),
            "high_offset.weight start {} must exceed u32::MAX",
            range.start
        );
        let buf: QuantBuffer<u32> = QuantBuffer::from_safetensors(&st, "high_offset.weight")?;
        let mut sub = [0u32; 4];
        buf.copy_elem_range(4..8, &mut sub)?;
        assert_eq!(sub, [55, 66, 77, 88]);
        assert!(!buf.has_fallback());
        assert_eq!(&*buf, &[11u32, 22, 33, 44, 55, 66, 77, 88]);
        Ok(())
    }

    #[test]
    fn test_streamed_chunk_rows_respects_byte_budget_and_minimum() {
        use super::{QuantLinear, streamed::STREAMED_CHUNK_BUDGET_BYTES};

        let wide = QuantLinear::zeros_with_group_size(4096, 10_000, 64);
        let single = wide.streamed_chunk_rows(10_000, 1);
        let row_bytes = 4096_usize.div_euclid(8) * 4 + 2 * 4096_usize.div_euclid(64) * 2;
        assert_eq!(single, STREAMED_CHUNK_BUDGET_BYTES.div_euclid(row_bytes));
        assert!(single * row_bytes <= STREAMED_CHUNK_BUDGET_BYTES);

        let batched = wide.streamed_chunk_rows(10_000, 512);
        assert!(batched < single, "staged outputs must shrink the chunk");
        assert!(batched * (row_bytes + 512 * 4) <= STREAMED_CHUNK_BUDGET_BYTES);

        let narrow = QuantLinear::zeros_with_group_size(64, 3, 64);
        assert_eq!(
            narrow.streamed_chunk_rows(3, 1),
            3,
            "never exceeds requested rows"
        );

        let huge_batch = wide.streamed_chunk_rows(10_000, 1 << 20);
        assert_eq!(huge_batch, 1, "always makes progress with at least one row");
    }
}
