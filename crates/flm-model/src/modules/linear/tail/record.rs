//! GPU command-stream recording (`QmvRecordBindings`) and unquantized [`Linear`] layer.

use gpu_compute::{Binding, BindingSlice, CommandStream, ComputeKernel, Dispatch};

use super::super::QuantLinear;
use crate::{
    constants::QUANT_GROUP_SIZE,
    modules::{ComputeResultExt, QuantProjBindings},
};

const ERR_INPUT_DIM_MISMATCH: &str = "Input vector dimension mismatch";
const ERR_OUTPUT_DIM_MISMATCH: &str = "Output vector dimension mismatch";
const ERR_LINEAR_WEIGHT_LEN_MISMATCH: &str = "Linear weight length mismatch";
const ERR_LINEAR_BIAS_LEN_MISMATCH: &str = "Linear bias length mismatch";
const ERR_OUT_FEATURES_OVERFLOW: &str = "out_features overflow";
const ERR_IN_FEATURES_OVERFLOW: &str = "in_features overflow";
const ERR_ZERO_OUT_FEATURES: &str =
    "QuantLinear has zero out_features: the projection would dispatch no rows";
const ERR_ROW_EXCEEDS_BINDING_LIMIT: &str =
    "a single weight row exceeds the device storage binding limit";
const LOG_TILING_QMV_ROWS: &str =
    "qmv weight exceeds the storage binding limit; tiling the dispatch by rows";
const MAX_WORKGROUPS_PER_DIMENSION: u32 = 65_535;

/// Bindings required to record a quantized matrix-vector multiplication dispatch.
#[derive(Debug)]
pub struct QmvRecordBindings<'a> {
    /// Input vector binding `x`.
    pub in_x: &'a dyn Binding,
    /// The quantised projection (`w_q`, scales, biases).
    pub proj: QuantProjBindings<'a>,
    /// Output vector binding `y`.
    pub out_y: &'a dyn Binding,
}

/// Push constants of the `qmv` kernel: the shape of the matrix block being multiplied.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct QmvParams {
    out_features: u32,
    in_features: u32,
}

impl QuantLinear {
    /// Record a GPU quantized matrix-vector multiplication into a `CommandStream` using the active
    /// or resolved [`flm_ops::registry::MatmulPlan`] (`L140.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if a single row exceeds the binding limit, if the
    /// bindings do not hold a whole number of rows, or if dispatch recording fails.
    pub fn record(
        &self,
        cmd: &mut CommandStream,
        kernel: &dyn ComputeKernel,
        bindings: &QmvRecordBindings<'_>,
    ) -> flm_common::Result<()> {
        let plan = flm_ops::registry::active_matmul_plan_or_resolve(cmd.device().caps(), 1);
        self.record_with_plan(cmd, kernel, bindings, plan)
    }

    /// Record a GPU quantized matrix-vector multiplication into a `CommandStream` using an explicit
    /// resolved [`flm_ops::registry::MatmulPlan`] (`L140.A.1`, `L172.C.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `plan` is incompatible, if a single row exceeds the binding limit,
    /// or if dispatch recording fails.
    pub fn record_with_plan(
        &self,
        cmd: &mut CommandStream,
        kernel: &dyn ComputeKernel,
        bindings: &QmvRecordBindings<'_>,
        plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<()> {
        if crate::model::graph_weights::affine_bits::try_record_linear_qmv_affine_bits(
            cmd, self, bindings, plan,
        )? {
            return Ok(());
        }
        if let Some(scheme) =
            crate::model::graph_weights::lookup_kquant_buffer_scheme(bindings.proj.w_q)
        {
            crate::model::graph_weights::quant::affine8::register_affine8_compute_device(
                cmd.device(),
            );
            let kquant_kernel = crate::model::graph_weights::get_or_compile_qmv_kquant_kernel(
                cmd.device().as_ref(),
                flm_common::DType::F32,
                scheme,
            )?;
            flm_ops::registry::record_gpu_matmul_plan_selected(
                flm_ops::registry::MatmulProjectionKind::LmHead,
                1,
                plan,
            );
            return flm_ops::kernels::qmv_kquant::record_qmv_kquant_bindings(
                cmd,
                kquant_kernel.as_ref(),
                (bindings.in_x, bindings.proj.w_q, bindings.out_y, None),
                scheme,
                (self.out_features, self.in_features),
            );
        }
        if let Some(group_size) =
            crate::model::graph_weights::lookup_affine8_buffer_group_size(bindings.proj.w_q)
        {
            crate::model::graph_weights::quant::affine8::register_affine8_compute_device(
                cmd.device(),
            );
            let out_u32 = u32::try_from(self.out_features).map_err(|e| {
                flm_common::Error::Config(format!("{ERR_OUT_FEATURES_OVERFLOW}: {e}"))
            })?;
            let in_u32 = u32::try_from(self.in_features).map_err(|e| {
                flm_common::Error::Config(format!("{ERR_IN_FEATURES_OVERFLOW}: {e}"))
            })?;
            let (affine8_kernel, _) = crate::model::graph_weights::get_or_compile_qmv_affine8_best(
                cmd.device().as_ref(),
                flm_common::DType::F32,
                group_size,
                (out_u32, in_u32),
            )?;
            flm_ops::registry::record_gpu_matmul_plan_selected(
                flm_ops::registry::MatmulProjectionKind::LmHead,
                1,
                plan,
            );
            return self.record_with_selected_kernel(cmd, affine8_kernel.as_ref(), bindings);
        }
        let selected_kernel = flm_ops::registry::select_single_token_kernel_from_plan(
            plan,
            kernel,
            flm_ops::kernels::qgemm::ID_QMV_4BIT,
            flm_ops::registry::MatmulProjectionKind::LmHead,
        )?;
        self.record_with_selected_kernel(cmd, selected_kernel, bindings)
    }

    fn record_with_selected_kernel(
        &self,
        cmd: &mut CommandStream,
        selected_kernel: &dyn ComputeKernel,
        bindings: &QmvRecordBindings<'_>,
    ) -> flm_common::Result<()> {
        let caps = cmd.device().caps();
        let max_range_bytes = caps.max_storage_buffer_range;
        let raw_align =
            crate::model::record::arena::device_storage_offset_alignment(cmd.device().as_ref());
        let align_rows = match usize::try_from(raw_align) {
            Ok(v) if v > 0 => v,
            Ok(_) => 1,
            Err(err) => {
                tracing::debug!(error = %err, "storage offset alignment exceeds usize::MAX");
                1
            }
        };
        let Some(rows_per_block) =
            self.qmv_rows_per_block(max_range_bytes, align_rows, bindings.proj.w_q)?
        else {
            return self.dispatch_qmv(cmd, selected_kernel, bindings, self.out_features);
        };

        let mut start_row = 0;
        while start_row < self.out_features {
            let row_count = rows_per_block.min(self.out_features.saturating_sub(start_row));
            self.record_qmv_block(cmd, selected_kernel, bindings, start_row, row_count)?;
            start_row = start_row.saturating_add(row_count);
        }
        Ok(())
    }

    fn qmv_rows_per_block(
        &self,
        max_range_bytes: u64,
        align_rows: usize,
        w_q: &dyn Binding,
    ) -> flm_common::Result<Option<usize>> {
        let total_bytes = w_q.size_bytes();
        if total_bytes <= max_range_bytes {
            return Ok(None);
        }
        let rows = u64::try_from(self.out_features)
            .map_err(|e| flm_common::Error::Config(format!("{ERR_OUT_FEATURES_OVERFLOW}: {e}")))?;
        if rows == 0 {
            return Err(flm_common::Error::Config(ERR_ZERO_OUT_FEATURES.to_owned()));
        }
        let bytes_per_row = total_bytes.div_euclid(rows);
        let fitting_rows = match usize::try_from(max_range_bytes.div_euclid(bytes_per_row.max(1))) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, "fitting_rows exceeds usize::MAX; clamping to out_features");
                self.out_features
            }
        };
        let blocked = fitting_rows
            .div_euclid(align_rows)
            .saturating_mul(align_rows);
        if blocked == 0 {
            return Err(flm_common::Error::Config(format!(
                "{ERR_ROW_EXCEEDS_BINDING_LIMIT}: one row needs {bytes_per_row} bytes and blocks \
                 are aligned to {align_rows} rows, but the device binds at most {max_range_bytes} bytes"
            )));
        }
        tracing::debug!(
            total_bytes,
            max_range_bytes,
            rows_per_block = blocked,
            out_features = self.out_features,
            "{LOG_TILING_QMV_ROWS}"
        );
        Ok(Some(blocked))
    }

    fn record_qmv_block(
        &self,
        cmd: &mut CommandStream,
        kernel: &dyn ComputeKernel,
        bindings: &QmvRecordBindings<'_>,
        start_row: usize,
        row_count: usize,
    ) -> flm_common::Result<()> {
        let rows = self.out_features;
        let w_q = BindingSlice::rows(bindings.proj.w_q, rows, start_row, row_count).compute()?;
        let out_y = BindingSlice::elements(bindings.out_y, start_row, row_count).compute()?;
        match bindings.proj.sb {
            crate::modules::QuantScaleBiasBindings::PackedBf16x2(psb) => {
                let psb_sub = BindingSlice::rows(psb, rows, start_row, row_count).compute()?;
                let block = QmvRecordBindings {
                    in_x: bindings.in_x,
                    proj: QuantProjBindings::packed_bf16x2(&w_q, &psb_sub),
                    out_y: &out_y,
                };
                self.dispatch_qmv(cmd, kernel, &block, row_count)
            }
            crate::modules::QuantScaleBiasBindings::SeparateF32 { scales, biases } => {
                let s_sub = BindingSlice::rows(scales, rows, start_row, row_count).compute()?;
                let b_sub = BindingSlice::rows(biases, rows, start_row, row_count).compute()?;
                let block = QmvRecordBindings {
                    in_x: bindings.in_x,
                    proj: QuantProjBindings::separate_f32(&w_q, &s_sub, &b_sub),
                    out_y: &out_y,
                };
                self.dispatch_qmv(cmd, kernel, &block, row_count)
            }
            crate::modules::QuantScaleBiasBindings::Mxfp4ScalesE8m0(scales) => {
                let s_sub = BindingSlice::rows(scales, rows, start_row, row_count).compute()?;
                let block = QmvRecordBindings {
                    in_x: bindings.in_x,
                    proj: QuantProjBindings::mxfp4(&w_q, &s_sub),
                    out_y: &out_y,
                };
                self.dispatch_qmv(cmd, kernel, &block, row_count)
            }
            crate::modules::QuantScaleBiasBindings::SlotPool { .. } => {
                Err(flm_common::Error::Config(
                    "SlotPool bindings cannot be row-sliced for dense QMV".to_owned(),
                ))
            }
        }
    }

    fn dispatch_qmv(
        &self,
        cmd: &mut CommandStream,
        kernel: &dyn ComputeKernel,
        bindings: &QmvRecordBindings<'_>,
        out_rows: usize,
    ) -> flm_common::Result<()> {
        let out_feat = u32::try_from(out_rows)
            .map_err(|e| flm_common::Error::Config(format!("{ERR_OUT_FEATURES_OVERFLOW}: {e}")))?;
        let in_feat = u32::try_from(self.in_features)
            .map_err(|e| flm_common::Error::Config(format!("{ERR_IN_FEATURES_OVERFLOW}: {e}")))?;
        let params = QmvParams {
            out_features: out_feat,
            in_features: in_feat,
        };
        if kernel.id() == flm_ops::kernels::qgemm::ID_QMV_4BIT {
            let qgemm_params = flm_ops::kernels::qgemm::QmvParams {
                out_features: out_feat,
                in_features: in_feat,
            };
            return bindings.proj.dispatch_qmv_raw(
                cmd,
                kernel,
                (bindings.in_x, bindings.out_y),
                &qgemm_params,
            );
        }
        let (scales, biases) = bindings.proj.separate_f32_pair().ok_or_else(|| {
            flm_common::Error::Config(
                "non-Affine4 qmv kernel requires SeparateF32 scale/bias bindings".to_owned(),
            )
        })?;
        let grid = if kernel.id() == flm_ops::kernels::affine8::ID_QMV_AFFINE8
            || kernel.id() == flm_ops::kernels::affine8::ID_QMV_AFFINE8_FAST
        {
            crate::model::graph_weights::affine8_qmv_dispatch_for_kernel(kernel, out_feat, in_feat)
        } else if out_feat <= MAX_WORKGROUPS_PER_DIMENSION {
            Dispatch::new(out_feat, 1, 1)
        } else {
            Dispatch::new(
                MAX_WORKGROUPS_PER_DIMENSION,
                out_feat.div_ceil(MAX_WORKGROUPS_PER_DIMENSION),
                1,
            )
        };
        cmd.dispatch_with(
            kernel,
            grid,
            &[
                bindings.in_x,
                bindings.proj.w_q,
                scales,
                biases,
                bindings.out_y,
            ],
            bytemuck::bytes_of(&params),
        )
        .compute()
    }
}

/// Unquantized linear layer ($y = x @ W^T + b$).
#[derive(Debug, Clone)]
pub struct Linear {
    /// Input feature dimension.
    pub in_features: usize,
    /// Output feature dimension.
    pub out_features: usize,
    /// Weight matrix stored in row-major order ($out\_features \times in\_features$).
    pub weight: Vec<f32>,
    /// Optional bias vector ($out\_features$).
    pub bias: Option<Vec<f32>>,
}

impl Linear {
    /// Create a new unquantized `Linear` module.
    ///
    /// # Panics
    /// Panics if `weight.len != out_features * in_features` or bias length does not match `out_features`.
    #[must_use]
    pub fn new(
        in_features: usize,
        out_features: usize,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Self {
        assert_eq!(
            weight.len(),
            out_features * in_features,
            "{ERR_LINEAR_WEIGHT_LEN_MISMATCH}"
        );
        if let Some(ref b) = bias {
            assert_eq!(b.len(), out_features, "{ERR_LINEAR_BIAS_LEN_MISMATCH}");
        }
        Self {
            in_features,
            out_features,
            weight,
            bias,
        }
    }

    /// Create a zero-initialized `Linear` module.
    #[must_use]
    pub fn zeros(in_features: usize, out_features: usize, with_bias: bool) -> Self {
        Self {
            in_features,
            out_features,
            weight: vec![0.0f32; out_features * in_features],
            bias: if with_bias {
                Some(vec![0.0f32; out_features])
            } else {
                None
            },
        }
    }

    /// Compute matrix-vector multiplication on CPU: `out = x @ W^T + bias`.
    ///
    /// # Panics
    /// Panics if `x.len != self.in_features` or `out.len != self.out_features`.
    pub fn forward(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.in_features, "{ERR_INPUT_DIM_MISMATCH}");
        assert_eq!(out.len(), self.out_features, "{ERR_OUTPUT_DIM_MISMATCH}");
        let plan = flm_ops::registry::MatmulPlan::resolve(
            1,
            flm_common::WeightScheme::Affine8 {
                group: QUANT_GROUP_SIZE,
            },
            &flm_ops::device::cpu::CPU_DEVICE_CAPS,
        );
        debug_assert_eq!(plan, flm_ops::registry::MatmulPlan::Mmv);
        if let Some(ref bs) = self.bias {
            assert_eq!(
                bs.len(),
                self.out_features,
                "{ERR_LINEAR_BIAS_LEN_MISMATCH}"
            );
            for ((out_val, w_row), &b) in out
                .iter_mut()
                .zip(self.weight.chunks_exact(self.in_features))
                .zip(bs)
            {
                let dot: f32 = x.iter().zip(w_row).map(|(&a, &b)| a * b).sum();
                *out_val = dot + b;
            }
        } else {
            for (out_val, w_row) in out
                .iter_mut()
                .zip(self.weight.chunks_exact(self.in_features))
            {
                *out_val = x.iter().zip(w_row).map(|(&a, &b)| a * b).sum();
            }
        }
    }
}
