//! Shared GPU binding groups for module recording (`L180.A`).
//!
//! Every quantised projection the decode graph dispatches binds the same operand set,
//! and every `LoRA` delta binds the same factor pair. These types name those groups
//! once, so module binding structs compose them instead of repeating the fields, and
//! so a projection can never be handed half a `LoRA` delta.

use flm_ops::kernels::qgemm::{
    PackedFallbackKind, QmvParams, get_or_compile_packed_qgemv_fallback,
};
use gpu_compute::{Binding, CommandStream, ComputeKernel, Dispatch};

use crate::modules::{
    RecordLoraDeltaArgs, linear::is_cpu_reference_device, lora::LoraDelta, record_lora_delta,
};

const ERR_LORA_BINDINGS_MISSING: &str =
    "LoRA delta is loaded on the module but its device bindings are absent";
const ERR_LORA_MODULE_MISSING: &str =
    "LoRA device bindings are present but the module carries no delta";
const ERR_LORA_SCRATCH_MISSING: &str = "LoRA delta is loaded but no LoRA scratch buffer was bound";
const ERR_SLOT_POOL_ON_DENSE_QMV: &str =
    "SlotPool scale/bias bindings cannot be used with dense single-matrix qmv";
const ERR_AFFINE8_REQUIRES_SEPARATE_F32: &str =
    "Affine8 projection requires SeparateF32 scale/bias bindings";
const ERR_DIM_EXCEEDS_U16: &str = "dimension exceeds u16::MAX";
const ERR_IN_FEATURES_CONV: &str = "in_features";
const ERR_LORA_RANK_OVERFLOW: &str = "LoRA rank overflow";
const ERR_EPILOGUE_PLAN: &str = "qmv_lora_epilogue requires MatmulPlan::Mmv, got";
const MAX_GRID_DIM_X: u32 = 65_535;
const FALLBACK_DIM_F32: f32 = 1.0;
const BYTES_PER_WORD_U64: u64 = 4;
const NIBBLES_PER_WORD_U64: u64 = 8;
const DEFAULT_GROUP_SIZE_U32: u32 = 64;

/// Extension trait mapping backend/device errors into [`flm_common::Error::Compute`].
pub(crate) trait ComputeResultExt<T> {
    /// Convert the error into [`flm_common::Error::Compute`].
    fn compute(self) -> flm_common::Result<T>;
}

impl<T, E: std::fmt::Display> ComputeResultExt<T> for Result<T, E> {
    #[inline]
    fn compute(self) -> flm_common::Result<T> {
        self.map_err(|err| flm_common::Error::Compute(err.to_string()))
    }
}

/// Convert a dimension (`usize`) losslessly to [`f32`], rejecting values above [`u16::MAX`].
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if `dim` does not fit in [`u16`].
pub fn dim_to_f32(dim: usize) -> flm_common::Result<f32> {
    u16::try_from(dim)
        .map(f32::from)
        .map_err(|err| flm_common::Error::Config(format!("{ERR_DIM_EXCEEDS_U16} ({dim}): {err}")))
}

/// Convert a dimension (`usize`) losslessly to [`f32`], returning `1.0` if out of `u16` range.
#[must_use]
pub fn dim_to_f32_checked(dim: usize) -> f32 {
    match dim_to_f32(dim) {
        Ok(val) => val,
        Err(err) => {
            tracing::debug!(dim, error = %err, "{ERR_DIM_EXCEEDS_U16}");
            FALLBACK_DIM_F32
        }
    }
}

/// Computes the byte size for [`crate::model::record::ScratchRegion::RouterLogits`]
/// (`num_experts * sizeof(f32)` aligned up to `min_storage_buffer_offset_alignment`, `L169.C.1`).
#[must_use]
pub const fn router_logits_aligned_bytes(num_experts: usize, min_alignment: usize) -> usize {
    let raw_bytes = num_experts.saturating_mul(size_of::<f32>());
    let align = if min_alignment == 0 { 1 } else { min_alignment };
    raw_bytes.div_ceil(align).saturating_mul(align)
}

/// Borrowed group scale and bias bindings for an affine-quantized or `SlotPool` projection (`L180.A`).
#[derive(Debug, Clone, Copy)]
pub enum QuantScaleBiasBindings<'a> {
    /// Single-source lossless `bf16x2` `(scale, bias)` `u32` buffer (`scale` in low 16 bits, `bias` in high 16 bits).
    PackedBf16x2(&'a dyn Binding),
    /// Separate `f32` per-group scale and bias buffers (`Affine8`, `Kquant`, `CpuDevice`, or explicit `f32` test bindings).
    SeparateF32 {
        /// Per-group dequantisation scales.
        scales: &'a dyn Binding,
        /// Per-group dequantisation biases.
        biases: &'a dyn Binding,
    },
    /// Windowed `SlotPool` MoE layout (`w_q` is the arena containing interleaved `bf16` scales/biases).
    SlotPool {
        /// Slot pool arena buffer.
        arena: &'a dyn Binding,
        /// Slot pool indirection buffer.
        indirection: &'a dyn Binding,
    },
    /// Compact `4.25 bpw` OCP `MXFP4` 4-byte-aligned `E8M0` shared exponent scale words (`u32`).
    Mxfp4ScalesE8m0(&'a dyn Binding),
}

/// Operands of one affine-quantised projection: packed weights and strongly-typed scale/bias bindings (`L180.A`).
#[derive(Debug, Clone, Copy)]
pub struct QuantProjBindings<'a> {
    /// Packed weight matrix (`4-bit` nibbles or lossless `8-bit` `Affine8` bytes).
    pub w_q: &'a dyn Binding,
    /// Strongly-typed group scale and bias bindings.
    pub sb: QuantScaleBiasBindings<'a>,
}

/// Stack-allocated binding vector (`5` or `6` bindings for `gather_qmv`; `6` or `7` for `swiglu_down_proj`).
#[derive(Debug, Clone, Copy)]
pub enum MoeOperandBindings<'a> {
    /// `5`-binding `packed_sb` `gather_qmv` operand array.
    Five([&'a dyn Binding; 5]),
    /// `6`-binding operand array (`SeparateF32` `gather_qmv` or `packed_sb` `swiglu_down_proj`).
    Six([&'a dyn Binding; 6]),
    /// `7`-binding `SeparateF32` `swiglu_down_proj` operand array.
    Seven([&'a dyn Binding; 7]),
}

impl<'a> MoeOperandBindings<'a> {
    /// View the operand bindings as a slice.
    #[must_use]
    pub const fn as_slice(&self) -> &[&'a dyn Binding] {
        match self {
            Self::Five(arr) => arr,
            Self::Six(arr) => arr,
            Self::Seven(arr) => arr,
        }
    }
}

pub(crate) fn infer_affine4_group_size_u32(w_q: &dyn Binding, packed_sb: &dyn Binding) -> u32 {
    let words = w_q.size_bytes().div_euclid(BYTES_PER_WORD_U64);
    let groups = packed_sb.size_bytes().div_euclid(BYTES_PER_WORD_U64);
    if groups == 0 || words == 0 || !words.is_multiple_of(groups) {
        return DEFAULT_GROUP_SIZE_U32;
    }
    let gs_u64 = words
        .div_euclid(groups)
        .saturating_mul(NIBBLES_PER_WORD_U64);
    u32::try_from(gs_u64).unwrap_or(DEFAULT_GROUP_SIZE_U32)
}

pub(crate) fn infer_slot_pool_group_size_u32(
    out_features: u32,
    in_features: u32,
    scales_offset_bytes: u32,
    biases_offset_bytes: u32,
) -> u32 {
    const BF16_BYTE_STRIDE: u32 = 2;
    let sb_span_bytes = biases_offset_bytes.saturating_sub(scales_offset_bytes);
    let out_clean = out_features & flm_ops::kernels::qgemm::QMV_OUT_FEATURES_MASK;
    if sb_span_bytes == 0 || out_clean == 0 || in_features == 0 {
        return DEFAULT_GROUP_SIZE_U32;
    }
    let groups_per_row = sb_span_bytes
        .div_euclid(BF16_BYTE_STRIDE)
        .div_euclid(out_clean);
    if groups_per_row == 0 {
        DEFAULT_GROUP_SIZE_U32
    } else {
        in_features.div_euclid(groups_per_row).max(1)
    }
}

pub(crate) fn kernel_activation_dtype(kernel: &dyn ComputeKernel) -> flm_common::DType {
    match kernel.bindings().first().and_then(|b| b.ty.as_ref()) {
        Some(gpu_compute::reflect::ReflectedType::Array { stride: 2, .. }) => {
            flm_common::DType::F16
        }
        _ => flm_common::DType::F32,
    }
}

impl<'a> QuantProjBindings<'a> {
    /// Construct bindings from `(w_q, packed_sb)` (`bf16x2` single-source `Affine4`).
    #[must_use]
    pub const fn packed_bf16x2(w_q: &'a dyn Binding, packed_sb: &'a dyn Binding) -> Self {
        Self {
            w_q,
            sb: QuantScaleBiasBindings::PackedBf16x2(packed_sb),
        }
    }

    /// Construct bindings from separate `f32` `(w_q, scales, biases)`.
    #[must_use]
    pub const fn separate_f32(
        w_q: &'a dyn Binding,
        scales: &'a dyn Binding,
        biases: &'a dyn Binding,
    ) -> Self {
        Self {
            w_q,
            sb: QuantScaleBiasBindings::SeparateF32 { scales, biases },
        }
    }

    /// Construct bindings for a windowed `SlotPool` MoE arena.
    #[must_use]
    pub const fn slot_pool(arena: &'a dyn Binding, indirection: &'a dyn Binding) -> Self {
        Self {
            w_q: arena,
            sb: QuantScaleBiasBindings::SlotPool { arena, indirection },
        }
    }

    /// Construct bindings for compact `4.25 bpw` OCP `MXFP4` (`w_q`, packed `E8M0` scales).
    #[must_use]
    pub const fn mxfp4(w_q: &'a dyn Binding, scales_e8m0: &'a dyn Binding) -> Self {
        Self {
            w_q,
            sb: QuantScaleBiasBindings::Mxfp4ScalesE8m0(scales_e8m0),
        }
    }

    /// Returns `Some(packed_sb)` when backed by single-source `bf16x2` `packed_sb`.
    #[must_use]
    pub const fn packed_sb(self) -> Option<&'a dyn Binding> {
        match self.sb {
            QuantScaleBiasBindings::PackedBf16x2(psb) => Some(psb),
            QuantScaleBiasBindings::SeparateF32 { .. }
            | QuantScaleBiasBindings::SlotPool { .. }
            | QuantScaleBiasBindings::Mxfp4ScalesE8m0(_) => None,
        }
    }

    /// Returns `Some(scales_e8m0)` when backed by compact `MXFP4` `E8M0` scales.
    #[must_use]
    pub const fn mxfp4_scales_e8m0(self) -> Option<&'a dyn Binding> {
        match self.sb {
            QuantScaleBiasBindings::Mxfp4ScalesE8m0(scales) => Some(scales),
            QuantScaleBiasBindings::PackedBf16x2(_)
            | QuantScaleBiasBindings::SeparateF32 { .. }
            | QuantScaleBiasBindings::SlotPool { .. } => None,
        }
    }

    /// Returns `Some((scales, biases))` when backed by separate `f32` scale/bias bindings.
    #[must_use]
    pub const fn separate_f32_pair(self) -> Option<(&'a dyn Binding, &'a dyn Binding)> {
        match self.sb {
            QuantScaleBiasBindings::SeparateF32 { scales, biases } => Some((scales, biases)),
            QuantScaleBiasBindings::PackedBf16x2(_)
            | QuantScaleBiasBindings::SlotPool { .. }
            | QuantScaleBiasBindings::Mxfp4ScalesE8m0(_) => None,
        }
    }

    /// Binding list of the `gather_qmv` kernels (`5` bindings on GPU `packed_sb`/`SlotPool`/`Mxfp4`, `6` on `SeparateF32`/`CpuDevice`).
    #[must_use]
    pub fn gather_qmv_operands_for_device(
        self,
        is_cpu: bool,
        input: &'a dyn Binding,
        expert_indices: &'a dyn Binding,
        output: &'a dyn Binding,
    ) -> MoeOperandBindings<'a> {
        match self.sb {
            QuantScaleBiasBindings::PackedBf16x2(packed_sb) => {
                MoeOperandBindings::Five([input, expert_indices, self.w_q, packed_sb, output])
            }
            QuantScaleBiasBindings::Mxfp4ScalesE8m0(scales_e8m0) => {
                MoeOperandBindings::Five([input, expert_indices, self.w_q, scales_e8m0, output])
            }
            QuantScaleBiasBindings::SeparateF32 { scales, biases } => {
                MoeOperandBindings::Six([input, expert_indices, self.w_q, scales, biases, output])
            }
            QuantScaleBiasBindings::SlotPool { arena, indirection } => {
                if is_cpu {
                    MoeOperandBindings::Six([
                        input,
                        expert_indices,
                        self.w_q,
                        indirection,
                        arena,
                        output,
                    ])
                } else {
                    MoeOperandBindings::Five([input, expert_indices, self.w_q, arena, output])
                }
            }
        }
    }

    /// Binding list of the `swiglu_down_proj` kernels (`6` bindings on GPU `packed_sb`/`SlotPool`/`Mxfp4`, `7` on `SeparateF32`/`CpuDevice`).
    #[must_use]
    pub fn swiglu_down_proj_operands_for_device(
        self,
        is_cpu: bool,
        gate: &'a dyn Binding,
        up: &'a dyn Binding,
        expert_indices: &'a dyn Binding,
        output: &'a dyn Binding,
    ) -> MoeOperandBindings<'a> {
        match self.sb {
            QuantScaleBiasBindings::PackedBf16x2(packed_sb) => {
                MoeOperandBindings::Six([gate, up, expert_indices, self.w_q, packed_sb, output])
            }
            QuantScaleBiasBindings::Mxfp4ScalesE8m0(scales_e8m0) => {
                MoeOperandBindings::Six([gate, up, expert_indices, self.w_q, scales_e8m0, output])
            }
            QuantScaleBiasBindings::SeparateF32 { scales, biases } => MoeOperandBindings::Seven([
                gate,
                up,
                expert_indices,
                self.w_q,
                scales,
                biases,
                output,
            ]),
            QuantScaleBiasBindings::SlotPool { arena, indirection } => {
                if is_cpu {
                    MoeOperandBindings::Seven([
                        gate,
                        up,
                        expert_indices,
                        self.w_q,
                        indirection,
                        arena,
                        output,
                    ])
                } else {
                    MoeOperandBindings::Six([gate, up, expert_indices, self.w_q, arena, output])
                }
            }
        }
    }

    /// Dispatch a single-matrix `qmv` (`[input, w_q, packed_sb, output]` or `[input, w_q, scales, biases, output]`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if kernel compilation or dispatch recording fails.
    pub fn dispatch_qmv_raw(
        self,
        cmd: &mut CommandStream,
        selected_qmv: &dyn ComputeKernel,
        (input, output): (&'a dyn Binding, &'a dyn Binding),
        params: &QmvParams,
    ) -> flm_common::Result<()> {
        let out_feat = params.out_features & flm_ops::kernels::qgemm::QMV_OUT_FEATURES_MASK;
        if crate::modules::qmv_fast::try_record_qmv_fast(
            cmd,
            selected_qmv,
            self,
            (input, output),
            (params.out_features, params.in_features),
        )? {
            return Ok(());
        }
        match self.sb {
            QuantScaleBiasBindings::PackedBf16x2(packed_sb) => {
                let gs = infer_affine4_group_size_u32(self.w_q, packed_sb);
                let dtype = kernel_activation_dtype(selected_qmv);
                let fb = get_or_compile_packed_qgemv_fallback(
                    cmd.device(),
                    dtype,
                    gs,
                    PackedFallbackKind::Qmv,
                )?;
                cmd.dispatch_with(
                    fb.as_ref(),
                    flm_ops::kernels::qgemm::qmv_4bit_dispatch(fb.as_ref(), out_feat),
                    &[input, self.w_q, packed_sb, output],
                    bytemuck::bytes_of(params),
                )
                .compute()
            }
            QuantScaleBiasBindings::SeparateF32 { scales, biases } => {
                if selected_qmv.id() == flm_ops::kernels::qgemm::ID_QMV_4BIT
                    && crate::model::graph_weights::affine_bits::try_record_qmv_affine_bits_raw(
                        cmd,
                        self.w_q,
                        (input, scales, biases, output),
                        (params.out_features, params.in_features),
                    )?
                {
                    return Ok(());
                }
                let is_cpu = is_cpu_reference_device(cmd.device().as_ref());
                if !is_cpu && selected_qmv.id() == flm_ops::kernels::qgemm::ID_QMV_4BIT {
                    if let Some(scheme) =
                        crate::model::graph_weights::lookup_kquant_buffer_scheme(self.w_q)
                    {
                        if (params.out_features & flm_ops::kernels::qgemm::QMV_ACCUMULATE_OUT_FLAG)
                            != 0
                        {
                            return Err(flm_common::Error::Config(
                                "Kquant qmv kernel does not support QMV_ACCUMULATE_OUT_FLAG"
                                    .to_owned(),
                            ));
                        }
                        crate::model::graph_weights::quant::affine8::register_affine8_compute_device(
                            cmd.device(),
                        );
                        let kq_qmv = crate::model::graph_weights::get_or_compile_qmv_kquant_kernel(
                            cmd.device().as_ref(),
                            kernel_activation_dtype(selected_qmv),
                            scheme,
                        )?;
                        let out_usize = usize::try_from(out_feat).map_err(|e| {
                            flm_common::Error::InvalidShape(format!("out_features overflow: {e}"))
                        })?;
                        let in_usize = usize::try_from(params.in_features).map_err(|e| {
                            flm_common::Error::InvalidShape(format!("in_features overflow: {e}"))
                        })?;
                        return flm_ops::kernels::qmv_kquant::record_qmv_kquant_bindings(
                            cmd,
                            kq_qmv.as_ref(),
                            (input, self.w_q, output, None),
                            scheme,
                            (out_usize, in_usize),
                        );
                    }
                    if let Some(group_size) =
                        crate::model::graph_weights::lookup_affine8_buffer_group_size(self.w_q)
                    {
                        if (params.out_features & flm_ops::kernels::qgemm::QMV_ACCUMULATE_OUT_FLAG)
                            != 0
                        {
                            return Err(flm_common::Error::Config(
                                "Affine8 qmv kernel does not support QMV_ACCUMULATE_OUT_FLAG"
                                    .to_owned(),
                            ));
                        }
                        crate::model::graph_weights::quant::affine8::register_affine8_compute_device(
                            cmd.device(),
                        );
                        let (a8_qmv, grid) =
                            crate::model::graph_weights::get_or_compile_qmv_affine8_best(
                                cmd.device().as_ref(),
                                kernel_activation_dtype(selected_qmv),
                                group_size,
                                (out_feat, params.in_features),
                            )?;
                        return cmd
                            .dispatch_with(
                                a8_qmv.as_ref(),
                                grid,
                                &[input, self.w_q, scales, biases, output],
                                bytemuck::bytes_of(params),
                            )
                            .compute();
                    }
                }
                cmd.dispatch_with(
                    selected_qmv,
                    flm_ops::kernels::qgemm::qmv_4bit_dispatch(selected_qmv, out_feat),
                    &[input, self.w_q, scales, biases, output],
                    bytemuck::bytes_of(params),
                )
                .compute()
            }
            QuantScaleBiasBindings::Mxfp4ScalesE8m0(scales_e8m0) => {
                if (params.out_features & flm_ops::kernels::qgemm::QMV_ACCUMULATE_OUT_FLAG) != 0 {
                    return Err(flm_common::Error::Config(
                        "MXFP4 qmv kernel does not support QMV_ACCUMULATE_OUT_FLAG".to_owned(),
                    ));
                }
                let k =
                    flm_ops::kernels::mxfp4_fp8::compile_qmv_mxfp4_kernel(cmd.device().as_ref())?;
                let mx_params = flm_ops::kernels::mxfp4_fp8::Mxfp4Fp8Params {
                    in_dim: params.in_features,
                    out_dim: out_feat,
                    group_size: u32::try_from(flm_quant::MXFP4_GROUP_SIZE).map_err(|e| {
                        flm_common::Error::Config(format!("MXFP4 group_size overflow: {e}"))
                    })?,
                    pad: 0,
                };
                cmd.dispatch_with(
                    k.as_ref(),
                    Dispatch::x(out_feat),
                    &[self.w_q, scales_e8m0, input, output],
                    bytemuck::bytes_of(&mx_params),
                )
                .compute()
            }
            QuantScaleBiasBindings::SlotPool { .. } => Err(flm_common::Error::Config(
                ERR_SLOT_POOL_ON_DENSE_QMV.to_owned(),
            )),
        }
    }

    /// Dispatch `gather_qmv_4bit` (`5` bindings on GPU `PackedBf16x2`/`SlotPool`, `6` on `SeparateF32`/`CpuDevice`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if fallback compilation or dispatch recording fails.
    pub fn dispatch_gather_qmv_raw(
        self,
        cmd: &mut CommandStream,
        selected_gather: &dyn ComputeKernel,
        (input, expert_indices, output): (&'a dyn Binding, &'a dyn Binding, &'a dyn Binding),
        params: &flm_ops::kernels::qgemm::GatherQmvParams,
    ) -> flm_common::Result<()> {
        let is_cpu = is_cpu_reference_device(cmd.device().as_ref());
        let ops = self.gather_qmv_operands_for_device(is_cpu, input, expert_indices, output);
        let fb_arc;
        let eff_kernel: &dyn ComputeKernel = if !is_cpu && ops.as_slice().len() == 5 {
            let gs = match self.sb {
                QuantScaleBiasBindings::PackedBf16x2(packed_sb) => {
                    infer_affine4_group_size_u32(self.w_q, packed_sb)
                }
                QuantScaleBiasBindings::SlotPool { .. } => infer_slot_pool_group_size_u32(
                    params.out_features,
                    params.in_features,
                    params.proj_s_offset_bytes,
                    params.proj_b_offset_bytes,
                ),
                QuantScaleBiasBindings::SeparateF32 { .. }
                | QuantScaleBiasBindings::Mxfp4ScalesE8m0(_) => DEFAULT_GROUP_SIZE_U32,
            };
            let dtype = kernel_activation_dtype(selected_gather);
            fb_arc = get_or_compile_packed_qgemv_fallback(
                cmd.device(),
                dtype,
                gs,
                PackedFallbackKind::GatherQmv,
            )?;
            fb_arc.as_ref()
        } else {
            selected_gather
        };
        cmd.dispatch_with(
            eff_kernel,
            Dispatch::new(params.out_features, params.top_k, 1),
            ops.as_slice(),
            bytemuck::bytes_of(params),
        )
        .compute()
    }

    /// Dispatch `swiglu_down_proj` (`6` bindings on GPU `PackedBf16x2`/`SlotPool`, `7` on `SeparateF32`/`CpuDevice`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if fallback compilation or dispatch recording fails.
    pub fn dispatch_swiglu_down_proj_raw(
        self,
        cmd: &mut CommandStream,
        selected_down: &dyn ComputeKernel,
        (gate, up, expert_indices, output): (
            &'a dyn Binding,
            &'a dyn Binding,
            &'a dyn Binding,
            &'a dyn Binding,
        ),
        slots_y: u32,
        params: &flm_ops::kernels::qgemm::SwigluDownProjParams,
    ) -> flm_common::Result<()> {
        let is_cpu = is_cpu_reference_device(cmd.device().as_ref());
        let ops =
            self.swiglu_down_proj_operands_for_device(is_cpu, gate, up, expert_indices, output);
        let fb_arc;
        let eff_kernel: &dyn ComputeKernel = if !is_cpu && ops.as_slice().len() == 6 {
            let gs = match self.sb {
                QuantScaleBiasBindings::PackedBf16x2(packed_sb) => {
                    infer_affine4_group_size_u32(self.w_q, packed_sb)
                }
                QuantScaleBiasBindings::SlotPool { .. } => infer_slot_pool_group_size_u32(
                    params.out_features,
                    params.in_features,
                    params.proj_s_offset_bytes,
                    params.proj_b_offset_bytes,
                ),
                QuantScaleBiasBindings::SeparateF32 { .. }
                | QuantScaleBiasBindings::Mxfp4ScalesE8m0(_) => DEFAULT_GROUP_SIZE_U32,
            };
            let dtype = kernel_activation_dtype(selected_down);
            fb_arc = get_or_compile_packed_qgemv_fallback(
                cmd.device(),
                dtype,
                gs,
                PackedFallbackKind::SwigluDownProj,
            )?;
            fb_arc.as_ref()
        } else {
            selected_down
        };
        let wgs_x = flm_ops::kernels::qgemm::swiglu_down_proj_workgroups_x(
            eff_kernel.workgroup_size()[0],
            params.out_features,
            params.in_features,
        );
        cmd.dispatch_with(
            eff_kernel,
            Dispatch::new(wgs_x, slots_y, 1),
            ops.as_slice(),
            bytemuck::bytes_of(params),
        )
        .compute()
    }
}

/// Low-rank delta for one projection: both factor matrices, never one without the other.
#[derive(Debug, Clone, Copy)]
pub struct LoraBindings<'a> {
    /// Down-projection factor $A$ (`rank × in_features`).
    pub a: &'a dyn Binding,
    /// Up-projection factor $B$ (`out_features × rank`).
    pub b: &'a dyn Binding,
}

/// A quantised projection together with its optional `LoRA` delta.
#[derive(Debug, Clone, Copy)]
pub struct ProjBindings<'a> {
    /// The quantised base projection.
    pub quant: QuantProjBindings<'a>,
    /// The `LoRA` delta applied on top of the base projection, if any is loaded.
    pub lora: Option<LoraBindings<'a>>,
}

impl<'a> ProjBindings<'a> {
    /// A projection without a `LoRA` delta.
    #[must_use]
    pub const fn base(quant: QuantProjBindings<'a>) -> Self {
        Self { quant, lora: None }
    }
}

/// One quantised projection dispatch with its optional `LoRA` delta (`output = W · input + LoRA`).
#[derive(Debug, Clone, Copy)]
pub struct ProjDispatch<'a> {
    /// Device bindings for the quantised base weights and optional `LoRA` factors.
    pub proj: ProjBindings<'a>,
    /// Module-side `LoRA` delta metadata (rank and scale), if loaded.
    pub lora: Option<&'a LoraDelta>,
    /// Input activation buffer (`in_features`).
    pub input: &'a dyn Binding,
    /// Output activation buffer (`out_features`).
    pub output: &'a dyn Binding,
    /// Input feature dimension.
    pub in_features: u32,
    /// Output feature dimension.
    pub out_features: u32,
}

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static BYPASS_RECORD_QMV_PLAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Gate R test hook for [`ProjDispatch::record_qmv`] route coverage verification (`L140.A.1`).
pub fn with_bypass_record_qmv_plan<R>(bypass: bool, f: impl FnOnce() -> R) -> R {
    struct BypassGuard(bool);
    impl Drop for BypassGuard {
        fn drop(&mut self) {
            BYPASS_RECORD_QMV_PLAN.with(|cell| cell.set(self.0));
        }
    }
    let prev = BYPASS_RECORD_QMV_PLAN.with(|cell| {
        let old = cell.get();
        cell.set(bypass);
        old
    });
    let _guard = BypassGuard(prev);
    f()
}

/// Returns whether the Gate R test hook to bypass [`flm_ops::registry::MatmulPlan`] is active (`L140.A.1`).
#[must_use]
pub fn is_bypass_record_qmv_plan() -> bool {
    BYPASS_RECORD_QMV_PLAN.with(std::cell::Cell::get)
}

impl ProjDispatch<'_> {
    /// Record the base quantized GEMV (`qmv_4bit` or lossless `qmv_affine8`) of this projection (`L140.A.1`, `L172.C.1`, `L180.A`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if `plan` is incompatible or dispatch recording fails.
    pub fn record_qmv(
        &self,
        cmd: &mut CommandStream,
        qmv: &dyn ComputeKernel,
        plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<()> {
        if crate::model::graph_weights::affine_bits::try_record_proj_qmv_affine_bits(
            cmd,
            self,
            plan,
            !BYPASS_RECORD_QMV_PLAN.with(std::cell::Cell::get),
        )? {
            return Ok(());
        }
        if let Some(scheme) =
            crate::model::graph_weights::lookup_kquant_buffer_scheme(self.proj.quant.w_q)
        {
            if (self.out_features & flm_ops::kernels::qgemm::QMV_ACCUMULATE_OUT_FLAG) != 0 {
                return Err(flm_common::Error::Config(
                    "Kquant qmv kernel does not support QMV_ACCUMULATE_OUT_FLAG".to_owned(),
                ));
            }
            crate::model::graph_weights::quant::affine8::register_affine8_compute_device(
                cmd.device(),
            );
            let kquant_qmv = crate::model::graph_weights::get_or_compile_qmv_kquant_kernel(
                cmd.device().as_ref(),
                flm_common::DType::F32,
                scheme,
            )?;
            if !BYPASS_RECORD_QMV_PLAN.with(std::cell::Cell::get) {
                flm_ops::registry::record_gpu_matmul_plan_selected(
                    flm_ops::registry::active_matmul_projection_kind(),
                    1,
                    plan,
                );
            }
            let out_usize = usize::try_from(self.out_features).map_err(|e| {
                flm_common::Error::InvalidShape(format!("out_features overflow: {e}"))
            })?;
            let in_usize = usize::try_from(self.in_features).map_err(|e| {
                flm_common::Error::InvalidShape(format!("in_features overflow: {e}"))
            })?;
            return flm_ops::kernels::qmv_kquant::record_qmv_kquant_bindings(
                cmd,
                kquant_qmv.as_ref(),
                (self.input, self.proj.quant.w_q, self.output, None),
                scheme,
                (out_usize, in_usize),
            );
        }
        if let Some(group_size) =
            crate::model::graph_weights::lookup_affine8_buffer_group_size(self.proj.quant.w_q)
        {
            if (self.out_features & flm_ops::kernels::qgemm::QMV_ACCUMULATE_OUT_FLAG) != 0 {
                return Err(flm_common::Error::Config(
                    "Affine8 qmv kernel does not support QMV_ACCUMULATE_OUT_FLAG".to_owned(),
                ));
            }
            let (scales, biases) = self.proj.quant.separate_f32_pair().ok_or_else(|| {
                flm_common::Error::Config(ERR_AFFINE8_REQUIRES_SEPARATE_F32.to_owned())
            })?;
            crate::model::graph_weights::quant::affine8::register_affine8_compute_device(
                cmd.device(),
            );
            let (affine8_qmv, grid) = crate::model::graph_weights::get_or_compile_qmv_affine8_best(
                cmd.device().as_ref(),
                flm_common::DType::F32,
                group_size,
                (self.out_features, self.in_features),
            )?;
            if !BYPASS_RECORD_QMV_PLAN.with(std::cell::Cell::get) {
                flm_ops::registry::record_gpu_matmul_plan_selected(
                    flm_ops::registry::active_matmul_projection_kind(),
                    1,
                    plan,
                );
            }
            let params = QmvParams {
                out_features: self.out_features,
                in_features: self.in_features,
            };
            return cmd
                .dispatch_with(
                    affine8_qmv.as_ref(),
                    grid,
                    &[self.input, self.proj.quant.w_q, scales, biases, self.output],
                    bytemuck::bytes_of(&params),
                )
                .compute();
        }
        let selected_qmv = if BYPASS_RECORD_QMV_PLAN.with(std::cell::Cell::get)
            || (plan != flm_ops::registry::MatmulPlan::Mmv
                && flm_ops::registry::active_matmul_projection_kind()
                    == flm_ops::registry::MatmulProjectionKind::Attention)
        {
            qmv
        } else {
            flm_ops::registry::select_single_token_kernel_from_plan(
                plan,
                qmv,
                flm_ops::kernels::qgemm::ID_QMV_4BIT,
                flm_ops::registry::active_matmul_projection_kind(),
            )?
        };
        let params = QmvParams {
            out_features: self.out_features,
            in_features: self.in_features,
        };
        self.proj
            .quant
            .dispatch_qmv_raw(cmd, selected_qmv, (self.input, self.output), &params)
    }

    /// Record a fused `RMSNorm + QMV` (`rmsnorm_qmv`) prologue and 4-bit projection (`M = 1`),
    /// followed by a compute barrier.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `plan` is incompatible or dispatch recording fails.
    pub fn record_rmsnorm_qmv(
        &self,
        cmd: &mut CommandStream,
        rmsnorm_qmv: &dyn ComputeKernel,
        norm_weight: &dyn Binding,
        eps: f32,
    ) -> flm_common::Result<()> {
        let plan = flm_ops::registry::active_matmul_plan_or_resolve(cmd.device().caps(), 1);
        let selected = if BYPASS_RECORD_QMV_PLAN.with(std::cell::Cell::get)
            || (plan != flm_ops::registry::MatmulPlan::Mmv
                && flm_ops::registry::active_matmul_projection_kind()
                    == flm_ops::registry::MatmulProjectionKind::Attention)
        {
            rmsnorm_qmv
        } else {
            flm_ops::registry::select_single_token_kernel_from_plan(
                plan,
                rmsnorm_qmv,
                flm_ops::kernels::qgemm::ID_RMSNORM_QMV,
                flm_ops::registry::active_matmul_projection_kind(),
            )?
        };
        if crate::modules::qmv_fast::try_record_rmsnorm_qmv_fast(
            cmd,
            selected,
            self.proj.quant,
            (self.input, norm_weight, self.output),
            (self.out_features, self.in_features),
            eps,
        )? {
            return cmd.barrier_compute().compute();
        }
        let params = flm_ops::kernels::qgemm::RmsnormQmvParams {
            out_features: self.out_features,
            in_features: self.in_features,
            eps,
        };
        match self.proj.quant.sb {
            QuantScaleBiasBindings::PackedBf16x2(packed_sb) => {
                let gs = infer_affine4_group_size_u32(self.proj.quant.w_q, packed_sb);
                let dtype = kernel_activation_dtype(selected);
                let fb = get_or_compile_packed_qgemv_fallback(
                    cmd.device(),
                    dtype,
                    gs,
                    PackedFallbackKind::RmsnormQmv,
                )?;
                cmd.dispatch_with(
                    fb.as_ref(),
                    flm_ops::kernels::qgemm::rmsnorm_qmv_dispatch(fb.as_ref(), self.out_features),
                    &[
                        self.input,
                        norm_weight,
                        self.proj.quant.w_q,
                        packed_sb,
                        self.output,
                    ],
                    bytemuck::bytes_of(&params),
                )
                .compute()?;
            }
            QuantScaleBiasBindings::SeparateF32 { scales, biases } => {
                cmd.dispatch_with(
                    selected,
                    flm_ops::kernels::qgemm::rmsnorm_qmv_dispatch(selected, self.out_features),
                    &[
                        self.input,
                        norm_weight,
                        self.proj.quant.w_q,
                        scales,
                        biases,
                        self.output,
                    ],
                    bytemuck::bytes_of(&params),
                )
                .compute()?;
            }
            QuantScaleBiasBindings::SlotPool { .. }
            | QuantScaleBiasBindings::Mxfp4ScalesE8m0(_) => {
                return Err(flm_common::Error::Config(
                    ERR_SLOT_POOL_ON_DENSE_QMV.to_owned(),
                ));
            }
        }
        cmd.barrier_compute().compute()
    }

    /// Record a `quantize_q8_1` activation quantization pass for `in_x` into `out_q8`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording fails.
    pub fn record_quantize_q8_1_prologue(
        &self,
        cmd: &mut CommandStream,
        quantize_kernel: &dyn ComputeKernel,
        in_x: &gpu_compute::TypedBuffer<f32>,
        out_q8: &gpu_compute::TypedBuffer<u32>,
    ) -> flm_common::Result<()> {
        let num_elements = usize::try_from(self.in_features)
            .map_err(|e| flm_common::Error::Config(format!("{ERR_IN_FEATURES_CONV}: {e}")))?;
        flm_ops::kernels::record_quantize_q8_1(cmd, quantize_kernel, in_x, out_q8, num_elements)
    }

    /// Record the 2-step `LoRA` delta (`gemv_lora_a` + `gemv_lora_b_add`) when active.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if module-side and device-side `LoRA` disagree or if
    /// `lora_scratch` is missing, or [`flm_common::Error::Compute`] if dispatch fails.
    pub fn record_lora(
        &self,
        cmd: &mut CommandStream,
        kernel_a: &dyn ComputeKernel,
        kernel_b_add: &dyn ComputeKernel,
        lora_scratch: Option<&dyn Binding>,
    ) -> flm_common::Result<()> {
        let (delta, factors) = match (self.lora, self.proj.lora) {
            (None, None) => return Ok(()),
            (Some(delta), Some(factors)) => (delta, factors),
            (Some(_), None) => {
                return Err(flm_common::Error::Config(
                    ERR_LORA_BINDINGS_MISSING.to_owned(),
                ));
            }
            (None, Some(_)) => {
                return Err(flm_common::Error::Config(
                    ERR_LORA_MODULE_MISSING.to_owned(),
                ));
            }
        };
        let lora_scratch = lora_scratch
            .ok_or_else(|| flm_common::Error::Config(ERR_LORA_SCRATCH_MISSING.to_owned()))?;
        let rank = u32::try_from(delta.rank)
            .map_err(|err| flm_common::Error::Config(format!("{ERR_LORA_RANK_OVERFLOW}: {err}")))?;
        record_lora_delta(
            cmd,
            &RecordLoraDeltaArgs {
                kernel_a,
                kernel_b_add,
                in_x: self.input,
                lora_a: factors.a,
                lora_b: factors.b,
                lora_scratch,
                out_y: self.output,
                in_features: self.in_features,
                out_features: self.out_features,
                rank,
                scale: delta.scale,
            },
        )
    }
}

mod fused_lora;
pub use fused_lora::FusedLoraProjKernels;
