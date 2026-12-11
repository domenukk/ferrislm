//! GPU command recording for [`KdaAttention`] decode and batched prefill execution.

mod batch_gpu;
mod batch_gpu_weights;
mod non_aliased_in_proj;
mod prefill;
#[cfg(test)]
mod tests;

pub use batch_gpu::KdaBatchGpuKeepAlive;
use flm_ops::{
    kernels::{
        CONV_WORKGROUP_SIZE,
        conv::ConvParams,
        kda::{KdaGatingParams, KdaNormQkParams, KdaParams},
        norm::NormGatedParams,
    },
    registry::KernelRegistry,
};
use gpu_compute::{Binding, CommandStream, ComputeKernel, Dispatch};
pub use prefill::{KdaPrefillBindings, KdaPrefillKernels, KdaPrefillTensors};

use super::KdaAttention;
use crate::{
    constants::KDA_L2_NORM_EPS,
    modules::{
        ComputeResultExt, FusedLoraProjKernels, ProjBindings, ProjDispatch, lora::LoraDelta,
    },
};

/// Tokens processed by one decode step.
pub(super) const DECODE_SEQ_LEN: u32 = 1;

const DIM_HIDDEN_SIZE: &str = "hidden_size";
const DIM_PROJ_DIM: &str = "proj_dim";
const DIM_NUM_HEADS: &str = "num_heads";
const DIM_HEAD_DIM: &str = "head_dim";

const KDA_PROLOGUE_FUSED_BINDINGS: u32 = 15;
const KDA_RECURRENT_RMSNORM_GATED_BINDINGS: u32 = 9;

const PRECISION_MODE_F32: u32 = 0;
const PRECISION_MODE_BF16_F32_ACCUM: u32 = 1;
const PRECISION_MODE_FP8_E4M3_ANCHOR: u32 = 2;

/// Kernel handles required to record a [`KdaAttention`] execution into a [`gpu_compute::CommandRecorder`].
#[derive(Debug, Clone, Copy)]
pub struct KdaRecordKernels<'a> {
    /// 4-bit GEMV decode kernel (`qmv_4bit`).
    pub qmv: &'a dyn ComputeKernel,
    /// Optional fused `RMSNorm + QMV` decode kernel (`rmsnorm_qmv`).
    pub rmsnorm_qmv: Option<&'a dyn ComputeKernel>,
    /// Stage-1 `LoRA` down-projection batch kernel (`ID_LORA_DOWN_BATCH`).
    pub lora_down_batch: &'a dyn ComputeKernel,
    /// Stage-2 fused 4-bit `QMV` + `LoRA` epilogue kernel (`ID_QMV_LORA_EPILOGUE`).
    pub qmv_lora_epilogue: &'a dyn ComputeKernel,
    /// Causal depthwise short conv1d decode kernel (`short_conv1d_decode`).
    pub short_conv1d_decode: &'a dyn ComputeKernel,
    /// KDA query and key L2 normalization kernel (`kda_norm_qk`).
    pub kda_norm_qk: &'a dyn ComputeKernel,
    /// KDA safe gating kernel (`kda_gating`).
    pub kda_gating: &'a dyn ComputeKernel,
    /// KDA single-token gated delta recurrence kernel (`kda_recurrent`).
    pub kda_recurrent: &'a dyn ComputeKernel,
    /// Gated `RMSNorm` kernel (`rmsnorm_gated`).
    pub rmsnorm_gated: &'a dyn ComputeKernel,
    /// Fused KDA prologue kernel (`short_conv1d_decode + kda_norm_qk + kda_gating`, `L115.A.3`).
    pub kda_prologue_fused: &'a dyn ComputeKernel,
    /// Fused KDA recurrent + gated `RMSNorm` kernel (`L115.A.3`).
    pub kda_recurrent_rmsnorm_gated: &'a dyn ComputeKernel,
    /// `LoRA` down-projection kernel (`gemv_lora_a`).
    pub gemv_lora_a: &'a dyn ComputeKernel,
    /// `LoRA` up-projection kernel (`gemv_lora_b_add`).
    pub gemv_lora_b_add: &'a dyn ComputeKernel,
    /// Optional compressed `Bf16WithF32Accum` / `Fp8E4m3Anchor` state recurrence kernel (`L103.G.1`).
    pub kda_compressed_state: Option<&'a dyn ComputeKernel>,
}

impl<'a> KdaRecordKernels<'a> {
    /// Attach a compiled `kda_compressed_state` kernel (`L103.G.1`).
    #[must_use]
    pub const fn with_compressed_state(mut self, kernel: &'a dyn ComputeKernel) -> Self {
        self.kda_compressed_state = Some(kernel);
        self
    }

    /// Extract the fused `LoRA` projection kernel bundle (`L83.A.3`).
    #[must_use]
    pub const fn fused_lora_kernels(&self) -> FusedLoraProjKernels<'a> {
        FusedLoraProjKernels {
            qmv: self.qmv,
            lora_down_batch: self.lora_down_batch,
            qmv_lora_epilogue: self.qmv_lora_epilogue,
            gemv_lora_a: self.gemv_lora_a,
            gemv_lora_b_add: self.gemv_lora_b_add,
        }
    }

    /// Record a fused `kda_recurrent_rmsnorm_gated` dispatch and compute barrier (`L169.C.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording or barrier submission fails.
    pub fn record_recurrent_rmsnorm_gated_step(
        &self,
        cmd: &mut CommandStream,
        operands: &[&dyn Binding; 9],
        params: &flm_ops::kernels::kda::KdaRecurrentRmsnormGatedParams,
    ) -> flm_common::Result<()> {
        if super::decode_fused::try_record_recurrent_8warp_step(cmd, self.qmv, operands, params)? {
            return Ok(());
        }
        cmd.dispatch_with(
            self.kda_recurrent_rmsnorm_gated,
            Dispatch::linear(params.num_heads),
            operands,
            bytemuck::bytes_of(params),
        )
        .compute()?;
        cmd.barrier_compute().compute()
    }
}

impl<'a> From<&'a KernelRegistry> for KdaRecordKernels<'a> {
    fn from(registry: &'a KernelRegistry) -> Self {
        Self {
            qmv: registry.qmv_4bit.as_ref(),
            rmsnorm_qmv: Some(registry.rmsnorm_qmv.as_ref()),
            lora_down_batch: registry.lora_down_batch.as_ref(),
            qmv_lora_epilogue: registry.qmv_lora_epilogue.as_ref(),
            short_conv1d_decode: registry.short_conv1d_decode.as_ref(),
            kda_norm_qk: registry.kda_norm_qk.as_ref(),
            kda_gating: registry.kda_gating.as_ref(),
            kda_recurrent: registry.kda_recurrent.as_ref(),
            rmsnorm_gated: registry.rmsnorm_gated.as_ref(),
            kda_prologue_fused: registry.kda_prologue_fused.as_ref(),
            kda_recurrent_rmsnorm_gated: registry.kda_recurrent_rmsnorm_gated.as_ref(),
            gemv_lora_a: registry.gemv_lora_a.as_ref(),
            gemv_lora_b_add: registry.gemv_lora_b_add.as_ref(),
            kda_compressed_state: None,
        }
    }
}

/// The seven quantised projections of a KDA block, each with its optional `LoRA` delta.
#[derive(Debug, Clone, Copy)]
pub struct KdaProjBindings<'a> {
    /// Query projection ($hidden\_size \to proj\_dim$).
    pub q: ProjBindings<'a>,
    /// Key projection ($hidden\_size \to proj\_dim$).
    pub k: ProjBindings<'a>,
    /// Value projection ($hidden\_size \to proj\_dim$).
    pub v: ProjBindings<'a>,
    /// Forget gate projection ($hidden\_size \to proj\_dim$).
    pub f: ProjBindings<'a>,
    /// Beta write strength projection ($hidden\_size \to num\_heads$).
    pub b: ProjBindings<'a>,
    /// Output gate projection ($hidden\_size \to proj\_dim$).
    pub g: ProjBindings<'a>,
    /// Output projection ($proj\_dim \to hidden\_size$).
    pub o: ProjBindings<'a>,
}

/// Scratch buffers receiving the raw (pre-convolution, pre-gating) projection outputs.
#[derive(Debug, Clone, Copy)]
pub struct KdaRawBindings<'a> {
    /// Projected query ($proj\_dim$).
    pub q: &'a dyn Binding,
    /// Projected key ($proj\_dim$).
    pub k: &'a dyn Binding,
    /// Projected value ($proj\_dim$).
    pub v: &'a dyn Binding,
    /// Projected forget gate ($proj\_dim$).
    pub f: &'a dyn Binding,
    /// Projected beta write strength ($num\_heads$).
    pub b: &'a dyn Binding,
    /// Projected output gate ($proj\_dim$).
    pub g: &'a dyn Binding,
}

/// One depthwise short-convolution channel group: taps, rolling state and convolved output.
#[derive(Debug, Clone, Copy)]
pub struct ConvChannelBindings<'a> {
    /// Depthwise conv taps ($proj\_dim \times 4$).
    pub weight: &'a dyn Binding,
    /// Rolling conv state ($3 \times proj\_dim$), updated in place.
    pub state: &'a dyn Binding,
    /// Convolved output ($proj\_dim$).
    pub out: &'a dyn Binding,
}

impl<'a> ConvChannelBindings<'a> {
    /// Binding list of `short_conv1d_decode`: `[input, weight, state, output]`.
    #[must_use]
    pub fn operands(self, input: &'a dyn Binding) -> [&'a dyn Binding; 4] {
        [input, self.weight, self.state, self.out]
    }
}

/// The Q, K and V short-convolution channel groups.
#[derive(Debug, Clone, Copy)]
pub struct KdaConvChannels<'a> {
    /// Query convolution.
    pub q: ConvChannelBindings<'a>,
    /// Key convolution.
    pub k: ConvChannelBindings<'a>,
    /// Value convolution.
    pub v: ConvChannelBindings<'a>,
}

/// Safe-gating outputs and the constant gate parameters they are computed from.
#[derive(Debug, Clone, Copy)]
pub struct KdaGateBindings<'a> {
    /// Per-channel decay ($proj\_dim$).
    pub decay: &'a dyn Binding,
    /// Per-head beta write strength ($num\_heads$).
    pub beta: &'a dyn Binding,
    /// Channel delta-t biases ($proj\_dim$).
    pub dt_bias: &'a dyn Binding,
    /// Per-head log decay rates ($num\_heads$).
    pub a_log: &'a dyn Binding,
}

/// Recurrent state and the per-step output read from it.
#[derive(Debug, Clone, Copy)]
pub struct KdaSsmBindings<'a> {
    /// Recurrent state ($num\_heads \times head\_dim \times head\_dim$), updated in place.
    pub state: &'a dyn Binding,
    /// Recurrent output ($proj\_dim$).
    pub out: &'a dyn Binding,
}

/// Gated per-head output `RMSNorm`: its scale and the normalised output.
#[derive(Debug, Clone, Copy)]
pub struct KdaOutNormBindings<'a> {
    /// Norm scale ($head\_dim$).
    pub weight: &'a dyn Binding,
    /// Normalised, gated output ($proj\_dim$).
    pub out: &'a dyn Binding,
}

/// Buffer bindings required to record a [`KdaAttention`] execution into a [`gpu_compute::CommandRecorder`].
#[derive(Debug, Clone, Copy)]
pub struct KdaRecordBindings<'a> {
    /// Input activation vector $x$ ($hidden\_size$).
    pub in_x: &'a dyn Binding,
    /// Final output buffer ($hidden\_size$).
    pub out_y: &'a dyn Binding,
    /// Quantised projections with their optional `LoRA` deltas.
    pub proj: KdaProjBindings<'a>,
    /// Raw projection outputs.
    pub raw: KdaRawBindings<'a>,
    /// Short-convolution channel groups.
    pub conv: KdaConvChannels<'a>,
    /// Safe-gating operands.
    pub gate: KdaGateBindings<'a>,
    /// Recurrent state and output.
    pub ssm: KdaSsmBindings<'a>,
    /// Gated output norm.
    pub out_norm: KdaOutNormBindings<'a>,
    /// Optional `LoRA` intermediate scratch buffer (`LORA_RANK` f32 words).
    pub lora_scratch: Option<&'a dyn Binding>,
}

/// Kernel-facing dimensions of one KDA block, converted once per recording.
#[derive(Debug, Clone, Copy)]
pub(super) struct KdaDims {
    pub(super) hidden: u32,
    pub(super) proj: u32,
    pub(super) heads: u32,
    pub(super) head_dim: u32,
}

impl KdaDims {
    pub(super) fn of(kda: &KdaAttention) -> flm_common::Result<Self> {
        Ok(Self {
            hidden: push_constant_dim(DIM_HIDDEN_SIZE, kda.hidden_size)?,
            proj: push_constant_dim(DIM_PROJ_DIM, kda.proj_dim)?,
            heads: push_constant_dim(DIM_NUM_HEADS, kda.num_heads)?,
            head_dim: push_constant_dim(DIM_HEAD_DIM, kda.head_dim)?,
        })
    }
}

pub(super) fn push_constant_dim(name: &str, value: usize) -> flm_common::Result<u32> {
    u32::try_from(value).map_err(|e| {
        flm_common::Error::Config(format!(
            "KDA {name} {value} does not fit the kernels' u32 push constants: {e}"
        ))
    })
}

pub(super) fn dim_u32(value: usize, what: &str) -> flm_common::Result<u32> {
    u32::try_from(value).map_err(|err| {
        flm_common::Error::InvalidShape(format!("{what} ({value}) exceeds u32::MAX: {err}"))
    })
}

/// Optional concatenated `in_proj` override and packed `[q; k; v; f; g; b]` `LoRA` output buffer.
pub(crate) type KdaInProjArgs<'a> = (
    Option<(ProjBindings<'a>, &'a dyn Binding)>,
    Option<&'a dyn Binding>,
);

/// Optional packed `LoRA` output buffer and fused `RMSNorm` prologue for unfused KDA `in_proj`.
type KdaFallbackInProjArgs<'a> = (Option<&'a dyn Binding>, Option<(&'a dyn Binding, f32)>);

impl KdaAttention {
    /// The six input projections in dispatch order, with the beta projection's narrower output.
    fn input_projection_slots<'a>(
        &'a self,
        bindings: &'a KdaRecordBindings<'a>,
        dims: KdaDims,
        qkv_outs: [&'a dyn Binding; 3],
    ) -> [ProjDispatch<'a>; 6] {
        let slot = |proj: ProjBindings<'a>,
                    lora: &'a Option<LoraDelta>,
                    output: &'a dyn Binding,
                    out_features: u32| ProjDispatch {
            proj,
            lora: lora.as_ref(),
            input: bindings.in_x,
            output,
            in_features: dims.hidden,
            out_features,
        };
        let f_out = if self.is_qwen && self.f_proj.out_features == self.num_heads {
            dims.heads
        } else {
            dims.proj
        };
        [
            slot(bindings.proj.q, &self.q_lora, qkv_outs[0], dims.proj),
            slot(bindings.proj.k, &self.k_lora, qkv_outs[1], dims.proj),
            slot(bindings.proj.v, &self.v_lora, qkv_outs[2], dims.proj),
            slot(bindings.proj.f, &self.f_lora, bindings.raw.f, f_out),
            slot(bindings.proj.b, &self.b_lora, bindings.raw.b, dims.heads),
            slot(bindings.proj.g, &self.g_lora, bindings.raw.g, dims.proj),
        ]
    }

    /// The output projection, fed from the gated norm output.
    fn output_projection_slot<'a>(
        &'a self,
        bindings: &'a KdaRecordBindings<'a>,
        dims: KdaDims,
    ) -> ProjDispatch<'a> {
        ProjDispatch {
            proj: bindings.proj.o,
            lora: self.o_lora.as_ref(),
            input: bindings.out_norm.out,
            output: bindings.out_y,
            in_features: dims.proj,
            out_features: dims.hidden,
        }
    }

    fn record_convs_and_gating(
        &self,
        cmd: &mut CommandStream,
        conv_kernel: &dyn ComputeKernel,
        gating_kernel: &dyn ComputeKernel,
        bindings: &KdaRecordBindings<'_>,
        dims: KdaDims,
    ) -> flm_common::Result<()> {
        let conv_params = ConvParams {
            channels: dims.proj,
            seq_len: DECODE_SEQ_LEN,
        };
        let conv_bytes = bytemuck::bytes_of(&conv_params);
        let conv_dispatch = Dispatch::linear(dims.proj.div_ceil(CONV_WORKGROUP_SIZE));

        let KdaRecordBindings {
            raw, conv, gate, ..
        } = bindings;
        for (input, channel) in [(raw.q, conv.q), (raw.k, conv.k), (raw.v, conv.v)] {
            cmd.dispatch_with(
                conv_kernel,
                conv_dispatch,
                &channel.operands(input),
                conv_bytes,
            )
            .compute()?;
        }

        let compact_f_bit = if self.is_qwen && self.f_proj.out_features == self.num_heads {
            2u32
        } else {
            0u32
        };
        let gating_params = KdaGatingParams {
            num_heads: dims.heads,
            head_dim: dims.head_dim,
            lower_bound: self.lower_bound,
            use_softplus: u32::from(self.is_qwen) | compact_f_bit,
        };
        cmd.dispatch_with(
            gating_kernel,
            Dispatch::linear(dims.heads),
            &[
                raw.f,
                raw.b,
                gate.a_log,
                gate.dt_bias,
                gate.decay,
                gate.beta,
            ],
            bytemuck::bytes_of(&gating_params),
        )
        .compute()?;

        cmd.barrier_compute().compute()
    }

    fn record_norm_qk(
        &self,
        cmd: &mut CommandStream,
        norm_qk_kernel: &dyn ComputeKernel,
        conv: &KdaConvChannels<'_>,
        dims: KdaDims,
    ) -> flm_common::Result<()> {
        let norm_qk_params = KdaNormQkParams {
            num_heads: dims.heads,
            head_dim: dims.head_dim,
            scale: self.scale,
            eps: KDA_L2_NORM_EPS,
            use_rms_norm: u32::from(self.is_qwen),
        };
        cmd.dispatch_with(
            norm_qk_kernel,
            Dispatch::linear(dims.heads),
            &[conv.q.out, conv.k.out],
            bytemuck::bytes_of(&norm_qk_params),
        )
        .compute()?;

        cmd.barrier_compute().compute()
    }

    fn record_recurrent_and_norm(
        &self,
        cmd: &mut CommandStream,
        kernels: &KdaRecordKernels<'_>,
        bindings: &KdaRecordBindings<'_>,
        dims: KdaDims,
    ) -> flm_common::Result<()> {
        let KdaRecordBindings {
            raw,
            conv,
            gate,
            ssm,
            out_norm,
            ..
        } = bindings;

        let kda_params = KdaParams {
            num_heads: dims.heads,
            head_dim: dims.head_dim,
            seq_len: DECODE_SEQ_LEN,
        };
        cmd.dispatch_with(
            kernels.kda_recurrent,
            Dispatch::linear(dims.heads),
            &[
                conv.q.out, conv.k.out, conv.v.out, gate.decay, gate.beta, ssm.state, ssm.out,
            ],
            bytemuck::bytes_of(&kda_params),
        )
        .compute()?;

        cmd.barrier_compute().compute()?;

        let norm_params = NormGatedParams {
            hidden_dim: dims.head_dim,
            eps: self.o_norm.eps,
            use_silu: u32::from(self.uses_silu_output_gate()),
        };
        cmd.dispatch_with(
            kernels.rmsnorm_gated,
            Dispatch::linear(dims.heads),
            &[ssm.out, out_norm.weight, raw.g, out_norm.out],
            bytemuck::bytes_of(&norm_params),
        )
        .compute()?;

        cmd.barrier_compute().compute()
    }

    /// Record GPU execution for KDA Attention block:
    /// 1. Projections (Q, K, V, F, B, G) -> compute barrier -> their `LoRA` deltas
    /// 2. Short conv1d decode (Q, K, V) -> compute barrier
    /// 3. Per-head L2 norm on Q & K -> compute barrier
    /// 4. Safe gating (decay & beta) -> compute barrier
    /// 5. Recurrent gated delta rule -> compute barrier
    /// 6. Gated `RMSNorm` (per head) -> compute barrier
    /// 7. Output projection (O) -> compute barrier -> its `LoRA` delta.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if a dimension does not fit the kernels' push constants,
    /// or if dispatch recording or barrier submission fails.
    pub fn record<'a>(
        &'a self,
        cmd: &mut CommandStream,
        kernels: &KdaRecordKernels<'_>,
        bindings: &'a KdaRecordBindings<'a>,
    ) -> flm_common::Result<()> {
        self.record_with_fused_in_proj(cmd, kernels, bindings, None)
    }

    /// Record GPU execution for KDA Attention with an optional concatenated `[q; k; v; f; g; b]` projection view.
    pub(crate) fn record_with_fused_in_proj<'a>(
        &'a self,
        cmd: &mut CommandStream,
        kernels: &KdaRecordKernels<'_>,
        bindings: &'a KdaRecordBindings<'a>,
        fused_in_proj: Option<(ProjBindings<'a>, &'a dyn Binding)>,
    ) -> flm_common::Result<()> {
        self.record_with_fused_in_proj_and_norm(cmd, kernels, bindings, fused_in_proj, None, false)
    }

    fn try_record_concat_metal_lora_in_proj<'a>(
        &'a self,
        cmd: &mut CommandStream,
        lora_down_batch: &dyn ComputeKernel,
        bindings: &'a KdaRecordBindings<'a>,
        dims: KdaDims,
        packed_out: &'a dyn Binding,
    ) -> flm_common::Result<bool> {
        let total_rank_rows = u32::try_from(
            6usize.saturating_mul(flm_ops::kernels::gemv_lora::DEFAULT_FUSED_LORA_RANK),
        )
        .map_err(|err| {
            flm_common::Error::Config(format!("KDA concat LoRA rank rows overflow: {err}"))
        })?;
        let required_scratch_bytes = u64::from(total_rank_rows).saturating_mul(4);
        if !(flm_ops::metal_decode::supports_metal_decode_msl(cmd.device().as_ref())
            && dims.proj > 0
            && dims.proj.is_multiple_of(8)
            && dims.heads <= dims.proj
            && dims.hidden >= 64
            && dims.hidden.is_multiple_of(64)
            && total_rank_rows > 0)
        {
            return Ok(false);
        }
        let Some(lora_scratch) = bindings.lora_scratch else {
            return Ok(false);
        };
        if lora_scratch.size_bytes() < required_scratch_bytes {
            return Ok(false);
        }
        let Some(cat) = non_aliased_in_proj::try_reconstruct_concat_in_proj(bindings, dims, false)
        else {
            return Ok(false);
        };
        if cat.compact_f {
            return Ok(false);
        }
        let Some(packed_sb) = cat.as_proj_bindings().quant.packed_sb() else {
            return Ok(false);
        };
        if crate::model::graph_weights::is_non_affine4_weight_buffer(
            cat.as_proj_bindings().quant.w_q,
        ) {
            return Ok(false);
        }
        let Some(cat_lora) = non_aliased_in_proj::get_or_upload_concat_in_proj_lora(
            cmd.device(),
            [
                self.q_lora.as_ref(),
                self.k_lora.as_ref(),
                self.v_lora.as_ref(),
                self.f_lora.as_ref(),
                self.g_lora.as_ref(),
                self.b_lora.as_ref(),
            ],
            [
                bindings.proj.q.lora,
                bindings.proj.k.lora,
                bindings.proj.v.lora,
                bindings.proj.f.lora,
                bindings.proj.g.lora,
                bindings.proj.b.lora,
            ],
            dims,
        )?
        else {
            return Ok(false);
        };
        let total_out_u32 = dim_u32(cat.total_out_elems, "KDA concat LoRA out_features")?;
        flm_ops::kernels::gemv_lora::record_lora_down_batch_at_offset(
            cmd,
            lora_down_batch,
            [bindings.in_x, &cat_lora.a_cat, lora_scratch],
            (dims.hidden, total_rank_rows, 0),
        )?;
        cmd.barrier_compute().compute()?;
        flm_ops::registry::record_gpu_matmul_plan_selected(
            flm_ops::registry::active_matmul_projection_kind(),
            1,
            flm_ops::registry::MatmulPlan::Mmv,
        );
        let shape = flm_ops::metal_decode::metal_qmv_shape(total_out_u32);
        let metal_qmv = flm_ops::metal_decode::get_or_compile_metal_qmv_kernel(
            cmd.device(),
            flm_ops::metal_decode::MetalQmvKind::QmvLora { shape },
        )?;
        let qmv_params = flm_ops::kernels::gemv_lora::QmvLoraEpilogueParams {
            out_features: total_out_u32,
            in_features: dims.hidden,
            lora_scale: 1.0,
            lora_offset: flm_ops::metal_decode::METAL_QMV_LORA_STRIDED_FLAG | dims.proj,
        };
        cmd.dispatch_with(
            metal_qmv.as_ref(),
            flm_ops::metal_decode::metal_qmv_grid(total_out_u32, shape),
            &[
                bindings.in_x,
                cat.as_proj_bindings().quant.w_q,
                packed_sb,
                packed_out,
                lora_scratch,
                &cat_lora.b_cat,
            ],
            bytemuck::bytes_of(&qmv_params),
        )
        .compute()?;
        cmd.barrier_compute().compute()?;
        Ok(true)
    }

    /// Records either the reconstructed non-aliasing fused KDA decode step (`true`) or individual
    /// input projections (using compact `f_small` when available, returning `(false, used_compact_f)`).
    fn record_unfused_or_non_aliased_in_proj<'a>(
        &'a self,
        cmd: &mut CommandStream,
        kernels: &KdaRecordKernels<'_>,
        bindings: &'a KdaRecordBindings<'a>,
        dims: KdaDims,
        (no_in_lora, max_bindings): (bool, u32),
        (packed_lora_in_proj_out, norm_prologue): KdaFallbackInProjArgs<'a>,
    ) -> flm_common::Result<(bool, bool)> {
        const KDA_FUSED_DECODE_MIN_BINDINGS: u32 = 12;
        const KDA_FUSED_DECODE_MIN_WG: u32 = 256;

        let lora_kernels = kernels.fused_lora_kernels();
        let has_fused_caps = {
            let caps = cmd.device().caps();
            caps.subgroup.supports_basic
                && caps.subgroup.supports_arithmetic
                && caps.max_workgroup_invocations >= KDA_FUSED_DECODE_MIN_WG
                && max_bindings >= KDA_FUSED_DECODE_MIN_BINDINGS
        };
        let is_gpu = !crate::modules::linear::is_cpu_reference_device(cmd.device().as_ref());
        let is_qmv_cpu = kernels.qmv.as_any().is::<flm_ops::device::cpu::CpuKernel>();
        let full_packed_bytes = u64::try_from(
            self.proj_dim
                .saturating_mul(5)
                .saturating_add(self.num_heads)
                .saturating_mul(size_of::<f32>()),
        )
        .map_err(|err| flm_common::Error::Config(format!("KDA packed bytes overflow: {err}")))?;
        let proj_bytes = u64::try_from(self.proj_dim.saturating_mul(size_of::<f32>()))
            .map_err(|err| flm_common::Error::Config(format!("KDA proj bytes overflow: {err}")))?;
        if let Some(packed_out) = packed_lora_in_proj_out
            && !no_in_lora
            && is_gpu
            && !is_qmv_cpu
            && !self.is_qwen
            && has_fused_caps
            && self.head_dim == super::decode_fused::KDA_FUSED_DECODE_HEAD_DIM
            && self.proj_dim
                == self
                    .num_heads
                    .saturating_mul(super::decode_fused::KDA_FUSED_DECODE_HEAD_DIM)
            && full_packed_bytes > 0
            && packed_out.size_bytes() >= full_packed_bytes
            && bindings.gate.dt_bias.size_bytes() >= proj_bytes
        {
            if !self.try_record_concat_metal_lora_in_proj(
                cmd,
                lora_kernels.lora_down_batch,
                bindings,
                dims,
                packed_out,
            )? {
                let slots = self.input_projection_slots(
                    bindings,
                    dims,
                    [bindings.raw.q, bindings.raw.k, bindings.raw.v],
                );
                ProjDispatch::record_fused_lora_proj_group(
                    cmd,
                    &lora_kernels,
                    bindings.lora_scratch,
                    &slots,
                )?;
            }
            let fused =
                self.try_record_fused_decode_step(cmd, kernels.qmv, packed_out, bindings)?;
            debug_assert!(
                fused,
                "packed LoRA KDA fused decode pre-check passed but try_record_fused_decode_step returned false"
            );
            return Ok((fused, false));
        }
        let reconstructed = if no_in_lora && is_gpu {
            non_aliased_in_proj::try_reconstruct_concat_in_proj(bindings, dims, self.is_qwen)
        } else {
            None
        };
        let can_fused_non_aliased = reconstructed.is_some()
            && has_fused_caps
            && !(self.is_qwen && super::decode_fused::is_diag_no_qwen_fused_active());
        if can_fused_non_aliased && let Some(ref cat) = reconstructed {
            let in_proj_out = non_aliased_in_proj::get_or_alloc_in_proj_out_scratch(
                cmd.device(),
                cat.total_out_elems,
            )?;
            let single = ProjDispatch {
                proj: cat.as_proj_bindings(),
                lora: None,
                input: bindings.in_x,
                output: &in_proj_out,
                in_features: dims.hidden,
                out_features: dim_u32(cat.total_out_elems, "KDA in_proj out_features")?,
            };
            if let (Some((norm_w, eps)), Some(rmsnorm_qmv)) = (norm_prologue, kernels.rmsnorm_qmv) {
                single.record_rmsnorm_qmv(cmd, rmsnorm_qmv, norm_w, eps)?;
            } else {
                ProjDispatch::record_fused_lora_proj_group(
                    cmd,
                    &lora_kernels,
                    bindings.lora_scratch,
                    core::slice::from_ref(&single),
                )?;
            }
            if self.try_record_fused_decode_step(cmd, kernels.qmv, &in_proj_out, bindings)? {
                return Ok((true, false));
            }
        }
        let qkv_outs = if max_bindings >= KDA_PROLOGUE_FUSED_BINDINGS {
            [
                bindings.conv.q.out,
                bindings.conv.k.out,
                bindings.conv.v.out,
            ]
        } else {
            [bindings.raw.q, bindings.raw.k, bindings.raw.v]
        };
        let mut slots = self.input_projection_slots(bindings, dims, qkv_outs);
        let native_compact_f = self.is_qwen && self.f_proj.out_features == self.num_heads;
        let used_compact_f = if native_compact_f {
            true
        } else if max_bindings >= KDA_PROLOGUE_FUSED_BINDINGS
            && let Some(ref cat) = reconstructed
            && cat.compact_f
            && let Some(compact_f_proj) = cat.compact_f_proj_bindings()
            && let Some(f_slot) = slots.get_mut(3)
        {
            f_slot.proj = compact_f_proj;
            f_slot.out_features = dims.heads;
            true
        } else {
            false
        };
        ProjDispatch::record_fused_lora_proj_group(
            cmd,
            &lora_kernels,
            bindings.lora_scratch,
            &slots,
        )?;
        Ok((false, used_compact_f))
    }

    /// Record GPU execution for KDA Attention with optional fused `RMSNorm + QMV` prologue and in-place output accumulate.
    pub(crate) fn record_with_fused_in_proj_and_norm<'a>(
        &'a self,
        cmd: &mut CommandStream,
        kernels: &KdaRecordKernels<'_>,
        bindings: &'a KdaRecordBindings<'a>,
        fused_in_proj: Option<(ProjBindings<'a>, &'a dyn Binding)>,
        norm_prologue: Option<(&'a dyn Binding, f32)>,
        accumulate_out: bool,
    ) -> flm_common::Result<()> {
        self.record_with_fused_in_proj_and_norm_packed(
            cmd,
            kernels,
            bindings,
            (fused_in_proj, None),
            norm_prologue,
            accumulate_out,
        )
    }

    /// Record GPU execution for KDA Attention with optional concatenated `in_proj` weights and/or
    /// packed `[q; k; v; f; g; b]` output buffer (enabling fused decode even with active `LoRA`).
    pub(crate) fn record_with_fused_in_proj_and_norm_packed<'a>(
        &'a self,
        cmd: &mut CommandStream,
        kernels: &KdaRecordKernels<'_>,
        bindings: &'a KdaRecordBindings<'a>,
        (fused_in_proj, packed_lora_in_proj_out): KdaInProjArgs<'a>,
        norm_prologue: Option<(&'a dyn Binding, f32)>,
        accumulate_out: bool,
    ) -> flm_common::Result<()> {
        const PROLOGUE_COMPACT_F_FLAG: u32 = 2;

        let dims = KdaDims::of(self)?;
        let max_bindings = cmd.device().caps().max_bindings_per_dispatch;
        let lora_kernels = kernels.fused_lora_kernels();
        let p = &bindings.proj;
        let no_in_lora = !self.has_active_lora()
            && [p.q.lora, p.k.lora, p.v.lora, p.f.lora, p.b.lora, p.g.lora]
                .into_iter()
                .all(|l| l.is_none());
        let fused_single = if no_in_lora { fused_in_proj } else { None };
        let record_single =
            |cmd: &mut CommandStream, (proj, output): (ProjBindings<'a>, &'a dyn Binding)| {
                let out_features = u32::try_from(output.element_count()).map_err(|e| {
                    flm_common::Error::Config(format!("KDA in_proj out_features overflow: {e}"))
                })?;
                let single = ProjDispatch {
                    proj,
                    lora: None,
                    input: bindings.in_x,
                    output,
                    in_features: dims.hidden,
                    out_features,
                };
                if let (Some((norm_w, eps)), Some(rmsnorm_qmv)) =
                    (norm_prologue, kernels.rmsnorm_qmv)
                {
                    return single.record_rmsnorm_qmv(cmd, rmsnorm_qmv, norm_w, eps);
                }
                ProjDispatch::record_fused_lora_proj_group(
                    cmd,
                    &lora_kernels,
                    bindings.lora_scratch,
                    core::slice::from_ref(&single),
                )
            };
        let mut out_slot = self.output_projection_slot(bindings, dims);
        if accumulate_out && out_slot.lora.is_none() && out_slot.proj.lora.is_none() {
            out_slot.out_features |= flm_ops::kernels::qgemm::QMV_ACCUMULATE_OUT_FLAG;
        }

        if dims.head_dim == flm_ops::kernels::kda::KDA_WORKGROUP_SIZE
            && max_bindings >= KDA_RECURRENT_RMSNORM_GATED_BINDINGS
        {
            let mut used_compact_f_prologue = false;
            if let Some(pair) = fused_single {
                record_single(cmd, pair)?;
                if self.try_record_fused_decode_step(cmd, kernels.qmv, pair.1, bindings)? {
                    return out_slot.record_fused_proj(
                        cmd,
                        &kernels.fused_lora_kernels(),
                        bindings.lora_scratch,
                    );
                }
            } else {
                let (fused_done, used_compact_f) = self.record_unfused_or_non_aliased_in_proj(
                    cmd,
                    kernels,
                    bindings,
                    dims,
                    (no_in_lora, max_bindings),
                    (packed_lora_in_proj_out, norm_prologue),
                )?;
                if fused_done {
                    return out_slot.record_fused_proj(
                        cmd,
                        &kernels.fused_lora_kernels(),
                        bindings.lora_scratch,
                    );
                }
                used_compact_f_prologue = used_compact_f;
            }

            if max_bindings >= KDA_PROLOGUE_FUSED_BINDINGS {
                let compact_f_bit = if used_compact_f_prologue
                    || (self.is_qwen && self.f_proj.out_features == self.num_heads)
                {
                    PROLOGUE_COMPACT_F_FLAG
                } else {
                    0
                };
                let prologue_params = flm_ops::kernels::kda::KdaPrologueFusedParams {
                    num_heads: dims.heads,
                    head_dim: dims.head_dim,
                    scale: self.scale,
                    eps: KDA_L2_NORM_EPS,
                    lower_bound: self.lower_bound,
                    use_rms_norm: u32::from(self.is_qwen),
                    use_softplus: u32::from(self.is_qwen) | compact_f_bit,
                };
                cmd.dispatch_with(
                    kernels.kda_prologue_fused,
                    Dispatch::linear(dims.heads),
                    &[
                        bindings.conv.q.out,
                        bindings.conv.q.weight,
                        bindings.conv.q.state,
                        bindings.conv.k.out,
                        bindings.conv.k.weight,
                        bindings.conv.k.state,
                        bindings.conv.v.out,
                        bindings.conv.v.weight,
                        bindings.conv.v.state,
                        bindings.raw.f,
                        bindings.raw.b,
                        bindings.gate.a_log,
                        bindings.gate.dt_bias,
                        bindings.gate.decay,
                        bindings.gate.beta,
                    ],
                    bytemuck::bytes_of(&prologue_params),
                )
                .compute()?;
                cmd.barrier_compute().compute()?;
            } else {
                self.record_convs_and_gating(
                    cmd,
                    kernels.short_conv1d_decode,
                    kernels.kda_gating,
                    bindings,
                    dims,
                )?;
                self.record_norm_qk(cmd, kernels.kda_norm_qk, &bindings.conv, dims)?;
            }

            let rec_operands = [
                bindings.conv.q.out,
                bindings.conv.k.out,
                bindings.conv.v.out,
                bindings.gate.decay,
                bindings.gate.beta,
                bindings.ssm.state,
                bindings.out_norm.weight,
                bindings.raw.g,
                bindings.out_norm.out,
            ];
            let rec_params = flm_ops::kernels::kda::KdaRecurrentRmsnormGatedParams {
                num_heads: dims.heads,
                head_dim: dims.head_dim,
                eps: self.o_norm.eps,
                use_silu: u32::from(self.uses_silu_output_gate()),
            };
            kernels.record_recurrent_rmsnorm_gated_step(cmd, &rec_operands, &rec_params)?;

            return out_slot.record_fused_proj(
                cmd,
                &kernels.fused_lora_kernels(),
                bindings.lora_scratch,
            );
        }

        if let Some(pair) = fused_single {
            record_single(cmd, pair)?;
        } else {
            let slots = self.input_projection_slots(
                bindings,
                dims,
                [bindings.raw.q, bindings.raw.k, bindings.raw.v],
            );
            ProjDispatch::record_fused_lora_proj_group(
                cmd,
                &lora_kernels,
                bindings.lora_scratch,
                &slots,
            )?;
        }
        self.record_convs_and_gating(
            cmd,
            kernels.short_conv1d_decode,
            kernels.kda_gating,
            bindings,
            dims,
        )?;
        self.record_norm_qk(cmd, kernels.kda_norm_qk, &bindings.conv, dims)?;
        self.record_recurrent_and_norm(cmd, kernels, bindings, dims)?;
        out_slot.record_fused_proj(cmd, &kernels.fused_lora_kernels(), bindings.lora_scratch)
    }

    /// Compile the compressed `Bf16WithF32Accum` / `Fp8E4m3Anchor` KDA state kernel (`L103.G.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if shader template expansion or pipeline compilation fails.
    pub fn compile_compressed_state_kernel(
        device: &dyn gpu_compute::ComputeDevice,
    ) -> flm_common::Result<std::sync::Arc<dyn ComputeKernel>> {
        flm_ops::kernels::kda::compile_kda_compressed_state_kernel(device)
    }

    /// Compile the coalesced `kda_recurrent_rmsnorm_gated` kernel (`L169.C.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if shader template expansion or pipeline compilation fails.
    pub fn compile_recurrent_rmsnorm_gated_kernel(
        device: &dyn gpu_compute::ComputeDevice,
        subgroup: bool,
    ) -> flm_common::Result<std::sync::Arc<dyn ComputeKernel>> {
        flm_ops::kernels::kda::compile_kda_recurrent_rmsnorm_gated_kernel(device, subgroup)
    }

    /// Synchronously dispatch the coalesced `kda_recurrent_rmsnorm_gated` kernel (`L169.C.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dimension conversion or GPU dispatch fails.
    pub fn dispatch_recurrent_rmsnorm_gated(
        &self,
        kernel: &dyn ComputeKernel,
        tensors: &flm_ops::kernels::kda::KdaRecurrentRmsnormGatedTensors<'_>,
    ) -> flm_common::Result<()> {
        let dims = KdaDims::of(self)?;
        let params = flm_ops::kernels::kda::KdaRecurrentRmsnormGatedParams {
            num_heads: dims.heads,
            head_dim: dims.head_dim,
            eps: self.o_norm.eps,
            use_silu: u32::from(self.uses_silu_output_gate()),
        };
        flm_ops::kernels::kda::dispatch_kda_recurrent_rmsnorm_gated(kernel, tensors, &params)
    }

    /// Record a single-token decode step honoring `precision` (`KdaStatePrecision::Bf16WithF32Accum`
    /// or `Fp8E4m3Anchor` dispatches `kda_compressed_state`, `L103.G.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dimension conversion, dispatch recording, or barrier fails.
    pub fn record_decode<'a>(
        &'a self,
        cmd: &mut CommandStream,
        kernels: &KdaRecordKernels<'_>,
        bindings: &'a KdaRecordBindings<'a>,
        precision: super::KdaStatePrecision,
    ) -> flm_common::Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct LocalKdaCompressedParams {
            num_heads: u32,
            head_dim: u32,
            precision_mode: u32,
            scale_bits: u32,
        }

        if matches!(
            precision,
            super::KdaStatePrecision::Bf16WithF32Accum | super::KdaStatePrecision::Fp8E4m3Anchor
        ) && let Some(compressed_kernel) = kernels.kda_compressed_state
        {
            let dims = KdaDims::of(self)?;
            ProjDispatch::record_fused_lora_proj_group(
                cmd,
                &kernels.fused_lora_kernels(),
                bindings.lora_scratch,
                &self.input_projection_slots(
                    bindings,
                    dims,
                    [bindings.raw.q, bindings.raw.k, bindings.raw.v],
                ),
            )?;
            self.record_convs_and_gating(
                cmd,
                kernels.short_conv1d_decode,
                kernels.kda_gating,
                bindings,
                dims,
            )?;
            self.record_norm_qk(cmd, kernels.kda_norm_qk, &bindings.conv, dims)?;

            let precision_mode = match precision {
                super::KdaStatePrecision::F32 => PRECISION_MODE_F32,
                super::KdaStatePrecision::Bf16WithF32Accum => PRECISION_MODE_BF16_F32_ACCUM,
                super::KdaStatePrecision::Fp8E4m3Anchor => PRECISION_MODE_FP8_E4M3_ANCHOR,
            };
            let comp_params = LocalKdaCompressedParams {
                num_heads: dims.heads,
                head_dim: dims.head_dim,
                precision_mode,
                scale_bits: self.scale.to_bits(),
            };
            cmd.dispatch_with(
                compressed_kernel,
                Dispatch::linear(dims.heads),
                &[
                    bindings.ssm.state,
                    bindings.conv.q.out,
                    bindings.conv.k.out,
                    bindings.conv.v.out,
                    bindings.gate.decay,
                    bindings.gate.beta,
                    bindings.ssm.out,
                ],
                bytemuck::bytes_of(&comp_params),
            )
            .compute()?;
            cmd.barrier_compute().compute()?;

            let norm_params = NormGatedParams {
                hidden_dim: dims.head_dim,
                eps: self.o_norm.eps,
                use_silu: u32::from(self.uses_silu_output_gate()),
            };
            cmd.dispatch_with(
                kernels.rmsnorm_gated,
                Dispatch::linear(dims.heads),
                &[
                    bindings.ssm.out,
                    bindings.out_norm.weight,
                    bindings.raw.g,
                    bindings.out_norm.out,
                ],
                bytemuck::bytes_of(&norm_params),
            )
            .compute()?;
            cmd.barrier_compute().compute()?;

            return self
                .output_projection_slot(bindings, dims)
                .record_fused_proj(cmd, &kernels.fused_lora_kernels(), bindings.lora_scratch);
        }

        self.record(cmd, kernels, bindings)
    }
}
