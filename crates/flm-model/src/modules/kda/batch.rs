//! GPU command recording of a [`KdaAttention`] core over a whole prefill block of tokens.
//!
//! The per-token decode recorder ([`KdaAttention::record`]) issues ~10 dispatches and barriers per
//! token. Prefill instead records each stage once for `m_tokens` rows: the causal short
//! convolutions scan the block with the rolling conv state, gating and the Q/K norms run one
//! workgroup per `(head, token)`, the gated delta recurrence scans the block in one dispatch with
//! the state held in registers and its independent rows spread over workgroups (`kda_chunk_rows`,
//! the same update rule as the decode `kda_recurrent` kernel), and the gated output norm runs one
//! workgroup per `(token, head)` row. Projections are batched GEMMs owned by the caller; this
//! module records everything between them.

use flm_ops::{
    kernels::{
        CONV_WORKGROUP_SIZE,
        conv::ConvParams,
        kda::{
            KDA_CHUNK_ROWS_PER_WORKGROUP, KdaGatingParams, KdaNormQkParams, KdaParams,
            get_or_compile_kda_chunk_rows_kernel, kda_chunk_rows_supports,
        },
        norm::NormGatedParams,
    },
    registry::KernelRegistry,
};
use gpu_compute::{CommandStream, ComputeKernel, Dispatch};

use super::{
    KdaAttention, KdaConvChannels, KdaGateBindings, KdaOutNormBindings, KdaRawBindings,
    KdaSsmBindings,
};
use crate::{constants::KDA_L2_NORM_EPS, modules::ComputeResultExt};

/// Kernels used by [`KdaAttention::record_batch`].
#[derive(Debug, Clone, Copy)]
pub struct KdaBatchKernels<'a> {
    /// Causal depthwise short conv1d over a token block (`short_conv1d_prefill`).
    pub short_conv1d_prefill: &'a dyn ComputeKernel,
    /// Safe gating, one workgroup per `(head, token)` (`kda_gating`).
    pub kda_gating: &'a dyn ComputeKernel,
    /// Q/K normalisation, one workgroup per `(token, head)` row (`kda_norm_qk`).
    pub kda_norm_qk: &'a dyn ComputeKernel,
    /// Gated delta recurrence scanning the block, one workgroup per head (`kda_chunk`); used
    /// where the register-resident scan (`kda_chunk_rows`) does not apply.
    pub kda_chunk: &'a dyn ComputeKernel,
    /// Gated output `RMSNorm`, one workgroup per `(token, head)` row (`rmsnorm_gated`).
    pub rmsnorm_gated: &'a dyn ComputeKernel,
    /// Activation dtype the registry compiled its kernels for.
    pub dtype: flm_common::DType,
}

impl<'a> From<&'a KernelRegistry> for KdaBatchKernels<'a> {
    fn from(registry: &'a KernelRegistry) -> Self {
        Self {
            short_conv1d_prefill: registry.short_conv1d_prefill.as_ref(),
            kda_gating: registry.kda_gating.as_ref(),
            kda_norm_qk: registry.kda_norm_qk.as_ref(),
            kda_chunk: registry.kda_chunk.as_ref(),
            rmsnorm_gated: registry.rmsnorm_gated.as_ref(),
            dtype: registry.dtype,
        }
    }
}

/// Buffers of one block of `m_tokens` tokens, all token-major (`[m_tokens, ...]`).
///
/// `raw` holds the projection outputs, `conv.*.out` the convolved Q/K/V, `gate.decay`/`gate.beta`
/// the gating outputs, `ssm.out` the recurrence output and `out_norm.out` the gated, normalised
/// result fed to the output projection. `conv.*.state` and `ssm.state` are the layer's persistent
/// recurrent state, advanced across the whole block.
#[derive(Debug, Clone, Copy)]
pub struct KdaBatchBindings<'a> {
    /// Projection outputs.
    pub raw: KdaRawBindings<'a>,
    /// Short-convolution taps, rolling state and outputs.
    pub conv: KdaConvChannels<'a>,
    /// Gating outputs and constant gate parameters.
    pub gate: KdaGateBindings<'a>,
    /// Recurrent state and output.
    pub ssm: KdaSsmBindings<'a>,
    /// Gated output norm scale and output.
    pub out_norm: KdaOutNormBindings<'a>,
}

fn to_u32(value: usize, what: &str) -> flm_common::Result<u32> {
    u32::try_from(value).map_err(|e| flm_common::Error::Config(format!("KDA batch {what}: {e}")))
}

impl KdaAttention {
    /// Record the KDA core (convolutions, gating, Q/K norm, gated delta recurrence and gated
    /// output norm) for `m_tokens` consecutive tokens, advancing the conv and recurrent state.
    ///
    /// The caller records the input projections into `bindings.raw` before this call and the
    /// output projection of `bindings.out_norm.out` after it; a compute barrier separates each
    /// dependent stage, and one is recorded at the end.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if a dimension does not fit the kernels' push constants or
    /// dispatch recording fails.
    pub fn record_batch(
        &self,
        cmd: &mut CommandStream,
        kernels: &KdaBatchKernels<'_>,
        bindings: &KdaBatchBindings<'_>,
        m_tokens: usize,
    ) -> flm_common::Result<()> {
        let tokens = to_u32(m_tokens, "token count")?;
        let heads = to_u32(self.num_heads, "head count")?;
        let head_dim = to_u32(self.head_dim, "head dim")?;
        let proj = to_u32(self.proj_dim, "projection dim")?;
        let rows = to_u32(m_tokens.saturating_mul(self.num_heads), "row count")?;

        let conv_params = ConvParams {
            channels: proj,
            seq_len: tokens,
        };
        let conv_dispatch = Dispatch::linear(proj.div_ceil(CONV_WORKGROUP_SIZE));
        let KdaBatchBindings {
            raw,
            conv,
            gate,
            ssm,
            out_norm,
        } = bindings;
        for (input, channel) in [(raw.q, conv.q), (raw.k, conv.k), (raw.v, conv.v)] {
            cmd.dispatch_with(
                kernels.short_conv1d_prefill,
                conv_dispatch,
                &channel.operands(input),
                bytemuck::bytes_of(&conv_params),
            )
            .compute()?;
        }
        let gating_params = KdaGatingParams {
            num_heads: heads,
            head_dim,
            lower_bound: self.lower_bound,
            use_softplus: u32::from(self.is_qwen),
        };
        cmd.dispatch_with(
            kernels.kda_gating,
            Dispatch::new(heads, tokens, 1),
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
        cmd.barrier_compute().compute()?;

        let norm_qk_params = KdaNormQkParams {
            num_heads: rows,
            head_dim,
            scale: self.scale,
            eps: KDA_L2_NORM_EPS,
            use_rms_norm: u32::from(self.is_qwen),
        };
        cmd.dispatch_with(
            kernels.kda_norm_qk,
            Dispatch::linear(rows),
            &[conv.q.out, conv.k.out],
            bytemuck::bytes_of(&norm_qk_params),
        )
        .compute()?;
        cmd.barrier_compute().compute()?;

        let scan_params = KdaParams {
            num_heads: heads,
            head_dim,
            seq_len: tokens,
        };
        let scan_bindings = [
            conv.q.out, conv.k.out, conv.v.out, gate.decay, gate.beta, ssm.state, ssm.out,
        ];
        let is_cpu = kernels
            .kda_chunk
            .as_any()
            .is::<flm_ops::device::cpu::CpuKernel>();
        if !is_cpu && kda_chunk_rows_supports(self.head_dim) {
            let device = std::sync::Arc::clone(cmd.device());
            let scan = get_or_compile_kda_chunk_rows_kernel(&device, kernels.dtype)?;
            cmd.dispatch_with(
                scan.as_ref(),
                Dispatch::new(heads, head_dim.div_ceil(KDA_CHUNK_ROWS_PER_WORKGROUP), 1),
                &scan_bindings,
                bytemuck::bytes_of(&scan_params),
            )
            .compute()?;
        } else {
            cmd.dispatch_with(
                kernels.kda_chunk,
                Dispatch::linear(heads),
                &scan_bindings,
                bytemuck::bytes_of(&scan_params),
            )
            .compute()?;
        }
        cmd.barrier_compute().compute()?;

        let norm_params = NormGatedParams {
            hidden_dim: head_dim,
            eps: self.o_norm.eps,
            use_silu: u32::from(self.uses_silu_output_gate()),
        };
        cmd.dispatch_with(
            kernels.rmsnorm_gated,
            Dispatch::linear(rows),
            &[ssm.out, out_norm.weight, raw.g, out_norm.out],
            bytemuck::bytes_of(&norm_params),
        )
        .compute()?;
        cmd.barrier_compute().compute()
    }
}
