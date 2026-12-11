//! Layer-0 Dense MLP module with `SwiGLU` activation and intermediate dimension 4608.

use flm_ops::{
    kernels::{
        SWIGLU_WORKGROUP_SIZE, SwigluDownProjParams, SwigluParams,
        elementwise::{geglu_inplace_cpu, swiglu_inplace_cpu},
    },
    registry::KernelRegistry,
};
use gpu_compute::{Binding, CommandStream, ComputeKernel, Dispatch};

use crate::modules::{
    ComputeResultExt, FusedLoraProjKernels, ProjBindings, ProjDispatch, linear::QuantLinear,
    lora::LoraDelta,
};

const ERR_INPUT_DIM_MISMATCH: &str = "Dense MLP input dimension mismatch";
const ERR_OUTPUT_DIM_MISMATCH: &str = "Dense MLP output dimension mismatch";
/// Gate elements per parallel chunk of the batched `SwiGLU`/`GeGLU` activation.
const ACTIVATION_CHUNK_ELEMS: usize = 16 * 1024;
/// [`SwigluParams::mode`] selecting `silu(gate) * up`.
const SWIGLU_MODE_SILU_MUL: u32 = 0;
/// [`SwigluParams::mode`] selecting `gelu_tanh(gate) * up` (`GeGLU`).
const SWIGLU_MODE_GEGLU_MUL: u32 = 2;
/// Maximum `intermediate_size` fused into `swiglu_down_packed` when `use_geglu` is active (`L195.A`).
pub const MAX_FUSED_GEGLU_INTERMEDIATE_FEATURES: u32 = 4_096;

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static MLP_GATE_UP_TLS: std::cell::Cell<(Vec<f32>, Vec<f32>)> =
        const { std::cell::Cell::new((Vec::new(), Vec::new())) };
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static MLP_FUSED_INTER_TLS: std::cell::Cell<Vec<f32>> =
        const { std::cell::Cell::new(Vec::new()) };
}

fn with_mlp_gate_up_scratch<R>(len: usize, f: impl FnOnce(&mut [f32], &mut [f32]) -> R) -> R {
    MLP_GATE_UP_TLS.with(|cell| {
        let (mut gate, mut up) = cell.take();
        if gate.len() < len {
            gate.resize(len, 0.0);
        }
        if up.len() < len {
            up.resize(len, 0.0);
        }
        let out = if let (Some(g_slice), Some(u_slice)) = (gate.get_mut(..len), up.get_mut(..len)) {
            f(g_slice, u_slice)
        } else {
            f(&mut [], &mut [])
        };
        cell.set((gate, up));
        out
    })
}

fn with_mlp_fused_inter_scratch<R>(len: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    MLP_FUSED_INTER_TLS.with(|cell| {
        let mut inter = cell.take();
        if inter.len() < len {
            inter.resize(len, 0.0);
        }
        let out = if let Some(slice) = inter.get_mut(..len) {
            f(slice)
        } else {
            f(&mut [])
        };
        cell.set(inter);
        out
    })
}

/// Kernel handles required to record a [`DenseMlp`] execution into a [`gpu_compute::CommandRecorder`].
#[derive(Debug, Clone, Copy)]
pub struct DenseMlpKernels<'a> {
    /// 4-bit GEMV decode kernel (`qmv_4bit`).
    pub qmv: &'a dyn ComputeKernel,
    /// Optional fused `RMSNorm + QMV` decode kernel (`rmsnorm_qmv`).
    pub rmsnorm_qmv: Option<&'a dyn ComputeKernel>,
    /// Stage-1 `LoRA` down-projection batch kernel (`ID_LORA_DOWN_BATCH`).
    pub lora_down_batch: &'a dyn ComputeKernel,
    /// Stage-2 fused 4-bit `QMV` + `LoRA` epilogue kernel (`ID_QMV_LORA_EPILOGUE`).
    pub qmv_lora_epilogue: &'a dyn ComputeKernel,
    /// Fused `SwiGLU` activation + down projection kernel (`swiglu_down_proj`).
    pub swiglu_down_proj: &'a dyn ComputeKernel,
    /// Unfused `SwiGLU` activation kernel (`swiglu`), used when `down_lora` is active.
    pub swiglu: &'a dyn ComputeKernel,
    /// `LoRA` down-projection kernel (`gemv_lora_a`).
    pub gemv_lora_a: &'a dyn ComputeKernel,
    /// `LoRA` up-projection kernel (`gemv_lora_b_add`).
    pub gemv_lora_b_add: &'a dyn ComputeKernel,
}

impl<'a> DenseMlpKernels<'a> {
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
}

impl<'a> From<&'a KernelRegistry> for DenseMlpKernels<'a> {
    fn from(registry: &'a KernelRegistry) -> Self {
        Self {
            qmv: registry.qmv_4bit.as_ref(),
            rmsnorm_qmv: Some(registry.rmsnorm_qmv.as_ref()),
            lora_down_batch: registry.lora_down_batch.as_ref(),
            qmv_lora_epilogue: registry.qmv_lora_epilogue.as_ref(),
            swiglu_down_proj: registry.swiglu_down_proj.as_ref(),
            swiglu: registry.swiglu.as_ref(),
            gemv_lora_a: registry.gemv_lora_a.as_ref(),
            gemv_lora_b_add: registry.gemv_lora_b_add.as_ref(),
        }
    }
}

/// The three quantised projections of a [`DenseMlp`], each with its optional `LoRA` delta.
#[derive(Debug, Clone, Copy)]
pub struct DenseMlpProjBindings<'a> {
    /// Gate projection ($hidden \to intermediate$).
    pub gate: ProjBindings<'a>,
    /// Up projection ($hidden \to intermediate$).
    pub up: ProjBindings<'a>,
    /// Down projection ($intermediate \to hidden$).
    pub down: ProjBindings<'a>,
}

/// Intermediate buffers a [`DenseMlp`] writes while recording.
#[derive(Debug, Clone, Copy)]
pub struct DenseMlpScratchBindings<'a> {
    /// Gate projection output ($intermediate\_size$); also receives the unfused `SwiGLU`
    /// product when `act_buf` is `None` on backends that allow aliased storage bindings.
    pub gate_buf: &'a dyn Binding,
    /// Up projection output ($intermediate\_size$).
    pub up_buf: &'a dyn Binding,
    /// Dedicated unfused activation output ($intermediate\_size$) for backends that forbid
    /// aliased storage bindings (`WebGPU`/`wgpu`), avoiding shadow-buffer pass splits.
    pub act_buf: Option<&'a dyn Binding>,
    /// Rank-sized `LoRA` intermediate, present when any projection carries a delta.
    pub lora_scratch: Option<&'a dyn Binding>,
}

/// Buffer bindings required to record a [`DenseMlp`] execution into a [`gpu_compute::CommandRecorder`].
#[derive(Debug)]
pub struct DenseMlpRecordBindings<'a> {
    /// Input activation vector $x$ ($hidden\_size$).
    pub in_x: &'a dyn Binding,
    /// Expert indices buffer (1 element containing 0 for dense MLP).
    pub expert_indices: &'a dyn Binding,
    /// Output buffer ($hidden\_size$).
    pub out_y: &'a dyn Binding,
    /// The gate, up and down projections.
    pub proj: DenseMlpProjBindings<'a>,
    /// Intermediate activations and `LoRA` scratch.
    pub scratch: DenseMlpScratchBindings<'a>,
}

/// Dense `SwiGLU` MLP for Layer 0 ($hidden \to intermediate \to hidden$).
#[derive(Debug, Clone)]
pub struct DenseMlp {
    /// Hidden dimension ($1536$).
    pub hidden_size: usize,
    /// Intermediate dimension ($4608$).
    pub intermediate_size: usize,
    /// Gating projection ($1536 \to 4608$).
    pub gate_proj: QuantLinear,
    /// Up projection ($1536 \to 4608$).
    pub up_proj: QuantLinear,
    /// Down projection ($4608 \to 1536$).
    pub down_proj: QuantLinear,
    /// Optional `LoRA` adapter for gate projection.
    pub gate_lora: Option<LoraDelta>,
    /// Optional `LoRA` adapter for up projection.
    pub up_lora: Option<LoraDelta>,
    /// Optional `LoRA` adapter for down projection.
    pub down_lora: Option<LoraDelta>,
    /// Whether to use `GeGLU` (`gelu_approx(gate) * up`) instead of `SwiGLU` (`silu(gate) * up`).
    pub use_geglu: bool,
    /// Optional clamped `SwiGLU` bound (`> 0.0` clamps `gate <= limit` and `up in [-limit, limit]`; `GigaChat-4`).
    pub swiglu_limit: f32,
}

/// Fast `PyTorch` tanh-approximate GELU: `0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`.
#[inline]
#[must_use]
pub fn gelu_approx_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEFF: f32 = 0.044_715;
    let inner = SQRT_2_OVER_PI * (x + COEFF * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// `(norm_prologue, accumulate_out, inline_clip)` options of the fused dense MLP recording path:
/// optional `(norm_weight, eps)` `RMSNorm` prologue, in-place output accumulate, and optional
/// inline Trap T1 `(dtype, clip_alpha, fire_counter)` guard.
pub(crate) type DenseEpilogueOptions<'a> = (
    Option<(&'a dyn Binding, f32)>,
    bool,
    Option<(flm_common::DType, Option<f32>, &'a dyn Binding)>,
);

impl DenseMlp {
    /// Create a new Dense MLP module.
    #[must_use]
    pub const fn new(gate_proj: QuantLinear, up_proj: QuantLinear, down_proj: QuantLinear) -> Self {
        Self {
            hidden_size: gate_proj.in_features,
            intermediate_size: gate_proj.out_features,
            gate_proj,
            up_proj,
            down_proj,
            gate_lora: None,
            up_lora: None,
            down_lora: None,
            use_geglu: false,
            swiglu_limit: 0.0,
        }
    }

    /// Enable or disable `GeGLU` (`gelu_approx(gate) * up`) activation.
    #[must_use]
    pub const fn with_geglu(mut self, use_geglu: bool) -> Self {
        self.use_geglu = use_geglu;
        self
    }

    /// Configure clamped `SwiGLU` threshold (`> 0.0` enables clamping; `0.0` disables).
    #[must_use]
    pub const fn with_swiglu_limit(mut self, swiglu_limit: f32) -> Self {
        self.swiglu_limit = swiglu_limit;
        self
    }

    /// Attach optional `LoRA` adapters to the dense projections.
    pub fn set_loras(
        &mut self,
        gate_lora: Option<LoraDelta>,
        up_lora: Option<LoraDelta>,
        down_lora: Option<LoraDelta>,
    ) {
        self.gate_lora = gate_lora;
        self.up_lora = up_lora;
        self.down_lora = down_lora;
    }

    /// Returns `true` if any dense projection has an active `LoRA` delta adapter.
    #[must_use]
    pub const fn has_active_lora(&self) -> bool {
        self.gate_lora.is_some() || self.up_lora.is_some() || self.down_lora.is_some()
    }

    /// Compute `SwiGLU` or `GeGLU` forward pass on CPU.
    ///
    /// Fallible single-token CPU forward pass propagating fused `qmm_glu` errors as [`flm_common::Result`].
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dimensions mismatch or the quantized GLU/GEMM kernel fails.
    pub fn try_forward(&self, x: &[f32], out: &mut [f32]) -> flm_common::Result<()> {
        if x.len() != self.hidden_size {
            return Err(flm_common::Error::InvalidShape(
                ERR_INPUT_DIM_MISMATCH.to_owned(),
            ));
        }
        if out.len() != self.hidden_size {
            return Err(flm_common::Error::InvalidShape(
                ERR_OUTPUT_DIM_MISMATCH.to_owned(),
            ));
        }
        if self.try_forward_fused_glu(x, 1, out)? {
            return Ok(());
        }
        self.forward_unfused_single(x, out);
        Ok(())
    }

    fn forward_unfused_single(&self, x: &[f32], out: &mut [f32]) {
        with_mlp_gate_up_scratch(self.intermediate_size, |gate, up| {
            QuantLinear::forward_group(
                [&self.gate_proj, &self.up_proj],
                x,
                1,
                [&mut *gate, &mut *up],
            );
            if let Some(ref lora) = self.gate_lora {
                lora.apply(x, gate);
            }
            if let Some(ref lora) = self.up_lora {
                lora.apply(x, up);
            }
            if self.use_geglu {
                geglu_inplace_cpu(gate, up);
            } else if self.swiglu_limit > 0.0 {
                let lim = self.swiglu_limit;
                for (g, &u) in gate.iter_mut().zip(up.iter()) {
                    *g = flm_ops::kernels::norm_lowrank_gated::clamped_swiglu_scalar(*g, u, lim);
                }
            } else {
                swiglu_inplace_cpu(gate, up);
            }
            self.down_proj.forward(gate, out);
            if let Some(ref lora) = self.down_lora {
                lora.apply(gate, out);
            }
        });
    }

    /// # Panics
    /// Panics if `x.len != self.hidden_size` or `out.len != self.hidden_size`.
    pub fn forward(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.hidden_size, "{ERR_INPUT_DIM_MISMATCH}");
        assert_eq!(out.len(), self.hidden_size, "{ERR_OUTPUT_DIM_MISMATCH}");
        match self.try_forward_fused_glu(x, 1, out) {
            Ok(true) => return,
            Ok(false) => {}
            Err(err) => {
                tracing::error!(error = %err, "DenseMlp fused GLU failed in forward; running unfused projections");
            }
        }
        self.forward_unfused_single(x, out);
    }

    /// Fallible batched `SwiGLU` or `GeGLU` forward pass on CPU propagating `qmm_glu` / `qmm` errors as [`flm_common::Result`].
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dimensions mismatch or quantized GEMM fails.
    pub fn try_forward_batch(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        out_batch: &mut [f32],
    ) -> flm_common::Result<()> {
        if x_batch.len() != num_tokens.saturating_mul(self.hidden_size) {
            return Err(flm_common::Error::InvalidShape(
                ERR_INPUT_DIM_MISMATCH.to_owned(),
            ));
        }
        if out_batch.len() != num_tokens.saturating_mul(self.hidden_size) {
            return Err(flm_common::Error::InvalidShape(
                ERR_OUTPUT_DIM_MISMATCH.to_owned(),
            ));
        }
        if num_tokens == 0 {
            return Ok(());
        }
        if num_tokens == 1 {
            return self.try_forward(x_batch, out_batch);
        }
        if self.try_forward_fused_glu(x_batch, num_tokens, out_batch)? {
            return Ok(());
        }
        self.forward_unfused_batch(x_batch, num_tokens, out_batch)
    }

    fn forward_unfused_batch(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        out_batch: &mut [f32],
    ) -> flm_common::Result<()> {
        let total_inter = num_tokens * self.intermediate_size;
        let mut gate = vec![0.0f32; total_inter];
        let mut up = vec![0.0f32; total_inter];

        QuantLinear::forward_group(
            [&self.gate_proj, &self.up_proj],
            x_batch,
            num_tokens,
            [&mut gate, &mut up],
        );
        if let Some(ref lora) = self.gate_lora {
            for (x_tok, g_tok) in x_batch
                .chunks_exact(self.hidden_size)
                .zip(gate.chunks_exact_mut(self.intermediate_size))
            {
                lora.apply(x_tok, g_tok);
            }
        }
        if let Some(ref lora) = self.up_lora {
            for (x_tok, u_tok) in x_batch
                .chunks_exact(self.hidden_size)
                .zip(up.chunks_exact_mut(self.intermediate_size))
            {
                lora.apply(x_tok, u_tok);
            }
        }

        let lim = self.swiglu_limit;
        let use_geglu = self.use_geglu;
        flm_common::parallel_scoped::scoped_chunks_mut(
            &mut gate,
            ACTIVATION_CHUNK_ELEMS,
            |chunk_idx, gate_chunk| {
                let up_start = chunk_idx * ACTIVATION_CHUNK_ELEMS;
                if let Some(up_chunk) = up.get(up_start..up_start + gate_chunk.len()) {
                    if use_geglu {
                        geglu_inplace_cpu(gate_chunk, up_chunk);
                    } else if lim > 0.0 {
                        for (g, &u) in gate_chunk.iter_mut().zip(up_chunk.iter()) {
                            *g = flm_ops::kernels::norm_lowrank_gated::clamped_swiglu_scalar(
                                *g, u, lim,
                            );
                        }
                    } else {
                        swiglu_inplace_cpu(gate_chunk, up_chunk);
                    }
                }
            },
        );

        self.down_proj
            .try_forward_batch_single_thread(&gate, num_tokens, out_batch)?;
        if let Some(ref lora) = self.down_lora {
            for (inter_tok, out_tok) in gate
                .chunks_exact(self.intermediate_size)
                .zip(out_batch.chunks_exact_mut(self.hidden_size))
            {
                lora.apply(inter_tok, out_tok);
            }
        }
        Ok(())
    }

    /// Compute batched `SwiGLU` or `GeGLU` forward pass on CPU across `num_tokens` tokens.
    ///
    /// # Panics
    /// Panics if `x_batch.len != num_tokens * self.hidden_size` or `out_batch.len != num_tokens * self.hidden_size`.
    pub fn forward_batch(&self, x_batch: &[f32], num_tokens: usize, out_batch: &mut [f32]) {
        assert_eq!(
            x_batch.len(),
            num_tokens.saturating_mul(self.hidden_size),
            "{ERR_INPUT_DIM_MISMATCH}"
        );
        assert_eq!(
            out_batch.len(),
            num_tokens.saturating_mul(self.hidden_size),
            "{ERR_OUTPUT_DIM_MISMATCH}"
        );
        if num_tokens == 0 {
            return;
        }
        if num_tokens == 1 {
            self.forward(x_batch, out_batch);
            return;
        }
        match self.try_forward_fused_glu(x_batch, num_tokens, out_batch) {
            Ok(true) => return,
            Ok(false) => {}
            Err(err) => {
                tracing::error!(error = %err, "DenseMlp fused GLU failed in forward_batch; running unfused projections");
            }
        }
        if let Err(err) = self.forward_unfused_batch(x_batch, num_tokens, out_batch) {
            tracing::error!(error = %err, "DenseMlp unfused batch down_proj failed; falling back to per-token forward");
            for (tok_in, tok_out) in x_batch
                .chunks_exact(self.hidden_size)
                .zip(out_batch.chunks_exact_mut(self.hidden_size))
            {
                self.forward_unfused_single(tok_in, tok_out);
            }
        }
    }

    /// Runs the whole MLP through [`flm_quant::Q4_0x8Matrix::qmm_glu`],
    /// [`flm_quant::Q4Tile4x8Matrix::qmm_glu`], or [`flm_quant::GgufTile4x8Matrix::qmm_glu`]
    /// when `gate`/`up` hold repacked tiles and no `LoRA` is attached.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if the fused `qmm_glu` kernel fails.
    pub fn try_forward_fused_glu(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        out_batch: &mut [f32],
    ) -> flm_common::Result<bool> {
        if self.has_active_lora() || self.swiglu_limit > 0.0 {
            return Ok(false);
        }
        let activation = if self.use_geglu {
            geglu_inplace_cpu
        } else {
            swiglu_inplace_cpu
        };
        let total_inter = num_tokens * self.intermediate_size;
        let mut finish_fused_glu = |inter: &[f32]| -> flm_common::Result<bool> {
            if num_tokens == 1 {
                flm_quant::matmul::record_qmv_invocations(2);
                self.down_proj.forward(inter, out_batch);
            } else {
                flm_quant::matmul::record_qmm_invocations(2);
                self.down_proj
                    .try_forward_batch_single_thread(inter, num_tokens, out_batch)?;
            }
            Ok(true)
        };
        with_mlp_fused_inter_scratch(total_inter, |inter| {
            if let (Some(gate), Some(up)) = (self.gate_proj.q4_0_tiles(), self.up_proj.q4_0_tiles())
            {
                flm_quant::Q4_0x8Matrix::qmm_glu(gate, up, x_batch, num_tokens, &activation, inter)
                    .map_err(|e| {
                        flm_common::Error::Compute(format!(
                            "fused Q4_0 gate/up failed in DenseMlp: {e}"
                        ))
                    })?;
                return finish_fused_glu(inter);
            }
            if let (Some(gate), Some(up)) = (
                self.gate_proj.affine4_bf16_tiles(),
                self.up_proj.affine4_bf16_tiles(),
            ) {
                flm_quant::Q4Tile4x8Matrix::qmm_glu(
                    gate,
                    up,
                    x_batch,
                    num_tokens,
                    &activation,
                    inter,
                )
                .map_err(|e| {
                    flm_common::Error::Compute(format!(
                        "fused Affine4Bf16 gate/up failed in DenseMlp: {e}"
                    ))
                })?;
                return finish_fused_glu(inter);
            }
            if let (Some(gate), Some(up)) = (self.gate_proj.gguf_tiles(), self.up_proj.gguf_tiles())
            {
                flm_quant::GgufTile4x8Matrix::qmm_glu(
                    gate,
                    up,
                    x_batch,
                    num_tokens,
                    &activation,
                    inter,
                )
                .map_err(|e| {
                    flm_common::Error::Compute(format!(
                        "fused GGUF gate/up failed in DenseMlp: {e}"
                    ))
                })?;
                return finish_fused_glu(inter);
            }
            Ok(false)
        })
    }

    fn record_gate_up(
        &self,
        cmd: &mut CommandStream,
        kernels: &DenseMlpKernels<'_>,
        bindings: &DenseMlpRecordBindings<'_>,
        (in_feat, inter_feat): (u32, u32),
        fused_gate_up: Option<(ProjBindings<'_>, &dyn Binding)>,
        norm_prologue: Option<(&dyn Binding, f32)>,
    ) -> flm_common::Result<()> {
        if let Some((gate_up_proj, gate_up_out)) = fused_gate_up
            && self.gate_lora.is_none()
            && self.up_lora.is_none()
            && bindings.proj.gate.lora.is_none()
            && bindings.proj.up.lora.is_none()
        {
            let fused = ProjDispatch {
                proj: gate_up_proj,
                lora: None,
                input: bindings.in_x,
                output: gate_up_out,
                in_features: in_feat,
                out_features: inter_feat.saturating_mul(2),
            };
            if let (Some((norm_w, eps)), Some(rmsnorm_qmv)) = (norm_prologue, kernels.rmsnorm_qmv) {
                return fused.record_rmsnorm_qmv(cmd, rmsnorm_qmv, norm_w, eps);
            }
            return ProjDispatch::record_fused_lora_proj_group(
                cmd,
                &kernels.fused_lora_kernels(),
                bindings.scratch.lora_scratch,
                core::slice::from_ref(&fused),
            );
        }
        let gate_up = [
            ProjDispatch {
                proj: bindings.proj.gate,
                lora: self.gate_lora.as_ref(),
                input: bindings.in_x,
                output: bindings.scratch.gate_buf,
                in_features: in_feat,
                out_features: inter_feat,
            },
            ProjDispatch {
                proj: bindings.proj.up,
                lora: self.up_lora.as_ref(),
                input: bindings.in_x,
                output: bindings.scratch.up_buf,
                in_features: in_feat,
                out_features: inter_feat,
            },
        ];
        ProjDispatch::record_fused_lora_proj_group(
            cmd,
            &kernels.fused_lora_kernels(),
            bindings.scratch.lora_scratch,
            &gate_up,
        )
    }

    fn try_record_non_affine4_fused_down(
        &self,
        cmd: &mut CommandStream,
        bindings: &DenseMlpRecordBindings<'_>,
        down_params: &SwigluDownProjParams,
        (in_feat, out_feat, inter_feat): (u32, u32, u32),
        (accumulate_out, is_cpu): (bool, bool),
        down_affine8_gs: Option<usize>,
    ) -> flm_common::Result<bool> {
        let scratch = bindings.scratch;
        let affine_bits_fused = !self.use_geglu
            && !accumulate_out
            && crate::model::graph_weights::affine_bits::try_record_dense_swiglu_down_affine_bits(
                cmd,
                bindings.proj.down.quant,
                (
                    scratch.gate_buf,
                    scratch.up_buf,
                    bindings.expert_indices,
                    bindings.out_y,
                ),
                (out_feat, inter_feat),
                self.swiglu_limit,
            )?;
        let affine8_fused = if !affine_bits_fused && !self.use_geglu && !is_cpu {
            if let Some(gs) = down_affine8_gs {
                crate::model::graph_weights::quant::affine8::register_affine8_compute_device(
                    cmd.device(),
                );
                let down_a8 =
                    crate::model::graph_weights::get_or_compile_swiglu_down_affine8_maybe_clamped(
                        cmd.device().as_ref(),
                        gs,
                        self.swiglu_limit > 0.0,
                    )?;
                let ops = bindings
                    .proj
                    .down
                    .quant
                    .swiglu_down_proj_operands_for_device(
                        false,
                        scratch.gate_buf,
                        scratch.up_buf,
                        bindings.expert_indices,
                        bindings.out_y,
                    );
                cmd.dispatch_with(
                    down_a8.as_ref(),
                    Dispatch::new(
                        crate::model::graph_weights::affine8_row_workgroups_x(in_feat),
                        1,
                        1,
                    ),
                    ops.as_slice(),
                    bytemuck::bytes_of(down_params),
                )
                .compute()?;
                true
            } else {
                false
            }
        } else {
            false
        };
        if affine_bits_fused || affine8_fused {
            cmd.barrier_compute().compute()?;
        }
        Ok(affine_bits_fused || affine8_fused)
    }

    fn record_glu_activation(
        &self,
        cmd: &mut CommandStream,
        kernels: &DenseMlpKernels<'_>,
        (gate_buf, up_buf, act_buf): (&dyn Binding, &dyn Binding, &dyn Binding),
        inter_feat: u32,
    ) -> flm_common::Result<()> {
        if self.swiglu_limit > 0.0 {
            let clamped_kernel =
                crate::modules::norm::get_or_compile_clamped_swiglu_kernel(cmd.device())?;
            flm_ops::kernels::norm_lowrank_gated::record_clamped_swiglu(
                cmd,
                clamped_kernel.as_ref(),
                &flm_ops::kernels::norm_lowrank_gated::ClampedSwigluBindings {
                    in_gate: gate_buf,
                    in_up: up_buf,
                    out_y: act_buf,
                },
                inter_feat as usize,
                self.swiglu_limit,
            )?;
        } else {
            let glu_mode = if self.use_geglu {
                SWIGLU_MODE_GEGLU_MUL
            } else {
                SWIGLU_MODE_SILU_MUL
            };
            let glu_params = SwigluParams {
                num_elements: inter_feat,
                mode: glu_mode,
            };
            cmd.dispatch_with(
                kernels.swiglu,
                Dispatch::linear(inter_feat.div_ceil(SWIGLU_WORKGROUP_SIZE)),
                &[gate_buf, up_buf, act_buf],
                bytemuck::bytes_of(&glu_params),
            )
            .compute()?;
        }
        cmd.barrier_compute().compute()
    }

    fn record_down_proj(
        &self,
        cmd: &mut CommandStream,
        kernels: &DenseMlpKernels<'_>,
        bindings: &DenseMlpRecordBindings<'_>,
        in_feat: u32,
        inter_feat: u32,
        accumulate_out: bool,
    ) -> flm_common::Result<()> {
        let out_feat = if accumulate_out {
            in_feat | flm_ops::kernels::qgemm::SWIGLU_DOWN_ACCUMULATE_OUT_FLAG
        } else {
            in_feat
        };
        let down_params = SwigluDownProjParams {
            out_features: out_feat,
            in_features: inter_feat,
            num_experts: flm_ops::kernels::qgemm::SINGLE_MATRIX_STACK_COUNT,
            slot_stride_words: 0,
            proj_w_offset_words: 0,
            proj_s_offset_bytes: 0,
            proj_b_offset_bytes: 0,
            window_base_slot: flm_ops::kernels::qgemm::FLAT_LAYOUT_WINDOW_BASE_SLOT,
            window_slot_count: flm_ops::kernels::qgemm::FLAT_LAYOUT_WINDOW_SLOT_COUNT,
            overflow_slot_idx: flm_ops::kernels::qgemm::SINGLE_MATRIX_STACK_COUNT,
            swiglu_limit: self.swiglu_limit,
            reserved_align: 0,
        };
        let scratch = bindings.scratch;
        let act_buf = scratch.act_buf.unwrap_or(scratch.gate_buf);

        let down_is_kquant =
            crate::model::graph_weights::lookup_kquant_buffer_scheme(bindings.proj.down.quant.w_q)
                .is_some();
        let down_affine8_gs = crate::model::graph_weights::lookup_affine8_buffer_group_size(
            bindings.proj.down.quant.w_q,
        );
        let has_down_lora = self.down_lora.is_some() || bindings.proj.down.lora.is_some();
        let is_non_affine4 =
            crate::model::graph_weights::is_non_affine4_weight_buffer(bindings.proj.down.quant.w_q);
        let is_cpu = cmd
            .device()
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_some();
        let non_a4_fused = self.try_record_non_affine4_fused_down(
            cmd,
            bindings,
            &down_params,
            (in_feat, out_feat, inter_feat),
            (accumulate_out, is_cpu),
            down_affine8_gs,
        )?;
        let packed_fused = non_a4_fused
            || (!is_non_affine4
                && (!self.use_geglu
                    || (!has_down_lora && inter_feat <= MAX_FUSED_GEGLU_INTERMEDIATE_FEATURES))
                && super::dense_down_fused::try_record_swiglu_down_packed_with_clamp(
                    cmd,
                    super::dense_down_fused::SwigluDownPackedDispatch {
                        dtype: flm_common::DType::F32,
                        gate: scratch.gate_buf,
                        up: scratch.up_buf,
                        out_y: bindings.out_y,
                        fire_counter: bindings.expert_indices,
                        down_quant: bindings.proj.down.quant,
                        out_features: in_feat,
                        in_features: inter_feat,
                        accumulate: accumulate_out,
                        clip_alpha: None,
                        emit_barrier: true,
                    },
                    self.use_geglu,
                    self.swiglu_limit,
                )?);
        if packed_fused && !has_down_lora {
            return Ok(());
        }
        if !packed_fused
            && (self.swiglu_limit > 0.0 || self.use_geglu || (down_is_kquant && !accumulate_out))
        {
            self.record_glu_activation(
                cmd,
                kernels,
                (scratch.gate_buf, scratch.up_buf, act_buf),
                inter_feat,
            )?;
            let down_site = [ProjDispatch {
                proj: bindings.proj.down,
                lora: self.down_lora.as_ref(),
                input: act_buf,
                output: bindings.out_y,
                in_features: inter_feat,
                out_features: out_feat,
            }];
            return ProjDispatch::record_fused_lora_proj_group(
                cmd,
                &kernels.fused_lora_kernels(),
                scratch.lora_scratch,
                &down_site,
            );
        }

        if !packed_fused {
            if is_non_affine4 && !is_cpu {
                return Err(flm_common::Error::Config(
                    "non-Affine4 DenseMlp down_proj cannot fall back to 4-bit swiglu_down_proj"
                        .to_owned(),
                ));
            }
            let ops = bindings
                .proj
                .down
                .quant
                .swiglu_down_proj_operands_for_device(
                    is_cpu,
                    scratch.gate_buf,
                    scratch.up_buf,
                    bindings.expert_indices,
                    bindings.out_y,
                );
            let down_fb;
            let down_kern: &dyn ComputeKernel = if !is_cpu && ops.as_slice().len() == 6 {
                let dtype =
                    crate::modules::bindings::kernel_activation_dtype(kernels.swiglu_down_proj);
                down_fb = flm_ops::kernels::qgemm::get_or_compile_packed_qgemv_fallback(
                    cmd.device(),
                    dtype,
                    u32::try_from(self.down_proj.group_size).unwrap_or(64),
                    flm_ops::kernels::qgemm::PackedFallbackKind::SwigluDownProj,
                )?;
                down_fb.as_ref()
            } else {
                kernels.swiglu_down_proj
            };
            let wgs_x = flm_ops::kernels::qgemm::swiglu_down_proj_workgroups_x(
                down_kern.workgroup_size()[0],
                in_feat,
                inter_feat,
            );
            cmd.dispatch_with(
                down_kern,
                Dispatch::new(wgs_x, 1, 1),
                ops.as_slice(),
                bytemuck::bytes_of(&down_params),
            )
            .compute()?;

            cmd.barrier_compute().compute()?;
        }

        if self.down_lora.is_none() && bindings.proj.down.lora.is_none() {
            return Ok(());
        }

        // The down delta reads the SwiGLU product, which the fused kernel never materialises:
        // recompute it into `act_buf` with the unfused (or clamped) kernel, then apply the delta.
        if self.swiglu_limit > 0.0 {
            let clamped_kernel =
                crate::modules::norm::get_or_compile_clamped_swiglu_kernel(cmd.device())?;
            flm_ops::kernels::norm_lowrank_gated::record_clamped_swiglu(
                cmd,
                clamped_kernel.as_ref(),
                &flm_ops::kernels::norm_lowrank_gated::ClampedSwigluBindings {
                    in_gate: scratch.gate_buf,
                    in_up: scratch.up_buf,
                    out_y: act_buf,
                },
                inter_feat as usize,
                self.swiglu_limit,
            )?;
        } else {
            let swiglu_params = SwigluParams {
                num_elements: inter_feat,
                mode: SWIGLU_MODE_SILU_MUL,
            };
            let swiglu_grid = inter_feat.div_ceil(SWIGLU_WORKGROUP_SIZE);
            cmd.dispatch_with(
                kernels.swiglu,
                Dispatch::linear(swiglu_grid),
                &[scratch.gate_buf, scratch.up_buf, act_buf],
                bytemuck::bytes_of(&swiglu_params),
            )
            .compute()?;
        }

        cmd.barrier_compute().compute()?;

        ProjDispatch {
            proj: bindings.proj.down,
            lora: self.down_lora.as_ref(),
            input: act_buf,
            output: bindings.out_y,
            in_features: inter_feat,
            out_features: in_feat,
        }
        .record_lora(
            cmd,
            kernels.gemv_lora_a,
            kernels.gemv_lora_b_add,
            scratch.lora_scratch,
        )
    }

    /// Record GPU execution for Layer 0 Dense `SwiGLU` MLP:
    /// gate/up QMV projections -> compute barrier -> fused `swiglu_down_proj` -> residual barrier.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording or barrier submission fails.
    pub fn record(
        &self,
        cmd: &mut CommandStream,
        kernels: &DenseMlpKernels<'_>,
        bindings: &DenseMlpRecordBindings<'_>,
    ) -> flm_common::Result<()> {
        self.record_with_fused_gate_up(cmd, kernels, bindings, None)
    }

    /// Record GPU execution for Dense MLP with an optional concatenated `[gate; up]` projection view.
    pub(crate) fn record_with_fused_gate_up(
        &self,
        cmd: &mut CommandStream,
        kernels: &DenseMlpKernels<'_>,
        bindings: &DenseMlpRecordBindings<'_>,
        fused_gate_up: Option<(ProjBindings<'_>, &dyn Binding)>,
    ) -> flm_common::Result<()> {
        self.record_with_fused_gate_up_and_norm(cmd, kernels, bindings, fused_gate_up, None, false)
    }

    /// Record GPU execution for Dense MLP with optional fused `RMSNorm + QMV` prologue and in-place output accumulate.
    pub(crate) fn record_with_fused_gate_up_and_norm(
        &self,
        cmd: &mut CommandStream,
        kernels: &DenseMlpKernels<'_>,
        bindings: &DenseMlpRecordBindings<'_>,
        fused_gate_up: Option<(ProjBindings<'_>, &dyn Binding)>,
        norm_prologue: Option<(&dyn Binding, f32)>,
        accumulate_out: bool,
    ) -> flm_common::Result<()> {
        let fused_clip = self.record_with_fused_gate_up_norm_and_clip(
            cmd,
            kernels,
            bindings,
            fused_gate_up,
            (norm_prologue, accumulate_out, None),
        )?;
        debug_assert!(!fused_clip);
        Ok(())
    }

    /// Record GPU execution for Dense MLP with optional fused `RMSNorm + QMV` prologue, in-place
    /// accumulate, and optional inline Trap T1 clip/NaN guard (`true` when clip was fused inline).
    pub(crate) fn record_with_fused_gate_up_norm_and_clip(
        &self,
        cmd: &mut CommandStream,
        kernels: &DenseMlpKernels<'_>,
        bindings: &DenseMlpRecordBindings<'_>,
        fused_gate_up: Option<(ProjBindings<'_>, &dyn Binding)>,
        (norm_prologue, accumulate_out, inline_clip): DenseEpilogueOptions<'_>,
    ) -> flm_common::Result<bool> {
        let in_feat = u32::try_from(self.hidden_size)
            .map_err(|e| flm_common::Error::Config(format!("hidden_size overflow: {e}")))?;
        let inter_feat = u32::try_from(self.intermediate_size)
            .map_err(|e| flm_common::Error::Config(format!("intermediate_size overflow: {e}")))?;

        self.record_gate_up(
            cmd,
            kernels,
            bindings,
            (in_feat, inter_feat),
            fused_gate_up,
            norm_prologue,
        )?;
        if accumulate_out
            && self.down_lora.is_none()
            && bindings.proj.down.lora.is_none()
            && let Some((dtype, clip_alpha, fire_counter)) = inline_clip
            && super::dense_down_fused::try_record_dense_down_inplace(
                cmd,
                super::dense_down_fused::SwigluDownPackedDispatch {
                    dtype,
                    gate: bindings.scratch.gate_buf,
                    up: bindings.scratch.up_buf,
                    out_y: bindings.out_y,
                    fire_counter,
                    down_quant: bindings.proj.down.quant,
                    out_features: in_feat,
                    in_features: inter_feat,
                    accumulate: true,
                    clip_alpha,
                    emit_barrier: true,
                },
                self.use_geglu,
            )?
        {
            return Ok(true);
        }
        self.record_down_proj(cmd, kernels, bindings, in_feat, inter_feat, accumulate_out)?;
        Ok(false)
    }
}
