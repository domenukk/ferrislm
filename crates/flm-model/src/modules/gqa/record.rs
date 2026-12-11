//! GPU command recording methods and bindings for Grouped-Query Attention (GQA/MHA/MQA).

use std::{mem::size_of, sync::Arc};

use flm_common::{DType, spec::RopeStyle};
use flm_ops::{
    kernels::{
        ELEMENTWISE_WORKGROUP_SIZE, attention_gqa::GqaParams, elementwise::ElementwiseParams,
        rope::RopeParams,
    },
    registry::KernelRegistry,
};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, ComputeKernel, Dispatch, KernelId, PerDevice,
};

use super::rope_cache::rope_table_kernel;
pub(crate) use super::rope_cache::{DeviceInvFreqs, DeviceQkvBiases};
use crate::modules::{
    ComputeResultExt, FusedLoraProjKernels, ProjBindings, ProjDispatch,
    device_kernel_cache::{CachedKernel, get_or_compile_per_device},
    dim_to_f32,
    gqa::{GqaAttention, cache::GqaKvPrecision},
    norm::RmsNorm,
};

const NORM_Q: &str = "q_norm";
const NORM_K: &str = "k_norm";

/// Sequence length threshold at or above which `GqaAttention::record_decode` dispatches
/// `gqa_decode_splitk_kernel` with head-group KV sharing (`workgroups_x == num_kv_heads`).
pub const SPLITK_DECODE_SEQ_THRESHOLD: usize = 256;

/// High bit on `sliding_window` signaling head-group KV sharing (`workgroups_x == num_kv_heads`)
/// to `gqa_core.tmpl.wgsl` (`gqa_decode_kv_group`).
pub use flm_ops::kernels::attention_gqa::GQA_HEAD_GROUP_FLAG;

/// Largest `num_heads / num_kv_heads` ratio the grouped decode kernel keeps in registers
/// (`GQA_MAX_GROUP_RATIO` in `gqa_core.tmpl.wgsl`).
const GQA_GROUP_MAX_RATIO: usize = 8;

/// Largest head dimension the grouped decode kernel covers (`head_dim <= 256` with `2` elements/lane
/// in `gqa_core.tmpl.wgsl`); it requires [`GQA_GROUP_WORKGROUP_SIZE_U32`] threads per workgroup (`L188.E`).
const GQA_GROUP_MAX_HEAD_DIM: usize = 256;
/// Required workgroup size (`128` lanes) for grouped KV-head decode in `gqa_core.tmpl.wgsl`.
const GQA_GROUP_WORKGROUP_SIZE_U32: u32 = 128;

/// Kernel identifier for Split-K GQA decode (`L110.I.1`).
pub const ID_GQA_DECODE_SPLITK_KERNEL: KernelId = KernelId::new("gqa_decode_splitk_kernel");

/// Push constants of the `kv_pack` kernels: pack `num_elements` `f32` values into cache words
/// starting at word `out_word_offset`.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct PackKvParams {
    pub(crate) num_elements: u32,
    pub(crate) out_word_offset: u32,
}

/// `@workgroup_size` of the `kv_pack` kernels: one invocation per packed output word.
pub(crate) const PACK_KV_WORKGROUP_SIZE: u32 = 64;

/// Compile (or fetch from the per-device cache) the `kv_pack` kernel packing `f32` keys or values
/// into a `Bf16`, `Fp8E4m3`, or `Q4_0` cache (`L180.C`).
pub(crate) fn get_or_compile_pack_kernel(
    device: &Arc<dyn ComputeDevice>,
    precision: GqaKvPrecision,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    use flm_ops::kernels::kv_precision::{KvPackMode, compile_kv_pack_kernel};
    static CACHE_BF16: PerDevice<CachedKernel> = PerDevice::new();
    static CACHE_FP8: PerDevice<CachedKernel> = PerDevice::new();
    static CACHE_Q4_0: PerDevice<CachedKernel> = PerDevice::new();
    let (cache, mode) = match precision {
        GqaKvPrecision::Bf16 => (&CACHE_BF16, KvPackMode::Bf16),
        GqaKvPrecision::Fp8E4m3 => (&CACHE_FP8, KvPackMode::Fp8E4m3),
        GqaKvPrecision::Q4_0 => (&CACHE_Q4_0, KvPackMode::Q4_0),
        _ => {
            return Err(flm_common::Error::Config(
                "unsupported precision for pack kernel".to_owned(),
            ));
        }
    };
    get_or_compile_per_device(cache, device, || {
        compile_kv_pack_kernel(device.as_ref(), mode, false)
    })
}

/// Positional parameters for recording a GQA decode step.
#[derive(Debug, Clone, Copy)]
pub struct GqaRecordParams {
    /// Token position for rotary position embeddings and cache insertion.
    pub pos: usize,
    /// Total sequence length in the KV cache including the current token.
    pub seq_len: usize,
    /// Maximum sequence length allocated in the device KV cache.
    pub max_seq_len: usize,
    /// Explicit cache storage precision (required to disambiguate `WhtKv4` from `Q4_0`, which share `36 B / 64 elems`).
    pub cache_precision: Option<GqaKvPrecision>,
}

/// Layer-level fusion options for single-token GQA decode recording.
#[derive(Clone, Copy, Default)]
pub(crate) struct GqaLayerFusion<'a> {
    /// Optional fused `RMSNorm + QMV` input norm weight and epsilon.
    pub norm_prologue: Option<(&'a dyn Binding, f32)>,
    /// Whether `o_proj` accumulates in-place (`out_y += o_proj(...)`) onto the residual buffer.
    pub accumulate_out: bool,
    /// Optional pre-uploaded per-head attention sinks buffer owned by [`crate::model::graph_weights::GqaWeights`].
    pub attn_sinks: Option<&'a dyn Binding>,
    /// Optional pre-uploaded additive `o_proj` bias buffer owned by [`crate::model::graph_weights::GqaWeights`].
    pub o_bias: Option<&'a dyn Binding>,
}

/// Kernel handles required to record a [`GqaAttention`] execution into a [`gpu_compute::CommandRecorder`].
#[derive(Debug, Clone)]
pub struct GqaRecordKernels<'a> {
    /// 4-bit GEMV decode kernel (`qmv_4bit`).
    pub qmv: &'a dyn ComputeKernel,
    /// Optional fused `RMSNorm + QMV` decode kernel (`rmsnorm_qmv`).
    pub rmsnorm_qmv: Option<&'a dyn ComputeKernel>,
    /// Stage-1 `LoRA` down-projection batch kernel (`ID_LORA_DOWN_BATCH`).
    pub lora_down_batch: &'a dyn ComputeKernel,
    /// Stage-2 fused 4-bit `QMV` + `LoRA` epilogue kernel (`ID_QMV_LORA_EPILOGUE`).
    pub qmv_lora_epilogue: &'a dyn ComputeKernel,
    /// `RMSNorm` kernel (`rmsnorm`).
    pub rmsnorm: &'a dyn ComputeKernel,
    /// In-place `RMSNorm` kernel (`rmsnorm_inplace`) for per-head Q/K norm without storage aliasing.
    pub rmsnorm_inplace: &'a dyn ComputeKernel,
    /// Elementwise addition kernel (`add`) for optional Q/K/V biases (`GqaSpec::qkv_bias`).
    pub add: &'a dyn ComputeKernel,
    /// `RoPE` kernel (interleaved or neox layout) with the registry's built-in frequencies.
    pub rope: &'a dyn ComputeKernel,
    /// Registry handle of [`GqaRecordKernels::rope`], retained alongside the borrowed reference;
    /// table-driven `RoPE` kernels are cached separately by `rope_table_kernel` in
    /// [`PerDevice`]-backed `CachedKernel` slots keyed by `(device, dtype, layout)`.
    pub rope_registry: &'a Arc<dyn ComputeKernel>,
    /// Activation dtype of the registry kernels.
    pub dtype: DType,
    /// GQA single-token decode attention kernel (`gqa_decode`).
    pub gqa_decode: &'a dyn ComputeKernel,
    /// GQA decode attention kernel with `KvPrecision::Bf16` cache (`gqa_decode_bf16`).
    pub gqa_decode_bf16: &'a dyn ComputeKernel,
    /// GQA decode attention kernel with `KvPrecision::Fp8E4m3` / `Q8_0` / `Q4_0` cache (`gqa_decode_fp8_e4m3`).
    pub gqa_decode_fp8_e4m3: &'a dyn ComputeKernel,
    /// Registry handle for `gqa_decode`, used to build a lazy Split-K proxy only when `seq_len >= SPLITK_DECODE_SEQ_THRESHOLD`.
    pub gqa_decode_registry: &'a Arc<dyn ComputeKernel>,
    /// Registry handle for `gqa_decode_bf16`, used to build a lazy Split-K proxy.
    pub gqa_decode_bf16_registry: &'a Arc<dyn ComputeKernel>,
    /// Registry handle for `gqa_decode_fp8_e4m3`, used to build a lazy Split-K proxy.
    pub gqa_decode_fp8_registry: &'a Arc<dyn ComputeKernel>,
    /// GQA multi-token prefill kernel (`gqa_prefill`).
    pub gqa_prefill: &'a dyn ComputeKernel,
    /// Output gate kernel (`gate_head`).
    pub gate_head: &'a dyn ComputeKernel,
    /// `LoRA` down-projection kernel (`gemv_lora_a`).
    pub gemv_lora_a: &'a dyn ComputeKernel,
    /// `LoRA` up-projection kernel (`gemv_lora_b_add`).
    pub gemv_lora_b_add: &'a dyn ComputeKernel,
}

impl<'a> GqaRecordKernels<'a> {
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

    /// Build [`GqaRecordKernels`] from a [`KernelRegistry`], selecting the `RoPE` kernel for `rope_style`.
    #[must_use]
    pub fn from_registry(registry: &'a KernelRegistry, rope_style: RopeStyle) -> Self {
        let rope_registry = match rope_style {
            RopeStyle::Interleaved => &registry.rope_interleaved,
            RopeStyle::Neox => &registry.rope_neox,
        };
        Self {
            qmv: registry.qmv_4bit.as_ref(),
            rmsnorm_qmv: Some(registry.rmsnorm_qmv.as_ref()),
            lora_down_batch: registry.lora_down_batch.as_ref(),
            qmv_lora_epilogue: registry.qmv_lora_epilogue.as_ref(),
            rmsnorm: registry.rmsnorm.as_ref(),
            rmsnorm_inplace: registry.rmsnorm_inplace.as_ref(),
            add: registry.add.as_ref(),
            rope: rope_registry.as_ref(),
            rope_registry,
            dtype: registry.dtype,
            gqa_decode: registry.gqa_decode.as_ref(),
            gqa_decode_bf16: registry.gqa_decode_bf16.as_ref(),
            gqa_decode_fp8_e4m3: registry.gqa_decode_fp8_e4m3.as_ref(),
            gqa_decode_registry: &registry.gqa_decode,
            gqa_decode_bf16_registry: &registry.gqa_decode_bf16,
            gqa_decode_fp8_registry: &registry.gqa_decode_fp8_e4m3,
            gqa_prefill: registry.gqa_prefill.as_ref(),
            gate_head: registry.gate_head.as_ref(),
            gemv_lora_a: registry.gemv_lora_a.as_ref(),
            gemv_lora_b_add: registry.gemv_lora_b_add.as_ref(),
        }
    }
}

impl<'a> From<&'a KernelRegistry> for GqaRecordKernels<'a> {
    fn from(registry: &'a KernelRegistry) -> Self {
        Self::from_registry(registry, RopeStyle::Interleaved)
    }
}

/// The four quantised projections of a GQA block, each with its optional `LoRA` delta.
#[derive(Debug, Clone, Copy)]
pub struct GqaProjBindings<'a> {
    /// Query projection ($hidden\_size \to q\_proj.out\_features$).
    pub q: ProjBindings<'a>,
    /// Key projection ($hidden\_size \to num\_kv\_heads \times head\_dim$).
    pub k: ProjBindings<'a>,
    /// Value projection ($hidden\_size \to num\_kv\_heads \times head\_dim$).
    pub v: ProjBindings<'a>,
    /// Output projection ($num\_heads \times head\_dim \to hidden\_size$).
    pub o: ProjBindings<'a>,
}

/// Per-token scratch buffers written and read while recording one GQA step.
#[derive(Debug, Clone, Copy)]
pub struct GqaScratchBindings<'a> {
    /// Query projection output ($q\_proj.out\_features$).
    pub q: &'a dyn Binding,
    /// Key projection output ($num\_kv\_heads \times head\_dim$).
    pub k: &'a dyn Binding,
    /// Value projection output ($num\_kv\_heads \times head\_dim$).
    pub v: &'a dyn Binding,
    /// Attention output before the output projection ($num\_heads \times head\_dim$).
    pub attn_out: &'a dyn Binding,
}

/// The device KV cache of one GQA layer and its key/value halves.
#[derive(Debug, Clone, Copy)]
pub struct GqaCacheBindings<'a> {
    /// Full KV cache buffer ($2 \times max\_seq\_len \times num\_kv\_heads \times head\_dim$).
    pub kv_cache: &'a dyn Binding,
    /// Key half of the cache ($max\_seq\_len \times num\_kv\_heads \times head\_dim$).
    pub k_slice: &'a dyn Binding,
    /// Value half of the cache ($max\_seq\_len \times num\_kv\_heads \times head\_dim$).
    pub v_slice: &'a dyn Binding,
}

/// Optional per-head `RMSNorm` scales applied to `q` and `k` before `RoPE`.
#[derive(Debug, Clone, Copy, Default)]
pub struct GqaNormBindings<'a> {
    /// Q-head norm scale ($head\_dim$).
    pub q: Option<&'a dyn Binding>,
    /// K-head norm scale ($head\_dim$).
    pub k: Option<&'a dyn Binding>,
}

/// Buffer bindings required to record a [`GqaAttention`] execution into a [`gpu_compute::CommandRecorder`].
#[derive(Debug)]
pub struct GqaRecordBindings<'a> {
    /// Input activation vector $x$ ($hidden\_size$).
    pub in_x: &'a dyn Binding,
    /// Output buffer ($hidden\_size$).
    pub out_y: &'a dyn Binding,
    /// Quantised projections with their `LoRA` deltas.
    pub proj: GqaProjBindings<'a>,
    /// Per-token scratch buffers.
    pub scratch: GqaScratchBindings<'a>,
    /// Device KV cache and its key/value halves.
    pub cache: GqaCacheBindings<'a>,
    /// Optional Q/K per-head `RMSNorm` weight bindings.
    pub norm: GqaNormBindings<'a>,
    /// Intermediate `LoRA` rank buffer ($max\_rank$) when any projection has an active `LoRA` delta.
    pub lora_scratch: Option<&'a dyn Binding>,
}

/// Pair up an optional [`RmsNorm`] module and its matching weight binding.
pub(super) fn head_norm<'a>(
    label: &'static str,
    norm: Option<&RmsNorm>,
    binding: Option<&'a dyn Binding>,
) -> flm_common::Result<Option<(f32, &'a dyn Binding)>> {
    match (norm, binding) {
        (Some(n), Some(b)) => Ok(Some((n.eps, b))),
        (None, None) => Ok(None),
        (Some(_), None) => Err(flm_common::Error::Config(format!(
            "GQA module has {label} but GqaNormBindings::{label} is None"
        ))),
        (None, Some(_)) => Err(flm_common::Error::Config(format!(
            "GqaNormBindings::{label} is Some(_) but GQA module has no {label}"
        ))),
    }
}

/// Infer the active [`GqaKvPrecision`] of `bindings.cache.k_slice` from its physical byte capacity
/// relative to `max_seq_len * kv_dim`.
const fn detect_cache_precision(k_slice_bytes: usize, max_elements: usize) -> GqaKvPrecision {
    if max_elements == 0 {
        return GqaKvPrecision::F32;
    }
    if k_slice_bytes == GqaKvPrecision::Bf16.bytes_for_elements(max_elements) {
        GqaKvPrecision::Bf16
    } else if k_slice_bytes == GqaKvPrecision::Q8_0.bytes_for_elements(max_elements) {
        GqaKvPrecision::Q8_0
    } else if k_slice_bytes == GqaKvPrecision::Fp8E4m3.bytes_for_elements(max_elements) {
        GqaKvPrecision::Fp8E4m3
    } else if k_slice_bytes == GqaKvPrecision::Q4_0.bytes_for_elements(max_elements) {
        GqaKvPrecision::Q4_0
    } else {
        GqaKvPrecision::F32
    }
}

impl GqaAttention {
    /// `true` when GPU decode attends each KV head's query-head group in one workgroup
    /// (`gqa_decode_kv_group`, K/V read once per group): the ratio (`<= 8`) and head dimension
    /// (`<= 256`) fit the grouped kernel's register layout (`L188.E`).
    pub(super) fn uses_grouped_decode(&self, workgroup_size: u32) -> bool {
        self.num_heads
            .checked_div(self.num_kv_heads)
            .is_some_and(|ratio| ratio <= GQA_GROUP_MAX_RATIO)
            && self.head_dim <= GQA_GROUP_MAX_HEAD_DIM
            && workgroup_size == GQA_GROUP_WORKGROUP_SIZE_U32
    }

    fn record_qkv_projections(
        &self,
        cmd: &mut CommandStream,
        kernels: &GqaRecordKernels<'_>,
        bindings: &GqaRecordBindings<'_>,
        fused_qkv: Option<(ProjBindings<'_>, &dyn Binding)>,
        norm_prologue: Option<(&dyn Binding, f32)>,
    ) -> flm_common::Result<()> {
        let in_feat = u32::try_from(self.hidden_size)
            .map_err(|e| flm_common::Error::Config(format!("hidden_size overflow: {e}")))?;
        let q_out_feat = u32::try_from(self.q_proj.out_features)
            .map_err(|e| flm_common::Error::Config(format!("q_proj.out_features overflow: {e}")))?;
        let kv_dim = u32::try_from(self.num_kv_heads * self.head_dim)
            .map_err(|e| flm_common::Error::Config(format!("kv_dim overflow: {e}")))?;
        let lora_kernels = kernels.fused_lora_kernels();

        if let Some((qkv_proj, qkv_out)) = fused_qkv
            && !self.has_active_lora()
            && bindings.proj.q.lora.is_none()
            && bindings.proj.k.lora.is_none()
            && bindings.proj.v.lora.is_none()
        {
            let total_out = q_out_feat.saturating_add(kv_dim.saturating_mul(2));
            let fused = ProjDispatch {
                proj: qkv_proj,
                lora: None,
                input: bindings.in_x,
                output: qkv_out,
                in_features: in_feat,
                out_features: total_out,
            };
            if let (Some((norm_w, eps)), Some(rmsnorm_qmv)) = (norm_prologue, kernels.rmsnorm_qmv) {
                fused.record_rmsnorm_qmv(cmd, rmsnorm_qmv, norm_w, eps)?;
            } else {
                ProjDispatch::record_fused_lora_proj_group(
                    cmd,
                    &lora_kernels,
                    bindings.lora_scratch,
                    core::slice::from_ref(&fused),
                )?;
            }
        } else {
            let group = [
                ProjDispatch {
                    proj: bindings.proj.q,
                    lora: self.q_lora.as_ref(),
                    input: bindings.in_x,
                    output: bindings.scratch.q,
                    in_features: in_feat,
                    out_features: q_out_feat,
                },
                ProjDispatch {
                    proj: bindings.proj.k,
                    lora: self.k_lora.as_ref(),
                    input: bindings.in_x,
                    output: bindings.scratch.k,
                    in_features: in_feat,
                    out_features: kv_dim,
                },
                ProjDispatch {
                    proj: bindings.proj.v,
                    lora: self.v_lora.as_ref(),
                    input: bindings.in_x,
                    output: bindings.scratch.v,
                    in_features: in_feat,
                    out_features: kv_dim,
                },
            ];
            ProjDispatch::record_fused_lora_proj_group(
                cmd,
                &lora_kernels,
                bindings.lora_scratch,
                &group,
            )?;
        }

        if self.q_bias.is_some() || self.k_bias.is_some() || self.v_bias.is_some() {
            let device = Arc::clone(cmd.device());
            for (bias_opt, cache, out_buf, out_len) in [
                (
                    self.q_bias.as_deref(),
                    &self.device_qkv_biases.q,
                    bindings.scratch.q,
                    q_out_feat,
                ),
                (
                    self.k_bias.as_deref(),
                    &self.device_qkv_biases.k,
                    bindings.scratch.k,
                    kv_dim,
                ),
                (
                    self.v_bias.as_deref(),
                    &self.device_qkv_biases.v,
                    bindings.scratch.v,
                    kv_dim,
                ),
            ] {
                if let Some(bias_slice) = bias_opt {
                    let bias_len = u32::try_from(bias_slice.len()).map_err(|e| {
                        flm_common::Error::Config(format!("GQA bias len overflow: {e}"))
                    })?;
                    if bias_len < out_len {
                        return Err(flm_common::Error::InvalidShape(format!(
                            "GQA bias length {bias_len} smaller than projection output {out_len}"
                        )));
                    }
                    let bias_buf = cache.buffer_for(&device, bias_slice)?;
                    let add_params = ElementwiseParams {
                        num_elements: out_len,
                        alpha: 0.0,
                    };
                    cmd.dispatch_with(
                        kernels.add,
                        Dispatch::x(out_len.div_ceil(ELEMENTWISE_WORKGROUP_SIZE)),
                        &[&bias_buf, out_buf],
                        bytemuck::bytes_of(&add_params),
                    )
                    .compute()?;
                }
            }
            cmd.barrier_compute().compute()?;
        }

        Ok(())
    }

    /// Record Q/K `RMSNorm` (if present) and rotary position embedding (`RoPE`, `Dispatch::xy(1, num_h)`)
    /// for a single-token decode step (`total_tokens == 1`).
    ///
    /// `RoPE` runs the table-driven kernel on this layer's [`GqaAttention::inv_freqs`] and
    /// [`GqaAttention::rope_attention_scaling`], so it matches the CPU forward pass.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dimension conversion or GPU kernel recording fails.
    pub fn record_qk_norm_and_rope(
        &self,
        cmd: &mut CommandStream,
        kernels: &GqaRecordKernels<'_>,
        bindings: &GqaRecordBindings<'_>,
        pos: usize,
    ) -> flm_common::Result<()> {
        self.record_qk_norm_and_rope_rows(
            cmd,
            kernels,
            (bindings.scratch.q, bindings.scratch.k),
            bindings.norm,
            (pos, 1),
        )
    }

    /// Record Q/K `RMSNorm` (if present) and `RoPE` for `tokens` consecutive tokens at positions
    /// `pos ..`, whose query and key heads are token-major in `q` (`[tokens, num_heads,
    /// head_dim]`) and `k` (`[tokens, num_kv_heads, head_dim]`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dimension conversion or GPU kernel recording fails.
    pub(super) fn record_qk_norm_and_rope_rows(
        &self,
        cmd: &mut CommandStream,
        kernels: &GqaRecordKernels<'_>,
        (q, k): (&dyn Binding, &dyn Binding),
        norm: GqaNormBindings<'_>,
        (pos, tokens): (usize, usize),
    ) -> flm_common::Result<()> {
        const DEFAULT_GQA_ROPE_THETA_F32: f32 = 10_000.0_f32;
        let to_u32 = |value: usize, what: &str| {
            u32::try_from(value)
                .map_err(|e| flm_common::Error::Config(format!("GQA {what} overflow: {e}")))
        };
        let num_heads_u32 = to_u32(self.num_heads, "num_heads")?;
        let num_kv_heads_u32 = to_u32(self.num_kv_heads, "num_kv_heads")?;
        let head_dim_u32 = to_u32(self.head_dim, "head_dim")?;
        let pos_u32 = to_u32(pos, "pos")?;
        let tokens_u32 = to_u32(tokens, "token count")?;

        let q_norm = head_norm(NORM_Q, self.q_norm.as_ref(), norm.q)?;
        let k_norm = head_norm(NORM_K, self.k_norm.as_ref(), norm.k)?;

        if q_norm.is_some() || k_norm.is_some() {
            for (norm_opt, buf, num_h) in
                [(q_norm, q, self.num_heads), (k_norm, k, self.num_kv_heads)]
            {
                if let Some((eps, norm_w)) = norm_opt {
                    let norm_params = ElementwiseParams {
                        num_elements: head_dim_u32,
                        alpha: eps,
                    };
                    cmd.dispatch_with(
                        kernels.rmsnorm_inplace,
                        Dispatch::x(to_u32(tokens.saturating_mul(num_h), "head row count")?),
                        &[buf, norm_w],
                        bytemuck::bytes_of(&norm_params),
                    )
                    .compute()?;
                }
            }
            cmd.barrier_compute().compute()?;
        }

        let theta_f32 = if self.rope_theta.is_finite() && self.rope_theta > 0.0 {
            let converted =
                flm_common::sampling::f64_to_f32_lossy(self.rope_theta, DEFAULT_GQA_ROPE_THETA_F32);
            if converted.is_finite() && converted > 0.0 {
                converted
            } else {
                DEFAULT_GQA_ROPE_THETA_F32
            }
        } else {
            DEFAULT_GQA_ROPE_THETA_F32
        };
        if self.rotary_dim() == 0 {
            return Ok(());
        }
        let rotary_dim_u32 = to_u32(self.rotary_dim(), "rotary_dim")?;
        let device = Arc::clone(cmd.device());
        let rope_kernel = rope_table_kernel(&device, kernels.dtype, self.rope_layout())?;
        let inv_freq = self
            .device_inv_freqs
            .buffer_for(&device, self.inv_freqs())?;

        for (buf, num_h) in [(q, num_heads_u32), (k, num_kv_heads_u32)] {
            let rope_params = RopeParams::table(
                (tokens_u32, num_h, head_dim_u32),
                pos_u32,
                rotary_dim_u32,
                (theta_f32, self.rope_attention_scaling()),
            );
            cmd.dispatch_with(
                rope_kernel.as_ref(),
                Dispatch::xy(tokens_u32, num_h),
                &[buf, &inv_freq],
                bytemuck::bytes_of(&rope_params),
            )
            .compute()?;
        }

        cmd.barrier_compute().compute()
    }

    fn record_cache_update(
        &self,
        cmd: &mut CommandStream,
        bindings: &GqaRecordBindings<'_>,
        params: GqaRecordParams,
        precision: GqaKvPrecision,
    ) -> flm_common::Result<()> {
        let kv_dim = self
            .num_kv_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| flm_common::Error::Config("GQA kv_dim overflow".to_owned()))?;
        let slot = if params.max_seq_len > 0 {
            params.pos % params.max_seq_len
        } else {
            params.pos
        };

        if precision == GqaKvPrecision::WhtKv4 {
            let value_offset_words =
                precision.words_for_elements(params.max_seq_len.saturating_mul(kv_dim));
            return super::wht_cache::record_gqa_wht_kv4_pack_rows(
                cmd,
                bindings.scratch.k,
                bindings.scratch.v,
                &bindings.cache,
                super::wht_cache::GqaWhtPackGeometry {
                    head_dim: self.head_dim,
                    kv_dim,
                    value_offset_words,
                    start_slot: slot,
                    num_tokens: 1,
                },
            );
        }
        if precision == GqaKvPrecision::F32 {
            let num_elements_u32 = u32::try_from(kv_dim)
                .map_err(|e| flm_common::Error::Config(format!("GQA kv_dim overflow: {e}")))?;
            let k_offset_u32 = u32::try_from(slot.checked_mul(kv_dim).ok_or_else(|| {
                flm_common::Error::Config("GQA key cache offset overflow".to_owned())
            })?)
            .map_err(|e| flm_common::Error::Config(format!("GQA k_offset overflow: {e}")))?;
            let v_offset_u32 = u32::try_from(
                params
                    .max_seq_len
                    .checked_add(slot)
                    .and_then(|rows| rows.checked_mul(kv_dim))
                    .ok_or_else(|| {
                        flm_common::Error::Config("GQA value cache offset overflow".to_owned())
                    })?,
            )
            .map_err(|e| flm_common::Error::Config(format!("GQA v_offset overflow: {e}")))?;
            let write_kernel =
                flm_ops::kernels::kv_precision::get_or_compile_kv_cache_write_f32_kernel(
                    cmd.device(),
                )?;
            let write_params = flm_ops::kernels::kv_precision::KvCacheWriteF32Params {
                num_elements: num_elements_u32,
                dst_offset_a: k_offset_u32,
                dst_offset_b: v_offset_u32,
                write_second: 1,
            };
            let workgroups_x = num_elements_u32
                .div_ceil(flm_ops::kernels::kv_precision::KV_CACHE_WRITE_WORKGROUP_SIZE);
            cmd.dispatch_with(
                write_kernel.as_ref(),
                Dispatch::x(workgroups_x),
                &[
                    bindings.scratch.k,
                    bindings.scratch.v,
                    bindings.cache.kv_cache,
                ],
                bytemuck::bytes_of(&write_params),
            )
            .compute()?;
            cmd.barrier_compute().compute()
        } else if matches!(
            precision,
            GqaKvPrecision::Bf16
                | GqaKvPrecision::Fp8E4m3
                | GqaKvPrecision::Q8_0
                | GqaKvPrecision::Q4_0
                | GqaKvPrecision::Iq4Nl
        ) {
            let words_for_token = match precision {
                GqaKvPrecision::Bf16 => kv_dim.div_ceil(2),
                GqaKvPrecision::Fp8E4m3 => kv_dim.div_ceil(4),
                GqaKvPrecision::Q8_0 | GqaKvPrecision::Q4_0 | GqaKvPrecision::Iq4Nl => {
                    precision.words_for_elements(kv_dim)
                }
                GqaKvPrecision::F32 | GqaKvPrecision::WhtKv4 => return Ok(()),
            };
            let words_per_tensor =
                precision.words_for_elements(params.max_seq_len.saturating_mul(kv_dim));
            let k_word_offset = slot.saturating_mul(words_for_token);
            let v_word_offset = words_per_tensor.saturating_add(k_word_offset);

            let is_cpu = cmd
                .device()
                .as_any()
                .is::<flm_ops::device::cpu::CpuDevice>();
            if matches!(precision, GqaKvPrecision::Q8_0 | GqaKvPrecision::Iq4Nl)
                || (is_cpu && precision == GqaKvPrecision::Q4_0)
            {
                let byte_len = kv_dim * size_of::<f32>();
                let k_src_buf = bindings.scratch.k.buffer();
                let v_src_buf = bindings.scratch.v.buffer();
                let dst_buf = bindings.cache.kv_cache.buffer();
                let mut k_raw = vec![0u8; byte_len];
                let mut v_raw = vec![0u8; byte_len];
                k_src_buf
                    .read_bytes(bindings.scratch.k.offset_bytes(), &mut k_raw)
                    .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
                v_src_buf
                    .read_bytes(bindings.scratch.v.offset_bytes(), &mut v_raw)
                    .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
                let k_f32: &[f32] = bytemuck::cast_slice(&k_raw);
                let v_f32: &[f32] = bytemuck::cast_slice(&v_raw);
                let packed_k = super::cache::pack_kv_slice_words(k_f32, precision);
                let packed_v = super::cache::pack_kv_slice_words(v_f32, precision);
                let k_bytes: &[u8] = bytemuck::cast_slice(&packed_k);
                let v_bytes: &[u8] = bytemuck::cast_slice(&packed_v);
                let k_dst_offset = u64::try_from(k_word_offset * size_of::<u32>())
                    .map_err(|e| flm_common::Error::Config(format!("k offset: {e}")))?;
                let v_dst_offset = u64::try_from(v_word_offset * size_of::<u32>())
                    .map_err(|e| flm_common::Error::Config(format!("v offset: {e}")))?;
                dst_buf
                    .write_bytes(k_dst_offset, k_bytes)
                    .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
                dst_buf
                    .write_bytes(v_dst_offset, v_bytes)
                    .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
                return Ok(());
            }

            let pack_kernel = get_or_compile_pack_kernel(cmd.device(), precision)?;
            let num_elements_u32 = u32::try_from(kv_dim)
                .map_err(|e| flm_common::Error::Config(format!("kv_dim overflow: {e}")))?;
            let k_offset_u32 = u32::try_from(k_word_offset)
                .map_err(|e| flm_common::Error::Config(format!("k_word_offset overflow: {e}")))?;
            let v_offset_u32 = u32::try_from(v_word_offset)
                .map_err(|e| flm_common::Error::Config(format!("v_word_offset overflow: {e}")))?;
            let pack_invocations = if precision == GqaKvPrecision::Q4_0 {
                kv_dim.div_ceil(flm_ops::kernels::kv_precision::Q4_0_SUPERBLOCK_ELEMS)
            } else {
                words_for_token
            };
            let workgroups_x =
                u32::try_from(pack_invocations.div_ceil(PACK_KV_WORKGROUP_SIZE as usize))
                    .map_err(|e| flm_common::Error::Config(format!("workgroups overflow: {e}")))?;

            let expected_v_offset_bytes = u64::try_from(
                words_per_tensor.saturating_mul(size_of::<u32>()),
            )
            .map_err(|err| {
                flm_common::Error::Config(format!(
                    "words_per_tensor byte conversion overflow: {err}"
                ))
            })?;
            let use_split_slices = bindings.cache.k_slice.offset_bytes() == 0
                && bindings.cache.v_slice.offset_bytes() == expected_v_offset_bytes;
            let (k_dst, v_dst, v_word_off): (&dyn Binding, &dyn Binding, u32) = if use_split_slices
            {
                (bindings.cache.k_slice, bindings.cache.v_slice, k_offset_u32)
            } else {
                (
                    bindings.cache.kv_cache,
                    bindings.cache.kv_cache,
                    v_offset_u32,
                )
            };

            let k_params = PackKvParams {
                num_elements: num_elements_u32,
                out_word_offset: k_offset_u32,
            };
            cmd.dispatch_with(
                pack_kernel.as_ref(),
                Dispatch::x(workgroups_x),
                &[bindings.scratch.k, k_dst],
                bytemuck::bytes_of(&k_params),
            )
            .compute()?;

            let v_params = PackKvParams {
                num_elements: num_elements_u32,
                out_word_offset: v_word_off,
            };
            cmd.dispatch_with(
                pack_kernel.as_ref(),
                Dispatch::x(workgroups_x),
                &[bindings.scratch.v, v_dst],
                bytemuck::bytes_of(&v_params),
            )
            .compute()?;

            cmd.barrier_compute().compute()
        } else {
            Ok(())
        }
    }

    fn record_attn_and_out(
        &self,
        cmd: &mut CommandStream,
        kernels: &GqaRecordKernels<'_>,
        bindings: &GqaRecordBindings<'_>,
        (seq_len, precision): (usize, GqaKvPrecision),
        subspan_prefix: Option<(u32, u32)>,
        fusion: GqaLayerFusion<'_>,
    ) -> flm_common::Result<()> {
        let in_feat = u32::try_from(self.hidden_size)
            .map_err(|e| flm_common::Error::Config(format!("hidden_size overflow: {e}")))?;
        let num_heads_u32 = u32::try_from(self.num_heads)
            .map_err(|e| flm_common::Error::Config(format!("num_heads overflow: {e}")))?;
        let num_kv_heads_u32 = u32::try_from(self.num_kv_heads)
            .map_err(|e| flm_common::Error::Config(format!("num_kv_heads overflow: {e}")))?;
        let head_dim_u32 = u32::try_from(self.head_dim)
            .map_err(|e| flm_common::Error::Config(format!("head_dim overflow: {e}")))?;
        let q_dim_usize = self.num_heads * self.head_dim;
        let q_dim = u32::try_from(q_dim_usize)
            .map_err(|e| flm_common::Error::Config(format!("q_dim overflow: {e}")))?;
        let seq_len_u32 = u32::try_from(seq_len)
            .map_err(|e| flm_common::Error::Config(format!("seq_len overflow: {e}")))?;
        let sliding_window_u32 = u32::try_from(self.sliding_window)
            .map_err(|e| flm_common::Error::Config(format!("sliding_window overflow: {e}")))?;

        let use_splitk = seq_len >= SPLITK_DECODE_SEQ_THRESHOLD;
        let is_cpu = kernels
            .gqa_decode
            .as_any()
            .is::<flm_ops::device::cpu::CpuKernel>();
        let meta = super::splitk_decode::GqaSplitKDispatchMeta {
            seq_len,
            seq_len_u32,
            num_heads_u32,
            num_kv_heads_u32,
            head_dim_u32,
            sliding_window_u32,
            precision,
            is_cpu,
        };
        let two_stage_splitk =
            self.try_record_gqa_splitk_two_stage(cmd, kernels, bindings, meta, fusion.attn_sinks)?;
        let fuse_output_gate = two_stage_splitk
            || (self.attn_output_gate && !is_cpu && precision != GqaKvPrecision::WhtKv4);
        if !two_stage_splitk {
            self.record_attn_single_stage(
                cmd,
                kernels,
                bindings,
                meta,
                (use_splitk, fuse_output_gate),
                fusion.attn_sinks,
            )?;
        }

        if self.attn_output_gate && !fuse_output_gate {
            let gate_params = ElementwiseParams {
                num_elements: q_dim,
                alpha: -dim_to_f32(q_dim_usize)?,
            };
            cmd.dispatch_with(
                kernels.gate_head,
                Dispatch::x(q_dim.div_ceil(ELEMENTWISE_WORKGROUP_SIZE)),
                &[bindings.scratch.q, bindings.scratch.attn_out],
                bytemuck::bytes_of(&gate_params),
            )
            .compute()?;
            cmd.barrier_compute().compute()?;
        }

        if let Some((qkv_end, rope_kv_end)) = subspan_prefix {
            let core_end = cmd
                .timestamp(crate::model::profile::TS_ATTN_CORE_END)
                .compute()?;
            crate::model::profile::set_active_attention_subspan_queries(
                crate::model::profile::AttentionSubspanQueries {
                    qkv_end,
                    rope_kv_end,
                    core_end,
                },
            );
        }

        let out_feat =
            if fusion.accumulate_out && self.o_lora.is_none() && bindings.proj.o.lora.is_none() {
                in_feat | flm_ops::kernels::qgemm::QMV_ACCUMULATE_OUT_FLAG
            } else {
                in_feat
            };
        ProjDispatch {
            proj: bindings.proj.o,
            lora: self.o_lora.as_ref(),
            input: bindings.scratch.attn_out,
            output: bindings.out_y,
            in_features: q_dim,
            out_features: out_feat,
        }
        .record_fused_proj(cmd, &kernels.fused_lora_kernels(), bindings.lora_scratch)?;
        self.record_o_bias_if_present(cmd, kernels.add, bindings.out_y, in_feat, fusion.o_bias)
    }

    /// Record GPU decode execution for GQA attention (`L110.I.1`, `L137.C.1`, `L169.C.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording or barrier submission fails, or if
    /// the module's `LoRA` deltas / head norms disagree with the supplied bindings.
    pub fn record_decode(
        &self,
        cmd: &mut CommandStream,
        kernels: &GqaRecordKernels<'_>,
        bindings: &GqaRecordBindings<'_>,
        params: GqaRecordParams,
    ) -> flm_common::Result<()> {
        self.record_with_fused_qkv(cmd, kernels, bindings, params, None)
    }

    /// Record GPU decode execution using an optional concatenated `[Q; K; V]` projection view.
    pub(crate) fn record_with_fused_qkv(
        &self,
        cmd: &mut CommandStream,
        kernels: &GqaRecordKernels<'_>,
        bindings: &GqaRecordBindings<'_>,
        params: GqaRecordParams,
        fused_qkv: Option<(ProjBindings<'_>, &dyn Binding)>,
    ) -> flm_common::Result<()> {
        self.record_with_fused_qkv_and_norm(
            cmd,
            kernels,
            bindings,
            params,
            fused_qkv,
            GqaLayerFusion::default(),
        )
    }

    /// Record GPU decode execution with optional fused `RMSNorm + QMV` prologue and in-place output accumulate.
    pub(crate) fn record_with_fused_qkv_and_norm(
        &self,
        cmd: &mut CommandStream,
        kernels: &GqaRecordKernels<'_>,
        bindings: &GqaRecordBindings<'_>,
        params: GqaRecordParams,
        fused_qkv: Option<(ProjBindings<'_>, &dyn Binding)>,
        fusion: GqaLayerFusion<'_>,
    ) -> flm_common::Result<()> {
        let norm_prologue = fusion.norm_prologue;
        let max_elements = params
            .max_seq_len
            .saturating_mul(self.num_kv_heads)
            .saturating_mul(self.head_dim);
        let cache_bytes = usize::try_from(bindings.cache.k_slice.size_bytes())
            .map_err(|e| flm_common::Error::Config(format!("cache size_bytes overflow: {e}")))?;
        let precision = match params.cache_precision {
            Some(explicit) => explicit,
            None => detect_cache_precision(cache_bytes, max_elements),
        };
        let effective_seq_len = if params.max_seq_len > 0 {
            params.seq_len.min(params.max_seq_len)
        } else {
            params.seq_len
        };
        let profiling = crate::model::profile::is_attention_subspan_profiling_active();
        self.record_qkv_projections(cmd, kernels, bindings, fused_qkv, norm_prologue)?;
        let qkv_end = if profiling {
            Some(
                cmd.timestamp(crate::model::profile::TS_ATTN_QKV_END)
                    .compute()?,
            )
        } else {
            None
        };
        // `gqa_qkv_prep` binds `q_buf` RW and `k_buf`/`v_buf` RO in one dispatch, which aliases on
        // WebGPU/MoltenVK when fused `[Q; K; V]` shares one backing buffer. Fall back to the
        // zero-aliasing `rmsnorm_inplace` + `rope` + `kv_cache_write` path so 0 shadow copies fire.
        let qkv_aliased_for_prep = !cmd.device().caps().supports_aliased_storage_bindings
            && (bindings.scratch.q.buffer().handle() == bindings.scratch.k.buffer().handle()
                || bindings.scratch.q.buffer().handle() == bindings.scratch.v.buffer().handle());
        if qkv_aliased_for_prep
            || !self.try_record_qkv_prep_f32(cmd, kernels, bindings, params, precision)?
        {
            self.record_qk_norm_and_rope(cmd, kernels, bindings, params.pos)?;
            self.record_cache_update(cmd, bindings, params, precision)?;
        }
        let subspan_prefix = if let Some(qkv_end) = qkv_end {
            let rope_kv_end = cmd
                .timestamp(crate::model::profile::TS_ATTN_ROPE_KV_END)
                .compute()?;
            Some((qkv_end, rope_kv_end))
        } else {
            None
        };
        self.record_attn_and_out(
            cmd,
            kernels,
            bindings,
            (effective_seq_len, precision),
            subspan_prefix,
            fusion,
        )
    }

    /// Record GPU execution for GQA attention (single-token decode path).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording or barrier submission fails.
    pub fn record(
        &self,
        cmd: &mut CommandStream,
        kernels: &GqaRecordKernels<'_>,
        bindings: &GqaRecordBindings<'_>,
        params: GqaRecordParams,
    ) -> flm_common::Result<()> {
        self.record_decode(cmd, kernels, bindings, params)
    }

    /// Record GPU prefill execution for GQA attention across `seq_len` tokens.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording or barrier submission fails.
    pub fn record_prefill(
        &self,
        cmd: &mut CommandStream,
        kernels: &GqaRecordKernels<'_>,
        bindings: &GqaRecordBindings<'_>,
        seq_len: usize,
    ) -> flm_common::Result<()> {
        let num_heads_u32 = u32::try_from(self.num_heads)
            .map_err(|e| flm_common::Error::Config(format!("num_heads overflow: {e}")))?;
        let num_kv_heads_u32 = u32::try_from(self.num_kv_heads)
            .map_err(|e| flm_common::Error::Config(format!("num_kv_heads overflow: {e}")))?;
        let head_dim_u32 = u32::try_from(self.head_dim)
            .map_err(|e| flm_common::Error::Config(format!("head_dim overflow: {e}")))?;
        let seq_len_u32 = u32::try_from(seq_len)
            .map_err(|e| flm_common::Error::Config(format!("seq_len overflow: {e}")))?;
        let sliding_window_u32 = u32::try_from(self.sliding_window)
            .map_err(|e| flm_common::Error::Config(format!("sliding_window overflow: {e}")))?;

        let gqa_params = GqaParams {
            seq_len: seq_len_u32,
            num_heads: num_heads_u32,
            num_kv_heads: num_kv_heads_u32,
            head_dim: head_dim_u32,
            scale: self.scale,
            softcap: self.softcap,
            sliding_window: sliding_window_u32,
        };

        cmd.dispatch_with(
            kernels.gqa_prefill,
            Dispatch::new(num_heads_u32, seq_len_u32, 1),
            &[
                bindings.scratch.q,
                bindings.cache.k_slice,
                bindings.cache.v_slice,
                bindings.scratch.attn_out,
            ],
            bytemuck::bytes_of(&gqa_params),
        )
        .compute()?;

        cmd.barrier_compute().compute()
    }
}
