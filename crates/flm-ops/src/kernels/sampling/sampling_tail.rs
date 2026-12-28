//! Epilogue logit transformations (`logit_bias`, `dry_penalty`, `top_n_sigma`),
//! top-K log-probability extraction, two-stage `sample_reduce`, and unit tests for `sampling`.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{DType, Error, Result, TokenId};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, PerDevice, TypedBuffer,
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

use super::{
    FLOAT_IDENTITY_EPSILON, ID_STOCHASTIC_SAMPLE, RepetitionParams, SAMPLING_WORKGROUP_SIZE,
    StochasticSampleParams, u32_to_usize,
};
use crate::tensor::GpuTensor;

/// Maximum number of top log-probability candidates tracked per token step (`L137.E.1`).
pub const MAX_TOP_LOGPROBS: usize = 20;
/// Epilogue shader mode for additive `logit_bias` pairs (`[tok_id, f32_bits]`).
pub const EPILOGUE_MODE_LOGIT_BIAS: u32 = 2;
/// Epilogue shader mode for subtractive `dry` sequence penalty pairs (`[tok_id, f32_bits]`).
pub const EPILOGUE_MODE_DRY_PENALTY: u32 = 3;
/// Epilogue shader mode for `top_n_sigma` threshold masking across the vocabulary.
pub const EPILOGUE_MODE_TOP_N_SIGMA: u32 = 4;

/// Pack `(TokenId, f32)` entries into `[tok_0, val_0.to_bits(), ...]` words for GPU epilogue dispatch (`L137.E.1`).
#[must_use]
pub fn pack_token_f32_pairs(entries: &[(TokenId, f32)], accumulate_duplicates: bool) -> Vec<u32> {
    let mut merged: Vec<(u32, f32)> = Vec::with_capacity(entries.len());
    for &(tok, val) in entries {
        if !val.is_finite() || val.abs() < FLOAT_IDENTITY_EPSILON {
            continue;
        }
        let id = tok.get();
        if let Some(existing) = merged.iter_mut().find(|(t, _)| *t == id) {
            existing.1 = if accumulate_duplicates {
                existing.1 + val
            } else {
                existing.1.max(val)
            };
        } else {
            merged.push((id, val));
        }
    }
    let mut out = Vec::with_capacity(merged.len() * 2);
    for (id, val) in merged {
        out.push(id);
        out.push(val.to_bits());
    }
    out
}

fn dispatch_epilogue_pairs_gpu(
    kernel: &dyn ComputeKernel,
    logits: &GpuTensor,
    packed_pairs: &GpuTensor,
    num_pairs: u32,
    mode: u32,
) -> Result<()> {
    if packed_pairs.dtype != DType::U32 {
        return Err(Error::InvalidDType(format!(
            "packed_pairs must have DType::U32, got {:?}",
            packed_pairs.dtype
        )));
    }
    if num_pairs == 0 {
        return Ok(());
    }
    let params = RepetitionParams {
        num_tokens: num_pairs,
        penalty: 1.0,
        inv_penalty: 1.0,
        deduplicated: mode,
    };
    let grid_size = num_pairs.div_ceil(SAMPLING_WORKGROUP_SIZE);
    crate::kernels::dispatch_kernel_sync(
        logits.device().as_ref(),
        kernel,
        Dispatch::linear(grid_size),
        &[logits, packed_pairs],
        &params,
    )
}

/// Dispatch additive `logit_bias` on GPU (`L137.E.1`).
///
/// # Errors
/// Returns [`Error`] if tensor dtype is invalid or kernel dispatch fails.
pub fn logit_bias_gpu(
    kernel: &dyn ComputeKernel,
    logits: &GpuTensor,
    packed_pairs: &GpuTensor,
    num_pairs: u32,
) -> Result<()> {
    dispatch_epilogue_pairs_gpu(
        kernel,
        logits,
        packed_pairs,
        num_pairs,
        EPILOGUE_MODE_LOGIT_BIAS,
    )
}

/// Dispatch subtractive DRY sequence repetition penalty on GPU (`L137.E.1`).
///
/// # Errors
/// Returns [`Error`] if tensor dtype is invalid or kernel dispatch fails.
pub fn dry_penalty_gpu(
    kernel: &dyn ComputeKernel,
    logits: &GpuTensor,
    packed_pairs: &GpuTensor,
    num_pairs: u32,
) -> Result<()> {
    dispatch_epilogue_pairs_gpu(
        kernel,
        logits,
        packed_pairs,
        num_pairs,
        EPILOGUE_MODE_DRY_PENALTY,
    )
}

/// Compute the `top_n_sigma` logit cutoff `max_logit - n_sigma * sigma` across finite logits (`L137.E.1`).
#[must_use]
pub fn compute_top_n_sigma_threshold(logits: &[f32], n_sigma: f32) -> Option<f32> {
    if !n_sigma.is_finite() || n_sigma <= 0.0 || logits.is_empty() {
        return None;
    }
    let mut max_val = f32::NEG_INFINITY;
    let mut sum = 0.0f32;
    let mut count = 0.0f32;
    for &v in logits {
        if v.is_finite() {
            max_val = max_val.max(v);
            sum += v;
            count += 1.0;
        }
    }
    if count <= 1.0 || !max_val.is_finite() {
        return None;
    }
    let mean = sum / count;
    let mut var_sum = 0.0f32;
    for &v in logits {
        if v.is_finite() {
            let d = v - mean;
            var_sum += d * d;
        }
    }
    Some(max_val - n_sigma * (var_sum / count).sqrt())
}

/// Dispatch `top_n_sigma` threshold masking on GPU (`L137.E.1`).
///
/// # Errors
/// Returns [`Error`] if tensor dtype is invalid or kernel dispatch fails.
pub fn top_n_sigma_gpu(
    kernel: &dyn ComputeKernel,
    logits: &GpuTensor,
    scratch_tokens: &GpuTensor,
    threshold: f32,
) -> Result<()> {
    if scratch_tokens.dtype != DType::U32 {
        return Err(Error::InvalidDType(format!(
            "scratch_tokens must have DType::U32, got {:?}",
            scratch_tokens.dtype
        )));
    }
    let vocab_size = u32::try_from(logits.numel())
        .map_err(|e| Error::Compute(format!("vocab_size overflow: {e}")))?;
    if vocab_size == 0 || !threshold.is_finite() {
        return Ok(());
    }
    let params = RepetitionParams {
        num_tokens: vocab_size,
        penalty: threshold,
        inv_penalty: 1.0,
        deduplicated: EPILOGUE_MODE_TOP_N_SIGMA,
    };
    let grid_size = vocab_size.div_ceil(SAMPLING_WORKGROUP_SIZE);
    crate::kernels::dispatch_kernel_sync(
        logits.device().as_ref(),
        kernel,
        Dispatch::linear(grid_size),
        &[logits, scratch_tokens],
        &params,
    )
}

/// Compute exact log-softmax (`ln P(token)`) for `chosen_token` and up to `top_n <= 20` candidates (`L137.E.1`).
#[must_use]
pub fn compute_top_logprobs_cpu(
    logits: &[f32],
    chosen_token: TokenId,
    top_n: usize,
) -> (f32, Vec<(TokenId, f32)>) {
    let cap = top_n.min(MAX_TOP_LOGPROBS);
    let mut max_val = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max_val {
            max_val = v;
        }
    }
    if !max_val.is_finite() {
        return (f32::NEG_INFINITY, Vec::new());
    }
    let mut sum_exp = 0.0f32;
    let mut top: Vec<(TokenId, f32)> = Vec::with_capacity(cap.saturating_add(1));
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        sum_exp += (v - max_val).exp();
        if cap > 0
            && let Ok(tok_u32) = u32::try_from(idx)
        {
            let tok = TokenId::new(tok_u32);
            if top.len() < cap || v > top.last().map_or(f32::NEG_INFINITY, |e| e.1) {
                let pos = top.partition_point(|&(t, lv)| {
                    lv > v || (lv.to_bits() == v.to_bits() && t.get() < tok.get())
                });
                top.insert(pos, (tok, v));
                if top.len() > cap {
                    top.pop();
                }
            }
        }
    }
    let log_denom = max_val + sum_exp.ln();
    let chosen_logit = u32_to_usize(chosen_token.get())
        .and_then(|idx| logits.get(idx).copied())
        .filter(|v| v.is_finite())
        .unwrap_or(max_val);
    for entry in &mut top {
        entry.1 -= log_denom;
    }
    (chosen_logit - log_denom, top)
}

/// Kernel identifier for `sample_reduce.tmpl.wgsl` (`L75.H.5`).
pub const ID_SAMPLE_REDUCE: KernelId = KernelId::new("sample_reduce");
/// Number of top candidates emitted per `lm_head` workgroup (`4`).
pub const LM_HEAD_TOPK_PER_WG: usize = 4;

/// Entry point name for `sample_reduce.tmpl.wgsl`.
pub const SAMPLE_REDUCE_ENTRY: &str = "sample_reduce_kernel";
/// Workgroup size for `sample_reduce.tmpl.wgsl` (`64`).
pub const SAMPLE_REDUCE_WG_SIZE: u32 = 64;

/// Push constants for `sample_reduce.tmpl.wgsl` (`L75.H.5`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct SampleReduceParams {
    /// Total candidate count (`num_workgroups * LM_HEAD_TOPK_PER_WG`).
    pub num_candidates: u32,
    /// Sampling temperature (`0.0` for greedy argmax).
    pub temperature: f32,
    /// Uniform random variate `u in [0, 1)`.
    pub random_u: f32,
    /// Active `ReadbackRing<N>` slot (`0..N`).
    pub ring_slot: u32,
}

/// On-device token state `{ token_id, pos, chosen_logprob, top_logprobs }` (`L75.H.5`, `L137.E.1`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct DeviceTokenState {
    /// Sampled token ID (`u32`) consumed directly by next-step embedding lookup.
    pub token_id: u32,
    /// Current sequence position (`u32`) consumed directly by next-step RoPE / KV append.
    pub pos: u32,
    /// Natural log-probability (`ln P(token_id)`) of the sampled token (`L137.E.1`).
    pub chosen_logprob: f32,
    /// Number of valid `(TokenId, f32)` entries populated in `top_logprob_*` (`<= 20`).
    pub top_logprobs_len: u32,
    /// Top-K candidate token IDs (`<= 20`) ordered by descending log-probability.
    pub top_logprob_tokens: [u32; MAX_TOP_LOGPROBS],
    /// Top-K candidate natural log-probabilities (`<= 20`).
    pub top_logprob_values: [f32; MAX_TOP_LOGPROBS],
}

impl DeviceTokenState {
    /// Create an initial [`DeviceTokenState`] at `token_id` and `pos`.
    #[must_use]
    pub const fn new(token_id: u32, pos: u32) -> Self {
        Self {
            token_id,
            pos,
            chosen_logprob: 0.0,
            top_logprobs_len: 0,
            top_logprob_tokens: [0; MAX_TOP_LOGPROBS],
            top_logprob_values: [0.0; MAX_TOP_LOGPROBS],
        }
    }

    /// Advance the device token state with a newly sampled token ID (`pos += 1`).
    pub const fn advance(&mut self, next_token_id: u32) {
        self.token_id = next_token_id;
        self.pos = self.pos.saturating_add(1);
    }

    /// Record the chosen token logprob and up to `MAX_TOP_LOGPROBS` (`20`) top logprob pairs (`L137.E.1`).
    pub fn record_logprobs(&mut self, chosen_logprob: f32, top_entries: &[(TokenId, f32)]) {
        self.chosen_logprob = chosen_logprob;
        let count = top_entries.len().min(MAX_TOP_LOGPROBS);
        self.top_logprobs_len = match u32::try_from(count).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        self.top_logprob_tokens = [0; MAX_TOP_LOGPROBS];
        self.top_logprob_values = [0.0; MAX_TOP_LOGPROBS];
        for (i, &(tok, lp)) in top_entries.iter().take(count).enumerate() {
            if let (Some(t_slot), Some(v_slot)) = (
                self.top_logprob_tokens.get_mut(i),
                self.top_logprob_values.get_mut(i),
            ) {
                *t_slot = tok.get();
                *v_slot = lp;
            }
        }
    }

    /// Return the populated `(TokenId, logprob)` pairs (`<= 20`, `L137.E.1`).
    #[must_use]
    pub fn top_logprobs(&self) -> Vec<(TokenId, f32)> {
        let len = (match usize::try_from(self.top_logprobs_len).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
        .min(MAX_TOP_LOGPROBS);
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            if let (Some(&t), Some(&v)) = (
                self.top_logprob_tokens.get(i),
                self.top_logprob_values.get(i),
            ) {
                out.push((TokenId::new(t), v));
            }
        }
        out
    }
}

/// Fused two-stage `lm_head` workgroup top-4 reduction + `sample_reduce` CPU reference (`L75.H.5`, `L137.E.1`).
///
/// # Errors
/// Returns [`Error::NanPoisoning`] if all logits are NaN.
pub fn lm_head_topk_sample_cpu(
    logits: &[f32],
    wg_tile_size: usize,
    ring_slot: usize,
    readback_ring_tokens: &mut [u32],
    device_token_state: &mut DeviceTokenState,
) -> Result<TokenId> {
    let tile = wg_tile_size.max(LM_HEAD_TOPK_PER_WG);
    let num_wgs = logits.len().div_ceil(tile);
    let mut cand_logits = Vec::with_capacity(num_wgs * LM_HEAD_TOPK_PER_WG);
    let mut cand_indices = Vec::with_capacity(num_wgs * LM_HEAD_TOPK_PER_WG);
    for wg in 0..num_wgs {
        let start = wg * tile;
        let end = (start + tile).min(logits.len());
        let mut top4 = [(f32::NEG_INFINITY, u32::MAX); LM_HEAD_TOPK_PER_WG];
        for (idx, &val) in logits.get(start..end).unwrap_or(&[]).iter().enumerate() {
            if val.is_nan() {
                continue;
            }
            let Ok(global_idx) = u32::try_from(start + idx) else {
                continue;
            };
            for slot in &mut top4 {
                if val > slot.0 || (val.to_bits() == slot.0.to_bits() && global_idx < slot.1) {
                    let prev = *slot;
                    *slot = (val, global_idx);
                    if prev.1 != u32::MAX
                        && let Some(min_slot) = top4
                            .iter_mut()
                            .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.cmp(&a.1)))
                        && (prev.0 > min_slot.0
                            || (prev.0.to_bits() == min_slot.0.to_bits() && prev.1 < min_slot.1))
                    {
                        *min_slot = prev;
                    }
                    break;
                }
            }
        }
        for &(v, i) in &top4 {
            if i != u32::MAX {
                cand_logits.push(v);
                cand_indices.push(i);
            }
        }
    }
    if cand_indices.is_empty() {
        return Err(Error::NanPoisoning(
            "lm_head_topk_sample: all logits NaN".into(),
        ));
    }
    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = u32::MAX;
    for (&v, &i) in cand_logits.iter().zip(cand_indices.iter()) {
        if v > best_val || (v.to_bits() == best_val.to_bits() && i < best_idx) {
            best_val = v;
            best_idx = i;
        }
    }
    if let Some(slot) = readback_ring_tokens.get_mut(ring_slot) {
        *slot = best_idx;
    }
    let chosen = TokenId::new(best_idx);
    let (chosen_lp, top_lps) = compute_top_logprobs_cpu(logits, chosen, MAX_TOP_LOGPROBS);
    device_token_state.advance(best_idx);
    device_token_state.record_logprobs(chosen_lp, &top_lps);
    Ok(chosen)
}

/// Compile `sample_reduce.tmpl.wgsl` (`ID_SAMPLE_REDUCE`) with parameterized `top_k_per_wg` on the given device (`L83.G.1`).
///
/// # Errors
/// Returns [`Error::Compute`] if WGSL expansion or compilation fails.
pub fn compile_sample_reduce_with_top_k(
    device: &dyn ComputeDevice,
    top_k: u32,
) -> Result<Arc<dyn ComputeKernel>> {
    let expanded = crate::shader::sample_reduce::Params::builder()
        .scalar(crate::shader::sample_reduce::Scalar::F32)
        .workgroup_size(SAMPLE_REDUCE_WG_SIZE)
        .top_k_per_wg(top_k)
        .build()
        .expand()
        .map_err(|e| Error::Compute(format!("expand sample_reduce failed: {e}")))?;
    let spec = crate::embedded_spirv::resolve_kernel_spec(
        device,
        ID_SAMPLE_REDUCE,
        SAMPLE_REDUCE_ENTRY,
        None,
        Some(&expanded),
    );
    device
        .compile(&spec)
        .map_err(|e| Error::Compute(format!("compile sample_reduce failed: {e}")))
}

/// Compile `sample_reduce.tmpl.wgsl` (`ID_SAMPLE_REDUCE`) on the given device (`L75.H.5`).
///
/// # Errors
/// Returns [`Error::Compute`] if WGSL expansion or compilation fails.
pub fn compile_sample_reduce_kernel(device: &dyn ComputeDevice) -> Result<Arc<dyn ComputeKernel>> {
    compile_sample_reduce_with_top_k(device, 4)
}

/// Kernel identifier for Stage 1 of the 2-stage `256`-WG parallel stochastic sampler (`L195.A`).
pub const ID_STOCHASTIC_SAMPLE_STAGE1: KernelId = KernelId::new("stochastic_sample_stage1");
/// Number of parallel Stage-1 workgroups launched across the vocabulary (`256`).
pub const STOCHASTIC_STAGE1_WORKGROUPS: u32 = 256;
/// Maximum `top_k` compacted per Stage-1 workgroup (`64`).
pub const STOCHASTIC_STAGE1_MAX_TOPK: u32 = 64;
/// Total `u32` words in the `stage1_scratch` buffer (`1280 + 256 * 64 * 2 = 34,048` words = `133 KiB`).
pub const STOCHASTIC_STAGE1_SCRATCH_WORDS: usize = 34_048;

const STOCHASTIC_SAMPLE_SHADER_NAME: &str = "stochastic_sample";
const STOCHASTIC_SAMPLE_STAGE1_ENTRY: &str = "stochastic_sample_stage1_kernel";
const STOCHASTIC_SAMPLE_STAGE2_ENTRY: &str = "stochastic_sample_stage2_kernel";
const STOCHASTIC_STAGE_1: u32 = 1;
const STOCHASTIC_STAGE_2: u32 = 2;
const SCRATCH_OUT_VALS_WORD_START: usize = 768;
const SCRATCH_OUT_VALS_WORD_END: usize = 1024;
const SCRATCH_OUT_IDXS_WORD_START: usize = 1024;
const SCRATCH_OUT_IDXS_WORD_END: usize = 1280;
const STOCHASTIC_STAGE1_MIN_BINDINGS: u32 = 2;
const STOCHASTIC_MIN_TEMPERATURE: f32 = 1e-6;
const STOCHASTIC_NEG_INF: f32 = -3.402_823_5e38;
const SIGN_BIT_U32: u32 = 0x8000_0000;
const GUMBEL_HASH_SALT_U32: u32 = 0x9e37_79b9;
const GUMBEL_HASH_MUL_U32: u32 = 0x045d_9f3b;
const GUMBEL_HASH_SHIFT_U32: u32 = 16;
const GUMBEL_UNIFORM_DISCARD_BITS: u32 = 8;
const GUMBEL_UNIFORM_GRID: f32 = 16_777_216.0;
const GUMBEL_UNIFORM_EPS: f32 = 1e-6;

fn compile_stochastic_stage_variant(
    ctx: &dyn ComputeDevice,
    id: KernelId,
    entry_point: &'static str,
    stage: u32,
    indirect_seed: bool,
) -> Result<Arc<dyn ComputeKernel>> {
    let tpl = crate::shader::stochastic_sample::Params::builder()
        .workgroup_size(SAMPLING_WORKGROUP_SIZE)
        .indirect_seed(indirect_seed)
        .stage(stage)
        .build()
        .template();
    let spec = if ctx.supports_spirv()
        && let Some(spv) = crate::embedded_spirv::lookup_embedded_for_template(
            STOCHASTIC_SAMPLE_SHADER_NAME,
            entry_point,
            &tpl,
        ) {
        gpu_compute::KernelSpec::from_spirv(id, spv.words, spv.bindings, spv.workgroup_size)
            .with_entry_point(entry_point)
            .with_push_constant_size(spv.push_constant_size)
    } else {
        gpu_compute::KernelSpec::new(id, "")
            .with_entry_point(entry_point)
            .with_template(&tpl)
    };
    ctx.compile(&spec)
        .map_err(|e| Error::Compute(format!("failed to compile {entry_point}: {e}")))
}

/// Compile Stage 1 (`ID_STOCHASTIC_SAMPLE_STAGE1`) of the 2-stage GPU stochastic sampler (`L195.A`).
///
/// # Errors
/// Returns [`Error::Compute`] if shader expansion or pipeline compilation fails.
pub fn compile_stochastic_sample_stage1_kernel(
    ctx: &dyn ComputeDevice,
) -> Result<Arc<dyn ComputeKernel>> {
    compile_stochastic_stage_variant(
        ctx,
        ID_STOCHASTIC_SAMPLE_STAGE1,
        STOCHASTIC_SAMPLE_STAGE1_ENTRY,
        STOCHASTIC_STAGE_1,
        false,
    )
}

/// Compile Stage 2 (`ID_STOCHASTIC_SAMPLE`) of the 2-stage GPU stochastic sampler (`L195.A`).
///
/// # Errors
/// Returns [`Error::Compute`] if shader expansion or pipeline compilation fails.
pub fn compile_stochastic_sample_stage2_kernel(
    ctx: &dyn ComputeDevice,
) -> Result<Arc<dyn ComputeKernel>> {
    compile_stochastic_stage_variant(
        ctx,
        ID_STOCHASTIC_SAMPLE,
        STOCHASTIC_SAMPLE_STAGE2_ENTRY,
        STOCHASTIC_STAGE_2,
        false,
    )
}

/// Compile indirect-seed Stage 2 (`ID_STOCHASTIC_SAMPLE`, `INDIRECT_SEED = true`) (`L195.A`).
///
/// Reads `(seed_lo, seed_hi)` from `step_words[3..5]` bound at `@binding(2)`.
///
/// # Errors
/// Returns [`Error::Compute`] if shader expansion or pipeline compilation fails.
pub fn compile_stochastic_sample_stage2_indirect_kernel(
    ctx: &dyn ComputeDevice,
) -> Result<Arc<dyn ComputeKernel>> {
    compile_stochastic_stage_variant(
        ctx,
        ID_STOCHASTIC_SAMPLE,
        STOCHASTIC_SAMPLE_STAGE2_ENTRY,
        STOCHASTIC_STAGE_2,
        true,
    )
}

/// Compacted candidate buffers emitted by [`try_record_stochastic_sample_two_stage`] (`L195.A`).
#[derive(Debug, Clone)]
pub struct StochasticTwoStageOutcome {
    /// Device sub-buffer (`[256]`) holding the Stage-2 winning perturbed logit(s).
    pub candidate_logits: TypedBuffer<f32>,
    /// Device sub-buffer (`[256]`) holding the Stage-2 winning vocabulary token index(es).
    pub candidate_indices: TypedBuffer<u32>,
    /// Active candidate count (`1` when reduced in Stage 2, `256` in pure-Gumbel 256-WG mode).
    pub num_candidates: u32,
}

#[derive(Clone)]
struct CachedStochasticTwoStage {
    stage1: Arc<dyn ComputeKernel>,
    stage2: Arc<dyn ComputeKernel>,
    scratch: Arc<TypedBuffer<u32>>,
    cand_logits: TypedBuffer<f32>,
    cand_indices: TypedBuffer<u32>,
}

fn get_or_init_stochastic_two_stage(
    device: &Arc<dyn ComputeDevice>,
) -> Result<CachedStochasticTwoStage> {
    static CACHE: PerDevice<CachedStochasticTwoStage> = PerDevice::new();
    CACHE.get_or_try_init(device, || {
        let dev = device.as_ref();
        let stage1 = compile_stochastic_sample_stage1_kernel(dev)?;
        let stage2 = compile_stochastic_sample_stage2_kernel(dev)?;
        let scratch = Arc::new(
            TypedBuffer::<u32>::storage(dev, STOCHASTIC_STAGE1_SCRATCH_WORDS)
                .map_err(|e| Error::Compute(format!("alloc stochastic stage1_scratch: {e}")))?,
        );
        let scratch_f32 = TypedBuffer::<f32>::from_raw(
            Arc::clone(scratch.device_buffer()),
            gpu_compute::BindingType::Storage,
        )
        .map_err(|e| Error::Compute(format!("view stochastic stage1_scratch as f32: {e}")))?;
        let cand_logits = scratch_f32
            .sub_view(SCRATCH_OUT_VALS_WORD_START..SCRATCH_OUT_VALS_WORD_END)
            .map_err(|e| Error::Compute(format!("sub_view stochastic cand_logits: {e}")))?;
        let cand_indices = scratch
            .sub_view(SCRATCH_OUT_IDXS_WORD_START..SCRATCH_OUT_IDXS_WORD_END)
            .map_err(|e| Error::Compute(format!("sub_view stochastic cand_indices: {e}")))?;
        Ok(CachedStochasticTwoStage {
            stage1,
            stage2,
            scratch,
            cand_logits,
            cand_indices,
        })
    })
}

/// Records the 2-stage `256`-WG parallel `stochastic_sample` reduction onto `cmd` (`L195.A`).
///
/// Activates when `params.size > 256` on a non-CPU device, returning compacted candidate views.
///
/// # Errors
/// Returns [`Error::Compute`] if pipeline compilation, scratch allocation, or dispatch recording fails.
pub fn try_record_stochastic_sample_two_stage(
    cmd: &mut CommandStream,
    out_logits: &dyn Binding,
    params: &StochasticSampleParams,
) -> Result<Option<StochasticTwoStageOutcome>> {
    let caps = cmd.device().caps();
    if params.size <= SAMPLING_WORKGROUP_SIZE
        || caps.max_workgroup_invocations < SAMPLING_WORKGROUP_SIZE
        || caps.max_bindings_per_dispatch < STOCHASTIC_STAGE1_MIN_BINDINGS
        || cmd.device().as_any().is::<crate::CpuDevice>()
    {
        return Ok(None);
    }
    let bundle = get_or_init_stochastic_two_stage(cmd.device())?;
    let push = bytemuck::bytes_of(params);
    cmd.dispatch_with(
        bundle.stage1.as_ref(),
        Dispatch::linear(STOCHASTIC_STAGE1_WORKGROUPS),
        &[out_logits, bundle.scratch.as_ref()],
        push,
    )
    .map_err(|e| Error::Compute(format!("dispatch stochastic_sample_stage1: {e}")))?;
    cmd.barrier_compute()
        .map_err(|e| Error::Compute(format!("barrier after stochastic_sample_stage1: {e}")))?;

    let is_pure_gumbel = (params.top_k == 0 || params.top_k >= params.size)
        && (params.top_p <= 0.0 || params.top_p >= 1.0);
    let stage2_wgs = if is_pure_gumbel {
        STOCHASTIC_STAGE1_WORKGROUPS
    } else {
        1
    };
    cmd.dispatch_with(
        bundle.stage2.as_ref(),
        Dispatch::linear(stage2_wgs),
        &[out_logits, bundle.scratch.as_ref()],
        push,
    )
    .map_err(|e| Error::Compute(format!("dispatch stochastic_sample_stage2: {e}")))?;
    cmd.barrier_compute()
        .map_err(|e| Error::Compute(format!("barrier after stochastic_sample_stage2: {e}")))?;

    Ok(Some(StochasticTwoStageOutcome {
        candidate_logits: bundle.cand_logits,
        candidate_indices: bundle.cand_indices,
        num_candidates: stage2_wgs,
    }))
}

#[inline]
const fn order_key_f32(v: f32) -> u32 {
    let bits = v.to_bits();
    if (bits & SIGN_BIT_U32) != 0 {
        !bits
    } else {
        bits | SIGN_BIT_U32
    }
}

#[inline]
const fn hash_u32_gumbel(mut x: u32) -> u32 {
    x = ((x >> GUMBEL_HASH_SHIFT_U32) ^ x).wrapping_mul(GUMBEL_HASH_MUL_U32);
    x = ((x >> GUMBEL_HASH_SHIFT_U32) ^ x).wrapping_mul(GUMBEL_HASH_MUL_U32);
    (x >> GUMBEL_HASH_SHIFT_U32) ^ x
}

#[inline]
fn gumbel_noise_cpu(seed_lo: u32, seed_hi: u32, idx: u32) -> f32 {
    let h0 = hash_u32_gumbel(idx ^ seed_lo);
    let h1 = hash_u32_gumbel(h0 ^ seed_hi ^ GUMBEL_HASH_SALT_U32);
    let [b0, b1, b2, ..] = (h1 >> GUMBEL_UNIFORM_DISCARD_BITS).to_le_bytes();
    let u16_lo = u16::from_le_bytes([b0, b1]);
    let hi_f32 = f32::from(b2).mul_add(65_536.0, f32::from(u16_lo));
    let u =
        ((hi_f32 + 0.5) / GUMBEL_UNIFORM_GRID).clamp(GUMBEL_UNIFORM_EPS, 1.0 - GUMBEL_UNIFORM_EPS);
    -(-u.ln()).ln()
}

/// Exact CPU reference for `stochastic_sample.tmpl.wgsl` (`L164.C.1`, `L195.A`).
///
/// Evaluates `top-k -> top-p -> temperature -> Gumbel-max` with smallest-token-id tie breaking.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `logits` is empty or [`Error::NanPoisoning`] if all logits
/// are `NaN` or `<= -FLT_MAX`.
pub fn stochastic_sample_cpu(logits: &[f32], params: &StochasticSampleParams) -> Result<TokenId> {
    let n = logits.len().min(params.size as usize);
    if n == 0 {
        return Err(Error::InvalidShape(
            "stochastic_sample_cpu: empty logits".to_owned(),
        ));
    }
    let active = logits.get(..n).ok_or_else(|| {
        Error::InvalidShape("stochastic_sample_cpu: slice out of bounds".to_owned())
    })?;
    let is_cand = |v: f32| !v.is_nan() && v > STOCHASTIC_NEG_INF;
    let mut max_val = STOCHASTIC_NEG_INF;
    let mut any_cand = false;
    for &v in active {
        if is_cand(v) {
            any_cand = true;
            if v > max_val {
                max_val = v;
            }
        }
    }
    if !any_cand {
        return Err(Error::NanPoisoning(
            "stochastic_sample_cpu: all logits NaN or -inf".to_owned(),
        ));
    }
    let mut top_k_key = 0u32;
    if params.top_k > 0 && (params.top_k as usize) < n {
        for step in 0..32u32 {
            let probe = top_k_key | (1u32 << (31 - step));
            let mut cnt = 0u32;
            for &v in active {
                if is_cand(v) && order_key_f32(v) >= probe {
                    cnt = cnt.saturating_add(1);
                }
            }
            if cnt >= params.top_k {
                top_k_key = probe;
            }
        }
    }
    let mut nucleus_key = 0u32;
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut total_mass = 0.0_f32;
        for &v in active {
            if is_cand(v) && order_key_f32(v) >= top_k_key {
                total_mass += (v - max_val).exp();
            }
        }
        let target_mass = params.top_p * total_mass;
        for step in 0..32u32 {
            let probe = nucleus_key | (1u32 << (31 - step));
            let mut mass = 0.0_f32;
            for &v in active {
                let k = order_key_f32(v);
                if is_cand(v) && k >= top_k_key && k >= probe {
                    mass += (v - max_val).exp();
                }
            }
            if mass >= target_mass {
                nucleus_key = probe;
            }
        }
    }
    let temp = params.temperature.max(STOCHASTIC_MIN_TEMPERATURE);
    let mut best_val = STOCHASTIC_NEG_INF;
    let mut best_idx = u32::MAX;
    for (idx, &v) in active.iter().enumerate() {
        let k = order_key_f32(v);
        if is_cand(v)
            && k >= top_k_key
            && k >= nucleus_key
            && let Ok(m) = u32::try_from(idx)
        {
            let p = (v - max_val) / temp + gumbel_noise_cpu(params.seed_lo, params.seed_hi, m);
            if best_idx == u32::MAX
                || p > best_val
                || (p.to_bits() == best_val.to_bits() && m < best_idx)
            {
                best_val = p;
                best_idx = m;
            }
        }
    }
    if best_idx == u32::MAX {
        return Err(Error::NanPoisoning(
            "stochastic_sample_cpu: no surviving candidate".to_owned(),
        ));
    }
    Ok(TokenId::new(best_idx))
}

#[cfg(test)]
mod tests {
    use fast_rands::{Rand, RomuDuoJrRand};
    use flm_common::{Error, TokenId};
    use flm_testkit::tolerance::TOL_CPU_GPU_F32;
    use gpu_compute::{CommandStream, Dispatch, TypedBuffer};

    use super::{
        super::{StochasticSampleParams, argmax_cpu, argmax_masked_cpu, repetition_penalty_cpu},
        SampleReduceParams, compile_sample_reduce_kernel, stochastic_sample_cpu,
        try_record_stochastic_sample_two_stage,
    };

    #[test]
    fn test_argmax_cpu() {
        let logits = [1.0, 5.5, -2.0, 3.2];
        let best = argmax_cpu(&logits).expect("valid logits");
        assert_eq!(best, TokenId::new(1));
    }

    #[test]
    fn test_argmax_cpu_all_nans_returns_nan_poisoning_error() {
        let logits = [f32::NAN, f32::NAN, f32::NAN];
        let err = argmax_cpu(&logits).expect_err("all-NaN logits must error");
        assert!(matches!(err, Error::NanPoisoning(_)));
    }

    #[test]
    fn test_argmax_masked_cpu() {
        let logits = [1.0, 5.5, -2.0, 3.2];
        let mask = [13u32];
        let best = argmax_masked_cpu(&logits, &mask).expect("valid masked logits");
        assert_eq!(best, TokenId::new(3));
    }

    #[test]
    fn test_argmax_masked_cpu_all_nans_returns_nan_poisoning_error() {
        let logits = [f32::NAN, f32::NAN, 3.0, 4.0];
        let mask = [3u32];
        let err = argmax_masked_cpu(&logits, &mask).expect_err("all-NaN allowed must error");
        assert!(matches!(err, Error::NanPoisoning(_)));
    }

    #[test]
    fn test_repetition_penalty_cpu_identity() {
        let mut logits = [1.0, 2.0, -3.0];
        let original = logits;
        let tokens = [TokenId::new(0), TokenId::new(1)];
        repetition_penalty_cpu(&mut logits, &tokens, 1.0);
        for (a, b) in logits.iter().zip(original.iter()) {
            assert!(f64::from((a - b).abs()) < TOL_CPU_GPU_F32);
        }
    }

    #[test]
    fn test_repetition_penalty_cpu_scaling() {
        let mut logits = [2.0, -4.0, 5.0];
        let tokens = [TokenId::new(0), TokenId::new(1)];
        repetition_penalty_cpu(&mut logits, &tokens, 2.0);
        assert!(f64::from((logits[0] - 1.0).abs()) < TOL_CPU_GPU_F32);
        assert!(f64::from((logits[1] - (-8.0)).abs()) < TOL_CPU_GPU_F32);
        assert!(f64::from((logits[2] - 5.0).abs()) < TOL_CPU_GPU_F32);
    }

    #[test]
    fn test_repetition_penalty_cpu_oob_safe() {
        let mut logits = [2.0, -4.0];
        let tokens = [TokenId::new(999)];
        repetition_penalty_cpu(&mut logits, &tokens, 2.0);
        assert!(f64::from((logits[0] - 2.0).abs()) < TOL_CPU_GPU_F32);
        assert!(f64::from((logits[1] - (-4.0)).abs()) < TOL_CPU_GPU_F32);
    }

    #[test]
    fn test_repetition_penalty_cpu_duplicates() {
        let mut logits = [4.0, -2.0];
        let tokens = [TokenId::new(0), TokenId::new(0), TokenId::new(0)];
        repetition_penalty_cpu(&mut logits, &tokens, 2.0);
        assert!(f64::from((logits[0] - 2.0).abs()) < TOL_CPU_GPU_F32);
        assert!(f64::from((logits[1] - (-2.0)).abs()) < TOL_CPU_GPU_F32);
    }

    #[test]
    fn two_stage_stochastic_sample_gpu_matches_cpu_reference() {
        let _guard = flm_testkit::gpu::serial_guard();
        let vk_ctx = match gpu_compute::vulkan::Context::new() {
            Ok(ctx) => ctx,
            Err(err) => {
                flm_testkit::gpu::skip_without_vulkan(&err.to_string());
                return;
            }
        };
        let dev: std::sync::Arc<dyn gpu_compute::ComputeDevice> = std::sync::Arc::new(vk_ctx);
        let mut rng = RomuDuoJrRand::with_seed(0x195A_5A4B);
        let vocab = 4_096_usize;
        let mut logits = Vec::with_capacity(vocab);
        for _ in 0..vocab {
            let [b0, b1, ..] = rng.next().to_le_bytes();
            let u = f32::from(u16::from_le_bytes([b0, b1])) / 65_535.0;
            logits.push((2.0 * u - 1.0) * 4.0);
        }
        let logits_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &logits).expect("logits");
        let out_tok = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[u32::MAX]).expect("out_tok");
        let dev_state = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[0_u32, 0]).expect("state");
        let sr_kernel = compile_sample_reduce_kernel(dev.as_ref()).expect("sample_reduce");

        for (top_k, top_p) in [(20_u32, 0.85_f32), (0_u32, 1.0_f32)] {
            for draw in 0..8_u32 {
                let params = StochasticSampleParams {
                    size: 4_096,
                    temperature: 0.7,
                    top_k,
                    top_p,
                    seed_lo: 0xABCD_0000_u32.wrapping_add(draw),
                    seed_hi: 0x1234_5678_u32.wrapping_mul(draw + 1),
                };
                let mut cmd = CommandStream::recording(std::sync::Arc::clone(&dev)).expect("cmd");
                let out = try_record_stochastic_sample_two_stage(&mut cmd, &logits_buf, &params)
                    .expect("record 2-stage")
                    .expect("must activate");
                let sr = SampleReduceParams {
                    num_candidates: out.num_candidates,
                    temperature: params.temperature,
                    random_u: 0.0,
                    ring_slot: 0,
                };
                cmd.dispatch_with(
                    sr_kernel.as_ref(),
                    Dispatch::linear(1),
                    &[
                        &out.candidate_logits,
                        &out.candidate_indices,
                        &out_tok,
                        &dev_state,
                    ],
                    bytemuck::bytes_of(&sr),
                )
                .expect("dispatch sample_reduce");
                cmd.submit_async().expect("submit");
                cmd.wait().expect("wait");

                let got = TokenId::new(out_tok.read().expect("read")[0]);
                let expected = stochastic_sample_cpu(&logits, &params).expect("cpu ref");
                assert_eq!(got, expected);
            }
        }
    }
}
