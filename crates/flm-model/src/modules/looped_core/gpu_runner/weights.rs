//! Native-quantized, priority-tiered GPU weight loader for [`super::InklingGpuRunner`] (`Track L200`).
//!
//! Uploads `Q8_0`/`Q5_K`/`Q4_K`/`Q6_K`/`Q4_0`/`BF16`/`F32` spine weights and `NVFP4`/K-quant routed
//! experts verbatim with zero dequantization, chunking any tensor exceeding
//! `max_storage_buffer_range` into device-legal banks/row-slices.

use std::sync::Arc;

use flm_common::{Error, Result};
use flm_ops::{
    GpuTensor,
    kernels::{inkling::nvfp4_expert_words, qmv_kquant::kquant_weight_words},
};
use flm_safetensors::GgufTensorType;
use gpu_compute::{ComputeDevice, device::MemoryPriority};

use super::InklingGpuResidencyMode;
pub(super) use super::weights_types::{
    GpuAttnInputNorms, GpuExpertBank, GpuExpertStorage, GpuGlobalAttnInputNorms, GpuLinearWeight,
    GpuLoopController, GpuLoopControllerLayer, GpuOutputChunk, GpuPhysicalLayer, QuantKernelCache,
    StreamedExpertMeta, UploadedInklingWeights, dtype_ord_key, gguf_to_kquant_scheme,
};
use crate::{
    arch::inkling::{
        InklingLoopConfig,
        namer::{
            GGUF_INKLING_ATTN_GATE, GGUF_INKLING_ATTN_K, GGUF_INKLING_ATTN_K_CONV,
            GGUF_INKLING_ATTN_NORM, GGUF_INKLING_ATTN_OUTPUT, GGUF_INKLING_ATTN_POST_CONV,
            GGUF_INKLING_ATTN_Q, GGUF_INKLING_ATTN_Q_CLIP, GGUF_INKLING_ATTN_REL,
            GGUF_INKLING_ATTN_REL_BIAS, GGUF_INKLING_ATTN_REL_CLIP, GGUF_INKLING_ATTN_RES_QUERY,
            GGUF_INKLING_ATTN_SINK_PROJ, GGUF_INKLING_ATTN_V, GGUF_INKLING_ATTN_V_CONV,
            GGUF_INKLING_CTRL_DOWN, GGUF_INKLING_CTRL_FORGET, GGUF_INKLING_CTRL_GAIN,
            GGUF_INKLING_EXP_PROBS_BIAS, GGUF_INKLING_FFN_DOWN_EXPS, GGUF_INKLING_FFN_GATE_INP,
            GGUF_INKLING_FFN_GATE_UP_EXPS, GGUF_INKLING_FFN_NORM, GGUF_INKLING_FFN_POST_CONV,
            GGUF_INKLING_FFN_RES_QUERY, GGUF_INKLING_LOOP_MSG_QUERY, GGUF_INKLING_OUTPUT,
            GGUF_INKLING_OUTPUT_NORM, GGUF_INKLING_OUTPUT_RES_QUERY, GGUF_SUFFIX_WEIGHT,
        },
    },
    modules::looped_core::{
        gguf_loader::{
            GGUF_INKLING_ATTN_K_CONV_PROJ, GGUF_INKLING_ATTN_K_INP_NORM,
            GGUF_INKLING_ATTN_Q_INP_NORM, GGUF_INKLING_ATTN_V_CONV_PROJ,
            GGUF_INKLING_ATTN_V_INP_NORM, LOOP_CTRL_TARGETS, blk_ctrl_name, blk_name,
            blk_stem_name,
        },
        kv_f32::{ONE_USIZE, ZERO_USIZE, checked_mul, shape_err},
        safetensors_loader::{InklingTensorMeta, InklingWeightReader},
    },
};

/// Environment variable configuring bounded GPU expert slot pairs in `StreamedExperts` mode.
pub const ENV_INKLING_GPU_EXPERT_SLOTS: &str = "FLM_INKLING_GPU_EXPERT_SLOTS";
/// Default streamed GPU expert slot capacity per shape pool when VRAM is constrained (`~1.3 GiB`
/// across all 4 `Inkling-2-Mini` shape pools so spine + pools + KV stay `< 3 GiB`).
pub const DEFAULT_STREAMED_EXPERT_SLOTS: usize = 128;
/// VRAM reserve kept on discrete GPUs for KV caches (`~336 MiB` `F32`), convolution rings,
/// scratch buffers, and driver page tables to avoid TTM GDDR6 eviction thrashing.
const DISCRETE_VRAM_RESERVE_BYTES: u64 = 640 * 1024 * 1024;
/// Maximum expert payload (`2 GiB`) auto-placed as `AllResident` when a backend (`wgpu`) reports
/// neither `memory_usage` nor `gtt_available_bytes` (prevents discrete-GPU TDR / OOM).
const UNBUDGETED_AUTO_RESIDENT_LIMIT_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Headroom fraction for discrete GPU (`VRAM + GTT`) `Auto` residency check (`85%`).
const DISCRETE_AUTO_NUM: u128 = 85;
/// Headroom fraction for UMA (e.g. Android `Mali-G710`) `Auto` residency check (`75%`).
const UMA_AUTO_NUM: u128 = 75;
const PERCENT_DENOM: u128 = 100;
const KV_AUTO_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;
const BYTES_PER_U32: usize = 4;
const BYTES_PER_U32_U64: u64 = 4;
const BF16_PER_U32: usize = 2;
const BYTES_PER_F32: usize = 4;
const BYTES_PER_F32_U64: u64 = 4;
const F16_TO_F32_EXPANSION: u64 = 2;
const NO_VRAM_RESERVE_BYTES: u64 = 0;
const MIN_STORAGE_ALIGNMENT_BYTES: u64 = 4;

/// RAII guard restoring [`ComputeDevice::default_memory_priority`] on exit.
struct PriorityGuard<'a> {
    device: &'a dyn ComputeDevice,
    previous: MemoryPriority,
}

impl<'a> PriorityGuard<'a> {
    fn new(device: &'a dyn ComputeDevice) -> Self {
        let previous = device.default_memory_priority();
        Self { device, previous }
    }

    fn set(&self, priority: MemoryPriority) {
        self.device.set_default_memory_priority(priority);
    }
}

impl Drop for PriorityGuard<'_> {
    fn drop(&mut self) {
        self.device.set_default_memory_priority(self.previous);
    }
}

/// RAII guard activating a temporary discrete-GPU pure-VRAM reserve during weight upload and
/// restoring `0` on exit (both normal return and error paths) so subsequent models sharing the
/// same [`ComputeDevice`] never inherit a leaked reserve.
struct VramReserveGuard<'a> {
    device: &'a dyn ComputeDevice,
    active: bool,
}

impl<'a> VramReserveGuard<'a> {
    const fn new(device: &'a dyn ComputeDevice) -> Self {
        Self {
            device,
            active: false,
        }
    }

    fn set(&mut self, reserve_bytes: u64) {
        self.active = true;
        self.device.set_pure_vram_reserve_bytes(reserve_bytes);
    }
}

impl Drop for VramReserveGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.device
                .set_pure_vram_reserve_bytes(NO_VRAM_RESERVE_BYTES);
        }
    }
}

/// Parses optional `FLM_INKLING_GPU_EXPERT_SLOTS`, failing loudly on malformed or tiny values.
pub(super) fn parse_streamed_slots_env(top_k: usize) -> Result<Option<usize>> {
    let raw = match std::env::var(ENV_INKLING_GPU_EXPERT_SLOTS) {
        Ok(val) => val,
        Err(std::env::VarError::NotPresent) => return Ok(None),
        Err(err) => {
            return Err(Error::Config(format!(
                "{ENV_INKLING_GPU_EXPERT_SLOTS} is not valid UTF-8: {err}"
            )));
        }
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(Error::Config(format!(
            "{ENV_INKLING_GPU_EXPERT_SLOTS} cannot be empty"
        )));
    }
    let parsed = trimmed.parse::<usize>().map_err(|err| {
        Error::Config(format!(
            "invalid {ENV_INKLING_GPU_EXPERT_SLOTS}='{trimmed}': {err}"
        ))
    })?;
    if parsed < top_k.max(ONE_USIZE) {
        return Err(Error::Config(format!(
            "{ENV_INKLING_GPU_EXPERT_SLOTS}={parsed} must be >= num_experts_per_tok ({top_k})"
        )));
    }
    Ok(Some(parsed))
}

/// Packs little-endian raw bytes into `u32` words, zero-padding the trailing `0..3` bytes when needed.
pub(super) fn pack_le_u32_padded(raw: &[u8]) -> Vec<u32> {
    let word_len = raw.len().div_ceil(BYTES_PER_U32);
    let mut words = Vec::with_capacity(word_len);
    let (chunks, rem) = raw.as_chunks::<BYTES_PER_U32>();
    for c in chunks {
        words.push(u32::from_le_bytes(*c));
    }
    if !rem.is_empty() {
        let mut tail = [0u8; BYTES_PER_U32];
        for (dst, &src) in tail.iter_mut().zip(rem.iter()) {
            *dst = src;
        }
        words.push(u32::from_le_bytes(tail));
    }
    words
}

fn upload_f32(dev: &Arc<dyn ComputeDevice>, data: &[f32], counter: &mut u64) -> Result<GpuTensor> {
    let bytes = u64::try_from(checked_mul(data.len(), BYTES_PER_F32, "f32 upload bytes")?)
        .map_err(|err| shape_err(format!("f32 upload bytes overflow u64: {err}")))?;
    let tensor = GpuTensor::from_f32(Arc::clone(dev), flm_common::Shape::from([data.len()]), data)?;
    *counter = counter.saturating_add(bytes);
    Ok(tensor)
}

fn upload_raw_u32_bytes(
    dev: &Arc<dyn ComputeDevice>,
    raw: &[u8],
    target_words: usize,
    counter: &mut u64,
) -> Result<GpuTensor> {
    let total_bytes = checked_mul(target_words, BYTES_PER_U32, "u32 upload bytes")?;
    let bytes_u64 = u64::try_from(total_bytes)
        .map_err(|err| shape_err(format!("u32 upload bytes overflow u64: {err}")))?;
    let tensor = GpuTensor::alloc_u32(Arc::clone(dev), flm_common::Shape::from([target_words]))?;
    let aligned_len = raw.len() - (raw.len() % BYTES_PER_U32);
    if aligned_len > 0 {
        let head = raw
            .get(..aligned_len)
            .ok_or_else(|| shape_err("raw aligned slice OOB".to_owned()))?;
        tensor
            .device_buffer()
            .write_bytes(0, head)
            .map_err(|err| Error::Compute(format!("GPU raw weight upload failed: {err}")))?;
    }
    let tail_rem = raw
        .get(aligned_len..)
        .ok_or_else(|| shape_err("raw tail slice OOB".to_owned()))?;
    if !tail_rem.is_empty() {
        let mut pad = [0u8; BYTES_PER_U32];
        for (dst, &b) in pad.iter_mut().zip(tail_rem.iter()) {
            *dst = b;
        }
        let off_u64 = u64::try_from(aligned_len)
            .map_err(|err| shape_err(format!("tail offset overflows u64: {err}")))?;
        tensor
            .device_buffer()
            .write_bytes(off_u64, &pad)
            .map_err(|err| Error::Compute(format!("GPU tail pad upload failed: {err}")))?;
    }
    *counter = counter.saturating_add(bytes_u64);
    Ok(tensor)
}

fn upload_linear_slice(
    dev: &Arc<dyn ComputeDevice>,
    reader: &InklingWeightReader,
    name: &str,
    row_start: usize,
    row_count: usize,
    kernels: &mut QuantKernelCache,
    counter: &mut u64,
) -> Result<GpuLinearWeight> {
    let meta = reader.tensor_meta(name)?;
    let in_features = usize::try_from(
        *meta
            .dims
            .first()
            .ok_or_else(|| shape_err(format!("tensor '{name}' missing dim 0")))?,
    )
    .map_err(|err| shape_err(format!("dim 0 overflow on '{name}': {err}")))?;
    let dtype = meta.dtype;
    let row_bytes = dtype.byte_len_for_numel(in_features)?;
    let byte_start = checked_mul(row_start, row_bytes, "linear row_start")?;
    let byte_len = checked_mul(row_count, row_bytes, "linear row_count")?;
    let raw_cow = reader.read_linear_raw_slice(name, byte_start, byte_len)?;
    let raw = raw_cow.as_ref();

    if let Some(scheme) = gguf_to_kquant_scheme(dtype) {
        kernels.ensure_qmv(dev.as_ref(), dtype, scheme)?;
        let need_words = kquant_weight_words(scheme, row_count, in_features)?;
        let words = upload_raw_u32_bytes(dev, raw, need_words, counter)?;
        return Ok(GpuLinearWeight::Kquant {
            dtype,
            scheme,
            words,
            out_features: row_count,
            in_features,
        });
    }
    if dtype == GgufTensorType::BF16 && in_features.is_multiple_of(BF16_PER_U32) {
        kernels.ensure_bf16(dev.as_ref())?;
        let need_words = checked_mul(
            row_count,
            in_features.div_euclid(BF16_PER_U32),
            "bf16 words",
        )?;
        let words = upload_raw_u32_bytes(dev, raw, need_words, counter)?;
        return Ok(GpuLinearWeight::Bf16 {
            words,
            out_features: row_count,
            in_features,
        });
    }
    if dtype == GgufTensorType::F32 {
        let numel = checked_mul(row_count, in_features, "f32 linear numel")?;
        let f32_tensor = GpuTensor::alloc_f32(Arc::clone(dev), flm_common::Shape::from([numel]))?;
        f32_tensor
            .device_buffer()
            .write_bytes(0, raw)
            .map_err(|err| Error::Compute(format!("GPU F32 upload '{name}' failed: {err}")))?;
        let bytes_u64 = u64::try_from(raw.len())
            .map_err(|err| shape_err(format!("raw len overflow: {err}")))?;
        *counter = counter.saturating_add(bytes_u64);
        return Ok(GpuLinearWeight::F32 {
            weights: f32_tensor,
            out_features: row_count,
            in_features,
        });
    }
    // Decode F16 (or odd-width BF16) slice to F32 with zero quantization loss.
    let mut vals = Vec::with_capacity(checked_mul(row_count, in_features, "decode slice")?);
    for r in row_start..row_start + row_count {
        vals.extend_from_slice(&reader.read_row_f32(name, r)?);
    }
    let weights = upload_f32(dev, &vals, counter)?;
    Ok(GpuLinearWeight::F32 {
        weights,
        out_features: row_count,
        in_features,
    })
}

fn upload_linear(
    dev: &Arc<dyn ComputeDevice>,
    reader: &InklingWeightReader,
    name: &str,
    kernels: &mut QuantKernelCache,
    counter: &mut u64,
) -> Result<GpuLinearWeight> {
    let meta = reader.tensor_meta(name)?;
    let out_features = usize::try_from(
        *meta
            .dims
            .get(ONE_USIZE)
            .ok_or_else(|| shape_err(format!("tensor '{name}' missing dim 1")))?,
    )
    .map_err(|err| shape_err(format!("dim 1 overflow on '{name}': {err}")))?;
    upload_linear_slice(
        dev,
        reader,
        name,
        ZERO_USIZE,
        out_features,
        kernels,
        counter,
    )
}

fn compute_output_chunk_plan(
    dtype: GgufTensorType,
    in_features: usize,
    unpadded_vocab_size: usize,
    max_binding_bytes: u64,
    min_storage_offset_align: u64,
) -> Result<(usize, bool)> {
    let row_bytes = match dtype {
        GgufTensorType::F16 => checked_mul(in_features, BYTES_PER_F32, "f16->f32 row bytes")?,
        GgufTensorType::BF16 if !in_features.is_multiple_of(BF16_PER_U32) => {
            checked_mul(in_features, BYTES_PER_F32, "bf16->f32 row bytes")?
        }
        other => other.byte_len_for_numel(in_features)?,
    };
    if row_bytes == ZERO_USIZE {
        return Err(shape_err("output.weight row_bytes must be > 0".to_owned()));
    }
    let row_bytes_u64 = u64::try_from(row_bytes)
        .map_err(|err| shape_err(format!("output row_bytes overflow u64: {err}")))?;
    let single_row_bytes_u64 = match gguf_to_kquant_scheme(dtype) {
        Some(scheme) => {
            let words = kquant_weight_words(scheme, ONE_USIZE, in_features)?;
            u64::try_from(checked_mul(
                words,
                BYTES_PER_U32,
                "output single row kquant bytes",
            )?)
            .map_err(|err| shape_err(format!("output single row bytes overflow u64: {err}")))?
        }
        None => row_bytes_u64,
    };
    if single_row_bytes_u64 > max_binding_bytes {
        return Err(Error::Compute(format!(
            "single output.weight row ({single_row_bytes_u64} B) exceeds max_storage_buffer_range ({max_binding_bytes} B)"
        )));
    }
    // Every GPU weight upload rounds byte payloads up to 4-byte `u32` words (`kquant_weight_words`
    // rounds `row_count * row_bytes` up by `0..=3` bytes), so `chunk_words * 4 <= max_binding_bytes`
    // holds iff `row_count * row_bytes <= floor(max_binding_bytes / 4) * 4`.
    let effective_max_bytes = max_binding_bytes.div_euclid(BYTES_PER_U32_U64) * BYTES_PER_U32_U64;
    let raw_max_rows_u64 = effective_max_bytes.div_euclid(row_bytes_u64);
    if raw_max_rows_u64 == 0 {
        return Err(Error::Compute(format!(
            "single output.weight row ({single_row_bytes_u64} B) exceeds 4-byte-aligned max_storage_buffer_range ({effective_max_bytes} B)"
        )));
    }
    let raw_max_rows = match usize::try_from(raw_max_rows_u64) {
        Ok(v) => v,
        Err(_overflow) => unpadded_vocab_size,
    };
    let align_bytes = min_storage_offset_align.max(MIN_STORAGE_ALIGNMENT_BYTES);
    let align_elems = match usize::try_from(align_bytes.div_ceil(BYTES_PER_F32_U64)) {
        Ok(v) => v.max(ONE_USIZE),
        Err(_overflow) => ONE_USIZE,
    };
    let (chunk_cap, offset_aligned) = if raw_max_rows >= unpadded_vocab_size {
        (unpadded_vocab_size, true)
    } else if raw_max_rows >= align_elems {
        (raw_max_rows.div_euclid(align_elems) * align_elems, true)
    } else {
        (raw_max_rows, false)
    };
    if chunk_cap > ZERO_USIZE
        && let Some(scheme) = gguf_to_kquant_scheme(dtype)
    {
        let chunk_words = kquant_weight_words(scheme, chunk_cap, in_features)?;
        let chunk_bytes_u64 = u64::try_from(checked_mul(
            chunk_words,
            BYTES_PER_U32,
            "output chunk bytes",
        )?)
        .map_err(|err| shape_err(format!("output chunk bytes overflow u64: {err}")))?;
        if chunk_bytes_u64 > max_binding_bytes {
            return Err(Error::Compute(format!(
                "output.weight chunk ({chunk_cap} rows = {chunk_bytes_u64} B) exceeds max_storage_buffer_range ({max_binding_bytes} B)"
            )));
        }
    }
    Ok((chunk_cap, offset_aligned))
}

fn upload_output_head(
    dev: &Arc<dyn ComputeDevice>,
    reader: &InklingWeightReader,
    unpadded_vocab_size: usize,
    max_binding_bytes: u64,
    kernels: &mut QuantKernelCache,
    counter: &mut u64,
) -> Result<Vec<GpuOutputChunk>> {
    let meta = reader.tensor_meta(GGUF_INKLING_OUTPUT)?;
    let in_features = usize::try_from(
        *meta
            .dims
            .first()
            .ok_or_else(|| shape_err("output.weight missing dim 0".to_owned()))?,
    )
    .map_err(|err| shape_err(format!("output dim 0 overflow: {err}")))?;
    let (chunk_cap, offset_aligned) = compute_output_chunk_plan(
        meta.dtype,
        in_features,
        unpadded_vocab_size,
        max_binding_bytes,
        dev.caps().min_storage_buffer_offset_alignment,
    )?;

    let mut chunks = Vec::new();
    let mut row_start = ZERO_USIZE;
    while row_start < unpadded_vocab_size {
        let row_count = (unpadded_vocab_size - row_start).min(chunk_cap);
        let weight = upload_linear_slice(
            dev,
            reader,
            GGUF_INKLING_OUTPUT,
            row_start,
            row_count,
            kernels,
            counter,
        )?;
        chunks.push(GpuOutputChunk {
            row_start,
            row_count,
            offset_aligned: offset_aligned || row_start == ZERO_USIZE,
            weight,
        });
        row_start += row_count;
    }
    Ok(chunks)
}

fn expert_decoded_bytes(meta: &InklingTensorMeta) -> Result<u64> {
    let desc_u64 = u64::try_from(meta.byte_len)
        .map_err(|err| shape_err(format!("expert desc byte_len overflow: {err}")))?;
    if matches!(meta.dtype, GgufTensorType::F16 | GgufTensorType::BF16) {
        Ok(desc_u64.saturating_mul(F16_TO_F32_EXPANSION))
    } else {
        Ok(desc_u64)
    }
}

fn estimate_expert_total_bytes(
    reader: &InklingWeightReader,
    cfg: &InklingLoopConfig,
) -> Result<u64> {
    let mut total: u64 = 0;
    for ip in ZERO_USIZE..cfg.num_physical_layers {
        for stem in [GGUF_INKLING_FFN_GATE_UP_EXPS, GGUF_INKLING_FFN_DOWN_EXPS] {
            let name = blk_stem_name(ip, stem, GGUF_SUFFIX_WEIGHT);
            let meta = reader.tensor_meta(&name)?;
            total = total.saturating_add(expert_decoded_bytes(&meta)?);
        }
    }
    Ok(total)
}

fn decide_residency_mode_from_budget(
    requested: InklingGpuResidencyMode,
    expert_bytes: u64,
    avail_vram: Option<u64>,
    gtt_avail: Option<u64>,
) -> InklingGpuResidencyMode {
    match requested {
        InklingGpuResidencyMode::AllResident => InklingGpuResidencyMode::AllResident,
        InklingGpuResidencyMode::StreamedExperts => InklingGpuResidencyMode::StreamedExperts,
        InklingGpuResidencyMode::Auto => {
            // Spine weights are already resident; compare remaining experts + KV headroom against
            // still-available VRAM (+ GTT aperture on discrete GPUs).
            let need = u128::from(expert_bytes) + u128::from(KV_AUTO_HEADROOM_BYTES);
            if let Some(gtt) = gtt_avail {
                let mut combined = u128::from(gtt);
                if let Some(v) = avail_vram {
                    combined = combined.saturating_add(u128::from(v));
                }
                if combined > 0 && need * PERCENT_DENOM <= combined * DISCRETE_AUTO_NUM {
                    InklingGpuResidencyMode::AllResident
                } else {
                    InklingGpuResidencyMode::StreamedExperts
                }
            } else if let Some(vram) = avail_vram {
                let budget = u128::from(vram);
                if budget > 0 && need * PERCENT_DENOM <= budget * UMA_AUTO_NUM {
                    InklingGpuResidencyMode::AllResident
                } else {
                    InklingGpuResidencyMode::StreamedExperts
                }
            } else if expert_bytes <= UNBUDGETED_AUTO_RESIDENT_LIMIT_BYTES {
                InklingGpuResidencyMode::AllResident
            } else {
                InklingGpuResidencyMode::StreamedExperts
            }
        }
    }
}

fn decide_residency_mode(
    device: &dyn ComputeDevice,
    requested: InklingGpuResidencyMode,
    expert_bytes: u64,
) -> InklingGpuResidencyMode {
    let avail_vram = device.memory_usage().and_then(|u| u.available_bytes);
    let gtt_avail = device.gtt_available_bytes();
    decide_residency_mode_from_budget(requested, expert_bytes, avail_vram, gtt_avail)
}

fn read_nvfp4_scales(
    reader: &InklingWeightReader,
    name: &str,
    num_experts: usize,
) -> Result<Vec<f32>> {
    let mut scales = Vec::with_capacity(num_experts);
    for e in ZERO_USIZE..num_experts {
        scales.push(reader.read_nvfp4_expert_scale(name, e)?);
    }
    Ok(scales)
}

fn expert_stride_words_for(
    dtype: GgufTensorType,
    out_features: usize,
    in_features: usize,
) -> Result<usize> {
    match dtype {
        GgufTensorType::Nvfp4 => nvfp4_expert_words(out_features, in_features),
        other => match gguf_to_kquant_scheme(other) {
            Some(scheme) => kquant_weight_words(scheme, out_features, in_features),
            None => checked_mul(out_features, in_features, "f32 expert words"),
        },
    }
}

fn upload_packed_expert_banks(
    dev: &Arc<dyn ComputeDevice>,
    reader: &InklingWeightReader,
    meta: &InklingTensorMeta,
    name: &str,
    (num_experts, stride_words): (usize, usize),
    max_binding_bytes: u64,
    counter: &mut u64,
) -> Result<Vec<GpuExpertBank>> {
    let exp_bytes = checked_mul(stride_words, BYTES_PER_U32, "expert stride bytes")?;
    let exp_bytes_u64 = u64::try_from(exp_bytes)
        .map_err(|err| shape_err(format!("expert bytes overflow u64: {err}")))?;
    if exp_bytes_u64 > max_binding_bytes {
        return Err(Error::Compute(format!(
            "single expert of '{name}' ({exp_bytes_u64} B) exceeds max_storage_buffer_range ({max_binding_bytes} B)"
        )));
    }
    let max_per_bank = match usize::try_from(max_binding_bytes.div_euclid(exp_bytes_u64).max(1)) {
        Ok(v) => v.min(num_experts),
        Err(_overflow) => num_experts,
    };
    let mut banks = Vec::new();
    let mut base = ZERO_USIZE;
    while base < num_experts {
        let count = (num_experts - base).min(max_per_bank);
        let bank_words = checked_mul(count, stride_words, "bank_words")?;
        let bank_bytes = checked_mul(bank_words, BYTES_PER_U32, "bank_bytes")?;
        let tensor = GpuTensor::alloc_u32(Arc::clone(dev), flm_common::Shape::from([bank_words]))?;
        let raw_exp_bytes = meta.byte_len.div_euclid(num_experts);
        let fast_slice = if raw_exp_bytes == exp_bytes {
            reader.read_expert_bank_contiguous(name, base, count, exp_bytes)?
        } else {
            None
        };
        if let Some(slice) = fast_slice {
            tensor
                .device_buffer()
                .write_bytes(0, slice)
                .map_err(|err| Error::Compute(format!("expert bank upload '{name}': {err}")))?;
        } else {
            for local in ZERO_USIZE..count {
                let (raw_slice, _) = reader.read_expert_raw_bytes(name, base + local)?;
                let words = pack_le_u32_padded(&raw_slice);
                let off_u64 = u64::try_from(checked_mul(local, exp_bytes, "local exp off")?)
                    .map_err(|err| shape_err(format!("local exp off overflow: {err}")))?;
                tensor
                    .device_buffer()
                    .write_bytes(off_u64, bytemuck::cast_slice(&words))
                    .map_err(|err| Error::Compute(format!("expert upload '{name}': {err}")))?;
            }
        }
        *counter = counter.saturating_add(
            u64::try_from(bank_bytes)
                .map_err(|err| shape_err(format!("bank_bytes overflow u64: {err}")))?,
        );
        banks.push(GpuExpertBank {
            bank_base: base,
            bank_count: count,
            buffer: tensor,
        });
        base += count;
    }
    Ok(banks)
}

fn load_expert_tensor(
    dev: &Arc<dyn ComputeDevice>,
    reader: &InklingWeightReader,
    name: String,
    (out_features, in_features, num_experts): (usize, usize, usize),
    (resident, max_binding_bytes): (bool, u64),
    kernels: &mut QuantKernelCache,
    counter: &mut u64,
) -> Result<GpuExpertStorage> {
    let meta = reader.tensor_meta(&name)?;
    let dtype = meta.dtype;
    let stride_words = expert_stride_words_for(dtype, out_features, in_features)?;
    if let Some(scheme) = gguf_to_kquant_scheme(dtype) {
        kernels.ensure_moe_gather(dev.as_ref(), dtype, scheme)?;
    }
    if !resident {
        let nvfp4_scales = if dtype == GgufTensorType::Nvfp4 {
            Some(read_nvfp4_scales(reader, &name, num_experts)?)
        } else {
            None
        };
        return Ok(GpuExpertStorage::Streamed(StreamedExpertMeta {
            tensor_name: name,
            dtype,
            out_features,
            in_features,
            num_experts,
            expert_stride_words: stride_words,
            nvfp4_scales,
        }));
    }
    if dtype == GgufTensorType::Nvfp4 {
        let scales_vec = read_nvfp4_scales(reader, &name, num_experts)?;
        let scales = upload_f32(dev, &scales_vec, counter)?;
        let banks = upload_packed_expert_banks(
            dev,
            reader,
            &meta,
            &name,
            (num_experts, stride_words),
            max_binding_bytes,
            counter,
        )?;
        return Ok(GpuExpertStorage::ResidentNvfp4 {
            banks,
            scales,
            num_experts,
            expert_stride_words: stride_words,
            out_features,
            in_features,
        });
    }
    if let Some(scheme) = gguf_to_kquant_scheme(dtype) {
        let banks = upload_packed_expert_banks(
            dev,
            reader,
            &meta,
            &name,
            (num_experts, stride_words),
            max_binding_bytes,
            counter,
        )?;
        return Ok(GpuExpertStorage::ResidentKquant {
            dtype,
            scheme,
            banks,
            num_experts,
            expert_stride_words: stride_words,
            out_features,
            in_features,
        });
    }
    if matches!(
        dtype,
        GgufTensorType::F32 | GgufTensorType::BF16 | GgufTensorType::F16
    ) {
        let mut experts = Vec::with_capacity(num_experts);
        for e in ZERO_USIZE..num_experts {
            let vals = reader.read_expert_slice_f32(&name, e)?;
            experts.push(upload_f32(dev, &vals, counter)?);
        }
        return Ok(GpuExpertStorage::ResidentF32 {
            experts,
            out_features,
            in_features,
        });
    }
    Err(Error::InvalidDType(format!(
        "unsupported Inkling GPU expert dtype {dtype:?} for '{name}'"
    )))
}

fn upload_spine_and_controller(
    dev: &Arc<dyn ComputeDevice>,
    reader: &InklingWeightReader,
    cfg: &InklingLoopConfig,
    ip: usize,
    kernels: &mut QuantKernelCache,
    spine_bytes: &mut u64,
) -> Result<GpuPhysicalLayer> {
    let is_swa = cfg.is_physical_layer_local(ip);
    let (q_heads, kv_heads, head_dim) = if is_swa {
        (
            cfg.swa_num_attention_heads,
            cfg.swa_num_key_value_heads,
            cfg.swa_head_dim,
        )
    } else {
        (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
        )
    };
    let attn_res_query = if ip > ZERO_USIZE {
        let v = reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_RES_QUERY))?;
        Some(upload_f32(dev, &v, spine_bytes)?)
    } else {
        None
    };
    let attn_input_norms = if is_swa {
        let v = reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_NORM))?;
        GpuAttnInputNorms::Swa {
            attn_norm: upload_f32(dev, &v, spine_bytes)?,
        }
    } else {
        let qn = reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_Q_INP_NORM))?;
        let kn = reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_K_INP_NORM))?;
        let vn = reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_V_INP_NORM))?;
        GpuAttnInputNorms::Global(Box::new(GpuGlobalAttnInputNorms {
            q_inp_norm: upload_f32(dev, &qn, spine_bytes)?,
            k_inp_norm: upload_f32(dev, &kn, spine_bytes)?,
            v_inp_norm: upload_f32(dev, &vn, spine_bytes)?,
            k_conv_proj: upload_linear(
                dev,
                reader,
                &blk_name(ip, GGUF_INKLING_ATTN_K_CONV_PROJ),
                kernels,
                spine_bytes,
            )?,
            v_conv_proj: upload_linear(
                dev,
                reader,
                &blk_name(ip, GGUF_INKLING_ATTN_V_CONV_PROJ),
                kernels,
                spine_bytes,
            )?,
        }))
    };
    let placeholder_gu = GpuExpertStorage::Streamed(StreamedExpertMeta {
        tensor_name: blk_stem_name(ip, GGUF_INKLING_FFN_GATE_UP_EXPS, GGUF_SUFFIX_WEIGHT),
        dtype: GgufTensorType::F32,
        out_features: ZERO_USIZE,
        in_features: ZERO_USIZE,
        num_experts: ZERO_USIZE,
        expert_stride_words: ZERO_USIZE,
        nvfp4_scales: None,
    });
    let placeholder_dn = GpuExpertStorage::Streamed(StreamedExpertMeta {
        tensor_name: blk_stem_name(ip, GGUF_INKLING_FFN_DOWN_EXPS, GGUF_SUFFIX_WEIGHT),
        dtype: GgufTensorType::F32,
        out_features: ZERO_USIZE,
        in_features: ZERO_USIZE,
        num_experts: ZERO_USIZE,
        expert_stride_words: ZERO_USIZE,
        nvfp4_scales: None,
    });

    Ok(GpuPhysicalLayer {
        is_swa,
        q_heads,
        kv_heads,
        head_dim,
        attn_res_query,
        attn_input_norms,
        wq: upload_linear(
            dev,
            reader,
            &blk_name(ip, GGUF_INKLING_ATTN_Q),
            kernels,
            spine_bytes,
        )?,
        wk: upload_linear(
            dev,
            reader,
            &blk_name(ip, GGUF_INKLING_ATTN_K),
            kernels,
            spine_bytes,
        )?,
        wv: upload_linear(
            dev,
            reader,
            &blk_name(ip, GGUF_INKLING_ATTN_V),
            kernels,
            spine_bytes,
        )?,
        wo: upload_linear(
            dev,
            reader,
            &blk_name(ip, GGUF_INKLING_ATTN_OUTPUT),
            kernels,
            spine_bytes,
        )?,
        wqkv_gate: upload_linear(
            dev,
            reader,
            &blk_name(ip, GGUF_INKLING_ATTN_GATE),
            kernels,
            spine_bytes,
        )?,
        attn_q_clip: upload_f32(
            dev,
            &reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_Q_CLIP))?,
            spine_bytes,
        )?,
        attn_sink_proj: upload_linear(
            dev,
            reader,
            &blk_name(ip, GGUF_INKLING_ATTN_SINK_PROJ),
            kernels,
            spine_bytes,
        )?,
        attn_rel: upload_linear(
            dev,
            reader,
            &blk_name(ip, GGUF_INKLING_ATTN_REL),
            kernels,
            spine_bytes,
        )?,
        attn_rel_bias: upload_f32(
            dev,
            &reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_REL_BIAS))?,
            spine_bytes,
        )?,
        attn_rel_clip: upload_f32(
            dev,
            &reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_REL_CLIP))?,
            spine_bytes,
        )?,
        attn_k_conv: upload_f32(
            dev,
            &reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_K_CONV))?,
            spine_bytes,
        )?,
        attn_v_conv: upload_f32(
            dev,
            &reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_V_CONV))?,
            spine_bytes,
        )?,
        attn_post_conv: upload_f32(
            dev,
            &reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_POST_CONV))?,
            spine_bytes,
        )?,
        ffn_res_query: upload_f32(
            dev,
            &reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_FFN_RES_QUERY))?,
            spine_bytes,
        )?,
        ffn_norm: upload_f32(
            dev,
            &reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_FFN_NORM))?,
            spine_bytes,
        )?,
        ffn_gate_inp: upload_linear(
            dev,
            reader,
            &blk_name(ip, GGUF_INKLING_FFN_GATE_INP),
            kernels,
            spine_bytes,
        )?,
        exp_probs_b: upload_f32(
            dev,
            &reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_EXP_PROBS_BIAS))?,
            spine_bytes,
        )?,
        ffn_post_conv: upload_f32(
            dev,
            &reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_FFN_POST_CONV))?,
            spine_bytes,
        )?,
        gate_up_exps: placeholder_gu,
        down_exps: placeholder_dn,
    })
}

fn upload_loop_layer(
    dev: &Arc<dyn ComputeDevice>,
    reader: &InklingWeightReader,
    ip: usize,
    kernels: &mut QuantKernelCache,
    spine_bytes: &mut u64,
) -> Result<GpuLoopControllerLayer> {
    let msg_query = upload_f32(
        dev,
        &reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_LOOP_MSG_QUERY))?,
        spine_bytes,
    )?;
    let mut load_ctrl = |target: &str| -> Result<GpuLoopController> {
        let down_name = blk_ctrl_name(ip, target, GGUF_INKLING_CTRL_DOWN);
        let meta = reader.tensor_meta(&down_name)?;
        let gate_rank = usize::try_from(
            *meta
                .dims
                .get(ONE_USIZE)
                .ok_or_else(|| shape_err(format!("ctrl down '{down_name}' missing dim 1")))?,
        )
        .map_err(|err| shape_err(format!("gate_rank overflow: {err}")))?;
        Ok(GpuLoopController {
            down: upload_linear(dev, reader, &down_name, kernels, spine_bytes)?,
            gain: upload_linear(
                dev,
                reader,
                &blk_ctrl_name(ip, target, GGUF_INKLING_CTRL_GAIN),
                kernels,
                spine_bytes,
            )?,
            forget: upload_linear(
                dev,
                reader,
                &blk_ctrl_name(ip, target, GGUF_INKLING_CTRL_FORGET),
                kernels,
                spine_bytes,
            )?,
            gate_rank,
        })
    };
    let [tq, tk, tv, tffn] = LOOP_CTRL_TARGETS;
    Ok(GpuLoopControllerLayer {
        msg_query,
        ctrls: [
            load_ctrl(tq)?,
            load_ctrl(tk)?,
            load_ctrl(tv)?,
            load_ctrl(tffn)?,
        ],
    })
}

/// Uploads the full spine (`High` priority) and either resident experts (core looped layers first)
/// or streamed metadata depending on `requested_mode` and device memory headroom.
pub(super) fn upload_inkling_weights(
    dev: &Arc<dyn ComputeDevice>,
    reader: &InklingWeightReader,
    unpadded_vocab_size: usize,
    requested_mode: InklingGpuResidencyMode,
    max_binding_override: Option<u64>,
) -> Result<UploadedInklingWeights> {
    let cfg = reader.config();
    let sched = cfg.schedule;
    let hw_max = dev
        .caps()
        .max_storage_buffer_range
        .min(dev.caps().max_buffer_size);
    let max_binding_bytes = match max_binding_override {
        Some(0) => {
            return Err(Error::InvalidArgument(
                "max_binding_bytes_override must be > 0".to_owned(),
            ));
        }
        Some(ov) => ov.min(hw_max),
        None => hw_max,
    };
    let mut vram_reserve = VramReserveGuard::new(dev.as_ref());
    if dev.gtt_available_bytes().is_some() {
        vram_reserve.set(DISCRETE_VRAM_RESERVE_BYTES);
    }

    let prio = PriorityGuard::new(dev.as_ref());
    prio.set(MemoryPriority::High);

    let mut kernels = QuantKernelCache::default();
    let mut spine_bytes: u64 = 0;

    let output_norm = upload_f32(
        dev,
        &reader.read_tensor_f32(GGUF_INKLING_OUTPUT_NORM)?,
        &mut spine_bytes,
    )?;
    let output_res_query = upload_f32(
        dev,
        &reader.read_tensor_f32(GGUF_INKLING_OUTPUT_RES_QUERY)?,
        &mut spine_bytes,
    )?;
    let output_chunks = upload_output_head(
        dev,
        reader,
        unpadded_vocab_size,
        max_binding_bytes,
        &mut kernels,
        &mut spine_bytes,
    )?;

    let mut layers = Vec::with_capacity(cfg.num_physical_layers);
    for ip in ZERO_USIZE..cfg.num_physical_layers {
        layers.push(upload_spine_and_controller(
            dev,
            reader,
            cfg,
            ip,
            &mut kernels,
            &mut spine_bytes,
        )?);
    }
    let mut loop_layers = Vec::with_capacity(sched.core_layer_count());
    for ip in sched.core_range() {
        loop_layers.push(upload_loop_layer(
            dev,
            reader,
            ip,
            &mut kernels,
            &mut spine_bytes,
        )?);
    }

    let est_expert_bytes = estimate_expert_total_bytes(reader, cfg)?;
    let resolved_mode = decide_residency_mode(dev.as_ref(), requested_mode, est_expert_bytes);
    let is_resident = resolved_mode == InklingGpuResidencyMode::AllResident;

    // Upload core looped layers (visited `num_passes` = 3x/token) BEFORE prelude and coda so the
    // hottest experts pin into remaining on-card GDDR6 VRAM while peripheral layers spill to GTT.
    let mut upload_order = Vec::with_capacity(cfg.num_physical_layers);
    for ip in sched.core_range() {
        upload_order.push((ip, MemoryPriority::Normal));
    }
    for ip in ZERO_USIZE..sched.core_start {
        upload_order.push((ip, MemoryPriority::Low));
    }
    for ip in sched.core_end..sched.num_physical_layers {
        upload_order.push((ip, MemoryPriority::Low));
    }

    let gu_out = checked_mul(cfg.intermediate_size, 2, "gate_up out_features")?;
    let mut expert_bytes: u64 = 0;
    for (ip, layer_prio) in upload_order {
        prio.set(layer_prio);
        let gu_name = blk_stem_name(ip, GGUF_INKLING_FFN_GATE_UP_EXPS, GGUF_SUFFIX_WEIGHT);
        let dn_name = blk_stem_name(ip, GGUF_INKLING_FFN_DOWN_EXPS, GGUF_SUFFIX_WEIGHT);
        let gu = load_expert_tensor(
            dev,
            reader,
            gu_name,
            (gu_out, cfg.hidden_size, cfg.n_routed_experts),
            (is_resident, max_binding_bytes),
            &mut kernels,
            &mut expert_bytes,
        )?;
        let dn = load_expert_tensor(
            dev,
            reader,
            dn_name,
            (cfg.hidden_size, cfg.intermediate_size, cfg.n_routed_experts),
            (is_resident, max_binding_bytes),
            &mut kernels,
            &mut expert_bytes,
        )?;
        let layer_slot = layers
            .get_mut(ip)
            .ok_or_else(|| shape_err(format!("layer slot {ip} OOB during expert upload")))?;
        layer_slot.gate_up_exps = gu;
        layer_slot.down_exps = dn;
    }

    Ok(UploadedInklingWeights {
        output_norm,
        output_res_query,
        output_chunks,
        layers,
        loop_layers,
        quant_kernels: kernels,
        spine_bytes,
        expert_bytes,
        resolved_mode,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decide_residency_mode_zero_avail_vram_uses_streamed() {
        let mode =
            decide_residency_mode_from_budget(InklingGpuResidencyMode::Auto, 1_024, Some(0), None);
        assert_eq!(mode, InklingGpuResidencyMode::StreamedExperts);
        let discrete_zero = decide_residency_mode_from_budget(
            InklingGpuResidencyMode::Auto,
            1_024,
            Some(0),
            Some(0),
        );
        assert_eq!(discrete_zero, InklingGpuResidencyMode::StreamedExperts);
        let uma_fits = decide_residency_mode_from_budget(
            InklingGpuResidencyMode::Auto,
            1024 * 1024,
            Some(2 * 1024 * 1024 * 1024),
            None,
        );
        assert_eq!(uma_fits, InklingGpuResidencyMode::AllResident);
    }

    #[test]
    fn expert_decoded_bytes_doubles_f16_and_bf16() -> Result<()> {
        let mk = |dtype: GgufTensorType, byte_len: usize| InklingTensorMeta {
            dtype,
            dims: vec![64, 64, 2],
            byte_len,
        };
        assert_eq!(expert_decoded_bytes(&mk(GgufTensorType::F16, 4096))?, 8192);
        assert_eq!(expert_decoded_bytes(&mk(GgufTensorType::BF16, 4096))?, 8192);
        assert_eq!(expert_decoded_bytes(&mk(GgufTensorType::F32, 4096))?, 4096);
        assert_eq!(
            expert_decoded_bytes(&mk(GgufTensorType::Nvfp4, 4096))?,
            4096
        );
        Ok(())
    }

    #[test]
    fn output_chunk_plan_rejects_oversized_row_and_accounts_for_kquant_padding() -> Result<()> {
        // Q8_0 with in_features = 32 has row_bytes = 34 -> kquant_weight_words(1) = 9 words = 36 B.
        assert!(matches!(
            compute_output_chunk_plan(GgufTensorType::Q8_0, 32, 64, 34, 256),
            Err(Error::Compute(_))
        ));
        let (cap_one, aligned_one) =
            compute_output_chunk_plan(GgufTensorType::Q8_0, 32, 64, 36, 256)?;
        assert_eq!(cap_one, 1);
        assert!(!aligned_one);
        // 3 rows * 34 B = 102 B -> padded to 26 u32 words = 104 B > 102 B, so max rows must be 2.
        let (cap_two, _) = compute_output_chunk_plan(GgufTensorType::Q8_0, 32, 64, 102, 256)?;
        assert_eq!(cap_two, 2);
        let (cap_three, _) = compute_output_chunk_plan(GgufTensorType::Q8_0, 32, 64, 104, 256)?;
        assert_eq!(cap_three, 3);
        Ok(())
    }
}
