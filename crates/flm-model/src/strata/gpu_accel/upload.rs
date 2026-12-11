//! Bounded-memory (`<= 8 MiB` host/WASM scratch) chunked GPU hot-weight uploader (`L191.C`).
//!
//! Streams `output.weight` (`lm_head`), per-layer `router` (`BF16`), `latent_dense` (`D`/`U`,
//! `Q4_0`/`Q8_0`), and `shared_expert` (`shared_gate`/`shared_up`/`shared_down`) directly from
//! [`StrataWeightBackend`] (`Resident`, `LowRamStream`, or `ByteSources`/`OpfsByteSource`) into
//! device-local [`GpuTensor`] storage without materializing full weight tensors on the CPU heap.

use std::sync::Arc;

use flm_common::{
    DType, Error, Result, Shape, WeightScheme, memory_budget::ResolvedStrataResidency,
};
use flm_ops::tensor::GpuTensor;
use flm_quant::{
    q8_act::BlockQ8_1,
    strata::{STRATA_TYPE_BF16, STRATA_TYPE_Q4_0, STRATA_TYPE_Q8_0},
};
use flm_simd::Q8_BLOCK_ELEMS;
use gpu_compute::{device::ComputeDevice, kernel::ComputeKernel};

use super::{StrataGpuKernels, StrataGpuPolicy};
use crate::strata::{
    layout::{TensorSpan, TrunkLayout},
    storage::{LatentDenseSpec, StrataWeightBackend},
};

/// Raw byte chunk size streamed per upload step (`4 MiB`, exact multiple of `4` B).
///
/// Paired with [`STREAM_UPLOAD_WORDS_CAP`] (`4 MiB` of `u32` words), total transient host/`wasm32`
/// heap scratch during GPU weight upload never exceeds `8 MiB`.
const STREAM_UPLOAD_RAW_CHUNK_BYTES: usize = 4 * 1024 * 1024;
/// Word capacity corresponding to [`STREAM_UPLOAD_RAW_CHUNK_BYTES`] (`1,048,576` `u32`s = `4 MiB`).
const STREAM_UPLOAD_WORDS_CAP: usize = STREAM_UPLOAD_RAW_CHUNK_BYTES.div_euclid(size_of::<u32>());
/// Bytes per `u32` word (`4`).
const BYTES_PER_U32: usize = 4;
/// `f32` element alignment (`64` floats = `256` bytes) satisfying universal Vulkan/WebGPU
/// `minStorageBufferOffsetAlignment` (`<= 256` B) for sub-buffer output bindings.
pub(super) const STORAGE_F32_STRIDE_ALIGN: usize = 64;

/// Kernel family for a VRAM-resident linear weight matrix.
#[derive(Clone)]
pub(super) enum GpuLinearKind {
    /// Native 32-element GGUF block (`Q8_0` or `Q4_0`) evaluated with `qmv_kquant` over `Q8_1`-rounded `f32`.
    KQuant {
        scheme: WeightScheme,
        kernel: Arc<dyn ComputeKernel>,
    },
    /// Packed `BF16` rows evaluated with `strata_bf16_gemv_kernel` (`scale = 1.0`).
    Bf16 { kernel: Arc<dyn ComputeKernel> },
}

/// Single VRAM-resident linear projection (`lm_head` or per-layer `router`).
pub(super) struct ResidentGpuLinear {
    pub(super) kind: GpuLinearKind,
    pub(super) w_q: GpuTensor,
    pub(super) x_buf: GpuTensor,
    pub(super) y_buf: GpuTensor,
    pub(super) in_features: usize,
    pub(super) out_features: usize,
    pub(super) uploaded_bytes: u64,
}

/// VRAM-resident per-layer `latent_dense` (`D` `[G * ELL, H]` + `U[0..G]` `[H, ELL]`).
pub(super) struct ResidentLayerLatentDuGpu {
    pub(super) scheme: WeightScheme,
    pub(super) kernel: Arc<dyn ComputeKernel>,
    pub(super) d_w_q: GpuTensor,
    pub(super) d_in_buf: GpuTensor,
    pub(super) d_out_buf: GpuTensor,
    pub(super) u_group_w_q: Vec<GpuTensor>,
    pub(super) u_x_groups: Vec<GpuTensor>,
    pub(super) u_y_buf: GpuTensor,
    pub(super) u_y_stride_elems: usize,
    pub(super) num_groups: usize,
    pub(super) width: usize,
    pub(super) ell: usize,
    pub(super) uploaded_bytes: u64,
}

/// VRAM-resident per-layer shared `SwiGLU` expert (`shared_gate`, `shared_up`, `shared_down`).
pub(super) struct ResidentLayerSharedExpertGpu {
    pub(super) gate_kind: GpuLinearKind,
    pub(super) up_kind: GpuLinearKind,
    pub(super) down_kind: GpuLinearKind,
    pub(super) down_fused: Option<(WeightScheme, Arc<dyn ComputeKernel>)>,
    pub(super) gate_w_q: GpuTensor,
    pub(super) up_w_q: GpuTensor,
    pub(super) down_w_q: GpuTensor,
    pub(super) x_buf: GpuTensor,
    pub(super) gate_up_y_buf: GpuTensor,
    pub(super) sh_ff_stride_elems: usize,
    pub(super) mid_buf: Option<GpuTensor>,
    pub(super) down_y_buf: GpuTensor,
    pub(super) width: usize,
    pub(super) sh_ff: usize,
    pub(super) uploaded_bytes: u64,
}

/// Reusable host activation/readback scratch avoiding per-token heap allocations.
#[derive(Debug)]
pub(super) struct GpuHostScratch {
    pub(super) q8_blocks: Vec<BlockQ8_1>,
    pub(super) act_f32: Vec<f32>,
    pub(super) readback_f32: Vec<f32>,
}

impl GpuHostScratch {
    pub(super) fn with_capacities(max_act_elems: usize, max_readback_elems: usize) -> Self {
        let q8_len = max_act_elems.div_ceil(Q8_BLOCK_ELEMS).max(1);
        Self {
            q8_blocks: vec![BlockQ8_1::default(); q8_len],
            act_f32: vec![0.0f32; max_act_elems.max(1)],
            readback_f32: vec![0.0f32; max_readback_elems.max(1)],
        }
    }
}

/// All hot weights packed into VRAM for a [`super::StrataGpuAccel`] instance.
pub(super) struct PackedGpuHotWeights {
    pub(super) lm_head: Option<ResidentGpuLinear>,
    pub(super) routers: Vec<Option<ResidentGpuLinear>>,
    pub(super) latent_du: Vec<Option<ResidentLayerLatentDuGpu>>,
    pub(super) shared_experts: Vec<Option<ResidentLayerSharedExpertGpu>>,
    pub(super) host_scratch: GpuHostScratch,
    pub(super) vram_bytes_used: u64,
    pub(super) dispatch_all_uploaded_layers: bool,
}

/// Reusable `<= 8 MiB` chunked uploader converting little-endian raw bytes into `u32` GPU storage.
pub(super) struct ChunkedWeightUploader {
    raw_buf: Vec<u8>,
    words_buf: Vec<u32>,
}

impl ChunkedWeightUploader {
    pub(super) fn with_max_tensor_bytes(max_tensor_bytes: usize) -> Self {
        let raw_cap = max_tensor_bytes
            .clamp(BYTES_PER_U32, STREAM_UPLOAD_RAW_CHUNK_BYTES)
            .next_multiple_of(BYTES_PER_U32);
        let words_cap = raw_cap.div_ceil(BYTES_PER_U32).min(STREAM_UPLOAD_WORDS_CAP);
        Self {
            raw_buf: vec![0u8; words_cap * BYTES_PER_U32],
            words_buf: vec![0u32; words_cap],
        }
    }

    pub(super) fn upload_from_slice(
        &mut self,
        device: &Arc<dyn ComputeDevice>,
        raw: &[u8],
    ) -> Result<GpuTensor> {
        self.upload_range(device, 0, raw.len(), |off, dst| {
            let start = usize::try_from(off)
                .map_err(|_e| Error::InvalidShape("slice upload offset overflow".to_owned()))?;
            let src = raw
                .get(start..start + dst.len())
                .ok_or_else(|| Error::InvalidShape("slice upload out of bounds".to_owned()))?;
            dst.copy_from_slice(src);
            Ok(())
        })
    }

    pub(super) fn upload_range<F>(
        &mut self,
        device: &Arc<dyn ComputeDevice>,
        base_offset: u64,
        byte_len: usize,
        mut read_fn: F,
    ) -> Result<GpuTensor>
    where
        F: FnMut(u64, &mut [u8]) -> Result<()>,
    {
        let total_words = byte_len.div_ceil(BYTES_PER_U32).max(1);
        let gpu_tensor = GpuTensor::alloc_u32(Arc::clone(device), Shape::from([total_words]))?;
        if byte_len == 0 {
            return Ok(gpu_tensor);
        }
        let chunk_cap = self.raw_buf.len().max(BYTES_PER_U32);
        let mut cursor = 0usize;
        while cursor < byte_len {
            let take = (byte_len - cursor).min(chunk_cap);
            let raw_dst = self.raw_buf.get_mut(..take).ok_or_else(|| {
                Error::InvalidShape("uploader raw_buf smaller than chunk".to_owned())
            })?;
            read_fn(base_offset + (cursor as u64), raw_dst)?;
            let words_take = pack_le_bytes_into_words(raw_dst, &mut self.words_buf)?;
            let words_slice = self.words_buf.get(..words_take).ok_or_else(|| {
                Error::InvalidShape("uploader words_buf smaller than chunk".to_owned())
            })?;
            gpu_tensor
                .storage
                .write_bytes(cursor as u64, bytemuck::cast_slice(words_slice))
                .map_err(|e| Error::Compute(format!("GPU chunked weight write failed: {e}")))?;
            cursor += take;
        }
        Ok(gpu_tensor)
    }
}

fn pack_le_bytes_into_words(raw: &[u8], dst_words: &mut [u32]) -> Result<usize> {
    let (chunks, rem) = raw.as_chunks::<BYTES_PER_U32>();
    let total = chunks.len() + usize::from(!rem.is_empty());
    if dst_words.len() < total {
        return Err(Error::InvalidShape(format!(
            "words scratch len {} < needed {total}",
            dst_words.len()
        )));
    }
    for (dst, chunk) in dst_words.iter_mut().zip(chunks.iter()) {
        *dst = u32::from_le_bytes(*chunk);
    }
    if !rem.is_empty()
        && let Some(last_slot) = dst_words.get_mut(chunks.len())
    {
        let mut tail = [0u8; BYTES_PER_U32];
        for (td, &sb) in tail.iter_mut().zip(rem.iter()) {
            *td = sb;
        }
        *last_slot = u32::from_le_bytes(tail);
    }
    Ok(total)
}

#[inline]
pub(in crate::strata) const fn align_f32_stride(elems: usize) -> usize {
    elems.div_ceil(STORAGE_F32_STRIDE_ALIGN) * STORAGE_F32_STRIDE_ALIGN
}

#[inline]
pub(in crate::strata) const fn usize_to_u64_saturating(val: usize) -> u64 {
    val as u64
}

/// Canonical `SSoT` check for whether a native resident-skeleton UMA target skips GPU offload of a
/// sub-[`MIN_AUTO_UMA_SHARED_EXPERT_BYTES`] `shared_expert` under [`StrataGpuPolicy::Auto`].
#[inline]
pub(in crate::strata) fn should_skip_small_uma_shared_expert(
    backend: &StrataWeightBackend,
    is_uma: bool,
    weight_bytes: u64,
) -> bool {
    let is_resident_native_uma = backend.has_resident_skeleton()
        && !cfg!(target_arch = "wasm32")
        && (is_uma || cfg!(target_os = "android") || cfg!(target_os = "macos"));
    is_resident_native_uma && weight_bytes < MIN_AUTO_UMA_SHARED_EXPERT_BYTES
}

#[inline]
pub(super) fn sub_f32_tensor(base: &GpuTensor, elem_offset: usize, elem_len: usize) -> GpuTensor {
    GpuTensor {
        context: Arc::clone(&base.context),
        storage: Arc::clone(&base.storage),
        offset: base.offset + ((elem_offset * size_of::<f32>()) as u64),
        dtype: DType::F32,
        shape: Shape::from([elem_len]),
    }
}

pub(super) fn resolve_linear_kind(
    ggml_type: u32,
    kernels: &StrataGpuKernels,
) -> Option<GpuLinearKind> {
    match ggml_type {
        STRATA_TYPE_Q8_0 => Some(GpuLinearKind::KQuant {
            scheme: WeightScheme::Affine8 {
                group: Q8_BLOCK_ELEMS,
            },
            kernel: Arc::clone(&kernels.qmv_q8_0),
        }),
        STRATA_TYPE_Q4_0 => Some(GpuLinearKind::KQuant {
            scheme: WeightScheme::Affine4 {
                group: Q8_BLOCK_ELEMS,
            },
            kernel: Arc::clone(&kernels.qmv_q4_0),
        }),
        STRATA_TYPE_BF16 => Some(GpuLinearKind::Bf16 {
            kernel: Arc::clone(&kernels.bf16_gemv),
        }),
        _ => None,
    }
}

pub(super) fn upload_linear_from_slice(
    device: &Arc<dyn ComputeDevice>,
    kernels: &StrataGpuKernels,
    uploader: &mut ChunkedWeightUploader,
    raw: &[u8],
    ggml_type: u32,
    in_features: usize,
    out_features: usize,
) -> Result<Option<ResidentGpuLinear>> {
    let Some(kind) = resolve_linear_kind(ggml_type, kernels) else {
        return Ok(None);
    };
    let words_len = raw.len().div_ceil(BYTES_PER_U32).max(1);
    let uploaded_bytes = ((words_len + in_features + out_features) * size_of::<u32>()) as u64;
    let w_q = uploader.upload_from_slice(device, raw)?;
    let x_buf = GpuTensor::alloc_f32(Arc::clone(device), Shape::from([in_features]))?;
    let y_buf = GpuTensor::alloc_f32(Arc::clone(device), Shape::from([out_features]))?;
    Ok(Some(ResidentGpuLinear {
        kind,
        w_q,
        x_buf,
        y_buf,
        in_features,
        out_features,
        uploaded_bytes,
    }))
}

fn upload_skeleton_span(
    device: &Arc<dyn ComputeDevice>,
    kernels: &StrataGpuKernels,
    uploader: &mut ChunkedWeightUploader,
    backend: &StrataWeightBackend,
    span: TensorSpan,
) -> Result<Option<ResidentGpuLinear>> {
    let Some(kind) = resolve_linear_kind(span.ggml_type, kernels) else {
        return Ok(None);
    };
    let words_len = span.byte_len.div_ceil(BYTES_PER_U32).max(1);
    let uploaded_bytes = ((words_len + span.ne0 + span.ne1) * size_of::<u32>()) as u64;
    let w_q = uploader.upload_range(device, span.file_offset, span.byte_len, |off, dst| {
        backend.read_skeleton_range(off, dst)
    })?;
    let x_buf = GpuTensor::alloc_f32(Arc::clone(device), Shape::from([span.ne0]))?;
    let y_buf = GpuTensor::alloc_f32(Arc::clone(device), Shape::from([span.ne1]))?;
    Ok(Some(ResidentGpuLinear {
        kind,
        w_q,
        x_buf,
        y_buf,
        in_features: span.ne0,
        out_features: span.ne1,
        uploaded_bytes,
    }))
}

fn upload_layer_du(
    device: &Arc<dyn ComputeDevice>,
    kernels: &StrataGpuKernels,
    uploader: &mut ChunkedWeightUploader,
    backend: &StrataWeightBackend,
    du: &LatentDenseSpec,
    layer: usize,
) -> Result<ResidentLayerLatentDuGpu> {
    let (scheme, kernel) = if du.is_q4 {
        (
            WeightScheme::Affine4 {
                group: Q8_BLOCK_ELEMS,
            },
            Arc::clone(&kernels.qmv_q4_0),
        )
    } else {
        (
            WeightScheme::Affine8 {
                group: Q8_BLOCK_ELEMS,
            },
            Arc::clone(&kernels.qmv_q8_0),
        )
    };
    let d_off = du.layer_d_offset(layer);
    let d_w_q = uploader.upload_range(device, d_off, du.layer_d_bytes, |off, dst| {
        backend.read_du_range(off, dst)
    })?;
    let d_in_buf = GpuTensor::alloc_f32(Arc::clone(device), Shape::from([du.hidden_dim]))?;
    let d_out_buf = GpuTensor::alloc_f32(
        Arc::clone(device),
        Shape::from([du.num_groups * du.latent_dim]),
    )?;

    let u_base = du.layer_u_offset(layer);
    let mut u_group_w_q = Vec::with_capacity(du.num_groups);
    let mut u_x_groups = Vec::with_capacity(du.num_groups);
    for grp in 0..du.num_groups {
        let g_off = u_base + (grp as u64) * (du.u_group_bytes as u64);
        let uw = uploader.upload_range(device, g_off, du.u_group_bytes, |off, dst| {
            backend.read_du_range(off, dst)
        })?;
        let ux = GpuTensor::alloc_f32(Arc::clone(device), Shape::from([du.latent_dim]))?;
        u_group_w_q.push(uw);
        u_x_groups.push(ux);
    }
    let u_y_stride_elems = align_f32_stride(du.hidden_dim);
    let u_y_buf = GpuTensor::alloc_f32(
        Arc::clone(device),
        Shape::from([du.num_groups * u_y_stride_elems]),
    )?;
    let scratch_elems = du.hidden_dim
        + du.num_groups * du.latent_dim
        + du.num_groups * du.latent_dim
        + du.num_groups * u_y_stride_elems;
    let uploaded_bytes =
        (du.layer_d_bytes + du.layer_u_bytes + scratch_elems * size_of::<f32>()) as u64;
    Ok(ResidentLayerLatentDuGpu {
        scheme,
        kernel,
        d_w_q,
        d_in_buf,
        d_out_buf,
        u_group_w_q,
        u_x_groups,
        u_y_buf,
        u_y_stride_elems,
        num_groups: du.num_groups,
        width: du.hidden_dim,
        ell: du.latent_dim,
        uploaded_bytes,
    })
}

fn resolve_fused_swiglu_down(
    ggml_type: u32,
    kernels: &StrataGpuKernels,
) -> Option<(WeightScheme, Arc<dyn ComputeKernel>)> {
    match ggml_type {
        STRATA_TYPE_Q8_0 => Some((
            WeightScheme::Affine8 {
                group: Q8_BLOCK_ELEMS,
            },
            Arc::clone(&kernels.swiglu_down_q8_0),
        )),
        STRATA_TYPE_Q4_0 => Some((
            WeightScheme::Affine4 {
                group: Q8_BLOCK_ELEMS,
            },
            Arc::clone(&kernels.swiglu_down_q4_0),
        )),
        _ => None,
    }
}

/// Byte spans for a layer's shared expert (`gate`, `up`, `down`) projections.
#[derive(Debug, Clone, Copy)]
struct SharedExpertSpans {
    gate: TensorSpan,
    up: TensorSpan,
    down: TensorSpan,
}

fn upload_layer_shared_expert(
    device: &Arc<dyn ComputeDevice>,
    kernels: &StrataGpuKernels,
    uploader: &mut ChunkedWeightUploader,
    backend: &StrataWeightBackend,
    spans: SharedExpertSpans,
) -> Result<Option<ResidentLayerSharedExpertGpu>> {
    let SharedExpertSpans { gate, up, down } = spans;
    let (Some(gate_kind), Some(up_kind), Some(down_kind)) = (
        resolve_linear_kind(gate.ggml_type, kernels),
        resolve_linear_kind(up.ggml_type, kernels),
        resolve_linear_kind(down.ggml_type, kernels),
    ) else {
        return Ok(None);
    };
    let down_fused = resolve_fused_swiglu_down(down.ggml_type, kernels);
    let width = gate.ne0;
    let sh_ff = gate.ne1;
    let gate_w_q = uploader.upload_range(device, gate.file_offset, gate.byte_len, |off, dst| {
        backend.read_skeleton_range(off, dst)
    })?;
    let up_w_q = uploader.upload_range(device, up.file_offset, up.byte_len, |off, dst| {
        backend.read_skeleton_range(off, dst)
    })?;
    let down_w_q = uploader.upload_range(device, down.file_offset, down.byte_len, |off, dst| {
        backend.read_skeleton_range(off, dst)
    })?;
    let sh_ff_stride_elems = align_f32_stride(sh_ff);
    let x_buf = GpuTensor::alloc_f32(Arc::clone(device), Shape::from([width]))?;
    let gate_up_y_buf =
        GpuTensor::alloc_f32(Arc::clone(device), Shape::from([2 * sh_ff_stride_elems]))?;
    let mid_buf = if down_fused.is_none() {
        Some(GpuTensor::alloc_f32(
            Arc::clone(device),
            Shape::from([sh_ff]),
        )?)
    } else {
        None
    };
    let down_y_buf = GpuTensor::alloc_f32(Arc::clone(device), Shape::from([width]))?;
    let mid_elems = if mid_buf.is_some() { sh_ff } else { 0 };
    let scratch_bytes =
        ((width + 2 * sh_ff_stride_elems + mid_elems + width) * size_of::<f32>()) as u64;
    let uploaded_bytes = (gate.byte_len + up.byte_len + down.byte_len) as u64 + scratch_bytes;
    Ok(Some(ResidentLayerSharedExpertGpu {
        gate_kind,
        up_kind,
        down_kind,
        down_fused,
        gate_w_q,
        up_w_q,
        down_w_q,
        x_buf,
        gate_up_y_buf,
        sh_ff_stride_elems,
        mid_buf,
        down_y_buf,
        width,
        sh_ff,
        uploaded_bytes,
    }))
}

#[inline]
const fn linear_span_need_bytes(span: TensorSpan) -> u64 {
    (span.byte_len as u64).saturating_add(((span.ne0 + span.ne1) * size_of::<f32>()) as u64)
}

/// Maximum CPU worker count at which `StrataGpuPolicy::Auto` still offloads `shared_expert` onto
/// a discrete `PCIe` GPU (`L195.C`). Above `8` SIMD workers, host L3/DDR5 executes all 48 layers'
/// `250 MB` `shared_expert` in `~5.4 ms/tok` without `PCIe` roundtrips or `240 MiB` VRAM overhead.
pub(super) const AUTO_DISCRETE_SHARED_EXPERT_MAX_CPU_WORKERS: usize = 8;
/// Minimum combined `shared_expert` (`gate + up + down`) weight bytes (`16 MiB`) required before
/// `StrataGpuPolicy::Auto` offloads a layer's `shared_expert` onto a Unified (`UMA`) mobile/iGPU.
///
/// Smaller `shared_expert` projections (e.g. `4.98 MiB` `640 × 2560 × 3` `Q8_0`) run
/// in `< 0.4 ms` on 4 NEON performance cores, whereas waking a mobile GPU + `vkQueueSubmit` +
/// fence-wait + non-coherent flush adds `+4.5 ms/layer` (`+216 ms/tok`) and `+64s` shader boot.
pub(in crate::strata) const MIN_AUTO_UMA_SHARED_EXPERT_BYTES: u64 = 16 * 1024 * 1024;

struct HotPackContext<'a> {
    device: &'a Arc<dyn ComputeDevice>,
    kernels: &'a StrataGpuKernels,
    backend: &'a StrataWeightBackend,
    vram_budget_bytes: u64,
    max_bind: u64,
    used_bytes: u64,
    uploader: ChunkedWeightUploader,
}

fn pack_optional_lm_head(
    ctx: &mut HotPackContext<'_>,
    policy: StrataGpuPolicy,
    is_uma: bool,
    layout: &TrunkLayout,
) -> Result<Option<ResidentGpuLinear>> {
    // Pack `output.weight` (`lm_head`) ONLY when requested (`ForceLmHead`/`ForceAll`) or when
    // `LowRamStream` runs on a Discrete GPU without host-resident/clean-mmap `lm_head` (`L195.C`).
    // On `ResidentFast` (`5.9 ms` 8-ch DDR5 CPU vs `15.8 ms` `PCIe` VK + `18s` upload!) and Unified
    // mobile `LowRamStream` (clean `mmap`), keeping `lm_head` on host beats GPU roundtrip and saves
    // `675.4 MB` of VRAM for all 48 layers' async-overlapped `shared_expert` (`250.7 MB`)!
    let want_lm_head = match policy {
        StrataGpuPolicy::Disabled => false,
        StrataGpuPolicy::ForceLmHead | StrataGpuPolicy::ForceAll => true,
        StrataGpuPolicy::Auto => {
            ctx.backend.residency() == ResolvedStrataResidency::LowRamStream
                && !is_uma
                && ctx.backend.resident_lm_head_bytes(layout)?.is_none()
        }
    };
    let out_span = layout.output_weight;
    if out_span.byte_len == 0 {
        return Ok(None);
    }
    let out_need = linear_span_need_bytes(out_span);
    let can_try_lm = want_lm_head
        && resolve_linear_kind(out_span.ggml_type, ctx.kernels).is_some()
        && (out_span.byte_len as u64) <= ctx.max_bind
        && (policy == StrataGpuPolicy::ForceLmHead
            || ctx.used_bytes.saturating_add(out_need) <= ctx.vram_budget_bytes);
    if can_try_lm {
        match upload_skeleton_span(
            ctx.device,
            ctx.kernels,
            &mut ctx.uploader,
            ctx.backend,
            out_span,
        ) {
            Ok(Some(res_lm)) => {
                ctx.used_bytes = ctx.used_bytes.saturating_add(res_lm.uploaded_bytes);
                Ok(Some(res_lm))
            }
            Ok(None) if policy == StrataGpuPolicy::ForceLmHead => Err(Error::Compute(format!(
                "ForceLmHead unsupported output.weight type {}",
                out_span.ggml_type
            ))),
            Ok(None) => Ok(None),
            Err(err) if policy == StrataGpuPolicy::ForceLmHead => Err(err),
            Err(err) => {
                tracing::warn!(
                    device = %ctx.device.name(),
                    bytes = out_span.byte_len,
                    error = %err,
                    "skipping optional GPU lm_head upload; continuing with remaining hot weights"
                );
                Ok(None)
            }
        }
    } else if policy == StrataGpuPolicy::ForceLmHead {
        Err(Error::Compute(format!(
            "ForceLmHead could not upload output.weight (type={}, bytes={}, max_binding={})",
            out_span.ggml_type, out_span.byte_len, ctx.max_bind
        )))
    } else {
        Ok(None)
    }
}

fn pack_sync_routers_and_du(
    ctx: &mut HotPackContext<'_>,
    layout: &TrunkLayout,
    du: &LatentDenseSpec,
    u_stride: usize,
    max_sync_layers: usize,
    routers: &mut [Option<ResidentGpuLinear>],
    latent_du: &mut [Option<ResidentLayerLatentDuGpu>],
) {
    for (layer, slot) in layout
        .layers
        .iter()
        .zip(routers.iter_mut())
        .take(max_sync_layers)
    {
        if layer.span_bytes == 0 || layer.moe.router.byte_len == 0 {
            continue;
        }
        let r_span = layer.moe.router;
        let r_need = linear_span_need_bytes(r_span);
        if (r_span.byte_len as u64) > ctx.max_bind
            || ctx.used_bytes.saturating_add(r_need) > ctx.vram_budget_bytes
        {
            break;
        }
        match upload_skeleton_span(
            ctx.device,
            ctx.kernels,
            &mut ctx.uploader,
            ctx.backend,
            r_span,
        ) {
            Ok(Some(res_router)) => {
                ctx.used_bytes = ctx.used_bytes.saturating_add(res_router.uploaded_bytes);
                *slot = Some(res_router);
            }
            Ok(None) => break,
            Err(err) => {
                tracing::debug!(layer = layer.index, error = %err, "stopping GPU router upload");
                break;
            }
        }
    }

    let du_scratch_bytes =
        ((du.hidden_dim + 2 * du.num_groups * du.latent_dim + du.num_groups * u_stride)
            * size_of::<f32>()) as u64;
    let per_layer_du_need =
        ((du.layer_d_bytes + du.layer_u_bytes) as u64).saturating_add(du_scratch_bytes);
    let du_fits_bind = du.resident_layer_count > 0
        && du.layer_d_bytes > 0
        && du.layer_u_bytes > 0
        && (du.layer_d_bytes as u64) <= ctx.max_bind
        && (du.u_group_bytes as u64) <= ctx.max_bind;
    if du_fits_bind {
        for (l, slot) in latent_du.iter_mut().enumerate().take(max_sync_layers) {
            if !du.contains_layer(l) {
                continue;
            }
            if ctx.used_bytes.saturating_add(per_layer_du_need) > ctx.vram_budget_bytes {
                break;
            }
            match upload_layer_du(
                ctx.device,
                ctx.kernels,
                &mut ctx.uploader,
                ctx.backend,
                du,
                l,
            ) {
                Ok(res_du) => {
                    ctx.used_bytes = ctx.used_bytes.saturating_add(res_du.uploaded_bytes);
                    *slot = Some(res_du);
                }
                Err(err) => {
                    tracing::debug!(layer = l, error = %err, "stopping GPU latent_dense upload");
                    break;
                }
            }
        }
    }
}

fn pack_async_shared_experts(
    ctx: &mut HotPackContext<'_>,
    layout: &TrunkLayout,
    policy: StrataGpuPolicy,
    is_uma: bool,
    max_shared_layers: usize,
    shared_experts: &mut [Option<ResidentLayerSharedExpertGpu>],
) {
    for (layer, slot) in layout
        .layers
        .iter()
        .zip(shared_experts.iter_mut())
        .take(max_shared_layers)
    {
        if layer.span_bytes == 0
            || layer.moe.shared_gate.byte_len == 0
            || layer.moe.shared_up.byte_len == 0
            || layer.moe.shared_down.byte_len == 0
        {
            continue;
        }
        let (g_sp, u_sp, d_sp) = (
            layer.moe.shared_gate,
            layer.moe.shared_up,
            layer.moe.shared_down,
        );
        let weight_bytes = usize_to_u64_saturating(g_sp.byte_len + u_sp.byte_len + d_sp.byte_len);
        if policy == StrataGpuPolicy::Auto
            && should_skip_small_uma_shared_expert(ctx.backend, is_uma, weight_bytes)
        {
            continue;
        }
        let max_sh_bind = g_sp.byte_len.max(u_sp.byte_len).max(d_sp.byte_len) as u64;
        let has_fused_down = resolve_fused_swiglu_down(d_sp.ggml_type, ctx.kernels).is_some();
        let mid_extra = if has_fused_down { 0 } else { g_sp.ne1 };
        let sh_need = weight_bytes
            + ((2 * g_sp.ne0 + 2 * align_f32_stride(g_sp.ne1) + mid_extra) * size_of::<f32>())
                as u64;
        if max_sh_bind > ctx.max_bind
            || ctx.used_bytes.saturating_add(sh_need) > ctx.vram_budget_bytes
        {
            break;
        }
        match upload_layer_shared_expert(
            ctx.device,
            ctx.kernels,
            &mut ctx.uploader,
            ctx.backend,
            SharedExpertSpans {
                gate: g_sp,
                up: u_sp,
                down: d_sp,
            },
        ) {
            Ok(Some(res_sh)) => {
                ctx.used_bytes = ctx.used_bytes.saturating_add(res_sh.uploaded_bytes);
                *slot = Some(res_sh);
            }
            Ok(None) => break,
            Err(err) => {
                tracing::debug!(layer = layer.index, error = %err, "stopping GPU shared_expert upload");
                break;
            }
        }
    }
}

/// Greedily pack `lm_head`, per-layer `router`, `latent_dense` `D`/`U`, and `shared_expert`
/// weights from `backend` into `device` up to `vram_budget_bytes` (`L191.C`, `L195.C`).
pub(super) fn pack_hot_weights_from_backend(
    device: &Arc<dyn ComputeDevice>,
    kernels: &StrataGpuKernels,
    policy: StrataGpuPolicy,
    vram_budget_bytes: u64,
    backend: &StrataWeightBackend,
    layout: &TrunkLayout,
    spec: super::HotWeightPackSpec<'_>,
) -> Result<PackedGpuHotWeights> {
    let super::HotWeightPackSpec { du, profile_is_uma } = spec;
    let n_layers = layout.layers.len();
    let mut routers: Vec<Option<ResidentGpuLinear>> =
        std::iter::repeat_with(|| None).take(n_layers).collect();
    let mut latent_du: Vec<Option<ResidentLayerLatentDuGpu>> =
        std::iter::repeat_with(|| None).take(n_layers).collect();
    let mut shared_experts: Vec<Option<ResidentLayerSharedExpertGpu>> =
        std::iter::repeat_with(|| None).take(n_layers).collect();

    let max_sh_ff = layout
        .layers
        .iter()
        .map(|l| l.moe.shared_gate.ne1)
        .fold(0, usize::max);
    let max_act = du
        .hidden_dim
        .max(du.latent_dim)
        .max(layout.output_weight.ne0)
        .max(max_sh_ff);
    let u_stride = align_f32_stride(du.hidden_dim);
    let sh_stride = align_f32_stride(max_sh_ff);
    let max_readback = (du.num_groups * u_stride)
        .max(du.num_groups * du.latent_dim)
        .max(2 * sh_stride)
        .max(layout.output_weight.ne1);
    let host_scratch = GpuHostScratch::with_capacities(max_act, max_readback);

    if policy == StrataGpuPolicy::Disabled {
        return Ok(PackedGpuHotWeights {
            lm_head: None,
            routers,
            latent_du,
            shared_experts,
            host_scratch,
            vram_bytes_used: 0,
            dispatch_all_uploaded_layers: false,
        });
    }

    let caps = device.caps();
    let is_uma = profile_is_uma
        || cfg!(target_os = "android")
        || cfg!(target_os = "macos")
        || cfg!(target_arch = "wasm32")
        || (caps.upload_strategy == gpu_compute::caps::UploadStrategy::DirectUnified
            && !matches!(caps.kind_hint, gpu_compute::DeviceKindHint::Cpu));
    let max_bind = caps.max_storage_buffer_range.min(caps.max_buffer_size);
    let max_cand_bytes = layout
        .output_weight
        .byte_len
        .max(du.layer_d_bytes)
        .max(du.u_group_bytes);
    let mut ctx = HotPackContext {
        device,
        kernels,
        backend,
        vram_budget_bytes,
        max_bind,
        used_bytes: 0,
        uploader: ChunkedWeightUploader::with_max_tensor_bytes(max_cand_bytes),
    };

    let lm_head = pack_optional_lm_head(&mut ctx, policy, is_uma, layout)?;

    // Under `Auto`, skip synchronous critical-path `router` (`2.6 MB` BF16 = ~25 µs on SIMD CPU vs
    // blocking Vulkan fence-wait) and `latent_du` (`5` `PCIe` roundtrips/layer), reserving VRAM /
    // `uma_gpu` exclusively for async-overlapped fused `shared_expert` across all `n_layers` (`L195.C`)!
    let max_sync_layers = match policy {
        StrataGpuPolicy::ForceAll => n_layers,
        StrataGpuPolicy::Disabled | StrataGpuPolicy::ForceLmHead | StrataGpuPolicy::Auto => 0,
    };
    let max_shared_layers = match policy {
        StrataGpuPolicy::Disabled | StrataGpuPolicy::ForceLmHead => 0,
        StrataGpuPolicy::Auto => {
            if is_uma
                || matches!(backend, StrataWeightBackend::ByteSources(_))
                || flm_quant::strata::strata_worker_count()
                    <= AUTO_DISCRETE_SHARED_EXPERT_MAX_CPU_WORKERS
            {
                n_layers
            } else {
                0
            }
        }
        StrataGpuPolicy::ForceAll => n_layers,
    };

    pack_sync_routers_and_du(
        &mut ctx,
        layout,
        du,
        u_stride,
        max_sync_layers,
        &mut routers,
        &mut latent_du,
    );
    pack_async_shared_experts(
        &mut ctx,
        layout,
        policy,
        is_uma,
        max_shared_layers,
        &mut shared_experts,
    );

    let dispatch_all_uploaded_layers = shared_experts.iter().any(Option::is_some)
        || routers.iter().any(Option::is_some)
        || latent_du.iter().any(Option::is_some);
    Ok(PackedGpuHotWeights {
        lm_head,
        routers,
        latent_du,
        shared_experts,
        host_scratch,
        vram_bytes_used: ctx.used_bytes,
        dispatch_all_uploaded_layers,
    })
}
