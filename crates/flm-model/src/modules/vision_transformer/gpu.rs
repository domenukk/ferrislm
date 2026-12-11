//! GPU compute acceleration for [`VisionTransformerBlock`] and shared multimodal GPU helpers (`L172.D.1`, `L180.E`).
//!
//! Caches persistent device weight buffers per `(Weak<dyn ComputeDevice>, digest)` and batches all
//! multi-head `Q`/`K`/`V` projections, 2D `RoPE`, attention score/softmax/context waves, `O`
//! projections, and `MLP` stages into a single command-recorder submission with zero intermediate
//! `submit_and_wait` stalls and zero weight re-uploads on warm calls.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result, Shape};
use flm_ops::{
    kernels::{
        ELEMENTWISE_WORKGROUP_SIZE, GemmF32Spec, GemmLayout, SWIGLU_MODE_SILU_MUL,
        SWIGLU_WORKGROUP_SIZE, SwigluParams,
        elementwise::{ElementwiseParams, softmax_inplace_cpu},
        gemm_f32::{gemm_f32_cpu, record_gemm_f32},
        norm::NormParams,
    },
    registry::{KernelRegistry, dispatch_with},
    tensor::GpuTensor,
};
use gpu_compute::{
    ComputeDevice, ComputeKernel, Dispatch, KernelId, PerDevice, Stage, layout::ShaderType,
    recorder::CommandRecorder,
};

use super::{
    VIT_RMSNORM_EPS, VIT_ROPE_THETA, VisionError, VisionTransformerBlock, VitRopeMode,
    WindowMaskKind, apply_2d_rope_in_place, build_spatial_window_mask,
    device_cache::{
        CachedDeviceTensor, WeakDeviceWeightCache, WeightDigestBuilder, record_vit_submission,
    },
    extract_matrix_cols, pad_or_slice_f32, usize_to_f32_nonneg,
};
use crate::modules::device_kernel_cache::{CachedKernel, get_or_compile_per_device};

const VIT_SOFTMAX_WORKGROUP_SIZE: u32 = 256;
const VIT_ROPE_WORKGROUP_SIZE: u32 = 64;
const SOFTMAX_ENTRY_POINT: &str = "softmax_kernel";
const ROPE_2D_ENTRY_POINT: &str = "vit_rope_2d_main";
const ID_VIT_SOFTMAX: KernelId = KernelId::new("vit_row_softmax");
const ID_VIT_ROPE_2D: KernelId = KernelId::new("vit_rope_2d_general");
const ROPE_LAYOUT_INTERLEAVED: u32 = 0;
const ROPE_LAYOUT_NEOX: u32 = 1;
const COORDS_PER_PATCH_2D: usize = 2;
const VIT_BLOCK_DIGEST_TAG: u64 = 0x5649_545F_424C_4B31;
const VIT_GRID_DIGEST_TAG: u64 = 0x5649_545F_4752_4944;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Rope2dLayout {
    Interleaved,
    Neox,
}

impl Rope2dLayout {
    const fn mode_flag(self) -> u32 {
        match self {
            Self::Interleaved => ROPE_LAYOUT_INTERLEAVED,
            Self::Neox => ROPE_LAYOUT_NEOX,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
struct RowSoftmaxParams {
    cols: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
struct VitRope2dParams {
    num_tokens: u32,
    head_dim: u32,
    half_dim: u32,
    pair_count: u32,
    layout_mode: u32,
    theta: f32,
    pad0: u32,
    pad1: u32,
}

#[derive(Debug)]
struct VitHeadDeviceWeights {
    q: CachedDeviceTensor,
    k: CachedDeviceTensor,
    v: CachedDeviceTensor,
    o: CachedDeviceTensor,
}

#[derive(Debug)]
struct VitBlockDeviceWeights {
    norm1_w: CachedDeviceTensor,
    heads: Vec<VitHeadDeviceWeights>,
    mlp: Option<(CachedDeviceTensor, CachedDeviceTensor, CachedDeviceTensor)>,
}

#[derive(Debug)]
pub(super) struct CachedSpatialGrid {
    pub(super) coords: Vec<[u32; 2]>,
    pub(super) coords_gpu: CachedDeviceTensor,
    pub(super) win_mask_cpu: Option<Vec<f32>>,
    pub(super) win_mask_gpu: Option<CachedDeviceTensor>,
}

#[derive(Debug)]
struct VitBlockScratch {
    normed: CachedDeviceTensor,
    after_attn: CachedDeviceTensor,
    q_heads: Vec<CachedDeviceTensor>,
    k_heads: Vec<CachedDeviceTensor>,
    v_heads: Vec<CachedDeviceTensor>,
    scores_heads: Vec<CachedDeviceTensor>,
    probs_heads: Vec<CachedDeviceTensor>,
    ctx_heads: Vec<CachedDeviceTensor>,
    mlp_scratch: Option<(CachedDeviceTensor, CachedDeviceTensor, CachedDeviceTensor)>,
}

static VIT_BLOCK_WEIGHT_CACHE: WeakDeviceWeightCache<VitBlockDeviceWeights> =
    WeakDeviceWeightCache::new();
static VIT_GRID_CACHE: WeakDeviceWeightCache<CachedSpatialGrid> =
    WeakDeviceWeightCache::new_untracked();
static VIT_SCRATCH_CACHE: WeakDeviceWeightCache<VitBlockScratch> =
    WeakDeviceWeightCache::new_untracked();

pub(crate) fn prune_vit_weight_caches() -> usize {
    VIT_GRID_CACHE.prune();
    VIT_SCRATCH_CACHE.prune();
    VIT_BLOCK_WEIGHT_CACHE.prune_and_count()
}

pub(crate) fn is_cpu_device(device: &Arc<dyn ComputeDevice>) -> bool {
    device
        .as_any()
        .downcast_ref::<flm_ops::CpuDevice>()
        .is_some()
}

pub(crate) fn checked_u32(val: usize, ctx: &'static str) -> Result<u32> {
    u32::try_from(val).map_err(|err| Error::InvalidShape(format!("{ctx} overflows u32: {err}")))
}

pub(crate) fn get_or_compile_row_softmax(
    device: &Arc<dyn ComputeDevice>,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: PerDevice<CachedKernel> = PerDevice::new();
    get_or_compile_per_device(&CACHE, device, || {
        let tpl = flm_ops::shader::softmax::Params::builder()
            .scalar(flm_ops::shader::Scalar::F32)
            .workgroup_size(VIT_SOFTMAX_WORKGROUP_SIZE)
            .subgroup(false)
            .build()
            .template();
        let spec = flm_ops::embedded_spirv::resolve_kernel_spec(
            device.as_ref(),
            ID_VIT_SOFTMAX,
            SOFTMAX_ENTRY_POINT,
            Some(&tpl),
            None,
        );
        device
            .compile(&spec)
            .map_err(|err| Error::Compute(format!("compile vit_row_softmax failed: {err}")))
    })
}

pub(super) fn get_or_compile_rope_2d(
    device: &Arc<dyn ComputeDevice>,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: PerDevice<CachedKernel> = PerDevice::new();
    get_or_compile_per_device(&CACHE, device, || {
        let tpl = flm_ops::shader::vit_rope_2d::Params::builder()
            .scalar(flm_ops::shader::vit_rope_2d::Scalar::F32)
            .workgroup_size(VIT_ROPE_WORKGROUP_SIZE)
            .build()
            .template();
        let spec = flm_ops::embedded_spirv::resolve_kernel_spec(
            device.as_ref(),
            ID_VIT_ROPE_2D,
            ROPE_2D_ENTRY_POINT,
            Some(&tpl),
            None,
        );
        device
            .compile(&spec)
            .map_err(|err| Error::Compute(format!("compile vit_rope_2d_general failed: {err}")))
    })
}

pub(crate) fn record_compute_barrier(recorder: &mut dyn CommandRecorder) -> Result<()> {
    recorder
        .barrier(Stage::Compute, Stage::Compute)
        .map_err(|err| Error::Compute(format!("compute barrier failed: {err}")))
}

pub(crate) fn record_tensor_copy(
    recorder: &mut dyn CommandRecorder,
    src: &GpuTensor,
    dst: &GpuTensor,
) -> Result<()> {
    recorder
        .barrier(Stage::Compute, Stage::Transfer)
        .map_err(|err| Error::Compute(format!("pre-copy barrier failed: {err}")))?;
    recorder
        .copy(src.as_buffer_ref(), dst.as_buffer_ref())
        .map_err(|err| Error::Compute(format!("GPU tensor copy failed: {err}")))?;
    recorder
        .barrier(Stage::Transfer, Stage::Compute)
        .map_err(|err| Error::Compute(format!("post-copy barrier failed: {err}")))
}

pub(crate) fn submit_and_wait_recorder(recorder: Box<dyn CommandRecorder>) -> Result<()> {
    let mut submission = recorder
        .submit()
        .map_err(|err| Error::Compute(format!("GPU command submission failed: {err}")))?;
    submission
        .wait()
        .map_err(|err| Error::Compute(format!("GPU command wait failed: {err}")))
}

pub(crate) fn record_rmsnorm_rows(
    recorder: &mut dyn CommandRecorder,
    registry: &KernelRegistry,
    in_x: &GpuTensor,
    weight: &GpuTensor,
    out_y: &GpuTensor,
    (rows, dim, eps): (usize, usize, f32),
) -> Result<()> {
    let rows_u32 = checked_u32(rows, "rmsnorm rows")?;
    let hidden_dim = checked_u32(dim, "rmsnorm hidden_dim")?;
    let params = NormParams { hidden_dim, eps };
    dispatch_with(
        recorder,
        registry.rmsnorm.as_ref(),
        Dispatch::x(rows_u32),
        &[
            in_x.as_buffer_ref(),
            weight.as_buffer_ref(),
            out_y.as_buffer_ref(),
        ],
        &params,
    )
    .map_err(|err| Error::Compute(format!("rmsnorm GPU dispatch failed: {err}")))?;
    record_compute_barrier(recorder)
}

pub(crate) fn record_elementwise_unary(
    recorder: &mut dyn CommandRecorder,
    kernel: &dyn ComputeKernel,
    in_a: &GpuTensor,
    out_buf: &GpuTensor,
    alpha: f32,
) -> Result<()> {
    let num_elements = checked_u32(in_a.numel(), "elementwise num_elements")?;
    if num_elements == 0 {
        return Ok(());
    }
    let params = ElementwiseParams {
        num_elements,
        alpha,
    };
    let grid = Dispatch::x(num_elements.div_ceil(ELEMENTWISE_WORKGROUP_SIZE));
    dispatch_with(
        recorder,
        kernel,
        grid,
        &[in_a.as_buffer_ref(), out_buf.as_buffer_ref()],
        &params,
    )
    .map_err(|err| Error::Compute(format!("elementwise GPU dispatch failed: {err}")))?;
    record_compute_barrier(recorder)
}

pub(crate) fn record_swiglu_mul(
    recorder: &mut dyn CommandRecorder,
    registry: &KernelRegistry,
    gate: &GpuTensor,
    up: &GpuTensor,
    out_buf: &GpuTensor,
) -> Result<()> {
    let num_elements = checked_u32(gate.numel(), "swiglu num_elements")?;
    if num_elements == 0 {
        return Ok(());
    }
    let params = SwigluParams {
        num_elements,
        mode: SWIGLU_MODE_SILU_MUL,
    };
    let grid = Dispatch::x(num_elements.div_ceil(SWIGLU_WORKGROUP_SIZE));
    dispatch_with(
        recorder,
        registry.swiglu.as_ref(),
        grid,
        &[
            gate.as_buffer_ref(),
            up.as_buffer_ref(),
            out_buf.as_buffer_ref(),
        ],
        &params,
    )
    .map_err(|err| Error::Compute(format!("swiglu GPU dispatch failed: {err}")))?;
    record_compute_barrier(recorder)
}

pub(crate) fn record_gemm_step_no_barrier(
    recorder: &mut dyn CommandRecorder,
    registry: &KernelRegistry,
    mat_a: &GpuTensor,
    mat_b: &GpuTensor,
    mat_c: &GpuTensor,
    spec: GemmF32Spec,
) -> Result<()> {
    if is_cpu_device(&registry.device) {
        let a_host = mat_a.read_f32()?;
        let b_host = mat_b.read_f32()?;
        let mut c_host = if spec.beta == 0.0 {
            vec![0.0_f32; mat_c.numel()]
        } else {
            mat_c.read_f32()?
        };
        gemm_f32_cpu(&a_host, &b_host, &mut c_host, spec)?;
        return mat_c.write_f32(&c_host);
    }
    record_gemm_f32(
        recorder,
        registry.gemm_f32.as_ref(),
        mat_a,
        mat_b,
        mat_c,
        spec,
    )
}

pub(crate) fn record_gemm_step(
    recorder: &mut dyn CommandRecorder,
    registry: &KernelRegistry,
    mat_a: &GpuTensor,
    mat_b: &GpuTensor,
    mat_c: &GpuTensor,
    spec: GemmF32Spec,
) -> Result<()> {
    record_gemm_step_no_barrier(recorder, registry, mat_a, mat_b, mat_c, spec)?;
    if is_cpu_device(&registry.device) {
        Ok(())
    } else {
        record_compute_barrier(recorder)
    }
}

pub(crate) fn record_row_softmax_no_barrier(
    recorder: &mut dyn CommandRecorder,
    registry: &KernelRegistry,
    softmax_kernel: Option<&dyn ComputeKernel>,
    scores_gpu: &GpuTensor,
    probs_gpu: &GpuTensor,
    rows: usize,
    cols: usize,
) -> Result<()> {
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    if is_cpu_device(&registry.device) {
        let mut host = scores_gpu.read_f32()?;
        for row in host.chunks_exact_mut(cols) {
            softmax_inplace_cpu(row);
        }
        return probs_gpu.write_f32(&host);
    }
    let kernel_arc;
    let kernel: &dyn ComputeKernel = if let Some(k) = softmax_kernel {
        k
    } else {
        kernel_arc = get_or_compile_row_softmax(&registry.device)?;
        kernel_arc.as_ref()
    };
    let rows_u32 = checked_u32(rows, "softmax rows")?;
    let cols_u32 = checked_u32(cols, "softmax cols")?;
    let params = RowSoftmaxParams {
        cols: cols_u32,
        scale: 1.0,
    };
    dispatch_with(
        recorder,
        kernel,
        Dispatch::x(rows_u32),
        &[scores_gpu.as_buffer_ref(), probs_gpu.as_buffer_ref()],
        &params,
    )
    .map_err(|err| Error::Compute(format!("softmax GPU dispatch failed: {err}")))
}

pub(super) fn build_2d_rope_coords_flat(coords: &[[u32; 2]]) -> Vec<u32> {
    let mut flat = Vec::with_capacity(coords.len().saturating_mul(COORDS_PER_PATCH_2D));
    for &[py, px] in coords {
        flat.push(py);
        flat.push(px);
    }
    flat
}

pub(super) fn record_2d_rope_head_no_barrier(
    recorder: &mut dyn CommandRecorder,
    registry: &KernelRegistry,
    rope_kernel: Option<&dyn ComputeKernel>,
    q_or_k_head: &GpuTensor,
    coords: &[[u32; 2]],
    coords_gpu: &GpuTensor,
    (head_dim, layout): (usize, Rope2dLayout),
) -> Result<()> {
    let half_head = head_dim.div_euclid(2);
    let pair_count = half_head.div_euclid(2);
    if pair_count == 0 || coords.is_empty() {
        return Ok(());
    }
    if is_cpu_device(&registry.device) {
        let mut host = q_or_k_head.read_f32()?;
        apply_2d_rope_head_cpu(&mut host, coords, head_dim, layout)?;
        return q_or_k_head.write_f32(&host);
    }
    let num_tokens_u32 = checked_u32(coords.len(), "2D RoPE num_tokens")?;
    let head_dim_u32 = checked_u32(head_dim, "2D RoPE head_dim")?;
    let half_dim_u32 = checked_u32(half_head, "2D RoPE half_dim")?;
    let pair_count_u32 = checked_u32(pair_count, "2D RoPE pair_count")?;
    let total_items = checked_u32(
        coords.len().saturating_mul(pair_count),
        "2D RoPE total_items",
    )?;
    let kernel_arc;
    let kernel: &dyn ComputeKernel = if let Some(k) = rope_kernel {
        k
    } else {
        kernel_arc = get_or_compile_rope_2d(&registry.device)?;
        kernel_arc.as_ref()
    };
    let params = VitRope2dParams {
        num_tokens: num_tokens_u32,
        head_dim: head_dim_u32,
        half_dim: half_dim_u32,
        pair_count: pair_count_u32,
        layout_mode: layout.mode_flag(),
        theta: VIT_ROPE_THETA,
        pad0: 0,
        pad1: 0,
    };
    dispatch_with(
        recorder,
        kernel,
        Dispatch::x(total_items.div_ceil(VIT_ROPE_WORKGROUP_SIZE)),
        &[q_or_k_head.as_buffer_ref(), coords_gpu.as_buffer_ref()],
        &params,
    )
    .map_err(|err| Error::Compute(format!("2D RoPE GPU dispatch failed: {err}")))
}

fn apply_2d_rope_head_cpu(
    buf: &mut [f32],
    coords: &[[u32; 2]],
    head_dim: usize,
    layout: Rope2dLayout,
) -> Result<()> {
    let half_dim = head_dim.div_euclid(2).max(1);
    let quarter_dim = half_dim.div_euclid(2);
    let half_dim_f32 = usize_to_f32_nonneg(half_dim);
    for (row_slice, &[cy, cx]) in buf.chunks_exact_mut(head_dim).zip(coords.iter()) {
        if layout == Rope2dLayout::Interleaved {
            apply_2d_rope_in_place(row_slice, head_dim, cy as usize, cx as usize);
            continue;
        }
        let pos_h = usize_to_f32_nonneg(cy as usize);
        let pos_w = usize_to_f32_nonneg(cx as usize);
        for p in 0..quarter_dim {
            let freq = 1.0_f32 / VIT_ROPE_THETA.powf(usize_to_f32_nonneg(2 * p) / half_dim_f32);
            let (sin_h, cos_h) = (pos_h * freq).sin_cos();
            let (sin_w, cos_w) = (pos_w * freq).sin_cos();
            let v0 = *row_slice
                .get(p)
                .ok_or_else(|| Error::InvalidShape("NeoX RoPE y0 out of bounds".to_owned()))?;
            let v1 = *row_slice
                .get(p + quarter_dim)
                .ok_or_else(|| Error::InvalidShape("NeoX RoPE y1 out of bounds".to_owned()))?;
            *row_slice.get_mut(p).ok_or_else(|| {
                Error::InvalidShape("NeoX RoPE y0 dst out of bounds".to_owned())
            })? = v0 * cos_h - v1 * sin_h;
            *row_slice.get_mut(p + quarter_dim).ok_or_else(|| {
                Error::InvalidShape("NeoX RoPE y1 dst out of bounds".to_owned())
            })? = v0 * sin_h + v1 * cos_h;

            let base_w = half_dim + p;
            let w0 = *row_slice
                .get(base_w)
                .ok_or_else(|| Error::InvalidShape("NeoX RoPE x0 out of bounds".to_owned()))?;
            let w1 = *row_slice
                .get(base_w + quarter_dim)
                .ok_or_else(|| Error::InvalidShape("NeoX RoPE x1 out of bounds".to_owned()))?;
            *row_slice.get_mut(base_w).ok_or_else(|| {
                Error::InvalidShape("NeoX RoPE x0 dst out of bounds".to_owned())
            })? = w0 * cos_w - w1 * sin_w;
            *row_slice.get_mut(base_w + quarter_dim).ok_or_else(|| {
                Error::InvalidShape("NeoX RoPE x1 dst out of bounds".to_owned())
            })? = w0 * sin_w + w1 * cos_w;
        }
    }
    Ok(())
}

pub(crate) fn to_vision_err(err: &Error, grid_w: usize, grid_h: usize) -> VisionError {
    tracing::warn!(error = %err, grid_w, grid_h, "VisionTransformerBlock GPU execution failed");
    VisionError::Compute(err.to_string())
}

fn get_or_upload_vit_grid(
    dev: &Arc<dyn ComputeDevice>,
    grid_h: usize,
    grid_w: usize,
    window_size: usize,
) -> Result<Arc<CachedSpatialGrid>> {
    let num_patches = grid_h * grid_w;
    let gw = grid_w.max(1);
    let mut digest = WeightDigestBuilder::new(VIT_GRID_DIGEST_TAG);
    digest.push_usize(grid_h);
    digest.push_usize(grid_w);
    digest.push_usize(window_size);
    let cache = &VIT_GRID_CACHE;
    cache.get_or_try_insert_with(dev, digest.finish(), || {
        let coords: Vec<[u32; 2]> = (0..num_patches)
            .map(|p| {
                let py = checked_u32(p.div_euclid(gw), "ViT py")?;
                let px = checked_u32(p % gw, "ViT px")?;
                Ok([py, px])
            })
            .collect::<Result<Vec<_>>>()?;
        let coords_vec = build_2d_rope_coords_flat(&coords);
        let coords_gpu = CachedDeviceTensor::upload_u32_uncounted(
            dev,
            Shape::from([coords_vec.len().max(1)]),
            if coords_vec.is_empty() {
                &[0]
            } else {
                &coords_vec
            },
        )?;
        let (host_mask_opt, gpu_mask_opt) = if window_size > 0 {
            let mask = build_spatial_window_mask(&coords, WindowMaskKind::GridTile(window_size))?;
            let mask_gpu = CachedDeviceTensor::upload_f32_uncounted(
                dev,
                Shape::from([num_patches, num_patches]),
                &mask,
            )?;
            (Some(mask), Some(mask_gpu))
        } else {
            (None, None)
        };
        Ok(CachedSpatialGrid {
            coords,
            coords_gpu,
            win_mask_cpu: host_mask_opt,
            win_mask_gpu: gpu_mask_opt,
        })
    })
}

fn get_or_alloc_vit_scratch(
    dev: &Arc<dyn ComputeDevice>,
    num_patches: usize,
    d_vit: usize,
    num_heads: usize,
    d_ff: usize,
) -> Result<Arc<VitBlockScratch>> {
    let head_dim = d_vit.div_euclid(num_heads.max(1)).max(1);
    let mut digest = WeightDigestBuilder::new(VIT_BLOCK_DIGEST_TAG ^ 0x5C2A);
    digest.push_usize(num_patches);
    digest.push_usize(d_vit);
    digest.push_usize(num_heads);
    digest.push_usize(d_ff);
    let cache = &VIT_SCRATCH_CACHE;
    cache.get_or_try_insert_with(dev, digest.finish(), || {
        let alloc = |r: usize, c: usize| -> Result<CachedDeviceTensor> {
            let t = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([r.max(1), c.max(1)]))?;
            CachedDeviceTensor::upload_f32_uncounted(
                dev,
                t.shape,
                &vec![0.0_f32; r.max(1) * c.max(1)],
            )
        };
        let mut q_heads = Vec::with_capacity(num_heads);
        let mut k_heads = Vec::with_capacity(num_heads);
        let mut v_heads = Vec::with_capacity(num_heads);
        let mut scores_heads = Vec::with_capacity(num_heads);
        let mut probs_heads = Vec::with_capacity(num_heads);
        let mut ctx_heads = Vec::with_capacity(num_heads);
        for _ in 0..num_heads {
            q_heads.push(alloc(num_patches, head_dim)?);
            k_heads.push(alloc(num_patches, head_dim)?);
            v_heads.push(alloc(num_patches, head_dim)?);
            scores_heads.push(alloc(num_patches, num_patches)?);
            probs_heads.push(alloc(num_patches, num_patches)?);
            ctx_heads.push(alloc(num_patches, head_dim)?);
        }
        let mlp_scratch = if d_ff > 0 {
            Some((
                alloc(num_patches, d_vit)?,
                alloc(num_patches, d_ff)?,
                alloc(num_patches, d_ff)?,
            ))
        } else {
            None
        };
        Ok(VitBlockScratch {
            normed: alloc(num_patches, d_vit)?,
            after_attn: alloc(num_patches, d_vit)?,
            q_heads,
            k_heads,
            v_heads,
            scores_heads,
            probs_heads,
            ctx_heads,
            mlp_scratch,
        })
    })
}

impl VisionTransformerBlock {
    fn get_or_upload_device_weights(
        &self,
        dev: &Arc<dyn ComputeDevice>,
    ) -> Result<Arc<VitBlockDeviceWeights>> {
        let head_dim = self.d_vit.div_euclid(self.num_heads.max(1)).max(1);
        let mut digest = WeightDigestBuilder::new(VIT_BLOCK_DIGEST_TAG);
        digest.push_usize(self.d_vit);
        digest.push_usize(self.num_heads);
        digest.push_usize(self.d_ff);
        digest.push_f32_slice(&self.norm1_weight);
        digest.push_f32_slice(&self.q_proj);
        digest.push_f32_slice(&self.k_proj);
        digest.push_f32_slice(&self.v_proj);
        digest.push_f32_slice(&self.o_proj);
        digest.push_f32_slice(&self.norm2_weight);
        digest.push_f32_slice(&self.mlp_fc1);
        digest.push_f32_slice(&self.mlp_fc2);

        let cache = &VIT_BLOCK_WEIGHT_CACHE;
        cache.get_or_try_insert_with(dev, digest.finish(), || {
            let n1_vec = pad_or_slice_f32(&self.norm1_weight, self.d_vit, 1.0);
            let norm1_w =
                CachedDeviceTensor::upload_f32(dev, Shape::from([self.d_vit]), &n1_vec, false)?;
            let proj_shape = Shape::from([head_dim, self.d_vit]);
            let o_shape = Shape::from([self.d_vit, head_dim]);
            let w_len = head_dim * self.d_vit;
            let mut heads = Vec::with_capacity(self.num_heads);
            for h in 0..self.num_heads {
                let h_off = h * head_dim;
                let w_off = h_off * self.d_vit;
                let q_w = pad_or_slice_f32(self.q_proj.get(w_off..).unwrap_or(&[]), w_len, 0.0);
                let k_w = pad_or_slice_f32(self.k_proj.get(w_off..).unwrap_or(&[]), w_len, 0.0);
                let v_w = pad_or_slice_f32(self.v_proj.get(w_off..).unwrap_or(&[]), w_len, 0.0);
                let o_w =
                    extract_matrix_cols(&self.o_proj, self.d_vit, self.d_vit, h_off, head_dim)?;
                heads.push(VitHeadDeviceWeights {
                    q: CachedDeviceTensor::upload_f32(dev, proj_shape, &q_w, false)?,
                    k: CachedDeviceTensor::upload_f32(dev, proj_shape, &k_w, false)?,
                    v: CachedDeviceTensor::upload_f32(dev, proj_shape, &v_w, false)?,
                    o: CachedDeviceTensor::upload_f32(dev, o_shape, &o_w, false)?,
                });
            }
            let mlp = if self.d_ff > 0 {
                let n2_vec = pad_or_slice_f32(&self.norm2_weight, self.d_vit, 1.0);
                let fc1_vec = pad_or_slice_f32(&self.mlp_fc1, self.d_ff * self.d_vit, 0.0);
                let fc2_vec = pad_or_slice_f32(&self.mlp_fc2, self.d_vit * self.d_ff, 0.0);
                Some((
                    CachedDeviceTensor::upload_f32(dev, Shape::from([self.d_vit]), &n2_vec, false)?,
                    CachedDeviceTensor::upload_f32(
                        dev,
                        Shape::from([self.d_ff, self.d_vit]),
                        &fc1_vec,
                        false,
                    )?,
                    CachedDeviceTensor::upload_f32(
                        dev,
                        Shape::from([self.d_vit, self.d_ff]),
                        &fc2_vec,
                        false,
                    )?,
                ))
            } else {
                None
            };
            Ok(VitBlockDeviceWeights {
                norm1_w,
                heads,
                mlp,
            })
        })
    }

    /// Evaluates one `ViT` block on GPU over `[grid_h * grid_w, d_vit]` patches in a single
    /// GPU command submission (`L172.D.1`, `L180.E`).
    ///
    /// # Errors
    /// Returns [`VisionError`] if input shapes mismatch or any GPU kernel dispatch fails.
    pub fn forward_gpu(
        &self,
        registry: &KernelRegistry,
        hidden: &[f32],
        grid_h: usize,
        grid_w: usize,
        use_2d_rope: bool,
    ) -> std::result::Result<Vec<f32>, VisionError> {
        let num_patches = grid_h * grid_w;
        if hidden.len() != num_patches * self.d_vit || self.num_heads == 0 || self.d_vit == 0 {
            return Err(VisionError::DimensionMismatch {
                expected: num_patches * self.d_vit,
                got: hidden.len(),
            });
        }
        if num_patches == 0 {
            return Ok(Vec::new());
        }
        let dev = &registry.device;
        let h_gpu = GpuTensor::from_f32(
            Arc::clone(dev),
            Shape::from([num_patches, self.d_vit]),
            hidden,
        )
        .map_err(|e| to_vision_err(&e, grid_w, grid_h))?;
        let out_gpu = self
            .forward_tensor_gpu(registry, &h_gpu, grid_h, grid_w, use_2d_rope)
            .map_err(|e| to_vision_err(&e, grid_w, grid_h))?;
        out_gpu
            .read_f32()
            .map_err(|e| to_vision_err(&e, grid_w, grid_h))
    }

    /// Evaluates one `ViT` block on GPU over a device-resident `[grid_h * grid_w, d_vit]` tensor,
    /// returning a GPU-resident [`GpuTensor`] after a single command submission with zero host
    /// readbacks (`L180.E`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if shapes mismatch or GPU recording/submission fails.
    pub fn forward_tensor_gpu(
        &self,
        registry: &KernelRegistry,
        h_gpu: &GpuTensor,
        grid_h: usize,
        grid_w: usize,
        use_2d_rope: bool,
    ) -> Result<GpuTensor> {
        let num_patches = grid_h * grid_w;
        if h_gpu.numel() != num_patches * self.d_vit || self.num_heads == 0 || self.d_vit == 0 {
            return Err(Error::InvalidShape(format!(
                "VisionTransformerBlock::forward_tensor_gpu shape mismatch: got {}, expected {}",
                h_gpu.numel(),
                num_patches * self.d_vit
            )));
        }
        let rope_mode = if use_2d_rope {
            VitRopeMode::Enabled
        } else {
            VitRopeMode::Disabled
        };
        let dev = &registry.device;
        let out_gpu =
            GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_patches, self.d_vit]))?;
        let mut keep = Vec::new();
        let mut rec = dev
            .recorder()
            .map_err(|e| Error::Compute(format!("ViT recorder init failed: {e}")))?;
        self.record_block_into_gpu(
            rec.as_mut(),
            registry,
            h_gpu,
            &out_gpu,
            (grid_h, grid_w, rope_mode),
            &mut keep,
        )?;
        submit_and_wait_recorder(rec)?;
        record_vit_submission(1);
        drop(keep);
        Ok(out_gpu)
    }

    pub(crate) fn record_block_into_gpu(
        &self,
        rec: &mut dyn CommandRecorder,
        registry: &KernelRegistry,
        h_gpu: &GpuTensor,
        out_gpu: &GpuTensor,
        (grid_h, grid_w, rope_mode): (usize, usize, VitRopeMode),
        keep_alive: &mut Vec<GpuTensor>,
    ) -> Result<()> {
        let num_patches = grid_h * grid_w;
        let dev = &registry.device;
        let is_cpu = is_cpu_device(dev);
        let head_dim = self.d_vit.div_euclid(self.num_heads).max(1);
        let scale = 1.0_f32 / usize_to_f32_nonneg(head_dim).sqrt();

        let weights = self.get_or_upload_device_weights(dev)?;
        let grid = get_or_upload_vit_grid(dev, grid_h, grid_w, self.window_size)?;
        let scratch =
            get_or_alloc_vit_scratch(dev, num_patches, self.d_vit, self.num_heads, self.d_ff)?;
        let softmax_k = if is_cpu {
            None
        } else {
            Some(get_or_compile_row_softmax(dev)?)
        };
        let rope_k = if !is_cpu && rope_mode == VitRopeMode::Enabled {
            Some(get_or_compile_rope_2d(dev)?)
        } else {
            None
        };

        let norm1_w = weights.norm1_w.to_gpu_tensor(dev);
        let normed = scratch.normed.to_gpu_tensor(dev);
        let after_attn = scratch.after_attn.to_gpu_tensor(dev);
        let coords_gpu = grid.coords_gpu.to_gpu_tensor(dev);

        record_tensor_copy(rec, h_gpu, &after_attn)?;
        record_rmsnorm_rows(
            rec,
            registry,
            h_gpu,
            &norm1_w,
            &normed,
            (num_patches, self.d_vit, VIT_RMSNORM_EPS),
        )?;

        let proj_spec = GemmF32Spec::new(num_patches, head_dim, self.d_vit, GemmLayout::NT);
        let mut q_ts = Vec::with_capacity(self.num_heads);
        let mut k_ts = Vec::with_capacity(self.num_heads);
        let mut v_ts = Vec::with_capacity(self.num_heads);
        let mut s_ts = Vec::with_capacity(self.num_heads);
        let mut p_ts = Vec::with_capacity(self.num_heads);
        let mut c_ts = Vec::with_capacity(self.num_heads);
        let mut o_ws = Vec::with_capacity(self.num_heads);

        for h in 0..self.num_heads {
            let hw = weights
                .heads
                .get(h)
                .ok_or_else(|| Error::InvalidShape("ViT head weights index OOB".to_owned()))?;
            let q_h = scratch
                .q_heads
                .get(h)
                .ok_or_else(|| Error::InvalidShape("ViT q_heads OOB".to_owned()))?
                .to_gpu_tensor(dev);
            let k_h = scratch
                .k_heads
                .get(h)
                .ok_or_else(|| Error::InvalidShape("ViT k_heads OOB".to_owned()))?
                .to_gpu_tensor(dev);
            let v_h = scratch
                .v_heads
                .get(h)
                .ok_or_else(|| Error::InvalidShape("ViT v_heads OOB".to_owned()))?
                .to_gpu_tensor(dev);
            let s_h = scratch
                .scores_heads
                .get(h)
                .ok_or_else(|| Error::InvalidShape("ViT scores_heads OOB".to_owned()))?
                .to_gpu_tensor(dev);
            let p_h = scratch
                .probs_heads
                .get(h)
                .ok_or_else(|| Error::InvalidShape("ViT probs_heads OOB".to_owned()))?
                .to_gpu_tensor(dev);
            let c_h = scratch
                .ctx_heads
                .get(h)
                .ok_or_else(|| Error::InvalidShape("ViT ctx_heads OOB".to_owned()))?
                .to_gpu_tensor(dev);

            let q_w = hw.q.to_gpu_tensor(dev);
            let k_w = hw.k.to_gpu_tensor(dev);
            let v_w = hw.v.to_gpu_tensor(dev);
            record_gemm_step_no_barrier(rec, registry, &normed, &q_w, &q_h, proj_spec)?;
            record_gemm_step_no_barrier(rec, registry, &normed, &k_w, &k_h, proj_spec)?;
            record_gemm_step_no_barrier(rec, registry, &normed, &v_w, &v_h, proj_spec)?;
            keep_alive.extend([q_w, k_w, v_w]);
            o_ws.push(hw.o.to_gpu_tensor(dev));
            q_ts.push(q_h);
            k_ts.push(k_h);
            v_ts.push(v_h);
            s_ts.push(s_h);
            p_ts.push(p_h);
            c_ts.push(c_h);
        }
        if !is_cpu {
            record_compute_barrier(rec)?;
        }

        if rope_mode == VitRopeMode::Enabled {
            for (q_h, k_h) in q_ts.iter().zip(k_ts.iter()) {
                record_2d_rope_head_no_barrier(
                    rec,
                    registry,
                    rope_k.as_deref(),
                    q_h,
                    &grid.coords,
                    &coords_gpu,
                    (head_dim, Rope2dLayout::Interleaved),
                )?;
                record_2d_rope_head_no_barrier(
                    rec,
                    registry,
                    rope_k.as_deref(),
                    k_h,
                    &grid.coords,
                    &coords_gpu,
                    (head_dim, Rope2dLayout::Interleaved),
                )?;
            }
            if !is_cpu {
                record_compute_barrier(rec)?;
            }
        }

        let score_beta = if let (Some(mask_gpu_cached), Some(mask_cpu)) =
            (&grid.win_mask_gpu, &grid.win_mask_cpu)
        {
            if is_cpu {
                for s_h in &s_ts {
                    s_h.write_f32(mask_cpu)?;
                }
            } else {
                let mask_gpu = mask_gpu_cached.to_gpu_tensor(dev);
                rec.barrier(Stage::Compute, Stage::Transfer)
                    .map_err(|e| Error::Compute(format!("ViT mask pre-copy barrier: {e}")))?;
                for s_h in &s_ts {
                    rec.copy(mask_gpu.as_buffer_ref(), s_h.as_buffer_ref())
                        .map_err(|e| Error::Compute(format!("ViT mask copy: {e}")))?;
                }
                rec.barrier(Stage::Transfer, Stage::Compute)
                    .map_err(|e| Error::Compute(format!("ViT mask post-copy barrier: {e}")))?;
                keep_alive.push(mask_gpu);
            }
            1.0_f32
        } else {
            0.0_f32
        };

        let score_spec = GemmF32Spec::new(num_patches, num_patches, head_dim, GemmLayout::NT)
            .with_alpha_beta(scale, score_beta);
        for ((q_h, k_h), s_h) in q_ts.iter().zip(k_ts.iter()).zip(s_ts.iter()) {
            record_gemm_step_no_barrier(rec, registry, q_h, k_h, s_h, score_spec)?;
        }
        if !is_cpu {
            record_compute_barrier(rec)?;
        }

        for (s_h, p_h) in s_ts.iter().zip(p_ts.iter()) {
            record_row_softmax_no_barrier(
                rec,
                registry,
                softmax_k.as_deref(),
                s_h,
                p_h,
                num_patches,
                num_patches,
            )?;
        }
        if !is_cpu {
            record_compute_barrier(rec)?;
        }

        let ctx_spec = GemmF32Spec::new(num_patches, head_dim, num_patches, GemmLayout::NN);
        for ((p_h, v_h), c_h) in p_ts.iter().zip(v_ts.iter()).zip(c_ts.iter()) {
            record_gemm_step_no_barrier(rec, registry, p_h, v_h, c_h, ctx_spec)?;
        }
        if !is_cpu {
            record_compute_barrier(rec)?;
        }

        let out_spec = GemmF32Spec::new(num_patches, self.d_vit, head_dim, GemmLayout::NT)
            .with_alpha_beta(1.0, 1.0);
        for (c_h, o_w) in c_ts.iter().zip(o_ws.iter()) {
            record_gemm_step(rec, registry, c_h, o_w, &after_attn, out_spec)?;
        }

        record_tensor_copy(rec, &after_attn, out_gpu)?;
        self.record_block_mlp_into_gpu(
            rec,
            registry,
            (&weights, &scratch),
            (&after_attn, out_gpu),
            num_patches,
            keep_alive,
        )?;
        keep_alive.extend([norm1_w, normed, after_attn, coords_gpu]);
        keep_alive.extend(q_ts);
        keep_alive.extend(k_ts);
        keep_alive.extend(v_ts);
        keep_alive.extend(s_ts);
        keep_alive.extend(p_ts);
        keep_alive.extend(c_ts);
        keep_alive.extend(o_ws);
        Ok(())
    }

    fn record_block_mlp_into_gpu(
        &self,
        rec: &mut dyn CommandRecorder,
        registry: &KernelRegistry,
        (weights, scratch): (&VitBlockDeviceWeights, &VitBlockScratch),
        (after_attn, out_gpu): (&GpuTensor, &GpuTensor),
        num_patches: usize,
        keep_alive: &mut Vec<GpuTensor>,
    ) -> Result<()> {
        let dev = &registry.device;
        if let (Some((n2_c, fc1_c, fc2_c)), Some((norm2_c, ff_in_c, ff_act_c))) =
            (&weights.mlp, &scratch.mlp_scratch)
        {
            let n2_w = n2_c.to_gpu_tensor(dev);
            let fc1_w = fc1_c.to_gpu_tensor(dev);
            let fc2_w = fc2_c.to_gpu_tensor(dev);
            let norm2_gpu = norm2_c.to_gpu_tensor(dev);
            let ff_in_gpu = ff_in_c.to_gpu_tensor(dev);
            let ff_act_gpu = ff_act_c.to_gpu_tensor(dev);
            record_rmsnorm_rows(
                rec,
                registry,
                after_attn,
                &n2_w,
                &norm2_gpu,
                (num_patches, self.d_vit, VIT_RMSNORM_EPS),
            )?;
            record_gemm_step(
                rec,
                registry,
                &norm2_gpu,
                &fc1_w,
                &ff_in_gpu,
                GemmF32Spec::new(num_patches, self.d_ff, self.d_vit, GemmLayout::NT),
            )?;
            record_elementwise_unary(
                rec,
                registry.gelu_tanh.as_ref(),
                &ff_in_gpu,
                &ff_act_gpu,
                1.0,
            )?;
            record_gemm_step(
                rec,
                registry,
                &ff_act_gpu,
                &fc2_w,
                out_gpu,
                GemmF32Spec::new(num_patches, self.d_vit, self.d_ff, GemmLayout::NT)
                    .with_alpha_beta(1.0, 1.0),
            )?;
            keep_alive.extend([n2_w, fc1_w, fc2_w, norm2_gpu, ff_in_gpu, ff_act_gpu]);
        }
        Ok(())
    }
}
