//! Session-cached table of resolved [`super::MatmulPlan`]s keyed by [`super::MatmulPlanCacheKey`] (`L140.A.1`).

#![forbid(unsafe_code)]

use std::{collections::BTreeMap, sync::Arc};

use flm_common::{DType, Error, Result};
use gpu_compute::{device::ComputeDevice, dispatch::Dispatch, kernel::ComputeKernel};

use super::MatmulPlan;

/// Projection category for [`super::MatmulPlan`] routing and telemetry (`L140.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MatmulProjectionKind {
    /// Attention projection (`q_proj`, `k_proj`, `v_proj`, `o_proj`, MLA/KDA projections).
    Attention,
    /// Dense or shared-expert MLP projection (`gate_proj`, `up_proj`, `down_proj`).
    Mlp,
    /// Routed MoE expert projection (`experts_gate`, `experts_up`, `experts_down`).
    Expert,
    /// Final vocabulary projection (`lm_head`).
    LmHead,
}

impl MatmulProjectionKind {
    /// All four projection categories required by `L140.A.1`.
    pub const ALL: [Self; 4] = [Self::Attention, Self::Mlp, Self::Expert, Self::LmHead];

    /// Stable string label for telemetry and diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Attention => "attention",
            Self::Mlp => "mlp",
            Self::Expert => "expert",
            Self::LmHead => "lm_head",
        }
    }
}

/// Batch token count (`M`) regime bucket for session-cached [`super::MatmulPlan`] resolution (`L140.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MatmulMBucket {
    /// Single-token decode or per-token prefill (`M == 1`).
    SingleToken,
    /// Small batch tile (`2 <= M <= SMALL_M_MAX`).
    SmallM,
    /// Large batch chunk (`M > SMALL_M_MAX`).
    LargeM,
}

impl MatmulMBucket {
    /// All three `M` regime buckets resolved in `ensure_gpu_capacity` (`L140.A.1`).
    pub const ALL: [Self; 3] = [Self::SingleToken, Self::SmallM, Self::LargeM];

    /// Maps a token batch count `m_tokens` onto its [`MatmulMBucket`].
    #[must_use]
    pub const fn for_m(m_tokens: usize) -> Self {
        match m_tokens {
            0 | 1 => Self::SingleToken,
            2..=super::SMALL_M_MAX => Self::SmallM,
            _ => Self::LargeM,
        }
    }

    /// Representative token count `M` used when pre-resolving plans for this bucket.
    #[must_use]
    pub const fn representative_m(self) -> usize {
        match self {
            Self::SingleToken => 1,
            Self::SmallM => super::SMALL_M_MAX,
            Self::LargeM => super::COOPMAT_MIN_M,
        }
    }
}

/// Key identifying a cached [`super::MatmulPlan`] entry per `(layer, projection, M bucket)` (`L140.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MatmulPlanCacheKey {
    /// Decoder layer index, or `None` for the model-level `lm_head`.
    pub layer_idx: Option<usize>,
    /// Projection category (`Attention`, `Mlp`, `Expert`, `LmHead`).
    pub kind: MatmulProjectionKind,
    /// Batch token count bucket (`SingleToken`, `SmallM`, `LargeM`).
    pub bucket: MatmulMBucket,
}

/// GPU matmul plan selection and host-to-device weight upload trace event (`L140.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuMatmulTraceEvent {
    /// Emitted when a projection routes through a resolved [`super::MatmulPlan`].
    MatmulPlanSelected {
        /// Projection category (`Attention`, `Mlp`, `Expert`, `LmHead`).
        kind: MatmulProjectionKind,
        /// Batch token count (`M`) for this projection dispatch.
        m_tokens: usize,
        /// Resolved [`super::MatmulPlan`] used to pick the kernel.
        plan: MatmulPlan,
    },
    /// Host-to-device weight bytes uploaded to GPU memory.
    WeightBytesUploaded {
        /// Number of weight bytes uploaded from host to device.
        bytes: u64,
    },
}

/// Session-cached table of resolved [`MatmulPlan`]s keyed by [`MatmulPlanCacheKey`] (`L140.A.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CachedMatmulPlanTable {
    entries: BTreeMap<MatmulPlanCacheKey, MatmulPlan>,
}

impl CachedMatmulPlanTable {
    /// Creates an empty [`CachedMatmulPlanTable`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Inserts a resolved [`MatmulPlan`] for `(layer_idx, kind, bucket)`.
    pub fn insert(
        &mut self,
        layer_idx: Option<usize>,
        kind: MatmulProjectionKind,
        bucket: MatmulMBucket,
        plan: MatmulPlan,
    ) {
        self.entries.insert(
            MatmulPlanCacheKey {
                layer_idx,
                kind,
                bucket,
            },
            plan,
        );
    }

    /// Looks up the cached [`MatmulPlan`] for `(layer_idx, kind, bucket)`.
    #[must_use]
    pub fn get(
        &self,
        layer_idx: Option<usize>,
        kind: MatmulProjectionKind,
        bucket: MatmulMBucket,
    ) -> Option<MatmulPlan> {
        self.entries
            .get(&MatmulPlanCacheKey {
                layer_idx,
                kind,
                bucket,
            })
            .copied()
    }

    /// Looks up the cached [`MatmulPlan`] for `(layer_idx, kind, m_tokens)`.
    #[must_use]
    pub fn get_for_m(
        &self,
        layer_idx: Option<usize>,
        kind: MatmulProjectionKind,
        m_tokens: usize,
    ) -> Option<MatmulPlan> {
        self.get(layer_idx, kind, MatmulMBucket::for_m(m_tokens))
    }

    /// Total number of cached `(layer, projection, M bucket)` plan entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no plans are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Error prefix when a `CoopMat2Direct` kernel is registered but no dispatch path consumes it (`L148.E.1`).
const ERR_COOPMAT2_DIRECT_DISPATCH_UNWIRED: &str =
    "VK_NV_cooperative_matrix2 direct-dequant kernel is registered but has no dispatch path";

/// Bounded output-row tile size (`256` rows -> 256B-aligned offsets, `<= 8 MiB` FP32 weight tile).
const DEQUANT_TILE_N: usize = 256;
const F32_BYTES: usize = 4;

fn add_cpu_proj_bias(out_c: &mut [f32], proj_bias: Option<&[f32]>, m: usize, n: usize) {
    let Some(bias) = proj_bias else {
        return;
    };
    for row in 0..m {
        if let Some(c_row) = out_c.get_mut(row * n..(row + 1) * n) {
            for (dst, &b) in c_row.iter_mut().zip(bias.iter()) {
                *dst += b;
            }
        }
    }
}

fn slice_gpu_tensor_bytes(
    src: &crate::GpuTensor,
    byte_offset: usize,
    shape: flm_common::Shape,
) -> Result<crate::GpuTensor> {
    let off_u64 = u64::try_from(byte_offset)
        .map_err(|e| Error::Compute(format!("sub-tensor byte offset overflow: {e}")))?;
    Ok(crate::GpuTensor {
        context: Arc::clone(&src.context),
        storage: Arc::clone(&src.storage),
        offset: src.offset.saturating_add(off_u64),
        dtype: src.dtype,
        shape,
    })
}

fn add_single_row_proj_bias_gpu(
    registry: &super::KernelRegistry,
    proj_bias: &crate::GpuTensor,
    out_c: &crate::GpuTensor,
) -> Result<()> {
    crate::kernels::elementwise::add_inplace_gpu(registry.add.as_ref(), proj_bias, out_c)
}

fn dispatch_tiled_dequant_gemm_gpu<F>(
    registry: &super::KernelRegistry,
    tensors: &crate::kernels::gemm::GemmTensors<'_>,
    (m, n, k): (usize, usize, usize),
    mut dequant_tile: F,
) -> Result<()>
where
    F: FnMut(usize, usize, &crate::GpuTensor) -> Result<()>,
{
    use gpu_compute::buffer::BufferRef;

    use crate::kernels::{
        elementwise::add_inplace_gpu,
        gemm_f32::{GemmF32Spec, GemmLayout, gemm_f32_gpu},
    };

    let max_tile_n = n.min(DEQUANT_TILE_N);
    if max_tile_n == 0 || m == 0 {
        return Ok(());
    }
    let w_tile_buf = crate::GpuTensor::alloc_f32(
        Arc::clone(&registry.device),
        flm_common::Shape::from([max_tile_n, k]),
    )?;
    let need_row_scatter = n > DEQUANT_TILE_N || tensors.proj_bias.is_some();
    let c_tile_buf = if need_row_scatter {
        Some(crate::GpuTensor::alloc_f32(
            Arc::clone(&registry.device),
            flm_common::Shape::from([m, max_tile_n]),
        )?)
    } else {
        None
    };
    let b_tile_buf = if tensors.proj_bias.is_some() {
        Some(crate::GpuTensor::alloc_f32(
            Arc::clone(&registry.device),
            flm_common::Shape::from([m, max_tile_n]),
        )?)
    } else {
        None
    };

    for n0 in (0..n).step_by(DEQUANT_TILE_N) {
        let tile_n = (n - n0).min(DEQUANT_TILE_N);
        let w_tile = slice_gpu_tensor_bytes(&w_tile_buf, 0, flm_common::Shape::from([tile_n, k]))?;
        dequant_tile(n0, tile_n, &w_tile)?;

        let Some(c_tile_backing) = &c_tile_buf else {
            return gemm_f32_gpu(
                registry.gemm_f32.as_ref(),
                tensors.a,
                &w_tile,
                tensors.out_c,
                GemmF32Spec::new(m, tile_n, k, GemmLayout::NT),
            );
        };
        let c_tile =
            slice_gpu_tensor_bytes(c_tile_backing, 0, flm_common::Shape::from([m, tile_n]))?;
        gemm_f32_gpu(
            registry.gemm_f32.as_ref(),
            tensors.a,
            &w_tile,
            &c_tile,
            GemmF32Spec::new(m, tile_n, k, GemmLayout::NT),
        )?;

        if let (Some(bias), Some(b_backing)) = (tensors.proj_bias, &b_tile_buf) {
            let tile_bytes_u64 = u64::try_from(tile_n.saturating_mul(F32_BYTES))
                .map_err(|e| Error::Compute(format!("tile_bytes overflow: {e}")))?;
            let bias_off_u64 = u64::try_from(n0.saturating_mul(F32_BYTES))
                .map_err(|e| Error::Compute(format!("bias_off overflow: {e}")))?;
            let mut rec = registry
                .device
                .recorder()
                .map_err(|e| Error::Compute(format!("bias broadcast recorder: {e}")))?;
            let bias_src = BufferRef {
                buffer: bias.storage.as_ref(),
                offset_bytes: bias.offset.saturating_add(bias_off_u64),
                len_bytes: tile_bytes_u64,
            };
            for r in 0..m {
                let row_off = u64::try_from(r.saturating_mul(tile_n).saturating_mul(F32_BYTES))
                    .map_err(|e| Error::Compute(format!("row_off overflow: {e}")))?;
                let dst_ref = BufferRef {
                    buffer: b_backing.storage.as_ref(),
                    offset_bytes: b_backing.offset.saturating_add(row_off),
                    len_bytes: tile_bytes_u64,
                };
                rec.copy(bias_src, dst_ref)
                    .map_err(|e| Error::Compute(format!("bias broadcast copy: {e}")))?;
            }
            let mut sub = rec
                .submit()
                .map_err(|e| Error::Compute(format!("bias broadcast submit: {e}")))?;
            sub.wait()
                .map_err(|e| Error::Compute(format!("bias broadcast wait: {e}")))?;

            let b_tile =
                slice_gpu_tensor_bytes(b_backing, 0, flm_common::Shape::from([m, tile_n]))?;
            add_inplace_gpu(registry.add.as_ref(), &b_tile, &c_tile)?;
        }

        let tile_bytes_u64 = u64::try_from(tile_n.saturating_mul(F32_BYTES))
            .map_err(|e| Error::Compute(format!("tile_bytes overflow: {e}")))?;
        let mut rec = registry
            .device
            .recorder()
            .map_err(|e| Error::Compute(format!("tile scatter recorder: {e}")))?;
        for r in 0..m {
            let src_off = u64::try_from(r.saturating_mul(tile_n).saturating_mul(F32_BYTES))
                .map_err(|e| Error::Compute(format!("src_off overflow: {e}")))?;
            let dst_off = u64::try_from(
                r.saturating_mul(n)
                    .saturating_add(n0)
                    .saturating_mul(F32_BYTES),
            )
            .map_err(|e| Error::Compute(format!("dst_off overflow: {e}")))?;
            rec.copy(
                BufferRef {
                    buffer: c_tile.storage.as_ref(),
                    offset_bytes: c_tile.offset.saturating_add(src_off),
                    len_bytes: tile_bytes_u64,
                },
                BufferRef {
                    buffer: tensors.out_c.storage.as_ref(),
                    offset_bytes: tensors.out_c.offset.saturating_add(dst_off),
                    len_bytes: tile_bytes_u64,
                },
            )
            .map_err(|e| Error::Compute(format!("tile scatter copy: {e}")))?;
        }
        let mut sub = rec
            .submit()
            .map_err(|e| Error::Compute(format!("tile scatter submit: {e}")))?;
        sub.wait()
            .map_err(|e| Error::Compute(format!("tile scatter wait: {e}")))?;
    }
    Ok(())
}

fn dispatch_affine8_scheme(
    registry: &super::KernelRegistry,
    tensors: &crate::kernels::gemm::GemmTensors<'_>,
    (m, n, k, group): (usize, usize, usize, usize),
    is_cpu: bool,
) -> Result<()> {
    use crate::kernels::affine8::{dequant_affine8_gpu_with_group, qmv_affine8_gpu_with_group};
    if is_cpu {
        let (a, w_q, scales, biases) = (
            tensors.a.read_f32()?,
            tensors.w_q.read_u32()?,
            tensors.scales.read_f32()?,
            tensors.biases.read_f32()?,
        );
        let proj_bias = tensors
            .proj_bias
            .map(crate::GpuTensor::read_f32)
            .transpose()?;
        let mut out_c = vec![0.0_f32; m.saturating_mul(n)];
        let shape = flm_quant::QuantizedShape {
            out_features: n,
            in_features: k,
            group_size: group,
        };
        for row in 0..m {
            let a_row = a.get(row * k..(row + 1) * k).ok_or_else(|| {
                Error::InvalidShape("affine8 activation row out of bounds".to_owned())
            })?;
            let c_row = out_c.get_mut(row * n..(row + 1) * n).ok_or_else(|| {
                Error::InvalidShape("affine8 output row out of bounds".to_owned())
            })?;
            flm_quant::qmv_affine8(&w_q, &scales, &biases, a_row, shape, c_row)?;
        }
        add_cpu_proj_bias(&mut out_c, proj_bias.as_deref(), m, n);
        return tensors.out_c.write_f32(&out_c);
    }
    if m == 1 {
        let kernel = registry.qmv_affine8_for_group(group, tensors.proj_bias.is_some())?;
        qmv_affine8_gpu_with_group(
            kernel.as_ref(),
            tensors.a,
            (tensors.w_q, tensors.scales, tensors.biases),
            tensors.out_c,
            tensors.proj_bias,
            (n, k),
            group,
        )
    } else {
        let dequant_kernel = registry.dequant_affine8_for_group(group)?;
        let w_words_per_row = flm_quant::packed_affine8_row_words(k);
        let groups_per_row =
            flm_quant::num_groups(k, group).map_err(|e| Error::InvalidShape(e.to_string()))?;
        dispatch_tiled_dequant_gemm_gpu(registry, tensors, (m, n, k), |n0, tile_n, w_tile| {
            let w_sub = slice_gpu_tensor_bytes(
                tensors.w_q,
                n0.saturating_mul(w_words_per_row).saturating_mul(F32_BYTES),
                flm_common::Shape::from([tile_n, w_words_per_row]),
            )?;
            let s_sub = slice_gpu_tensor_bytes(
                tensors.scales,
                n0.saturating_mul(groups_per_row).saturating_mul(F32_BYTES),
                flm_common::Shape::from([tile_n, groups_per_row]),
            )?;
            let b_sub = slice_gpu_tensor_bytes(
                tensors.biases,
                n0.saturating_mul(groups_per_row).saturating_mul(F32_BYTES),
                flm_common::Shape::from([tile_n, groups_per_row]),
            )?;
            dequant_affine8_gpu_with_group(
                dequant_kernel.as_ref(),
                (&w_sub, &s_sub, &b_sub),
                w_tile,
                (tile_n, k),
                group,
            )
        })
    }
}

fn dispatch_mxfp4_scheme(
    registry: &super::KernelRegistry,
    tensors: &crate::kernels::gemm::GemmTensors<'_>,
    (m, n, k): (usize, usize, usize),
    is_cpu: bool,
) -> Result<()> {
    use crate::kernels::mxfp4_fp8::{dequant_mxfp4_gpu, qmv_mxfp4_gpu};
    if is_cpu {
        let (a, w_q, scales_u32) = (
            tensors.a.read_f32()?,
            tensors.w_q.read_u32()?,
            tensors.scales.read_u32()?,
        );
        let proj_bias = tensors
            .proj_bias
            .map(crate::GpuTensor::read_f32)
            .transpose()?;
        let scales_bytes: &[u8] = bytemuck::cast_slice(&scales_u32);
        let scales_len = n.saturating_mul(k.div_euclid(flm_quant::MXFP4_GROUP_SIZE));
        let scales_e8m0 = scales_bytes.get(..scales_len).unwrap_or(scales_bytes);
        let mut out_c = vec![0.0_f32; m.saturating_mul(n)];
        for row in 0..m {
            let a_row = a.get(row * k..(row + 1) * k).unwrap_or(&[]);
            let c_row = out_c.get_mut(row * n..(row + 1) * n).unwrap_or(&mut []);
            flm_quant::qmv_mxfp4(&w_q, scales_e8m0, a_row, n, k, c_row)?;
        }
        add_cpu_proj_bias(&mut out_c, proj_bias.as_deref(), m, n);
        return tensors.out_c.write_f32(&out_c);
    }
    if m == 1 {
        qmv_mxfp4_gpu(
            registry.qmv_mxfp4.as_ref(),
            tensors.w_q,
            tensors.scales,
            tensors.a,
            tensors.out_c,
            n,
            k,
        )?;
        if let Some(bias) = tensors.proj_bias {
            add_single_row_proj_bias_gpu(registry, bias, tensors.out_c)?;
        }
        Ok(())
    } else {
        let w_words_per_row = k.div_euclid(8);
        let scale_bytes_per_row = k.div_euclid(flm_quant::MXFP4_GROUP_SIZE);
        dispatch_tiled_dequant_gemm_gpu(registry, tensors, (m, n, k), |n0, tile_n, w_tile| {
            let w_sub = slice_gpu_tensor_bytes(
                tensors.w_q,
                n0.saturating_mul(w_words_per_row).saturating_mul(F32_BYTES),
                flm_common::Shape::from([tile_n, w_words_per_row]),
            )?;
            let scale_tile_words = tile_n
                .saturating_mul(scale_bytes_per_row)
                .div_ceil(F32_BYTES);
            let s_sub = slice_gpu_tensor_bytes(
                tensors.scales,
                n0.saturating_mul(scale_bytes_per_row),
                flm_common::Shape::from([scale_tile_words.max(1)]),
            )?;
            dequant_mxfp4_gpu(
                registry.dequant_mxfp4.as_ref(),
                &w_sub,
                &s_sub,
                w_tile,
                tile_n,
                k,
            )
        })
    }
}

fn dispatch_fp8_e4m3_scheme(
    registry: &super::KernelRegistry,
    tensors: &crate::kernels::gemm::GemmTensors<'_>,
    (m, n, k, block): (usize, usize, usize, usize),
    is_cpu: bool,
) -> Result<()> {
    use crate::kernels::mxfp4_fp8::{dequant_fp8_e4m3_gpu, qmv_fp8_e4m3_gpu};
    if is_cpu {
        let (a, w_q, scales) = (
            tensors.a.read_f32()?,
            tensors.w_q.read_u32()?,
            tensors.scales.read_f32()?,
        );
        let proj_bias = tensors
            .proj_bias
            .map(crate::GpuTensor::read_f32)
            .transpose()?;
        let mut out_c = vec![0.0_f32; m.saturating_mul(n)];
        for row in 0..m {
            let a_row = a.get(row * k..(row + 1) * k).unwrap_or(&[]);
            let c_row = out_c.get_mut(row * n..(row + 1) * n).unwrap_or(&mut []);
            flm_quant::qmv_fp8_e4m3(&w_q, &scales, a_row, n, k, block, c_row)?;
        }
        add_cpu_proj_bias(&mut out_c, proj_bias.as_deref(), m, n);
        return tensors.out_c.write_f32(&out_c);
    }
    if m == 1 {
        qmv_fp8_e4m3_gpu(
            registry.qmv_fp8_e4m3.as_ref(),
            tensors.w_q,
            tensors.scales,
            tensors.a,
            tensors.out_c,
            (n, k, block),
        )?;
        if let Some(bias) = tensors.proj_bias {
            add_single_row_proj_bias_gpu(registry, bias, tensors.out_c)?;
        }
        Ok(())
    } else {
        let w_words_per_row = k.div_euclid(4);
        let scales_per_row = k.div_ceil(block.max(1));
        dispatch_tiled_dequant_gemm_gpu(registry, tensors, (m, n, k), |n0, tile_n, w_tile| {
            let w_sub = slice_gpu_tensor_bytes(
                tensors.w_q,
                n0.saturating_mul(w_words_per_row).saturating_mul(F32_BYTES),
                flm_common::Shape::from([tile_n, w_words_per_row]),
            )?;
            let s_sub = slice_gpu_tensor_bytes(
                tensors.scales,
                n0.saturating_mul(scales_per_row).saturating_mul(F32_BYTES),
                flm_common::Shape::from([tile_n, scales_per_row]),
            )?;
            dequant_fp8_e4m3_gpu(
                registry.dequant_fp8_e4m3.as_ref(),
                &w_sub,
                &s_sub,
                w_tile,
                tile_n,
                k,
                block,
            )
        })
    }
}

pub(crate) type KquantSlotKey = (flm_common::WeightScheme, DType, bool, bool);
pub(crate) type KquantCacheEntry = (KquantSlotKey, Arc<dyn ComputeKernel>);
pub(crate) type Affine8SlotKey = (usize, DType, bool, bool);
pub(crate) type Affine8CacheEntry = (Affine8SlotKey, Arc<dyn ComputeKernel>);

impl super::KernelRegistry {
    /// Returns the registry-cached `kv_cache_write_f32` compute kernel (`L169.C.2`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if shader compilation fails.
    pub fn kv_cache_write_f32_kernel(&self) -> Result<&Arc<dyn ComputeKernel>> {
        if let Some(existing) = self.kv_cache_write_f32_slot.get() {
            return Ok(existing);
        }
        let compiled =
            crate::kernels::kv_precision::compile_kv_cache_write_f32_kernel(self.device.as_ref())?;
        if let Err(_existing) = self.kv_cache_write_f32_slot.set(compiled) {
            tracing::debug!("kv_cache_write_f32_slot initialized concurrently");
        }
        self.kv_cache_write_f32_slot
            .get()
            .ok_or_else(|| Error::Compute("kv_cache_write_f32_slot missing".to_owned()))
    }

    /// Returns the registry-cached [`crate::kernels::mla::MlaQ4Kernels`] suite (`L173.D.1`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if shader compilation fails.
    pub fn mla_q4_kernels(&self) -> Result<&crate::kernels::mla::MlaQ4Kernels> {
        if let Some(existing) = self.mla_q4_slot.get() {
            return Ok(existing);
        }
        let compiled = crate::kernels::mla::compile_mla_q4_kernels(self.device.as_ref())?;
        if let Err(_existing) = self.mla_q4_slot.set(compiled) {
            tracing::debug!("mla_q4_slot initialized concurrently");
        }
        self.mla_q4_slot
            .get()
            .ok_or_else(|| Error::Compute("mla_q4_slot missing".to_owned()))
    }

    pub(crate) fn qmv_affine8_for_group(
        &self,
        group: usize,
        with_bias: bool,
    ) -> Result<Arc<dyn ComputeKernel>> {
        if group == flm_quant::GROUP_SIZE {
            return Ok(if with_bias {
                Arc::clone(&self.qmv_affine8_bias)
            } else {
                Arc::clone(&self.qmv_affine8)
            });
        }
        let key: Affine8SlotKey = (group, self.dtype, false, with_bias);
        {
            let guard = self
                .dynamic_affine8
                .lock()
                .map_err(|e| Error::Compute(format!("affine8 cache lock: {e}")))?;
            if let Some((_, existing)) = guard.iter().find(|(k, _)| *k == key) {
                return Ok(Arc::clone(existing));
            }
        }
        let norm_dev = super::lazy::ShaderNormalizingDevice(Arc::clone(&self.device));
        let compiled = crate::kernels::affine8::compile_qmv_affine8_kernel_with_group(
            &norm_dev, self.dtype, group, with_bias,
        )?;
        self.dynamic_affine8
            .lock()
            .map_err(|e| Error::Compute(format!("affine8 cache lock: {e}")))?
            .push((key, Arc::clone(&compiled)));
        Ok(compiled)
    }

    pub(crate) fn dequant_affine8_for_group(&self, group: usize) -> Result<Arc<dyn ComputeKernel>> {
        if group == flm_quant::GROUP_SIZE {
            return Ok(Arc::clone(&self.dequant_affine8));
        }
        let key: Affine8SlotKey = (group, self.dtype, true, false);
        {
            let guard = self
                .dynamic_affine8
                .lock()
                .map_err(|e| Error::Compute(format!("affine8 cache lock: {e}")))?;
            if let Some((_, existing)) = guard.iter().find(|(k, _)| *k == key) {
                return Ok(Arc::clone(existing));
            }
        }
        let norm_dev = super::lazy::ShaderNormalizingDevice(Arc::clone(&self.device));
        let compiled = crate::kernels::affine8::compile_dequant_affine8_kernel_with_group(
            &norm_dev, self.dtype, group,
        )?;
        self.dynamic_affine8
            .lock()
            .map_err(|e| Error::Compute(format!("affine8 cache lock: {e}")))?
            .push((key, Arc::clone(&compiled)));
        Ok(compiled)
    }

    pub(crate) fn kquant_pipeline(
        &self,
        scheme: flm_common::WeightScheme,
        is_mmq: bool,
        with_bias: bool,
    ) -> Result<Arc<dyn ComputeKernel>> {
        use crate::kernels::qmv_kquant::{compile_mmq_kquant_kernel, compile_qmv_kquant_kernel};
        let key: KquantSlotKey = (scheme, self.dtype, is_mmq, with_bias);
        {
            let guard = self
                .dynamic_kquant
                .lock()
                .map_err(|e| Error::Compute(format!("kquant cache lock: {e}")))?;
            if let Some((_, existing)) = guard.iter().find(|(k, _)| *k == key) {
                return Ok(Arc::clone(existing));
            }
        }
        let norm_dev = super::lazy::ShaderNormalizingDevice(Arc::clone(&self.device));
        let compiled = if is_mmq {
            compile_mmq_kquant_kernel(&norm_dev, scheme, self.dtype, with_bias)?
        } else {
            compile_qmv_kquant_kernel(&norm_dev, scheme, self.dtype, with_bias)?
        };
        self.dynamic_kquant
            .lock()
            .map_err(|e| Error::Compute(format!("kquant cache lock: {e}")))?
            .push((key, Arc::clone(&compiled)));
        Ok(compiled)
    }
}

fn dispatch_kquant_scheme(
    registry: &super::KernelRegistry,
    tensors: &crate::kernels::gemm::GemmTensors<'_>,
    (m, n, k): (usize, usize, usize),
    scheme: flm_common::WeightScheme,
    is_cpu: bool,
) -> Result<()> {
    use crate::kernels::qmv_kquant::{
        KquantMatmulTensors, kquant_matmul_cpu, kquant_row_bytes, mmq_kquant_gpu, qmv_kquant_gpu,
    };
    if is_cpu {
        let a = tensors.a.read_f32()?;
        let w_words = tensors.w_q.read_u32()?;
        let proj_bias = tensors
            .proj_bias
            .map(crate::GpuTensor::read_f32)
            .transpose()?;
        let total_bytes = n.saturating_mul(kquant_row_bytes(scheme, k)?);
        let raw_bytes: &[u8] = bytemuck::cast_slice(&w_words);
        let w_bytes = raw_bytes.get(..total_bytes).ok_or_else(|| {
            Error::InvalidShape(format!(
                "{scheme:?} w_q holds {} bytes, need {total_bytes}",
                raw_bytes.len()
            ))
        })?;
        let mut out_c = vec![0.0_f32; m.saturating_mul(n)];
        kquant_matmul_cpu(scheme, w_bytes, &a, &mut out_c, (m, n, k))?;
        add_cpu_proj_bias(&mut out_c, proj_bias.as_deref(), m, n);
        return tensors.out_c.write_f32(&out_c);
    }
    let kq_tensors = KquantMatmulTensors {
        x: tensors.a,
        w_q: tensors.w_q,
        out: tensors.out_c,
        proj_bias: tensors.proj_bias,
    };
    let with_bias = tensors.proj_bias.is_some();
    if m == 1 {
        let kernel = registry.kquant_pipeline(scheme, false, with_bias)?;
        qmv_kquant_gpu(kernel.as_ref(), &kq_tensors, scheme, (n, k))
    } else {
        let kernel = registry.kquant_pipeline(scheme, true, with_bias)?;
        mmq_kquant_gpu(
            kernel.as_ref(),
            registry.quantize_q8_1.as_ref(),
            &kq_tensors,
            scheme,
            (m, n, k),
        )
    }
}

fn dispatch_non_affine4_scheme(
    registry: &super::KernelRegistry,
    tensors: &crate::kernels::gemm::GemmTensors<'_>,
    m: usize,
    n: usize,
    k: usize,
    weight_scheme: flm_common::WeightScheme,
    plan: MatmulPlan,
) -> Result<Option<MatmulPlan>> {
    let is_cpu = registry
        .device
        .as_any()
        .downcast_ref::<crate::CpuDevice>()
        .is_some();
    match weight_scheme {
        flm_common::WeightScheme::Affine8 { group } => {
            dispatch_affine8_scheme(registry, tensors, (m, n, k, group), is_cpu)?;
            Ok(Some(plan))
        }
        flm_common::WeightScheme::Mxfp4 => {
            dispatch_mxfp4_scheme(registry, tensors, (m, n, k), is_cpu)?;
            Ok(Some(plan))
        }
        flm_common::WeightScheme::Fp8E4m3 { block } => {
            dispatch_fp8_e4m3_scheme(registry, tensors, (m, n, k, block), is_cpu)?;
            Ok(Some(plan))
        }
        flm_common::WeightScheme::Q6K
        | flm_common::WeightScheme::Q5K
        | flm_common::WeightScheme::Q4K
        | flm_common::WeightScheme::Iq4Xs
        | flm_common::WeightScheme::Q3K
        | flm_common::WeightScheme::Q2K => {
            dispatch_kquant_scheme(registry, tensors, (m, n, k), weight_scheme, is_cpu)?;
            Ok(Some(plan))
        }
        _ => Ok(None),
    }
}

pub(super) fn dispatch_matmul_plan_impl(
    registry: &super::KernelRegistry,
    tensors: &crate::kernels::gemm::GemmTensors<'_>,
    m: usize,
    n: usize,
    k: usize,
    weight_scheme: flm_common::WeightScheme,
) -> Result<MatmulPlan> {
    use crate::kernels::qgemm::{MmqBlockFormat, mmq_gpu};

    let plan = registry.matmul_plan(m, weight_scheme);
    tracing::trace!(m, n, k, plan = plan.as_str(), "dispatching MatmulPlan");
    if let Some(handled_plan) =
        dispatch_non_affine4_scheme(registry, tensors, m, n, k, weight_scheme, plan)?
    {
        return Ok(handled_plan);
    }
    if registry
        .device
        .as_any()
        .downcast_ref::<crate::CpuDevice>()
        .is_some()
        && plan != MatmulPlan::IntegerMmq
    {
        let (a, w_q, scales, biases) = (
            tensors.a.read_f32()?,
            tensors.w_q.read_u32()?,
            tensors.scales.read_f32()?,
            tensors.biases.read_f32()?,
        );
        let proj_bias = tensors
            .proj_bias
            .map(crate::GpuTensor::read_f32)
            .transpose()?;
        let mut out_c = vec![0.0_f32; m.saturating_mul(n)];
        let mut cpu_in = crate::kernels::gemm::GemmCpuInputs {
            a: &a,
            w_q: &w_q,
            scales: &scales,
            biases: &biases,
            proj_bias: proj_bias.as_deref(),
            m,
            n,
            k,
            out_c: &mut out_c,
        };
        crate::kernels::gemm::gemm_cpu(&mut cpu_in)?;
        tensors.out_c.write_f32(&out_c)?;
        return Ok(plan);
    }
    match plan {
        MatmulPlan::Mmv => {
            let qmv_tensors = crate::kernels::qgemm::QmvTensors {
                x: tensors.a,
                w_q: tensors.w_q,
                scales: tensors.scales,
                biases: tensors.biases,
                out: tensors.out_c,
            };
            if let Some(bias) = tensors.proj_bias {
                crate::kernels::qgemm::qmv_bias_gpu(
                    registry.qmv_4bit_bias.as_ref(),
                    &qmv_tensors,
                    bias,
                    n,
                    k,
                )?;
            } else {
                crate::kernels::qgemm::qmv_gpu(registry.qmv_4bit.as_ref(), &qmv_tensors, n, k)?;
            }
        }
        MatmulPlan::SmallMMmq => {
            if tensors.proj_bias.is_none()
                && k.is_multiple_of(crate::kernels::qgemm::QUANT_GROUP_SIZE)
            {
                let gs_u32 = u32::try_from(crate::kernels::qgemm::QUANT_GROUP_SIZE).unwrap_or(64);
                let kernel = registry.qmm_small_m_variant(8, gs_u32)?;
                let m_u32 =
                    u32::try_from(m).map_err(|e| Error::Compute(format!("m overflow: {e}")))?;
                let n_u32 =
                    u32::try_from(n).map_err(|e| Error::Compute(format!("n overflow: {e}")))?;
                let k_u32 =
                    u32::try_from(k).map_err(|e| Error::Compute(format!("k overflow: {e}")))?;
                let params: [u32; 4] = [m_u32, n_u32, k_u32, 0];
                let (grid_x, grid_y) = if n_u32 <= 65535 {
                    (n_u32, 1)
                } else {
                    (65535, n_u32.div_ceil(65535))
                };
                crate::kernels::dispatch_kernel_sync(
                    registry.device.as_ref(),
                    kernel.as_ref(),
                    Dispatch::xy(grid_x, grid_y),
                    &[
                        tensors.a,
                        tensors.w_q,
                        tensors.scales,
                        tensors.biases,
                        tensors.out_c,
                    ],
                    &params,
                )?;
            } else {
                let gemm_kernel = if tensors.proj_bias.is_some() {
                    &registry.gemm_4bit_bias
                } else {
                    &registry.gemm_4bit
                };
                crate::kernels::gemm::gemm_gpu(gemm_kernel.as_ref(), tensors, m, n, k)?;
            }
        }
        MatmulPlan::IntegerMmq => {
            let mmq_kernel = if tensors.proj_bias.is_some() {
                &registry.mmq_4bit_bias
            } else {
                &registry.mmq_4bit
            };
            mmq_gpu(
                mmq_kernel.as_ref(),
                registry.quantize_q8_1.as_ref(),
                tensors,
                m,
                n,
                k,
                MmqBlockFormat::from_scheme(weight_scheme),
            )?;
        }
        MatmulPlan::CoopMat16 => {
            crate::coop_matrix_qmm::dispatch_coop_matrix_or_fallback_qmm(
                registry.device.as_ref(),
                registry,
                tensors,
                m,
                n,
                k,
            )?;
        }
        MatmulPlan::CoopMat2Direct => {
            return Err(Error::Compute(format!(
                "{ERR_COOPMAT2_DIRECT_DISPATCH_UNWIRED}: {}",
                super::KERNEL_ID_QMM_COOPMAT2_DIRECT
            )));
        }
        MatmulPlan::SimdgroupMatrix8 => {
            crate::metal_simdgroup::dispatch_metal_simdgroup_or_fallback(
                registry, tensors, m, n, k,
            )?;
        }
        MatmulPlan::HandTiledWgsl => {
            let gemm_kernel = if tensors.proj_bias.is_some() {
                &registry.gemm_4bit_bias
            } else {
                &registry.gemm_4bit
            };
            crate::kernels::gemm::gemm_gpu(gemm_kernel.as_ref(), tensors, m, n, k)?;
        }
    }
    Ok(plan)
}

/// Indirect-position RoPE, MLA, and GQA decode pipelines reading `(position, kv_len)` from
/// device `step_words` storage buffer for zero-host-dispatch secondary replay (`L172.A.1`).
#[derive(Debug, Clone)]
pub struct DecodeIndirectKernels {
    /// Interleaved linear `RoPE` (`CUSTOM_FREQS = false, INDIRECT_POS = true`).
    pub rope_interleaved: Arc<dyn ComputeKernel>,
    /// `NeoX` linear `RoPE` (`CUSTOM_FREQS = false, INDIRECT_POS = true`).
    pub rope_neox: Arc<dyn ComputeKernel>,
    /// Table-driven interleaved `RoPE` (`CUSTOM_FREQS = true, INDIRECT_POS = true`).
    pub rope_table_interleaved: Arc<dyn ComputeKernel>,
    /// Table-driven `NeoX` `RoPE` (`CUSTOM_FREQS = true, INDIRECT_POS = true`).
    pub rope_table_neox: Arc<dyn ComputeKernel>,
    /// Standard-dimension MLA decode (`INDIRECT_POS = true`).
    pub mla_decode: Arc<dyn ComputeKernel>,
    /// Split-K stage-1 MLA decode (`INDIRECT_POS = true`, dynamic `num_splits`).
    pub mla_decode_splitk: Arc<dyn ComputeKernel>,
    /// Split-K stage-2 MLA reduction (`INDIRECT_POS = true`, dynamic `active_splits`, `L180.C`).
    pub mla_decode_reduce: Arc<dyn ComputeKernel>,
    /// Dense `f32`/`f16` GQA decode (`INDIRECT_POS = true`).
    pub gqa_decode: Arc<dyn ComputeKernel>,
    /// Packed `Bf16` GQA decode (`INDIRECT_POS = true`, `L180.C`).
    pub gqa_decode_bf16: Arc<dyn ComputeKernel>,
    /// Packed `Bf16` absorbed MLA decode (`INDIRECT_POS = true`, `L180.C`).
    pub mla_decode_bf16: Arc<dyn ComputeKernel>,
    /// Packed `Bf16` KV-cache row writer (`INDIRECT_POS = true`, `L180.C`).
    pub pack_kv_bf16: Arc<dyn ComputeKernel>,
    /// Fused single-token GQA Q/K `RMSNorm` + table `RoPE` + `F32`/`Bf16` KV write (`INDIRECT_POS = true`).
    pub gqa_qkv_prep_f32: Arc<dyn ComputeKernel>,
}

/// Number of compute pipelines compiled by [`compile_decode_indirect_kernels`].
pub(super) const DECODE_INDIRECT_PIPELINE_COUNT: usize = 12;

pub(super) fn compile_decode_indirect_kernels(
    device: &dyn ComputeDevice,
    dtype: DType,
) -> Result<DecodeIndirectKernels> {
    use crate::kernels::{
        attention_gqa::{compile_gqa_decode_indirect_kernel, compile_gqa_qkv_prep_indirect_kernel},
        kv_precision::compile_bf16_kv_indirect_kernels,
        mla::{compile_mla_decode_indirect_kernels, compile_mla_decode_reduce_indirect_kernel},
        rope::{RopeLayout, compile_rope_indirect_kernel},
    };
    let rope_interleaved =
        compile_rope_indirect_kernel(device, dtype, RopeLayout::Interleaved, false)?;
    let rope_neox = compile_rope_indirect_kernel(device, dtype, RopeLayout::NeoX, false)?;
    let rope_table_interleaved =
        compile_rope_indirect_kernel(device, dtype, RopeLayout::Interleaved, true)?;
    let rope_table_neox = compile_rope_indirect_kernel(device, dtype, RopeLayout::NeoX, true)?;
    let (mla_decode, mla_decode_splitk) = compile_mla_decode_indirect_kernels(device, dtype)?;
    let mla_decode_reduce = compile_mla_decode_reduce_indirect_kernel(device, dtype)?;
    let gqa_decode = compile_gqa_decode_indirect_kernel(device, dtype)?;
    let bf16_kv = compile_bf16_kv_indirect_kernels(device)?;
    let gqa_qkv_prep_f32 = compile_gqa_qkv_prep_indirect_kernel(device)?;
    Ok(DecodeIndirectKernels {
        rope_interleaved,
        rope_neox,
        rope_table_interleaved,
        rope_table_neox,
        mla_decode,
        mla_decode_splitk,
        mla_decode_reduce,
        gqa_decode,
        gqa_decode_bf16: bf16_kv.gqa_decode,
        mla_decode_bf16: bf16_kv.mla_decode,
        pack_kv_bf16: bf16_kv.pack_kv,
        gqa_qkv_prep_f32,
    })
}

impl super::KernelRegistry {
    /// Lazily compiles and returns [`DecodeIndirectKernels`] for secondary decode replay (`L172.A.1`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if compilation fails on the device.
    pub fn decode_indirect_kernels(&self) -> Result<&DecodeIndirectKernels> {
        if let Some(cached) = self.decode_indirect.get() {
            return Ok(cached);
        }
        let dtype = self.dtype;
        let shared_dev = Arc::clone(&self.device);
        self.init_once_cell(
            &self.decode_indirect,
            DECODE_INDIRECT_PIPELINE_COUNT,
            |raw_dev| {
                tracing::trace!(
                    backend = ?raw_dev.backend_kind(),
                    "compiling decode indirect kernels"
                );
                let norm_dev = super::lazy::ShaderNormalizingDevice(shared_dev);
                compile_decode_indirect_kernels(&norm_dev, dtype)
            },
        )
    }

    /// Eagerly compiles all lazy [`std::sync::OnceLock`] pipelines and parameterized variants (`L142.A.2`).
    ///
    /// # Errors
    /// Returns [`Error`] if any deferred pipeline fails to compile.
    pub fn warmup_model_pipelines(&self) -> Result<usize> {
        self.warmup_model_pipelines_skipping(None)
    }

    /// Eagerly compiles lazy pipelines, optionally skipping a kernel family for Gate R proof testing (`L142.A.2`).
    ///
    /// # Errors
    /// Returns [`Error`] if any enabled deferred pipeline fails to compile.
    pub fn warmup_model_pipelines_skipping(&self, skip_family: Option<&str>) -> Result<usize> {
        let mut count = 0usize;
        if !matches!(skip_family, Some("small_m")) {
            for &((tile_m, group_size), _) in &self.parameterized_qmm_small_m {
                self.qmm_small_m_variant(tile_m, group_size)?;
                count = count.saturating_add(1);
            }
            for &((tile_m, group_size), _) in &self.parameterized_gather_qmm_small_m {
                self.gather_qmm_small_m_variant(tile_m, group_size)?;
                count = count.saturating_add(1);
            }
        }
        for lazy in &self.lazy_pipelines {
            if lazy.id() == crate::kernels::router::ID_MOE_TOPK_RADIX_SELECT {
                match lazy.try_compile() {
                    Ok(_) => count = count.saturating_add(1),
                    Err(err) => {
                        tracing::warn!(error = %err, "optional radix select pipeline unavailable");
                    }
                }
                continue;
            }
            lazy.try_compile()?;
            count = count.saturating_add(1);
        }
        for &(rank, _) in &self.parameterized_lora_down_batch {
            self.lora_down_batch_variant(rank)?;
            count = count.saturating_add(1);
        }
        for &(top_k, _) in &self.parameterized_sample_reduce {
            self.sample_reduce_variant(top_k)?;
            count = count.saturating_add(1);
        }
        if !matches!(skip_family, Some("kda")) {
            self.kda_chunkwise_wy_kernel()?;
            self.kda_recurrent_step_batch_kernel()?;
            count = count.saturating_add(2);
        }
        if !matches!(skip_family, Some("mla")) {
            self.mla_prefill_absorbed_kernels()?;
            count = count.saturating_add(3);
        }
        if !matches!(skip_family, Some("attention")) {
            self.decode_indirect_kernels()?;
            count = count.saturating_add(DECODE_INDIRECT_PIPELINE_COUNT);
        }
        Ok(count)
    }
}
