//! Native GPU matrix-multiplication helpers for non-`Affine4` [`super::RepackedTiles`] (`L172.C.1`).

use std::sync::Arc;

use flm_quant::{
    Affine8QuantizedMat, AffineBitsQuantizedMat, BYTES_PER_U32, GROUP_SIZE, pack_u16_sb_words,
};
use gpu_compute::{Binding, CommandStream, ComputeDevice, Dispatch, ShaderType, TypedBuffer};

use super::RepackedTiles;
use crate::constants::NIBBLES_PER_U32;

const ERR_ELEMENTWISE_OVERFLOW: &str = "Affine8 sub-block accumulation element count overflows u32";

type SubblockGpuBuffers = (
    flm_ops::GpuTensor,
    flm_ops::GpuTensor,
    flm_ops::GpuTensor,
    flm_common::WeightScheme,
    bool,
);

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, ShaderType)]
struct AddKernelParams {
    num_elements: u32,
    alpha: f32,
}

fn gpu_u32(
    dev: &Arc<dyn ComputeDevice>,
    dims: [usize; 2],
    data: &[u32],
) -> flm_common::Result<flm_ops::GpuTensor> {
    flm_ops::GpuTensor::from_u32(Arc::clone(dev), flm_common::Shape::from(dims), data)
}

fn gpu_f32(
    dev: &Arc<dyn ComputeDevice>,
    dims: [usize; 2],
    data: &[f32],
) -> flm_common::Result<flm_ops::GpuTensor> {
    flm_ops::GpuTensor::from_f32(Arc::clone(dev), flm_common::Shape::from(dims), data)
}

fn gpu_zero_f32(dev: &Arc<dyn ComputeDevice>) -> flm_common::Result<flm_ops::GpuTensor> {
    flm_ops::GpuTensor::from_f32(Arc::clone(dev), flm_common::Shape::from([1]), &[0.0_f32])
}

fn add_gpu_tensors_inplace(
    add_kernel: &dyn gpu_compute::ComputeKernel,
    delta: &flm_ops::GpuTensor,
    accum: &flm_ops::GpuTensor,
) -> flm_common::Result<()> {
    let num_elements = u32::try_from(accum.numel())
        .map_err(|e| flm_common::Error::Compute(format!("{ERR_ELEMENTWISE_OVERFLOW}: {e}")))?;
    if num_elements == 0 {
        return Ok(());
    }
    let params = AddKernelParams {
        num_elements,
        alpha: 1.0,
    };
    let wg = flm_ops::kernels::ELEMENTWISE_WORKGROUP_SIZE;
    let grid = Dispatch::x(num_elements.div_ceil(wg));
    let bindings: [&dyn Binding; 2] = [delta, accum];
    flm_ops::kernels::dispatch_kernel_sync(
        accum.device().as_ref(),
        add_kernel,
        grid,
        &bindings,
        &params,
    )
}

impl RepackedTiles {
    fn affine8_w_gpu_tensor(
        mat: &Affine8QuantizedMat,
        dev: &Arc<dyn ComputeDevice>,
        preuploaded_w_q: Option<&Arc<TypedBuffer<u32>>>,
    ) -> flm_common::Result<(flm_ops::GpuTensor, bool)> {
        let words_per_row = mat.in_features.div_ceil(BYTES_PER_U32);
        let shape = flm_common::Shape::from([mat.out_features, words_per_row]);
        if let Some(buf) = preuploaded_w_q.filter(|b| b.len() == mat.w_q.len()) {
            return Ok((
                flm_ops::GpuTensor {
                    context: Arc::clone(dev),
                    storage: Arc::clone(buf.device_buffer()),
                    offset: buf.offset_bytes(),
                    dtype: flm_common::DType::U32,
                    shape,
                },
                true,
            ));
        }
        Ok((
            flm_ops::GpuTensor::from_u32(Arc::clone(dev), shape, &mat.w_q)?,
            false,
        ))
    }

    fn padded_affine8_w_gpu(
        mat: &Affine8QuantizedMat,
        dev: &Arc<dyn ComputeDevice>,
        preuploaded_w_q: Option<&Arc<TypedBuffer<u32>>>,
        in_pad: usize,
    ) -> flm_common::Result<flm_ops::GpuTensor> {
        if in_pad == mat.in_features {
            let (w_gpu, w_reused) = Self::affine8_w_gpu_tensor(mat, dev, preuploaded_w_q)?;
            if !w_reused {
                flm_ops::registry::record_gpu_weight_upload_bytes(w_gpu.buffer().size_bytes());
            }
            return Ok(w_gpu);
        }
        let wpr = mat.in_features.div_ceil(BYTES_PER_U32);
        let wpr_pad = in_pad.div_ceil(BYTES_PER_U32);
        let mut w_pad = vec![0_u32; mat.out_features * wpr_pad];
        for (src_r, dst_r) in mat
            .w_q
            .chunks_exact(wpr)
            .zip(w_pad.chunks_exact_mut(wpr_pad))
        {
            if let Some(d) = dst_r.get_mut(..wpr) {
                d.copy_from_slice(src_r);
            }
        }
        let w_gpu = flm_ops::GpuTensor::from_u32(
            Arc::clone(dev),
            flm_common::Shape::from([mat.out_features, wpr_pad]),
            &w_pad,
        )?;
        flm_ops::registry::record_gpu_weight_upload_bytes(w_gpu.buffer().size_bytes());
        Ok(w_gpu)
    }

    fn stage_affine8_subblock_slices(
        mat: &Affine8QuantizedMat,
        x_batch: &[f32],
        (m, in_pad, eff_gs, sub_idx): (usize, usize, usize, usize),
        x_sub: &mut [f32],
        s_sub: &mut [f32],
        b_sub: &mut [f32],
    ) {
        let (out_f, in_f, gs) = (mat.out_features, mat.in_features, mat.group_size.max(1));
        let (grp64, gpr) = (in_pad.div_euclid(GROUP_SIZE), in_f.div_ceil(gs));
        x_sub.fill(0.0);
        for tok in 0..m {
            for b64 in 0..grp64 {
                let col0 = b64 * GROUP_SIZE + sub_idx * eff_gs;
                let col1 = (col0 + eff_gs).min(in_f);
                if col0 < col1
                    && let (Some(src), Some(dst)) = (
                        x_batch.get(tok * in_f + col0..tok * in_f + col1),
                        x_sub.get_mut(tok * in_pad + col0..tok * in_pad + col1),
                    )
                {
                    dst.copy_from_slice(src);
                }
            }
        }
        s_sub.fill(0.0);
        b_sub.fill(0.0);
        for row in 0..out_f {
            for b64 in 0..grp64 {
                let col0 = b64 * GROUP_SIZE + sub_idx * eff_gs;
                if col0 < in_f {
                    let g_src = col0.div_euclid(gs);
                    let dst_i = row * grp64 + b64;
                    if let (Some(&sv), Some(sd)) =
                        (mat.scales.get(row * gpr + g_src), s_sub.get_mut(dst_i))
                    {
                        *sd = sv;
                    }
                    if let (Some(&bv), Some(bd)) =
                        (mat.biases.get(row * gpr + g_src), b_sub.get_mut(dst_i))
                    {
                        *bd = bv;
                    }
                }
            }
        }
    }

    fn dispatch_affine8_subblocks_gpu(
        mat: &Affine8QuantizedMat,
        registry: &flm_ops::KernelRegistry,
        preuploaded_w_q: Option<&Arc<TypedBuffer<u32>>>,
        x_batch: &[f32],
        m: usize,
        out_batch: &mut [f32],
    ) -> flm_common::Result<flm_ops::registry::MatmulPlan> {
        let dev = &registry.device;
        let (out_f, in_f, gs) = (mat.out_features, mat.in_features, mat.group_size.max(1));
        if dev.as_any().downcast_ref::<flm_ops::CpuDevice>().is_some() {
            Self::Affine8(mat.clone()).qmm(x_batch, m, out_batch)?;
            return Ok(registry.matmul_plan(m, flm_common::WeightScheme::Affine8 { group: gs }));
        }
        let in_pad = in_f.next_multiple_of(GROUP_SIZE);
        let eff_gs = if GROUP_SIZE.is_multiple_of(gs) {
            gs
        } else {
            BYTES_PER_U32
        };
        let (sub_cnt, grp64) = (GROUP_SIZE.div_euclid(eff_gs), in_pad.div_euclid(GROUP_SIZE));
        let w_gpu = Self::padded_affine8_w_gpu(mat, dev, preuploaded_w_q, in_pad)?;
        let out_gpu =
            flm_ops::GpuTensor::alloc_f32(Arc::clone(dev), flm_common::Shape::from([m, out_f]))?;
        let part_gpu =
            flm_ops::GpuTensor::alloc_f32(Arc::clone(dev), flm_common::Shape::from([m, out_f]))?;
        let (mut x_sub, mut s_sub, mut b_sub) = (
            vec![0.0_f32; m * in_pad],
            vec![0.0_f32; out_f * grp64],
            vec![0.0_f32; out_f * grp64],
        );
        let scheme64 = flm_common::WeightScheme::Affine8 { group: GROUP_SIZE };
        let mut last_plan = registry.matmul_plan(m, scheme64);

        for sub_idx in 0..sub_cnt {
            Self::stage_affine8_subblock_slices(
                mat,
                x_batch,
                (m, in_pad, eff_gs, sub_idx),
                &mut x_sub,
                &mut s_sub,
                &mut b_sub,
            );
            let a_gpu = gpu_f32(dev, [m, in_pad], &x_sub)?;
            let s_gpu = gpu_f32(dev, [out_f, grp64], &s_sub)?;
            let b_gpu = gpu_f32(dev, [out_f, grp64], &b_sub)?;
            let sb_sz = s_gpu.buffer().size_bytes() + b_gpu.buffer().size_bytes();
            flm_ops::registry::record_gpu_weight_upload_bytes(sb_sz);
            let target_out = if sub_idx == 0 { &out_gpu } else { &part_gpu };
            let tensors = flm_ops::kernels::gemm::GemmTensors {
                a: &a_gpu,
                w_q: &w_gpu,
                scales: &s_gpu,
                biases: &b_gpu,
                out_c: target_out,
                proj_bias: None,
            };
            last_plan = registry.dispatch_matmul_plan(&tensors, m, out_f, in_pad, scheme64)?;
            if sub_idx > 0 {
                add_gpu_tensors_inplace(registry.add.as_ref(), &part_gpu, &out_gpu)?;
            }
        }
        flm_ops::registry::record_gpu_matmul_plan_selected(
            flm_ops::registry::MatmulProjectionKind::LmHead,
            m,
            last_plan,
        );
        out_batch.copy_from_slice(&out_gpu.read_f32()?);
        Ok(last_plan)
    }

    fn upload_non_affine4_gpu_tensors(
        &self,
        dev: &Arc<dyn ComputeDevice>,
        preuploaded_w_q: Option<&Arc<TypedBuffer<u32>>>,
    ) -> flm_common::Result<Option<SubblockGpuBuffers>> {
        let (out_f, in_f) = (self.out_features(), self.in_features());
        match self {
            Self::Affine8(mat) => {
                let gpr = in_f.div_ceil(mat.group_size.max(1));
                let (w_gpu, w_reused) = Self::affine8_w_gpu_tensor(mat, dev, preuploaded_w_q)?;
                let s_gpu = gpu_f32(dev, [out_f, gpr], &mat.scales)?;
                let b_gpu = gpu_f32(dev, [out_f, gpr], &mat.biases)?;
                let scheme = flm_common::WeightScheme::Affine8 {
                    group: mat.group_size,
                };
                Ok(Some((w_gpu, s_gpu, b_gpu, scheme, w_reused)))
            }
            Self::Mxfp4(mat) => {
                let wpr = in_f.div_ceil(NIBBLES_PER_U32);
                let mut su32 = vec![0_u32; mat.scales_byte_len().div_ceil(BYTES_PER_U32)];
                let w_gpu = match mat {
                    super::Mxfp4Tile::Owned(owned) => {
                        flm_quant::pack_e8m0_scales_zero_padded_into(
                            &owned.scales_e8m0,
                            &mut su32,
                        )?;
                        gpu_u32(dev, [out_f, wpr], &owned.w_q)?
                    }
                    super::Mxfp4Tile::MappedGguf(_) => {
                        let mut w_tmp = vec![0_u32; mat.w_q_word_len()];
                        mat.repack_into_packed_u32(&mut w_tmp, &mut su32)?;
                        mat.advise_dontneed();
                        gpu_u32(dev, [out_f, wpr], &w_tmp)?
                    }
                };
                let s_sh = flm_common::Shape::from([su32.len()]);
                let s_gpu = flm_ops::GpuTensor::from_u32(Arc::clone(dev), s_sh, &su32)?;
                Ok(Some((
                    w_gpu,
                    s_gpu,
                    gpu_zero_f32(dev)?,
                    flm_common::WeightScheme::Mxfp4,
                    false,
                )))
            }
            Self::Fp8E4m3(mat) => {
                let (wpr, gpr) = (
                    in_f.div_ceil(BYTES_PER_U32),
                    in_f.div_ceil(mat.block_size.max(1)),
                );
                let w_gpu = gpu_u32(dev, [out_f, wpr], &mat.w_q)?;
                let s_gpu = gpu_f32(dev, [out_f, gpr], &mat.scales)?;
                let scheme = flm_common::WeightScheme::Fp8E4m3 {
                    block: mat.block_size,
                };
                Ok(Some((w_gpu, s_gpu, gpu_zero_f32(dev)?, scheme, false)))
            }
            Self::Affine4Bf16(_)
            | Self::AffineBits(_)
            | Self::Q4_0(_)
            | Self::Gguf(_)
            | Self::Kquant(_)
            | Self::BonsaiTernary(_) => Ok(None),
        }
    }

    fn dispatch_affine_bits_gpu(
        mat: &AffineBitsQuantizedMat,
        registry: &flm_ops::KernelRegistry,
        preuploaded_w_q: Option<&Arc<TypedBuffer<u32>>>,
        x_batch: &[f32],
        m: usize,
        out_batch: &mut [f32],
    ) -> flm_common::Result<flm_ops::registry::MatmulPlan> {
        let dev = &registry.device;
        let scheme = flm_common::WeightScheme::Affine4 {
            group: mat.group_size,
        };
        let plan = flm_ops::registry::MatmulPlan::resolve(m, scheme, dev.caps());
        if dev.as_any().downcast_ref::<flm_ops::CpuDevice>().is_some() {
            flm_ops::kernels::affine_bits::qmv_affine_bits_batch_cpu(mat, x_batch, m, out_batch)?;
            return Ok(plan);
        }
        let reused_w_q = preuploaded_w_q.filter(|b| b.len() == mat.w_q.len());
        let owned_w_q = if reused_w_q.is_some() {
            None
        } else {
            let uploaded = TypedBuffer::<u32>::storage_from(dev.as_ref(), &mat.w_q)
                .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
            flm_ops::registry::record_gpu_weight_upload_bytes(uploaded.size_bytes());
            Some(uploaded)
        };
        let w_q_ref: &TypedBuffer<u32> = match (reused_w_q, owned_w_q.as_ref()) {
            (Some(buf), _) => buf.as_ref(),
            (None, Some(buf)) => buf,
            (None, None) => {
                return Err(flm_common::Error::Compute(
                    "missing uploaded AffineBits w_q buffer".to_owned(),
                ));
            }
        };
        let scales_packed = pack_u16_sb_words(&mat.scales_f16);
        let biases_packed = pack_u16_sb_words(&mat.biases_f16);
        let scales_gpu = TypedBuffer::<u32>::storage_from(dev.as_ref(), &scales_packed)
            .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
        let biases_gpu = TypedBuffer::<u32>::storage_from(dev.as_ref(), &biases_packed)
            .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
        flm_ops::registry::record_gpu_weight_upload_bytes(
            scales_gpu
                .size_bytes()
                .saturating_add(biases_gpu.size_bytes()),
        );
        let in_gpu = TypedBuffer::<f32>::storage_from(dev.as_ref(), x_batch)
            .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
        let out_gpu = TypedBuffer::<f32>::storage(dev.as_ref(), m.saturating_mul(mat.out_features))
            .map_err(|err| flm_common::Error::Compute(err.to_string()))?;

        crate::model::graph_weights::quant::affine8::register_affine8_compute_device(dev);
        let kernel = crate::model::graph_weights::get_or_compile_qmv_affine_bits_kernel(
            dev.as_ref(),
            mat.bits,
            mat.group_size,
            mat.scales_are_bf16,
        )?;
        let dims = flm_ops::kernels::affine_bits::QmvAffineBitsDims::contiguous(
            mat.bits,
            mat.out_features,
            mat.in_features,
            mat.group_size,
            m,
        )?;
        let bindings = flm_ops::kernels::affine_bits::QmvAffineBitsBindings {
            in_x: &in_gpu,
            w_q: w_q_ref,
            scales_u32: &scales_gpu,
            biases_u32: &biases_gpu,
            out_y: &out_gpu,
        };
        let mut cmd = CommandStream::recording(Arc::clone(dev))
            .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
        flm_ops::kernels::affine_bits::record_qmv_affine_bits(
            &mut cmd,
            kernel.as_ref(),
            &bindings,
            &dims,
        )?;
        cmd.submit_and_wait()
            .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
        flm_ops::registry::record_gpu_matmul_plan_selected(
            flm_ops::registry::MatmulProjectionKind::LmHead,
            m,
            plan,
        );
        out_gpu
            .read_into(out_batch)
            .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
        Ok(plan)
    }

    fn dispatch_kquant_gpu(
        mat: &super::KquantRawMat,
        registry: &flm_ops::KernelRegistry,
        preuploaded_w_q: Option<&Arc<TypedBuffer<u32>>>,
        x_batch: &[f32],
        m: usize,
        out_batch: &mut [f32],
    ) -> flm_common::Result<flm_ops::registry::MatmulPlan> {
        let dev = &registry.device;
        let (out_f, in_f) = (mat.out_features, mat.in_features);
        let plan = flm_ops::registry::MatmulPlan::resolve(m, mat.scheme, dev.caps());
        if dev.as_any().downcast_ref::<flm_ops::CpuDevice>().is_some() {
            flm_ops::kernels::qmv_kquant::kquant_matmul_cpu(
                mat.scheme,
                mat.raw_bytes(),
                x_batch,
                out_batch,
                (m, out_f, in_f),
            )?;
            return Ok(plan);
        }
        let shape = flm_common::Shape::from([mat.w_q.len()]);
        let (w_gpu, w_reused) =
            if let Some(buf) = preuploaded_w_q.filter(|b| b.len() == mat.w_q.len()) {
                (
                    flm_ops::GpuTensor {
                        context: Arc::clone(dev),
                        storage: Arc::clone(buf.device_buffer()),
                        offset: buf.offset_bytes(),
                        dtype: flm_common::DType::U32,
                        shape,
                    },
                    true,
                )
            } else {
                (
                    flm_ops::GpuTensor::from_u32(Arc::clone(dev), shape, &mat.w_q)?,
                    false,
                )
            };
        if !w_reused {
            flm_ops::registry::record_gpu_weight_upload_bytes(w_gpu.buffer().size_bytes());
        }
        let a_gpu = flm_ops::GpuTensor::from_f32(
            Arc::clone(dev),
            flm_common::Shape::from([m, in_f]),
            x_batch,
        )?;
        let out_gpu =
            flm_ops::GpuTensor::alloc_f32(Arc::clone(dev), flm_common::Shape::from([m, out_f]))?;
        let kq_tensors = flm_ops::kernels::qmv_kquant::KquantMatmulTensors {
            x: &a_gpu,
            w_q: &w_gpu,
            out: &out_gpu,
            proj_bias: None,
        };
        if m <= 1 {
            crate::model::graph_weights::quant::affine8::register_affine8_compute_device(dev);
            let qmv = crate::model::graph_weights::get_or_compile_qmv_kquant_kernel(
                dev.as_ref(),
                registry.dtype,
                mat.scheme,
            )?;
            flm_ops::kernels::qmv_kquant::qmv_kquant_gpu(
                qmv.as_ref(),
                &kq_tensors,
                mat.scheme,
                (out_f, in_f),
            )?;
        } else {
            let mmq = flm_ops::kernels::qmv_kquant::compile_mmq_kquant_kernel(
                dev.as_ref(),
                mat.scheme,
                registry.dtype,
                false,
            )?;
            flm_ops::kernels::qmv_kquant::mmq_kquant_gpu(
                mmq.as_ref(),
                registry.quantize_q8_1.as_ref(),
                &kq_tensors,
                mat.scheme,
                (m, out_f, in_f),
            )?;
        }
        flm_ops::registry::record_gpu_matmul_plan_selected(
            flm_ops::registry::MatmulProjectionKind::LmHead,
            m,
            plan,
        );
        let host_out = out_gpu.read_f32()?;
        out_batch.copy_from_slice(&host_out);
        Ok(plan)
    }

    /// Dispatches native GPU matrix multiplication for `Affine8`, `Mxfp4`, and `Fp8E4m3` tiles
    /// using their exact packed buffer lengths (never re-quantizing to 4-bit).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if GPU allocation or kernel dispatch fails.
    pub fn forward_gpu_non_affine4(
        &self,
        registry: &flm_ops::KernelRegistry,
        x_batch: &[f32],
        m: usize,
        out_batch: &mut [f32],
    ) -> flm_common::Result<Option<flm_ops::registry::MatmulPlan>> {
        self.forward_gpu_non_affine4_with_device(registry, None, x_batch, m, out_batch)
    }

    /// Dispatches native GPU matrix multiplication reusing `preuploaded_w_q` when present.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if GPU allocation or kernel dispatch fails.
    pub fn forward_gpu_non_affine4_with_device(
        &self,
        registry: &flm_ops::KernelRegistry,
        preuploaded_w_q: Option<&Arc<TypedBuffer<u32>>>,
        x_batch: &[f32],
        m: usize,
        out_batch: &mut [f32],
    ) -> flm_common::Result<Option<flm_ops::registry::MatmulPlan>> {
        if let Self::AffineBits(mat) = self {
            return Self::dispatch_affine_bits_gpu(
                mat,
                registry,
                preuploaded_w_q,
                x_batch,
                m,
                out_batch,
            )
            .map(Some);
        }
        if let Self::Kquant(mat) = self {
            return Self::dispatch_kquant_gpu(
                mat,
                registry,
                preuploaded_w_q,
                x_batch,
                m,
                out_batch,
            )
            .map(Some);
        }
        if let Self::BonsaiTernary(mat) = self {
            return mat
                .dispatch_gpu(registry, preuploaded_w_q, x_batch, m, out_batch)
                .map(Some);
        }
        if let Self::Affine8(mat) = self
            && (mat.group_size != GROUP_SIZE || !mat.in_features.is_multiple_of(GROUP_SIZE))
        {
            return Self::dispatch_affine8_subblocks_gpu(
                mat,
                registry,
                preuploaded_w_q,
                x_batch,
                m,
                out_batch,
            )
            .map(Some);
        }
        let dev = &registry.device;
        let Some((w_gpu, s_gpu, b_gpu, scheme, w_reused)) =
            self.upload_non_affine4_gpu_tensors(dev, preuploaded_w_q)?
        else {
            return Ok(None);
        };
        let out_f = self.out_features();
        let in_f = self.in_features();
        let a_gpu = flm_ops::GpuTensor::from_f32(
            Arc::clone(dev),
            flm_common::Shape::from([m, in_f]),
            x_batch,
        )?;
        let out_gpu =
            flm_ops::GpuTensor::alloc_f32(Arc::clone(dev), flm_common::Shape::from([m, out_f]))?;
        let sb_bytes = s_gpu
            .buffer()
            .size_bytes()
            .saturating_add(b_gpu.buffer().size_bytes());
        let uploaded_weight_bytes = if w_reused {
            sb_bytes
        } else {
            w_gpu.buffer().size_bytes().saturating_add(sb_bytes)
        };
        flm_ops::registry::record_gpu_weight_upload_bytes(uploaded_weight_bytes);
        let tensors = flm_ops::kernels::gemm::GemmTensors {
            a: &a_gpu,
            w_q: &w_gpu,
            scales: &s_gpu,
            biases: &b_gpu,
            out_c: &out_gpu,
            proj_bias: None,
        };
        let plan = registry.dispatch_matmul_plan(&tensors, m, out_f, in_f, scheme)?;
        flm_ops::registry::record_gpu_matmul_plan_selected(
            flm_ops::registry::MatmulProjectionKind::LmHead,
            m,
            plan,
        );
        let host_out = out_gpu.read_f32()?;
        out_batch.copy_from_slice(&host_out);
        Ok(Some(plan))
    }
}
