//! GPU-resident weights, `LoRA` adapters, `AdamW` moment buffers, and pre-compiled pipelines
//! for [`super::GpuLoraTrainer`] (`Wave 3D`).
//!
//! Uploads frozen 4-bit base weights (`w_q`, `scales`, `biases`), layer/final `RMSNorm` scales,
//! trainable `LoRA` matrices (`lora_a`, `lora_b`), and `AdamW` moment buffers (`m`, `v`) to the
//! [`gpu_compute::ComputeDevice`] **once** and keeps them resident across optimization steps.

use std::sync::Arc;

use flm_common::Shape;
use flm_ops::{
    GpuTensor, KernelRegistry,
    kernels::{
        BACKWARD_WAVE1_WORKGROUP_SIZE, GemmF32Spec, GemmLayout, GemmTensors, ID_ADAMW_AND_NORM,
        ID_QMM_TRANSPOSED_4BIT, LoraBackwardSpec, TRANSPOSED_QMV_TILE_SIZE, TransposedQmm4BitSpec,
        Wave1BackwardParams, compile_wave1_kernel, dispatch_kernel_sync, gemm_f32_gpu, gemm_gpu,
    },
};
use gpu_compute::{Binding, ComputeDevice, Dispatch, kernel::ComputeKernel};

use super::{
    FrozenLinear4Bit, LoraAdapterGradients, LoraOptimizerMoments, LoraStepParams,
    MultiTargetLayerWeights, NUM_LORA_PROJECTION_TARGETS, TrainableLoraAdapter,
};
use crate::optim::MIN_CLIP_DENOM_EPS;

const ENTRY_QMM_TRANSPOSED_4BIT: &str = "qmm_transposed_4bit_kernel";
const ENTRY_ADAMW_AND_NORM: &str = "adamw_and_norm_kernel";
const ADAMW_MODE_STEP: u32 = 0;
const ADAMW_MODE_SQUARE: u32 = 1;
const MIN_TENSOR_LEN: usize = 1;

/// Resident GPU buffers for a single frozen 4-bit affine linear projection.
#[derive(Debug)]
pub(crate) struct GpuFrozenLinear4Bit {
    pub(crate) out_features: usize,
    pub(crate) in_features: usize,
    pub(crate) group_size: usize,
    pub(crate) w_q: GpuTensor,
    pub(crate) scales: GpuTensor,
    pub(crate) biases: GpuTensor,
}

impl GpuFrozenLinear4Bit {
    fn upload(dev: &Arc<dyn ComputeDevice>, proj: &FrozenLinear4Bit) -> Result<Self, String> {
        let q = &proj.quantized;
        let w_q = alloc_u32_slice(dev, &q.w_q)?;
        let scales = alloc_f32_slice(dev, &q.scales)?;
        let biases = alloc_f32_slice(dev, &q.biases)?;
        Ok(Self {
            out_features: proj.out_features,
            in_features: proj.in_features,
            group_size: q.group_size,
            w_q,
            scales,
            biases,
        })
    }

    fn device_bytes(&self) -> u64 {
        tensor_bytes(&self.w_q)
            .saturating_add(tensor_bytes(&self.scales))
            .saturating_add(tensor_bytes(&self.biases))
    }
}

/// Resident GPU buffers for one decoder layer's frozen 4-bit projections.
#[derive(Debug)]
pub(crate) struct GpuResidentLayer {
    pub(crate) projections: [GpuFrozenLinear4Bit; NUM_LORA_PROJECTION_TARGETS],
}

impl GpuResidentLayer {
    fn upload(
        dev: &Arc<dyn ComputeDevice>,
        layer: &MultiTargetLayerWeights,
    ) -> Result<Self, String> {
        let mut iter = layer.projections.iter();
        let mut next_proj = || -> Result<GpuFrozenLinear4Bit, String> {
            let p = iter
                .next()
                .ok_or_else(|| "missing layer projection slot".to_owned())?;
            GpuFrozenLinear4Bit::upload(dev, p)
        };
        let projections = [
            next_proj()?,
            next_proj()?,
            next_proj()?,
            next_proj()?,
            next_proj()?,
            next_proj()?,
            next_proj()?,
        ];
        Ok(Self { projections })
    }

    fn device_bytes(&self) -> u64 {
        self.projections
            .iter()
            .map(GpuFrozenLinear4Bit::device_bytes)
            .sum()
    }
}

/// Resident GPU parameter, gradient, and `AdamW` moment buffers for a single `LoRA` adapter.
#[derive(Debug)]
pub(crate) struct GpuResidentAdapter {
    pub(crate) rank: usize,
    pub(crate) in_features: usize,
    pub(crate) out_features: usize,
    pub(crate) scale: f32,
    pub(crate) lora_a: GpuTensor,
    pub(crate) lora_b: GpuTensor,
    pub(crate) d_lora_a: GpuTensor,
    pub(crate) d_lora_b: GpuTensor,
    pub(crate) m_a: GpuTensor,
    pub(crate) v_a: GpuTensor,
    pub(crate) m_b: GpuTensor,
    pub(crate) v_b: GpuTensor,
    pub(crate) sq_a: GpuTensor,
    pub(crate) sq_b: GpuTensor,
}

impl GpuResidentAdapter {
    fn upload(
        dev: &Arc<dyn ComputeDevice>,
        ad: &TrainableLoraAdapter,
        moments: (&[f32], &[f32], &[f32], &[f32]),
    ) -> Result<Self, String> {
        let rank = ad.lora_ref.rank.max(MIN_TENSOR_LEN);
        let inf = ad.in_features.max(MIN_TENSOR_LEN);
        let outf = ad.out_features.max(MIN_TENSOR_LEN);
        let lora_a = GpuTensor::from_f32(Arc::clone(dev), Shape::from([rank, inf]), &ad.lora_a)
            .map_err(|e| e.to_string())?;
        let lora_b = GpuTensor::from_f32(Arc::clone(dev), Shape::from([outf, rank]), &ad.lora_b)
            .map_err(|e| e.to_string())?;
        let d_lora_a = alloc_zeros_2d(dev, rank, inf)?;
        let d_lora_b = alloc_zeros_2d(dev, outf, rank)?;
        let m_a = alloc_f32_slice(dev, moments.0)?;
        let v_a = alloc_f32_slice(dev, moments.1)?;
        let m_b = alloc_f32_slice(dev, moments.2)?;
        let v_b = alloc_f32_slice(dev, moments.3)?;
        let sq_a = alloc_zeros_1d(dev, ad.lora_a.len())?;
        let sq_b = alloc_zeros_1d(dev, ad.lora_b.len())?;
        Ok(Self {
            rank,
            in_features: inf,
            out_features: outf,
            scale: ad.lora_ref.scale,
            lora_a,
            lora_b,
            d_lora_a,
            d_lora_b,
            m_a,
            v_a,
            m_b,
            v_b,
            sq_a,
            sq_b,
        })
    }

    fn device_bytes(&self) -> u64 {
        [
            &self.lora_a,
            &self.lora_b,
            &self.d_lora_a,
            &self.d_lora_b,
            &self.m_a,
            &self.v_a,
            &self.m_b,
            &self.v_b,
            &self.sq_a,
            &self.sq_b,
        ]
        .into_iter()
        .map(tensor_bytes)
        .sum()
    }
}

/// Device-resident weights, moments, and compiled compute pipelines persisted across GPU steps.
#[derive(Debug)]
pub(crate) struct GpuLoraDeviceState {
    pub(crate) device_ptr: usize,
    pub(crate) weight_upload_count: usize,
    pub(crate) registry: KernelRegistry,
    pub(crate) qmm_t_kernel: Arc<dyn ComputeKernel>,
    pub(crate) adamw_norm_kernel: Arc<dyn ComputeKernel>,
    pub(crate) pad_float_buf: GpuTensor,
    pub(crate) pad_word_buf: GpuTensor,
    pub(crate) layers: Vec<GpuResidentLayer>,
    pub(crate) lm_head: GpuFrozenLinear4Bit,
    pub(crate) adapters: Vec<GpuResidentAdapter>,
}

fn tensor_bytes(t: &GpuTensor) -> u64 {
    t.buffer().size_bytes()
}

fn alloc_f32_slice(dev: &Arc<dyn ComputeDevice>, data: &[f32]) -> Result<GpuTensor, String> {
    if data.is_empty() {
        GpuTensor::from_f32(Arc::clone(dev), Shape::from([MIN_TENSOR_LEN]), &[0.0_f32])
            .map_err(|e| e.to_string())
    } else {
        GpuTensor::from_f32(Arc::clone(dev), Shape::from([data.len()]), data)
            .map_err(|e| e.to_string())
    }
}

fn alloc_u32_slice(dev: &Arc<dyn ComputeDevice>, data: &[u32]) -> Result<GpuTensor, String> {
    if data.is_empty() {
        GpuTensor::from_u32(Arc::clone(dev), Shape::from([MIN_TENSOR_LEN]), &[0_u32])
            .map_err(|e| e.to_string())
    } else {
        GpuTensor::from_u32(Arc::clone(dev), Shape::from([data.len()]), data)
            .map_err(|e| e.to_string())
    }
}

fn alloc_zeros_1d(dev: &Arc<dyn ComputeDevice>, len: usize) -> Result<GpuTensor, String> {
    let n = len.max(MIN_TENSOR_LEN);
    GpuTensor::from_f32(Arc::clone(dev), Shape::from([n]), &vec![0.0_f32; n])
        .map_err(|e| e.to_string())
}

fn alloc_zeros_2d(
    dev: &Arc<dyn ComputeDevice>,
    rows: usize,
    cols: usize,
) -> Result<GpuTensor, String> {
    let r = rows.max(MIN_TENSOR_LEN);
    let c = cols.max(MIN_TENSOR_LEN);
    GpuTensor::from_f32(Arc::clone(dev), Shape::from([r, c]), &vec![0.0_f32; r * c])
        .map_err(|e| e.to_string())
}

impl GpuLoraDeviceState {
    pub(crate) fn initialize(
        dev: &Arc<dyn ComputeDevice>,
        layers_host: &[MultiTargetLayerWeights],
        lm_head_host: &FrozenLinear4Bit,
        adapters_host: &[TrainableLoraAdapter],
        moments_host: Option<&LoraOptimizerMoments>,
        prev_uploads: usize,
    ) -> Result<Self, String> {
        let registry = KernelRegistry::new(Arc::clone(dev)).map_err(|e| e.to_string())?;
        let qmm_t_kernel = compile_wave1_kernel(
            dev.as_ref(),
            ID_QMM_TRANSPOSED_4BIT,
            ENTRY_QMM_TRANSPOSED_4BIT,
        )
        .map_err(|e| e.to_string())?;
        let adamw_norm_kernel =
            compile_wave1_kernel(dev.as_ref(), ID_ADAMW_AND_NORM, ENTRY_ADAMW_AND_NORM)
                .map_err(|e| e.to_string())?;
        let pad_float_buf = alloc_zeros_1d(dev, MIN_TENSOR_LEN)?;
        let pad_word_buf = alloc_u32_slice(dev, &[0_u32])?;

        let mut layers = Vec::with_capacity(layers_host.len());
        for layer in layers_host {
            layers.push(GpuResidentLayer::upload(dev, layer)?);
        }
        let lm_head = GpuFrozenLinear4Bit::upload(dev, lm_head_host)?;

        let mut adapters = Vec::with_capacity(adapters_host.len());
        for (idx, ad) in adapters_host.iter().enumerate() {
            let zero_a;
            let zero_b;
            let (ma, va, mb, vb) = if let Some(m) = moments_host
                && let (Some(ma), Some(va), Some(mb), Some(vb)) = (
                    m.m_a.get(idx),
                    m.v_a.get(idx),
                    m.m_b.get(idx),
                    m.v_b.get(idx),
                ) {
                (ma.as_slice(), va.as_slice(), mb.as_slice(), vb.as_slice())
            } else {
                zero_a = vec![0.0_f32; ad.lora_a.len()];
                zero_b = vec![0.0_f32; ad.lora_b.len()];
                (
                    zero_a.as_slice(),
                    zero_a.as_slice(),
                    zero_b.as_slice(),
                    zero_b.as_slice(),
                )
            };
            adapters.push(GpuResidentAdapter::upload(dev, ad, (ma, va, mb, vb))?);
        }

        Ok(Self {
            device_ptr: Arc::as_ptr(dev).cast::<()>() as usize,
            weight_upload_count: prev_uploads.saturating_add(1),
            registry,
            qmm_t_kernel,
            adamw_norm_kernel,
            pad_float_buf,
            pad_word_buf,
            layers,
            lm_head,
            adapters,
        })
    }

    pub(crate) fn live_device_bytes(&self) -> u64 {
        let layers_b: u64 = self.layers.iter().map(GpuResidentLayer::device_bytes).sum();
        let adapters_b: u64 = self
            .adapters
            .iter()
            .map(GpuResidentAdapter::device_bytes)
            .sum();
        layers_b
            .saturating_add(self.lm_head.device_bytes())
            .saturating_add(adapters_b)
            .saturating_add(tensor_bytes(&self.pad_float_buf))
            .saturating_add(tensor_bytes(&self.pad_word_buf))
    }

    /// Execute forward 4-bit projection + optional resident `LoRA` delta on GPU without re-uploading weights.
    pub(crate) fn forward_linear_resident(
        &self,
        dev: &Arc<dyn ComputeDevice>,
        x: &[f32],
        batch: usize,
        proj: &GpuFrozenLinear4Bit,
        adapter_slot: Option<usize>,
    ) -> Result<Vec<f32>, String> {
        let (inf, outf) = (proj.in_features, proj.out_features);
        let x_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::from([batch, inf]), x)
            .map_err(|e| e.to_string())?;
        let out_gpu = alloc_zeros_2d(dev, batch, outf)?;
        gemm_gpu(
            self.registry.gemm_4bit.as_ref(),
            &GemmTensors {
                a: &x_gpu,
                w_q: &proj.w_q,
                scales: &proj.scales,
                biases: &proj.biases,
                out_c: &out_gpu,
                proj_bias: None,
            },
            batch,
            outf,
            inf,
        )
        .map_err(|e| e.to_string())?;

        if let Some(slot_idx) = adapter_slot {
            let ad = self
                .adapters
                .get(slot_idx)
                .ok_or_else(|| "resident LoRA adapter slot out of bounds".to_owned())?;
            let u_gpu = alloc_zeros_2d(dev, batch, ad.rank)?;
            gemm_f32_gpu(
                self.registry.gemm_f32.as_ref(),
                &x_gpu,
                &ad.lora_a,
                &u_gpu,
                GemmF32Spec::new(batch, ad.rank, inf, GemmLayout::NT),
            )
            .map_err(|e| e.to_string())?;
            gemm_f32_gpu(
                self.registry.gemm_f32.as_ref(),
                &u_gpu,
                &ad.lora_b,
                &out_gpu,
                GemmF32Spec::new(batch, outf, ad.rank, GemmLayout::NT)
                    .with_alpha_beta(ad.scale, 1.0),
            )
            .map_err(|e| e.to_string())?;
        }

        out_gpu.read_f32().map_err(|e| e.to_string())
    }

    /// Execute backward transposed 4-bit QMM + optional resident `LoRA` backward on GPU without re-uploading weights.
    pub(crate) fn backward_linear_resident(
        &self,
        dev: &Arc<dyn ComputeDevice>,
        (x, dy, batch): (&[f32], &[f32], usize),
        proj: &GpuFrozenLinear4Bit,
        adapter_slot: Option<usize>,
        grads_out: &mut [LoraAdapterGradients],
    ) -> Result<Vec<f32>, String> {
        let qs = TransposedQmm4BitSpec {
            batch,
            out_features: proj.out_features,
            in_features: proj.in_features,
            group_size: proj.group_size,
        };
        let upstream_grad_gpu =
            GpuTensor::from_f32(Arc::clone(dev), Shape::from([batch, qs.out_features]), dy)
                .map_err(|e| e.to_string())?;
        let grad_x_gpu = alloc_zeros_2d(dev, batch, qs.in_features)?;

        let batch_u32 = u32::try_from(qs.batch).map_err(|e| e.to_string())?;
        let out_u32 = u32::try_from(qs.out_features).map_err(|e| e.to_string())?;
        let in_u32 = u32::try_from(qs.in_features).map_err(|e| e.to_string())?;
        let group_u32 = u32::try_from(qs.group_size).map_err(|e| e.to_string())?;
        let params = Wave1BackwardParams {
            dim0: batch_u32,
            dim1: out_u32,
            dim2: in_u32,
            flags: group_u32,
            scalar0: 0.0,
            scalar1: 0.0,
            scalar2: 0.0,
            scalar3: 0.0,
        };
        let grid = Dispatch::new(
            in_u32.div_ceil(TRANSPOSED_QMV_TILE_SIZE),
            batch_u32.div_ceil(TRANSPOSED_QMV_TILE_SIZE),
            1,
        );
        dispatch_kernel_sync(
            dev.as_ref(),
            self.qmm_t_kernel.as_ref(),
            grid,
            &[
                &upstream_grad_gpu,
                &proj.scales,
                &proj.biases,
                &proj.w_q,
                &grad_x_gpu,
                &self.pad_float_buf,
                &self.pad_float_buf,
            ],
            &params,
        )
        .map_err(|e| e.to_string())?;

        if let Some(slot_idx) = adapter_slot {
            let ad = self
                .adapters
                .get(slot_idx)
                .ok_or_else(|| "resident LoRA adapter slot out of bounds".to_owned())?;
            let gr = grads_out
                .get_mut(slot_idx)
                .ok_or_else(|| "LoRA gradient slot out of bounds".to_owned())?;
            let ls = LoraBackwardSpec {
                batch,
                in_features: ad.in_features,
                out_features: ad.out_features,
                rank: ad.rank,
                scale: ad.scale,
            };
            let x_gpu =
                GpuTensor::from_f32(Arc::clone(dev), Shape::from([batch, ls.in_features]), x)
                    .map_err(|e| e.to_string())?;
            let u_gpu = alloc_zeros_2d(dev, batch, ls.rank)?;
            gemm_f32_gpu(
                self.registry.gemm_f32.as_ref(),
                &x_gpu,
                &ad.lora_a,
                &u_gpu,
                GemmF32Spec::new(batch, ls.rank, ls.in_features, GemmLayout::NT),
            )
            .map_err(|e| e.to_string())?;
            gemm_f32_gpu(
                self.registry.gemm_f32.as_ref(),
                &upstream_grad_gpu,
                &u_gpu,
                &ad.d_lora_b,
                GemmF32Spec::new(ls.out_features, ls.rank, batch, GemmLayout::TN)
                    .with_alpha_beta(ls.scale, 0.0),
            )
            .map_err(|e| e.to_string())?;
            let grad_rank_gpu = alloc_zeros_2d(dev, batch, ls.rank)?;
            gemm_f32_gpu(
                self.registry.gemm_f32.as_ref(),
                &upstream_grad_gpu,
                &ad.lora_b,
                &grad_rank_gpu,
                GemmF32Spec::new(batch, ls.rank, ls.out_features, GemmLayout::NN)
                    .with_alpha_beta(ls.scale, 0.0),
            )
            .map_err(|e| e.to_string())?;
            gemm_f32_gpu(
                self.registry.gemm_f32.as_ref(),
                &grad_rank_gpu,
                &x_gpu,
                &ad.d_lora_a,
                GemmF32Spec::new(ls.rank, ls.in_features, batch, GemmLayout::TN),
            )
            .map_err(|e| e.to_string())?;
            gemm_f32_gpu(
                self.registry.gemm_f32.as_ref(),
                &grad_rank_gpu,
                &ad.lora_a,
                &grad_x_gpu,
                GemmF32Spec::new(batch, ls.in_features, ls.rank, GemmLayout::NN)
                    .with_alpha_beta(1.0, 1.0),
            )
            .map_err(|e| e.to_string())?;

            let down_grad_host = ad.d_lora_a.read_f32().map_err(|e| e.to_string())?;
            let up_grad_host = ad.d_lora_b.read_f32().map_err(|e| e.to_string())?;
            for (dst, &s) in gr.d_lora_a.iter_mut().zip(&down_grad_host) {
                *dst += s;
            }
            for (dst, &s) in gr.d_lora_b.iter_mut().zip(&up_grad_host) {
                *dst += s;
            }
        }

        grad_x_gpu.read_f32().map_err(|e| e.to_string())
    }

    /// Execute global gradient norm reduction + in-place `AdamW` update directly on resident GPU buffers.
    pub(crate) fn step_adamw_resident(
        &self,
        dev: &Arc<dyn ComputeDevice>,
        adapters_host: &mut [TrainableLoraAdapter],
        moments_host: &mut LoraOptimizerMoments,
        grads: &[LoraAdapterGradients],
        sp: LoraStepParams,
    ) -> Result<f32, String> {
        if adapters_host.len() != self.adapters.len() || grads.len() != self.adapters.len() {
            return Err("resident GPU adapter count mismatch in step_adamw_resident".to_owned());
        }

        // Upload accumulated micro-batch gradients only if external callers modified `grads`
        // (e.g. MicroBatchAccumulator); for single-batch steps `ad.d_lora_{a,b}` already matches,
        // and writing the small gradient buffer keeps multi-microbatch accumulation exact without
        // touching resident `lora_a`, `lora_b`, or frozen base weights!
        let mut sum_sq = 0.0_f32;
        for (ad_gpu, gr) in self.adapters.iter().zip(grads) {
            ad_gpu
                .d_lora_a
                .buffer()
                .write_bytes(0, bytemuck::cast_slice(&gr.d_lora_a))
                .map_err(|e| e.to_string())?;
            ad_gpu
                .d_lora_b
                .buffer()
                .write_bytes(0, bytemuck::cast_slice(&gr.d_lora_b))
                .map_err(|e| e.to_string())?;
            sum_sq +=
                self.square_sum_on_gpu(dev, &ad_gpu.d_lora_a, &ad_gpu.sq_a, gr.d_lora_a.len())?;
            sum_sq +=
                self.square_sum_on_gpu(dev, &ad_gpu.d_lora_b, &ad_gpu.sq_b, gr.d_lora_b.len())?;
        }
        let gnorm = sum_sq.sqrt();
        let grad_scale = if sp.max_grad_norm > 0.0 && gnorm > sp.max_grad_norm {
            sp.max_grad_norm / (gnorm + MIN_CLIP_DENOM_EPS)
        } else {
            1.0
        };

        let c = sp.adamw;
        let all_mom = moments_host
            .m_a
            .iter_mut()
            .zip(&mut moments_host.v_a)
            .zip(moments_host.m_b.iter_mut().zip(&mut moments_host.v_b));

        for (((ad_gpu, ad_host), ((ma_h, va_h), (mb_h, vb_h))), step_slot) in self
            .adapters
            .iter()
            .zip(adapters_host.iter_mut())
            .zip(all_mom)
            .zip(&mut moments_host.adam_steps)
        {
            *step_slot = step_slot.saturating_add(1);
            let step_i32 =
                i32::try_from(*step_slot).map_err(|e| format!("AdamW step overflow: {e}"))?;
            let bc1 = 1.0_f32 - c.beta1.powi(step_i32);
            let bc2 = 1.0_f32 - c.beta2.powi(step_i32);
            let aux = [c.weight_decay, bc1, bc2, grad_scale];
            let aux_gpu = alloc_f32_slice(dev, &aux)?;

            self.run_adamw_tensor_in_place(
                dev,
                &ad_gpu.d_lora_a,
                &aux_gpu,
                (&ad_gpu.lora_a, &ad_gpu.m_a, &ad_gpu.v_a),
                ad_host.lora_a.len(),
                sp,
            )?;
            self.run_adamw_tensor_in_place(
                dev,
                &ad_gpu.d_lora_b,
                &aux_gpu,
                (&ad_gpu.lora_b, &ad_gpu.m_b, &ad_gpu.v_b),
                ad_host.lora_b.len(),
                sp,
            )?;

            // Sync updated master parameters & moments back to host mirrors for checkpoint/export parity.
            copy_prefix_from_gpu(&ad_gpu.lora_a, &mut ad_host.lora_a)?;
            copy_prefix_from_gpu(&ad_gpu.lora_b, &mut ad_host.lora_b)?;
            copy_prefix_from_gpu(&ad_gpu.m_a, ma_h)?;
            copy_prefix_from_gpu(&ad_gpu.v_a, va_h)?;
            copy_prefix_from_gpu(&ad_gpu.m_b, mb_h)?;
            copy_prefix_from_gpu(&ad_gpu.v_b, vb_h)?;
        }

        Ok(gnorm)
    }

    fn square_sum_on_gpu(
        &self,
        dev: &Arc<dyn ComputeDevice>,
        grad_gpu: &GpuTensor,
        sq_gpu: &GpuTensor,
        len: usize,
    ) -> Result<f32, String> {
        if len == 0 {
            return Ok(0.0);
        }
        let n_u32 = u32::try_from(len).map_err(|e| e.to_string())?;
        let push = Wave1BackwardParams {
            dim0: n_u32,
            dim1: 0,
            dim2: 0,
            flags: ADAMW_MODE_SQUARE,
            scalar0: 0.0,
            scalar1: 0.0,
            scalar2: 0.0,
            scalar3: 0.0,
        };
        dispatch_kernel_sync(
            dev.as_ref(),
            self.adamw_norm_kernel.as_ref(),
            Dispatch::linear(n_u32.div_ceil(BACKWARD_WAVE1_WORKGROUP_SIZE)),
            &[
                grad_gpu,
                &self.pad_float_buf,
                &self.pad_float_buf,
                &self.pad_word_buf,
                sq_gpu,
                &self.pad_float_buf,
                &self.pad_float_buf,
            ],
            &push,
        )
        .map_err(|e| e.to_string())?;
        let vals = sq_gpu.read_f32().map_err(|e| e.to_string())?;
        Ok(vals.iter().take(len).copied().sum())
    }

    fn run_adamw_tensor_in_place(
        &self,
        dev: &Arc<dyn ComputeDevice>,
        grad_gpu: &GpuTensor,
        aux_gpu: &GpuTensor,
        (param_gpu, m_gpu, v_gpu): (&GpuTensor, &GpuTensor, &GpuTensor),
        len: usize,
        sp: LoraStepParams,
    ) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let n_u32 = u32::try_from(len).map_err(|e| e.to_string())?;
        let push = Wave1BackwardParams {
            dim0: n_u32,
            dim1: 0,
            dim2: 0,
            flags: ADAMW_MODE_STEP,
            scalar0: sp.lr,
            scalar1: sp.adamw.beta1,
            scalar2: sp.adamw.beta2,
            scalar3: sp.adamw.eps,
        };
        dispatch_kernel_sync(
            dev.as_ref(),
            self.adamw_norm_kernel.as_ref(),
            Dispatch::linear(n_u32.div_ceil(BACKWARD_WAVE1_WORKGROUP_SIZE)),
            &[
                grad_gpu,
                aux_gpu,
                &self.pad_float_buf,
                &self.pad_word_buf,
                param_gpu,
                m_gpu,
                v_gpu,
            ],
            &push,
        )
        .map_err(|e| e.to_string())
    }
}

fn copy_prefix_from_gpu(src_gpu: &GpuTensor, dst: &mut [f32]) -> Result<(), String> {
    let vals = src_gpu.read_f32().map_err(|e| e.to_string())?;
    let prefix = vals
        .get(..dst.len())
        .ok_or_else(|| "GPU readback shorter than destination slice".to_owned())?;
    dst.copy_from_slice(prefix);
    Ok(())
}
