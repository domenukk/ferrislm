//! GPU compute acceleration for [`AudioConv1dLayer`], [`AudioTransformerLayer`], and
//! [`AudioEncoderProjector`] (`L172.D.1`, `L180.E`).
//!
//! Caches persistent device weight and temporal selector buffers per `(Weak<dyn ComputeDevice>, digest)`
//! and records multi-head self-attention, Conformer depthwise `Conv1d`, `GELU` FFN, and acoustic
//! stem/projector stages onto a single command recorder without intermediate host stalls.

use std::sync::Arc;

use flm_common::{Error, Result as CoreResult, Shape};
use flm_ops::{
    kernels::{GemmF32Spec, GemmLayout},
    registry::KernelRegistry,
    tensor::GpuTensor,
};
use gpu_compute::{ComputeDevice, Stage, recorder::CommandRecorder};

use super::{
    AUDIO_POS_ENC_SCALE, AUDIO_POS_ENC_THETA, AudioConv1dLayer, AudioEncoderProjector, AudioError,
    AudioTransformerLayer, usize_to_f32,
};
use crate::modules::vision_transformer::{
    device_cache::{
        CachedDeviceTensor, WeakDeviceWeightCache, WeightDigestBuilder, record_audio_submission,
    },
    extract_matrix_cols,
    gpu::{
        get_or_compile_row_softmax, is_cpu_device, record_compute_barrier,
        record_elementwise_unary, record_gemm_step, record_gemm_step_no_barrier,
        record_row_softmax_no_barrier, record_tensor_copy, submit_and_wait_recorder,
    },
    pad_or_slice_f32,
    tower_gpu::get_or_upload_ones,
};

const AUDIO_CONV_W_TAG: u64 = 0x4155_445F_4356_5731;
const AUDIO_CONV_SEL_TAG: u64 = 0x4155_445F_4356_5331;
const AUDIO_LAYER_W_TAG: u64 = 0x4155_445F_4C59_5731;
const AUDIO_LAYER_SINGLE_TAG: u64 = 0x4155_445F_4C53_5731;
const AUDIO_POS_BIAS_TAG: u64 = 0x4155_445F_504F_5331;
const AUDIO_DW_SEL_TAG: u64 = 0x4155_445F_4457_5331;
const AUDIO_PROJ_W_TAG: u64 = 0x4155_445F_5052_5731;

pub(super) fn to_audio_err(err: &Error) -> AudioError {
    tracing::warn!(error = %err, "AudioEncoder GPU execution failed");
    AudioError::Compute(err.to_string())
}

#[derive(Debug)]
struct AudioConv1dDeviceWeights {
    bias: CachedDeviceTensor,
    taps: Vec<CachedDeviceTensor>,
}

#[derive(Debug)]
struct AudioHeadDeviceWeights {
    q: CachedDeviceTensor,
    k: CachedDeviceTensor,
    v: CachedDeviceTensor,
    o: CachedDeviceTensor,
}

#[derive(Debug)]
struct AudioMultiHeadDeviceWeights {
    heads: Vec<AudioHeadDeviceWeights>,
    ffn_w: CachedDeviceTensor,
    dw_diags: Vec<CachedDeviceTensor>,
}

#[derive(Debug)]
struct AudioSingleProjDeviceWeights {
    attn_w: CachedDeviceTensor,
    ffn_w: CachedDeviceTensor,
}

#[derive(Debug)]
struct AudioProjectorDeviceWeights {
    bias: Option<CachedDeviceTensor>,
    taps: Vec<CachedDeviceTensor>,
}

#[derive(Debug)]
struct AudioMultiHeadScratch {
    biased: CachedDeviceTensor,
    gelu_h: CachedDeviceTensor,
    q_heads: Vec<CachedDeviceTensor>,
    k_heads: Vec<CachedDeviceTensor>,
    v_heads: Vec<CachedDeviceTensor>,
    scores_heads: Vec<CachedDeviceTensor>,
    probs_heads: Vec<CachedDeviceTensor>,
    ctx_heads: Vec<CachedDeviceTensor>,
}

static CONV_WEIGHT_CACHE: WeakDeviceWeightCache<AudioConv1dDeviceWeights> =
    WeakDeviceWeightCache::new();
static CONV_SEL_CACHE: WeakDeviceWeightCache<Box<[CachedDeviceTensor]>> =
    WeakDeviceWeightCache::new_untracked();
static MH_WEIGHT_CACHE: WeakDeviceWeightCache<AudioMultiHeadDeviceWeights> =
    WeakDeviceWeightCache::new();
static MH_SCRATCH_CACHE: WeakDeviceWeightCache<AudioMultiHeadScratch> =
    WeakDeviceWeightCache::new_untracked();
static SP_WEIGHT_CACHE: WeakDeviceWeightCache<AudioSingleProjDeviceWeights> =
    WeakDeviceWeightCache::new();
static POS_BIAS_CACHE: WeakDeviceWeightCache<CachedDeviceTensor> =
    WeakDeviceWeightCache::new_untracked();
static DW_SEL_CACHE: WeakDeviceWeightCache<Box<[CachedDeviceTensor]>> =
    WeakDeviceWeightCache::new_untracked();
static PROJ_WEIGHT_CACHE: WeakDeviceWeightCache<AudioProjectorDeviceWeights> =
    WeakDeviceWeightCache::new();

pub(crate) fn prune_audio_weight_caches() -> usize {
    CONV_SEL_CACHE.prune();
    MH_SCRATCH_CACHE.prune();
    POS_BIAS_CACHE.prune();
    DW_SEL_CACHE.prune();
    CONV_WEIGHT_CACHE.prune_and_count()
        + MH_WEIGHT_CACHE.prune_and_count()
        + SP_WEIGHT_CACHE.prune_and_count()
        + PROJ_WEIGHT_CACHE.prune_and_count()
}

fn build_conv1d_selector(
    out_frames: usize,
    num_frames: usize,
    stride: usize,
    padding: usize,
    k: usize,
) -> Result<Vec<f32>, AudioError> {
    let mut sel = vec![0.0_f32; out_frames * num_frames];
    for t_out in 0..out_frames {
        let padded_t = t_out * stride + k;
        if padded_t >= padding && padded_t < padding + num_frames {
            let src_t = padded_t - padding;
            *sel.get_mut(t_out * num_frames + src_t)
                .ok_or(AudioError::BufferOutOfBounds)? = 1.0;
        }
    }
    Ok(sel)
}

fn extract_conv1d_tap_weights(
    weights: &[f32],
    out_channels: usize,
    in_channels: usize,
    kernel_size: usize,
    k: usize,
) -> Result<Vec<f32>, AudioError> {
    let mut tap = vec![0.0_f32; out_channels * in_channels];
    for oc in 0..out_channels {
        let w_oc_base = oc * in_channels * kernel_size;
        for ic in 0..in_channels {
            let w_val = *weights
                .get(w_oc_base + ic * kernel_size + k)
                .ok_or(AudioError::BufferOutOfBounds)?;
            *tap.get_mut(oc * in_channels + ic)
                .ok_or(AudioError::BufferOutOfBounds)? = w_val;
        }
    }
    Ok(tap)
}

fn build_sinusoidal_pos_bias(num_frames: usize, d_model: usize) -> Result<Vec<f32>, AudioError> {
    let d_model_f = usize_to_f32(d_model)?.max(1.0);
    let mut pos = vec![0.0_f32; num_frames * d_model];
    for t in 0..num_frames {
        let t_f = usize_to_f32(t)?;
        for c in 0..d_model {
            let enc = (t_f / AUDIO_POS_ENC_THETA.powf(usize_to_f32(c)? / d_model_f)).sin()
                * AUDIO_POS_ENC_SCALE;
            *pos.get_mut(t * d_model + c)
                .ok_or(AudioError::BufferOutOfBounds)? = enc;
        }
    }
    Ok(pos)
}

fn get_or_upload_conv_selectors(
    dev: &Arc<dyn ComputeDevice>,
    (out_frames, num_frames, stride, padding, kernel_size): (usize, usize, usize, usize, usize),
) -> CoreResult<Arc<Box<[CachedDeviceTensor]>>> {
    let mut d = WeightDigestBuilder::new(AUDIO_CONV_SEL_TAG);
    d.push_usize(out_frames);
    d.push_usize(num_frames);
    d.push_usize(stride);
    d.push_usize(padding);
    d.push_usize(kernel_size);
    let cache = &CONV_SEL_CACHE;
    cache.get_or_try_insert_with(dev, d.finish(), || {
        let mut selector_mats = Vec::with_capacity(kernel_size);
        for k in 0..kernel_size {
            let sel = build_conv1d_selector(out_frames, num_frames, stride, padding, k)
                .map_err(|e| Error::InvalidShape(e.to_string()))?;
            selector_mats.push(CachedDeviceTensor::upload_f32_uncounted(
                dev,
                Shape::from([out_frames.max(1), num_frames.max(1)]),
                &sel,
            )?);
        }
        Ok(selector_mats.into_boxed_slice())
    })
}

impl AudioConv1dLayer {
    fn get_or_upload_weights(
        &self,
        dev: &Arc<dyn ComputeDevice>,
    ) -> Result<Arc<AudioConv1dDeviceWeights>, AudioError> {
        let mut d = WeightDigestBuilder::new(AUDIO_CONV_W_TAG);
        d.push_usize(self.in_channels);
        d.push_usize(self.out_channels);
        d.push_usize(self.kernel_size);
        d.push_f32_slice(&self.weights);
        d.push_f32_slice(&self.bias);
        let cache = &CONV_WEIGHT_CACHE;
        cache
            .get_or_try_insert_with(dev, d.finish(), || {
                let bias_vec = pad_or_slice_f32(&self.bias, self.out_channels, 0.0);
                let bias = CachedDeviceTensor::upload_f32(
                    dev,
                    Shape::from([1, self.out_channels]),
                    &bias_vec,
                    true,
                )?;
                let mut taps = Vec::with_capacity(self.kernel_size);
                for k in 0..self.kernel_size {
                    let tap_w = extract_conv1d_tap_weights(
                        &self.weights,
                        self.out_channels,
                        self.in_channels,
                        self.kernel_size,
                        k,
                    )
                    .map_err(|e| Error::InvalidShape(e.to_string()))?;
                    taps.push(CachedDeviceTensor::upload_f32(
                        dev,
                        Shape::from([self.out_channels, self.in_channels]),
                        &tap_w,
                        true,
                    )?);
                }
                Ok(AudioConv1dDeviceWeights { bias, taps })
            })
            .map_err(|e| to_audio_err(&e))
    }

    /// Applies 1D convolution followed by GELU activation on GPU (`L172.D.1`, `L180.E`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if dimensions mismatch or GPU dispatch fails.
    pub fn forward_gpu(
        &self,
        registry: &KernelRegistry,
        input: &[f32],
        num_frames: usize,
    ) -> Result<(Vec<f32>, usize), AudioError> {
        let out_frames = self.validate_conv1d_shapes(input.len(), num_frames)?;
        if num_frames == 0 || out_frames == 0 {
            return Ok((Vec::new(), out_frames));
        }
        let dev = &registry.device;
        let in_gpu = GpuTensor::from_f32(
            Arc::clone(dev),
            Shape::from([num_frames, self.in_channels]),
            input,
        )
        .map_err(|e| to_audio_err(&e))?;
        let out_gpu = self.forward_tensor_gpu(registry, &in_gpu, num_frames, out_frames)?;
        let out_vec = out_gpu.read_f32().map_err(|e| to_audio_err(&e))?;
        Ok((out_vec, out_frames))
    }

    pub(crate) fn validate_conv1d_shapes(
        &self,
        input_len: usize,
        num_frames: usize,
    ) -> Result<usize, AudioError> {
        if [
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
        ]
        .contains(&0)
        {
            return Err(AudioError::InvalidParameter);
        }
        if input_len != num_frames * self.in_channels {
            return Err(AudioError::DimensionMismatch {
                expected: num_frames * self.in_channels,
                got: input_len,
            });
        }
        let padded_len = num_frames + 2 * self.padding;
        if padded_len < self.kernel_size {
            return Err(AudioError::InvalidFrameCount);
        }
        if self.weights.len() < self.out_channels * self.in_channels * self.kernel_size {
            return Err(AudioError::BufferOutOfBounds);
        }
        Ok((padded_len - self.kernel_size).div_euclid(self.stride) + 1)
    }

    pub(crate) fn forward_tensor_gpu(
        &self,
        registry: &KernelRegistry,
        in_gpu: &GpuTensor,
        num_frames: usize,
        out_frames: usize,
    ) -> Result<GpuTensor, AudioError> {
        let dev = &registry.device;
        let out_gpu = GpuTensor::alloc_f32(
            Arc::clone(dev),
            Shape::from([out_frames, self.out_channels]),
        )
        .map_err(|e| to_audio_err(&e))?;
        let mut keep = Vec::new();
        let mut rec = dev
            .recorder()
            .map_err(|e| to_audio_err(&Error::Compute(e.to_string())))?;
        self.record_into_gpu(
            rec.as_mut(),
            registry,
            in_gpu,
            &out_gpu,
            (num_frames, out_frames),
            &mut keep,
        )?;
        submit_and_wait_recorder(rec).map_err(|e| to_audio_err(&e))?;
        record_audio_submission(1);
        drop(keep);
        Ok(out_gpu)
    }

    pub(crate) fn record_into_gpu(
        &self,
        rec: &mut dyn CommandRecorder,
        registry: &KernelRegistry,
        in_gpu: &GpuTensor,
        out_gpu: &GpuTensor,
        (num_frames, out_frames): (usize, usize),
        keep_alive: &mut Vec<GpuTensor>,
    ) -> Result<(), AudioError> {
        let dev = &registry.device;
        let cw = self.get_or_upload_weights(dev)?;
        let selector_mats = get_or_upload_conv_selectors(
            dev,
            (
                out_frames,
                num_frames,
                self.stride,
                self.padding,
                self.kernel_size,
            ),
        )
        .map_err(|e| to_audio_err(&e))?;
        let ones_gpu = get_or_upload_ones(dev, out_frames).map_err(|e| to_audio_err(&e))?;
        let bias_gpu = cw.bias.to_gpu_tensor(dev);
        let acc_gpu = GpuTensor::alloc_f32(
            Arc::clone(dev),
            Shape::from([out_frames, self.out_channels]),
        )
        .map_err(|e| to_audio_err(&e))?;
        let shifted_gpu =
            GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([out_frames, self.in_channels]))
                .map_err(|e| to_audio_err(&e))?;

        record_gemm_step(
            rec,
            registry,
            &ones_gpu,
            &bias_gpu,
            &acc_gpu,
            GemmF32Spec::new(out_frames, self.out_channels, 1, GemmLayout::NN),
        )
        .map_err(|e| to_audio_err(&e))?;

        for (sel_c, tap_c) in selector_mats.iter().zip(cw.taps.iter()) {
            let sel_gpu = sel_c.to_gpu_tensor(dev);
            let tap_gpu = tap_c.to_gpu_tensor(dev);
            record_gemm_step(
                rec,
                registry,
                &sel_gpu,
                in_gpu,
                &shifted_gpu,
                GemmF32Spec::new(out_frames, self.in_channels, num_frames, GemmLayout::NN),
            )
            .map_err(|e| to_audio_err(&e))?;
            record_gemm_step(
                rec,
                registry,
                &shifted_gpu,
                &tap_gpu,
                &acc_gpu,
                GemmF32Spec::new(
                    out_frames,
                    self.out_channels,
                    self.in_channels,
                    GemmLayout::NT,
                )
                .with_alpha_beta(1.0, 1.0),
            )
            .map_err(|e| to_audio_err(&e))?;
            keep_alive.extend([sel_gpu, tap_gpu]);
        }

        record_elementwise_unary(rec, registry.gelu_tanh.as_ref(), &acc_gpu, out_gpu, 1.0)
            .map_err(|e| to_audio_err(&e))?;
        keep_alive.extend([ones_gpu, bias_gpu, acc_gpu, shifted_gpu]);
        Ok(())
    }
}

impl AudioTransformerLayer {
    fn get_or_upload_mh_weights(
        &self,
        dev: &Arc<dyn ComputeDevice>,
        (k_w, v_w, o_w): (&[f32], &[f32], &[f32]),
    ) -> CoreResult<Arc<AudioMultiHeadDeviceWeights>> {
        let heads_count = self.num_heads.max(1);
        let head_dim = self.d_model.div_euclid(heads_count).max(1);
        let mut d = WeightDigestBuilder::new(AUDIO_LAYER_W_TAG);
        d.push_usize(self.d_model);
        d.push_usize(heads_count);
        d.push_f32_slice(&self.attn_weights);
        d.push_f32_slice(k_w);
        d.push_f32_slice(v_w);
        d.push_f32_slice(o_w);
        d.push_f32_slice(&self.ffn_weights);
        d.push_opt_f32_slice(self.conformer_depthwise_conv.as_deref());
        let cache = &MH_WEIGHT_CACHE;
        cache.get_or_try_insert_with(dev, d.finish(), || {
            let proj_shape = Shape::from([head_dim, self.d_model]);
            let o_shape = Shape::from([self.d_model, head_dim]);
            let w_len = head_dim * self.d_model;
            let mut heads = Vec::with_capacity(heads_count);
            for h in 0..heads_count {
                let h_off = h * head_dim;
                let w_off = h_off * self.d_model;
                let q_sub =
                    pad_or_slice_f32(self.attn_weights.get(w_off..).unwrap_or(&[]), w_len, 0.0);
                let k_sub = pad_or_slice_f32(k_w.get(w_off..).unwrap_or(&[]), w_len, 0.0);
                let v_sub = pad_or_slice_f32(v_w.get(w_off..).unwrap_or(&[]), w_len, 0.0);
                let o_cols = extract_matrix_cols(o_w, self.d_model, self.d_model, h_off, head_dim)?;
                heads.push(AudioHeadDeviceWeights {
                    q: CachedDeviceTensor::upload_f32(dev, proj_shape, &q_sub, true)?,
                    k: CachedDeviceTensor::upload_f32(dev, proj_shape, &k_sub, true)?,
                    v: CachedDeviceTensor::upload_f32(dev, proj_shape, &v_sub, true)?,
                    o: CachedDeviceTensor::upload_f32(dev, o_shape, &o_cols, true)?,
                });
            }
            let ffn_vec = pad_or_slice_f32(&self.ffn_weights, self.d_model * self.d_model, 0.0);
            let ffn_w = CachedDeviceTensor::upload_f32(
                dev,
                Shape::from([self.d_model, self.d_model]),
                &ffn_vec,
                true,
            )?;
            let mut dw_diags = Vec::new();
            if let Some(ref dw_conv) = self.conformer_depthwise_conv {
                let k_len = dw_conv.len().div_euclid(self.d_model.max(1)).max(1);
                for ki in 0..k_len {
                    let mut diag_w = vec![0.0_f32; self.d_model * self.d_model];
                    for c in 0..self.d_model {
                        let w_val = dw_conv.get(c * k_len + ki).copied().unwrap_or(0.0);
                        *diag_w.get_mut(c * self.d_model + c).ok_or_else(|| {
                            Error::InvalidShape("conformer diag_w index OOB".to_owned())
                        })? = w_val;
                    }
                    dw_diags.push(CachedDeviceTensor::upload_f32(
                        dev,
                        Shape::from([self.d_model, self.d_model]),
                        &diag_w,
                        true,
                    )?);
                }
            }
            Ok(AudioMultiHeadDeviceWeights {
                heads,
                ffn_w,
                dw_diags,
            })
        })
    }

    fn get_or_alloc_mh_scratch(
        &self,
        dev: &Arc<dyn ComputeDevice>,
        num_frames: usize,
    ) -> CoreResult<Arc<AudioMultiHeadScratch>> {
        let heads = self.num_heads.max(1);
        let head_dim = self.d_model.div_euclid(heads).max(1);
        let mut d = WeightDigestBuilder::new(AUDIO_LAYER_W_TAG ^ 0x3344);
        d.push_usize(num_frames);
        d.push_usize(self.d_model);
        d.push_usize(heads);
        let cache = &MH_SCRATCH_CACHE;
        cache.get_or_try_insert_with(dev, d.finish(), || {
            let alloc = |r: usize, c: usize| -> CoreResult<CachedDeviceTensor> {
                CachedDeviceTensor::upload_f32_uncounted(
                    dev,
                    Shape::from([r.max(1), c.max(1)]),
                    &vec![0.0_f32; r.max(1) * c.max(1)],
                )
            };
            let mut q_heads = Vec::with_capacity(heads);
            let mut k_heads = Vec::with_capacity(heads);
            let mut v_heads = Vec::with_capacity(heads);
            let mut scores_heads = Vec::with_capacity(heads);
            let mut probs_heads = Vec::with_capacity(heads);
            let mut ctx_heads = Vec::with_capacity(heads);
            for _ in 0..heads {
                q_heads.push(alloc(num_frames, head_dim)?);
                k_heads.push(alloc(num_frames, head_dim)?);
                v_heads.push(alloc(num_frames, head_dim)?);
                scores_heads.push(alloc(num_frames, num_frames)?);
                probs_heads.push(alloc(num_frames, num_frames)?);
                ctx_heads.push(alloc(num_frames, head_dim)?);
            }
            Ok(AudioMultiHeadScratch {
                biased: alloc(num_frames, self.d_model)?,
                gelu_h: alloc(num_frames, self.d_model)?,
                q_heads,
                k_heads,
                v_heads,
                scores_heads,
                probs_heads,
                ctx_heads,
            })
        })
    }

    /// Runs multi-head self-attention + optional Conformer depthwise `Conv1d` + GELU FFN on GPU (`L172.D.1`, `L180.E`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if dimensions mismatch or GPU dispatch fails.
    pub fn forward_gpu(
        &self,
        registry: &KernelRegistry,
        hidden: &[f32],
        num_frames: usize,
    ) -> Result<Vec<f32>, AudioError> {
        if hidden.len() != num_frames * self.d_model {
            return Err(AudioError::DimensionMismatch {
                expected: num_frames * self.d_model,
                got: hidden.len(),
            });
        }
        if num_frames == 0 || self.d_model == 0 {
            return Ok(Vec::new());
        }
        let dev = &registry.device;
        let h_gpu = GpuTensor::from_f32(
            Arc::clone(dev),
            Shape::from([num_frames, self.d_model]),
            hidden,
        )
        .map_err(|e| to_audio_err(&e))?;
        let out_gpu = self.forward_tensor_gpu(registry, &h_gpu, num_frames)?;
        out_gpu.read_f32().map_err(|e| to_audio_err(&e))
    }

    /// Evaluates one [`AudioTransformerLayer`] on GPU in a single command submission (`L180.E`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if shapes mismatch or GPU recording/submission fails.
    pub fn forward_tensor_gpu(
        &self,
        registry: &KernelRegistry,
        h_gpu: &GpuTensor,
        num_frames: usize,
    ) -> Result<GpuTensor, AudioError> {
        let dev = &registry.device;
        let out_gpu =
            GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_frames, self.d_model]))
                .map_err(|e| to_audio_err(&e))?;
        let mut keep = Vec::new();
        let mut rec = dev
            .recorder()
            .map_err(|e| to_audio_err(&Error::Compute(e.to_string())))?;
        self.record_into_gpu(
            rec.as_mut(),
            registry,
            h_gpu,
            &out_gpu,
            num_frames,
            &mut keep,
        )?;
        submit_and_wait_recorder(rec).map_err(|e| to_audio_err(&e))?;
        record_audio_submission(1);
        drop(keep);
        Ok(out_gpu)
    }

    pub(crate) fn record_into_gpu(
        &self,
        rec: &mut dyn CommandRecorder,
        registry: &KernelRegistry,
        h_gpu: &GpuTensor,
        out_gpu: &GpuTensor,
        num_frames: usize,
        keep_alive: &mut Vec<GpuTensor>,
    ) -> Result<(), AudioError> {
        if let (Some(k_w), Some(v_w), Some(o_w)) = (&self.k_proj, &self.v_proj, &self.o_proj) {
            return self
                .record_multihead_into_gpu(
                    rec,
                    registry,
                    (h_gpu, out_gpu),
                    (k_w, v_w, o_w),
                    num_frames,
                    keep_alive,
                )
                .map_err(|e| to_audio_err(&e));
        }
        self.record_single_proj_into_gpu(rec, registry, h_gpu, out_gpu, num_frames, keep_alive)
    }

    fn record_single_proj_into_gpu(
        &self,
        rec: &mut dyn CommandRecorder,
        registry: &KernelRegistry,
        h_gpu: &GpuTensor,
        out_gpu: &GpuTensor,
        num_frames: usize,
        keep_alive: &mut Vec<GpuTensor>,
    ) -> Result<(), AudioError> {
        let sq = self.d_model * self.d_model;
        let attn_slice = self
            .attn_weights
            .get(..sq)
            .ok_or(AudioError::BufferOutOfBounds)?;
        let ffn_slice = self
            .ffn_weights
            .get(..sq)
            .ok_or(AudioError::BufferOutOfBounds)?;
        let dev = &registry.device;
        let mut d = WeightDigestBuilder::new(AUDIO_LAYER_SINGLE_TAG);
        d.push_usize(self.d_model);
        d.push_f32_slice(attn_slice);
        d.push_f32_slice(ffn_slice);
        let cache = &SP_WEIGHT_CACHE;
        let spw = cache
            .get_or_try_insert_with(dev, d.finish(), || {
                Ok(AudioSingleProjDeviceWeights {
                    attn_w: CachedDeviceTensor::upload_f32(
                        dev,
                        Shape::from([self.d_model, self.d_model]),
                        attn_slice,
                        true,
                    )?,
                    ffn_w: CachedDeviceTensor::upload_f32(
                        dev,
                        Shape::from([self.d_model, self.d_model]),
                        ffn_slice,
                        true,
                    )?,
                })
            })
            .map_err(|e| to_audio_err(&e))?;

        let attn_w = spw.attn_w.to_gpu_tensor(dev);
        let ffn_w = spw.ffn_w.to_gpu_tensor(dev);
        let gelu_gpu =
            GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_frames, self.d_model]))
                .map_err(|e| to_audio_err(&e))?;

        record_tensor_copy(rec, h_gpu, out_gpu).map_err(|e| to_audio_err(&e))?;
        let spec = GemmF32Spec::new(num_frames, self.d_model, self.d_model, GemmLayout::NT)
            .with_alpha_beta(1.0, 1.0);
        record_gemm_step(rec, registry, h_gpu, &attn_w, out_gpu, spec)
            .map_err(|e| to_audio_err(&e))?;
        record_elementwise_unary(rec, registry.gelu_tanh.as_ref(), h_gpu, &gelu_gpu, 1.0)
            .map_err(|e| to_audio_err(&e))?;
        record_gemm_step(rec, registry, &gelu_gpu, &ffn_w, out_gpu, spec)
            .map_err(|e| to_audio_err(&e))?;
        keep_alive.extend([attn_w, ffn_w, gelu_gpu]);
        Ok(())
    }

    fn record_multihead_into_gpu(
        &self,
        rec: &mut dyn CommandRecorder,
        registry: &KernelRegistry,
        (h_gpu, out_gpu): (&GpuTensor, &GpuTensor),
        (k_w, v_w, o_w): (&[f32], &[f32], &[f32]),
        num_frames: usize,
        keep_alive: &mut Vec<GpuTensor>,
    ) -> CoreResult<()> {
        let dev = &registry.device;
        let is_cpu = is_cpu_device(dev);
        let heads = self.num_heads.max(1);
        let head_dim = self.d_model.div_euclid(heads).max(1);
        let scale = 1.0_f32
            / usize_to_f32(head_dim)
                .map_err(|e| Error::InvalidShape(e.to_string()))?
                .sqrt();

        let mhw = self.get_or_upload_mh_weights(dev, (k_w, v_w, o_w))?;
        let sc = self.get_or_alloc_mh_scratch(dev, num_frames)?;
        let softmax_k = if is_cpu {
            None
        } else {
            Some(get_or_compile_row_softmax(dev)?)
        };

        let mut pd = WeightDigestBuilder::new(AUDIO_POS_BIAS_TAG);
        pd.push_usize(num_frames);
        pd.push_usize(self.d_model);
        let pos_cache = &POS_BIAS_CACHE;
        let pos_c = pos_cache.get_or_try_insert_with(dev, pd.finish(), || {
            let pos_vec = build_sinusoidal_pos_bias(num_frames, self.d_model)
                .map_err(|e| Error::InvalidShape(e.to_string()))?;
            CachedDeviceTensor::upload_f32_uncounted(
                dev,
                Shape::from([num_frames, self.d_model]),
                &pos_vec,
            )
        })?;

        let pos_gpu = pos_c.to_gpu_tensor(dev);
        let biased_gpu = sc.biased.to_gpu_tensor(dev);
        record_tensor_copy(rec, h_gpu, out_gpu)?;
        record_tensor_copy(rec, &pos_gpu, &biased_gpu)?;
        record_elementwise_unary(rec, registry.add.as_ref(), h_gpu, &biased_gpu, 1.0)?;

        let proj_spec = GemmF32Spec::new(num_frames, head_dim, self.d_model, GemmLayout::NT);
        let mut q_ts = Vec::with_capacity(heads);
        let mut k_ts = Vec::with_capacity(heads);
        let mut v_ts = Vec::with_capacity(heads);
        let mut s_ts = Vec::with_capacity(heads);
        let mut p_ts = Vec::with_capacity(heads);
        let mut c_ts = Vec::with_capacity(heads);
        let mut o_ws = Vec::with_capacity(heads);

        for h in 0..heads {
            let hw = mhw
                .heads
                .get(h)
                .ok_or_else(|| Error::InvalidShape("Audio head weights OOB".to_owned()))?;
            let q_h = sc
                .q_heads
                .get(h)
                .ok_or_else(|| Error::InvalidShape("Audio q_heads OOB".to_owned()))?
                .to_gpu_tensor(dev);
            let k_h = sc
                .k_heads
                .get(h)
                .ok_or_else(|| Error::InvalidShape("Audio k_heads OOB".to_owned()))?
                .to_gpu_tensor(dev);
            let v_h = sc
                .v_heads
                .get(h)
                .ok_or_else(|| Error::InvalidShape("Audio v_heads OOB".to_owned()))?
                .to_gpu_tensor(dev);
            let s_h = sc
                .scores_heads
                .get(h)
                .ok_or_else(|| Error::InvalidShape("Audio scores_heads OOB".to_owned()))?
                .to_gpu_tensor(dev);
            let p_h = sc
                .probs_heads
                .get(h)
                .ok_or_else(|| Error::InvalidShape("Audio probs_heads OOB".to_owned()))?
                .to_gpu_tensor(dev);
            let c_h = sc
                .ctx_heads
                .get(h)
                .ok_or_else(|| Error::InvalidShape("Audio ctx_heads OOB".to_owned()))?
                .to_gpu_tensor(dev);

            let qw = hw.q.to_gpu_tensor(dev);
            let kw = hw.k.to_gpu_tensor(dev);
            let vw = hw.v.to_gpu_tensor(dev);
            record_gemm_step_no_barrier(rec, registry, &biased_gpu, &qw, &q_h, proj_spec)?;
            record_gemm_step_no_barrier(rec, registry, &biased_gpu, &kw, &k_h, proj_spec)?;
            record_gemm_step_no_barrier(rec, registry, &biased_gpu, &vw, &v_h, proj_spec)?;
            keep_alive.extend([qw, kw, vw]);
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

        let score_spec = GemmF32Spec::new(num_frames, num_frames, head_dim, GemmLayout::NT)
            .with_alpha_beta(scale, 0.0);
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
                num_frames,
                num_frames,
            )?;
        }
        if !is_cpu {
            record_compute_barrier(rec)?;
        }

        let ctx_spec = GemmF32Spec::new(num_frames, head_dim, num_frames, GemmLayout::NN);
        for ((p_h, v_h), c_h) in p_ts.iter().zip(v_ts.iter()).zip(c_ts.iter()) {
            record_gemm_step_no_barrier(rec, registry, p_h, v_h, c_h, ctx_spec)?;
        }
        if !is_cpu {
            record_compute_barrier(rec)?;
        }

        let out_spec = GemmF32Spec::new(num_frames, self.d_model, head_dim, GemmLayout::NT)
            .with_alpha_beta(1.0, 1.0);
        for (c_h, ow) in c_ts.iter().zip(o_ws.iter()) {
            record_gemm_step(rec, registry, c_h, ow, out_gpu, out_spec)?;
        }

        if !mhw.dw_diags.is_empty() {
            self.record_conformer_dw_conv_into(
                rec,
                registry,
                (h_gpu, out_gpu),
                &mhw.dw_diags,
                num_frames,
                keep_alive,
            )?;
        }

        let ffn_gpu = mhw.ffn_w.to_gpu_tensor(dev);
        let gelu_h_gpu = sc.gelu_h.to_gpu_tensor(dev);
        record_elementwise_unary(rec, registry.gelu_tanh.as_ref(), h_gpu, &gelu_h_gpu, 1.0)?;
        record_gemm_step(
            rec,
            registry,
            &gelu_h_gpu,
            &ffn_gpu,
            out_gpu,
            GemmF32Spec::new(num_frames, self.d_model, self.d_model, GemmLayout::NT)
                .with_alpha_beta(1.0, 1.0),
        )?;

        keep_alive.extend([pos_gpu, biased_gpu, ffn_gpu, gelu_h_gpu]);
        keep_alive.extend(q_ts);
        keep_alive.extend(k_ts);
        keep_alive.extend(v_ts);
        keep_alive.extend(s_ts);
        keep_alive.extend(p_ts);
        keep_alive.extend(c_ts);
        keep_alive.extend(o_ws);
        Ok(())
    }

    fn record_conformer_dw_conv_into(
        &self,
        rec: &mut dyn CommandRecorder,
        registry: &KernelRegistry,
        (h_gpu, out_gpu): (&GpuTensor, &GpuTensor),
        dw_diags: &[CachedDeviceTensor],
        num_frames: usize,
        keep_alive: &mut Vec<GpuTensor>,
    ) -> CoreResult<()> {
        let dev = &registry.device;
        let k_len = dw_diags.len();
        let half_k = k_len.div_euclid(2);
        let mut sd = WeightDigestBuilder::new(AUDIO_DW_SEL_TAG);
        sd.push_usize(num_frames);
        sd.push_usize(k_len);
        let sel_cache = &DW_SEL_CACHE;
        let selector_mats = sel_cache.get_or_try_insert_with(dev, sd.finish(), || {
            let mut list = Vec::with_capacity(k_len);
            for ki in 0..k_len {
                let mut sel = vec![0.0_f32; num_frames * num_frames];
                for t in 0..num_frames {
                    let src_t = (t + ki)
                        .saturating_sub(half_k)
                        .min(num_frames.saturating_sub(1));
                    *sel.get_mut(t * num_frames + src_t).ok_or_else(|| {
                        Error::InvalidShape("conformer selector index out of bounds".to_owned())
                    })? = 1.0;
                }
                list.push(CachedDeviceTensor::upload_f32_uncounted(
                    dev,
                    Shape::from([num_frames, num_frames]),
                    &sel,
                )?);
            }
            Ok(list.into_boxed_slice())
        })?;

        let frame_shape = Shape::from([num_frames, self.d_model]);
        let conv_acc = GpuTensor::alloc_f32(Arc::clone(dev), frame_shape)?;
        let shifted = GpuTensor::alloc_f32(Arc::clone(dev), frame_shape)?;
        let conv_gelu = GpuTensor::alloc_f32(Arc::clone(dev), frame_shape)?;

        for (ki, (sel_c, diag_c)) in selector_mats.iter().zip(dw_diags.iter()).enumerate() {
            let sel_gpu = sel_c.to_gpu_tensor(dev);
            let diag_gpu = diag_c.to_gpu_tensor(dev);
            let beta = if ki == 0 { 0.0_f32 } else { 1.0_f32 };
            record_gemm_step(
                rec,
                registry,
                &sel_gpu,
                h_gpu,
                &shifted,
                GemmF32Spec::new(num_frames, self.d_model, num_frames, GemmLayout::NN),
            )?;
            record_gemm_step(
                rec,
                registry,
                &shifted,
                &diag_gpu,
                &conv_acc,
                GemmF32Spec::new(num_frames, self.d_model, self.d_model, GemmLayout::NN)
                    .with_alpha_beta(1.0, beta),
            )?;
            keep_alive.extend([sel_gpu, diag_gpu]);
        }
        record_elementwise_unary(rec, registry.gelu_tanh.as_ref(), &conv_acc, &conv_gelu, 1.0)?;
        record_elementwise_unary(rec, registry.add.as_ref(), &conv_gelu, out_gpu, 1.0)?;
        keep_alive.extend([conv_acc, shifted, conv_gelu]);
        Ok(())
    }
}

impl AudioEncoderProjector {
    fn get_or_upload_weights(
        &self,
        dev: &Arc<dyn ComputeDevice>,
        in_dim: usize,
    ) -> Result<Arc<AudioProjectorDeviceWeights>, AudioError> {
        let mut d = WeightDigestBuilder::new(AUDIO_PROJ_W_TAG);
        d.push_usize(self.n_mels);
        d.push_usize(self.hidden_size);
        d.push_usize(self.kernel_size);
        d.push_usize(self.stride);
        d.push_f32_slice(&self.weights);
        d.push_opt_f32_slice(self.bias.as_deref());
        let cache = &PROJ_WEIGHT_CACHE;
        cache
            .get_or_try_insert_with(dev, d.finish(), || {
                let bias = match self.bias.as_ref() {
                    Some(b) => {
                        let b_slice = b
                            .get(..self.hidden_size)
                            .ok_or_else(|| Error::InvalidShape("projector bias OOB".to_owned()))?;
                        Some(CachedDeviceTensor::upload_f32(
                            dev,
                            Shape::from([1, self.hidden_size]),
                            b_slice,
                            true,
                        )?)
                    }
                    None => None,
                };
                let mut taps = Vec::with_capacity(self.kernel_size);
                for k in 0..self.kernel_size {
                    let mut tap_w = vec![0.0_f32; self.hidden_size * self.n_mels];
                    for h in 0..self.hidden_size {
                        let src_off = h * in_dim + k * self.n_mels;
                        let dst_off = h * self.n_mels;
                        let src = self
                            .weights
                            .get(src_off..src_off + self.n_mels)
                            .ok_or_else(|| {
                                Error::InvalidShape("projector tap src OOB".to_owned())
                            })?;
                        let dst =
                            tap_w
                                .get_mut(dst_off..dst_off + self.n_mels)
                                .ok_or_else(|| {
                                    Error::InvalidShape("projector tap dst OOB".to_owned())
                                })?;
                        dst.copy_from_slice(src);
                    }
                    taps.push(CachedDeviceTensor::upload_f32(
                        dev,
                        Shape::from([self.hidden_size, self.n_mels]),
                        &tap_w,
                        true,
                    )?);
                }
                Ok(AudioProjectorDeviceWeights { bias, taps })
            })
            .map_err(|e| to_audio_err(&e))
    }

    /// Projects acoustic frames `[num_frames, n_mels]` into `[num_audio_tokens, hidden_size]` on GPU (`L172.D.1`, `L180.E`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if dimensions are invalid or GPU dispatch fails.
    pub fn project_gpu(
        &self,
        registry: &KernelRegistry,
        mel_frames: &[f32],
    ) -> Result<Vec<f32>, AudioError> {
        let total_frames = mel_frames
            .len()
            .checked_div(self.n_mels)
            .ok_or(AudioError::InvalidParameter)?;
        if total_frames < self.kernel_size {
            return Ok(Vec::new());
        }
        let dev = &registry.device;
        let frames_gpu = GpuTensor::from_f32(
            Arc::clone(dev),
            Shape::from([total_frames, self.n_mels]),
            mel_frames,
        )
        .map_err(|e| to_audio_err(&e))?;
        let Some(out_gpu) = self.project_tensor_gpu(registry, &frames_gpu, total_frames)? else {
            return Ok(Vec::new());
        };
        out_gpu.read_f32().map_err(|e| to_audio_err(&e))
    }

    pub(crate) fn validate_projector_tokens(
        &self,
        total_frames: usize,
    ) -> Result<Option<(usize, usize)>, AudioError> {
        if self.n_mels == 0 || self.stride == 0 {
            return Err(AudioError::InvalidParameter);
        }
        if total_frames < self.kernel_size {
            return Ok(None);
        }
        let n_tokens = (total_frames - self.kernel_size)
            .checked_div(self.stride)
            .ok_or(AudioError::InvalidParameter)?
            + 1;
        let in_dim = self.n_mels * self.kernel_size;
        if self.weights.len() < self.hidden_size * in_dim {
            return Err(AudioError::BufferOutOfBounds);
        }
        if n_tokens == 0 || self.hidden_size == 0 {
            return Ok(None);
        }
        Ok(Some((n_tokens, in_dim)))
    }

    pub(crate) fn project_tensor_gpu(
        &self,
        registry: &KernelRegistry,
        frames_gpu: &GpuTensor,
        total_frames: usize,
    ) -> Result<Option<GpuTensor>, AudioError> {
        let Some((n_tokens, in_dim)) = self.validate_projector_tokens(total_frames)? else {
            return Ok(None);
        };
        let dev = &registry.device;
        let out_gpu =
            GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([n_tokens, self.hidden_size]))
                .map_err(|e| to_audio_err(&e))?;
        let mut keep = Vec::new();
        let mut rec = dev
            .recorder()
            .map_err(|e| to_audio_err(&Error::Compute(e.to_string())))?;
        self.record_project_into_gpu(
            rec.as_mut(),
            registry,
            frames_gpu,
            &out_gpu,
            (total_frames, n_tokens, in_dim),
            &mut keep,
        )?;
        submit_and_wait_recorder(rec).map_err(|e| to_audio_err(&e))?;
        record_audio_submission(1);
        drop(keep);
        Ok(Some(out_gpu))
    }

    pub(crate) fn record_project_into_gpu(
        &self,
        rec: &mut dyn CommandRecorder,
        registry: &KernelRegistry,
        frames_gpu: &GpuTensor,
        out_gpu: &GpuTensor,
        (total_frames, n_tokens, in_dim): (usize, usize, usize),
        keep_alive: &mut Vec<GpuTensor>,
    ) -> Result<(), AudioError> {
        let dev = &registry.device;
        let pw = self.get_or_upload_weights(dev, in_dim)?;
        let selector_mats = get_or_upload_conv_selectors(
            dev,
            (n_tokens, total_frames, self.stride, 0, self.kernel_size),
        )
        .map_err(|e| to_audio_err(&e))?;
        let shifted_gpu =
            GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([n_tokens, self.n_mels]))
                .map_err(|e| to_audio_err(&e))?;

        let mut has_init = false;
        if let Some(ref b_c) = pw.bias {
            let ones_gpu = get_or_upload_ones(dev, n_tokens).map_err(|e| to_audio_err(&e))?;
            let bias_gpu = b_c.to_gpu_tensor(dev);
            record_gemm_step(
                rec,
                registry,
                &ones_gpu,
                &bias_gpu,
                out_gpu,
                GemmF32Spec::new(n_tokens, self.hidden_size, 1, GemmLayout::NN),
            )
            .map_err(|e| to_audio_err(&e))?;
            keep_alive.extend([ones_gpu, bias_gpu]);
            has_init = true;
        } else if self.kernel_size == 0 {
            if is_cpu_device(dev) {
                out_gpu
                    .write_f32(&vec![0.0_f32; n_tokens * self.hidden_size])
                    .map_err(|e| to_audio_err(&e))?;
            } else {
                let zeros = CachedDeviceTensor::upload_f32_uncounted(
                    dev,
                    Shape::from([n_tokens, self.hidden_size]),
                    &vec![0.0_f32; n_tokens * self.hidden_size],
                )
                .map_err(|e| to_audio_err(&e))?
                .to_gpu_tensor(dev);
                rec.barrier(Stage::Compute, Stage::Transfer)
                    .and_then(|()| rec.copy(zeros.as_buffer_ref(), out_gpu.as_buffer_ref()))
                    .and_then(|()| rec.barrier(Stage::Transfer, Stage::Compute))
                    .map_err(|e| to_audio_err(&Error::Compute(e.to_string())))?;
                keep_alive.push(zeros);
            }
        }

        for (k, (sel_c, tap_c)) in selector_mats.iter().zip(pw.taps.iter()).enumerate() {
            let sel_gpu = sel_c.to_gpu_tensor(dev);
            let tap_gpu = tap_c.to_gpu_tensor(dev);
            let beta = if has_init || k > 0 { 1.0_f32 } else { 0.0_f32 };
            record_gemm_step(
                rec,
                registry,
                &sel_gpu,
                frames_gpu,
                &shifted_gpu,
                GemmF32Spec::new(n_tokens, self.n_mels, total_frames, GemmLayout::NN),
            )
            .map_err(|e| to_audio_err(&e))?;
            record_gemm_step(
                rec,
                registry,
                &shifted_gpu,
                &tap_gpu,
                out_gpu,
                GemmF32Spec::new(n_tokens, self.hidden_size, self.n_mels, GemmLayout::NT)
                    .with_alpha_beta(1.0, beta),
            )
            .map_err(|e| to_audio_err(&e))?;
            keep_alive.extend([sel_gpu, tap_gpu]);
        }
        keep_alive.push(shifted_gpu);
        Ok(())
    }
}
