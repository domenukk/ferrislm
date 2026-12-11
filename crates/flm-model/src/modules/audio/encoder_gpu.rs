//! GPU compute acceleration for [`AudioEncoder`], [`crate::loader::multimodal_loader::AudioTower`],
//! and model-level Mel spectrogram encoding (`L172.D.1`, `L180.E`).
//!
//! Records the complete acoustic stem (`conv1` + `conv2`), all Conformer/Transformer blocks, and
//! output projector into a single command-recorder submission (`1` submit per clip, `0` warm
//! weight upload bytes).

use std::sync::Arc;

use flm_common::{Error, Result as CoreResult, Shape};
use flm_ops::{
    kernels::{GemmF32Spec, GemmLayout},
    registry::KernelRegistry,
    tensor::GpuTensor,
};
use gpu_compute::ComputeDevice;

use super::{AudioEncoder, AudioError, AudioMelFrontend, gpu::to_audio_err};
use crate::modules::vision_transformer::{
    device_cache::{
        CachedDeviceTensor, WeakDeviceWeightCache, WeightDigestBuilder, record_audio_submission,
    },
    gpu::{record_gemm_step, submit_and_wait_recorder},
    pad_or_slice_f32,
    tower_gpu::get_or_upload_ones,
};

const PCM16_INV_SCALE: f32 = 1.0 / 32_768.0;
const CKPT_AUDIO_TOWER_TAG: u64 = 0x434B_5054_4154_3031;

static CKPT_AUDIO_TOWER_CACHE: WeakDeviceWeightCache<CheckpointAudioTowerDeviceWeights> =
    WeakDeviceWeightCache::new();

pub(crate) fn prune_ckpt_audio_tower_cache() -> usize {
    CKPT_AUDIO_TOWER_CACHE.prune_and_count()
}

#[derive(Debug)]
pub(crate) struct CheckpointAudioTowerDeviceWeights {
    out_proj_bias: CachedDeviceTensor,
    out_proj_weight: CachedDeviceTensor,
    embed_audio: CachedDeviceTensor,
}

pub(crate) fn encode_mel_with_optional_registry(
    audio_encoder: &Arc<AudioEncoder>,
    registry: Option<&KernelRegistry>,
    mel_frames: &[f32],
    num_mel_frames: usize,
) -> CoreResult<(Vec<f32>, usize)> {
    if let Some(tower) = crate::loader::multimodal_loader::lookup_audio_tower(audio_encoder)
        && !tower.layers.is_empty()
    {
        return match registry {
            Some(reg) => tower.forward_gpu(reg, mel_frames, num_mel_frames),
            None => tower.forward_cpu(mel_frames, num_mel_frames),
        };
    }
    match registry {
        Some(reg) => audio_encoder
            .forward_mel_gpu(reg, mel_frames, num_mel_frames)
            .map_err(|e| Error::Config(e.to_string())),
        None => audio_encoder
            .forward_mel(mel_frames, num_mel_frames)
            .map_err(|e| Error::Config(e.to_string())),
    }
}

/// Encode `[num_mel_frames, n_mels]` Mel frames directly into a GPU-resident [`GpuTensor`] via
/// checkpoint `AudioTower` or `AudioEncoder` in a single command submission (`L180.E`).
///
/// # Errors
/// Returns [`Error`] if shapes mismatch or GPU recording/submission fails.
pub fn encode_mel_tensor_with_registry(
    audio_encoder: &Arc<AudioEncoder>,
    registry: &KernelRegistry,
    mel_frames: &[f32],
    num_mel_frames: usize,
) -> CoreResult<(Option<GpuTensor>, usize)> {
    if let Some(tower) = crate::loader::multimodal_loader::lookup_audio_tower(audio_encoder)
        && !tower.layers.is_empty()
    {
        let (tensor, tok_count) = tower.forward_tensor_gpu(registry, mel_frames, num_mel_frames)?;
        return Ok((Some(tensor), tok_count));
    }
    audio_encoder
        .forward_mel_tensor_gpu(registry, mel_frames, num_mel_frames)
        .map_err(|e| Error::Config(e.to_string()))
}

impl AudioEncoder {
    /// Encodes an 80-bin log-Mel spectrogram `[num_mel_frames, n_mels]` on GPU in a single
    /// command submission (`L172.D.1`, `L180.E`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if any stem, transformer, or projection stage fails.
    pub fn forward_mel_gpu(
        &self,
        registry: &KernelRegistry,
        mel_frames: &[f32],
        num_mel_frames: usize,
    ) -> Result<(Vec<f32>, usize), AudioError> {
        let (proj_opt, num_tokens) =
            self.forward_mel_tensor_gpu(registry, mel_frames, num_mel_frames)?;
        let Some(proj_gpu) = proj_opt else {
            return Ok((Vec::new(), 0));
        };
        let projected = proj_gpu.read_f32().map_err(|e| to_audio_err(&e))?;
        Ok((projected, num_tokens))
    }

    /// Encodes log-Mel spectrogram frames on GPU in a single command submission and returns a
    /// GPU-resident [`GpuTensor`] (`[num_tokens, hidden_size]`) without host readback (`L180.E`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if shapes mismatch or GPU recording/submission fails.
    pub fn forward_mel_tensor_gpu(
        &self,
        registry: &KernelRegistry,
        mel_frames: &[f32],
        num_mel_frames: usize,
    ) -> Result<(Option<GpuTensor>, usize), AudioError> {
        let f1 = self
            .conv1
            .validate_conv1d_shapes(mel_frames.len(), num_mel_frames)?;
        let f2 = self
            .conv2
            .validate_conv1d_shapes(f1 * self.conv1.out_channels, f1)?;
        if num_mel_frames == 0 {
            return Ok((None, 0));
        }
        for layer in &self.layers {
            if f2 * layer.d_model != f2 * self.conv2.out_channels {
                return Err(AudioError::DimensionMismatch {
                    expected: f2 * layer.d_model,
                    got: f2 * self.conv2.out_channels,
                });
            }
        }
        if self.conv2.out_channels != self.projector.n_mels {
            return Err(AudioError::InvalidParameter);
        }
        let Some((n_tokens, in_dim)) = self.projector.validate_projector_tokens(f2)? else {
            return Ok((None, 0));
        };

        let dev = &registry.device;
        let mel_gpu = GpuTensor::from_f32(
            Arc::clone(dev),
            Shape::from([num_mel_frames, self.conv1.in_channels]),
            mel_frames,
        )
        .map_err(|e| to_audio_err(&e))?;
        let h1_gpu =
            GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([f1, self.conv1.out_channels]))
                .map_err(|e| to_audio_err(&e))?;
        let mut cur_gpu =
            GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([f2, self.conv2.out_channels]))
                .map_err(|e| to_audio_err(&e))?;
        let mut next_gpu =
            GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([f2, self.conv2.out_channels]))
                .map_err(|e| to_audio_err(&e))?;
        let out_gpu = GpuTensor::alloc_f32(
            Arc::clone(dev),
            Shape::from([n_tokens, self.projector.hidden_size]),
        )
        .map_err(|e| to_audio_err(&e))?;

        let mut keep = Vec::new();
        let mut rec = dev
            .recorder()
            .map_err(|e| to_audio_err(&Error::Compute(e.to_string())))?;
        self.conv1.record_into_gpu(
            rec.as_mut(),
            registry,
            &mel_gpu,
            &h1_gpu,
            (num_mel_frames, f1),
            &mut keep,
        )?;
        self.conv2.record_into_gpu(
            rec.as_mut(),
            registry,
            &h1_gpu,
            &cur_gpu,
            (f1, f2),
            &mut keep,
        )?;
        for layer in &self.layers {
            layer.record_into_gpu(rec.as_mut(), registry, &cur_gpu, &next_gpu, f2, &mut keep)?;
            std::mem::swap(&mut cur_gpu, &mut next_gpu);
        }
        self.projector.record_project_into_gpu(
            rec.as_mut(),
            registry,
            &cur_gpu,
            &out_gpu,
            (f2, n_tokens, in_dim),
            &mut keep,
        )?;
        submit_and_wait_recorder(rec).map_err(|e| to_audio_err(&e))?;
        record_audio_submission(1);
        keep.extend([mel_gpu, h1_gpu, cur_gpu, next_gpu]);
        drop(keep);
        Ok((Some(out_gpu), n_tokens))
    }

    /// Normalizes 16-bit signed PCM samples and executes full GPU STFT+Mel + [`Self::forward_mel_gpu`] (`L172.D.1`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if PCM length is insufficient or GPU execution fails.
    pub fn encode_pcm16_gpu(
        &self,
        registry: &KernelRegistry,
        frontend: &AudioMelFrontend,
        pcm16: &[i16],
    ) -> Result<(Vec<f32>, usize), AudioError> {
        let pcm: Vec<f32> = pcm16
            .iter()
            .map(|&s| f32::from(s) * PCM16_INV_SCALE)
            .collect();
        self.forward_pcm_gpu(registry, frontend, &pcm)
    }
}

impl crate::loader::multimodal_loader::AudioTower {
    fn get_or_upload_head_weights(
        &self,
        dev: &Arc<dyn ComputeDevice>,
    ) -> CoreResult<Arc<CheckpointAudioTowerDeviceWeights>> {
        let mut d = WeightDigestBuilder::new(CKPT_AUDIO_TOWER_TAG);
        d.push_usize(self.d_model);
        d.push_usize(self.audio_proj_dim);
        d.push_usize(self.hidden_size);
        d.push_f32_slice(&self.output_proj_weight);
        d.push_f32_slice(&self.output_proj_bias);
        d.push_f32_slice(&self.embed_audio_weight);

        CKPT_AUDIO_TOWER_CACHE.get_or_try_insert_with(dev, d.finish(), || {
            let op_bias = pad_or_slice_f32(&self.output_proj_bias, self.audio_proj_dim, 0.0);
            let op_w = pad_or_slice_f32(
                &self.output_proj_weight,
                self.audio_proj_dim * self.d_model,
                0.0,
            );
            let ea_w = pad_or_slice_f32(
                &self.embed_audio_weight,
                self.hidden_size * self.audio_proj_dim,
                0.0,
            );
            Ok(CheckpointAudioTowerDeviceWeights {
                out_proj_bias: CachedDeviceTensor::upload_f32(
                    dev,
                    Shape::from([1, self.audio_proj_dim]),
                    &op_bias,
                    true,
                )?,
                out_proj_weight: CachedDeviceTensor::upload_f32(
                    dev,
                    Shape::from([self.audio_proj_dim, self.d_model]),
                    &op_w,
                    true,
                )?,
                embed_audio: CachedDeviceTensor::upload_f32(
                    dev,
                    Shape::from([self.hidden_size, self.audio_proj_dim]),
                    &ea_w,
                    true,
                )?,
            })
        })
    }

    /// Evaluates the full checkpoint [`crate::loader::multimodal_loader::AudioTower`] on GPU in a
    /// single command submission (`L172.D.1`, `L180.E`).
    ///
    /// # Errors
    /// Returns [`Error`] if convolution or transformer shapes mismatch or GPU dispatch fails.
    pub fn forward_gpu(
        &self,
        registry: &KernelRegistry,
        mel_frames: &[f32],
        num_mel_frames: usize,
    ) -> CoreResult<(Vec<f32>, usize)> {
        let f1 = self
            .conv1
            .validate_conv1d_shapes(mel_frames.len(), num_mel_frames)
            .map_err(|e| Error::Config(format!("AudioTower conv1 shape failed: {e}")))?;
        let f2 = self
            .conv2
            .validate_conv1d_shapes(f1 * self.conv1.out_channels, f1)
            .map_err(|e| Error::Config(format!("AudioTower conv2 shape failed: {e}")))?;
        if num_mel_frames == 0 || f2 == 0 {
            return Ok((Vec::new(), f2));
        }
        let (out_gpu, tok_count) = self.forward_tensor_gpu(registry, mel_frames, num_mel_frames)?;
        Ok((out_gpu.read_f32()?, tok_count))
    }

    /// Evaluates the full checkpoint [`crate::loader::multimodal_loader::AudioTower`] on GPU and
    /// returns a GPU-resident `(out_tensor, token_count)` after a single command submission (`L180.E`).
    ///
    /// # Errors
    /// Returns [`Error`] if shapes mismatch or GPU recording/submission fails.
    pub fn forward_tensor_gpu(
        &self,
        registry: &KernelRegistry,
        mel_frames: &[f32],
        num_mel_frames: usize,
    ) -> CoreResult<(GpuTensor, usize)> {
        let f1 = self
            .conv1
            .validate_conv1d_shapes(mel_frames.len(), num_mel_frames)
            .map_err(|e| Error::Config(format!("AudioTower conv1 shape failed: {e}")))?;
        let f2 = self
            .conv2
            .validate_conv1d_shapes(f1 * self.conv1.out_channels, f1)
            .map_err(|e| Error::Config(format!("AudioTower conv2 shape failed: {e}")))?;

        let dev = &registry.device;
        let hw = self.get_or_upload_head_weights(dev)?;
        let ones_gpu = get_or_upload_ones(dev, f2)?;
        let mel_gpu = GpuTensor::from_f32(
            Arc::clone(dev),
            Shape::from([num_mel_frames.max(1), self.conv1.in_channels.max(1)]),
            mel_frames,
        )?;
        let h1_gpu = GpuTensor::alloc_f32(
            Arc::clone(dev),
            Shape::from([f1.max(1), self.conv1.out_channels.max(1)]),
        )?;
        let mut cur_gpu = GpuTensor::alloc_f32(
            Arc::clone(dev),
            Shape::from([f2.max(1), self.conv2.out_channels.max(1)]),
        )?;
        let mut next_gpu = GpuTensor::alloc_f32(
            Arc::clone(dev),
            Shape::from([f2.max(1), self.conv2.out_channels.max(1)]),
        )?;
        let mid_gpu = GpuTensor::alloc_f32(
            Arc::clone(dev),
            Shape::from([f2.max(1), self.audio_proj_dim.max(1)]),
        )?;
        let out_gpu = GpuTensor::alloc_f32(
            Arc::clone(dev),
            Shape::from([f2.max(1), self.hidden_size.max(1)]),
        )?;

        let out_proj_bias_gpu = hw.out_proj_bias.to_gpu_tensor(dev);
        let out_proj_weight_gpu = hw.out_proj_weight.to_gpu_tensor(dev);
        let embed_audio_gpu = hw.embed_audio.to_gpu_tensor(dev);

        let mut keep = Vec::new();
        let mut rec = dev
            .recorder()
            .map_err(|e| Error::Compute(format!("AudioTower recorder failed: {e}")))?;

        self.conv1
            .record_into_gpu(
                rec.as_mut(),
                registry,
                &mel_gpu,
                &h1_gpu,
                (num_mel_frames, f1),
                &mut keep,
            )
            .map_err(|e| Error::Config(format!("AudioTower conv1 GPU failed: {e}")))?;
        self.conv2
            .record_into_gpu(
                rec.as_mut(),
                registry,
                &h1_gpu,
                &cur_gpu,
                (f1, f2),
                &mut keep,
            )
            .map_err(|e| Error::Config(format!("AudioTower conv2 GPU failed: {e}")))?;
        for layer in &self.layers {
            layer
                .record_into_gpu(rec.as_mut(), registry, &cur_gpu, &next_gpu, f2, &mut keep)
                .map_err(|e| Error::Config(format!("AudioTower layer GPU failed: {e}")))?;
            std::mem::swap(&mut cur_gpu, &mut next_gpu);
        }

        record_gemm_step(
            rec.as_mut(),
            registry,
            &ones_gpu,
            &out_proj_bias_gpu,
            &mid_gpu,
            GemmF32Spec::new(f2, self.audio_proj_dim, 1, GemmLayout::NN),
        )?;
        record_gemm_step(
            rec.as_mut(),
            registry,
            &cur_gpu,
            &out_proj_weight_gpu,
            &mid_gpu,
            GemmF32Spec::new(f2, self.audio_proj_dim, self.d_model, GemmLayout::NT)
                .with_alpha_beta(1.0, 1.0),
        )?;
        record_gemm_step(
            rec.as_mut(),
            registry,
            &mid_gpu,
            &embed_audio_gpu,
            &out_gpu,
            GemmF32Spec::new(f2, self.hidden_size, self.audio_proj_dim, GemmLayout::NT),
        )?;

        submit_and_wait_recorder(rec)?;
        record_audio_submission(1);
        keep.extend([
            ones_gpu,
            mel_gpu,
            h1_gpu,
            cur_gpu,
            next_gpu,
            mid_gpu,
            out_proj_bias_gpu,
            out_proj_weight_gpu,
            embed_audio_gpu,
        ]);
        drop(keep);
        Ok((out_gpu, f2))
    }
}
