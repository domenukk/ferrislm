//! Optional GPU compute acceleration (`wgpu` / `vulkan` / WebGPU) for `SEANet` and `RVQ`.
//!
//! Provides persistent GPU-resident weight decoders for [`crate::pocket_tts::MimiWaveDecoder`]
//! and [`crate::audio_resampler::AudioSpeechDecoder`], built on `gpu-compute` + `wgsl-tmpl`.
//!
//! All `Mimi` `SEANet` passes (`conv_in`, 3 stages of `ELU + conv_transpose1d + residual(ELU +
//! conv1d + ELU + conv1d + add)`, and `ELU + conv_out + clamp`) execute inside a **single**
//! [`CommandStream::submit_and_wait`] submission with zero mid-graph CPU readbacks.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{
    buffer::Binding,
    device::ComputeDevice,
    dispatch::Dispatch,
    error::DeviceError,
    kernel::{ComputeKernel, KernelId, KernelSpec},
    layout::ShaderType,
    stream::CommandStream,
    typed::TypedBuffer,
};

use crate::{audio_resampler::AudioSpeechDecoder, pocket_tts::MimiWaveDecoder};

const SEANET_WORKGROUP_SIZE: u32 = 256;
const MAX_WEBGPU_WORKGROUPS_X: u32 = 65_535;
const SEANET_CONV_IN_KERNEL: usize = 7;
const SEANET_RES1_KERNEL: usize = 3;
const SEANET_RES2_KERNEL: usize = 1;
const SEANET_CONV_OUT_KERNEL: usize = 3;
const FLAG_ELU_IN: u32 = 1;
const FLAG_ADD_RESIDUAL: u32 = 2;
const FLAG_CLAMP_OUT: u32 = 4;
const UNSET_RVQ_TOKEN: u32 = u32::MAX;

const KERNEL_ID_CAUSAL_CONV1D: KernelId = KernelId::new("flm_audio_causal_conv1d");
const KERNEL_ID_CONV_TRANSPOSE1D: KernelId = KernelId::new("flm_audio_causal_conv_transpose1d");
const KERNEL_ID_RVQ_PROJECT: KernelId = KernelId::new("flm_audio_rvq_project");

/// Uniform payload matching `CausalConv1dParams` in `shaders/causal_conv1d.tmpl.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, ShaderType)]
struct CausalConv1dParams {
    t_len: u32,
    in_ch: u32,
    out_ch: u32,
    k_size: u32,
    flags: u32,
    grid_stride: u32,
    pad0: u32,
    pad1: u32,
}

/// Uniform payload matching `ConvTranspose1dParams` in `shaders/causal_conv_transpose1d.tmpl.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, ShaderType)]
struct ConvTranspose1dParams {
    t_in_len: u32,
    in_ch: u32,
    out_ch: u32,
    k_size: u32,
    stride: u32,
    flags: u32,
    grid_stride: u32,
    pad0: u32,
}

/// Uniform payload matching `RvqProjectParams` in `shaders/rvq_project.tmpl.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, ShaderType)]
struct RvqProjectParams {
    num_frames: u32,
    num_quantizers: u32,
    vocab_size: u32,
    latent_dim: u32,
    upsample_stride: u32,
    grid_stride: u32,
    pad0: u32,
    pad1: u32,
}

#[inline]
fn map_gpu_err(context: &str, err: &DeviceError) -> Error {
    Error::Compute(format!("flm-audio GPU {context}: {err}"))
}

#[inline]
fn to_u32_checked(value: usize, label: &str) -> Result<u32> {
    u32::try_from(value).map_err(|err| {
        Error::InvalidShape(format!("flm-audio {label} ({value}) exceeds u32: {err}"))
    })
}

#[inline]
fn compute_2d_grid(total_items: usize) -> Result<(Dispatch, u32)> {
    let wg_size = usize::try_from(SEANET_WORKGROUP_SIZE).unwrap_or(256);
    let total_wg = total_items.div_ceil(wg_size).max(1);
    let max_x = usize::try_from(MAX_WEBGPU_WORKGROUPS_X).unwrap_or(65_535);
    let count_x = total_wg.min(max_x);
    let count_y = total_wg.div_ceil(count_x);
    let workgroups_x = to_u32_checked(count_x, "grid_x")?;
    let workgroups_y = to_u32_checked(count_y, "grid_y")?;
    let grid_stride = workgroups_x
        .checked_mul(SEANET_WORKGROUP_SIZE)
        .ok_or_else(|| Error::InvalidShape("flm-audio grid_stride overflows u32".to_owned()))?;
    Ok((Dispatch::xy(workgroups_x, workgroups_y), grid_stride))
}

fn upload_f32_storage(
    device: &Arc<dyn ComputeDevice>,
    data: &[f32],
    label: &str,
) -> Result<TypedBuffer<f32>> {
    if data.is_empty() {
        return TypedBuffer::<f32>::storage_from(device, &[0.0_f32])
            .map_err(|err| map_gpu_err(label, &err));
    }
    TypedBuffer::<f32>::storage_from(device, data).map_err(|err| map_gpu_err(label, &err))
}

/// Creates a default cross-platform `wgpu` [`ComputeDevice`] (Vulkan, Metal, or DX12) on native
/// targets through the backend-agnostic [`ComputeDevice`] interface.
///
/// # Errors
/// Returns [`Error::Compute`] if no compatible `wgpu` adapter is available.
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
pub fn create_default_wgpu_device() -> Result<Arc<dyn ComputeDevice>> {
    let dev = gpu_compute::wgpu::WgpuDevice::new()
        .map_err(|err| map_gpu_err("wgpu device init", &err))?;
    Ok(Arc::new(dev))
}

struct GpuSeanetStageWeights {
    stride: usize,
    in_ch: usize,
    out_ch: usize,
    mid_ch: usize,
    convtr_k: usize,
    convtr_w: TypedBuffer<f32>,
    convtr_b: TypedBuffer<f32>,
    res1_w: TypedBuffer<f32>,
    res1_b: TypedBuffer<f32>,
    res2_w: TypedBuffer<f32>,
    res2_b: TypedBuffer<f32>,
}

/// Persistent GPU-resident `Mimi` `SEANet` convolutional waveform decoder (`conv_in`, upsample +
/// residual stages, and `conv_out`).
///
/// Uploading weights once via [`Self::new`] lets every subsequent [`Self::decode_seanet`] call
/// execute all fused convolutional passes in a single GPU submission with zero intermediate CPU
/// readbacks.
pub struct GpuSeanetDecoder {
    device: Arc<dyn ComputeDevice>,
    conv1d_kernel: Arc<dyn ComputeKernel>,
    conv_tr_kernel: Arc<dyn ComputeKernel>,
    conv_in_ch: usize,
    conv_in_w: TypedBuffer<f32>,
    conv_in_b: TypedBuffer<f32>,
    stages: Vec<GpuSeanetStageWeights>,
    conv_out_w: TypedBuffer<f32>,
    conv_out_b: TypedBuffer<f32>,
    dummy_residual: TypedBuffer<f32>,
}

impl std::fmt::Debug for GpuSeanetDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuSeanetDecoder")
            .field("backend", &self.device.backend_kind())
            .field("conv_in_ch", &self.conv_in_ch)
            .field("stages", &self.stages.len())
            .finish_non_exhaustive()
    }
}

struct RecordedSeanetSubmission {
    stream: CommandStream,
    out_pcm_buf: TypedBuffer<f32>,
    out_samples: usize,
    _kept_conv1d_uniforms: Vec<TypedBuffer<CausalConv1dParams>>,
    _kept_convtr_uniforms: Vec<TypedBuffer<ConvTranspose1dParams>>,
    _kept_intermediates: Vec<TypedBuffer<f32>>,
}

impl GpuSeanetDecoder {
    /// Compiles the `SEANet` WGSL kernels and uploads all persistent convolutional weights onto
    /// `device`.
    ///
    /// # Errors
    /// Returns [`Error`] if decoder dimensions are invalid or shader compilation / GPU buffer
    /// upload fails.
    pub fn new(device: Arc<dyn ComputeDevice>, decoder: &MimiWaveDecoder) -> Result<Self> {
        let conv_in_ch = decoder.conv_in_b.len();
        let expected_in_w = conv_in_ch
            .saturating_mul(SEANET_CONV_IN_KERNEL)
            .saturating_mul(conv_in_ch);
        if conv_in_ch == 0 || decoder.conv_in_w.len() != expected_in_w {
            return Err(Error::InvalidShape(format!(
                "Invalid SEANet conv_in dimensions (in_ch={conv_in_ch}, w_len={})",
                decoder.conv_in_w.len()
            )));
        }

        let conv1d_tmpl = crate::shader::causal_conv1d::Params::builder()
            .workgroup_size(SEANET_WORKGROUP_SIZE)
            .build()
            .template();
        let conv_tr_tmpl = crate::shader::causal_conv_transpose1d::Params::builder()
            .workgroup_size(SEANET_WORKGROUP_SIZE)
            .build()
            .template();
        let conv1d_kernel = device
            .compile(&KernelSpec::from_template(
                KERNEL_ID_CAUSAL_CONV1D,
                &conv1d_tmpl,
            ))
            .map_err(|err| map_gpu_err("compile causal_conv1d", &err))?;
        let conv_tr_kernel = device
            .compile(&KernelSpec::from_template(
                KERNEL_ID_CONV_TRANSPOSE1D,
                &conv_tr_tmpl,
            ))
            .map_err(|err| map_gpu_err("compile causal_conv_transpose1d", &err))?;

        let conv_in_w = upload_f32_storage(&device, &decoder.conv_in_w, "upload conv_in_w")?;
        let conv_in_b = upload_f32_storage(&device, &decoder.conv_in_b, "upload conv_in_b")?;
        let mut stages = Vec::with_capacity(decoder.stages.len());
        for stage in &decoder.stages {
            stages.push(GpuSeanetStageWeights {
                stride: stage.stride,
                in_ch: stage.in_ch,
                out_ch: stage.out_ch,
                mid_ch: stage.mid_ch,
                convtr_k: stage.convtr_k,
                convtr_w: upload_f32_storage(&device, &stage.convtr_w, "upload convtr_w")?,
                convtr_b: upload_f32_storage(&device, &stage.convtr_b, "upload convtr_b")?,
                res1_w: upload_f32_storage(&device, &stage.res1_w, "upload res1_w")?,
                res1_b: upload_f32_storage(&device, &stage.res1_b, "upload res1_b")?,
                res2_w: upload_f32_storage(&device, &stage.res2_w, "upload res2_w")?,
                res2_b: upload_f32_storage(&device, &stage.res2_b, "upload res2_b")?,
            });
        }
        let conv_out_w = upload_f32_storage(&device, &decoder.conv_out_w, "upload conv_out_w")?;
        let conv_out_b = upload_f32_storage(&device, &decoder.conv_out_b, "upload conv_out_b")?;
        let dummy_residual = upload_f32_storage(&device, &[0.0_f32], "upload dummy_residual")?;

        Ok(Self {
            device,
            conv1d_kernel,
            conv_tr_kernel,
            conv_in_ch,
            conv_in_w,
            conv_in_b,
            stages,
            conv_out_w,
            conv_out_b,
            dummy_residual,
        })
    }

    /// Returns the underlying [`ComputeDevice`] holding these resident weights.
    #[must_use]
    pub fn device(&self) -> &Arc<dyn ComputeDevice> {
        &self.device
    }

    fn record_seanet_pipeline(
        &self,
        up_buf: &[f32],
        up_frames: usize,
    ) -> Result<RecordedSeanetSubmission> {
        let input_elems = up_frames.checked_mul(self.conv_in_ch).ok_or_else(|| {
            Error::InvalidShape("flm-audio SEANet input overflows usize".to_owned())
        })?;
        let input_slice = up_buf.get(..input_elems).ok_or_else(|| {
            Error::InvalidShape("flm-audio SEANet input slice truncated".to_owned())
        })?;
        let in_buf = upload_f32_storage(&self.device, input_slice, "upload seanet input")?;

        let mut cur_t = up_frames;
        let mut cur_c = self.conv_in_ch;
        let mut cur_buf = TypedBuffer::<f32>::storage(&self.device, input_elems)
            .map_err(|err| map_gpu_err("alloc conv_in out", &err))?;

        let mut kept_conv1d_uniforms: Vec<TypedBuffer<CausalConv1dParams>> =
            Vec::with_capacity(2 + self.stages.len() * 2);
        let mut kept_convtr_uniforms: Vec<TypedBuffer<ConvTranspose1dParams>> =
            Vec::with_capacity(self.stages.len());
        let mut kept_intermediates: Vec<TypedBuffer<f32>> =
            Vec::with_capacity(1 + self.stages.len() * 3);

        let mut stream = CommandStream::recording(Arc::clone(&self.device))
            .map_err(|err| map_gpu_err("begin seanet command stream", &err))?;

        // 1. conv_in (k=7, conv_in_ch -> conv_in_ch)
        let (in_grid, in_stride) = compute_2d_grid(cur_t * cur_c)?;
        let conv_in_params = CausalConv1dParams {
            t_len: to_u32_checked(cur_t, "conv_in t_len")?,
            in_ch: to_u32_checked(cur_c, "conv_in in_ch")?,
            out_ch: to_u32_checked(cur_c, "conv_in out_ch")?,
            k_size: to_u32_checked(SEANET_CONV_IN_KERNEL, "conv_in k_size")?,
            flags: 0,
            grid_stride: in_stride,
            pad0: 0,
            pad1: 0,
        };
        let u_conv_in =
            TypedBuffer::<CausalConv1dParams>::uniform_from(&self.device, &[conv_in_params])
                .map_err(|err| map_gpu_err("alloc conv_in uniform", &err))?;
        let b_in: [&dyn Binding; 6] = [
            &u_conv_in,
            &in_buf,
            &self.conv_in_w,
            &self.conv_in_b,
            &self.dummy_residual,
            &cur_buf,
        ];
        stream
            .dispatch(self.conv1d_kernel.as_ref(), in_grid, &b_in)
            .map_err(|err| map_gpu_err("dispatch conv_in", &err))?;
        kept_conv1d_uniforms.push(u_conv_in);
        kept_intermediates.push(in_buf);

        // 2. Upsample + residual stages (strides 6, 5, 4 in stock Mimi)
        for stage in &self.stages {
            let next_t = cur_t.checked_mul(stage.stride).ok_or_else(|| {
                Error::InvalidShape("flm-audio SEANet stage frame count overflows usize".to_owned())
            })?;
            let next_c = stage.out_ch;
            let stage_elems = next_t.checked_mul(next_c).ok_or_else(|| {
                Error::InvalidShape("flm-audio SEANet stage elements overflow usize".to_owned())
            })?;
            let up_stage_buf = TypedBuffer::<f32>::storage(&self.device, stage_elems)
                .map_err(|err| map_gpu_err("alloc convtr out", &err))?;
            let (tr_grid, tr_stride) = compute_2d_grid(stage_elems)?;
            let tr_params = ConvTranspose1dParams {
                t_in_len: to_u32_checked(cur_t, "convtr t_in_len")?,
                in_ch: to_u32_checked(stage.in_ch, "convtr in_ch")?,
                out_ch: to_u32_checked(next_c, "convtr out_ch")?,
                k_size: to_u32_checked(stage.convtr_k, "convtr k_size")?,
                stride: to_u32_checked(stage.stride, "convtr stride")?,
                flags: FLAG_ELU_IN,
                grid_stride: tr_stride,
                pad0: 0,
            };
            let u_tr =
                TypedBuffer::<ConvTranspose1dParams>::uniform_from(&self.device, &[tr_params])
                    .map_err(|err| map_gpu_err("alloc convtr uniform", &err))?;
            let b_tr: [&dyn Binding; 5] = [
                &u_tr,
                &cur_buf,
                &stage.convtr_w,
                &stage.convtr_b,
                &up_stage_buf,
            ];
            stream
                .dispatch(self.conv_tr_kernel.as_ref(), tr_grid, &b_tr)
                .map_err(|err| map_gpu_err("dispatch convtr", &err))?;
            kept_convtr_uniforms.push(u_tr);
            kept_intermediates.push(cur_buf);

            // res1: fused ELU + causal conv1d (k=3, out_ch -> mid_ch)
            let mid_elems = next_t.checked_mul(stage.mid_ch).ok_or_else(|| {
                Error::InvalidShape("flm-audio SEANet mid elements overflow usize".to_owned())
            })?;
            let h_buf = TypedBuffer::<f32>::storage(&self.device, mid_elems)
                .map_err(|err| map_gpu_err("alloc res1 out", &err))?;
            let (r1_grid, r1_stride) = compute_2d_grid(mid_elems)?;
            let r1_params = CausalConv1dParams {
                t_len: to_u32_checked(next_t, "res1 t_len")?,
                in_ch: to_u32_checked(next_c, "res1 in_ch")?,
                out_ch: to_u32_checked(stage.mid_ch, "res1 out_ch")?,
                k_size: to_u32_checked(SEANET_RES1_KERNEL, "res1 k_size")?,
                flags: FLAG_ELU_IN,
                grid_stride: r1_stride,
                pad0: 0,
                pad1: 0,
            };
            let u_r1 = TypedBuffer::<CausalConv1dParams>::uniform_from(&self.device, &[r1_params])
                .map_err(|err| map_gpu_err("alloc res1 uniform", &err))?;
            let b_r1: [&dyn Binding; 6] = [
                &u_r1,
                &up_stage_buf,
                &stage.res1_w,
                &stage.res1_b,
                &self.dummy_residual,
                &h_buf,
            ];
            stream
                .dispatch(self.conv1d_kernel.as_ref(), r1_grid, &b_r1)
                .map_err(|err| map_gpu_err("dispatch res1", &err))?;
            kept_conv1d_uniforms.push(u_r1);

            // res2: fused ELU + causal conv1d (k=1, mid_ch -> out_ch) + residual add
            let stage_out_buf = TypedBuffer::<f32>::storage(&self.device, stage_elems)
                .map_err(|err| map_gpu_err("alloc res2 out", &err))?;
            let (r2_grid, r2_stride) = compute_2d_grid(stage_elems)?;
            let r2_params = CausalConv1dParams {
                t_len: to_u32_checked(next_t, "res2 t_len")?,
                in_ch: to_u32_checked(stage.mid_ch, "res2 in_ch")?,
                out_ch: to_u32_checked(next_c, "res2 out_ch")?,
                k_size: to_u32_checked(SEANET_RES2_KERNEL, "res2 k_size")?,
                flags: FLAG_ELU_IN | FLAG_ADD_RESIDUAL,
                grid_stride: r2_stride,
                pad0: 0,
                pad1: 0,
            };
            let u_r2 = TypedBuffer::<CausalConv1dParams>::uniform_from(&self.device, &[r2_params])
                .map_err(|err| map_gpu_err("alloc res2 uniform", &err))?;
            let b_r2: [&dyn Binding; 6] = [
                &u_r2,
                &h_buf,
                &stage.res2_w,
                &stage.res2_b,
                &up_stage_buf,
                &stage_out_buf,
            ];
            stream
                .dispatch(self.conv1d_kernel.as_ref(), r2_grid, &b_r2)
                .map_err(|err| map_gpu_err("dispatch res2", &err))?;
            kept_conv1d_uniforms.push(u_r2);
            kept_intermediates.push(up_stage_buf);
            kept_intermediates.push(h_buf);

            cur_buf = stage_out_buf;
            cur_t = next_t;
            cur_c = next_c;
        }

        // 3. conv_out: fused ELU + causal conv1d (k=3, last_ch -> 1) + clamp [-1.0, 1.0]
        let out_pcm_buf = TypedBuffer::<f32>::storage(&self.device, cur_t)
            .map_err(|err| map_gpu_err("alloc conv_out", &err))?;
        let (out_grid, out_stride) = compute_2d_grid(cur_t)?;
        let out_params = CausalConv1dParams {
            t_len: to_u32_checked(cur_t, "conv_out t_len")?,
            in_ch: to_u32_checked(cur_c, "conv_out in_ch")?,
            out_ch: 1,
            k_size: to_u32_checked(SEANET_CONV_OUT_KERNEL, "conv_out k_size")?,
            flags: FLAG_ELU_IN | FLAG_CLAMP_OUT,
            grid_stride: out_stride,
            pad0: 0,
            pad1: 0,
        };
        let u_out = TypedBuffer::<CausalConv1dParams>::uniform_from(&self.device, &[out_params])
            .map_err(|err| map_gpu_err("alloc conv_out uniform", &err))?;
        let b_out: [&dyn Binding; 6] = [
            &u_out,
            &cur_buf,
            &self.conv_out_w,
            &self.conv_out_b,
            &self.dummy_residual,
            &out_pcm_buf,
        ];
        stream
            .dispatch(self.conv1d_kernel.as_ref(), out_grid, &b_out)
            .map_err(|err| map_gpu_err("dispatch conv_out", &err))?;
        kept_conv1d_uniforms.push(u_out);
        kept_intermediates.push(cur_buf);

        Ok(RecordedSeanetSubmission {
            stream,
            out_pcm_buf,
            out_samples: cur_t,
            _kept_conv1d_uniforms: kept_conv1d_uniforms,
            _kept_convtr_uniforms: kept_convtr_uniforms,
            _kept_intermediates: kept_intermediates,
        })
    }

    /// Runs the full fused `SEANet` waveform decoder (`conv_in` -> upsample + residual stages ->
    /// `conv_out` + `[-1, 1]` clamp) on `up_buf` (`[up_frames * conv_in_ch]`) inside a single GPU
    /// submission and reads back the resulting `24,000 Hz` mono `f32` PCM.
    ///
    /// # Errors
    /// Returns [`Error`] if dimensions overflow `u32` or GPU allocation, dispatch, or readback
    /// fails.
    pub fn decode_seanet(&self, up_buf: &[f32], up_frames: usize) -> Result<Vec<f32>> {
        if up_frames == 0 || up_buf.len() < up_frames.saturating_mul(self.conv_in_ch) {
            return Ok(Vec::new());
        }
        let mut recorded = self.record_seanet_pipeline(up_buf, up_frames)?;
        recorded
            .stream
            .submit_and_wait()
            .map_err(|err| map_gpu_err("submit seanet pipeline", &err))?;

        let mut out_pcm = vec![0.0_f32; recorded.out_samples];
        recorded
            .out_pcm_buf
            .read_into(&mut out_pcm)
            .map_err(|err| map_gpu_err("readback conv_out", &err))?;
        Ok(out_pcm)
    }
}

/// Persistent GPU-resident [`AudioSpeechDecoder`] RVQ codebook lookup and transposed-convolution
/// waveform projector.
pub struct GpuRvqVocoder {
    device: Arc<dyn ComputeDevice>,
    kernel: Arc<dyn ComputeKernel>,
    num_quantizers: usize,
    vocab_size: usize,
    latent_dim: usize,
    upsample_stride: usize,
    sample_rate_hz: u32,
    codebooks_buf: TypedBuffer<f32>,
    conv_w_buf: TypedBuffer<f32>,
    conv_b_buf: TypedBuffer<f32>,
}

impl std::fmt::Debug for GpuRvqVocoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuRvqVocoder")
            .field("backend", &self.device.backend_kind())
            .field("num_quantizers", &self.num_quantizers)
            .field("vocab_size", &self.vocab_size)
            .field("latent_dim", &self.latent_dim)
            .field("upsample_stride", &self.upsample_stride)
            .field("sample_rate_hz", &self.sample_rate_hz)
            .finish_non_exhaustive()
    }
}

impl GpuRvqVocoder {
    /// Compiles `rvq_project` and uploads all RVQ codebooks and transposed-conv weights onto
    /// `device`.
    ///
    /// # Errors
    /// Returns [`Error`] if decoder dimensions are invalid or GPU compilation/upload fails.
    pub fn new(device: Arc<dyn ComputeDevice>, decoder: &AudioSpeechDecoder) -> Result<Self> {
        let d = decoder.latent_dim.max(1);
        let stride = decoder.upsample_stride.max(1);
        let vocab_size = decoder.codebook.len().div_euclid(d);
        if vocab_size == 0 || decoder.upsample_conv_weight.len() != stride.saturating_mul(d) {
            return Err(Error::InvalidShape(
                "Invalid AudioSpeechDecoder dimensions for GPU upload".to_owned(),
            ));
        }
        let expected_book_len = vocab_size.saturating_mul(d);
        let num_quantizers = decoder.rvq_codebooks.len().max(1);
        let mut flat_codebooks = Vec::with_capacity(num_quantizers * expected_book_len);
        if decoder.rvq_codebooks.is_empty() {
            flat_codebooks.extend_from_slice(&decoder.codebook);
        } else {
            for (q_idx, book) in decoder.rvq_codebooks.iter().enumerate() {
                if book.len() != expected_book_len {
                    return Err(Error::InvalidShape(format!(
                        "RVQ codebook {q_idx} length {} != expected {expected_book_len}",
                        book.len()
                    )));
                }
                flat_codebooks.extend_from_slice(book);
            }
        }
        let mut bias = decoder.upsample_conv_bias.clone();
        bias.resize(stride, 0.0);

        let tmpl = crate::shader::rvq_project::Params::builder()
            .workgroup_size(SEANET_WORKGROUP_SIZE)
            .build()
            .template();
        let kernel = device
            .compile(&KernelSpec::from_template(KERNEL_ID_RVQ_PROJECT, &tmpl))
            .map_err(|err| map_gpu_err("compile rvq_project", &err))?;

        let codebooks_buf = upload_f32_storage(&device, &flat_codebooks, "upload rvq codebooks")?;
        let conv_weight_buf =
            upload_f32_storage(&device, &decoder.upsample_conv_weight, "upload rvq conv_w")?;
        let conv_bias_buf = upload_f32_storage(&device, &bias, "upload rvq conv_b")?;

        Ok(Self {
            device,
            kernel,
            num_quantizers,
            vocab_size,
            latent_dim: d,
            upsample_stride: stride,
            sample_rate_hz: decoder.sample_rate_hz.max(1),
            codebooks_buf,
            conv_w_buf: conv_weight_buf,
            conv_b_buf: conv_bias_buf,
        })
    }

    /// Output waveform sample rate in Hz.
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Synthesizes mono `f32` PCM from multi-codebook RVQ token frames in a single GPU dispatch.
    ///
    /// Frames with fewer than `num_quantizers` entries skip unset quantizers identically to
    /// [`AudioSpeechDecoder::synthesize_rvq_tokens`]. Frames with more entries than loaded
    /// quantizers fail loudly with [`Error::InvalidShape`].
    ///
    /// # Errors
    /// Returns [`Error`] if any frame exceeds `num_quantizers`, dimensions overflow `u32`, or GPU
    /// dispatch/readback fails.
    pub fn synthesize_rvq_tokens(&self, rvq_frames: &[Vec<u32>]) -> Result<Vec<f32>> {
        if rvq_frames.is_empty() {
            return Ok(Vec::new());
        }
        let num_frames = rvq_frames.len();
        let flat_len = num_frames.checked_mul(self.num_quantizers).ok_or_else(|| {
            Error::InvalidShape("flm-audio RVQ token buffer overflows".to_owned())
        })?;
        let mut flat_tokens = vec![UNSET_RVQ_TOKEN; flat_len];
        for (f_idx, frame_codes) in rvq_frames.iter().enumerate() {
            if frame_codes.len() > self.num_quantizers {
                return Err(Error::InvalidShape(format!(
                    "RVQ frame {f_idx} has {} quantizers, exceeding loaded {}",
                    frame_codes.len(),
                    self.num_quantizers
                )));
            }
            for (q, &tok) in frame_codes.iter().enumerate() {
                if let Some(dst) = flat_tokens.get_mut(f_idx * self.num_quantizers + q) {
                    *dst = if tok == UNSET_RVQ_TOKEN {
                        let vocab_u64 = u64::try_from(self.vocab_size).map_err(|err| {
                            Error::InvalidShape(format!("RVQ vocab_size exceeds u64: {err}"))
                        })?;
                        let wrapped = u64::from(tok) % vocab_u64;
                        u32::try_from(wrapped).map_err(|err| {
                            Error::InvalidShape(format!("RVQ wrapped token exceeds u32: {err}"))
                        })?
                    } else {
                        tok
                    };
                }
            }
        }
        let tok_buf = TypedBuffer::<u32>::storage_from(&self.device, &flat_tokens)
            .map_err(|err| map_gpu_err("upload rvq tokens", &err))?;
        let total_samples = num_frames
            .checked_mul(self.upsample_stride)
            .ok_or_else(|| {
                Error::InvalidShape("flm-audio RVQ output sample count overflows".to_owned())
            })?;
        let out_buf = TypedBuffer::<f32>::storage(&self.device, total_samples)
            .map_err(|err| map_gpu_err("alloc rvq out", &err))?;

        let (grid, grid_stride) = compute_2d_grid(total_samples)?;
        let params = RvqProjectParams {
            num_frames: to_u32_checked(num_frames, "rvq num_frames")?,
            num_quantizers: to_u32_checked(self.num_quantizers, "rvq num_quantizers")?,
            vocab_size: to_u32_checked(self.vocab_size, "rvq vocab_size")?,
            latent_dim: to_u32_checked(self.latent_dim, "rvq latent_dim")?,
            upsample_stride: to_u32_checked(self.upsample_stride, "rvq upsample_stride")?,
            grid_stride,
            pad0: 0,
            pad1: 0,
        };
        let u_buf = TypedBuffer::<RvqProjectParams>::uniform_from(&self.device, &[params])
            .map_err(|err| map_gpu_err("alloc rvq uniform", &err))?;
        let bindings: [&dyn Binding; 6] = [
            &u_buf,
            &tok_buf,
            &self.codebooks_buf,
            &self.conv_w_buf,
            &self.conv_b_buf,
            &out_buf,
        ];
        let mut stream = CommandStream::recording(Arc::clone(&self.device))
            .map_err(|err| map_gpu_err("begin rvq command stream", &err))?;
        stream
            .dispatch(self.kernel.as_ref(), grid, &bindings)
            .map_err(|err| map_gpu_err("dispatch rvq_project", &err))?;
        stream
            .submit_and_wait()
            .map_err(|err| map_gpu_err("submit rvq_project", &err))?;

        let mut out_pcm = vec![0.0_f32; total_samples];
        out_buf
            .read_into(&mut out_pcm)
            .map_err(|err| map_gpu_err("readback rvq_project", &err))?;
        Ok(out_pcm)
    }
}

#[cfg(all(test, feature = "wgpu", not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::pocket_tts::SeanetStage;

    const PARITY_TOLERANCE: f32 = 1e-4;

    fn det_signal(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let [lo, hi, ..] = i.wrapping_mul(31).wrapping_add(seed).to_le_bytes();
                let idx = u16::from_le_bytes([lo, hi]);
                (f32::from(idx) * 0.173 + 0.37).sin() * scale
            })
            .collect()
    }

    fn build_synthetic_mimi_decoder(weight_scale: f32) -> MimiWaveDecoder {
        let in_ch = 8usize;
        let stage_specs = [
            (8usize, 4usize, 2usize, 6usize, 3usize),
            (4usize, 4usize, 2usize, 4usize, 2usize),
            (4usize, 2usize, 2usize, 4usize, 2usize),
        ];
        let stages = stage_specs
            .iter()
            .enumerate()
            .map(|(s_idx, &(s_in, s_out, s_mid, k, stride))| SeanetStage {
                in_ch: s_in,
                out_ch: s_out,
                mid_ch: s_mid,
                convtr_k: k,
                stride,
                convtr_w: det_signal(s_in * k * s_out, 100 + s_idx * 17, weight_scale),
                convtr_b: det_signal(s_out, 200 + s_idx * 17, weight_scale * 0.5),
                res1_w: det_signal(s_mid * 3 * s_out, 300 + s_idx * 17, weight_scale),
                res1_b: det_signal(s_mid, 400 + s_idx * 17, weight_scale * 0.5),
                res2_w: det_signal(s_out * s_mid, 500 + s_idx * 17, weight_scale),
                res2_b: det_signal(s_out, 600 + s_idx * 17, weight_scale * 0.5),
            })
            .collect();
        MimiWaveDecoder {
            emb_mean: Vec::new(),
            emb_std: Vec::new(),
            quant_out_w: Vec::new(),
            upsample_w: Vec::new(),
            tfm_layers: Vec::new(),
            conv_in_w: det_signal(in_ch * SEANET_CONV_IN_KERNEL * in_ch, 11, weight_scale),
            conv_in_b: det_signal(in_ch, 23, weight_scale * 0.5),
            stages,
            conv_out_w: det_signal(SEANET_CONV_OUT_KERNEL * 2, 701, weight_scale),
            conv_out_b: vec![0.05],
        }
    }

    #[test]
    fn test_gpu_seanet_matches_cpu_parity() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let device = create_default_wgpu_device()?;
        for (weight_scale, input_scale) in [(0.18_f32, 0.9_f32), (1.35_f32, 2.5_f32)] {
            let decoder = build_synthetic_mimi_decoder(weight_scale);
            let gpu = GpuSeanetDecoder::new(Arc::clone(&device), &decoder)?;
            let up_frames = 5usize;
            let input = det_signal(up_frames * 8, 991, input_scale);

            let cpu_pcm = decoder.decode_seanet_cpu(&input, up_frames);
            let gpu_pcm = gpu.decode_seanet(&input, up_frames)?;
            assert_eq!(cpu_pcm.len(), up_frames * 3 * 2 * 2);
            assert_eq!(gpu_pcm.len(), cpu_pcm.len());

            let max_diff = cpu_pcm
                .iter()
                .zip(gpu_pcm.iter())
                .fold(0.0_f32, |m, (&c, &g)| m.max((c - g).abs()));
            assert!(
                max_diff < PARITY_TOLERANCE,
                "SEANet CPU/GPU mismatch (weight_scale={weight_scale}): max_diff={max_diff}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_gpu_rvq_vocoder_matches_cpu_parity_including_ragged_frames()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let device = create_default_wgpu_device()?;
        let vocab_size = 7usize;
        let latent_dim = 5usize;
        let stride = 6usize;
        let books = vec![
            det_signal(vocab_size * latent_dim, 13, 0.6),
            det_signal(vocab_size * latent_dim, 41, 0.5),
            det_signal(vocab_size * latent_dim, 79, 0.4),
        ];
        let decoder = AudioSpeechDecoder::from_rvq_checkpoint_weights(
            24_000,
            vocab_size,
            latent_dim,
            stride,
            books,
            det_signal(stride * latent_dim, 107, 0.9),
            det_signal(stride, 151, 0.25),
        )?;
        let gpu = GpuRvqVocoder::new(device, &decoder)?;
        assert_eq!(gpu.sample_rate_hz(), 24_000);

        let frames = vec![
            vec![0_u32, 3, 6],
            vec![9_u32, 1],
            Vec::new(),
            vec![14_u32, 2, 100],
        ];
        let cpu_pcm = decoder.synthesize_rvq_tokens(&frames);
        let gpu_pcm = gpu.synthesize_rvq_tokens(&frames)?;
        assert_eq!(gpu_pcm.len(), cpu_pcm.len());

        let max_diff = cpu_pcm
            .iter()
            .zip(gpu_pcm.iter())
            .fold(0.0_f32, |m, (&c, &g)| m.max((c - g).abs()));
        assert!(
            max_diff < PARITY_TOLERANCE,
            "RVQ CPU/GPU mismatch: max_diff={max_diff}"
        );

        let oversized = vec![vec![0_u32, 1, 2, 3]];
        assert!(gpu.synthesize_rvq_tokens(&oversized).is_err());
        Ok(())
    }
}
