// verification-level: V2
//! Integration tests verifying that all compiled WGSL shaders (`kda_chunkwise_wy`,
//! `kda_recurrent_step_batch`, `mla_prefill_absorbed`, `image_patchify`, `pixel_unshuffle`,
//! `stft_mel`, `mrope_interleaved`, `mrope_neox`, and `SelfHostedKernelSuite`) are wired
//! into `flm-ops` and execute end-to-end on the device backend (`L115`, `L129`).
#![cfg(test)]

use std::sync::Arc;

use flm_common::Shape;
use flm_ops::{
    device::CpuDevice,
    kernels::{
        SelfHostedKernelSuite,
        image_patchify::ImagePatchifyParams,
        image_patchify_gpu_slice,
        kda::{
            KDA_HEAD_DIM, KDA_NUM_HEADS, KdaTensors, kda_chunkwise_wy_gpu,
            kda_recurrent_step_batch_gpu,
        },
        mla::{
            MLA_HEAD_PROJ_STRIDE, MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_NUM_HEADS,
            MLA_PREFILL_EXPANDED_CROSSOVER_TOKENS, MLA_QK_HEAD_DIM, MLA_V_HEAD_DIM,
            compile_mla_prefill_absorbed_kernels, mla_prefill_absorbed_gpu,
        },
        mrope_interleaved_gpu_slice, mrope_neox_gpu_slice,
        pixel_unshuffle::PixelUnshuffleReduce,
        pixel_unshuffle_gpu_slice,
        stft_mel::{STFT_MEL_N_FFT, STFT_MEL_N_FREQS, StftMelParams},
        stft_mel_gpu_slice,
    },
    registry::KernelRegistry,
    tensor::GpuTensor,
};

fn make_cpu_registry() -> Result<KernelRegistry, Box<dyn std::error::Error>> {
    let device = Arc::new(CpuDevice::new());
    let registry = KernelRegistry::new(device)?;
    Ok(registry)
}

#[test]
fn test_self_hosted_suite_from_registry_resolves_all_kernels()
-> Result<(), Box<dyn std::error::Error>> {
    let registry = make_cpu_registry()?;
    let suite = registry.self_hosted_suite();
    let from_reg = SelfHostedKernelSuite::from_registry(&registry);
    assert_eq!(SelfHostedKernelSuite::TOTAL_LAZY_PIPELINES, 6);
    let _k0 = suite.gather_qmm_swiglu_kernel()?;
    let _k1 = from_reg.quantize_q8_1_kernel()?;
    let _k2 = from_reg.mmq_4bit_kernel()?;
    let _k3 = from_reg.mmq_4bit_bias_kernel()?;
    let _k4 = from_reg.gqa_decode_fp8_e4m3_kernel()?;
    let _k5 = from_reg.gqa_decode_bf16_kernel()?;
    assert!(from_reg.initialized_pipeline_count() >= 5);
    Ok(())
}

#[test]
fn test_kda_chunkwise_wy_and_recurrent_step_batch_gpu_execution()
-> Result<(), Box<dyn std::error::Error>> {
    let registry = make_cpu_registry()?;
    let wy_kernel = registry.kda_chunkwise_wy_kernel()?;
    let batch_kernel = registry.kda_recurrent_step_batch_kernel()?;

    let seq_len = 4usize;
    let total = seq_len * KDA_NUM_HEADS * KDA_HEAD_DIM;
    let q_host: Vec<f32> = (0..total)
        .map(|i| {
            f32::from(match u8::try_from(i % 7).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 0.05
                + 0.02
        })
        .collect();
    let k_host: Vec<f32> = (0..total)
        .map(|i| {
            f32::from(match u8::try_from(i % 5).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 0.05
                + 0.02
        })
        .collect();
    let v_host: Vec<f32> = (0..total)
        .map(|i| {
            f32::from(match u8::try_from(i % 11).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 0.04
                - 0.1
        })
        .collect();
    let g_host = vec![-0.1_f32; total];
    let beta_host = vec![0.25_f32; seq_len * KDA_NUM_HEADS];
    let state_len = KDA_NUM_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM;

    let q = GpuTensor::from_f32(
        Arc::clone(&registry.device),
        Shape::new(&[seq_len, KDA_NUM_HEADS * KDA_HEAD_DIM])?,
        &q_host,
    )?;
    let k = GpuTensor::from_f32(
        Arc::clone(&registry.device),
        Shape::new(&[seq_len, KDA_NUM_HEADS * KDA_HEAD_DIM])?,
        &k_host,
    )?;
    let v = GpuTensor::from_f32(
        Arc::clone(&registry.device),
        Shape::new(&[seq_len, KDA_NUM_HEADS * KDA_HEAD_DIM])?,
        &v_host,
    )?;
    let decay = GpuTensor::from_f32(
        Arc::clone(&registry.device),
        Shape::new(&[seq_len, KDA_NUM_HEADS * KDA_HEAD_DIM])?,
        &g_host,
    )?;
    let beta = GpuTensor::from_f32(
        Arc::clone(&registry.device),
        Shape::new(&[seq_len, KDA_NUM_HEADS])?,
        &beta_host,
    )?;
    let state = GpuTensor::alloc_f32(Arc::clone(&registry.device), Shape::new(&[state_len])?)?;
    let out = GpuTensor::alloc_f32(
        Arc::clone(&registry.device),
        Shape::new(&[seq_len, KDA_NUM_HEADS * KDA_HEAD_DIM])?,
    )?;

    let tensors = KdaTensors {
        q: &q,
        k: &k,
        v: &v,
        decay: &decay,
        beta: &beta,
        state: &state,
        out: &out,
    };
    kda_chunkwise_wy_gpu(wy_kernel, batch_kernel, &tensors, seq_len, 2)?;
    let out_vals = out.read_f32()?;
    assert!(out_vals.iter().all(|x| x.is_finite()));
    assert!(out_vals.iter().any(|&x| x.abs() > 1e-6));

    kda_recurrent_step_batch_gpu(batch_kernel, &tensors, 0)?;
    let step_vals = out.read_f32()?;
    assert!(step_vals.iter().all(|x| x.is_finite()));
    Ok(())
}

#[test]
fn test_mla_prefill_absorbed_and_expanded_crossover_gpu() -> Result<(), Box<dyn std::error::Error>>
{
    let registry = make_cpu_registry()?;
    let (_k_abs, _k_kvb, _k_exp) = registry.mla_prefill_absorbed_kernels()?;
    let kernels = compile_mla_prefill_absorbed_kernels(registry.device.as_ref())?;

    let kv_b_proj_len = MLA_KV_LORA_RANK * MLA_NUM_HEADS * MLA_HEAD_PROJ_STRIDE;
    let kv_b_proj_host = vec![0.01_f32; kv_b_proj_len];
    let kv_b_proj = GpuTensor::from_f32(
        Arc::clone(&registry.device),
        Shape::new(&[MLA_KV_LORA_RANK, MLA_NUM_HEADS * MLA_HEAD_PROJ_STRIDE])?,
        &kv_b_proj_host,
    )?;

    // 1. Short prompt (< 170 tokens) dispatches absorbed kernel
    let short_tokens = 2usize;
    let q_short_host = vec![0.05_f32; short_tokens * MLA_NUM_HEADS * MLA_QK_HEAD_DIM];
    let kv_short_host = vec![0.05_f32; short_tokens * MLA_LATENT_CACHE_DIM];
    let q_short = GpuTensor::from_f32(
        Arc::clone(&registry.device),
        Shape::new(&[short_tokens, MLA_NUM_HEADS * MLA_QK_HEAD_DIM])?,
        &q_short_host,
    )?;
    let kv_short = GpuTensor::from_f32(
        Arc::clone(&registry.device),
        Shape::new(&[short_tokens, MLA_LATENT_CACHE_DIM])?,
        &kv_short_host,
    )?;
    let out_short = GpuTensor::alloc_f32(
        Arc::clone(&registry.device),
        Shape::new(&[short_tokens, MLA_NUM_HEADS * MLA_V_HEAD_DIM])?,
    )?;
    mla_prefill_absorbed_gpu(
        &kernels,
        &q_short,
        &kv_short,
        &kv_b_proj,
        &out_short,
        0,
        short_tokens,
    )?;
    let short_vals = out_short.read_f32()?;
    assert!(short_vals.iter().all(|x| x.is_finite()));
    assert!(short_vals.iter().any(|&x| x.abs() > 1e-6));

    // 2. Long total_seq (>= 170 tokens) crosses over to expanded kernel
    let past_len = MLA_PREFILL_EXPANDED_CROSSOVER_TOKENS - 1;
    let num_tokens = 1usize;
    let total_seq = past_len + num_tokens;
    let q_long_host = vec![0.05_f32; num_tokens * MLA_NUM_HEADS * MLA_QK_HEAD_DIM];
    let kv_long_host = vec![0.05_f32; total_seq * MLA_LATENT_CACHE_DIM];
    let q_long = GpuTensor::from_f32(
        Arc::clone(&registry.device),
        Shape::new(&[num_tokens, MLA_NUM_HEADS * MLA_QK_HEAD_DIM])?,
        &q_long_host,
    )?;
    let kv_long = GpuTensor::from_f32(
        Arc::clone(&registry.device),
        Shape::new(&[total_seq, MLA_LATENT_CACHE_DIM])?,
        &kv_long_host,
    )?;
    let out_long = GpuTensor::alloc_f32(
        Arc::clone(&registry.device),
        Shape::new(&[num_tokens, MLA_NUM_HEADS * MLA_V_HEAD_DIM])?,
    )?;
    mla_prefill_absorbed_gpu(
        &kernels, &q_long, &kv_long, &kv_b_proj, &out_long, past_len, num_tokens,
    )?;
    let long_vals = out_long.read_f32()?;
    assert!(long_vals.iter().all(|x| x.is_finite()));
    assert!(long_vals.iter().any(|&x| x.abs() > 1e-6));
    Ok(())
}

#[test]
fn test_multimodal_and_mrope_gpu_slice_helpers() -> Result<(), Box<dyn std::error::Error>> {
    let registry = make_cpu_registry()?;

    // 1. image_patchify_gpu_slice
    let img_params = ImagePatchifyParams::new_2d(
        14,
        14,
        14,
        14,
        1.0 / 255.0,
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5],
    );
    let in_rgb8 = vec![192_u8; 14 * 14 * 3];
    let mut patches = vec![0.0_f32; 3 * 14 * 14];
    image_patchify_gpu_slice(
        &registry.device,
        registry.image_patchify_bilinear.as_ref(),
        &in_rgb8,
        &img_params,
        14,
        1,
        &mut patches,
    )?;
    assert!(patches.iter().all(|x| x.is_finite()));

    // 2. pixel_unshuffle_gpu_slice
    let patch_in: Vec<f32> = (0u16..16u16).map(|i| f32::from(i + 1)).collect();
    let mut merged = vec![0.0_f32; 16];
    pixel_unshuffle_gpu_slice(
        &registry.device,
        registry.pixel_unshuffle.as_ref(),
        &patch_in,
        &mut merged,
        (4, 4, 2),
        PixelUnshuffleReduce::None,
    )?;
    assert_eq!(merged, patch_in);

    // 3. stft_mel_gpu_slice
    let n_mels = 4u32;
    let stft_params = StftMelParams {
        num_samples: STFT_MEL_N_FFT,
        num_frames: 1,
        n_fft: STFT_MEL_N_FFT,
        n_freqs: STFT_MEL_N_FREQS,
        hop_length: 160,
        window_size: 400,
        n_mels,
        pad: 0,
    };
    let pcm = vec![0.25_f32; STFT_MEL_N_FFT as usize];
    let mel_filters = vec![0.5_f32; (n_mels * STFT_MEL_N_FREQS) as usize];
    let mut mel_out = vec![0.0_f32; n_mels as usize];
    stft_mel_gpu_slice(
        &registry.device,
        registry.stft_mel.as_ref(),
        &pcm,
        &mel_filters,
        &stft_params,
        &mut mel_out,
    )?;
    assert!(mel_out.iter().all(|x| x.is_finite()));

    // 4. mrope_interleaved_gpu_slice & mrope_neox_gpu_slice
    let mrope_positions = [[1u32, 2u32, 3u32]];
    let mrope_section = [16u32, 24u32, 24u32];
    let mut x_interleaved = vec![1.0_f32; 128];
    mrope_interleaved_gpu_slice(
        &registry.device,
        registry.mrope_interleaved.as_ref(),
        &mut x_interleaved,
        (1, 1, 128),
        &mrope_positions,
        mrope_section,
    )?;
    assert!(x_interleaved.iter().all(|x| x.is_finite()));

    let mut x_neox = vec![1.0_f32; 128];
    mrope_neox_gpu_slice(
        &registry.device,
        registry.mrope_neox.as_ref(),
        &mut x_neox,
        (1, 1, 128),
        &mrope_positions,
        mrope_section,
    )?;
    assert!(x_neox.iter().all(|x| x.is_finite()));
    Ok(())
}
