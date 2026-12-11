//! STFT and Mel filterbank parity tests: GPU (WGSL) vs CPU reference.

use flm_common::Shape;
use flm_ops::{
    kernels::stft_mel::{
        MelScale, STFT_MEL_N_FFT, StftMelParams, create_mel_filterbank, stft_mel_cpu, stft_mel_gpu,
    },
    tensor::GpuTensor,
};
use flm_testkit::tolerance::assert_rel_l2;

use super::setup_env;

const SAMPLE_RATE: u32 = 16000;
const SAMPLE_RATE_F32: f32 = 16000.0;
const N_FFT: usize = STFT_MEL_N_FFT as usize;
const N_MELS_80: usize = 80;
const N_MELS_128: usize = 128;
const HOP_LENGTH: usize = 160;
const WINDOW_SIZE: usize = 400;
const F_MIN: f32 = 0.0;
const F_MAX: f32 = 8000.0;
const TWO_PI: f32 = 2.0 * std::f32::consts::PI;
const TOL_STFT_MEL: f64 = 1e-3;

fn assert_stft_mel_parity(gpu_result: &[f32], cpu_out: &[f32], tol: f64) {
    let cpu_linear: Vec<f32> = cpu_out.iter().map(|&x| 10.0f32.powf(x)).collect();
    let gpu_linear: Vec<f32> = gpu_result.iter().map(|&x| 10.0f32.powf(x)).collect();
    assert_rel_l2(&gpu_linear, &cpu_linear, tol);
}

fn idx_to_f32(idx: usize) -> f32 {
    let hi = match u16::try_from(idx.div_euclid(1024)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let lo = match u16::try_from(idx.rem_euclid(1024)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    f32::from(hi) * 1024.0 + f32::from(lo)
}

fn generate_sine_wave(freq_hz: f32, duration_samples: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(duration_samples);
    for i in 0..duration_samples {
        let t = idx_to_f32(i) / SAMPLE_RATE_F32;
        out.push((TWO_PI * freq_hz * t).sin());
    }
    out
}

fn generate_chirp(f0: f32, f1: f32, duration_samples: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(duration_samples);
    let duration_sec = idx_to_f32(duration_samples) / SAMPLE_RATE_F32;
    let beta = (f1 - f0) / duration_sec;
    for i in 0..duration_samples {
        let t = idx_to_f32(i) / SAMPLE_RATE_F32;
        let phase = TWO_PI * (f0 * t + 0.5 * beta * t * t);
        out.push(phase.sin());
    }
    out
}

#[test]
fn test_stft_mel_sine_wave_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };

    let duration_samples = 1600usize;
    let num_frames = (duration_samples - WINDOW_SIZE).div_euclid(HOP_LENGTH) + 1;
    let audio = generate_sine_wave(440.0, duration_samples);
    let mel_filters = create_mel_filterbank(
        SAMPLE_RATE,
        N_FFT,
        N_MELS_80,
        F_MIN,
        F_MAX,
        MelScale::Slaney,
    );

    let params = StftMelParams::new(
        match u32::try_from(duration_samples).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(num_frames).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(HOP_LENGTH).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(WINDOW_SIZE).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(N_MELS_80).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
    );

    let mut cpu_out = vec![0.0f32; num_frames * N_MELS_80];
    stft_mel_cpu(&audio, &mel_filters, &params, &mut cpu_out)
        .expect("CPU STFT Mel computation succeeded");

    let audio_gpu = GpuTensor::from_f32(ctx.clone(), Shape::from([audio.len()]), &audio)
        .expect("audio GPU tensor creation");
    let filters_gpu =
        GpuTensor::from_f32(ctx.clone(), Shape::from([mel_filters.len()]), &mel_filters)
            .expect("filters GPU tensor creation");
    let out_gpu = GpuTensor::alloc_f32(ctx, Shape::from([cpu_out.len()]))
        .expect("output mel GPU tensor allocation");

    stft_mel_gpu(
        reg.stft_mel.as_ref(),
        &audio_gpu,
        &filters_gpu,
        &out_gpu,
        &params,
    )
    .expect("GPU STFT Mel dispatch succeeded");

    let gpu_result = out_gpu.read_f32().expect("read GPU output");

    assert_stft_mel_parity(&gpu_result, &cpu_out, TOL_STFT_MEL);

    // Verify reasonable energy in 440 Hz bin
    let mid_frame = num_frames.div_euclid(2);
    let frame_start = mid_frame * N_MELS_80;
    let frame = &cpu_out[frame_start..frame_start + N_MELS_80];
    let max_bin = frame
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(idx, _)| idx)
        .expect("non-empty frame");
    // 440 Hz maps to mel bin 11 in 80-mel Slaney scale
    assert_eq!(max_bin, 11, "peak mel bin for 440 Hz should be 11");
}

#[test]
fn test_stft_mel_chirp_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };

    let duration_samples = 3200usize;
    let num_frames = (duration_samples - WINDOW_SIZE).div_euclid(HOP_LENGTH) + 1;
    let audio = generate_chirp(100.0, 4000.0, duration_samples);
    let mel_filters = create_mel_filterbank(
        SAMPLE_RATE,
        N_FFT,
        N_MELS_128,
        F_MIN,
        F_MAX,
        MelScale::Slaney,
    );

    let params = StftMelParams::new(
        match u32::try_from(duration_samples).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(num_frames).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(HOP_LENGTH).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(WINDOW_SIZE).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(N_MELS_128).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
    );

    let mut cpu_out = vec![0.0f32; num_frames * N_MELS_128];
    stft_mel_cpu(&audio, &mel_filters, &params, &mut cpu_out)
        .expect("CPU STFT Mel computation succeeded");

    let audio_gpu = GpuTensor::from_f32(ctx.clone(), Shape::from([audio.len()]), &audio)
        .expect("audio GPU tensor creation");
    let filters_gpu =
        GpuTensor::from_f32(ctx.clone(), Shape::from([mel_filters.len()]), &mel_filters)
            .expect("filters GPU tensor creation");
    let out_gpu = GpuTensor::alloc_f32(ctx, Shape::from([cpu_out.len()]))
        .expect("output mel GPU tensor allocation");

    stft_mel_gpu(
        reg.stft_mel.as_ref(),
        &audio_gpu,
        &filters_gpu,
        &out_gpu,
        &params,
    )
    .expect("GPU STFT Mel dispatch succeeded");

    let gpu_result = out_gpu.read_f32().expect("read GPU output");

    assert_stft_mel_parity(&gpu_result, &cpu_out, TOL_STFT_MEL);
}

#[test]
fn test_stft_mel_htk_scale_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };

    let duration_samples = 1600usize;
    let num_frames = (duration_samples - WINDOW_SIZE).div_euclid(HOP_LENGTH) + 1;
    let audio = generate_sine_wave(1000.0, duration_samples);
    let mel_filters =
        create_mel_filterbank(SAMPLE_RATE, N_FFT, N_MELS_80, F_MIN, F_MAX, MelScale::Htk);

    let params = StftMelParams::new(
        match u32::try_from(duration_samples).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(num_frames).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(HOP_LENGTH).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(WINDOW_SIZE).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        match u32::try_from(N_MELS_80).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
    );

    let mut cpu_out = vec![0.0f32; num_frames * N_MELS_80];
    stft_mel_cpu(&audio, &mel_filters, &params, &mut cpu_out)
        .expect("CPU STFT Mel computation succeeded");

    let audio_gpu = GpuTensor::from_f32(ctx.clone(), Shape::from([audio.len()]), &audio)
        .expect("audio GPU tensor creation");
    let filters_gpu =
        GpuTensor::from_f32(ctx.clone(), Shape::from([mel_filters.len()]), &mel_filters)
            .expect("filters GPU tensor creation");
    let out_gpu = GpuTensor::alloc_f32(ctx, Shape::from([cpu_out.len()]))
        .expect("output mel GPU tensor allocation");

    stft_mel_gpu(
        reg.stft_mel.as_ref(),
        &audio_gpu,
        &filters_gpu,
        &out_gpu,
        &params,
    )
    .expect("GPU STFT Mel dispatch succeeded");

    let gpu_result = out_gpu.read_f32().expect("read GPU output");

    assert_stft_mel_parity(&gpu_result, &cpu_out, TOL_STFT_MEL);
}
