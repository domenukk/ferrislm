// verification-level: V5
//! Integration tests for `L152.E.5`: In-place zero-copy polyphase Blackman-sinc audio resampling
//! buffer reuse (`AudioSincResamplerScratch` / `SincResamplerWorkspace`, `resample_sinc_to_16khz_in_place`,
//! and `decode_audio_to_16khz_mono_f32_in_place`).
#![forbid(unsafe_code)]
#![cfg(test)]

use flm_model::modules::audio::{
    AudioSincResamplerScratch, SINC_FILTER_TAPS, SincResamplerWorkspace,
    TARGET_AUDIO_SAMPLE_RATE_HZ, decode_audio_to_16khz_mono_f32,
    decode_audio_to_16khz_mono_f32_in_place, resample_sinc_to_16khz,
    resample_sinc_to_16khz_in_place,
};

const SAMPLE_RATE_48KHZ: u32 = 48_000;
const SAMPLE_RATE_44_1KHZ: u32 = 44_100;
const SAMPLE_RATE_24KHZ: u32 = 24_000;
const SAMPLE_RATE_16KHZ: u32 = TARGET_AUDIO_SAMPLE_RATE_HZ;
const SAMPLE_RATE_8KHZ: u32 = 8_000;

const RATE_HUNDREDS_48KHZ: u16 = 480;
const RATE_HUNDREDS_44_1KHZ: u16 = 441;
const RATE_HUNDREDS_24KHZ: u16 = 240;
const RATE_HUNDREDS_16KHZ: u16 = 160;
const RATE_HUNDREDS_8KHZ: u16 = 80;
const RATE_HUNDREDS_SCALE: f32 = 100.0;

const CHUNK_DURATION_DIVISOR_100MS: u16 = 10;
const CONSECUTIVE_CHUNKS_COUNT: u16 = 10;
const MAX_INPUT_SAMPLES_48KHZ_100MS: usize = 4_800;
const EXPECTED_OUTPUT_SAMPLES_16KHZ_100MS: usize = 1_600;

const TONE_FREQ_PRIMARY_HZ: f32 = 440.0;
const TONE_FREQ_SECONDARY_HZ: f32 = 880.0;
const TONE_FREQ_TERTIARY_HZ: f32 = 1_320.0;
const TONE_AMP_PRIMARY: f32 = 0.45;
const TONE_AMP_SECONDARY: f32 = 0.30;
const TONE_AMP_TERTIARY: f32 = 0.15;
const CHUNK_PHASE_STEP_RAD: f32 = 0.37;
const TWO_PI: f32 = 2.0 * std::f32::consts::PI;

const WAV_HEADER_SIZE_BYTES: usize = 44;
const WAV_RIFF_HEADER_EXTRA_BYTES: u32 = 36;
const WAV_FMT_CHUNK_SIZE: u32 = 16;
const WAV_FORMAT_PCM: u16 = 1;
const WAV_MONO_CHANNELS: u16 = 1;
const WAV_BITS_PER_SAMPLE_16: u16 = 16;
const WAV_BYTES_PER_SAMPLE_16: u16 = 2;
const PCM_I16_SCALE: f32 = 32_767.0;

fn synthesize_test_chunk(rate_hundreds_hz: u16, num_samples: u16, chunk_index: u16) -> Vec<f32> {
    let sample_rate_f32 = f32::from(rate_hundreds_hz) * RATE_HUNDREDS_SCALE;
    let phase_offset = f32::from(chunk_index) * CHUNK_PHASE_STEP_RAD;
    let mut pcm = Vec::with_capacity(usize::from(num_samples));
    for sample_idx in 0..num_samples {
        let t = f32::from(sample_idx) / sample_rate_f32;
        let s1 = TONE_AMP_PRIMARY * (TWO_PI * TONE_FREQ_PRIMARY_HZ * t + phase_offset).sin();
        let s2 = TONE_AMP_SECONDARY * (TWO_PI * TONE_FREQ_SECONDARY_HZ * t - phase_offset).cos();
        let s3 = TONE_AMP_TERTIARY * (TWO_PI * TONE_FREQ_TERTIARY_HZ * t + phase_offset).sin();
        pcm.push(s1 + s2 + s3);
    }
    pcm
}

fn build_pcm16_wav_from_samples(sample_rate_hz: u32, samples: &[f32]) -> Vec<u8> {
    let data_bytes_usize = samples.len() * usize::from(WAV_BYTES_PER_SAMPLE_16);
    let Ok(data_bytes_len) = u32::try_from(data_bytes_usize) else {
        return Vec::new();
    };
    let riff_size = WAV_RIFF_HEADER_EXTRA_BYTES.saturating_add(data_bytes_len);
    let byte_rate = sample_rate_hz * u32::from(WAV_MONO_CHANNELS * WAV_BYTES_PER_SAMPLE_16);
    let block_align = WAV_MONO_CHANNELS * WAV_BYTES_PER_SAMPLE_16;

    let mut wav = Vec::with_capacity(WAV_HEADER_SIZE_BYTES + data_bytes_usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&WAV_FMT_CHUNK_SIZE.to_le_bytes());
    wav.extend_from_slice(&WAV_FORMAT_PCM.to_le_bytes());
    wav.extend_from_slice(&WAV_MONO_CHANNELS.to_le_bytes());
    wav.extend_from_slice(&sample_rate_hz.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&WAV_BITS_PER_SAMPLE_16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes_len.to_le_bytes());

    for &sample in samples {
        let scaled = (sample * PCM_I16_SCALE).round();
        let quantized: i16 = if scaled >= 0.0_f32 {
            let mut acc: i16 = 0;
            let step: i16 = 256;
            while f32::from(acc) + f32::from(step) <= scaled && acc < i16::MAX - step {
                acc += step;
            }
            while f32::from(acc) + 1.0_f32 <= scaled && acc < i16::MAX {
                acc += 1;
            }
            acc
        } else {
            let mut acc: i16 = 0;
            let step: i16 = 256;
            while f32::from(acc) - f32::from(step) >= scaled && acc > i16::MIN + step {
                acc -= step;
            }
            while f32::from(acc) - 1.0_f32 >= scaled && acc > i16::MIN {
                acc -= 1;
            }
            acc
        };
        wav.extend_from_slice(&quantized.to_le_bytes());
    }
    wav
}

#[test]
fn test_in_place_resampling_bit_identical_across_multiple_sample_rates() {
    let rate_cases: [(u32, u16); 5] = [
        (SAMPLE_RATE_48KHZ, RATE_HUNDREDS_48KHZ),
        (SAMPLE_RATE_44_1KHZ, RATE_HUNDREDS_44_1KHZ),
        (SAMPLE_RATE_24KHZ, RATE_HUNDREDS_24KHZ),
        (SAMPLE_RATE_16KHZ, RATE_HUNDREDS_16KHZ),
        (SAMPLE_RATE_8KHZ, RATE_HUNDREDS_8KHZ),
    ];

    let mut scratch = SincResamplerWorkspace::with_capacity(
        MAX_INPUT_SAMPLES_48KHZ_100MS,
        EXPECTED_OUTPUT_SAMPLES_16KHZ_100MS,
    );
    let mut vec_scratch: Vec<f32> = Vec::with_capacity(EXPECTED_OUTPUT_SAMPLES_16KHZ_100MS);

    for (rate_idx, &(sample_rate_hz, rate_hundreds_hz)) in rate_cases.iter().enumerate() {
        let num_samples_100ms = rate_hundreds_hz * CHUNK_DURATION_DIVISOR_100MS;
        let rate_tag = u16::try_from(rate_idx).expect("rate_idx fits in u16");
        let input_pcm = synthesize_test_chunk(rate_hundreds_hz, num_samples_100ms, rate_tag);

        let reference = resample_sinc_to_16khz(&input_pcm, sample_rate_hz);
        assert_eq!(
            reference.len(),
            EXPECTED_OUTPUT_SAMPLES_16KHZ_100MS,
            "unexpected output length at sample rate {sample_rate_hz}"
        );

        // Pass 1 with workspace (populates cached Blackman-sinc filter table for sample_rate_hz)
        let resampled_ws_pass1 =
            resample_sinc_to_16khz_in_place(&input_pcm, sample_rate_hz, &mut scratch);
        assert_eq!(resampled_ws_pass1.len(), reference.len());
        for (sample_idx, (&got, &expected)) in
            resampled_ws_pass1.iter().zip(reference.iter()).enumerate()
        {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "workspace pass 1 bit mismatch at rate={sample_rate_hz} Hz, sample={sample_idx}: got={got} ({:#010x}), expected={expected} ({:#010x})",
                got.to_bits(),
                expected.to_bits()
            );
        }

        // Pass 2 with workspace (reuses cached Blackman-sinc filter table for sample_rate_hz)
        let resampled_ws_pass2 =
            resample_sinc_to_16khz_in_place(&input_pcm, sample_rate_hz, &mut scratch);
        assert_eq!(resampled_ws_pass2.len(), reference.len());
        for (sample_idx, (&got, &expected)) in
            resampled_ws_pass2.iter().zip(reference.iter()).enumerate()
        {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "workspace pass 2 bit mismatch at rate={sample_rate_hz} Hz, sample={sample_idx}: got={got} ({:#010x}), expected={expected} ({:#010x})",
                got.to_bits(),
                expected.to_bits()
            );
        }

        // In-place into caller-provided Vec<f32>
        let resampled_vec =
            resample_sinc_to_16khz_in_place(&input_pcm, sample_rate_hz, &mut vec_scratch);
        assert_eq!(resampled_vec.len(), reference.len());
        for (sample_idx, (&got, &expected)) in
            resampled_vec.iter().zip(reference.iter()).enumerate()
        {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "vec target bit mismatch at rate={sample_rate_hz} Hz, sample={sample_idx}: got={got} ({:#010x}), expected={expected} ({:#010x})",
                got.to_bits(),
                expected.to_bits()
            );
        }
    }
}

#[test]
fn test_zero_buffer_reallocations_across_10_consecutive_audio_chunks() {
    let num_samples_48khz_100ms = RATE_HUNDREDS_48KHZ * CHUNK_DURATION_DIVISOR_100MS;
    let mut scratch = AudioSincResamplerScratch::with_capacity(
        MAX_INPUT_SAMPLES_48KHZ_100MS,
        EXPECTED_OUTPUT_SAMPLES_16KHZ_100MS,
    );
    let mut reusable_vec: Vec<f32> = Vec::with_capacity(EXPECTED_OUTPUT_SAMPLES_16KHZ_100MS);

    // Warm up filter tap table on chunk 0 and capture buffer pointers & capacities
    let warmup_chunk = synthesize_test_chunk(RATE_HUNDREDS_48KHZ, num_samples_48khz_100ms, 0);
    let warmup_out =
        resample_sinc_to_16khz_in_place(&warmup_chunk, SAMPLE_RATE_48KHZ, &mut scratch);
    assert_eq!(warmup_out.len(), EXPECTED_OUTPUT_SAMPLES_16KHZ_100MS);

    let initial_output_ptr = scratch.output_ptr();
    let initial_output_cap = scratch.output_capacity();
    let initial_taps_ptr = scratch.cached_taps_ptr();
    let initial_taps_cap = scratch.cached_taps_capacity();
    let initial_realloc_count = scratch.output_reallocations();

    assert_eq!(initial_realloc_count, 0);
    assert!(initial_output_cap >= EXPECTED_OUTPUT_SAMPLES_16KHZ_100MS);
    assert!(initial_taps_cap >= EXPECTED_OUTPUT_SAMPLES_16KHZ_100MS * SINC_FILTER_TAPS);

    let initial_vec_ptr = reusable_vec.as_ptr();
    let initial_vec_cap = reusable_vec.capacity();

    for chunk_idx in 0..CONSECUTIVE_CHUNKS_COUNT {
        let chunk_pcm =
            synthesize_test_chunk(RATE_HUNDREDS_48KHZ, num_samples_48khz_100ms, chunk_idx + 1);
        let expected = resample_sinc_to_16khz(&chunk_pcm, SAMPLE_RATE_48KHZ);

        let resampled_scratch =
            resample_sinc_to_16khz_in_place(&chunk_pcm, SAMPLE_RATE_48KHZ, &mut scratch);
        assert_eq!(resampled_scratch.len(), expected.len());
        assert_eq!(
            resampled_scratch.as_ptr(),
            initial_output_ptr,
            "output_pcm reallocated on chunk {chunk_idx}"
        );
        for (i, (&got, &exp)) in resampled_scratch.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "chunk {chunk_idx} sample {i} bit mismatch in scratch reuse"
            );
        }
        assert_eq!(
            scratch.output_capacity(),
            initial_output_cap,
            "output_pcm capacity changed on chunk {chunk_idx}"
        );
        assert_eq!(
            scratch.cached_taps_ptr(),
            initial_taps_ptr,
            "cached_taps reallocated on chunk {chunk_idx}"
        );
        assert_eq!(
            scratch.cached_taps_capacity(),
            initial_taps_cap,
            "cached_taps capacity changed on chunk {chunk_idx}"
        );
        assert_eq!(
            scratch.output_reallocations(),
            initial_realloc_count,
            "unexpected output_pcm reallocation recorded on chunk {chunk_idx}"
        );

        let resampled_vec =
            resample_sinc_to_16khz_in_place(&chunk_pcm, SAMPLE_RATE_48KHZ, &mut reusable_vec);
        assert_eq!(resampled_vec.as_ptr(), initial_vec_ptr);
        for (i, (&got, &exp)) in resampled_vec.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "chunk {chunk_idx} sample {i} bit mismatch in Vec reuse"
            );
        }
        assert_eq!(reusable_vec.capacity(), initial_vec_cap);
    }
}

#[test]
fn test_wav_decode_in_place_reuses_workspace_across_10_turns() {
    let num_samples_24khz_100ms = RATE_HUNDREDS_24KHZ * CHUNK_DURATION_DIVISOR_100MS;
    let mut scratch = AudioSincResamplerScratch::with_capacity(
        usize::from(num_samples_24khz_100ms),
        EXPECTED_OUTPUT_SAMPLES_16KHZ_100MS,
    );

    let warmup_pcm = synthesize_test_chunk(RATE_HUNDREDS_24KHZ, num_samples_24khz_100ms, 0);
    let warmup_wav = build_pcm16_wav_from_samples(SAMPLE_RATE_24KHZ, &warmup_pcm);
    let warmup_decoded = decode_audio_to_16khz_mono_f32_in_place(&warmup_wav, &mut scratch)
        .expect("warmup WAV decode in place");
    assert_eq!(warmup_decoded.len(), EXPECTED_OUTPUT_SAMPLES_16KHZ_100MS);

    let initial_out_ptr = scratch.output_ptr();
    let initial_out_cap = scratch.output_capacity();
    let initial_reallocs = scratch.output_reallocations();

    for turn_idx in 0..CONSECUTIVE_CHUNKS_COUNT {
        let turn_pcm =
            synthesize_test_chunk(RATE_HUNDREDS_24KHZ, num_samples_24khz_100ms, turn_idx + 1);
        let turn_wav = build_pcm16_wav_from_samples(SAMPLE_RATE_24KHZ, &turn_pcm);
        let expected = decode_audio_to_16khz_mono_f32(&turn_wav).expect("reference WAV decode");
        let got = decode_audio_to_16khz_mono_f32_in_place(&turn_wav, &mut scratch)
            .expect("in-place WAV decode");

        assert_eq!(got.len(), expected.len());
        assert_eq!(got.as_ptr(), initial_out_ptr);
        for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "WAV turn {turn_idx} sample {i} bit mismatch"
            );
        }
        assert_eq!(scratch.output_capacity(), initial_out_cap);
        assert_eq!(scratch.output_reallocations(), initial_reallocs);
    }
}
