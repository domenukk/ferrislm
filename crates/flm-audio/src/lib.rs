//! Pure-Rust neural speech synthesis, RVQ audio vocoder, and polyphase sinc resampler for
//! `ferrisLM`.
//!
//! Default features (`default = []`) are 100% GPU-free and run identically across desktop, mobile
//! (iOS/Android), and WebAssembly (`wasm32-unknown-unknown`) without subprocesses or native C
//! codecs. Enable the opt-in `gpu`, `wgpu` (Vulkan/Metal/DX12/browser WebGPU), or `vulkan`
//! features to accelerate `Mimi` `SEANet` and `RVQ` waveform decoding via `gpu-compute` +
//! `wgsl-tmpl`.

#[cfg(feature = "gpu")]
include!(concat!(env!("OUT_DIR"), "/shader.rs"));

pub mod audio_resampler;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod liquid_codec;
pub mod pocket_tts;
pub mod qwen3_tts;
pub mod rvq_codec;
pub mod tensors;

pub use audio_resampler::{
    AudioSpeechDecoder, DEFAULT_SPEECH_DECODER_SAMPLE_RATE_HZ, TARGET_AUDIO_SAMPLE_RATE_HZ,
    resample_sinc_to_16khz,
};
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
pub use gpu::create_default_wgpu_device;
#[cfg(feature = "gpu")]
pub use gpu::{GpuRvqVocoder, GpuSeanetDecoder};
pub use liquid_codec::{
    LIQUID_CODEC_CODEBOOK_SIZE, LIQUID_CODEC_EOS_CODE, LIQUID_CODEC_FRAME_SAMPLES,
    LIQUID_CODEC_FSQ_LEVELS, LIQUID_CODEC_HOP_LENGTH, LIQUID_CODEC_N_FFT,
    LIQUID_CODEC_NUM_QUANTIZERS, LIQUID_CODEC_QUANTIZER_DIM, LIQUID_CODEC_SAMPLE_RATE_HZ,
    LIQUID_CODEC_STFT_FRAME_STACK, LIQUID_CODEC_WIN_LENGTH, LiquidCodecConfig, LiquidCodecDecoder,
    MultiCodebookFsqDequantizer, dequantize_fsq_code, fsq_codebook_size, istft_log_mag_unit_phase,
    quantize_fsq_vector,
};
pub use pocket_tts::{
    PocketTtsModel, encode_wav_pcm16_mono, quantize_pcm16_sample, quantize_pcm16_scaled,
};
pub use qwen3_tts::{
    QWEN3_TTS_ACOUSTIC_CODEBOOK_SIZE, QWEN3_TTS_FRAME_SAMPLES, QWEN3_TTS_LATENT_DIM,
    QWEN3_TTS_NUM_QUANTIZERS, QWEN3_TTS_PRE_UPSAMPLE_RATIOS, QWEN3_TTS_SAMPLE_RATE_HZ,
    QWEN3_TTS_SEMANTIC_CODEBOOK_SIZE, QWEN3_TTS_UPSAMPLE_RATES, Qwen3TtsCodecDecoder,
    Qwen3TtsConfig,
};
pub use rvq_codec::{
    DISCRETE_AUDIO_BOS_TAG, DISCRETE_AUDIO_EOS_TAG, format_discrete_audio_tokens,
    parse_discrete_audio_tokens,
};
pub use tensors::{load_tensor_as_f32, vec_dot_f32_cpu};
