//! On-disk `SafeTensors` checkpoint loaders for `--tts-model` (`LiquidCodecDecoder` /
//! `Qwen3TtsCodecDecoder`) and `--image-model` (`MotFlowMatchingImageGenerator` /
//! `VqImageTokenDecoder`) (`Track L208.B`).

#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_audio::{LiquidCodecDecoder, PocketTtsModel, Qwen3TtsCodecDecoder};
use flm_common::{Error, Result};
use flm_model::vision::{
    ImageGeneratorBackend, MotFlowMatchingConfig, MotFlowMatchingImageGenerator,
    VqImageDecoderConfig, VqImageTokenDecoder,
};
use flm_safetensors::SafeTensors;

const MODEL_SAFETENSORS_FILENAME: &str = "model.safetensors";
const AUDIO_TOKENIZER_SUBDIR: &str = "audio_tokenizer";
const SPEECH_TOKENIZER_SUBDIR: &str = "speech_tokenizer";

const LIQUID_LEGACY_MARKER: &str = "fsq.out_proj.0.weight";
const QWEN3_LEGACY_MARKER: &str = "rvq.codebook.0.weight";
const MOT_MARKER_TIMESTEP_FC1: &str = "timestep_embedder.fc1.weight";
const MOT_MARKER_FM_HEAD_CONV1: &str = "fm_head.conv1.weight";
const VQ_MARKER_CODEBOOK: &str = "vq_decoder.codebook.weight";
const VQ_MARKER_PATCH_PROJ: &str = "vq_decoder.patch_proj.weight";
const VQ_MARKER_UPSAMPLE_PROJ: &str = "vq_decoder.upsample_proj.weight";

/// Loaded neural TTS speech codec ready to mount onto [`crate::state::AppState`].
#[derive(Debug, Clone)]
pub enum LoadedTtsCodec {
    /// `LiquidAI/LFM3-Omni` 24 kHz `FSQ` + `LFM` + `iSTFT` audio codec.
    Liquid(Arc<LiquidCodecDecoder>),
    /// `Qwen/Qwen3-TTS-12Hz` 24 kHz 16-quantizer `RVQ` + `BigVGAN` waveform codec.
    Qwen3Tts(Arc<Qwen3TtsCodecDecoder>),
    /// `PocketTTS` neural speech synthesizer.
    PocketTts(Arc<PocketTtsModel>),
}

impl LoadedTtsCodec {
    /// Human-readable codec label for startup banners and diagnostics.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::Liquid(_) => "liquid-codec (24kHz)",
            Self::Qwen3Tts(_) => "qwen3-tts-12hz (24kHz)",
            Self::PocketTts(_) => "pocket-tts (24kHz)",
        }
    }
}

/// Loaded neural image generator or discrete VQ visual-token decoder ready to mount onto
/// [`crate::state::AppState`].
#[derive(Debug, Clone)]
pub enum LoadedImageModel {
    /// Flow-matching / text-to-image generator backing `/v1/images/{generations,edits}` and chat image output.
    Generator(Arc<dyn ImageGeneratorBackend>),
    /// Discrete visual-token decoder backing `modalities: ["text", "image"]`.
    VqDecoder(Arc<VqImageTokenDecoder>),
}

impl LoadedImageModel {
    /// Human-readable image backend label for startup banners and diagnostics.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::Generator(_) => "mot-flow-matching-image-generator",
            Self::VqDecoder(_) => "vq-image-token-decoder",
        }
    }
}

fn resolve_candidate_safetensors(path: &Path, subdirs: &[&str]) -> Option<PathBuf> {
    if path.is_file() {
        return Some(path.to_path_buf());
    }
    let direct = path.join(MODEL_SAFETENSORS_FILENAME);
    if direct.is_file() {
        return Some(direct);
    }
    for sub in subdirs {
        let nested = path.join(sub).join(MODEL_SAFETENSORS_FILENAME);
        if nested.is_file() {
            return Some(nested);
        }
    }
    None
}

fn infer_liquid_legacy_config(st: &SafeTensors) -> Result<flm_audio::LiquidCodecConfig> {
    let mut cfg = flm_audio::LiquidCodecConfig::lfm3_omni_2b();
    let fsq_desc = st.desc(LIQUID_LEGACY_MARKER).ok_or_else(|| {
        Error::Tensor(format!(
            "Missing '{LIQUID_LEGACY_MARKER}' in LiquidCodec archive"
        ))
    })?;
    let [q_dim, _fsq_dim] = fsq_desc.shape.as_slice() else {
        return Err(Error::InvalidShape(format!(
            "Invalid shape {:?} for '{LIQUID_LEGACY_MARKER}'",
            fsq_desc.shape.as_slice()
        )));
    };
    cfg.quantizer_dim = *q_dim;
    if let Some(in_desc) = st.desc("decoder.in_proj.weight")
        && let [h_dim, _, _] = in_desc.shape.as_slice()
    {
        cfg.hidden_dim = *h_dim;
    }
    let mut conv_count = 0usize;
    while st
        .desc(&format!("decoder.conv.{conv_count}.weight"))
        .is_some()
    {
        if conv_count == 0
            && let Some(cd) = st.desc("decoder.conv.0.weight")
            && let [_, k, _] = cd.shape.as_slice()
        {
            cfg.kernel_size = *k;
        }
        conv_count = conv_count.saturating_add(1);
    }
    cfg.num_conv_layers = conv_count;
    Ok(cfg)
}

fn infer_qwen3_legacy_config(st: &SafeTensors) -> Result<flm_audio::Qwen3TtsConfig> {
    let mut cfg = flm_audio::Qwen3TtsConfig::custom_voice_1_7b();
    let cb0 = st.desc(QWEN3_LEGACY_MARKER).ok_or_else(|| {
        Error::Tensor(format!(
            "Missing '{QWEN3_LEGACY_MARKER}' in Qwen3Tts archive"
        ))
    })?;
    let [sem_vocab, latent_dim] = cb0.shape.as_slice() else {
        return Err(Error::InvalidShape(format!(
            "Invalid shape {:?} for '{QWEN3_LEGACY_MARKER}'",
            cb0.shape.as_slice()
        )));
    };
    cfg.semantic_codebook_size = *sem_vocab;
    cfg.latent_dim = *latent_dim;
    if let Some(cb1) = st.desc("rvq.codebook.1.weight")
        && let [ac_vocab, _] = cb1.shape.as_slice()
    {
        cfg.acoustic_codebook_size = *ac_vocab;
    }
    if let Some(in_desc) = st.desc("decoder.in_conv.weight")
        && let [init_ch, _, _] = in_desc.shape.as_slice()
    {
        cfg.initial_channels = *init_ch;
    }
    Ok(cfg)
}

/// Auto-detect and load a real TTS speech codec (`LiquidCodecDecoder` or `Qwen3TtsCodecDecoder`)
/// from a `SafeTensors` checkpoint file or model directory (`--tts-model <PATH>`).
///
/// # Errors
/// Returns [`Error`] if the path does not exist, contains an unrecognized checkpoint layout, or
/// fails strict tensor validation.
pub fn load_tts_codec_from_path(path: &Path) -> Result<LoadedTtsCodec> {
    let st_path = resolve_candidate_safetensors(
        path,
        &[AUDIO_TOKENIZER_SUBDIR, SPEECH_TOKENIZER_SUBDIR],
    )
    .ok_or_else(|| {
        Error::Config(format!(
            "No SafeTensors audio codec checkpoint found at '{}' (checked model.safetensors, audio_tokenizer/, speech_tokenizer/)",
            path.display()
        ))
    })?;
    let st = SafeTensors::open(&st_path)?;

    if LiquidCodecDecoder::is_official_safetensors(&st) {
        let dec = LiquidCodecDecoder::from_safetensors(
            &st,
            flm_audio::LiquidCodecConfig::lfm3_omni_2b(),
        )?;
        return Ok(LoadedTtsCodec::Liquid(Arc::new(dec)));
    }
    if Qwen3TtsCodecDecoder::is_official_safetensors(&st) {
        let dec = Qwen3TtsCodecDecoder::from_safetensors(
            &st,
            flm_audio::Qwen3TtsConfig::custom_voice_1_7b(),
        )?;
        return Ok(LoadedTtsCodec::Qwen3Tts(Arc::new(dec)));
    }
    if st.desc(LIQUID_LEGACY_MARKER).is_some() {
        let cfg = infer_liquid_legacy_config(&st)?;
        let dec = LiquidCodecDecoder::from_safetensors(&st, cfg)?;
        return Ok(LoadedTtsCodec::Liquid(Arc::new(dec)));
    }
    if st.desc(QWEN3_LEGACY_MARKER).is_some() {
        let cfg = infer_qwen3_legacy_config(&st)?;
        let dec = Qwen3TtsCodecDecoder::from_safetensors(&st, cfg)?;
        return Ok(LoadedTtsCodec::Qwen3Tts(Arc::new(dec)));
    }

    Err(Error::Config(format!(
        "Unrecognized TTS audio codec checkpoint layout in '{}' (expected LiquidCodecModel or Qwen3TTSTokenizerV2Model tensors)",
        st_path.display()
    )))
}

fn integer_sqrt_exact(n: usize) -> Option<usize> {
    let mut side = 1usize;
    while side.saturating_mul(side) < n {
        side = side.saturating_add(1);
    }
    (side.saturating_mul(side) == n).then_some(side)
}

/// Auto-detect and load a real image generation or VQ visual-token decoder checkpoint
/// (`MotFlowMatchingImageGenerator` or `VqImageTokenDecoder`) from `--image-model <PATH>`.
///
/// # Errors
/// Returns [`Error`] if the path does not exist, lacks recognized image model tensors, or fails
/// shape validation.
pub fn load_image_model_from_path(path: &Path) -> Result<LoadedImageModel> {
    let st_path = resolve_candidate_safetensors(path, &[]).ok_or_else(|| {
        Error::Config(format!(
            "No SafeTensors image model checkpoint found at '{}'",
            path.display()
        ))
    })?;
    let st = SafeTensors::open(&st_path)?;

    if let (Some(ts_desc), Some(conv1_desc)) = (
        st.desc(MOT_MARKER_TIMESTEP_FC1),
        st.desc(MOT_MARKER_FM_HEAD_CONV1),
    ) {
        let [hidden_size, freq_dim] = ts_desc.shape.as_slice() else {
            return Err(Error::InvalidShape(format!(
                "Invalid shape {:?} for '{MOT_MARKER_TIMESTEP_FC1}'",
                ts_desc.shape.as_slice()
            )));
        };
        let [_conv_out, patch_dim] = conv1_desc.shape.as_slice() else {
            return Err(Error::InvalidShape(format!(
                "Invalid shape {:?} for '{MOT_MARKER_FM_HEAD_CONV1}'",
                conv1_desc.shape.as_slice()
            )));
        };
        let in_channels = 3usize;
        if !patch_dim.is_multiple_of(in_channels) {
            return Err(Error::InvalidShape(format!(
                "MoT fm_head.conv1 patch_dim {patch_dim} is not divisible by {in_channels} RGB channels"
            )));
        }
        let patch_area = patch_dim.div_euclid(in_channels);
        let patch_size = integer_sqrt_exact(patch_area).ok_or_else(|| {
            Error::InvalidShape(format!(
                "MoT patch area {patch_area} is not a perfect square"
            ))
        })?;
        let mut cfg = MotFlowMatchingConfig::sensenova_u16_mot();
        cfg.hidden_size = *hidden_size;
        cfg.freq_dim = *freq_dim;
        cfg.in_channels = in_channels;
        cfg.patch_size = patch_size;
        let generator = MotFlowMatchingImageGenerator::from_safetensors(&st, cfg)?;
        let dyn_gen: Arc<dyn ImageGeneratorBackend> = Arc::new(generator);
        return Ok(LoadedImageModel::Generator(dyn_gen));
    }

    if let (Some(cb_desc), Some(pp_desc), Some(up_desc)) = (
        st.desc(VQ_MARKER_CODEBOOK),
        st.desc(VQ_MARKER_PATCH_PROJ),
        st.desc(VQ_MARKER_UPSAMPLE_PROJ),
    ) {
        let [vocab_size, embed_dim] = cb_desc.shape.as_slice() else {
            return Err(Error::InvalidShape(format!(
                "Invalid shape {:?} for '{VQ_MARKER_CODEBOOK}'",
                cb_desc.shape.as_slice()
            )));
        };
        let [hidden_dim, _] = pp_desc.shape.as_slice() else {
            return Err(Error::InvalidShape(format!(
                "Invalid shape {:?} for '{VQ_MARKER_PATCH_PROJ}'",
                pp_desc.shape.as_slice()
            )));
        };
        let [patch_pixel_dim, _] = up_desc.shape.as_slice() else {
            return Err(Error::InvalidShape(format!(
                "Invalid shape {:?} for '{VQ_MARKER_UPSAMPLE_PROJ}'",
                up_desc.shape.as_slice()
            )));
        };
        if !patch_pixel_dim.is_multiple_of(3) {
            return Err(Error::InvalidShape(format!(
                "VQ upsample_proj out_dim {patch_pixel_dim} is not divisible by 3 RGB channels"
            )));
        }
        let patch_size = integer_sqrt_exact(patch_pixel_dim.div_euclid(3)).ok_or_else(|| {
            Error::InvalidShape(format!(
                "VQ patch area {} is not a perfect square",
                patch_pixel_dim.div_euclid(3)
            ))
        })?;
        let cfg = VqImageDecoderConfig {
            vocab_size: *vocab_size,
            embed_dim: *embed_dim,
            hidden_dim: *hidden_dim,
            patch_size,
        };
        let vq = VqImageTokenDecoder::from_safetensors(&st, cfg)?;
        return Ok(LoadedImageModel::VqDecoder(Arc::new(vq)));
    }

    Err(Error::Config(format!(
        "Unrecognized image model checkpoint layout in '{}' (expected MotFlowMatchingImageGenerator or VqImageTokenDecoder tensors)",
        st_path.display()
    )))
}
