//! Parser for multimodal preprocessor and model configuration JSONs.

use std::{num::NonZeroU8, path::Path};

use flm_common::{Error, Result};
use serde_json::Value;

use super::types::{
    AudioProcessorConfig, DEFAULT_AUDIO_DOWNSAMPLE_VAL, DEFAULT_AUDIO_HOP_LENGTH,
    DEFAULT_AUDIO_MEL_BINS, DEFAULT_AUDIO_N_FFT, DEFAULT_AUDIO_SAMPLING_RATE,
    DEFAULT_GEMMA3_CROP_SIZE, DEFAULT_GEMMA3_TOKENS_PER_CROP, DEFAULT_IDEFICS3_IMAGE_SIZE,
    DEFAULT_IMAGE_MEAN_RGB, DEFAULT_IMAGE_STD_RGB, DEFAULT_LLAVA_IMAGE_SIZE, DEFAULT_MAX_PIXELS,
    DEFAULT_MERGE_SIZE_VAL, DEFAULT_MIN_PIXELS, DEFAULT_PATCH_SIZE_VAL,
    DEFAULT_PIXTRAL_MAX_IMAGE_SIZE, DEFAULT_PIXTRAL_PATCH_SIZE_VAL, DEFAULT_RESCALE_FACTOR,
    DEFAULT_TEMPORAL_PATCH_SIZE_VAL, ImageProcessorConfig, MediaProcessorKind, ProcessorConfig,
    ResampleFilter,
};
use crate::json_io;

const KEY_IMAGE_PROCESSOR_TYPE: &str = "image_processor_type";
const KEY_FEATURE_EXTRACTOR_TYPE: &str = "feature_extractor_type";
const KEY_PROCESSOR_CLASS: &str = "processor_class";
const KEY_IMAGE_PROCESSOR: &str = "image_processor";
const KEY_VISION_CONFIG: &str = "vision_config";
const KEY_AUDIO_CONFIG: &str = "audio_config";
const KEY_ARCHITECTURES: &str = "architectures";
const KEY_MODEL_TYPE: &str = "model_type";
const KEY_PATCH_SIZE: &str = "patch_size";
const KEY_MERGE_SIZE: &str = "merge_size";
const KEY_SPATIAL_MERGE_SIZE: &str = "spatial_merge_size";
const KEY_TEMPORAL_PATCH_SIZE: &str = "temporal_patch_size";
const KEY_MIN_PIXELS: &str = "min_pixels";
const KEY_MAX_PIXELS: &str = "max_pixels";
const KEY_IMAGE_SIZE: &str = "image_size";
const KEY_CROP_SIZE: &str = "crop_size";
const KEY_IMAGE_SEQ_LENGTH: &str = "image_seq_length";
const KEY_TOKENS_PER_CROP: &str = "tokens_per_crop";
const KEY_DO_PAN_AND_SCAN: &str = "do_pan_and_scan";
const KEY_LONGEST_EDGE: &str = "longest_edge";
const KEY_SHORTEST_EDGE: &str = "shortest_edge";
const KEY_WINDOW_SIZE: &str = "window_size";
const KEY_IMAGE_MEAN: &str = "image_mean";
const KEY_IMAGE_STD: &str = "image_std";
const KEY_RESCALE_FACTOR: &str = "rescale_factor";
const KEY_RESAMPLE: &str = "resample";
const KEY_SAMPLING_RATE: &str = "sampling_rate";
const KEY_FEATURE_SIZE: &str = "feature_size";
const KEY_NUM_MEL_BINS: &str = "num_mel_bins";
const KEY_HOP_LENGTH: &str = "hop_length";
const KEY_N_FFT: &str = "n_fft";
const KEY_TEMPORAL_DOWNSAMPLE: &str = "temporal_downsample";

const FILE_PREPROCESSOR_CONFIG_JSON: &str = "preprocessor_config.json";
const FILE_PROCESSOR_CONFIG_JSON: &str = "processor_config.json";
const FILE_CONFIG_JSON: &str = "config.json";

/// Parse a resample filter from either integer PIL code or string name.
///
/// # Errors
/// Returns [`Error::Config`] if `val` is not a recognized integer code or filter name.
pub fn parse_resample_filter(val: &Value) -> Result<ResampleFilter> {
    if let Some(num) = val.as_i64() {
        match num {
            0 => Ok(ResampleFilter::Nearest),
            1 => Ok(ResampleFilter::Lanczos),
            2 => Ok(ResampleFilter::Bilinear),
            3 => Ok(ResampleFilter::Bicubic),
            other => Err(Error::Config(format!(
                "Unknown resample filter code: {other}"
            ))),
        }
    } else if let Some(s) = val.as_str() {
        match s.trim().to_ascii_lowercase().as_str() {
            "nearest" => Ok(ResampleFilter::Nearest),
            "lanczos" => Ok(ResampleFilter::Lanczos),
            "bilinear" => Ok(ResampleFilter::Bilinear),
            "bicubic" => Ok(ResampleFilter::Bicubic),
            other => Err(Error::Config(format!(
                "Unknown resample filter name: '{other}'"
            ))),
        }
    } else {
        Err(Error::Config(
            "Invalid resample filter type, expected integer or string".to_owned(),
        ))
    }
}

fn parse_nonzero_u8(
    val: Option<&Value>,
    field_name: &'static str,
    default: u8,
) -> Result<NonZeroU8> {
    match val {
        Some(v) => {
            let Some(num) = v.as_i64() else {
                return Err(Error::Config(format!(
                    "{field_name} must be an integer, got {v:?}"
                )));
            };
            if num <= 0 {
                return Err(Error::Config(format!(
                    "{field_name} must be non-zero and positive"
                )));
            }
            let u = u8::try_from(num).map_err(|err| {
                Error::Config(format!("{field_name} exceeds u8 range ({num}): {err}"))
            })?;
            match NonZeroU8::new(u) {
                Some(nz) => Ok(nz),
                None => Err(Error::Config(format!("{field_name} must be non-zero"))),
            }
        }
        None => match NonZeroU8::new(default) {
            Some(nz) => Ok(nz),
            None => Err(Error::Config(format!(
                "default {field_name} must be non-zero"
            ))),
        },
    }
}

fn parse_opt_u16(val: Option<&Value>, field_name: &'static str) -> Result<Option<u16>> {
    match val {
        Some(v) => {
            if v.is_null() {
                return Ok(None);
            }
            let Some(num) = v.as_i64() else {
                return Err(Error::Config(format!(
                    "{field_name} must be an integer, got {v:?}"
                )));
            };
            if num < 0 {
                return Err(Error::Config(format!("{field_name} cannot be negative")));
            }
            match u16::try_from(num) {
                Ok(u) => Ok(Some(u)),
                Err(err) => Err(Error::Config(format!(
                    "{field_name} exceeds u16 range ({num}): {err}"
                ))),
            }
        }
        None => Ok(None),
    }
}

fn parse_opt_u32(val: Option<&Value>, field_name: &'static str) -> Result<Option<u32>> {
    match val {
        Some(v) => {
            if v.is_null() {
                return Ok(None);
            }
            let Some(num) = v.as_i64() else {
                return Err(Error::Config(format!(
                    "{field_name} must be an integer, got {v:?}"
                )));
            };
            if num < 0 {
                return Err(Error::Config(format!("{field_name} cannot be negative")));
            }
            match u32::try_from(num) {
                Ok(u) => Ok(Some(u)),
                Err(err) => Err(Error::Config(format!(
                    "{field_name} exceeds u32 range ({num}): {err}"
                ))),
            }
        }
        None => Ok(None),
    }
}

/// Minimum allowed normalization constant value (`0.0`).
const UNIT_F32_MIN: f32 = 0.0;
/// Maximum allowed normalization constant value (`1.0`).
const UNIT_F32_MAX: f32 = 1.0;

fn parse_checked_unit_f32(val: &Value, label: &str) -> Result<f32> {
    if !val.is_number() {
        return Err(Error::Config(format!("{label} must be a float")));
    }
    let parsed = val
        .to_string()
        .parse::<f32>()
        .map_err(|err| Error::Config(format!("{label} is not a valid f32: {err}")))?;
    if !parsed.is_finite() || !(UNIT_F32_MIN..=UNIT_F32_MAX).contains(&parsed) {
        return Err(Error::Config(format!(
            "{label} must lie in [{UNIT_F32_MIN}, {UNIT_F32_MAX}], got {parsed}"
        )));
    }
    Ok(parsed)
}

fn parse_rgb_f32(
    val: Option<&Value>,
    field_name: &'static str,
    default: [f32; 3],
) -> Result<[f32; 3]> {
    match val {
        Some(v) => {
            if v.is_null() {
                return Ok(default);
            }
            let Some(arr) = v.as_array() else {
                return Err(Error::Config(format!(
                    "{field_name} must be an array of 3 numbers"
                )));
            };
            let [v0, v1, v2] = arr.as_slice() else {
                return Err(Error::Config(format!(
                    "{field_name} must have exactly 3 elements, found {}",
                    arr.len()
                )));
            };
            let c0 = parse_checked_unit_f32(v0, &format!("{field_name}[0]"))?;
            let c1 = parse_checked_unit_f32(v1, &format!("{field_name}[1]"))?;
            let c2 = parse_checked_unit_f32(v2, &format!("{field_name}[2]"))?;
            Ok([c0, c1, c2])
        }
        None => Ok(default),
    }
}

fn parse_rescale_factor(val: Option<&Value>) -> Result<f32> {
    match val {
        Some(v) if !v.is_null() => parse_checked_unit_f32(v, KEY_RESCALE_FACTOR),
        _ => Ok(DEFAULT_RESCALE_FACTOR),
    }
}

fn parse_processor_type_name(t: &Value, window_size_present: bool) -> Result<MediaProcessorKind> {
    let Some(s) = t.as_str() else {
        return Err(Error::Config("processor type must be a string".to_owned()));
    };
    match s.trim() {
        "Qwen2VLImageProcessor" | "Qwen2VLProcessor" => {
            if window_size_present {
                Ok(MediaProcessorKind::Qwen25Vl)
            } else {
                Ok(MediaProcessorKind::Qwen2Vl)
            }
        }
        "Qwen2_5_VLImageProcessor"
        | "Qwen2_5_VLProcessor"
        | "Qwen3VLImageProcessor"
        | "Qwen3VLProcessor"
        | "Qwen3_5ImageProcessor"
        | "Qwen3_5Processor" => Ok(MediaProcessorKind::Qwen25Vl),
        "Gemma3ImageProcessor" | "Gemma3Processor" | "Gemma4ImageProcessor" | "Gemma4Processor" => {
            Ok(MediaProcessorKind::Gemma3)
        }
        "LlavaImageProcessor" | "LlavaProcessor" => Ok(MediaProcessorKind::Llava),
        "LlavaNextImageProcessor" | "LlavaNextProcessor" => Ok(MediaProcessorKind::LlavaNext),
        "PixtralImageProcessor" | "PixtralProcessor" => Ok(MediaProcessorKind::Pixtral),
        "Idefics3ImageProcessor"
        | "Idefics3Processor"
        | "SmolVLMImageProcessor"
        | "SmolVLMProcessor" => Ok(MediaProcessorKind::Idefics3),
        "WhisperFeatureExtractor" | "WhisperProcessor" => Ok(MediaProcessorKind::WhisperAudio),
        unknown => Err(Error::Config(format!(
            "Unknown media processor type: '{unknown}'"
        ))),
    }
}

fn resolve_kind_from_architectures(
    archs: &[Value],
    has_vision_or_audio_cfg: bool,
    window_size_present: bool,
) -> Option<MediaProcessorKind> {
    for arch_val in archs {
        let Some(arch) = arch_val.as_str() else {
            continue;
        };
        match arch.trim() {
            "Qwen2_5_VLForConditionalGeneration"
            | "Qwen2_5OmniForConditionalGeneration"
            | "Qwen3VLForConditionalGeneration"
            | "Qwen3VLMoeForConditionalGeneration" => {
                return Some(MediaProcessorKind::Qwen25Vl);
            }
            "Qwen3_5ForConditionalGeneration"
            | "Qwen3_5MoeForConditionalGeneration"
            | "Qwen4ExpForConditionalGeneration"
                if has_vision_or_audio_cfg =>
            {
                return Some(MediaProcessorKind::Qwen25Vl);
            }
            "Qwen2VLForConditionalGeneration" => {
                return Some(if window_size_present {
                    MediaProcessorKind::Qwen25Vl
                } else {
                    MediaProcessorKind::Qwen2Vl
                });
            }
            "Gemma3ForConditionalGeneration"
            | "Gemma3nForConditionalGeneration"
            | "Gemma4ForConditionalGeneration"
            | "Gemma4UnifiedForConditionalGeneration" => {
                return Some(MediaProcessorKind::Gemma3);
            }
            "LlavaForConditionalGeneration" => return Some(MediaProcessorKind::Llava),
            "LlavaNextForConditionalGeneration" => return Some(MediaProcessorKind::LlavaNext),
            "PixtralForConditionalGeneration" => return Some(MediaProcessorKind::Pixtral),
            "Idefics3ForConditionalGeneration" | "SmolVLMForConditionalGeneration" => {
                return Some(MediaProcessorKind::Idefics3);
            }
            "WhisperForConditionalGeneration" => return Some(MediaProcessorKind::WhisperAudio),
            _ => {}
        }
    }
    None
}

fn resolve_kind_from_model_cfg(m: &Value, window_size_present: bool) -> Option<MediaProcessorKind> {
    let has_vision_or_audio_cfg =
        m.get(KEY_VISION_CONFIG).is_some() || m.get(KEY_AUDIO_CONFIG).is_some();
    if let Some(archs) = m.get(KEY_ARCHITECTURES).and_then(Value::as_array)
        && let Some(kind) =
            resolve_kind_from_architectures(archs, has_vision_or_audio_cfg, window_size_present)
    {
        return Some(kind);
    }

    if let Some(mt) = m.get(KEY_MODEL_TYPE).and_then(Value::as_str) {
        match mt.trim() {
            "qwen2_5_vl" | "qwen2_5_omni" | "qwen3_vl" => {
                return Some(MediaProcessorKind::Qwen25Vl);
            }
            "qwen3_5" | "qwen3_5_moe" | "qwen4_exp" if has_vision_or_audio_cfg => {
                return Some(MediaProcessorKind::Qwen25Vl);
            }
            "qwen2_vl" => {
                return Some(if window_size_present {
                    MediaProcessorKind::Qwen25Vl
                } else {
                    MediaProcessorKind::Qwen2Vl
                });
            }
            "gemma3" | "gemma3n" | "gemma4" | "gemma4_unified" => {
                return Some(MediaProcessorKind::Gemma3);
            }
            "llava" => return Some(MediaProcessorKind::Llava),
            "llava_next" => return Some(MediaProcessorKind::LlavaNext),
            "pixtral" => return Some(MediaProcessorKind::Pixtral),
            "idefics3" | "smolvlm" => return Some(MediaProcessorKind::Idefics3),
            "whisper" => return Some(MediaProcessorKind::WhisperAudio),
            _ => {}
        }
    }

    if m.get(KEY_VISION_CONFIG).is_some() {
        return Some(if window_size_present {
            MediaProcessorKind::Qwen25Vl
        } else {
            MediaProcessorKind::Qwen2Vl
        });
    }
    if m.get(KEY_AUDIO_CONFIG).is_some() {
        return Some(MediaProcessorKind::WhisperAudio);
    }
    None
}

fn resolve_media_processor_kind(
    primary: Option<&Value>,
    model_cfg: Option<&Value>,
    window_size_present: bool,
) -> Result<Option<MediaProcessorKind>> {
    let proc_type = primary.and_then(|j| {
        j.get(KEY_IMAGE_PROCESSOR_TYPE)
            .or_else(|| {
                j.get(KEY_IMAGE_PROCESSOR)
                    .and_then(|ip| ip.get(KEY_IMAGE_PROCESSOR_TYPE))
            })
            .or_else(|| j.get(KEY_FEATURE_EXTRACTOR_TYPE))
            .or_else(|| j.get(KEY_PROCESSOR_CLASS))
    });

    if let Some(t) = proc_type {
        return parse_processor_type_name(t, window_size_present).map(Some);
    }

    if let Some(m) = model_cfg {
        return Ok(resolve_kind_from_model_cfg(m, window_size_present));
    }

    Ok(None)
}

fn extract_val<'a>(
    primary: Option<&'a Value>,
    sub_cfg: Option<&'a Value>,
    key: &str,
) -> Option<&'a Value> {
    primary
        .and_then(|p| {
            p.get(key)
                .or_else(|| p.get(KEY_IMAGE_PROCESSOR).and_then(|ip| ip.get(key)))
        })
        .or_else(|| sub_cfg.and_then(|sc| sc.get(key)))
}

fn parse_image_patch_sizes(
    kind: MediaProcessorKind,
    primary: Option<&Value>,
    vision_cfg: Option<&Value>,
) -> Result<(NonZeroU8, NonZeroU8, NonZeroU8)> {
    let default_patch = if matches!(kind, MediaProcessorKind::Pixtral) {
        DEFAULT_PIXTRAL_PATCH_SIZE_VAL
    } else {
        DEFAULT_PATCH_SIZE_VAL
    };
    let patch_size = parse_nonzero_u8(
        extract_val(primary, vision_cfg, KEY_PATCH_SIZE),
        KEY_PATCH_SIZE,
        default_patch,
    )?;
    let spatial_merge_size = parse_nonzero_u8(
        extract_val(primary, vision_cfg, KEY_SPATIAL_MERGE_SIZE)
            .or_else(|| extract_val(primary, vision_cfg, KEY_MERGE_SIZE)),
        KEY_SPATIAL_MERGE_SIZE,
        DEFAULT_MERGE_SIZE_VAL,
    )?;
    let temporal_patch_size = parse_nonzero_u8(
        extract_val(primary, vision_cfg, KEY_TEMPORAL_PATCH_SIZE),
        KEY_TEMPORAL_PATCH_SIZE,
        DEFAULT_TEMPORAL_PATCH_SIZE_VAL,
    )?;
    Ok((patch_size, spatial_merge_size, temporal_patch_size))
}

fn parse_image_processor_config(
    kind: MediaProcessorKind,
    primary: Option<&Value>,
    vision_cfg: Option<&Value>,
    window_size: Option<u16>,
) -> Result<ImageProcessorConfig> {
    let (patch_size, spatial_merge_size, temporal_patch_size) =
        parse_image_patch_sizes(kind, primary, vision_cfg)?;

    let default_image_size = match kind {
        MediaProcessorKind::Llava | MediaProcessorKind::LlavaNext => Some(DEFAULT_LLAVA_IMAGE_SIZE),
        MediaProcessorKind::Idefics3 => Some(DEFAULT_IDEFICS3_IMAGE_SIZE),
        _ => None,
    };
    let image_size = parse_opt_u16(
        extract_val(primary, vision_cfg, KEY_IMAGE_SIZE),
        KEY_IMAGE_SIZE,
    )?
    .or(default_image_size);

    let default_crop =
        matches!(kind, MediaProcessorKind::Gemma3).then_some(DEFAULT_GEMMA3_CROP_SIZE);
    let crop_size = parse_opt_u16(
        extract_val(primary, vision_cfg, KEY_CROP_SIZE),
        KEY_CROP_SIZE,
    )?
    .or(default_crop);

    let default_longest =
        matches!(kind, MediaProcessorKind::Pixtral).then_some(DEFAULT_PIXTRAL_MAX_IMAGE_SIZE);
    let longest_edge = parse_opt_u16(
        extract_val(primary, vision_cfg, KEY_LONGEST_EDGE),
        KEY_LONGEST_EDGE,
    )?
    .or(default_longest);
    let shortest_edge = parse_opt_u16(
        extract_val(primary, vision_cfg, KEY_SHORTEST_EDGE),
        KEY_SHORTEST_EDGE,
    )?;

    let is_qwen_vl = matches!(
        kind,
        MediaProcessorKind::Qwen2Vl | MediaProcessorKind::Qwen25Vl
    );
    let min_pixels = parse_opt_u32(
        extract_val(primary, vision_cfg, KEY_MIN_PIXELS),
        KEY_MIN_PIXELS,
    )?
    .or_else(|| is_qwen_vl.then_some(DEFAULT_MIN_PIXELS));
    let max_pixels = parse_opt_u32(
        extract_val(primary, vision_cfg, KEY_MAX_PIXELS),
        KEY_MAX_PIXELS,
    )?
    .or_else(|| is_qwen_vl.then_some(DEFAULT_MAX_PIXELS));

    let tokens_per_crop = parse_opt_u16(
        extract_val(primary, vision_cfg, KEY_TOKENS_PER_CROP)
            .or_else(|| extract_val(primary, vision_cfg, KEY_IMAGE_SEQ_LENGTH)),
        KEY_TOKENS_PER_CROP,
    )?
    .or_else(|| {
        matches!(kind, MediaProcessorKind::Gemma3).then_some(DEFAULT_GEMMA3_TOKENS_PER_CROP)
    });

    let do_pan_and_scan = extract_val(primary, vision_cfg, KEY_DO_PAN_AND_SCAN)
        .and_then(Value::as_bool)
        .unwrap_or(matches!(kind, MediaProcessorKind::Gemma3));
    let image_mean = parse_rgb_f32(
        extract_val(primary, vision_cfg, KEY_IMAGE_MEAN),
        KEY_IMAGE_MEAN,
        DEFAULT_IMAGE_MEAN_RGB,
    )?;
    let image_std = parse_rgb_f32(
        extract_val(primary, vision_cfg, KEY_IMAGE_STD),
        KEY_IMAGE_STD,
        DEFAULT_IMAGE_STD_RGB,
    )?;
    let rescale_factor =
        parse_rescale_factor(extract_val(primary, vision_cfg, KEY_RESCALE_FACTOR))?;
    let default_filter = if matches!(kind, MediaProcessorKind::Gemma3) {
        ResampleFilter::Bilinear
    } else {
        ResampleFilter::Bicubic
    };
    let resample = match extract_val(primary, vision_cfg, KEY_RESAMPLE) {
        Some(v) => parse_resample_filter(v)?,
        None => default_filter,
    };

    Ok(ImageProcessorConfig {
        patch_size,
        spatial_merge_size,
        temporal_patch_size,
        image_size,
        crop_size,
        longest_edge,
        shortest_edge,
        min_pixels,
        max_pixels,
        window_size,
        tokens_per_crop,
        do_pan_and_scan,
        image_mean,
        image_std,
        rescale_factor,
        resample,
    })
}

fn parse_audio_processor_config(
    primary: Option<&Value>,
    audio_cfg: Option<&Value>,
) -> Result<AudioProcessorConfig> {
    let sampling_rate = parse_opt_u32(
        extract_val(primary, audio_cfg, KEY_SAMPLING_RATE),
        KEY_SAMPLING_RATE,
    )?
    .unwrap_or(DEFAULT_AUDIO_SAMPLING_RATE);
    let num_mel_bins = parse_opt_u16(
        extract_val(primary, audio_cfg, KEY_NUM_MEL_BINS)
            .or_else(|| extract_val(primary, audio_cfg, KEY_FEATURE_SIZE)),
        KEY_NUM_MEL_BINS,
    )?
    .unwrap_or(DEFAULT_AUDIO_MEL_BINS);
    let hop_length = parse_opt_u16(
        extract_val(primary, audio_cfg, KEY_HOP_LENGTH),
        KEY_HOP_LENGTH,
    )?
    .unwrap_or(DEFAULT_AUDIO_HOP_LENGTH);
    let n_fft = parse_opt_u16(extract_val(primary, audio_cfg, KEY_N_FFT), KEY_N_FFT)?
        .unwrap_or(DEFAULT_AUDIO_N_FFT);
    let temporal_downsample = parse_nonzero_u8(
        extract_val(primary, audio_cfg, KEY_TEMPORAL_DOWNSAMPLE),
        KEY_TEMPORAL_DOWNSAMPLE,
        DEFAULT_AUDIO_DOWNSAMPLE_VAL,
    )?;

    Ok(AudioProcessorConfig {
        sampling_rate,
        num_mel_bins,
        hop_length,
        n_fft,
        temporal_downsample,
    })
}

impl ProcessorConfig {
    /// Load a [`ProcessorConfig`] from a model directory containing optional preprocessor/processor JSONs.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if files are malformed or no media configuration is found.
    pub fn from_directory(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let preproc = json_io::read_json_if_present(&dir.join(FILE_PREPROCESSOR_CONFIG_JSON))?;
        let proc_cfg = json_io::read_json_if_present(&dir.join(FILE_PROCESSOR_CONFIG_JSON))?;
        let model_cfg = json_io::read_json_if_present(&dir.join(FILE_CONFIG_JSON))?;
        Self::from_json_parts(preproc.as_ref(), proc_cfg.as_ref(), model_cfg.as_ref())
    }

    /// Parse directly from a `preprocessor_config.json` text payload.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if JSON is malformed or invalid.
    pub fn from_preprocessor_json(json_str: &str) -> Result<Self> {
        let val: Value = match serde_json::from_str(json_str) {
            Ok(v) => v,
            Err(err) => return Err(Error::Config(format!("Invalid preprocessor JSON: {err}"))),
        };
        Self::from_json_parts(Some(&val), None, None)
    }

    /// Parse directly from a `processor_config.json` text payload.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if JSON is malformed or invalid.
    pub fn from_processor_json(json_str: &str) -> Result<Self> {
        let val: Value = match serde_json::from_str(json_str) {
            Ok(v) => v,
            Err(err) => return Err(Error::Config(format!("Invalid processor JSON: {err}"))),
        };
        Self::from_json_parts(None, Some(&val), None)
    }

    /// Parse directly from a `config.json` text payload.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if JSON is malformed or invalid.
    pub fn from_config_json(json_str: &str) -> Result<Self> {
        let val: Value = match serde_json::from_str(json_str) {
            Ok(v) => v,
            Err(err) => return Err(Error::Config(format!("Invalid model config JSON: {err}"))),
        };
        Self::from_json_parts(None, None, Some(&val))
    }

    /// Attempt to parse a [`ProcessorConfig`], returning `Ok(None)` if no media configuration is present.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if media configurations are present but malformed or unknown.
    pub fn try_from_json_parts(
        preproc: Option<&Value>,
        proc_cfg: Option<&Value>,
        model_cfg: Option<&Value>,
    ) -> Result<Option<Self>> {
        let primary = preproc.or(proc_cfg);
        let vision_cfg = model_cfg.and_then(|m| m.get(KEY_VISION_CONFIG));
        let audio_cfg = model_cfg.and_then(|m| m.get(KEY_AUDIO_CONFIG));

        let window_size_val = extract_val(primary, vision_cfg, KEY_WINDOW_SIZE);
        let window_size = parse_opt_u16(window_size_val, KEY_WINDOW_SIZE)?;
        let window_size_present = window_size.is_some();

        let Some(kind) = resolve_media_processor_kind(primary, model_cfg, window_size_present)?
        else {
            return Ok(None);
        };

        let has_vision = kind.is_vision()
            || primary
                .and_then(|p| {
                    p.get(KEY_IMAGE_PROCESSOR_TYPE)
                        .or_else(|| p.get(KEY_PATCH_SIZE))
                })
                .is_some()
            || vision_cfg.is_some();

        let has_audio = kind.is_audio()
            || primary
                .and_then(|p| p.get(KEY_FEATURE_EXTRACTOR_TYPE))
                .is_some()
            || audio_cfg.is_some();

        let image = if has_vision {
            Some(parse_image_processor_config(
                kind,
                primary,
                vision_cfg,
                window_size,
            )?)
        } else {
            None
        };

        let audio = if has_audio {
            Some(parse_audio_processor_config(primary, audio_cfg)?)
        } else {
            None
        };

        Ok(Some(Self { kind, image, audio }))
    }

    /// Construct a [`ProcessorConfig`] from parsed JSON parts.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if media configuration is missing or invalid.
    pub fn from_json_parts(
        preproc: Option<&Value>,
        proc_cfg: Option<&Value>,
        model_cfg: Option<&Value>,
    ) -> Result<Self> {
        match Self::try_from_json_parts(preproc, proc_cfg, model_cfg)? {
            Some(cfg) => Ok(cfg),
            None => Err(Error::Config(
                "No multimodal processor configuration found in provided JSONs".to_owned(),
            )),
        }
    }
}
