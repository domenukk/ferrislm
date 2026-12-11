//! GGUF `mmproj-*.gguf` metadata parser supporting single-modality (`clip.projector_type`) and
//! dual vision+audio (`clip.vision.projector_type` + `clip.audio.projector_type`, e.g. `lfm3vl`
//! + `lfm3a`) projectors.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use flm_common::{Error, Result};
use flm_ops::kernels::pixel_unshuffle::PixelUnshuffleReduce;
use flm_safetensors::GgufMetadataValue;

use crate::vision::{
    config::{VisionActFn, VisionConfig},
    projector_registry::{DEFAULT_VISION_LN_EPS, ProjectorKind},
};

/// Parsed metadata from an `mmproj-*.gguf` header (`L145.C.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct MmprojMetadata {
    /// GGUF `general.architecture` (`"clip"` or `"mtmd"`).
    pub architecture: String,
    /// Canonical [`ProjectorKind`] resolved from `clip.projector_type` or `clip.vision.projector_type`.
    pub projector_kind: ProjectorKind,
    /// Whether `clip.has_vision_encoder` is enabled.
    pub has_vision_encoder: bool,
    /// Whether `clip.has_audio_encoder` is enabled.
    pub has_audio_encoder: bool,
    /// Optional canonical audio [`ProjectorKind`] resolved from `clip.audio.projector_type`.
    pub audio_projector_kind: Option<ProjectorKind>,
    /// Optional audio output projection dimension (`clip.audio.projection_dim`).
    pub audio_projection_dim: Option<usize>,
    /// Vision `LayerNorm` / `RMSNorm` epsilon (`clip.vision.attention.layer_norm_epsilon`).
    pub layer_norm_eps: f32,
    /// Parsed [`VisionConfig`] from `clip.vision.*` keys.
    pub vision_config: VisionConfig,
}

pub(crate) fn meta_usize(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    key: &str,
) -> Result<Option<usize>> {
    let Some(val) = metadata.get(key) else {
        return Ok(None);
    };
    let n = match val {
        GgufMetadataValue::U32(v) => {
            usize::try_from(*v).map_err(|e| Error::Config(format!("GGUF key '{key}': {e}")))?
        }
        GgufMetadataValue::U64(v) => {
            usize::try_from(*v).map_err(|e| Error::Config(format!("GGUF key '{key}': {e}")))?
        }
        GgufMetadataValue::I32(v) if *v >= 0 => {
            usize::try_from(*v).map_err(|e| Error::Config(format!("GGUF key '{key}': {e}")))?
        }
        other => {
            return Err(Error::Config(format!(
                "GGUF key '{key}' expected non-negative integer, got {other:?}"
            )));
        }
    };
    Ok(Some(n))
}

fn require_meta_usize(metadata: &BTreeMap<String, GgufMetadataValue>, key: &str) -> Result<usize> {
    meta_usize(metadata, key)?.ok_or_else(|| {
        Error::Config(format!(
            "Missing required GGUF mmproj metadata key: '{key}'"
        ))
    })
}

pub(crate) fn meta_f32(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    key: &str,
) -> Result<Option<f32>> {
    let Some(val) = metadata.get(key) else {
        return Ok(None);
    };
    match val {
        GgufMetadataValue::F32(v) => Ok(Some(*v)),
        other => Err(Error::Config(format!(
            "GGUF key '{key}' expected float, got {other:?}"
        ))),
    }
}

fn meta_bool(metadata: &BTreeMap<String, GgufMetadataValue>, key: &str) -> Result<Option<bool>> {
    let Some(val) = metadata.get(key) else {
        return Ok(None);
    };
    match val {
        GgufMetadataValue::Bool(v) => Ok(Some(*v)),
        GgufMetadataValue::U32(v) => Ok(Some(*v != 0)),
        GgufMetadataValue::I32(v) => Ok(Some(*v != 0)),
        other => Err(Error::Config(format!(
            "GGUF key '{key}' expected bool, got {other:?}"
        ))),
    }
}

fn meta_str<'a>(
    metadata: &'a BTreeMap<String, GgufMetadataValue>,
    key: &str,
) -> Result<Option<&'a str>> {
    let Some(val) = metadata.get(key) else {
        return Ok(None);
    };
    match val {
        GgufMetadataValue::String(s) => Ok(Some(s.as_str())),
        other => Err(Error::Config(format!(
            "GGUF '{key}' must be a string, got {other:?}"
        ))),
    }
}

/// Parse [`MmprojMetadata`] from a GGUF metadata map.
///
/// # Errors
/// Returns [`Error::Config`] if `general.architecture` is not `"clip"`/`"mtmd"`, if projector type
/// keys are missing or unknown, or if required `clip.vision.*` keys are missing.
pub fn parse_mmproj_metadata(
    metadata: &BTreeMap<String, GgufMetadataValue>,
) -> Result<MmprojMetadata> {
    let arch = meta_str(metadata, "general.architecture")?
        .ok_or_else(|| {
            Error::Config(
                "Missing required GGUF metadata key 'general.architecture' in mmproj".to_owned(),
            )
        })?
        .to_owned();
    if arch != "clip" && arch != "mtmd" {
        return Err(Error::Config(format!(
            "Unsupported mmproj general.architecture '{arch}': expected 'clip' or 'mtmd'"
        )));
    }

    let proj_type_str = match meta_str(metadata, "clip.projector_type")? {
        Some(s) => s,
        None => match meta_str(metadata, "clip.vision.projector_type")? {
            Some(s) => s,
            None => meta_str(metadata, "clip.audio.projector_type")?.ok_or_else(|| {
                Error::Config(
                    "Missing required GGUF metadata key 'clip.projector_type' (or 'clip.vision.projector_type') in mmproj"
                        .to_owned(),
                )
            })?,
        },
    };
    let projector_kind = ProjectorKind::from_gguf_projector_type(proj_type_str)?;
    let has_vision_encoder = matches!(
        meta_bool(metadata, "clip.has_vision_encoder")?,
        Some(true) | None
    );
    let has_audio_encoder = matches!(meta_bool(metadata, "clip.has_audio_encoder")?, Some(true));
    let audio_projector_kind = match meta_str(metadata, "clip.audio.projector_type")? {
        Some(audio_str) => Some(ProjectorKind::from_gguf_projector_type(audio_str)?),
        None if has_audio_encoder && projector_kind.is_audio() => Some(projector_kind),
        None => None,
    };
    let audio_projection_dim = meta_usize(metadata, "clip.audio.projection_dim")?;

    let _image_size = meta_usize(metadata, "clip.vision.image_size")?.unwrap_or(224);
    let patch_size = require_meta_usize(metadata, "clip.vision.patch_size")?;
    let hidden_size = require_meta_usize(metadata, "clip.vision.embedding_length")?;
    let intermediate_size = require_meta_usize(metadata, "clip.vision.feed_forward_length")?;
    let num_hidden_layers = require_meta_usize(metadata, "clip.vision.block_count")?;
    let num_attention_heads = require_meta_usize(metadata, "clip.vision.attention.head_count")?;
    let out_hidden_size = require_meta_usize(metadata, "clip.vision.projection_dim")?;
    let layer_norm_eps = meta_f32(metadata, "clip.vision.attention.layer_norm_epsilon")?
        .unwrap_or(DEFAULT_VISION_LN_EPS);
    let spatial_merge_size = match meta_usize(metadata, "clip.vision.spatial_merge_size")? {
        Some(v) => v,
        None => projector_kind.default_spatial_merge_size(),
    };
    let temporal_patch_size = match meta_usize(metadata, "clip.vision.temporal_patch_size")? {
        Some(v) => v,
        None if matches!(
            projector_kind,
            ProjectorKind::Qwen2Vl
                | ProjectorKind::Qwen2_5Vl
                | ProjectorKind::Qwen3Vl
                | ProjectorKind::Inkling2Vision
                | ProjectorKind::Qwen4MoeVision
                | ProjectorKind::Lfm3VlVision
        ) =>
        {
            2
        }
        None => 1,
    };

    let use_silu = matches!(meta_bool(metadata, "clip.use_silu")?, Some(true));
    let act_fn = if use_silu {
        VisionActFn::Silu
    } else {
        VisionActFn::GeluErf
    };
    let head_dim = match hidden_size.checked_div(num_attention_heads).as_ref() {
        Some(&val) => val,
        None => 0,
    };

    let vision_config = VisionConfig {
        patch_size,
        spatial_merge_size,
        temporal_patch_size,
        in_channels: 3,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        head_dim,
        window_size: None,
        act_fn,
        merger_reduce: PixelUnshuffleReduce::None,
        out_hidden_size,
    };

    Ok(MmprojMetadata {
        architecture: arch,
        projector_kind,
        has_vision_encoder,
        has_audio_encoder,
        audio_projector_kind,
        audio_projection_dim,
        layer_norm_eps,
        vision_config,
    })
}
