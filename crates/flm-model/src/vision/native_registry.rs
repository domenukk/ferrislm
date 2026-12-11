//! Lazy process-wide registry for authentic native multimodal vision & audio towers
//! (`Qwen3.5-VL`, `Gemma-4 Vision`, `Gemma-4 Audio`, `LFM3-VL`, `LFM3-Audio`).
//!
//! Keyed by `Weak<SafeTensors>` (for checkpoint-embedded `SafeTensors` towers) and
//! `Weak<VisionPatchProjector>` (for eagerly attached GGUF `mmproj` towers) so:
//! - Text-only loads incur **0 bytes** of decoded vision/audio weight RAM.
//! - First multimodal call materializes weights single-flight via `OnceLock` + `Mutex` without
//!   caching `Err` results.
//! - Cloning a [`crate::Model`] via `rebind_context` shares the exact same `Arc<SafeTensors>`
//!   entry and never duplicates or loses materialized towers.
//! - Dropping the owning `Model` automatically prunes dead `Weak` entries with zero leaks.

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_common::{Error, Result};
use flm_safetensors::SafeTensors;

use super::{
    gemma4_audio::{
        Gemma4AudioConfig, Gemma4AudioEncoder,
        loader::{load_gemma4_audio_from_safetensors, parse_gemma4_audio_config_from_safetensors},
    },
    gemma4_vision::{
        Gemma4VisionConfig, Gemma4VisionEncoder,
        loader::{
            load_gemma4_vision_from_safetensors, parse_gemma4_vision_config_from_safetensors,
        },
    },
    lfm3_mmproj::{Lfm3AudioEncoder, Lfm3VlVisionEncoder},
    qwen3_vl::{
        Qwen3VlVisionConfig, Qwen3VlVisionEncoder,
        loader::{load_qwen3_vl_from_safetensors, parse_qwen3_vl_config_from_safetensors},
    },
};
use crate::modules::vision::VisionPatchProjector;

/// Canonical output embeddings from any authentic native vision encoder.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedVisionTokens {
    /// Row-major continuous visual embeddings `[num_tokens, hidden_size]`.
    pub embeddings: Vec<f32>,
    /// Number of emitted visual tokens (`grid_h * grid_w`).
    pub num_tokens: usize,
    /// Post-merge / post-pool visual token grid height.
    pub grid_h: usize,
    /// Post-merge / post-pool visual token grid width.
    pub grid_w: usize,
    /// Output LLM embedding width.
    pub hidden_size: usize,
}

/// Canonical output embeddings from any authentic native audio encoder.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedAudioTokens {
    /// Row-major continuous audio embeddings `[num_tokens, hidden_size]`.
    pub embeddings: Vec<f32>,
    /// Number of emitted audio tokens.
    pub num_tokens: usize,
    /// Output LLM embedding width.
    pub hidden_size: usize,
}

/// Authentic materialized native vision encoder across supported multimodal families.
#[derive(Debug, Clone)]
pub enum NativeVisionEncoder {
    /// `Qwen3-VL` / `Qwen3.5-VL` (`SafeTensors` or `qwen3vl_merger` GGUF `mmproj`).
    Qwen3Vl(Arc<Qwen3VlVisionEncoder>),
    /// `Gemma-4` Clipped Vision (`gemma4_vision` + `embed_vision`).
    Gemma4(Arc<Gemma4VisionEncoder>),
    /// `LFM3-VL` (`lfm3vl` GGUF `mmproj`).
    Lfm3Vl(Arc<Lfm3VlVisionEncoder>),
}

impl NativeVisionEncoder {
    /// Output language-model hidden dimension of this encoder.
    #[must_use]
    pub fn out_hidden_size(&self) -> usize {
        match self {
            Self::Qwen3Vl(enc) => enc.config().out_hidden_size,
            Self::Gemma4(enc) => enc.config().text_hidden_size,
            Self::Lfm3Vl(enc) => enc.config().projection_dim,
        }
    }

    /// Canonical family identifier for diagnostics and telemetry.
    #[must_use]
    pub const fn family_name(&self) -> &'static str {
        match self {
            Self::Qwen3Vl(_) => "qwen3_vl",
            Self::Gemma4(_) => "gemma4_vision",
            Self::Lfm3Vl(_) => "lfm3vl",
        }
    }

    /// Decode raw image bytes (enforcing `image::Limits`) and encode into LLM embeddings.
    ///
    /// When `hint_h > 0 && hint_w > 0`, produces exactly `hint_h * hint_w` visual tokens.
    /// When either hint is `0`, uses the architecture's dynamic aspect-preserving resolution.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid image payload or shape mismatch.
    pub fn encode_image_bytes(
        &self,
        raw_bytes: &[u8],
        hint_h: usize,
        hint_w: usize,
    ) -> Result<EncodedVisionTokens> {
        match self {
            Self::Qwen3Vl(enc) => {
                let out = enc.encode_image_bytes(raw_bytes, hint_h, hint_w)?;
                Ok(EncodedVisionTokens {
                    embeddings: out.embeddings,
                    num_tokens: out.num_tokens,
                    grid_h: out.merged_h,
                    grid_w: out.merged_w,
                    hidden_size: out.out_hidden_size,
                })
            }
            Self::Gemma4(enc) => {
                let out = enc.encode_image_bytes(raw_bytes, hint_h, hint_w)?;
                Ok(EncodedVisionTokens {
                    embeddings: out.embeddings,
                    num_tokens: out.num_tokens,
                    grid_h: out.soft_h,
                    grid_w: out.soft_w,
                    hidden_size: out.text_hidden_size,
                })
            }
            Self::Lfm3Vl(enc) => {
                let out = enc.encode_image_bytes(raw_bytes, hint_h, hint_w)?;
                Ok(EncodedVisionTokens {
                    embeddings: out.embeddings,
                    num_tokens: out.num_tokens,
                    grid_h: out.merged_h,
                    grid_w: out.merged_w,
                    hidden_size: out.projection_dim,
                })
            }
        }
    }
}

/// Authentic materialized native audio encoder across supported multimodal families.
#[derive(Debug, Clone)]
pub enum NativeAudioEncoder {
    /// `Gemma-4` Clipped USM Conformer Audio (`gemma4_audio` + `embed_audio`).
    Gemma4(Arc<Gemma4AudioEncoder>),
    /// `LFM3-Omni` Audio (`lfm3a` GGUF `mmproj`).
    Lfm3(Arc<Lfm3AudioEncoder>),
}

impl NativeAudioEncoder {
    /// Output language-model hidden dimension of this audio encoder.
    #[must_use]
    pub fn out_hidden_size(&self) -> usize {
        match self {
            Self::Gemma4(enc) => enc.config().text_hidden_size,
            Self::Lfm3(enc) => enc.config().projection_dim,
        }
    }

    /// Canonical family identifier for diagnostics and telemetry.
    #[must_use]
    pub const fn family_name(&self) -> &'static str {
        match self {
            Self::Gemma4(_) => "gemma4_audio",
            Self::Lfm3(_) => "lfm3a",
        }
    }

    /// Decode raw audio container bytes (`WAV`/`FLAC`/`MP3`/`OGG`/`M4A`/`PCM16`) and encode into
    /// natural un-stretched LLM audio soft tokens.
    ///
    /// # Errors
    /// Returns [`Error`] on corrupt audio or shape mismatch.
    pub fn encode_audio_bytes(&self, raw_bytes: &[u8]) -> Result<EncodedAudioTokens> {
        match self {
            Self::Gemma4(enc) => {
                let out = enc.encode_audio_bytes(raw_bytes)?;
                Ok(EncodedAudioTokens {
                    embeddings: out.embeddings,
                    num_tokens: out.num_tokens,
                    hidden_size: out.text_hidden_size,
                })
            }
            Self::Lfm3(enc) => {
                let out = enc.encode_audio_bytes(raw_bytes)?;
                Ok(EncodedAudioTokens {
                    embeddings: out.embeddings,
                    num_tokens: out.num_tokens,
                    hidden_size: out.projection_dim,
                })
            }
        }
    }
}

/// Validated lazy vision tower descriptor parsed from `SafeTensors` headers with zero weight decode.
#[derive(Debug, Clone)]
pub enum DeferredNativeVisionKind {
    /// `Qwen3-VL` / `Qwen3.5-VL`.
    Qwen3Vl(Qwen3VlVisionConfig),
    /// `Gemma-4` Vision.
    Gemma4(Gemma4VisionConfig),
}

/// Validated lazy audio tower descriptor parsed from `SafeTensors` headers with zero weight decode.
#[derive(Debug, Clone)]
pub enum DeferredNativeAudioKind {
    /// `Gemma-4` USM Conformer Audio.
    Gemma4(Gemma4AudioConfig),
}

/// Header-validated lazy multimodal tower descriptor attached to an open [`SafeTensors`] archive.
#[derive(Debug, Clone)]
pub struct DetectedCheckpointTowers {
    /// Detected lazy vision tower descriptor, if present.
    pub vision: Option<DeferredNativeVisionKind>,
    /// Detected lazy audio tower descriptor, if present.
    pub audio: Option<DeferredNativeAudioKind>,
    /// Checkpoint quantization group size (`64`).
    pub quant_group_size: usize,
}

impl DetectedCheckpointTowers {
    /// Returns `true` if a native vision tower header was validated.
    #[must_use]
    pub const fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Returns `true` if a native audio tower header was validated.
    #[must_use]
    pub const fn has_audio(&self) -> bool {
        self.audio.is_some()
    }
}

/// Inspect `SafeTensors` headers (and optional `config.json`) without decoding any weight bytes to
/// detect `Qwen3.5-VL`, `Gemma-4 Vision`, and `Gemma-4 Audio` towers.
///
/// # Errors
/// Returns [`Error::Config`] if multimodal headers exist but have invalid dimensions.
pub fn detect_native_checkpoint_towers(
    st: &SafeTensors,
    raw_config_json: Option<&serde_json::Value>,
    text_hidden_size: usize,
    quant_group_size: usize,
) -> Result<DetectedCheckpointTowers> {
    let vision = if let Some(cfg) =
        parse_qwen3_vl_config_from_safetensors(st, raw_config_json, text_hidden_size)?
    {
        Some(DeferredNativeVisionKind::Qwen3Vl(cfg))
    } else {
        parse_gemma4_vision_config_from_safetensors(st, raw_config_json, text_hidden_size)?
            .map(DeferredNativeVisionKind::Gemma4)
    };

    let audio = parse_gemma4_audio_config_from_safetensors(st, raw_config_json, text_hidden_size)?
        .map(DeferredNativeAudioKind::Gemma4);

    Ok(DetectedCheckpointTowers {
        vision,
        audio,
        quant_group_size,
    })
}

struct SafetensorsRegistryEntry {
    st_addr: usize,
    st_weak: Weak<SafeTensors>,
    detected: DetectedCheckpointTowers,
    loaded_vision: Arc<OnceLock<NativeVisionEncoder>>,
    vision_lock: Arc<Mutex<()>>,
    loaded_audio: Arc<OnceLock<NativeAudioEncoder>>,
    audio_lock: Arc<Mutex<()>>,
}

struct EagerMmprojEntry {
    proj_addr: usize,
    proj_weak: Weak<VisionPatchProjector>,
    vision: Option<Arc<NativeVisionEncoder>>,
    audio: Option<Arc<NativeAudioEncoder>>,
}

fn st_registry() -> &'static Mutex<Vec<SafetensorsRegistryEntry>> {
    static REG: OnceLock<Mutex<Vec<SafetensorsRegistryEntry>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(Vec::new()))
}

fn eager_mmproj_registry() -> &'static Mutex<Vec<EagerMmprojEntry>> {
    static REG: OnceLock<Mutex<Vec<EagerMmprojEntry>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(Vec::new()))
}

/// Register header-validated lazy native towers for `safetensors` (0 decoded weight bytes).
pub fn register_deferred_native_towers(
    safetensors: &Arc<SafeTensors>,
    detected: DetectedCheckpointTowers,
) {
    if !detected.has_vision() && !detected.has_audio() {
        return;
    }
    let st_addr = Arc::as_ptr(safetensors).cast::<()>() as usize;
    let st_weak = Arc::downgrade(safetensors);
    let mut guard = match st_registry().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.retain(|entry| entry.st_weak.strong_count() > 0);
    if guard
        .iter()
        .any(|entry| entry.st_addr == st_addr && Weak::ptr_eq(&entry.st_weak, &st_weak))
    {
        return;
    }
    guard.push(SafetensorsRegistryEntry {
        st_addr,
        st_weak,
        detected,
        loaded_vision: Arc::new(OnceLock::new()),
        vision_lock: Arc::new(Mutex::new(())),
        loaded_audio: Arc::new(OnceLock::new()),
        audio_lock: Arc::new(Mutex::new(())),
    });
}

/// Returns `true` if a deferred native `SafeTensors` vision tower for `safetensors` has already
/// been materialized into RAM.
#[must_use]
pub fn is_native_safetensors_vision_materialized(safetensors: &Arc<SafeTensors>) -> bool {
    let st_addr = Arc::as_ptr(safetensors).cast::<()>() as usize;
    let st_weak = Arc::downgrade(safetensors);
    let guard = match st_registry().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard
        .iter()
        .find(|e| e.st_addr == st_addr && Weak::ptr_eq(&e.st_weak, &st_weak))
        .is_some_and(|e| e.loaded_vision.get().is_some())
}

/// Returns `true` if a deferred native `SafeTensors` audio tower for `safetensors` has already
/// been materialized into RAM.
#[must_use]
pub fn is_native_safetensors_audio_materialized(safetensors: &Arc<SafeTensors>) -> bool {
    let st_addr = Arc::as_ptr(safetensors).cast::<()>() as usize;
    let st_weak = Arc::downgrade(safetensors);
    let guard = match st_registry().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard
        .iter()
        .find(|e| e.st_addr == st_addr && Weak::ptr_eq(&e.st_weak, &st_weak))
        .is_some_and(|e| e.loaded_audio.get().is_some())
}

/// Lazily materialize (on first call, single-flight) and return the [`NativeVisionEncoder`]
/// registered for `safetensors`, or `Ok(None)` if this archive uses a legacy/non-native tower.
///
/// # Errors
/// Returns [`Error`] if materializing the vision weights fails.
pub fn get_or_load_native_safetensors_vision(
    safetensors: &Arc<SafeTensors>,
    fallback_text_hidden: usize,
    quant_gs: usize,
) -> Result<Option<NativeVisionEncoder>> {
    let st_addr = Arc::as_ptr(safetensors).cast::<()>() as usize;
    let st_weak = Arc::downgrade(safetensors);

    let handles = {
        let mut guard = match st_registry().lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.retain(|e| e.st_weak.strong_count() > 0);
        if let Some(entry) = guard
            .iter()
            .find(|e| e.st_addr == st_addr && Weak::ptr_eq(&e.st_weak, &st_weak))
        {
            entry.detected.vision.clone().map(|kind| {
                (
                    kind,
                    entry.detected.quant_group_size,
                    Arc::clone(&entry.loaded_vision),
                    Arc::clone(&entry.vision_lock),
                )
            })
        } else {
            drop(guard);
            let detected =
                detect_native_checkpoint_towers(safetensors, None, fallback_text_hidden, quant_gs)?;
            if !detected.has_vision() && !detected.has_audio() {
                return Ok(None);
            }
            register_deferred_native_towers(safetensors, detected);
            let guard2 = match st_registry().lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard2
                .iter()
                .find(|e| e.st_addr == st_addr && Weak::ptr_eq(&e.st_weak, &st_weak))
                .and_then(|entry| {
                    entry.detected.vision.clone().map(|kind| {
                        (
                            kind,
                            entry.detected.quant_group_size,
                            Arc::clone(&entry.loaded_vision),
                            Arc::clone(&entry.vision_lock),
                        )
                    })
                })
        }
    };

    let Some((kind, gs, cell, init_lock)) = handles else {
        return Ok(None);
    };
    if let Some(existing) = cell.get() {
        return Ok(Some(existing.clone()));
    }
    let _guard = match init_lock.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(existing) = cell.get() {
        return Ok(Some(existing.clone()));
    }
    let loaded = match kind {
        DeferredNativeVisionKind::Qwen3Vl(cfg) => NativeVisionEncoder::Qwen3Vl(Arc::new(
            load_qwen3_vl_from_safetensors(safetensors, cfg, gs)?,
        )),
        DeferredNativeVisionKind::Gemma4(cfg) => NativeVisionEncoder::Gemma4(Arc::new(
            load_gemma4_vision_from_safetensors(safetensors, cfg, gs)?,
        )),
    };
    if let Err(concurrent) = cell.set(loaded) {
        tracing::debug!(
            family = concurrent.family_name(),
            "Native vision tower populated concurrently"
        );
    }
    cell.get()
        .cloned()
        .ok_or_else(|| Error::Compute("Native vision OnceLock empty after init".to_owned()))
        .map(Some)
}

/// Lazily materialize (on first call, single-flight) and return the [`NativeAudioEncoder`]
/// registered for `safetensors`, or `Ok(None)` if none is present.
///
/// # Errors
/// Returns [`Error`] if materializing the audio weights fails.
pub fn get_or_load_native_safetensors_audio(
    safetensors: &Arc<SafeTensors>,
    fallback_text_hidden: usize,
    quant_gs: usize,
) -> Result<Option<NativeAudioEncoder>> {
    let st_addr = Arc::as_ptr(safetensors).cast::<()>() as usize;
    let st_weak = Arc::downgrade(safetensors);

    let handles = {
        let mut guard = match st_registry().lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.retain(|e| e.st_weak.strong_count() > 0);
        if let Some(entry) = guard
            .iter()
            .find(|e| e.st_addr == st_addr && Weak::ptr_eq(&e.st_weak, &st_weak))
        {
            entry.detected.audio.clone().map(|kind| {
                (
                    kind,
                    entry.detected.quant_group_size,
                    Arc::clone(&entry.loaded_audio),
                    Arc::clone(&entry.audio_lock),
                )
            })
        } else {
            drop(guard);
            let detected =
                detect_native_checkpoint_towers(safetensors, None, fallback_text_hidden, quant_gs)?;
            if !detected.has_vision() && !detected.has_audio() {
                return Ok(None);
            }
            register_deferred_native_towers(safetensors, detected);
            let guard2 = match st_registry().lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard2
                .iter()
                .find(|e| e.st_addr == st_addr && Weak::ptr_eq(&e.st_weak, &st_weak))
                .and_then(|entry| {
                    entry.detected.audio.clone().map(|kind| {
                        (
                            kind,
                            entry.detected.quant_group_size,
                            Arc::clone(&entry.loaded_audio),
                            Arc::clone(&entry.audio_lock),
                        )
                    })
                })
        }
    };

    let Some((kind, gs, cell, init_lock)) = handles else {
        return Ok(None);
    };
    if let Some(existing) = cell.get() {
        return Ok(Some(existing.clone()));
    }
    let _guard = match init_lock.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(existing) = cell.get() {
        return Ok(Some(existing.clone()));
    }
    let loaded = match kind {
        DeferredNativeAudioKind::Gemma4(cfg) => NativeAudioEncoder::Gemma4(Arc::new(
            load_gemma4_audio_from_safetensors(safetensors, cfg, gs)?,
        )),
    };
    if let Err(concurrent) = cell.set(loaded) {
        tracing::debug!(
            family = concurrent.family_name(),
            "Native audio tower populated concurrently"
        );
    }
    cell.get()
        .cloned()
        .ok_or_else(|| Error::Compute("Native audio OnceLock empty after init".to_owned()))
        .map(Some)
}

/// Associate materialized native GGUF `mmproj` towers with an eagerly attached [`VisionPatchProjector`].
pub fn register_eager_mmproj_native_towers(
    projector: &Arc<VisionPatchProjector>,
    vision: Option<Arc<NativeVisionEncoder>>,
    audio: Option<Arc<NativeAudioEncoder>>,
) {
    if vision.is_none() && audio.is_none() {
        return;
    }
    let proj_addr = Arc::as_ptr(projector).cast::<()>() as usize;
    let proj_weak = Arc::downgrade(projector);
    let mut guard = match eager_mmproj_registry().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.retain(|e| e.proj_weak.strong_count() > 0);
    guard.retain(|e| !(e.proj_addr == proj_addr && Weak::ptr_eq(&e.proj_weak, &proj_weak)));
    guard.push(EagerMmprojEntry {
        proj_addr,
        proj_weak,
        vision,
        audio,
    });
}

/// Look up an eagerly attached native vision tower bound to `projector`.
#[must_use]
pub fn lookup_eager_mmproj_native_vision(
    projector: &Arc<VisionPatchProjector>,
) -> Option<Arc<NativeVisionEncoder>> {
    let proj_addr = Arc::as_ptr(projector).cast::<()>() as usize;
    let proj_weak = Arc::downgrade(projector);
    let guard = match eager_mmproj_registry().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard
        .iter()
        .find(|e| e.proj_addr == proj_addr && Weak::ptr_eq(&e.proj_weak, &proj_weak))
        .and_then(|e| e.vision.clone())
}

/// Look up an eagerly attached native audio tower bound to `projector`.
#[must_use]
pub fn lookup_eager_mmproj_native_audio(
    projector: &Arc<VisionPatchProjector>,
) -> Option<Arc<NativeAudioEncoder>> {
    let proj_addr = Arc::as_ptr(projector).cast::<()>() as usize;
    let proj_weak = Arc::downgrade(projector);
    let guard = match eager_mmproj_registry().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard
        .iter()
        .find(|e| e.proj_addr == proj_addr && Weak::ptr_eq(&e.proj_weak, &proj_weak))
        .and_then(|e| e.audio.clone())
}
