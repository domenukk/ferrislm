//! Lazy on-demand `mmproj-*.gguf` header registration and single-flight materialization.
//!
//! Text-only model loads validate the sibling `mmproj-*.gguf` header and tensor directory eagerly
//! (failing loudly on corrupt, truncated, or dimension-mismatched files while keeping RAM overhead
//! below 1 MiB) and defer decoding the ~1.7+ GB `f32` [`GenericVisionTower`] weights until the
//! first multimodal request invokes [`Model::ensure_vision_projector`] or
//! [`Model::ensure_vision_tower`].

#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
    time::Instant,
};

use flm_common::{Error, Result};
use flm_safetensors::GgufMappedStore;

use super::{
    mmproj::{
        MmprojMetadata, MmprojTensorNamer, MmprojTensorRole,
        load_mmproj_from_gguf_file_unregistered, parse_mmproj_metadata,
    },
    native_registry::{NativeAudioEncoder, NativeVisionEncoder},
    projector_registry::{GenericVisionTower, VisionTowerSpec},
};
use crate::{model::Model, modules::vision::VisionPatchProjector};

const ERR_MMPROJ_EMPTY_TENSORS: &str = "mmproj GGUF contains zero tensors";
const ERR_MMPROJ_MISSING_PATCH_EMBED: &str =
    "mmproj GGUF missing required patch embedding tensor (v.patch_embd.weight)";
const ERR_MMPROJ_ONCE_EMPTY: &str = "DeferredMmproj OnceLock empty after initialization";
const LOG_MMPROJ_REGISTERED: &str =
    "Registered lazy sibling mmproj GGUF (weights deferred until multimodal input)";
const LOG_MMPROJ_MATERIALIZED: &str = "Materialized lazy mmproj GGUF vision tower on demand";

/// Materialized `mmproj-*.gguf` vision projector, [`GenericVisionTower`], and optional native
/// specialized vision/audio towers (`Qwen3-VL`, `LFM3-VL`, `LFM3-Audio`).
#[derive(Debug, Clone)]
pub struct MmprojLoadedTowers {
    /// Patch projector attached to the language model.
    pub projector: Arc<VisionPatchProjector>,
    /// Full vision encoder + multimodal merger tower.
    pub tower: Arc<GenericVisionTower>,
    /// Optional specialized native vision encoder (`qwen3vl_merger`, `lfm3vl`).
    pub native_vision: Option<Arc<NativeVisionEncoder>>,
    /// Optional specialized native audio encoder (`lfm3a`).
    pub native_audio: Option<Arc<NativeAudioEncoder>>,
}

/// Validated lazy descriptor for a companion `mmproj-*.gguf` file materialized on first multimodal use.
#[derive(Clone)]
pub struct DeferredMmproj {
    path: PathBuf,
    metadata: MmprojMetadata,
    expected_hidden_size: usize,
    loaded: Arc<OnceLock<MmprojLoadedTowers>>,
    init_lock: Arc<Mutex<()>>,
}

impl std::fmt::Debug for DeferredMmproj {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeferredMmproj")
            .field("path", &self.path)
            .field("projector_kind", &self.metadata.projector_kind)
            .field("expected_hidden_size", &self.expected_hidden_size)
            .field("materialized", &self.is_materialized())
            .finish_non_exhaustive()
    }
}

impl DeferredMmproj {
    /// Construct a new deferred descriptor from an already-validated header.
    #[must_use]
    pub fn new(path: PathBuf, metadata: MmprojMetadata, expected_hidden_size: usize) -> Self {
        Self {
            path,
            metadata,
            expected_hidden_size,
            loaded: Arc::new(OnceLock::new()),
            init_lock: Arc::new(Mutex::new(())),
        }
    }

    /// Filesystem path of the companion `mmproj-*.gguf` file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Validated `mmproj` metadata parsed eagerly from the GGUF header.
    #[must_use]
    pub const fn metadata(&self) -> &MmprojMetadata {
        &self.metadata
    }

    /// Returns `true` once the vision tower weights have been decoded and cached in memory.
    #[must_use]
    pub fn is_materialized(&self) -> bool {
        self.loaded.get().is_some()
    }

    /// Materializes (on first call) and returns the decoded [`MmprojLoadedTowers`].
    ///
    /// Uses single-flight mutual exclusion so concurrent multimodal requests decode the file at
    /// most once, and never caches `Err` results so transient I/O failures remain retryable.
    ///
    /// # Errors
    /// Returns [`Error`] if reopening, decoding, or validating the `mmproj-*.gguf` file fails.
    pub fn get_or_load(&self) -> Result<&MmprojLoadedTowers> {
        if let Some(existing) = self.loaded.get() {
            return Ok(existing);
        }
        let _guard = match self.init_lock.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(existing) = self.loaded.get() {
            return Ok(existing);
        }
        let started = Instant::now();
        let pkg = load_mmproj_from_gguf_file_unregistered(&self.path)?;
        if pkg.metadata.vision_config.out_hidden_size != self.expected_hidden_size {
            return Err(Error::Config(format!(
                "mmproj '{}' projection_dim ({}) does not match language model hidden_size ({})",
                self.path.display(),
                pkg.metadata.vision_config.out_hidden_size,
                self.expected_hidden_size
            )));
        }
        let projector = Arc::new(pkg.projector);
        let tower = Arc::new(pkg.tower);
        crate::loader::multimodal_loader::register_generic_vision_tower_arc(
            projector.as_ref(),
            Arc::clone(&tower),
        );
        let towers = MmprojLoadedTowers {
            projector,
            tower,
            native_vision: pkg.native_vision,
            native_audio: pkg.native_audio,
        };
        if let Err(concurrent) = self.loaded.set(towers) {
            tracing::debug!(
                path = %self.path.display(),
                patch_size = concurrent.projector.patch_size,
                "DeferredMmproj populated concurrently"
            );
        }
        tracing::info!(
            mmproj = %self.path.display(),
            kind = self.metadata.projector_kind.canonical_name(),
            elapsed_ms = %started.elapsed().as_millis(),
            "{LOG_MMPROJ_MATERIALIZED}"
        );
        self.loaded
            .get()
            .ok_or_else(|| Error::Compute(ERR_MMPROJ_ONCE_EMPTY.to_owned()))
    }
}

/// Validates an `mmproj-*.gguf` file header and tensor directory without decoding any weight bytes.
///
/// Checks GGUF v3 header integrity, `clip`/`mtmd` metadata, `out_hidden_size == expected_hidden_size`,
/// [`VisionTowerSpec`] resolution, non-empty tensor directory, and patch embedding tensor presence.
///
/// # Errors
/// Returns [`Error`] if the file is unreadable, truncated, invalid GGUF, missing required metadata
/// or patch-embedding tensors, or has a `projection_dim` mismatch.
pub fn validate_mmproj_gguf_header(
    mmproj_path: &Path,
    expected_hidden_size: usize,
) -> Result<MmprojMetadata> {
    let store = GgufMappedStore::open(mmproj_path)?;
    let metadata = parse_mmproj_metadata(store.metadata())?;
    if metadata.vision_config.out_hidden_size != expected_hidden_size {
        return Err(Error::Config(format!(
            "mmproj '{}' projection_dim ({}) does not match language model hidden_size ({expected_hidden_size})",
            mmproj_path.display(),
            metadata.vision_config.out_hidden_size
        )));
    }
    if metadata.has_audio_encoder
        && let Some(audio_dim) = metadata.audio_projection_dim
        && audio_dim != expected_hidden_size
    {
        return Err(Error::Config(format!(
            "mmproj '{}' audio projection_dim ({audio_dim}) does not match language model hidden_size ({expected_hidden_size})",
            mmproj_path.display()
        )));
    }
    let spec = VisionTowerSpec::from_kind_and_config(
        metadata.projector_kind,
        metadata.vision_config.clone(),
    )?;
    if spec.patch_embedding.patch_dim() == 0 {
        return Err(Error::Config(format!(
            "mmproj '{}' resolved zero patch_dim",
            mmproj_path.display()
        )));
    }
    if store.tensors().is_empty() {
        return Err(Error::Tensor(format!(
            "mmproj '{}': {ERR_MMPROJ_EMPTY_TENSORS}",
            mmproj_path.display()
        )));
    }
    if MmprojTensorNamer::resolve_in_store(&store, MmprojTensorRole::PatchEmbedWeight).is_none() {
        return Err(Error::Tensor(format!(
            "mmproj '{}': {ERR_MMPROJ_MISSING_PATCH_EMBED}",
            mmproj_path.display()
        )));
    }
    Ok(metadata)
}

/// Validates a companion `mmproj-*.gguf` header and registers it on `model` for lazy on-demand
/// materialization on the first multimodal request.
///
/// # Errors
/// Returns [`Error`] if the `mmproj` header, tensor directory, or `projection_dim` is invalid.
pub fn register_lazy_mmproj_gguf(model: &mut Model, mmproj_path: &Path) -> Result<MmprojMetadata> {
    let metadata = validate_mmproj_gguf_header(mmproj_path, model.config.hidden_size)?;
    model.deferred_mmproj = Some(DeferredMmproj::new(
        mmproj_path.to_path_buf(),
        metadata.clone(),
        model.config.hidden_size,
    ));
    tracing::info!(
        mmproj = %mmproj_path.display(),
        kind = metadata.projector_kind.canonical_name(),
        "{LOG_MMPROJ_REGISTERED}"
    );
    Ok(metadata)
}
