//! Content-addressed attachment persistence, MIME detection, and garbage collection.

use std::{
    collections::{HashMap, HashSet},
    fmt,
    ops::Deref,
    path::{Path, PathBuf},
    sync::Arc,
};

use sha2::{Digest, Sha256};
#[cfg(not(target_arch = "wasm32"))]
use tokio::io::AsyncWriteExt;

pub use crate::types::AttachmentRef;
use crate::{error::ChatError, store::StoreFuture, tree::ConversationTree};

/// Default maximum allowable attachment size: 10 MiB (10 * 1024 * 1024 bytes).
pub const DEFAULT_MAX_ATTACHMENT_BYTES: usize = 10 * 1024 * 1024;

/// Subdirectory name for attachment blob storage.
pub const DIR_ATTACHMENTS: &str = "attachments";

/// File extension for content-addressed attachment blobs.
pub const EXT_BLOB: &str = "blob";

/// MIME type string for generic binary octet streams.
pub const MIME_OCTET_STREAM: &str = "application/octet-stream";
/// MIME type string for PNG images.
pub const MIME_PNG: &str = "image/png";
/// MIME type string for JPEG images.
pub const MIME_JPEG: &str = "image/jpeg";
/// MIME type string for GIF images.
pub const MIME_GIF: &str = "image/gif";
/// MIME type string for WebP images.
pub const MIME_WEBP: &str = "image/webp";
/// MIME type string for PDF documents.
pub const MIME_PDF: &str = "application/pdf";
/// MIME type string for JSON documents.
pub const MIME_JSON: &str = "application/json";
/// MIME type string for plain text.
pub const MIME_TEXT_PLAIN: &str = "text/plain";
/// MIME type string for Markdown text.
pub const MIME_TEXT_MARKDOWN: &str = "text/markdown";
/// MIME type string for Rust source code.
pub const MIME_TEXT_RUST: &str = "text/x-rust";
/// MIME type string for Python source code.
pub const MIME_TEXT_PYTHON: &str = "text/x-python";
/// MIME type string for HTML text.
pub const MIME_TEXT_HTML: &str = "text/html";
/// MIME type string for CSV tabular data.
pub const MIME_TEXT_CSV: &str = "text/csv";
/// MIME type string for WAV audio recordings.
pub const MIME_AUDIO_WAV: &str = "audio/wav";
/// MIME type string for MP3 audio files.
pub const MIME_AUDIO_MPEG: &str = "audio/mpeg";
/// MIME type string for OGG Opus/Vorbis audio files.
pub const MIME_AUDIO_OGG: &str = "audio/ogg";
/// MIME type string for `WebM` audio recordings.
pub const MIME_AUDIO_WEBM: &str = "audio/webm";
/// MIME type string for MP4 / M4A audio files.
pub const MIME_AUDIO_MP4: &str = "audio/mp4";
/// MIME type string for FLAC lossless audio files.
pub const MIME_AUDIO_FLAC: &str = "audio/flac";
/// MIME type string for `WebM` video containers.
pub const MIME_VIDEO_WEBM: &str = "video/webm";
/// MIME type string for MP4 video containers.
pub const MIME_VIDEO_MP4: &str = "video/mp4";

/// Magic bytes prefix for PNG files.
pub const MAGIC_PNG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
/// Magic bytes prefix for JPEG files.
pub const MAGIC_JPEG: &[u8; 3] = b"\xFF\xD8\xFF";
/// Magic bytes prefix for `GIF87a` files.
pub const MAGIC_GIF87: &[u8; 6] = b"GIF87a";
/// Magic bytes prefix for `GIF89a` files.
pub const MAGIC_GIF89: &[u8; 6] = b"GIF89a";
/// Magic bytes prefix for PDF files.
pub const MAGIC_PDF: &[u8; 4] = b"%PDF";
/// Magic bytes RIFF chunk header.
pub const MAGIC_RIFF: &[u8; 4] = b"RIFF";
/// Magic bytes WEBP format identifier.
pub const MAGIC_WEBP: &[u8; 4] = b"WEBP";
/// Magic bytes WAVE format identifier inside RIFF containers.
pub const MAGIC_WAVE: &[u8; 4] = b"WAVE";
/// Magic bytes prefix for Ogg audio containers (`OggS`).
pub const MAGIC_OGGS: &[u8; 4] = b"OggS";
/// Magic bytes prefix for `ID3v2` MP3 audio tags (`ID3`).
pub const MAGIC_ID3: &[u8; 3] = b"ID3";
/// Magic bytes prefix for FLAC audio containers (`fLaC`).
pub const MAGIC_FLAC: &[u8; 4] = b"fLaC";

/// Strongly typed content-addressed attachment identifier (SHA-256 hex digest).
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct AttachmentId(pub String);

impl AttachmentId {
    /// Creates a validated attachment identifier from a hex string.
    ///
    /// # Errors
    /// Returns [`ChatError::MalformedId`] if the string is not a 64-character lowercase hex digest.
    pub fn new(hash: impl Into<String>) -> Result<Self, ChatError> {
        let s = hash.into();
        if s.len() != 64 || !s.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(ChatError::MalformedId {
                details: format!("invalid attachment SHA-256 hex digest '{s}'"),
            });
        }
        Ok(Self(s.to_ascii_lowercase()))
    }

    /// Creates an attachment identifier from raw 32-byte digest array.
    #[must_use]
    pub fn from_bytes(bytes: &[u8; 32]) -> Self {
        use std::fmt::Write;
        let mut s = String::with_capacity(64);
        for b in bytes {
            let write_res = write!(s, "{b:02x}");
            debug_assert!(write_res.is_ok());
        }
        Self(s)
    }

    /// Accesses the raw hex digest string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Deref for AttachmentId {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for AttachmentId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for AttachmentId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Computes the SHA-256 hex digest and attachment identifier for data.
#[must_use]
pub fn compute_sha256(data: &[u8]) -> (AttachmentId, String) {
    let mut hasher = Sha256::new();
    hasher.update(data);
    let digest: [u8; 32] = hasher.finalize().into();
    let id = AttachmentId::from_bytes(&digest);
    let hex_str = id.as_str().to_owned();
    (id, hex_str)
}

/// Detects the MIME type of content based on magic bytes, filename extension, or UTF-8 text analysis.
#[must_use]
pub fn detect_mime(data: &[u8], filename: &str) -> &'static str {
    if data.starts_with(MAGIC_PNG) {
        return MIME_PNG;
    }
    if data.starts_with(MAGIC_JPEG) {
        return MIME_JPEG;
    }
    if data.starts_with(MAGIC_GIF87) || data.starts_with(MAGIC_GIF89) {
        return MIME_GIF;
    }
    if data.starts_with(MAGIC_PDF) {
        return MIME_PDF;
    }
    if data.len() >= 12 && data.starts_with(MAGIC_RIFF) {
        if data.get(8..12) == Some(MAGIC_WEBP) {
            return MIME_WEBP;
        }
        if data.get(8..12) == Some(MAGIC_WAVE) {
            return MIME_AUDIO_WAV;
        }
    }
    if data.starts_with(MAGIC_OGGS) {
        return MIME_AUDIO_OGG;
    }
    if data.starts_with(MAGIC_ID3) {
        return MIME_AUDIO_MPEG;
    }
    if data.starts_with(MAGIC_FLAC) {
        return MIME_AUDIO_FLAC;
    }

    detect_mime_from_extension_or_content(data, filename)
}

fn is_explicit_audio_only_container(data: &[u8], filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    if lower.contains("audio") || lower.contains("voice") || lower.contains("dictation") {
        return true;
    }
    let has_soun = data.windows(4).any(|w| w == b"soun");
    let has_vide = data.windows(4).any(|w| w == b"vide");
    if has_soun && !has_vide {
        return true;
    }
    let has_webm_audio = data.windows(6).any(|w| w == b"A_OPUS" || w == b"A_VORB");
    let has_webm_video = data
        .windows(5)
        .any(|w| w == b"V_VP8" || w == b"V_VP9" || w == b"V_AV1");
    has_webm_audio && !has_webm_video
}

fn detect_mime_from_extension_or_content(data: &[u8], filename: &str) -> &'static str {
    let ext = Path::new(filename).extension().and_then(|e| e.to_str());

    match ext {
        Some(e) if e.eq_ignore_ascii_case("png") => MIME_PNG,
        Some(e) if e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg") => MIME_JPEG,
        Some(e) if e.eq_ignore_ascii_case("gif") => MIME_GIF,
        Some(e) if e.eq_ignore_ascii_case("webp") => MIME_WEBP,
        Some(e) if e.eq_ignore_ascii_case("wav") => MIME_AUDIO_WAV,
        Some(e) if e.eq_ignore_ascii_case("mp3") => MIME_AUDIO_MPEG,
        Some(e) if e.eq_ignore_ascii_case("ogg") || e.eq_ignore_ascii_case("opus") => {
            MIME_AUDIO_OGG
        }
        Some(e) if e.eq_ignore_ascii_case("webm") => {
            if is_explicit_audio_only_container(data, filename) {
                MIME_AUDIO_WEBM
            } else {
                MIME_VIDEO_WEBM
            }
        }
        Some(e) if e.eq_ignore_ascii_case("m4a") => MIME_AUDIO_MP4,
        Some(e) if e.eq_ignore_ascii_case("mp4") => {
            if is_explicit_audio_only_container(data, filename) {
                MIME_AUDIO_MP4
            } else {
                MIME_VIDEO_MP4
            }
        }
        Some(e) if e.eq_ignore_ascii_case("flac") => MIME_AUDIO_FLAC,
        Some(e) if e.eq_ignore_ascii_case("pdf") => MIME_PDF,
        Some(e) if e.eq_ignore_ascii_case("json") => MIME_JSON,
        Some(e) if e.eq_ignore_ascii_case("md") || e.eq_ignore_ascii_case("markdown") => {
            MIME_TEXT_MARKDOWN
        }
        Some(e) if e.eq_ignore_ascii_case("rs") => MIME_TEXT_RUST,
        Some(e) if e.eq_ignore_ascii_case("py") => MIME_TEXT_PYTHON,
        Some(e) if e.eq_ignore_ascii_case("html") || e.eq_ignore_ascii_case("htm") => {
            MIME_TEXT_HTML
        }
        Some(e) if e.eq_ignore_ascii_case("csv") => MIME_TEXT_CSV,
        Some(e) if e.eq_ignore_ascii_case("txt") => MIME_TEXT_PLAIN,
        _ => {
            if std::str::from_utf8(data).is_ok() {
                MIME_TEXT_PLAIN
            } else {
                MIME_OCTET_STREAM
            }
        }
    }
}

/// Canonical URI prefix for browser OPFS content-addressed media storage (`docs/design/application_surface.md` §21.1).
pub const OPFS_MEDIA_DB_URI_PREFIX: &str = "opfs://ferrislm_media_db/";

/// Strongly-typed audio and vision media MIME classification (`docs/design/application_surface.md` §21.1, §21.5).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum MediaMimeKind {
    /// RIFF WAVE PCM audio (`audio/wav`).
    AudioWav,
    /// `WebM` audio container (`audio/webm`).
    AudioWebm,
    /// Ogg Opus/Vorbis audio container (`audio/ogg`).
    AudioOgg,
    /// MP3 / MPEG audio stream (`audio/mpeg`).
    AudioMpeg,
    /// PNG lossless raster image (`image/png`).
    ImagePng,
    /// JPEG compressed raster image (`image/jpeg`).
    ImageJpeg,
    /// WebP image container (`image/webp`).
    ImageWebp,
}

impl MediaMimeKind {
    /// Returns the canonical IANA MIME type string for this media kind.
    #[must_use]
    pub const fn as_mime_str(self) -> &'static str {
        match self {
            Self::AudioWav => MIME_AUDIO_WAV,
            Self::AudioWebm => MIME_AUDIO_WEBM,
            Self::AudioOgg => MIME_AUDIO_OGG,
            Self::AudioMpeg => MIME_AUDIO_MPEG,
            Self::ImagePng => MIME_PNG,
            Self::ImageJpeg => MIME_JPEG,
            Self::ImageWebp => MIME_WEBP,
        }
    }

    /// Parses a MIME string into a typed [`MediaMimeKind`], if it is a supported audio or vision media type.
    #[must_use]
    pub fn from_mime_str(mime: &str) -> Option<Self> {
        let normalized = mime.split(';').next().unwrap_or(mime).trim();
        if normalized.eq_ignore_ascii_case(MIME_AUDIO_WAV)
            || normalized.eq_ignore_ascii_case("audio/x-wav")
        {
            Some(Self::AudioWav)
        } else if normalized.eq_ignore_ascii_case(MIME_AUDIO_WEBM) {
            Some(Self::AudioWebm)
        } else if normalized.eq_ignore_ascii_case(MIME_AUDIO_OGG) {
            Some(Self::AudioOgg)
        } else if normalized.eq_ignore_ascii_case(MIME_AUDIO_MPEG)
            || normalized.eq_ignore_ascii_case("audio/mp3")
        {
            Some(Self::AudioMpeg)
        } else if normalized.eq_ignore_ascii_case(MIME_PNG) {
            Some(Self::ImagePng)
        } else if normalized.eq_ignore_ascii_case(MIME_JPEG)
            || normalized.eq_ignore_ascii_case("image/jpg")
        {
            Some(Self::ImageJpeg)
        } else if normalized.eq_ignore_ascii_case(MIME_WEBP) {
            Some(Self::ImageWebp)
        } else {
            None
        }
    }

    /// Detects a [`MediaMimeKind`] directly from raw payload bytes and filename.
    #[must_use]
    pub fn detect(data: &[u8], filename: &str) -> Option<Self> {
        Self::from_mime_str(detect_mime(data, filename))
    }

    /// Returns `true` if this media kind is an audio recording or audio clip.
    #[must_use]
    pub const fn is_audio(self) -> bool {
        matches!(
            self,
            Self::AudioWav | Self::AudioWebm | Self::AudioOgg | Self::AudioMpeg
        )
    }

    /// Returns `true` if this media kind is a raster image/photo.
    #[must_use]
    pub const fn is_image(self) -> bool {
        matches!(self, Self::ImagePng | Self::ImageJpeg | Self::ImageWebp)
    }

    /// Returns the standard file extension (without leading dot) for this media kind.
    #[must_use]
    pub const fn default_extension(self) -> &'static str {
        match self {
            Self::AudioWav => "wav",
            Self::AudioWebm => "webm",
            Self::AudioOgg => "ogg",
            Self::AudioMpeg => "mp3",
            Self::ImagePng => "png",
            Self::ImageJpeg => "jpg",
            Self::ImageWebp => "webp",
        }
    }
}

impl fmt::Display for MediaMimeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_mime_str())
    }
}

/// Abstract persistence trait for content-addressed SHA-256 attachment blobs across native and web targets.
pub trait AttachmentStoreBackend: Send + Sync {
    /// Stores an attachment payload by computing its SHA-256 digest and detecting its MIME type.
    fn store_blob<'a>(
        &'a self,
        name: &'a str,
        data: &'a [u8],
        explicit_mime: Option<&'a str>,
    ) -> StoreFuture<'a, AttachmentRef>;

    /// Loads the raw bytes for a validated [`AttachmentId`].
    fn load_blob<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, Vec<u8>>;

    /// Checks whether an attachment blob exists for `id`.
    fn blob_exists<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, bool>;

    /// Deletes an attachment blob if present, returning `true` if removed.
    fn delete_blob<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, bool>;
}

/// Report summarizing the outcome of an attachment garbage collection run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
pub struct GcReport {
    /// Number of attachment blobs scanned on disk.
    pub scanned_blobs: usize,
    /// Number of unreferenced attachment blobs deleted.
    pub deleted_blobs: usize,
    /// Total bytes of disk space freed by deletion.
    pub freed_bytes: u64,
}

/// Content-addressed store for attachment blobs (`<base_dir>/attachments/<sha256>.blob` on native,
/// in-memory fallback on `wasm32`).
#[derive(Debug, Clone)]
pub struct AttachmentStore {
    dir: PathBuf,
    max_bytes: usize,
    #[cfg(target_arch = "wasm32")]
    wasm_blobs: Arc<tokio::sync::RwLock<HashMap<String, Vec<u8>>>>,
}

impl PartialEq for AttachmentStore {
    fn eq(&self, other: &Self) -> bool {
        self.dir == other.dir && self.max_bytes == other.max_bytes
    }
}

impl Eq for AttachmentStore {}

impl AttachmentStore {
    /// Creates a new `AttachmentStore` rooted at `base_dir / attachments`.
    #[must_use]
    pub fn new(base_dir: impl Into<PathBuf>, max_bytes: usize) -> Self {
        let base = base_dir.into();
        Self {
            dir: base.join(DIR_ATTACHMENTS),
            max_bytes,
            #[cfg(target_arch = "wasm32")]
            wasm_blobs: Arc::new(tokio::sync::RwLock::new(HashMap::new())),
        }
    }

    /// Accesses the underlying attachments directory.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Accesses the configured maximum attachment byte size.
    #[must_use]
    pub const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Returns the on-disk path for a given SHA-256 hex digest.
    #[must_use]
    pub fn blob_path(&self, hash: &str) -> PathBuf {
        self.dir.join(format!("{hash}.{EXT_BLOB}"))
    }

    /// Stores attachment data content-addressed by its SHA-256 digest.
    ///
    /// # Errors
    /// Returns [`ChatError::AttachmentTooLarge`] if the payload exceeds configured capacity,
    /// or [`ChatError::Io`] on filesystem error.
    pub async fn store(
        &self,
        name: &str,
        data: &[u8],
        explicit_mime: Option<&str>,
    ) -> Result<AttachmentRef, ChatError> {
        let size_bytes = data.len();
        if size_bytes > self.max_bytes {
            return Err(ChatError::AttachmentTooLarge {
                size: size_bytes,
                max: self.max_bytes,
            });
        }

        let (attachment_id, hash) = compute_sha256(data);
        let mime_type = if let Some(m) = explicit_mime.filter(|s| !s.trim().is_empty()) {
            m.to_owned()
        } else {
            detect_mime(data, name).to_owned()
        };

        #[cfg(not(target_arch = "wasm32"))]
        {
            tokio::fs::create_dir_all(&self.dir).await?;
            let target_path = self.blob_path(attachment_id.as_str());

            let exists = match tokio::fs::try_exists(&target_path).await {
                Ok(exists) => exists,
                Err(err) => {
                    tracing::warn!("Failed checking attachment existence: {err:?}");
                    false
                }
            };

            if !exists {
                let tmp_path = self.dir.join(format!(
                    "{}.tmp.{}",
                    attachment_id.as_str(),
                    uuid::Uuid::new_v4()
                ));
                let mut file = tokio::fs::File::create(&tmp_path).await?;
                file.write_all(data).await?;
                file.sync_all().await?;
                tokio::fs::rename(&tmp_path, &target_path).await?;
            }
        }

        #[cfg(target_arch = "wasm32")]
        {
            let mut blobs = self.wasm_blobs.write().await;
            blobs
                .entry(attachment_id.as_str().to_owned())
                .or_insert_with(|| data.to_vec());
        }

        let u64_size = match u64::try_from(size_bytes) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!("attachment size exceeded u64 limit: {err}");
                u64::MAX
            }
        };

        cache_stored_blob(&hash, data);

        Ok(AttachmentRef {
            hash,
            name: name.to_owned(),
            mime_type,
            size_bytes: u64_size,
        })
    }

    /// Synchronously reads raw attachment bytes for a given SHA-256 digest (`L102.F.1`).
    ///
    /// # Errors
    /// Returns [`ChatError::AttachmentNotFound`] if the blob does not exist.
    pub fn read_sync(&self, hash: &str) -> Result<Vec<u8>, ChatError> {
        let validated_id = AttachmentId::new(hash)?;
        if let Some(cached) = lookup_cached_blob(validated_id.as_str()) {
            return Ok(cached);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let path = self.blob_path(validated_id.as_str());
            match std::fs::read(&path) {
                Ok(bytes) => {
                    cache_stored_blob(validated_id.as_str(), &bytes);
                    Ok(bytes)
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    Err(ChatError::AttachmentNotFound {
                        hash: validated_id.as_str().to_owned(),
                    })
                }
                Err(err) => Err(ChatError::from(err)),
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            Err(ChatError::AttachmentNotFound {
                hash: validated_id.as_str().to_owned(),
            })
        }
    }

    /// Resolves an [`AttachmentRef`] against this [`AttachmentStore`] into a typed [`flm_tokenizer::ContentPart`] (`Image` / `Audio` / `Text`, `L102.F.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the attachment digest is malformed or the blob is absent.
    pub fn resolve_content_part(
        &self,
        att: &AttachmentRef,
    ) -> Result<flm_tokenizer::ContentPart, ChatError> {
        let bytes = self.read_sync(&att.hash)?;
        Ok(resolve_bytes_to_content_part(att, &bytes))
    }

    /// Reads raw attachment data for a given SHA-256 digest.
    ///
    /// # Errors
    /// Returns [`ChatError::AttachmentNotFound`] if the blob does not exist,
    /// or [`ChatError::Io`] if reading fails.
    pub async fn read(&self, hash: &str) -> Result<Vec<u8>, ChatError> {
        let validated_id = AttachmentId::new(hash)?;
        if let Some(cached) = lookup_cached_blob(validated_id.as_str()) {
            return Ok(cached);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let path = self.blob_path(validated_id.as_str());
            match tokio::fs::read(&path).await {
                Ok(bytes) => {
                    cache_stored_blob(validated_id.as_str(), &bytes);
                    Ok(bytes)
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    Err(ChatError::AttachmentNotFound {
                        hash: validated_id.as_str().to_owned(),
                    })
                }
                Err(err) => Err(ChatError::from(err)),
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let blobs = self.wasm_blobs.read().await;
            blobs
                .get(validated_id.as_str())
                .cloned()
                .ok_or_else(|| ChatError::AttachmentNotFound {
                    hash: validated_id.as_str().to_owned(),
                })
        }
    }

    /// Checks whether an attachment blob exists for the given SHA-256 digest.
    pub async fn exists(&self, hash: &str) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let path = self.blob_path(hash);
            match tokio::fs::try_exists(&path).await {
                Ok(exists) => exists,
                Err(err) => {
                    tracing::warn!("Failed checking attachment existence: {err:?}");
                    false
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let blobs = self.wasm_blobs.read().await;
            blobs.contains_key(hash)
        }
    }

    /// Lists all stored attachment blob SHA-256 hashes and their sizes.
    ///
    /// # Errors
    /// Returns [`ChatError::Io`] if reading the directory fails.
    pub async fn list_blobs(&self) -> Result<Vec<(String, u64)>, ChatError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let exists = match tokio::fs::try_exists(&self.dir).await {
                Ok(exists) => exists,
                Err(err) => {
                    tracing::warn!("Failed checking attachment existence: {err:?}");
                    false
                }
            };
            if !exists {
                return Ok(Vec::new());
            }

            let mut entries = tokio::fs::read_dir(&self.dir).await?;
            let mut results = Vec::new();

            while let Some(entry) = entries.next_entry().await? {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some(EXT_BLOB)
                    && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
                {
                    let meta = entry.metadata().await?;
                    results.push((stem.to_owned(), meta.len()));
                }
            }
            Ok(results)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let results = {
                let blobs = self.wasm_blobs.read().await;
                blobs
                    .iter()
                    .map(|(k, v)| (k.clone(), v.len() as u64))
                    .collect()
            };
            Ok(results)
        }
    }

    /// Scans the attachments directory and deletes unreferenced blobs.
    ///
    /// # Errors
    /// Returns [`ChatError::Io`] on filesystem inspection or deletion errors.
    pub async fn gc_unreferenced_attachments(
        &self,
        active_hashes: &HashSet<String>,
    ) -> Result<GcReport, ChatError> {
        let blobs = self.list_blobs().await?;
        let mut report = GcReport {
            scanned_blobs: blobs.len(),
            deleted_blobs: 0,
            freed_bytes: 0,
        };

        for (hash, size) in blobs {
            if !active_hashes.contains(&hash) {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let path = self.blob_path(&hash);
                    match tokio::fs::remove_file(&path).await {
                        Ok(()) => {
                            invalidate_cached_blob(&hash);
                            report.deleted_blobs = report.deleted_blobs.saturating_add(1);
                            report.freed_bytes = report.freed_bytes.saturating_add(size);
                        }
                        Err(err) => {
                            tracing::warn!(
                                "failed deleting unreferenced blob {}: {err}",
                                path.display()
                            );
                        }
                    }
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let removed = self.wasm_blobs.write().await.remove(&hash).is_some();
                    if removed {
                        invalidate_cached_blob(&hash);
                        report.deleted_blobs = report.deleted_blobs.saturating_add(1);
                        report.freed_bytes = report.freed_bytes.saturating_add(size);
                    }
                }
            }
        }

        Ok(report)
    }
}

impl AttachmentStoreBackend for AttachmentStore {
    fn store_blob<'a>(
        &'a self,
        name: &'a str,
        data: &'a [u8],
        explicit_mime: Option<&'a str>,
    ) -> StoreFuture<'a, AttachmentRef> {
        Box::pin(async move { self.store(name, data, explicit_mime).await })
    }

    fn load_blob<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, Vec<u8>> {
        Box::pin(async move { self.read(id.as_str()).await })
    }

    fn blob_exists<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, bool> {
        Box::pin(async move { Ok(self.exists(id.as_str()).await) })
    }

    fn delete_blob<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, bool> {
        Box::pin(async move {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let path = self.blob_path(id.as_str());
                if !self.exists(id.as_str()).await {
                    return Ok(false);
                }
                tokio::fs::remove_file(&path).await?;
                invalidate_cached_blob(id.as_str());
                Ok(true)
            }
            #[cfg(target_arch = "wasm32")]
            {
                let removed = self.wasm_blobs.write().await.remove(id.as_str()).is_some();
                if removed {
                    invalidate_cached_blob(id.as_str());
                }
                Ok(removed)
            }
        })
    }
}

/// Callback contract for host-managed attachment storage.
///
/// Bridges `AttachmentStoreService` over `opfs://ferrislm_media_db/<sha256>` or `IndexedDB`.
pub trait HostAttachmentCallbacks: Send + Sync + fmt::Debug {
    /// Stores a content-addressed binary blob at `opfs_uri` (`opfs://ferrislm_media_db/<sha256>`).
    fn put_blob<'a>(
        &'a self,
        opfs_uri: &'a str,
        hash: &'a str,
        mime_type: &'a str,
        data: &'a [u8],
    ) -> StoreFuture<'a, ()>;

    /// Reads a content-addressed binary blob from `opfs_uri` (`opfs://ferrislm_media_db/<sha256>`).
    fn get_blob<'a>(&'a self, opfs_uri: &'a str, hash: &'a str)
    -> StoreFuture<'a, Option<Vec<u8>>>;

    /// Deletes a content-addressed binary blob from `opfs_uri`.
    fn remove_blob<'a>(&'a self, opfs_uri: &'a str, hash: &'a str) -> StoreFuture<'a, bool>;

    /// Lists all stored `(hash, size_bytes)` pairs in the host attachment store.
    fn list_blobs(&self) -> StoreFuture<'_, Vec<(String, u64)>>;
}

/// Stored entry in [`SharedMemoryAttachmentBackend`] simulating `opfs://ferrislm_media_db/<sha256>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostStoredBlob {
    /// Canonical OPFS URI (`opfs://ferrislm_media_db/<sha256>`).
    pub opfs_uri: String,
    /// Detected or explicit MIME type.
    pub mime_type: String,
    /// Raw payload bytes.
    pub bytes: Vec<u8>,
}

/// Thread-safe host storage backend simulating browser OPFS (`opfs://ferrislm_media_db/<sha256>`)
/// across store reloads and tab restarts.
#[derive(Debug, Default, Clone)]
pub struct SharedMemoryAttachmentBackend {
    blobs: Arc<tokio::sync::RwLock<HashMap<String, HostStoredBlob>>>,
}

impl SharedMemoryAttachmentBackend {
    /// Creates a new empty `SharedMemoryAttachmentBackend`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            blobs: Arc::new(tokio::sync::RwLock::new(HashMap::new())),
        }
    }

    /// Inspects a stored blob entry by SHA-256 hash.
    pub async fn inspect_blob(&self, hash: &str) -> Option<HostStoredBlob> {
        let guard = self.blobs.read().await;
        guard.get(hash).cloned()
    }
}

impl HostAttachmentCallbacks for SharedMemoryAttachmentBackend {
    fn put_blob<'a>(
        &'a self,
        opfs_uri: &'a str,
        hash: &'a str,
        mime_type: &'a str,
        data: &'a [u8],
    ) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            self.blobs.write().await.insert(
                hash.to_owned(),
                HostStoredBlob {
                    opfs_uri: opfs_uri.to_owned(),
                    mime_type: mime_type.to_owned(),
                    bytes: data.to_vec(),
                },
            );
            Ok(())
        })
    }

    fn get_blob<'a>(
        &'a self,
        _opfs_uri: &'a str,
        hash: &'a str,
    ) -> StoreFuture<'a, Option<Vec<u8>>> {
        Box::pin(async move {
            let guard = self.blobs.read().await;
            Ok(guard.get(hash).map(|entry| entry.bytes.clone()))
        })
    }

    fn remove_blob<'a>(&'a self, _opfs_uri: &'a str, hash: &'a str) -> StoreFuture<'a, bool> {
        Box::pin(async move {
            let mut guard = self.blobs.write().await;
            Ok(guard.remove(hash).is_some())
        })
    }

    fn list_blobs(&self) -> StoreFuture<'_, Vec<(String, u64)>> {
        Box::pin(async move {
            let list = self
                .blobs
                .read()
                .await
                .iter()
                .map(|(hash, blob)| (hash.clone(), blob.bytes.len() as u64))
                .collect();
            Ok(list)
        })
    }
}

/// Browser & Flutter `DartFnFuture` callback bridge for content-addressed media blobs.
///
/// Persists blobs at `opfs://ferrislm_media_db/<sha256>` (`docs/design/application_surface.md` §21.1).
#[derive(Debug, Clone)]
pub struct HostCallbackAttachmentStore {
    callbacks: Arc<dyn HostAttachmentCallbacks>,
    max_bytes: usize,
}

mod attachments_tail;
pub(crate) use attachments_tail::lookup_cached_blob;
pub use attachments_tail::{
    MAX_GLOBAL_BLOB_CACHE_BYTES, MAX_GLOBAL_BLOB_CACHE_ENTRIES, calculate_attachment_refcounts,
    extract_pdf_text_streams, global_blob_cache_stats, resolve_attachment_ref_part,
};
use attachments_tail::{cache_stored_blob, invalidate_cached_blob, resolve_bytes_to_content_part};
