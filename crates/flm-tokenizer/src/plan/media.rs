//! Media attachment descriptions, slot identifiers, content sources, and merged token grids (`docs/design/multimodal_tokenizer.md` §2, §4.1).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Strongly-typed newtype identifier for a content-addressed media slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MediaSlotId(u32);

impl MediaSlotId {
    /// Create a new media slot identifier.
    #[must_use]
    pub const fn new(id: u32) -> Self {
        Self(id)
    }

    /// Return the raw integer slot ID.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Return the index as a `usize` for array indexing.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl std::fmt::Display for MediaSlotId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "slot-{}", self.0)
    }
}

impl From<u32> for MediaSlotId {
    fn from(id: u32) -> Self {
        Self(id)
    }
}

/// Discriminant describing the modality category of a media input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MediaKind {
    /// 2D Static Image input.
    Image,
    /// 3D Video sequence input (frames over time).
    Video,
    /// 1D Audio waveform / Mel spectrogram input.
    Audio,
}

impl MediaKind {
    /// Returns a human-readable identifier string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
            Self::Audio => "audio",
        }
    }
}

impl std::fmt::Display for MediaKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Dimensions of a media input in merged token units (`docs/design/multimodal_tokenizer.md` §2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MediaGrid {
    /// Temporal dimension in merged token units (1 for still images).
    pub t: u16,
    /// Height dimension in merged token units.
    pub h: u16,
    /// Width dimension in merged token units.
    pub w: u16,
}

impl MediaGrid {
    /// Create a new media grid specification.
    #[must_use]
    pub const fn new(t: u16, h: u16, w: u16) -> Self {
        Self { t, h, w }
    }

    /// Total number of merged LLM tokens occupied by this media grid ($t \cdot h \cdot w$).
    #[must_use]
    pub const fn token_count(&self) -> usize {
        (self.t as usize) * (self.h as usize) * (self.w as usize)
    }

    /// Whether this grid occupies zero tokens.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.token_count() == 0
    }

    /// Coordinate maximum span across `(t, h, w)`.
    #[must_use]
    pub const fn max_span(&self) -> u32 {
        let max_hw = if self.h > self.w {
            self.h as u32
        } else {
            self.w as u32
        };
        if (self.t as u32) > max_hw {
            self.t as u32
        } else {
            max_hw
        }
    }

    /// Compute HF `image_grid_thw` coordinates in patch units.
    #[must_use]
    pub fn image_grid_thw(&self, kind: crate::processor::MediaProcessorKind) -> [u32; 3] {
        match kind {
            crate::processor::MediaProcessorKind::Qwen2Vl
            | crate::processor::MediaProcessorKind::Qwen25Vl => [
                u32::from(self.t),
                u32::from(self.h).saturating_mul(2),
                u32::from(self.w).saturating_mul(2),
            ],
            crate::processor::MediaProcessorKind::Gemma3 => [
                u32::from(self.t),
                u32::from(self.h).saturating_mul(4),
                u32::from(self.w).saturating_mul(4),
            ],
            _ => [u32::from(self.t), u32::from(self.h), u32::from(self.w)],
        }
    }
}

/// Storage source of media attachment bytes.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MediaSource {
    /// Content-addressed SHA-256 reference in attachment store (`AttachmentStore`).
    StoreRef([u8; 32]),
    /// Inline media payload (ephemeral in-memory).
    Inline,
    /// Inline raw media bytes.
    Bytes(Vec<u8>),
    /// Path on local filesystem.
    Path(PathBuf),
}

/// Content-addressed media slot referenced by [`super::PlanSegment::Media`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaSlot {
    /// SHA-256 digest of the raw media bytes plus processor fingerprint.
    pub digest: [u8; 32],
    /// Modality kind.
    pub kind: MediaKind,
    /// Merged token grid dimensions.
    pub grid: MediaGrid,
    /// Byte source.
    pub source: MediaSource,
    /// Optional placeholder token ID (e.g. `<|image_pad|>`, `<image_soft_token>`).
    pub placeholder_id: Option<u32>,
}

impl MediaSlot {
    /// Create a new media slot.
    #[must_use]
    pub const fn new(
        digest: [u8; 32],
        kind: MediaKind,
        grid: MediaGrid,
        source: MediaSource,
    ) -> Self {
        Self {
            digest,
            kind,
            grid,
            source,
            placeholder_id: None,
        }
    }

    /// Set the placeholder token ID for this media slot.
    #[must_use]
    pub const fn with_placeholder_id(mut self, placeholder_id: u32) -> Self {
        self.placeholder_id = Some(placeholder_id);
        self
    }

    /// Return the optional placeholder token ID.
    #[must_use]
    pub const fn placeholder_id(&self) -> Option<u32> {
        self.placeholder_id
    }

    /// Resolve the raw media payload bytes from [`MediaSource::Bytes`], [`MediaSource::Path`],
    /// or a registered [`MediaRef`] for [`MediaSource::StoreRef`].
    #[must_use]
    pub fn resolve_payload_bytes(&self) -> Option<Vec<u8>> {
        match &self.source {
            MediaSource::Bytes(bytes) if !bytes.is_empty() => Some(bytes.clone()),
            MediaSource::Path(path) => match std::fs::read(path) {
                Ok(bytes) => Some(bytes),
                Err(err) => {
                    tracing::debug!(
                        "Failed to read media payload path '{}': {err}",
                        path.display()
                    );
                    None
                }
            },
            MediaSource::StoreRef(digest) => MediaRef(*digest)
                .payload_bytes()
                .map(|arc| arc.as_ref().to_vec()),
            MediaSource::Bytes(_) | MediaSource::Inline => MediaRef(self.digest)
                .payload_bytes()
                .map(|arc| arc.as_ref().to_vec()),
        }
    }
}

/// Maximum payload size retained in the in-memory `MediaRef` metadata registry (`32 MiB`).
const MAX_RETAINED_MEDIA_PAYLOAD_BYTES: usize = 32 * 1024 * 1024;

/// Character length of a 32-byte SHA-256 digest in hexadecimal format.
pub const SHA256_HEX_LEN: usize = 64;
/// Number of hexadecimal characters per byte.
pub const HEX_CHARS_PER_BYTE: usize = 2;
/// Hexadecimal radix.
pub const HEX_RADIX: u32 = 16;
/// ASCII hex character lookup table.
const HEX_CHARS: &[u8; 16] = b"0123456789abcdef";

/// Strongly-typed 32-byte SHA-256 digest referencing content-addressed media attachment bytes
/// stored in `AttachmentStore` (`docs/design/multimodal_tokenizer.md` §4.4, §5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MediaRef(pub [u8; 32]);

impl MediaRef {
    /// Create a media reference directly from a 32-byte SHA-256 digest array.
    #[must_use]
    pub const fn new(digest: [u8; 32]) -> Self {
        Self(digest)
    }

    /// Access the underlying 32-byte digest array.
    #[must_use]
    pub const fn as_bytes(&self) -> [u8; 32] {
        self.0
    }

    /// Access a borrowed reference to the underlying 32-byte digest array.
    #[must_use]
    pub const fn digest(&self) -> &[u8; 32] {
        &self.0
    }

    /// Format as a 64-character lowercase hex string without dynamic formatting overhead.
    #[must_use]
    pub fn to_hex(&self) -> String {
        let mut s = String::with_capacity(SHA256_HEX_LEN);
        for &b in &self.0 {
            let high = (b >> 4) as usize;
            let low = (b & 0x0F) as usize;
            let ch_hi = HEX_CHARS.get(high).copied().unwrap_or(b'0');
            let ch_lo = HEX_CHARS.get(low).copied().unwrap_or(b'0');
            s.push(char::from(ch_hi));
            s.push(char::from(ch_lo));
        }
        s
    }

    /// Parse a 64-character hex string into a `MediaRef`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if string is not 64 hex characters.
    pub fn from_hex(hex: &str) -> flm_common::Result<Self> {
        let trimmed = hex.trim();
        if trimmed.len() != SHA256_HEX_LEN {
            return Err(flm_common::Error::Config(format!(
                "Invalid MediaRef hex length {}: expected {SHA256_HEX_LEN} hex chars",
                trimmed.len()
            )));
        }
        let mut digest = [0u8; 32];
        for (i, byte) in digest.iter_mut().enumerate() {
            let start = i.saturating_mul(HEX_CHARS_PER_BYTE);
            let end = start.saturating_add(HEX_CHARS_PER_BYTE);
            let s = trimmed
                .get(start..end)
                .ok_or_else(|| flm_common::Error::Config("Hex slice out of range".to_owned()))?;
            *byte = u8::from_str_radix(s, HEX_RADIX).map_err(|e| {
                flm_common::Error::Config(format!("Invalid hex in MediaRef '{s}': {e}"))
            })?;
        }
        Ok(Self(digest))
    }

    /// Compute a `MediaRef` from raw data bytes using SHA-256 and record its decoded byte length and perceptual digest.
    #[must_use]
    pub fn from_bytes(data: &[u8]) -> Self {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        hasher.update(data);
        let hash = hasher.finalize();
        let mut digest = [0u8; 32];
        digest.copy_from_slice(&hash);
        let perceptual = compute_perceptual_digest(data);
        let payload_bytes = if data.len() <= MAX_RETAINED_MEDIA_PAYLOAD_BYTES {
            Some(std::sync::Arc::<[u8]>::from(data))
        } else {
            None
        };
        record_media_ref_meta(
            digest,
            MediaRefMeta {
                decoded_byte_len: data.len(),
                perceptual_digest: perceptual,
                payload_bytes,
            },
        );
        Self(digest)
    }

    /// Validate that `data` is non-empty and compute a `MediaRef` with recorded decoded byte length and perceptual digest.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if `data` is empty.
    pub fn from_validated_bytes(data: &[u8]) -> flm_common::Result<Self> {
        if data.is_empty() {
            return Err(flm_common::Error::Config(
                "MediaRef decoded payload bytes cannot be empty".into(),
            ));
        }
        Ok(Self::from_bytes(data))
    }

    /// Return the decoded payload byte length recorded for this `MediaRef`, or `0` if constructed from a raw digest.
    #[must_use]
    pub fn decoded_byte_len(&self) -> usize {
        lookup_media_ref_meta(&self.0).map_or(0, |meta| meta.decoded_byte_len)
    }

    /// Alias for [`Self::decoded_byte_len`].
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.decoded_byte_len()
    }

    /// Return the 32-byte perceptual/byte-distribution digest recorded for this `MediaRef`.
    #[must_use]
    pub fn perceptual_digest(&self) -> [u8; 32] {
        lookup_media_ref_meta(&self.0).map_or(self.0, |meta| meta.perceptual_digest)
    }

    /// Return the retained raw payload bytes recorded for this `MediaRef`, if available.
    #[must_use]
    pub fn payload_bytes(&self) -> Option<std::sync::Arc<[u8]>> {
        lookup_media_ref_meta(&self.0).and_then(|meta| meta.payload_bytes)
    }
}

#[derive(Debug, Clone)]
struct MediaRefMeta {
    decoded_byte_len: usize,
    perceptual_digest: [u8; 32],
    payload_bytes: Option<std::sync::Arc<[u8]>>,
}

/// Maximum number of entries retained in the process-wide `MediaRef` metadata registry (`64`).
pub const MAX_MEDIA_META_REGISTRY_ENTRIES: usize = 64;

/// Maximum total retained payload bytes in the process-wide `MediaRef` metadata registry (`128 MiB`).
pub const MAX_MEDIA_META_REGISTRY_BYTES: usize = 128 * 1024 * 1024;

#[derive(Default)]
struct BoundedMediaMetaRegistry {
    order: std::collections::VecDeque<([u8; 32], usize)>,
    entries: std::collections::HashMap<[u8; 32], MediaRefMeta>,
    total_payload_bytes: usize,
}

impl BoundedMediaMetaRegistry {
    fn get_touch(&mut self, digest: &[u8; 32]) -> Option<MediaRefMeta> {
        let found = self.entries.get(digest).cloned()?;
        if let Some(pos) = self.order.iter().position(|(k, _)| k == digest)
            && let Some(entry) = self.order.remove(pos)
        {
            self.order.push_back(entry);
        }
        Some(found)
    }

    fn insert_bounded(&mut self, digest: [u8; 32], mut meta: MediaRefMeta) {
        let mut payload_len = meta.payload_bytes.as_ref().map_or(0, |b| b.len());
        if payload_len > MAX_MEDIA_META_REGISTRY_BYTES {
            meta.payload_bytes = None;
            payload_len = 0;
        }
        if let Some(prev) = self.entries.remove(&digest) {
            let prev_len = prev.payload_bytes.as_ref().map_or(0, |b| b.len());
            self.total_payload_bytes = self.total_payload_bytes.saturating_sub(prev_len);
            self.order.retain(|(k, _)| k != &digest);
        }
        while self.order.len() >= MAX_MEDIA_META_REGISTRY_ENTRIES
            || (payload_len > 0
                && self.total_payload_bytes.saturating_add(payload_len)
                    > MAX_MEDIA_META_REGISTRY_BYTES)
        {
            let Some((evicted_key, evicted_len)) = self.order.pop_front() else {
                break;
            };
            drop(self.entries.remove(&evicted_key));
            self.total_payload_bytes = self.total_payload_bytes.saturating_sub(evicted_len);
        }
        self.total_payload_bytes = self.total_payload_bytes.saturating_add(payload_len);
        self.order.push_back((digest, payload_len));
        drop(self.entries.insert(digest, meta));
    }
}

fn media_meta_registry() -> &'static std::sync::Mutex<BoundedMediaMetaRegistry> {
    static REGISTRY: std::sync::OnceLock<std::sync::Mutex<BoundedMediaMetaRegistry>> =
        std::sync::OnceLock::new();
    REGISTRY.get_or_init(|| std::sync::Mutex::new(BoundedMediaMetaRegistry::default()))
}

fn record_media_ref_meta(digest: [u8; 32], meta: MediaRefMeta) {
    match media_meta_registry().lock() {
        Ok(mut guard) => {
            guard.insert_bounded(digest, meta);
        }
        Err(err) => {
            tracing::warn!("media_meta_registry lock poisoned: {err}");
            err.into_inner().insert_bounded(digest, meta);
        }
    }
}

fn lookup_media_ref_meta(digest: &[u8; 32]) -> Option<MediaRefMeta> {
    match media_meta_registry().lock() {
        Ok(mut guard) => guard.get_touch(digest),
        Err(err) => {
            tracing::warn!("media_meta_registry lock poisoned: {err}");
            err.into_inner().get_touch(digest)
        }
    }
}

fn compute_perceptual_digest(data: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    if data.is_empty() {
        return out;
    }
    let len = data.len();
    for (bucket_idx, slot) in out.iter_mut().enumerate() {
        let start = match bucket_idx.saturating_mul(len).checked_div(32).as_ref() {
            Some(&val) => val,
            None => 0,
        };
        let raw_end = match bucket_idx
            .saturating_add(1)
            .saturating_mul(len)
            .checked_div(32)
            .as_ref()
        {
            Some(&val) => val,
            None => 0,
        };
        let end = raw_end.max(start.saturating_add(1)).min(len);
        let slice = data.get(start..end).unwrap_or(&[]);
        let mut sum: u64 = 0;
        let mut diff_acc: u8 = 0;
        let mut prev = match slice.first() {
            Some(&val) => val,
            None => 0,
        };
        for &b in slice {
            sum = sum.wrapping_add(u64::from(b));
            diff_acc = diff_acc.rotate_left(1) ^ b.wrapping_sub(prev);
            prev = b;
        }
        let avg = match sum.checked_div(slice.len() as u64).as_ref() {
            Some(&val) => val,
            None => 0,
        };
        let mean = match u8::try_from(avg).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        *slot = mean ^ diff_acc;
    }
    out
}

impl std::fmt::Display for MediaRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl From<[u8; 32]> for MediaRef {
    fn from(digest: [u8; 32]) -> Self {
        Self(digest)
    }
}

impl Serialize for MediaRef {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for MediaRef {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum WireMediaRef {
            Hex(String),
            Bytes([u8; 32]),
        }

        match WireMediaRef::deserialize(deserializer)? {
            WireMediaRef::Hex(hex) => Self::from_hex(&hex).map_err(serde::de::Error::custom),
            WireMediaRef::Bytes(bytes) => Ok(Self(bytes)),
        }
    }
}

#[cfg(test)]
mod media_registry_eviction_tests {
    use super::{MAX_MEDIA_META_REGISTRY_ENTRIES, MediaRef};

    #[test]
    fn media_meta_registry_enforces_lru_entry_cap_without_unbounded_growth() {
        let mut refs = Vec::with_capacity(MAX_MEDIA_META_REGISTRY_ENTRIES + 4);
        for idx in 0..(MAX_MEDIA_META_REGISTRY_ENTRIES + 4) {
            let payload = format!("media-eviction-fixture-{idx:04}").into_bytes();
            refs.push(MediaRef::from_bytes(&payload));
        }
        assert!(
            refs[0].payload_bytes().is_none(),
            "oldest MediaRef past MAX_MEDIA_META_REGISTRY_ENTRIES must be evicted"
        );
        assert!(
            refs[MAX_MEDIA_META_REGISTRY_ENTRIES + 3]
                .payload_bytes()
                .is_some(),
            "newest MediaRef must remain resident in bounded registry"
        );
    }
}
