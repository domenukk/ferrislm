//! Cryptographic verification, sidecar manifest persistence, and safetensors header padding alignment.

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use sha2::{Digest, Sha256};

#[cfg(not(target_arch = "wasm32"))]
use crate::types::HubDownloadProgress;
#[cfg(not(target_arch = "wasm32"))]
use crate::types::VerifiedManifest;
use crate::{
    error::{HubError, Result},
    types::ArtefactDigest,
};

/// Pure-Rust streaming SHA-1 hasher initialized with a git blob header (`b"blob {len}\0"`).
#[derive(Debug, Clone)]
pub struct GitBlobSha1Hasher {
    state: [u32; 5],
    buffer: [u8; 64],
    buffer_len: usize,
    total_bits: u64,
}

impl GitBlobSha1Hasher {
    /// Construct a new SHA-1 hasher initialized with the git blob prefix `b"blob <content_len>\0"`.
    #[must_use]
    pub fn new(content_len: u64) -> Self {
        let mut hasher = Self {
            state: [
                0x6745_2301,
                0xEFCD_AB89,
                0x98BA_DCFE,
                0x1032_5476,
                0xC3D2_E1F0,
            ],
            buffer: [0u8; 64],
            buffer_len: 0,
            total_bits: 0,
        };
        let header = format!("blob {content_len}\0");
        hasher.update(header.as_bytes());
        hasher
    }

    /// Feed a slice of bytes into the SHA-1 state machine.
    pub fn update(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            let space = 64usize.saturating_sub(self.buffer_len);
            let take = data.len().min(space);
            if let (Some(dest), Some((head, tail))) = (
                self.buffer
                    .get_mut(self.buffer_len..self.buffer_len.saturating_add(take)),
                data.split_at_checked(take),
            ) {
                dest.copy_from_slice(head);
                self.buffer_len = self.buffer_len.saturating_add(take);
                self.total_bits = self.total_bits.wrapping_add((take as u64).wrapping_mul(8));
                if self.buffer_len == 64 {
                    let block = self.buffer;
                    self.compress_block(&block);
                    self.buffer_len = 0;
                }
                data = tail;
            } else {
                break;
            }
        }
    }

    /// Finalize the SHA-1 digest and return the 40-character lowercase hex string.
    #[must_use]
    pub fn finalize_hex(mut self) -> String {
        let bit_len = self.total_bits;
        self.update(&[0x80]);
        while self.buffer_len != 56 {
            self.update(&[0x00]);
        }
        let len_bytes = bit_len.to_be_bytes();
        self.update(&len_bytes);
        let [s0, s1, s2, s3, s4] = self.state;
        format!("{s0:08x}{s1:08x}{s2:08x}{s3:08x}{s4:08x}")
    }

    fn compress_block(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 80];
        for (i, &chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            if let Some(slot) = w.get_mut(i) {
                *slot = u32::from_be_bytes(chunk);
            }
        }
        for i in 16..80 {
            if let (Some(&w3), Some(&w8), Some(&w14), Some(&w16)) =
                (w.get(i - 3), w.get(i - 8), w.get(i - 14), w.get(i - 16))
                && let Some(slot) = w.get_mut(i)
            {
                *slot = (w3 ^ w8 ^ w14 ^ w16).rotate_left(1);
            }
        }

        let [s0_init, s1_init, s2_init, s3_init, s4_init] = self.state;
        let (mut s0, mut s1, mut s2, mut s3, mut s4) =
            (s0_init, s1_init, s2_init, s3_init, s4_init);

        for (i, &word) in w.iter().enumerate() {
            let (func_val, round_k) = if i < 20 {
                ((s1 & s2) | ((!s1) & s3), 0x5A82_7999_u32)
            } else if i < 40 {
                (s1 ^ s2 ^ s3, 0x6ED9_EBA1_u32)
            } else if i < 60 {
                ((s1 & s2) | (s1 & s3) | (s2 & s3), 0x8F1B_BCDC_u32)
            } else {
                (s1 ^ s2 ^ s3, 0xCA62_C1D6_u32)
            };
            let temp = s0
                .rotate_left(5)
                .wrapping_add(func_val)
                .wrapping_add(s4)
                .wrapping_add(round_k)
                .wrapping_add(word);
            s4 = s3;
            s3 = s2;
            s2 = s1.rotate_left(30);
            s1 = s0;
            s0 = temp;
        }

        self.state = [
            s0_init.wrapping_add(s0),
            s1_init.wrapping_add(s1),
            s2_init.wrapping_add(s2),
            s3_init.wrapping_add(s3),
            s4_init.wrapping_add(s4),
        ];
    }
}

/// Compute the 40-character lowercase hex git blob SHA-1 (`b"blob {len}\0" ++ bytes`).
#[must_use]
pub fn compute_git_blob_sha1_hex(bytes: &[u8]) -> String {
    let mut hasher = GitBlobSha1Hasher::new(bytes.len() as u64);
    hasher.update(bytes);
    hasher.finalize_hex()
}

/// Compute the 64-character lowercase hex SHA-256 of `bytes`.
#[must_use]
pub fn compute_sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// Streaming cryptographic digest verifier supporting both `ArtefactDigest::Sha256` and `ArtefactDigest::GitBlobSha1` (`L67.4.2`).
#[derive(Debug, Clone)]
pub enum StreamDigestVerifier {
    /// Streaming SHA-256 verifier.
    Sha256 {
        /// Expected 64-character hex SHA-256.
        expected: String,
        /// Active SHA-256 hasher.
        hasher: Sha256,
    },
    /// Streaming git blob SHA-1 verifier.
    GitBlobSha1 {
        /// Expected 40-character hex git blob SHA-1.
        expected: String,
        /// Active git blob SHA-1 hasher.
        hasher: GitBlobSha1Hasher,
    },
}

impl StreamDigestVerifier {
    /// Construct a new streaming digest verifier for `expected_digest` and `total_bytes`.
    #[must_use]
    pub fn new(expected_digest: &ArtefactDigest, total_bytes: u64) -> Self {
        match expected_digest {
            ArtefactDigest::Sha256(exp) => Self::Sha256 {
                expected: exp.clone(),
                hasher: Sha256::new(),
            },
            ArtefactDigest::GitBlobSha1(exp) => Self::GitBlobSha1 {
                expected: exp.clone(),
                hasher: GitBlobSha1Hasher::new(total_bytes),
            },
        }
    }

    /// Feed a chunk of downloaded bytes into the verifier.
    pub fn update(&mut self, data: &[u8]) {
        match self {
            Self::Sha256 { hasher, .. } => hasher.update(data),
            Self::GitBlobSha1 { hasher, .. } => hasher.update(data),
        }
    }

    /// Reset the streaming digest verifier back to byte offset `0` (e.g. when `If-Range` triggers a `200 OK` full restart, `L104.E.1`).
    pub fn reset(&mut self, total_bytes: u64) {
        match self {
            Self::Sha256 { hasher, .. } => {
                *hasher = Sha256::new();
            }
            Self::GitBlobSha1 { hasher, .. } => {
                *hasher = GitBlobSha1Hasher::new(total_bytes);
            }
        }
    }

    /// Finalize the hash and verify it against the expected digest.
    ///
    /// # Errors
    /// Returns [`HubError::ChecksumMismatch`] if the computed digest does not match `expected`.
    pub fn finalize(self, path: &str) -> Result<String> {
        let (expected, actual) = match self {
            Self::Sha256 { expected, hasher } => (expected, hex::encode(hasher.finalize())),
            Self::GitBlobSha1 { expected, hasher } => (expected, hasher.finalize_hex()),
        };
        if actual.eq_ignore_ascii_case(&expected) {
            Ok(actual)
        } else {
            Err(HubError::ChecksumMismatch {
                path: path.to_owned(),
                expected,
                actual,
            })
        }
    }
}

/// Persistent resume metadata written alongside `<file>.part` in `<file>.part.meta` (`L104.E.1`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PartTransferMeta {
    /// Upstream HTTP `ETag` observed for `If-Range` resumption.
    pub etag: Option<String>,
    /// Expected total byte length of the target file.
    pub expected_size: u64,
    /// Number of logical network bytes committed to `<file>.part`.
    pub committed_bytes: u64,
}

/// Returns the path to `<file>.part.meta` for a `.part` transfer (`L104.E.1`).
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn part_meta_sidecar_path(part_path: &Path) -> std::path::PathBuf {
    std::path::PathBuf::from(format!("{}.meta", part_path.display()))
}

/// Persists `<file>.part.meta` (`{ etag, expected_size, committed_bytes }`, `L104.E.1`).
#[cfg(not(target_arch = "wasm32"))]
pub async fn write_part_meta_sidecar(part_path: &Path, meta: &PartTransferMeta) {
    static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let meta_path = part_meta_sidecar_path(part_path);
    match serde_json::to_vec(meta) {
        Ok(json_bytes) => {
            let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let tmp_path = std::path::PathBuf::from(format!("{}.{seq}.tmp", meta_path.display()));
            if let Err(err) = tokio::fs::write(&tmp_path, &json_bytes).await {
                tracing::debug!(path = %tmp_path.display(), error = %err, "Failed writing .part.meta.tmp");
                return;
            }
            if let Err(err) = tokio::fs::rename(&tmp_path, &meta_path).await {
                tracing::debug!(path = %meta_path.display(), error = %err, "Failed renaming .part.meta.tmp");
            }
        }
        Err(err) => {
            tracing::debug!(path = %meta_path.display(), error = %err, "Failed serializing .part.meta");
        }
    }
}

/// Loads `<file>.part.meta` if present and valid (`L104.E.1`).
#[cfg(not(target_arch = "wasm32"))]
pub async fn read_part_meta_sidecar(part_path: &Path) -> Option<PartTransferMeta> {
    let meta_path = part_meta_sidecar_path(part_path);
    let Ok(bytes) = tokio::fs::read(&meta_path).await else {
        return None;
    };
    match serde_json::from_slice::<PartTransferMeta>(&bytes) {
        Ok(meta) => Some(meta),
        Err(err) => {
            tracing::debug!(path = %meta_path.display(), error = %err, "Invalid .part.meta content");
            None
        }
    }
}

/// Removes `<file>.part.meta` if present (`L104.E.1`).
#[cfg(not(target_arch = "wasm32"))]
pub async fn remove_part_meta_sidecar(part_path: &Path) {
    let meta_path = part_meta_sidecar_path(part_path);
    if matches!(tokio::fs::try_exists(&meta_path).await, Ok(true))
        && let Err(err) = tokio::fs::remove_file(&meta_path).await
    {
        tracing::debug!(path = %meta_path.display(), error = %err, "Failed removing .part.meta");
    }
}

/// Per-part byte range descriptor and crash-safe resumption state inside `<file>.part.meta` (`L106.H.1`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MultipartPartMeta {
    /// 0-based part index (`0..N`).
    pub part_index: usize,
    /// Starting byte offset of this range (`[offset, offset + size)`).
    pub offset: u64,
    /// Total byte length of this range (`size > 0`).
    pub size: u64,
    /// Number of bytes written and persisted for this part (`0..=size`).
    pub completed_bytes: u64,
}

impl MultipartPartMeta {
    /// Returns `true` when every byte of `[offset, offset + size)` has been persisted.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        self.completed_bytes >= self.size
    }

    /// Inclusive end byte offset (`offset + size - 1`) for `Range: bytes=<start>-<end>`.
    #[must_use]
    pub const fn end_byte_inclusive(&self) -> u64 {
        self.offset.saturating_add(self.size).saturating_sub(1)
    }

    /// Next resume byte offset (`offset + completed_bytes`).
    #[must_use]
    pub const fn resume_offset(&self) -> u64 {
        self.offset.saturating_add(self.completed_bytes)
    }
}

/// Persistent multipart range transfer metadata stored in `<file>.part.meta` (`L106.H.1`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MultipartTransferMeta {
    /// Upstream HTTP `ETag` observed for `If-Range` resumption.
    pub etag: Option<String>,
    /// Expected total byte length of the target file.
    pub expected_size: u64,
    /// Total network bytes committed across all parts (`sum(parts[i].completed_bytes)`).
    pub committed_bytes: u64,
    /// Non-overlapping part ranges covering `[0, expected_size)`.
    #[serde(default)]
    pub parts: Vec<MultipartPartMeta>,
}

/// Partitions `total_size` into `N` non-overlapping `[offset, offset + size)` byte ranges
/// using `min_part_bytes` (`100 MiB` default) and `max_parts` (`16` default, `L106.H.1`).
#[must_use]
pub fn plan_multipart_ranges(
    total_size: u64,
    min_part_bytes: u64,
    max_parts: usize,
) -> Vec<MultipartPartMeta> {
    if total_size == 0 {
        return Vec::new();
    }
    let effective_min = min_part_bytes.max(1);
    let effective_max = max_parts.max(2);
    let raw_parts = usize::try_from(total_size.div_euclid(effective_min)).unwrap_or(effective_max);
    let num_parts = raw_parts.clamp(2, effective_max);
    let num_parts_u64 = u64::try_from(num_parts).unwrap_or(2);
    let base_size = total_size.div_euclid(num_parts_u64).max(1);

    let mut parts = Vec::with_capacity(num_parts);
    let mut current_offset = 0u64;
    for idx in 0..num_parts {
        let remaining = total_size.saturating_sub(current_offset);
        if remaining == 0 {
            break;
        }
        let size = if idx + 1 == num_parts {
            remaining
        } else {
            base_size.min(remaining)
        };
        parts.push(MultipartPartMeta {
            part_index: idx,
            offset: current_offset,
            size,
            completed_bytes: 0,
        });
        current_offset = current_offset.saturating_add(size);
    }
    parts
}

/// Persists `<file>.part.meta` with per-part `completed_bytes` offsets (`L106.H.1`).
#[cfg(not(target_arch = "wasm32"))]
pub async fn write_multipart_meta_sidecar(part_path: &Path, meta: &MultipartTransferMeta) {
    static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let meta_path = part_meta_sidecar_path(part_path);
    match serde_json::to_vec(meta) {
        Ok(json_bytes) => {
            let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let tmp_path = std::path::PathBuf::from(format!("{}.{seq}.tmp", meta_path.display()));
            if let Err(err) = tokio::fs::write(&tmp_path, &json_bytes).await {
                tracing::debug!(path = %tmp_path.display(), error = %err, "Failed writing multipart .part.meta.tmp");
                return;
            }
            if let Err(err) = tokio::fs::rename(&tmp_path, &meta_path).await {
                tracing::debug!(path = %meta_path.display(), error = %err, "Failed renaming multipart .part.meta.tmp");
            }
        }
        Err(err) => {
            tracing::debug!(path = %meta_path.display(), error = %err, "Failed serializing multipart .part.meta");
        }
    }
}

/// Loads `<file>.part.meta` including per-part `completed_bytes` offsets if present (`L106.H.1`).
#[cfg(not(target_arch = "wasm32"))]
pub async fn read_multipart_meta_sidecar(part_path: &Path) -> Option<MultipartTransferMeta> {
    let meta_path = part_meta_sidecar_path(part_path);
    let bytes = match tokio::fs::read(&meta_path).await {
        Ok(b) => b,
        Err(err) => {
            tracing::trace!(path = %meta_path.display(), error = %err, "No multipart .part.meta sidecar found");
            return None;
        }
    };
    match serde_json::from_slice::<MultipartTransferMeta>(&bytes) {
        Ok(meta) => Some(meta),
        Err(err) => {
            tracing::debug!(path = %meta_path.display(), error = %err, "Invalid multipart .part.meta content");
            None
        }
    }
}

/// Pure-Rust resumable FIPS 180-4 SHA-256 state machine whose 32-byte `[u32; 8]` state words
/// can be persisted in a 64-byte `.repack.cursor` at any 64-byte block boundary (`L104.E.1`, `L103.A.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResumableSha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_bytes: u64,
}

const SHA256_INIT_STATE: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

impl Default for ResumableSha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl ResumableSha256 {
    /// Construct a fresh SHA-256 state machine at offset 0.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: SHA256_INIT_STATE,
            buffer: [0u8; 64],
            buffer_len: 0,
            total_bytes: 0,
        }
    }

    /// Restore a SHA-256 state machine from a 64-byte-aligned checkpoint (`committed_bytes % 64 == 0`).
    #[must_use]
    pub const fn from_checkpoint(state: [u32; 8], committed_bytes: u64) -> Self {
        Self {
            state,
            buffer: [0u8; 64],
            buffer_len: 0,
            total_bytes: committed_bytes,
        }
    }

    /// Current 32-byte (`[u32; 8]`) compression state words.
    #[must_use]
    pub const fn state_words(&self) -> [u32; 8] {
        self.state
    }

    /// Total bytes fed into this hasher so far.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Feed a slice of bytes into the SHA-256 state machine.
    pub fn update(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            let space = 64usize.saturating_sub(self.buffer_len);
            let take = data.len().min(space);
            if let (Some(dest), Some((head, tail))) = (
                self.buffer
                    .get_mut(self.buffer_len..self.buffer_len.saturating_add(take)),
                data.split_at_checked(take),
            ) {
                dest.copy_from_slice(head);
                self.buffer_len = self.buffer_len.saturating_add(take);
                self.total_bytes = self.total_bytes.saturating_add(take as u64);
                if self.buffer_len == 64 {
                    let block = self.buffer;
                    self.compress_block(&block);
                    self.buffer_len = 0;
                }
                data = tail;
            } else {
                break;
            }
        }
    }

    /// Finalize the SHA-256 digest and return the 64-character lowercase hex string.
    #[must_use]
    pub fn finalize_hex(mut self) -> String {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.update(&[0x80]);
        while self.buffer_len != 56 {
            self.update(&[0x00]);
        }
        let len_bytes = bit_len.to_be_bytes();
        self.update(&len_bytes);
        let [v0, v1, v2, v3, v4, v5, v6, v7] = self.state;
        format!("{v0:08x}{v1:08x}{v2:08x}{v3:08x}{v4:08x}{v5:08x}{v6:08x}{v7:08x}")
    }

    fn compress_block(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, &chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            if let Some(slot) = w.get_mut(i) {
                *slot = u32::from_be_bytes(chunk);
            }
        }
        for i in 16..64 {
            if let (Some(&w15), Some(&w2), Some(&w16), Some(&w7)) =
                (w.get(i - 15), w.get(i - 2), w.get(i - 16), w.get(i - 7))
                && let Some(slot) = w.get_mut(i)
            {
                let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
                let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
                *slot = w16.wrapping_add(s0).wrapping_add(w7).wrapping_add(s1);
            }
        }

        let [s0, s1, s2, s3, s4, s5, s6, s7] = self.state;
        let (mut v0, mut v1, mut v2, mut v3, mut v4, mut v5, mut v6, mut v7) =
            (s0, s1, s2, s3, s4, s5, s6, s7);

        for (&k_round, &w_round) in SHA256_K.iter().zip(w.iter()) {
            let s1_val = v4.rotate_right(6) ^ v4.rotate_right(11) ^ v4.rotate_right(25);
            let ch = (v4 & v5) ^ ((!v4) & v6);
            let temp1 = v7
                .wrapping_add(s1_val)
                .wrapping_add(ch)
                .wrapping_add(k_round)
                .wrapping_add(w_round);
            let s0_val = v0.rotate_right(2) ^ v0.rotate_right(13) ^ v0.rotate_right(22);
            let maj = (v0 & v1) ^ (v0 & v2) ^ (v1 & v2);
            let temp2 = s0_val.wrapping_add(maj);

            v7 = v6;
            v6 = v5;
            v5 = v4;
            v4 = v3.wrapping_add(temp1);
            v3 = v2;
            v2 = v1;
            v1 = v0;
            v0 = temp1.wrapping_add(temp2);
        }

        self.state = [
            s0.wrapping_add(v0),
            s1.wrapping_add(v1),
            s2.wrapping_add(v2),
            s3.wrapping_add(v3),
            s4.wrapping_add(v4),
            s5.wrapping_add(v5),
            s6.wrapping_add(v6),
            s7.wrapping_add(v7),
        ];
    }
}

/// Returns the path to the sidecar `.pad` metadata file for a `.part` transfer.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn pad_sidecar_path(part_path: &Path) -> std::path::PathBuf {
    std::path::PathBuf::from(format!("{}.pad", part_path.display()))
}

/// Records the number of `0x20` header padding bytes inserted into a `.part` file.
#[cfg(not(target_arch = "wasm32"))]
pub async fn write_pad_sidecar(part_path: &Path, extra_padding: usize) {
    if extra_padding == 0 {
        return;
    }
    let pad_path = pad_sidecar_path(part_path);
    if let Err(err) = tokio::fs::write(&pad_path, extra_padding.to_string()).await {
        tracing::debug!(
            path = %pad_path.display(),
            error = %err,
            "Failed writing .pad sidecar file"
        );
    }
}

/// Removes the sidecar `.pad` metadata file if present.
#[cfg(not(target_arch = "wasm32"))]
pub async fn remove_pad_sidecar(part_path: &Path) {
    let pad_path = pad_sidecar_path(part_path);
    if matches!(tokio::fs::try_exists(&pad_path).await, Ok(true))
        && let Err(err) = tokio::fs::remove_file(&pad_path).await
    {
        tracing::debug!(
            path = %pad_path.display(),
            error = %err,
            "Failed removing .pad sidecar file"
        );
    }
}

/// Inspects a `.part` file's `.pad` sidecar for extra header padding bytes.
///
/// Determines how many `0x20` (ASCII space) padding bytes were inserted into its `.safetensors` header.
#[cfg(not(target_arch = "wasm32"))]
pub async fn detect_part_extra_padding(part_path: &Path) -> u64 {
    let pad_path = pad_sidecar_path(part_path);
    let Ok(text) = tokio::fs::read_to_string(&pad_path).await else {
        return 0;
    };
    match text.trim().parse::<u64>() {
        Ok(val) => val,
        Err(err) => {
            tracing::warn!(path = %pad_path.display(), error = %err, "Invalid pad sidecar content");
            0
        }
    }
}

/// Computes the extra header padding on disk for a completed file given its manifest `expected_size`.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn detect_completed_extra_padding(path: &Path, disk_len: u64, expected_size: u64) -> u64 {
    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if file_name.ends_with(".safetensors") && disk_len > expected_size {
        let diff = disk_len - expected_size;
        if diff < 4096 {
            return diff;
        }
    }
    0
}

#[cfg(not(target_arch = "wasm32"))]
async fn hash_file_span_into(
    file: &mut tokio::fs::File,
    path: &Path,
    mut remaining: u64,
    chunk_size: usize,
    buf: &mut [u8],
    sink: &mut impl FnMut(&[u8]),
) -> Result<()> {
    use tokio::io::AsyncReadExt;

    while remaining > 0 {
        let max_read = usize::try_from(remaining).map_or(chunk_size, |rem| rem.min(chunk_size));
        let slice = match buf.get_mut(..max_read) {
            Some(s) => s,
            None => buf,
        };
        let n = file.read(slice).await.map_err(|e| HubError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
        if n == 0 {
            break;
        }
        if let Some(valid) = buf.get(..n) {
            sink(valid);
        }
        let read_u64 = n as u64;
        remaining = remaining.saturating_sub(read_u64);
    }
    Ok(())
}

/// Streams `expected_server_len` unpadded server bytes from `path` into `sink`.
///
/// If `extra_padding > 0` (meaning `path` has a 4096-aligned padded `.safetensors` header on disk),
/// reconstructs the original unpadded 8-byte header length prefix and skips the `extra_padding`
/// spaces so that `sink` observes the exact byte stream of the unpadded remote file.
///
/// # Errors
/// Returns [`HubError::Io`] if reading or seeking the file on disk fails.
#[cfg(not(target_arch = "wasm32"))]
pub async fn hash_existing_prefix_into(
    path: &Path,
    expected_server_len: u64,
    extra_padding: u64,
    chunk_size: usize,
    sink: &mut impl FnMut(&[u8]),
) -> Result<()> {
    use tokio::io::{AsyncReadExt, AsyncSeekExt};

    let mut file = tokio::fs::File::open(path)
        .await
        .map_err(|e| HubError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;

    let effective_chunk = chunk_size.max(4096);
    let mut buf = vec![0u8; effective_chunk];
    if extra_padding == 0 {
        return hash_file_span_into(
            &mut file,
            path,
            expected_server_len,
            effective_chunk,
            &mut buf,
            sink,
        )
        .await;
    }

    // Unpad safetensors header on the fly while hashing
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .await
        .map_err(|e| HubError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
    let disk_n = u64::from_le_bytes(len_buf);
    let unpadded_n = disk_n.saturating_sub(extra_padding);

    // 1. Hash original 8-byte little-endian length prefix
    sink(&unpadded_n.to_le_bytes());

    // 2. Hash unpadded JSON header bytes
    hash_file_span_into(&mut file, path, unpadded_n, effective_chunk, &mut buf, sink).await?;

    // 3. Skip extra_padding spaces in the header
    let payload_start = 8u64.saturating_add(disk_n);
    file.seek(std::io::SeekFrom::Start(payload_start))
        .await
        .map_err(|e| HubError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;

    // 4. Hash remaining tensor payload bytes
    let header_total_unpadded = 8u64.saturating_add(unpadded_n);
    let remaining_payload = expected_server_len.saturating_sub(header_total_unpadded);
    hash_file_span_into(
        &mut file,
        path,
        remaining_payload,
        effective_chunk,
        &mut buf,
        sink,
    )
    .await
}

/// Hashes `expected_server_len` unpadded server bytes from `path` into `hasher`.
///
/// If `extra_padding > 0` (meaning `path` has a 4096-aligned padded `.safetensors` header on disk),
/// reconstructs the original unpadded 8-byte header length prefix and skips the `extra_padding`
/// spaces so that `hasher` computes the exact SHA-256 of the unpadded remote stream.
///
/// # Errors
/// Returns [`HubError::Io`] if reading or seeking the file on disk fails.
#[cfg(not(target_arch = "wasm32"))]
pub async fn hash_existing_prefix(
    path: &Path,
    expected_server_len: u64,
    extra_padding: u64,
    chunk_size: usize,
    hasher: &mut Sha256,
) -> Result<()> {
    hash_existing_prefix_into(
        path,
        expected_server_len,
        extra_padding,
        chunk_size,
        &mut |chunk| {
            hasher.update(chunk);
        },
    )
    .await
}

/// Loads the `.flm_verified.json` sidecar manifest from `path`, returning an empty manifest if absent,
/// or an error if an existing manifest has a mismatched `schema_version` (`L67.4.6`).
///
/// # Errors
/// Returns [`HubError::VerifiedManifestSchema`] if the file exists and its `schema_version` is not `1`.
#[cfg(not(target_arch = "wasm32"))]
pub async fn load_verified_manifest(path: &Path) -> Result<VerifiedManifest> {
    let bytes = match tokio::fs::read(path).await {
        Ok(bytes) => bytes,
        Err(err) => {
            tracing::debug!(
                path = %path.display(),
                error = %err,
                "No existing verified manifest; starting fresh"
            );
            return Ok(VerifiedManifest::default());
        }
    };
    VerifiedManifest::from_json_bytes(&bytes)
}

/// Saves the `.flm_verified.json` sidecar manifest to `path`.
#[cfg(not(target_arch = "wasm32"))]
pub async fn save_verified_manifest(path: &Path, manifest: &VerifiedManifest) {
    match manifest.to_json_bytes() {
        Ok(json) => {
            if let Err(err) = tokio::fs::write(path, json).await {
                tracing::debug!(
                    path = %path.display(),
                    error = %err,
                    "Failed writing .flm_verified.json"
                );
            }
        }
        Err(err) => {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "Failed serializing verified manifest"
            );
        }
    }
}

/// Verifies the cryptographic digest (`Sha256` or `GitBlobSha1`) of an existing file on disk.
///
/// # Errors
/// Returns [`HubError::ChecksumMismatch`] if the digest does not match `expected_digest`,
/// or [`HubError::Io`] if disk read fails.
#[cfg(not(target_arch = "wasm32"))]
pub async fn verify_file_on_disk(
    path: &Path,
    rel_path: &str,
    expected_sha256: &str,
    total_bytes: u64,
    extra_padding: u64,
    chunk_size: usize,
    on_progress: &mut impl FnMut(HubDownloadProgress),
) -> Result<()> {
    let mut hasher = Sha256::new();
    hash_existing_prefix(path, total_bytes, extra_padding, chunk_size, &mut hasher).await?;

    on_progress(HubDownloadProgress::Verifying {
        current_file: rel_path.to_owned(),
        bytes_done: total_bytes,
        bytes_total: total_bytes,
    });

    let actual = hex::encode(hasher.finalize());
    if actual.eq_ignore_ascii_case(expected_sha256) {
        Ok(())
    } else {
        Err(HubError::ChecksumMismatch {
            path: rel_path.to_owned(),
            expected: expected_sha256.to_owned(),
            actual,
        })
    }
}

/// Verifies either an LFS SHA-256 or a git blob SHA-1 of an existing file on disk (`L67.4.2`).
///
/// # Errors
/// Returns [`HubError::ChecksumMismatch`] if the digest does not match `expected_digest`.
#[cfg(not(target_arch = "wasm32"))]
pub async fn verify_artefact_digest_on_disk(
    path: &Path,
    rel_path: &str,
    expected_digest: &ArtefactDigest,
    total_bytes: u64,
    extra_padding: u64,
    chunk_size: usize,
    on_progress: &mut impl FnMut(HubDownloadProgress),
) -> Result<()> {
    match expected_digest {
        ArtefactDigest::Sha256(sha) => {
            verify_file_on_disk(
                path,
                rel_path,
                sha,
                total_bytes,
                extra_padding,
                chunk_size,
                on_progress,
            )
            .await
        }
        ArtefactDigest::GitBlobSha1(expected_sha1) => {
            let mut hasher = GitBlobSha1Hasher::new(total_bytes);
            hash_existing_prefix_into(path, total_bytes, extra_padding, chunk_size, &mut |chunk| {
                hasher.update(chunk);
            })
            .await?;
            on_progress(HubDownloadProgress::Verifying {
                current_file: rel_path.to_owned(),
                bytes_done: total_bytes,
                bytes_total: total_bytes,
            });
            let actual = hasher.finalize_hex();
            if actual.eq_ignore_ascii_case(expected_sha1) {
                Ok(())
            } else {
                Err(HubError::ChecksumMismatch {
                    path: rel_path.to_owned(),
                    expected: expected_sha1.clone(),
                    actual,
                })
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
static WASM_NOW_MS_HOOK: std::sync::OnceLock<fn() -> f64> = std::sync::OnceLock::new();

#[cfg(target_arch = "wasm32")]
fn wasm_now_ms() -> f64 {
    WASM_NOW_MS_HOOK.get().map_or(0.0, |f| f())
}

/// Real elapsed timer tracking active network transfer throughput and ETA.
#[derive(Debug, Clone)]
pub struct TransferTimer {
    #[cfg(not(target_arch = "wasm32"))]
    start_instant: std::time::Instant,
    #[cfg(target_arch = "wasm32")]
    start_ms: f64,
    baseline_bytes: u64,
}

impl TransferTimer {
    /// Starts a new transfer timer with `baseline_bytes` already on disk.
    #[must_use]
    pub fn new(baseline_bytes: u64) -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            start_instant: std::time::Instant::now(),
            #[cfg(target_arch = "wasm32")]
            start_ms: wasm_now_ms(),
            baseline_bytes,
        }
    }

    /// Adds bytes that were already present on disk (resumed or previously verified) to the baseline.
    pub const fn add_baseline_bytes(&mut self, bytes: u64) {
        self.baseline_bytes = self.baseline_bytes.saturating_add(bytes);
    }

    /// Computes elapsed seconds since timer start.
    #[must_use]
    pub fn elapsed_secs(&self) -> f64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.start_instant.elapsed().as_secs_f64()
        }
        #[cfg(target_arch = "wasm32")]
        {
            ((wasm_now_ms() - self.start_ms) / 1000.0).max(0.0)
        }
    }

    /// Computes instantaneous/average throughput (`bytes_per_s`) and estimated remaining seconds (`eta_secs`).
    #[must_use]
    pub fn compute_metrics(&self, done_bytes: u64, total_bytes: u64) -> (f64, Option<u64>) {
        let elapsed = self.elapsed_secs();
        let downloaded_in_session = done_bytes.saturating_sub(self.baseline_bytes);
        if elapsed > crate::constants::MIN_ELAPSED_SECS_FOR_METRICS && downloaded_in_session > 0 {
            let bytes_per_s = u64_to_f64_lossless(downloaded_in_session) / elapsed;
            let remaining = total_bytes.saturating_sub(done_bytes);
            let eta_secs = if bytes_per_s > 0.0 && remaining > 0 {
                let rem_secs = (u64_to_f64_lossless(remaining) / bytes_per_s).max(0.0);
                match std::time::Duration::try_from_secs_f64(rem_secs) {
                    Ok(dur) => Some(dur.as_secs()),
                    Err(err) => {
                        tracing::trace!(
                            rem_secs,
                            error = %err,
                            "estimated remaining duration exceeded Duration range"
                        );
                        None
                    }
                }
            } else if remaining == 0 {
                Some(0)
            } else {
                None
            };
            (bytes_per_s, eta_secs)
        } else if done_bytes >= total_bytes && total_bytes > 0 {
            (0.0, Some(0))
        } else {
            (0.0, None)
        }
    }
}

fn u64_to_f64_lossless(v: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
    let lo = u32::from_le_bytes([b0, b1, b2, b3]);
    let hi = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(hi) * 4_294_967_296.0_f64 + f64::from(lo)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_repeated_char_git_blob_oid_mismatch_rejected() {
        let payload = br#"{"architectures":["LlamaForCausalLM"]}"#;
        let expected =
            ArtefactDigest::GitBlobSha1("1111111111111111111111111111111111111111".to_owned());
        let mut verifier = StreamDigestVerifier::new(&expected, payload.len() as u64);
        verifier.update(payload);
        let err = verifier
            .finalize("config.json")
            .expect_err("mismatched repeated-char GitBlobSha1 OID must fail verification");
        assert!(matches!(err, HubError::ChecksumMismatch { .. }));
    }
}
