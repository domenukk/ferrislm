//! Rolling checkpoint ring for active turn prefix snapshots (`L103.I.1`).

use std::{
    collections::BTreeMap,
    fs::File,
    io::Write,
    path::{Path, PathBuf},
};

pub use crate::prefix_cache::io::{
    ACTIVE_TURN_PREFIX, DTYPE_U8, FLMPREFIX_SLOT_SUFFIX, KDA_FP8_BYTES, KDA_HEAD_DIM,
    KDA_NUM_HEADS, KDA_NUM_LAYERS, KDA_SCALES_BYTES, MLA_BYTES_PER_LAYER_TOKEN,
    MLA_BYTES_PER_TOKEN, MLA_LATENT_DIM, MLA_NUM_LAYERS, MLA_ROPE_BYTES, PREFIX_RING_SLOT_COUNT,
    PREFIX_SLOT_0, PREFIX_SLOT_1, PrefixCheckpointLayout, PrefixCheckpointLayoutError,
    TENSOR_NAME_KDA_FP8, TENSOR_NAME_KDA_SCALES, TENSOR_NAME_MLA_SPLIT_KV,
    decode_mla_split_kv_bytes, decode_mla_split_kv_bytes_with_layout, encode_mla_split_kv_bytes,
};
use crate::{
    error::RuntimeError,
    prefix_cache::io::{
        DTYPE_F32, MmapPrefixEntry, PrefixSafetensorsHeader, PrefixSafetensorsMetadata,
        PrefixTensorEntry,
    },
};

const MAX_TURN_ID_LEN: usize = 128;
const MAX_DEFERRED_SYNC_QUEUE: usize = 32;
const DEFERRED_SYNC_THREAD_NAME: &str = "flm-prefix-sync";

/// Durability policy controlling how [`RollingPrefixRing::write_checkpoint`] flushes `fsync` (`L180.F`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CheckpointSyncMode {
    /// Atomically flush to OS page cache, rename the double-buffered slot, and offload `sync_all`
    /// onto a bounded background durability worker so the hot inference thread never blocks.
    #[default]
    DeferredBackground,
    /// Block the calling thread on `File::sync_all` before renaming the inactive ring slot.
    Immediate,
}

fn enqueue_deferred_slot_sync(path: PathBuf) {
    static SYNC_TX: std::sync::OnceLock<Option<std::sync::mpsc::SyncSender<PathBuf>>> =
        std::sync::OnceLock::new();
    let maybe_tx = SYNC_TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<PathBuf>(MAX_DEFERRED_SYNC_QUEUE);
        match std::thread::Builder::new()
            .name(DEFERRED_SYNC_THREAD_NAME.to_owned())
            .spawn(move || {
                while let Ok(slot_path) = rx.recv() {
                    match File::open(&slot_path) {
                        Ok(file) => {
                            if let Err(err) = file.sync_all() {
                                tracing::debug!(
                                    path = %slot_path.display(),
                                    error = %err,
                                    "Deferred rolling prefix slot sync_all failed"
                                );
                            }
                        }
                        Err(err) => {
                            tracing::trace!(
                                path = %slot_path.display(),
                                error = %err,
                                "Skipping deferred rolling prefix sync for removed/superseded slot"
                            );
                        }
                    }
                }
            }) {
            Ok(_handle) => Some(tx),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "Failed spawning deferred rolling prefix sync thread; skipping background fsync"
                );
                None
            }
        }
    });
    if let Some(tx) = maybe_tx
        && let Err(err) = tx.try_send(path)
    {
        tracing::trace!(
            error = %err,
            "Deferred rolling prefix sync queue saturated; newer checkpoint supersedes slot durability"
        );
    }
}

/// Validate `turn_id` strictly against `^[A-Za-z0-9_.-]{1,128}$`, rejecting empty values,
/// leading `.`, `..` traversal sequences, and path separators (`/` and `\`).
///
/// # Errors
/// Returns [`RuntimeError::InvalidRequest`] if `turn_id` violates the identifier policy.
pub fn validate_turn_id(turn_id: &str) -> Result<(), RuntimeError> {
    if turn_id.is_empty() || turn_id.len() > MAX_TURN_ID_LEN {
        return Err(RuntimeError::InvalidRequest(format!(
            "Invalid rolling prefix turn_id length ({}): expected 1..={MAX_TURN_ID_LEN} bytes",
            turn_id.len()
        )));
    }
    if turn_id.starts_with('.') || turn_id.contains("..") {
        return Err(RuntimeError::InvalidRequest(
            "Invalid rolling prefix turn_id: leading '.' and '..' path traversal are forbidden"
                .to_owned(),
        ));
    }
    if !turn_id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
    {
        return Err(RuntimeError::InvalidRequest(
            "Invalid rolling prefix turn_id: only ASCII [A-Za-z0-9_.-] characters are permitted"
                .to_owned(),
        ));
    }
    Ok(())
}

/// Double-buffered 16 KiB-aligned safetensors ring (`<store_dir>/active_turn_<turn_id>.flmprefix.slot{0,1}`, `L103.I.1`, `L149.A.2`).
#[derive(Debug, Clone)]
pub struct RollingPrefixRing {
    store_dir: PathBuf,
    turn_id: String,
    validation_error: Option<RuntimeError>,
    compat_key: super::radix_splits::PrefixCompatibilityKey,
    expected_layout: Option<PrefixCheckpointLayout>,
    sync_mode: CheckpointSyncMode,
}

impl RollingPrefixRing {
    /// Fallible constructor validating `turn_id` strictly against `^[A-Za-z0-9_.-]{1,128}$`.
    ///
    /// # Errors
    /// Returns [`RuntimeError::InvalidRequest`] if `turn_id` is empty, exceeds 128 bytes, starts
    /// with `.`, contains `..`, or contains characters outside `[A-Za-z0-9_.-]`.
    pub fn try_new(
        store_dir: impl AsRef<Path>,
        turn_id: impl Into<String>,
        compat_key: super::radix_splits::PrefixCompatibilityKey,
    ) -> Result<Self, RuntimeError> {
        let turn_id = turn_id.into();
        validate_turn_id(&turn_id)?;
        Ok(Self {
            store_dir: store_dir.as_ref().to_path_buf(),
            turn_id,
            validation_error: None,
            compat_key,
            expected_layout: None,
            sync_mode: CheckpointSyncMode::default(),
        })
    }

    /// Create a new rolling prefix ring bound to `store_dir`, `turn_id`, and `compat_key`.
    ///
    /// Validates `turn_id` upfront against `^[A-Za-z0-9_.-]{1,128}$`; if invalid, [`Self::slot_path`]
    /// quarantines the filename inside `store_dir` and every checkpoint read/write method fails with
    /// [`RuntimeError::InvalidRequest`].
    #[must_use]
    pub fn new(
        store_dir: impl AsRef<Path>,
        turn_id: impl Into<String>,
        compat_key: super::radix_splits::PrefixCompatibilityKey,
    ) -> Self {
        let turn_id = turn_id.into();
        let validation_error = validate_turn_id(&turn_id).err();
        Self {
            store_dir: store_dir.as_ref().to_path_buf(),
            turn_id,
            validation_error,
            compat_key,
            expected_layout: None,
            sync_mode: CheckpointSyncMode::default(),
        }
    }

    /// Configure the [`CheckpointSyncMode`] used by [`Self::write_checkpoint`] (`L180.F`).
    #[must_use]
    pub const fn with_sync_mode(mut self, sync_mode: CheckpointSyncMode) -> Self {
        self.sync_mode = sync_mode;
        self
    }

    /// Return the active [`CheckpointSyncMode`] (`L180.F`).
    #[must_use]
    pub const fn sync_mode(&self) -> CheckpointSyncMode {
        self.sync_mode
    }

    /// Return `Ok(())` if `turn_id` passed validation at construction, or [`RuntimeError::InvalidRequest`].
    ///
    /// # Errors
    /// Returns [`RuntimeError::InvalidRequest`] when `turn_id` failed validation in [`Self::new`].
    pub fn ensure_valid_turn_id(&self) -> Result<(), RuntimeError> {
        if let Some(ref err) = self.validation_error {
            return Err(err.clone());
        }
        Ok(())
    }

    /// Attach an expected [`PrefixCheckpointLayout`] to validate on write and load (`L149.A.2`).
    #[must_use]
    pub const fn with_expected_layout(mut self, layout: PrefixCheckpointLayout) -> Self {
        self.expected_layout = Some(layout);
        self
    }

    /// Attach an expected layout derived from `spec` (`L149.A.2`).
    #[must_use]
    pub fn with_model_spec(self, spec: &flm_common::ModelSpec) -> Self {
        self.with_expected_layout(PrefixCheckpointLayout::from_model_spec(spec))
    }

    /// Return the expected [`PrefixCheckpointLayout`], if configured (`L149.A.2`).
    #[must_use]
    pub const fn expected_layout(&self) -> Option<&PrefixCheckpointLayout> {
        self.expected_layout.as_ref()
    }

    /// Slot path for `slot` (`0` or `1`), strictly confined within [`Self::store_dir`].
    #[must_use]
    pub fn slot_path(&self, slot: usize) -> PathBuf {
        let slot_idx = slot % PREFIX_RING_SLOT_COUNT;
        if self.validation_error.is_some() {
            let digest = xxhash_rust::xxh3::xxh3_64(self.turn_id.as_bytes());
            return self.store_dir.join(format!(
                "{ACTIVE_TURN_PREFIX}invalid_{digest:016x}{FLMPREFIX_SLOT_SUFFIX}{slot_idx}"
            ));
        }
        self.store_dir.join(format!(
            "{ACTIVE_TURN_PREFIX}{}{FLMPREFIX_SLOT_SUFFIX}{slot_idx}",
            self.turn_id
        ))
    }

    /// Access the turn ID.
    #[must_use]
    pub fn turn_id(&self) -> &str {
        &self.turn_id
    }

    /// Access the store directory.
    #[must_use]
    pub fn store_dir(&self) -> &Path {
        &self.store_dir
    }

    /// Access the compatibility key.
    #[must_use]
    pub const fn compat_key(&self) -> &super::radix_splits::PrefixCompatibilityKey {
        &self.compat_key
    }

    /// Writes a 16 KiB-aligned checkpoint into inactive slot `(chunk_idx % 2)` (`L103.I.1`, `L149.A.2`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if layout validation, writing, hashing, or header serialization fails.
    pub fn write_checkpoint(
        &self,
        chunk_idx: usize,
        committed_seq_len: usize,
        mla_cache: &flm_model::modules::mla::cache::MlaSplitKvMultiLayerCache,
        kda_checkpoint: &flm_model::modules::kda::KdaFp8AnchorCheckpoint,
    ) -> Result<PathBuf, RuntimeError> {
        self.ensure_valid_turn_id()?;
        let actual_layout = PrefixCheckpointLayout::from_caches(mla_cache, kda_checkpoint);
        if let Some(expected) = &self.expected_layout {
            actual_layout
                .validate_matches(expected)
                .map_err(|err| RuntimeError::CorruptedPrefix(err.to_string()))?;
        }
        if kda_checkpoint.fp8_data.len() != actual_layout.kda_fp8_bytes()
            || kda_checkpoint.head_scales.len() != actual_layout.kda_scales_len()
        {
            return Err(RuntimeError::CorruptedPrefix(format!(
                "KDA checkpoint buffer lengths ({}, {}) do not match layout {:?}",
                kda_checkpoint.fp8_data.len(),
                kda_checkpoint.head_scales.len(),
                actual_layout
            )));
        }

        let slot = chunk_idx % PREFIX_RING_SLOT_COUNT;
        let target_path = self.slot_path(slot);
        if let Some(parent) = target_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                RuntimeError::Internal(format!("Failed to create prefix ring dir: {e}"))
            })?;
        }

        let mla_bytes = encode_mla_split_kv_bytes(mla_cache, committed_seq_len);
        let kda_fp8 = &kda_checkpoint.fp8_data;
        let kda_scales_bytes: &[u8] = bytemuck::cast_slice(&kda_checkpoint.head_scales);
        let kda_fp8_len = u64::try_from(kda_fp8.len())
            .map_err(|e| RuntimeError::Internal(format!("kda_fp8 len overflow: {e}")))?;
        let kda_scales_len = u64::try_from(kda_scales_bytes.len())
            .map_err(|e| RuntimeError::Internal(format!("kda_scales len overflow: {e}")))?;
        let mla_len = u64::try_from(mla_bytes.len())
            .map_err(|e| RuntimeError::Internal(format!("mla len overflow: {e}")))?;

        let mut xxh3_hasher = xxhash_rust::xxh3::Xxh3::new();
        xxh3_hasher.update(kda_fp8);
        xxh3_hasher.update(kda_scales_bytes);
        xxh3_hasher.update(&mla_bytes);
        let hash_u64 = xxh3_hasher.digest();
        let hash_hex = format!("{hash_u64:016x}");
        let compat_json = serde_json::to_string(&self.compat_key).map_err(|e| {
            RuntimeError::Internal(format!("Failed to serialize compatibility key: {e}"))
        })?;

        let (offset0, offset1) = (0u64, kda_fp8_len);
        let (offset2, offset3) = (
            offset1.saturating_add(kda_scales_len),
            offset1
                .saturating_add(kda_scales_len)
                .saturating_add(mla_len),
        );

        let mut tensors = BTreeMap::new();
        tensors.insert(
            TENSOR_NAME_KDA_FP8.to_owned(),
            PrefixTensorEntry {
                dtype: DTYPE_U8.to_owned(),
                shape: vec![
                    actual_layout.kda_num_layers,
                    actual_layout.kda_num_heads,
                    actual_layout.kda_head_dim,
                    actual_layout.kda_head_dim,
                ],
                data_offsets: [offset0, offset1],
            },
        );
        tensors.insert(
            TENSOR_NAME_KDA_SCALES.to_owned(),
            PrefixTensorEntry {
                dtype: DTYPE_F32.to_owned(),
                shape: vec![actual_layout.kda_num_layers, actual_layout.kda_num_heads],
                data_offsets: [offset1, offset2],
            },
        );
        tensors.insert(
            TENSOR_NAME_MLA_SPLIT_KV.to_owned(),
            PrefixTensorEntry {
                dtype: DTYPE_U8.to_owned(),
                shape: vec![committed_seq_len, actual_layout.mla_bytes_per_token()],
                data_offsets: [offset2, offset3],
            },
        );

        let header = PrefixSafetensorsHeader {
            metadata: PrefixSafetensorsMetadata {
                compatibility_key: compat_json,
                payload_xxh3: Some(hash_hex),
                committed_seq_len: Some(committed_seq_len),
                slot_idx: Some(slot),
                checkpoint_layout: Some(actual_layout),
            },
            tensors,
        };
        let header_json = header.to_padded_json_string()?;
        let header_bytes = header_json.as_bytes();
        let header_len_u64 = u64::try_from(header_bytes.len())
            .map_err(|e| RuntimeError::Internal(format!("Header length overflows u64: {e}")))?;
        let len_prefix = header_len_u64.to_le_bytes();

        let temp_path = target_path.with_extension(format!("slot{slot}.tmp"));
        let mut file = File::create(&temp_path).map_err(|e| {
            RuntimeError::Internal(format!("Failed to create temp prefix file: {e}"))
        })?;
        file.write_all(&len_prefix)
            .map_err(|e| RuntimeError::Internal(format!("Failed to write header length: {e}")))?;
        file.write_all(header_bytes)
            .map_err(|e| RuntimeError::Internal(format!("Failed to write header bytes: {e}")))?;
        file.write_all(kda_fp8)
            .map_err(|e| RuntimeError::Internal(format!("Failed to write kda_fp8 bytes: {e}")))?;
        file.write_all(kda_scales_bytes).map_err(|e| {
            RuntimeError::Internal(format!("Failed to write kda_scales bytes: {e}"))
        })?;
        file.write_all(&mla_bytes)
            .map_err(|e| RuntimeError::Internal(format!("Failed to write mla_kv bytes: {e}")))?;
        file.flush().map_err(|e| {
            RuntimeError::Internal(format!("Failed to flush temp prefix file: {e}"))
        })?;
        if self.sync_mode == CheckpointSyncMode::Immediate {
            file.sync_all().map_err(|e| {
                RuntimeError::Internal(format!("Failed to sync temp prefix file: {e}"))
            })?;
        }
        drop(file);

        std::fs::rename(&temp_path, &target_path).map_err(|e| {
            RuntimeError::Internal(format!("Failed to rename temp prefix slot: {e}"))
        })?;
        if self.sync_mode == CheckpointSyncMode::DeferredBackground {
            enqueue_deferred_slot_sync(target_path.clone());
        }
        Ok(target_path)
    }

    /// Writes a 16 KiB-aligned anchor checkpoint for `committed_seq_len` tokens into slot `(chunk_idx % 2)` (`L139.B.2`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if writing, hashing, or header serialization fails.
    pub fn write_anchor_checkpoint(
        &self,
        chunk_idx: usize,
        committed_seq_len: usize,
    ) -> Result<PathBuf, RuntimeError> {
        let layout = self
            .expected_layout
            .unwrap_or_else(PrefixCheckpointLayout::edge0_8b);
        let mla_cache = flm_model::modules::mla::cache::MlaSplitKvMultiLayerCache::with_dimensions(
            layout.mla_num_layers,
            layout.mla_latent_dim,
            layout.mla_rope_dim,
        );
        let kda_checkpoint = flm_model::modules::kda::KdaFp8AnchorCheckpoint {
            num_layers: layout.kda_num_layers,
            num_heads: layout.kda_num_heads,
            head_dim: layout.kda_head_dim,
            fp8_data: vec![0u8; layout.kda_fp8_bytes()],
            head_scales: vec![1.0_f32; layout.kda_scales_len()],
        };
        self.write_checkpoint(chunk_idx, committed_seq_len, &mla_cache, &kda_checkpoint)
    }

    /// Inspect both slots in the ring, validating XXH3, compatibility keys, and `expected_layout`,
    /// and return the latest valid checkpoint (`L103.I.1`, `L149.A.2`).
    ///
    /// # Errors
    /// Returns [`PrefixCheckpointLayoutError`] if the checkpoint header layout differs from `expected_layout`
    /// or if parsing a valid entry fails.
    pub fn open_latest_valid_for_layout(
        &self,
        expected_layout: Option<&PrefixCheckpointLayout>,
    ) -> Result<Option<RollingPrefixCheckpoint>, PrefixCheckpointLayoutError> {
        self.ensure_valid_turn_id()
            .map_err(PrefixCheckpointLayoutError::Runtime)?;
        let mut candidates = Vec::with_capacity(PREFIX_RING_SLOT_COUNT);
        for slot in [PREFIX_SLOT_0, PREFIX_SLOT_1] {
            let path = self.slot_path(slot);
            if !path.exists() {
                continue;
            }
            let entry = match MmapPrefixEntry::open(&path, &self.compat_key) {
                Ok(e) => e,
                Err(err) => {
                    tracing::debug!(slot, error = %err, "Discarding invalid or partial slot");
                    continue;
                }
            };
            if let Some(expected) = expected_layout {
                let actual = entry
                    .metadata()
                    .checkpoint_layout
                    .ok_or(PrefixCheckpointLayoutError::MissingHeaderLayout)?;
                actual.validate_matches(expected)?;
            }
            candidates.push((
                match entry.metadata().committed_seq_len.as_ref() {
                    Some(&val) => val,
                    None => 0,
                },
                slot,
                entry,
            ));
        }
        candidates.sort_by(|(sa, ia, _), (sb, ib, _)| sb.cmp(sa).then_with(|| ia.cmp(ib)));
        let Some((committed_seq_len, slot_idx, entry)) = candidates.into_iter().next() else {
            return Ok(None);
        };
        let ckpt = RollingPrefixCheckpoint::from_mmap_entry(entry, slot_idx, committed_seq_len)?;
        if let Some(expected) = expected_layout {
            ckpt.validate_layout(expected)?;
        }
        Ok(Some(ckpt))
    }

    /// Inspect both slots in the ring and validate against `spec` (`L149.A.2`).
    ///
    /// # Errors
    /// Returns [`PrefixCheckpointLayoutError`] if the checkpoint header layout differs from `spec`.
    pub fn open_latest_valid_for_model(
        &self,
        spec: &flm_common::ModelSpec,
    ) -> Result<Option<RollingPrefixCheckpoint>, PrefixCheckpointLayoutError> {
        let expected = PrefixCheckpointLayout::from_model_spec(spec);
        self.open_latest_valid_for_layout(Some(&expected))
    }

    /// Inspect both slots in the ring, validating XXH3 and compatibility keys (and `expected_layout` if set),
    /// and return the latest valid checkpoint (`L103.I.1`, `L149.A.2`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if parsing or layout validation fails.
    pub fn open_latest_valid(&self) -> Result<Option<RollingPrefixCheckpoint>, RuntimeError> {
        self.open_latest_valid_for_layout(self.expected_layout.as_ref())
            .map_err(|err| match err {
                PrefixCheckpointLayoutError::Runtime(rt_err) => rt_err,
                other => RuntimeError::CorruptedPrefix(other.to_string()),
            })
    }
}

/// Valid memory-mapped `.flmprefix` snapshot from a [`RollingPrefixRing`] (`L103.I.1`, `L149.A.2`).
#[derive(Debug, Clone)]
pub struct RollingPrefixCheckpoint {
    /// Slot index (`0` or `1`).
    pub slot_idx: usize,
    /// Number of tokens committed into this checkpoint.
    pub committed_seq_len: usize,
    /// Model-derived checkpoint layout decoded from the safetensors header (`L149.A.2`).
    pub layout: PrefixCheckpointLayout,
    /// Restored KDA `Fp8E4m3Anchor` recurrent checkpoint.
    pub kda_checkpoint: flm_model::modules::kda::KdaFp8AnchorCheckpoint,
    /// Restored MLA `MlaLatentFp8RopeBf16` multi-layer cache.
    pub mla_cache: flm_model::modules::mla::cache::MlaSplitKvMultiLayerCache,
    /// Backing memory-mapped prefix entry.
    pub entry: MmapPrefixEntry,
}

impl RollingPrefixCheckpoint {
    /// Constructs a [`RollingPrefixCheckpoint`] by decoding tensors from `entry`.
    ///
    /// # Errors
    /// Returns [`RuntimeError::CorruptedPrefix`] if required tensors are missing or corrupted.
    pub fn from_mmap_entry(
        entry: MmapPrefixEntry,
        slot_idx: usize,
        committed_seq_len: usize,
    ) -> Result<Self, RuntimeError> {
        let layout = entry
            .metadata()
            .checkpoint_layout
            .unwrap_or_else(PrefixCheckpointLayout::edge0_8b);
        let kda_fp8_bytes = layout.kda_fp8_bytes();
        let kda_scales_bytes = layout.kda_scales_bytes();
        let kda_total_bytes = kda_fp8_bytes.saturating_add(kda_scales_bytes);
        let payload = entry.payload_bytes()?;
        if payload.len() < kda_total_bytes {
            return Err(RuntimeError::CorruptedPrefix(format!(
                "Payload length {} smaller than KDA header bytes {kda_total_bytes}",
                payload.len()
            )));
        }
        let kda_fp8 = payload
            .get(..kda_fp8_bytes)
            .ok_or_else(|| RuntimeError::CorruptedPrefix("kda_fp8 slice out of bounds".to_owned()))?
            .to_vec();
        let scales_slice = payload.get(kda_fp8_bytes..kda_total_bytes).ok_or_else(|| {
            RuntimeError::CorruptedPrefix("kda_scales slice out of bounds".to_owned())
        })?;
        let head_scales: &[f32] = if scales_slice.is_empty() {
            &[]
        } else {
            bytemuck::try_cast_slice(scales_slice).map_err(|e| {
                RuntimeError::CorruptedPrefix(format!("kda_scales alignment failed: {e}"))
            })?
        };
        let kda_checkpoint = flm_model::modules::kda::KdaFp8AnchorCheckpoint {
            num_layers: layout.kda_num_layers,
            num_heads: layout.kda_num_heads,
            head_dim: layout.kda_head_dim,
            fp8_data: kda_fp8,
            head_scales: head_scales.to_vec(),
        };
        let mla_slice = match payload.get(kda_total_bytes..) {
            Some(s) => s,
            None => &[],
        };
        let mla_cache =
            decode_mla_split_kv_bytes_with_layout(mla_slice, committed_seq_len, &layout)?;
        Ok(Self {
            slot_idx,
            committed_seq_len,
            layout,
            kda_checkpoint,
            mla_cache,
            entry,
        })
    }

    /// Validate that this checkpoint's header layout matches `expected` (`L149.A.2`).
    ///
    /// # Errors
    /// Returns [`PrefixCheckpointLayoutError::LayoutMismatch`] if the layout differs.
    pub fn validate_layout(
        &self,
        expected: &PrefixCheckpointLayout,
    ) -> Result<(), PrefixCheckpointLayoutError> {
        self.layout.validate_matches(expected)
    }

    /// Restore cached states into `state` without re-allocating or re-evaluating prompt tokens (`L103.I.1`, `L149.A.2`).
    pub fn restore_into_session_state(&self, state: &mut flm_engine::SessionState) {
        let Some(head_elems) = self
            .kda_checkpoint
            .head_dim
            .checked_mul(self.kda_checkpoint.head_dim)
        else {
            tracing::warn!("KDA checkpoint head_dim^2 overflowed usize during restore");
            return;
        };
        let heads_per_layer = self.kda_checkpoint.num_heads;
        let Some(layer_stride) = heads_per_layer.checked_mul(head_elems) else {
            tracing::warn!("KDA checkpoint layer_stride overflowed usize during restore");
            return;
        };
        let (mut kda_layer_idx, mut mla_layer_idx) = (0usize, 0usize);
        for layer in &mut state.model_state.layers {
            match layer {
                flm_model::model::LayerState::Kda { ssm, .. } => {
                    if head_elems > 0
                        && let Some(layer_start) = kda_layer_idx.checked_mul(layer_stride)
                        && let Some(layer_end) = layer_start.checked_add(layer_stride)
                        && let Some(scale_start) = kda_layer_idx.checked_mul(heads_per_layer)
                        && let Some(layer_fp8) =
                            self.kda_checkpoint.fp8_data.get(layer_start..layer_end)
                    {
                        let mut dst_iter = ssm.state.iter_mut();
                        for (head_idx, head_bytes) in layer_fp8.chunks_exact(head_elems).enumerate()
                        {
                            let scale = scale_start
                                .checked_add(head_idx)
                                .and_then(|idx| self.kda_checkpoint.head_scales.get(idx))
                                .copied()
                                .unwrap_or(1.0);
                            for &b in head_bytes {
                                if let Some(dst) = dst_iter.next() {
                                    let bf16_val =
                                        half::bf16::from_f32(flm_quant::fp8_e4m3_to_f32(b) * scale);
                                    *dst = bf16_val.to_f32();
                                }
                            }
                        }
                    }
                    kda_layer_idx = kda_layer_idx.saturating_add(1);
                }
                flm_model::model::LayerState::Mla(mla) => {
                    mla.reset();
                    if let Some(cached_layer) = self.mla_cache.layers.get(mla_layer_idx) {
                        for entry in cached_layer.iter().take(self.committed_seq_len) {
                            let (latent, k_rope) = entry.dequantize_to_f32();
                            mla.push(&latent, &k_rope);
                        }
                    }
                    mla_layer_idx = mla_layer_idx.saturating_add(1);
                }
                flm_model::model::LayerState::Gqa(_)
                | flm_model::model::LayerState::Mamba2(_)
                | flm_model::model::LayerState::Rwkv7(_) => {}
            }
        }
        state.step = self.committed_seq_len;
        state.token_history.truncate(self.committed_seq_len);
    }
}

#[cfg(test)]
mod tests {
    use super::{RollingPrefixRing, validate_turn_id};
    use crate::{error::RuntimeError, prefix_cache::default_prefix_compatibility_key};

    #[test]
    fn validate_turn_id_rejects_traversal_and_malformed_ids() -> Result<(), String> {
        let valid_cases = [
            "a",
            "turn_01-abc.v2",
            "session-2026.11.20_worker0",
            &"x".repeat(128),
        ];
        for valid in valid_cases {
            validate_turn_id(valid).map_err(|e| format!("expected {valid:?} valid, got {e}"))?;
        }

        let long_id = "x".repeat(129);
        let rejected_cases = [
            "",
            ".",
            "..",
            ".hidden",
            "turn..escape",
            "/../../../tenant_victim/pwn",
            "../victim",
            "foo/bar",
            "foo\\bar",
            "turn with space",
            "turn\0null",
            &long_id,
        ];
        for bad in rejected_cases {
            match validate_turn_id(bad) {
                Err(RuntimeError::InvalidRequest(_)) => {}
                other => {
                    return Err(format!(
                        "expected InvalidRequest for {bad:?}, got {other:?}"
                    ));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn rolling_prefix_ring_confines_slot_path_and_blocks_io_on_malicious_turn_id()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = tempfile::tempdir()?;
        let tenant_a = root.path().join("tenant_a");
        let tenant_victim = root.path().join("tenant_victim");
        std::fs::create_dir_all(&tenant_a)?;
        std::fs::create_dir_all(&tenant_victim)?;

        let compat = default_prefix_compatibility_key();
        let malicious_id = "/../../../tenant_victim/stolen";
        assert!(matches!(
            RollingPrefixRing::try_new(&tenant_a, malicious_id, compat.clone()),
            Err(RuntimeError::InvalidRequest(_))
        ));

        let ring = RollingPrefixRing::new(&tenant_a, malicious_id, compat);
        for slot in [0usize, 1] {
            let slot_path = ring.slot_path(slot);
            assert_eq!(
                slot_path.parent(),
                Some(tenant_a.as_path()),
                "slot_path must never escape tenant_a store_dir: {slot_path:?}"
            );
        }
        assert!(matches!(
            ring.write_anchor_checkpoint(0, 4),
            Err(RuntimeError::InvalidRequest(_))
        ));
        assert!(matches!(
            ring.open_latest_valid(),
            Err(RuntimeError::InvalidRequest(_))
        ));
        assert_eq!(std::fs::read_dir(&tenant_victim)?.count(), 0);
        Ok(())
    }
}
