//! Multiplexed multi-format OPFS checkpoint loading (`SafeTensors`, `GGUF`, `StrataPack`) and
//! 64-bit `ByteSource` shard pin lifecycle for [`super::WebLocalBackend`] (`L66.4`, `L181.C`, `L191.B`).

use std::{
    collections::BTreeMap,
    io::{self, Read, Seek, SeekFrom},
    ops::Range,
    sync::{Arc, OnceLock},
};

use flm_common::{
    GenerationConfig,
    hf_manifest::{
        EXT_SAFETENSORS, FILE_CONFIG_JSON, FILE_GENERATION_CONFIG_JSON,
        FILE_SAFETENSORS_INDEX_JSON, FILE_TOKENIZER_JSON,
    },
};
use flm_engine::Engine;
use flm_get::strata_pack::{
    STRATA_FILE_EXPERTS_BIN, STRATA_FILE_INDEX_TXT, STRATA_FILE_LABELS_BIN,
    STRATA_FILE_LATENT_DENSE_Q4, STRATA_FILE_LATENT_DENSE_Q8, STRATA_FILE_MODEL_JSON,
    STRATA_FILE_NATIVE_EXPERTS_TXT, STRATA_FILE_SKELETON_GGUF,
};
use flm_model::strata::{
    StrataExpertsManifest, StrataGeometry, StrataGgufHeader, StrataIndexSummary, StrataModelJson,
    parse_gguf_v3_header, parse_native_experts_txt, parse_pack_index_txt, parse_skeleton_geometry,
};
use flm_safetensors::{Advice, ByteSource, GgufMappedStore, SafeTensors, SliceSource};
use flm_tokenizer::{Tokenizer, load_tokenizer_from_gguf_reader, load_tokenizer_from_json};
use gpu_compute::{ComputeDevice, wgpu::WgpuDevice};

use crate::{
    error::{Result, WebError},
    opfs_handle::query_opfs_file_size,
    source::{OpfsByteSource, RetainedShardPin},
    storage::{OpfsHandleMultiplexer, shared_worker_opfs_multiplexer},
    verified_dir::{OpfsCheckpointFormat, VerifiedOpfsModelDir},
};

/// Shard name assumed when a verified `SafeTensors` directory lists no `.safetensors` shards explicitly.
const SINGLE_SHARD_FILE_NAME: &str = "model.safetensors";

/// Binary extensions that MUST NEVER be read via `read_all_bytes_ephemeral` (`L191.B`).
const EXT_GGUF: &str = ".gguf";
const EXT_BIN: &str = ".bin";

/// Upper bound (`128 MiB`) on any single metadata or tokenizer file read into `Vec<u8>`.
const MAX_EPHEMERAL_METADATA_FILE_BYTES: u64 = 128 * 1024 * 1024;

/// Chunk size (`4 MiB`) used when populating an aligned GGUF shard slice from `OpfsByteSource`.
const GGUF_SHARD_READ_CHUNK_BYTES: usize = 4 * 1024 * 1024;

#[cfg(target_arch = "wasm32")]
const fn max_gguf_mapped_shard_bytes() -> u64 {
    crate::WASM32_MAX_BUNDLE_CACHE_BYTES
}

#[cfg(not(target_arch = "wasm32"))]
const fn max_gguf_mapped_shard_bytes() -> u64 {
    usize::MAX as u64
}

fn ensure_ephemeral_metadata_allowed(rel_path: &str) -> Result<()> {
    let lower = rel_path.trim().to_ascii_lowercase();
    if lower.ends_with(EXT_SAFETENSORS) || lower.ends_with(EXT_GGUF) || lower.ends_with(EXT_BIN) {
        return Err(WebError::Opfs(format!(
            "Refusing to call read_all_bytes_ephemeral on binary weight file '{rel_path}'; open via OpfsByteSource instead"
        )));
    }
    Ok(())
}

/// Seekable reader adapter over any 64-bit [`ByteSource`] (`L191.B`).
///
/// Enables header-only GGUF metadata and tensor-table streaming (`load_tokenizer_from_gguf_reader`,
/// `parse_gguf_v3_header`) on multi-gigabyte OPFS files without reading weight payloads into RAM.
pub(crate) struct ByteSourceSeekReader<'a> {
    source: &'a dyn ByteSource,
    cursor: u64,
}

impl<'a> ByteSourceSeekReader<'a> {
    #[must_use]
    pub(crate) const fn new(source: &'a dyn ByteSource) -> Self {
        Self { source, cursor: 0 }
    }
}

impl Read for ByteSourceSeekReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let total_len = self.source.len_u64();
        if buf.is_empty() || self.cursor >= total_len {
            return Ok(0);
        }
        let avail = total_len - self.cursor;
        let to_read_u64 = avail.min(u64::try_from(buf.len()).map_err(io::Error::other)?);
        let to_read = usize::try_from(to_read_u64).map_err(io::Error::other)?;
        let dst = buf.get_mut(..to_read).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "ByteSourceSeekReader slice out of bounds",
            )
        })?;
        self.source
            .read_exact_at_u64(self.cursor, dst)
            .map_err(|err| io::Error::other(err.to_string()))?;
        self.cursor = self
            .cursor
            .checked_add(to_read_u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "cursor u64 overflow"))?;
        Ok(to_read)
    }
}

impl Seek for ByteSourceSeekReader<'_> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let next = match pos {
            SeekFrom::Start(abs) => Some(abs),
            SeekFrom::Current(rel) => self.cursor.checked_add_signed(rel),
            SeekFrom::End(rel) => self.source.len_u64().checked_add_signed(rel),
        }
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid seek offset before start or above u64::MAX",
            )
        })?;
        self.cursor = next;
        Ok(self.cursor)
    }
}

/// [`ByteSource`] adapter wrapping an [`OpfsByteSource`] for [`GgufMappedStore`] (`L191.B`).
///
/// Positional reads (`read_exact_at`, `read_exact_at_u64`) execute directly against OPFS with
/// `0 B` linear-memory overhead. When [`GgufMappedStore`] requests zero-copy slice access via
/// `slice_u64`, enforces `max_gguf_mapped_shard_bytes` (`1.5 GiB` on `wasm32`) before populating
/// an aligned [`SliceSource`] through chunked `OpfsByteSource::read_exact_at_u64` calls.
#[derive(Debug)]
struct OpfsGgufShardSource {
    source: OpfsByteSource,
    mapped: OnceLock<SliceSource>,
}

impl OpfsGgufShardSource {
    const fn new(source: OpfsByteSource) -> Self {
        Self {
            source,
            mapped: OnceLock::new(),
        }
    }

    fn ensure_mapped_slice(&self) -> flm_common::Result<&SliceSource> {
        if let Some(existing) = self.mapped.get() {
            return Ok(existing);
        }
        let total_len = self.source.len_u64();
        let ceiling = max_gguf_mapped_shard_bytes();
        if total_len > ceiling {
            return Err(flm_common::Error::Tensor(format!(
                "GGUF shard '{}' ({total_len} B) exceeds single-shard linear-memory slice ceiling ({ceiling} B); use split GGUF shards or SafeTensors/Strata streaming",
                self.source.file_name()
            )));
        }
        let byte_len = usize::try_from(total_len).map_err(|err| {
            flm_common::Error::Tensor(format!(
                "GGUF shard '{}' size {total_len} exceeds usize: {err}",
                self.source.file_name()
            ))
        })?;
        let mut buf = vec![0u8; byte_len];
        let mut offset = 0usize;
        while offset < byte_len {
            let chunk_len = (byte_len - offset).min(GGUF_SHARD_READ_CHUNK_BYTES);
            let dst = buf.get_mut(offset..offset + chunk_len).ok_or_else(|| {
                flm_common::Error::Tensor("GGUF shard chunk slice out of bounds".to_owned())
            })?;
            self.source.read_exact_at_u64(offset as u64, dst)?;
            offset += chunk_len;
        }
        let slice_src = SliceSource::new(buf);
        if let Err(_race_winner) = self.mapped.set(slice_src) {
            tracing::trace!("Concurrent OpfsGgufShardSource initialization resolved");
        }
        self.mapped.get().ok_or_else(|| {
            flm_common::Error::Tensor("OpfsGgufShardSource OnceLock unexpectedly empty".to_owned())
        })
    }
}

impl ByteSource for OpfsGgufShardSource {
    fn len(&self) -> u64 {
        self.source.len_u64()
    }

    fn len_u64(&self) -> u64 {
        self.source.len_u64()
    }

    fn as_slice(&self) -> Option<&[u8]> {
        self.mapped.get().and_then(ByteSource::as_slice)
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> flm_common::Result<()> {
        self.source.read_exact_at_u64(offset, buf)
    }

    fn read_exact_at_u64(&self, offset: u64, buf: &mut [u8]) -> flm_common::Result<()> {
        self.source.read_exact_at_u64(offset, buf)
    }

    fn slice_u64(&self, range: Range<u64>) -> flm_common::Result<&[u8]> {
        let mapped = self.ensure_mapped_slice()?;
        mapped.slice_u64(range)
    }

    fn advise(&self, _range: Range<usize>, _advice: Advice) -> flm_common::Result<()> {
        Ok(())
    }

    fn warm(&self, _range: Range<usize>) {}
}

/// Quantization storage format of the opened Strata `latent_dense_q{4,8}.bin` archive (`L191.B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpfsStrataLatentDenseKind {
    /// `Q4_0` (`latent_dense_q4.bin`).
    Q4_0,
    /// `Q8_0` (`latent_dense_q8.bin`).
    Q8_0,
}

impl OpfsStrataLatentDenseKind {
    /// Returns `true` when the latent `D`/`U` archive uses `Q4_0` blocks.
    #[must_use]
    pub const fn is_q4(self) -> bool {
        matches!(self, Self::Q4_0)
    }
}

/// Multiplexed `OpfsByteSource` handles and pre-parsed metadata/sidecar buffers for a verified
/// Strata latent-MoE pack in browser OPFS (`L191.B`).
///
/// Binary weight and routing tables (`skeleton_gguf`, `experts_bin`, `latent_dense`, `ple_gguf`,
/// `labels_bin`) are backed strictly by 64-bit random-access [`OpfsByteSource`] handles with armed
/// `RetainedShardPin` leases — never materialized into `Vec<u8>` — keeping `20–99 GB` Strata
/// packs safely below the 4 GiB `wasm32` linear-memory ceiling for `StrataEngine::from_byte_sources` (`L191.C`).
#[derive(Debug)]
pub struct OpfsStrataPackHandles {
    /// Pinned 64-bit `ByteSource` for `model-skeleton.gguf`.
    pub skeleton_gguf: Arc<dyn ByteSource>,
    /// Pinned 64-bit `ByteSource` for `experts.bin`.
    pub experts_bin: Arc<dyn ByteSource>,
    /// Pinned 64-bit `ByteSource` for `latent_dense_q4.bin` (or `latent_dense_q8.bin` fallback).
    pub latent_dense: Arc<dyn ByteSource>,
    /// Quantization format (`Q4_0` or `Q8_0`) of `latent_dense`.
    pub latent_dense_kind: OpfsStrataLatentDenseKind,
    /// Optional pinned 64-bit `ByteSource` for `ple-fp8.gguf` / `ple-*.gguf`.
    pub ple_gguf: Option<Arc<dyn ByteSource>>,
    /// Optional pinned 64-bit `ByteSource` for `labels.bin`.
    pub labels_bin: Option<Arc<dyn ByteSource>>,
    /// Parsed `model.json` descriptor when present in the verified directory.
    pub model_json: Option<StrataModelJson>,
    /// Raw `model.json` bytes when present in the verified directory.
    pub model_json_bytes: Option<Vec<u8>>,
    /// Raw `index.txt` bytes (`# strata pack index v3`).
    pub index_bytes: Vec<u8>,
    /// Raw `native_experts.txt` bytes (`# strata native experts v6`).
    pub native_experts_bytes: Vec<u8>,
    /// Validated GGUF v3 header and tensor descriptor map streamed from `skeleton_gguf`.
    pub skeleton_header: StrataGgufHeader,
    /// Validated `qwen4exp` trunk geometry parsed from `skeleton_header`.
    pub geometry: StrataGeometry,
    /// Validated `index.txt` summary (`# strata pack index v3`).
    pub index_summary: StrataIndexSummary,
    /// Validated `native_experts.txt` manifest across all layers.
    pub experts_manifest: StrataExpertsManifest,
    /// Per-layer `Q3_K` shared column scale files (`scales/l<layer>.f32`), keyed by layer index.
    pub scale_files: BTreeMap<usize, Vec<u8>>,
    /// Tokenizer sidecar files (`tokenizer/*` and optional top-level tokenizer files), keyed by relative path.
    pub tokenizer_files: BTreeMap<String, Vec<u8>>,
    /// Generation configuration parsed from `generation_config.json` (or default).
    pub generation_config: GenerationConfig,
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub(crate) async fn read_opfs_metadata_bytes_in_verified_dir(
    dir: &VerifiedOpfsModelDir,
    rel_path: &str,
    multiplexer: &OpfsHandleMultiplexer,
) -> Result<Vec<u8>> {
    ensure_ephemeral_metadata_allowed(rel_path)?;
    let scoped_key = dir.opfs_key_for_file(rel_path);
    let candidate_key = if let Some(sz) = query_opfs_file_size(&scoped_key).await? {
        if sz > MAX_EPHEMERAL_METADATA_FILE_BYTES {
            return Err(WebError::Opfs(format!(
                "Metadata file '{rel_path}' ({sz} B) exceeds {MAX_EPHEMERAL_METADATA_FILE_BYTES} B ephemeral read cap"
            )));
        }
        scoped_key
    } else {
        if let Some(bare_sz) = query_opfs_file_size(rel_path).await?
            && bare_sz > MAX_EPHEMERAL_METADATA_FILE_BYTES
        {
            return Err(WebError::Opfs(format!(
                "Metadata file '{rel_path}' ({bare_sz} B) exceeds {MAX_EPHEMERAL_METADATA_FILE_BYTES} B ephemeral read cap"
            )));
        }
        rel_path.to_owned()
    };
    multiplexer.read_all_bytes_ephemeral(&candidate_key).await
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
async fn open_opfs_source_in_verified_dir(
    dir: &VerifiedOpfsModelDir,
    rel_path: &str,
    multiplexer: &Arc<OpfsHandleMultiplexer>,
) -> Result<(OpfsByteSource, bool)> {
    let scoped_key = dir.opfs_key_for_file(rel_path);
    let was_scoped_cached = multiplexer.has_cached_handle(&scoped_key);
    match OpfsByteSource::open_with_multiplexer(&scoped_key, Arc::clone(multiplexer)).await {
        Ok(src) => Ok((src, was_scoped_cached)),
        Err(scoped_err) => {
            tracing::debug!(
                %scoped_err,
                file = %rel_path,
                "scoped OPFS key missing; retrying with the bare relative path"
            );
            let was_bare_cached = multiplexer.has_cached_handle(rel_path);
            let src = OpfsByteSource::open_with_multiplexer(rel_path, Arc::clone(multiplexer))
                .await
                .map_err(WebError::from)?;
            Ok((src, was_bare_cached))
        }
    }
}

/// Read `generation_config.json` if the checkpoint ships one; a malformed file is a hard error.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
async fn load_generation_config(
    dir: &VerifiedOpfsModelDir,
    multiplexer: &OpfsHandleMultiplexer,
) -> Result<GenerationConfig> {
    if !dir.has_file(FILE_GENERATION_CONFIG_JSON) {
        return Ok(GenerationConfig::default());
    }
    let gen_bytes =
        read_opfs_metadata_bytes_in_verified_dir(dir, FILE_GENERATION_CONFIG_JSON, multiplexer)
            .await?;
    serde_json::from_slice::<GenerationConfig>(&gen_bytes).map_err(|err| {
        WebError::Engine(format!(
            "Malformed {FILE_GENERATION_CONFIG_JSON} in OPFS: {err}"
        ))
    })
}

struct PinnedShardEntry {
    key: String,
    was_cached: bool,
    retained_pin: Arc<RetainedShardPin>,
}

/// RAII lease keeping opened checkpoint shards pinned across model construction, [`Engine::new`],
/// and [`Engine::preload_gpu`], guaranteeing deterministic release on every early `Err` path (`L181.C`).
struct PinnedShardLoadLease {
    multiplexer: Arc<OpfsHandleMultiplexer>,
    entries: Vec<PinnedShardEntry>,
}

impl PinnedShardLoadLease {
    fn new(multiplexer: Arc<OpfsHandleMultiplexer>, capacity: usize) -> Self {
        Self {
            multiplexer,
            entries: Vec::with_capacity(capacity),
        }
    }

    fn register_opened_shard(&mut self, src: &mut OpfsByteSource, was_cached: bool) {
        let key = src.file_name().to_owned();
        self.multiplexer.pin_file(&key);
        let retained_pin = RetainedShardPin::new(Arc::clone(&self.multiplexer), key.clone());
        src.attach_retained_pin(Arc::clone(&retained_pin));
        self.entries.push(PinnedShardEntry {
            key,
            was_cached,
            retained_pin,
        });
    }

    fn complete_after_preload(mut self, release_resident_shards: bool) {
        let entries = std::mem::take(&mut self.entries);
        if release_resident_shards {
            for entry in entries {
                self.multiplexer.unpin_file(&entry.key);
                if let Err(err) = self.multiplexer.close_file(&entry.key) {
                    tracing::debug!(
                        file = %entry.key,
                        error = %err,
                        "Failed closing fully resident OPFS shard handle after Engine::preload_gpu"
                    );
                }
            }
            if let Err(err) = self.multiplexer.evict_lru_to_budget() {
                tracing::debug!(
                    error = %err,
                    "Failed trimming OPFS multiplexer after Engine::preload_gpu"
                );
            }
        } else {
            for entry in entries {
                entry.retained_pin.arm();
            }
        }
    }
}

impl Drop for PinnedShardLoadLease {
    fn drop(&mut self) {
        if self.entries.is_empty() {
            return;
        }
        for entry in self.entries.drain(..) {
            self.multiplexer.unpin_file(&entry.key);
            if !entry.was_cached
                && let Err(err) = self.multiplexer.close_file(&entry.key)
            {
                tracing::debug!(
                    file = %entry.key,
                    error = %err,
                    "Failed closing newly opened OPFS shard handle after aborted load"
                );
            }
        }
        if let Err(err) = self.multiplexer.evict_lru_to_budget() {
            tracing::debug!(
                error = %err,
                "Failed evicting unpinned OPFS shard handles to budget after aborted load"
            );
        }
    }
}

const fn linear_holds_zero_copy(linear: &flm_model::modules::linear::QuantLinear) -> bool {
    matches!(
        linear.w_q,
        flm_model::modules::linear::QuantBuffer::ZeroCopy { .. }
    ) || matches!(
        linear.scales,
        flm_model::modules::linear::QuantBuffer::ZeroCopy { .. }
    ) || matches!(
        linear.biases,
        flm_model::modules::linear::QuantBuffer::ZeroCopy { .. }
    )
}

/// Returns `true` iff every weight read by `engine` during prefill/decode is permanently GPU-resident
/// (so closing OPFS `.safetensors` handles cannot affect inference).
fn engine_can_release_opfs_shards(engine: &Engine) -> bool {
    if engine.force_cpu
        || !engine.is_fully_resident()
        || engine.model.deferred_checkpoint_towers.is_some()
    {
        return false;
    }
    let Some(gw) = engine.model.cached_graph_weights.get() else {
        return false;
    };
    if gw.word_embeddings().is_none() && linear_holds_zero_copy(&engine.model.word_embeddings) {
        return false;
    }
    if gw.lm_head().is_non_affine4() && linear_holds_zero_copy(&engine.model.lm_head) {
        return false;
    }
    if let Some(ext) = engine.model.gemma4_ext.as_deref()
        && let Some(ple) = ext.per_layer_embed.as_ref()
        && linear_holds_zero_copy(&ple.embed_tokens_per_layer)
        && gw
            .gemma4()
            .and_then(|g| g.ple.as_ref())
            .is_none_or(|pw| pw.embed_tokens_per_layer.is_none())
    {
        return false;
    }
    true
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
async fn load_json_tokenizer_from_dir(
    dir: &VerifiedOpfsModelDir,
    multiplexer: &OpfsHandleMultiplexer,
) -> Result<Arc<dyn Tokenizer>> {
    let tokenizer_bytes =
        read_opfs_metadata_bytes_in_verified_dir(dir, FILE_TOKENIZER_JSON, multiplexer).await?;
    let tok_val: serde_json::Value = serde_json::from_slice(&tokenizer_bytes)
        .map_err(|err| WebError::Engine(format!("Invalid {FILE_TOKENIZER_JSON}: {err}")))?;
    load_tokenizer_from_json(&tok_val)
        .map_err(|err| WebError::Engine(format!("Tokenizer::from_json failed: {err}")))
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
async fn load_safetensors_engine_from_opfs(
    dir: &VerifiedOpfsModelDir,
    device: Arc<WgpuDevice>,
    multiplexer: &Arc<OpfsHandleMultiplexer>,
) -> Result<(Arc<Engine>, Arc<dyn Tokenizer>)> {
    let config_bytes =
        read_opfs_metadata_bytes_in_verified_dir(dir, FILE_CONFIG_JSON, multiplexer).await?;
    let tokenizer = load_json_tokenizer_from_dir(dir, multiplexer).await?;
    let gen_cfg = load_generation_config(dir, multiplexer).await?;

    let active_shards = if dir.has_file(FILE_SAFETENSORS_INDEX_JSON) {
        let index_bytes =
            read_opfs_metadata_bytes_in_verified_dir(dir, FILE_SAFETENSORS_INDEX_JSON, multiplexer)
                .await?;
        let indexed =
            flm_common::hf_manifest::discover_shards_from_index(&index_bytes).map_err(|err| {
                WebError::Manifest(format!("Invalid safetensors index in OPFS: {err}"))
            })?;
        indexed.into_iter().collect()
    } else {
        let shard_rel_paths = dir.safetensors_shard_paths();
        if shard_rel_paths.is_empty() {
            vec![SINGLE_SHARD_FILE_NAME.to_owned()]
        } else {
            shard_rel_paths
        }
    };

    let mut shard_lease = PinnedShardLoadLease::new(Arc::clone(multiplexer), active_shards.len());
    let mut shard_sources = Vec::with_capacity(active_shards.len());
    for rel_path in &active_shards {
        let (mut src, was_cached) =
            open_opfs_source_in_verified_dir(dir, rel_path, multiplexer).await?;
        shard_lease.register_opened_shard(&mut src, was_cached);
        shard_sources.push(src);
    }

    let model = {
        let st = Arc::new(
            SafeTensors::from_sharded_sources(shard_sources, BTreeMap::new()).map_err(|err| {
                WebError::Engine(format!("Failed to parse SafeTensors shards: {err}"))
            })?,
        );
        let compute_device: Arc<dyn ComputeDevice> = device;
        let loaded = flm_model::loader::load_model_from_sources_with_arch(
            &config_bytes,
            &st,
            compute_device,
            None,
            &flm_model::loader::LoadOptions::default(),
        )
        .map_err(|err| {
            WebError::Engine(format!("load_model_from_sources_with_arch failed: {err}"))
        })?;
        drop(config_bytes);
        loaded
    };

    let engine = Engine::new(Arc::new(model), Arc::clone(&tokenizer), gen_cfg)?;
    engine
        .preload_gpu()
        .map_err(|err| WebError::Engine(format!("Engine::preload_gpu failed: {err}")))?;
    shard_lease.complete_after_preload(engine_can_release_opfs_shards(&engine));
    Ok((Arc::new(engine), tokenizer))
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
async fn load_gguf_engine_from_opfs(
    dir: &VerifiedOpfsModelDir,
    device: Arc<WgpuDevice>,
    multiplexer: &Arc<OpfsHandleMultiplexer>,
) -> Result<(Arc<Engine>, Arc<dyn Tokenizer>)> {
    let gen_cfg = load_generation_config(dir, multiplexer).await?;
    let explicit_tokenizer = if dir.has_file(FILE_TOKENIZER_JSON) {
        Some(load_json_tokenizer_from_dir(dir, multiplexer).await?)
    } else {
        None
    };

    let gguf_shards = dir.gguf_shard_paths();
    if gguf_shards.is_empty() {
        return Err(WebError::Manifest(format!(
            "Verified GGUF directory '{}' contains zero primary .gguf weight shards",
            dir.directory_name()
        )));
    }

    let mut shard_lease = PinnedShardLoadLease::new(Arc::clone(multiplexer), gguf_shards.len());
    let mut shard_sources = Vec::with_capacity(gguf_shards.len());
    for rel_path in &gguf_shards {
        let (mut src, was_cached) =
            open_opfs_source_in_verified_dir(dir, rel_path, multiplexer).await?;
        shard_lease.register_opened_shard(&mut src, was_cached);
        shard_sources.push(src);
    }

    let tokenizer = if let Some(tok) = explicit_tokenizer {
        tok
    } else {
        let primary_shard = shard_sources.first().ok_or_else(|| {
            WebError::Manifest("GGUF shard_sources unexpectedly empty".to_owned())
        })?;
        let (tok, header_bytes_read) = load_tokenizer_from_gguf_reader(ByteSourceSeekReader::new(
            primary_shard,
        ))
        .map_err(|err| {
            WebError::Engine(format!(
                "Failed loading embedded GGUF tokenizer from '{}': {err}",
                primary_shard.file_name()
            ))
        })?;
        tracing::debug!(
            shard = %primary_shard.file_name(),
            header_bytes_read,
            "Loaded embedded GGUF tokenizer via header-only OpfsByteSource stream"
        );
        tok
    };

    let model =
        {
            let byte_sources: Vec<Arc<dyn ByteSource>> = shard_sources
                .into_iter()
                .map(|src| -> Arc<dyn ByteSource> { Arc::new(OpfsGgufShardSource::new(src)) })
                .collect();
            let store = Arc::new(GgufMappedStore::from_shard_sources(byte_sources).map_err(
                |err| WebError::Engine(format!("Failed to parse GGUF shard(s) from OPFS: {err}")),
            )?);
            let compute_device: Arc<dyn ComputeDevice> = device;
            flm_model::Model::from_gguf_store(compute_device, &store, None)
                .map_err(|err| WebError::Engine(format!("Model::from_gguf_store failed: {err}")))?
        };

    let engine = Engine::new(Arc::new(model), Arc::clone(&tokenizer), gen_cfg)?;
    engine
        .preload_gpu()
        .map_err(|err| WebError::Engine(format!("Engine::preload_gpu failed: {err}")))?;
    shard_lease.complete_after_preload(true);
    Ok((Arc::new(engine), tokenizer))
}

/// Open and validate a verified Strata latent-MoE pack in OPFS (`L191.B`).
///
/// # Errors
/// Returns [`WebError`] if `dir` is not a complete [`OpfsCheckpointFormat::StrataPack`], if any
/// metadata file is malformed, or if opening weight `OpfsByteSource` handles fails.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub async fn open_strata_pack_from_opfs(
    dir: &VerifiedOpfsModelDir,
) -> Result<OpfsStrataPackHandles> {
    let mux = shared_worker_opfs_multiplexer();
    open_strata_pack_from_opfs_with_multiplexer(dir, &mux).await
}

/// Open a verified Strata pack in OPFS through an explicit [`OpfsHandleMultiplexer`] (`L191.B`).
///
/// Returns pinned 64-bit [`ByteSource`] handles alongside parsed geometry, manifests, column
/// scales, and tokenizer bytes for `StrataEngine::from_byte_sources`.
///
/// # Errors
/// Returns [`WebError`] if `dir` is not a complete [`OpfsCheckpointFormat::StrataPack`], if any
/// metadata file is malformed, or if opening weight `OpfsByteSource` handles fails.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub async fn open_strata_pack_from_opfs_with_multiplexer(
    dir: &VerifiedOpfsModelDir,
    multiplexer: &Arc<OpfsHandleMultiplexer>,
) -> Result<OpfsStrataPackHandles> {
    let format = dir.checkpoint_format()?;
    if format != OpfsCheckpointFormat::StrataPack {
        return Err(WebError::Manifest(format!(
            "Expected StrataPack checkpoint in '{}', found {format}",
            dir.directory_name()
        )));
    }

    let index_bytes =
        read_opfs_metadata_bytes_in_verified_dir(dir, STRATA_FILE_INDEX_TXT, multiplexer).await?;
    let index_text = std::str::from_utf8(&index_bytes).map_err(|err| {
        WebError::Manifest(format!("Invalid UTF-8 in {STRATA_FILE_INDEX_TXT}: {err}"))
    })?;
    let index_summary = parse_pack_index_txt(index_text)
        .map_err(|err| WebError::Manifest(format!("Invalid {STRATA_FILE_INDEX_TXT}: {err}")))?;

    let native_experts_bytes =
        read_opfs_metadata_bytes_in_verified_dir(dir, STRATA_FILE_NATIVE_EXPERTS_TXT, multiplexer)
            .await?;
    let native_experts_text = std::str::from_utf8(&native_experts_bytes).map_err(|err| {
        WebError::Manifest(format!(
            "Invalid UTF-8 in {STRATA_FILE_NATIVE_EXPERTS_TXT}: {err}"
        ))
    })?;

    let (model_json, model_json_bytes) = if dir.has_file(STRATA_FILE_MODEL_JSON) {
        let mj_bytes =
            read_opfs_metadata_bytes_in_verified_dir(dir, STRATA_FILE_MODEL_JSON, multiplexer)
                .await?;
        let parsed: StrataModelJson = serde_json::from_slice(&mj_bytes).map_err(|err| {
            WebError::Manifest(format!("Malformed {STRATA_FILE_MODEL_JSON}: {err}"))
        })?;
        (Some(parsed), Some(mj_bytes))
    } else {
        (None, None)
    };

    let generation_config = load_generation_config(dir, multiplexer).await?;

    let mut scale_files = BTreeMap::new();
    for (layer_idx, rel_path) in dir.strata_scale_paths() {
        let scale_bytes =
            read_opfs_metadata_bytes_in_verified_dir(dir, &rel_path, multiplexer).await?;
        scale_files.insert(layer_idx, scale_bytes);
    }

    let mut tokenizer_files = BTreeMap::new();
    for rel_path in dir.strata_tokenizer_paths() {
        let tok_bytes =
            read_opfs_metadata_bytes_in_verified_dir(dir, &rel_path, multiplexer).await?;
        tokenizer_files.insert(rel_path, tok_bytes);
    }

    let (latent_rel_path, latent_dense_kind) = if dir.has_file(STRATA_FILE_LATENT_DENSE_Q4) {
        (STRATA_FILE_LATENT_DENSE_Q4, OpfsStrataLatentDenseKind::Q4_0)
    } else if dir.has_file(STRATA_FILE_LATENT_DENSE_Q8) {
        (STRATA_FILE_LATENT_DENSE_Q8, OpfsStrataLatentDenseKind::Q8_0)
    } else {
        return Err(WebError::Manifest(format!(
            "StrataPack '{}' is missing required {STRATA_FILE_LATENT_DENSE_Q4} or {STRATA_FILE_LATENT_DENSE_Q8}",
            dir.directory_name()
        )));
    };

    let mut shard_lease = PinnedShardLoadLease::new(Arc::clone(multiplexer), 5);

    let (mut skel_src, skel_cached) =
        open_opfs_source_in_verified_dir(dir, STRATA_FILE_SKELETON_GGUF, multiplexer).await?;
    shard_lease.register_opened_shard(&mut skel_src, skel_cached);

    let (mut exp_src, exp_cached) =
        open_opfs_source_in_verified_dir(dir, STRATA_FILE_EXPERTS_BIN, multiplexer).await?;
    shard_lease.register_opened_shard(&mut exp_src, exp_cached);

    let (mut lat_src, lat_cached) =
        open_opfs_source_in_verified_dir(dir, latent_rel_path, multiplexer).await?;
    shard_lease.register_opened_shard(&mut lat_src, lat_cached);

    let ple_gguf: Option<Arc<dyn ByteSource>> = if let Some(ple_rel) = dir.strata_ple_gguf_path() {
        let (mut ple_src, ple_cached) =
            open_opfs_source_in_verified_dir(dir, &ple_rel, multiplexer).await?;
        shard_lease.register_opened_shard(&mut ple_src, ple_cached);
        Some(Arc::new(ple_src))
    } else {
        None
    };

    let labels_bin: Option<Arc<dyn ByteSource>> = if dir.has_file(STRATA_FILE_LABELS_BIN) {
        let (mut lbl_src, lbl_cached) =
            open_opfs_source_in_verified_dir(dir, STRATA_FILE_LABELS_BIN, multiplexer).await?;
        shard_lease.register_opened_shard(&mut lbl_src, lbl_cached);
        Some(Arc::new(lbl_src))
    } else {
        None
    };

    let skeleton_header = parse_gguf_v3_header(
        ByteSourceSeekReader::new(&skel_src),
        skel_src.len_u64(),
        STRATA_FILE_SKELETON_GGUF,
    )
    .map_err(|err| {
        WebError::Engine(format!(
            "Failed parsing {STRATA_FILE_SKELETON_GGUF} header: {err}"
        ))
    })?;
    let geometry = parse_skeleton_geometry(&skeleton_header)
        .map_err(|err| WebError::Engine(format!("Invalid Strata skeleton geometry: {err}")))?;
    let experts_manifest =
        parse_native_experts_txt(native_experts_text, &geometry).map_err(|err| {
            WebError::Engine(format!("Invalid {STRATA_FILE_NATIVE_EXPERTS_TXT}: {err}"))
        })?;
    if exp_src.len_u64() != experts_manifest.total_bytes {
        return Err(WebError::Manifest(format!(
            "{STRATA_FILE_EXPERTS_BIN} size mismatch: expected {} B from {STRATA_FILE_NATIVE_EXPERTS_TXT}, got {} B",
            experts_manifest.total_bytes,
            exp_src.len_u64()
        )));
    }

    let skeleton_gguf: Arc<dyn ByteSource> = Arc::new(skel_src);
    let experts_bin: Arc<dyn ByteSource> = Arc::new(exp_src);
    let latent_dense: Arc<dyn ByteSource> = Arc::new(lat_src);
    shard_lease.complete_after_preload(false);

    Ok(OpfsStrataPackHandles {
        skeleton_gguf,
        experts_bin,
        latent_dense,
        latent_dense_kind,
        ple_gguf,
        labels_bin,
        model_json,
        model_json_bytes,
        index_bytes,
        native_experts_bytes,
        skeleton_header,
        geometry,
        index_summary,
        experts_manifest,
        scale_files,
        tokenizer_files,
        generation_config,
    })
}

/// Load a multi-format [`Engine`] and [`Tokenizer`] (`SafeTensors` or `GGUF`) from a
/// [`VerifiedOpfsModelDir`] onto a [`WgpuDevice`] (`L66.4`, `L191.B`).
///
/// # Errors
/// Returns [`WebError`] if any required file is missing in OPFS, if `generation_config.json` is
/// present but malformed, or if model/tokenizer construction fails.
///
/// ```rust
/// use flm_web::DownloadConfig;
/// let cfg = DownloadConfig::default();
/// assert!(cfg.max_retries >= 1);
/// ```
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub async fn load_engine_from_opfs(
    dir: &VerifiedOpfsModelDir,
    device: Arc<WgpuDevice>,
) -> Result<(Arc<Engine>, Arc<dyn Tokenizer>)> {
    let mux = shared_worker_opfs_multiplexer();
    load_engine_from_opfs_with_multiplexer(dir, device, &mux).await
}

/// Load a multi-format [`Engine`] and [`Tokenizer`] from `dir` using an explicit
/// [`OpfsHandleMultiplexer`] (`L181.C`, `L191.B`).
///
/// Dispatches structurally on [`VerifiedOpfsModelDir::checkpoint_format`]:
/// - [`OpfsCheckpointFormat::SafeTensors`]: sharded 64-bit [`OpfsByteSource`] + `config.json` + `tokenizer.json`.
/// - [`OpfsCheckpointFormat::Gguf`]: single/split `.gguf` via [`GgufMappedStore`] + [`flm_model::Model::from_gguf_store`]
///   with either `tokenizer.json` or header-streamed embedded GGUF tokenizer.
/// - [`OpfsCheckpointFormat::StrataPack`]: opens and validates [`OpfsStrataPackHandles`] over 64-bit
///   [`OpfsByteSource`] handles (`L191.B` foundation for `L191.C` `StrataEngine::from_byte_sources`).
///
/// # Errors
/// Returns [`WebError`] if reading OPFS artefacts or constructing the engine fails.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub async fn load_engine_from_opfs_with_multiplexer(
    dir: &VerifiedOpfsModelDir,
    device: Arc<WgpuDevice>,
    multiplexer: &Arc<OpfsHandleMultiplexer>,
) -> Result<(Arc<Engine>, Arc<dyn Tokenizer>)> {
    let prior_breadcrumb = crate::memory_budget::arm_opfs_load_death_breadcrumb(
        multiplexer,
        dir.directory_name(),
        crate::memory_budget::active_browser_memory_policy(),
    )
    .await?;

    let load_res = match dir.checkpoint_format() {
        Ok(OpfsCheckpointFormat::SafeTensors) => {
            load_safetensors_engine_from_opfs(dir, device, multiplexer).await
        }
        Ok(OpfsCheckpointFormat::Gguf) => {
            load_gguf_engine_from_opfs(dir, device, multiplexer).await
        }
        Ok(OpfsCheckpointFormat::StrataPack) => {
            match open_strata_pack_from_opfs_with_multiplexer(dir, multiplexer).await {
                Ok(pack) => Err(WebError::Capability(format!(
                    "StrataPack '{}' verified over OpfsByteSource ({} layers, latent_dim={}, {:?} D/U); StrataEngine ByteSource runtime mounts in L191.C",
                    dir.directory_name(),
                    pack.geometry.n_layers,
                    pack.experts_manifest.latent_dim,
                    pack.latent_dense_kind,
                ))),
                Err(err) => Err(err),
            }
        }
        Err(err) => Err(err),
    };
    if let crate::memory_budget::OpfsLoadBreadcrumbSettlement::Settle(target) =
        crate::memory_budget::settle_opfs_load_death_breadcrumb(
            prior_breadcrumb.as_ref(),
            &load_res,
        )
    {
        crate::memory_budget::restore_or_disarm_opfs_load_death_breadcrumb(multiplexer, target)
            .await;
    }
    load_res
}
