//! Exact 3-gram PLE row hashing and bounded `pread` / `ByteSource` + LRU reader (`L189.A`, `L191.C`).
//!
//! Never memory-maps `ple-fp8.gguf` (`47.68 GiB`): reads only `16` scattered rows per token
//! (`2,560 B/tok` for `F8_E4M3`) via `pread` or 64-bit `ByteSource::read_exact_at_u64` with a
//! bounded set-associative cache.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

use flm_common::{Error, Result};
use flm_quant::strata::{
    BLOCK_Q4_0_RAW_BYTES, BLOCK_Q8_0_RAW_BYTES, STRATA_TYPE_BF16, STRATA_TYPE_I8,
    STRATA_TYPE_IQ4_NL, STRATA_TYPE_Q4_0, STRATA_TYPE_Q8_0, dequant_bf16_row_le,
    dequant_iq4_nl_row_raw, dequant_ple_fp8_e4m3_row, dequant_ple_nvfp4x16_row,
    dequant_q4_0_row_raw, dequant_q8_0_row_raw,
};
use flm_safetensors::ByteSource;

use super::{config::StrataPleConfig, gguf_header::StrataGgufHeader};

/// Sentinel token ID representing a missing predecessor (`LLAMA_TOKEN_NULL = -1`).
pub const PLE_TOKEN_NULL: i32 = -1;
/// GGUF tensor name holding the PLE n-gram table.
pub const PLE_TENSOR_NAME: &str = "per_layer_token_embd.weight";
/// GGUF metadata key naming the `I8`-packed PLE row format (`"f8_e4m3"` or `"nvfp4x16"`).
const KV_PLE_FORMAT: &str = "strata.ple.format";
/// GGUF metadata key holding the positive table-wide scale factor.
const KV_PLE_SCALE: &str = "strata.ple.scale";
/// Format string for `F8_E4M3` rows (`160 B` per `160`-element row).
const PLE_FMT_F8_E4M3: &str = "f8_e4m3";
/// Format string for `nvfp4x16` rows (`90 B` per `160`-element row).
const PLE_FMT_NVFP4X16: &str = "nvfp4x16";
/// Ways per associative cache set (`4`).
const CACHE_SET_WAYS: usize = 4;
/// Empty cache tag sentinel (`u64::MAX`).
const EMPTY_TAG: u64 = u64::MAX;
/// Elements per `Q4_0` / `Q8_0` / `IQ4_NL` block (`32`).
const Q_BLOCK_ELEMS: usize = 32;
/// Elements per `nvfp4x16` sub-block (`16`).
const NVFP4_SUB_ELEMS: usize = 16;
/// OS page rounding granule (`4096 B`) for `fadvise(DontNeed)`.
#[cfg(unix)]
const PAGE_ALIGN_BYTES: u64 = 4_096;

/// On-disk row encoding of `per_layer_token_embd.weight`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrataPleFormat {
    /// `F8_E4M3` (`e4m3fn`, `1 B/elem`, scaled by `strata.ple.scale`).
    F8E4m3,
    /// `NVFP4x16` (`dim/2 B` E2M1 + `dim/16 B` E4M3, scaled by `strata.ple.scale`).
    Nvfp4X16,
    /// `IQ4_NL` (`18 B` per `32` elements).
    Iq4Nl,
    /// `Q4_0` (`18 B` per `32` elements).
    Q4_0,
    /// `Q8_0` (`34 B` per `32` elements).
    Q8_0,
    /// `BF16` (`2 B/elem`, unscaled).
    Bf16,
}

impl StrataPleFormat {
    /// Human-readable format name for diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F8E4m3 => "F8_E4M3",
            Self::Nvfp4X16 => "NVFP4x16",
            Self::Iq4Nl => "IQ4_NL",
            Self::Q4_0 => "Q4_0",
            Self::Q8_0 => "Q8_0",
            Self::Bf16 => "BF16",
        }
    }

    /// Encoded bytes per `head_dim`-wide row.
    #[must_use]
    pub const fn row_bytes(self, head_dim: usize) -> usize {
        match self {
            Self::F8E4m3 => head_dim,
            Self::Nvfp4X16 => head_dim.div_euclid(2) + head_dim.div_euclid(NVFP4_SUB_ELEMS),
            Self::Iq4Nl | Self::Q4_0 => head_dim.div_euclid(Q_BLOCK_ELEMS) * BLOCK_Q4_0_RAW_BYTES,
            Self::Q8_0 => head_dim.div_euclid(Q_BLOCK_ELEMS) * BLOCK_Q8_0_RAW_BYTES,
            Self::Bf16 => head_dim * 2,
        }
    }

    /// Decode one raw row of `row_bytes(head_dim)` into `out` (`len == head_dim`).
    pub fn decode_row(self, raw: &[u8], scale: f32, out: &mut [f32]) {
        match self {
            Self::F8E4m3 => dequant_ple_fp8_e4m3_row(raw, scale, out),
            Self::Nvfp4X16 => dequant_ple_nvfp4x16_row(raw, scale, out),
            Self::Iq4Nl => dequant_iq4_nl_row_raw(raw, out),
            Self::Q4_0 => dequant_q4_0_row_raw(raw, out),
            Self::Q8_0 => dequant_q8_0_row_raw(raw, out),
            Self::Bf16 => dequant_bf16_row_le(raw, out),
        }
    }
}

/// Compute `cfg.total_heads` (`16`) row indices into `per_layer_token_embd.weight` for `token`
/// given oldest-first `prev` (`len == cfg.ngram_size - 1`, [`PLE_TOKEN_NULL`] for absent slots).
///
/// Transcribed bit-for-bit from upstream `ngram.cpp::ngram_rows`:
/// - `XOR` fold of 64-bit wrapping products `ctx[j] * layer_multipliers[j]`;
/// - `% head_vocab_sizes[h] + head_offsets[h]`;
/// - EOS cut on predecessors propagates forward to all older positions; `token`'s own EOS does NOT cut.
pub fn compute_ngram_rows(
    token: i32,
    prev_oldest_first: &[i32],
    cfg: &StrataPleConfig,
    out: &mut [u32],
) {
    let n_prev = cfg.ngram_size - 1;
    debug_assert_eq!(prev_oldest_first.len(), n_prev);
    debug_assert_eq!(out.len(), cfg.total_heads);

    let mut cut = false;
    let t0_u64 = i64::from(token).cast_unsigned();
    let mul0 = match cfg.layer_multipliers.first() {
        Some(&m) => m,
        None => 0,
    };
    let mut mixed = t0_u64.wrapping_mul(mul0);

    for s in 1..cfg.ngram_size {
        let raw_prev = if cut {
            PLE_TOKEN_NULL
        } else {
            prev_oldest_first
                .get(n_prev - s)
                .copied()
                .unwrap_or(PLE_TOKEN_NULL)
        };
        cut = cut || raw_prev < 0 || raw_prev == cfg.eos_token_id;
        let ctx_s = if cut { cfg.eos_token_id } else { raw_prev };
        let mul_s = cfg.layer_multipliers.get(s).map_or(1, |&m| m);
        let term = i64::from(ctx_s).cast_unsigned().wrapping_mul(mul_s);
        mixed ^= term;

        let base = (s - 1) * cfg.heads_per_ngram;
        for g in 0..cfg.heads_per_ngram {
            let h = base + g;
            let vocab = cfg.head_vocab_sizes.get(h).copied().unwrap_or(1);
            let offset = match cfg.head_offsets.get(h) {
                Some(&o) => o,
                None => 0,
            };
            let idx = (mixed % vocab).wrapping_add(offset);
            if let Some(dst) = out.get_mut(h) {
                *dst = super::num::low_u32(idx);
            }
        }
    }
}

/// 4-way set-associative LRU row cache holding compact raw encoded PLE rows (`<= cache_budget_bytes`).
struct PleRowCache {
    num_sets: usize,
    row_bytes: usize,
    tags: Vec<u64>,
    stamps: Vec<u64>,
    clock: u64,
    data: Vec<u8>,
}

impl PleRowCache {
    fn new(cache_budget_bytes: u64, row_bytes: usize) -> Self {
        let slot_overhead = (row_bytes + size_of::<u64>() * 2).max(1);
        let max_slots =
            super::num::u64_to_usize(cache_budget_bytes.div_euclid(slot_overhead as u64));
        let raw_sets = max_slots.div_euclid(CACHE_SET_WAYS);
        let num_sets = if raw_sets == 0 {
            0
        } else {
            1usize << raw_sets.ilog2()
        };
        let total_slots = num_sets * CACHE_SET_WAYS;
        Self {
            num_sets,
            row_bytes,
            tags: vec![EMPTY_TAG; total_slots],
            stamps: vec![0u64; total_slots],
            clock: 0,
            data: vec![0u8; total_slots * row_bytes],
        }
    }

    #[inline]
    const fn set_index(&self, row: u64) -> usize {
        const FIB_MIX: u64 = 0x9E37_79B9_7F4A_7C15;
        super::num::u64_to_usize(row.wrapping_mul(FIB_MIX) >> 16) & (self.num_sets - 1)
    }

    fn lookup(&mut self, row: u64, dst: &mut [u8]) -> bool {
        if self.num_sets == 0 {
            return false;
        }
        let base = self.set_index(row) * CACHE_SET_WAYS;
        for way in 0..CACHE_SET_WAYS {
            let slot = base + way;
            if self.tags.get(slot).copied() == Some(row) {
                self.clock = self.clock.wrapping_add(1);
                if let Some(st) = self.stamps.get_mut(slot) {
                    *st = self.clock;
                }
                let src = super::num::sub(&self.data, slot * self.row_bytes, self.row_bytes);
                dst.copy_from_slice(src);
                return true;
            }
        }
        false
    }

    fn insert(&mut self, row: u64, src: &[u8]) {
        if self.num_sets == 0 {
            return;
        }
        let base = self.set_index(row) * CACHE_SET_WAYS;
        let mut victim = base;
        let mut oldest = u64::MAX;
        for way in 0..CACHE_SET_WAYS {
            let slot = base + way;
            let tag = self.tags.get(slot).copied().unwrap_or(EMPTY_TAG);
            if tag == row || tag == EMPTY_TAG {
                victim = slot;
                break;
            }
            let st = super::num::copy_at(&self.stamps, slot, 0);
            if st < oldest {
                oldest = st;
                victim = slot;
            }
        }
        self.clock = self.clock.wrapping_add(1);
        if let Some(t) = self.tags.get_mut(victim) {
            *t = row;
        }
        if let Some(st) = self.stamps.get_mut(victim) {
            *st = self.clock;
        }
        super::num::sub_mut(&mut self.data, victim * self.row_bytes, self.row_bytes)
            .copy_from_slice(src);
    }

    fn clear(&mut self) -> u64 {
        let occupied = self.tags.iter().filter(|&&t| t != EMPTY_TAG).count();
        self.tags.fill(EMPTY_TAG);
        self.stamps.fill(0);
        self.clock = 0;
        (occupied as u64).saturating_mul(self.row_bytes as u64)
    }
}

/// Validated metadata of a PLE table sidecar (`ple-fp8.gguf`).
#[derive(Debug, Clone, Copy)]
pub struct PleTableMeta {
    /// On-disk row encoding.
    pub format: StrataPleFormat,
    /// Table-wide scale (`1.0` for self-scaled block/BF16 formats).
    pub scale: f32,
    /// Elements per row (`160`).
    pub head_dim: usize,
    /// Encoded bytes per row (`160` for `F8_E4M3`, `90` for `NVFP4x16`/`IQ4_NL`/`Q4_0`).
    pub row_bytes: usize,
    /// Total rows in table (`320_001_536` for 48-layer `qwen4exp`).
    pub num_rows: u64,
    /// Absolute file offset where row `0` begins (`data_offset + tensor.rel_offset`).
    pub table_offset: u64,
}

/// Validate a parsed `ple-fp8.gguf` header against `ple_cfg` (`L189.A`).
///
/// # Errors
/// Returns [`Error::Config`] or [`Error::InvalidShape`] on missing tensor, unknown format,
/// missing/non-positive scale, shape mismatch, or extra/truncated bytes.
pub fn validate_ple_header(
    hdr: &StrataGgufHeader,
    ple_cfg: &StrataPleConfig,
) -> Result<PleTableMeta> {
    let t = hdr.tensors.get(PLE_TENSOR_NAME).ok_or_else(|| {
        Error::Config(format!(
            "ple GGUF missing required tensor '{PLE_TENSOR_NAME}'"
        ))
    })?;
    if t.dims.len() != 2 {
        return Err(Error::InvalidShape(format!(
            "{PLE_TENSOR_NAME} must be 2-D, got {:?}",
            t.dims
        )));
    }
    let head_dim = ple_cfg.head_dim;
    let (format, scale, want_ne0) = match t.ggml_type {
        STRATA_TYPE_I8 => {
            let fmt_str = hdr
                .metadata
                .get(KV_PLE_FORMAT)
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    Error::Config(format!(
                        "{PLE_TENSOR_NAME} has type I8 without required '{KV_PLE_FORMAT}' metadata"
                    ))
                })?;
            let sc = hdr
                .metadata
                .get(KV_PLE_SCALE)
                .and_then(super::gguf_header::StrataGgufValue::as_f64)
                .ok_or_else(|| {
                    Error::Config(format!(
                        "{PLE_TENSOR_NAME} ({fmt_str}) missing required '{KV_PLE_SCALE}' metadata"
                    ))
                })?;
            if !sc.is_finite() || sc <= 0.0 {
                return Err(Error::Config(format!(
                    "{PLE_TENSOR_NAME}: '{KV_PLE_SCALE}'={sc} must be finite and positive"
                )));
            }
            match fmt_str {
                PLE_FMT_F8_E4M3 => (
                    StrataPleFormat::F8E4m3,
                    super::num::f64_to_f32(sc),
                    head_dim as u64,
                ),
                PLE_FMT_NVFP4X16 => {
                    if !head_dim.is_multiple_of(NVFP4_SUB_ELEMS) {
                        return Err(Error::InvalidShape(format!(
                            "nvfp4x16 PLE requires head_dim ({head_dim}) multiple of {NVFP4_SUB_ELEMS}"
                        )));
                    }
                    let rb = StrataPleFormat::Nvfp4X16.row_bytes(head_dim) as u64;
                    (StrataPleFormat::Nvfp4X16, super::num::f64_to_f32(sc), rb)
                }
                other => {
                    return Err(Error::Config(format!(
                        "unsupported {KV_PLE_FORMAT}='{other}' (expected '{PLE_FMT_F8_E4M3}' or '{PLE_FMT_NVFP4X16}')"
                    )));
                }
            }
        }
        STRATA_TYPE_IQ4_NL => (StrataPleFormat::Iq4Nl, 1.0, head_dim as u64),
        STRATA_TYPE_Q4_0 => (StrataPleFormat::Q4_0, 1.0, head_dim as u64),
        STRATA_TYPE_Q8_0 => (StrataPleFormat::Q8_0, 1.0, head_dim as u64),
        STRATA_TYPE_BF16 => (StrataPleFormat::Bf16, 1.0, head_dim as u64),
        other => {
            return Err(Error::Config(format!(
                "unsupported {PLE_TENSOR_NAME} GGUF type id {other}"
            )));
        }
    };
    let &[dim0, num_rows] = t.dims.as_slice() else {
        return Err(Error::InvalidShape(format!(
            "{PLE_TENSOR_NAME} must be 2-D, got {:?}",
            t.dims
        )));
    };
    if dim0 != want_ne0 {
        return Err(Error::InvalidShape(format!(
            "{PLE_TENSOR_NAME} ne0={dim0} != expected {want_ne0} for format {}",
            format.as_str()
        )));
    }
    let row_bytes = format.row_bytes(head_dim);
    let need_bytes = num_rows
        .checked_mul(row_bytes as u64)
        .ok_or_else(|| Error::InvalidShape("PLE table byte size overflow".to_owned()))?;
    let have_payload = hdr.file_size - hdr.data_offset;
    if hdr.tensors.len() == 1 && (t.rel_offset != 0 || need_bytes != have_payload) {
        return Err(Error::Config(format!(
            "PLE table size mismatch: {num_rows} rows x {row_bytes} B = {need_bytes} B, file payload has {have_payload} B"
        )));
    }
    for (&off, &voc) in ple_cfg
        .head_offsets
        .iter()
        .zip(ple_cfg.head_vocab_sizes.iter())
    {
        if off.saturating_add(voc) > num_rows {
            return Err(Error::Config(format!(
                "PLE head range [{off}, {}) exceeds table row count {num_rows}",
                off.saturating_add(voc)
            )));
        }
    }
    Ok(PleTableMeta {
        format,
        scale,
        head_dim,
        row_bytes,
        num_rows,
        table_offset: t.file_offset,
    })
}

enum PleStorage {
    #[cfg(not(target_arch = "wasm32"))]
    NativeFile {
        file: std::fs::File,
        drop_page_cache: bool,
    },
    ByteSource(Arc<dyn ByteSource>),
}

/// Bounded-memory `pread` / `ByteSource` + associative LRU reader for `ple-fp8.gguf` (`L189.A`, `L191.C`).
pub struct PleTableReader {
    storage: PleStorage,
    meta: PleTableMeta,
    cache: Mutex<PleRowCache>,
    hits: AtomicU64,
    misses: AtomicU64,
    bytes_pread: AtomicU64,
}

impl std::fmt::Debug for PleTableReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PleTableReader")
            .field("format", &self.meta.format.as_str())
            .field("num_rows", &self.meta.num_rows)
            .field("row_bytes", &self.meta.row_bytes)
            .finish_non_exhaustive()
    }
}

impl PleTableReader {
    /// Open and validate `ple-fp8.gguf` at `path` for pure `pread` access (zero mmap).
    ///
    /// # Errors
    /// Returns [`Error::Io`], [`Error::Config`], or [`Error::InvalidShape`] on invalid/truncated file.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(
        path: &std::path::Path,
        ple_cfg: &StrataPleConfig,
        cache_budget_bytes: u64,
        drop_page_cache: bool,
    ) -> Result<Self> {
        let file = std::fs::File::open(path).map_err(Error::Io)?;
        let file_size = file.metadata().map_err(Error::Io)?.len();
        let hdr = super::gguf_header::parse_gguf_v3_header(
            &file,
            file_size,
            &path.display().to_string(),
        )?;
        let meta = validate_ple_header(&hdr, ple_cfg)?;
        #[cfg(unix)]
        super::storage::fadvise_best_effort(
            &file,
            0,
            None,
            flm_safetensors::Advice::Random,
            "PLE table",
        );
        let cache = PleRowCache::new(cache_budget_bytes, meta.row_bytes);
        Ok(Self {
            storage: PleStorage::NativeFile {
                file,
                drop_page_cache,
            },
            meta,
            cache: Mutex::new(cache),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            bytes_pread: AtomicU64::new(0),
        })
    }

    /// Open and validate a PLE table over any 64-bit [`ByteSource`] without full-file mapping (`L191.C`).
    ///
    /// # Errors
    /// Returns [`Error::Config`], [`Error::InvalidShape`], or [`Error::Tensor`] on invalid header/bounds.
    pub fn from_byte_source(
        source: Arc<dyn ByteSource>,
        ple_cfg: &StrataPleConfig,
        cache_budget_bytes: u64,
    ) -> Result<Self> {
        let hdr = super::gguf_header::parse_gguf_v3_header_from_byte_source(
            source.as_ref(),
            "ple-fp8.gguf",
        )?;
        let meta = validate_ple_header(&hdr, ple_cfg)?;
        let cache = PleRowCache::new(cache_budget_bytes, meta.row_bytes);
        Ok(Self {
            storage: PleStorage::ByteSource(source),
            meta,
            cache: Mutex::new(cache),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            bytes_pread: AtomicU64::new(0),
        })
    }

    /// Validated PLE table metadata.
    #[inline]
    #[must_use]
    pub const fn meta(&self) -> PleTableMeta {
        self.meta
    }

    /// Tuple `(cache_hits, cache_misses, physical_bytes_pread)`.
    #[must_use]
    pub fn stats(&self) -> (u64, u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
            self.bytes_pread.load(Ordering::Relaxed),
        )
    }

    /// Evict all cached PLE n-gram rows and release clean file page cache, returning reclaimed bytes (`L191.C`).
    #[must_use]
    pub fn clear_cache(&self) -> u64 {
        let cleared = match self.cache.lock() {
            Ok(mut guard) => guard.clear(),
            Err(poisoned) => poisoned.into_inner().clear(),
        };
        #[cfg(not(target_arch = "wasm32"))]
        if let PleStorage::NativeFile { file, .. } = &self.storage {
            super::storage::fadvise_best_effort(
                file,
                0,
                None,
                flm_safetensors::Advice::DontNeed,
                "PLE table trim",
            );
        }
        cleared
    }

    fn supports_parallel_io(&self) -> bool {
        match &self.storage {
            #[cfg(not(target_arch = "wasm32"))]
            PleStorage::NativeFile { .. } => true,
            PleStorage::ByteSource(src) => src.as_slice().is_some(),
        }
    }

    fn pread_exact(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        match &self.storage {
            #[cfg(not(target_arch = "wasm32"))]
            PleStorage::NativeFile {
                file,
                drop_page_cache,
            } => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::FileExt as _;
                    file.read_exact_at(dst, offset).map_err(Error::Io)?;
                    if *drop_page_cache {
                        let page_lo = offset & !(PAGE_ALIGN_BYTES - 1);
                        let end = offset.saturating_add(dst.len() as u64);
                        let page_hi = end.div_ceil(PAGE_ALIGN_BYTES) * PAGE_ALIGN_BYTES;
                        super::storage::fadvise_best_effort(
                            file,
                            page_lo,
                            core::num::NonZeroU64::new(page_hi.saturating_sub(page_lo)),
                            flm_safetensors::Advice::DontNeed,
                            "PLE row",
                        );
                    }
                    Ok(())
                }
                #[cfg(windows)]
                {
                    use std::os::windows::fs::FileExt as _;
                    if *drop_page_cache {
                        tracing::trace!(
                            offset,
                            len = dst.len(),
                            "page-cache drop hint ignored on Windows seek_read for PLE table"
                        );
                    }
                    let mut done = 0usize;
                    while let Some(remaining) = dst.get_mut(done..) {
                        if remaining.is_empty() {
                            break;
                        }
                        let n = file
                            .seek_read(remaining, offset.saturating_add(done as u64))
                            .map_err(Error::Io)?;
                        if n == 0 {
                            return Err(Error::Io(std::io::Error::new(
                                std::io::ErrorKind::UnexpectedEof,
                                "short seek_read on PLE table",
                            )));
                        }
                        done = done.saturating_add(n);
                    }
                    Ok(())
                }
                #[cfg(not(any(unix, windows)))]
                {
                    let _unused_len = dst.len() as u64 ^ offset ^ u64::from(*drop_page_cache);
                    Err(Error::Config(
                        "positional pread unsupported on this target".to_owned(),
                    ))
                }
            }
            PleStorage::ByteSource(src) => src.read_exact_at_u64(offset, dst),
        }
    }

    /// Gather and decode `rows.len()` (`16`) rows head-slowest into `out_emb` (`len == rows.len() * head_dim`),
    /// using caller-provided `raw_scratch` (`len >= row_bytes`) with batched cache locking and
    /// concurrent `pread`s on cache misses (`L189.B`).
    ///
    /// # Errors
    /// Returns [`Error::Io`] or [`Error::InvalidShape`] on out-of-range row or read error.
    pub fn gather_into(
        &self,
        rows: &[u32],
        raw_scratch: &mut [u8],
        out_emb: &mut [f32],
    ) -> Result<()> {
        const MAX_INLINE_HEADS: usize = 32;
        const MAX_INLINE_ROW_BYTES: usize = 320;
        let rb = self.meta.row_bytes;
        let hd = self.meta.head_dim;
        let n_heads = rows.len();
        if raw_scratch.len() < rb || out_emb.len() < n_heads * hd {
            return Err(Error::InvalidShape(
                "PleTableReader::gather_into scratch or output buffer too small".to_owned(),
            ));
        }
        if n_heads == 0 {
            return Ok(());
        }
        for &row_u32 in rows {
            if u64::from(row_u32) >= self.meta.num_rows {
                return Err(Error::InvalidShape(format!(
                    "PLE row index {row_u32} >= table rows {}",
                    self.meta.num_rows
                )));
            }
        }

        let total_raw = n_heads * rb;
        let mut stack_buf = [0u8; MAX_INLINE_HEADS * MAX_INLINE_ROW_BYTES];
        let mut heap_buf = Vec::new();
        let all_raw: &mut [u8] = if total_raw <= stack_buf.len() {
            super::num::sub_mut(&mut stack_buf, 0, total_raw)
        } else {
            heap_buf.resize(total_raw, 0);
            heap_buf.as_mut_slice()
        };

        // Single cache-lock lookup across all 16 heads.
        let mut miss_list: Vec<(usize, u64)> = Vec::new();
        let mut local_hits = 0u64;
        {
            let mut guard = match self.cache.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            for (h, &row_u32) in rows.iter().enumerate() {
                let row = u64::from(row_u32);
                let dst = super::num::sub_mut(all_raw, h * rb, rb);
                if guard.lookup(row, dst) {
                    local_hits += 1;
                } else {
                    miss_list.push((h, row));
                }
            }
        }

        let local_misses = miss_list.len() as u64;
        if !miss_list.is_empty() {
            // Sort by file offset ascending for NVMe/UFS locality and issue concurrent `pread`s.
            miss_list.sort_unstable_by_key(|&(_, row)| row);
            let mut miss_raw = vec![0u8; miss_list.len() * rb];
            if miss_list.len() >= 2 && self.supports_parallel_io() {
                let mut miss_errs: Vec<Option<Error>> = std::iter::repeat_with(|| None)
                    .take(miss_list.len())
                    .collect();
                flm_common::parallel_scoped::scoped_chunks2_mut(
                    &mut miss_raw,
                    rb,
                    &mut miss_errs,
                    1,
                    |idx, dst_row, err_slot| {
                        if let Some(&(_, row)) = miss_list.get(idx) {
                            let off = self.meta.table_offset + row * (rb as u64);
                            if let Err(err) = self.pread_exact(off, dst_row)
                                && let Some(es) = err_slot.first_mut()
                            {
                                *es = Some(err);
                            }
                        }
                    },
                );
                if let Some(err) = miss_errs.into_iter().flatten().next() {
                    return Err(err);
                }
            } else {
                for (mi, &(_, row)) in miss_list.iter().enumerate() {
                    let off = self.meta.table_offset + row * (rb as u64);
                    self.pread_exact(off, super::num::sub_mut(&mut miss_raw, mi * rb, rb))?;
                }
            }

            // Single cache-lock insertion, then scatter into head-ordered `all_raw` after release.
            {
                let mut guard = match self.cache.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                for (mi, &(_, row)) in miss_list.iter().enumerate() {
                    guard.insert(row, super::num::sub(&miss_raw, mi * rb, rb));
                }
            }
            for (mi, &(h, _)) in miss_list.iter().enumerate() {
                let src = super::num::sub(&miss_raw, mi * rb, rb);
                super::num::sub_mut(all_raw, h * rb, rb).copy_from_slice(src);
            }
        }

        for h in 0..n_heads {
            let src = super::num::sub(all_raw, h * rb, rb);
            self.meta.format.decode_row(
                src,
                self.meta.scale,
                super::num::sub_mut(out_emb, h * hd, hd),
            );
        }

        if local_hits > 0 {
            self.hits.fetch_add(local_hits, Ordering::Relaxed);
        }
        if local_misses > 0 {
            self.misses.fetch_add(local_misses, Ordering::Relaxed);
            self.bytes_pread
                .fetch_add(local_misses * (rb as u64), Ordering::Relaxed);
        }
        Ok(())
    }

    /// Batched multi-token PLE gather for prompt prefill: deduplicates cache misses across all
    /// tokens, sorts by file offset, reads them concurrently, and decodes into `out_batch` (`L189.B`).
    ///
    /// # Errors
    /// Returns [`Error::Io`] or [`Error::InvalidShape`] on out-of-range row or read error.
    pub fn gather_batch_into(&self, all_rows: &[u32], out_batch: &mut [f32]) -> Result<()> {
        let rb = self.meta.row_bytes;
        let hd = self.meta.head_dim;
        let total_rows = all_rows.len();
        if total_rows == 0 {
            return Ok(());
        }
        if out_batch.len() < total_rows * hd {
            return Err(Error::InvalidShape(
                "PleTableReader::gather_batch_into output buffer too small".to_owned(),
            ));
        }
        for &row_u32 in all_rows {
            if u64::from(row_u32) >= self.meta.num_rows {
                return Err(Error::InvalidShape(format!(
                    "PLE row index {row_u32} >= table rows {}",
                    self.meta.num_rows
                )));
            }
        }

        let mut raw_all = vec![0u8; total_rows * rb];
        let mut miss_positions: Vec<(u64, usize)> = Vec::new();
        let mut local_hits = 0u64;
        {
            let mut guard = match self.cache.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            for (pos, &row_u32) in all_rows.iter().enumerate() {
                let row = u64::from(row_u32);
                let dst = super::num::sub_mut(&mut raw_all, pos * rb, rb);
                if guard.lookup(row, dst) {
                    local_hits += 1;
                } else {
                    miss_positions.push((row, pos));
                }
            }
        }

        if !miss_positions.is_empty() {
            miss_positions.sort_unstable_by_key(|&(row, _)| row);
            let mut unique_rows: Vec<u64> = Vec::with_capacity(miss_positions.len());
            for &(row, _) in &miss_positions {
                if unique_rows.last().copied() != Some(row) {
                    unique_rows.push(row);
                }
            }
            let n_unique = unique_rows.len();
            let mut unique_raw = vec![0u8; n_unique * rb];
            if n_unique >= 2 && self.supports_parallel_io() {
                let mut errs: Vec<Option<Error>> =
                    std::iter::repeat_with(|| None).take(n_unique).collect();
                flm_common::parallel_scoped::scoped_chunks2_mut(
                    &mut unique_raw,
                    rb,
                    &mut errs,
                    1,
                    |idx, dst_row, err_slot| {
                        if let Some(&row) = unique_rows.get(idx) {
                            let off = self.meta.table_offset + row * (rb as u64);
                            if let Err(err) = self.pread_exact(off, dst_row)
                                && let Some(es) = err_slot.first_mut()
                            {
                                *es = Some(err);
                            }
                        }
                    },
                );
                if let Some(err) = errs.into_iter().flatten().next() {
                    return Err(err);
                }
            } else {
                for (ui, &row) in unique_rows.iter().enumerate() {
                    let off = self.meta.table_offset + row * (rb as u64);
                    self.pread_exact(off, super::num::sub_mut(&mut unique_raw, ui * rb, rb))?;
                }
            }

            {
                let mut guard = match self.cache.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                for (ui, &row) in unique_rows.iter().enumerate() {
                    guard.insert(row, super::num::sub(&unique_raw, ui * rb, rb));
                }
            }

            let mut u_idx = 0usize;
            for &(row, pos) in &miss_positions {
                while unique_rows.get(u_idx).copied() != Some(row) && u_idx + 1 < n_unique {
                    u_idx += 1;
                }
                let src = super::num::sub(&unique_raw, u_idx * rb, rb);
                super::num::sub_mut(&mut raw_all, pos * rb, rb).copy_from_slice(src);
            }

            let n_u64 = n_unique as u64;
            self.misses.fetch_add(n_u64, Ordering::Relaxed);
            self.bytes_pread
                .fetch_add(n_u64 * (rb as u64), Ordering::Relaxed);
        }

        if local_hits > 0 {
            self.hits.fetch_add(local_hits, Ordering::Relaxed);
        }

        let fmt = self.meta.format;
        let scale = self.meta.scale;
        let dec_rows = total_rows.min(out_batch.len().div_euclid(hd));
        let dec_chunk = dec_rows
            .div_ceil(flm_quant::strata::strata_worker_count().max(1))
            .max(16);
        let out_active = super::num::sub_mut(out_batch, 0, dec_rows * hd);
        flm_common::parallel_scoped::scoped_chunks_mut(
            out_active,
            dec_chunk * hd,
            |ci, out_sub| {
                let r0 = ci * dec_chunk;
                for (local_i, dst_row) in out_sub.chunks_exact_mut(hd).enumerate() {
                    let src = super::num::sub(&raw_all, (r0 + local_i) * rb, rb);
                    fmt.decode_row(src, scale, dst_row);
                }
            },
        );
        Ok(())
    }
}
