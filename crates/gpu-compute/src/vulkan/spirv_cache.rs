//! Persistent on-disk cache of WGSL → SPIR-V compilations (Naga output + reflected layout).
//!
//! Precompiled build-time SPIR-V can only cover the specializations known at build time, but
//! many kernels are specialized from *device* capabilities (subgroup support and size, workgroup
//! size). Those are compiled with Naga at runtime; this cache makes that a one-time cost per
//! device and build on every platform (desktop, Android, iOS) instead of a cost on every launch.
//!
//! Entries are keyed by a BLAKE3 hash of the exact WGSL source, the entry point and the cache
//! format/crate version, so a cached binary is only ever reused for byte-identical input. Files
//! live next to the Vulkan pipeline cache (`<cache>/gpu-compute/spirv/<key>.bin`), are written
//! atomically (temp file + rename) and are validated on load; any mismatch or corruption is
//! treated as a miss and recompiled.

use std::{
    path::{Path, PathBuf},
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};

use crate::reflect::ShaderLayout;

/// Type alias for [`crate::reflect::ReflectionError`] returned by WGSL → SPIR-V compilation (`L169.D.1`).
pub type ReflectError = crate::reflect::ReflectionError;

/// A build-time-compiled SPIR-V module indexed by the BLAKE3 digest of its expanded WGSL source
/// and optional compute entry point.
///
/// Embed a slice sorted ascending by [`Self::blake3_digest`] and register it process-wide via
/// [`register_prebaked_spirv`] or per-context via
/// `ContextBuilder::prebaked_spirv`. Lookups perform a zero-allocation `O(log N)` binary search
/// before consulting the on-disk SPIR-V cache or invoking Naga.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrebakedSpirvEntry {
    /// BLAKE3 digest computed by [`prebaked_spirv_digest`].
    pub blake3_digest: [u8; 32],
    /// Compiled SPIR-V 1.3 words beginning with magic `0x0723_0203`.
    pub spirv_words: &'static [u32],
    /// Optional serialized JSON representation of [`ShaderLayout`].
    ///
    /// When `Some`, hits skip both disk caching and Naga reflection entirely. When `None`,
    /// callers requesting words + layout fall back to cached WGSL layout reflection while still
    /// reusing `spirv_words` verbatim without running Naga's SPIR-V backend.
    pub layout_json: Option<&'static str>,
}

impl PrebakedSpirvEntry {
    /// Constructs a new [`PrebakedSpirvEntry`] record.
    #[must_use]
    pub const fn new(
        blake3_digest: [u8; 32],
        spirv_words: &'static [u32],
        layout_json: Option<&'static str>,
    ) -> Self {
        Self {
            blake3_digest,
            spirv_words,
            layout_json,
        }
    }
}

static PREBAKED_TABLES: Mutex<Vec<&'static [PrebakedSpirvEntry]>> = Mutex::new(Vec::new());

/// Computes the canonical BLAKE3 digest keying a [`PrebakedSpirvEntry`] for `(source, entry_point)`.
///
/// Prefixing `entry_point` with a presence tag (`0u8` for `None`, `1u8` for `Some(name)`) and
/// explicit byte lengths guarantees `None` and `Some("")` never collide.
#[must_use]
pub fn prebaked_spirv_digest(source: &str, entry_point: Option<&str>) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    match entry_point {
        None => {
            hasher.update(&[0u8]);
        }
        Some(name) => {
            hasher.update(&[1u8]);
            hasher.update(&(name.len() as u64).to_le_bytes());
            hasher.update(name.as_bytes());
        }
    }
    hasher.update(&(source.len() as u64).to_le_bytes());
    hasher.update(source.as_bytes());
    *hasher.finalize().as_bytes()
}

/// Returns `true` when `table` is sorted in non-decreasing `blake3_digest` order, as required by
/// [`lookup_prebaked_spirv_in`].
#[must_use]
pub fn is_prebaked_table_sorted(table: &[PrebakedSpirvEntry]) -> bool {
    table
        .windows(2)
        .all(|pair| match (pair.first(), pair.get(1)) {
            (Some(a), Some(b)) => a.blake3_digest <= b.blake3_digest,
            _ => true,
        })
}

/// Zero-allocation `O(log N)` binary search over a sorted [`PrebakedSpirvEntry`] slice.
///
/// Returns `None` if no matching entry exists or if the matched entry does not start with the
/// SPIR-V magic word (`0x0723_0203`).
#[must_use]
pub fn lookup_prebaked_spirv_in(
    table: &'static [PrebakedSpirvEntry],
    digest: &[u8; 32],
) -> Option<&'static PrebakedSpirvEntry> {
    let Ok(idx) = table.binary_search_by_key(digest, |entry| entry.blake3_digest) else {
        return None;
    };
    let entry = table.get(idx)?;
    (entry.spirv_words.first() == Some(&SPIRV_MAGIC_WORD)).then_some(entry)
}

/// Registers a statically sorted [`PrebakedSpirvEntry`] table in the process-wide lookup list.
///
/// Duplicate registrations of the exact same `(ptr, len)` slice are ignored. Returns `false`
/// (and logs a warning without registering) if `table` is not sorted ascending by `blake3_digest`.
pub fn register_prebaked_spirv(table: &'static [PrebakedSpirvEntry]) -> bool {
    if table.is_empty() {
        return true;
    }
    if !is_prebaked_table_sorted(table) {
        tracing::warn!(
            entries = table.len(),
            "ignoring unsorted prebaked SPIR-V table registration; sort entries by blake3_digest ascending"
        );
        return false;
    }
    let mut tables = PREBAKED_TABLES
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let already_present = tables.iter().any(|existing| {
        existing.len() == table.len() && core::ptr::eq(existing.as_ptr(), table.as_ptr())
    });
    if !already_present {
        tables.push(table);
    }
    true
}

/// Clears all tables registered via [`register_prebaked_spirv`] (primarily for test isolation).
pub fn clear_prebaked_spirv_registry() {
    PREBAKED_TABLES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clear();
}

/// Looks up `(source, entry_point)` across caller-supplied `extra_tables` first, then the global
/// tables registered via [`register_prebaked_spirv`].
#[must_use]
pub fn lookup_prebaked_spirv_with_tables(
    extra_tables: &[&'static [PrebakedSpirvEntry]],
    source: &str,
    entry_point: Option<&str>,
) -> Option<&'static PrebakedSpirvEntry> {
    let digest = prebaked_spirv_digest(source, entry_point);
    for table in extra_tables {
        if let Some(entry) = lookup_prebaked_spirv_in(table, &digest) {
            return Some(entry);
        }
    }
    let tables = PREBAKED_TABLES
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let found = tables
        .iter()
        .find_map(|table| lookup_prebaked_spirv_in(table, &digest));
    drop(tables);
    found
}

/// Looks up the static SPIR-V words for `(source, entry_point)` in the process-wide prebaked
/// registry with zero heap allocation.
#[must_use]
pub fn lookup_prebaked_spirv(source: &str, entry_point: Option<&str>) -> Option<&'static [u32]> {
    lookup_prebaked_spirv_with_tables(&[], source, entry_point).map(|entry| entry.spirv_words)
}

/// Decodes a [`PrebakedSpirvEntry`] hit into owned `(words, layout)`.
fn materialize_prebaked_entry(
    entry: &PrebakedSpirvEntry,
    source: &str,
    entry_point: Option<&str>,
) -> Option<(Vec<u32>, ShaderLayout)> {
    let normalize = |raw: &[u32]| -> Option<Vec<u32>> {
        let mut owned = raw.to_vec();
        match crate::spirv_sanitize::strip_workgroup_array_strides(&mut owned) {
            Ok(changes) => {
                if changes > 0 {
                    tracing::trace!(
                        changes,
                        "stripped SPIR-V workgroup layout decorations from prebaked entry"
                    );
                }
                Some(owned)
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "invalid prebaked SPIR-V entry during workgroup layout normalization; recompiling"
                );
                None
            }
        }
    };
    if let Some(json) = entry.layout_json {
        match serde_json::from_str::<ShaderLayout>(json) {
            Ok(layout) => return normalize(entry.spirv_words).map(|words| (words, layout)),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "invalid layout JSON in prebaked SPIR-V entry; falling back to WGSL layout reflection"
                );
            }
        }
    }
    match crate::reflect::reflect_wgsl_layout_cached(source, entry_point, false) {
        Ok(layout) => normalize(entry.spirv_words).map(|words| (words, layout)),
        Err(err) => {
            tracing::debug!(
                error = %err,
                "failed to reflect WGSL layout for prebaked SPIR-V entry"
            );
            None
        }
    }
}

/// Compiles `source` (with `entry_point`) from WGSL to SPIR-V words and reflected layout
/// using the persistent on-disk BLAKE3-keyed SPIR-V cache (`L169.D.1`).
///
/// If `entry_point` is empty, the default entry point discovery (`None`) is used.
///
/// # Errors
///
/// Returns [`ReflectError`] if WGSL parsing, validation, or SPIR-V emission fails.
pub fn compile_wgsl_to_spirv_cached(
    source: &str,
    entry_point: &str,
) -> Result<(Vec<u32>, ShaderLayout), ReflectError> {
    let ep = (!entry_point.trim().is_empty()).then_some(entry_point);
    compile_cached(source, ep, || {
        let (mut words, layout) = crate::reflect::compile_wgsl_to_spirv(source, ep)?;
        let changes = crate::spirv_sanitize::strip_workgroup_array_strides(&mut words)
            .map_err(|err| ReflectError::ShaderCompilation(err.to_string()))?;
        if changes > 0 {
            tracing::trace!(
                changes,
                "stripped SPIR-V workgroup layout decorations during cached WGSL compile"
            );
        }
        Ok((words, layout))
    })
}

/// Compiles `source` (with `entry_point`) from WGSL to 32-bit SPIR-V words using the
/// persistent on-disk BLAKE3-keyed SPIR-V cache (`L169.D.1`).
///
/// Checks registered prebaked SPIR-V tables before touching disk or invoking Naga.
///
/// # Errors
///
/// Returns [`ReflectError`] if WGSL parsing, validation, or SPIR-V emission fails.
pub fn compile_wgsl_to_spirv_words_cached(
    source: &str,
    entry_point: &str,
) -> Result<Vec<u32>, ReflectError> {
    let ep = (!entry_point.trim().is_empty()).then_some(entry_point);
    if let Some(words) = lookup_prebaked_spirv(source, ep) {
        let mut owned = words.to_vec();
        let changes = crate::spirv_sanitize::strip_workgroup_array_strides(&mut owned)
            .map_err(|err| ReflectError::ShaderCompilation(err.to_string()))?;
        if changes > 0 {
            tracing::trace!(
                changes,
                "stripped SPIR-V workgroup layout decorations from prebaked SPIR-V words"
            );
        }
        HITS.fetch_add(1, Ordering::Relaxed);
        return Ok(owned);
    }
    compile_wgsl_to_spirv_cached(source, entry_point).map(|(words, _layout)| words)
}

/// Bumped whenever the on-disk format, the Naga SPIR-V emission options, or the cache-key domain
/// changes. Version 4 normalizes `Workgroup`/`Private`/`Function` layout decorations
/// (`VUID-StandaloneSpirv-None-10684`, `L192.B`).
const SPIRV_CACHE_FORMAT_VERSION: u32 = 4;
const MAGIC: [u8; 8] = *b"GPU_SPVC";
const SPIRV_MAGIC_WORD: u32 = 0x0723_0203;
const DIR_SPIRV: &str = "spirv";
const ENV_DISABLE: &str = "GPU_COMPUTE_DISABLE_SPIRV_CACHE";
const HEADER_BYTES: usize = 8 + 4 + 4 + 4 + 32;
const U32_BYTES: usize = 4;

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static DIR_OVERRIDE: Mutex<Option<PathBuf>> = Mutex::new(None);

/// `(hits, misses)` of the persistent SPIR-V cache since process start (or last reset).
#[must_use]
pub fn spirv_cache_stats() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Resets the `(hits, misses)` counters of the persistent SPIR-V cache to `(0, 0)`.
pub fn reset_spirv_cache_stats() {
    HITS.store(0, Ordering::Relaxed);
    MISSES.store(0, Ordering::Relaxed);
}

/// Override the cache directory (tests, sandboxed apps). `None` restores the default.
pub fn set_spirv_cache_dir(dir: Option<PathBuf>) {
    *DIR_OVERRIDE.lock().unwrap_or_else(PoisonError::into_inner) = dir;
}

pub(crate) fn dir_override() -> Option<PathBuf> {
    DIR_OVERRIDE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

pub(crate) fn is_enabled() -> bool {
    !std::env::var(ENV_DISABLE).is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// Returns the active persistent SPIR-V cache directory inside an optional per-context `cache_dir`.
#[must_use]
pub fn cache_dir_for_context(context_cache_dir: Option<&Path>) -> PathBuf {
    if let Some(ctx_dir) = context_cache_dir {
        return ctx_dir.join(DIR_SPIRV);
    }
    cache_dir()
}

/// Returns the active persistent SPIR-V cache directory.
#[must_use]
pub fn cache_dir() -> PathBuf {
    if let Some(dir) = dir_override() {
        return dir;
    }
    crate::cache_fs::resolve_cache_dir().join(DIR_SPIRV)
}

fn cache_key(source: &str, entry_point: Option<&str>) -> blake3::Hash {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&SPIRV_CACHE_FORMAT_VERSION.to_le_bytes());
    hasher.update(env!("CARGO_PKG_VERSION").as_bytes());
    match entry_point {
        None => {
            hasher.update(&[0u8]);
        }
        Some(name) => {
            hasher.update(&[1u8]);
            hasher.update(&(name.len() as u64).to_le_bytes());
            hasher.update(name.as_bytes());
        }
    }
    hasher.update(&(source.len() as u64).to_le_bytes());
    hasher.update(source.as_bytes());
    hasher.finalize()
}

/// File layout: `MAGIC | version u32 | layout_len u32 | words_len u32 | blake3(payload) | payload`
/// where `payload = layout_json | spirv words (LE)`.
fn encode(words: &[u32], layout: &ShaderLayout) -> Option<Vec<u8>> {
    let layout_json = match serde_json::to_vec(layout) {
        Ok(v) => v,
        Err(err) => {
            tracing::trace!(?err, "failed to serialize shader layout");
            return None;
        }
    };
    let mut payload = layout_json.clone();
    for w in words {
        payload.extend_from_slice(&w.to_le_bytes());
    }
    let mut out = Vec::with_capacity(HEADER_BYTES + payload.len());
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&SPIRV_CACHE_FORMAT_VERSION.to_le_bytes());
    let layout_len_u32 = match u32::try_from(layout_json.len()) {
        Ok(n) => n,
        Err(err) => {
            tracing::trace!(?err, "layout json length exceeds u32 max");
            return None;
        }
    };
    let words_len_u32 = match u32::try_from(words.len()) {
        Ok(n) => n,
        Err(err) => {
            tracing::trace!(?err, "words length exceeds u32 max");
            return None;
        }
    };
    out.extend_from_slice(&layout_len_u32.to_le_bytes());
    out.extend_from_slice(&words_len_u32.to_le_bytes());
    out.extend_from_slice(blake3::hash(&payload).as_bytes());
    out.extend_from_slice(&payload);
    Some(out)
}

fn read_u32(bytes: &[u8], at: usize) -> Option<u32> {
    let slice = bytes.get(at..at.checked_add(U32_BYTES)?)?;
    let chunk: [u8; U32_BYTES] = match slice.try_into() {
        Ok(arr) => arr,
        Err(err) => {
            tracing::trace!(?err, "failed to convert slice to u32 chunk");
            return None;
        }
    };
    Some(u32::from_le_bytes(chunk))
}

fn decode(bytes: &[u8]) -> Option<(Vec<u32>, ShaderLayout)> {
    if bytes.get(..MAGIC.len())? != MAGIC || read_u32(bytes, 8)? != SPIRV_CACHE_FORMAT_VERSION {
        return None;
    }
    let layout_len = match usize::try_from(read_u32(bytes, 12)?) {
        Ok(l) => l,
        Err(err) => {
            tracing::trace!(?err, "invalid layout length");
            return None;
        }
    };
    let words_len = match usize::try_from(read_u32(bytes, 16)?) {
        Ok(w) => w,
        Err(err) => {
            tracing::trace!(?err, "invalid words length");
            return None;
        }
    };
    let hash = bytes.get(20..HEADER_BYTES)?;
    let payload = bytes.get(HEADER_BYTES..)?;
    if payload.len() != layout_len.checked_add(words_len.checked_mul(U32_BYTES)?)?
        || blake3::hash(payload).as_bytes().as_slice() != hash
    {
        return None;
    }
    let (layout_json, word_bytes) = payload.split_at(layout_len);
    let layout: ShaderLayout = match serde_json::from_slice(layout_json) {
        Ok(l) => l,
        Err(err) => {
            tracing::trace!(?err, "failed to deserialize shader layout from cache");
            return None;
        }
    };
    let (word_chunks, remainder) = word_bytes.as_chunks::<U32_BYTES>();
    if !remainder.is_empty() {
        return None;
    }
    let mut words = Vec::with_capacity(words_len);
    for &chunk in word_chunks {
        words.push(u32::from_le_bytes(chunk));
    }
    (words.first() == Some(&SPIRV_MAGIC_WORD)).then_some((words, layout))
}

fn entry_path(dir: &Path, key: &blake3::Hash) -> PathBuf {
    dir.join(format!("{}.bin", key.to_hex()))
}

/// Compile WGSL to SPIR-V through prebaked tables and the persistent cache in the default directory.
///
/// # Errors
///
/// Returns `E` if all caches miss and `compile` fails.
pub fn compile_cached<E>(
    source: &str,
    entry_point: Option<&str>,
    compile: impl FnOnce() -> Result<(Vec<u32>, ShaderLayout), E>,
) -> Result<(Vec<u32>, ShaderLayout), E> {
    compile_cached_with_prebaked(&[], None, source, entry_point, compile)
}

/// [`compile_cached`] against an explicit cache directory and optional prebaked SPIR-V tables.
///
/// Lookup order:
/// 1. `prebaked_tables` (followed by globally registered tables via [`register_prebaked_spirv`]).
/// 2. Persistent on-disk SPIR-V cache in `dir` (when `GPU_COMPUTE_DISABLE_SPIRV_CACHE` is unset).
/// 3. Caller-supplied `compile` closure (storing the result atomically on disk).
///
/// # Errors
///
/// Returns `E` if all caches miss and `compile` fails.
pub fn compile_cached_with_prebaked<E>(
    prebaked_tables: &[&'static [PrebakedSpirvEntry]],
    dir_override: Option<&Path>,
    source: &str,
    entry_point: Option<&str>,
    compile: impl FnOnce() -> Result<(Vec<u32>, ShaderLayout), E>,
) -> Result<(Vec<u32>, ShaderLayout), E> {
    if let Some(entry) = lookup_prebaked_spirv_with_tables(prebaked_tables, source, entry_point)
        && let Some(hit) = materialize_prebaked_entry(entry, source, entry_point)
    {
        HITS.fetch_add(1, Ordering::Relaxed);
        return Ok(hit);
    }
    if dir_override.is_none() && !is_enabled() {
        return compile();
    }
    let resolved_dir;
    let dir = if let Some(path) = dir_override {
        path
    } else {
        resolved_dir = cache_dir();
        &resolved_dir
    };
    let key = cache_key(source, entry_point);
    if let Some(hit) = load_by_key(dir, &key) {
        return Ok(hit);
    }
    let (words, layout) = compile()?;
    store_by_key(dir, &key, &words, &layout);
    Ok((words, layout))
}

/// [`compile_cached`] against an explicit cache directory.
///
/// # Errors
///
/// Returns `E` if the cache misses and `compile` fails.
pub fn compile_cached_in<E>(
    dir: &Path,
    source: &str,
    entry_point: Option<&str>,
    compile: impl FnOnce() -> Result<(Vec<u32>, ShaderLayout), E>,
) -> Result<(Vec<u32>, ShaderLayout), E> {
    compile_cached_with_prebaked(&[], Some(dir), source, entry_point, compile)
}

/// Load a cached compilation addressed by a precomputed `key` from `dir`.
fn load_by_key(dir: &Path, key: &blake3::Hash) -> Option<(Vec<u32>, ShaderLayout)> {
    let path = entry_path(dir, key);
    let hit = match std::fs::read(&path) {
        Ok(bytes) => decode(&bytes),
        Err(err) => {
            tracing::trace!(?err, path = %path.display(), "spirv cache miss or unreadable");
            None
        }
    };
    if hit.is_some() {
        HITS.fetch_add(1, Ordering::Relaxed);
    } else {
        MISSES.fetch_add(1, Ordering::Relaxed);
    }
    hit
}

/// Store a compilation in `dir` addressed by a precomputed `key`; failures are logged and
/// ignored because the cache is a pure optimization.
fn store_by_key(dir: &Path, key: &blake3::Hash, words: &[u32], layout: &ShaderLayout) {
    let Some(bytes) = encode(words, layout) else {
        return;
    };
    let path = entry_path(dir, key);
    if let Err(err) = crate::cache_fs::atomic_write_file(&path, &bytes, false) {
        tracing::debug!(
            error = %err,
            path = %path.display(),
            "failed to persist SPIR-V cache entry"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TINY_WGSL: &str = include_str!("../../tests/shaders/spirv_cache_tiny.tmpl.wgsl");

    fn sample_layout() -> ShaderLayout {
        ShaderLayout {
            bindings: Vec::new(),
            push_constants: None,
            workgroup_size: [64, 1, 1],
            entry_point: "main".to_owned(),
        }
    }

    fn sample_words() -> Vec<u32> {
        vec![SPIRV_MAGIC_WORD, 0x0001_0300, 7, 8, 9]
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "gpu_compute_spirv_cache_{tag}_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ignored = std::fs::remove_dir_all(&dir);
        dir
    }

    fn real_compile() -> Result<(Vec<u32>, ShaderLayout), crate::reflect::ReflectionError> {
        crate::reflect::compile_wgsl_to_spirv(TINY_WGSL, Some("main"))
    }

    #[test]
    fn encode_decode_roundtrip_and_corruption_detection() {
        let bytes = encode(&sample_words(), &sample_layout()).expect("encode");
        let (w, l) = decode(&bytes).expect("decode");
        assert_eq!(w, sample_words());
        assert_eq!(l, sample_layout());

        let mut flipped_payload = bytes.clone();
        if let Some(last) = flipped_payload.last_mut() {
            *last ^= 0xFF;
        }
        assert!(
            decode(&flipped_payload).is_none(),
            "payload hash must catch bit flips"
        );

        let mut bad_magic = bytes.clone();
        if let Some(first) = bad_magic.first_mut() {
            *first ^= 0xFF;
        }
        assert!(
            decode(&bad_magic).is_none(),
            "foreign files must be rejected"
        );

        let mut bad_version = bytes.clone();
        if let Some(b) = bad_version.get_mut(8) {
            *b = b.wrapping_add(1);
        }
        assert!(
            decode(&bad_version).is_none(),
            "other format versions must be rejected"
        );

        assert!(
            decode(&bytes[..HEADER_BYTES - 1]).is_none(),
            "truncated header"
        );
        assert!(
            decode(&bytes[..bytes.len() - 1]).is_none(),
            "truncated payload"
        );
        assert!(decode(&[]).is_none());
    }

    #[test]
    fn non_spirv_words_are_rejected() {
        let bytes = encode(&[0xDEAD_BEEF, 1, 2], &sample_layout()).expect("encode");
        assert!(
            decode(&bytes).is_none(),
            "cached words must start with the SPIR-V magic"
        );
    }

    #[test]
    fn keys_distinguish_source_and_entry_point() {
        assert_ne!(cache_key("a", Some("main")), cache_key("b", Some("main")));
        assert_ne!(cache_key("a", Some("main")), cache_key("a", Some("other")));
        assert_ne!(cache_key("a", None), cache_key("a", Some("main")));
        assert_ne!(cache_key("a", None), cache_key("a", Some("")));
        assert_ne!(
            prebaked_spirv_digest("a", None),
            prebaked_spirv_digest("a", Some(""))
        );
        assert_eq!(cache_key("a", None), cache_key("a", None));
        // Length prefix + tag prevents (entry, source) concatenation collisions.
        assert_ne!(cache_key("bc", Some("a")), cache_key("c", Some("ab")));
    }

    #[test]
    fn prebaked_table_lookup_skips_naga_and_disk_cache() {
        const VALID_WORDS: &[u32] = &[SPIRV_MAGIC_WORD, 0x0001_0300, 1, 2, 3];
        const BAD_MAGIC_WORDS: &[u32] = &[0xDEAD_BEEF, 1, 2];
        let src_hit = "prebaked_shader_alpha";
        let src_bad = "prebaked_shader_bad_magic";
        let layout_json = serde_json::to_string(&sample_layout()).expect("serialize layout");
        let layout_static: &'static str = Box::leak(layout_json.into_boxed_str());

        let mut entries = vec![
            PrebakedSpirvEntry::new(
                prebaked_spirv_digest(src_hit, Some("main")),
                VALID_WORDS,
                Some(layout_static),
            ),
            PrebakedSpirvEntry::new(
                prebaked_spirv_digest(src_bad, Some("main")),
                BAD_MAGIC_WORDS,
                Some(layout_static),
            ),
        ];
        entries.sort_by_key(|e| e.blake3_digest);
        let table: &'static [PrebakedSpirvEntry] = Box::leak(entries.into_boxed_slice());

        // Valid entry hits via zero-alloc O(log N) binary search and never touches compiler or disk.
        let dir = temp_dir("prebaked_hit");
        let mut compiles = 0usize;
        let (words, layout) = compile_cached_with_prebaked(
            &[table],
            Some(&dir),
            src_hit,
            Some("main"),
            || -> Result<_, ()> {
                compiles += 1;
                Ok((vec![SPIRV_MAGIC_WORD, 99], sample_layout()))
            },
        )
        .expect("prebaked hit");
        assert_eq!(compiles, 0, "prebaked hit must skip compiler completely");
        assert_eq!(words, VALID_WORDS);
        assert_eq!(layout, sample_layout());
        assert!(
            !dir.exists(),
            "prebaked hit must not write a duplicate cache file to disk"
        );

        // Corrupt / non-SPIR-V magic word must be rejected during binary lookup.
        let bad_digest = prebaked_spirv_digest(src_bad, Some("main"));
        assert!(lookup_prebaked_spirv_in(table, &bad_digest).is_none());

        // Entry-point mismatch must miss (`None` != `Some("")` != `Some("main")`).
        assert!(lookup_prebaked_spirv_in(table, &prebaked_spirv_digest(src_hit, None)).is_none());
        assert!(
            lookup_prebaked_spirv_in(table, &prebaked_spirv_digest(src_hit, Some(""))).is_none()
        );
    }

    #[test]
    fn register_prebaked_spirv_rejects_unsorted_table() {
        const WORDS: &[u32] = &[SPIRV_MAGIC_WORD, 1];
        static UNSORTED: [PrebakedSpirvEntry; 2] = [
            PrebakedSpirvEntry::new([0xFF; 32], WORDS, None),
            PrebakedSpirvEntry::new([0x01; 32], WORDS, None),
        ];
        assert!(!is_prebaked_table_sorted(&UNSORTED));
        assert!(!register_prebaked_spirv(&UNSORTED));
    }

    #[test]
    fn first_compile_persists_and_second_is_served_from_disk() {
        let dir = temp_dir("roundtrip");
        let mut compiles = 0;
        let first = compile_cached_in(&dir, TINY_WGSL, Some("main"), || {
            compiles += 1;
            real_compile()
        })
        .expect("first compile");
        assert_eq!(compiles, 1);
        assert!(entry_path(&dir, &cache_key(TINY_WGSL, Some("main"))).is_file());

        let second = compile_cached_in(&dir, TINY_WGSL, Some("main"), || {
            compiles += 1;
            real_compile()
        })
        .expect("second compile");
        assert_eq!(compiles, 1, "warm cache must not invoke the compiler");
        assert_eq!(first, second, "cached SPIR-V and layout must be identical");
        assert_eq!(second.1.workgroup_size, [64, 1, 1]);
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn different_source_or_entry_point_is_a_miss() {
        let dir = temp_dir("miss");
        let mut compiles = 0;
        let mut run = |src: &str, ep: Option<&str>| {
            compile_cached_in(&dir, src, ep, || {
                compiles += 1;
                Ok::<_, ()>((sample_words(), sample_layout()))
            })
            .expect("compile")
        };
        run("shader a", Some("main"));
        run("shader b", Some("main"));
        run("shader a", Some("other"));
        run("shader a", Some("main"));
        assert_eq!(
            compiles, 3,
            "only the exact (source, entry point) pair may hit"
        );
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn corrupted_entry_is_recompiled_and_repaired() {
        let dir = temp_dir("corrupt");
        let mut compiles = 0;
        compile_cached_in(&dir, TINY_WGSL, Some("main"), || {
            compiles += 1;
            real_compile()
        })
        .expect("seed");
        let path = entry_path(&dir, &cache_key(TINY_WGSL, Some("main")));
        let mut bytes = std::fs::read(&path).expect("read entry");
        let mid = bytes.len().div_euclid(2);
        if let Some(b) = bytes.get_mut(mid) {
            *b ^= 0x55;
        }
        std::fs::write(&path, &bytes).expect("corrupt entry");

        let repaired = compile_cached_in(&dir, TINY_WGSL, Some("main"), || {
            compiles += 1;
            real_compile()
        })
        .expect("recompile");
        assert_eq!(compiles, 2, "a corrupted entry must be treated as a miss");
        let reread = decode(&std::fs::read(&path).expect("reread")).expect("entry repaired");
        assert_eq!(reread, repaired);
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn compile_errors_propagate_and_are_not_cached() {
        let dir = temp_dir("error");
        let res = compile_cached_in(&dir, "not wgsl", Some("main"), || {
            crate::reflect::compile_wgsl_to_spirv("not wgsl", Some("main"))
        });
        match res {
            Ok(_) => panic!("invalid WGSL must fail compilation"),
            Err(err) => assert_ne!(err.to_string(), ""),
        }
        assert!(!entry_path(&dir, &cache_key("not wgsl", Some("main"))).exists());
        let _ignored = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unwritable_cache_dir_degrades_to_plain_compile() {
        let dir = temp_dir("unwritable");
        std::fs::write(&dir, b"a file, not a directory").expect("create blocking file");
        let mut compiles = 0;
        for _ in 0..2 {
            compile_cached_in(&dir, TINY_WGSL, Some("main"), || {
                compiles += 1;
                real_compile()
            })
            .expect("compile must still succeed");
        }
        assert_eq!(
            compiles, 2,
            "nothing can be cached, but compilation must keep working"
        );
        std::fs::remove_file(&dir).expect("cleanup");
    }
}
