//! Bounded LRU file-backed hot-reload cache (`ReloadCache`, `md-tmpl::TemplateCache` parity).
//!
//! Tracks `(mtime, len[, dev, ino])` across a root shader file, optional auto-mounted sibling
//! `include/`, and explicit include directories so interactive render loops perform only `stat()`
//! checks on unchanged files, skip recompilation on no-op saves whose 64-bit `source_hash` is
//! unchanged, support embedded `FragmentLibrary`/sibling-kernel fallbacks, and cache compiled +
//! contract-verified [`CompiledTemplate`] instances per exact 128-bit contract token.

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    fs,
    io::ErrorKind as IoErrorKind,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock, PoisonError},
};

use tmpl_core::stamp::{FileStamp, StampStatus};

use super::Hasher128;
use crate::{
    compiled::CompiledTemplate,
    dialect::TargetDialect,
    error::{Error, ErrorKind, Result},
    header::{
        SourceName, classify_source_name, extract_header_type_ref_stems, frontmatter_end_line,
    },
    template::Template,
};

/// Default maximum entry count in [`global_reload_cache`] and [`ReloadCache::default`].
pub const DEFAULT_RELOAD_CACHE_CAPACITY: usize = 64;

/// Snapshot of [`ReloadCache`] hit/miss telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ReloadCacheStats {
    /// Loads satisfied purely via unchanged `(mtime, len[, dev, ino])` stamps (`0` reads, `0` parses).
    pub mtime_hits: u64,
    /// Loads where metadata changed (e.g. no-op save) but `source_hash` matched (`0` re-compiles).
    pub hash_hits: u64,
    /// Loads that read and compiled a new or modified template.
    pub misses: u64,
    /// Least-recently-used entries evicted to honor capacity.
    pub evictions: u64,
    /// Current number of cached entries.
    pub entries: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ContractToken {
    expected_ptr: usize,
    expected_len: usize,
    expected_dialect: TargetDialect,
    expected_includes_digest: u128,
    fallback_digest: u128,
}

fn compute_contract_token(
    expected_source: &'static str,
    expected: &Template,
    fallbacks: &[(&'static str, &'static str)],
) -> ContractToken {
    let mut exp_h = Hasher128::new();
    exp_h.write_u64(expected.raw_includes().len() as u64);
    for (k, v) in expected.raw_includes() {
        exp_h.write_str(k);
        match v {
            Cow::Borrowed(s) => {
                exp_h.write_u8(1);
                exp_h.write_u64(s.as_ptr() as usize as u64);
                exp_h.write_u64(s.len() as u64);
            }
            Cow::Owned(s) => {
                exp_h.write_u8(2);
                exp_h.write_str(s);
            }
        }
    }
    let mut fb_h = Hasher128::new();
    fb_h.write_u64(fallbacks.len() as u64);
    for &(k, v) in fallbacks {
        fb_h.write_str(k);
        fb_h.write_u64(v.as_ptr() as usize as u64);
        fb_h.write_u64(v.len() as u64);
    }
    ContractToken {
        expected_ptr: expected_source.as_ptr() as usize,
        expected_len: expected_source.len(),
        expected_dialect: expected.default_dialect(),
        expected_includes_digest: exp_h.finish(),
        fallback_digest: fb_h.finish(),
    }
}

/// Internal storage supporting both standalone and fallback-dependent disk shaders without `Option`
/// unwraps on the public [`ReloadedShader::compiled`] API.
#[derive(Debug, Clone)]
struct StoredShader {
    template: Arc<Template>,
    compiled: Option<CompiledTemplate>,
    source_hash: u64,
    validated_contracts: Arc<Mutex<BTreeMap<ContractToken, CompiledTemplate>>>,
}

/// Cached file-backed template handle returned by [`ReloadCache::load`].
#[derive(Debug, Clone)]
pub struct ReloadedShader {
    template: Arc<Template>,
    compiled: CompiledTemplate,
    source_hash: u64,
    validated_contracts: Arc<Mutex<BTreeMap<ContractToken, CompiledTemplate>>>,
}

impl ReloadedShader {
    /// Returns the loaded [`Template`] (with disk includes attached and no parameter bindings).
    #[must_use]
    pub fn template(&self) -> &Template {
        &self.template
    }

    /// Returns the pre-compiled [`CompiledTemplate`] IR for zero-reparse specialization.
    #[must_use]
    pub const fn compiled(&self) -> &CompiledTemplate {
        &self.compiled
    }

    /// Returns the deterministic 64-bit content hash covering root and disk includes.
    #[must_use]
    pub const fn source_hash(&self) -> u64 {
        self.source_hash
    }

    /// Validates this reloaded shader against a `'static` compile-time reference `expected`
    /// (with optional embedded `fallback_includes`), memoizing the verified [`CompiledTemplate`]
    /// under a collision-resistant 128-bit contract token.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::DeclarationsMutated`] or any structural validation error on mismatch.
    pub fn validate_against_static<I>(
        &self,
        expected_source: &'static str,
        expected: &Template,
        fallback_includes: I,
    ) -> Result<CompiledTemplate>
    where
        I: IntoIterator<Item = (&'static str, &'static str)>,
    {
        let stored = StoredShader {
            template: Arc::clone(&self.template),
            compiled: Some(self.compiled.clone()),
            source_hash: self.source_hash,
            validated_contracts: Arc::clone(&self.validated_contracts),
        };
        stored.validate_against_static(expected_source, expected, fallback_includes)
    }
}

impl StoredShader {
    fn validate_against_static<I>(
        &self,
        expected_source: &'static str,
        expected: &Template,
        fallback_includes: I,
    ) -> Result<CompiledTemplate>
    where
        I: IntoIterator<Item = (&'static str, &'static str)>,
    {
        let fallbacks: Vec<(&'static str, &'static str)> = fallback_includes.into_iter().collect();
        let token = compute_contract_token(expected_source, expected, &fallbacks);
        let maybe_cached = self
            .validated_contracts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&token)
            .cloned();
        if let Some(cached) = maybe_cached {
            return Ok(cached);
        }

        let has_missing_fallback = fallbacks
            .iter()
            .any(|&(k, _)| !self.template.has_include(k));
        let merged = if has_missing_fallback {
            self.template
                .as_ref()
                .clone()
                .include_all_if_absent(fallbacks)
        } else {
            self.template.as_ref().clone()
        };
        merged.validate_against(expected)?;
        let resolved_compiled = match (&self.compiled, has_missing_fallback) {
            (Some(c), false) => c.clone(),
            _ => CompiledTemplate::compile(&merged)?,
        };
        self.validated_contracts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(token, resolved_compiled.clone());
        Ok(resolved_compiled)
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ReloadKey {
    root: PathBuf,
    include_dirs: Vec<PathBuf>,
    auto_sibling_include: bool,
}

struct CachedEntry {
    root_stamp: FileStamp,
    /// When `auto_sibling_include` is set and no sibling `include/` existed at load time, records
    /// its path so creating `include/` later invalidates immediately.
    absent_sibling_dir: Option<PathBuf>,
    include_stamps: Vec<FileStamp>,
    include_dir_stamps: Vec<FileStamp>,
    shader: StoredShader,
    last_used: u64,
}

struct ReloadInner {
    capacity: usize,
    clock: u64,
    entries: BTreeMap<ReloadKey, CachedEntry>,
    stats: ReloadCacheStats,
}

/// Thread-safe, bounded LRU cache of file-backed [`ReloadedShader`]s (`md-tmpl::TemplateCache`
/// parity).
pub struct ReloadCache {
    inner: Mutex<ReloadInner>,
}

impl core::fmt::Debug for ReloadCache {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let stats = self.stats();
        f.debug_struct("ReloadCache")
            .field("entries", &stats.entries)
            .field("mtime_hits", &stats.mtime_hits)
            .field("hash_hits", &stats.hash_hits)
            .field("misses", &stats.misses)
            .finish()
    }
}

impl Default for ReloadCache {
    fn default() -> Self {
        Self::new(DEFAULT_RELOAD_CACHE_CAPACITY)
    }
}

impl ReloadCache {
    /// Creates a new [`ReloadCache`] retaining at most `capacity` entries (clamped to `>= 1`).
    #[must_use]
    pub const fn new(capacity: usize) -> Self {
        let cap = if capacity == 0 { 1 } else { capacity };
        Self {
            inner: Mutex::new(ReloadInner {
                capacity: cap,
                clock: 0,
                entries: BTreeMap::new(),
                stats: ReloadCacheStats {
                    mtime_hits: 0,
                    hash_hits: 0,
                    misses: 0,
                    evictions: 0,
                    entries: 0,
                },
            }),
        }
    }

    /// Loads `path` (automatically mounting any sibling `include/` directory if present), returning
    /// a cached, pre-compiled [`ReloadedShader`] when neither file metadata nor content changed.
    ///
    /// # Errors
    ///
    /// Returns an [`Error`] if `path` is missing, is not a `.tmpl.*` template, or fails to compile.
    pub fn load(&self, path: impl AsRef<Path>) -> Result<ReloadedShader> {
        let (stored, compiled) = self.load_standalone(path.as_ref(), &[], true)?;
        Ok(ReloadedShader {
            template: stored.template,
            compiled,
            source_hash: stored.source_hash,
            validated_contracts: stored.validated_contracts,
        })
    }

    /// Loads `path` for generated `Params::expand_file_in`, deferring compilation when the root
    /// header references embedded `FragmentLibrary` or sibling-kernel stems not present on disk.
    ///
    /// # Errors
    ///
    /// Returns an [`Error`] if reading, contract validation, or compilation fails.
    pub fn load_for_contract<I>(
        &self,
        path: impl AsRef<Path>,
        expected_source: &'static str,
        expected: &Template,
        fallback_includes: I,
    ) -> Result<CompiledTemplate>
    where
        I: IntoIterator<Item = (&'static str, &'static str)>,
    {
        let stored = self.load_internal(path.as_ref(), &[], true, false)?;
        stored.validate_against_static(expected_source, expected, fallback_includes)
    }

    /// Loads `path` together with explicit `include_dirs`, checking metadata stamps and
    /// `source_hash` across both the root file and all non-symlink templates in `include_dirs`.
    ///
    /// # Errors
    ///
    /// As [`Self::load`].
    pub fn load_with_include_dirs<P: AsRef<Path>>(
        &self,
        path: impl AsRef<Path>,
        include_dirs: &[P],
    ) -> Result<ReloadedShader> {
        let dirs: Vec<PathBuf> = include_dirs
            .iter()
            .map(|p| p.as_ref().to_path_buf())
            .collect();
        let (stored, compiled) = self.load_standalone(path.as_ref(), &dirs, false)?;
        Ok(ReloadedShader {
            template: stored.template,
            compiled,
            source_hash: stored.source_hash,
            validated_contracts: stored.validated_contracts,
        })
    }

    fn load_standalone(
        &self,
        raw: &Path,
        dirs: &[PathBuf],
        auto_sibling: bool,
    ) -> Result<(StoredShader, CompiledTemplate)> {
        let stored = self.load_internal(raw, dirs, auto_sibling, true)?;
        let compiled = match stored.compiled.clone() {
            Some(c) => c,
            None => CompiledTemplate::compile(&stored.template)?,
        };
        Ok((stored, compiled))
    }

    fn load_internal(
        &self,
        raw: &Path,
        explicit_dirs: &[PathBuf],
        auto_sibling_include: bool,
        require_standalone_compile: bool,
    ) -> Result<StoredShader> {
        let canon_root = fs::canonicalize(raw).map_err(|err| {
            Error::new(
                raw.display().to_string(),
                0,
                ErrorKind::Io {
                    message: format!("failed to stat `{}`: {err}", raw.display()),
                },
            )
        })?;
        let root_stamp = stat_path(&canon_root)?;

        let mut dir_paths = Vec::with_capacity(explicit_dirs.len().saturating_add(1));
        let mut absent_sibling_dir = None;
        if auto_sibling_include && let Some(parent) = canon_root.parent() {
            let sib = parent.join("include");
            if sib.is_dir() {
                match fs::canonicalize(&sib) {
                    Ok(c) => dir_paths.push(c),
                    Err(err) => {
                        tracing::trace!(path = %sib.display(), error = %err, "using uncanonicalized sibling include dir");
                        dir_paths.push(sib);
                    }
                }
            } else {
                absent_sibling_dir = Some(sib);
            }
        }
        for d in explicit_dirs {
            let cd = fs::canonicalize(d).map_err(|err| {
                Error::new(
                    d.display().to_string(),
                    0,
                    ErrorKind::Io {
                        message: format!("failed to open include dir `{}`: {err}", d.display()),
                    },
                )
            })?;
            if !dir_paths.contains(&cd) {
                dir_paths.push(cd);
            }
        }

        let key = ReloadKey {
            root: canon_root.clone(),
            include_dirs: if auto_sibling_include {
                Vec::new()
            } else {
                dir_paths.clone()
            },
            auto_sibling_include,
        };

        // Fast path: check cached `(mtime, len[, dev, ino])` stamps without reading any bytes.
        let previous_shader: Option<StoredShader> = {
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            guard.clock = guard.clock.wrapping_add(1);
            let tick = guard.clock;
            if let Some(entry) = guard.entries.get_mut(&key) {
                let sibling_unchanged = match &entry.absent_sibling_dir {
                    Some(abs_dir) => !abs_dir.is_dir(),
                    None => true,
                };
                if entry.root_stamp == root_stamp
                    && entry.root_stamp.modified.is_some()
                    && sibling_unchanged
                    && all_stamps_fresh(&entry.include_dir_stamps)
                    && all_stamps_fresh(&entry.include_stamps)
                    && (!require_standalone_compile || entry.shader.compiled.is_some())
                {
                    entry.last_used = tick;
                    let hit = entry.shader.clone();
                    guard.stats.mtime_hits = guard.stats.mtime_hits.saturating_add(1);
                    drop(guard);
                    return Ok(hit);
                }
                Some(entry.shader.clone())
            } else {
                None
            }
        };

        // Slow/dedup path: read template + include directories from disk.
        let mut tmpl = Template::from_file(&canon_root)?;
        let mut include_dir_stamps = Vec::with_capacity(dir_paths.len());
        let mut include_stamps = Vec::new();
        for dir in &dir_paths {
            tmpl = tmpl.with_include_dir(dir)?;
            let mut visited = BTreeSet::new();
            collect_dir_and_template_stamps(
                dir,
                &mut visited,
                &mut include_dir_stamps,
                &mut include_stamps,
            )?;
        }
        let source_hash = tmpl.source_hash();

        // Content-hash dedup on no-op editor saves: skip IR recompilation and preserve contracts!
        if let Some(prev) = previous_shader
            && source_hash == prev.source_hash
            && tmpl.default_dialect() == prev.template.default_dialect()
            && (!require_standalone_compile || prev.compiled.is_some())
        {
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            guard.clock = guard.clock.wrapping_add(1);
            let tick = guard.clock;
            if let Some(entry) = guard.entries.get_mut(&key)
                && entry.shader.source_hash == source_hash
            {
                entry.root_stamp = root_stamp;
                entry.absent_sibling_dir = absent_sibling_dir;
                entry.include_dir_stamps = include_dir_stamps;
                entry.include_stamps = include_stamps;
                entry.last_used = tick;
            }
            guard.stats.hash_hits = guard.stats.hash_hits.saturating_add(1);
            drop(guard);
            return Ok(prev);
        }

        let needs_external_stem = !require_standalone_compile && {
            let end = frontmatter_end_line(tmpl.raw_source());
            extract_header_type_ref_stems(tmpl.raw_source(), end)
                .iter()
                .any(|stem| !tmpl.has_include(stem))
        };
        let compiled = if needs_external_stem {
            None
        } else {
            Some(CompiledTemplate::compile(&tmpl)?)
        };

        let shader = StoredShader {
            template: Arc::new(tmpl),
            compiled,
            source_hash,
            validated_contracts: Arc::new(Mutex::new(BTreeMap::new())),
        };

        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.entries.len() >= guard.capacity
            && !guard.entries.contains_key(&key)
            && let Some(oldest_key) = guard
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| k.clone())
        {
            guard.entries.remove(&oldest_key);
            guard.stats.evictions = guard.stats.evictions.saturating_add(1);
        }
        guard.clock = guard.clock.wrapping_add(1);
        let tick = guard.clock;
        guard.entries.insert(
            key,
            CachedEntry {
                root_stamp,
                absent_sibling_dir,
                include_stamps,
                include_dir_stamps,
                shader: shader.clone(),
                last_used: tick,
            },
        );
        guard.stats.misses = guard.stats.misses.saturating_add(1);
        guard.stats.entries = guard.entries.len();
        drop(guard);
        Ok(shader)
    }

    /// Removes any cached entry for `path` (canonicalizing when `path` still exists on disk).
    pub fn invalidate(&self, path: impl AsRef<Path>) {
        let raw = path.as_ref();
        let canon = match fs::canonicalize(raw) {
            Ok(c) => Some(c),
            Err(err) => {
                if err.kind() != IoErrorKind::NotFound {
                    tracing::trace!(path = %raw.display(), error = %err, "canonicalize failed during invalidate");
                }
                None
            }
        };
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        guard
            .entries
            .retain(|k, _| k.root != raw && canon.as_ref().is_none_or(|c| k.root != *c));
        guard.stats.entries = guard.entries.len();
    }

    /// Clears all cached entries (preserving cumulative hit/miss counters).
    pub fn clear(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        guard.entries.clear();
        guard.stats.entries = 0;
    }

    /// Returns a snapshot of cache hit/miss/eviction statistics.
    #[must_use]
    pub fn stats(&self) -> ReloadCacheStats {
        let guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let mut s = guard.stats;
        s.entries = guard.entries.len();
        s
    }
}

/// Returns the process-wide bounded [`ReloadCache`] (`DEFAULT_RELOAD_CACHE_CAPACITY` entries).
#[must_use]
pub fn global_reload_cache() -> &'static ReloadCache {
    static GLOBAL: OnceLock<ReloadCache> = OnceLock::new();
    GLOBAL.get_or_init(ReloadCache::default)
}

fn stat_path(path: &Path) -> Result<FileStamp> {
    let stamp = FileStamp::capture(path).map_err(|err| {
        Error::new(
            path.display().to_string(),
            0,
            ErrorKind::Io {
                message: format!("failed to stat `{}`: {err}", path.display()),
            },
        )
    })?;
    if stamp.modified.is_none() {
        tracing::debug!(
            path = %path.display(),
            "filesystem has no mtime; disabling mtime fast-path"
        );
    }
    Ok(stamp)
}

fn all_stamps_fresh(stamps: &[FileStamp]) -> bool {
    stamps.iter().all(|prev| match prev.status() {
        StampStatus::Fresh => true,
        StampStatus::Stale => false,
        StampStatus::Error(err) => {
            tracing::trace!(
                path = %prev.path.display(),
                error = %err,
                "cached stamp invalidated"
            );
            false
        }
    })
}

fn collect_dir_and_template_stamps(
    dir: &Path,
    visited: &mut BTreeSet<PathBuf>,
    dir_stamps: &mut Vec<FileStamp>,
    file_stamps: &mut Vec<FileStamp>,
) -> Result<()> {
    let canon = fs::canonicalize(dir).map_err(|err| {
        Error::new(
            dir.display().to_string(),
            0,
            ErrorKind::Io {
                message: format!("failed to open `{}`: {err}", dir.display()),
            },
        )
    })?;
    if !visited.insert(canon.clone()) {
        return Ok(());
    }
    dir_stamps.push(stat_path(&canon)?);
    let read_dir = fs::read_dir(&canon).map_err(|err| {
        Error::new(
            canon.display().to_string(),
            0,
            ErrorKind::Io {
                message: format!("failed to list `{}`: {err}", canon.display()),
            },
        )
    })?;
    let mut children = Vec::new();
    for entry_res in read_dir {
        let entry = entry_res.map_err(|err| {
            Error::new(
                canon.display().to_string(),
                0,
                ErrorKind::Io {
                    message: format!("failed reading entry in `{}`: {err}", canon.display()),
                },
            )
        })?;
        let ft = entry.file_type().map_err(|err| {
            Error::new(
                entry.path().display().to_string(),
                0,
                ErrorKind::Io {
                    message: format!("failed inspecting `{}`: {err}", entry.path().display()),
                },
            )
        })?;
        // Skip symlinks identically to `Template::with_include_dir`.
        if ft.is_symlink() {
            continue;
        }
        children.push((entry.path(), ft.is_dir()));
    }
    children.sort_by(|(a, _), (b, _)| a.cmp(b));
    for (child, is_dir) in children {
        if is_dir {
            collect_dir_and_template_stamps(&child, visited, dir_stamps, file_stamps)?;
        } else if let Some(fname) = child.file_name().and_then(|s| s.to_str())
            && matches!(classify_source_name(fname), SourceName::Template(_))
        {
            file_stamps.push(stat_path(&child)?);
        }
    }
    Ok(())
}
