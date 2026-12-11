//! Runtime template-expansion memoization ([`ExpansionCache`]) and two-tier compiled shader
//! binary caching ([`CompiledShaderCache`]).
//!
//! Covers both runtime stages without external crate dependencies and with full
//! `wasm32-unknown-unknown` compatibility:
//!
//! 1. **Expanded-source caching ([`ExpansionCache`], [`CachedShader`])**: deduplicates repeated
//!    [`Template::expand_for`] calls into `O(1)` `Arc<str>` refcount clones with bounded LRU
//!    eviction, keeping binaries compact under [`crate::build_support::PrecompiledPointsMode::Lazy`].
//! 2. **Compiled-artifact caching ([`CompiledShaderCache`], [`CompiledShaderKey`])**: caches
//!    downstream compiled shader binaries (SPIR-V words, `.metallib` blobs, DXIL, or driver
//!    pipeline archives) across a bounded in-memory LRU tier and an optional atomic,
//!    128-bit-checksummed on-disk directory keyed by normalized source content, dialect, stage,
//!    entry point, specialization `overrides:`, WESL feature flags, and compiler version tag.

mod compiled;
#[cfg(not(target_arch = "wasm32"))]
mod reload;

use std::{
    borrow::Cow,
    collections::BTreeMap,
    sync::{Arc, Mutex, OnceLock, PoisonError},
};

pub use compiled::{
    CompiledCacheConfig, CompiledCacheStats, CompiledShaderCache, CompiledShaderKey,
    DEFAULT_COMPILED_DISK_BYTES, DEFAULT_COMPILED_MEMORY_BYTES, DEFAULT_COMPILED_MEMORY_ENTRIES,
};
#[cfg(not(target_arch = "wasm32"))]
pub use reload::{
    DEFAULT_RELOAD_CACHE_CAPACITY, ReloadCache, ReloadCacheStats, ReloadedShader,
    global_reload_cache,
};

use crate::{
    comment::CommentState,
    dialect::{ExpandedShader, TargetDialect},
    error::Result,
    features::{DeviceFeatures, detect_required_features},
    key::TemplateKey,
    param::ScalarValue,
    reflect::ShaderStage,
    template::Template,
};

/// Default maximum entry count in [`global_expansion_cache`] and [`ExpansionCache::default`].
pub const DEFAULT_EXPANSION_CACHE_CAPACITY: usize = 256;

pub(super) use tmpl_core::hash::Hasher128;

/// Computes a collision-resistant 128-bit normalized fingerprint of an expanded shader source.
///
/// Computes a deterministic, dialect-aware 128-bit normalized fingerprint of `source`.
///
/// - For [`TargetDialect::Vulkan`], [`TargetDialect::WebGpu`], and [`TargetDialect::Wesl`]:
///   strips `//` line comments and WGSL nested `/* ... */` block comments, collapses runs of
///   horizontal whitespace, drops blank lines, and normalizes CRLF to LF.
/// - For [`TargetDialect::Msl`] and [`TargetDialect::Glsl`]: strips `//` line comments and
///   non-nesting C `/* ... */` block comments (replacing multiline block comments with a single
///   space so `#define` logical lines never split), preserves exact `"..."` and `'...'` string /
///   character literal contents, folds `\` line continuations, and collapses horizontal
///   whitespace outside literals.
#[must_use]
pub fn source_fingerprint_128_for(source: &str, dialect: TargetDialect) -> u128 {
    match dialect {
        TargetDialect::Vulkan | TargetDialect::WebGpu | TargetDialect::Wesl => {
            source_fingerprint_128(source)
        }
        TargetDialect::Msl | TargetDialect::Glsl => c_dialect_source_fingerprint_128(source),
    }
}

/// Computes a deterministic 128-bit normalized fingerprint of WGSL/WESL `source`.
///
/// Strips `//` line comments and nested `/* ... */` block comments, collapses runs of horizontal
/// whitespace, omits blank lines, and normalizes line endings across platforms so comment or
/// formatting edits never invalidate cached compiled binaries. For MSL or GLSL sources, prefer
/// [`source_fingerprint_128_for`].
#[must_use]
pub fn source_fingerprint_128(source: &str) -> u128 {
    let mut hasher = Hasher128::new();
    let mut comments = CommentState::new();
    let mut line_buf = String::new();
    let mut normalized_bytes: u64 = 0;

    for raw_line in source.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        line_buf.clear();
        let mut first_segment = true;
        comments.for_each_code_segment(line, |segment| {
            if !first_segment
                && !line_buf.is_empty()
                && !line_buf.ends_with(char::is_whitespace)
                && !segment.starts_with(char::is_whitespace)
            {
                line_buf.push(' ');
            }
            line_buf.push_str(segment);
            first_segment = false;
        });
        let normalized = line_buf.trim();
        if normalized.is_empty() {
            continue;
        }
        let mut prev_ws = false;
        for byte in normalized.bytes() {
            if byte == b' ' || byte == b'\t' {
                if !prev_ws {
                    hasher.write_u8(b' ');
                    normalized_bytes = normalized_bytes.saturating_add(1);
                    prev_ws = true;
                }
            } else {
                hasher.write_u8(byte);
                normalized_bytes = normalized_bytes.saturating_add(1);
                prev_ws = false;
            }
        }
        hasher.write_u8(b'\n');
        normalized_bytes = normalized_bytes.saturating_add(1);
    }
    hasher.write_u64(normalized_bytes);
    hasher.finish()
}

fn c_dialect_source_fingerprint_128(source: &str) -> u128 {
    let mut hasher = Hasher128::new();
    let mut normalized_bytes: u64 = 0;
    let mut chars = source.chars().peekable();
    let mut line_buf = String::new();
    let mut in_quote: Option<char> = None;

    let flush_line = |buf: &mut String, h: &mut Hasher128, count: &mut u64| {
        let trimmed = buf.trim();
        if !trimmed.is_empty() {
            h.write_bytes(trimmed.as_bytes());
            h.write_u8(b'\n');
            *count = count.saturating_add(trimmed.len() as u64 + 1);
        }
        buf.clear();
    };

    while let Some(ch) = chars.next() {
        if ch == '\r' {
            continue;
        }
        if let Some(q) = in_quote {
            line_buf.push(ch);
            if ch == '\\' {
                if let Some(next) = chars.next() {
                    if next == '\r' {
                        if chars.peek() == Some(&'\n') {
                            chars.next();
                            line_buf.push('\n');
                        }
                    } else {
                        line_buf.push(next);
                    }
                }
            } else if ch == q {
                in_quote = None;
            }
            continue;
        }
        if ch == '\\' {
            if chars.peek() == Some(&'\r') {
                chars.next();
            }
            if chars.peek() == Some(&'\n') {
                chars.next();
                continue;
            }
        }
        if ch == '/' {
            if chars.peek() == Some(&'/') {
                for c in chars.by_ref() {
                    if c == '\n' {
                        flush_line(&mut line_buf, &mut hasher, &mut normalized_bytes);
                        break;
                    }
                }
                continue;
            }
            if chars.peek() == Some(&'*') {
                chars.next();
                let mut prev_star = false;
                for c in chars.by_ref() {
                    if prev_star && c == '/' {
                        break;
                    }
                    prev_star = c == '*';
                }
                if !line_buf.ends_with(' ') && !line_buf.is_empty() {
                    line_buf.push(' ');
                }
                continue;
            }
        }
        if ch == '"' || ch == '\'' {
            in_quote = Some(ch);
            line_buf.push(ch);
            continue;
        }
        if ch == '\n' {
            flush_line(&mut line_buf, &mut hasher, &mut normalized_bytes);
        } else if ch == ' ' || ch == '\t' {
            if !line_buf.ends_with(' ') && !line_buf.is_empty() {
                line_buf.push(' ');
            }
        } else {
            line_buf.push(ch);
        }
    }
    flush_line(&mut line_buf, &mut hasher, &mut normalized_bytes);
    hasher.write_u64(normalized_bytes);
    hasher.finish()
}

/// Computes a 128-bit integrity checksum over raw artifact bytes.
#[must_use]
pub const fn payload_checksum_128(bytes: &[u8]) -> u128 {
    let mut h = Hasher128::new();
    h.write_u64(bytes.len() as u64);
    h.write_bytes(bytes);
    h.finish()
}

/// Encodes a [`ScalarValue`] into a unique 64-bit `(type_tag, bit_pattern)` word.
pub(super) fn encode_scalar_canonical(val: ScalarValue) -> u64 {
    let (tag, payload): (u64, u32) = match val {
        ScalarValue::U32(v) => (1, v),
        ScalarValue::I32(v) => (2, u32::from_le_bytes(v.to_le_bytes())),
        ScalarValue::F32(v) => (3, v.to_bits()),
        ScalarValue::F16(v) => (4, v.to_bits()),
        ScalarValue::Bool(v) => (5, u32::from(v)),
    };
    (tag << 32) | u64::from(payload)
}

/// Deterministic order-independent 128-bit digest of pipeline specialization-constant overrides.
#[must_use]
pub fn overrides_fingerprint_128(entries: &[(u32, ScalarValue)]) -> u128 {
    let mut sorted: BTreeMap<u32, u64> = BTreeMap::new();
    for &(id, val) in entries {
        sorted.insert(id, encode_scalar_canonical(val));
    }
    let mut h = Hasher128::new();
    h.write_u64(sorted.len() as u64);
    for (id, bits) in sorted {
        h.write_u32(id);
        h.write_u64(bits);
    }
    h.finish()
}

/// Zero-copy cached output of [`ExpansionCache::expand`] or [`Template::expand_cached_for`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CachedShader {
    source: Arc<str>,
    dialect: TargetDialect,
    has_push_constants: bool,
    required_features: DeviceFeatures,
    fingerprint_128: u128,
}

impl CachedShader {
    /// Wraps an [`ExpandedShader`] into a reference-counted [`CachedShader`].
    #[must_use]
    pub fn from_expanded(expanded: &ExpandedShader, dialect: TargetDialect) -> Self {
        let required_features = detect_required_features(expanded.as_str(), dialect);
        let fingerprint_128 = source_fingerprint_128_for(expanded.as_str(), dialect);
        let has_push_constants = expanded.has_push_constants;
        let source: Arc<str> = Arc::from(expanded.as_str());
        Self {
            source,
            dialect,
            has_push_constants,
            required_features,
            fingerprint_128,
        }
    }

    /// Borrowed slice of the expanded and lowered shader source.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.source
    }

    /// Shared `Arc<str>` handle (cloning performs zero heap allocation).
    #[must_use]
    pub const fn as_arc_str(&self) -> &Arc<str> {
        &self.source
    }

    /// Target backend dialect this shader was lowered for.
    #[must_use]
    pub const fn dialect(&self) -> TargetDialect {
        self.dialect
    }

    /// `true` if the template declared a push-constant / immediate block.
    #[must_use]
    pub const fn has_push_constants(&self) -> bool {
        self.has_push_constants
    }

    /// Hardware capabilities required to compile this shader on [`Self::dialect`].
    #[must_use]
    pub const fn required_features(&self) -> DeviceFeatures {
        self.required_features
    }

    /// Precomputed 128-bit normalized source fingerprint for downstream binary caching.
    #[must_use]
    pub const fn fingerprint_128(&self) -> u128 {
        self.fingerprint_128
    }

    /// Builds a [`CompiledShaderKey`] for `(stage, entry_point, compiler_tag)` directly from
    /// this cached expansion without re-hashing the shader source.
    #[must_use]
    pub fn compiled_key(
        &self,
        stage: ShaderStage,
        entry_point: impl AsRef<str>,
        compiler_tag: impl AsRef<str>,
    ) -> CompiledShaderKey {
        CompiledShaderKey::from_fingerprint(
            self.fingerprint_128,
            self.dialect,
            stage,
            entry_point,
            compiler_tag,
        )
    }

    /// Converts to an owned [`ExpandedShader`].
    #[must_use]
    pub fn to_expanded(&self) -> ExpandedShader {
        ExpandedShader {
            source: Cow::Owned(self.source.as_ref().to_owned()),
            has_push_constants: self.has_push_constants,
        }
    }
}

impl AsRef<str> for CachedShader {
    fn as_ref(&self) -> &str {
        &self.source
    }
}

impl core::ops::Deref for CachedShader {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.source
    }
}

/// Hit, miss, and eviction counters for an [`ExpansionCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ExpansionCacheStats {
    /// Lookups satisfied without re-parsing or re-expanding the template.
    pub hits: u64,
    /// Lookups that ran full template expansion.
    pub misses: u64,
    /// Cached entries evicted due to capacity limits.
    pub evictions: u64,
    /// Currently resident entry count.
    pub entries: usize,
}

struct ExpansionInner {
    capacity: usize,
    clock: u64,
    map: BTreeMap<(TemplateKey, TargetDialect), (CachedShader, u64)>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

/// Thread-safe, bounded LRU cache memoizing expanded [`Template`] outputs as `Arc<str>`.
pub struct ExpansionCache {
    inner: Mutex<ExpansionInner>,
}

impl core::fmt::Debug for ExpansionCache {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ExpansionCache")
            .field("stats", &self.stats())
            .finish()
    }
}

impl Default for ExpansionCache {
    fn default() -> Self {
        Self::new(DEFAULT_EXPANSION_CACHE_CAPACITY)
    }
}

impl ExpansionCache {
    /// Creates an empty [`ExpansionCache`] retaining at most `capacity` entries (`capacity >= 1`).
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            inner: Mutex::new(ExpansionInner {
                capacity: capacity.max(1),
                clock: 0,
                map: BTreeMap::new(),
                hits: 0,
                misses: 0,
                evictions: 0,
            }),
        }
    }

    /// Returns the cached expansion of `(template, dialect)`, or expands and caches it on miss.
    ///
    /// # Errors
    ///
    /// Propagates any validation, binding, or dialect-lowering [`Error`](crate::Error) without
    /// caching failures.
    pub fn expand(&self, template: &Template, dialect: TargetDialect) -> Result<CachedShader> {
        let lookup_key = (template.key(), dialect);
        {
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            guard.clock = guard.clock.wrapping_add(1);
            let tick = guard.clock;
            if let Some((cached, last_used)) = guard.map.get_mut(&lookup_key) {
                *last_used = tick;
                let cloned = cached.clone();
                guard.hits = guard.hits.saturating_add(1);
                drop(guard);
                return Ok(cloned);
            }
        }

        let expanded = template.expand_for(dialect)?;
        let entry = CachedShader::from_expanded(&expanded, dialect);

        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        guard.misses = guard.misses.saturating_add(1);
        guard.clock = guard.clock.wrapping_add(1);
        let tick = guard.clock;
        if !guard.map.contains_key(&lookup_key) && guard.map.len() >= guard.capacity {
            let oldest = guard
                .map
                .iter()
                .min_by_key(|&(_, (_, used))| *used)
                .map(|(&k, _)| k);
            if let Some(victim) = oldest {
                guard.map.remove(&victim);
                guard.evictions = guard.evictions.saturating_add(1);
            }
        }
        guard.map.insert(lookup_key, (entry.clone(), tick));
        drop(guard);
        Ok(entry)
    }

    /// Snapshot of cache hit, miss, eviction, and occupancy statistics.
    #[must_use]
    pub fn stats(&self) -> ExpansionCacheStats {
        let guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        ExpansionCacheStats {
            hits: guard.hits,
            misses: guard.misses,
            evictions: guard.evictions,
            entries: guard.map.len(),
        }
    }

    /// Drops all currently cached template expansions.
    pub fn clear(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        guard.map.clear();
    }
}

/// Returns the process-wide bounded [`ExpansionCache`] used by [`Template::expand_cached_for`]
/// and generated `Params::expand_cached` helpers.
#[must_use]
pub fn global_expansion_cache() -> &'static ExpansionCache {
    static GLOBAL: OnceLock<ExpansionCache> = OnceLock::new();
    GLOBAL.get_or_init(ExpansionCache::default)
}
