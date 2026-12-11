//! Bounded LRU cache in front of the highlighter.
//!
//! A streaming assistant message is re-parsed on every delta; without this cache every
//! already-complete code block above the cursor would be re-highlighted each time. Entries are
//! keyed by `(language, xxh3(code), code.len)` and evicted least-recently-used once
//! [`HIGHLIGHT_CACHE_CAPACITY`] blocks are held.

use std::{
    collections::HashMap,
    sync::{LazyLock, Mutex, MutexGuard},
};

use xxhash_rust::xxh3::xxh3_64;

use crate::ast::{CodeLanguage, HighlightedLine};

/// Maximum number of highlighted code blocks kept in memory.
pub const HIGHLIGHT_CACHE_CAPACITY: usize = 256;

/// Hit / miss counters of the process-wide highlight cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HighlightCacheStats {
    /// Lookups served from the cache.
    pub hits: u64,
    /// Lookups that ran the highlighter.
    pub misses: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CacheKey {
    language: CodeLanguage,
    code_hash: u64,
    code_len: usize,
}

impl CacheKey {
    fn new(language: &CodeLanguage, code: &str) -> Self {
        Self {
            language: language.clone(),
            code_hash: xxh3_64(code.as_bytes()),
            code_len: code.len(),
        }
    }
}

#[derive(Debug)]
struct CacheEntry {
    lines: Vec<HighlightedLine>,
    last_used: u64,
}

/// Clock-based LRU: every access stamps the entry with a monotonically increasing tick and
/// eviction removes the smallest stamp. Eviction is `O(capacity)` but only runs on a miss into
/// a full cache, which is negligible next to running the grammar.
#[derive(Debug)]
pub(crate) struct HighlightCache {
    entries: HashMap<CacheKey, CacheEntry>,
    capacity: usize,
    tick: u64,
    stats: HighlightCacheStats,
}

impl HighlightCache {
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: HashMap::with_capacity(capacity),
            capacity,
            tick: 0,
            stats: HighlightCacheStats::default(),
        }
    }

    pub(crate) const fn stats(&self) -> HighlightCacheStats {
        self.stats
    }

    const fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    /// Returns the cached lines, or runs `compute` and stores its result.
    pub(crate) fn get_or_insert_with(
        &mut self,
        language: &CodeLanguage,
        code: &str,
        compute: impl FnOnce() -> Vec<HighlightedLine>,
    ) -> Vec<HighlightedLine> {
        let key = CacheKey::new(language, code);
        let tick = self.next_tick();
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used = tick;
            self.stats.hits = self.stats.hits.wrapping_add(1);
            return entry.lines.clone();
        }
        self.stats.misses = self.stats.misses.wrapping_add(1);
        let lines = compute();
        if self.capacity == 0 {
            return lines;
        }
        if self.entries.len() >= self.capacity {
            self.evict_least_recently_used();
        }
        self.entries.insert(
            key,
            CacheEntry {
                lines: lines.clone(),
                last_used: tick,
            },
        );
        lines
    }

    fn evict_least_recently_used(&mut self) {
        let victim = self
            .entries
            .iter()
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(key, _)| key.clone());
        if let Some(key) = victim {
            self.entries.remove(&key);
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

static CACHE: LazyLock<Mutex<HighlightCache>> =
    LazyLock::new(|| Mutex::new(HighlightCache::with_capacity(HIGHLIGHT_CACHE_CAPACITY)));

/// Locks the process-wide cache, recovering the guard if a previous holder panicked: the cache
/// only holds derived data, so a poisoned state is still consistent enough to keep serving.
fn lock_cache() -> MutexGuard<'static, HighlightCache> {
    match CACHE.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Returns the cached highlight for `code`, running `compute` on a miss.
pub(crate) fn get_or_insert_with(
    language: &CodeLanguage,
    code: &str,
    compute: impl FnOnce() -> Vec<HighlightedLine>,
) -> Vec<HighlightedLine> {
    lock_cache().get_or_insert_with(language, code, compute)
}

/// Snapshot of the process-wide cache counters (intended for tests and diagnostics).
#[must_use]
pub fn highlight_cache_stats() -> HighlightCacheStats {
    lock_cache().stats()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{HighlightSpan, TokenKind};

    fn line(text: &str) -> Vec<HighlightedLine> {
        vec![HighlightedLine {
            spans: vec![HighlightSpan::new(TokenKind::Plain, text.to_owned())],
        }]
    }

    #[test]
    fn hit_after_miss_and_counters() {
        let mut cache = HighlightCache::with_capacity(4);
        let lang = CodeLanguage::Named("rust".to_owned());
        let first = cache.get_or_insert_with(&lang, "a", || line("a"));
        let second = cache.get_or_insert_with(&lang, "a", || line("never"));
        assert_eq!(first, second);
        assert_eq!(cache.stats(), HighlightCacheStats { hits: 1, misses: 1 });
    }

    #[test]
    fn language_is_part_of_the_key() {
        let mut cache = HighlightCache::with_capacity(4);
        cache.get_or_insert_with(&CodeLanguage::Plain, "x", || line("plain"));
        let named =
            cache.get_or_insert_with(&CodeLanguage::Named("py".to_owned()), "x", || line("named"));
        assert_eq!(named, line("named"));
        assert_eq!(cache.stats().misses, 2);
    }

    #[test]
    fn evicts_least_recently_used() {
        let mut cache = HighlightCache::with_capacity(2);
        let lang = CodeLanguage::Plain;
        cache.get_or_insert_with(&lang, "a", || line("a"));
        cache.get_or_insert_with(&lang, "b", || line("b"));
        // Touch "a" so "b" becomes the LRU victim.
        cache.get_or_insert_with(&lang, "a", || line("stale"));
        cache.get_or_insert_with(&lang, "c", || line("c"));
        assert_eq!(cache.len(), 2);
        let a = cache.get_or_insert_with(&lang, "a", || line("miss"));
        assert_eq!(a, line("a"));
        // "b" was evicted; recomputing it now evicts "c", the least recently used.
        let b = cache.get_or_insert_with(&lang, "b", || line("recomputed"));
        assert_eq!(b, line("recomputed"));
        assert_eq!(cache.len(), 2);
        let c = cache.get_or_insert_with(&lang, "c", || line("c again"));
        assert_eq!(c, line("c again"));
        assert_eq!(cache.stats(), HighlightCacheStats { hits: 2, misses: 5 });
    }

    #[test]
    fn zero_capacity_never_stores() {
        let mut cache = HighlightCache::with_capacity(0);
        cache.get_or_insert_with(&CodeLanguage::Plain, "a", || line("a"));
        cache.get_or_insert_with(&CodeLanguage::Plain, "a", || line("a"));
        assert_eq!(cache.stats(), HighlightCacheStats { hits: 0, misses: 2 });
    }
}
