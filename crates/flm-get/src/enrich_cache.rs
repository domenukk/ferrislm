//! Bounded in-memory memoization cache for best-effort Hugging Face Hub discovery enrichment
//! (`config.json`, `README.md` model card summary, and GGUF repository tree sizing).
//!
//! Caches both successful fetches and permanent negative outcomes (`HTTP 404 / 401 / 403`,
//! [`HubError::AuthRequired`], [`HubError::EmptyRepository`], or prose-less model cards) per
//! canonical `(endpoint, repo_id, auth_scope)` key so repeated filter/sort changes never
//! re-trigger browser `404`/`401` fetch storms.
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    sync::{Mutex, MutexGuard, OnceLock},
};

use crate::{
    constants::{HTTP_STATUS_FORBIDDEN, HTTP_STATUS_NOT_FOUND, HTTP_STATUS_UNAUTHORIZED},
    error::HubError,
    types::RepoTreeEntry,
};

/// Maximum number of `(endpoint, repo_id, auth_scope)` entries retained in the process-wide
/// enrichment memoization cache before evicting the least-recently-used entry.
const MAX_ENRICHMENT_CACHE_ENTRIES: usize = 256;

/// Upper bound on cached `config.json` byte length (`256 KiB`) to bound memory usage.
const MAX_CACHED_CONFIG_JSON_BYTES: usize = 256 * 1024;

/// Upper bound on cached repository tree entries per repository to bound memory usage.
const MAX_CACHED_TREE_ENTRIES: usize = 512;

/// Authentication scope partitioning cached enrichment outcomes between anonymous and
/// authenticated discovery sessions without storing secret token material in cache keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum EnrichmentAuthScope {
    /// No Hugging Face bearer token was configured.
    Anonymous,
    /// A non-empty Hugging Face bearer token was configured.
    Authenticated,
}

impl EnrichmentAuthScope {
    #[must_use]
    pub(crate) const fn from_has_token(has_token: bool) -> Self {
        if has_token {
            Self::Authenticated
        } else {
            Self::Anonymous
        }
    }
}

/// Canonical cache key identifying a repository under a specific Hub endpoint and auth scope.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct EnrichmentCacheKey {
    endpoint: String,
    repo_id: String,
    auth_scope: EnrichmentAuthScope,
}

impl EnrichmentCacheKey {
    #[must_use]
    pub(crate) fn new(endpoint: &str, repo_id: &str, auth_scope: EnrichmentAuthScope) -> Self {
        Self {
            endpoint: endpoint.trim().trim_end_matches('/').to_ascii_lowercase(),
            repo_id: repo_id.trim().to_ascii_lowercase(),
            auth_scope,
        }
    }
}

/// Memoized fetch state for a single optional enrichment artefact.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) enum CachedEnrichmentResource<T> {
    /// Artefact has not yet been probed for this cache key.
    #[default]
    Unprobed,
    /// Artefact was fetched and is cached.
    Present(T),
    /// Artefact is absent or permanently inaccessible under this auth scope (`404`/`401`/`403`).
    Unavailable,
}

/// Action planned for a single optional enrichment artefact after consulting repo metadata and cache.
#[derive(Debug)]
pub(crate) enum PlannedEnrichmentResource<T> {
    Skip,
    Cached(T),
    Fetch,
}

impl<T: Clone> PlannedEnrichmentResource<T> {
    #[must_use]
    pub(crate) fn from_cache_slot(
        wanted: bool,
        slot: Option<&CachedEnrichmentResource<T>>,
    ) -> Self {
        if !wanted {
            return Self::Skip;
        }
        match slot {
            Some(CachedEnrichmentResource::Present(val)) => Self::Cached(val.clone()),
            Some(CachedEnrichmentResource::Unavailable) => Self::Skip,
            Some(CachedEnrichmentResource::Unprobed) | None => Self::Fetch,
        }
    }

    #[must_use]
    pub(crate) const fn is_skip(&self) -> bool {
        matches!(self, Self::Skip)
    }
}

/// Outcome of executing a planned optional enrichment artefact fetch.
#[derive(Debug)]
pub(crate) enum FetchedEnrichmentResource<T> {
    None,
    Cached(T),
    Fetched(T),
    Negative,
}

impl<T: Clone> FetchedEnrichmentResource<T> {
    #[must_use]
    pub(crate) fn cache_update(&self) -> Option<CachedEnrichmentResource<T>> {
        match self {
            Self::None | Self::Cached(_) => None,
            Self::Fetched(val) => Some(CachedEnrichmentResource::Present(val.clone())),
            Self::Negative => Some(CachedEnrichmentResource::Unavailable),
        }
    }

    #[must_use]
    pub(crate) fn into_value(self) -> Option<T> {
        match self {
            Self::Cached(val) | Self::Fetched(val) => Some(val),
            Self::None | Self::Negative => None,
        }
    }
}

/// Cached enrichment artefacts for one repository.
#[derive(Debug, Clone, Default)]
pub(crate) struct CachedRepoEnrichment {
    pub(crate) config_json: CachedEnrichmentResource<Vec<u8>>,
    pub(crate) card_summary: CachedEnrichmentResource<String>,
    pub(crate) repo_tree: CachedEnrichmentResource<Vec<RepoTreeEntry>>,
}

/// Incremental update merged into a cached repository slot after network fetches complete.
#[derive(Debug, Default)]
pub(crate) struct EnrichmentCacheUpdate {
    pub(crate) config_json: Option<CachedEnrichmentResource<Vec<u8>>>,
    pub(crate) card_summary: Option<CachedEnrichmentResource<String>>,
    pub(crate) repo_tree: Option<CachedEnrichmentResource<Vec<RepoTreeEntry>>>,
}

impl EnrichmentCacheUpdate {
    #[must_use]
    pub(crate) const fn is_empty(&self) -> bool {
        self.config_json.is_none() && self.card_summary.is_none() && self.repo_tree.is_none()
    }
}

#[derive(Debug)]
struct CacheSlot {
    last_access_tick: u64,
    entry: CachedRepoEnrichment,
}

#[derive(Debug)]
struct BoundedEnrichmentCache {
    capacity: usize,
    next_tick: u64,
    slots: HashMap<EnrichmentCacheKey, CacheSlot>,
}

impl BoundedEnrichmentCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            next_tick: 0,
            slots: HashMap::new(),
        }
    }

    const fn bump_tick(&mut self) -> u64 {
        self.next_tick = self.next_tick.wrapping_add(1);
        self.next_tick
    }

    fn get(&mut self, key: &EnrichmentCacheKey) -> Option<CachedRepoEnrichment> {
        let tick = self.bump_tick();
        let slot = self.slots.get_mut(key)?;
        slot.last_access_tick = tick;
        Some(slot.entry.clone())
    }

    fn evict_lru_if_full(&mut self, incoming_key: &EnrichmentCacheKey) {
        if self.slots.contains_key(incoming_key) || self.slots.len() < self.capacity {
            return;
        }
        let lru_key = self
            .slots
            .iter()
            .min_by_key(|(_, slot)| slot.last_access_tick)
            .map(|(k, _)| k.clone());
        if let Some(evicted) = lru_key {
            let removed = self.slots.remove(&evicted);
            debug_assert!(removed.is_some());
        }
    }

    fn merge(&mut self, key: EnrichmentCacheKey, update: EnrichmentCacheUpdate) {
        if update.is_empty() {
            return;
        }
        self.evict_lru_if_full(&key);
        let tick = self.bump_tick();
        let slot = self.slots.entry(key).or_insert_with(|| CacheSlot {
            last_access_tick: tick,
            entry: CachedRepoEnrichment::default(),
        });
        slot.last_access_tick = tick;
        if let Some(cfg) = update.config_json {
            let bounded_cfg = match cfg {
                CachedEnrichmentResource::Present(bytes)
                    if bytes.len() > MAX_CACHED_CONFIG_JSON_BYTES =>
                {
                    CachedEnrichmentResource::Unprobed
                }
                other => other,
            };
            if !matches!(bounded_cfg, CachedEnrichmentResource::Unprobed) {
                slot.entry.config_json = bounded_cfg;
            }
        }
        if let Some(card) = update.card_summary
            && !matches!(card, CachedEnrichmentResource::Unprobed)
        {
            slot.entry.card_summary = card;
        }
        if let Some(tree) = update.repo_tree {
            let bounded_tree = match tree {
                CachedEnrichmentResource::Present(entries)
                    if entries.len() > MAX_CACHED_TREE_ENTRIES =>
                {
                    CachedEnrichmentResource::Unprobed
                }
                other => other,
            };
            if !matches!(bounded_tree, CachedEnrichmentResource::Unprobed) {
                slot.entry.repo_tree = bounded_tree;
            }
        }
    }
}

fn global_cache() -> &'static Mutex<BoundedEnrichmentCache> {
    static CACHE: OnceLock<Mutex<BoundedEnrichmentCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BoundedEnrichmentCache::new(MAX_ENRICHMENT_CACHE_ENTRIES)))
}

fn lock_global_cache() -> MutexGuard<'static, BoundedEnrichmentCache> {
    match global_cache().lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            tracing::warn!("Hub enrichment cache mutex was poisoned; recovering inner state");
            poisoned.into_inner()
        }
    }
}

/// Returns `true` when `err` represents a permanent missing/unauthorized outcome (`404`, `401`,
/// `403`, [`HubError::AuthRequired`], or [`HubError::EmptyRepository`]) that should be negatively
/// memoized to prevent repeated browser fetch storms.
#[must_use]
pub(crate) const fn is_cacheable_negative_error(err: &HubError) -> bool {
    matches!(
        err,
        HubError::AuthRequired { .. }
            | HubError::EmptyRepository { .. }
            | HubError::Http {
                status: HTTP_STATUS_NOT_FOUND | HTTP_STATUS_UNAUTHORIZED | HTTP_STATUS_FORBIDDEN,
                ..
            }
    )
}

/// Looks up a previously cached enrichment slot for `key`.
#[must_use]
pub(crate) fn lookup_enrichment(key: &EnrichmentCacheKey) -> Option<CachedRepoEnrichment> {
    let mut cache = lock_global_cache();
    let result = cache.get(key);
    drop(cache);
    result
}

/// Merges newly observed enrichment outcomes into the bounded memoization cache.
pub(crate) fn record_enrichment(key: EnrichmentCacheKey, update: EnrichmentCacheUpdate) {
    if update.is_empty() {
        return;
    }
    let mut cache = lock_global_cache();
    cache.merge(key, update);
    drop(cache);
}

#[cfg(test)]
mod tests {
    use super::{
        BoundedEnrichmentCache, CachedEnrichmentResource, EnrichmentAuthScope, EnrichmentCacheKey,
        EnrichmentCacheUpdate, is_cacheable_negative_error,
    };
    use crate::{
        constants::{HTTP_STATUS_FORBIDDEN, HTTP_STATUS_NOT_FOUND, HTTP_STATUS_UNAUTHORIZED},
        error::HubError,
    };

    #[test]
    fn test_bounded_cache_evicts_lru_and_preserves_merged_fields() {
        let mut cache = BoundedEnrichmentCache::new(2);
        let key_a = EnrichmentCacheKey::new(
            "https://huggingface.co/",
            "Org/Model-A",
            EnrichmentAuthScope::Anonymous,
        );
        let key_a_normalized = EnrichmentCacheKey::new(
            "HTTPS://HUGGINGFACE.CO",
            "org/model-a",
            EnrichmentAuthScope::Anonymous,
        );
        let key_b = EnrichmentCacheKey::new(
            "https://huggingface.co",
            "org/model-b",
            EnrichmentAuthScope::Anonymous,
        );
        let key_c = EnrichmentCacheKey::new(
            "https://huggingface.co",
            "org/model-c",
            EnrichmentAuthScope::Anonymous,
        );

        cache.merge(
            key_a.clone(),
            EnrichmentCacheUpdate {
                config_json: Some(CachedEnrichmentResource::Unavailable),
                card_summary: None,
                repo_tree: None,
            },
        );
        cache.merge(
            key_a_normalized.clone(),
            EnrichmentCacheUpdate {
                config_json: None,
                card_summary: Some(CachedEnrichmentResource::Present("Summary A".to_owned())),
                repo_tree: None,
            },
        );
        cache.merge(
            key_b.clone(),
            EnrichmentCacheUpdate {
                config_json: Some(CachedEnrichmentResource::Present(b"{}".to_vec())),
                card_summary: None,
                repo_tree: None,
            },
        );

        // Touch A so B becomes least-recently-used.
        let hit_a = cache.get(&key_a_normalized).expect("key A must be present");
        assert_eq!(hit_a.config_json, CachedEnrichmentResource::Unavailable);
        assert_eq!(
            hit_a.card_summary,
            CachedEnrichmentResource::Present("Summary A".to_owned())
        );

        // Inserting C into capacity-2 cache evicts B while retaining A and C.
        cache.merge(
            key_c.clone(),
            EnrichmentCacheUpdate {
                config_json: Some(CachedEnrichmentResource::Unavailable),
                card_summary: None,
                repo_tree: None,
            },
        );
        assert!(cache.get(&key_b).is_none(), "LRU entry B must be evicted");
        assert!(cache.get(&key_a).is_some(), "MRU entry A must remain");
        assert!(cache.get(&key_c).is_some(), "new entry C must be present");
    }

    #[test]
    fn test_is_cacheable_negative_error_classifies_permanent_vs_transient() {
        for permanent in [
            HubError::AuthRequired {
                repo: "org/gated".to_owned(),
            },
            HubError::EmptyRepository {
                repo: "org/empty".to_owned(),
                revision: "main".to_owned(),
            },
            HubError::Http {
                url: "https://huggingface.co/org/a/resolve/main/config.json".to_owned(),
                status: HTTP_STATUS_NOT_FOUND,
                message: "not found".to_owned(),
            },
            HubError::Http {
                url: "https://huggingface.co/org/a/resolve/main/config.json".to_owned(),
                status: HTTP_STATUS_UNAUTHORIZED,
                message: "unauthorized".to_owned(),
            },
            HubError::Http {
                url: "https://huggingface.co/org/a/resolve/main/config.json".to_owned(),
                status: HTTP_STATUS_FORBIDDEN,
                message: "forbidden".to_owned(),
            },
        ] {
            assert!(
                is_cacheable_negative_error(&permanent),
                "expected permanent negative error to be cacheable: {permanent:?}"
            );
        }

        for transient in [
            HubError::Http {
                url: "https://huggingface.co/org/a/resolve/main/config.json".to_owned(),
                status: 500,
                message: "internal server error".to_owned(),
            },
            HubError::Http {
                url: "https://huggingface.co/org/a/resolve/main/config.json".to_owned(),
                status: 429,
                message: "too many requests".to_owned(),
            },
            HubError::Offline {
                url: "https://huggingface.co/org/a".to_owned(),
                reason: "offline".to_owned(),
            },
        ] {
            assert!(
                !is_cacheable_negative_error(&transient),
                "expected transient error NOT to be cached: {transient:?}"
            );
        }
    }
}
