//! Session memory tools for storing and retrieving state across agent turns (`L138.A.1`).

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, RwLock},
};

use serde::{Deserialize, Serialize};

pub use crate::tools::memory_search::{
    BM25_B, BM25_K1, DEFAULT_MEMORY_SEARCH_LIMIT, MAX_MEMORY_FILE_BYTES, MAX_MEMORY_SEARCH_LIMIT,
    MEMORY_SEARCH_DESCRIPTION, MemoryEmbeddingProvider, MemorySearchArgs, MemorySearchHit,
    MemorySearchResult, MemorySearchTool, MemoryTopicFrontmatter, RRF_K, TOOL_NAME_MEMORY_SEARCH,
    compute_rrf_score, compute_sha256_hex, cosine_similarity_normalized, format_topic_markdown,
    l2_normalize_embedding as normalize_memory_embedding, tokenize_bm25_terms,
};
use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
    tools::memory_search::{
        IndexedMemoryTopic, apply_vault_sync_plan, build_searchable_document_text,
        is_vault_snapshot_unchanged, l2_normalize_embedding, prepare_topic_write,
        prepare_vault_sync_plan, rank_memory_topics_hybrid,
    },
};

/// Minimum interval between full `.flm/memory` directory walks when tracked file metadata is unchanged.
pub const VAULT_SYNC_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_millis(500);

type VaultFileMetaMap = HashMap<PathBuf, (std::time::SystemTime, u64)>;
type LastVaultSyncState = Option<(
    PathBuf,
    flm_common::Instant,
    bool,
    Option<std::time::SystemTime>,
)>;

/// Callback invoked whenever [`MemoryStore`] mutates (`L80.F.3`).
pub type MemoryStoreMutationHook = Arc<dyn Fn() + Send + Sync>;

/// Thread-safe key-value and file-backed Markdown topic store (`L138.A.1`).
#[derive(Clone)]
pub struct MemoryStore {
    pub(crate) entries: Arc<RwLock<HashMap<String, MemoryValue>>>,
    pub(crate) topics: Arc<RwLock<HashMap<String, IndexedMemoryTopic>>>,
    pub(crate) vault_file_meta: Arc<RwLock<VaultFileMetaMap>>,
    pub(crate) last_vault_sync: Arc<RwLock<LastVaultSyncState>>,
    vault_dir: Arc<RwLock<Option<PathBuf>>>,
    embedding_provider: Arc<RwLock<Option<Arc<dyn MemoryEmbeddingProvider>>>>,
    on_mutate: Arc<RwLock<Option<MemoryStoreMutationHook>>>,
    pub(crate) enabled: Arc<std::sync::atomic::AtomicBool>,
    pub(crate) in_condense: Arc<std::sync::atomic::AtomicBool>,
}

impl Default for MemoryStore {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for MemoryStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryStore")
            .field("entries", &self.entries)
            .field("vault_dir", &self.vault_dir)
            .field("enabled", &self.is_enabled())
            .finish_non_exhaustive()
    }
}

impl MemoryStore {
    /// Creates a new empty `MemoryStore`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Arc::new(RwLock::new(HashMap::new())),
            topics: Arc::new(RwLock::new(HashMap::new())),
            vault_file_meta: Arc::new(RwLock::new(HashMap::new())),
            last_vault_sync: Arc::new(RwLock::new(None)),
            vault_dir: Arc::new(RwLock::new(None)),
            embedding_provider: Arc::new(RwLock::new(None)),
            on_mutate: Arc::new(RwLock::new(None)),
            enabled: Arc::new(std::sync::atomic::AtomicBool::new(true)),
            in_condense: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }

    /// Creates a [`MemoryStore`] backed by a Markdown topic vault directory (e.g. `.flm/memory`) (`L138.A.1`).
    #[must_use]
    pub fn with_vault_dir(vault_dir: impl Into<PathBuf>) -> Self {
        let store = Self::new();
        store.set_vault_dir(vault_dir);
        store
    }

    /// Creates a [`MemoryStore`] backed by `<workspace_root>/.flm/memory` (or `.ferrislm/memory` if present) (`L138.A.1`).
    #[must_use]
    pub fn with_workspace_root(workspace_root: impl AsRef<Path>) -> Self {
        let root = workspace_root.as_ref();
        let flm_vault = root.join(".flm").join("memory");
        let ferris_vault = root.join(".ferrislm").join("memory");
        let chosen = if !flm_vault.is_dir() && ferris_vault.is_dir() {
            ferris_vault
        } else {
            flm_vault
        };
        Self::with_vault_dir(chosen)
    }

    /// Configures the Markdown vault directory (`.flm/memory`) and synchronizes any existing `.md` files (`L138.A.1`).
    pub fn set_vault_dir(&self, vault_dir: impl Into<PathBuf>) {
        {
            let mut guard = match self.vault_dir.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            *guard = Some(vault_dir.into());
        }
        self.invalidate_vault_sync_cache();
        self.sync_vault_from_disk();
    }

    pub(crate) fn invalidate_vault_sync_cache(&self) {
        let mut sync_guard = match self.last_vault_sync.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *sync_guard = None;
    }

    /// Returns the configured Markdown vault directory, if any (`L138.A.1`).
    #[must_use]
    pub fn vault_dir(&self) -> Option<PathBuf> {
        let guard = match self.vault_dir.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clone()
    }

    /// Configures a dense text embedding provider for hybrid BM25 + cosine RRF search (`L138.A.1`).
    pub fn set_embedding_provider<P>(&self, provider: P)
    where
        P: MemoryEmbeddingProvider + 'static,
    {
        let arc_provider: Arc<dyn MemoryEmbeddingProvider> = Arc::new(provider);
        {
            let mut guard = match self.embedding_provider.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            *guard = Some(Arc::clone(&arc_provider));
        }
        let snapshots: Vec<(String, String, String)> = {
            let topics_guard = match self.topics.read() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            topics_guard
                .values()
                .map(|t| {
                    (
                        t.key.clone(),
                        t.sha256_digest.clone(),
                        build_searchable_document_text(t),
                    )
                })
                .collect()
        };
        let computed: Vec<(String, String, Option<Vec<f32>>)> = snapshots
            .into_iter()
            .map(|(key, digest, text)| {
                let emb = arc_provider
                    .embed(&text)
                    .map(|v| l2_normalize_embedding(&v));
                (key, digest, emb)
            })
            .collect();
        let mut topics_guard = match self.topics.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        for (key, digest, emb) in computed {
            if let Some(topic) = topics_guard.get_mut(&key)
                && topic.sha256_digest == digest
            {
                topic.normalized_embedding = emb;
            }
        }
    }

    /// Clears the active embedding provider so `memory_search` runs pure Okapi BM25 (`L138.A.1`).
    pub fn clear_embedding_provider(&self) {
        let mut guard = match self.embedding_provider.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = None;
    }

    /// Registers a mutation callback invoked whenever `put`, `remove`, or `clear` mutates the store (`L80.F.3`).
    pub fn set_on_mutate(&self, hook: MemoryStoreMutationHook) {
        let mut guard = match self.on_mutate.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = Some(hook);
    }

    pub(crate) fn notify_mutate(&self) {
        let maybe_hook = {
            let guard = match self.on_mutate.read() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.clone()
        };
        if let Some(hook) = maybe_hook {
            hook();
        }
    }

    /// Synchronizes `.flm/memory/**/*.md` files from disk, re-indexing any newly added or externally
    /// edited Markdown files detected via metadata and SHA-256 content digest comparison (`L138.A.1`).
    pub fn sync_vault_from_disk(&self) {
        let Some(vault_dir) = self.vault_dir() else {
            return;
        };
        let is_within_interval = {
            let sync_guard = match self.last_vault_sync.read() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            match &*sync_guard {
                Some((last_dir, last_at, dir_existed, cached_dir_mtime))
                    if *last_dir == vault_dir && last_at.elapsed() < VAULT_SYNC_MIN_INTERVAL =>
                {
                    Some((*dir_existed, *cached_dir_mtime))
                }
                _ => None,
            }
        };
        if let Some((dir_existed, cached_dir_mtime)) = is_within_interval {
            if !dir_existed && !vault_dir.is_dir() {
                return;
            }
            if dir_existed {
                let unchanged = {
                    let meta_guard = match self.vault_file_meta.read() {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    is_vault_snapshot_unchanged(&vault_dir, cached_dir_mtime, &meta_guard)
                };
                if unchanged {
                    return;
                }
            }
        }
        let provider = {
            let guard = match self.embedding_provider.read() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.clone()
        };
        let cached_meta = {
            let guard = match self.vault_file_meta.read() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.clone()
        };
        let existing_digests: HashMap<String, String> = {
            let guard = match self.topics.read() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard
                .iter()
                .map(|(k, t)| (k.clone(), t.sha256_digest.clone()))
                .collect()
        };
        let plan = prepare_vault_sync_plan(
            &vault_dir,
            &cached_meta,
            &existing_digests,
            provider.as_ref(),
        );
        let dir_exists_now = plan.dir_exists;
        let dir_mtime_now = plan.dir_mtime;
        {
            let mut entries_guard = match self.entries.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let mut topics_guard = match self.topics.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let mut meta_guard = match self.vault_file_meta.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            apply_vault_sync_plan(
                &vault_dir,
                plan,
                &mut entries_guard,
                &mut topics_guard,
                &mut meta_guard,
            );
        }
        let mut sync_guard = match self.last_vault_sync.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *sync_guard = Some((
            vault_dir,
            flm_common::Instant::now(),
            dir_exists_now,
            dir_mtime_now,
        ));
    }

    /// Retrieves a strongly-typed value by key (checking both in-RAM entries and `.flm/memory/<slug>.md`, `L138.A.1`).
    #[must_use]
    pub fn get(&self, key: &str) -> Option<MemoryValue> {
        self.sync_vault_from_disk();
        let guard = match self.entries.read() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(
                    error = %poisoned,
                    "MemoryStore read lock was poisoned; recovering inner"
                );
                poisoned.into_inner()
            }
        };
        if let Some(val) = guard.get(key) {
            return Some(val.clone());
        }
        let normalized = key.trim().trim_start_matches('/').trim_end_matches(".md");
        guard.get(normalized).cloned()
    }

    /// Returns the parsed [`MemoryTopicFrontmatter`] for `key` if indexed (`L138.A.1`).
    #[must_use]
    pub fn topic_frontmatter(&self, key: &str) -> Option<MemoryTopicFrontmatter> {
        self.sync_vault_from_disk();
        let guard = match self.topics.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let normalized = key.trim().trim_start_matches('/').trim_end_matches(".md");
        guard
            .get(key)
            .or_else(|| guard.get(normalized))
            .map(|t| t.frontmatter.clone())
    }

    /// Returns the SHA-256 content digest for `key` if indexed (`L138.A.1`).
    #[must_use]
    pub fn topic_sha256_digest(&self, key: &str) -> Option<String> {
        self.sync_vault_from_disk();
        let guard = match self.topics.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let normalized = key.trim().trim_start_matches('/').trim_end_matches(".md");
        guard
            .get(key)
            .or_else(|| guard.get(normalized))
            .map(|t| t.sha256_digest.clone())
    }

    /// Stores a key-value pair with optional Markdown topic frontmatter metadata (`description`, `tags`, `updated_at`),
    /// persisting `.flm/memory/<slug>.md` when a vault directory is configured (`L138.A.1`).
    pub fn put_with_metadata(
        &self,
        key: impl Into<String>,
        value: impl Into<MemoryValue>,
        description: Option<&str>,
        tags: Option<&[String]>,
        updated_at: Option<&str>,
    ) -> Option<MemoryValue> {
        let raw_key = key.into();
        let val = value.into();
        let vault_opt = self.vault_dir();
        let provider = {
            let guard = match self.embedding_provider.read() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.clone()
        };
        let (canonical_key, stored_value, indexed, written_file_meta) = prepare_topic_write(
            &raw_key,
            val,
            description,
            tags,
            updated_at,
            vault_opt.as_deref(),
            provider.as_ref(),
        );
        let prev = {
            let mut guard = match self.entries.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if canonical_key != raw_key {
                guard.insert(raw_key, stored_value.clone());
            }
            guard.insert(canonical_key.clone(), stored_value)
        };
        {
            let mut topics_guard = match self.topics.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            topics_guard.insert(canonical_key, indexed);
        }
        if let Some((abs_path, stamp)) = written_file_meta {
            let mut meta_guard = match self.vault_file_meta.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            meta_guard.insert(abs_path, stamp);
        }
        self.invalidate_vault_sync_cache();
        let _auto_condensed = self.maybe_auto_condense();
        self.notify_mutate();
        prev
    }

    /// Stores a key-value pair, returning the previous value if present.
    pub fn put(
        &self,
        key: impl Into<String>,
        value: impl Into<MemoryValue>,
    ) -> Option<MemoryValue> {
        self.put_with_metadata(key, value, None, None, None)
    }

    /// Searches stored topics and session memory entries using Hybrid Okapi BM25 ($`k_1` = 1.2, b = 0.75$)
    /// and optional dense cosine similarity Reciprocal Rank Fusion ($k = 60$, `L138.A.1`).
    #[must_use]
    pub fn search(&self, query: &str, limit: usize) -> Vec<MemorySearchHit> {
        self.sync_vault_from_disk();
        let provider = {
            let guard = match self.embedding_provider.read() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.clone()
        };
        let topics_guard = match self.topics.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        rank_memory_topics_hybrid(&topics_guard, query, limit, provider.as_ref())
    }

    /// Removes a key from memory and unlinks its backing `.md` topic file when vault-backed,
    /// returning the strongly-typed value if present.
    #[must_use]
    pub fn remove(&self, key: &str) -> Option<MemoryValue> {
        const MEMORY_MD_SUFFIX: &str = ".md";
        let normalized = key
            .trim()
            .trim_start_matches('/')
            .trim_end_matches(MEMORY_MD_SUFFIX);
        let prev = {
            let mut guard = match self.entries.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let direct = guard.remove(key);
            let norm_removed = if normalized == key {
                None
            } else {
                guard.remove(normalized)
            };
            drop(guard);
            direct.or(norm_removed)
        };
        let removed_topic = {
            let mut topics_guard = match self.topics.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let direct_topic = topics_guard.remove(key).is_some();
            let norm_topic = normalized != key && topics_guard.remove(normalized).is_some();
            drop(topics_guard);
            direct_topic || norm_topic
        };
        let removed_file = self.delete_vault_topic_file(key);
        if prev.is_some() || removed_topic || removed_file {
            self.invalidate_vault_sync_cache();
            self.notify_mutate();
        }
        prev
    }

    /// Returns a list of all stored keys.
    #[must_use]
    pub fn keys(&self) -> Vec<String> {
        self.sync_vault_from_disk();
        let guard = match self.entries.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.keys().cloned().collect()
    }

    /// Returns the number of stored entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.sync_vault_from_disk();
        let guard = match self.entries.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.len()
    }

    /// Returns `true` if the store contains no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clears all stored entries.
    pub fn clear(&self) {
        {
            let mut guard = match self.entries.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.clear();
        }
        {
            let mut topics_guard = match self.topics.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            topics_guard.clear();
        }
        {
            let mut meta_guard = match self.vault_file_meta.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            meta_guard.clear();
        }
        self.invalidate_vault_sync_cache();
        self.notify_mutate();
    }

    /// Exports all stored key-value entries in deterministic key order (`L75.J.3`).
    #[must_use]
    pub fn export_entries(&self) -> std::collections::BTreeMap<String, MemoryValue> {
        self.sync_vault_from_disk();
        let guard = match self.entries.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
    }

    /// Replaces the stored entries from a persisted snapshot (`L75.J.3`).
    pub fn restore_entries(&self, entries: std::collections::BTreeMap<String, MemoryValue>) {
        self.clear();
        for (k, v) in entries {
            self.put(k, v);
        }
    }
}

/// Strongly-typed structured value used across agent session memory, configuration, and tool DTOs.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MemoryValue {
    /// Null value.
    #[default]
    Null,
    /// Boolean value.
    Bool(bool),
    /// Signed 64-bit integer value.
    Integer(i64),
    /// 64-bit floating-point value.
    Float(f64),
    /// UTF-8 text string.
    Text(String),
    /// Ordered list of nested [`MemoryValue`] items.
    List(Vec<Self>),
    /// String-keyed map of nested [`MemoryValue`] entries.
    Map(std::collections::BTreeMap<String, Self>),
}

impl schemars::JsonSchema for MemoryValue {
    fn inline_schema() -> bool {
        true
    }

    fn schema_name() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("MemoryValue")
    }

    fn json_schema(_generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "description": "JSON value (string, number, boolean, array, object, or null)"
        })
    }
}

const IEEE754_F64_SIGN_SHIFT: u32 = 63;
const IEEE754_F64_ABS_MASK: u64 = (1_u64 << IEEE754_F64_SIGN_SHIFT) - 1;
const IEEE754_F64_MANTISSA_BITS: u32 = 52;
const IEEE754_F64_EXP_MASK: u64 = 0x7FF;
const IEEE754_F64_EXP_BIAS: i32 = 1023;
const IEEE754_F64_MANTISSA_MASK: u64 = (1_u64 << IEEE754_F64_MANTISSA_BITS) - 1;
const IEEE754_F64_IMPLICIT_BIT: u64 = 1_u64 << IEEE754_F64_MANTISSA_BITS;
const TWO_POW_32_F64: f64 = 4_294_967_296.0;

#[must_use]
const fn canonical_float_bits(val: f64) -> u64 {
    let bits = val.to_bits();
    if (bits & IEEE754_F64_ABS_MASK) == 0 {
        0
    } else {
        bits
    }
}

#[must_use]
const fn i64_equals_f64_exact(int_val: i64, float_val: f64) -> bool {
    if !float_val.is_finite() {
        return false;
    }
    let bits = float_val.to_bits();
    if int_val == 0 {
        return (bits & IEEE754_F64_ABS_MASK) == 0;
    }
    let float_is_neg = (bits >> IEEE754_F64_SIGN_SHIFT) != 0;
    if float_is_neg != (int_val < 0) {
        return false;
    }
    let exp_biased = ((bits >> IEEE754_F64_MANTISSA_BITS) & IEEE754_F64_EXP_MASK) as i32;
    let exp = exp_biased - IEEE754_F64_EXP_BIAS;
    if exp < 0 || exp > 63 {
        return false;
    }
    let mant = bits & IEEE754_F64_MANTISSA_MASK;
    if exp == 63 && mant != 0 {
        return false;
    }
    let full_sig = IEEE754_F64_IMPLICIT_BIT | mant;
    let mag = if exp < 52 {
        let frac_bits = (52 - exp).cast_unsigned();
        if (full_sig & ((1_u64 << frac_bits) - 1)) != 0 {
            return false;
        }
        full_sig >> frac_bits
    } else {
        full_sig << (exp - 52).cast_unsigned()
    };
    mag == int_val.unsigned_abs()
}

#[must_use]
fn i64_to_f64_approx(val: i64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = val.unsigned_abs().to_le_bytes();
    let lo = u32::from_le_bytes([b0, b1, b2, b3]);
    let hi = u32::from_le_bytes([b4, b5, b6, b7]);
    let abs_f64 = f64::from(hi) * TWO_POW_32_F64 + f64::from(lo);
    if val < 0 { -abs_f64 } else { abs_f64 }
}

impl PartialEq for MemoryValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Null, Self::Null) => true,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Integer(a), Self::Integer(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => {
                canonical_float_bits(*a) == canonical_float_bits(*b)
            }
            (Self::Integer(a), Self::Float(b)) | (Self::Float(b), Self::Integer(a)) => {
                i64_equals_f64_exact(*a, *b)
            }
            (Self::Text(a), Self::Text(b)) => a == b,
            (Self::List(a), Self::List(b)) => a == b,
            (Self::Map(a), Self::Map(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for MemoryValue {}

impl PartialEq<serde_json::Value> for MemoryValue {
    fn eq(&self, other: &serde_json::Value) -> bool {
        self == &Self::from(other.clone())
    }
}

impl PartialEq<MemoryValue> for serde_json::Value {
    fn eq(&self, other: &MemoryValue) -> bool {
        &MemoryValue::from(self.clone()) == other
    }
}

impl MemoryValue {
    /// Returns `true` if this value is [`MemoryValue::Null`].
    #[must_use]
    pub const fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Returns `true` if this value is a [`MemoryValue::Map`].
    #[must_use]
    pub const fn is_object(&self) -> bool {
        matches!(self, Self::Map(_))
    }

    /// Returns the boolean value if [`MemoryValue::Bool`].
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns the signed integer value if [`MemoryValue::Integer`].
    #[must_use]
    pub const fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Integer(i) => Some(*i),
            _ => None,
        }
    }

    /// Returns the unsigned integer value if [`MemoryValue::Integer`] is non-negative.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Integer(i) => match u64::try_from(*i) {
                Ok(u) => Some(u),
                Err(err) => {
                    tracing::debug!(
                        ?err,
                        value = *i,
                        "negative MemoryValue::Integer cannot be converted to u64"
                    );
                    None
                }
            },
            _ => None,
        }
    }

    /// Returns the floating-point value if [`MemoryValue::Float`] or [`MemoryValue::Integer`].
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(f) => Some(*f),
            Self::Integer(i) => Some(i64_to_f64_approx(*i)),
            _ => None,
        }
    }

    /// Returns the string slice if [`MemoryValue::Text`].
    #[must_use]
    pub const fn as_str(&self) -> Option<&str> {
        match self {
            Self::Text(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Looks up a child entry by key if this value is a [`MemoryValue::Map`].
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Map(map) => map.get(key),
            _ => None,
        }
    }
}

impl From<bool> for MemoryValue {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<i64> for MemoryValue {
    fn from(value: i64) -> Self {
        Self::Integer(value)
    }
}

impl From<f64> for MemoryValue {
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

impl From<&str> for MemoryValue {
    fn from(value: &str) -> Self {
        Self::Text(value.to_owned())
    }
}

impl From<String> for MemoryValue {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<&serde_json::Value> for MemoryValue {
    fn from(value: &serde_json::Value) -> Self {
        Self::from(value.clone())
    }
}

impl From<serde_json::Value> for MemoryValue {
    fn from(value: serde_json::Value) -> Self {
        match value {
            serde_json::Value::Null => Self::Null,
            serde_json::Value::Bool(b) => Self::Bool(b),
            serde_json::Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Self::Integer(i)
                } else {
                    Self::Float(n.as_f64().unwrap_or(0.0))
                }
            }
            serde_json::Value::String(s) => Self::Text(s),
            serde_json::Value::Array(arr) => Self::List(arr.into_iter().map(Self::from).collect()),
            serde_json::Value::Object(map) => {
                Self::Map(map.into_iter().map(|(k, v)| (k, Self::from(v))).collect())
            }
        }
    }
}

impl From<MemoryValue> for serde_json::Value {
    fn from(value: MemoryValue) -> Self {
        match value {
            MemoryValue::Null => Self::Null,
            MemoryValue::Bool(b) => Self::Bool(b),
            MemoryValue::Integer(i) => Self::Number(i.into()),
            MemoryValue::Float(f) => {
                serde_json::Number::from_f64(f).map_or(Self::Null, Self::Number)
            }
            MemoryValue::Text(s) => Self::String(s),
            MemoryValue::List(arr) => Self::Array(arr.into_iter().map(Self::from).collect()),
            MemoryValue::Map(map) => {
                Self::Object(map.into_iter().map(|(k, v)| (k, Self::from(v))).collect())
            }
        }
    }
}

/// Canonical tool name for retrieving a session memory entry.
pub const TOOL_NAME_MEMORY_GET: &str = "memory_get";

/// Canonical tool name for storing a session memory entry.
pub const TOOL_NAME_MEMORY_PUT: &str = "memory_put";

/// Status string returned when a memory entry is stored.
pub const MEMORY_STATUS_STORED: &str = "stored";

/// Strongly typed arguments for the memory get tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MemoryGetArgs {
    /// The key identifier of the memory entry to retrieve.
    pub key: String,
}

/// Strongly typed result for the memory get tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MemoryGetResult<'a> {
    /// Key identifier.
    pub key: &'a str,
    /// Stored strongly-typed value.
    pub value: MemoryValue,
    /// Whether the key was found.
    pub found: bool,
}

impl<'a> MemoryGetResult<'a> {
    /// Looks `key` up in `store`. A miss is not an error: it yields `found: false`
    /// with a [`MemoryValue::Null`] value, as promised by `prompts/tools/memory_get.tmpl.md`.
    #[must_use]
    pub fn lookup(store: &MemoryStore, key: &'a str) -> Self {
        match store.get(key) {
            Some(value) => Self {
                key,
                value,
                found: true,
            },
            None => Self {
                key,
                value: MemoryValue::Null,
                found: false,
            },
        }
    }
}

/// Tool for retrieving values from agent session memory.
#[derive(Debug, Clone)]
pub struct MemoryGetTool {
    spec: ToolSpec,
    store: MemoryStore,
}

impl MemoryGetTool {
    /// Creates a new `MemoryGetTool` backed by the given [`MemoryStore`].
    #[must_use]
    pub fn new(store: MemoryStore) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_memory_get_description());

        Self { spec, store }
    }

    /// Returns a reference to the backing [`MemoryStore`].
    #[must_use]
    pub const fn store(&self) -> &MemoryStore {
        &self.store
    }
}

impl llm_tool::RustTool for MemoryGetTool {
    type Params = MemoryGetArgs;
    const NAME: &'static str = TOOL_NAME_MEMORY_GET;
    const DESCRIPTION: &'static str = "Read value for key from session memory.";
    const EFFECT: llm_tool::ToolEffect = llm_tool::ToolEffect::ReadOnly;
    const IDEMPOTENT: bool = true;
    const PROVENANCE: llm_tool::ToolProvenance = llm_tool::ToolProvenance::WorkspaceLocal;
    const SANITIZE_OUTPUT: bool = true;
    const OUTPUT_SANITIZATION: llm_tool::OutputSanitization =
        llm_tool::OutputSanitization::SanitizeTokens;

    fn description(&self) -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Owned(crate::prompts::render_tool_memory_get_description())
    }

    fn call(
        &self,
        params: Self::Params,
        _ctx: &llm_tool::ToolContext,
    ) -> impl Future<Output = Result<llm_tool::ToolOutput, llm_tool::ToolError>> + Send {
        let res = MemoryGetResult::lookup(&self.store, &params.key);
        let out = serde_json::to_string(&res)
            .map(llm_tool::ToolOutput::from)
            .map_err(|err| llm_tool::ToolError::new(format!("serialization failed: {err}")));
        std::future::ready(out)
    }
}

impl Tool for MemoryGetTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;

        let parsed_args =
            MemoryGetArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("missing required 'key' argument: {err}"),
            })?;

        let key = &parsed_args.key;
        let res = MemoryGetResult::lookup(&self.store, key);
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing memory get result: {err}"),
        })
    }
}

/// Strongly typed arguments for the memory put tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MemoryPutArgs {
    /// Key identifier to store value under.
    pub key: String,
    /// Strongly-typed value to store.
    pub value: MemoryValue,
    /// Optional 1-line summary written into Markdown YAML frontmatter (`L138.A.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Optional categorical tags written into Markdown YAML frontmatter (`L138.A.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<String>>,
    /// Optional ISO-8601 timestamp written into Markdown YAML frontmatter (`L138.A.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<String>,
}

/// Strongly typed result for the memory put tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MemoryPutResult<'a> {
    /// Key identifier.
    pub key: &'a str,
    /// Status description ("stored").
    pub status: &'static str,
    /// Previous value if any was overwritten.
    pub previous_value: Option<MemoryValue>,
}

/// Tool for storing values in agent session memory.
#[derive(Debug, Clone)]
pub struct MemoryPutTool {
    spec: ToolSpec,
    store: MemoryStore,
}

impl MemoryPutTool {
    /// Creates a new `MemoryPutTool` backed by the given [`MemoryStore`].
    #[must_use]
    pub fn new(store: MemoryStore) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_memory_put_description());

        Self { spec, store }
    }
}

impl llm_tool::RustTool for MemoryPutTool {
    type Params = MemoryPutArgs;
    const NAME: &'static str = TOOL_NAME_MEMORY_PUT;
    const DESCRIPTION: &'static str = "Store key-value pair in session memory.";
    const EFFECT: llm_tool::ToolEffect = llm_tool::ToolEffect::Mutating;
    const PROVENANCE: llm_tool::ToolProvenance = llm_tool::ToolProvenance::WorkspaceLocal;
    const SANITIZE_OUTPUT: bool = true;
    const OUTPUT_SANITIZATION: llm_tool::OutputSanitization =
        llm_tool::OutputSanitization::SanitizeTokens;

    fn description(&self) -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Owned(crate::prompts::render_tool_memory_put_description())
    }

    fn call(
        &self,
        params: Self::Params,
        _ctx: &llm_tool::ToolContext,
    ) -> impl Future<Output = Result<llm_tool::ToolOutput, llm_tool::ToolError>> + Send {
        let key = &params.key;
        let prev = self.store.put_with_metadata(
            key,
            params.value,
            params.description.as_deref(),
            params.tags.as_deref(),
            params.updated_at.as_deref(),
        );
        let res = MemoryPutResult {
            key,
            status: MEMORY_STATUS_STORED,
            previous_value: prev,
        };
        let out = serde_json::to_string(&res)
            .map(llm_tool::ToolOutput::from)
            .map_err(|err| llm_tool::ToolError::new(format!("serialization failed: {err}")));
        std::future::ready(out)
    }
}

impl Tool for MemoryPutTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::WriteLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;

        let parsed_args =
            MemoryPutArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid arguments for memory_put: {err}"),
            })?;

        let key = &parsed_args.key;
        let prev = self.store.put_with_metadata(
            key,
            parsed_args.value,
            parsed_args.description.as_deref(),
            parsed_args.tags.as_deref(),
            parsed_args.updated_at.as_deref(),
        );

        let res = MemoryPutResult {
            key,
            status: MEMORY_STATUS_STORED,
            previous_value: prev,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing memory put result: {err}"),
        })
    }
}

pub use crate::tools::memory_condense::{
    AUTO_CONDENSE_TOPIC_THRESHOLD, CONDENSED_TOPIC_MAX_TOKENS, MAX_CONDENSE_TOPIC_CHARS,
    MEMORY_CONDENSE_DESCRIPTION, MemoryCondenseArgs, MemoryCondenseReport, MemoryCondenseTool,
    TOOL_NAME_MEMORY_CONDENSE, canonical_topic_stem,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_memory_put_and_get_schemas_are_strongly_typed() {
        let store = MemoryStore::new();
        let put_tool = MemoryPutTool::new(store.clone());
        let get_tool = MemoryGetTool::new(store);

        let put_props = put_tool.spec().parameters["properties"]
            .as_object()
            .expect("put_tool schema must have properties");
        assert!(put_props.contains_key("key"));
        assert!(put_props.contains_key("value"));

        let put_required = put_tool.spec().parameters["required"]
            .as_array()
            .expect("put_tool schema must have required array");
        assert!(put_required.contains(&serde_json::Value::String("key".to_owned())));
        assert!(put_required.contains(&serde_json::Value::String("value".to_owned())));

        let get_props = get_tool.spec().parameters["properties"]
            .as_object()
            .expect("get_tool schema must have properties");
        assert!(get_props.contains_key("key"));
        assert!(!get_props.contains_key("value"));
    }

    #[tokio::test]
    async fn test_memory_get_miss_via_rust_tool_call_is_found_false() {
        use llm_tool::RustTool as _;

        let store = MemoryStore::new();
        let get_tool = MemoryGetTool::new(store);
        let ctx = llm_tool::ToolContext::default();
        let output = get_tool
            .call(
                MemoryGetArgs {
                    key: "absent".to_owned(),
                },
                &ctx,
            )
            .await
            .expect("a miss must not be a tool error");
        let text = output.to_string();
        let parsed: serde_json::Value =
            serde_json::from_str(&text).expect("memory_get output must be JSON");
        assert_eq!(parsed.get("found"), Some(&serde_json::Value::Bool(false)));
        assert_eq!(parsed.get("value"), Some(&serde_json::Value::Null));
        assert_eq!(parsed.get("key"), Some(&serde_json::json!("absent")));
    }
}
