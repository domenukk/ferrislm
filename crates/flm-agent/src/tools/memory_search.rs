#![forbid(unsafe_code)]
//! File-backed Markdown memory vault persistence and Hybrid BM25 + Cosine Embedding RRF search (`L138.A.1`).
//!
//! Implements:
//! - YAML-frontmatter Markdown topic persistence under `.flm/memory/<slug>.md` with SHA-256 external edit detection.
//! - Exact Okapi BM25 ($`k_1` = 1.2, b = 0.75$) lexical ranking over slugs, tags, descriptions, and bodies.
//! - Optional dense cosine similarity over L2-normalized embedding vectors via [`MemoryEmbeddingProvider`].
//! - Reciprocal Rank Fusion (`RRF`, $k = 60$) combining lexical and semantic ranks into [`MemorySearchHit`].

use std::{
    collections::{HashMap, HashSet},
    path::{Component, Path, PathBuf},
    sync::Arc,
    time::SystemTime,
};

use serde::{Deserialize, Serialize};

pub use crate::tools::fs::compute_sha256_hex;
use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
    tools::memory::{MemoryStore, MemoryValue},
};

/// Canonical tool wire name for hybrid memory search (`L138.A.1`).
pub const TOOL_NAME_MEMORY_SEARCH: &str = "memory_search";

/// Concise model-facing tool description for `memory_search` (`L138.A.1`).
pub const MEMORY_SEARCH_DESCRIPTION: &str = "Search persistent cross-session memories by keyword and semantic similarity. Optional: `limit`.";

/// Okapi BM25 term-frequency saturation parameter ($`k_1` = 1.2$, `L138.A.1`).
pub const BM25_K1: f32 = 1.2;

/// Okapi BM25 document-length normalization parameter ($b = 0.75$, `L138.A.1`).
pub const BM25_B: f32 = 0.75;

/// Reciprocal Rank Fusion constant ($k = 60$, `L138.A.1`).
pub const RRF_K: f32 = 60.0;

/// Default maximum number of hits returned by `memory_search`.
pub const DEFAULT_MEMORY_SEARCH_LIMIT: usize = 10;

/// Hard upper bound on hits returned by `memory_search`.
pub const MAX_MEMORY_SEARCH_LIMIT: usize = 50;

/// Maximum byte size (`1 MiB`) of a single Markdown topic file loaded during vault discovery/sync.
pub const MAX_MEMORY_FILE_BYTES: u64 = 1024 * 1024;

/// Markdown topic file extension in `.flm/memory/`.
const MEMORY_FILE_EXT_MD: &str = "md";

/// Maximum character length of snippets returned in [`MemorySearchHit`].
const MAX_SNIPPET_CHARS: usize = 240;

/// Minimum positive cosine similarity required to count as a semantic match in RRF when lexical score is zero.
const MIN_SEMANTIC_COSINE_THRESHOLD: f32 = 1e-4;

/// YAML frontmatter metadata for a Markdown topic file in `.flm/memory/<slug>.md` (`L138.A.1`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct MemoryTopicFrontmatter {
    /// Concise 1-line summary injected into Zone 0 `<memory_catalog>`.
    pub description: String,
    /// Optional categorical tags indexed by BM25.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Optional ISO-8601 timestamp when the topic was last updated.
    #[serde(default)]
    pub updated_at: Option<String>,
}

/// Ranked search hit returned by [`MemoryStore::search`] and [`MemorySearchTool`] (`L138.A.1`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct MemorySearchHit {
    /// Memory key or topic slug (e.g. `"topics/rust-style"`).
    pub key: String,
    /// Workspace-relative Markdown file path when backed by `.flm/memory/<slug>.md`.
    pub relative_path: Option<String>,
    /// Concise description from YAML frontmatter or synthesized summary.
    pub description: String,
    /// Excerpt of the matching topic body.
    pub snippet: String,
    /// Exact Okapi BM25 ($`k_1` = 1.2, b = 0.75$) lexical score.
    pub bm25_score: f32,
    /// Optional cosine similarity over L2-normalized embedding vectors when an embedding provider is active.
    pub cosine_score: Option<f32>,
    /// Combined Reciprocal Rank Fusion score ($\text{RRF}_{k=60}$).
    pub rrf_score: f32,
}

/// Trait implemented by synchronous or runtime-bridged text embedding providers for [`MemoryStore`] (`L138.A.1`).
pub trait MemoryEmbeddingProvider: Send + Sync {
    /// Computes a dense embedding vector for `text`, or returns `None` if no embedding model is resident.
    fn embed(&self, text: &str) -> Option<Vec<f32>>;
}

impl<F> MemoryEmbeddingProvider for F
where
    F: Fn(&str) -> Option<Vec<f32>> + Send + Sync,
{
    fn embed(&self, text: &str) -> Option<Vec<f32>> {
        (self)(text)
    }
}

/// Internal indexed record for a memory key / Markdown topic file (`L138.A.1`).
#[derive(Debug, Clone)]
pub(crate) struct IndexedMemoryTopic {
    pub(crate) key: String,
    pub(crate) relative_path: Option<String>,
    pub(crate) frontmatter: MemoryTopicFrontmatter,
    pub(crate) body: String,
    pub(crate) sha256_digest: String,
    pub(crate) doc_len: usize,
    pub(crate) term_freqs: HashMap<String, usize>,
    pub(crate) normalized_embedding: Option<Vec<f32>>,
}

impl IndexedMemoryTopic {
    pub(crate) fn new(
        key: String,
        relative_path: Option<String>,
        frontmatter: MemoryTopicFrontmatter,
        body: String,
        sha256_digest: String,
        provider: Option<&Arc<dyn MemoryEmbeddingProvider>>,
    ) -> Self {
        let searchable = format_searchable_document_text(&key, &frontmatter, &body);
        let tokens = tokenize_bm25_terms(&searchable);
        let doc_len = tokens.len();
        let mut term_freqs: HashMap<String, usize> = HashMap::with_capacity(doc_len);
        for tok in tokens {
            *term_freqs.entry(tok).or_insert(0) += 1;
        }
        let normalized_embedding =
            provider.and_then(|p| p.embed(&searchable).map(|v| l2_normalize_embedding(&v)));
        Self {
            key,
            relative_path,
            frontmatter,
            body,
            sha256_digest,
            doc_len,
            term_freqs,
            normalized_embedding,
        }
    }
}

/// L2-normalizes a dense embedding vector in-place and returns the unit vector (`L138.A.1`).
#[must_use]
pub fn l2_normalize_embedding(vec: &[f32]) -> Vec<f32> {
    let norm_sq: f32 = vec.iter().map(|&x| x * x).sum();
    let norm = norm_sq.sqrt();
    if norm <= f32::EPSILON || !norm.is_finite() {
        return vec![0.0; vec.len()];
    }
    vec.iter().map(|&x| x / norm).collect()
}

/// Computes cosine similarity as the dot product of two L2-normalized vectors (`L138.A.1`).
#[must_use]
pub fn cosine_similarity_normalized(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x * y)
        .sum::<f32>()
        .clamp(-1.0, 1.0)
}

/// Computes the Reciprocal Rank Fusion (`RRF`, $k = 60$) score from 1-based BM25 and cosine ranks (`L138.A.1`).
///
/// $$\text{Score}_{\text{RRF}}(d) = \frac{1}{60 + \text{rank}_{\text{BM25}}(d)} + \frac{1}{60 + \text{rank}_{\text{cosine}}(d)}$$
#[must_use]
pub fn compute_rrf_score(bm25_rank: Option<usize>, cosine_rank: Option<usize>) -> f32 {
    let rank_to_f32 = |r: usize| {
        let clamped = match u16::try_from(r.min(usize::from(u16::MAX))).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u16::MAX,
        };
        f32::from(clamped)
    };
    let bm25_term = match bm25_rank {
        Some(r) if r > 0 => 1.0 / (RRF_K + rank_to_f32(r)),
        _ => 0.0,
    };
    let cosine_term = match cosine_rank {
        Some(r) if r > 0 => 1.0 / (RRF_K + rank_to_f32(r)),
        _ => 0.0,
    };
    bm25_term + cosine_term
}

/// Tokenizes text into lowercase alphanumeric terms for Okapi BM25 indexing (`L138.A.1`).
#[must_use]
pub fn tokenize_bm25_terms(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|tok| !tok.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

/// Renders a Markdown topic file with YAML frontmatter (`description`, `tags`, `updated_at`) and `body` (`L138.A.1`).
#[must_use]
pub fn format_topic_markdown(frontmatter: &MemoryTopicFrontmatter, body: &str) -> String {
    let desc_line = frontmatter.description.lines().next().unwrap_or("").trim();
    let mut out = String::with_capacity(body.len().saturating_add(128));
    out.push_str("---\n");
    out.push_str("description: ");
    out.push_str(desc_line);
    out.push('\n');
    if !frontmatter.tags.is_empty() {
        out.push_str("tags: [");
        out.push_str(&frontmatter.tags.join(", "));
        out.push_str("]\n");
    }
    if let Some(updated_at) = frontmatter.updated_at.as_deref() {
        let trimmed_ts = updated_at.trim();
        if !trimmed_ts.is_empty() {
            out.push_str("updated_at: ");
            out.push_str(trimmed_ts);
            out.push('\n');
        }
    }
    out.push_str("---\n\n");
    out.push_str(body.trim());
    out.push('\n');
    out
}

/// Resolves a memory key into `(canonical_slug, absolute_md_path, relative_path)` inside `vault_dir`,
/// rejecting any path traversal (`..`) components (`L138.A.1`).
#[must_use]
pub(crate) fn resolve_vault_topic_path(
    vault_dir: &Path,
    key: &str,
) -> Option<(String, PathBuf, String)> {
    let trimmed = key.trim().trim_start_matches('/').trim_end_matches(".md");
    if trimmed.is_empty() {
        return None;
    }
    let rel_candidate = Path::new(trimmed);
    let mut clean_parts: Vec<String> = Vec::new();
    for comp in rel_candidate.components() {
        match comp {
            Component::Normal(os) => {
                let s = os.to_str()?;
                if s.is_empty() || s.starts_with('.') {
                    return None;
                }
                clean_parts.push(s.to_owned());
            }
            _ => return None,
        }
    }
    if clean_parts.is_empty() {
        return None;
    }
    let slug = clean_parts.join("/");
    let mut abs_path = vault_dir.to_path_buf();
    for (idx, part) in clean_parts.iter().enumerate() {
        if idx + 1 == clean_parts.len() {
            abs_path.push(format!("{part}.md"));
        } else {
            abs_path.push(part);
        }
    }
    let rel_path = format!(".flm/memory/{slug}.md");
    Some((slug, abs_path, rel_path))
}

pub(crate) fn value_to_body_and_description(
    key: &str,
    value: &MemoryValue,
    explicit_desc: Option<&str>,
    explicit_tags: Option<&[String]>,
    explicit_updated_at: Option<&str>,
) -> (MemoryTopicFrontmatter, String) {
    let raw_text = match value {
        MemoryValue::Text(s) => s.clone(),
        other => {
            serde_json::to_string(&serde_json::Value::from(other.clone())).unwrap_or_else(|err| {
                tracing::debug!(error = %err, "failed serializing MemoryValue to JSON string");
                String::new()
            })
        }
    };
    let (fm, body) = flm_config::parse_memory_topic_markdown(&raw_text, key);
    let description = match explicit_desc {
        Some(d) if !d.trim().is_empty() => d.trim().to_owned(),
        _ => fm.description,
    };
    let tags = match explicit_tags {
        Some(t) if !t.is_empty() => t.to_vec(),
        _ => fm.tags,
    };
    let updated_at = match explicit_updated_at {
        Some(ts) if !ts.trim().is_empty() => Some(ts.trim().to_owned()),
        _ => fm.updated_at,
    };
    (
        MemoryTopicFrontmatter {
            description,
            tags,
            updated_at,
        },
        body,
    )
}

pub(crate) fn format_searchable_document_text(
    key: &str,
    frontmatter: &MemoryTopicFrontmatter,
    body: &str,
) -> String {
    let mut buf =
        String::with_capacity(key.len() + frontmatter.description.len() + body.len() + 64);
    buf.push_str(key);
    buf.push(' ');
    for tag in &frontmatter.tags {
        buf.push_str(tag);
        buf.push(' ');
    }
    buf.push_str(&frontmatter.description);
    buf.push('\n');
    buf.push_str(body);
    buf
}

pub(crate) fn build_searchable_document_text(topic: &IndexedMemoryTopic) -> String {
    format_searchable_document_text(&topic.key, &topic.frontmatter, &topic.body)
}

pub(crate) fn read_path_mtime(path: &Path) -> Option<SystemTime> {
    read_file_stamp(path).map(|(mtime, _)| mtime)
}

fn is_regular_non_symlink_file(path: &Path) -> bool {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => !meta.file_type().is_symlink() && meta.file_type().is_file(),
        Err(err) => {
            tracing::trace!(error = %err, path = %path.display(), "memory vault file metadata check failed");
            false
        }
    }
}

fn read_file_stamp(path: &Path) -> Option<(SystemTime, u64)> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) => {
            tracing::trace!(error = %err, path = %path.display(), "failed reading memory vault file stamp metadata");
            return None;
        }
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return None;
    }
    let mtime = match meta.modified() {
        Ok(t) => t,
        Err(err) => {
            tracing::trace!(error = %err, path = %path.display(), "failed reading memory vault file mtime");
            return None;
        }
    };
    Some((mtime, meta.len()))
}

fn read_memory_file_bounded(path: &Path) -> Option<String> {
    use std::io::Read as _;

    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(libc::O_NOFOLLOW);
    }
    let file = match options.open(path) {
        Ok(f) => f,
        Err(err) => {
            tracing::debug!(error = %err, path = %path.display(), "failed opening memory vault file");
            return None;
        }
    };
    let meta = match file.metadata() {
        Ok(m) => m,
        Err(err) => {
            tracing::debug!(error = %err, path = %path.display(), "failed reading opened memory file metadata");
            return None;
        }
    };
    if meta.len() > MAX_MEMORY_FILE_BYTES {
        tracing::warn!(
            path = %path.display(),
            bytes = meta.len(),
            max_bytes = MAX_MEMORY_FILE_BYTES,
            "skipping oversized memory vault topic file"
        );
        return None;
    }
    let mut raw_bytes = Vec::new();
    let mut limited = file.take(MAX_MEMORY_FILE_BYTES.saturating_add(1));
    if let Err(err) = limited.read_to_end(&mut raw_bytes) {
        tracing::debug!(error = %err, path = %path.display(), "failed reading bounded memory vault file");
        return None;
    }
    let exceeded_cap = match u64::try_from(raw_bytes.len()) {
        Ok(len_u64) => len_u64 > MAX_MEMORY_FILE_BYTES,
        Err(err) => {
            tracing::warn!(error = %err, path = %path.display(), "memory file byte count exceeded u64::MAX");
            true
        }
    };
    if exceeded_cap {
        tracing::warn!(
            path = %path.display(),
            max_bytes = MAX_MEMORY_FILE_BYTES,
            "memory vault topic file exceeded MAX_MEMORY_FILE_BYTES during read; skipping"
        );
        return None;
    }
    match String::from_utf8(raw_bytes) {
        Ok(text) => Some(text),
        Err(err) => {
            tracing::debug!(error = %err, path = %path.display(), "skipping non-UTF-8 memory vault file");
            None
        }
    }
}

fn discover_vault_md_files(vault_dir: &Path) -> Vec<PathBuf> {
    match std::fs::symlink_metadata(vault_dir) {
        Ok(meta) if !meta.file_type().is_symlink() && meta.file_type().is_dir() => {}
        Ok(_) => {
            tracing::debug!(path = %vault_dir.display(), "memory vault root is not a real directory; skipping");
            return Vec::new();
        }
        Err(err) => {
            tracing::trace!(error = %err, path = %vault_dir.display(), "memory vault root unavailable");
            return Vec::new();
        }
    }
    let mut stack = vec![vault_dir.to_path_buf()];
    let mut discovered_files: Vec<PathBuf> = Vec::new();
    while let Some(dir) = stack.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(rd) => rd,
            Err(err) => {
                tracing::debug!(error = %err, path = %dir.display(), "skipping unreadable memory vault directory");
                continue;
            }
        };
        for entry_res in entries {
            let entry = match entry_res {
                Ok(e) => e,
                Err(err) => {
                    tracing::debug!(error = %err, path = %dir.display(), "failed reading memory vault directory entry");
                    continue;
                }
            };
            let path = entry.path();
            let ft = match entry.file_type() {
                Ok(ft) => ft,
                Err(err) => {
                    tracing::debug!(error = %err, path = %path.display(), "failed reading memory vault entry file_type");
                    continue;
                }
            };
            if ft.is_symlink() {
                tracing::debug!(path = %path.display(), "skipping symlink inside memory vault");
                continue;
            }
            if ft.is_dir() {
                stack.push(path);
            } else if ft.is_file()
                && path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case(MEMORY_FILE_EXT_MD))
            {
                discovered_files.push(path);
            }
        }
    }
    discovered_files.sort();
    discovered_files
}

pub(crate) fn is_vault_snapshot_unchanged(
    vault_dir: &Path,
    cached_dir_mtime: Option<SystemTime>,
    cached_meta: &HashMap<PathBuf, (SystemTime, u64)>,
) -> bool {
    if !vault_dir.is_dir() {
        return false;
    }
    if read_path_mtime(vault_dir) != cached_dir_mtime {
        return false;
    }
    let discovered = discover_vault_md_files(vault_dir);
    discovered.len() == cached_meta.len()
        && discovered.iter().all(|path| {
            cached_meta
                .get(path)
                .is_some_and(|&expected| read_file_stamp(path) == Some(expected))
        })
}

pub(crate) struct VaultSyncPlan {
    pub(crate) dir_exists: bool,
    pub(crate) dir_mtime: Option<SystemTime>,
    pub(crate) live_files: HashSet<PathBuf>,
    pub(crate) live_slugs: HashSet<String>,
    pub(crate) updated_meta: Vec<(PathBuf, (SystemTime, u64))>,
    pub(crate) upserted_topics: Vec<(String, MemoryValue, IndexedMemoryTopic)>,
}

pub(crate) fn prepare_vault_sync_plan(
    vault_dir: &Path,
    cached_meta: &HashMap<PathBuf, (SystemTime, u64)>,
    existing_digests: &HashMap<String, String>,
    provider: Option<&Arc<dyn MemoryEmbeddingProvider>>,
) -> VaultSyncPlan {
    let dir_exists = vault_dir.is_dir();
    if !dir_exists {
        return VaultSyncPlan {
            dir_exists: false,
            dir_mtime: None,
            live_files: HashSet::new(),
            live_slugs: HashSet::new(),
            updated_meta: Vec::new(),
            upserted_topics: Vec::new(),
        };
    }
    let dir_mtime = read_path_mtime(vault_dir);
    let discovered_files = discover_vault_md_files(vault_dir);
    let mut live_files: HashSet<PathBuf> = HashSet::with_capacity(discovered_files.len());
    let mut live_slugs: HashSet<String> = HashSet::with_capacity(discovered_files.len());
    let mut updated_meta: Vec<(PathBuf, (SystemTime, u64))> = Vec::new();
    let mut upserted_topics: Vec<(String, MemoryValue, IndexedMemoryTopic)> = Vec::new();

    for file_path in discovered_files {
        let Ok(rel_to_vault) = file_path.strip_prefix(vault_dir) else {
            continue;
        };
        let slug = rel_to_vault
            .with_extension("")
            .to_string_lossy()
            .replace('\\', "/");
        if slug.is_empty() {
            continue;
        }
        live_files.insert(file_path.clone());
        live_slugs.insert(slug.clone());

        let file_stamp = read_file_stamp(&file_path);
        if let Some((_, file_len)) = file_stamp
            && file_len > MAX_MEMORY_FILE_BYTES
        {
            tracing::warn!(
                path = %file_path.display(),
                bytes = file_len,
                max_bytes = MAX_MEMORY_FILE_BYTES,
                "skipping oversized memory vault topic file during sync"
            );
            continue;
        }
        if let Some(stamp) = file_stamp
            && cached_meta.get(&file_path) == Some(&stamp)
            && existing_digests.contains_key(&slug)
        {
            continue;
        }
        let Some(raw_md) = read_memory_file_bounded(&file_path) else {
            continue;
        };
        if let Some(stamp) = read_file_stamp(&file_path).or(file_stamp) {
            updated_meta.push((file_path, stamp));
        }
        let new_digest = compute_sha256_hex(raw_md.as_bytes());
        if existing_digests
            .get(&slug)
            .is_some_and(|existing| *existing == new_digest)
        {
            continue;
        }
        let (fm, body) = flm_config::parse_memory_topic_markdown(&raw_md, &slug);
        let frontmatter = MemoryTopicFrontmatter {
            description: fm.description,
            tags: fm.tags,
            updated_at: fm.updated_at,
        };
        let rel_path = Some(format!(".flm/memory/{slug}.md"));
        let indexed = IndexedMemoryTopic::new(
            slug.clone(),
            rel_path,
            frontmatter,
            body.clone(),
            new_digest,
            provider,
        );
        upserted_topics.push((slug, MemoryValue::Text(body), indexed));
    }

    VaultSyncPlan {
        dir_exists: true,
        dir_mtime,
        live_files,
        live_slugs,
        updated_meta,
        upserted_topics,
    }
}

pub(crate) fn apply_vault_sync_plan(
    vault_dir: &Path,
    plan: VaultSyncPlan,
    entries_guard: &mut HashMap<String, MemoryValue>,
    topics_guard: &mut HashMap<String, IndexedMemoryTopic>,
    vault_file_meta: &mut HashMap<PathBuf, (SystemTime, u64)>,
) {
    vault_file_meta
        .retain(|path, _| plan.live_files.contains(path) || is_regular_non_symlink_file(path));
    for (path, stamp) in plan.updated_meta {
        vault_file_meta.insert(path, stamp);
    }

    let pruned_slugs: Vec<String> = topics_guard
        .iter()
        .filter(|(slug, topic)| {
            topic.relative_path.is_some()
                && !plan.live_slugs.contains(*slug)
                && !resolve_vault_topic_path(vault_dir, slug)
                    .is_some_and(|(_, p, _)| is_regular_non_symlink_file(&p))
        })
        .map(|(slug, _)| slug.clone())
        .collect();

    for slug in pruned_slugs {
        topics_guard.remove(&slug);
        entries_guard.remove(&slug);
    }

    for (slug, val, indexed) in plan.upserted_topics {
        entries_guard.insert(slug.clone(), val);
        topics_guard.insert(slug, indexed);
    }
}

pub(crate) type WrittenVaultFileMeta = (PathBuf, (SystemTime, u64));

pub(crate) type PreparedTopicWrite = (
    String,
    MemoryValue,
    IndexedMemoryTopic,
    Option<WrittenVaultFileMeta>,
);

pub(crate) fn prepare_topic_write(
    raw_key: &str,
    val: MemoryValue,
    description: Option<&str>,
    tags: Option<&[String]>,
    updated_at: Option<&str>,
    vault_opt: Option<&Path>,
    provider: Option<&Arc<dyn MemoryEmbeddingProvider>>,
) -> PreparedTopicWrite {
    let (frontmatter, body) =
        value_to_body_and_description(raw_key, &val, description, tags, updated_at);
    let mut relative_path: Option<String> = None;
    let mut canonical_key = raw_key.to_owned();
    let markdown_for_digest = format_topic_markdown(&frontmatter, &body);
    let mut written_file_meta: Option<WrittenVaultFileMeta> = None;

    if let Some(vault_dir) = vault_opt
        && let Some((slug, abs_path, rel_path)) = resolve_vault_topic_path(vault_dir, raw_key)
    {
        canonical_key = slug;
        relative_path = Some(rel_path);
        if let Some(parent) = abs_path.parent()
            && let Err(err) = std::fs::create_dir_all(parent)
        {
            tracing::warn!(path = %parent.display(), error = %err, "Failed creating memory vault directory");
        }
        if let Err(err) = std::fs::write(&abs_path, markdown_for_digest.as_bytes()) {
            tracing::warn!(path = %abs_path.display(), error = %err, "Failed writing memory topic file");
        } else {
            match std::fs::metadata(&abs_path) {
                Ok(meta) => match meta.modified() {
                    Ok(mtime) => {
                        written_file_meta = Some((abs_path, (mtime, meta.len())));
                    }
                    Err(err) => {
                        tracing::trace!(error = %err, "Failed reading mtime of written memory topic file");
                    }
                },
                Err(err) => {
                    tracing::trace!(error = %err, "Failed reading metadata of written memory topic file");
                }
            }
        }
    }

    let digest = compute_sha256_hex(markdown_for_digest.as_bytes());
    let stored_value = match &val {
        MemoryValue::Text(_) if vault_opt.is_some() => MemoryValue::Text(body.clone()),
        _ => val,
    };
    let indexed = IndexedMemoryTopic::new(
        canonical_key.clone(),
        relative_path,
        frontmatter,
        body,
        digest,
        provider,
    );
    (canonical_key, stored_value, indexed, written_file_meta)
}

fn make_snippet(body: &str, description: &str) -> String {
    let source = if body.trim().is_empty() {
        description.trim()
    } else {
        body.trim()
    };
    let single_line: String = source.split_whitespace().collect::<Vec<_>>().join(" ");
    if single_line.chars().count() <= MAX_SNIPPET_CHARS {
        single_line
    } else {
        let truncated: String = single_line.chars().take(MAX_SNIPPET_CHARS).collect();
        format!("{truncated}...")
    }
}

/// Executes hybrid Okapi BM25 ($`k_1` = 1.2, b = 0.75$) + dense cosine similarity RRF ($k = 60$)
/// search over `topics` (`L138.A.1`).
#[must_use]
// NOLINT: BM25 corpus statistics and document lengths are small bounded counts
#[expect(
    clippy::cast_precision_loss,
    reason = "BM25 corpus counts and document lengths fit within f32"
)]
pub(crate) fn rank_memory_topics_hybrid(
    topics: &HashMap<String, IndexedMemoryTopic>,
    query: &str,
    limit: usize,
    embedding_provider: Option<&Arc<dyn MemoryEmbeddingProvider>>,
) -> Vec<MemorySearchHit> {
    if topics.is_empty() || limit == 0 {
        return Vec::new();
    }

    let query_terms = tokenize_bm25_terms(query);
    let query_embedding = embedding_provider
        .and_then(|provider| provider.embed(query))
        .map(|v| l2_normalize_embedding(&v));

    let mut ordered_keys: Vec<&String> = topics.keys().collect();
    ordered_keys.sort();

    let n_docs = ordered_keys.len() as f32;
    let mut total_dl = 0_usize;
    for key in &ordered_keys {
        if let Some(topic) = topics.get(*key) {
            total_dl = total_dl.saturating_add(topic.doc_len);
        }
    }

    let avgdl = (total_dl as f32 / n_docs).max(1.0);

    let mut unique_query_terms: Vec<String> = Vec::new();
    for term in query_terms {
        if !unique_query_terms.contains(&term) {
            unique_query_terms.push(term);
        }
    }

    let query_idfs: Vec<(&str, f32)> = unique_query_terms
        .iter()
        .map(|q_term| {
            let df_count = ordered_keys
                .iter()
                .filter(|key| {
                    topics
                        .get(**key)
                        .is_some_and(|t| t.term_freqs.contains_key(q_term.as_str()))
                })
                .count();
            let df = df_count as f32;
            let idf = ((n_docs - df + 0.5) / (df + 0.5)).ln_1p();
            (q_term.as_str(), idf)
        })
        .collect();

    let mut bm25_scores: Vec<(usize, f32)> = Vec::with_capacity(ordered_keys.len());
    let mut cosine_scores: Vec<(usize, Option<f32>)> = Vec::with_capacity(ordered_keys.len());

    for (idx, key) in ordered_keys.iter().enumerate() {
        let mut score = 0.0_f32;
        if let Some(topic) = topics.get(*key) {
            let dl = topic.doc_len as f32;
            for &(q_term, idf) in &query_idfs {
                if let Some(&tf_usize) = topic.term_freqs.get(q_term) {
                    let tf = tf_usize as f32;
                    let denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * (dl / avgdl));
                    score += idf * ((tf * (BM25_K1 + 1.0)) / denom);
                }
            }
        }
        bm25_scores.push((idx, score));

        let cos = match (&query_embedding, topics.get(*key)) {
            (Some(q_vec), Some(topic)) => {
                let doc_vec = topic.normalized_embedding.clone().or_else(|| {
                    embedding_provider
                        .and_then(|p| p.embed(&build_searchable_document_text(topic)))
                        .map(|v| l2_normalize_embedding(&v))
                });
                doc_vec.map(|d_vec| cosine_similarity_normalized(q_vec, &d_vec))
            }
            _ => None,
        };
        cosine_scores.push((idx, cos));
    }

    fuse_and_sort_memory_hits(topics, &ordered_keys, &bm25_scores, &cosine_scores, limit)
}

fn fuse_and_sort_memory_hits(
    topics: &HashMap<String, IndexedMemoryTopic>,
    ordered_keys: &[&String],
    bm25_scores: &[(usize, f32)],
    cosine_scores: &[(usize, Option<f32>)],
    limit: usize,
) -> Vec<MemorySearchHit> {
    let mut bm25_order: Vec<(usize, f32)> = bm25_scores
        .iter()
        .copied()
        .filter(|&(_, s)| s > 0.0)
        .collect();
    bm25_order.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| ordered_keys.get(a.0).cmp(&ordered_keys.get(b.0)))
    });
    let mut bm25_rank_by_idx: HashMap<usize, usize> = HashMap::with_capacity(bm25_order.len());
    for (rank_zero, &(doc_idx, _)) in bm25_order.iter().enumerate() {
        bm25_rank_by_idx.insert(doc_idx, rank_zero + 1);
    }

    let mut cosine_order: Vec<(usize, f32)> = cosine_scores
        .iter()
        .filter_map(|&(idx, maybe_c)| match maybe_c {
            Some(c) if c > MIN_SEMANTIC_COSINE_THRESHOLD => Some((idx, c)),
            _ => None,
        })
        .collect();
    cosine_order.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| ordered_keys.get(a.0).cmp(&ordered_keys.get(b.0)))
    });
    let mut cosine_rank_by_idx: HashMap<usize, usize> = HashMap::with_capacity(cosine_order.len());
    for (rank_zero, &(doc_idx, _)) in cosine_order.iter().enumerate() {
        cosine_rank_by_idx.insert(doc_idx, rank_zero + 1);
    }

    let mut hits: Vec<MemorySearchHit> = Vec::new();
    for (idx, key) in ordered_keys.iter().enumerate() {
        let bm25_rank = bm25_rank_by_idx.get(&idx).copied();
        let cosine_rank = cosine_rank_by_idx.get(&idx).copied();
        if bm25_rank.is_none() && cosine_rank.is_none() {
            continue;
        }
        let rrf_score = compute_rrf_score(bm25_rank, cosine_rank);
        if let Some(topic) = topics.get(*key) {
            hits.push(MemorySearchHit {
                key: topic.key.clone(),
                relative_path: topic.relative_path.clone(),
                description: topic.frontmatter.description.clone(),
                snippet: make_snippet(&topic.body, &topic.frontmatter.description),
                bm25_score: bm25_scores.get(idx).map_or(0.0, |&(_, s)| s),
                cosine_score: cosine_scores.get(idx).and_then(|&(_, c)| c),
                rrf_score,
            });
        }
    }

    hits.sort_by(|a, b| {
        b.rrf_score
            .total_cmp(&a.rrf_score)
            .then_with(|| b.bm25_score.total_cmp(&a.bm25_score))
            .then_with(|| {
                b.cosine_score
                    .unwrap_or(-1.0)
                    .total_cmp(&a.cosine_score.unwrap_or(-1.0))
            })
            .then_with(|| a.key.cmp(&b.key))
    });
    hits.truncate(limit.clamp(1, MAX_MEMORY_SEARCH_LIMIT));
    hits
}

/// Strongly typed arguments for the `memory_search` tool (`L138.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MemorySearchArgs {
    /// Natural-language or keyword search `query` matched via hybrid BM25 + dense cosine RRF.
    pub query: String,
    /// Maximum number of ranked hits to return (default `10`, max `50`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
}

/// Strongly typed response returned by `memory_search` (`L138.A.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MemorySearchResult {
    /// Original search query string.
    pub query: String,
    /// Ranked memory search hits ordered by descending `rrf_score`.
    pub hits: Vec<MemorySearchHit>,
    /// Number of hits returned.
    pub total_matches: usize,
}

/// Built-in tool (`memory_search`) for searching the Markdown memory vault and session memory
/// via hybrid Okapi BM25 ($`k_1` = 1.2, b = 0.75$) and dense cosine similarity RRF ($k = 60$, `L138.A.1`).
#[derive(Debug, Clone)]
pub struct MemorySearchTool {
    spec: ToolSpec,
    store: MemoryStore,
}

impl MemorySearchTool {
    /// Creates a new [`MemorySearchTool`] backed by `store`.
    #[must_use]
    pub fn new(store: MemoryStore) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_memory_search_description(),
        );
        Self { spec, store }
    }

    /// Returns a reference to the underlying [`MemoryStore`].
    #[must_use]
    pub const fn store(&self) -> &MemoryStore {
        &self.store
    }
}

impl llm_tool::RustTool for MemorySearchTool {
    type Params = MemorySearchArgs;
    const NAME: &'static str = TOOL_NAME_MEMORY_SEARCH;
    const DESCRIPTION: &'static str = MEMORY_SEARCH_DESCRIPTION;
    const EFFECT: llm_tool::ToolEffect = llm_tool::ToolEffect::ReadOnly;
    const IDEMPOTENT: bool = true;
    const PROVENANCE: llm_tool::ToolProvenance = llm_tool::ToolProvenance::WorkspaceLocal;
    const SANITIZE_OUTPUT: bool = true;
    const OUTPUT_SANITIZATION: llm_tool::OutputSanitization =
        llm_tool::OutputSanitization::SanitizeTokens;

    fn description(&self) -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Owned(crate::prompts::render_tool_memory_search_description())
    }

    fn call(
        &self,
        params: Self::Params,
        _ctx: &llm_tool::ToolContext,
    ) -> impl Future<Output = Result<llm_tool::ToolOutput, llm_tool::ToolError>> + Send {
        let limit = params
            .limit
            .unwrap_or(DEFAULT_MEMORY_SEARCH_LIMIT)
            .clamp(1, MAX_MEMORY_SEARCH_LIMIT);
        let hits = self.store.search(&params.query, limit);
        let total_matches = hits.len();
        let res = MemorySearchResult {
            query: params.query,
            hits,
            total_matches,
        };
        let out = serde_json::to_string(&res)
            .map(llm_tool::ToolOutput::from)
            .map_err(|err| llm_tool::ToolError::new(format!("serialization failed: {err}")));
        std::future::ready(out)
    }
}

impl Tool for MemorySearchTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed = MemorySearchArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
            name: self.name().clone(),
            reason: format!("invalid arguments for memory_search: {err}"),
        })?;
        let limit = parsed
            .limit
            .unwrap_or(DEFAULT_MEMORY_SEARCH_LIMIT)
            .clamp(1, MAX_MEMORY_SEARCH_LIMIT);
        let hits = self.store.search(&parsed.query, limit);
        let total_matches = hits.len();
        let res = MemorySearchResult {
            query: parsed.query,
            hits,
            total_matches,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing memory_search result: {err}"),
        })
    }
}
