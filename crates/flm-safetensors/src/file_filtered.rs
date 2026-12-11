//! Filtered partial-disk sharded `SafeTensors` selection and opening.
//!
//! Enables multi-phone layer-range workers and thin coordinators to inspect
//! `model.safetensors.index.json`, select only the shard filenames containing required tensors,
//! and map those shards without requiring unselected shard files to exist on local storage.

use std::collections::{BTreeMap, BTreeSet};
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

use flm_common::{Error, Result};
use serde::Deserialize;

use crate::file::{SafeTensors, is_valid_shard_filename};
#[cfg(not(target_arch = "wasm32"))]
use crate::{
    file::{FILE_MODEL_SAFETENSORS, FILE_SAFETENSORS_INDEX},
    header::MAX_HEADER_BYTES,
    source::{
        ByteSource, FilePreadSource, default_pread_cache_budget_bytes, open_file_source,
        should_prefer_pread_for_bytes,
    },
};

const META_KEY_TOTAL_SIZE: &str = "total_size";
#[cfg(not(target_arch = "wasm32"))]
const SAFETENSORS_INDEX_SUFFIX: &str = ".safetensors.index.json";
#[cfg(not(target_arch = "wasm32"))]
const CURRENT_DIR_PATH: &str = ".";

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum IndexMetadataScalar {
    Unsigned(u64),
    Signed(i64),
    Float(f64),
    Bool(bool),
    Text(String),
    Other(serde::de::IgnoredAny),
}

impl IndexMetadataScalar {
    fn as_total_size_u64(&self) -> Option<u64> {
        match self {
            Self::Unsigned(bytes) => Some(*bytes),
            Self::Signed(bytes) => match u64::try_from(*bytes) {
                Ok(val) => Some(val),
                Err(err) => {
                    tracing::debug!(value = *bytes, error = %err, "negative metadata.total_size in safetensors index");
                    None
                }
            },
            Self::Text(raw) => match raw.trim().parse::<u64>() {
                Ok(val) => Some(val),
                Err(err) => {
                    tracing::debug!(value = %raw, error = %err, "non-u64 metadata.total_size string in safetensors index");
                    None
                }
            },
            Self::Float(val) => {
                tracing::debug!(
                    value = *val,
                    "ignoring non-integer float metadata.total_size in safetensors index"
                );
                None
            }
            Self::Bool(flag) => {
                tracing::debug!(
                    value = *flag,
                    "ignoring boolean metadata.total_size in safetensors index"
                );
                None
            }
            Self::Other(_) => {
                tracing::debug!("ignoring non-numeric metadata.total_size in safetensors index");
                None
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn to_header_string(&self) -> Option<String> {
        match self {
            Self::Unsigned(v) => Some(v.to_string()),
            Self::Signed(v) => Some(v.to_string()),
            Self::Float(v) => Some(v.to_string()),
            Self::Bool(v) => Some(v.to_string()),
            Self::Text(s) => Some(s.clone()),
            Self::Other(_) => None,
        }
    }
}

#[derive(Debug, Deserialize)]
struct ParsedSafetensorsIndex {
    #[serde(default)]
    metadata: BTreeMap<String, IndexMetadataScalar>,
    weight_map: BTreeMap<String, String>,
}

/// Summary of shard files selected from a `model.safetensors.index.json` manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectedSafetensorsShards {
    /// Sorted, deduplicated shard filenames containing at least one matched tensor.
    pub shard_files: Vec<String>,
    /// Number of tensors in `weight_map` where `keep_tensor` returned `true`.
    pub matched_tensor_count: usize,
    /// Total number of tensors listed in `weight_map`.
    pub total_tensor_count: usize,
    /// Optional whole-checkpoint `metadata.total_size` in bytes from the index manifest.
    pub total_size_bytes_metadata: Option<u64>,
}

fn select_from_parsed_index<F: FnMut(&str) -> bool>(
    index: &ParsedSafetensorsIndex,
    mut keep_tensor: F,
) -> Result<SelectedSafetensorsShards> {
    if index.weight_map.is_empty() {
        return Err(Error::Header(
            "Safetensors index contains no shards in weight_map".to_owned(),
        ));
    }

    let mut unique_selected = BTreeSet::new();
    let mut matched_tensor_count = 0usize;
    for (tensor_name, shard_name) in &index.weight_map {
        if !is_valid_shard_filename(shard_name) {
            return Err(Error::Header(format!(
                "Invalid shard filename in index: '{shard_name}'"
            )));
        }
        if keep_tensor(tensor_name) {
            matched_tensor_count += 1;
            unique_selected.insert(shard_name.clone());
        }
    }

    let total_size_bytes_metadata = index
        .metadata
        .get(META_KEY_TOTAL_SIZE)
        .and_then(IndexMetadataScalar::as_total_size_u64);

    Ok(SelectedSafetensorsShards {
        shard_files: unique_selected.into_iter().collect(),
        matched_tensor_count,
        total_tensor_count: index.weight_map.len(),
        total_size_bytes_metadata,
    })
}

/// Parse `model.safetensors.index.json` text and return the sorted, deduplicated shard filenames
/// containing at least one tensor where `keep_tensor(tensor_name)` returns `true`.
///
/// Validates every shard filename against path traversal (`..`, path separators, drive colons,
/// and NUL bytes) without touching the filesystem.
///
/// # Errors
/// Returns [`Error::Header`] if `index_json` is malformed, `weight_map` is empty, or any shard
/// filename violates single-segment filename rules.
pub fn select_safetensors_shards<F: FnMut(&str) -> bool>(
    index_json: &str,
    keep_tensor: F,
) -> Result<SelectedSafetensorsShards> {
    let parsed: ParsedSafetensorsIndex = serde_json::from_str(index_json)
        .map_err(|err| Error::Header(format!("Failed to parse safetensors index JSON: {err}")))?;
    select_from_parsed_index(&parsed, keep_tensor)
}

#[cfg(not(target_arch = "wasm32"))]
fn read_bounded_index_file(index_path: &Path) -> Result<ParsedSafetensorsIndex> {
    use std::io::Read as _;

    let index_meta = std::fs::symlink_metadata(index_path)?;
    if index_meta.file_type().is_symlink() {
        return Err(Error::Header(format!(
            "Refusing to open symlinked safetensors index: {}",
            index_path.display()
        )));
    }
    if !index_meta.file_type().is_file() {
        return Err(Error::Header(format!(
            "Safetensors index is not a regular file: {}",
            index_path.display()
        )));
    }
    let max_index_bytes = MAX_HEADER_BYTES as u64;
    if index_meta.len() > max_index_bytes {
        return Err(Error::Header(format!(
            "Safetensors index {} size ({} bytes) exceeds maximum ({MAX_HEADER_BYTES} bytes)",
            index_path.display(),
            index_meta.len()
        )));
    }

    let index_file = std::fs::File::open(index_path)?;
    let initial_cap = usize::try_from(index_meta.len().min(max_index_bytes)).map_err(|err| {
        Error::Header(format!(
            "Safetensors index {} size exceeds usize: {err}",
            index_path.display()
        ))
    })?;
    let mut index_bytes = Vec::with_capacity(initial_cap);
    index_file
        .take(max_index_bytes.saturating_add(1))
        .read_to_end(&mut index_bytes)?;
    if index_bytes.len() > MAX_HEADER_BYTES {
        return Err(Error::Header(format!(
            "Safetensors index {} exceeded maximum ({MAX_HEADER_BYTES} bytes) during read",
            index_path.display()
        )));
    }

    serde_json::from_slice(&index_bytes).map_err(|err| {
        Error::Header(format!(
            "Failed to parse safetensors index {}: {err}",
            index_path.display()
        ))
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn verify_selected_shard_entries(
    base_dir: &Path,
    shard_files: &[String],
) -> Result<(Vec<(PathBuf, u64)>, u64)> {
    let canonical_base_dir = base_dir.canonicalize()?;
    let mut entries = Vec::with_capacity(shard_files.len());
    let mut total_bytes = 0u64;

    for shard_name in shard_files {
        let shard_path = base_dir.join(shard_name);
        let shard_meta = std::fs::symlink_metadata(&shard_path)?;
        if shard_meta.file_type().is_symlink() {
            return Err(Error::Header(format!(
                "Refusing to open symlinked safetensors shard: '{}'",
                shard_path.display()
            )));
        }
        if !shard_meta.file_type().is_file() {
            return Err(Error::Header(format!(
                "Safetensors shard is not a regular file: '{}'",
                shard_path.display()
            )));
        }
        let canonical_shard = shard_path.canonicalize()?;
        if !canonical_shard.starts_with(&canonical_base_dir)
            || canonical_shard.parent() != Some(canonical_base_dir.as_path())
        {
            return Err(Error::Header(format!(
                "Safetensors shard '{}' escapes base directory '{}'",
                shard_path.display(),
                canonical_base_dir.display()
            )));
        }
        let shard_len = shard_meta.len();
        total_bytes = total_bytes.saturating_add(shard_len);
        entries.push((shard_path, shard_len));
    }

    Ok((entries, total_bytes))
}

#[cfg(not(target_arch = "wasm32"))]
fn open_selected_shard_sources(
    shard_entries: &[(PathBuf, u64)],
    total_selected_bytes: u64,
) -> Result<Vec<Box<dyn ByteSource>>> {
    let prefer_pread = should_prefer_pread_for_bytes(total_selected_bytes);
    let mut remaining_cache_budget = if prefer_pread {
        default_pread_cache_budget_bytes()
    } else {
        0
    };
    if prefer_pread {
        tracing::info!(
            selected_shards = shard_entries.len(),
            total_selected_bytes,
            pread_cache_budget_bytes = remaining_cache_budget,
            "opening filtered safetensors shards via positional-read (pread) source"
        );
    }

    let mut sources: Vec<Box<dyn ByteSource>> = Vec::with_capacity(shard_entries.len());
    for (shard_path, shard_len) in shard_entries {
        if prefer_pread {
            let shard_cutoff = remaining_cache_budget.min(*shard_len);
            remaining_cache_budget = remaining_cache_budget.saturating_sub(shard_cutoff);
            sources.push(Box::new(FilePreadSource::open_with_cache_budget(
                shard_path,
                shard_cutoff,
            )?));
        } else {
            sources.push(open_file_source(shard_path)?);
        }
    }
    Ok(sources)
}

impl SafeTensors {
    /// Open a single-file or sharded safetensors archive, mapping only shard files required by
    /// `keep_tensor` when opening a multi-shard `model.safetensors.index.json` checkpoint.
    ///
    /// For single-file `model.safetensors` archives, delegates directly to [`Self::open`].
    /// For sharded checkpoints, unreferenced `.safetensors` shard files are never touched and
    /// need not exist on local storage.
    ///
    /// # Errors
    /// Returns [`Error::Io`], [`Error::Header`], or [`Error::Tensor`] if the index or any
    /// required shard is missing, symlinked, or malformed, or if zero tensors match `keep_tensor`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open_filtered<F: FnMut(&str) -> bool>(
        path: impl AsRef<Path>,
        keep_tensor: F,
    ) -> Result<Self> {
        let path = path.as_ref();
        if path.is_dir() {
            let single = path.join(FILE_MODEL_SAFETENSORS);
            if single.exists() {
                return Self::open(&single);
            }
            let index = path.join(FILE_SAFETENSORS_INDEX);
            if index.exists() {
                return Self::open_sharded_filtered(&index, keep_tensor);
            }
        }
        if path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|name| name.ends_with(SAFETENSORS_INDEX_SUFFIX))
        {
            return Self::open_sharded_filtered(path, keep_tensor);
        }
        if !path.exists()
            && path.file_name().and_then(|s| s.to_str()) == Some(FILE_MODEL_SAFETENSORS)
        {
            let index = path.with_file_name(FILE_SAFETENSORS_INDEX);
            if index.exists() {
                return Self::open_sharded_filtered(&index, keep_tensor);
            }
        }
        Self::open(path)
    }

    /// Open only the shard files of a sharded `model.safetensors.index.json` checkpoint that
    /// contain at least one tensor where `keep_tensor(tensor_name)` returns `true`.
    ///
    /// Unselected shard files are skipped without touching the filesystem, allowing layer-range
    /// worker phones to load directly from partial-disk shard subsets while still failing loudly
    /// if any required shard is absent, symlinked, or corrupt.
    ///
    /// # Errors
    /// Returns [`Error::Io`], [`Error::Header`], or [`Error::Tensor`] if the index cannot be
    /// parsed, no shards match `keep_tensor`, or any required shard fails validation or mapping.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open_sharded_filtered<F: FnMut(&str) -> bool>(
        index_path: impl AsRef<Path>,
        keep_tensor: F,
    ) -> Result<Self> {
        let index_path = index_path.as_ref();
        let base_dir = match index_path.parent() {
            Some(parent) if parent.as_os_str().is_empty() => Path::new(CURRENT_DIR_PATH),
            Some(parent) => parent,
            None => {
                return Err(Error::Header(format!(
                    "Index path {} has no parent directory",
                    index_path.display()
                )));
            }
        };

        let parsed = read_bounded_index_file(index_path)?;
        let selected = select_from_parsed_index(&parsed, keep_tensor)?;
        if selected.shard_files.is_empty() {
            return Err(Error::Header(format!(
                "Filtered safetensors index {} matched 0 of {} tensors; no shards selected",
                index_path.display(),
                selected.total_tensor_count
            )));
        }

        let (shard_entries, total_selected_bytes) =
            verify_selected_shard_entries(base_dir, &selected.shard_files)?;
        tracing::debug!(
            selected_shards = shard_entries.len(),
            matched_tensors = selected.matched_tensor_count,
            total_tensors = selected.total_tensor_count,
            total_selected_bytes,
            "mapping partial-disk filtered safetensors shard subset"
        );
        let sources = open_selected_shard_sources(&shard_entries, total_selected_bytes)?;

        let mut unified_metadata = BTreeMap::new();
        for (key, val) in &parsed.metadata {
            if let Some(rendered) = val.to_header_string() {
                unified_metadata.insert(key.clone(), rendered);
            }
        }

        let archive = Self::from_sharded_sources(sources, unified_metadata)?;
        let selected_set: BTreeSet<&str> =
            selected.shard_files.iter().map(String::as_str).collect();
        for (tensor_name, shard_name) in &parsed.weight_map {
            if selected_set.contains(shard_name.as_str()) && archive.desc(tensor_name).is_none() {
                return Err(Error::Header(format!(
                    "Safetensors shard '{shard_name}' missing indexed tensor '{tensor_name}'"
                )));
            }
        }
        Ok(archive)
    }
}
