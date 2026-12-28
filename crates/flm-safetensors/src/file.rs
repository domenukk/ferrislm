//! `SafeTensors` file mapping, streaming, and zero-copy byte slice extraction.

#[cfg(not(target_arch = "wasm32"))]
use std::collections::BTreeSet;
use std::{collections::BTreeMap, ops::Range, path::Path};

use flm_common::{Error, Result, TensorDesc};
#[cfg(not(target_arch = "wasm32"))]
use memmap2::Mmap;

#[cfg(not(target_arch = "wasm32"))]
use crate::source::{MmapSource, open_file_source};
use crate::{
    advise::Advice,
    header::{Header, MAX_HEADER_BYTES},
    source::{ByteSource, ShardedSource, SliceSource},
};

/// Standard single-file safetensors filename.
pub const FILE_MODEL_SAFETENSORS: &str = "model.safetensors";

/// Standard sharded safetensors index filename.
pub const FILE_SAFETENSORS_INDEX: &str = "model.safetensors.index.json";

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, serde::Deserialize)]
struct SafetensorsIndex {
    #[serde(default)]
    metadata: BTreeMap<String, serde_json::Value>,
    weight_map: BTreeMap<String, String>,
}

pub(crate) fn is_valid_shard_filename(shard_name: &str) -> bool {
    if shard_name.is_empty()
        || shard_name.contains('\\')
        || shard_name.contains(':')
        || shard_name.contains('\0')
    {
        return false;
    }
    let mut comps = Path::new(shard_name).components();
    matches!(
        (comps.next(), comps.next()),
        (Some(std::path::Component::Normal(seg)), None) if seg == std::ffi::OsStr::new(shard_name)
    )
}

/// Multi-shard safetensors archive alias for [`SafeTensors`].
pub type ShardedSafeTensors = SafeTensors;

/// A mapped or streamed safetensors archive offering zero-copy tensor access.
#[derive(Debug)]
pub struct SafeTensors {
    source: Box<dyn ByteSource>,
    header: Header,
}

impl SafeTensors {
    /// Check whether a directory contains a single-file (`model.safetensors`) or sharded
    /// (`model.safetensors.index.json`) safetensors checkpoint.
    #[must_use]
    pub fn has_weights_in_dir(dir: impl AsRef<Path>) -> bool {
        let dir = dir.as_ref();
        dir.join(FILE_MODEL_SAFETENSORS).exists() || dir.join(FILE_SAFETENSORS_INDEX).exists()
    }

    /// Open and memory-map a safetensors file or sharded archive from the filesystem.
    ///
    /// If `path` is a directory or points to a missing `model.safetensors` alongside an existing
    /// `model.safetensors.index.json`, automatically memory-maps all shards as a unified archive.
    ///
    /// # Errors
    /// Returns `Error::Io` on filesystem failure or `Error::Header` on parse/validation failure.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if path.is_dir() {
            let single = path.join(FILE_MODEL_SAFETENSORS);
            if single.exists() {
                return Self::from_source(open_file_source(&single)?);
            }
            let index = path.join(FILE_SAFETENSORS_INDEX);
            if index.exists() {
                return Self::open_sharded(&index);
            }
        }
        if path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.ends_with(".safetensors.index.json"))
        {
            return Self::open_sharded(path);
        }
        if !path.exists()
            && path.file_name().and_then(|s| s.to_str()) == Some(FILE_MODEL_SAFETENSORS)
        {
            let index = path.with_file_name(FILE_SAFETENSORS_INDEX);
            if index.exists() {
                return Self::open_sharded(&index);
            }
        }
        Self::from_source(open_file_source(path)?)
    }

    /// Filesystem `mmap` opening is unsupported on `wasm32-unknown-unknown`; use [`Self::from_byte_source`].
    ///
    /// # Errors
    /// Always returns `Error::Header` on `wasm32`.
    #[cfg(target_arch = "wasm32")]
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Err(Error::Header(format!(
            "SafeTensors::open('{}') is unsupported on wasm32; use SafeTensors::from_byte_source",
            path.as_ref().display()
        )))
    }

    /// Open a sharded safetensors archive described by a `model.safetensors.index.json` file.
    ///
    /// # Errors
    /// Returns `Error::Io`, `Error::Header`, or `Error::Tensor` if any shard cannot be opened or validated.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open_sharded(index_path: impl AsRef<Path>) -> Result<Self> {
        use std::io::Read as _;

        let index_path = index_path.as_ref();
        let base_dir = match index_path.parent() {
            Some(p) if p.as_os_str().is_empty() => Path::new("."),
            Some(p) => p,
            None => {
                return Err(Error::Header(format!(
                    "Index path {} has no parent directory",
                    index_path.display()
                )));
            }
        };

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
        let initial_cap =
            usize::try_from(index_meta.len().min(max_index_bytes)).map_err(|err| {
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

        let index: SafetensorsIndex = serde_json::from_slice(&index_bytes).map_err(|err| {
            Error::Header(format!(
                "Failed to parse safetensors index {}: {err}",
                index_path.display()
            ))
        })?;

        let mut unique_shards = BTreeSet::new();
        for shard_name in index.weight_map.values() {
            if !is_valid_shard_filename(shard_name) {
                return Err(Error::Header(format!(
                    "Invalid shard filename in index: '{shard_name}'"
                )));
            }
            unique_shards.insert(shard_name.clone());
        }
        if unique_shards.is_empty() {
            return Err(Error::Header(
                "Safetensors index contains no shards in weight_map".to_owned(),
            ));
        }

        let canonical_base_dir = base_dir.canonicalize()?;
        let mut shard_entries = Vec::with_capacity(unique_shards.len());
        let mut total_checkpoint_bytes = 0u64;
        for shard_name in &unique_shards {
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
            total_checkpoint_bytes = total_checkpoint_bytes.saturating_add(shard_len);
            shard_entries.push((shard_path, shard_len));
        }

        let prefer_pread = crate::source::should_prefer_pread_for_bytes(total_checkpoint_bytes);
        let mut remaining_cache_budget = if prefer_pread {
            crate::source::default_pread_cache_budget_bytes()
        } else {
            0
        };
        if prefer_pread {
            tracing::info!(
                shards = shard_entries.len(),
                total_checkpoint_bytes,
                pread_cache_budget_bytes = remaining_cache_budget,
                "opening sharded safetensors via positional-read (pread) source for constrained memory/VA budget"
            );
        }

        let mut sources: Vec<Box<dyn ByteSource>> = Vec::with_capacity(shard_entries.len());
        for (shard_path, shard_len) in &shard_entries {
            if prefer_pread {
                let shard_cutoff = remaining_cache_budget.min(*shard_len);
                remaining_cache_budget = remaining_cache_budget.saturating_sub(shard_cutoff);
                sources.push(Box::new(
                    crate::source::FilePreadSource::open_with_cache_budget(
                        shard_path,
                        shard_cutoff,
                    )?,
                ));
            } else {
                sources.push(open_file_source(shard_path)?);
            }
        }

        let mut unified_metadata = BTreeMap::new();
        for (key, val) in index.metadata {
            if let Some(s) = val.as_str() {
                unified_metadata.insert(key, s.to_owned());
            } else {
                unified_metadata.insert(key, val.to_string());
            }
        }

        Self::from_sharded_sources(sources, unified_metadata)
    }

    fn build_from_sharded_source<S: ByteSource + 'static>(
        sharded_source: ShardedSource<S>,
        shard_headers: Vec<Header>,
        base_offsets: &[u64],
        mut unified_metadata: BTreeMap<String, String>,
    ) -> Result<Self> {
        let mut unified_tensors = BTreeMap::new();
        let mut unified_tensor_infos = BTreeMap::new();

        for (shard_header, &virtual_base_u64) in shard_headers.into_iter().zip(base_offsets) {
            for (k, v) in shard_header.metadata {
                unified_metadata.entry(k).or_insert(v);
            }
            let shard_payload_base_u64 = shard_header.payload_base_u64;
            for (tensor_name, mut info) in shard_header.tensor_infos {
                // A shard-local alias may stand in for a tensor another shard declares, so aliases
                // are derived again below from the complete set of declared tensors.
                if shard_header.aliases.contains(&tensor_name) {
                    continue;
                }
                let abs_start_u64 = virtual_base_u64
                    .checked_add(shard_payload_base_u64)
                    .and_then(|b| b.checked_add(info.data_offsets.0))
                    .ok_or_else(|| {
                        Error::Tensor(format!("Start offset overflow for tensor '{tensor_name}'"))
                    })?;
                let abs_end_u64 = virtual_base_u64
                    .checked_add(shard_payload_base_u64)
                    .and_then(|b| b.checked_add(info.data_offsets.1))
                    .ok_or_else(|| {
                        Error::Tensor(format!("End offset overflow for tensor '{tensor_name}'"))
                    })?;
                let slice_len_u64 = abs_end_u64.saturating_sub(abs_start_u64);
                let slice_len = usize::try_from(slice_len_u64).map_err(|err| {
                    Error::Tensor(format!(
                        "Tensor '{tensor_name}' slice length {slice_len_u64} exceeds usize: {err}"
                    ))
                })?;
                let expected_bytes = info.byte_size()?;
                if slice_len != expected_bytes {
                    return Err(Error::Tensor(format!(
                        "Tensor '{tensor_name}' slice length {slice_len} != expected {expected_bytes}"
                    )));
                }
                info.data_offsets = (abs_start_u64, abs_end_u64);
                let desc = info.to_tensor_desc();
                unified_tensor_infos.insert(tensor_name.clone(), info);
                unified_tensors.insert(tensor_name, desc);
            }
        }

        let aliases = Header::populate_all_aliases(&mut unified_tensors, &mut unified_tensor_infos);

        let header = Header {
            metadata: unified_metadata,
            tensors: unified_tensors,
            tensor_infos: unified_tensor_infos,
            header_len: 0,
            payload_base: 0,
            payload_base_u64: 0,
            aliases,
        };

        Ok(Self {
            source: Box::new(sharded_source),
            header,
        })
    }

    /// Construct a unified multi-shard [`SafeTensors`] archive from ordered shard [`ByteSource`]s
    /// using pure 64-bit (`u64`) virtual base offset arithmetic (never truncating `virtual_base_u64`
    /// to 32-bit `usize` on `wasm32-unknown-unknown`).
    ///
    /// # Errors
    /// Returns `Error::Header` or `Error::Tensor` if any shard header is invalid or an offset overflows `u64`.
    pub fn from_sharded_sources<S: ByteSource + 'static>(
        sources: Vec<S>,
        unified_metadata: BTreeMap<String, String>,
    ) -> Result<Self> {
        if sources.is_empty() {
            return Err(Error::Header(
                "Cannot build sharded SafeTensors from empty shard list".to_owned(),
            ));
        }

        let mut shard_headers = Vec::with_capacity(sources.len());
        for src in &sources {
            let total_len = src.len_u64();
            let header = if let Some(slice) = src.as_slice() {
                Header::parse_with_u64_len(slice, total_len)?
            } else {
                Self::parse_header_from_source(src, total_len)?
            };
            shard_headers.push(header);
        }

        let (sharded_source, base_offsets) = ShardedSource::new(sources);
        Self::build_from_sharded_source(
            sharded_source,
            shard_headers,
            &base_offsets,
            unified_metadata,
        )
    }

    /// Construct a multi-shard `SafeTensors` archive from explicit `(virtual_base_offset, shard_source)` pairs.
    ///
    /// # Errors
    /// Returns `Error::Header` or `Error::Tensor` if any shard header is invalid or an offset overflows `u64`.
    pub fn from_virtual_sharded_sources<S: ByteSource + 'static>(
        virtual_sources: Vec<(u64, S)>,
        unified_metadata: BTreeMap<String, String>,
    ) -> Result<Self> {
        if virtual_sources.is_empty() {
            return Err(Error::Header(
                "Cannot build sharded SafeTensors from empty shard list".to_owned(),
            ));
        }

        let mut shard_headers = Vec::with_capacity(virtual_sources.len());
        for (_base, src) in &virtual_sources {
            let total_len = src.len_u64();
            let header = if let Some(slice) = src.as_slice() {
                Header::parse_with_u64_len(slice, total_len)?
            } else {
                Self::parse_header_from_source(src, total_len)?
            };
            shard_headers.push(header);
        }

        let (sharded_source, base_offsets) = ShardedSource::from_virtual_shards(virtual_sources)?;
        Self::build_from_sharded_source(
            sharded_source,
            shard_headers,
            &base_offsets,
            unified_metadata,
        )
    }

    /// Construct a `SafeTensors` instance from an existing read-only memory map.
    ///
    /// # Errors
    /// Returns `Error::Header` if header parsing or validation fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_mmap(mmap: Mmap, total_file_len: usize) -> Result<Self> {
        let len_u64 = u64::try_from(total_file_len)
            .map_err(|err| Error::Header(format!("File size conversion failed: {err}")))?;
        let source = MmapSource::from_mmap(mmap, len_u64);
        Self::from_source(Box::new(source))
    }

    /// Construct a `SafeTensors` instance from an in-memory byte buffer.
    ///
    /// # Errors
    /// Returns `Error::Header` if header parsing or validation fails.
    pub fn from_bytes(bytes: impl AsRef<[u8]>) -> Result<Self> {
        let source = SliceSource::from_slice(bytes.as_ref());
        Self::from_source(Box::new(source))
    }

    /// Construct a `SafeTensors` instance from a shared [`ByteSource`] (`Arc<dyn ByteSource>`).
    ///
    /// # Errors
    /// Returns `Error::Header` or `Error::Tensor` if header parsing or validation fails.
    pub fn from_byte_source(source: std::sync::Arc<dyn ByteSource>) -> Result<Self> {
        Self::from_source(Box::new(source))
    }

    /// Construct a `SafeTensors` instance from any [`ByteSource`].
    ///
    /// If the source is not directly memory-mapped, reads the prefix 8 bytes plus header JSON
    /// into a bounded buffer to parse metadata without loading all weights into memory.
    ///
    /// # Errors
    /// Returns `Error::Header` or `Error::Tensor` if header parsing or validation fails.
    pub fn from_source(source: Box<dyn ByteSource>) -> Result<Self> {
        let total_file_len = source.len_u64();
        let header = if let Some(slice) = source.as_slice() {
            Header::parse_with_u64_len(slice, total_file_len)?
        } else {
            Self::parse_header_from_source(source.as_ref(), total_file_len)?
        };
        Ok(Self { source, header })
    }

    fn parse_header_from_source(source: &dyn ByteSource, total_file_len: u64) -> Result<Header> {
        if total_file_len < 8 {
            return Err(Error::Header(format!(
                "File too small for safetensors: {total_file_len} bytes < 8"
            )));
        }
        let mut prefix_buf = [0u8; crate::SAFETENSORS_HEADER_LEN_PREFIX_BYTES];
        source.read_exact_at_u64(0, &mut prefix_buf)?;
        let header_len_u64 =
            crate::SafetensorsHeaderPrefix::parse_prefix(&prefix_buf)?.header_json_len();
        let header_len = usize::try_from(header_len_u64)
            .map_err(|err| Error::Header(format!("Header length exceeds usize: {err}")))?;
        if header_len > MAX_HEADER_BYTES {
            return Err(Error::Header(format!(
                "Header length {header_len} exceeds max {MAX_HEADER_BYTES}"
            )));
        }
        let total_needed = 8usize
            .checked_add(header_len)
            .ok_or_else(|| Error::Header("Header length calculation overflowed".to_owned()))?;
        let total_needed_u64 = u64::try_from(total_needed)
            .map_err(|err| Error::Header(format!("Total needed conversion failed: {err}")))?;
        if total_needed_u64 > total_file_len {
            return Err(Error::Header(format!(
                "Header length {header_len} exceeds file size {total_file_len}"
            )));
        }
        let mut header_buf = vec![0u8; total_needed];
        source.read_exact_at_u64(0, &mut header_buf)?;
        Header::parse_with_u64_len(&header_buf, total_file_len)
    }

    /// Access the underlying [`ByteSource`].
    #[must_use]
    pub fn source(&self) -> &dyn ByteSource {
        &*self.source
    }

    /// Returns the file-level metadata key-value pairs (`__metadata__`).
    #[must_use]
    pub const fn metadata(&self) -> &BTreeMap<String, String> {
        &self.header.metadata
    }

    /// Retrieve the descriptor for a named tensor, if present.
    #[must_use]
    pub fn desc(&self, name: &str) -> Option<&TensorDesc> {
        self.header.tensors.get(name)
    }

    /// Retrieve the 64-bit [`crate::header::TensorInfo`] for a named tensor, if present.
    #[must_use]
    pub fn tensor_info(&self, name: &str) -> Option<&crate::header::TensorInfo> {
        self.header.tensor_infos.get(name)
    }

    /// Returns all 64-bit tensor descriptors indexed by name.
    #[must_use]
    pub const fn tensor_infos(&self) -> &BTreeMap<String, crate::header::TensorInfo> {
        &self.header.tensor_infos
    }

    /// Returns an iterator over all tensor names in this archive.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.header.tensors.keys().map(String::as_str)
    }

    /// Returns all tensor descriptors indexed by name.
    #[must_use]
    pub const fn tensors(&self) -> &BTreeMap<String, TensorDesc> {
        &self.header.tensors
    }

    /// Number of tensors stored in the file.
    #[must_use]
    pub fn len(&self) -> usize {
        self.header.tensors.len()
    }

    /// Returns `true` if the file contains no tensors.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.header.tensors.is_empty()
    }

    /// Total payload base offset in bytes where tensor data begins.
    #[must_use]
    pub const fn payload_base(&self) -> usize {
        self.header.payload_base
    }

    /// Total 64-bit payload base offset in bytes where tensor data begins.
    #[must_use]
    pub const fn payload_base_u64(&self) -> u64 {
        self.header.payload_base_u64
    }

    /// Absolute 64-bit byte range within the file or virtual shard space for the given tensor name.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the tensor is not found or offset arithmetic overflows `u64`.
    pub fn tensor_file_range_u64(&self, name: &str) -> Result<Range<u64>> {
        self.header
            .tensor_file_range(name)
            .ok_or_else(|| Error::Tensor(format!("Tensor '{name}' not found in safetensors")))
    }

    /// Returns `true` if the payload base and all tensor start offsets in the file are aligned to `alignment` bytes.
    #[must_use]
    pub fn is_aligned_to(&self, alignment: usize) -> bool {
        self.header.is_aligned_to(alignment)
    }

    /// Absolute byte range within the file for the given tensor name.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the tensor is not found or offset exceeds `usize`.
    pub fn tensor_file_range(&self, name: &str) -> Result<Range<usize>> {
        let range_u64 = self.tensor_file_range_u64(name)?;
        let start = usize::try_from(range_u64.start).map_err(|err| {
            Error::Tensor(format!(
                "Start offset {} for tensor '{name}' exceeds usize: {err}",
                range_u64.start
            ))
        })?;
        let end = usize::try_from(range_u64.end).map_err(|err| {
            Error::Tensor(format!(
                "End offset {} for tensor '{name}' exceeds usize: {err}",
                range_u64.end
            ))
        })?;
        Ok(start..end)
    }

    /// Return reference to parsed safetensors header metadata.
    #[must_use]
    pub const fn header(&self) -> &Header {
        &self.header
    }

    /// Zero-copy access to the raw bytes of a named tensor.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the tensor is not found or byte range is invalid.
    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let range_u64 = self.tensor_file_range_u64(name)?;
        self.source.slice_u64(range_u64)
    }

    /// Access raw bytes of a named tensor, borrowing if resident or reading into an owned vector if streamed.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the tensor is not found, byte range is invalid, or reading fails.
    pub fn tensor_bytes<'a>(&'a self, name: &str) -> Result<std::borrow::Cow<'a, [u8]>> {
        match self.bytes(name) {
            Ok(b) => return Ok(std::borrow::Cow::Borrowed(b)),
            Err(err) => {
                tracing::trace!(tensor = name, error = %err, "Tensor not resident, streaming");
            }
        }
        let range_u64 = self.tensor_file_range_u64(name)?;
        let expected_len_u64 = range_u64.end.checked_sub(range_u64.start).ok_or_else(|| {
            Error::Tensor(format!("Invalid range {range_u64:?} for tensor '{name}'"))
        })?;
        let expected_len = usize::try_from(expected_len_u64).map_err(|err| {
            Error::Tensor(format!(
                "Tensor '{name}' byte length {expected_len_u64} exceeds usize: {err}"
            ))
        })?;
        let mut buf = vec![0u8; expected_len];
        self.read_tensor_exact(name, &mut buf)?;
        Ok(std::borrow::Cow::Owned(buf))
    }

    /// Read typed slice of a named tensor, borrowing if aligned or copying if unaligned or streamed.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the tensor is not found or byte slice length is invalid.
    pub fn tensor_typed<'a, T: bytemuck::Pod>(
        &'a self,
        name: &str,
    ) -> Result<std::borrow::Cow<'a, [T]>> {
        let b = self.tensor_bytes(name)?;
        match b {
            std::borrow::Cow::Borrowed(slice) => crate::source::cast_slice_aligned(slice),
            std::borrow::Cow::Owned(vec) => {
                let cow = crate::source::cast_slice_aligned(&vec)?;
                Ok(std::borrow::Cow::Owned(cow.into_owned()))
            }
        }
    }

    /// Read raw bytes of a named tensor into the provided destination buffer.
    ///
    /// # Errors
    /// Returns `Error::Tensor` or `Error::Io` on read failure.
    pub fn read_tensor_exact(&self, name: &str, buf: &mut [u8]) -> Result<()> {
        let range_u64 = self.tensor_file_range_u64(name)?;
        let expected_len_u64 = range_u64.end.checked_sub(range_u64.start).ok_or_else(|| {
            Error::Tensor(format!("Invalid range {range_u64:?} for tensor '{name}'"))
        })?;
        let expected_len = usize::try_from(expected_len_u64).map_err(|err| {
            Error::Tensor(format!(
                "Tensor '{name}' byte length {expected_len_u64} exceeds usize: {err}"
            ))
        })?;
        if buf.len() != expected_len {
            return Err(Error::Tensor(format!(
                "Buffer size {} does not match tensor '{name}' size {expected_len}",
                buf.len()
            )));
        }
        self.source.read_exact_at_u64(range_u64.start, buf)
    }

    /// Full underlying byte slice of the archive, if memory-mapped or resident in RAM.
    /// Returns an empty slice if the source is not resident.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        self.source.as_slice().unwrap_or(&[])
    }

    /// Return the absolute 64-bit byte range within the file for one expert row of a stacked tensor.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the tensor is not found, shape is invalid, or index out of bounds.
    pub fn row_range_u64(
        &self,
        name: &str,
        expert: impl Into<flm_common::ExpertId>,
    ) -> Result<Range<u64>> {
        let i = expert.into().0;
        let info =
            self.header.tensor_infos.get(name).ok_or_else(|| {
                Error::Tensor(format!("Tensor '{name}' not found in safetensors"))
            })?;

        let shape = &info.shape;
        if shape.is_empty() {
            return Err(Error::Tensor(format!(
                "Cannot slice expert row from scalar tensor '{name}'"
            )));
        }

        let Some(&num_experts) = shape.first() else {
            return Err(Error::Tensor(format!(
                "Cannot slice expert row from empty shape in '{name}'"
            )));
        };
        if num_experts == 0 {
            return Err(Error::Tensor(format!(
                "Tensor '{name}' has leading dimension 0"
            )));
        }

        if i >= num_experts {
            return Err(Error::Tensor(format!(
                "Expert index {i} out of bounds for tensor '{name}' with {num_experts} experts"
            )));
        }

        let total_bytes = info.byte_size()?;
        if total_bytes % num_experts != 0 {
            return Err(Error::Tensor(format!(
                "Tensor '{name}' total bytes {total_bytes} not divisible by {num_experts} experts"
            )));
        }

        let per_expert = total_bytes.div_euclid(num_experts);
        let offset_in_tensor = u64::try_from(i)
            .map_err(|err| Error::Tensor(format!("Expert index conversion failed: {err}")))?
            .checked_mul(u64::try_from(per_expert).map_err(|err| {
                Error::Tensor(format!("Per-expert byte conversion failed: {err}"))
            })?)
            .ok_or_else(|| Error::Tensor(format!("Expert offset overflow in tensor '{name}'")))?;
        let tensor_start = self
            .header
            .payload_base_u64
            .checked_add(info.data_offsets.0)
            .ok_or_else(|| Error::Tensor(format!("Tensor start offset overflow for '{name}'")))?;
        let start = tensor_start.checked_add(offset_in_tensor).ok_or_else(|| {
            Error::Tensor(format!("Start offset overflow for expert row in '{name}'"))
        })?;
        let per_expert_u64 = u64::try_from(per_expert)
            .map_err(|err| Error::Tensor(format!("Per-expert byte conversion failed: {err}")))?;
        let end = start.checked_add(per_expert_u64).ok_or_else(|| {
            Error::Tensor(format!("End offset overflow for expert row in '{name}'"))
        })?;
        Ok(start..end)
    }

    /// Return the absolute byte range within the file for one expert row of a stacked tensor.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the tensor is not found, shape is invalid, or index out of bounds.
    pub fn row_range(
        &self,
        name: &str,
        expert: impl Into<flm_common::ExpertId>,
    ) -> Result<Range<usize>> {
        let range_u64 = self.row_range_u64(name, expert)?;
        let start = usize::try_from(range_u64.start).map_err(|err| {
            Error::Tensor(format!(
                "Row start offset {} in '{name}' exceeds usize: {err}",
                range_u64.start
            ))
        })?;
        let end = usize::try_from(range_u64.end).map_err(|err| {
            Error::Tensor(format!(
                "Row end offset {} in '{name}' exceeds usize: {err}",
                range_u64.end
            ))
        })?;
        Ok(start..end)
    }

    /// Contiguous per-expert slice of a stacked `[num_experts, ...]` tensor.
    ///
    /// # Errors
    /// Returns `Error::Tensor` on index or slicing failure.
    pub fn row_bytes(&self, name: &str, expert: impl Into<flm_common::ExpertId>) -> Result<&[u8]> {
        let range_u64 = self.row_range_u64(name, expert)?;
        self.source.slice_u64(range_u64)
    }

    /// Read typed slice of a specific expert row, borrowing if aligned or copying if unaligned.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the tensor is not found or slicing fails.
    pub fn row_typed<'a, T: bytemuck::Pod>(
        &'a self,
        name: &str,
        expert: impl Into<flm_common::ExpertId>,
    ) -> Result<std::borrow::Cow<'a, [T]>> {
        let b = self.row_bytes(name, expert)?;
        crate::source::cast_slice_aligned(b)
    }

    /// Read contiguous per-expert row into the provided buffer.
    ///
    /// # Errors
    /// Returns `Error::Tensor` or `Error::Io` on read failure.
    pub fn read_row_exact(
        &self,
        name: &str,
        expert: impl Into<flm_common::ExpertId>,
        buf: &mut [u8],
    ) -> Result<()> {
        let range_u64 = self.row_range_u64(name, expert)?;
        let expected_len_u64 = range_u64.end.checked_sub(range_u64.start).ok_or_else(|| {
            Error::Tensor(format!("Invalid range {range_u64:?} for row in '{name}'"))
        })?;
        let expected_len = usize::try_from(expected_len_u64).map_err(|err| {
            Error::Tensor(format!(
                "Row byte length {expected_len_u64} in '{name}' exceeds usize: {err}"
            ))
        })?;
        if buf.len() != expected_len {
            return Err(Error::Tensor(format!(
                "Buffer size {} does not match row size {expected_len}",
                buf.len()
            )));
        }
        self.source.read_exact_at_u64(range_u64.start, buf)
    }

    /// Issue an advisory hint to the virtual memory system for a byte range.
    ///
    /// # Errors
    /// Returns `Error::Io` on failure.
    pub fn advise(&self, range: Range<usize>, advice: Advice) -> Result<()> {
        self.source.advise(range, advice)
    }

    /// Coalesce `ranges` into page-safe spans and issue an OS memory advice hint (`L180.D`).
    ///
    /// For [`Advice::DontNeed`], only strictly interior whole pages are evicted so shared boundary
    /// pages between neighboring experts or tensors are preserved.
    ///
    /// # Errors
    /// Returns `Error::Io` or `Error::Tensor` on failure.
    pub fn advise_ranges(&self, ranges: &[Range<usize>], advice: Advice) -> Result<usize> {
        self.source.advise_ranges(ranges, advice)
    }

    /// Issue an advisory hint to the virtual memory system across the entire mapped archive (`0..source.len`).
    ///
    /// # Errors
    /// Returns `Error::Io` on failure.
    pub fn advise_all(&self, advice: Advice) -> Result<()> {
        let total_bytes = match usize::try_from(self.source.len()) {
            Ok(len) => len,
            Err(err) => {
                tracing::debug!(error = %err, len = self.source.len(), "source length exceeds usize::MAX; clamping to usize::MAX");
                usize::MAX
            }
        };
        self.source.advise(0..total_bytes, advice)
    }

    /// Force sequential touch of every page in the specified byte range to warm the page cache.
    pub fn warm(&self, range: Range<usize>) {
        self.source.warm(range);
    }

    /// Stream this archive's tensors in physical offset order into a 4096-byte-aligned [`crate::writer::SafeTensorsWriter`].
    ///
    /// # Errors
    /// Returns [`Error::Header`], [`Error::Tensor`], or [`Error::Io`] on read/write failure.
    pub fn repack_to_writer<W: std::io::Write>(
        &self,
        out: W,
    ) -> Result<crate::writer::WriterReceipt> {
        let mut entries: Vec<&crate::header::TensorInfo> =
            self.header.tensor_infos.values().collect();
        entries.sort_by_key(|info| (info.data_offsets.0, info.data_offsets.1));
        entries.dedup_by_key(|info| info.data_offsets);

        let mut decls = Vec::with_capacity(entries.len());
        for info in &entries {
            decls.push(crate::writer::DeclaredTensor::with_byte_len(
                &info.name,
                info.dtype,
                info.shape,
                info.byte_size_u64(),
            )?);
        }

        let mut writer =
            crate::writer::SafeTensorsWriter::new(out, decls, self.header.metadata.clone())?;
        for info in entries {
            let bytes = self.tensor_bytes(&info.name)?;
            writer.write_tensor(&info.name, &bytes)?;
        }
        writer.finish()
    }

    /// Atomically repack this archive into `final_path` with 4096-byte aligned tensor payloads.
    ///
    /// # Errors
    /// Returns [`Error::Header`], [`Error::Tensor`], or [`Error::Io`] on failure.
    pub fn repack_atomic(
        &self,
        final_path: impl AsRef<Path>,
    ) -> Result<crate::writer::WriterReceipt> {
        let mut entries: Vec<&crate::header::TensorInfo> =
            self.header.tensor_infos.values().collect();
        entries.sort_by_key(|info| (info.data_offsets.0, info.data_offsets.1));
        entries.dedup_by_key(|info| info.data_offsets);

        let mut decls = Vec::with_capacity(entries.len());
        for info in &entries {
            decls.push(crate::writer::DeclaredTensor::with_byte_len(
                &info.name,
                info.dtype,
                info.shape,
                info.byte_size_u64(),
            )?);
        }

        let mut writer = crate::writer::AtomicFileSafeTensorsWriter::create(
            final_path,
            decls,
            self.header.metadata.clone(),
        )?;
        for info in entries {
            let bytes = self.tensor_bytes(&info.name)?;
            writer.write_tensor(&info.name, &bytes)?;
        }
        writer.finish()
    }
}

impl AsRef<[u8]> for SafeTensors {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sparse/virtual 64-bit `ByteSource` placing a safetensors header at byte 0 and a tensor
    /// payload at absolute file offset `0x1_0000_0100` (`> 4 GiB`) without allocating 4 GiB RAM.
    #[derive(Debug)]
    struct SparseHighOffsetSafetensorsSource {
        header_prefix_and_json: Vec<u8>,
        tensor_abs_offset: u64,
        tensor_payload: Vec<u8>,
        total_len: u64,
    }

    impl ByteSource for SparseHighOffsetSafetensorsSource {
        fn len(&self) -> u64 {
            self.total_len
        }

        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
            self.read_exact_at_u64(offset, buf)
        }

        fn read_exact_at_u64(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
            let buf_len_u64 = u64::try_from(buf.len())
                .map_err(|err| Error::Tensor(format!("Buffer length conversion failed: {err}")))?;
            let end = offset
                .checked_add(buf_len_u64)
                .ok_or_else(|| Error::Tensor("Read range overflow".to_owned()))?;
            if end > self.total_len {
                return Err(Error::Tensor(format!(
                    "Read {offset}..{end} out of bounds for SparseHighOffsetSafetensorsSource ({})",
                    self.total_len
                )));
            }

            let header_end = u64::try_from(self.header_prefix_and_json.len())
                .map_err(|err| Error::Tensor(format!("Header len conversion failed: {err}")))?;
            let tensor_end = self
                .tensor_abs_offset
                .checked_add(u64::try_from(self.tensor_payload.len()).map_err(|err| {
                    Error::Tensor(format!("Payload len conversion failed: {err}"))
                })?)
                .ok_or_else(|| Error::Tensor("Tensor end overflow".to_owned()))?;

            for (i, dst) in buf.iter_mut().enumerate() {
                let pos = offset
                    + u64::try_from(i)
                        .map_err(|err| Error::Tensor(format!("Index conversion failed: {err}")))?;
                if pos < header_end {
                    let idx = usize::try_from(pos)
                        .map_err(|err| Error::Tensor(format!("Header index conversion: {err}")))?;
                    *dst = self.header_prefix_and_json[idx];
                } else if pos >= self.tensor_abs_offset && pos < tensor_end {
                    let rel = usize::try_from(pos - self.tensor_abs_offset)
                        .map_err(|err| Error::Tensor(format!("Payload index conversion: {err}")))?;
                    *dst = self.tensor_payload[rel];
                } else {
                    *dst = 0;
                }
            }
            Ok(())
        }

        fn slice_u64(&self, range: Range<u64>) -> Result<&[u8]> {
            let tensor_end = self
                .tensor_abs_offset
                .checked_add(u64::try_from(self.tensor_payload.len()).map_err(|err| {
                    Error::Tensor(format!("Payload len conversion failed: {err}"))
                })?)
                .ok_or_else(|| Error::Tensor("Tensor end overflow".to_owned()))?;
            if range.start >= self.tensor_abs_offset && range.end <= tensor_end {
                let rel_start = usize::try_from(range.start - self.tensor_abs_offset)
                    .map_err(|err| Error::Tensor(format!("Rel start overflow: {err}")))?;
                let rel_end = usize::try_from(range.end - self.tensor_abs_offset)
                    .map_err(|err| Error::Tensor(format!("Rel end overflow: {err}")))?;
                return self
                    .tensor_payload
                    .get(rel_start..rel_end)
                    .ok_or_else(|| Error::Tensor("Payload slice out of bounds".to_owned()));
            }
            Err(Error::Tensor(format!(
                "SparseHighOffsetSafetensorsSource unmapped slice_u64 range {range:?}"
            )))
        }

        fn advise(&self, _range: Range<usize>, _advice: Advice) -> Result<()> {
            Ok(())
        }

        fn warm(&self, _range: Range<usize>) {}
    }

    #[test]
    fn test_l44_1_safetensors_tensor_offset_above_4gib_0x1_0000_0100() -> Result<()> {
        const TARGET_ABS_OFFSET: u64 = 0x1_0000_0100; // > 4 GiB (4_294_967_552)
        const PAYLOAD_BYTES: [u8; 16] = [
            0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0xFE, 0xDC,
            0xBA, 0x98,
        ];

        // Construct header so that payload_base +rel_begin == TARGET_ABS_OFFSET.
        // Choose a fixed header length by padding metadata or computing rel_begin = TARGET_ABS_OFFSET - payload_base.
        let placeholder_json = r#"{"high_tensor":{"dtype":"U32","shape":[2,2],"data_offsets":[4294967400,4294967416]}}"#;
        let payload_base_u64 = 8u64 + (placeholder_json.len() as u64);
        let rel_begin = TARGET_ABS_OFFSET - payload_base_u64;
        let rel_end = rel_begin + (PAYLOAD_BYTES.len() as u64);
        let header_json = format!(
            r#"{{"high_tensor":{{"dtype":"U32","shape":[2,2],"data_offsets":[{rel_begin},{rel_end}]}}}}"#
        );
        let actual_payload_base_u64 = 8u64 + (header_json.len() as u64);
        let final_rel_begin = TARGET_ABS_OFFSET - actual_payload_base_u64;
        let final_rel_end = final_rel_begin + (PAYLOAD_BYTES.len() as u64);
        let final_header_json = format!(
            r#"{{"high_tensor":{{"dtype":"U32","shape":[2,2],"data_offsets":[{final_rel_begin},{final_rel_end}]}}}}"#
        );
        assert_eq!(
            8u64 + (final_header_json.len() as u64) + final_rel_begin,
            TARGET_ABS_OFFSET
        );

        let mut header_prefix_and_json = Vec::with_capacity(8 + final_header_json.len());
        header_prefix_and_json.extend_from_slice(&(final_header_json.len() as u64).to_le_bytes());
        header_prefix_and_json.extend_from_slice(final_header_json.as_bytes());

        let total_len = TARGET_ABS_OFFSET + (PAYLOAD_BYTES.len() as u64);
        let source = SparseHighOffsetSafetensorsSource {
            header_prefix_and_json,
            tensor_abs_offset: TARGET_ABS_OFFSET,
            tensor_payload: PAYLOAD_BYTES.to_vec(),
            total_len,
        };

        let st = SafeTensors::from_source(Box::new(source))?;
        let range = st.tensor_file_range_u64("high_tensor")?;
        assert_eq!(range, TARGET_ABS_OFFSET..(TARGET_ABS_OFFSET + 16));

        let mut recovered = [0u8; 16];
        st.read_tensor_exact("high_tensor", &mut recovered)?;
        assert_eq!(recovered, PAYLOAD_BYTES);

        let zero_copy_bytes = st.bytes("high_tensor")?;
        assert_eq!(zero_copy_bytes, &PAYLOAD_BYTES);

        let mut row1 = [0u8; 8];
        st.read_row_exact("high_tensor", flm_common::ExpertId(1), &mut row1)?;
        assert_eq!(row1, PAYLOAD_BYTES[8..16]);

        Ok(())
    }

    #[test]
    fn test_l174_a2_sharded_safetensors_kv_shared_alias_across_two_shards() -> Result<()> {
        let build_shard = |entries: &[(&str, [u8; 16])]| -> Vec<u8> {
            let mut json_parts = Vec::with_capacity(entries.len());
            let mut payload = Vec::with_capacity(entries.len() * 16);
            for (name, data) in entries {
                let start = payload.len();
                payload.extend_from_slice(data);
                let end = payload.len();
                json_parts.push(format!(
                    r#""{name}":{{"dtype":"F32","shape":[2,2],"data_offsets":[{start},{end}]}}"#
                ));
            }
            let header_json = format!("{{{}}}", json_parts.join(","));
            let mut out = Vec::with_capacity(8 + header_json.len() + payload.len());
            out.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
            out.extend_from_slice(header_json.as_bytes());
            out.extend_from_slice(&payload);
            out
        };

        let k0 = [1u8; 16];
        let v0 = [2u8; 16];
        let shard0 = SliceSource::new(build_shard(&[
            ("model.layers.0.self_attn.q_proj.weight", [9u8; 16]),
            ("model.layers.0.self_attn.k_proj.weight", k0),
            ("model.layers.0.self_attn.v_proj.weight", v0),
        ]));
        let shard1 = SliceSource::new(build_shard(&[
            ("model.layers.1.self_attn.q_proj.weight", [7u8; 16]),
            ("model.layers.200.self_attn.q_proj.weight", [8u8; 16]),
        ]));

        let st = SafeTensors::from_sharded_sources(vec![shard0, shard1], BTreeMap::new())?;
        assert_eq!(st.bytes("model.layers.1.self_attn.k_proj.weight")?, &k0);
        assert_eq!(st.bytes("model.layers.1.self_attn.v_proj.weight")?, &v0);
        assert_eq!(st.bytes("model.layers.200.self_attn.k_proj.weight")?, &k0);
        assert_eq!(st.bytes("model.layers.200.self_attn.v_proj.weight")?, &v0);
        assert!(
            st.tensors()
                .contains_key("model.layers.1.self_attn.k_proj.weight")
        );
        assert!(
            st.tensors()
                .contains_key("model.layers.200.self_attn.v_proj.weight")
        );
        Ok(())
    }
}
