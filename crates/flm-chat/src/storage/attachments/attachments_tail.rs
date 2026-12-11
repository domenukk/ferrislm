//! Submodule `attachments_tail` extracted from `attachments.rs` (`L113.B`).

pub(super) use super::*;

impl HostCallbackAttachmentStore {
    /// Creates a new `HostCallbackAttachmentStore` backed by `callbacks` and `max_bytes`.
    #[must_use]
    pub fn new(callbacks: Arc<dyn HostAttachmentCallbacks>, max_bytes: usize) -> Self {
        Self {
            callbacks,
            max_bytes,
        }
    }

    /// Creates a new `HostCallbackAttachmentStore` backed by a [`SharedMemoryAttachmentBackend`].
    #[must_use]
    pub fn with_shared_backend(backend: SharedMemoryAttachmentBackend, max_bytes: usize) -> Self {
        Self::new(Arc::new(backend), max_bytes)
    }

    /// Formats the canonical OPFS URI (`opfs://ferrislm_media_db/<sha256>`) for a given SHA-256 hash.
    #[must_use]
    pub fn opfs_uri_for_hash(hash: &str) -> String {
        format!("{OPFS_MEDIA_DB_URI_PREFIX}{hash}")
    }

    /// Accesses the configured maximum attachment size in bytes.
    #[must_use]
    pub const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Stores attachment data via the host callback bridge at `opfs://ferrislm_media_db/<sha256>`.
    ///
    /// # Errors
    /// Returns [`ChatError::AttachmentTooLarge`] if `data.len > self.max_bytes`, or any host callback error.
    pub async fn store(
        &self,
        name: &str,
        data: &[u8],
        explicit_mime: Option<&str>,
    ) -> Result<AttachmentRef, ChatError> {
        let size_bytes = data.len();
        if size_bytes > self.max_bytes {
            return Err(ChatError::AttachmentTooLarge {
                size: size_bytes,
                max: self.max_bytes,
            });
        }

        let (attachment_id, hash) = compute_sha256(data);
        let mime_type = if let Some(m) = explicit_mime.filter(|s| !s.trim().is_empty()) {
            m.to_owned()
        } else {
            detect_mime(data, name).to_owned()
        };

        let opfs_uri = Self::opfs_uri_for_hash(attachment_id.as_str());
        self.callbacks
            .put_blob(&opfs_uri, attachment_id.as_str(), &mime_type, data)
            .await?;

        let u64_size = size_bytes as u64;
        Ok(AttachmentRef {
            hash,
            name: name.to_owned(),
            mime_type,
            size_bytes: u64_size,
        })
    }

    /// Reads raw attachment bytes for a SHA-256 hash via the host callback bridge.
    ///
    /// # Errors
    /// Returns [`ChatError::AttachmentNotFound`] if the blob is absent in `opfs://ferrislm_media_db/<sha256>`.
    pub async fn read(&self, hash: &str) -> Result<Vec<u8>, ChatError> {
        let validated_id = AttachmentId::new(hash)?;
        let opfs_uri = Self::opfs_uri_for_hash(validated_id.as_str());
        let maybe_bytes = self
            .callbacks
            .get_blob(&opfs_uri, validated_id.as_str())
            .await?;
        maybe_bytes.ok_or_else(|| ChatError::AttachmentNotFound {
            hash: validated_id.as_str().to_owned(),
        })
    }

    /// Checks whether an attachment exists in the host callback store.
    pub async fn exists(&self, hash: &str) -> bool {
        let Ok(validated_id) = AttachmentId::new(hash) else {
            return false;
        };
        let opfs_uri = Self::opfs_uri_for_hash(validated_id.as_str());
        matches!(
            self.callbacks
                .get_blob(&opfs_uri, validated_id.as_str())
                .await,
            Ok(Some(_))
        )
    }

    /// Garbage-collects unreferenced blobs in the host callback store.
    ///
    /// # Errors
    /// Returns [`ChatError`] if listing or removing blobs fails.
    pub async fn gc_unreferenced_attachments(
        &self,
        active_hashes: &HashSet<String>,
    ) -> Result<GcReport, ChatError> {
        let blobs = self.callbacks.list_blobs().await?;
        let mut report = GcReport {
            scanned_blobs: blobs.len(),
            deleted_blobs: 0,
            freed_bytes: 0,
        };

        for (hash, size) in blobs {
            if !active_hashes.contains(&hash) {
                let opfs_uri = Self::opfs_uri_for_hash(&hash);
                if self.callbacks.remove_blob(&opfs_uri, &hash).await? {
                    invalidate_cached_blob(&hash);
                    report.deleted_blobs = report.deleted_blobs.saturating_add(1);
                    report.freed_bytes = report.freed_bytes.saturating_add(size);
                }
            }
        }

        Ok(report)
    }
}

impl AttachmentStoreBackend for HostCallbackAttachmentStore {
    fn store_blob<'a>(
        &'a self,
        name: &'a str,
        data: &'a [u8],
        explicit_mime: Option<&'a str>,
    ) -> StoreFuture<'a, AttachmentRef> {
        Box::pin(async move { self.store(name, data, explicit_mime).await })
    }

    fn load_blob<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, Vec<u8>> {
        Box::pin(async move { self.read(id.as_str()).await })
    }

    fn blob_exists<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, bool> {
        Box::pin(async move { Ok(self.exists(id.as_str()).await) })
    }

    fn delete_blob<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, bool> {
        Box::pin(async move {
            let opfs_uri = Self::opfs_uri_for_hash(id.as_str());
            let removed = self.callbacks.remove_blob(&opfs_uri, id.as_str()).await?;
            if removed {
                invalidate_cached_blob(id.as_str());
            }
            Ok(removed)
        })
    }
}

/// Calculates reference counts for all attachments across a set of conversation trees.
#[must_use]
pub fn calculate_attachment_refcounts(trees: &[ConversationTree]) -> HashMap<String, usize> {
    let mut refcounts: HashMap<String, usize> = HashMap::new();
    for tree in trees {
        for node in tree.nodes.values() {
            for att in &node.attachments {
                let count: &mut usize = refcounts.entry(att.hash.clone()).or_insert(0);
                *count = (*count).saturating_add(1);
            }
        }
    }
    refcounts
}

/// Maximum number of entries retained in the process-wide attachment blob cache (`64`).
pub const MAX_GLOBAL_BLOB_CACHE_ENTRIES: usize = 64;

/// Maximum total byte footprint retained in the process-wide attachment blob cache (`128 MiB`).
pub const MAX_GLOBAL_BLOB_CACHE_BYTES: usize = 128 * 1024 * 1024;

#[derive(Default)]
pub(super) struct BoundedBlobCache {
    order: std::collections::VecDeque<(String, usize)>,
    entries: HashMap<String, Vec<u8>>,
    total_bytes: usize,
}

impl BoundedBlobCache {
    fn get_touch(&mut self, hash: &str) -> Option<Vec<u8>> {
        let found = self.entries.get(hash).cloned()?;
        if let Some(pos) = self.order.iter().position(|(k, _)| k == hash)
            && let Some(entry) = self.order.remove(pos)
        {
            self.order.push_back(entry);
        }
        Some(found)
    }

    fn insert_bounded(&mut self, hash: String, data: Vec<u8>) {
        let byte_len = data.len();
        if byte_len > MAX_GLOBAL_BLOB_CACHE_BYTES {
            return;
        }
        if let Some(prev) = self.entries.remove(&hash) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.len());
            self.order.retain(|(k, _)| k != &hash);
        }
        while self.order.len() >= MAX_GLOBAL_BLOB_CACHE_ENTRIES
            || self.total_bytes.saturating_add(byte_len) > MAX_GLOBAL_BLOB_CACHE_BYTES
        {
            let Some((evicted_key, evicted_len)) = self.order.pop_front() else {
                break;
            };
            drop(self.entries.remove(&evicted_key));
            self.total_bytes = self.total_bytes.saturating_sub(evicted_len);
        }
        self.total_bytes = self.total_bytes.saturating_add(byte_len);
        self.order.push_back((hash.clone(), byte_len));
        drop(self.entries.insert(hash, data));
    }

    fn remove(&mut self, hash: &str) {
        if let Some(prev) = self.entries.remove(hash) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.len());
            self.order.retain(|(k, _)| k != hash);
        }
    }
}

pub(super) fn global_blob_cache() -> &'static std::sync::Mutex<BoundedBlobCache> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<BoundedBlobCache>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(BoundedBlobCache::default()))
}

/// Returns `(entry_count, total_bytes)` currently retained in the bounded process-wide attachment blob cache.
#[must_use]
pub fn global_blob_cache_stats() -> (usize, usize) {
    let guard = global_blob_cache()
        .lock()
        .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
    (guard.entries.len(), guard.total_bytes)
}

pub(super) fn cache_stored_blob(hash: &str, data: &[u8]) {
    let mut guard = global_blob_cache()
        .lock()
        .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
    guard.insert_bounded(hash.to_owned(), data.to_vec());
}

pub(super) fn invalidate_cached_blob(hash: &str) {
    global_blob_cache()
        .lock()
        .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
        .remove(hash);
    #[cfg(not(target_arch = "wasm32"))]
    if !hash.is_empty() && hash.bytes().all(|b| b.is_ascii_hexdigit() || b == b'_') {
        let candidate = std::env::temp_dir()
            .join(FLUTTER_MEDIA_DB_DIR)
            .join(format!("{hash}.bin"));
        if let Err(err) = std::fs::remove_file(&candidate)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            tracing::debug!(error = %err, candidate = %candidate.display(), "could not remove temp media db blob");
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
const FLUTTER_MEDIA_DB_DIR: &str = "ferrislm_media_db";

#[must_use]
pub(crate) fn lookup_cached_blob(hash: &str) -> Option<Vec<u8>> {
    {
        let mut guard = global_blob_cache()
            .lock()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        if let Some(bytes) = guard.get_touch(hash) {
            return Some(bytes);
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    if !hash.is_empty() && hash.bytes().all(|b| b.is_ascii_hexdigit() || b == b'_') {
        let candidate = std::env::temp_dir()
            .join(FLUTTER_MEDIA_DB_DIR)
            .join(format!("{hash}.bin"));
        match std::fs::read(&candidate) {
            Ok(bytes) => {
                cache_stored_blob(hash, &bytes);
                return Some(bytes);
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    candidate = %candidate.display(),
                    "could not read temp media db blob"
                );
            }
        }
    }
    None
}

fn find_pdf_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

const fn is_pdf_delim_or_ws(b: u8) -> bool {
    b.is_ascii_whitespace()
        || matches!(
            b,
            b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
        )
}

fn decode_pdf_literal_string(slice: &[u8]) -> (String, usize) {
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut depth = 1usize;
    while let Some(&b) = slice.get(i) {
        if b == b'\\' {
            i += 1;
            let Some(&escaped) = slice.get(i) else {
                break;
            };
            match escaped {
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'b' => out.push(0x08),
                b'f' => out.push(0x0C),
                b'(' => out.push(b'('),
                b')' => out.push(b')'),
                b'\\' => out.push(b'\\'),
                b'\r' => {
                    if slice.get(i + 1) == Some(&b'\n') {
                        i += 1;
                    }
                }
                b'\n' => {}
                c if (b'0'..=b'7').contains(&c) => {
                    let mut val = c - b'0';
                    for _ in 0..2 {
                        if let Some(&next_c) = slice.get(i + 1)
                            && (b'0'..=b'7').contains(&next_c)
                        {
                            val = val.wrapping_mul(8).wrapping_add(next_c - b'0');
                            i += 1;
                        } else {
                            break;
                        }
                    }
                    out.push(val);
                }
                other => out.push(other),
            }
            i += 1;
        } else if b == b'(' {
            depth += 1;
            out.push(b'(');
            i += 1;
        } else if b == b')' {
            depth -= 1;
            i += 1;
            if depth == 0 {
                break;
            }
            out.push(b')');
        } else {
            out.push(b);
            i += 1;
        }
    }
    (String::from_utf8_lossy(&out).into_owned(), i)
}

fn decode_pdf_hex_string(slice: &[u8]) -> (String, usize) {
    let mut hex_digits = Vec::new();
    let mut i = 0usize;
    while let Some(&b) = slice.get(i) {
        i += 1;
        if b == b'>' {
            break;
        }
        if b.is_ascii_hexdigit() {
            let nibble = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => 0,
            };
            hex_digits.push(nibble);
        }
    }
    if hex_digits.len() % 2 == 1 {
        hex_digits.push(0);
    }
    let bytes: Vec<u8> = hex_digits
        .as_chunks::<2>()
        .0
        .iter()
        .filter_map(|pair| Some(((*pair.first()?) << 4) | (*pair.get(1)?)))
        .collect();
    let decoded = if let Some(rest) = bytes.strip_prefix(&[0xFE, 0xFF])
        && !rest.is_empty()
    {
        let utf16: Vec<u16> = rest
            .as_chunks::<2>()
            .0
            .iter()
            .filter_map(|c| Some(u16::from_be_bytes([*c.first()?, *c.get(1)?])))
            .collect();
        String::from_utf16_lossy(&utf16)
    } else {
        String::from_utf8_lossy(&bytes).into_owned()
    };
    (decoded, i)
}

fn decode_tj_array_segment(block: &[u8], start_cursor: usize, block_text: &mut String) -> usize {
    let mut cursor = start_cursor;
    while let Some(&inner_b) = block.get(cursor)
        && inner_b != b']'
    {
        match inner_b {
            b'(' => {
                let (s, consumed) =
                    decode_pdf_literal_string(block.get(cursor + 1..).unwrap_or(&[]));
                block_text.push_str(&s);
                cursor += 1 + consumed;
            }
            b'<' if block.get(cursor + 1) != Some(&b'<') => {
                let (s, consumed) = decode_pdf_hex_string(block.get(cursor + 1..).unwrap_or(&[]));
                block_text.push_str(&s);
                cursor += 1 + consumed;
            }
            b'-' | b'+' | b'0'..=b'9' => {
                let num_start = cursor;
                cursor += 1;
                while let Some(&nb) = block.get(cursor)
                    && (nb.is_ascii_digit() || nb == b'.')
                {
                    cursor += 1;
                }
                match std::str::from_utf8(block.get(num_start..cursor).unwrap_or(&[])) {
                    Ok(num_str) => match num_str.parse::<f32>() {
                        Ok(kern) if kern < -120.0 && !block_text.ends_with(' ') => {
                            block_text.push(' ');
                        }
                        Ok(_) => {}
                        Err(err) => {
                            tracing::trace!(error = %err, "invalid pdf kern");
                        }
                    },
                    Err(err) => {
                        tracing::trace!(error = %err, "non-utf8 pdf kern");
                    }
                }
            }
            _ => {
                cursor += 1;
            }
        }
    }
    if cursor < block.len() {
        cursor += 1;
    }
    cursor
}

fn extract_text_from_bt_et_body(block: &[u8]) -> String {
    let mut block_text = String::new();
    let mut cursor = 0usize;
    while let Some(&cur_b) = block.get(cursor) {
        match cur_b {
            b'(' => {
                let (s, consumed) =
                    decode_pdf_literal_string(block.get(cursor + 1..).unwrap_or(&[]));
                block_text.push_str(&s);
                cursor += 1 + consumed;
            }
            b'<' if block.get(cursor + 1) != Some(&b'<') => {
                let (s, consumed) = decode_pdf_hex_string(block.get(cursor + 1..).unwrap_or(&[]));
                block_text.push_str(&s);
                cursor += 1 + consumed;
            }
            b'[' => {
                cursor = decode_tj_array_segment(block, cursor + 1, &mut block_text);
            }
            b'T' if block.get(cursor + 1) == Some(&b'*') => {
                if !block_text.ends_with('\n') && !block_text.is_empty() {
                    block_text.push('\n');
                }
                cursor += 2;
            }
            _ => {
                cursor += 1;
            }
        }
    }
    block_text
}

fn extract_bt_et_blocks(stream_bytes: &[u8]) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut pos = 0usize;
    while pos + 2 <= stream_bytes.len() {
        let Some(tail) = stream_bytes.get(pos..) else {
            break;
        };
        let Some(rel_bt) = find_pdf_bytes(tail, b"BT") else {
            break;
        };
        let bt_idx = pos + rel_bt;
        let prev_ok = bt_idx == 0
            || stream_bytes
                .get(bt_idx - 1)
                .is_some_and(|&b| is_pdf_delim_or_ws(b));
        let next_ok = bt_idx + 2 == stream_bytes.len()
            || stream_bytes
                .get(bt_idx + 2)
                .is_some_and(|&b| is_pdf_delim_or_ws(b));
        if !prev_ok || !next_ok {
            pos = bt_idx + 2;
            continue;
        }
        let body_start = bt_idx + 2;
        let mut et_search = body_start;
        let mut body_end = stream_bytes.len();
        while let Some(et_tail) = stream_bytes.get(et_search..)
            && let Some(rel_et) = find_pdf_bytes(et_tail, b"ET")
        {
            let et_idx = et_search + rel_et;
            let et_prev_ok = et_idx == 0
                || stream_bytes
                    .get(et_idx - 1)
                    .is_some_and(|&b| is_pdf_delim_or_ws(b));
            let et_next_ok = et_idx + 2 == stream_bytes.len()
                || stream_bytes
                    .get(et_idx + 2)
                    .is_some_and(|&b| is_pdf_delim_or_ws(b));
            if et_prev_ok && et_next_ok {
                body_end = et_idx;
                pos = et_idx + 2;
                break;
            }
            et_search = et_idx + 2;
        }
        if body_end == stream_bytes.len() {
            pos = stream_bytes.len();
        }

        let Some(block) = stream_bytes.get(body_start..body_end) else {
            break;
        };
        let block_text = extract_text_from_bt_et_body(block);
        let cleaned = block_text.trim();
        if !cleaned.is_empty() {
            blocks.push(cleaned.to_owned());
        }
    }
    blocks
}

/// Extracts structured text from PDF `BT ... ET` content streams, supporting `Tj`, `TJ`,
/// octal/hex escapes, and `/FlateDecode` compressed streams (`L127.B.1`).
#[must_use]
pub fn extract_pdf_text_streams(bytes: &[u8]) -> Option<String> {
    if bytes.is_empty() {
        return None;
    }
    let mut segments: Vec<String> = Vec::new();
    let mut search_pos = 0usize;
    let mut found_stream = false;

    while let Some(search_tail) = bytes.get(search_pos..)
        && let Some(rel_stream) = find_pdf_bytes(search_tail, b"stream")
    {
        let stream_kw = search_pos + rel_stream;
        let dict_start = stream_kw.saturating_sub(256);
        let dict_slice = bytes.get(dict_start..stream_kw).unwrap_or(&[]);
        let after_kw = stream_kw + 6;
        let data_start = if bytes.get(after_kw..after_kw + 2) == Some(b"\r\n") {
            after_kw + 2
        } else if matches!(bytes.get(after_kw), Some(b'\n' | b'\r')) {
            after_kw + 1
        } else {
            search_pos = after_kw;
            continue;
        };
        let Some(data_tail) = bytes.get(data_start..) else {
            break;
        };
        let Some(rel_end) = find_pdf_bytes(data_tail, b"endstream") else {
            break;
        };
        found_stream = true;
        let Some(mut raw_stream) = bytes.get(data_start..data_start + rel_end) else {
            break;
        };
        if let Some(stripped) = raw_stream.strip_suffix(b"\r\n") {
            raw_stream = stripped;
        } else if let Some(stripped) = raw_stream.strip_suffix(b"\n") {
            raw_stream = stripped;
        } else if let Some(stripped) = raw_stream.strip_suffix(b"\r") {
            raw_stream = stripped;
        }

        let is_flate = find_pdf_bytes(dict_slice, b"FlateDecode").is_some()
            || find_pdf_bytes(dict_slice, b"/Fl").is_some();
        let decoded_buf = if is_flate {
            match miniz_oxide::inflate::decompress_to_vec_zlib(raw_stream) {
                Ok(buf) => buf,
                Err(zlib_err) => {
                    tracing::trace!(error = %zlib_err, "zlib inflate failed; trying raw deflate");
                    match miniz_oxide::inflate::decompress_to_vec(raw_stream) {
                        Ok(buf) => buf,
                        Err(raw_err) => {
                            tracing::trace!(error = %raw_err, "raw deflate failed; using raw stream");
                            raw_stream.to_vec()
                        }
                    }
                }
            }
        } else {
            match miniz_oxide::inflate::decompress_to_vec_zlib(raw_stream) {
                Ok(buf) => buf,
                Err(err) => {
                    tracing::trace!(error = %err, "uncompressed pdf stream");
                    raw_stream.to_vec()
                }
            }
        };

        segments.extend(extract_bt_et_blocks(&decoded_buf));
        search_pos = data_start + rel_end + 9;
    }

    if segments.is_empty() || !found_stream {
        for block in extract_bt_et_blocks(bytes) {
            if !segments.contains(&block) {
                segments.push(block);
            }
        }
    }

    let joined = segments.join("\n").trim().to_owned();
    if joined.is_empty() {
        None
    } else {
        Some(joined)
    }
}

pub(super) fn resolve_bytes_to_content_part(
    att: &AttachmentRef,
    bytes: &[u8],
) -> flm_tokenizer::ContentPart {
    let detected_mime = if att.mime_type.trim().is_empty() {
        detect_mime(bytes, &att.name)
    } else {
        att.mime_type.as_str()
    };
    let media_ref = flm_tokenizer::MediaRef::from_validated_bytes(bytes)
        .or_else(|err| {
            tracing::trace!(error = %err, "from_validated_bytes fallback to hex hash");
            flm_tokenizer::MediaRef::from_hex(&att.hash)
        })
        .unwrap_or_else(|err| {
            tracing::trace!(error = %err, "from_hex fallback to raw MediaRef::from_bytes");
            flm_tokenizer::MediaRef::from_bytes(bytes)
        });
    if detected_mime.starts_with("image/") {
        flm_tokenizer::ContentPart::Image(media_ref)
    } else if detected_mime.starts_with("audio/") {
        flm_tokenizer::ContentPart::Audio(media_ref)
    } else if detected_mime.starts_with("video/") {
        flm_tokenizer::ContentPart::Video(media_ref)
    } else if detected_mime.eq_ignore_ascii_case(MIME_PDF) || bytes.starts_with(MAGIC_PDF) {
        let text_body = extract_pdf_text_streams(bytes)
            .unwrap_or_else(|| format!("[PDF Document: {} ({} bytes)]", att.name, bytes.len()));
        flm_tokenizer::ContentPart::Text(text_body)
    } else {
        let text_body = String::from_utf8_lossy(bytes).into_owned();
        flm_tokenizer::ContentPart::Text(text_body)
    }
}

/// Resolves an [`AttachmentRef`] from an optional [`AttachmentStore`] (or the content-addressed
/// blob cache) into a typed [`flm_tokenizer::ContentPart`] (`Image` / `Audio` / `Text`, `L102.F.1`).
#[must_use]
pub fn resolve_attachment_ref_part(
    att: &AttachmentRef,
    store: Option<&AttachmentStore>,
) -> flm_tokenizer::ContentPart {
    if let Some(s) = store
        && let Ok(part) = s.resolve_content_part(att)
    {
        return part;
    }
    if let Some(bytes) = lookup_cached_blob(&att.hash) {
        return resolve_bytes_to_content_part(att, &bytes);
    }
    match att.to_content_part() {
        Ok(part) => part,
        Err(err) => {
            tracing::debug!(attachment = %att.name, error = %err, "to_content_part failed; rendering text placeholder");
            flm_tokenizer::ContentPart::Text(format!(
                "[Attachment: {} ({})]",
                att.name, att.mime_type
            ))
        }
    }
}
