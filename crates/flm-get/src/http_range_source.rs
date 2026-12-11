//! Zero-disk 64-bit HTTP `Range` (`206 Partial Content`) [`flm_safetensors::ByteSource`]
//! for streaming large `StrataPack` / MoE weights directly over HTTP without local storage.

use std::{
    collections::{HashMap, VecDeque},
    fmt::Debug,
    ops::Range,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use flm_common::{Error, Result};
use flm_safetensors::{Advice, ByteSource};

/// Aligned block size (`256 KiB`) cached for small random/header reads (`GGUF` headers, `PLE`, `token_embd`).
pub const HTTP_RANGE_PAGE_BYTES: usize = 256 * 1_024;
/// Default in-RAM page cache budget per [`HttpRangeByteSource`] (`32 MiB` = `128` pages).
pub const DEFAULT_HTTP_RANGE_CACHE_BYTES: usize = 32 * 1_024 * 1_024;
/// Default in-RAM large-range blob cache budget (`0` = disabled unless explicitly opted in for
/// distributed shard pinning over HTTP `206` Range).
pub const DEFAULT_HTTP_RANGE_BLOB_CACHE_BYTES: usize = 0;
/// Maximum size (`64 MiB`) allowed when fetching a metadata/tokenizer sidecar in full.
pub const MAX_REMOTE_METADATA_FILE_BYTES: usize = 64 * 1_024 * 1_024;

/// Transport seam executing a synchronous byte-range read `[offset, offset + dst.len())`.
///
/// Implemented by a dedicated `reqwest` keep-alive I/O thread on native targets and by
/// Dedicated-Worker synchronous `XMLHttpRequest` (`Range` + `arraybuffer`) on `wasm32`.
pub trait RangeFetcher: Send + Sync + Debug {
    /// Read exact byte range `[offset, offset + dst.len())` into `dst`.
    ///
    /// # Errors
    /// Returns [`Error::Io`] or [`Error::Tensor`] on transport failure or short response.
    fn fetch_range(&self, offset: u64, dst: &mut [u8]) -> Result<()>;
}

struct PageLruCache {
    budget_bytes: usize,
    used_bytes: usize,
    pages: HashMap<u64, Vec<u8>>,
    lru_order: VecDeque<u64>,
}

impl PageLruCache {
    fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            pages: HashMap::new(),
            lru_order: VecDeque::new(),
        }
    }

    fn get(&mut self, page_idx: u64) -> Option<&[u8]> {
        if !self.pages.contains_key(&page_idx) {
            return None;
        }
        if self.lru_order.back().copied() != Some(page_idx) {
            self.lru_order.retain(|&p| p != page_idx);
            self.lru_order.push_back(page_idx);
        }
        self.pages.get(&page_idx).map(Vec::as_slice)
    }

    fn insert(&mut self, page_idx: u64, data: Vec<u8>) {
        let len = data.len();
        if len == 0 || len > self.budget_bytes {
            return;
        }
        if let Some(prev) = self.pages.remove(&page_idx) {
            self.used_bytes = self.used_bytes.saturating_sub(prev.len());
            self.lru_order.retain(|&p| p != page_idx);
        }
        while self.used_bytes.saturating_add(len) > self.budget_bytes {
            let Some(oldest) = self.lru_order.pop_front() else {
                self.used_bytes = 0;
                break;
            };
            if let Some(removed) = self.pages.remove(&oldest) {
                self.used_bytes = self.used_bytes.saturating_sub(removed.len());
            }
        }
        self.pages.insert(page_idx, data);
        self.lru_order.push_back(page_idx);
        self.used_bytes = self.used_bytes.saturating_add(len);
    }

    fn clear(&mut self) {
        self.pages.clear();
        self.pages.shrink_to_fit();
        self.lru_order.clear();
        self.lru_order.shrink_to_fit();
        self.used_bytes = 0;
    }
}

type BlobCacheKey = (u64, usize);

struct BlobLruCache {
    budget_bytes: usize,
    used_bytes: usize,
    blobs: HashMap<BlobCacheKey, Vec<u8>>,
    lru_order: VecDeque<BlobCacheKey>,
}

impl BlobLruCache {
    fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            blobs: HashMap::new(),
            lru_order: VecDeque::new(),
        }
    }

    fn get_into(&mut self, key: BlobCacheKey, dst: &mut [u8]) -> bool {
        let Some(entry) = self.blobs.get(&key) else {
            return false;
        };
        if entry.len() != dst.len() {
            return false;
        }
        dst.copy_from_slice(entry);
        if self.lru_order.back().copied() != Some(key) {
            self.lru_order.retain(|&k| k != key);
            self.lru_order.push_back(key);
        }
        true
    }

    fn insert(&mut self, key: BlobCacheKey, data: &[u8]) {
        let len = data.len();
        if len == 0 || self.budget_bytes == 0 || len > self.budget_bytes {
            return;
        }
        if let Some(prev) = self.blobs.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(prev.len());
            self.lru_order.retain(|&k| k != key);
        }
        while self.used_bytes.saturating_add(len) > self.budget_bytes {
            let Some(oldest) = self.lru_order.pop_front() else {
                self.used_bytes = 0;
                break;
            };
            if let Some(removed) = self.blobs.remove(&oldest) {
                self.used_bytes = self.used_bytes.saturating_sub(removed.len());
            }
        }
        self.blobs.insert(key, data.to_vec());
        self.lru_order.push_back(key);
        self.used_bytes = self.used_bytes.saturating_add(len);
    }

    fn clear(&mut self) {
        self.blobs.clear();
        self.blobs.shrink_to_fit();
        self.lru_order.clear();
        self.lru_order.shrink_to_fit();
        self.used_bytes = 0;
    }
}

/// Telemetry counters for an [`HttpRangeByteSource`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HttpRangeStats {
    /// Number of underlying HTTP `Range` requests issued.
    pub range_requests: u64,
    /// Total payload bytes transferred over HTTP `Range` requests.
    pub bytes_fetched: u64,
    /// Number of small sub-page reads served from the 256 KiB page LRU cache.
    pub page_cache_hits: u64,
}

/// 64-bit [`ByteSource`] streaming weight ranges on demand over HTTP `206 Partial Content`.
pub struct HttpRangeByteSource {
    url: String,
    total_len: u64,
    fetcher: Arc<dyn RangeFetcher>,
    page_cache: Mutex<PageLruCache>,
    blob_cache: Mutex<BlobLruCache>,
    blob_cache_budget_bytes: usize,
    range_requests: AtomicU64,
    bytes_fetched: AtomicU64,
    page_cache_hits: AtomicU64,
}

impl Debug for HttpRangeByteSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpRangeByteSource")
            .field("url", &self.url)
            .field("total_len", &self.total_len)
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl HttpRangeByteSource {
    /// Construct a new [`HttpRangeByteSource`] for a remote asset of known `total_len` bytes.
    #[must_use]
    pub fn new(url: impl Into<String>, total_len: u64, fetcher: Arc<dyn RangeFetcher>) -> Self {
        Self::with_cache_budget(url, total_len, fetcher, DEFAULT_HTTP_RANGE_CACHE_BYTES)
    }

    /// Construct an [`HttpRangeByteSource`] with an explicit page-cache byte budget.
    #[must_use]
    pub fn with_cache_budget(
        url: impl Into<String>,
        total_len: u64,
        fetcher: Arc<dyn RangeFetcher>,
        cache_budget_bytes: usize,
    ) -> Self {
        Self::with_cache_budgets(
            url,
            total_len,
            fetcher,
            cache_budget_bytes,
            DEFAULT_HTTP_RANGE_BLOB_CACHE_BYTES,
        )
    }

    /// Construct an [`HttpRangeByteSource`] with explicit sub-page (`<= 256 KiB`) and large-range
    /// `(offset, len)` blob LRU cache byte budgets (`Track L199.C`).
    #[must_use]
    pub fn with_cache_budgets(
        url: impl Into<String>,
        total_len: u64,
        fetcher: Arc<dyn RangeFetcher>,
        page_cache_bytes: usize,
        blob_cache_bytes: usize,
    ) -> Self {
        Self {
            url: url.into(),
            total_len,
            fetcher,
            page_cache: Mutex::new(PageLruCache::new(page_cache_bytes)),
            blob_cache: Mutex::new(BlobLruCache::new(blob_cache_bytes)),
            blob_cache_budget_bytes: blob_cache_bytes,
            range_requests: AtomicU64::new(0),
            bytes_fetched: AtomicU64::new(0),
            page_cache_hits: AtomicU64::new(0),
        }
    }

    /// Remote asset URL.
    #[must_use]
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Snapshot live HTTP range transfer and cache telemetry.
    #[must_use]
    pub fn stats(&self) -> HttpRangeStats {
        HttpRangeStats {
            range_requests: self.range_requests.load(Ordering::Relaxed),
            bytes_fetched: self.bytes_fetched.load(Ordering::Relaxed),
            page_cache_hits: self.page_cache_hits.load(Ordering::Relaxed),
        }
    }

    fn fetch_uncached(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        self.fetcher.fetch_range(offset, dst)?;
        self.range_requests.fetch_add(1, Ordering::Relaxed);
        self.bytes_fetched
            .fetch_add(dst.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn read_via_page_cache(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        let page_u64 = HTTP_RANGE_PAGE_BYTES as u64;
        let mut cursor = 0usize;
        while cursor < dst.len() {
            let abs_off = offset + (cursor as u64);
            let page_idx = abs_off.div_euclid(page_u64);
            let page_start = page_idx * page_u64;
            let in_page_off = usize::try_from(abs_off - page_start)
                .map_err(|_e| Error::InvalidShape("page offset overflow".to_owned()))?;
            let page_valid_len =
                usize::try_from(self.total_len.saturating_sub(page_start).min(page_u64))
                    .map_err(|_e| Error::InvalidShape("page valid length overflow".to_owned()))?;
            if in_page_off >= page_valid_len {
                return Err(Error::Tensor(format!(
                    "HTTP Range read out of bounds at {abs_off} (len={})",
                    self.total_len
                )));
            }
            let take = (dst.len() - cursor).min(page_valid_len - in_page_off);
            let dst_slice = dst
                .get_mut(cursor..cursor + take)
                .ok_or_else(|| Error::InvalidShape("destination slice out of bounds".to_owned()))?;

            let hit = {
                let mut guard = match self.page_cache.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                if let Some(page_bytes) = guard.get(page_idx)
                    && let Some(src) = page_bytes.get(in_page_off..in_page_off + take)
                {
                    dst_slice.copy_from_slice(src);
                    true
                } else {
                    false
                }
            };
            if hit {
                self.page_cache_hits.fetch_add(1, Ordering::Relaxed);
            } else {
                let mut page_buf = vec![0u8; page_valid_len];
                self.fetch_uncached(page_start, &mut page_buf)?;
                let src = page_buf
                    .get(in_page_off..in_page_off + take)
                    .ok_or_else(|| Error::InvalidShape("fetched page slice OOB".to_owned()))?;
                dst_slice.copy_from_slice(src);
                let mut guard = match self.page_cache.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                guard.insert(page_idx, page_buf);
            }
            cursor += take;
        }
        Ok(())
    }
}

impl ByteSource for HttpRangeByteSource {
    fn len(&self) -> u64 {
        self.total_len
    }

    fn as_slice(&self) -> Option<&[u8]> {
        None
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        self.read_exact_at_u64(offset, dst)
    }

    fn read_exact_at_u64(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        let end = offset
            .checked_add(dst.len() as u64)
            .ok_or_else(|| Error::InvalidShape("HTTP Range offset + len overflow".to_owned()))?;
        if end > self.total_len {
            return Err(Error::Tensor(format!(
                "HTTP Range read [{offset}..{end}) exceeds remote file length {} ({})",
                self.total_len, self.url
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        if dst.len() > HTTP_RANGE_PAGE_BYTES {
            if self.blob_cache_budget_bytes > 0 && dst.len() <= self.blob_cache_budget_bytes {
                let key = (offset, dst.len());
                let hit = {
                    let mut guard = match self.blob_cache.lock() {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    guard.get_into(key, dst)
                };
                if hit {
                    self.page_cache_hits.fetch_add(1, Ordering::Relaxed);
                    return Ok(());
                }
                self.fetch_uncached(offset, dst)?;
                match self.blob_cache.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                }
                .insert(key, dst);
                return Ok(());
            }
            return self.fetch_uncached(offset, dst);
        }
        self.read_via_page_cache(offset, dst)
    }

    fn advise(&self, _range: Range<usize>, advice: Advice) -> Result<()> {
        if matches!(advice, Advice::DontNeed) {
            match self.page_cache.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            }
            .clear();
            match self.blob_cache.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            }
            .clear();
        }
        Ok(())
    }

    fn warm(&self, range: Range<usize>) {
        tracing::trace!(?range, url = %self.url, "HttpRangeByteSource warm hint");
    }
}

/// Parse total resource byte length from an HTTP `Content-Range` header (`bytes a-b/TOTAL`).
#[must_use]
pub fn parse_content_range_total_bytes(header_val: &str) -> Option<u64> {
    let trimmed = header_val.trim();
    let (_, total_str) = trimmed.rsplit_once('/')?;
    let total_trimmed = total_str.trim();
    if total_trimmed == "*" {
        return None;
    }
    match total_trimmed.parse::<u64>() {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::trace!(?err, raw = total_trimmed, "invalid Content-Range total");
            None
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod native_client {
    use std::sync::{Arc, mpsc};

    use flm_common::{Error, Result};

    use super::{
        HttpRangeByteSource, MAX_REMOTE_METADATA_FILE_BYTES, RangeFetcher,
        parse_content_range_total_bytes,
    };

    const HTTP_STATUS_OK: u16 = 200;
    const HTTP_STATUS_PARTIAL_CONTENT: u16 = 206;
    const HTTP_STATUS_NOT_FOUND: u16 = 404;

    enum WorkerReq {
        ProbeLen {
            url: String,
            reply: mpsc::SyncSender<Result<Option<u64>>>,
        },
        FetchFull {
            url: String,
            reply: mpsc::SyncSender<Result<Option<Vec<u8>>>>,
        },
        FetchRange {
            url: String,
            offset: u64,
            len: usize,
            reply: mpsc::SyncSender<Result<Vec<u8>>>,
        },
        Shutdown,
    }

    struct WorkerHandle {
        tx: mpsc::Sender<WorkerReq>,
        join: Option<std::thread::JoinHandle<()>>,
    }

    impl Drop for WorkerHandle {
        fn drop(&mut self) {
            if let Err(err) = self.tx.send(WorkerReq::Shutdown) {
                tracing::trace!(error = %err, "HTTP range worker already exited");
            }
            if let Some(j) = self.join.take()
                && let Err(_panic) = j.join()
            {
                tracing::warn!("flm-http-range worker panicked during shutdown");
            }
        }
    }

    /// Persistent keep-alive HTTP client executing 64-bit `Range` reads on a dedicated I/O thread.
    #[derive(Clone)]
    pub struct RemoteHttpPackClient {
        inner: Arc<WorkerHandle>,
    }

    impl std::fmt::Debug for RemoteHttpPackClient {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("RemoteHttpPackClient")
                .finish_non_exhaustive()
        }
    }

    impl RemoteHttpPackClient {
        /// Spawn a keep-alive HTTP `Range` client worker thread.
        ///
        /// # Errors
        /// Returns [`Error::Io`] if building the TLS client or spawning the worker thread fails.
        pub fn new() -> Result<Self> {
            let (tx, rx) = mpsc::channel::<WorkerReq>();
            let (init_tx, init_rx) = mpsc::sync_channel::<Result<()>>(1);
            let join = std::thread::Builder::new()
                .name("flm-http-range".to_owned())
                .spawn(move || run_http_worker(&rx, &init_tx))
                .map_err(Error::Io)?;
            init_rx.recv().map_err(|e| {
                Error::Io(std::io::Error::other(format!(
                    "HTTP worker init closed: {e}"
                )))
            })??;
            Ok(Self {
                inner: Arc::new(WorkerHandle {
                    tx,
                    join: Some(join),
                }),
            })
        }

        /// Probe total byte size of `url` via `Range: bytes=0-0` (`Ok(None)` on `404`).
        ///
        /// # Errors
        /// Returns [`Error::Io`] on transport failure or unexpected HTTP status.
        pub fn probe_content_length(&self, url: &str) -> Result<Option<u64>> {
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            self.inner
                .tx
                .send(WorkerReq::ProbeLen {
                    url: url.to_owned(),
                    reply: reply_tx,
                })
                .map_err(|e| {
                    Error::Io(std::io::Error::other(format!("HTTP worker closed: {e}")))
                })?;
            reply_rx.recv().map_err(|e| {
                Error::Io(std::io::Error::other(format!(
                    "HTTP probe recv failed: {e}"
                )))
            })?
        }

        /// Fetch an optional small metadata/tokenizer file in full (`Ok(None)` on `404`).
        ///
        /// # Errors
        /// Returns [`Error::Io`] or [`Error::Config`] on transport failure or oversized payload.
        pub fn fetch_optional_bytes(&self, url: &str) -> Result<Option<Vec<u8>>> {
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            self.inner
                .tx
                .send(WorkerReq::FetchFull {
                    url: url.to_owned(),
                    reply: reply_tx,
                })
                .map_err(|e| {
                    Error::Io(std::io::Error::other(format!("HTTP worker closed: {e}")))
                })?;
            reply_rx.recv().map_err(|e| {
                Error::Io(std::io::Error::other(format!(
                    "HTTP fetch recv failed: {e}"
                )))
            })?
        }

        /// Open a 64-bit [`HttpRangeByteSource`] for `url` (`Ok(None)` on `404`).
        ///
        /// # Errors
        /// Returns [`Error::Io`] if probing fails or the server does not report byte length.
        pub fn open_range_source(&self, url: &str) -> Result<Option<Arc<HttpRangeByteSource>>> {
            self.open_range_source_with_cache(
                url,
                super::DEFAULT_HTTP_RANGE_CACHE_BYTES,
                super::DEFAULT_HTTP_RANGE_BLOB_CACHE_BYTES,
            )
        }

        /// Opens an [`HttpRangeByteSource`] with explicit page and large-range blob LRU cache
        /// byte budgets (`Track L199.C`).
        ///
        /// # Errors
        /// Propagates HTTP probe or transport errors.
        pub fn open_range_source_with_cache(
            &self,
            url: &str,
            page_cache_bytes: usize,
            blob_cache_bytes: usize,
        ) -> Result<Option<Arc<HttpRangeByteSource>>> {
            let Some(total_len) = self.probe_content_length(url)? else {
                return Ok(None);
            };
            let fetcher: Arc<dyn RangeFetcher> = Arc::new(ReqwestRangeFetcher {
                client: self.clone(),
                url: url.to_owned(),
            });
            Ok(Some(Arc::new(HttpRangeByteSource::with_cache_budgets(
                url.to_owned(),
                total_len,
                fetcher,
                page_cache_bytes,
                blob_cache_bytes,
            ))))
        }
    }

    #[derive(Debug)]
    struct ReqwestRangeFetcher {
        client: RemoteHttpPackClient,
        url: String,
    }

    impl RangeFetcher for ReqwestRangeFetcher {
        fn fetch_range(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
            if dst.is_empty() {
                return Ok(());
            }
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            self.client
                .inner
                .tx
                .send(WorkerReq::FetchRange {
                    url: self.url.clone(),
                    offset,
                    len: dst.len(),
                    reply: reply_tx,
                })
                .map_err(|e| {
                    Error::Io(std::io::Error::other(format!("HTTP worker closed: {e}")))
                })?;
            let bytes = reply_rx.recv().map_err(|e| {
                Error::Io(std::io::Error::other(format!(
                    "HTTP range recv failed: {e}"
                )))
            })??;
            if bytes.len() != dst.len() {
                return Err(Error::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!(
                        "HTTP Range short read from {}: expected {} B, got {} B",
                        self.url,
                        dst.len(),
                        bytes.len()
                    ),
                )));
            }
            dst.copy_from_slice(&bytes);
            Ok(())
        }
    }

    fn build_reqwest_client() -> Result<reqwest::Client> {
        let mut root_store = rustls::RootCertStore::empty();
        root_store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let tls_cfg = rustls::ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| Error::Config(format!("TLS protocol init failed: {e}")))?
            .with_root_certificates(root_store)
            .with_no_client_auth();
        reqwest::Client::builder()
            .tls_backend_preconfigured(tls_cfg)
            .build()
            .map_err(|e| Error::Io(std::io::Error::other(format!("reqwest build failed: {e}"))))
    }

    fn run_http_worker(rx: &mpsc::Receiver<WorkerReq>, init_tx: &mpsc::SyncSender<Result<()>>) {
        let rt = match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            Ok(rt) => rt,
            Err(err) => {
                if let Err(send_err) = init_tx.send(Err(Error::Io(err))) {
                    tracing::trace!(error = %send_err, "init_tx closed");
                }
                return;
            }
        };
        let client = match build_reqwest_client() {
            Ok(c) => c,
            Err(err) => {
                if let Err(send_err) = init_tx.send(Err(err)) {
                    tracing::trace!(error = %send_err, "init_tx closed");
                }
                return;
            }
        };
        if let Err(send_err) = init_tx.send(Ok(())) {
            tracing::trace!(error = %send_err, "init_tx closed");
            return;
        }
        while let Ok(cmd) = rx.recv() {
            match cmd {
                WorkerReq::Shutdown => break,
                WorkerReq::ProbeLen { url, reply } => {
                    let res = rt.block_on(probe_len_async(&client, &url));
                    if let Err(err) = reply.send(res) {
                        tracing::trace!(error = %err, "probe reply dropped");
                    }
                }
                WorkerReq::FetchFull { url, reply } => {
                    let res = rt.block_on(fetch_full_async(&client, &url));
                    if let Err(err) = reply.send(res) {
                        tracing::trace!(error = %err, "fetch reply dropped");
                    }
                }
                WorkerReq::FetchRange {
                    url,
                    offset,
                    len,
                    reply,
                } => {
                    let res = rt.block_on(fetch_range_async(&client, &url, offset, len));
                    if let Err(err) = reply.send(res) {
                        tracing::trace!(error = %err, "range reply dropped");
                    }
                }
            }
        }
    }

    async fn probe_len_async(client: &reqwest::Client, url: &str) -> Result<Option<u64>> {
        let resp = client
            .get(url)
            .header(reqwest::header::RANGE, "bytes=0-0")
            .send()
            .await
            .map_err(|e| Error::Io(std::io::Error::other(format!("GET {url} failed: {e}"))))?;
        let status = resp.status().as_u16();
        if status == HTTP_STATUS_NOT_FOUND {
            return Ok(None);
        }
        if status == HTTP_STATUS_PARTIAL_CONTENT
            && let Some(cr_val) = resp.headers().get(reqwest::header::CONTENT_RANGE)
        {
            match cr_val.to_str() {
                Ok(cr) => {
                    if let Some(total) = parse_content_range_total_bytes(cr) {
                        return Ok(Some(total));
                    }
                }
                Err(err) => {
                    tracing::trace!(?err, "non-ASCII Content-Range header");
                }
            }
        }
        if status == HTTP_STATUS_OK {
            if let Some(cl) = resp.content_length() {
                return Ok(Some(cl));
            }
            let bytes = resp
                .bytes()
                .await
                .map_err(|e| Error::Io(std::io::Error::other(format!("read {url}: {e}"))))?;
            return Ok(Some(bytes.len() as u64));
        }
        Err(Error::Io(std::io::Error::other(format!(
            "HTTP Range probe to {url} failed with status {status} (server must support Range: bytes=0-0)"
        ))))
    }

    async fn fetch_full_async(client: &reqwest::Client, url: &str) -> Result<Option<Vec<u8>>> {
        let resp = client
            .get(url)
            .send()
            .await
            .map_err(|e| Error::Io(std::io::Error::other(format!("GET {url} failed: {e}"))))?;
        let status = resp.status().as_u16();
        if status == HTTP_STATUS_NOT_FOUND {
            return Ok(None);
        }
        if status != HTTP_STATUS_OK {
            return Err(Error::Io(std::io::Error::other(format!(
                "GET {url} returned HTTP {status}"
            ))));
        }
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| Error::Io(std::io::Error::other(format!("body {url} failed: {e}"))))?;
        if bytes.len() > MAX_REMOTE_METADATA_FILE_BYTES {
            return Err(Error::Config(format!(
                "remote metadata file {url} ({} B) exceeds {MAX_REMOTE_METADATA_FILE_BYTES} B cap",
                bytes.len()
            )));
        }
        Ok(Some(bytes.to_vec()))
    }

    async fn fetch_range_async(
        client: &reqwest::Client,
        url: &str,
        offset: u64,
        len: usize,
    ) -> Result<Vec<u8>> {
        let end_inclusive = offset + (len as u64) - 1;
        let range_hdr = format!("bytes={offset}-{end_inclusive}");
        let resp = client
            .get(url)
            .header(reqwest::header::RANGE, &range_hdr)
            .send()
            .await
            .map_err(|e| Error::Io(std::io::Error::other(format!("Range {url} failed: {e}"))))?;
        let status = resp.status().as_u16();
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| Error::Io(std::io::Error::other(format!("Range body {url}: {e}"))))?;
        if status == HTTP_STATUS_PARTIAL_CONTENT {
            return Ok(bytes.to_vec());
        }
        if status == HTTP_STATUS_OK {
            let start = usize::try_from(offset).map_err(|_e| {
                Error::InvalidShape("HTTP 200 fallback offset overflow".to_owned())
            })?;
            let slice = bytes.get(start..start + len).ok_or_else(|| {
                Error::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!(
                        "HTTP 200 fallback slice {start}..{} out of bounds",
                        start + len
                    ),
                ))
            })?;
            return Ok(slice.to_vec());
        }
        Err(Error::Io(std::io::Error::other(format!(
            "HTTP Range {range_hdr} on {url} failed with status {status}"
        ))))
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native_client::RemoteHttpPackClient;

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use super::*;

    #[derive(Debug)]
    struct CountingFetcher {
        backing: Vec<u8>,
        calls: AtomicUsize,
    }

    impl RangeFetcher for CountingFetcher {
        fn fetch_range(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let start = usize::try_from(offset)
                .map_err(|err| Error::InvalidShape(format!("offset overflow: {err}")))?;
            let end = start.saturating_add(dst.len());
            let slice = self.backing.get(start..end).ok_or_else(|| {
                Error::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "test range out of bounds",
                ))
            })?;
            dst.copy_from_slice(slice);
            Ok(())
        }
    }

    #[test]
    fn test_blob_lru_cache_hits_evicts_and_clears_on_dont_need() -> Result<()> {
        let blob_len = HTTP_RANGE_PAGE_BYTES + 4_096;
        let total = blob_len * 3;
        let backing: Vec<u8> = (0..total)
            .map(|i| {
                u8::try_from(i % 251)
                    .map_err(|err| Error::InvalidShape(format!("byte overflow: {err}")))
            })
            .collect::<Result<Vec<u8>>>()?;
        let fetcher = Arc::new(CountingFetcher {
            backing: backing.clone(),
            calls: AtomicUsize::new(0),
        });
        let fetcher_cloned = Arc::clone(&fetcher);
        let fetcher_dyn: Arc<dyn RangeFetcher> = fetcher_cloned;
        let src = HttpRangeByteSource::with_cache_budgets(
            "http://example.invalid/shard.bin",
            total as u64,
            fetcher_dyn,
            DEFAULT_HTTP_RANGE_CACHE_BYTES,
            blob_len * 2,
        );
        let mut buf = vec![0_u8; blob_len];

        src.read_exact_at(0, &mut buf)?;
        assert_eq!(fetcher.calls.load(Ordering::Relaxed), 1);
        assert_eq!(buf.as_slice(), backing.get(..blob_len).unwrap_or(&[]));

        // Repeat large read hits BlobLruCache without issuing a second Range fetch.
        buf.fill(0);
        src.read_exact_at(0, &mut buf)?;
        assert_eq!(fetcher.calls.load(Ordering::Relaxed), 1);
        assert_eq!(buf.as_slice(), backing.get(..blob_len).unwrap_or(&[]));

        // Second + third distinct blobs exceed 2-blob budget, evicting offset 0.
        src.read_exact_at(blob_len as u64, &mut buf)?;
        src.read_exact_at((blob_len * 2) as u64, &mut buf)?;
        assert_eq!(fetcher.calls.load(Ordering::Relaxed), 3);

        src.read_exact_at((blob_len * 2) as u64, &mut buf)?;
        assert_eq!(fetcher.calls.load(Ordering::Relaxed), 3);

        src.read_exact_at(0, &mut buf)?;
        assert_eq!(fetcher.calls.load(Ordering::Relaxed), 4);

        // Advice::DontNeed clears cached blobs so the next read re-fetches.
        src.advise(0..total, Advice::DontNeed)?;
        src.read_exact_at(0, &mut buf)?;
        assert_eq!(fetcher.calls.load(Ordering::Relaxed), 5);
        Ok(())
    }

    #[test]
    fn test_blob_lru_zero_budget_bypasses_large_reads() -> Result<()> {
        let blob_len = HTTP_RANGE_PAGE_BYTES + 1_024;
        let fetcher = Arc::new(CountingFetcher {
            backing: vec![0x5A_u8; blob_len],
            calls: AtomicUsize::new(0),
        });
        let fetcher_cloned = Arc::clone(&fetcher);
        let fetcher_dyn: Arc<dyn RangeFetcher> = fetcher_cloned;
        let src = HttpRangeByteSource::with_cache_budgets(
            "http://example.invalid/uncached.bin",
            blob_len as u64,
            fetcher_dyn,
            DEFAULT_HTTP_RANGE_CACHE_BYTES,
            DEFAULT_HTTP_RANGE_BLOB_CACHE_BYTES,
        );
        let mut buf = vec![0_u8; blob_len];
        src.read_exact_at(0, &mut buf)?;
        src.read_exact_at(0, &mut buf)?;
        assert_eq!(fetcher.calls.load(Ordering::Relaxed), 2);
        Ok(())
    }
}
