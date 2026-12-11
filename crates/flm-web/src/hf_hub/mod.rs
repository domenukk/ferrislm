//! Direct `HuggingFace` Hub browser resolver & resumable zero-Wasm-heap OPFS downloader (`L66.2`, `docs/design/web_engine.md` §13.2).

pub mod transport;
pub use transport::{
    CONTROL_POLL_SLICE_MS, FetchHubTransport, HEADER_RETRY_AFTER, HTTP_STATUS_BAD_GATEWAY,
    HTTP_STATUS_GATEWAY_TIMEOUT, HTTP_STATUS_INTERNAL_SERVER_ERROR, HTTP_STATUS_REQUEST_TIMEOUT,
    HTTP_STATUS_SERVICE_UNAVAILABLE, HTTP_STATUS_TOO_MANY_REQUESTS, PART_PROGRESS_META_SUFFIX,
    compute_retry_backoff_ms, extract_retry_after_from_http_headers, format_range_header,
    is_retryable_http_status, parse_retry_after_ms, sleep_interruptible_ms,
};

pub mod client;
pub mod registry;
pub mod selection;
pub mod types;

#[cfg(test)]
mod tests;

pub use client::{HfHubBrowserClient, is_required_model_file};
pub use flm_get::HubToken;
pub use registry::{compute_sha256_hex, part_meta_opfs_key};
pub use selection::filter_browser_repo_siblings;
pub use types::*;
