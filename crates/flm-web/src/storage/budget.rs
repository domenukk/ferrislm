//! Platform-adaptive concurrent `FileSystemSyncAccessHandle` budget detection (`L181.C`).
//!
//! Browsers cap concurrent exclusive `FileSystemSyncAccessHandle` descriptors per Dedicated
//! Web Worker (particularly Safari/`WebKit` and constrained mobile browser tabs). Bounding
//! [`super::OpfsHandleMultiplexer`] with a deterministic LRU budget prevents handle exhaustion
//! across multi-shard checkpoints (such as `edge0-35b`) while leaving headroom for durable
//! [`crate::OpfsChatStore`] and [`crate::OpfsConfigStore`] handles.

/// Smallest permitted concurrent `FileSystemSyncAccessHandle` cache capacity.
pub const MIN_OPFS_HANDLE_BUDGET: usize = 1;

/// Conservative concurrent `FileSystemSyncAccessHandle` budget on mobile or sub-4 GiB tabs.
pub const MOBILE_OPFS_HANDLE_BUDGET: usize = 4;

/// Concurrent `FileSystemSyncAccessHandle` budget on desktop Safari / `WebKit` workers.
pub const SAFARI_OPFS_HANDLE_BUDGET: usize = 6;

/// Default cross-browser concurrent `FileSystemSyncAccessHandle` budget.
pub const DEFAULT_OPFS_HANDLE_BUDGET: usize = 8;

/// Concurrent `FileSystemSyncAccessHandle` budget on desktop Chromium workers.
pub const CHROMIUM_OPFS_HANDLE_BUDGET: usize = 12;

/// Tab available-memory threshold (`4 GiB`) below which [`MOBILE_OPFS_HANDLE_BUDGET`] applies.
const MOBILE_HANDLE_BUDGET_RAM_THRESHOLD_BYTES: u64 = 4 * 1024 * 1024 * 1024;

const UA_TOKEN_MOBILE: &str = "mobile";
const UA_TOKEN_ANDROID: &str = "android";
const UA_TOKEN_IPHONE: &str = "iphone";
const UA_TOKEN_IPAD: &str = "ipad";
const UA_TOKEN_SAFARI: &str = "safari";
const UA_TOKEN_CHROME: &str = "chrome";
const UA_TOKEN_CHROMIUM: &str = "chromium";
const UA_TOKEN_CRIOS: &str = "crios";
const UA_TOKEN_EDG: &str = "edg";

/// Compute the deterministic concurrent `FileSystemSyncAccessHandle` budget from an optional
/// browser `User-Agent` string and optional available tab RAM in bytes.
#[must_use]
pub fn classify_opfs_handle_budget(
    user_agent: Option<&str>,
    available_ram_bytes: Option<u64>,
) -> usize {
    if available_ram_bytes.is_some_and(|bytes| bytes <= MOBILE_HANDLE_BUDGET_RAM_THRESHOLD_BYTES) {
        return MOBILE_OPFS_HANDLE_BUDGET;
    }

    let Some(raw_ua) = user_agent.map(str::trim).filter(|ua| !ua.is_empty()) else {
        return DEFAULT_OPFS_HANDLE_BUDGET;
    };
    let ua = raw_ua.to_ascii_lowercase();

    if ua.contains(UA_TOKEN_MOBILE)
        || ua.contains(UA_TOKEN_ANDROID)
        || ua.contains(UA_TOKEN_IPHONE)
        || ua.contains(UA_TOKEN_IPAD)
    {
        return MOBILE_OPFS_HANDLE_BUDGET;
    }

    let is_chromium_family = ua.contains(UA_TOKEN_CHROME)
        || ua.contains(UA_TOKEN_CHROMIUM)
        || ua.contains(UA_TOKEN_CRIOS)
        || ua.contains(UA_TOKEN_EDG);
    if ua.contains(UA_TOKEN_SAFARI) && !is_chromium_family {
        return SAFARI_OPFS_HANDLE_BUDGET;
    }
    if is_chromium_family {
        return CHROMIUM_OPFS_HANDLE_BUDGET;
    }

    DEFAULT_OPFS_HANDLE_BUDGET
}

#[cfg(target_arch = "wasm32")]
fn current_browser_user_agent() -> Option<String> {
    use wasm_bindgen::JsCast;

    if let Some(window) = web_sys::window() {
        return match window.navigator().user_agent() {
            Ok(ua) => Some(ua),
            Err(err) => {
                tracing::debug!(error = ?err, "Window navigator.userAgent unavailable");
                None
            }
        };
    }
    match js_sys::global().dyn_into::<web_sys::WorkerGlobalScope>() {
        Ok(worker) => match worker.navigator().user_agent() {
            Ok(ua) => Some(ua),
            Err(err) => {
                tracing::debug!(error = ?err, "Worker navigator.userAgent unavailable");
                None
            }
        },
        Err(err) => {
            tracing::debug!(error = ?err, "WorkerGlobalScope unavailable for userAgent lookup");
            None
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
const fn current_browser_user_agent() -> Option<String> {
    None
}

/// Detect the concurrent `FileSystemSyncAccessHandle` budget for the active runtime environment.
#[must_use]
pub fn detect_platform_opfs_handle_budget() -> usize {
    let ua = current_browser_user_agent();
    let available_ram = flm_common::sys_mem::host_reported_memory().map(|mem| mem.available_bytes);
    classify_opfs_handle_budget(ua.as_deref(), available_ram)
}
