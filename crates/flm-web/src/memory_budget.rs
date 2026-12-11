#![forbid(unsafe_code)]
//! Memory budget, mobile tab ceilings, streaming window cap, and load-death breadcrumb for
//! browser/PWA execution (`pooled#207`).
//!
//! Enforces measured per-tab memory caps (`1.0 GiB` on iOS/iPadOS Safari, `0.5 / 1.0 / 2.0 GiB`
//! on Android browsers, uncapped on desktop), bounded `8 MiB` stream backpressure windows, and
//! persistent `LoadDeathBreadcrumb` detection so mobile tabs never loop into silent Jetsam kills.

use serde::{Deserialize, Serialize};

/// Bytes per GiB (`1024^3`).
const GIB: u64 = 1024 * 1024 * 1024;

/// Bounded in-flight streaming buffer window (`8 MiB`) enforcing download backpressure on mobile.
pub const MAX_STREAM_WINDOW_BYTES: usize = 8 * 1024 * 1024;

/// Measured iOS / iPadOS Safari & PWA per-tab WebGPU/WASM ceiling (`1.0 GiB`, `pooled#207`).
pub const IOS_SAFARI_TAB_CAP_BYTES: u64 = GIB;
/// Measured Android browser per-tab ceiling for `<= 2 GiB` devices (`0.5 GiB`).
pub const ANDROID_LOW_RAM_TAB_CAP_BYTES: u64 = GIB >> 1;
/// Measured Android browser per-tab ceiling for `3..=7 GiB` devices (`1.0 GiB`).
pub const ANDROID_MID_RAM_TAB_CAP_BYTES: u64 = GIB;
/// Measured Android browser per-tab ceiling for `>= 8 GiB` devices (`2.0 GiB`).
pub const ANDROID_HIGH_RAM_TAB_CAP_BYTES: u64 = 2 * GIB;
/// Low-RAM Android `navigator.deviceMemory` threshold (`<= 2 GiB`).
pub const ANDROID_LOW_MEMORY_THRESHOLD_GB: u8 = 2;
/// High-RAM Android `navigator.deviceMemory` threshold (`>= 8 GiB`).
pub const ANDROID_HIGH_MEMORY_THRESHOLD_GB: u8 = 8;
/// Default assumed Android `deviceMemory` when omitted by the user agent (`4 GiB` -> `1.0 GiB` cap).
const DEFAULT_ANDROID_DEVICE_MEMORY_GB: u8 = 4;
/// Consecutive silent load kills at or above which a browser tab declines worker shards (`2`).
pub const BROWSER_MAX_RECOVERABLE_LOAD_DEATHS: u8 = 2;
/// Recommended OPFS / `localStorage` key for persisting [`LoadDeathBreadcrumb`].
pub const BROWSER_LOAD_DEATH_BREADCRUMB_KEY: &str = "flm_load_death_breadcrumb_v1";
/// OPFS filename storing the active in-flight [`LoadDeathBreadcrumb`] JSON record.
pub const BROWSER_LOAD_DEATH_BREADCRUMB_OPFS_FILE: &str = "flm_load_death_breadcrumb_v1.json";
/// Default layer span recorded when beginning a whole-model OPFS load breadcrumb (`2` layers so
/// a single crash halves the tab pledge via `ReducedBytes` and a second crash yields `ExcludeTab`).
pub const DEFAULT_BROWSER_LOAD_BREADCRUMB_LAYERS: usize = 2;

/// RAM assumed on a phone whose browser does not report `navigator.deviceMemory` (Safari, Firefox).
pub const UNREPORTED_MOBILE_DEVICE_MEMORY_BYTES: u64 = 4 * GIB;
/// RAM assumed on a desktop whose browser does not report `navigator.deviceMemory`.
pub const UNREPORTED_DESKTOP_DEVICE_MEMORY_BYTES: u64 = 8 * GIB;
/// Share of the device RAM one tab plans with on a phone, in eighths.
pub const MOBILE_TAB_SHARE_EIGHTHS: u64 = 3;
/// Share of the device RAM one tab plans with on a sub-8 GiB desktop, in eighths.
pub const DESKTOP_TAB_SHARE_EIGHTHS: u64 = 4;
/// W3C Device Memory specification ceiling (`8.0 GiB`).
pub const W3C_DEVICE_MEMORY_CAP_GIB: f64 = 8.0;
/// Share (`6/8 = 6 GiB`) planned for WebGPU slots on desktop hosts at the W3C `8 GiB` cap.
pub const DESKTOP_CAPPED_TAB_SHARE_EIGHTHS: u64 = 6;

const MOBILE_USER_AGENT_MARKERS: [&str; 4] = ["Mobi", "Android", "iPhone", "iPad"];
const IOS_USER_AGENT_MARKERS: [&str; 3] = ["iPhone", "iPad", "iPod"];
const ANDROID_USER_AGENT_MARKER: &str = "Android";
const IPADOS_DESKTOP_UA_MAC_MARKER: &str = "Macintosh";
const IPADOS_DESKTOP_UA_MOBILE_MARKER: &str = "Mobile/";

#[cfg(target_arch = "wasm32")]
const PROP_DEVICE_MEMORY: &str = "deviceMemory";
#[cfg(target_arch = "wasm32")]
const PROP_USER_AGENT_DATA: &str = "userAgentData";
#[cfg(target_arch = "wasm32")]
const PROP_MOBILE: &str = "mobile";
#[cfg(target_arch = "wasm32")]
const PROP_USER_AGENT: &str = "userAgent";

/// Strongly-typed browser memory cap policy (`pooled#207`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "platform", rename_all = "snake_case")]
pub enum BrowserMemoryPolicy {
    /// iOS / iPadOS `WebKit` browser or home-screen PWA (`1.0 GiB` strict tab cap).
    IosSafari,
    /// Android browser tab capped by rounded `navigator.deviceMemory` (`0.5 / 1.0 / 2.0 GiB`).
    AndroidBrowser {
        /// Reported or inferred device RAM in GiB.
        device_memory_gb: u8,
    },
    /// Desktop browser tab (no mobile Jetsam/LMK per-tab ceiling).
    Desktop,
}

/// Error returned when a requested model allocation exceeds a mobile browser's safe tab ceiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BrowserTabCapExceeded {
    /// Active mobile browser memory policy.
    pub policy: BrowserMemoryPolicy,
    /// Required resident model/KV allocation in bytes.
    pub required_bytes: u64,
    /// Hard per-tab memory ceiling in bytes.
    pub ceiling_bytes: u64,
}

impl BrowserMemoryPolicy {
    /// Classifies the active browser runtime from `navigator.userAgent`, `navigator.deviceMemory`,
    /// and optional `navigator.userAgentData.mobile`.
    #[must_use]
    pub fn detect(
        user_agent: &str,
        device_memory_gib: Option<f64>,
        mobile_hint: Option<bool>,
    ) -> Self {
        let is_ios = IOS_USER_AGENT_MARKERS
            .iter()
            .any(|marker| user_agent.contains(marker))
            || (user_agent.contains(IPADOS_DESKTOP_UA_MAC_MARKER)
                && user_agent.contains(IPADOS_DESKTOP_UA_MOBILE_MARKER));
        if is_ios {
            return Self::IosSafari;
        }
        let is_android = user_agent.contains(ANDROID_USER_AGENT_MARKER);
        let is_other_mobile = mobile_hint.unwrap_or_else(|| is_mobile_user_agent(user_agent));
        if is_android || is_other_mobile {
            let gb = quantize_device_memory_gb(device_memory_gib);
            if device_memory_gib.is_none() && !is_android {
                return Self::IosSafari;
            }
            return Self::AndroidBrowser {
                device_memory_gb: gb,
            };
        }
        Self::Desktop
    }

    /// Maximum resident bytes a single tab may safely allocate (`None` on uncapped `Desktop`).
    #[must_use]
    pub const fn max_tab_bytes(self) -> Option<u64> {
        match self {
            Self::IosSafari => Some(IOS_SAFARI_TAB_CAP_BYTES),
            Self::AndroidBrowser { device_memory_gb } => {
                if device_memory_gb <= ANDROID_LOW_MEMORY_THRESHOLD_GB {
                    Some(ANDROID_LOW_RAM_TAB_CAP_BYTES)
                } else if device_memory_gb < ANDROID_HIGH_MEMORY_THRESHOLD_GB {
                    Some(ANDROID_MID_RAM_TAB_CAP_BYTES)
                } else {
                    Some(ANDROID_HIGH_RAM_TAB_CAP_BYTES)
                }
            }
            Self::Desktop => None,
        }
    }

    /// Clamps `budget.available_bytes` to [`Self::max_tab_bytes`] when running on a mobile tab.
    #[must_use]
    pub const fn clamp_budget(self, budget: BrowserMemoryBudget) -> BrowserMemoryBudget {
        match self.max_tab_bytes() {
            Some(cap) if budget.available_bytes > cap => BrowserMemoryBudget {
                total_bytes: budget.total_bytes,
                available_bytes: cap,
            },
            _ => budget,
        }
    }

    /// Verifies that `required_bytes` fits within this browser tab's safe memory ceiling.
    ///
    /// # Errors
    /// Returns [`BrowserTabCapExceeded`] when `required_bytes` exceeds [`Self::max_tab_bytes`].
    pub const fn check_model_fit(self, required_bytes: u64) -> Result<(), BrowserTabCapExceeded> {
        if let Some(ceiling_bytes) = self.max_tab_bytes()
            && required_bytes > ceiling_bytes
        {
            return Err(BrowserTabCapExceeded {
                policy: self,
                required_bytes,
                ceiling_bytes,
            });
        }
        Ok(())
    }
}

fn quantize_device_memory_gb(device_memory_gib: Option<f64>) -> u8 {
    let Some(raw) = device_memory_gib.filter(|v| v.is_finite() && *v > 0.0) else {
        return DEFAULT_ANDROID_DEVICE_MEMORY_GB;
    };
    let clamped = raw.floor().clamp(1.0, f64::from(u8::MAX));
    match format!("{clamped:.0}").parse::<u8>() {
        Ok(gb) => gb,
        Err(err) => {
            tracing::debug!(%err, raw, "deviceMemory rounding fell back to default Android bucket");
            DEFAULT_ANDROID_DEVICE_MEMORY_GB
        }
    }
}

/// Post-crash memory action derived from an un-cleared browser [`LoadDeathBreadcrumb`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "action", content = "bytes", rename_all = "snake_case")]
pub enum BrowserPostCrashAction {
    /// No prior un-cleared load crash: full policy-clamped budget is allowed.
    Unchanged,
    /// Single prior crash on a multi-layer shard: reduce pledge to `bytes` (`>= 1` layer).
    ReducedBytes(u64),
    /// Repeated (`>= 2`) or single-layer crash: keep tab in ask-only mode without loading weights.
    ExcludeTab,
}

/// Serializable browser crash breadcrumb written before WebGPU model load and cleared once ready.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadDeathBreadcrumb {
    /// Model identifier being loaded when the breadcrumb was written.
    pub model_id: String,
    /// Inclusive start decoder layer (`0` for full single-tab models).
    pub start_layer: usize,
    /// Exclusive end decoder layer.
    pub end_layer: usize,
    /// Memory bytes pledged for the in-flight load attempt.
    pub pledged_bytes: u64,
    /// Consecutive un-cleared load deaths observed for `model_id` (`1` on first attempt).
    pub consecutive_deaths: u8,
    /// Last memory pledge that completed loading cleanly for `model_id`, if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_clean_pledge_bytes: Option<u64>,
    /// Wall-clock timestamp in Unix epoch milliseconds when load began.
    pub started_at_ms: u64,
}

impl LoadDeathBreadcrumb {
    /// Advances from an optional prior un-cleared breadcrumb for `model_id` to the next attempt.
    #[must_use]
    pub fn begin_attempt(
        prior: Option<&Self>,
        model_id: impl Into<String>,
        start_layer: usize,
        end_layer: usize,
        pledged_bytes: u64,
        started_at_ms: u64,
    ) -> Self {
        let model_id = model_id.into();
        let matching_prior = prior.filter(|prev| prev.model_id == model_id);
        let consecutive_deaths = match matching_prior {
            Some(prev) => prev.consecutive_deaths.saturating_add(1),
            None => 1,
        };
        let last_clean_pledge_bytes = matching_prior.and_then(|prev| prev.last_clean_pledge_bytes);
        Self {
            model_id,
            start_layer,
            end_layer,
            pledged_bytes,
            consecutive_deaths,
            last_clean_pledge_bytes,
            started_at_ms,
        }
    }

    /// Encodes this breadcrumb as canonical JSON for OPFS or `localStorage` persistence.
    ///
    /// # Errors
    /// Returns [`serde_json::Error`] if serialization fails.
    pub fn encode_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    /// Decodes a previously persisted JSON breadcrumb.
    ///
    /// # Errors
    /// Returns [`serde_json::Error`] if `raw` is malformed.
    pub fn decode_json(raw: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(raw)
    }

    /// Computes the [`BrowserPostCrashAction`] when `self` was left behind by a killed tab load.
    #[must_use]
    pub fn post_crash_action(&self, layer_bytes: u64) -> BrowserPostCrashAction {
        let layers_attempted = self.end_layer.saturating_sub(self.start_layer);
        if self.consecutive_deaths == 0 {
            return BrowserPostCrashAction::Unchanged;
        }
        if self.consecutive_deaths >= BROWSER_MAX_RECOVERABLE_LOAD_DEATHS || layers_attempted <= 1 {
            return BrowserPostCrashAction::ExcludeTab;
        }
        let half_pledge = self.pledged_bytes.div_euclid(2);
        let half_layers = (layers_attempted.div_euclid(2) as u64).saturating_mul(layer_bytes);
        BrowserPostCrashAction::ReducedBytes(layer_bytes.max(half_pledge.min(half_layers)))
    }
}

/// Memory a browser tab reports to the planners.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BrowserMemoryBudget {
    /// Device RAM the browser reported, or the assumed default.
    pub total_bytes: u64,
    /// Memory this tab plans with.
    pub available_bytes: u64,
}

/// Budget for a tab on a device with `device_memory_gib` of RAM that runs on a phone when `mobile`.
#[must_use]
pub fn browser_memory_budget(device_memory_gib: Option<f64>, mobile: bool) -> BrowserMemoryBudget {
    let reported_bytes = device_memory_gib
        .filter(|gib| gib.is_finite() && *gib > 0.0)
        .map(|gib| {
            let scaled = gib * f64::from(1_u32 << 30);
            match std::time::Duration::try_from_secs_f64(scaled) {
                Ok(dur) => dur.as_secs(),
                Err(err) => {
                    tracing::debug!(?err, gib, "deviceMemory GiB overflowed u64 byte range");
                    u64::MAX
                }
            }
        });
    let total_bytes = reported_bytes.unwrap_or(if mobile {
        UNREPORTED_MOBILE_DEVICE_MEMORY_BYTES
    } else {
        UNREPORTED_DESKTOP_DEVICE_MEMORY_BYTES
    });
    let is_spec_capped_desktop = !mobile
        && device_memory_gib.is_some_and(|gib| gib.is_finite() && gib >= W3C_DEVICE_MEMORY_CAP_GIB);
    let share_eighths = if mobile {
        MOBILE_TAB_SHARE_EIGHTHS
    } else if is_spec_capped_desktop {
        DESKTOP_CAPPED_TAB_SHARE_EIGHTHS
    } else {
        DESKTOP_TAB_SHARE_EIGHTHS
    };
    BrowserMemoryBudget {
        total_bytes,
        available_bytes: (total_bytes >> 3).saturating_mul(share_eighths),
    }
}

/// Computes the effective [`BrowserMemoryBudget`] enforcing [`BrowserMemoryPolicy`] tab ceilings
/// (`1.0 GiB` iOS Safari, `0.5 / 1.0 / 2.0 GiB` Android browser, uncapped desktop).
#[must_use]
pub fn browser_memory_budget_for_user_agent(
    user_agent: &str,
    device_memory_gib: Option<f64>,
    mobile_hint: Option<bool>,
) -> (BrowserMemoryPolicy, BrowserMemoryBudget) {
    let policy = BrowserMemoryPolicy::detect(user_agent, device_memory_gib, mobile_hint);
    let is_mobile = !matches!(policy, BrowserMemoryPolicy::Desktop);
    let base = browser_memory_budget(device_memory_gib, is_mobile);
    (policy, policy.clamp_budget(base))
}

/// Whether a user-agent string belongs to a phone or tablet browser.
#[must_use]
pub fn is_mobile_user_agent(user_agent: &str) -> bool {
    MOBILE_USER_AGENT_MARKERS
        .iter()
        .any(|marker| user_agent.contains(marker))
}

/// Read the browser's memory hints, enforce mobile Safari/Android tab caps, and report the budget.
#[cfg(target_arch = "wasm32")]
pub fn report_browser_memory_to_planner() {
    let navigator = crate::probe::navigator_js();
    let read = |object: &wasm_bindgen::JsValue, key: &str| match js_sys::Reflect::get(
        object,
        &wasm_bindgen::JsValue::from_str(key),
    ) {
        Ok(value) => Some(value),
        Err(err) => {
            tracing::debug!(?err, key, "failed reading browser navigator property");
            None
        }
    };
    let device_memory_gib = navigator
        .as_ref()
        .and_then(|nav| read(nav, PROP_DEVICE_MEMORY))
        .and_then(|value| value.as_f64());
    let mobile_hint = navigator
        .as_ref()
        .and_then(|nav| read(nav, PROP_USER_AGENT_DATA))
        .filter(wasm_bindgen::JsValue::is_object)
        .and_then(|data| read(&data, PROP_MOBILE))
        .and_then(|value| value.as_bool());
    let user_agent_opt = navigator
        .as_ref()
        .and_then(|nav| read(nav, PROP_USER_AGENT))
        .and_then(|value| value.as_string());
    let user_agent = user_agent_opt.as_deref().unwrap_or("");
    let (policy, budget) =
        browser_memory_budget_for_user_agent(user_agent, device_memory_gib, mobile_hint);
    flm_common::sys_mem::set_host_reported_memory(budget.total_bytes, budget.available_bytes);
    tracing::info!(
        ?policy,
        ?device_memory_gib,
        total_bytes = budget.total_bytes,
        available_bytes = budget.available_bytes,
        max_stream_window_bytes = MAX_STREAM_WINDOW_BYTES,
        "Reported the browser tab memory budget to the planners"
    );
}

/// Detects the current [`BrowserMemoryPolicy`] on `wasm32`.
#[cfg(target_arch = "wasm32")]
#[must_use]
pub fn active_browser_memory_policy() -> BrowserMemoryPolicy {
    let Some(nav) = crate::probe::navigator_js() else {
        return BrowserMemoryPolicy::Desktop;
    };
    let read = |key: &str| match js_sys::Reflect::get(&nav, &wasm_bindgen::JsValue::from_str(key)) {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::debug!(?err, key, "navigator property lookup failed");
            None
        }
    };
    let ua = read(PROP_USER_AGENT)
        .and_then(|v| v.as_string())
        .unwrap_or_else(String::new);
    let dev_mem = read(PROP_DEVICE_MEMORY).and_then(|v| v.as_f64());
    let mobile_hint = read(PROP_USER_AGENT_DATA)
        .filter(wasm_bindgen::JsValue::is_object)
        .and_then(|data| {
            match js_sys::Reflect::get(&data, &wasm_bindgen::JsValue::from_str(PROP_MOBILE)) {
                Ok(v) => v.as_bool(),
                Err(err) => {
                    tracing::debug!(?err, "navigator.userAgentData.mobile lookup failed");
                    None
                }
            }
        });
    BrowserMemoryPolicy::detect(&ua, dev_mem, mobile_hint)
}

/// Detects the current [`BrowserMemoryPolicy`] (`Desktop` on native host targets).
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub const fn active_browser_memory_policy() -> BrowserMemoryPolicy {
    BrowserMemoryPolicy::Desktop
}

/// Returns current wall-clock Unix epoch milliseconds for [`LoadDeathBreadcrumb::started_at_ms`].
#[must_use]
pub fn current_breadcrumb_epoch_ms() -> u64 {
    #[cfg(target_arch = "wasm32")]
    {
        let raw_ms = js_sys::Date::now();
        if raw_ms.is_finite() && raw_ms > 0.0 {
            let floored = raw_ms.floor();
            match format!("{floored:.0}").parse::<u64>() {
                Ok(ms) => ms,
                Err(err) => {
                    tracing::debug!(%err, raw_ms, "failed parsing Date.now() ms as u64");
                    0
                }
            }
        } else {
            0
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
            Ok(dur) => match u64::try_from(dur.as_millis()) {
                Ok(ms) => ms,
                Err(err) => {
                    tracing::debug!(%err, "epoch milliseconds overflowed u64");
                    u64::MAX
                }
            },
            Err(err) => {
                tracing::trace!(%err, "system clock precedes UNIX_EPOCH");
                0
            }
        }
    }
}

/// Reads any un-cleared [`LoadDeathBreadcrumb`] persisted in OPFS.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "OPFS sync handle JsFuture is !Send on wasm32 single-threaded runtime"
    )
)]
pub async fn read_opfs_load_death_breadcrumb(
    multiplexer: &crate::storage::OpfsHandleMultiplexer,
) -> Option<LoadDeathBreadcrumb> {
    match crate::opfs_handle::exists_opfs_file(BROWSER_LOAD_DEATH_BREADCRUMB_OPFS_FILE).await {
        Ok(true) => {}
        Ok(false) => return None,
        Err(err) => {
            tracing::debug!(%err, "failed checking OPFS load-death breadcrumb existence");
            return None;
        }
    }
    let bytes = match multiplexer
        .read_all_bytes_ephemeral(BROWSER_LOAD_DEATH_BREADCRUMB_OPFS_FILE)
        .await
    {
        Ok(raw) => raw,
        Err(err) => {
            tracing::warn!(%err, "failed reading OPFS load-death breadcrumb");
            return None;
        }
    };
    let text = match core::str::from_utf8(&bytes) {
        Ok(s) => s,
        Err(err) => {
            tracing::warn!(%err, "ignoring non-UTF-8 OPFS load-death breadcrumb");
            return None;
        }
    };
    match LoadDeathBreadcrumb::decode_json(text) {
        Ok(crumb) => Some(crumb),
        Err(err) => {
            tracing::warn!(%err, "ignoring corrupt OPFS load-death breadcrumb JSON");
            None
        }
    }
}

/// Inspects any un-cleared OPFS [`LoadDeathBreadcrumb`] on startup or before model load and lowers
/// the planner's reported browser tab memory budget when a prior load crashed.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "OPFS sync handle JsFuture is !Send on wasm32 single-threaded runtime"
    )
)]
pub async fn apply_prior_load_death_cap_from_opfs(
    multiplexer: &crate::storage::OpfsHandleMultiplexer,
    model_id: Option<&str>,
) -> Option<(LoadDeathBreadcrumb, BrowserPostCrashAction)> {
    let crumb = read_opfs_load_death_breadcrumb(multiplexer).await?;
    if let Some(expected_model) = model_id
        && crumb.model_id != expected_model
    {
        return None;
    }
    let layers = crumb.end_layer.saturating_sub(crumb.start_layer);
    let approx_layer_bytes = if layers == 0 {
        crumb.pledged_bytes
    } else {
        crumb.pledged_bytes.div_ceil(layers as u64)
    };
    let action = crumb.post_crash_action(approx_layer_bytes);
    match action {
        BrowserPostCrashAction::Unchanged => {}
        BrowserPostCrashAction::ReducedBytes(cap) => {
            if let Some(current) = flm_common::sys_mem::host_reported_memory()
                && current.available_bytes > cap
            {
                flm_common::sys_mem::set_host_reported_memory(current.total_bytes, cap);
                tracing::warn!(
                    model = %crumb.model_id,
                    consecutive_deaths = crumb.consecutive_deaths,
                    previous_available_bytes = current.available_bytes,
                    capped_available_bytes = cap,
                    "Lowered browser memory pledge after un-cleared prior load-death breadcrumb"
                );
            }
        }
        BrowserPostCrashAction::ExcludeTab => {
            tracing::warn!(
                model = %crumb.model_id,
                consecutive_deaths = crumb.consecutive_deaths,
                "Detected repeated un-cleared browser load deaths; keeping tab memory pledge clamped"
            );
        }
    }
    Some((crumb, action))
}

/// Applies any prior crash cap and persists a fresh [`LoadDeathBreadcrumb`] in OPFS before an
/// OPFS/WebGPU model load starts. Returns the matching prior breadcrumb (if any) plus its action.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "OPFS sync handle JsFuture is !Send on wasm32 single-threaded runtime"
    )
)]
pub async fn begin_opfs_load_death_breadcrumb(
    multiplexer: &crate::storage::OpfsHandleMultiplexer,
    model_id: &str,
    start_layer: usize,
    end_layer: usize,
    started_at_ms: u64,
) -> Option<(LoadDeathBreadcrumb, BrowserPostCrashAction)> {
    let prior = apply_prior_load_death_cap_from_opfs(multiplexer, Some(model_id)).await;
    let pledged_bytes =
        flm_common::sys_mem::host_reported_memory().map_or(0, |m| m.available_bytes);
    let prior_ref = prior.as_ref().map(|(crumb, _action)| crumb);
    let next = LoadDeathBreadcrumb::begin_attempt(
        prior_ref,
        model_id,
        start_layer,
        end_layer,
        pledged_bytes,
        started_at_ms,
    );
    write_opfs_load_death_breadcrumb(multiplexer, &next).await;
    prior
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "OPFS sync handle JsFuture is !Send on wasm32 single-threaded runtime"
    )
)]
async fn write_opfs_load_death_breadcrumb(
    multiplexer: &crate::storage::OpfsHandleMultiplexer,
    crumb: &LoadDeathBreadcrumb,
) {
    match crumb.encode_json() {
        Ok(encoded) => {
            if let Err(err) = multiplexer
                .write_all_bytes_ephemeral(
                    BROWSER_LOAD_DEATH_BREADCRUMB_OPFS_FILE,
                    encoded.as_bytes(),
                )
                .await
            {
                tracing::warn!(%err, "failed persisting OPFS load-death breadcrumb");
            }
        }
        Err(err) => {
            tracing::warn!(%err, "failed serializing OPFS load-death breadcrumb");
        }
    }
}

/// Removes the in-flight OPFS [`LoadDeathBreadcrumb`] after a model finishes loading cleanly.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "OPFS sync handle JsFuture is !Send on wasm32 single-threaded runtime"
    )
)]
pub async fn disarm_opfs_load_death_breadcrumb(
    multiplexer: &crate::storage::OpfsHandleMultiplexer,
) {
    if let Err(err) = multiplexer.close_file(BROWSER_LOAD_DEATH_BREADCRUMB_OPFS_FILE) {
        tracing::debug!(%err, "failed closing OPFS load-death breadcrumb handle before removal");
    }
    if let Err(err) =
        crate::opfs_handle::remove_opfs_file(BROWSER_LOAD_DEATH_BREADCRUMB_OPFS_FILE).await
    {
        tracing::debug!(%err, "failed removing OPFS load-death breadcrumb");
    }
}

/// Restores `prior` (or removes the breadcrumb when `prior` is `None`) after an orderly non-OOM
/// load error so non-crash failures never falsely escalate `consecutive_deaths`.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "OPFS sync handle JsFuture is !Send on wasm32 single-threaded runtime"
    )
)]
pub async fn restore_or_disarm_opfs_load_death_breadcrumb(
    multiplexer: &crate::storage::OpfsHandleMultiplexer,
    prior: Option<&LoadDeathBreadcrumb>,
) {
    match prior {
        Some(prev) => write_opfs_load_death_breadcrumb(multiplexer, prev).await,
        None => disarm_opfs_load_death_breadcrumb(multiplexer).await,
    }
}

/// Post-load settlement action for the OPFS [`LoadDeathBreadcrumb`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OpfsLoadBreadcrumbSettlement<'a> {
    /// Persist `Some(prev)` (non-OOM failure) or remove `None` (clean load / no prior breadcrumb).
    Settle(Option<&'a LoadDeathBreadcrumb>),
    /// Out-of-memory load failure: keep the escalated breadcrumb persisted across reloads.
    KeepEscalated,
}

fn is_oom_load_error(err: &crate::error::WebError) -> bool {
    matches!(
        err,
        crate::error::WebError::Engine(msg)
            if msg.contains("Out of memory")
                || msg.contains("out of memory")
                || msg.contains("failed to allocate")
    )
}

fn evaluate_opfs_load_death_exclusion(
    prior: Option<&(LoadDeathBreadcrumb, BrowserPostCrashAction)>,
    policy: BrowserMemoryPolicy,
) -> Result<(), (&LoadDeathBreadcrumb, crate::error::WebError)> {
    if let Some((crumb, BrowserPostCrashAction::ExcludeTab)) = prior
        && !matches!(policy, BrowserMemoryPolicy::Desktop)
    {
        return Err((
            crumb,
            crate::error::WebError::Capability(format!(
                "Refusing to reload '{}' after {} consecutive browser memory kills; choose a smaller quantization or use ask-only mode",
                crumb.model_id, crumb.consecutive_deaths
            )),
        ));
    }
    Ok(())
}

/// Decides how to settle the OPFS [`LoadDeathBreadcrumb`] once a model load returns `load_res`.
#[must_use]
pub(crate) fn settle_opfs_load_death_breadcrumb<'a, T>(
    prior: Option<&'a LoadDeathBreadcrumb>,
    load_res: &crate::error::Result<T>,
) -> OpfsLoadBreadcrumbSettlement<'a> {
    match load_res {
        Ok(_loaded) => OpfsLoadBreadcrumbSettlement::Settle(None),
        Err(err) => {
            if is_oom_load_error(err) {
                OpfsLoadBreadcrumbSettlement::KeepEscalated
            } else {
                OpfsLoadBreadcrumbSettlement::Settle(prior)
            }
        }
    }
}

/// Reports browser memory (on `wasm32`), persists the in-flight OPFS [`LoadDeathBreadcrumb`],
/// and rejects repeated mobile crash loops under `policy` before loading a model (`SafeTensors`,
/// `GGUF`, or `StrataPack`).
///
/// # Errors
/// Returns [`crate::error::WebError::Capability`] if a non-desktop tab hit repeated un-cleared
/// load crashes for `model_id`.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "OPFS sync handle JsFuture is !Send on wasm32 single-threaded runtime"
    )
)]
pub(crate) async fn arm_opfs_load_death_breadcrumb(
    multiplexer: &crate::storage::OpfsHandleMultiplexer,
    model_id: &str,
    policy: BrowserMemoryPolicy,
) -> crate::error::Result<Option<LoadDeathBreadcrumb>> {
    #[cfg(target_arch = "wasm32")]
    report_browser_memory_to_planner();

    let prior = begin_opfs_load_death_breadcrumb(
        multiplexer,
        model_id,
        0,
        DEFAULT_BROWSER_LOAD_BREADCRUMB_LAYERS,
        current_breadcrumb_epoch_ms(),
    )
    .await;
    if let Err((prev, err)) = evaluate_opfs_load_death_exclusion(prior.as_ref(), policy) {
        restore_or_disarm_opfs_load_death_breadcrumb(multiplexer, Some(prev)).await;
        return Err(err);
    }
    Ok(prior.map(|(crumb, _action)| crumb))
}

#[cfg(test)]
mod tests {
    use super::*;

    const IPHONE_UA: &str = "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1";
    const IPAD_DESKTOP_UA: &str = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1";
    const ANDROID_UA: &str = "Mozilla/5.0 (Linux; Android 15; Pixel 9 Pro) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Mobile Safari/537.36";
    const MAC_DESKTOP_UA: &str = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15";

    #[test]
    fn reported_device_memory_sets_the_total_and_the_tab_share() {
        let android = browser_memory_budget(Some(8.0), true);
        assert_eq!(android.total_bytes, 8 * GIB);
        assert_eq!(android.available_bytes, GIB * MOBILE_TAB_SHARE_EIGHTHS);

        let desktop_capped = browser_memory_budget(Some(8.0), false);
        assert_eq!(
            desktop_capped.available_bytes,
            GIB * DESKTOP_CAPPED_TAB_SHARE_EIGHTHS
        );
        assert!(android.available_bytes < desktop_capped.available_bytes);

        let desktop_4g = browser_memory_budget(Some(4.0), false);
        assert_eq!(
            desktop_4g.available_bytes,
            ((4 * GIB) >> 3) * DESKTOP_TAB_SHARE_EIGHTHS
        );

        let low_end = browser_memory_budget(Some(0.5), true);
        assert_eq!(low_end.total_bytes, GIB >> 1);
        assert!(low_end.available_bytes < GIB >> 2);
    }

    #[test]
    fn unreported_or_invalid_device_memory_falls_back_by_form_factor() {
        for invalid in [
            None,
            Some(0.0),
            Some(-1.0),
            Some(f64::NAN),
            Some(f64::INFINITY),
        ] {
            assert_eq!(
                browser_memory_budget(invalid, true).total_bytes,
                UNREPORTED_MOBILE_DEVICE_MEMORY_BYTES
            );
            assert_eq!(
                browser_memory_budget(invalid, false).total_bytes,
                UNREPORTED_DESKTOP_DEVICE_MEMORY_BYTES
            );
        }
    }

    #[test]
    fn phone_and_tablet_user_agents_are_mobile() {
        assert!(is_mobile_user_agent(IPHONE_UA));
        assert!(is_mobile_user_agent(ANDROID_UA));
        assert!(!is_mobile_user_agent(MAC_DESKTOP_UA));
    }

    #[test]
    fn mobile_browser_memory_policy_enforces_safari_1gib_and_android_tiered_caps() {
        assert_eq!(MAX_STREAM_WINDOW_BYTES, 8 * 1024 * 1024);

        let (ios_pol, ios_budget) = browser_memory_budget_for_user_agent(IPHONE_UA, None, None);
        assert_eq!(ios_pol, BrowserMemoryPolicy::IosSafari);
        assert_eq!(ios_budget.available_bytes, IOS_SAFARI_TAB_CAP_BYTES);
        assert!(ios_pol.check_model_fit(IOS_SAFARI_TAB_CAP_BYTES).is_ok());
        let err = ios_pol
            .check_model_fit(IOS_SAFARI_TAB_CAP_BYTES + 1)
            .expect_err("iOS Safari must reject > 1.0 GiB");
        assert_eq!(err.ceiling_bytes, IOS_SAFARI_TAB_CAP_BYTES);

        // iPadOS Safari presenting Mac desktop UA with `Mobile/` token is also capped at 1.0 GiB.
        assert_eq!(
            BrowserMemoryPolicy::detect(IPAD_DESKTOP_UA, None, None),
            BrowserMemoryPolicy::IosSafari
        );

        // Android tiered ceilings: <= 2 GiB -> 0.5 GiB, < 8 GiB -> 1.0 GiB, >= 8 GiB -> 2.0 GiB.
        let (a2_pol, a2_b) =
            browser_memory_budget_for_user_agent(ANDROID_UA, Some(2.0), Some(true));
        assert_eq!(a2_pol.max_tab_bytes(), Some(ANDROID_LOW_RAM_TAB_CAP_BYTES));
        assert_eq!(a2_b.available_bytes, ANDROID_LOW_RAM_TAB_CAP_BYTES);

        let (a6_pol, a6_b) =
            browser_memory_budget_for_user_agent(ANDROID_UA, Some(6.0), Some(true));
        assert_eq!(a6_pol.max_tab_bytes(), Some(ANDROID_MID_RAM_TAB_CAP_BYTES));
        assert_eq!(a6_b.available_bytes, ANDROID_MID_RAM_TAB_CAP_BYTES);

        let (a8_pol, a8_b) =
            browser_memory_budget_for_user_agent(ANDROID_UA, Some(8.0), Some(true));
        assert_eq!(a8_pol.max_tab_bytes(), Some(ANDROID_HIGH_RAM_TAB_CAP_BYTES));
        assert_eq!(a8_b.available_bytes, ANDROID_HIGH_RAM_TAB_CAP_BYTES);

        // Desktop stays uncapped (`6 GiB` at W3C 8 GiB cap).
        let (desk_pol, desk_b) =
            browser_memory_budget_for_user_agent(MAC_DESKTOP_UA, Some(8.0), Some(false));
        assert_eq!(desk_pol, BrowserMemoryPolicy::Desktop);
        assert_eq!(desk_pol.max_tab_bytes(), None);
        assert_eq!(desk_b.available_bytes, 6 * GIB);
        assert!(desk_pol.check_model_fit(12 * GIB).is_ok());
    }

    #[test]
    fn browser_load_death_breadcrumb_round_trips_and_halves_then_excludes() {
        let first = LoadDeathBreadcrumb::begin_attempt(None, "qwen3.5-4b", 0, 4, GIB, 1_700_000);
        assert_eq!(first.consecutive_deaths, 1);
        let json = first.encode_json().expect("encode breadcrumb");
        let decoded = LoadDeathBreadcrumb::decode_json(&json).expect("decode breadcrumb");
        assert_eq!(decoded, first);
        assert_eq!(
            decoded.post_crash_action(256 * 1024 * 1024),
            BrowserPostCrashAction::ReducedBytes(512 * 1024 * 1024)
        );

        let second = LoadDeathBreadcrumb::begin_attempt(
            Some(&decoded),
            "qwen3.5-4b",
            0,
            2,
            512 * 1024 * 1024,
            1_705_000,
        );
        assert_eq!(second.consecutive_deaths, 2);
        assert_eq!(
            second.post_crash_action(256 * 1024 * 1024),
            BrowserPostCrashAction::ExcludeTab
        );

        // Different model resets death streak cleanly.
        let other = LoadDeathBreadcrumb::begin_attempt(
            Some(&second),
            "qwen3.5-0.8b",
            0,
            4,
            GIB.div_euclid(2),
            99,
        );
        assert_eq!(other.consecutive_deaths, 1);
    }

    #[test]
    fn download_config_auto_applies_mobile_stream_window_for_non_desktop_policies() {
        let ios_cfg = crate::download_config::DownloadConfig::default()
            .with_browser_policy(BrowserMemoryPolicy::IosSafari);
        assert_eq!(
            ios_cfg.range_slice_bytes,
            Some(MAX_STREAM_WINDOW_BYTES as u64)
        );

        let android_cfg = crate::download_config::DownloadConfig::default().with_browser_policy(
            BrowserMemoryPolicy::AndroidBrowser {
                device_memory_gb: 6,
            },
        );
        assert_eq!(
            android_cfg.range_slice_bytes,
            Some(MAX_STREAM_WINDOW_BYTES as u64)
        );

        let desktop_cfg = crate::download_config::DownloadConfig::default()
            .with_browser_policy(BrowserMemoryPolicy::Desktop);
        assert_eq!(desktop_cfg.range_slice_bytes, None);

        // Explicit custom slice overrides mobile default.
        let custom_cfg = crate::download_config::DownloadConfig::default()
            .with_range_slice_bytes(1024 * 1024)
            .with_browser_policy(BrowserMemoryPolicy::IosSafari);
        assert_eq!(custom_cfg.range_slice_bytes, Some(1024 * 1024));
    }

    #[test]
    fn opfs_load_death_breadcrumb_lowers_budget_on_crash_and_disarms_on_clean_load() {
        let _guard = crate::opfs_handle::mock_registry::lock_mock_test();
        crate::opfs_handle::mock_registry::clear_mock_files();
        let prev_mem = flm_common::sys_mem::host_reported_memory();
        let mux = crate::storage::OpfsHandleMultiplexer::new();

        futures::executor::block_on(async {
            flm_common::sys_mem::set_host_reported_memory(4 * GIB, GIB);
            let prior0 = begin_opfs_load_death_breadcrumb(
                &mux,
                "qwen3.5-4b",
                0,
                DEFAULT_BROWSER_LOAD_BREADCRUMB_LAYERS,
                1_000,
            )
            .await;
            assert!(prior0.is_none());
            let persisted = read_opfs_load_death_breadcrumb(&mux)
                .await
                .expect("breadcrumb must exist while load is in flight");
            assert_eq!(persisted.consecutive_deaths, 1);
            assert_eq!(persisted.pledged_bytes, GIB);

            // Simulated tab reload after silent OS kill: startup probe lowers pledge from 1 GiB -> 512 MiB.
            flm_common::sys_mem::set_host_reported_memory(4 * GIB, GIB);
            let (seen, action) = apply_prior_load_death_cap_from_opfs(&mux, None)
                .await
                .expect("un-cleared breadcrumb must be detected on startup");
            assert_eq!(seen.consecutive_deaths, 1);
            assert_eq!(action, BrowserPostCrashAction::ReducedBytes(GIB >> 1));
            assert_eq!(
                flm_common::sys_mem::host_reported_memory().map(|m| m.available_bytes),
                Some(GIB >> 1)
            );

            // Second attempt failing with a non-OOM error restores death=1 instead of escalating to 2.
            let prior1 = begin_opfs_load_death_breadcrumb(
                &mux,
                "qwen3.5-4b",
                0,
                DEFAULT_BROWSER_LOAD_BREADCRUMB_LAYERS,
                2_000,
            )
            .await;
            let (prev_crumb, _) = prior1.as_ref().expect("matching prior breadcrumb");
            restore_or_disarm_opfs_load_death_breadcrumb(&mux, Some(prev_crumb)).await;
            let restored = read_opfs_load_death_breadcrumb(&mux)
                .await
                .expect("restored breadcrumb");
            assert_eq!(restored.consecutive_deaths, 1);

            // Clean load disarms and removes the breadcrumb from OPFS.
            disarm_opfs_load_death_breadcrumb(&mux).await;
            assert_eq!(read_opfs_load_death_breadcrumb(&mux).await, None);
        });

        crate::opfs_handle::mock_registry::clear_mock_files();
        if let Some(m) = prev_mem {
            flm_common::sys_mem::set_host_reported_memory(m.total_bytes, m.available_bytes);
        }
    }

    #[test]
    fn shared_load_death_guard_halves_keeps_oom_restores_non_oom_excludes_mobile_and_disarms() {
        let _guard = crate::opfs_handle::mock_registry::lock_mock_test();
        crate::opfs_handle::mock_registry::clear_mock_files();
        let prev_mem = flm_common::sys_mem::host_reported_memory();
        let mux = crate::storage::OpfsHandleMultiplexer::new();
        let model_id = "org__strata-pack-q4";

        futures::executor::block_on(async {
            flm_common::sys_mem::set_host_reported_memory(4 * GIB, GIB);

            // Attempt 1: arm and simulate OOM -> breadcrumb stays armed at death=1.
            let prior1 =
                arm_opfs_load_death_breadcrumb(&mux, model_id, BrowserMemoryPolicy::IosSafari)
                    .await
                    .expect("first mobile attempt must arm cleanly");
            assert!(prior1.is_none());
            let oom_res: crate::error::Result<()> = Err(crate::error::WebError::Engine(
                "WebGPU failed to allocate tensor buffer".to_owned(),
            ));
            assert_eq!(
                settle_opfs_load_death_breadcrumb(prior1.as_ref(), &oom_res),
                OpfsLoadBreadcrumbSettlement::KeepEscalated
            );
            let after_oom1 = read_opfs_load_death_breadcrumb(&mux)
                .await
                .expect("OOM must retain breadcrumb");
            assert_eq!(after_oom1.consecutive_deaths, 1);

            // Attempt 2: arm halves pledge, non-OOM error restores death=1 instead of escalating.
            flm_common::sys_mem::set_host_reported_memory(4 * GIB, GIB);
            let prior2 =
                arm_opfs_load_death_breadcrumb(&mux, model_id, BrowserMemoryPolicy::IosSafari)
                    .await
                    .expect("second mobile attempt halves pledge and proceeds");
            assert_eq!(prior2.as_ref().map(|c| c.consecutive_deaths), Some(1));
            assert_eq!(
                flm_common::sys_mem::host_reported_memory().map(|m| m.available_bytes),
                Some(GIB >> 1)
            );
            let non_oom_res: crate::error::Result<()> = Err(crate::error::WebError::Manifest(
                "missing labels.bin".to_owned(),
            ));
            let restore_settlement =
                settle_opfs_load_death_breadcrumb(prior2.as_ref(), &non_oom_res);
            assert_eq!(
                restore_settlement,
                OpfsLoadBreadcrumbSettlement::Settle(prior2.as_ref())
            );
            if let OpfsLoadBreadcrumbSettlement::Settle(target) = restore_settlement {
                restore_or_disarm_opfs_load_death_breadcrumb(&mux, target).await;
            }
            assert_eq!(
                read_opfs_load_death_breadcrumb(&mux)
                    .await
                    .map(|c| c.consecutive_deaths),
                Some(1)
            );

            // Attempt 2b: OOM escalates to consecutive_deaths=2 -> Attempt 3 excludes mobile tab.
            let prior2b =
                arm_opfs_load_death_breadcrumb(&mux, model_id, BrowserMemoryPolicy::IosSafari)
                    .await
                    .expect("retry after restored non-OOM must proceed");
            assert_eq!(
                settle_opfs_load_death_breadcrumb(prior2b.as_ref(), &oom_res),
                OpfsLoadBreadcrumbSettlement::KeepEscalated
            );
            assert_eq!(
                read_opfs_load_death_breadcrumb(&mux)
                    .await
                    .map(|c| c.consecutive_deaths),
                Some(2)
            );

            let excluded =
                arm_opfs_load_death_breadcrumb(&mux, model_id, BrowserMemoryPolicy::IosSafari)
                    .await
                    .expect_err("mobile tab must refuse reload after 2 consecutive deaths");
            assert!(matches!(excluded, crate::error::WebError::Capability(_)));
            // Prior death=2 breadcrumb was preserved (not escalated to 3).
            assert_eq!(
                read_opfs_load_death_breadcrumb(&mux)
                    .await
                    .map(|c| c.consecutive_deaths),
                Some(2)
            );

            // Desktop policy still proceeds and clean load disarms the breadcrumb.
            let desktop_prior =
                arm_opfs_load_death_breadcrumb(&mux, model_id, BrowserMemoryPolicy::Desktop)
                    .await
                    .expect("desktop policy must not exclude tab");
            let ok_res: crate::error::Result<()> = Ok(());
            let disarm_settlement =
                settle_opfs_load_death_breadcrumb(desktop_prior.as_ref(), &ok_res);
            assert_eq!(
                disarm_settlement,
                OpfsLoadBreadcrumbSettlement::Settle(None)
            );
            if let OpfsLoadBreadcrumbSettlement::Settle(target) = disarm_settlement {
                restore_or_disarm_opfs_load_death_breadcrumb(&mux, target).await;
            }
            assert_eq!(read_opfs_load_death_breadcrumb(&mux).await, None);
        });

        crate::opfs_handle::mock_registry::clear_mock_files();
        if let Some(m) = prev_mem {
            flm_common::sys_mem::set_host_reported_memory(m.total_bytes, m.available_bytes);
        }
    }
}
