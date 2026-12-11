#![forbid(unsafe_code)]
//! Apple iOS App Store compliance policy (`Track L118`).
//!
//! Implements Guideline 2.5.2, sandbox containment, background automation, and UI visibility.
//!
//! When targeting iOS (`TargetFamily::Ios` or `cfg(target_os = "ios")`) **without** the
//! `ios-restricted-features` Cargo feature enabled (`cfg!(not(feature = "ios-restricted-features"))`),
//! `flm-agent`, `flm-chat`, and the Flutter UI enforce Apple App Store Review Guidelines while giving
//! the user a clean, friction-free experience:
//!
//! 1. **Zero UI Clutter for Disabled Features**:
//!    - Restricted items (`Full PTY`, `Sandboxed Host Shell`, `SystemPython`, `SystemShell`, persistent
//!      background Python cron automation, and remote executable script downloads) are **hidden from the UI**
//!      (`IosUiVisibilityProfile`) rather than shown as disabled or error-throwing buttons.
//! 2. **Syslog + Graceful Ignore (`SYSLOG_TARGET_IOS_POLICY` = `"flm_ios_syslog"`)**:
//!    - If a restricted Python bridge, private API pattern, system path, network-tainted dynamic `exec`/`eval`,
//!      or background cron schedule is triggered on an iOS App Store build, the runtime logs a structured note
//!      to the system log (`tracing::info!(target: "flm_ios_syslog", ...)`) and **gracefully ignores / no-ops**
//!      without surfacing any error banner or interrupting the user's workflow.
//! 3. **Legal iOS Capabilities Preserved**:
//!    - **In-Sandbox Python IDE & Bundled Scripts (`Guideline 2.5.2`)**: Local in-sandbox `monty` Python
//!      (`Python REPL (IPython)`, math models, text parsing, workspace tools) and bundled scripts (`bundle://scripts/`).
//!    - **Shortcuts & App Intents**: `ios_shortcut` and `ios_live_activity` (`AppIntents`).
//!    - **Server-Side Execution**: Standard HTTPS calls (`http_request`, `http_fetch`, `requests.get`/`post`)
//!      to remote backends (AWS Lambda, `FastAPI`, `flm-serve`).
//!    - **URL Schemes & Universal Links**: `external_intent` (`x-callback-url://`, `shortcuts://`, `https://`).
//!
//! All non-iOS platforms (`Linux`, `MacOs`, `Windows`, `Android`, `Wasm`) are completely unaffected,
//! and non-App-Store iOS builds compiled with `--features ios-restricted-features` unlock all features.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::host_capabilities::TargetFamily;

/// Canonical tracing/syslog target for iOS App Store compliance events (`Track L118`).
pub const SYSLOG_TARGET_IOS_POLICY: &str = "flm_ios_syslog";

/// Whether the binary was compiled with `--features ios-restricted-features` (non-App-Store iOS build).
pub const IOS_RESTRICTED_FEATURES_ENABLED: bool = cfg!(feature = "ios-restricted-features");

/// Prohibited iOS system path prefixes that sandboxed Python/tools must never access on iOS App Store builds.
pub const IOS_FORBIDDEN_SYSTEM_PATH_PREFIXES: &[&str] = &[
    "/System",
    "/Library",
    "/private/var/mobile/Library",
    "/var/mobile/Library",
    "/Applications",
    "/Developer",
    "/usr",
    "/bin",
    "/sbin",
    "/etc",
    "/dev",
];

/// Prohibited private-framework / dynamic-loading patterns in Python code on iOS App Store builds.
pub const IOS_FORBIDDEN_PRIVATE_API_PATTERNS: &[&str] = &[
    "ctypes.cdll",
    "ctypes.CDLL",
    "objc.lookUpClass",
    "objc.loadBundle",
    "dlopen(",
    "NSClassFromString",
    "LSApplicationWorkspace",
    "SpringBoardServices",
    "MobileInstallation",
];

/// Executable file extensions that cannot be written or executed when `network_tainted == true`
/// under Apple App Store Review Guideline 2.5.2 ("No Downloading Executable Code").
pub const IOS_EXECUTABLE_EXTENSIONS: &[&str] = &[
    "py", "pyc", "pyo", "sh", "bash", "zsh", "wasm", "dylib", "so",
];

/// Tools that are omitted from the embedded Python `tools.*` / `mobile.*` bridge on iOS App Store builds
/// (`TargetFamily::Ios` without `feature = "ios-restricted-features"`).
pub const IOS_APPSTORE_STRIPPED_PYTHON_BRIDGE_TOOLS: &[&str] = &[
    "shell",
    "terminal_exec",
    "terminal_send_input",
    "schedule",
    "android_intent",
    "android_broadcast_subscribe",
    "outside_workspace_access",
];

/// Legal iOS automation tools on App Store builds.
///
/// Available tools:
/// - `ios_shortcut` & `ios_live_activity` (Apple `AppIntents` / `Shortcuts` integration),
/// - `external_intent` (`x-callback-url://` custom URL schemes & Universal Links),
/// - `http_request`, `http_fetch`, `web_fetch` (Server-Side Execution over HTTPS).
pub const IOS_APPSTORE_ALLOWED_AUTOMATION_TOOLS: &[&str] = &[
    "ios_shortcut",
    "ios_live_activity",
    "external_intent",
    "http_request",
    "http_fetch",
    "web_fetch",
];

/// Legal iOS UI capabilities that remain visible on App Store builds (`Track L118`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IosLegalUiVisibilityProfile {
    /// Whether Apple `Shortcuts` & `AppIntents` (`ios_shortcut`, `ios_live_activity`) integration UI is shown.
    pub show_apple_shortcuts_and_app_intents_ui: bool,
    /// Whether Server-Side Execution (`http_request` / remote `FastAPI` / `flm-serve` endpoint) UI is shown.
    pub show_server_side_execution_ui: bool,
    /// Whether local in-sandbox Python IDE (`MontyRepl` / bundled scripts) UI is shown.
    pub show_in_sandbox_python_ide_ui: bool,
}

/// UI visibility profile controlling which features are rendered in the frontend (`Track L118`).
///
/// When `is_ios_appstore_restricted` is `true`, disabled capabilities return `false` so the UI
/// does not render them at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IosUiVisibilityProfile {
    /// Whether `Full PTY` / `Sandboxed Host Shell` / `SystemPython` / `SystemShell` controls are shown in the UI.
    pub show_host_pty_and_system_shell_ui: bool,
    /// Whether persistent background Python cron / daemon scheduling UI is shown.
    pub show_background_python_cron_ui: bool,
    /// Whether remote executable script download UI is shown.
    pub show_remote_script_download_ui: bool,
    /// Legal iOS UI capabilities (`Shortcuts`/`AppIntents`, Server-Side Execution, and in-sandbox Python IDE).
    #[serde(flatten)]
    pub legal_ios_ui: IosLegalUiVisibilityProfile,
}

impl std::ops::Deref for IosUiVisibilityProfile {
    type Target = IosLegalUiVisibilityProfile;

    fn deref(&self) -> &Self::Target {
        &self.legal_ios_ui
    }
}

impl IosUiVisibilityProfile {
    /// Computes the UI visibility profile for `target_family` and `ios_restricted_features_enabled`.
    #[must_use]
    pub const fn for_target(
        target_family: TargetFamily,
        ios_restricted_features_enabled: bool,
    ) -> Self {
        let restricted = is_ios_appstore_restricted_with_override(
            target_family,
            ios_restricted_features_enabled,
        );
        Self {
            show_host_pty_and_system_shell_ui: !restricted
                && matches!(
                    target_family,
                    TargetFamily::NativeDesktop | TargetFamily::Ios
                ),
            show_background_python_cron_ui: !restricted,
            show_remote_script_download_ui: !restricted,
            legal_ios_ui: IosLegalUiVisibilityProfile {
                show_apple_shortcuts_and_app_intents_ui: matches!(
                    target_family,
                    TargetFamily::Ios | TargetFamily::NativeDesktop
                ),
                show_server_side_execution_ui: true,
                show_in_sandbox_python_ide_ui: true,
            },
        }
    }
}

/// Outcome of an iOS App Store compliance check (`Track L118`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IosAppStoreOutcome {
    /// Operation is permitted and should proceed normally.
    Allowed,
    /// Operation is restricted on iOS App Store builds (`ios-restricted-features` disabled);
    /// it was logged to `SYSLOG_TARGET_IOS_POLICY` (`flm_ios_syslog`) and should be silently ignored.
    IgnoredWithSyslog {
        /// Diagnostic message written to the system log.
        syslog_message: String,
    },
}

impl IosAppStoreOutcome {
    /// Returns `true` if the operation should be silently ignored after logging to syslog.
    #[must_use]
    pub const fn is_ignored(&self) -> bool {
        matches!(self, Self::IgnoredWithSyslog { .. })
    }
}

/// Logs a restricted iOS App Store operation to `SYSLOG_TARGET_IOS_POLICY` (`flm_ios_syslog`).
///
/// Returns [`IosAppStoreOutcome::IgnoredWithSyslog`] so the caller silently ignores the operation
/// without surfacing any UI error.
#[must_use]
pub fn log_ios_appstore_syslog_and_ignore(
    component: &str,
    detail: impl Into<String>,
) -> IosAppStoreOutcome {
    let msg = detail.into();
    tracing::info!(
        target: SYSLOG_TARGET_IOS_POLICY,
        component = component,
        "[iOS App Store Policy — ignored in UI] {msg}"
    );
    IosAppStoreOutcome::IgnoredWithSyslog {
        syslog_message: msg,
    }
}

/// Evaluates whether iOS App Store restrictions apply to `target_family`.
///
/// Returns `true` **only** when `target_family == TargetFamily::Ios` AND the crate was compiled
/// **without** `feature = "ios-restricted-features"`.
#[must_use]
pub const fn is_ios_appstore_restricted(target_family: TargetFamily) -> bool {
    matches!(target_family, TargetFamily::Ios) && !IOS_RESTRICTED_FEATURES_ENABLED
}

/// Evaluates whether iOS App Store restrictions apply when `ios_restricted_features_enabled` is explicitly supplied.
#[must_use]
pub const fn is_ios_appstore_restricted_with_override(
    target_family: TargetFamily,
    ios_restricted_features_enabled: bool,
) -> bool {
    matches!(target_family, TargetFamily::Ios) && !ios_restricted_features_enabled
}

/// Returns `true` if `tool_name` is permitted inside the embedded Python `tools.*` bridge
/// for `target_family`. When omitted on iOS App Store builds, logs a debug note to `flm_ios_syslog`.
#[must_use]
pub fn is_python_bridge_tool_allowed(
    target_family: TargetFamily,
    tool_name: &str,
    ios_restricted_features_enabled: bool,
) -> bool {
    if !is_ios_appstore_restricted_with_override(target_family, ios_restricted_features_enabled) {
        return true;
    }
    let allowed = !IOS_APPSTORE_STRIPPED_PYTHON_BRIDGE_TOOLS.contains(&tool_name);
    if !allowed {
        tracing::debug!(
            target: SYSLOG_TARGET_IOS_POLICY,
            tool = tool_name,
            "Omitting restricted tool from iOS App Store Python bridge (ios-restricted-features disabled)"
        );
    }
    allowed
}

/// Checks a Python script under iOS App Store Review Guideline 2.5.2 and iOS Sandbox rules.
///
/// When restricted on iOS (`TargetFamily::Ios` without `ios-restricted-features`), logs any private API,
/// system path, or network-tainted dynamic `exec`/`eval` attempt to `flm_ios_syslog` and returns
/// [`IosAppStoreOutcome::IgnoredWithSyslog`] so the caller silently no-ops.
#[must_use]
pub fn check_python_code_or_ignore(
    target_family: TargetFamily,
    code: &str,
    network_tainted: bool,
    ios_restricted_features_enabled: bool,
) -> IosAppStoreOutcome {
    if !is_ios_appstore_restricted_with_override(target_family, ios_restricted_features_enabled) {
        return IosAppStoreOutcome::Allowed;
    }

    for &pattern in IOS_FORBIDDEN_PRIVATE_API_PATTERNS {
        if code.contains(pattern) {
            return log_ios_appstore_syslog_and_ignore(
                "python_private_api",
                format!(
                    "Ignored Python private API / dynamic loader pattern `{pattern}` on iOS App Store build"
                ),
            );
        }
    }

    for &sys_prefix in IOS_FORBIDDEN_SYSTEM_PATH_PREFIXES {
        if code.contains(sys_prefix) {
            return log_ios_appstore_syslog_and_ignore(
                "python_sandbox_path",
                format!(
                    "Ignored Python access to iOS system path `{sys_prefix}` outside app container"
                ),
            );
        }
    }

    if network_tainted
        && (code.contains("exec(") || code.contains("eval(") || code.contains("compile("))
    {
        return log_ios_appstore_syslog_and_ignore(
            "python_guideline_2_5_2",
            "Ignored dynamic exec/eval/compile on network-tainted payload (Guideline 2.5.2: No Downloading Executable Code)",
        );
    }

    IosAppStoreOutcome::Allowed
}

/// Checks a file write at `path` under Guideline 2.5.2 ("No Downloading Executable Code") and iOS Sandbox rules.
#[must_use]
pub fn check_file_write_or_ignore(
    target_family: TargetFamily,
    path: &Path,
    network_tainted: bool,
    ios_restricted_features_enabled: bool,
) -> IosAppStoreOutcome {
    if !is_ios_appstore_restricted_with_override(target_family, ios_restricted_features_enabled) {
        return IosAppStoreOutcome::Allowed;
    }

    let path_str = path.to_string_lossy();
    for &sys_prefix in IOS_FORBIDDEN_SYSTEM_PATH_PREFIXES {
        if path_str.starts_with(sys_prefix) {
            return log_ios_appstore_syslog_and_ignore(
                "fs_sandbox_write",
                format!("Ignored write to iOS system path `{sys_prefix}`"),
            );
        }
    }

    if network_tainted && let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        let ext_lower = ext.to_ascii_lowercase();
        if IOS_EXECUTABLE_EXTENSIONS.contains(&ext_lower.as_str()) {
            return log_ios_appstore_syslog_and_ignore(
                "fs_guideline_2_5_2",
                format!(
                    "Ignored network-tainted executable script write `{}` (`.{ext_lower}`) under Guideline 2.5.2",
                    path.display()
                ),
            );
        }
    }

    IosAppStoreOutcome::Allowed
}

/// Checks whether persistent background script automation (`ScriptScheduler` cron / background tasks)
/// is permitted on `target_family`, or should be logged to `flm_ios_syslog` and silently ignored.
#[must_use]
pub fn check_background_automation_or_ignore(
    target_family: TargetFamily,
    is_bundled_script: bool,
    is_persistent_background: bool,
    ios_restricted_features_enabled: bool,
) -> IosAppStoreOutcome {
    if !is_ios_appstore_restricted_with_override(target_family, ios_restricted_features_enabled) {
        return IosAppStoreOutcome::Allowed;
    }

    if is_persistent_background {
        return log_ios_appstore_syslog_and_ignore(
            "background_script_scheduler",
            "Ignored persistent background Python script automation on iOS App Store build (use Apple Shortcuts / AppIntents or Server-Side Execution)",
        );
    }

    if !is_bundled_script {
        return log_ios_appstore_syslog_and_ignore(
            "unbundled_automated_script",
            "Ignored unbundled automated script on iOS App Store build (Guideline 2.5.2 requires bundled scripts for automated app features)",
        );
    }

    IosAppStoreOutcome::Allowed
}

/// Returns `false` on iOS (`TargetFamily::Ios`) because XNU Seatbelt prohibits `fork()`, `vfork()`,
/// `posix_spawn()`, and `execve()` across all iOS builds (`§9.3.1`).
#[must_use]
pub const fn can_spawn_os_subprocess(target_family: TargetFamily) -> bool {
    matches!(target_family, TargetFamily::NativeDesktop)
}

/// Returns `false` on iOS (`TargetFamily::Ios`) so Unix process-group reapers never invoke
/// `libc::kill(-pgid, SIGTERM)` and accidentally signal the app's own process group (`§9.3.1`).
#[must_use]
pub const fn can_send_process_group_signal(target_family: TargetFamily) -> bool {
    matches!(target_family, TargetFamily::NativeDesktop)
}

/// Computes the safe iOS `Jetsam` anonymous + wired Metal `phys_footprint` ceiling in bytes (`§9.3.3`).
///
/// Without `com.apple.developer.kernel.increased-memory-limit`, iOS Jetsam caps `phys_footprint` at
/// `55%` of physical RAM; with the entitlement enabled, the cap rises to `65%` of physical RAM.
/// Read-only `MAP_PRIVATE` `.flm` / `.flmprefix` weight mappings remain clean file-backed pages (`0 B` dirty footprint).
#[must_use]
pub const fn ios_jetsam_phys_footprint_limit_bytes(
    total_physical_ram_bytes: u64,
    has_increased_memory_limit_entitlement: bool,
) -> u64 {
    let pct = if has_increased_memory_limit_entitlement {
        65u64
    } else {
        55u64
    };
    total_physical_ram_bytes
        .wrapping_div(100)
        .saturating_mul(pct)
}

/// Atomic lifecycle guard for iOS background suspension (`§9.3.4`).
///
/// Prevents Metal/Vulkan command-buffer submissions (`kIOGPUCommandBufferCallbackErrorBackgroundExecutionNotPermitted`)
/// and `0xdead10cc` file-lock kills while the iOS app is suspended in the background.
#[derive(Debug, Default)]
pub struct IosBackgroundSuspensionState {
    in_background: std::sync::atomic::AtomicBool,
    gpu_submissions_paused: std::sync::atomic::AtomicBool,
    file_locks_flushed: std::sync::atomic::AtomicBool,
}

impl IosBackgroundSuspensionState {
    /// Creates a new foreground-active [`IosBackgroundSuspensionState`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            in_background: std::sync::atomic::AtomicBool::new(false),
            gpu_submissions_paused: std::sync::atomic::AtomicBool::new(false),
            file_locks_flushed: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Transitions into iOS background suspension (`UIApplicationDidEnterBackground`),
    /// pausing GPU submissions and marking `redb`/`.flmprefix` file locks flushed (`0xdead10cc` prevention).
    pub fn enter_background(&self) {
        self.gpu_submissions_paused
            .store(true, std::sync::atomic::Ordering::SeqCst);
        self.file_locks_flushed
            .store(true, std::sync::atomic::Ordering::SeqCst);
        self.in_background
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }

    /// Resumes foreground execution (`UIApplicationWillEnterForeground`).
    pub fn enter_foreground(&self) {
        self.in_background
            .store(false, std::sync::atomic::Ordering::SeqCst);
        self.gpu_submissions_paused
            .store(false, std::sync::atomic::Ordering::SeqCst);
    }

    /// Returns `true` when GPU command-buffer submissions are permitted.
    #[must_use]
    pub fn can_submit_gpu_command_buffer(&self) -> bool {
        !self
            .gpu_submissions_paused
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Returns `true` if `redb` / `.flmprefix` file locks were flushed prior to background suspension.
    #[must_use]
    pub fn are_file_locks_flushed_for_suspend(&self) -> bool {
        self.file_locks_flushed
            .load(std::sync::atomic::Ordering::SeqCst)
    }
}

/// Re-anchors a persisted iOS sandbox path onto the current runtime container root (`§9.3.5`).
///
/// Rebases `/var/mobile/Containers/Data/Application/<OLD-UUID>/...` onto
/// `/var/mobile/Containers/Data/Application/<NEW-UUID>` so App Store / `TestFlight` updates
/// never break workspace roots or downloaded `.flm` model paths.
#[must_use]
pub fn rebase_ios_container_path(
    persisted_path: &Path,
    current_container_root: &Path,
) -> std::path::PathBuf {
    const MARKER: &str = "/Containers/Data/Application/";
    let raw = persisted_path.to_string_lossy();
    if let Some(marker_idx) = raw.find(MARKER) {
        let after_marker = &raw[marker_idx + MARKER.len()..];
        if let Some(slash_idx) = after_marker.find('/') {
            let rel_suffix = after_marker[slash_idx + 1..].trim_start_matches('/');
            if rel_suffix.is_empty() {
                return current_container_root.to_path_buf();
            }
            return current_container_root.join(rel_suffix);
        }
    }
    persisted_path.to_path_buf()
}
