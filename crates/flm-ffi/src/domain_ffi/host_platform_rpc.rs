#![forbid(unsafe_code)]
//! Desktop native OS file/folder/save dialogs and external URL launching over `flm-ffi`.
//!
//! Eliminates third-party `url_launcher` and `file_picker` Flutter plugins so Windows builds
//! require zero `.plugin_symlinks` and neither Windows Developer Mode nor Administrator rights.

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;
#[cfg(any(
    target_os = "windows",
    target_os = "macos",
    all(
        unix,
        not(target_os = "macos"),
        not(target_os = "android"),
        not(target_os = "ios")
    )
))]
use std::process::Command;

use serde::{Deserialize, Serialize};

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
#[cfg(target_os = "macos")]
const MACOS_USER_CANCELLED_ERR_CODE: &str = "(-128)";
const MAX_URL_LEN: usize = 8_192;
const DEFAULT_OPEN_TITLE: &str = "Select file";
const DEFAULT_FOLDER_TITLE: &str = "Choose folder";
const DEFAULT_SAVE_TITLE: &str = "Save file";
const ALLOWED_BROWSER_SCHEMES: &[&str] = &["http", "https", "mailto", "file", "data"];
const ALLOWED_NON_BROWSER_SCHEMES: &[&str] = &[
    "vscode",
    "vscode-insiders",
    "cursor",
    "windsurf",
    "zed",
    "subl",
    "idea",
    "jetbrains",
    "pycharm",
    "clion",
    "rustrover",
    "goland",
    "webstorm",
    "flm",
    "ferrislm",
];

/// Strongly-typed host platform RPC request dispatched under `__host_platform__:`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum HostPlatformRpcRequest {
    /// Open a validated URL in the host browser or registered desktop protocol handler.
    OpenExternalUrl {
        /// Target URL string.
        url: String,
        /// When `true`, refuses plain `http`/`https` browser URLs and requires a non-browser scheme.
        #[serde(default)]
        non_browser_only: bool,
    },
    /// Open a native OS file-open dialog returning chosen absolute file paths (empty on cancel).
    PickFiles {
        /// Optional window title.
        #[serde(default)]
        dialog_title: Option<String>,
        /// Optional lowercase file extensions without leading dots (e.g. `["gguf", "safetensors"]`).
        #[serde(default)]
        allowed_extensions: Vec<String>,
        /// Allow selecting multiple files.
        #[serde(default)]
        allow_multiple: bool,
    },
    /// Open a native OS directory-chooser dialog returning the chosen path (`None` on cancel).
    PickDirectory {
        /// Optional window title.
        #[serde(default)]
        dialog_title: Option<String>,
    },
    /// Open a native OS file-save dialog returning the destination path (`None` on cancel).
    SaveFilePath {
        /// Optional window title.
        #[serde(default)]
        dialog_title: Option<String>,
        /// Suggested default file name.
        suggested_name: String,
    },
}

/// Strongly-typed host platform RPC response serialized to JSON.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HostPlatformRpcResponse {
    /// Result of `open_external_url`.
    UrlOpened {
        /// Whether the OS launcher accepted the URL.
        launched: bool,
    },
    /// Result of `pick_files`.
    FilesPicked {
        /// Selected absolute filesystem paths (empty when the user cancelled).
        paths: Vec<String>,
    },
    /// Result of `pick_directory`.
    DirectoryPicked {
        /// Selected directory path, or `None` when cancelled.
        path: Option<String>,
    },
    /// Result of `save_file_path`.
    SavePathPicked {
        /// Selected destination file path, or `None` when cancelled.
        path: Option<String>,
    },
}

/// Validates that `raw_url` carries an allowed URI scheme and zero control characters.
///
/// Returns `Ok(Some(scheme_lower))` when launchable, or `Ok(None)` when `non_browser_only` rejects
/// a browser-only scheme (`http` / `https` / `data`).
///
/// # Errors
///
/// Returns an error description if `raw_url` is empty, exceeds the maximum length, contains
/// control characters, omits a valid URI scheme, or uses an unsupported scheme.
pub fn validate_external_launch_url(
    raw_url: &str,
    non_browser_only: bool,
) -> Result<Option<String>, String> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() {
        return Err("URL must not be empty".to_owned());
    }
    if trimmed.len() > MAX_URL_LEN {
        return Err(format!("URL exceeds maximum length of {MAX_URL_LEN} bytes"));
    }
    if trimmed.chars().any(char::is_control) {
        return Err("URL must not contain control characters".to_owned());
    }
    let Some((scheme_raw, rest)) = trimmed.split_once(':') else {
        return Err("URL is missing a URI scheme".to_owned());
    };
    if scheme_raw.is_empty()
        || rest.is_empty()
        || !scheme_raw
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '+' || c == '-' || c == '.')
    {
        return Err("URL carries an invalid URI scheme".to_owned());
    }
    let scheme = scheme_raw.to_ascii_lowercase();
    if ALLOWED_NON_BROWSER_SCHEMES.contains(&scheme.as_str()) {
        return Ok(Some(scheme));
    }
    if ALLOWED_BROWSER_SCHEMES.contains(&scheme.as_str()) {
        if non_browser_only {
            return Ok(None);
        }
        return Ok(Some(scheme));
    }
    Err(format!("Blocked unsupported URI scheme '{scheme}'"))
}

fn sanitize_extensions(exts: &[String]) -> Vec<String> {
    exts.iter()
        .map(|raw| raw.trim().trim_start_matches('.').to_ascii_lowercase())
        .filter(|ext| !ext.is_empty() && ext.chars().all(|c| c.is_ascii_alphanumeric()))
        .collect()
}

fn sanitize_dialog_text(raw: Option<&str>, fallback: &str) -> String {
    let cleaned: String = raw
        .unwrap_or(fallback)
        .chars()
        .filter(|c| !c.is_control())
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        fallback.to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn launch_url_on_host(url: &str, non_browser_only: bool) -> Result<bool, String> {
    if validate_external_launch_url(url, non_browser_only)?.is_none() {
        return Ok(false);
    }

    #[cfg(target_os = "windows")]
    {
        const PS_OPEN_URL_SCRIPT: &str =
            "Start-Process -FilePath $env:FLM_OPEN_URL -ErrorAction Stop";
        let trimmed = url.trim();
        let status = Command::new("powershell.exe")
            .args([
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-WindowStyle",
                "Hidden",
                "-Command",
                PS_OPEN_URL_SCRIPT,
            ])
            .env("FLM_OPEN_URL", trimmed)
            .creation_flags(CREATE_NO_WINDOW)
            .status()
            .map_err(|err| format!("failed invoking Windows URL launcher: {err}"))?;
        Ok(status.success())
    }

    #[cfg(target_os = "macos")]
    {
        let trimmed = url.trim();
        let status = Command::new("open")
            .arg(trimmed)
            .status()
            .map_err(|err| format!("failed invoking macOS `open`: {err}"))?;
        Ok(status.success())
    }

    #[cfg(all(
        unix,
        not(target_os = "macos"),
        not(target_os = "android"),
        not(target_os = "ios")
    ))]
    {
        let trimmed = url.trim();
        let status = Command::new("xdg-open")
            .arg(trimmed)
            .status()
            .map_err(|err| format!("failed invoking `xdg-open`: {err}"))?;
        Ok(status.success())
    }

    #[cfg(not(any(
        target_os = "windows",
        target_os = "macos",
        all(
            unix,
            not(target_os = "macos"),
            not(target_os = "android"),
            not(target_os = "ios")
        )
    )))]
    {
        Err("desktop URL launcher is not supported on this target".to_owned())
    }
}

#[cfg(all(
    unix,
    not(target_os = "macos"),
    not(target_os = "android"),
    not(target_os = "ios")
))]
fn command_exists_on_path(bin: &str) -> bool {
    let Some(path_os) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path_os).any(|dir| dir.join(bin).is_file())
}

#[cfg(all(
    unix,
    not(target_os = "macos"),
    not(target_os = "android"),
    not(target_os = "ios")
))]
fn ensure_linux_gui_session() -> Result<(), String> {
    let has_display = std::env::var_os("DISPLAY").is_some_and(|v| !v.is_empty())
        || std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());
    if !has_display {
        return Err("no graphical DISPLAY or WAYLAND_DISPLAY session is active".to_owned());
    }
    Ok(())
}

fn pick_files_on_host(
    dialog_title: Option<&str>,
    allowed_extensions: &[String],
    allow_multiple: bool,
) -> Result<Vec<String>, String> {
    let title = sanitize_dialog_text(dialog_title, DEFAULT_OPEN_TITLE);
    let exts = sanitize_extensions(allowed_extensions);

    #[cfg(target_os = "windows")]
    {
        const PS_OPEN_FILES_SCRIPT: &str = r"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Windows.Forms
$owner = New-Object System.Windows.Forms.Form
$owner.TopMost = $true
$dlg = New-Object System.Windows.Forms.OpenFileDialog
$dlg.Title = $env:FLM_DIALOG_TITLE
$dlg.Multiselect = ($env:FLM_DIALOG_MULTI -eq '1')
$dlg.AutoUpgradeEnabled = $true
if ($env:FLM_DIALOG_FILTER -and $env:FLM_DIALOG_FILTER.Length -gt 0) {
    $dlg.Filter = $env:FLM_DIALOG_FILTER
}
try {
    if ($dlg.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) {
        foreach ($f in $dlg.FileNames) {
            [Console]::Out.WriteLine($f)
        }
    }
} finally {
    $dlg.Dispose()
    $owner.Dispose()
}
";
        let filter = if exts.is_empty() {
            String::new()
        } else {
            let globs: Vec<String> = exts.iter().map(|e| format!("*.{e}")).collect();
            let joined = globs.join(";");
            format!("Supported files ({joined})|{joined}|All files (*.*)|*.*")
        };
        let out = Command::new("powershell.exe")
            .args([
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-WindowStyle",
                "Hidden",
                "-STA",
                "-Command",
                PS_OPEN_FILES_SCRIPT,
            ])
            .env("FLM_DIALOG_TITLE", &title)
            .env("FLM_DIALOG_MULTI", if allow_multiple { "1" } else { "0" })
            .env("FLM_DIALOG_FILTER", &filter)
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .map_err(|err| format!("failed opening Windows file dialog: {err}"))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
            return Err(format!("Windows file dialog failed: {stderr}"));
        }
        let paths = String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect();
        Ok(paths)
    }

    #[cfg(target_os = "macos")]
    {
        let type_clause = if exts.is_empty() {
            String::new()
        } else {
            let quoted: Vec<String> = exts.iter().map(|e| format!("\"{e}\"")).collect();
            format!(" of type {{{}}}", quoted.join(", "))
        };
        let script = if allow_multiple {
            format!(
                "on run argv\nset chosen to choose file with prompt (item 1 of argv){type_clause} with multiple selections allowed\nset outText to \"\"\nrepeat with f in chosen\nset outText to outText & (POSIX path of f) & linefeed\nend repeat\nreturn outText\nend run"
            )
        } else {
            format!(
                "on run argv\nset chosen to choose file with prompt (item 1 of argv){type_clause}\nreturn POSIX path of chosen\nend run"
            )
        };
        let out = Command::new("osascript")
            .args(["-e", &script, "--", &title])
            .output()
            .map_err(|err| format!("failed opening macOS file dialog: {err}"))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            if stderr.contains(MACOS_USER_CANCELLED_ERR_CODE) {
                return Ok(Vec::new());
            }
            return Err(format!("macOS file dialog failed: {}", stderr.trim()));
        }
        let paths = String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect();
        Ok(paths)
    }

    #[cfg(all(
        unix,
        not(target_os = "macos"),
        not(target_os = "android"),
        not(target_os = "ios")
    ))]
    {
        ensure_linux_gui_session()?;
        for gtk_bin in ["zenity", "qarma"] {
            if command_exists_on_path(gtk_bin) {
                let mut cmd = Command::new(gtk_bin);
                cmd.args(["--file-selection", "--title", &title]);
                if allow_multiple {
                    cmd.args(["--multiple", "--separator=\n"]);
                }
                if !exts.is_empty() {
                    let pattern = exts
                        .iter()
                        .map(|e| format!("*.{e}"))
                        .collect::<Vec<_>>()
                        .join(" ");
                    cmd.arg(format!("--file-filter={pattern}"));
                }
                let out = cmd
                    .output()
                    .map_err(|err| format!("failed running `{gtk_bin}`: {err}"))?;
                if !out.status.success() {
                    return Ok(Vec::new());
                }
                return Ok(String::from_utf8_lossy(&out.stdout)
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .map(str::to_owned)
                    .collect());
            }
        }
        if command_exists_on_path("kdialog") {
            let mut cmd = Command::new("kdialog");
            cmd.args(["--getopenfilename", "."]);
            if !exts.is_empty() {
                let pattern = exts
                    .iter()
                    .map(|e| format!("*.{e}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                cmd.arg(format!("{pattern}|Supported files"));
            }
            cmd.args(["--title", &title]);
            if allow_multiple {
                cmd.args(["--multiple", "--separate-output"]);
            }
            let out = cmd
                .output()
                .map_err(|err| format!("failed running `kdialog`: {err}"))?;
            if !out.status.success() {
                return Ok(Vec::new());
            }
            return Ok(String::from_utf8_lossy(&out.stdout)
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_owned)
                .collect());
        }
        Err(
            "no desktop file dialog utility installed (expected zenity, qarma, or kdialog)"
                .to_owned(),
        )
    }

    #[cfg(not(any(
        target_os = "windows",
        target_os = "macos",
        all(
            unix,
            not(target_os = "macos"),
            not(target_os = "android"),
            not(target_os = "ios")
        )
    )))]
    {
        drop((title, exts, allow_multiple));
        Err("desktop file dialog is not supported on this target".to_owned())
    }
}

fn pick_directory_on_host(dialog_title: Option<&str>) -> Result<Option<String>, String> {
    let title = sanitize_dialog_text(dialog_title, DEFAULT_FOLDER_TITLE);

    #[cfg(target_os = "windows")]
    {
        const PS_PICK_DIR_SCRIPT: &str = r"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Windows.Forms
$owner = New-Object System.Windows.Forms.Form
$owner.TopMost = $true
$dlg = New-Object System.Windows.Forms.FolderBrowserDialog
$dlg.Description = $env:FLM_DIALOG_TITLE
if ($dlg.PSObject.Properties['UseDescriptionForTitle']) { $dlg.UseDescriptionForTitle = $true }
$dlg.ShowNewFolderButton = $true
if ($dlg.PSObject.Properties['AutoUpgradeEnabled']) { $dlg.AutoUpgradeEnabled = $true }
try {
    if ($dlg.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) {
        [Console]::Out.WriteLine($dlg.SelectedPath)
    }
} finally {
    $dlg.Dispose()
    $owner.Dispose()
}
";
        let out = Command::new("powershell.exe")
            .args([
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-WindowStyle",
                "Hidden",
                "-STA",
                "-Command",
                PS_PICK_DIR_SCRIPT,
            ])
            .env("FLM_DIALOG_TITLE", &title)
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .map_err(|err| format!("failed opening Windows folder dialog: {err}"))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
            return Err(format!("Windows folder dialog failed: {stderr}"));
        }
        let chosen = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        Ok((!chosen.is_empty()).then_some(chosen))
    }

    #[cfg(target_os = "macos")]
    {
        const OSA_PICK_DIR_SCRIPT: &str = "on run argv\nset chosen to choose folder with prompt (item 1 of argv)\nreturn POSIX path of chosen\nend run";
        let out = Command::new("osascript")
            .args(["-e", OSA_PICK_DIR_SCRIPT, "--", &title])
            .output()
            .map_err(|err| format!("failed opening macOS folder dialog: {err}"))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            if stderr.contains(MACOS_USER_CANCELLED_ERR_CODE) {
                return Ok(None);
            }
            return Err(format!("macOS folder dialog failed: {}", stderr.trim()));
        }
        let chosen = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        Ok((!chosen.is_empty()).then_some(chosen))
    }

    #[cfg(all(
        unix,
        not(target_os = "macos"),
        not(target_os = "android"),
        not(target_os = "ios")
    ))]
    {
        ensure_linux_gui_session()?;
        for gtk_bin in ["zenity", "qarma"] {
            if command_exists_on_path(gtk_bin) {
                let out = Command::new(gtk_bin)
                    .args(["--file-selection", "--directory", "--title", &title])
                    .output()
                    .map_err(|err| format!("failed running `{gtk_bin}`: {err}"))?;
                if !out.status.success() {
                    return Ok(None);
                }
                let chosen = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                return Ok((!chosen.is_empty()).then_some(chosen));
            }
        }
        if command_exists_on_path("kdialog") {
            let out = Command::new("kdialog")
                .args(["--getexistingdirectory", ".", "--title", &title])
                .output()
                .map_err(|err| format!("failed running `kdialog`: {err}"))?;
            if !out.status.success() {
                return Ok(None);
            }
            let chosen = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            return Ok((!chosen.is_empty()).then_some(chosen));
        }
        Err(
            "no desktop folder dialog utility installed (expected zenity, qarma, or kdialog)"
                .to_owned(),
        )
    }

    #[cfg(not(any(
        target_os = "windows",
        target_os = "macos",
        all(
            unix,
            not(target_os = "macos"),
            not(target_os = "android"),
            not(target_os = "ios")
        )
    )))]
    {
        drop(title);
        Err("desktop folder dialog is not supported on this target".to_owned())
    }
}

fn pick_save_path_on_host(
    dialog_title: Option<&str>,
    suggested_name: &str,
) -> Result<Option<String>, String> {
    let title = sanitize_dialog_text(dialog_title, DEFAULT_SAVE_TITLE);
    let safe_name = sanitize_dialog_text(Some(suggested_name), "export.dat");

    #[cfg(target_os = "windows")]
    {
        const PS_SAVE_FILE_SCRIPT: &str = r"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Windows.Forms
$owner = New-Object System.Windows.Forms.Form
$owner.TopMost = $true
$dlg = New-Object System.Windows.Forms.SaveFileDialog
$dlg.Title = $env:FLM_DIALOG_TITLE
$dlg.FileName = $env:FLM_SUGGESTED_NAME
$dlg.OverwritePrompt = $true
$dlg.AutoUpgradeEnabled = $true
try {
    if ($dlg.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) {
        [Console]::Out.WriteLine($dlg.FileName)
    }
} finally {
    $dlg.Dispose()
    $owner.Dispose()
}
";
        let out = Command::new("powershell.exe")
            .args([
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-WindowStyle",
                "Hidden",
                "-STA",
                "-Command",
                PS_SAVE_FILE_SCRIPT,
            ])
            .env("FLM_DIALOG_TITLE", &title)
            .env("FLM_SUGGESTED_NAME", &safe_name)
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .map_err(|err| format!("failed opening Windows save dialog: {err}"))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
            return Err(format!("Windows save dialog failed: {stderr}"));
        }
        let chosen = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        Ok((!chosen.is_empty()).then_some(chosen))
    }

    #[cfg(target_os = "macos")]
    {
        const OSA_SAVE_SCRIPT: &str = "on run argv\nset chosen to choose file name with prompt (item 1 of argv) default name (item 2 of argv)\nreturn POSIX path of chosen\nend run";
        let out = Command::new("osascript")
            .args(["-e", OSA_SAVE_SCRIPT, "--", &title, &safe_name])
            .output()
            .map_err(|err| format!("failed opening macOS save dialog: {err}"))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            if stderr.contains(MACOS_USER_CANCELLED_ERR_CODE) {
                return Ok(None);
            }
            return Err(format!("macOS save dialog failed: {}", stderr.trim()));
        }
        let chosen = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        Ok((!chosen.is_empty()).then_some(chosen))
    }

    #[cfg(all(
        unix,
        not(target_os = "macos"),
        not(target_os = "android"),
        not(target_os = "ios")
    ))]
    {
        ensure_linux_gui_session()?;
        for gtk_bin in ["zenity", "qarma"] {
            if command_exists_on_path(gtk_bin) {
                let out = Command::new(gtk_bin)
                    .args([
                        "--file-selection",
                        "--save",
                        "--confirm-overwrite",
                        "--title",
                        &title,
                        "--filename",
                        &safe_name,
                    ])
                    .output()
                    .map_err(|err| format!("failed running `{gtk_bin}`: {err}"))?;
                if !out.status.success() {
                    return Ok(None);
                }
                let chosen = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                return Ok((!chosen.is_empty()).then_some(chosen));
            }
        }
        if command_exists_on_path("kdialog") {
            let out = Command::new("kdialog")
                .args(["--getsavefilename", &safe_name, "--title", &title])
                .output()
                .map_err(|err| format!("failed running `kdialog`: {err}"))?;
            if !out.status.success() {
                return Ok(None);
            }
            let chosen = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            return Ok((!chosen.is_empty()).then_some(chosen));
        }
        Err(
            "no desktop save dialog utility installed (expected zenity, qarma, or kdialog)"
                .to_owned(),
        )
    }

    #[cfg(not(any(
        target_os = "windows",
        target_os = "macos",
        all(
            unix,
            not(target_os = "macos"),
            not(target_os = "android"),
            not(target_os = "ios")
        )
    )))]
    {
        drop((title, safe_name));
        Err("desktop save dialog is not supported on this target".to_owned())
    }
}

/// Dispatches a JSON-serialized [`HostPlatformRpcRequest`] and returns a JSON-serialized
/// [`HostPlatformRpcResponse`].
///
/// # Errors
/// Returns an error string if JSON parsing, URL validation, or dialog execution fails.
pub fn handle_host_platform_rpc_json(raw_json: &str) -> Result<String, String> {
    let req: HostPlatformRpcRequest = serde_json::from_str(raw_json)
        .map_err(|err| format!("invalid host_platform RPC: {err}"))?;
    let resp = match req {
        HostPlatformRpcRequest::OpenExternalUrl {
            url,
            non_browser_only,
        } => HostPlatformRpcResponse::UrlOpened {
            launched: launch_url_on_host(&url, non_browser_only)?,
        },
        HostPlatformRpcRequest::PickFiles {
            dialog_title,
            allowed_extensions,
            allow_multiple,
        } => HostPlatformRpcResponse::FilesPicked {
            paths: pick_files_on_host(
                dialog_title.as_deref(),
                &allowed_extensions,
                allow_multiple,
            )?,
        },
        HostPlatformRpcRequest::PickDirectory { dialog_title } => {
            HostPlatformRpcResponse::DirectoryPicked {
                path: pick_directory_on_host(dialog_title.as_deref())?,
            }
        }
        HostPlatformRpcRequest::SaveFilePath {
            dialog_title,
            suggested_name,
        } => HostPlatformRpcResponse::SavePathPicked {
            path: pick_save_path_on_host(dialog_title.as_deref(), &suggested_name)?,
        },
    };
    serde_json::to_string(&resp)
        .map_err(|err| format!("failed serializing host_platform response: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_validator_allows_safe_schemes_and_enforces_non_browser_and_injection_guards() {
        assert_eq!(
            validate_external_launch_url("https://ferrislm.com/docs?q=1&b=2", false),
            Ok(Some("https".to_owned()))
        );
        assert_eq!(
            validate_external_launch_url("https://ferrislm.com/docs", true),
            Ok(None),
            "non_browser_only must skip http/https browser URLs without error"
        );
        assert_eq!(
            validate_external_launch_url("vscode://file/tmp/main.rs:12:1", true),
            Ok(Some("vscode".to_owned()))
        );
        assert!(validate_external_launch_url("javascript:alert(1)", false).is_err());
        assert!(validate_external_launch_url("https://evil.example/\ncalc.exe", false).is_err());
        assert!(validate_external_launch_url("", false).is_err());
    }

    #[test]
    fn host_platform_rpc_roundtrips_non_browser_http_skip_cleanly() {
        let raw =
            r#"{"op":"open_external_url","url":"https://example.com","non_browser_only":true}"#;
        let out_json = handle_host_platform_rpc_json(raw).expect("valid rpc");
        let parsed: HostPlatformRpcResponse =
            serde_json::from_str(&out_json).expect("deserialize response");
        assert_eq!(
            parsed,
            HostPlatformRpcResponse::UrlOpened { launched: false }
        );
    }
}
