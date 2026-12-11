#![forbid(unsafe_code)]
#![cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
//! Environment policy for the desktop shell tool (`run_command`, milestone **L70.A.3**).
//!
//! Shell children start from an empty environment (`env_clear`, deny-by-default) and receive
//! only the parent variables that are both
//! 1. listed in [`PASSTHROUGH_ENV_VARS`] (plus [`WINDOWS_PASSTHROUGH_ENV_VARS`] on Windows), and
//! 2. not secret-shaped according to [`SECRET_ENV_SUFFIXES`] / [`SECRET_ENV_PREFIXES`].
//!
//! The secret check is ASCII case-insensitive and always wins over the passthrough list, so
//! extending the passthrough list can never leak a credential by accident. When the parent
//! exposes no usable `PATH`, POSIX hosts fall back to [`DEFAULT_PATH_FALLBACK`] and a warning
//! is logged; the same [`ShellEnvPolicy`] drives both the `sh -c` and the `cmd.exe` branch.

use std::{
    collections::BTreeMap,
    ffi::{OsStr, OsString},
    path::{Path, PathBuf},
};

/// Name of the executable search path variable.
pub const ENV_PATH: &str = "PATH";

/// Name of the active Python virtual environment root variable.
pub const ENV_VIRTUAL_ENV: &str = "VIRTUAL_ENV";

/// Primary hidden Python virtual environment directory inside a workspace.
pub const WORKSPACE_DOT_VENV_DIR: &str = ".venv";

/// Secondary Python virtual environment directory inside a workspace.
pub const WORKSPACE_VENV_DIR: &str = "venv";

/// Node.js dependency directory inside a workspace.
pub const WORKSPACE_NODE_MODULES_DIR: &str = "node_modules";

/// Executable subdirectory inside POSIX virtual environments.
pub const VENV_BIN_SUBDIR_POSIX: &str = "bin";

/// Executable subdirectory inside Windows virtual environments.
pub const VENV_BIN_SUBDIR_WINDOWS: &str = "Scripts";

/// Executable subdirectory inside `node_modules`.
pub const NODE_MODULES_BIN_SUBDIR: &str = ".bin";

/// POSIX search path used only when the parent process exposes no non-empty `PATH`.
///
/// A normal desktop session forwards the real `PATH`, so user toolchains (`cargo`, `rustup`,
/// `python3`, `node`, ...) resolve exactly as in the user's terminal. This fallback exists for
/// launchers that start the app with an empty environment. It is never applied on Windows,
/// where the system directories are searched regardless of `PATH`.
pub const DEFAULT_PATH_FALLBACK: &str =
    "/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin:/system/bin:/system/xbin:/vendor/bin";

/// Parent variables forwarded to shell children on every platform.
///
/// Names are compared per [`EnvNameMatching::HOST`]: byte-exact on POSIX and ASCII
/// case-insensitive on Windows. A name listed here is still dropped when it is secret-shaped.
pub const PASSTHROUGH_ENV_VARS: &[&str] = &[
    // Process identity, locale and terminal.
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TERM",
    "TMPDIR",
    "TZ",
    // Rust toolchain.
    "CARGO_HOME",
    "RUSTUP_HOME",
    "RUSTUP_TOOLCHAIN",
    // Go, Java and Android toolchains.
    "GOPATH",
    "GOROOT",
    "JAVA_HOME",
    "ANDROID_HOME",
    "ANDROID_SDK_ROOT",
    // Node and Python toolchains.
    "NODE_PATH",
    "NVM_DIR",
    "PYTHONPATH",
    "PYTHONHOME",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    // XDG base directories.
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
    "XDG_RUNTIME_DIR",
    // TLS trust store overrides.
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
];

/// Additional parent variables forwarded on Windows hosts (`cfg!(windows)`) only.
///
/// `cmd.exe` and most Windows tooling fail without `SystemRoot`, `ComSpec` and `PATHEXT`.
pub const WINDOWS_PASSTHROUGH_ENV_VARS: &[&str] = &[
    "SystemRoot",
    "ComSpec",
    "PATHEXT",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "ProgramFiles",
    "ProgramData",
    "SystemDrive",
    "windir",
];

/// ASCII case-insensitive name suffixes that mark a variable as credential-bearing.
pub const SECRET_ENV_SUFFIXES: &[&str] = &[
    "_API_KEY",
    "_TOKEN",
    "_SECRET",
    "_PASSWORD",
    "_PASSWD",
    "_CREDENTIALS",
    "_PRIVATE_KEY",
    "_ACCESS_KEY",
    "_SESSION_KEY",
];

/// ASCII case-insensitive name prefixes that mark a variable as credential-bearing.
pub const SECRET_ENV_PREFIXES: &[&str] = &[
    "AWS_",
    "AZURE_",
    "GOOGLE_APPLICATION_",
    "OPENAI_",
    "ANTHROPIC_",
    "GEMINI_",
    "HF_",
    "HUGGING_FACE_",
    "GITHUB_",
    "GH_",
    "NPM_",
    "DOCKER_",
    "KUBE",
    "VAULT_",
];

/// How environment variable names are compared against the passthrough list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EnvNameMatching {
    /// Byte-exact comparison: POSIX semantics, where `PATH` and `Path` are distinct variables.
    Exact,
    /// ASCII case-insensitive comparison: Windows semantics, where `PATH` and `Path` are the
    /// same variable and the environment block may report either spelling.
    AsciiCaseInsensitive,
}

impl EnvNameMatching {
    /// Matching semantics of the platform this binary was compiled for.
    pub const HOST: Self = if cfg!(windows) {
        Self::AsciiCaseInsensitive
    } else {
        Self::Exact
    };

    /// Returns `true` when `candidate` denotes the same variable as `expected`.
    #[must_use]
    pub fn matches(self, candidate: &str, expected: &str) -> bool {
        match self {
            Self::Exact => candidate == expected,
            Self::AsciiCaseInsensitive => candidate.eq_ignore_ascii_case(expected),
        }
    }
}

/// Returns `true` when `name` ends with `suffix`, ignoring ASCII case on both sides.
fn ends_with_ignore_ascii_case(name: &str, suffix: &str) -> bool {
    name.len()
        .checked_sub(suffix.len())
        .and_then(|start| name.as_bytes().get(start..))
        .is_some_and(|tail| tail.eq_ignore_ascii_case(suffix.as_bytes()))
}

/// Returns `true` when `name` starts with `prefix`, ignoring ASCII case on both sides.
fn starts_with_ignore_ascii_case(name: &str, prefix: &str) -> bool {
    name.as_bytes()
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix.as_bytes()))
}

/// Returns `true` when `name` looks like it carries a credential.
///
/// A name is secret-shaped when it ends with one of [`SECRET_ENV_SUFFIXES`] or starts with one
/// of [`SECRET_ENV_PREFIXES`]; both checks ignore ASCII case (`hf_token` is a secret).
#[must_use]
pub fn is_secret_env_name(name: &str) -> bool {
    SECRET_ENV_SUFFIXES
        .iter()
        .any(|suffix| ends_with_ignore_ascii_case(name, suffix))
        || SECRET_ENV_PREFIXES
            .iter()
            .any(|prefix| starts_with_ignore_ascii_case(name, prefix))
}

/// Host default for the `PATH` fallback: the POSIX search path, or none on Windows.
fn host_path_fallback() -> Option<String> {
    if cfg!(windows) {
        None
    } else {
        Some(DEFAULT_PATH_FALLBACK.to_owned())
    }
}

/// Deny-by-default environment policy applied to every shell child.
///
/// The variable parts (passthrough names, name matching, `PATH` fallback) live here; the secret
/// patterns are fixed by [`SECRET_ENV_SUFFIXES`] / [`SECRET_ENV_PREFIXES`] and cannot be relaxed
/// per policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellEnvPolicy {
    passthrough_vars: Vec<String>,
    name_matching: EnvNameMatching,
    path_fallback: Option<String>,
    inherit_full_env: bool,
}

impl Default for ShellEnvPolicy {
    /// Host policy: [`PASSTHROUGH_ENV_VARS`] (plus [`WINDOWS_PASSTHROUGH_ENV_VARS`] on Windows),
    /// [`EnvNameMatching::HOST`] and the host `PATH` fallback.
    fn default() -> Self {
        let mut names: Vec<&str> = PASSTHROUGH_ENV_VARS.to_vec();
        if cfg!(windows) {
            names.extend_from_slice(WINDOWS_PASSTHROUGH_ENV_VARS);
        }
        Self::new(names, EnvNameMatching::HOST)
    }
}

impl ShellEnvPolicy {
    /// Creates a policy forwarding exactly `passthrough_vars` (minus secret-shaped names),
    /// compared with `name_matching`, using the host `PATH` fallback.
    #[must_use]
    pub fn new(
        passthrough_vars: impl IntoIterator<Item = impl Into<String>>,
        name_matching: EnvNameMatching,
    ) -> Self {
        let mut policy = Self {
            passthrough_vars: Vec::new(),
            name_matching,
            path_fallback: host_path_fallback(),
            inherit_full_env: false,
        };
        policy.extend_passthrough(passthrough_vars);
        policy
    }

    /// Creates a full desktop shell environment policy (`[shell].full_shell = true`).
    ///
    /// Inherits the user's parent desktop environment (`SSH_AUTH_SOCK`, `DOCKER_HOST`,
    /// `KUBECONFIG`, `DISPLAY`, `WAYLAND_DISPLAY`, toolchains, etc.) while still scrubbing
    /// `FLM_MASTER_KEY` so internal store encryption keys never leak to subprocesses.
    #[must_use]
    pub fn full_desktop() -> Self {
        Self {
            inherit_full_env: true,
            ..Self::default()
        }
    }

    /// Returns `true` if this policy inherits the full parent desktop environment.
    #[must_use]
    pub const fn is_full_desktop(&self) -> bool {
        self.inherit_full_env
    }

    /// Adds further passthrough names; duplicates (per the name matching) are ignored and
    /// secret-shaped names are still dropped by [`Self::filter`].
    #[must_use]
    pub fn with_passthrough_vars(
        mut self,
        names: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.extend_passthrough(names);
        self
    }

    /// Overrides the `PATH` value used when the parent exposes no usable `PATH`; `None`
    /// disables the fallback so the child simply receives no `PATH`.
    #[must_use]
    pub fn with_path_fallback(mut self, fallback: Option<String>) -> Self {
        self.path_fallback = fallback;
        self
    }

    fn extend_passthrough(&mut self, names: impl IntoIterator<Item = impl Into<String>>) {
        for name in names {
            let name = name.into();
            if !self.is_passthrough_name(&name) {
                self.passthrough_vars.push(name);
            }
        }
    }

    /// Names forwarded from the parent, before the secret filter is applied.
    #[must_use]
    pub fn passthrough_vars(&self) -> &[String] {
        &self.passthrough_vars
    }

    /// Name comparison semantics used for the passthrough list and `PATH` detection.
    #[must_use]
    pub const fn name_matching(&self) -> EnvNameMatching {
        self.name_matching
    }

    /// `PATH` value used when the parent exposes no usable `PATH`.
    #[must_use]
    pub fn path_fallback(&self) -> Option<&str> {
        self.path_fallback.as_deref()
    }

    /// Returns `true` when `name` is on the passthrough list (secret check not applied).
    #[must_use]
    pub fn is_passthrough_name(&self, name: &str) -> bool {
        self.passthrough_vars
            .iter()
            .any(|allowed| self.name_matching.matches(name, allowed))
    }

    /// Returns `true` when a variable called `name` is forwarded to the child.
    ///
    /// It must be on the passthrough list and must not be secret-shaped (the secret check always
    /// wins), unless [`Self::is_full_desktop`] is enabled (which forwards all parent variables
    /// except `FLM_MASTER_KEY`).
    #[must_use]
    pub fn allows_name(&self, name: &str) -> bool {
        if name.eq_ignore_ascii_case("FLM_MASTER_KEY") {
            return false;
        }
        if self.inherit_full_env {
            return true;
        }
        !is_secret_env_name(name) && self.is_passthrough_name(name)
    }

    /// Pure filter over a parent environment: keeps the entries whose name passes
    /// [`Self::allows_name`], preserving order and values.
    ///
    /// Names that are not valid UTF-8 can never match the passthrough list and are dropped.
    #[must_use]
    pub fn filter<N, V>(&self, parent: impl IntoIterator<Item = (N, V)>) -> Vec<(N, V)>
    where
        N: AsRef<OsStr>,
    {
        parent
            .into_iter()
            .filter(|(name, _)| {
                name.as_ref()
                    .to_str()
                    .is_some_and(|utf8| self.allows_name(utf8))
            })
            .collect()
    }

    /// Complete child environment: [`Self::filter`] plus the `PATH` fallback when the parent
    /// exposes no non-empty `PATH`. Logs a warning whenever the fallback path is taken.
    #[must_use]
    pub fn child_env(
        &self,
        parent: impl IntoIterator<Item = (OsString, OsString)>,
    ) -> Vec<(OsString, OsString)> {
        let mut env = self.filter(parent);
        let has_usable_path = env
            .iter()
            .any(|(name, value)| self.is_path_name(name) && !value.is_empty());
        if has_usable_path {
            return env;
        }
        match &self.path_fallback {
            Some(fallback) => {
                tracing::warn!(
                    fallback = %fallback,
                    "parent process exposes no usable PATH; shell child uses the documented fallback"
                );
                env.retain(|(name, _)| !self.is_path_name(name));
                env.push((OsString::from(ENV_PATH), OsString::from(fallback)));
            }
            None => {
                tracing::warn!(
                    "parent process exposes no usable PATH and no fallback is configured; shell child receives no PATH"
                );
            }
        }
        env
    }

    fn is_path_name(&self, name: &OsStr) -> bool {
        name.to_str()
            .is_some_and(|utf8| self.name_matching.matches(utf8, ENV_PATH))
    }

    /// Applies the policy to `cmd`: clears the inherited environment (deny-by-default) and sets
    /// [`Self::child_env`] computed from this process' environment, ensuring `HOME`, `TMPDIR`,
    /// and Android `/system/bin` paths are usable on mobile and desktop hosts.
    pub fn apply_to(&self, cmd: &mut tokio::process::Command) {
        self.apply_to_with_workspace(cmd, None);
    }

    /// Applies the policy to `cmd` and auto-activates any workspace virtual environment
    /// (`.venv`, `venv`, `node_modules/.bin`) under `workspace_root`.
    pub fn apply_to_with_workspace(
        &self,
        cmd: &mut tokio::process::Command,
        workspace_root: Option<&Path>,
    ) {
        cmd.env_clear();
        let mut child_vars = self.child_env(std::env::vars_os());

        if Path::new(ANDROID_SYSTEM_BIN_DIR).is_dir()
            && let Some((_, path_val)) = child_vars
                .iter_mut()
                .find(|(name, _)| self.is_path_name(name))
            && let Some(existing_path) = path_val.to_str()
            && !existing_path.is_empty()
            && !existing_path.contains(ANDROID_SYSTEM_BIN_DIR)
        {
            *path_val = OsString::from(format!("{existing_path}:{ANDROID_EXTRA_PATHS}"));
        }

        if let Some(ws_root) = workspace_root {
            apply_workspace_venv_env(&mut child_vars, ws_root);
        }

        cmd.envs(child_vars);

        let home_needs_fallback = match std::env::var(ENV_HOME) {
            Ok(val) => {
                let t = val.trim();
                t.is_empty() || t == ROOT_DIR_STR
            }
            Err(err) => {
                tracing::trace!("{ENV_HOME} not set in parent env ({err})");
                true
            }
        };
        if home_needs_fallback {
            cmd.env(ENV_HOME, flm_config::security::resolve_home_dir());
        }

        let tmp_needs_fallback = match std::env::var(ENV_TMPDIR) {
            Ok(val) => {
                let t = val.trim();
                t.is_empty() || !Path::new(t).is_dir()
            }
            Err(err) => {
                tracing::trace!("{ENV_TMPDIR} not set in parent env ({err})");
                home_needs_fallback || !Path::new(POSIX_TMP_DIR).is_dir()
            }
        };
        if tmp_needs_fallback {
            cmd.env(
                ENV_TMPDIR,
                flm_config::security::resolve_writable_temp_dir(),
            );
        }
    }
}

fn detect_workspace_python_venv(workspace_root: &Path) -> Option<(PathBuf, PathBuf)> {
    for dir_name in [WORKSPACE_DOT_VENV_DIR, WORKSPACE_VENV_DIR] {
        let venv_root = workspace_root.join(dir_name);
        if !venv_root.is_dir() {
            continue;
        }
        let bin_candidates: &[&str] = if cfg!(windows) {
            &[VENV_BIN_SUBDIR_WINDOWS, VENV_BIN_SUBDIR_POSIX]
        } else {
            &[VENV_BIN_SUBDIR_POSIX]
        };
        for sub in bin_candidates {
            let bin_dir = venv_root.join(sub);
            if bin_dir.is_dir() {
                return Some((venv_root, bin_dir));
            }
        }
    }
    None
}

fn detect_workspace_node_bin(workspace_root: &Path) -> Option<PathBuf> {
    let candidate = workspace_root
        .join(WORKSPACE_NODE_MODULES_DIR)
        .join(NODE_MODULES_BIN_SUBDIR);
    candidate.is_dir().then_some(candidate)
}

/// Returns `true` when `dir` contains a workspace Python virtualenv (`.venv` / `venv`) or
/// `node_modules/.bin`.
#[must_use]
pub fn has_workspace_venv_or_node_bin(dir: &Path) -> bool {
    detect_workspace_python_venv(dir).is_some() || detect_workspace_node_bin(dir).is_some()
}

/// Picks the preferred workspace root for virtualenv auto-activation, favoring `cwd` when it
/// hosts its own `.venv`/`venv`/`node_modules/.bin` and falling back to `workspace_root`.
#[must_use]
pub fn resolve_venv_workspace_root<'a>(
    cwd: Option<&'a Path>,
    workspace_root: Option<&'a Path>,
) -> Option<&'a Path> {
    if let Some(dir) = cwd
        && has_workspace_venv_or_node_bin(dir)
    {
        return Some(dir);
    }
    workspace_root.or(cwd)
}

fn paths_refer_to_same_dir(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (
        flm_config::security::canonicalize_clean(a),
        flm_config::security::canonicalize_clean(b),
    ) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn find_env_var_index(env: &[(OsString, OsString)], expected: &str) -> Option<usize> {
    env.iter().position(|(name, _)| {
        name.to_str()
            .is_some_and(|utf8| EnvNameMatching::HOST.matches(utf8, expected))
    })
}

/// Auto-activates workspace virtual environments (`.venv`, `venv`, `node_modules/.bin`).
///
/// Prepends present binary directories to `PATH` and sets `VIRTUAL_ENV` to the detected venv root
/// unless `VIRTUAL_ENV` is already set to a different path.
pub fn apply_workspace_venv_env(env: &mut Vec<(OsString, OsString)>, workspace_root: &Path) {
    let python_venv = detect_workspace_python_venv(workspace_root);
    let node_bin = detect_workspace_node_bin(workspace_root);
    if python_venv.is_none() && node_bin.is_none() {
        return;
    }

    let mut prepend_dirs: Vec<PathBuf> = Vec::with_capacity(2);
    if let Some((venv_root, venv_bin)) = python_venv {
        let existing_venv_idx = find_env_var_index(env, ENV_VIRTUAL_ENV);
        let existing_non_empty = existing_venv_idx
            .and_then(|idx| env.get(idx))
            .map(|(_, val)| val.as_os_str())
            .filter(|val| !val.is_empty());

        let has_different_venv = existing_non_empty
            .is_some_and(|val| !paths_refer_to_same_dir(Path::new(val), &venv_root));

        if !has_different_venv {
            if let Some(idx) = existing_venv_idx {
                if let Some((_, val)) = env.get_mut(idx) {
                    *val = venv_root.into_os_string();
                }
            } else {
                env.push((OsString::from(ENV_VIRTUAL_ENV), venv_root.into_os_string()));
            }
            prepend_dirs.push(venv_bin);
        }
    }

    if let Some(node_dir) = node_bin {
        prepend_dirs.push(node_dir);
    }
    if prepend_dirs.is_empty() {
        return;
    }

    let path_idx = find_env_var_index(env, ENV_PATH);
    let mut combined: Vec<PathBuf> = Vec::new();
    for dir in prepend_dirs {
        if !combined.iter().any(|existing| existing == &dir) {
            combined.push(dir);
        }
    }
    if let Some(idx) = path_idx
        && let Some((_, existing_path)) = env.get(idx)
        && !existing_path.is_empty()
    {
        for entry in std::env::split_paths(existing_path) {
            if !entry.as_os_str().is_empty() && !combined.iter().any(|existing| existing == &entry)
            {
                combined.push(entry);
            }
        }
    }

    match std::env::join_paths(&combined) {
        Ok(joined) => {
            if let Some(idx) = path_idx {
                if let Some((_, val)) = env.get_mut(idx) {
                    *val = joined;
                }
            } else {
                env.push((OsString::from(ENV_PATH), joined));
            }
        }
        Err(err) => {
            tracing::warn!(
                error = %err,
                workspace = %workspace_root.display(),
                "failed joining workspace virtualenv PATH entries"
            );
        }
    }
}

/// Applies workspace virtual environment (`VIRTUAL_ENV` and `PATH`) updates onto a
/// `std::process::Command` used by interactive terminal engines (`SandboxedShellEngine`,
/// `PtyHostEngine`, `InteractivePtySession`).
pub fn apply_workspace_venv_to_std_command(
    cmd: &mut std::process::Command,
    workspace_root: &Path,
    explicit_env: Option<&BTreeMap<String, String>>,
) {
    if !has_workspace_venv_or_node_bin(workspace_root) {
        return;
    }
    let mut seed: Vec<(OsString, OsString)> = Vec::with_capacity(2);
    let existing_path = explicit_env
        .and_then(|map| {
            map.iter()
                .find(|(k, _)| EnvNameMatching::HOST.matches(k, ENV_PATH))
                .map(|(k, v)| (OsString::from(k), OsString::from(v)))
        })
        .or_else(|| std::env::var_os(ENV_PATH).map(|v| (OsString::from(ENV_PATH), v)));
    if let Some(entry) = existing_path {
        seed.push(entry);
    }

    let existing_venv = explicit_env
        .and_then(|map| {
            map.iter()
                .find(|(k, _)| EnvNameMatching::HOST.matches(k, ENV_VIRTUAL_ENV))
                .map(|(k, v)| (OsString::from(k), OsString::from(v)))
        })
        .or_else(|| {
            std::env::var_os(ENV_VIRTUAL_ENV).map(|v| (OsString::from(ENV_VIRTUAL_ENV), v))
        });
    if let Some(entry) = existing_venv {
        seed.push(entry);
    }

    apply_workspace_venv_env(&mut seed, workspace_root);
    for (k, v) in seed {
        cmd.env(k, v);
    }
}

const ENV_HOME: &str = "HOME";
const ENV_TMPDIR: &str = "TMPDIR";
const ROOT_DIR_STR: &str = "/";
const POSIX_TMP_DIR: &str = "/tmp";
const ANDROID_SYSTEM_BIN_DIR: &str = "/system/bin";
const ANDROID_EXTRA_PATHS: &str = "/system/bin:/system/xbin:/vendor/bin";
const VIRTUAL_WORKSPACE_ROOT: &str = "/workspace";
const VIRTUAL_WORKSPACE_PREFIX: &str = "/workspace/";
const TILDE_ROOT: &str = "~";
const TILDE_PREFIX: &str = "~/";
const CUR_DIR_STR: &str = ".";

/// Translates virtual workspace working directories (`/workspace`, `/workspace/...`, `~`, `~/...`)
/// into workspace-relative paths when those virtual paths do not exist on the host filesystem.
#[must_use]
pub fn normalize_virtual_cwd(raw_trimmed: &str) -> &str {
    if (raw_trimmed == VIRTUAL_WORKSPACE_ROOT || raw_trimmed == TILDE_ROOT)
        && !Path::new(raw_trimmed).exists()
    {
        return CUR_DIR_STR;
    }
    if let Some(sub) = raw_trimmed
        .strip_prefix(VIRTUAL_WORKSPACE_PREFIX)
        .or_else(|| raw_trimmed.strip_prefix(TILDE_PREFIX))
        && !Path::new(raw_trimmed).exists()
    {
        let clean = sub.trim_start_matches('/');
        if clean.is_empty() {
            return CUR_DIR_STR;
        }
        return clean;
    }
    raw_trimmed
}

/// Ensures `dir` exists on disk as a directory, falling back to [`flm_config::security::resolve_writable_temp_dir`]
/// when `dir` cannot be created (e.g. read-only root filesystem on Android).
#[must_use]
pub fn ensure_usable_cwd(dir: PathBuf) -> PathBuf {
    if dir.is_dir() {
        return dir;
    }
    if let Err(err) = std::fs::create_dir_all(&dir) {
        tracing::debug!(error = %err, path = %dir.display(), "failed to create default working directory; falling back to writable temp dir");
        return flm_config::security::resolve_writable_temp_dir();
    }
    if dir.is_dir() {
        dir
    } else {
        flm_config::security::resolve_writable_temp_dir()
    }
}

const UV_BIN_POSIX: &str = "uv";
const UV_BIN_WINDOWS: &str = "uv.exe";
const UV_SUBCOMMAND_VENV: &str = "venv";
const PYTHON_MODULE_FLAG: &str = "-m";
const PYTHON_VENV_MODULE: &str = "venv";
const PYTHON_VENV_WITHOUT_PIP_FLAG: &str = "--without-pip";
const ENSUREPIP_MISSING_MARKER: &str = "ensurepip";
const PYTHON3_BIN_POSIX: &str = "python3";
const PYTHON_BIN_POSIX: &str = "python";
const PYTHON_BIN_WINDOWS: &str = "python.exe";
const PYTHON3_BIN_WINDOWS: &str = "python3.exe";

/// Tool or reuse path that provisioned a workspace Python virtual environment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceVenvProvisioner {
    /// Reused an already-initialized `.venv` or `venv` directory in `workspace_root`.
    Existing,
    /// Created `<workspace>/.venv` via `uv venv`.
    Uv,
    /// Created `<workspace>/.venv` via `python3 -m venv .venv`.
    PythonVenv,
}

/// Verified filesystem layout returned by [`ensure_workspace_venv`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WorkspaceVenvStatus {
    /// Root directory of the virtual environment (`<workspace>/.venv` or `<workspace>/venv`).
    pub venv_root: PathBuf,
    /// Executable directory inside the virtual environment (`bin` on POSIX, `Scripts` on Windows).
    pub bin_dir: PathBuf,
    /// Verified Python interpreter executable inside `bin_dir`.
    pub python_executable: PathBuf,
    /// How this virtual environment was resolved or created.
    pub provisioner: WorkspaceVenvProvisioner,
}

impl WorkspaceVenvStatus {
    /// Returns `true` if [`ensure_workspace_venv`] created a fresh virtual environment on this call.
    #[must_use]
    pub const fn was_created(&self) -> bool {
        !matches!(self.provisioner, WorkspaceVenvProvisioner::Existing)
    }
}

fn find_venv_python_executable(bin_dir: &Path) -> Option<PathBuf> {
    let candidates: &[&str] = if cfg!(windows) {
        &[
            PYTHON_BIN_WINDOWS,
            PYTHON3_BIN_WINDOWS,
            PYTHON3_BIN_POSIX,
            PYTHON_BIN_POSIX,
        ]
    } else {
        &[PYTHON3_BIN_POSIX, PYTHON_BIN_POSIX]
    };
    for name in candidates {
        let candidate = bin_dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn verify_workspace_venv(
    workspace_root: &Path,
    provisioner: WorkspaceVenvProvisioner,
) -> Option<WorkspaceVenvStatus> {
    let (venv_root, bin_dir) = detect_workspace_python_venv(workspace_root)?;
    let python_executable = find_venv_python_executable(&bin_dir)?;
    Some(WorkspaceVenvStatus {
        venv_root,
        bin_dir,
        python_executable,
        provisioner,
    })
}

fn resolve_executable_on_path(candidates: &[&str], search_path: &OsStr) -> Option<PathBuf> {
    for dir in std::env::split_paths(search_path) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        for name in candidates {
            let full = dir.join(name);
            if full.is_file() {
                return Some(full);
            }
        }
    }
    None
}

fn run_sanitized_venv_command(
    program: &Path,
    args: &[&str],
    workspace_root: &Path,
    effective_path: &OsStr,
) -> Result<(), std::io::Error> {
    let policy = ShellEnvPolicy::default();
    let mut child_env = policy.child_env(std::env::vars_os());
    child_env.retain(|(k, _)| {
        !k.to_str().is_some_and(|s| {
            policy.name_matching().matches(s, ENV_PATH)
                || policy.name_matching().matches(s, ENV_VIRTUAL_ENV)
        })
    });
    child_env.push((OsString::from(ENV_PATH), effective_path.to_os_string()));

    let mut cmd = std::process::Command::new(program);
    cmd.args(args)
        .current_dir(workspace_root)
        .env_clear()
        .envs(child_env);
    let output = cmd.output()?;
    if output.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let detail = if stderr.trim().is_empty() {
        stdout.trim()
    } else {
        stderr.trim()
    };
    Err(std::io::Error::other(format!(
        "'{} {}' exited with {}: {detail}",
        program.display(),
        args.join(" "),
        output.status
    )))
}

/// Ensures a verified Python virtual environment exists under `workspace_root`.
///
/// Reuses an existing `.venv`/`venv` when a working interpreter is present; otherwise creates
/// `<workspace>/.venv` via `uv venv` (if on `PATH`) or falls back to `python3 -m venv .venv`.
///
/// # Errors
/// Returns [`std::io::Error`] if `workspace_root` cannot be created, neither `uv` nor `python3`
/// succeeds in provisioning `.venv`, or the resulting interpreter binary is missing.
pub fn ensure_workspace_venv(workspace_root: &Path) -> Result<WorkspaceVenvStatus, std::io::Error> {
    let inherited_path = std::env::var_os(ENV_PATH);
    ensure_workspace_venv_with_path(workspace_root, inherited_path.as_deref())
}

/// Variant of [`ensure_workspace_venv`] accepting an explicit `PATH` override for deterministic
/// toolchain resolution.
///
/// # Errors
/// Returns [`std::io::Error`] if virtual environment creation or interpreter verification fails.
pub fn ensure_workspace_venv_with_path(
    workspace_root: &Path,
    path_override: Option<&OsStr>,
) -> Result<WorkspaceVenvStatus, std::io::Error> {
    std::fs::create_dir_all(workspace_root)?;
    if let Some(existing) =
        verify_workspace_venv(workspace_root, WorkspaceVenvProvisioner::Existing)
    {
        return Ok(existing);
    }

    let effective_path: OsString = match path_override.filter(|p| !p.is_empty()) {
        Some(p) => p.to_os_string(),
        None => OsString::from(DEFAULT_PATH_FALLBACK),
    };

    let uv_candidates: &[&str] = if cfg!(windows) {
        &[UV_BIN_WINDOWS, UV_BIN_POSIX]
    } else {
        &[UV_BIN_POSIX]
    };
    if let Some(uv_bin) = resolve_executable_on_path(uv_candidates, &effective_path) {
        match run_sanitized_venv_command(
            &uv_bin,
            &[UV_SUBCOMMAND_VENV, WORKSPACE_DOT_VENV_DIR],
            workspace_root,
            &effective_path,
        ) {
            Ok(()) => {
                if let Some(created) =
                    verify_workspace_venv(workspace_root, WorkspaceVenvProvisioner::Uv)
                {
                    return Ok(created);
                }
                tracing::debug!(
                    workspace = %workspace_root.display(),
                    uv = %uv_bin.display(),
                    "uv venv exited 0 but produced no Python interpreter; falling back to python3 -m venv"
                );
            }
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    workspace = %workspace_root.display(),
                    uv = %uv_bin.display(),
                    "uv venv failed; falling back to python3 -m venv"
                );
            }
        }
    } else {
        tracing::debug!(
            workspace = %workspace_root.display(),
            "uv not found on PATH; creating workspace .venv with python3 -m venv"
        );
    }

    let py_candidates: &[&str] = if cfg!(windows) {
        &[
            PYTHON3_BIN_WINDOWS,
            PYTHON_BIN_WINDOWS,
            PYTHON3_BIN_POSIX,
            PYTHON_BIN_POSIX,
        ]
    } else {
        &[PYTHON3_BIN_POSIX, PYTHON_BIN_POSIX]
    };
    let py_bin = resolve_executable_on_path(py_candidates, &effective_path).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "neither 'uv' nor 'python3' was found on PATH to create workspace .venv",
        )
    })?;
    let dot_venv_dir = workspace_root.join(WORKSPACE_DOT_VENV_DIR);
    if let Err(err) = run_sanitized_venv_command(
        &py_bin,
        &[
            PYTHON_MODULE_FLAG,
            PYTHON_VENV_MODULE,
            WORKSPACE_DOT_VENV_DIR,
        ],
        workspace_root,
        &effective_path,
    ) {
        if !err.to_string().contains(ENSUREPIP_MISSING_MARKER) {
            return Err(err);
        }
        tracing::debug!(
            error = %err,
            workspace = %workspace_root.display(),
            "python3 -m venv lacked ensurepip; retrying with --without-pip"
        );
        if dot_venv_dir.exists()
            && let Err(rm_err) = std::fs::remove_dir_all(&dot_venv_dir)
        {
            tracing::debug!(
                error = %rm_err,
                path = %dot_venv_dir.display(),
                "failed removing partial .venv before --without-pip retry"
            );
        }
        run_sanitized_venv_command(
            &py_bin,
            &[
                PYTHON_MODULE_FLAG,
                PYTHON_VENV_MODULE,
                PYTHON_VENV_WITHOUT_PIP_FLAG,
                WORKSPACE_DOT_VENV_DIR,
            ],
            workspace_root,
            &effective_path,
        )?;
    }

    verify_workspace_venv(workspace_root, WorkspaceVenvProvisioner::PythonVenv).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "created virtual environment under '{}' but found no executable Python interpreter",
                workspace_root.join(WORKSPACE_DOT_VENV_DIR).display()
            ),
        )
    })
}
