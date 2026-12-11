//! Multicall binary (`busybox` / `toybox` / `armybox` style) and symlink installer for `flm-box`.
//!
//! Enables invoking `flm-box` (or `flm`) in three ways:
//! 1. **Direct subcommand**: `flm box sh -c "ls | grep Cargo"`, `flm box rg pattern src/`, `flm box jq . pkg.json`
//! 2. **Standalone binary**: `flm-box sh`, `flm-box rg ...`, `flm-box --list`, `flm-box --install-symlinks <dir>`
//! 3. **`argv[0]` symlink dispatch**: symlinking `sh`, `rg`, `fd`, `jq`, `sed`, `awk`, `grep`, `find`, `patch`,
//!    `diff`, `sha256sum`, `tar`, `tree`, `xxd`, etc. to `flm` (or `flm-box`) and placing that directory on `PATH`
//!    so every applet runs directly when invoked by its standard UNIX name.

use std::{
    ffi::OsStr,
    io::{BufRead as _, IsTerminal as _, Read as _, Write as _},
    path::{Path, PathBuf},
    sync::{Arc, OnceLock},
};

use crate::{
    applets::{execute_applet, execute_pipeline},
    applets_agent::AGENT_EXTRA_APPLETS,
    applets_unix::ALL_SUPPORTED_APPLETS,
    vfs::{
        BoxCommandHandler, BoxEnv, BoxError, CommandOutput, EXIT_CODE_ERROR, EXIT_CODE_SUCCESS,
        ROOT_SLASH, normalize_vfs_path,
    },
    vfs_backends::OsBoxVfs,
};

static DEFAULT_HOST_COMMAND_HANDLER: OnceLock<Arc<dyn BoxCommandHandler>> = OnceLock::new();

/// Registers the default [`BoxCommandHandler`] (such as `FlmBoxCompositeHandler` providing
/// embedded Monty Python and pure-Rust `jj-lib` VCS) attached to host [`BoxEnv`] instances.
pub fn register_default_box_command_handler(handler: Arc<dyn BoxCommandHandler>) {
    if let Err(_existing) = DEFAULT_HOST_COMMAND_HANDLER.set(handler) {
        tracing::debug!("default host BoxCommandHandler already registered");
    }
}

/// Canonical binary names that act as the top-level multicall dispatcher rather than a single applet.
pub const MULTICALL_DISPATCHER_NAMES: &[&str] = &["flm", "flm-cli", "flm-box"];

/// Additional shell/session control and Rust toolchain applet names accepted alongside [`ALL_SUPPORTED_APPLETS`].
pub const EXTRA_MULTICALL_APPLETS: &[&str] = &[
    "bash", "man", "help", "jobs", "fg", "bg", "kill", "cargo", "rustc", "rustfmt", "clippy",
];

/// Flag to list all built-in applets supported by `flm-box`.
pub const FLAG_LIST_APPLETS: &str = "--list";

/// Flag to print all built-in applet names suitable for shell completion or symlink loops.
pub const FLAG_LIST_FULL: &str = "--list-full";

/// Flag to install symlinks for all built-in applets into a target directory.
pub const FLAG_INSTALL_SYMLINKS: &str = "--install-symlinks";

/// Alias flag (`busybox --install` compatibility) to install symlinks into a target directory.
pub const FLAG_INSTALL_ALIAS: &str = "--install";

/// Flag to restrict `OsBoxVfs` to a specific workspace root directory (implies [`BoxExecutionMode::Sandboxed`]).
pub const FLAG_WORKSPACE_ROOT: &str = "--root";

/// Flag to force [`BoxExecutionMode::Sandboxed`] jailed to the current working directory (or `--root`).
pub const FLAG_SANDBOX_MODE: &str = "--sandbox";

/// Flag to force [`BoxExecutionMode::UnsandboxedHost`] even when `FLM_BOX_MODE=sandbox` is set in the environment.
pub const FLAG_UNSANDBOXED_MODE: &str = "--unsandboxed";

/// Flag to emit structured JSON output for administrative `flm-box` flags (`--list`, `--install-symlinks`).
pub const FLAG_JSON_OUTPUT: &str = "--json";

/// Short flag to suppress non-essential administrative output (`--install-symlinks`).
pub const FLAG_QUIET_SHORT: &str = "-q";

/// Long flag to suppress non-essential administrative output (`--install-symlinks`).
pub const FLAG_QUIET_LONG: &str = "--quiet";

/// Environment variable controlling default execution mode (`"sandbox"` / `"sandboxed"` vs `"unsandboxed"` / `"host"`).
pub const ENV_BOX_MODE: &str = "FLM_BOX_MODE";

/// Project-neutral environment variable alias controlling default execution mode (`"sandbox"` vs `"host"`).
pub const ENV_GENERIC_BOX_MODE: &str = "BOX_MODE";

/// Environment variable specifying a jailed workspace root directory (implies [`BoxExecutionMode::Sandboxed`]).
pub const ENV_BOX_ROOT: &str = "FLM_BOX_ROOT";

/// Project-neutral environment variable alias specifying a jailed workspace root directory.
pub const ENV_GENERIC_BOX_ROOT: &str = "BOX_ROOT";

/// Dual-mode execution model for `flm-box`:
///
/// - [`BoxExecutionMode::UnsandboxedHost`]: **Default on CLI & `argv[0]` symlinks** (`flm box ...`, `flm-box ...`,
///   `rg`, `sh`, `[`, `yes`, `jq`, `free`, etc.). Uses full host filesystem access (`/`), unrestricted
///   walk/output budgets (`usize::MAX`), and allows `sh` pipelines to fall back to spawning external host OS
///   binaries (`git`, `cargo`, `python3`, `rustc`) when a command is not a built-in `flm-box` applet.
/// - [`BoxExecutionMode::Sandboxed`]: **Default in Apps (Flutter Desktop/Mobile/Web) & Agent `ShellTool`**
///   (`BoxEnv::new`), or when opted into on the CLI via `--sandbox`, `--root <DIR>`, `FLM_BOX_MODE=sandbox`,
///   or `FLM_BOX_ROOT=<DIR>`. Jails `OsBoxVfs` to `workspace_root`, enforces bounded `WalkBudget` &
///   output caps, and forbids spawning any external host OS subprocesses (`env.sandboxed = true`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoxExecutionMode {
    /// Unsandboxed host CLI mode: root `/`, unlimited budgets, and host `PATH` process fallback in `sh`.
    UnsandboxedHost,
    /// Sandboxed workspace jail mode: restricted to `workspace_root`, bounded budgets, zero external OS processes.
    Sandboxed {
        /// Jailed root directory on the host filesystem.
        workspace_root: PathBuf,
    },
}

impl BoxExecutionMode {
    /// Resolves the [`BoxExecutionMode`] from explicit CLI flags (`--sandbox`, `--unsandboxed`, `--root <DIR>`)
    /// and process environment variables (`FLM_BOX_MODE`, `FLM_BOX_ROOT`), defaulting to
    /// [`BoxExecutionMode::UnsandboxedHost`] for standalone CLI and symlink invocations.
    #[must_use]
    pub fn resolve_from_cli_and_env(
        explicit_sandbox: bool,
        explicit_unsandboxed: bool,
        explicit_root: Option<&Path>,
    ) -> Self {
        if explicit_unsandboxed {
            return Self::UnsandboxedHost;
        }
        if let Some(root) = explicit_root {
            return Self::Sandboxed {
                workspace_root: root.to_path_buf(),
            };
        }
        if explicit_sandbox {
            let cwd = std::env::current_dir().unwrap_or_else(|_err| PathBuf::from(ROOT_SLASH));
            return Self::Sandboxed {
                workspace_root: cwd,
            };
        }
        if let Some(env_root) =
            std::env::var_os(ENV_BOX_ROOT).or_else(|| std::env::var_os(ENV_GENERIC_BOX_ROOT))
        {
            let root_str = env_root.to_string_lossy();
            let trimmed = root_str.trim();
            if !trimmed.is_empty() {
                return Self::Sandboxed {
                    workspace_root: PathBuf::from(trimmed),
                };
            }
        }
        if let Some(env_mode) =
            std::env::var_os(ENV_BOX_MODE).or_else(|| std::env::var_os(ENV_GENERIC_BOX_MODE))
        {
            let norm = env_mode.to_string_lossy().trim().to_ascii_lowercase();
            if norm == "sandbox" || norm == "sandboxed" || norm == "1" || norm == "true" {
                let cwd = std::env::current_dir().unwrap_or_else(|_err| PathBuf::from(ROOT_SLASH));
                return Self::Sandboxed {
                    workspace_root: cwd,
                };
            }
        }
        Self::UnsandboxedHost
    }

    /// Returns `true` if this execution mode is [`BoxExecutionMode::Sandboxed`].
    #[must_use]
    pub const fn is_sandboxed(&self) -> bool {
        matches!(self, Self::Sandboxed { .. })
    }
}

/// Returns `true` if `name` is a supported `flm-box` applet name.
#[must_use]
pub fn is_supported_applet(name: &str) -> bool {
    ALL_SUPPORTED_APPLETS.contains(&name)
        || EXTRA_MULTICALL_APPLETS.contains(&name)
        || AGENT_EXTRA_APPLETS.contains(&name)
}

/// Returns the complete ordered list of applet names installable as symlinks on the host OS.
///
/// Includes `[` and `[[` on both Unix (`[` / `[[`) and Windows (`[.exe` / `[[.exe`, as `[` and `]`
/// are valid NTFS/Win32 filename characters), alongside `yes`, `nl`, `printf`, `free`, `rg`, `jq`, `fd`, `sh`, etc.
/// Only `:` (shell null builtin) is omitted from filesystem symlink creation because `:` is the POSIX
/// `PATH` separator and NTFS stream delimiter.
#[must_use]
pub fn installable_applet_names() -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    for &name in ALL_SUPPORTED_APPLETS
        .iter()
        .chain(EXTRA_MULTICALL_APPLETS.iter())
        .chain(AGENT_EXTRA_APPLETS.iter())
    {
        if name == ":" {
            continue;
        }
        if !out.contains(&name) {
            out.push(name);
        }
    }
    out
}

/// Returns the ordered list of applets enabled for a specific [`BoxEnv`] (`BoxPlatformProfile` + `sandboxed` mode).
#[must_use]
pub fn installable_applet_names_for_env(env: &BoxEnv) -> Vec<&'static str> {
    installable_applet_names()
        .into_iter()
        .filter(|&applet| env.is_applet_enabled(applet))
        .collect()
}

/// Extracts the normalized lowercase binary basename (stripping path components and `.exe`/`.cmd`/`.bat`) from `arg0`.
#[must_use]
pub fn extract_invoked_binary_name(arg0: &OsStr) -> String {
    let raw = arg0.to_string_lossy();
    let base = raw
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or_else(|| raw.as_ref())
        .trim();
    let stripped = base
        .strip_suffix(".exe")
        .or_else(|| base.strip_suffix(".EXE"))
        .or_else(|| base.strip_suffix(".cmd"))
        .or_else(|| base.strip_suffix(".CMD"))
        .or_else(|| base.strip_suffix(".bat"))
        .or_else(|| base.strip_suffix(".BAT"))
        .unwrap_or(base);
    stripped.to_ascii_lowercase()
}

/// Installs symlinks (or hardlinks on platforms without unprivileged symlinks) for all built-in
/// `flm-box` applets inside `target_dir`, pointing to `target_binary`.
///
/// # Errors
///
/// Returns [`BoxError::IoError`] if `target_dir` cannot be created or if link creation fails.
pub fn install_applet_symlinks(
    target_dir: &Path,
    target_binary: &Path,
) -> Result<Vec<PathBuf>, BoxError> {
    std::fs::create_dir_all(target_dir).map_err(|err| BoxError::IoError {
        path: target_dir.display().to_string(),
        detail: format!("failed to create symlink target directory: {err}"),
    })?;

    let canonical_bin = target_binary.canonicalize().unwrap_or_else(|err| {
        tracing::debug!(error = %err, "canonicalize failed for target_binary; using original path");
        target_binary.to_path_buf()
    });

    let mut installed = Vec::new();
    let mut names = installable_applet_names();
    if !names.contains(&"flm-box") {
        names.push("flm-box");
    }

    for applet in names {
        let link_name = applet_link_filename(applet);
        let link_path = target_dir.join(link_name);
        match link_path.symlink_metadata() {
            Ok(_existing) => {
                if let Err(err) = std::fs::remove_file(&link_path) {
                    tracing::debug!(
                        error = %err,
                        path = %link_path.display(),
                        "failed removing pre-existing applet link before re-linking"
                    );
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    path = %link_path.display(),
                    "failed inspecting pre-existing applet link metadata"
                );
            }
        }
        create_binary_link(&canonical_bin, &link_path)?;
        installed.push(link_path);
    }

    Ok(installed)
}

#[must_use]
fn applet_link_filename(applet: &str) -> String {
    #[cfg(target_os = "windows")]
    {
        format!("{applet}.exe")
    }
    #[cfg(not(target_os = "windows"))]
    {
        applet.to_owned()
    }
}

fn create_binary_link(source_bin: &Path, link_path: &Path) -> Result<(), BoxError> {
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(source_bin, link_path).map_err(|err| BoxError::IoError {
            path: link_path.display().to_string(),
            detail: format!(
                "failed to create symlink -> '{}': {err}",
                source_bin.display()
            ),
        })
    }
    #[cfg(target_os = "windows")]
    {
        std::os::windows::fs::symlink_file(source_bin, link_path)
            .or_else(|sym_err| {
                tracing::debug!(error = %sym_err, "symlink_file unavailable; falling back to hard_link");
                std::fs::hard_link(source_bin, link_path)
            })
            .map_err(|err| BoxError::IoError {
                path: link_path.display().to_string(),
                detail: format!(
                    "failed to create symlink/hardlink -> '{}': {err}",
                    source_bin.display()
                ),
            })
    }
    #[cfg(all(not(unix), not(target_os = "windows")))]
    {
        Err(BoxError::IoError {
            path: link_path.display().to_string(),
            detail: format!(
                "symlinks -> '{}' are unsupported on this target platform",
                source_bin.display()
            ),
        })
    }
}

/// Builds a host-backed [`OsBoxVfs`] and [`BoxEnv`] for the given [`BoxExecutionMode`].
///
/// - In [`BoxExecutionMode::UnsandboxedHost`], mounts `/` (`env.sandboxed = false`), sets
///   `env.max_output_bytes = usize::MAX`, and sets `env.walk_budget` to unrestricted (`usize::MAX`).
/// - In [`BoxExecutionMode::Sandboxed`], jails [`OsBoxVfs`] to `workspace_root` (`env.sandboxed = true`)
///   and preserves bounded walk/output budgets.
#[must_use]
pub fn build_host_vfs_and_env_with_mode(mode: &BoxExecutionMode) -> (OsBoxVfs, BoxEnv) {
    let cwd_path = std::env::current_dir().unwrap_or_else(|err| {
        tracing::debug!(error = %err, "current_dir failed; falling back to root");
        PathBuf::from(ROOT_SLASH)
    });
    let cwd_norm = normalize_vfs_path(ROOT_SLASH, &cwd_path.to_string_lossy())
        .unwrap_or_else(|_err| ROOT_SLASH.to_owned());

    let (root_norm, sandboxed) = match mode {
        BoxExecutionMode::UnsandboxedHost => (ROOT_SLASH.to_owned(), false),
        BoxExecutionMode::Sandboxed { workspace_root } => {
            let abs = workspace_root.canonicalize().unwrap_or_else(|err| {
                tracing::debug!(error = %err, "canonicalize failed for workspace_root");
                workspace_root.clone()
            });
            let norm = normalize_vfs_path(ROOT_SLASH, &abs.to_string_lossy())
                .unwrap_or_else(|_err| ROOT_SLASH.to_owned());
            (norm, true)
        }
    };

    let vfs = OsBoxVfs::with_virtual_root(&root_norm, &root_norm);
    let initial_cwd = if root_norm == ROOT_SLASH
        || cwd_norm == root_norm
        || cwd_norm
            .strip_prefix(&root_norm)
            .is_some_and(|rest| rest.starts_with('/'))
    {
        cwd_norm
    } else {
        root_norm
    };
    let mut env = BoxEnv::new(&initial_cwd).with_sandboxed(sandboxed);
    if let Some(handler) = DEFAULT_HOST_COMMAND_HANDLER.get() {
        env.external_handler = Some(Arc::clone(handler));
    }
    if !sandboxed {
        env.max_output_bytes = usize::MAX;
        env.max_walk_files = usize::MAX;
        env.max_walk_duration_ms = u64::MAX;
    }
    for (k, v) in std::env::vars() {
        env.set_var(&k, &v);
    }
    (vfs, env)
}

/// Builds a host-backed [`OsBoxVfs`] and [`BoxEnv`].
///
/// When `workspace_root` is `None`, resolves the mode via [`BoxExecutionMode::resolve_from_cli_and_env`]
/// (defaulting to [`BoxExecutionMode::UnsandboxedHost`]); when `Some(root)` is provided, runs in
/// [`BoxExecutionMode::Sandboxed`].
#[must_use]
pub fn build_host_vfs_and_env(workspace_root: Option<&Path>) -> (OsBoxVfs, BoxEnv) {
    let mode = BoxExecutionMode::resolve_from_cli_and_env(false, false, workspace_root);
    build_host_vfs_and_env_with_mode(&mode)
}

/// Executes a single `flm-box` applet or shell pipeline against a [`crate::vfs::BoxVfs`] and [`BoxEnv`]
/// without writing directly to host stdio (pure functional core used by tests and CLI wrappers).
///
/// # Errors
///
/// Returns [`BoxError`] if applet dispatch fails.
pub fn execute_multicall_in_vfs(
    applet: &str,
    args: &[String],
    vfs: &dyn crate::vfs::BoxVfs,
    env: &mut BoxEnv,
) -> Result<CommandOutput, BoxError> {
    if applet == "-c" {
        let script = args.first().ok_or_else(|| BoxError::InvalidArgument {
            applet: "sh".to_owned(),
            detail: "missing pipeline string after '-c'".to_owned(),
        })?;
        return execute_pipeline(script, vfs, env);
    }
    if (applet == "sh" || applet == "bash")
        && let Some(c_idx) = args.iter().position(|a| a == "-c")
        && let Some(script) = args.get(c_idx + 1)
    {
        return execute_pipeline(script, vfs, env);
    }
    execute_applet(applet, args, vfs, env)
}

/// Determines whether invoking `applet` with `args` requires reading outer host `stdin`.
///
/// In non-interactive subprocess environments (such as PowerShell, CI runners, or background tasks),
/// `std::io::stdin().is_terminal()` is `false` even when no pipeline was connected and the parent's
/// stdin pipe remains open indefinitely. Reading `stdin` to EOF unconditionally would block commands
/// like `flm box pwd`, `flm box ls`, `flm box head Cargo.toml`, `flm box rg pattern`, `flm box python -c ...`,
/// or `flm box sh -c ...`.
#[must_use]
pub fn applet_reads_outer_stdin(applet: &str, args: &[String]) -> bool {
    if args.iter().any(|a| a == "-") {
        return true;
    }

    match applet {
        "tr" | "tee" | "xargs" => true,
        "python" | "python3" => {
            if let Some(c_idx) = args.iter().position(|a| a == "-c") {
                args.get(c_idx + 1)
                    .is_some_and(|code| code.contains("stdin") || code.contains("input("))
            } else {
                args.is_empty()
            }
        }
        "sh" | "bash" => {
            if let Some(c_idx) = args.iter().position(|a| a == "-c") {
                args.get(c_idx + 1).is_some_and(|script| {
                    let trimmed = script.trim_start();
                    script.contains("stdin")
                        || script.contains("read ")
                        || trimmed == "cat"
                        || trimmed.starts_with("cat |")
                        || trimmed.starts_with("awk ")
                        || trimmed.starts_with("sed ")
                        || trimmed.starts_with("grep ")
                        || trimmed.starts_with("wc ")
                        || trimmed.starts_with("tr ")
                        || trimmed.starts_with("jq ")
                })
            } else {
                args.is_empty()
            }
        }
        "cat" | "head" | "tail" | "wc" | "sort" | "uniq" | "nl" | "rev" | "tac" | "base64"
        | "sha256sum" | "md5sum" | "xxd" | "hexdump" | "od" | "cut" | "paste" => {
            count_positional_args(applet, args) == 0
        }
        "sed" | "awk" | "jq" => count_positional_args(applet, args) <= 1,
        "grep" => {
            let recursive = args
                .iter()
                .any(|a| a == "-r" || a == "-R" || a == "--recursive");
            !recursive && count_positional_args(applet, args) <= 1
        }
        "patch" => !args.iter().any(|a| a == "-i" || a.starts_with("--input=")),
        _ => false,
    }
}

fn count_positional_args(applet: &str, args: &[String]) -> usize {
    let mut count = 0usize;
    let mut skip_count = 0usize;
    let mut has_explicit_pattern = false;
    let mut after_double_dash = false;
    for arg in args {
        if skip_count > 0 {
            skip_count -= 1;
            continue;
        }
        if after_double_dash {
            count += 1;
            continue;
        }
        if arg == "--" {
            after_double_dash = true;
            continue;
        }
        if arg.starts_with('-') && arg.len() > 1 {
            if matches!(
                (applet, arg.as_str()),
                ("grep" | "rg" | "sed", "-e" | "-f" | "--regexp" | "--file")
                    | ("awk" | "jq", "-f" | "--file" | "--from-file")
            ) {
                has_explicit_pattern = true;
                skip_count = 1;
                continue;
            }
            if matches!(
                (applet, arg.as_str()),
                ("jq", "--arg" | "--argjson" | "--slurpfile" | "--rawfile")
            ) {
                skip_count = 2;
                continue;
            }
            let takes_single_value = matches!(
                (applet, arg.as_str()),
                ("head" | "tail", "-n" | "-c")
                    | ("cut" | "paste", "-d" | "-f" | "-b" | "-c")
                    | ("sort", "-k" | "-t" | "-o")
                    | ("awk", "-F" | "-v")
                    | ("grep" | "rg", "-m" | "-A" | "-B" | "-C")
            );
            if takes_single_value {
                skip_count = 1;
            }
            continue;
        }
        count += 1;
    }
    count + usize::from(has_explicit_pattern)
}

fn write_stdout_bytes(bytes: &[u8]) {
    if let Err(err) = std::io::stdout()
        .write_all(bytes)
        .and_then(|()| std::io::stdout().flush())
    {
        tracing::debug!(error = %err, "flm-box: failed writing to stdout");
    }
}

fn write_stderr_bytes(bytes: &[u8]) {
    if let Err(err) = std::io::stderr()
        .write_all(bytes)
        .and_then(|()| std::io::stderr().flush())
    {
        tracing::debug!(error = %err, "flm-box: failed writing to stderr");
    }
}

fn write_stdout_line(line: &str) {
    if let Err(err) = writeln!(std::io::stdout(), "{line}") {
        tracing::debug!(error = %err, "flm-box: failed writing line to stdout");
    }
}

fn write_stderr_line(line: &str) {
    if let Err(err) = writeln!(std::io::stderr(), "{line}") {
        tracing::debug!(error = %err, "flm-box: failed writing line to stderr");
    }
}

/// Runs a `flm-box` applet or interactive `sh` REPL on the host OS using an explicit [`BoxExecutionMode`].
///
/// # Errors
///
/// Returns [`BoxError`] if execution fails.
pub fn run_host_applet_with_mode(
    applet: &str,
    args: &[String],
    mode: &BoxExecutionMode,
) -> Result<i32, BoxError> {
    let (vfs, mut env) = build_host_vfs_and_env_with_mode(mode);

    if (applet == "sh" || applet == "bash") && args.is_empty() && std::io::stdin().is_terminal() {
        return run_interactive_box_shell(&vfs, &mut env);
    }

    if !std::io::stdin().is_terminal() && applet_reads_outer_stdin(applet, args) {
        let mut stdin_buf = String::new();
        if let Err(err) = std::io::stdin().read_to_string(&mut stdin_buf) {
            tracing::debug!(error = %err, "flm-box multicall: failed reading piped stdin");
        } else {
            env.stdin = stdin_buf;
        }
    }

    let out = execute_multicall_in_vfs(applet, args, &vfs, &mut env)?;
    if !out.stdout.is_empty() {
        write_stdout_bytes(out.stdout.as_bytes());
    }
    if !out.stderr.is_empty() {
        write_stderr_bytes(out.stderr.as_bytes());
    }
    Ok(out.exit_code)
}

/// Runs a `flm-box` applet or interactive `sh` REPL on the host OS, streaming output to `stdout`/`stderr`.
///
/// # Errors
///
/// Returns [`BoxError`] if execution fails.
pub fn run_host_applet(
    applet: &str,
    args: &[String],
    workspace_root: Option<&Path>,
) -> Result<i32, BoxError> {
    let mode = BoxExecutionMode::resolve_from_cli_and_env(false, false, workspace_root);
    run_host_applet_with_mode(applet, args, &mode)
}

fn run_interactive_box_shell(
    vfs: &dyn crate::vfs::BoxVfs,
    env: &mut BoxEnv,
) -> Result<i32, BoxError> {
    let stdin = std::io::stdin();
    let mut line = String::new();

    loop {
        let mode_badge = if env.sandboxed { "sandbox" } else { "host" };
        let prompt = format!("{}({mode_badge}):{}$ ", env.shell_name, env.cwd);
        write_stdout_bytes(prompt.as_bytes());
        line.clear();
        let n = stdin
            .lock()
            .read_line(&mut line)
            .map_err(|err| BoxError::IoError {
                path: "stdin".to_owned(),
                detail: format!("failed to read interactive shell line: {err}"),
            })?;
        if n == 0 {
            write_stdout_line("");
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "exit" || trimmed == "quit" {
            break;
        }
        if let Some(code_str) = trimmed.strip_prefix("exit ") {
            let code = code_str.trim().parse::<i32>().unwrap_or(EXIT_CODE_SUCCESS);
            return Ok(code);
        }

        match execute_pipeline(trimmed, vfs, env) {
            Ok(out) => {
                if !out.stdout.is_empty() {
                    write_stdout_bytes(out.stdout.as_bytes());
                }
                if !out.stderr.is_empty() {
                    write_stderr_bytes(out.stderr.as_bytes());
                }
                env.last_exit_code = out.exit_code;
            }
            Err(err) => {
                write_stderr_line(&format!("flm-box: {err}"));
                env.last_exit_code = EXIT_CODE_ERROR;
            }
        }
    }

    Ok(env.last_exit_code)
}

#[derive(serde::Serialize)]
struct AppletListPayload<'a> {
    applets: &'a [&'static str],
    count: usize,
}

#[derive(serde::Serialize)]
struct SymlinkInstallPayload {
    installed_count: usize,
    target_dir: String,
    target_binary: String,
    applets: Vec<String>,
}

fn handle_list_applets_flag(effective_json: bool) -> i32 {
    let applets = installable_applet_names();
    if effective_json {
        let payload = AppletListPayload {
            applets: &applets,
            count: applets.len(),
        };
        let serialized = serde_json::to_string_pretty(&payload).unwrap_or_else(|err| {
            tracing::debug!(error = %err, "failed serializing flm-box applet list JSON");
            "{}".to_owned()
        });
        write_stdout_line(&serialized);
    } else {
        for applet in applets {
            write_stdout_line(applet);
        }
    }
    EXIT_CODE_SUCCESS
}

fn handle_install_symlinks_flag(
    raw_args: &[String],
    idx: usize,
    arg: &str,
    effective_json: bool,
    effective_quiet: bool,
) -> Result<i32, BoxError> {
    let target_dir_str = raw_args
        .get(idx + 1)
        .ok_or_else(|| BoxError::InvalidArgument {
            applet: "flm-box".to_owned(),
            detail: format!("missing target directory after '{arg}'"),
        })?;
    let current_exe = std::env::current_exe().map_err(|err| BoxError::IoError {
        path: "current_exe".to_owned(),
        detail: format!("failed to resolve current executable path: {err}"),
    })?;
    let target_dir = PathBuf::from(target_dir_str);
    let installed = install_applet_symlinks(&target_dir, &current_exe)?;
    if effective_json {
        let applets: Vec<String> = installed
            .iter()
            .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .collect();
        let payload = SymlinkInstallPayload {
            installed_count: installed.len(),
            target_dir: target_dir.display().to_string(),
            target_binary: current_exe.display().to_string(),
            applets,
        };
        let serialized = serde_json::to_string_pretty(&payload).unwrap_or_else(|err| {
            tracing::debug!(error = %err, "failed serializing flm-box symlink install JSON");
            "{}".to_owned()
        });
        write_stdout_line(&serialized);
    } else if !effective_quiet {
        write_stdout_line(&format!(
            "Installed {} flm-box applet symlinks in '{}' -> '{}'",
            installed.len(),
            target_dir.display(),
            current_exe.display()
        ));
    }
    Ok(EXIT_CODE_SUCCESS)
}

/// Runs the `flm box` / `flm-box` dispatcher given CLI arguments following `flm box` (or `flm-box`),
/// honoring explicit `json_output` (`--json`) and `quiet` (`-q` / `--quiet`) flags.
///
/// # Errors
///
/// Returns [`BoxError`] if symlink installation or applet execution fails.
pub fn run_box_subcommand_with_options(
    raw_args: &[String],
    json_output: bool,
    quiet: bool,
) -> Result<i32, BoxError> {
    let mut idx = 0usize;
    let mut workspace_root: Option<PathBuf> = None;
    let mut explicit_sandbox = false;
    let mut explicit_unsandboxed = false;
    let mut effective_json = json_output;
    let mut effective_quiet = quiet;

    while let Some(arg) = raw_args.get(idx) {
        if arg == FLAG_JSON_OUTPUT {
            effective_json = true;
            idx += 1;
            continue;
        }
        if arg == FLAG_QUIET_SHORT || arg == FLAG_QUIET_LONG {
            effective_quiet = true;
            idx += 1;
            continue;
        }
        if arg == FLAG_LIST_APPLETS || arg == FLAG_LIST_FULL {
            return Ok(handle_list_applets_flag(effective_json));
        }
        if arg == FLAG_INSTALL_SYMLINKS || arg == FLAG_INSTALL_ALIAS {
            return handle_install_symlinks_flag(
                raw_args,
                idx,
                arg,
                effective_json,
                effective_quiet,
            );
        }
        if arg == FLAG_SANDBOX_MODE {
            explicit_sandbox = true;
            idx += 1;
            continue;
        }
        if arg == FLAG_UNSANDBOXED_MODE {
            explicit_unsandboxed = true;
            idx += 1;
            continue;
        }
        if arg == FLAG_WORKSPACE_ROOT {
            let root_dir = raw_args
                .get(idx + 1)
                .ok_or_else(|| BoxError::InvalidArgument {
                    applet: "flm-box".to_owned(),
                    detail: "missing directory path after '--root'".to_owned(),
                })?;
            workspace_root = Some(PathBuf::from(root_dir));
            idx += 2;
            continue;
        }
        if arg == "--" {
            idx += 1;
            break;
        }
        if arg == "-c" {
            let script = raw_args
                .get(idx + 1)
                .ok_or_else(|| BoxError::InvalidArgument {
                    applet: "sh".to_owned(),
                    detail: "missing pipeline string after '-c'".to_owned(),
                })?;
            let mode = BoxExecutionMode::resolve_from_cli_and_env(
                explicit_sandbox,
                explicit_unsandboxed,
                workspace_root.as_deref(),
            );
            return run_host_applet_with_mode("sh", &["-c".to_owned(), script.clone()], &mode);
        }
        break;
    }

    let mode = BoxExecutionMode::resolve_from_cli_and_env(
        explicit_sandbox,
        explicit_unsandboxed,
        workspace_root.as_deref(),
    );
    let remaining = raw_args.get(idx..).unwrap_or(&[]);
    if let Some((applet, applet_args)) = remaining.split_first() {
        if applet == "-c" {
            let script = applet_args
                .first()
                .ok_or_else(|| BoxError::InvalidArgument {
                    applet: "sh".to_owned(),
                    detail: "missing pipeline string after '-c'".to_owned(),
                })?;
            return run_host_applet_with_mode("sh", &["-c".to_owned(), script.clone()], &mode);
        }
        run_host_applet_with_mode(applet, applet_args, &mode)
    } else {
        run_host_applet_with_mode("sh", &[], &mode)
    }
}

/// Runs the `flm box` / `flm-box` dispatcher given CLI arguments following `flm box` (or `flm-box`).
///
/// Supports:
/// - `--list` / `--list-full`
/// - `--install-symlinks <DIR>` / `--install <DIR>`
/// - `--sandbox` (opt into [`BoxExecutionMode::Sandboxed`] jailed to current directory)
/// - `--unsandboxed` (force [`BoxExecutionMode::UnsandboxedHost`] default)
/// - `--root <DIR> <applet> [args...]` (implies [`BoxExecutionMode::Sandboxed`] jailed to `<DIR>`)
/// - `-c <pipeline>` (shorthand for `sh -c <pipeline>`)
/// - `<applet> [args...]` (or defaults to interactive `sh` when no arguments are given)
///
/// # Errors
///
/// Returns [`BoxError`] if symlink installation or applet execution fails.
pub fn run_box_subcommand(raw_args: &[String]) -> Result<i32, BoxError> {
    run_box_subcommand_with_options(raw_args, false, false)
}

/// Checks `argv[0]` at process startup (`std::env::args_os()`) using a custom list of
/// top-level CLI dispatcher names (`passthrough_dispatchers`, e.g. `&["my-cli"]`).
///
/// - If `argv[0]` matches any entry in `passthrough_dispatchers`, returns `None` so the host binary's
///   normal CLI parser runs.
/// - If `argv[0]` is `"flm-box"`, runs [`run_box_subcommand`] and returns `Some(exit_code)`.
/// - If `argv[0]` matches a built-in applet (`rg`, `jq`, `fd`, `sh`, `[`, `sed`, `awk`, etc.),
///   executes the applet immediately and returns `Some(exit_code)`.
#[must_use]
pub fn try_intercept_multicall_with_dispatchers(passthrough_dispatchers: &[&str]) -> Option<i32> {
    let mut args_iter = std::env::args_os();
    let arg0 = args_iter.next()?;
    let invoked = extract_invoked_binary_name(&arg0);

    if passthrough_dispatchers.contains(&invoked.as_str()) {
        return None;
    }

    let rest: Vec<String> = args_iter
        .map(|s| s.to_string_lossy().into_owned())
        .collect();

    if invoked == "flm-box" {
        return match run_box_subcommand(&rest) {
            Ok(code) => Some(code),
            Err(err) => {
                write_stderr_line(&format!("flm-box: {err}"));
                Some(EXIT_CODE_ERROR)
            }
        };
    }

    if is_supported_applet(&invoked) {
        return match run_host_applet(&invoked, &rest, None) {
            Ok(code) => Some(code),
            Err(err) => {
                write_stderr_line(&format!("{invoked}: {err}"));
                Some(EXIT_CODE_ERROR)
            }
        };
    }

    None
}

/// Checks `argv[0]` at process startup (`std::env::args_os()`).
///
/// If the current binary was invoked via a symlink named after a `flm-box` applet
/// (e.g. `rg`, `jq`, `fd`, `sh`, `[`, `yes`, `sed`, `awk`, `grep`, `tree`, `sha256sum`) or `flm-box`,
/// executes the applet immediately and returns `Some(exit_code)`.
/// If invoked as `flm` (or `flm-cli`), returns `None` so standard `clap` CLI parsing proceeds.
#[must_use]
pub fn try_intercept_multicall_from_env() -> Option<i32> {
    try_intercept_multicall_with_dispatchers(&["flm", "flm-cli"])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vfs::{BoxVfs as _, InMemoryBoxVfs};

    #[test]
    fn test_extract_invoked_binary_name_handles_paths_and_exe() {
        assert_eq!(
            extract_invoked_binary_name(OsStr::new("/usr/local/bin/rg")),
            "rg"
        );
        assert_eq!(extract_invoked_binary_name(OsStr::new("/tmp/bin/[")), "[");
        assert_eq!(
            extract_invoked_binary_name(OsStr::new("/tmp/bin/yes")),
            "yes"
        );
        assert_eq!(
            extract_invoked_binary_name(OsStr::new("C:\\Users\\dev\\.flm\\bin\\JQ.EXE")),
            "jq"
        );
        assert_eq!(extract_invoked_binary_name(OsStr::new("flm")), "flm");
        assert!(!applet_reads_outer_stdin(
            "grep",
            &["-e".to_owned(), "pat".to_owned(), "file.txt".to_owned()]
        ));
        assert!(applet_reads_outer_stdin(
            "grep",
            &["-e".to_owned(), "pat".to_owned()]
        ));
        assert!(applet_reads_outer_stdin(
            "jq",
            &[
                "--arg".to_owned(),
                "k".to_owned(),
                "v".to_owned(),
                ".".to_owned()
            ]
        ));
        assert!(!applet_reads_outer_stdin(
            "jq",
            &[
                "--arg".to_owned(),
                "k".to_owned(),
                "v".to_owned(),
                ".".to_owned(),
                "input.json".to_owned()
            ]
        ));
    }

    #[test]
    fn test_is_supported_applet_recognizes_builtins_and_agent_applets() {
        for &applet in &[
            "sh",
            "bash",
            "rg",
            "fd",
            "jq",
            "sed",
            "awk",
            "grep",
            "find",
            "diff",
            "patch",
            "sha256sum",
            "tar",
            "tree",
            "xxd",
            "[",
            "[[",
            ":",
            "yes",
            "nl",
            "printf",
            "file",
            "strings",
            "free",
            "uptime",
            "nproc",
            "nc",
            "lsof",
            "expr",
        ] {
            assert!(
                is_supported_applet(applet),
                "expected '{applet}' to be a supported multicall applet"
            );
        }
        assert!(!is_supported_applet("flm"));
        assert!(!is_supported_applet("nonexistent_binary_xyz"));
    }

    #[test]
    fn test_install_applet_symlinks_creates_all_links_including_bracket_and_yes()
    -> Result<(), BoxError> {
        let tmp = tempfile::tempdir().map_err(|e| BoxError::IoError {
            path: "tempdir".to_owned(),
            detail: e.to_string(),
        })?;
        let fake_bin = tmp.path().join("flm");
        std::fs::write(&fake_bin, b"#!/bin/sh\n").map_err(|e| BoxError::IoError {
            path: fake_bin.display().to_string(),
            detail: e.to_string(),
        })?;

        let bin_dir = tmp.path().join("bin");
        let installed_first = install_applet_symlinks(&bin_dir, &fake_bin)?;
        assert!(
            installed_first.len() >= 95,
            "expected at least 95 applet symlinks, got {}",
            installed_first.len()
        );
        for expected in ["sh", "rg", "jq", "fd", "yes", "free", "nl", "flm-box"] {
            let link_meta = bin_dir
                .join(applet_link_filename(expected))
                .symlink_metadata()
                .map_err(|err| BoxError::IoError {
                    path: expected.to_owned(),
                    detail: format!("expected link in {}: {err}", bin_dir.display()),
                })?;
            assert!(link_meta.file_type().is_symlink() || link_meta.is_file());
        }
        #[cfg(unix)]
        {
            assert!(
                bin_dir
                    .join("[")
                    .symlink_metadata()
                    .expect("bracket link")
                    .file_type()
                    .is_symlink()
            );
            assert!(
                bin_dir
                    .join("[[")
                    .symlink_metadata()
                    .expect("double-bracket link")
                    .file_type()
                    .is_symlink()
            );
        }

        // Second run must overwrite existing links idempotently without error
        let installed_second = install_applet_symlinks(&bin_dir, &fake_bin)?;
        assert_eq!(installed_first.len(), installed_second.len());
        Ok(())
    }

    #[test]
    fn test_dual_mode_unsandboxed_vs_sandboxed_execution() -> Result<(), BoxError> {
        // 1. Default CLI / symlink mode is UnsandboxedHost (env.sandboxed == false)
        let cli_mode = BoxExecutionMode::resolve_from_cli_and_env(false, true, None);
        assert_eq!(cli_mode, BoxExecutionMode::UnsandboxedHost);
        let (_host_vfs, host_env) = build_host_vfs_and_env_with_mode(&cli_mode);
        assert!(!host_env.sandboxed);
        assert_eq!(host_env.max_output_bytes, usize::MAX);

        // 2. Explicit --sandbox or --root <dir> switches to Sandboxed (env.sandboxed == true)
        let sandbox_mode =
            BoxExecutionMode::resolve_from_cli_and_env(true, false, Some(Path::new("/tmp")));
        assert!(sandbox_mode.is_sandboxed());
        let (_jailed_vfs, jailed_env) = build_host_vfs_and_env_with_mode(&sandbox_mode);
        assert!(jailed_env.sandboxed);

        // 3. Default BoxEnv::new(...) used by Apps (Flutter Desktop/Mobile/Web) & Sandboxed Agent is sandboxed
        let vfs = InMemoryBoxVfs::new("/workspace");
        vfs.write_file("/workspace/check.txt", b"ok\n")?;
        let mut app_env = BoxEnv::new("/workspace");
        assert!(app_env.sandboxed);

        // Builtin `[` and `yes` work inside sandboxed mode
        let bracket_out = execute_multicall_in_vfs(
            "[",
            &["-f".to_owned(), "check.txt".to_owned(), "]".to_owned()],
            &vfs,
            &mut app_env,
        )?;
        assert!(bracket_out.is_success());

        let yes_out = execute_pipeline("yes hello | head -n 2", &vfs, &mut app_env)?;
        assert_eq!(yes_out.stdout, "hello\nhello\n");

        // Unknown external binary is strictly rejected in Sandboxed mode
        let forbidden_ext =
            execute_multicall_in_vfs("nonexistent_host_cmd_xyz", &[], &vfs, &mut app_env);
        assert!(matches!(forbidden_ext, Err(_err)));

        Ok(())
    }

    #[test]
    fn test_dash_c_shorthand_executes_shell_pipeline() -> Result<(), BoxError> {
        let vfs = InMemoryBoxVfs::new("/workspace");
        let mut env = BoxEnv::new("/workspace");
        let out = execute_multicall_in_vfs("-c", &["echo hello_box".to_owned()], &vfs, &mut env)?;
        assert!(out.is_success());
        assert_eq!(out.stdout, "hello_box\n");

        let code =
            run_box_subcommand_with_options(&["-c".to_owned(), "true".to_owned()], false, true)?;
        assert_eq!(code, EXIT_CODE_SUCCESS);

        let code_after_sep = run_box_subcommand_with_options(
            &["--".to_owned(), "-c".to_owned(), "true".to_owned()],
            false,
            true,
        )?;
        assert_eq!(code_after_sep, EXIT_CODE_SUCCESS);
        Ok(())
    }
}
