//! CLI output helpers respecting quiet and json global options.

use std::sync::atomic::{AtomicBool, Ordering};

static QUIET: AtomicBool = AtomicBool::new(false);
static JSON: AtomicBool = AtomicBool::new(false);

/// Initialize the global output state.
pub fn init(quiet: bool, json: bool) {
    QUIET.store(quiet, Ordering::Relaxed);
    JSON.store(json, Ordering::Relaxed);
}

/// Check if quiet mode is enabled.
pub fn is_quiet() -> bool {
    QUIET.load(Ordering::Relaxed)
}

/// Check if JSON mode is enabled.
pub fn is_json() -> bool {
    JSON.load(Ordering::Relaxed)
}

/// Write formatted arguments to `stdout`, ignoring `BrokenPipe` when piped to `head`/`jq`.
pub fn write_stdout_fmt(args: std::fmt::Arguments<'_>, flush_after: bool) {
    use std::io::Write;
    let mut stdout = std::io::stdout().lock();
    if let Err(err) = stdout.write_fmt(args) {
        if err.kind() != std::io::ErrorKind::BrokenPipe {
            tracing::trace!("failed writing to stdout: {err}");
        }
        return;
    }
    if flush_after
        && let Err(err) = stdout.flush()
        && err.kind() != std::io::ErrorKind::BrokenPipe
    {
        tracing::trace!("failed flushing stdout: {err}");
    }
}

/// Write a line to `stdout`, ignoring `BrokenPipe` when piped to `head`/`jq`.
pub fn write_stdout_line(args: std::fmt::Arguments<'_>) {
    use std::io::Write;
    let mut stdout = std::io::stdout().lock();
    if let Err(err) = stdout
        .write_fmt(args)
        .and_then(|()| stdout.write_all(b"\n"))
        && err.kind() != std::io::ErrorKind::BrokenPipe
    {
        tracing::trace!("failed writing line to stdout: {err}");
    }
}

/// Print to stdout, unless `--quiet` or `--json` is set.
#[macro_export]
macro_rules! out_print {
    ($($arg:tt)*) => {
        if !$crate::output::is_quiet() && !$crate::output::is_json() {
            $crate::output::write_stdout_fmt(format_args!($($arg)*), true);
        }
    };
}

/// Print to stdout with newline, unless `--quiet` or `--json` is set.
#[macro_export]
macro_rules! out_println {
    () => {
        if !$crate::output::is_quiet() && !$crate::output::is_json() {
            $crate::output::write_stdout_line(format_args!(""));
        }
    };
    ($($arg:tt)*) => {
        if !$crate::output::is_quiet() && !$crate::output::is_json() {
            $crate::output::write_stdout_line(format_args!($($arg)*));
        }
    };
}

/// Always print to stdout with newline, even if `--json` is set, but respect `--quiet`.
/// (Used for actual JSON output).
#[macro_export]
macro_rules! out_json {
    ($data:expr) => {
        if !$crate::output::is_quiet() {
            match serde_json::to_string_pretty($data) {
                Ok(json_str) => $crate::output::write_stdout_line(format_args!("{json_str}")),
                Err(err) => eprintln!("JSON serialization error: {err}"),
            }
        }
    };
}

/// Always print a single-line JSON object to stdout with newline, even if `--json` is set,
/// respecting `--quiet`. Used for JSONL event streaming (`--jsonl`).
#[macro_export]
macro_rules! out_jsonl {
    ($data:expr) => {
        if !$crate::output::is_quiet() {
            match serde_json::to_string($data) {
                Ok(json_str) => $crate::output::write_stdout_line(format_args!("{json_str}")),
                Err(err) => eprintln!("JSONL serialization error: {err}"),
            }
        }
    };
}

/// Flush stdout if normal output is enabled.
pub fn flush() {
    if !is_quiet() && !is_json() {
        use std::io::Write;
        if let Err(err) = std::io::stdout().flush() {
            tracing::trace!("failed flushing stdout: {err}");
        }
    }
}

/// Environment variable name to override tracing log level.
pub const ENV_LOG_LEVEL: &str = "FLM_LOG_LEVEL";

/// Standard Rust ecosystem tracing environment variable fallback.
pub const ENV_RUST_LOG: &str = "RUST_LOG";

/// Environment variable name to specify a log file for tracing output.
pub const ENV_LOG_FILE: &str = "FLM_LOG_FILE";

/// Strongly typed log level filter for CLI diagnostic tracing.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogLevel {
    /// Finest-grained tracing events.
    Trace,
    /// Detailed diagnostic information for debugging and per-step timings.
    Debug,
    /// High-level informational events and operational milestones.
    Info,
    /// Non-fatal warnings and fallback conditions.
    Warn,
    /// Critical error events.
    Error,
    /// Silence all tracing diagnostics.
    Off,
}

impl From<LogLevel> for tracing_subscriber::filter::LevelFilter {
    fn from(level: LogLevel) -> Self {
        match level {
            LogLevel::Trace => Self::TRACE,
            LogLevel::Debug => Self::DEBUG,
            LogLevel::Info => Self::INFO,
            LogLevel::Warn => Self::WARN,
            LogLevel::Error => Self::ERROR,
            LogLevel::Off => Self::OFF,
        }
    }
}

/// Error parsing a string into a [`LogLevel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseLogLevelError(pub String);

impl std::fmt::Display for ParseLogLevelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Unknown log level '")?;
        f.write_str(&self.0)?;
        f.write_str("', expected trace, debug, info, warn, error, or off")
    }
}

impl std::error::Error for ParseLogLevelError {}

impl std::str::FromStr for LogLevel {
    type Err = ParseLogLevelError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.eq_ignore_ascii_case("trace") {
            Ok(Self::Trace)
        } else if s.eq_ignore_ascii_case("debug") {
            Ok(Self::Debug)
        } else if s.eq_ignore_ascii_case("info") {
            Ok(Self::Info)
        } else if s.eq_ignore_ascii_case("warn") {
            Ok(Self::Warn)
        } else if s.eq_ignore_ascii_case("error") {
            Ok(Self::Error)
        } else if s.eq_ignore_ascii_case("off") {
            Ok(Self::Off)
        } else {
            Err(ParseLogLevelError(s.to_owned()))
        }
    }
}

/// Resolve the effective log file path from explicit CLI argument and environment variable.
#[must_use]
pub fn resolve_log_file(explicit: Option<&std::path::Path>) -> Option<std::path::PathBuf> {
    explicit
        .map(std::path::Path::to_path_buf)
        .or_else(|| std::env::var_os(ENV_LOG_FILE).map(std::path::PathBuf::from))
}

/// Resolve tracing [`tracing_subscriber::filter::LevelFilter`] given an explicit flag, optional environment value, verbose/quiet flags, and default level.
#[must_use]
pub fn resolve_level_with_env(
    explicit: Option<LogLevel>,
    env_val: Option<&str>,
    verbose: bool,
    quiet: bool,
    default_level: tracing_subscriber::filter::LevelFilter,
) -> tracing_subscriber::filter::LevelFilter {
    if let Some(level) = explicit {
        return level.into();
    }
    if let Some(val) = env_val {
        match val.parse::<LogLevel>() {
            Ok(level) => return level.into(),
            Err(err) => {
                tracing::debug!("Failed to parse {ENV_LOG_LEVEL}={val}: {err}");
            }
        }
    }
    if verbose {
        return tracing_subscriber::filter::LevelFilter::DEBUG;
    }
    if quiet {
        return tracing_subscriber::filter::LevelFilter::ERROR;
    }
    default_level
}

fn read_env_log_level() -> Option<String> {
    for var_name in [ENV_LOG_LEVEL, ENV_RUST_LOG] {
        match std::env::var(var_name) {
            Ok(env_val) if !env_val.trim().is_empty() => {
                let trimmed = env_val.trim();
                let token = trimmed
                    .rsplit_once('=')
                    .map_or(trimmed, |(_, level_part)| level_part.trim());
                return Some(token.to_owned());
            }
            Ok(_) | Err(std::env::VarError::NotPresent) => {}
            Err(std::env::VarError::NotUnicode(os_str)) => {
                tracing::debug!("Environment variable {var_name} is not valid unicode: {os_str:?}");
            }
        }
    }
    None
}

/// Resolve the effective tracing [`tracing_subscriber::filter::LevelFilter`] from explicit flag, environment variable, verbose/debug mode, and quiet mode.
///
/// Defaults to [`tracing_subscriber::filter::LevelFilter::ERROR`] when `-v` / `FLM_LOG_LEVEL` / `RUST_LOG` is unset so normal CLI runs never spam `INFO`/`WARN` lines onto `stderr`.
#[must_use]
pub fn resolve_log_level(
    explicit: Option<LogLevel>,
    verbose: bool,
    quiet: bool,
) -> tracing_subscriber::filter::LevelFilter {
    let env_val = read_env_log_level();
    resolve_level_with_env(
        explicit,
        env_val.as_deref(),
        verbose,
        quiet,
        tracing_subscriber::filter::LevelFilter::ERROR,
    )
}

/// Resolve the effective tracing [`tracing_subscriber::filter::LevelFilter`] for interactive REPL sessions with an explicit environment value override.
#[must_use]
pub fn resolve_repl_log_level_with_env(
    explicit: Option<LogLevel>,
    env_val: Option<&str>,
    verbose: bool,
    quiet: bool,
) -> tracing_subscriber::filter::LevelFilter {
    resolve_level_with_env(
        explicit,
        env_val,
        verbose,
        quiet,
        tracing_subscriber::filter::LevelFilter::ERROR,
    )
}

/// Resolve the effective tracing [`tracing_subscriber::filter::LevelFilter`] for interactive REPL sessions.
///
/// Defaults to [`tracing_subscriber::filter::LevelFilter::ERROR`] so background subsystems never trample the active prompt unless `-v` or `RUST_LOG` / `FLM_LOG_LEVEL` is set.
#[must_use]
pub fn resolve_repl_log_level(
    explicit: Option<LogLevel>,
    verbose: bool,
    quiet: bool,
) -> tracing_subscriber::filter::LevelFilter {
    let env_val = read_env_log_level();
    resolve_repl_log_level_with_env(explicit, env_val.as_deref(), verbose, quiet)
}

/// Initialize the global tracing subscriber directing logs to stderr or an optional log file.
///
/// # Errors
/// Returns an error if the specified log file cannot be created or opened, or if setting
/// the global default tracing subscriber fails.
pub fn init_tracing(
    level: tracing_subscriber::filter::LevelFilter,
    log_file: Option<&std::path::Path>,
) -> flm_common::Result<()> {
    if let Some(path) = log_file {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(level)
            .with_writer(std::sync::Mutex::new(file))
            .with_ansi(false)
            .finish();
        tracing::subscriber::set_global_default(subscriber)
            .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    } else {
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(level)
            .with_writer(std::io::stderr)
            .finish();
        tracing::subscriber::set_global_default(subscriber)
            .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    }
    Ok(())
}
