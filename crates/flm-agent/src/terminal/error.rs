//! Error types and working-directory guards for terminal engines (`L92.A.1`, `L181.B`).

use std::path::Path;

use thiserror::Error;

const FORBIDDEN_CWD_CHARS_REASON: &str =
    "terminal working directory must not contain NUL, CR, or LF characters";

/// Structured error conditions across terminal engines.
#[derive(Debug, Error)]
pub enum TerminalError {
    /// Engine backend is unavailable on the current platform or configuration.
    #[error("terminal engine '{engine}' is not available: {reason}")]
    EngineUnavailable {
        /// Engine identifier name.
        engine: &'static str,
        /// Reason description.
        reason: String,
    },

    /// Invalid or unsafe working directory supplied to a terminal engine (`L181.B`).
    #[error("invalid terminal working directory: {0}")]
    InvalidCwd(String),

    /// Command execution or process spawn failure.
    #[error("terminal execution failed: {0}")]
    ExecutionFailed(String),

    /// Pure-Rust `flm-box` execution error.
    #[error("flm-box error: {0}")]
    Box(String),

    /// Embedded Python `monty` runtime exception.
    #[error("monty repl error: {0}")]
    Python(String),

    /// Underlying I/O error during terminal execution.
    #[error("terminal I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Execution was cancelled or killed by signal.
    #[error("terminal execution cancelled")]
    Cancelled,
}

/// Validates that `path` contains no `\0`, `\r`, or `\n` bytes that could corrupt
/// OS `chdir` calls or forge shell sentinel frames (`L181.B`).
///
/// # Errors
/// Returns [`TerminalError::InvalidCwd`] if `path` contains `\0`, `\r`, or `\n`.
pub fn validate_terminal_cwd_path(path: &Path) -> Result<(), TerminalError> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        if path
            .as_os_str()
            .as_bytes()
            .iter()
            .any(|&b| matches!(b, b'\0' | b'\n' | b'\r'))
        {
            return Err(TerminalError::InvalidCwd(
                FORBIDDEN_CWD_CHARS_REASON.to_owned(),
            ));
        }
    }
    if path
        .to_string_lossy()
        .chars()
        .any(|c| matches!(c, '\0' | '\n' | '\r'))
    {
        return Err(TerminalError::InvalidCwd(
            FORBIDDEN_CWD_CHARS_REASON.to_owned(),
        ));
    }
    Ok(())
}
