//! Core terminal engine types and descriptors (`L92.A.1`).

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

/// 5-engine terminal execution kinds (`L92.A.1`, Android Termux Bridge).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalEngineKind {
    /// Pure-Rust in-process POSIX shell & coreutils over `BoxVfs` (`crates/flm-box`).
    #[serde(alias = "box", alias = "flm_box")]
    FlmBox,
    /// Stateful in-process `monty` Python REPL retaining globals across snippets.
    #[serde(alias = "python", alias = "monty", alias = "monty_repl")]
    MontyRepl,
    /// Workspace-sandboxed native OS shell (Landlock/Seatbelt + RSS watchdog).
    #[serde(alias = "bash", alias = "sh", alias = "sandboxed_shell")]
    SandboxedShell,
    /// Persistent OS pseudoterminal / host shell execution engine.
    #[serde(
        alias = "pty",
        alias = "host",
        alias = "system_pty",
        alias = "pty_host"
    )]
    PtyHost,
    /// Android Termux `$PREFIX` (`/data/data/com.termux/files/usr`) & `RUN_COMMAND` (`apt`/`pkg`) bridge.
    #[serde(alias = "termux", alias = "termux_apt", alias = "termux_bridge")]
    TermuxBridge,
}

/// Hardcoded Termux `$PREFIX` directory on Android (`com.termux`).
pub const TERMUX_PREFIX_DIR: &str = "/data/data/com.termux/files/usr";
/// Termux binary directory (`$PREFIX/bin`) containing `apt`, `pkg`, `dpkg`, `bash`, and installed packages.
pub const TERMUX_BIN_DIR: &str = "/data/data/com.termux/files/usr/bin";
/// Termux shared library directory (`$PREFIX/lib`) required for `LD_LIBRARY_PATH`.
pub const TERMUX_LIB_DIR: &str = "/data/data/com.termux/files/usr/lib";
/// Termux temporary directory (`$PREFIX/tmp`) required for `TMPDIR`.
pub const TERMUX_TMP_DIR: &str = "/data/data/com.termux/files/usr/tmp";
/// Termux home directory on Android (`/data/data/com.termux/files/home`).
pub const TERMUX_HOME_DIR: &str = "/data/data/com.termux/files/home";
/// Android Intent action for Termux `RunCommandService`.
pub const TERMUX_RUN_COMMAND_ACTION: &str = "com.termux.RUN_COMMAND";
/// Android `RunCommandService` component class name in `com.termux`.
pub const TERMUX_RUN_COMMAND_SERVICE: &str = "com.termux.app.RunCommandService";

const STR_FLM_BOX: &str = "flm_box";
const STR_MONTY_REPL: &str = "monty_repl";
const STR_SANDBOXED_SHELL: &str = "sandboxed_shell";
const STR_PTY_HOST: &str = "pty_host";
const STR_TERMUX_BRIDGE: &str = "termux_bridge";

impl TerminalEngineKind {
    /// Returns the canonical `snake_case` string identifier for this engine kind.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::FlmBox => STR_FLM_BOX,
            Self::MontyRepl => STR_MONTY_REPL,
            Self::SandboxedShell => STR_SANDBOXED_SHELL,
            Self::PtyHost => STR_PTY_HOST,
            Self::TermuxBridge => STR_TERMUX_BRIDGE,
        }
    }

    /// Returns `true` if this engine executes in-process without OS process spawning.
    #[must_use]
    pub const fn is_in_process(&self) -> bool {
        matches!(self, Self::FlmBox | Self::MontyRepl)
    }

    /// Returns `true` if this engine spawns host OS or bridged Termux processes.
    #[must_use]
    pub const fn is_host_process(&self) -> bool {
        matches!(
            self,
            Self::SandboxedShell | Self::PtyHost | Self::TermuxBridge
        )
    }

    /// Returns `true` if this engine routes commands through the Android Termux `$PREFIX` / `RUN_COMMAND` bridge.
    #[must_use]
    pub const fn is_termux_bridge(&self) -> bool {
        matches!(self, Self::TermuxBridge)
    }
}

impl fmt::Display for TerminalEngineKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Parse error for invalid terminal engine identifiers.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown terminal engine kind: {0}")]
pub struct ParseTerminalEngineError(String);

impl FromStr for TerminalEngineKind {
    type Err = ParseTerminalEngineError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if trimmed.eq_ignore_ascii_case(STR_FLM_BOX) || trimmed.eq_ignore_ascii_case("box") {
            Ok(Self::FlmBox)
        } else if trimmed.eq_ignore_ascii_case(STR_MONTY_REPL)
            || trimmed.eq_ignore_ascii_case("monty")
            || trimmed.eq_ignore_ascii_case("python")
        {
            Ok(Self::MontyRepl)
        } else if trimmed.eq_ignore_ascii_case(STR_SANDBOXED_SHELL)
            || trimmed.eq_ignore_ascii_case("sandboxed")
            || trimmed.eq_ignore_ascii_case("bash")
            || trimmed.eq_ignore_ascii_case("sh")
        {
            Ok(Self::SandboxedShell)
        } else if trimmed.eq_ignore_ascii_case(STR_PTY_HOST)
            || trimmed.eq_ignore_ascii_case("pty")
            || trimmed.eq_ignore_ascii_case("host")
            || trimmed.eq_ignore_ascii_case("system_pty")
        {
            Ok(Self::PtyHost)
        } else if trimmed.eq_ignore_ascii_case(STR_TERMUX_BRIDGE)
            || trimmed.eq_ignore_ascii_case("termux")
            || trimmed.eq_ignore_ascii_case("termux_apt")
        {
            Ok(Self::TermuxBridge)
        } else {
            Err(ParseTerminalEngineError(s.to_owned()))
        }
    }
}

/// Compatibility alias from legacy `TerminalKind`.
pub type TerminalKind = TerminalEngineKind;
