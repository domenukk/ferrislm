//! Subprocess OS kernel containment sandbox (`L71.C.2`, `L164.A.2`).
//!
//! Enforces OS kernel-level containment on native subprocesses:
//! - Linux: Landlock LSM. The ruleset (filesystem rules, plus TCP bind/connect restriction on
//!   Landlock ABI ≥ 4) is built entirely in the **parent** by [`ProcessSandboxConfig::prepare`];
//!   the forked child only issues `prctl(PR_SET_NO_NEW_PRIVS)` and `landlock_restrict_self`
//!   via [`KernelContainment::apply_in_child`] — raw syscalls, no allocation, no logging, no locks.
//! - macOS: Seatbelt (`sandbox_init`) with the SBPL profile pre-encoded in the parent.
//!
//! Containment is **fail-closed** by default ([`SandboxPolicy::FailClosed`]): when the kernel
//! cannot confine the child, the spawn is refused with a typed [`SandboxSetupError`]. Only an
//! explicit [`SandboxPolicy::WarnUnconfined`] runs unconfined, and then a [`ContainmentWarning`]
//! is surfaced on the tool result.
//!
//! Subprocesses may write only within the configured `workspace_root` and the ephemeral turn
//! temporary directory. System paths stay read/execute-only (with `/dev/null` writable).

use std::{
    fmt,
    num::NonZeroU16,
    path::{Path, PathBuf},
};

use flm_vcs::WorkspaceContainmentSandbox;
use serde::{Deserialize, Serialize};

use crate::config::SessionExecutionMode;

/// Domain-allowlisted loopback HTTP/CONNECT egress proxy for contained subprocesses.
#[cfg(not(target_arch = "wasm32"))]
pub mod egress_proxy;
#[cfg(not(target_arch = "wasm32"))]
pub use egress_proxy::{
    DEFAULT_EGRESS_ALLOWED_PORTS, DEFAULT_EGRESS_HTTP_PORT, DEFAULT_EGRESS_HTTPS_PORT,
    DEFAULT_HEADER_READ_TIMEOUT, DEFAULT_NO_PROXY_VALUE, DEFAULT_UPSTREAM_CONNECT_TIMEOUT,
    ENV_ALL_PROXY, ENV_HTTP_PROXY, ENV_HTTP_PROXY_LOWER, ENV_HTTPS_PROXY, ENV_HTTPS_PROXY_LOWER,
    ENV_NO_PROXY, MAX_PROXY_REQUEST_HEAD_BYTES, SandboxEgressError, SandboxEgressMetrics,
    SandboxEgressPolicy, SandboxEgressProxyHandle, domain_matches_pattern,
};

/// Workspace id passed to [`WorkspaceContainmentSandbox::new`] for root-only configurations.
const DEFAULT_CONTAINMENT_WORKSPACE_ID: &str = "default";

/// What to do when kernel containment cannot be established on this host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SandboxPolicy {
    /// Refuse to spawn the subprocess (default on Linux/macOS).
    #[cfg_attr(any(target_os = "linux", target_os = "macos"), default)]
    FailClosed,
    /// Spawn unconfined and surface a [`ContainmentWarning::Unconfined`] on the result (default on unsupported platforms).
    #[cfg_attr(not(any(target_os = "linux", target_os = "macos")), default)]
    WarnUnconfined,
}

/// Network restriction applied to contained subprocesses when the kernel supports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NetworkContainment {
    /// No network restriction.
    #[default]
    Unrestricted,
    /// Deny all TCP `bind` and `connect` (Landlock ABI ≥ 4; Seatbelt `network*` on macOS).
    DenyTcp,
    /// Deny all TCP `bind` and `connect` except outbound TCP `connect` to the parent-owned
    /// loopback egress proxy on `proxy_port` (Landlock ABI ≥ 4 `LANDLOCK_RULE_NET_PORT`;
    /// Seatbelt loopback proxy allow rule on macOS).
    DenyTcpExceptProxy {
        /// Bound non-zero loopback TCP port of [`SandboxEgressProxyHandle`].
        proxy_port: NonZeroU16,
    },
}

impl NetworkContainment {
    /// Network restriction implied by a session execution mode: read-only and anonymous
    /// sessions get no TCP access; standard and YOLO sessions keep network access.
    #[must_use]
    pub const fn for_execution_mode(mode: SessionExecutionMode) -> Self {
        match mode {
            SessionExecutionMode::PlanReadOnly | SessionExecutionMode::Anonymous => Self::DenyTcp,
            SessionExecutionMode::Standard | SessionExecutionMode::Yolo => Self::Unrestricted,
        }
    }

    /// Returns the loopback egress proxy TCP port permitted through TCP containment, if any.
    #[must_use]
    pub const fn egress_proxy_port(self) -> Option<NonZeroU16> {
        match self {
            Self::Unrestricted | Self::DenyTcp => None,
            Self::DenyTcpExceptProxy { proxy_port } => Some(proxy_port),
        }
    }
}

/// Why kernel containment is unavailable on this host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContainmentUnavailable {
    /// The kernel rejected the Landlock ABI probe (not compiled in, or disabled at boot).
    LandlockUnsupported {
        /// OS error reported by the `landlock_create_ruleset` version probe.
        detail: String,
    },
    /// No kernel containment backend exists for this target OS.
    UnsupportedPlatform,
}

impl fmt::Display for ContainmentUnavailable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LandlockUnsupported { detail } => {
                write!(f, "Landlock LSM is unavailable on this kernel ({detail})")
            }
            Self::UnsupportedPlatform => {
                f.write_str("no kernel containment backend exists for this platform")
            }
        }
    }
}

/// Typed failure to establish kernel containment.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SandboxSetupError {
    /// Kernel containment is unavailable and the policy is [`SandboxPolicy::FailClosed`].
    #[error("kernel containment unavailable: {0}")]
    Unavailable(ContainmentUnavailable),
    /// A directory the sandbox must grant (turn temp dir) could not be created.
    #[error("failed to prepare sandbox directory '{path}': {detail}")]
    Directory {
        /// Directory path.
        path: PathBuf,
        /// OS error description.
        detail: String,
    },
    /// A required rule path could not be opened.
    #[error("failed to open sandbox rule path '{path}': {detail}")]
    RulePath {
        /// Rule path.
        path: PathBuf,
        /// OS error description.
        detail: String,
    },
    /// The kernel rejected a ruleset operation.
    #[error("kernel rejected sandbox ruleset during {step}: {detail}")]
    Kernel {
        /// Failing syscall.
        step: &'static str,
        /// OS error description.
        detail: String,
    },
    /// The Seatbelt profile could not be encoded as a C string.
    #[error("invalid seatbelt profile: {detail}")]
    InvalidProfile {
        /// Encoding error description.
        detail: String,
    },
}

/// Containment degradation surfaced on the shell tool result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ContainmentWarning {
    /// The subprocess ran without kernel filesystem containment ([`SandboxPolicy::WarnUnconfined`]).
    Unconfined {
        /// Why containment was unavailable.
        reason: String,
    },
    /// Filesystem containment is active, but the kernel cannot restrict TCP (Landlock ABI < 4).
    NetworkUnrestricted {
        /// Landlock ABI version reported by the kernel.
        landlock_abi: i64,
    },
}

/// Kernel containment fully prepared in the parent, ready to be applied in the forked child.
#[derive(Debug)]
pub struct KernelContainment {
    #[cfg(target_os = "linux")]
    ruleset: std::os::fd::OwnedFd,
    #[cfg(target_os = "macos")]
    profile: std::ffi::CString,
}

impl KernelContainment {
    /// Restricts the calling process. Must run in the forked child (`pre_exec`).
    ///
    /// Async-signal-safe: issues raw syscalls only — no heap allocation, no logging, no locks.
    ///
    /// # Errors
    /// Returns the raw OS error if the kernel rejects self-restriction.
    pub fn apply_in_child(&self) -> std::io::Result<()> {
        #[cfg(target_os = "linux")]
        {
            linux::restrict_self(&self.ruleset)
        }
        #[cfg(target_os = "macos")]
        {
            macos::apply_profile(&self.profile)
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            Err(std::io::Error::from(std::io::ErrorKind::Unsupported))
        }
    }
}

/// Outcome of [`ProcessSandboxConfig::prepare`].
#[derive(Debug)]
pub enum PreparedContainment {
    /// Kernel containment will be applied in the child.
    Enforced {
        /// Prepared kernel state.
        kernel: KernelContainment,
        /// Partial degradation (e.g. network restriction unsupported), if any.
        warning: Option<ContainmentWarning>,
    },
    /// The child runs unconfined under [`SandboxPolicy::WarnUnconfined`].
    Unconfined {
        /// Surfaced reason.
        warning: ContainmentWarning,
    },
}

impl PreparedContainment {
    /// Splits into the kernel state to install and the warning to surface.
    #[must_use]
    pub fn into_parts(self) -> (Option<KernelContainment>, Option<ContainmentWarning>) {
        match self {
            Self::Enforced { kernel, warning } => (Some(kernel), warning),
            Self::Unconfined { warning } => (None, Some(warning)),
        }
    }

    /// Applies `policy` to an unavailable kernel backend: [`SandboxPolicy::FailClosed`] refuses,
    /// [`SandboxPolicy::WarnUnconfined`] degrades to [`Self::Unconfined`] with a logged warning.
    ///
    /// # Errors
    /// Returns [`SandboxSetupError::Unavailable`] under [`SandboxPolicy::FailClosed`].
    pub fn from_unavailable(
        policy: SandboxPolicy,
        reason: ContainmentUnavailable,
    ) -> Result<Self, SandboxSetupError> {
        match policy {
            SandboxPolicy::FailClosed => Err(SandboxSetupError::Unavailable(reason)),
            SandboxPolicy::WarnUnconfined => {
                tracing::warn!(%reason, "kernel containment unavailable; running subprocess unconfined by policy");
                Ok(Self::Unconfined {
                    warning: ContainmentWarning::Unconfined {
                        reason: reason.to_string(),
                    },
                })
            }
        }
    }
}

/// Configuration for subprocess OS kernel containment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessSandboxConfig {
    workspace_root: PathBuf,
    turn_tmp_dir: Option<PathBuf>,
    seatbelt_profile: String,
    network: NetworkContainment,
}

impl ProcessSandboxConfig {
    /// Creates a new `ProcessSandboxConfig` from a [`WorkspaceContainmentSandbox`].
    ///
    /// The turn temporary directory is created by [`Self::prepare`], which reports failures.
    #[must_use]
    pub fn from_containment_sandbox(sandbox: &WorkspaceContainmentSandbox) -> Self {
        Self {
            workspace_root: PathBuf::from(sandbox.workspace_root()),
            turn_tmp_dir: Some(PathBuf::from(sandbox.ephemeral_turn_tmp_dir())),
            seatbelt_profile: sandbox.generate_seatbelt_profile(),
            network: NetworkContainment::default(),
        }
    }

    /// Creates a new `ProcessSandboxConfig` from a workspace root directory.
    #[must_use]
    pub fn from_workspace_root(workspace_root: impl AsRef<Path>) -> Self {
        let root = workspace_root.as_ref();
        let sandbox = WorkspaceContainmentSandbox::new(
            &root.to_string_lossy(),
            DEFAULT_CONTAINMENT_WORKSPACE_ID,
        );
        Self::from_containment_sandbox(&sandbox)
    }

    /// Sets the network restriction applied when the kernel supports it.
    #[must_use]
    pub const fn with_network(mut self, network: NetworkContainment) -> Self {
        self.network = network;
        self
    }

    /// Restricts TCP to outbound connections strictly to the parent-owned loopback egress proxy
    /// listening on `proxy_port`.
    #[must_use]
    pub const fn with_egress_proxy_port(mut self, proxy_port: NonZeroU16) -> Self {
        self.network = NetworkContainment::DenyTcpExceptProxy { proxy_port };
        self
    }

    /// Ensures the ephemeral turn temporary directory exists on disk before Landlock opens it.
    ///
    /// # Errors
    /// Returns [`SandboxSetupError::Directory`] if directory creation fails.
    pub fn prepare_turn_tmp_dir(&self) -> Result<(), SandboxSetupError> {
        if let Some(turn_tmp) = &self.turn_tmp_dir {
            std::fs::create_dir_all(turn_tmp).map_err(|err| SandboxSetupError::Directory {
                path: turn_tmp.clone(),
                detail: err.to_string(),
            })?;
        }
        Ok(())
    }

    /// Returns the workspace root path governed by this sandbox configuration.
    #[must_use]
    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    /// Returns the ephemeral turn temporary directory, if configured.
    #[must_use]
    pub fn turn_tmp_dir(&self) -> Option<&Path> {
        self.turn_tmp_dir.as_deref()
    }

    /// Returns the generated macOS Seatbelt SBPL profile string.
    #[must_use]
    pub fn seatbelt_profile(&self) -> &str {
        &self.seatbelt_profile
    }

    /// Returns the configured network restriction.
    #[must_use]
    pub const fn network(&self) -> NetworkContainment {
        self.network
    }

    /// Returns the loopback egress proxy TCP port permitted through TCP containment, if any.
    #[must_use]
    pub const fn egress_proxy_port(&self) -> Option<NonZeroU16> {
        self.network.egress_proxy_port()
    }

    /// Builds all kernel containment state in the parent process.
    ///
    /// # Errors
    /// Returns [`SandboxSetupError`] if a required directory, rule path, or kernel operation
    /// fails, or if containment is unavailable under [`SandboxPolicy::FailClosed`].
    pub fn prepare(&self, policy: SandboxPolicy) -> Result<PreparedContainment, SandboxSetupError> {
        self.prepare_turn_tmp_dir()?;
        match self.build_kernel_containment() {
            Err(SandboxSetupError::Unavailable(reason)) => {
                PreparedContainment::from_unavailable(policy, reason)
            }
            other => other,
        }
    }

    #[cfg(target_os = "linux")]
    fn build_kernel_containment(&self) -> Result<PreparedContainment, SandboxSetupError> {
        linux::build(self)
    }

    #[cfg(target_os = "macos")]
    fn build_kernel_containment(&self) -> Result<PreparedContainment, SandboxSetupError> {
        macos::build(self)
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    fn build_kernel_containment(&self) -> Result<PreparedContainment, SandboxSetupError> {
        if self.workspace_root.as_os_str().is_empty() {
            return Err(SandboxSetupError::Directory {
                path: self.workspace_root.clone(),
                detail: "workspace root must not be empty".to_owned(),
            });
        }
        Err(SandboxSetupError::Unavailable(
            ContainmentUnavailable::UnsupportedPlatform,
        ))
    }
}

#[cfg(target_os = "linux")]
mod linux;

#[cfg(target_os = "macos")]
mod macos {
    use std::{
        ffi::{CStr, CString},
        io,
    };

    use super::{
        KernelContainment, NetworkContainment, PreparedContainment, ProcessSandboxConfig,
        SandboxSetupError,
    };

    /// SBPL rule denying all network operations (later rules override `(allow default)`).
    const SEATBELT_DENY_NETWORK_RULE: &str = "(deny network*)\n";
    /// SBPL rule prefix allowing outbound TCP strictly to the loopback egress proxy port.
    const SEATBELT_ALLOW_LOOPBACK_PROXY_PREFIX: &str =
        "(allow network-outbound (remote tcp \"localhost:";
    /// SBPL rule suffix closing the loopback egress proxy rule.
    const SEATBELT_ALLOW_LOOPBACK_PROXY_SUFFIX: &str = "\"))\n";
    /// `sandbox_init` flags: the profile argument is an SBPL string.
    const SANDBOX_INIT_PROFILE_STRING: u64 = 0;
    /// `sandbox_init` success return value.
    const SANDBOX_INIT_OK: libc::c_int = 0;

    unsafe extern "C" {
        fn sandbox_init(
            profile: *const libc::c_char,
            flags: u64,
            errorbuf: *mut *mut libc::c_char,
        ) -> libc::c_int;
        fn sandbox_free_error(errorbuf: *mut libc::c_char);
    }

    pub(super) fn build(
        config: &ProcessSandboxConfig,
    ) -> Result<PreparedContainment, SandboxSetupError> {
        let mut profile = config.seatbelt_profile.clone();
        match config.network {
            NetworkContainment::Unrestricted => {}
            NetworkContainment::DenyTcp => {
                profile.push_str(SEATBELT_DENY_NETWORK_RULE);
            }
            NetworkContainment::DenyTcpExceptProxy { proxy_port } => {
                profile.push_str(SEATBELT_DENY_NETWORK_RULE);
                profile.push_str(SEATBELT_ALLOW_LOOPBACK_PROXY_PREFIX);
                profile.push_str(&proxy_port.get().to_string());
                profile.push_str(SEATBELT_ALLOW_LOOPBACK_PROXY_SUFFIX);
            }
        }
        let profile = CString::new(profile).map_err(|err| SandboxSetupError::InvalidProfile {
            detail: err.to_string(),
        })?;
        Ok(PreparedContainment::Enforced {
            kernel: KernelContainment { profile },
            warning: None,
        })
    }

    /// Child-side Seatbelt activation: no allocation on the error path.
    pub(super) fn apply_profile(profile: &CStr) -> io::Result<()> {
        let mut err_ptr: *mut libc::c_char = std::ptr::null_mut();
        // SAFETY: `profile` is a valid NUL-terminated C string owned by the parent's closure and
        // `err_ptr` is a valid out-pointer for the duration of the call.
        let ret = unsafe {
            sandbox_init(
                profile.as_ptr(),
                SANDBOX_INIT_PROFILE_STRING,
                &raw mut err_ptr,
            )
        };
        if ret == SANDBOX_INIT_OK {
            return Ok(());
        }
        if !err_ptr.is_null() {
            // SAFETY: `err_ptr` was allocated by `sandbox_init` and is freed exactly once.
            unsafe { sandbox_free_error(err_ptr) };
        }
        Err(io::Error::from(io::ErrorKind::PermissionDenied))
    }
}
