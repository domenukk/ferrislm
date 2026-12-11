#![forbid(unsafe_code)]
//! VCS and SSH transport mode configuration structures (`GitSshTransportMode`).

use serde::{Deserialize, Serialize};

/// Configured Git / Jujutsu transport mechanism for remote repository operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GitSshTransportMode {
    /// Automatically selects the optimal transport for the current runtime platform.
    #[default]
    AutoPlatformDefault,
    /// 100% in-process pure-Rust `SSHv2` (`curve25519-sha256` + `aes128-gcm@openssh.com` +
    /// `ssh-ed25519` in-RAM signing) + `git-upload-pack` + `PACKv2` unpacker.
    InProcessPureRustSsh,
    /// Desktop-only out-of-sandbox host `git` / `ssh` broker supporting `SSH_AUTH_SOCK`.
    SystemSshBroker,
    /// Pure-Rust / Web-compatible Smart-HTTPS (`info/refs?service=git-upload-pack` + `git-upload-pack`).
    HttpsSmartGitFallback,
}

/// Serializable metadata descriptor for a [`GitSshTransportMode`] variant exposed over RPC/FFI/CLI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitSshTransportModeDescriptor {
    /// Canonical wire name (`auto_platform_default`, `in_process_pure_rust_ssh`, etc.).
    pub wire_name: String,
    /// Human-readable display label.
    pub display_label: String,
    /// Detailed description subtitle.
    pub subtitle: String,
}

impl GitSshTransportMode {
    /// Closed set of all [`GitSshTransportMode`] variants in canonical UI/CLI display order.
    pub const ALL: [Self; 4] = [
        Self::AutoPlatformDefault,
        Self::InProcessPureRustSsh,
        Self::SystemSshBroker,
        Self::HttpsSmartGitFallback,
    ];

    /// All canonical wire names in declaration order (`[&'static str; 4]`).
    pub const ALL_NAMES: [&'static str; 4] = [
        Self::WIRE_AUTO_PLATFORM_DEFAULT,
        Self::WIRE_IN_PROCESS_PURE_RUST_SSH,
        Self::WIRE_SYSTEM_SSH_BROKER,
        Self::WIRE_HTTPS_SMART_GIT_FALLBACK,
    ];

    /// Closed set of canonical wire names for [`Self`].
    pub const ALL_WIRE_NAMES: &[&str] = &Self::ALL_NAMES;

    /// Canonical wire name for [`Self::AutoPlatformDefault`].
    pub const WIRE_AUTO_PLATFORM_DEFAULT: &str = "auto_platform_default";
    /// Canonical wire name for [`Self::InProcessPureRustSsh`].
    pub const WIRE_IN_PROCESS_PURE_RUST_SSH: &str = "in_process_pure_rust_ssh";
    /// Canonical wire name for [`Self::SystemSshBroker`].
    pub const WIRE_SYSTEM_SSH_BROKER: &str = "system_ssh_broker";
    /// Canonical wire name for [`Self::HttpsSmartGitFallback`].
    pub const WIRE_HTTPS_SMART_GIT_FALLBACK: &str = "https_smart_git_fallback";

    /// Returns the canonical `snake_case` wire string for [`Self`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AutoPlatformDefault => Self::WIRE_AUTO_PLATFORM_DEFAULT,
            Self::InProcessPureRustSsh => Self::WIRE_IN_PROCESS_PURE_RUST_SSH,
            Self::SystemSshBroker => Self::WIRE_SYSTEM_SSH_BROKER,
            Self::HttpsSmartGitFallback => Self::WIRE_HTTPS_SMART_GIT_FALLBACK,
        }
    }

    /// Returns `true` if the host platform supports out-of-sandbox external `ssh` subprocess execution.
    ///
    /// Mobile (iOS, Android) and Web (Wasm) sandboxes strictly forbid subprocess execution
    /// or `SSH_AUTH_SOCK` IPC.
    #[must_use]
    pub const fn is_system_ssh_supported_on_platform() -> bool {
        cfg!(any(
            target_os = "linux",
            target_os = "macos",
            target_os = "windows"
        )) && !cfg!(any(
            target_os = "android",
            target_os = "ios",
            target_family = "wasm"
        ))
    }

    /// Resolves [`Self::AutoPlatformDefault`] into a concrete operational transport mode.
    #[must_use]
    pub const fn resolve_for_current_platform(self, has_private_key: bool) -> Self {
        match self {
            Self::AutoPlatformDefault => {
                if has_private_key {
                    Self::InProcessPureRustSsh
                } else if Self::is_system_ssh_supported_on_platform() {
                    Self::SystemSshBroker
                } else {
                    Self::HttpsSmartGitFallback
                }
            }
            concrete => concrete,
        }
    }

    /// Resolves the effective transport mode for an explicit `(is_mobile, is_web)` pair.
    #[must_use]
    pub const fn resolve_for_platform(self, is_mobile: bool, is_web: bool) -> Self {
        if is_web {
            return Self::HttpsSmartGitFallback;
        }
        if is_mobile {
            return match self {
                Self::HttpsSmartGitFallback => Self::HttpsSmartGitFallback,
                Self::AutoPlatformDefault | Self::InProcessPureRustSsh | Self::SystemSshBroker => {
                    Self::InProcessPureRustSsh
                }
            };
        }
        match self {
            Self::AutoPlatformDefault => Self::InProcessPureRustSsh,
            other => other,
        }
    }

    /// Resolves the effective transport mode for an explicit `(is_mobile, is_web, has_in_app_private_key)` tuple.
    #[must_use]
    pub const fn resolve_for_platform_with_key(
        self,
        is_mobile: bool,
        is_web: bool,
        has_in_app_private_key: bool,
    ) -> Self {
        if is_web {
            return Self::HttpsSmartGitFallback;
        }
        if is_mobile {
            return match self {
                Self::HttpsSmartGitFallback => Self::HttpsSmartGitFallback,
                Self::AutoPlatformDefault | Self::InProcessPureRustSsh | Self::SystemSshBroker => {
                    Self::InProcessPureRustSsh
                }
            };
        }
        match self {
            Self::AutoPlatformDefault => {
                if has_in_app_private_key {
                    Self::InProcessPureRustSsh
                } else {
                    Self::SystemSshBroker
                }
            }
            other => other,
        }
    }

    /// Human-readable label for CLI and UI status displays.
    #[must_use]
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::AutoPlatformDefault => "Auto (Platform Default)",
            Self::InProcessPureRustSsh => "In-Sandbox Pure-Rust SSHv2 + PACKv2",
            Self::SystemSshBroker => "Out-of-Sandbox System ssh / SSH_AUTH_SOCK (Desktop Only)",
            Self::HttpsSmartGitFallback => "Smart-HTTPS / Web Clone (https:// + PACKv2)",
        }
    }

    /// Detailed subtitle describing the transport mode for CLI and UI settings panels.
    #[must_use]
    pub const fn subtitle(self) -> &'static str {
        match self {
            Self::AutoPlatformDefault => {
                "Mobile -> In-Sandbox Pure-Rust SSHv2 | Web -> Smart-HTTPS | Desktop -> Pure-Rust SSHv2 + SSH_AUTH_SOCK"
            }
            Self::InProcessPureRustSsh => {
                "100% in-process Rust SSHv2 (curve25519-sha256 + aes128-gcm + Ed25519 in RAM). Zero subprocesses."
            }
            Self::SystemSshBroker => {
                "Uses host ssh / git binary and SSH_AUTH_SOCK hardware agents (YubiKey / 1Password / ProxyJump)."
            }
            Self::HttpsSmartGitFallback => {
                "Clones via HTTPS git-upload-pack PACKv2 (and rewrites git@host:owner/repo.git -> https:// on Web)."
            }
        }
    }

    /// Returns the canonical descriptor list for all [`Self`] variants.
    #[must_use]
    pub fn descriptors() -> Vec<GitSshTransportModeDescriptor> {
        Self::ALL
            .into_iter()
            .map(|mode| GitSshTransportModeDescriptor {
                wire_name: mode.as_str().to_owned(),
                display_label: mode.display_label().to_owned(),
                subtitle: mode.subtitle().to_owned(),
            })
            .collect()
    }
}

impl std::str::FromStr for GitSshTransportMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        match trimmed {
            Self::WIRE_AUTO_PLATFORM_DEFAULT => Ok(Self::AutoPlatformDefault),
            Self::WIRE_IN_PROCESS_PURE_RUST_SSH => Ok(Self::InProcessPureRustSsh),
            Self::WIRE_SYSTEM_SSH_BROKER => Ok(Self::SystemSshBroker),
            Self::WIRE_HTTPS_SMART_GIT_FALLBACK => Ok(Self::HttpsSmartGitFallback),
            other => Err(format!(
                "Invalid GitSshTransportMode: '{other}'. Expected one of: auto_platform_default, in_process_pure_rust_ssh, system_ssh_broker, https_smart_git_fallback"
            )),
        }
    }
}

impl std::fmt::Display for GitSshTransportMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_git_ssh_transport_mode_from_str_and_display_roundtrip() -> Result<(), String> {
        for &wire in GitSshTransportMode::ALL_WIRE_NAMES {
            let mode: GitSshTransportMode = wire.parse()?;
            assert_eq!(mode.as_str(), wire);
            assert_eq!(mode.to_string(), wire);
        }
        assert_eq!(
            "  in_process_pure_rust_ssh  ".parse::<GitSshTransportMode>()?,
            GitSshTransportMode::InProcessPureRustSsh
        );
        assert!(matches!(
            "invalid_mode".parse::<GitSshTransportMode>(),
            Err(_err)
        ));
        assert_eq!(
            GitSshTransportMode::AutoPlatformDefault.resolve_for_current_platform(true),
            GitSshTransportMode::InProcessPureRustSsh
        );
        Ok(())
    }
}
