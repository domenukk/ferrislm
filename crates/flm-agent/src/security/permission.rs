//! Permission classifications and security boundaries for agent tools.
//!
//! Tools declare a permission level indicating their potential impact on local
//! resources, external networks, or host safety. The security policy evaluates
//! this classification to decide whether invocation can proceed automatically,
//! must prompt the user, or is denied outright.

use std::fmt;

use serde::{Deserialize, Serialize};

/// String representation for [`Permission::Pure`].
pub const PERM_PURE_STR: &str = "pure";

/// String representation for [`Permission::ReadLocal`].
pub const PERM_READ_LOCAL_STR: &str = "read_local";

/// String representation for [`Permission::WriteLocal`].
pub const PERM_WRITE_LOCAL_STR: &str = "write_local";

/// String representation for [`Permission::Network`].
pub const PERM_NETWORK_STR: &str = "network";

/// String representation for [`Permission::Dangerous`].
pub const PERM_DANGEROUS_STR: &str = "dangerous";

/// String representation for [`Permission::ConfigWrite`].
pub const PERM_CONFIG_WRITE_STR: &str = "config_write";

/// Permission classification for agent tools.
///
/// Each permission class represents an increasing scope of capability and risk:
/// - [`Permission::Pure`]: No I/O, no side effects, deterministic given inputs.
/// - [`Permission::ReadLocal`]: Read-only access to local sandboxed or app-owned storage.
/// - [`Permission::WriteLocal`]: Mutating access to local sandboxed or app-owned storage.
/// - [`Permission::Network`]: Network egress and remote communications.
/// - [`Permission::Dangerous`]: Arbitrary subprocess execution or privileged system modifications.
/// - [`Permission::ConfigWrite`]: Mutating agent or system configuration (`agent.toml`).
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Permission {
    /// Pure computation with no I/O, no side effects, and deterministic execution.
    Pure,
    /// Reads app-owned or local sandboxed data.
    #[serde(alias = "fs_read")]
    ReadLocal,
    /// Mutates app-owned or local sandboxed data.
    #[serde(alias = "fs_write")]
    WriteLocal,
    /// Network egress and remote API communication.
    #[serde(alias = "web_fetch", alias = "wget")]
    Network,
    /// Privileged system execution or arbitrary subprocess execution.
    #[serde(alias = "shell")]
    Dangerous,
    /// Mutating agent or system configuration (`agent.toml`).
    ConfigWrite,
}

/// Default read/network capability set granted to child subagents when compatible with parent policy.
pub const DEFAULT_SUBAGENT_PERMISSIONS: [Permission; 3] =
    [Permission::Pure, Permission::ReadLocal, Permission::Network];

/// All standard permission variants in order of increasing risk.
pub const ALL_PERMISSIONS: [Permission; 6] = [
    Permission::Pure,
    Permission::ReadLocal,
    Permission::WriteLocal,
    Permission::Network,
    Permission::Dangerous,
    Permission::ConfigWrite,
];

impl Permission {
    /// Domain alias for [`Permission::Dangerous`] used by interactive terminal execution tools (`L92.C.1`).
    pub const SHELL_EXEC: Self = Self::Dangerous;

    /// Returns the static string representation of this permission.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pure => PERM_PURE_STR,
            Self::ReadLocal => PERM_READ_LOCAL_STR,
            Self::WriteLocal => PERM_WRITE_LOCAL_STR,
            Self::Network => PERM_NETWORK_STR,
            Self::Dangerous => PERM_DANGEROUS_STR,
            Self::ConfigWrite => PERM_CONFIG_WRITE_STR,
        }
    }

    /// Returns `true` if this permission is [`Permission::Dangerous`].
    #[must_use]
    pub const fn is_dangerous(self) -> bool {
        matches!(self, Self::Dangerous)
    }

    /// Returns `true` if this permission is [`Permission::Pure`].
    #[must_use]
    pub const fn is_pure(self) -> bool {
        matches!(self, Self::Pure)
    }

    /// Returns `true` if this permission involves network communication.
    #[must_use]
    pub const fn is_network(self) -> bool {
        matches!(self, Self::Network)
    }

    /// Maps this [`Permission`] classification to [`llm_tool::ToolEffect`].
    #[must_use]
    pub const fn to_tool_effect(self) -> llm_tool::ToolEffect {
        match self {
            Self::Pure | Self::ReadLocal => llm_tool::ToolEffect::ReadOnly,
            Self::WriteLocal | Self::ConfigWrite | Self::Network => llm_tool::ToolEffect::Mutating,
            Self::Dangerous => llm_tool::ToolEffect::Destructive,
        }
    }

    /// Maps this [`Permission`] classification to [`llm_tool::ToolProvenance`].
    #[must_use]
    pub const fn to_tool_provenance(self) -> llm_tool::ToolProvenance {
        match self {
            Self::Pure => llm_tool::ToolProvenance::Trusted,
            Self::ReadLocal | Self::WriteLocal | Self::Dangerous | Self::ConfigWrite => {
                llm_tool::ToolProvenance::WorkspaceLocal
            }
            Self::Network => llm_tool::ToolProvenance::UntrustedNetwork,
        }
    }

    /// Maps this [`Permission`] classification to [`llm_tool::OutputSanitization`].
    #[must_use]
    pub const fn to_output_sanitization(self) -> llm_tool::OutputSanitization {
        match self {
            Self::Pure => llm_tool::OutputSanitization::None,
            Self::ReadLocal | Self::WriteLocal | Self::ConfigWrite | Self::Dangerous => {
                llm_tool::OutputSanitization::SanitizeTokens
            }
            Self::Network => llm_tool::OutputSanitization::Quarantine,
        }
    }

    /// Returns `true` if this permission involves local file or storage access.
    #[must_use]
    pub const fn is_local_io(self) -> bool {
        matches!(self, Self::ReadLocal | Self::WriteLocal)
    }

    /// Returns `true` if this permission mutates configuration.
    #[must_use]
    pub const fn is_config_write(self) -> bool {
        matches!(self, Self::ConfigWrite)
    }
}

impl fmt::Display for Permission {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Permission {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            PERM_PURE_STR => Ok(Self::Pure),
            PERM_READ_LOCAL_STR | "fs_read" => Ok(Self::ReadLocal),
            PERM_WRITE_LOCAL_STR | "fs_write" => Ok(Self::WriteLocal),
            PERM_NETWORK_STR | "web_fetch" | "wget" => Ok(Self::Network),
            PERM_DANGEROUS_STR | "shell" | "shell_exec" => Ok(Self::Dangerous),
            PERM_CONFIG_WRITE_STR => Ok(Self::ConfigWrite),
            other => Err(format!("unknown permission class: '{other}'")),
        }
    }
}
