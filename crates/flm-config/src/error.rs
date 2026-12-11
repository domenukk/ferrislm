#![forbid(unsafe_code)]
//! Strongly typed error taxonomy for configuration parsing, precedence loading, and validation.

use std::path::PathBuf;

use crate::provenance::ConfigLayer;

/// Placeholder used in [`ConfigError::RawSecretLiteralForbidden`] so raw API keys and secrets
/// never appear in formatted errors, structured logs, or serialized diagnostics.
pub const REDACTED_SECRET_LITERAL: &str = "<redacted-literal>";

/// Strongly typed error taxonomy for Flm configuration.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum ConfigError {
    /// Failed to parse TOML content.
    #[error("failed to parse TOML configuration{}: {message}", match file { Some(f) => format!(" in '{f}'"), None => String::new() })]
    TomlParse {
        /// File where the parse error occurred.
        file: Option<String>,
        /// Diagnostic message.
        message: String,
    },

    /// Failed to serialize configuration to TOML.
    #[error("failed to serialize configuration to TOML: {message}")]
    TomlSerialize {
        /// Diagnostic message.
        message: String,
    },

    /// An invalid value was supplied for a configuration key.
    #[error("invalid value '{value}' for key '{key}': expected {expected}")]
    InvalidValue {
        /// Configuration key name.
        key: String,
        /// Provided value.
        value: String,
        /// Expected description.
        expected: String,
    },

    /// Unknown or unexpected configuration key encountered.
    #[error("unrecognized configuration key '{key}' in '{file}' (deny_unknown_fields enforced)")]
    UnknownKey {
        /// File containing the unexpected key.
        file: String,
        /// Unknown key name.
        key: String,
    },

    /// Filesystem IO error during config reading or writing.
    #[error("IO error for config path '{path}': {message}")]
    Io {
        /// Target path.
        path: PathBuf,
        /// IO error message.
        message: String,
    },

    /// Secret reference failed validation or syntax format.
    #[error("malformed secret reference '{value}': {reason}")]
    MalformedSecretRef {
        /// Raw value attempted as secret ref.
        value: String,
        /// Reason for failure.
        reason: String,
    },

    /// Literal API key or secret token was provided in plaintext.
    #[error(
        "raw secret literal detected for key '{key}'; secrets must be referenced via 'keychain:...' or 'env:...'"
    )]
    RawSecretLiteralForbidden {
        /// Configuration key containing literal secret.
        key: String,
    },

    /// Allowlist path entry cannot be resolved or normalized.
    #[error("unresolvable allowlist entry '{path}': {reason}")]
    UnresolvableAllowlistEntry {
        /// Path string that failed resolution.
        path: String,
        /// Failure reason.
        reason: String,
    },

    /// Per-conversation override attempted to widen permissions rather than narrowing them.
    #[error(
        "widening permission override rejected for '{field}': cannot widen from '{from}' to '{to}' without explicit user confirmation"
    )]
    WideningOverrideForbidden {
        /// Field attempted to widen.
        field: String,
        /// Base level.
        from: String,
        /// Attempted widened level.
        to: String,
    },

    /// Required backend model was not configured or found.
    #[error("missing required model '{model}' for backend '{backend}'")]
    MissingRequiredModel {
        /// Backend identifier.
        backend: String,
        /// Model identifier.
        model: String,
    },

    /// Legacy config path was found, and the user needs to move it.
    #[error(
        "Legacy configuration found at {old_path}. Please run `{mv_command}` to migrate to {new_path}."
    )]
    LegacyPathFound {
        /// Old path
        old_path: String,
        /// New path
        new_path: String,
        /// The exact mv command to run
        mv_command: String,
    },

    /// A write was requested for a layer the active store does not accept writes for.
    #[error("configuration layer {layer} is read-only in the active config store")]
    ReadOnlyLayer {
        /// Layer that was targeted.
        layer: ConfigLayer,
    },

    /// An `[ext]` key violates the key grammar.
    #[error("invalid [ext] key '{key}': {reason}")]
    ExtInvalidKey {
        /// Offending key.
        key: String,
        /// Grammar rule that was violated.
        reason: String,
    },
    /// An `[ext]` key would shadow a first-class configuration section.
    #[error(
        "[ext] key '{key}' shadows first-class section '{section}'; use the typed setting instead"
    )]
    ExtShadowsSection {
        /// Offending key.
        key: String,
        /// Shadowed section name.
        section: String,
    },
    /// An `[ext]` value has an unsupported shape or exceeds the size limit.
    #[error("invalid [ext] value for '{key}': {reason}")]
    ExtInvalidValue {
        /// Offending key.
        key: String,
        /// Reason.
        reason: String,
    },
    /// The `[ext]` table holds more entries than allowed.
    #[error("[ext] table holds {actual} entries, limit is {limit}")]
    ExtLimitExceeded {
        /// Maximum allowed entries.
        limit: usize,
        /// Entries present or attempted.
        actual: usize,
    },
    /// A typed `[ext]` read found a value of another shape.
    #[error("[ext] key '{key}' holds a {actual} but {expected} was requested")]
    ExtTypeMismatch {
        /// Key read.
        key: String,
        /// Requested shape.
        expected: String,
        /// Stored shape.
        actual: String,
    },
    /// A patch addressed an MCP server id that is not declared under `[mcp.servers]`.
    #[error("unknown MCP server '{server_id}'; declare it under [mcp.servers] first")]
    UnknownMcpServer {
        /// Requested server id.
        server_id: String,
    },
    /// Legacy environment variable is set.
    #[error(
        "Legacy environment variable {legacy_var} is set. Please use {replacement_var} instead."
    )]
    LegacyEnvVarSet {
        /// The legacy var
        legacy_var: String,
        /// The replacement var
        replacement_var: String,
    },
    /// A configured `[memory]` budget field exceeds the measured device capacity.
    #[error(
        "memory budget for '{field}' ({requested} bytes) exceeds measured device capacity ({available} bytes)"
    )]
    MemoryBudgetExceedsDevice {
        /// Configuration field name.
        field: String,
        /// Requested byte capacity.
        requested: u64,
        /// Available device capacity in bytes.
        available: u64,
    },
}
