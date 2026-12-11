//! Strongly-typed JSON RPC request and response contracts shared by native FFI
//! (`flm-ffi`) and browser WASM (`flm-web`) for `SshKeyVault` and `JjWorkspaceEngine`.

use std::collections::BTreeMap;

use agent_vcs_core::GitSshTransportModeDescriptor;
use serde::{Deserialize, Serialize};

use crate::{
    DEFAULT_GITHUB_HOST, DEFAULT_SSH_PORT, GitSshTransportMode, PEM_EC_PRIVATE_KEY_HEADER,
    PEM_OPENSSH_PRIVATE_KEY_HEADER, PEM_PKCS8_PRIVATE_KEY_HEADER, PEM_RSA_PRIVATE_KEY_HEADER,
    SSH_HOST_WILDCARD, SshKeyAlgorithm, SshKeyAlgorithmDescriptor, SshKeyMetadata,
    SshOrHttpsGitRemoteSpec,
};

/// Canonical security banner title displayed in the SSH Key Vault UI.
pub const SSH_VAULT_SECURITY_BANNER_TITLE: &str =
    "Write-Only SSH Key Vault (Shared Rust flm-vcs + flm-box Engine)";

/// Canonical security banner description displayed in the SSH Key Vault UI.
pub const SSH_VAULT_SECURITY_BANNER_DESCRIPTION: &str = "All Ed25519 cryptography, OpenSSH wire parsing, SSHv2 handshakes, and PACKv2 unpacking execute in Rust (crates/flm-vcs & crates/flm-box) shared across the CLI, headless agent, and app.";

fn default_allowed_hosts() -> Vec<String> {
    vec![DEFAULT_GITHUB_HOST.to_owned()]
}

fn default_key_label() -> String {
    "ferrisLM App Key".to_owned()
}

fn default_mode_wire_str() -> String {
    "auto_platform_default".to_owned()
}

fn default_head_change_id() -> String {
    "kkkkkkkk".to_owned()
}

fn default_head_commit_id() -> String {
    "00000000".to_owned()
}

/// Strongly-typed inbound JSON RPC request envelope for `ssh_vault_dispatch_json` and `flm_ssh_vault_dispatch_json`.
#[derive(Debug, Clone, Deserialize)]
pub struct SshVaultRpcEnvelope {
    /// Operation selector (`list`, `generate_ed25519`, `import_private_key`, `delete_key`,
    /// `set_transport_mode`, `clear_vault`, `compute_sha256`, `schema`, `parse_remote`,
    /// `resolve_transport`, `clone`, `push`, `record_commit`).
    #[serde(default)]
    pub op: String,
    /// Target workspace root path.
    #[serde(default)]
    pub workspace_root: String,
    /// Key display label (`generate_ed25519`, `import_private_key`).
    #[serde(default)]
    pub label: Option<String>,
    /// Optional deterministic 32-byte hex seed (`generate_ed25519`).
    #[serde(default)]
    pub seed_hex: Option<String>,
    /// Allowed SSH hostnames (`generate_ed25519`, `import_private_key`).
    #[serde(default)]
    pub allowed_hosts: Option<Vec<String>>,
    /// Private key PEM text (`import_private_key`).
    #[serde(default)]
    pub private_key_pem: Option<String>,
    /// Optional explicit OpenSSH public key line (`import_private_key`).
    #[serde(default)]
    pub public_key_openssh: Option<String>,
    /// Key identifier to remove (`delete_key`).
    #[serde(default)]
    pub key_id: Option<String>,
    /// Transport mode wire identifier (`set_transport_mode`, `resolve_transport`).
    #[serde(default)]
    pub mode: Option<String>,
    /// Remote repository URL (`parse_remote`, `clone`, `push`).
    #[serde(default)]
    pub url: Option<String>,
    /// Whether the caller runs inside a browser WASM environment (`resolve_transport`, `clone`, `push`).
    #[serde(default)]
    pub is_web: Option<bool>,
    /// Whether the caller runs on iOS or Android (`resolve_transport`, `clone`, `push`).
    #[serde(default)]
    pub is_mobile: Option<bool>,
    /// Whether at least one in-app private key exists (`resolve_transport`).
    #[serde(default)]
    pub has_in_app_private_key: Option<bool>,
    /// Optional hex-encoded byte payload (`compute_sha256`).
    #[serde(default)]
    pub hex_bytes: Option<String>,
    /// Optional UTF-8 text payload (`compute_sha256`).
    #[serde(default)]
    pub text: Option<String>,
    /// Head Jujutsu change identifier (`push`).
    #[serde(default)]
    pub head_change_id: Option<String>,
    /// Head Git/Jujutsu commit identifier (`push`).
    #[serde(default)]
    pub head_commit_id: Option<String>,
    /// Commit message (`record_commit`).
    #[serde(default)]
    pub message: Option<String>,
    /// Optional commit author override (`record_commit`).
    #[serde(default)]
    pub author: Option<String>,
    /// Optional inline workspace file contents keyed by relative path (`record_commit`, `push`).
    #[serde(default)]
    pub files: Option<BTreeMap<String, String>>,
}

impl SshVaultRpcEnvelope {
    /// Resolves `allowed_hosts`, defaulting to `["github.com"]` when omitted.
    #[must_use]
    pub fn resolved_allowed_hosts(&self) -> Vec<String> {
        self.allowed_hosts
            .clone()
            .unwrap_or_else(default_allowed_hosts)
    }

    /// Resolves `label` for key generation, defaulting to `"ferrisLM App Key"`.
    #[must_use]
    pub fn resolved_generate_label(&self) -> String {
        self.label.clone().unwrap_or_else(default_key_label)
    }

    /// Resolves `mode` for transport resolution, defaulting to `"auto_platform_default"`.
    #[must_use]
    pub fn resolved_mode_str(&self) -> String {
        self.mode.clone().unwrap_or_else(default_mode_wire_str)
    }

    /// Resolves `head_change_id`, defaulting to `"kkkkkkkk"`.
    #[must_use]
    pub fn resolved_head_change_id(&self) -> String {
        self.head_change_id
            .clone()
            .unwrap_or_else(default_head_change_id)
    }

    /// Resolves `head_commit_id`, defaulting to `"00000000"`.
    #[must_use]
    pub fn resolved_head_commit_id(&self) -> String {
        self.head_commit_id
            .clone()
            .unwrap_or_else(default_head_commit_id)
    }
}

/// Canonical PEM private-key header markers exposed by the `schema` RPC.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SshVaultPemHeadersDto {
    /// OpenSSH private key header.
    pub openssh: &'static str,
    /// PKCS#8 private key header.
    pub pkcs8: &'static str,
    /// Legacy RSA private key header.
    pub rsa: &'static str,
    /// Legacy EC private key header.
    pub ec: &'static str,
}

/// Strongly-typed `schema` RPC response.
#[derive(Debug, Clone, Serialize)]
pub struct SshVaultSchemaResponse {
    /// Always `true`.
    pub ok: bool,
    /// Supported SSH key algorithms.
    pub algorithms: Vec<SshKeyAlgorithmDescriptor>,
    /// Supported Git/SSH transport modes.
    pub transport_modes: Vec<GitSshTransportModeDescriptor>,
    /// Default GitHub hostname.
    pub default_github_host: &'static str,
    /// Wildcard host token (`*`).
    pub wildcard_host: &'static str,
    /// Standard SSH port (`22`).
    pub default_ssh_port: u16,
    /// Supported PEM headers.
    pub pem_headers: SshVaultPemHeadersDto,
    /// UI security banner title.
    pub security_banner_title: &'static str,
    /// UI security banner description.
    pub security_banner_description: &'static str,
}

impl SshVaultSchemaResponse {
    /// Builds the canonical `schema` response from `flm-vcs` constants.
    #[must_use]
    pub fn canonical() -> Self {
        Self {
            ok: true,
            algorithms: SshKeyAlgorithm::descriptors(),
            transport_modes: GitSshTransportMode::descriptors(),
            default_github_host: DEFAULT_GITHUB_HOST,
            wildcard_host: SSH_HOST_WILDCARD,
            default_ssh_port: DEFAULT_SSH_PORT,
            pem_headers: SshVaultPemHeadersDto {
                openssh: PEM_OPENSSH_PRIVATE_KEY_HEADER,
                pkcs8: PEM_PKCS8_PRIVATE_KEY_HEADER,
                rsa: PEM_RSA_PRIVATE_KEY_HEADER,
                ec: PEM_EC_PRIVATE_KEY_HEADER,
            },
            security_banner_title: SSH_VAULT_SECURITY_BANNER_TITLE,
            security_banner_description: SSH_VAULT_SECURITY_BANNER_DESCRIPTION,
        }
    }
}

/// Strongly-typed minimal success response (`{"ok": true}`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SshVaultOkResponse {
    /// Always `true`.
    pub ok: bool,
}

/// Strongly-typed error response (`{"ok": false, "error": ...}`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SshVaultErrorResponse {
    /// Always `false`.
    pub ok: bool,
    /// Human-readable error message.
    pub error: String,
    /// Optional transport mode attempted when the error occurred.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transport_mode: Option<String>,
    /// Optional repository name when a push/clone fails.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repo_name: Option<String>,
    /// Optional human-readable status message.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status_message: Option<String>,
}

impl SshVaultErrorResponse {
    /// Constructs a plain error response.
    #[must_use]
    pub fn simple(error: impl Into<String>) -> Self {
        Self {
            ok: false,
            error: error.into(),
            transport_mode: None,
            repo_name: None,
            status_message: None,
        }
    }

    /// Constructs a transport-scoped error response (used by `clone`) for the transport mode
    /// wire name `transport_mode`.
    #[must_use]
    pub fn with_transport(transport_mode: &str, error: impl Into<String>) -> Self {
        Self {
            ok: false,
            error: error.into(),
            transport_mode: Some(transport_mode.to_owned()),
            repo_name: None,
            status_message: None,
        }
    }

    /// Constructs a push-scoped error response for the transport mode wire name
    /// `transport_mode`.
    #[must_use]
    pub fn push_failure(
        repo_name: impl Into<String>,
        transport_mode: &str,
        error: impl Into<String>,
        status_message: impl Into<String>,
    ) -> Self {
        Self {
            ok: false,
            error: error.into(),
            transport_mode: Some(transport_mode.to_owned()),
            repo_name: Some(repo_name.into()),
            status_message: Some(status_message.into()),
        }
    }
}

/// Strongly-typed `list` keys RPC response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SshVaultListKeysResponse {
    /// Always `true`.
    pub ok: bool,
    /// Optional active transport mode wire name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transport_mode: Option<String>,
    /// Public key descriptors stored in the vault.
    pub keys: Vec<SshKeyMetadata>,
}

/// Strongly-typed `generate_ed25519` / `import_private_key` success response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SshVaultKeyAddedResponse {
    /// Always `true`.
    pub ok: bool,
    /// Public key metadata descriptor.
    pub descriptor: SshKeyMetadata,
    /// Human-readable confirmation message.
    pub status_message: String,
}

impl SshVaultKeyAddedResponse {
    /// Builds a standard key-added confirmation response for `descriptor`.
    #[must_use]
    pub fn from_metadata(descriptor: SshKeyMetadata) -> Self {
        let status_message = format!(
            "Added write-only SSH key \"{}\" ({}). Agent read access is blocked.",
            descriptor.label, descriptor.fingerprint_sha256
        );
        Self {
            ok: true,
            descriptor,
            status_message,
        }
    }
}

/// Strongly-typed `delete_key` RPC response.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SshVaultDeleteKeyResponse {
    /// Always `true`.
    pub ok: bool,
    /// Whether an existing key was removed.
    pub deleted: bool,
}

/// Strongly-typed `set_transport_mode` RPC response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SshVaultTransportModeResponse {
    /// Always `true`.
    pub ok: bool,
    /// Active transport mode wire name.
    pub transport_mode: String,
}

/// Strongly-typed `resolve_transport` RPC response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SshVaultResolveTransportResponse {
    /// Always `true`.
    pub ok: bool,
    /// Resolved platform-effective transport mode wire name.
    pub resolved_mode: String,
}

/// Strongly-typed `compute_sha256` RPC response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SshVaultSha256Response {
    /// Always `true`.
    pub ok: bool,
    /// 64-character lowercase SHA-256 hex digest.
    pub hex: String,
}

/// Strongly-typed `parse_remote` RPC response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SshVaultParseRemoteResponse {
    /// Always `true`.
    pub ok: bool,
    /// Parsed SSH or HTTPS Git remote specification.
    pub spec: SshOrHttpsGitRemoteSpec,
}

/// Commit summary record returned by `clone` and `record_commit`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SshVaultCommitRecordDto {
    /// Short Jujutsu change identifier.
    pub change_id: String,
    /// Short commit identifier.
    pub commit_id: String,
    /// Commit author string.
    pub author: String,
    /// Commit description.
    pub description: String,
    /// Whether this commit represents the active working copy.
    pub is_working_copy: bool,
}

/// Strongly-typed `clone` success response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SshVaultCloneSuccessResponse {
    /// Always `true`.
    pub ok: bool,
    /// Display repository name.
    pub repo_name: String,
    /// Canonical SCP/URL remote string.
    pub scp_string: String,
    /// Effective transport mode wire name used for cloning.
    pub transport_mode: String,
    /// Human-readable clone status message.
    pub status_message: String,
    /// Materialized workspace files (`<repo>/<rel_path>` -> UTF-8 content).
    pub materialized_files: BTreeMap<String, String>,
    /// Optional authenticated SSH key fingerprint (`SHA256:...`).
    pub authenticated_key_fingerprint: Option<String>,
    /// Initial working-copy commit record.
    pub commit_record: SshVaultCommitRecordDto,
}

/// Strongly-typed `push` success response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SshVaultPushSuccessResponse {
    /// Always `true`.
    pub ok: bool,
    /// Display repository name.
    pub repo_name: String,
    /// Effective transport mode wire name used for pushing.
    pub transport_mode: String,
    /// Human-readable push status message.
    pub status_message: String,
    /// Optional authenticated SSH key fingerprint (`SHA256:...`).
    pub authenticated_key_fingerprint: Option<String>,
}

/// Strongly-typed `record_commit` success response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SshVaultRecordCommitResponse {
    /// Always `true`.
    pub ok: bool,
    /// Recorded Jujutsu commit metadata.
    pub commit_record: SshVaultCommitRecordDto,
}

/// Serializes any [`Serialize`] response value to a JSON string, falling back to a minimal
/// JSON error literal only if `serde_json` encounters an unexpected serialization error.
#[must_use]
pub fn to_ssh_rpc_json<T: Serialize>(resp: &T) -> String {
    serde_json::to_string(resp).unwrap_or_else(|err| {
        tracing::warn!(error = %err, "Failed serializing SshVault RPC response");
        r#"{"ok":false,"error":"internal JSON serialization error"}"#.to_owned()
    })
}
