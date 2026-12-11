//! Out-of-sandbox SSH Git authentication broker, write-only `SshKeyVault`, and
//! `SshGitRemoteUrl` parser for `JjWorkspaceEngine` (`git@github.com:owner/repo.git` / `ssh://`).
//!
//! # Security Invariant
//!
//! Private key PEM material is **write-only**:
//! 1. It is never stored inside `/workspace` or `BoxVfs`.
//! 2. It is never included in [`SshKeyMetadata`] or any struct serialized to agent tools or UI state.
//! 3. It is never exported into `BoxEnv` environment variables accessible to agent subprocesses.
//! 4. When host `git`/`ssh` transport is invoked on desktop, the broker writes an ephemeral `0600`
//!    key file inside a restricted `0700` host runtime directory and immediately zeroizes + unlinks
//!    it via `ScrubbedKeyFileGuard` on `Drop`.
use std::{
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zeroize::Zeroize as _;

use crate::{engine::VcsError, ssh_transport::GitSshTransportRouter as _};
pub use crate::{
    set_workspace_ssh_vault,
    ssh_url::{
        DEFAULT_GITHUB_HOST, DEFAULT_SSH_PORT, SSH_HOST_WILDCARD, SshGitRemoteUrl, SshKeyAlgorithm,
        SshKeyAlgorithmDescriptor, SshOrHttpsGitRemoteSpec,
    },
    workspace_ssh_vault,
};

/// OpenSSH private key PEM header prefix.
pub const PEM_OPENSSH_PRIVATE_KEY_HEADER: &str = "-----BEGIN OPENSSH PRIVATE KEY-----";
/// PKCS#8 private key PEM header prefix.
pub const PEM_PKCS8_PRIVATE_KEY_HEADER: &str = "-----BEGIN PRIVATE KEY-----";
/// Legacy RSA private key PEM header prefix.
pub const PEM_RSA_PRIVATE_KEY_HEADER: &str = "-----BEGIN RSA PRIVATE KEY-----";
/// Legacy EC private key PEM header prefix.
pub const PEM_EC_PRIVATE_KEY_HEADER: &str = "-----BEGIN EC PRIVATE KEY-----";
/// Environment variable names that must always be scrubbed from agent `BoxEnv` sessions
/// so agent shell/Python subprocesses cannot read or hijack SSH credentials.
pub const SCRUBBED_AGENT_SSH_ENV_KEYS: &[&str] = &[
    "SSH_PRIVATE_KEY",
    "FLM_SSH_PRIVATE_KEY",
    "GIT_SSH_COMMAND",
    "GIT_SSH",
    "SSH_AUTH_SOCK",
    "SSH_AGENT_PID",
    "SSH_ASKPASS",
];
/// Path substrings that agent `run_command` / `BoxVfs` readers are strictly forbidden from reading.
pub const FORBIDDEN_AGENT_SSH_READ_PATTERNS: &[&str] = &[
    "/.ssh/",
    "~/.ssh",
    "/.aws/",
    "~/.aws",
    "/.gnupg/",
    "~/.gnupg",
    "/.kube/",
    "~/.kube",
    "/ssh_vault/",
    "flm-ssh-vault",
    "flm-ssh-broker-",
    "sshkey-",
    "/etc/ssh/ssh_host_",
    "id_ed25519",
    "id_rsa",
    "id_ecdsa",
    ".netrc",
    ".git-credentials",
];

fn canonicalize_known_host_authority(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Some(after_open) = trimmed.strip_prefix('[')
        && let Some((inside, tail)) = after_open.split_once(']')
    {
        let canon_host = crate::ssh_url::canonicalize_ssh_host_lower(inside);
        if canon_host.is_empty() {
            return String::new();
        }
        if let Some(port_str) = tail.strip_prefix(':') {
            return format!("[{canon_host}]:{port_str}");
        }
        if tail.is_empty() {
            return canon_host;
        }
        return trimmed.to_ascii_lowercase();
    }
    crate::ssh_url::canonicalize_ssh_host_lower(trimmed)
}

/// Public-only metadata for an SSH key registered in [`SshKeyVault`].
///
/// Safe to serialize to UI settings panels and VCS status responses because it never contains
/// private key bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SshKeyMetadata {
    /// Deterministic key identifier (`sshkey-<16-hex>`).
    pub key_id: String,
    /// Human-readable label (e.g. `"GitHub Deploy Key"`).
    pub label: String,
    /// Key algorithm (`Ed25519`, `EcdsaNistp256`, `RsaSha2_256`).
    pub algorithm: SshKeyAlgorithm,
    /// OpenSSH public key line (`"ssh-ed25519 AAAAC3NzaC1lZDI1NTE5... label"`), safe to copy into GitHub/GitLab.
    pub public_key_openssh: String,
    /// Canonical SHA-256 fingerprint (`"SHA256:<hex>"`).
    pub fingerprint_sha256: String,
    /// Hostnames this key is authorized to authenticate against (e.g. `["github.com"]` or `["*"]`).
    pub allowed_hosts: Vec<String>,
    /// Creation timestamp in Unix milliseconds.
    pub created_at_epoch_ms: u64,
}

impl SshKeyMetadata {
    /// Returns `true` if this key is authorized for `target_host`.
    #[must_use]
    pub fn matches_host(&self, target_host: &str) -> bool {
        let normalized_target = crate::ssh_url::canonicalize_ssh_host_lower(target_host);
        if normalized_target.is_empty() {
            return false;
        }
        self.allowed_hosts.iter().any(|pattern| {
            let trimmed_pat = pattern.trim();
            if trimmed_pat == SSH_HOST_WILDCARD {
                return true;
            }
            if let Some(wild_domain) = trimmed_pat.strip_prefix("*.") {
                let canon_domain = crate::ssh_url::canonicalize_ssh_host_lower(wild_domain);
                let dot_suffix = format!(".{canon_domain}");
                return !canon_domain.is_empty()
                    && normalized_target.ends_with(&dot_suffix)
                    && normalized_target.len() > dot_suffix.len();
            }
            crate::ssh_url::canonicalize_ssh_host_lower(trimmed_pat) == normalized_target
        })
    }
}

/// Opaque write-only private key container that redacts `Debug` output and scrubs bytes on drop.
#[derive(Clone)]
struct WriteOnlyPrivateKey {
    pem_bytes: Vec<u8>,
}

impl WriteOnlyPrivateKey {
    fn new(pem: &str) -> Self {
        Self {
            pem_bytes: pem.as_bytes().to_vec(),
        }
    }

    fn as_bytes(&self) -> &[u8] {
        &self.pem_bytes
    }

    fn scrub(&mut self) {
        self.pem_bytes.zeroize();
    }
}

impl fmt::Debug for WriteOnlyPrivateKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<REDACTED_WRITE_ONLY_SSH_PRIVATE_KEY>")
    }
}

impl Drop for WriteOnlyPrivateKey {
    fn drop(&mut self) {
        self.scrub();
    }
}

#[derive(Debug, Clone)]
struct VaultEntry {
    metadata: SshKeyMetadata,
    private_key: WriteOnlyPrivateKey,
}

#[derive(Debug, Default)]
struct SshKeyVaultInner {
    entries: BTreeMap<String, VaultEntry>,
    /// Pinned `known_hosts` Ed25519 server public keys keyed by lowercase `host` or `[host]:port`.
    known_hosts: BTreeMap<String, [u8; 32]>,
    /// Optional virtualized SSH repository file maps (`ssh://user@host/owner/repo.git` -> `path -> bytes`)
    /// used in `BoxVfs` / mobile / hermetic test environments.
    virtual_ssh_repos: BTreeMap<String, BTreeMap<String, Vec<u8>>>,
    /// Optional host vault directory outside `/workspace` where `0600` key files are stored.
    host_vault_dir: Option<PathBuf>,
    /// Whether desktop `SSH_AUTH_SOCK` fallback is allowed when no matching vault key is registered.
    allow_desktop_ssh_agent: bool,
    /// Configurable SSH transport mode (`AutoPlatformDefault`, `InProcessPureRustSsh`,
    /// `SystemSshBroker`, or `HttpsSmartGitFallback`).
    transport_mode: crate::ssh_transport::GitSshTransportMode,
}

/// Out-of-sandbox SSH private key vault and Git authentication broker.
///
/// The agent never receives read access to `SshKeyVault` private keys; it can only invoke
/// `jj git clone` / `git clone` / `jj git fetch` / `jj git push` through `JjWorkspaceEngine`,
/// which delegates authentication to this broker.
#[derive(Debug, Clone, Default)]
pub struct SshKeyVault {
    inner: Arc<Mutex<SshKeyVaultInner>>,
}

impl SshKeyVault {
    /// Creates a new in-memory write-only `SshKeyVault` with secure-by-default settings
    /// (`allow_desktop_ssh_agent = false`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(SshKeyVaultInner {
                entries: BTreeMap::new(),
                known_hosts: BTreeMap::new(),
                virtual_ssh_repos: BTreeMap::new(),
                host_vault_dir: None,
                allow_desktop_ssh_agent: false,
                transport_mode: crate::ssh_transport::GitSshTransportMode::AutoPlatformDefault,
            })),
        }
    }

    /// Creates an `SshKeyVault` backed by a host directory outside the workspace (`0700` permissions).
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if the directory cannot be created.
    pub fn with_host_vault_dir(vault_dir: impl AsRef<Path>) -> Result<Self, VcsError> {
        let dir = vault_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir).map_err(|err| {
            VcsError::BoxVfsError(flm_box::BoxError::IoError {
                path: dir.display().to_string(),
                detail: format!("failed creating host SSH vault dir: {err}"),
            })
        })?;
        set_restrictive_dir_permissions(&dir);
        Ok(Self {
            inner: Arc::new(Mutex::new(SshKeyVaultInner {
                entries: BTreeMap::new(),
                known_hosts: BTreeMap::new(),
                virtual_ssh_repos: BTreeMap::new(),
                host_vault_dir: Some(dir),
                allow_desktop_ssh_agent: false,
                transport_mode: crate::ssh_transport::GitSshTransportMode::AutoPlatformDefault,
            })),
        })
    }

    /// Pins a trusted 32-byte `ssh-ed25519` host public key for `host_or_authority`
    /// (e.g. `"github.com"`, `"127.0.0.1"`, or `"[127.0.0.1]:2222"`).
    pub fn register_known_host(&self, host_or_authority: &str, ed25519_pubkey: [u8; 32]) {
        let key = canonicalize_known_host_authority(host_or_authority);
        if key.is_empty() {
            return;
        }
        match self.inner.lock() {
            Ok(mut guard) => {
                let _prev = guard.known_hosts.insert(key, ed25519_pubkey);
            }
            Err(err) => {
                tracing::warn!(error = %err, "Failed locking SshKeyVault for register_known_host");
            }
        }
    }

    /// Looks up a vault-pinned `ssh-ed25519` host public key for `(host, port)`.
    #[must_use]
    pub fn known_host_pubkey(&self, host: &str, port: u16) -> Option<[u8; 32]> {
        let lower_host = crate::ssh_url::canonicalize_ssh_host_lower(host);
        if lower_host.is_empty() {
            return None;
        }
        let bracketed = format!("[{lower_host}]:{port}");
        match self.inner.lock() {
            Ok(guard) => guard
                .known_hosts
                .get(&bracketed)
                .or_else(|| {
                    if port == DEFAULT_SSH_PORT {
                        guard
                            .known_hosts
                            .get(&lower_host)
                            .or_else(|| guard.known_hosts.get(&format!("[{lower_host}]")))
                    } else {
                        None
                    }
                })
                .copied(),
            Err(err) => {
                tracing::warn!(error = %err, "Failed locking SshKeyVault for known_host_pubkey");
                None
            }
        }
    }

    /// Configures whether desktop `SSH_AUTH_SOCK` fallback is permitted when no in-app key matches.
    pub fn set_allow_desktop_ssh_agent(&self, allow: bool) {
        match self.inner.lock() {
            Ok(mut guard) => guard.allow_desktop_ssh_agent = allow,
            Err(err) => tracing::warn!(error = %err, "Failed locking SshKeyVault"),
        }
    }

    /// Configures the [`crate::ssh_transport::GitSshTransportMode`] for SSH / HTTPS Git clones.
    pub fn set_transport_mode(&self, mode: crate::ssh_transport::GitSshTransportMode) {
        match self.inner.lock() {
            Ok(mut guard) => guard.transport_mode = mode,
            Err(err) => tracing::warn!(error = %err, "Failed locking SshKeyVault"),
        }
    }

    /// Returns the currently configured [`crate::ssh_transport::GitSshTransportMode`].
    #[must_use]
    pub fn transport_mode(&self) -> crate::ssh_transport::GitSshTransportMode {
        self.inner.lock().map_or(
            crate::ssh_transport::GitSshTransportMode::AutoPlatformDefault,
            |g| g.transport_mode,
        )
    }

    fn resolve_imported_public_key_and_wire(
        algorithm: SshKeyAlgorithm,
        trimmed_pem: &str,
        public_key_openssh: Option<&str>,
        parsed_pub_wire: Vec<u8>,
        effective_comment: &str,
    ) -> Result<(String, Vec<u8>), VcsError> {
        match public_key_openssh.map(str::trim).filter(|s| !s.is_empty()) {
            Some(pub_line) => {
                let wire = extract_wire_bytes_from_openssh_pub_line(pub_line).ok_or_else(|| {
                    VcsError::InvalidOperation {
                        detail: "invalid OpenSSH public key line: expected '<key-type> <base64-wire> [comment]'".to_owned(),
                    }
                })?;
                Ok((pub_line.to_owned(), wire))
            }
            None if !parsed_pub_wire.is_empty() => {
                use base64::Engine as _;
                if algorithm == SshKeyAlgorithm::Ed25519 {
                    let (mut seed, embedded_pub) =
                        crate::ssh_transport::extract_ed25519_seed_and_pubkey_from_openssh_pem(
                            trimmed_pem,
                        )
                        .ok_or_else(|| VcsError::InvalidOperation {
                            detail: "invalid OpenSSH ssh-ed25519 private key: could not decode 32-byte seed and public key".to_owned(),
                        })?;
                    let derived_res =
                        crate::ssh_transport::derive_ed25519_public_key_from_seed(&seed);
                    seed.zeroize();
                    let derived_pub = derived_res?;
                    if derived_pub != embedded_pub {
                        return Err(VcsError::InvalidOperation {
                            detail: "OpenSSH ssh-ed25519 private key embedded public key does not match seed".to_owned(),
                        });
                    }
                }
                let pub_b64 = base64::engine::general_purpose::STANDARD.encode(&parsed_pub_wire);
                let line = format!(
                    "{} {} {}",
                    algorithm.openssh_key_type(),
                    pub_b64,
                    effective_comment
                );
                Ok((line, parsed_pub_wire))
            }
            None => Err(VcsError::InvalidOperation {
                detail: "cannot derive OpenSSH public key from private key PEM; provide a valid OpenSSH private key or an explicit public_key_openssh line".to_owned(),
            }),
        }
    }

    /// Imports a private key (`-----BEGIN OPENSSH PRIVATE KEY-----` or PKCS#8 PEM) into the write-only vault.
    ///
    /// Returns only the public [`SshKeyMetadata`] (`fingerprint_sha256`, `public_key_openssh`, `key_id`).
    ///
    /// # Errors
    ///
    /// Returns [`VcsError::InvalidOperation`] if the PEM is malformed, lacks a valid private key
    /// header, or contains neither a valid embedded OpenSSH public key nor an explicit `public_key_openssh`.
    pub fn import_private_key(
        &self,
        label: &str,
        private_key_pem: &str,
        public_key_openssh: Option<&str>,
        allowed_hosts: Vec<String>,
        created_at_epoch_ms: u64,
    ) -> Result<SshKeyMetadata, VcsError> {
        let clean_label = label.trim();
        if clean_label.is_empty() {
            return Err(VcsError::InvalidOperation {
                detail: "SSH key label must not be empty".to_owned(),
            });
        }

        let trimmed_pem = private_key_pem.trim();
        let (parsed_algo, parsed_pub_wire, parsed_comment) =
            match extract_openssh_pubkey_from_private_pem(trimmed_pem) {
                Some(parsed) => parsed,
                None => (
                    detect_private_key_algorithm(trimmed_pem)?,
                    Vec::new(),
                    String::new(),
                ),
            };
        let algorithm = detect_private_key_algorithm(trimmed_pem).unwrap_or(parsed_algo);

        let effective_comment = if parsed_comment.trim().is_empty() {
            clean_label.to_owned()
        } else {
            parsed_comment.trim().to_owned()
        };

        let (effective_pub, pub_wire_for_fp) = Self::resolve_imported_public_key_and_wire(
            algorithm,
            trimmed_pem,
            public_key_openssh,
            parsed_pub_wire,
            &effective_comment,
        )?;
        let mut normalized_pem = format!("{trimmed_pem}\n");

        let mut fp_hasher = Sha256::new();
        fp_hasher.update(&pub_wire_for_fp);
        let fp_digest = fp_hasher.finalize();
        let fp_hex = hex_encode(&fp_digest);
        let key_id = format!("sshkey-{}", fp_hex.get(..16).unwrap_or(&fp_hex));
        let fingerprint_sha256 = {
            use base64::Engine as _;
            format!(
                "SHA256:{}",
                base64::engine::general_purpose::STANDARD_NO_PAD.encode(fp_digest)
            )
        };

        let normalized_hosts: Vec<String> = allowed_hosts
            .into_iter()
            .map(|h| h.trim().to_owned())
            .filter(|h| !h.is_empty())
            .collect();

        let metadata = SshKeyMetadata {
            key_id: key_id.clone(),
            label: clean_label.to_owned(),
            algorithm,
            public_key_openssh: effective_pub,
            fingerprint_sha256,
            allowed_hosts: normalized_hosts,
            created_at_epoch_ms,
        };

        let store_res: Result<(), VcsError> = (|| {
            let mut guard = self
                .inner
                .lock()
                .map_err(|err| VcsError::InvalidOperation {
                    detail: format!("SSH key vault lock poisoned: {err}"),
                })?;

            if let Some(ref vault_dir) = guard.host_vault_dir {
                let key_path = vault_dir.join(format!("{key_id}.pem"));
                write_restricted_key_file(&key_path, normalized_pem.as_bytes())?;
            }

            let _prev = guard.entries.insert(
                key_id,
                VaultEntry {
                    metadata: metadata.clone(),
                    private_key: WriteOnlyPrivateKey::new(&normalized_pem),
                },
            );
            drop(guard);
            Ok(())
        })();
        normalized_pem.zeroize();
        store_res?;

        Ok(metadata)
    }

    /// Generates a new `ssh-ed25519` keypair from an explicit 32-byte Ed25519 seed inside the
    /// write-only vault and returns only [`SshKeyMetadata`].
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if key derivation or vault storage fails.
    pub fn generate_ed25519_keypair_from_exact_seed(
        &self,
        label: &str,
        allowed_hosts: Vec<String>,
        secret_seed: &[u8; 32],
        created_at_epoch_ms: u64,
    ) -> Result<SshKeyMetadata, VcsError> {
        use base64::Engine as _;
        let pub_bytes: [u8; 32] =
            crate::ssh_transport::derive_ed25519_public_key_from_seed(secret_seed)?;

        let mut openssh_pem =
            build_openssh_ed25519_private_key_pem(secret_seed, &pub_bytes, label.trim());
        let pub_wire = build_openssh_ed25519_pub_wire(&pub_bytes);
        let pub_b64 = base64::engine::general_purpose::STANDARD.encode(&pub_wire);
        let public_key_line = format!("ssh-ed25519 {} {}", pub_b64, label.trim());

        let import_res = self.import_private_key(
            label,
            &openssh_pem,
            Some(&public_key_line),
            allowed_hosts,
            created_at_epoch_ms,
        );
        openssh_pem.zeroize();
        import_res
    }

    /// Generates a new `ssh-ed25519` keypair inside the write-only vault using 32 bytes of
    /// OS CSPRNG entropy (`SystemRandom` / `WebCrypto` `getrandom`) and returns only [`SshKeyMetadata`].
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if OS CSPRNG entropy fails or vault storage fails.
    pub fn generate_ed25519_keypair(
        &self,
        label: &str,
        allowed_hosts: Vec<String>,
        seed_entropy: &[u8],
        created_at_epoch_ms: u64,
    ) -> Result<SshKeyMetadata, VcsError> {
        let mut csprng_bytes = fill_os_csprng_seed_32()?;
        let mut secret_seed: [u8; 32] = if seed_entropy.is_empty() {
            csprng_bytes
        } else {
            let mut hasher = Sha256::new();
            hasher.update(b"flm-ssh-ed25519-csprng-v2:");
            hasher.update(csprng_bytes);
            hasher.update(seed_entropy);
            hasher.finalize().into()
        };
        csprng_bytes.zeroize();
        let gen_res = self.generate_ed25519_keypair_from_exact_seed(
            label,
            allowed_hosts,
            &secret_seed,
            created_at_epoch_ms,
        );
        secret_seed.zeroize();
        gen_res
    }

    /// Lists public metadata for all keys in the vault (never exposes private key bytes).
    #[must_use]
    pub fn list_keys(&self) -> Vec<SshKeyMetadata> {
        match self.inner.lock() {
            Ok(guard) => guard
                .entries
                .values()
                .map(|entry| entry.metadata.clone())
                .collect(),
            Err(err) => {
                tracing::warn!(error = %err, "Failed locking SshKeyVault for list_keys");
                Vec::new()
            }
        }
    }

    /// Removes and zeroizes a key from the vault by `key_id`.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if the vault lock is poisoned.
    pub fn delete_key(&self, key_id: &str) -> Result<bool, VcsError> {
        let removed_info = {
            let mut guard = self
                .inner
                .lock()
                .map_err(|err| VcsError::InvalidOperation {
                    detail: format!("SSH key vault lock poisoned: {err}"),
                })?;
            guard
                .entries
                .remove(key_id)
                .map(|removed| (removed, guard.host_vault_dir.clone()))
        };
        if let Some((mut removed, host_vault_dir)) = removed_info {
            removed.private_key.scrub();
            if let Some(vault_dir) = host_vault_dir {
                let key_path = vault_dir.join(format!("{key_id}.pem"));
                scrub_and_remove_file(&key_path);
            }
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Finds the public [`SshKeyMetadata`] authorized for `host`.
    #[must_use]
    pub fn select_key_for_host(&self, host: &str) -> Option<SshKeyMetadata> {
        let target_canon = crate::ssh_url::canonicalize_ssh_host_lower(host);
        if target_canon.is_empty() {
            return None;
        }
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(err) => {
                tracing::warn!(error = %err, "Failed locking SshKeyVault");
                return None;
            }
        };
        if let Some(exact) = guard.entries.values().find(|e| {
            e.metadata
                .allowed_hosts
                .iter()
                .any(|h| crate::ssh_url::canonicalize_ssh_host_lower(h) == target_canon)
        }) {
            return Some(exact.metadata.clone());
        }
        guard
            .entries
            .values()
            .find(|e| e.metadata.matches_host(host))
            .map(|e| e.metadata.clone())
    }

    /// Registers a virtual SSH repository payload (`path -> bytes`) for `remote_url`
    /// so `jj git clone git@github.com:org/repo.git` works deterministically inside `BoxVfs`.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if `remote_url` is not a valid SSH Git URL.
    pub fn register_virtual_ssh_repository(
        &self,
        remote_url: &str,
        files: BTreeMap<String, Vec<u8>>,
    ) -> Result<SshGitRemoteUrl, VcsError> {
        let parsed = SshGitRemoteUrl::parse(remote_url)?;
        crate::git_clone::validate_remote_file_map(&files)?;
        let _prev = self
            .inner
            .lock()
            .map_err(|err| VcsError::InvalidOperation {
                detail: format!("SSH key vault lock poisoned: {err}"),
            })?
            .virtual_ssh_repos
            .insert(parsed.to_canonical_ssh_uri(), files);
        Ok(parsed)
    }

    /// Returns `true` if `remote_url` is currently registered as a virtual SSH repository in this vault.
    #[must_use]
    pub fn has_virtual_ssh_repository(&self, remote_url: &str) -> bool {
        let Ok(parsed) = SshGitRemoteUrl::parse(remote_url) else {
            return false;
        };
        let canonical = parsed.to_canonical_ssh_uri();
        match self.inner.lock() {
            Ok(guard) => guard.virtual_ssh_repos.contains_key(&canonical),
            Err(err) => {
                tracing::warn!(error = %err, "Failed locking SshKeyVault for has_virtual_ssh_repository");
                false
            }
        }
    }

    /// Brokered SSH Git clone: verifies key authorization in `SshKeyVault` without exposing
    /// private key material to `BoxVfs` or `BoxEnv`, and returns the materialized repository
    /// files plus the authenticating key's [`SshKeyMetadata`].
    ///
    /// # Errors
    ///
    /// Returns [`VcsError::SandboxAccessDenied`] if no SSH key is authorized for `remote.host`
    /// (and desktop `SSH_AUTH_SOCK` is unavailable or disabled).
    pub fn broker_ssh_clone(
        &self,
        remote: &SshGitRemoteUrl,
    ) -> Result<(SshKeyMetadata, BTreeMap<String, Vec<u8>>), VcsError> {
        let selected_meta = self.select_key_for_host(&remote.host);
        let (matched_key, virtual_files, allow_agent, configured_mode) = {
            let guard = self
                .inner
                .lock()
                .map_err(|err| VcsError::InvalidOperation {
                    detail: format!("SSH key vault lock poisoned: {err}"),
                })?;
            let key = selected_meta
                .as_ref()
                .and_then(|meta| guard.entries.get(&meta.key_id).cloned());
            let vfiles = guard
                .virtual_ssh_repos
                .get(&remote.to_canonical_ssh_uri())
                .cloned();
            (
                key,
                vfiles,
                guard.allow_desktop_ssh_agent,
                guard.transport_mode,
            )
        };

        let active_entry = match matched_key {
            Some(entry) => entry,
            None if configured_mode == flm_box::GitSshTransportMode::HttpsSmartGitFallback => {
                VaultEntry {
                    metadata: SshKeyMetadata {
                        key_id: "sshkey-smart-http-mode".to_owned(),
                        label: "Smart-HTTP Transport Mode".to_owned(),
                        algorithm: SshKeyAlgorithm::Ed25519,
                        public_key_openssh: "smart-http-mode".to_owned(),
                        fingerprint_sha256: "SHA256:smart-http-transport-mode".to_owned(),
                        allowed_hosts: vec![remote.host.clone()],
                        created_at_epoch_ms: 0,
                    },
                    private_key: WriteOnlyPrivateKey::new(""),
                }
            }
            None => {
                if allow_agent && std::env::var_os("SSH_AUTH_SOCK").is_some() {
                    VaultEntry {
                        metadata: SshKeyMetadata {
                            key_id: "sshkey-desktop-agent".to_owned(),
                            label: "Desktop SSH_AUTH_SOCK Agent".to_owned(),
                            algorithm: SshKeyAlgorithm::Ed25519,
                            public_key_openssh: "ssh-ed25519 desktop-ssh-agent".to_owned(),
                            fingerprint_sha256: "SHA256:desktop-ssh-agent-socket".to_owned(),
                            allowed_hosts: vec![remote.host.clone()],
                            created_at_epoch_ms: 0,
                        },
                        private_key: WriteOnlyPrivateKey::new(""),
                    }
                } else {
                    return Err(VcsError::SandboxAccessDenied {
                        path: remote.to_scp_string(),
                        errno_code: crate::sandbox::SANDBOX_ERRNO_EACCES.to_owned(),
                        reason: format!(
                            "Permission denied (publickey): no SSH key in SshKeyVault is authorized for host '{}'. Add an SSH key in App Settings -> SSH Keys.",
                            remote.host
                        ),
                    });
                }
            }
        };

        if let Some(files) = virtual_files {
            return Ok((active_entry.metadata, files));
        }

        let host_pins = crate::ssh_transport::SshHostKeyPins {
            primary: self.known_host_pubkey(&remote.host, remote.port),
            alt_fallback_443: if crate::ssh_url::canonicalize_ssh_host_lower(&remote.host)
                == DEFAULT_GITHUB_HOST
                && remote.port == DEFAULT_SSH_PORT
            {
                self.known_host_pubkey("ssh.github.com", 443)
            } else {
                None
            },
        };
        if let Some(transport_files) = configured_mode.route_clone_verified(
            remote,
            active_entry.private_key.as_bytes(),
            host_pins,
            try_host_git_ssh_clone,
        )? {
            return Ok((active_entry.metadata, transport_files));
        }

        Err(VcsError::InvalidOperation {
            detail: format!(
                "remote '{}' is unreachable or did not return a valid Git packfile via {:?}",
                remote.to_scp_string(),
                configured_mode
            ),
        })
    }

    /// Brokered SSH Git push (`git-receive-pack`): verifies key or desktop-agent authorization
    /// in `SshKeyVault` without exposing private key material to `BoxVfs`/`BoxEnv`, and pushes
    /// `files` to `remote` via `InProcessPureRustSsh`, `SystemSshBroker`, or `HttpsSmartGitFallback`.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError::SandboxAccessDenied`] if no SSH key is authorized for `remote.host`,
    /// or [`VcsError::InvalidOperation`] if remote push verification fails.
    pub fn broker_ssh_push(
        &self,
        remote: &SshGitRemoteUrl,
        files: &BTreeMap<String, Vec<u8>>,
        commit_message: &str,
    ) -> Result<SshKeyMetadata, VcsError> {
        let canonical_uri = remote.to_canonical_ssh_uri();
        let selected_meta = self.select_key_for_host(&remote.host);
        let (matched_key, is_virtual_repo, allow_agent, configured_mode) = {
            let guard = self
                .inner
                .lock()
                .map_err(|err| VcsError::InvalidOperation {
                    detail: format!("SSH key vault lock poisoned: {err}"),
                })?;
            let key = selected_meta
                .as_ref()
                .and_then(|meta| guard.entries.get(&meta.key_id).cloned());
            let has_vrepo = guard.virtual_ssh_repos.contains_key(&canonical_uri);
            (
                key,
                has_vrepo,
                guard.allow_desktop_ssh_agent,
                guard.transport_mode,
            )
        };

        let active_entry = match matched_key {
            Some(entry) => entry,
            None if configured_mode == flm_box::GitSshTransportMode::HttpsSmartGitFallback => {
                VaultEntry {
                    metadata: SshKeyMetadata {
                        key_id: "sshkey-smart-http-mode".to_owned(),
                        label: "Smart-HTTP Transport Mode".to_owned(),
                        algorithm: SshKeyAlgorithm::Ed25519,
                        public_key_openssh: "smart-http-mode".to_owned(),
                        fingerprint_sha256: "SHA256:smart-http-transport-mode".to_owned(),
                        allowed_hosts: vec![remote.host.clone()],
                        created_at_epoch_ms: 0,
                    },
                    private_key: WriteOnlyPrivateKey::new(""),
                }
            }
            None => {
                if allow_agent && std::env::var_os("SSH_AUTH_SOCK").is_some() {
                    VaultEntry {
                        metadata: SshKeyMetadata {
                            key_id: "sshkey-desktop-agent".to_owned(),
                            label: "Desktop SSH_AUTH_SOCK Agent".to_owned(),
                            algorithm: SshKeyAlgorithm::Ed25519,
                            public_key_openssh: "ssh-ed25519 desktop-ssh-agent".to_owned(),
                            fingerprint_sha256: "SHA256:desktop-ssh-agent-socket".to_owned(),
                            allowed_hosts: vec![remote.host.clone()],
                            created_at_epoch_ms: 0,
                        },
                        private_key: WriteOnlyPrivateKey::new(""),
                    }
                } else {
                    return Err(VcsError::SandboxAccessDenied {
                        path: remote.to_scp_string(),
                        errno_code: crate::sandbox::SANDBOX_ERRNO_EACCES.to_owned(),
                        reason: format!(
                            "Permission denied (publickey): no SSH key in SshKeyVault is authorized for host '{}'. Add an SSH key in App Settings -> SSH Keys.",
                            remote.host
                        ),
                    });
                }
            }
        };

        if is_virtual_repo {
            let (_sha, _pack) =
                crate::ssh_transport::build_packv2_from_files(files, commit_message)?;
            self.register_virtual_ssh_repository(&canonical_uri, files.clone())?;
            return Ok(active_entry.metadata);
        }

        let host_pins = crate::ssh_transport::SshHostKeyPins {
            primary: self.known_host_pubkey(&remote.host, remote.port),
            alt_fallback_443: if crate::ssh_url::canonicalize_ssh_host_lower(&remote.host)
                == DEFAULT_GITHUB_HOST
                && remote.port == DEFAULT_SSH_PORT
            {
                self.known_host_pubkey("ssh.github.com", 443)
            } else {
                None
            },
        };
        configured_mode.route_push_verified(
            remote,
            active_entry.private_key.as_bytes(),
            host_pins,
            files,
            commit_message,
            try_host_git_ssh_push,
        )?;
        Ok(active_entry.metadata)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn fill_os_csprng_seed_32() -> Result<[u8; 32], VcsError> {
    use ring::rand::{SecureRandom as _, SystemRandom};
    let rng = SystemRandom::new();
    let mut out = [0u8; 32];
    rng.fill(&mut out)
        .map_err(|err| VcsError::InvalidOperation {
            detail: format!("OS CSPRNG entropy generation failed: {err}"),
        })?;
    Ok(out)
}

#[cfg(target_arch = "wasm32")]
fn fill_os_csprng_seed_32() -> Result<[u8; 32], VcsError> {
    let mut out = [0u8; 32];
    getrandom::getrandom(&mut out).map_err(|err| VcsError::InvalidOperation {
        detail: format!("WebCrypto getrandom CSPRNG failed: {err}"),
    })?;
    Ok(out)
}

use crate::ssh_key_io::{
    build_openssh_ed25519_private_key_pem, build_openssh_ed25519_pub_wire,
    detect_private_key_algorithm, extract_openssh_pubkey_from_private_pem,
    extract_wire_bytes_from_openssh_pub_line, hex_encode, scrub_and_remove_file,
    set_restrictive_dir_permissions, try_host_git_ssh_clone, try_host_git_ssh_push,
    write_restricted_key_file,
};
