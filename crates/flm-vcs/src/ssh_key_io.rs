//! Low-level SSH private key file writing, scrubbing, PEM encoding/decoding,
//! and host `git clone` execution helpers (`crates/flm-vcs/src/ssh.rs`).

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use zeroize::Zeroize as _;

use crate::{
    engine::VcsError,
    ssh::{
        PEM_EC_PRIVATE_KEY_HEADER, PEM_OPENSSH_PRIVATE_KEY_HEADER, PEM_PKCS8_PRIVATE_KEY_HEADER,
        PEM_RSA_PRIVATE_KEY_HEADER, SshGitRemoteUrl, SshKeyAlgorithm,
    },
    ssh_transport_pack::{read_wire_bytes as read_ssh_bytes, write_wire_bytes as write_ssh_bytes},
};

/// Scrubbed temporary SSH key file guard backed by an atomic `0700` temporary directory.
#[derive(Debug)]
pub struct ScrubbedKeyFileGuard {
    pub(crate) path: PathBuf,
    pub(crate) byte_len: usize,
    #[cfg(not(target_arch = "wasm32"))]
    _temp_dir: tempfile::TempDir,
}

#[cfg(not(target_arch = "wasm32"))]
fn format_posix_single_quoted_arg(raw: &str) -> Result<String, VcsError> {
    if raw.is_empty() || raw.chars().any(|c| c == '\0' || c == '\n' || c == '\r') {
        return Err(VcsError::InvalidOperation {
            detail: "SSH identity file path contains forbidden control characters".to_owned(),
        });
    }
    let escaped = raw.replace('\'', "'\\''");
    Ok(format!("'{escaped}'"))
}

#[cfg(not(target_arch = "wasm32"))]
fn build_strict_git_ssh_command(
    key_guard: Option<&ScrubbedKeyFileGuard>,
    port: u16,
) -> Result<Option<String>, VcsError> {
    match key_guard {
        Some(guard) => {
            let path_str = guard
                .path
                .to_str()
                .ok_or_else(|| VcsError::InvalidOperation {
                    detail: "SSH broker key path is not valid UTF-8".to_owned(),
                })?;
            let quoted_key = format_posix_single_quoted_arg(path_str)?;
            Ok(Some(format!(
                "ssh -i {quoted_key} -p {port} -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10"
            )))
        }
        None => Ok(Some(format!(
            "ssh -p {port} -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10"
        ))),
    }
}

impl ScrubbedKeyFileGuard {
    /// Create a temporary key file with restrictive permissions inside a random `TempDir`.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if creating the temporary directory or writing the key file fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn create(pem_bytes: &[u8]) -> Result<Self, VcsError> {
        let temp_dir = tempfile::Builder::new()
            .prefix("flm-ssh-broker-")
            .tempdir()
            .map_err(|err| {
                VcsError::BoxVfsError(flm_box::BoxError::IoError {
                    path: "flm-ssh-broker".to_owned(),
                    detail: err.to_string(),
                })
            })?;
        set_restrictive_dir_permissions(temp_dir.path());
        let path = temp_dir.path().join("id_broker_key");
        write_restricted_key_file(&path, pem_bytes)?;
        Ok(Self {
            path,
            byte_len: pem_bytes.len(),
            _temp_dir: temp_dir,
        })
    }

    /// Unsupported on `wasm32` where host filesystem SSH key brokers do not exist.
    ///
    /// # Errors
    ///
    /// Always returns [`VcsError::InvalidOperation`] on `wasm32`.
    #[cfg(target_arch = "wasm32")]
    pub fn create(_pem_bytes: &[u8]) -> Result<Self, VcsError> {
        Err(VcsError::InvalidOperation {
            detail: "ScrubbedKeyFileGuard host temp files are unsupported on wasm32".to_owned(),
        })
    }
}

impl Drop for ScrubbedKeyFileGuard {
    fn drop(&mut self) {
        let zeros = vec![0u8; self.byte_len.max(64)];
        if let Err(err) = std::fs::write(&self.path, &zeros) {
            tracing::debug!(path = %self.path.display(), error = %err, "Failed scrubbing broker key file on drop");
        }
        if let Err(err) = std::fs::remove_file(&self.path) {
            tracing::debug!(path = %self.path.display(), error = %err, "Failed removing broker key file on drop");
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn try_host_git_ssh_clone(
    remote: &SshGitRemoteUrl,
    pem_bytes: &[u8],
) -> Result<BTreeMap<String, Vec<u8>>, VcsError> {
    if remote.host.eq_ignore_ascii_case("example.com")
        || std::env::var_os("FLM_DISABLE_NETWORK_SSH_CLONE").is_some()
    {
        return Ok(BTreeMap::new());
    }
    let key_guard = if pem_bytes.is_empty() {
        None
    } else {
        Some(ScrubbedKeyFileGuard::create(pem_bytes)?)
    };
    let clone_parent = tempfile::Builder::new()
        .prefix("flm-ssh-clone-")
        .tempdir()
        .map_err(|err| {
            VcsError::BoxVfsError(flm_box::BoxError::IoError {
                path: remote.to_scp_string(),
                detail: format!("failed creating temporary SSH clone dir: {err}"),
            })
        })?;
    set_restrictive_dir_permissions(clone_parent.path());
    let clone_tmp = clone_parent.path().join("work");

    let mut cmd = std::process::Command::new("git");
    cmd.args([
        "clone",
        "--depth",
        "1",
        "--",
        &remote.to_canonical_ssh_uri(),
    ])
    .arg(&clone_tmp)
    .env("GIT_TERMINAL_PROMPT", "0");

    if let Some(ssh_cmd) = build_strict_git_ssh_command(key_guard.as_ref(), remote.port)? {
        cmd.env("GIT_SSH_COMMAND", ssh_cmd);
    }

    let output = cmd.output().map_err(|err| {
        VcsError::BoxVfsError(flm_box::BoxError::IoError {
            path: remote.to_scp_string(),
            detail: format!("failed spawning host git clone: {err}"),
        })
    })?;

    if !output.status.success() {
        return Err(VcsError::InvalidOperation {
            detail: format!(
                "host SSH git clone failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ),
        });
    }

    let mut collected = BTreeMap::new();
    collect_directory_files(&clone_tmp, &clone_tmp, &mut collected)
        .map_err(|detail| VcsError::InvalidOperation { detail })?;
    Ok(collected)
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn try_host_git_ssh_clone(
    _remote: &SshGitRemoteUrl,
    _pem_bytes: &[u8],
) -> Result<BTreeMap<String, Vec<u8>>, VcsError> {
    Err(VcsError::InvalidOperation {
        detail: "host SSH git clone subprocesses are unsupported on wasm32".to_owned(),
    })
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn try_host_git_ssh_push(
    remote: &SshGitRemoteUrl,
    pem_bytes: &[u8],
    files: &BTreeMap<String, Vec<u8>>,
    commit_message: &str,
) -> Result<(), VcsError> {
    let key_guard = if pem_bytes.is_empty() {
        None
    } else {
        Some(ScrubbedKeyFileGuard::create(pem_bytes)?)
    };
    let push_tmp = tempfile::Builder::new()
        .prefix("flm-ssh-push-")
        .tempdir()
        .map_err(|err| {
            VcsError::BoxVfsError(flm_box::BoxError::IoError {
                path: remote.to_scp_string(),
                detail: format!("failed creating temporary SSH push dir: {err}"),
            })
        })?;
    set_restrictive_dir_permissions(push_tmp.path());

    run_host_git_push_in_dir(
        push_tmp.path(),
        remote,
        key_guard.as_ref(),
        files,
        commit_message,
    )
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn try_host_git_ssh_push(
    _remote: &SshGitRemoteUrl,
    _pem_bytes: &[u8],
    _files: &BTreeMap<String, Vec<u8>>,
    _commit_message: &str,
) -> Result<(), VcsError> {
    Err(VcsError::InvalidOperation {
        detail: "host SSH git push subprocesses are unsupported on wasm32".to_owned(),
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn run_host_git_push_in_dir(
    push_tmp: &Path,
    remote: &SshGitRemoteUrl,
    key_guard: Option<&ScrubbedKeyFileGuard>,
    files: &BTreeMap<String, Vec<u8>>,
    commit_message: &str,
) -> Result<(), VcsError> {
    for (rel, bytes) in files {
        let valid_rel = crate::git_clone::validate_remote_relative_path(rel)?;
        let dst = push_tmp.join(valid_rel.trim_start_matches('/'));
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent).map_err(|err| {
                VcsError::BoxVfsError(flm_box::BoxError::IoError {
                    path: parent.display().to_string(),
                    detail: err.to_string(),
                })
            })?;
        }
        std::fs::write(&dst, bytes).map_err(|err| {
            VcsError::BoxVfsError(flm_box::BoxError::IoError {
                path: dst.display().to_string(),
                detail: err.to_string(),
            })
        })?;
    }

    for step_args in [
        &["init", "-q", "-b", "main"][..],
        &["config", "user.name", crate::store::GIT_DEFAULT_AUTHOR_NAME][..],
        &[
            "config",
            "user.email",
            crate::store::GIT_DEFAULT_AUTHOR_EMAIL,
        ][..],
        &["add", "-A"][..],
        &["commit", "-q", "--allow-empty", "-m", commit_message][..],
    ] {
        let out = std::process::Command::new("git")
            .current_dir(push_tmp)
            .args(step_args)
            .output()
            .map_err(|err| {
                VcsError::BoxVfsError(flm_box::BoxError::IoError {
                    path: push_tmp.display().to_string(),
                    detail: format!("failed running git init/commit for push: {err}"),
                })
            })?;
        if !out.status.success() {
            return Err(VcsError::InvalidOperation {
                detail: format!(
                    "git staging before SSH push failed: {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                ),
            });
        }
    }

    let mut cmd = std::process::Command::new("git");
    cmd.current_dir(push_tmp)
        .args([
            "push",
            "--",
            &remote.to_canonical_ssh_uri(),
            "HEAD:refs/heads/main",
        ])
        .env("GIT_TERMINAL_PROMPT", "0");

    if let Some(ssh_cmd) = build_strict_git_ssh_command(key_guard, remote.port)? {
        cmd.env("GIT_SSH_COMMAND", ssh_cmd);
    }

    let output = cmd.output().map_err(|err| {
        VcsError::BoxVfsError(flm_box::BoxError::IoError {
            path: remote.to_scp_string(),
            detail: format!("failed spawning host git push: {err}"),
        })
    })?;
    if !output.status.success() {
        return Err(VcsError::InvalidOperation {
            detail: format!(
                "host SSH git push failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ),
        });
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn collect_directory_files(
    root: &Path,
    current: &Path,
    out: &mut BTreeMap<String, Vec<u8>>,
) -> Result<(), String> {
    let mut cumulative_bytes = 0usize;
    collect_directory_files_bounded(root, current, 0, &mut cumulative_bytes, out)
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_directory_files_bounded(
    root: &Path,
    current: &Path,
    depth: usize,
    cumulative_bytes: &mut usize,
    out: &mut BTreeMap<String, Vec<u8>>,
) -> Result<(), String> {
    if depth > crate::git_clone::MAX_REMOTE_PATH_DEPTH {
        return Err(format!(
            "cloned directory tree depth {depth} exceeds max {}",
            crate::git_clone::MAX_REMOTE_PATH_DEPTH
        ));
    }
    let entries = match std::fs::read_dir(current) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::debug!(path = %current.display(), error = %err, "read_dir failed during collect_directory_files");
            return Ok(());
        }
    };
    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::debug!(error = %err, "dir entry error during collect_directory_files");
                continue;
            }
        };
        let path = entry.path();
        if let Some(name) = path.file_name().and_then(|n| n.to_str())
            && jj_tree_sync::is_forbidden_vcs_path_segment(name)
        {
            if depth == 0 && name == ".git" {
                continue;
            }
            return Err(format!(
                "unsafe VCS metadata entry '{name}' in remote clone"
            ));
        }
        let ft = entry
            .file_type()
            .map_err(|e| format!("failed reading file type for '{}': {e}", path.display()))?;
        if ft.is_symlink() {
            continue;
        }
        if ft.is_dir() {
            collect_directory_files_bounded(root, &path, depth + 1, cumulative_bytes, out)?;
        } else if ft.is_file() {
            if out.len() >= crate::git_clone::MAX_REMOTE_REPO_FILES {
                return Err(format!(
                    "remote clone file count exceeds max {}",
                    crate::git_clone::MAX_REMOTE_REPO_FILES
                ));
            }
            let meta = entry
                .metadata()
                .map_err(|e| format!("failed reading metadata for '{}': {e}", path.display()))?;
            let file_len = usize::try_from(meta.len())
                .map_err(|e| format!("remote file '{}' size overflow: {e}", path.display()))?;
            *cumulative_bytes = cumulative_bytes
                .checked_add(file_len)
                .filter(|&sum| sum <= crate::git_clone::MAX_REMOTE_REPO_TOTAL_BYTES)
                .ok_or_else(|| {
                    format!(
                        "remote clone unpacked size exceeds max {} bytes",
                        crate::git_clone::MAX_REMOTE_REPO_TOTAL_BYTES
                    )
                })?;
            if let (Ok(rel), Ok(bytes)) = (path.strip_prefix(root), std::fs::read(&path)) {
                let rel_norm = rel.to_string_lossy().replace('\\', "/");
                let _valid = crate::git_clone::validate_remote_relative_path(&rel_norm)
                    .map_err(|e| e.to_string())?;
                let _prev = out.insert(rel_norm, bytes);
            }
        }
    }
    Ok(())
}

pub(crate) fn extract_wire_bytes_from_openssh_pub_line(pub_line: &str) -> Option<Vec<u8>> {
    use base64::Engine as _;
    let mut parts = pub_line.split_whitespace();
    let key_type = parts.next()?;
    let b64 = parts.next()?;
    let wire = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_or_else(
            |err| {
                tracing::trace!(error = %err, "invalid base64 in OpenSSH public key line");
                None
            },
            Some,
        )?;
    let mut cur = 0usize;
    let wire_key_type = read_ssh_bytes(&wire, &mut cur)?;
    let wire_key_body = read_ssh_bytes(&wire, &mut cur)?;
    if wire_key_type != key_type.as_bytes() || wire_key_body.is_empty() {
        return None;
    }
    if key_type == "ssh-ed25519" && wire_key_body.len() != 32 {
        return None;
    }
    Some(wire)
}

pub(crate) fn build_openssh_ed25519_pub_wire(pub_bytes_32: &[u8]) -> Vec<u8> {
    let key_type = b"ssh-ed25519";
    let key_slice = pub_bytes_32.get(..32).unwrap_or(pub_bytes_32);
    let mut out = Vec::with_capacity(4 + key_type.len() + 4 + 32);
    out.extend_from_slice(&(u32::try_from(key_type.len()).unwrap_or(11)).to_be_bytes());
    out.extend_from_slice(key_type);
    out.extend_from_slice(&(u32::try_from(key_slice.len()).unwrap_or(32)).to_be_bytes());
    out.extend_from_slice(key_slice);
    out
}

pub(crate) fn build_openssh_ed25519_private_key_pem(
    secret_seed_32: &[u8],
    pub_bytes_32: &[u8],
    comment: &str,
) -> String {
    use base64::Engine as _;
    let seed_slice = secret_seed_32.get(..32).unwrap_or(secret_seed_32);
    let pub_slice = pub_bytes_32.get(..32).unwrap_or(pub_bytes_32);
    let mut priv_bytes_64 = Vec::with_capacity(64);
    priv_bytes_64.extend_from_slice(seed_slice);
    priv_bytes_64.extend_from_slice(pub_slice);

    let mut blob = Vec::with_capacity(256);
    blob.extend_from_slice(b"openssh-key-v1\0");
    for s in [b"none".as_slice(), b"none".as_slice(), b"".as_slice()] {
        write_ssh_bytes(&mut blob, s);
    }
    blob.extend_from_slice(&1u32.to_be_bytes());
    let pub_wire = build_openssh_ed25519_pub_wire(pub_slice);
    write_ssh_bytes(&mut blob, &pub_wire);

    let checkint: u32 = 0x5a5a_3333;
    let mut priv_blob = Vec::with_capacity(128);
    priv_blob.extend_from_slice(&checkint.to_be_bytes());
    priv_blob.extend_from_slice(&checkint.to_be_bytes());
    write_ssh_bytes(&mut priv_blob, b"ssh-ed25519");
    write_ssh_bytes(&mut priv_blob, pub_slice);
    write_ssh_bytes(&mut priv_blob, &priv_bytes_64);
    write_ssh_bytes(&mut priv_blob, comment.as_bytes());

    let pad_len = 8 - (priv_blob.len() % 8);
    for pad_byte in (1u8..=7u8).take(if pad_len < 8 { pad_len } else { 0 }) {
        priv_blob.push(pad_byte);
    }
    write_ssh_bytes(&mut blob, &priv_blob);

    let mut b64 = base64::engine::general_purpose::STANDARD.encode(&blob);
    priv_bytes_64.zeroize();
    priv_blob.zeroize();
    blob.zeroize();
    let mut pem = String::from("-----BEGIN OPENSSH PRIVATE KEY-----\n");
    for chunk in b64.as_bytes().chunks(70) {
        match std::str::from_utf8(chunk) {
            Ok(line) => {
                pem.push_str(line);
                pem.push('\n');
            }
            Err(err) => {
                tracing::debug!(error = %err, "non-utf8 chunk in base64 pem encoding");
            }
        }
    }
    b64.zeroize();
    pem.push_str("-----END OPENSSH PRIVATE KEY-----\n");
    pem
}

pub(crate) fn extract_openssh_pubkey_from_private_pem(
    trimmed_pem: &str,
) -> Option<(SshKeyAlgorithm, Vec<u8>, String)> {
    const AUTH_MAGIC: &[u8] = b"openssh-key-v1\0";
    use base64::Engine as _;
    let b64_body = zeroize::Zeroizing::new(
        trimmed_pem
            .lines()
            .map(str::trim)
            .filter(|t| {
                !t.starts_with("-----BEGIN ") && !t.starts_with("-----END ") && !t.is_empty()
            })
            .collect::<String>(),
    );
    let raw = zeroize::Zeroizing::new(
        base64::engine::general_purpose::STANDARD
            .decode(b64_body.as_bytes())
            .map_or_else(
                |err| {
                    tracing::debug!(error = %err, "invalid base64 in OpenSSH private key PEM");
                    None
                },
                Some,
            )?,
    );
    if !raw.starts_with(AUTH_MAGIC) {
        return None;
    }
    let mut cursor = AUTH_MAGIC.len();
    let _ciphername = read_ssh_bytes(&raw, &mut cursor)?;
    let _kdfname = read_ssh_bytes(&raw, &mut cursor)?;
    let _kdfoptions = read_ssh_bytes(&raw, &mut cursor)?;
    if crate::ssh_transport_pack::read_u32_be(&raw, &mut cursor)? == 0 {
        return None;
    }
    let pub_wire = read_ssh_bytes(&raw, &mut cursor)?.to_vec();
    let mut pub_cursor = 0usize;
    let key_type_str =
        std::str::from_utf8(read_ssh_bytes(&pub_wire, &mut pub_cursor)?).unwrap_or("ssh-ed25519");
    let algo = if key_type_str.starts_with("ecdsa-") {
        SshKeyAlgorithm::EcdsaNistp256
    } else if key_type_str.starts_with("ssh-rsa") || key_type_str.starts_with("rsa-") {
        SshKeyAlgorithm::RsaSha2_256
    } else {
        SshKeyAlgorithm::Ed25519
    };

    let mut comment = String::new();
    if let Some(priv_wire) = read_ssh_bytes(&raw, &mut cursor)
        && priv_wire.len() > 8
    {
        let mut pcur = 8usize;
        if let (Some(_), Some(_), Some(_), Some(c_bytes)) = (
            read_ssh_bytes(priv_wire, &mut pcur),
            read_ssh_bytes(priv_wire, &mut pcur),
            read_ssh_bytes(priv_wire, &mut pcur),
            read_ssh_bytes(priv_wire, &mut pcur),
        ) && let Ok(c_str) = std::str::from_utf8(c_bytes)
        {
            c_str.clone_into(&mut comment);
        }
    }
    Some((algo, pub_wire, comment))
}

pub(crate) fn detect_private_key_algorithm(trimmed_pem: &str) -> Result<SshKeyAlgorithm, VcsError> {
    if !trimmed_pem.contains("-----END ") {
        return Err(VcsError::InvalidOperation {
            detail: "invalid SSH private key: missing PEM footer ('-----END ...-----')".to_owned(),
        });
    }
    if let Some((algo, _, _)) = extract_openssh_pubkey_from_private_pem(trimmed_pem) {
        return Ok(algo);
    }
    if trimmed_pem.starts_with(PEM_OPENSSH_PRIVATE_KEY_HEADER)
        || trimmed_pem.starts_with(PEM_PKCS8_PRIVATE_KEY_HEADER)
    {
        if trimmed_pem.contains("ecdsa-sha2-nistp256") {
            Ok(SshKeyAlgorithm::EcdsaNistp256)
        } else if trimmed_pem.contains("ssh-rsa") || trimmed_pem.contains("rsa-sha2") {
            Ok(SshKeyAlgorithm::RsaSha2_256)
        } else {
            Ok(SshKeyAlgorithm::Ed25519)
        }
    } else if trimmed_pem.starts_with(PEM_EC_PRIVATE_KEY_HEADER) {
        Ok(SshKeyAlgorithm::EcdsaNistp256)
    } else if trimmed_pem.starts_with(PEM_RSA_PRIVATE_KEY_HEADER) {
        Ok(SshKeyAlgorithm::RsaSha2_256)
    } else {
        Err(VcsError::InvalidOperation { detail: "unsupported SSH private key header: expected '-----BEGIN OPENSSH PRIVATE KEY-----' or PKCS#8 '-----BEGIN PRIVATE KEY-----'".to_owned() })
    }
}

pub(crate) fn write_restricted_key_file(path: &Path, bytes: &[u8]) -> Result<(), VcsError> {
    #[cfg(unix)]
    {
        use std::{
            io::Write as _,
            os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _},
        };
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(path)
            .map_err(|err| {
                VcsError::BoxVfsError(flm_box::BoxError::IoError {
                    path: path.display().to_string(),
                    detail: format!("failed opening restricted SSH key file: {err}"),
                })
            })?;
        file.write_all(bytes).map_err(|err| {
            VcsError::BoxVfsError(flm_box::BoxError::IoError {
                path: path.display().to_string(),
                detail: format!("failed writing SSH key file: {err}"),
            })
        })?;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).map_err(|err| {
            VcsError::BoxVfsError(flm_box::BoxError::IoError {
                path: path.display().to_string(),
                detail: format!("failed setting 0600 permissions on SSH key file: {err}"),
            })
        })?;
    }
    #[cfg(not(unix))]
    {
        std::fs::write(path, bytes).map_err(|err| {
            VcsError::BoxVfsError(flm_box::BoxError::IoError {
                path: path.display().to_string(),
                detail: format!("failed writing SSH key file: {err}"),
            })
        })?;
    }
    Ok(())
}

#[cfg(unix)]
pub(crate) fn set_restrictive_dir_permissions(dir: &Path) {
    use std::os::unix::fs::PermissionsExt;
    if let Err(err) = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)) {
        tracing::warn!(dir = %dir.display(), error = %err, "Failed setting 0700 permissions on SSH vault directory");
    }
}

#[cfg(not(unix))]
pub(crate) const fn set_restrictive_dir_permissions(_dir: &Path) {}

pub(crate) fn scrub_and_remove_file(path: &Path) {
    match std::fs::metadata(path) {
        Ok(meta) => {
            let len = usize::try_from(meta.len()).unwrap_or(128).max(64);
            if let Err(err) = std::fs::write(path, vec![0u8; len]) {
                tracing::debug!(path = %path.display(), error = %err, "Failed scrubbing file before removal");
            }
        }
        Err(err) => {
            tracing::trace!(path = %path.display(), error = %err, "metadata query on file to scrub failed");
        }
    }
    if let Err(err) = std::fs::remove_file(path) {
        tracing::debug!(path = %path.display(), error = %err, "Failed removing scrubbed file");
    }
}

pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    hex::encode(bytes)
}
