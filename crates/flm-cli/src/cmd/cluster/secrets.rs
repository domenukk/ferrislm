//! Local `0600` secret-file (`agent.local.toml`) persistence and resolution for paired cluster peers (`SEC-04`).

#![forbid(unsafe_code)]

use std::path::Path;

use flm_common::{Error, Result};
use flm_config::{
    FlmConfig, mcp::McpTransportConfig, placement::ClusterPeerConfig, secrets::SecretRef,
};

#[cfg(unix)]
use super::FERRISLM_DIR_NAME;
use super::{AGENT_LOCAL_TOML_FILENAME, ENV_PEER_TOKEN_PREFIX, FLM_DIR_NAME};

pub(super) fn peer_secret_env_var_name(peer_name: &str) -> String {
    let env_suffix: String = peer_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect();
    format!("{ENV_PEER_TOKEN_PREFIX}{env_suffix}")
}

fn escape_toml_basic_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(unix)]
fn verify_safe_secret_parent_dir(parent: &Path) -> Result<()> {
    use std::os::unix::fs::MetadataExt as _;

    let meta = std::fs::symlink_metadata(parent).map_err(Error::Io)?;
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "refusing to access secret directory '{}' because it is a symlink or not a directory",
                parent.display()
            ),
        )));
    }
    let euid = rustix::process::geteuid().as_raw();
    if meta.uid() != euid {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!(
                "secret directory '{}' is owned by uid {}, expected effective uid {euid}",
                parent.display(),
                meta.uid()
            ),
        )));
    }
    Ok(())
}

#[cfg(not(unix))]
fn verify_safe_secret_parent_dir(parent: &Path) -> Result<()> {
    let meta = std::fs::symlink_metadata(parent).map_err(Error::Io)?;
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "refusing to access secret directory '{}' because it is a symlink or not a directory",
                parent.display()
            ),
        )));
    }
    Ok(())
}

fn verify_safe_existing_secret_file(path: &Path) -> Result<bool> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(Error::Io(err)),
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "refusing to access secret file '{}' because it is a symlink or non-regular file",
                path.display()
            ),
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if meta.nlink() != 1 {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!(
                    "refusing to access hard-linked secret file '{}' (nlink={})",
                    path.display(),
                    meta.nlink()
                ),
            )));
        }
        let euid = rustix::process::geteuid().as_raw();
        if meta.uid() != euid {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!(
                    "secret file '{}' is owned by uid {}, expected effective uid {euid}",
                    path.display(),
                    meta.uid()
                ),
            )));
        }
    }
    Ok(true)
}

fn read_verified_secret_file_to_string(path: &Path) -> Result<Option<String>> {
    use std::io::Read as _;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && parent.exists()
    {
        verify_safe_secret_parent_dir(parent)?;
    }
    if !verify_safe_existing_secret_file(path)? {
        return Ok(None);
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let file = opts.open(path).map_err(Error::Io)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let fd_meta = file.metadata().map_err(Error::Io)?;
        if !fd_meta.file_type().is_file()
            || fd_meta.nlink() != 1
            || fd_meta.uid() != rustix::process::geteuid().as_raw()
        {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!(
                    "secret file '{}' failed post-open nlink/owner verification",
                    path.display()
                ),
            )));
        }
    }
    let mut out = String::new();
    std::io::BufReader::new(file)
        .read_to_string(&mut out)
        .map_err(Error::Io)?;
    Ok(Some(out))
}

fn generate_atomic_tmp_suffix() -> Result<String> {
    use ring::rand::{SecureRandom as _, SystemRandom};
    let mut raw = [0u8; 8];
    SystemRandom::new().fill(&mut raw).map_err(|_unspecified| {
        Error::Io(std::io::Error::other(
            "OS CSPRNG failed generating atomic secret temp filename",
        ))
    })?;
    Ok(hex::encode(raw))
}

pub(crate) fn write_secret_file_0600(path: &Path, body: &str) -> Result<()> {
    use std::io::Write as _;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if !parent.exists() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt as _;
            let mut db = std::fs::DirBuilder::new();
            db.recursive(true).mode(0o700);
            db.create(parent).map_err(Error::Io)?;
        }
        #[cfg(not(unix))]
        {
            std::fs::create_dir_all(parent).map_err(Error::Io)?;
        }
    }
    verify_safe_secret_parent_dir(parent)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        if parent
            .file_name()
            .is_some_and(|n| n == FLM_DIR_NAME || n == FERRISLM_DIR_NAME)
        {
            std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700))
                .map_err(Error::Io)?;
        }
    }
    let existed = verify_safe_existing_secret_file(path)?;
    tracing::trace!(path = %path.display(), existed, "verified target path before atomic secret write");

    let base_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(AGENT_LOCAL_TOML_FILENAME);
    let suffix = generate_atomic_tmp_suffix()?;
    let tmp_path = parent.join(format!(".{base_name}.tmp.{suffix}"));

    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    let write_res = (|| -> Result<()> {
        let mut file = opts.open(&tmp_path).map_err(Error::Io)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};
            file.set_permissions(std::fs::Permissions::from_mode(0o600))
                .map_err(Error::Io)?;
            let fd_meta = file.metadata().map_err(Error::Io)?;
            if fd_meta.nlink() != 1 {
                return Err(Error::Io(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "temporary secret file has unexpected hard link count",
                )));
            }
        }
        file.write_all(body.as_bytes()).map_err(Error::Io)?;
        file.sync_all().map_err(Error::Io)?;
        drop(file);
        std::fs::rename(&tmp_path, path).map_err(Error::Io)
    })();
    if write_res.is_err()
        && let Err(rm_err) = std::fs::remove_file(&tmp_path)
    {
        tracing::trace!(error = %rm_err, tmp = %tmp_path.display(), "cleaned up failed secret temp file");
    }
    write_res
}

pub(crate) fn upsert_secret_in_local_toml(
    local_path: &Path,
    env_var: &str,
    secret_val: &str,
) -> Result<()> {
    let existing = read_verified_secret_file_to_string(local_path)?.unwrap_or_else(String::new);
    let assignment = format!("{env_var} = {}", escape_toml_basic_string(secret_val));
    let mut lines: Vec<String> = existing.lines().map(str::to_owned).collect();
    let mut in_secrets = false;
    let mut secrets_header_idx = None;
    let mut replaced = false;
    for (idx, line) in lines.iter_mut().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            in_secrets = trimmed == "[secrets]";
            if in_secrets {
                secrets_header_idx = Some(idx);
            }
            continue;
        }
        if in_secrets
            && let Some((k, _)) = trimmed.split_once('=')
            && k.trim() == env_var
        {
            line.clone_from(&assignment);
            replaced = true;
            break;
        }
    }
    if !replaced {
        if let Some(hdr_idx) = secrets_header_idx {
            lines.insert(hdr_idx + 1, assignment);
        } else {
            if !lines.is_empty() && !lines.last().is_some_and(|l| l.trim().is_empty()) {
                lines.push(String::new());
            }
            lines.push("[secrets]".to_owned());
            lines.push(assignment);
        }
    }
    let mut body = lines.join("\n");
    body.push('\n');
    write_secret_file_0600(local_path, &body)
}

pub(super) fn persist_local_secret_in_workdir(
    workdir: &Path,
    env_var: &str,
    secret_val: &str,
) -> Result<()> {
    let preferred_path = workdir.join(FLM_DIR_NAME).join(AGENT_LOCAL_TOML_FILENAME);
    upsert_secret_in_local_toml(&preferred_path, env_var, secret_val)
}

pub(super) fn remove_local_secret_from_workdir(workdir: &Path, env_var: &str) -> Result<()> {
    for local_path in [
        workdir.join(FLM_DIR_NAME).join(AGENT_LOCAL_TOML_FILENAME),
        workdir.join(AGENT_LOCAL_TOML_FILENAME),
    ] {
        let Some(existing) = read_verified_secret_file_to_string(&local_path)? else {
            continue;
        };
        let mut out_lines = Vec::new();
        let mut in_secrets = false;
        for line in existing.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with('[') && trimmed.ends_with(']') {
                in_secrets = trimmed == "[secrets]";
                out_lines.push(line.to_owned());
                continue;
            }
            if in_secrets
                && let Some((k, _)) = trimmed.split_once('=')
                && k.trim() == env_var
            {
                continue;
            }
            out_lines.push(line.to_owned());
        }
        let mut body = out_lines.join("\n");
        if !body.is_empty() {
            body.push('\n');
        }
        write_secret_file_0600(&local_path, &body)?;
    }
    Ok(())
}

fn unescape_toml_basic_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') | None => out.push('\\'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
            }
        } else {
            out.push(ch);
        }
    }
    out
}

pub(super) fn read_local_secret_from_workdir(workdir: &Path, env_var: &str) -> Option<String> {
    for local_path in [
        workdir.join(FLM_DIR_NAME).join(AGENT_LOCAL_TOML_FILENAME),
        workdir.join(AGENT_LOCAL_TOML_FILENAME),
    ] {
        let raw = match read_verified_secret_file_to_string(&local_path) {
            Ok(Some(raw)) => raw,
            Ok(None) => continue,
            Err(err) => {
                tracing::warn!(error = %err, path = %local_path.display(), "rejected unsafe or unreadable local secret file");
                continue;
            }
        };
        let mut in_secrets = false;
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if trimmed.starts_with('[') && trimmed.ends_with(']') {
                in_secrets = trimmed == "[secrets]";
                continue;
            }
            if in_secrets
                && let Some((k, v)) = trimmed.split_once('=')
                && k.trim() == env_var
            {
                let v_trimmed = v.trim();
                let unquoted = if (v_trimmed.starts_with('"')
                    && v_trimmed.ends_with('"')
                    && v_trimmed.len() >= 2)
                    || (v_trimmed.starts_with('\'')
                        && v_trimmed.ends_with('\'')
                        && v_trimmed.len() >= 2)
                {
                    unescape_toml_basic_string(&v_trimmed[1..v_trimmed.len() - 1])
                } else {
                    unescape_toml_basic_string(v_trimmed)
                };
                if !unquoted.is_empty() {
                    return Some(unquoted);
                }
            }
        }
    }
    None
}

pub(super) fn resolve_peer_bearer_token(
    peer: &ClusterPeerConfig,
    config: &FlmConfig,
    workdir: &Path,
) -> Option<String> {
    if let Some(ref secret_ref) = peer.token_ref {
        match secret_ref.resolve() {
            Ok(Some(tok)) if !tok.trim().is_empty() => return Some(tok),
            Ok(_) => {}
            Err(err) => {
                tracing::debug!(
                    peer = %peer.name,
                    %err,
                    "Failed to resolve cluster peer token_ref from environment/keychain"
                );
            }
        }
        if let SecretRef::Env(var_name) = secret_ref
            && let Some(local_tok) = read_local_secret_from_workdir(workdir, var_name)
        {
            return Some(local_tok);
        }
    }
    let mcp_server_id = format!("node_{}", peer.name);
    if let Some(server) = config.mcp.servers.get(&mcp_server_id)
        && let McpTransportConfig::Http {
            auth_token: Some(tok),
            ..
        } = &server.transport
        && !tok.trim().is_empty()
    {
        return Some(tok.clone());
    }
    read_local_secret_from_workdir(workdir, &peer_secret_env_var_name(&peer.name))
}
