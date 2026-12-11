//! `known_hosts` Ed25519 verification (`@revoked` pre-scan, `[host]:port` pinning, and HMAC-SHA1 hashed entries).

use crate::{
    ssh_transport::SshTransportError, ssh_transport_pack::read_wire_bytes,
    ssh_url::DEFAULT_SSH_PORT,
};

const ENV_HOME: &str = "HOME";
const ENV_USERPROFILE: &str = "USERPROFILE";
#[cfg(windows)]
const ENV_PROGRAM_DATA: &str = "ProgramData";
const USER_SSH_DIR: &str = ".ssh";
const KNOWN_HOSTS_FILENAME: &str = "known_hosts";
#[cfg(windows)]
const WINDOWS_SYS_SSH_DIR: &str = "ssh";
#[cfg(windows)]
const SYS_KNOWN_HOSTS_FILENAME: &str = "ssh_known_hosts";
#[cfg(not(windows))]
const UNIX_SYS_KNOWN_HOSTS_PATH: &str = "/etc/ssh/ssh_known_hosts";

pub(crate) fn verify_known_host_ed25519(
    connected_host: &str,
    connected_port: u16,
    verified_host_pubkey: &[u8; 32],
    expected_host_pubkey: Option<[u8; 32]>,
) -> Result<(), SshTransportError> {
    let mut candidate_files: Vec<std::path::PathBuf> = Vec::new();
    for env_key in [ENV_HOME, ENV_USERPROFILE] {
        if let Some(home) = std::env::var_os(env_key).filter(|v| !v.is_empty()) {
            let path = std::path::PathBuf::from(home)
                .join(USER_SSH_DIR)
                .join(KNOWN_HOSTS_FILENAME);
            if !candidate_files.contains(&path) {
                candidate_files.push(path);
            }
        }
    }
    #[cfg(windows)]
    if let Some(program_data) = std::env::var_os(ENV_PROGRAM_DATA).filter(|v| !v.is_empty()) {
        candidate_files.push(
            std::path::PathBuf::from(program_data)
                .join(WINDOWS_SYS_SSH_DIR)
                .join(SYS_KNOWN_HOSTS_FILENAME),
        );
    }
    #[cfg(not(windows))]
    candidate_files.push(std::path::PathBuf::from(UNIX_SYS_KNOWN_HOSTS_PATH));

    let mut loaded_contents = Vec::new();
    for path in candidate_files {
        match std::fs::read_to_string(&path) {
            Ok(text) => loaded_contents.push(text),
            Err(err) => {
                tracing::trace!(path = %path.display(), error = %err, "known_hosts file not readable");
            }
        }
    }
    let refs: Vec<&str> = loaded_contents.iter().map(String::as_str).collect();
    verify_known_host_ed25519_against_sources(
        connected_host,
        connected_port,
        verified_host_pubkey,
        expected_host_pubkey,
        &refs,
    )
}

pub(crate) fn verify_known_host_ed25519_against_sources(
    connected_host: &str,
    connected_port: u16,
    verified_host_pubkey: &[u8; 32],
    expected_host_pubkey: Option<[u8; 32]>,
    known_hosts_contents: &[&str],
) -> Result<(), SshTransportError> {
    let clean_host = crate::ssh_url::canonicalize_ssh_host(connected_host);
    let host_label = if connected_port == DEFAULT_SSH_PORT && !clean_host.contains(':') {
        clean_host.clone()
    } else {
        format!("[{clean_host}]:{connected_port}")
    };

    // Pass 1: Scan ALL `known_hosts` files and lines for `@revoked` FIRST so a revoked key
    // can never be accepted by an earlier line or a stale pin.
    for content in known_hosts_contents {
        for raw_line in content.lines() {
            let line = raw_line.trim();
            let Some(after_marker) = line.strip_prefix("@revoked") else {
                continue;
            };
            if !after_marker.starts_with(char::is_whitespace) {
                continue;
            }
            let mut parts = after_marker.split_whitespace();
            let (Some(_hosts_spec), Some(key_type), Some(key_b64)) =
                (parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            if key_type == "ssh-ed25519"
                && decode_known_hosts_ed25519_b64(key_b64) == Some(*verified_host_pubkey)
            {
                return Err(SshTransportError::HostKeyMismatch { host: host_label });
            }
        }
    }

    if let Some(pinned) = expected_host_pubkey {
        if *verified_host_pubkey == pinned {
            return Ok(());
        }
        return Err(SshTransportError::HostKeyMismatch { host: host_label });
    }

    let lower_host = clean_host.to_ascii_lowercase();
    let bracketed_host_port = format!("[{lower_host}]:{connected_port}");
    let mut saw_host_ed25519_entry = false;

    for content in known_hosts_contents {
        for raw_line in content.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with('@') {
                continue;
            }
            let mut parts = line.split_whitespace();
            let (Some(hosts_spec), Some(key_type), Some(key_b64)) =
                (parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            if key_type != "ssh-ed25519" {
                continue;
            }
            if !known_hosts_field_matches(
                hosts_spec,
                &lower_host,
                &bracketed_host_port,
                connected_port,
            ) {
                continue;
            }
            let Some(entry_pub) = decode_known_hosts_ed25519_b64(key_b64) else {
                continue;
            };
            saw_host_ed25519_entry = true;
            if entry_pub == *verified_host_pubkey {
                return Ok(());
            }
        }
    }

    if saw_host_ed25519_entry {
        Err(SshTransportError::HostKeyMismatch { host: host_label })
    } else {
        Err(SshTransportError::UnknownHostKey { host: host_label })
    }
}

fn known_hosts_field_matches(
    hosts_spec: &str,
    lower_host: &str,
    bracketed_host_port: &str,
    port: u16,
) -> bool {
    use base64::Engine as _;
    if let Some(rest) = hosts_spec.strip_prefix("|1|") {
        let Some((salt_b64, mac_b64)) = rest.split_once('|') else {
            return false;
        };
        let (Ok(salt), Ok(expected_mac)) = (
            base64::engine::general_purpose::STANDARD.decode(salt_b64),
            base64::engine::general_purpose::STANDARD.decode(mac_b64),
        ) else {
            return false;
        };
        let key = ring::hmac::Key::new(ring::hmac::HMAC_SHA1_FOR_LEGACY_USE_ONLY, &salt);
        if port == DEFAULT_SSH_PORT
            && matches!(
                ring::hmac::verify(&key, lower_host.as_bytes(), &expected_mac),
                Ok(())
            )
        {
            return true;
        }
        return matches!(
            ring::hmac::verify(&key, bracketed_host_port.as_bytes(), &expected_mac),
            Ok(())
        );
    }

    let mut matched = false;
    for pat in hosts_spec.split(',') {
        let negated = pat.starts_with('!');
        let clean = pat.trim_start_matches('!').trim();
        let token_matches = if let Some(after_open) = clean.strip_prefix('[') {
            if let Some((inside, tail)) = after_open.split_once(']') {
                let canon_inside = crate::ssh_url::canonicalize_ssh_host_lower(inside);
                if let Some(p_str) = tail.strip_prefix(':') {
                    format!("[{canon_inside}]:{p_str}") == bracketed_host_port
                } else {
                    tail.is_empty() && port == DEFAULT_SSH_PORT && canon_inside == lower_host
                }
            } else {
                false
            }
        } else {
            port == DEFAULT_SSH_PORT
                && crate::ssh_url::canonicalize_ssh_host_lower(clean) == lower_host
        };
        if token_matches {
            if negated {
                return false;
            }
            matched = true;
        }
    }
    matched
}

fn decode_known_hosts_ed25519_b64(key_b64: &str) -> Option<[u8; 32]> {
    use base64::Engine as _;
    let wire = match base64::engine::general_purpose::STANDARD.decode(key_b64) {
        Ok(bytes) => bytes,
        Err(err) => {
            tracing::trace!(error = %err, "Invalid base64 in known_hosts ssh-ed25519 entry");
            return None;
        }
    };
    let mut cur = 0usize;
    let algo = read_wire_bytes(&wire, &mut cur)?;
    if algo != b"ssh-ed25519" {
        return None;
    }
    let pk = read_wire_bytes(&wire, &mut cur)?;
    if pk.len() != 32 {
        return None;
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(pk);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_ed25519_b64(pk: &[u8; 32]) -> String {
        use base64::Engine as _;
        let mut wire = Vec::new();
        wire.extend_from_slice(&11u32.to_be_bytes());
        wire.extend_from_slice(b"ssh-ed25519");
        wire.extend_from_slice(&32u32.to_be_bytes());
        wire.extend_from_slice(pk);
        base64::engine::general_purpose::STANDARD.encode(wire)
    }

    #[test]
    fn revoked_marker_in_later_file_overrides_earlier_match_and_alt_port_443_verifies_connected_host()
     {
        let pk_a = [0x11u8; 32];
        let b64_a = encode_ed25519_b64(&pk_a);
        let file_1 = format!("github.com ssh-ed25519 {b64_a}\n");
        let file_2 = format!("@revoked * ssh-ed25519 {b64_a}\n");
        let res = verify_known_host_ed25519_against_sources(
            "github.com",
            22,
            &pk_a,
            None,
            &[&file_1, &file_2],
        );
        assert!(matches!(
            res,
            Err(SshTransportError::HostKeyMismatch { .. })
        ));

        // When connected to fallback `ssh.github.com:443`, `github.com` port-22 entry must NOT match,
        // whereas `[ssh.github.com]:443` MUST match!
        let alt_miss = verify_known_host_ed25519_against_sources(
            "ssh.github.com",
            443,
            &pk_a,
            None,
            &[&file_1],
        );
        assert!(matches!(
            alt_miss,
            Err(SshTransportError::UnknownHostKey { .. })
        ));

        let alt_file = format!("[ssh.github.com]:443 ssh-ed25519 {b64_a}\n");
        let alt_ok = verify_known_host_ed25519_against_sources(
            "ssh.github.com",
            443,
            &pk_a,
            None,
            &[&alt_file],
        );
        assert!(matches!(alt_ok, Ok(())));

        // Non-canonical IPv6 (`[0:0:0:0:0:0:0:1]:2222`) & trailing-dot (`github.com.`) must match canonical host!
        let v6_file = format!("[0:0:0:0:0:0:0:1]:2222 ssh-ed25519 {b64_a}\n");
        assert!(matches!(
            verify_known_host_ed25519_against_sources("::1", 2222, &pk_a, None, &[&v6_file]),
            Ok(())
        ));
        let dot_file = format!("github.com. ssh-ed25519 {b64_a}\n");
        assert!(matches!(
            verify_known_host_ed25519_against_sources("github.com", 22, &pk_a, None, &[&dot_file]),
            Ok(())
        ));

        // Verify `:443` fallback uses `alt_pin` when `github.com:22` falls back to `ssh.github.com:443`!
        let gh_remote = crate::ssh::SshGitRemoteUrl::parse("git@github.com:org/repo.git")
            .expect("parse github remote");
        let pin_22 = [0x22u8; 32];
        let pin_443 = [0x44u8; 32];
        assert_eq!(
            crate::ssh_transport::select_effective_host_pin(
                &gh_remote,
                "ssh.github.com",
                443,
                Some(pin_22),
                Some(pin_443)
            ),
            Some(pin_443)
        );
    }
}
