// verification-level: V5
//! Integration and `Gate R` verification tests for `L128.B.1`:
//! - Cryptographic `SSHv2` host signature (`_host_sig`) verification over exchange hash `H` (`ssh-ed25519`)
//! - Git Smart-HTTP (`info/refs?service=git-upload-pack` + `git-upload-pack`) negotiation & `HttpsSmartGitFallback`
//! - `JjWorkspaceEngine` `git_fetch` / `git_pull` / `git_push` and rejection of unreachable/non-Git remotes (no fake `README.md`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use flm_box::{BoxEnv, BoxVfs, InMemoryBoxVfs, execute_pipeline};
use flm_vcs::{
    GitSshTransportMode, GitSshTransportRouter, JjVcsBoxCommandHandler, JjWorkspaceEngine,
    SshGitRemoteUrl, SshKeyVault, SshTransportError, clone_repository_into_vfs,
    negotiate_smart_http_clone, parse_smart_http_info_refs, spawn_loopback_smart_http_git_server,
    spawn_loopback_ssh_git_upload_pack_server,
    spawn_loopback_ssh_git_upload_pack_server_with_tampered_host_sig,
};

#[test]
fn test_sshv2_host_signature_verification_rejects_tampered_kex_ecdh_reply()
-> Result<(), Box<dyn std::error::Error>> {
    let mut repo_files = BTreeMap::new();
    repo_files.insert(
        "src/lib.rs".to_owned(),
        b"pub fn verified_ssh() -> u32 { 42 }\n".to_vec(),
    );

    let vault = SshKeyVault::new();
    let entropy = b"l128-ed25519-test-entropy-seed-01";
    let key_meta = vault.generate_ed25519_keypair(
        "L128-Test-Key",
        vec!["127.0.0.1".to_owned()],
        entropy,
        1_758_900_000_000,
    )?;
    let client_pub = {
        use base64::Engine as _;
        let b64_part = key_meta
            .public_key_openssh
            .split_whitespace()
            .nth(1)
            .unwrap_or("");
        let pub_wire = base64::engine::general_purpose::STANDARD
            .decode(b64_part)
            .expect("valid base64 OpenSSH public key");
        assert!(pub_wire.len() >= 51);
        let mut pk = [0u8; 32];
        pk.copy_from_slice(&pub_wire[pub_wire.len() - 32..]);
        pk
    };

    // 1. Valid server signature must succeed
    let valid_addr = spawn_loopback_ssh_git_upload_pack_server(client_pub, &repo_files)?;
    let valid_remote = SshGitRemoteUrl::parse(&format!(
        "ssh://git@127.0.0.1:{}/ferrislm/verified-ssh.git",
        valid_addr.port()
    ))?;
    vault.set_transport_mode(GitSshTransportMode::InProcessPureRustSsh);
    vault.register_known_host(
        &format!("[127.0.0.1]:{}", valid_addr.port()),
        flm_vcs::ssh_transport::loopback_sshd_test_host_pubkey()?,
    );
    let (_used_meta, cloned_files) = vault.broker_ssh_clone(&valid_remote)?;
    assert_eq!(
        cloned_files.get("src/lib.rs").map(Vec::as_slice),
        Some(&b"pub fn verified_ssh() -> u32 { 42 }\n"[..])
    );

    // 2. Gate R: Server with 1-bit tampered `_host_sig` in `SSH_MSG_KEX_ECDH_REPLY` MUST be rejected
    let tampered_addr =
        spawn_loopback_ssh_git_upload_pack_server_with_tampered_host_sig(client_pub, &repo_files)?;
    let tampered_remote = SshGitRemoteUrl::parse(&format!(
        "ssh://git@127.0.0.1:{}/ferrislm/tampered-ssh.git",
        tampered_addr.port()
    ))?;
    let tampered_result = vault.broker_ssh_clone(&tampered_remote);
    assert!(
        tampered_result.is_err(),
        "Gate R: Tampered SSH_MSG_KEX_ECDH_REPLY host key signature MUST be rejected"
    );
    let err_msg = match tampered_result {
        Err(err) => err.to_string(),
        Ok(_) => String::new(),
    };
    assert!(
        err_msg.contains("invalid SSHv2 host key Ed25519 signature")
            || err_msg.contains("Ed25519 signature over exchange hash H"),
        "Expected typed host signature verification error, got: {err_msg}"
    );

    // Also verify `SshTransportError::InvalidHostKeySignature` Display formatting directly
    let typed_err = SshTransportError::InvalidHostKeySignature {
        detail: "1-bit signature flip".to_owned(),
    };
    assert!(typed_err.to_string().contains("1-bit signature flip"));

    Ok(())
}

#[test]
fn test_smart_http_git_clone_https_fallback_and_fetch_pull_push_roundtrip()
-> Result<(), Box<dyn std::error::Error>> {
    let mut initial_remote_files = BTreeMap::new();
    initial_remote_files.insert(
        "Cargo.toml".to_owned(),
        b"[package]\nname = \"smart-http-demo\"\n".to_vec(),
    );
    initial_remote_files.insert(
        "src/main.rs".to_owned(),
        b"fn main() { println!(\"v1\"); }\n".to_vec(),
    );

    // Spawn multi-request loopback Smart-HTTP Git server (`GET .../info/refs?service=git-upload-pack`,
    // `POST .../git-upload-pack`, `POST .../git-receive-pack`)
    let (http_addr, remote_state) =
        spawn_loopback_smart_http_git_server("ferrislm/smart-http-demo.git", initial_remote_files)?;
    let _loopback_guard =
        flm_vcs::git_smart_http::ScopedLoopbackTestGuard::allow_port(http_addr.port());
    let http_repo_url = format!(
        "http://127.0.0.1:{}/ferrislm/smart-http-demo.git",
        http_addr.port()
    );

    // 1. Direct Smart-HTTP clone negotiation (`GET /info/refs?service=git-upload-pack` + `POST /git-upload-pack`)
    let negotiated_files = negotiate_smart_http_clone(&http_repo_url, None)?;
    assert_eq!(
        negotiated_files.get("src/main.rs").map(Vec::as_slice),
        Some(&b"fn main() { println!(\"v1\"); }\n"[..])
    );

    // 2. Clone into BoxVfs via `clone_repository_into_vfs` over Smart-HTTP
    let vfs: Arc<dyn BoxVfs> = Arc::new(InMemoryBoxVfs::new("/workspace"));
    let summary =
        clone_repository_into_vfs(&http_repo_url, "/workspace/demo", Some("main"), vfs.clone())?;
    assert_eq!(summary.file_count, 2);
    assert!(vfs.exists("/workspace/demo/Cargo.toml"));
    assert!(vfs.exists("/workspace/demo/src/main.rs"));

    // 3. Mutate file in workspace and `git push` back to the Smart-HTTP server
    let engine = Arc::new(Mutex::new(JjWorkspaceEngine::new_box_vfs(
        vfs.clone(),
        "/workspace/demo",
    )?));
    {
        let eng_guard = engine.lock().map_err(|e| e.to_string())?;
        eng_guard.set_remote_url(&http_repo_url)?;
    }
    vfs.write_file(
        "/workspace/demo/src/main.rs",
        b"fn main() { println!(\"v2-pushed\"); }\n",
    )?;
    let handler = Arc::new(JjVcsBoxCommandHandler::new(engine));
    let mut env = BoxEnv::new("/workspace/demo").with_external_handler(handler);

    let commit_out = execute_pipeline("git commit -m \"Update to v2\"", vfs.as_ref(), &mut env)?;
    assert!(commit_out.is_success());

    let push_out = execute_pipeline("git push origin main", vfs.as_ref(), &mut env)?;
    assert!(push_out.is_success());

    // Verify the Smart-HTTP server received the pushed PACKv2 update
    let pushed_main = remote_state
        .lock()
        .map_err(|e| e.to_string())?
        .get("src/main.rs")
        .cloned();
    assert_eq!(
        pushed_main.as_deref(),
        Some(&b"fn main() { println!(\"v2-pushed\"); }\n"[..])
    );

    // 4. Simulate an upstream commit on the remote server and `git pull` it into the workspace
    {
        let mut server_files = remote_state.lock().map_err(|e| e.to_string())?;
        server_files.insert(
            "src/upstream.rs".to_owned(),
            b"pub const UPSTREAM: bool = true;\n".to_vec(),
        );
    }
    let pull_out = execute_pipeline("git pull origin main", vfs.as_ref(), &mut env)?;
    assert!(pull_out.is_success(), "pull failed: {pull_out:?}");
    assert_eq!(
        vfs.read_to_string("/workspace/demo/src/upstream.rs")?,
        "pub const UPSTREAM: bool = true;\n"
    );

    // 5. Verify `HttpsSmartGitFallback` mode and unreachable URL rejection
    verify_https_fallback_and_unreachable_rejection(http_addr.port(), &vfs)?;
    Ok(())
}

fn verify_https_fallback_and_unreachable_rejection(
    port: u16,
    vfs: &Arc<dyn BoxVfs>,
) -> Result<(), Box<dyn std::error::Error>> {
    let ssh_fallback_remote = SshGitRemoteUrl::parse(&format!(
        "ssh://git@127.0.0.1:{port}/ferrislm/smart-http-demo.git"
    ))?;
    let fallback_files = GitSshTransportMode::HttpsSmartGitFallback.route_clone(
        &ssh_fallback_remote,
        b"",
        |_r, _k| Ok(BTreeMap::new()),
    )?;
    assert!(fallback_files.is_some());
    if let Some(files) = fallback_files {
        assert!(files.contains_key("src/upstream.rs"));
    }

    let bad_clone = clone_repository_into_vfs(
        "http://127.0.0.1:9/nonexistent/not-a-git-repo.git",
        "/workspace/should-not-exist",
        None,
        Arc::clone(vfs),
    );
    assert!(
        bad_clone.is_err(),
        "Gate R: Cloning from an unreachable/non-Git URL must return Err instead of creating a fake README.md"
    );
    assert!(
        !vfs.exists("/workspace/should-not-exist/README.md"),
        "Gate R: Unreachable clone must NOT materialize a fake README.md"
    );

    assert!(parse_smart_http_info_refs(b"<html>404 Not Found</html>").is_err());
    Ok(())
}

#[test]
fn test_canonical_transport_mode_parsing_and_packv2_property_roundtrips()
-> Result<(), Box<dyn std::error::Error>> {
    use std::str::FromStr as _;

    use flm_vcs::{build_packv2_from_files, unpack_git_packv2_to_files};
    const TEST_PACK_COMMIT_MSG: &str = "test roundtrip pack";

    // 1. Canonical wire names must roundtrip through `as_str`, `FromStr`, `Display`, and `serde_json`
    for (mode, expected_wire) in [
        (
            GitSshTransportMode::AutoPlatformDefault,
            "auto_platform_default",
        ),
        (
            GitSshTransportMode::InProcessPureRustSsh,
            "in_process_pure_rust_ssh",
        ),
        (GitSshTransportMode::SystemSshBroker, "system_ssh_broker"),
        (
            GitSshTransportMode::HttpsSmartGitFallback,
            "https_smart_git_fallback",
        ),
    ] {
        assert_eq!(mode.as_str(), expected_wire);
        assert_eq!(mode.to_string(), expected_wire);
        assert_eq!(GitSshTransportMode::from_str(expected_wire)?, mode);
        let json = serde_json::to_string(&mode)?;
        assert_eq!(json, format!("\"{expected_wire}\""));
        let decoded: GitSshTransportMode = serde_json::from_str(&json)?;
        assert_eq!(decoded, mode);
    }

    // 2. Synonyms, abbreviations, and unknown strings MUST fail loudly (zero silent fallbacks)
    for invalid in [
        "",
        "rust",
        "in_process",
        "sandbox",
        "system",
        "host",
        "broker",
        "https",
        "web",
        "auto",
        "default",
    ] {
        assert!(
            GitSshTransportMode::from_str(invalid).is_err(),
            "Synonym or unknown transport mode '{invalid}' must be rejected"
        );
    }

    // 3. Property test: arbitrary multi-file trees across varying payload sizes (0 B .. 16 KiB)
    //    must roundtrip bit-identically through `build_packv2_from_files` -> `unpack_git_packv2_to_files`
    //    and any single-bit flip in header, object stream, or 20-byte SHA-1 trailer must fail!
    for case_idx in 0..16usize {
        let mut tree = BTreeMap::new();
        for file_idx in 0..=(case_idx % 5) {
            let path = if file_idx == 0 {
                format!("Cargo_{case_idx}.toml")
            } else {
                format!("crates/mod_{case_idx}/nested_{file_idx}/file.rs")
            };
            let payload_len = (case_idx * 137 + file_idx * 509) % 4096;
            let payload: Vec<u8> = (0..payload_len)
                .map(|b| (b * 31 + case_idx * 17 + file_idx).to_le_bytes()[0])
                .collect();
            tree.insert(path, payload);
        }

        let (_commit_oid, pack_bytes) = build_packv2_from_files(&tree, TEST_PACK_COMMIT_MSG)?;
        let unpacked = unpack_git_packv2_to_files(&pack_bytes)?;
        assert_eq!(
            unpacked, tree,
            "PACKv2 roundtrip mismatch on case {case_idx}"
        );

        // Flip 1 bit in the 4-byte magic header -> must fail
        let mut bad_magic = pack_bytes.clone();
        bad_magic[0] ^= 0x01;
        assert!(unpack_git_packv2_to_files(&bad_magic).is_err());

        // Flip 1 bit in the middle of the compressed object stream -> must fail SHA-1 trailer or zlib
        let mid = pack_bytes.len() >> 1;
        let mut bad_body = pack_bytes.clone();
        bad_body[mid] ^= 0x40;
        assert!(unpack_git_packv2_to_files(&bad_body).is_err());

        // Flip 1 bit in the 20-byte trailing SHA-1 checksum -> must fail
        let last = pack_bytes.len() - 1;
        let mut bad_trailer = pack_bytes;
        bad_trailer[last] ^= 0x80;
        assert!(unpack_git_packv2_to_files(&bad_trailer).is_err());
    }

    Ok(())
}

#[test]
fn test_pure_rust_box_ssh_applets_and_canonical_mode_enforcement()
-> Result<(), Box<dyn std::error::Error>> {
    use std::sync::{Arc, Mutex};

    use flm_box::{BoxEnv, BoxVfs, InMemoryBoxVfs, execute_pipeline};
    use flm_vcs::{
        JjVcsBoxCommandHandler, JjWorkspaceEngine, SshKeyVault, set_workspace_ssh_vault,
    };

    let vfs = Arc::new(InMemoryBoxVfs::new("/workspace"));
    let vault = SshKeyVault::new();
    set_workspace_ssh_vault("/workspace", vault.clone());

    let vfs_dyn: Arc<dyn BoxVfs> = vfs.clone();
    let engine = JjWorkspaceEngine::new_box_vfs(vfs_dyn, "/workspace")?;
    let handler = Arc::new(JjVcsBoxCommandHandler::new(Arc::new(Mutex::new(engine))));
    let mut env = BoxEnv::new("/workspace").with_external_handler(handler);

    // 1. Initially vault is empty
    let status0 = execute_pipeline("ssh-add -l", vfs.as_ref(), &mut env)?;
    assert_eq!(status0.exit_code, 0);
    assert!(status0.stdout.contains("no identities"));

    // 2. Run `ssh-keygen -C "Headless Agent Key" -h github.com` purely in Rust via flm-box
    let keygen = execute_pipeline(
        "ssh-keygen -C \"Headless Agent Key\" -h github.com",
        vfs.as_ref(),
        &mut env,
    )?;
    assert_eq!(keygen.exit_code, 0);
    assert!(keygen.stdout.contains("ssh-ed25519 "));
    assert!(keygen.stdout.contains("SHA256:"));
    assert_eq!(vault.list_keys().len(), 1);

    // 3. Verify `ssh-add -l`, `ssh-add -L`, and `jj ssh status` report the generated key
    let list_fp = execute_pipeline("ssh-add -l", vfs.as_ref(), &mut env)?;
    assert!(list_fp.stdout.contains("Headless Agent Key"));
    assert!(list_fp.stdout.contains("(WRITE-ONLY VAULT)"));

    let list_pub = execute_pipeline("ssh-add -L", vfs.as_ref(), &mut env)?;
    assert!(list_pub.stdout.starts_with("ssh-ed25519 "));

    // 4. `jj ssh mode` accepts canonical modes and rejects synonyms/unknown strings
    let mode_set = execute_pipeline(
        "jj ssh mode in_process_pure_rust_ssh",
        vfs.as_ref(),
        &mut env,
    )?;
    assert_eq!(mode_set.exit_code, 0);
    assert!(mode_set.stdout.contains("in_process_pure_rust_ssh"));
    assert_eq!(
        vault.transport_mode(),
        GitSshTransportMode::InProcessPureRustSsh
    );

    let bad_mode = execute_pipeline("jj ssh mode rust", vfs.as_ref(), &mut env);
    assert!(
        bad_mode.is_err(),
        "Non-canonical synonym 'rust' must fail loudly in jj ssh mode"
    );

    Ok(())
}

#[test]
fn test_rustls_smart_https_clone_and_push_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
    use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
    use flm_vcs::git_smart_http::{
        push_via_smart_http, register_smart_http_trusted_root_cert_der,
        spawn_loopback_tls_smart_http_git_server,
    };

    const CA_CERT_B64: &str = "\
MIIDFTCCAf2gAwIBAgIUQbjN7u75gSdbLCbaRXdWuI6qYKowDQYJKoZIhvcNAQEL\
BQAwEjEQMA4GA1UEAwwHVGVzdCBDQTAeFw0yNjA5MTUwMjUyMThaFw0zNjA5MTIw\
MjUyMThaMBIxEDAOBgNVBAMMB1Rlc3QgQ0EwggEiMA0GCSqGSIb3DQEBAQUAA4IB\
DwAwggEKAoIBAQC8FDLA3FIJXNRs+Qo4IkbVN9BkmcBDCBw3kxmKz3pu+meHODdG\
clSC0ehU7fRa4lDc7q0+B0k5lGoFthWMk1wKrHBcST87d9F/doh5SfU6vUkMjnzG\
oqdYLm2vIwM9t2SHgURPBJ7izZHZjoqB6SHnvO01KhPhL9YF4r7OUz6I5TOsy8S4\
uLyIxoAyPFtrq2YbTXvtKYostRm4TB6w/UDgZzCnGB9+3TOpWa+ZqQoB75E7sDjJ\
ykaPwvrrf2rQDkj77ugbflMQAZbCHPAFF7nHvmCJtb9HWlYqEErhMprt2CqyeTSg\
XHT/2f6Q+OEHBBSKAC4kIFD9bgO952iANmGvAgMBAAGjYzBhMB0GA1UdDgQWBBS6\
0xR43dt1QCbV842g6g/IIHdHGjAfBgNVHSMEGDAWgBS60xR43dt1QCbV842g6g/I\
IHdHGjAPBgNVHRMBAf8EBTADAQH/MA4GA1UdDwEB/wQEAwIBBjANBgkqhkiG9w0B\
AQsFAAOCAQEAT7ViQvNQbB6l6VQSKNVbgIFSbkoxBYKpbR4AA2raVJw29xV2TTwq\
Y5RA2vEhlE43ASHYbkX8LxEia4aQbYDgCLkJmSWGBNUjTHZQcHFICFx+YE6Ikybi\
CNnrVIRofXIiNjIihZ12X77K8jHwbYHf3gg63jqRGEr2z1wt3yQYZf3C4yaeIXpq\
nzuD1GMbufDxqtHFfHCE/aRHCqazn2/CbkT1aWxrGEr1RonkNbYbzaqCq0BMcQIG\
HngVy303stFTuWzW/Yl4ogS5HIB549n9w2OUsbxnBr3/7uDNo/3AtR7vsandcb76\
/vEGaGahwJMHlmlzdMUYM02bXtxZb9lVJg==";

    const SERVER_CERT_B64: &str = "\
MIIDRDCCAiygAwIBAgIUApCwkk0DRDNbNadTPbUziSy22KAwDQYJKoZIhvcNAQEL\
BQAwEjEQMA4GA1UEAwwHVGVzdCBDQTAeFw0yNjA5MTUwMjUyMThaFw0zNjA5MTIw\
MjUyMThaMBQxEjAQBgNVBAMMCWxvY2FsaG9zdDCCASIwDQYJKoZIhvcNAQEBBQAD\
ggEPADCCAQoCggEBAMtxDYiBXVHRHpUcGTiZc1iH5yqBBDajHTE110dLmYJSUUae\
3ZCsro8zmT1/fcWW9ZDcDIGqxCjhQ7Ms6YqQ489zHUYZksvuOwDDEegtgi0McNyW\
TOmFoPFsgRSb+RBZTyZqTgRYhRI2c5UzM6zzv+apuZBcs3VXLiDWxp7oOk/zUf/D\
OsYiaJ54owquf2ZpbFnIaInv8OunTI82YfaGlilg1drK/aL++wZFFYTvkvHY5/Bs\
dcl7tXmNVQyBbxdHnR5EHDA9IMnxGx0KfaWn7PN5bPCb7+wSSxHWbXJU3PoxTNQO\
zlIJ87SfVBXkDVr7eLQ9mMu6+2JnB1dDEIc/j3MCAwEAAaOBjzCBjDAMBgNVHRMB\
Af8EAjAAMAsGA1UdDwQEAwIFoDATBgNVHSUEDDAKBggrBgEFBQcDATAaBgNVHREE\
EzARgglsb2NhbGhvc3SHBH8AAAEwHQYDVR0OBBYEFJCuZJSOCT9MhxAsUcJDAHK2\
0IqWMB8GA1UdIwQYMBaAFLrTFHjd23VAJtXzjaDqD8ggd0caMA0GCSqGSIb3DQEB\
CwUAA4IBAQAt0Pn/6Ug0JPVan8e1Tl2w7q7ysM81nEoZJPXisps3brkBaSGwkmTV\
2wg5gnlWlRCcVLtcoh8By/a+SlhBT09KQn0A5CasKlqgd4uehkWjot5G6STv313m\
NNxnNnR9o3oEJ7oRRMvgJH4sAoAw1vkjBStOPypDyi2OKN9qR6CM8Co3ljU5bCv9\
3VXpDsn8UN666ymUt5fL5rxdH0tigg39WGsBkRJM1URze7TyjqzQZFEhZA/myt3b\
U05qNohRiFam/6knLJNl/pK8l1KyW3qBRRt+/w23PjJ4r2+9RWLeZOOLgGN/m7Z8\
YXfYtmlT6Mx9Gm9QBFKwwlmd1uUFpSd2";

    const SERVER_KEY_B64: &str = "\
MIIEvAIBADANBgkqhkiG9w0BAQEFAASCBKYwggSiAgEAAoIBAQDLcQ2IgV1R0R6V\
HBk4mXNYh+cqgQQ2ox0xNddHS5mCUlFGnt2QrK6PM5k9f33FlvWQ3AyBqsQo4UOz\
LOmKkOPPcx1GGZLL7jsAwxHoLYItDHDclkzphaDxbIEUm/kQWU8mak4EWIUSNnOV\
MzOs87/mqbmQXLN1Vy4g1sae6DpP81H/wzrGImieeKMKrn9maWxZyGiJ7/Drp0yP\
NmH2hpYpYNXayv2i/vsGRRWE75Lx2OfwbHXJe7V5jVUMgW8XR50eRBwwPSDJ8Rsd\
Cn2lp+zzeWzwm+/sEksR1m1yVNz6MUzUDs5SCfO0n1QV5A1a+3i0PZjLuvtiZwdX\
QxCHP49zAgMBAAECggEAFulH0Y8QHWi5qFKecdtbkXrXXoK3y2zEmt1/aHjBHwYk\
6m51xsH2dAt8PzVzyqQySlAd2x803DhnpsQba7mJjmazw0iaBFFzX6XtsazTs5MV\
Gs0/zYTObUyqSic5U3gGC+4o6csLoX4fDOHT+K8IIPK4V+O4v4bum6V/KjeTvvEV\
Fw3IHrltEarAZSABqDhOpg3J35u2AStJeMJ9m/tuAiR0bEy52ZsejomYYn7b6ogK\
u2IOk9ku5XoLR20hHhTRNrbDDuBeU/+VIlXCtbHykvb7YXYJXQUl8D1yeNudBHNf\
2486hxyqKD0xnoJzDwZEaNbmocS7hu2m7c22z1uV8QKBgQD/wqhAJgG15ELfSRD6\
5uLM2bYMTJQLmHvKQbS9W7mKKGmFlDXxUREyGIWwdlUmFYvPLPMPUUUyrHSUUQZ8\
VBPJSMfmO9/rgnkwIbgMSGTlFdn1p/FDrQEYB3KtzLBQTiM+HkcAZ3ejtwsDWLoQ\
9RWzQwmdUmDtUMsOGi4h1dPRdwKBgQDLodjly/xPGL65De6Vn/I7kjtKmCIN5jDC\
SKbb5k8vpuJSKzXd4Ge7gYBZ7nb2cXjfNMB7s0FmPnA/vq4l3qEQaRs3NzvkQ9Fp\
p60wecASuah+yJsg3h2nHlfoZzTYJRe8SesEtQW/QKMG3qT4t25hmlcr5P2P9xGh\
exOdvzBQ5QKBgCS2DS6ABhjUteCU/VH2WDGtQltLlqh/b61ddxMDGoPBPzxEROXp\
i/1T1cS5h4la6GGJgy38rWETrfwoETVBYEGxJ7hdecu1Q63r+R4SOiFD3LBNNe1P\
5OtNDmHyEpDEVnyxHeHp+BtQx8zoLHUIqN+9TKD/VRhbU3onud1zct8LAoGAWmx+\
Ulzop38HgklrfsnN2SIwbglsZduoHz3/ynpVA4YJzg8eFm7F4X+6LTU1Ym41DHjy\
WHvbOLnVQpk739kikJT73uMKF2z+Gvq4b2RBJI+JAPO33zqC1GknBC6AStL93UC9\
uhNgf/MF8dEAVOmvfGv69aTz6+/8xkZPCaeSnvkCgYBTr/R5q+ZzQYZ10HBHNd4V\
GzzV1Sz270ZWzxeu4G/zNgt+KdkARAitX6eD0Ll5lqwxhATzck+KlTQwBBLOClHK\
PC7Nl49+uuXFXjkPweGeb0PAVyg6f/8B5Z4JskGcZ93RtjP4cfg70W4TRx0pW4j+\
t/zqH5qjH5ddAjjSuEnBwQ==";

    let ca_der = B64.decode(CA_CERT_B64)?;
    let cert_der = B64.decode(SERVER_CERT_B64)?;
    let key_der = B64.decode(SERVER_KEY_B64)?;
    register_smart_http_trusted_root_cert_der(ca_der);

    let mut initial_files = BTreeMap::new();
    initial_files.insert(
        "src/tls.rs".to_owned(),
        b"pub const TLS_SMART_HTTP: bool = true;\n".to_vec(),
    );
    let (tls_addr, tls_state) = spawn_loopback_tls_smart_http_git_server(
        "ferrislm/tls-repo.git",
        initial_files,
        cert_der,
        key_der,
    )?;
    let _tls_loopback_guard =
        flm_vcs::git_smart_http::ScopedLoopbackTestGuard::allow_port(tls_addr.port());
    let https_url = format!(
        "https://localhost:{}/ferrislm/tls-repo.git",
        tls_addr.port()
    );

    let cloned = negotiate_smart_http_clone(&https_url, None)?;
    assert_eq!(
        cloned.get("src/tls.rs").map(Vec::as_slice),
        Some(&b"pub const TLS_SMART_HTTP: bool = true;\n"[..])
    );

    let mut updated_files = cloned;
    updated_files.insert("src/pushed.rs".to_owned(), b"pub fn pushed() {}\n".to_vec());
    let commit_hex = push_via_smart_http(&https_url, &updated_files, "TLS push")?;
    assert_eq!(commit_hex.len(), 40);
    assert!(
        tls_state
            .lock()
            .map_err(|e| e.to_string())?
            .contains_key("src/pushed.rs")
    );
    Ok(())
}

#[test]
fn test_l167_d2_loopback_https_requires_tls_and_ssh_git_push_propagates_errors()
-> Result<(), Box<dyn std::error::Error>> {
    let mut initial_files = BTreeMap::new();
    initial_files.insert(
        "README.md".to_owned(),
        b"# Plaintext HTTP Server\n".to_vec(),
    );
    let (plain_addr, _plain_state) =
        spawn_loopback_smart_http_git_server("ferrislm/plain.git", initial_files)?;
    let _plain_loopback_guard =
        flm_vcs::git_smart_http::ScopedLoopbackTestGuard::allow_port(plain_addr.port());

    // 1. Gate R: Connecting with `https://127.0.0.1:<port>` against a plaintext (non-TLS) loopback
    //    listener MUST attempt a rustls handshake and fail loudly (never silently downgrade to plaintext HTTP).
    let bogus_https_url = format!("https://127.0.0.1:{}/ferrislm/plain.git", plain_addr.port());
    let https_against_plain = negotiate_smart_http_clone(&bogus_https_url, None);
    assert!(
        https_against_plain.is_err(),
        "Gate R: https://127.0.0.1 against a plaintext non-TLS listener must fail rustls handshake"
    );

    // 2. Gate R: `JjWorkspaceEngine::git_push` to an unreachable SSH remote MUST propagate the error
    //    instead of swallowing `push_via_smart_http` failure with `tracing::debug!`.
    let vfs: Arc<dyn BoxVfs> = Arc::new(InMemoryBoxVfs::new("/workspace_push_err"));
    vfs.write_file("/workspace_push_err/lib.rs", b"pub fn test() {}\n")?;
    let mut engine = JjWorkspaceEngine::new_box_vfs(vfs, "/workspace_push_err")?;
    let vault = SshKeyVault::new();
    vault.set_transport_mode(GitSshTransportMode::HttpsSmartGitFallback);
    let _loopback_key = vault.generate_ed25519_keypair(
        "loopback-smart-http-fallback",
        vec!["127.0.0.1".to_owned()],
        b"l167-d2-loopback-seed",
        1,
    )?;
    engine.set_ssh_key_vault(vault);
    engine.commit_working_copy("initial commit")?;

    let unreachable_ssh = "ssh://git@127.0.0.1:9/ferrislm/unreachable.git";
    let push_err = engine.git_push(Some(unreachable_ssh));
    assert!(
        push_err.is_err(),
        "Gate R: git_push to unreachable SSH remote must return Err instead of swallowing error"
    );

    // 3. Pushing to a reachable loopback SSH remote in `HttpsSmartGitFallback` mode backed by an active Smart-HTTP receive-pack listener succeeds.
    engine
        .ssh_key_vault()
        .set_transport_mode(GitSshTransportMode::HttpsSmartGitFallback);
    let reachable_ssh = format!(
        "ssh://git@127.0.0.1:{}/ferrislm/plain.git",
        plain_addr.port()
    );
    let push_ok = engine.git_push(Some(&reachable_ssh))?;
    assert!(push_ok.contains("-> main"));

    Ok(())
}
