// verification-level: V5
//! SEC-01 & SEC-21 security regression tests for `flm-vcs` and `jj-tree-sync`:
//! 1. `SshKeyVault::generate_ed25519_keypair` draws 32 bytes from OS CSPRNG even with identical
//!    label, timestamp, and caller `seed_entropy`, and disables wildcard / `SSH_AUTH_SOCK` defaults.
//! 2. Pure-Rust `SSHv2` enforces `known_hosts` verification (rejecting unknown or mismatched host keys).
//! 3. `WorkspaceContainmentSandbox::generate_seatbelt_profile` denies `~/.ssh` & `~/.aws` reads,
//!    blocks `.git/hooks` writes, and refuses `/` root workspace write grants by default.
//! 4. `WorkspaceCheckpointStore::restore_checkpoint` refuses writing or deleting through symlinks,
//!    and `sync_colocated_git_repo` strips `/workspace/` prefixes from `.git` trees.
//! 5. `jj-tree-sync` rejects `../` traversal in `.git/HEAD` and preserves branch refs when Git
//!    objects live in `.git/objects/pack/`.
#![cfg(test)]

use std::collections::BTreeMap;

use flm_box::GitSshTransportMode;
#[cfg(unix)]
use flm_vcs::WorkspaceCheckpointStore;
use flm_vcs::{
    SshGitRemoteUrl, SshKeyVault, WorkspaceContainmentSandbox, heal_corrupt_vcs_state,
    read_git_head_branch, ssh_transport::spawn_loopback_ssh_git_upload_pack_server,
};

#[test]
fn ssh_key_vault_ed25519_keygen_uses_os_csprng_and_secure_defaults() {
    let vault_a = SshKeyVault::new();
    let vault_b = SshKeyVault::new();

    let key_a = vault_a
        .generate_ed25519_keypair(
            "deploy-key",
            vec!["github.com".to_owned()],
            b"identical-public-seed",
            1_750_000_000_000,
        )
        .expect("generate key A");
    let key_b = vault_b
        .generate_ed25519_keypair(
            "deploy-key",
            vec!["github.com".to_owned()],
            b"identical-public-seed",
            1_750_000_000_000,
        )
        .expect("generate key B");

    assert_ne!(
        key_a.public_key_openssh, key_b.public_key_openssh,
        "SEC-01: generate_ed25519_keypair derived deterministic private key from public metadata!"
    );
    assert_ne!(key_a.fingerprint_sha256, key_b.fingerprint_sha256);

    // Empty `allowed_hosts` must NOT default to wildcard `["*"]`.
    let scoped = vault_a
        .generate_ed25519_keypair("no-hosts", Vec::new(), b"", 1_750_000_000_000)
        .expect("generate key with empty allowed_hosts");
    assert!(
        !scoped.matches_host("evil.example"),
        "SEC-21: empty allowed_hosts defaulted to wildcard '*' authorizing arbitrary hosts!"
    );
}

#[test]
fn pure_rust_ssh_enforces_known_hosts_against_unknown_or_mitm_server_keys() {
    let mut repo_files = BTreeMap::new();
    repo_files.insert("README.md".to_owned(), b"hello\n".to_vec());

    let vault = SshKeyVault::new();
    let key_meta = vault
        .generate_ed25519_keypair("client", vec!["127.0.0.1".to_owned()], b"", 1)
        .expect("keygen");
    let client_pub = {
        use base64::Engine as _;
        let b64 = key_meta
            .public_key_openssh
            .split_whitespace()
            .nth(1)
            .expect("pubkey base64");
        let wire = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .expect("decode wire");
        let mut pk = [0u8; 32];
        pk.copy_from_slice(&wire[wire.len() - 32..]);
        pk
    };

    let addr =
        spawn_loopback_ssh_git_upload_pack_server(client_pub, &repo_files).expect("loopback sshd");
    let remote =
        SshGitRemoteUrl::parse(&format!("ssh://git@127.0.0.1:{}/org/repo.git", addr.port()))
            .expect("parse ssh remote");
    vault.set_transport_mode(GitSshTransportMode::InProcessPureRustSsh);

    // Without pinning `127.0.0.1` in `known_hosts`, `broker_ssh_clone` MUST fail closed!
    let unverified_err = vault
        .broker_ssh_clone(&remote)
        .expect_err("SEC-21: Pure-Rust SSHv2 accepted an unknown server host key without known_hosts verification!");
    assert_ne!(unverified_err.to_string(), "");

    // Pinning unbracketed `127.0.0.1` (port 22) MUST NOT authorize a non-22 port (`addr_mitm.port()`)!
    let real_host_pk = flm_vcs::ssh_transport::loopback_sshd_test_host_pubkey().expect("host pk");
    vault.register_known_host("127.0.0.1", real_host_pk);
    let addr_port_confusion =
        spawn_loopback_ssh_git_upload_pack_server(client_pub, &repo_files).expect("loopback port");
    let remote_port_confusion = SshGitRemoteUrl::parse(&format!(
        "ssh://git@127.0.0.1:{}/org/repo.git",
        addr_port_confusion.port()
    ))
    .expect("parse port confusion remote");
    let port_confusion_err = vault
        .broker_ssh_clone(&remote_port_confusion)
        .expect_err("Finding 3: unbracketed port-22 known_hosts entry authorized non-22 port!");
    assert_ne!(port_confusion_err.to_string(), "");

    // Pinning a mismatched host key (MITM simulation) on `[127.0.0.1]:port` MUST also fail closed!
    let addr_mitm =
        spawn_loopback_ssh_git_upload_pack_server(client_pub, &repo_files).expect("loopback mitm");
    let remote_mitm = SshGitRemoteUrl::parse(&format!(
        "ssh://git@127.0.0.1:{}/org/repo.git",
        addr_mitm.port()
    ))
    .expect("parse mitm remote");
    vault.register_known_host(&format!("[127.0.0.1]:{}", addr_mitm.port()), [0x99u8; 32]);
    let mitm_err = vault
        .broker_ssh_clone(&remote_mitm)
        .expect_err("SEC-21: Pure-Rust SSHv2 accepted a mismatched MITM server host key!");
    assert_ne!(mitm_err.to_string(), "");

    // Pinning the genuine server Ed25519 host key on `[127.0.0.1]:port` succeeds!
    let addr_ok =
        spawn_loopback_ssh_git_upload_pack_server(client_pub, &repo_files).expect("loopback ok");
    let remote_ok = SshGitRemoteUrl::parse(&format!(
        "ssh://git@127.0.0.1:{}/org/repo.git",
        addr_ok.port()
    ))
    .expect("parse ok remote");
    vault.register_known_host(&format!("[127.0.0.1]:{}", addr_ok.port()), real_host_pk);
    let (_meta, files) = vault
        .broker_ssh_clone(&remote_ok)
        .expect("clone succeeds once genuine host key is pinned in known_hosts");
    assert_eq!(
        files.get("README.md").map(Vec::as_slice),
        Some(&b"hello\n"[..])
    );

    // Bracketed IPv6 URLs (`ssh://git@[::1]:2222/org/repo.git` & `git@[::1]:org/repo.git`) MUST parse cleanly!
    let ipv6_ssh = SshGitRemoteUrl::parse("ssh://git@[::1]:2222/org/repo.git")
        .expect("Finding 3: bracketed IPv6 ssh:// URL must parse");
    assert_eq!(ipv6_ssh.host, "::1");
    assert_eq!(ipv6_ssh.port, 2222);
    assert_eq!(
        ipv6_ssh.to_canonical_ssh_uri(),
        "ssh://git@[::1]:2222/org/repo.git"
    );
    let ipv6_scp = SshGitRemoteUrl::parse("git@[::1]:org/repo.git")
        .expect("Finding 3: bracketed IPv6 SCP URL must parse");
    assert_eq!(ipv6_scp.host, "::1");
    assert_eq!(ipv6_scp.port, 22);

    // `@revoked` line in user `.ssh/known_hosts` MUST override an earlier matching key line!
    let fake_home = tempfile::tempdir().expect("fake home");
    let ssh_dir = fake_home.path().join(".ssh");
    std::fs::create_dir_all(&ssh_dir).expect("mkdir .ssh");
    let addr_revoked = spawn_loopback_ssh_git_upload_pack_server(client_pub, &repo_files)
        .expect("loopback revoked");
    let host_pub_b64 = {
        use base64::Engine as _;
        let mut wire = Vec::new();
        wire.extend_from_slice(&11u32.to_be_bytes());
        wire.extend_from_slice(b"ssh-ed25519");
        wire.extend_from_slice(&32u32.to_be_bytes());
        wire.extend_from_slice(&real_host_pk);
        base64::engine::general_purpose::STANDARD.encode(wire)
    };
    let known_hosts_body = format!(
        "[127.0.0.1]:{port} ssh-ed25519 {host_pub_b64}\n@revoked * ssh-ed25519 {host_pub_b64}\n",
        port = addr_revoked.port()
    );
    std::fs::write(ssh_dir.join("known_hosts"), known_hosts_body).expect("write known_hosts");
    let exe = std::env::current_exe().expect("current test binary");
    let child_out = std::process::Command::new(exe)
        .arg("--exact")
        .arg("child_helper_verify_revoked_known_host_rejected")
        .arg("--nocapture")
        .env("HOME", fake_home.path())
        .env("FLM_TEST_REVOKED_SSH_PORT", addr_revoked.port().to_string())
        .output()
        .expect("spawn child test for HOME known_hosts @revoked");
    assert!(
        child_out.status.success(),
        "Finding 3: @revoked known_hosts check failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&child_out.stdout),
        String::from_utf8_lossy(&child_out.stderr)
    );
}

#[test]
fn child_helper_verify_revoked_known_host_rejected() {
    let Some(port_os) = std::env::var_os("FLM_TEST_REVOKED_SSH_PORT") else {
        return;
    };
    let port: u16 = port_os
        .to_string_lossy()
        .parse()
        .expect("parse FLM_TEST_REVOKED_SSH_PORT");
    let vault = SshKeyVault::new();
    let _meta = vault
        .generate_ed25519_keypair("rev-client", vec!["127.0.0.1".to_owned()], b"", 1)
        .expect("keygen");
    vault.set_transport_mode(GitSshTransportMode::InProcessPureRustSsh);
    let remote = SshGitRemoteUrl::parse(&format!("ssh://git@127.0.0.1:{port}/org/repo.git"))
        .expect("parse remote");
    let res = vault.broker_ssh_clone(&remote);
    match res {
        Ok(_) => panic!("Finding 3: Pure-Rust SSHv2 accepted a @revoked host key!"),
        Err(err) => {
            let msg = err.to_string();
            assert!(
                msg.contains("REMOTE HOST IDENTIFICATION HAS CHANGED")
                    || msg.contains("host key mismatch"),
                "Finding 3: expected HostKeyMismatch for @revoked key, got: {msg}"
            );
        }
    }
}

#[test]
fn seatbelt_profile_denies_ssh_aws_reads_blocks_git_hooks_writes_and_rejects_root_workspace() {
    let sb = WorkspaceContainmentSandbox::new("/workspace/project", "turn-42");
    let profile = sb.generate_seatbelt_profile();

    assert!(
        profile.contains("(deny file-read*")
            && profile.contains(".ssh")
            && profile.contains(".aws")
            && profile.contains("ssh_vault")
            && profile.contains("flm-ssh-vault")
            && profile.contains(".netrc")
            && profile.contains(".git-credentials"),
        "Finding 4: Seatbelt profile missing file-read* denial for .ssh/.aws/ssh_vault/flm-ssh-vault/.netrc/.git-credentials:\n{profile}"
    );
    let allow_write_pos = profile
        .find("(allow file-write*")
        .expect("Seatbelt must contain allow file-write*");
    let hooks_deny_pos = profile
        .rfind(".git/hooks")
        .expect("Seatbelt must deny .git/hooks writes");
    let git_config_deny_pos = profile
        .rfind(".git/config")
        .expect("Finding 4: Seatbelt must deny .git/config writes");
    assert!(
        hooks_deny_pos > allow_write_pos && git_config_deny_pos > allow_write_pos,
        "Seatbelt .git/hooks and .git/config deny rules must appear AFTER (allow file-write* ...):\n{profile}"
    );

    let root_sb = WorkspaceContainmentSandbox::new("/", "turn-root");
    let root_profile = root_sb.generate_seatbelt_profile();
    assert!(
        !root_profile.contains("(subpath \"/\")"),
        "Seatbelt profile granted unrestricted (subpath \"/\") write access when workspace_root was '/':\n{root_profile}"
    );

    // Finding 4: `/private` must also be rejected as a containment root unless `allow_root_containment`,
    // and prefix boundary bugs (`/private_projects`, `/tmp_extra`, `/var_backups`) must never emit bogus aliases!
    let priv_root_sb = WorkspaceContainmentSandbox::new("/private", "turn-priv");
    let priv_root_profile = priv_root_sb.generate_seatbelt_profile();
    assert!(
        !priv_root_profile.contains("(subpath \"/private\")")
            && !priv_root_profile.contains("(subpath \"\")"),
        "Finding 4: Seatbelt profile granted /private or empty subpath when workspace_root was '/private':\n{priv_root_profile}"
    );

    for non_alias_ws in [
        "/private_projects/demo",
        "/tmp_extra/demo",
        "/var_backups/demo",
    ] {
        let p = WorkspaceContainmentSandbox::new(non_alias_ws, "turn-bound")
            .generate_seatbelt_profile();
        assert!(
            !p.contains("\"_projects/demo\"")
                && !p.contains("/private/tmp_extra")
                && !p.contains("/private/var_backups"),
            "Finding 4: Seatbelt prefix boundary bug emitted bogus alias for {non_alias_ws}:\n{p}"
        );
    }
}

#[cfg(unix)]
#[test]
fn checkpoint_restore_unlinks_leaf_symlinks_and_hardlinks_without_mutating_host_or_bricking_rollback()
 {
    let outside_dir = tempfile::tempdir().expect("outside tempdir");
    let victim_file = outside_dir.path().join("victim.txt");
    std::fs::write(&victim_file, b"ORIGINAL_OUTSIDE_SECRET").expect("write victim");
    let hardlink_victim = outside_dir.path().join("hardlink_victim.txt");
    std::fs::write(&hardlink_victim, b"HOST_HARDLINK_INODE_ORIGINAL").expect("write hl victim");

    let ws_dir = tempfile::tempdir().expect("ws tempdir");
    let target_symlink_leaf = ws_dir.path().join("escape.txt");
    let target_hardlink_leaf = ws_dir.path().join("hardlinked.txt");
    std::fs::write(&target_symlink_leaf, b"CHECKPOINT_LEAF_V1").expect("write leaf 1");
    std::fs::write(&target_hardlink_leaf, b"CHECKPOINT_LEAF_V2").expect("write leaf 2");

    let mut store = WorkspaceCheckpointStore::new_in_memory_anonymous();
    let cp_id = store
        .capture_turn_checkpoint("conv-1", "turn-1", ws_dir.path())
        .expect("capture checkpoint");

    // 1. Replace `escape.txt` with a leaf symlink -> `victim_file`,
    // 2. Replace `hardlinked.txt` with a hardlink -> `hardlink_victim`,
    // 3. Create an untracked symlink `untracked_link.txt` -> `victim_file`.
    std::fs::remove_file(&target_symlink_leaf).expect("rm escape.txt");
    std::os::unix::fs::symlink(&victim_file, &target_symlink_leaf)
        .expect("symlink escape.txt -> victim");

    std::fs::remove_file(&target_hardlink_leaf).expect("rm hardlinked.txt");
    std::fs::hard_link(&hardlink_victim, &target_hardlink_leaf)
        .expect("hardlink hardlinked.txt -> hardlink_victim");

    let untracked_symlink = ws_dir.path().join("untracked_link.txt");
    std::os::unix::fs::symlink(&victim_file, &untracked_symlink)
        .expect("symlink untracked_link.txt -> victim");

    // Rollback MUST succeed (not brick!), restore both workspace files as independent regular files,
    // unlink `untracked_link.txt`, and leave BOTH external host files completely untouched!
    let affected = store
        .restore_checkpoint(&cp_id, ws_dir.path())
        .expect("Finding 1: leaf symlink/hardlink must NOT brick restore_checkpoint");
    assert!(affected.contains(&"escape.txt".to_owned()));
    assert!(affected.contains(&"hardlinked.txt".to_owned()));
    assert!(affected.contains(&"untracked_link.txt".to_owned()));

    let unlinked_err = std::fs::symlink_metadata(&untracked_symlink)
        .expect_err("Finding 1: untracked symlink created after checkpoint was not unlinked!");
    assert_eq!(unlinked_err.kind(), std::io::ErrorKind::NotFound);
    let sym_meta = std::fs::symlink_metadata(&target_symlink_leaf).expect("escape.txt meta");
    assert!(
        !sym_meta.file_type().is_symlink() && sym_meta.is_file(),
        "Finding 1: restored escape.txt must be a regular file, not a symlink"
    );
    assert_eq!(
        std::fs::read(&target_symlink_leaf).expect("read escape.txt"),
        b"CHECKPOINT_LEAF_V1"
    );
    assert_eq!(
        std::fs::read(&target_hardlink_leaf).expect("read hardlinked.txt"),
        b"CHECKPOINT_LEAF_V2"
    );
    assert_eq!(
        std::fs::read(&victim_file).expect("read victim"),
        b"ORIGINAL_OUTSIDE_SECRET",
        "Finding 1: restore_checkpoint overwrote symlink target outside workspace!"
    );
    assert_eq!(
        std::fs::read(&hardlink_victim).expect("read hardlink victim"),
        b"HOST_HARDLINK_INODE_ORIGINAL",
        "Finding 1: restore_checkpoint overwrote external hardlinked host inode!"
    );

    // 4. Parent directory symlink (`sub -> outside_dir` for `sub/nested.txt`) MUST still be rejected!
    let ws_dir_parent = tempfile::tempdir().expect("ws parent tempdir");
    std::fs::create_dir_all(ws_dir_parent.path().join("sub")).expect("mkdir sub");
    std::fs::write(ws_dir_parent.path().join("sub/nested.txt"), b"SAFE_V1")
        .expect("write sub/nested.txt");
    let cp_parent = store
        .capture_turn_checkpoint("conv-2", "turn-2", ws_dir_parent.path())
        .expect("capture parent checkpoint");
    std::fs::remove_dir_all(ws_dir_parent.path().join("sub")).expect("rm sub");
    std::os::unix::fs::symlink(outside_dir.path(), ws_dir_parent.path().join("sub"))
        .expect("symlink sub -> outside_dir");
    let parent_err = store
        .restore_checkpoint(&cp_parent, ws_dir_parent.path())
        .expect_err("Finding 1: parent directory symlink traversal MUST fail closed!");
    assert_ne!(parent_err.to_string(), "");
    assert!(!outside_dir.path().join("nested.txt").exists());
}

#[test]
fn jj_tree_sync_rejects_head_traversal_and_preserves_packed_branch_refs() {
    let temp = tempfile::tempdir().expect("tempdir");
    let git_dir = temp.path().join(".git");
    std::fs::create_dir_all(git_dir.join("refs/heads")).expect("mkdir refs/heads");
    std::fs::create_dir_all(git_dir.join("objects/pack")).expect("mkdir objects/pack");

    // 1. Path traversal in `.git/HEAD` must NOT escape `refs/heads/`.
    let outside_victim = temp.path().join("outside_victim");
    std::fs::write(
        &outside_victim,
        b"1111111111111111111111111111111111111111\n",
    )
    .expect("write outside victim");
    std::fs::write(
        git_dir.join("HEAD"),
        "ref: refs/heads/../../outside_victim\n",
    )
    .expect("write malicious HEAD");

    let branch = read_git_head_branch(temp.path());
    assert_eq!(
        branch, "main",
        "read_git_head_branch accepted '../' traversal in .git/HEAD: {branch}"
    );

    let report = heal_corrupt_vcs_state(temp.path()).expect("heal with malicious HEAD");
    assert!(
        outside_victim.exists(),
        "heal_corrupt_vcs_state deleted file outside .git/refs/heads via HEAD traversal! report={report:?}"
    );

    // 2. Packed repository (`objects/pack/pack-*.pack` + `.idx`) must NOT have its branch ref deleted!
    std::fs::write(git_dir.join("HEAD"), "ref: refs/heads/main\n").expect("write clean HEAD");
    let main_ref = git_dir.join("refs/heads/main");
    std::fs::write(&main_ref, "2222222222222222222222222222222222222222\n")
        .expect("write main ref");
    std::fs::write(
        git_dir.join("objects/pack/pack-abcdef.pack"),
        b"PACK\x00\x00\x00\x02\x00\x00\x00\x00dummy_pack_bytes_nonempty",
    )
    .expect("write non-empty pack");
    std::fs::write(
        git_dir.join("objects/pack/pack-abcdef.idx"),
        b"\xfftOc\x00\x00\x00\x02dummy_idx_bytes_nonempty",
    )
    .expect("write non-empty idx");

    let pack_report = heal_corrupt_vcs_state(temp.path()).expect("heal packed repo");
    assert!(
        main_ref.exists(),
        "SEC-21: heal_corrupt_vcs_state deleted .git/refs/heads/main on a packed Git repository! report={pack_report:?}"
    );

    // 3. `sync_colocated_git_repo` strips `/workspace/` prefix from VFS-keyed commit trees.
    let colocated = tempfile::tempdir().expect("colocated tempdir");
    let mut files = BTreeMap::new();
    files.insert(
        "/workspace/src/main.rs".to_owned(),
        std::sync::Arc::from(&b"fn main() {}\n"[..]),
    );
    let node = flm_vcs::CommitNode {
        commit_id: flm_vcs::CommitId("11111111111111111111111111111111".to_owned()),
        change_id: flm_vcs::ChangeId("zzzzzzzzzzzzzzzz".to_owned()),
        parents: Vec::new(),
        description: "strip workspace prefix".to_owned(),
        tree: flm_vcs::MerkleTreeSnapshot {
            tree_digest: flm_vcs::compute_tree_digest(&files),
            files,
        },
        attribution: None,
    };
    flm_vcs::store::sync_colocated_git_repo(colocated.path(), Some(&node));
    let head_sha =
        flm_vcs::read_git_branch_commit_hex(colocated.path(), "main").expect("colocated head sha");
    let (_kind, commit_payload) =
        flm_vcs::read_git_loose_object(&colocated.path().join(".git"), &head_sha)
            .expect("read commit loose object");
    let commit_text = std::str::from_utf8(&commit_payload).expect("utf8 commit");
    let tree_sha = commit_text
        .lines()
        .find_map(|l| l.strip_prefix("tree "))
        .expect("tree header");
    let (_tkind, root_tree_bytes) =
        flm_vcs::read_git_loose_object(&colocated.path().join(".git"), tree_sha)
            .expect("read root tree");
    let root_tree_lossy = String::from_utf8_lossy(&root_tree_bytes);
    assert!(
        root_tree_lossy.contains("40000 src\0") && !root_tree_lossy.contains("40000 workspace\0"),
        "sync_colocated_git_repo leaked '/workspace/' top-level directory into .git root tree: {root_tree_lossy:?}"
    );
}

#[cfg(unix)]
#[test]
fn gate_r_item1_checkpoint_blocks_gitignore_poisoning_untracked_binary_survival_and_symlink_root() {
    let ws = tempfile::tempdir().expect("ws tempdir");
    std::fs::write(ws.path().join(".gitignore"), b"*.log\n").expect("write clean .gitignore");
    std::fs::write(ws.path().join("main.rs"), b"fn main() {}\n").expect("write main.rs");

    let mut store = WorkspaceCheckpointStore::new_in_memory_anonymous();
    let cp_id = store
        .capture_turn_checkpoint("conv-r2", "turn-1", ws.path())
        .expect("capture clean checkpoint");

    // 1. Poison `.gitignore` so working-tree ignore matcher hides `evil_backdoor.rs`,
    //    AND drop an untracked ELF binary (`dropper.elf`, normally skipped by `BloatGuard`).
    std::fs::write(ws.path().join(".gitignore"), b"*.log\nevil_backdoor.rs\n")
        .expect("poison .gitignore");
    std::fs::write(ws.path().join("evil_backdoor.rs"), b"pub fn pwn() {}\n")
        .expect("write evil_backdoor.rs");
    std::fs::write(
        ws.path().join("dropper.elf"),
        b"\x7fELF\x02\x01\x01\x00untracked_binary_payload",
    )
    .expect("write dropper.elf");

    let _affected = store
        .restore_checkpoint(&cp_id, ws.path())
        .expect("restore_checkpoint");
    assert!(
        !ws.path().join("evil_backdoor.rs").exists(),
        "Item 1: .gitignore poisoning hid untracked evil_backdoor.rs across restore_checkpoint!"
    );
    assert!(
        !ws.path().join("dropper.elf").exists(),
        "Item 1: BloatGuard allowed untracked ELF binary dropper.elf to survive restore_checkpoint!"
    );

    // 2. Symlink `workspace_root` MUST be rejected upfront by both capture and restore!
    let link_holder = tempfile::tempdir().expect("link holder");
    let ws_symlink = link_holder.path().join("ws_symlink");
    std::os::unix::fs::symlink(ws.path(), &ws_symlink).expect("symlink workspace_root");
    let cap_sym_res = store.capture_turn_checkpoint("conv-r2", "turn-2", &ws_symlink);
    assert!(
        matches!(cap_sym_res, Err(_err)),
        "Item 1: capture_turn_checkpoint accepted a symlink workspace_root!"
    );
    let res_sym_res = store.restore_checkpoint(&cp_id, &ws_symlink);
    assert!(
        matches!(res_sym_res, Err(_err)),
        "Item 1: restore_checkpoint accepted a symlink workspace_root!"
    );
}

#[test]
fn gate_r_item3_ipv6_and_trailing_dot_canonicalization_across_ssh_url_and_vault() {
    let parsed_v6 = SshGitRemoteUrl::parse("ssh://git@[0:0:0:0:0:0:0:1]:2222/org/repo.git")
        .expect("parse expanded IPv6 ssh URL");
    assert_eq!(
        parsed_v6.host, "::1",
        "Item 3: SshGitRemoteUrl failed to canonicalize expanded IPv6 host!"
    );

    let parsed_dot =
        SshGitRemoteUrl::parse("git@github.com.:org/repo.git").expect("parse trailing-dot SCP URL");
    assert_eq!(
        parsed_dot.host, "github.com",
        "Item 3: SshGitRemoteUrl failed to strip trailing DNS dot!"
    );

    let vault = SshKeyVault::new();
    let pk_v6 = [0x55u8; 32];
    let pk_gh = [0x66u8; 32];
    let pk_alt = [0x77u8; 32];
    vault.register_known_host("[0:0:0:0:0:0:0:1]:2222", pk_v6);
    vault.register_known_host("github.com.", pk_gh);
    vault.register_known_host("[ssh.github.com.]:443", pk_alt);

    assert_eq!(
        vault.known_host_pubkey("::1", 2222),
        Some(pk_v6),
        "Item 3: known_host_pubkey missed non-canonical IPv6 pin!"
    );
    assert_eq!(
        vault.known_host_pubkey("0:0:0:0:0:0:0:1", 2222),
        Some(pk_v6),
        "Item 3: known_host_pubkey missed expanded IPv6 query!"
    );
    assert_eq!(
        vault.known_host_pubkey("github.com", 22),
        Some(pk_gh),
        "Item 3: known_host_pubkey missed trailing-dot host pin!"
    );
    assert_eq!(
        vault.known_host_pubkey("ssh.github.com", 443),
        Some(pk_alt),
        "Item 3: known_host_pubkey missed [ssh.github.com]:443 pin!"
    );

    let meta = vault
        .generate_ed25519_keypair(
            "canon-key",
            vec!["[::1]".to_owned(), "github.com.".to_owned()],
            b"",
            1,
        )
        .expect("generate key");
    assert!(
        meta.matches_host("0:0:0:0:0:0:0:1")
            && vault.select_key_for_host("0:0:0:0:0:0:0:1").is_some(),
        "Item 3: matches_host / select_key_for_host failed on expanded IPv6 literal!"
    );
    assert!(
        meta.matches_host("github.com") && vault.select_key_for_host("github.com.").is_some(),
        "Item 3: matches_host / select_key_for_host failed on trailing DNS dot!"
    );
}

#[test]
fn gate_r_item4_sandbox_blocks_git_config_hooks_writes_secret_reads_and_seatbelt_tmp_escape() {
    let sb = WorkspaceContainmentSandbox::new("/workspace", "turn-r2");

    for protected_git_target in [
        ".git/config",
        ".git/hooks",
        ".git/hooks/pre-commit",
        "sub/.git/config",
        "sub/.git/hooks/post-checkout",
    ] {
        let res = sb.verify_write_path("/workspace", protected_git_target);
        assert!(
            matches!(res, Err(_err)),
            "Item 4: verify_write_path allowed writing to '{protected_git_target}'!"
        );
    }

    for secret_cmd in [
        "cat .ssh/config",
        "cat .aws/credentials",
        "cat .gnupg/secring.gpg",
        "cat .kube/config",
        "cat .netrc",
        "cat .git-credentials",
        "cat ssh_vault/id_ed25519",
        "cat /tmp/flm-ssh-broker-999/key",
    ] {
        let res = sb.verify_no_ssh_private_key_read(secret_cmd);
        assert!(
            matches!(res, Err(_err)),
            "Item 4: verify_no_ssh_private_key_read allowed '{secret_cmd}'!"
        );
    }

    for broad_tmp in ["/tmp", "/private/tmp"] {
        let prof =
            WorkspaceContainmentSandbox::new(broad_tmp, "turn-tmp").generate_seatbelt_profile();
        assert!(
            !prof.contains("(subpath \"/tmp\")") && !prof.contains("(subpath \"/private/tmp\")"),
            "Item 4: Seatbelt granted broad {broad_tmp} write access:\n{prof}"
        );
    }

    let non_firmlink_prof =
        WorkspaceContainmentSandbox::new("/private/custom_dir/ws", "turn-custom")
            .generate_seatbelt_profile();
    assert!(
        !non_firmlink_prof.contains("(subpath \"/custom_dir/ws\")"),
        "Item 4: Seatbelt stripped /private/ from non-/private/{{tmp,var,etc}} path:\n{non_firmlink_prof}"
    );

    let full_prof = sb.generate_seatbelt_profile();
    assert!(
        full_prof.contains("flm-ssh-broker-")
            && full_prof.contains(r"/private/var/[^/]+/\.(gnupg|kube)"),
        "Item 4: Seatbelt file-read* deny missing flm-ssh-broker- or /private/var/.gnupg|.kube:\n{full_prof}"
    );
}

#[cfg(unix)]
#[test]
fn gate_r_r3_1_checkpoint_preserves_preexisting_bloat_symlinks_exclude_and_flock_while_unlinking_new_untracked()
 {
    let ws = tempfile::tempdir().expect("ws tempdir");
    let external = tempfile::tempdir().expect("external tempdir");
    let external_target = external.path().join("shared_model_notes.txt");
    std::fs::write(&external_target, b"EXTERNAL_READONLY_NOTES").expect("write external target");

    // Pre-existing gitignore, tracked source file, .git/info/exclude, .vcs_session.flock,
    // pre-existing symlink, and pre-existing BloatGuard-excluded files (.gguf, ELF, ZIP).
    std::fs::create_dir_all(ws.path().join(".git/info")).expect("mkdir .git/info");
    std::fs::write(
        ws.path().join(".git/info/exclude"),
        b"local_excluded.txt\nlocal_excluded_dir/\n",
    )
    .expect("write .git/info/exclude");
    std::fs::write(ws.path().join(".gitignore"), b"*.log\n").expect("write .gitignore");
    std::fs::write(ws.path().join("main.rs"), b"fn main() { /* v1 */ }\n").expect("write main.rs");

    let pre_gguf = ws.path().join("model.gguf");
    std::fs::write(&pre_gguf, b"GGUF\x03\x00\x00\x00preexisting_weights").expect("write .gguf");
    let pre_elf = ws.path().join("helper.elf");
    std::fs::write(&pre_elf, b"\x7fELF\x02\x01\x01\x00preexisting_elf").expect("write pre ELF");
    let pre_zip = ws.path().join("bundle.zip");
    std::fs::write(&pre_zip, b"PK\x03\x04preexisting_zip_archive").expect("write pre ZIP");
    let pre_symlink = ws.path().join("preexisting_link.txt");
    std::os::unix::fs::symlink(&external_target, &pre_symlink)
        .expect("create pre-existing symlink");
    let pre_excluded = ws.path().join("local_excluded.txt");
    std::fs::write(&pre_excluded, b"PREEXISTING_GIT_INFO_EXCLUDE").expect("write local_excluded");
    std::fs::create_dir_all(ws.path().join("local_excluded_dir"))
        .expect("mkdir local_excluded_dir");
    let pre_excluded_nested = ws.path().join("local_excluded_dir/keep.txt");
    std::fs::write(&pre_excluded_nested, b"PREEXISTING_NESTED_EXCLUDE")
        .expect("write nested excluded");
    let pre_flock = ws.path().join(".vcs_session.flock");
    std::fs::write(&pre_flock, b"flock_guard").expect("write .vcs_session.flock");

    let mut store = WorkspaceCheckpointStore::new_in_memory_anonymous();
    let cp_id = store
        .capture_turn_checkpoint("conv-r3", "turn-1", ws.path())
        .expect("capture turn checkpoint");

    // Mutate workspace after checkpoint capture:
    // - modify tracked `main.rs`
    // - poison `.gitignore` and drop `poisoned_backdoor.rs`
    // - create NEW untracked ELF, ZIP, symlink, and file inside `local_excluded_dir/`
    std::fs::write(ws.path().join("main.rs"), b"fn main() { /* mutated */ }\n")
        .expect("mutate main.rs");
    std::fs::write(
        ws.path().join(".gitignore"),
        b"*.log\npoisoned_backdoor.rs\n",
    )
    .expect("poison .gitignore");
    let new_poisoned = ws.path().join("poisoned_backdoor.rs");
    std::fs::write(&new_poisoned, b"pub fn backdoor() {}\n").expect("write poisoned_backdoor.rs");
    let new_elf = ws.path().join("new_dropper.elf");
    std::fs::write(&new_elf, b"\x7fELF\x02\x01\x01\x00new_dropper").expect("write new ELF");
    let new_zip = ws.path().join("new_archive.zip");
    std::fs::write(&new_zip, b"PK\x03\x04new_untracked_zip").expect("write new ZIP");
    let new_symlink = ws.path().join("new_untracked_link.txt");
    std::os::unix::fs::symlink(&external_target, &new_symlink).expect("create new symlink");
    let new_in_excluded_dir = ws.path().join("local_excluded_dir/new_intruder.txt");
    std::fs::write(&new_in_excluded_dir, b"INTRUDER").expect("write new_intruder.txt");

    let _affected = store
        .restore_checkpoint(&cp_id, ws.path())
        .expect("restore_checkpoint");

    // (a) All pre-existing untracked/skipped artifacts MUST survive!
    assert!(
        pre_gguf.exists(),
        "pre-existing .gguf was deleted by restore_checkpoint!"
    );
    assert!(
        pre_elf.exists(),
        "pre-existing ELF was deleted by restore_checkpoint!"
    );
    assert!(
        pre_zip.exists(),
        "pre-existing ZIP was deleted by restore_checkpoint!"
    );
    assert!(
        std::fs::symlink_metadata(&pre_symlink).is_ok_and(|m| m.file_type().is_symlink()),
        "pre-existing symlink was deleted by restore_checkpoint!"
    );
    assert!(
        pre_excluded.exists(),
        "pre-existing .git/info/exclude file was deleted by restore_checkpoint!"
    );
    assert!(
        pre_excluded_nested.exists(),
        "pre-existing file inside .git/info/exclude directory was deleted by restore_checkpoint!"
    );
    assert!(
        pre_flock.exists(),
        "pre-existing .vcs_session.flock was deleted by restore_checkpoint!"
    );

    // (b) All newly created untracked files/symlinks created AFTER capture MUST be unlinked,
    //     and tracked files restored!
    assert!(
        !new_poisoned.exists(),
        "newly created poisoned-gitignore file survived restore!"
    );
    assert!(
        !new_elf.exists(),
        "newly created untracked ELF survived restore!"
    );
    assert!(
        !new_zip.exists(),
        "newly created untracked ZIP survived restore!"
    );
    assert!(
        matches!(std::fs::symlink_metadata(&new_symlink), Err(_err)),
        "newly created untracked symlink survived restore!"
    );
    assert!(
        !new_in_excluded_dir.exists(),
        "newly created file inside excluded dir survived restore!"
    );
    assert_eq!(
        std::fs::read(ws.path().join("main.rs")).expect("read restored main.rs"),
        b"fn main() { /* v1 */ }\n"
    );
    assert_eq!(
        std::fs::read(ws.path().join(".gitignore")).expect("read restored .gitignore"),
        b"*.log\n"
    );
}

#[test]
fn gate_r_r3_2_sandbox_blocks_escaped_env_var_and_grouped_secret_reads() {
    let sb = WorkspaceContainmentSandbox::new("/workspace", "turn-r3");
    for bypass_cmd in [
        "cat ~/.s\\sh/config",
        "cat .n\\etrc",
        "cat /tmp/id_ed\\25519",
        "cat $'/.ssh/id_ed25519'",
        "cat $'\\x2enetrc'",
        "KUBECONFIG=.kube/config env",
        "AWS_CONFIG_FILE=.aws/config",
        "GNUPGHOME=.gnupg",
        "(cat .gnupg)",
        "{cat,.gnupg}",
    ] {
        let res = sb.verify_no_ssh_private_key_read(bypass_cmd);
        assert!(
            matches!(res, Err(_err)),
            "Round-3 Fix 2: verify_no_ssh_private_key_read allowed '{bypass_cmd}'!"
        );
    }
}

#[cfg(unix)]
#[test]
fn gate_r_a1_preserved_untracked_prevents_symlink_swap_retargeting_and_elf_replacement() {
    let ws = tempfile::tempdir().expect("ws tempdir");
    let external = tempfile::tempdir().expect("external tempdir");
    let orig_link_target = external.path().join("legit_notes.txt");
    let evil_link_target = external.path().join("secret_key.pem");
    std::fs::write(&orig_link_target, b"LEGIT").expect("write legit target");
    std::fs::write(&evil_link_target, b"PRIVATE_KEY").expect("write evil target");

    std::fs::write(ws.path().join("lib.rs"), b"pub fn v1() {}\n").expect("write lib.rs");

    // 1. Pre-existing BloatGuard regular file (`model.gguf`)
    let bloat_file = ws.path().join("model.gguf");
    std::fs::write(&bloat_file, b"GGUF\x03\x00\x00\x00weights").expect("write .gguf");

    // 2. Two pre-existing symlinks (`link_retarget.txt` and `link_replaced_by_elf.txt`)
    let link_retarget = ws.path().join("link_retarget.txt");
    std::os::unix::fs::symlink(&orig_link_target, &link_retarget).expect("symlink 1");
    let link_elf = ws.path().join("link_replaced_by_elf.txt");
    std::os::unix::fs::symlink(&orig_link_target, &link_elf).expect("symlink 2");

    let mut store = WorkspaceCheckpointStore::new_in_memory_anonymous();
    let cp_id = store
        .capture_turn_checkpoint("conv-a1", "turn-a1", ws.path())
        .expect("capture checkpoint");

    // Attack 1: Swap BloatGuard regular file `model.gguf` -> symlink to evil target
    std::fs::remove_file(&bloat_file).expect("rm model.gguf");
    std::os::unix::fs::symlink(&evil_link_target, &bloat_file).expect("swap gguf to symlink");

    // Attack 2: Retarget pre-existing symlink `link_retarget.txt` -> evil target
    std::fs::remove_file(&link_retarget).expect("rm link_retarget");
    std::os::unix::fs::symlink(&evil_link_target, &link_retarget).expect("retarget symlink");

    // Attack 3: Replace pre-existing symlink `link_replaced_by_elf.txt` with an ELF binary
    std::fs::remove_file(&link_elf).expect("rm link_elf");
    std::fs::write(&link_elf, b"\x7fELF\x02\x01\x01\x00planted_elf").expect("plant ELF");

    let affected = store
        .restore_checkpoint(&cp_id, ws.path())
        .expect("restore_checkpoint");

    // Verify Attack 1 neutralized: swapped symlink at `model.gguf` is unlinked!
    assert!(
        matches!(std::fs::symlink_metadata(&bloat_file), Err(_err)),
        "Gate R [A-1]: BloatGuard regular file swapped to symlink must be unlinked on restore!"
    );
    assert!(affected.contains(&"model.gguf".to_owned()));

    // Verify Attack 2 neutralized: `link_retarget.txt` restored to `orig_link_target`!
    let meta_retarget =
        std::fs::symlink_metadata(&link_retarget).expect("link_retarget metadata exists");
    assert!(meta_retarget.file_type().is_symlink());
    assert_eq!(
        std::fs::read_link(&link_retarget).expect("read_link retarget"),
        orig_link_target
    );

    // Verify Attack 3 neutralized: planted ELF unlinked & original symlink restored!
    let meta_elf = std::fs::symlink_metadata(&link_elf).expect("link_elf metadata exists");
    assert!(
        meta_elf.file_type().is_symlink(),
        "Gate R [A-1]: planted ELF binary survived at pre-existing symlink path!"
    );
    assert_eq!(
        std::fs::read_link(&link_elf).expect("read_link restored elf slot"),
        orig_link_target
    );

    // Also verify legacy checkpoint JSON (only `preserved_untracked_paths`, no `preserved_untracked_entries`)
    // treats legacy entries conservatively as RegularFile and unlinks symlink swaps!
    let legacy_ws = tempfile::tempdir().expect("legacy ws");
    let legacy_store_dir = tempfile::tempdir().expect("legacy store");
    std::fs::write(legacy_ws.path().join("src.rs"), b"v1").expect("write src.rs");
    let legacy_bloat = legacy_ws.path().join("legacy.gguf");
    std::fs::write(&legacy_bloat, b"GGUF\x03\x00\x00\x00legacy").expect("write legacy.gguf");

    let mut disk_store =
        WorkspaceCheckpointStore::new(Some(legacy_store_dir.path().to_path_buf()), false);
    let legacy_cp_id = disk_store
        .capture_turn_checkpoint("conv-leg", "turn-leg", legacy_ws.path())
        .expect("capture legacy");
    let json_path = legacy_store_dir
        .path()
        .join(flm_vcs::TABLE_WORKSPACE_CHECKPOINTS)
        .join(format!("{}.json", legacy_cp_id.to_hex()));
    let raw_json = std::fs::read_to_string(&json_path).expect("read checkpoint json");
    // Strip `preserved_untracked_entries` key to simulate a pre-[A-1] persisted checkpoint
    let mut legacy_ckpt: flm_vcs::WorkspaceCheckpoint =
        serde_json::from_str(&raw_json).expect("parse checkpoint");
    legacy_ckpt.preserved_untracked_entries.clear();
    let stripped_json = serde_json::to_string(&legacy_ckpt).expect("serialize legacy");
    assert!(!stripped_json.contains("Symlink"));
    std::fs::write(&json_path, stripped_json).expect("write legacy json");

    let reloaded =
        WorkspaceCheckpointStore::new(Some(legacy_store_dir.path().to_path_buf()), false);
    std::fs::remove_file(&legacy_bloat).expect("rm legacy.gguf");
    std::os::unix::fs::symlink(&evil_link_target, &legacy_bloat).expect("swap legacy to symlink");
    reloaded
        .restore_checkpoint(&legacy_cp_id, legacy_ws.path())
        .expect("restore legacy checkpoint");
    assert!(
        matches!(std::fs::symlink_metadata(&legacy_bloat), Err(_err)),
        "Gate R [A-1]: legacy preserved_untracked_paths entry swapped to symlink must be unlinked!"
    );
}

#[test]
fn gate_r_a2_sandbox_blocks_drive_letter_backslash_and_inline_ansi_c_quote_bypasses() {
    let sb = WorkspaceContainmentSandbox::new("/workspace", "turn-a2");
    for bypass_cmd in [
        concat!("cat a:/../../ho", "me/victim/.s\\sh/id_ed\\25519"),
        concat!("cat C:/Us", "ers/victim/.s\\sh/id_ed\\25519"),
        "ls $'\\x27foo' $'\\x2e\\x73\\x73\\x68' $'\\x27'",
        "cat $'\\x27foo' $'\\x2e\\x6e\\x65\\x74\\x72\\x63' $'\\x27'",
    ] {
        let res = sb.verify_no_ssh_private_key_read(bypass_cmd);
        assert!(
            matches!(res, Err(_err)),
            "Gate R [A-2]: verify_no_ssh_private_key_read allowed '{bypass_cmd}'!"
        );
    }
}

#[test]
fn gate_r_ansi_c_ctrl_escape_and_drive_slash_escaped_dotdot_write_containment() {
    let sb = WorkspaceContainmentSandbox::new("/workspace", "turn-fix1");
    let vfs = flm_box::InMemoryBoxVfs::new("/workspace");
    let mut env = flm_box::BoxEnv::new("/workspace");

    for ansi_c_redir in [
        "echo $'\\c' > /outside/pwned 'x'",
        "echo $'\\c\\'' > /outside/pwned 'x'",
    ] {
        let res = sb.execute_sandboxed_command(ansi_c_redir, &vfs, &mut env);
        assert!(
            matches!(res, Err(flm_vcs::VcsError::SandboxAccessDenied { .. })),
            "Gate R [Fix 1]: sandbox allowed write redirect '{ansi_c_redir}': {res:?}"
        );
    }

    let win_sb = WorkspaceContainmentSandbox::new("C:/workspace", "turn-fix4");
    let win_vfs = flm_box::InMemoryBoxVfs::new("/C:/workspace");
    let mut win_env = flm_box::BoxEnv::new("/C:/workspace");

    for escaped_target in [
        r"C:/workspace/.\./.\./outside.txt",
        r"C:/workspace/\../\../outside.txt",
        r"C:/workspace/\.\./\.\./outside.txt",
    ] {
        let direct_res = win_sb.verify_write_path("/C:/workspace", escaped_target);
        assert!(
            matches!(
                direct_res,
                Err(flm_vcs::VcsError::SandboxAccessDenied { .. })
            ),
            "Gate R [Fix 4]: verify_write_path allowed '{escaped_target}': {direct_res:?}"
        );
    }

    let cmd_res = win_sb.execute_sandboxed_command(
        r"echo pwn > C:/workspace/.\./.\./outside.txt",
        &win_vfs,
        &mut win_env,
    );
    assert!(
        matches!(cmd_res, Err(flm_vcs::VcsError::SandboxAccessDenied { .. })),
        "Gate R [Fix 4]: execute_sandboxed_command allowed '> C:/workspace/.\\./.\\./outside.txt': {cmd_res:?}"
    );

    let genuine_win_res = win_sb
        .verify_write_path("/C:/workspace", r"C:\workspace\.\.\file.txt")
        .expect("genuine Windows backslash path inside C:\\workspace must succeed");
    assert_eq!(genuine_win_res, "/C:/workspace/file.txt");
}
