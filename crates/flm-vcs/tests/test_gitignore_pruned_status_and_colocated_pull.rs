// verification-level: V5
//! Integration tests verifying:
//! 1. `OsBoxVfs::snapshot_files` prunes `.gitignore`-excluded directories (such as
//!    `app/major_screens_audit/`) *before* `read_dir` / `std::fs::read`, while preserving
//!    re-included files (`!.env.example`) and maintaining full `HostSnapshotCache` coherence.
//! 2. `JjWorkspaceEngine` resolves colocated `.git/config` branch and named remotes (`upstream`,
//!    `origin`) when `.jj/repo/store/remote_url` is absent, parents `origin/main` along its own
//!    remote lineage rather than local `HEAD`, and performs a 3-way merge + upstream file
//!    deletion on `git pull`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use flm_box::{BoxEnv, BoxVfs, InMemoryBoxVfs, OsBoxVfs, execute_pipeline};
use flm_vcs::{JjVcsBoxCommandHandler, JjWorkspaceEngine, spawn_loopback_smart_http_git_server};

#[test]
fn test_os_box_vfs_prunes_gitignored_directories_before_readdir_and_keeps_cache_coherent()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();

    std::fs::write(
        root.join(".gitignore"),
        "app/major_screens_audit/\n.env\n.env.*\n!.env.example\n*.ignored_ext\n",
    )?;
    std::fs::write(root.join(".env"), "SECRET_TOKEN=must_not_be_read\n")?;
    std::fs::write(root.join(".env.example"), "SECRET_TOKEN=placeholder\n")?;
    std::fs::create_dir_all(root.join("src"))?;
    std::fs::write(root.join("src/lib.rs"), "pub const VERSION: u32 = 1;\n")?;
    std::fs::write(root.join("src/scratch.ignored_ext"), "ignored scratch\n")?;

    let audit_dir = root.join("app/major_screens_audit");
    std::fs::create_dir_all(&audit_dir)?;
    for idx in 0..250_u32 {
        std::fs::write(
            audit_dir.join(format!("cycle_{idx:05}_surface.png")),
            b"\x89PNG\r\n\x1a\nfake-png-payload",
        )?;
    }

    #[cfg(unix)]
    let locked_subdir = {
        use std::os::unix::fs::PermissionsExt as _;
        let sub = audit_dir.join("unreadable_probe_dir");
        std::fs::create_dir_all(&sub)?;
        std::fs::write(sub.join("inside.txt"), b"unreachable")?;
        std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o000))?;
        sub
    };

    let host_str = root.to_string_lossy().into_owned();
    let vfs = Arc::new(OsBoxVfs::with_virtual_root(&host_str, "/workspace"));
    let engine = Arc::new(Mutex::new(JjWorkspaceEngine::new_box_vfs(
        vfs.clone(),
        "/workspace",
    )?));
    let handler = Arc::new(JjVcsBoxCommandHandler::new(engine));
    let mut env = BoxEnv::new("/workspace").with_external_handler(handler);

    let status_clean = execute_pipeline("git status", vfs.as_ref(), &mut env)?;
    assert!(status_clean.is_success(), "status failed: {status_clean:?}");
    assert!(status_clean.stdout.contains("working tree clean"));

    let snap1 = vfs.snapshot_files()?;
    assert!(snap1.contains_key("/workspace/src/lib.rs"));
    assert!(snap1.contains_key("/workspace/.env.example"));
    assert!(!snap1.contains_key("/workspace/.env"));
    assert!(!snap1.contains_key("/workspace/src/scratch.ignored_ext"));
    assert!(
        !snap1.keys().any(|k| k.contains("major_screens_audit")),
        "gitignored directory must be pruned completely: {:?}",
        snap1.keys().collect::<Vec<_>>()
    );

    // Second snapshot hits HostSnapshotCache for unchanged files AND LockedWorkingCopy::snapshot
    // shares the exact same reference-counted Arc<[u8]> allocation (zero byte-buffer copying).
    let snap2 = vfs.snapshot_files()?;
    assert_eq!(snap1, snap2);
    let wc_snap_a = flm_vcs::LockedWorkingCopy::new(vfs.as_ref(), "/workspace").snapshot()?;
    let wc_snap_b = flm_vcs::LockedWorkingCopy::new(vfs.as_ref(), "/workspace").snapshot()?;
    assert!(
        Arc::ptr_eq(
            wc_snap_a
                .files
                .get("/workspace/src/lib.rs")
                .ok_or("missing lib.rs in wc_snap_a")?,
            wc_snap_b
                .files
                .get("/workspace/src/lib.rs")
                .ok_or("missing lib.rs in wc_snap_b")?,
        ),
        "unchanged LockedWorkingCopy::snapshot must share Arc<[u8]> with zero byte copies"
    );

    // Same-length VFS overwrite must invalidate cache immediately even within the same tick,
    // while unchanged sibling files (.env.example) continue sharing their existing Arc<[u8]>!
    vfs.write_file("/workspace/src/lib.rs", b"pub const VERSION: u32 = 2;\n")?;
    let wc_snap_c = flm_vcs::LockedWorkingCopy::new(vfs.as_ref(), "/workspace").snapshot()?;
    assert!(
        Arc::ptr_eq(
            wc_snap_a
                .files
                .get("/workspace/.env.example")
                .ok_or("missing .env.example in wc_snap_a")?,
            wc_snap_c
                .files
                .get("/workspace/.env.example")
                .ok_or("missing .env.example in wc_snap_c")?,
        ),
        "unchanged sibling files must keep sharing Arc<[u8]> even when another file changes"
    );
    let snap3 = vfs.snapshot_files()?;
    assert_eq!(
        snap3.get("/workspace/src/lib.rs").map(Vec::as_slice),
        Some(&b"pub const VERSION: u32 = 2;\n"[..])
    );

    let status_dirty = execute_pipeline("git status -s", vfs.as_ref(), &mut env)?;
    assert!(status_dirty.is_success());
    assert!(
        status_dirty.stdout.contains("M  /workspace/src/lib.rs"),
        "expected modified src/lib.rs in short status, got: {}",
        status_dirty.stdout
    );

    // Rename & remove must also keep cache coherent
    vfs.rename_path("/workspace/src/lib.rs", "/workspace/src/lib_v2.rs")?;
    let snap4 = vfs.snapshot_files()?;
    assert!(!snap4.contains_key("/workspace/src/lib.rs"));
    assert!(snap4.contains_key("/workspace/src/lib_v2.rs"));

    vfs.remove_file("/workspace/src/lib_v2.rs")?;
    let snap5 = vfs.snapshot_files()?;
    assert!(!snap5.contains_key("/workspace/src/lib_v2.rs"));

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&locked_subdir, std::fs::Permissions::from_mode(0o755))?;
    }

    Ok(())
}

#[test]
fn test_colocated_git_config_remote_resolution_dag_lineage_and_three_way_git_pull()
-> Result<(), Box<dyn std::error::Error>> {
    let mut initial_remote = BTreeMap::new();
    initial_remote.insert(
        "src/shared.rs".to_owned(),
        b"fn alpha() -> i32 {\n    1\n}\n\nfn omega() -> i32 {\n    10\n}\n".to_vec(),
    );
    initial_remote.insert(
        "src/obsolete.rs".to_owned(),
        b"pub const LEGACY: bool = true;\n".to_vec(),
    );

    let (http_addr, remote_state) =
        spawn_loopback_smart_http_git_server("ferrislm/ferrislm.git", initial_remote.clone())?;
    let _loopback_guard =
        flm_vcs::git_smart_http::ScopedLoopbackTestGuard::allow_port(http_addr.port());
    let remote_url = format!(
        "http://127.0.0.1:{}/ferrislm/ferrislm.git",
        http_addr.port()
    );

    // Initialize a colocated workspace that ONLY has `.git/config` (`remote "upstream"`),
    // with NO `.jj/repo/store/remote_url`.
    let vfs: Arc<dyn BoxVfs> = Arc::new(InMemoryBoxVfs::new("/workspace"));
    for (rel, bytes) in &initial_remote {
        vfs.write_file(&format!("/workspace/{rel}"), bytes)?;
    }
    let git_config = format!(
        "[core]\n\trepositoryformatversion = 0\n[remote \"upstream\"]\n\turl = {remote_url}\n\tfetch = +refs/heads/*:refs/remotes/upstream/*\n[branch \"main\"]\n\tremote = upstream\n\tmerge = refs/heads/main\n"
    );
    vfs.write_file("/workspace/.git/config", git_config.as_bytes())?;

    let engine = Arc::new(Mutex::new(JjWorkspaceEngine::new_box_vfs(
        vfs.clone(),
        "/workspace",
    )?));
    let resolved_url = engine.lock().map_err(|e| e.to_string())?.remote_url();
    assert_eq!(resolved_url.as_deref(), Some(remote_url.as_str()));

    let handler = Arc::new(JjVcsBoxCommandHandler::new(Arc::clone(&engine)));
    let mut env = BoxEnv::new("/workspace").with_external_handler(handler);

    // First `git fetch upstream` establishes `origin/main` base snapshot from named remote `upstream`
    let fetch_out = execute_pipeline("git fetch upstream", vfs.as_ref(), &mut env)?;
    assert!(
        fetch_out.is_success(),
        "git fetch upstream failed: {fetch_out:?}"
    );
    let first_remote_cid = engine
        .lock()
        .map_err(|e| e.to_string())?
        .resolve_revision("origin/main")
        .ok_or("missing origin/main after first fetch")?;

    // Local workspace edits top function `alpha()`, adds `src/local_only.rs`, and commits `L1`
    vfs.write_file(
        "/workspace/src/shared.rs",
        b"fn alpha() -> i32 {\n    2\n}\n\nfn omega() -> i32 {\n    10\n}\n",
    )?;
    vfs.write_file(
        "/workspace/src/local_only.rs",
        b"pub const LOCAL_FEATURE: bool = true;\n",
    )?;
    let local_commit_out =
        execute_pipeline("git commit -m \"local alpha edit\"", vfs.as_ref(), &mut env)?;
    assert!(local_commit_out.is_success());
    let local_head_cid = engine
        .lock()
        .map_err(|e| e.to_string())?
        .jj_commit_id()
        .clone();
    assert_ne!(local_head_cid, first_remote_cid);

    // Upstream edits bottom function `omega()`, adds `src/upstream_new.rs`, and deletes `src/obsolete.rs`
    {
        let mut srv = remote_state.lock().map_err(|e| e.to_string())?;
        let _prev = srv.insert(
            "src/shared.rs".to_owned(),
            b"fn alpha() -> i32 {\n    1\n}\n\nfn omega() -> i32 {\n    99\n}\n".to_vec(),
        );
        let _prev_new = srv.insert(
            "src/upstream_new.rs".to_owned(),
            b"pub const UPSTREAM_FEATURE: bool = true;\n".to_vec(),
        );
        let _removed = srv.remove("src/obsolete.rs");
    }

    // Second `git fetch upstream` MUST parent the new `origin/main` commit on `first_remote_cid`,
    // NEVER on `local_head_cid` (`saved_head`).
    let second_fetch_result = execute_pipeline("git fetch upstream", vfs.as_ref(), &mut env)?;
    assert!(second_fetch_result.is_success());
    let (second_remote_cid, second_remote_parents, active_head_after_fetch) = {
        let guard = engine.lock().map_err(|e| e.to_string())?;
        let rcid = guard
            .resolve_revision("origin/main")
            .ok_or("missing origin/main after second fetch")?;
        let parents = guard
            .get_commit(&rcid)
            .ok_or("missing commit node for origin/main")?
            .parents
            .clone();
        let head_now = guard.jj_commit_id().clone();
        drop(guard);
        (rcid, parents, head_now)
    };
    assert_eq!(active_head_after_fetch, local_head_cid);
    assert_eq!(
        second_remote_parents,
        vec![first_remote_cid],
        "origin/main must descend from previous origin/main, never from local HEAD"
    );
    assert!(!second_remote_parents.contains(&local_head_cid));

    // Zero-arg `git pull` resolves `[branch "main"] remote = upstream` from `.git/config` and 3-way merges
    let pull_out = execute_pipeline("git pull", vfs.as_ref(), &mut env)?;
    assert!(pull_out.is_success(), "git pull failed: {pull_out:?}");
    let merge_parents = {
        let guard = engine.lock().map_err(|e| e.to_string())?;
        let head = guard.jj_commit_id().clone();
        let parents = guard
            .get_commit(&head)
            .ok_or("missing merge commit")?
            .parents
            .clone();
        drop(guard);
        parents
    };
    assert_eq!(merge_parents, vec![local_head_cid, second_remote_cid]);

    let merged_shared = vfs.read_to_string("/workspace/src/shared.rs")?;
    assert!(
        merged_shared.contains("    2\n") && merged_shared.contains("    99\n"),
        "expected 3-way merged shared.rs preserving both local and upstream hunks, got:\n{merged_shared}"
    );
    assert!(
        vfs.exists("/workspace/src/local_only.rs"),
        "local-only file must be preserved across git pull"
    );
    assert!(
        vfs.exists("/workspace/src/upstream_new.rs"),
        "new upstream file must be materialized by git pull"
    );
    assert!(
        !vfs.exists("/workspace/src/obsolete.rs"),
        "unchanged file deleted upstream must be removed by git pull"
    );

    Ok(())
}

#[test]
fn test_rg_and_fd_prune_gitignored_paths_by_default_and_honor_unrestricted_flag()
-> Result<(), Box<dyn std::error::Error>> {
    let vfs = InMemoryBoxVfs::new("/workspace");
    vfs.write_file(
        "/workspace/.gitignore",
        b"app/major_screens_audit/\n*.ignored_log\n.env\n!.env.example\n",
    )?;
    vfs.write_file(
        "/workspace/src/lib.rs",
        b"pub const NEEDLE_TOKEN: &str = \"visible_hit\";\n",
    )?;
    vfs.write_file(
        "/workspace/app/major_screens_audit/dump.txt",
        b"NEEDLE_TOKEN inside ignored audit dir\n",
    )?;
    vfs.write_file(
        "/workspace/debug.ignored_log",
        b"NEEDLE_TOKEN inside ignored log\n",
    )?;
    vfs.write_file("/workspace/.env", b"NEEDLE_TOKEN=secret\n")?;
    vfs.write_file("/workspace/.env.example", b"NEEDLE_TOKEN=example\n")?;

    let mut env = BoxEnv::new("/workspace");

    let rg_default = execute_pipeline("rg NEEDLE_TOKEN", &vfs, &mut env)?;
    assert!(rg_default.is_success());
    assert!(rg_default.stdout.contains("src/lib.rs"));
    assert!(!rg_default.stdout.contains("major_screens_audit"));
    assert!(!rg_default.stdout.contains("debug.ignored_log"));

    let rg_hidden = execute_pipeline("rg --hidden NEEDLE_TOKEN", &vfs, &mut env)?;
    assert!(rg_hidden.is_success());
    assert!(rg_hidden.stdout.contains(".env.example"));
    assert!(!rg_hidden.stdout.contains(".env:"));

    let rg_unrestricted = execute_pipeline("rg -u NEEDLE_TOKEN", &vfs, &mut env)?;
    assert!(rg_unrestricted.is_success());
    assert!(
        rg_unrestricted
            .stdout
            .contains("major_screens_audit/dump.txt")
    );
    assert!(rg_unrestricted.stdout.contains("debug.ignored_log"));

    let fd_default = execute_pipeline("fd", &vfs, &mut env)?;
    assert!(fd_default.is_success());
    assert!(fd_default.stdout.contains("src/lib.rs"));
    assert!(!fd_default.stdout.contains("major_screens_audit"));
    assert!(!fd_default.stdout.contains("debug.ignored_log"));

    let fd_no_ignore = execute_pipeline("fd --no-ignore", &vfs, &mut env)?;
    assert!(fd_no_ignore.is_success());
    assert!(fd_no_ignore.stdout.contains("major_screens_audit/dump.txt"));

    Ok(())
}

#[test]
fn test_compact_content_addressed_vcs_state_json_deduplicates_blobs_across_commits()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let host_str = tmp.path().to_string_lossy().into_owned();
    let vfs = Arc::new(OsBoxVfs::with_virtual_root(&host_str, "/workspace"));

    let large_source =
        "pub fn compute_step(x: u64) -> u64 { x.wrapping_mul(6364136223846793005) }\n".repeat(900);
    assert!(large_source.len() > 60_000);
    vfs.write_file("/workspace/src/heavy.rs", large_source.as_bytes())?;
    vfs.write_file("/workspace/src/counter.rs", b"pub const STEP: u32 = 0;\n")?;

    // Verify zero-copy Arc<[u8]> + precomputed SHA-256 across repeated OsBoxVfs::snapshot_entries calls
    let entries_a = vfs.snapshot_entries()?;
    let entries_b = vfs.snapshot_entries()?;
    let heavy_a = entries_a
        .get("/workspace/src/heavy.rs")
        .ok_or("missing heavy.rs in snapshot_entries")?;
    let heavy_b = entries_b
        .get("/workspace/src/heavy.rs")
        .ok_or("missing heavy.rs in second snapshot_entries")?;
    assert!(
        Arc::ptr_eq(&heavy_a.bytes, &heavy_b.bytes),
        "unchanged file must share Arc<[u8]> across snapshots without re-reading or cloning"
    );
    assert!(heavy_a.cached_sha256.is_some());

    let mut commit_ids = Vec::new();
    {
        let mut engine = JjWorkspaceEngine::new_box_vfs(vfs.clone(), "/workspace")?;
        for step in 1..=5_u32 {
            vfs.write_file(
                "/workspace/src/counter.rs",
                format!("pub const STEP: u32 = {step};\n").as_bytes(),
            )?;
            let cid = engine.commit_working_copy(&format!("step {step}"))?;
            commit_ids.push((step, cid));
        }
    }

    // 5 commits * 64 KiB inline JSON byte arrays would exceed 1.2 MiB; compact state must be < 8 KiB
    let state_bytes = vfs.read_file("/workspace/.jj/vcs_state.json")?;
    assert!(
        state_bytes.len() < 8_192,
        "expected compact content-addressed vcs_state.json (< 8 KiB), got {} bytes",
        state_bytes.len()
    );

    // Reopen workspace from disk and verify every commit's full tree hydrates from .jj/repo/store/blobs/
    // AND shares a single reference-counted `Arc<[u8]>` allocation across all 5 commits!
    let reopened = JjWorkspaceEngine::new_box_vfs(vfs, "/workspace")?;
    let mut first_heavy_arc: Option<Arc<[u8]>> = None;
    for (step, cid) in commit_ids {
        let node = reopened.get_commit(&cid).ok_or("missing reopened commit")?;
        let heavy_arc = node
            .tree
            .files
            .get("/workspace/src/heavy.rs")
            .ok_or("missing heavy.rs in commit")?;
        assert_eq!(heavy_arc.as_ref(), large_source.as_bytes());
        if let Some(ref prev_arc) = first_heavy_arc {
            assert!(
                Arc::ptr_eq(prev_arc, heavy_arc),
                "hydrated commits must share the same Arc<[u8]> allocation for unchanged heavy.rs"
            );
        } else {
            first_heavy_arc = Some(Arc::clone(heavy_arc));
        }
        let expected_counter = format!("pub const STEP: u32 = {step};\n");
        assert_eq!(
            node.tree
                .files
                .get("/workspace/src/counter.rs")
                .map(AsRef::as_ref),
            Some(expected_counter.as_bytes())
        );
    }

    Ok(())
}

#[test]
fn test_pure_rust_sshv2_git_receive_pack_push_updates_remote_and_origin_main()
-> Result<(), Box<dyn std::error::Error>> {
    use base64::Engine as _;
    use flm_vcs::{
        GitSshTransportMode, SshKeyVault, set_workspace_ssh_vault,
        spawn_loopback_ssh_git_receive_pack_server,
    };

    let mut initial_remote = BTreeMap::new();
    initial_remote.insert(
        "src/lib.rs".to_owned(),
        b"pub const REMOTE_VER: u32 = 1;\n".to_vec(),
    );

    let vault = SshKeyVault::new();
    vault.set_transport_mode(GitSshTransportMode::InProcessPureRustSsh);
    vault.register_known_host(
        "127.0.0.1",
        flm_vcs::ssh_transport::loopback_sshd_test_host_pubkey()?,
    );
    let key_meta = vault.generate_ed25519_keypair(
        "SSH-Push-Key",
        vec!["127.0.0.1".to_owned()],
        b"ssh-receive-pack-ed25519-seed-01",
        1_758_900_000_000,
    )?;
    let b64_part = key_meta
        .public_key_openssh
        .split_whitespace()
        .nth(1)
        .unwrap_or("");
    let pub_wire = base64::engine::general_purpose::STANDARD.decode(b64_part)?;
    let tail_slice = pub_wire
        .get(pub_wire.len().saturating_sub(32)..)
        .ok_or("short Ed25519 public key wire")?;
    let mut client_pub = [0u8; 32];
    client_pub.copy_from_slice(tail_slice);

    let (ssh_addr, remote_files) =
        spawn_loopback_ssh_git_receive_pack_server(client_pub, initial_remote)?;
    vault.register_known_host(
        &format!("[127.0.0.1]:{}", ssh_addr.port()),
        flm_vcs::ssh_transport::loopback_sshd_test_host_pubkey()?,
    );
    let ssh_url = format!(
        "ssh://git@127.0.0.1:{}/ferrislm/ferrislm.git",
        ssh_addr.port()
    );

    let vfs: Arc<dyn BoxVfs> = Arc::new(InMemoryBoxVfs::new("/workspace"));
    set_workspace_ssh_vault("/workspace", vault);
    vfs.write_file("/workspace/src/lib.rs", b"pub const REMOTE_VER: u32 = 2;\n")?;
    vfs.write_file(
        "/workspace/src/pushed_over_ssh.rs",
        b"pub const VIA_SSH_RECEIVE_PACK: bool = true;\n",
    )?;

    let engine = Arc::new(Mutex::new(JjWorkspaceEngine::new_box_vfs(
        vfs.clone(),
        "/workspace",
    )?));
    engine
        .lock()
        .map_err(|e| e.to_string())?
        .set_remote_url(&ssh_url)?;

    let handler = Arc::new(JjVcsBoxCommandHandler::new(Arc::clone(&engine)));
    let mut env = BoxEnv::new("/workspace").with_external_handler(handler);

    let commit_out = execute_pipeline("git commit -m \"v2 over ssh\"", vfs.as_ref(), &mut env)?;
    assert!(commit_out.is_success());

    let push_out = execute_pipeline("git push origin main", vfs.as_ref(), &mut env)?;
    assert!(push_out.is_success(), "SSH git push failed: {push_out:?}");

    let received = remote_files.lock().map_err(|e| e.to_string())?.clone();
    assert_eq!(
        received.get("src/lib.rs").map(Vec::as_slice),
        Some(&b"pub const REMOTE_VER: u32 = 2;\n"[..])
    );
    assert_eq!(
        received.get("src/pushed_over_ssh.rs").map(Vec::as_slice),
        Some(&b"pub const VIA_SSH_RECEIVE_PACK: bool = true;\n"[..])
    );

    let (head_cid, origin_main_cid) = {
        let guard = engine.lock().map_err(|e| e.to_string())?;
        let h = guard.jj_commit_id().clone();
        let om = guard
            .resolve_revision("origin/main")
            .ok_or("origin/main not updated after SSH push")?;
        drop(guard);
        (h, om)
    };
    assert_eq!(head_cid, origin_main_cid);

    Ok(())
}
