#![doc = include_str!("../README.md")]
//! Pure-Rust colocated Jujutsu (`.jj`) + Git (`.git`) synchronization, atomic `fdatasync`
//! persistence, crash-truncation self-healing, and two-tier re-entrant advisory `flock` engine.

#![forbid(unsafe_code)]

pub mod atomic_io;
pub mod git_objects;
pub mod heal;
pub mod lock;

pub use atomic_io::{
    DEFAULT_NESTED_GIT_SKIP_DIRS, clean_nested_git_dirs, clean_nested_git_dirs_with_skip,
    write_file_atomic_synced,
};
pub use git_objects::{
    ColocatedGitCommitSpec, DEFAULT_FALLBACK_AUTHOR_EMAIL, DEFAULT_FALLBACK_AUTHOR_NAME,
    DEFAULT_GIT_BRANCH, GIT_FILE_MODE_DIR, GIT_FILE_MODE_REGULAR, GIT_FILE_MODE_SUBMODULE,
    GIT_OBJECT_FANOUT_HEX_LEN, MAX_GIT_LOOSE_OBJECT_BYTES, MAX_GIT_TREE_DEPTH,
    MAX_GIT_TREE_ENTRIES, MIN_VALID_LOOSE_OBJECT_BYTES, SHA1_HEX_LEN, ZERO_SHA1_HEX,
    ZLIB_DEFAULT_COMPRESSION_LEVEL, compute_git_object_sha1, contains_forbidden_vcs_segment,
    ensure_git_dir_initialized, ensure_git_head_symbolic_ref, ensure_git_info_exclude_entries,
    is_forbidden_vcs_path_segment, is_nested_under_parent_git_repo, is_valid_sha1_hex,
    read_git_branch_commit_hex, read_git_head_branch, read_git_loose_object, split_sha1_fanout,
    write_colocated_git_commit_pure_rust, write_git_loose_object_synced,
};
pub use heal::{HealReport, heal_corrupt_vcs_state, is_git_commit_deeply_intact};
pub use lock::{
    ORPHAN_VCS_LOCK_REL_PATHS, VCS_FLOCK_FILENAME, is_workspace_vcs_locked, reap_orphan_vcs_locks,
    with_workspace_vcs_lock,
};

/// Typed errors emitted by `jj-tree-sync`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum JjTreeSyncError {
    /// Filesystem I/O or atomic persistence failure.
    #[error("VCS filesystem error at '{path}': {detail}")]
    IoError {
        /// Path that failed I/O.
        path: String,
        /// Error detail.
        detail: String,
    },
    /// Corrupt or truncated Git loose object or metadata file.
    #[error("Corrupt VCS object '{object_id}': {detail}")]
    CorruptObject {
        /// Object SHA-1 or path.
        object_id: String,
        /// Reason verification failed.
        detail: String,
    },
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, path::Path};

    use super::*;

    fn write_test_commit(
        root: &Path,
        message: &str,
        timestamp_secs: u64,
        files: &BTreeMap<String, Vec<u8>>,
    ) -> Result<String, String> {
        write_colocated_git_commit_pure_rust(
            root,
            &ColocatedGitCommitSpec {
                branch: "main",
                author_name: "Primary Agent [edit_file]",
                author_email: "agent@ferrislm.ai",
                timestamp_secs,
                message,
                files,
            },
        )
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "expected commit hex".to_owned())
    }

    #[test]
    fn test_pure_rust_git_commit_and_self_heal_truncated_objects() -> Result<(), String> {
        let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
        let root = dir.path();

        let mut files_v1 = BTreeMap::new();
        files_v1.insert("README.md".to_owned(), b"# Version 1\n".to_vec());
        files_v1.insert("src/lib.rs".to_owned(), b"pub const V: u32 = 1;\n".to_vec());
        let c1_hex = write_test_commit(
            root,
            "commit v1\n\nChange-Id: chg-001",
            1_760_000_000,
            &files_v1,
        )?;

        let mut files_v2 = files_v1.clone();
        files_v2.insert("src/lib.rs".to_owned(), b"pub const V: u32 = 2;\n".to_vec());
        let c2_hex = write_test_commit(
            root,
            "commit v2\n\nChange-Id: chg-002",
            1_760_000_010,
            &files_v2,
        )?;
        assert_ne!(c1_hex, c2_hex);

        let git_dir = root.join(".git");
        assert!(is_git_commit_deeply_intact(&git_dir, &c1_hex));
        assert!(is_git_commit_deeply_intact(&git_dir, &c2_hex));

        // Simulate crash: orphan lock, 0-byte c2 loose object, and NUL-corrupted HEAD reflog
        std::fs::write(git_dir.join("index.lock"), b"orphan").map_err(|e| e.to_string())?;
        let (c2_fanout, c2_rest) = split_sha1_fanout(&c2_hex);
        let c2_obj_path = git_dir.join("objects").join(c2_fanout).join(c2_rest);
        std::fs::write(&c2_obj_path, b"").map_err(|e| e.to_string())?;
        let head_log = git_dir.join("logs/HEAD");
        let mut raw_log = std::fs::read(&head_log).map_err(|e| e.to_string())?;
        raw_log.extend_from_slice(&[0, 0, 0]);
        std::fs::write(&head_log, raw_log).map_err(|e| e.to_string())?;

        assert!(!is_git_commit_deeply_intact(&git_dir, &c2_hex));

        let report = heal_corrupt_vcs_state(root).map_err(|e| e.to_string())?;
        assert!(report.any_healed());
        assert_eq!(report.reaped_locks, 1);
        assert_eq!(report.pruned_loose_objects, 1);
        assert_eq!(report.sanitized_reflogs, 2);
        assert_eq!(report.rewound_from_commit.as_deref(), Some(c2_hex.as_str()));
        assert_eq!(report.restored_to_commit.as_deref(), Some(c1_hex.as_str()));
        assert!(!c2_obj_path.exists());
        assert_eq!(
            read_git_branch_commit_hex(root, "main").as_deref(),
            Some(c1_hex.as_str())
        );
        Ok(())
    }

    #[test]
    fn test_reentrant_workspace_vcs_lock_and_nested_git_cleanup() -> Result<(), String> {
        let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
        let root = dir.path();
        std::fs::create_dir_all(root.join(".git")).map_err(|e| e.to_string())?;
        std::fs::create_dir_all(root.join("crates/subcrate/.git")).map_err(|e| e.to_string())?;

        let removed = with_workspace_vcs_lock(root, || {
            assert!(!is_workspace_vcs_locked(root));
            with_workspace_vcs_lock(root, || clean_nested_git_dirs(root))
        });
        assert_eq!(removed, 1);
        assert!(root.join(".git").is_dir());
        assert!(!root.join("crates/subcrate/.git").exists());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn test_heal_and_lock_reject_symlinks_preserve_packed_reflogs_and_mixed_loose_packed_history()
    -> Result<(), String> {
        use std::os::unix::fs::PermissionsExt as _;

        // 1. Symlink inside `.git/objects/aa/...` MUST NOT chmod 0644 an external `0600` victim file!
        let outside = tempfile::tempdir().map_err(|e| e.to_string())?;
        let secret = outside.path().join("host_secret_key");
        std::fs::write(&secret, b"bad").map_err(|e| e.to_string())?;
        std::fs::set_permissions(&secret, std::fs::Permissions::from_mode(0o600))
            .map_err(|e| e.to_string())?;

        let ws_sym = tempfile::tempdir().map_err(|e| e.to_string())?;
        std::fs::create_dir_all(ws_sym.path().join(".git/objects/aa"))
            .map_err(|e| e.to_string())?;
        let sym_obj = ws_sym
            .path()
            .join(".git/objects/aa/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb");
        std::os::unix::fs::symlink(&secret, &sym_obj).map_err(|e| e.to_string())?;

        // Also place a `.vcs_session.flock` symlink -> `secret` to ensure `with_workspace_vcs_lock` refuses to open/lock it!
        let sym_flock = ws_sym.path().join(format!(".{VCS_FLOCK_FILENAME}"));
        std::os::unix::fs::symlink(&secret, &sym_flock).map_err(|e| e.to_string())?;
        with_workspace_vcs_lock(ws_sym.path(), || {});

        let _sym_report = heal_corrupt_vcs_state(ws_sym.path()).map_err(|e| e.to_string())?;
        let mode_after = std::fs::symlink_metadata(&secret)
            .map_err(|e| e.to_string())?
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(
            mode_after, 0o600,
            "Finding 2: remove_writable_file followed symlink and chmod'd external 0600 file to {mode_after:o}!"
        );

        // 2. Packed repository reflog entries MUST NOT be wiped by `sanitize_single_reflog_file`!
        let ws_pack = tempfile::tempdir().map_err(|e| e.to_string())?;
        let pack_git = ws_pack.path().join(".git");
        std::fs::create_dir_all(pack_git.join("objects/pack")).map_err(|e| e.to_string())?;
        std::fs::create_dir_all(pack_git.join("refs/heads")).map_err(|e| e.to_string())?;
        std::fs::create_dir_all(pack_git.join("logs/refs/heads")).map_err(|e| e.to_string())?;
        std::fs::write(pack_git.join("HEAD"), "ref: refs/heads/main\n")
            .map_err(|e| e.to_string())?;
        let packed_sha = "3333333333333333333333333333333333333333";
        std::fs::write(pack_git.join("refs/heads/main"), format!("{packed_sha}\n"))
            .map_err(|e| e.to_string())?;
        std::fs::write(
            pack_git.join("objects/pack/pack-1.pack"),
            b"PACK\x00\x00\x00\x02\x00\x00\x00\x00nonempty_pack_data",
        )
        .map_err(|e| e.to_string())?;
        std::fs::write(
            pack_git.join("objects/pack/pack-1.idx"),
            b"\xfftOc\x00\x00\x00\x02nonempty_idx_data",
        )
        .map_err(|e| e.to_string())?;
        let reflog_line = format!(
            "{ZERO_SHA1_HEX} {packed_sha} Dev <dev@test> 1760000000 +0000\tcommit (initial): init\n\0"
        );
        std::fs::write(pack_git.join("logs/HEAD"), &reflog_line).map_err(|e| e.to_string())?;
        let _pack_rep = heal_corrupt_vcs_state(ws_pack.path()).map_err(|e| e.to_string())?;
        let sanitized_head_log =
            std::fs::read_to_string(pack_git.join("logs/HEAD")).map_err(|e| e.to_string())?;
        assert!(
            sanitized_head_log.contains(packed_sha),
            "Finding 2: sanitize_single_reflog_file wiped valid packed reflog commit! got: {sanitized_head_log:?}"
        );

        // 3. Mixed loose commit + packed child blob MUST NOT destroy branch ref or orphan history!
        let ws_mixed = tempfile::tempdir().map_err(|e| e.to_string())?;
        let mut init_files = BTreeMap::new();
        init_files.insert("packed_blob.txt".to_owned(), b"in packfile\n".to_vec());
        init_files.insert("loose_blob.txt".to_owned(), b"still loose v1\n".to_vec());
        let c1 = write_test_commit(ws_mixed.path(), "c1 mixed", 1_760_000_000, &init_files)?;
        let mixed_git = ws_mixed.path().join(".git");
        let packed_blob_sha = hex::encode(compute_git_object_sha1("blob", b"in packfile\n"));
        let (bf, br) = split_sha1_fanout(&packed_blob_sha);
        // Simulate `git gc` having packed `packed_blob.txt` (removing its loose file while packfiles exist)
        std::fs::remove_file(mixed_git.join("objects").join(bf).join(br))
            .map_err(|e| e.to_string())?;
        std::fs::write(
            mixed_git.join("objects/pack/pack-gc.pack"),
            b"PACK\x00\x00\x00\x02\x00\x00\x00\x00gc_pack_payload",
        )
        .map_err(|e| e.to_string())?;
        std::fs::write(
            mixed_git.join("objects/pack/pack-gc.idx"),
            b"\xfftOc\x00\x00\x00\x02gc_idx_payload",
        )
        .map_err(|e| e.to_string())?;

        let mixed_rep = heal_corrupt_vcs_state(ws_mixed.path()).map_err(|e| e.to_string())?;
        assert_eq!(
            mixed_rep.rewound_from_commit, None,
            "Finding 2: heal_corrupt_vcs_state wiped/rewound mixed loose+packed commit! rep={mixed_rep:?}"
        );
        assert_eq!(
            read_git_branch_commit_hex(ws_mixed.path(), "main").as_deref(),
            Some(c1.as_str())
        );

        let mut next_files = init_files.clone();
        next_files.insert("loose_blob.txt".to_owned(), b"still loose v2\n".to_vec());
        let c2 = write_test_commit(ws_mixed.path(), "c2 mixed", 1_760_000_020, &next_files)?;
        let (_kind, c2_bytes) =
            read_git_loose_object(&mixed_git, &c2).map_err(|e| e.to_string())?;
        let c2_text = String::from_utf8_lossy(&c2_bytes);
        assert!(
            c2_text.contains(&format!("parent {c1}")),
            "Finding 2: write_colocated_git_commit_pure_rust orphaned parent {c1} on mixed loose+packed repo! commit:\n{c2_text}"
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn gate_r_slashed_branch_symlink_never_chmods_or_unlinks_external_file_and_sanitizes_subdir_reflogs()
    -> Result<(), String> {
        use std::os::unix::fs::PermissionsExt as _;

        let outside = tempfile::tempdir().map_err(|e| e.to_string())?;
        let victim = outside.path().join("sub");
        std::fs::write(&victim, b"0000000000000000000000000000000000000001\n")
            .map_err(|e| e.to_string())?;
        std::fs::set_permissions(&victim, std::fs::Permissions::from_mode(0o600))
            .map_err(|e| e.to_string())?;

        let ws = tempfile::tempdir().map_err(|e| e.to_string())?;
        let git_dir = ws.path().join(".git");
        std::fs::create_dir_all(git_dir.join("refs/heads")).map_err(|e| e.to_string())?;
        std::fs::create_dir_all(git_dir.join("objects/info")).map_err(|e| e.to_string())?;
        std::fs::create_dir_all(git_dir.join("objects/pack")).map_err(|e| e.to_string())?;
        std::os::unix::fs::symlink(outside.path(), git_dir.join("refs/heads/feat"))
            .map_err(|e| e.to_string())?;
        std::fs::write(git_dir.join("HEAD"), "ref: refs/heads/feat/sub\n")
            .map_err(|e| e.to_string())?;

        let _rep = heal_corrupt_vcs_state(ws.path()).map_err(|e| e.to_string())?;
        assert!(
            victim.exists(),
            "Item 2: heal_corrupt_vcs_state unlinked external file through slashed branch symlink!"
        );
        let victim_mode = std::fs::symlink_metadata(&victim)
            .map_err(|e| e.to_string())?
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(
            victim_mode, 0o600,
            "Item 2: heal_corrupt_vcs_state chmod'd external file to {victim_mode:o} through slashed branch symlink!"
        );

        let mut files = BTreeMap::new();
        files.insert("a.txt".to_owned(), b"hello\n".to_vec());
        let commit_res = write_colocated_git_commit_pure_rust(
            ws.path(),
            &ColocatedGitCommitSpec {
                branch: "feat/sub",
                author_name: "Dev",
                author_email: "dev@test",
                timestamp_secs: 1_760_000_000,
                message: "attempt symlink ref write",
                files: &files,
            },
        );
        assert!(
            matches!(commit_res, Err(_err)),
            "Item 2: write_colocated_git_commit_pure_rust must reject symlink component under refs/heads/feat!"
        );

        // Also verify slashed branch reflog inside `logs/refs/heads/feature/topic` is sanitized!
        let ws_slash = tempfile::tempdir().map_err(|e| e.to_string())?;
        let c_ok = write_colocated_git_commit_pure_rust(
            ws_slash.path(),
            &ColocatedGitCommitSpec {
                branch: "feature/topic",
                author_name: "Dev",
                author_email: "dev@test",
                timestamp_secs: 1_760_000_000,
                message: "slashed branch commit",
                files: &files,
            },
        )
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "expected commit sha".to_owned())?;
        let slash_log = ws_slash.path().join(".git/logs/refs/heads/feature/topic");
        let mut raw_slash_log = std::fs::read(&slash_log).map_err(|e| e.to_string())?;
        raw_slash_log.extend_from_slice(b"\0\0");
        std::fs::write(&slash_log, raw_slash_log).map_err(|e| e.to_string())?;

        let slash_rep = heal_corrupt_vcs_state(ws_slash.path()).map_err(|e| e.to_string())?;
        let cleaned = std::fs::read(&slash_log).map_err(|e| e.to_string())?;
        assert!(
            !cleaned.contains(&0)
                && slash_rep.sanitized_reflogs >= 1
                && String::from_utf8_lossy(&cleaned).contains(&c_ok),
            "Item 2: sanitize_git_reflogs failed to recurse into logs/refs/heads/feature/topic!"
        );
        Ok(())
    }

    #[test]
    fn gate_r_prune_before_check_mixed_loose_and_packed_rewinds_corrupt_loose_tip()
    -> Result<(), String> {
        let ws = tempfile::tempdir().map_err(|e| e.to_string())?;
        let mut f1 = BTreeMap::new();
        f1.insert("lib.rs".to_owned(), b"pub const X: u32 = 1;\n".to_vec());
        let c1 = write_test_commit(ws.path(), "c1", 1_760_000_000, &f1)?;

        let mut f2 = BTreeMap::new();
        f2.insert("lib.rs".to_owned(), b"pub const X: u32 = 2;\n".to_vec());
        let c2 = write_test_commit(ws.path(), "c2", 1_760_000_010, &f2)?;

        let git_dir = ws.path().join(".git");
        // Add non-empty packfile + idx to simulate mixed loose+packed repository:
        std::fs::write(
            git_dir.join("objects/pack/pack-existing.pack"),
            b"PACK\x00\x00\x00\x02\x00\x00\x00\x00existing_pack_payload",
        )
        .map_err(|e| e.to_string())?;
        std::fs::write(
            git_dir.join("objects/pack/pack-existing.idx"),
            b"\xfftOc\x00\x00\x00\x02existing_idx_payload",
        )
        .map_err(|e| e.to_string())?;

        // Crash-truncate `c2` loose commit object to 0 bytes:
        let (fanout, rest) = split_sha1_fanout(&c2);
        std::fs::write(git_dir.join("objects").join(fanout).join(rest), b"")
            .map_err(|e| e.to_string())?;

        let rep = heal_corrupt_vcs_state(ws.path()).map_err(|e| e.to_string())?;
        assert_eq!(rep.pruned_loose_objects, 1);
        assert_eq!(
            rep.rewound_from_commit.as_deref(),
            Some(c2.as_str()),
            "Item 2: pruned corrupt loose commit was misclassified as packed and not rewound! rep={rep:?}"
        );
        assert_eq!(rep.restored_to_commit.as_deref(), Some(c1.as_str()));
        let head_log =
            std::fs::read_to_string(git_dir.join("logs/HEAD")).map_err(|e| e.to_string())?;
        assert!(
            !head_log.contains(&c2),
            "Item 2: sanitize_git_reflogs retained pruned corrupt SHA {c2} because packfiles existed!"
        );
        Ok(())
    }
}
