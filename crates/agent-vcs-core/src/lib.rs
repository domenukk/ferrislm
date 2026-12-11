#![doc = include_str!("../README.md")]
//! Shared cross-platform agentic VCS primitives (`agent-vcs-core`).

#![forbid(unsafe_code)]

pub mod bloat_guard;
pub mod blob_store;
pub mod diff_and_merge;
pub mod history;
pub mod ignore;
pub mod provenance;
pub mod transport;

pub use bloat_guard::{
    BLOAT_ALLOWLIST_FILENAME, BinaryMagicKind, BloatGuard, BloatReason,
    DEFAULT_MAX_COMMITTED_FILE_SIZE_BYTES, DENSE_EXCLUDE_DIR_THRESHOLD, FileStatKey,
    MAGIC_PROBE_LEN, StatBloatCache, compact_exclude_entries, detect_binary_magic, glob_match,
    is_bloat_allowed, parse_bloat_allowlist,
};
pub use blob_store::{
    BlobRef, JJ_STORE_BLOBS_DIR_SUBPATH, TreeManifest, compute_sha256_hex, compute_tree_digest,
};
pub use diff_and_merge::{
    AlgebraicConflictHunk, ConflictResolutionCard, ConflictResolutionStrategy, EditHunk,
    JJ_CONFLICT_CLOSE_MARKER, JJ_CONFLICT_DIFF_MARKER, JJ_CONFLICT_OPEN_MARKER,
    JJ_CONFLICT_PLUS_MARKER, compute_histogram_edit_hunks, format_jj_conflict_block,
    generate_unified_diff, merge_file_maps_three_way, three_way_merge_lines,
};
pub use history::{CommitDagView, DeletedPathRecovery, find_latest_path_in_commit_dag};
pub use ignore::{
    DEFAULT_ROOT_EXCLUDE_PATHS, DEFAULT_SCOPED_IGNORE_FILENAMES, DEFAULT_VCS_METADATA_DIRS,
    IgnoreMatcher, IgnoreRule, WorkspaceFingerprintEntry, compute_tree_fingerprint_fnv1a,
};
pub use provenance::{
    AGENT_AUTHOR_EMAIL_DOMAIN, BlameRevisionSlice, DEFAULT_COMMAND_ARG_KEYS, DEFAULT_PATH_ARG_KEYS,
    EXTERNAL_USER_AGENT_ID, EXTERNAL_USER_EMAIL, EXTERNAL_USER_ROLE, GenericLineBlame,
    MAX_SCRIPT_SUMMARY_CHARS, TRAILER_AGENT_ACTOR_KIND, TRAILER_AGENT_CONVERSATION_ID,
    TRAILER_AGENT_ID, TRAILER_AGENT_ROLE, TRAILER_AGENT_SCRIPT_COMMAND, TRAILER_AGENT_TOOL_CALL_ID,
    TRAILER_AGENT_TOOL_NAME, TRAILER_AGENT_TURN_ID, TRAILER_FLM_ACTOR_KIND, TRAILER_FLM_AGENT_ID,
    TRAILER_FLM_AGENT_ROLE, TRAILER_FLM_CONVERSATION_ID, TRAILER_FLM_SCRIPT_COMMAND,
    TRAILER_FLM_TOOL_CALL_ID, TRAILER_FLM_TOOL_NAME, TRAILER_FLM_TURN_ID, VcsActorKind,
    VcsAttribution, compute_histogram_line_blame, extract_script_or_command_from_args,
    extract_script_or_command_with_keys, sanitize_single_line_script,
};
pub use transport::{GitSshTransportMode, GitSshTransportModeDescriptor};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    #[test]
    fn test_detect_binary_magic_recognizes_executables_archives_and_containers() {
        assert_eq!(
            detect_binary_magic(b"\x7fELF\x02\x01\x01\x00"),
            Some(BinaryMagicKind::Elf)
        );
        assert_eq!(
            detect_binary_magic(&[0x1f, 0x8b, 0x08, 0x00]),
            Some(BinaryMagicKind::Gzip)
        );
        assert_eq!(
            detect_binary_magic(&[0xfd, b'7', b'z', b'X', b'Z', 0x00]),
            Some(BinaryMagicKind::Xz)
        );
        assert_eq!(
            detect_binary_magic(&[0x28, 0xb5, 0x2f, 0xfd, 0x00]),
            Some(BinaryMagicKind::Zstd)
        );
        assert_eq!(
            detect_binary_magic(b"BZh91AY&SY"),
            Some(BinaryMagicKind::Bzip2)
        );
        assert_eq!(
            detect_binary_magic(&[b'Q', b'F', b'I', 0xfb]),
            Some(BinaryMagicKind::Qcow)
        );
        assert_eq!(
            detect_binary_magic(b"07070100000000"),
            Some(BinaryMagicKind::Cpio)
        );
        assert_eq!(
            detect_binary_magic(b"GGUF\x03\x00\x00\x00"),
            Some(BinaryMagicKind::Gguf)
        );
        assert_eq!(
            detect_binary_magic(b"\x00asm\x01\x00\x00\x00"),
            Some(BinaryMagicKind::Wasm)
        );

        let mut tar_header = vec![0u8; 512];
        if let Some(slice) = tar_header.get_mut(257..263) {
            slice.copy_from_slice(b"ustar\x00");
        }
        assert_eq!(
            detect_binary_magic(&tar_header),
            Some(BinaryMagicKind::TarUstar)
        );
    }

    #[test]
    fn test_bloat_guard_honors_allowlist_and_size_caps() {
        let guard = BloatGuard::new(1024, true)
            .with_allowlist_content("# comment\nfixtures/*.elf\nallowed_dir/**\n");

        assert_eq!(
            guard.classify_bytes("build/app_bin", b"\x7fELF\x02\x01"),
            Some(BloatReason::BinaryMagic {
                kind: BinaryMagicKind::Elf,
                size_bytes: 6,
            })
        );
        let big_elf = vec![0x7f; 2048];
        assert!(
            guard
                .classify_bytes("fixtures/test.elf", &big_elf)
                .is_none()
        );
        assert!(
            guard
                .classify_bytes("allowed_dir/sub/model.gguf", b"GGUF\x03")
                .is_none()
        );
    }

    #[test]
    fn test_compact_exclude_entries_collapses_dense_directory() {
        let mut newly = Vec::new();
        for idx in 0..16 {
            newly.push(format!("artifacts/batch/input_{idx}.bin"));
        }
        newly.push("artifacts/single/one.bin".to_owned());
        let compacted = compact_exclude_entries(&[], &newly, DENSE_EXCLUDE_DIR_THRESHOLD);
        assert_eq!(
            compacted,
            vec![
                "/artifacts/batch/".to_owned(),
                "/artifacts/single/one.bin".to_owned()
            ]
        );
    }

    #[test]
    fn test_hierarchical_ignore_matcher_and_negation() {
        let root_ignore = "
# Ignore build outputs and part files
/target/
*.part
!important.part
";
        let matcher = IgnoreMatcher::new()
            .with_ignore_content("", root_ignore)
            .chain_subdir_ignore("crates/sub", "generated/*.rs\n!generated/keep.rs\n");

        assert!(matcher.is_ignored(".git/config", false));
        assert!(matcher.is_ignored("sub/.jj/repo/store", false));
        assert!(matcher.is_ignored("target/debug/app", false));
        assert!(matcher.is_ignored("downloads/model.safetensors.part", false));
        assert!(!matcher.is_ignored("downloads/important.part", false));
        assert!(matcher.is_ignored("crates/sub/generated/foo.rs", false));
        assert!(!matcher.is_ignored("crates/sub/generated/keep.rs", false));
        assert!(!matcher.is_ignored("crates/other/generated/foo.rs", false));
    }

    #[test]
    fn test_histogram_diff_and_three_way_merge_large_file_without_quadratic_blowup() {
        let mut base = String::with_capacity(64_000);
        for idx in 1..=2_000 {
            let idx_str = idx.to_string();
            base.push_str("fn item_");
            base.push_str(&idx_str);
            base.push_str("() -> usize { ");
            base.push_str(&idx_str);
            base.push_str(" }\n");
        }
        let mut branch_a = String::from("// Top header added by Branch A\n");
        branch_a.push_str(&base);

        let mut branch_b = base.clone();
        branch_b.push_str("// Bottom footer added by Branch B\n");

        let (merged, conflicts) =
            three_way_merge_lines("src/large.rs", &base, &branch_a, &branch_b);
        assert_eq!(conflicts.len(), 0);
        assert!(merged.starts_with("// Top header added by Branch A\nfn item_1()"));
        assert!(
            merged.ends_with(
                "fn item_2000() -> usize { 2000 }\n// Bottom footer added by Branch B\n"
            )
        );
    }

    #[test]
    fn test_find_latest_path_in_commit_dag_recovers_deleted_file_and_remover() -> Result<(), String>
    {
        let mut c1_files = BTreeMap::new();
        c1_files.insert("src/keep.rs".to_owned(), b"keep".to_vec());
        c1_files.insert("src/helper.rs".to_owned(), b"pub fn helper() {}".to_vec());

        let mut c2_files = BTreeMap::new();
        c2_files.insert("src/keep.rs".to_owned(), b"keep v2".to_vec());

        let c1_parents: Vec<&str> = Vec::new();
        let c2_parents: Vec<&str> = vec!["c1"];

        let recovery = find_latest_path_in_commit_dag(&"c2", "src/helper.rs", |cid| match *cid {
            "c2" => Some(CommitDagView {
                commit_id: "c2",
                parents: &c2_parents,
                files: &c2_files,
            }),
            "c1" => Some(CommitDagView {
                commit_id: "c1",
                parents: &c1_parents,
                files: &c1_files,
            }),
            _ => None,
        });
        let found = recovery.ok_or_else(|| "expected deleted path recovery".to_owned())?;
        assert_eq!(found.restored_from_commit, "c1");
        assert_eq!(found.removed_by_commit, Some("c2"));
        assert_eq!(
            found
                .recovered_files
                .get("src/helper.rs")
                .map(Vec::as_slice),
            Some(&b"pub fn helper() {}"[..])
        );
        Ok(())
    }

    #[test]
    fn test_custom_trailer_prefix_and_email_domain_roundtrip() -> Result<(), String> {
        let attr = VcsAttribution {
            actor_kind: VcsActorKind::Subagent,
            agent_id: "worker-01".to_owned(),
            agent_role: "Security Auditor".to_owned(),
            conversation_id: Some("conv-42".to_owned()),
            turn_id: Some("turn-7".to_owned()),
            tool_name: Some("edit_file".to_owned()),
            tool_call_id: Some("call-99".to_owned()),
            script_or_command: Some("edit_file src/lib.rs".to_owned()),
            timestamp_epoch_secs: 1_760_000_000,
        };
        assert_eq!(
            attr.git_author_email_with_domain("artist.local"),
            "worker-01@artist.local"
        );
        let mut msg = String::from("fix: harden parser\n\n");
        attr.append_trailers_with_prefix(&mut msg, "Agent");
        assert!(msg.contains("Agent-Actor-Kind: subagent"));
        assert!(msg.contains("Agent-Id: worker-01"));
        assert!(msg.contains("Agent-Role: Security Auditor"));

        let parsed = VcsAttribution::parse_from_commit_message(&msg, 1_760_000_000)
            .ok_or_else(|| "expected parsed attribution".to_owned())?;
        assert_eq!(parsed, attr);
        Ok(())
    }

    #[test]
    fn test_glob_match_double_star_with_single_star_and_overlapping_three_way_merge() {
        assert!(glob_match(
            "allowed_dir/**/*.gguf",
            "allowed_dir/sub/model.gguf"
        ));
        assert!(glob_match(
            "allowed_dir/**/*.gguf",
            "allowed_dir/a/b/c/model.gguf"
        ));
        assert!(glob_match(
            "allowed_dir/**/*.gguf",
            "allowed_dir/model.gguf"
        ));
        assert!(!glob_match(
            "allowed_dir/**/*.gguf",
            "allowed_dir/sub/model.bin"
        ));
        assert!(glob_match(
            "crates/**/generated/*.rs",
            "crates/foo/bar/generated/mod.rs"
        ));

        let base = "line1\nline2\nline3\nline4\nline5\n";
        let side1 = "s1_replaced_1_to_4\nline5\n";
        let side2 = "s2_line1\nline2\nline3\ns2_line4\nline5\n";
        let (merged, conflicts) = three_way_merge_lines("src/lib.rs", base, side1, side2);
        assert_eq!(conflicts.len(), 1);
        assert_eq!(
            conflicts.first().map(|c| c.side_two_lines.as_slice()),
            Some(
                &[
                    "s2_line1".to_owned(),
                    "line2".to_owned(),
                    "line3".to_owned(),
                    "s2_line4".to_owned()
                ][..]
            )
        );
        let line5_occurrences = merged.lines().filter(|&l| l == "line5").count();
        assert_eq!(
            line5_occurrences, 1,
            "overlapping multi-patch coalesce must not duplicate trailing base lines: {merged}"
        );
    }
}
