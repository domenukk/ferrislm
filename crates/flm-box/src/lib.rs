#![doc = include_str!("../README.md")]
//! # `flm-box`: Pure-Rust Cross-Platform POSIX Engine (`BoxVfs` + `BoxEnv`)
//!
//! Adapted from upstream [`quinnjr/armybox`](https://github.com/PegasusHeavyIndustries/armybox)
//! by Pegasus Heavy Industries (`MIT OR Apache-2.0`).

#![forbid(unsafe_code)]

pub mod applets;
pub mod applets_agent;
pub mod applets_fs;
pub mod applets_rg;
pub mod applets_text;
pub mod applets_unix;
pub mod applets_unix_util;
pub mod host_probes;
pub mod jobs;
pub mod man_pages;
pub mod multicall;
pub mod policy;
pub(crate) mod policy_helpers;
pub(crate) mod policy_subst;
pub(crate) mod policy_tokens;
pub mod session;
pub mod shell_arith;
pub mod shell_eval;
pub mod shell_expand;
pub mod ssh_cli;
pub mod vfs;
pub mod vfs_backends;
pub(crate) mod vfs_ignore;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod vfs_snapshot;

pub use agent_vcs_core::GitSshTransportMode;
pub use applets::{
    DEFAULT_HEAD_TAIL_LINES, VIRTUAL_TAR_MAGIC, execute_applet, execute_pipeline,
    execute_pipeline_with_policy, generate_unified_diff,
};
pub use applets_agent::{
    AGENT_EXTRA_APPLETS, compute_rfc1321_md5_hex, compute_sha1_hex, execute_agent_applet,
};
pub use applets_fs::FORBIDDEN_FIND_FLAGS;
pub use applets_rg::{
    IGNORED_WALK_DIRS, MAX_SEARCHABLE_FILE_BYTES, WalkBudget, applet_fd, applet_grep_enhanced,
    applet_rg, elide_middle_output,
};
pub use applets_unix::ALL_SUPPORTED_APPLETS;
pub use host_probes::{
    BoxDiskSpaceBytes, BoxInstant, now_epoch_ms, probe_host_disk_space_bytes, probe_host_hostname,
    probe_host_loadavg,
};
pub use jobs::{ShellJobEntry, ShellJobState, ShellJobTable};
pub use man_pages::{
    AppletManPage, MAN_PAGES, execute_man_or_help, format_man_page, lookup_man_page,
};
pub use multicall::{
    BoxExecutionMode, ENV_BOX_MODE, ENV_BOX_ROOT, ENV_GENERIC_BOX_MODE, ENV_GENERIC_BOX_ROOT,
    EXTRA_MULTICALL_APPLETS, FLAG_INSTALL_ALIAS, FLAG_INSTALL_SYMLINKS, FLAG_JSON_OUTPUT,
    FLAG_LIST_APPLETS, FLAG_LIST_FULL, FLAG_QUIET_LONG, FLAG_QUIET_SHORT, FLAG_SANDBOX_MODE,
    FLAG_UNSANDBOXED_MODE, FLAG_WORKSPACE_ROOT, MULTICALL_DISPATCHER_NAMES,
    applet_reads_outer_stdin, build_host_vfs_and_env, build_host_vfs_and_env_with_mode,
    execute_multicall_in_vfs, extract_invoked_binary_name, install_applet_symlinks,
    installable_applet_names, installable_applet_names_for_env, is_supported_applet,
    register_default_box_command_handler, run_box_subcommand, run_box_subcommand_with_options,
    run_host_applet, run_host_applet_with_mode, try_intercept_multicall_from_env,
    try_intercept_multicall_with_dispatchers,
};
pub use policy::{
    AllowedWorkspaceRoots, AutomatedApprovalBroker, CommandApprovalCard, CommandApprovalDecision,
    CommandEvaluation, CommandSafetyPolicy, CommandSafetyTier, UserApprovalBroker,
    decode_dollar_quoted_spans, rewrite_escaped_slash_parent_segments, tokenize_shell_words,
    unescape_posix_backslashes,
};
pub use session::BoxSession;
pub use ssh_cli::{
    APPLET_GIT, APPLET_JJ, APPLET_JJ_SSH, APPLET_SSH, APPLET_SSH_ADD, APPLET_SSH_KEYGEN,
    BoxSshPublicEntry, DEFAULT_SSH_ALLOWED_HOST, DEFAULT_SSH_KEYGEN_LABEL,
    ENV_BOX_SSH_PUBLIC_KEYS_JSON, ENV_BOX_SSH_TRANSPORT_MODE, ENV_GENERIC_BOX_SSH_PUBLIC_KEYS_JSON,
    ENV_GENERIC_BOX_SSH_TRANSPORT_MODE, FLAG_LIST_PUBLIC_KEYS, SUBCMD_BLAME, SUBCMD_BRANCH,
    SUBCMD_CHECKOUT, SUBCMD_CLONE, SUBCMD_COMMIT, SUBCMD_DESCRIBE, SUBCMD_DIFF, SUBCMD_EDIT,
    SUBCMD_FETCH, SUBCMD_KEYGEN, SUBCMD_LIST, SUBCMD_LOG, SUBCMD_MERGE, SUBCMD_MODE, SUBCMD_NEW,
    SUBCMD_OP, SUBCMD_PULL, SUBCMD_PUSH, SUBCMD_REBASE, SUBCMD_REFLOG, SUBCMD_RESET,
    SUBCMD_RESTORE, SUBCMD_REVERT, SUBCMD_SHOW, SUBCMD_STATUS, SUBCMD_STATUS_SHORT, SUBCMD_SWITCH,
    SUBCMD_UNDO, SshAddCliAction, SshAppletKind, SshCliAction, SshKeygenCliArgs,
    VcsOrSshAppletKind, applet_ssh_cli, parse_ssh_add_args, parse_ssh_cli_args,
    parse_ssh_keygen_args,
};
pub use vfs::{
    BoxCommandHandler, BoxEnv, BoxError, BoxPlatformProfile, BoxVfs, BranchOverlayVfs,
    BrowserLocalDirVfs, CommandOutput, DEFAULT_MAX_BOX_OUTPUT_BYTES, DEFAULT_MAX_WALK_DURATION_MS,
    DEFAULT_MAX_WALK_FILES, DEFAULT_ROOT_PATH, DEFAULT_TIMESTAMP_MS, EXIT_CODE_ERROR,
    EXIT_CODE_SUCCESS, IOS_RESTRICTED_APPLETS, InMemoryBoxVfs, IosSecurityScopedVfs,
    JJ_SCRATCH_BRANCHES_VFS_SUBPATH, JJ_SCRATCH_WORK_SUBDIR, MAX_WALK_DURATION_CEILING_MS,
    OsBoxVfs, PATH_SEP_CHAR, ROOT_SLASH, SANDBOX_DISABLED_APPLETS, VfsDirEntry, VfsMetadata,
    VfsNodeKind, VfsSnapshotEntry, normalize_vfs_path,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_grep_sed_awk_patch_pipeline_over_box_vfs() -> Result<(), BoxError> {
        let vfs = InMemoryBoxVfs::new("/workspace");
        vfs.write_file(
            "/workspace/src/metrics.txt",
            b"layer_01 tok_s=142.5 status=ok\nlayer_02 tok_s=158.0 status=ok\nlayer_03 tok_s=12.0 status=slow\n",
        )?;

        let mut env = BoxEnv::new("/workspace");
        let pipeline =
            "cat src/metrics.txt | grep status=ok | sed 's/tok_s=//g' | awk '{print $1, $2}'";
        let out = execute_pipeline(pipeline, &vfs, &mut env)?;
        assert!(out.is_success());
        assert_eq!(out.stdout, "layer_01 142.5\nlayer_02 158.0\n");

        // Now verify `diff` and `patch` in-process over BoxVfs
        vfs.write_file(
            "/workspace/src/config.rs",
            b"pub const MAX_EXPERTS: usize = 64;\npub const TOP_K: usize = 4;\n",
        )?;
        vfs.write_file(
            "/workspace/src/config_v2.rs",
            b"pub const MAX_EXPERTS: usize = 128;\npub const TOP_K: usize = 8;\n",
        )?;

        let diff_out = execute_pipeline(
            "diff -u src/config.rs src/config_v2.rs > src/upgrade.patch",
            &vfs,
            &mut env,
        )?;
        assert_eq!(diff_out.exit_code, EXIT_CODE_ERROR);
        assert!(vfs.exists("/workspace/src/upgrade.patch"));

        let patch_out = execute_pipeline(
            "patch -p0 src/config.rs < src/upgrade.patch",
            &vfs,
            &mut env,
        )?;
        assert!(patch_out.is_success());

        let patched_content = vfs.read_to_string("/workspace/src/config.rs")?;
        assert_eq!(
            patched_content,
            "pub const MAX_EXPERTS: usize = 128;\npub const TOP_K: usize = 8;\n"
        );
        Ok(())
    }

    #[test]
    fn test_browser_local_dir_vfs_and_ios_security_scoped_vfs() -> Result<(), BoxError> {
        let browser_vfs = BrowserLocalDirVfs::new("my-laptop-repo", "/workspace");
        let mut env = BoxEnv::new("/workspace");
        browser_vfs.write_file("/workspace/app.js", b"const port = 3000;\n")?;
        browser_vfs.mark_flushed()?;
        assert_eq!(browser_vfs.dirty_paths()?.len(), 0);

        let sed_res = execute_pipeline("sed -i 's/3000/8080/g' app.js", &browser_vfs, &mut env)?;
        assert!(sed_res.is_success());
        assert_eq!(
            browser_vfs.read_to_string("/workspace/app.js")?,
            "const port = 8080;\n"
        );
        assert_eq!(
            browser_vfs.dirty_paths()?,
            vec!["/workspace/app.js".to_owned()]
        );

        // Verify IosSecurityScopedVfs lease gating
        let ios_vfs =
            IosSecurityScopedVfs::new("group.ai.ferrislm.doc", "bookmark-xyz", "/workspace");
        ios_vfs.write_file("/workspace/notes.md", b"# iOS Sandbox\n")?;
        ios_vfs.set_security_scope_active(false)?;
        let denied = ios_vfs.read_to_string("/workspace/notes.md");
        assert!(matches!(denied, Err(BoxError::PermissionDenied { .. })));
        ios_vfs.set_security_scope_active(true)?;
        assert_eq!(
            ios_vfs.read_to_string("/workspace/notes.md")?,
            "# iOS Sandbox\n"
        );
        Ok(())
    }

    #[test]
    fn test_applets_find_sort_uniq_wc_tar_xargs_wget_curl() -> Result<(), BoxError> {
        let vfs = InMemoryBoxVfs::new("/workspace");
        let mut env = BoxEnv::new("/workspace");
        let setup_out = execute_pipeline(
            "mkdir -p src/sub && touch src/a.rs src/sub/b.rs",
            &vfs,
            &mut env,
        )?;
        assert!(setup_out.is_success());

        let find_out = execute_pipeline("find . -name '*.rs' -type f | sort", &vfs, &mut env)?;
        assert_eq!(
            find_out.stdout,
            "/workspace/src/a.rs\n/workspace/src/sub/b.rs\n"
        );

        vfs.write_file("/workspace/nums.txt", b"banana\napple\nbanana\ncherry\n")?;
        let uniq_out = execute_pipeline("sort nums.txt | uniq -c | wc -l", &vfs, &mut env)?;
        assert_eq!(uniq_out.stdout, "3\n");

        // Tar create + extract round-trip
        vfs.write_file("/workspace/src/a.rs", b"pub fn alpha() {}\n")?;
        let tar_create = execute_pipeline("tar -cf bundle.tar src/a.rs", &vfs, &mut env)?;
        assert!(tar_create.is_success());
        let rm_orig = execute_pipeline("rm src/a.rs", &vfs, &mut env)?;
        assert!(rm_orig.is_success());
        assert!(!vfs.exists("/workspace/src/a.rs"));
        let tar_extract = execute_pipeline("tar -xf bundle.tar", &vfs, &mut env)?;
        assert!(tar_extract.is_success());
        assert_eq!(
            vfs.read_to_string("/workspace/src/a.rs")?,
            "pub fn alpha() {}\n"
        );

        // Virtual HTTP wget & curl
        vfs.register_http_response("https://example.org/spec.txt", b"spec-v1\n".to_vec())?;
        let curl_out = execute_pipeline(
            "curl https://example.org/spec.txt | xargs echo fetched:",
            &vfs,
            &mut env,
        )?;
        assert_eq!(curl_out.stdout, "fetched: spec-v1\n");
        Ok(())
    }

    #[test]
    fn test_command_safety_policy_three_tier_governance() -> Result<(), BoxError> {
        let roots = AllowedWorkspaceRoots::new(vec!["/workspace".to_owned()]);
        let policy = CommandSafetyPolicy::new(roots);

        // Tier 1: AutoAllow for read-only inspection inside workspace
        let read_eval = policy.classify_command("/workspace", "cat src/lib.rs | grep pub | wc -l");
        assert_eq!(read_eval.tier, CommandSafetyTier::AutoAllow);
        assert!(read_eval.approval_card.is_none());

        // Tier 2: AskUserApproval for mutating commands (rm, sed -i, patch, mv)
        let mut_eval = policy.classify_command("/workspace", "sed -i 's/old/new/g' src/lib.rs");
        assert_eq!(mut_eval.tier, CommandSafetyTier::AskUserApproval);
        assert!(mut_eval.approval_card.is_some());

        let deny_broker = AutomatedApprovalBroker::new(CommandApprovalDecision::Deny);
        let rejected = policy.authorize_command("/workspace", "rm src/lib.rs", &deny_broker);
        assert_eq!(
            rejected,
            Err(BoxError::ApprovalDenied {
                command: "rm src/lib.rs".to_owned()
            })
        );
        assert_eq!(deny_broker.recorded_cards()?.len(), 1);

        let session_broker = AutomatedApprovalBroker::new(CommandApprovalDecision::AllowSession);
        let approved_first =
            policy.authorize_command("/workspace", "patch -p1 < fix.patch", &session_broker)?;
        assert_eq!(approved_first, CommandSafetyTier::AskUserApproval);
        assert_eq!(session_broker.recorded_cards()?.len(), 1);

        // Second execution of same session-approved command does not re-prompt the broker
        let approved_second =
            policy.authorize_command("/workspace", "patch -p1 < fix.patch", &session_broker)?;
        assert_eq!(approved_second, CommandSafetyTier::AskUserApproval);
        assert_eq!(session_broker.recorded_cards()?.len(), 1);

        // Tier 3: HardDeny for path escapes (../), sensitive paths (~/.ssh, ~/.aws, .env), and destructive commands
        for forbidden_cmd in [
            "cat ../../etc/passwd",
            "cat ~/.ssh/id_rsa",
            "cat ~/.aws/credentials",
            "cat .env",
            "rm -rf /",
            "sudo rm -rf src",
        ] {
            let eval = policy.classify_command("/workspace", forbidden_cmd);
            assert_eq!(
                eval.tier,
                CommandSafetyTier::HardDeny,
                "expected HardDeny for '{forbidden_cmd}'"
            );
            let auth_res = policy.authorize_command("/workspace", forbidden_cmd, &session_broker);
            assert!(
                matches!(auth_res, Err(BoxError::SafetyPolicyViolation { .. })),
                "expected SafetyPolicyViolation for '{forbidden_cmd}'"
            );
        }

        Ok(())
    }

    #[test]
    fn test_builtin_ssh_cli_applets_in_flm_box() -> Result<(), BoxError> {
        let vfs = InMemoryBoxVfs::new("/workspace");
        let mut env = BoxEnv::new("/workspace");

        assert!(is_supported_applet("ssh"));
        assert!(is_supported_applet("ssh-keygen"));
        assert!(is_supported_applet("ssh-add"));

        // 1. `ssh -V` prints the in-process pure-Rust SSHv2 protocol banner
        let ver = execute_pipeline("ssh -V", &vfs, &mut env)?;
        assert!(ver.is_success());
        assert!(ver.stdout.contains("SSH-2.0-flm_vcs_1.0"));

        // 2. `ssh-add -l` starts empty
        let empty = execute_pipeline("ssh-add -l", &vfs, &mut env)?;
        assert!(empty.stdout.contains("no identities"));

        // 3. `ssh-keygen -t ed25519 -C "Box Native Key" -h github.com` generates a write-only key
        let keygen = execute_pipeline(
            "ssh-keygen -t ed25519 -C \"Box Native Key\" -h github.com",
            &vfs,
            &mut env,
        )?;
        assert!(keygen.is_success());
        assert!(keygen.stdout.contains("ssh-ed25519 "));
        assert!(keygen.stdout.contains("SHA256:"));

        // 4. `ssh-add -l`, `ssh-add -L`, and `ssh -T git@github.com` verify the key in-process
        let list_fp = execute_pipeline("ssh-add -l", &vfs, &mut env)?;
        assert!(list_fp.stdout.contains("Box Native Key"));
        let list_pub = execute_pipeline("ssh-add -L", &vfs, &mut env)?;
        assert!(list_pub.stdout.starts_with("ssh-ed25519 "));
        let auth_ok = execute_pipeline("ssh -T git@github.com", &vfs, &mut env)?;
        assert!(auth_ok.is_success());
        assert!(auth_ok.stdout.contains("successfully authenticated"));

        Ok(())
    }

    #[test]
    fn test_posix_shell_control_flow_globs_heredocs_arith_and_functions() -> Result<(), BoxError> {
        let vfs = InMemoryBoxVfs::new("/workspace");
        let mut env = BoxEnv::new("/workspace");

        // 1. Heredoc (`<< 'EOF'` and `<< EOF`) + Herestring (`<<<`)
        let heredoc_res = execute_pipeline(
            "cat << 'EOF' > src_list.txt\nalpha\nbeta\ngamma\nEOF\ncat src_list.txt | wc -l",
            &vfs,
            &mut env,
        )?;
        assert!(heredoc_res.is_success());
        assert_eq!(heredoc_res.stdout.trim(), "3");

        let herestring_res = execute_pipeline("cat <<< 'hello herestring'", &vfs, &mut env)?;
        assert_eq!(herestring_res.stdout, "hello herestring\n");

        // 2. Parameter expansion modifiers (${VAR:-default}, ${#VAR}, ${VAR#prefix}, ${VAR%suffix}) & $((...)) arithmetic
        let param_script = concat!(
            "UNSET_VAR=; echo \"$",
            "{UNSET_VAR:-fallback}\" && FILE_PATH=crates/flm-box/src/lib.rs && echo \"$",
            "{FILE_PATH##*/}\" \"$",
            "{FILE_PATH%/*}\" \"$",
            "{#FILE_PATH}\" $(( (10 + 5) * 2 ))"
        );
        let param_out = execute_pipeline(param_script, &vfs, &mut env)?;
        assert!(param_out.is_success());
        assert_eq!(
            param_out.stdout,
            "fallback\nlib.rs crates/flm-box/src 25 30\n"
        );

        // 3. VFS globbing (`*.rs`, `**/*.rs`) + `for` loop + `if / elif / else / fi`
        execute_pipeline(
            "mkdir -p crates/a/src crates/b/src && touch crates/a/src/one.rs crates/b/src/two.rs",
            &vfs,
            &mut env,
        )?;
        let loop_out = execute_pipeline(
            "COUNT=0\nfor f in crates/**/*.rs; do\n  if [[ \"$f\" == *one.rs ]]; then\n    echo \"first:$f\"\n  else\n    echo \"other:$f\"\n  fi\n  COUNT=$((COUNT + 1))\ndone\necho \"total=$COUNT\"",
            &vfs,
            &mut env,
        )?;
        assert!(loop_out.is_success());
        assert_eq!(
            loop_out.stdout,
            "first:crates/a/src/one.rs\nother:crates/b/src/two.rs\ntotal=2\n"
        );

        // 4. `while` loop + `case ... in ... esac` + shell functions + subshell `( ... )`
        let fn_out = execute_pipeline(
            "classify() {\n  case \"$1\" in\n    *.rs) echo \"rust:$1\" ;;\n    *.toml) echo \"toml:$1\" ;;\n    *) echo \"unknown:$1\" ;;\n  esac\n}\nclassify Cargo.toml\nclassify main.rs\n(cd crates && pwd)\npwd",
            &vfs,
            &mut env,
        )?;
        assert!(fn_out.is_success());
        assert_eq!(
            fn_out.stdout,
            "toml:Cargo.toml\nrust:main.rs\n/workspace/crates\n/workspace\n"
        );

        Ok(())
    }

    #[test]
    fn test_box_session_ergonomic_api_and_generic_telemetry() -> Result<(), BoxError> {
        let mut session = BoxSession::in_memory("/workspace")
            .with_shell_name("artist-box")
            .with_var("CUSTOM_TAG", "v2")
            .with_host_telemetry(33_554_432, 25_165_824, 104_857_600, 83_886_080, 12);

        assert_eq!(session.cwd(), "/workspace");
        assert_eq!(session.env().shell_name, "artist-box");
        session.write_file("notes.txt", b"item_a\nitem_b\n")?;
        assert!(session.exists("notes.txt"));
        assert_eq!(session.read_to_string("notes.txt")?, "item_a\nitem_b\n");

        let out = session.exec("cat notes.txt | grep item_b && echo $CUSTOM_TAG && nproc")?;
        assert!(out.is_success());
        assert_eq!(out.stdout, "item_b\nv2\n12\n");

        let allow_broker = AutomatedApprovalBroker::new(CommandApprovalDecision::AllowOnce);
        let rm_out = session.exec_authorized("rm notes.txt", &allow_broker)?;
        assert!(rm_out.is_success());
        assert!(!session.exists("notes.txt"));
        Ok(())
    }

    #[test]
    fn test_policy_command_subst_and_utf8_sed_awk_and_seq_bounds() -> Result<(), BoxError> {
        let roots = AllowedWorkspaceRoots::new(vec!["/workspace".to_owned()]);
        let policy = CommandSafetyPolicy::new(roots);

        let sub_eval = policy.classify_command("/workspace", "echo $(rm -rf src)");
        assert_ne!(sub_eval.tier, CommandSafetyTier::AutoAllow);
        assert_eq!(sub_eval.tier, CommandSafetyTier::AskUserApproval);

        let redir_eval = policy.classify_command("/workspace", "echo x 1> src/lib.rs");
        assert_ne!(redir_eval.tier, CommandSafetyTier::AutoAllow);
        assert_eq!(redir_eval.tier, CommandSafetyTier::AskUserApproval);

        let deny_sub = policy.classify_command("/workspace", "echo $(cat /etc/passwd)");
        assert_eq!(deny_sub.tier, CommandSafetyTier::HardDeny);

        let vfs = InMemoryBoxVfs::new("/workspace");
        let mut env = BoxEnv::new("/workspace");
        let sed_out =
            execute_pipeline("echo 'αβγ Foo foo δ' | sed 's/foo/BAR/gi'", &vfs, &mut env)?;
        assert_eq!(sed_out.stdout, "αβγ BAR BAR δ\n");

        let awk_out = execute_pipeline(
            "echo 'αβγ target_val' | awk '/αβγ/ {print $2}'",
            &vfs,
            &mut env,
        )?;
        assert_eq!(awk_out.stdout, "target_val\n");

        let seq_max = execute_pipeline(
            "seq 9223372036854775807 9223372036854775807",
            &vfs,
            &mut env,
        )?;
        assert_eq!(seq_max.stdout, "9223372036854775807\n");

        Ok(())
    }

    #[test]
    fn test_compound_statements_in_pipelines_and_multiline_var_subst() -> Result<(), BoxError> {
        let vfs = InMemoryBoxVfs::new("/workspace");
        let mut env = BoxEnv::new("/workspace");

        let for_pipe = execute_pipeline(
            "for i in 1 2 3 4 5; do echo \"item_$i $((i * i))\"; done | awk '{sum += $2} END {print \"squares_sum=\" sum}'",
            &vfs,
            &mut env,
        )?;
        assert!(for_pipe.is_success());
        assert_eq!(for_pipe.stdout.trim(), "squares_sum=55");

        let if_pipe = execute_pipeline("if true; then echo yes; fi | tr a-z A-Z", &vfs, &mut env)?;
        assert!(if_pipe.is_success());
        assert_eq!(if_pipe.stdout, "YES\n");

        let brace_pipe =
            execute_pipeline("{ echo alpha; echo beta; } | grep beta", &vfs, &mut env)?;
        assert!(brace_pipe.is_success());
        assert_eq!(brace_pipe.stdout, "beta\n");

        let subshell_pipe = execute_pipeline("(echo one; echo two) | head -n 1", &vfs, &mut env)?;
        assert!(subshell_pipe.is_success());
        assert_eq!(subshell_pipe.stdout, "one\n");

        let subst_assign = execute_pipeline(
            "x=$(for i in 1 2 3; do echo $i; done); echo \"sub=$x\"",
            &vfs,
            &mut env,
        )?;
        assert!(subst_assign.is_success());
        assert_eq!(subst_assign.stdout, "sub=1\n2\n3\n");

        #[cfg(unix)]
        {
            for script in [
                "for i in 1 2 3 4 5; do echo \"item_$i $((i * i))\"; done | awk '{sum += $2} END {print \"squares_sum=\" sum, \"avg=\" sum / NR}'",
                "if true; then echo yes; fi | tr a-z A-Z",
                "{ echo alpha; echo beta; } | grep beta",
                "(echo one; echo two) | head -n 1",
                "x=$(for i in 1 2 3; do echo $i; done); echo \"sub=$x\"",
            ] {
                let box_out = execute_pipeline(script, &vfs, &mut env)?;
                let host_out = std::process::Command::new("/bin/sh")
                    .args(["-c", script])
                    .output()
                    .expect("spawn /bin/sh for differential parity");
                assert_eq!(
                    box_out.stdout,
                    String::from_utf8_lossy(&host_out.stdout),
                    "differential parity mismatch for `{script}`"
                );
            }
        }

        Ok(())
    }
}
