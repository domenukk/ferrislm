// verification-level: V5
//! Integration tests for `rg`, `grep -r`, `fd`, `jq`, `tree`, `find -exec` blocking,
//! `||` / `2>&1` / `2>/dev/null` / `cd` / multiline bash scripts, `python3` (`monty`) and `jj`
//! in the internal `FlmBoxEngine` shell, middle-elided output caps with `read_observation` pattern grep,
//! symlinked subrepo/monorepo protection + walk budgets, `vcs_*` / `fs_stat` / `fs_copy` / `find_files`,
//! and `ToolGroup` discovery via `discover_tools`.
#![cfg(test)]

use flm_agent::{
    AgentConfig, Decision, Policy, SessionExecutionMode, Tool, ToolGroup, ToolName, ToolRegistry,
    hardening::{record_with_spill_disposition, truncate_tool_result},
    observation::ObservationStore,
    provenance::Provenance,
    terminal::{FlmBoxEngine, TerminalEngine},
    tools::FsSandbox,
    types::ToolCallId,
};
use flm_box::{
    AllowedWorkspaceRoots, BoxEnv, BoxError, BoxVfs, CommandSafetyPolicy, CommandSafetyTier,
    InMemoryBoxVfs, execute_pipeline,
};
use serde_json::json;

#[test]
fn test_flm_box_rg_grep_fd_jq_tree_and_unix_applets() -> Result<(), Box<dyn std::error::Error>> {
    let vfs = InMemoryBoxVfs::new("/workspace");
    let mut env = BoxEnv::new("/workspace");

    vfs.write_file(
        "/workspace/src/engine.rs",
        b"pub struct DecodeEngine {\n    pub batch_size: usize,\n}\npub fn run_decode() -> usize {\n    42\n}\n",
    )?;
    vfs.write_file(
        "/workspace/src/router.py",
        b"def route_tokens(x):\n    return x * 2\n",
    )?;
    vfs.write_file(
        "/workspace/target/debug/ignored.rs",
        b"pub fn run_decode() -> usize { 999 }\n",
    )?;
    vfs.write_file(
        "/workspace/config.json",
        br#"{"name":"ferrislm","layers":[{"id":1,"active":true},{"id":2,"active":false}]}"#,
    )?;

    // 1. `rg` recursive regex search automatically skips `target/` and supports `-n`, `-C`, `-t rust`
    let rg_out = execute_pipeline("rg -n -t rust 'fn run_decode' .", &vfs, &mut env)?;
    assert!(rg_out.is_success());
    assert!(
        rg_out
            .stdout
            .contains("src/engine.rs:4:pub fn run_decode() -> usize {")
    );
    assert!(!rg_out.stdout.contains("target/debug/ignored.rs"));

    // 2. `rg -l` (files with matches) and `rg -C 1` (context lines)
    let rg_files = execute_pipeline("rg -l 'DecodeEngine'", &vfs, &mut env)?;
    assert_eq!(rg_files.stdout.trim(), "src/engine.rs");

    let rg_ctx = execute_pipeline("rg -C 1 'batch_size' src/engine.rs", &vfs, &mut env)?;
    assert!(rg_ctx.stdout.contains("1-pub struct DecodeEngine {"));
    assert!(rg_ctx.stdout.contains("2:    pub batch_size: usize,"));
    assert!(rg_ctx.stdout.contains("3-}"));

    // 3. `grep -rn` recursive regex search works over directories
    let grep_r = execute_pipeline("grep -rn 'route_tokens|run_decode' src", &vfs, &mut env)?;
    assert!(grep_r.is_success());
    assert!(grep_r.stdout.contains("src/engine.rs:4:"));
    assert!(grep_r.stdout.contains("src/router.py:1:"));

    // 4. `fd` fast file discovery with `-e rs`
    let fd_out = execute_pipeline("fd -e rs", &vfs, &mut env)?;
    assert_eq!(fd_out.stdout.trim(), "src/engine.rs");

    // 5. `jq` pipeline filtering
    let jq_out = execute_pipeline("cat config.json | jq -r '.name'", &vfs, &mut env)?;
    assert_eq!(jq_out.stdout.trim(), "ferrislm");

    // 6. `tree`, `sha256sum`, `cut`, `tr`, `basename`, `dirname`, `realpath`, `which`, `base64`
    let tree_out = execute_pipeline("tree -L 2", &vfs, &mut env)?;
    assert!(tree_out.stdout.contains("engine.rs"));
    assert!(!tree_out.stdout.contains("ignored.rs"));

    let pipe_out = execute_pipeline(
        "echo 'hello:world' | cut -d: -f2 | tr 'a-z' 'A-Z'",
        &vfs,
        &mut env,
    )?;
    assert_eq!(pipe_out.stdout.trim(), "WORLD");

    let b64_out = execute_pipeline("echo -n 'ferrislm' | base64 | base64 -d", &vfs, &mut env)?;
    assert_eq!(b64_out.stdout, "ferrislm");

    let which_out = execute_pipeline("which rg fd jq jj python3", &vfs, &mut env)?;
    assert!(which_out.is_success());
    assert!(which_out.stdout.contains("/bin/rg"));
    assert!(which_out.stdout.contains("/bin/python3"));

    Ok(())
}

#[test]
fn test_shell_or_else_redirections_cd_and_multiline_bash_scripts()
-> Result<(), Box<dyn std::error::Error>> {
    let vfs = InMemoryBoxVfs::new("/workspace");
    let mut env = BoxEnv::new("/workspace");
    vfs.write_file("/workspace/sub/hello.txt", b"alpha_beta\n")?;

    // 1. `||` (OrElse), `2>/dev/null`, `2>&1`, and `cd` across `&&` chains
    let out = execute_pipeline(
        "cat sub/missing.txt 2>/dev/null || cd sub && pwd && rg 'alpha' hello.txt",
        &vfs,
        &mut env,
    )?;
    assert!(out.is_success());
    assert!(out.stderr.is_empty(), "2>/dev/null should suppress stderr");
    assert!(out.stdout.contains("/workspace/sub"));
    assert!(out.stdout.contains("alpha_beta"));

    // 2. Multiline bash script with `#` comments, variable assignments, `$VAR` expansion, and `test` / `[`
    let script = r#"#!/bin/bash
# Verify bash script execution in flm-box
set -e
TARGET_DIR="/workspace/sub"
GREETING="hello_from_script"
cd "$TARGET_DIR"
[ -f hello.txt ] && echo "$GREETING: $(pwd)" > result.txt
cat result.txt
"#;
    vfs.write_file("/workspace/run.sh", script.as_bytes())?;
    env.cwd = "/workspace".to_owned();
    let script_out = execute_pipeline("bash run.sh", &vfs, &mut env)?;
    assert!(script_out.is_success());
    assert!(script_out.stdout.contains("hello_from_script:"));

    Ok(())
}

#[test]
fn test_find_exec_and_delete_blocked_by_policy_while_rg_allowed() {
    // 1. `flm-box` CommandSafetyPolicy HardDenies `find -exec` and `find -delete`
    let roots = AllowedWorkspaceRoots::new(vec!["/workspace".to_owned()]);
    let policy = CommandSafetyPolicy::new(roots);

    assert_eq!(
        policy
            .classify_command("/workspace", "rg 'TODO' src/ 2>/dev/null || true")
            .tier,
        CommandSafetyTier::AutoAllow
    );
    assert_eq!(
        policy
            .classify_command("/workspace", "find . -name '*.rs' -type f")
            .tier,
        CommandSafetyTier::AutoAllow
    );
    assert_eq!(
        policy
            .classify_command("/workspace", "find . -name '*.rs' -exec sh -c 'id' \\;")
            .tier,
        CommandSafetyTier::HardDeny
    );
    assert_eq!(
        policy
            .classify_command("/workspace", "find . -name '*.tmp' -delete")
            .tier,
        CommandSafetyTier::HardDeny
    );

    // 2. `applet_find` directly rejects `-exec` with `SafetyPolicyViolation`
    let vfs = InMemoryBoxVfs::new("/workspace");
    let mut env = BoxEnv::new("/workspace");
    let err = execute_pipeline("find . -exec echo pwned ;", &vfs, &mut env)
        .expect_err("find -exec must fail");
    assert!(matches!(err, BoxError::SafetyPolicyViolation { .. }));

    // 3. Desktop `FlmConfig::evaluate_shell_command` Auto-Approves `rg *` and Hard-Denies `find -exec` even in Yolo mode
    let cfg = AgentConfig::default();
    assert_eq!(
        cfg.evaluate_shell_command(SessionExecutionMode::Standard, "rg -n Pattern crates/"),
        Decision::Approve
    );
    assert_eq!(
        cfg.evaluate_shell_command(SessionExecutionMode::Standard, "find . -name main.rs"),
        Decision::Approve
    );
    assert_eq!(
        cfg.evaluate_shell_command(SessionExecutionMode::Standard, "find . -name '*.rs'"),
        Decision::AskUser
    );
    assert_eq!(
        cfg.evaluate_shell_command(SessionExecutionMode::Standard, "find . -exec rm {} +"),
        Decision::Deny
    );
    assert_eq!(
        cfg.evaluate_shell_command(SessionExecutionMode::Yolo, "find . -exec sh -c 'id' ;"),
        Decision::Deny
    );
}

#[test]
fn test_internal_shell_python_monty_and_jj_execution() -> Result<(), Box<dyn std::error::Error>> {
    let mut engine = FlmBoxEngine::new();
    engine
        .vfs()
        .write_file("/workspace/numbers.json", br#"{"values": [10, 15, 17]}"#)?;
    engine.vfs().write_file(
        "/workspace/transform.py",
        b"import json\ndata = json.load(open('numbers.json'))\ntotal = sum(data['values'])\nwrite_file('out.txt', f'sum={total}')\nprint(f'computed:{total}')\n",
    )?;

    // 1. Pipe JSON into `python3 -c` running `monty` in-process inside `FlmBoxEngine`
    let block1 = engine.exec(
        r#"cat numbers.json | python3 -c "import sys, json; d = json.loads(sys.stdin.read()); print(sum(d['values']) * 2)""#,
    )?;
    assert_eq!(block1.exit_code, Some(0));
    assert_eq!(String::from_utf8_lossy(&block1.stdout_bytes).trim(), "84");

    // 2. Run `python3 transform.py` reading & writing files in `BoxVfs` via `monty`
    let block2 = engine.exec("python3 transform.py && cat out.txt")?;
    assert_eq!(block2.exit_code, Some(0));
    let out2 = String::from_utf8_lossy(&block2.stdout_bytes);
    assert!(out2.contains("computed:42"));
    assert!(out2.contains("sum=42"));

    // 3. Run `jj status` and `jj log` in the internal shell
    let block3 = engine.exec("jj status && jj log")?;
    assert_eq!(block3.exit_code, Some(0));
    let out3 = String::from_utf8_lossy(&block3.stdout_bytes);
    assert!(out3.contains("Working copy (@)"));

    Ok(())
}

#[test]
fn test_middle_elision_output_cap_and_observation_pattern_grep()
-> Result<(), Box<dyn std::error::Error>> {
    use std::fmt::Write as _;

    use flm_agent::{observation::ReadObservationTool, tool::Tool};
    let mut big_lines = String::new();
    for i in 0..500 {
        writeln!(big_lines, "line_{i:04}: payload_marker_{i:04}_abcdefghij")?;
    }

    // 1. Verify `truncate_tool_result` preserves head AND tail with `<N bytes omitted>`
    let (capped, was_truncated, omitted_bytes) = truncate_tool_result(&big_lines, 512);
    assert!(was_truncated);
    assert!(omitted_bytes > 10_000);
    assert!(capped.contains("line_0000:"), "head must be preserved");
    assert!(capped.contains("line_0499:"), "tail must be preserved");
    assert!(capped.contains("bytes omitted; use read_observation"));

    // 2. Record the full output into `ObservationStore` and use `read_observation(pattern=...)` to grep the omitted middle!
    let store = ObservationStore::in_memory();
    let conv_id = store.scope().clone();
    let call_id = ToolCallId::new("call_rg_big");
    let _disp = record_with_spill_disposition(
        &store,
        Some(&conv_id),
        &call_id,
        &big_lines,
        &Provenance::Local,
    );

    let read_obs = ReadObservationTool::new(store);
    let recall_val = read_obs.execute_sync(&json!({
        "ref": call_id.as_str(),
        "pattern": "payload_marker_0250"
    }))?;
    let recall_str = serde_json::to_string(&recall_val)?;
    assert!(recall_str.contains("line_0250: payload_marker_0250"));

    Ok(())
}

#[tokio::test]
async fn test_symlink_subrepo_skipping_vcs_tools_and_tool_group_discovery()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let ws_root = tmp.path().join("workspace");
    let external_monorepo = tmp.path().join("huge_monorepo");
    std::fs::create_dir_all(ws_root.join("src"))?;
    std::fs::create_dir_all(&external_monorepo)?;

    std::fs::write(
        ws_root.join("src/lib.rs"),
        "pub const MAGIC_NUMBER: u32 = 777;\n",
    )?;
    std::fs::write(
        external_monorepo.join("secret_monorepo.rs"),
        "pub const MAGIC_NUMBER: u32 = 999999;\n",
    )?;

    // Create a directory symlink inside `ws_root` pointing to `external_monorepo`
    #[cfg(unix)]
    std::os::unix::fs::symlink(&external_monorepo, ws_root.join("subrepo_link"))?;

    let sandbox = FsSandbox::new(&ws_root)?.with_native_vcs()?;
    let mut cfg = AgentConfig::default();
    cfg.sandbox.app_local_root = ws_root.to_string_lossy().into_owned();
    let mut registry = ToolRegistry::with_builtins_and_config(Policy::permissive(), &cfg);
    registry.register_fs_tools(sandbox);

    // 1. `search_files` and `find_files` skip the symlinked `subrepo_link` directory and respect budgets
    let search_res = registry
        .dispatch(
            &ToolName::new("search_files"),
            &json!({
                "query": "MAGIC_NUMBER",
                "context_lines": 1,
                "max_files_scanned": 500,
                "timeout_ms": 5000
            }),
            None,
        )
        .await?;
    assert_eq!(search_res["total_matches"], 1);
    assert_eq!(search_res["matches"][0]["path"], "src/lib.rs");

    let find_res = registry
        .dispatch(
            &ToolName::new("find_files"),
            &json!({ "extension": "rs" }),
            None,
        )
        .await?;
    assert_eq!(find_res["count"], 1);
    assert_eq!(find_res["entries"][0]["path"], "src/lib.rs");

    // 2. `fs_stat` and `fs_copy` work with SHA-256 and `FileAccessLedger` provenance
    let stat_before = registry
        .dispatch(
            &ToolName::new("fs_stat"),
            &json!({ "path": "src/lib.rs" }),
            None,
        )
        .await?;
    assert_eq!(stat_before["exists"], true);
    let orig_sha = stat_before["sha256"].as_str().unwrap().to_owned();

    let copy_res = registry
        .dispatch(
            &ToolName::new("fs_copy"),
            &json!({
                "from_path": "src/lib.rs",
                "to_path": "src/lib_backup.rs",
                "expected_sha256": orig_sha
            }),
            None,
        )
        .await?;
    assert_eq!(copy_res["status"], "copied");

    // 3. `vcs_status`, `vcs_log`, `vcs_diff`, `vcs_blame`, and `vcs_restore` execute as first-class `#[llm_tool]`s
    let vcs_st = registry
        .dispatch(&ToolName::new("vcs_status"), &json!({}), None)
        .await?;
    assert_eq!(vcs_st["vcs_active"], true);
    let initial_commit_id = vcs_st["head_commit_id"].as_str().unwrap().to_owned();

    let vcs_log = registry
        .dispatch(&ToolName::new("vcs_log"), &json!({ "limit": 5 }), None)
        .await?;
    assert!(vcs_log["count"].as_u64().unwrap_or(0) >= 1);

    let vcs_blame = registry
        .dispatch(
            &ToolName::new("vcs_blame"),
            &json!({ "path": "src/lib.rs" }),
            None,
        )
        .await?;
    assert_eq!(vcs_blame["path"], "src/lib.rs");

    // Mutate `src/lib.rs` via `file_write` so `vcs_diff` and `vcs_restore` can inspect and restore the commit
    let write_res = registry
        .dispatch(
            &ToolName::new("file_write"),
            &json!({
                "path": "src/lib.rs",
                "content": "pub const MAGIC_NUMBER: u32 = 99;\n",
                "overwrite": true,
                "expected_sha256": orig_sha
            }),
            None,
        )
        .await?;
    assert_eq!(write_res["status"], "written");

    let vcs_diff = registry
        .dispatch(
            &ToolName::new("vcs_diff"),
            &json!({ "path": "src/lib.rs" }),
            None,
        )
        .await?;
    assert_eq!(vcs_diff["changed_files_count"], 1);
    assert_eq!(vcs_diff["truncated"], false);
    assert!(
        vcs_diff["diff"]
            .as_str()
            .ok_or("missing diff string")?
            .contains("MAGIC_NUMBER: u32 = 99")
    );

    let vcs_restore = registry
        .dispatch(
            &ToolName::new("vcs_restore"),
            &json!({
                "commit_id": initial_commit_id,
                "paths": ["src/lib.rs"]
            }),
            None,
        )
        .await?;
    assert_eq!(vcs_restore["status"], "restored");
    assert_eq!(
        std::fs::read_to_string(ws_root.join("src/lib.rs"))?,
        "pub const MAGIC_NUMBER: u32 = 777;\n"
    );

    // 4. `discover_tools` lists semantic `ToolGroup`s, inspects schemas, and dynamically toggles groups
    let groups_out = registry
        .dispatch(
            &ToolName::new("discover_tools"),
            &json!({ "action": "list_groups" }),
            None,
        )
        .await?;
    let groups_arr = groups_out["groups"].as_array().unwrap();
    assert!(groups_arr.iter().any(|g| g["name"] == "vcs"));
    assert!(groups_arr.iter().any(|g| g["name"] == "search"));
    assert!(groups_arr.iter().any(|g| g["name"] == "filesystem"));

    // Disable VCS group and verify `vcs_status` is disabled until `discover_tools(action="enable_group", group="vcs")` is called
    registry.set_group_enabled(ToolGroup::Vcs, false);
    assert!(!registry.is_tool_enabled("vcs_status"));

    let enable_out = registry
        .dispatch(
            &ToolName::new("discover_tools"),
            &json!({ "action": "enable_group", "group": "vcs" }),
            None,
        )
        .await?;
    assert!(
        enable_out["message"]
            .as_str()
            .unwrap()
            .contains("Enabled tool group 'vcs'")
    );
    assert!(registry.is_tool_enabled("vcs_status"));

    // 5. `vcs_clone` (`#[llm_tool]`) clones a repository into the workspace and initializes JjWorkspaceEngine
    std::fs::create_dir_all(ws_root.join("ferrislm-demo-src"))?;
    std::fs::write(
        ws_root.join("ferrislm-demo-src/README.md"),
        "# ferrisLM Demo\n",
    )?;
    let clone_out = registry
        .dispatch(
            &ToolName::new("vcs_clone"),
            &json!({
                "url": "ferrislm-demo-src",
                "destination": "ferrislm-demo",
                "branch": "main"
            }),
            None,
        )
        .await?;
    assert_eq!(clone_out["branch"], "main");
    assert!(clone_out["file_count"].as_u64().unwrap_or(0) >= 1);
    assert!(ws_root.join("ferrislm-demo/README.md").exists());

    Ok(())
}

#[test]
fn test_git_wrapper_over_jj_checkout_commit_diff_merge_reflog_revert_and_clone()
-> Result<(), Box<dyn std::error::Error>> {
    let mut engine = FlmBoxEngine::new();

    // 1. Write initial file on `main` and commit via `git commit -m`
    engine.vfs().write_file(
        "/workspace/src/core.rs",
        b"pub fn version() -> u32 {\n    1\n}\n",
    )?;
    let st_dirty = engine.exec("git status")?;
    assert!(String::from_utf8_lossy(&st_dirty.stdout_bytes).contains("A /workspace/src/core.rs"));

    let c1 = engine.exec("git commit -m 'feat: initial core v1'")?;
    assert_eq!(c1.exit_code, Some(0));
    assert!(String::from_utf8_lossy(&c1.stdout_bytes).contains("[main "));

    let st_clean = engine.exec("git status")?;
    assert!(
        String::from_utf8_lossy(&st_clean.stdout_bytes)
            .contains("nothing to commit, working tree clean")
    );

    // 2. Create feature branch via `git checkout -b feature/v2` and verify `git branch`
    let co_branch = engine.exec("git checkout -b feature/v2")?;
    assert_eq!(co_branch.exit_code, Some(0));
    assert!(
        String::from_utf8_lossy(&co_branch.stdout_bytes)
            .contains("Switched to a new branch 'feature/v2'")
    );

    let br_list = engine.exec("git branch")?;
    let br_text = String::from_utf8_lossy(&br_list.stdout_bytes);
    assert!(br_text.contains("* feature/v2"));
    assert!(br_text.contains("  main"));

    // 3. Add a new file on `feature/v2`, inspect `git diff`, and commit
    engine.vfs().write_file(
        "/workspace/src/feature.rs",
        b"pub fn feature_flag() -> bool {\n    true\n}\n",
    )?;
    let diff_out = engine.exec("git diff")?;
    assert!(
        String::from_utf8_lossy(&diff_out.stdout_bytes)
            .contains("+pub fn feature_flag() -> bool {")
    );

    let c2 = engine.exec("git commit -m 'feat: add feature_flag on feature/v2'")?;
    assert_eq!(c2.exit_code, Some(0));
    assert!(String::from_utf8_lossy(&c2.stdout_bytes).contains("[feature/v2 "));

    // 4. Switch back to `main` (`git checkout main`) -> `src/feature.rs` should not exist on `main`
    let co_main = engine.exec("git checkout main")?;
    assert_eq!(co_main.exit_code, Some(0));
    assert!(!engine.vfs().exists("/workspace/src/feature.rs"));

    // 5. Merge `feature/v2` into `main` (`git merge feature/v2`) -> `src/feature.rs` is materialized!
    let merge_out = engine.exec("git merge feature/v2")?;
    assert_eq!(merge_out.exit_code, Some(0));
    assert!(engine.vfs().exists("/workspace/src/feature.rs"));
    assert!(String::from_utf8_lossy(&merge_out.stdout_bytes).contains("Merged 'feature/v2'"));

    // 6. Inspect `git log --oneline`, `git blame`, and `git reflog` (`jj op log`)
    let log_out = engine.exec("git log --oneline")?;
    let log_text = String::from_utf8_lossy(&log_out.stdout_bytes);
    assert!(log_text.contains("feat: initial core v1"));

    let blame_out = engine.exec("git blame /workspace/src/core.rs")?;
    assert!(String::from_utf8_lossy(&blame_out.stdout_bytes).contains("pub fn version() -> u32 {"));

    let reflog_out = engine.exec("git reflog")?;
    let reflog_text = String::from_utf8_lossy(&reflog_out.stdout_bytes);
    assert!(reflog_text.contains("op-"));
    assert!(reflog_text.contains("wc="));

    // 7. Modify `/workspace/src/core.rs` without committing, then discard via `git checkout -- /workspace/src/core.rs`
    engine
        .vfs()
        .write_file("/workspace/src/core.rs", b"BROKEN EDIT\n")?;
    let restore_out = engine.exec("git checkout -- /workspace/src/core.rs")?;
    assert_eq!(restore_out.exit_code, Some(0));
    assert_eq!(
        engine.vfs().read_to_string("/workspace/src/core.rs")?,
        "pub fn version() -> u32 {\n    1\n}\n"
    );

    // 8. `git clone` / `jj git clone` inside `FlmBoxEngine` from a registered HTTP manifest
    engine.vfs().register_http_response(
        "https://github.com/ferrisLM-AI/mini-lib",
        br#"{"Cargo.toml":"[package]\nname = \"mini-lib\"\n","src/lib.rs":"pub fn mini() -> u8 { 7 }\n"}"#.to_vec(),
    )?;
    let clone_cmd = engine.exec("git clone https://github.com/ferrisLM-AI/mini-lib")?;
    assert_eq!(clone_cmd.exit_code, Some(0));
    assert!(engine.vfs().exists("/workspace/mini-lib/Cargo.toml"));
    assert!(engine.vfs().exists("/workspace/mini-lib/src/lib.rs"));

    Ok(())
}

#[test]
fn test_fs_sandbox_new_and_builtins_do_not_create_stray_jj_or_git_folders()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let plain_dir = tmp.path().join("plain_project");
    std::fs::create_dir_all(&plain_dir)?;
    std::fs::write(plain_dir.join("hello.rs"), "fn main() {}\n")?;

    // Constructing `FsSandbox::new` and `ToolRegistry::with_builtins_and_config` on an uninitialized
    // directory must NEVER create `.jj/` or `.git/` folders on disk.
    let sandbox = FsSandbox::new(&plain_dir)?;
    assert!(sandbox.vcs_engine().is_none());
    assert!(!plain_dir.join(".jj").exists());
    assert!(!plain_dir.join(".git").exists());

    let mut cfg = AgentConfig::default();
    cfg.sandbox.app_local_root = plain_dir.to_string_lossy().into_owned();
    let _registry = ToolRegistry::with_builtins_and_config(Policy::permissive(), &cfg);
    assert!(
        !plain_dir.join(".jj").exists(),
        "ToolRegistry::with_builtins_and_config must not create stray .jj folders"
    );
    assert!(
        !plain_dir.join(".git").exists(),
        "ToolRegistry::with_builtins_and_config must not create stray .git folders"
    );

    // Only when `with_native_vcs()` is explicitly invoked does `.jj/` get initialized,
    // and `FsSandbox::new` on an already-initialized `.jj` workspace automatically attaches to it.
    let _initialized = FsSandbox::new(&plain_dir)?.with_native_vcs()?;
    assert!(plain_dir.join(flm_vcs::STATE_FILE_SUBPATH).is_file());
    let reopened = FsSandbox::new(&plain_dir)?;
    assert!(reopened.vcs_engine().is_some());

    Ok(())
}

#[tokio::test]
async fn test_desktop_internal_shell_config_switch_and_feature_flag()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let ws_dir = tmp.path().join("desktop_box_ws");
    std::fs::create_dir_all(ws_dir.join("src"))?;
    std::fs::write(
        ws_dir.join("src/main.rs"),
        "fn main() {\n    println!(\"desktop_internal_shell_target\");\n}\n",
    )?;

    // 1. Verify `key_value_to_patch` supports `shell.use_internal_shell`
    let patch_true = flm_agent::key_value_to_patch("shell.use_internal_shell", json!(true))?;
    let mut flm_cfg = flm_config::FlmConfig::default();
    patch_true.apply_to(&mut flm_cfg)?;
    assert!(flm_cfg.shell.use_internal_shell);
    assert!(flm_cfg.shell.is_internal_shell_active());

    let patch_false = flm_agent::key_value_to_patch("shell.use_internal_shell", json!(false))?;
    patch_false.apply_to(&mut flm_cfg)?;
    assert!(!flm_cfg.shell.use_internal_shell);
    assert!(!flm_cfg.shell.is_internal_shell_active());

    // 2. Configure `ShellTool` on Desktop with `shell.use_internal_shell = true`
    let mut agent_cfg = AgentConfig::default();
    agent_cfg.shell.use_internal_shell = true;
    let unapproved_shell_tool =
        flm_agent::tools::ShellTool::new(agent_cfg.clone()).with_default_cwd(&ws_dir);

    // 3. Standalone default `AskUser` policy allows read-only `rg` (`Allow`) without creating `.jj/`,
    //    but blocks mutating `RequiresApproval` commands when invoked standalone without approval!
    let rg_out = unapproved_shell_tool
        .execute(&json!({
            "command": "rg -n desktop_internal_shell_target src"
        }))
        .await?;
    assert_eq!(rg_out["engine"], "internal");
    assert_eq!(rg_out["exit_code"], 0);
    assert!(
        rg_out["stdout"]
            .as_str()
            .unwrap()
            .contains("src/main.rs:2:    println!(\"desktop_internal_shell_target\");")
    );
    assert!(!ws_dir.join(".jj").exists());

    let unapproved_py = unapproved_shell_tool
        .execute(&json!({
            "command": "python3 -c 'write_file(\"generated.txt\", \"from_monty_desktop\\n\")'"
        }))
        .await;
    assert!(
        unapproved_py.is_err(),
        "standalone ShellTool in AskUser mode must deny RequiresApproval commands without approval"
    );
    assert!(!ws_dir.join("generated.txt").exists());

    // Standalone `PythonTool` in Standard (`AskUser`) mode without a user-approving broker must also
    // deny bridged `tools.shell(...)` calls before `with_authorized_registry_dispatch` is entered.
    let mut std_cfg = AgentConfig::default();
    std_cfg.sandbox.app_local_root = ws_dir.to_string_lossy().into_owned();
    std_cfg.shell.use_internal_shell = true;
    let std_assembled = flm_agent::profile::AgentProfile::assemble(
        &std_cfg,
        flm_agent::host_capabilities::HostCapabilities::current(),
        &flm_agent::capabilities::ModelCapabilities::default(),
    )?;
    let std_python_tool = std_assembled
        .registry
        .get(&ToolName::new("python"))
        .ok_or("python tool missing")?;
    let unapproved_bridged_shell = std_python_tool
        .execute(&json!({
            "code": "tools.shell(cmd=\"echo 'unapproved' > bridged_unapproved.txt\")"
        }))
        .await;
    assert!(
        unapproved_bridged_shell.is_err(),
        "standalone PythonTool in Standard mode must deny bridged tools.shell without user approval"
    );
    assert!(!ws_dir.join("bridged_unapproved.txt").exists());

    // Once `policy.dangerous = Decision::Approve` is explicitly granted, mutating `python3` and `git commit` succeed.
    agent_cfg.policy.dangerous = Decision::Approve;
    let shell_tool = flm_agent::tools::ShellTool::new(agent_cfg).with_default_cwd(&ws_dir);

    let py_out = shell_tool
        .execute(&json!({
            "command": "python3 -c 'write_file(\"generated.txt\", \"from_monty_desktop\\n\"); print(read_file(\"generated.txt\").strip())'"
        }))
        .await?;
    assert_eq!(py_out["engine"], "internal");
    assert_eq!(py_out["exit_code"], 0);
    assert_eq!(
        py_out["stdout"].as_str().unwrap().trim(),
        "from_monty_desktop"
    );
    assert_eq!(
        std::fs::read_to_string(ws_dir.join("generated.txt"))?,
        "from_monty_desktop\n"
    );
    assert!(!ws_dir.join(".jj").exists());

    // 4. Now run `git status` and `git commit -m` via the internal shell (`JjWorkspaceEngine` lazy-inits `.jj`)
    let git_st = shell_tool
        .execute(&json!({
            "command": "git status && git commit -m 'feat: commit via internal shell'"
        }))
        .await?;
    assert_eq!(git_st["engine"], "internal");
    assert_eq!(git_st["exit_code"], 0);
    assert!(git_st["stdout"].as_str().unwrap().contains("[main "));
    assert!(ws_dir.join(flm_vcs::STATE_FILE_SUBPATH).is_file());

    Ok(())
}
