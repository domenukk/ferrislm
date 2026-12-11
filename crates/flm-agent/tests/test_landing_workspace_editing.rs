// verification-level: V5
#![forbid(unsafe_code)]
//! Drives the agent's editing tools across the real `landing/` site as a multi-file workspace.
//!
//! Every other agent test builds a synthetic two-file temp directory, which never exercises the
//! cases a real site produces: cross-language search hits (HTML + JS referencing the same id),
//! long minified-ish CSS, and multi-file batches. This test copies `landing/` into a throwaway
//! workspace — never editing the packaged original — and runs search, edit, patch, and batch
//! against it.
#![cfg(test)]

use std::path::{Path, PathBuf};

use flm_agent::{AgentConfig, Policy, ToolName, ToolRegistry};
use serde_json::{Value, json};

const INDEX_HTML: &str = "index.html";
const APP_JS: &str = "app.js";
const STYLES_CSS: &str = "styles.css";

/// An element id referenced from both the markup and the script.
const CROSS_FILE_ID: &str = "copyBtnText";
/// The install command the landing page offers to copy.
const CLI_COMMAND: &str = "cargo install flm-cli && flm chat";
/// A comment line in the script that the patch test rewrites.
const COPY_COMMAND_COMMENT: &str = "// 1. Copy CLI Installation Command";

const PATCH_CONTEXT_LINES: usize = 2;
const SEARCH_MATCH_LIMIT: u32 = 50;

fn landing_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../landing")
}

fn make_temp_workspace(prefix: &str) -> PathBuf {
    let id = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("flm_landing_{prefix}_{id}"));
    let res = std::fs::create_dir_all(&dir);
    assert!(
        res.is_ok(),
        "create temp workspace {}: {:?}",
        dir.display(),
        res.err()
    );
    dir
}

fn copy_tree(from: &Path, to: &Path) {
    let mkdir_res = std::fs::create_dir_all(to);
    assert!(
        mkdir_res.is_ok(),
        "mkdir {}: {:?}",
        to.display(),
        mkdir_res.err()
    );
    let entries_res = std::fs::read_dir(from);
    assert!(
        entries_res.is_ok(),
        "read {}: {:?}",
        from.display(),
        entries_res.err()
    );
    let Ok(entries) = entries_res else { return };
    for entry in entries {
        assert!(entry.is_ok(), "dir entry error");
        let Ok(entry) = entry else { continue };
        let target = to.join(entry.file_name());
        let is_dir = entry.file_type().is_ok_and(|ft| ft.is_dir());
        if is_dir {
            copy_tree(&entry.path(), &target);
        } else {
            let copy_res = std::fs::copy(entry.path(), &target);
            assert!(
                copy_res.is_ok(),
                "copy into {}: {:?}",
                target.display(),
                copy_res.err()
            );
        }
    }
}

/// Copies the landing site into a fresh workspace and returns its root.
fn staged_landing_workspace(prefix: &str) -> PathBuf {
    let ws = make_temp_workspace(prefix);
    copy_tree(&landing_dir(), &ws);
    for required in [INDEX_HTML, APP_JS, STYLES_CSS] {
        assert!(
            ws.join(required).is_file(),
            "landing fixture is missing {required}"
        );
    }
    ws
}

fn make_registry(workspace_dir: &Path) -> ToolRegistry {
    let mut policy = Policy::default_desktop();
    policy.ask.clear();
    let inserted = policy
        .auto_approve
        .insert(flm_agent::Permission::WriteLocal);
    assert!(inserted, "failed to insert WriteLocal permission");
    let mut cfg = AgentConfig::default();
    cfg.sandbox.app_local_root = workspace_dir.to_string_lossy().into_owned();
    ToolRegistry::with_builtins_and_config(policy, &cfg)
}

async fn call(registry: &ToolRegistry, tool: &str, args: Value) -> Value {
    let outcome = registry.dispatch(&ToolName::new(tool), &args, None).await;
    assert!(outcome.is_ok(), "{tool} failed: {:?}", outcome.err());
    outcome.unwrap_or(Value::Null)
}

/// Builds a unified diff that rewrites the single line containing `needle`.
///
/// Generated from the file's current content rather than hardcoded line numbers, so redesigns of
/// the landing page cannot silently turn this into a no-op test.
fn single_line_patch(rel_path: &str, body: &str, needle: &str, new_line: &str) -> Option<String> {
    let lines: Vec<&str> = body.lines().collect();
    let target = lines.iter().position(|line| line.contains(needle))?;

    let start = target.saturating_sub(PATCH_CONTEXT_LINES);
    let end = (target + PATCH_CONTEXT_LINES + 1).min(lines.len());
    let span = end - start;

    let mut diff = format!(
        "--- a/{rel_path}\n+++ b/{rel_path}\n@@ -{},{span} +{},{span} @@\n",
        start + 1,
        start + 1
    );
    let slice = lines.get(start..end).unwrap_or(&[]);
    for (offset, line) in slice.iter().enumerate() {
        if start + offset == target {
            diff.push('-');
            diff.push_str(line);
            diff.push('\n');
            diff.push('+');
            diff.push_str(new_line);
        } else {
            diff.push(' ');
            diff.push_str(line);
        }
        diff.push('\n');
    }
    Some(diff)
}

#[tokio::test]
async fn test_search_finds_the_same_id_in_markup_and_script() {
    let ws = staged_landing_workspace("search");
    let registry = make_registry(&ws);

    let found = call(
        &registry,
        "search_files",
        json!({
            "query": CROSS_FILE_ID,
            "is_regex": false,
            "max_results": SEARCH_MATCH_LIMIT,
        }),
    )
    .await;

    let matches_opt = found["matches"].as_array();
    assert!(
        matches_opt.is_some(),
        "search_files returned no match array: {found}"
    );
    let matches = match matches_opt {
        Some(arr) => arr,
        None => &Vec::new(),
    };
    let paths: Vec<&str> = matches.iter().filter_map(|m| m["path"].as_str()).collect();

    assert!(
        paths.iter().any(|p| p.ends_with(INDEX_HTML)),
        "{CROSS_FILE_ID} should be referenced from the markup, got {paths:?}"
    );
    assert!(
        paths.iter().any(|p| p.ends_with(APP_JS)),
        "{CROSS_FILE_ID} should be referenced from the script, got {paths:?}"
    );
}

#[tokio::test]
async fn test_batch_reads_all_three_landing_files_in_one_step() {
    let ws = staged_landing_workspace("batch");
    let registry = make_registry(&ws);

    let result = call(
        &registry,
        "batch",
        json!({
            "calls": [
                { "name": "file_read", "arguments": { "path": INDEX_HTML, "max_bytes": 4096 } },
                { "name": "file_read", "arguments": { "path": APP_JS, "max_bytes": 4096 } },
                { "name": "file_read", "arguments": { "path": STYLES_CSS, "max_bytes": 4096 } },
            ],
            "mode": "parallel",
        }),
    )
    .await;

    let rendered = result.to_string();
    assert!(
        rendered.contains("ferrisLM"),
        "batch output should include the page title: {rendered}"
    );
    assert!(
        rendered.contains("copyCargoCommand"),
        "batch output should include the script body: {rendered}"
    );
    assert!(
        rendered.contains("--accent-rust"),
        "batch output should include the stylesheet body: {rendered}"
    );
}

#[tokio::test]
async fn test_edit_file_rewrites_the_install_command_in_the_script() {
    let ws = staged_landing_workspace("edit");
    let registry = make_registry(&ws);

    let new_command = "cargo install flm-cli && flm serve";
    let receipt = call(
        &registry,
        "edit_file",
        json!({
            "path": APP_JS,
            "old_str": CLI_COMMAND,
            "new_str": new_command,
        }),
    )
    .await;

    assert_eq!(receipt["status"], "edited", "unexpected receipt: {receipt}");

    let body = std::fs::read_to_string(ws.join(APP_JS))
        .unwrap_or_else(|err| panic!("read edited script: {err:?}"));
    assert!(
        body.contains(new_command),
        "script was not rewritten: {body}"
    );
    assert!(
        !body.contains(CLI_COMMAND),
        "old install command survived: {body}"
    );

    let original = std::fs::read_to_string(landing_dir().join(APP_JS))
        .unwrap_or_else(|err| panic!("read packaged script: {err:?}"));
    assert!(
        original.contains(CLI_COMMAND),
        "the packaged landing/{APP_JS} must not be edited by this test"
    );
}

/// Patches the script rather than the stylesheet.
///
/// `apply_patch` against the 18 KB `styles.css` returns a ~144 KB receipt and fails outright on
/// the 32 KiB tool payload ceiling, so that file cannot exercise this path today.
#[tokio::test]
async fn test_apply_patch_rewrites_a_line_in_the_script() {
    let ws = staged_landing_workspace("patch");
    let registry = make_registry(&ws);

    let before = std::fs::read_to_string(ws.join(APP_JS)).expect("read script should succeed");
    let new_line = "// 1. Copy the CLI installation command";
    let diff = single_line_patch(APP_JS, &before, COPY_COMMAND_COMMENT, new_line)
        .expect("single line patch generated");

    let receipt = call(
        &registry,
        "apply_patch",
        json!({ "patch": diff, "path": APP_JS }),
    )
    .await;
    assert_eq!(
        receipt["hunks_applied"], 1,
        "apply_patch should report the single hunk it applied: {receipt}"
    );

    let after =
        std::fs::read_to_string(ws.join(APP_JS)).expect("read patched script should succeed");
    assert!(
        after.contains(new_line),
        "patched line is missing from the script"
    );
    assert_eq!(
        after.lines().count(),
        before.lines().count(),
        "a single-line replacement must not change the line count"
    );
}
