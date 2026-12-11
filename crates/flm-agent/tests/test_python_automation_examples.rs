// verification-level: V5
#![forbid(unsafe_code)]
//! Executes every script in `examples/automation/` through the sandboxed Python (`monty`) VM.
//!
//! The examples are documentation, and documentation that is never run rots silently: a renamed
//! tool argument or a changed result field would leave the published scripts broken with nothing
//! failing. Each test drives one script end to end against a throwaway workspace and asserts on
//! its returned value, so any such change breaks this test instead.
#![cfg(test)]

use std::path::{Path, PathBuf};

use flm_agent::{AgentConfig, Policy, ToolName, ToolRegistry};
use serde_json::{Value, json};

const PYTHON_TOOL: &str = "python";
const RUST_FILE_PATTERN: &str = "rs";
/// Byte threshold that the fixture's large file clears and its small files do not.
const OVERSIZED_THRESHOLD_BYTES: u64 = 256;

fn examples_automation_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/automation")
}

fn load_example(script_name: &str) -> std::io::Result<String> {
    let path = examples_automation_dir().join(script_name);
    std::fs::read_to_string(path)
}

fn make_temp_workspace(prefix: &str) -> PathBuf {
    let id = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("flm_automation_{prefix}_{id}"));
    let res = std::fs::create_dir_all(&dir);
    assert!(
        res.is_ok(),
        "create temp workspace {}: {:?}",
        dir.display(),
        res.err()
    );
    dir
}

/// Writes a small Rust-ish fixture tree with known marker counts and one oversized file.
fn seed_fixture_workspace(root: &Path) {
    let small =
        "// TODO: tighten this bound\nfn load_widget() -> u32 {\n    load_widget_inner()\n}\n";
    let other = "// FIXME: load_widget is called twice here\nfn main() {\n    let _ignored = load_widget();\n}\n";
    let large = format!("// padding\n{}\nfn big() {{}}\n", "// ".repeat(200));

    let w1 = std::fs::write(root.join("widget.rs"), small);
    assert!(w1.is_ok(), "write widget.rs: {:?}", w1.err());
    let w2 = std::fs::write(root.join("main.rs"), other);
    assert!(w2.is_ok(), "write main.rs: {:?}", w2.err());
    let w3 = std::fs::write(root.join("generated.rs"), large);
    assert!(w3.is_ok(), "write generated.rs: {:?}", w3.err());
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

async fn run_example(
    registry: &ToolRegistry,
    script_name: &str,
    code: &str,
    inputs: Value,
) -> Value {
    let outcome = registry
        .dispatch(
            &ToolName::new(PYTHON_TOOL),
            &json!({ "code": code, "inputs": inputs }),
            None,
        )
        .await;
    assert!(
        outcome.is_ok(),
        "{script_name} failed to execute: {:?}",
        outcome.err()
    );
    let output = outcome.unwrap_or(Value::Null);
    let result_opt = output.get("result").cloned();
    assert!(
        result_opt.is_some(),
        "{script_name} produced no result field: {output}"
    );
    match result_opt {
        Some(val) => val,
        None => Value::Null,
    }
}

#[tokio::test]
async fn test_codebase_audit_example_counts_markers_and_oversized_files() {
    let ws = make_temp_workspace("audit");
    seed_fixture_workspace(&ws);
    let registry = make_registry(&ws);

    let code = load_example("codebase_audit.py").expect("read codebase_audit.py");
    let result = run_example(
        &registry,
        "codebase_audit.py",
        &code,
        json!({ "file_pattern": RUST_FILE_PATTERN, "max_bytes": OVERSIZED_THRESHOLD_BYTES }),
    )
    .await;

    assert_eq!(
        result["marker_counts"]["TODO"], 1,
        "expected exactly one TODO in the fixture: {result}"
    );
    assert_eq!(
        result["marker_counts"]["FIXME"], 1,
        "expected exactly one FIXME in the fixture: {result}"
    );
    assert_eq!(
        result["total_markers"], 2,
        "unexpected marker total: {result}"
    );

    let oversized_opt = result["oversized_files"].as_array();
    assert!(
        oversized_opt.is_some(),
        "oversized_files is not an array: {result}"
    );
    let oversized = match oversized_opt {
        Some(v) => v,
        None => &Vec::new(),
    };
    assert_eq!(
        oversized.len(),
        1,
        "only generated.rs clears the threshold: {result}"
    );
    assert_eq!(oversized[0]["path"], "generated.rs");
}

#[tokio::test]
async fn test_batch_rename_symbol_example_rewrites_every_mentioning_file() {
    let ws = make_temp_workspace("rename");
    seed_fixture_workspace(&ws);
    let registry = make_registry(&ws);

    let code = load_example("batch_rename_symbol.py").expect("read batch_rename_symbol.py");
    let result = run_example(
        &registry,
        "batch_rename_symbol.py",
        &code,
        json!({
            "old_symbol": "load_widget",
            "new_symbol": "load_gadget",
            "file_pattern": RUST_FILE_PATTERN,
        }),
    )
    .await;

    assert_eq!(
        result["files_rewritten"], 2,
        "widget.rs and main.rs both mention the symbol: {result}"
    );

    for file in ["widget.rs", "main.rs"] {
        let path = ws.join(file);
        let body = std::fs::read_to_string(&path).unwrap_or_else(|err| {
            panic!("failed to read rewritten fixture {}: {err}", path.display());
        });
        assert!(
            !body.contains("load_widget"),
            "{file} still contains the old symbol: {body}"
        );
        assert!(
            body.contains("load_gadget"),
            "{file} is missing the new symbol: {body}"
        );
    }
}

#[tokio::test]
async fn test_scheduled_digest_example_writes_a_report_into_the_workspace() {
    let ws = make_temp_workspace("digest");
    seed_fixture_workspace(&ws);
    let registry = make_registry(&ws);

    let report_name = "digest.md";
    let code = load_example("scheduled_digest.py").expect("read scheduled_digest.py");
    let result = run_example(
        &registry,
        "scheduled_digest.py",
        &code,
        json!({ "report_path": report_name, "file_pattern": RUST_FILE_PATTERN }),
    )
    .await;

    assert_eq!(result["report_path"], report_name);
    assert_eq!(
        result["marker_counts"]["TODO"], 1,
        "digest disagrees with the fixture: {result}"
    );

    let report_path = ws.join(report_name);
    let report = std::fs::read_to_string(&report_path).unwrap_or_else(|err| {
        panic!(
            "digest report was not written to {}: {err}",
            report_path.display()
        );
    });
    assert!(
        report.starts_with("# Workspace digest"),
        "unexpected report body: {report}"
    );
    assert!(
        report.contains("| TODO | 1 |"),
        "report is missing the marker row: {report}"
    );
}

/// A missing required input must fail the script rather than silently assuming a default.
#[tokio::test]
async fn test_examples_reject_missing_required_inputs() {
    let ws = make_temp_workspace("missing_inputs");
    seed_fixture_workspace(&ws);
    let registry = make_registry(&ws);

    let code = load_example("codebase_audit.py").expect("read codebase_audit.py");
    let outcome = registry
        .dispatch(
            &ToolName::new(PYTHON_TOOL),
            &json!({ "code": code, "inputs": { "file_pattern": RUST_FILE_PATTERN } }),
            None,
        )
        .await;

    let rendered = match outcome {
        Ok(value) => value.to_string(),
        Err(err) => err.to_string(),
    };
    assert!(
        rendered.contains("missing required input: max_bytes"),
        "omitting max_bytes must be reported, got: {rendered}"
    );
}
