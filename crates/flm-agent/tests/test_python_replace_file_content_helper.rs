// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L98.C.3`: High-level Python file replacement helper (`replace_file_content`)
//! in the `monty` runtime backed by `FsSandbox` atomic write-replace with self-verifying counts (§10.3, §10.8).
#![cfg(test)]

use flm_agent::{
    Permission, Policy,
    tool::{Tool, ToolError},
    tools::{FsSandbox, PythonTool, replace_file_content},
};
use serde_json::json;

fn permissive_tool(sandbox: &FsSandbox) -> PythonTool {
    let mut policy = Policy::default_desktop();
    policy.auto_approve.insert(Permission::WriteLocal);
    PythonTool::new()
        .with_policy(policy)
        .with_sandbox(sandbox.clone())
}

#[tokio::test]
async fn test_python_replace_file_content_unique_replacement() {
    let temp = tempfile::tempdir().expect("tempdir");
    let file_path = temp.path().join("unique_mod.py");
    std::fs::write(
        &file_path,
        "VERSION = '1.0.0'\nAPP_NAME = 'ferris'\nBUILD = 42\n",
    )
    .expect("seed file");

    let sandbox = FsSandbox::new(temp.path()).expect("sandbox");
    let py_tool = permissive_tool(&sandbox);

    // 1. Unique replacement with count omitted (count=None)
    let res_unique = py_tool
        .execute(&json!({
            "code": r#"
n1 = replace_file_content("unique_mod.py", "1.0.0", "1.1.0")
with open("unique_mod.py", "r", encoding="utf-8") as f:
    content = f.read()
{"n1": n1, "content": content}
"#
        }))
        .await
        .expect("unique replace_file_content should succeed");

    assert_eq!(res_unique["result"]["n1"], json!(1));
    assert_eq!(
        res_unique["result"]["content"],
        json!("VERSION = '1.1.0'\nAPP_NAME = 'ferris'\nBUILD = 42\n")
    );

    // 2. Direct Rust helper replace_file_content
    let rust_applied =
        replace_file_content(&sandbox, "unique_mod.py", "BUILD = 42", "BUILD = 43", None)
            .expect("direct rust replace_file_content should succeed");
    assert_eq!(rust_applied, 1);
    let final_disk = std::fs::read_to_string(&file_path).expect("read final file");
    assert_eq!(
        final_disk,
        "VERSION = '1.1.0'\nAPP_NAME = 'ferris'\nBUILD = 43\n"
    );
}

#[tokio::test]
async fn test_python_replace_file_content_loud_count_mismatch() {
    let temp = tempfile::tempdir().expect("tempdir");
    let file_path = temp.path().join("repeated.txt");
    std::fs::write(&file_path, "item = foo\nother = foo\nfinal = foo\n").expect("seed file");

    let sandbox = FsSandbox::new(temp.path()).expect("sandbox");
    let py_tool = permissive_tool(&sandbox);

    // 1. Target occurs 3 times; count=None must fail loudly requiring unique match
    let caught_unspecified = py_tool
        .execute(&json!({
            "code": r#"
msg = ""
try:
    replace_file_content("repeated.txt", "foo", "bar")
except ValueError as err:
    msg = str(err)
msg
"#
        }))
        .await
        .expect("catching ValueError should succeed");

    let err_str = caught_unspecified["result"].as_str().expect("error string");
    assert!(
        err_str.contains("matched 3 occurrences") && err_str.contains("expected 1"),
        "expected loud mismatch mentioning 3 occurrences and expected 1, got: {err_str}"
    );

    // 2. Target occurs 3 times; count=2 must fail loudly naming expected_count mismatch
    let caught_mismatch = py_tool
        .execute(&json!({
            "code": r#"
msg = ""
try:
    replace_file_content("repeated.txt", "foo", "bar", count=2)
except ValueError as err:
    msg = str(err)
msg
"#
        }))
        .await
        .expect("catching ValueError should succeed");

    let err_str2 = caught_mismatch["result"].as_str().expect("error string");
    assert!(
        err_str2.contains("matched 3 occurrences") && err_str2.contains("expected_count=2"),
        "expected loud mismatch mentioning 3 occurrences and expected_count=2, got: {err_str2}"
    );

    // Disk must be unmodified after failed attempts
    assert_eq!(
        std::fs::read_to_string(&file_path).expect("read file"),
        "item = foo\nother = foo\nfinal = foo\n"
    );

    // 3. Target occurs 3 times; count=3 matches declared intent and replaces all 3
    let res_exact = py_tool
        .execute(&json!({
            "code": r#"
n = replace_file_content("repeated.txt", "foo", "bar", count=3)
with open("repeated.txt", "r") as f:
    content = f.read()
{"n": n, "content": content}
"#
        }))
        .await
        .expect("exact count replacement should succeed");

    assert_eq!(res_exact["result"]["n"], json!(3));
    assert_eq!(
        res_exact["result"]["content"],
        json!("item = bar\nother = bar\nfinal = bar\n")
    );
}

#[tokio::test]
async fn test_python_replace_file_content_over_64kib_without_truncation() {
    let temp = tempfile::tempdir().expect("tempdir");
    let file_path = temp.path().join("large_payload.dat");

    // Construct a file > 64 KiB (e.g. 70,000 bytes) with a unique marker to replace
    let prefix = "A".repeat(35_000);
    let marker = "TARGET_KEY_TO_BE_REPLACED";
    let suffix = "B".repeat(35_000);
    let original_content = format!("{prefix}\n{marker}\n{suffix}\n");
    let original_len = original_content.len();
    assert!(
        original_len > 64 * 1024,
        "test fixture must exceed 64 KiB boundary, got {original_len}"
    );

    std::fs::write(&file_path, &original_content).expect("seed large file");

    let sandbox = FsSandbox::new(temp.path()).expect("sandbox");
    let py_tool = permissive_tool(&sandbox);

    let res = py_tool
        .execute(&json!({
            "code": r#"
n = replace_file_content("large_payload.dat", "TARGET_KEY_TO_BE_REPLACED", "REPLACEMENT_VALUE_OK")
n
"#
        }))
        .await
        .expect("replace_file_content on >64 KiB file should succeed");

    assert_eq!(res["result"], json!(1));

    // Verify on disk: file must remain >64 KiB and not truncated by the 64 KiB TOOL_RESULT_MAX_BYTES limit
    let disk_content = std::fs::read_to_string(&file_path).expect("read large file from disk");
    assert!(
        disk_content.len() > 64 * 1024,
        "file on disk must remain > 64 KiB, actual len: {}",
        disk_content.len()
    );
    assert!(!disk_content.contains(marker), "marker must be replaced");
    assert!(
        disk_content.contains("REPLACEMENT_VALUE_OK"),
        "replacement must be present"
    );
    assert_eq!(
        disk_content,
        format!("{prefix}\nREPLACEMENT_VALUE_OK\n{suffix}\n")
    );
}

#[tokio::test]
async fn test_python_replace_file_content_missing_target_raises_value_error_and_blocks_escape() {
    let temp = tempfile::tempdir().expect("tempdir");
    let file_path = temp.path().join("config.txt");
    std::fs::write(&file_path, "host = localhost\nport = 8080\n").expect("seed config.txt");

    let sandbox = FsSandbox::new(temp.path()).expect("sandbox");
    let py_tool = permissive_tool(&sandbox);

    // Missing target raises descriptive ValueError in Python
    let caught_out = py_tool
        .execute(&json!({
            "code": r#"
caught_msg = ""
try:
    replace_file_content("config.txt", "nonexistent_token", "replacement")
except ValueError as err:
    caught_msg = str(err)
caught_msg
"#
        }))
        .await
        .expect("script catching ValueError should succeed");

    let msg = caught_out["result"].as_str().expect("error message string");
    assert!(
        msg.contains("target substring not found"),
        "expected descriptive ValueError message, got: {msg}"
    );
    assert_eq!(
        std::fs::read_to_string(&file_path).expect("file unchanged"),
        "host = localhost\nport = 8080\n"
    );

    // Path traversal outside sandbox root must fail with PermissionDenied
    let err = py_tool
        .execute(&json!({
            "code": r#"
replace_file_content("../escape.txt", "a", "b")
"#
        }))
        .await
        .expect_err("escape path must fail");
    assert!(
        matches!(err, ToolError::PermissionDenied { .. }),
        "expected PermissionDenied, got: {err:?}"
    );
}
