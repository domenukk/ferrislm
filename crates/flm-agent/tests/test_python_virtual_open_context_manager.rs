// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L91.B.1`: Virtual `open` builtin and context manager (`__enter__` / `__exit__`)
//! inside embedded Python (`PythonTool`), backed by `FsSandbox` atomic write-replace and traversal protection.
#![cfg(test)]

use flm_agent::{
    Permission, Policy,
    tool::{Tool, ToolError},
    tools::{FsSandbox, PythonTool},
};
use serde_json::json;

#[tokio::test]
async fn test_python_virtual_open_context_manager_read_write_append_and_exclusive() {
    let temp = tempfile::tempdir().expect("tempdir");
    let sandbox = FsSandbox::new(temp.path()).expect("sandbox");
    let mut policy = Policy::default_desktop();
    policy.auto_approve.insert(Permission::WriteLocal);
    let py_tool = PythonTool::new()
        .with_policy(policy)
        .with_sandbox(sandbox.clone());

    // 1. Write using `with open(..., 'w', encoding='utf-8') as f:` + `.write` + `.writelines`
    let write_out = py_tool
        .execute(&json!({
            "code": r#"
with open("notes/todo.txt", "w", encoding="utf-8") as f:
    f.write("first line\n")
    f.writelines(["second line\n", "third line\n"])
"ok"
"#
        }))
        .await
        .expect("virtual open write should succeed");
    assert_eq!(write_out["result"], json!("ok"));

    let written_path = temp.path().join("notes/todo.txt");
    let disk_content = std::fs::read_to_string(&written_path).expect("file written to disk");
    assert_eq!(disk_content, "first line\nsecond line\nthird line\n");

    // 2. Append using `with open(..., 'a') as f:`
    let append_out = py_tool
        .execute(&json!({
            "code": r#"
with open("notes/todo.txt", "a", encoding="utf-8") as f:
    f.write("fourth line\n")
"appended"
"#
        }))
        .await
        .expect("virtual open append should succeed");
    assert_eq!(append_out["result"], json!("appended"));

    // 3. Read using `.readline`, `.readlines`, and `.read`
    let read_out = py_tool
        .execute(&json!({
            "code": r#"
with open("notes/todo.txt", "r", encoding="utf-8") as f:
    first = f.readline()
    rest = f.readlines()

with open("notes/todo.txt", "r") as f2:
    full = f2.read()

{"first": first, "rest_count": len(rest), "last": rest[-1], "full_len": len(full)}
"#
        }))
        .await
        .expect("virtual open read should succeed");

    assert_eq!(read_out["result"]["first"], json!("first line\n"));
    assert_eq!(read_out["result"]["rest_count"], json!(3));
    assert_eq!(read_out["result"]["last"], json!("fourth line\n"));
    assert_eq!(
        read_out["result"]["full_len"],
        json!("first line\nsecond line\nthird line\nfourth line\n".len())
    );

    // 4. Exclusive create mode `'x'` succeeds on a new file and raises FileExistsError on an existing file
    let excl_out = py_tool
        .execute(&json!({
            "code": r#"
with open("notes/exclusive.txt", "x", encoding="utf-8") as f:
    f.write("created once")

already_exists = False
try:
    with open("notes/exclusive.txt", "x") as f2:
        f2.write("overwrite attempt")
except FileExistsError:
    already_exists = True

already_exists
"#
        }))
        .await
        .expect("exclusive create test should succeed");
    assert_eq!(excl_out["result"], json!(true));
    assert_eq!(
        std::fs::read_to_string(temp.path().join("notes/exclusive.txt"))
            .expect("exclusive file content"),
        "created once"
    );
}

#[tokio::test]
async fn test_python_virtual_open_rejects_workspace_escape() {
    let temp = tempfile::tempdir().expect("tempdir");
    let sandbox = FsSandbox::new(temp.path()).expect("sandbox");
    let mut policy = Policy::default_desktop();
    policy.auto_approve.insert(Permission::WriteLocal);
    let py_tool = PythonTool::new().with_policy(policy).with_sandbox(sandbox);

    let err = py_tool
        .execute(&json!({
            "code": r#"
with open("../outside_workspace.txt", "w", encoding="utf-8") as f:
    f.write("escaped")
"#
        }))
        .await
        .expect_err("traversal outside workspace root must be rejected");

    assert!(
        matches!(err, ToolError::PermissionDenied { .. }),
        "expected PermissionDenied on traversal outside sandbox root, got: {err:?}"
    );
    assert!(!temp.path().join("../outside_workspace.txt").exists());
}
