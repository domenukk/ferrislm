// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L73.A.1`:
//! Unified `WorkspaceContext` & Stateful CWD Persistence across `FsSandbox`, `ShellTool`, and `PythonTool`.
#![cfg(test)]

use std::{path::Path, sync::Arc};

use flm_agent::{
    Policy, Tool, ToolRegistry,
    config::AgentConfig,
    sandbox::{
        BoxVfs, InMemoryBoxVfs, RelativePathBuf, SandboxEscape, SharedWorkspaceContext,
        WorkspaceContext, WorkspaceRoot,
    },
    tools::{
        fs::{FileReadTool, FileWriteTool, FsSandbox},
        python::PythonTool,
        shell::ShellTool,
    },
};
use serde_json::json;

#[tokio::test]
async fn test_workspace_cwd_persists_across_shell_fs_and_python_tools() {
    let temp = tempfile::tempdir().expect("create tempdir");
    let ctx = WorkspaceContext::new(temp.path()).expect("create workspace context");
    let workspace = SharedWorkspaceContext::new(ctx);

    let sandbox = FsSandbox::new(temp.path())
        .expect("create fs sandbox")
        .with_workspace_context(workspace.clone());

    // Create sub_a/sub_b directory structure on disk
    std::fs::create_dir_all(temp.path().join("sub_a/sub_b")).expect("mkdir sub_a/sub_b");

    let shell = ShellTool::new(AgentConfig::default()).with_workspace_context(workspace.clone());
    let fs_write = FileWriteTool::new(sandbox.clone());
    let fs_read = FileReadTool::new(sandbox.clone());

    // Step 1: ShellTool executes `cd sub_a && pwd` -> updates shared WorkspaceContext CWD to `sub_a`
    let out1 = shell
        .execute(&json!({ "command": "cd sub_a && pwd" }))
        .await
        .expect("shell cd sub_a");
    assert_eq!(workspace.cwd_relative().as_str(), "sub_a");
    assert!(
        out1.to_string().contains("sub_a"),
        "expected pwd output to contain sub_a, got: {out1}"
    );

    // Step 2: FileWriteTool writes relative path `note.txt` -> resolves against current CWD (`sub_a/note.txt`)
    let write_out = fs_write
        .execute(&json!({
            "path": "note.txt",
            "content": "written inside sub_a"
        }))
        .await
        .expect("fs_write in sub_a");
    assert!(
        write_out.to_string().contains("note.txt"),
        "unexpected write_out: {write_out}"
    );
    assert!(
        temp.path().join("sub_a/note.txt").exists(),
        "file must be created at <root>/sub_a/note.txt"
    );

    // Step 3: PythonTool sees `os.getcwd` inside `sub_a`, can `os.chdir("sub_b")`,
    // and `tools.fs_write` / `tools.fs_read` resolve relative to the updated CWD (`sub_a/sub_b`)
    let mut registry = ToolRegistry::new(Policy::permissive());
    registry
        .register(FileReadTool::new(sandbox.clone()))
        .expect("register file_read");
    registry
        .register(FileWriteTool::new(sandbox.clone()))
        .expect("register file_write");

    let mut python = PythonTool::new().with_workspace_context(workspace.clone());
    python.sync_from_registry(&registry);

    let py_out = python
        .execute(&json!({
            "code": r#"
cwd_before = os.getcwd()
os.chdir("sub_b")
cwd_after = os.getcwd()
tools.fs_write(path="nested.txt", content="hello from sub_b")
read_back = tools.fs_read(path="nested.txt")
print(cwd_before + "|" + cwd_after + "|" + read_back["content"])
"#
        }))
        .await
        .expect("python cwd & tools execution");

    let stdout_str = py_out["stdout"].as_str().unwrap_or("");
    assert!(
        stdout_str.contains("sub_a")
            && stdout_str.contains("sub_a/sub_b")
            && stdout_str.contains("hello from sub_b"),
        "unexpected python stdout: {stdout_str}"
    );
    assert_eq!(workspace.cwd_relative().as_str(), "sub_a/sub_b");

    // Step 4: Subsequent FileReadTool call reads `nested.txt` directly from active CWD (`sub_a/sub_b`)
    let read_out = fs_read
        .execute(&json!({ "path": "nested.txt" }))
        .await
        .expect("fs_read nested.txt from sub_a/sub_b");
    assert!(read_out.to_string().contains("hello from sub_b"));
}

#[tokio::test]
async fn test_sandbox_escape_rejected_in_workspace_shell_and_python() {
    let temp = tempfile::tempdir().expect("create tempdir");
    std::fs::create_dir_all(temp.path().join("nested")).expect("mkdir nested");

    let ctx = WorkspaceContext::new(temp.path()).expect("create workspace context");
    let workspace = SharedWorkspaceContext::new(ctx);

    let new_dir = workspace
        .chdir("nested")
        .expect("set initial cwd to nested");
    assert!(new_dir.ends_with("nested"));
    assert_eq!(workspace.cwd_relative().as_str(), "nested");

    // Direct WorkspaceContext escape attempt
    let err = workspace
        .chdir("../../outside_root")
        .expect_err("traversal outside workspace root must fail");
    assert!(
        matches!(err, SandboxEscape::EscapeDetected { .. }),
        "expected EscapeDetected, got: {err:?}"
    );
    assert_eq!(
        workspace.cwd_relative().as_str(),
        "nested",
        "failed chdir must not mutate active CWD"
    );

    // ShellTool `cd ../../outside` escape attempt
    let shell = ShellTool::new(AgentConfig::default()).with_workspace_context(workspace.clone());
    let shell_err = shell
        .execute(&json!({ "command": "cd ../../outside" }))
        .await
        .expect_err("shell cd outside workspace root must fail");
    assert!(
        shell_err.to_string().to_lowercase().contains("escape"),
        "expected sandbox escape error from shell, got: {shell_err}"
    );
    assert_eq!(workspace.cwd_relative().as_str(), "nested");

    // PythonTool `os.chdir("../../outside")` escape attempt
    let python = PythonTool::new().with_workspace_context(workspace.clone());
    let py_err = python
        .execute(&json!({ "code": "os.chdir('../../outside')" }))
        .await
        .expect_err("python os.chdir outside workspace root must fail");
    assert!(
        py_err.to_string().to_lowercase().contains("escape"),
        "expected sandbox escape error from python os.chdir, got: {py_err}"
    );
    assert_eq!(workspace.cwd_relative().as_str(), "nested");
}

#[test]
fn test_in_memory_box_vfs_supports_wasm_and_mobile_sandboxes() {
    let root_path = std::path::PathBuf::from("/wasm_workspace");
    let vfs = Arc::new(InMemoryBoxVfs::new(root_path.clone()));
    let root = WorkspaceRoot::from_canonical_path("wasm", root_path.clone());
    let box_vfs: Arc<dyn BoxVfs> = vfs.clone();
    let mut workspace = WorkspaceContext::with_vfs(root, RelativePathBuf::root(), box_vfs);

    let dir_path = root_path.join("agents/logs");
    vfs.create_dir_all(&dir_path)
        .expect("create_dir_all in InMemoryBoxVfs");
    let chdir_abs = workspace
        .chdir("agents/logs")
        .expect("chdir to agents/logs");
    assert_eq!(chdir_abs, dir_path);

    let (file_rel, file_abs) = workspace
        .resolve_relative(Path::new("session.log"))
        .expect("resolve session.log in agents/logs");
    assert_eq!(file_rel.as_str(), "agents/logs/session.log");

    vfs.write_file(&file_abs, b"entry=1\n")
        .expect("write_file in InMemoryBoxVfs");
    let data = vfs
        .read_to_string(&file_abs)
        .expect("read_to_string in InMemoryBoxVfs");
    assert_eq!(data, "entry=1\n");

    let entries = vfs.read_dir(&dir_path).expect("read_dir in InMemoryBoxVfs");
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].name, "session.log");
    assert!(!entries[0].is_dir);
    assert_eq!(entries[0].size_bytes, 8);
}
