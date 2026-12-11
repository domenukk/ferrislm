// verification-level: V5
//! Path-traversal security test matrix and sandboxed filesystem tests.
#![cfg(test)]

use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_agent::{
    Permission, Tool, ToolCallRequest, ToolError, ToolRegistry,
    tools::{FileReadTool, FileWriteTool, FsSandbox, ListDirTool},
    types::ToolName,
};
use serde_json::json;

/// Test fixture providing a temporary directory for sandbox testing.
struct TempSandboxDir {
    path: PathBuf,
}

impl TempSandboxDir {
    fn new(prefix: &str) -> Result<Self, Box<dyn Error>> {
        let temp_base = std::env::temp_dir();
        let unique_id = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let path = temp_base.join(format!("flm_test_{prefix}_{unique_id}"));
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempSandboxDir {
    fn drop(&mut self) {
        if self.path.exists() {
            let res = fs::remove_dir_all(&self.path);
            if let Err(e) = res {
                tracing::warn!("failed to cleanup temp sandbox dir: {e}");
            }
        }
    }
}

#[test]
fn test_fs_sandbox_initialization() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("init")?;
    let sandbox = FsSandbox::new(temp.path())?;
    assert_eq!(
        sandbox.root(),
        &flm_config::security::canonicalize_clean(temp.path())?
    );

    // Non-existent path returns error
    let non_existent = temp.path().join("does_not_exist_xyz_123");
    let err_missing = FsSandbox::new(&non_existent);
    assert!(err_missing.is_err());
    Ok(())
}

#[test]
fn test_file_read_and_write_roundtrip() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("roundtrip")?;
    let sandbox = FsSandbox::new(temp.path())?;

    let read_tool = FileReadTool::new(sandbox.clone());
    let write_tool = FileWriteTool::new(sandbox);

    assert_eq!(read_tool.name().as_str(), "file_read");
    assert_eq!(read_tool.permission(), Permission::ReadLocal);
    assert_eq!(write_tool.name().as_str(), "file_write");
    assert_eq!(write_tool.permission(), Permission::WriteLocal);

    // 1. Reading non-existent file returns NotFound error
    let err_read = read_tool.execute_sync(&json!({ "path": "note.txt" }));
    assert!(matches!(err_read, Err(ToolError::NotFound { .. })));

    // 2. Write file
    let write_res1 = write_tool.execute_sync(&json!({
        "path": "note.txt",
        "content": "Hello Flm Agent!"
    }))?;
    assert_eq!(write_res1.get("status"), Some(&json!("written")));
    assert_eq!(write_res1.get("bytes_written"), Some(&json!(16)));

    // 3. Read back file
    let read_res1 = read_tool.execute_sync(&json!({ "path": "note.txt" }))?;
    assert_eq!(read_res1.get("content"), Some(&json!("Hello Flm Agent!")));
    assert_eq!(read_res1.get("truncated"), Some(&json!(false)));

    // 4. Append to file
    let write_res2 = write_tool.execute_sync(&json!({
        "path": "note.txt",
        "content": "\nSecond line.",
        "append": true
    }))?;
    assert_eq!(write_res2.get("append"), Some(&json!(true)));

    // 5. Read appended file
    let read_res2 = read_tool.execute_sync(&json!({ "path": "note.txt" }))?;
    assert_eq!(
        read_res2.get("content"),
        Some(&json!("Hello Flm Agent!\nSecond line."))
    );
    Ok(())
}

#[test]
fn test_file_read_truncation_limits() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("truncation")?;
    let sandbox = FsSandbox::new(temp.path())?;

    let read_tool = FileReadTool::new(sandbox.clone());
    let write_tool = FileWriteTool::new(sandbox);

    // Create 1000 byte content
    let large_content = "A".repeat(1000);
    write_tool.execute_sync(&json!({
        "path": "large.txt",
        "content": large_content
    }))?;

    // Read with max_bytes: 100
    let res = read_tool.execute_sync(&json!({
        "path": "large.txt",
        "max_bytes": 100
    }))?;

    assert_eq!(res.get("bytes_read"), Some(&json!(100)));
    assert_eq!(res.get("total_bytes"), Some(&json!(1000)));
    assert_eq!(res.get("truncated"), Some(&json!(true)));
    let text = res
        .get("content")
        .and_then(serde_json::Value::as_str)
        .ok_or("missing content string")?;
    assert_eq!(text.len(), 100);
    Ok(())
}

#[test]
fn test_list_dir_structure() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("listdir")?;
    let sandbox = FsSandbox::new(temp.path())?;

    let write_tool = FileWriteTool::new(sandbox.clone());
    let list_tool = ListDirTool::new(sandbox);

    assert_eq!(list_tool.name().as_str(), "list_dir");
    assert_eq!(list_tool.permission(), Permission::ReadLocal);

    // Create a couple of files and subdirectories
    write_tool.execute_sync(&json!({ "path": "a_file.txt", "content": "123" }))?;
    write_tool.execute_sync(&json!({ "path": "sub/b_file.txt", "content": "45678" }))?;

    // List root directory
    let list_root = list_tool.execute_sync(&json!({}))?;
    let entries = list_root
        .get("entries")
        .and_then(serde_json::Value::as_array)
        .ok_or("entries array missing")?;
    assert_eq!(entries.len(), 2);

    let entry0 = entries.first().ok_or("missing entry 0")?;
    assert_eq!(entry0.get("name"), Some(&json!("a_file.txt")));
    assert_eq!(entry0.get("is_file"), Some(&json!(true)));
    assert_eq!(entry0.get("is_dir"), Some(&json!(false)));

    let entry1 = entries.get(1).ok_or("missing entry 1")?;
    assert_eq!(entry1.get("name"), Some(&json!("sub")));
    assert_eq!(entry1.get("is_dir"), Some(&json!(true)));

    // List sub directory
    let list_sub = list_tool.execute_sync(&json!({ "path": "sub" }))?;
    let sub_entries = list_sub
        .get("entries")
        .and_then(serde_json::Value::as_array)
        .ok_or("sub_entries array missing")?;
    assert_eq!(sub_entries.len(), 1);
    let sub_first = sub_entries.first().ok_or("missing sub entry 0")?;
    assert_eq!(sub_first.get("name"), Some(&json!("b_file.txt")));

    // List non-existent directory returns NotFound
    let err_missing = list_tool.execute_sync(&json!({ "path": "non_existent_dir" }));
    assert!(matches!(err_missing, Err(ToolError::NotFound { .. })));
    Ok(())
}

#[test]
fn test_nested_directory_auto_creation() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("nested")?;
    let sandbox = FsSandbox::new(temp.path())?;

    let write_tool = FileWriteTool::new(sandbox.clone());
    let read_tool = FileReadTool::new(sandbox);

    // Write to deeply nested path
    write_tool.execute_sync(&json!({
        "path": "level1/level2/level3/data.json",
        "content": "{\"status\": \"ok\"}"
    }))?;

    let read_res = read_tool.execute_sync(&json!({ "path": "level1/level2/level3/data.json" }))?;
    assert_eq!(
        read_res.get("content"),
        Some(&json!("{\"status\": \"ok\"}"))
    );
    Ok(())
}

#[test]
fn test_path_traversal_matrix_rejection() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("traversal_matrix")?;
    let sandbox = FsSandbox::new(temp.path())?;

    let read_tool = FileReadTool::new(sandbox.clone());
    let write_tool = FileWriteTool::new(sandbox);

    let traversal_payloads = [
        "../escape.txt",
        "../../etc/passwd",
        "folder/../../outside.txt",
        "folder/../../../root.txt",
        "..",
        "./..",
        "a/b/c/../../../../etc/shadow",
    ];

    for payload in traversal_payloads {
        let read_err = read_tool.execute_sync(&json!({ "path": payload }));
        assert!(
            matches!(read_err, Err(ToolError::PermissionDenied { .. })),
            "Expected PermissionDenied for reading '{payload}', got: {read_err:?}"
        );

        let write_err = write_tool.execute_sync(&json!({
            "path": payload,
            "content": "malicious payload"
        }));
        assert!(
            matches!(write_err, Err(ToolError::PermissionDenied { .. })),
            "Expected PermissionDenied for writing '{payload}', got: {write_err:?}"
        );
    }
    Ok(())
}

#[test]
fn test_absolute_path_rejection() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("abs_paths")?;
    let sandbox = FsSandbox::new(temp.path())?;

    let read_tool = FileReadTool::new(sandbox.clone());
    let write_tool = FileWriteTool::new(sandbox);

    let abs_payloads = ["/etc/passwd", "/tmp", "/var/log/syslog", "/root/.bashrc"];
    for payload in abs_payloads {
        let read_err = read_tool.execute_sync(&json!({ "path": payload }));
        assert!(
            matches!(read_err, Err(ToolError::PermissionDenied { .. })),
            "Expected PermissionDenied for reading absolute path '{payload}'"
        );

        let write_err = write_tool.execute_sync(&json!({
            "path": payload,
            "content": "exploit"
        }));
        assert!(
            matches!(write_err, Err(ToolError::PermissionDenied { .. })),
            "Expected PermissionDenied for writing absolute path '{payload}'"
        );
    }
    Ok(())
}

#[test]
fn test_nul_byte_injection_rejection() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("nul_bytes")?;
    let sandbox = FsSandbox::new(temp.path())?;

    let read_tool = FileReadTool::new(sandbox.clone());
    let write_tool = FileWriteTool::new(sandbox);

    let nul_payloads = [
        "file\0.txt",
        "sub/\0/escape",
        "doc.txt\0/etc/passwd",
        "\0secret",
    ];
    for payload in nul_payloads {
        let read_err = read_tool.execute_sync(&json!({ "path": payload }));
        assert!(
            matches!(read_err, Err(ToolError::InvalidArgs { .. })),
            "Expected InvalidArgs for NUL byte in '{payload}'"
        );

        let write_err = write_tool.execute_sync(&json!({
            "path": payload,
            "content": "exploit"
        }));
        assert!(
            matches!(write_err, Err(ToolError::InvalidArgs { .. })),
            "Expected InvalidArgs for NUL byte in '{payload}'"
        );
    }

    let empty_err = read_tool.execute_sync(&json!({ "path": "" }));
    assert!(matches!(empty_err, Err(ToolError::InvalidArgs { .. })));
    Ok(())
}

#[test]
fn test_symlink_escape_rejection_and_internal_symlink_allowance() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("symlink_test")?;
    let sandbox = FsSandbox::new(temp.path())?;

    #[cfg(unix)]
    let read_tool = FileReadTool::new(sandbox.clone());
    let write_tool = FileWriteTool::new(sandbox);

    // 1. Create a legitimate file inside sandbox
    write_tool.execute_sync(&json!({ "path": "target.txt", "content": "inside target" }))?;

    // 2. Create an internal symlink pointing to target.txt
    #[cfg(unix)]
    let canon_root = temp.path().canonicalize()?;
    #[cfg(unix)]
    {
        let internal_symlink_path = canon_root.join("symlink_internal.txt");
        std::os::unix::fs::symlink(canon_root.join("target.txt"), &internal_symlink_path)?;

        // Reading through internal symlink SHOULD SUCCEED
        let res = read_tool.execute_sync(&json!({ "path": "symlink_internal.txt" }))?;
        assert_eq!(res.get("content"), Some(&json!("inside target")));
    }

    // 3. Create an external symlink pointing outside sandbox (e.g. to /tmp or parent)
    #[cfg(unix)]
    {
        let outside_dir = std::env::temp_dir();
        let outside_target = outside_dir.join("flm_outside_secret.txt");
        fs::write(&outside_target, "secret outside data")?;

        let rogue_symlink_path = canon_root.join("symlink_rogue.txt");
        std::os::unix::fs::symlink(&outside_target, &rogue_symlink_path)?;

        // Reading through rogue symlink MUST BE REJECTED with PermissionDenied
        let rogue_read_err = read_tool.execute_sync(&json!({ "path": "symlink_rogue.txt" }));
        assert!(
            matches!(rogue_read_err, Err(ToolError::PermissionDenied { .. })),
            "Expected PermissionDenied for rogue symlink, got {rogue_read_err:?}"
        );

        // Writing through rogue symlink MUST BE REJECTED
        let rogue_write_err = write_tool.execute_sync(&json!({
            "path": "symlink_rogue.txt",
            "content": "overwrite outside data"
        }));
        assert!(
            matches!(rogue_write_err, Err(ToolError::PermissionDenied { .. })),
            "Expected PermissionDenied for writing to rogue symlink, got {rogue_write_err:?}"
        );

        if let Err(e) = fs::remove_file(&outside_target) {
            tracing::warn!("failed to remove temp outside file: {e}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn test_sandboxed_fs_registry_dispatch_and_policies() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("policy_dispatch")?;
    let sandbox = FsSandbox::new(temp.path())?;

    // 1. Desktop policy: ReadLocal auto-approved, WriteLocal requires user
    let mut desktop_registry = ToolRegistry::with_default_policy();
    desktop_registry.register_fs_tools(sandbox.clone());

    let write_tool = Arc::new(FileWriteTool::new(sandbox.clone()));
    let write_direct = write_tool.execute_sync(&json!({
        "path": "desktop_test.txt",
        "content": "desktop test"
    }));
    assert!(write_direct.is_ok());

    // Dispatch file_read via desktop registry -> auto-approved
    let req_read = ToolCallRequest::new(
        ToolName::new("file_read"),
        json!({ "path": "desktop_test.txt" }),
    );
    let read_output = desktop_registry.dispatch_request(&req_read).await?;
    assert_eq!(read_output.get("content"), Some(&json!("desktop test")));

    // Dispatch file_write via desktop registry -> requires approval
    let req_write = ToolCallRequest::new(
        ToolName::new("file_write"),
        json!({ "path": "new.txt", "content": "hello" }),
    );
    let decision = desktop_registry.check_request(&req_write)?;
    assert!(decision.requires_user());

    // 2. Mobile policy: ReadLocal AND WriteLocal both require approval (denied/ask by default on mobile)
    let mut mobile_registry = ToolRegistry::with_mobile_policy();
    mobile_registry.register_fs_tools(sandbox);

    let mobile_decision_read = mobile_registry.check_request(&req_read)?;
    assert!(
        mobile_decision_read.requires_user(),
        "file_read on mobile must require user approval by default"
    );

    let mobile_decision_write = mobile_registry.check_request(&req_write)?;
    assert!(
        mobile_decision_write.requires_user(),
        "file_write on mobile must require user approval by default"
    );
    Ok(())
}

#[cfg(unix)]
#[test]
fn test_dangling_symlink_escape_rejection() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("dangling_symlink")?;
    let sandbox = FsSandbox::new(temp.path())?;
    let write_tool = FileWriteTool::new(sandbox.clone());
    let read_tool = FileReadTool::new(sandbox);
    let outside_dir = std::env::temp_dir();
    let outside_target = outside_dir.join("flm_outside_dangling_target.txt");
    if outside_target.exists() {
        fs::remove_file(&outside_target)?;
    }

    // Create dangling symlink pointing to non-existent outside file
    let canon_root = temp.path().canonicalize()?;
    let dangling_symlink = canon_root.join("dangling_outside.txt");
    std::os::unix::fs::symlink(&outside_target, &dangling_symlink)?;

    // Attempting to write through dangling symlink pointing outside MUST fail with PermissionDenied
    let write_err = write_tool.execute_sync(&json!({
        "path": "dangling_outside.txt",
        "content": "malicious content"
    }));
    assert!(
        matches!(write_err, Err(ToolError::PermissionDenied { .. })),
        "Expected PermissionDenied for writing to dangling symlink escaping sandbox, got {write_err:?}"
    );
    assert!(
        !outside_target.exists(),
        "Outside target must NOT have been created by writing to dangling symlink"
    );

    // Reading dangling symlink must return NotFound or PermissionDenied
    let read_err = read_tool.execute_sync(&json!({ "path": "dangling_outside.txt" }));
    assert!(
        matches!(
            read_err,
            Err(ToolError::PermissionDenied { .. } | ToolError::NotFound { .. })
        ),
        "Reading dangling outside symlink must be rejected, got {read_err:?}"
    );
    Ok(())
}

#[cfg(unix)]
#[test]
fn test_toctou_does_not_delete_outside_file() -> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("toctou_non_deletion")?;
    let sandbox = FsSandbox::new(temp.path())?;
    let write_tool = FileWriteTool::new(sandbox);
    let outside_dir = std::env::temp_dir();
    let precious_file = outside_dir.join("flm_precious_outside_file.txt");
    fs::write(&precious_file, "critical data that must not be deleted")?;

    let canon_root = temp.path().canonicalize()?;
    let symlink_to_precious = canon_root.join("precious_symlink.txt");
    std::os::unix::fs::symlink(&precious_file, &symlink_to_precious)?;

    // Write attempt must be rejected with PermissionDenied
    let write_err = write_tool.execute_sync(&json!({
        "path": "precious_symlink.txt",
        "content": "overwrite attempt"
    }));
    assert!(
        matches!(write_err, Err(ToolError::PermissionDenied { .. })),
        "Expected PermissionDenied for writing through symlink pointing outside"
    );

    // Crucial safety invariant: The outside precious file MUST NOT have been deleted!
    assert!(
        precious_file.exists(),
        "Precious outside file MUST NOT be deleted by verify_post_write error handling!"
    );
    let content = fs::read_to_string(&precious_file)?;
    assert_eq!(content, "critical data that must not be deleted");

    if precious_file.exists()
        && let Err(err) = fs::remove_file(&precious_file)
    {
        tracing::warn!("failed to cleanup precious file: {err}");
    }
    Ok(())
}

#[test]
fn test_virtual_ferrislm_config_agent_edit_hot_reload_and_diff_generation()
-> Result<(), Box<dyn Error>> {
    let temp = TempSandboxDir::new("virtual_config_hot_reload")?;
    let user_config_path = temp.path().join("agent.toml");

    let mut initial_cfg = flm_config::FlmConfig::default();
    initial_cfg.tools.allow_agent_config_edit = true;

    let loader = flm_config::ConfigLoader::from_layer_paths(flm_config::LayerPaths::user_only(
        user_config_path,
    ))
    .with_env_prefix(None);
    let _saved_path = loader.save_user_config(&initial_cfg)?;
    let engine = flm_config::HotReloadConfigEngine::new(loader)?;

    let sandbox = FsSandbox::new(temp.path())?.with_hot_reload_engine(engine);
    let read_tool = FileReadTool::new(sandbox.clone());
    let write_tool = FileWriteTool::new(sandbox.clone());
    let list_tool = ListDirTool::new(sandbox);

    // 1. Listing root includes virtual .ferrislm directory
    let list_root = list_tool.execute_sync(&json!({ "path": "." }))?;
    let entries = list_root
        .get("entries")
        .and_then(|v| v.as_array())
        .ok_or("missing entries array")?;
    assert!(
        entries
            .iter()
            .any(|e| e.get("name") == Some(&json!(".ferrislm"))),
        "root directory listing should expose virtual .ferrislm dir when enabled"
    );

    // 2. Listing .ferrislm exposes agent.toml and mcp.json
    let list_ferrislm = list_tool.execute_sync(&json!({ "path": ".ferrislm" }))?;
    let ferrislm_entries = list_ferrislm
        .get("entries")
        .and_then(|v| v.as_array())
        .ok_or("missing ferrislm entries")?;
    assert_eq!(ferrislm_entries.len(), 2);

    // 3. Reading .ferrislm/agent.toml returns live config TOML
    let read_agent_cfg = read_tool.execute_sync(&json!({ "path": ".ferrislm/agent.toml" }))?;
    let toml_content = read_agent_cfg
        .get("content")
        .and_then(|v| v.as_str())
        .ok_or("missing content")?;
    assert!(toml_content.contains("allow_agent_config_edit = true"));

    // 4. Writing to .ferrislm/agent.toml is rejected directing to config_set
    let write_agent_res = write_tool.execute_sync(&json!({
        "path": ".ferrislm/agent.toml",
        "content": "[tools]\nallow_agent_config_edit = false\n",
    }));
    match write_agent_res {
        Err(ToolError::PermissionDenied { reason, .. }) => {
            assert!(
                reason.contains("config_set"),
                "error must direct agent to config_set: {reason}"
            );
        }
        other => {
            panic!("expected PermissionDenied for writing .ferrislm/agent.toml, got: {other:?}")
        }
    }

    // 5. Writing to .ferrislm/mcp.json is rejected directing to config_set
    let write_mcp_res = write_tool.execute_sync(&json!({
        "path": ".ferrislm/mcp.json",
        "content": "{}",
    }));
    match write_mcp_res {
        Err(ToolError::PermissionDenied { reason, .. }) => {
            assert!(
                reason.contains("config_set"),
                "error must direct agent to config_set: {reason}"
            );
        }
        other => panic!("expected PermissionDenied for writing .ferrislm/mcp.json, got: {other:?}"),
    }

    // 5b. Reading .ferrislm/* via FileReadTool continues to succeed and preserves prior config
    let preserved_read = read_tool.execute_sync(&json!({ "path": ".ferrislm/agent.toml" }))?;
    assert_eq!(preserved_read.get("content"), read_agent_cfg.get("content"));

    let read_mcp = read_tool.execute_sync(&json!({ "path": ".ferrislm/mcp.json" }))?;
    assert!(read_mcp.get("content").is_some());

    // 6. Normal file writes also include unified_diff, lines_added, and lines_removed
    let write_file1 = write_tool.execute_sync(&json!({
        "path": "hello.rs",
        "content": "fn main() {\n    println!(\"v1\");\n}\n"
    }))?;
    assert_eq!(write_file1.get("lines_added"), Some(&json!(3)));
    assert_eq!(write_file1.get("lines_removed"), Some(&json!(0)));

    let _read_before_write = read_tool.execute_sync(&json!({ "path": "hello.rs" }))?;

    let write_file2 = write_tool.execute_sync(&json!({
        "path": "hello.rs",
        "content": "fn main() {\n    println!(\"v2\");\n}\n",
        "overwrite": true
    }))?;
    let diff2 = write_file2
        .get("unified_diff")
        .and_then(|v| v.as_str())
        .ok_or("missing diff2")?;
    assert!(diff2.contains("-    println!(\"v1\");"));
    assert!(diff2.contains("+    println!(\"v2\");"));

    Ok(())
}
