// verification-level: V5
//! Comprehensive tests for tool definition optimality, schema/description alignment,
//! small-model parameter alias normalization in direct JSON tool calls, signature-guided
//! error diagnostics, and `tools.help(...)` canonical signature & alias resolution.
#![cfg(test)]

use std::path::Path;

use flm_agent::{
    AgentProfile, AssembledAgent, FsSandbox, HostCapabilities, ModelCapabilities, Tool, ToolError,
    ToolName,
    tools::{
        CalculatorTool, EditFileTool, FileReadTool, FileWriteTool, SearchFilesTool, ShellTool,
    },
};
use serde_json::json;

const FORBIDDEN_RUST_JARGON: &[&str] = &[
    "Option<",
    "Vec<",
    "HashMap<",
    "BTreeMap<",
    "MontyObject",
    "serde_json::Value",
    "Result<",
];

const MAX_TOOL_DESCRIPTION_CHARS: usize = 650;

fn assemble_workspace_profile(root: &Path) -> Result<AssembledAgent, Box<dyn std::error::Error>> {
    let mut cfg = flm_config::FlmConfig::default();
    cfg.sandbox.app_local_root = root.to_string_lossy().into_owned();
    let profile = AgentProfile::assemble(
        &cfg,
        HostCapabilities::current(),
        &ModelCapabilities::default(),
    )?;
    Ok(profile)
}

#[test]
fn test_all_registered_tool_definitions_are_optimal_and_explicit() {
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let assembled = assemble_workspace_profile(temp_dir.path()).expect("assemble profile");

    let specs = assembled.registry.specs();
    assert!(
        specs.len() >= 14,
        "expected at least 14 tools registered in workspace default profile, got {}",
        specs.len()
    );

    for spec in &specs {
        let name = spec.name.as_str();
        let desc = spec.description.trim();
        assert!(
            !desc.is_empty(),
            "tool '{name}' must have a non-empty description"
        );
        assert!(
            desc.chars().count() <= MAX_TOOL_DESCRIPTION_CHARS,
            "tool '{name}' description is too verbose ({} chars > {MAX_TOOL_DESCRIPTION_CHARS}): {desc}",
            desc.chars().count()
        );

        for &jargon in FORBIDDEN_RUST_JARGON {
            assert!(
                !desc.contains(jargon),
                "tool '{name}' description leaks internal Rust type jargon '{jargon}': {desc}"
            );
        }

        // Every required schema argument must be named in the tool's description (or its schema property description)
        // so small models see it immediately without guessing.
        if let Some(req_arr) = spec
            .parameters
            .get("required")
            .and_then(serde_json::Value::as_array)
        {
            for req_val in req_arr {
                if let Some(req_name) = req_val.as_str() {
                    let in_desc = desc.contains(req_name);
                    let in_prop_desc = spec
                        .parameters
                        .get("properties")
                        .and_then(|p| p.get(req_name))
                        .and_then(|prop| prop.get("description"))
                        .and_then(serde_json::Value::as_str)
                        .is_some_and(|s| !s.trim().is_empty());
                    assert!(
                        in_desc || in_prop_desc,
                        "tool '{name}' requires argument '{req_name}' in JSON Schema, but '{req_name}' is undocumented: {desc}"
                    );
                }
            }
        }
    }

    // Core tools must explicitly name their required arguments directly in `spec.description`
    for (tool_name, required_in_desc) in [
        ("python", &["code"][..]),
        ("shell", &["command"][..]),
        ("file_read", &["path"][..]),
        ("file_write", &["path", "content"][..]),
        ("edit_file", &["path", "old_str", "new_str"][..]),
        ("search_files", &["query", "pattern"][..]),
        ("find_files", &["path"][..]),
        ("apply_patch", &["patch"][..]),
        ("fs_stat", &["path"][..]),
        ("fs_copy", &["from", "to"][..]),
        ("fs_move", &["from", "to"][..]),
        ("fs_delete", &["path"][..]),
        ("grep", &["pattern"][..]),
        ("glob", &["pattern"][..]),
        ("calculator", &["expression"][..]),
    ] {
        let spec = specs
            .iter()
            .find(|s| s.name.as_str() == tool_name)
            .unwrap_or_else(|| panic!("missing core tool '{tool_name}'"));
        for &arg in required_in_desc {
            assert!(
                spec.description.contains(arg),
                "core tool '{tool_name}' description must explicitly name `{arg}`: {}",
                spec.description
            );
        }
    }

    // Check critical guidance in python, shell, and edit_file descriptions
    let python_spec = specs
        .iter()
        .find(|s| s.name.as_str() == "python")
        .expect("python tool spec");
    for expected_token in [
        "code",
        "json",
        "csv",
        "hashlib",
        "statistics",
        "shutil",
        "requests",
        "tools.<tool_name>(**kwargs)",
        "print(...)",
    ] {
        assert!(
            python_spec.description.contains(expected_token),
            "python tool description missing '{expected_token}': {}",
            python_spec.description
        );
    }

    let shell_spec = specs
        .iter()
        .find(|s| s.name.as_str() == "shell")
        .expect("shell tool spec");
    for expected_token in ["command", "python3", "rg", "jq", "awk", "sed", "sha256sum"] {
        assert!(
            shell_spec.description.contains(expected_token),
            "shell tool description missing '{expected_token}': {}",
            shell_spec.description
        );
    }

    let edit_spec = specs
        .iter()
        .find(|s| s.name.as_str() == "edit_file")
        .expect("edit_file tool spec");
    for expected_token in ["path", "old_str", "new_str", "old_text", "new_text"] {
        assert!(
            edit_spec.description.contains(expected_token),
            "edit_file tool description missing '{expected_token}': {}",
            edit_spec.description
        );
    }
}

#[tokio::test]
async fn test_small_model_direct_json_parameter_aliases_and_signature_errors() {
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let sandbox = FsSandbox::new(temp_dir.path()).expect("init sandbox");

    let write_tool = FileWriteTool::new(sandbox.clone());
    let edit_tool = EditFileTool::new(sandbox.clone());
    let read_tool = FileReadTool::new(sandbox.clone());
    let search_tool = SearchFilesTool::new(sandbox.clone());
    let shell_tool = ShellTool::new(flm_config::FlmConfig::default())
        .with_default_cwd(temp_dir.path().to_path_buf());
    let calc_tool = CalculatorTool::new();

    // 1. `file_write` called with small-model aliases `{"file": ..., "text": ...}`
    let write_args = json!({
        "file": "service.conf",
        "text": "port = 8080\nmode = debug\n"
    });
    write_tool
        .spec()
        .validate_args(&write_args)
        .expect("validate_args should accept `file` and `text` aliases for file_write");
    let write_res = write_tool
        .execute(&write_args)
        .await
        .expect("file_write should execute with `file` and `text` aliases");
    assert_eq!(write_res["status"], "written");

    // 2. `edit_file` called with small-model aliases `{"file": ..., "old_text": ..., "new_text": ...}`
    let edit_args = json!({
        "file": "service.conf",
        "old_text": "mode = debug",
        "new_text": "mode = production"
    });
    edit_tool
        .spec()
        .validate_args(&edit_args)
        .expect("validate_args should accept `file`, `old_text`, `new_text` aliases for edit_file");
    let edit_res = edit_tool
        .execute(&edit_args)
        .await
        .expect("edit_file should execute with `file`, `old_text`, `new_text` aliases");
    assert_eq!(edit_res["status"], "edited");

    // 3. `file_read` called with small-model alias `{"filename": ...}`
    let read_args = json!({
        "filename": "service.conf"
    });
    read_tool
        .spec()
        .validate_args(&read_args)
        .expect("validate_args should accept `filename` alias for file_read");
    let read_res = read_tool
        .execute(&read_args)
        .await
        .expect("file_read should execute with `filename` alias");
    assert_eq!(read_res["content"], "port = 8080\nmode = production\n");

    // 4. `search_files` called with small-model aliases `{"pattern": ..., "dir": ...}`
    let search_args = json!({
        "pattern": "production",
        "dir": "."
    });
    search_tool
        .spec()
        .validate_args(&search_args)
        .expect("validate_args should accept `pattern` and `dir` aliases for search_files");
    let search_res = search_tool
        .execute(&search_args)
        .await
        .expect("search_files should execute with `pattern` and `dir` aliases");
    assert_eq!(search_res["total_matches"], 1);

    let shell_cmd = if cfg!(windows) {
        "echo 42"
    } else {
        "echo $((6 * 7))"
    };
    let shell_args = json!({
        "cmd": shell_cmd
    });
    shell_tool
        .spec()
        .validate_args(&shell_args)
        .expect("validate_args should accept `cmd` alias for shell");
    let shell_res = shell_tool
        .execute(&shell_args)
        .await
        .expect("shell should execute with `cmd` alias");
    assert_eq!(shell_res["stdout"].as_str().map(str::trim), Some("42"));

    // 6. `calculator` called with small-model alias `{"formula": ...}`
    let calc_args = json!({
        "formula": "3 * (4 + 5)"
    });
    calc_tool
        .spec()
        .validate_args(&calc_args)
        .expect("validate_args should accept `formula` alias for calculator");
    let calc_res = calc_tool
        .execute(&calc_args)
        .await
        .expect("calculator should execute with `formula` alias");
    assert_eq!(calc_res["formatted"], "27");

    // 7. When a required argument is genuinely missing, `validate_args` includes the canonical call signature!
    let bad_edit_args = json!({
        "path": "service.conf"
    });
    let err = edit_tool
        .spec()
        .validate_args(&bad_edit_args)
        .expect_err("missing old_str/new_str must fail validation");
    match err {
        ToolError::InvalidArgs { reason, .. } => {
            assert!(
                reason.contains("missing required argument:"),
                "unexpected reason: {reason}"
            );
            assert!(
                reason
                    .contains("expected: edit_file(path: string, old_str: string, new_str: string"),
                "validation error must include canonical signature in priority order so small models self-correct: {reason}"
            );
        }
        other => panic!("expected InvalidArgs, got {other:?}"),
    }
}

#[tokio::test]
async fn test_tools_help_resolves_aliases_and_emits_canonical_signature() {
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let assembled = assemble_workspace_profile(temp_dir.path()).expect("assemble profile");
    let specs: Vec<flm_agent::ToolSpec> = assembled.registry.specs().into_iter().cloned().collect();
    let enabled_set = specs.iter().map(|s| s.name.clone()).collect();
    let catalog =
        flm_agent::ToolCatalogSnapshot::new(specs, enabled_set, HostCapabilities::current(), None);

    // Verify `format_help` resolves small-model tool aliases (`file_edit`, `read_file`, `write_file`, `file_stat`, `file_search`)
    let help_file_edit = catalog.format_help("file_edit");
    assert!(
        help_file_edit.contains("Tool: edit_file"),
        "format_help('file_edit') should resolve to edit_file: {help_file_edit}"
    );
    assert!(
        help_file_edit
            .contains("Signature: tools.edit_file(path: string, old_str: string, new_str: string"),
        "format_help('file_edit') must emit canonical Signature line: {help_file_edit}"
    );

    let help_file_stat = catalog.format_help("file_stat");
    assert!(
        help_file_stat.contains("Tool: fs_stat"),
        "format_help('file_stat') should resolve to fs_stat: {help_file_stat}"
    );
    assert!(
        help_file_stat.contains("Signature: tools.fs_stat(path: string"),
        "format_help('file_stat') must emit canonical Signature line: {help_file_stat}"
    );

    // Also verify calling `tools.help("file_edit")` from inside `PythonTool` returns the canonical signature
    let py_tool = assembled
        .registry
        .get(&ToolName::new("python"))
        .expect("python tool in registry");
    let py_res = py_tool
        .execute(&json!({
            "code": "h = tools.help('file_edit')\nprint(h.splitlines()[0])\nprint(h.splitlines()[2])\n"
        }))
        .await
        .expect("execute python tools.help('file_edit')");
    let stdout = py_res["stdout"].as_str().unwrap_or("");
    assert!(
        stdout.contains("Tool: edit_file"),
        "expected Tool: edit_file in stdout, got: {stdout}"
    );
    assert!(
        stdout
            .contains("Signature: tools.edit_file(path: string, old_str: string, new_str: string"),
        "expected canonical Signature in stdout, got: {stdout}"
    );
}

#[tokio::test]
async fn test_protected_config_and_ledger_across_fs_tools_and_python_stdlib() {
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let ferrislm_dir = temp_dir.path().join(".ferrislm");
    std::fs::create_dir_all(&ferrislm_dir).expect("create .ferrislm dir");
    let agent_toml_path = ferrislm_dir.join("agent.toml");
    let original_toml = "[tools]\npython_enable_vfs = true\n";
    std::fs::write(&agent_toml_path, original_toml).expect("write agent.toml");
    let mcp_json_path = temp_dir.path().join("mcp.json");
    let original_mcp = "{\"mcpServers\":{}}\n";
    std::fs::write(&mcp_json_path, original_mcp).expect("write mcp.json");
    let src_file = temp_dir.path().join("payload.txt");
    std::fs::write(&src_file, "harmless text\n").expect("write payload.txt");

    #[cfg(unix)]
    {
        let symlink_to_config = temp_dir.path().join("sneaky_link.txt");
        std::os::unix::fs::symlink(&agent_toml_path, &symlink_to_config)
            .expect("create symlink to .ferrislm/agent.toml");
    }

    let sandbox = FsSandbox::new(temp_dir.path()).expect("init sandbox");
    let copy_tool = flm_agent::tools::FsCopyTool::new(sandbox.clone());
    let delete_tool = flm_agent::tools::FsDeleteTool::new(sandbox.clone());

    // 1. FsCopyTool must reject overwriting .ferrislm/agent.toml both directly and via symlink
    let direct_copy_err = copy_tool
        .execute(&json!({
            "from_path": "payload.txt",
            "to_path": ".ferrislm/agent.toml",
            "overwrite": true
        }))
        .await
        .expect_err("FsCopyTool must block direct write to .ferrislm/agent.toml");
    assert!(
        matches!(direct_copy_err, ToolError::PermissionDenied { .. }),
        "expected PermissionDenied, got {direct_copy_err:?}"
    );

    #[cfg(unix)]
    {
        let symlink_copy_err = copy_tool
            .execute(&json!({
                "from_path": "payload.txt",
                "to_path": "sneaky_link.txt",
                "overwrite": true
            }))
            .await
            .expect_err("FsCopyTool must block symlink write to .ferrislm/agent.toml");
        assert!(
            matches!(symlink_copy_err, ToolError::PermissionDenied { .. }),
            "expected PermissionDenied on symlink target, got {symlink_copy_err:?}"
        );
    }

    // 2. FsDeleteTool must reject deleting workspace root "."
    let root_delete_err = delete_tool
        .execute(&json!({
            "path": ".",
            "recursive": true,
            "confirm": true
        }))
        .await
        .expect_err("FsDeleteTool must block deleting workspace root '.'");
    assert!(
        matches!(root_delete_err, ToolError::PermissionDenied { .. }),
        "expected PermissionDenied when deleting '.', got {root_delete_err:?}"
    );

    // 3. Python VFS classification must classify stdlib filesystem calls and escalate under network taint
    let copy_args = vec![
        monty_types::MontyObject::string("a.txt"),
        monty_types::MontyObject::string("b.txt"),
    ];
    let untainted_copy = flm_agent::tools::python_vfs::classify_python_vfs_call(
        "__shutil_copy",
        &copy_args,
        &[],
        false,
    )
    .expect("classify __shutil_copy");
    assert_eq!(untainted_copy.permission, flm_agent::Permission::WriteLocal);
    assert_eq!(untainted_copy.trace_name, "vfs.shutil.copy");

    let tainted_copy = flm_agent::tools::python_vfs::classify_python_vfs_call(
        "__shutil_copy",
        &copy_args,
        &[],
        true,
    )
    .expect("classify tainted __shutil_copy");
    assert_eq!(tainted_copy.permission, flm_agent::Permission::Dangerous);

    let rmtree_args = vec![monty_types::MontyObject::string("build_dir")];
    let rmtree_class = flm_agent::tools::python_vfs::classify_python_vfs_call(
        "__shutil_rmtree",
        &rmtree_args,
        &[],
        false,
    )
    .expect("classify __shutil_rmtree");
    assert_eq!(rmtree_class.permission, flm_agent::Permission::Dangerous);
    assert_eq!(rmtree_class.trace_name, "vfs.shutil.rmtree");

    // 4. Python stdlib shutil.copy, os.rename, shutil.rmtree, os.remove must block protected config
    // and record permitted mutations in FileAccessLedger
    let py_tool = flm_agent::tools::PythonTool::new()
        .with_sandbox(sandbox.clone())
        .with_policy(flm_agent::Policy::yolo());

    let py_res = py_tool
        .execute(&json!({
            "code": concat!(
                "import os, shutil\n",
                "blocked = 0\n",
                "for fn in [\n",
                "    lambda: shutil.copy('payload.txt', '.ferrislm/agent.toml'),\n",
                "    lambda: shutil.copy('payload.txt', 'mcp.json'),\n",
                "    lambda: os.rename('payload.txt', '.ferrislm/agent.toml'),\n",
                "    lambda: os.rename('payload.txt', 'mcp.json'),\n",
                "    lambda: shutil.rmtree('.ferrislm'),\n",
                "    lambda: shutil.rmtree('.'),\n",
                "    lambda: os.remove('.ferrislm/agent.toml'),\n",
                "    lambda: os.remove('mcp.json'),\n",
                "    lambda: os.mkdir('.ferrislm/sub'),\n",
                "]:\n",
                "    try:\n",
                "        fn()\n",
                "    except PermissionError:\n",
                "        blocked += 1\n",
                "shutil.copy('payload.txt', 'copied.txt')\n",
                "os.rename('copied.txt', 'moved.txt')\n",
                "os.remove('moved.txt')\n",
                "print('blocked=' + str(blocked))\n"
            )
        }))
        .await
        .expect("run python protected config & ledger test");
    assert_eq!(
        py_res["stdout"].as_str().map(str::trim),
        Some("blocked=9"),
        "all 9 protected-config mutation attempts from Python stdlib must raise PermissionError"
    );
    assert_eq!(
        std::fs::read_to_string(&agent_toml_path).expect("read agent.toml"),
        original_toml
    );
    assert_eq!(
        std::fs::read_to_string(&mcp_json_path).expect("read mcp.json"),
        original_mcp
    );

    // Verify FileAccessLedger recorded the copy, move, and delete performed by Python stdlib
    let events = sandbox.ledger().entries();
    assert!(
        events.iter().any(|e| e.path == "copied.txt"
            && matches!(
                &e.operation,
                flm_agent::tools::fs::ledger::FileLedgerOperation::Write {
                    kind: flm_agent::tools::fs::ledger::FileWriteKind::Create,
                    ..
                }
            )),
        "FileAccessLedger must record shutil.copy('payload.txt', 'copied.txt'): {events:?}"
    );
    assert!(
        events.iter().any(|e| e.path == "moved.txt"
            && matches!(
                &e.operation,
                flm_agent::tools::fs::ledger::FileLedgerOperation::Write {
                    kind: flm_agent::tools::fs::ledger::FileWriteKind::Move { from_path },
                    ..
                } if from_path == "copied.txt"
            )),
        "FileAccessLedger must record os.rename('copied.txt', 'moved.txt'): {events:?}"
    );
    assert!(
        events.iter().any(|e| e.path == "moved.txt"
            && matches!(
                &e.operation,
                flm_agent::tools::fs::ledger::FileLedgerOperation::Write {
                    kind: flm_agent::tools::fs::ledger::FileWriteKind::Delete,
                    ..
                }
            )),
        "FileAccessLedger must record os.remove('moved.txt'): {events:?}"
    );
}
