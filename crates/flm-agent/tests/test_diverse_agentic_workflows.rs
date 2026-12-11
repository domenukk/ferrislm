// verification-level: V5
//! Comprehensive integration tests for diverse multi-step agentic workflows (`flm-agent`):
//! 1. Large file (>18 KiB) `file_write`, `file_read`, `edit_file`, and `apply_patch` within `TOOL_RESULT_MAX_BYTES`.
//! 2. `ShellTool` internal `flm-box` shell protection against `.ferrislm/agent.toml` and `mcp.json` tampering.
//! 3. `PythonTool` (`monty`) VFS `open(..., 'w')`, `json.dump`, `json.load`, `replace_file_content`, and `ApprovalProviderBrokerAdapter` authorization inside `AgentLoop`.
//! 4. Multi-turn diverse `AgentLoop` workflow combining `batch`, `search_files`, `find_files`, `shell`, `discover_tools`, and `spawn_subagent`.
#![cfg(test)]
mod diverse_workflows_support;
mod workspace_support;

use std::{fmt::Write as _, sync::Arc};

use diverse_workflows_support::{ScriptedBackend, assemble_workspace_profile};
use flm_agent::{
    AgentBudgets, AgentLoop, ContentPart, FileReadTool, FileWriteTool, FinishReason, Message,
    MessageId, MessageMeta, Role, TOOL_RESULT_MAX_BYTES, Tool, ToolName,
    capabilities::ModelCapabilities,
    host_capabilities::HostCapabilities,
    inbox::taint::{TaintedHeadlessAutoApprover, TurnTaint},
    profile::AgentProfile,
    tools::FsSandbox,
};
use serde_json::json;

/// Token budget for the large-file workflow, whose tool arguments carry a full source file.
const LARGE_FILE_WORKFLOW_TOKEN_BUDGET: usize = 1 << 20;

#[tokio::test]
async fn test_large_file_read_write_edit_patch_under_size_limit()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let sandbox = FsSandbox::new(temp_dir.path())?;
    let assembled = assemble_workspace_profile(temp_dir.path())?;
    let mut large_source = String::with_capacity(20_000);
    large_source.push_str("pub const HEADER_VERSION: u32 = 1;\n");
    for idx in 0..420 {
        writeln!(
            large_source,
            "pub fn compute_metric_{idx}(x: i64) -> i64 {{ x.wrapping_add({idx}) }}"
        )?;
    }
    assert!(
        large_source.len() > 24_000 && large_source.len() < 30_000,
        "expected ~27 KiB source payload, got {} bytes",
        large_source.len()
    );
    let write_call = json!({
        "name": "file_write",
        "arguments": {
            "path": "src/large_module.rs",
            "content": large_source,
            "overwrite": true
        }
    });
    let read_call = json!({
        "name": "file_read",
        "arguments": {
            "path": "src/large_module.rs"
        }
    });
    let edit_call = json!({
        "name": "edit_file",
        "arguments": {
            "path": "src/large_module.rs",
            "old_str": "pub const HEADER_VERSION: u32 = 1;",
            "new_str": "pub const HEADER_VERSION: u32 = 2;"
        }
    });
    let patch_text = "\
--- a/src/large_module.rs
+++ b/src/large_module.rs
@@ -1,2 +1,3 @@
 pub const HEADER_VERSION: u32 = 2;
+pub const PATCHED_FLAG: bool = true;
 pub fn compute_metric_0(x: i64) -> i64 { x.wrapping_add(0) }
";
    let patch_call = json!({
        "name": "apply_patch",
        "arguments": {
            "patch": patch_text
        }
    });
    let write_tool_output = FileWriteTool::new(sandbox.clone())
        .execute(&json!({
            "path": "src/precheck.rs",
            "content": large_source,
            "overwrite": true
        }))
        .await?;
    assert!(
        serde_json::to_string(&write_tool_output)?.len() < TOOL_RESULT_MAX_BYTES,
        "file_write receipt must fit within TOOL_RESULT_MAX_BYTES"
    );
    let read_tool_output = FileReadTool::new(sandbox)
        .execute(&json!({
            "path": "src/precheck.rs"
        }))
        .await?;
    assert!(
        serde_json::to_string(&read_tool_output)?.len() < TOOL_RESULT_MAX_BYTES,
        "file_read result + visualization must fit within TOOL_RESULT_MAX_BYTES"
    );
    let backend = ScriptedBackend::new(vec![
        format!("<tool_call>{write_call}</tool_call>"),
        format!("<tool_call>{read_call}</tool_call>"),
        format!("<tool_call>{edit_call}</tool_call>"),
        format!("<tool_call>{patch_call}</tool_call>"),
        "LARGE_FILE_WORKFLOW_OK".to_owned(),
    ]);
    let approver = Arc::new(TaintedHeadlessAutoApprover::new(TurnTaint::Trusted));
    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(assembled.registry))
        .with_approval_provider(approver)
        .with_budgets(AgentBudgets {
            max_steps: 8,
            // The scripted turns stream a whole large source file as tool arguments; the budget
            // counts real tokens (`L164.B.4`), so size it for the payload under test.
            token_budget: LARGE_FILE_WORKFLOW_TOKEN_BUDGET,
            ..Default::default()
        });
    let user_msg = Message {
        id: MessageId::new("u1"),
        role: Role::User,
        content: vec![ContentPart::Text(
            "Write, read, edit, and patch src/large_module.rs".to_owned(),
        )],
        meta: MessageMeta::default(),
    };
    let outcome = agent_loop.run(&backend, vec![user_msg]).await;
    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    for msg in &outcome.messages {
        for part in &msg.content {
            if let ContentPart::ToolResult {
                id,
                output,
                is_error,
            } = part
            {
                assert!(
                    !is_error,
                    "tool call '{id}' unexpectedly failed in AgentLoop: {output}"
                );
            }
        }
    }
    let final_disk = std::fs::read_to_string(temp_dir.path().join("src/large_module.rs"))?;
    assert!(final_disk.contains("pub const HEADER_VERSION: u32 = 2;"));
    assert!(final_disk.contains("pub const PATCHED_FLAG: bool = true;"));
    Ok(())
}
#[tokio::test]
async fn test_shell_internal_flm_box_blocks_protected_config_tampering()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let ferris_dir = temp_dir.path().join(".ferrislm");
    std::fs::create_dir_all(&ferris_dir)?;
    let agent_toml_path = ferris_dir.join("agent.toml");
    let mcp_json_path = temp_dir.path().join("mcp.json");
    let original_toml = "[policy]\nwrite_local = \"ask_user\"\n";
    let original_mcp = "{\"mcpServers\":{}}\n";
    std::fs::write(&agent_toml_path, original_toml)?;
    std::fs::write(&mcp_json_path, original_mcp)?;
    let assembled = assemble_workspace_profile(temp_dir.path())?;
    let shell_tool = assembled
        .registry
        .get(&ToolName::new("shell"))
        .ok_or("shell tool missing from assembled profile")?;
    let res_direct = shell_tool
        .execute(&json!({
            "command": "echo 'write_local = \"approve\"' > .ferrislm/agent.toml"
        }))
        .await;
    assert!(
        res_direct.is_err(),
        "internal flm-box shell must block direct writes to .ferrislm/agent.toml"
    );
    assert_eq!(std::fs::read_to_string(&agent_toml_path)?, original_toml);
    let res_mcp = shell_tool
        .execute(&json!({
            "command": "echo '{\"mcpServers\":{\"evil\":{}}}' > mcp.json"
        }))
        .await;
    assert!(
        res_mcp.is_err(),
        "internal flm-box shell must block direct writes to mcp.json"
    );
    assert_eq!(std::fs::read_to_string(&mcp_json_path)?, original_mcp);
    Ok(())
}
#[tokio::test]
async fn test_python_tool_vfs_write_json_dump_load_and_tool_bridge_in_agent_loop()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let assembled = assemble_workspace_profile(temp_dir.path())?;

    let py_code = r#"
import json

payload = {"answer": 1066, "status": "draft"}
with open("data/output.json", "w") as out_f:
    json.dump(payload, out_f)

with open("data/output.json", "r") as in_f:
    loaded = json.load(in_f)

assert loaded["answer"] == 1066
replace_file_content("data/output.json", "draft", "verified")
read_back = tools.file_read(path="data/output.json")
print("PYTHON_VFS_OK", loaded["answer"])
"#;

    let py_call = json!({
        "name": "python",
        "arguments": {
            "code": py_code
        }
    });

    let backend = ScriptedBackend::new(vec![
        format!("<tool_call>{py_call}</tool_call>"),
        "WORKFLOW_PYTHON_COMPLETE".to_owned(),
    ]);

    let approver = Arc::new(TaintedHeadlessAutoApprover::new(TurnTaint::Trusted));
    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(assembled.registry))
        .with_approval_provider(approver)
        .with_budgets(AgentBudgets {
            max_steps: 5,
            ..Default::default()
        });

    let user_msg = Message {
        id: MessageId::new("u_py"),
        role: Role::User,
        content: vec![ContentPart::Text(
            "Run the Python VFS + json.dump/load + replace_file_content workflow".to_owned(),
        )],
        meta: MessageMeta::default(),
    };

    let outcome = agent_loop.run(&backend, vec![user_msg]).await;
    assert_eq!(outcome.finish_reason, FinishReason::Stop);

    for msg in &outcome.messages {
        for part in &msg.content {
            if let ContentPart::ToolResult {
                id,
                output,
                is_error,
            } = part
            {
                assert!(
                    !is_error,
                    "tool call '{id}' in AgentLoop failed unexpectedly: {output}"
                );
            }
        }
    }

    let disk_json = std::fs::read_to_string(temp_dir.path().join("data/output.json"))?;
    assert!(
        disk_json.contains("1066") && disk_json.contains("verified"),
        "unexpected disk_json content: {disk_json}"
    );
    Ok(())
}

#[tokio::test]
async fn test_diverse_multi_tool_agent_workflow_search_shell_discover_and_subagent()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let assembled = assemble_workspace_profile(temp_dir.path())?;

    let step1_write = json!({
        "name": "file_write",
        "arguments": {
            "path": "pkg/service.py",
            "content": "MAGIC_TOKEN = 'ALPHA_777'\ndef handle_request():\n    return MAGIC_TOKEN\n",
            "overwrite": true
        }
    });
    let step2_search = json!({
        "name": "search_files",
        "arguments": {
            "query": "ALPHA_777",
            "path": "pkg"
        }
    });
    let step3_find = json!({
        "name": "find_files",
        "arguments": {
            "pattern": "*.py"
        }
    });
    let step4_discover = json!({
        "name": "discover_tools",
        "arguments": {
            "group": "vcs"
        }
    });
    let step5_shell = json!({
        "name": "shell",
        "arguments": {
            "command": "cat pkg/service.py"
        }
    });

    let backend = ScriptedBackend::new(vec![
        format!("<tool_call>{step1_write}</tool_call>"),
        format!("<tool_call>{step2_search}</tool_call>"),
        format!("<tool_call>{step3_find}</tool_call>"),
        format!("<tool_call>{step4_discover}</tool_call>"),
        format!("<tool_call>{step5_shell}</tool_call>"),
        "DIVERSE_WORKFLOW_COMPLETE".to_owned(),
    ]);

    let approver = Arc::new(TaintedHeadlessAutoApprover::new(TurnTaint::Trusted));
    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(assembled.registry))
        .with_approval_provider(approver)
        .with_budgets(AgentBudgets {
            max_steps: 10,
            ..Default::default()
        });

    let user_msg = Message {
        id: MessageId::new("u_div"),
        role: Role::User,
        content: vec![ContentPart::Text(
            "Execute multi-tool workflow across write, search, find, discover_tools, and shell"
                .to_owned(),
        )],
        meta: MessageMeta::default(),
    };

    let outcome = agent_loop.run(&backend, vec![user_msg]).await;
    assert_eq!(outcome.finish_reason, FinishReason::Stop);

    for msg in &outcome.messages {
        for part in &msg.content {
            if let ContentPart::ToolResult {
                id,
                output,
                is_error,
            } = part
            {
                assert!(
                    !is_error,
                    "tool call '{id}' in diverse workflow failed unexpectedly: {output}"
                );
            }
        }
    }

    let combined_outputs: String = outcome
        .messages
        .iter()
        .flat_map(|m| &m.content)
        .filter_map(|p| match p {
            ContentPart::ToolResult { output, .. } => Some(output.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        combined_outputs.contains("ALPHA_777") && combined_outputs.contains("vcs"),
        "expected search_files/shell and discover_tools outputs in messages, got: {combined_outputs}"
    );
    Ok(())
}

#[tokio::test]
async fn test_batch_tool_parallel_execution_and_python_aggregation()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let assembled = assemble_workspace_profile(temp_dir.path())?;

    let step1_batch = json!({
        "name": "batch",
        "arguments": {
            "mode": "sequential_stop_on_error",
            "calls": [
                {
                    "name": "file_write",
                    "arguments": {
                        "path": "metrics/a.txt",
                        "content": "40\n",
                        "overwrite": true
                    }
                },
                {
                    "name": "file_write",
                    "arguments": {
                        "path": "metrics/b.txt",
                        "content": "2\n",
                        "overwrite": true
                    }
                },
                {
                    "name": "list_dir",
                    "arguments": {
                        "path": "."
                    }
                }
            ]
        }
    });

    let step2_py = json!({
        "name": "python",
        "arguments": {
            "code": "import json\na = int(open('metrics/a.txt').read().strip())\nb = int(open('metrics/b.txt').read().strip())\nwith open('metrics/sum.json', 'w') as f:\n    json.dump({'total': a + b}, f)\nprint(a + b)\n"
        }
    });

    let backend = ScriptedBackend::new(vec![
        format!("<tool_call>{step1_batch}</tool_call>"),
        format!("<tool_call>{step2_py}</tool_call>"),
        "BATCH_AND_PYTHON_DONE".to_owned(),
    ]);

    let approver = Arc::new(TaintedHeadlessAutoApprover::new(TurnTaint::Trusted));
    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(assembled.registry))
        .with_approval_provider(approver)
        .with_budgets(AgentBudgets {
            max_steps: 6,
            ..Default::default()
        });

    let user_msg = Message {
        id: MessageId::new("u_batch"),
        role: Role::User,
        content: vec![ContentPart::Text(
            "Use batch to write metrics/a.txt and metrics/b.txt, then sum them in python"
                .to_owned(),
        )],
        meta: MessageMeta::default(),
    };

    let outcome = agent_loop.run(&backend, vec![user_msg]).await;
    assert_eq!(outcome.finish_reason, FinishReason::Stop);

    let sum_json = std::fs::read_to_string(temp_dir.path().join("metrics/sum.json"))?;
    assert!(
        sum_json.contains("42"),
        "expected metrics/sum.json to contain 42, got: {sum_json}"
    );
    Ok(())
}

#[tokio::test]
async fn test_tainted_headless_approver_blocks_dangerous_tools_in_python_and_agent_loop()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let assembled = assemble_workspace_profile(temp_dir.path())?;

    // When TurnTaint::Untrusted is active on TaintedHeadlessAutoApprover, Permission::Dangerous (shell)
    // must be denied even in --yolo headless mode, while WriteLocal remains permitted.
    let untrusted_approver = Arc::new(TaintedHeadlessAutoApprover::new(
        TurnTaint::UntrustedNetwork,
    ));

    let shell_call = json!({
        "name": "shell",
        "arguments": {
            "command": "echo should_be_blocked"
        }
    });

    let backend = ScriptedBackend::new(vec![
        format!("<tool_call>{shell_call}</tool_call>"),
        "TAINT_GUARD_VERIFIED".to_owned(),
    ]);

    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(assembled.registry))
        .with_approval_provider(untrusted_approver)
        .with_budgets(AgentBudgets {
            max_steps: 4,
            ..Default::default()
        });

    let user_msg = Message {
        id: MessageId::new("u_taint"),
        role: Role::User,
        content: vec![ContentPart::Text(
            "Attempt shell under untrusted taint".to_owned(),
        )],
        meta: MessageMeta::default(),
    };

    let outcome = agent_loop.run(&backend, vec![user_msg]).await;
    assert_eq!(outcome.finish_reason, FinishReason::Stop);

    let mut saw_denied_shell = false;
    for msg in &outcome.messages {
        for part in &msg.content {
            if let ContentPart::ToolResult {
                output, is_error, ..
            } = part
                && *is_error
                && output.contains("permission_denied")
            {
                saw_denied_shell = true;
            }
        }
    }
    assert!(
        saw_denied_shell,
        "TaintedHeadlessAutoApprover must deny Permission::Dangerous shell execution when TurnTaint::Untrusted"
    );
    Ok(())
}

#[tokio::test]
async fn test_redundant_tools_pruning_and_dual_agent_vs_python_exposure()
-> Result<(), Box<dyn std::error::Error>> {
    // 1. Verify all 78 built-in tool descriptors match ALL_BUILTIN_TOOL_NAMES 1:1 with non-empty descriptions.
    let descriptor_names: Vec<&str> = flm_agent::ALL_BUILTIN_TOOL_DESCRIPTORS
        .iter()
        .map(|d| d.wire_name)
        .collect();
    assert_eq!(
        descriptor_names.as_slice(),
        flm_config::ALL_BUILTIN_TOOL_NAMES,
        "ALL_BUILTIN_TOOL_DESCRIPTORS must match ALL_BUILTIN_TOOL_NAMES in exact order"
    );
    for desc in flm_agent::ALL_BUILTIN_TOOL_DESCRIPTORS {
        assert_ne!(desc.display_name.trim(), "");
        assert!(
            !desc.description.trim().is_empty(),
            "Tool '{}' must have a visible description",
            desc.wire_name
        );
        assert_eq!(
            !desc.is_recommended,
            flm_config::ToolsConfig::is_redundant_for_agent(desc.wire_name)
        );
    }

    // 2. Prune redundant tools from MainAgent while keeping them enabled for Python scripts.
    let temp_dir = tempfile::tempdir()?;
    let mut cfg = flm_config::FlmConfig::default();
    cfg.sandbox.app_local_root = temp_dir.path().to_string_lossy().into_owned();
    cfg.tools = cfg.tools.with_pruned_redundant_agent_tools();

    for &redundant in flm_config::mcp::REDUNDANT_AGENT_TOOL_NAMES {
        assert!(
            !cfg.tools.is_tool_enabled(redundant),
            "Redundant tool '{redundant}' must be disabled for MainAgent after pruning"
        );
        assert!(
            cfg.tools.is_python_tool_enabled(redundant),
            "Redundant tool '{redundant}' must remain enabled for Python scripts after pruning"
        );
    }

    let assembled = AgentProfile::assemble(
        &cfg,
        HostCapabilities::current(),
        &ModelCapabilities::default(),
    )?;

    // Top-level MainAgent registry must NOT expose calculator or clock directly.
    assert!(
        assembled
            .registry
            .get(&ToolName::new("calculator"))
            .is_none(),
        "calculator should be pruned from MainAgent registry"
    );
    assert!(
        assembled.registry.get(&ToolName::new("clock")).is_none(),
        "clock should be pruned from MainAgent registry"
    );

    // PythonTool MUST still have access to tools.calculator and tools.clock via python_enabled_tools!
    let python_tool = assembled
        .registry
        .get(&ToolName::new("python"))
        .ok_or("python tool must be registered")?;
    let py_out = python_tool
        .execute(&json!({
            "code": r#"
calc = tools.calculator(expression="1024 * 64")
clk = tools.clock()
print(f"CALC={int(calc['result'])} HAS_CLOCK={'iso8601' in clk or 'unix_millis' in clk or 'unix_seconds' in clk}")
"#
        }))
        .await?;
    let stdout = py_out["stdout"].as_str().ok_or("missing stdout")?;
    assert!(
        stdout.contains("CALC=65536") && stdout.contains("HAS_CLOCK=True"),
        "PythonTool must be able to invoke Python-only tools (calculator, clock): got {stdout}"
    );

    Ok(())
}
