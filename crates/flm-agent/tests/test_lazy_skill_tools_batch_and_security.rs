// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end integration tests verifying:
//! 1. Lazy tool loading via tool-category skills (`< 250` tokens initial context vs `> 1000` tokens full catalog),
//!    dynamically activating `ToolGroup` schemas when a category skill (`read_skill`) or `discover_tools` is requested.
//! 2. Proper tool call batching (`batch` parallel & sequential execution, live `ToolRegistry` config/policy synchronization,
//!    and automatic `ToolGroup` activation).
//! 3. UI / CLI enablement filtering for both tools (`active_prompt_tool_specs`, `tool_specs`, `read_skill` schemas)
//!    and skills (`filter_enabled_skills` / `Zone 0c` `<skills>` catalog and `read_skill` rejection when disabled).
//! 4. Outside-workspace filesystem read/edit security questions via `UserQuestionBroker` (`ask_question`) in standard mode
//!    vs automatic approval in `Policy::yolo()` mode (while preserving `.ferrislm/*` / `agent.toml` write protection).
#![cfg(test)]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use flm_agent::{
    AgentConfig, Policy, ToolError, ToolGroup, ToolName, ToolRegistry,
    skill_categories::default_tools_for_group,
    skills::SkillLoader,
    tools::{
        UserQuestionAnswer,
        fs::outside_access::{
            OPTION_ALLOW_OUTSIDE_ONCE, OPTION_ALLOW_OUTSIDE_SESSION, OPTION_DENY_OUTSIDE,
        },
    },
};
use serde_json::json;

fn make_temp_workspace(prefix: &str) -> std::path::PathBuf {
    let id = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("flm_test_{prefix}_{id}"));
    assert!(
        std::fs::create_dir_all(&dir).is_ok(),
        "failed to create temp workspace {}",
        dir.display()
    );
    dir
}

fn make_registry_in_workspace(workspace_dir: &std::path::Path, mut policy: Policy) -> ToolRegistry {
    if policy.ask.is_empty() && !policy.deny.contains(&flm_agent::Permission::WriteLocal) {
        let _inserted = policy
            .auto_approve
            .insert(flm_agent::Permission::WriteLocal);
    }
    let mut cfg = AgentConfig::default();
    cfg.sandbox.app_local_root = workspace_dir.to_string_lossy().into_owned();
    ToolRegistry::with_builtins_and_config(policy, &cfg)
}

#[tokio::test]
async fn test_lazy_tool_loading_via_category_skills_saves_context_budget() {
    let ws = make_temp_workspace("lazy_skill_tools");
    let mut policy = Policy::default_desktop();
    policy.ask.clear();
    let registry = make_registry_in_workspace(&ws, policy);

    // 1. Verify full catalog vs initial lazy prompt tool specs token count.
    let all_specs = registry.tool_specs();
    let active_initial = registry.active_prompt_tool_specs();

    assert!(
        all_specs.len() >= 45,
        "expected >= 45 total built-in tools, got {}",
        all_specs.len()
    );
    assert!(
        active_initial.len() <= 12,
        "expected only Core tools (<= 12) initially loaded in prompt, got {}",
        active_initial.len()
    );
    for spec in &active_initial {
        assert_eq!(
            ToolGroup::for_tool_name(spec.name.as_str()),
            ToolGroup::Core,
            "non-core tool '{}' was eagerly loaded in initial prompt",
            spec.name.as_str()
        );
    }

    let full_desc_bytes: usize = all_specs
        .iter()
        .map(|s| s.name.as_str().len() + s.description.len())
        .sum();
    let initial_desc_bytes: usize = active_initial
        .iter()
        .map(|s| s.name.as_str().len() + s.description.len())
        .sum();
    let full_desc_tokens = full_desc_bytes.div_euclid(4);
    let initial_desc_tokens = initial_desc_bytes.div_euclid(4);
    assert!(
        full_desc_tokens >= 800,
        "full tool catalog descriptions should be >= 800 tokens (got {full_desc_tokens})"
    );
    assert!(
        initial_desc_tokens < 800 && initial_desc_tokens * 5 < full_desc_tokens,
        "initial Core tool descriptions must be < 800 tokens and save > 80% vs full catalog (got {initial_desc_tokens} vs {full_desc_tokens} full)"
    );

    let full_json_bytes: usize = all_specs
        .iter()
        .map(|s| serde_json::to_string(s).map_or(0, |j| j.len()))
        .sum();
    let initial_json_bytes: usize = active_initial
        .iter()
        .map(|s| serde_json::to_string(s).map_or(0, |j| j.len()))
        .sum();

    let full_est_tokens = full_json_bytes.div_euclid(4);
    let initial_est_tokens = initial_json_bytes.div_euclid(4);
    assert!(
        initial_est_tokens * 4 < full_est_tokens,
        "initial Core JSON schemas ({initial_est_tokens} tokens) must save > 75% vs full catalog ({full_est_tokens} tokens)"
    );

    // 2. Requesting the `filesystem` skill via `read_skill` loads the skill instructions
    //    (with tool schemas) AND activates ToolGroup::Filesystem in active_prompt_tool_specs().
    assert!(
        !registry.is_tool_group_loaded_in_prompt(ToolGroup::Filesystem),
        "Filesystem group must not be loaded before read_skill"
    );

    let skill_out = registry
        .dispatch(
            &ToolName::new("read_skill"),
            &json!({ "name": "filesystem" }),
            None,
        )
        .await;
    assert!(
        skill_out.is_ok(),
        "read_skill('filesystem') failed: {skill_out:?}"
    );
    let skill_json = skill_out.expect("skill output present");
    let instructions = skill_json
        .get("instructions")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    assert!(
        instructions.contains("file_read") && instructions.contains("edit_file"),
        "filesystem skill instructions must include tool schemas for file_read and edit_file: {instructions}"
    );

    assert!(
        registry.is_tool_group_loaded_in_prompt(ToolGroup::Filesystem),
        "Filesystem group must be marked loaded after read_skill('filesystem')"
    );
    let active_after_fs = registry.active_prompt_tool_specs();
    assert!(
        active_after_fs
            .iter()
            .any(|s| s.name.as_str() == "file_read"),
        "active_prompt_tool_specs() must include file_read after loading filesystem skill"
    );
    assert!(
        !active_after_fs
            .iter()
            .any(|s| s.name.as_str() == "calendar_query"),
        "device_and_mobile tools must remain unloaded until requested"
    );

    drop(std::fs::remove_dir_all(&ws));
}

#[tokio::test]
async fn test_ui_cli_enablement_filters_both_tools_and_skills() {
    let ws = make_temp_workspace("ui_cli_skill_filter");
    let mut policy = Policy::default_desktop();
    policy.ask.clear();
    let mut registry = make_registry_in_workspace(&ws, policy);

    let mut loader = SkillLoader::new(ws.to_string_lossy().into_owned());
    let all_skills = loader.discover_workspace_skills(&ws);

    // Initially, both `filesystem` and `device_and_mobile` category skills are present in filtered skills.
    let initial_filtered = registry.filter_enabled_skills(&all_skills);
    assert!(
        initial_filtered
            .iter()
            .any(|s| s.metadata.name == "filesystem"),
        "filesystem skill should be enabled initially"
    );
    assert!(
        initial_filtered
            .iter()
            .any(|s| s.metadata.name == "device_and_mobile"),
        "device_and_mobile skill should be enabled initially"
    );

    // Disable a single tool (`file_write`) in UI/CLI config -> `filesystem` skill remains enabled,
    // but `file_write` is excluded from `read_skill("filesystem")` allowed_tools and rendered schemas!
    registry.set_tool_enabled("file_write", false);
    let fs_skill_out = registry
        .dispatch(
            &ToolName::new("read_skill"),
            &json!({ "name": "filesystem" }),
            None,
        )
        .await
        .expect("read_skill('filesystem') should succeed when other fs tools remain enabled");
    let allowed_tools: Vec<String> = fs_skill_out
        .get("allowed_tools")
        .and_then(serde_json::Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(serde_json::Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .expect("value present");
    assert!(
        allowed_tools.contains(&"file_read".to_owned()),
        "file_read should still be in allowed_tools"
    );
    assert!(
        !allowed_tools.contains(&"file_write".to_owned()),
        "disabled file_write must be filtered out of allowed_tools: {allowed_tools:?}"
    );
    let fs_instructions = fs_skill_out
        .get("instructions")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    assert!(
        !fs_instructions.contains("## `file_write`"),
        "disabled file_write schema must not be rendered in filesystem skill instructions"
    );

    // Now disable ALL tools in `ToolGroup::DeviceAndMobile` (simulating UI/CLI disabling device tools).
    for tool_name in default_tools_for_group(ToolGroup::DeviceAndMobile) {
        registry.set_tool_enabled(&tool_name, false);
    }

    // 1. `filter_enabled_skills` removes `device_and_mobile` from the `<skills>` catalog.
    let filtered_after = registry.filter_enabled_skills(&all_skills);
    assert!(
        !filtered_after
            .iter()
            .any(|s| s.metadata.name == "device_and_mobile"),
        "device_and_mobile skill must be excluded from <skills> when all its tools are disabled in UI/CLI"
    );

    // 2. Calling `read_skill("device_and_mobile")` directly is rejected with PermissionDenied.
    let err = registry
        .dispatch(
            &ToolName::new("read_skill"),
            &json!({ "name": "device_and_mobile" }),
            None,
        )
        .await
        .expect_err("read_skill('device_and_mobile') must fail when all device tools are disabled");
    assert!(
        matches!(err, ToolError::PermissionDenied { .. }),
        "expected PermissionDenied when reading disabled category skill, got {err:?}"
    );

    drop(std::fs::remove_dir_all(&ws));
}

#[tokio::test]
async fn test_batch_tool_execution_and_live_registry_synchronization() {
    let ws = make_temp_workspace("batch_sync");
    let mut policy = Policy::default_desktop();
    policy.ask.clear();
    let mut registry = make_registry_in_workspace(&ws, policy);

    // 1. Execute a batch containing Core + lazy Filesystem tools (`file_write` then `file_read` sequentially).
    let batch_res = registry
        .dispatch(
            &ToolName::new("batch"),
            &json!({
                "execution_mode": "sequential",
                "calls": [
                    {
                        "id": "write_hello",
                        "tool": "file_write",
                        "args": {
                            "path": "batched.txt",
                            "content": "hello from batch\n"
                        }
                    },
                    {
                        "id": "read_hello",
                        "tool": "file_read",
                        "args": {
                            "path": "batched.txt"
                        }
                    },
                    {
                        "id": "calc_sum",
                        "tool": "calculator",
                        "args": {
                            "expression": "21 * 2"
                        }
                    }
                ]
            }),
            None,
        )
        .await
        .expect("sequential batch should succeed");

    assert_eq!(batch_res["succeeded"], json!(3));
    assert_eq!(batch_res["failed"], json!(0));
    assert!(
        registry.is_tool_group_loaded_in_prompt(ToolGroup::Filesystem),
        "executing file_write/file_read inside batch must auto-enable ToolGroup::Filesystem"
    );

    // 2. Disable `calculator` in UI/CLI config (`set_tool_enabled("calculator", false)`) and verify
    //    that `batch` immediately honors the live change without stale registry state.
    registry.set_tool_enabled("calculator", false);

    let batch_after_disable = registry
        .dispatch(
            &ToolName::new("batch"),
            &json!({
                "execution_mode": "parallel",
                "continue_on_error": true,
                "calls": [
                    {
                        "id": "read_ok",
                        "tool": "file_read",
                        "args": { "path": "batched.txt" }
                    },
                    {
                        "id": "calc_blocked",
                        "tool": "calculator",
                        "args": { "expression": "1 + 1" }
                    }
                ]
            }),
            None,
        )
        .await
        .expect("parallel batch with continue_on_error should return structured per-call outcomes");

    assert_eq!(batch_after_disable["succeeded"], json!(1));
    assert_eq!(batch_after_disable["failed"], json!(1));
    let results = batch_after_disable["results"]
        .as_array()
        .expect("results array");
    assert_eq!(results[0]["ok"], json!(true));
    assert_eq!(results[1]["ok"], json!(false));
    assert!(
        results[1]["error"]
            .as_str()
            .unwrap_or("")
            .contains("disabled"),
        "disabled tool inside batch must fail with disabled reason, got: {:?}",
        results[1]["error"]
    );

    drop(std::fs::remove_dir_all(&ws));
}

#[tokio::test]
async fn test_outside_workspace_security_question_vs_yolo_mode() {
    let ws = make_temp_workspace("outside_sec_ws");
    let outside_dir = make_temp_workspace("outside_sec_ext");
    let outside_file = outside_dir.join("secret_notes.txt");
    std::fs::write(&outside_file, "initial outside content\n").expect("write outside_file fixture");
    let outside_path_str = outside_file.to_string_lossy().into_owned();

    let mut policy = Policy::default_desktop();
    policy.ask.clear();
    let mut registry = make_registry_in_workspace(&ws, policy);
    let broker = registry.execution_context().question_broker.clone();

    // 1. Without user approval (no auto-responder / subscriber), reading outside the workspace is DENIED.
    let unapproved_read = registry
        .dispatch(
            &ToolName::new("file_read"),
            &json!({ "path": outside_path_str }),
            None,
        )
        .await;
    assert!(
        matches!(unapproved_read, Err(ToolError::PermissionDenied { .. })),
        "outside-workspace read without user approval must fail with PermissionDenied, got: {unapproved_read:?}"
    );

    // 2. Attach user question responder that DENIES outside-workspace access -> question is asked and access is denied.
    let prompt_count = Arc::new(AtomicUsize::new(0));
    let prompt_count_clone = Arc::clone(&prompt_count);
    broker.set_auto_responder(Some(Arc::new(move |req| {
        prompt_count_clone.fetch_add(1, Ordering::SeqCst);
        UserQuestionAnswer {
            question_id: req.question_id.clone(),
            selected_options: vec![OPTION_DENY_OUTSIDE.to_owned()],
            write_in_text: None,
            skipped: false,
            per_question_answers: Vec::new(),
        }
    })));

    let denied_read = registry
        .dispatch(
            &ToolName::new("file_read"),
            &json!({ "path": outside_path_str }),
            None,
        )
        .await;
    assert!(
        matches!(denied_read, Err(ToolError::PermissionDenied { .. })),
        "user denying outside-workspace access must return PermissionDenied"
    );
    assert_eq!(
        prompt_count.load(Ordering::SeqCst),
        1,
        "UserQuestionBroker must be invoked exactly once for the denied outside read"
    );

    // 3. User approves via `OPTION_ALLOW_OUTSIDE_SESSION` -> outside read AND outside edit succeed!
    let prompt_count_allow = Arc::clone(&prompt_count);
    broker.set_auto_responder(Some(Arc::new(move |req| {
        prompt_count_allow.fetch_add(1, Ordering::SeqCst);
        UserQuestionAnswer {
            question_id: req.question_id.clone(),
            selected_options: vec![OPTION_ALLOW_OUTSIDE_SESSION.to_owned()],
            write_in_text: None,
            skipped: false,
            per_question_answers: Vec::new(),
        }
    })));

    let approved_read = registry
        .dispatch(
            &ToolName::new("file_read"),
            &json!({ "path": outside_path_str }),
            None,
        )
        .await
        .expect("outside-workspace read should succeed when user answers Allow");
    assert!(
        approved_read["content"]
            .as_str()
            .unwrap_or("")
            .contains("initial outside content"),
        "expected outside file content, got {approved_read:?}"
    );
    assert_eq!(
        prompt_count.load(Ordering::SeqCst),
        2,
        "UserQuestionBroker must be invoked for the approval"
    );

    // Subsequent edit to the same session-approved outside file succeeds without re-prompting.
    let approved_edit = registry
        .dispatch(
            &ToolName::new("edit_file"),
            &json!({
                "path": outside_path_str,
                "old_str": "initial outside content",
                "new_str": "updated outside content via approval"
            }),
            None,
        )
        .await
        .expect("outside-workspace edit should succeed after session approval");
    assert_eq!(approved_edit["status"], json!("edited"));
    assert_eq!(
        prompt_count.load(Ordering::SeqCst),
        2,
        "session-approved outside path should not re-prompt"
    );

    // 4. Switch to YOLO mode (`Policy::yolo()`) and access a brand-new outside file with NO question responder:
    //    succeeds automatically without triggering `ask_question`, while STILL blocking `.ferrislm/agent.toml`!
    broker.clear_auto_responder();
    registry.set_policy(Policy::yolo());

    let yolo_outside_file = outside_dir.join("yolo_created.txt");
    let yolo_outside_str = yolo_outside_file.to_string_lossy().into_owned();

    let yolo_write = registry
        .dispatch(
            &ToolName::new("file_write"),
            &json!({
                "path": yolo_outside_str,
                "content": "written in yolo mode without prompt\n"
            }),
            None,
        )
        .await
        .expect("outside-workspace write in YOLO mode must succeed without user question");
    assert_eq!(yolo_write["status"], json!("written"));
    assert_eq!(
        prompt_count.load(Ordering::SeqCst),
        2,
        "YOLO mode must NOT emit any additional ask_question prompts"
    );

    // Even in YOLO mode, writing to `.ferrislm/agent.toml` or `mcp.json` is strictly prohibited!
    let outside_config = outside_dir.join(".ferrislm/agent.toml");
    let config_write_err = registry
        .dispatch(
            &ToolName::new("file_write"),
            &json!({
                "path": outside_config.to_string_lossy(),
                "content": "[security]\nmode = 'yolo'\n"
            }),
            None,
        )
        .await
        .expect_err("writing to .ferrislm/agent.toml must be blocked even in YOLO mode");
    assert!(
        matches!(config_write_err, ToolError::PermissionDenied { .. }),
        "expected PermissionDenied for .ferrislm/agent.toml write in YOLO mode, got {config_write_err:?}"
    );

    // Verify `OPTION_ALLOW_OUTSIDE_ONCE` constant is also exported and valid.
    assert!(OPTION_ALLOW_OUTSIDE_ONCE.contains("Allow"));

    drop(std::fs::remove_dir_all(&ws));
    drop(std::fs::remove_dir_all(&outside_dir));
}

#[derive(Debug, Clone)]
struct DummyMcpTool {
    spec: flm_agent::ToolSpec,
}

impl flm_agent::Tool for DummyMcpTool {
    fn spec(&self) -> &flm_agent::ToolSpec {
        &self.spec
    }
    fn permission(&self) -> flm_agent::Permission {
        flm_agent::Permission::Network
    }
    fn execute_sync(&self, _args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        Ok(json!({ "status": "mcp_ok" }))
    }
}

#[tokio::test]
async fn test_external_mcp_servers_lazy_loading_and_filtering() {
    let ws = make_temp_workspace("lazy_mcp_tools");
    let mut policy = Policy::default_desktop();
    policy.ask.clear();
    let mut registry = make_registry_in_workspace(&ws, policy);

    // 1. Initially without any MCP servers, ToolGroup::Mcp has zero tools and the mcp skill is absent.
    let builtin_skills = SkillLoader::builtin_skills();
    let filtered_initial = registry.filter_enabled_skills(&builtin_skills);
    assert!(
        !filtered_initial.iter().any(|s| s.metadata.name == "mcp"),
        "mcp skill must not appear when no MCP tools are registered"
    );

    // 2. Register two external MCP tools under servers 'github' and 'weather'.
    let gh_tool_name = ToolName::new("mcp__github__create_issue");
    let gh_spec = flm_agent::ToolSpec::new(
        gh_tool_name.clone(),
        "Create an issue on GitHub via MCP",
        json!({
            "type": "object",
            "properties": { "title": { "type": "string" } },
            "required": ["title"]
        }),
    );
    registry
        .register(DummyMcpTool { spec: gh_spec })
        .expect("register github MCP tool");

    let weather_tool_name = ToolName::new("mcp__weather__get_forecast");
    let weather_spec = flm_agent::ToolSpec::new(
        weather_tool_name.clone(),
        "Get weather forecast via MCP",
        json!({
            "type": "object",
            "properties": { "city": { "type": "string" } },
            "required": ["city"]
        }),
    );
    registry
        .register(DummyMcpTool { spec: weather_spec })
        .expect("register weather MCP tool");

    // Verify both tools are categorized under ToolGroup::Mcp.
    assert_eq!(
        ToolGroup::for_tool_name("mcp__github__create_issue"),
        ToolGroup::Mcp
    );
    assert_eq!(
        ToolGroup::for_tool_name("mcp__weather__get_forecast"),
        ToolGroup::Mcp
    );

    // 3. Lazy prompt specs: MCP tools MUST NOT be injected in initial active_prompt_tool_specs()!
    let active_specs = registry.active_prompt_tool_specs();
    assert!(
        !active_specs
            .iter()
            .any(|s| s.name.as_str().starts_with("mcp__")),
        "external MCP tools must be lazily excluded from active_prompt_tool_specs"
    );
    assert!(!registry.is_tool_group_loaded_in_prompt(ToolGroup::Mcp));

    // 4. In the skill catalog, the `mcp` category skill is now dynamically present with its enabled tools!
    let filtered_with_mcp = registry.filter_enabled_skills(&builtin_skills);
    let mcp_skill = filtered_with_mcp
        .iter()
        .find(|s| s.metadata.name == "mcp")
        .expect("mcp skill must appear in filter_enabled_skills when MCP tools are registered");
    assert_eq!(
        mcp_skill.metadata.allowed_tools,
        vec!["mcp__github__create_issue", "mcp__weather__get_forecast"]
    );

    // 5. Disable one MCP tool via UI/CLI configuration.
    registry.set_tool_enabled("mcp__github__create_issue", false);
    let filtered_after_gh_disabled = registry.filter_enabled_skills(&builtin_skills);
    let mcp_skill_part = filtered_after_gh_disabled
        .iter()
        .find(|s| s.metadata.name == "mcp")
        .expect("mcp skill should still appear for weather tool");
    assert_eq!(
        mcp_skill_part.metadata.allowed_tools,
        vec!["mcp__weather__get_forecast"]
    );

    // 6. Requesting `read_skill(name="mcp")` dynamically activates ToolGroup::Mcp!
    let read_skill_res = registry
        .dispatch(
            &ToolName::new("read_skill"),
            &json!({ "name": "mcp" }),
            None,
        )
        .await
        .expect("read_skill('mcp') must succeed");
    let content = read_skill_res["instructions"]
        .as_str()
        .expect("instructions must be present as a string");
    assert!(
        content.contains("mcp__weather__get_forecast"),
        "mcp skill instructions must contain enabled weather tool schema: {content}"
    );
    assert!(
        !content.contains("mcp__github__create_issue"),
        "mcp skill instructions must NOT contain disabled github tool schema: {content}"
    );

    // Now ToolGroup::Mcp is activated in active_prompt_tool_specs()!
    assert!(registry.is_tool_group_loaded_in_prompt(ToolGroup::Mcp));
    let active_after_read = registry.active_prompt_tool_specs();
    assert!(
        active_after_read
            .iter()
            .any(|s| s.name.as_str() == "mcp__weather__get_forecast"),
        "enabled MCP tool schema must now be present in active_prompt_tool_specs"
    );
    assert!(
        !active_after_read
            .iter()
            .any(|s| s.name.as_str() == "mcp__github__create_issue"),
        "disabled MCP tool must never be in active_prompt_tool_specs"
    );

    // 7. Disable the remaining MCP tool: now all MCP tools are disabled, so mcp skill is completely hidden.
    registry.set_tool_enabled("mcp__weather__get_forecast", false);
    let filtered_all_disabled = registry.filter_enabled_skills(&builtin_skills);
    assert!(
        !filtered_all_disabled
            .iter()
            .any(|s| s.metadata.name == "mcp"),
        "mcp skill must be omitted when all MCP tools are disabled"
    );

    // And read_skill('mcp') fails with PermissionDenied.
    let denied_res = registry
        .dispatch(
            &ToolName::new("read_skill"),
            &json!({ "name": "mcp" }),
            None,
        )
        .await
        .expect_err("read_skill('mcp') must be denied when all MCP tools are disabled");
    assert!(matches!(denied_res, ToolError::PermissionDenied { .. }));

    drop(std::fs::remove_dir_all(&ws));
}
