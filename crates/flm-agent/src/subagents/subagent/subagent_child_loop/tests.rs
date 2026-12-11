//! Unit tests for child subagent Zone-0 compaction and monotone policy inheritance.

use super::{
    LOCAL_CHILD_CORE_TOOLS, ReportToParentTool, SubagentSupervisor, TOOL_NAME_REPORT_TO_PARENT,
    local_child_zone0, local_child_zone0_for_task, plain_final_answer,
};

#[derive(Debug)]
struct StubBackend(crate::backend::BackendCaps);

impl crate::backend::InferenceBackend for StubBackend {
    fn caps(&self) -> &crate::backend::BackendCaps {
        &self.0
    }

    fn generate(
        &self,
        _req: crate::backend::GenerateRequest,
    ) -> crate::backend::GenerateFuture<'_> {
        Box::pin(async { Err("unused".to_owned()) })
    }
}

#[test]
fn local_child_zone0_keeps_only_core_tools_and_a_compact_prompt() {
    let registry = crate::registry::ToolRegistry::with_builtins_and_config(
        crate::policy::Policy::default_mobile(),
        &crate::config::AgentConfig::default(),
    );
    let mut all = registry.build_sorted_specs().to_vec();
    all.sort_by(|a, b| a.name.cmp(&b.name));
    let all_schema_bytes: usize = all.iter().map(|s| s.parameters.to_string().len()).sum();

    let (prompt, tools) = local_child_zone0(all.clone());
    assert!(
        !tools.is_empty(),
        "the child must keep its file and shell tools"
    );
    assert!(
        tools
            .iter()
            .all(|s| LOCAL_CHILD_CORE_TOOLS.contains(&s.name.as_str())),
        "only core tools may reach an on-device child"
    );
    assert!(
        tools.windows(2).all(|w| w[0].name <= w[1].name),
        "tools stay sorted for a stable KV prefix"
    );
    let local_schema_bytes: usize = tools.iter().map(|s| s.parameters.to_string().len()).sum();
    assert!(
        local_schema_bytes * 3 < all_schema_bytes,
        "core tools ({local_schema_bytes} B) must be a small share of all built-ins \
         ({all_schema_bytes} B, {} tools)",
        all.len()
    );
    let full_prompt = crate::prompts::render_agent_prompt(
        &registry,
        None,
        crate::capabilities::ToolCallingStyle::Native,
    )
    .full_rendered;
    assert!(
        prompt.len() * 2 < full_prompt.len(),
        "compact child prompt ({} B) must be far smaller than the full agent prompt ({} B)",
        prompt.len(),
        full_prompt.len()
    );
    for spec in &tools {
        assert!(
            prompt.contains(spec.name.as_str()),
            "directory lists {}",
            spec.name
        );
    }
}

#[test]
fn plain_final_answer_takes_last_visible_assistant_text() {
    use crate::message::{ContentPart, Message, Role};
    let msgs = vec![
        Message::new(Role::System, "sys".to_owned()),
        Message::new(
            Role::User,
            "Reply with the exact code word sub-ok-73 only.".to_owned(),
        ),
        Message {
            content: vec![
                ContentPart::Reasoning("The user wants the code word.".to_owned()),
                ContentPart::Text("<think>just say it</think>sub-ok-73".to_owned()),
            ],
            ..Message::new(Role::Assistant, String::new())
        },
    ];
    assert_eq!(plain_final_answer(&msgs).as_deref(), Some("sub-ok-73"));
    let empty = vec![Message::new(
        Role::Assistant,
        "  <think>only thinking</think> ".to_owned(),
    )];
    assert_eq!(plain_final_answer(&empty), None);
    assert_eq!(
        plain_final_answer(&msgs[..2]),
        None,
        "no assistant message, no answer"
    );
}

#[test]
fn local_child_zone0_for_task_omits_workspace_tools_for_pure_reply_tasks() {
    let mut registry = crate::registry::ToolRegistry::with_builtins_and_config(
        crate::policy::Policy::default_mobile(),
        &crate::config::AgentConfig::default(),
    );
    let sup = SubagentSupervisor::new();
    registry
        .register_or_replace_llm_tool_nosync(ReportToParentTool::new("sub_1", sup))
        .expect("register report_to_parent");
    registry.update_tool_enabled_nosync(TOOL_NAME_REPORT_TO_PARENT, true);
    registry.sync_catalog();
    let mut all = registry.build_sorted_specs().to_vec();
    all.sort_by(|a, b| a.name.cmp(&b.name));

    let (_reply_prompt, reply_tools) = local_child_zone0_for_task(
        all.clone(),
        "Reply with the exact code word sub-ok-73 only.",
    );
    assert_eq!(
        reply_tools
            .iter()
            .map(|s| s.name.as_str())
            .collect::<Vec<_>>(),
        vec![crate::tools::TOOL_NAME_PYTHON, TOOL_NAME_REPORT_TO_PARENT]
    );

    let (_ws_prompt, ws_tools) =
        local_child_zone0_for_task(all, "Search notes.txt with grep and summarize matches.");
    assert!(ws_tools.iter().any(|s| s.name.as_str() == "grep"));
    assert!(ws_tools.iter().any(|s| s.name.as_str() == "read_file"));
    assert!(
        LOCAL_CHILD_CORE_TOOLS.contains(&crate::tools::TOOL_NAME_PYTHON),
        "LOCAL_CHILD_CORE_TOOLS must include embedded python"
    );
}

#[test]
fn child_loop_respects_parent_read_local_ask_and_deny_policy() {
    let mut ask_policy = crate::policy::Policy::default_desktop();
    assert!(
        ask_policy
            .auto_approve
            .remove(&crate::permission::Permission::ReadLocal)
    );
    assert!(
        ask_policy
            .ask
            .insert(crate::permission::Permission::ReadLocal)
    );
    let sup = SubagentSupervisor::new();
    let backend = StubBackend(crate::backend::BackendCaps {
        supports_reasoning: false,
        supports_tools: true,
        max_context_length: crate::types::TokenCount::new(8_192),
        execution_path: crate::backend::ExecutionPath::CpuReference,
    });
    let (child_loop, _sys) =
        sup.build_child_subagent_loop(("parent", "sub_ask"), 4, Some(ask_policy), None, &backend);
    assert_eq!(
        child_loop.registry().effective_policy().decide(
            &crate::types::ToolName::new(crate::names::TOOL_NAME_READ_FILE),
            crate::permission::Permission::ReadLocal,
            None,
        ),
        flm_config::Decision::AskUser,
        "subagent must not auto-approve ReadLocal when parent policy requires approval"
    );

    let mut deny_policy = crate::policy::Policy::default_desktop();
    assert!(
        deny_policy
            .auto_approve
            .remove(&crate::permission::Permission::ReadLocal)
    );
    assert!(
        deny_policy
            .deny
            .insert(crate::permission::Permission::ReadLocal)
    );
    let (deny_loop, _deny_sys) =
        sup.build_child_subagent_loop(("parent", "sub_deny"), 4, Some(deny_policy), None, &backend);
    assert_eq!(
        deny_loop.registry().effective_policy().decide(
            &crate::types::ToolName::new(crate::names::TOOL_NAME_READ_FILE),
            crate::permission::Permission::ReadLocal,
            None,
        ),
        flm_config::Decision::Deny,
        "subagent must honor parent ReadLocal deny policy"
    );
}
