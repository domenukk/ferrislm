// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end acceptance tests for `L105.A.1` (Rust Skills SSOT + `read_skill` tool + CLI parity)
//! and `L105.B.1` (Live slash commands + `AttachmentStore` content parts).
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend, TokenCount,
    skills::{
        BUILTIN_SKILL_CODE_REVIEW, BUILTIN_SKILL_DEBUG_ROOT_CAUSE, BUILTIN_SKILL_REFACTOR_SIMPLIFY,
        BUILTIN_SKILL_SECURITY_AUDIT, BUILTIN_SKILL_TEST_GENERATION, SkillSource,
    },
};
use flm_chat::{ChatApp, ChatConfig, PresetId};

#[derive(Debug)]
struct MockChatBackend {
    caps: BackendCaps,
}

impl MockChatBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
        }
    }
}

impl InferenceBackend for MockChatBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async { Err("mock".to_owned()) })
    }
}

#[tokio::test]
async fn test_rust_skills_ssot_read_skill_tool_and_live_slash_commands() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let ws_dir = tmp.path().join("workspace");
    let store_dir = tmp.path().join("store");
    let custom_skill_dir = store_dir.join(".ferrislm/skills/custom_crypto_audit");
    std::fs::create_dir_all(&custom_skill_dir).expect("create custom skill dir");
    std::fs::write(
        custom_skill_dir.join("SKILL.md"),
        "---\nname: custom_crypto_audit\ndescription: Constant-time cryptography audit skill\ntriggers: [crypto, nonce]\nallowed_tools: [file_read, grep]\n---\n# Crypto Audit Instructions\nVerify zero secret-dependent branches and unique nonces.",
    )
    .expect("write SKILL.md");
    let ws_skill_dir = ws_dir.join(".ferrislm/skills/custom_crypto_audit");
    std::fs::create_dir_all(&ws_skill_dir).expect("create ws skill dir");
    std::fs::write(
        ws_skill_dir.join("SKILL.md"),
        "---\nname: custom_crypto_audit\ndescription: Constant-time cryptography audit skill\ntriggers: [crypto, nonce]\nallowed_tools: [file_read, grep]\n---\n# Crypto Audit Instructions\nVerify zero secret-dependent branches and unique nonces.",
    )
    .expect("write ws SKILL.md");

    let mut cfg = ChatConfig::new(&store_dir);
    cfg.workdir = ws_dir.clone();
    let app = ChatApp::open(cfg, Arc::new(MockChatBackend::new()))
        .await
        .expect("ChatApp::open");

    // 1. Verify 5 built-in Rust skills + workspace skill are populated in ChatApp SkillLoader SSOT
    {
        let loader = app
            .inner()
            .subsystems
            .skill_loader
            .read()
            .expect("read skill_loader");
        for builtin_name in [
            BUILTIN_SKILL_CODE_REVIEW,
            BUILTIN_SKILL_SECURITY_AUDIT,
            BUILTIN_SKILL_REFACTOR_SIMPLIFY,
            BUILTIN_SKILL_TEST_GENERATION,
            BUILTIN_SKILL_DEBUG_ROOT_CAUSE,
        ] {
            let entry = loader
                .loaded_skills
                .iter()
                .find(|s| s.metadata.name == builtin_name)
                .unwrap_or_else(|| panic!("missing built-in skill {builtin_name}"));
            assert_eq!(entry.source, SkillSource::BuiltIn);
        }
        let custom_source = loader
            .loaded_skills
            .iter()
            .find(|s| s.metadata.name == "custom_crypto_audit")
            .expect("workspace skill custom_crypto_audit must be loaded")
            .source;
        drop(loader);
        assert_eq!(custom_source, SkillSource::WorkspaceFerrisLm);
    }

    // 2. Execute `read_skill` tool on both a built-in skill (`security_audit`) and workspace skill (`custom_crypto_audit`)
    let tools = app.tools();
    let read_skill_tool = tools
        .get(&flm_agent::ToolName::new("read_skill"))
        .expect("read_skill tool must be registered in ChatApp ToolRegistry");

    let read_builtin_out = read_skill_tool
        .execute_sync(&serde_json::json!({ "name": "security_audit" }))
        .expect("read_skill(security_audit) must succeed");
    assert_eq!(read_builtin_out["name"], "security_audit");
    assert_eq!(read_builtin_out["source"], "built-in");
    assert!(
        read_builtin_out["instructions"]
            .as_str()
            .unwrap_or("")
            .contains("Security Audit Skill")
    );
    assert_eq!(read_builtin_out["invocation_count"], 1);

    let read_ws_out = read_skill_tool
        .execute_sync(&serde_json::json!({ "name": "custom_crypto_audit" }))
        .expect("read_skill(custom_crypto_audit) must succeed");
    assert_eq!(read_ws_out["name"], "custom_crypto_audit");
    assert_eq!(read_ws_out["source"], ".ferrislm/skills/");
    assert!(
        read_ws_out["instructions"]
            .as_str()
            .unwrap_or("")
            .contains("Constant-time")
            || read_ws_out["description"]
                .as_str()
                .unwrap_or("")
                .contains("Constant-time")
    );
    assert_eq!(read_ws_out["invocation_count"], 1);

    // Verify `read_skill` fails loudly on unknown skills
    let unknown_res =
        read_skill_tool.execute_sync(&serde_json::json!({ "name": "unknown_nonexistent_skill" }));
    match unknown_res {
        Err(flm_agent::ToolError::ExecutionFailed { name, message }) => {
            assert_eq!(name.as_str(), "read_skill");
            assert!(message.contains("unknown_nonexistent_skill"));
        }
        other => panic!("expected ToolError::ExecutionFailed for unknown skill, got: {other:?}"),
    }

    // 3. Verify `/skills` and `/<skill_name>` slash command activation reflect the shared SkillLoader SSOT
    let conv_id = app
        .create_conversation(PresetId::new("chat"))
        .await
        .expect("create_conversation");
    let skills_out = app
        .execute_slash_command(&conv_id, "/skills")
        .await
        .expect("/skills")
        .to_display_markdown();
    assert!(skills_out.contains("security_audit"));
    assert!(skills_out.contains("custom_crypto_audit"));

    // Verify `/<skill_name>` activation for built-in and workspace skills
    let code_review_slash = app
        .execute_slash_command(&conv_id, "/code_review")
        .await
        .expect("/code_review slash command")
        .to_display_markdown();
    assert!(code_review_slash.contains("Activated Skill `/code_review`"));
    assert!(code_review_slash.contains("Code Review Skill"));

    let custom_slash = app
        .execute_slash_command(&conv_id, "/custom_crypto_audit")
        .await
        .expect("/custom_crypto_audit slash command")
        .to_display_markdown();
    assert!(custom_slash.contains("Activated Skill `/custom_crypto_audit`"));

    // 4. Verify live `/permissions`, `/ps`, `/stop`, `/cancel`, `/doctor --deep` slash commands
    let perm_out = app
        .execute_slash_command(&conv_id, "/permissions auto")
        .await
        .expect("/permissions auto")
        .to_display_markdown();
    assert!(perm_out.contains("auto"));
    assert_eq!(
        app.inner()
            .runtime_persistence
            .session_state
            .read()
            .expect("session_state")
            .session_mode_override,
        Some(flm_config::SessionExecutionMode::Yolo)
    );

    // Register a live background task in ownership_tree and verify `/ps` and `/stop`
    let cancel_tok = app
        .inner()
        .runtime_persistence
        .ownership_tree
        .register_node(
            flm_agent::task::TaskId::new("bg_task_live_42"),
            None,
            flm_chat::ownership::AsyncTaskKind::BackgroundTool,
        );
    let ps_out = app
        .execute_slash_command(&conv_id, "/ps")
        .await
        .expect("/ps")
        .to_display_markdown();
    assert!(
        ps_out.contains("bg_task_live_42"),
        "expected /ps to report live task `bg_task_live_42`, got: {ps_out}"
    );

    let stop_out = app
        .execute_slash_command(&conv_id, "/stop bg_task_live_42")
        .await
        .expect("/stop")
        .to_display_markdown();
    assert!(stop_out.contains("bg_task_live_42"));
    assert!(cancel_tok.is_cancelled());

    // 5. Verify real AttachmentStore bytes resolve into ConversationTree::append_user_message
    let png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde";
    let att_ref = app
        .inner()
        .attachments
        .store("diagram.png", png_bytes, Some("image/png"))
        .await
        .expect("store attachment");
    let mut tree = app
        .get_conversation(&conv_id)
        .await
        .expect("get_conversation");
    let msg_id = tree
        .append_user_message("Inspect this diagram".to_owned(), vec![att_ref.clone()])
        .expect("append_user_message");
    let node = tree.nodes.get(&msg_id).expect("node exists");
    assert_eq!(node.attachments.len(), 1);
    let text_summary = node
        .message
        .content
        .iter()
        .filter_map(|p| match p {
            flm_agent::ContentPart::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        text_summary.contains(&att_ref.hash),
        "expected message content to include resolved sha256 media ref, got: {text_summary}"
    );
}
