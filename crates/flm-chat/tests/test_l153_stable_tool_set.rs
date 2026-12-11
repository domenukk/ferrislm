// verification-level: V5
//! Acceptance tests for Stable `ConversationToolSet` (`Track L153.A.2`).
//!
//! Asserts:
//! 1. A 5-turn conversation with different keyword content per turn renders an identical system block every turn.
//! 2. Enabling a tool mid-conversation changes only tokens after the last boundary (never rewriting the system block).
//! 3. Gate R: re-running keyword selection per request causes system-block equality to fail.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{Arc, atomic::Ordering};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend,
    Role, TokenCount, ToolName, ToolSpec,
};
use flm_chat::{
    ChatApp, ChatConfig, ConversationTree,
    turn::turn_prompt::{
        FORCE_KEYWORD_RESELECTION_GATE_R, enable_conversation_tool, prepare_turn_request,
    },
    types::{ConversationId, PresetId},
};
use tempfile::tempdir;

#[derive(Debug, Clone)]
struct MockCustomTool {
    spec: ToolSpec,
}

impl flm_agent::Tool for MockCustomTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> flm_agent::Permission {
        flm_agent::Permission::Pure
    }

    fn execute<'a>(&'a self, _args: &'a serde_json::Value) -> flm_agent::ToolFuture<'a> {
        Box::pin(async { Ok(serde_json::json!({ "status": "ok" })) })
    }
}

#[derive(Debug)]
struct MockGenHandle;

impl flm_agent::GenerationHandle for MockGenHandle {
    fn next_event(&mut self) -> flm_agent::NextEventFuture<'_> {
        Box::pin(async { None })
    }
    fn abort(&mut self) {}
}

#[derive(Debug)]
struct LocalTestBackend {
    caps: BackendCaps,
}

impl LocalTestBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::CpuReference,
            },
        }
    }
}

impl InferenceBackend for LocalTestBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async {
            let handle: Box<dyn flm_agent::GenerationHandle> = Box::new(MockGenHandle);
            Ok(handle)
        })
    }
}

fn create_test_tools() -> Vec<ToolSpec> {
    vec![
        ToolSpec::new(
            ToolName::new("python"),
            "Execute python script".to_owned(),
            serde_json::json!({
                "type": "object",
                "properties": { "code": { "type": "string" } },
                "required": ["code"]
            }),
        ),
        ToolSpec::new(
            ToolName::new("list_dir"),
            "List directory files".to_owned(),
            serde_json::json!({
                "type": "object",
                "properties": { "path": { "type": "string" } }
            }),
        ),
        ToolSpec::new(
            ToolName::new("file_read"),
            "Read file contents".to_owned(),
            serde_json::json!({
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }),
        ),
        ToolSpec::new(
            ToolName::new("vcs_status"),
            "Check git repository status".to_owned(),
            serde_json::json!({ "type": "object" }),
        ),
    ]
}

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tokio::test]
async fn test_five_turn_conversation_renders_identical_system_block() {
    let _guard = TEST_MUTEX.lock().await;
    FORCE_KEYWORD_RESELECTION_GATE_R.store(false, Ordering::Relaxed);
    let dir = tempdir().expect("tempdir must be created");
    let backend = Arc::new(LocalTestBackend::new());
    let app = ChatApp::open(ChatConfig::new(dir.path()), backend)
        .await
        .expect("open chat app must succeed");

    // Register test tools in conversation tool registry
    let conv_id = ConversationId::new("test_l153_stable_tool_conv");
    let tools = create_test_tools();
    for tool in tools {
        app.register_tool(Arc::new(MockCustomTool { spec: tool }))
            .expect("register tool must succeed");
    }

    let preset_id = PresetId::assistant();
    let mut tree = ConversationTree::new(conv_id.clone(), preset_id.clone());

    let turn_user_queries = [
        "Please calculate python script 123 * 456 for me.",
        "Now list directory files in the current folder.",
        "Check git status of the project branch.",
        "Read file notes.txt contents carefully.",
        "Thank you very much, that is all!",
    ];

    let mut system_blocks: Vec<String> = Vec::new();
    let mut turn_tool_sets: Vec<Vec<ToolSpec>> = Vec::new();

    for (turn_idx, user_query) in turn_user_queries.iter().enumerate() {
        // Append user message for this turn
        let _user_msg_id = tree
            .append_user_message((*user_query).to_owned(), Vec::new())
            .expect("append user message");

        // Prepare request for this turn
        let req = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
        assert!(
            !req.messages.is_empty(),
            "Turn {} request must have messages",
            turn_idx + 1
        );
        assert_eq!(
            req.messages[0].role,
            Role::System,
            "Messages[0] must be system block"
        );

        let system_text = match &req.messages[0].content[0] {
            ContentPart::Text(s) => s.clone(),
            other => panic!("Unexpected content part: {other:?}"),
        };
        system_blocks.push(system_text);
        turn_tool_sets.push(req.tools);

        // Append assistant response to simulate turn completion
        tree.append_assistant_message(format!("Assistant response for turn {}", turn_idx + 1))
            .expect("append assistant message");
    }

    // Assert that the system block and active tool specs are 100% IDENTICAL across all 5 turns
    let expected_sys = &system_blocks[0];
    let expected_tools = &turn_tool_sets[0];
    for (turn_idx, sys) in system_blocks.iter().enumerate().skip(1) {
        assert_eq!(
            sys,
            expected_sys,
            "Turn {} system block must be bit-for-bit identical to Turn 1 system block",
            turn_idx + 1
        );
        assert_eq!(
            &turn_tool_sets[turn_idx],
            expected_tools,
            "Turn {} active tool specs must be identical to Turn 1 tool specs",
            turn_idx + 1
        );
    }
}

#[tokio::test]
async fn test_enabling_tool_mid_conversation_preserves_tokens_before_last_boundary() {
    let _guard = TEST_MUTEX.lock().await;
    FORCE_KEYWORD_RESELECTION_GATE_R.store(false, Ordering::Relaxed);
    let dir = tempdir().expect("tempdir must be created");
    let backend = Arc::new(LocalTestBackend::new());
    let app = ChatApp::open(ChatConfig::new(dir.path()), backend)
        .await
        .expect("open chat app must succeed");

    let conv_id = ConversationId::new("test_l153_mid_turn_enable_conv");
    for tool in create_test_tools() {
        app.register_tool(Arc::new(MockCustomTool { spec: tool }))
            .expect("register tool must succeed");
    }

    let preset_id = PresetId::assistant();
    let mut tree = ConversationTree::new(conv_id.clone(), preset_id.clone());

    // Turn 1
    let _u1 = tree
        .append_user_message("Calculate python script 1+1".to_owned(), Vec::new())
        .expect("u1");
    let req1 = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
    tree.append_assistant_message("2".to_owned()).expect("a1");

    // Turn 2
    let _u2 = tree
        .append_user_message("Great, thanks!".to_owned(), Vec::new())
        .expect("u2");
    let req2 = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
    tree.append_assistant_message("You're welcome!".to_owned())
        .expect("a2");

    // Capture messages of Turn 2 (prefix up to the end of Turn 2)
    let turn2_messages = req2.messages.clone();

    // Now, mid-conversation at Turn 3, user enables a new tool `web_search`
    let web_search_tool = ToolSpec::new(
        ToolName::new("web_search"),
        "Search the web for information".to_owned(),
        serde_json::json!({
            "type": "object",
            "properties": { "query": { "type": "string" } },
            "required": ["query"]
        }),
    );
    enable_conversation_tool(&app, &conv_id, web_search_tool, 3);

    // Turn 3 user message
    let _u3 = tree
        .append_user_message(
            "Now search the web for quantum computing".to_owned(),
            Vec::new(),
        )
        .expect("u3");
    let req3 = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;

    // 1. Verify system prompt (messages[0]) did NOT change!
    assert_eq!(
        req3.messages[0], req1.messages[0],
        "System prompt must not be rewritten when enabling tool mid-conversation"
    );
    assert_eq!(
        req3.messages[0], req2.messages[0],
        "System prompt must remain identical to Turn 2"
    );

    // 2. Verify all messages prior to the Turn 3 boundary are completely identical to Turn 2!
    let prefix_len = turn2_messages.len().saturating_sub(1);
    for (i, turn2_msg) in turn2_messages.iter().enumerate().take(prefix_len) {
        assert_eq!(
            &req3.messages[i], turn2_msg,
            "Message {i} prior to boundary must be identical between Turn 2 and Turn 3"
        );
    }

    // 3. Verify the newly enabled tool is present after the boundary
    let has_appended_tool_announcement = req3.messages.iter().any(|m| match &m.content[0] {
        ContentPart::Text(t) => t.contains("web_search"),
        _ => false,
    });
    assert!(
        has_appended_tool_announcement,
        "Appended tool must be announced at message boundary"
    );
}

#[tokio::test]
async fn test_gate_r_rerun_keyword_selection_fails_system_block_equality() {
    let _guard = TEST_MUTEX.lock().await;
    let dir = tempdir().expect("tempdir must be created");
    let backend = Arc::new(LocalTestBackend::new());
    let app = ChatApp::open(ChatConfig::new(dir.path()), backend)
        .await
        .expect("open chat app must succeed");

    let conv_id = ConversationId::new("test_l153_gate_r_conv");
    for tool in create_test_tools() {
        app.register_tool(Arc::new(MockCustomTool { spec: tool }))
            .expect("register tool must succeed");
    }

    let preset_id = PresetId::assistant();
    let mut tree = ConversationTree::new(conv_id.clone(), preset_id.clone());

    // Turn 1 with python query
    let _u1 = tree
        .append_user_message("Compute with python script".to_owned(), Vec::new())
        .expect("u1");

    // Turn on Gate R perturbation: re-run keyword selection per request
    FORCE_KEYWORD_RESELECTION_GATE_R.store(true, Ordering::Relaxed);

    let req1 = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
    let sys1 = match &req1.messages[0].content[0] {
        ContentPart::Text(s) => s.clone(),
        _ => panic!("Expected text"),
    };

    tree.append_assistant_message("done".to_owned())
        .expect("a1");

    // Turn 2 with list_dir query
    let _u2 = tree
        .append_user_message("Now list directory files".to_owned(), Vec::new())
        .expect("u2");

    let req2 = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
    let sys2 = match &req2.messages[0].content[0] {
        ContentPart::Text(s) => s.clone(),
        _ => panic!("Expected text"),
    };

    // Under Gate R, keyword selection re-runs per request and changes system block!
    assert_ne!(
        sys1, sys2,
        "Gate R perturbation must cause system blocks to diverge across turns with different keywords"
    );

    // Reset Gate R perturbation
    FORCE_KEYWORD_RESELECTION_GATE_R.store(false, Ordering::Relaxed);
}

#[tokio::test]
async fn test_conversation_tool_set_persistence_and_slash_enablement() {
    let _guard = TEST_MUTEX.lock().await;
    FORCE_KEYWORD_RESELECTION_GATE_R.store(false, Ordering::Relaxed);
    let dir = tempdir().expect("tempdir must be created");
    let backend = Arc::new(LocalTestBackend::new());
    let mut cfg = ChatConfig::new(dir.path());
    let advisor_entry = flm_config::RemoteModelEntryConfig::from_preset(
        flm_config::CloudProviderPreset::Anthropic,
        "claude-3-7-sonnet",
        None,
        None,
    )
    .expect("build advisor remote model entry");
    cfg.agent_config
        .model_tiers
        .remote_models
        .push(advisor_entry);
    let app = ChatApp::open(cfg, backend)
        .await
        .expect("open chat app must succeed");

    for tool in create_test_tools() {
        app.register_tool(Arc::new(MockCustomTool { spec: tool }))
            .expect("register tool must succeed");
    }

    let preset_id = PresetId::assistant();
    let conv_id = app.create(preset_id.clone()).await.expect("create");
    let mut tree = app.get_conversation(&conv_id).await.expect("get");
    let _u1 = tree
        .append_user_message("Calculate python script 42".to_owned(), Vec::new())
        .expect("u1");
    let _req1 = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
    let _a1 = tree.append_assistant_message("42".to_owned()).expect("a1");
    app.save_conversation(&conv_id, tree).await.expect("save");

    // Enable advisor mid-conversation via slash command
    let _outcome = app
        .execute_slash_command(&conv_id, "/advisor claude-3-7-sonnet")
        .await
        .expect("advisor command");
    drop(app);

    // Reopen ChatApp on the same store directory and verify ConversationToolSet was persisted
    let reopened = ChatApp::open(
        ChatConfig::new(dir.path()),
        Arc::new(LocalTestBackend::new()),
    )
    .await
    .expect("reopen");
    let reloaded_tree = reopened.get_conversation(&conv_id).await.expect("reload");
    let tool_set = reloaded_tree
        .conversation_tool_set()
        .expect("conversation_tool_set must be persisted on ConversationTree");
    assert!(
        !tool_set.base_tools.is_empty(),
        "Persisted base_tools must not be empty"
    );
    assert!(
        tool_set
            .appended_tools
            .iter()
            .any(|t| t.spec.name.as_str() == flm_agent::TOOL_NAME_CONSULT_ADVISOR),
        "Persisted appended_tools must contain consult_advisor enabled via /advisor"
    );
}

#[tokio::test]
async fn test_turn1_greeting_does_not_freeze_out_turn2_file_and_shell_tools() {
    let _guard = TEST_MUTEX.lock().await;
    FORCE_KEYWORD_RESELECTION_GATE_R.store(false, Ordering::Relaxed);
    let dir = tempdir().expect("tempdir");
    let app = ChatApp::open(
        ChatConfig::new(dir.path()),
        Arc::new(LocalTestBackend::new()),
    )
    .await
    .expect("open chat app");

    let conv_id = ConversationId::new("test_turn1_greeting_turn2_union");
    for tool in create_test_tools() {
        app.register_tool(Arc::new(MockCustomTool { spec: tool }))
            .expect("register tool");
    }
    let preset_id = PresetId::assistant();
    let mut tree = ConversationTree::new(conv_id, preset_id.clone());

    // Turn 1 is a plain conversational greeting -> 0 tools selected
    let _u1 = tree
        .append_user_message("Hello! How are you?".to_owned(), Vec::new())
        .expect("u1");
    let req1 = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
    assert!(req1.tools.is_empty(), "greeting should select 0 tools");
    let sys1 = match &req1.messages[0].content[0] {
        ContentPart::Text(s) => s.clone(),
        other => panic!("unexpected part: {other:?}"),
    };
    tree.append_assistant_message("Doing great!".to_owned())
        .expect("a1");

    // Turn 2 requests reading a file -> must resolve the tools it needs instead of freezing out tools after the greeting
    let _u2 = tree
        .append_user_message("Please read file notes.txt now.".to_owned(), Vec::new())
        .expect("u2");
    let req2 = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
    // The built-in registry registers `read_file`, which keyword selection prefers over its
    // `file_read` alias registered above; either one is the file-read tool.
    assert!(
        req2.tools
            .iter()
            .any(|t| matches!(t.name.as_str(), "file_read" | "read_file")),
        "Turn 2 must union a file-read tool instead of freezing out tools after Turn 1 greeting: {:?}",
        req2.tools
    );
    let sys2 = match &req2.messages[0].content[0] {
        ContentPart::Text(s) => s.clone(),
        other => panic!("unexpected part: {other:?}"),
    };
    // A greeting resolves no base tools, so the first turn that needs tools resolves them and
    // appends their compact directory to the system prompt once; the persona prefix is kept and
    // every later turn reuses the resolved prompt (`resolve_conversation_tool_set`).
    assert!(
        sys2.starts_with(&sys1),
        "Turn 2 may only append the tool directory to the Zone-0 system prompt:\n{sys1}\n---\n{sys2}"
    );
    tree.append_assistant_message("Done.".to_owned())
        .expect("a2");
    let _u3 = tree
        .append_user_message(
            "Now list directory files and run a shell command.".to_owned(),
            Vec::new(),
        )
        .expect("u3");
    let req3 = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
    assert_eq!(
        req3.messages[0], req2.messages[0],
        "the system prompt freezes once the conversation has tools"
    );
    assert_eq!(
        req3.tools, req2.tools,
        "tools a later turn gains are announced at its boundary, not rendered at the top"
    );
}
