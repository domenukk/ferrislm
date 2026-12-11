// verification-level: V5
#![forbid(unsafe_code)]
//! Integration verification for local tool-schema compaction, mid-conversation boundary-injected
//! tool compaction, real BPE token reduction, and WebGPU vs. desktop Vulkan tool budgets (`L178.C.1`).
#![cfg(test)]

use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, SpawnSubagentTool, TOOL_NAME_GREP, TOOL_NAME_READ_FILE,
    TOOL_NAME_SPAWN_SUBAGENT, TOOL_NAME_WRITE_FILE, TokenCount, TokenEvent, Tool, ToolCallRequest,
    ToolName, ToolSpec,
};
use flm_chat::{
    ApprovalDecision, ChatApp, ChatConfig, ChatEvent, ConversationId, ConversationTree,
    DEFAULT_MODEL_NAME, ModelStatus, PresetId, UserInput,
    turn::turn_prompt::{
        APPENDED_TOOL_MESSAGE_ID_PREFIX, canonicalize_tool_specs_for_prefix_cache,
        enable_conversation_tool, format_appended_tool_announcement, is_web_or_server_intent,
        prepare_turn_request,
    },
};

const BAILING_MODEL_TYPE: &str = "bailing_moe_v3";
const DESKTOP_AND_MOBILE_CONTEXT_TOKENS: u32 = 65_536;
const TURN_TIMEOUT: Duration = Duration::from_secs(30);
const THINK_CLOSE: &str = "</think>";

const KEY_PROPERTIES: &str = "properties";
const KEY_DEFS: &str = "$defs";
const PARAM_TASK_DESCRIPTION: &str = "task_description";
const PARAM_ROLE: &str = "role";
const PARAM_WAIT: &str = "wait";
const PARAM_MAX_STEPS: &str = "max_steps";
const PARAM_ALLOWED_TOOLS: &str = "allowed_tools";
const PARAM_MODEL_TIER: &str = "model_tier";
const PARAM_TASKS: &str = "tasks";
const PARAM_RAM_BUDGET_CLASS: &str = "ram_budget_class";
const PARAM_REQUESTED_CAPABILITIES: &str = "requested_capabilities";

const MAX_COMPACTED_SPAWN_SCHEMA_BYTES: usize = 2_100;
const MIN_UNCOMPACTED_SPAWN_SCHEMA_BYTES: usize = 4_500;
const MAX_COMPACTED_BYTE_RATIO_PERCENT: usize = 40;
const MAX_COMPACTED_TOKEN_RATIO_PERCENT: usize = 45;
const EXPECTED_WEBGPU_LOCAL_TOOL_CAP: usize = 2;
const EXPECTED_DESKTOP_VULKAN_LOCAL_TOOL_CAP: usize = 6;

const SUBAGENT_TURN_PROMPT: &str =
    "Use spawn_subagent and read_file on notes.txt to delegate a compact check.";
const SUBAGENT_CALL_REASONING: &str = "Delegating bounded check via spawn_subagent.";
const SUBAGENT_ANSWER_REASONING: &str = "Subagent spawned cleanly.";
const SUBAGENT_FINAL_ANSWER: &str = "Spawned compact subagent worker.";

#[derive(Debug)]
struct EventHandle {
    events: VecDeque<TokenEvent>,
}

impl GenerationHandle for EventHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let ev = self.events.pop_front();
        Box::pin(async move { ev })
    }

    fn abort(&mut self) {
        self.events.clear();
    }
}

#[derive(Debug)]
struct RecordingLocalBackend {
    caps: BackendCaps,
    steps: Mutex<VecDeque<Vec<TokenEvent>>>,
    requests: Mutex<Vec<GenerateRequest>>,
}

impl RecordingLocalBackend {
    fn new(execution_path: ExecutionPath, scripted_steps: Vec<String>) -> Self {
        let steps = scripted_steps
            .into_iter()
            .map(|text| vec![TokenEvent::Content(text)])
            .collect();
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(DESKTOP_AND_MOBILE_CONTEXT_TOKENS),
                execution_path,
            },
            steps: Mutex::new(steps),
            requests: Mutex::new(Vec::new()),
        }
    }

    fn requests(&self) -> Vec<GenerateRequest> {
        self.requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl InferenceBackend for RecordingLocalBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn preserves_historical_reasoning(&self) -> bool {
        true
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(req);
        let mut events: VecDeque<TokenEvent> = self
            .steps
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front()
            .unwrap_or_else(|| vec![TokenEvent::Content(SUBAGENT_FINAL_ANSWER.to_owned())])
            .into();
        events.push_back(TokenEvent::Finish);
        let handle: Box<dyn GenerationHandle> = Box::new(EventHandle { events });
        Box::pin(async move { Ok(handle) })
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/flm-chat must sit two levels below workspace root")
        .to_path_buf()
}

fn render_bailing(req: &GenerateRequest) -> String {
    flm_runtime::backend::format_messages_to_prompt_with_tools(
        BAILING_MODEL_TYPE,
        &req.messages,
        &req.tools,
        req.tool_choice.as_ref(),
        !matches!(req.enable_thinking, Some(false)),
    )
    .expect("render Bailing V3 prompt")
}

async fn open_app_with_builtins(
    dir: &Path,
    backend: Arc<RecordingLocalBackend>,
) -> (ChatApp, ToolSpec) {
    let mut cfg = ChatConfig::new(dir);
    cfg.auto_title = false;
    cfg.agent_config.execution.default_mode = flm_config::SessionExecutionMode::Yolo;
    cfg.agent_config.sandbox.app_local_root = dir.to_string_lossy().into_owned();
    let dyn_backend: Arc<dyn InferenceBackend> = backend;
    let app = Box::pin(ChatApp::open(cfg, dyn_backend))
        .await
        .expect("open ChatApp");
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let spawn_tool = SpawnSubagentTool::with_default_policy();
    let raw_spawn_spec = spawn_tool.spec().clone();
    if !app
        .tools()
        .tool_specs()
        .iter()
        .any(|s| s.name.as_str() == TOOL_NAME_SPAWN_SUBAGENT)
    {
        app.register_tool(Arc::new(spawn_tool))
            .expect("register spawn_subagent tool");
    }

    let registered_names: Vec<String> = app
        .tools()
        .tool_specs()
        .into_iter()
        .map(|s| s.name.as_str().to_owned())
        .collect();
    for required_builtin in [
        TOOL_NAME_SPAWN_SUBAGENT,
        TOOL_NAME_GREP,
        TOOL_NAME_READ_FILE,
        TOOL_NAME_WRITE_FILE,
    ] {
        assert!(
            registered_names.iter().any(|n| n == required_builtin),
            "built-in `{required_builtin}` must be registered in ChatApp tool registry; got {registered_names:?}"
        );
    }

    (app, raw_spawn_spec)
}

async fn run_turn(app: &ChatApp, conv_id: &ConversationId, text: &str) {
    let mut stream = Box::pin(app.send(conv_id.clone(), UserInput::text(text)))
        .await
        .expect("start turn");
    let drain = async {
        while let Some(ev) = stream.next().await {
            match ev {
                ChatEvent::ApprovalRequest { id, .. } => {
                    app.respond_to_approval(id, ApprovalDecision::AllowOnce)
                        .await
                        .expect("approve tool call");
                }
                ChatEvent::Done { .. } => return,
                ChatEvent::Error(err) => panic!("turn failed: {err:?}"),
                _ => {}
            }
        }
        panic!("turn stream ended without Done");
    };
    tokio::time::timeout(TURN_TIMEOUT, drain)
        .await
        .expect("turn must finish within timeout");
}

fn load_tiny_tokenizer() -> (Arc<dyn flm_tokenizer::Tokenizer>, Option<tempfile::TempDir>) {
    let root = workspace_root();
    let repo_tiny = root.join("models").join("flm-tiny");
    if repo_tiny.join("tokenizer.json").is_file() {
        let tok = flm_tokenizer::load_tokenizer_from_dir(&repo_tiny)
            .expect("load flm-tiny tokenizer from models/flm-tiny");
        return (tok, None);
    }
    let generated_dir = tempfile::tempdir().expect("create tempdir for flm-tiny fixture");
    let script = root.join("scripts").join("gen_tiny_hf_fixture.py");
    let status = Command::new("python3")
        .arg(&script)
        .arg(generated_dir.path())
        .status()
        .expect("invoke gen_tiny_hf_fixture.py");
    assert!(
        status.success(),
        "gen_tiny_hf_fixture.py failed with status {status}"
    );
    let tok = flm_tokenizer::load_tokenizer_from_dir(generated_dir.path())
        .expect("load generated flm-tiny tokenizer");
    (tok, Some(generated_dir))
}

fn assert_bpe_token_compaction(uncompacted_schema_json: &str, compacted_schema_json: &str) {
    let (tiny_tok, _tiny_guard) = load_tiny_tokenizer();
    let tiny_before = tiny_tok
        .encode(uncompacted_schema_json, false)
        .expect("encode uncompacted schema with flm-tiny")
        .len();
    let tiny_after = tiny_tok
        .encode(compacted_schema_json, false)
        .expect("encode compacted schema with flm-tiny")
        .len();
    eprintln!(
        "[L178.C.1] flm-tiny BPE spawn_subagent schema tokens: before={tiny_before}, after={tiny_after}"
    );
    assert!(
        tiny_after * 100 <= tiny_before * MAX_COMPACTED_TOKEN_RATIO_PERCENT,
        "flm-tiny BPE tokens must shrink to <= {MAX_COMPACTED_TOKEN_RATIO_PERCENT}%: before={tiny_before}, after={tiny_after}"
    );

    let edge0_tok_json = workspace_root()
        .join("models")
        .join("edge0-8b")
        .join("tokenizer.json");
    if edge0_tok_json.is_file() {
        let edge0_tok = flm_tokenizer::load_tokenizer_from_file(&edge0_tok_json)
            .expect("load edge0-8b tokenizer.json without loading safetensors weights");
        let edge0_before = edge0_tok
            .encode(uncompacted_schema_json, false)
            .expect("encode uncompacted schema with edge0-8b tokenizer")
            .len();
        let edge0_after = edge0_tok
            .encode(compacted_schema_json, false)
            .expect("encode compacted schema with edge0-8b tokenizer")
            .len();
        eprintln!(
            "[L178.C.1] edge0-8b BPE spawn_subagent schema tokens: before={edge0_before}, after={edge0_after}"
        );
        assert!(
            edge0_after * 100 <= edge0_before * MAX_COMPACTED_TOKEN_RATIO_PERCENT,
            "edge0-8b BPE tokens must shrink to <= {MAX_COMPACTED_TOKEN_RATIO_PERCENT}%: before={edge0_before}, after={edge0_after}"
        );
    }
}

#[tokio::test]
async fn spawn_subagent_rendered_schema_shrinks_at_least_60_percent_and_preserves_execution_validation()
 {
    let mut measured_schemas: Option<(String, String)> = None;

    for execution_path in [ExecutionPath::GpuVulkan, ExecutionPath::WebGpu] {
        let temp = tempfile::tempdir().expect("tempdir");
        let scripted_call = format!(
            "{SUBAGENT_CALL_REASONING}{THINK_CLOSE}<tool_call>spawn_subagent\n\
             <arg_key>task_description</arg_key>\n<arg_value>check notes.txt</arg_value>\n\
             <arg_key>model_tier</arg_key>\n<arg_value>compact</arg_value>\n\
             <arg_key>wait</arg_key>\n<arg_value>false</arg_value>\n\
             </tool_call>"
        );
        let scripted_answer =
            format!("{SUBAGENT_ANSWER_REASONING}{THINK_CLOSE}{SUBAGENT_FINAL_ANSWER}");
        let backend = Arc::new(RecordingLocalBackend::new(
            execution_path,
            vec![scripted_call, scripted_answer],
        ));
        let (app, raw_spawn_spec) = open_app_with_builtins(temp.path(), backend.clone()).await;

        let conv_id = app
            .create(PresetId::assistant())
            .await
            .expect("create conversation");

        let mut canonical_uncompacted = vec![raw_spawn_spec];
        canonicalize_tool_specs_for_prefix_cache(&mut canonical_uncompacted);
        let uncompacted_spec = &canonical_uncompacted[0];
        let uncompacted_schema_json = serde_json::to_string(&uncompacted_spec.parameters)
            .expect("serialize uncompacted spawn_subagent schema");
        let uncompacted_bytes = uncompacted_schema_json.len();

        run_turn(&app, &conv_id, SUBAGENT_TURN_PROMPT).await;

        let requests = backend.requests();
        assert!(
            requests.len() >= 2,
            "{execution_path:?}: expected tool-call step followed by answer step (plus spawned child step), got {}",
            requests.len()
        );
        let compacted_spec = requests[0]
            .tools
            .iter()
            .find(|t| t.name.as_str() == TOOL_NAME_SPAWN_SUBAGENT)
            .expect("spawn_subagent must be active in Turn 1 local tools");
        let compacted_schema_json = serde_json::to_string(&compacted_spec.parameters)
            .expect("serialize compacted spawn_subagent schema");
        let compacted_bytes = compacted_schema_json.len();
        eprintln!(
            "[L178.C.1] {execution_path:?} spawn_subagent schema bytes: before={uncompacted_bytes}, after={compacted_bytes}"
        );

        assert!(
            uncompacted_bytes > MIN_UNCOMPACTED_SPAWN_SCHEMA_BYTES,
            "{execution_path:?}: uncompacted spawn_subagent schema must exceed {MIN_UNCOMPACTED_SPAWN_SCHEMA_BYTES}B, got {uncompacted_bytes}B"
        );
        assert!(
            compacted_bytes < MAX_COMPACTED_SPAWN_SCHEMA_BYTES,
            "{execution_path:?}: compacted spawn_subagent schema must be under {MAX_COMPACTED_SPAWN_SCHEMA_BYTES}B, got {compacted_bytes}B"
        );
        assert!(
            compacted_bytes * 100 <= uncompacted_bytes * MAX_COMPACTED_BYTE_RATIO_PERCENT,
            "{execution_path:?}: compacted schema ({compacted_bytes}B) must shrink by >= 60% vs uncompacted ({uncompacted_bytes}B)"
        );

        let props = compacted_spec.parameters[KEY_PROPERTIES]
            .as_object()
            .expect("compacted schema must retain properties object");
        for kept_param in [
            PARAM_TASK_DESCRIPTION,
            PARAM_ROLE,
            PARAM_WAIT,
            PARAM_MAX_STEPS,
            PARAM_ALLOWED_TOOLS,
        ] {
            assert!(
                props.contains_key(kept_param),
                "{execution_path:?}: inline parameter `{kept_param}` must be preserved in compacted schema"
            );
        }
        for pruned_param in [
            PARAM_MODEL_TIER,
            PARAM_TASKS,
            PARAM_RAM_BUDGET_CLASS,
            PARAM_REQUESTED_CAPABILITIES,
        ] {
            assert!(
                !props.contains_key(pruned_param),
                "{execution_path:?}: optional $ref parameter `{pruned_param}` must be dropped from compacted schema"
            );
        }
        assert!(
            compacted_spec.parameters.get(KEY_DEFS).is_none(),
            "{execution_path:?}: unreferenced `$defs` must be pruned completely"
        );

        // Registry still holds the full uncompacted schema and validates + executes optional $defs args.
        let conv_registry = app.tools_for_conversation(&conv_id);
        let registry_spawn_spec = conv_registry
            .tool_specs()
            .into_iter()
            .find(|s| s.name.as_str() == TOOL_NAME_SPAWN_SUBAGENT)
            .expect("registry must still hold spawn_subagent");
        assert!(
            registry_spawn_spec.parameters.get(KEY_DEFS).is_some(),
            "{execution_path:?}: registry schema must remain uncompacted with full $defs"
        );

        let optional_defs_args = serde_json::json!({
            "task_description": "verify optional defs args",
            "role": "auditor",
            "wait": false,
            "model_tier": "compact",
            "ram_budget_class": "foreground",
            "tasks": [
                {
                    "prompt": "verify wave child 1",
                    "role": "worker",
                    "model_tier": "compact"
                }
            ]
        });
        registry_spawn_spec
            .validate_args(&optional_defs_args)
            .expect("registry schema must validate optional $defs arguments (model_tier, tasks, ram_budget_class)");
        let exec_out = conv_registry
            .execute(&ToolCallRequest::new(
                ToolName::new(TOOL_NAME_SPAWN_SUBAGENT),
                optional_defs_args,
            ))
            .await
            .expect("executing spawn_subagent with optional $defs arguments must succeed");
        assert_eq!(exec_out["status"], "spawned");

        if measured_schemas.is_none() {
            measured_schemas = Some((uncompacted_schema_json, compacted_schema_json));
        }
    }

    let (uncompacted_json, compacted_json) =
        measured_schemas.expect("schemas captured from execution paths");
    assert_bpe_token_compaction(&uncompacted_json, &compacted_json);
}

#[tokio::test]
async fn appended_mid_conversation_tool_is_compacted_on_local_backend_preserving_turn1_prefix() {
    for execution_path in [ExecutionPath::GpuVulkan, ExecutionPath::WebGpu] {
        let temp = tempfile::tempdir().expect("tempdir");
        let backend = Arc::new(RecordingLocalBackend::new(execution_path, Vec::new()));
        let (app, raw_spawn_spec) = open_app_with_builtins(temp.path(), backend).await;

        let preset_id = PresetId::assistant();
        let conv_id = ConversationId::new(format!("conv_l178_appended_{execution_path:?}"));
        let mut tree = ConversationTree::new(conv_id.clone(), preset_id.clone());

        let _u1 = tree
            .append_user_message(
                "Use read_file to inspect Cargo.toml.".to_owned(),
                Vec::new(),
            )
            .expect("append turn 1 user message");
        let req1 = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
        assert!(
            req1.tools
                .iter()
                .any(|t| t.name.as_str() == TOOL_NAME_READ_FILE),
            "{execution_path:?}: Turn 1 must resolve read_file in base tools"
        );
        assert!(
            !req1
                .tools
                .iter()
                .any(|t| t.name.as_str() == TOOL_NAME_SPAWN_SUBAGENT),
            "{execution_path:?}: Turn 1 must not include spawn_subagent before mid-conversation enablement"
        );
        let prompt1 = render_bailing(&req1);
        let turn1_user_marker = "Use read_file to inspect Cargo.toml.";
        let turn1_header_end = prompt1
            .find(turn1_user_marker)
            .expect("Turn 1 rendered prompt must contain user message");
        let turn1_top_prefix = &prompt1[..turn1_header_end];

        let _a1 = tree
            .append_assistant_message("Cargo.toml defines flm-chat.".to_owned())
            .expect("append turn 1 assistant message");

        // Enable raw uncompacted `spawn_subagent` on Turn 2.
        let uncompacted_announcement = format_appended_tool_announcement(&raw_spawn_spec);
        assert!(
            uncompacted_announcement.contains("\"$defs\""),
            "raw spawn_subagent announcement baseline must contain $defs"
        );
        enable_conversation_tool(&app, &conv_id, raw_spawn_spec.clone(), 2);

        let _u2 = tree
            .append_user_message(
                "Now delegate a check using spawn_subagent.".to_owned(),
                Vec::new(),
            )
            .expect("append turn 2 user message");
        let req2 = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
        let prompt2 = render_bailing(&req2);

        // Turn 1 system message, rendered tools list, and top-of-prompt rendered prefix must be byte-identical!
        assert_eq!(
            req2.messages[0], req1.messages[0],
            "{execution_path:?}: Turn 2 system message must match Turn 1 byte-for-byte"
        );
        assert_eq!(
            req2.tools, req1.tools,
            "{execution_path:?}: Turn 2 rendered tools list must match Turn 1 byte-for-byte"
        );
        assert!(
            prompt2.starts_with(turn1_top_prefix),
            "{execution_path:?}: Turn 2 rendered top-of-prompt tools block must be byte-identical to Turn 1"
        );

        // Boundary-injected announcement on Turn 2 must be canonicalized & compacted (>= 60% smaller, zero "$defs").
        let expected_boundary_id =
            format!("{APPENDED_TOOL_MESSAGE_ID_PREFIX}2_{TOOL_NAME_SPAWN_SUBAGENT}");
        let boundary_msg = req2
            .messages
            .iter()
            .find(|m| m.id.as_str() == expected_boundary_id)
            .expect("Turn 2 must inject spawn_subagent boundary announcement message");
        let ContentPart::Text(compacted_announcement) = &boundary_msg.content[0] else {
            panic!("expected text content part in boundary announcement");
        };
        assert!(
            !compacted_announcement.contains("\"$defs\""),
            "{execution_path:?}: boundary-injected local tool announcement must prune all `$defs`: {compacted_announcement}"
        );
        assert!(
            compacted_announcement.contains(PARAM_TASK_DESCRIPTION)
                && compacted_announcement.contains(PARAM_ROLE),
            "{execution_path:?}: boundary-injected announcement must preserve inline parameters"
        );
        eprintln!(
            "[L178.C.1] {execution_path:?} boundary announcement bytes: before={}, after={}",
            uncompacted_announcement.len(),
            compacted_announcement.len()
        );
        assert!(
            compacted_announcement.len() * 100
                <= uncompacted_announcement.len() * MAX_COMPACTED_BYTE_RATIO_PERCENT,
            "{execution_path:?}: boundary announcement ({}B) must shrink by >= 60% vs uncompacted ({}B)",
            compacted_announcement.len(),
            uncompacted_announcement.len()
        );
    }
}

#[tokio::test]
async fn local_tool_budget_distinguishes_webgpu_mobile_two_tools_from_desktop_vulkan_six_tools() {
    let non_web_multi_tool_prompt = "Use read_file, write_file, edit_file, list_dir, grep, shell, \
        and calculator to audit notes.txt.";

    let temp_webgpu = tempfile::tempdir().expect("tempdir webgpu");
    let backend_webgpu = Arc::new(RecordingLocalBackend::new(
        ExecutionPath::WebGpu,
        Vec::new(),
    ));
    let (app_webgpu, _) = open_app_with_builtins(temp_webgpu.path(), backend_webgpu).await;
    let preset_id = PresetId::assistant();
    let mut tree_webgpu = ConversationTree::new(
        ConversationId::new("conv_l178_webgpu_cap"),
        preset_id.clone(),
    );
    let _u_webgpu = tree_webgpu
        .append_user_message(non_web_multi_tool_prompt.to_owned(), Vec::new())
        .expect("append webgpu user message");
    let req_webgpu = prepare_turn_request(app_webgpu.inner(), &preset_id, &tree_webgpu, None).await;
    assert!(
        !is_web_or_server_intent(&req_webgpu.messages),
        "test query must be a non-web-intent prompt"
    );
    assert_eq!(
        req_webgpu.tools.len(),
        EXPECTED_WEBGPU_LOCAL_TOOL_CAP,
        "65,536-context ExecutionPath::WebGpu must cap non-web-intent local tools at 2, got {:?}",
        req_webgpu
            .tools
            .iter()
            .map(|t| t.name.as_str())
            .collect::<Vec<_>>()
    );

    let temp_vulkan = tempfile::tempdir().expect("tempdir vulkan");
    let backend_vulkan = Arc::new(RecordingLocalBackend::new(
        ExecutionPath::GpuVulkan,
        Vec::new(),
    ));
    let (app_vulkan, _) = open_app_with_builtins(temp_vulkan.path(), backend_vulkan).await;
    let mut tree_vulkan = ConversationTree::new(
        ConversationId::new("conv_l178_vulkan_cap"),
        preset_id.clone(),
    );
    let _u_vulkan = tree_vulkan
        .append_user_message(non_web_multi_tool_prompt.to_owned(), Vec::new())
        .expect("append vulkan user message");
    let req_vulkan = prepare_turn_request(app_vulkan.inner(), &preset_id, &tree_vulkan, None).await;
    assert!(
        !is_web_or_server_intent(&req_vulkan.messages),
        "test query must be a non-web-intent prompt"
    );
    assert_eq!(
        req_vulkan.tools.len(),
        EXPECTED_DESKTOP_VULKAN_LOCAL_TOOL_CAP,
        "65,536-context ExecutionPath::GpuVulkan must allow up to 6 local tools, got {:?}",
        req_vulkan
            .tools
            .iter()
            .map(|t| t.name.as_str())
            .collect::<Vec<_>>()
    );
}
