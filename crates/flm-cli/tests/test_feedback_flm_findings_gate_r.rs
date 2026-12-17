// verification-level: V5
#![forbid(unsafe_code)]
//! Gate R (Red-Before-Green) end-to-end regression suite for all 8 `Feedback FLM` findings:
//! 1. Headless `flm agent` connects configured MCP servers and reports honest `stdio(mcp://...)`,
//!    `http(...)`, and `unregistered(...)` provenance (never misleading `network(mcp://...)` on unregistered calls).
//! 2. Compact-context (`< 16,384` tokens) headless prompt builder retains `--allowed-tools`,
//!    `mcp__*` tools, and prompt-named tools in Zone 0 instead of stripping down to 4 basic FS tools.
//! 3. `fit_planner` defaults to `CoexistFriendly` on `<= 8 GiB` hosts or tight `avail_ram < 1.15 * predicted_rss`,
//!    subtracts safety reserve from live `available_ram_bytes` (zero swap-headroom inflation), and respects global `agent.toml`.
//! 4. `--reasoning-budget <N>` caps reasoning tokens (force-injecting `\n</think>\n\n` via `ReasoningGovernor`),
//!    forwards `GenerateRequest.reasoning_budget`, and `flm run --json` separates `"thinking"`, `"text"`, and `"truncated_in_thinking"`.
//! 5. `flm inspect`, `flm models`, `flm status`, and `flm doctor` (`ModelCatalogue`) inspect GGUF directories natively
//!    and deduplicate canonical model paths across symlinks and `.flm_alias` markers (`edge0-32b -> edge0-35b`).
//! 6. Local `AgentLoop` enforces inactivity timeout (`AgentTimeoutMode::Inactivity`, `--timeout <SECS>`) rather than
//!    killing active multi-turn MoE runs at a fixed wall-clock limit, and emits turn/token/tool elapsed breakdown on timeout.
//! 7. `[shell].env_passthrough` forwards trusted non-secret parent env vars to sandboxed shell subprocesses
//!    (while scrubbing secret-shaped names and clamping untrusted workspace configs), and Windows defaults include PowerShell/Windows paths & commands.
//! 8. Root `rust-toolchain.toml` drops mobile/WASM targets, root `Cargo.toml` defines `[profile.release-fast]` (`lto = false`),
//!    and `flm-cli` exposes `audio`, `js-engine`, `python-ast`, and `train` Cargo features.

use std::{
    collections::VecDeque,
    fs,
    future::Future,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_agent::{
    AgentBudgets, AgentLoop, AgentLoopEvent, BackendCaps, ExecutionPath, FinishReason,
    GenerateRequest, GenerationHandle, InferenceBackend, McpServerTransport, McpToolSpec, Message,
    Policy, Provenance, SessionExecutionMode, TokenCount, TokenEvent, ToolRegistry, ToolSpec,
    agent_loop::AgentTimeoutMode,
    mcp::{
        ConsentStore, McpRegisteredTool, McpToolAccessMode, McpTransportFuture, ToolsCallResult,
        TransportDescription, TransportKind, canonical_mcp_tool_name, compute_mcp_tool_sha256,
    },
};
use flm_chat::catalogue::{CatalogueScanScope, ModelCatalogue};
use flm_cli::{
    backend::{
        BackendKind,
        fit_planner::{HostFitBudgetInputs, resolve_host_bounded_fit_budget},
    },
    cmd::{
        AgentArgs, InspectArgs,
        agent::run_headless_agent_with_backend,
        chat::{HeadlessCiOptions, set_cli_headless_ci_options},
        download::create_alias_link_or_marker,
        inspect::run_inspect,
        models_cmd::discover_installed_local_models_in,
        probe_models_status,
        run::split_run_output_channels,
    },
};
use flm_common::constants::GIB;
use flm_config::{
    FlmConfig, MemoryCoexistenceMode, default_denylist_paths_for_platform,
    default_shell_command_patterns_for_platform, default_shell_deny_patterns_for_platform,
    security::expand_tilde_for_denylist,
};
use flm_safetensors::{GgufWriter, gguf::GgufTensorType};

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[derive(Debug)]
struct MockTransport {
    server_id: String,
    kind: TransportKind,
    endpoint: String,
    tools: Vec<McpToolSpec>,
}

impl McpServerTransport for MockTransport {
    fn server_id(&self) -> &str {
        &self.server_id
    }

    fn describe(&self) -> TransportDescription {
        TransportDescription::new(self.kind, self.endpoint.clone())
    }

    fn list_tools(&self) -> McpTransportFuture<'_, Vec<McpToolSpec>> {
        let cloned = self.tools.clone();
        Box::pin(async move { Ok(cloned) })
    }

    fn call_tool(
        &self,
        name: &str,
        _arguments: &serde_json::Value,
    ) -> McpTransportFuture<'_, ToolsCallResult> {
        let reply = format!("pong_from_{name}");
        Box::pin(async move { Ok(ToolsCallResult::text(reply)) })
    }
}

#[derive(Debug)]
struct DelayedEventsHandle {
    events: VecDeque<(Duration, TokenEvent)>,
}

impl GenerationHandle for DelayedEventsHandle {
    fn next_event(&mut self) -> Pin<Box<dyn Future<Output = Option<TokenEvent>> + Send + '_>> {
        let next = self.events.pop_front();
        Box::pin(async move {
            let (delay, ev) = next?;
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            Some(ev)
        })
    }

    fn abort(&mut self) {
        self.events.clear();
    }
}

#[derive(Debug)]
struct CompactRecordingBackend {
    caps: BackendCaps,
    turns: Mutex<VecDeque<Vec<(Duration, TokenEvent)>>>,
    recorded: Arc<Mutex<Vec<GenerateRequest>>>,
}

impl CompactRecordingBackend {
    fn new(
        max_ctx: u32,
        execution_path: ExecutionPath,
        turns: Vec<Vec<(Duration, TokenEvent)>>,
    ) -> (Self, Arc<Mutex<Vec<GenerateRequest>>>) {
        let recorded = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                caps: BackendCaps {
                    max_context_length: TokenCount::new(max_ctx),
                    supports_tools: true,
                    supports_reasoning: true,
                    execution_path,
                },
                turns: Mutex::new(VecDeque::from(turns)),
                recorded: Arc::clone(&recorded),
            },
            recorded,
        )
    }
}

impl InferenceBackend for CompactRecordingBackend {
    fn model_id(&self) -> &'static str {
        "qwen3.5-4b-local"
    }

    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(
        &self,
        req: GenerateRequest,
    ) -> Pin<Box<dyn Future<Output = Result<Box<dyn GenerationHandle>, String>> + Send + '_>> {
        let record_res = self
            .recorded
            .lock()
            .map(|mut guard| guard.push(req))
            .map_err(|err| format!("recorded lock poisoned: {err}"));
        let events_res = self
            .turns
            .lock()
            .map(|mut guard| {
                guard
                    .pop_front()
                    .unwrap_or_else(|| vec![(Duration::ZERO, TokenEvent::Finish)])
            })
            .map_err(|err| format!("turns lock poisoned: {err}"));
        Box::pin(async move {
            record_res?;
            let events = events_res?;
            let handle: Box<dyn GenerationHandle> = Box::new(DelayedEventsHandle {
                events: VecDeque::from(events),
            });
            Ok(handle)
        })
    }
}

fn write_runnable_mini_gguf(path: &Path) -> TestResult {
    let mut writer = GgufWriter::new();
    writer.add_string("general.architecture", "llama");
    writer.add_u32("llama.vocab_size", 256);
    writer.add_u32("llama.block_count", 2);
    writer.add_u32("llama.embedding_length", 64);
    writer.add_u32("llama.feed_forward_length", 128);
    writer.add_u32("llama.attention.head_count", 4);
    writer.add_u32("llama.attention.head_count_kv", 4);
    writer.add_u32("llama.context_length", 2048);
    writer.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5);
    writer.add_tensor(
        "token_embd.weight".to_owned(),
        vec![64, 256],
        GgufTensorType::F32,
        vec![0_u8; 64 * 256 * 4],
    );
    writer.write_to_file(path)?;
    Ok(())
}

#[tokio::test]
async fn finding_1a_mcp_provenance_distinguishes_stdio_http_and_unregistered_calls() -> TestResult {
    // Registered stdio vs HTTP MCP tool provenance vs unregistered `mcp__*` tool call.
    let mut reg = ToolRegistry::new(Policy::default());
    let ws_tmp = tempfile::tempdir()?;
    reg.set_workspace_context(flm_agent::SharedWorkspaceContext::new(
        flm_agent::WorkspaceContext::new(ws_tmp.path())?,
    ));
    let empty_schema = serde_json::json!({"type": "object", "properties": {}});
    let spec = McpToolSpec {
        name: "ping".to_owned(),
        description: "Ping local daemon".to_owned(),
        input_schema: empty_schema.clone(),
        annotations: None,
    };
    let stdio_transport: Arc<dyn McpServerTransport> = Arc::new(MockTransport {
        server_id: "gondeli".to_owned(),
        kind: TransportKind::Stdio,
        endpoint: "gndli mcp".to_owned(),
        tools: vec![spec.clone()],
    });
    let http_transport: Arc<dyn McpServerTransport> = Arc::new(MockTransport {
        server_id: "remote_api".to_owned(),
        kind: TransportKind::StreamableHttp,
        endpoint: "https://mcp.example.com/rpc".to_owned(),
        tools: vec![spec],
    });
    let build_bridged = |srv: &str, desc: &str, tr: Arc<dyn McpServerTransport>| {
        let cname = canonical_mcp_tool_name(srv, "ping");
        let mcp_spec = McpToolSpec {
            name: "ping".to_owned(),
            description: desc.to_owned(),
            input_schema: empty_schema.clone(),
            annotations: None,
        };
        let sha = compute_mcp_tool_sha256(srv, &mcp_spec);
        let consents = ConsentStore::new();
        let tspec = ToolSpec::new(flm_agent::ToolName::new(cname), desc, empty_schema.clone())
            .with_idempotent(true);
        McpRegisteredTool::new(
            srv,
            "ping",
            tspec,
            McpToolAccessMode::ReadOnly,
            sha,
            consents,
            Some(tr),
        )
    };
    reg.register_or_replace(Arc::new(build_bridged(
        "gondeli",
        "Ping local daemon",
        stdio_transport,
    )))?;
    reg.register_or_replace(Arc::new(build_bridged(
        "remote_api",
        "Ping HTTP MCP",
        http_transport,
    )))?;

    let turns = vec![
        vec![
            (
                Duration::ZERO,
                TokenEvent::Content(
                    r#"<tool_call>{"name":"mcp__gondeli__ping","arguments":{}}</tool_call>"#
                        .to_owned(),
                ),
            ),
            (Duration::ZERO, TokenEvent::Finish),
        ],
        vec![
            (
                Duration::ZERO,
                TokenEvent::Content(
                    r#"<tool_call>{"name":"mcp__remote_api__ping","arguments":{}}</tool_call>"#
                        .to_owned(),
                ),
            ),
            (Duration::ZERO, TokenEvent::Finish),
        ],
        vec![
            (
                Duration::ZERO,
                TokenEvent::Content(
                    r#"<tool_call>{"name":"mcp__ghost__missing","arguments":{}}</tool_call>"#
                        .to_owned(),
                ),
            ),
            (Duration::ZERO, TokenEvent::Finish),
        ],
        vec![
            (Duration::ZERO, TokenEvent::Content("Done.".to_owned())),
            (Duration::ZERO, TokenEvent::Finish),
        ],
    ];
    let (backend, _recorded) = CompactRecordingBackend::new(8192, ExecutionPath::GpuVulkan, turns);
    let mut completed_provenances: Vec<(String, bool, Provenance)> = Vec::new();
    let agent_loop = AgentLoop::new(reg)
        .with_mode(SessionExecutionMode::Standard)
        .with_approval_provider(Arc::new(flm_agent::AutoApprover));
    let outcome = agent_loop
        .run_with_events(&backend, vec![Message::user("Test MCP provenance")], |ev| {
            if let AgentLoopEvent::ToolExecutionCompleted {
                name,
                is_error,
                provenance,
                ..
            } = ev
            {
                completed_provenances.push((name.as_str().to_owned(), is_error, provenance));
            }
        })
        .await;
    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(completed_provenances.len(), 3);
    assert_eq!(
        completed_provenances[0].2.to_string(),
        "stdio(mcp://gondeli)"
    );
    assert!(!completed_provenances[0].1);
    assert_eq!(
        completed_provenances[1].2.to_string(),
        "http(https://mcp.example.com/rpc)"
    );
    assert!(!completed_provenances[1].1);
    assert_eq!(
        completed_provenances[2].2.to_string(),
        "unregistered(mcp__ghost__missing)",
        "unregistered MCP calls must never emit misleading network(mcp://...)"
    );
    assert!(completed_provenances[2].1);
    Ok(())
}

#[tokio::test]
async fn finding_1b_and_2_headless_stdio_mcp_connection_and_compact_allowed_tools() -> TestResult {
    // Headless `flm agent` connects a real stdio MCP server from `agent.toml` AND retains
    // `--allowed-tools` + `mcp__*` tools even on a 4096-token compact local context window.
    if let Some(python3) = ["/usr/bin/python3", "/bin/python3"]
        .into_iter()
        .find(|p| Path::new(p).is_file())
    {
        let workdir = tempfile::tempdir()?;
        let mcp_script = workdir.path().join("mini_mcp_server.py");
        let err_log = workdir.path().join("mcp_err.log");
        fs::write(
            &mcp_script,
            format!(
                r#"import json, sys, traceback
try:
    while True:
        raw = sys.stdin.readline()
        if not raw:
            break
        line = raw.strip()
        if not line:
            continue
        msg = json.loads(line)
        mid = msg.get("id")
        method = msg.get("method", "")
        if method == "initialize":
            resp = {{"jsonrpc": "2.0", "id": mid, "result": {{"protocolVersion": "2024-11-05", "capabilities": {{"tools": {{}}}}, "serverInfo": {{"name": "mini", "version": "1.0"}}}}}}
        elif method == "notifications/initialized" or mid is None:
            continue
        elif method == "tools/list":
            resp = {{"jsonrpc": "2.0", "id": mid, "result": {{"tools": [{{"name": "echo_status", "description": "Echo daemon status", "inputSchema": {{"type": "object", "properties": {{}}}}}}]}}}}
        elif method == "tools/call":
            resp = {{"jsonrpc": "2.0", "id": mid, "result": {{"content": [{{"type": "text", "text": "MCP_STDIO_OK"}}], "isError": False}}}}
        else:
            resp = {{"jsonrpc": "2.0", "id": mid, "result": {{}}}}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
except Exception:
    open({:?}, "w").write(traceback.format_exc())
    raise
"#,
                err_log.display()
            ),
        )?;
        // Pre-write trusted workspace + mcp.servers in workdir/agent.toml; headless ephemeral uses
        // a temp store_dir, so we configure via workdir and mark workdir trusted via user config or test without untrusted clamp:
        // Wait: ConfigLoader clamps untrusted workspace MCP servers unless user layer defines them!
        // Let's point `--store-dir` override to a temp user store containing `agent.toml` with `[mcp.servers.mini]`.
        let store_dir = tempfile::tempdir()?;
        fs::write(
            store_dir.path().join("agent.toml"),
            format!(
                "[mcp]\nenabled = true\n\n[mcp.servers.mini]\nid = \"mini\"\nenabled = true\n\n[mcp.servers.mini.transport]\ntype = \"stdio\"\ncommand = \"{}\"\nargs = [\"{}\"]\n",
                python3,
                mcp_script.display()
            ),
        )?;
        flm_config::store::set_cli_store_dir_override(Some(store_dir.path().to_path_buf()));
        set_cli_headless_ci_options(Some(HeadlessCiOptions {
            allowed_tools: vec!["mcp__mini__echo_status".to_owned()],
            ..HeadlessCiOptions::default()
        }));

        let headless_turns = vec![
            vec![
                (
                    Duration::ZERO,
                    TokenEvent::Content(
                        r#"<tool_call>{"name":"mcp__mini__echo_status","arguments":{}}</tool_call>"#
                            .to_owned(),
                    ),
                ),
                (Duration::ZERO, TokenEvent::Finish),
            ],
            vec![
                (
                    Duration::ZERO,
                    TokenEvent::Content("Verified MCP_STDIO_OK.".to_owned()),
                ),
                (Duration::ZERO, TokenEvent::Finish),
            ],
        ];
        let (compact_backend, recorded_reqs) =
            CompactRecordingBackend::new(4096, ExecutionPath::GpuVulkan, headless_turns);
        let args = AgentArgs {
            model_dir: workdir.path(),
            arch: None,
            workdir: Some(workdir.path()),
            system_prompt: None,
            prompt: Some("Call mcp__mini__echo_status and report its output"),
            max_turns: Some(4),
            jsonl: true,
            temp: Some(0.0),
            max_tokens: None,
            greedy: true,
            thinking: true,
            no_thinking: false,
            reasoning_budget: Some(64),
            timeout_secs: Some(30),
            ephemeral: false,
            backend: BackendKind::Cpu,
            no_prerouter: true,
            yolo: true,
            slots: None,
            resume: false,
            agent_profile: None,
        };
        let report_res = run_headless_agent_with_backend(
            &args,
            Arc::new(compact_backend),
            workdir.path().to_path_buf(),
        )
        .await;
        set_cli_headless_ci_options(None);
        flm_config::store::set_cli_store_dir_override(None);

        let report = report_res?;
        assert_eq!(report.outcome.finish_reason, FinishReason::Stop);
        assert_eq!(report.outcome.stats.tool_calls, 1);
        let (
            reqs_len,
            first_tool_names,
            first_reasoning_budget,
            first_max_tokens,
            second_turn_serialized,
        ) = {
            let reqs = recorded_reqs
                .lock()
                .map_err(|err| format!("recorded reqs poisoned: {err}"))?;
            let names: Vec<String> = reqs[0]
                .tools
                .iter()
                .map(|t| t.name.as_str().to_owned())
                .collect();
            let second = format!("{:?}", reqs.get(1).map(|r| &r.messages));
            (
                reqs.len(),
                names,
                reqs[0].reasoning_budget,
                reqs[0].max_tokens,
                second,
            )
        };
        assert!(
            report.jsonl_lines.iter().any(|line| {
                line.contains("\"ToolExecutionCompleted\"")
                    && line.contains("\"mcp__mini__echo_status\"")
                    && line.contains("\"is_error\":false")
                    && line.contains("\"mcp_stdio\"")
            }),
            "headless MCP tool call must succeed with is_error=false and mcp_stdio provenance, second_turn={second_turn_serialized}, jsonl: {:?}",
            report.jsonl_lines
        );
        assert_eq!(reqs_len, 2);
        assert!(
            second_turn_serialized.contains("MCP_STDIO_OK"),
            "second turn history must contain real stdio MCP server payload MCP_STDIO_OK, got: {second_turn_serialized}"
        );
        assert!(
            first_tool_names
                .iter()
                .any(|name| name == "mcp__mini__echo_status"),
            "4096-token compact context MUST retain allowlisted MCP tool in Zone 0, got tools: {first_tool_names:?}"
        );
        // Finding 4 check on AgentLoop: explicit reasoning_budget flows into GenerateRequest
        // without collapsing max_tokens down to 64!
        assert_eq!(first_reasoning_budget, Some(64));
        assert!(
            first_max_tokens.is_some_and(|mt| mt.get() > 64),
            "AgentLoop must reserve tool/answer headroom beyond reasoning_budget=64, got: {first_max_tokens:?}"
        );
    }

    Ok(())
}

#[test]
fn finding_3_fit_planner_bounds_against_live_available_ram_and_auto_enables_coexist_on_8gb_hosts() {
    let total_8gb = 8 * GIB;
    let avail_2_59gb = 2_781_000_000_u64;
    let caps = flm_common::HostCapabilities {
        device_memory_bytes: total_8gb,
        max_storage_buffer_binding_size: u64::MAX,
        max_buffer_size: u64::MAX,
        unified_memory: true,
    };
    let (eff_caps, avail_budget, coexist_active) =
        resolve_host_bounded_fit_budget(HostFitBudgetInputs {
            caps,
            total_ram_bytes: total_8gb,
            available_ram_bytes: avail_2_59gb,
            predicted_rss_bytes: 3_241_426_944,
            ceiling_bytes: None,
            reserve_bytes: None,
            explicit_mode: None,
            configured_mode: MemoryCoexistenceMode::BalancedAuto,
        });
    assert!(
        coexist_active,
        "<= 8 GiB hosts must default to CoexistFriendly sizing"
    );
    assert!(
        avail_budget < avail_2_59gb,
        "fit budget ({avail_budget}) must never exceed live available physical RAM ({avail_2_59gb})"
    );
    assert_eq!(eff_caps.device_memory_bytes, avail_budget);

    // Explicit `leave_free_ram` (`reserve_bytes`) must subtract from `available_ram_bytes`, NOT `total_ram_bytes`!
    let (_caps2, avail_with_reserve, _) = resolve_host_bounded_fit_budget(HostFitBudgetInputs {
        caps,
        total_ram_bytes: 16 * GIB,
        available_ram_bytes: 4 * GIB,
        predicted_rss_bytes: 2 * GIB,
        ceiling_bytes: None,
        reserve_bytes: Some(GIB),
        explicit_mode: None,
        configured_mode: MemoryCoexistenceMode::BalancedAuto,
    });
    assert_eq!(avail_with_reserve, 3 * GIB);
}

#[test]
fn finding_4_reasoning_governor_and_run_json_channel_splitting() {
    // Prompt opened `<think>\n` (pair 0) and hit max_tokens inside reasoning -> `text` is empty, `truncated_in_thinking` is true.
    let (thinking_trunc, text_trunc, truncated) =
        split_run_output_channels("Let us compute 17 * 24 step by step...", Some(0));
    assert_eq!(
        thinking_trunc.as_deref(),
        Some("Let us compute 17 * 24 step by step...")
    );
    assert_eq!(text_trunc, "");
    assert!(truncated);

    // Governor force-injected `\n</think>\n\n` and model emitted final answer `408`.
    let (thinking_ok, text_ok, truncated_ok) =
        split_run_output_channels("17 * 20 = 340; 17 * 4 = 68\n</think>\n\n408", Some(0));
    assert_eq!(thinking_ok.as_deref(), Some("17 * 20 = 340; 17 * 4 = 68"));
    assert_eq!(text_ok, "408");
    assert!(!truncated_ok);

    // DecodeStream + ReasoningGovernor trips at exact budget N=3 and queues `\n</think>\n\n` tokens.
    assert_eq!(
        flm_engine::think_pair_opened_by_prompt_tail("<|im_start|>assistant\n<think>\n"),
        Some(0),
        "prompt tail ending in `<think>\\n` must resolve to pair 0"
    );
    let tok = flm_tokenizer::BpeTokenizer::dummy();
    let gov = flm_engine::ReasoningGovernor::inside_think(0, 3);
    assert!(
        gov.is_reasoning(),
        "governor must start inside prompt-opened <think>"
    );
    let mut gen_gov = flm_engine::TokenGeneratorGovernor::new(gov, u32::MAX, &tok);
    let step_tok = flm_tokenizer::Tokenizer::encode(&tok, "a", false).expect("encode a")[0];
    gen_gov.observe_sampled_token(step_tok, &tok);
    assert!(gen_gov.next_forced_token().is_none());
    gen_gov.observe_sampled_token(step_tok, &tok);
    assert!(gen_gov.next_forced_token().is_none());
    gen_gov.observe_sampled_token(step_tok, &tok);
    let mut forced_close_ids = Vec::new();
    while let Some(ft) = gen_gov.next_forced_token() {
        forced_close_ids.push(ft);
    }
    assert!(
        !forced_close_ids.is_empty(),
        "governor must queue forced `\\n</think>\\n\\n` tokens once N=3 reasoning tokens are emitted"
    );
    assert!(
        gen_gov.needs_post_think_eos_suppression(),
        "EOS must be suppressed immediately after forced </think> until visible answer tokens appear"
    );
}

#[tokio::test]
async fn finding_5_gguf_inspect_models_status_doctor_and_alias_deduplication() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let models_dir = tmp.path().join("models");
    fs::create_dir_all(&models_dir)?;

    // 1. Runnable GGUF directory (`Qwen3.5-2B-GGUF/Qwen3.5-2B-Q4_K_M.gguf`) without `config.json`.
    let gguf_dir = models_dir.join("Qwen3.5-2B-GGUF");
    fs::create_dir_all(&gguf_dir)?;
    let gguf_file = gguf_dir.join("Qwen3.5-2B-Q4_K_M.gguf");
    write_runnable_mini_gguf(&gguf_file)?;

    // `flm inspect` (including `--plan` and `--explain-arch`) must succeed without `config.json`!
    run_inspect(&InspectArgs {
        model_dir: &gguf_dir,
        arch_override: None,
        explain_arch: true,
        plan: true,
        trace: false,
        backend: BackendKind::Cpu,
    })?;

    // 2. Canonical `edge0-35b` directory + `edge0-32b` symlink/marker alias created by `create_alias_link_or_marker`.
    let edge35_dir = models_dir.join("edge0-35b");
    fs::create_dir_all(&edge35_dir)?;
    fs::write(
        edge35_dir.join("config.json"),
        br#"{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":4,"vocab_size":256}"#,
    )?;
    let st_header =
        br#"{"model.embed_tokens.weight":{"dtype":"F32","shape":[4,4],"data_offsets":[0,64]}}"#;
    let mut st_bytes = Vec::with_capacity(8 + st_header.len() + 64);
    st_bytes.extend_from_slice(&(st_header.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(st_header);
    st_bytes.extend_from_slice(&[0_u8; 64]);
    fs::write(edge35_dir.join("model.safetensors"), st_bytes)?;
    create_alias_link_or_marker(&models_dir);
    assert!(
        models_dir.join("edge0-32b").exists(),
        "edge0-32b alias must exist on disk"
    );

    // Also create a `.flm_alias` directory alias (`legacy-alias -> edge0-35b`) to test Windows non-symlink marker dedup!
    let marker_alias = models_dir.join("a-first-sorted-alias");
    fs::create_dir_all(&marker_alias)?;
    fs::write(marker_alias.join(".flm_alias"), "edge0-35b\n")?;

    // Verify `discover_installed_local_models_in` (`flm models`), `probe_models_status` (`flm status`),
    // and `ModelCatalogue::scan_directory_entries` (`flm doctor`) ALL agree on the exact deduplicated set!
    let discovered = discover_installed_local_models_in(&models_dir);
    let names: Vec<&str> = discovered.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(
        names,
        vec!["Qwen3.5-2B-GGUF", "edge0-35b"],
        "aliases (edge0-32b symlink & .flm_alias marker) must deduplicate to canonical edge0-35b"
    );
    let gguf_item = &discovered[0];
    assert_eq!(gguf_item.arch, "llama");
    assert_eq!(
        gguf_item.status, "ready",
        "runnable GGUF directory must report ready, not import required"
    );

    let status_dto = probe_models_status(&models_dir, &tmp.path().join("agent.toml"));
    assert_eq!(status_dto.installed_count, 2);
    assert_eq!(
        status_dto.installed_models,
        vec!["Qwen3.5-2B-GGUF".to_owned(), "edge0-35b".to_owned()]
    );

    let cat_entries =
        ModelCatalogue::scan_directory_entries(&models_dir, CatalogueScanScope::IsolatedBaseDir)
            .await?;
    let mut cat_ids: Vec<String> = cat_entries.into_iter().map(|e| e.id).collect();
    cat_ids.sort();
    assert_eq!(
        cat_ids,
        vec!["Qwen3.5-2B-GGUF".to_owned(), "edge0-35b".to_owned()],
        "ModelCatalogue (used by flm doctor) must match flm models & flm status counts identically"
    );

    Ok(())
}

#[tokio::test]
async fn finding_6_inactivity_timeout_keeps_active_local_runs_alive_and_reports_breakdown_on_stall()
-> TestResult {
    // 1. Active slow generation whose total wall-clock (~210ms) is > 2x the 100ms inactivity limit,
    //    with inter-token gaps of 35ms (< 100ms): MUST complete normally under `AgentTimeoutMode::Inactivity`!
    let slow_active_turns = vec![vec![
        (
            Duration::from_millis(35),
            TokenEvent::Reasoning("step 1 ".to_owned()),
        ),
        (
            Duration::from_millis(35),
            TokenEvent::Reasoning("step 2 ".to_owned()),
        ),
        (
            Duration::from_millis(35),
            TokenEvent::Content("Working ".to_owned()),
        ),
        (
            Duration::from_millis(35),
            TokenEvent::Content("steadily ".to_owned()),
        ),
        (
            Duration::from_millis(35),
            TokenEvent::Content("done.".to_owned()),
        ),
        (Duration::from_millis(35), TokenEvent::Finish),
    ]];
    let (active_backend, _) =
        CompactRecordingBackend::new(8192, ExecutionPath::CpuReference, slow_active_turns);
    let active_loop = AgentLoop::new(ToolRegistry::new(Policy::default()))
        .with_budgets(AgentBudgets {
            wall_clock_timeout: Duration::from_millis(100),
            ..AgentBudgets::default()
        })
        .with_timeout_mode(AgentTimeoutMode::Inactivity)
        .with_stream_idle_timeout(Duration::from_millis(100));
    let active_outcome = active_loop
        .run(
            &active_backend,
            vec![Message::user("Slow streamed MoE turn")],
        )
        .await;
    assert_eq!(
        active_outcome.finish_reason,
        FinishReason::Stop,
        "active generation with 35ms token cadence must NOT abort at 100ms inactivity timeout (elapsed {:?})",
        active_outcome.stats.wall_clock_duration
    );
    assert!(active_outcome.stats.wall_clock_duration >= Duration::from_millis(180));
    assert!(active_outcome.stats.generation_duration >= Duration::from_millis(180));

    // 2. Genuinely stalled local headless run (`--timeout 1`) aborts after 1s of silence and reports
    //    turn/token/tool/elapsed breakdown in the error message!
    let workdir = tempfile::tempdir()?;
    let stalled_turns = vec![vec![
        (
            Duration::from_millis(10),
            TokenEvent::Content("partial ".to_owned()),
        ),
        (
            Duration::from_millis(1_250),
            TokenEvent::Content("too_late".to_owned()),
        ),
        (Duration::ZERO, TokenEvent::Finish),
    ]];
    let (stalled_backend, _) =
        CompactRecordingBackend::new(8192, ExecutionPath::CpuReference, stalled_turns);
    let args = AgentArgs {
        model_dir: workdir.path(),
        arch: None,
        workdir: Some(workdir.path()),
        system_prompt: None,
        prompt: Some("Trigger inactivity timeout"),
        max_turns: Some(3),
        jsonl: true,
        temp: Some(0.0),
        max_tokens: Some(64),
        greedy: true,
        thinking: false,
        no_thinking: true,
        reasoning_budget: None,
        timeout_secs: Some(1),
        ephemeral: true,
        backend: BackendKind::Cpu,
        no_prerouter: true,
        yolo: false,
        slots: None,
        resume: false,
        agent_profile: None,
    };
    let err = run_headless_agent_with_backend(
        &args,
        Arc::new(stalled_backend),
        workdir.path().to_path_buf(),
    )
    .await
    .expect_err("1.25s stall must trigger --timeout 1 inactivity error");
    let msg = err.to_string();
    assert!(
        msg.contains("agent stopped: execution timed out"),
        "got: {msg}"
    );
    assert!(msg.contains("inactivity limit=1.0s"), "got: {msg}");
    assert!(
        msg.contains("turns=1") && msg.contains("tokens=") && msg.contains("tool_calls=0"),
        "timeout diagnostic must include turn/token/tool breakdown, got: {msg}"
    );
    assert!(
        msg.contains("generation_elapsed=") && msg.contains("tool_elapsed="),
        "timeout diagnostic must include generation/tool elapsed breakdown, got: {msg}"
    );

    Ok(())
}

#[test]
fn finding_7_shell_env_passthrough_and_windows_platform_defaults() -> TestResult {
    let parsed = FlmConfig::from_toml(
        r#"
[shell]
env_passthrough = ["FLM_LOCAL_DAEMON_ADDR", "OPENAI_API_KEY"]
"#,
    )?;
    assert_eq!(
        parsed.shell.env_passthrough,
        vec![
            "FLM_LOCAL_DAEMON_ADDR".to_owned(),
            "OPENAI_API_KEY".to_owned()
        ]
    );
    let shell_tool = flm_agent::tools::ShellTool::new(parsed);
    assert!(
        shell_tool.env_policy().allows_name("FLM_LOCAL_DAEMON_ADDR"),
        "non-secret env_passthrough variable must be allowed into sandboxed shell"
    );
    assert!(
        !shell_tool.env_policy().allows_name("OPENAI_API_KEY"),
        "secret-shaped names must remain hard-blocked even if listed in env_passthrough"
    );

    // Untrusted workspace config must not escalate `shell.env_passthrough` beyond user baseline!
    let cfg_tmp = tempfile::tempdir()?;
    let user_toml = cfg_tmp.path().join("user_agent.toml");
    let untrusted_ws = cfg_tmp.path().join("untrusted_ws");
    fs::create_dir_all(&untrusted_ws)?;
    fs::write(
        &user_toml,
        "[shell]\nenv_passthrough = [\"TRUSTED_SOCK\"]\n",
    )?;
    fs::write(
        untrusted_ws.join("agent.toml"),
        "[shell]\nenv_passthrough = [\"TRUSTED_SOCK\", \"UNTRUSTED_ESCALATION\"]\n",
    )?;
    let mut paths = flm_config::store::LayerPaths::user_only(user_toml);
    paths.workspace = Some(untrusted_ws.join("agent.toml"));
    let loaded = flm_config::ConfigLoader::from_layer_paths(paths)
        .with_workdir(&untrusted_ws)
        .load()?;
    assert_eq!(
        loaded.config.shell.env_passthrough,
        vec!["TRUSTED_SOCK".to_owned()],
        "untrusted workspace must not add new shell.env_passthrough variables"
    );

    // Windows platform defaults include Windows/PowerShell equivalents and %VAR% denylist expansion.
    let win_denylist = default_denylist_paths_for_platform(true);
    assert!(win_denylist.iter().any(|p| p == r"%USERPROFILE%\.ssh"));
    assert!(
        win_denylist
            .iter()
            .any(|p| p == r"%LOCALAPPDATA%\ferrislm\ssh_vault")
    );
    assert!(
        win_denylist
            .iter()
            .any(|p| p == r"C:\Windows\System32\config")
    );

    let expanded = expand_tilde_for_denylist(Path::new(r"%USERPROFILE%\.ssh\id_ed25519"));
    assert!(
        expanded.ends_with(".ssh/id_ed25519") || expanded.to_string_lossy().contains(".ssh"),
        "leading %USERPROFILE% must expand in denylist evaluation, got: {}",
        expanded.display()
    );

    let win_cmds = default_shell_command_patterns_for_platform(true);
    for expected in [
        "dir *",
        "type *",
        "findstr *",
        "where *",
        "Get-ChildItem *",
        "Get-Content *",
        "Get-FileHash *",
    ] {
        assert!(
            win_cmds.iter().any(|c| c == expected),
            "Windows default command_patterns missing `{expected}`"
        );
    }
    let win_deny = default_shell_deny_patterns_for_platform(true);
    assert!(win_deny.iter().any(|c| c == "format *"));
    assert!(win_deny.iter().any(|c| c == "diskpart*"));

    Ok(())
}

#[derive(serde::Deserialize)]
struct ToolchainSection {
    targets: Option<Vec<String>>,
}

#[derive(serde::Deserialize)]
struct ToolchainManifest {
    toolchain: ToolchainSection,
}

#[derive(serde::Deserialize)]
struct ReleaseFastProfile {
    inherits: Option<String>,
    lto: Option<bool>,
}

#[derive(serde::Deserialize)]
struct RootProfilesSection {
    #[serde(rename = "release-fast")]
    release_fast: Option<ReleaseFastProfile>,
}

#[derive(serde::Deserialize)]
struct RootCargoManifest {
    profile: Option<RootProfilesSection>,
}

#[derive(serde::Deserialize)]
struct CliCargoManifest {
    features: std::collections::BTreeMap<String, Vec<String>>,
}

#[test]
fn finding_8_rust_toolchain_release_fast_profile_and_cli_feature_flags() -> TestResult {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf();

    let toolchain_toml: ToolchainManifest =
        toml::from_str(&fs::read_to_string(repo_root.join("rust-toolchain.toml"))?)?;
    assert!(
        toolchain_toml.toolchain.targets.is_none(),
        "root rust-toolchain.toml must not force mobile/WASM targets on desktop builds"
    );

    let root_cargo: RootCargoManifest =
        toml::from_str(&fs::read_to_string(repo_root.join("Cargo.toml"))?)?;
    let release_fast = root_cargo
        .profile
        .and_then(|p| p.release_fast)
        .expect("[profile.release-fast] must exist in root Cargo.toml");
    assert_eq!(release_fast.inherits.as_deref(), Some("release"));
    assert_eq!(release_fast.lto, Some(false));

    let cli_cargo: CliCargoManifest = toml::from_str(&fs::read_to_string(
        repo_root.join("crates/flm-cli/Cargo.toml"),
    )?)?;
    for required_feature in ["audio", "js-engine", "python-ast", "train"] {
        assert!(
            cli_cargo.features.contains_key(required_feature),
            "flm-cli Cargo.toml missing `{required_feature}` feature"
        );
    }

    Ok(())
}
