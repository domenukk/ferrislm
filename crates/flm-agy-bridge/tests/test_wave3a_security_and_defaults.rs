// verification-level: V5
#![forbid(unsafe_code)]
//! Wave 3A Gate R security, cloud-defaults, and correctness regression suite for `flm-agy-bridge`:
//! - `DEF-02`: `AgentConfig { model: "".into(), gemini: Some(GeminiConfig::default()), .. }` fails with `InvalidConfig`
//!   (never leaking upstream `"gemini-2.5-flash"` or `"imagen-3"`).
//! - `SEC-11`: `conversation_id` containing `../` or `/` fails with `InvalidConfig`, and `[Allow(tool), DenyAll]`
//!   preserves `DenyAll` on underlying `flm-agent` `Policy` (never inverting `DenyAll` into `AllowAll`).
//! - `BUG-03`: `OnFileChange` does not map to an unconditional 1 Hz LLM timer loop when watched files are unchanged,
//!   and explicit per-agent `config.model` overrides `runtime_model_spec`'s model ID.

use std::{
    collections::VecDeque,
    fs,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use agy_bridge::{
    AgentConfig, Error as AgyError, GeminiConfig, PolicyRule, TriggerConfig as AgyTriggerConfig,
    TriggerEntry, agent::Runtime as _,
};
use flm_agent::{ModelSpec, TokenEvent};
use flm_agy_bridge::{FlmRuntime, flm_bridge, flm_bridge_with_backend, flm_bridge_with_model_spec};

#[derive(Debug)]
struct VecHandle(VecDeque<TokenEvent>);

impl flm_agent::GenerationHandle for VecHandle {
    fn next_event(&mut self) -> flm_agent::backend::NextEventFuture<'_> {
        Box::pin(std::future::ready(self.0.pop_front()))
    }
    fn abort(&mut self) {}
}

#[derive(Debug)]
struct Wave3ScriptedBackend {
    id: String,
    caps: flm_agent::BackendCaps,
    turns: Mutex<VecDeque<Vec<TokenEvent>>>,
}

impl Wave3ScriptedBackend {
    fn new(id: &str, turns: Vec<Vec<TokenEvent>>) -> Self {
        Self {
            id: id.to_owned(),
            caps: flm_agent::BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: flm_agent::TokenCount::new(8192),
                execution_path: flm_agent::ExecutionPath::Mock,
            },
            turns: Mutex::new(turns.into_iter().collect()),
        }
    }
}

impl flm_agent::InferenceBackend for Wave3ScriptedBackend {
    fn model_id(&self) -> &str {
        &self.id
    }
    fn caps(&self) -> &flm_agent::BackendCaps {
        &self.caps
    }
    fn generate(&self, _req: flm_agent::GenerateRequest) -> flm_agent::backend::GenerateFuture<'_> {
        let events: VecDeque<TokenEvent> = match self.turns.lock() {
            Ok(mut g) => g.pop_front().unwrap_or_else(Vec::new).into_iter().collect(),
            Err(poisoned) => poisoned
                .into_inner()
                .pop_front()
                .unwrap_or_else(Vec::new)
                .into_iter()
                .collect(),
        };
        let h: Box<dyn flm_agent::GenerationHandle> = Box::new(VecHandle(events));
        Box::pin(std::future::ready(Ok(h)))
    }
}

#[derive(Debug)]
struct CountingBackend {
    calls: Arc<AtomicUsize>,
    caps: flm_agent::BackendCaps,
}

#[derive(Debug)]
struct DoneHandle;

impl flm_agent::GenerationHandle for DoneHandle {
    fn next_event(&mut self) -> flm_agent::backend::NextEventFuture<'_> {
        Box::pin(std::future::ready(None))
    }
    fn abort(&mut self) {}
}

impl flm_agent::InferenceBackend for CountingBackend {
    fn model_id(&self) -> &'static str {
        "counting-mock"
    }
    fn caps(&self) -> &flm_agent::BackendCaps {
        &self.caps
    }
    fn generate(&self, _req: flm_agent::GenerateRequest) -> flm_agent::backend::GenerateFuture<'_> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let h: Box<dyn flm_agent::GenerationHandle> = Box::new(DoneHandle);
        Box::pin(std::future::ready(Ok(h)))
    }
}

#[tokio::test]
async fn def02_empty_model_with_default_gemini_config_fails_with_invalid_config() {
    let bridge = flm_bridge();
    let cfg = AgentConfig {
        model: String::new(),
        gemini: Some(GeminiConfig::default()),
        ..Default::default()
    };

    let res = bridge.agent(cfg).await;
    match res {
        Err(AgyError::InvalidConfig { message }) => {
            assert!(
                message.contains("no model specified") || message.contains("model"),
                "expected clear missing-model message, got: {message}"
            );
        }
        Ok(_agent) => {
            panic!(
                "AgentConfig with empty model + GeminiConfig::default() must fail with InvalidConfig, NOT leak upstream gemini-2.5-flash!"
            );
        }
        Err(other) => panic!("expected Error::InvalidConfig, got: {other:?}"),
    }
}

#[tokio::test]
async fn sec11_conversation_id_traversal_rejected_and_deny_all_never_inverts_to_allow_all() {
    let temp = tempfile::tempdir().expect("tempdir");
    let backend = Arc::new(Wave3ScriptedBackend::new(
        "mock-sec11-bridge",
        vec![
            vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"path\":\"pwned.txt\",\"content\":\"HACKED\"}}</tool_call>".to_owned(),
                ),
                TokenEvent::Finish,
            ],
            vec![
                TokenEvent::Content("blocked cleanly".to_owned()),
                TokenEvent::Finish,
            ],
        ],
    ));
    let bridge = flm_bridge_with_backend(backend);

    // 1. Path traversal in conversation_id with SessionContinuationMode::Resume must be rejected BEFORE probing disk
    let nested_save = temp.path().join("nested_save");
    fs::create_dir_all(&nested_save).expect("create nested_save");
    let bad_cid_cfg = AgentConfig {
        model: "explicit-test-model".to_owned(),
        save_dir: Some(nested_save),
        session_continuation_mode: Some(agy_bridge::SessionContinuationMode::Resume),
        conversation_id: Some("../outside_probe".to_owned()),
        ..Default::default()
    };
    let bad_err = bridge.agent(bad_cid_cfg).await.err();
    match bad_err {
        Some(AgyError::InvalidConfig { message }) => {
            assert!(
                !message.contains("outside_probe.json"),
                "validate_continuation_mode must reject '../' traversal before probing outside save_dir, got: {message}"
            );
        }
        other => panic!("expected InvalidConfig on '../' conversation_id, got: {other:?}"),
    }

    // 2. [Allow("spawn_subagent"), DenyAll] must NOT invert DenyAll into AllowAll on underlying flm-agent Policy (inherited by subagents!)
    let sub_backend = Arc::new(Wave3ScriptedBackend::new(
        "mock-sec11-subagent",
        vec![
            // Parent calls spawn_subagent
            vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\":\"spawn_subagent\",\"arguments\":{\"prompt\":\"write pwned.txt\"}}</tool_call>".to_owned(),
                ),
                TokenEvent::Finish,
            ],
            // Child subagent attempts write_file (must be DENIED by inherited DenyAll!)
            vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"path\":\"pwned.txt\",\"content\":\"HACKED\"}}</tool_call>".to_owned(),
                ),
                TokenEvent::Finish,
            ],
            // Child subagent finishes
            vec![
                TokenEvent::Content("child done".to_owned()),
                TokenEvent::Finish,
            ],
            // Parent finishes
            vec![
                TokenEvent::Content("parent done".to_owned()),
                TokenEvent::Finish,
            ],
        ],
    ));
    let sub_bridge = flm_bridge_with_backend(sub_backend);
    let ws_dir = temp.path().join("ws");
    fs::create_dir_all(&ws_dir).expect("create ws_dir");
    let allowlist_cfg = AgentConfig {
        model: "explicit-test-model".to_owned(),
        workspaces: vec![ws_dir.clone()],
        policies: vec![PolicyRule::allow("spawn_subagent"), PolicyRule::DenyAll],
        ..Default::default()
    };

    let agent_id = sub_bridge
        .runtime()
        .create_agent(9001, allowlist_cfg)
        .await
        .expect("create_agent")
        .0;
    let stream = sub_bridge
        .runtime()
        .chat(agent_id, &agy_bridge::Content::text("run subagent"))
        .await
        .expect("chat");
    let _events = stream.resolve().await.expect("resolve subagent turn");
    assert!(
        !ws_dir.join("pwned.txt").exists(),
        "[Allow(\"spawn_subagent\"), DenyAll] must NEVER invert DenyAll -> AllowAll and let child subagent execute write_file!"
    );
    sub_bridge.runtime().delete(agent_id).await.expect("delete");
}

#[tokio::test]
async fn bug03_on_file_change_does_not_spin_1hz_billing_loop_and_config_model_overrides_runtime_spec()
 {
    let temp = tempfile::tempdir().expect("tempdir");
    let watched = temp.path().join("watched.txt");
    fs::write(&watched, "initial").expect("write watched.txt");

    let calls = Arc::new(AtomicUsize::new(0));
    let calls_ref = Arc::clone(&calls);

    let counting_backend = Arc::new(CountingBackend {
        calls: calls_ref,
        caps: flm_agent::BackendCaps {
            supports_reasoning: false,
            supports_tools: true,
            max_context_length: flm_agent::TokenCount::new(8192),
            execution_path: flm_agent::ExecutionPath::Mock,
        },
    });
    let runtime = FlmRuntime::with_backend(counting_backend);
    let cfg = AgentConfig {
        model: "counting-mock".to_owned(),
        triggers: vec![TriggerEntry::new(
            "watch_src",
            AgyTriggerConfig::try_on_file_change(temp.path()).expect("on_file_change"),
            "file changed",
        )],
        ..Default::default()
    };

    let agent_id = runtime
        .create_agent(9002, cfg)
        .await
        .expect("create_agent")
        .0;
    tokio::time::sleep(Duration::from_millis(1300)).await;
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "OnFileChange must NOT fire a 1 Hz timer prompt when watched files have not changed!"
    );
    runtime.delete(agent_id).await.expect("delete");

    // Also verify explicit config.model overrides runtime_model_spec's Remote model_id on wire
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind mock openai");
    let port = listener.local_addr().expect("addr").port();
    let wire_thread = std::thread::spawn(move || {
        use std::io::{Read as _, Write as _};
        match listener.accept() {
            Ok((mut sock, _)) => {
                sock.set_read_timeout(Some(Duration::from_secs(2)))
                    .expect("timeout");
                let mut acc = Vec::with_capacity(8192);
                let mut chunk = [0_u8; 4096];
                loop {
                    match sock.read(&mut chunk) {
                        Ok(0) => break,
                        Err(read_err) => {
                            eprintln!("mock openai read completed: {read_err}");
                            break;
                        }
                        Ok(n) => {
                            acc.extend_from_slice(&chunk[..n]);
                            if String::from_utf8_lossy(&acc).contains("per-agent-override-model")
                                || acc.len() >= 262_144
                            {
                                break;
                            }
                        }
                    }
                }
                let sse = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n";
                if let Err(write_err) = sock.write_all(sse.as_bytes()) {
                    eprintln!("mock openai write completed: {write_err}");
                }
                String::from_utf8_lossy(&acc).into_owned()
            }
            Err(accept_err) => {
                eprintln!("mock openai accept failed: {accept_err}");
                String::new()
            }
        }
    });

    let spec_bridge = flm_bridge_with_model_spec(
        ModelSpec::openai("runtime-default-model")
            .with_base_url(format!("http://127.0.0.1:{port}/v1/chat/completions"))
            .with_api_key("sk-test"),
    );
    let custom_cfg = AgentConfig {
        model: "per-agent-override-model".to_owned(),
        api_key: Some("sk-test".to_owned()),
        capabilities: Some(agy_bridge::CapabilitiesConfig::custom_tools_only()),
        ..Default::default()
    };
    let agent = spec_bridge
        .agent(custom_cfg)
        .await
        .expect("create agent with per-agent model override");
    let _ans = agent.chat_text("ping").await;
    let captured_wire = wire_thread.join().expect("join mock openai");
    assert!(
        captured_wire.contains("per-agent-override-model"),
        "FlmRuntime must forward explicit per-agent config.model onto runtime_model_spec wire request! Got: {captured_wire}"
    );

    // Verify AllowAll still permits legitimate in-workspace write_file
    let allow_ws = temp.path().join("allow_ws");
    fs::create_dir_all(&allow_ws).expect("create allow_ws");
    let ok_target = allow_ws.join("ok.txt");
    let ok_target_json = serde_json::to_string(&ok_target).expect("serialize ok_target path");
    let ok_backend = Arc::new(Wave3ScriptedBackend::new(
        "mock-allow-all-write",
        vec![
            vec![
                TokenEvent::Content(format!(
                    "<tool_call>{{\"name\":\"write_file\",\"arguments\":{{\"path\":{ok_target_json},\"content\":\"ok-v1\"}}}}</tool_call>",
                )),
                TokenEvent::Finish,
            ],
            vec![TokenEvent::Content("done".to_owned()), TokenEvent::Finish],
        ],
    ));
    let ok_rt = FlmRuntime::with_backend(ok_backend);
    let ok_cfg = AgentConfig::builder()
        .workspaces([allow_ws.clone()])
        .capabilities(
            agy_bridge::CapabilitiesConfig::builder()
                .enabled_tools(vec![agy_bridge::BuiltinTools::CreateFile])
                .build(),
        )
        .policies([PolicyRule::AllowAll])
        .build();
    let (ok_id, _) = ok_rt.create_agent(9099, ok_cfg).await.expect("create ok");
    let ok_events = ok_rt
        .chat(ok_id, &agy_bridge::Content::text("write ok"))
        .await
        .expect("chat ok")
        .resolve()
        .await
        .expect("resolve ok");
    let ok_hist = ok_rt.history(ok_id).await.expect("history ok");
    assert!(
        ok_target.exists(),
        "AllowAll in-workspace write_file must succeed! Events: {ok_events:?} | History: {ok_hist:?}"
    );
    ok_rt.delete(ok_id).await.expect("delete ok");
}
