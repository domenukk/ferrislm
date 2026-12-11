// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `flm_chat::sdk` verifying that callers can define and load both:
//! 1. Local on-disk model checkpoints (`ModelSpec::local_path`) and cached Hub models
//!    (`ModelSpec::hub`) directly in code via `flm_chat::sdk::Agent::builder()` and
//!    `ChatApp::from_model_spec`.
//! 2. Remote SSE endpoints (`ModelSpec::openai_compatible`, `ModelSpec::gemini`) directly in code
//!    via `ChatApp::from_model_spec` and `flm_chat::sdk::Agent::builder()`.
#![cfg(test)]

use std::{error::Error, path::Path};

use flm_chat::{
    ChatApp, ChatConfig, ChatEvent, PresetId, UserInput,
    sdk::{
        Agent, CapabilitiesConfig, ComputeDevicePreference, ModelSpec,
        install_default_model_loader, llm_tool, prelude::*,
    },
};
use flm_testkit::{
    TinyBailingSpec,
    tiny_tokenizer::{TINY_MODEL_VOCAB_SIZE, write_tiny_tokenizer},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::{TcpListener, TcpStream},
};

/// Reads one HTTP request, headers and `Content-Length` body, so the mock never closes a socket
/// with unread request bytes: the kernel would answer with a reset that the client retries.
async fn read_http_request(reader: &mut BufReader<TcpStream>) {
    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line).await {
            Ok(0) => return,
            Ok(_) if line.trim().is_empty() => break,
            Ok(_) => {
                if let Some((name, value)) = line.split_once(':')
                    && name.trim().eq_ignore_ascii_case("content-length")
                {
                    content_length = value.trim().parse().unwrap_or(0);
                }
            }
            Err(err) => {
                tracing::trace!(error = %err, "mock read_line failed");
                return;
            }
        }
    }
    let mut body = vec![0_u8; content_length];
    if let Err(err) = reader.read_exact(&mut body).await {
        tracing::trace!(error = %err, "mock request body read failed");
    }
}

/// Strongly-typed response for `check_status`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct CheckStatusResponse {
    /// Subsystem health status message.
    output: String,
}

/// Inspect workspace status for the embedded SDK test.
#[llm_tool(effect = "read_only", sanitize)]
async fn check_status(
    /// Subsystem name.
    subsystem: String,
) -> Result<CheckStatusResponse, ToolError> {
    Ok(CheckStatusResponse {
        output: format!("subsystem '{subsystem}' is healthy"),
    })
}

fn create_tiny_checkpoint_dir(model_dir: &Path) -> Result<(), Box<dyn Error>> {
    let spec = TinyBailingSpec {
        num_layers: 2,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        vocab_size: TINY_MODEL_VOCAB_SIZE,
        ..TinyBailingSpec::default()
    };
    spec.create_in_dir(model_dir)?;
    let config_path = model_dir.join("config.json");
    let config_str = std::fs::read_to_string(&config_path)?;
    let updated_config = config_str.replace(
        r#""max_position_embeddings": 512"#,
        r#""max_position_embeddings": 65536"#,
    );
    std::fs::write(&config_path, updated_config)?;
    write_tiny_tokenizer(model_dir, spec.vocab_size)?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_define_and_load_local_and_hub_models_in_code() -> Result<(), Box<dyn Error>> {
    install_default_model_loader();

    let temp = tempfile::tempdir()?;
    let models_cache = temp.path().join("models_cache");
    let local_model_dir = models_cache.join("edge0-8b");
    create_tiny_checkpoint_dir(&local_model_dir)?;

    // 1. Load local weights from an explicit directory path in code via `Agent::builder()`
    let local_spec = ModelSpec::local_path(&local_model_dir)
        .with_device(ComputeDevicePreference::Cpu)
        .with_context_length(4096)
        .with_max_output_tokens(4);

    let agent = Agent::builder()
        .model_spec(local_spec)
        .system_instructions("Hi.")
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .max_steps(1)
        .token_budget(4)
        .await?;

    assert_eq!(agent.active_model_id(), "edge0-8b");
    let reply = agent.chat_text("Hi").await?;
    assert!(
        !reply.is_empty(),
        "expected non-empty reply from local CPU model"
    );
    agent.shutdown().await?;

    // 2. Load from cached Hugging Face Hub alias in code (`ModelSpec::hub("edge0-8b")`)
    let hub_spec = ModelSpec::hub("edge0-8b")
        .with_cache_dir(&models_cache)
        .with_device(ComputeDevicePreference::Cpu)
        .with_max_output_tokens(4);

    let mut chat_cfg = ChatConfig::new(temp.path().join("chat_store_local"));
    chat_cfg.auto_title = false;
    chat_cfg.max_turn_tokens = Some(4);

    let app = ChatApp::from_model_spec(chat_cfg, hub_spec).await?;
    let mut concise_preset = flm_chat::Preset::default_assistant();
    concise_preset.system_prompt = "Hi.".to_owned();
    concise_preset.max_tokens = Some(4);
    concise_preset.thinking_mode = flm_chat::ThinkingMode::Off;
    concise_preset.enabled_tools.clear();
    app.presets().write().await.register(concise_preset);

    let conv_id = app.create(PresetId::assistant()).await?;
    let mut stream = app.send(conv_id.clone(), UserInput::text("Hi")).await?;
    let mut saw_done = false;
    while let Some(ev) = stream.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            saw_done = true;
            break;
        }
    }
    assert!(
        saw_done,
        "expected ChatEvent::Done from local ChatApp::from_model_spec"
    );
    Ok(())
}

#[tokio::test]
async fn test_chat_app_from_remote_model_spec_in_code() -> Result<(), Box<dyn Error>> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;

    tokio::spawn(async move {
        match listener.accept().await {
            Ok((stream, _)) => {
                let mut reader = BufReader::new(stream);
                read_http_request(&mut reader).await;
                let mut stream = reader.into_inner();
                let resp = concat!(
                    "HTTP/1.1 200 OK\r\n",
                    "Content-Type: text/event-stream\r\n",
                    "Cache-Control: no-cache\r\n",
                    "Connection: close\r\n\r\n",
                    "data: {\"choices\":[{\"delta\":{\"content\":\"Remote model defined in code works!\"}}]}\n\n",
                    "data: [DONE]\n\n"
                );
                if let Err(err) = stream.write_all(resp.as_bytes()).await {
                    tracing::trace!(error = %err, "mock remote write failed");
                }
                if let Err(err) = stream.flush().await {
                    tracing::trace!(error = %err, "mock remote flush failed");
                }
            }
            Err(err) => {
                tracing::trace!(error = %err, "mock remote accept failed");
            }
        }
    });

    let temp = tempfile::tempdir()?;
    let mut chat_cfg = ChatConfig::new(temp.path().join("chat_store_remote"));
    chat_cfg.auto_title = false;

    let remote_spec = ModelSpec::openai_compatible(format!("http://{addr}/v1"), "remote-edge0-35b")
        .with_api_key("sk-test-remote");

    let app = ChatApp::from_model_spec(chat_cfg, remote_spec.clone()).await?;
    let conv_id = app.create(PresetId::assistant()).await?;
    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Hello remote"))
        .await?;

    let mut deltas = String::new();
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::Delta { text } => deltas.push_str(&text),
            ChatEvent::Done { .. } => break,
            _ => {}
        }
    }
    assert_eq!(deltas, "Remote model defined in code works!");

    let check_agent = Agent::builder()
        .model_spec(remote_spec)
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .tool(CheckStatus)
        .await?;
    assert_eq!(check_agent.available_tool_names(), vec!["check_status"]);
    check_agent.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn test_chat_app_multiturn_agentic_tool_loop_and_branching() -> Result<(), Box<dyn Error>> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;

    let responses = std::sync::Arc::new(std::sync::Mutex::new(vec![
        // Turn 1, Step 1: model invokes `check_status`
        concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"<tool_call>{\\\"name\\\": \\\"check_status\\\", \\\"arguments\\\": {\\\"subsystem\\\": \\\"storage_engine\\\"}}</tool_call>\"}}]}\n\n",
            "data: [DONE]\n\n"
        )
        .to_owned(),
        // Turn 1, Step 2: model observes tool output and completes Turn 1
        concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Turn 1 verified storage_engine is healthy.\"}}]}\n\n",
            "data: [DONE]\n\n"
        )
        .to_owned(),
        // Turn 2: follow-up turn referencing Turn 1
        concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Turn 2 follow-up: storage_engine remained healthy.\"}}]}\n\n",
            "data: [DONE]\n\n"
        )
        .to_owned(),
        // Turn 3: edit_and_branch from Turn 1
        concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Branched Turn 1: network_mesh is healthy.\"}}]}\n\n",
            "data: [DONE]\n\n"
        )
        .to_owned(),
    ]));

    let resp_queue = std::sync::Arc::clone(&responses);
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let q = std::sync::Arc::clone(&resp_queue);
            tokio::spawn(async move {
                let mut reader = BufReader::new(stream);
                read_http_request(&mut reader).await;
                let body = {
                    let mut guard = q.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    if guard.is_empty() {
                        "data: {\"choices\":[{\"delta\":{\"content\":\"Fallback\"}}]}\n\ndata: [DONE]\n\n".to_owned()
                    } else {
                        guard.remove(0)
                    }
                };
                let mut stream = reader.into_inner();
                let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                if let Err(err) = stream.write_all(header.as_bytes()).await {
                    tracing::trace!(error = %err, "mock header write failed");
                }
                if let Err(err) = stream.write_all(body.as_bytes()).await {
                    tracing::trace!(error = %err, "mock body write failed");
                }
                if let Err(err) = stream.flush().await {
                    tracing::trace!(error = %err, "mock flush failed");
                }
            });
        }
    });

    let temp = tempfile::tempdir()?;
    let mut chat_cfg = ChatConfig::new(temp.path().join("chat_store_multiturn_agentic"));
    chat_cfg.auto_title = false;

    let remote_spec =
        ModelSpec::openai_compatible(format!("http://{addr}/v1"), "remote-agentic-v1")
            .with_api_key("sk-test-agentic");

    let app = ChatApp::from_model_spec(chat_cfg, remote_spec).await?;
    let adapted_tool: std::sync::Arc<dyn flm_agent::Tool> = std::sync::Arc::new(
        flm_agent::tool::RustToolAdapter::new(CheckStatus, flm_agent::Permission::Pure),
    );
    app.register_tool(adapted_tool)?;

    let conv_id = app.create(PresetId::assistant()).await?;

    // Turn 1: multi-step tool call + response
    let mut s1 = app
        .send(conv_id.clone(), UserInput::text("Check storage_engine"))
        .await?;
    let mut saw_tool_call = false;
    let mut saw_tool_result = false;
    let mut t1_text = String::new();
    while let Some(ev) = s1.next().await {
        match ev {
            ChatEvent::ToolCall { name, .. } if name.as_str() == "check_status" => {
                saw_tool_call = true;
            }
            ChatEvent::ToolResult { ok: true, .. } => {
                saw_tool_result = true;
            }
            ChatEvent::Delta { text } => t1_text.push_str(&text),
            ChatEvent::Done { .. } => break,
            _ => {}
        }
    }
    assert!(saw_tool_call, "expected ChatEvent::ToolCall in Turn 1");
    assert!(saw_tool_result, "expected ChatEvent::ToolResult in Turn 1");
    assert!(
        t1_text.contains("Turn 1 verified storage_engine is healthy."),
        "got: {t1_text}"
    );

    // Turn 2: follow-up turn on the same conversation
    let mut s2 = app
        .send(
            conv_id.clone(),
            UserInput::text("Confirm storage_engine status"),
        )
        .await?;
    let mut t2_text = String::new();
    while let Some(ev) = s2.next().await {
        match ev {
            ChatEvent::Delta { text } => t2_text.push_str(&text),
            ChatEvent::Done { .. } => break,
            _ => {}
        }
    }
    assert_eq!(
        t2_text,
        "Turn 2 follow-up: storage_engine remained healthy."
    );

    // Turn 3: edit_and_branch from the root user message of Turn 1
    let tree_before = app.get_conversation(&conv_id).await?;
    let root_user_id = tree_before.root.ok_or("missing root user message")?;
    let mut s3 = app
        .edit_and_branch(
            conv_id.clone(),
            root_user_id,
            "Check network_mesh".to_owned(),
        )
        .await?;
    let mut t3_text = String::new();
    while let Some(ev) = s3.next().await {
        match ev {
            ChatEvent::Delta { text } => t3_text.push_str(&text),
            ChatEvent::Done { .. } => break,
            _ => {}
        }
    }
    assert_eq!(t3_text, "Branched Turn 1: network_mesh is healthy.");

    let tree_after = app.get_conversation(&conv_id).await?;
    let active_path = tree_after.path_to_cursor();
    assert_eq!(active_path.len(), 2);
    assert_eq!(
        active_path.get(1).map(|n| n.content_text()),
        Some("Branched Turn 1: network_mesh is healthy.".to_owned())
    );
    Ok(())
}
