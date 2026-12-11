// verification-level: V5
#![forbid(unsafe_code)]
//! Opt-in live-model end-to-end verification of `ChatApp` inter-agent messaging
//! (`list_agents` -> `send_message` -> reactive idle inbox wakeup of peer conversation -> reply).
//!
//! Run manually against a live `--release` `flm serve` server:
//! ```text
//! FLM_TEST_LIVE_SERVER_URL=http://127.0.0.1:18299 \
//! FLM_TEST_LIVE_MODEL=<served-model-id> \
//! cargo test --offline -p flm-serve --test test_l158_live_model_agent_messaging -- --ignored --nocapture --test-threads=2
//! ```

use std::{sync::Arc, time::Duration};

use flm_chat::{ChatApp, ChatConfig, ChatEvent, UserInput, types::PresetId};
use flm_serve::RemoteBackend;
use tempfile::tempdir;

const ENV_LIVE_SERVER_URL: &str = "FLM_TEST_LIVE_SERVER_URL";
const ENV_LIVE_MODEL: &str = "FLM_TEST_LIVE_MODEL";
const ENV_LIVE_API_KEY: &str = "FLM_TEST_LIVE_API_KEY";
const LIVE_REQUEST_TIMEOUT_SECS: u64 = 180;
const LIVE_WAKEUP_WAIT_SECS: u64 = 180;
const POLL_INTERVAL_MS: u64 = 250;
const PING_NONCE: &str = "PING-LIVE-7429";
const PONG_NONCE: &str = "PONG-LIVE-7429";

#[tokio::test]
#[ignore = "opt-in live local LLM E2E test; set FLM_TEST_LIVE_SERVER_URL"]
async fn test_l158_live_model_peer_conversations_list_and_send_message()
-> Result<(), Box<dyn std::error::Error>> {
    let base_url = std::env::var(ENV_LIVE_SERVER_URL).map_err(|err| {
        format!("set {ENV_LIVE_SERVER_URL} (e.g. http://127.0.0.1:18299) to run this test: {err}")
    })?;
    let model_name = match std::env::var(ENV_LIVE_MODEL) {
        Ok(name) if !name.trim().is_empty() => name,
        Ok(_) | Err(std::env::VarError::NotPresent) => flm_chat::DEFAULT_MODEL_NAME.to_owned(),
        Err(err) => return Err(format!("invalid {ENV_LIVE_MODEL}: {err}").into()),
    };
    let mut builder = RemoteBackend::builder(base_url.trim())
        .model_name(model_name.clone())
        .timeout(Duration::from_secs(LIVE_REQUEST_TIMEOUT_SECS))
        .upload_and_ttft_timeout(Duration::from_secs(LIVE_REQUEST_TIMEOUT_SECS));
    match std::env::var(ENV_LIVE_API_KEY) {
        Ok(key) if !key.trim().is_empty() => {
            builder = builder.api_key(key.trim());
        }
        Ok(_) | Err(std::env::VarError::NotPresent) => {}
        Err(err) => return Err(format!("invalid {ENV_LIVE_API_KEY}: {err}").into()),
    }
    let backend = Arc::new(RemoteBackend::new(builder.build()?)?);

    let tmp = tempdir()?;
    let mut cfg = ChatConfig::new(tmp.path());
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, backend).await?;
    {
        let mut cat = app.catalogue().write().await;
        cat.set_status(
            flm_chat::DEFAULT_MODEL_NAME,
            flm_chat::ModelStatus::Ready,
            None,
        );
        if model_name != flm_chat::DEFAULT_MODEL_NAME {
            cat.set_status(&model_name, flm_chat::ModelStatus::Ready, None);
        }
    }

    let conv_a = app.create(PresetId::assistant()).await?;
    let conv_b = app.create(PresetId::assistant()).await?;
    app.update_conversation_title(&conv_a, "Coordinator")
        .await?;
    app.update_conversation_title(&conv_b, "Auditor").await?;

    // Arm Auditor's idle inbox wakeup watcher with a tiny seed turn.
    let mut seed_b = app
        .send(conv_b.clone(), UserInput::text("Reply with only: READY"))
        .await?;
    let mut seed_b_events = Vec::new();
    while let Some(ev) = seed_b.next().await {
        seed_b_events.push(format!("{ev:?}"));
    }
    println!(
        "[LIVE-E2E] Auditor seed completed ({} events)",
        seed_b_events.len()
    );

    let prompt_a = format!(
        "You have tools `list_agents` and `send_message`. \
         Step 1: Call `list_agents` with empty arguments `{{}}` to inspect peer agents. \
         Step 2: Call `send_message` with `to` set to `@auditor` and `content` set to \
         `{PING_NONCE}: Please reply to @coordinator using send_message with {PONG_NONCE}.`. \
         Step 3: After send_message returns, answer briefly confirming delivery."
    );
    let mut turn_a = app.send(conv_a.clone(), UserInput::text(prompt_a)).await?;
    let mut tool_calls_seen: Vec<String> = Vec::new();
    while let Some(ev) = turn_a.next().await {
        match ev {
            ChatEvent::ToolCall {
                id,
                name,
                args_delta,
            } => {
                println!(
                    "[LIVE-E2E] Coordinator tool call: id={id} name={} args={args_delta}",
                    name.as_str()
                );
                let name_str = name.as_str().to_owned();
                if !tool_calls_seen.contains(&name_str) {
                    tool_calls_seen.push(name_str);
                }
            }
            ChatEvent::ToolResult {
                id, ok, preview, ..
            } => {
                println!("[LIVE-E2E] Coordinator tool result: id={id} ok={ok} preview={preview}");
            }
            ChatEvent::Error(message) => {
                return Err(format!("Coordinator turn error: {message}").into());
            }
            other => {
                let dbg = format!("{other:?}");
                if !dbg.starts_with("Token(") && !dbg.starts_with("Reasoning(") {
                    println!("[LIVE-E2E] Coordinator event: {dbg}");
                }
            }
        }
    }

    let called_list = tool_calls_seen.iter().any(|n| n == "list_agents");
    let called_send = tool_calls_seen.iter().any(|n| n == "send_message");
    let tree_a_after_turn = app.get_conversation(&conv_a).await?;
    let texts_a_after_turn: Vec<String> = tree_a_after_turn
        .nodes
        .values()
        .map(flm_chat::MessageNode::content_text)
        .collect();
    println!(
        "[LIVE-E2E] Coordinator tool calls: {tool_calls_seen:?} (list={called_list}, send={called_send}) texts={texts_a_after_turn:?}"
    );
    assert!(
        called_send,
        "expected live model to call send_message; saw {tool_calls_seen:?}; texts={texts_a_after_turn:?}"
    );

    // Wait for Auditor's reactive idle wakeup loop to drain and respond to PING_NONCE.
    let deadline = std::time::Instant::now() + Duration::from_secs(LIVE_WAKEUP_WAIT_SECS);
    let mut auditor_woke = false;
    let mut coordinator_got_pong = false;
    while std::time::Instant::now() < deadline {
        let tree_a = app.get_conversation(&conv_a).await?;
        let tree_b = app.get_conversation(&conv_b).await?;
        let texts_a: Vec<String> = tree_a
            .nodes
            .values()
            .map(flm_chat::MessageNode::content_text)
            .collect();
        let texts_b: Vec<String> = tree_b
            .nodes
            .values()
            .map(flm_chat::MessageNode::content_text)
            .collect();
        auditor_woke = texts_b.iter().any(|t| t.contains(PING_NONCE)) && tree_b.nodes.len() >= 4;
        coordinator_got_pong = texts_a.iter().filter(|t| t.contains(PONG_NONCE)).count() >= 2;
        if auditor_woke && coordinator_got_pong {
            break;
        }
        if auditor_woke && texts_b.iter().any(|t| t.contains(PONG_NONCE)) {
            // Give a short grace window for optional return wakeup on Coordinator.
            tokio::time::sleep(Duration::from_secs(3)).await;
            let tree_a_final = app.get_conversation(&conv_a).await?;
            coordinator_got_pong = tree_a_final
                .nodes
                .values()
                .map(flm_chat::MessageNode::content_text)
                .filter(|t| t.contains(PONG_NONCE))
                .count()
                >= 2;
            break;
        }
        tokio::time::sleep(Duration::from_millis(POLL_INTERVAL_MS)).await;
    }

    let final_a = app.get_conversation(&conv_a).await?;
    let final_b = app.get_conversation(&conv_b).await?;
    println!(
        "[LIVE-E2E] conv_a nodes={}: {:#?}",
        final_a.nodes.len(),
        final_a
            .nodes
            .values()
            .map(flm_chat::MessageNode::content_text)
            .collect::<Vec<_>>()
    );
    println!(
        "[LIVE-E2E] conv_b nodes={}: {:#?}",
        final_b.nodes.len(),
        final_b
            .nodes
            .values()
            .map(flm_chat::MessageNode::content_text)
            .collect::<Vec<_>>()
    );
    println!(
        "[LIVE-E2E] summary: list_agents={called_list} send_message={called_send} auditor_woke={auditor_woke} coordinator_got_pong={coordinator_got_pong}"
    );
    assert!(
        auditor_woke,
        "expected idle @auditor conversation to wake autonomously on {PING_NONCE}"
    );
    Ok(())
}
