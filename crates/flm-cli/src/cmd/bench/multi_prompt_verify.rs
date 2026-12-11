//! Multi-prompt prefix and trajectory caching verification during `flm bench`.

use flm_common::Result;
use flm_engine::Engine;

/// Environment variable enabling multi-prompt prefix and trajectory caching verification during `flm bench`.
pub(super) const ENV_VERIFY_MULTI_PROMPT: &str = "FLM_VERIFY_MULTI_PROMPT";

#[derive(Debug, serde::Serialize)]
struct MultiPromptTurnMetric {
    label: &'static str,
    prompt_tokens: u32,
    reused_tokens: u32,
    ttft_ms: f64,
    generated_tokens: u32,
    output_text: String,
}

#[derive(Debug, serde::Serialize)]
struct MultiPromptVerifyReport {
    turn1_initial: MultiPromptTurnMetric,
    turn2_trajectory_reply: MultiPromptTurnMetric,
    concurrent_agent_b: MultiPromptTurnMetric,
    concurrent_agent_c: MultiPromptTurnMetric,
    runtime_prefix_hit_ratio: Option<f32>,
    runtime_reused_tokens_total: Option<u64>,
}

async fn execute_runtime_turn(
    runtime: &flm_runtime::Runtime,
    label: &'static str,
    session_id: &str,
    messages: Vec<flm_agent::Message>,
    max_new_tokens: usize,
) -> Result<MultiPromptTurnMetric> {
    let mut req = flm_runtime::GenerateRequest::from_messages(messages);
    req.session_id = Some(flm_runtime::SessionId::new(session_id));
    req.max_tokens = Some(max_new_tokens);
    req.greedy = true;
    req.enable_thinking = Some(false);
    let mut handle = runtime
        .submit(req)
        .map_err(|e| flm_common::Error::Compute(format!("submit failed for {label}: {e}")))?;
    let mut prompt_tokens = 0u32;
    let mut reused_tokens = 0u32;
    let mut ttft_ms = 0.0f64;
    let mut generated_tokens = 0u32;
    let mut output_text = String::new();
    while let Some(ev) = handle.recv().await {
        match ev {
            flm_runtime::TokenEvent::Prefilled {
                prompt_tokens: p,
                cached_tokens,
                ttft,
                ..
            } => {
                prompt_tokens = p.get();
                reused_tokens = cached_tokens;
                ttft_ms = ttft.as_secs_f64() * 1000.0;
            }
            flm_runtime::TokenEvent::Token(text) | flm_runtime::TokenEvent::Delta { text, .. } => {
                output_text.push_str(&text);
                generated_tokens = generated_tokens.saturating_add(1);
            }
            flm_runtime::TokenEvent::Done { usage, .. } => {
                if prompt_tokens == 0 {
                    prompt_tokens = usage.prompt_tokens;
                }
                if reused_tokens == 0
                    && let Some(cached) = usage.cached_tokens
                {
                    reused_tokens = cached;
                }
                break;
            }
            flm_runtime::TokenEvent::Failed(err) => {
                return Err(flm_common::Error::Compute(format!(
                    "Multi-prompt turn {label} failed: {err}"
                )));
            }
            _ => {}
        }
    }
    Ok(MultiPromptTurnMetric {
        label,
        prompt_tokens,
        reused_tokens,
        ttft_ms,
        generated_tokens,
        output_text,
    })
}

pub(super) fn run_multi_prompt_caching_verify(engine: Engine) -> Result<()> {
    const BENCHMARK_SHARED_SYSTEM_PROMPT: &str = "FerrisLM on-device Rust systems benchmark context: Vulkan compute, MoE expert caching, and unified memory optimization.";
    const MAX_VERIFY_NEW_TOKENS: usize = 6;

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| flm_common::Error::Compute(format!("tokio runtime build failed: {e}")))?;

    rt.block_on(async move {
        let rt_opts = flm_runtime::RuntimeOptions {
            scheduling: flm_runtime::Scheduling::ResidencyAffinity {
                quantum_tokens: 4,
                min_jaccard: 0.25,
                max_concurrent: 2,
            },
            ..Default::default()
        };
        let runtime = flm_runtime::Runtime::new(std::sync::Arc::new(engine), rt_opts)
            .map_err(|e| flm_common::Error::Compute(format!("Runtime::new failed: {e}")))?;

        // 1. Session A Turn 1: initial prompt with shared system message
        let turn1_msgs = vec![
            flm_agent::Message::new(flm_agent::Role::System, BENCHMARK_SHARED_SYSTEM_PROMPT),
            flm_agent::Message::user("Name one key advantage of MoE models."),
        ];
        let turn1 = execute_runtime_turn(
            &runtime,
            "session_a_turn1",
            "verify_session_a",
            turn1_msgs.clone(),
            MAX_VERIFY_NEW_TOKENS,
        )
        .await?;

        // 2. Session A Turn 2: reply to existing trajectory (`verify_session_a`)
        let mut turn2_msgs = turn1_msgs;
        turn2_msgs.push(flm_agent::Message::new(
            flm_agent::Role::Assistant,
            turn1.output_text.clone(),
        ));
        turn2_msgs.push(flm_agent::Message::user(
            "And how does prerouter lookahead help?",
        ));
        let turn2 = execute_runtime_turn(
            &runtime,
            "session_a_turn2_reply",
            "verify_session_a",
            turn2_msgs,
            MAX_VERIFY_NEW_TOKENS,
        )
        .await?;

        // 3. Concurrent Agentic Prompts (Session B & Session C) sharing `BENCHMARK_SHARED_SYSTEM_PROMPT`
        let first_concurrent_msgs = vec![
            flm_agent::Message::new(flm_agent::Role::System, BENCHMARK_SHARED_SYSTEM_PROMPT),
            flm_agent::Message::user("Summarize Vulkan buffer aliasing."),
        ];
        let second_concurrent_msgs = vec![
            flm_agent::Message::new(flm_agent::Role::System, BENCHMARK_SHARED_SYSTEM_PROMPT),
            flm_agent::Message::user("Summarize unified memory zero-copy."),
        ];
        let (first_concurrent, second_concurrent) = tokio::try_join!(
            execute_runtime_turn(
                &runtime,
                "concurrent_agent_b",
                "verify_session_b",
                first_concurrent_msgs,
                MAX_VERIFY_NEW_TOKENS,
            ),
            execute_runtime_turn(
                &runtime,
                "concurrent_agent_c",
                "verify_session_c",
                second_concurrent_msgs,
                MAX_VERIFY_NEW_TOKENS,
            ),
        )?;

        let snap = runtime.stats();
        let report = MultiPromptVerifyReport {
            turn1_initial: turn1,
            turn2_trajectory_reply: turn2,
            concurrent_agent_b: first_concurrent,
            concurrent_agent_c: second_concurrent,
            runtime_prefix_hit_ratio: snap.prefix_hit_ratio,
            runtime_reused_tokens_total: snap.prefix_reused_tokens,
        };
        match serde_json::to_string(&report) {
            Ok(serialized) => tracing::info!("FLM_MULTI_PROMPT_REPORT: {serialized}"),
            Err(err) => tracing::warn!(%err, "Failed to serialize multi-prompt report"),
        }
        runtime.shutdown();
        Ok(())
    })
}
