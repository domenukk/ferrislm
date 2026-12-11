//! Synchronous worker bridge for [`crate::InferenceBackend`] on desktop targets.
//!
//! Enforces `docs/design/application_surface.md` §15.2, `docs/design/serve.md` §16.6: bridges synchronous inference trait methods to async HTTP runtime.

#![forbid(unsafe_code)]

use flm_common::GenerationConfig;
use futures::StreamExt;

use crate::{
    api::dto::{ChatCompletionRequest, IncomingChatMessage},
    client::{backend::RemoteBackend, stream::RemoteTokenEvent},
};

impl RemoteBackend {
    pub(super) fn execute_sync_generate(
        &self,
        prompt: &str,
        config: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        seed: Option<u64>,
        greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let chat_req =
            build_sync_chat_request(self.model_name(), prompt, config, max_tokens, seed, greedy);
        let (tx, rx) = std::sync::mpsc::channel();
        let thread_handle = spawn_sync_stream_worker(self.clone(), chat_req, tx);
        let accumulated = consume_sync_events(&rx, callback)?;
        if let Err(panic_payload) = thread_handle.join() {
            tracing::error!("Worker thread panicked: {panic_payload:?}");
        }
        Ok(accumulated)
    }

    pub(super) fn execute_sync_tokenize(
        &self,
        prompt: &str,
        add_special: bool,
    ) -> Result<Vec<u32>, String> {
        let backend = self.clone();
        let prompt_str = prompt.to_owned();
        let (tx, rx) = std::sync::mpsc::channel();
        let thread_handle = std::thread::spawn(move || {
            let rt = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(r) => r,
                Err(err) => {
                    let send_res = tx.send(Err(format!("Failed to build Tokio runtime: {err}")));
                    if let Err(send_err) = send_res {
                        tracing::error!(error = %send_err, "Failed to send runtime build failure");
                    }
                    return;
                }
            };
            let tokenize_res = rt.block_on(backend.tokenize(&prompt_str, add_special));
            let send_res = tx.send(tokenize_res.map_err(|e| e.to_string()));
            if let Err(send_err) = send_res {
                tracing::error!(error = %send_err, "Failed to send tokenize result");
            }
        });
        let result = rx
            .recv()
            .map_err(|e| format!("Tokenize channel error: {e}"))??;
        if let Err(panic_payload) = thread_handle.join() {
            tracing::error!("Tokenize worker thread panicked: {panic_payload:?}");
        }
        Ok(result)
    }

    pub(super) fn execute_sync_detokenize(&self, tokens: &[u32]) -> Result<String, String> {
        let backend = self.clone();
        let token_ids = tokens.to_vec();
        let (tx, rx) = std::sync::mpsc::channel();
        let thread_handle = std::thread::spawn(move || {
            let rt = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(r) => r,
                Err(err) => {
                    let send_res = tx.send(Err(format!("Failed to build Tokio runtime: {err}")));
                    if let Err(send_err) = send_res {
                        tracing::error!(error = %send_err, "Failed to send runtime build failure");
                    }
                    return;
                }
            };
            let detok_res = rt.block_on(backend.detokenize(&token_ids));
            let send_res = tx.send(detok_res.map_err(|e| e.to_string()));
            if let Err(send_err) = send_res {
                tracing::error!(error = %send_err, "Failed to send detokenize result");
            }
        });
        let result = rx
            .recv()
            .map_err(|e| format!("Detokenize channel error: {e}"))??;
        if let Err(panic_payload) = thread_handle.join() {
            tracing::error!("Detokenize worker thread panicked: {panic_payload:?}");
        }
        Ok(result)
    }
}

fn safe_f64_to_f32(val: f64) -> f32 {
    match val.to_string().parse::<f32>() {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!(error = %e, "Failed to parse float, defaulting to 1.0");
            1.0
        }
    }
}

fn build_sync_chat_request(
    model_name: &str,
    prompt: &str,
    config: Option<&GenerationConfig>,
    max_tokens: Option<usize>,
    seed: Option<u64>,
    greedy: bool,
) -> ChatCompletionRequest {
    let temp = config.map(|c| safe_f64_to_f32(c.temperature));
    let top_p = config.map(|c| safe_f64_to_f32(c.top_p));

    ChatCompletionRequest {
        model: Some(model_name.to_owned()),
        messages: vec![IncomingChatMessage {
            role: crate::api::dto::Role::User,
            content: Some(prompt.to_owned().into()),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
            images: None,
        }],
        temperature: temp,
        top_p,
        top_k: None,
        max_tokens,
        max_completion_tokens: None,
        stream: Some(true),
        stream_options: None,
        n: None,
        logit_bias: None,
        logprobs: None,
        top_logprobs: None,
        service_tier: None,
        seed,
        greedy: Some(greedy),
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        response_format: None,
        enable_thinking: None,
        ..ChatCompletionRequest::default()
    }
}

fn spawn_sync_stream_worker(
    backend: RemoteBackend,
    chat_req: ChatCompletionRequest,
    tx: std::sync::mpsc::Sender<Result<RemoteTokenEvent, String>>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let rt = match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            Ok(r) => r,
            Err(err) => {
                let send_res = tx.send(Err(format!("Failed to build Tokio runtime: {err}")));
                if let Err(send_err) = send_res {
                    tracing::error!(error = %send_err, "Failed to send runtime build failure");
                }
                return;
            }
        };

        rt.block_on(async move {
            let mut stream = match backend.stream_chat_events(&chat_req).await {
                Ok(s) => s,
                Err(err) => {
                    let send_res = tx.send(Err(err.to_string()));
                    if let Err(send_err) = send_res {
                        tracing::error!(error = %send_err, "Failed to send stream init failure");
                    }
                    return;
                }
            };

            while let Some(event_result) = stream.next().await {
                let item = match event_result {
                    Ok(event) => Ok(event),
                    Err(err) => Err(err.to_string()),
                };
                if tx.send(item).is_err() {
                    break;
                }
            }
        });
    })
}

fn consume_sync_events(
    rx: &std::sync::mpsc::Receiver<Result<RemoteTokenEvent, String>>,
    callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
) -> Result<String, String> {
    let mut accumulated = String::new();
    let mut token_id = 1u32;
    let mut in_reasoning = false;

    while let Ok(event_res) = rx.recv() {
        let event = event_res?;
        match event {
            RemoteTokenEvent::Reasoning(text) => {
                if !in_reasoning {
                    accumulated.push_str(crate::names::TAG_THINK_START);
                    let keep_going = callback(crate::names::TAG_THINK_START, token_id)?;
                    token_id = token_id.saturating_add(1);
                    in_reasoning = true;
                    if !keep_going {
                        break;
                    }
                }
                accumulated.push_str(&text);
                let keep_going = callback(&text, token_id)?;
                token_id = token_id.saturating_add(1);
                if !keep_going {
                    break;
                }
            }
            RemoteTokenEvent::Content(text) => {
                if in_reasoning {
                    accumulated.push_str(crate::names::TAG_THINK_END);
                    let keep_going = callback(crate::names::TAG_THINK_END, token_id)?;
                    token_id = token_id.saturating_add(1);
                    in_reasoning = false;
                    if !keep_going {
                        break;
                    }
                }
                accumulated.push_str(&text);
                let keep_going = callback(&text, token_id)?;
                token_id = token_id.saturating_add(1);
                if !keep_going {
                    break;
                }
            }
            RemoteTokenEvent::ToolCall(_) | RemoteTokenEvent::Done { .. } => {}
            RemoteTokenEvent::Error(err) => return Err(err),
        }
    }
    if in_reasoning {
        accumulated.push_str(crate::names::TAG_THINK_END);
        if !callback(crate::names::TAG_THINK_END, token_id)? {
            tracing::debug!("Callback stopped on final think tag");
        }
    }
    Ok(accumulated)
}
