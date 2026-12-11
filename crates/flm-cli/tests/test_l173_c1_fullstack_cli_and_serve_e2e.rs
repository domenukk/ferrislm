// verification-level: V5
#![cfg(test)]
#![forbid(unsafe_code)]
//! End-to-end full-stack CLI (`run`, `verify`, `agent`) and live `flm serve` 7-route verification (`L173.C.1`).

use std::{
    fs::{self, File},
    net::TcpListener,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

use flm_cli::cmd::ENV_FLM_STORE_DIR;
use flm_engine::device::{DevicePreference, select_compute_device};
use flm_serve::{
    api::{
        dto::{
            ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, FinishReason,
            HealthResponse, HealthStatus, IncomingChatMessage, ModelListResponse, Role,
        },
        embeddings::{EmbeddingResponse, EmbeddingVector},
        ollama_dto::{OllamaChatRequest, OllamaChatResponse, OllamaOptions, OllamaThinkValue},
    },
    names::{
        OBJECT_CHAT_COMPLETION, OBJECT_CHAT_COMPLETION_CHUNK, OBJECT_LIST, ORIGIN_LOCAL_IPV4,
        PATH_API_CHAT, PATH_HEALTH, PATH_V1_CHAT_COMPLETIONS, PATH_V1_EMBEDDINGS, PATH_V1_MODELS,
        ROLE_ASSISTANT, SSE_DATA_PREFIX, SSE_DONE_PAYLOAD,
    },
};
use flm_testkit::{
    e2e_models::{FACT_ANSWER, FACT_PROMPT, check_repeatable},
    gpu::{DEVICE_NAME_CPU, DEVICE_NAME_VULKAN},
};
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use tempfile::TempDir;

const FLM_BIN: &str = env!("CARGO_BIN_EXE_flm");
const REL_TINY_MODEL_DIR: &str = "../../models/flm-tiny";
const REL_REAL_COMPACT_MODEL_DIR: &str = "../../models/qwen3.5-0.8b";
const SUBCMD_RUN: &str = "run";
const SUBCMD_VERIFY: &str = "verify";
const SUBCMD_AGENT: &str = "agent";
const SUBCMD_SERVE: &str = "serve";
const FLAG_BACKEND: &str = "--backend";
const FLAG_PROMPT: &str = "--prompt";
const FLAG_MAX_TOKENS: &str = "--max-tokens";
const FLAG_MAX_TURNS: &str = "--max-turns";
const FLAG_GREEDY: &str = "--greedy";
const FLAG_NO_THINKING: &str = "--no-thinking";
const FLAG_YOLO: &str = "--yolo";
const FLAG_WORKDIR: &str = "--workdir";
const FLAG_HOST: &str = "--host";
const FLAG_PORT: &str = "--port";
const FLAG_THREADS: &str = "--threads";
const FLAG_THREADS_BATCH: &str = "--threads-batch";
const PATH_V1_RESPONSES: &str = "/v1/responses";
const HOST_LOOPBACK: &str = "127.0.0.1";
const EPHEMERAL_PORT: u16 = 0;
const BOUNDED_THREADS: &str = "2";
const MAX_TOKENS_STR: &str = "16";
const AGENT_MAX_TURNS_STR: &str = "2";
const SERVE_MAX_TOKENS: usize = 16;
const SERVE_TEMP_GREEDY: f32 = 0.0;
const EMBEDDING_DIMS: usize = 32;
const MIN_NONZERO_EMB_ABS: f32 = 1e-6;
const EXPECTED_RESP_OBJ: &str = "response";
const EXPECTED_RESP_ID_PREFIX: &str = "resp_";
const EXPECTED_RESP_COMPLETED: &str = "completed";
const EXPECTED_VERIFY_BANNER: &str = "Parity Verification Result: PASS";
const PREFIX_EXEC_PLAN: &str = "ExecutionPlan: ";
const PREFIX_FIT_PLAN: &str = "FitPlan: ";
const TEMP_WS_PREFIX: &str = "flm_l173_c1_ws_";
const TEMP_STORE_PREFIX: &str = "flm_l173_c1_store_";
const SERVE_STDOUT_LOG: &str = "flm_serve_stdout.log";
const SERVE_STDERR_LOG: &str = "flm_serve_stderr.log";
const ENV_LP_THREADS: &str = "LP_NUM_THREADS";
const ENV_RAYON_THREADS: &str = "RAYON_NUM_THREADS";
const SERVER_READY_TIMEOUT: Duration = Duration::from_secs(45);
const SERVER_POLL_INTERVAL: Duration = Duration::from_millis(100);
const HTTP_REQ_TIMEOUT: Duration = Duration::from_secs(45);

#[derive(Debug, Clone, Serialize)]
struct WireResponsesReq {
    model: String,
    input: String,
    max_output_tokens: usize,
    temperature: f32,
    stream: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct WireResponseItem {
    id: String,
    #[serde(rename = "type")]
    item_type: String,
    status: String,
}

#[derive(Debug, Clone, Deserialize)]
struct WireResponsesUsage {
    total_tokens: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct WireResponsesEnv {
    id: String,
    object: String,
    status: String,
    model: String,
    output: Vec<WireResponseItem>,
    output_text: String,
    usage: WireResponsesUsage,
}

#[derive(Debug, Clone, Serialize)]
struct WireEmbeddingReq {
    model: String,
    input: String,
    dimensions: usize,
}

struct ServeProcessGuard {
    child: Child,
    base_url: String,
    stderr_log: PathBuf,
    _store_dir: TempDir,
}

impl Drop for ServeProcessGuard {
    fn drop(&mut self) {
        match self.child.try_wait() {
            Ok(Some(_)) => {}
            Ok(None) => {
                if let Err(err) = self.child.kill() {
                    eprintln!("failed to kill flm serve child: {err}");
                }
                if let Err(err) = self.child.wait() {
                    eprintln!("failed to reap flm serve child: {err}");
                }
            }
            Err(err) => eprintln!("failed to query flm serve child status: {err}"),
        }
    }
}

fn check(cond: bool, msg: &str) -> Result<(), String> {
    if cond { Ok(()) } else { Err(msg.to_owned()) }
}

fn has_fact(text: &str) -> bool {
    text.to_ascii_lowercase()
        .contains(&FACT_ANSWER.to_ascii_lowercase())
}

fn tiny_model_dir() -> Result<PathBuf, String> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(REL_TINY_MODEL_DIR)
        .canonicalize()
        .map_err(|e| format!("cannot canonicalize tiny model dir: {e}"))
}

fn real_compact_model_dir() -> Result<PathBuf, String> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(REL_REAL_COMPACT_MODEL_DIR)
        .canonicalize()
        .map_err(|e| format!("cannot canonicalize real compact model dir: {e}"))
}

fn temp_dir(prefix: &str) -> Result<TempDir, String> {
    tempfile::Builder::new()
        .prefix(prefix)
        .tempdir_in(std::env::temp_dir())
        .map_err(|e| format!("tempdir ({prefix}): {e}"))
}

fn new_flm_cmd(subcmd: &str, model_dir: &Path, backend: &str, store_dir: &Path) -> Command {
    let mut cmd = Command::new(FLM_BIN);
    cmd.arg(subcmd)
        .arg(model_dir)
        .args([FLAG_BACKEND, backend])
        .env(ENV_FLM_STORE_DIR, store_dir)
        .env(ENV_LP_THREADS, BOUNDED_THREADS)
        .env(ENV_RAYON_THREADS, BOUNDED_THREADS)
        .stdin(Stdio::null());
    cmd
}

fn exec_flm(mut cmd: Command) -> Result<String, String> {
    let out = cmd.output().map_err(|e| format!("spawn {FLM_BIN}: {e}"))?;
    let stdout = String::from_utf8(out.stdout).map_err(|e| format!("stdout utf8: {e}"))?;
    let stderr = String::from_utf8(out.stderr).map_err(|e| format!("stderr utf8: {e}"))?;
    if !out.status.success() {
        return Err(format!("flm failed ({}):\n{stdout}\n{stderr}", out.status));
    }
    Ok(stdout)
}

fn invoke_flm_run(model_dir: &Path, backend: &str, store: &Path) -> Result<String, String> {
    let mut cmd = new_flm_cmd(SUBCMD_RUN, model_dir, backend, store);
    cmd.args([FLAG_PROMPT, FACT_PROMPT])
        .args([FLAG_MAX_TOKENS, MAX_TOKENS_STR])
        .args([FLAG_GREEDY, FLAG_NO_THINKING])
        .args([FLAG_THREADS, BOUNDED_THREADS])
        .args([FLAG_THREADS_BATCH, BOUNDED_THREADS]);
    Ok(exec_flm(cmd)?
        .lines()
        .skip_while(|l| l.starts_with(PREFIX_EXEC_PLAN) || l.starts_with(PREFIX_FIT_PLAN))
        .collect::<Vec<_>>()
        .join("\n"))
}

fn verify_flm_run_fact(model: &Path, backend: &str, store: &Path) -> Result<(), String> {
    let first = invoke_flm_run(model, backend, store)?;
    let second = invoke_flm_run(model, backend, store)?;
    let run_ok = !first.trim().is_empty() && has_fact(&first);
    check(run_ok, "flm run missing fact")?;
    check_repeatable(&first, &second)
}

fn verify_flm_verify_cmd(model: &Path, backend: &str, store: &Path) -> Result<(), String> {
    let vout = exec_flm(new_flm_cmd(SUBCMD_VERIFY, model, backend, store))?;
    check(vout.contains(EXPECTED_VERIFY_BANNER), "flm verify failed")
}

fn verify_flm_agent_cmd(model_dir: &Path, backend: &str) -> Result<(), String> {
    let ws_dir = temp_dir(TEMP_WS_PREFIX)?;
    let store_dir = temp_dir(TEMP_STORE_PREFIX)?;
    // Omit `--ephemeral` so workspace tools remain enabled in `ws_dir`.
    let mut cmd = new_flm_cmd(SUBCMD_AGENT, model_dir, backend, store_dir.path());
    cmd.arg(FLAG_WORKDIR)
        .arg(ws_dir.path())
        .args([FLAG_PROMPT, FACT_PROMPT])
        .args([FLAG_MAX_TURNS, AGENT_MAX_TURNS_STR])
        .args([FLAG_MAX_TOKENS, MAX_TOKENS_STR])
        .args([FLAG_GREEDY, FLAG_NO_THINKING])
        .arg(FLAG_YOLO);
    check(has_fact(&exec_flm(cmd)?), "flm agent missing fact")?;
    let mut entries = fs::read_dir(store_dir.path()).map_err(|e| format!("read store: {e}"))?;
    check(entries.next().is_some(), "agent store empty")
}

async fn spawn_and_wait_for_serve(
    model_dir: &Path,
    backend: &str,
    client: &reqwest::Client,
) -> Result<(ServeProcessGuard, HealthResponse), String> {
    let store_dir = temp_dir(TEMP_STORE_PREFIX)?;
    let port = TcpListener::bind((HOST_LOOPBACK, EPHEMERAL_PORT))
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .map_err(|e| format!("bind port: {e}"))?;
    let stdout_log = store_dir.path().join(SERVE_STDOUT_LOG);
    let stdout_file = File::create(stdout_log).map_err(|e| e.to_string())?;
    let stderr_log = store_dir.path().join(SERVE_STDERR_LOG);
    let stderr_file = File::create(&stderr_log).map_err(|e| e.to_string())?;

    let mut cmd = new_flm_cmd(SUBCMD_SERVE, model_dir, backend, store_dir.path());
    let child = cmd
        .args([FLAG_HOST, HOST_LOOPBACK])
        .args([FLAG_PORT, &port.to_string()])
        .args([FLAG_THREADS, BOUNDED_THREADS])
        .args([FLAG_THREADS_BATCH, BOUNDED_THREADS])
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file))
        .spawn()
        .map_err(|e| format!("spawn `flm serve`: {e}"))?;

    let mut guard = ServeProcessGuard {
        child,
        base_url: format!("{ORIGIN_LOCAL_IPV4}:{port}"),
        stderr_log,
        _store_dir: store_dir,
    };
    let deadline = Instant::now() + SERVER_READY_TIMEOUT;
    let health_url = format!("{}{PATH_HEALTH}", guard.base_url);
    loop {
        if let Some(st) = guard.child.try_wait().map_err(|e| e.to_string())? {
            let log = fs::read_to_string(&guard.stderr_log).map_err(|e| e.to_string())?;
            return Err(format!("`flm serve` exited early ({st}): {log}"));
        }
        let poll_note = match client.get(&health_url).send().await {
            Ok(resp) if resp.status() == StatusCode::OK => {
                return Ok((guard, resp.json().await.map_err(|e| e.to_string())?));
            }
            Ok(resp) => format!("HTTP {}", resp.status()),
            Err(err) => err.to_string(),
        };
        if Instant::now() >= deadline {
            let log = fs::read_to_string(&guard.stderr_log).map_err(|e| e.to_string())?;
            return Err(format!("timed out on {health_url} ({poll_note}):\n{log}"));
        }
        tokio::time::sleep(SERVER_POLL_INTERVAL).await;
    }
}

async fn get_json<Resp: for<'de> Deserialize<'de>>(
    client: &reqwest::Client,
    url: &str,
) -> Result<Resp, String> {
    let resp = client.get(url).send().await.map_err(|e| e.to_string())?;
    check(resp.status() == StatusCode::OK, "GET status not 200")?;
    resp.json()
        .await
        .map_err(|e| format!("GET {url} JSON: {e}"))
}

async fn post_json<Req: Serialize + Sync, Resp: for<'de> Deserialize<'de>>(
    client: &reqwest::Client,
    url: &str,
    payload: &Req,
) -> Result<Resp, String> {
    let resp = client
        .post(url)
        .json(payload)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    check(resp.status() == StatusCode::OK, "POST status not 200")?;
    resp.json()
        .await
        .map_err(|e| format!("POST {url} JSON: {e}"))
}

async fn verify_chat_completions(
    client: &reqwest::Client,
    base_url: &str,
    model_id: &str,
) -> Result<(), String> {
    let chat_url = format!("{base_url}{PATH_V1_CHAT_COMPLETIONS}");
    let req = ChatCompletionRequest {
        model: Some(model_id.to_owned()),
        messages: vec![IncomingChatMessage::user(FACT_PROMPT)],
        max_tokens: Some(SERVE_MAX_TOKENS),
        temperature: Some(SERVE_TEMP_GREEDY),
        stream: Some(false),
        ..ChatCompletionRequest::default()
    };
    let resp: ChatCompletionResponse = post_json(client, &chat_url, &req).await?;
    let choice = resp.choices.first().ok_or("empty chat choices")?;
    let text = choice.message.content.as_deref().ok_or("missing content")?;
    let valid_chat = resp.object == OBJECT_CHAT_COMPLETION
        && choice.message.role == Role::Assistant
        && has_fact(text);
    check(valid_chat, "invalid non-stream chat")?;

    let stream_req = ChatCompletionRequest {
        stream: Some(true),
        ..req
    };
    let http = client
        .post(&chat_url)
        .json(&stream_req)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    check(http.status() == StatusCode::OK, "SSE status not 200")?;
    let sse_body = http.text().await.map_err(|e| format!("SSE read: {e}"))?;
    let frames: Vec<&str> = sse_body
        .lines()
        .filter_map(|l| l.strip_prefix(SSE_DATA_PREFIX))
        .collect();
    let (&last_frame, chunks) = frames.split_last().ok_or("zero SSE frames")?;
    let valid_sse_tail = last_frame == SSE_DONE_PAYLOAD && !chunks.is_empty();
    check(valid_sse_tail, "SSE missing chunks or [DONE]")?;
    let mut streamed = String::new();
    let mut saw_finish = false;
    for raw in chunks {
        let chunk: ChatCompletionChunk = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        let obj_ok = chunk.object == OBJECT_CHAT_COMPLETION_CHUNK;
        check(obj_ok, "bad SSE chunk object")?;
        for c in &chunk.choices {
            if let Some(piece) = c.delta.content.as_deref() {
                streamed.push_str(piece);
            }
            if matches!(
                c.finish_reason,
                Some(FinishReason::Stop | FinishReason::Length)
            ) {
                saw_finish = true;
            }
        }
    }
    check(saw_finish, "SSE lacked finish_reason")?;
    check_repeatable(text, &streamed)
}

async fn verify_responses_embeddings_and_ollama(
    client: &reqwest::Client,
    base_url: &str,
    model_id: &str,
) -> Result<(), String> {
    let resp_env: WireResponsesEnv = post_json(
        client,
        &format!("{base_url}{PATH_V1_RESPONSES}"),
        &WireResponsesReq {
            model: model_id.to_owned(),
            input: FACT_PROMPT.to_owned(),
            max_output_tokens: SERVE_MAX_TOKENS,
            temperature: SERVE_TEMP_GREEDY,
            stream: false,
        },
    )
    .await?;
    let items_ok = !resp_env.output.is_empty()
        && resp_env
            .output
            .iter()
            .all(|i| !i.id.is_empty() && !i.item_type.is_empty() && !i.status.is_empty());
    let valid_resp = resp_env.id.starts_with(EXPECTED_RESP_ID_PREFIX)
        && resp_env.object == EXPECTED_RESP_OBJ
        && resp_env.status == EXPECTED_RESP_COMPLETED
        && !resp_env.model.is_empty()
        && resp_env.usage.total_tokens > 0
        && items_ok
        && has_fact(&resp_env.output_text);
    check(valid_resp, "invalid /v1/responses response")?;

    let emb: EmbeddingResponse = post_json(
        client,
        &format!("{base_url}{PATH_V1_EMBEDDINGS}"),
        &WireEmbeddingReq {
            model: model_id.to_owned(),
            input: FACT_PROMPT.to_owned(),
            dimensions: EMBEDDING_DIMS,
        },
    )
    .await?;
    let first_emb = emb.data.first().ok_or("empty /v1/embeddings data")?;
    let EmbeddingVector::Float(coords) = &first_emb.embedding else {
        return Err("expected float embedding vector".to_owned());
    };
    let valid_emb = emb.object == OBJECT_LIST
        && emb.usage.prompt_tokens > 0
        && coords.len() == EMBEDDING_DIMS
        && coords.iter().all(|v| v.is_finite())
        && coords.iter().any(|v| v.abs() > MIN_NONZERO_EMB_ABS);
    check(valid_emb, "invalid /v1/embeddings vector")?;

    let ollama: OllamaChatResponse = post_json(
        client,
        &format!("{base_url}{PATH_API_CHAT}"),
        &OllamaChatRequest {
            model: Some(model_id.to_owned()),
            messages: vec![IncomingChatMessage::user(FACT_PROMPT)],
            stream: Some(false),
            think: Some(OllamaThinkValue::Bool(false)),
            tools: None,
            format: None,
            options: Some(OllamaOptions {
                temperature: Some(SERVE_TEMP_GREEDY),
                num_predict: Some(SERVE_MAX_TOKENS),
                ..OllamaOptions::default()
            }),
            keep_alive: None,
            lora: None,
        },
    )
    .await?;
    let valid_ollama = ollama.done
        && !ollama.model.is_empty()
        && !ollama.created_at.is_empty()
        && ollama.message.role == ROLE_ASSISTANT
        && has_fact(&ollama.message.content);
    check(valid_ollama, "invalid /api/chat response")
}

#[test]
fn test_l173_c1_exact_f32_activations_guard_scopes_q8_dispatch() -> Result<(), String> {
    let shape = flm_quant::QuantizedShape {
        out_features: flm_quant::GROUP_SIZE,
        in_features: flm_quant::Q8_ACT_MIN_K,
        group_size: flm_quant::GROUP_SIZE,
    };
    flm_quant::q8_act::set_force_scalar_float_matmul(false);
    check(
        !flm_quant::q8_act::is_exact_f32_activations_forced()
            && flm_quant::q8_act::should_dispatch_q8_act(shape),
        "expected Q8_1 dispatch enabled before with_exact_f32_activations scope",
    )?;
    let (forced_inside, dispatch_inside) = flm_quant::q8_act::with_exact_f32_activations(|| {
        (
            flm_quant::q8_act::is_exact_f32_activations_forced(),
            flm_quant::q8_act::should_dispatch_q8_act(shape),
        )
    });
    check(
        forced_inside && !dispatch_inside,
        "with_exact_f32_activations did not disable Q8_1 dispatch inside scope",
    )?;
    check(
        !flm_quant::q8_act::is_exact_f32_activations_forced()
            && flm_quant::q8_act::should_dispatch_q8_act(shape),
        "with_exact_f32_activations did not restore Q8_1 dispatch on scope exit",
    )
}

#[test]
fn test_l173_c1_cli_run_verify_and_agent_e2e() -> Result<(), String> {
    let tiny_dir = tiny_model_dir()?;
    let real_dir = real_compact_model_dir()?;
    let store_dir = temp_dir(TEMP_STORE_PREFIX)?;
    verify_flm_verify_cmd(&tiny_dir, DEVICE_NAME_CPU, store_dir.path())?;
    let vulkan_dev = select_compute_device(DevicePreference::Vulkan)
        .map_err(|err| format!("Vulkan GPU required for real checkpoint CLI e2e: {err}"))?;
    drop(vulkan_dev);
    verify_flm_verify_cmd(&tiny_dir, DEVICE_NAME_VULKAN, store_dir.path())?;
    verify_flm_run_fact(&real_dir, DEVICE_NAME_VULKAN, store_dir.path())?;
    verify_flm_agent_cmd(&real_dir, DEVICE_NAME_VULKAN)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_l173_c1_live_serve_all_seven_endpoints_e2e() -> Result<(), String> {
    flm_serve::ensure_rustls_crypto_provider();
    drop(flm_get::ReqwestHubTransport::from_config(
        &flm_get::HubClientConfig::default(),
    ));
    let vulkan_dev = select_compute_device(DevicePreference::Vulkan)
        .map_err(|err| format!("Vulkan GPU required for real checkpoint serve e2e: {err}"))?;
    drop(vulkan_dev);
    let model_dir = real_compact_model_dir()?;
    let client = reqwest::Client::builder()
        .timeout(HTTP_REQ_TIMEOUT)
        .no_proxy()
        .build()
        .map_err(|e| format!("reqwest client: {e}"))?;

    let (serve_guard, health) =
        spawn_and_wait_for_serve(&model_dir, DEVICE_NAME_VULKAN, &client).await?;
    let health_ok = health.status == HealthStatus::Ok && !health.model.is_empty();
    check(health_ok, "invalid /health")?;

    let models_url = format!("{}{PATH_V1_MODELS}", serve_guard.base_url);
    let models: ModelListResponse = get_json(&client, &models_url).await?;
    let model_id = models
        .data
        .first()
        .map(|m| m.id.clone())
        .ok_or("empty /v1/models")?;
    let models_ok = models.object == OBJECT_LIST && model_id == health.model;
    check(models_ok, "mismatch /v1/models")?;

    verify_chat_completions(&client, &serve_guard.base_url, &model_id).await?;
    verify_responses_embeddings_and_ollama(&client, &serve_guard.base_url, &model_id).await
}
