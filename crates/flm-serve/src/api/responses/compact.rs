//! Context compaction (`POST /v1/responses/compact`) for the Responses API (`L128.C.1`, `L174.D.1`).

#![forbid(unsafe_code)]

use std::{
    sync::{Arc, atomic::Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    Json,
    body::Bytes,
    extract::State,
    http::HeaderMap,
    response::{IntoResponse, Response},
};
use flm_tokenizer::chat_template::{ChatMessage, ChatRole};
use serde::Serialize;
use serde_json::Value;

use super::{
    DEFAULT_TEMPERATURE, ITEM_TYPE_MESSAGE, PART_TYPE_OUTPUT_TEXT, ROLE_ASSISTANT, ROLE_SYSTEM,
    ROLE_THINKING, ROLE_TOOL, ROLE_USER, ResponseUsageDto, STATUS_COMPLETED, build_chat_messages,
    enforce_responses_model_and_reserve_budget, resolve_authenticated_responses_key,
};
use crate::{
    auth_keys::AuthenticatedClient,
    detokenize::Utf8ByteDecoder,
    error::ApiError,
    names,
    state::{AppState, REQUEST_COUNTER},
};

const OBJECT_RESPONSE_COMPACTION: &str = "response.compaction";
const MAX_LEDGER_PATHS: usize = 16;
const MAX_LEDGER_IDENTIFIERS: usize = 20;
const MIN_PATH_TOKEN_LEN: usize = 3;
const MIN_IDENTIFIER_TOKEN_LEN: usize = 4;
const MAX_TURN_DIGEST_CHARS: usize = 96;
const TURN_DIGEST_HEAD_CHARS: usize = 60;
const TURN_DIGEST_TAIL_CHARS: usize = 28;
const MAX_UNTRUNCATED_LEDGER_TURNS: usize = 6;
const LEDGER_HEAD_TURNS: usize = 2;
const LEDGER_TAIL_TURNS: usize = 4;
const DEFAULT_SUMMARY_MAX_TOKENS: usize = 192;
const MIN_SUMMARY_MAX_TOKENS: usize = 32;
const MAX_SUMMARY_MAX_TOKENS: usize = 512;
const MIN_MODEL_SUMMARY_BYTES: usize = 24;

#[derive(Debug, Serialize)]
struct CompactLedgerRoleCounts {
    system: usize,
    user: usize,
    assistant: usize,
    tool: usize,
}

#[derive(Debug, Serialize)]
struct CompactLedgerMetaDto {
    turn_count: usize,
    roles: CompactLedgerRoleCounts,
    preserved_paths: Vec<String>,
    preserved_identifiers: Vec<String>,
}

#[derive(Debug, Serialize)]
struct CompactContentPartDto<'a> {
    #[serde(rename = "type")]
    part_type: &'static str,
    text: &'a str,
}

#[derive(Debug, Serialize)]
struct CompactMessageOutputDto<'a> {
    id: String,
    #[serde(rename = "type")]
    item_type: &'static str,
    role: &'static str,
    status: &'static str,
    content: [CompactContentPartDto<'a>; 1],
}

#[derive(Debug, Serialize)]
struct ResponsesCompactionResponseDto<'a> {
    id: String,
    object: &'static str,
    created_at: u64,
    model: &'a str,
    ledger: Value,
    output: [CompactMessageOutputDto<'a>; 1],
    usage: ResponseUsageDto,
}

fn collect_turn_entities(text: &str, paths: &mut Vec<String>, identifiers: &mut Vec<String>) {
    for raw_tok in text.split_whitespace() {
        let tok = raw_tok.trim_matches(|c: char| {
            !c.is_alphanumeric() && !matches!(c, '/' | '_' | '.' | '-' | ':')
        });
        let has_code_ext = std::path::Path::new(tok)
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| {
                matches!(
                    ext.to_ascii_lowercase().as_str(),
                    "rs" | "py" | "dart" | "json" | "toml"
                )
            });
        if tok.len() >= MIN_PATH_TOKEN_LEN
            && (tok.contains('/') || has_code_ext)
            && !paths.iter().any(|p| p == tok)
            && paths.len() < MAX_LEDGER_PATHS
        {
            paths.push(tok.to_owned());
        } else if tok.len() >= MIN_IDENTIFIER_TOKEN_LEN
            && (tok.contains('_') || tok.chars().any(|c| c.is_ascii_digit()))
            && !identifiers.iter().any(|id| id == tok)
            && identifiers.len() < MAX_LEDGER_IDENTIFIERS
        {
            identifiers.push(tok.to_owned());
        }
    }
}

fn format_turn_digest(text: &str) -> String {
    let clean_line = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let char_count = clean_line.chars().count();
    if char_count > MAX_TURN_DIGEST_CHARS {
        let head: String = clean_line.chars().take(TURN_DIGEST_HEAD_CHARS).collect();
        let tail: String = clean_line
            .chars()
            .skip(char_count.saturating_sub(TURN_DIGEST_TAIL_CHARS))
            .collect();
        format!("{head} ... {tail}")
    } else {
        clean_line
    }
}

/// Build a structured multi-turn context ledger preserving role progression, file paths,
/// identifiers, and late-turn state across the full conversation history (`L128.C.1`).
#[must_use]
pub fn summarize_responses_context_ledger(messages: &[ChatMessage]) -> (String, Value) {
    let (mut sys_n, mut user_n, mut asst_n, mut tool_n) = (0_usize, 0_usize, 0_usize, 0_usize);
    let (mut paths, mut identifiers, mut turn_entries) = (Vec::new(), Vec::new(), Vec::new());
    for (idx, msg) in messages.iter().enumerate() {
        let role_tag = match msg.role {
            ChatRole::System => {
                sys_n += 1;
                ROLE_SYSTEM
            }
            ChatRole::User => {
                user_n += 1;
                ROLE_USER
            }
            ChatRole::Assistant => {
                asst_n += 1;
                ROLE_ASSISTANT
            }
            ChatRole::Tool => {
                tool_n += 1;
                ROLE_TOOL
            }
            ChatRole::Thinking => ROLE_THINKING,
        };
        let text = msg.text_cow();
        collect_turn_entities(&text, &mut paths, &mut identifiers);
        let digest = format_turn_digest(&text);
        turn_entries.push(format!("[T{} {}] {}", idx + 1, role_tag, digest));
    }
    let selected_turns = if turn_entries.len() <= MAX_UNTRUNCATED_LEDGER_TURNS {
        turn_entries.join(" | ")
    } else {
        let head = turn_entries.get(..LEDGER_HEAD_TURNS).unwrap_or(&[]);
        let tail = turn_entries
            .get(turn_entries.len().saturating_sub(LEDGER_TAIL_TURNS)..)
            .unwrap_or(&[]);
        format!(
            "{} | [..{} intermediate turns..] | {}",
            head.join(" | "),
            turn_entries
                .len()
                .saturating_sub(MAX_UNTRUNCATED_LEDGER_TURNS),
            tail.join(" | ")
        )
    };
    let mut sections = vec![format!(
        "Context Ledger (turns={}, system={sys_n}, user={user_n}, assistant={asst_n}, tool={tool_n})",
        messages.len()
    )];
    if !paths.is_empty() {
        sections.push(format!("Paths: {}", paths.join(", ")));
    }
    if !identifiers.is_empty() {
        sections.push(format!("Entities: {}", identifiers.join(", ")));
    }
    sections.push(format!("Turns: {selected_turns}"));
    let ledger_json = match serde_json::to_value(CompactLedgerMetaDto {
        turn_count: messages.len(),
        roles: CompactLedgerRoleCounts {
            system: sys_n,
            user: user_n,
            assistant: asst_n,
            tool: tool_n,
        },
        preserved_paths: paths,
        preserved_identifiers: identifiers,
    }) {
        Ok(val) => val,
        Err(err) => {
            tracing::error!(error = %err, "Failed to serialize context ledger metadata");
            Value::Object(serde_json::Map::new())
        }
    };
    (sections.join(" :: "), ledger_json)
}

async fn run_compact_summary_generation(
    state: Arc<AppState>,
    summary_prompt: String,
    max_summary_tokens: usize,
) -> Result<String, ApiError> {
    tokio::task::spawn_blocking(move || {
        let mut gen_cfg = state.backend.default_gen_config();
        gen_cfg.temperature = f64::from(DEFAULT_TEMPERATURE);
        let mut model_summary = String::new();
        let mut utf8_decoder = Utf8ByteDecoder::new();
        let infer_guard = state.acquire_inference_lock();
        match state.backend.generate_stream(
            &summary_prompt,
            Some(&gen_cfg),
            Some(max_summary_tokens),
            None,
            true,
            &mut |piece, tok_id| {
                if state.is_shutting_down() || tok_id == u32::MAX {
                    return Ok(false);
                }
                if let Some(valid_str) = utf8_decoder.feed_token(piece) {
                    model_summary.push_str(&valid_str);
                }
                Ok(true)
            },
        ) {
            Ok(streamed) => {
                if let Some(flushed) = utf8_decoder.flush() {
                    model_summary.push_str(&flushed);
                }
                if model_summary.trim().is_empty() {
                    model_summary = streamed;
                }
            }
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "Responses compact stream generation fallback to ledger summary"
                );
            }
        }
        drop(infer_guard);
        model_summary
    })
    .await
    .map_err(|e| {
        ApiError::internal(
            format!("Responses compaction task failed: {e}"),
            names::ERROR_TYPE_SERVER,
        )
    })
}

/// Handle `POST /v1/responses/compact` with quota enforcement (`L106.C.1`, `L174.D.1`).
///
/// # Errors
/// Returns [`ApiError`] if the request body cannot be decoded or quota limits are violated.
pub async fn handle_responses_compact(
    State(state): State<Arc<AppState>>,
    auth_ext: Option<axum::Extension<AuthenticatedClient>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let req =
        super::decode_responses_request_async(&headers, &body, state.config.max_body_bytes).await?;
    let chosen_model = req
        .model
        .clone()
        .unwrap_or_else(|| state.backend.model_name().to_owned());
    let auth_key = resolve_authenticated_responses_key(&state, auth_ext.as_ref());

    let messages = build_chat_messages(&req);
    let full_transcript: String = messages
        .iter()
        .map(|m| format!("{:?}: {}", m.role, m.text_cow()))
        .collect::<Vec<_>>()
        .join("\n");
    let input_tokens = state
        .backend
        .encode(&full_transcript, false)
        .map_err(|err| {
            ApiError::internal(
                format!("Tokenizer encoding failed: {err}"),
                names::ERROR_TYPE_TOKENIZER,
            )
        })?
        .len();
    let mut max_summary_tokens = req
        .max_output_tokens
        .unwrap_or(DEFAULT_SUMMARY_MAX_TOKENS)
        .clamp(MIN_SUMMARY_MAX_TOKENS, MAX_SUMMARY_MAX_TOKENS);
    let mut budget_reservation = enforce_responses_model_and_reserve_budget(
        &state,
        auth_key.as_ref(),
        &chosen_model,
        input_tokens,
        &mut max_summary_tokens,
    )?;

    let (ledger_summary, ledger_meta) = summarize_responses_context_ledger(&messages);
    let summary_prompt = format!(
        "Condense conversation history into concise context ledger preserving paths, IDs, tool outputs, task state:\n{full_transcript}\n\nStructured Ledger:\n{ledger_summary}\nSummary:"
    );
    let model_summary =
        run_compact_summary_generation(Arc::clone(&state), summary_prompt, max_summary_tokens)
            .await?;
    let trimmed_model = model_summary.trim();
    let compacted_text =
        if trimmed_model.len() >= MIN_MODEL_SUMMARY_BYTES && !ledger_summary.is_empty() {
            format!("{trimmed_model}\n{ledger_summary}")
        } else {
            ledger_summary
        };
    let output_tokens = state
        .backend
        .encode(&compacted_text, false)
        .map_err(|err| {
            ApiError::internal(
                format!("Tokenizer encoding failed: {err}"),
                names::ERROR_TYPE_TOKENIZER,
            )
        })?
        .len()
        .max(1);
    if let Some(ref mut reservation) = budget_reservation {
        let total_u64 = (input_tokens.saturating_add(output_tokens)) as u64;
        let usage = reservation.commit_actual(total_u64);
        tracing::trace!(
            total_tokens = usage.total_tokens_used,
            "committed Responses compact token budget"
        );
    }
    let req_seq = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let created_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    Ok(Json(ResponsesCompactionResponseDto {
        id: format!("resp_compact_{req_seq:08x}"),
        object: OBJECT_RESPONSE_COMPACTION,
        created_at,
        model: &chosen_model,
        ledger: ledger_meta,
        output: [CompactMessageOutputDto {
            id: format!("msg_compact_{req_seq:08x}"),
            item_type: ITEM_TYPE_MESSAGE,
            role: ROLE_ASSISTANT,
            status: STATUS_COMPLETED,
            content: [CompactContentPartDto {
                part_type: PART_TYPE_OUTPUT_TEXT,
                text: &compacted_text,
            }],
        }],
        usage: ResponseUsageDto {
            input: input_tokens,
            output: output_tokens,
            total: input_tokens.saturating_add(output_tokens),
        },
    })
    .into_response())
}

/// Handle `POST /v1/responses/compact` without caller-supplied auth extension (`L106.C.1`).
///
/// # Errors
/// Returns [`ApiError`] if the request body cannot be decoded as a valid Responses request.
pub async fn handle_openai_responses_compact(
    state: State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    handle_responses_compact(state, None, headers, body).await
}
