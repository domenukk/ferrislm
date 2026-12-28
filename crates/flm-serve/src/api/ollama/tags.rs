//! Model tags, inspection metadata, version, and pull refusal handlers for Ollama.
//!
//! `GET /api/tags` and `POST /api/show` render exclusively from the backend's
//! [`ModelDescriptor`] and its declared [`ChatTemplateStyle`]. A value the backend cannot
//! establish is emitted as absent (`size`, `digest`, `modified_at`, `model_info` keys) or
//! empty (`details.*`, `license`, `template`, `parameters`) — never as a default constant
//! (`L84.E.3`).

#![forbid(unsafe_code)]

use std::{collections::HashMap, sync::Arc};

use axum::{Json, extract::State, response::Response};
use flm_tokenizer::{
    chat_template::markers,
    chat_template_dialects::{extended, granite},
};

use crate::{
    api::ollama::{
        dto::{
            OllamaModelDetails, OllamaModelInfoValue, OllamaModelTag, OllamaShowRequest,
            OllamaShowResponse, OllamaTagsResponse, OllamaVersionResponse,
        },
        iso8601::format_iso8601,
    },
    backend::{
        ChatTemplateStyle, ChatTemplateStyleError, ModelDescriptor, ModelDigest, ModelFormat,
    },
    error::ApiError,
    names,
    state::AppState,
};

/// Wire digest reported for a model whose descriptor carries no content digest yet.
const UNKNOWN_DIGEST_WIRE: &str = "sha256:unknown";

/// Verify if a requested model name matches the actively running model.
#[must_use]
pub fn check_model_match(requested: Option<&str>, current: &str) -> bool {
    let Some(req) = requested else {
        return true;
    };
    if req.is_empty() {
        return true;
    }
    req == current
        || req.strip_suffix(names::TAG_LATEST) == Some(current)
        || current.strip_suffix(names::TAG_LATEST) == Some(req)
}

/// Append `:latest` to a model name that carries no tag.
fn tagged_model_name(current_model: &str) -> String {
    if current_model.contains(':') {
        current_model.to_owned()
    } else {
        format!("{current_model}{}", names::TAG_LATEST)
    }
}

/// Render a known parameter count as Ollama's human label (`8.2B`, `494M`, else the raw count).
#[must_use]
pub fn format_parameter_size(count: u64) -> String {
    if count >= names::PARAMETER_COUNT_PER_BILLION {
        let units = count.div_euclid(names::PARAMETER_COUNT_PER_BILLION);
        let tenths = count
            .rem_euclid(names::PARAMETER_COUNT_PER_BILLION)
            .saturating_mul(names::PARAMETER_SIZE_TENTHS_PER_UNIT)
            .div_euclid(names::PARAMETER_COUNT_PER_BILLION);
        format!(
            "{units}{}{tenths}{}",
            names::PARAMETER_SIZE_DECIMAL_SEPARATOR,
            names::PARAMETER_SIZE_SUFFIX_BILLION
        )
    } else if count >= names::PARAMETER_COUNT_PER_MILLION {
        format!(
            "{}{}",
            count.div_euclid(names::PARAMETER_COUNT_PER_MILLION),
            names::PARAMETER_SIZE_SUFFIX_MILLION
        )
    } else {
        count.to_string()
    }
}

/// Ollama wire mapping of a typed-absent text field: the wire shape requires a string, so an
/// unknown value (`None`) is emitted as the empty string — never as a placeholder constant.
fn wire_text(value: Option<&str>) -> String {
    value.map_or_else(String::new, str::to_owned)
}

/// Render Ollama `details` from the descriptor; unknown values are empty strings / lists.
#[must_use]
pub fn render_details(descriptor: &ModelDescriptor) -> OllamaModelDetails {
    let parameter_size = descriptor.parameter_count.map(format_parameter_size);
    OllamaModelDetails {
        parent_model: String::new(),
        format: wire_text(descriptor.format.map(ModelFormat::wire_name)),
        family: wire_text(descriptor.family.as_deref()),
        families: descriptor.family.iter().cloned().collect(),
        parameter_size: wire_text(parameter_size.as_deref()),
        quantization_level: wire_text(descriptor.quantization.as_deref()),
    }
}

/// Ollama Modelfile `template` and `parameters` texts rendered from a chat template style.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedModelfileTemplate {
    /// Go-template rendering of the style's system / prompt / assistant blocks.
    pub template: String,
    /// Modelfile `parameters` lines (the style's stop sequence).
    pub parameters: String,
}

impl RenderedModelfileTemplate {
    /// Both texts empty: the backend has not declared a style, so nothing is rendered.
    #[must_use]
    pub const fn undeclared() -> Self {
        Self {
            template: String::new(),
            parameters: String::new(),
        }
    }
}

struct StandardModelfileSpec {
    preamble: &'static str,
    sys_open: &'static str,
    sys_close: &'static str,
    user_open: &'static str,
    user_close: &'static str,
    asst_open: &'static str,
    stop_marker: &'static str,
    mandatory_system: bool,
}

fn build_standard_modelfile(spec: &StandardModelfileSpec) -> RenderedModelfileTemplate {
    let sys_block = if spec.mandatory_system {
        format!(
            "{sys_open}{system}{sys_close}",
            sys_open = spec.sys_open,
            system = names::OLLAMA_TPL_SYSTEM,
            sys_close = spec.sys_close,
        )
    } else {
        format!(
            "{if_system}{sys_open}{system}{sys_close}{end}",
            if_system = names::OLLAMA_TPL_IF_SYSTEM,
            sys_open = spec.sys_open,
            system = names::OLLAMA_TPL_SYSTEM,
            sys_close = spec.sys_close,
            end = names::OLLAMA_TPL_END,
        )
    };
    RenderedModelfileTemplate {
        template: format!(
            "{preamble}{sys_block}{if_prompt}{user_open}{prompt}{user_close}{end}{asst_open}",
            preamble = spec.preamble,
            if_prompt = names::OLLAMA_TPL_IF_PROMPT,
            user_open = spec.user_open,
            prompt = names::OLLAMA_TPL_PROMPT,
            user_close = spec.user_close,
            end = names::OLLAMA_TPL_END,
            asst_open = spec.asst_open,
        ),
        parameters: format!(
            "{}{}{}",
            names::OLLAMA_PARAM_STOP_PREFIX,
            spec.stop_marker,
            names::OLLAMA_PARAM_STOP_SUFFIX,
        ),
    }
}

const fn standard_modelfile_spec(style: ChatTemplateStyle) -> Option<StandardModelfileSpec> {
    const GIGACHAT4_ASST_OPEN_THINK: &str = "assistant<|role_sep|>\n<think>";
    const CHATML_SYS_OPEN: &str = "<|im_start|>system\n";
    const CHATML_USER_OPEN: &str = "<|im_start|>user\n";
    const CHATML_ASST_OPEN: &str = "<|im_start|>assistant\n";
    const CHATML_TURN_CLOSE_NL: &str = "<|im_end|>\n";
    const GEMMA4_SYS_OPEN: &str = "<|turn>system\n";
    const GEMMA4_USER_OPEN: &str = "<|turn>user\n";
    const GEMMA4_MODEL_OPEN: &str = "<|turn>model\n";

    match style {
        ChatTemplateStyle::Bailing
        | ChatTemplateStyle::DeepSeek3
        | ChatTemplateStyle::Ministral
        | ChatTemplateStyle::Harmony => Some(StandardModelfileSpec {
            preamble: "",
            sys_open: "<role>SYSTEM</role>",
            sys_close: markers::ROLE_BLOCK_END,
            user_open: "<role>HUMAN</role>",
            user_close: markers::ROLE_BLOCK_END,
            asst_open: markers::BAILING_ASSISTANT_START,
            stop_marker: markers::ROLE_BLOCK_END,
            mandatory_system: false,
        }),
        ChatTemplateStyle::ChatMl | ChatTemplateStyle::Qwen3Coder => Some(StandardModelfileSpec {
            preamble: "",
            sys_open: CHATML_SYS_OPEN,
            sys_close: CHATML_TURN_CLOSE_NL,
            user_open: CHATML_USER_OPEN,
            user_close: CHATML_TURN_CLOSE_NL,
            asst_open: CHATML_ASST_OPEN,
            stop_marker: names::CHATML_TURN_END_MARKER,
            mandatory_system: false,
        }),
        ChatTemplateStyle::Gemma2 => None,
        ChatTemplateStyle::Glm4 => Some(StandardModelfileSpec {
            preamble: extended::GLM4_HEADER,
            sys_open: extended::GLM4_SYSTEM_START,
            sys_close: "",
            user_open: extended::GLM4_USER_START,
            user_close: "",
            asst_open: extended::GLM4_ASSISTANT_START,
            stop_marker: extended::GLM4_TURN_CLOSE_MARKER,
            mandatory_system: false,
        }),
        ChatTemplateStyle::Phi3 => Some(StandardModelfileSpec {
            preamble: "",
            sys_open: extended::PHI3_SYSTEM_START,
            sys_close: extended::PHI3_END_NL,
            user_open: extended::PHI3_USER_START,
            user_close: extended::PHI3_END_NL,
            asst_open: extended::PHI3_ASSISTANT_START,
            stop_marker: extended::PHI3_END_MARKER,
            mandatory_system: false,
        }),
        ChatTemplateStyle::Phi4 => Some(StandardModelfileSpec {
            preamble: "",
            sys_open: extended::PHI4_SYSTEM_START,
            sys_close: extended::PHI4_IM_END,
            user_open: extended::PHI4_USER_START,
            user_close: extended::PHI4_IM_END,
            asst_open: extended::PHI4_ASSISTANT_START,
            stop_marker: extended::PHI4_IM_END,
            mandatory_system: false,
        }),
        ChatTemplateStyle::Granite => Some(StandardModelfileSpec {
            preamble: "",
            sys_open: granite::GRANITE_SYSTEM_START,
            sys_close: granite::GRANITE_TURN_CLOSE_NL,
            user_open: granite::GRANITE_USER_START,
            user_close: granite::GRANITE_TURN_CLOSE_NL,
            asst_open: granite::GRANITE_ASSISTANT_START,
            stop_marker: granite::GRANITE_TURN_CLOSE,
            mandatory_system: false,
        }),
        ChatTemplateStyle::Kimi => Some(StandardModelfileSpec {
            preamble: "",
            sys_open: extended::KIMI_SYSTEM_START,
            sys_close: extended::KIMI_IM_END,
            user_open: extended::KIMI_USER_START,
            user_close: extended::KIMI_IM_END,
            asst_open: extended::KIMI_ASSISTANT_START,
            stop_marker: extended::KIMI_IM_END,
            mandatory_system: false,
        }),
        ChatTemplateStyle::GigaChat4 => Some(StandardModelfileSpec {
            preamble: "",
            sys_open: extended::GIGACHAT4_SYSTEM_START,
            sys_close: extended::GIGACHAT4_MESSAGE_SEP,
            user_open: extended::GIGACHAT4_USER_START,
            user_close: extended::GIGACHAT4_MESSAGE_SEP,
            asst_open: GIGACHAT4_ASST_OPEN_THINK,
            stop_marker: extended::GIGACHAT4_MESSAGE_SEP_MARKER,
            mandatory_system: true,
        }),
        ChatTemplateStyle::Inkling2 => Some(StandardModelfileSpec {
            preamble: "",
            sys_open: "<|message_system|><|content_text|>",
            sys_close: flm_tokenizer::chat_template::dialects::inkling2::INKLING2_END_MESSAGE,
            user_open: "<|message_user|><|content_text|>",
            user_close: flm_tokenizer::chat_template::dialects::inkling2::INKLING2_END_MESSAGE,
            asst_open: "",
            stop_marker: ChatTemplateStyle::Inkling2.turn_close_marker(),
            mandatory_system: false,
        }),
        ChatTemplateStyle::Gemma4 => Some(StandardModelfileSpec {
            preamble: "",
            sys_open: GEMMA4_SYS_OPEN,
            sys_close: markers::GEMMA4_TURN_CLOSE,
            user_open: GEMMA4_USER_OPEN,
            user_close: markers::GEMMA4_TURN_CLOSE,
            asst_open: GEMMA4_MODEL_OPEN,
            stop_marker: ChatTemplateStyle::Gemma4.turn_close_marker(),
            mandatory_system: false,
        }),
    }
}

/// Render the Ollama Modelfile view of the backend's declared chat template style.
#[must_use]
pub fn render_modelfile_template(
    style: &Result<ChatTemplateStyle, ChatTemplateStyleError>,
) -> RenderedModelfileTemplate {
    let Ok(resolved_style) = style else {
        return RenderedModelfileTemplate::undeclared();
    };
    if let Some(spec) = standard_modelfile_spec(*resolved_style) {
        return build_standard_modelfile(&spec);
    }
    RenderedModelfileTemplate {
        template: format!(
            "{if_prompt}{user_start}{if_system}{system}{nl}{nl}{end}{prompt}{turn_close_nl}{end}{model_start}",
            if_prompt = names::OLLAMA_TPL_IF_PROMPT,
            user_start = extended::GEMMA2_USER_START,
            if_system = names::OLLAMA_TPL_IF_SYSTEM,
            system = names::OLLAMA_TPL_SYSTEM,
            nl = names::NEWLINE,
            end = names::OLLAMA_TPL_END,
            prompt = names::OLLAMA_TPL_PROMPT,
            turn_close_nl = extended::GEMMA2_TURN_CLOSE_NL,
            model_start = extended::GEMMA2_MODEL_START,
        ),
        parameters: format!(
            "{}{}{}",
            names::OLLAMA_PARAM_STOP_PREFIX,
            extended::GEMMA2_TURN_CLOSE,
            names::OLLAMA_PARAM_STOP_SUFFIX,
        ),
    }
}

/// Handle `GET /api/tags` request listing local models and compiled/copied aliases (`L137.F.2`).
pub async fn handle_tags(State(state): State<Arc<AppState>>) -> Json<OllamaTagsResponse> {
    let name = tagged_model_name(state.backend.model_name());
    let descriptor = state.backend.model_descriptor();

    let digest = descriptor.digest.as_ref().map(ModelDigest::to_wire_string);

    let mut models = vec![OllamaModelTag {
        name: name.clone(),
        model: name.clone(),
        modified_at: descriptor.modified_at.map(format_iso8601),
        size: descriptor.size_bytes,
        digest,
        details: render_details(&descriptor),
    }];

    for alias in crate::api::ollama::lifecycle::list_ollama_aliases_for_state(&state) {
        if alias.name == name {
            continue;
        }
        let mut details = render_details(&descriptor);
        details.parent_model.clone_from(&alias.from);
        if let Some(ref q) = alias.quantize {
            details.quantization_level.clone_from(q);
        }
        models.push(OllamaModelTag {
            name: alias.name.clone(),
            model: alias.name,
            modified_at: Some(format_iso8601(alias.modified_at)),
            size: alias.size_bytes.or(descriptor.size_bytes),
            digest: Some(alias.digest),
            details,
        });
    }

    Json(OllamaTagsResponse { models })
}

/// Tracks whether the active model is currently resident (`true`) or unloaded via `keep_alive: 0` (`false`).
static OLLAMA_MODEL_LOADED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(true);

/// Update the simulated Ollama model residency flag (`L106.C.2`).
pub fn set_ollama_model_loaded(loaded: bool) {
    OLLAMA_MODEL_LOADED.store(loaded, std::sync::atomic::Ordering::SeqCst);
}

/// Query whether the Ollama model is currently marked resident (`L106.C.2`).
#[must_use]
pub fn is_ollama_model_loaded() -> bool {
    OLLAMA_MODEL_LOADED.load(std::sync::atomic::Ordering::SeqCst)
}

/// Format an [`ApiError`] into Ollama's flat `{"error": "<message>"}` JSON envelope (`L106.C.2`).
#[must_use]
pub fn ollama_error_response(err: &ApiError) -> Response {
    use axum::response::IntoResponse;
    let status = err.http_status();
    let msg = err.to_error_response().error.message;
    (
        status,
        Json(crate::api::ollama::FlatErrorBody { error: &msg }),
    )
        .into_response()
}

/// Handle `HEAD /api/tags` readiness probe (`L106.C.2`).
pub async fn handle_head_tags() -> http::StatusCode {
    http::StatusCode::OK
}

/// Handle `HEAD /api/version` readiness probe (`L106.C.2`).
pub async fn handle_head_version() -> http::StatusCode {
    http::StatusCode::OK
}

/// Handle `POST /api/show` request returning model metadata (`L106.C.2`, `L137.F.2`).
pub async fn handle_show(
    State(state): State<Arc<AppState>>,
    Json(request): Json<OllamaShowRequest>,
) -> Response {
    use axum::response::IntoResponse;
    let current_model = state.backend.model_name();
    let req_name = request.name.as_deref().or(request.model.as_deref());
    let alias_entry = req_name
        .and_then(|n| crate::api::ollama::lifecycle::find_ollama_alias_for_state(&state, n));

    if alias_entry.is_none() && !check_model_match(req_name, current_model) {
        return ollama_error_response(&ApiError::not_found(format!(
            "{}: '{}'",
            names::MSG_MODEL_NOT_FOUND,
            req_name.unwrap_or("")
        )));
    }

    let descriptor = state.backend.model_descriptor();
    let rendered = render_modelfile_template(&state.backend.chat_template_style());

    let mut model_info = HashMap::new();
    if let Some(ref family) = descriptor.family {
        model_info.insert(
            names::ARCH_KEY_ARCHITECTURE.to_owned(),
            OllamaModelInfoValue::from(family.clone()),
        );
    }
    if let Some(count) = descriptor.parameter_count {
        model_info.insert(
            names::ARCH_KEY_PARAMETER_COUNT.to_owned(),
            OllamaModelInfoValue::from(count),
        );
    }

    if let Some(alias) = alias_entry {
        let mut details = render_details(&descriptor);
        details.parent_model.clone_from(&alias.from);
        if let Some(ref q) = alias.quantize {
            details.quantization_level.clone_from(q);
        }
        let parameters_str = if alias.parameters.is_empty() {
            rendered.parameters
        } else {
            alias
                .parameters
                .iter()
                .map(|(k, v)| format!("{k} {v}"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        return Json(OllamaShowResponse {
            license: alias
                .license
                .unwrap_or_else(|| wire_text(descriptor.license.as_deref())),
            modelfile: alias.modelfile,
            parameters: parameters_str,
            template: alias.template.unwrap_or(rendered.template),
            system: alias
                .system
                .unwrap_or_else(|| names::DEFAULT_SYSTEM_PROMPT.to_owned()),
            details,
            model_info,
            capabilities: vec![
                "completion".to_owned(),
                "tools".to_owned(),
                "thinking".to_owned(),
            ],
        })
        .into_response();
    }

    Json(OllamaShowResponse {
        license: wire_text(descriptor.license.as_deref()),
        modelfile: format!(
            "{}{current_model}{}",
            names::MODELFILE_TEMPLATE_PREFIX,
            names::NEWLINE
        ),
        parameters: rendered.parameters,
        template: rendered.template,
        system: names::DEFAULT_SYSTEM_PROMPT.to_owned(),
        details: render_details(&descriptor),
        model_info,
        capabilities: vec![
            "completion".to_owned(),
            "tools".to_owned(),
            "thinking".to_owned(),
        ],
    })
    .into_response()
}

fn query_mounted_model_size_bytes(model_name_or_path: &str) -> Option<u64> {
    let trimmed = model_name_or_path.trim();
    if trimmed.is_empty() {
        return None;
    }
    let path = std::path::Path::new(trimmed);
    if path.is_file() {
        return match std::fs::metadata(path) {
            Ok(m) if m.len() > 0 => Some(m.len()),
            Ok(_) => None,
            Err(err) => {
                tracing::trace!(error = %err, "failed reading model file metadata");
                None
            }
        };
    }
    if path.is_dir() {
        let entries = match std::fs::read_dir(path) {
            Ok(rd) => rd,
            Err(err) => {
                tracing::trace!(error = %err, "failed reading model directory");
                return None;
            }
        };
        let mut sum = 0_u64;
        for entry_res in entries {
            match entry_res {
                Ok(entry) => match entry.metadata() {
                    Ok(meta) if meta.is_file() => {
                        sum = sum.saturating_add(meta.len());
                    }
                    Ok(_) => {}
                    Err(err) => {
                        tracing::trace!(error = %err, "failed reading model dir entry metadata");
                    }
                },
                Err(err) => {
                    tracing::trace!(error = %err, "failed reading model dir entry");
                }
            }
        }
        return (sum > 0).then_some(sum);
    }
    None
}

/// Handle `GET /api/ps` returning currently loaded models, `size_vram`, `context_length`,
/// `expires_at` per `keep_alive`, and streaming MoE residency telemetry (`L106.C.2`, `L137.F.2`, `L145.B.2`).
pub async fn handle_ps(
    State(state): State<Arc<AppState>>,
) -> Json<crate::api::ollama::dto::OllamaPsResponse> {
    use crate::api::ollama::dto::{
        OllamaPsModelEntry, OllamaPsResponse, OllamaStreamingMoeTelemetry,
    };

    let primary_loaded = crate::api::ollama::lifecycle::is_ollama_model_loaded_for_state(&state);
    let router_loaded = crate::api::llamacpp::loaded_router_models_for_state(&state);
    if !primary_loaded && router_loaded.is_empty() {
        return Json(OllamaPsResponse { models: Vec::new() });
    }

    let name = tagged_model_name(state.backend.model_name());
    let descriptor = state.backend.model_descriptor();
    let expires = crate::api::ollama::lifecycle::ollama_expires_at_for_state(&state);

    let pool_used = state
        .memory_pool_used_bytes
        .load(std::sync::atomic::Ordering::Relaxed);
    let disk_size = descriptor
        .size_bytes
        .or_else(|| query_mounted_model_size_bytes(state.backend.model_name()))
        .or_else(|| {
            crate::api::ollama::lifecycle::list_ollama_aliases_for_state(&state)
                .into_iter()
                .find_map(|a| {
                    a.size_bytes
                        .or_else(|| query_mounted_model_size_bytes(&a.from))
                })
        })
        .or(descriptor.parameter_count)
        .unwrap_or(pool_used);
    let resident_vram = if pool_used > 0 {
        pool_used.min(disk_size.max(pool_used))
    } else {
        disk_size
    };
    let digest = descriptor.digest.as_ref().map_or_else(
        || UNKNOWN_DIGEST_WIRE.to_owned(),
        ModelDigest::to_wire_string,
    );
    let hits = state
        .prefix_cache_hits
        .load(std::sync::atomic::Ordering::Relaxed);
    let misses = state
        .prefix_cache_misses
        .load(std::sync::atomic::Ordering::Relaxed);
    let total_lookups = hits.saturating_add(misses);
    let observed_cache_hit_rate = match (u32::try_from(hits), u32::try_from(total_lookups)) {
        (Ok(h), Ok(t)) if t > 0 => f64::from(h) / f64::from(t),
        _ => 0.0,
    };
    let prompt_toks = state
        .total_prompt_tokens
        .load(std::sync::atomic::Ordering::Relaxed);
    let reused_toks = state
        .total_prefix_reused_tokens
        .load(std::sync::atomic::Ordering::Relaxed);
    let observed_prerouter_rate = match (
        u32::try_from(reused_toks.min(prompt_toks)),
        u32::try_from(prompt_toks),
    ) {
        (Ok(r), Ok(p)) if p > 0 => f64::from(r) / f64::from(p),
        _ => 0.0,
    };

    let base_moe = OllamaStreamingMoeTelemetry {
        execution_class: "E3b_ActiveSetSlotPool".to_owned(),
        disk_expert_bytes: disk_size.saturating_sub(resident_vram),
        slot_pool_bytes: resident_vram.min(disk_size),
        peak_rss_bytes: resident_vram,
        expert_cache_hit_rate: observed_cache_hit_rate,
        prerouter_hit_rate: observed_prerouter_rate,
        active_lora_adapters: Vec::new(),
    };

    let mut models = Vec::new();
    if primary_loaded {
        models.push(OllamaPsModelEntry {
            name: name.clone(),
            model: name,
            size: disk_size,
            size_vram: resident_vram,
            digest,
            details: render_details(&descriptor),
            expires_at: format_iso8601(expires),
            context_length: state.config.max_tokens_cap,
            streaming_moe: base_moe.clone(),
        });
    }

    for extra in router_loaded {
        let tagged_extra = tagged_model_name(&extra.model);
        if models.iter().any(|m| m.name == tagged_extra) {
            if let Some(existing) = models.iter_mut().find(|m| m.name == tagged_extra) {
                existing.size = extra.size;
                existing.size_vram = extra.size_vram;
                existing.context_length = extra.context_length;
                existing.expires_at = extra.expires_at;
            }
            continue;
        }
        models.push(OllamaPsModelEntry {
            name: tagged_extra.clone(),
            model: tagged_extra,
            size: extra.size,
            size_vram: extra.size_vram,
            digest: extra.digest,
            details: render_details(&descriptor),
            expires_at: extra.expires_at,
            context_length: extra.context_length,
            streaming_moe: OllamaStreamingMoeTelemetry {
                disk_expert_bytes: extra.size.saturating_sub(extra.size_vram),
                peak_rss_bytes: extra.size_vram,
                ..base_moe.clone()
            },
        });
    }

    Json(OllamaPsResponse { models })
}

/// Handle `POST /api/embed` and `POST /api/embeddings` (`L106.C.2`, `L137.F.2`, `L145.B.2`).
pub async fn handle_embed(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    Json(request): Json<crate::api::ollama::dto::OllamaEmbedRequest>,
) -> Response {
    use std::time::Instant;

    use axum::response::IntoResponse;

    use crate::api::ollama::dto::{OllamaDuration, OllamaEmbedInput, OllamaEmbedResponse};

    let start = Instant::now();
    let current_model = state.backend.model_name();
    let is_alias = request.model.as_deref().is_some_and(|m| {
        crate::api::ollama::lifecycle::find_ollama_alias_for_state(&state, m).is_some()
    });
    if !is_alias && !check_model_match(request.model.as_deref(), current_model) {
        return ollama_error_response(&ApiError::not_found(format!(
            "{}: '{}'",
            names::MSG_MODEL_NOT_FOUND,
            request.model.as_deref().unwrap_or("")
        )));
    }

    let inputs: Vec<String> = match request.input {
        OllamaEmbedInput::Single(s) => vec![s],
        OllamaEmbedInput::Batch(v) => v,
    };
    if inputs.is_empty() || inputs.iter().all(String::is_empty) {
        if request
            .keep_alive
            .as_ref()
            .is_some_and(OllamaDuration::is_zero)
        {
            let mut unload_reservation = match state.authorize_and_reserve_model_quota(
                client.as_ref().map(|axum::Extension(c)| c),
                request.model.as_deref(),
                1,
                0,
            ) {
                Ok((_cap, res)) => res,
                Err(err) => return ollama_error_response(&err),
            };
            if let Some(ref mut reservation) = unload_reservation {
                let usage = reservation.commit_actual(1);
                tracing::trace!(
                    requests_last_minute = usage.requests_last_minute,
                    "committed ollama embed unload quota usage"
                );
            }
            crate::api::ollama::lifecycle::apply_ollama_keep_alive_for_state(
                &state,
                request.keep_alive.as_ref(),
            );
            return Json(OllamaEmbedResponse {
                model: current_model.to_owned(),
                embeddings: Vec::new(),
                embedding: None,
                total_duration: 1,
                load_duration: 1,
                prompt_eval_count: 0,
            })
            .into_response();
        }
        return ollama_error_response(&ApiError::bad_request("input must not be empty"));
    }

    let est_tokens: usize = inputs
        .iter()
        .map(|s| s.len().div_ceil(4).max(1))
        .sum::<usize>()
        .max(1);
    let mut budget_reservation = match state.authorize_and_reserve_model_quota(
        client.as_ref().map(|axum::Extension(c)| c),
        request.model.as_deref(),
        est_tokens,
        0,
    ) {
        Ok((_cap, res)) => res,
        Err(err) => return ollama_error_response(&err),
    };

    crate::api::ollama::lifecycle::mark_ollama_model_loaded_for_state(&state);

    let dims = request.dimensions.unwrap_or(64).clamp(1, 4096);
    let mut embeddings = Vec::with_capacity(inputs.len());
    let mut prompt_eval_count = 0usize;

    for text in &inputs {
        let toks = match state.backend.encode(text, false) {
            Ok(t) if !t.is_empty() => t,
            Ok(_) => vec![1],
            Err(err) => {
                return ollama_error_response(&ApiError::internal(
                    format!("Failed to tokenize input for ollama embed: {err}"),
                    names::ERROR_TYPE_TOKENIZER,
                ));
            }
        };
        prompt_eval_count = prompt_eval_count.saturating_add(toks.len().max(1));
        let vec = match state.backend.embed(&toks, dims) {
            Ok(v) => v,
            Err(err) => {
                return ollama_error_response(&ApiError::internal(
                    format!("Failed to compute ollama embedding: {err}"),
                    names::ERROR_TYPE_INFERENCE,
                ));
            }
        };
        embeddings.push(vec);
    }

    if let Some(ref mut reservation) = budget_reservation {
        let usage = reservation.commit_actual((prompt_eval_count.max(1)) as u64);
        tracing::trace!(
            requests_last_minute = usage.requests_last_minute,
            "committed ollama embeddings quota usage"
        );
    }
    crate::api::ollama::lifecycle::apply_ollama_keep_alive_for_state(
        &state,
        request.keep_alive.as_ref(),
    );

    let total_duration = u64::try_from(start.elapsed().as_nanos()).unwrap_or(1);
    let embedding = embeddings.first().cloned();
    Json(OllamaEmbedResponse {
        model: current_model.to_owned(),
        embeddings,
        embedding,
        total_duration,
        load_duration: 1_000,
        prompt_eval_count,
    })
    .into_response()
}

/// Handle `GET /api/version` returning Ollama runtime version.
pub async fn handle_version() -> Json<OllamaVersionResponse> {
    Json(OllamaVersionResponse {
        version: names::DEFAULT_OLLAMA_VERSION.to_owned(),
    })
}

/// Handle `POST /api/pull` returning intentional refusal error.
///
/// # Errors
/// Always returns [`ApiError::NotImplemented`] per `docs/design/serve.md` §16.2.
pub async fn handle_pull() -> Result<Response, ApiError> {
    Err(ApiError::not_implemented(names::ERR_MSG_PULL_UNSUPPORTED))
}

#[cfg(test)]
mod tests {
    use flm_tokenizer::{
        ChatMessage, chat_template_md_tmpl::MdTmplChatTemplate,
        convert_ollama_go_template_to_md_tmpl,
    };

    use super::*;

    const OLLAMA_TPL_IF_PREFIX: &str = "{{ if ";

    #[test]
    fn parameter_size_label_matches_ollama_human_number() {
        assert_eq!(format_parameter_size(8_190_000_000), "8.1B");
        assert_eq!(format_parameter_size(1_000_000_000), "1.0B");
        assert_eq!(format_parameter_size(494_000_000), "494M");
        assert_eq!(format_parameter_size(12_345), "12345");
    }

    #[test]
    fn unknown_descriptor_renders_empty_details() {
        let details = render_details(&ModelDescriptor::unknown());
        assert_eq!(details, OllamaModelDetails::default());
    }

    #[test]
    fn modelfile_template_follows_declared_style() {
        let bailing = render_modelfile_template(&Ok(ChatTemplateStyle::Bailing));
        assert!(bailing.template.contains(markers::ROLE_START));
        assert!(bailing.parameters.contains(markers::ROLE_BLOCK_END));
        let chatml = render_modelfile_template(&Ok(ChatTemplateStyle::ChatMl));
        assert!(chatml.template.contains(names::CHATML_TURN_START_MARKER));
        assert!(chatml.parameters.contains(names::CHATML_TURN_END_MARKER));
        let undeclared = render_modelfile_template(&Err(ChatTemplateStyleError::Undeclared {
            model: "remote".to_owned(),
        }));
        assert_eq!(undeclared, RenderedModelfileTemplate::undeclared());
        let g4 = render_modelfile_template(&Ok(ChatTemplateStyle::GigaChat4));
        assert!(
            g4.template
                .starts_with("system<|role_sep|>\n{{ .System }}<|message_sep|>\n\n"),
            "GigaChat4 modelfile must emit mandatory system block: {}",
            g4.template
        );
        assert!(
            g4.template.ends_with("assistant<|role_sep|>\n<think>"),
            "GigaChat4 modelfile must open trailing <think>: {}",
            g4.template
        );
    }

    #[test]
    fn modelfile_templates_are_balanced_and_convertible_for_all_styles() {
        const ALL_STYLES: [ChatTemplateStyle; 15] = [
            ChatTemplateStyle::Bailing,
            ChatTemplateStyle::ChatMl,
            ChatTemplateStyle::Gemma2,
            ChatTemplateStyle::Gemma4,
            ChatTemplateStyle::Glm4,
            ChatTemplateStyle::Phi3,
            ChatTemplateStyle::Phi4,
            ChatTemplateStyle::Kimi,
            ChatTemplateStyle::GigaChat4,
            ChatTemplateStyle::Inkling2,
            ChatTemplateStyle::Qwen3Coder,
            ChatTemplateStyle::DeepSeek3,
            ChatTemplateStyle::Ministral,
            ChatTemplateStyle::Harmony,
            ChatTemplateStyle::Granite,
        ];

        let sample_msgs = [
            ChatMessage::system("Be concise."),
            ChatMessage::user("Hello"),
        ];

        for style in ALL_STYLES {
            // Exhaustive guard so any new ChatTemplateStyle variant must be added to ALL_STYLES.
            match style {
                ChatTemplateStyle::Bailing
                | ChatTemplateStyle::ChatMl
                | ChatTemplateStyle::Gemma2
                | ChatTemplateStyle::Gemma4
                | ChatTemplateStyle::Glm4
                | ChatTemplateStyle::Phi3
                | ChatTemplateStyle::Phi4
                | ChatTemplateStyle::Kimi
                | ChatTemplateStyle::GigaChat4
                | ChatTemplateStyle::Inkling2
                | ChatTemplateStyle::Qwen3Coder
                | ChatTemplateStyle::DeepSeek3
                | ChatTemplateStyle::Ministral
                | ChatTemplateStyle::Harmony
                | ChatTemplateStyle::Granite => {}
            }
            let rendered = render_modelfile_template(&Ok(style));
            let if_count = rendered.template.matches(OLLAMA_TPL_IF_PREFIX).count();
            let end_count = rendered.template.matches(names::OLLAMA_TPL_END).count();
            assert!(
                if_count > 0,
                "style {style:?} template must open at least one Go conditional block: {}",
                rendered.template
            );
            assert_eq!(
                if_count, end_count,
                "style {style:?} template has unbalanced Go template blocks ({if_count} `{{{{ if ` vs {end_count} `{{{{ end }}}}`): {}",
                rendered.template
            );
            let md_tmpl =
                convert_ollama_go_template_to_md_tmpl(&rendered.template).unwrap_or_else(|err| {
                    panic!(
                        "style {style:?} template failed Go->md-tmpl conversion ({err}): {}",
                        rendered.template
                    )
                });
            let compiled = MdTmplChatTemplate::compile(&md_tmpl).unwrap_or_else(|err| {
                panic!("style {style:?} converted md-tmpl failed compile ({err}): {md_tmpl}")
            });
            assert!(
                !compiled.source().is_empty(),
                "style {style:?} compiled md-tmpl source must not be empty"
            );
            let prompt = compiled.render(&sample_msgs, true).unwrap_or_else(|err| {
                panic!("style {style:?} converted md-tmpl failed render ({err})")
            });
            assert!(
                !prompt.is_empty(),
                "style {style:?} rendered prompt must not be empty"
            );
            assert!(
                !rendered.parameters.is_empty(),
                "style {style:?} must emit stop parameter"
            );
        }
    }
}
