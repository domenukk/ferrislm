//! Stream idle watchdog, `thinking_budget` governor, Radix KV page alignment,
//! and provider JSON schema sanitization for [`AgentLoop`] (`L83.D.5`, `L85.C.5`).

use super::{
    AgentLoop, DEFAULT_GENERATION_TEMPERATURE, DEFAULT_GENERATION_TOP_P, StepContext,
    budgets::{AgentStats, FinishReason},
    events::AgentLoopEvent,
    stream::GenerationStream,
};
use crate::{
    backend::{GenerateRequest, InferenceBackend},
    config::SessionExecutionMode,
    message::Message,
    types::SessionId,
};

/// Per-chunk stream idle watchdog timeout on `handle.next_event` (`L83.D.5`, `L164.B.4`).
///
/// Single source of truth for every agent loop surface (`flm-agent` `AgentLoop`, `flm-chat` turn
/// streaming). Sized for slow-device prefill before the first token; the agent loop additionally
/// clamps each wait to the remaining wall-clock budget.
pub const DEFAULT_STREAM_IDLE_TIMEOUT: std::time::Duration = std::time::Duration::from_mins(6);
/// Radix KV cache page size in tokens (`64` tokens per page) for prefix alignment (`L81.I`, `L83.D.5`).
pub const RADIX_PAGE_TOKEN_ALIGNMENT: usize = 64;
/// Estimated characters per token used for Radix KV page boundary alignment (`4` bytes/token).
pub const CHARS_PER_RADIX_TOKEN: usize = 4;
/// Byte alignment corresponding to one [`RADIX_PAGE_TOKEN_ALIGNMENT`] page (`256` bytes).
pub const RADIX_PAGE_BYTE_ALIGNMENT: usize = RADIX_PAGE_TOKEN_ALIGNMENT * CHARS_PER_RADIX_TOKEN;
/// Minimum output token headroom (`1024` tokens) reserved for tool calls and responses after `<think>` (`L81.M`, `L83.D.5`).
pub const THINKING_BUDGET_TOOL_HEADROOM_TOKENS: usize = 1024;
/// Default maximum context window (`32_768` tokens) used when governing thinking token budgets (`L81.M`, `L83.D.5`).
pub const DEFAULT_GOVERNOR_MAX_CONTEXT_TOKENS: usize = 32_768;
/// Default remaining output token budget (`8_192` tokens) when `max_tokens` is unspecified (`L81.M`, `L83.D.5`).
pub const DEFAULT_GOVERNOR_REMAINING_TOKENS: usize = 8_192;

pub use super::schema_sanitize::{
    IsGeminiNativeProtocol, ProviderSchemaTarget, normalize_mcp_input_schema,
};

const SUBSTR_GEMINI: &str = "gemini";
const SUBSTR_GEMINI_API_HOST: &str = "generativelanguage.googleapis.com";
const SUBSTR_CLAUDE: &str = "claude";
const SUBSTR_ANTHROPIC: &str = "anthropic";

impl ProviderSchemaTarget {
    /// Infers the target provider schema dialect from a model identifier.
    #[must_use]
    pub fn from_model_id(model_id: &str) -> Self {
        Self::from_protocol_endpoint_and_model(false, false, "", model_id)
    }

    /// Infers the target provider schema dialect from protocol flags, endpoint URL, and model identifier (`L81.H`).
    #[must_use]
    pub fn from_protocol_endpoint_and_model(
        is_gemini_protocol: bool,
        is_anthropic_protocol: bool,
        endpoint_url: &str,
        model_id: &str,
    ) -> Self {
        let ep_lower = endpoint_url.to_ascii_lowercase();
        let model_lower = model_id.to_ascii_lowercase();
        if is_gemini_protocol
            || ep_lower.contains(SUBSTR_GEMINI_API_HOST)
            || model_lower.contains(SUBSTR_GEMINI)
        {
            Self::Gemini
        } else if is_anthropic_protocol
            || ep_lower.contains(SUBSTR_ANTHROPIC)
            || model_lower.contains(SUBSTR_CLAUDE)
            || model_lower.contains(SUBSTR_ANTHROPIC)
        {
            Self::Anthropic
        } else {
            Self::OpenAi
        }
    }
}

/// Cross-platform async sleep supporting both native Tokio runtimes and `wasm32` browser event loops.
pub async fn cross_platform_sleep(duration: std::time::Duration) {
    crate::tools::schedule::driver::sleep_for_duration(duration).await;
}

/// Error returned when [`cross_platform_timeout`] expires before the inner future resolves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrossPlatformTimeoutElapsed;

/// Cross-platform async timeout supporting both native Tokio runtimes and `wasm32` browser event loops.
///
/// # Errors
/// Returns [`CrossPlatformTimeoutElapsed`] if `duration` elapses before `fut` resolves.
pub async fn cross_platform_timeout<F, T>(
    duration: std::time::Duration,
    fut: F,
) -> Result<T, CrossPlatformTimeoutElapsed>
where
    F: Future<Output = T>,
{
    crate::tools::schedule::driver::timeout_future(duration, fut)
        .await
        .map_err(|()| CrossPlatformTimeoutElapsed)
}

/// Dynamically calculates and clamps `thinking_budget` to `min(max_context / 4, remaining_tokens.saturating_sub(1024))` (`L81.M`, `L83.D.5`).
#[must_use]
pub const fn compute_clamped_thinking_budget(max_context: usize, remaining_tokens: usize) -> usize {
    let quarter_ctx = max_context >> 2;
    let after_headroom = remaining_tokens.saturating_sub(THINKING_BUDGET_TOOL_HEADROOM_TOKENS);
    if quarter_ctx < after_headroom {
        quarter_ctx
    } else {
        after_headroom
    }
}

/// Pads `system_prompt` with deterministic trailing spaces so `system_prompt` + `tools` aligns to [`RADIX_PAGE_TOKEN_ALIGNMENT`] (`64` tokens, `L83.D.5`).
#[must_use]
pub fn align_system_prompt_to_radix_page(
    system_prompt: &str,
    tools: &[crate::tool::ToolSpec],
) -> String {
    let tools_bytes: usize = tools
        .iter()
        .map(|t| t.name.len() + t.description.len() + t.parameters_json_arc().len())
        .sum();
    let current_bytes = system_prompt.len().saturating_add(tools_bytes);
    let rem = current_bytes % RADIX_PAGE_BYTE_ALIGNMENT;
    if rem == 0 && current_bytes > 0 {
        return system_prompt.to_owned();
    }
    let pad_bytes = if current_bytes == 0 {
        RADIX_PAGE_BYTE_ALIGNMENT
    } else {
        RADIX_PAGE_BYTE_ALIGNMENT - rem
    };
    let mut aligned = String::with_capacity(system_prompt.len().saturating_add(pad_bytes));
    aligned.push_str(system_prompt);
    aligned.extend(std::iter::repeat_n(' ', pad_bytes));
    aligned
}

const MAX_SCHEMA_SANITIZE_DEPTH: usize = 32;

/// Recursively sanitizes a JSON Schema for the target provider (`Gemini`, `Anthropic`, or `OpenAi`) (`L81.H`, `L83.D.5`).
#[must_use]
pub fn sanitize_schema_for_provider(
    schema: &serde_json::Value,
    target: ProviderSchemaTarget,
) -> serde_json::Value {
    let defs = schema
        .as_object()
        .and_then(|m| m.get("definitions").or_else(|| m.get("$defs")))
        .and_then(serde_json::Value::as_object)
        .cloned()
        .unwrap_or_else(serde_json::Map::new);
    let mut active_refs = std::collections::BTreeSet::new();
    sanitize_subschema(schema, &defs, target, 0, &mut active_refs)
}

fn is_allowed_schema_keyword(key: &str, target: ProviderSchemaTarget) -> bool {
    match target {
        ProviderSchemaTarget::Gemini => matches!(
            key,
            "type"
                | "description"
                | "enum"
                | "properties"
                | "required"
                | "items"
                | "nullable"
                | "anyOf"
                | "oneOf"
                | "allOf"
        ),
        ProviderSchemaTarget::Anthropic => !matches!(
            key,
            "patternProperties" | "default" | "minItems" | "$schema" | "definitions" | "$defs"
        ),
        ProviderSchemaTarget::OpenAi
        | ProviderSchemaTarget::OpenAiStandard
        | ProviderSchemaTarget::OpenAiCompatible => {
            !matches!(key, "$schema" | "definitions" | "$defs")
        }
    }
}

fn sanitize_union_keyword<'a>(
    key: &str,
    variants: &'a [serde_json::Value],
    defs: &'a serde_json::Map<String, serde_json::Value>,
    target: ProviderSchemaTarget,
    depth: usize,
    active_refs: &mut std::collections::BTreeSet<&'a str>,
    out: &mut serde_json::Map<String, serde_json::Value>,
) {
    use serde_json::{Map, Value};
    let non_null: Vec<&Value> = variants
        .iter()
        .filter(|item| item.get("type").and_then(Value::as_str) != Some("null"))
        .collect();
    let has_null = variants.len() > non_null.len();

    if let Some(&first_non_null) = non_null.first()
        && non_null.len() == 1
        && (target == ProviderSchemaTarget::Gemini || key == "allOf")
    {
        if let Value::Object(sub_map) =
            sanitize_subschema(first_non_null, defs, target, depth + 1, active_refs)
        {
            for (sk, sv) in sub_map {
                if sk != "description" || !out.contains_key("description") {
                    out.insert(sk, sv);
                }
            }
        }
        if target == ProviderSchemaTarget::Gemini && has_null {
            out.insert("nullable".to_owned(), Value::Bool(true));
        }
        return;
    }

    if target == ProviderSchemaTarget::Gemini {
        if key == "allOf" && !non_null.is_empty() {
            let mut merged_props = Map::new();
            let mut merged_req = Vec::new();
            for item in non_null {
                if let Value::Object(sub) =
                    sanitize_subschema(item, defs, target, depth + 1, active_refs)
                {
                    if let Some(Value::Object(p)) = sub.get("properties") {
                        for (pk, pv) in p {
                            merged_props.insert(pk.clone(), pv.clone());
                        }
                    }
                    if let Some(Value::Array(reqs)) = sub.get("required") {
                        for r in reqs {
                            if !merged_req.contains(r) {
                                merged_req.push(r.clone());
                            }
                        }
                    }
                }
            }
            out.insert("type".to_owned(), Value::String("object".to_owned()));
            if !merged_props.is_empty() || depth == 0 {
                out.insert("properties".to_owned(), Value::Object(merged_props));
            }
            if !merged_req.is_empty() {
                out.insert("required".to_owned(), Value::Array(merged_req));
            }
            if has_null {
                out.insert("nullable".to_owned(), Value::Bool(true));
            }
            return;
        }
        if !non_null.is_empty() {
            let clean_variants: Vec<Value> = non_null
                .into_iter()
                .map(|item| sanitize_subschema(item, defs, target, depth + 1, active_refs))
                .collect();
            out.insert("anyOf".to_owned(), Value::Array(clean_variants));
            if has_null {
                out.insert("nullable".to_owned(), Value::Bool(true));
            }
            return;
        }
    }

    let clean_all: Vec<Value> = variants
        .iter()
        .map(|item| sanitize_subschema(item, defs, target, depth + 1, active_refs))
        .collect();
    out.insert(key.to_owned(), Value::Array(clean_all));
}

fn fallback_empty_subschema(target: ProviderSchemaTarget, depth: usize) -> serde_json::Value {
    let mut fallback = crate::tool::ToolSpec::empty_parameters();
    if target == ProviderSchemaTarget::Gemini
        && depth > 0
        && let serde_json::Value::Object(ref mut map) = fallback
    {
        map.remove("properties");
    }
    fallback
}

fn sanitize_subschema<'a>(
    schema: &'a serde_json::Value,
    defs: &'a serde_json::Map<String, serde_json::Value>,
    target: ProviderSchemaTarget,
    depth: usize,
    active_refs: &mut std::collections::BTreeSet<&'a str>,
) -> serde_json::Value {
    use serde_json::{Map, Value};
    if depth > MAX_SCHEMA_SANITIZE_DEPTH {
        return fallback_empty_subschema(target, depth);
    }
    match schema {
        Value::Object(map) => {
            if let Some(ref_str) = map.get("$ref").and_then(Value::as_str) {
                let def_name = ref_str
                    .strip_prefix("#/definitions/")
                    .or_else(|| ref_str.strip_prefix("#/$defs/"))
                    .unwrap_or(ref_str);
                if !active_refs.insert(def_name) {
                    return fallback_empty_subschema(target, depth);
                }
                let resolved = if let Some(target_def) = defs.get(def_name) {
                    let mut inner =
                        sanitize_subschema(target_def, defs, target, depth + 1, active_refs);
                    if let (Some(desc), Value::Object(res_map)) =
                        (map.get("description").and_then(Value::as_str), &mut inner)
                    {
                        res_map.insert("description".to_owned(), Value::String(desc.to_owned()));
                    }
                    inner
                } else {
                    fallback_empty_subschema(target, depth)
                };
                active_refs.remove(def_name);
                return resolved;
            }

            let mut out = Map::new();
            for (k, v) in map {
                if !is_allowed_schema_keyword(k, target) {
                    continue;
                }
                if target == ProviderSchemaTarget::Gemini
                    && k == "type"
                    && let Value::Array(types) = v
                {
                    let non_null: Vec<&str> = types
                        .iter()
                        .filter_map(Value::as_str)
                        .filter(|t| *t != "null")
                        .collect();
                    let has_null = types.iter().any(|t| t.as_str() == Some("null"));
                    let primary = match non_null.first() {
                        Some(&s) => s.to_owned(),
                        None => "string".to_owned(),
                    };
                    out.insert("type".to_owned(), Value::String(primary));
                    if has_null {
                        out.insert("nullable".to_owned(), Value::Bool(true));
                    }
                    continue;
                }
                if matches!(k.as_str(), "anyOf" | "oneOf" | "allOf")
                    && let Value::Array(variants) = v
                {
                    sanitize_union_keyword(k, variants, defs, target, depth, active_refs, &mut out);
                    continue;
                }
                if k == "properties"
                    && let Value::Object(props_obj) = v
                {
                    let mut clean_props = Map::new();
                    for (prop_name, prop_schema) in props_obj {
                        clean_props.insert(
                            prop_name.clone(),
                            sanitize_subschema(prop_schema, defs, target, depth + 1, active_refs),
                        );
                    }
                    if !(target == ProviderSchemaTarget::Gemini
                        && depth > 0
                        && clean_props.is_empty())
                    {
                        out.insert("properties".to_owned(), Value::Object(clean_props));
                    }
                    continue;
                }
                if k == "items" {
                    let sanitized_items = match v {
                        Value::Array(arr) if target == ProviderSchemaTarget::Gemini => {
                            arr.first().map_or_else(
                                || {
                                    let mut fallback = Map::new();
                                    fallback.insert(
                                        "type".to_owned(),
                                        Value::String("string".to_owned()),
                                    );
                                    Value::Object(fallback)
                                },
                                |first| {
                                    sanitize_subschema(first, defs, target, depth + 1, active_refs)
                                },
                            )
                        }
                        Value::Array(arr) => Value::Array(
                            arr.iter()
                                .map(|i| {
                                    sanitize_subschema(i, defs, target, depth + 1, active_refs)
                                })
                                .collect(),
                        ),
                        other => sanitize_subschema(other, defs, target, depth + 1, active_refs),
                    };
                    out.insert("items".to_owned(), sanitized_items);
                    continue;
                }
                if k == "additionalProperties" {
                    let clean_ap = match v {
                        Value::Bool(b) => Value::Bool(*b),
                        Value::Object(_) => {
                            sanitize_subschema(v, defs, target, depth + 1, active_refs)
                        }
                        other => other.clone(),
                    };
                    out.insert("additionalProperties".to_owned(), clean_ap);
                    continue;
                }
                if matches!(k.as_str(), "not" | "if" | "then" | "else") {
                    out.insert(
                        k.clone(),
                        sanitize_subschema(v, defs, target, depth + 1, active_refs),
                    );
                    continue;
                }
                if k == "prefixItems"
                    && let Value::Array(arr) = v
                {
                    out.insert(
                        k.clone(),
                        Value::Array(
                            arr.iter()
                                .map(|i| {
                                    sanitize_subschema(i, defs, target, depth + 1, active_refs)
                                })
                                .collect(),
                        ),
                    );
                    continue;
                }
                if k == "dependentSchemas"
                    && let Value::Object(dep_map) = v
                {
                    let mut clean_deps = Map::new();
                    for (dk, dv) in dep_map {
                        clean_deps.insert(
                            dk.clone(),
                            sanitize_subschema(dv, defs, target, depth + 1, active_refs),
                        );
                    }
                    out.insert(k.clone(), Value::Object(clean_deps));
                    continue;
                }
                out.insert(k.clone(), v.clone());
            }
            finalize_sanitized_schema_object(&mut out, target, depth);
            Value::Object(out)
        }
        Value::Bool(_) => fallback_empty_subschema(target, depth),
        other => other.clone(),
    }
}

fn finalize_sanitized_schema_object(
    out: &mut serde_json::Map<String, serde_json::Value>,
    target: ProviderSchemaTarget,
    depth: usize,
) {
    use serde_json::{Map, Value};
    if depth == 0 {
        out.insert("type".to_owned(), Value::String("object".to_owned()));
        if !out.contains_key("properties") {
            out.insert("properties".to_owned(), Value::Object(Map::new()));
        }
        if matches!(
            target,
            ProviderSchemaTarget::OpenAi
                | ProviderSchemaTarget::OpenAiStandard
                | ProviderSchemaTarget::OpenAiCompatible
        ) && !out.contains_key("additionalProperties")
        {
            out.insert("additionalProperties".to_owned(), Value::Bool(false));
        }
    } else if !out.contains_key("type")
        && !out.contains_key("anyOf")
        && !out.contains_key("oneOf")
        && !out.contains_key("allOf")
    {
        if out.contains_key("properties") || out.contains_key("additionalProperties") {
            out.insert("type".to_owned(), Value::String("object".to_owned()));
        } else if out.contains_key("items") {
            out.insert("type".to_owned(), Value::String("array".to_owned()));
        } else if target == ProviderSchemaTarget::Gemini {
            out.insert("type".to_owned(), Value::String("string".to_owned()));
        }
    }
    if target != ProviderSchemaTarget::Gemini
        && out.get("type").and_then(Value::as_str) == Some("object")
        && !out.contains_key("properties")
        && !out.contains_key("additionalProperties")
    {
        out.insert("properties".to_owned(), Value::Object(Map::new()));
    }
    if target == ProviderSchemaTarget::Gemini {
        if depth > 0
            && out
                .get("properties")
                .and_then(Value::as_object)
                .is_some_and(Map::is_empty)
        {
            out.remove("properties");
        }
        if let Some(Value::Array(req_arr)) = out.get("required").cloned() {
            if let Some(Value::Object(props)) = out.get("properties") {
                let filtered: Vec<Value> = req_arr
                    .into_iter()
                    .filter(|r| r.as_str().is_some_and(|s| props.contains_key(s)))
                    .collect();
                if filtered.is_empty() {
                    out.remove("required");
                } else {
                    out.insert("required".to_owned(), Value::Array(filtered));
                }
            } else {
                out.remove("required");
            }
        }
    }
}

impl AgentLoop {
    /// Streams one generation for `step`; on any failure the backend is aborted and the partial
    /// output is recorded as an assistant message before the [`FinishReason`] is returned.
    pub(super) async fn generate_tokens<F>(
        &self,
        step: usize,
        ctx: &mut StepContext<'_, F>,
    ) -> Result<(String, String), FinishReason>
    where
        F: FnMut(AgentLoopEvent) + Send,
    {
        let gen_start = flm_common::Instant::now();
        let req = self.build_generate_request(ctx.backend, ctx.messages, ctx.stats);
        let handoff_key = crate::types::next_step_handoff_key();
        let handle = match crate::types::with_step_handoff_key(
            &handoff_key,
            ctx.backend.generate(req),
        )
        .await
        {
            Ok(h) => h,
            Err(err) => {
                ctx.stats.generation_duration = ctx
                    .stats
                    .generation_duration
                    .saturating_add(gen_start.elapsed());
                return Err(FinishReason::Error(err));
            }
        };
        let mut stream = GenerationStream::new(ctx.backend, handle);
        let lattice_taint = ctx.turn_taint.to_lattice_taint();
        let stream_res = self
            .drive_generation_stream(
                &mut stream,
                &ctx.start_time,
                &mut ctx.last_activity,
                ctx.stats,
                lattice_taint,
                ctx.on_event,
            )
            .await;
        ctx.stats.generation_duration = ctx
            .stats
            .generation_duration
            .saturating_add(gen_start.elapsed());
        match stream_res {
            Ok(()) => {
                if let Some(meta) = crate::types::take_step_provider_meta(&handoff_key) {
                    crate::types::record_message_provider_meta(
                        &ctx.ids.assistant_message_id(step),
                        meta,
                    );
                }
                Ok(stream.into_text())
            }
            Err(reason) => {
                drop(crate::types::take_step_provider_meta(&handoff_key));
                let (content, reasoning) = stream.abort();
                if !content.is_empty() || !reasoning.is_empty() {
                    let safe_content = if lattice_taint >= crate::taint::TurnTaint::ExternalMcp {
                        crate::quarantine::sanitize_outbound_reply(&content, lattice_taint, None)
                    } else {
                        content
                    };
                    let partial = Self::build_assistant_message(
                        ctx.ids,
                        step,
                        &safe_content,
                        &reasoning,
                        &[],
                        ctx.messages,
                    );
                    ctx.messages.push(partial);
                }
                Err(reason)
            }
        }
    }

    fn build_generate_request(
        &self,
        backend: &dyn InferenceBackend,
        messages: &[Message],
        stats: &mut AgentStats,
    ) -> GenerateRequest {
        let session_id = if self.mode == SessionExecutionMode::Anonymous {
            stats.cached_prefix_tokens = 0;
            None
        } else {
            self.conversation_id
                .as_ref()
                .map(|id| SessionId::new(id.as_str()))
        };
        let mut sanitized_tools = self
            .zone0_tool_specs
            .clone()
            .unwrap_or_else(|| self.registry.tool_specs());
        sanitized_tools.sort_by(|a, b| a.name.cmp(&b.name));
        // Compact optional `$ref`/`$defs` entries BEFORE provider `$ref` inlining so local
        // backends see the compacted schema rather than an already-inlined no-op.
        if matches!(
            backend.caps().execution_path,
            crate::backend::ExecutionPath::GpuVulkan
                | crate::backend::ExecutionPath::WebGpu
                | crate::backend::ExecutionPath::CpuReference
        ) {
            crate::tool::compact_tool_specs_for_local(&mut sanitized_tools);
        }
        let schema_target = ProviderSchemaTarget::from_model_id(backend.model_id());
        for spec in &mut sanitized_tools {
            let sanitized_params = sanitize_schema_for_provider(&spec.parameters, schema_target);
            *spec = crate::tool::ToolSpec::new(
                spec.name.clone(),
                spec.description.clone(),
                sanitized_params,
            )
            .with_idempotent(spec.idempotent);
        }
        let governed_max_tokens = if self.enable_thinking == Some(true) {
            let thinking_cap = self
                .reasoning_budget
                .unwrap_or_else(|| self.effective_thinking_budget(backend));
            let target_with_headroom =
                thinking_cap.saturating_add(THINKING_BUDGET_TOOL_HEADROOM_TOKENS);
            let base = self.max_tokens.map_or_else(
                || DEFAULT_GOVERNOR_REMAINING_TOKENS.max(target_with_headroom),
                |t| t.get() as usize,
            );
            let clamped = base.min(target_with_headroom);
            let bounded_u32 = u32::try_from(clamped).unwrap_or_else(|err| {
                tracing::debug!(error = %err, "clamped token budget overflowed u32");
                u32::MAX
            });
            Some(crate::types::TokenCount::new(bounded_u32))
        } else {
            self.max_tokens
        };
        let grammar_schema = self.grammar_schema.clone().or_else(|| {
            crate::grammar_automaton::build_tool_call_json_schema(
                &sanitized_tools,
                self.tool_choice.as_ref(),
            )
            .map(|s| s.to_string())
        });
        GenerateRequest {
            messages: messages
                .iter()
                .map(|message| {
                    let mut model_message = message.clone();
                    crate::tools::model_view::compact_tool_results_for_model(&mut model_message);
                    model_message
                })
                .collect(),
            temperature: self.temperature.unwrap_or(DEFAULT_GENERATION_TEMPERATURE),
            top_p: self.top_p.unwrap_or(DEFAULT_GENERATION_TOP_P),
            repetition_penalty: None,
            top_k: None,
            min_p: None,
            max_tokens: governed_max_tokens,
            session_id,
            priority: self.priority,
            mode: self.mode,
            enable_thinking: self.enable_thinking,
            reasoning_budget: self.reasoning_budget,
            seed: None,
            partial_token_ids: None,
            tools: sanitized_tools,
            tool_choice: self.tool_choice.clone(),
            grammar_schema,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ProviderSchemaTarget, sanitize_schema_for_provider};
    use crate::tool::ToolSpec;

    #[test]
    fn sanitize_schema_for_provider_falls_back_to_empty_parameters_past_max_depth() {
        let recursive_schema = serde_json::json!({
            "type": "object",
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "next": { "$ref": "#/$defs/Node" }
                    }
                }
            },
            "properties": {
                "root": { "$ref": "#/$defs/Node" }
            }
        });
        let sanitized =
            sanitize_schema_for_provider(&recursive_schema, ProviderSchemaTarget::OpenAi);
        assert!(sanitized.get("$defs").is_none());
        let mut cursor = &sanitized;
        let mut saw_empty_fallback = false;
        for _ in 0..12 {
            if cursor == &ToolSpec::empty_parameters() {
                saw_empty_fallback = true;
                break;
            }
            if let Some(next) = cursor
                .get("properties")
                .and_then(|p| p.get("root").or_else(|| p.get("next")))
            {
                cursor = next;
            } else {
                break;
            }
        }
        assert!(saw_empty_fallback);
    }

    #[test]
    fn build_generate_request_compacts_local_schemas_before_ref_inlining() {
        use crate::{
            agent_loop::{AgentLoop, AgentStats},
            backend::{
                BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend,
            },
            policy::Policy,
            registry::ToolRegistry,
            tool::Tool,
            tools::{SpawnSubagentTool, TOOL_NAME_SPAWN_SUBAGENT},
            types::TokenCount,
        };

        #[derive(Debug)]
        struct StubLocalBackend(BackendCaps);
        impl InferenceBackend for StubLocalBackend {
            fn caps(&self) -> &BackendCaps {
                &self.0
            }
            fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
                Box::pin(async { Err("unused".to_owned()) })
            }
        }

        let spawn = SpawnSubagentTool::with_default_policy();
        let uncompacted_len = spawn.spec().parameters.to_string().len();
        let mut reg = ToolRegistry::new(Policy::default_mobile());
        reg.register(spawn).expect("register spawn");
        let agent = AgentLoop::new(reg);
        let local_backend = StubLocalBackend(BackendCaps {
            supports_reasoning: true,
            supports_tools: true,
            max_context_length: TokenCount::new(32_768),
            execution_path: ExecutionPath::GpuVulkan,
        });
        let mut stats = AgentStats::default();
        let req = agent.build_generate_request(&local_backend, &[], &mut stats);
        let compacted = req
            .tools
            .iter()
            .find(|t| t.name.as_str() == TOOL_NAME_SPAWN_SUBAGENT)
            .expect("spawn_subagent present");
        let compacted_len = compacted.parameters.to_string().len();
        assert!(
            compacted_len * 100 <= uncompacted_len * 45,
            "local compaction must run before $ref inlining: before={uncompacted_len}, after={compacted_len}"
        );
        assert_eq!(
            compacted.parameters.get("additionalProperties"),
            Some(&serde_json::json!(true))
        );
        compacted
            .validate_args(&serde_json::json!({
                "task_description": "check module",
                "model_tier": "compact",
                "tasks": [{ "prompt": "step 1" }]
            }))
            .expect("compacted local SpawnSubagentArgs must allow optional properties");
    }
}
