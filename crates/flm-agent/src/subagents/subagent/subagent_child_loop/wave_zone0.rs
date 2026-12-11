#![forbid(unsafe_code)]
//! Wave-uniform Radix-page-aligned Zone 0 construction and `max_tokens = 0` wave prefix-warming leader (`L193.B`).

use std::sync::Arc;

use sha2::{Digest, Sha256};

use super::{SubagentSupervisor, TOOL_NAME_REPORT_TO_PARENT};

/// Domain separation prefix for content-addressed cross-wave Zone 0 SHA-256 keys (`L194.B`).
const WAVE_ZONE0_HASH_DOMAIN: &[u8] = b"flm_wave_zone0_v1\0";
/// Number of leading SHA-256 digest bytes encoded into the 16-hex-character branch suffix (`L194.B`).
const WAVE_ZONE0_HASH_BYTES: usize = 8;
/// Delimiter separating the normalized model ID prefix from the hex content digest in `warmed_wave_zone0` keys.
const WAVE_ZONE0_CACHE_KEY_SEPARATOR: &str = "::";
/// Conservative byte-to-token ratio fallback when a stub backend emits no `TokenEvent::Prefill` event.
const FALLBACK_BYTES_PER_TOKEN: usize = 4;
/// Minimum non-zero token count recorded after a successful Zone 0 warmup.
const MIN_WARMED_ZONE0_TOKENS: usize = 1;

mod subagent_security_tmpl {
    md_tmpl::include_template!("prompts/system/subagent_security.tmpl.md" => subagent_security);
}

/// Tools a child on an on-device backend sees when its parent passed no Zone 0 prefix.
///
/// Rendering every built-in schema and the full agent prompt costs thousands of prompt tokens; at
/// on-device prefill rates (25-50 tok/s on an iPhone 16 Pro running an 8B MoE) that alone exceeded
/// the child's wall-clock budget before its first token, so the child always failed.
pub(crate) const LOCAL_CHILD_CORE_TOOLS: [&str; 8] = [
    crate::names::TOOL_NAME_EDIT_FILE,
    crate::names::TOOL_NAME_GREP,
    crate::names::TOOL_NAME_LIST_DIR,
    crate::tools::TOOL_NAME_PYTHON,
    crate::names::TOOL_NAME_READ_FILE,
    TOOL_NAME_REPORT_TO_PARENT,
    crate::names::TOOL_NAME_SHELL,
    crate::names::TOOL_NAME_WRITE_FILE,
];

/// Maximum events drained from a `max_tokens = 0` Zone-0 warmup handle if a stub ignores `max_tokens = 0`.
const MAX_WARMUP_DRAIN_EVENTS: usize = 64;

const LOCAL_WORKSPACE_TASK_CUES: &[&str] = &[
    "file",
    "files",
    "dir",
    "dirs",
    "directory",
    "folder",
    "path",
    "workspace",
    "repo",
    "repository",
    "codebase",
    "project",
    "source",
    "read",
    "write",
    "create",
    "edit",
    "modify",
    "update",
    "patch",
    "delete",
    "remove",
    "move",
    "rename",
    "grep",
    "search",
    "find",
    "list",
    "ls",
    "cat",
    "shell",
    "bash",
    "sh",
    "command",
    "cmd",
    "run",
    "exec",
    "execute",
    "python",
    "script",
    "test",
    "build",
    "inspect",
    "audit",
];

const LOCAL_INTER_AGENT_TASK_CUES: &[&str] = &[
    "send_message",
    "list_agents",
    "mailbox",
    "sibling",
    "siblings",
    "peer",
    "peers",
    "subagent",
    "subagents",
    "teammate",
    "teammates",
];

const CODE_ANNOTATION_AT_TOKENS: &[&str] = &[
    "override",
    "dataclass",
    "dataclasses",
    "property",
    "staticmethod",
    "classmethod",
    "abstractmethod",
    "contextmanager",
    "pytest",
    "fixture",
    "tokio",
    "test",
    "cfg",
    "derive",
    "allow",
    "expect",
    "warn",
    "deny",
    "forbid",
    "must_use",
    "inline",
    "cold",
    "repr",
    "serde",
    "media",
    "keyframes",
    "import",
    "charset",
    "font-face",
    "supports",
    "layer",
    "page",
    "param",
    "returns",
    "return",
    "throws",
    "deprecated",
    "see",
    "example",
    "ts-ignore",
    "ts-expect-error",
    "ts-nocheck",
];

pub(crate) fn is_local_execution(backend: &dyn crate::backend::InferenceBackend) -> bool {
    matches!(
        backend.caps().execution_path,
        crate::backend::ExecutionPath::GpuVulkan
            | crate::backend::ExecutionPath::WebGpu
            | crate::backend::ExecutionPath::CpuReference
    )
}

pub(crate) fn is_same_backend_model(
    child_backend: &Arc<dyn crate::backend::InferenceBackend>,
    parent_backend: Option<&Arc<dyn crate::backend::InferenceBackend>>,
    parent_model_id: Option<&str>,
) -> bool {
    if let Some(pb) = parent_backend {
        if Arc::ptr_eq(child_backend, pb) {
            return true;
        }
        let child_mid = child_backend.model_id().trim();
        let pb_mid = pb.model_id().trim();
        if !child_mid.is_empty() && !pb_mid.is_empty() && child_mid.eq_ignore_ascii_case(pb_mid) {
            return true;
        }
    }
    if let Some(pmid) = parent_model_id {
        let pmid_trimmed = pmid.trim();
        let child_mid = child_backend.model_id().trim();
        if !pmid_trimmed.is_empty()
            && !child_mid.is_empty()
            && child_mid.eq_ignore_ascii_case(pmid_trimmed)
        {
            return true;
        }
    }
    false
}

fn task_requests_workspace_or_shell(task_prompt: &str) -> bool {
    let trimmed = task_prompt.trim();
    if trimmed.is_empty() || trimmed.contains('/') || trimmed.contains('\\') {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '.')
        .any(|tok| {
            let trimmed_tok = tok.trim_matches('.');
            trimmed_tok.rsplit_once('.').is_some_and(|(stem, ext)| {
                !stem.is_empty()
                    && !ext.is_empty()
                    && ext.len() <= 5
                    && ext.chars().all(|c| c.is_ascii_alphabetic())
            })
        })
    {
        return true;
    }
    lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .any(|word| LOCAL_WORKSPACE_TASK_CUES.contains(&word))
}

/// Evaluates whether `policy` explicitly opted into `send_message` or `list_agents` (`L158.A.1`).
pub(crate) fn policy_requests_inter_agent_messaging(policy: &crate::policy::Policy) -> bool {
    policy
        .subagent_allowed_tools
        .contains(crate::mailbox::TOOL_NAME_SEND_MESSAGE)
        || policy
            .subagent_allowed_tools
            .contains(crate::mailbox::TOOL_NAME_LIST_AGENTS)
}

/// Evaluates whether `task_prompt` requests inter-agent messaging (`@<role>` handles, `send_message`,
/// `list_agents`, or sibling/peer coordination) so local child runs retain mailbox tools.
pub(crate) fn task_requests_inter_agent_messaging(task_prompt: &str) -> bool {
    let trimmed = task_prompt.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .any(|word| LOCAL_INTER_AGENT_TASK_CUES.contains(&word))
    {
        return true;
    }
    let raw_bytes = trimmed.as_bytes();
    for (idx, &b) in raw_bytes.iter().enumerate() {
        if b != b'@' {
            continue;
        }
        let preceded_by_ident = idx > 0
            && raw_bytes
                .get(idx - 1)
                .is_some_and(|prev| prev.is_ascii_alphanumeric() || *prev == b'_');
        if preceded_by_ident {
            continue;
        }
        let mut end = idx + 1;
        while let Some(&ch) = raw_bytes.get(end) {
            if ch.is_ascii_alphanumeric() || ch == b'-' || ch == b'_' {
                end += 1;
            } else {
                break;
            }
        }
        let Some(token_bytes) = raw_bytes.get((idx + 1)..end) else {
            continue;
        };
        if token_bytes.is_empty() || !token_bytes.first().is_some_and(u8::is_ascii_lowercase) {
            continue;
        }
        let followed_by_dot_ident = raw_bytes.get(end) == Some(&b'.')
            && raw_bytes
                .get(end + 1)
                .is_some_and(u8::is_ascii_alphanumeric);
        if followed_by_dot_ident || matches!(raw_bytes.get(end).copied(), Some(b'/' | b'(')) {
            continue;
        }
        let token_lower = String::from_utf8_lossy(token_bytes).to_ascii_lowercase();
        if !CODE_ANNOTATION_AT_TOKENS.contains(&token_lower.as_str()) {
            return true;
        }
    }
    false
}

/// Evaluates whether ANY prompt in a subagent wave requests inter-agent messaging.
pub(crate) fn wave_requests_inter_agent_messaging(prompts: &[&str]) -> bool {
    prompts
        .iter()
        .any(|prompt| task_requests_inter_agent_messaging(prompt))
}

/// Evaluates whether ANY prompt in a subagent wave requires workspace or shell tools so all
/// siblings in the wave share an identical Zone 0 (`System + Tools`) prefix (`L193.B`).
pub(crate) fn wave_requests_workspace_or_shell(prompts: &[&str]) -> bool {
    prompts.is_empty()
        || prompts
            .iter()
            .any(|prompt| task_requests_workspace_or_shell(prompt))
}

#[cfg(test)]
pub(crate) fn local_child_zone0(
    sorted_tools: Vec<crate::tool::ToolSpec>,
) -> (String, Vec<crate::tool::ToolSpec>) {
    local_child_zone0_for_task(sorted_tools, "")
}

#[cfg(test)]
pub(crate) fn local_child_zone0_for_task(
    sorted_tools: Vec<crate::tool::ToolSpec>,
    task_prompt: &str,
) -> (String, Vec<crate::tool::ToolSpec>) {
    local_child_zone0_with_flags(
        sorted_tools,
        task_requests_workspace_or_shell(task_prompt),
        task_requests_inter_agent_messaging(task_prompt),
    )
}

pub(crate) fn local_child_zone0_with_flags(
    sorted_tools: Vec<crate::tool::ToolSpec>,
    needs_workspace_tools: bool,
    needs_messaging_tools: bool,
) -> (String, Vec<crate::tool::ToolSpec>) {
    let mut tools: Vec<crate::tool::ToolSpec> = sorted_tools
        .into_iter()
        .filter(|spec| {
            let name = spec.name.as_str();
            let is_messaging = needs_messaging_tools
                && (name == crate::mailbox::TOOL_NAME_SEND_MESSAGE
                    || name == crate::mailbox::TOOL_NAME_LIST_AGENTS);
            if is_messaging {
                true
            } else if needs_workspace_tools {
                LOCAL_CHILD_CORE_TOOLS.contains(&name)
            } else {
                name == TOOL_NAME_REPORT_TO_PARENT || name == crate::tools::TOOL_NAME_PYTHON
            }
        })
        .collect();
    crate::tool::compact_tool_specs_for_local(&mut tools);
    tools.sort_by(|a, b| a.name.cmp(&b.name));
    for spec in &mut tools {
        let sanitized_params = crate::agent_loop::sanitize_schema_for_provider(
            &spec.parameters,
            crate::agent_loop::ProviderSchemaTarget::OpenAi,
        );
        *spec = crate::tool::ToolSpec::new(
            spec.name.clone(),
            spec.description.clone(),
            sanitized_params,
        )
        .with_idempotent(spec.idempotent);
    }
    let names = tools.iter().map(|s| s.name.as_str().to_owned()).collect();
    let mut prompt = crate::prompts::cached_local_compact_assistant_prompt()
        .trim()
        .to_owned();
    match (subagent_security_tmpl::subagent_security::Params {}).render() {
        Ok(security_notice) => {
            prompt.push_str("\n\n");
            prompt.push_str(security_notice.trim());
        }
        Err(err) => {
            tracing::warn!(error = %err, "subagent security prompt template render failed");
        }
    }
    match crate::prompts::render_tool_directory(names) {
        Ok(directory) => {
            prompt.push_str("\n\n");
            prompt.push_str(directory.trim());
        }
        Err(err) => tracing::warn!(error = %err, "subagent tool directory render failed"),
    }
    let aligned_prompt = crate::agent_loop::align_system_prompt_to_radix_page(&prompt, &tools);
    (aligned_prompt, tools)
}

/// Sanitizes and sorts `tools` using the exact normalization applied by `AgentLoop::build_generate_request`
/// so a `max_tokens = 0` Zone-0 warmup produces the exact same `StagedToolsKey` and `ConfigFingerprint`
/// as child `AgentLoop` steps (`L193.B`).
pub(crate) fn sanitize_tools_for_backend_request(
    tools: &[crate::tool::ToolSpec],
    backend: &dyn crate::backend::InferenceBackend,
) -> Vec<crate::tool::ToolSpec> {
    let mut sanitized_tools = tools.to_vec();
    sanitized_tools.sort_by(|a, b| a.name.cmp(&b.name));
    if is_local_execution(backend) {
        crate::tool::compact_tool_specs_for_local(&mut sanitized_tools);
    }
    let schema_target = crate::agent_loop::ProviderSchemaTarget::from_model_id(backend.model_id());
    for spec in &mut sanitized_tools {
        let sanitized_params =
            crate::agent_loop::sanitize_schema_for_provider(&spec.parameters, schema_target);
        *spec = crate::tool::ToolSpec::new(
            spec.name.clone(),
            spec.description.clone(),
            sanitized_params,
        )
        .with_idempotent(spec.idempotent);
    }
    sanitized_tools
}

fn feed_length_prefixed(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn compute_wave_zone0_cache_key_impl(
    model_id: &str,
    execution_mode: flm_config::SessionExecutionMode,
    zone0_prompt: &str,
    sanitized_tools: &[crate::tool::ToolSpec],
) -> (String, crate::types::SessionId) {
    let norm_model = model_id.trim().to_ascii_lowercase();
    let mut hasher = Sha256::new();
    hasher.update(WAVE_ZONE0_HASH_DOMAIN);
    feed_length_prefixed(&mut hasher, norm_model.as_bytes());
    feed_length_prefixed(&mut hasher, execution_mode.as_str().as_bytes());
    feed_length_prefixed(&mut hasher, zone0_prompt.as_bytes());
    hasher.update((sanitized_tools.len() as u64).to_le_bytes());
    for spec in sanitized_tools {
        feed_length_prefixed(&mut hasher, spec.name.as_str().as_bytes());
        feed_length_prefixed(&mut hasher, spec.description.as_bytes());
        feed_length_prefixed(&mut hasher, spec.parameters_json_arc().as_bytes());
        hasher.update([u8::from(spec.idempotent)]);
    }
    let digest = hasher.finalize();
    let mut short_digest = [0_u8; WAVE_ZONE0_HASH_BYTES];
    for (dst, &src) in short_digest.iter_mut().zip(digest.iter()) {
        *dst = src;
    }
    let hash16 = hex::encode(short_digest);
    let cache_key = format!("{norm_model}{WAVE_ZONE0_CACHE_KEY_SEPARATOR}{hash16}");
    let session_id = crate::types::SessionId::scoped(
        &crate::types::ConversationId::new(super::super::SUBAGENT_ZONE0_CONVERSATION_ID),
        &crate::types::BranchId::new(format!(
            "{}{hash16}",
            super::super::WAVE_ZONE0_BRANCH_PREFIX
        )),
        &crate::types::ConfigFingerprint::empty(),
    );
    (cache_key, session_id)
}

impl SubagentSupervisor {
    fn lock_warmed_wave_zone0(
        &self,
    ) -> std::sync::MutexGuard<'_, std::collections::HashMap<String, usize>> {
        match self.warmed_wave_zone0.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(
                    error = %poisoned,
                    "SubagentSupervisor warmed_wave_zone0 mutex poisoned; recovering"
                );
                poisoned.into_inner()
            }
        }
    }

    /// Computes the deterministic cross-wave Zone 0 `(cache_key, SessionId)` (`L194.B`).
    #[must_use]
    pub fn compute_wave_zone0_cache_key(
        model_id: &str,
        execution_mode: flm_config::SessionExecutionMode,
        zone0_prompt: &str,
        sanitized_tools: &[crate::tool::ToolSpec],
    ) -> (String, crate::types::SessionId) {
        compute_wave_zone0_cache_key_impl(model_id, execution_mode, zone0_prompt, sanitized_tools)
    }

    /// Sanitizes `zone0_tools` for `backend` and computes the cross-wave Zone 0 `(cache_key, SessionId)` (`L194.B`).
    #[must_use]
    pub fn compute_wave_zone0_cache_key_for_backend(
        effective_model_id: &str,
        backend: &dyn crate::backend::InferenceBackend,
        execution_mode: flm_config::SessionExecutionMode,
        zone0_prompt: &str,
        zone0_tools: &[crate::tool::ToolSpec],
    ) -> (String, crate::types::SessionId) {
        let sanitized_tools = sanitize_tools_for_backend_request(zone0_tools, backend);
        compute_wave_zone0_cache_key_impl(
            effective_model_id,
            execution_mode,
            zone0_prompt,
            &sanitized_tools,
        )
    }

    /// Returns `true` when `cache_key` has already been warmed in the backend's `RadixKvCache` (`L194.B`).
    #[must_use]
    pub fn is_wave_zone0_warm(&self, cache_key: &str) -> bool {
        self.lock_warmed_wave_zone0().contains_key(cache_key)
    }

    /// Removes `cache_key` from the warmed Zone 0 set after a `fork_session_prefix` miss (e.g.
    /// `SessionRegistry` LRU eviction or GPU device-loss recovery) so the next wave re-warms once.
    #[must_use]
    pub fn invalidate_wave_zone0_key(&self, cache_key: &str) -> bool {
        self.lock_warmed_wave_zone0().remove(cache_key).is_some()
    }

    /// Records `cache_key` as warmed with `warmed_tokens`, bounded to [`super::super::MAX_WARMED_ZONE0_ENTRIES`] (`L194.B`).
    pub fn mark_wave_zone0_warm(&self, cache_key: String, warmed_tokens: usize) {
        if warmed_tokens == 0 {
            return;
        }
        let mut guard = self.lock_warmed_wave_zone0();
        if !guard.contains_key(&cache_key)
            && guard.len() >= super::super::MAX_WARMED_ZONE0_ENTRIES
            && let Some(evict_key) = guard.keys().min().cloned()
            && let Some(removed_tokens) = guard.remove(&evict_key)
        {
            tracing::trace!(
                evict_key = %evict_key,
                removed_tokens,
                "evicted cross-wave Zone 0 entry at capacity"
            );
        }
        if let Some(prev_tokens) = guard.insert(cache_key, warmed_tokens) {
            tracing::trace!(
                prev_tokens,
                warmed_tokens,
                "updated warmed wave Zone 0 token count"
            );
        }
    }

    /// Returns the maximum cached Zone 0 token count currently warmed for `model_id`, or `0` when cold (`L194.B`).
    #[must_use]
    pub fn cached_zone0_tokens_for_model(&self, model_id: &str) -> usize {
        let norm = model_id.trim().to_ascii_lowercase();
        if norm.is_empty() {
            return 0;
        }
        let prefix = format!("{norm}{WAVE_ZONE0_CACHE_KEY_SEPARATOR}");
        let guard = self.lock_warmed_wave_zone0();
        guard
            .iter()
            .filter(|(key, _)| key.starts_with(&prefix))
            .map(|(_, &tokens)| tokens)
            .fold(0_usize, usize::max)
    }

    /// Clears all tracked cross-wave warmed Zone 0 entries (e.g. after backend swap or eviction) (`L194.B`).
    pub fn clear_warmed_wave_zone0(&self) {
        self.lock_warmed_wave_zone0().clear();
    }

    /// Returns the number of tracked cross-wave warmed Zone 0 entries (`L194.B`).
    #[must_use]
    pub fn warmed_wave_zone0_count(&self) -> usize {
        self.lock_warmed_wave_zone0().len()
    }

    /// Returns `true` when `parent_run_id` or the default supervisor slot has a registered parent Zone 0 prefix.
    #[must_use]
    pub fn has_parent_zone0(&self, parent_run_id: &str) -> bool {
        let guard = self.lock_inner();
        guard.parent_zone0.contains_key(parent_run_id) || guard.default_zone0.is_some()
    }

    /// Builds the wave-uniform radix-page-aligned Zone 0 `(system_prompt, sorted_tools)` shared
    /// byte-for-byte across all sibling subagents in a multi-child wave (`L193.B`).
    #[must_use]
    pub fn build_wave_uniform_zone0(
        &self,
        base_policy: Option<&crate::policy::Policy>,
        backend: &dyn crate::backend::InferenceBackend,
        wave_needs_workspace_tools: bool,
    ) -> (String, Vec<crate::tool::ToolSpec>) {
        self.build_wave_uniform_zone0_with_messaging(
            base_policy,
            backend,
            wave_needs_workspace_tools,
            false,
        )
    }

    /// Builds the wave-uniform radix-page-aligned Zone 0 `(system_prompt, sorted_tools)` with
    /// explicit workspace and inter-agent messaging flags (`L193.B`, `L158.A.1`).
    #[must_use]
    pub fn build_wave_uniform_zone0_with_messaging(
        &self,
        base_policy: Option<&crate::policy::Policy>,
        backend: &dyn crate::backend::InferenceBackend,
        wave_needs_workspace_tools: bool,
        wave_needs_messaging_tools: bool,
    ) -> (String, Vec<crate::tool::ToolSpec>) {
        let policy = match base_policy {
            Some(explicit) => explicit.clone(),
            None => self
                .parent_registry()
                .map_or_else(crate::policy::Policy::default_mobile, |parent_reg| {
                    parent_reg.effective_policy()
                }),
        };
        let child_reg = self.assemble_child_registry_for_zone0("wave_zone0_template", &policy);
        let mut default_sorted_tools = child_reg.build_sorted_specs().to_vec();
        default_sorted_tools.sort_by(|a, b| a.name.cmp(&b.name));
        if is_local_execution(backend) {
            local_child_zone0_with_flags(
                default_sorted_tools,
                wave_needs_workspace_tools,
                wave_needs_messaging_tools,
            )
        } else {
            let base_prompt = crate::prompts::render_agent_prompt(
                &child_reg,
                None,
                crate::capabilities::ToolCallingStyle::Native,
            )
            .full_rendered;
            let aligned = crate::agent_loop::align_system_prompt_to_radix_page(
                &base_prompt,
                &default_sorted_tools,
            );
            (aligned, default_sorted_tools)
        }
    }

    /// Pre-warms `wave_session_id` ONCE with `max_tokens = 0` on `backend` (`WavePrefixLeader`) so all
    /// sibling subagents in this and subsequent waves fork the hot Zone 0 state via `fork_session_prefix` (`L193.B`, `L194.B`).
    ///
    /// Returns the measured prompt prefill token count from [`crate::backend::TokenEvent::Prefill`]
    /// (falling back to `zone0_sys_prompt.len().div_euclid(4)` when a stub emits no `Prefill` event),
    /// or `0` if warmup failed.
    pub async fn warm_wave_zone0_prefix(
        &self,
        backend: &dyn crate::backend::InferenceBackend,
        wave_session_id: &crate::types::SessionId,
        zone0_sys_prompt: &str,
        zone0_tools: &[crate::tool::ToolSpec],
        execution_mode: flm_config::SessionExecutionMode,
    ) -> usize {
        let sanitized_tools = sanitize_tools_for_backend_request(zone0_tools, backend);
        let warmup_req = crate::backend::GenerateRequest {
            messages: vec![crate::message::Message::new(
                crate::message::Role::System,
                zone0_sys_prompt.to_owned(),
            )],
            temperature: crate::agent_loop::DEFAULT_GENERATION_TEMPERATURE,
            top_p: crate::agent_loop::DEFAULT_GENERATION_TOP_P,
            repetition_penalty: None,
            top_k: None,
            min_p: None,
            max_tokens: Some(crate::types::TokenCount::new(0)),
            session_id: Some(wave_session_id.clone()),
            priority: crate::config::RunPriority::Background,
            mode: execution_mode,
            enable_thinking: None,
            reasoning_budget: None,
            seed: None,
            partial_token_ids: None,
            tools: sanitized_tools,
            tool_choice: None,
            grammar_schema: None,
        };
        let mut measured_prefill_tokens: Option<usize> = None;
        let mut failed = false;
        match backend.generate(warmup_req).await {
            Ok(mut handle) => {
                let mut drained = 0usize;
                while let Some(ev) = handle.next_event().await {
                    drained = drained.saturating_add(1);
                    match ev {
                        crate::backend::TokenEvent::Finish => break,
                        crate::backend::TokenEvent::Error(err) => {
                            failed = true;
                            tracing::debug!(
                                error = %err,
                                wave_session_id = %wave_session_id,
                                "wave Zone-0 prefill warmup stream reported error"
                            );
                            break;
                        }
                        crate::backend::TokenEvent::Prefill { total_tokens, .. } => {
                            let total_usize = total_tokens as usize;
                            if total_usize > 0 {
                                measured_prefill_tokens = Some(
                                    measured_prefill_tokens
                                        .map_or(total_usize, |prev| prev.max(total_usize)),
                                );
                            }
                            if drained >= MAX_WARMUP_DRAIN_EVENTS {
                                handle.abort();
                                break;
                            }
                        }
                        crate::backend::TokenEvent::Content(_)
                        | crate::backend::TokenEvent::Reasoning(_)
                        | crate::backend::TokenEvent::Queued { .. } => {
                            if drained >= MAX_WARMUP_DRAIN_EVENTS {
                                handle.abort();
                                break;
                            }
                        }
                    }
                }
            }
            Err(err) => {
                failed = true;
                tracing::debug!(
                    error = %err,
                    wave_session_id = %wave_session_id,
                    "wave Zone-0 prefill warmup skipped after generate error"
                );
            }
        }
        if failed {
            0
        } else {
            measured_prefill_tokens.unwrap_or_else(|| {
                zone0_sys_prompt
                    .len()
                    .div_euclid(FALLBACK_BYTES_PER_TOKEN)
                    .max(MIN_WARMED_ZONE0_TOKENS)
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_invalidate_wave_zone0_key_clears_stale_entry_after_eviction() {
        let supervisor = SubagentSupervisor::new();
        let (key, _sid) = SubagentSupervisor::compute_wave_zone0_cache_key(
            "edge0-8b",
            flm_config::SessionExecutionMode::PlanReadOnly,
            "zone0 system prompt",
            &[],
        );
        assert!(!supervisor.is_wave_zone0_warm(&key));
        supervisor.mark_wave_zone0_warm(key.clone(), 256);
        assert!(supervisor.is_wave_zone0_warm(&key));

        assert!(
            supervisor.invalidate_wave_zone0_key(&key),
            "first invalidation must remove the warmed entry"
        );
        assert!(
            !supervisor.is_wave_zone0_warm(&key),
            "invalidated wave_zone0 key must report cold so the next wave re-warms once"
        );
        assert!(
            !supervisor.invalidate_wave_zone0_key(&key),
            "second invalidation must return false"
        );
    }

    #[test]
    fn test_task_requests_inter_agent_messaging_rejects_code_decorators_and_scoped_pkgs() {
        for negative in [
            "Reply with the exact code word sub-ok-73 only.",
            "Install @types/node and @angular/core in package.json.",
            "Add @dataclass and @property decorators and @Override in Kotlin.",
            "Email alice@example.com or first.last@domain.org or @example.com.",
            "Decorate with @pytest.fixture in Python.",
            "Check @media (max-width: 600px) in style.css.",
        ] {
            assert!(
                !task_requests_inter_agent_messaging(negative),
                "unexpected positive on non-messaging prompt: {negative}"
            );
        }
        for positive in [
            "Coordinate with @auditor.",
            "Sync with @security-auditor-2.",
            "Report findings to @parent.",
            "Check findings with @auditor before finishing.",
            "Use send_message to notify your sibling worker.",
            "Call list_agents to inspect active peers.",
        ] {
            assert!(
                task_requests_inter_agent_messaging(positive),
                "expected inter-agent messaging detection for: {positive}"
            );
        }
    }
}
