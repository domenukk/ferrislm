//! Radix KV prefix cache evaluation, page tokenization, and request caching (`L81.I`).

use flm_agent::{
    ContentPart, GenerateRequest, Role,
    agent_loop::{CHARS_PER_RADIX_TOKEN, RADIX_PAGE_BYTE_ALIGNMENT},
};

use crate::tree::ConversationTree;

fn serialized_tools_byte_len(tools: &[flm_agent::ToolSpec]) -> usize {
    let mut total = 0usize;
    for tool in tools {
        total = total
            .saturating_add(tool.name.as_str().len())
            .saturating_add(tool.description.len())
            .saturating_add(tool.parameters_json_arc().len());
    }
    total
}

/// Estimates the token count of the invariant system prompt + tool definitions prefix (`L81.I`).
#[must_use]
pub fn estimate_prefix_tokens(system_prompt: &str, tools: &[flm_agent::ToolSpec]) -> usize {
    let total_bytes = system_prompt
        .len()
        .saturating_add(serialized_tools_byte_len(tools));
    total_bytes.div_ceil(CHARS_PER_RADIX_TOKEN)
}

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0100_0000_01b3;
const PART_TAG_TEXT: u64 = 1;
const PART_TAG_REASONING: u64 = 2;
const PART_TAG_TOOL_CALL: u64 = 3;
const PART_TAG_TOOL_RESULT: u64 = 4;

/// FNV-1a 64-bit hash of byte slice.
#[must_use]
pub fn fnv1a_hash_bytes(bytes: &[u8]) -> u64 {
    let mut hash: u64 = FNV1A_OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

/// Renders a [`GenerateRequest`]'s prefix and conversation history into fixed `RADIX_PAGE_TOKEN_ALIGNMENT` (`64`-token)
/// page digests for Radix KV prefix cache evaluation (`L81.I`).
#[must_use]
pub fn tokenize_turn_into_radix_pages(req: &GenerateRequest) -> Vec<u64> {
    let mut canonical_stream = Vec::new();
    let sys_text = match req.messages.first().filter(|m| m.role == Role::System) {
        Some(m) => {
            let mut s = String::new();
            for p in &m.content {
                if let ContentPart::Text(t) = p {
                    s.push_str(t);
                }
            }
            s
        }
        None => String::new(),
    };

    canonical_stream.extend_from_slice(sys_text.as_bytes());
    for tool in &req.tools {
        canonical_stream.extend_from_slice(tool.name.as_str().as_bytes());
        canonical_stream.extend_from_slice(tool.description.as_bytes());
        canonical_stream.extend_from_slice(tool.parameters_json_arc().as_bytes());
    }
    let prefix_rem = canonical_stream.len() % RADIX_PAGE_BYTE_ALIGNMENT;
    if prefix_rem != 0 {
        canonical_stream.resize(
            canonical_stream
                .len()
                .saturating_add(RADIX_PAGE_BYTE_ALIGNMENT - prefix_rem),
            b' ',
        );
    }

    for msg in &req.messages {
        if msg.role == Role::System {
            continue;
        }
        for part in &msg.content {
            let mut chunk_bytes = Vec::new();
            match part {
                ContentPart::Text(t) | ContentPart::Reasoning(t) => {
                    chunk_bytes.extend_from_slice(t.as_bytes());
                }
                ContentPart::ToolCall {
                    id,
                    name,
                    arguments,
                } => {
                    chunk_bytes.extend_from_slice(id.as_str().as_bytes());
                    chunk_bytes.extend_from_slice(name.as_str().as_bytes());
                    chunk_bytes.extend_from_slice(arguments.as_bytes());
                }
                ContentPart::ToolResult { id, output, .. } => {
                    chunk_bytes.extend_from_slice(id.as_str().as_bytes());
                    chunk_bytes.extend_from_slice(output.as_bytes());
                }
            }
            let rem = chunk_bytes.len() % RADIX_PAGE_BYTE_ALIGNMENT;
            if rem != 0 {
                chunk_bytes.resize(
                    chunk_bytes
                        .len()
                        .saturating_add(RADIX_PAGE_BYTE_ALIGNMENT - rem),
                    b' ',
                );
            }
            canonical_stream.extend_from_slice(&chunk_bytes);
        }
    }

    canonical_stream
        .chunks(RADIX_PAGE_BYTE_ALIGNMENT)
        .map(fnv1a_hash_bytes)
        .collect()
}

/// Computes the Radix KV prefix cache hit rate (`0.0..=1.0`) across a multi-turn session (`L81.I`).
///
/// Turn 0 populates the Radix KV page cache; subsequent turns (`turns[1..]`) measure the fraction
/// of prefix pages (system prompt + tool definitions + prior turn context) that match cached pages.
#[must_use]
pub fn measure_radix_prefix_cache_hit_rate(turns: &[GenerateRequest]) -> f64 {
    let Some((first_turn, rest_turns)) = turns.split_first() else {
        return 1.0;
    };
    if rest_turns.is_empty() {
        return 1.0;
    }
    let mut cached_prefix_pages = tokenize_turn_into_radix_pages(first_turn);
    let mut total_evaluated_pages = 0usize;
    let mut hit_pages = 0usize;

    for turn in rest_turns {
        let pages = tokenize_turn_into_radix_pages(turn);
        if pages.is_empty() {
            continue;
        }
        let prefix_len = pages.len().saturating_sub(1).max(1);
        total_evaluated_pages = total_evaluated_pages.saturating_add(prefix_len);
        let mut matched = 0usize;
        for (idx, &page_hash) in pages.iter().take(prefix_len).enumerate() {
            if cached_prefix_pages.get(idx) == Some(&page_hash) {
                matched = matched.saturating_add(1);
            } else {
                break;
            }
        }
        hit_pages = hit_pages.saturating_add(matched);
        cached_prefix_pages = pages;
    }

    if total_evaluated_pages == 0 {
        1.0
    } else {
        let hits = match u32::try_from(hit_pages) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(error = %err, hit_pages, "hit_pages exceeded u32::MAX; clamping");
                u32::MAX
            }
        };
        let total = match u32::try_from(total_evaluated_pages) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(error = %err, total_evaluated_pages, "total_evaluated_pages exceeded u32::MAX; clamping");
                u32::MAX
            }
        };
        f64::from(hits) / f64::from(total)
    }
}

/// Copyable snapshot of explicitly configured `[sampling]` overrides resolved from live config.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LiveSamplingOverrides {
    /// Explicitly configured `[sampling].temperature` stored as `f32::to_bits`.
    pub temperature_bits: Option<u32>,
    /// Explicitly configured `[sampling].top_p` stored as `f32::to_bits`.
    pub top_p_bits: Option<u32>,
    /// Explicitly configured `[sampling].top_k` (`>= 1`).
    pub top_k: Option<usize>,
    /// Explicitly configured `[sampling].max_output_tokens`.
    pub max_output_tokens: Option<u32>,
    /// Explicitly configured `[sampling].seed`.
    pub seed: Option<u64>,
    /// Explicitly configured `[sampling].reasoning_budget`.
    pub reasoning_budget: Option<usize>,
}

fn snapshot_has_explicit_sampling_key(
    snap: &flm_config::ConfigOverviewSnapshot,
    key: &str,
) -> bool {
    let default_display = flm_config::ConfigLayer::Default.display_name();
    let default_slug = flm_config::ConfigLayer::Default.as_str();
    snap.provenance
        .iter()
        .any(|item| item.key == key && item.layer != default_display && item.layer != default_slug)
}

impl LiveSamplingOverrides {
    /// Derives active user `[sampling]` overrides from `snap` and an optional cold-start fallback.
    ///
    /// Fields sitting at built-in `ConfigLayer::Default` stay `None` so per-preset sampling
    /// profiles remain intact until the user explicitly configures an override.
    #[must_use]
    pub fn from_snapshot(
        snap: &flm_config::ConfigOverviewSnapshot,
        cold_start_fallback: Option<&flm_config::sampling::SamplingConfig>,
    ) -> Self {
        use flm_config::sampling::{
            SAMPLING_MAX_OUTPUT_TOKENS_KEY, SAMPLING_REASONING_BUDGET_KEY, SAMPLING_SEED_KEY,
            SAMPLING_TEMPERATURE_KEY, SAMPLING_TOP_K_KEY, SAMPLING_TOP_P_KEY, SamplingConfig,
        };

        let def = SamplingConfig::default();
        let live = &snap.config.sampling;

        let temperature_bits = if snapshot_has_explicit_sampling_key(snap, SAMPLING_TEMPERATURE_KEY)
            || live.temperature != def.temperature
        {
            Some(live.temperature.as_f32().to_bits())
        } else {
            cold_start_fallback
                .filter(|c| c.temperature != def.temperature)
                .map(|c| c.temperature.as_f32().to_bits())
        };

        let top_p_bits = if snapshot_has_explicit_sampling_key(snap, SAMPLING_TOP_P_KEY)
            || live.top_p != def.top_p
        {
            Some(live.top_p.as_f32().to_bits())
        } else {
            cold_start_fallback
                .filter(|c| c.top_p != def.top_p)
                .map(|c| c.top_p.as_f32().to_bits())
        };

        let top_k = if snapshot_has_explicit_sampling_key(snap, SAMPLING_TOP_K_KEY)
            || live.top_k.is_some()
        {
            live.top_k.filter(|&k| k > 0)
        } else {
            cold_start_fallback.and_then(|c| c.top_k).filter(|&k| k > 0)
        };

        let max_output_tokens =
            if snapshot_has_explicit_sampling_key(snap, SAMPLING_MAX_OUTPUT_TOKENS_KEY)
                || live.max_output_tokens != def.max_output_tokens
            {
                Some(live.max_output_tokens)
            } else {
                cold_start_fallback
                    .filter(|c| c.max_output_tokens != def.max_output_tokens)
                    .map(|c| c.max_output_tokens)
            };

        let seed =
            if snapshot_has_explicit_sampling_key(snap, SAMPLING_SEED_KEY) || live.seed.is_some() {
                live.seed
            } else {
                cold_start_fallback.and_then(|c| c.seed)
            };

        let reasoning_budget =
            if snapshot_has_explicit_sampling_key(snap, SAMPLING_REASONING_BUDGET_KEY)
                || live.reasoning_budget.is_some()
            {
                live.reasoning_budget
            } else {
                cold_start_fallback.and_then(|c| c.reasoning_budget)
            };

        Self {
            temperature_bits,
            top_p_bits,
            top_k,
            max_output_tokens,
            seed,
            reasoning_budget,
        }
    }

    /// Derives active sampling overrides for `active_model_id` by overlaying
    /// `[sampling.per_model.<model_id>]` (matching exact ID or basename after `/`) on top of
    /// global `[sampling]` overrides.
    ///
    /// Precedence: `per_model override > explicit global [sampling] override > active preset`.
    #[must_use]
    pub fn for_model(
        snap: &flm_config::ConfigOverviewSnapshot,
        cold_start_fallback: Option<&flm_config::sampling::SamplingConfig>,
        active_model_id: &str,
    ) -> Self {
        let mut resolved = Self::from_snapshot(snap, cold_start_fallback);
        let model_override = snap
            .config
            .sampling
            .override_for_model(active_model_id)
            .or_else(|| cold_start_fallback.and_then(|c| c.override_for_model(active_model_id)));
        if let Some(ov) = model_override {
            resolved.apply_model_override(ov);
        }
        resolved
    }

    /// Derives overrides solely from a cold-start [`flm_config::sampling::SamplingConfig`].
    #[must_use]
    pub fn from_cold_start(cold: &flm_config::sampling::SamplingConfig) -> Self {
        let def = flm_config::sampling::SamplingConfig::default();
        Self {
            temperature_bits: (cold.temperature != def.temperature)
                .then(|| cold.temperature.as_f32().to_bits()),
            top_p_bits: (cold.top_p != def.top_p).then(|| cold.top_p.as_f32().to_bits()),
            top_k: cold.top_k.filter(|&k| k > 0),
            max_output_tokens: (cold.max_output_tokens != def.max_output_tokens)
                .then_some(cold.max_output_tokens),
            seed: cold.seed,
            reasoning_budget: cold.reasoning_budget,
        }
    }

    /// Derives cold-start sampling overrides for `active_model_id`, overlaying any matching
    /// `[sampling.per_model]` entry.
    #[must_use]
    pub fn from_cold_start_for_model(
        cold: &flm_config::sampling::SamplingConfig,
        active_model_id: &str,
    ) -> Self {
        let mut resolved = Self::from_cold_start(cold);
        if let Some(ov) = cold.override_for_model(active_model_id) {
            resolved.apply_model_override(ov);
        }
        resolved
    }

    /// Applies any present fields from a [`flm_config::sampling::ModelSamplingOverride`] on top of
    /// `self` so per-model settings take highest precedence.
    pub fn apply_model_override(&mut self, ov: &flm_config::sampling::ModelSamplingOverride) {
        if let Some(temp) = ov.temperature {
            self.temperature_bits = Some(temp.as_f32().to_bits());
        }
        if let Some(top_p) = ov.top_p {
            self.top_p_bits = Some(top_p.as_f32().to_bits());
        }
        if let Some(top_k) = ov.top_k.filter(|&k| k > 0) {
            self.top_k = Some(top_k);
        }
        if let Some(max_tok) = ov.max_output_tokens {
            self.max_output_tokens = Some(max_tok);
        }
        if let Some(seed) = ov.seed {
            self.seed = Some(seed);
        }
        if let Some(budget) = ov.reasoning_budget {
            self.reasoning_budget = Some(budget);
        }
    }

    /// Fills any unset (`None`) fields in `self` from `fallback`.
    pub const fn fill_unset_from(&mut self, fallback: Self) {
        if self.temperature_bits.is_none() {
            self.temperature_bits = fallback.temperature_bits;
        }
        if self.top_p_bits.is_none() {
            self.top_p_bits = fallback.top_p_bits;
        }
        if self.top_k.is_none() {
            self.top_k = fallback.top_k;
        }
        if self.max_output_tokens.is_none() {
            self.max_output_tokens = fallback.max_output_tokens;
        }
        if self.seed.is_none() {
            self.seed = fallback.seed;
        }
        if self.reasoning_budget.is_none() {
            self.reasoning_budget = fallback.reasoning_budget;
        }
    }

    /// Returns the explicit temperature override, if set.
    #[must_use]
    pub const fn temperature(self) -> Option<f32> {
        match self.temperature_bits {
            Some(bits) => Some(f32::from_bits(bits)),
            None => None,
        }
    }

    /// Returns the explicit `top_p` override, if set.
    #[must_use]
    pub const fn top_p(self) -> Option<f32> {
        match self.top_p_bits {
            Some(bits) => Some(f32::from_bits(bits)),
            None => None,
        }
    }
}

/// Cache key for memoizing turn prompt generation requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TurnPromptCacheKey {
    /// Hash of the conversation identifier.
    pub conv_hash: u64,
    /// Preset fingerprint.
    pub preset_hash: u64,
    /// Active backend model identifier hash.
    pub backend_model_hash: u64,
    /// Active backend maximum context length in tokens.
    pub max_context_tokens: u32,
    /// Run identifier hash.
    pub run_hash: u64,
    /// Node count in conversation tree.
    pub node_count: usize,
    /// Cursor message hash.
    pub cursor_hash: u64,
    /// Number of content parts in cursor node.
    pub cursor_content_parts_len: usize,
    /// Hash of cursor node content.
    pub cursor_content_hash: u64,
    /// Branch mutation counter.
    pub branch_counter: u32,
    /// Last update timestamp.
    pub updated_at: u64,
    /// Gate R test flags.
    pub gate_r_flags: u8,
    /// Sticky thinking resolution.
    pub thinking_res: Option<(bool, usize)>,
    /// Number of appended tools in conversation toolset.
    pub appended_tools_count: usize,
    /// Active user `[sampling]` overrides so live settings changes bypass stale cached requests.
    pub sampling_overrides: LiveSamplingOverrides,
    /// Fingerprint of backend `default_sampling()` (`0` when `None`) so checkpoint changes invalidate cache.
    pub checkpoint_sampling_hash: u64,
}

/// Computes the content part count and FNV-1a hash of the cursor node message in `tree`.
#[must_use]
pub fn hash_cursor_node_content(tree: &ConversationTree) -> (usize, u64) {
    tree.cursor
        .as_ref()
        .and_then(|c| tree.nodes.get(c))
        .map_or((0, 0), |node| {
            let mut h: u64 = FNV1A_OFFSET_BASIS;
            for part in &node.message.content {
                match part {
                    ContentPart::Text(s) => {
                        h ^= PART_TAG_TEXT;
                        h = h.wrapping_mul(FNV1A_PRIME);
                        h ^= fnv1a_hash_bytes(s.as_bytes());
                        h = h.wrapping_mul(FNV1A_PRIME);
                    }
                    ContentPart::Reasoning(s) => {
                        h ^= PART_TAG_REASONING;
                        h = h.wrapping_mul(FNV1A_PRIME);
                        h ^= fnv1a_hash_bytes(s.as_bytes());
                        h = h.wrapping_mul(FNV1A_PRIME);
                    }
                    ContentPart::ToolCall {
                        id,
                        name,
                        arguments,
                    } => {
                        h ^= PART_TAG_TOOL_CALL;
                        h = h.wrapping_mul(FNV1A_PRIME);
                        h ^= fnv1a_hash_bytes(id.as_str().as_bytes());
                        h = h.wrapping_mul(FNV1A_PRIME);
                        h ^= fnv1a_hash_bytes(name.as_bytes());
                        h = h.wrapping_mul(FNV1A_PRIME);
                        h ^= fnv1a_hash_bytes(arguments.as_bytes());
                        h = h.wrapping_mul(FNV1A_PRIME);
                    }
                    ContentPart::ToolResult {
                        id,
                        output,
                        is_error,
                    } => {
                        h ^= PART_TAG_TOOL_RESULT;
                        h = h.wrapping_mul(FNV1A_PRIME);
                        h ^= fnv1a_hash_bytes(id.as_str().as_bytes());
                        h = h.wrapping_mul(FNV1A_PRIME);
                        h ^= fnv1a_hash_bytes(output.as_bytes());
                        h = h.wrapping_mul(FNV1A_PRIME);
                        h ^= u64::from(*is_error);
                        h = h.wrapping_mul(FNV1A_PRIME);
                    }
                }
            }
            (node.message.content.len(), h)
        })
}

const TURN_REQUEST_CACHE_SLOTS: usize = 8;
type TurnRequestCacheSlot = Option<(TurnPromptCacheKey, GenerateRequest)>;
type TurnRequestCacheRing = ([TurnRequestCacheSlot; TURN_REQUEST_CACHE_SLOTS], usize);

thread_local! {
    /// Thread-local multi-entry ring cache for recently prepared turn requests across concurrent conversations.
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static TURN_REQUEST_CACHE: std::cell::RefCell<TurnRequestCacheRing> =
        const { std::cell::RefCell::new(([None, None, None, None, None, None, None, None], 0)) };
}

pub(crate) fn lookup_cached_turn_request(key: &TurnPromptCacheKey) -> Option<GenerateRequest> {
    TURN_REQUEST_CACHE.with(|cell| {
        let guard = cell.borrow();
        guard
            .0
            .iter()
            .flatten()
            .find(|(cached_key, _)| cached_key == key)
            .map(|(_, req)| req.clone())
    })
}

pub(crate) fn store_cached_turn_request(key: TurnPromptCacheKey, req: GenerateRequest) {
    TURN_REQUEST_CACHE.with(|cell| {
        let mut guard = cell.borrow_mut();
        if let Some(existing) = guard
            .0
            .iter_mut()
            .find(|s| matches!(s, Some((k, _)) if k == &key))
        {
            *existing = Some((key, req));
            return;
        }
        if let Some(empty) = guard.0.iter_mut().find(|s| s.is_none()) {
            *empty = Some((key, req));
            return;
        }
        let cursor = guard.1 % TURN_REQUEST_CACHE_SLOTS;
        if let Some(slot) = guard.0.get_mut(cursor) {
            *slot = Some((key, req));
        }
        guard.1 = (cursor + 1) % TURN_REQUEST_CACHE_SLOTS;
    });
}

#[cfg(test)]
mod tests {
    use flm_agent::{Message, MessageMeta, types::ToolCallId};

    use super::*;
    use crate::types::{ConversationId, MessageId, PresetId};

    #[test]
    fn test_system_prefix_padded_before_messages_and_tool_call_not_double_encoded() {
        let sys_msg = Message {
            id: MessageId::new("sys"),
            role: Role::System,
            content: vec![ContentPart::Text("unaligned system prompt".to_owned())],
            meta: MessageMeta::default(),
        };
        let req1 = GenerateRequest {
            messages: vec![sys_msg.clone(), Message::user("first user turn")],
            ..Default::default()
        };
        let req2 = GenerateRequest {
            messages: vec![sys_msg, Message::user("different second user turn")],
            ..Default::default()
        };
        let pages1 = tokenize_turn_into_radix_pages(&req1);
        let pages2 = tokenize_turn_into_radix_pages(&req2);
        assert_eq!(pages1.len(), 2);
        assert_eq!(pages2.len(), 2);
        assert_eq!(
            pages1[0], pages2[0],
            "unaligned system prefix must be padded to page boundary so page 0 is invariant across user turns"
        );
        assert_ne!(pages1[1], pages2[1]);

        let raw_args = r#"{"cmd":"ls"}"#;
        let tool_req = GenerateRequest {
            messages: vec![Message {
                id: MessageId::new("asst"),
                role: Role::Assistant,
                content: vec![ContentPart::ToolCall {
                    id: ToolCallId::new("c1"),
                    name: "shell".to_owned(),
                    arguments: raw_args.to_owned(),
                }],
                meta: MessageMeta::default(),
            }],
            ..Default::default()
        };
        let mut expected_chunk = b"c1shell{\"cmd\":\"ls\"}".to_vec();
        expected_chunk.resize(RADIX_PAGE_BYTE_ALIGNMENT, b' ');
        let pages_tool = tokenize_turn_into_radix_pages(&tool_req);
        assert_eq!(pages_tool, vec![fnv1a_hash_bytes(&expected_chunk)]);
    }

    #[test]
    fn test_hash_cursor_node_content_distinguishes_variants_and_empty_turns_hit_rate() {
        let mut tree_text =
            ConversationTree::new(ConversationId::new("c1"), PresetId::new("default"));
        let id1 = tree_text
            .append_assistant_placeholder(None)
            .expect("placeholder");
        if let Some(node) = tree_text.nodes.get_mut(&id1) {
            node.message.content = vec![ContentPart::Text("same payload".to_owned())];
        }

        let mut tree_reasoning =
            ConversationTree::new(ConversationId::new("c1"), PresetId::new("default"));
        let id2 = tree_reasoning
            .append_assistant_placeholder(None)
            .expect("placeholder");
        if let Some(node) = tree_reasoning.nodes.get_mut(&id2) {
            node.message.content = vec![ContentPart::Reasoning("same payload".to_owned())];
        }

        let (_, h_text) = hash_cursor_node_content(&tree_text);
        let (_, h_reasoning) = hash_cursor_node_content(&tree_reasoning);
        assert_ne!(
            h_text, h_reasoning,
            "Text and Reasoning content parts with identical string must produce distinct hashes"
        );

        let empty_turns = vec![GenerateRequest::default(), GenerateRequest::default()];
        let rate = measure_radix_prefix_cache_hit_rate(&empty_turns);
        assert!((rate - 1.0).abs() < f64::EPSILON);
    }
}
