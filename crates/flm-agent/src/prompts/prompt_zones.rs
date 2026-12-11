#![forbid(unsafe_code)]
//! `RadixKvCache` 3-Zone Static-to-Dynamic Prompt Stratification (`L72.F.4`).
//!
//! Enforces strict KV prefix stability across asynchronous tool/subagent/timer wakeups:
//! - **Zone 0 (`Zone0StaticPrefix`)**: Immutable `System + BTreeMap<ToolName, ToolSpec>` prefix
//!   pre-tokenized once into 16-token aligned `Arc<[u32]>` blocks and pinned in [`crate::prompt_zones::StratifiedRadixKvCache`].
//! - **Zone 1 (`Zone1AppendOnlyTrajectory`)**: Append-only turn slots where `PendingAsync { handle }`
//!   tool results are permanently frozen in their original turn slot so later out-of-order completions
//!   never mutate historical turns or invalidate their KV blocks.
//! - **Zone 2 (`Zone2WakeupTail`)**: Tail-appended `<inbox_batch>` and `<turn_context_delta>` sorted
//!   deterministically by `(InboxPriorityTier, UnixTimestampMs, DurableMsgId)` and rendered via
//!   `prompts/hooks/inbox_wakeup_batch.tmpl.md` / [`crate::tool_prompts::render_inbox_batch_into`].

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use serde::{Deserialize, Serialize};

use crate::{
    durable::{AsyncHandle, DurableMsgId},
    inbox::AgentInboxMessage,
    tool::ToolSpec,
    tool_prompts::{
        MAX_TURN_INBOX_BATCH_BYTES, render_inbox_batch_into, render_inbox_wakeup_batch,
    },
    types::{ToolName, UnixTimestampMs},
};
pub use crate::{
    inbox_compaction::InboxPriorityTier,
    model_roster::{ModelRosterRow, render_model_roster_zone},
};

/// Renders the `<model_roster>` zone if the active tool manifest contains `spawn_subagent` (`L100.B.2`).
#[must_use]
pub fn render_model_roster_zone_for_tools(
    rows: &[ModelRosterRow],
    tools: &BTreeMap<ToolName, ToolSpec>,
) -> String {
    let has_spawn = tools.keys().any(|name| name.as_str() == "spawn_subagent");
    render_model_roster_zone(rows, has_spawn)
}

/// Number of tokens per `RadixKvCache` physical page block (`16` tokens).
pub const RADIX_KV_BLOCK_TOKENS: usize = 16;

/// Canonical 16-token `RadixKvCache` alignment unit for `Zone0StaticPrefix` (`L138.A.1`).
pub const ZONE0_RADIX_BLOCK_TOKENS: usize = RADIX_KV_BLOCK_TOKENS;

/// Hard token cap for pinned core memory (`MEMORY.md`) injected into `Zone0StaticPrefix` (`L138.A.1`).
pub const MAX_PINNED_MEMORY_TOKENS: usize = 1024;

/// Default token cap for the `<memory_catalog>` topic index injected into `Zone0StaticPrefix`.
pub const MAX_MEMORY_CATALOG_TOKENS: usize = 384;

/// Bytes-per-token multiplier matching [`tokenize_aligned_16`] (`4` bytes per token).
const BYTES_PER_ZONE0_TOKEN: usize = 4;

/// Opening tag of the Zone-0 skill catalog block.
pub const TAG_SKILLS_OPEN: &str = "<skills>";

/// Closing tag of the Zone-0 skill catalog block.
pub const TAG_SKILLS_CLOSE: &str = "</skills>";

/// Opening tag of the Zone-0 memory topic catalog block.
pub const TAG_MEMORY_CATALOG_OPEN: &str = "<memory_catalog>";

/// Closing tag of the Zone-0 memory topic catalog block.
pub const TAG_MEMORY_CATALOG_CLOSE: &str = "</memory_catalog>";

/// Opening tag of the Zone-0 project context block.
pub const TAG_PROJECT_CONTEXT_OPEN: &str = "<project_context>";

/// Closing tag of the Zone-0 project context block.
pub const TAG_PROJECT_CONTEXT_CLOSE: &str = "</project_context>";

/// Zone-0 catalog blocks as `(open, close)` tag pairs.
pub const ZONE0_CATALOG_BLOCK_TAGS: [(&str, &str); 3] = [
    (TAG_SKILLS_OPEN, TAG_SKILLS_CLOSE),
    (TAG_MEMORY_CATALOG_OPEN, TAG_MEMORY_CATALOG_CLOSE),
    (TAG_PROJECT_CONTEXT_OPEN, TAG_PROJECT_CONTEXT_CLOSE),
];

/// Sanitizes untrusted or user-authored Markdown persona/memory blocks (`SOUL.md`, `USER.md`,
/// `MEMORY.md`, and topic catalog metadata) for safe interpolation into `Zone0StaticPrefix` (`L138.A.1`).
///
/// Strips NUL bytes and neutralizes `<tool_call>`, `<tool_response>`, `<|im_start|>`, `<|im_end|>`,
/// and closing tag breakouts (`</soul_context>`, `</user_context>`, `</memory_context>`, `</memory_catalog>`).
#[must_use]
pub fn sanitize_markdown_memory_block(raw: &str) -> String {
    let hardened = crate::hardening::sanitize_project_instructions(raw);
    let unwrapped = hardened
        .replace(crate::hardening::UNTRUSTED_QUARANTINE_OPEN_TAG, "")
        .replace(crate::hardening::UNTRUSTED_QUARANTINE_CLOSE_TAG, "")
        .replace(crate::quarantine::TOOL_OUTPUT_QUARANTINE_OPEN_TAG, "")
        .replace(crate::quarantine::TOOL_OUTPUT_QUARANTINE_CLOSE_TAG, "")
        .replace("&lt;untrusted_tool_output&gt;", "")
        .replace("&lt;/untrusted_tool_output&gt;", "")
        .replace("&lt;tool_output_quarantine&gt;", "")
        .replace("&lt;/tool_output_quarantine&gt;", "");
    let interpolated = crate::tool_prompts::sanitize_prompt_interpolation(unwrapped.trim());
    let mut cleaned = interpolated.into_owned();
    for &marker in FORBIDDEN_VOLATILE_ZONE0_MARKERS {
        if cleaned.contains(marker) {
            let safe_marker = marker.replace('=', ":");
            cleaned = cleaned.replace(marker, &safe_marker);
        }
    }
    cleaned
}

/// Truncates pinned `MEMORY.md` text so that neither its whitespace word count nor its
/// 4-byte token count exceeds `max_tokens` (`MAX_PINNED_MEMORY_TOKENS = 1024`, `L138.A.1`).
#[must_use]
pub fn truncate_pinned_memory_tokens(text: &str, max_tokens: usize) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() || max_tokens == 0 {
        return String::new();
    }
    let max_bytes = max_tokens.saturating_mul(BYTES_PER_ZONE0_TOKEN);
    let mut out = String::with_capacity(trimmed.len().min(max_bytes));
    let mut word_count = 0_usize;

    for line in trimmed.lines() {
        let mut line_words = Vec::new();
        for word in line.split_whitespace() {
            if word_count >= max_tokens {
                break;
            }
            let sep_len = usize::from(!out.is_empty() || !line_words.is_empty());
            let candidate_len = out
                .len()
                .saturating_add(line_words.iter().map(|w: &&str| w.len() + 1).sum::<usize>())
                .saturating_add(sep_len)
                .saturating_add(word.len());
            if candidate_len > max_bytes {
                break;
            }
            line_words.push(word);
            word_count = word_count.saturating_add(1);
        }
        if !line_words.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&line_words.join(" "));
        }
        if word_count >= max_tokens || out.len() >= max_bytes {
            break;
        }
    }
    out
}

/// Renders the Zone 0 persona and memory prefix (`<soul_context>`, `<user_context>`,
/// `<memory_context>`, and `<memory_catalog>`) from discovered ecosystem assets (`L138.A.1`).
///
/// Enforces the **0-Token Idle Guarantee**: when `SOUL.md`, `USER.md`, `MEMORY.md`, and
/// `memory/*.md` are absent, returns an empty string (`0` characters and `0` tokens).
#[must_use]
pub fn render_zone0_memory_prefix(assets: &flm_config::DiscoveredEcosystemAssets) -> String {
    render_zone0_memory_prefix_with_options(assets, true, MAX_MEMORY_CATALOG_TOKENS)
}

/// Renders the Zone 0 persona and memory prefix with an explicit `memory_enabled` opt-in gate
/// and `max_catalog_tokens` token ceiling on `<memory_catalog>`.
///
/// When `!memory_enabled`, `<memory_context>` and `<memory_catalog>` are omitted (`0` memory tokens).
#[must_use]
pub fn render_zone0_memory_prefix_with_options(
    assets: &flm_config::DiscoveredEcosystemAssets,
    memory_enabled: bool,
    max_catalog_tokens: usize,
) -> String {
    let mut sections: Vec<String> = Vec::new();

    if let Some(soul) = assets.soul_md.as_deref() {
        let sanitized = sanitize_markdown_memory_block(soul);
        let trimmed = sanitized.trim();
        if !trimmed.is_empty() {
            sections.push(format!("<soul_context>\n{trimmed}\n</soul_context>"));
        }
    }

    if let Some(user) = assets.user_md.as_deref() {
        let sanitized = sanitize_markdown_memory_block(user);
        let trimmed = sanitized.trim();
        if !trimmed.is_empty() {
            sections.push(format!("<user_context>\n{trimmed}\n</user_context>"));
        }
    }

    if !memory_enabled {
        return sections.join("\n\n");
    }

    if let Some(memory) = assets.memory_md.as_deref() {
        let sanitized = sanitize_markdown_memory_block(memory);
        let truncated = truncate_pinned_memory_tokens(&sanitized, MAX_PINNED_MEMORY_TOKENS);
        if !truncated.is_empty() {
            sections.push(format!("<memory_context>\n{truncated}\n</memory_context>"));
        }
    }

    if !assets.memory_topics.is_empty() && max_catalog_tokens > 0 {
        let max_catalog_bytes = max_catalog_tokens.saturating_mul(BYTES_PER_ZONE0_TOKEN);
        let mut catalog_lines = Vec::with_capacity(assets.memory_topics.len());
        let mut used_bytes = "<memory_catalog>\n\n</memory_catalog>".len();
        let mut omitted = 0usize;
        for topic in &assets.memory_topics {
            let safe_slug = sanitize_markdown_memory_block(&topic.slug);
            let safe_path = sanitize_markdown_memory_block(&topic.relative_path);
            let safe_desc = sanitize_markdown_memory_block(&topic.description);
            let line = match topic.updated_at.as_deref() {
                Some(ts) if !ts.trim().is_empty() => {
                    let safe_ts = sanitize_markdown_memory_block(ts.trim());
                    format!(
                        "- slug: {} | path: {} | description: {} | updated_at: {}",
                        safe_slug.trim(),
                        safe_path.trim(),
                        safe_desc.trim(),
                        safe_ts.trim()
                    )
                }
                _ => format!(
                    "- slug: {} | path: {} | description: {}",
                    safe_slug.trim(),
                    safe_path.trim(),
                    safe_desc.trim()
                ),
            };
            if !catalog_lines.is_empty()
                && used_bytes.saturating_add(line.len() + 1) > max_catalog_bytes
            {
                omitted = omitted.saturating_add(1);
                continue;
            }
            used_bytes = used_bytes.saturating_add(line.len() + 1);
            catalog_lines.push(line);
        }
        if omitted > 0 {
            catalog_lines.push(format!(
                "- ... (+{omitted} more topics omitted from catalog; use memory_search to query)"
            ));
        }
        sections.push(format!(
            "<memory_catalog>\n{}\n</memory_catalog>",
            catalog_lines.join("\n")
        ));
    }

    sections.join("\n\n")
}

/// FNV-1a 64-bit offset basis for deterministic 16-token rolling prefix hashing.
const FNV1A_64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit prime multiplier.
const FNV1A_64_PRIME: u64 = 0x0100_0000_01b3;

const FORBIDDEN_VOLATILE_ZONE0_MARKERS: &[&str] = &[
    "unix_timestamp_ms=",
    "current_cwd=",
    "battery_pct=",
    "active_tasks_table=",
];

/// Error returned when a Zone 0 static prefix contains volatile telemetry markers (`L72.F.4`).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ZoneViolationError {
    /// Volatile field detected in Zone 0 static system prefix.
    #[error("volatile marker '{marker}' is forbidden in Zone 0 static prefix")]
    VolatileMarkerInZone0 {
        /// Offending marker string.
        marker: &'static str,
    },
}

/// Deterministic tokenizer converting text into 16-token aligned `Arc<[u32]>` blocks (`L72.F.4`).
#[must_use]
pub fn tokenize_aligned_16(text: &str) -> Arc<[u32]> {
    let bytes = text.as_bytes();
    let mut tokens: Vec<u32> =
        Vec::with_capacity((bytes.len() >> 2).saturating_add(ZONE0_RADIX_BLOCK_TOKENS));
    for chunk in bytes.chunks(4) {
        let mut word = [0_u8; 4];
        if let Some(dst) = word.get_mut(..chunk.len()) {
            dst.copy_from_slice(chunk);
        }
        tokens.push(u32::from_le_bytes(word).saturating_add(1));
    }
    if tokens.is_empty() {
        tokens.push(1);
    }
    let rem = tokens.len() % ZONE0_RADIX_BLOCK_TOKENS;
    if rem != 0 {
        let pad = ZONE0_RADIX_BLOCK_TOKENS - rem;
        tokens.extend(std::iter::repeat_n(0_u32, pad));
    }
    Arc::from(tokens)
}

pub(crate) fn hash_token_block(parent_hash: u64, block: &[u32; RADIX_KV_BLOCK_TOKENS]) -> u64 {
    let mut h = parent_hash;
    for &tok in block {
        for b in tok.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV1A_64_PRIME);
        }
    }
    h
}

/// Zone 0: Immutable `System + BTreeMap<ToolName, ToolSpec>` prefix (`L72.F.4`, `L138.A.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Zone0StaticPrefix {
    /// Canonical rendered system + sorted tool manifest text.
    rendered_text: Arc<str>,
    /// Pre-tokenized 16-token aligned token IDs pinned once in `RadixKvCache`.
    tokens: Arc<[u32]>,
    /// Cumulative rolling hash at the end of Zone 0.
    terminal_hash: u64,
}

impl Zone0StaticPrefix {
    /// Constructs and pre-tokenizes the immutable Zone 0 prefix from `system_instructions` and a
    /// deterministically sorted `BTreeMap<ToolName, ToolSpec>`.
    ///
    /// # Errors
    /// Returns [`ZoneViolationError::VolatileMarkerInZone0`] if `system_instructions` embeds volatile
    /// timestamps, `cwd`, battery percentages, or live task tables.
    pub fn new(
        system_instructions: &str,
        tools: &BTreeMap<ToolName, ToolSpec>,
    ) -> Result<Self, ZoneViolationError> {
        for &marker in FORBIDDEN_VOLATILE_ZONE0_MARKERS {
            if system_instructions.contains(marker) {
                return Err(ZoneViolationError::VolatileMarkerInZone0 { marker });
            }
        }
        let mut buf = String::with_capacity(system_instructions.len().saturating_add(1024));
        buf.push_str("<zone0_system>\n");
        buf.push_str(system_instructions.trim());
        buf.push_str("\n<tools>\n");
        for (name, spec) in tools {
            let neutralized_name = crate::hardening::neutralize_chatml_delimiters(name.as_str());
            let safe_name = crate::prompts::sanitize_prompt_interpolation(&neutralized_name);
            let neutralized_schema =
                crate::hardening::neutralize_chatml_delimiters(spec.parameters_json_arc().as_ref());
            let safe_schema = crate::prompts::sanitize_prompt_interpolation(&neutralized_schema);
            buf.push_str(&safe_name);
            buf.push(':');
            buf.push_str(&safe_schema);
            buf.push('\n');
        }
        buf.push_str("</tools>\n</zone0_system>");

        let tokens = tokenize_aligned_16(&buf);
        let mut rolling = FNV1A_64_OFFSET;
        for chunk in tokens.as_chunks::<ZONE0_RADIX_BLOCK_TOKENS>().0 {
            let mut arr = [0_u32; ZONE0_RADIX_BLOCK_TOKENS];
            arr.copy_from_slice(chunk);
            rolling = hash_token_block(rolling, &arr);
        }
        Ok(Self {
            rendered_text: Arc::from(buf),
            tokens,
            terminal_hash: rolling,
        })
    }

    /// Constructs and pre-tokenizes the immutable Zone 0 prefix with discovered Markdown persona
    /// (`SOUL.md`, `USER.md`), pinned core memory (`MEMORY.md` capped at [`MAX_PINNED_MEMORY_TOKENS`]),
    /// and progressive `<memory_catalog>` metadata (`L138.A.1`).
    ///
    /// Enforces the **0-Token Idle Guarantee**: when `assets` has no persona or memory files,
    /// produces the exact same character and token sequence as [`Self::new`].
    ///
    /// # Errors
    /// Returns [`ZoneViolationError::VolatileMarkerInZone0`] if `system_instructions` embeds volatile markers.
    pub fn with_ecosystem_assets(
        system_instructions: &str,
        tools: &BTreeMap<ToolName, ToolSpec>,
        assets: &flm_config::DiscoveredEcosystemAssets,
    ) -> Result<Self, ZoneViolationError> {
        for &marker in FORBIDDEN_VOLATILE_ZONE0_MARKERS {
            if system_instructions.contains(marker) {
                return Err(ZoneViolationError::VolatileMarkerInZone0 { marker });
            }
        }
        let memory_prefix = render_zone0_memory_prefix(assets);
        if memory_prefix.is_empty() {
            return Self::new(system_instructions, tools);
        }
        let trimmed_sys = system_instructions.trim();
        let combined = if trimmed_sys.is_empty() {
            memory_prefix
        } else {
            format!("{memory_prefix}\n\n{trimmed_sys}")
        };
        Self::new(&combined, tools)
    }

    /// Creates a default synthetic [`Zone0StaticPrefix`] guaranteed to have zero volatile markers.
    #[must_use]
    pub fn default_mock() -> Self {
        let buf = "<zone0_system>\nYou are ferrisLM.\n<tools>\n</tools>\n</zone0_system>";
        let tokens = tokenize_aligned_16(buf);
        let mut rolling = FNV1A_64_OFFSET;
        for chunk in tokens.as_chunks::<ZONE0_RADIX_BLOCK_TOKENS>().0 {
            let mut arr = [0_u32; ZONE0_RADIX_BLOCK_TOKENS];
            arr.copy_from_slice(chunk);
            rolling = hash_token_block(rolling, &arr);
        }
        Self {
            rendered_text: Arc::from(buf),
            tokens,
            terminal_hash: rolling,
        }
    }

    /// Returns the rendered Zone 0 static system + tools string (`L138.A.1`).
    #[must_use]
    pub fn rendered_text(&self) -> &str {
        &self.rendered_text
    }

    /// Returns the pre-tokenized 16-token aligned Zone 0 token slice.
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Returns the number of 16-token blocks in Zone 0.
    #[must_use]
    pub fn num_blocks(&self) -> usize {
        self.tokens.len() >> 4
    }

    /// Returns the cumulative rolling hash at the end of Zone 0.
    #[must_use]
    pub const fn terminal_hash(&self) -> u64 {
        self.terminal_hash
    }
}

/// Immutable tool result recorded inside a Zone 1 turn slot (`L72.F.4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FrozenToolResult {
    /// Immediate inline synchronous tool output.
    InlineCompleted {
        /// Tool wire name.
        tool_name: String,
        /// Inline output payload.
        output: Arc<str>,
    },
    /// Permanently frozen placeholder for an asynchronous background handle (`task_*`, `sub_*`, `tmr_*`).
    /// Never mutated when the handle completes in a later turn.
    PendingAsync {
        /// Spawned handle (`task_<hex>`, `sub_<hex>`, `tmr_<hex>`).
        handle: AsyncHandle,
        /// Tool wire name (`shell`, `spawn_subagent`, `schedule`, ...).
        tool_name: String,
    },
}

/// A single immutable turn slot in Zone 1 (`L72.F.4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrozenTurnSlot {
    /// Zero-based turn index.
    pub turn_index: usize,
    /// User or wakeup prompt text committed at the start of this turn.
    pub user_or_wakeup_text: Arc<str>,
    /// Assistant response text emitted in this turn.
    pub assistant_text: Arc<str>,
    /// Permanently frozen tool results emitted during this turn.
    pub tool_results: Arc<[FrozenToolResult]>,
    /// Pre-tokenized 16-token aligned token slice for this turn slot (tokenized once on commit).
    tokens: Arc<[u32]>,
}

impl FrozenTurnSlot {
    /// Creates and pre-tokenizes a [`FrozenTurnSlot`] once.
    #[must_use]
    pub fn new(
        turn_index: usize,
        user_or_wakeup_text: impl Into<Arc<str>>,
        assistant_text: impl Into<Arc<str>>,
        tool_results: Vec<FrozenToolResult>,
    ) -> Self {
        let user_arc: Arc<str> = user_or_wakeup_text.into();
        let asst_arc: Arc<str> = assistant_text.into();
        let user_neutralized = crate::hardening::neutralize_chatml_delimiters(&user_arc);
        let safe_user = crate::prompts::sanitize_prompt_interpolation(&user_neutralized);
        let asst_neutralized = crate::hardening::neutralize_chatml_delimiters(&asst_arc);
        let safe_asst = crate::prompts::sanitize_prompt_interpolation(&asst_neutralized);
        let mut rendered = String::with_capacity(user_arc.len() + asst_arc.len() + 128);
        rendered.push_str("<turn index=\"");
        rendered.push_str(&turn_index.to_string());
        rendered.push_str("\">\n<user>");
        rendered.push_str(&safe_user);
        rendered.push_str("</user>\n<assistant>");
        rendered.push_str(&safe_asst);
        rendered.push_str("</assistant>\n");
        for tr in &tool_results {
            match tr {
                FrozenToolResult::InlineCompleted { tool_name, output } => {
                    let safe_name = crate::hardening::escape_xml_attr(
                        &crate::prompts::sanitize_prompt_interpolation(
                            &crate::hardening::neutralize_chatml_delimiters(tool_name),
                        ),
                    );
                    let out_neutralized = crate::hardening::neutralize_chatml_delimiters(output);
                    let safe_out = crate::prompts::sanitize_prompt_interpolation(&out_neutralized);
                    rendered.push_str("<tool_result tool=\"");
                    rendered.push_str(&safe_name);
                    rendered.push_str("\">");
                    rendered.push_str(&safe_out);
                    rendered.push_str("</tool_result>\n");
                }
                FrozenToolResult::PendingAsync { handle, tool_name } => {
                    let safe_handle = crate::hardening::escape_xml_attr(
                        &crate::prompts::sanitize_prompt_interpolation(
                            &crate::hardening::neutralize_chatml_delimiters(handle.as_str()),
                        ),
                    );
                    let safe_name = crate::hardening::escape_xml_attr(
                        &crate::prompts::sanitize_prompt_interpolation(
                            &crate::hardening::neutralize_chatml_delimiters(tool_name),
                        ),
                    );
                    rendered.push_str("<tool_result status=\"pending_async\" handle=\"");
                    rendered.push_str(&safe_handle);
                    rendered.push_str("\" tool=\"");
                    rendered.push_str(&safe_name);
                    rendered.push_str("\"/>\n");
                }
            }
        }
        rendered.push_str("</turn>");
        let tokens = tokenize_aligned_16(&rendered);
        Self {
            turn_index,
            user_or_wakeup_text: user_arc,
            assistant_text: asst_arc,
            tool_results: Arc::from(tool_results),
            tokens,
        }
    }

    /// Returns the pre-tokenized 16-token aligned token IDs for this turn.
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Returns the number of 16-token blocks in this turn slot.
    #[must_use]
    pub fn num_blocks(&self) -> usize {
        self.tokens.len() >> 4
    }
}

/// Deterministically sortable wakeup envelope for Zone 2 (`(InboxPriorityTier, UnixTimestampMs, DurableMsgId)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WakeupEnvelope {
    /// Priority tier (`P0CriticalInterrupt` < `P1UserFollowUp` < `P2AsyncCompletion` < `P3ScheduledTimer`).
    pub priority: InboxPriorityTier,
    /// Delivery timestamp (unix ms).
    pub timestamp_ms: UnixTimestampMs,
    /// Monotonic durable message ID (`msg_00000001`).
    pub msg_id: DurableMsgId,
    /// Delivered inbox payload.
    pub message: AgentInboxMessage,
}

fn sanitize_wakeup_body(raw: &str) -> String {
    let neutralized = crate::hardening::neutralize_chatml_delimiters(raw);
    crate::prompts::sanitize_prompt_interpolation(&neutralized).into_owned()
}

fn sanitize_wakeup_attr(raw: &str) -> String {
    let neutralized = crate::hardening::neutralize_chatml_delimiters(raw);
    let interp = crate::prompts::sanitize_prompt_interpolation(&neutralized);
    crate::hardening::escape_xml_attr(&interp)
}

fn quarantine_or_sanitize_wakeup(
    raw: &str,
    force_quarantine: bool,
    tag_spec: &'static str,
) -> String {
    if force_quarantine || crate::hardening::has_injection_delimiters(raw) {
        let neutralized = crate::hardening::neutralize_chatml_delimiters(raw);
        let interp_clean = crate::prompts::sanitize_prompt_interpolation(&neutralized);
        md_tmpl::quarantine_str(interp_clean.as_ref(), Some(tag_spec)).unwrap_or_else(|err| {
            tracing::warn!(error = %err, "Failed to quarantine wakeup event payload");
            crate::hardening::quarantine_untrusted_tool_output(interp_clean.as_ref())
        })
    } else {
        sanitize_wakeup_body(raw)
    }
}

fn format_subagent_reported_event(
    safe_msg_id: &str,
    subagent_run_id: &str,
    role: &str,
    status: crate::subagent::SubagentOutcomeStatus,
    summary: &str,
    report: &crate::subagent::SubagentCompletedEvent,
) -> String {
    let status_str = match status {
        crate::subagent::SubagentOutcomeStatus::Completed => "completed",
        crate::subagent::SubagentOutcomeStatus::Failed => "failed",
        crate::subagent::SubagentOutcomeStatus::CancelledByUser => "cancelled_by_user",
    };
    let force_quarantine = report.final_taint >= crate::taint::TurnTaint::ExternalMcp;
    let safe_handle = sanitize_wakeup_attr(subagent_run_id);
    let safe_role = sanitize_wakeup_attr(role);
    let safe_summary = quarantine_or_sanitize_wakeup(
        summary,
        force_quarantine,
        "untrusted_tool_output,summary,event,inbox_batch",
    );
    let mut out = format!(
        "<event id=\"{safe_msg_id}\" kind=\"subagent_reported\" handle=\"{safe_handle}\" role=\"{safe_role}\" status=\"{status_str}\">\n<summary>{safe_summary}</summary>"
    );
    if !report.artifacts.is_empty() {
        out.push_str("\n<artifacts>");
        for art in &report.artifacts {
            out.push_str("\n  <artifact>");
            out.push_str(&quarantine_or_sanitize_wakeup(
                art,
                force_quarantine,
                "untrusted_tool_output,artifact,artifacts,summary,event,inbox_batch",
            ));
            out.push_str("</artifact>");
        }
        out.push_str("\n</artifacts>");
    }
    if !report.key_findings.is_empty() {
        out.push_str("\n<findings>");
        for f in &report.key_findings {
            out.push_str("\n  <finding>");
            out.push_str(&quarantine_or_sanitize_wakeup(
                f,
                force_quarantine,
                "untrusted_tool_output,finding,findings,summary,event,inbox_batch",
            ));
            out.push_str("</finding>");
        }
        out.push_str("\n</findings>");
    }
    if !report.modified_files.is_empty() {
        out.push_str("\n<modified_files>");
        for m in &report.modified_files {
            out.push_str("\n  <file>");
            out.push_str(&quarantine_or_sanitize_wakeup(
                m,
                false,
                "untrusted_tool_output,file,modified_files,summary,event,inbox_batch",
            ));
            out.push_str("</file>");
        }
        out.push_str("\n</modified_files>");
    }
    out.push_str("\n</event>");
    out
}

impl WakeupEnvelope {
    /// Formats a single compact XML `<event>` line for `<inbox_batch>`.
    #[must_use]
    pub fn to_compact_xml_line(&self) -> String {
        let safe_msg_id = sanitize_wakeup_attr(&self.msg_id);
        match &self.message {
            AgentInboxMessage::AsyncToolCompleted {
                task_id,
                tool_name,
                is_error,
                output_text,
                ..
            } => {
                let is_untrusted_tool = crate::names::is_untrusted_async_tool_name(tool_name);
                let safe_output = quarantine_or_sanitize_wakeup(
                    output_text,
                    is_untrusted_tool,
                    "untrusted_tool_output,event,async_tool_completed,inbox_batch",
                );
                let safe_task_id = sanitize_wakeup_attr(task_id.as_str());
                let safe_tool_name = sanitize_wakeup_attr(tool_name);
                format!(
                    "<event id=\"{safe_msg_id}\" kind=\"task_completed\" handle=\"{safe_task_id}\" tool=\"{safe_tool_name}\" error=\"{is_error}\">{safe_output}</event>"
                )
            }
            AgentInboxMessage::SubagentReported {
                subagent_run_id,
                role,
                status,
                summary,
                report,
            } => format_subagent_reported_event(
                &safe_msg_id,
                subagent_run_id,
                role,
                *status,
                summary,
                report,
            ),
            AgentInboxMessage::TimerFired {
                timer_id,
                prompt,
                overdue_by_ms,
                ..
            } => {
                let safe_timer_id = sanitize_wakeup_attr(timer_id.as_str());
                let safe_prompt = quarantine_or_sanitize_wakeup(
                    prompt,
                    false,
                    "untrusted_tool_output,event,inbox_batch",
                );
                format!(
                    "<event id=\"{safe_msg_id}\" kind=\"timer_fired\" handle=\"{safe_timer_id}\" overdue_ms=\"{overdue_by_ms}\">{safe_prompt}</event>"
                )
            }
            AgentInboxMessage::UserFollowUpMessage {
                message_id,
                content,
            } => {
                let safe_mid = sanitize_wakeup_attr(message_id);
                let safe_content = quarantine_or_sanitize_wakeup(
                    content,
                    false,
                    "untrusted_tool_output,event,inbox_batch",
                );
                format!(
                    "<event id=\"{safe_msg_id}\" kind=\"user_follow_up\" message_id=\"{safe_mid}\">{safe_content}</event>"
                )
            }
            AgentInboxMessage::PeerAgentMessage {
                sender_id,
                sender_model_id,
                mode,
                interrupt,
                content,
            } => {
                let safe_sender = sanitize_wakeup_attr(sender_id);
                let safe_model = sanitize_wakeup_attr(sender_model_id);
                let safe_content = quarantine_or_sanitize_wakeup(
                    content,
                    false,
                    "untrusted_tool_output,event,inbox_batch",
                );
                format!(
                    "<event id=\"{safe_msg_id}\" kind=\"peer_agent_message\" sender=\"{safe_sender}\" model=\"{safe_model}\" mode=\"{}\" interrupt=\"{interrupt}\">{safe_content}</event>",
                    mode.as_str()
                )
            }
            AgentInboxMessage::SupervisorCheckInDue {
                owner_run_id,
                check_in_at_ms,
                digest,
            } => {
                let safe_owner = sanitize_wakeup_attr(owner_run_id);
                let digest_json = match serde_json::to_string(digest) {
                    Ok(s) => s,
                    Err(err) => {
                        tracing::warn!(?err, "failed to serialize supervisor check-in digest");
                        String::new()
                    }
                };
                let safe_digest = sanitize_wakeup_body(&digest_json);
                format!(
                    "<event id=\"{safe_msg_id}\" kind=\"supervisor_check_in\" owner=\"{safe_owner}\" at_ms=\"{check_in_at_ms}\">{safe_digest}</event>"
                )
            }
            AgentInboxMessage::AsyncToolMilestone {
                task_id,
                tool_name,
                bytes_emitted,
                preview,
            } => {
                let safe_task_id = sanitize_wakeup_attr(task_id.as_str());
                let safe_tool_name = sanitize_wakeup_attr(tool_name);
                let is_untrusted_tool = crate::names::is_untrusted_async_tool_name(tool_name);
                let safe_preview = quarantine_or_sanitize_wakeup(
                    preview,
                    is_untrusted_tool,
                    "untrusted_tool_output,event,inbox_batch",
                );
                format!(
                    "<event id=\"{safe_msg_id}\" kind=\"async_tool_milestone\" handle=\"{safe_task_id}\" tool=\"{safe_tool_name}\" bytes=\"{bytes_emitted}\">{safe_preview}</event>"
                )
            }
            AgentInboxMessage::SubagentHeartbeat {
                subagent_run_id,
                steps_completed,
                last_tool,
            } => {
                let safe_handle = sanitize_wakeup_attr(subagent_run_id.as_str());
                let safe_last_tool = sanitize_wakeup_attr(last_tool.as_deref().unwrap_or("none"));
                format!(
                    "<event id=\"{safe_msg_id}\" kind=\"subagent_heartbeat\" handle=\"{safe_handle}\" steps=\"{steps_completed}\" last_tool=\"{safe_last_tool}\"/>"
                )
            }
            AgentInboxMessage::EventSubscriptionTriggered {
                subscription_id,
                topic,
                triggered_at_ms,
                payload,
            } => {
                let safe_sub = sanitize_wakeup_attr(subscription_id.as_str());
                let safe_topic = sanitize_wakeup_attr(topic);
                let safe_payload = quarantine_or_sanitize_wakeup(
                    payload,
                    true,
                    "untrusted_tool_output,event,inbox_batch",
                );
                format!(
                    "<event id=\"{safe_msg_id}\" kind=\"event_subscription\" handle=\"{safe_sub}\" topic=\"{safe_topic}\" at_ms=\"{triggered_at_ms}\">{safe_payload}</event>"
                )
            }
            AgentInboxMessage::UserQuestionResolved {
                question_id,
                selected_options,
                write_in_text,
                skipped,
            } => {
                let safe_q = sanitize_wakeup_attr(question_id.as_str());
                let safe_options: Vec<String> = selected_options
                    .iter()
                    .map(|opt| sanitize_wakeup_body(opt))
                    .collect();
                let safe_write_in = write_in_text
                    .as_deref()
                    .map_or_else(String::new, sanitize_wakeup_body);
                format!(
                    "<event id=\"{safe_msg_id}\" kind=\"question_resolved\" handle=\"{safe_q}\" skipped=\"{skipped}\">{}</event>",
                    if safe_write_in.is_empty() {
                        safe_options.join(", ")
                    } else if safe_options.is_empty() {
                        safe_write_in
                    } else {
                        format!("{}; {safe_write_in}", safe_options.join(", "))
                    }
                )
            }
            AgentInboxMessage::IntentResultReceived {
                intent_id,
                resolved_handler,
                result_payload,
                cancelled,
            } => {
                let safe_int = sanitize_wakeup_attr(intent_id.as_str());
                let safe_handler = sanitize_wakeup_attr(resolved_handler);
                let safe_payload = quarantine_or_sanitize_wakeup(
                    result_payload,
                    true,
                    "untrusted_tool_output,event,inbox_batch",
                );
                format!(
                    "<event id=\"{safe_msg_id}\" kind=\"intent_result\" handle=\"{safe_int}\" handler=\"{safe_handler}\" cancelled=\"{cancelled}\">{safe_payload}</event>"
                )
            }
        }
    }
}

/// Complete 3-Zone Stratified Prompt Plan (`Zone 0` + `Zone 1` + `Zone 2`, `L72.F.4`).
#[derive(Debug, Clone)]
pub struct ThreeZonePromptPlan {
    zone0: Zone0StaticPrefix,
    zone1_turns: Vec<FrozenTurnSlot>,
    zone2_tail_buf: String,
    zone2_tokens: Arc<[u32]>,
}

impl ThreeZonePromptPlan {
    /// Creates a new [`ThreeZonePromptPlan`] anchored to `zone0`.
    #[must_use]
    pub fn new(zone0: Zone0StaticPrefix) -> Self {
        Self {
            zone0,
            zone1_turns: Vec::new(),
            zone2_tail_buf: String::with_capacity(MAX_TURN_INBOX_BATCH_BYTES),
            zone2_tokens: Arc::from([]),
        }
    }

    /// Returns a reference to [`Zone0StaticPrefix`].
    #[must_use]
    pub const fn zone0(&self) -> &Zone0StaticPrefix {
        &self.zone0
    }

    /// Returns the append-only slice of [`FrozenTurnSlot`]s in Zone 1.
    #[must_use]
    pub fn zone1_turns(&self) -> &[FrozenTurnSlot] {
        &self.zone1_turns
    }

    /// Appends a new turn to Zone 1 without mutating any prior turn slot (`L72.F.4`).
    pub fn append_zone1_turn(
        &mut self,
        user_or_wakeup_text: impl Into<Arc<str>>,
        assistant_text: impl Into<Arc<str>>,
        tool_results: Vec<FrozenToolResult>,
    ) -> usize {
        let idx = self.zone1_turns.len();
        self.zone1_turns.push(FrozenTurnSlot::new(
            idx,
            user_or_wakeup_text,
            assistant_text,
            tool_results,
        ));
        idx
    }

    /// Sorts `envelopes` deterministically by `(InboxPriorityTier, UnixTimestampMs, DurableMsgId)`
    /// and renders the Zone 2 `<inbox_batch>` + `<turn_context_delta>` tail (`L72.F.4`).
    pub fn set_zone2_wakeup_batch(
        &mut self,
        mut envelopes: Vec<WakeupEnvelope>,
        context_delta: Option<&str>,
    ) -> &str {
        envelopes.sort_by(|a, b| {
            a.priority
                .cmp(&b.priority)
                .then_with(|| a.timestamp_ms.as_u64().cmp(&b.timestamp_ms.as_u64()))
                .then_with(|| a.msg_id.cmp(&b.msg_id))
        });
        let formatted: Vec<String> = envelopes
            .iter()
            .map(WakeupEnvelope::to_compact_xml_line)
            .collect();
        let refs: Vec<&str> = formatted.iter().map(String::as_str).collect();
        render_inbox_batch_into(&mut self.zone2_tail_buf, &refs, context_delta);
        if self.zone2_tail_buf.is_empty() {
            self.zone2_tail_buf = render_inbox_wakeup_batch(&formatted, context_delta);
        }
        self.zone2_tokens = tokenize_aligned_16(&self.zone2_tail_buf);
        &self.zone2_tail_buf
    }

    /// Returns the rendered Zone 2 `<inbox_batch>` tail string.
    #[must_use]
    pub fn zone2_tail_text(&self) -> &str {
        &self.zone2_tail_buf
    }

    /// Computes the deterministic 64-bit rolling block-chain hash over Zone 0 and Zone 1 turns (`L72.F.4`, `L72.F.7`).
    #[must_use]
    pub fn zone0_and_zone1_block_hash(&self) -> u64 {
        let mut rolling = FNV1A_64_OFFSET;
        for chunk in self.zone0.tokens().as_chunks::<RADIX_KV_BLOCK_TOKENS>().0 {
            let mut arr = [0_u32; RADIX_KV_BLOCK_TOKENS];
            arr.copy_from_slice(chunk);
            rolling = hash_token_block(rolling, &arr);
        }
        for slot in &self.zone1_turns {
            for chunk in slot.tokens().as_chunks::<RADIX_KV_BLOCK_TOKENS>().0 {
                let mut arr = [0_u32; RADIX_KV_BLOCK_TOKENS];
                arr.copy_from_slice(chunk);
                rolling = hash_token_block(rolling, &arr);
            }
        }
        rolling
    }
}

/// Metrics returned by [`StratifiedRadixKvCache::evaluate_turn`] (`L72.F.4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPrefixEvaluationReport {
    /// Total 16-token blocks in Zone 0 + prior Zone 1 turns (`0..turns.len - 1`).
    pub historical_prefix_blocks: usize,
    /// Number of historical prefix blocks that hit [`StratifiedRadixKvCache`] without re-prefill.
    pub historical_prefix_hits: usize,
    /// Number of historical tokens that had to be re-tokenized (`0` required by `L72.F.4`).
    pub history_tokens_retokenized: usize,
    /// Number of historical tokens that had to be re-prefilled (`0` required by `L72.F.4`).
    pub history_tokens_reprefilled: usize,
    /// Number of newly appended Zone 1 + Zone 2 blocks prefilled in this turn.
    pub newly_prefilled_blocks: usize,
}

impl KvPrefixEvaluationReport {
    /// Returns `true` if `100%` of Zone 0 + prior Zone 1 blocks hit `RadixKvCache` (`0` re-prefilled history tokens).
    #[must_use]
    pub const fn is_full_prefix_hit(&self) -> bool {
        self.historical_prefix_blocks == self.historical_prefix_hits
            && self.history_tokens_retokenized == 0
            && self.history_tokens_reprefilled == 0
    }
}

/// Radix-tree 16-token block cache verifying Zone 0 + Zone 1 prefix stability across async wakeups (`L72.F.4`, `L78.A.2`).
pub type RadixKvCache = StratifiedRadixKvCache;

/// Radix-tree 16-token block cache verifying Zone 0 + Zone 1 prefix stability across async wakeups (`L72.F.4`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StratifiedRadixKvCache {
    resident_blocks: HashMap<u64, [u32; RADIX_KV_BLOCK_TOKENS]>,
    committed_turn_count: usize,
}

impl StratifiedRadixKvCache {
    /// Creates an empty [`StratifiedRadixKvCache`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty [`StratifiedRadixKvCache`] and pins `zone0`.
    #[must_use]
    pub fn new_with_pinned_zone0(zone0: &Zone0StaticPrefix) -> Self {
        let mut cache = Self::default();
        cache.pin_zone0(zone0);
        cache
    }

    /// Forks a `CoW` snapshot of this [`StratifiedRadixKvCache`] without mutating the parent cache (`L78.A.2`, `L78.A.3`).
    ///
    /// Returns an isolated snapshot sharing all currently resident 16-token blocks (`0` re-prefilled
    /// history tokens) so ephemeral `/btw` queries or `/side`/`/branch`/`/fork` sessions can evaluate
    /// against the warm prefix while leaving the parent cache untouched.
    #[must_use]
    pub fn fork_snapshot(&self) -> Self {
        self.clone()
    }

    /// Returns the total number of resident 16-token prefix blocks currently cached.
    #[must_use]
    pub fn resident_block_count(&self) -> usize {
        self.resident_blocks.len()
    }

    /// Returns the total number of resident tokens (`resident_block_count * RADIX_KV_BLOCK_TOKENS`).
    #[must_use]
    pub fn resident_token_count(&self) -> usize {
        self.resident_blocks
            .len()
            .saturating_mul(RADIX_KV_BLOCK_TOKENS)
    }

    /// Pins a slice of 16-token aligned history tokens into the cache and returns `(reused_tokens, newly_prefilled_tokens)`.
    pub fn pin_or_reuse_tokens(&mut self, tokens: &[u32]) -> (usize, usize) {
        let mut rolling = FNV1A_64_OFFSET;
        let mut reused_tokens = 0_usize;
        let mut newly_prefilled_tokens = 0_usize;
        for chunk in tokens.as_chunks::<RADIX_KV_BLOCK_TOKENS>().0 {
            let mut arr = [0_u32; RADIX_KV_BLOCK_TOKENS];
            arr.copy_from_slice(chunk);
            rolling = hash_token_block(rolling, &arr);
            if self.resident_blocks.get(&rolling) == Some(&arr) {
                reused_tokens = reused_tokens.saturating_add(RADIX_KV_BLOCK_TOKENS);
            } else {
                newly_prefilled_tokens =
                    newly_prefilled_tokens.saturating_add(RADIX_KV_BLOCK_TOKENS);
                self.resident_blocks.insert(rolling, arr);
            }
        }
        (reused_tokens, newly_prefilled_tokens)
    }

    /// Pins all 16-token blocks of `zone0` into the cache.
    pub fn pin_zone0(&mut self, zone0: &Zone0StaticPrefix) {
        let mut rolling = FNV1A_64_OFFSET;
        for chunk in zone0.tokens().as_chunks::<RADIX_KV_BLOCK_TOKENS>().0 {
            let mut arr = [0_u32; RADIX_KV_BLOCK_TOKENS];
            arr.copy_from_slice(chunk);
            rolling = hash_token_block(rolling, &arr);
            self.resident_blocks.insert(rolling, arr);
        }
    }

    /// Evaluates `plan` against the resident 16-token radix block chain, asserting whether all
    /// Zone 0 + previously committed Zone 1 turns hit the cache (`0` re-prefilled history tokens)
    /// and inserting any newly appended Zone 1 turn blocks (`L72.F.4`).
    pub fn evaluate_turn(&mut self, plan: &ThreeZonePromptPlan) -> KvPrefixEvaluationReport {
        let mut rolling = FNV1A_64_OFFSET;
        let mut historical_prefix_blocks = 0_usize;
        let mut historical_prefix_hits = 0_usize;
        let mut history_tokens_reprefilled = 0_usize;
        let mut newly_prefilled_blocks = 0_usize;

        for chunk in plan.zone0().tokens().as_chunks::<RADIX_KV_BLOCK_TOKENS>().0 {
            let mut arr = [0_u32; RADIX_KV_BLOCK_TOKENS];
            arr.copy_from_slice(chunk);
            rolling = hash_token_block(rolling, &arr);
            historical_prefix_blocks = historical_prefix_blocks.saturating_add(1);
            if self.resident_blocks.get(&rolling) == Some(&arr) {
                historical_prefix_hits = historical_prefix_hits.saturating_add(1);
            } else {
                history_tokens_reprefilled =
                    history_tokens_reprefilled.saturating_add(RADIX_KV_BLOCK_TOKENS);
                self.resident_blocks.insert(rolling, arr);
            }
        }

        for (turn_idx, slot) in plan.zone1_turns().iter().enumerate() {
            let is_prior_committed_turn = turn_idx < self.committed_turn_count;
            for chunk in slot.tokens().as_chunks::<RADIX_KV_BLOCK_TOKENS>().0 {
                let mut arr = [0_u32; RADIX_KV_BLOCK_TOKENS];
                arr.copy_from_slice(chunk);
                rolling = hash_token_block(rolling, &arr);
                if is_prior_committed_turn {
                    historical_prefix_blocks = historical_prefix_blocks.saturating_add(1);
                    if self.resident_blocks.get(&rolling) == Some(&arr) {
                        historical_prefix_hits = historical_prefix_hits.saturating_add(1);
                    } else {
                        history_tokens_reprefilled =
                            history_tokens_reprefilled.saturating_add(RADIX_KV_BLOCK_TOKENS);
                        self.resident_blocks.insert(rolling, arr);
                    }
                } else {
                    self.resident_blocks.insert(rolling, arr);
                    newly_prefilled_blocks = newly_prefilled_blocks.saturating_add(1);
                }
            }
        }

        self.committed_turn_count = plan.zone1_turns().len();
        let zone2_blocks = plan.zone2_tokens.len() >> 4;
        newly_prefilled_blocks = newly_prefilled_blocks.saturating_add(zone2_blocks);

        KvPrefixEvaluationReport {
            historical_prefix_blocks,
            historical_prefix_hits,
            history_tokens_retokenized: 0,
            history_tokens_reprefilled,
            newly_prefilled_blocks,
        }
    }
}
