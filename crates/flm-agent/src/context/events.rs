#![forbid(unsafe_code)]
//! Context compaction diagnostic and lifecycle events.

use serde::{Deserialize, Serialize};

use crate::types::MessageId;

/// Event emitted when context planning compacts conversation history to fit token budget limits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextCompactedEvent {
    /// Estimated token count before compaction.
    pub before_tokens: u32,
    /// Estimated token count after compaction.
    pub after_tokens: u32,
    /// Number of full conversation turns evicted from the active sliding window.
    pub evicted_turns: u32,
    /// Total number of individual messages removed from active window.
    pub removed_messages: u32,
    /// Number of active bookmarks preserved in `<preserved_bookmarks>`.
    #[serde(default)]
    pub preserved_bookmarks_count: u32,
    /// Number of initial/important user prompts preserved in `<preserved_user_prompts>`.
    #[serde(default)]
    pub preserved_user_prompts_count: u32,
    /// Concise preview snippet of the generated rolling summary.
    #[serde(default)]
    pub summary_preview: String,
    /// Whether a rolling summary message was generated or updated.
    pub summary_generated: bool,
    /// Identifier of the summary message node, if present.
    pub summary_message_id: Option<MessageId>,
}

impl ContextCompactedEvent {
    /// Formats a terminal-friendly ANSI compaction banner.
    #[must_use]
    pub fn format_cli_banner(&self) -> String {
        let saved = self.before_tokens.saturating_sub(self.after_tokens);
        let pct_str = if self.before_tokens > 0 {
            let ratio = (f64::from(saved) * 100.0) / f64::from(self.before_tokens);
            format!("{ratio:.0}")
        } else {
            "0".to_owned()
        };
        let preview = if self.summary_preview.is_empty() {
            "Reasoning traces and tool outputs compacted.".to_owned()
        } else {
            self.summary_preview.clone()
        };
        format!(
            "\n\x1b[33;1m╭─ ⚡ CONTEXT COMPACTED ──────────────────────────────────────────╮\x1b[0m\n\
             \x1b[33m│\x1b[0m Tokens: \x1b[1m{} → {}\x1b[0m (-\x1b[32m{pct_str}%\x1b[0m) · Evicted: \x1b[1m{} turns\x1b[0m ({} msgs)\n\
             \x1b[33m│\x1b[0m Preserved: \x1b[36m{} bookmarks\x1b[0m · \x1b[36m{} key user prompts\x1b[0m\n\
             \x1b[33m│\x1b[0m Summary: {}\n\
             \x1b[33;1m╰────────────────────────────────────────────────────────────────╯\x1b[0m",
            self.before_tokens,
            self.after_tokens,
            self.evicted_turns,
            self.removed_messages,
            self.preserved_bookmarks_count,
            self.preserved_user_prompts_count,
            preview
        )
    }

    /// Extracts clean summary text, bookmarks count, and user prompts count from raw summary content (`L78.C.1`).
    #[must_use]
    pub fn parse_summary_content(content: &str) -> (String, u32, u32) {
        let trimmed = content.trim();
        let inner = if let Some(stripped) = trimmed.strip_prefix(crate::names::SUMMARY_NODE_HEADER)
        {
            stripped
                .strip_suffix(crate::names::SUMMARY_NODE_FOOTER)
                .unwrap_or(stripped)
                .trim()
        } else {
            trimmed
        };

        // Count bookmarks in <preserved_bookmarks> block
        let bookmarks_count = if let (Some(b_start), Some(b_end)) = (
            inner.find("<preserved_bookmarks>"),
            inner.find("</preserved_bookmarks>"),
        ) && let Some(block) = inner.get(b_start..b_end)
        {
            u32::try_from(block.matches("<bookmark ").count()).unwrap_or_else(|err| {
                tracing::debug!(error = %err, "bookmark count overflowed u32");
                u32::MAX
            })
        } else {
            0
        };

        // Count prompts in <preserved_user_prompts> block
        let prompts_count = if let (Some(p_start), Some(p_end)) = (
            inner.find("<preserved_user_prompts>"),
            inner.find("</preserved_user_prompts>"),
        ) && let Some(block) = inner.get(p_start..p_end)
        {
            u32::try_from(block.matches("<prompt").count()).unwrap_or_else(|err| {
                tracing::debug!(error = %err, "prompt count overflowed u32");
                u32::MAX
            })
        } else {
            0
        };

        // Strip the XML blocks to produce a clean, human-readable summary preview
        let cut =
            super::summary_xml::find_earliest_summary_section_cut(inner).unwrap_or(inner.len());
        let clean_summary = inner.get(..cut).unwrap_or(inner).trim().to_owned();
        (clean_summary, bookmarks_count, prompts_count)
    }

    /// Attempts to parse compaction metadata from a summary message string in Rust (`L78.C.1`).
    #[must_use]
    pub fn try_parse_from_content(content: &str) -> Option<Self> {
        let trimmed = content.trim();
        let is_compaction = trimmed.contains(crate::names::COMPACTION_TITLE)
            || trimmed.contains("<preserved_bookmarks>")
            || trimmed.contains("<preserved_user_prompts>")
            || trimmed.starts_with("[Context Compacted]")
            || trimmed.contains("[Previous conversation summary")
            || trimmed.starts_with(crate::names::SUMMARY_MESSAGE_PREFIX);

        if !is_compaction {
            return None;
        }

        let (summary_preview, preserved_bookmarks_count, preserved_user_prompts_count) =
            Self::parse_summary_content(trimmed);

        // Parse token transition if present (e.g. "Tokens: 1000 → 400" or "1000 -> 400")
        let mut before_tokens = 0u32;
        let mut after_tokens = 0u32;
        if let Some(arrow_pos) = trimmed.find('→').or_else(|| trimmed.find("->")) {
            let left_slice = &trimmed[..arrow_pos];
            let right_slice = if trimmed[arrow_pos..].starts_with("->") {
                &trimmed[arrow_pos + 2..]
            } else {
                &trimmed[arrow_pos + '→'.len_utf8()..]
            };
            if let Some(w) = left_slice.split_whitespace().last() {
                let digits: String = w.chars().filter(char::is_ascii_digit).collect();
                before_tokens = digits.parse().unwrap_or_else(|err| {
                    tracing::trace!(error = %err, "failed to parse before_tokens in summary");
                    0
                });
            }
            if let Some(w) = right_slice.split_whitespace().next() {
                let digits: String = w.chars().filter(char::is_ascii_digit).collect();
                after_tokens = digits.parse().unwrap_or_else(|err| {
                    tracing::trace!(error = %err, "failed to parse after_tokens in summary");
                    0
                });
            }
        }

        Some(Self {
            before_tokens,
            after_tokens,
            evicted_turns: 0,
            removed_messages: 0,
            preserved_bookmarks_count,
            preserved_user_prompts_count,
            summary_preview,
            summary_generated: true,
            summary_message_id: None,
        })
    }
}
