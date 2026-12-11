//! Streaming markup filter for human-readable headless CLI output.
//!
//! Strips raw tool-call blocks (`<tool_call>...</tool_call>`, `<|tool_call>...<tool_call|>`)
//! and separates or suppresses model thinking blocks (`<|channel>thought...<channel|>`,
//! `<|thought>...<thought|>`, `<think>...</think>`) with strict chunk-boundary invariance.

const XML_TOOL_CALL_OPEN: &str = "<tool_call>";
const XML_TOOL_CALL_CLOSE: &str = "</tool_call>";
const GEMMA_TOOL_CALL_OPEN: &str = "<|tool_call>";
const GEMMA_TOOL_CALL_CLOSE: &str = "<tool_call|>";
const GEMMA_ALT_TOOL_CALL_CLOSE: &str = "<|/tool_call|>";

const GEMMA_CHANNEL_THOUGHT_OPEN: &str = "<|channel>thought";
const GEMMA_CHANNEL_THOUGHT_CLOSE: &str = "<channel|>";
const GEMMA_LEGACY_THOUGHT_OPEN: &str = "<|thought>";
const GEMMA_LEGACY_THOUGHT_OPEN_NL: &str = "<|thought\n";
const GEMMA_LEGACY_THOUGHT_CLOSE: &str = "<thought|>";
const XML_THINK_OPEN: &str = "<think>";
const XML_THINK_CLOSE: &str = "</think>";

/// Classification of a delimited markup block in streamed assistant output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MarkupBlockKind {
    ToolCall,
    Thinking,
}

struct MarkupTagSpec {
    open: &'static str,
    closes: &'static [&'static str],
    kind: MarkupBlockKind,
}

#[derive(Debug, Clone, Copy)]
struct ActiveBlock {
    closes: &'static [&'static str],
    kind: MarkupBlockKind,
}

struct MatchedOpenTag {
    pos: usize,
    open_len: usize,
    closes: &'static [&'static str],
    kind: MarkupBlockKind,
}

const MARKUP_TAG_SPECS: &[MarkupTagSpec] = &[
    MarkupTagSpec {
        open: XML_TOOL_CALL_OPEN,
        closes: &[XML_TOOL_CALL_CLOSE],
        kind: MarkupBlockKind::ToolCall,
    },
    MarkupTagSpec {
        open: GEMMA_TOOL_CALL_OPEN,
        closes: &[GEMMA_TOOL_CALL_CLOSE, GEMMA_ALT_TOOL_CALL_CLOSE],
        kind: MarkupBlockKind::ToolCall,
    },
    MarkupTagSpec {
        open: GEMMA_CHANNEL_THOUGHT_OPEN,
        closes: &[GEMMA_CHANNEL_THOUGHT_CLOSE],
        kind: MarkupBlockKind::Thinking,
    },
    MarkupTagSpec {
        open: GEMMA_LEGACY_THOUGHT_OPEN,
        closes: &[GEMMA_LEGACY_THOUGHT_CLOSE],
        kind: MarkupBlockKind::Thinking,
    },
    MarkupTagSpec {
        open: GEMMA_LEGACY_THOUGHT_OPEN_NL,
        closes: &[GEMMA_LEGACY_THOUGHT_CLOSE],
        kind: MarkupBlockKind::Thinking,
    },
    MarkupTagSpec {
        open: XML_THINK_OPEN,
        closes: &[XML_THINK_CLOSE],
        kind: MarkupBlockKind::Thinking,
    },
];

/// Typed visible output segment emitted by [`ToolCallMarkupFilter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MarkupSegment {
    /// Normal assistant response prose.
    Prose(String),
    /// Reasoning text extracted from a thinking block when thinking output is enabled.
    Thinking(String),
}

/// Streaming filter that strips tool-call markup and separates/suppresses thinking-channel tags
/// across arbitrary UTF-8 chunk boundaries.
#[derive(Debug, Default)]
pub(crate) struct ToolCallMarkupFilter {
    pending: String,
    active_block: Option<ActiveBlock>,
    skip_leading_newlines: bool,
    suppress_thinking: bool,
}

impl ToolCallMarkupFilter {
    /// Creates a filter that suppresses tool-call markup and suppresses thinking blocks when
    /// `suppress_thinking` is `true` (e.g. `--no-thinking`).
    #[must_use]
    pub(crate) const fn new(suppress_thinking: bool) -> Self {
        Self {
            pending: String::new(),
            active_block: None,
            skip_leading_newlines: false,
            suppress_thinking,
        }
    }

    /// Feeds `chunk` and returns ordered visible prose and (when unsuppressed) thinking segments.
    pub(crate) fn push_segments(&mut self, chunk: &str) -> Vec<MarkupSegment> {
        self.pending.push_str(chunk);
        let mut out = Vec::new();
        loop {
            if let Some(active) = self.active_block {
                let suppress = active.kind == MarkupBlockKind::ToolCall || self.suppress_thinking;
                if !suppress && self.skip_leading_newlines {
                    let trimmed_len =
                        self.pending.len() - self.pending.trim_start_matches(['\r', '\n']).len();
                    if trimmed_len > 0 {
                        self.pending.drain(..trimmed_len);
                    }
                    if self.pending.is_empty() {
                        break;
                    }
                    self.skip_leading_newlines = false;
                }

                let mut earliest_close: Option<(usize, usize)> = None;
                for tag in active.closes {
                    if let Some(pos) = self.pending.find(tag) {
                        let end = pos + tag.len();
                        earliest_close = Some(match earliest_close {
                            Some((prev_pos, prev_end)) if prev_pos <= pos => (prev_pos, prev_end),
                            _ => (pos, end),
                        });
                    }
                }
                if let Some((close_pos, close_end)) = earliest_close {
                    if !suppress
                        && close_pos > 0
                        && let Some(slice) = self.pending.get(..close_pos)
                    {
                        Self::append_segment(&mut out, MarkupSegment::Thinking(slice.to_owned()));
                    }
                    self.pending.drain(..close_end);
                    self.active_block = None;
                    self.skip_leading_newlines = true;
                } else if suppress {
                    let max_close_len = active
                        .closes
                        .iter()
                        .fold(0_usize, |acc, t| acc.max(t.len()));
                    if self.pending.len() > max_close_len {
                        let mut keep_from = self.pending.len().saturating_sub(max_close_len);
                        while !self.pending.is_char_boundary(keep_from) {
                            keep_from = keep_from.saturating_sub(1);
                        }
                        self.pending.drain(..keep_from);
                    }
                    break;
                } else {
                    let safe_len = Self::prefix_safe_for_tags(&self.pending, active.closes);
                    if safe_len > 0
                        && let Some(slice) = self.pending.get(..safe_len)
                    {
                        Self::append_segment(&mut out, MarkupSegment::Thinking(slice.to_owned()));
                        self.pending.drain(..safe_len);
                    }
                    break;
                }
            } else {
                if self.skip_leading_newlines {
                    let trimmed_len =
                        self.pending.len() - self.pending.trim_start_matches(['\r', '\n']).len();
                    if trimmed_len > 0 {
                        self.pending.drain(..trimmed_len);
                    }
                    if self.pending.is_empty() {
                        break;
                    }
                    self.skip_leading_newlines = false;
                }
                let mut earliest: Option<MatchedOpenTag> = None;
                for spec in MARKUP_TAG_SPECS {
                    if let Some(pos) = self.pending.find(spec.open) {
                        let cand = MatchedOpenTag {
                            pos,
                            open_len: spec.open.len(),
                            closes: spec.closes,
                            kind: spec.kind,
                        };
                        earliest = Some(match earliest {
                            Some(prev)
                                if prev.pos < cand.pos
                                    || (prev.pos == cand.pos && prev.open_len >= cand.open_len) =>
                            {
                                prev
                            }
                            _ => cand,
                        });
                    }
                }
                if let Some(matched) = earliest {
                    if matched.pos > 0
                        && let Some(slice) = self.pending.get(..matched.pos)
                    {
                        Self::append_segment(&mut out, MarkupSegment::Prose(slice.to_owned()));
                    }
                    self.pending.drain(..matched.pos + matched.open_len);
                    self.active_block = Some(ActiveBlock {
                        closes: matched.closes,
                        kind: matched.kind,
                    });
                    self.skip_leading_newlines = matched.kind == MarkupBlockKind::Thinking;
                } else {
                    let safe_len = Self::prefix_safe_for_open_tags(&self.pending);
                    if safe_len > 0
                        && let Some(slice) = self.pending.get(..safe_len)
                    {
                        Self::append_segment(&mut out, MarkupSegment::Prose(slice.to_owned()));
                        self.pending.drain(..safe_len);
                    }
                    break;
                }
            }
        }
        out
    }

    /// Flushes any buffered tail at end-of-turn or before a tool execution boundary.
    pub(crate) fn finish_segments(&mut self) -> Vec<MarkupSegment> {
        self.skip_leading_newlines = false;
        let mut out = Vec::new();
        if let Some(active) = self.active_block.take() {
            let suppress = active.kind == MarkupBlockKind::ToolCall || self.suppress_thinking;
            let tail = std::mem::take(&mut self.pending);
            if !suppress && !tail.is_empty() {
                out.push(MarkupSegment::Thinking(tail));
            }
            return out;
        }
        let tail = std::mem::take(&mut self.pending);
        if !tail.is_empty() {
            out.push(MarkupSegment::Prose(tail));
        }
        out
    }

    fn append_segment(out: &mut Vec<MarkupSegment>, seg: MarkupSegment) {
        match (out.last_mut(), seg) {
            (Some(MarkupSegment::Prose(prev)), MarkupSegment::Prose(next)) => prev.push_str(&next),
            (Some(MarkupSegment::Thinking(prev)), MarkupSegment::Thinking(next)) => {
                prev.push_str(&next);
            }
            (_, seg) => out.push(seg),
        }
    }

    fn prefix_safe_for_open_tags(buf: &str) -> usize {
        let Some(last_lt) = buf.rfind('<') else {
            return buf.len();
        };
        let Some(tail) = buf.get(last_lt..) else {
            return buf.len();
        };
        if MARKUP_TAG_SPECS
            .iter()
            .any(|spec| spec.open.starts_with(tail))
        {
            last_lt
        } else {
            buf.len()
        }
    }

    fn prefix_safe_for_tags(buf: &str, tags: &[&str]) -> usize {
        let Some(last_lt) = buf.rfind('<') else {
            return buf.len();
        };
        let Some(tail) = buf.get(last_lt..) else {
            return buf.len();
        };
        if tags.iter().any(|tag| tag.starts_with(tail)) {
            last_lt
        } else {
            buf.len()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect_prose(filter: &mut ToolCallMarkupFilter, chunks: &[&str]) -> (String, String) {
        let mut prose = String::new();
        let mut thinking = String::new();
        for chunk in chunks {
            for seg in filter.push_segments(chunk) {
                match seg {
                    MarkupSegment::Prose(s) => prose.push_str(&s),
                    MarkupSegment::Thinking(s) => thinking.push_str(&s),
                }
            }
        }
        for seg in filter.finish_segments() {
            match seg {
                MarkupSegment::Prose(s) => prose.push_str(&s),
                MarkupSegment::Thinking(s) => thinking.push_str(&s),
            }
        }
        (prose, thinking)
    }

    fn stream_single_chars(input: &str, suppress_thinking: bool) -> (String, String) {
        let mut filter = ToolCallMarkupFilter::new(suppress_thinking);
        let mut prose = String::new();
        let mut thinking = String::new();
        for ch in input.chars() {
            let mut buf = [0_u8; 4];
            for seg in filter.push_segments(ch.encode_utf8(&mut buf)) {
                match seg {
                    MarkupSegment::Prose(s) => prose.push_str(&s),
                    MarkupSegment::Thinking(s) => thinking.push_str(&s),
                }
            }
        }
        for seg in filter.finish_segments() {
            match seg {
                MarkupSegment::Prose(s) => prose.push_str(&s),
                MarkupSegment::Thinking(s) => thinking.push_str(&s),
            }
        }
        (prose, thinking)
    }

    #[test]
    fn strips_xml_and_gemma_tool_call_blocks_across_chunks() {
        let mut f = ToolCallMarkupFilter::new(true);
        let (prose, thinking) = collect_prose(
            &mut f,
            &[
                "Checking ",
                "a < b first.\n<tool_",
                "call>\n<function=read_file>\n<parameter=path>calc.py</parameter>\n</function>\n</tool_call>\n",
                "Done!<|tool_",
                "call>call:edit_file{}<tool_call|>\nFixed!",
            ],
        );
        assert_eq!(prose, "Checking a < b first.\nDone!Fixed!");
        assert!(thinking.is_empty());
    }

    #[test]
    fn preserves_all_prose_across_single_char_and_utf8_boundaries() {
        let input = "Intro 🦀 a < b <tool_cat> ok <tool_call>\n{\"x\":\"日本語\"}\n</tool_call>\nMid <|tool_x> <|tool_call>call:edit_file{p:\"🚀\"}<tool_call|>\nAlt <|tool_call>call:f{}<|/tool_call|>\nTail <";
        let expected = "Intro 🦀 a < b <tool_cat> ok Mid <|tool_x> Alt Tail <";

        let (prose, thinking) = stream_single_chars(input, true);
        assert_eq!(prose, expected);
        assert!(thinking.is_empty());

        let mut f2 = ToolCallMarkupFilter::new(true);
        let (prose2, _) = collect_prose(&mut f2, &["before <tool_call", "_extra> after"]);
        assert_eq!(prose2, "before <tool_call_extra> after");

        let mut f3 = ToolCallMarkupFilter::new(true);
        let (prose3, _) = collect_prose(&mut f3, &["Hello <tool_call><function=read_file>"]);
        assert_eq!(prose3, "Hello ");
    }

    #[test]
    fn suppresses_or_separates_gemma4_channel_thought_across_single_char_chunks() {
        let input = "<|channel>thought\nStep 1: check 🦀 calc.py\n<channel|>\n<|tool_call>call:read_file{path:<|\"|>calc.py<|\"|>}<tool_call|>\nFixed calc.py!";

        // With --no-thinking (`suppress_thinking = true`), neither raw tags nor thought leak.
        let (prose_off, think_off) = stream_single_chars(input, true);
        assert_eq!(prose_off, "Fixed calc.py!");
        assert!(think_off.is_empty());

        let mut single_off = ToolCallMarkupFilter::new(true);
        assert_eq!(
            collect_prose(&mut single_off, &[input]),
            (prose_off, think_off)
        );

        // With thinking enabled (`suppress_thinking = false`), tags are stripped cleanly and
        // thinking text is separated from prose identically for 1-char and whole-chunk streams.
        let (prose_on, think_on) = stream_single_chars(input, false);
        assert_eq!(prose_on, "Fixed calc.py!");
        assert_eq!(think_on, "Step 1: check 🦀 calc.py\n");

        let mut single_on = ToolCallMarkupFilter::new(false);
        assert_eq!(
            collect_prose(&mut single_on, &[input]),
            (prose_on, think_on)
        );

        // Near-match `<|channel>other` must pass through intact.
        let (prose_near, think_near) = stream_single_chars("Keep <|channel>other ok", true);
        assert_eq!(prose_near, "Keep <|channel>other ok");
        assert!(think_near.is_empty());

        // Legacy `<|thought>...<thought|>` and `<think>...</think>` blocks behave identically.
        let (p_legacy, t_legacy) = stream_single_chars(
            "<|thought>\nplan\n<thought|>\n<think>more</think>\nDone",
            false,
        );
        assert_eq!(p_legacy, "Done");
        assert_eq!(t_legacy, "plan\nmore");
    }
}
