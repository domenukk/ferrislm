//! Suffix-holdback stop-sequence matcher for streaming SSE chat completions (`CRITICAL-1`).
//!
//! Matches the holdback semantics in `api/anthropic/anthropic_tail.rs` so multi-token stop
//! sequences (including `GigaChat4`'s `<|message_sep|>\n\n` and user-provided `stop: [...]`)
//! are never leaked across SSE delta boundaries.

#![forbid(unsafe_code)]

/// Finds the earliest byte offset where any non-empty stop sequence appears in `text`.
#[must_use]
pub(super) fn find_earliest_stop_match<'a>(
    text: &str,
    stop_seqs: &'a [String],
) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for seq in stop_seqs {
        if seq.is_empty() {
            continue;
        }
        if let Some(pos) = text.find(seq.as_str())
            && best.is_none_or(|(best_pos, _)| pos < best_pos)
        {
            best = Some((pos, seq.as_str()));
        }
    }
    best
}

/// Computes the maximum suffix byte length of `text` that is a strict prefix of any stop sequence.
#[must_use]
pub(super) fn compute_stop_suffix_holdback_bytes(text: &str, stop_seqs: &[String]) -> usize {
    let mut holdback = 0usize;
    for seq in stop_seqs {
        if seq.is_empty() {
            continue;
        }
        for (idx, ch) in seq.char_indices() {
            let prefix_len = idx.saturating_add(ch.len_utf8());
            if prefix_len >= seq.len() {
                continue;
            }
            if let Some(prefix) = seq.get(..prefix_len)
                && text.ends_with(prefix)
            {
                holdback = holdback.max(prefix.len());
            }
        }
    }
    holdback.min(text.len())
}

/// Stateful suffix-holdback buffer truncating output immediately before any configured stop sequence.
#[derive(Debug, Clone)]
pub(super) struct StopSequenceHoldback {
    stop_sequences: Vec<String>,
    pending: String,
    matched_stop: Option<String>,
}

impl StopSequenceHoldback {
    /// Creates a new holdback buffer filtering out empty stop sequences.
    #[must_use]
    pub(super) fn new(stop_sequences: &[String]) -> Self {
        let filtered: Vec<String> = stop_sequences
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect();
        Self {
            stop_sequences: filtered,
            pending: String::new(),
            matched_stop: None,
        }
    }

    /// Feeds decoded text and returns `(safe_prefix_to_emit, matched_stop_sequence)`.
    pub(super) fn push(&mut self, decoded: &str) -> (String, bool) {
        if self.stop_sequences.is_empty() {
            return (decoded.to_owned(), false);
        }
        self.pending.push_str(decoded);
        if let Some((pos, stop_match)) =
            find_earliest_stop_match(&self.pending, &self.stop_sequences)
        {
            let prefix = self.pending.get(..pos).unwrap_or("").to_owned();
            self.matched_stop = Some(stop_match.to_owned());
            self.pending.clear();
            return (prefix, true);
        }
        let holdback_len = compute_stop_suffix_holdback_bytes(&self.pending, &self.stop_sequences);
        let flush_end = self.pending.len().saturating_sub(holdback_len);
        if flush_end > 0 && self.pending.is_char_boundary(flush_end) {
            let safe_chunk: String = self.pending.drain(..flush_end).collect();
            (safe_chunk, false)
        } else {
            (String::new(), false)
        }
    }

    /// Flushes any remaining held suffix at end-of-stream (truncating if a stop sequence matched).
    pub(super) fn finish(&mut self) -> (String, bool) {
        if self.pending.is_empty() {
            return (String::new(), false);
        }
        if let Some((pos, stop_match)) =
            find_earliest_stop_match(&self.pending, &self.stop_sequences)
        {
            let prefix = self.pending.get(..pos).unwrap_or("").to_owned();
            self.matched_stop = Some(stop_match.to_owned());
            self.pending.clear();
            return (prefix, true);
        }
        (std::mem::take(&mut self.pending), false)
    }

    /// Returns the stop sequence that terminated streaming, if any.
    #[cfg(test)]
    #[must_use]
    pub(super) fn matched_stop(&self) -> Option<&str> {
        self.matched_stop.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::StopSequenceHoldback;

    #[test]
    fn holds_back_split_gigachat4_message_sep_without_leaking() {
        let mut holdback =
            StopSequenceHoldback::new(&["<|message_sep|>\n\n".to_owned(), "STOP".to_owned()]);
        let chunks = ["The answer is 4", "<|message_", "sep|>", "\n", "\nExtra"];
        let mut emitted = String::new();
        let mut hit = false;
        for chunk in chunks {
            let (safe, matched) = holdback.push(chunk);
            emitted.push_str(&safe);
            if matched {
                hit = true;
                break;
            }
        }
        assert!(hit, "split <|message_sep|>\\n\\n must trigger stop");
        assert_eq!(holdback.matched_stop(), Some("<|message_sep|>\n\n"));
        assert_eq!(emitted, "The answer is 4");
        assert!(!emitted.contains("<|message_sep|>"));
    }

    #[test]
    fn flushes_false_alarm_partial_prefix_on_mismatch_and_finish() {
        let mut holdback = StopSequenceHoldback::new(&["<|message_sep|>\n\n".to_owned()]);
        let (safe1, hit1) = holdback.push("hello <|mes");
        assert!(!hit1);
        assert_eq!(safe1, "hello ");

        let (safe2, hit2) = holdback.push("sage>");
        assert!(!hit2);
        assert_eq!(safe2, "<|message>");

        let (safe3, hit3) = holdback.push(" <|m");
        assert!(!hit3);
        assert_eq!(safe3, " ");

        let (tail, hit_end) = holdback.finish();
        assert!(!hit_end);
        assert_eq!(tail, "<|m");
        assert_eq!(holdback.matched_stop(), None);
    }

    #[test]
    fn truncates_at_earliest_of_multiple_stop_sequences() {
        let mut holdback = StopSequenceHoldback::new(&["END".to_owned(), "\nUser:".to_owned()]);
        let (safe, hit) = holdback.push("ok\nUser: hi END");
        assert!(hit);
        assert_eq!(safe, "ok");
        assert_eq!(holdback.matched_stop(), Some("\nUser:"));
    }
}
