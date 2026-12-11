//! Single-source-of-truth streaming stop-sequence holdback filter (`Track L209.B`, `P0-3`, `P2-7`).
//!
//! Buffers only the bounded suffix matching a prefix of any active stop sequence so:
//! - multi-token stop sequences (e.g. `"<|"` + `"im_end|>"`) never leak partial markers,
//! - text preceding a stop sequence in the same token (e.g. `"Hello<|im_end|>"`) is never dropped,
//! - non-matching trailing partial prefixes are flushed cleanly at normal EOF, and
//! - memory stays bounded by `max_stop_len + current_chunk_len` rather than growing with full output.

#![forbid(unsafe_code)]

/// Outcome returned by [`StopHoldbackFilter::push`] and [`StopHoldbackFilter::finish`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum StopPushOutcome {
    /// Safe UTF-8 text ready to emit downstream (`emit` may be empty while holding back a prefix).
    Continue { emit: String },
    /// A stop sequence matched: emit `prefix` (if non-empty) and terminate generation immediately.
    Stopped {
        prefix: String,
        matched_stop: String,
    },
}

/// Bounded streaming stop-sequence detector with split-token suffix holdback.
#[derive(Debug, Clone)]
pub(crate) struct StopHoldbackFilter {
    stop_seqs: Vec<String>,
    pending: String,
    stopped: bool,
}

impl StopHoldbackFilter {
    /// Create a filter matching any non-empty stop sequence in `stop_seqs`.
    #[must_use]
    pub(crate) fn new(stop_seqs: Vec<String>) -> Self {
        let filtered: Vec<String> = stop_seqs.into_iter().filter(|s| !s.is_empty()).collect();
        Self {
            stop_seqs: filtered,
            pending: String::new(),
            stopped: false,
        }
    }

    /// Create a filter watching a single optional turn-close marker.
    #[must_use]
    pub(crate) fn for_single_marker(marker: Option<String>) -> Self {
        match marker.filter(|m| !m.is_empty()) {
            Some(m) => Self::new(vec![m]),
            None => Self::new(Vec::new()),
        }
    }

    /// Return `true` once a stop sequence has matched.
    #[must_use]
    pub(crate) const fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Feed a newly decoded UTF-8 text chunk and return safe text to emit or a stop match.
    pub(crate) fn push(&mut self, chunk: &str) -> StopPushOutcome {
        if self.stopped {
            return StopPushOutcome::Continue {
                emit: String::new(),
            };
        }
        if self.stop_seqs.is_empty() {
            return StopPushOutcome::Continue {
                emit: chunk.to_owned(),
            };
        }
        if chunk.is_empty() {
            return StopPushOutcome::Continue {
                emit: String::new(),
            };
        }
        self.pending.push_str(chunk);
        if let Some((pos, stop_match)) = find_earliest_stop_match(&self.pending, &self.stop_seqs) {
            let prefix = self.pending.get(..pos).unwrap_or("").to_owned();
            let matched_stop = stop_match.to_owned();
            self.pending.clear();
            self.stopped = true;
            return StopPushOutcome::Stopped {
                prefix,
                matched_stop,
            };
        }
        let holdback_len = compute_stop_suffix_holdback_bytes(&self.pending, &self.stop_seqs);
        let flush_end = self.pending.len().saturating_sub(holdback_len);
        if flush_end > 0 && self.pending.is_char_boundary(flush_end) {
            let emit: String = self.pending.drain(..flush_end).collect();
            return StopPushOutcome::Continue { emit };
        }
        StopPushOutcome::Continue {
            emit: String::new(),
        }
    }

    /// Flush any non-matching buffered suffix at normal stream EOF (or emit a final match).
    pub(crate) fn finish(&mut self) -> StopPushOutcome {
        if self.stopped || self.pending.is_empty() {
            return StopPushOutcome::Continue {
                emit: String::new(),
            };
        }
        if let Some((pos, stop_match)) = find_earliest_stop_match(&self.pending, &self.stop_seqs) {
            let prefix = self.pending.get(..pos).unwrap_or("").to_owned();
            let matched_stop = stop_match.to_owned();
            self.pending.clear();
            self.stopped = true;
            return StopPushOutcome::Stopped {
                prefix,
                matched_stop,
            };
        }
        let emit = std::mem::take(&mut self.pending);
        StopPushOutcome::Continue { emit }
    }
}

/// Find the earliest matching stop sequence `(byte_offset, matched_seq)` inside `text`.
#[must_use]
pub(crate) fn find_earliest_stop_match<'a>(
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

/// Compute the longest trailing byte suffix of `text` that is a proper prefix of any stop sequence.
#[must_use]
pub(crate) fn compute_stop_suffix_holdback_bytes(text: &str, stop_seqs: &[String]) -> usize {
    let mut holdback = 0usize;
    for seq in stop_seqs {
        if seq.is_empty() {
            continue;
        }
        for (idx, ch) in seq.char_indices() {
            let prefix_len = idx + ch.len_utf8();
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
