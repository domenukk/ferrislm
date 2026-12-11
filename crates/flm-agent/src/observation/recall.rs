#![forbid(unsafe_code)]
//! UTF-8 safe paging and regular-expression search over a recalled observation.
//!
//! Every window is cut at character boundaries, so an arbitrary caller-supplied offset can never
//! split a code point or panic, and every returned payload is passed through the same
//! [`crate::hardening::truncate_tool_result`] policy the original observation was subject to —
//! a huge `length` cannot blow the context back up.

use serde::{Deserialize, Serialize};

use crate::{
    hardening::truncate_tool_result,
    names::{
        OBSERVATION_MAX_PATTERN_BYTES, OBSERVATION_MAX_PATTERN_MATCHES,
        OBSERVATION_MAX_WINDOW_BYTES, OBSERVATION_PATTERN_WINDOW_BYTES,
    },
    observation::{ObservationError, StoredObservation},
};

/// One regular-expression match window inside a stored observation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservationMatch {
    /// Byte offset of the window start within the full observation.
    pub offset: usize,
    /// Matched text window, cut at UTF-8 character boundaries.
    pub text: String,
}

/// A paged window of a stored observation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecalledWindow {
    /// Byte offset the returned text starts at, snapped down to a character boundary.
    pub offset: usize,
    /// Byte length of the returned text.
    pub length: usize,
    /// Byte length of the full observation.
    pub total_bytes: usize,
    /// `true` when bytes remain outside the returned window.
    pub truncated: bool,
    /// The returned text.
    pub text: String,
}

/// The matches of a regular-expression recall.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecalledSearch {
    /// Pattern that was searched for.
    pub pattern: String,
    /// Byte length of the full observation.
    pub total_bytes: usize,
    /// Matching windows, in ascending offset order.
    pub matches: Vec<ObservationMatch>,
    /// `true` when further matches existed beyond [`OBSERVATION_MAX_PATTERN_MATCHES`].
    pub truncated_matches: bool,
}

/// Returns the character-boundary-aligned byte range of `text` starting at or before `offset` and
/// covering at most `length` bytes.
///
/// Both ends are snapped *down* to a boundary and clamped to the length of `text`, so no input
/// offset — including one past the end — can split a code point or index out of range.
fn char_boundary_range(text: &str, offset: usize, length: usize) -> (usize, usize) {
    let total = text.len();
    let mut start = offset.min(total);
    while start > 0 && !text.is_char_boundary(start) {
        start = start.saturating_sub(1);
    }
    let mut end = start.saturating_add(length).min(total);
    if end < start {
        end = start;
    }
    while end > start && !text.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    (start, end)
}

/// Extracts `length` bytes of `stored` beginning at `offset`.
///
/// The slice is itself subject to [`OBSERVATION_MAX_WINDOW_BYTES`], so recall cannot be used to
/// re-inflate the context with the very bytes truncation removed from it.
///
/// # Errors
///
/// Returns [`ObservationError::InvalidRequest`] if the boundary-aligned range cannot be sliced,
/// which would mean `stored.text` is not the UTF-8 string it is typed as.
pub fn window_observation(
    stored: &StoredObservation,
    offset: usize,
    length: usize,
) -> Result<RecalledWindow, ObservationError> {
    let total_bytes = stored.text.len();
    let (start, end) = char_boundary_range(&stored.text, offset, length);
    let slice = stored
        .text
        .get(start..end)
        .ok_or_else(|| ObservationError::InvalidRequest {
            reference: stored.reference.to_string(),
            reason: format!("byte range {start}..{end} is not a character boundary range"),
        })?;
    let (text, was_truncated, _truncated_bytes) =
        truncate_tool_result(slice, OBSERVATION_MAX_WINDOW_BYTES);
    Ok(RecalledWindow {
        offset: start,
        length: text.len(),
        total_bytes,
        truncated: was_truncated || end < total_bytes,
        text,
    })
}

/// Searches `stored` for `pattern`, returning up to [`OBSERVATION_MAX_PATTERN_MATCHES`] windows of
/// [`OBSERVATION_PATTERN_WINDOW_BYTES`] bytes each, with the byte offset of every window.
///
/// Searching exists so a model never has to bisect a 500 KB observation by hand.
///
/// # Errors
///
/// Returns [`ObservationError::InvalidRequest`] when the pattern is empty, longer than
/// [`OBSERVATION_MAX_PATTERN_BYTES`], or not a valid regular expression.
pub fn search_observation(
    stored: &StoredObservation,
    pattern: &str,
) -> Result<RecalledSearch, ObservationError> {
    if pattern.is_empty() {
        return Err(ObservationError::InvalidRequest {
            reference: stored.reference.to_string(),
            reason: "pattern must not be empty".to_owned(),
        });
    }
    if pattern.len() > OBSERVATION_MAX_PATTERN_BYTES {
        return Err(ObservationError::InvalidRequest {
            reference: stored.reference.to_string(),
            reason: format!("pattern exceeds {OBSERVATION_MAX_PATTERN_BYTES} bytes"),
        });
    }
    let regex = regex::Regex::new(pattern).map_err(|err| ObservationError::InvalidRequest {
        reference: stored.reference.to_string(),
        reason: format!("invalid regular expression: {err}"),
    })?;

    let mut matches = Vec::new();
    let mut truncated_matches = false;
    for found in regex.find_iter(&stored.text) {
        if matches.len() >= OBSERVATION_MAX_PATTERN_MATCHES {
            truncated_matches = true;
            break;
        }
        let line_start = stored
            .text
            .get(..found.start())
            .and_then(|prefix| prefix.rfind('\n').map(|pos| pos + 1))
            .unwrap_or_else(|| found.start().saturating_sub(64));
        let (start, end) =
            char_boundary_range(&stored.text, line_start, OBSERVATION_PATTERN_WINDOW_BYTES);
        let window =
            stored
                .text
                .get(start..end)
                .ok_or_else(|| ObservationError::InvalidRequest {
                    reference: stored.reference.to_string(),
                    reason: format!(
                        "match window {start}..{end} is not a character boundary range"
                    ),
                })?;
        matches.push(ObservationMatch {
            offset: start,
            text: window.to_owned(),
        });
    }

    Ok(RecalledSearch {
        pattern: pattern.to_owned(),
        total_bytes: stored.text.len(),
        matches,
        truncated_matches,
    })
}
