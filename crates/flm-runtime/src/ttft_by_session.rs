//! Per-session store of [`crate::types::TtftBreakdown`]s (`L153.F.1`).
//!
//! The runtime records each request's time-to-first-token breakdown under the session the
//! request ran in, and the turn that issued it takes it from there. Keying by session keeps
//! concurrent turns (subagents, parallel conversations) from reading each other's breakdown.

/// Sessions whose latest [`crate::types::TtftBreakdown`] is kept until the turn that produced it
/// takes it; the oldest entry is dropped beyond this many.
const MAX_SESSIONS_WITH_PENDING_TTFT_BREAKDOWN: usize = 64;

/// Latest [`crate::types::TtftBreakdown`] per session, oldest first.
static TTFT_BREAKDOWNS_BY_SESSION: std::sync::Mutex<
    std::collections::VecDeque<(String, crate::types::TtftBreakdown)>,
> = std::sync::Mutex::new(std::collections::VecDeque::new());

/// Record the [`crate::types::TtftBreakdown`] of the latest request in `session_id` (`L153.F.1`).
///
/// Keyed by session so concurrent turns (subagents, parallel conversations) never read each
/// other's breakdown.
pub fn record_ttft_breakdown_for_session(session_id: &str, breakdown: crate::types::TtftBreakdown) {
    let mut store = TTFT_BREAKDOWNS_BY_SESSION
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    store.retain(|(id, _)| id != session_id);
    if store.len() >= MAX_SESSIONS_WITH_PENDING_TTFT_BREAKDOWN {
        drop(store.pop_front());
    }
    store.push_back((session_id.to_owned(), breakdown));
}

/// Take the [`crate::types::TtftBreakdown`] recorded for `session_id`, if any (`L153.F.1`).
#[must_use]
pub fn take_ttft_breakdown_for_session(session_id: &str) -> Option<crate::types::TtftBreakdown> {
    let mut store = TTFT_BREAKDOWNS_BY_SESSION
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let index = store.iter().position(|(id, _)| id == session_id)?;
    store.remove(index).map(|(_, breakdown)| breakdown)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::{
        MAX_SESSIONS_WITH_PENDING_TTFT_BREAKDOWN, record_ttft_breakdown_for_session,
        take_ttft_breakdown_for_session,
    };
    use crate::types::{ReuseOutcome, TtftBreakdown};

    fn breakdown(prompt_tokens: u32) -> TtftBreakdown {
        TtftBreakdown {
            mount: Duration::ZERO,
            warm_up_wait: Duration::ZERO,
            prepare: Duration::from_millis(1),
            prefix_lookup: Duration::ZERO,
            restore: Duration::ZERO,
            prefill: Duration::from_millis(u64::from(prompt_tokens)),
            first_sample: Duration::ZERO,
            prompt_tokens,
            reused_tokens: 0,
            reuse_outcome: ReuseOutcome::Cold,
            pipeline_compiles: 0,
            host_syncs: 0,
            prefill_chunks: 1,
        }
    }

    #[test]
    fn concurrent_sessions_each_take_their_own_breakdown() {
        record_ttft_breakdown_for_session("ttft-test-a", breakdown(11));
        record_ttft_breakdown_for_session("ttft-test-b", breakdown(22));

        assert_eq!(
            take_ttft_breakdown_for_session("ttft-test-b").map(|b| b.prompt_tokens),
            Some(22)
        );
        assert_eq!(
            take_ttft_breakdown_for_session("ttft-test-a").map(|b| b.prompt_tokens),
            Some(11)
        );
        assert!(
            take_ttft_breakdown_for_session("ttft-test-a").is_none(),
            "taking a breakdown removes it"
        );
    }

    #[test]
    fn a_newer_request_replaces_the_session_breakdown() {
        record_ttft_breakdown_for_session("ttft-test-replace", breakdown(1));
        record_ttft_breakdown_for_session("ttft-test-replace", breakdown(2));
        assert_eq!(
            take_ttft_breakdown_for_session("ttft-test-replace").map(|b| b.prompt_tokens),
            Some(2)
        );
        assert!(take_ttft_breakdown_for_session("ttft-test-replace").is_none());
    }

    #[test]
    fn untaken_breakdowns_are_bounded() {
        for index in 0..=MAX_SESSIONS_WITH_PENDING_TTFT_BREAKDOWN {
            record_ttft_breakdown_for_session(&format!("ttft-test-bound-{index}"), breakdown(3));
        }
        assert!(
            take_ttft_breakdown_for_session("ttft-test-bound-0").is_none(),
            "the oldest untaken breakdown is dropped"
        );
        let newest = format!("ttft-test-bound-{MAX_SESSIONS_WITH_PENDING_TTFT_BREAKDOWN}");
        assert!(take_ttft_breakdown_for_session(&newest).is_some());
    }
}
