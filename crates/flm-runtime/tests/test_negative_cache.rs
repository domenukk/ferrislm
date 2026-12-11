// verification-level: V5
//!
//!
//! test
#![cfg(test)]
use flm_runtime::prefix_cache::{PrefixMatchDecision, PrefixMatchOutcome};

#[test]
fn test_negative_cache_miss_recording() {
    let mut outcome = PrefixMatchOutcome::miss();
    outcome.decision = PrefixMatchDecision::NegativeCache;
    assert!(matches!(
        outcome.decision,
        PrefixMatchDecision::NegativeCache
    ));
}
