// verification-level: V1
#![forbid(unsafe_code)]
//! Acceptance test for `TODO L72.F.7`: Deterministic `fast_rands` (`RomuDuoJrRand` /
//! `Xoshiro256StarStarRand`) State-Machine Fuzzing over `1,000` random transition sequences
//! asserting all 5 core asynchronous runtime invariants (`AGENTS.md` §25).
#![cfg(test)]

use flm_agent::{
    async_lifecycle_fuzzer::{
        MAX_ALLOWED_PARK_SLEEP_MS, run_fast_rands_async_lifecycle_fuzz_campaign,
    },
    inbox_compaction::MAX_TURN_INBOX_BATCH_BYTES,
};

#[test]
fn fuzz_async_lifecycle_1000_random_sequences_satisfy_all_five_core_invariants() {
    let report = run_fast_rands_async_lifecycle_fuzz_campaign(0xCAFE_BABE_1337_BEEF, 1_000, 18);

    assert_eq!(
        report.sequences_executed, 1_000,
        "must execute all 1,000 random transition sequences"
    );
    assert!(
        report.total_transitions >= 18_000,
        "expected at least 18,000 state-machine transitions, got {}",
        report.total_transitions
    );
    assert!(
        report.total_handles_spawned >= 1_000,
        "expected at least 1,000 spawned async handles across 1,000 sequences"
    );

    // Core Invariant 1: No lost terminal message
    assert_eq!(
        report.lost_terminal_messages, 0,
        "Invariant 1 violated: lost terminal messages detected ({report:?})"
    );
    assert_eq!(
        report.total_handles_spawned, report.total_terminal_messages_verified,
        "every settled handle must deliver its terminal message"
    );

    // Core Invariant 2: No parked session with 0 live handles
    assert_eq!(
        report.zero_handle_park_violations, 0,
        "Invariant 2 violated: session parked with 0 live handles ({report:?})"
    );

    // Core Invariant 3: Max sleep <= 15 minutes (900,000 ms)
    assert!(
        report.max_observed_sleep_ms <= MAX_ALLOWED_PARK_SLEEP_MS,
        "Invariant 3 violated: max_observed_sleep_ms {} > {} ms",
        report.max_observed_sleep_ms,
        MAX_ALLOWED_PARK_SLEEP_MS
    );

    // Core Invariant 4: Wakeup batch <= 8 KiB (8,192 bytes)
    assert!(
        report.max_observed_wakeup_batch_bytes <= MAX_TURN_INBOX_BATCH_BYTES,
        "Invariant 4 violated: max_observed_wakeup_batch_bytes {} > {} bytes",
        report.max_observed_wakeup_batch_bytes,
        MAX_TURN_INBOX_BATCH_BYTES
    );

    // Core Invariant 5: Zone 0 + Zone 1 KV prefix hash unchanged across async wakeups
    assert_eq!(
        report.kv_prefix_hash_violations, 0,
        "Invariant 5 violated: Zone 0 + Zone 1 RadixKvCache prefix hash mutated ({report:?})"
    );
}
