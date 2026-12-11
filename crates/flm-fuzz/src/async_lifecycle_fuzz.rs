#![forbid(unsafe_code)]
//! In-process coverage-guided `LibAFL` (`HitcountsMapObserver<StdMapObserver>` + `MaxMapFeedback`)
//! state-machine fuzzer for asynchronous agent lifecycles (`L72.F.7`, `L182.A`).

use flm_agent::{
    async_lifecycle_fuzzer::{
        AsyncLifecycleStateMachine, AsyncTransition, FuzzCampaignReport, MAX_ALLOWED_PARK_SLEEP_MS,
        run_fast_rands_async_lifecycle_fuzz_campaign,
    },
    inbox_compaction::MAX_TURN_INBOX_BATCH_BYTES,
};
use libafl::{executors::ExitKind, inputs::BytesInput};

use crate::{
    autarkie::AutarkieCursor,
    coverage::{
        CorpusGrowthReport, CoverageRecorder, acquire_non_inproc_test_guard,
        run_coverage_guided_bytes_campaign,
    },
};

const MAX_TRANSITIONS_PER_INPUT: usize = 24;
const TRANSITION_VARIANT_COUNT: usize = 9;
const WAIT_TIMEOUT_SPAN_MS: u64 = 1_800_000;
const WAIT_TIMEOUT_BASE_MS: u64 = 500;
const CLOCK_JUMP_SPAN_MS: u64 = 10_000;
const CLOCK_JUMP_BASE_MS: u64 = 250;
const DEFAULT_CAMPAIGN_STEPS: usize = 16;
const MIN_CAMPAIGN_EXECUTIONS: usize = 32;

fn decode_transition(cursor: &mut AutarkieCursor<'_>) -> (usize, AsyncTransition) {
    let arm = cursor.next_index(TRANSITION_VARIANT_COUNT);
    let selector = usize::from(cursor.next_u16());
    let raw_param = u64::from(cursor.next_u32());
    let transition = match arm {
        0 => AsyncTransition::SpawnTask,
        1 => AsyncTransition::SpawnSubagent,
        2 => AsyncTransition::ScheduleTimer,
        3 => AsyncTransition::WaitFor {
            requested_timeout_ms: (raw_param % WAIT_TIMEOUT_SPAN_MS) + WAIT_TIMEOUT_BASE_MS,
        },
        4 => AsyncTransition::Cancel { selector },
        5 => AsyncTransition::PanicWorker { selector },
        6 => AsyncTransition::ExpireLease { selector },
        7 => AsyncTransition::ClockJump {
            delta_ms: (raw_param % CLOCK_JUMP_SPAN_MS) + CLOCK_JUMP_BASE_MS,
        },
        _ => AsyncTransition::ColdRestart,
    };
    (arm, transition)
}

/// Runs the coverage-guided in-process `LibAFL` async-lifecycle state-machine fuzzer and returns
/// both the invariant report and [`CorpusGrowthReport`] (`L182.A`).
///
/// # Errors
/// Returns an error if the `LibAFL` executor fails to initialize or run.
///
/// # Panics
/// Panics if any asynchronous lifecycle state-machine or coverage invariant is violated.
pub fn run_libafl_async_lifecycle_fuzzer_with_growth(
    seed: u64,
    num_sequences: usize,
) -> Result<(FuzzCampaignReport, CorpusGrowthReport), Box<dyn std::error::Error>> {
    let campaign_report = run_fast_rands_async_lifecycle_fuzz_campaign(
        seed,
        num_sequences.max(1),
        DEFAULT_CAMPAIGN_STEPS,
    );
    {
        let _assert_guard = acquire_non_inproc_test_guard();
        assert_eq!(campaign_report.lost_terminal_messages, 0);
        assert_eq!(campaign_report.zero_handle_park_violations, 0);
        assert!(campaign_report.max_observed_sleep_ms <= MAX_ALLOWED_PARK_SLEEP_MS);
        assert!(campaign_report.max_observed_wakeup_batch_bytes <= MAX_TURN_INBOX_BATCH_BYTES);
        assert_eq!(campaign_report.kv_prefix_hash_violations, 0);
    }

    let target_execs = num_sequences.max(MIN_CAMPAIGN_EXECUTIONS);
    let growth = run_coverage_guided_bytes_campaign(
        seed,
        vec![BytesInput::new(vec![0_u8; 8])],
        target_execs,
        |input: &BytesInput, cov: &CoverageRecorder| {
            let raw = input.as_ref();
            let step_count = (raw.len() % MAX_TRANSITIONS_PER_INPUT).max(1);
            cov.record_value_bucket(
                1,
                match u64::try_from(step_count).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 1,
                },
            );
            let mut cursor = AutarkieCursor::new(raw);
            let mut sm = AsyncLifecycleStateMachine::new();
            let mut prev_state_loc = 0usize;
            for _ in 0..step_count {
                let (arm, transition) = decode_transition(&mut cursor);
                let cur_state_loc = arm.wrapping_add(1);
                cov.record_edge(prev_state_loc, cur_state_loc);
                prev_state_loc = cur_state_loc;
                cov.record_branch(2, arm);
                let (sleep_ms, batch_bytes, kv_ok) = sm.apply_transition(transition);
                cov.record_value_bucket(3, sleep_ms);
                cov.record_value_bucket(
                    4,
                    match u64::try_from(batch_bytes).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    },
                );
                assert!(sleep_ms <= MAX_ALLOWED_PARK_SLEEP_MS);
                assert!(batch_bytes <= MAX_TURN_INBOX_BATCH_BYTES);
                assert!(kv_ok);
            }
            let (final_bytes, final_kv_ok) = sm.drain_all_remaining();
            cov.record_value_bucket(
                5,
                match u64::try_from(final_bytes).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                },
            );
            assert!(final_bytes <= MAX_TURN_INBOX_BATCH_BYTES);
            assert!(final_kv_ok);
            ExitKind::Ok
        },
    )?;

    let _assert_guard = acquire_non_inproc_test_guard();
    assert!(
        growth.nonzero_map_edges > 0,
        "async_lifecycle_fuzz must record non-zero coverage map edges"
    );
    assert!(
        growth.corpus_grew(),
        "async_lifecycle_fuzz must grow corpus under MaxMapFeedback: {growth:?}"
    );
    Ok((campaign_report, growth))
}

/// Runs the in-process coverage-guided `LibAFL` state-machine fuzz harness (`L72.F.7`, `L182.A`).
///
/// # Errors
/// Returns an error if the `LibAFL` executor fails to initialize or run.
///
/// # Panics
/// Panics if any asynchronous lifecycle state-machine or coverage invariant is violated.
pub fn run_libafl_async_lifecycle_fuzzer(
    seed: u64,
    num_sequences: usize,
) -> Result<FuzzCampaignReport, Box<dyn std::error::Error>> {
    run_libafl_async_lifecycle_fuzzer_with_growth(seed, num_sequences).map(|(report, _)| report)
}
