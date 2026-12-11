#![forbid(unsafe_code)]
//! `L182.A` Fuzz Target — `tool_call_stream_grammar_fuzz` (`LibAFL Nautilus` + `#[derive(Autarkie)]`
//! + `HitcountsMapObserver<StdMapObserver>` + `MaxMapFeedback`).

use flm_fuzz::{acquire_non_inproc_test_guard, run_tool_call_stream_grammar_fuzz};

#[test]
fn test_fuzz_l182a_tool_call_stream_grammar() -> Result<(), Box<dyn std::error::Error>> {
    let report = run_tool_call_stream_grammar_fuzz(0x4C31_3832_A004_u64, 160)?;
    let _guard = acquire_non_inproc_test_guard();
    assert!(report.nautilus_growth.corpus_grew());
    assert!(report.autarkie_growth.corpus_grew());
    assert_eq!(report.dialects_covered_mask, 0b0011_1111);
    assert!(report.streaming_equivalences_verified > 0);
    assert!(report.adversarial_streams_survived > 0);
    Ok(())
}
