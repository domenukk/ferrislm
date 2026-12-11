// verification-level: V1
//! Integration test for `L143.B.2` + `L182.A`: `parser_stream_fuzz_with_growth` coverage-guided partition harness.
#![cfg(test)]
#![forbid(unsafe_code)]

use flm_fuzz::{
    DEFAULT_PARSER_STREAM_SEED, acquire_non_inproc_test_guard, parser_stream_fuzz_with_growth,
};

#[test]
fn test_parser_stream_fuzz_harness_execution() {
    let (report, growth) = parser_stream_fuzz_with_growth(64, DEFAULT_PARSER_STREAM_SEED);
    {
        let _guard = acquire_non_inproc_test_guard();
        assert_eq!(report.iterations, 64);
        assert!(
            report.total_partitions_tested >= 64,
            "Expected at least 64 partitions tested, got {}",
            report.total_partitions_tested
        );
        assert!(
            report.dialects_tested >= 5,
            "Expected at least 5 dialects exercised, got {}",
            report.dialects_tested
        );
        assert!(
            report.invariants_verified >= 128,
            "Expected at least 128 invariant checks passed, got {}",
            report.invariants_verified
        );
        assert!(growth.nonzero_map_edges > 0);
        assert!(growth.corpus_grew());
    }

    let (seeded_report, seeded_growth) = parser_stream_fuzz_with_growth(16, 0xABCD_1234_EF56_7890);
    let _guard = acquire_non_inproc_test_guard();
    assert_eq!(seeded_report.iterations, 16);
    assert!(seeded_report.total_partitions_tested >= 16);
    assert!(seeded_growth.nonzero_map_edges > 0);
    assert!(seeded_growth.corpus_grew());
}
