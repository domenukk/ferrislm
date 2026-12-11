#![forbid(unsafe_code)]
//! `L182.A` Fuzz Target — `safetensors_gguf_header_fuzz` (`#[derive(Autarkie)]` + `Havoc` +
//! `HitcountsMapObserver<StdMapObserver>` + `MaxMapFeedback`).

use flm_fuzz::{
    acquire_non_inproc_test_guard,
    harnesses::safetensors_gguf_header_fuzz::MAX_MALFORMED_PARSE_RSS_DELTA_BYTES,
    run_safetensors_gguf_header_fuzz,
};

#[test]
fn test_fuzz_l182a_safetensors_gguf_header() -> Result<(), Box<dyn std::error::Error>> {
    let report = run_safetensors_gguf_header_fuzz(0x4C31_3832_A002_u64, 128)?;
    let _guard = acquire_non_inproc_test_guard();
    assert!(report.autarkie_growth.nonzero_map_edges > 0);
    assert!(report.autarkie_growth.corpus_grew());
    assert!(report.havoc_growth.nonzero_map_edges > 0);
    assert!(report.havoc_growth.corpus_grew());
    assert!(report.malformed_headers_rejected > 0);
    assert!(report.valid_headers_parsed > 0);
    assert!(report.max_observed_rss_delta_bytes < MAX_MALFORMED_PARSE_RSS_DELTA_BYTES);
    Ok(())
}
