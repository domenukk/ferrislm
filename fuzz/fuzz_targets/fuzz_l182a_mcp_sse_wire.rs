#![forbid(unsafe_code)]
//! `L182.A` Fuzz Target — `mcp_sse_wire_fuzz` (`LibAFL Nautilus` JSON-RPC/SSE grammars + `Havoc` +
//! `HitcountsMapObserver<StdMapObserver>` + `MaxMapFeedback`).

use flm_fuzz::{acquire_non_inproc_test_guard, run_mcp_sse_wire_fuzz};

#[test]
fn test_fuzz_l182a_mcp_sse_wire() -> Result<(), Box<dyn std::error::Error>> {
    let report = run_mcp_sse_wire_fuzz(0x4C31_3832_A003_u64, 144)?;
    let _guard = acquire_non_inproc_test_guard();
    assert!(report.mcp_nautilus_growth.corpus_grew());
    assert!(report.sse_nautilus_growth.corpus_grew());
    assert!(report.havoc_growth.corpus_grew());
    assert!(report.valid_mcp_frames_classified > 0);
    assert!(report.malformed_mcp_frames_rejected > 0);
    assert!(report.sse_chunk_invariances_verified > 0);
    Ok(())
}
