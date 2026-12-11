#![forbid(unsafe_code)]
//! `L182.A` Fuzz Target — `flm_box_containment_fuzz` (`LibAFL Nautilus` + `#[derive(Autarkie)]`
//! + `HitcountsMapObserver<StdMapObserver>` + `MaxMapFeedback`).

use flm_fuzz::{acquire_non_inproc_test_guard, run_flm_box_containment_fuzz};

#[test]
fn test_fuzz_l182a_flm_box_containment() -> Result<(), Box<dyn std::error::Error>> {
    let report = run_flm_box_containment_fuzz(0x4C31_3832_A001_u64, 128)?;
    let _guard = acquire_non_inproc_test_guard();
    assert!(report.nautilus_growth.nonzero_map_edges > 0);
    assert!(report.nautilus_growth.corpus_grew());
    assert!(report.autarkie_growth.nonzero_map_edges > 0);
    assert!(report.autarkie_growth.corpus_grew());
    assert!(report.escape_probes_blocked > 0);
    Ok(())
}
