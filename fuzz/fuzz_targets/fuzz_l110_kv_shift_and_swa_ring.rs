#![forbid(unsafe_code)]
//! `L110.O.2` Harness 3 — `fuzz_l110_kv_shift_and_swa_ring` (`LibAFL` + `#[derive(Autarkie)]`).

pub use flm_fuzz::l110_kv_shift_and_swa_ring::{
    KvCacheOp, run_fuzz_l110_kv_shift_and_swa_ring, verify_kv_cache_ops_differential,
};
use flm_fuzz::{
    acquire_non_inproc_test_guard,
    autarkie::{Autarkie, AutarkieCursor},
};

/// Execute a single structured KV-shift & Two-Horizon SWA differential check decoded from `data`.
pub fn fuzz_target_kv_shift_and_swa_ring(data: &[u8]) {
    let _guard = acquire_non_inproc_test_guard();
    let mut cursor = AutarkieCursor::new(data);
    let ops = Vec::<KvCacheOp>::autarkie_generate(&mut cursor);
    verify_kv_cache_ops_differential(&ops);
}

#[test]
fn test_fuzz_l110_kv_shift_and_swa_ring_1000_iterations() -> Result<(), Box<dyn std::error::Error>>
{
    for seed_ops in Vec::<KvCacheOp>::exhaustive_variant_seeds() {
        let mut tape = Vec::new();
        seed_ops.encode_tape(&mut tape);
        fuzz_target_kv_shift_and_swa_ring(&tape);
    }
    let executed = run_fuzz_l110_kv_shift_and_swa_ring(0x4C31_3130_0003_u64, 1_000)?;
    let _guard = acquire_non_inproc_test_guard();
    assert!(
        executed >= 1_000,
        "Expected >= 1,000 LibAFL + Autarkie iterations, got {executed}"
    );
    Ok(())
}
