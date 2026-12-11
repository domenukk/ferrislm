#![forbid(unsafe_code)]
//! `L110.O.2` Harness 1 — `fuzz_l110_quant_simd_and_flash_attn` (`LibAFL` + `#[derive(Autarkie)]`).

pub use flm_fuzz::l110_quant_simd_and_flash_attn::{
    FuzzKvPrecision, FuzzQuantFormat, QuantSimdFuzzCase, run_fuzz_l110_quant_simd_and_flash_attn,
    verify_quant_simd_fuzz_case,
};
use flm_fuzz::{
    acquire_non_inproc_test_guard,
    autarkie::{Autarkie, AutarkieCursor, SanitizerCoverage},
};

/// Execute a single structured quant SIMD & `FlashAttention` differential check decoded from `data`.
pub fn fuzz_target_quant_simd_and_flash_attn(data: &[u8]) -> usize {
    let _guard = acquire_non_inproc_test_guard();
    let mut cursor = AutarkieCursor::new(data);
    let case = QuantSimdFuzzCase::autarkie_generate(&mut cursor);
    let mut cov = SanitizerCoverage::new();
    verify_quant_simd_fuzz_case(&case, &mut cov);
    cov.covered_edges()
}

#[test]
fn test_fuzz_l110_quant_simd_and_flash_attn_1000_iterations()
-> Result<(), Box<dyn std::error::Error>> {
    for seed_case in QuantSimdFuzzCase::exhaustive_variant_seeds() {
        let mut tape = Vec::new();
        seed_case.encode_tape(&mut tape);
        assert!(fuzz_target_quant_simd_and_flash_attn(&tape) > 0);
    }
    let executed = run_fuzz_l110_quant_simd_and_flash_attn(0x4C31_3130_0001_u64, 1_000)?;
    let _guard = acquire_non_inproc_test_guard();
    assert!(
        executed >= 1_000,
        "Expected >= 1,000 LibAFL + Autarkie iterations, got {executed}"
    );
    Ok(())
}
