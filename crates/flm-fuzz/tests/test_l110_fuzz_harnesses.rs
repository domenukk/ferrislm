// verification-level: V1
#![forbid(unsafe_code)]
//! Deterministic 1,000-iteration smoke campaigns for all 3 `L110.O.2` `LibAFL` (`Autarkie` + `Nautilus`) harnesses.
#![cfg(test)]

use flm_fuzz::{
    acquire_non_inproc_test_guard,
    l110_grammar_thinking_rollback::run_fuzz_l110_grammar_thinking_rollback_with_growth,
    l110_kv_shift_and_swa_ring::run_fuzz_l110_kv_shift_and_swa_ring_with_growth,
    l110_quant_simd_and_flash_attn::run_fuzz_l110_quant_simd_and_flash_attn_with_growth,
};

#[test]
fn test_l110_all_three_libafl_autarkie_nautilus_fuzz_harnesses()
-> Result<(), Box<dyn std::error::Error>> {
    let g1 = run_fuzz_l110_quant_simd_and_flash_attn_with_growth(0x4C31_3130_0001, 1_000)?;
    {
        let _guard = acquire_non_inproc_test_guard();
        assert!(g1.executions >= 1_000);
        assert!(g1.nonzero_map_edges > 0);
        assert!(g1.corpus_grew());
    }

    let (n2, nautilus_growth, autarkie_growth) =
        run_fuzz_l110_grammar_thinking_rollback_with_growth(0x4C31_3130_0002, 1_000)?;
    {
        let _guard = acquire_non_inproc_test_guard();
        assert!(n2 >= 1_000);
        assert!(nautilus_growth.nonzero_map_edges > 0 && nautilus_growth.corpus_grew());
        assert!(autarkie_growth.nonzero_map_edges > 0 && autarkie_growth.corpus_grew());
    }

    let g3 = run_fuzz_l110_kv_shift_and_swa_ring_with_growth(0x4C31_3130_0003, 1_000)?;
    let _guard = acquire_non_inproc_test_guard();
    assert!(g3.executions >= 1_000);
    assert!(g3.nonzero_map_edges > 0);
    assert!(g3.corpus_grew());
    Ok(())
}
