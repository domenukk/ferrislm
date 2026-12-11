#![forbid(unsafe_code)]
//! `L110.O.2` Harness 2 — `fuzz_l110_grammar_thinking_rollback` (`LibAFL Nautilus` CFG + `#[derive(Autarkie)]`).

use flm_fuzz::acquire_non_inproc_test_guard;
pub use flm_fuzz::l110_grammar_thinking_rollback::{
    DraftRollbackAction, build_thinking_json_nautilus_context,
    run_fuzz_l110_grammar_thinking_rollback,
};

#[test]
fn test_fuzz_l110_grammar_thinking_rollback_1000_iterations()
-> Result<(), Box<dyn std::error::Error>> {
    let executed = run_fuzz_l110_grammar_thinking_rollback(0x4C31_3130_0002_u64, 1_000)?;
    let _guard = acquire_non_inproc_test_guard();
    assert!(
        executed >= 1_000,
        "Expected >= 1,000 LibAFL Nautilus iterations, got {executed}"
    );
    Ok(())
}
