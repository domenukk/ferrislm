// verification-level: V1
#![forbid(unsafe_code)]
//! Integration test suite for the 7 `L137.H.1` + `L182.A` coverage-guided `libafl` + `Autarkie` +
//! `LibAFL Nautilus` fuzz harnesses.
#![cfg(test)]

use flm_fuzz::{
    acquire_non_inproc_test_guard, fim_prompt_fuzz, gguf_shard_fuzz, iswa_ring_fuzz,
    reasoning_budget_fuzz, rerank_dto_fuzz, run_all_l137_fuzz_harnesses, sampler_chain_fuzz,
    slots_action_fuzz, validate_gguf_shard_descriptor, validate_slot_filename_in_dir,
};

#[test]
fn test_sampler_chain_fuzz_harness() {
    let report = sampler_chain_fuzz(64);
    let _guard = acquire_non_inproc_test_guard();
    assert!(report.iterations >= 64);
    assert!(report.chain_permutations_tested >= 64);
    assert!(report.adversarial_logit_cases > 0);
    assert!(report.covered_edges > 0);
    assert!(report.growth.nonzero_map_edges > 0);
    assert!(report.growth.corpus_grew());
}

#[test]
fn test_reasoning_budget_fuzz_harness() {
    let report = reasoning_budget_fuzz(32);
    let _guard = acquire_non_inproc_test_guard();
    assert!(report.iterations >= 32);
    assert!(
        report.forced_close_transitions > 0,
        "reasoning_budget_fuzz must exercise forced </think> transitions"
    );
    assert!(
        report.waiting_utf8_transitions > 0,
        "reasoning_budget_fuzz must exercise WaitingUtf8 continuation states"
    );
    assert!(report.growth.nonzero_map_edges > 0);
    assert!(report.growth.corpus_grew());
}

#[test]
fn test_iswa_ring_fuzz_harness() {
    let report = iswa_ring_fuzz(48);
    let _guard = acquire_non_inproc_test_guard();
    assert!(report.iterations >= 48);
    assert_eq!(report.zero_ulp_verified_cases, report.iterations);
    assert!(report.growth.nonzero_map_edges > 0);
    assert!(report.growth.corpus_grew());
}

#[test]
fn test_fim_prompt_fuzz_harness() {
    let report = fim_prompt_fuzz(48);
    let _guard = acquire_non_inproc_test_guard();
    assert!(report.iterations >= 48);
    assert!(report.lookalike_injections_neutralized > 0);
    assert!(report.growth.nonzero_map_edges > 0);
    assert!(report.growth.corpus_grew());
}

#[test]
fn test_rerank_dto_fuzz_harness() {
    let report = rerank_dto_fuzz(48);
    let _guard = acquire_non_inproc_test_guard();
    assert!(report.iterations >= 48);
    assert!(report.valid_batches_scored > 0);
    assert!(report.invalid_requests_rejected > 0);
    assert!(report.growth.nonzero_map_edges > 0);
    assert!(report.growth.corpus_grew());
}

#[test]
fn test_slots_action_fuzz_harness() -> Result<(), Box<dyn std::error::Error>> {
    {
        let _guard = acquire_non_inproc_test_guard();
        let temp = tempfile::tempdir()?;
        assert_eq!(
            validate_slot_filename_in_dir(temp.path(), "../etc/passwd"),
            Err("path traversal or hidden file rejected")
        );
        assert_eq!(
            validate_slot_filename_in_dir(temp.path(), "/etc/shadow"),
            Err("filename contains disallowed characters")
        );
        assert_eq!(
            validate_slot_filename_in_dir(temp.path(), "..\\win"),
            Err("path traversal or hidden file rejected")
        );
        assert_eq!(
            validate_slot_filename_in_dir(temp.path(), ".hidden"),
            Err("path traversal or hidden file rejected")
        );
        let valid_path = validate_slot_filename_in_dir(temp.path(), "valid_slot-01.bin")?;
        assert!(valid_path.starts_with(temp.path()));
    }

    let report = slots_action_fuzz(32);
    let _guard = acquire_non_inproc_test_guard();
    assert!(report.iterations >= 32);
    assert!(report.traversal_attempts_rejected > 0);
    assert!(report.valid_roundtrips > 0);
    assert!(report.growth.nonzero_map_edges > 0);
    assert!(report.growth.corpus_grew());
    Ok(())
}

#[test]
fn test_gguf_shard_and_all_l137_fuzz_harnesses() {
    {
        let _guard = acquire_non_inproc_test_guard();
        assert_eq!(
            validate_gguf_shard_descriptor(2, 2, 1024, &[]),
            Err("invalid split.no / split.count header")
        );
        assert_eq!(
            validate_gguf_shard_descriptor(
                0,
                2,
                1024,
                &[("blk.0.w", 0, 512), ("blk.0.w", 512, 512)],
            ),
            Err("duplicate tensor name across GGUF shard index")
        );
        assert_eq!(
            validate_gguf_shard_descriptor(0, 2, 1024, &[("blk.0.w", 512, 1024)]),
            Err("tensor data range exceeds GGUF shard file size")
        );
        assert_eq!(
            validate_gguf_shard_descriptor(0, 2, 1024, &[("blk.0.w", 0, 512)]),
            Ok(())
        );
    }

    let report = gguf_shard_fuzz(32);
    {
        let _guard = acquire_non_inproc_test_guard();
        assert!(report.iterations >= 32);
        assert!(report.malformed_inputs_rejected > 0);
        assert!(report.valid_imatrix_roundtrips > 0);
        assert!(report.growth.nonzero_map_edges > 0);
        assert!(report.growth.corpus_grew());
    }

    let all = run_all_l137_fuzz_harnesses(32);
    let _guard = acquire_non_inproc_test_guard();
    assert_eq!(
        all.iswa_ring.zero_ulp_verified_cases,
        all.iswa_ring.iterations
    );
    for (name, growth) in all.campaign_growths() {
        assert!(
            growth.nonzero_map_edges > 0,
            "{name} must cover map edges: {growth:?}"
        );
        assert!(
            growth.corpus_grew(),
            "{name} must grow corpus on >=32 iterations: {growth:?}"
        );
    }
}
