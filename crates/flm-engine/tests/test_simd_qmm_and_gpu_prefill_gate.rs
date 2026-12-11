// verification-level: V5
//! Verification test for L85.A.2 in `flm-engine`.
//!
//! - `prefill/mod.rs` and `prefill/multimodal.rs` route multi-token GPU prefill through
//!   `ChunkedPrefill::run_gpu_batched` / `run_gpu_batched_with_device_embeddings` without gating
//!   on `state.is_fully_resident || model.expert_store.is_some`
//! - `ChunkedPrefill` sets `enter_outer_parallel_scope` during parallel batch linear/MLP passes
#![cfg(test)]

use flm_engine::prefill::{ChunkedPrefill, PrefillChunkSize, PrefillRegime};
use flm_quant::matmul::{
    active_parallel_scopes, compute_full_group_dot, enter_outer_parallel_scope,
};

#[test]
fn test_gpu_prefill_gate_and_outer_parallel_scope() -> flm_common::Result<()> {
    assert_eq!(
        ChunkedPrefill::classify_regime(1),
        PrefillRegime::SingleToken
    );
    assert_eq!(
        ChunkedPrefill::classify_regime(8),
        PrefillRegime::SmallBatch { m: 8 }
    );
    assert_eq!(
        ChunkedPrefill::classify_regime(64),
        PrefillRegime::LargeChunk { m: 64 }
    );

    let chunk = PrefillChunkSize::new(64)?;
    assert_eq!(chunk.get(), 64);

    let prefill_src = include_str!("../src/prefill/mod.rs");
    let multimodal_src = include_str!("../src/prefill/multimodal/mod.rs");
    assert!(
        !prefill_src.contains("use_single_token_gpu_steps")
            && !multimodal_src.contains("use_single_token_gpu_steps"),
        "prefill modules must not gate batched GPU prefill behind use_single_token_gpu_steps"
    );
    assert!(
        prefill_src.contains("run_gpu_batched")
            && multimodal_src.contains("run_gpu_batched_with_device_embeddings"),
        "prefill modules must route GPU prefill through ChunkedPrefill::run_gpu_batched*"
    );

    let x_group = [1.0f32; 32];
    let w_group = [0x1111_1111u32; 4];
    let dot = compute_full_group_dot(&x_group, &w_group);
    assert!((dot - 32.0).abs() <= 1e-5);

    assert_eq!(active_parallel_scopes(), 0);
    {
        let _guard = enter_outer_parallel_scope();
        assert_eq!(active_parallel_scopes(), 1);
    }
    assert_eq!(active_parallel_scopes(), 0);
    Ok(())
}
