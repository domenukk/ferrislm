// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `TODO L72.F.6`: Zero-Prefill Subagent Spawning via `RadixKvCache` + KDA
//! Recurrent State `CoW` Prefix Forking (`ContextForkMode`).
//!
//! Spawns 4 concurrent subagents with `ContextForkMode::ForkParentPrefixSnapshot` over a 4,096-token
//! parent trajectory and asserts:
//! 1. `0` parent prefix tokens are re-prefilled (`shared_prefix_tokens == 4096`, `parent_prefix_tokens_reprefilled == 0`).
//! 2. All 256 16-token `RadixKvCache` blocks are `CoW`-shared from the parent snapshot.
//! 3. Per-layer KDA `(conv_q, conv_k, conv_v, ssm)` recurrent state is isolated per child when
//!    the 4 concurrent subagents generate distinct child token streams.
#![cfg(test)]

use std::sync::Arc;

use flm_agent::subagent::{
    ContextForkMode, HybridKvRecurrentSnapshot, SubagentSpec, SubagentSupervisor,
};

const PARENT_TRAJECTORY_TOKENS: usize = 4_096;
const ZONE0_PREFIX_TOKENS: usize = 512;
const NUM_CONCURRENT_SUBAGENTS: usize = 4;
const NUM_KDA_LAYERS: usize = 8;
const KDA_D_INNER: usize = 32;
const KDA_SSM_DIM: usize = 64;

#[test]
fn test_subagent_cow_kv_fork_four_concurrent_children_zero_reprefill_and_isolated_kda() {
    let supervisor = Arc::new(SubagentSupervisor::new());
    let _root_cancel = supervisor.register_root_run("run-parent-root");

    let parent_tokens: Vec<u32> = (0..PARENT_TRAJECTORY_TOKENS)
        .map(|i| u32::try_from((i * 31 + 17) % 32_000).unwrap_or(1))
        .collect();
    let zone0_tokens = &parent_tokens[..ZONE0_PREFIX_TOKENS];

    let snapshot = HybridKvRecurrentSnapshot::from_parent_trajectory(
        "snap-parent-4096",
        "run-parent-root",
        zone0_tokens,
        &parent_tokens,
        NUM_KDA_LAYERS,
        KDA_D_INNER,
        KDA_SSM_DIM,
    );
    let initial_parent_kda_fp = snapshot.parent_kda_fingerprint();
    assert_eq!(snapshot.full_prefix_token_count(), PARENT_TRAJECTORY_TOKENS);

    supervisor.register_parent_kv_snapshot(snapshot.clone());

    let mut handles = Vec::with_capacity(NUM_CONCURRENT_SUBAGENTS);
    for child_idx in 0..NUM_CONCURRENT_SUBAGENTS {
        let sup = Arc::clone(&supervisor);
        let handle = std::thread::spawn(move || {
            let spec = SubagentSpec::new(
                "run-parent-root",
                format!("worker-{child_idx}"),
                "balanced",
                format!("Investigate shard #{child_idx}"),
                ContextForkMode::ForkParentPrefixSnapshot {
                    parent_kv_snapshot_id: "snap-parent-4096".to_owned(),
                },
            );
            let (sub_id, _cancel_tok, _ring, mut child_fork) = sup
                .spawn_subagent_with_spec(&spec, 1_700_000_000_000 + (child_idx as u64))
                .expect("spawn_subagent_with_spec must succeed");

            // Immediately after fork: 0 parent prefix tokens re-prefilled, 4096 tokens CoW shared,
            // and initial KDA state matches the parent snapshot.
            assert_eq!(
                child_fork.parent_prefix_tokens_reprefilled(),
                0,
                "child #{child_idx} ({sub_id}) must re-prefill 0 parent prefix tokens"
            );
            assert_eq!(
                child_fork.shared_prefix_tokens(),
                PARENT_TRAJECTORY_TOKENS,
                "child #{child_idx} ({sub_id}) must share all 4,096 parent trajectory tokens"
            );
            assert_eq!(
                child_fork.shared_block_count(),
                PARENT_TRAJECTORY_TOKENS.div_euclid(16),
                "child #{child_idx} must inherit 256 16-token RadixKvCache blocks"
            );
            assert_eq!(
                child_fork.kda_fingerprint(),
                initial_parent_kda_fp,
                "child #{child_idx} must start with the exact parent KDA recurrent state at fork point"
            );

            // Advance each child's KDA state and divergent KV blocks with a child-unique 64-token stream.
            let child_idx_u32 = u32::try_from(child_idx).expect("child_idx fits u32");
            let child_stream: Vec<u32> = (0..64_u32)
                .map(|step| 1_000 + (child_idx_u32 * 251) + step * 7)
                .collect();
            child_fork.append_child_tokens(&child_stream);

            assert_eq!(child_fork.parent_prefix_tokens_reprefilled(), 0);
            assert_eq!(child_fork.child_divergent_tokens(), 64);
            assert_eq!(child_fork.child_divergent_block_count(), 4);
            child_fork
        });
        handles.push(handle);
    }

    let mut child_states = Vec::with_capacity(NUM_CONCURRENT_SUBAGENTS);
    for h in handles {
        let child_fork = h.join().expect("child thread must not panic");
        child_states.push(child_fork);
    }

    // Verify parent snapshot's KDA recurrent state was NOT mutated by any of the 4 children.
    assert_eq!(
        snapshot.parent_kda_fingerprint(),
        initial_parent_kda_fp,
        "parent KDA recurrent state must remain completely untouched by child mutations"
    );

    // Verify every child's KDA recurrent state diverged from the parent and is pairwise distinct from all siblings.
    for (i, state_i) in child_states.iter().enumerate() {
        let fp_i = state_i.kda_fingerprint();
        assert_ne!(
            fp_i, initial_parent_kda_fp,
            "child #{i} KDA recurrent state must advance when decoding child tokens"
        );
        for (offset, state_j) in child_states
            .get((i + 1)..)
            .unwrap_or(&[])
            .iter()
            .enumerate()
        {
            let j = i + 1 + offset;
            let fp_j = state_j.kda_fingerprint();
            assert_ne!(
                fp_i, fp_j,
                "children #{i} and #{j} must have isolated KDA (conv_q, conv_k, conv_v, ssm) recurrent states"
            );
        }
    }

    // Also verify IsolatedWithSharedZone0Prefix shares only the 512 Zone 0 tokens with 0 re-prefill.
    let isolated_spec = SubagentSpec::new(
        "run-parent-root",
        "verifier-isolated",
        "edge",
        "Verify cleanly from Zone 0 only",
        ContextForkMode::IsolatedWithSharedZone0Prefix,
    );
    let (_iso_id, _iso_tok, _iso_ring, iso_fork) = supervisor
        .spawn_subagent_with_spec(&isolated_spec, 1_700_000_000_999)
        .expect("spawn_subagent_with_spec isolated mode");
    assert_eq!(iso_fork.parent_prefix_tokens_reprefilled(), 0);
    assert_eq!(iso_fork.shared_prefix_tokens(), ZONE0_PREFIX_TOKENS);
    assert_eq!(
        iso_fork.shared_block_count(),
        ZONE0_PREFIX_TOKENS.div_euclid(16)
    );
}
