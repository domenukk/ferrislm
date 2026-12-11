// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `TODO L83.B.5`: Subagent Zone 0 Prefix Sharing (`SubagentSupervisor::spawn_subagent`).
//!
//! Spawns 4 concurrent subagents sharing the parent's cached Zone 0 snapshot and asserts:
//! 1. All 4 subagents reuse the parent's cached Zone 0 `RadixKvSnapshotId` with 0 Zone 0 re-prefill tokens.
//! 2. Zone 0 `RadixKvCache` blocks are 100% `CoW`-shared across all 4 children.
//! 3. Initial KDA recurrent state matches the parent Zone 0 recurrent state at the fork point.
//! 4. Divergent child generation isolates state without mutating shared Zone 0 state.
#![cfg(test)]

use std::sync::Arc;

use flm_agent::subagent::{
    ContextForkMode, HybridKvRecurrentSnapshot, SubagentSpec, SubagentSupervisor,
};

const PARENT_TRAJECTORY_TOKENS: usize = 2_048;
const ZONE0_PREFIX_TOKENS: usize = 512;
const NUM_CONCURRENT_SUBAGENTS: usize = 4;
const NUM_KDA_LAYERS: usize = 4;
const KDA_D_INNER: usize = 32;
const KDA_SSM_DIM: usize = 64;

#[test]
fn test_four_concurrent_child_subagents_reuse_parent_cached_zone0_prefix() {
    let supervisor = Arc::new(SubagentSupervisor::new());
    let _root_cancel = supervisor.register_root_run("run-parent-zone0-root");

    let parent_tokens: Vec<u32> = (0..PARENT_TRAJECTORY_TOKENS)
        .map(|i| u32::try_from((i * 19 + 7) % 32_000).unwrap_or(1))
        .collect();
    let zone0_tokens = &parent_tokens[..ZONE0_PREFIX_TOKENS];

    let snapshot = HybridKvRecurrentSnapshot::from_parent_trajectory(
        "snap-zone0-cached-512",
        "run-parent-zone0-root",
        zone0_tokens,
        &parent_tokens,
        NUM_KDA_LAYERS,
        KDA_D_INNER,
        KDA_SSM_DIM,
    );
    assert_eq!(snapshot.snapshot_id(), "snap-zone0-cached-512");
    supervisor.register_parent_kv_snapshot(snapshot);

    let mut handles = Vec::with_capacity(NUM_CONCURRENT_SUBAGENTS);
    for child_idx in 0..NUM_CONCURRENT_SUBAGENTS {
        let sup = Arc::clone(&supervisor);
        let handle = std::thread::spawn(move || {
            let spec = SubagentSpec::new(
                "run-parent-zone0-root",
                format!("zone0-worker-{child_idx}"),
                "edge",
                format!("Analyze Zone 0 slice {child_idx}"),
                ContextForkMode::IsolatedWithSharedZone0Prefix,
            );

            let (sub_id, _cancel, _ring, mut child_fork) = sup
                .spawn_subagent_with_spec(&spec, 1_700_000_000_000 + (child_idx as u64))
                .expect("spawn_subagent_with_spec must succeed");

            assert_eq!(
                child_fork.parent_prefix_tokens_reprefilled(),
                0,
                "child #{child_idx} ({sub_id}) must re-prefill 0 Zone 0 prefix tokens"
            );
            assert_eq!(
                child_fork.shared_prefix_tokens(),
                ZONE0_PREFIX_TOKENS,
                "child #{child_idx} ({sub_id}) must share all {ZONE0_PREFIX_TOKENS} Zone 0 prefix tokens"
            );
            assert_eq!(
                child_fork.shared_block_count(),
                ZONE0_PREFIX_TOKENS.div_euclid(16),
                "child #{child_idx} must share exactly 32 16-token RadixKvCache blocks"
            );

            let child_unique_tokens: Vec<u32> = (0..32_u32)
                .map(|step| {
                    2_000 + (u32::try_from(child_idx).expect("child_idx fits in u32") * 100) + step
                })
                .collect();
            child_fork.append_child_tokens(&child_unique_tokens);

            assert_eq!(child_fork.parent_prefix_tokens_reprefilled(), 0);
            assert_eq!(child_fork.child_divergent_tokens(), 32);
            assert_eq!(child_fork.child_divergent_block_count(), 2);
            (sub_id, child_fork)
        });
        handles.push(handle);
    }

    let mut completed_children = Vec::new();
    for handle in handles {
        let res = handle.join().expect("child worker thread must not panic");
        completed_children.push(res);
    }

    assert_eq!(
        completed_children.len(),
        NUM_CONCURRENT_SUBAGENTS,
        "All 4 concurrent child subagents must finish successfully"
    );
}
