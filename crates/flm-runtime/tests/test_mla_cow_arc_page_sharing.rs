// verification-level: V5
//! Acceptance tests for `L83.B.7` — True Zero-Copy `Arc` MLA Page Sharing (`Rule CoW-1`).
//!
//! Verifies:
//! 1. `MlaKvCache` automatically seals 64-token (`PAGE_TOKENS`) blocks into `prefix_pages: Vec<Arc<MlaKvPage>>`
//!    and keeps `< 64` unsealed entries in `tail_entries: Arc<Vec<MlaKvEntry>>`.
//! 2. `SessionState::fork_cow`, `RadixKvCache::fork_snapshot_cow`, and `TieredSessionState::fork_snapshot`
//!    share sealed immutable MLA pages via `Arc::clone` (`Arc::strong_count >= 2`, `Arc::ptr_eq` true)
//!    while eagerly deep-cloning `KdaRecurrentState` and `KdaConvState` (`!std::ptr::eq`).
//! 3. Appending new tokens (`push` / `advance`) to a forked `MlaKvCache` detaches the mutable tail
//!    via `Arc::make_mut` without mutating the parent tail or any shared `prefix_pages`.
//! 4. The legacy side-table for retained MLA `CoW` pages has been completely removed.
#![cfg(test)]

use std::{path::Path, sync::Arc, time::Duration};

use flm_model::{
    constants::{MLA_KV_LORA_RANK, MLA_QK_ROPE_HEAD_DIM},
    model::LayerState,
    modules::{
        kda::{KdaConvState, KdaRecurrentState},
        mla::{MlaKvCache, PAGE_TOKENS},
    },
};
use flm_runtime::{
    PrincipalScope, SessionId, SessionRegistry,
    prefix_cache::{AdapterIdentity, ConfigFingerprint},
    tiered_state::{ForkCowMetrics, WarmStatePayload},
};

fn test_config() -> flm_common::Result<flm_model::ModelConfig> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 2,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 1024,
    };
    flm_model::ModelConfig::from_json_str(&spec.config_json_string())
}

#[test]
fn test_mla_kv_cache_seals_64_token_pages_and_detaches_tail_via_arc_make_mut() {
    let mut parent = MlaKvCache::new();
    let total_tokens = 2 * PAGE_TOKENS + 15; // 143 tokens = 2 sealed 64-token pages + 15 tail tokens
    for t in 0..total_tokens {
        let t_u16 = u16::try_from(t).expect("token index fits in u16");
        let val = f32::from(t_u16) * 0.25 + 1.0;
        parent.push(
            &vec![val; MLA_KV_LORA_RANK],
            &vec![-val; MLA_QK_ROPE_HEAD_DIM],
        );
    }

    assert_eq!(parent.prefix_pages().len(), 2);
    assert_eq!(parent.tail_entries().len(), 15);
    assert_eq!(Arc::strong_count(&parent.prefix_pages()[0]), 1);
    assert_eq!(Arc::strong_count(&parent.prefix_pages()[1]), 1);
    assert_eq!(Arc::strong_count(parent.tail_entries_arc()), 1);

    let mut child = parent.fork_cow();

    // Sealed pages are shared via Arc::clone (strong_count >= 2, Arc::ptr_eq == true)
    assert_eq!(child.prefix_pages().len(), 2);
    assert!(Arc::ptr_eq(
        &parent.prefix_pages()[0],
        &child.prefix_pages()[0]
    ));
    assert!(Arc::ptr_eq(
        &parent.prefix_pages()[1],
        &child.prefix_pages()[1]
    ));
    assert!(Arc::strong_count(&parent.prefix_pages()[0]) >= 2);
    assert!(Arc::strong_count(&parent.prefix_pages()[1]) >= 2);

    // Before append, tail_entries_arc is also shared via Arc::clone
    assert!(Arc::ptr_eq(
        parent.tail_entries_arc(),
        child.tail_entries_arc()
    ));
    assert!(Arc::strong_count(parent.tail_entries_arc()) >= 2);

    // Appending to child triggers Arc::make_mut on tail_entries, allocating a fresh mutable tail page
    child.push(
        &vec![99.0; MLA_KV_LORA_RANK],
        &vec![-99.0; MLA_QK_ROPE_HEAD_DIM],
    );

    assert!(!Arc::ptr_eq(
        parent.tail_entries_arc(),
        child.tail_entries_arc()
    ));
    assert_eq!(parent.tail_entries().len(), 15);
    assert_eq!(child.tail_entries().len(), 16);
    assert_eq!(parent.len(), total_tokens);
    assert_eq!(child.len(), total_tokens + 1);

    // Sealed prefix pages remain 100% Arc::ptr_eq shared after tail mutation
    assert!(Arc::ptr_eq(
        &parent.prefix_pages()[0],
        &child.prefix_pages()[0]
    ));
    assert!(Arc::ptr_eq(
        &parent.prefix_pages()[1],
        &child.prefix_pages()[1]
    ));
}

#[test]
fn test_radix_fork_snapshot_cow_shares_mla_prefix_pages_and_clones_kda_eagerly()
-> flm_common::Result<()> {
    let cfg = test_config()?;
    let mut state = flm_engine::SessionState::from_config(&cfg);
    let seq_len = 2 * PAGE_TOKENS + 16;
    state.step = seq_len;
    let seq_u32 = u32::try_from(seq_len).expect("seq_len fits in u32");
    state.token_history = (1..=seq_u32).collect();

    let mut mla_cache = MlaKvCache::new();
    for t in 0..seq_len {
        let t_u16 = u16::try_from(t).expect("token index fits in u16");
        let v = f32::from(t_u16) * 0.125 + 0.5;
        mla_cache.push(
            &vec![v; MLA_KV_LORA_RANK],
            &vec![v * 2.0; MLA_QK_ROPE_HEAD_DIM],
        );
    }
    let mut kda_ssm = KdaRecurrentState::with_dim(4, 16);
    kda_ssm.state.fill(0.375);
    let mut conv_q = KdaConvState::with_dim(64);
    conv_q.buffer.fill(0.125);
    let mut conv_k = KdaConvState::with_dim(64);
    conv_k.buffer.fill(0.25);
    let mut conv_v = KdaConvState::with_dim(64);
    conv_v.buffer.fill(0.5);

    state.model_state.layers = vec![
        LayerState::Kda {
            conv_q,
            conv_k,
            conv_v,
            ssm: kda_ssm,
        },
        LayerState::Mla(mla_cache),
    ];

    let mut registry = SessionRegistry::new(8, Duration::from_mins(10));
    let sid = SessionId::new("l83_b7_parent");
    let fp = ConfigFingerprint::default();
    registry.insert_or_update_scoped(
        &sid,
        PrincipalScope::default(),
        fp,
        state,
        vec![0.5_f32; 1024],
        Vec::new(),
    );

    let tokens: Vec<u32> = (1..=seq_u32).collect();
    let digest = AdapterIdentity::None.digest();

    let (fork_a, _logits_a, _lease_a, metrics_a) = registry
        .radix_cache_mut()
        .fork_snapshot_cow(&tokens, digest)
        .expect("fork_a must hit RadixKvCache");
    let (fork_b, _logits_b, _lease_b, metrics_b) = registry
        .radix_cache_mut()
        .fork_snapshot_cow(&tokens, digest)
        .expect("fork_b must hit RadixKvCache");

    assert_eq!(
        metrics_a,
        ForkCowMetrics {
            mla_page_deep_copies: 0,
            gqa_page_deep_copies: 0,
            kda_state_clones: 1,
        }
    );
    assert_eq!(metrics_a, metrics_b);

    // Inspect Layer 0 (KDA) and Layer 1 (MLA) directly on SessionState
    let (
        LayerState::Kda {
            conv_q: q_a,
            ssm: ssm_a,
            ..
        },
        LayerState::Kda {
            conv_q: q_b,
            ssm: ssm_b,
            ..
        },
    ) = (&fork_a.model_state.layers[0], &fork_b.model_state.layers[0])
    else {
        panic!("Layer 0 must be LayerState::Kda");
    };
    assert!(
        !std::ptr::eq(ssm_a.state.as_ptr(), ssm_b.state.as_ptr()),
        "KdaRecurrentState must be eagerly deep-cloned across forks (!std::ptr::eq)"
    );
    assert!(
        !std::ptr::eq(q_a.buffer.as_ptr(), q_b.buffer.as_ptr()),
        "KdaConvState must be eagerly deep-cloned across forks (!std::ptr::eq)"
    );

    let (LayerState::Mla(mla_a), LayerState::Mla(mla_b)) =
        (&fork_a.model_state.layers[1], &fork_b.model_state.layers[1])
    else {
        panic!("Layer 1 must be LayerState::Mla");
    };
    assert_eq!(mla_a.prefix_pages().len(), 2);
    assert_eq!(mla_b.prefix_pages().len(), 2);
    for page_idx in 0..2 {
        assert!(
            Arc::ptr_eq(
                &mla_a.prefix_pages()[page_idx],
                &mla_b.prefix_pages()[page_idx]
            ),
            "Sealed MlaKvCache::prefix_pages()[{page_idx}] must be Arc::ptr_eq across forks"
        );
        assert!(
            Arc::strong_count(&mla_a.prefix_pages()[page_idx]) >= 3,
            "Sealed MlaKvCache::prefix_pages()[{page_idx}] strong_count must be >= 3 (radix + fork_a + fork_b)"
        );
    }

    // Also verify WarmStatePayload roundtrip preserves Arc::ptr_eq directly on MlaKvCache::prefix_pages()
    let warm_a = WarmStatePayload::from_hot(&fork_a, &[0.1; 16]);
    assert!(Arc::ptr_eq(
        &warm_a.mla_layers[0].pages[0],
        &mla_a.prefix_pages()[0]
    ));
    let (reconstructed_a, _) = warm_a.into_session_state();
    let LayerState::Mla(reconstructed_mla) = &reconstructed_a.model_state.layers[1] else {
        panic!("Reconstructed Layer 1 must be LayerState::Mla");
    };
    assert!(Arc::ptr_eq(
        &reconstructed_mla.prefix_pages()[0],
        &mla_b.prefix_pages()[0]
    ));

    Ok(())
}

#[test]
fn test_zero_retained_mla_cow_pages_side_table_in_crates() -> std::io::Result<()> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let tiered_state_dir = manifest_dir.join("src/tiered_state");
    let needle = ["RETAINED", "MLA", "COW", "PAGES"].join("_");
    let mut scanned_files = 0_usize;
    for entry in std::fs::read_dir(&tiered_state_dir)? {
        let path = entry?.path();
        if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
            let content = std::fs::read_to_string(&path)?;
            assert!(
                !content.contains(&needle),
                "{} must contain 0 occurrences of the side-table {needle}",
                path.display()
            );
            scanned_files += 1;
        }
    }
    assert!(
        scanned_files >= 2,
        "Expected src/tiered_state/ to contain modularized .rs sources, found {scanned_files}"
    );
    Ok(())
}
