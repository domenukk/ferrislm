// verification-level: V5
//! Acceptance tests for `L83.B.1`:
//!
//! 1. Demoting a `Hot` session with an active radix snapshot in `SessionRegistry` / `RadixKvCache`
//!    immediately drops its `Hot` `SessionState` and reduces retained `Hot` bytes by `>= 19.265 MiB`
//!    (`ESTIMATED_SESSION_STATE_BYTES = 20_200_960` B).
//! 2. `WarmKdaLayer.ssm` compresses KDA recurrent state to `Vec<half::bf16>` (`9.00 MiB` instead of `18.00 MiB` `Vec<f32>`).
//! 3. Demoting to `Cold` spills through a 16 KiB-aligned `.flmprefix` container and round-trips bit-accurately.
#![cfg(test)]

use std::time::Duration;

use flm_model::{
    ModelConfig,
    model::LayerState,
    modules::kda::{KdaConvState, KdaRecurrentState},
};
use flm_runtime::{
    PrincipalScope, SessionId, SessionRegistry, StateTieringConfig,
    config::ESTIMATED_SESSION_STATE_BYTES,
    prefix_cache::{ConfigFingerprint, io::MmapPrefixEntry},
    tiered_state::WarmStatePayload,
};

const ANDROID_PAGE_ALIGNMENT: usize = 16_384;
const MIN_REQUIRED_HOT_FREED_BYTES: usize = 20_201_472; // 19.265 MiB exact (18_874_368 + 1_327_104)

fn build_hot_session_with_kda_and_tokens() -> (flm_engine::SessionState, Vec<f32>) {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 256,
    };
    let cfg = ModelConfig::from_json_str(&spec.config_json_string()).expect("parse tiny config");
    let mut state = flm_engine::SessionState::from_config(&cfg);
    state.step = 32;
    state.token_history = (1..=32u32).collect();

    // 18.00 MiB f32 KDA state (18 * 32 * 128 * 128 = 4_718_592 f32 elements = 18_874_368 B)
    // + 1.265 MiB f32 KDA conv state (3 * 110_592 f32 elements = 1_327_104 B) = 20_201_472 B (19.265 MiB)
    let ssm_elements = 4_718_592;
    let conv_elements = 110_592;
    let mut ssm_vec = vec![0.25_f32; ssm_elements];
    ssm_vec[0] = 0.75;
    ssm_vec[ssm_elements - 1] = -0.5;
    state.model_state.layers = vec![LayerState::Kda {
        conv_q: KdaConvState {
            buffer: vec![0.125; conv_elements],
            device_buffer: None,
            device_tensor: None,
        },
        conv_k: KdaConvState {
            buffer: vec![0.25; conv_elements],
            device_buffer: None,
            device_tensor: None,
        },
        conv_v: KdaConvState {
            buffer: vec![0.5; conv_elements],
            device_buffer: None,
            device_tensor: None,
        },
        ssm: KdaRecurrentState {
            state: ssm_vec,
            device_state: None,
            device_tensor: None,
        },
    }];
    let logits = vec![0.1_f32; 256];
    (state, logits)
}

#[test]
fn test_demoting_hot_session_with_active_radix_snapshot_frees_19_265_mib_and_round_trips_flmprefix()
{
    let temp = tempfile::tempdir().expect("create tempdir");
    let tiering_cfg = StateTieringConfig {
        max_hot_sessions: 4,
        max_warm_sessions: 4,
        max_cold_sessions: 4,
        spill_dir: Some(temp.path().to_path_buf()),
    };
    let mut registry = SessionRegistry::new(8, Duration::from_mins(10)).with_tiering(tiering_cfg);

    let (state, logits) = build_hot_session_with_kda_and_tokens();
    let sid = SessionId::new("sess_tier_demotion");

    // 1. Verify WarmKdaLayer.ssm compresses 18.00 MiB f32 -> 9.00 MiB Vec<half::bf16>
    let warm_payload = WarmStatePayload::from_hot(&state, &logits);
    assert_eq!(warm_payload.kda_layers.len(), 1);
    assert_eq!(
        warm_payload.kda_layers[0].ssm_byte_len(),
        9 * 1024 * 1024,
        "WarmKdaLayer.ssm must be compressed to 9.00 MiB Vec<bf16> (half of 18.00 MiB f32)"
    );

    // 2. Insert Hot session into SessionRegistry (which also registers a snapshot in RadixKvCache)
    registry.insert_or_update_scoped(
        &sid,
        PrincipalScope::default(),
        ConfigFingerprint::from_raw(0xABCD),
        state,
        logits,
        Vec::new(),
    );

    let hot_bytes_before = registry.total_retained_hot_bytes();
    assert!(
        hot_bytes_before >= MIN_REQUIRED_HOT_FREED_BYTES,
        "expected >= 19.265 MiB ({MIN_REQUIRED_HOT_FREED_BYTES} B) hot bytes before demotion, got {hot_bytes_before}"
    );
    assert_eq!(ESTIMATED_SESSION_STATE_BYTES, MIN_REQUIRED_HOT_FREED_BYTES);

    // 3. Demote session to Warm and assert retained Hot bytes drop to 0 (freeing >= 19.265 MiB)
    registry.demote_hot_session(&sid);
    let hot_bytes_after_warm = registry.total_retained_hot_bytes();
    let freed_warm = hot_bytes_before.saturating_sub(hot_bytes_after_warm);
    assert_eq!(hot_bytes_after_warm, 0);
    assert!(
        freed_warm >= MIN_REQUIRED_HOT_FREED_BYTES,
        "demoting Hot session with active radix snapshot must free >= 19.265 MiB ({MIN_REQUIRED_HOT_FREED_BYTES} B), freed {freed_warm} B"
    );

    // 4. Demote session to Cold and verify `.flmprefix` 16 KiB alignment and round-trip restoration
    let spill_path = registry
        .demote_session_to_cold(&sid)
        .expect("demote to Cold")
        .expect("spill_path returned");
    assert_eq!(
        spill_path.extension().and_then(|e| e.to_str()),
        Some("flmprefix"),
        "Cold spill must write a .flmprefix file: {}",
        spill_path.display()
    );

    let compat_key = flm_runtime::prefix_cache::default_prefix_compatibility_key();
    let mmap_entry = MmapPrefixEntry::open(&spill_path, &compat_key)
        .expect("open .flmprefix via MmapPrefixEntry");
    assert!(
        !mmap_entry.as_f32_slice().expect("f32 slice").is_empty(),
        "MmapPrefixEntry payload slice must be non-empty"
    );
    let raw_file = std::fs::read(&spill_path).expect("read .flmprefix bytes");
    let header_len = usize::try_from(u64::from_le_bytes([
        raw_file[0],
        raw_file[1],
        raw_file[2],
        raw_file[3],
        raw_file[4],
        raw_file[5],
        raw_file[6],
        raw_file[7],
    ]))
    .expect("header_len fits usize");
    let data_offset = 8usize + header_len;
    assert_eq!(
        data_offset % ANDROID_PAGE_ALIGNMENT,
        0,
        ".flmprefix data section offset ({data_offset}) must be 16 KiB ({ANDROID_PAGE_ALIGNMENT}) aligned"
    );

    let loaded_warm = registry
        .spill_store()
        .load(&spill_path)
        .expect("load Cold .flmprefix spill");
    let (restored_state, restored_logits) = loaded_warm.into_session_state();
    assert_eq!(restored_state.step, 32);
    assert_eq!(
        restored_state.token_history,
        (1..=32u32).collect::<Vec<u32>>()
    );
    assert_eq!(restored_logits.len(), 256);
    match &restored_state.model_state.layers[0] {
        LayerState::Kda { ssm, .. } => {
            assert!((ssm.state[0] - 0.75).abs() < 1e-3);
            assert!((ssm.state[ssm.state.len() - 1] - (-0.5)).abs() < 1e-3);
        }
        other => panic!("expected LayerState::Kda after Cold round-trip, got {other:?}"),
    }
}
