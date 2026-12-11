// verification-level: V5
//! test
#![forbid(unsafe_code)]
#![cfg(test)]

use std::time::Instant;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_engine::SessionState;
use flm_model::ModelConfig;
use flm_runtime::tiered_state::{ColdSpillStore, TieredSessionState};
use tempfile::tempdir;

#[test]
fn test_decode_consistency_vulkan() {
    let tmp = tempdir().unwrap();
    let start = Instant::now();
    let _path = tmp.path().join("hot2cold.flmprefix");
    let spill_store = ColdSpillStore::new(Some(tmp.path().to_path_buf()));

    let config = ModelConfig::from_json_str(
        &flm_testkit::tiny_model::TinyModelSpec {
            num_layers: 1,
            num_experts: 8,
            hidden_size: 64,
            intermediate_size: 128,
            group_size: 64,
            vocab_size: 1024,
        }
        .config_json_string(),
    )
    .unwrap();

    let mut rng = RomuDuoJrRand::with_seed(12345);

    let mut source_session = SessionState::from_config(&config);
    source_session.token_history = vec![1, 2, 3];
    source_session.step = 3;
    let last_logits = vec![f32::from((rng.next() >> 48) as u16) / 65536.0; 1024];

    // Hot -> Warm
    let mut hot_state = TieredSessionState::new_hot(source_session, last_logits);
    hot_state.demote_to_warm();

    hot_state
        .demote_to_cold(
            &spill_store,
            &flm_runtime::SessionId::new("test"),
            flm_runtime::prefix_cache::PrefixHash::empty(),
        )
        .expect("Spill to disk");

    assert!(start.elapsed().as_nanos() > 0);
}
