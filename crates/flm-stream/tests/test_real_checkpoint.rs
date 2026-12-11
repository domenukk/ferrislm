// verification-level: V5
//! Integration test against real checkpoint models/edge0-8b/model.safetensors.
#![cfg(test)]

use std::path::PathBuf;

use flm_common::{ExpertId, LayerIdx};
use flm_stream::store::{
    BUNDLE_BYTES, EXPERT_DOWN_B_BYTES, EXPERT_DOWN_S_BYTES, EXPERT_DOWN_W_BYTES,
    EXPERT_GATE_B_BYTES, EXPERT_GATE_S_BYTES, EXPERT_GATE_W_BYTES, EXPERT_UP_B_BYTES,
    EXPERT_UP_S_BYTES, EXPERT_UP_W_BYTES, ExpertStore,
};

#[test]
fn test_real_checkpoint_expert_bundle() {
    let temp_dir_path =
        std::env::temp_dir().join(format!("flm-stream-test-{:?}", std::process::id()));
    std::fs::create_dir_all(&temp_dir_path).unwrap();
    let real_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/model.safetensors");
    let use_real = flm_testkit::real_weights_enabled() && real_path.exists();
    let checkpoint_path = if use_real {
        real_path
    } else {
        let spec = flm_testkit::tiny_model::TinyModelSpec {
            num_layers: 2,
            ..Default::default()
        };
        spec.create_in_dir(&temp_dir_path)
            .unwrap()
            .join("model.safetensors")
    };

    let store = ExpertStore::open(&checkpoint_path).expect("Failed to open real checkpoint");

    // Test Layer 1, Expert 0
    let bundle = store
        .bundle(LayerIdx::new(1), ExpertId::new(0))
        .expect("Failed to extract layer 1 expert 0 bundle");

    if use_real {
        assert_eq!(bundle.gate_w.len(), EXPERT_GATE_W_BYTES);
        assert_eq!(bundle.gate_s.len(), EXPERT_GATE_S_BYTES);
        assert_eq!(bundle.gate_b.len(), EXPERT_GATE_B_BYTES);

        assert_eq!(bundle.up_w.len(), EXPERT_UP_W_BYTES);
        assert_eq!(bundle.up_s.len(), EXPERT_UP_S_BYTES);
        assert_eq!(bundle.up_b.len(), EXPERT_UP_B_BYTES);

        assert_eq!(bundle.down_w.len(), EXPERT_DOWN_W_BYTES);
        assert_eq!(bundle.down_s.len(), EXPERT_DOWN_S_BYTES);
        assert_eq!(bundle.down_b.len(), EXPERT_DOWN_B_BYTES);

        assert_eq!(bundle.total_bytes(), BUNDLE_BYTES);
        assert_eq!(bundle.total_bytes(), 1_327_104);

        let up_first = bundle.as_up_first_slices();
        assert_eq!(up_first[0].len(), EXPERT_UP_W_BYTES);
        assert_eq!(up_first[3].len(), EXPERT_GATE_W_BYTES);
        assert_eq!(up_first[6].len(), EXPERT_DOWN_W_BYTES);

        let block = store
            .layer_block(LayerIdx::new(1))
            .expect("Failed layer 1 block");
        assert_eq!(block.non_empty_part_count(), 9);
        assert_eq!(block.gate_w().len(), EXPERT_GATE_W_BYTES * 128);
    } else {
        // Just verify basic attributes using the tiny model spec
        // tiny model defaults: hidden_size = 64, intermediate_size = 128, group = 64
        // down_w: (128 columns -> 16 u32 words) * (64 rows) * 4 bytes = 4096 bytes
        assert_eq!(bundle.down_w.len(), 4096);

        let up_first = bundle.as_up_first_slices();
        assert_eq!(up_first.len(), 9);

        let block = store
            .layer_block(LayerIdx::new(1))
            .expect("Failed layer 1 block for synthetic");
        assert_eq!(block.non_empty_part_count(), 9);
    }
}
