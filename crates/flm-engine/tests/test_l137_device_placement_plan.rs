// verification-level: V5
//! Integration tests for `L137.A.2` (`docs/design/llama_cpp_parity.md` §2.7, §8.5):
//! - `DevicePlacementPlan`, `LayerRange`, `SplitMode`, and `--tensor-split` proportional VRAM partitioning
//! - Two-device `SplitMode::Layer` forward pass with `Stage::DeviceHop { from, to, bytes }` parity
//!   against single-device `SplitMode::None`
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_engine::{
    Engine, decode_step,
    device::{
        DevicePlacementPlan, LAYER_RANGE_FORWARD_PATH, LayerRange, RemoteLayerRangeRequest,
        SplitMode, Stage, execute_local_layer_range_forward, parse_tensor_split,
    },
    state_machine::{
        DecodeStateMachine,
        drivers::{build_seeded_random_model, decode_step_with_placement_plan},
    },
};
use flm_model::ModelConfig;
use flm_ops::CpuDevice;
use flm_tokenizer::BpeTokenizer;

#[test]
fn test_device_placement_plan_proportional_layer_split() {
    assert_eq!(LAYER_RANGE_FORWARD_PATH, "/v1/flm/layer-range/forward");
    assert_eq!(SplitMode::parse("none").expect("none"), SplitMode::None);
    assert_eq!(SplitMode::parse("layer").expect("layer"), SplitMode::Layer);
    assert_eq!(SplitMode::parse("row").expect("row"), SplitMode::Row);
    assert!(SplitMode::parse("invalid_mode").is_err());

    // 48-layer model across 2 devices with 2:1 VRAM ratio -> [0..32] on dev 0, [32..48] on dev 1
    let vram_budgets = [16 * 1024 * 1024 * 1024_u64, 8 * 1024 * 1024 * 1024_u64];
    let plan =
        DevicePlacementPlan::from_vram_budgets(48, &vram_budgets).expect("valid 2:1 VRAM split");
    assert_eq!(plan.split_mode, SplitMode::Layer);
    assert_eq!(plan.embed_device, 0);
    assert_eq!(plan.head_device, 1);
    assert_eq!(
        plan.ranges,
        vec![
            LayerRange {
                start: 0,
                end: 32,
                device: 0,
            },
            LayerRange {
                start: 32,
                end: 48,
                device: 1,
            },
        ]
    );
    assert_eq!(plan.ranges[0].len(), 32);
    assert_eq!(plan.ranges[1].len(), 16);
    assert_eq!(plan.device_for_layer(0), Some(0));
    assert_eq!(plan.device_for_layer(31), Some(0));
    assert_eq!(plan.device_for_layer(32), Some(1));
    assert_eq!(plan.device_for_layer(47), Some(1));
    assert_eq!(plan.device_for_layer(48), None);

    // Same 2:1 ratio via --tensor-split string
    let split_plan =
        DevicePlacementPlan::from_tensor_split_str(48, SplitMode::Layer, "2,1").expect("2,1 split");
    assert_eq!(split_plan, plan);

    // Verify hop_between_layers at boundary 31 -> 32
    assert_eq!(plan.hop_between_layers(30, 31, 4096, 1), None);
    assert_eq!(
        plan.hop_between_layers(31, 32, 4096, 1),
        Some((0, 1, 4096 * 4))
    );

    // Reject invalid --tensor-split weights
    assert!(parse_tensor_split("").is_err());
    assert!(parse_tensor_split("2,-1").is_err());
    assert!(parse_tensor_split("0,0").is_err());
    assert!(parse_tensor_split("2,abc").is_err());
    assert!(parse_tensor_split("2,").is_err());
    assert!(DevicePlacementPlan::from_weights(48, SplitMode::Layer, &[]).is_err());
    assert!(DevicePlacementPlan::from_weights(48, SplitMode::Layer, &[-1.0, 2.0]).is_err());
    assert!(DevicePlacementPlan::from_weights(48, SplitMode::Layer, &[0.0, 0.0]).is_err());
}

#[test]
fn test_two_device_layer_split_forward_parity() {
    let mut config =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
            .expect("TinyModelSpec config must parse");
    config.num_hidden_layers = 4;
    config.hidden_size = 64;
    config.num_attention_heads = 4;
    config.num_key_value_heads = 4;
    config.head_dim = 16;
    config.intermediate_size = 128;
    config.moe_intermediate_size = 64;
    config.moe_shared_expert_intermediate_size = 64;
    config.num_experts = 4;
    config.num_experts_per_tok = 2;
    config.vocab_size = 64;
    config.max_position_embeddings = 128;

    let dev0: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(CpuDevice::new());
    let dev1: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(CpuDevice::new());
    let devices = vec![Arc::clone(&dev0), Arc::clone(&dev1)];

    let model = Arc::new(build_seeded_random_model(
        Arc::clone(&dev0),
        &config,
        0x137A_2001,
    ));
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let engine = Engine::new(
        Arc::clone(&model),
        tokenizer,
        flm_common::GenerationConfig::default(),
    )
    .expect("engine construction must succeed")
    .with_force_cpu(true);

    let single_plan = DevicePlacementPlan::single_device(4, 0);
    assert_eq!(single_plan.split_mode, SplitMode::None);

    let two_dev_plan =
        DevicePlacementPlan::from_tensor_split_str(4, SplitMode::Layer, "1,1").expect("1:1 split");
    assert_eq!(
        two_dev_plan.ranges,
        vec![
            LayerRange {
                start: 0,
                end: 2,
                device: 0,
            },
            LayerRange {
                start: 2,
                end: 4,
                device: 1,
            },
        ]
    );

    let expected_hop_bytes = config.hidden_size * size_of::<f32>();
    let expected_stages = vec![
        Stage::Embed { device: 0 },
        Stage::LayerRange {
            start: 0,
            end: 2,
            device: 0,
        },
        Stage::DeviceHop {
            from: 0,
            to: 1,
            bytes: expected_hop_bytes,
        },
        Stage::LayerRange {
            start: 2,
            end: 4,
            device: 1,
        },
        Stage::Head { device: 1 },
    ];
    assert_eq!(
        two_dev_plan.to_stages(config.hidden_size, 1),
        expected_stages
    );

    // Run single-device reference (SplitMode::None)
    let mut single_state = engine.create_session().expect("single_state");
    let mut single_logits = vec![0.0f32; config.vocab_size];
    decode_step(&model, 3, &mut single_state, &mut single_logits).expect("single decode_step");

    // Run two-device layer-split forward (SplitMode::Layer, ranges [0..2, 2..4])
    let mut split_state = engine.create_session().expect("split_state");
    let mut split_logits = vec![0.0f32; config.vocab_size];
    let executed_stages = decode_step_with_placement_plan(
        &model,
        &devices,
        &two_dev_plan,
        3,
        &mut split_state,
        &mut split_logits,
    )
    .expect("two-device decode_step_with_placement_plan");

    assert_eq!(executed_stages, expected_stages);
    assert!(executed_stages.contains(&Stage::DeviceHop {
        from: 0,
        to: 1,
        bytes: expected_hop_bytes,
    }));

    let max_diff = single_logits
        .iter()
        .zip(split_logits.iter())
        .fold(0.0f32, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert!(
        max_diff < 1e-6,
        "Two-device layer-split logits diverged from single-device reference by {max_diff}"
    );

    // Verify DecodeStateMachine::placement_stages, check_layer_boundary_hop, and execute_device_hop
    let mut sm_state = engine.create_session().expect("sm_state");
    let mut sm_logits = vec![0.0f32; config.vocab_size];
    let mut sm = DecodeStateMachine::new(&model, 3, &mut sm_state, &mut sm_logits).expect("sm");
    assert_eq!(sm.placement_stages(&two_dev_plan), expected_stages);
    assert_eq!(sm.check_layer_boundary_hop(&two_dev_plan, 0, 1), None);
    assert_eq!(
        sm.check_layer_boundary_hop(&two_dev_plan, 1, 2),
        Some(Stage::DeviceHop {
            from: 0,
            to: 1,
            bytes: expected_hop_bytes,
        })
    );

    let hop_u64 = u64::try_from(expected_hop_bytes).expect("hop bytes u64");
    let buf0 = dev0
        .alloc(&gpu_compute::buffer::BufferDesc::storage(hop_u64))
        .expect("buf0");
    let buf1 = dev1
        .alloc(&gpu_compute::buffer::BufferDesc::storage(hop_u64))
        .expect("buf1");
    let pattern: Vec<f32> = (0..config.hidden_size)
        .map(|i| {
            f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 0.25
        })
        .collect();
    buf0.write_bytes(0, bytemuck::cast_slice(&pattern))
        .expect("write buf0");
    let hop_stage = sm
        .execute_device_hop(0, 1, buf0.as_ref(), buf1.as_ref(), expected_hop_bytes)
        .expect("execute_device_hop");
    assert_eq!(
        hop_stage,
        Stage::DeviceHop {
            from: 0,
            to: 1,
            bytes: expected_hop_bytes,
        }
    );
    let mut readback = vec![0.0f32; config.hidden_size];
    buf1.read_bytes(0, bytemuck::cast_slice_mut(&mut readback))
        .expect("read buf1");
    assert_eq!(readback, pattern);

    assert_remote_layer_range_split_parity(config.hidden_size, pattern);
}

fn assert_remote_layer_range_split_parity(hidden_size: usize, pattern: Vec<f32>) {
    // Verify RemoteLayerRangeRequest / execute_local_layer_range_forward across [0..2] + [2..4]
    // matches single-range [0..4].
    let apply_layer = |l: usize, _: usize, h: &mut [f32]| -> flm_common::Result<()> {
        for v in h.iter_mut() {
            *v = *v * 1.05
                + f32::from(match u16::try_from(l).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) * 0.1;
        }
        Ok(())
    };
    let req_full = RemoteLayerRangeRequest {
        start_layer: 0,
        end_layer: 4,
        seq_pos: 0,
        batch_tokens: 1,
        hidden_size,
        hidden_state: pattern.clone(),
        session_id: None,
        tokens: None,
        capture_speculative_snapshots: false,
    };
    let resp_full =
        execute_local_layer_range_forward(&req_full, 0, apply_layer).expect("resp_full");

    let req_part0 = RemoteLayerRangeRequest {
        start_layer: 0,
        end_layer: 2,
        seq_pos: 0,
        batch_tokens: 1,
        hidden_size,
        hidden_state: pattern,
        session_id: None,
        tokens: None,
        capture_speculative_snapshots: false,
    };
    let resp_part0 =
        execute_local_layer_range_forward(&req_part0, 0, apply_layer).expect("resp_part0");
    let req_part1 = RemoteLayerRangeRequest {
        start_layer: 2,
        end_layer: 4,
        seq_pos: 0,
        batch_tokens: 1,
        hidden_size,
        hidden_state: resp_part0.hidden_state,
        session_id: None,
        tokens: None,
        capture_speculative_snapshots: false,
    };
    let resp_part1 =
        execute_local_layer_range_forward(&req_part1, 1, apply_layer).expect("resp_part1");
    assert_eq!(resp_full.hidden_state, resp_part1.hidden_state);
}
