// verification-level: V5
//! Test for Qwen 3.6 35B streamed execution.
#![cfg(test)]

use std::sync::Arc;

use flm_common::spec::{MlpSpec, RoutingSpec};
use flm_model::{
    ModelConfig,
    arch::registry::ArchRegistry,
    loader::make_dummy_model,
    model::{ModelState, graph_weights::GraphWeights, record::params::ForwardParams},
};
use flm_ops::registry::KernelRegistry;
use gpu_compute::vulkan::Context;
use serde_json::json;

#[test]
fn test_qwen36_35b_streamed_execution() {
    let Ok(c) = Context::new() else {
        eprintln!("Skipping no vulkan");
        return;
    };
    let ctx = Arc::new(c);

    let hidden_size = 64;
    let intermediate_size = 128;
    let head_dim = 32;
    let num_experts = 256;
    let num_hidden_layers = 40;
    let vocab_size = 256;

    let max_position_embeddings = 32_768;

    let config_json = json!({
        "architectures": ["Qwen3_6_35B"],
        "model_type": "qwen3_6_35b",
        "hidden_size": hidden_size,
        "num_hidden_layers": num_hidden_layers,
        "vocab_size": vocab_size,
        "max_position_embeddings": max_position_embeddings,
        "intermediate_size": intermediate_size,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": false,
        "hidden_act": "silu",
        "num_experts": num_experts,
        "n_routed_experts": num_experts,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": intermediate_size,
        "shared_expert_intermediate_size": intermediate_size,
        "norm_topk_prob": true,
        "qk_norm": true,
        "use_qkv_bias": false
    });

    let adapter = ArchRegistry::resolve(None, &config_json).unwrap();
    assert_eq!(adapter.id(), flm_common::ArchId::QWEN36_35B);

    let spec = adapter.spec(&config_json).expect("Failed to parse spec");

    assert_eq!(spec.dims.num_hidden_layers, 40);
    assert_eq!(spec.n_routed(), 256);
    assert_eq!(spec.quirks.hidden_clip, Some(1000.0));

    let MlpSpec::Moe(moe) = &spec.mlp_cfgs[0] else {
        panic!("Expected MOE MLP");
    };
    assert_eq!(
        moe.routing,
        RoutingSpec::SoftmaxTopK(Box::new(flm_common::SoftmaxTopKSpec { norm_topk: true }))
    );
    assert_eq!(moe.n_routed.get(), 256);
    assert_eq!(moe.top_k.get(), 4);

    let config = ModelConfig::from_spec(&spec);
    let model = make_dummy_model(ctx.clone(), &config);

    let device: Arc<dyn gpu_compute::ComputeDevice> = ctx.clone();
    let kernels = KernelRegistry::new(device).expect("Kernels initialized");
    let mut state = ModelState::for_model(&model);
    state
        .allocate_device(ctx.as_ref(), 1)
        .expect("State allocate");

    let h_buf =
        gpu_compute::TypedBuffer::<f32>::storage_from(ctx.as_ref(), &vec![2.0; hidden_size])
            .unwrap();
    let arena = gpu_compute::TypedBuffer::<u32>::storage(ctx.as_ref(), 1024 * 1024 * 10).unwrap(); // 40MB
    let out_logits = gpu_compute::TypedBuffer::<f32>::storage(ctx.as_ref(), vocab_size).unwrap();
    let clip_counter = gpu_compute::TypedBuffer::<u32>::storage_from(ctx.as_ref(), &[0]).unwrap();

    let weights = GraphWeights::upload(&model).expect("Upload dummy weights");

    let params = ForwardParams {
        kernels: &kernels,
        weights: &weights,
        state: &state,
        h_buf: &h_buf,
        arena: &arena,
        region_pool: None,
        out_logits: &out_logits,
        hidden_clip: model.hidden_clip, // Some(1000.0)
        clip_counter_buf: Some(&clip_counter),
        out_token_id: None,
        slot_pool: None, // No active streamed experts loaded so it'll just use 0 padding
        profiler: None,
        taps: None,
    };

    let device_cmd: Arc<dyn gpu_compute::ComputeDevice> = ctx;
    let mut cmd = gpu_compute::CommandStream::recording(device_cmd).unwrap();
    model.record_forward(&mut cmd, &params).unwrap();
    cmd.submit_and_wait().unwrap();

    let mut logits = vec![0.0f32; vocab_size];
    out_logits.read_into(&mut logits).unwrap();

    let mut cl = vec![0u32; 1];
    clip_counter.read_into(&mut cl).unwrap();
    // It should have executed and output should be finite
    for (i, &l) in logits.iter().enumerate() {
        assert!(l.is_finite(), "Logit {i} is not finite: {l}");
    }
}
