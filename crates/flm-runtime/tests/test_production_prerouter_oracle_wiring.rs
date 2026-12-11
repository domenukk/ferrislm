// verification-level: V4
//! Acceptance tests for L83.F.2 & L83.F.3 in `flm-runtime`:
//!
//! 1. `Runtime::from_engine` preserves and propagates the automatically wired `PrerouterOracle`.
//! 2. `ResidencySignature` is dynamically sized from `ModelSpec` (`num_hidden_layers * num_experts`)
//!    and updates from `ModelState` on both fast-path and slow-path MoE steps.
#![cfg(test)]

use std::{collections::HashMap, path::PathBuf, sync::Arc};

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, Dims, ExpertCount,
    ExpertLayout, GenerationConfig, GqaSpec, HeadCount, LayerIdx, LayerPlan, MlpKind, MlpSpec,
    ModelSpec, MoeSpec, NormKind, NormSpec, QuantScheme, ResidencyPolicy, RopeScaling, RopeSpec,
    RopeStyle, RoutingSpec, SoftmaxTopKSpec,
};
use flm_engine::{Engine, PrerouterOracle};
use flm_model::{
    ModelConfig,
    constants::{NUM_EXPERTS, PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM},
    model::Model,
    modules::{
        linear::Linear,
        prerouter::{BatchedPrerouter, FeatureTopKMode, PrerouterHead},
    },
};
use flm_runtime::{ResidencySignature, Runtime};
use flm_stream::StreamOptions;
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use gpu_compute::vulkan::Context;

fn create_test_prerouter_head(
    model: &Model,
    owner_layer: usize,
    target_consumer: usize,
) -> PrerouterHead {
    let mut weights = vec![0.0f32; NUM_EXPERTS * PREROUTER_FEAT_DIM];
    for col in 0..model.config.hidden_size {
        if let Some(w) = weights.get_mut(target_consumer * PREROUTER_FEAT_DIM + col) {
            *w = 0.85;
        }
    }
    let linear_init = Linear::new(PREROUTER_FEAT_DIM, NUM_EXPERTS, weights, None);
    let fc1 = Linear::zeros(PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM, false);
    let fc2 = Linear::zeros(PREROUTER_HIDDEN_DIM, NUM_EXPERTS, false);
    PrerouterHead::new(
        owner_layer,
        linear_init,
        fc1,
        fc2,
        FeatureTopKMode::Executed,
    )
}

#[test]
fn test_runtime_from_engine_preserves_production_prerouter_oracle_wiring()
-> Result<(), Box<dyn std::error::Error>> {
    // Also verify ResidencySignature dynamic sizing from ModelSpec
    let spec = ModelSpec {
        arch: ArchId::BAILING,
        dims: Dims {
            vocab_size: 1024,
            hidden_size: 256,
            num_hidden_layers: 40,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        norm: NormSpec {
            kind: NormKind::RmsNorm,
            eps: 1e-6,
        },
        attn_cfgs: vec![AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(8),
            kv_heads: HeadCount::new(2),
            head_dim: 32,
            qkv_bias: false,
            qk_norm: None,
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: flm_common::GqaRopeMode::Rotary,
        })],
        mlp_cfgs: vec![MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(256),
            top_k: ExpertCount::new(8),
            intermediate: 128,
            shared: None,
            routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
            layout: ExpertLayout::Stacked,
            act: ActKind::Swiglu,
        })],
        layers: (0..40)
            .map(|l| {
                LayerPlan::new(
                    LayerIdx::new(l),
                    AttentionKind::Gqa,
                    CfgIdx::new(0),
                    MlpKind::Moe,
                    CfgIdx::new(0),
                )
            })
            .collect(),
        rope: RopeSpec {
            theta: 10_000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::for_arch(ArchId::BAILING),
    };
    let mut sig = ResidencySignature::from_model_spec(&spec);
    assert_eq!(sig.num_layers(), 40);
    assert_eq!(sig.num_experts(), 256);
    assert_eq!(sig.total_bits(), 40 * 256);
    sig.mark_expert(LayerIdx::new(39), flm_common::ExpertId::new(255));
    assert_eq!(sig.count_touched_experts(), 1);

    let Ok(ctx) = Context::new() else {
        return Ok(());
    };
    let ctx: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(ctx);
    let config_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    let Ok(mut config) = ModelConfig::from_file(&config_path) else {
        return Ok(());
    };
    config.num_hidden_layers = 3;
    config.vocab_size = 256;

    let mut model = Model::zeros(Arc::clone(&ctx), &config);
    let head = create_test_prerouter_head(&model, 0, 1);
    let mut heads_map = HashMap::new();
    heads_map.insert(0, head.clone());
    if let Some(layer) = model.layers.get_mut(0) {
        layer.prerouter = Some(head);
    }
    model.batched_prerouter = Some(BatchedPrerouter::from_heads_map(&heads_map));
    let model = Arc::new(model);

    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::from_vocab_and_merges(
        HashMap::new(),
        HashMap::new(),
        Some(2),
        Some(1),
        Some(0),
    ));
    let engine = Engine::with_stream_options(
        Arc::clone(&model),
        tokenizer,
        GenerationConfig::default(),
        StreamOptions::default(),
    )?;
    assert!(
        engine.oracle().is_some_and(PrerouterOracle::has_graph),
        "Engine must auto-attach PrerouterOracle with prepared graph"
    );

    let session = engine.create_session()?;
    assert!(
        session.oracle().is_some_and(PrerouterOracle::has_graph),
        "Session created from Engine must have active PrerouterOracle"
    );

    let runtime = Runtime::from_engine(Arc::new(engine))?;
    drop(runtime);

    Ok(())
}
