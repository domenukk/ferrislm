// verification-level: V5
//! Session state memory accounting tests for `L76.F.5` (`FLM-RT-2`).
//!
//! Verifies that `SpecV1::recurrent_state_bytes` (`crates/flm-common/src/spec/mod.rs`) and
//! `flm-runtime`'s `KDA_CONV_STATE_BYTES` (`18 * 3 * 2048 * (4 - 1) * 4 = 1,327,104` bytes),
//! `kda_conv_state_bytes_for_spec`, `ESTIMATED_SESSION_STATE_BYTES` (`20,201,472` bytes), and
//! `ESTIMATED_WARM_STATE_BYTES` (`10,764,288` bytes) agree byte-for-byte on `edge0-8b`
//! (`KDA_CONV_STATE_FRAMES = KDA_CONV_KERNEL_SIZE - 1 = 3` frames).
#![cfg(test)]

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, Dims, ExpertCount,
    ExpertLayout, HeadCount, LayerIdx, LayerPlan, MlpKind, MlpSpec, ModelSpec, MoeSpec, NormKind,
    NormSpec, QuantScheme, ResidencyPolicy, RopeScaling, RopeSpec, RopeStyle, RoutingSpec,
    SharedExpertSpec, SoftmaxTopKSpec,
    spec::{KdaSpec, MlaSpec},
};
use flm_runtime::config::{
    ESTIMATED_SESSION_STATE_BYTES, ESTIMATED_WARM_STATE_BYTES, KDA_CONV_STATE_BYTES,
    KDA_RECURRENT_BYTES_PER_ELEM, KDA_RECURRENT_HEAD_DIM, KDA_RECURRENT_HEADS,
    KDA_RECURRENT_LAYERS, KDA_RECURRENT_STATE_BYTES, KDA_RECURRENT_WARM_BYTES,
    kda_conv_state_bytes_for_spec, kda_recurrent_state_bytes_for_spec,
};

const EDGE0_CONV_PROJECTIONS: usize = 3;
const EDGE0_CONV_DIM: usize = 2048;
const EDGE0_SHORT_CONV_KERNEL_SIZE: usize = 4;
const EDGE0_CONV_STATE_FRAMES: usize = EDGE0_SHORT_CONV_KERNEL_SIZE - 1;
const EXPECTED_LAYER_CONV_BYTES: usize = EDGE0_CONV_PROJECTIONS
    * EDGE0_CONV_DIM
    * EDGE0_CONV_STATE_FRAMES
    * KDA_RECURRENT_BYTES_PER_ELEM;
const EXPECTED_SESSION_CONV_BYTES: usize = KDA_RECURRENT_LAYERS * EXPECTED_LAYER_CONV_BYTES;
const EXPECTED_HOT_SESSION_BYTES: usize = KDA_RECURRENT_STATE_BYTES + EXPECTED_SESSION_CONV_BYTES;
const EXPECTED_WARM_SESSION_BYTES: usize = KDA_RECURRENT_WARM_BYTES + EXPECTED_SESSION_CONV_BYTES;

fn build_edge0_8b_kda_spec() -> KdaSpec {
    KdaSpec {
        num_heads: HeadCount::new(KDA_RECURRENT_HEADS),
        head_dim: KDA_RECURRENT_HEAD_DIM,
        conv_kernel_size: EDGE0_SHORT_CONV_KERNEL_SIZE,
        conv_dim: EDGE0_CONV_DIM,
    }
}

fn build_edge0_8b_model_spec() -> ModelSpec {
    let kda = build_edge0_8b_kda_spec();
    let mla = MlaSpec {
        num_heads: HeadCount::new(16),
        kv_lora_rank: 512,
        q_lora_rank: 1536,
        qk_nope_head_dim: 128,
        qk_rope_head_dim: 64,
        v_head_dim: 128,
    };
    let mut layers = Vec::with_capacity(24);
    for idx in 0..24 {
        let (attn, attn_cfg) = if (idx + 1) % 4 == 0 {
            (AttentionKind::Mla, CfgIdx::new(1))
        } else {
            (AttentionKind::Kda, CfgIdx::new(0))
        };
        layers.push(LayerPlan::new(
            LayerIdx::new(idx),
            attn,
            attn_cfg,
            MlpKind::Moe,
            CfgIdx::new(0),
        ));
    }
    ModelSpec {
        arch: ArchId::BAILING,
        dims: Dims {
            vocab_size: 157_184,
            hidden_size: 2048,
            num_hidden_layers: 24,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        norm: NormSpec {
            kind: NormKind::RmsNorm,
            eps: 1e-6,
        },
        attn_cfgs: vec![AttentionSpec::Kda(kda), AttentionSpec::Mla(mla)],
        mlp_cfgs: vec![MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(256),
            top_k: ExpertCount::new(8),
            intermediate: 512,
            shared: Some(SharedExpertSpec {
                intermediate: 512,
                gated: true,
            }),
            routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
            layout: ExpertLayout::Stacked,
            act: ActKind::Swiglu,
        })],
        layers,
        rope: RopeSpec {
            theta: 10_000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::for_arch(ArchId::BAILING),
    }
}

#[test]
fn test_kda_conv_state_bytes_reconciled_and_matches_spec_v1_recurrent_state_bytes() {
    assert_eq!(
        EXPECTED_LAYER_CONV_BYTES, 73_728,
        "1 layer of 3 * 2048 * (4 - 1) frames * 4 bytes must equal 73,728 bytes"
    );
    assert_eq!(
        EXPECTED_SESSION_CONV_BYTES, 1_327_104,
        "18 KDA layers * 73,728 bytes must equal 1,327,104 bytes"
    );
    assert_eq!(
        KDA_CONV_STATE_BYTES, EXPECTED_SESSION_CONV_BYTES,
        "KDA_CONV_STATE_BYTES must equal 1,327,104 bytes (3 causal history frames)"
    );
    assert_eq!(
        ESTIMATED_SESSION_STATE_BYTES, 20_201_472,
        "ESTIMATED_SESSION_STATE_BYTES must equal 18,874,368 + 1,327,104 = 20,201,472 bytes"
    );
    assert_eq!(ESTIMATED_SESSION_STATE_BYTES, EXPECTED_HOT_SESSION_BYTES);
    assert_eq!(
        ESTIMATED_WARM_STATE_BYTES, EXPECTED_WARM_SESSION_BYTES,
        "ESTIMATED_WARM_STATE_BYTES must equal 9,437,184 + 1,327,104 = 10,764,288 bytes"
    );

    let kda_spec = build_edge0_8b_kda_spec();
    let layer_recurrent_bytes = kda_recurrent_state_bytes_for_spec(&kda_spec);
    let layer_conv_bytes = kda_conv_state_bytes_for_spec(&kda_spec);
    assert_eq!(
        layer_recurrent_bytes * KDA_RECURRENT_LAYERS,
        KDA_RECURRENT_STATE_BYTES
    );
    assert_eq!(
        layer_conv_bytes, EXPECTED_LAYER_CONV_BYTES,
        "kda_conv_state_bytes_for_spec must use conv_kernel_size - 1 = 3 frames"
    );
    assert_eq!(
        layer_conv_bytes * KDA_RECURRENT_LAYERS,
        KDA_CONV_STATE_BYTES
    );

    let spec = build_edge0_8b_model_spec();
    assert_eq!(
        spec.recurrent_state_bytes(),
        20_201_472,
        "SpecV1::recurrent_state_bytes() on edge0-8b must equal 20,201,472 bytes"
    );
    assert_eq!(
        spec.recurrent_state_bytes(),
        ESTIMATED_SESSION_STATE_BYTES,
        "flm-common SpecV1::recurrent_state_bytes() and flm-runtime ESTIMATED_SESSION_STATE_BYTES must agree byte-for-byte"
    );
}
