//! Unit tests for `GigaChat-4` detection, config validation, `ModelSpec`, and tensor naming.

use flm_common::{
    ActKind, AttentionKind, AttentionSpec, MlpKind, MlpSpec, QuantScheme, RopeScaling, RopeStyle,
    RoutingSpec, sampling::f64_to_f32_lossy,
};
use serde_json::{Value, json};

use super::{
    ARCH_ID_GIGACHAT4, GIGACHAT4_NAMER, GigaChat4Arch, GigaChat4NormSite, MODEL_TYPE_GIGACHAT4,
    parse_gigachat4_config,
};
use crate::{
    arch::{
        namer::{TensorNamer, TensorRole, WeightPart},
        registry::{ArchError, ArchRegistry, Architecture, Confidence, Detection},
    },
    modules::mla::DsaSpec,
};

const FIXTURE: &str = r#"{
  "architectures": ["GigaChat4ForCausalLM"],
  "model_type": "gigachat4",
  "dtype": "bfloat16",
  "hidden_act": "silu",
  "hidden_size": 2560,
  "vocab_size": 128256,
  "num_hidden_layers": 32,
  "max_position_embeddings": 1048576,
  "intermediate_size": 8192,
  "moe_intermediate_size": 768,
  "first_k_dense_replace": 1,
  "n_routed_experts": 192,
  "n_shared_experts": 1,
  "num_experts_per_tok": 8,
  "routed_scaling_factor": 2.5,
  "norm_topk_prob": true,
  "n_group": 1,
  "topk_group": 1,
  "num_attention_heads": 32,
  "num_key_value_heads": 32,
  "q_lora_rank": 1536,
  "kv_lora_rank": 512,
  "qk_nope_head_dim": 128,
  "qk_rope_head_dim": 64,
  "v_head_dim": 128,
  "rope_theta": 100000.0,
  "rope_interleave": true,
  "rope_scaling": {
    "factor": 32.0,
    "beta_fast": 32,
    "beta_slow": 1,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
    "original_max_position_embeddings": 32768,
    "type": "yarn"
  },
  "use_mla_scaling_factor": true,
  "gated_attention": true,
  "full_attention_layers": [3, 7, 11, 15, 19, 23, 27, 31],
  "dense_attention_layers": [],
  "norm_type": "GatedNorm",
  "layernorm_type": "pre_post",
  "layernorm_gating_weight": 2.0,
  "rms_norm_eps": 1e-6,
  "linear_attention_type": "GigaChat4GatedDeltaNet",
  "linear_gating_type": "gated_rmsnorm_sigmoid",
  "linear_use_short_conv": true,
  "linear_num_key_heads": 16,
  "linear_num_value_heads": 32,
  "linear_key_head_dim": 128,
  "linear_value_head_dim": 128,
  "linear_conv_kernel_dim": 4,
  "linear_sigmoid_gate_scale": 2.0,
  "linear_attn_o_norm_eps": 1e-6,
  "swiglu_limit": 10.0,
  "final_logit_softcapping": 30.0,
  "index_n_heads": 64,
  "index_head_dim": 128,
  "index_topk": 2048,
  "use_shared_expert_sigmoid": false,
  "tie_word_embeddings": false,
  "quantization": { "group_size": 64, "bits": 4, "mode": "affine" }
}"#;

fn sample() -> Value {
    serde_json::from_str(FIXTURE).expect("valid fixture")
}

#[test]
fn test_gigachat4_detect_spec_and_scaling() {
    let raw = sample();
    let exact = Detection::Claim(Confidence::Exact);
    let by_mt = json!({"model_type": "gigachat4"});
    let by_ar = json!({"architectures": ["GigaChat4ForCausalLM"]});
    for p in [&raw, &by_mt, &by_ar] {
        assert_eq!(GigaChat4Arch.detect(p), exact);
    }
    let res = ArchRegistry::resolve(None, &raw).expect("resolve");
    assert_eq!(res.id(), ARCH_ID_GIGACHAT4);
    assert_eq!(res.gguf_arch(), MODEL_TYPE_GIGACHAT4);

    let cfg = parse_gigachat4_config(&raw).expect("parse");
    let full = vec![3, 7, 11, 15, 19, 23, 27, 31];
    assert_eq!(cfg.full_attention_layers, full);
    assert_eq!(cfg.q_lora_rank, Some(1536));
    assert_eq!(cfg.final_logit_softcapping, Some(30.0));
    assert_eq!(cfg.dsa_spec(), Some(DsaSpec::new(64, 128, 2048)));
    assert!(!cfg.is_full_attention_layer(0) && cfg.is_full_attention_layer(3));
    assert!(!cfg.is_dsa_layer(0) && cfg.is_dsa_layer(3));
    let m = 0.1_f64 * 32.0_f64.ln() + 1.0_f64;
    let aq = f64_to_f32_lossy((2560.0_f64 / 1536.0).sqrt(), 0.0);
    let akv = f64_to_f32_lossy((2560.0_f64 / 512.0).sqrt(), 0.0);
    let sc = f64_to_f32_lossy(m * m / 192.0_f64.sqrt(), 0.0);
    assert!((cfg.alpha_q() - aq).abs() < 1e-6 && (cfg.alpha_kv() - akv).abs() < 1e-6);
    assert!((cfg.mla_softmax_scale() - sc).abs() < 1e-6);

    let spec = GigaChat4Arch.spec(&raw).expect("spec");
    let (mut mla, mut kda, mut moe_n) = (Vec::new(), 0usize, 0usize);
    for p in &spec.layers {
        if p.attention == AttentionKind::Mla {
            mla.push(p.layer_idx.get());
        } else {
            kda += 1;
        }
        moe_n += usize::from(p.mlp == MlpKind::Moe);
    }
    assert_eq!(
        (spec.arch, spec.layers.len(), kda),
        (ARCH_ID_GIGACHAT4, 32, 24)
    );
    assert_eq!((moe_n, spec.layers[0].mlp, mla), (31, MlpKind::Dense, full));
    assert!(matches!(spec.attn_cfgs[0], AttentionSpec::Mla(_)));
    let AttentionSpec::Kda(kd) = &spec.attn_cfgs[1] else {
        panic!("KDA")
    };
    assert_eq!(
        (
            kd.num_heads.get(),
            kd.head_dim,
            kd.conv_kernel_size,
            kd.conv_dim
        ),
        (32, 128, 4, 8192)
    );
    let MlpSpec::Moe(moe) = &spec.mlp_cfgs[0] else {
        panic!("MoE")
    };
    let RoutingSpec::SigmoidGroupTopK(g) = &moe.routing else {
        panic!("routing")
    };
    assert_eq!(
        (moe.n_routed.get(), moe.top_k.get(), moe.intermediate),
        (192, 8, 768)
    );
    assert_eq!(
        moe.shared.as_ref().map(|s| (s.intermediate, s.gated)),
        Some((768, false))
    );
    assert_eq!(
        (g.n_group, g.topk_group, g.expert_bias, g.norm_topk),
        (1, 1, true, true)
    );
    assert!((g.scaling - 2.5).abs() < 1e-6);
    let MlpSpec::Dense(dn) = &spec.mlp_cfgs[1] else {
        panic!("Dense")
    };
    assert_eq!((dn.intermediate, dn.act), (8192, ActKind::Silu));
    assert_eq!(spec.rope.style, RopeStyle::Interleaved);
    assert_eq!(spec.quant, QuantScheme::Affine4Bit { group_size: 64 });
    assert!(matches!(
        spec.rope.scaling,
        RopeScaling::Yarn {
            original_max_position_embeddings: 32_768,
            ..
        }
    ));
}

#[test]
fn test_gigachat4_namer_and_rejections() {
    let (nm, wt, sc, bi) = (
        &GIGACHAT4_NAMER,
        WeightPart::Weight,
        WeightPart::Scales,
        WeightPart::Biases,
    );
    let cr = |r, p, s| assert_eq!(nm.name(r, p).map(|t| t.0).as_deref(), Some(s));
    cr(
        TensorRole::KdaQkvProj(0),
        wt,
        "model.layers.0.self_attn.in_proj_qkvz.weight",
    );
    cr(
        TensorRole::KdaBProj(0),
        sc,
        "model.layers.0.self_attn.in_proj_ba.scales",
    );
    cr(
        TensorRole::MlaGProj(3),
        wt,
        "model.layers.3.self_attn.gate_proj.weight",
    );
    cr(
        TensorRole::MoeExpertBias(1),
        wt,
        "model.layers.1.mlp.gate.e_score_correction_bias",
    );
    let [w, up, dn] = nm.gated_norm_names(GigaChat4NormSite::PostSelfAttnLayernorm(3));
    assert_eq!(
        nm.embed_q_name(3, wt).as_str(),
        "model.layers.3.self_attn.embed_q.weight"
    );
    assert_eq!(
        nm.unembed_out_name(3, bi).as_str(),
        "model.layers.3.self_attn.unembed_out.biases"
    );
    let pa = "model.layers.3.post_self_attn_layernorm";
    assert_eq!(
        nm.post_self_attn_layernorm_name(3).as_str(),
        format!("{pa}.weight")
    );
    assert_eq!(
        nm.post_feedforward_layernorm_name(3).as_str(),
        "model.layers.3.post_feedforward_layernorm.weight"
    );
    assert_eq!(w.as_str(), format!("{pa}.weight"));
    assert_eq!(up.as_str(), format!("{pa}.gate_up_projection.weight"));
    assert_eq!(dn.as_str(), format!("{pa}.gate_down_projection.weight"));
    let bad_vars = [
        ("norm_type", json!("RMSNorm")),
        ("layernorm_type", json!("pre")),
        ("linear_attention_type", json!("Other")),
        ("linear_attention_type", json!(null)),
        ("linear_gating_type", json!("gated_rmsnorm")),
        ("n_group", json!(8)),
        ("topk_group", json!(4)),
        ("use_shared_expert_sigmoid", json!(true)),
        ("tie_word_embeddings", json!(true)),
        ("rope_interleave", json!(false)),
        ("attention_bias", json!(true)),
        ("num_krope_heads", json!(2)),
        ("indexer_rotate_activation_enabled", json!(true)),
        ("q_lora_rank", json!(null)),
        ("linear_key_head_dim", json!(64)),
        ("hc_mult", json!(4)),
        ("mhc", json!({"streams": 4})),
    ];
    for (field, val) in bad_vars {
        let mut cfg = sample();
        cfg[field] = val;
        let e = parse_gigachat4_config(&cfg).expect_err(field);
        assert!(matches!(e, ArchError::UnsupportedFeature { ref feature, .. } if feature == field));
    }
    for bad in [json!([]), json!([3, 32]), json!([3, 3])] {
        let mut cfg = sample();
        cfg["full_attention_layers"] = bad;
        assert!(matches!(
            parse_gigachat4_config(&cfg),
            Err(ArchError::ParseError { .. })
        ));
    }
    let unk = json!({
        "architectures": ["UnknownForCausalLM"],
        "model_type": "unknown",
        "norm_type": "GatedNorm"
    });
    let e = ArchRegistry::resolve(None, &unk).expect_err("reject unknown GatedNorm");
    assert!(
        matches!(e, ArchError::UnsupportedFeature { ref feature, .. } if feature == "norm_type")
    );
}
