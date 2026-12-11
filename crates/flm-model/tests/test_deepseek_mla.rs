// verification-level: V5
//! Tests for DeepSeek-V2 MLA multi-head latent attention layout, absence of `g_proj`,
//! and engine graph execution.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{ArchId, AttentionKind, AttentionSpec, CfgIdx, LayerIdx, LayerPlan, MlpKind};
use flm_model::{
    ModelConfig,
    arch::registry::ArchRegistry,
    constants::*,
    model::{AttentionModule, DecoderLayer, MlpModule, Model, ModelState},
    modules::{
        ProjBindings, QuantProjBindings,
        dense_mlp::DenseMlp,
        linear::QuantLinear,
        mla::{
            MlaAttention, MlaKvCache, MlaNormBindings, MlaProjBindings, MlaProjections,
            MlaRecordBindings, MlaRecordKernels, MlaRecordParams, MlaScratchBindings,
        },
        norm::RmsNorm,
    },
};
use flm_ops::registry::KernelRegistry;
use gpu_compute::vulkan::{Buffer, Context};

fn deepseek_v2_test_config() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["DeepseekV2ForCausalLM"],
        "model_type": "deepseek_v2",
        "hidden_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "q_lora_rank": 128,
        "kv_lora_rank": 128,
        "qk_nope_head_dim": 64,
        "qk_rope_head_dim": 32,
        "v_head_dim": 64,
        "intermediate_size": 2048,
        "n_routed_experts": 64,
        "num_experts_per_tok": 6,
        "vocab_size": 1024,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 4096
    })
}

#[test]
fn test_deepseek_v2_spec_resolution_mla() {
    let json = deepseek_v2_test_config();
    let arch = ArchRegistry::resolve(None, &json).expect("resolve deepseek");
    assert_eq!(arch.id(), ArchId::DEEPSEEK_V3);

    let spec = arch.spec(&json).expect("spec deepseek");
    assert_eq!(spec.dims.hidden_size, 1024);
    assert_eq!(spec.dims.num_hidden_layers, 2);

    for plan in &spec.layers {
        assert_eq!(plan.attention, AttentionKind::Mla);
        let cfg = spec.attn_cfgs.get(plan.attn_cfg.get()).expect("attn cfg");
        let AttentionSpec::Mla(mla) = cfg else {
            panic!("Expected MlaSpec");
        };
        assert_eq!(mla.q_lora_rank, 128);
        assert_eq!(mla.kv_lora_rank, 128);
        assert_eq!(mla.qk_nope_head_dim, 64);
        assert_eq!(mla.qk_rope_head_dim, 32);
        assert_eq!(mla.v_head_dim, 64);
        assert_eq!(mla.num_heads.get(), 8);
    }
}

fn make_dummy_quant(in_f: usize, out_f: usize) -> QuantLinear {
    QuantLinear::zeros(in_f, out_f)
}

fn create_deepseek_mla_module(
    hidden_size: usize,
    q_rank: usize,
    kv_rank: usize,
    qk_nope_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    num_heads: usize,
) -> MlaAttention {
    let q_dim = num_heads * (qk_nope_dim + qk_rope_head_dim);
    let kv_dim = kv_rank + qk_rope_head_dim;
    let v_dim = num_heads * v_head_dim;

    let p = MlaProjections {
        q_a_proj: make_dummy_quant(hidden_size, q_rank),
        q_a_layernorm: RmsNorm::unity(q_rank),
        q_b_proj: make_dummy_quant(q_rank, q_dim),
        kv_a_proj_with_mqa: make_dummy_quant(hidden_size, kv_dim),
        kv_a_layernorm: RmsNorm::unity(kv_rank),
        kv_b_proj: make_dummy_quant(kv_rank, num_heads * (qk_nope_dim + v_head_dim)),
        g_proj: None, // DeepSeek has NO head output gate (Trap T10 is Bailing-only)
        dense: make_dummy_quant(v_dim, hidden_size),
    };
    MlaAttention::new(p, flm_ops::kernels::rope::ROPE_THETA).expect("valid test MLA dimensions")
}

#[test]
fn test_deepseek_mla_attention_module_no_g_proj() {
    let hidden_size = 512;
    let q_rank = 64;
    let kv_rank = 64;
    let qk_nope_dim = 32;
    let qk_rope_head_dim = 16;
    let v_head_dim = 32;
    let num_heads = 4;

    let mla = create_deepseek_mla_module(
        hidden_size,
        q_rank,
        kv_rank,
        qk_nope_dim,
        qk_rope_head_dim,
        v_head_dim,
        num_heads,
    );

    assert!(mla.g_proj.is_none());
    assert_eq!(mla.num_heads, 4);
    assert_eq!(mla.q_a_proj.out_features, 64);
    assert_eq!(mla.kv_a_layernorm.dim, 64);
    assert_eq!(mla.qk_nope_head_dim, 32);
    assert_eq!(mla.qk_rope_head_dim, 16);
    assert_eq!(mla.v_head_dim, 32);
    assert_eq!(mla.qk_head_dim, 48);

    let in_x = vec![0.1f32; hidden_size];
    let mut cache = MlaKvCache::new();
    let mut out_y = vec![0.0f32; hidden_size];

    mla.forward(&in_x, 0, &mut cache, &mut out_y);
    assert_eq!(out_y.len(), hidden_size);
    assert!(out_y.iter().all(|x| x.is_finite()));
    assert_eq!(cache.len(), 1);
}

#[test]
fn test_deepseek_mla_dynamic_kv_cache() {
    let mut cache = MlaKvCache::new();
    assert_eq!(cache.len(), 0);

    let latent = vec![0.5f32; 128];
    let k_pe = vec![0.25f32; 32];
    cache.push(&latent, &k_pe);
    assert_eq!(cache.len(), 1);

    let entry = cache.entries.first().expect("entry 0");
    assert_eq!(entry.latent, latent);
    assert_eq!(entry.k_pe, k_pe);

    match Context::new() {
        Ok(ctx) => {
            let total_dim = 128 + 32;
            cache
                .allocate_device_with_dim(&ctx, 256, total_dim)
                .expect("allocate device cache");
            cache.sync_to_device().expect("sync to device");
            cache.sync_from_device(1).expect("sync from device");
        }
        Err(err) => {
            eprintln!("Vulkan device context unavailable: {err}");
        }
    }
}

fn alloc_quant_buffers(
    ctx: &Context,
    out_features: usize,
    in_features: usize,
) -> gpu_compute::vulkan::Result<(Buffer<u32>, Buffer<f32>, Buffer<f32>)> {
    let total = out_features * in_features;
    let w_q = ctx.storage::<u32>(total.div_ceil(NIBBLES_PER_U32))?;
    let scales = ctx.storage::<f32>(total.div_ceil(QUANT_GROUP_SIZE))?;
    let biases = ctx.storage::<f32>(total.div_ceil(QUANT_GROUP_SIZE))?;
    Ok((w_q, scales, biases))
}

#[test]
fn test_deepseek_mla_gpu_recording_without_g_proj() {
    let Ok(ctx) = Context::new() else {
        eprintln!("Vulkan device context required");
        return;
    };
    let ctx = Arc::new(ctx);
    let device: Arc<dyn gpu_compute::ComputeDevice> = ctx.clone();
    let reg = KernelRegistry::new(device).expect("KernelRegistry::new must succeed on Vulkan");

    let hidden_size = 256;
    let q_rank = 64;
    let kv_rank = 64;
    let qk_nope_dim = 32;
    let qk_rope_head_dim = 16;
    let v_head_dim = 32;
    let num_heads = 4;
    let q_dim = num_heads * (qk_nope_dim + qk_rope_head_dim);
    let kv_dim = kv_rank + qk_rope_head_dim;
    let v_dim = num_heads * v_head_dim;

    let mla = create_deepseek_mla_module(
        hidden_size,
        q_rank,
        kv_rank,
        qk_nope_dim,
        qk_rope_head_dim,
        v_head_dim,
        num_heads,
    );

    let in_x = ctx.storage::<f32>(hidden_size).expect("in_x");
    let q_a_buf = ctx.storage::<f32>(q_rank).expect("q_a_buf");
    let q_norm_buf = ctx.storage::<f32>(q_rank).expect("q_norm_buf");
    let q_full_buf = ctx.storage::<f32>(q_dim).expect("q_full_buf");
    let kv_a_buf = ctx.storage::<f32>(kv_dim).expect("kv_a_buf");
    let kv_cache = ctx.storage::<f32>(128 * kv_dim).expect("kv_cache");
    let kv_b_weights = ctx
        .storage::<f32>(kv_rank * (num_heads * (qk_nope_dim + v_head_dim)))
        .expect("kv_b");
    let attn_out_buf = ctx.storage::<f32>(v_dim).expect("attn_out_buf");
    let out_y = ctx.storage::<f32>(hidden_size).expect("out_y");

    let (q_down_w_q, q_down_scales, q_down_biases) =
        alloc_quant_buffers(&ctx, q_rank, hidden_size).expect("q_a");
    let (q_up_w_q, q_up_scales, q_up_biases) =
        alloc_quant_buffers(&ctx, q_dim, q_rank).expect("q_b");
    let (kv_down_w_q, kv_down_scales, kv_down_biases) =
        alloc_quant_buffers(&ctx, kv_dim, hidden_size).expect("kv_a");
    let (dense_w_q, dense_scales, dense_biases) =
        alloc_quant_buffers(&ctx, hidden_size, v_dim).expect("dense");
    let q_a_norm_weight = ctx.storage::<f32>(q_rank).expect("q_a_norm");
    let kv_a_norm_weight = ctx.storage::<f32>(kv_rank).expect("kv_a_norm");

    let bindings = MlaRecordBindings {
        in_x: &in_x,
        out_y: &out_y,
        proj: MlaProjBindings {
            q_a: QuantProjBindings::separate_f32(&q_down_w_q, &q_down_scales, &q_down_biases),
            q_b: ProjBindings::base(QuantProjBindings::separate_f32(
                &q_up_w_q,
                &q_up_scales,
                &q_up_biases,
            )),
            kv_a: QuantProjBindings::separate_f32(&kv_down_w_q, &kv_down_scales, &kv_down_biases),
            dense: ProjBindings::base(QuantProjBindings::separate_f32(
                &dense_w_q,
                &dense_scales,
                &dense_biases,
            )),
            head_gate: None, // DeepSeek has no g_proj
        },
        norms: MlaNormBindings {
            q_a: &q_a_norm_weight,
            kv_a: &kv_a_norm_weight,
        },
        scratch: MlaScratchBindings {
            q_a: &q_a_buf,
            q_normed: &q_norm_buf,
            q_full: &q_full_buf,
            kv_a: &kv_a_buf,
            attn_out: &attn_out_buf,
            splitk: None,
            expanded_kv: None,
        },
        kv_cache: &kv_cache,
        kv_b_weights: Some(&kv_b_weights),
        lora_scratch: None,
    };

    let kernels = MlaRecordKernels::from(&reg);

    let params = MlaRecordParams { pos: 0, seq_len: 1 };
    let device_cmd: Arc<dyn gpu_compute::ComputeDevice> = ctx;
    let mut cmd = gpu_compute::CommandStream::recording(device_cmd).expect("cmd list");
    let record_res = mla.record(&mut cmd, &kernels, &bindings, params);
    assert!(record_res.is_ok(), "MLA recording failed: {record_res:?}");
}

#[test]
fn test_deepseek_mla_end_to_end_forward() {
    let Ok(c) = Context::new() else {
        eprintln!("Vulkan device context required");
        return;
    };
    let ctx = Arc::new(c);

    let hidden_size = 256;
    let q_rank = 64;
    let kv_rank = 64;
    let qk_nope_dim = 32;
    let qk_rope_head_dim = 16;
    let v_head_dim = 32;
    let num_heads = 4;
    let intermediate = 512;
    let vocab_size = 128;
    let num_layers = 2;

    let mut plans = Vec::new();
    let mut layers = Vec::new();

    for l in 0..num_layers {
        let plan = LayerPlan {
            layer_idx: LayerIdx::new(l),
            attention: AttentionKind::Mla,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        };
        plans.push(plan);

        let mla = create_deepseek_mla_module(
            hidden_size,
            q_rank,
            kv_rank,
            qk_nope_dim,
            qk_rope_head_dim,
            v_head_dim,
            num_heads,
        );

        let dense_mlp = DenseMlp::new(
            make_dummy_quant(hidden_size, intermediate),
            make_dummy_quant(hidden_size, intermediate),
            make_dummy_quant(intermediate, hidden_size),
        );

        layers.push(DecoderLayer {
            layer_idx: LayerIdx::new(l),
            plan,
            input_layernorm: RmsNorm::unity(hidden_size),
            post_self_attn_layernorm: None,
            attention: AttentionModule::Mla(mla),
            post_attention_layernorm: RmsNorm::unity(hidden_size),
            post_feedforward_layernorm: None,
            mlp: MlpModule::Dense(Box::new(dense_mlp)),
            prerouter: None,
        });
    }

    let config_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/edge0-8b/config.json");
    let mut config = ModelConfig::from_file(&config_path).expect("Parse base config");
    config.hidden_size = hidden_size;
    config.num_hidden_layers = num_layers;
    config.num_attention_heads = num_heads;
    config.intermediate_size = intermediate;
    config.vocab_size = vocab_size;

    let word_embeddings = make_dummy_quant(hidden_size, vocab_size);
    let norm = RmsNorm::unity(hidden_size);
    let lm_head = make_dummy_quant(hidden_size, vocab_size);

    let model = Model::new(ctx, config, plans, word_embeddings, layers, norm, lm_head);

    let mut state = ModelState::from_plans(&model.plans);
    let tokens = [7u32, 13u32];
    let mut logits = vec![0.0f32; vocab_size];

    let res = model.forward(&tokens, &mut state, &mut logits);
    assert!(res.is_ok(), "DeepSeek MLA model forward failed: {res:?}");
    assert_eq!(logits.len(), vocab_size);
    assert!(logits.iter().all(|x| !x.is_nan()));
}
