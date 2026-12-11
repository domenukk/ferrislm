// verification-level: V5
#![forbid(unsafe_code)]
//! Track L208.C integration & Gate R behavioral tests covering:
//! 1. Real `LiquidAI/LFM3` GGUF (`d1-Omni-2B-Q8_0.gguf`) loading + coherent `"Paris"` decode
//! 2. Hermetic synthetic `LFM3` GGUF Gate R (`shortconv` + `attn_gate` + `rope_freqs` + sandwich norms)
//! 3. Per-layer mixed `rope_parameters` (`Aion-1.0`), heterogeneous SWA/`head_dim`/`kv_heads` (`InfiX-V1`),
//!    sparse `indexed_attention` (`Kolibri-1.1`), negative-eigenvalue split-conv GDN (`OLMicro`)
//! 4. `Flung`, `NEOChatModel`, `Qwen3-TTS` + 15-codebook `code_predictor`, `UltravoxModel`, `Unlimited-SVG`
//! 5. End-to-end `GenericLoopedSchedule` wired into `Model` (`Varloop`/`Ouro` + `SenseNova-Loop`) +
//!    complete `Model::has_bonsai_ternary_weights()` across MoE experts & all GQA/KDA/MLA/DSv4 projections.
#![cfg(test)]

use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

use flm_common::{ArchId, AttentionKind, DType, MlpKind, Shape};
use flm_model::{
    ArchRegistry, AttentionModule, LoadOptions, MlpModule, Model, ModelState, QuantLinear,
    load_model_from_sources_with_arch,
    model::{ArchRuntimeExt, DeepSeekV4AttnLayer, DeepSeekV4OProjDown, DeepSeekV4OutputProj},
    modules::{
        linear::{BonsaiRawBytes, BonsaiTernaryMat, RepackedTiles},
        mla::{MlaAttention, MlaProjections},
        norm::RmsNorm,
    },
};
use flm_safetensors::{
    DeclaredTensor, GgufMappedStore, GgufMetadataValue as MV, GgufTensorType as GT, SafeTensors,
    SafeTensorsWriter, build_gguf_v3_bytes,
};
use flm_tokenizer::load_tokenizer_from_gguf_file;
use gpu_compute::ComputeDevice;
use serde_json::Value;

type TestResult = Result<(), Box<dyn std::error::Error>>;
type TensorEntry = (String, DType, Vec<usize>, Vec<u8>);
type GgufBuf = Vec<(String, Vec<u64>, Vec<u8>)>;

const ENV_LFM3_GGUF_PATH: &str = "FLM_LFM3_GGUF_PATH";
const ENV_QWEN3_TTS_CFG_PATH: &str = "FLM_QWEN3_TTS_CONFIG_PATH";
const ENV_L208_ASSETS_DIR: &str = "FLM_L208_ASSETS_DIR";
const DEFAULT_STAGED_LFM3_REL: &str = "d1_omni_2b/d1-Omni-2B-Q8_0.gguf";
const DEFAULT_STAGED_QWEN3_TTS_REL: &str = "qwen3_tts_0b6/config.json";
const PROMPT_COMPLETION: &str = "The capital of France is";
const PROMPT_CHAT: &str = "<|startoftext|><|im_start|>user\nWhat is the capital of France? Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n";
const MAX_DECODE_TOKENS: usize = 48;
const MUTATION_MIN_DIFF: f32 = 1.0e-4;

fn cpu_device() -> Arc<dyn ComputeDevice> {
    Arc::new(flm_ops::CpuDevice::new())
}

fn resolve_staged_path(env_key: &str, default_rel: &str) -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os(env_key) {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(root) = std::env::var_os(ENV_L208_ASSETS_DIR) {
        let p = PathBuf::from(root).join(default_rel);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let ph = u16::try_from((i.wrapping_mul(19).wrapping_add(seed.wrapping_mul(37))) % 97)
                .expect("phase fits u16");
            (f32::from(ph) * 0.17_f32).sin() * scale
        })
        .collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(2));
    for &v in vals {
        out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(4));
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn p_bf16(e: &mut Vec<TensorEntry>, name: impl Into<String>, sh: &[usize], seed: usize, sc: f32) {
    let n: usize = sh.iter().product();
    e.push((
        name.into(),
        DType::BF16,
        sh.to_vec(),
        bf16_bytes(&det_f32(n, seed, sc)),
    ));
}

fn p_const(e: &mut Vec<TensorEntry>, name: impl Into<String>, sh: &[usize], val: f32) {
    let n: usize = sh.iter().product();
    e.push((
        name.into(),
        DType::BF16,
        sh.to_vec(),
        bf16_bytes(&vec![val; n]),
    ));
}

fn p_f32(e: &mut Vec<TensorEntry>, name: impl Into<String>, sh: &[usize], vals: &[f32]) {
    e.push((name.into(), DType::F32, sh.to_vec(), f32_bytes(vals)));
}

fn p_trunk(e: &mut Vec<TensorEntry>, prefix: &str, head: &str, v: usize, h: usize, h_seed: usize) {
    p_bf16(e, format!("{prefix}embed_tokens.weight"), &[v, h], 1, 0.35);
    p_const(e, format!("{prefix}norm.weight"), &[h], 1.0);
    p_bf16(e, format!("{head}.weight"), &[v, h], h_seed, 0.25);
}

fn p_gqa(
    e: &mut Vec<TensorEntry>,
    lp: &str,
    (h, q, kv, inter): (usize, usize, usize, usize),
    qk: Option<usize>,
    s: usize,
) {
    p_const(e, format!("{lp}.input_layernorm.weight"), &[h], 1.0);
    p_const(
        e,
        format!("{lp}.post_attention_layernorm.weight"),
        &[h],
        1.0,
    );
    for (suf, sh, off, sc) in [
        ("self_attn.q_proj", [q, h], 1, 0.2),
        ("self_attn.k_proj", [kv, h], 2, 0.2),
        ("self_attn.v_proj", [kv, h], 3, 0.2),
        ("self_attn.o_proj", [h, q], 4, 0.2),
        ("mlp.gate_proj", [inter, h], 5, 0.15),
        ("mlp.up_proj", [inter, h], 6, 0.15),
        ("mlp.down_proj", [h, inter], 7, 0.15),
    ] {
        p_bf16(e, format!("{lp}.{suf}.weight"), &sh, s + off, sc);
    }
    if let Some(hd) = qk {
        p_const(e, format!("{lp}.self_attn.q_norm.weight"), &[hd], 1.0);
        p_const(e, format!("{lp}.self_attn.k_norm.weight"), &[hd], 1.0);
    }
}

fn p_kda_layer(e: &mut Vec<TensorEntry>, lp: &str, split_conv: bool) {
    let la = format!("{lp}.linear_attn");
    for (n, l, v) in [
        (format!("{lp}.input_layernorm.weight"), 64, 1.0),
        (format!("{lp}.post_attention_layernorm.weight"), 64, 1.0),
        (format!("{la}.A_log"), 4, -0.4),
        (format!("{la}.dt_bias"), 4, -0.5),
        (format!("{la}.norm.weight"), 16, 1.0),
    ] {
        p_const(e, n, &[l], v);
    }
    for (n, sh, sd, sc) in [
        (format!("{la}.in_proj_qkv.weight"), [128, 64], 30, 0.25),
        (format!("{la}.in_proj_z.weight"), [64, 64], 31, 0.25),
        (format!("{la}.in_proj_a.weight"), [4, 64], 32, 0.2),
        (format!("{la}.in_proj_b.weight"), [4, 64], 33, 0.4),
        (format!("{la}.out_proj.weight"), [64, 64], 37, 0.25),
        (format!("{lp}.mlp.gate_proj.weight"), [64, 64], 38, 0.15),
        (format!("{lp}.mlp.up_proj.weight"), [64, 64], 39, 0.15),
        (format!("{lp}.mlp.down_proj.weight"), [64, 64], 40, 0.15),
    ] {
        p_bf16(e, n, &sh, sd, sc);
    }
    if split_conv {
        p_bf16(e, format!("{la}.conv1d_q.weight"), &[32, 1, 4], 34, 0.25);
        p_bf16(e, format!("{la}.conv1d_k.weight"), &[32, 1, 4], 35, 0.25);
        p_bf16(e, format!("{la}.conv1d_v.weight"), &[64, 1, 4], 36, 0.25);
    } else {
        p_bf16(e, format!("{la}.conv1d.weight"), &[128, 1, 4], 34, 0.25);
    }
}

fn p_gqa64(e: &mut Vec<TensorEntry>, lp: &str, qk: Option<usize>, s: usize) {
    p_gqa(e, lp, (64, 64, 32, 64), qk, s);
}

fn p_exit_gate(base: &[TensorEntry], w: &[f32], b: f32) -> Vec<TensorEntry> {
    let mut e = base.to_vec();
    p_f32(&mut e, "model.early_exit_gate.weight", &[64], w);
    p_f32(&mut e, "model.early_exit_gate.bias", &[1], &[b]);
    e
}

fn assert_diff(a: &Model, b: &Model, seq: &[u32]) -> TestResult {
    assert!(max_diff(&run_forward(a, seq)?, &run_forward(b, seq)?) > MUTATION_MIN_DIFF);
    Ok(())
}

fn p_moe_gqa_layer(e: &mut Vec<TensorEntry>, lp: &str, n_exp: usize, exp_seed: usize) {
    p_const(e, format!("{lp}.input_layernorm.weight"), &[64], 1.0);
    p_const(
        e,
        format!("{lp}.post_attention_layernorm.weight"),
        &[64],
        1.0,
    );
    for (suf, sh, sd, sc) in [
        ("self_attn.q_proj", [64, 64], 21, 0.2),
        ("self_attn.k_proj", [32, 64], 22, 0.2),
        ("self_attn.v_proj", [32, 64], 23, 0.2),
        ("self_attn.o_proj", [64, 64], 24, 0.2),
        ("mlp.gate", [n_exp, 64], 25, 0.3),
        ("mlp.shared_experts.gate_proj", [64, 64], 26, 0.15),
        ("mlp.shared_experts.up_proj", [64, 64], 27, 0.15),
        ("mlp.shared_experts.down_proj", [64, 64], 28, 0.15),
    ] {
        p_bf16(e, format!("{lp}.{suf}.weight"), &sh, sd, sc);
    }
    for ex in 0..n_exp {
        for (o, p) in ["gate_proj", "up_proj", "down_proj"]
            .into_iter()
            .enumerate()
        {
            p_bf16(
                e,
                format!("{lp}.mlp.experts.{ex}.{p}.weight"),
                &[64, 64],
                exp_seed + ex * 3 + o,
                0.2,
            );
        }
    }
}

fn load_entries(
    cfg_str: &str,
    entries: &[TensorEntry],
) -> Result<Model, Box<dyn std::error::Error>> {
    let mut decls = Vec::with_capacity(entries.len());
    for (name, dtype, shape, _) in entries {
        decls.push(DeclaredTensor::new(
            name.as_str(),
            *dtype,
            Shape::new(shape)?,
        )?);
    }
    let mut buf = Vec::new();
    let mut writer = SafeTensorsWriter::new(&mut buf, decls, BTreeMap::new())?;
    for (name, _, _, bytes) in entries {
        writer.write_tensor(name.as_str(), bytes)?;
    }
    let _receipt = writer.finish()?;
    let st = Arc::new(SafeTensors::from_bytes(&buf)?);
    Ok(load_model_from_sources_with_arch(
        cfg_str.as_bytes(),
        &st,
        cpu_device(),
        None,
        &LoadOptions::default(),
    )?)
}

fn g_numel(dims: &[u64]) -> usize {
    dims.iter()
        .map(|&d| usize::try_from(d).expect("dim"))
        .product()
}

fn g_f32(buf: &mut GgufBuf, name: impl Into<String>, dims: &[u64], seed: usize, sc: f32) {
    buf.push((
        name.into(),
        dims.to_vec(),
        f32_bytes(&det_f32(g_numel(dims), seed, sc)),
    ));
}

fn g_const(buf: &mut GgufBuf, name: impl Into<String>, dims: &[u64], val: f32) {
    buf.push((
        name.into(),
        dims.to_vec(),
        f32_bytes(&vec![val; g_numel(dims)]),
    ));
}

fn pack_gguf(meta: &[(&str, MV)], buf: &GgufBuf) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let descs: Vec<(&str, &[u64], GT, &[u8])> = buf
        .iter()
        .map(|(n, d, b)| (n.as_str(), d.as_slice(), GT::F32, b.as_slice()))
        .collect();
    Ok(build_gguf_v3_bytes(meta, &descs, 32)?)
}

fn run_forward(model: &Model, tokens: &[u32]) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let mut state = model.create_state();
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    model.forward(tokens, &mut state, &mut logits)?;
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "all logits must be finite"
    );
    Ok(logits)
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn argmax_token(logits: &[f32]) -> Result<u32, Box<dyn std::error::Error>> {
    let (bi, bv) =
        logits
            .iter()
            .copied()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            });
    assert!(bv.is_finite(), "argmax logit must be finite");
    Ok(u32::try_from(bi)?)
}

fn greedy_decode_gguf(
    model: &Model,
    tok: &dyn flm_tokenizer::Tokenizer,
    prompt: &str,
    max_tokens: usize,
) -> Result<String, Box<dyn std::error::Error>> {
    let ids = tok.encode(prompt, true)?;
    assert_ne!(ids.len(), 0);
    let mut state = ModelState::for_model(model);
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    model.forward(&ids, &mut state, &mut logits)?;
    let mut out_ids = Vec::with_capacity(max_tokens);
    let eos = tok.eos_token_id();
    for _ in 0..max_tokens {
        let next = argmax_token(&logits)?;
        if Some(next) == eos {
            break;
        }
        out_ids.push(next);
        model.step_token(next, &mut state, Some(&mut logits))?;
    }
    Ok(tok.decode(&out_ids, true)?)
}

// ============================================================================
// 1. Real LiquidAI/LFM3 GGUF (d1-Omni-2B-Q8_0.gguf) + Synthetic LFM3 GGUF Gate R
// ============================================================================

#[test]
fn test_real_lfm3_d1_omni_2b_gguf_loads_and_generates_paris() -> TestResult {
    let Some(gguf_path) = resolve_staged_path(ENV_LFM3_GGUF_PATH, DEFAULT_STAGED_LFM3_REL) else {
        eprintln!("Skipping real d1-Omni-2B-Q8_0.gguf test (checkpoint file absent)");
        return Ok(());
    };
    let tokenizer = load_tokenizer_from_gguf_file(&gguf_path)?;
    let model = Model::from_gguf_file(cpu_device(), &gguf_path, None)?;
    let sp = model.spec();
    let ext = model.arch_ext.as_deref().ok_or("missing LFM3 arch_ext")?;
    let n_mamba = sp
        .layers
        .iter()
        .filter(|l| l.attention == AttentionKind::Mamba2)
        .count();
    let n_gqa = sp
        .layers
        .iter()
        .filter(|l| l.attention == AttentionKind::Gqa)
        .count();
    let n_sc = ext.short_conv_layers.iter().filter(|s| s.is_some()).count();
    let n_rp = ext.custom_gqa_ropes.iter().filter(|r| r.is_some()).count();
    assert_eq!(
        (
            sp.arch,
            sp.dims.num_hidden_layers,
            sp.dims.hidden_size,
            sp.dims.vocab_size
        ),
        (ArchId::LFM3, 24, 2048, 128_000)
    );
    assert_eq!((n_mamba, n_gqa, n_sc, n_rp), (13, 11, 13, 11));
    assert!(model.layers.iter().all(|l| l.post_self_attn_layernorm.is_some() && l.post_feedforward_layernorm.is_some()));

    let chat_reply =
        greedy_decode_gguf(&model, tokenizer.as_ref(), PROMPT_CHAT, MAX_DECODE_TOKENS)?;
    let completion = greedy_decode_gguf(&model, tokenizer.as_ref(), PROMPT_COMPLETION, 16)?;
    eprintln!(
        "=== d1-Omni-2B-Q8_0.gguf chat ===\n{chat_reply}\n=== completion ===\n{PROMPT_COMPLETION}{completion}"
    );
    assert!(
        chat_reply.contains("Paris"),
        "expected 'Paris', got chat={chat_reply:?}"
    );
    Ok(())
}

fn build_lfm3_gguf(
    conv_seed: usize,
    gate_sc: f32,
    rope_tail: f32,
    post_n: f32,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let meta = vec![
        ("general.architecture", MV::String("lfm3".to_owned())),
        ("lfm3.vocab_size", MV::U32(32)),
        ("lfm3.block_count", MV::U32(2)),
        ("lfm3.embedding_length", MV::U32(64)),
        ("lfm3.feed_forward_length", MV::U32(64)),
        ("lfm3.context_length", MV::U32(1024)),
        ("lfm3.attention.head_count", MV::U32(4)),
        (
            "lfm3.attention.head_count_kv",
            MV::Array(vec![MV::U32(0), MV::U32(2)]),
        ),
        (
            "lfm3.attention.sliding_window_pattern",
            MV::Array(vec![MV::Bool(false), MV::Bool(false)]),
        ),
        ("lfm3.attention.sliding_window", MV::U32(256)),
        ("lfm3.attention.layer_norm_rms_epsilon", MV::F32(1e-6)),
        ("lfm3.shortconv.l_cache", MV::U32(7)),
        ("lfm3.rope.freq_base", MV::F32(1_000_000.0)),
        ("lfm3.rope.freq_base_swa", MV::F32(10_000.0)),
    ];
    let mut t = GgufBuf::new();
    g_f32(&mut t, "token_embd.weight", &[64, 32], 1, 0.35);
    g_const(&mut t, "output_norm.weight", &[64], 1.0);
    t.push((
        "rope_freqs.weight".to_owned(),
        vec![8],
        f32_bytes(&[
            1.0, 1.0, 1.0, 1.0, rope_tail, rope_tail, rope_tail, rope_tail,
        ]),
    ));
    for (n, v) in [
        ("blk.0.attn_norm.weight", 1.0),
        ("blk.0.post_attention_norm.weight", post_n),
        ("blk.0.ffn_norm.weight", 1.0),
        ("blk.0.post_ffw_norm.weight", 1.0),
        ("blk.1.attn_norm.weight", 1.0),
        ("blk.1.post_attention_norm.weight", 1.0),
        ("blk.1.ffn_norm.weight", 1.0),
        ("blk.1.post_ffw_norm.weight", 1.0),
    ] {
        g_const(&mut t, n, &[64], v);
    }
    for (n, d, sd, sc) in [
        ("blk.0.shortconv.in_proj.weight", [64u64, 192], 10, 0.25),
        ("blk.0.shortconv.conv.weight", [7, 64], conv_seed, 0.35),
        ("blk.0.shortconv.out_proj.weight", [64, 64], 12, 0.25),
        ("blk.0.ffn_gate.weight", [64, 64], 13, 0.2),
        ("blk.0.ffn_up.weight", [64, 64], 14, 0.2),
        ("blk.0.ffn_down.weight", [64, 64], 15, 0.2),
        ("blk.1.attn_q.weight", [64, 64], 20, 0.25),
        ("blk.1.attn_k.weight", [64, 32], 21, 0.25),
        ("blk.1.attn_v.weight", [64, 32], 22, 0.25),
        ("blk.1.attn_output.weight", [64, 64], 23, 0.25),
        ("blk.1.attn_gate.weight", [64, 4], 24, gate_sc),
        ("blk.1.ffn_gate.weight", [64, 64], 25, 0.2),
        ("blk.1.ffn_up.weight", [64, 64], 26, 0.2),
        ("blk.1.ffn_down.weight", [64, 64], 27, 0.2),
    ] {
        g_f32(&mut t, n, &d, sd, sc);
    }
    g_const(&mut t, "blk.1.attn_q_norm.weight", &[16], 1.0);
    g_const(&mut t, "blk.1.attn_k_norm.weight", &[16], 1.0);
    pack_gguf(&meta, &t)
}

#[test]
fn test_lfm3_synthetic_gguf_gate_r_shortconv_gate_rope_and_sandwich_norms() -> TestResult {
    let run = |cs, ag, rt, pn| -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let store = Arc::new(GgufMappedStore::from_vec(build_lfm3_gguf(cs, ag, rt, pn)?)?);
        let model = Model::from_gguf_store(cpu_device(), &store, None)?;
        assert_eq!(model.spec().arch, ArchId::LFM3);
        run_forward(&model, &[1, 3, 5, 7])
    };
    let base = run(11, 0.4, 1.0e30, 1.0)?;
    assert!(max_diff(&base, &run(97, 0.4, 1.0e30, 1.0)?) > MUTATION_MIN_DIFF);
    assert!(max_diff(&base, &run(11, -1.5, 1.0e30, 1.0)?) > MUTATION_MIN_DIFF);
    assert!(max_diff(&base, &run(11, 0.4, 1.0, 1.0)?) > MUTATION_MIN_DIFF);
    assert!(max_diff(&base, &run(11, 0.4, 1.0e30, 2.5)?) > MUTATION_MIN_DIFF);
    Ok(())
}

// ============================================================================
// 2. L198.C Open Gaps: Aion, InfiX, Kolibri, OLMicro
// ============================================================================

#[test]
fn test_l198_aion_per_layer_mixed_rope_parameters_map_and_array_gate_r() -> TestResult {
    let mut e = Vec::new();
    p_trunk(&mut e, "model.", "lm_head", 32, 64, 2);
    p_gqa(&mut e, "model.layers.0", (64, 64, 32, 64), None, 10);
    p_gqa(&mut e, "model.layers.1", (64, 64, 32, 64), None, 20);
    let cfg_a = r#"{"architectures":["AionForCausalLM"],"model_type":"aion","hidden_size":64,"num_hidden_layers":2,"vocab_size":32,"intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"max_position_embeddings":512,"sliding_window":16,"layer_types":["sliding_attention","full_attention"],"rope_parameters":{"sliding_attention":{"rope_theta":10000.0,"partial_rotary_factor":1.0},"full_attention":{"rope_theta":1000000.0,"partial_rotary_factor":0.5}}}"#;
    let cfg_b = r#"{"architectures":["AionForCausalLM"],"model_type":"aion","hidden_size":64,"num_hidden_layers":2,"vocab_size":32,"intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"max_position_embeddings":512,"sliding_window":16,"layer_types":["sliding_attention","full_attention"],"rope_parameters":{"sliding_attention":{"rope_theta":10000.0,"partial_rotary_factor":1.0},"full_attention":{"rope_theta":500.0,"partial_rotary_factor":1.0}}}"#;
    let cfg_arr = r#"{"architectures":["AionForCausalLM"],"model_type":"aion","hidden_size":64,"num_hidden_layers":2,"vocab_size":32,"intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"max_position_embeddings":512,"rope_parameters":[{"rope_theta":10000.0,"partial_rotary_factor":1.0},{"rope_theta":250000.0,"partial_rotary_factor":0.5}]}"#;
    let ma = load_entries(cfg_a, &e)?;
    let mb = load_entries(cfg_b, &e)?;
    let marr = load_entries(cfg_arr, &e)?;
    assert_eq!(ma.spec().arch, ArchId::AION);
    assert_ne!(
        ma.spec().quirks.layer_rope(0),
        ma.spec().quirks.layer_rope(1)
    );
    let seq = [1u32, 4, 7, 10, 13];
    let lb = run_forward(&mb, &seq)?;
    assert!(max_diff(&run_forward(&ma, &seq)?, &lb) > MUTATION_MIN_DIFF);
    assert!(max_diff(&run_forward(&marr, &seq)?, &lb) > MUTATION_MIN_DIFF);
    Ok(())
}

#[test]
fn test_l198_infix_heterogeneous_swa_head_dim_and_kv_heads_safetensors_and_gguf_gate_r()
-> TestResult {
    let mut e = Vec::new();
    p_trunk(&mut e, "model.", "lm_head", 32, 64, 2);
    p_gqa(&mut e, "model.layers.0", (64, 64, 32, 64), None, 10);
    p_gqa(&mut e, "model.layers.1", (64, 128, 128, 64), None, 20);
    let cfg_2 = r#"{"architectures":["InfiXForCausalLM"],"model_type":"infix","hidden_size":64,"num_hidden_layers":2,"vocab_size":32,"intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":[2,4],"head_dims":[16,32],"sliding_window_sizes":[2,16],"max_position_embeddings":512}"#;
    let cfg_16 = r#"{"architectures":["InfiXForCausalLM"],"model_type":"infix","hidden_size":64,"num_hidden_layers":2,"vocab_size":32,"intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":[2,4],"head_dims":[16,32],"sliding_window_sizes":[16,16],"max_position_embeddings":512}"#;
    let m2 = load_entries(cfg_2, &e)?;
    let m16 = load_entries(cfg_16, &e)?;
    assert_eq!(
        (m2.spec().arch, m2.spec().attn_cfgs.len()),
        (ArchId::INFIX, 2)
    );
    let seq = [1u32, 3, 5, 7, 9, 11];
    assert!(max_diff(&run_forward(&m2, &seq)?, &run_forward(&m16, &seq)?) > MUTATION_MIN_DIFF);

    let hetero_gguf = |sw0: u32| -> Result<Model, Box<dyn std::error::Error>> {
        let meta = vec![
            ("general.architecture", MV::String("llama".to_owned())),
            ("llama.vocab_size", MV::U32(32)),
            ("llama.block_count", MV::U32(2)),
            ("llama.embedding_length", MV::U32(64)),
            ("llama.feed_forward_length", MV::U32(64)),
            ("llama.context_length", MV::U32(512)),
            ("llama.attention.head_count", MV::U32(4)),
            (
                "llama.attention.head_count_kv",
                MV::Array(vec![MV::U32(2), MV::U32(4)]),
            ),
            (
                "llama.attention.key_length",
                MV::Array(vec![MV::U32(16), MV::U32(32)]),
            ),
            (
                "llama.attention.sliding_window",
                MV::Array(vec![MV::U32(sw0), MV::U32(16)]),
            ),
            ("llama.attention.layer_norm_rms_epsilon", MV::F32(1e-6)),
            ("llama.rope.freq_base", MV::F32(10_000.0)),
        ];
        let mut t = GgufBuf::new();
        g_f32(&mut t, "token_embd.weight", &[64, 32], 1, 0.3);
        g_const(&mut t, "output_norm.weight", &[64], 1.0);
        g_f32(&mut t, "output.weight", &[64, 32], 2, 0.25);
        for (l, (qd, kvd)) in [(64u64, 32u64), (128u64, 128u64)].into_iter().enumerate() {
            g_const(&mut t, format!("blk.{l}.attn_norm.weight"), &[64], 1.0);
            g_const(&mut t, format!("blk.{l}.ffn_norm.weight"), &[64], 1.0);
            for (suf, dims, off, sc) in [
                ("attn_q", [64, qd], 10, 0.2),
                ("attn_k", [64, kvd], 11, 0.2),
                ("attn_v", [64, kvd], 12, 0.2),
                ("attn_output", [qd, 64], 13, 0.2),
                ("ffn_gate", [64, 64], 14, 0.15),
                ("ffn_up", [64, 64], 15, 0.15),
                ("ffn_down", [64, 64], 16, 0.15),
            ] {
                g_f32(
                    &mut t,
                    format!("blk.{l}.{suf}.weight"),
                    &dims,
                    off + l * 10,
                    sc,
                );
            }
        }
        Ok(Model::from_gguf_store(
            cpu_device(),
            &Arc::new(GgufMappedStore::from_vec(pack_gguf(&meta, &t)?)?),
            None,
        )?)
    };
    let (ga, gb) = (hetero_gguf(2)?, hetero_gguf(16)?);
    assert_eq!(ga.spec().attn_cfgs.len(), 2);
    assert!(max_diff(&run_forward(&ga, &seq)?, &run_forward(&gb, &seq)?) > MUTATION_MIN_DIFF);
    Ok(())
}

#[test]
fn test_l198_kolibri_sparse_indexed_attention_gate_r() -> TestResult {
    let cfg = r#"{"architectures":["KolibriForCausalLM"],"model_type":"kolibri","hidden_size":64,"num_hidden_layers":2,"vocab_size":32,"intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"max_position_embeddings":512,"indexed_attention":{"index_budget":2,"index_n_heads":2,"index_kv_heads":1,"index_head_dim":16,"compress_ratio":1,"layer_ids":[1]}}"#;
    let build = |q_sc: f32| -> Result<Model, Box<dyn std::error::Error>> {
        let mut e = Vec::new();
        p_trunk(&mut e, "model.", "lm_head", 32, 64, 2);
        p_gqa(&mut e, "model.layers.0", (64, 64, 32, 64), None, 10);
        p_gqa(&mut e, "model.layers.1", (64, 64, 32, 64), None, 20);
        for (n, sh, sd, sc) in [
            (
                "model.layers.1.self_attn.index_q_proj.weight",
                [32, 64],
                41,
                q_sc,
            ),
            (
                "model.layers.1.self_attn.index_k_proj.weight",
                [16, 64],
                42,
                1.5,
            ),
        ] {
            p_bf16(&mut e, n, &sh, sd, sc);
        }
        load_entries(cfg, &e)
    };
    let (ma, mb) = (build(1.5)?, build(-1.5)?);
    assert_eq!(ma.spec().arch, ArchId::KOLIBRI);
    assert!(
        ma.arch_ext
            .as_deref()
            .is_some_and(|x| x.qwen4_indexer_layers[1].is_some())
    );
    assert_diff(&ma, &mb, &[1, 4, 7, 11, 15, 19])
}

#[test]
fn test_l198_olmicro_negative_eigenvalue_split_conv_gdn_gate_r() -> TestResult {
    let mut e = Vec::new();
    p_trunk(&mut e, "model.", "lm_head", 32, 64, 2);
    p_kda_layer(&mut e, "model.layers.0", true);
    p_gqa(&mut e, "model.layers.1", (64, 64, 32, 64), Some(16), 50);
    let mk_cfg = |neg: bool| {
        format!(
            r#"{{"architectures":["OlmicroForCausalLM"],"model_type":"olmicro","hidden_size":64,"num_hidden_layers":2,"vocab_size":32,"intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"max_position_embeddings":512,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,"linear_value_head_dim":16,"linear_conv_kernel_dim":4,"linear_allow_neg_eigval":{neg},"layer_types":["linear_attention","full_attention"]}}"#
        )
    };
    let (mf, mt) = (
        load_entries(&mk_cfg(false), &e)?,
        load_entries(&mk_cfg(true), &e)?,
    );
    assert_eq!(mt.spec().arch, ArchId::OLMICRO);
    assert!(mt.has_runtime_extensions() && mt.requires_per_token_gpu_prefill());
    assert!(
        mt.spec().quirks.linear_allow_neg_eigval() && !mf.spec().quirks.linear_allow_neg_eigval()
    );
    assert_diff(&mf, &mt, &[1, 5, 9, 13])
}

// ============================================================================
// 3. Dec-2026 Architectures: Flung, NEOChat, Qwen3-TTS, Ultravox, Unlimited-SVG
// ============================================================================

#[test]
fn test_dec2026_flung_8b_config_safetensors_load_and_gate_r() -> TestResult {
    let live_cfg: Value = serde_json::from_str(
        r#"{"architectures":["FlungModel"],"model_type":"flung","d_model":3584,"depth":32,"n_heads":56,"vocab_size":151936,"mlp_type":"swiglu","swiglu_mult":2.6666666666666665,"embed_scale":1.0,"time_embed_dim":256,"flow_map":true,"self_conditioning":true,"input_norm":"none","linear_bias":false}"#,
    )?;
    let live_spec = ArchRegistry::resolve(None, &live_cfg)?.spec(&live_cfg)?;
    assert_eq!(
        (
            live_spec.arch,
            live_spec.dims.hidden_size,
            live_spec.dims.num_hidden_layers
        ),
        (ArchId::FLUNG, 3584, 32)
    );

    let tiny_str = r#"{"architectures":["FlungModel"],"model_type":"flung","d_model":64,"depth":1,"n_heads":4,"vocab_size":32,"mlp_type":"swiglu","swiglu_mult":2.6666666666666665,"embed_scale":1.0,"time_embed_dim":32,"flow_map":true,"self_conditioning":true,"input_norm":"none","linear_bias":false}"#;
    let tiny_val: Value = serde_json::from_str(tiny_str)?;
    let tiny_spec = ArchRegistry::resolve(None, &tiny_val)?.spec(&tiny_val)?;
    let mh =
        flm_model::modules::flung::flung_mlp_hidden_dim(tiny_spec.quirks.flung().ok_or("flung")?);
    let build = |t_sc: f32,
                 sc_sc: f32,
                 b_sc: f32,
                 head_bias: f32|
     -> Result<Model, Box<dyn std::error::Error>> {
        let mut e = Vec::new();
        for (n, sh, sd, sc) in [
            ("embed_table.weight", [32, 64], 1, 0.35),
            ("self_cond_proj.weight", [64, 128], 2, sc_sc),
            ("time_embed.mlp.in_layer.weight", [64, 32], 3, t_sc),
            ("time_embed.mlp.out_layer.weight", [64, 64], 4, t_sc),
            ("ref_time_embed.mlp.in_layer.weight", [64, 32], 5, 0.2),
            ("ref_time_embed.mlp.out_layer.weight", [64, 64], 6, 0.2),
            ("blocks.0.mod1.lin.weight", [192, 64], 10, b_sc),
            ("blocks.0.mod2.lin.weight", [192, 64], 11, b_sc),
            ("blocks.0.attn.qkv.weight", [192, 64], 12, b_sc),
            ("blocks.0.attn.proj.weight", [64, 64], 13, b_sc),
            ("blocks.0.mlp.0.weight", [mh * 2, 64], 14, b_sc),
            ("blocks.0.mlp.2.weight", [64, mh], 15, b_sc),
            ("output_head.proj.weight", [32, 64], 20, 0.25),
            ("flow_velocity_head.weight", [64, 64], 21, 0.2),
        ] {
            p_bf16(&mut e, n, &sh, sd, sc);
        }
        for (n, len, v) in [
            ("self_cond_proj.bias", 64, 0.05),
            ("time_embed.mlp.in_layer.bias", 64, 0.02),
            ("time_embed.mlp.out_layer.bias", 64, 0.02),
            ("ref_time_embed.mlp.in_layer.bias", 64, 0.01),
            ("ref_time_embed.mlp.out_layer.bias", 64, 0.01),
            ("blocks.0.attn.norm.query_norm.scale", 16, 1.0),
            ("blocks.0.attn.norm.key_norm.scale", 16, 1.0),
            ("output_head.proj.bias", 32, head_bias),
            ("flow_velocity_head.bias", 64, 0.0),
        ] {
            p_const(&mut e, n, &[len], v);
        }
        load_entries(tiny_str, &e)
    };
    let base_m = build(0.3, 0.25, 0.2, 0.01)?;
    // P0-8: model.norm must be unit placeholder (never time_embed.mlp.out_layer.bias == 0.02).
    assert!(base_m.norm.weight.iter().all(|&w| (w - 1.0).abs() < 1e-6));
    let (fl_logits, fl_vel) = base_m
        .flung_runtime
        .as_deref()
        .ok_or("flung")?
        .forward_tokens_default_step(&[1, 4, 9])?;
    assert_eq!(fl_logits.len(), 3 * 32);
    assert!(fl_vel.as_ref().is_some_and(|v| v.len() == 3 * 64));
    let base = run_forward(&base_m, &[1, 4, 9])?;
    // P0-8: output_head.proj.bias shifts Model::forward logits by exact +2.0 delta.
    let shifted = run_forward(&build(0.3, 0.25, 0.2, 2.01)?, &[1, 4, 9])?;
    assert!(
        base.iter()
            .zip(shifted.iter())
            .all(|(&a, &b)| ((b - a) - 2.0).abs() < 2e-2)
    );
    // P0-8: step_token conditions on full prompt prefix & reset clears history.
    let (mut s_a, mut s_b) = (base_m.create_state(), base_m.create_state());
    let (mut la, mut lb) = (vec![0.0_f32; 32], vec![0.0_f32; 32]);
    base_m.forward(&[1, 2], &mut s_a, &mut la)?;
    base_m.step_token(5, &mut s_a, Some(&mut la))?;
    base_m.forward(&[7, 2], &mut s_b, &mut lb)?;
    base_m.step_token(5, &mut s_b, Some(&mut lb))?;
    assert!(max_diff(&la, &lb) > MUTATION_MIN_DIFF);
    s_a.reset();
    let mut la_reset = vec![0.0_f32; 32];
    base_m.forward(&[7, 2], &mut s_a, &mut la_reset)?;
    base_m.step_token(5, &mut s_a, Some(&mut la_reset))?;
    assert!(max_diff(&la_reset, &lb) < 1e-5);
    for (t_sc, sc_sc, b_sc) in [(1.1, 0.25, 0.2), (0.3, 0.95, 0.2), (0.3, 0.25, 0.9)] {
        assert_diff(&base_m, &build(t_sc, sc_sc, b_sc, 0.01)?, &[1, 4, 9])?;
    }
    Ok(())
}

#[test]
fn test_dec2026_neochat_mot_config_loading_ignoring_mot_gen_and_gate_r() -> TestResult {
    let cfg = r#"{"architectures":["NEOChatModel"],"model_type":"neo_chat","base_image_seq_len":256,"llm_config":{"model_type":"qwen3","hidden_size":64,"num_hidden_layers":1,"vocab_size":32,"intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"max_position_embeddings":512}}"#;
    let build = |seed: usize| -> Result<Model, Box<dyn std::error::Error>> {
        let mut e = Vec::new();
        p_trunk(
            &mut e,
            "language_model.model.",
            "language_model.lm_head",
            32,
            64,
            2,
        );
        p_gqa64(&mut e, "language_model.model.layers.0", Some(16), seed);
        for (n, sd) in [
            (
                "language_model.model.layers.0.self_attn.q_proj_mot_gen.weight",
                91,
            ),
            ("fm_modules.final_layer.linear.weight", 92),
        ] {
            p_bf16(&mut e, n, &[64, 64], sd, 0.2);
        }
        load_entries(cfg, &e)
    };
    let (ma, mb) = (build(10)?, build(60)?);
    assert_eq!(ma.spec().arch, ArchId::NEO_CHAT);
    assert_diff(&ma, &mb, &[2, 5, 8])
}

fn p_tts_entries(
    talker_h: usize,
    cp_h: usize,
    t_seed: usize,
    cp_seed: usize,
    proj_seed: Option<usize>,
) -> Vec<TensorEntry> {
    let cp = "talker.code_predictor";
    let mut e = Vec::new();
    p_bf16(
        &mut e,
        "talker.model.codec_embedding.weight",
        &[48, talker_h],
        1,
        0.3,
    );
    p_const(&mut e, "talker.model.norm.weight", &[talker_h], 1.0);
    p_bf16(
        &mut e,
        "talker.codec_head.weight",
        &[48, talker_h],
        t_seed,
        0.25,
    );
    p_gqa(
        &mut e,
        "talker.model.layers.0",
        (talker_h, talker_h, 32, talker_h),
        Some(16),
        10,
    );
    p_const(&mut e, format!("{cp}.model.norm.weight"), &[cp_h], 1.0);
    p_gqa(
        &mut e,
        &format!("{cp}.model.layers.0"),
        (cp_h, cp_h, 32, cp_h),
        Some(16),
        cp_seed,
    );
    if let Some(ps) = proj_seed {
        p_bf16(
            &mut e,
            format!("{cp}.small_to_mtp_projection.weight"),
            &[cp_h, talker_h],
            ps,
            0.3,
        );
        p_const(
            &mut e,
            format!("{cp}.small_to_mtp_projection.bias"),
            &[cp_h],
            0.05,
        );
    }
    for g in 0..15usize {
        p_bf16(
            &mut e,
            format!("{cp}.model.codec_embedding.{g}.weight"),
            &[32, talker_h],
            100 + g,
            0.25,
        );
        p_bf16(
            &mut e,
            format!("{cp}.lm_head.{g}.weight"),
            &[32, cp_h],
            cp_seed + 200 + g,
            0.25,
        );
    }
    e
}

type RvqOut = (Vec<u32>, Vec<Vec<f32>>);

fn tts_rvq(m: &Model, h: &[f32]) -> Result<RvqOut, Box<dyn std::error::Error>> {
    Ok(m.qwen3_tts_code_predictor
        .as_deref()
        .ok_or("cp")?
        .predict_rvq_frame(h, 3)?)
}

#[test]
fn test_dec2026_qwen3_tts_talker_and_15_codebook_code_predictor_gate_r() -> TestResult {
    if let Some(p) = resolve_staged_path(ENV_QWEN3_TTS_CFG_PATH, DEFAULT_STAGED_QWEN3_TTS_REL) {
        let raw: Value = serde_json::from_str(&std::fs::read_to_string(p)?)?;
        let spec = ArchRegistry::resolve(None, &raw)?.spec(&raw)?;
        let tts = spec.quirks.qwen3_tts().ok_or("qwen3_tts")?;
        assert_eq!(
            (
                spec.arch,
                spec.dims.num_hidden_layers,
                tts.num_code_groups,
                tts.code_predictor_layers
            ),
            (ArchId::QWEN3_TTS, 28, 16, 5)
        );
    }
    let cfg = r#"{"architectures":["Qwen3TTSForConditionalGeneration"],"model_type":"qwen3_tts","talker_config":{"hidden_size":64,"num_hidden_layers":1,"intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":48,"text_vocab_size":64,"num_code_groups":16,"max_position_embeddings":512,"rms_norm_eps":1e-6,"rope_theta":1000000.0,"code_predictor_config":{"hidden_size":64,"num_hidden_layers":1,"intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":32,"num_code_groups":16,"rms_norm_eps":1e-6,"rope_theta":1000000.0}}}"#;
    let (ma, mb) = (
        load_entries(cfg, &p_tts_entries(64, 64, 2, 30, None))?,
        load_entries(cfg, &p_tts_entries(64, 64, 77, 88, None))?,
    );
    assert_eq!(ma.spec().arch, ArchId::QWEN3_TTS);
    assert_diff(&ma, &mb, &[1, 5, 9])?;
    let h64 = det_f32(64, 7, 0.4);
    let ((fa, la), (fb, lb)) = (tts_rvq(&ma, &h64)?, tts_rvq(&mb, &h64)?);
    assert_eq!((fa.len(), fa[0], fb.len(), la.len()), (16, 3, 16, 15));
    assert!(max_diff(&la[0], &lb[0]) > MUTATION_MIN_DIFF);

    // P1-5a: 1.7B tier (talker_h=128 != cp_h=64, 2:1 ratio) with small_to_mtp_projection + fail-loud if absent
    let cfg_1b7 = r#"{"architectures":["Qwen3TTSForConditionalGeneration"],"model_type":"qwen3_tts","talker_config":{"hidden_size":128,"num_hidden_layers":1,"intermediate_size":128,"num_attention_heads":8,"num_key_value_heads":2,"head_dim":16,"vocab_size":48,"text_vocab_size":64,"num_code_groups":16,"max_position_embeddings":512,"rms_norm_eps":1e-6,"rope_theta":1000000.0,"code_predictor_config":{"hidden_size":64,"num_hidden_layers":1,"intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":32,"num_code_groups":16,"rms_norm_eps":1e-6,"rope_theta":1000000.0}}}"#;
    match load_entries(cfg_1b7, &p_tts_entries(128, 64, 2, 30, None)) {
        Ok(_m) => return Err("1.7B without small_to_mtp_projection must fail".into()),
        Err(err) => assert!(err.to_string().contains("small_to_mtp_projection")),
    }
    let (m_first, m_second) = (
        load_entries(cfg_1b7, &p_tts_entries(128, 64, 2, 30, Some(11)))?,
        load_entries(cfg_1b7, &p_tts_entries(128, 64, 2, 30, Some(79)))?,
    );
    let h128 = det_f32(128, 7, 0.4);
    let ((codes_first, logits_first), (_, logits_second)) =
        (tts_rvq(&m_first, &h128)?, tts_rvq(&m_second, &h128)?);
    assert_eq!((codes_first.len(), logits_first.len()), (16, 15));
    assert!(max_diff(&logits_first[1], &logits_second[1]) > MUTATION_MIN_DIFF);
    Ok(())
}

#[test]
fn test_dec2026_ultravox_multibackbone_text_config_and_gate_r() -> TestResult {
    let cfg = r#"{"architectures":["UltravoxModel"],"model_type":"ultravox","audio_token_index":30,"stack_factor":4,"audio_config":{"model_type":"whisper","d_model":8},"text_config":{"model_type":"llama","architectures":["LlamaForCausalLM"],"hidden_size":64,"num_hidden_layers":1,"vocab_size":32,"intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"max_position_embeddings":512}}"#;
    let build = |seed: usize, proj_seed: usize| -> Result<Model, Box<dyn std::error::Error>> {
        let mut e = Vec::new();
        p_trunk(
            &mut e,
            "language_model.model.",
            "language_model.lm_head",
            32,
            64,
            2,
        );
        p_gqa64(&mut e, "language_model.model.layers.0", None, seed);
        for (n, l) in [
            ("multi_modal_projector.ln_pre.weight", 32),
            ("multi_modal_projector.ln_mid.weight", 32),
            ("multi_modal_projector.ln_post.weight", 64),
        ] {
            p_const(&mut e, n, &[l], 1.0);
        }
        for (n, sd) in [
            ("multi_modal_projector.linear_1.weight", proj_seed),
            ("multi_modal_projector.linear_2.weight", 71),
        ] {
            p_bf16(&mut e, n, &[64, 32], sd, 0.35);
        }
        load_entries(cfg, &e)
    };
    let (ma, mb) = (build(10, 70)?, build(55, 95)?);
    assert_eq!(ma.spec().arch, ArchId::ULTRAVOX);
    let uv = ma.spec().quirks.ultravox().ok_or("ultravox")?;
    assert_eq!((uv.audio_token_index, uv.stack_factor), (Some(30), 4));
    assert_diff(&ma, &mb, &[1, 6, 11])?;
    let (pa, pb) = (
        ma.ultravox_projector.as_deref().ok_or("uv proj")?,
        mb.ultravox_projector.as_deref().ok_or("uv proj")?,
    );
    let (frames, text_emb) = (det_f32(8 * 8, 3, 0.5), det_f32(3 * 64, 9, 0.2));
    let sp_a = pa.splice_into_token_embeddings(&[1, 30, 30], &text_emb, &frames, 8)?;
    let sp_b = pb.splice_into_token_embeddings(&[1, 30, 30], &text_emb, &frames, 8)?;
    assert!(max_diff(&sp_a, &sp_b) > MUTATION_MIN_DIFF);
    Ok(())
}

#[test]
fn test_dec2026_unlimited_svg_deepseek_vl_v2_dense_l0_moe_gqa_gate_r() -> TestResult {
    let ocr_val: Value = serde_json::from_str(
        r#"{"architectures":["DeepseekOCRForCausalLM"],"model_type":"deepseek_vl_v2","language_config":{"model_type":"deepseek_v2","use_mla":false,"hidden_size":64,"num_hidden_layers":2,"vocab_size":32,"intermediate_size":64,"moe_intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"n_routed_experts":4,"num_experts_per_tok":2,"n_shared_experts":1,"first_k_dense_replace":1,"max_position_embeddings":512}}"#,
    )?;
    assert_eq!(
        ArchRegistry::resolve(None, &ocr_val)?.id(),
        ArchId::DEEPSEEK_V3
    );
    let cfg = r#"{"architectures":["UnlimitedSVGForCausalLM"],"model_type":"deepseek_vl_v2","use_mla":false,"kv_lora_rank":null,"q_lora_rank":null,"language_config":{"model_type":"deepseek_v2","use_mla":false,"hidden_size":64,"num_hidden_layers":2,"vocab_size":32,"intermediate_size":64,"moe_intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"n_routed_experts":4,"num_experts_per_tok":2,"n_shared_experts":1,"first_k_dense_replace":1,"max_position_embeddings":512}}"#;
    let build =
        |pfx: &str, head: &str, exp_seed: usize| -> Result<Model, Box<dyn std::error::Error>> {
            let mut e = Vec::new();
            p_trunk(&mut e, pfx, head, 32, 64, 2);
            p_gqa64(&mut e, &format!("{pfx}layers.0"), None, 10);
            p_moe_gqa_layer(&mut e, &format!("{pfx}layers.1"), 4, exp_seed);
            load_entries(cfg, &e)
        };
    let (ma, mb) = (
        build("model.", "lm_head", 40)?,
        build("model.", "lm_head", 90)?,
    );
    assert_eq!(
        (
            ma.spec().layers[0].mlp,
            ma.spec().layers[1].mlp,
            ma.spec().layers[1].attention
        ),
        (MlpKind::Dense, MlpKind::Moe, AttentionKind::Gqa)
    );
    assert_diff(&ma, &mb, &[1, 4, 7])?;
    // P1-5b: HF deepseek_vl_v2 `language.model.*` + `language.lm_head.weight` prefix loading + Gate R
    let (la, lb) = (
        build("language.model.", "language.lm_head", 40)?,
        build("language.model.", "language.lm_head", 90)?,
    );
    assert_diff(&la, &lb, &[1, 4, 7])
}

// ============================================================================
// 4. End-to-End GenericLoopedSchedule in Model + Complete has_bonsai_ternary_weights()
// ============================================================================

fn dummy_bonsai_linear(in_f: usize, out_f: usize) -> QuantLinear {
    let row_bytes = in_f.div_euclid(128).max(1) * 34;
    let byte_len = out_f * row_bytes;
    QuantLinear::from_repacked_tiles(RepackedTiles::BonsaiTernary(Box::new(BonsaiTernaryMat {
        ggml_type: GT::Q2_0,
        out_features: out_f,
        in_features: in_f,
        row_bytes,
        byte_len,
        bytes: BonsaiRawBytes::Owned(Arc::from(vec![0u8; byte_len])),
        hadamard: None,
        is_inverse: false,
    })))
}

#[test]
fn test_dec2026_end_to_end_generic_looped_schedule_in_model_and_bonsai_check_gate_r() -> TestResult
{
    let mut le = Vec::new();
    p_trunk(&mut le, "model.", "lm_head", 32, 64, 2);
    p_gqa(&mut le, "model.layers.0", (64, 64, 32, 64), None, 10);
    p_gqa(&mut le, "model.layers.1", (64, 64, 32, 64), None, 20);
    p_gqa(&mut le, "model.layers.2", (64, 64, 32, 64), None, 30);

    // 1. Varloop (Ouro/Huginn) T=1 vs T=3 + per-pass KV isolation
    let mk_vl = |steps: usize| {
        format!(
            r#"{{"architectures":["OuroForCausalLM"],"model_type":"varloop","hidden_size":64,"num_hidden_layers":3,"vocab_size":32,"intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"max_position_embeddings":512,"prelude_layers":1,"coda_layers":1,"num_loop_steps":{steps},"min_loop_steps":{steps},"max_loop_steps":{steps}}}"#
        )
    };
    let (m1, m3) = (load_entries(&mk_vl(1), &le)?, load_entries(&mk_vl(3), &le)?);
    let mut st3 = m3.create_state();
    assert_eq!((m1.spec().arch, st3.layers.len()), (ArchId::VARLOOP, 5));
    let mut l3 = vec![0.0_f32; 32];
    m3.forward(&[1, 5, 9], &mut st3, &mut l3)?;
    assert!(max_diff(&run_forward(&m1, &[1, 5, 9])?, &l3) > MUTATION_MIN_DIFF);

    // 2. P0-9: Varloop early-exit KV/RoPE alignment, truncate_attention_caches replay, & effective_spec
    let exit_cfg = r#"{"architectures":["OuroForCausalLM"],"model_type":"varloop","hidden_size":64,"num_hidden_layers":3,"vocab_size":32,"intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"max_position_embeddings":512,"prelude_layers":1,"coda_layers":1,"num_loop_steps":3,"min_loop_steps":1,"max_loop_steps":3,"exit_threshold":0.5}"#;
    let m_early = load_entries(exit_cfg, &p_exit_gate(&le, &[0.0; 64], 12.0))?;
    let m_late = load_entries(exit_cfg, &p_exit_gate(&le, &[0.0; 64], -12.0))?;
    assert_diff(&m_early, &m_late, &[1, 5, 9])?;
    let rt_early = m_early.looped_runtime.as_deref().ok_or("rt")?;
    assert!(rt_early.with_num_loop_steps(2, 1e-6)?.spec.is_varloop);
    let m_dyn = load_entries(exit_cfg, &p_exit_gate(&le, &det_f32(64, 3, 20.0), 0.0))?;
    let mut st_dyn = m_dyn.create_state();
    assert_eq!(st_dyn.layers.len(), 5);
    let (mut lg0, mut lg1_a, mut lg1_b) = (vec![0.0_f32; 32], vec![0.0_f32; 32], vec![0.0_f32; 32]);
    m_dyn.step_token(1, &mut st_dyn, Some(&mut lg0))?;
    let lens0 = st_dyn.attention_cache_lens();
    assert_eq!(lens0, vec![Some(1); 5]);
    m_dyn.step_token(5, &mut st_dyn, Some(&mut lg1_a))?;
    assert_eq!(st_dyn.attention_cache_lens(), vec![Some(2); 5]);
    st_dyn.truncate_attention_caches(&lens0);
    m_dyn.step_token(5, &mut st_dyn, Some(&mut lg1_b))?;
    assert!(max_diff(&lg1_a, &lg1_b) < 1e-5);

    // 3. P0-7 + P0-9: Real SenseNovaLoopArch SafeTensors load (4 physical -> 6 logical), real mHC weights, fail-loud if missing
    let sn_cfg = |passes: usize| {
        format!(
            r#"{{"architectures":["SenseNovaLoopForCausalLM"],"model_type":"sensenova_loop","loop_settings":{{"start":1,"end":3,"counts":[1,2],"eval_count":{passes}}},"mhc":{{"start":1,"end":3,"streams":2,"iterations":4}},"text_config":{{"hidden_size":64,"num_hidden_layers":4,"vocab_size":32,"intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"max_position_embeddings":512,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,"linear_value_head_dim":16,"linear_conv_kernel_dim":4,"attn_output_gate":false,"layer_types":["full_attention","full_attention","full_attention","full_attention"]}}}}"#
        )
    };
    let mut sn_e = Vec::new();
    p_trunk(&mut sn_e, "model.language_model.", "lm_head", 32, 64, 2);
    for l in 0..4usize {
        p_gqa64(
            &mut sn_e,
            &format!("model.language_model.layers.{l}"),
            Some(16),
            10 + l * 10,
        );
    }
    match load_entries(&sn_cfg(2), &sn_e) {
        Ok(_m) => return Err("SenseNova-Loop missing mHC tensors must fail".into()),
        Err(err) => assert!(err.to_string().contains("mHC")),
    }
    for (n, v) in [
        ("model.language_model.mhc.pre_logits", &[0.4, -0.2][..]),
        ("model.language_model.mhc.post_logits", &[0.3, 0.5][..]),
        (
            "model.language_model.mhc.res_logits",
            &[1.2, -0.3, 0.2, 0.9][..],
        ),
    ] {
        p_f32(&mut sn_e, n, &[v.len()], v);
    }
    let (m_sn1, m_sn2) = (
        load_entries(&sn_cfg(1), &sn_e)?,
        load_entries(&sn_cfg(2), &sn_e)?,
    );
    assert_eq!(
        (
            m_sn2.spec().dims.num_hidden_layers,
            m_sn2.layers.len(),
            m_sn2.create_state().layers.len()
        ),
        (4, 4, 6)
    );
    assert_diff(&m_sn1, &m_sn2, &[1, 5, 9])?;

    // 3. Complete Model::has_bonsai_ternary_weights() across MoE experts + GQA/KDA/MLA/DSv4 aux projections
    let moe_cfg = r#"{"architectures":["UnlimitedSVGForCausalLM"],"model_type":"deepseek_vl_v2","use_mla":false,"language_config":{"model_type":"deepseek_v2","use_mla":false,"hidden_size":64,"num_hidden_layers":2,"vocab_size":32,"intermediate_size":64,"moe_intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"n_routed_experts":2,"num_experts_per_tok":1,"n_shared_experts":1,"first_k_dense_replace":1,"max_position_embeddings":512}}"#;
    let mut me = Vec::new();
    p_trunk(&mut me, "model.", "lm_head", 32, 64, 2);
    p_gqa(&mut me, "model.layers.0", (64, 64, 32, 64), None, 10);
    p_moe_gqa_layer(&mut me, "model.layers.1", 2, 40);
    let base_moe = load_entries(moe_cfg, &me)?;
    assert!(!base_moe.has_bonsai_ternary_weights());

    let mut m_exp = base_moe.rebind_context(cpu_device());
    if let MlpModule::Moe(ref mut moe) = m_exp.layers[1].mlp {
        moe.experts[1].gate_proj = dummy_bonsai_linear(128, 64);
    }
    assert!(m_exp.has_bonsai_ternary_weights());

    let mut m_hg = base_moe.rebind_context(cpu_device());
    if let AttentionModule::Gqa(ref mut gqa) = m_hg.layers[0].attention {
        gqa.head_attn_gate_proj = Some(QuantLinear::zeros_with_group_size(64, 4, 64));
    }
    assert!(m_hg.has_runtime_extensions() && m_hg.requires_per_token_gpu_prefill());
    if let AttentionModule::Gqa(ref mut gqa) = m_hg.layers[0].attention {
        gqa.head_attn_gate_proj = Some(dummy_bonsai_linear(128, 4));
    }
    assert!(m_hg.has_bonsai_ternary_weights());

    let mut dsv4_ext = ArchRuntimeExt::empty(2);
    dsv4_ext.dsv4_attn_layers[0] = Some(DeepSeekV4AttnLayer::MlaLowRankOut {
        o_proj: Box::new(DeepSeekV4OutputProj {
            o_a_proj: DeepSeekV4OProjDown::Dense(QuantLinear::zeros_with_group_size(64, 32, 64)),
            o_a_layernorm: RmsNorm::new(32, 1e-6, vec![1.0; 32]),
            o_b_proj: dummy_bonsai_linear(128, 64),
            o_groups: 1,
        }),
    });
    assert!(
        base_moe
            .rebind_context(cpu_device())
            .with_arch_ext(dsv4_ext)
            .has_bonsai_ternary_weights()
    );
    let z = |i, o| QuantLinear::zeros_with_group_size(i, o, 64);
    let norm64 = || RmsNorm::new(64, 1e-6, vec![1.0; 64]);
    for slot in 0..3usize {
        let mut mm = base_moe.rebind_context(cpu_device());
        let mut mla = MlaAttention::new(
            MlaProjections {
                q_a_proj: z(64, 64),
                q_a_layernorm: norm64(),
                q_b_proj: z(64, 96),
                kv_a_proj_with_mqa: z(64, 80),
                kv_a_layernorm: norm64(),
                kv_b_proj: z(64, 128),
                g_proj: Some(z(64, 4)),
                dense: z(64, 64),
            },
            10_000.0,
        )?;
        match slot {
            0 => mla.q_b_proj = dummy_bonsai_linear(128, 96),
            1 => mla.kv_b_proj = dummy_bonsai_linear(128, 128),
            _ => mla.g_proj = Some(dummy_bonsai_linear(128, 4)),
        }
        mm.layers[0].attention = AttentionModule::Mla(mla);
        assert!(mm.has_bonsai_ternary_weights());
    }

    // KDA auxiliary projections: f_proj, b_proj, g_proj
    let ol_cfg = r#"{"architectures":["OlmicroForCausalLM"],"model_type":"olmicro","hidden_size":64,"num_hidden_layers":1,"vocab_size":32,"intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"max_position_embeddings":512,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,"linear_value_head_dim":16,"linear_conv_kernel_dim":4,"layer_types":["linear_attention"]}"#;
    let mut ke = Vec::new();
    p_trunk(&mut ke, "model.", "lm_head", 32, 64, 2);
    p_kda_layer(&mut ke, "model.layers.0", false);
    let base_kda = load_entries(ol_cfg, &ke)?;
    assert!(!base_kda.has_bonsai_ternary_weights());
    for aux_slot in 0..3usize {
        let mut mk = base_kda.rebind_context(cpu_device());
        if let AttentionModule::Kda(ref mut kda) = mk.layers[0].attention {
            match aux_slot {
                0 => kda.f_proj = dummy_bonsai_linear(128, 4),
                1 => kda.b_proj = dummy_bonsai_linear(128, 4),
                _ => kda.g_proj = dummy_bonsai_linear(128, 64),
            }
        }
        assert!(mk.has_bonsai_ternary_weights());
    }
    Ok(())
}
