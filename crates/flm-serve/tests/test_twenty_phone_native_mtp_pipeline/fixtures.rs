//! Synthetic multi-shard `SafeTensors` checkpoint builders for DeepSeek-V3 MLA+MoE `nextn` and
//! Qwen3-Next / Qwen3.5 `mtp.*` 20-phone distributed pipeline tests.

use std::{collections::BTreeMap, fs, path::Path};

use flm_common::{DType, Shape};
use flm_engine::{Model, speculative::tree_verifier::argmax_logits};
use flm_get::shard_filter::{ShardLayerFilter, filter_repo_files_for_shard};
use flm_safetensors::{DeclaredTensor, FILE_SAFETENSORS_INDEX, SafeTensorsWriter};
use flm_tokenizer::Tokenizer;
use serde::Serialize;
use serde_json::json;

use super::{
    DS_DENSE_INTER, DS_EXPERTS, DS_FIRST_K_DENSE, DS_HEADS, DS_HIDDEN, DS_KV_LORA, DS_MOE_INTER,
    DS_NOPE_DIM, DS_Q_LORA, DS_ROPE_DIM, DS_V_DIM, DS_VOCAB, LCG_INC, LCG_MUL, QWEN_EXPERTS,
    QWEN_HEAD_DIM, QWEN_HIDDEN, QWEN_KV_HEADS, QWEN_MOE_INTER, QWEN_Q_HEADS, QWEN_SHARED_INTER,
    QWEN_VOCAB, TWENTY_WORKERS, TestResult,
};

#[derive(Serialize)]
struct SafetensorsIndexJson {
    weight_map: BTreeMap<String, String>,
}

pub(super) struct DetRng(u64);

impl DetRng {
    pub(super) const fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_scaled(&mut self, scale: f32) -> f32 {
        self.0 = self.0.wrapping_mul(LCG_MUL).wrapping_add(LCG_INC);
        let top = (self.0 >> 48) as u16;
        ((f32::from(top) / 65_535.0) - 0.5) * 2.0 * scale
    }

    pub(super) fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_i| self.next_scaled(scale)).collect()
    }

    pub(super) fn norm_vec(&mut self, len: usize, jitter: f32) -> Vec<f32> {
        (0..len).map(|_i| 1.0 + self.next_scaled(jitter)).collect()
    }
}

pub(super) fn ensure_crypto() {
    match rustls::crypto::CryptoProvider::install_default(
        rustls::crypto::aws_lc_rs::default_provider(),
    ) {
        Ok(()) => {}
        Err(err) => tracing::trace!(error = ?err, "rustls provider already set"),
    }
}

fn f32_slice_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7FFF_u32.wrapping_add(lsb));
        let [_, _, b0, b1] = rounded.to_le_bytes();
        out.extend_from_slice(&[b0, b1]);
    }
    out
}

pub(super) fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn write_shard(
    dir: &Path,
    shard_file: &str,
    dtype: DType,
    tensors: &[(String, Vec<usize>, Vec<f32>)],
    weight_map: &mut BTreeMap<String, String>,
    repo_files: &mut Vec<String>,
) -> TestResult {
    let mut decls = Vec::with_capacity(tensors.len());
    let mut payloads = Vec::with_capacity(tensors.len());
    for (name, shape, vals) in tensors {
        decls.push(DeclaredTensor::new(
            name.as_str(),
            dtype,
            Shape::new(shape)?,
        )?);
        let raw = if dtype == DType::BF16 {
            f32_slice_to_bf16_bytes(vals)
        } else {
            f32_slice_to_le_bytes(vals)
        };
        payloads.push((name.as_str(), raw));
        weight_map.insert(name.clone(), shard_file.to_owned());
    }
    let mut buf = Vec::new();
    let mut writer = SafeTensorsWriter::new(&mut buf, decls, BTreeMap::new())?;
    for (name, raw) in &payloads {
        writer.write_tensor(name, raw)?;
    }
    let _receipt = writer.finish()?;
    fs::write(dir.join(shard_file), buf)?;
    repo_files.push(shard_file.to_owned());
    Ok(())
}

pub(super) fn greedy_decode_monolithic(
    model: &Model,
    tokenizer: &dyn Tokenizer,
    prompt: &str,
    max_tokens: usize,
) -> TestResult<Vec<u32>> {
    let prompt_tokens = tokenizer.encode(prompt, true)?;
    let mut state = model.create_state();
    for ls in &mut state.layers {
        ls.set_kv_precision(flm_common::KvPrecision::F32);
    }
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    model.forward(&prompt_tokens, &mut state, &mut logits)?;
    let mut out = Vec::with_capacity(max_tokens);
    for step in 0..max_tokens {
        let tok = argmax_logits(&logits);
        out.push(tok);
        if step + 1 < max_tokens {
            model.step_token(tok, &mut state, Some(&mut logits))?;
        }
    }
    Ok(out)
}

/// Copies strictly the shard-filtered subset of files into a fresh node directory (so every
/// excluded shard — including the MTP shard on workers and all worker shards on head — is
/// physically absent on disk).
pub(super) fn materialize_filtered_node_dir(
    src_dir: &Path,
    repo_files: &[String],
    index_json: &str,
    filter: ShardLayerFilter,
) -> TestResult<(tempfile::TempDir, Vec<String>)> {
    let kept = filter_repo_files_for_shard(repo_files, index_json, filter)?;
    let node_dir = tempfile::tempdir()?;
    for rel in &kept {
        fs::copy(src_dir.join(rel), node_dir.path().join(rel))?;
    }
    Ok((node_dir, kept))
}

fn push_rand(
    out: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
    name: String,
    shape: &[usize],
    scale: f32,
    rng: &mut DetRng,
) {
    out.push((name, shape.to_vec(), rng.vec(shape.iter().product(), scale)));
}

fn push_norm(
    out: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
    name: String,
    dim: usize,
    jitter: f32,
    rng: &mut DetRng,
) {
    let vals = if jitter == 0.0 {
        vec![1.0; dim]
    } else {
        rng.norm_vec(dim, jitter)
    };
    out.push((name, vec![dim], vals));
}

fn deepseek_layer_tensors(
    layer_idx: usize,
    is_dense: bool,
    zero_residual_outputs: bool,
    rng: &mut DetRng,
) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let lp = format!("model.layers.{layer_idx}");
    let q_up = DS_HEADS * (DS_NOPE_DIM + DS_ROPE_DIM);
    let kv_a = DS_KV_LORA + DS_ROPE_DIM;
    let kv_up = DS_HEADS * (DS_NOPE_DIM + DS_V_DIM);
    let o_in = DS_HEADS * DS_V_DIM;
    let out_s = if zero_residual_outputs { 0.0 } else { 0.22 };
    let nj = if zero_residual_outputs { 0.0 } else { 0.12 };
    let mut ts = Vec::new();
    push_norm(
        &mut ts,
        format!("{lp}.input_layernorm.weight"),
        DS_HIDDEN,
        nj,
        rng,
    );
    push_norm(
        &mut ts,
        format!("{lp}.self_attn.q_a_layernorm.weight"),
        DS_Q_LORA,
        0.1,
        rng,
    );
    push_norm(
        &mut ts,
        format!("{lp}.self_attn.kv_a_layernorm.weight"),
        DS_KV_LORA,
        0.1,
        rng,
    );
    push_norm(
        &mut ts,
        format!("{lp}.post_attention_layernorm.weight"),
        DS_HIDDEN,
        nj,
        rng,
    );
    for (sfx, r, c, sc) in [
        ("self_attn.q_a_proj.weight", DS_Q_LORA, DS_HIDDEN, 0.2),
        ("self_attn.q_b_proj.weight", q_up, DS_Q_LORA, 0.2),
        ("self_attn.kv_a_proj_with_mqa.weight", kv_a, DS_HIDDEN, 0.2),
        ("self_attn.kv_b_proj.weight", kv_up, DS_KV_LORA, 0.2),
        ("self_attn.o_proj.weight", DS_HIDDEN, o_in, out_s),
    ] {
        push_rand(&mut ts, format!("{lp}.{sfx}"), &[r, c], sc, rng);
    }
    if is_dense {
        for (sfx, r, c, sc) in [
            ("mlp.gate_proj.weight", DS_DENSE_INTER, DS_HIDDEN, 0.2),
            ("mlp.up_proj.weight", DS_DENSE_INTER, DS_HIDDEN, 0.2),
            ("mlp.down_proj.weight", DS_HIDDEN, DS_DENSE_INTER, out_s),
        ] {
            push_rand(&mut ts, format!("{lp}.{sfx}"), &[r, c], sc, rng);
        }
    } else {
        push_rand(
            &mut ts,
            format!("{lp}.mlp.gate.weight"),
            &[DS_EXPERTS, DS_HIDDEN],
            0.2,
            rng,
        );
        push_rand(
            &mut ts,
            format!("{lp}.mlp.gate.expert_bias"),
            &[DS_EXPERTS],
            0.05,
            rng,
        );
        for (p, r, c, sc) in [
            ("gate_proj", DS_MOE_INTER, DS_HIDDEN, 0.2),
            ("up_proj", DS_MOE_INTER, DS_HIDDEN, 0.2),
            ("down_proj", DS_HIDDEN, DS_MOE_INTER, out_s),
        ] {
            push_rand(
                &mut ts,
                format!("{lp}.mlp.shared_experts.{p}.weight"),
                &[r, c],
                sc,
                rng,
            );
            push_rand(
                &mut ts,
                format!("{lp}.mlp.experts.{p}.weight"),
                &[DS_EXPERTS, r, c],
                sc,
                rng,
            );
        }
    }
    ts
}

pub(super) struct BuiltShardedCheckpoint {
    pub(super) dir: tempfile::TempDir,
    pub(super) repo_files: Vec<String>,
    pub(super) index_json: String,
    pub(super) mtp_shard_name: String,
}

/// Builds a 23-shard `DeepSeek-V3` MLA + MoE + `model.layers.20.*` (`num_nextn_predict_layers = 1`)
/// checkpoint on disk (`aligned_mtp = true` aligns `eh_proj = [I_H, 0_H]` + zero residual outputs
/// so MTP genuinely predicts the base model's greedy next token across multi-token chains;
/// `aligned_mtp = false` uses dense non-zero random weights that exercise mid-batch rejections).
pub(super) fn write_20_layer_deepseek_mtp_checkpoint(
    aligned_mtp: bool,
    seed: u64,
) -> TestResult<BuiltShardedCheckpoint> {
    let dir = tempfile::tempdir()?;
    let config = json!({
        "architectures": ["DeepseekV3ForCausalLM"],
        "model_type": "deepseek_v3",
        "hidden_size": DS_HIDDEN,
        "intermediate_size": DS_DENSE_INTER,
        "moe_intermediate_size": DS_MOE_INTER,
        "first_k_dense_replace": DS_FIRST_K_DENSE,
        "n_routed_experts": DS_EXPERTS,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "num_attention_heads": DS_HEADS,
        "num_hidden_layers": TWENTY_WORKERS,
        "num_nextn_predict_layers": 1,
        "vocab_size": DS_VOCAB,
        "max_position_embeddings": 512,
        "q_lora_rank": DS_Q_LORA,
        "kv_lora_rank": DS_KV_LORA,
        "qk_nope_head_dim": DS_NOPE_DIM,
        "qk_rope_head_dim": DS_ROPE_DIM,
        "v_head_dim": DS_V_DIM,
        "n_group": 2,
        "topk_group": 1,
        "routed_scaling_factor": 1.0,
        "norm_topk_prob": true,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "hidden_act": "silu"
    });
    fs::write(
        dir.path().join("config.json"),
        serde_json::to_vec_pretty(&config)?,
    )?;

    let mut rng = DetRng::new(seed);
    let mut weight_map = BTreeMap::new();
    let mut repo_files = vec!["config.json".to_owned(), FILE_SAFETENSORS_INDEX.to_owned()];
    let total_shards = TWENTY_WORKERS + 3;
    let shard_name = |i: usize| format!("model-{i:05}-of-{total_shards:05}.safetensors");

    let (embed_w, norm_w, lm_head_w, enorm_w, hnorm_w, eh_proj_w, sh_norm_w) = if aligned_mtp {
        // Basis token embeddings `embed[t, t] = 1.0`; `lm_head` cycles tokens across `8..60`
        // (avoiding EOS ids `0..4`), and `eh_proj = [I_H, 0_H]` selects `enorm(embed(t_{p+1}))`
        // (strictly verifying `[embed, hidden]` concatenation order!) so `MTP` predicts `t_{p+2}`,
        // `t_{p+3}`, `t_{p+4}` with 100% accuracy!
        let mut emb = vec![0.0_f32; DS_VOCAB * DS_HIDDEN];
        let mut head = vec![0.0_f32; DS_VOCAB * DS_HIDDEN];
        for tok in 0..DS_VOCAB {
            emb[tok * DS_HIDDEN + tok] = 1.0;
            let next_tok = 8 + ((tok.saturating_add(5)) % 48);
            head[next_tok * DS_HIDDEN + tok] = 4.0;
        }
        let mut eh = vec![0.0_f32; DS_HIDDEN * (2 * DS_HIDDEN)];
        for r in 0..DS_HIDDEN {
            eh[r * (2 * DS_HIDDEN) + r] = 1.0;
        }
        (
            emb,
            vec![1.0_f32; DS_HIDDEN],
            head,
            vec![1.0_f32; DS_HIDDEN],
            vec![1.0_f32; DS_HIDDEN],
            eh,
            vec![1.0_f32; DS_HIDDEN],
        )
    } else {
        // Suppress EOS ids `0..4` strongly so 12-token greedy & stochastic runs never stop early.
        let emb = rng.vec(DS_VOCAB * DS_HIDDEN, 0.35);
        let mut head = rng.vec(DS_VOCAB * DS_HIDDEN, 0.35);
        for eos_row in 0..4 {
            for col in 0..DS_HIDDEN {
                head[eos_row * DS_HIDDEN + col] = 0.0;
            }
        }
        (
            emb,
            rng.norm_vec(DS_HIDDEN, 0.15),
            head,
            rng.norm_vec(DS_HIDDEN, 0.15),
            rng.norm_vec(DS_HIDDEN, 0.15),
            rng.vec(DS_HIDDEN * 2 * DS_HIDDEN, 0.3),
            rng.norm_vec(DS_HIDDEN, 0.15),
        )
    };

    let dt = if aligned_mtp { DType::F32 } else { DType::BF16 };
    let mut put = |idx: usize, ts: &[(String, Vec<usize>, Vec<f32>)]| {
        write_shard(
            dir.path(),
            &shard_name(idx),
            dt,
            ts,
            &mut weight_map,
            &mut repo_files,
        )
    };
    put(
        1,
        &[(
            "model.embed_tokens.weight".into(),
            vec![DS_VOCAB, DS_HIDDEN],
            embed_w,
        )],
    )?;
    for l in 0..TWENTY_WORKERS {
        put(
            l + 2,
            &deepseek_layer_tensors(l, l < DS_FIRST_K_DENSE, aligned_mtp, &mut rng),
        )?;
    }
    put(
        TWENTY_WORKERS + 2,
        &[
            ("model.norm.weight".into(), vec![DS_HIDDEN], norm_w),
            (
                "lm_head.weight".into(),
                vec![DS_VOCAB, DS_HIDDEN],
                lm_head_w,
            ),
        ],
    )?;
    let mtp_idx = TWENTY_WORKERS;
    let mtp_shard_name = shard_name(TWENTY_WORKERS + 3);
    let mut mtp_ts = vec![
        (
            format!("model.layers.{mtp_idx}.enorm.weight"),
            vec![DS_HIDDEN],
            enorm_w,
        ),
        (
            format!("model.layers.{mtp_idx}.hnorm.weight"),
            vec![DS_HIDDEN],
            hnorm_w,
        ),
        (
            format!("model.layers.{mtp_idx}.eh_proj.weight"),
            vec![DS_HIDDEN, 2 * DS_HIDDEN],
            eh_proj_w,
        ),
        (
            format!("model.layers.{mtp_idx}.shared_head.norm.weight"),
            vec![DS_HIDDEN],
            sh_norm_w,
        ),
    ];
    mtp_ts.extend(deepseek_layer_tensors(
        mtp_idx,
        false,
        aligned_mtp,
        &mut rng,
    ));
    if !aligned_mtp {
        mtp_ts.retain(|(n, _, _)| !n.contains(".mlp.experts."));
        for e in 0..DS_EXPERTS {
            for (proj, r, c) in [
                ("gate_proj", DS_MOE_INTER, DS_HIDDEN),
                ("up_proj", DS_MOE_INTER, DS_HIDDEN),
                ("down_proj", DS_HIDDEN, DS_MOE_INTER),
            ] {
                push_rand(
                    &mut mtp_ts,
                    format!("model.layers.{mtp_idx}.mlp.experts.{e}.{proj}.weight"),
                    &[r, c],
                    0.22,
                    &mut rng,
                );
            }
        }
    }
    put(TWENTY_WORKERS + 3, &mtp_ts)?;

    let index_json = serde_json::to_string_pretty(&SafetensorsIndexJson { weight_map })?;
    fs::write(dir.path().join(FILE_SAFETENSORS_INDEX), &index_json)?;
    Ok(BuiltShardedCheckpoint {
        dir,
        repo_files,
        index_json,
        mtp_shard_name,
    })
}

fn qwen_moe_layer_tensors(
    lp: &str,
    rng: &mut DetRng,
    gated_and_per_expert: bool,
) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let q_base = QWEN_Q_HEADS * QWEN_HEAD_DIM;
    let q_rows = if gated_and_per_expert {
        2 * q_base
    } else {
        q_base
    };
    let kv_dim = QWEN_KV_HEADS * QWEN_HEAD_DIM;
    let mut ts = Vec::new();
    push_norm(
        &mut ts,
        format!("{lp}.input_layernorm.weight"),
        QWEN_HIDDEN,
        0.12,
        rng,
    );
    push_norm(
        &mut ts,
        format!("{lp}.self_attn.q_norm.weight"),
        QWEN_HEAD_DIM,
        0.1,
        rng,
    );
    push_norm(
        &mut ts,
        format!("{lp}.self_attn.k_norm.weight"),
        QWEN_HEAD_DIM,
        0.1,
        rng,
    );
    push_norm(
        &mut ts,
        format!("{lp}.post_attention_layernorm.weight"),
        QWEN_HIDDEN,
        0.12,
        rng,
    );
    for (sfx, r, c) in [
        ("self_attn.q_proj.weight", q_rows, QWEN_HIDDEN),
        ("self_attn.k_proj.weight", kv_dim, QWEN_HIDDEN),
        ("self_attn.v_proj.weight", kv_dim, QWEN_HIDDEN),
        ("self_attn.o_proj.weight", QWEN_HIDDEN, q_base),
        ("mlp.gate.weight", QWEN_EXPERTS, QWEN_HIDDEN),
        ("mlp.shared_expert_gate.weight", 1, QWEN_HIDDEN),
        (
            "mlp.shared_expert.gate_proj.weight",
            QWEN_SHARED_INTER,
            QWEN_HIDDEN,
        ),
        (
            "mlp.shared_expert.up_proj.weight",
            QWEN_SHARED_INTER,
            QWEN_HIDDEN,
        ),
        (
            "mlp.shared_expert.down_proj.weight",
            QWEN_HIDDEN,
            QWEN_SHARED_INTER,
        ),
    ] {
        push_rand(&mut ts, format!("{lp}.{sfx}"), &[r, c], 0.2, rng);
    }
    for (p, r, c) in [
        ("gate_proj", QWEN_MOE_INTER, QWEN_HIDDEN),
        ("up_proj", QWEN_MOE_INTER, QWEN_HIDDEN),
        ("down_proj", QWEN_HIDDEN, QWEN_MOE_INTER),
    ] {
        if gated_and_per_expert {
            for e in 0..QWEN_EXPERTS {
                push_rand(
                    &mut ts,
                    format!("{lp}.mlp.experts.{e}.{p}.weight"),
                    &[r, c],
                    0.2,
                    rng,
                );
            }
        } else {
            push_rand(
                &mut ts,
                format!("{lp}.mlp.experts.{p}.weight"),
                &[QWEN_EXPERTS, r, c],
                0.2,
                rng,
            );
        }
    }
    ts
}

/// Builds a 23-shard `Qwen3-Next` / `Qwen3.5` MoE checkpoint (`Qwen3_5_MoeForCausalLM`) with gated
/// full-attention GQA (`attn_output_gate = true`), `q_norm`/`k_norm`, gated `shared_expert`, and
/// dedicated `mtp.{pre_fc_norm_embedding,pre_fc_norm_hidden,fc,norm,layers.0.*}` (`mtp_num_hidden_layers = 1`).
pub(super) fn write_20_layer_qwen_mtp_checkpoint(seed: u64) -> TestResult<BuiltShardedCheckpoint> {
    let dir = tempfile::tempdir()?;
    let config = json!({
        "architectures": ["Qwen3_5_MoeForCausalLM"],
        "model_type": "qwen3_5_moe",
        "hidden_size": QWEN_HIDDEN,
        "moe_intermediate_size": QWEN_MOE_INTER,
        "shared_expert_intermediate_size": QWEN_SHARED_INTER,
        "num_experts": QWEN_EXPERTS,
        "num_experts_per_tok": 2,
        "num_hidden_layers": TWENTY_WORKERS,
        "mtp_num_hidden_layers": 1,
        "num_attention_heads": QWEN_Q_HEADS,
        "num_key_value_heads": QWEN_KV_HEADS,
        "head_dim": QWEN_HEAD_DIM,
        "attn_output_gate": false,
        "vocab_size": QWEN_VOCAB,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-6,
        "rope_theta": 100_000.0,
        "tie_word_embeddings": false
    });
    fs::write(
        dir.path().join("config.json"),
        serde_json::to_vec_pretty(&config)?,
    )?;

    let mut rng = DetRng::new(seed);
    let mut weight_map = BTreeMap::new();
    let mut repo_files = vec!["config.json".to_owned(), FILE_SAFETENSORS_INDEX.to_owned()];
    let total_shards = TWENTY_WORKERS + 3;
    let shard_name = |i: usize| format!("model-{i:05}-of-{total_shards:05}.safetensors");

    let mut put = |idx: usize, ts: &[(String, Vec<usize>, Vec<f32>)]| {
        write_shard(
            dir.path(),
            &shard_name(idx),
            DType::BF16,
            ts,
            &mut weight_map,
            &mut repo_files,
        )
    };
    put(
        1,
        &[(
            "model.embed_tokens.weight".into(),
            vec![QWEN_VOCAB, QWEN_HIDDEN],
            rng.vec(QWEN_VOCAB * QWEN_HIDDEN, 0.35),
        )],
    )?;
    for l in 0..TWENTY_WORKERS {
        put(
            l + 2,
            &qwen_moe_layer_tensors(&format!("model.layers.{l}"), &mut rng, false),
        )?;
    }
    let mut lm_head = rng.vec(QWEN_VOCAB * QWEN_HIDDEN, 0.35);
    lm_head[..4 * QWEN_HIDDEN].fill(0.0);
    put(
        TWENTY_WORKERS + 2,
        &[
            (
                "model.norm.weight".into(),
                vec![QWEN_HIDDEN],
                rng.norm_vec(QWEN_HIDDEN, 0.12),
            ),
            (
                "lm_head.weight".into(),
                vec![QWEN_VOCAB, QWEN_HIDDEN],
                lm_head,
            ),
        ],
    )?;
    let mtp_shard_name = shard_name(TWENTY_WORKERS + 3);
    let mut mtp_ts = Vec::new();
    for norm_nm in [
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.norm.weight",
    ] {
        push_norm(&mut mtp_ts, norm_nm.to_owned(), QWEN_HIDDEN, 0.15, &mut rng);
    }
    push_rand(
        &mut mtp_ts,
        "mtp.fc.weight".to_owned(),
        &[QWEN_HIDDEN, 2 * QWEN_HIDDEN],
        0.25,
        &mut rng,
    );
    mtp_ts.extend(qwen_moe_layer_tensors("mtp.layers.0", &mut rng, true));
    put(TWENTY_WORKERS + 3, &mtp_ts)?;

    let index_json = serde_json::to_string_pretty(&SafetensorsIndexJson { weight_map })?;
    fs::write(dir.path().join(FILE_SAFETENSORS_INDEX), &index_json)?;
    Ok(BuiltShardedCheckpoint {
        dir,
        repo_files,
        index_json,
        mtp_shard_name,
    })
}
