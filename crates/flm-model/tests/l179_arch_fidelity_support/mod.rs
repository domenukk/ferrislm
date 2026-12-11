//! Shared synthetic checkpoint builders and GPU parity helpers for `L179.C` integration tests.

use std::{collections::BTreeMap, path::Path};

use serde::Serialize;

use super::*;

pub(crate) const TEST_HIDDEN: usize = 64;
pub(crate) const TEST_INTER: usize = 128;
pub(crate) const TEST_VOCAB: usize = 256;
pub(crate) const TEST_HEADS: usize = 2;
pub(crate) const TEST_KV_HEADS: usize = 2;
pub(crate) const TEST_HEAD_DIM: usize = 32;
pub(crate) const TEST_GROUP_SIZE: usize = 64;
pub(crate) const TEST_NUM_EXPERTS: usize = 4;
pub(crate) const TEST_TOP_K: usize = 2;
pub(crate) const GPU_ARENA_WORDS: usize = 256 * 1024;
pub(crate) const DEFAULT_SEED: u64 = 0x179C_2026;
pub(crate) const HIGH_SIGNAL_SEED: u64 = 0x51A1_179C_D00D;
pub(crate) const HIGH_SIGNAL_Q4_SCALE: f32 = 0.046_875;
pub(crate) const HIGH_SIGNAL_Q4_BIAS: f32 = -7.5 * HIGH_SIGNAL_Q4_SCALE;
pub(crate) const HIGH_SIGNAL_HEAD_SCALE: f32 = 0.0625;
pub(crate) const HIGH_SIGNAL_HEAD_BIAS: f32 = -7.5 * HIGH_SIGNAL_HEAD_SCALE;
pub(crate) const ISOLATED_RESIDUAL_MULT: f32 = 0.25;
pub(crate) const ISOLATED_ATTN_MULT: f32 = 1.5;
pub(crate) const FAST_NOPE_CONTRAST_THETA: f64 = 16.0;
pub(crate) const PARTIAL_ROTARY_HALF: f64 = 0.5;
pub(crate) const TOL_QUANT_GPU_PARITY: f32 = 5e-3;
pub(crate) const TOL_F32_GPU_PARITY: f32 = 1e-4;
pub(crate) const MIN_ISOLATED_SENSITIVITY_DELTA: f32 = 0.05;
pub(crate) const TOL_RECURRENT_GPU_PARITY: f32 = 1e-4;
pub(crate) const TOL_EXACT_F32: f32 = 1e-6;
pub(crate) const MIN_NON_VACUOUS_LOGIT_DELTA: f32 = 0.20;
pub(crate) const MULTI_POS_PROMPT: [u32; 12] = [3, 11, 19, 27, 41, 58, 73, 89, 104, 131, 167, 211];
pub(crate) const LCG_MULT: u64 = 6_364_136_223_846_793_005;
pub(crate) const LCG_INC: u64 = 1_442_695_040_888_963_407;
pub(crate) const LCG_XOR: u64 = 0x9E37_79B9_7F4A_7C15;

#[derive(Serialize)]
pub(crate) struct StMetadata {
    format: &'static str,
}

#[derive(Serialize)]
pub(crate) struct StTensorEntry<'a> {
    dtype: &'static str,
    shape: &'a [usize],
    data_offsets: [usize; 2],
}

#[derive(Serialize)]
#[serde(untagged)]
pub(crate) enum StHeaderEntry<'a> {
    Meta(StMetadata),
    Tensor(StTensorEntry<'a>),
}

pub(crate) fn init_vulkan_device()
-> flm_common::Result<(Arc<Context>, Arc<dyn ComputeDevice>, KernelRegistry)> {
    let vk = Arc::new(Context::new().map_err(|e| Error::Compute(e.to_string()))?);
    println!(
        "[L179.C] Active Vulkan compute device: {}",
        vk.device_info().name
    );
    let dev: Arc<dyn ComputeDevice> = vk.clone();
    let registry = KernelRegistry::new(Arc::clone(&dev))?;
    Ok((vk, dev, registry))
}

/// Write a zero-mean, high-signal 4-bit synthetic checkpoint so residual sub-layers and
/// rotary/NoPE phase rotations induce `O(1.0)` logit deltas (`> 40x` above `5e-3` GPU parity tol).
pub(crate) fn write_balanced_q4_checkpoint(
    dir: &Path,
    cfg_json: &serde_json::Value,
    tensors: &[SyntheticTensor],
    seed: u64,
) -> flm_common::Result<()> {
    std::fs::create_dir_all(dir).map_err(Error::Io)?;
    let cfg_str = serde_json::to_string_pretty(cfg_json).map_err(Error::Json)?;
    std::fs::write(dir.join("config.json"), cfg_str.as_bytes()).map_err(Error::Io)?;

    let mut header: BTreeMap<String, StHeaderEntry<'_>> = BTreeMap::new();
    header.insert(
        "__metadata__".to_owned(),
        StHeaderEntry::Meta(StMetadata { format: "pt" }),
    );
    let mut offset = 0usize;
    for t in tensors {
        let bytes = t.shape.iter().product::<usize>() * t.dtype.size_bytes();
        let next = offset + bytes;
        header.insert(
            t.name.clone(),
            StHeaderEntry::Tensor(StTensorEntry {
                dtype: t.dtype.as_safetensors_str(),
                shape: &t.shape,
                data_offsets: [offset, next],
            }),
        );
        offset = next;
    }
    let header_bytes = serde_json::to_vec(&header).map_err(Error::Json)?;
    let header_len = u64::try_from(header_bytes.len()).map_err(|e| Error::Config(e.to_string()))?;

    let mut blob = Vec::with_capacity(size_of::<u64>() + header_bytes.len() + offset);
    blob.extend_from_slice(&header_len.to_le_bytes());
    blob.extend_from_slice(&header_bytes);

    let mut state = seed ^ LCG_XOR;
    let scale_bytes = bf16::from_f32(HIGH_SIGNAL_Q4_SCALE).to_le_bytes();
    let bias_bytes = bf16::from_f32(HIGH_SIGNAL_Q4_BIAS).to_le_bytes();
    let head_scale_bytes = bf16::from_f32(HIGH_SIGNAL_HEAD_SCALE).to_le_bytes();
    let head_bias_bytes = bf16::from_f32(HIGH_SIGNAL_HEAD_BIAS).to_le_bytes();
    let norm_bf16 = bf16::from_f32(1.0).to_le_bytes();

    for t in tensors {
        let numel: usize = t.shape.iter().product();
        let is_norm = t.name.contains("norm");
        let is_head = t.name.contains("lm_head");
        let is_scale = t.name.ends_with(".scales");
        let is_bias = t.name.ends_with(".biases");
        match t.dtype {
            DType::U32 => {
                for _ in 0..numel {
                    state = state.wrapping_mul(LCG_MULT).wrapping_add(LCG_INC);
                    let word = (state >> 32) as u32;
                    blob.extend_from_slice(&word.to_le_bytes());
                }
            }
            DType::BF16 => {
                let pat = if is_norm {
                    norm_bf16
                } else if is_scale {
                    if is_head {
                        head_scale_bytes
                    } else {
                        scale_bytes
                    }
                } else if is_bias {
                    if is_head { head_bias_bytes } else { bias_bytes }
                } else {
                    bf16::from_f32(0.0).to_le_bytes()
                };
                for _ in 0..numel {
                    blob.extend_from_slice(&pat);
                }
            }
            DType::F32 => {
                let val: f32 = if is_norm { 1.0 } else { 0.0 };
                for _ in 0..numel {
                    blob.extend_from_slice(&val.to_le_bytes());
                }
            }
            other => {
                return Err(Error::Config(format!(
                    "unexpected synthetic dtype {other:?} for '{}'",
                    t.name
                )));
            }
        }
    }

    std::fs::write(dir.join("model.safetensors"), &blob).map_err(Error::Io)
}

pub(crate) fn make_deterministic_quant_linear(
    in_features: usize,
    out_features: usize,
    seed: u64,
) -> QuantLinear {
    let words_per_row = in_features.div_euclid(8);
    let groups_per_row = in_features.div_euclid(TEST_GROUP_SIZE);
    let total_words = out_features * words_per_row;
    let total_groups = out_features * groups_per_row;

    let mut state = seed ^ LCG_XOR;
    let mut w_q = Vec::with_capacity(total_words);
    for _ in 0..total_words {
        state = state.wrapping_mul(LCG_MULT).wrapping_add(LCG_INC);
        w_q.push((state >> 32) as u32);
    }
    let scales = vec![bf16::from_f32(0.015_625); total_groups];
    let biases = vec![bf16::from_f32(-0.109_375); total_groups];
    QuantLinear::new(
        in_features,
        out_features,
        TEST_GROUP_SIZE,
        w_q,
        scales,
        biases,
    )
}

pub(crate) fn build_tiny_moe_model(ctx: Arc<dyn ComputeDevice>) -> flm_common::Result<Model> {
    let plan = LayerPlan::new(
        LayerIdx::new(0),
        AttentionKind::Gqa,
        CfgIdx::new(0),
        MlpKind::Moe,
        CfgIdx::new(0),
    );
    let gqa = GqaAttention::new(
        GqaConfig {
            num_heads: TEST_HEADS,
            num_kv_heads: TEST_KV_HEADS,
            head_dim: TEST_HEAD_DIM,
            softcap: 0.0,
            sliding_window: 0,
            rope_theta: 10_000.0,
            rope_style: RopeStyle::Neox,
            attn_output_gate: false,
            partial_rotary_factor: 1.0,
        },
        GqaProjections {
            q_proj: make_deterministic_quant_linear(TEST_HIDDEN, TEST_HIDDEN, 10),
            k_proj: make_deterministic_quant_linear(TEST_HIDDEN, TEST_HIDDEN, 11),
            v_proj: make_deterministic_quant_linear(TEST_HIDDEN, TEST_HIDDEN, 12),
            o_proj: make_deterministic_quant_linear(TEST_HIDDEN, TEST_HIDDEN, 13),
            q_norm: None,
            k_norm: None,
        },
    );
    let mut experts = Vec::with_capacity(TEST_NUM_EXPERTS);
    for e in 0..TEST_NUM_EXPERTS {
        let base = 100 + (e as u64) * 10;
        experts.push(ExpertBundle::new(
            e,
            make_deterministic_quant_linear(TEST_HIDDEN, TEST_INTER, base + 1),
            make_deterministic_quant_linear(TEST_HIDDEN, TEST_INTER, base + 2),
            make_deterministic_quant_linear(TEST_INTER, TEST_HIDDEN, base + 3),
        ));
    }
    let mut moe = MoeBlock::new(
        vec![0.05_f32; TEST_NUM_EXPERTS * TEST_HIDDEN],
        vec![0.0_f32; TEST_NUM_EXPERTS],
        make_deterministic_quant_linear(TEST_HIDDEN, TEST_INTER, 50),
        make_deterministic_quant_linear(TEST_HIDDEN, TEST_INTER, 51),
        make_deterministic_quant_linear(TEST_INTER, TEST_HIDDEN, 52),
        experts,
    )?;
    moe.top_k = TEST_TOP_K;
    moe.is_softmax_routing = true;

    let layer = DecoderLayer {
        layer_idx: LayerIdx::new(0),
        plan,
        input_layernorm: RmsNorm::unity(TEST_HIDDEN),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Gqa(gqa),
        post_attention_layernorm: RmsNorm::unity(TEST_HIDDEN),
        post_feedforward_layernorm: None,
        mlp: MlpModule::Moe(moe),
        prerouter: None,
    };
    let spec = ModelSpec {
        arch: ArchId::BAILING,
        dims: Dims {
            vocab_size: TEST_VOCAB,
            hidden_size: TEST_HIDDEN,
            num_hidden_layers: 1,
            max_position_embeddings: 512,
            tie_word_embeddings: false,
        },
        norm: NormSpec {
            kind: NormKind::RmsNorm,
            eps: 1e-6,
        },
        attn_cfgs: vec![AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(TEST_HEADS),
            kv_heads: HeadCount::new(TEST_KV_HEADS),
            head_dim: TEST_HEAD_DIM,
            qkv_bias: false,
            qk_norm: None,
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: GqaRopeMode::Rotary,
        })],
        mlp_cfgs: vec![MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(TEST_NUM_EXPERTS),
            top_k: ExpertCount::new(TEST_TOP_K),
            intermediate: TEST_INTER,
            shared: Some(SharedExpertSpec {
                intermediate: TEST_INTER,
                gated: true,
            }),
            routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
            layout: ExpertLayout::Stacked,
            act: ActKind::Swiglu,
        })],
        layers: vec![plan],
        rope: RopeSpec {
            theta: 10_000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        quant: QuantScheme::Affine4Bit {
            group_size: TEST_GROUP_SIZE,
        },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::for_arch(ArchId::BAILING),
    };
    let cfg = BailingConfig::from_spec(&spec);

    Ok(Model::new(
        ctx,
        cfg,
        vec![plan],
        make_deterministic_quant_linear(TEST_HIDDEN, TEST_VOCAB, 1),
        vec![layer],
        RmsNorm::unity(TEST_HIDDEN),
        make_deterministic_quant_linear(TEST_HIDDEN, TEST_VOCAB, 2),
    ))
}

pub(crate) fn run_cpu_and_gpu_forward(
    dev: &Arc<dyn ComputeDevice>,
    registry: &KernelRegistry,
    model: &Model,
    tokens: &[u32],
) -> flm_common::Result<(Vec<f32>, Vec<f32>)> {
    let mut cpu_state = model.create_state();
    let mut cpu_logits = vec![0.0_f32; model.config.vocab_size];
    flm_quant::q8_act::with_exact_f32_activations(|| {
        model.forward(tokens, &mut cpu_state, &mut cpu_logits)
    })?;
    let gpu_logits = run_gpu_record_forward_sequence(dev, registry, model, tokens)?;
    Ok((cpu_logits, gpu_logits))
}

pub(crate) fn run_gpu_record_forward_sequence(
    dev: &Arc<dyn ComputeDevice>,
    registry: &KernelRegistry,
    model: &Model,
    tokens: &[u32],
) -> flm_common::Result<Vec<f32>> {
    let weights = GraphWeights::upload(model)?;
    let hidden = model.config.hidden_size;
    let vocab = model.config.vocab_size;
    let h_buf = dev
        .storage::<f32>(hidden)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let arena = dev
        .storage::<u32>(GPU_ARENA_WORDS)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let out_logits_buf = dev
        .storage::<f32>(vocab)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let counter_buf = dev
        .storage_from(&[0_u32])
        .map_err(|e| Error::Compute(e.to_string()))?;

    let mut state: ModelState = model.create_state();
    state.allocate_device(dev.as_ref(), tokens.len() + 8)?;

    let mut embedded = vec![0.0_f32; hidden];
    let mut logits = vec![0.0_f32; vocab];

    for &tok in tokens {
        model
            .word_embeddings
            .dequant_row(tok as usize, &mut embedded);
        h_buf
            .write(&embedded)
            .map_err(|e| Error::Compute(e.to_string()))?;
        let params = ForwardParams {
            region_pool: None,
            kernels: registry,
            weights: &weights,
            state: &mut state,
            h_buf: &h_buf,
            arena: &arena,
            out_logits: &out_logits_buf,
            hidden_clip: model.hidden_clip,
            clip_counter_buf: Some(&counter_buf),
            out_token_id: None,
            slot_pool: None,
            profiler: None,
            taps: None,
        };
        let mut cmd =
            CommandStream::recording(Arc::clone(dev)).map_err(|e| Error::Compute(e.to_string()))?;
        model.record_forward(&mut cmd, &params)?;
        cmd.submit_and_wait()
            .map_err(|e| Error::Compute(e.to_string()))?;
        for layer_state in &mut state.layers {
            match layer_state {
                LayerState::Mla(cache) => cache.advance(),
                LayerState::Gqa(cache) => cache.advance(),
                LayerState::Kda { .. } | LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {}
            }
        }
        out_logits_buf
            .read_into(&mut logits)
            .map_err(|e| Error::Compute(e.to_string()))?;
    }
    Ok(logits)
}

pub(crate) fn load_balanced_model(
    dev: &Arc<dyn ComputeDevice>,
    cfg_json: &serde_json::Value,
    tensors: &[SyntheticTensor],
    seed: u64,
) -> flm_common::Result<(TempDir, Model)> {
    let dir = TempDir::new().map_err(Error::Io)?;
    write_balanced_q4_checkpoint(dir.path(), cfg_json, tensors, seed)?;
    let model = load_model_from_dir(Arc::clone(dev), dir.path())?;
    Ok((dir, model))
}

pub(crate) fn base_4layer_cfg(
    arch_class: &str,
    model_type: &str,
    rope_theta: f64,
) -> serde_json::Value {
    json!({
        "architectures": [arch_class],
        "model_type": model_type,
        "hidden_size": TEST_HIDDEN,
        "intermediate_size": TEST_INTER,
        "num_attention_heads": TEST_HEADS,
        "num_key_value_heads": TEST_KV_HEADS,
        "head_dim": TEST_HEAD_DIM,
        "num_hidden_layers": 4,
        "vocab_size": TEST_VOCAB,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-5,
        "rope_theta": rope_theta,
        "tie_word_embeddings": false,
        "quantization_config": {
            "quant_method": "affine",
            "bits": 4,
            "group_size": TEST_GROUP_SIZE
        }
    })
}

pub(crate) fn with_json_fields(
    mut base: serde_json::Value,
    extras: &[(&str, serde_json::Value)],
) -> serde_json::Value {
    if let Some(map) = base.as_object_mut() {
        for (k, v) in extras {
            map.insert((*k).to_owned(), v.clone());
        }
    }
    base
}

pub(crate) fn greedy_argmax(logits: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx
}

pub(crate) fn write_high_contrast_f32_checkpoint(
    dir: &Path,
    config_json: &str,
    tensors: &[SyntheticTensor],
    seed: u64,
) {
    write_synthetic_checkpoint(dir, config_json, tensors).expect("write base f32 checkpoint");
    let st_path = dir.join("model.safetensors");
    let raw = std::fs::read(&st_path).expect("read base safetensors");
    let header_len = usize::try_from(u64::from_le_bytes(
        raw[..8].try_into().expect("8-byte header length"),
    ))
    .expect("header_len fits usize");
    let header: serde_json::Value =
        serde_json::from_slice(&raw[8..8 + header_len]).expect("parse safetensors header");
    let mut patched = raw;
    let payload_base = 8 + header_len;
    for tensor in tensors {
        assert_eq!(tensor.dtype, DType::F32, "expected F32 tensor");
        let offsets = header[&tensor.name]["data_offsets"]
            .as_array()
            .expect("data_offsets array");
        let start = payload_base + usize::try_from(offsets[0].as_u64().expect("start")).expect("s");
        let end = payload_base + usize::try_from(offsets[1].as_u64().expect("end")).expect("e");
        let is_norm = tensor.name.contains("norm");
        let mut state = seed
            ^ tensor
                .name
                .bytes()
                .fold(0xCBF2_9CE4_8422_2325_u64, |acc, b| {
                    (acc ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
                });
        for chunk in patched[start..end].as_chunks_mut::<4>().0 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let [_, _, _, _, _, b5, b6, b7] = state.to_le_bytes();
            let raw24 = f32::from(u16::from_le_bytes([b6, b7])) * 256.0_f32 + f32::from(b5);
            let unit = (raw24 - 8_388_608.0_f32) / 8_388_608.0_f32;
            let val = if is_norm {
                1.0_f32 + 0.15_f32 * unit
            } else {
                0.42_f32 * unit
            };
            chunk.copy_from_slice(&val.to_le_bytes());
        }
    }
    std::fs::write(&st_path, patched).expect("overwrite high-contrast f32 safetensors");
}

pub(crate) fn scratch_capacities(state: &ModelState) -> [usize; 7] {
    [
        state.h.capacity(),
        state.h_norm.capacity(),
        state.h_attn.capacity(),
        state.m_in.capacity(),
        state.h_mlp.capacity(),
        state.last_hidden.capacity(),
        state.final_normed.capacity(),
    ]
}
