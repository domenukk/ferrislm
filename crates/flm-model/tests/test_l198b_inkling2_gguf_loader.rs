// verification-level: V0
//! Gate R integration tests for `InklingGgufHeader` and `InklingGgufReader` (`Track L198.B-2`),
//! covering both synthetic strict-validation fixtures and the real `15.47 GiB`
//! `Inkling-2-Mini-UD-Q4_K_M.gguf` checkpoint when present on disk.

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

use flm_common::{Error, Result, SparseCentroidMode, SparseKvMode, SparseKvPolicy};
use flm_model::{
    arch::inkling::{
        GGUF_ARCH_INKLING2_LOOP, GGUF_KEY_ATTN_RES_BLOCK_SIZE, GGUF_KEY_BLOCK_COUNT,
        GGUF_KEY_CONTEXT_LENGTH, GGUF_KEY_EMBEDDING_LENGTH, GGUF_KEY_EXPERT_COUNT,
        GGUF_KEY_EXPERT_FEED_FORWARD_LENGTH, GGUF_KEY_EXPERT_USED_COUNT,
        GGUF_KEY_EXPERT_WEIGHTS_SCALE, GGUF_KEY_FEED_FORWARD_LENGTH,
        GGUF_KEY_FINAL_LOGIT_SOFTCAPPING, GGUF_KEY_GENERAL_ARCHITECTURE, GGUF_KEY_HEAD_COUNT,
        GGUF_KEY_HEAD_COUNT_KV, GGUF_KEY_KEY_LENGTH, GGUF_KEY_LOG_SCALE_ALPHA,
        GGUF_KEY_LOG_SCALE_FLOOR, GGUF_KEY_LOOP_COUNT, GGUF_KEY_LOOP_END, GGUF_KEY_LOOP_GATE_RANK,
        GGUF_KEY_LOOP_START, GGUF_KEY_LOOP_VARYING, GGUF_KEY_QK_CLIP, GGUF_KEY_RELATIVE_CLIP,
        GGUF_KEY_RELATIVE_EXTENT, GGUF_KEY_RELATIVE_LENGTH, GGUF_KEY_RMS_EPSILON,
        GGUF_KEY_ROPE_DIMENSION_COUNT, GGUF_KEY_SHORTCONV_L_CACHE, GGUF_KEY_SITU_BETA,
        GGUF_KEY_SITU_LINEAR_BETA, GGUF_KEY_SLIDING_WINDOW, GGUF_KEY_VOCAB_SIZE,
    },
    modules::{
        looped_core::{
            CartridgeExportMetadata, InklingGgufHeader, InklingGgufReader, InklingGgufRunner,
            LoopedKvBank, compute_tensor_stats, situ_activation, softcapped_swiglu,
        },
        sparse_kv::{CARTRIDGE_HEADER_BYTES, COLD_PAGE_ALIGNMENT_BYTES, FlmKvCartridge},
    },
};
use flm_quant::{f32_to_bf16_bits, f32_to_f16_bits, quantize_nvfp4_row_to_vec};
use flm_safetensors::{
    GGUF_DEFAULT_ALIGNMENT, GgufMappedStore, GgufMetadataValue, GgufTensorType, build_gguf_v3_bytes,
};
use flm_tokenizer::bpe_constants::bytes_to_unicode;
use serde::Deserialize;

const MINI_LAYERS: usize = 3;
const MINI_HIDDEN: usize = 64;
const MINI_INTER: usize = 64;
const MINI_VOCAB: usize = 8;
const MINI_Q_HEADS: usize = 4;
const MINI_KV_HEADS: usize = 2;
const MINI_HEAD_DIM: usize = 16;
const MINI_EXPERTS: usize = 2;
const MINI_TOP_K: usize = 1;
const MINI_LOOP_START: usize = 1;
const MINI_LOOP_END: usize = 2;
const MINI_LOOP_COUNT: usize = 2;
const MINI_GATE_RANK: usize = 8;
const MINI_SCONV: usize = 4;
const MINI_D_REL: usize = 4;
const MINI_REL_EXTENT: usize = 8;
const MINI_ATTN_RES_BLOCK: usize = 3;
const MINI_SLIDING_WINDOW: usize = 16;
const MINI_CONTEXT_LEN: usize = 128;
const MINI_SCALE_EXP0: f32 = 0.05;
const MINI_SCALE_EXP1: f32 = 0.125;
const MINI_SWA_PATTERN_KEY: &str = "inkling2_loop.attention.sliding_window_pattern";
const SCALE_REL_TOL: f32 = 1.0e-5;

const REAL_MODEL_REL_DIR: &str = "models";
const REAL_MODEL_SUBDIR: &str = "inkling-2-mini-q4km";
const REAL_MODEL_FILENAME: &str = "Inkling-2-Mini-UD-Q4_K_M.gguf";
const REAL_EXPECTED_TENSORS: usize = 744;
const REAL_EXPECTED_PHYSICAL_LAYERS: usize = 24;
const REAL_EXPECTED_LOGICAL_LAYERS: usize = 48;
const REAL_EXPECTED_CORE_START: usize = 6;
const REAL_EXPECTED_CORE_END: usize = 18;
const REAL_EXPECTED_PASSES: usize = 3;
const REAL_EXPECTED_NVFP4_TENSORS: usize = 40;
const REAL_EXPECTED_F32_TENSORS: usize = 518;
const REAL_EXPECTED_Q8_0_TENSORS: usize = 150;
const REAL_EXPECTED_Q5K_TENSORS: usize = 4;
const REAL_EXPECTED_BF16_TENSORS: usize = 32;
const REAL_EXPECTED_HIDDEN: usize = 2304;
const REAL_EXPECTED_DOWN_EXPERT_ELEMS: usize = 1152 * 2304;
const REAL_EXPECTED_GATE_UP_EXPERT_ELEMS: usize = 2304 * 2304;
const REAL_DOWN_EXPS_WEIGHT: &str = "blk.0.ffn_down_exps.weight";
const REAL_GATE_UP_EXPS_WEIGHT: &str = "blk.0.ffn_gate_up_exps.weight";
const REAL_TEST_TOKEN_ID: u32 = 1;
const REAL_WEIGHT_RMS_MIN: f32 = 0.005;
const REAL_WEIGHT_RMS_MAX: f32 = 0.25;

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    out
}

fn seeded_vec(len: usize, seed: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for idx in 0..len {
        let [rem, ..] = (idx % 97).to_le_bytes();
        out.push(((f32::from(rem) + seed) * 0.11).sin() * 0.5);
    }
    out
}

fn mini_metadata() -> Vec<(&'static str, GgufMetadataValue)> {
    vec![
        (
            GGUF_KEY_GENERAL_ARCHITECTURE,
            GgufMetadataValue::String(GGUF_ARCH_INKLING2_LOOP.to_owned()),
        ),
        (GGUF_KEY_BLOCK_COUNT, GgufMetadataValue::U32(3)),
        (GGUF_KEY_CONTEXT_LENGTH, GgufMetadataValue::U32(128)),
        (GGUF_KEY_EMBEDDING_LENGTH, GgufMetadataValue::U32(64)),
        (GGUF_KEY_FEED_FORWARD_LENGTH, GgufMetadataValue::U32(64)),
        (
            GGUF_KEY_EXPERT_FEED_FORWARD_LENGTH,
            GgufMetadataValue::U32(64),
        ),
        (
            GGUF_KEY_HEAD_COUNT,
            GgufMetadataValue::I32Array(vec![4, 4, 4]),
        ),
        (
            GGUF_KEY_HEAD_COUNT_KV,
            GgufMetadataValue::I32Array(vec![2, 2, 2]),
        ),
        (GGUF_KEY_KEY_LENGTH, GgufMetadataValue::U32(16)),
        (GGUF_KEY_RMS_EPSILON, GgufMetadataValue::F32(1.0e-6)),
        (GGUF_KEY_EXPERT_COUNT, GgufMetadataValue::U32(2)),
        (GGUF_KEY_EXPERT_USED_COUNT, GgufMetadataValue::U32(1)),
        (GGUF_KEY_LOOP_COUNT, GgufMetadataValue::U32(2)),
        (GGUF_KEY_LOOP_START, GgufMetadataValue::U32(1)),
        (GGUF_KEY_LOOP_END, GgufMetadataValue::U32(2)),
        (GGUF_KEY_LOOP_GATE_RANK, GgufMetadataValue::U32(8)),
        (GGUF_KEY_LOOP_VARYING, GgufMetadataValue::Bool(false)),
        (GGUF_KEY_VOCAB_SIZE, GgufMetadataValue::U32(8)),
        (GGUF_KEY_ROPE_DIMENSION_COUNT, GgufMetadataValue::U32(0)),
        (GGUF_KEY_SLIDING_WINDOW, GgufMetadataValue::U32(16)),
        (
            MINI_SWA_PATTERN_KEY,
            GgufMetadataValue::BoolArray(vec![true, true, false]),
        ),
        (GGUF_KEY_SHORTCONV_L_CACHE, GgufMetadataValue::U32(4)),
        (GGUF_KEY_EXPERT_WEIGHTS_SCALE, GgufMetadataValue::F32(8.0)),
        (GGUF_KEY_SITU_BETA, GgufMetadataValue::F32(4.0)),
        (GGUF_KEY_SITU_LINEAR_BETA, GgufMetadataValue::F32(25.0)),
        (GGUF_KEY_ATTN_RES_BLOCK_SIZE, GgufMetadataValue::U32(3)),
        (
            GGUF_KEY_FINAL_LOGIT_SOFTCAPPING,
            GgufMetadataValue::F32(30.0),
        ),
        (GGUF_KEY_RELATIVE_LENGTH, GgufMetadataValue::U32(4)),
        (GGUF_KEY_RELATIVE_EXTENT, GgufMetadataValue::U32(8)),
        (GGUF_KEY_QK_CLIP, GgufMetadataValue::F32(22.0)),
        (GGUF_KEY_RELATIVE_CLIP, GgufMetadataValue::F32(8.0)),
        (GGUF_KEY_LOG_SCALE_FLOOR, GgufMetadataValue::U32(64)),
        (GGUF_KEY_LOG_SCALE_ALPHA, GgufMetadataValue::F32(0.1)),
    ]
}

type TensorFixture = (String, Vec<u64>, GgufTensorType, Vec<u8>);

fn push_f32_fixture(
    ts: &mut Vec<TensorFixture>,
    name: String,
    dims: Vec<u64>,
    seed: f32,
) -> Result<()> {
    let mut numel = 1_usize;
    for &d in &dims {
        let dim = usize::try_from(d)
            .map_err(|err| Error::InvalidShape(format!("dim exceeds usize: {err}")))?;
        numel = numel
            .checked_mul(dim)
            .ok_or_else(|| Error::InvalidShape("fixture numel overflow".to_owned()))?;
    }
    ts.push((
        name,
        dims,
        GgufTensorType::F32,
        f32_bytes(&seeded_vec(numel, seed)),
    ));
    Ok(())
}

struct SynthFixtureSpec {
    layers: usize,
    hidden: usize,
    inter: usize,
    vocab: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    experts: usize,
    core_start: usize,
    core_end: usize,
    gate_rank: usize,
    f16_embed: bool,
    all_nvfp4: bool,
    even_is_swa: bool,
    seed_step: f32,
}

fn build_synth_tensors(spec: &SynthFixtureSpec) -> Result<Vec<TensorFixture>> {
    let (h, v) = (spec.hidden as u64, spec.vocab as u64);
    let q_dim = (spec.q_heads * spec.head_dim) as u64;
    let kv_dim = (spec.kv_heads * spec.head_dim) as u64;
    let rel_dim = (spec.q_heads * MINI_D_REL) as u64;
    let (inter, inter2) = (spec.inter as u64, (2 * spec.inter) as u64);
    let (n_exp, sc) = (spec.experts as u64, MINI_SCONV as u64);
    let (qh, hd) = (spec.q_heads as u64, spec.head_dim as u64);
    let (dr, re, gr) = (
        MINI_D_REL as u64,
        MINI_REL_EXTENT as u64,
        spec.gate_rank as u64,
    );

    let mut ts = Vec::new();
    if spec.f16_embed {
        ts.push((
            "token_embd.weight".to_owned(),
            vec![h, v],
            GgufTensorType::F16,
            f16_bytes(&seeded_vec(spec.hidden * spec.vocab, 1.0)),
        ));
    } else {
        push_f32_fixture(&mut ts, "token_embd.weight".to_owned(), vec![h, v], 1.1)?;
    }
    push_ones_f32(&mut ts, "token_embd_norm.weight".to_owned(), spec.hidden);
    push_f32_fixture(&mut ts, "output.weight".to_owned(), vec![h, v], 2.0)?;
    push_ones_f32(&mut ts, "output_norm.weight".to_owned(), spec.hidden);
    push_f32_fixture(&mut ts, "output_res_query.weight".to_owned(), vec![h], 3.0)?;

    for layer in 0..spec.layers {
        let layer_u8 =
            u8::try_from(layer + 1).map_err(|err| Error::InvalidShape(err.to_string()))?;
        let s = f32::from(layer_u8) * spec.seed_step;
        let p = |sfx: &str| format!("blk.{layer}.{sfx}");
        for (sfx, dims, seed) in [
            ("attn_q.weight", vec![h, q_dim], 4.0),
            ("attn_k.weight", vec![h, kv_dim], 5.0),
            ("attn_v.weight", vec![h, kv_dim], 6.0),
            ("attn_gate.weight", vec![h, q_dim], 7.0),
            ("attn_output.weight", vec![q_dim, h], 8.0),
            ("attn_k_conv.weight", vec![sc, kv_dim], 9.0),
            ("attn_v_conv.weight", vec![sc, kv_dim], 10.0),
            ("attn_post_conv.weight", vec![sc, h], 11.0),
            ("attn_q_clip.weight", vec![hd, qh], 12.0),
            ("attn_rel.weight", vec![h, rel_dim], 13.0),
            ("attn_rel_bias.weight", vec![dr, re], 14.0),
            ("attn_rel_clip.weight", vec![dr, qh], 15.0),
            ("exp_probs_b.bias", vec![n_exp], 17.0),
            ("ffn_gate_inp.weight", vec![h, n_exp], 18.0),
            ("ffn_post_conv.weight", vec![sc, h], 19.0),
            ("ffn_res_query.weight", vec![h], 20.0),
        ] {
            push_f32_fixture(&mut ts, p(sfx), dims, seed + s)?;
        }
        ts.push((
            p("attn_sink_proj.weight"),
            vec![h, qh],
            GgufTensorType::BF16,
            bf16_bytes(&seeded_vec(spec.hidden * spec.q_heads, 16.0 + s)),
        ));
        push_ones_f32(&mut ts, p("ffn_norm.weight"), spec.hidden);

        if spec.all_nvfp4 || layer < 2 {
            let down_raw = quantize_nvfp4_row_to_vec(&seeded_vec(
                spec.inter * spec.hidden * spec.experts,
                21.0 + s,
            ))?;
            let gu_raw = quantize_nvfp4_row_to_vec(&seeded_vec(
                2 * spec.inter * spec.hidden * spec.experts,
                22.0 + s,
            ))?;
            let scales = f32_bytes(&[MINI_SCALE_EXP0, MINI_SCALE_EXP1]);
            ts.push((
                p("ffn_down_exps.scale"),
                vec![n_exp],
                GgufTensorType::F32,
                scales.clone(),
            ));
            ts.push((
                p("ffn_down_exps.weight"),
                vec![inter, h, n_exp],
                GgufTensorType::Nvfp4,
                down_raw,
            ));
            ts.push((
                p("ffn_gate_up_exps.scale"),
                vec![n_exp],
                GgufTensorType::F32,
                scales,
            ));
            ts.push((
                p("ffn_gate_up_exps.weight"),
                vec![inter2, h, n_exp],
                GgufTensorType::Nvfp4,
                gu_raw,
            ));
        } else {
            push_f32_fixture(
                &mut ts,
                p("ffn_down_exps.weight"),
                vec![inter, h, n_exp],
                23.0 + s,
            )?;
            push_f32_fixture(
                &mut ts,
                p("ffn_gate_up_exps.weight"),
                vec![inter2, h, n_exp],
                24.0 + s,
            )?;
        }

        let is_swa = if spec.even_is_swa {
            layer.is_multiple_of(2)
        } else {
            layer < 2
        };
        if is_swa {
            push_ones_f32(&mut ts, p("attn_norm.weight"), spec.hidden);
            if layer > 0 {
                push_f32_fixture(&mut ts, p("attn_res_query.weight"), vec![h], 25.0 + s)?;
            }
        } else {
            let dyn_out = (MINI_SCONV * spec.kv_heads) as u64;
            for (sfx, dims, seed) in [
                ("attn_q_inp_norm.weight", vec![h], 26.0),
                ("attn_k_inp_norm.weight", vec![h], 27.0),
                ("attn_v_inp_norm.weight", vec![h], 28.0),
                ("attn_k_conv_proj.weight", vec![h, dyn_out], 29.0),
                ("attn_v_conv_proj.weight", vec![h, dyn_out], 30.0),
                ("attn_res_query.weight", vec![h, 3], 31.0),
            ] {
                push_f32_fixture(&mut ts, p(sfx), dims, seed + s)?;
            }
        }

        if (spec.core_start..spec.core_end).contains(&layer) {
            push_f32_fixture(&mut ts, p("loop_msg_query.weight"), vec![h, 4], 32.0 + s)?;
            for target in ["q", "k", "v", "ffn"] {
                push_f32_fixture(
                    &mut ts,
                    format!("blk.{layer}.loop_{target}_ctrl_down.weight"),
                    vec![2 * h, gr],
                    33.0 + s,
                )?;
                push_f32_fixture(
                    &mut ts,
                    format!("blk.{layer}.loop_{target}_ctrl_forget.weight"),
                    vec![gr, h],
                    34.0 + s,
                )?;
                push_f32_fixture(
                    &mut ts,
                    format!("blk.{layer}.loop_{target}_ctrl_gain.weight"),
                    vec![gr, h],
                    35.0 + s,
                )?;
            }
        }
    }
    Ok(ts)
}

fn mini_tensors() -> Result<Vec<TensorFixture>> {
    build_synth_tensors(&SynthFixtureSpec {
        layers: MINI_LAYERS,
        hidden: MINI_HIDDEN,
        inter: MINI_INTER,
        vocab: MINI_VOCAB,
        q_heads: MINI_Q_HEADS,
        kv_heads: MINI_KV_HEADS,
        head_dim: MINI_HEAD_DIM,
        experts: MINI_EXPERTS,
        core_start: MINI_LOOP_START,
        core_end: MINI_LOOP_END,
        gate_rank: MINI_GATE_RANK,
        f16_embed: true,
        all_nvfp4: false,
        even_is_swa: false,
        seed_step: 0.0,
    })
}

fn build_store(
    meta: &[(&str, GgufMetadataValue)],
    tensors: &[TensorFixture],
) -> Result<GgufMappedStore> {
    let refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = tensors
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.as_slice()))
        .collect();
    let bytes = build_gguf_v3_bytes(meta, &refs, GGUF_DEFAULT_ALIGNMENT)?;
    GgufMappedStore::from_vec(bytes)
}

#[test]
fn test_synthetic_inkling_gguf_loader_validation_and_negative_cases() -> Result<()> {
    let meta = mini_metadata();
    let tensors = mini_tensors()?;
    assert_eq!(MINI_TOP_K, 1);
    assert_eq!(MINI_LOOP_COUNT, 2);
    assert_eq!(MINI_ATTN_RES_BLOCK, 3);
    assert_eq!(MINI_SLIDING_WINDOW, 16);
    assert_eq!(MINI_CONTEXT_LEN, 128);

    let store = build_store(&meta, &tensors)?;
    let reader = InklingGgufReader::from_store(store)?;
    assert_eq!(reader.header().tensor_count(), tensors.len());
    assert_eq!(reader.header().nvfp4_tensor_count, 4);
    assert_eq!(reader.config().logical_layer_count(), 4);

    let unscaled = reader.read_expert_slice_unscaled_f32("blk.0.ffn_down_exps.weight", 1)?;
    let scaled = reader.read_expert_slice_f32("blk.0.ffn_down_exps.weight", 1)?;
    assert_eq!(scaled.len(), MINI_INTER * MINI_HIDDEN);
    for (&u, &s) in unscaled.iter().zip(scaled.iter()) {
        assert!((s - u * MINI_SCALE_EXP1).abs() <= SCALE_REL_TOL);
    }

    let hidden = reader.execute_single_token_layer0(0)?;
    assert_eq!(hidden.len(), MINI_HIDDEN);
    let stats = compute_tensor_stats(&hidden)?;
    assert!(stats.rms.is_finite() && stats.rms > 0.0);

    // 1. Missing required tensor rejected loudly.
    let mut missing_t = tensors.clone();
    missing_t.retain(|(n, _, _, _)| n != "blk.0.attn_q.weight");
    assert!(InklingGgufHeader::from_store(&build_store(&meta, &missing_t)?).is_err());

    // 2. Missing NVFP4 companion scale rejected loudly.
    let mut missing_scale = tensors.clone();
    missing_scale.retain(|(n, _, _, _)| n != "blk.0.ffn_down_exps.scale");
    assert!(InklingGgufHeader::from_store(&build_store(&meta, &missing_scale)?).is_err());

    // 3. Unexpected extra tensor rejected loudly.
    let mut extra_t = tensors.clone();
    extra_t.push((
        "blk.0.unexpected_extra.weight".to_owned(),
        vec![MINI_HIDDEN as u64],
        GgufTensorType::F32,
        f32_bytes(&vec![0.0_f32; MINI_HIDDEN]),
    ));
    assert!(InklingGgufHeader::from_store(&build_store(&meta, &extra_t)?).is_err());

    // 4. Shape mismatch rejected loudly.
    let mut bad_shape = tensors.clone();
    if let Some(entry) = bad_shape
        .iter_mut()
        .find(|(n, _, _, _)| n == "output_norm.weight")
    {
        entry.1 = vec![(MINI_HIDDEN >> 1) as u64];
        entry.3 = f32_bytes(&vec![1.0_f32; MINI_HIDDEN >> 1]);
    }
    assert!(InklingGgufHeader::from_store(&build_store(&meta, &bad_shape)?).is_err());

    // 5. Non-uniform head_count array rejected loudly.
    let mut bad_heads = meta.clone();
    if let Some(entry) = bad_heads
        .iter_mut()
        .find(|(k, _)| *k == GGUF_KEY_HEAD_COUNT)
    {
        entry.1 = GgufMetadataValue::I32Array(vec![4, 8, 4]);
    }
    assert!(InklingGgufHeader::from_store(&build_store(&bad_heads, &tensors)?).is_err());

    // 6. sliding_window_pattern mismatch rejected loudly.
    let mut bad_swa = meta;
    if let Some(entry) = bad_swa.iter_mut().find(|(k, _)| *k == MINI_SWA_PATTERN_KEY) {
        entry.1 = GgufMetadataValue::BoolArray(vec![false, true, false]);
    }
    assert!(InklingGgufHeader::from_store(&build_store(&bad_swa, &tensors)?).is_err());
    Ok(())
}

fn real_inkling_gguf_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join(REAL_MODEL_REL_DIR)
        .join(REAL_MODEL_SUBDIR)
        .join(REAL_MODEL_FILENAME)
}

#[test]
fn test_real_inkling_2_mini_gguf_checkpoint_end_to_end() -> Result<()> {
    let path = real_inkling_gguf_path();
    if !path.is_file() {
        return Ok(());
    }

    let reader = InklingGgufReader::open(&path)?;
    let header = reader.header();
    assert_eq!(header.tensor_count(), REAL_EXPECTED_TENSORS);
    assert_eq!(header.nvfp4_tensor_count, REAL_EXPECTED_NVFP4_TENSORS);
    assert_eq!(
        header.config.num_physical_layers,
        REAL_EXPECTED_PHYSICAL_LAYERS
    );
    assert_eq!(
        header.config.logical_layer_count(),
        REAL_EXPECTED_LOGICAL_LAYERS
    );
    assert_eq!(header.config.schedule.core_start, REAL_EXPECTED_CORE_START);
    assert_eq!(header.config.schedule.core_end, REAL_EXPECTED_CORE_END);
    assert_eq!(header.config.schedule.num_passes, REAL_EXPECTED_PASSES);
    assert_eq!(
        header
            .dtype_counts
            .get(&GgufTensorType::F32.to_u32())
            .copied(),
        Some(REAL_EXPECTED_F32_TENSORS)
    );
    assert_eq!(
        header
            .dtype_counts
            .get(&GgufTensorType::Q8_0.to_u32())
            .copied(),
        Some(REAL_EXPECTED_Q8_0_TENSORS)
    );
    assert_eq!(
        header
            .dtype_counts
            .get(&GgufTensorType::Q5K.to_u32())
            .copied(),
        Some(REAL_EXPECTED_Q5K_TENSORS)
    );
    assert_eq!(
        header
            .dtype_counts
            .get(&GgufTensorType::BF16.to_u32())
            .copied(),
        Some(REAL_EXPECTED_BF16_TENSORS)
    );
    assert_eq!(
        header
            .dtype_counts
            .get(&GgufTensorType::Nvfp4.to_u32())
            .copied(),
        Some(REAL_EXPECTED_NVFP4_TENSORS)
    );

    let down_scale0 = reader.read_nvfp4_expert_scale(REAL_DOWN_EXPS_WEIGHT, 0)?;
    let down_exp0 = reader.read_expert_slice_f32(REAL_DOWN_EXPS_WEIGHT, 0)?;
    assert_eq!(down_exp0.len(), REAL_EXPECTED_DOWN_EXPERT_ELEMS);
    let down_stats = compute_tensor_stats(&down_exp0)?;
    assert!(
        down_stats.rms >= REAL_WEIGHT_RMS_MIN && down_stats.rms <= REAL_WEIGHT_RMS_MAX,
        "unexpected blk.0.ffn_down_exps[0] rms: {down_stats:?}"
    );
    assert!(down_stats.min < 0.0 && down_stats.max > 0.0);

    let gu_scale0 = reader.read_nvfp4_expert_scale(REAL_GATE_UP_EXPS_WEIGHT, 0)?;
    let gu_exp0 = reader.read_expert_slice_f32(REAL_GATE_UP_EXPS_WEIGHT, 0)?;
    assert_eq!(gu_exp0.len(), REAL_EXPECTED_GATE_UP_EXPERT_ELEMS);
    let gu_stats = compute_tensor_stats(&gu_exp0)?;
    assert!(
        gu_stats.rms >= REAL_WEIGHT_RMS_MIN && gu_stats.rms <= REAL_WEIGHT_RMS_MAX,
        "unexpected blk.0.ffn_gate_up_exps[0] rms: {gu_stats:?}"
    );
    assert!(gu_stats.min < 0.0 && gu_stats.max > 0.0);

    let hidden_out = reader.execute_single_token_layer0(REAL_TEST_TOKEN_ID)?;
    assert_eq!(hidden_out.len(), REAL_EXPECTED_HIDDEN);
    let h_stats = compute_tensor_stats(&hidden_out)?;
    assert!(h_stats.rms > 0.0 && h_stats.rms.is_finite());

    println!(
        "INKLING_REAL_GGUF_VERIFIED tensors={} nvfp4={} down_exp0(scale={:.6e} min={:.6} max={:.6} mean={:.6e} rms={:.6}) gate_up_exp0(scale={:.6e} min={:.6} max={:.6} mean={:.6e} rms={:.6}) blk0_tok1(min={:.6} max={:.6} mean={:.6e} rms={:.6})",
        header.tensor_count(),
        header.nvfp4_tensor_count,
        down_scale0,
        down_stats.min,
        down_stats.max,
        down_stats.mean,
        down_stats.rms,
        gu_scale0,
        gu_stats.min,
        gu_stats.max,
        gu_stats.mean,
        gu_stats.rms,
        h_stats.min,
        h_stats.max,
        h_stats.mean,
        h_stats.rms,
    );
    Ok(())
}

const GGUF_KEY_UNPADDED_VOCAB: &str = "inkling2_loop.vocab_size_unpadded";
const LOOP_SYNTH_LAYERS: usize = 6;
const LOOP_SYNTH_HIDDEN: usize = 128;
const LOOP_SYNTH_INTER: usize = 64;
const LOOP_SYNTH_VOCAB_PADDED: usize = 16;
const LOOP_SYNTH_VOCAB_UNPADDED: usize = 12;
const LOOP_SYNTH_Q_HEADS: usize = 4;
const LOOP_SYNTH_KV_HEADS: usize = 2;
const LOOP_SYNTH_HEAD_DIM: usize = 16;
const LOOP_SYNTH_EXPERTS: usize = 2;
const LOOP_SYNTH_TOP_K: usize = 2;
const LOOP_SYNTH_CORE_START: usize = 2;
const LOOP_SYNTH_CORE_END: usize = 4;
const LOOP_SYNTH_PASSES: usize = 3;
const LOOP_SYNTH_LOGICAL_LAYERS: usize = 10;
const LOOP_SYNTH_BLOCK_SIZE: usize = 2;
const LOOP_SYNTH_GATE_RANK: usize = 8;
const LOOP_SYNTH_PAGE_TOKENS: usize = 16;
const MUTATION_DIFF_MIN: f32 = 1.0e-5;
const SITU_GATE_PROBE: f32 = 10.0;
const SITU_UP_PROBE: f32 = 2.0;
const SITU_BETA: f32 = 4.0;
const SITU_LINEAR_BETA: f32 = 25.0;
const SITU_TOL: f32 = 1.0e-5;
const SITU_VS_OLD_DIFF_MIN: f32 = 0.1;

const FP_MODEL_A: [u8; 32] = [0x11; 32];
const FP_MODEL_B: [u8; 32] = [0x22; 32];
const FP_TOK_A: [u8; 32] = [0x33; 32];
const FP_CONTENT_A: [u8; 32] = [0x44; 32];

const REAL_TOKENIZER_FILENAME: &str = "tokenizer.json";
const REAL_CONFIG_FILENAME: &str = "config.json";
const REAL_PROMPT_TEXT: &str = "The capital of France is";
const REAL_EXPECTED_SUBSTRING: &str = "Paris";
const REAL_DECODE_TOKENS: usize = 12;
const REAL_UNPADDED_VOCAB: usize = 200_058;
const REAL_FINAL_SOFTCAP: f32 = 30.0;
const REAL_EXPECTED_GLOBAL_SLOTS: usize = 8;
const REAL_EXPECTED_SWA_SLOTS: usize = 40;
const PROC_SELF_STATUS: &str = "/proc/self/status";
const VM_HWM_PREFIX: &str = "VmHWM:";

const fn test_sparse_policy() -> SparseKvPolicy {
    SparseKvPolicy {
        mode: SparseKvMode::WhtSketchTopK,
        page_tokens: Some(LOOP_SYNTH_PAGE_TOKENS),
        top_k_pages: Some(2),
        recent_window: LOOP_SYNTH_PAGE_TOKENS,
        anchor_tokens: LOOP_SYNTH_PAGE_TOKENS,
        centroids: SparseCentroidMode::Disabled,
        hot_budget_bytes: None,
    }
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    assert_eq!(lhs.len(), rhs.len());
    lhs.iter()
        .zip(rhs.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

fn loop_synth_metadata() -> Vec<(&'static str, GgufMetadataValue)> {
    let mut meta = mini_metadata();
    let overrides: [(&'static str, GgufMetadataValue); 14] = [
        (GGUF_KEY_BLOCK_COUNT, GgufMetadataValue::U32(6)),
        (GGUF_KEY_EMBEDDING_LENGTH, GgufMetadataValue::U32(128)),
        (GGUF_KEY_HEAD_COUNT, GgufMetadataValue::I32Array(vec![4; 6])),
        (
            GGUF_KEY_HEAD_COUNT_KV,
            GgufMetadataValue::I32Array(vec![2; 6]),
        ),
        (GGUF_KEY_EXPERT_USED_COUNT, GgufMetadataValue::U32(2)),
        (GGUF_KEY_LOOP_COUNT, GgufMetadataValue::U32(3)),
        (GGUF_KEY_LOOP_START, GgufMetadataValue::U32(2)),
        (GGUF_KEY_LOOP_END, GgufMetadataValue::U32(4)),
        (GGUF_KEY_VOCAB_SIZE, GgufMetadataValue::U32(16)),
        (GGUF_KEY_SLIDING_WINDOW, GgufMetadataValue::U32(8)),
        (
            MINI_SWA_PATTERN_KEY,
            GgufMetadataValue::BoolArray(vec![true, false, true, false, true, false]),
        ),
        (GGUF_KEY_ATTN_RES_BLOCK_SIZE, GgufMetadataValue::U32(2)),
        (GGUF_KEY_LOG_SCALE_FLOOR, GgufMetadataValue::U32(2)),
        (GGUF_KEY_LOG_SCALE_ALPHA, GgufMetadataValue::F32(0.15)),
    ];
    for (k, v) in overrides {
        if let Some(entry) = meta.iter_mut().find(|(ek, _)| *ek == k) {
            entry.1 = v;
        }
    }
    meta.push((GGUF_KEY_UNPADDED_VOCAB, GgufMetadataValue::U32(12)));
    meta
}

fn push_ones_f32(ts: &mut Vec<TensorFixture>, name: String, len: usize) {
    ts.push((
        name,
        vec![len as u64],
        GgufTensorType::F32,
        f32_bytes(&vec![1.0_f32; len]),
    ));
}

fn loop_synth_tensors() -> Result<Vec<TensorFixture>> {
    build_synth_tensors(&SynthFixtureSpec {
        layers: LOOP_SYNTH_LAYERS,
        hidden: LOOP_SYNTH_HIDDEN,
        inter: LOOP_SYNTH_INTER,
        vocab: LOOP_SYNTH_VOCAB_PADDED,
        q_heads: LOOP_SYNTH_Q_HEADS,
        kv_heads: LOOP_SYNTH_KV_HEADS,
        head_dim: LOOP_SYNTH_HEAD_DIM,
        experts: LOOP_SYNTH_EXPERTS,
        core_start: LOOP_SYNTH_CORE_START,
        core_end: LOOP_SYNTH_CORE_END,
        gate_rank: LOOP_SYNTH_GATE_RANK,
        f16_embed: false,
        all_nvfp4: true,
        even_is_swa: true,
        seed_step: 0.7,
    })
}

fn read_peak_rss_kib() -> Result<u64> {
    let status = fs::read_to_string(PROC_SELF_STATUS)?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix(VM_HWM_PREFIX)
            && let Some(num) = rest.split_whitespace().next()
        {
            return num
                .parse::<u64>()
                .map_err(|err| Error::Config(format!("parse {VM_HWM_PREFIX}: {err}")));
        }
    }
    Err(Error::Config(format!(
        "{VM_HWM_PREFIX} not found in {PROC_SELF_STATUS}"
    )))
}

#[test]
fn test_situ_activation_uses_raw_gate_sigmoid() -> Result<()> {
    let actual = situ_activation(
        SITU_GATE_PROBE,
        SITU_UP_PROBE,
        Some(SITU_BETA),
        Some(SITU_LINEAR_BETA),
    )?;
    let capped_gate = SITU_BETA * (SITU_GATE_PROBE / SITU_BETA).tanh();
    let raw_sigmoid = 1.0_f32 / (1.0_f32 + (-SITU_GATE_PROBE).exp());
    let capped_up = SITU_LINEAR_BETA * (SITU_UP_PROBE / SITU_LINEAR_BETA).tanh();
    let expected = capped_gate * raw_sigmoid * capped_up;
    assert!((actual - expected).abs() <= SITU_TOL);

    let legacy = softcapped_swiglu(
        SITU_GATE_PROBE,
        SITU_UP_PROBE,
        Some(SITU_BETA),
        Some(SITU_LINEAR_BETA),
    )?;
    assert!((actual - legacy).abs() >= SITU_VS_OLD_DIFF_MIN);
    assert!(situ_activation(1.0, 1.0, Some(0.0), Some(1.0)).is_err());
    assert!(situ_activation(1.0, 1.0, Some(1.0), Some(-1.0)).is_err());
    Ok(())
}

#[test]
fn test_synthetic_inkling_gguf_runner_looped_schedule_cartridge_and_mutations() -> Result<()> {
    assert_eq!(LOOP_SYNTH_TOP_K, 2);
    assert_eq!(LOOP_SYNTH_PASSES, 3);
    assert_eq!(LOOP_SYNTH_BLOCK_SIZE, 2);
    let unaligned_reader =
        InklingGgufReader::from_store(build_store(&mini_metadata(), &mini_tensors()?)?)?;
    assert!(InklingGgufRunner::from_reader(unaligned_reader).is_err());

    let meta = loop_synth_metadata();
    let tensors = loop_synth_tensors()?;
    let runner = InklingGgufRunner::from_reader(InklingGgufReader::from_store(build_store(
        &meta, &tensors,
    )?)?)?;
    assert_eq!(runner.unpadded_vocab_size(), LOOP_SYNTH_VOCAB_UNPADDED);
    assert_eq!(
        runner.config().logical_layer_count(),
        LOOP_SYNTH_LOGICAL_LAYERS
    );

    let prompt: [u32; 4] = [0, 3, 7, 11];
    let mut s_step = runner.new_f32_state()?;
    let oob_tok = u32::try_from(LOOP_SYNTH_VOCAB_UNPADDED)
        .map_err(|err| Error::InvalidShape(err.to_string()))?;
    assert!(runner.step_token(oob_tok, &mut s_step).is_err());
    let mut last_step = Vec::new();
    for &tok in &prompt {
        last_step = runner.step_token(tok, &mut s_step)?;
        assert_eq!(last_step.len(), LOOP_SYNTH_VOCAB_UNPADDED);
    }
    let mut s_prefill = runner.new_f32_state()?;
    let prefill_logits = runner.prefill_prompt(&prompt, &mut s_prefill)?;
    assert_eq!(
        prefill_logits
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        last_step.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(s_prefill.position, prompt.len());

    let LoopedKvBank::F32(ref bank) = s_prefill.kv_bank else {
        return Err(Error::Config("expected F32 KV bank".to_owned()));
    };
    let sched = runner.config().schedule;
    let slot = |p: usize| -> Result<usize> {
        sched
            .logical_index_for_core(2, p)
            .ok_or_else(|| Error::InvalidShape("core slot OOB".to_owned()))
    };
    let (k_p0, k_p1, k_p2) = (
        bank.layer(slot(0)?)?.keys(),
        bank.layer(slot(1)?)?.keys(),
        bank.layer(slot(2)?)?.keys(),
    );
    assert!(max_abs_diff(k_p0, k_p1) > MUTATION_DIFF_MIN);
    assert!(max_abs_diff(k_p1, k_p2) > MUTATION_DIFF_MIN);

    for target_tensor in [
        "blk.2.loop_q_ctrl_gain.weight",
        "blk.1.attn_k_conv_proj.weight",
        "blk.0.attn_q_clip.weight",
    ] {
        let mut mutated = tensors.clone();
        let entry = mutated
            .iter_mut()
            .find(|(n, _, _, _)| n == target_tensor)
            .ok_or_else(|| Error::MissingTensor(target_tensor.to_owned()))?;
        entry.3.fill(0);
        let m_runner = InklingGgufRunner::from_reader(InklingGgufReader::from_store(
            build_store(&meta, &mutated)?,
        )?)?;
        let mut m_state = m_runner.new_f32_state()?;
        let m_logits = m_runner.prefill_prompt(&prompt, &mut m_state)?;
        assert!(
            max_abs_diff(&prefill_logits, &m_logits) > MUTATION_DIFF_MIN,
            "zeroing {target_tensor} must change output logits"
        );
    }

    let spec = runner
        .config()
        .to_model_spec(&serde_json::json!({ "dtype": "bfloat16" }))
        .map_err(|err| Error::Config(err.to_string()))?;
    let policy = test_sparse_policy();
    let mut live_wht = runner.new_wht_kv4_state(policy)?;
    let _wht_logits = runner.prefill_prompt(&prompt, &mut live_wht)?;
    let (cart, conv_snap) = runner.export_cartridge(
        &spec,
        &mut live_wht,
        CartridgeExportMetadata {
            model_fingerprint: FP_MODEL_A,
            tokenizer_fingerprint: FP_TOK_A,
            content_hash: FP_CONTENT_A,
            bos_strip_tokens: 0,
        },
    )?;
    let bytes = cart.to_aligned_bytes()?;
    assert_eq!(bytes.len() % COLD_PAGE_ALIGNMENT_BYTES, 0);
    let mut tampered = bytes.clone();
    tampered[CARTRIDGE_HEADER_BYTES + 8] ^= 0x01;
    assert!(FlmKvCartridge::from_aligned_bytes(&tampered).is_err());

    let reloaded = FlmKvCartridge::from_aligned_bytes(&bytes)?;
    let mut bad_mount = runner.new_wht_kv4_state(policy)?;
    let bad_mount_res = runner.mount_cartridge(
        &spec,
        &reloaded,
        &FP_MODEL_B,
        &FP_TOK_A,
        Some(&conv_snap),
        &mut bad_mount,
    );
    assert!(
        matches!(bad_mount_res, Err(ref err) if !err.to_string().is_empty()),
        "expected fingerprint mismatch error, got {bad_mount_res:?}"
    );
    assert_eq!(bad_mount.position, 0);

    let mut mounted_wht = runner.new_wht_kv4_state(policy)?;
    let receipt = runner.mount_cartridge(
        &spec,
        &reloaded,
        &FP_MODEL_A,
        &FP_TOK_A,
        Some(&conv_snap),
        &mut mounted_wht,
    )?;
    assert_eq!(receipt.logical_layer_count, LOOP_SYNTH_LOGICAL_LAYERS);
    assert_eq!(receipt.global_receipt.mounted_tokens, prompt.len());

    let live_next = runner.step_token(5, &mut live_wht)?;
    let mounted_next = runner.step_token(5, &mut mounted_wht)?;
    assert_eq!(
        live_next.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        mounted_next.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    Ok(())
}

#[derive(Deserialize)]
struct RawTokenizerJson {
    model: RawTokenizerModel,
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
}

#[derive(Deserialize)]
struct RawTokenizerModel {
    vocab: BTreeMap<String, u32>,
}

#[derive(Deserialize)]
struct RawAddedToken {
    id: u32,
    content: String,
}

struct InklingVocabTable {
    vocab: BTreeMap<String, u32>,
    id_to_piece: BTreeMap<u32, (String, bool)>,
}

fn load_inkling_vocab(path: &Path) -> Result<InklingVocabTable> {
    let parsed: RawTokenizerJson = serde_json::from_str(&fs::read_to_string(path)?)
        .map_err(|err| Error::Config(err.to_string()))?;
    let mut id_to_piece: BTreeMap<u32, (String, bool)> = parsed
        .model
        .vocab
        .iter()
        .map(|(piece, &id)| (id, (piece.clone(), false)))
        .collect();
    for tok in parsed.added_tokens {
        id_to_piece.insert(tok.id, (tok.content, true));
    }
    Ok(InklingVocabTable {
        vocab: parsed.model.vocab,
        id_to_piece,
    })
}

fn decode_byte_level_tokens(
    ids: &[u32],
    id_to_piece: &BTreeMap<u32, (String, bool)>,
) -> Result<String> {
    let table = bytes_to_unicode();
    let mut raw = Vec::new();
    for &id in ids {
        let (piece, is_added) = id_to_piece
            .get(&id)
            .ok_or_else(|| Error::Config(format!("unknown token id {id}")))?;
        if *is_added {
            raw.extend_from_slice(piece.as_bytes());
        } else {
            for ch in piece.chars() {
                let pos = table
                    .iter()
                    .position(|&c| c == ch)
                    .ok_or_else(|| Error::Config(format!("unmapped byte-level char {ch:?}")))?;
                raw.push(u8::try_from(pos).map_err(|err| Error::InvalidShape(err.to_string()))?);
            }
        }
    }
    Ok(String::from_utf8_lossy(&raw).into_owned())
}

const REAL_PROMPT_PIECES: [&str; 5] = [
    "The",
    "\u{0120}capital",
    "\u{0120}of",
    "\u{0120}France",
    "\u{0120}is",
];

#[test]
fn test_real_inkling_2_mini_48_layer_generation_and_cartridge_roundtrip() -> Result<()> {
    let gguf_path = real_inkling_gguf_path();
    let Some(model_dir) = gguf_path.parent() else {
        return Ok(());
    };
    let tok_path = model_dir.join(REAL_TOKENIZER_FILENAME);
    let cfg_path = model_dir.join(REAL_CONFIG_FILENAME);
    if !gguf_path.is_file() || !tok_path.is_file() {
        return Ok(());
    }

    let InklingVocabTable { vocab, id_to_piece } = load_inkling_vocab(&tok_path)?;
    assert_eq!(id_to_piece.len(), REAL_UNPADDED_VOCAB);
    let mut prompt_ids = Vec::with_capacity(REAL_PROMPT_PIECES.len());
    for piece in REAL_PROMPT_PIECES {
        let &id = vocab
            .get(piece)
            .ok_or_else(|| Error::Config(format!("missing prompt piece {piece:?}")))?;
        prompt_ids.push(id);
    }
    assert_eq!(
        decode_byte_level_tokens(&prompt_ids, &id_to_piece)?,
        REAL_PROMPT_TEXT
    );

    let load_start = Instant::now();
    let runner = InklingGgufRunner::open(&gguf_path)?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1_000.0;
    assert_eq!(runner.unpadded_vocab_size(), REAL_UNPADDED_VOCAB);
    assert_eq!(
        runner.config().logical_layer_count(),
        REAL_EXPECTED_LOGICAL_LAYERS
    );

    let mut state = runner.new_f32_state()?;
    let prefill_start = Instant::now();
    let mut logits = runner.prefill_prompt(&prompt_ids, &mut state)?;
    let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1_000.0;
    assert_eq!(logits.len(), REAL_UNPADDED_VOCAB);
    assert!(
        logits
            .iter()
            .all(|v| v.is_finite() && v.abs() <= REAL_FINAL_SOFTCAP + 1.0e-4)
    );

    let mut generated = Vec::with_capacity(REAL_DECODE_TOKENS);
    let mut cur_tok = InklingGgufRunner::argmax_token(&logits)?;
    generated.push(cur_tok);
    let decode_start = Instant::now();
    for _ in 1..REAL_DECODE_TOKENS {
        logits = runner.step_token(cur_tok, &mut state)?;
        assert_eq!(logits.len(), REAL_UNPADDED_VOCAB);
        cur_tok = InklingGgufRunner::argmax_token(&logits)?;
        generated.push(cur_tok);
    }
    let decode_ms = decode_start.elapsed().as_secs_f64() * 1_000.0;
    let decode_steps = u32::try_from(REAL_DECODE_TOKENS.saturating_sub(1).max(1))
        .map_err(|err| Error::InvalidShape(err.to_string()))?;
    let prompt_u32 =
        u32::try_from(prompt_ids.len()).map_err(|err| Error::InvalidShape(err.to_string()))?;
    let decode_ms_per_tok = decode_ms / f64::from(decode_steps);
    let prefill_ms_per_tok = prefill_ms / f64::from(prompt_u32);
    let decoded = decode_byte_level_tokens(&generated, &id_to_piece)?;

    let cfg_json: serde_json::Value = if cfg_path.is_file() {
        let raw_cfg = fs::read_to_string(&cfg_path)?;
        serde_json::from_str(&raw_cfg).map_err(|err| Error::Config(err.to_string()))?
    } else {
        serde_json::json!({ "dtype": "bfloat16" })
    };
    let spec = runner
        .config()
        .to_model_spec(&cfg_json)
        .map_err(|err| Error::Config(err.to_string()))?;
    let policy = test_sparse_policy();
    let mut wht_live = runner.new_wht_kv4_state(policy)?;
    let wht_prompt_logits = runner.prefill_prompt(&prompt_ids, &mut wht_live)?;
    let wht_first_tok = InklingGgufRunner::argmax_token(&wht_prompt_logits)?;
    let (cartridge, conv_snap) = runner.export_cartridge(
        &spec,
        &mut wht_live,
        CartridgeExportMetadata {
            model_fingerprint: FP_MODEL_A,
            tokenizer_fingerprint: FP_TOK_A,
            content_hash: FP_CONTENT_A,
            bos_strip_tokens: 0,
        },
    )?;
    let cart_bytes = cartridge.to_aligned_bytes()?;
    assert_eq!(cart_bytes.len() % COLD_PAGE_ALIGNMENT_BYTES, 0);
    let mut bad_bytes = cart_bytes.clone();
    bad_bytes[CARTRIDGE_HEADER_BYTES + 16] ^= 0x01;
    assert!(FlmKvCartridge::from_aligned_bytes(&bad_bytes).is_err());

    let decoded_cart = FlmKvCartridge::from_aligned_bytes(&cart_bytes)?;
    let mut wrong_fp_state = runner.new_wht_kv4_state(policy)?;
    let wrong_fp_res = runner.mount_cartridge(
        &spec,
        &decoded_cart,
        &FP_MODEL_B,
        &FP_TOK_A,
        Some(&conv_snap),
        &mut wrong_fp_state,
    );
    assert!(
        matches!(wrong_fp_res, Err(ref err) if !err.to_string().is_empty()),
        "expected fingerprint mismatch error, got {wrong_fp_res:?}"
    );

    let mut wht_mounted = runner.new_wht_kv4_state(policy)?;
    let receipt = runner.mount_cartridge(
        &spec,
        &decoded_cart,
        &FP_MODEL_A,
        &FP_TOK_A,
        Some(&conv_snap),
        &mut wht_mounted,
    )?;
    assert_eq!(
        receipt.global_receipt.mounted_global_layers,
        REAL_EXPECTED_GLOBAL_SLOTS
    );
    assert_eq!(receipt.mounted_swa_layers, REAL_EXPECTED_SWA_SLOTS);
    assert_eq!(receipt.logical_layer_count, REAL_EXPECTED_LOGICAL_LAYERS);
    assert_eq!(receipt.global_receipt.mounted_tokens, prompt_ids.len());

    let wht_live_next = runner.step_token(wht_first_tok, &mut wht_live)?;
    let wht_mounted_next = runner.step_token(wht_first_tok, &mut wht_mounted)?;
    assert_eq!(
        wht_live_next
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        wht_mounted_next
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    let wht_next_tok = InklingGgufRunner::argmax_token(&wht_mounted_next)?;
    let wht_pair_text = decode_byte_level_tokens(&[wht_first_tok, wht_next_tok], &id_to_piece)?;
    let peak_rss_kib = read_peak_rss_kib()?;
    let peak_rss_u32 =
        u32::try_from(peak_rss_kib).map_err(|err| Error::InvalidShape(err.to_string()))?;

    println!(
        "INKLING_48L_GEN prompt={:?} prompt_ids={:?} generated_ids={:?} decoded={:?} load_ms={:.1} prefill_ms_per_tok={:.1} decode_ms_per_tok={:.1} peak_rss_mib={:.1} cart_bytes={} cart_global={} cart_swa={} cart_tokens={} wht_tokens={:?} wht_decoded={:?}",
        REAL_PROMPT_TEXT,
        prompt_ids,
        generated,
        decoded,
        load_ms,
        prefill_ms_per_tok,
        decode_ms_per_tok,
        f64::from(peak_rss_u32) / 1024.0,
        cart_bytes.len(),
        receipt.global_receipt.mounted_global_layers,
        receipt.mounted_swa_layers,
        receipt.global_receipt.mounted_tokens,
        [wht_first_tok, wht_next_tok],
        wht_pair_text,
    );
    assert!(
        decoded.contains(REAL_EXPECTED_SUBSTRING),
        "expected decoded output {decoded:?} to contain {REAL_EXPECTED_SUBSTRING:?}"
    );
    Ok(())
}
