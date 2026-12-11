// verification-level: V5
//! Tests for Track L32 decisions suite.
#![cfg(test)]

use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_common::{ArchId, MLA_CROSSOVER_QUERY_COUNT, QuantScheme};
use flm_model::{
    Model, ModelConfig, QuantLinear, WeightMap,
    arch::{ArchError, ArchRegistry, Confidence, Detection},
    loader::load_model_from_dir_with_options,
};
use flm_ops::CpuDevice;
use flm_quant::{
    Estimator, NIBBLES_PER_U32, dequant_row_bf16, num_groups, packed_row_words,
    quantize_affine4_row_bf16,
};
use flm_safetensors::SafeTensors;
use flm_testkit::{tiny::TinyBailingSpec, tiny_model::TinyModelSpec};
use flm_tokenizer::{
    RwkvTrieTokenizer, Tokenizer, Utf8StreamDecoder,
    chat_template::{
        ChatMessage, ChatTemplate, ChatTemplateStyle, MdTmplChatTemplate, ThinkingOption,
    },
};

const ENV_PREROUTER_FEATURE_TOPK: &str = "FLM_PREROUTER_FEATURE_TOPK";
const INVALID_FEATURE_TOPK: &str = "invalid";
const CONFIG_JSON_FILENAME: &str = "config.json";
const MODEL_SAFETENSORS_FILENAME: &str = "model.safetensors";
const PREROUTER_ADAPTER_FILENAME: &str = "prerouter_edge0_8b.safetensors";
const PREROUTER_HEADER_JSON: &[u8] = br#"{"__metadata__":{"feature_topk":"executed"}}"#;
const EXPECTED_PREROUTER_ERR: &str = "Prerouter feature_topk mismatch";

const WORKSPACE_MANIFEST_REL: &str = "../../Cargo.toml";
const CRATE_MANIFEST_REL: &str = "Cargo.toml";
const BANNED_JINJA_CRATE: &str = "minijinja";

const CORPUS_MULTISCRIPT: &str = "the λé語🦀 stream\nthe quick fox";
const SUBWORD_VOCAB_START_ID: u32 = 256;
const UNK_TOKEN_ID: u32 = 0;
const MAX_STREAM_CHUNK_BYTES: usize = 8;
const NUM_MULTISCRIPT_SUBWORDS: usize = 6;
const SUBWORD_THE: &[u8] = b"the";
const SUBWORD_SPACE: &[u8] = b" ";
const SUBWORD_LATIN_E_ACUTE: &[u8] = "é".as_bytes();
const SUBWORD_GREEK_LAMBDA: &[u8] = "λ".as_bytes();
const SUBWORD_CJK_GO: &[u8] = "語".as_bytes();
const SUBWORD_EMOJI_CRAB: &[u8] = "🦀".as_bytes();
const MULTISCRIPT_SUBWORDS: [&[u8]; NUM_MULTISCRIPT_SUBWORDS] = [
    SUBWORD_THE,
    SUBWORD_SPACE,
    SUBWORD_LATIN_E_ACUTE,
    SUBWORD_GREEK_LAMBDA,
    SUBWORD_CJK_GO,
    SUBWORD_EMOJI_CRAB,
];

const TINY_VOCAB_SIZE: usize = 128;
const TINY_HIDDEN_SIZE: usize = 64;
const TINY_INTERMEDIATE_SIZE: usize = 128;
const TINY_GROUP_SIZE: usize = 64;
const TINY_NUM_LAYERS: usize = 2;
const TINY_NUM_EXPERTS: usize = 8;

const F32_ELEM_BYTES: usize = 4;
const RATIO_NUMERATOR_3: usize = 3;
const RATIO_DENOMINATOR_10: usize = 10;
const MAX_DEQUANT_GEMV_DIFF: f32 = 1e-4;
const DOMINANT_ROW_INDEX: usize = 37;
const DOMINANT_ROW_BOOST: f32 = 3.5;
const WEIGHT_SIN_SCALE: f32 = 0.25;
const WEIGHT_ROW_PRIME: usize = 7;
const WEIGHT_COL_PRIME: usize = 3;
const WEIGHT_MOD_PRIME: usize = 17;
const WEIGHT_CENTER_OFFSET: f32 = 8.0;
const INPUT_STEP_SCALE: f32 = 0.0625;

const EXPECTED_MLA_CROSSOVER: usize = 170;
const CLIP_BOUND: f32 = 1000.0;
const CLIP_SAFE_MID: f32 = 500.0;
const CLIP_SAFE_HIGH: f32 = 900.0;
const CLIP_SAFE_LOW: f32 = -999.0;
const CLIP_OVER_HIGH: f32 = 1001.0;
const CLIP_OVER_LOW: f32 = -1005.0;
const EXPECTED_CLIPPED_COUNT: usize = 3;
const MXFP4_BLOCK_ELEMS: usize = 32;
const MXFP4_BLOCK_BYTES: usize = 17;
const PERCENT_SCALE: usize = 100;
const MAX_AFFINE4_OVER_MXFP4_PCT: usize = 6;

const MSG_SYSTEM: &str = "Stay concise.";
const MSG_USER_1: &str = "Compute 6 * 7.";
const MSG_ASSISTANT_1: &str = "42";
const MSG_USER_2: &str = "Verify factor.";
const EXPECT_LOADER_MISMATCH_ERR: &str = "loader must fail loudly on feature_topk mismatch";
const UNKNOWN_ARCH_CONFIG_JSON: &str =
    r#"{"architectures":["UnsupportedDenseBaselineForCausalLM"],"hidden_size":64}"#;

#[must_use]
const fn build_tiny_bailing_spec() -> TinyBailingSpec {
    TinyBailingSpec {
        num_layers: TINY_NUM_LAYERS,
        num_experts: TINY_NUM_EXPERTS,
        hidden_size: TINY_HIDDEN_SIZE,
        intermediate_size: TINY_INTERMEDIATE_SIZE,
        vocab_size: TINY_VOCAB_SIZE,
        quant: QuantScheme::Affine4Bit {
            group_size: TINY_GROUP_SIZE,
        },
    }
}

fn minimal_prerouter_safetensors_bytes() -> Result<Vec<u8>, std::num::TryFromIntError> {
    let header_len = u64::try_from(PREROUTER_HEADER_JSON.len())?;
    let mut out = Vec::with_capacity(size_of::<u64>() + PREROUTER_HEADER_JSON.len());
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(PREROUTER_HEADER_JSON);
    Ok(out)
}

#[test]
fn test_l32_1_prerouter_fail_loud_and_agreement() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let spec = build_tiny_bailing_spec();
    std::fs::write(
        tmp.path().join(CONFIG_JSON_FILENAME),
        spec.config_json_string(),
    )?;
    std::fs::write(
        tmp.path().join(MODEL_SAFETENSORS_FILENAME),
        spec.generate_safetensors_bytes(),
    )?;
    std::fs::write(
        tmp.path().join(PREROUTER_ADAPTER_FILENAME),
        minimal_prerouter_safetensors_bytes()?,
    )?;

    // SAFETY: Test-scoped environment variable mutation restored before returning.
    unsafe {
        std::env::set_var(ENV_PREROUTER_FEATURE_TOPK, INVALID_FEATURE_TOPK);
    }
    let ctx = Arc::new(CpuDevice::new());
    let load_res = load_model_from_dir_with_options(ctx, tmp.path(), None, true);
    // SAFETY: Restores environment variable state immediately after loader call.
    unsafe {
        std::env::remove_var(ENV_PREROUTER_FEATURE_TOPK);
    }

    let err = load_res.expect_err(EXPECT_LOADER_MISMATCH_ERR);
    assert!(
        err.to_string().contains(EXPECTED_PREROUTER_ERR),
        "unexpected error message: {err}"
    );
    Ok(())
}

#[test]
fn test_l32_2_tokenizer_chunk_boundary_differential() -> Result<(), Box<dyn std::error::Error>> {
    let mut vocab: Vec<(u32, Vec<u8>)> =
        (0_u8..=u8::MAX).map(|b| (u32::from(b), vec![b])).collect();
    for (id, piece) in (SUBWORD_VOCAB_START_ID..).zip(MULTISCRIPT_SUBWORDS) {
        vocab.push((id, piece.to_vec()));
    }

    let tokenizer = RwkvTrieTokenizer::from_vocab(vocab, Some(UNK_TOKEN_ID), None)?;
    let encoded = tokenizer.encode(CORPUS_MULTISCRIPT, false)?;
    assert!(
        encoded.len() < CORPUS_MULTISCRIPT.len(),
        "multi-byte subwords must compress token count below raw byte length"
    );
    let full_decoded = tokenizer.decode(&encoded, false)?;
    assert_eq!(full_decoded, CORPUS_MULTISCRIPT);

    let raw_bytes = CORPUS_MULTISCRIPT.as_bytes();
    for chunk_size in 1..=MAX_STREAM_CHUNK_BYTES {
        let mut decoder = Utf8StreamDecoder::new();
        let mut streamed = String::with_capacity(raw_bytes.len());
        for chunk in raw_bytes.chunks(chunk_size) {
            decoder.push_into(chunk, &mut streamed);
        }
        decoder.finish_into(&mut streamed);
        assert_eq!(
            streamed, CORPUS_MULTISCRIPT,
            "streaming UTF-8 detokenizer diverged at chunk_size={chunk_size}"
        );
    }
    Ok(())
}

#[test]
fn test_l32_3_no_jinja_in_production_and_template_parity() -> Result<(), Box<dyn std::error::Error>>
{
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for rel in [WORKSPACE_MANIFEST_REL, CRATE_MANIFEST_REL] {
        let manifest_text = std::fs::read_to_string(manifest_dir.join(rel))?;
        assert!(
            !manifest_text.contains(BANNED_JINJA_CRATE),
            "{rel} must never declare {BANNED_JINJA_CRATE}"
        );
    }

    let md_tpl = MdTmplChatTemplate::default_for_style(ChatTemplateStyle::Bailing)?;
    let messages = vec![
        ChatMessage::system(MSG_SYSTEM),
        ChatMessage::user(MSG_USER_1),
        ChatMessage::assistant(MSG_ASSISTANT_1),
        ChatMessage::user(MSG_USER_2),
    ];

    for thinking in [ThinkingOption::On, ThinkingOption::Off] {
        let fast_tpl = ChatTemplate::new().with_thinking(thinking);
        for add_gen in [true, false] {
            let md_rendered = md_tpl.render_with_options(&messages, &[], thinking, add_gen)?;
            let fast_rendered = fast_tpl.render_with_tools(&messages, &[], add_gen)?;
            assert_eq!(
                md_rendered, fast_rendered,
                "md-tmpl and ChatTemplate diverged for thinking={thinking:?}, add_gen={add_gen}"
            );
        }
    }

    let on_prompt = md_tpl.render_with_options(&messages, &[], ThinkingOption::On, true)?;
    let off_prompt = md_tpl.render_with_options(&messages, &[], ThinkingOption::Off, true)?;
    assert_ne!(on_prompt, off_prompt);
    Ok(())
}

#[test]
fn test_l32_4_mla_absorption_crossover() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(MLA_CROSSOVER_QUERY_COUNT, EXPECTED_MLA_CROSSOVER);

    let cfg = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())?;
    assert!(cfg.kv_lora_rank > 0);
    assert!(cfg.num_attention_heads > 0);
    assert!(MLA_CROSSOVER_QUERY_COUNT > cfg.hidden_size);
    Ok(())
}

#[test]
fn test_l32_5_lm_head_4bit_vs_dequant_memory_and_accuracy() -> Result<(), Box<dyn std::error::Error>>
{
    let words_per_row = packed_row_words(TINY_HIDDEN_SIZE);
    let groups_per_row = num_groups(TINY_HIDDEN_SIZE, TINY_GROUP_SIZE)?;
    assert_eq!(words_per_row, TINY_HIDDEN_SIZE.div_euclid(NIBBLES_PER_U32));
    assert_eq!(groups_per_row, 1);

    let mut dense_weights = vec![0.0_f32; TINY_VOCAB_SIZE * TINY_HIDDEN_SIZE];
    for row_idx in 0..TINY_VOCAB_SIZE {
        for col_idx in 0..TINY_HIDDEN_SIZE {
            let centered = f32::from(u8::try_from(
                (row_idx * WEIGHT_ROW_PRIME + col_idx * WEIGHT_COL_PRIME) % WEIGHT_MOD_PRIME,
            )?) - WEIGHT_CENTER_OFFSET;
            let base = centered * WEIGHT_SIN_SCALE;
            let boost = if row_idx == DOMINANT_ROW_INDEX {
                DOMINANT_ROW_BOOST
            } else {
                0.0
            };
            dense_weights[row_idx * TINY_HIDDEN_SIZE + col_idx] = base + boost;
        }
    }

    let mut w_q = vec![0_u32; TINY_VOCAB_SIZE * words_per_row];
    let mut scales = vec![half::bf16::ZERO; TINY_VOCAB_SIZE * groups_per_row];
    let mut biases = vec![half::bf16::ZERO; TINY_VOCAB_SIZE * groups_per_row];

    for row_idx in 0..TINY_VOCAB_SIZE {
        let src_row = &dense_weights[row_idx * TINY_HIDDEN_SIZE..(row_idx + 1) * TINY_HIDDEN_SIZE];
        let dst_w = &mut w_q[row_idx * words_per_row..(row_idx + 1) * words_per_row];
        let dst_s = bytemuck::cast_slice_mut(
            &mut scales[row_idx * groups_per_row..(row_idx + 1) * groups_per_row],
        );
        let dst_b = bytemuck::cast_slice_mut(
            &mut biases[row_idx * groups_per_row..(row_idx + 1) * groups_per_row],
        );
        quantize_affine4_row_bf16(
            src_row,
            TINY_GROUP_SIZE,
            Estimator::RoundToNearest,
            dst_w,
            dst_s,
            dst_b,
        )?;
    }

    let lm_head = QuantLinear::new(
        TINY_HIDDEN_SIZE,
        TINY_VOCAB_SIZE,
        TINY_GROUP_SIZE,
        w_q.clone(),
        scales.clone(),
        biases.clone(),
    );

    let f32_bytes = TINY_VOCAB_SIZE * TINY_HIDDEN_SIZE * F32_ELEM_BYTES;
    let q4_bytes = lm_head.resident_weight_bytes();
    assert!(
        q4_bytes * RATIO_DENOMINATOR_10 < f32_bytes * RATIO_NUMERATOR_3,
        "4-bit Affine4 lm_head ({q4_bytes} B) must stay below 30% of f32 ({f32_bytes} B)"
    );

    let input = (0..TINY_HIDDEN_SIZE)
        .map(|i| {
            let step = f32::from(u8::try_from(i + 1)?);
            Ok::<f32, std::num::TryFromIntError>(step * INPUT_STEP_SCALE)
        })
        .collect::<Result<Vec<f32>, _>>()?;
    let mut logits_q4 = vec![0.0_f32; TINY_VOCAB_SIZE];
    lm_head.forward(&input, &mut logits_q4);

    let mut dequant_buf = vec![0.0_f32; TINY_HIDDEN_SIZE];
    for (row_idx, &logit_q4) in logits_q4.iter().enumerate() {
        let row_w = &w_q[row_idx * words_per_row..(row_idx + 1) * words_per_row];
        let row_s =
            bytemuck::cast_slice(&scales[row_idx * groups_per_row..(row_idx + 1) * groups_per_row]);
        let row_b =
            bytemuck::cast_slice(&biases[row_idx * groups_per_row..(row_idx + 1) * groups_per_row]);
        dequant_row_bf16(
            row_w,
            row_s,
            row_b,
            TINY_HIDDEN_SIZE,
            TINY_GROUP_SIZE,
            &mut dequant_buf,
        );
        let expected_dot: f32 = dequant_buf.iter().zip(&input).map(|(w, x)| w * x).sum();
        let diff = (logit_q4 - expected_dot).abs();
        assert!(
            diff < MAX_DEQUANT_GEMV_DIFF,
            "row {row_idx} 4-bit GEMV diverged from dequantized dot: diff={diff}"
        );
    }

    let argmax_q4 = logits_q4
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(idx, _)| idx);
    assert_eq!(argmax_q4, Some(DOMINANT_ROW_INDEX));
    Ok(())
}

#[test]
fn test_l32_6_hidden_state_clip_telemetry() {
    let mut h = vec![CLIP_SAFE_MID, CLIP_SAFE_HIGH, CLIP_SAFE_LOW];
    let counter = AtomicUsize::new(0);
    Model::apply_t1_guard_bound(&mut h, &counter, Some(CLIP_BOUND));
    assert_eq!(counter.load(Ordering::SeqCst), 0);

    let mut h2 = vec![CLIP_SAFE_MID, CLIP_OVER_HIGH, CLIP_OVER_LOW, f32::NAN];
    Model::apply_t1_guard_bound(&mut h2, &counter, Some(CLIP_BOUND));
    assert_eq!(counter.load(Ordering::SeqCst), EXPECTED_CLIPPED_COUNT);
    assert_eq!(h2, vec![CLIP_SAFE_MID, CLIP_BOUND, -CLIP_BOUND, 0.0]);
}

#[test]
fn test_l32_7_to_11_systems_and_scope_decisions() -> Result<(), Box<dyn std::error::Error>> {
    let bounds_spec = TinyModelSpec {
        num_layers: TINY_NUM_LAYERS,
        num_experts: TINY_NUM_EXPERTS,
        hidden_size: TINY_HIDDEN_SIZE,
        intermediate_size: TINY_INTERMEDIATE_SIZE,
        group_size: TINY_GROUP_SIZE,
        vocab_size: TINY_VOCAB_SIZE,
    };
    assert!(bounds_spec.fits_test_bounds());

    let tiny_spec = build_tiny_bailing_spec();
    let cfg_str = tiny_spec.config_json_string();
    let parsed_cfg = ModelConfig::from_json_str(&cfg_str)?;
    assert_eq!(parsed_cfg.hidden_size, TINY_HIDDEN_SIZE);
    assert_eq!(parsed_cfg.vocab_size, TINY_VOCAB_SIZE);

    let cfg_json: serde_json::Value = serde_json::from_str(&cfg_str)?;
    let arch = ArchRegistry::resolve(None, &cfg_json)?;
    assert_eq!(arch.id(), ArchId::BAILING);
    assert_eq!(arch.detect(&cfg_json), Detection::Claim(Confidence::Exact));

    // L32.9: Affine4 (4.5 bpw) vs MXFP4 (4.25 bpw) resident delta stays below 6%.
    let affine4_proj = QuantLinear::zeros(parsed_cfg.hidden_size, parsed_cfg.vocab_size);
    let affine4_bytes = affine4_proj.resident_weight_bytes();
    let mxfp4_bytes = parsed_cfg.vocab_size
        * parsed_cfg.hidden_size.div_euclid(MXFP4_BLOCK_ELEMS)
        * MXFP4_BLOCK_BYTES;
    assert!(affine4_bytes > mxfp4_bytes);
    assert!(
        (affine4_bytes - mxfp4_bytes) * PERCENT_SCALE < mxfp4_bytes * MAX_AFFINE4_OVER_MXFP4_PCT
    );

    // L32.10: Unsupported architecture families fail closed via ArchError::NoAdapterMatched.
    let unknown_json: serde_json::Value = serde_json::from_str(UNKNOWN_ARCH_CONFIG_JSON)?;
    let arch_err = match ArchRegistry::resolve(None, &unknown_json) {
        Ok(unexpected) => panic!("expected NoAdapterMatched, got {}", unexpected.id()),
        Err(err) => err,
    };
    assert!(matches!(arch_err, ArchError::NoAdapterMatched(_)));

    // L32.11: Offline SafeTensors checkpoint validates against resolved ModelSpec with zero Python.
    let resolved_spec = arch.spec(&cfg_json)?;
    let st_bytes = tiny_spec.generate_safetensors_bytes();
    let archive = SafeTensors::from_bytes(&st_bytes)?;
    let weight_map = WeightMap::validate_spec(&archive, &resolved_spec)?;
    assert_ne!(weight_map.canonical_keys.len(), 0);
    Ok(())
}
