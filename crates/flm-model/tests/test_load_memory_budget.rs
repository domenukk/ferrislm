// verification-level: V5
//! Tests verifying that `QuantLinear` eliminates heap duplication and maintains peak RSS
//! within strict memory budgets.
#![cfg(test)]

use std::{fs::File, io::Write, sync::Arc};

use flm_model::{HARD_CEILING_BYTES, QuantLinear, current_peak_rss_bytes};
use flm_safetensors::SafeTensors;

const TEST_IN_FEATURES: usize = 128;
const TEST_OUT_FEATURES: usize = 64;
const TEST_GROUP_SIZE: usize = 64;
const RSS_BUDGET_CEILING_BYTES: u64 = 512 * 1024 * 1024; // 512 MB conservative ceiling for tests

#[test]
fn test_quant_linear_zeros_has_no_f32_metadata() {
    let linear =
        QuantLinear::zeros_with_group_size(TEST_IN_FEATURES, TEST_OUT_FEATURES, TEST_GROUP_SIZE);

    assert_eq!(linear.in_features, TEST_IN_FEATURES);
    assert_eq!(linear.out_features, TEST_OUT_FEATURES);
    assert_eq!(linear.group_size, TEST_GROUP_SIZE);
    assert_eq!(
        linear.w_q.len(),
        TEST_OUT_FEATURES * TEST_IN_FEATURES.div_euclid(8)
    );
    assert_eq!(
        linear.scales.len(),
        TEST_OUT_FEATURES * TEST_IN_FEATURES.div_euclid(TEST_GROUP_SIZE)
    );
    assert_eq!(
        linear.biases.len(),
        TEST_OUT_FEATURES * TEST_IN_FEATURES.div_euclid(TEST_GROUP_SIZE)
    );

    // Execute forward and dequant_row without panic
    let x = vec![1.0f32; TEST_IN_FEATURES];
    let mut out = vec![0.0f32; TEST_OUT_FEATURES];
    linear.forward(&x, &mut out);
    assert_eq!(out, vec![0.0f32; TEST_OUT_FEATURES]);

    let mut row_buf = vec![0.0f32; TEST_IN_FEATURES];
    linear.dequant_row(0, &mut row_buf);
    assert_eq!(row_buf, vec![0.0f32; TEST_IN_FEATURES]);
}

#[test]
fn test_quant_linear_dequant_row_numeric_correctness() {
    let in_f: usize = 64;
    let out_f: usize = 2;
    let group_size: usize = 64;
    // 8 nibbles per u32 = [1, 2, 3, 4, 5, 6, 7, 8]
    let word = 0x8765_4321_u32;
    let words_per_row = in_f.div_euclid(8); // 8 words
    let w_q = vec![word; out_f * words_per_row];

    let scales = vec![half::bf16::from_f32(2.0), half::bf16::from_f32(3.0)];
    let biases = vec![half::bf16::from_f32(1.0), half::bf16::from_f32(0.5)];

    let linear = QuantLinear::new(in_f, out_f, group_size, w_q, scales, biases);

    let mut row0 = vec![0.0f32; in_f];
    linear.dequant_row(0, &mut row0);

    // Check first 8 elements of row 0:
    // val = scale * nibble + bias = 2.0 * nibble + 1.0
    // nibbles = [1, 2, 3, 4, 5, 6, 7, 8]
    // expected = [3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0]
    let expected = [3.0f32, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0];
    for (i, &exp) in expected.iter().enumerate() {
        assert!(
            (row0[i] - exp).abs() < 1e-5,
            "Mismatch at index {i}: got {}, expected {exp}",
            row0[i]
        );
    }
}

#[test]
fn test_load_memory_budget_within_conservative_ceiling() {
    let peak_rss = current_peak_rss_bytes();
    if peak_rss > 0 {
        assert!(
            peak_rss < HARD_CEILING_BYTES,
            "Peak RSS {peak_rss} exceeds hard ceiling {HARD_CEILING_BYTES}"
        );
        assert!(
            peak_rss < RSS_BUDGET_CEILING_BYTES,
            "Peak RSS {peak_rss} exceeds test ceiling {RSS_BUDGET_CEILING_BYTES}"
        );
    }
}

#[test]
fn test_real_model_load_peak_rss_under_hard_ceiling() {
    let temp_dir = tempfile::tempdir().expect("must create temp dir for tiny model");
    let real_dir =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b");
    let use_real =
        flm_testkit::real_weights_enabled() && real_dir.join("model.safetensors").exists();
    let model_dir = if use_real {
        real_dir
    } else {
        let spec = flm_testkit::tiny::TinyBailingSpec {
            num_layers: 2,
            ..Default::default()
        };
        spec.create_in_dir(temp_dir.path()).unwrap()
    };
    let ctx = Arc::new(
        gpu_compute::vulkan::Context::builder()
            .build()
            .expect("Vulkan context"),
    );
    let model = flm_model::loader::load_model_from_dir(ctx, &model_dir)
        .expect("load_model_from_dir on real model");

    // Verify word embeddings is genuine zero-copy
    assert!(
        !model.word_embeddings.w_q.has_fallback(),
        "word_embeddings w_q has unexpected fallback copy!"
    );

    // Verify an expert projection is genuine zero-copy
    if let flm_model::model::MlpModule::Moe(ref moe) = model.layers[1].mlp {
        assert!(
            !moe.experts[0].up_proj.w_q.has_fallback(),
            "expert 0 up_proj w_q has unexpected fallback copy!"
        );
    } else {
        panic!("Layer 1 mlp is not MoE!");
    }

    let peak_rss = current_peak_rss_bytes();
    eprintln!(
        "REAL MODEL LOAD PEAK RSS: {} bytes ({} MB), HARD_CEILING_BYTES: {} bytes ({} MB)",
        peak_rss,
        peak_rss.div_euclid(1024 * 1024),
        HARD_CEILING_BYTES,
        HARD_CEILING_BYTES.div_euclid(1024 * 1024)
    );
    assert!(
        peak_rss < HARD_CEILING_BYTES,
        "Peak RSS {peak_rss} exceeded HARD_CEILING_BYTES {HARD_CEILING_BYTES}"
    );
}

fn create_synthetic_checkpoint_with_alignment(
    path: &std::path::Path,
    hidden: usize,
    vocab: usize,
    align_rem: usize,
) -> std::io::Result<()> {
    let quant_gs = 64;
    let w_bytes = vocab * hidden.div_euclid(8) * 4;
    let s_bytes = vocab * hidden.div_euclid(quant_gs) * 2;
    let b_bytes = vocab * hidden.div_euclid(quant_gs) * 2;
    let norm_bytes = hidden * 2;

    let mut offset = 0usize;
    let mut add_tensor = |dtype: &str, shape: Vec<usize>, size: usize| -> serde_json::Value {
        let start = offset;
        offset += size;
        serde_json::json!({
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [start, offset]
        })
    };

    let mut tensors = serde_json::Map::new();
    tensors.insert(
        "model.word_embeddings.weight".to_owned(),
        add_tensor("U32", vec![vocab, hidden.div_euclid(8)], w_bytes),
    );
    tensors.insert(
        "model.word_embeddings.scales".to_owned(),
        add_tensor("BF16", vec![vocab, hidden.div_euclid(quant_gs)], s_bytes),
    );
    tensors.insert(
        "model.word_embeddings.biases".to_owned(),
        add_tensor("BF16", vec![vocab, hidden.div_euclid(quant_gs)], b_bytes),
    );
    tensors.insert(
        "model.norm.weight".to_owned(),
        add_tensor("BF16", vec![hidden], norm_bytes),
    );
    tensors.insert(
        "lm_head.weight".to_owned(),
        add_tensor("U32", vec![vocab, hidden.div_euclid(8)], w_bytes),
    );
    tensors.insert(
        "lm_head.scales".to_owned(),
        add_tensor("BF16", vec![vocab, hidden.div_euclid(quant_gs)], s_bytes),
    );
    tensors.insert(
        "lm_head.biases".to_owned(),
        add_tensor("BF16", vec![vocab, hidden.div_euclid(quant_gs)], b_bytes),
    );

    let mut header_json = serde_json::to_vec(&tensors)?;
    while (8 + header_json.len()) % 8 != align_rem {
        header_json.push(b' ');
    }
    let header_len = u64::try_from(header_json.len())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

    let mut file = File::create(path)?;
    file.write_all(&header_len.to_le_bytes())?;
    file.write_all(&header_json)?;
    let zero_chunk = vec![0u8; 65536];
    let mut remaining = offset;
    while remaining > 0 {
        let to_write = remaining.min(zero_chunk.len());
        if let Some(chunk) = zero_chunk.get(..to_write) {
            file.write_all(chunk)?;
        }
        remaining -= to_write;
    }
    file.flush()?;
    Ok(())
}

fn create_synthetic_checkpoint(
    path: &std::path::Path,
    hidden: usize,
    vocab: usize,
) -> std::io::Result<()> {
    create_synthetic_checkpoint_with_alignment(path, hidden, vocab, 0)
}

#[test]
fn test_zero_copy_safetensors_quant_linear_loading() {
    let temp_dir = std::env::temp_dir().join(format!("flm_model_test_{}", std::process::id()));
    std::fs::create_dir_all(&temp_dir).expect("create temp dir");
    let file_path = temp_dir.join("model.safetensors");

    let hidden = 128;
    let vocab = 256;
    create_synthetic_checkpoint(&file_path, hidden, vocab).expect("create synthetic checkpoint");

    let st = Arc::new(SafeTensors::open(&file_path).expect("open safetensors"));
    let quant =
        flm_model::loader::load_quant_linear(&st, "model.word_embeddings", hidden, vocab, 64)
            .expect("load quant linear");

    assert_eq!(quant.in_features, hidden);
    assert_eq!(quant.out_features, vocab);
    assert_eq!(quant.group_size, 64);

    // Verify backing is ZeroCopy without fallback
    assert!(
        !quant.w_q.has_fallback(),
        "Expected zero-copy without fallback for w_q"
    );
    assert!(
        !quant.scales.has_fallback(),
        "Expected zero-copy without fallback for scales"
    );
    assert!(
        !quant.biases.has_fallback(),
        "Expected zero-copy without fallback for biases"
    );

    // Verify reading elements works without panic and still has no fallback (since aligned)
    let x = vec![0.5f32; hidden];
    let mut out = vec![0.0f32; vocab];
    quant.forward(&x, &mut out);
    assert_eq!(out, vec![0.0f32; vocab]);
    assert!(
        !quant.w_q.has_fallback(),
        "Aligned zero-copy should not allocate fallback on forward"
    );

    drop(st);
    std::fs::remove_file(&file_path).expect("remove temp file");
    std::fs::remove_dir(&temp_dir).expect("remove temp dir");
}

#[test]
fn test_unaligned_safetensors_zero_copy_no_eager_allocation() {
    let temp_dir = std::env::temp_dir().join(format!("flm_model_unaligned_{}", std::process::id()));
    std::fs::create_dir_all(&temp_dir).expect("create temp dir");
    let file_path = temp_dir.join("model_unaligned.safetensors");

    let hidden = 128;
    let vocab = 256;
    // align_rem = 1 forces (8 + header_len) % 8 == 1, so data_offsets start at an unaligned address
    create_synthetic_checkpoint_with_alignment(&file_path, hidden, vocab, 1)
        .expect("create unaligned synthetic checkpoint");

    let st = Arc::new(SafeTensors::open(&file_path).expect("open safetensors"));
    let quant =
        flm_model::loader::load_quant_linear(&st, "model.word_embeddings", hidden, vocab, 64)
            .expect("load quant linear from unaligned safetensors");

    // Crucial invariant: loading an unaligned safetensors shard MUST NOT eagerly allocate fallback heap memory!
    assert!(
        !quant.w_q.has_fallback(),
        "Unaligned safetensors must not eagerly allocate fallback on load"
    );
    assert!(
        !quant.scales.has_fallback(),
        "Unaligned safetensors scales must not eagerly allocate fallback on load"
    );
    assert!(
        !quant.biases.has_fallback(),
        "Unaligned safetensors biases must not eagerly allocate fallback on load"
    );

    // Accessing raw bytes (as done by GPU upload and ExpertBundle::as_bundle_ref) MUST NOT allocate fallback!
    assert_eq!(quant.w_q.as_bytes().len(), vocab * hidden.div_euclid(8) * 4);
    assert!(
        !quant.w_q.has_fallback(),
        "as_bytes() must not allocate fallback heap memory"
    );

    // Only when CPU forward/as_slice is explicitly called does it lazily materialize the aligned copy
    let x = vec![0.5f32; hidden];
    let mut out = vec![0.0f32; vocab];
    quant.forward(&x, &mut out);
    assert_eq!(out, vec![0.0f32; vocab]);
    assert!(
        quant.w_q.has_fallback(),
        "CPU forward on unaligned slice should lazily initialize fallback"
    );

    drop(st);
    std::fs::remove_file(&file_path).expect("remove temp file");
    std::fs::remove_dir(&temp_dir).expect("remove temp dir");
}

#[test]
fn test_pread_source_upload_and_embed_gather_never_materialize_fallback() {
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let file_path = temp_dir.path().join("model_pread.safetensors");

    let hidden = 128;
    let vocab = 256;
    create_synthetic_checkpoint(&file_path, hidden, vocab).expect("create synthetic checkpoint");

    let pread_src =
        flm_safetensors::FilePreadSource::open(&file_path).expect("open FilePreadSource");
    let st =
        Arc::new(SafeTensors::from_source(Box::new(pread_src)).expect("safetensors from pread"));

    let ctx: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(
        gpu_compute::vulkan::Context::builder()
            .build()
            .expect("Vulkan context"),
    );

    let head = flm_model::loader::load_quant_linear_with_context(
        &st,
        "lm_head",
        hidden,
        vocab,
        64,
        Some(&ctx),
    )
    .expect("load_quant_linear_with_context with pread");
    assert!(!head.w_q.is_mapped());
    assert!(
        !head.w_q.has_fallback(),
        "GPU upload via load_quant_linear_with_context must not materialize w_q fallback on pread"
    );
    assert!(
        !head.scales.has_fallback(),
        "load_quant_linear_with_context must not materialize scales fallback on pread"
    );
    assert!(
        !head.biases.has_fallback(),
        "load_quant_linear_with_context must not materialize biases fallback on pread"
    );

    let embed =
        flm_model::loader::load_quant_linear(&st, "model.word_embeddings", hidden, vocab, 64)
            .expect("load_quant_linear embed with pread");
    let mut row_out = vec![1.0f32; hidden];
    embed.dequant_row(7, &mut row_out);
    assert_eq!(row_out, vec![0.0f32; hidden]);
    assert!(
        !embed.w_q.has_fallback() && !embed.scales.has_fallback() && !embed.biases.has_fallback(),
        "dequant_row on FilePreadSource must read only the requested row without populating fallback"
    );

    let mut gather_out = vec![1.0f32; hidden * 3];
    embed
        .embed_gather(&[0, 7, 255], None, &mut gather_out)
        .expect("embed_gather on pread");
    assert_eq!(gather_out, vec![0.0f32; hidden * 3]);
    assert!(
        !embed.w_q.has_fallback() && !embed.scales.has_fallback() && !embed.biases.has_fallback(),
        "embed_gather on FilePreadSource must read only the requested token rows without populating fallback"
    );
}
