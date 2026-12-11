// verification-level: V5
//! Multi-format OPFS checkpoint classification, Strata `MobileLowRam` download filtering,
//! standalone/split GGUF WebGPU execution without `config.json`, `OpfsStrataPackHandles`
//! 64-bit `ByteSource` pinning, and `> 4 GiB` virtual-offset addressing (`L191.B`).
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    ContentPart, GenerateRequest, InferenceBackend, Message, MessageId, MessageMeta, Role,
    RunPriority, SessionExecutionMode, TokenCount, TokenEvent,
};
use flm_safetensors::{
    GGUF_DEFAULT_ALIGNMENT, GgufMetadataValue, GgufTensorType, SafeTensors, build_gguf_v3_bytes,
};
use flm_web::{
    HfHubBrowserClient, HfLfsInfo, HfModelApiInfo, HfRepoSpec, HfSiblingEntry, ModelArtefact,
    OpfsHandleMultiplexer, OpfsSource, VerifiedManifest, VerifiedManifestExt, VerifiedOpfsModelDir,
    WebLocalBackend,
    backend::OpfsCheckpointFormat,
    hf_hub::{compute_sha256_hex, filter_browser_repo_siblings},
};

const FOUR_GIB: u64 = 4_294_967_296;
const FIVE_GIB: u64 = 5_368_709_120;

const GGUF_HIDDEN_SIZE: usize = 64;
const GGUF_INTERMEDIATE_SIZE: usize = 128;
const GGUF_NUM_LAYERS: usize = 2;
const GGUF_NUM_HEADS: u32 = 2;
const GGUF_VOCAB_SIZE: usize = 320;
const GGUF_CONTEXT_LENGTH: u32 = 256;
const Q4_0_BLOCK_ELEMS: usize = 32;
const Q4_0_BLOCK_BYTES: usize = 18;
const F16_ONE_LE: [u8; 2] = [0x00, 0x3C];
const F16_SMALL_SCALE_LE: [u8; 2] = [0x00, 0x24]; // 2^-7 = 0.0078125

fn encode_q4_0_matrix(
    out_rows: usize,
    in_cols: usize,
    seed: u64,
    boost_row: Option<usize>,
) -> Vec<u8> {
    assert_eq!(in_cols % Q4_0_BLOCK_ELEMS, 0);
    let blocks_per_row = in_cols.div_euclid(Q4_0_BLOCK_ELEMS);
    let mut out = Vec::with_capacity(out_rows * blocks_per_row * Q4_0_BLOCK_BYTES);
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    for row in 0..out_rows {
        let is_boosted = boost_row == Some(row);
        for blk in 0..blocks_per_row {
            let scale_bytes = if is_boosted {
                F16_ONE_LE
            } else {
                F16_SMALL_SCALE_LE
            };
            out.extend_from_slice(&scale_bytes);
            for q_idx in 0..16_usize {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add((row as u64) * 131 + (blk as u64) * 17 + (q_idx as u64));
                let byte = if is_boosted {
                    0xEE_u8 // +6 in both low and high signed Q4_0 nibbles (14 - 8 = +6)
                } else {
                    let lo = u8::try_from((state >> 32) & 0x03)
                        .expect("masked 2-bit")
                        .wrapping_add(7);
                    let hi = u8::try_from((state >> 40) & 0x03)
                        .expect("masked 2-bit")
                        .wrapping_add(7);
                    lo | (hi << 4)
                };
                out.push(byte);
            }
        }
    }
    out
}

fn encode_f32_ones(len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 4);
    for _ in 0..len {
        out.extend_from_slice(&1.0_f32.to_le_bytes());
    }
    out
}

fn build_unigram_vocab_metadata() -> (Vec<String>, Vec<f32>, Vec<i32>) {
    let mut tokens = Vec::with_capacity(GGUF_VOCAB_SIZE);
    let mut scores = Vec::with_capacity(GGUF_VOCAB_SIZE);
    let mut token_types = Vec::with_capacity(GGUF_VOCAB_SIZE);

    tokens.push("<unk>".to_owned());
    scores.push(0.0);
    token_types.push(flm_tokenizer::gguf_vocab::GGUF_TOKEN_TYPE_UNKNOWN);

    tokens.push("<s>".to_owned());
    scores.push(0.0);
    token_types.push(flm_tokenizer::gguf_vocab::GGUF_TOKEN_TYPE_CONTROL);

    tokens.push("</s>".to_owned());
    scores.push(0.0);
    token_types.push(flm_tokenizer::gguf_vocab::GGUF_TOKEN_TYPE_CONTROL);

    for byte_val in 0_u16..=255_u16 {
        tokens.push(format!("<0x{byte_val:02X}>"));
        scores.push(-8.0);
        token_types.push(flm_tokenizer::gguf_vocab::GGUF_TOKEN_TYPE_BYTE);
    }

    let word_pieces = [
        "\u{2581}WebGPU",
        "\u{2581}OPFS",
        "\u{2581}GGUF",
        "\u{2581}Hello",
        "\u{2581}world",
        "\u{2581}stream",
        "\u{2581}ready",
        "\u{2581}ok",
    ];
    for piece in word_pieces {
        tokens.push(piece.to_owned());
        scores.push(-1.0);
        token_types.push(flm_tokenizer::gguf_vocab::GGUF_TOKEN_TYPE_NORMAL);
    }

    while tokens.len() < GGUF_VOCAB_SIZE {
        let idx = tokens.len();
        tokens.push(format!("\u{2581}tok{idx}"));
        scores.push(-2.5);
        token_types.push(flm_tokenizer::gguf_vocab::GGUF_TOKEN_TYPE_NORMAL);
    }

    (tokens, scores, token_types)
}

fn build_synthetic_llama_gguf_shards(split_into_two: bool) -> Vec<(String, Vec<u8>)> {
    let (vocab_tokens, vocab_scores, vocab_types) = build_unigram_vocab_metadata();
    let target_word_id = 259_usize; // "\u{2581}WebGPU"

    let mut base_meta: Vec<(&str, GgufMetadataValue)> = vec![
        (
            "general.architecture",
            GgufMetadataValue::String("llama".to_owned()),
        ),
        (
            "llama.block_count",
            GgufMetadataValue::U32(u32::try_from(GGUF_NUM_LAYERS).expect("layers u32")),
        ),
        (
            "llama.context_length",
            GgufMetadataValue::U32(GGUF_CONTEXT_LENGTH),
        ),
        (
            "llama.embedding_length",
            GgufMetadataValue::U32(u32::try_from(GGUF_HIDDEN_SIZE).expect("hidden u32")),
        ),
        (
            "llama.feed_forward_length",
            GgufMetadataValue::U32(u32::try_from(GGUF_INTERMEDIATE_SIZE).expect("ffn u32")),
        ),
        (
            "llama.attention.head_count",
            GgufMetadataValue::U32(GGUF_NUM_HEADS),
        ),
        (
            "llama.attention.head_count_kv",
            GgufMetadataValue::U32(GGUF_NUM_HEADS),
        ),
        (
            "llama.attention.layer_norm_rms_epsilon",
            GgufMetadataValue::F32(1e-5),
        ),
        ("llama.rope.freq_base", GgufMetadataValue::F32(10_000.0)),
        (
            "general.vocab_size",
            GgufMetadataValue::U32(u32::try_from(GGUF_VOCAB_SIZE).expect("vocab u32")),
        ),
        (
            "tokenizer.ggml.model",
            GgufMetadataValue::String("llama".to_owned()),
        ),
        (
            "tokenizer.ggml.tokens",
            GgufMetadataValue::StringArray(vocab_tokens),
        ),
        (
            "tokenizer.ggml.scores",
            GgufMetadataValue::F32Array(vocab_scores),
        ),
        (
            "tokenizer.ggml.token_type",
            GgufMetadataValue::I32Array(vocab_types),
        ),
        ("tokenizer.ggml.unknown_token_id", GgufMetadataValue::U32(0)),
        ("tokenizer.ggml.bos_token_id", GgufMetadataValue::U32(1)),
        ("tokenizer.ggml.eos_token_id", GgufMetadataValue::U32(2)),
    ];

    let h_u64 = GGUF_HIDDEN_SIZE as u64;
    let ff_u64 = GGUF_INTERMEDIATE_SIZE as u64;
    let v_u64 = GGUF_VOCAB_SIZE as u64;

    let mut owned_tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = vec![
        (
            "token_embd.weight".to_owned(),
            vec![h_u64, v_u64],
            GgufTensorType::Q4_0,
            encode_q4_0_matrix(GGUF_VOCAB_SIZE, GGUF_HIDDEN_SIZE, 11, Some(1)),
        ),
        (
            "output_norm.weight".to_owned(),
            vec![h_u64],
            GgufTensorType::F32,
            encode_f32_ones(GGUF_HIDDEN_SIZE),
        ),
        (
            "output.weight".to_owned(),
            vec![h_u64, v_u64],
            GgufTensorType::Q4_0,
            encode_q4_0_matrix(GGUF_VOCAB_SIZE, GGUF_HIDDEN_SIZE, 29, Some(target_word_id)),
        ),
    ];

    for layer in 0..GGUF_NUM_LAYERS {
        let seed_base = ((layer + 1) * 100) as u64;
        owned_tensors.push((
            format!("blk.{layer}.attn_norm.weight"),
            vec![h_u64],
            GgufTensorType::F32,
            encode_f32_ones(GGUF_HIDDEN_SIZE),
        ));
        owned_tensors.push((
            format!("blk.{layer}.ffn_norm.weight"),
            vec![h_u64],
            GgufTensorType::F32,
            encode_f32_ones(GGUF_HIDDEN_SIZE),
        ));
        for (sfx, s_off) in [
            ("attn_q", 1_u64),
            ("attn_k", 2),
            ("attn_v", 3),
            ("attn_output", 4),
        ] {
            owned_tensors.push((
                format!("blk.{layer}.{sfx}.weight"),
                vec![h_u64, h_u64],
                GgufTensorType::Q4_0,
                encode_q4_0_matrix(GGUF_HIDDEN_SIZE, GGUF_HIDDEN_SIZE, seed_base + s_off, None),
            ));
        }
        owned_tensors.push((
            format!("blk.{layer}.ffn_gate.weight"),
            vec![h_u64, ff_u64],
            GgufTensorType::Q4_0,
            encode_q4_0_matrix(
                GGUF_INTERMEDIATE_SIZE,
                GGUF_HIDDEN_SIZE,
                seed_base + 5,
                None,
            ),
        ));
        owned_tensors.push((
            format!("blk.{layer}.ffn_up.weight"),
            vec![h_u64, ff_u64],
            GgufTensorType::Q4_0,
            encode_q4_0_matrix(
                GGUF_INTERMEDIATE_SIZE,
                GGUF_HIDDEN_SIZE,
                seed_base + 6,
                None,
            ),
        ));
        owned_tensors.push((
            format!("blk.{layer}.ffn_down.weight"),
            vec![ff_u64, h_u64],
            GgufTensorType::Q4_0,
            encode_q4_0_matrix(
                GGUF_HIDDEN_SIZE,
                GGUF_INTERMEDIATE_SIZE,
                seed_base + 7,
                None,
            ),
        ));
    }

    if !split_into_two {
        let refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = owned_tensors
            .iter()
            .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.as_slice()))
            .collect();
        let bytes =
            build_gguf_v3_bytes(&base_meta, &refs, GGUF_DEFAULT_ALIGNMENT).expect("build GGUF v3");
        return vec![("tiny-llama-Q4_0.gguf".to_owned(), bytes)];
    }

    let mid = owned_tensors.len().div_euclid(2);
    let (first_half, second_half) = owned_tensors.split_at(mid);

    let mut meta_0 = base_meta.clone();
    meta_0.push(("split.no", GgufMetadataValue::U16(0)));
    meta_0.push(("split.count", GgufMetadataValue::U16(2)));
    let refs_0: Vec<(&str, &[u64], GgufTensorType, &[u8])> = first_half
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.as_slice()))
        .collect();
    let shard_0 =
        build_gguf_v3_bytes(&meta_0, &refs_0, GGUF_DEFAULT_ALIGNMENT).expect("build GGUF shard 0");

    base_meta.retain(|(k, _)| *k == "general.architecture");
    base_meta.push(("split.no", GgufMetadataValue::U16(1)));
    base_meta.push(("split.count", GgufMetadataValue::U16(2)));
    let refs_1: Vec<(&str, &[u64], GgufTensorType, &[u8])> = second_half
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.as_slice()))
        .collect();
    let shard_1 = build_gguf_v3_bytes(&base_meta, &refs_1, GGUF_DEFAULT_ALIGNMENT)
        .expect("build GGUF shard 1");

    vec![
        ("tiny-llama-Q4_0-00001-of-00002.gguf".to_owned(), shard_0),
        ("tiny-llama-Q4_0-00002-of-00002.gguf".to_owned(), shard_1),
    ]
}

fn make_sibling(rfilename: &str, size: u64, seed_byte: u8) -> HfSiblingEntry {
    let sample = [seed_byte; 32];
    let oid = compute_sha256_hex(&sample);
    HfSiblingEntry {
        rfilename: rfilename.to_owned(),
        size: Some(size),
        blob_id: None,
        lfs: Some(HfLfsInfo {
            oid,
            size,
            pointer_size: Some(132),
        }),
    }
}

fn verify_checkpoint_format_detection_invariants() {
    // 1. SafeTensors (single + sharded)
    assert_eq!(
        OpfsCheckpointFormat::detect_from_paths([
            "config.json",
            "tokenizer.json",
            "model.safetensors"
        ])
        .expect("single SafeTensors"),
        OpfsCheckpointFormat::SafeTensors
    );
    assert_eq!(
        OpfsCheckpointFormat::detect_from_paths([
            "config.json",
            "model.safetensors.index.json",
            "model-00001-of-00005.safetensors",
            "model-00002-of-00005.safetensors",
        ])
        .expect("sharded SafeTensors"),
        OpfsCheckpointFormat::SafeTensors
    );

    // 2. Standalone GGUF (with and without companion config.json / mmproj sidecar)
    assert_eq!(
        OpfsCheckpointFormat::detect_from_paths(["model-Q4_K_M.gguf"]).expect("standalone GGUF"),
        OpfsCheckpointFormat::Gguf
    );
    assert_eq!(
        OpfsCheckpointFormat::detect_from_paths([
            "config.json",
            "tokenizer.json",
            "model-Q4_K_M.gguf",
            "mmproj-model-f16.gguf",
        ])
        .expect("GGUF repo with config.json + mmproj"),
        OpfsCheckpointFormat::Gguf
    );

    // 3. StrataPack MUST NEVER be classified as Gguf even though it contains model-skeleton.gguf & ple-fp8.gguf!
    assert_eq!(
        OpfsCheckpointFormat::detect_from_paths([
            "model-skeleton.gguf",
            "experts.bin",
            "native_experts.txt",
            "index.txt",
            "latent_dense_q4.bin",
            "labels.bin",
            "ple-fp8.gguf",
            "model.json",
            "scales/l0.f32",
            "tokenizer/vocab.json",
            "mmproj-bf16.gguf",
        ])
        .expect("complete StrataPack"),
        OpfsCheckpointFormat::StrataPack
    );

    // Incomplete Strata pack with model-skeleton.gguf alone must error loudly, NEVER fall back to Gguf!
    let incomplete_strata_err =
        OpfsCheckpointFormat::detect_from_paths(["model-skeleton.gguf", "ple-fp8.gguf"])
            .expect_err("incomplete Strata pack must not be misclassified as Gguf");
    assert!(
        incomplete_strata_err
            .to_string()
            .contains("Incomplete StrataPack checkpoint"),
        "unexpected incomplete Strata error: {incomplete_strata_err}"
    );

    // 4. Standalone mmproj-*.gguf sidecar without a language model must fail loudly, NEVER Gguf!
    let mmproj_only_err = OpfsCheckpointFormat::detect_from_paths([
        "mmproj-model-f16.gguf",
        "mmproj.gguf",
        "README.md",
    ])
    .expect_err("mmproj sidecars alone must never be classified as Gguf");
    assert!(
        mmproj_only_err
            .to_string()
            .contains("No supported SafeTensors, GGUF, or StrataPack"),
        "unexpected mmproj-only error: {mmproj_only_err}"
    );
}

fn verify_strata_and_gguf_browser_download_filtering() {
    // 1. Strata repo WITH latent_dense_q4.bin: retains MobileLowRam core + scales/* + tokenizer/*,
    //    skips dense.bin, latent_dense_q8.bin, mtp/*, mmproj*, profile.bin, README.md.
    let strata_siblings = vec![
        make_sibling("README.md", 2048, 1),
        make_sibling("model.json", 512, 2),
        make_sibling("model-skeleton.gguf", 6_000_000_000, 3),
        make_sibling("experts.bin", 42_000_000_000, 4),
        make_sibling("native_experts.txt", 4096, 5),
        make_sibling("index.txt", 32_768, 6),
        make_sibling("labels.bin", 98_304, 7),
        make_sibling("latent_dense_q4.bin", 1_100_000_000, 8),
        make_sibling("latent_dense_q8.bin", 2_100_000_000, 9),
        make_sibling("dense.bin", 6_000_000_000, 10),
        make_sibling("ple-fp8.gguf", 51_000_000_000, 11),
        make_sibling("profile.bin", 65_536, 12),
        make_sibling("scales/l0.f32", 7168, 13),
        make_sibling("scales/l1.f32", 7168, 14),
        make_sibling("tokenizer/tokenizer.json", 4096, 15),
        make_sibling("tokenizer/vocab.json", 4_200_000, 16),
        make_sibling("tokenizer/merges.txt", 1_800_000, 17),
        make_sibling("mtp/head0.gguf", 1_500_000_000, 18),
        make_sibling("mmproj-f16.gguf", 850_000_000, 19),
    ];
    let spec = HfRepoSpec::new("org/strata-pack-repo");
    let (fmt, filtered) =
        filter_browser_repo_siblings(&spec, &strata_siblings).expect("filter Strata siblings");
    assert_eq!(fmt, OpfsCheckpointFormat::StrataPack);
    let names: Vec<&str> = filtered.iter().map(|s| s.rfilename.as_str()).collect();
    for expected_keep in [
        "model.json",
        "model-skeleton.gguf",
        "experts.bin",
        "native_experts.txt",
        "index.txt",
        "labels.bin",
        "latent_dense_q4.bin",
        "ple-fp8.gguf",
        "scales/l0.f32",
        "scales/l1.f32",
        "tokenizer/tokenizer.json",
        "tokenizer/vocab.json",
        "tokenizer/merges.txt",
    ] {
        assert!(
            names.contains(&expected_keep),
            "Strata browser filter must retain '{expected_keep}', got: {names:?}"
        );
    }
    for expected_skip in [
        "dense.bin",
        "latent_dense_q8.bin",
        "mtp/head0.gguf",
        "mmproj-f16.gguf",
        "profile.bin",
        "README.md",
    ] {
        assert!(
            !names.contains(&expected_skip),
            "Strata browser filter must skip '{expected_skip}', got: {names:?}"
        );
    }

    // Also verify build_manifest_from_api_info matches exact filtered count & 64-bit byte sum!
    let api_info = HfModelApiInfo {
        id: "org/strata-pack-repo".to_owned(),
        sha: Some("abcdef1234567890".to_owned()),
        siblings: strata_siblings.clone(),
    };
    let manifest = HfHubBrowserClient::build_manifest_from_api_info(
        &spec,
        &api_info,
        &std::collections::HashMap::new(),
    )
    .expect("build Strata ModelManifest");
    assert_eq!(manifest.artefacts.len(), names.len());
    assert!(
        manifest.total_bytes > FOUR_GIB,
        "64-bit Strata manifest total_bytes must exceed 4 GiB without overflow"
    );

    // 2. Strata repo WITHOUT latent_dense_q4.bin: falls back to retaining latent_dense_q8.bin!
    let q8_only_siblings: Vec<HfSiblingEntry> = strata_siblings
        .into_iter()
        .filter(|s| s.rfilename != "latent_dense_q4.bin")
        .collect();
    let (_, q8_filtered) = filter_browser_repo_siblings(&spec, &q8_only_siblings)
        .expect("filter q8-only Strata siblings");
    let q8_names: Vec<&str> = q8_filtered.iter().map(|s| s.rfilename.as_str()).collect();
    assert!(q8_names.contains(&"latent_dense_q8.bin"));
    assert!(!q8_names.contains(&"dense.bin"));
    assert!(!q8_names.contains(&"mtp/head0.gguf"));

    // 3. Multi-quant GGUF repo: selects ONE preferred quant (Q4_K_M) and skips other quants + mmproj!
    let gguf_siblings = vec![
        make_sibling("README.md", 1024, 21),
        make_sibling("generation_config.json", 128, 22),
        make_sibling("model-Q2_K.gguf", 300_000_000, 23),
        make_sibling("model-Q4_K_M.gguf", 500_000_000, 24),
        make_sibling("model-Q8_0.gguf", 900_000_000, 25),
        make_sibling("mmproj-model-f16.gguf", 600_000_000, 26),
    ];
    let gguf_spec = HfRepoSpec::new("org/multi-quant-gguf");
    let (gguf_fmt, gguf_selected) =
        filter_browser_repo_siblings(&gguf_spec, &gguf_siblings).expect("filter multi-quant GGUF");
    assert_eq!(gguf_fmt, OpfsCheckpointFormat::Gguf);
    let gguf_names: Vec<&str> = gguf_selected.iter().map(|s| s.rfilename.as_str()).collect();
    assert_eq!(
        gguf_names,
        vec!["generation_config.json", "model-Q4_K_M.gguf"]
    );

    // Explicit `:Q8_0` suffix selects Q8_0 instead!
    let explicit_q8_spec = HfRepoSpec::new("org/multi-quant-gguf:Q8_0");
    assert_eq!(explicit_q8_spec.upstream_repo_id(), "org/multi-quant-gguf");
    assert_eq!(explicit_q8_spec.effective_quant(), Some("Q8_0"));
    let (_, q8_gguf_selected) = filter_browser_repo_siblings(&explicit_q8_spec, &gguf_siblings)
        .expect("filter explicit Q8_0 GGUF");
    let q8_gguf_names: Vec<&str> = q8_gguf_selected
        .iter()
        .map(|s| s.rfilename.as_str())
        .collect();
    assert_eq!(
        q8_gguf_names,
        vec!["generation_config.json", "model-Q8_0.gguf"]
    );
}

fn create_safetensors_shard_bytes(tensor_name: &str, payload: &[u8]) -> Vec<u8> {
    let hdr = format!(
        r#"{{"__metadata__":{{"format":"pt"}},"{tensor_name}":{{"dtype":"U8","shape":[{}],"data_offsets":[0,{}]}}}}"#,
        payload.len(),
        payload.len()
    );
    let hdr_len = u64::try_from(hdr.len()).expect("header len u64");
    let mut out = Vec::with_capacity(8 + hdr.len() + payload.len());
    out.extend_from_slice(&hdr_len.to_le_bytes());
    out.extend_from_slice(hdr.as_bytes());
    out.extend_from_slice(payload);
    out
}

fn sample_turn_request(prompt: &str) -> GenerateRequest {
    GenerateRequest {
        messages: vec![Message {
            id: MessageId::new("l191b-msg-1"),
            role: Role::User,
            content: vec![ContentPart::Text(prompt.to_owned())],
            meta: MessageMeta::default(),
        }],
        temperature: 0.0,
        top_p: 1.0,
        repetition_penalty: None,
        top_k: Some(1),
        min_p: None,
        enable_thinking: None,
        reasoning_budget: None,
        max_tokens: Some(TokenCount::new(4)),
        session_id: None,
        priority: RunPriority::Interactive,
        mode: SessionExecutionMode::Standard,
        partial_token_ids: None,
        seed: Some(42),
        tools: Vec::new(),
        tool_choice: None,
        grammar_schema: None,
    }
}

// ============================================================================
// Host unit & integration tests (`#[cfg(not(target_arch = "wasm32"))]`)
// ============================================================================
#[cfg(not(target_arch = "wasm32"))]
mod host_tests {
    use flm_model::strata::{
        StrataExpertFormat, SyntheticStrataOptions, write_synthetic_strata_pack,
    };
    use flm_safetensors::ByteSource;
    use flm_web::{
        backend::{OpfsStrataLatentDenseKind, open_strata_pack_from_opfs_with_multiplexer},
        opfs_handle::{clear_mock_files, lock_mock_test, open_opfs_file, register_mock_file},
    };
    use gpu_compute::wgpu::{WgpuDevice, WgpuDeviceOptions};

    use super::*;

    fn register_verified_repo_in_mock_opfs(repo_id: &str, files: Vec<(String, Vec<u8>)>) {
        let spec = HfRepoSpec::new(repo_id);
        let mut verified = VerifiedManifest::new();
        for (rel_path, bytes) in files {
            let size = u64::try_from(bytes.len()).expect("len u64");
            let sha = compute_sha256_hex(&bytes);
            let opfs_key = spec.opfs_file_key(&rel_path);
            register_mock_file(&opfs_key, bytes);
            verified.add_verified(ModelArtefact::new(opfs_key, size, sha));
        }
        let manifest_bytes = verified
            .to_json_string()
            .expect("serialize verified manifest")
            .into_bytes();
        register_mock_file(&spec.opfs_verified_manifest_key(), manifest_bytes);
    }

    #[test]
    fn test_l191b_structural_checkpoint_format_detection() {
        verify_checkpoint_format_detection_invariants();
    }

    #[test]
    fn test_l191b_browser_download_filtering_for_strata_and_gguf() {
        verify_strata_and_gguf_browser_download_filtering();
    }

    #[tokio::test]
    async fn test_l191b_gguf_single_and_split_load_into_web_local_backend_without_config_json() {
        let _guard = lock_mock_test();
        clear_mock_files();

        let wgpu_dev = Arc::new(
            WgpuDevice::new_with_options(WgpuDeviceOptions {
                force_downlevel_limits: false,
                force_disable_subgroups: true,
                ..WgpuDeviceOptions::default()
            })
            .expect("WgpuDevice::new_with_options"),
        );

        for (repo_id, split_into_two) in [
            ("synth-org/tiny-llama-single-gguf", false),
            ("synth-org/tiny-llama-split-gguf", true),
        ] {
            let shards = build_synthetic_llama_gguf_shards(split_into_two);
            let expected_shard_count = shards.len();
            register_verified_repo_in_mock_opfs(repo_id, shards);

            let mux = Arc::new(OpfsHandleMultiplexer::new());
            let verified_dir = VerifiedOpfsModelDir::verify_in_opfs_with_multiplexer(repo_id, &mux)
                .await
                .expect("verify GGUF dir in OPFS without config.json");
            assert_eq!(
                verified_dir
                    .checkpoint_format()
                    .expect("detect GGUF format"),
                OpfsCheckpointFormat::Gguf
            );
            assert!(!verified_dir.has_file("config.json"));
            assert!(!verified_dir.has_file("tokenizer.json"));
            assert_eq!(verified_dir.gguf_shard_paths().len(), expected_shard_count);

            let backend = WebLocalBackend::from_verified_opfs_dir_with_multiplexer(
                &verified_dir,
                Arc::clone(&wgpu_dev),
                &mux,
            )
            .await
            .expect("load GGUF WebLocalBackend from OpfsByteSource without config.json");
            assert!(backend.is_loaded());

            let req = sample_turn_request("Hello WebGPU GGUF");
            let mut gen_handle = backend
                .generate(req)
                .await
                .expect("InferenceBackend::generate on OPFS GGUF model");
            let mut content = String::new();
            let mut saw_finish = false;
            while let Some(ev) = gen_handle.next_event().await {
                match ev {
                    TokenEvent::Content(chunk) | TokenEvent::Reasoning(chunk) => {
                        content.push_str(&chunk);
                    }
                    TokenEvent::Finish => {
                        saw_finish = true;
                        break;
                    }
                    other => panic!("unexpected generation event: {other:?}"),
                }
            }
            assert!(saw_finish, "GGUF generation stream must emit Finish");
            assert!(
                !content.trim().is_empty(),
                "GGUF WebGPU generation must produce non-empty text, got {content:?}"
            );
        }
    }

    #[tokio::test]
    async fn test_l191b_strata_pack_handles_and_download_to_opfs_zero_weight_vec_alloc() {
        let _guard = lock_mock_test();
        clear_mock_files();

        let tmp = tempfile::tempdir().expect("create tempdir for synthetic Strata pack");
        write_synthetic_strata_pack(
            tmp.path(),
            SyntheticStrataOptions {
                expert_format: StrataExpertFormat::Q3kIq4Nl,
                seed: 2026_1126,
                nvfp4_ple: false,
            },
        )
        .expect("write miniature Q3_K Strata pack");

        // Collect all generated pack files + simulate optional bloat files (`mtp/head0.gguf`, `mmproj-f16.gguf`)
        // to prove `HfHubBrowserClient::download_repo_to_opfs` filters to `MobileLowRam` end-to-end!
        let mut all_repo_files: Vec<(String, Vec<u8>)> = Vec::new();
        for entry in std::fs::read_dir(tmp.path()).expect("read Strata dir") {
            let entry = entry.expect("dir entry");
            let p = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            if p.is_file() {
                all_repo_files.push((name, std::fs::read(&p).expect("read top file")));
            } else if p.is_dir() {
                for sub in std::fs::read_dir(&p).expect("read subdir") {
                    let sub = sub.expect("sub entry");
                    let sp = sub.path();
                    if sp.is_file() {
                        let sub_name = format!("{name}/{}", sub.file_name().to_string_lossy());
                        all_repo_files.push((sub_name, std::fs::read(&sp).expect("read subfile")));
                    }
                }
            }
        }
        all_repo_files.push(("mtp/draft_layer0.gguf".to_owned(), vec![0xAA; 1024]));
        all_repo_files.push(("mmproj-vision-f16.gguf".to_owned(), vec![0xBB; 1024]));

        let repo_id = "synth-org/mini-strata-q3k";
        let mux = Arc::new(OpfsHandleMultiplexer::with_handle_budget(4));
        let client = HfHubBrowserClient::with_multiplexer(Arc::clone(&mux));

        let mut siblings_json = Vec::with_capacity(all_repo_files.len());
        for (rel_path, bytes) in &all_repo_files {
            let sha = compute_sha256_hex(bytes);
            let sz = bytes.len();
            siblings_json.push(format!(
                r#"{{"rfilename":"{rel_path}","size":{sz},"lfs":{{"oid":"{sha}","size":{sz}}}}}"#
            ));
            client
                .register_mock_file_bytes(rel_path.clone(), bytes.clone())
                .expect("register mock file bytes");
        }
        let api_json = format!(
            r#"{{"id":"{repo_id}","sha":"deadbeef1234","siblings":[{}]}}"#,
            siblings_json.join(",")
        );
        client
            .register_mock_api_json(repo_id, api_json)
            .expect("register mock API JSON");

        let spec = HfRepoSpec::new(repo_id);
        let verified_manifest = client
            .download_repo_to_opfs(&spec, |_prog| {})
            .await
            .expect("download_repo_to_opfs for Strata pack");

        let verified_dir = VerifiedOpfsModelDir::verify_in_opfs_with_multiplexer(repo_id, &mux)
            .await
            .expect("verify downloaded Strata pack in OPFS");
        assert_eq!(
            verified_dir.checkpoint_format().expect("detect StrataPack"),
            OpfsCheckpointFormat::StrataPack
        );

        let rel_files = verified_dir.relative_file_paths();
        assert!(rel_files.iter().any(|p| p == "model-skeleton.gguf"));
        assert!(rel_files.iter().any(|p| p == "experts.bin"));
        assert!(rel_files.iter().any(|p| p == "latent_dense_q4.bin"));
        assert!(rel_files.iter().any(|p| p == "scales/l0.f32"));
        assert!(rel_files.iter().any(|p| p == "tokenizer/vocab.json"));
        assert!(
            !rel_files.iter().any(|p| p == "dense.bin"),
            "dense.bin must be skipped in browser MobileLowRam OPFS download"
        );
        assert!(
            !rel_files.iter().any(|p| p == "latent_dense_q8.bin"),
            "latent_dense_q8.bin must be skipped when q4 exists"
        );
        assert!(
            !rel_files.iter().any(|p| p.starts_with("mtp/")),
            "mtp/* must be skipped"
        );
        assert!(
            !rel_files.iter().any(|p| p.starts_with("mmproj")),
            "mmproj* must be skipped"
        );
        assert_eq!(verified_manifest.files.len(), rel_files.len());

        // Open OpfsStrataPackHandles and verify all binary weight handles are non-mapped OpfsByteSources!
        let handles = open_strata_pack_from_opfs_with_multiplexer(&verified_dir, &mux)
            .await
            .expect("open_strata_pack_from_opfs_with_multiplexer");
        assert_eq!(handles.geometry.n_layers, 4);
        assert_eq!(handles.latent_dense_kind, OpfsStrataLatentDenseKind::Q4_0);
        assert!(handles.latent_dense_kind.is_q4());
        assert_eq!(handles.scale_files.len(), 4);
        assert!(handles.tokenizer_files.contains_key("tokenizer/vocab.json"));
        assert!(handles.ple_gguf.is_some());
        assert!(handles.labels_bin.is_some());

        // Every binary weight handle MUST report as_slice() == None (backed by OpfsByteSource, never Vec<u8>)!
        assert!(handles.skeleton_gguf.as_slice().is_none());
        assert!(handles.experts_bin.as_slice().is_none());
        assert!(handles.latent_dense.as_slice().is_none());
        assert!(
            handles
                .ple_gguf
                .as_ref()
                .expect("ple_gguf present")
                .as_slice()
                .is_none()
        );

        let mut magic = [0u8; 4];
        handles
            .skeleton_gguf
            .read_exact_at_u64(0, &mut magic)
            .expect("random-access read on skeleton_gguf OpfsByteSource");
        assert_eq!(&magic, b"GGUF");
        drop(handles);

        // End-to-end L191.C: Mount the verified OPFS StrataPack into WebLocalBackend over WgpuDevice
        // and execute real token generation without materializing multi-file weight Vec<u8>s!
        let wgpu_dev = Arc::new(
            WgpuDevice::new_with_options(WgpuDeviceOptions {
                force_downlevel_limits: false,
                force_disable_subgroups: true,
                ..WgpuDeviceOptions::default()
            })
            .expect("WgpuDevice for StrataPack"),
        );
        let strata_web_backend =
            WebLocalBackend::from_verified_opfs_dir_with_multiplexer(&verified_dir, wgpu_dev, &mux)
                .await
                .expect(
                    "mount StrataPack into WebLocalBackend via StrataEngine::from_byte_sources",
                );
        assert!(strata_web_backend.is_loaded());
        assert_eq!(strata_web_backend.cached_sessions_count(), 1);

        let strata_req = sample_turn_request("Hi");
        let mut gen_handle = strata_web_backend
            .generate(strata_req)
            .await
            .expect("InferenceBackend::generate on OPFS StrataPack");
        let mut strata_text = String::new();
        let mut saw_finish = false;
        while let Some(ev) = gen_handle.next_event().await {
            match ev {
                TokenEvent::Content(chunk) | TokenEvent::Reasoning(chunk) => {
                    strata_text.push_str(&chunk);
                }
                TokenEvent::Finish => {
                    saw_finish = true;
                    break;
                }
                other => panic!("unexpected StrataPack generation event: {other:?}"),
            }
        }
        assert!(saw_finish, "OPFS StrataPack stream must emit Finish");
        assert!(
            !strata_text.is_empty(),
            "OPFS StrataPack WebGPU generation must emit non-empty tokens"
        );
    }

    #[tokio::test]
    async fn test_l191b_virtual_offset_above_4gib_opfs_byte_source() {
        let _guard = lock_mock_test();
        clear_mock_files();

        let s0_bytes = create_safetensors_shard_bytes("low_shard_tensor", &[10, 20, 30, 40]);
        let s1_bytes =
            create_safetensors_shard_bytes("high_5gib_tensor", &[91, 92, 93, 94, 95, 96]);

        register_mock_file("sparse_low_0.safetensors", s0_bytes);
        register_mock_file("sparse_high_5gib.safetensors", s1_bytes.clone());

        let h0 = open_opfs_file("sparse_low_0.safetensors", false)
            .await
            .expect("open low mock OPFS shard");
        let h1 = open_opfs_file("sparse_high_5gib.safetensors", false)
            .await
            .expect("open 5 GiB mock OPFS shard");

        // Place shard 0 spanning 5 GiB (`> u32::MAX as u64`) so shard 1 starts above 5 GiB!
        let s0 = OpfsSource::new_with_virtual_len("sparse_low_0.safetensors", h0, FIVE_GIB);
        let s1 = OpfsSource::new("sparse_high_5gib.safetensors", h1).expect("OpfsSource s1");

        let sharded_opfs = OpfsSource::from_virtual_shards(
            "virtual_5gib.bin",
            vec![(0, s0.clone()), (FIVE_GIB, s1.clone())],
        )
        .expect("OpfsSource::from_virtual_shards > 4 GiB");
        assert!(sharded_opfs.total_bytes() > FOUR_GIB);
        assert_eq!(
            sharded_opfs.total_bytes(),
            FIVE_GIB + u64::try_from(s1_bytes.len()).expect("len u64")
        );

        let mut probe_hdr = [0u8; 8];
        sharded_opfs
            .read_exact_at_u64(FIVE_GIB, &mut probe_hdr)
            .expect("64-bit read at 5 GiB virtual offset");
        assert_eq!(&probe_hdr, &s1_bytes[..8]);

        let st = SafeTensors::from_sharded_sources(vec![s0, s1], std::collections::BTreeMap::new())
            .expect("sharded SafeTensors across 5 GiB boundary");
        let range = st
            .tensor_file_range_u64("high_5gib_tensor")
            .expect("tensor range above 5 GiB");
        assert!(
            range.start > FIVE_GIB,
            "tensor start offset {} must exceed 5 GiB ({FIVE_GIB})",
            range.start
        );
        let mut out = [0u8; 6];
        st.read_tensor_exact("high_5gib_tensor", &mut out)
            .expect("read tensor above 5 GiB");
        assert_eq!(out, [91, 92, 93, 94, 95, 96]);
    }
}

// ============================================================================
// Real-browser `wasm32` WebGPU + OPFS tests (`#[cfg(target_arch = "wasm32")]`)
// ============================================================================
#[cfg(target_arch = "wasm32")]
mod wasm_tests {
    use flm_web::opfs_handle::{open_opfs_file, remove_opfs_file};
    use futures::future::LocalBoxFuture;
    use wasm_bindgen_test::*;

    use super::*;

    wasm_bindgen_test_configure!(run_in_dedicated_worker);

    #[wasm_bindgen_test]
    fn wasm_test_l191b_format_detection_and_strata_filtering() {
        verify_checkpoint_format_detection_invariants();
        verify_strata_and_gguf_browser_download_filtering();
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_l191b_gguf_opfs_to_webgpu_without_config_json() -> LocalBoxFuture<'static, ()> {
        Box::pin(async move {
            let repo_id = "wasm-l191b/tiny-llama-gguf";
            let spec = HfRepoSpec::new(repo_id);
            let mux = Arc::new(OpfsHandleMultiplexer::new());
            let shards = build_synthetic_llama_gguf_shards(true);
            let mut verified = VerifiedManifest::new();
            let mut written_keys = Vec::new();

            for (rel_path, bytes) in shards {
                let opfs_key = spec.opfs_file_key(&rel_path);
                let sha = compute_sha256_hex(&bytes);
                let sz = u64::try_from(bytes.len()).expect("len u64");
                mux.write_all_bytes_ephemeral(&opfs_key, &bytes)
                    .await
                    .expect("write GGUF shard to real browser OPFS");
                verified.add_verified(ModelArtefact::new(opfs_key.clone(), sz, sha));
                written_keys.push(opfs_key);
            }
            let manifest_key = spec.opfs_verified_manifest_key();
            let manifest_bytes = verified
                .to_json_string()
                .expect("serialize manifest")
                .into_bytes();
            mux.write_all_bytes_ephemeral(&manifest_key, &manifest_bytes)
                .await
                .expect("write .flm_verified.json to real browser OPFS");
            written_keys.push(manifest_key);

            let verified_dir = VerifiedOpfsModelDir::verify_in_opfs_with_multiplexer(repo_id, &mux)
                .await
                .expect("verify split GGUF repo in real browser OPFS");
            assert_eq!(
                verified_dir.checkpoint_format().expect("detect GGUF"),
                OpfsCheckpointFormat::Gguf
            );

            let probe_backend = WebLocalBackend::new();
            let device = probe_backend
                .get_or_init_device()
                .await
                .expect("acquire real browser WebGPU device");

            let backend = WebLocalBackend::from_verified_opfs_dir_with_multiplexer(
                &verified_dir,
                device,
                &mux,
            )
            .await
            .expect("mount split GGUF model onto browser WebGPU without config.json");
            assert!(backend.is_loaded());

            let req = sample_turn_request("Hello browser WebGPU GGUF");
            let mut handle = backend
                .generate(req)
                .await
                .expect("run WebGPU generation on OPFS GGUF model");
            let mut generated_text = String::new();
            while let Some(ev) = handle.next_event().await {
                match ev {
                    TokenEvent::Content(t) | TokenEvent::Reasoning(t) => {
                        generated_text.push_str(&t);
                    }
                    TokenEvent::Finish => break,
                    other => panic!("unexpected event: {other:?}"),
                }
            }
            assert!(
                !generated_text.trim().is_empty(),
                "Browser WebGPU GGUF inference must emit non-empty text"
            );

            for key in written_keys {
                remove_opfs_file(&key)
                    .await
                    .expect("cleanup OPFS GGUF file");
            }
        })
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_l191b_above_4gib_5gib_virtual_offset_on_wasm32() -> LocalBoxFuture<'static, ()> {
        Box::pin(async move {
            let pages_before = core::arch::wasm32::memory_size(0);
            let s0_bytes = create_safetensors_shard_bytes("wasm_low", &[1, 3, 5, 7]);
            let s1_bytes = create_safetensors_shard_bytes("wasm_5gib_tensor", &[11, 22, 33, 44]);

            let k0 = "l191b_wasm_sparse_0.safetensors";
            let k1 = "l191b_wasm_sparse_5gib.safetensors";

            let h0 = open_opfs_file(k0, true).await.expect("open k0");
            h0.truncate(0).expect("truncate k0");
            h0.write_all_at(0, &s0_bytes).expect("write k0");
            h0.flush().expect("flush k0");

            let h1 = open_opfs_file(k1, true).await.expect("open k1");
            h1.truncate(0).expect("truncate k1");
            h1.write_all_at(0, &s1_bytes).expect("write k1");
            h1.flush().expect("flush k1");

            let s0 = OpfsSource::new_with_virtual_len(k0, h0, FIVE_GIB);
            let s1 = OpfsSource::new(k1, h1).expect("OpfsSource k1");

            let st =
                SafeTensors::from_sharded_sources(vec![s0, s1], std::collections::BTreeMap::new())
                    .expect("build 5 GiB sharded SafeTensors on wasm32");
            let range = st
                .tensor_file_range_u64("wasm_5gib_tensor")
                .expect("tensor range > 5 GiB");
            assert!(
                range.start > u64::from(u32::MAX),
                "virtual_offset {} must exceed u32::MAX on 32-bit wasm32",
                range.start
            );
            assert!(range.start > FIVE_GIB);

            let mut out = [0u8; 4];
            st.read_tensor_exact("wasm_5gib_tensor", &mut out)
                .expect("read tensor at > 5 GiB virtual offset on wasm32");
            assert_eq!(out, [11, 22, 33, 44]);

            let pages_after = core::arch::wasm32::memory_size(0);
            let growth_bytes = pages_after.saturating_sub(pages_before) * 65_536;
            assert!(
                growth_bytes < 8 * 1024 * 1024,
                "5 GiB virtual-offset OPFS read must grow wasm32 linear memory by < 8 MiB (got {growth_bytes} B)"
            );
            drop(st);

            remove_opfs_file(k0).await.expect("cleanup k0");
            remove_opfs_file(k1).await.expect("cleanup k1");
        })
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_l191c_strata_pack_opfs_to_webgpu_token_generation() -> LocalBoxFuture<'static, ()>
    {
        Box::pin(async move {
            let pages_before = core::arch::wasm32::memory_size(0);
            let repo_id = "wasm-l191c/mini-strata-q3k";
            let spec = HfRepoSpec::new(repo_id);
            let mux = Arc::new(OpfsHandleMultiplexer::with_handle_budget(4));
            let pack_files = flm_model::strata::build_synthetic_strata_pack_files(
                flm_model::strata::SyntheticStrataOptions {
                    expert_format: flm_model::strata::StrataExpertFormat::Q3kIq4Nl,
                    seed: 0x191C_BEEF,
                    nvfp4_ple: false,
                },
            )
            .expect("build synthetic Strata pack files in wasm32");

            let mut verified = VerifiedManifest::new();
            let mut written_keys = Vec::new();
            for (rel_path, bytes) in pack_files {
                if rel_path == "dense.bin" || rel_path == "latent_dense_q8.bin" {
                    continue;
                }
                let opfs_key = spec.opfs_file_key(&rel_path);
                let sha = compute_sha256_hex(&bytes);
                let sz = u64::try_from(bytes.len()).expect("len u64");
                mux.write_all_bytes_ephemeral(&opfs_key, &bytes)
                    .await
                    .expect("write Strata file to real browser OPFS");
                verified.add_verified(ModelArtefact::new(opfs_key.clone(), sz, sha));
                written_keys.push(opfs_key);
            }
            let manifest_key = spec.opfs_verified_manifest_key();
            let manifest_bytes = verified.to_json_string().expect("json").into_bytes();
            mux.write_all_bytes_ephemeral(&manifest_key, &manifest_bytes)
                .await
                .expect("write Strata .flm_verified.json");
            written_keys.push(manifest_key);

            let verified_dir = VerifiedOpfsModelDir::verify_in_opfs_with_multiplexer(repo_id, &mux)
                .await
                .expect("verify StrataPack in real browser OPFS");
            assert_eq!(
                verified_dir.checkpoint_format().expect("detect StrataPack"),
                OpfsCheckpointFormat::StrataPack
            );

            let device = WebLocalBackend::new()
                .get_or_init_device()
                .await
                .expect("acquire real browser WebGPU device for StrataPack");
            let backend = WebLocalBackend::from_verified_opfs_dir_with_multiplexer(
                &verified_dir,
                device,
                &mux,
            )
            .await
            .expect("mount StrataPack onto browser WebGPU via OpfsByteSource");
            assert!(backend.is_loaded());
            assert_eq!(backend.gpu_dispatch_count(), 0);

            let mut handle = backend
                .generate(sample_turn_request("Hi"))
                .await
                .expect("run browser WebGPU + OPFS StrataPack generation");
            let mut generated_text = String::new();
            while let Some(ev) = handle.next_event().await {
                match ev {
                    TokenEvent::Content(t) | TokenEvent::Reasoning(t) => {
                        generated_text.push_str(&t);
                    }
                    TokenEvent::Finish => break,
                    other => panic!("unexpected StrataPack event: {other:?}"),
                }
            }
            assert!(!generated_text.is_empty(), "StrataPack must emit tokens");
            let gpu_dispatches = backend.gpu_dispatch_count();
            assert!(
                gpu_dispatches > 0,
                "StrataPack WebGPU generation must execute > 0 GPU dispatches (got {gpu_dispatches})"
            );

            let growth_bytes =
                core::arch::wasm32::memory_size(0).saturating_sub(pages_before) * 65_536;
            assert!(
                growth_bytes < 64 * 1024 * 1024,
                "StrataPack OPFS streaming must keep wasm32 growth < 64 MiB (got {growth_bytes} B)"
            );
            drop((handle, backend));
            let closed = mux.close_model_files(repo_id).expect("close OPFS handles");
            assert!(closed >= 3, "expected >= 3 closed handles (got {closed})");
            for key in written_keys {
                remove_opfs_file(&key).await.expect("cleanup OPFS file");
            }
        })
    }
}
