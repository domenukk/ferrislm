// verification-level: V5
//! Acceptance test for `L115.C.2`: Zero-copy `mmap` loading of a v3 `.gguf` (`Q4_K` + `Q8_0`
//! tensors + embedded BPE vocabulary) via [`GgufMappedStore`] and `Modelfile` parsing round-trip.
#![cfg(test)]

use flm_safetensors::{
    GGUF_DEFAULT_ALIGNMENT, GgufMappedStore, GgufMetadataValue, GgufTensorType, ModelfileSpec,
    build_gguf_v3_bytes,
};

#[test]
fn test_gguf_v3_zero_copy_mmap_and_modelfile_round_trip() {
    let q4k_tensor_bytes: Vec<u8> = (0u8..144u8)
        .map(|b| b.wrapping_mul(3).wrapping_add(7))
        .collect();
    let q8_0_tensor_bytes: Vec<u8> = (0u8..68u8)
        .map(|b| b.wrapping_mul(5).wrapping_add(11))
        .collect();
    let vocab = vec!["<bos>".to_owned(), "hello".to_owned(), "world".to_owned()];

    let metadata = [
        (
            "general.architecture",
            GgufMetadataValue::String("qwen3_5_moe_text".to_owned()),
        ),
        ("rope.freq_base", GgufMetadataValue::F32(1_000_000.0)),
        (
            "tokenizer.ggml.tokens",
            GgufMetadataValue::StringArray(vocab.clone()),
        ),
        (
            "tokenizer.chat_template",
            GgufMetadataValue::String("{{ messages }}".to_owned()),
        ),
    ];
    let tensors = [
        (
            "blk.0.attn_q.weight",
            &[256u64, 1u64][..],
            GgufTensorType::Q4K,
            q4k_tensor_bytes.as_slice(),
        ),
        (
            "blk.0.attn_k.weight",
            &[64u64, 1u64][..],
            GgufTensorType::Q8_0,
            q8_0_tensor_bytes.as_slice(),
        ),
    ];

    let gguf_bytes = build_gguf_v3_bytes(&metadata, &tensors, GGUF_DEFAULT_ALIGNMENT).unwrap();
    let temp_dir = tempfile::tempdir().unwrap();
    let gguf_path = temp_dir.path().join("synthetic_v3.gguf");
    std::fs::write(&gguf_path, &gguf_bytes).unwrap();

    let store = GgufMappedStore::open_mmap(&gguf_path).unwrap();
    assert_eq!(store.version(), 3);
    assert_eq!(store.architecture(), Some("qwen3_5_moe_text"));
    assert_eq!(store.vocabulary_tokens(), Some(vocab.as_slice()));

    let q_slice = store.tensor_bytes("blk.0.attn_q.weight").unwrap();
    let k_slice = store.tensor_bytes("blk.0.attn_k.weight").unwrap();
    assert_eq!(q_slice, q4k_tensor_bytes.as_slice());
    assert_eq!(k_slice, q8_0_tensor_bytes.as_slice());
    assert_eq!(
        store.tensors()["blk.0.attn_q.weight"].abs_offset % GGUF_DEFAULT_ALIGNMENT,
        0
    );
    assert_eq!(
        store.tensors()["blk.0.attn_k.weight"].abs_offset % GGUF_DEFAULT_ALIGNMENT,
        0
    );

    // Verify Modelfile parsing and round-trip
    let modelfile_text = r#"
# Custom ferrislm Modelfile
FROM ./synthetic_v3.gguf
SYSTEM "You are an edge AI systems assistant."
PARAMETER temperature 0.2
PARAMETER top_k 40
PARAMETER top_p 0.95
PARAMETER num_ctx 8192
ADAPTER ./lora_adapter.safetensors
TEMPLATE "<|im_start|>system\n{{ .System }}<|im_end|>"
QUANTIZE q4_k
"#;
    let parsed = ModelfileSpec::parse(modelfile_text).unwrap();
    assert_eq!(parsed.from, "./synthetic_v3.gguf");
    assert_eq!(
        parsed.system.as_deref(),
        Some("You are an edge AI systems assistant.")
    );
    assert_eq!(
        parsed.adapter.as_deref(),
        Some("./lora_adapter.safetensors")
    );
    assert_eq!(parsed.quantize.as_deref(), Some("q4_k"));
    assert_eq!(
        parsed.parameters.get("temperature").map(String::as_str),
        Some("0.2")
    );
    assert_eq!(
        parsed.parameters.get("num_ctx").map(String::as_str),
        Some("8192")
    );

    let rendered = parsed.to_modelfile_string();
    let reparsed = ModelfileSpec::parse(&rendered).unwrap();
    assert_eq!(reparsed, parsed);
}
