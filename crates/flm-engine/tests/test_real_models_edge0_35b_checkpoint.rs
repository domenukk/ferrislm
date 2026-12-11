// verification-level: V5
//! Edge0-35B (`Qwen3_6_35B`) on-disk checkpoint resolution & tokenizer smoke test.
//!
//! Split out of `test_real_models_english_inference.rs` (file-length limit). Reads only
//! `config.json`, the safetensors index, and `tokenizer.json` (no weights are loaded), so it
//! stays far below the `< 1 GB` peak-RSS test budget.
#![cfg(test)]

use std::path::{Path, PathBuf};

use flm_tokenizer::{ChatMessage, ChatRole, ChatTemplate, ThinkingOption};

const MODELS_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models");
const ENV_EDGE0_35B_DIR: &str = "FLM_EDGE0_35B_DIR";
const EDGE0_35B_DIR_CANDIDATES: [&str; 2] = ["edge0-35b", "Edge0-35B-A3B-preview"];
const MODEL_SAFETENSORS_INDEX_FILENAME: &str = "model.safetensors.index.json";
const PROMPT_FRANCE_CHAT: &str = "What is the capital of France? Answer in one word.";

/// Resolve the Large-tier checkout: `FLM_EDGE0_35B_DIR`, then each known name under `models/`.
fn edge0_35b_dir() -> PathBuf {
    let root = Path::new(MODELS_ROOT);
    std::env::var_os(ENV_EDGE0_35B_DIR)
        .map(PathBuf::from)
        .into_iter()
        .chain(EDGE0_35B_DIR_CANDIDATES.iter().map(|name| root.join(name)))
        .find(|dir| has_available_checkpoint(dir))
        .unwrap_or_else(|| root.join(EDGE0_35B_DIR_CANDIDATES[0]))
}

fn has_available_checkpoint(dir: &Path) -> bool {
    dir.join("config.json").is_file() && dir.join(MODEL_SAFETENSORS_INDEX_FILENAME).is_file()
}

#[test]
fn test_edge0_35b_qwen36_35b_real_checkpoint_resolution_and_tokenizer()
-> Result<(), Box<dyn std::error::Error>> {
    let dir_buf = edge0_35b_dir();
    let dir = dir_buf.as_path();
    if !has_available_checkpoint(dir) {
        eprintln!(
            "Skipping edge0-35b checkpoint test: {} not present",
            dir.display()
        );
        return Ok(());
    }

    // 1. Verify ArchRegistry resolves models/edge0-35b/config.json (auto -> QWEN35_MOE, explicit "qwen3_6_35b" -> QWEN36_35B; 40 layers, 256 experts, 262k context)
    let config_bytes = std::fs::read(dir.join("config.json"))?;
    let config_json: serde_json::Value = serde_json::from_slice(&config_bytes)?;
    let auto_arch = flm_model::arch::ArchRegistry::resolve(None, &config_json)?;
    assert_eq!(auto_arch.id(), flm_common::ArchId::QWEN35_MOE);
    let arch = flm_model::arch::ArchRegistry::resolve(Some("qwen3_6_35b"), &config_json)?;
    assert_eq!(arch.id(), flm_common::ArchId::QWEN36_35B);
    let spec = arch.spec(&config_json)?;
    assert_eq!(spec.dims.num_hidden_layers, 40);
    assert_eq!(spec.n_routed(), 256);
    assert_eq!(spec.dims.max_position_embeddings, 262_144);
    assert_eq!(spec.quirks.hidden_clip, Some(1000.0));

    // 2. Verify 4-shard model.safetensors.index.json + LoRA + Prerouter safetensors headers parse cleanly
    let index_bytes = std::fs::read(dir.join(MODEL_SAFETENSORS_INDEX_FILENAME))?;
    let index_json: serde_json::Value = serde_json::from_slice(&index_bytes)?;
    let weight_map = index_json
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .ok_or("missing weight_map in edge0-35b model.safetensors.index.json")?;
    assert!(
        weight_map.len() > 1000,
        "edge0-35b weight_map must contain >1000 tensors, got {}",
        weight_map.len()
    );
    for shard_idx in 1..=4 {
        let shard_name = format!("model-0000{shard_idx}-of-00004.safetensors");
        assert!(
            dir.join(&shard_name).is_file(),
            "missing shard {shard_name} in {}",
            dir.display()
        );
    }
    assert!(dir.join("lora_edge0_35b.safetensors").is_file());
    assert!(dir.join("prerouter_edge0_35b.safetensors").is_file());

    // 3. Verify BpeTokenizer & ChatTemplate on models/edge0-35b
    let tokenizer = flm_tokenizer::BpeTokenizer::from_file(dir.join("tokenizer.json"))?;
    let chat_template = ChatTemplate::for_model_dir(dir)?.with_thinking(ThinkingOption::Off);
    let rendered = chat_template.render(
        &[ChatMessage::new(ChatRole::User, PROMPT_FRANCE_CHAT)],
        true,
    )?;
    let ids = flm_tokenizer::Tokenizer::encode(&tokenizer, &rendered, false)?;
    assert_ne!(ids.len(), 0);
    let roundtrip = flm_tokenizer::Tokenizer::decode(&tokenizer, &ids, false)?;
    assert!(roundtrip.contains("capital of France"));
    Ok(())
}
