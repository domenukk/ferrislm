// verification-level: V5
//! Integration tests for dynamic Hugging Face `max_position_embeddings` loading
//! and geometric on-demand GPU KV cache growth past 4,096 tokens.
#![cfg(test)]

use std::path::Path;

use flm_model::{
    ModelConfig,
    arch::registry::ArchRegistry,
    model::ModelState,
    modules::{
        gqa::GqaKvCache,
        mla::{MlaKvCache, MlaKvEntry},
    },
};
use flm_ops::CpuDevice;

#[test]
fn test_production_models_preserve_true_max_position_embeddings()
-> Result<(), Box<dyn std::error::Error>> {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or("Failed to resolve workspace root")?;

    // 1. models/edge0-8b/config.json -> 131,072
    let edge0_8b_path = workspace_root.join("models/edge0-8b/config.json");
    if edge0_8b_path.exists() {
        let raw = std::fs::read_to_string(&edge0_8b_path)?;
        let json: serde_json::Value = serde_json::from_str(&raw)?;
        let adapter = ArchRegistry::resolve(None, &json)?;
        let spec = adapter.spec(&json)?;
        assert_eq!(spec.max_position_embeddings(), 131_072);
        let model_cfg = ModelConfig::from_spec(&spec);
        assert_eq!(model_cfg.max_position_embeddings, 131_072);
    }

    // 2. models/edge0-35b/config.json (nested under text_config) -> 262,144
    let edge0_35b_path = workspace_root.join("models/edge0-35b/config.json");
    if edge0_35b_path.exists() {
        let raw = std::fs::read_to_string(&edge0_35b_path)?;
        let json: serde_json::Value = serde_json::from_str(&raw)?;
        let adapter = ArchRegistry::resolve(None, &json)?;
        let spec = adapter.spec(&json)?;
        assert_eq!(spec.max_position_embeddings(), 262_144);
        let model_cfg = ModelConfig::from_spec(&spec);
        assert_eq!(model_cfg.max_position_embeddings, 262_144);
    }

    // 3. models/flm-tiny/config.json (synthetic test fixture) -> 512
    let flm_tiny_path = workspace_root.join("models/flm-tiny/config.json");
    if flm_tiny_path.exists() {
        let raw = std::fs::read_to_string(&flm_tiny_path)?;
        let json: serde_json::Value = serde_json::from_str(&raw)?;
        let adapter = ArchRegistry::resolve(None, &json)?;
        let spec = adapter.spec(&json)?;
        assert_eq!(spec.max_position_embeddings(), 512);
        let model_cfg = ModelConfig::from_spec(&spec);
        assert_eq!(model_cfg.max_position_embeddings, 512);
    }

    Ok(())
}

#[test]
fn test_missing_or_zero_max_position_embeddings_fails_loudly()
-> Result<(), Box<dyn std::error::Error>> {
    let missing_qwen = serde_json::json!({
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "vocab_size": 256
    });
    let adapter = ArchRegistry::resolve(None, &missing_qwen)?;
    let err = adapter
        .spec(&missing_qwen)
        .expect_err("missing max_position_embeddings must fail loudly");
    assert!(err.to_string().contains("max_position_embeddings"));

    let zero_llama = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "vocab_size": 256,
        "max_position_embeddings": 0
    });
    let llama_adapter = ArchRegistry::resolve(None, &zero_llama)?;
    let zero_err = llama_adapter
        .spec(&zero_llama)
        .expect_err("zero max_position_embeddings must fail loudly");
    assert!(zero_err.to_string().contains("max_position_embeddings"));

    Ok(())
}

#[test]
fn test_dynamic_kv_cache_growth_past_4096_preserves_state() -> Result<(), Box<dyn std::error::Error>>
{
    let ctx = CpuDevice::new();
    let max_ctx = 131_072;

    // 1. Test MlaKvCache geometric growth: 1024 -> 2048 -> 4096 -> 8192
    let mut mla = MlaKvCache::new();
    mla.ensure_device_capacity(&ctx, 1, 0, max_ctx)?;
    assert_eq!(mla.max_seq_len, 1024);

    // Populate first 2 entries and sync to device
    mla.entries.push(MlaKvEntry {
        latent: vec![1.25; 512],
        k_pe: vec![0.5; 64],
    });
    mla.entries.push(MlaKvEntry {
        latent: vec![2.5; 512],
        k_pe: vec![0.75; 64],
    });
    mla.sync_to_device()?;

    // Release host shadow to simulate GPU-resident execution
    mla.entries.clear();
    mla.entries.shrink_to_fit();

    // Grow past 1024 -> 2048 -> 4096 -> 8192 (exceeding the old 4096 hard clamp)
    mla.ensure_device_capacity(&ctx, 1025, 2, max_ctx)?;
    assert_eq!(mla.max_seq_len, 2048);
    mla.ensure_device_capacity(&ctx, 4097, 2, max_ctx)?;
    assert_eq!(mla.max_seq_len, 8192);

    // Sync back the 2 active entries from the grown 8192-token buffer and verify data integrity
    mla.sync_from_device(2)?;
    assert_eq!(mla.entries.len(), 2);
    assert!((mla.entries[0].latent[0] - 1.25).abs() < 1e-6);
    assert!((mla.entries[0].k_pe[0] - 0.5).abs() < 1e-6);
    assert!((mla.entries[1].latent[0] - 2.5).abs() < 1e-6);
    assert!((mla.entries[1].k_pe[0] - 0.75).abs() < 1e-6);

    // 2. Test GqaKvCache geometric growth and v_offset realignment past 4096
    let mut gqa = GqaKvCache::new(2, 4);
    gqa.ensure_device_capacity(&ctx, 1, 0, max_ctx)?;
    assert_eq!(gqa.max_seq_len, 1024);

    let k0 = vec![10.0f32; 8];
    let v0 = vec![20.0f32; 8];
    let k1 = vec![30.0f32; 8];
    let v1 = vec![40.0f32; 8];
    gqa.push(&k0, &v0);
    gqa.push(&k1, &v1);
    gqa.sync_to_device()?;

    // Clear host shadow to verify device-to-device realignment across v_offset shift
    gqa.k.clear();
    gqa.v.clear();

    // Grow past 4096 -> 8192
    gqa.ensure_device_capacity(&ctx, 4097, 2, max_ctx)?;
    assert_eq!(gqa.max_seq_len, 8192);

    gqa.sync_from_device(2)?;
    assert_eq!(gqa.len, 2);
    assert_eq!(&gqa.k[..8], k0.as_slice());
    assert_eq!(&gqa.v[..8], v0.as_slice());
    assert_eq!(&gqa.k[8..16], k1.as_slice());
    assert_eq!(&gqa.v[8..16], v1.as_slice());

    // 3. Small-context model (< 1024) clamps initial capacity to max_position_embeddings
    let tiny_cfg = flm_testkit::TinyQwenSpec::new(flm_testkit::QwenVariant::Qwen3);
    let tiny_json: serde_json::Value = serde_json::from_str(&tiny_cfg.config_json_string())?;
    let tiny_adapter = ArchRegistry::resolve(None, &tiny_json)?;
    let tiny_spec = tiny_adapter.spec(&tiny_json)?;
    assert_eq!(tiny_spec.max_position_embeddings(), 512);
    let mut tiny_state = ModelState::from_spec(&tiny_spec);
    tiny_state.ensure_device_capacity(&ctx, 1, 0, tiny_spec.max_position_embeddings())?;
    assert_eq!(tiny_state.device_kv_capacity(), Some(512));

    Ok(())
}

#[test]
fn test_huggingface_models_and_android_8b_fit() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Verify ModelConfig::from_file works directly on non-Bailing models/edge0-35b/config.json
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or("Failed to resolve workspace root")?;
    let edge0_35b_path = workspace_root.join("models/edge0-35b/config.json");
    if edge0_35b_path.exists() {
        let cfg = ModelConfig::from_file(&edge0_35b_path)?;
        assert_eq!(cfg.max_position_embeddings, 262_144);
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.num_hidden_layers, 40);
    }

    // 2. Verify real Hugging Face config.json files for popular small / 8B Android-friendly models
    //    (Qwen3-8B-4bit, Llama-3.1-8B-Instruct-4bit, Llama-3.2-3B-Instruct-4bit, Gemma-3-4B-IT-4bit)
    let hf_configs = [
        (
            "mlx-community/Qwen3-8B-4bit",
            serde_json::json!({
                "_name_or_path": "Qwen/Qwen3-8B",
                "architectures": ["Qwen3ForCausalLM"],
                "model_type": "qwen3",
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "num_hidden_layers": 36,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 151_936,
                "max_position_embeddings": 131_072,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1_000_000.0,
                "tie_word_embeddings": false,
                "use_sliding_window": false,
                "sliding_window": null,
                "max_window_layers": 36,
                "transformers_version": "4.51.0",
                "quantization_config": { "bits": 4, "group_size": 64 }
            }),
            131_072usize,
            36usize,
        ),
        (
            "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
            serde_json::json!({
                "_name_or_path": "meta-llama/Llama-3.1-8B-Instruct",
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 4096,
                "intermediate_size": 14336,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "vocab_size": 128_256,
                "max_position_embeddings": 131_072,
                "rms_norm_eps": 1e-5,
                "rope_theta": 500_000.0,
                "attention_bias": false,
                "mlp_bias": false,
                "pretraining_tp": 1,
                "transformers_version": "4.43.0",
                "quantization_config": { "bits": 4, "group_size": 64 }
            }),
            131_072usize,
            32usize,
        ),
        (
            "mlx-community/Llama-3.2-3B-Instruct-4bit",
            serde_json::json!({
                "_name_or_path": "meta-llama/Llama-3.2-3B-Instruct",
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 3072,
                "intermediate_size": 8192,
                "num_hidden_layers": 28,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 128_256,
                "max_position_embeddings": 131_072,
                "rms_norm_eps": 1e-5,
                "rope_theta": 500_000.0,
                "tie_word_embeddings": true,
                "attention_bias": false,
                "mlp_bias": false,
                "transformers_version": "4.45.0",
                "quantization_config": { "bits": 4, "group_size": 64 }
            }),
            131_072usize,
            28usize,
        ),
        (
            "mlx-community/gemma-3-4b-it-4bit",
            serde_json::json!({
                "_name_or_path": "google/gemma-3-4b-it",
                "architectures": ["Gemma3ForConditionalGeneration"],
                "model_type": "gemma3",
                "text_config": {
                    "hidden_size": 2560,
                    "intermediate_size": 10240,
                    "num_hidden_layers": 34,
                    "num_attention_heads": 8,
                    "num_key_value_heads": 4,
                    "head_dim": 256,
                    "vocab_size": 262_208,
                    "max_position_embeddings": 131_072,
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 1_000_000.0
                },
                "transformers_version": "4.50.0",
                "quantization_config": { "bits": 4, "group_size": 64 }
            }),
            131_072usize,
            34usize,
        ),
    ];

    let ctx = CpuDevice::new();
    for (repo_name, json_val, expected_ctx, expected_layers) in hf_configs {
        let json_str = serde_json::to_string(&json_val)?;
        let cfg = ModelConfig::from_json_str(&json_str)?;
        assert_eq!(
            cfg.max_position_embeddings, expected_ctx,
            "{repo_name} must preserve max_position_embeddings={expected_ctx}"
        );
        assert_eq!(
            cfg.num_hidden_layers, expected_layers,
            "{repo_name} must preserve num_hidden_layers={expected_layers}"
        );

        let spec = cfg.to_spec();
        assert_eq!(spec.max_position_embeddings(), expected_ctx);

        // Verify initial on-demand KV cache allocation for Android (1024 tokens instead of 131072 upfront)
        let mut state = ModelState::from_spec(&spec);
        state.ensure_device_capacity(&ctx, 1, 0, spec.max_position_embeddings())?;
        assert_eq!(
            state.device_kv_capacity(),
            Some(1024),
            "{repo_name} must allocate only 1024 initial KV tokens on demand so 8B models fit on Android"
        );
    }

    Ok(())
}

#[test]
fn test_hybrid_kv_growth_and_post_compaction_shrink() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CpuDevice::new();
    let max_ctx = 131_072;

    // 1. Geometric up to 8192 (1024 -> 2048 -> 4096 -> 8192), then linear +4096 steps (12288 -> 16384 -> 20480)
    assert_eq!(GqaKvCache::compute_kv_target_capacity(1, max_ctx), 1024);
    assert_eq!(GqaKvCache::compute_kv_target_capacity(1025, max_ctx), 2048);
    assert_eq!(GqaKvCache::compute_kv_target_capacity(2049, max_ctx), 4096);
    assert_eq!(GqaKvCache::compute_kv_target_capacity(4097, max_ctx), 8192);
    assert_eq!(GqaKvCache::compute_kv_target_capacity(8193, max_ctx), 12288);
    assert_eq!(
        GqaKvCache::compute_kv_target_capacity(12289, max_ctx),
        16384
    );
    assert_eq!(
        GqaKvCache::compute_kv_target_capacity(16385, max_ctx),
        20480
    );

    // 2. Grow GqaKvCache to 12,288 tokens, then compact down to 1,500 tokens and verify shrink_device_to_fit
    let mut gqa = GqaKvCache::new(2, 4);
    gqa.ensure_device_capacity(&ctx, 8193, 0, max_ctx)?;
    assert_eq!(gqa.max_seq_len, 12288);

    let k0 = vec![7.0f32; 8];
    let v0 = vec![14.0f32; 8];
    gqa.push(&k0, &v0);
    gqa.sync_to_device()?;
    gqa.k.clear();
    gqa.v.clear();

    let shrunk = gqa.shrink_device_to_fit(&ctx, 1, max_ctx)?;
    assert!(
        shrunk,
        "GqaKvCache must shrink from 12288 down to 1024 after compaction"
    );
    assert_eq!(gqa.max_seq_len, 1024);
    gqa.sync_from_device(1)?;
    assert_eq!(&gqa.k[..8], k0.as_slice());
    assert_eq!(&gqa.v[..8], v0.as_slice());

    // 3. Grow MlaKvCache to 12,288 tokens, then compact down to 1 token and verify shrink_device_to_fit
    let mut mla = MlaKvCache::new();
    mla.ensure_device_capacity(&ctx, 8193, 0, max_ctx)?;
    assert_eq!(mla.max_seq_len, 12288);
    mla.entries.push(MlaKvEntry {
        latent: vec![3.5; 512],
        k_pe: vec![1.25; 64],
    });
    mla.sync_to_device()?;
    mla.entries.clear();

    let mla_shrunk = mla.shrink_device_to_fit(&ctx, 1, max_ctx)?;
    assert!(
        mla_shrunk,
        "MlaKvCache must shrink from 12288 down to 1024 after compaction"
    );
    assert_eq!(mla.max_seq_len, 1024);
    mla.sync_from_device(1)?;
    assert!((mla.entries[0].latent[0] - 3.5).abs() < 1e-6);
    assert!((mla.entries[0].k_pe[0] - 1.25).abs() < 1e-6);

    Ok(())
}
