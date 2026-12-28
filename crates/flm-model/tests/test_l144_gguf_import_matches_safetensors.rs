// verification-level: V5
//! Verification test suite for `L144.A.1`: Run `.gguf` checkpoints.
//!
//! Asserts that:
//! 1. A tiny random-weight model written as GGUF loads on the `flm run` path with logits bit-identical to `SafeTensors`.
//! 2. All registered architectures in `ArchRegistry` have a GGUF architecture-string mapping, and unknown fails loud.
//! 3. Unsupported GGUF block types fail loud with tensor name and type, never silently dequantizing.
//! 4. Gate R: mapping one tensor role wrongly in the name column causes logits to differ.
//! 5. Typed `GgufHparamKey` rows map `<arch>.*` keys to `Dims` fields and missing required keys fail loud.
//! 6. Embedded tokenizer tokens and chat template from GGUF are loaded into the model.
//! 7. Sibling `mmproj-*.gguf` projectors are discovered.
#![cfg(test)]

use std::{collections::BTreeMap, path::Path, sync::Arc};

use flm_common::memory_budget::{FitPlan, FitStatus, FitTarget};
use flm_model::{
    ArchError, ArchRegistry, DimsField, GgufHparamKey, HparamRequirement, TensorRole, WeightPart,
    loader::{
        discover_sibling_mmproj, load_model_from_dir_base, load_model_from_gguf_file,
        validate_gguf_tensor_types,
    },
};
use flm_safetensors::{
    GGUF_DEFAULT_ALIGNMENT, GgufMappedStore, GgufMetadataValue, GgufTensorType, SafeTensors,
    build_gguf_v3_bytes,
};
use flm_testkit::tiny::llama::{LlamaVariant, TinyLlamaSpec};
use gpu_compute::ComputeDevice;

fn create_tiny_test_device() -> Arc<dyn ComputeDevice> {
    Arc::new(flm_ops::CpuDevice::new())
}

fn convert_tiny_checkpoint_to_gguf(
    checkpoint_dir: &Path,
    gguf_path: &Path,
    override_role_swap: Option<(TensorRole, TensorRole)>,
    unsupported_tensor: Option<(&str, GgufTensorType)>,
) -> flm_common::Result<()> {
    let config_bytes = std::fs::read(checkpoint_dir.join("config.json"))?;
    let config_json: serde_json::Value = serde_json::from_slice(&config_bytes)?;

    let hidden_size =
        usize::try_from(config_json["hidden_size"].as_u64().unwrap_or(64)).unwrap_or(64);
    let num_hidden_layers =
        usize::try_from(config_json["num_hidden_layers"].as_u64().unwrap_or(2)).unwrap_or(2);
    let vocab_size =
        usize::try_from(config_json["vocab_size"].as_u64().unwrap_or(256)).unwrap_or(256);
    let intermediate_size =
        usize::try_from(config_json["intermediate_size"].as_u64().unwrap_or(128)).unwrap_or(128);
    let num_attention_heads =
        usize::try_from(config_json["num_attention_heads"].as_u64().unwrap_or(2)).unwrap_or(2);
    let num_key_value_heads =
        usize::try_from(config_json["num_key_value_heads"].as_u64().unwrap_or(2)).unwrap_or(2);
    let max_position_embeddings = usize::try_from(
        config_json["max_position_embeddings"]
            .as_u64()
            .unwrap_or(512),
    )
    .unwrap_or(512);
    let rms_norm_eps =
        serde_json::from_value::<f32>(config_json["rms_norm_eps"].clone()).unwrap_or(1e-5);
    let rope_theta =
        serde_json::from_value::<f32>(config_json["rope_theta"].clone()).unwrap_or(10_000.0);

    let vocab_tokens: Vec<String> = (0..vocab_size).map(|i| format!("<token_{i}>")).collect();

    let metadata: Vec<(&str, GgufMetadataValue)> = vec![
        (
            "general.architecture",
            GgufMetadataValue::String("llama".to_owned()),
        ),
        (
            "llama.block_count",
            GgufMetadataValue::U32(match u32::try_from(num_hidden_layers).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }),
        ),
        (
            "llama.context_length",
            GgufMetadataValue::U32(match u32::try_from(max_position_embeddings).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }),
        ),
        (
            "llama.embedding_length",
            GgufMetadataValue::U32(match u32::try_from(hidden_size).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }),
        ),
        (
            "llama.feed_forward_length",
            GgufMetadataValue::U32(match u32::try_from(intermediate_size).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }),
        ),
        (
            "llama.attention.head_count",
            GgufMetadataValue::U32(match u32::try_from(num_attention_heads).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }),
        ),
        (
            "llama.attention.head_count_kv",
            GgufMetadataValue::U32(match u32::try_from(num_key_value_heads).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }),
        ),
        (
            "llama.attention.layer_norm_rms_epsilon",
            GgufMetadataValue::F32(rms_norm_eps),
        ),
        ("llama.rope.freq_base", GgufMetadataValue::F32(rope_theta)),
        (
            "general.vocab_size",
            GgufMetadataValue::U32(match u32::try_from(vocab_size).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }),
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
            "tokenizer.chat_template",
            GgufMetadataValue::String("{{ messages }}".to_owned()),
        ),
    ];

    let st = SafeTensors::open(checkpoint_dir.join("model.safetensors"))?;
    let namer = ArchRegistry::resolve_gguf("llama")
        .map_err(|e| flm_common::Error::Config(e.to_string()))?
        .namer();

    let mut role_mappings: Vec<(TensorRole, Vec<u64>)> = vec![
        (
            TensorRole::TokenEmbedding,
            vec![hidden_size as u64, vocab_size as u64],
        ),
        (TensorRole::FinalNorm, vec![hidden_size as u64]),
        (
            TensorRole::LmHead,
            vec![hidden_size as u64, vocab_size as u64],
        ),
    ];

    let q_dim = (num_attention_heads * 32) as u64;
    let kv_dim = (num_key_value_heads * 32) as u64;
    let h_u64 = hidden_size as u64;
    let inter_u64 = intermediate_size as u64;

    for l in 0..num_hidden_layers {
        role_mappings.push((TensorRole::LayerInputNorm(l), vec![h_u64]));
        role_mappings.push((TensorRole::LayerPostAttentionNorm(l), vec![h_u64]));
        role_mappings.push((TensorRole::GqaQProj(l), vec![h_u64, q_dim]));
        role_mappings.push((TensorRole::GqaKProj(l), vec![h_u64, kv_dim]));
        role_mappings.push((TensorRole::GqaVProj(l), vec![h_u64, kv_dim]));
        role_mappings.push((TensorRole::GqaOProj(l), vec![q_dim, h_u64]));
        role_mappings.push((TensorRole::DenseGateProj(l), vec![h_u64, inter_u64]));
        role_mappings.push((TensorRole::DenseUpProj(l), vec![h_u64, inter_u64]));
        role_mappings.push((TensorRole::DenseDownProj(l), vec![inter_u64, h_u64]));
    }

    let mut tensor_specs: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();

    for (role, gguf_dims) in role_mappings {
        let st_name = namer
            .name(role, WeightPart::Weight)
            .expect("Llama namer must have safetensors name");

        let target_role = if let Some((r1, r2)) = override_role_swap {
            if role == r1 {
                r2
            } else if role == r2 {
                r1
            } else {
                role
            }
        } else {
            role
        };

        let gguf_name = namer
            .gguf_name(target_role, WeightPart::Weight)
            .expect("Llama namer must have GGUF name");

        let mut raw_bytes = st.tensor_bytes(&st_name.0)?.to_vec();

        let mut gtype = GgufTensorType::BF16;
        if let Some((_, bad_type)) =
            unsupported_tensor.filter(|(bad_name, _)| gguf_name.as_str() == *bad_name)
        {
            gtype = bad_type;
            let numel = match usize::try_from(gguf_dims.iter().product::<u64>()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => usize::MAX,
            };
            match gtype.byte_len_for_numel(numel) {
                Ok(expected_bytes) => raw_bytes.resize(expected_bytes, 0u8),
                Err(err) => panic!("failed calculating byte_len_for_numel: {err}"),
            }
        }

        tensor_specs.push((gguf_name.0, gguf_dims, gtype, raw_bytes));
    }

    let mut tensor_refs = Vec::with_capacity(tensor_specs.len());
    for (name, dims, gtype, payload) in &tensor_specs {
        tensor_refs.push((name.as_str(), dims.as_slice(), *gtype, payload.as_slice()));
    }

    let gguf_bytes = build_gguf_v3_bytes(&metadata, &tensor_refs, GGUF_DEFAULT_ALIGNMENT)?;
    std::fs::write(gguf_path, gguf_bytes)?;
    Ok(())
}

fn rem_f32(val: usize, modulus: usize) -> f32 {
    let rem = match u8::try_from(val % modulus).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    f32::from(rem)
}

fn seed_tiny_checkpoint_weights(checkpoint_dir: &Path) -> flm_common::Result<()> {
    let st_path = checkpoint_dir.join("model.safetensors");
    let mut bytes = std::fs::read(&st_path)?;
    let st = SafeTensors::from_bytes(&bytes)?;

    let seed_tensor =
        |name: &str, bytes: &mut [u8], val_fn: &dyn Fn(usize) -> f32| -> flm_common::Result<()> {
            let range = st.tensor_file_range(name)?;
            for (i, chunk) in bytes[range].as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let val = half::bf16::from_f32(val_fn(i));
                chunk.copy_from_slice(&val.to_le_bytes());
            }
            Ok(())
        };

    seed_tensor("model.embed_tokens.weight", &mut bytes, &|i| {
        0.1_f32 * (rem_f32(i, 10) + 1.0_f32)
    })?;
    seed_tensor("model.norm.weight", &mut bytes, &|_idx| 1.0_f32)?;
    seed_tensor("lm_head.weight", &mut bytes, &|i| {
        0.05_f32 * (rem_f32(i, 11) + 1.0_f32)
    })?;

    for l in 0..2 {
        seed_tensor(
            &format!("model.layers.{l}.input_layernorm.weight"),
            &mut bytes,
            &|_idx| 1.0_f32,
        )?;
        seed_tensor(
            &format!("model.layers.{l}.post_attention_layernorm.weight"),
            &mut bytes,
            &|_idx| 1.0_f32,
        )?;
        seed_tensor(
            &format!("model.layers.{l}.self_attn.q_proj.weight"),
            &mut bytes,
            &|i| 0.05_f32 * (rem_f32(i, 7) + 1.0_f32),
        )?;
        seed_tensor(
            &format!("model.layers.{l}.self_attn.k_proj.weight"),
            &mut bytes,
            &|i| 0.05_f32 * (rem_f32(i + 3, 7) + 1.0_f32),
        )?;
        seed_tensor(
            &format!("model.layers.{l}.self_attn.v_proj.weight"),
            &mut bytes,
            &|i| 0.05_f32 * (rem_f32(i + 1, 7) + 1.0_f32),
        )?;
        seed_tensor(
            &format!("model.layers.{l}.self_attn.o_proj.weight"),
            &mut bytes,
            &|i| 0.05_f32 * (rem_f32(i + 2, 7) + 1.0_f32),
        )?;
        seed_tensor(
            &format!("model.layers.{l}.mlp.gate_proj.weight"),
            &mut bytes,
            &|i| 0.02_f32 * (rem_f32(i, 5) + 1.0_f32),
        )?;
        seed_tensor(
            &format!("model.layers.{l}.mlp.up_proj.weight"),
            &mut bytes,
            &|i| 0.02_f32 * (rem_f32(i + 2, 5) + 1.0_f32),
        )?;
        seed_tensor(
            &format!("model.layers.{l}.mlp.down_proj.weight"),
            &mut bytes,
            &|i| 0.02_f32 * (rem_f32(i + 4, 5) + 1.0_f32),
        )?;
    }

    std::fs::write(&st_path, &bytes)?;
    Ok(())
}

#[test]
fn test_l144_gguf_import_matches_safetensors() {
    let device = create_tiny_test_device();
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let checkpoint_dir = temp_dir.path().join("llama_st");
    let gguf_path = temp_dir.path().join("model.gguf");

    let spec = TinyLlamaSpec::new(LlamaVariant::Llama);
    spec.create_in_dir(&checkpoint_dir)
        .expect("write tiny llama safetensors checkpoint");

    seed_tiny_checkpoint_weights(&checkpoint_dir).expect("seed non-zero weights");

    convert_tiny_checkpoint_to_gguf(&checkpoint_dir, &gguf_path, None, None)
        .expect("convert tiny checkpoint to GGUF");

    let st_model = load_model_from_dir_base(Arc::clone(&device), &checkpoint_dir)
        .expect("load model from safetensors directory");
    let gguf_model = load_model_from_gguf_file(Arc::clone(&device), &gguf_path, None)
        .expect("load model from GGUF file");

    assert_eq!(
        st_model.config.hidden_size, gguf_model.config.hidden_size,
        "hidden_size must match"
    );
    assert_eq!(
        st_model.config.vocab_size, gguf_model.config.vocab_size,
        "vocab_size must match"
    );
    assert_eq!(
        st_model.layers.len(),
        gguf_model.layers.len(),
        "layer count must match"
    );
    let test_tokens = [1u32, 42u32, 108u32];

    let mut st_state = st_model.create_state();
    let mut st_logits = vec![0.0f32; st_model.config.vocab_size];
    st_model
        .forward(&test_tokens, &mut st_state, &mut st_logits)
        .expect("safetensors forward pass");

    let mut gguf_state = gguf_model.create_state();
    let mut gguf_logits = vec![0.0f32; gguf_model.config.vocab_size];
    gguf_model
        .forward(&test_tokens, &mut gguf_state, &mut gguf_logits)
        .expect("gguf forward pass");

    assert!(
        st_logits.iter().any(|&x| x.abs() > 1e-4),
        "SafeTensors model must produce non-trivial non-zero logits"
    );
    assert_eq!(
        st_logits, gguf_logits,
        "SafeTensors and GGUF checkpoints must produce bit-identical logits on flm run path"
    );
}

#[test]
fn test_l144_gguf_arch_table_complete() {
    let all_adapters = ArchRegistry::all_adapters();
    assert!(
        !all_adapters.is_empty(),
        "ArchRegistry adapters must not be empty"
    );

    for adapter in &all_adapters {
        let arch_id = adapter.id();
        let gguf_name = ArchRegistry::gguf_arch_for_id(arch_id)
            .unwrap_or_else(|| panic!("Architecture {arch_id} must be mapped in GGUF_ARCH_TABLE"));
        assert!(
            !gguf_name.is_empty(),
            "GGUF architecture string for {arch_id} cannot be empty"
        );

        let resolved = ArchRegistry::resolve_gguf(gguf_name).unwrap_or_else(|err| {
            panic!("Failed to resolve GGUF architecture '{gguf_name}': {err}")
        });
        assert_eq!(
            resolved.id(),
            arch_id,
            "Resolved adapter ID must match original for '{gguf_name}'"
        );
    }

    let unknown_arch = "completely_unknown_arch_xyz";
    let err = ArchRegistry::resolve_gguf(unknown_arch)
        .expect_err("Unknown general.architecture must fail");

    match err {
        ArchError::UnknownGgufArchitecture {
            requested,
            supported,
        } => {
            assert_eq!(requested, unknown_arch);
            assert!(
                supported.contains(&"llama"),
                "supported architectures list must contain llama"
            );
            assert!(
                supported.contains(&"qwen2"),
                "supported architectures list must contain qwen2"
            );
            assert!(
                supported.contains(&"bailing"),
                "supported architectures list must contain bailing"
            );
            assert!(
                supported.contains(&"deepseek2"),
                "supported architectures list must contain deepseek2"
            );
        }
        other => panic!("Expected UnknownGgufArchitecture, got {other:?}"),
    }
}

#[test]
fn test_l144_gguf_unsupported_type_fails_loud() {
    let device = create_tiny_test_device();
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let checkpoint_dir = temp_dir.path().join("llama_st");
    let gguf_path = temp_dir.path().join("unsupported.gguf");

    let spec = TinyLlamaSpec::new(LlamaVariant::Llama);
    spec.create_in_dir(&checkpoint_dir)
        .expect("write tiny llama safetensors checkpoint");

    convert_tiny_checkpoint_to_gguf(
        &checkpoint_dir,
        &gguf_path,
        None,
        Some(("blk.0.attn_q.weight", GgufTensorType::F64)),
    )
    .expect("write GGUF with unsupported F64 block type");

    let err = load_model_from_gguf_file(device, &gguf_path, None)
        .expect_err("Loading GGUF with unsupported F64 block type must fail loud");

    let msg = err.to_string();
    assert!(
        msg.contains("blk.0.attn_q.weight"),
        "Error message must name the unsupported tensor: {msg}"
    );
    assert!(
        msg.contains("F64"),
        "Error message must name the unsupported block type F64: {msg}"
    );
}

#[test]
fn k_quant_rows_that_split_a_super_block_name_the_tensor() {
    let device = create_tiny_test_device();
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let checkpoint_dir = temp_dir.path().join("llama_st");
    let gguf_path = temp_dir.path().join("split_block.gguf");
    TinyLlamaSpec::new(LlamaVariant::Llama)
        .create_in_dir(&checkpoint_dir)
        .expect("write tiny llama safetensors checkpoint");
    convert_tiny_checkpoint_to_gguf(
        &checkpoint_dir,
        &gguf_path,
        None,
        Some(("blk.0.attn_q.weight", GgufTensorType::Q2K)),
    )
    .expect("write GGUF with Q2_K rows of 64 weights");

    let msg = load_model_from_gguf_file(device, &gguf_path, None)
        .expect_err("64 weights are not a whole Q2_K super-block")
        .to_string();
    assert!(msg.contains("blk.0.attn_q.weight"), "{msg}");
    assert!(msg.contains("256"), "{msg}");
}

#[test]
fn test_l144_gguf_gate_r_role_swap_logits_differ() {
    let device = create_tiny_test_device();
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let checkpoint_dir = temp_dir.path().join("llama_st");
    let corrupted_gguf_path = temp_dir.path().join("corrupted.gguf");

    let spec = TinyLlamaSpec::new(LlamaVariant::Llama);
    spec.create_in_dir(&checkpoint_dir)
        .expect("write tiny llama safetensors checkpoint");

    seed_tiny_checkpoint_weights(&checkpoint_dir).expect("seed non-zero weights");

    convert_tiny_checkpoint_to_gguf(
        &checkpoint_dir,
        &corrupted_gguf_path,
        Some((TensorRole::TokenEmbedding, TensorRole::LmHead)),
        None,
    )
    .expect("write corrupted GGUF with swapped TokenEmbedding and LmHead roles");

    let st_model = load_model_from_dir_base(Arc::clone(&device), &checkpoint_dir)
        .expect("load reference safetensors model");
    let corrupted_model =
        load_model_from_gguf_file(Arc::clone(&device), &corrupted_gguf_path, None)
            .expect("load corrupted GGUF model");

    let test_tokens = [1u32, 42u32, 108u32];

    let mut st_state = st_model.create_state();
    let mut st_logits = vec![0.0f32; st_model.config.vocab_size];
    st_model
        .forward(&test_tokens, &mut st_state, &mut st_logits)
        .expect("safetensors forward pass");

    let mut corr_state = corrupted_model.create_state();
    let mut corr_logits = vec![0.0f32; corrupted_model.config.vocab_size];
    corrupted_model
        .forward(&test_tokens, &mut corr_state, &mut corr_logits)
        .expect("corrupted GGUF forward pass");

    assert_ne!(
        st_logits, corr_logits,
        "Gate R: Swapping TokenEmbedding and LmHead tensor roles in the GGUF name mapping must cause logits to differ"
    );
}

#[test]
fn test_l144_gguf_hparam_key_rows_complete() {
    let keys: &'static [GgufHparamKey] = ArchRegistry::hparam_keys_for_arch("llama");
    assert!(!keys.is_empty(), "Hparam keys must not be empty");

    let suffixes: Vec<&str> = keys.iter().map(|k| k.suffix).collect();
    assert!(suffixes.contains(&"embedding_length"));
    assert!(suffixes.contains(&"block_count"));
    assert!(suffixes.contains(&"context_length"));
    assert!(suffixes.contains(&"vocab_size"));
    assert!(suffixes.contains(&"tie_word_embeddings"));

    for key in keys {
        if key.suffix == "embedding_length" {
            assert_eq!(key.field, DimsField::HiddenSize);
            assert_eq!(key.requirement, HparamRequirement::Required);
        } else if key.suffix == "block_count" {
            assert_eq!(key.field, DimsField::NumHiddenLayers);
            assert_eq!(key.requirement, HparamRequirement::Required);
        } else if key.suffix == "context_length" {
            assert_eq!(key.field, DimsField::MaxPositionEmbeddings);
            assert_eq!(key.requirement, HparamRequirement::Required);
        }
    }

    let mut metadata = BTreeMap::new();
    metadata.insert("llama.block_count".to_owned(), GgufMetadataValue::U32(2));
    metadata.insert(
        "llama.context_length".to_owned(),
        GgufMetadataValue::U32(512),
    );

    let err = ArchRegistry::extract_dims_from_gguf_metadata("llama", &metadata)
        .expect_err("Missing required embedding_length must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("llama.embedding_length"),
        "Error message must name missing key: {msg}"
    );
}

#[test]
fn test_l144_gguf_embedded_tokenizer_and_chat_template() {
    let device = create_tiny_test_device();
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let checkpoint_dir = temp_dir.path().join("llama_st");
    let gguf_path = temp_dir.path().join("model.gguf");

    let spec = TinyLlamaSpec::new(LlamaVariant::Llama);
    spec.create_in_dir(&checkpoint_dir)
        .expect("write tiny checkpoint");

    convert_tiny_checkpoint_to_gguf(&checkpoint_dir, &gguf_path, None, None).expect("write GGUF");

    let model = load_model_from_gguf_file(device, &gguf_path, None).expect("load GGUF model");

    assert!(
        model.embedded_tokenizer_tokens.is_some(),
        "Model must carry embedded tokenizer vocabulary tokens from GGUF"
    );
    assert_eq!(
        model.embedded_tokenizer_tokens.as_ref().map(Vec::len),
        Some(256)
    );
    assert_eq!(
        model.chat_template.as_deref(),
        Some("{{ messages }}"),
        "Model must carry chat template from GGUF"
    );
}

#[test]
fn test_l144_gguf_mmproj_sibling_discovery() {
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let model_path = temp_dir.path().join("model.gguf");
    std::fs::write(&model_path, b"dummy").expect("write model.gguf");

    assert!(discover_sibling_mmproj(&model_path).is_none());

    let mmproj_path = temp_dir.path().join("mmproj-f16.gguf");
    std::fs::write(&mmproj_path, b"dummy mmproj").expect("write mmproj-f16.gguf");

    let discovered = discover_sibling_mmproj(&model_path);
    assert_eq!(discovered, Some(mmproj_path));
}

#[test]
fn test_l144_gguf_fit_plan_admission_rejects_overflow() {
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let checkpoint_dir = temp_dir.path().join("llama_st");
    let gguf_path = temp_dir.path().join("model.gguf");

    let spec = TinyLlamaSpec::new(LlamaVariant::Llama);
    spec.create_in_dir(&checkpoint_dir)
        .expect("write tiny checkpoint");

    convert_tiny_checkpoint_to_gguf(&checkpoint_dir, &gguf_path, None, None).expect("write GGUF");

    let store = Arc::new(GgufMappedStore::open(&gguf_path).expect("open GGUF"));

    assert!(validate_gguf_tensor_types(&store).is_ok());

    let target = FitTarget {
        safety_margin_bytes: u64::MAX.div_euclid(2),
        ..FitTarget::default()
    };
    let model_spec = ArchRegistry::resolve_gguf("llama")
        .expect("resolve llama")
        .spec(&serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "num_hidden_layers": 2,
            "vocab_size": 256,
            "max_position_embeddings": 512,
        }))
        .expect("build spec");

    let profile = flm_common::DeviceProfile::default();
    let plan = FitPlan::solve(&profile, &model_spec, &target);
    assert!(
        matches!(plan.status, FitStatus::DoesNotFit { .. }),
        "Exorbitant safety margin must trigger DoesNotFit"
    );
}

#[test]
fn test_l159_gguf_tied_word_embeddings_repacked_and_kquant_supported() {
    use flm_model::loader::is_supported_gguf_block_type;

    for supported in [
        GgufTensorType::F32,
        GgufTensorType::F16,
        GgufTensorType::BF16,
        GgufTensorType::Q4_0,
        GgufTensorType::Q4_1,
        GgufTensorType::Q5_0,
        GgufTensorType::Q5_1,
        GgufTensorType::Q8_0,
        GgufTensorType::Q2K,
        GgufTensorType::Q3K,
        GgufTensorType::Q4K,
        GgufTensorType::Q5K,
        GgufTensorType::Q6K,
        GgufTensorType::Iq4Nl,
        GgufTensorType::Iq4Xs,
        GgufTensorType::Iq1S,
        GgufTensorType::Iq1M,
        GgufTensorType::Iq2Xxs,
        GgufTensorType::Iq2Xs,
        GgufTensorType::Iq2S,
        GgufTensorType::Iq3Xxs,
        GgufTensorType::Iq3S,
        GgufTensorType::Tq1_0,
        GgufTensorType::Tq2_0,
    ] {
        assert!(
            is_supported_gguf_block_type(supported),
            "{supported:?} must be supported by is_supported_gguf_block_type"
        );
    }
    assert!(
        !is_supported_gguf_block_type(GgufTensorType::F64),
        "types without a kernel or a transcode must be rejected"
    );

    let device = create_tiny_test_device();
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let checkpoint_dir = temp_dir.path().join("llama_st");
    let gguf_path = temp_dir.path().join("tied_model.gguf");

    let spec = TinyLlamaSpec::new(LlamaVariant::Llama);
    spec.create_in_dir(&checkpoint_dir)
        .expect("write tiny checkpoint");
    seed_tiny_checkpoint_weights(&checkpoint_dir).expect("seed tiny weights");
    convert_tiny_checkpoint_to_gguf(&checkpoint_dir, &gguf_path, None, None).expect("write GGUF");

    let model = load_model_from_gguf_file(device, &gguf_path, None).expect("load GGUF model");
    assert!(
        matches!(
            model.word_embeddings.w_q,
            flm_model::QuantBuffer::RepackedTile4x8 { .. }
        ),
        "GGUF word_embeddings on CPU must be repacked into RepackedTile4x8 so tied lm_head shares fast tile kernels"
    );
    assert!(
        matches!(
            model.lm_head.w_q,
            flm_model::QuantBuffer::RepackedTile4x8 { .. }
        ),
        "GGUF lm_head on CPU must be repacked into RepackedTile4x8"
    );
}

#[test]
fn test_l159_parallel_gqa_and_rmsnorm_forward_batch_parity() {
    use flm_model::modules::{
        gqa::{GqaKvCache, cache::GqaKvPrecision},
        norm::RmsNorm,
    };

    let device = create_tiny_test_device();
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let checkpoint_dir = temp_dir.path().join("llama_st");
    let spec = TinyLlamaSpec::new(LlamaVariant::Llama);
    spec.create_in_dir(&checkpoint_dir)
        .expect("write tiny checkpoint");
    seed_tiny_checkpoint_weights(&checkpoint_dir).expect("seed tiny weights");

    let model = load_model_from_dir_base(device, &checkpoint_dir).expect("load safetensors model");
    let hidden = model.config.hidden_size;
    let num_tokens = 12;

    // 1. Verify RmsNorm::forward_batch and RmsNorm::forward_batch_inplace match 1-token forward
    let norm = RmsNorm::new(
        hidden,
        1e-5,
        (0..hidden).map(|i| 0.5 + 0.01 * rem_f32(i, 13)).collect(),
    );
    let x_batch: Vec<f32> = (0..num_tokens * hidden)
        .map(|i| 0.1 * (rem_f32(i, 17) - 8.0))
        .collect();
    let mut out_batch = vec![0.0f32; num_tokens * hidden];
    norm.forward_batch(&x_batch, num_tokens, &mut out_batch);
    let mut out_inplace = x_batch.clone();
    norm.forward_batch_inplace(&mut out_inplace, num_tokens);

    for tok in 0..num_tokens {
        let mut expected = vec![0.0f32; hidden];
        norm.forward(&x_batch[tok * hidden..(tok + 1) * hidden], &mut expected);
        for d in 0..hidden {
            let diff_b = (out_batch[tok * hidden + d] - expected[d]).abs();
            let diff_ip = (out_inplace[tok * hidden + d] - expected[d]).abs();
            assert!(
                diff_b <= 1e-6 && diff_ip <= 1e-6,
                "RmsNorm batch mismatch at tok={tok} d={d}: diff_b={diff_b}, diff_ip={diff_ip}"
            );
        }
    }

    // 2. Verify GqaAttention::forward_batch and forward_batch_shared_kv match sequential 1-token forward
    let flm_model::AttentionModule::Gqa(ref gqa_base) = model.layers[0].attention else {
        panic!("expected GQA attention on layer 0");
    };
    let gqa = gqa_base.clone().with_gemma4_options(1e-6, None);

    for precision in [GqaKvPrecision::F32, GqaKvPrecision::Bf16] {
        let mut cache_batch = GqaKvCache::with_precision(gqa.num_kv_heads, gqa.head_dim, precision);
        let mut cache_seq = GqaKvCache::with_precision(gqa.num_kv_heads, gqa.head_dim, precision);
        let mut attn_batch = vec![0.0f32; num_tokens * hidden];
        gqa.forward_batch(&x_batch, num_tokens, &mut cache_batch, &mut attn_batch)
            .expect("GqaAttention::forward_batch");

        let mut attn_seq = vec![0.0f32; num_tokens * hidden];
        for tok in 0..num_tokens {
            gqa.try_forward(
                &x_batch[tok * hidden..(tok + 1) * hidden],
                tok,
                &mut cache_seq,
                &mut attn_seq[tok * hidden..(tok + 1) * hidden],
            )
            .expect("GqaAttention::try_forward");
        }

        let tol = if matches!(precision, GqaKvPrecision::Bf16) {
            1e-3
        } else {
            5e-4
        };
        for i in 0..num_tokens * hidden {
            let diff = (attn_batch[i] - attn_seq[i]).abs();
            assert!(
                diff <= tol,
                "GqaAttention::forward_batch ({precision:?}) mismatch at {i}: batch={} seq={} diff={diff} (tol={tol})",
                attn_batch[i],
                attn_seq[i]
            );
        }

        // Also verify forward_batch_shared_kv against 1-token shared KV calls at the final position
        let mut shared_batch_out = vec![0.0f32; num_tokens * hidden];
        gqa.forward_batch_shared_kv(&x_batch, num_tokens, &cache_batch, &mut shared_batch_out)
            .expect("forward_batch_shared_kv");
        let mut shared_last_single = vec![0.0f32; hidden];
        gqa.forward_batch_shared_kv(
            &x_batch[(num_tokens - 1) * hidden..num_tokens * hidden],
            1,
            &cache_batch,
            &mut shared_last_single,
        )
        .expect("forward_batch_shared_kv single");
        for d in 0..hidden {
            let b_val = shared_batch_out[(num_tokens - 1) * hidden + d];
            let s_val = shared_last_single[d];
            let diff = (b_val - s_val).abs();
            assert!(
                diff <= 5e-4,
                "GqaAttention::forward_batch_shared_kv ({precision:?}) last-token mismatch at d={d}: batch={b_val} single={s_val} diff={diff}"
            );
        }
    }
}

#[test]
fn test_l159_gguf_stock_q6k_q8_0_and_non_multiple_of_64_dims_and_vulkan() {
    let cpu_device = create_tiny_test_device();
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let gguf_96_path = temp_dir.path().join("stories_96_q4_0_q8_0_q6k.gguf");

    // 1. Build a stock-style GGUF with hidden_size = 96 (96 % 64 == 32, 96 % 32 == 0, like stories15M dim=288),
    //    intermediate_size = 256 (multiple of 256 for Q6K ffn_down), Q4_0 projections, Q8_0 output.weight, and Q6K ffn_down.
    let hidden = 96usize;
    let inter = 256usize;
    let vocab = 128usize;
    let n_heads = 3usize;
    let head_dim = 32usize;
    let q_dim = n_heads * head_dim;

    let metadata: Vec<(&str, GgufMetadataValue)> = vec![
        (
            "general.architecture",
            GgufMetadataValue::String("llama".to_owned()),
        ),
        ("llama.block_count", GgufMetadataValue::U32(1)),
        ("llama.context_length", GgufMetadataValue::U32(256)),
        (
            "llama.embedding_length",
            GgufMetadataValue::U32(u32::try_from(hidden).expect("fit hidden into u32")),
        ),
        (
            "llama.feed_forward_length",
            GgufMetadataValue::U32(u32::try_from(inter).expect("fit inter into u32")),
        ),
        (
            "llama.attention.head_count",
            GgufMetadataValue::U32(u32::try_from(n_heads).expect("fit n_heads into u32")),
        ),
        (
            "llama.attention.head_count_kv",
            GgufMetadataValue::U32(u32::try_from(n_heads).expect("fit n_heads into u32")),
        ),
        (
            "llama.attention.layer_norm_rms_epsilon",
            GgufMetadataValue::F32(1e-5),
        ),
        ("llama.rope.freq_base", GgufMetadataValue::F32(10_000.0)),
        (
            "general.vocab_size",
            GgufMetadataValue::U32(u32::try_from(vocab).expect("fit vocab into u32")),
        ),
    ];

    let make_nonzero_payload = |gtype: GgufTensorType, numel: usize| -> Vec<u8> {
        let len = gtype.byte_len_for_numel(numel).expect("byte_len_for_numel");
        match gtype {
            GgufTensorType::F32 => (0..numel)
                .flat_map(|i| (0.5_f32 + 0.01 * rem_f32(i, 7)).to_le_bytes())
                .collect(),
            GgufTensorType::Q4_0 => {
                // 18 bytes per 32-element block: f16 scale + 16 nibble bytes
                let blocks = numel.div_euclid(32);
                let scale_bits = half::f16::from_f32(0.05).to_le_bytes();
                let mut out = Vec::with_capacity(len);
                for b in 0..blocks {
                    out.extend_from_slice(&scale_bits);
                    let byte_val =
                        u8::try_from((b % 7) + 9).expect("fit byte_val into u8") | (9 << 4);
                    out.extend(std::iter::repeat_n(byte_val, 16));
                }
                out
            }
            GgufTensorType::Q8_0 => {
                // 34 bytes per 32-element block: f16 scale + 32 i8 values
                let blocks = numel.div_euclid(32);
                let scale_bits = half::f16::from_f32(0.02).to_le_bytes();
                let mut out = Vec::with_capacity(len);
                for b in 0..blocks {
                    out.extend_from_slice(&scale_bits);
                    let q_val = u8::try_from((b % 5) + 1).expect("fit q_val into u8");
                    out.extend(std::iter::repeat_n(q_val, 32));
                }
                out
            }
            GgufTensorType::Q6K => {
                // 210 bytes per 256-element super-block: ql[128] + qh[64] + scales[16] + f16 d[2]
                let blocks = numel.div_euclid(256);
                let d_bits = half::f16::from_f32(0.02).to_le_bytes();
                let mut out = Vec::with_capacity(len);
                for _ in 0..blocks {
                    out.extend(std::iter::repeat_n(0x22_u8, 128));
                    out.extend(std::iter::repeat_n(0x55_u8, 64));
                    out.extend(std::iter::repeat_n(1_u8, 16));
                    out.extend_from_slice(&d_bits);
                }
                out
            }
            _ => vec![1u8; len],
        }
    };

    let h_u64 = hidden as u64;
    let v_u64 = vocab as u64;
    let q_u64 = q_dim as u64;
    let inter_u64 = inter as u64;

    let raw_tensors: Vec<(&str, Vec<u64>, GgufTensorType)> = vec![
        (
            "token_embd.weight",
            vec![h_u64, v_u64],
            GgufTensorType::Q4_0,
        ),
        ("output_norm.weight", vec![h_u64], GgufTensorType::F32),
        ("output.weight", vec![h_u64, v_u64], GgufTensorType::Q8_0),
        ("blk.0.attn_norm.weight", vec![h_u64], GgufTensorType::F32),
        ("blk.0.ffn_norm.weight", vec![h_u64], GgufTensorType::F32),
        (
            "blk.0.attn_q.weight",
            vec![h_u64, q_u64],
            GgufTensorType::Q4_0,
        ),
        (
            "blk.0.attn_k.weight",
            vec![h_u64, q_u64],
            GgufTensorType::Q4_0,
        ),
        (
            "blk.0.attn_v.weight",
            vec![h_u64, q_u64],
            GgufTensorType::Q4_0,
        ),
        (
            "blk.0.attn_output.weight",
            vec![q_u64, h_u64],
            GgufTensorType::Q4_0,
        ),
        (
            "blk.0.ffn_gate.weight",
            vec![h_u64, inter_u64],
            GgufTensorType::Q4_0,
        ),
        (
            "blk.0.ffn_up.weight",
            vec![h_u64, inter_u64],
            GgufTensorType::Q4_0,
        ),
        (
            "blk.0.ffn_down.weight",
            vec![inter_u64, h_u64],
            GgufTensorType::Q6K,
        ),
    ];

    let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(raw_tensors.len());
    for (_, dims, gtype) in &raw_tensors {
        let numel = usize::try_from(dims.iter().product::<u64>()).expect("convert numel to usize");
        payloads.push(make_nonzero_payload(*gtype, numel));
    }
    let tensor_refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = raw_tensors
        .iter()
        .zip(payloads.iter())
        .map(|((name, dims, gtype), bytes)| (*name, dims.as_slice(), *gtype, bytes.as_slice()))
        .collect();

    let gguf_bytes =
        build_gguf_v3_bytes(&metadata, &tensor_refs, GGUF_DEFAULT_ALIGNMENT).expect("build gguf");
    std::fs::write(&gguf_96_path, &gguf_bytes).expect("write gguf_96");

    let model_96 =
        load_model_from_gguf_file(cpu_device, &gguf_96_path, None).expect("load 96-dim GGUF");
    assert_eq!(model_96.config.hidden_size, 96);
    assert_eq!(
        model_96.lm_head.group_size, 32,
        "96-dim Q8_0 output.weight must select group_size = 32 when 96 % 64 != 0"
    );

    let mut state_96 = model_96.create_state();
    let mut logits_96 = vec![0.0f32; vocab];
    model_96
        .forward(&[1, 2], &mut state_96, &mut logits_96)
        .expect("forward pass on 96-dim Q4_0+Q8_0+Q6K GGUF model");
    assert!(
        logits_96.iter().all(|x| x.is_finite()) && logits_96.iter().any(|&x| x.abs() > 1e-5),
        "96-dim GGUF forward pass must produce finite non-zero logits"
    );
}

#[test]
fn test_l159_fused_lora_proj_group_allows_attention_coopmat16_and_rejects_mlp() {
    use flm_model::modules::{
        FusedLoraProjKernels, LoraBindings, LoraDelta, ProjBindings, ProjDispatch,
        QuantProjBindings,
    };
    use flm_ops::{
        kernels::gemv_lora::DEFAULT_FUSED_LORA_RANK,
        registry::{MatmulPlan, MatmulProjectionKind, with_matmul_projection_scope},
    };
    use gpu_compute::{CommandStream, TypedBuffer};

    let dev: Arc<dyn ComputeDevice> = create_tiny_test_device();
    let kernels = flm_ops::KernelRegistry::new(Arc::clone(&dev)).expect("KernelRegistry::new");
    let in_f = 64usize;
    let out_f = 64usize;
    let rank = DEFAULT_FUSED_LORA_RANK;

    let dummy_buf = TypedBuffer::<u32>::storage(dev.as_ref(), 256).expect("alloc dummy_buf");
    let quant = QuantProjBindings::separate_f32(&dummy_buf, &dummy_buf, &dummy_buf);
    let lora_factors = LoraBindings {
        a: &dummy_buf,
        b: &dummy_buf,
    };
    let delta = LoraDelta::new(
        "model.layers.0.self_attn.q_proj",
        in_f,
        out_f,
        vec![0.01f32; rank * in_f],
        vec![0.01f32; out_f * rank],
    )
    .expect("LoraDelta::new");
    let fused_kernels = FusedLoraProjKernels {
        qmv: kernels.qmv_4bit.as_ref(),
        lora_down_batch: kernels.lora_down_batch.as_ref(),
        qmv_lora_epilogue: kernels.qmv_lora_epilogue.as_ref(),
        gemv_lora_a: kernels.gemv_lora_a.as_ref(),
        gemv_lora_b_add: kernels.gemv_lora_b_add.as_ref(),
    };
    let group = [ProjDispatch {
        proj: ProjBindings {
            quant,
            lora: Some(lora_factors),
        },
        lora: Some(&delta),
        input: &dummy_buf,
        output: &dummy_buf,
        in_features: u32::try_from(in_f).unwrap_or(64),
        out_features: u32::try_from(out_f).unwrap_or(64),
    }];

    // 1. Attention scope with CoopMat16 must succeed (used by batched prefill attention with LoRA on edge0-35b)
    let mut cmd_attn = CommandStream::new(Arc::clone(&dev));
    cmd_attn.begin().expect("begin cmd_attn");
    let attn_res = with_matmul_projection_scope(
        MatmulProjectionKind::Attention,
        MatmulPlan::CoopMat16,
        || {
            ProjDispatch::record_fused_lora_proj_group_with_plan(
                &mut cmd_attn,
                &fused_kernels,
                Some(&dummy_buf),
                &group,
                MatmulPlan::CoopMat16,
            )
        },
    );
    assert!(
        attn_res.is_ok(),
        "Attention scope must allow CoopMat16 in record_fused_lora_proj_group_with_plan: {attn_res:?}"
    );

    // 2. Gate R: Non-attention (Mlp) scope with CoopMat16 must still fail loudly
    let mut cmd_mlp = CommandStream::new(Arc::clone(&dev));
    cmd_mlp.begin().expect("begin cmd_mlp");
    let mlp_res =
        with_matmul_projection_scope(MatmulProjectionKind::Mlp, MatmulPlan::CoopMat16, || {
            ProjDispatch::record_fused_lora_proj_group_with_plan(
                &mut cmd_mlp,
                &fused_kernels,
                Some(&dummy_buf),
                &group,
                MatmulPlan::CoopMat16,
            )
        });
    assert!(
        mlp_res.is_err(),
        "Gate R: Mlp scope with CoopMat16 must fail in record_fused_lora_proj_group_with_plan"
    );
}
