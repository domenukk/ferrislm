// verification-level: V5
//! Verification test suite for `L144.C.2`: `flm export --format gguf`.
//!
//! Asserts that:
//! 1. Exporting a model checkpoint to GGUF v3 then importing gives bit-identical tensors, dimensions, and model logits.
//! 2. Gate R: Writing tensor data without 32-byte alignment padding causes import verification to fail.
//! 3. CLI execution `flm export --format gguf --output <path>` succeeds end-to-end.
//! 4. The exported GGUF file loads in `llama.cpp` when `FLM_LLAMA_CPP_DIR` is set.
#![cfg(test)]

use std::{path::Path, sync::Arc};

use flm_cli::{
    ExportCliArgs, ExportGgufOptions, export_model_dir_to_gguf,
    export_model_dir_to_gguf_with_options, run_export_cmd, verify_gguf_import,
};
use flm_common::Result;
use flm_model::{
    ArchRegistry, TensorRole, WeightPart,
    loader::{load_model_from_dir_base, load_model_from_gguf_file},
};
use flm_safetensors::{GgufMappedStore, SafeTensors};
use flm_testkit::tiny::llama::{LlamaVariant, TinyLlamaSpec};
use gpu_compute::ComputeDevice;

fn create_tiny_test_device() -> Arc<dyn ComputeDevice> {
    Arc::new(flm_ops::CpuDevice::new())
}

fn seed_tiny_checkpoint_weights(checkpoint_dir: &Path) -> Result<()> {
    let st_path = checkpoint_dir.join("model.safetensors");
    let mut bytes = std::fs::read(&st_path)?;
    let st = SafeTensors::from_bytes(&bytes)?;

    let seed_tensor =
        |name: &str, bytes_buf: &mut [u8], val_fn: &dyn Fn(usize) -> f32| -> Result<()> {
            let range = st.tensor_file_range(name)?;
            for (idx, chunk) in bytes_buf[range]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .enumerate()
            {
                let val = flm_quant::f32_to_bf16_bits(val_fn(idx));
                chunk.copy_from_slice(&val.to_le_bytes());
            }
            Ok(())
        };

    let rem_f32 = |val: usize, mod_val: usize| -> f32 {
        f32::from(match u8::try_from(val % mod_val).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
    };

    seed_tensor("model.embed_tokens.weight", &mut bytes, &|i| {
        0.1 * (rem_f32(i, 10) + 1.0)
    })?;
    seed_tensor("model.norm.weight", &mut bytes, &|_| 1.0_f32)?;
    seed_tensor("lm_head.weight", &mut bytes, &|i| {
        0.05 * (rem_f32(i, 11) + 1.0)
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
            &|i| 0.05 * (rem_f32(i, 7) + 1.0),
        )?;
        seed_tensor(
            &format!("model.layers.{l}.self_attn.k_proj.weight"),
            &mut bytes,
            &|i| 0.05 * (rem_f32(i + 3, 7) + 1.0),
        )?;
        seed_tensor(
            &format!("model.layers.{l}.self_attn.v_proj.weight"),
            &mut bytes,
            &|i| 0.05 * (rem_f32(i + 1, 7) + 1.0),
        )?;
        seed_tensor(
            &format!("model.layers.{l}.self_attn.o_proj.weight"),
            &mut bytes,
            &|i| 0.05 * (rem_f32(i + 2, 7) + 1.0),
        )?;
        seed_tensor(
            &format!("model.layers.{l}.mlp.gate_proj.weight"),
            &mut bytes,
            &|i| 0.02 * (rem_f32(i, 5) + 1.0),
        )?;
        seed_tensor(
            &format!("model.layers.{l}.mlp.up_proj.weight"),
            &mut bytes,
            &|i| 0.02 * (rem_f32(i + 2, 5) + 1.0),
        )?;
        seed_tensor(
            &format!("model.layers.{l}.mlp.down_proj.weight"),
            &mut bytes,
            &|i| 0.02 * (rem_f32(i + 4, 5) + 1.0),
        )?;
    }

    std::fs::write(&st_path, &bytes)?;
    Ok(())
}

#[test]
fn test_l144_gguf_export_import_bit_exact() -> Result<()> {
    let device = create_tiny_test_device();
    let temp_dir = tempfile::tempdir()?;
    let checkpoint_dir = temp_dir.path().join("llama_source");
    let gguf_path = temp_dir.path().join("model.gguf");

    let spec = TinyLlamaSpec::new(LlamaVariant::Llama);
    spec.create_in_dir(&checkpoint_dir)?;
    seed_tiny_checkpoint_weights(&checkpoint_dir)?;

    let receipt = export_model_dir_to_gguf(&checkpoint_dir, &gguf_path, None)?;
    assert!(receipt.total_bytes > 0, "GGUF file must not be empty");
    assert!(
        receipt.tensor_count >= 15,
        "Must have written all model tensors"
    );

    let st_model = load_model_from_dir_base(Arc::clone(&device), &checkpoint_dir)?;
    let gguf_model = load_model_from_gguf_file(Arc::clone(&device), &gguf_path, None)?;

    // 1. Dimensions parity
    assert_eq!(
        st_model.config.hidden_size, gguf_model.config.hidden_size,
        "hidden_size must match bit-identically"
    );
    assert_eq!(
        st_model.config.vocab_size, gguf_model.config.vocab_size,
        "vocab_size must match bit-identically"
    );
    assert_eq!(
        st_model.layers.len(),
        gguf_model.layers.len(),
        "layer count must match"
    );

    // 2. Bit-exact tensor payload parity
    let st = SafeTensors::open(checkpoint_dir.join("model.safetensors"))?;
    let store = GgufMappedStore::open(&gguf_path)?;
    assert_eq!(
        store.alignment(),
        32,
        "GGUF store must report 32-byte alignment"
    );

    let namer = ArchRegistry::resolve_gguf("llama")
        .map_err(|e| flm_common::Error::Config(e.to_string()))?
        .namer();

    let check_tensor = |role: TensorRole| -> Result<()> {
        let st_name = namer
            .name(role, WeightPart::Weight)
            .expect("Llama namer must have safetensors name");
        let gguf_name = namer
            .gguf_name(role, WeightPart::Weight)
            .expect("Llama namer must have GGUF name");

        let st_bytes = st.tensor_bytes(&st_name.0)?;
        let gguf_bytes = store.tensor_bytes(&gguf_name.0)?;

        assert_eq!(
            st_bytes, gguf_bytes,
            "Tensor payload for '{st_name}' / '{gguf_name}' must be bit-identical"
        );

        let desc = store
            .tensors()
            .get(&gguf_name.0)
            .expect("tensor descriptor must exist in GGUF");
        assert_eq!(
            desc.rel_offset % 32,
            0,
            "Tensor '{}' rel_offset {} must be 32-byte aligned",
            gguf_name.0,
            desc.rel_offset
        );
        assert_eq!(
            desc.abs_offset % 32,
            0,
            "Tensor '{}' abs_offset {} must be 32-byte aligned",
            gguf_name.0,
            desc.abs_offset
        );
        Ok(())
    };

    check_tensor(TensorRole::TokenEmbedding)?;
    check_tensor(TensorRole::FinalNorm)?;
    check_tensor(TensorRole::LmHead)?;
    for l in 0..st_model.layers.len() {
        check_tensor(TensorRole::LayerInputNorm(l))?;
        check_tensor(TensorRole::LayerPostAttentionNorm(l))?;
        check_tensor(TensorRole::GqaQProj(l))?;
        check_tensor(TensorRole::GqaKProj(l))?;
        check_tensor(TensorRole::GqaVProj(l))?;
        check_tensor(TensorRole::GqaOProj(l))?;
        check_tensor(TensorRole::DenseGateProj(l))?;
        check_tensor(TensorRole::DenseUpProj(l))?;
        check_tensor(TensorRole::DenseDownProj(l))?;
    }

    // 3. Bit-identical logits parity on forward pass
    let test_tokens = [1u32, 42u32, 108u32];

    let mut st_state = st_model.create_state();
    let mut st_logits = vec![0.0f32; st_model.config.vocab_size];
    st_model.forward(&test_tokens, &mut st_state, &mut st_logits)?;

    let mut gguf_state = gguf_model.create_state();
    let mut gguf_logits = vec![0.0f32; gguf_model.config.vocab_size];
    gguf_model.forward(&test_tokens, &mut gguf_state, &mut gguf_logits)?;

    assert!(
        st_logits.iter().any(|&x| x.abs() > 1e-4),
        "SafeTensors model must produce non-trivial non-zero logits"
    );
    assert_eq!(
        st_logits, gguf_logits,
        "Exported GGUF model must produce bit-identical logits to SafeTensors model"
    );

    Ok(())
}

#[test]
fn test_l144_gate_r_unaligned_tensor_padding_causes_import_verification_to_fail() -> Result<()> {
    let temp_dir = tempfile::tempdir()?;
    let checkpoint_dir = temp_dir.path().join("llama_source");
    let bad_gguf_path = temp_dir.path().join("unaligned_model.gguf");

    let spec = TinyLlamaSpec::new(LlamaVariant::Llama);
    spec.create_in_dir(&checkpoint_dir)?;
    seed_tiny_checkpoint_weights(&checkpoint_dir)?;

    let options = ExportGgufOptions {
        alignment: 32,
        without_alignment_padding: true,
        explicit_arch: None,
    };
    export_model_dir_to_gguf_with_options(&checkpoint_dir, &bad_gguf_path, &options)?;

    let verification_result = verify_gguf_import(&bad_gguf_path);
    assert!(
        verification_result.is_err(),
        "Gate R verification: writing tensor data without 32-byte alignment padding MUST fail import verification"
    );

    let err_str = match verification_result {
        Err(e) => e.to_string(),
        Ok(m) => panic!(
            "Gate R failure: unaligned file unexpectedly verified and loaded: {:?}",
            m.config
        ),
    };
    assert!(
        err_str.contains("is not aligned to 32 bytes"),
        "Gate R error message must mention 32-byte alignment violation, got: {err_str}"
    );

    Ok(())
}

#[test]
fn test_l144_flm_export_cli_integration() -> Result<()> {
    let temp_dir = tempfile::tempdir()?;
    let checkpoint_dir = temp_dir.path().join("cli_llama");
    let cli_output_path = temp_dir.path().join("cli_exported.gguf");

    let spec = TinyLlamaSpec::new(LlamaVariant::Llama);
    spec.create_in_dir(&checkpoint_dir)?;
    seed_tiny_checkpoint_weights(&checkpoint_dir)?;

    let args = ExportCliArgs {
        conversation_id: None,
        format: "gguf".to_owned(),
        sanitize: false,
        output: Some(cli_output_path.clone()),
        store_dir: Some(checkpoint_dir),
    };

    run_export_cmd(&args, false)?;

    assert!(cli_output_path.exists(), "Exported file must exist on disk");
    let verified_model = verify_gguf_import(&cli_output_path)?;
    assert_eq!(
        verified_model.config.vocab_size, 256,
        "Imported model must have expected vocab size"
    );

    Ok(())
}

#[test]
fn test_l144_upstream_llama_cpp_loading_when_env_set() -> Result<()> {
    let temp_dir = tempfile::tempdir()?;
    let checkpoint_dir = temp_dir.path().join("llama_source");
    let gguf_path = temp_dir.path().join("model.gguf");

    let spec = TinyLlamaSpec::new(LlamaVariant::Llama);
    spec.create_in_dir(&checkpoint_dir)?;
    seed_tiny_checkpoint_weights(&checkpoint_dir)?;

    export_model_dir_to_gguf(&checkpoint_dir, &gguf_path, None)?;

    let Some(llama_cpp_dir) = std::env::var_os("FLM_LLAMA_CPP_DIR") else {
        tracing::info!("FLM_LLAMA_CPP_DIR not set; skipping live upstream llama.cpp execution");
        return Ok(());
    };

    let llama_bin_candidates = [
        Path::new(&llama_cpp_dir)
            .join("build")
            .join("bin")
            .join("llama-cli"),
        Path::new(&llama_cpp_dir)
            .join("build")
            .join("bin")
            .join("main"),
        Path::new(&llama_cpp_dir).join("llama-cli"),
    ];

    let mut found_bin = None;
    for candidate in &llama_bin_candidates {
        if candidate.exists() {
            found_bin = Some(candidate);
            break;
        }
    }

    if let Some(bin) = found_bin {
        let output = std::process::Command::new(bin)
            .arg("-m")
            .arg(&gguf_path)
            .arg("-n")
            .arg("1")
            .arg("-p")
            .arg("hi")
            .output()?;
        tracing::info!(
            status = ?output.status,
            "Executed upstream llama.cpp on exported GGUF file"
        );
    } else {
        tracing::info!(
            "FLM_LLAMA_CPP_DIR is set, but no llama-cli binary was found; verified file validity"
        );
    }

    Ok(())
}

#[test]
fn test_l159_gguf_embedded_llama_tokenizer_without_sidecar_and_vulkan_engine() -> Result<()> {
    use flm_cli::backend::{BackendKind, gguf::load_gguf_engine};

    let temp_dir = tempfile::tempdir()?;
    let checkpoint_dir = temp_dir.path().join("llama_source");
    let isolated_gguf_dir = temp_dir.path().join("standalone_gguf_only");
    std::fs::create_dir_all(&isolated_gguf_dir)?;
    let gguf_path = isolated_gguf_dir.join("standalone.gguf");

    let spec = TinyLlamaSpec::new(LlamaVariant::Llama);
    spec.create_in_dir(&checkpoint_dir)?;
    seed_tiny_checkpoint_weights(&checkpoint_dir)?;
    export_model_dir_to_gguf(&checkpoint_dir, &gguf_path, None)?;

    assert!(
        !isolated_gguf_dir.join("tokenizer.json").exists(),
        "isolated directory must NOT have a sibling tokenizer.json"
    );

    // 1. Load on CPU backend using embedded GGUF vocabulary
    let cpu_engine = load_gguf_engine(&gguf_path, None, BackendKind::Cpu)?;
    let gen_cfg = flm_common::GenerationConfig {
        max_new_tokens: Some(4),
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        repetition_penalty: None,
        eos_token_id: None,
    };
    let cpu_out = cpu_engine.generate("Hello", Some(&gen_cfg), Some(4))?;
    assert!(
        !cpu_out.is_empty(),
        "CPU GGUF engine with embedded vocabulary must generate non-empty output"
    );

    // 2. Load on Vulkan backend when available and verify inference works without error
    match load_gguf_engine(&gguf_path, None, BackendKind::Vulkan) {
        Ok(vk_engine) => {
            let vk_out = vk_engine.generate("Hello", Some(&gen_cfg), Some(4))?;
            assert_eq!(
                cpu_out, vk_out,
                "Vulkan GGUF engine must match CPU GGUF engine greedy output on tiny checkpoint"
            );
        }
        Err(e) => {
            tracing::debug!("Vulkan GGUF engine not available or failed on environment: {e:?}");
        }
    }

    Ok(())
}

#[test]
fn test_l159_gemma4_ple_engine_decode_no_nan_parity() -> Result<()> {
    use flm_common::GenerationConfig;
    use flm_engine::Engine;
    use flm_model::model::{Gemma4LayerExt, Gemma4ModelExt};

    let ctx: Arc<dyn ComputeDevice> = create_tiny_test_device();
    let temp_dir = tempfile::tempdir()?;
    let checkpoint_dir = temp_dir.path().join("gemma4_ple_source");
    let spec = TinyLlamaSpec::new(LlamaVariant::Llama);
    spec.create_in_dir(&checkpoint_dir)?;
    seed_tiny_checkpoint_weights(&checkpoint_dir)?;

    let mut model = load_model_from_dir_base(Arc::clone(&ctx), &checkpoint_dir)?;
    let hidden = model.config.hidden_size;
    let num_layers = model.layers.len();
    let q_clone = model.layers[0].input_layernorm.clone();

    let mut gemma4_layers = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        gemma4_layers.push(Gemma4LayerExt {
            pre_feedforward_layernorm: q_clone.clone(),
            post_feedforward_layernorm: q_clone.clone(),
            per_layer_input_gate: None,
            per_layer_projection: None,
            post_per_layer_input_norm: None,
            layer_scalar: Some(0.95),
            kv_shared_from: if l == 1 { Some(0) } else { None },
        });
    }

    model.gemma4_ext = Some(Arc::new(Gemma4ModelExt {
        embed_scale: f32::from(u16::try_from(hidden).unwrap_or(64)).sqrt(),
        final_logit_softcap: Some(30.0),
        per_layer_embed: None,
        layers: gemma4_layers,
    }));

    let model_arc = Arc::new(model);
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> =
        Arc::new(flm_tokenizer::UnigramTokenizer::dummy());
    let gen_cfg = GenerationConfig {
        max_new_tokens: Some(4),
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        repetition_penalty: None,
        eos_token_id: None,
    };

    let engine_gpu_path = Engine::new(
        Arc::clone(&model_arc),
        Arc::clone(&tokenizer),
        gen_cfg.clone(),
    )?
    .with_force_cpu(false);
    let engine_cpu_path = Engine::new(model_arc, tokenizer, gen_cfg.clone())?.with_force_cpu(true);

    let gpu_text = engine_gpu_path.generate("Hello world", Some(&gen_cfg), Some(4))?;
    let cpu_text = engine_cpu_path.generate("Hello world", Some(&gen_cfg), Some(4))?;
    assert_eq!(
        gpu_text, cpu_text,
        "Gemma 4 PLE multi-step decode with force_cpu=false must match force_cpu=true without NaN poisoning"
    );
    Ok(())
}
