//! Model checkpoint GGUF v3 exporter and round-trip verification (`L144.C.2`).
//!
//! Exports safetensors or in-memory models into canonical GGUF v3 archives with
//! 32-byte alignment padding, preserving architecture metadata, hyper-parameters,
//! embedded tokenizers, and chat templates.

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_common::{DType, Error, Result};
use flm_model::{
    ArchRegistry, TensorRole, WeightPart, loader::load_model_from_gguf_file, model::Model,
};
use flm_safetensors::{
    GGUF_DEFAULT_ALIGNMENT, GgufMappedStore, GgufTensorType, GgufWriter, GgufWriterReceipt,
    SafeTensors, verify_gguf_tensor_alignment,
};
use gpu_compute::ComputeDevice;

use super::stats_export::ExportCliArgs;
use crate::backend::resolve_model_dir;

/// Configuration options for GGUF export (`L144.C.2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportGgufOptions {
    /// Byte alignment padding for tensor payloads (default: 32).
    pub alignment: usize,
    /// Gate R testing hook: omit 32-byte alignment padding between tensors.
    pub without_alignment_padding: bool,
    /// Optional explicit architecture name override.
    pub explicit_arch: Option<String>,
}

impl Default for ExportGgufOptions {
    fn default() -> Self {
        Self {
            alignment: GGUF_DEFAULT_ALIGNMENT,
            without_alignment_padding: false,
            explicit_arch: None,
        }
    }
}

const STATUS_SUCCESS: &str = "success";
const EXPORT_FORMAT_GGUF: &str = "gguf";

#[derive(Debug, serde::Serialize)]
struct ExportGgufReportJson {
    status: &'static str,
    format: &'static str,
    output_path: String,
    total_bytes: u64,
    tensor_count: usize,
    metadata_kv_count: usize,
    data_section_offset: u64,
}

/// CLI entrypoint for `flm export --format gguf --output <path>` (`L144.C.2`).
///
/// # Errors
/// Returns [`Error`] if resolving the model, serializing GGUF, or verification fails.
pub fn run_export_gguf(args: &ExportCliArgs, json_output: bool) -> Result<()> {
    let model_input = args
        .store_dir
        .as_deref()
        .or_else(|| args.conversation_id.as_deref().map(Path::new))
        .unwrap_or_else(|| Path::new("."));
    let resolved_model_dir = resolve_model_dir(model_input);
    let default_output = resolved_model_dir.join("model.gguf");
    let output_path = args.output.as_deref().unwrap_or(&default_output);

    let receipt = export_model_dir_to_gguf(&resolved_model_dir, output_path, None)?;
    let verified_model = verify_gguf_import(output_path)?;
    tracing::trace!(?verified_model, "verified exported GGUF import");

    if json_output {
        crate::out_json!(&ExportGgufReportJson {
            status: STATUS_SUCCESS,
            format: EXPORT_FORMAT_GGUF,
            output_path: output_path.display().to_string(),
            total_bytes: receipt.total_bytes,
            tensor_count: receipt.tensor_count,
            metadata_kv_count: receipt.metadata_kv_count,
            data_section_offset: receipt.data_section_offset,
        });
    } else {
        crate::out_println!(
            "Successfully exported GGUF v3 model to {} ({} bytes, {} tensors)",
            output_path.display(),
            receipt.total_bytes,
            receipt.tensor_count
        );
    }
    Ok(())
}

/// Export a model directory to a GGUF v3 file on disk (`L144.C.2`).
///
/// # Errors
/// Returns [`Error`] if configuration, safetensors, or GGUF writing fails.
pub fn export_model_dir_to_gguf(
    model_dir: &Path,
    output_path: &Path,
    explicit_arch: Option<&str>,
) -> Result<GgufWriterReceipt> {
    let mut options = ExportGgufOptions::default();
    if let Some(arch) = explicit_arch {
        options.explicit_arch = Some(arch.to_owned());
    }
    export_model_dir_to_gguf_with_options(model_dir, output_path, &options)
}

/// Export a model directory to GGUF with custom alignment and options (`L144.C.2`).
///
/// # Errors
/// Returns [`Error`] if reading files, building metadata, or writing GGUF fails.
pub fn export_model_dir_to_gguf_with_options(
    model_dir: &Path,
    output_path: &Path,
    options: &ExportGgufOptions,
) -> Result<GgufWriterReceipt> {
    if model_dir.is_file()
        && model_dir
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return export_from_existing_gguf_file(model_dir, output_path, options);
    }

    let config_path = model_dir.join("config.json");
    if !config_path.exists() {
        return Err(Error::Config(format!(
            "Missing config.json in model directory {}",
            model_dir.display()
        )));
    }

    let config_bytes = std::fs::read(&config_path)?;
    let config_json: serde_json::Value =
        serde_json::from_slice(&config_bytes).map_err(Error::Json)?;

    let adapter = if let Some(ref arch_name) = options.explicit_arch {
        match ArchRegistry::resolve_gguf(arch_name) {
            Ok(a) => a,
            Err(gguf_err) => {
                tracing::debug!(error = %gguf_err, arch = %arch_name, "GGUF architecture resolution failed; attempting fallback resolution");
                ArchRegistry::resolve(Some(arch_name.as_str()), &config_json)
                    .map_err(|e| Error::Config(e.to_string()))?
            }
        }
    } else {
        ArchRegistry::resolve(None, &config_json).map_err(|e| Error::Config(e.to_string()))?
    };

    let primary_gguf_name =
        ArchRegistry::gguf_arch_for_id(adapter.id()).unwrap_or_else(|| adapter.id().0);
    let spec = adapter
        .spec(&config_json)
        .map_err(|e| Error::Config(e.to_string()))?;
    let namer = adapter.namer();

    let weights_path = find_safetensors_path(model_dir)?;
    let st = SafeTensors::open(&weights_path)?;

    let mut writer = GgufWriter::new()
        .with_alignment(options.alignment)
        .with_unaligned_tensor_padding(options.without_alignment_padding);

    let dims = populate_gguf_architecture_metadata(
        &mut writer,
        primary_gguf_name,
        &spec,
        options.alignment,
    )?;
    populate_gguf_tokenizer_metadata(
        &mut writer,
        model_dir,
        primary_gguf_name,
        spec.dims.vocab_size,
    );
    append_gguf_layer_tensors(&mut writer, &st, namer, &spec, &dims)?;

    writer.write_to_file(output_path)
}

#[derive(Debug, Clone, Copy)]
struct GgufExportDerivedDims {
    head_count: usize,
    head_count_kv: usize,
    head_dim: usize,
    intermediate_size: usize,
}

fn f64_to_f32_or_default(val: f64, default: f32) -> f32 {
    if !val.is_finite() {
        return default;
    }
    match format!("{val:.9e}").parse::<f32>() {
        Ok(parsed) if parsed.is_finite() => parsed,
        Ok(_) => default,
        Err(err) => {
            tracing::debug!(error = %err, val, "Failed to parse formatted f64 as f32; using default");
            default
        }
    }
}

fn populate_gguf_architecture_metadata(
    writer: &mut GgufWriter,
    primary_gguf_name: &str,
    spec: &flm_common::ModelSpec,
    alignment: usize,
) -> Result<GgufExportDerivedDims> {
    let (head_count, head_count_kv, head_dim) = if let Some(attn) = spec.attn_cfgs.first() {
        match attn {
            flm_common::AttentionSpec::Gqa(g) => (g.q_heads.get(), g.kv_heads.get(), g.head_dim),
            flm_common::AttentionSpec::Mla(m) => (m.q_lora_rank, m.kv_lora_rank, m.v_head_dim),
            flm_common::AttentionSpec::Kda(k) => (k.num_heads.get(), k.num_heads.get(), k.head_dim),
            flm_common::AttentionSpec::Mamba2(m2) => {
                (m2.num_heads.get(), m2.num_heads.get(), m2.head_dim)
            }
            flm_common::AttentionSpec::Rwkv7(r) => {
                (r.num_heads.get(), r.num_heads.get(), r.head_dim)
            }
        }
    } else {
        (
            spec.dims.hidden_size.div_euclid(32),
            spec.dims.hidden_size.div_euclid(32),
            32,
        )
    };

    let intermediate_size = if let Some(mlp) = spec.mlp_cfgs.first() {
        match mlp {
            flm_common::MlpSpec::Dense(d) => d.intermediate,
            flm_common::MlpSpec::Moe(m) => m.intermediate,
        }
    } else {
        spec.dims.hidden_size * 4
    };

    writer.add_string("general.architecture", primary_gguf_name);
    for (suffix, label, val) in [
        ("block_count", "block_count", spec.dims.num_hidden_layers),
        (
            "context_length",
            "context_length",
            spec.dims.max_position_embeddings,
        ),
        (
            "embedding_length",
            "embedding_length",
            spec.dims.hidden_size,
        ),
        (
            "feed_forward_length",
            "feed_forward_length",
            intermediate_size,
        ),
        ("attention.head_count", "head_count", head_count),
        ("attention.head_count_kv", "head_count_kv", head_count_kv),
        ("attention.key_length", "head_dim", head_dim),
    ] {
        let v = u32::try_from(val).map_err(|e| Error::Tensor(format!("{label} overflow: {e}")))?;
        writer.add_u32(format!("{primary_gguf_name}.{suffix}"), v);
    }
    let rms_eps = f64_to_f32_or_default(spec.norm.eps.max(0.0), 1e-5_f32);
    let rope_theta = f64_to_f32_or_default(spec.rope.theta.max(0.0), 10_000.0_f32);
    writer.add_f32(
        format!("{primary_gguf_name}.attention.layer_norm_rms_epsilon"),
        rms_eps,
    );
    writer.add_f32(format!("{primary_gguf_name}.rope.freq_base"), rope_theta);
    writer.add_u32(
        "general.vocab_size",
        u32::try_from(spec.dims.vocab_size)
            .map_err(|e| Error::Tensor(format!("vocab_size overflow: {e}")))?,
    );
    writer.add_u32(
        format!("{primary_gguf_name}.tie_word_embeddings"),
        u32::from(spec.dims.tie_word_embeddings),
    );
    writer.add_u32(
        "general.alignment",
        u32::try_from(alignment).map_err(|e| Error::Tensor(format!("alignment overflow: {e}")))?,
    );

    Ok(GgufExportDerivedDims {
        head_count,
        head_count_kv,
        head_dim,
        intermediate_size,
    })
}

fn populate_gguf_tokenizer_metadata(
    writer: &mut GgufWriter,
    model_dir: &Path,
    primary_gguf_name: &str,
    vocab_size: usize,
) {
    let tok_json_path = model_dir.join("tokenizer.json");
    let tokens = if tok_json_path.exists() {
        match std::fs::read(&tok_json_path) {
            Ok(bytes) => extract_tokens_from_tokenizer_json(&bytes, vocab_size),
            Err(err) => {
                tracing::debug!(error = %err, "reading tokenizer.json failed; synthesizing tokens");
                synthesize_tokens(vocab_size)
            }
        }
    } else {
        synthesize_tokens(vocab_size)
    };
    writer.add_string("tokenizer.ggml.model", primary_gguf_name);
    writer.add_string_array("tokenizer.ggml.tokens", tokens);

    let tok_cfg_path = model_dir.join("tokenizer_config.json");
    let chat_template = if tok_cfg_path.exists() {
        match std::fs::read(&tok_cfg_path) {
            Ok(bytes) => extract_chat_template_from_config(&bytes),
            Err(err) => {
                tracing::debug!(error = %err, "reading tokenizer_config.json failed; using default template");
                "{{ messages }}".to_owned()
            }
        }
    } else {
        "{{ messages }}".to_owned()
    };
    writer.add_string("tokenizer.chat_template", chat_template);
}

fn append_gguf_layer_tensors(
    writer: &mut GgufWriter,
    st: &SafeTensors,
    namer: &dyn flm_model::TensorNamer,
    spec: &flm_common::ModelSpec,
    dims: &GgufExportDerivedDims,
) -> Result<()> {
    let h_u64 = u64::try_from(spec.dims.hidden_size)
        .map_err(|e| Error::Tensor(format!("hidden_size u64 overflow: {e}")))?;
    let v_u64 = u64::try_from(spec.dims.vocab_size)
        .map_err(|e| Error::Tensor(format!("vocab_size u64 overflow: {e}")))?;
    let q_dim_u64 = u64::try_from(dims.head_count * dims.head_dim)
        .map_err(|e| Error::Tensor(format!("q_dim u64 overflow: {e}")))?;
    let kv_dim_u64 = u64::try_from(dims.head_count_kv * dims.head_dim)
        .map_err(|e| Error::Tensor(format!("kv_dim u64 overflow: {e}")))?;
    let inter_u64 = u64::try_from(dims.intermediate_size)
        .map_err(|e| Error::Tensor(format!("intermediate_size u64 overflow: {e}")))?;

    let mut role_mappings: Vec<(TensorRole, Vec<u64>)> = vec![
        (TensorRole::TokenEmbedding, vec![h_u64, v_u64]),
        (TensorRole::FinalNorm, vec![h_u64]),
        (TensorRole::LmHead, vec![h_u64, v_u64]),
    ];

    for l in 0..spec.dims.num_hidden_layers {
        role_mappings.push((TensorRole::LayerInputNorm(l), vec![h_u64]));
        role_mappings.push((TensorRole::LayerPostAttentionNorm(l), vec![h_u64]));
        role_mappings.push((TensorRole::GqaQProj(l), vec![h_u64, q_dim_u64]));
        role_mappings.push((TensorRole::GqaKProj(l), vec![h_u64, kv_dim_u64]));
        role_mappings.push((TensorRole::GqaVProj(l), vec![h_u64, kv_dim_u64]));
        role_mappings.push((TensorRole::GqaOProj(l), vec![q_dim_u64, h_u64]));
        role_mappings.push((TensorRole::DenseGateProj(l), vec![h_u64, inter_u64]));
        role_mappings.push((TensorRole::DenseUpProj(l), vec![h_u64, inter_u64]));
        role_mappings.push((TensorRole::DenseDownProj(l), vec![inter_u64, h_u64]));
    }

    for (role, gguf_dims) in role_mappings {
        let st_name = namer.name(role, WeightPart::Weight);
        let gguf_name = namer.gguf_name(role, WeightPart::Weight);
        if let (Some(sn), Some(gn)) = (st_name, gguf_name) {
            if let Some(info) = st.tensor_info(&sn.0) {
                let raw = st.tensor_bytes(&sn.0)?;
                let ggml_type = match info.dtype {
                    DType::BF16 => GgufTensorType::BF16,
                    DType::F16 => GgufTensorType::F16,
                    DType::F32 => GgufTensorType::F32,
                    DType::U8 => GgufTensorType::Q8_0,
                    other => {
                        return Err(Error::Tensor(format!(
                            "Unsupported tensor dtype {other:?} for GGUF export in tensor '{}'",
                            sn.0
                        )));
                    }
                };
                writer.add_tensor(gn.0, gguf_dims, ggml_type, raw.to_vec());
            } else if role != TensorRole::LmHead || !spec.dims.tie_word_embeddings {
                tracing::debug!(name = %sn.0, "Optional tensor not present in safetensors store; skipping");
            }
        }
    }
    Ok(())
}

/// Export an existing GGUF file to a new GGUF file (`L144.C.2`).
fn export_from_existing_gguf_file(
    input_path: &Path,
    output_path: &Path,
    options: &ExportGgufOptions,
) -> Result<GgufWriterReceipt> {
    let store = GgufMappedStore::open(input_path)?;
    let mut writer = GgufWriter::new()
        .with_alignment(options.alignment)
        .with_unaligned_tensor_padding(options.without_alignment_padding);

    for (k, v) in store.metadata() {
        writer.add_metadata(k.clone(), v.clone());
    }

    for (name, desc) in store.tensors() {
        let payload = store.tensor_bytes(name)?.to_vec();
        writer.add_tensor(
            name.clone(),
            desc.dimensions.clone(),
            desc.ggml_type,
            payload,
        );
    }

    writer.write_to_file(output_path)
}

/// Export an in-memory [`Model`] to GGUF format on disk (`L144.C.2`).
///
/// # Errors
/// Returns [`Error`] if model serialization fails.
pub fn export_model_to_gguf(model: &Model, output_path: &Path) -> Result<GgufWriterReceipt> {
    if let Some(ref model_dir) = model.model_dir {
        export_model_dir_to_gguf(model_dir, output_path, None)
    } else {
        Err(Error::Config(
            "Model has no model_dir associated with it for weights extraction".to_owned(),
        ))
    }
}

/// Verify a written GGUF file by checking alignment and loading through `L144.A.1` (`L144.C.2`).
///
/// # Errors
/// Returns [`Error::Tensor`] if tensor offsets are unaligned or model loading fails.
pub fn verify_gguf_import(path: &Path) -> Result<Model> {
    let store = Arc::new(GgufMappedStore::open(path)?);
    verify_gguf_tensor_alignment(&store)?;
    let device: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    load_model_from_gguf_file(device, path, None)
}

fn find_safetensors_path(model_dir: &Path) -> Result<PathBuf> {
    let p = model_dir.join("model.safetensors");
    if p.exists() {
        return Ok(p);
    }
    let idx = model_dir.join("model.safetensors.index.json");
    if idx.exists() {
        return Ok(idx);
    }
    match std::fs::read_dir(model_dir) {
        Ok(entries) => {
            for entry in entries.flatten() {
                let candidate = entry.path();
                if candidate.is_file()
                    && candidate
                        .extension()
                        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
                {
                    return Ok(candidate);
                }
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, "directory read failed while searching for safetensors");
        }
    }
    Err(Error::Config(format!(
        "No .safetensors files found in {}",
        model_dir.display()
    )))
}

fn extract_tokens_from_tokenizer_json(bytes: &[u8], vocab_size: usize) -> Vec<String> {
    let val: serde_json::Value = match serde_json::from_slice(bytes) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, "Failed to parse tokenizer.json as json");
            return synthesize_tokens(vocab_size);
        }
    };
    if let Some(vocab_map) = val
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(|v| v.as_object())
    {
        let mut entries: Vec<(usize, String)> = Vec::with_capacity(vocab_map.len());
        for (token, id_val) in vocab_map {
            if let Some(id) = id_val.as_u64() {
                match usize::try_from(id) {
                    Ok(id_usize) => entries.push((id_usize, token.clone())),
                    Err(err) => {
                        tracing::debug!(error = %err, id, "Token id overflowed usize");
                    }
                }
            }
        }
        entries.sort_by_key(|&(id, _)| id);
        if let Some(&(max_id, _)) = entries.last() {
            let mut tokens: Vec<String> =
                (0..=max_id).map(|idx| format!("<unused_{idx}>")).collect();
            for (id, token) in entries {
                if let Some(slot) = tokens.get_mut(id) {
                    *slot = token;
                }
            }
            while tokens.len() < vocab_size {
                tokens.push(format!("<token_{}>", tokens.len()));
            }
            return tokens;
        }
    }
    synthesize_tokens(vocab_size)
}

fn synthesize_tokens(vocab_size: usize) -> Vec<String> {
    (0..vocab_size).map(|i| format!("<token_{i}>")).collect()
}

fn extract_chat_template_from_config(bytes: &[u8]) -> String {
    let val: serde_json::Value = match serde_json::from_slice(bytes) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, "Failed to parse tokenizer_config.json");
            return "{{ messages }}".to_owned();
        }
    };
    if let Some(tmpl) = val.get("chat_template").and_then(|t| t.as_str()) {
        return tmpl.to_owned();
    }
    "{{ messages }}".to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_tokens_from_tokenizer_json_preserves_gap_ids() {
        let raw_json = br#"{
            "model": {
                "vocab": {
                    "<bos>": 0,
                    "hello": 3,
                    "world": 5
                }
            }
        }"#;
        let tokens = extract_tokens_from_tokenizer_json(raw_json, 6);
        assert_eq!(
            tokens,
            vec![
                "<bos>".to_owned(),
                "<unused_1>".to_owned(),
                "<unused_2>".to_owned(),
                "hello".to_owned(),
                "<unused_4>".to_owned(),
                "world".to_owned(),
            ]
        );
    }
}
