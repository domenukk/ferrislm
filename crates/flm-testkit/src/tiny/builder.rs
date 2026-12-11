//! Generic synthetic checkpoint builder producing tiny, valid safetensors models.

use std::{
    collections::BTreeMap,
    fs::File,
    io::Write,
    path::{Path, PathBuf},
};

use flm_common::{DType, QuantScheme};
use serde::Serialize;

/// Width of a packed 4-bit nibbles word (8 nibbles in u32).
pub const NIBBLES_PER_U32: usize = 8;
/// Byte size of a `u32` word.
pub const BYTES_PER_U32: usize = 4;
/// Byte size of a `bf16` or `f16` word.
pub const BYTES_PER_BF16: usize = 2;

/// Specification of a single tensor to be serialized into a synthetic safetensors archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntheticTensor {
    /// Exact safetensors tensor name.
    pub name: String,
    /// Data type.
    pub dtype: DType,
    /// Tensor dimension shape.
    pub shape: Vec<usize>,
}

impl SyntheticTensor {
    /// Create a new synthetic tensor descriptor.
    #[must_use]
    pub fn new(name: impl Into<String>, dtype: DType, shape: impl Into<Vec<usize>>) -> Self {
        Self {
            name: name.into(),
            dtype,
            shape: shape.into(),
        }
    }
}

/// Helper for packing row columns according to 4-bit quantization.
#[must_use]
pub const fn packed_cols(dim: usize) -> usize {
    dim.div_euclid(NIBBLES_PER_U32)
}

/// Helper for computing quantization group blocks along a dimension.
#[must_use]
pub const fn quant_blocks(dim: usize, group_size: usize) -> usize {
    if group_size == 0 {
        dim
    } else {
        dim.div_euclid(group_size)
    }
}

fn push_affine_proj(
    tensors: &mut Vec<SyntheticTensor>,
    prefix: &str,
    weight_shape: Vec<usize>,
    scale_shape: Vec<usize>,
) {
    tensors.push(SyntheticTensor::new(
        format!("{prefix}.weight"),
        DType::U32,
        weight_shape,
    ));
    tensors.push(SyntheticTensor::new(
        format!("{prefix}.scales"),
        DType::BF16,
        scale_shape.clone(),
    ));
    tensors.push(SyntheticTensor::new(
        format!("{prefix}.biases"),
        DType::BF16,
        scale_shape,
    ));
}

/// Appends linear projection tensors for an unquantized or quantized matrix.
pub fn push_linear_proj(
    tensors: &mut Vec<SyntheticTensor>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    quant: &QuantScheme,
) {
    match *quant {
        QuantScheme::Plain { dtype } => {
            tensors.push(SyntheticTensor::new(
                format!("{prefix}.weight"),
                dtype,
                vec![out_dim, in_dim],
            ));
        }
        QuantScheme::Affine4Bit { group_size } | QuantScheme::Awq4 { group_size } => {
            push_affine_proj(
                tensors,
                prefix,
                vec![out_dim, packed_cols(in_dim)],
                vec![out_dim, quant_blocks(in_dim, group_size)],
            );
        }
        QuantScheme::Affine8Bit { group_size } => {
            push_affine_proj(
                tensors,
                prefix,
                vec![out_dim, in_dim.div_ceil(4)],
                vec![out_dim, quant_blocks(in_dim, group_size)],
            );
        }
        QuantScheme::Gptq4 {
            group_size,
            act_order,
        } => {
            push_affine_proj(
                tensors,
                prefix,
                vec![out_dim, packed_cols(in_dim)],
                vec![out_dim, quant_blocks(in_dim, group_size)],
            );
            if act_order {
                tensors.push(SyntheticTensor::new(
                    format!("{prefix}.g_idx"),
                    DType::I32,
                    vec![in_dim],
                ));
            }
        }
        QuantScheme::Mxfp4 => {
            tensors.push(SyntheticTensor::new(
                format!("{prefix}.weight"),
                DType::U8,
                vec![out_dim, in_dim.div_ceil(2)],
            ));
            tensors.push(SyntheticTensor::new(
                format!("{prefix}.scales"),
                DType::U8,
                vec![out_dim, in_dim.div_ceil(32)],
            ));
        }
        QuantScheme::Fp8E4m3 { block_size } => {
            let bs = if block_size == 0 { 1 } else { block_size };
            tensors.push(SyntheticTensor::new(
                format!("{prefix}.weight"),
                DType::U8,
                vec![out_dim, in_dim],
            ));
            tensors.push(SyntheticTensor::new(
                format!("{prefix}.scales"),
                DType::F32,
                vec![out_dim, in_dim.div_ceil(bs)],
            ));
        }
        QuantScheme::Q4K
        | QuantScheme::Iq4Nl
        | QuantScheme::Q6K
        | QuantScheme::Q5K
        | QuantScheme::Q3K
        | QuantScheme::Q2K
        | QuantScheme::Iq4Xs => {
            tensors.push(SyntheticTensor::new(
                format!("{prefix}.weight"),
                DType::U8,
                vec![out_dim, quant.row_bytes(in_dim)],
            ));
        }
    }
}

/// Appends stacked expert projection tensors for `ExpertLayout::Stacked`.
pub fn push_stacked_expert_proj(
    tensors: &mut Vec<SyntheticTensor>,
    prefix: &str,
    n_experts: usize,
    out_dim: usize,
    in_dim: usize,
    quant: &QuantScheme,
) {
    match *quant {
        QuantScheme::Plain { dtype } => {
            tensors.push(SyntheticTensor::new(
                format!("{prefix}.weight"),
                dtype,
                vec![n_experts, out_dim, in_dim],
            ));
        }
        QuantScheme::Affine4Bit { group_size } | QuantScheme::Awq4 { group_size } => {
            push_affine_proj(
                tensors,
                prefix,
                vec![n_experts, out_dim, packed_cols(in_dim)],
                vec![n_experts, out_dim, quant_blocks(in_dim, group_size)],
            );
        }
        QuantScheme::Affine8Bit { group_size } => {
            push_affine_proj(
                tensors,
                prefix,
                vec![n_experts, out_dim, in_dim.div_ceil(4)],
                vec![n_experts, out_dim, quant_blocks(in_dim, group_size)],
            );
        }
        QuantScheme::Gptq4 {
            group_size,
            act_order,
        } => {
            push_affine_proj(
                tensors,
                prefix,
                vec![n_experts, out_dim, packed_cols(in_dim)],
                vec![n_experts, out_dim, quant_blocks(in_dim, group_size)],
            );
            if act_order {
                tensors.push(SyntheticTensor::new(
                    format!("{prefix}.g_idx"),
                    DType::I32,
                    vec![n_experts, in_dim],
                ));
            }
        }
        QuantScheme::Mxfp4 => {
            tensors.push(SyntheticTensor::new(
                format!("{prefix}.weight"),
                DType::U8,
                vec![n_experts, out_dim, in_dim.div_ceil(2)],
            ));
            tensors.push(SyntheticTensor::new(
                format!("{prefix}.scales"),
                DType::U8,
                vec![n_experts, out_dim, in_dim.div_ceil(32)],
            ));
        }
        QuantScheme::Fp8E4m3 { block_size } => {
            let bs = if block_size == 0 { 1 } else { block_size };
            tensors.push(SyntheticTensor::new(
                format!("{prefix}.weight"),
                DType::U8,
                vec![n_experts, out_dim, in_dim],
            ));
            tensors.push(SyntheticTensor::new(
                format!("{prefix}.scales"),
                DType::F32,
                vec![n_experts, out_dim, in_dim.div_ceil(bs)],
            ));
        }
        QuantScheme::Q4K
        | QuantScheme::Iq4Nl
        | QuantScheme::Q6K
        | QuantScheme::Q5K
        | QuantScheme::Q3K
        | QuantScheme::Q2K
        | QuantScheme::Iq4Xs => {
            tensors.push(SyntheticTensor::new(
                format!("{prefix}.weight"),
                DType::U8,
                vec![n_experts, out_dim, quant.row_bytes(in_dim)],
            ));
        }
    }
}

fn populate_synthetic_tensor_slice(tensor: &SyntheticTensor, slice: &mut [u8]) {
    if tensor.name.ends_with(".norm.weight")
        || tensor.name.ends_with("_norm.weight")
        || tensor.name.ends_with(".layernorm.weight")
        || tensor.name.ends_with("word_embeddings.biases")
        || tensor.name.ends_with("embed_tokens.biases")
    {
        if tensor.dtype == DType::BF16 {
            let unity = half::bf16::from_f32(1.0).to_le_bytes();
            for chunk in slice.as_chunks_mut::<2>().0 {
                chunk.copy_from_slice(&unity);
            }
        } else if tensor.dtype == DType::F32 {
            let unity = 1.0f32.to_le_bytes();
            for chunk in slice.as_chunks_mut::<4>().0 {
                chunk.copy_from_slice(&unity);
            }
        }
    } else if tensor.name.ends_with("lm_head.biases") {
        if tensor.dtype == DType::BF16 {
            if let Some(target) = slice.get_mut(0..2) {
                target.copy_from_slice(&half::bf16::from_f32(1.0).to_le_bytes());
            }
            if let Some(target) = slice.get_mut(10..12) {
                target.copy_from_slice(&half::bf16::from_f32(0.5).to_le_bytes());
            }
        } else if tensor.dtype == DType::F32 {
            if let Some(target) = slice.get_mut(0..4) {
                target.copy_from_slice(&1.0f32.to_le_bytes());
            }
            if let Some(target) = slice.get_mut(20..24) {
                target.copy_from_slice(&0.5f32.to_le_bytes());
            }
        }
    } else if tensor.name.ends_with("lm_head.weight") && tensor.dtype == DType::BF16 {
        if let Some(target) = slice.get_mut(0..2) {
            target.copy_from_slice(&half::bf16::from_f32(1.0).to_le_bytes());
        }
        if let Some(target) = slice.get_mut(10..12) {
            target.copy_from_slice(&half::bf16::from_f32(0.5).to_le_bytes());
        }
    }
}

#[derive(Serialize)]
struct SyntheticHeaderMetadata {
    format: &'static str,
    model_type: &'static str,
}

#[derive(Serialize)]
struct SyntheticTensorHeaderEntry<'a> {
    dtype: &'static str,
    shape: &'a [usize],
    data_offsets: [usize; 2],
}

#[derive(Serialize)]
#[serde(untagged)]
enum SyntheticHeaderEntry<'a> {
    Metadata(SyntheticHeaderMetadata),
    Tensor(SyntheticTensorHeaderEntry<'a>),
}

#[derive(Serialize)]
struct SyntheticGenerationConfig {
    eos_token_id: usize,
    max_new_tokens: usize,
    temperature: f64,
    top_k: usize,
    top_p: f64,
}

#[derive(Serialize)]
struct SyntheticTokenizerConfig {
    bos_token: &'static str,
    eos_token: &'static str,
    unk_token: &'static str,
    chat_template: &'static str,
}

#[derive(Serialize)]
struct SyntheticBpeModelJson {
    #[serde(rename = "type")]
    model_type: &'static str,
    vocab: BTreeMap<&'static str, u32>,
    merges: Vec<&'static str>,
}

#[derive(Serialize)]
struct SyntheticTokenizerJson {
    version: &'static str,
    model: SyntheticBpeModelJson,
}

/// Builds raw little-endian safetensors byte payload from list of synthetic tensors.
#[must_use]
pub fn build_safetensors_bytes(tensors: &[SyntheticTensor]) -> Vec<u8> {
    let mut header: BTreeMap<String, SyntheticHeaderEntry<'_>> = BTreeMap::new();
    header.insert(
        "__metadata__".to_owned(),
        SyntheticHeaderEntry::Metadata(SyntheticHeaderMetadata {
            format: "pt",
            model_type: "flm-tiny",
        }),
    );

    let mut current_offset = 0usize;
    let mut total_payload_bytes = 0usize;

    for tensor in tensors {
        let numel: usize = tensor.shape.iter().product();
        let byte_size = numel.saturating_mul(tensor.dtype.size_bytes());
        let start = current_offset;
        let end = current_offset.saturating_add(byte_size);
        let dtype_str = tensor.dtype.as_safetensors_str();

        header.insert(
            tensor.name.clone(),
            SyntheticHeaderEntry::Tensor(SyntheticTensorHeaderEntry {
                dtype: dtype_str,
                shape: &tensor.shape,
                data_offsets: [start, end],
            }),
        );
        current_offset = end;
        total_payload_bytes = total_payload_bytes.saturating_add(byte_size);
    }

    let header_json = serde_json::to_string(&header).unwrap_or_else(|err| {
        tracing::error!(error = %err, "Failed serializing synthetic header to JSON");
        "{}".to_owned()
    });
    let header_bytes = header_json.as_bytes();
    let header_len = header_bytes.len() as u64;

    let mut out = Vec::with_capacity(8 + header_bytes.len() + total_payload_bytes);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(header_bytes);

    let payload_start = out.len();
    out.resize(payload_start + total_payload_bytes, 0u8);

    let mut current_offset = 0usize;
    for tensor in tensors {
        let numel: usize = tensor.shape.iter().product();
        let byte_size = numel.saturating_mul(tensor.dtype.size_bytes());
        let slice_start = payload_start + current_offset;
        let slice_end = slice_start + byte_size;
        if let Some(slice) = out.get_mut(slice_start..slice_end) {
            populate_synthetic_tensor_slice(tensor, slice);
        }
        current_offset = current_offset.saturating_add(byte_size);
    }

    out
}

/// Writes all synthetic model checkpoint files into the specified directory.
///
/// # Errors
/// Returns `std::io::Error` if creating directories or writing files fails.
pub fn write_synthetic_checkpoint(
    dir: &Path,
    config_json: &str,
    tensors: &[SyntheticTensor],
) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;

    let config_path = dir.join("config.json");
    let mut config_file = File::create(&config_path)?;
    config_file.write_all(config_json.as_bytes())?;

    let gen_config_path = dir.join("generation_config.json");
    let gen_config = SyntheticGenerationConfig {
        eos_token_id: 2,
        max_new_tokens: 16,
        temperature: 0.7,
        top_k: 20,
        top_p: 0.95,
    };
    let mut gen_file = File::create(&gen_config_path)?;
    gen_file.write_all(serde_json::to_string_pretty(&gen_config)?.as_bytes())?;

    let tok_config_path = dir.join("tokenizer_config.json");
    let tok_config = SyntheticTokenizerConfig {
        bos_token: "<s>",
        eos_token: "</s>",
        unk_token: "<unk>",
        chat_template: "{% for message in messages %}<role>{{ message['role'] }}</role>{{ message['content'] }}<|role_end|>{% endfor %}",
    };
    let mut tok_config_file = File::create(&tok_config_path)?;
    tok_config_file.write_all(serde_json::to_string_pretty(&tok_config)?.as_bytes())?;

    let tok_path = dir.join("tokenizer.json");
    let tok_json = SyntheticTokenizerJson {
        version: "1.0",
        model: SyntheticBpeModelJson {
            model_type: "BPE",
            vocab: BTreeMap::from([
                ("<unk>", 0),
                ("<s>", 1),
                ("</s>", 2),
                ("hello", 3),
                ("world", 4),
            ]),
            merges: Vec::new(),
        },
    };
    let mut tok_file = File::create(&tok_path)?;
    tok_file.write_all(serde_json::to_string_pretty(&tok_json)?.as_bytes())?;

    let model_path = dir.join("model.safetensors");
    let bytes = build_safetensors_bytes(tensors);
    let mut model_file = File::create(&model_path)?;
    model_file.write_all(&bytes)?;

    Ok(dir.to_path_buf())
}
