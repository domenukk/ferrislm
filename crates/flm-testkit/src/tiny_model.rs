//! Synthetic tiny model generator for fast CI and integration testing.

use std::{
    collections::BTreeMap,
    fs::File,
    io::Write,
    path::{Path, PathBuf},
};

use flm_common::RawConfig;
use serde::Serialize;

/// Maximum allowed row dimension for kernel parity, quantization, and gradient-check test tensors (`docs/design/training_and_quant.md` §2.5, `L74.0.4`).
pub const MAX_TEST_ROWS: usize = 256;

/// Maximum allowed column dimension for kernel parity, quantization, and gradient-check test tensors (`docs/design/training_and_quant.md` §2.5, `L74.0.4`).
pub const MAX_TEST_COLS: usize = 256;

/// Maximum allowed single-buffer byte allocation (`4 MiB`) in unit and parity tests (`docs/design/training_and_quant.md` §2.5, `L74.0.4`).
pub const MAX_TEST_BUFFER_BYTES: usize = 4 * 1024 * 1024;

/// Verify that a 2D test tensor shape `(rows, cols)` with element byte width `elem_bytes` obeys
/// [`MAX_TEST_ROWS`], [`MAX_TEST_COLS`], and [`MAX_TEST_BUFFER_BYTES`].
#[must_use]
pub const fn is_within_test_bounds(rows: usize, cols: usize, elem_bytes: usize) -> bool {
    if rows > MAX_TEST_ROWS || cols > MAX_TEST_COLS {
        return false;
    }
    let Some(elems) = rows.checked_mul(cols) else {
        return false;
    };
    let Some(bytes) = elems.checked_mul(elem_bytes) else {
        return false;
    };
    bytes <= MAX_TEST_BUFFER_BYTES
}

/// Specification for generating a synthetic tiny model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TinyModelSpec {
    /// Number of layers (typically 2 for fast CI tests).
    pub num_layers: usize,
    /// Number of experts per `MoE` layer (128).
    pub num_experts: usize,
    /// Hidden dimension (e.g. 64).
    pub hidden_size: usize,
    /// Intermediate dimension (e.g. 128).
    pub intermediate_size: usize,
    /// Group size for 4-bit affine quantization (64).
    pub group_size: usize,
    /// Vocabulary size (e.g. 256).
    pub vocab_size: usize,
}

impl Default for TinyModelSpec {
    fn default() -> Self {
        Self {
            num_layers: 2,
            num_experts: 128,
            hidden_size: 64,
            intermediate_size: 128,
            group_size: 64,
            vocab_size: 256,
        }
    }
}

const DTYPE_U32: &str = "U32";
const DTYPE_BF16: &str = "BF16";
const TENSOR_METADATA: &str = "__metadata__";
const TENSOR_WORD_EMBEDDINGS_WEIGHT: &str = "model.word_embeddings.weight";
const TENSOR_WORD_EMBEDDINGS_SCALES: &str = "model.word_embeddings.scales";
const TENSOR_WORD_EMBEDDINGS_BIASES: &str = "model.word_embeddings.biases";
const TENSOR_NORM_WEIGHT: &str = "model.norm.weight";
const TENSOR_LM_HEAD_WEIGHT: &str = "lm_head.weight";
const TENSOR_LM_HEAD_SCALES: &str = "lm_head.scales";
const TENSOR_LM_HEAD_BIASES: &str = "lm_head.biases";

/// Suffix of the packed 4-bit weight tensor of a quantized matrix.
const SUFFIX_WEIGHT: &str = "weight";
/// Suffix of the per-group scale tensor of a quantized matrix.
const SUFFIX_SCALES: &str = "scales";
/// Suffix of the per-group bias tensor of a quantized matrix.
const SUFFIX_BIASES: &str = "biases";

/// Nibbles packed into one `u32` word by the 4-bit affine layout.
const NIBBLES_PER_U32: usize = 8;
/// Width of a packed weight word.
const BYTES_PER_U32: usize = 4;
/// Width of a `bf16` scale or bias element.
const BYTES_PER_BF16: usize = 2;

/// One synthetic tensor: name, safetensors dtype tag, shape, and payload byte count.
type TensorSpec = (String, &'static str, Vec<usize>, usize);

/// Shape of one 4-bit affine-quantized matrix in the synthetic checkpoint.
///
/// Owning the arithmetic here is what keeps the declared shape and the reserved byte
/// count in agreement: a safetensors header whose `data_offsets` disagree with its
/// `shape` produces a checkpoint that parses and then reads the wrong bytes.
#[derive(Debug, Clone, Copy)]
struct QuantProjection {
    /// Output rows of the matrix.
    rows: usize,
    /// Input columns, packed [`NIBBLES_PER_U32`] to a word.
    cols: usize,
    /// Quantization group size along the column axis.
    group: usize,
    /// Number of experts stacked into one bundle, or `None` for a single matrix.
    experts: Option<usize>,
}

impl QuantProjection {
    /// Columns after nibble packing. Exact: tiny-model dimensions are multiples of 8.
    const fn packed_cols(self) -> usize {
        self.cols.div_euclid(NIBBLES_PER_U32)
    }

    /// Columns after grouping. Exact: tiny-model dimensions are multiples of `group`.
    const fn group_cols(self) -> usize {
        let g = if self.group == 0 { 1 } else { self.group };
        self.cols.div_euclid(g)
    }

    /// Leading expert dimension, or 1 when the matrix is not bundled.
    const fn stack(self) -> usize {
        match self.experts.as_ref() {
            Some(&n) => n,
            None => 1,
        }
    }

    /// Shape of the packed weight tensor, expert dimension first when bundled.
    fn weight_shape(self) -> Vec<usize> {
        self.shape_with(self.packed_cols())
    }

    /// Shape of the scale and bias tensors, expert dimension first when bundled.
    fn scale_shape(self) -> Vec<usize> {
        self.shape_with(self.group_cols())
    }

    fn shape_with(self, trailing: usize) -> Vec<usize> {
        self.experts.map_or_else(
            || vec![self.rows, trailing],
            |n| vec![n, self.rows, trailing],
        )
    }

    /// Payload bytes of the packed weight tensor.
    const fn weight_bytes(self) -> usize {
        self.stack()
            .saturating_mul(self.rows)
            .saturating_mul(self.packed_cols())
            .saturating_mul(BYTES_PER_U32)
    }

    /// Payload bytes of one of the scale or bias tensors.
    const fn scale_bytes(self) -> usize {
        self.stack()
            .saturating_mul(self.rows)
            .saturating_mul(self.group_cols())
            .saturating_mul(BYTES_PER_BF16)
    }
}

/// The three tensor names a 4-bit quantized matrix contributes to the checkpoint.
#[derive(Debug, Clone)]
struct QuantTensorNames {
    /// Name of the packed weight tensor.
    weight: String,
    /// Name of the per-group scale tensor.
    scales: String,
    /// Name of the per-group bias tensor.
    biases: String,
}

impl QuantTensorNames {
    /// `<prefix>.weight`, `<prefix>.scales`, `<prefix>.biases`.
    fn with_prefix(prefix: &str) -> Self {
        Self {
            weight: format!("{prefix}.{SUFFIX_WEIGHT}"),
            scales: format!("{prefix}.{SUFFIX_SCALES}"),
            biases: format!("{prefix}.{SUFFIX_BIASES}"),
        }
    }

    /// Names taken verbatim, for tensors whose full names are fixed constants.
    fn exact(weight: &str, scales: &str, biases: &str) -> Self {
        Self {
            weight: weight.to_owned(),
            scales: scales.to_owned(),
            biases: biases.to_owned(),
        }
    }
}

/// Appends the weight, scale and bias tensors of one quantized matrix, in that order.
fn push_quant_tensors(
    tensor_specs: &mut Vec<TensorSpec>,
    names: QuantTensorNames,
    proj: QuantProjection,
) {
    let scale_shape = proj.scale_shape();
    let scale_bytes = proj.scale_bytes();
    tensor_specs.push((
        names.weight,
        DTYPE_U32,
        proj.weight_shape(),
        proj.weight_bytes(),
    ));
    tensor_specs.push((names.scales, DTYPE_BF16, scale_shape.clone(), scale_bytes));
    tensor_specs.push((names.biases, DTYPE_BF16, scale_shape, scale_bytes));
}

impl TinyModelSpec {
    /// Generate a valid synthetic `RawConfig` instance.
    #[must_use]
    pub fn raw_config(&self) -> RawConfig {
        let json_str = self.config_json_string();
        RawConfig::from_slice(json_str.as_bytes()).unwrap_or_else(|err| {
            tracing::error!(error = %err, "Failed parsing synthetic RawConfig JSON");
            RawConfig {
                model_type: Some("bailing_moe_v3".to_owned()),
                architectures: vec!["BailingMoeForCausalLM".to_owned()],
                hidden_size: self.hidden_size,
                num_hidden_layers: self.num_layers,
                vocab_size: self.vocab_size,
                intermediate_size: Some(self.intermediate_size),
                num_attention_heads: 2,
                num_key_value_heads: Some(2),
                head_dim: Some(32),
                rms_norm_eps: Some(1e-5),
                max_position_embeddings: Some(512),
                tie_word_embeddings: false,
                hidden_act: Some("silu".to_owned()),
                raw: serde_json::Map::new(),
            }
        })
    }

    /// Generate the JSON string for `config.json`.
    #[must_use]
    pub fn config_json_string(&self) -> String {
        format!(
            r#"{{
  "architectures": ["BailingMoeForCausalLM"],
  "attention_dropout": 0.0,
  "dtype": "bfloat16",
  "embedding_dropout": 0.0,
  "eos_token_id": {},
  "first_k_dense_replace": 1,
  "group_norm_size": 1,
  "head_dim": 32,
  "hidden_act": "silu",
  "hidden_size": {},
  "initializer_range": 0.02,
  "intermediate_size": {},
  "kda_lower_bound": -5.0,
  "kda_safe_gate": false,
  "kv_lora_rank": 32,
  "layer_group_size": 2,
  "linear_silu": true,
  "max_position_embeddings": 512,
  "moe_intermediate_size": {},
  "moe_router_enable_expert_bias": true,
  "moe_shared_expert_intermediate_size": {},
  "n_group": 8,
  "no_kda_lora": false,
  "norm_topk_prob": false,
  "num_attention_heads": 2,
  "num_experts": {},
  "num_experts_per_tok": 8,
  "num_hidden_layers": {},
  "num_key_value_heads": 2,
  "num_shared_experts": 1,
  "output_dropout": 0.0,
  "pad_token_id": 0,
  "partial_rotary_factor": 0.5,
  "q_lora_rank": 32,
  "qk_head_dim": 32,
  "qk_nope_head_dim": 16,
  "qk_rope_head_dim": 16,
  "rms_norm_eps": 1e-5,
  "rope_interleave": true,
  "rope_theta": 10000.0,
  "rotary_dim": 16,
  "routed_scaling_factor": 2.5,
  "router_dtype": "bfloat16",
  "score_function": "sigmoid",
  "short_conv_kernel_size": 4,
  "tie_word_embeddings": false,
  "topk_group": 4,
  "topk_method": "group_limited_greedy",
  "up_proj_norm": false,
  "use_bias": false,
  "use_cache": false,
  "use_qk_norm": true,
  "v_head_dim": 32,
  "vocab_size": {},
  "quantization": {{
    "group_size": {},
    "bits": 4,
    "mode": "affine"
  }}
}}"#,
            self.vocab_size.saturating_sub(1).max(1),
            self.hidden_size,
            self.intermediate_size,
            self.intermediate_size,
            self.intermediate_size,
            self.num_experts,
            self.num_layers,
            self.vocab_size,
            self.group_size,
        )
    }

    /// Generate synthetic safetensors byte representation containing valid headers and byte
    /// offsets.
    #[must_use]
    pub fn generate_safetensors_bytes(&self) -> Vec<u8> {
        #[derive(Serialize)]
        struct TinyHeaderMetadata {
            model_type: &'static str,
        }

        #[derive(Serialize)]
        struct TinyTensorHeaderEntry<'a> {
            dtype: &'static str,
            shape: &'a [usize],
            data_offsets: [usize; 2],
        }

        #[derive(Serialize)]
        #[serde(untagged)]
        enum TinyHeaderEntry<'a> {
            Metadata(TinyHeaderMetadata),
            Tensor(TinyTensorHeaderEntry<'a>),
        }

        let mut header: BTreeMap<String, TinyHeaderEntry<'_>> = BTreeMap::new();
        header.insert(
            TENSOR_METADATA.to_owned(),
            TinyHeaderEntry::Metadata(TinyHeaderMetadata {
                model_type: "flm-tiny",
            }),
        );

        let mut tensor_specs: Vec<TensorSpec> = Vec::new();

        let hidden = self.hidden_size;
        let inter = self.intermediate_size;
        let group = self.group_size;
        let num_exp = self.num_experts;

        // Embedding and lm_head are the same vocab x hidden quantized matrix.
        let vocab_proj = QuantProjection {
            rows: self.vocab_size,
            cols: hidden,
            group,
            experts: None,
        };
        push_quant_tensors(
            &mut tensor_specs,
            QuantTensorNames::exact(
                TENSOR_WORD_EMBEDDINGS_WEIGHT,
                TENSOR_WORD_EMBEDDINGS_SCALES,
                TENSOR_WORD_EMBEDDINGS_BIASES,
            ),
            vocab_proj,
        );

        // Layers
        for l in 0..self.num_layers {
            Self::push_layer_tensors(&mut tensor_specs, l, hidden, inter, group, num_exp);
        }
        // Final norm and lm_head
        tensor_specs.push((
            TENSOR_NORM_WEIGHT.to_owned(),
            DTYPE_BF16,
            vec![hidden],
            hidden * BYTES_PER_BF16,
        ));
        push_quant_tensors(
            &mut tensor_specs,
            QuantTensorNames::exact(
                TENSOR_LM_HEAD_WEIGHT,
                TENSOR_LM_HEAD_SCALES,
                TENSOR_LM_HEAD_BIASES,
            ),
            vocab_proj,
        );

        // Build header with data offsets
        let mut current_offset = 0usize;
        let mut total_payload_bytes = 0usize;
        for (name, dtype, shape, byte_size) in &tensor_specs {
            let start = current_offset;
            let end = current_offset + byte_size;
            header.insert(
                name.clone(),
                TinyHeaderEntry::Tensor(TinyTensorHeaderEntry {
                    dtype,
                    shape,
                    data_offsets: [start, end],
                }),
            );
            current_offset = end;
            total_payload_bytes += byte_size;
        }

        let header_json = serde_json::to_string(&header).unwrap_or_else(|err| {
            tracing::error!(error = %err, "Failed serializing tiny model header to JSON");
            "{}".to_owned()
        });
        let header_bytes = header_json.as_bytes();
        let header_len = header_bytes.len() as u64;

        let mut out = Vec::with_capacity(8 + header_bytes.len() + total_payload_bytes);
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(header_bytes);
        out.resize(out.len() + total_payload_bytes, 0u8);

        out
    }

    /// Appends every tensor of layer `l`: the two norms plus its MLP.
    ///
    /// Layer 0 is dense and every later layer is `MoE`, matching
    /// `first_k_dense_replace = 1` in the synthetic `config.json`.
    fn push_layer_tensors(
        tensor_specs: &mut Vec<TensorSpec>,
        l: usize,
        hidden: usize,
        inter: usize,
        group: usize,
        num_exp: usize,
    ) {
        Self::push_layer_norms(tensor_specs, l, hidden);

        let mlp_prefix = format!("model.layers.{l}.mlp");
        if l == 0 {
            Self::push_mlp_projections(tensor_specs, &mlp_prefix, hidden, inter, group, None);
        } else {
            // MoE router gate weight: MUST be BF16 per Trap T10!
            tensor_specs.push((
                format!("{mlp_prefix}.gate.{SUFFIX_WEIGHT}"),
                DTYPE_BF16,
                vec![num_exp, hidden],
                num_exp * hidden * BYTES_PER_BF16,
            ));

            let shared_prefix = format!("{mlp_prefix}.shared_experts");
            Self::push_mlp_projections(tensor_specs, &shared_prefix, hidden, inter, group, None);

            let experts_prefix = format!("{mlp_prefix}.experts");
            Self::push_mlp_projections(
                tensor_specs,
                &experts_prefix,
                hidden,
                inter,
                group,
                Some(num_exp),
            );
        }
    }

    /// Appends the pre-attention and post-attention `RMSNorm` weights of layer `l`.
    fn push_layer_norms(tensor_specs: &mut Vec<TensorSpec>, l: usize, hidden: usize) {
        for name in [
            format!("model.layers.{l}.input_layernorm.{SUFFIX_WEIGHT}"),
            format!("model.layers.{l}.post_attention_layernorm.{SUFFIX_WEIGHT}"),
        ] {
            tensor_specs.push((name, DTYPE_BF16, vec![hidden], hidden * BYTES_PER_BF16));
        }
    }

    /// Appends the `gate_proj`, `up_proj` and `down_proj` matrices under `prefix`.
    ///
    /// `experts` bundles the three matrices across that many experts, which is the only
    /// difference between a dense MLP, a shared expert and the routed-expert bundle.
    fn push_mlp_projections(
        tensor_specs: &mut Vec<TensorSpec>,
        prefix: &str,
        hidden: usize,
        inter: usize,
        group: usize,
        experts: Option<usize>,
    ) {
        // gate and up read hidden and write inter; down is the transpose of that.
        let up = QuantProjection {
            rows: inter,
            cols: hidden,
            group,
            experts,
        };
        let down = QuantProjection {
            rows: hidden,
            cols: inter,
            group,
            experts,
        };
        for (name, proj) in [("gate_proj", up), ("up_proj", up), ("down_proj", down)] {
            push_quant_tensors(
                tensor_specs,
                QuantTensorNames::with_prefix(&format!("{prefix}.{name}")),
                proj,
            );
        }
    }

    /// Create all files for the tiny model inside the specified directory.
    ///
    /// # Errors
    ///
    /// Returns `std::io::Error` on write failure.
    pub fn create_in_dir(&self, dir: &Path) -> std::io::Result<PathBuf> {
        #[derive(Serialize)]
        struct TinyGenerationConfig {
            eos_token_id: usize,
            max_new_tokens: usize,
            temperature: f64,
            top_k: usize,
            top_p: f64,
        }

        std::fs::create_dir_all(dir)?;

        let config_path = dir.join("config.json");
        let mut config_file = File::create(&config_path)?;
        config_file.write_all(self.config_json_string().as_bytes())?;

        let gen_config_path = dir.join("generation_config.json");
        let gen_config = TinyGenerationConfig {
            eos_token_id: self.vocab_size.saturating_sub(1).max(1),
            max_new_tokens: 16,
            temperature: 0.7,
            top_k: 20,
            top_p: 0.95,
        };
        let mut gen_file = File::create(&gen_config_path)?;
        gen_file.write_all(serde_json::to_string_pretty(&gen_config)?.as_bytes())?;

        let model_path = dir.join("model.safetensors");
        let bytes = self.generate_safetensors_bytes();
        let mut model_file = File::create(&model_path)?;
        model_file.write_all(&bytes)?;

        Ok(dir.to_path_buf())
    }

    /// Returns `true` if all matrix dimensions and the total archive buffer obey
    /// [`MAX_TEST_ROWS`], [`MAX_TEST_COLS`], and [`MAX_TEST_BUFFER_BYTES`].
    #[must_use]
    pub fn fits_test_bounds(&self) -> bool {
        is_within_test_bounds(self.vocab_size, self.hidden_size, BYTES_PER_BF16)
            && is_within_test_bounds(self.intermediate_size, self.hidden_size, BYTES_PER_BF16)
            && self.generate_safetensors_bytes().len() <= MAX_TEST_BUFFER_BYTES
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tiny_model_spec_generation() {
        let spec = TinyModelSpec::default();
        assert!(spec.fits_test_bounds());
        assert!(is_within_test_bounds(MAX_TEST_ROWS, MAX_TEST_COLS, 4));
        assert!(!is_within_test_bounds(MAX_TEST_ROWS + 1, MAX_TEST_COLS, 4));
        let bytes = spec.generate_safetensors_bytes();
        assert!(bytes.len() > 8);
        assert!(bytes.len() <= MAX_TEST_BUFFER_BYTES);

        let st = flm_safetensors::SafeTensors::from_bytes(&bytes).unwrap();
        assert!(st.desc("model.word_embeddings.weight").is_some());
        assert!(st.desc("model.layers.0.mlp.gate_proj.weight").is_some());
        assert!(st.desc("model.layers.1.mlp.gate.weight").is_some());
        assert_eq!(
            st.desc("model.layers.1.mlp.gate.weight").unwrap().dtype,
            flm_common::DType::BF16
        );

        let cfg = spec.raw_config();
        assert_eq!(cfg.num_hidden_layers, 2);
    }
}
