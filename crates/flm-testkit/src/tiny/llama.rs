//! Synthetic Llama and Mistral dense baseline model generators.

use std::path::{Path, PathBuf};

use flm_common::{DType, QuantScheme};

use crate::tiny::builder::{SyntheticTensor, push_linear_proj, write_synthetic_checkpoint};

/// Specific variant of the Llama/Mistral dense architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlamaVariant {
    /// Meta Llama-3.x dense model.
    Llama,
    /// Meta Llama-4 (`iRoPE`) model.
    Llama4,
    /// NVIDIA Nemotron-H hybrid model.
    NemotronH,
    /// Liquid AI LFM2-MoE model.
    Lfm2Moe,
    /// Zhipu GLM-4.5-MoE model.
    Glm4Moe,
    /// Mistral dense model with sliding window attention.
    Mistral,
}

/// Parameters for synthetic Llama/Mistral checkpoint generation.
#[derive(Debug, Clone)]
pub struct TinyLlamaSpec {
    /// Architecture variant.
    pub variant: LlamaVariant,
    /// Number of transformer layers (default: 2).
    pub num_layers: usize,
    /// Model hidden dimension (default: 64).
    pub hidden_size: usize,
    /// Intermediate dimension (default: 128).
    pub intermediate_size: usize,
    /// Vocabulary size (default: 256).
    pub vocab_size: usize,
    /// Quantization format scheme.
    pub quant: QuantScheme,
}

impl Default for TinyLlamaSpec {
    fn default() -> Self {
        Self {
            variant: LlamaVariant::Llama,
            num_layers: 2,
            hidden_size: 64,
            intermediate_size: 128,
            vocab_size: 256,
            quant: QuantScheme::Plain { dtype: DType::BF16 },
        }
    }
}

impl TinyLlamaSpec {
    /// Create a new synthetic Llama/Mistral spec.
    #[must_use]
    pub const fn new(variant: LlamaVariant) -> Self {
        Self {
            variant,
            num_layers: 2,
            hidden_size: 64,
            intermediate_size: 128,
            vocab_size: 256,
            quant: QuantScheme::Plain { dtype: DType::BF16 },
        }
    }

    /// Generates the canonical `config.json` string.
    #[must_use]
    pub fn config_json_string(&self) -> String {
        let arch_name = match self.variant {
            LlamaVariant::Llama => "LlamaForCausalLM",
            LlamaVariant::Llama4 => "Llama4ForCausalLM",
            LlamaVariant::NemotronH => "NemotronHForCausalLM",
            LlamaVariant::Lfm2Moe => "Lfm2MoeForCausalLM",
            LlamaVariant::Glm4Moe => "Glm4MoeForCausalLM",
            LlamaVariant::Mistral => "MistralForCausalLM",
        };

        if self.variant == LlamaVariant::Mistral {
            format!(
                r#"{{
  "architectures": ["{}"],
  "hidden_size": {},
  "intermediate_size": {},
  "num_attention_heads": 2,
  "num_key_value_heads": 2,
  "num_hidden_layers": {},
  "vocab_size": {},
  "max_position_embeddings": 512,
  "head_dim": 32,
  "rms_norm_eps": 1e-5,
  "rope_theta": 10000.0,
  "sliding_window": 4096,
  "tie_word_embeddings": false,
  "hidden_act": "silu"
}}"#,
                arch_name,
                self.hidden_size,
                self.intermediate_size,
                self.num_layers,
                self.vocab_size,
            )
        } else {
            format!(
                r#"{{
  "architectures": ["{}"],
  "hidden_size": {},
  "intermediate_size": {},
  "num_attention_heads": 2,
  "num_key_value_heads": 2,
  "num_hidden_layers": {},
  "vocab_size": {},
  "max_position_embeddings": 512,
  "head_dim": 32,
  "rms_norm_eps": 1e-5,
  "rope_theta": 500000.0,
  "tie_word_embeddings": false,
  "hidden_act": "silu"
}}"#,
                arch_name,
                self.hidden_size,
                self.intermediate_size,
                self.num_layers,
                self.vocab_size,
            )
        }
    }

    /// Build expected synthetic tensor specifications.
    #[must_use]
    pub fn build_tensors(&self) -> Vec<SyntheticTensor> {
        let mut tensors = Vec::with_capacity(64);
        let hidden = self.hidden_size;
        let inter = self.intermediate_size;
        let vocab = self.vocab_size;

        push_linear_proj(
            &mut tensors,
            "model.embed_tokens",
            vocab,
            hidden,
            &self.quant,
        );

        for l in 0..self.num_layers {
            tensors.push(SyntheticTensor::new(
                format!("model.layers.{l}.input_layernorm.weight"),
                DType::BF16,
                vec![hidden],
            ));
            tensors.push(SyntheticTensor::new(
                format!("model.layers.{l}.post_attention_layernorm.weight"),
                DType::BF16,
                vec![hidden],
            ));

            // Self-attention (GQA)
            let q_dim = 2 * 32;
            let kv_dim = 2 * 32;
            push_linear_proj(
                &mut tensors,
                &format!("model.layers.{l}.self_attn.q_proj"),
                q_dim,
                hidden,
                &self.quant,
            );
            push_linear_proj(
                &mut tensors,
                &format!("model.layers.{l}.self_attn.k_proj"),
                kv_dim,
                hidden,
                &self.quant,
            );
            push_linear_proj(
                &mut tensors,
                &format!("model.layers.{l}.self_attn.v_proj"),
                kv_dim,
                hidden,
                &self.quant,
            );
            push_linear_proj(
                &mut tensors,
                &format!("model.layers.{l}.self_attn.o_proj"),
                hidden,
                q_dim,
                &self.quant,
            );

            // Dense MLP
            push_linear_proj(
                &mut tensors,
                &format!("model.layers.{l}.mlp.gate_proj"),
                inter,
                hidden,
                &self.quant,
            );
            push_linear_proj(
                &mut tensors,
                &format!("model.layers.{l}.mlp.up_proj"),
                inter,
                hidden,
                &self.quant,
            );
            push_linear_proj(
                &mut tensors,
                &format!("model.layers.{l}.mlp.down_proj"),
                hidden,
                inter,
                &self.quant,
            );
        }

        tensors.push(SyntheticTensor::new(
            "model.norm.weight",
            DType::BF16,
            vec![hidden],
        ));
        push_linear_proj(&mut tensors, "lm_head", vocab, hidden, &self.quant);

        tensors
    }

    /// Create all files for this model in `dir`.
    ///
    /// # Errors
    /// Returns `std::io::Error` on write failure.
    pub fn create_in_dir(&self, dir: &Path) -> std::io::Result<PathBuf> {
        let config_str = self.config_json_string();
        let tensors = self.build_tensors();
        write_synthetic_checkpoint(dir, &config_str, &tensors)
    }

    /// Generate safetensors binary bytes directly in memory.
    #[must_use]
    pub fn generate_safetensors_bytes(&self) -> Vec<u8> {
        let tensors = self.build_tensors();
        crate::tiny::builder::build_safetensors_bytes(&tensors)
    }
}
