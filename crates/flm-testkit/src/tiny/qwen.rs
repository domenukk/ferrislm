//! Synthetic Qwen model family generator (Qwen2, Qwen3, Qwen3-MoE, Qwen3.5-MoE, Qwen3.6-35B).

use std::path::{Path, PathBuf};

use flm_common::{DType, QuantScheme};

use crate::tiny::builder::{
    SyntheticTensor, push_linear_proj, push_stacked_expert_proj, write_synthetic_checkpoint,
};

/// Specific variant of the Qwen model architecture family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QwenVariant {
    /// Qwen2 / Qwen2.5 dense model with QKV bias.
    Qwen2,
    /// Qwen3 dense model with per-head QK-norm.
    Qwen3,
    /// Qwen3-MoE sparse routed model with gated shared expert.
    Qwen3Moe,
    /// Qwen3.5-MoE sparse model.
    Qwen35Moe,
    /// Qwen3.6-35B model.
    Qwen36_35B,
}

/// Parameters for synthetic Qwen model checkpoint generation.
#[derive(Debug, Clone)]
pub struct TinyQwenSpec {
    /// Target Qwen variant.
    pub variant: QwenVariant,
    /// Number of hidden transformer layers (default: 2).
    pub num_layers: usize,
    /// Number of routed experts (for `MoE` variants, default: 8).
    pub num_experts: usize,
    /// Hidden dimension size (default: 64).
    pub hidden_size: usize,
    /// Intermediate MLP hidden size (default: 128).
    pub intermediate_size: usize,
    /// Vocabulary size (default: 256).
    pub vocab_size: usize,
    /// Quantization format scheme.
    pub quant: QuantScheme,
}

impl Default for TinyQwenSpec {
    fn default() -> Self {
        Self {
            variant: QwenVariant::Qwen2,
            num_layers: 2,
            num_experts: 8,
            hidden_size: 64,
            intermediate_size: 128,
            vocab_size: 256,
            quant: QuantScheme::Plain { dtype: DType::BF16 },
        }
    }
}

impl TinyQwenSpec {
    /// Create a new synthetic Qwen spec for a given variant.
    #[must_use]
    pub const fn new(variant: QwenVariant) -> Self {
        Self {
            variant,
            num_layers: 2,
            num_experts: 8,
            hidden_size: 64,
            intermediate_size: 128,
            vocab_size: 256,
            quant: QuantScheme::Plain { dtype: DType::BF16 },
        }
    }

    /// Generates the canonical `config.json` string.
    #[must_use]
    pub fn config_json_string(&self) -> String {
        let (arch_name, is_moe) = match self.variant {
            QwenVariant::Qwen2 => ("Qwen2ForCausalLM", false),
            QwenVariant::Qwen3 => ("Qwen3ForCausalLM", false),
            QwenVariant::Qwen3Moe => ("Qwen3MoeForCausalLM", true),
            QwenVariant::Qwen35Moe => ("Qwen3_5_MoeForCausalLM", true),
            QwenVariant::Qwen36_35B => ("Qwen3_6_35BForCausalLM", true),
        };

        if is_moe {
            format!(
                r#"{{
  "architectures": ["{}"],
  "hidden_size": {},
  "intermediate_size": {},
  "moe_intermediate_size": {},
  "shared_expert_intermediate_size": {},
  "num_experts": {},
  "num_experts_per_tok": 2,
  "num_attention_heads": 2,
  "num_key_value_heads": 2,
  "num_hidden_layers": {},
  "vocab_size": {},
  "max_position_embeddings": 512,
  "head_dim": 32,
  "rms_norm_eps": 1e-6,
  "rope_theta": 1000000.0,
  "tie_word_embeddings": false,
  "hidden_act": "silu"
}}"#,
                arch_name,
                self.hidden_size,
                self.intermediate_size,
                self.intermediate_size,
                self.intermediate_size,
                self.num_experts,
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
  "rms_norm_eps": 1e-6,
  "rope_theta": 1000000.0,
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
        let mut tensors = Vec::with_capacity(128);
        let hidden = self.hidden_size;
        let vocab = self.vocab_size;

        push_linear_proj(
            &mut tensors,
            "model.embed_tokens",
            vocab,
            hidden,
            &self.quant,
        );

        let is_moe = matches!(
            self.variant,
            QwenVariant::Qwen3Moe | QwenVariant::Qwen35Moe | QwenVariant::Qwen36_35B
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

            self.push_attn_tensors(&mut tensors, l);

            if is_moe {
                self.push_moe_mlp_tensors(&mut tensors, l);
            } else {
                self.push_dense_mlp_tensors(&mut tensors, l);
            }
        }

        tensors.push(SyntheticTensor::new(
            "model.norm.weight",
            DType::BF16,
            vec![hidden],
        ));
        push_linear_proj(&mut tensors, "lm_head", vocab, hidden, &self.quant);

        tensors
    }

    fn push_attn_tensors(&self, tensors: &mut Vec<SyntheticTensor>, l: usize) {
        let hidden = self.hidden_size;
        let q_dim = 2 * 32;
        let kv_dim = 2 * 32;
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.self_attn.q_proj"),
            q_dim,
            hidden,
            &self.quant,
        );
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.self_attn.k_proj"),
            kv_dim,
            hidden,
            &self.quant,
        );
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.self_attn.v_proj"),
            kv_dim,
            hidden,
            &self.quant,
        );
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.self_attn.o_proj"),
            hidden,
            q_dim,
            &self.quant,
        );
    }

    fn push_moe_mlp_tensors(&self, tensors: &mut Vec<SyntheticTensor>, l: usize) {
        let hidden = self.hidden_size;
        let inter = self.intermediate_size;
        tensors.push(SyntheticTensor::new(
            format!("model.layers.{l}.mlp.gate.weight"),
            DType::BF16,
            vec![self.num_experts, hidden],
        ));

        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.mlp.shared_expert.gate_proj"),
            inter,
            hidden,
            &self.quant,
        );
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.mlp.shared_expert.up_proj"),
            inter,
            hidden,
            &self.quant,
        );
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.mlp.shared_expert.down_proj"),
            hidden,
            inter,
            &self.quant,
        );

        push_stacked_expert_proj(
            tensors,
            &format!("model.layers.{l}.mlp.experts.gate_proj"),
            self.num_experts,
            inter,
            hidden,
            &self.quant,
        );
        push_stacked_expert_proj(
            tensors,
            &format!("model.layers.{l}.mlp.experts.up_proj"),
            self.num_experts,
            inter,
            hidden,
            &self.quant,
        );
        push_stacked_expert_proj(
            tensors,
            &format!("model.layers.{l}.mlp.experts.down_proj"),
            self.num_experts,
            hidden,
            inter,
            &self.quant,
        );
    }

    fn push_dense_mlp_tensors(&self, tensors: &mut Vec<SyntheticTensor>, l: usize) {
        let hidden = self.hidden_size;
        let inter = self.intermediate_size;
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.mlp.gate_proj"),
            inter,
            hidden,
            &self.quant,
        );
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.mlp.up_proj"),
            inter,
            hidden,
            &self.quant,
        );
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.mlp.down_proj"),
            hidden,
            inter,
            &self.quant,
        );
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
