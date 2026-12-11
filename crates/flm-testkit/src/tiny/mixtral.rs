//! Synthetic Mixtral-8x7B `MoE` model generator (`PerExpert` layout).

use std::path::{Path, PathBuf};

use flm_common::{DType, QuantScheme};

use crate::tiny::builder::{SyntheticTensor, push_linear_proj, write_synthetic_checkpoint};

/// Parameters for synthetic Mixtral model checkpoint generation.
#[derive(Debug, Clone)]
pub struct TinyMixtralSpec {
    /// Number of transformer layers (default: 2).
    pub num_layers: usize,
    /// Number of local experts per layer (default: 8).
    pub num_local_experts: usize,
    /// Model hidden dimension (default: 64).
    pub hidden_size: usize,
    /// Intermediate dimension per expert (default: 128).
    pub intermediate_size: usize,
    /// Vocabulary size (default: 256).
    pub vocab_size: usize,
    /// Quantization format scheme.
    pub quant: QuantScheme,
}

impl Default for TinyMixtralSpec {
    fn default() -> Self {
        Self {
            num_layers: 2,
            num_local_experts: 8,
            hidden_size: 64,
            intermediate_size: 128,
            vocab_size: 256,
            quant: QuantScheme::Plain { dtype: DType::BF16 },
        }
    }
}

impl TinyMixtralSpec {
    /// Generates canonical Mixtral `config.json` string.
    #[must_use]
    pub fn config_json_string(&self) -> String {
        format!(
            r#"{{
  "architectures": ["MixtralForCausalLM"],
  "hidden_size": {},
  "intermediate_size": {},
  "num_local_experts": {},
  "num_experts_per_tok": 2,
  "num_attention_heads": 2,
  "num_key_value_heads": 2,
  "num_hidden_layers": {},
  "vocab_size": {},
  "max_position_embeddings": 512,
  "head_dim": 32,
  "rms_norm_eps": 1e-5,
  "rope_theta": 1000000.0,
  "tie_word_embeddings": false,
  "hidden_act": "silu"
}}"#,
            self.hidden_size,
            self.intermediate_size,
            self.num_local_experts,
            self.num_layers,
            self.vocab_size,
        )
    }

    fn push_layer_tensors(&self, l: usize, tensors: &mut Vec<SyntheticTensor>) {
        let hidden = self.hidden_size;
        let inter = self.intermediate_size;
        let num_exp = self.num_local_experts;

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

        // Block sparse MoE router
        tensors.push(SyntheticTensor::new(
            format!("model.layers.{l}.block_sparse_moe.gate.weight"),
            DType::BF16,
            vec![num_exp, hidden],
        ));

        // PerExpert layout: w1=gate, w3=up, w2=down
        for e in 0..num_exp {
            push_linear_proj(
                tensors,
                &format!("model.layers.{l}.block_sparse_moe.experts.{e}.w1"),
                inter,
                hidden,
                &self.quant,
            );
            push_linear_proj(
                tensors,
                &format!("model.layers.{l}.block_sparse_moe.experts.{e}.w3"),
                inter,
                hidden,
                &self.quant,
            );
            push_linear_proj(
                tensors,
                &format!("model.layers.{l}.block_sparse_moe.experts.{e}.w2"),
                hidden,
                inter,
                &self.quant,
            );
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

        for l in 0..self.num_layers {
            self.push_layer_tensors(l, &mut tensors);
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
