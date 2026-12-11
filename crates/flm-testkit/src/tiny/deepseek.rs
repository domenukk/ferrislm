//! Synthetic `DeepSeek`-V2 / `DeepSeek`-V3 `MoE` model generator (MLA + Sigmoid Group Top-K).

use std::path::{Path, PathBuf};

use flm_common::{DType, QuantScheme};

use crate::tiny::builder::{
    SyntheticTensor, push_linear_proj, push_stacked_expert_proj, write_synthetic_checkpoint,
};

/// Parameters for synthetic `DeepSeek` model checkpoint generation.
#[derive(Debug, Clone)]
pub struct TinyDeepSeekSpec {
    /// Number of transformer layers (default: 2).
    pub num_layers: usize,
    /// Number of routed experts (default: 8).
    pub num_experts: usize,
    /// Model hidden dimension (default: 64).
    pub hidden_size: usize,
    /// Intermediate dimension per expert (default: 128).
    pub intermediate_size: usize,
    /// Vocabulary size (default: 256).
    pub vocab_size: usize,
    /// Quantization format scheme.
    pub quant: QuantScheme,
}

impl Default for TinyDeepSeekSpec {
    fn default() -> Self {
        Self {
            num_layers: 2,
            num_experts: 8,
            hidden_size: 64,
            intermediate_size: 128,
            vocab_size: 256,
            quant: QuantScheme::Plain { dtype: DType::BF16 },
        }
    }
}

impl TinyDeepSeekSpec {
    /// Generates canonical `DeepSeek` `config.json` string.
    #[must_use]
    pub fn config_json_string(&self) -> String {
        format!(
            r#"{{
  "architectures": ["DeepseekV3ForCausalLM"],
  "hidden_size": {},
  "intermediate_size": {},
  "moe_intermediate_size": {},
  "n_routed_experts": {},
  "num_experts_per_tok": 2,
  "num_attention_heads": 2,
  "num_hidden_layers": {},
  "vocab_size": {},
  "max_position_embeddings": 512,
  "q_lora_rank": 32,
  "kv_lora_rank": 32,
  "qk_nope_head_dim": 16,
  "qk_rope_head_dim": 16,
  "v_head_dim": 32,
  "n_group": 2,
  "topk_group": 1,
  "routed_scaling_factor": 1.0,
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0,
  "tie_word_embeddings": false,
  "hidden_act": "silu"
}}"#,
            self.hidden_size,
            self.intermediate_size,
            self.intermediate_size,
            self.num_experts,
            self.num_layers,
            self.vocab_size,
        )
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

            self.push_mla_attn_tensors(&mut tensors, l);
            self.push_moe_mlp_tensors(&mut tensors, l);
        }

        tensors.push(SyntheticTensor::new(
            "model.norm.weight",
            DType::BF16,
            vec![hidden],
        ));
        push_linear_proj(&mut tensors, "lm_head", vocab, hidden, &self.quant);

        tensors
    }

    fn push_mla_attn_tensors(&self, tensors: &mut Vec<SyntheticTensor>, l: usize) {
        let hidden = self.hidden_size;
        let q_lora = 32;
        let kv_lora = 32;
        let q_out = 2 * (16 + 16);
        let kv_down = kv_lora + 16;
        let kv_up = 2 * (16 + 32);

        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.self_attn.q_a_proj"),
            q_lora,
            hidden,
            &self.quant,
        );
        tensors.push(SyntheticTensor::new(
            format!("model.layers.{l}.self_attn.q_a_layernorm.weight"),
            DType::BF16,
            vec![q_lora],
        ));
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.self_attn.q_b_proj"),
            q_out,
            q_lora,
            &self.quant,
        );
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.self_attn.kv_a_proj_with_mqa"),
            kv_down,
            hidden,
            &self.quant,
        );
        tensors.push(SyntheticTensor::new(
            format!("model.layers.{l}.self_attn.kv_a_layernorm.weight"),
            DType::BF16,
            vec![kv_lora],
        ));
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.self_attn.kv_b_proj"),
            kv_up,
            kv_lora,
            &self.quant,
        );
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.self_attn.o_proj"),
            hidden,
            2 * 32,
            &self.quant,
        );
    }

    fn push_moe_mlp_tensors(&self, tensors: &mut Vec<SyntheticTensor>, l: usize) {
        let hidden = self.hidden_size;
        let inter = self.intermediate_size;
        let num_exp = self.num_experts;

        tensors.push(SyntheticTensor::new(
            format!("model.layers.{l}.mlp.gate.weight"),
            DType::BF16,
            vec![num_exp, hidden],
        ));
        tensors.push(SyntheticTensor::new(
            format!("model.layers.{l}.mlp.gate.expert_bias"),
            DType::BF16,
            vec![num_exp],
        ));

        // Shared expert
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.mlp.shared_experts.gate_proj"),
            inter,
            hidden,
            &self.quant,
        );
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.mlp.shared_experts.up_proj"),
            inter,
            hidden,
            &self.quant,
        );
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.mlp.shared_experts.down_proj"),
            hidden,
            inter,
            &self.quant,
        );

        push_stacked_expert_proj(
            tensors,
            &format!("model.layers.{l}.mlp.experts.gate_proj"),
            num_exp,
            inter,
            hidden,
            &self.quant,
        );
        push_stacked_expert_proj(
            tensors,
            &format!("model.layers.{l}.mlp.experts.up_proj"),
            num_exp,
            inter,
            hidden,
            &self.quant,
        );
        push_stacked_expert_proj(
            tensors,
            &format!("model.layers.{l}.mlp.experts.down_proj"),
            num_exp,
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
