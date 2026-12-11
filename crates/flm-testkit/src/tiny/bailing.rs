//! Synthetic Bailing `MoE` model generator.

use std::path::{Path, PathBuf};

use flm_common::{DType, QuantScheme};

use crate::tiny::builder::{
    SyntheticTensor, push_linear_proj, push_stacked_expert_proj, write_synthetic_checkpoint,
};

/// Parameters for synthetic Bailing model generation.
#[derive(Debug, Clone)]
pub struct TinyBailingSpec {
    /// Number of transformer layers (default: 2).
    pub num_layers: usize,
    /// Number of routed experts in `MoE` layers (default: 128).
    pub num_experts: usize,
    /// Model hidden dimension (default: 64).
    pub hidden_size: usize,
    /// Intermediate dimension (default: 128).
    pub intermediate_size: usize,
    /// Vocabulary size (default: 256).
    pub vocab_size: usize,
    /// Quantization format scheme.
    pub quant: QuantScheme,
}

impl Default for TinyBailingSpec {
    fn default() -> Self {
        Self {
            num_layers: 2,
            num_experts: 128,
            hidden_size: 64,
            intermediate_size: 128,
            vocab_size: 256,
            quant: QuantScheme::Affine4Bit { group_size: 64 },
        }
    }
}

impl TinyBailingSpec {
    /// Generates valid Bailing JSON string for `config.json`.
    #[must_use]
    pub fn config_json_string(&self) -> String {
        let (q_mode, q_bits, q_gs) = match self.quant {
            QuantScheme::Plain { .. } => ("plain", 16, 0),
            QuantScheme::Affine4Bit { group_size } => ("affine", 4, group_size),
            QuantScheme::Affine8Bit { group_size } => ("affine", 8, group_size),
            QuantScheme::Awq4 { group_size } => ("awq", 4, group_size),
            QuantScheme::Gptq4 { group_size, .. } => ("gptq", 4, group_size),
            QuantScheme::Mxfp4 => ("mxfp4", 4, 32),
            QuantScheme::Fp8E4m3 { block_size } => ("fp8", 8, block_size),
            QuantScheme::Q4K => ("q4_k", 4, 256),
            QuantScheme::Iq4Nl => ("iq4_nl", 4, 32),
            QuantScheme::Q6K => ("q6_k", 6, 256),
            QuantScheme::Q5K => ("q5_k", 5, 256),
            QuantScheme::Q3K => ("q3_k", 3, 256),
            QuantScheme::Q2K => ("q2_k", 2, 256),
            QuantScheme::Iq4Xs => ("iq4_xs", 4, 256),
        };

        format!(
            r#"{{
  "architectures": ["BailingMoeV3ForCausalLM"],
  "attention_dropout": 0.0,
  "dtype": "bfloat16",
  "embedding_dropout": 0.0,
  "eos_token_id": {},
  "first_k_dense_replace": 1,
  "group_norm_size": 1,
  "head_dim": 128,
  "hidden_act": "silu",
  "hidden_size": {},
  "initializer_range": 0.02,
  "intermediate_size": {},
  "kda_lower_bound": -5.0,
  "kda_safe_gate": true,
  "kv_lora_rank": 64,
  "layer_group_size": 2,
  "linear_silu": true,
  "max_position_embeddings": 512,
  "moe_intermediate_size": {},
  "moe_router_enable_expert_bias": true,
  "moe_shared_expert_intermediate_size": {},
  "n_group": 8,
  "no_kda_lora": false,
  "norm_topk_prob": false,
  "num_attention_heads": 16,
  "num_experts": {},
  "num_experts_per_tok": 8,
  "num_hidden_layers": {},
  "num_key_value_heads": 16,
  "num_shared_experts": 1,
  "output_dropout": 0.0,
  "pad_token_id": 0,
  "partial_rotary_factor": 0.5,
  "q_lora_rank": 64,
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
    "bits": {},
    "mode": "{}"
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
            q_gs,
            q_bits,
            q_mode,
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
            "model.word_embeddings",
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

            if (l + 1) % 2 == 0 {
                Self::push_mla_tensors(&mut tensors, l, hidden, &self.quant);
            } else {
                Self::push_kda_tensors(&mut tensors, l, hidden, &self.quant);
            }

            if l == 0 {
                self.push_dense_mlp(&mut tensors, l);
            } else {
                self.push_moe_mlp(&mut tensors, l);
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

    fn push_dense_mlp(&self, tensors: &mut Vec<SyntheticTensor>, l: usize) {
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

    fn push_moe_mlp(&self, tensors: &mut Vec<SyntheticTensor>, l: usize) {
        let hidden = self.hidden_size;
        let inter = self.intermediate_size;
        let num_exp = self.num_experts;

        // Trap T10: router gate weight must be plain BF16!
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

        // Stacked experts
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

    fn push_kda_tensors(
        tensors: &mut Vec<SyntheticTensor>,
        l: usize,
        hidden: usize,
        quant: &QuantScheme,
    ) {
        let proj_dim = 2048;
        let head_dim = 128;
        let num_heads = 16;
        let conv_k = 4;

        for name in ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj"] {
            push_linear_proj(
                tensors,
                &format!("model.layers.{l}.attention.{name}"),
                proj_dim,
                hidden,
                quant,
            );
        }
        for name in ["q_conv1d", "k_conv1d", "v_conv1d"] {
            tensors.push(SyntheticTensor::new(
                format!("model.layers.{l}.attention.{name}.weight"),
                DType::BF16,
                vec![proj_dim, 1, conv_k],
            ));
        }
        tensors.push(SyntheticTensor::new(
            format!("model.layers.{l}.attention.A_log"),
            DType::BF16,
            vec![num_heads],
        ));
        tensors.push(SyntheticTensor::new(
            format!("model.layers.{l}.attention.dt_bias"),
            DType::BF16,
            vec![proj_dim],
        ));
        tensors.push(SyntheticTensor::new(
            format!("model.layers.{l}.attention.o_norm.weight"),
            DType::BF16,
            vec![head_dim],
        ));
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.attention.b_proj"),
            num_heads,
            hidden,
            quant,
        );
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.attention.o_proj"),
            hidden,
            proj_dim,
            quant,
        );
    }

    fn push_mla_tensors(
        tensors: &mut Vec<SyntheticTensor>,
        l: usize,
        hidden: usize,
        quant: &QuantScheme,
    ) {
        let q_lora = 64;
        let kv_lora = 64;
        let q_out = 16 * (16 + 16);
        let kv_down = kv_lora + 16;
        let kv_up = 16 * (16 + 32);
        let num_heads = 16;

        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.attention.q_a_proj"),
            q_lora,
            hidden,
            quant,
        );
        tensors.push(SyntheticTensor::new(
            format!("model.layers.{l}.attention.q_a_layernorm.weight"),
            DType::BF16,
            vec![q_lora],
        ));
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.attention.q_b_proj"),
            q_out,
            q_lora,
            quant,
        );
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.attention.kv_a_proj_with_mqa"),
            kv_down,
            hidden,
            quant,
        );
        tensors.push(SyntheticTensor::new(
            format!("model.layers.{l}.attention.kv_a_layernorm.weight"),
            DType::BF16,
            vec![kv_lora],
        ));
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.attention.kv_b_proj"),
            kv_up,
            kv_lora,
            quant,
        );
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.attention.g_proj"),
            num_heads,
            hidden,
            quant,
        );
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.attention.dense"),
            hidden,
            16 * 32,
            quant,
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
