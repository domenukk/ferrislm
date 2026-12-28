//! Modular synthetic checkpoint generators and smoke matrix test harness (`L142.D.2`).
//!
//! Provides deterministic random-weight synthetic checkpoint generators for all
//! registered architecture families (`bailing`, `deepseek2`, `llama`, `mistral`,
//! `gemma`, `qwen2`, `bert`, `rwkv`, `mamba2`). Each generator writes a 2-layer,
//! small-vocabulary (`vocab <= 256`) checkpoint with family-specific tensors and
//! `config.json` into a temporary directory.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use fast_rands::RomuDuoJrRand;
use flm_common::{ArchId, DType, QuantScheme};

use crate::{
    rng::{bf16_exact_signed, next_u32},
    tiny::{
        GemmaVariant, LlamaVariant, QwenVariant, SyntheticTensor, TinyBailingSpec, TinyGemmaSpec,
        TinyLlamaSpec, TinyQwenSpec,
        builder::{push_linear_proj, push_stacked_expert_proj},
    },
};

/// Default deterministic pseudo-random seed for smoke checkpoint generation.
pub const DEFAULT_SMOKE_SEED: u64 = 0x504d_6f6b_6530_3134;

/// Small vocabulary size for smoke matrix models.
pub const SMOKE_VOCAB_SIZE: usize = 256;

/// Default number of transformer layers for smoke matrix models.
pub const SMOKE_NUM_LAYERS: usize = 2;

/// Default model hidden dimension for smoke matrix models.
pub const SMOKE_HIDDEN_SIZE: usize = 64;

const ARCH_GPT_OSS: &str = "gpt_oss";
const ARCH_INKLING2_LOOP: &str = "inkling2_loop";
const ARCH_SENSENOVA_LOOP: &str = "sensenova_loop";
const ARCH_GIGACHAT4: &str = "gigachat4";

/// Default intermediate projection dimension for smoke matrix models.
pub const SMOKE_INTERMEDIATE_SIZE: usize = 128;

/// Errors raised during smoke matrix checkpoint generation or verification.
#[derive(Debug, thiserror::Error)]
pub enum SmokeMatrixError {
    /// Filesystem I/O error while creating directories or writing checkpoints.
    #[error("I/O error during checkpoint generation: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization failure.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Missing synthetic tensor payload slice during buffer generation.
    #[error("Missing tensor payload slice for '{0}'")]
    MissingPayloadSlice(String),

    /// Integer conversion overflow.
    #[error("Dimension or length overflow: {0}")]
    Overflow(String),

    /// An architecture family is missing an implementation or generator.
    #[error("Missing generator for architecture family: {0:?}")]
    MissingGenerator(SmokeArchFamily),
}

/// Architecture families covered by the smoke matrix (`L142.D.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SmokeArchFamily {
    /// Bailing `MoE` architecture family.
    Bailing,
    /// `DeepSeek` MLA + `MoE` architecture family.
    DeepSeek2,
    /// Llama dense transformer architecture family.
    Llama,
    /// Mistral dense / sliding-window architecture family.
    Mistral,
    /// Gemma tied-embedding architecture family.
    Gemma,
    /// Qwen2 dense architecture family.
    Qwen2,
    /// BERT bidirectional encoder architecture family.
    Bert,
    /// RWKV recurrent linear attention architecture family.
    Rwkv,
    /// Mamba-2 State Space Duality (SSD) architecture family.
    Mamba2,
}

impl SmokeArchFamily {
    /// All 9 registered smoke matrix architecture families.
    pub const ALL: &'static [Self] = &[
        Self::Bailing,
        Self::DeepSeek2,
        Self::Llama,
        Self::Mistral,
        Self::Gemma,
        Self::Qwen2,
        Self::Bert,
        Self::Rwkv,
        Self::Mamba2,
    ];

    /// The 6 generative causal LM families supporting autoregressive prefill and decode.
    pub const GENERATIVE: &'static [Self] = &[
        Self::Bailing,
        Self::DeepSeek2,
        Self::Llama,
        Self::Mistral,
        Self::Gemma,
        Self::Qwen2,
    ];

    /// Canonical string identifier for this architecture family.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Bailing => "bailing",
            Self::DeepSeek2 => "deepseek2",
            Self::Llama => "llama",
            Self::Mistral => "mistral",
            Self::Gemma => "gemma",
            Self::Qwen2 => "qwen2",
            Self::Bert => "bert",
            Self::Rwkv => "rwkv",
            Self::Mamba2 => "mamba2",
        }
    }

    /// Resolves the corresponding [`SmokeArchFamily`] for an [`ArchId`].
    #[must_use]
    pub fn for_arch_id(arch: ArchId) -> Option<Self> {
        match arch {
            ArchId::AION
            | ArchId::INFIX
            | ArchId::KOLIBRI
            | ArchId::OLMICRO
            | ArchId::FLUNG
            | ArchId::NEO_CHAT
            | ArchId::ULTRAVOX
            | ArchId::VARLOOP => return Some(Self::Llama),
            ArchId::MINICPM5_MOE | ArchId::ERGO => return Some(Self::Mistral),
            ArchId::QWEN4_MOE | ArchId::QWEN3_TTS => return Some(Self::Qwen2),
            ArchId::LFM3 => return Some(Self::Mamba2),
            _ => {}
        }
        match arch.as_str() {
            "bailing" | "bailing_moe_v3" => Some(Self::Bailing),
            "deepseek2" | "deepseek" | "deepseek3" | "deepseek_v3" | ARCH_GIGACHAT4 => {
                Some(Self::DeepSeek2)
            }
            "llama" | "nanbeige" | "muse_glimmer" | "llama4" | "lfm2_moe" | "glm4_moe" | "phi3"
            | "granite" | "olmo2" | "smollm3" | "exaone4" | "glm4" | "cohere2" | "ernie4-5"
            | "minimax-m2" | "kimi-k3" | "dots1" | "seed-oss" | "plamo2" | "bitnet"
            | ARCH_INKLING2_LOOP | ARCH_SENSENOVA_LOOP => Some(Self::Llama),
            "mistral" | "mixtral" | "mistral3" | "mistral4" | "phimoe" | "granite-moe"
            | "olmoe" | "exaone-moe" | "cohere2moe" | "ernie4-5-moe" | "hunyuan-moe"
            | ARCH_GPT_OSS => Some(Self::Mistral),
            "gemma" | "gemma2" => Some(Self::Gemma),
            "qwen2" | "qwen3" | "qwen3_moe" | "qwen3_5_moe" | "qwen3_6_35b" => Some(Self::Qwen2),
            "bert" | "modern-bert" | "nomic-bert" | "nomic-bert-moe" | "jina-bert-v2"
            | "jina-bert-v3" | "eurobert" | "neo-bert" | "gemma-embedding" | "llama-embed"
            | "t5encoder" => Some(Self::Bert),
            "rwkv6" | "rwkv7" => Some(Self::Rwkv),
            "mamba2" | "nemotron_h" | "dory2" | "jamba" | "falcon-h1" | "granite-hybrid"
            | "qwen3next" | "kimi-linear" | "lfm2" => Some(Self::Mamba2),
            _ => None,
        }
    }

    /// Whether this architecture family is a causal generative language model.
    #[must_use]
    pub const fn is_generative(&self) -> bool {
        matches!(
            self,
            Self::Bailing
                | Self::DeepSeek2
                | Self::Llama
                | Self::Mistral
                | Self::Gemma
                | Self::Qwen2
        )
    }

    /// Builds a synthetic checkpoint for this family in `dir` with default seed.
    ///
    /// # Errors
    /// Returns [`SmokeMatrixError`] on I/O or generation error.
    pub fn generate_checkpoint(&self, dir: &Path) -> Result<PathBuf, SmokeMatrixError> {
        SmokeCheckpointSpec::new(*self).create_in_dir(dir)
    }
}

/// Specifications for a synthetic smoke checkpoint.
#[derive(Debug, Clone)]
pub struct SmokeCheckpointSpec {
    /// Target architecture family.
    pub family: SmokeArchFamily,
    /// Number of transformer layers (default: 2).
    pub num_layers: usize,
    /// Model hidden dimension (default: 64).
    pub hidden_size: usize,
    /// Intermediate hidden dimension (default: 128).
    pub intermediate_size: usize,
    /// Vocabulary size (default: 256).
    pub vocab_size: usize,
    /// Deterministic seed for weight initialization.
    pub seed: u64,
}

impl SmokeCheckpointSpec {
    /// Create a new smoke checkpoint specification for `family`.
    #[must_use]
    pub const fn new(family: SmokeArchFamily) -> Self {
        Self {
            family,
            num_layers: SMOKE_NUM_LAYERS,
            hidden_size: SMOKE_HIDDEN_SIZE,
            intermediate_size: SMOKE_INTERMEDIATE_SIZE,
            vocab_size: SMOKE_VOCAB_SIZE,
            seed: DEFAULT_SMOKE_SEED,
        }
    }

    /// Override the deterministic random seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    fn deepseek2_config_json_string(&self) -> String {
        format!(
            r#"{{
  "architectures": ["DeepseekV3ForCausalLM"],
  "hidden_size": {},
  "intermediate_size": {},
  "moe_intermediate_size": {},
  "n_routed_experts": 8,
  "num_experts_per_tok": 2,
  "num_attention_heads": 2,
  "num_hidden_layers": {},
  "vocab_size": {},
  "max_position_embeddings": 512,
  "q_lora_rank": 64,
  "kv_lora_rank": 64,
  "qk_nope_head_dim": 16,
  "qk_rope_head_dim": 16,
  "v_head_dim": 32,
  "n_group": 2,
  "topk_group": 1,
  "routed_scaling_factor": 1.0,
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0,
  "tie_word_embeddings": false,
  "hidden_act": "silu",
  "quantization_config": {{
    "quant_method": "affine",
    "bits": 4,
    "group_size": 64
  }}
}}"#,
            self.hidden_size,
            self.intermediate_size,
            self.intermediate_size,
            self.num_layers,
            self.vocab_size,
        )
    }

    fn recurrent_config_json_string(&self, arch_class: &str, model_type: &str) -> String {
        format!(
            r#"{{
  "architectures": ["{arch_class}"],
  "model_type": "{model_type}",
  "hidden_size": {},
  "intermediate_size": {},
  "num_attention_heads": 2,
  "num_hidden_layers": {},
  "vocab_size": {},
  "max_position_embeddings": 512,
  "rms_norm_eps": 1e-5
}}"#,
            self.hidden_size, self.intermediate_size, self.num_layers, self.vocab_size,
        )
    }

    /// Generate the canonical `config.json` string for this smoke spec.
    #[must_use]
    pub fn config_json_string(&self) -> String {
        match self.family {
            SmokeArchFamily::Bailing => {
                let spec = TinyBailingSpec {
                    num_layers: self.num_layers,
                    num_experts: 8,
                    hidden_size: self.hidden_size,
                    intermediate_size: self.intermediate_size,
                    vocab_size: self.vocab_size,
                    quant: QuantScheme::Affine4Bit { group_size: 64 },
                };
                spec.config_json_string()
            }
            SmokeArchFamily::DeepSeek2 => self.deepseek2_config_json_string(),
            SmokeArchFamily::Llama => {
                let mut spec = TinyLlamaSpec::new(LlamaVariant::Llama);
                spec.num_layers = self.num_layers;
                spec.hidden_size = self.hidden_size;
                spec.intermediate_size = self.intermediate_size;
                spec.vocab_size = self.vocab_size;
                spec.config_json_string()
            }
            SmokeArchFamily::Mistral => {
                let mut spec = TinyLlamaSpec::new(LlamaVariant::Mistral);
                spec.num_layers = self.num_layers;
                spec.hidden_size = self.hidden_size;
                spec.intermediate_size = self.intermediate_size;
                spec.vocab_size = self.vocab_size;
                spec.config_json_string()
            }
            SmokeArchFamily::Gemma => {
                let mut spec = TinyGemmaSpec::new(GemmaVariant::Gemma);
                spec.num_layers = self.num_layers;
                spec.hidden_size = self.hidden_size;
                spec.intermediate_size = self.intermediate_size;
                spec.vocab_size = self.vocab_size;
                spec.config_json_string()
            }
            SmokeArchFamily::Qwen2 => {
                let mut spec = TinyQwenSpec::new(QwenVariant::Qwen2);
                spec.num_layers = self.num_layers;
                spec.hidden_size = self.hidden_size;
                spec.intermediate_size = self.intermediate_size;
                spec.vocab_size = self.vocab_size;
                spec.config_json_string()
            }
            SmokeArchFamily::Bert => {
                format!(
                    r#"{{
  "architectures": ["BertForMaskedLM"],
  "model_type": "bert",
  "hidden_size": {},
  "num_hidden_layers": {},
  "num_attention_heads": 2,
  "intermediate_size": {},
  "vocab_size": {},
  "max_position_embeddings": 512,
  "layer_norm_eps": 1e-12
}}"#,
                    self.hidden_size, self.num_layers, self.intermediate_size, self.vocab_size,
                )
            }
            SmokeArchFamily::Rwkv => self.recurrent_config_json_string("Rwkv6ForCausalLM", "rwkv6"),
            SmokeArchFamily::Mamba2 => {
                self.recurrent_config_json_string("Mamba2ForCausalLM", "mamba2")
            }
        }
    }

    /// Builds all synthetic tensor descriptors for this smoke spec.
    #[must_use]
    pub fn build_tensors(&self) -> Vec<SyntheticTensor> {
        match self.family {
            SmokeArchFamily::Bailing => {
                let spec = TinyBailingSpec {
                    num_layers: self.num_layers,
                    num_experts: 8,
                    hidden_size: self.hidden_size,
                    intermediate_size: self.intermediate_size,
                    vocab_size: self.vocab_size,
                    quant: QuantScheme::Affine4Bit { group_size: 64 },
                };
                spec.build_tensors()
            }
            SmokeArchFamily::DeepSeek2 => self.build_deepseek2_tensors(),
            SmokeArchFamily::Llama => {
                let mut spec = TinyLlamaSpec::new(LlamaVariant::Llama);
                spec.num_layers = self.num_layers;
                spec.hidden_size = self.hidden_size;
                spec.intermediate_size = self.intermediate_size;
                spec.vocab_size = self.vocab_size;
                spec.build_tensors()
            }
            SmokeArchFamily::Mistral => {
                let mut spec = TinyLlamaSpec::new(LlamaVariant::Mistral);
                spec.num_layers = self.num_layers;
                spec.hidden_size = self.hidden_size;
                spec.intermediate_size = self.intermediate_size;
                spec.vocab_size = self.vocab_size;
                spec.build_tensors()
            }
            SmokeArchFamily::Gemma => {
                let mut spec = TinyGemmaSpec::new(GemmaVariant::Gemma);
                spec.num_layers = self.num_layers;
                spec.hidden_size = self.hidden_size;
                spec.intermediate_size = self.intermediate_size;
                spec.vocab_size = self.vocab_size;
                spec.build_tensors()
            }
            SmokeArchFamily::Qwen2 => {
                let mut spec = TinyQwenSpec::new(QwenVariant::Qwen2);
                spec.num_layers = self.num_layers;
                spec.hidden_size = self.hidden_size;
                spec.intermediate_size = self.intermediate_size;
                spec.vocab_size = self.vocab_size;
                spec.build_tensors()
            }
            SmokeArchFamily::Bert => self.build_bert_tensors(),
            SmokeArchFamily::Rwkv => self.build_rwkv_tensors(),
            SmokeArchFamily::Mamba2 => self.build_mamba2_tensors(),
        }
    }

    fn push_deepseek2_moe_tensors(
        &self,
        l: usize,
        quant: &QuantScheme,
        tensors: &mut Vec<SyntheticTensor>,
    ) {
        let hidden = self.hidden_size;
        let inter = self.intermediate_size;
        let num_experts = 8usize;

        tensors.push(SyntheticTensor::new(
            format!("model.layers.{l}.mlp.gate.weight"),
            DType::BF16,
            vec![num_experts, hidden],
        ));
        tensors.push(SyntheticTensor::new(
            format!("model.layers.{l}.mlp.gate.expert_bias"),
            DType::BF16,
            vec![num_experts],
        ));
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.mlp.shared_experts.gate_proj"),
            inter,
            hidden,
            quant,
        );
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.mlp.shared_experts.up_proj"),
            inter,
            hidden,
            quant,
        );
        push_linear_proj(
            tensors,
            &format!("model.layers.{l}.mlp.shared_experts.down_proj"),
            hidden,
            inter,
            quant,
        );

        push_stacked_expert_proj(
            tensors,
            &format!("model.layers.{l}.mlp.experts.gate_proj"),
            num_experts,
            inter,
            hidden,
            quant,
        );
        push_stacked_expert_proj(
            tensors,
            &format!("model.layers.{l}.mlp.experts.up_proj"),
            num_experts,
            inter,
            hidden,
            quant,
        );
        push_stacked_expert_proj(
            tensors,
            &format!("model.layers.{l}.mlp.experts.down_proj"),
            num_experts,
            hidden,
            inter,
            quant,
        );
    }

    fn build_deepseek2_tensors(&self) -> Vec<SyntheticTensor> {
        let mut tensors = Vec::with_capacity(64);
        let quant = QuantScheme::Affine4Bit { group_size: 64 };
        let hidden = self.hidden_size;
        let q_lora = 64usize;
        let kv_lora = 64usize;
        let nope_dim = 16usize;
        let rope_dim = 16usize;
        let v_head = 32usize;
        let num_heads = 2usize;

        push_linear_proj(
            &mut tensors,
            "model.embed_tokens",
            self.vocab_size,
            hidden,
            &quant,
        );
        let q_out = num_heads * (nope_dim + rope_dim);
        let kv_down = kv_lora + rope_dim;
        let kv_up = num_heads * (nope_dim + v_head);
        let o_in = num_heads * v_head;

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

            // MLA projections
            push_linear_proj(
                &mut tensors,
                &format!("model.layers.{l}.self_attn.q_a_proj"),
                q_lora,
                hidden,
                &quant,
            );
            tensors.push(SyntheticTensor::new(
                format!("model.layers.{l}.self_attn.q_a_layernorm.weight"),
                DType::BF16,
                vec![q_lora],
            ));
            push_linear_proj(
                &mut tensors,
                &format!("model.layers.{l}.self_attn.q_b_proj"),
                q_out,
                q_lora,
                &quant,
            );
            push_linear_proj(
                &mut tensors,
                &format!("model.layers.{l}.self_attn.kv_a_proj_with_mqa"),
                kv_down,
                hidden,
                &quant,
            );
            tensors.push(SyntheticTensor::new(
                format!("model.layers.{l}.self_attn.kv_a_layernorm.weight"),
                DType::BF16,
                vec![kv_lora],
            ));
            push_linear_proj(
                &mut tensors,
                &format!("model.layers.{l}.self_attn.kv_b_proj"),
                kv_up,
                kv_lora,
                &quant,
            );
            push_linear_proj(
                &mut tensors,
                &format!("model.layers.{l}.self_attn.o_proj"),
                hidden,
                o_in,
                &quant,
            );

            self.push_deepseek2_moe_tensors(l, &quant, &mut tensors);
        }

        tensors.push(SyntheticTensor::new(
            "model.norm.weight",
            DType::BF16,
            vec![hidden],
        ));
        push_linear_proj(&mut tensors, "lm_head", self.vocab_size, hidden, &quant);
        tensors
    }

    fn build_bert_tensors(&self) -> Vec<SyntheticTensor> {
        let mut tensors = Vec::with_capacity(32);
        let hidden = self.hidden_size;
        let inter = self.intermediate_size;
        let vocab = self.vocab_size;
        let quant = QuantScheme::Plain { dtype: DType::BF16 };

        push_linear_proj(
            &mut tensors,
            "embeddings.word_embeddings",
            vocab,
            hidden,
            &quant,
        );
        push_layer_norm(&mut tensors, "embeddings.LayerNorm", hidden);

        for l in 0..self.num_layers {
            for proj in ["query", "key", "value"] {
                push_linear_with_bias(
                    &mut tensors,
                    &format!("encoder.layer.{l}.attention.self.{proj}"),
                    hidden,
                    hidden,
                    &quant,
                );
            }
            push_linear_with_bias(
                &mut tensors,
                &format!("encoder.layer.{l}.attention.output.dense"),
                hidden,
                hidden,
                &quant,
            );
            push_layer_norm(
                &mut tensors,
                &format!("encoder.layer.{l}.attention.output.LayerNorm"),
                hidden,
            );
            push_linear_with_bias(
                &mut tensors,
                &format!("encoder.layer.{l}.intermediate.dense"),
                inter,
                hidden,
                &quant,
            );
            push_linear_with_bias(
                &mut tensors,
                &format!("encoder.layer.{l}.output.dense"),
                hidden,
                inter,
                &quant,
            );
            push_layer_norm(
                &mut tensors,
                &format!("encoder.layer.{l}.output.LayerNorm"),
                hidden,
            );
        }

        push_linear_with_bias(&mut tensors, "classifier", vocab, hidden, &quant);
        tensors
    }

    fn build_mamba2_tensors(&self) -> Vec<SyntheticTensor> {
        let mut tensors = Vec::with_capacity(48);
        let hidden = self.hidden_size;
        let inter = self.intermediate_size;
        let vocab = self.vocab_size;
        let num_heads = 2usize;
        let conv_kernel = 4usize;
        let quant = QuantScheme::Plain { dtype: DType::BF16 };

        push_linear_proj(&mut tensors, "model.embed_tokens", vocab, hidden, &quant);

        for l in 0..self.num_layers {
            tensors.push(SyntheticTensor::new(
                format!("model.layers.{l}.input_layernorm.weight"),
                DType::BF16,
                vec![hidden],
            ));
            tensors.push(SyntheticTensor::new(
                format!("model.layers.{l}.mixer.in_proj.weight"),
                DType::BF16,
                vec![2 * hidden, hidden],
            ));
            tensors.push(SyntheticTensor::new(
                format!("model.layers.{l}.mixer.conv1d.weight"),
                DType::BF16,
                vec![hidden, conv_kernel],
            ));
            tensors.push(SyntheticTensor::new(
                format!("model.layers.{l}.mixer.dt_proj.weight"),
                DType::BF16,
                vec![num_heads, hidden],
            ));
            tensors.push(SyntheticTensor::new(
                format!("model.layers.{l}.mixer.dt_bias"),
                DType::BF16,
                vec![num_heads],
            ));
            tensors.push(SyntheticTensor::new(
                format!("model.layers.{l}.mixer.A_log"),
                DType::BF16,
                vec![num_heads],
            ));
            tensors.push(SyntheticTensor::new(
                format!("model.layers.{l}.mixer.D"),
                DType::BF16,
                vec![num_heads],
            ));
            tensors.push(SyntheticTensor::new(
                format!("model.layers.{l}.mixer.out_proj.weight"),
                DType::BF16,
                vec![hidden, hidden],
            ));
            tensors.push(SyntheticTensor::new(
                format!("model.layers.{l}.post_attention_layernorm.weight"),
                DType::BF16,
                vec![hidden],
            ));

            push_linear_proj(
                &mut tensors,
                &format!("model.layers.{l}.mlp.gate_proj"),
                inter,
                hidden,
                &quant,
            );
            push_linear_proj(
                &mut tensors,
                &format!("model.layers.{l}.mlp.up_proj"),
                inter,
                hidden,
                &quant,
            );
            push_linear_proj(
                &mut tensors,
                &format!("model.layers.{l}.mlp.down_proj"),
                hidden,
                inter,
                &quant,
            );
        }

        tensors.push(SyntheticTensor::new(
            "model.norm.weight",
            DType::BF16,
            vec![hidden],
        ));
        push_linear_proj(&mut tensors, "lm_head", vocab, hidden, &quant);
        tensors
    }

    fn build_rwkv_tensors(&self) -> Vec<SyntheticTensor> {
        let mut tensors = Vec::with_capacity(64);
        let hidden = self.hidden_size;
        let inter = self.intermediate_size;
        let vocab = self.vocab_size;
        let quant = QuantScheme::Plain { dtype: DType::BF16 };

        push_linear_proj(&mut tensors, "model.embed_tokens", vocab, hidden, &quant);

        for l in 0..self.num_layers {
            tensors.push(SyntheticTensor::new(
                format!("model.layers.{l}.input_layernorm.weight"),
                DType::BF16,
                vec![hidden],
            ));
            for vec_suffix in ["time_decay", "time_first", "time_mix", "channel_mix_k"] {
                tensors.push(SyntheticTensor::new(
                    format!("model.layers.{l}.attn.{vec_suffix}"),
                    DType::BF16,
                    vec![hidden],
                ));
            }
            for proj_suffix in [
                "r_proj.weight",
                "k_proj.weight",
                "v_proj.weight",
                "o_proj.weight",
            ] {
                tensors.push(SyntheticTensor::new(
                    format!("model.layers.{l}.attn.{proj_suffix}"),
                    DType::BF16,
                    vec![hidden, hidden],
                ));
            }
            tensors.push(SyntheticTensor::new(
                format!("model.layers.{l}.attn.cm_key.weight"),
                DType::BF16,
                vec![inter, hidden],
            ));
            tensors.push(SyntheticTensor::new(
                format!("model.layers.{l}.attn.cm_value.weight"),
                DType::BF16,
                vec![hidden, inter],
            ));
            tensors.push(SyntheticTensor::new(
                format!("model.layers.{l}.post_attention_layernorm.weight"),
                DType::BF16,
                vec![hidden],
            ));

            push_linear_proj(
                &mut tensors,
                &format!("model.layers.{l}.mlp.gate_proj"),
                inter,
                hidden,
                &quant,
            );
            push_linear_proj(
                &mut tensors,
                &format!("model.layers.{l}.mlp.up_proj"),
                inter,
                hidden,
                &quant,
            );
            push_linear_proj(
                &mut tensors,
                &format!("model.layers.{l}.mlp.down_proj"),
                hidden,
                inter,
                &quant,
            );
        }

        tensors.push(SyntheticTensor::new(
            "model.norm.weight",
            DType::BF16,
            vec![hidden],
        ));
        push_linear_proj(&mut tensors, "lm_head", vocab, hidden, &quant);
        tensors
    }

    /// Writes the synthetic checkpoint (`config.json` + `model.safetensors` with random weights) in `dir`.
    ///
    /// # Errors
    /// Returns [`SmokeMatrixError`] on I/O or encoding error.
    pub fn create_in_dir(&self, dir: &Path) -> Result<PathBuf, SmokeMatrixError> {
        let config_str = self.config_json_string();
        let tensors = self.build_tensors();
        write_random_synthetic_checkpoint(dir, &config_str, &tensors, self.seed)
    }
}

/// Central registry query and dispatcher for smoke matrix generators (`L142.D.2`).
#[derive(Debug, Default)]
pub struct SmokeMatrixRegistry;

impl SmokeMatrixRegistry {
    /// Return all registered smoke matrix architecture families.
    #[must_use]
    pub const fn families() -> &'static [SmokeArchFamily] {
        SmokeArchFamily::ALL
    }

    /// Return all generative smoke matrix architecture families.
    #[must_use]
    pub const fn generative_families() -> &'static [SmokeArchFamily] {
        SmokeArchFamily::GENERATIVE
    }

    /// Checks whether a generator is registered for the specified family.
    #[must_use]
    pub const fn has_generator(family: SmokeArchFamily) -> bool {
        match family {
            SmokeArchFamily::Bailing
            | SmokeArchFamily::DeepSeek2
            | SmokeArchFamily::Llama
            | SmokeArchFamily::Mistral
            | SmokeArchFamily::Gemma
            | SmokeArchFamily::Qwen2
            | SmokeArchFamily::Bert
            | SmokeArchFamily::Rwkv
            | SmokeArchFamily::Mamba2 => true,
        }
    }

    /// Generates a synthetic random-weight checkpoint in `dir` for `family` with default seed.
    ///
    /// # Errors
    /// Returns [`SmokeMatrixError`] if directory creation or file writing fails.
    pub fn generate_checkpoint(
        family: SmokeArchFamily,
        dir: &Path,
    ) -> Result<PathBuf, SmokeMatrixError> {
        Self::generate_checkpoint_with_seed(family, dir, DEFAULT_SMOKE_SEED)
    }

    /// Generates a synthetic random-weight checkpoint in `dir` for `family` with custom seed.
    ///
    /// # Errors
    /// Returns [`SmokeMatrixError`] if directory creation or file writing fails.
    pub fn generate_checkpoint_with_seed(
        family: SmokeArchFamily,
        dir: &Path,
        seed: u64,
    ) -> Result<PathBuf, SmokeMatrixError> {
        if !Self::has_generator(family) {
            return Err(SmokeMatrixError::MissingGenerator(family));
        }
        SmokeCheckpointSpec::new(family)
            .with_seed(seed)
            .create_in_dir(dir)
    }
}

fn push_linear_with_bias(
    tensors: &mut Vec<SyntheticTensor>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    quant: &QuantScheme,
) {
    push_linear_proj(tensors, prefix, out_dim, in_dim, quant);
    tensors.push(SyntheticTensor::new(
        format!("{prefix}.bias"),
        DType::BF16,
        vec![out_dim],
    ));
}

fn push_layer_norm(tensors: &mut Vec<SyntheticTensor>, prefix: &str, dim: usize) {
    tensors.push(SyntheticTensor::new(
        format!("{prefix}.weight"),
        DType::BF16,
        vec![dim],
    ));
    tensors.push(SyntheticTensor::new(
        format!("{prefix}.bias"),
        DType::BF16,
        vec![dim],
    ));
}

fn fill_random_tensor_slice(tensor: &SyntheticTensor, slice: &mut [u8], rng: &mut RomuDuoJrRand) {
    let is_norm = tensor.name.ends_with(".norm.weight")
        || tensor.name.ends_with("_norm.weight")
        || tensor.name.ends_with(".layernorm.weight")
        || tensor.name.ends_with("LayerNorm.weight");
    let is_scale = tensor.name.ends_with(".scales");
    let is_bias = tensor
        .name
        .rsplit_once('.')
        .is_some_and(|(_, suffix)| suffix == "biases" || suffix == "bias");
    let is_embed = tensor.name.contains("embed");
    let is_head = tensor.name.contains("head") || tensor.name.contains("classifier");

    let amplitude = if is_embed {
        1.0 / 16.0
    } else if is_head {
        1.0 / 64.0
    } else {
        1.0 / 1024.0
    };

    if is_norm {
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
    } else if is_scale {
        let scale_val = half::bf16::from_f32(0.02).to_le_bytes();
        for chunk in slice.as_chunks_mut::<2>().0 {
            chunk.copy_from_slice(&scale_val);
        }
    } else if is_bias {
        // Keep zeroes for bias tensors
    } else {
        match tensor.dtype {
            DType::BF16 => {
                for chunk in slice.as_chunks_mut::<2>().0 {
                    let val = half::bf16::from_f32(bf16_exact_signed(rng, amplitude));
                    chunk.copy_from_slice(&val.to_le_bytes());
                }
            }
            DType::U32 => {
                for chunk in slice.as_chunks_mut::<4>().0 {
                    let val = next_u32(rng);
                    chunk.copy_from_slice(&val.to_le_bytes());
                }
            }
            DType::F32 => {
                for chunk in slice.as_chunks_mut::<4>().0 {
                    let val = bf16_exact_signed(rng, amplitude);
                    chunk.copy_from_slice(&val.to_le_bytes());
                }
            }
            _ => {}
        }
    }
}

#[derive(serde::Serialize)]
struct SmokeHeaderMetadata {
    format: &'static str,
    model_type: &'static str,
}

#[derive(serde::Serialize)]
struct SmokeTensorHeaderEntry<'a> {
    dtype: &'static str,
    shape: &'a [usize],
    data_offsets: [usize; 2],
}

#[derive(serde::Serialize)]
#[serde(untagged)]
enum SmokeHeaderEntry<'a> {
    Metadata(SmokeHeaderMetadata),
    Tensor(SmokeTensorHeaderEntry<'a>),
}

/// Writes `config.json` and a deterministic random-weight `model.safetensors` into `dir`.
///
/// Ensures norm layers are initialized to unity (`1.0`) while weight projection tensors
/// receive non-zero, finite pseudo-random values.
///
/// # Errors
/// Returns [`SmokeMatrixError`] on I/O or buffer construction failure.
pub fn write_random_synthetic_checkpoint(
    dir: &Path,
    config_json_str: &str,
    tensors: &[SyntheticTensor],
    seed: u64,
) -> Result<PathBuf, SmokeMatrixError> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), config_json_str.as_bytes())?;

    let mut header: BTreeMap<String, SmokeHeaderEntry<'_>> = BTreeMap::new();
    header.insert(
        "__metadata__".to_owned(),
        SmokeHeaderEntry::Metadata(SmokeHeaderMetadata {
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
        header.insert(
            tensor.name.clone(),
            SmokeHeaderEntry::Tensor(SmokeTensorHeaderEntry {
                dtype: tensor.dtype.as_safetensors_str(),
                shape: &tensor.shape,
                data_offsets: [start, end],
            }),
        );
        current_offset = end;
        total_payload_bytes = total_payload_bytes.saturating_add(byte_size);
    }

    let header_json = serde_json::to_string(&header)?;
    let header_bytes = header_json.as_bytes();
    let header_len =
        u64::try_from(header_bytes.len()).map_err(|e| SmokeMatrixError::Overflow(e.to_string()))?;

    let mut out = Vec::with_capacity(8 + header_bytes.len() + total_payload_bytes);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(header_bytes);

    let payload_start = out.len();
    out.resize(payload_start + total_payload_bytes, 0u8);

    let mut rng = RomuDuoJrRand::with_seed(seed);
    current_offset = 0;
    for tensor in tensors {
        let numel: usize = tensor.shape.iter().product();
        let byte_size = numel.saturating_mul(tensor.dtype.size_bytes());
        let slice_start = payload_start + current_offset;
        let slice_end = slice_start + byte_size;
        let slice = out
            .get_mut(slice_start..slice_end)
            .ok_or_else(|| SmokeMatrixError::MissingPayloadSlice(tensor.name.clone()))?;

        fill_random_tensor_slice(tensor, slice, &mut rng);
        current_offset += byte_size;
    }

    std::fs::write(dir.join("model.safetensors"), &out)?;
    Ok(dir.to_path_buf())
}
