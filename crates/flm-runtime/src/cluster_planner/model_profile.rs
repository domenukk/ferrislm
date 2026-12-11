//! Architecture-exact per-layer memory, active-bandwidth, state-cache, and shard-file profiling
//! for multi-phone pipeline planning.

use std::path::Path;

use flm_common::{AttentionSpec, Error, MlpSpec, ModelSpec, QuantScheme, Result};
use flm_model::arch::ArchRegistry;
use flm_safetensors::{FILE_MODEL_SAFETENSORS, FILE_SAFETENSORS_INDEX};
use serde::{Deserialize, Serialize};

use super::{
    checkpoint_scan::{
        GGUF_FILE_EXTENSION, apply_safetensors_index, apply_single_safetensors_header,
        find_first_gguf_in_dir, profile_gguf_file,
    },
    f64_to_u64_ceil, u64_to_f64, usize_to_f64,
};

/// Effective bits per weight for `Q2_K` (`84 B / 256` weights = `2.625` bpw).
pub const BITS_PER_WEIGHT_Q2_K: f64 = 2.625;
/// Effective bits per weight for `Q3_K` (`110 B / 256` weights = `3.4375` bpw).
pub const BITS_PER_WEIGHT_Q3_K: f64 = 3.4375;
/// Effective bits per weight for `IQ4_XS` (`136 B / 256` weights = `4.25` bpw).
pub const BITS_PER_WEIGHT_IQ4_XS: f64 = 4.25;
/// Effective bits per weight for `Q4_K` / 4-bit group-64 affine (`144 B / 256` weights = `4.5` bpw).
pub const BITS_PER_WEIGHT_Q4_K: f64 = 4.5;
/// Effective bits per weight for `Q5_K` (`176 B / 256` weights = `5.5` bpw).
pub const BITS_PER_WEIGHT_Q5_K: f64 = 5.5;
/// Effective bits per weight for `Q6_K` (`210 B / 256` weights = `6.5625` bpw).
pub const BITS_PER_WEIGHT_Q6_K: f64 = 6.5625;
/// Effective bits per weight for `FP8 E4M3` (`8.0` bpw).
pub const BITS_PER_WEIGHT_FP8: f64 = 8.0;
/// Effective bits per weight for `Q8_0` / 8-bit affine (`34 B / 32` weights = `8.5` bpw).
pub const BITS_PER_WEIGHT_Q8_0: f64 = 8.5;
/// Effective bits per weight for unquantized `BF16` / `F16` (`16.0` bpw).
pub const BITS_PER_WEIGHT_BF16: f64 = 16.0;

/// Built-in preset identifier for `DeepSeek-V3` / `DeepSeek-R1` (`671B` total, `~37B` active, 61 layers).
pub const PRESET_DEEPSEEK_V3_671B: &str = "deepseek-v3-671b";
/// Built-in preset identifier for `Qwen3-Next-80B-A3B` / `Qwen Flash` (`80B` total, `~3B` active, 48 layers).
pub const PRESET_QWEN3_NEXT_80B_A3B: &str = "qwen3-next-80b-a3b";
/// Built-in preset identifier for `Qwen3.5-397B-A17B` (`397B` total, `~17B` active, 60 layers).
pub const PRESET_QWEN3_5_397B_A17B: &str = "qwen3.5-397b-a17b";
/// Built-in preset identifier for `Qwen 3.8 Flash Next` (`qwen4exp`, 48 layers: 36 GDN + 12 QSA,
/// `hidden=2560`, `hc_count=4` -> `10_240` wire residual, `512` experts `top-10`, `blk.1` PLE).
pub const PRESET_QWEN3_8_FLASH_NEXT: &str = "qwen3.8-flash-next";
/// Canonical GGUF architecture identifier for `Qwen 3.8 Flash Next` (`qwen4exp`).
pub const ARCH_QWEN4EXP: &str = "qwen4exp";
/// Default zero-based decoder layer hosting the 16-head `per_layer_token_embd` table in `qwen4exp` (`1`).
pub const DEFAULT_QWEN4EXP_PLE_LAYER: usize = 1;
/// Hyper-connection stream multiplier in `qwen4exp` (`4`, yielding `4 * 2560 = 10_240` wire dim).
pub const QWEN4EXP_DEFAULT_HC_COUNT: usize = 4;
/// Disk size of `qwen4exp` `per_layer_token_embd` at `Q4_0` (`28.8 GiB`).
pub const QWEN4EXP_PLE_TABLE_Q4_0_BYTES: u64 = (288_u64 * 1024 * 1024 * 1024).div_euclid(10);
/// Disk size of `qwen4exp` `per_layer_token_embd` at `Q8_0` (`54.4 GiB`).
pub const QWEN4EXP_PLE_TABLE_Q8_0_BYTES: u64 = (544_u64 * 1024 * 1024 * 1024).div_euclid(10);
/// Resident size of the 1-layer `qwen4exp` native `MTP` module at `Q4_0` (`2.2 GiB`).
pub const QWEN4EXP_MTP_Q4_0_BYTES: u64 = (22_u64 * 1024 * 1024 * 1024).div_euclid(10);

const fn default_hc_count_one() -> usize {
    1
}

const CONFIG_JSON_FILENAME: &str = "config.json";
const F32_BYTES_U64: u64 = 4;
const BF16_BYTES_U64: u64 = 2;
const SWIGLU_MATRIX_COUNT: u64 = 3;

/// Per-layer sequence state mechanism governing how memory scales with context length.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LayerStateKind {
    /// Multi-head Latent Attention (`DeepSeek-V2/V3/R1`, `Bailing`): stores a single compressed
    /// `latent_dim = kv_lora_rank + qk_rope_head_dim` vector per token (`576` dims on `DeepSeek-V3`).
    Mla {
        /// Compressed KV + decoupled RoPE dimension stored per token.
        latent_dim: usize,
    },
    /// Constant-size `O(1)` linear recurrent + short-conv state (`Qwen3-Next` / `Qwen3.5` Gated
    /// `DeltaNet`, `KDA`, `Mamba-2`, `RWKV-7`): zero growth with context length.
    LinearRecurrent {
        /// Fixed per-session recurrent + causal convolution state size in bytes.
        fixed_state_bytes: u64,
    },
    /// Standard or sliding-window grouped-query KV cache (`2 * kv_heads * head_dim` elems/token).
    KvAttention {
        /// Number of key/value heads.
        kv_heads: usize,
        /// Per-head dimension.
        head_dim: usize,
        /// Optional sliding-window cap (`None` for full global attention).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sliding_window: Option<usize>,
    },
}

impl LayerStateKind {
    /// Exact state memory footprint in bytes for `context_len` tokens across `sessions` concurrent
    /// session slots at `kv_elem_bytes` per cached KV scalar (`2` for bf16/f16, `1` for q8).
    #[must_use]
    pub const fn state_bytes_for_context(
        self,
        context_len: usize,
        kv_elem_bytes: usize,
        sessions: usize,
    ) -> u64 {
        let sess = if sessions == 0 { 1 } else { sessions } as u64;
        let elem = if kv_elem_bytes == 0 { 2 } else { kv_elem_bytes } as u64;
        let ctx = context_len as u64;
        let single_session = match self {
            Self::Mla { latent_dim } => {
                (latent_dim as u64).saturating_mul(elem).saturating_mul(ctx)
            }
            Self::LinearRecurrent { fixed_state_bytes } => fixed_state_bytes,
            Self::KvAttention {
                kv_heads,
                head_dim,
                sliding_window,
            } => {
                let effective_ctx = match sliding_window {
                    Some(win) if win > 0 && (win as u64) < ctx => win as u64,
                    _ => ctx,
                };
                2_u64
                    .saturating_mul(kv_heads as u64)
                    .saturating_mul(head_dim as u64)
                    .saturating_mul(elem)
                    .saturating_mul(effective_ctx)
            }
        };
        single_session.saturating_mul(sess)
    }
}

/// Cost and residency profile of a single transformer decoder layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerCostProfile {
    /// Zero-based global decoder layer index.
    pub layer_index: usize,
    /// Sequence state storage mechanism for this layer.
    pub attention_kind: LayerStateKind,
    /// `true` when this layer contains a sparse Mixture-of-Experts FFN block.
    pub is_moe: bool,
    /// Total number of routed experts in this layer (`0` for dense layers).
    pub total_experts: usize,
    /// Number of routed experts activated per token (`0` for dense layers).
    pub active_experts: usize,
    /// Total resident weight bytes that must stay loaded for this layer.
    pub resident_weight_bytes: u64,
    /// Weight bytes actually read from phone DRAM per single-token decode step (for MoE: attention
    /// + norms + router + shared experts + `active_experts / total_experts` of routed experts).
    pub active_weight_bytes_per_token: u64,
    /// Checkpoint shard filenames containing tensors for this layer (empty when analytical-only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shard_files: Vec<String>,
}

impl LayerCostProfile {
    /// Exact state memory footprint in bytes for `context_len` tokens across `sessions` slots.
    #[must_use]
    pub const fn state_bytes_for_context(
        &self,
        context_len: usize,
        kv_elem_bytes: usize,
        sessions: usize,
    ) -> u64 {
        self.attention_kind
            .state_bytes_for_context(context_len, kv_elem_bytes, sessions)
    }
}

/// Architecture-exact per-layer sharding profile of a causal language model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelShardingProfile {
    /// Display or directory name of the profiled model.
    pub model_name: String,
    /// Canonical architecture identifier (e.g. `"deepseek_v3"`, `"qwen3_next"`, `"qwen3_5_moe"`).
    pub architecture: String,
    /// Effective average bits per weight (`4.5` for `Q4_K`, `3.4375` for `Q3_K`, `16.0` for `BF16`).
    pub bits_per_weight: f64,
    /// Model hidden size ($D$).
    pub hidden_size: usize,
    /// Hyper-connection residual stream multiplier (`1` standard; `4` on `qwen4exp` -> `10_240` wire dim).
    #[serde(default = "default_hc_count_one")]
    pub hc_count: usize,
    /// Vocabulary size ($V$).
    pub vocab_size: usize,
    /// Maximum context length advertised by the checkpoint.
    pub max_position_embeddings: usize,
    /// Whether `lm_head` shares storage with `embed_tokens`.
    pub tie_word_embeddings: bool,
    /// Resident weight bytes of the token embedding table (`embed_tokens`).
    pub embed_weight_bytes: u64,
    /// Resident weight bytes of final `RMSNorm` + `lm_head` (`RMSNorm` only when tied).
    pub head_weight_bytes: u64,
    /// Number of in-model Multi-Token Prediction (`MTP` / `nextn`) predictor layers (`0` if absent).
    #[serde(default)]
    pub mtp_layers: usize,
    /// Resident weight bytes of in-model `MTP` / `nextn` predictor layer(s) hosted on the head node.
    #[serde(default)]
    pub mtp_bytes: u64,
    /// Zero-based decoder layer indices injecting the sparse `per_layer_token_embd` n-gram table
    /// (`vec![1]` on `qwen4exp`, empty on models without a sparse PLE table).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ple_layers: Vec<usize>,
    /// On-disk byte size of `per_layer_token_embd` (`28.8 GiB` `Q4_0` / `54.4 GiB` `Q8_0` on `qwen4exp`),
    /// stored strictly on the device(s) assigned `ple_layers`.
    #[serde(default)]
    pub ple_table_bytes: u64,
    /// Shard filenames required to load `embed_tokens`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub embed_shard_files: Vec<String>,
    /// Shard filenames required to load `model.norm` and `lm_head`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub head_shard_files: Vec<String>,
    /// Shard filenames required to load in-model `MTP` / `nextn` predictor layers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mtp_shard_files: Vec<String>,
    /// Shard filenames required to store `per_layer_token_embd` (assigned strictly to `ple_layers` owners).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ple_shard_files: Vec<String>,
    /// Ordered per-layer profiles for `0..num_layers`.
    pub layers: Vec<LayerCostProfile>,
}

/// Alias for [`ModelShardingProfile`] exposing exact per-layer and native `MTP` cluster sizing.
pub type ClusterModelProfile = ModelShardingProfile;

struct HybridQwenMoeParams {
    name: &'static str,
    arch: &'static str,
    num_layers: usize,
    hidden_size: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    full_attn_interval: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    lin_k_heads: usize,
    lin_k_dim: usize,
    lin_v_heads: usize,
    lin_v_dim: usize,
    lin_conv_kernel: usize,
    num_experts: usize,
    top_k: usize,
    moe_inter: usize,
    shared_inter: usize,
}

impl ModelShardingProfile {
    /// Total number of transformer decoder layers.
    #[must_use]
    pub const fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Effective inter-stage residual wire dimension (`hidden_size * max(1, hc_count)`; `10_240` on `qwen4exp`).
    #[must_use]
    pub const fn wire_residual_dim(&self) -> usize {
        let mult = if self.hc_count == 0 { 1 } else { self.hc_count };
        self.hidden_size.saturating_mul(mult)
    }

    /// Returns `true` when `[start, end)` contains at least one sparse `ple_layers` index.
    #[must_use]
    pub fn range_contains_ple_layer(&self, start: usize, end: usize) -> bool {
        start < end
            && self.ple_table_bytes > 0
            && self.ple_layers.iter().any(|&idx| idx >= start && idx < end)
    }

    /// Total resident model weight bytes across embeddings, all decoder layers, and output head.
    #[must_use]
    pub fn total_resident_weight_bytes(&self) -> u64 {
        let layer_sum = self
            .layers
            .iter()
            .fold(0_u64, |acc, l| acc.saturating_add(l.resident_weight_bytes));
        self.embed_weight_bytes
            .saturating_add(layer_sum)
            .saturating_add(self.head_weight_bytes)
    }

    /// Total active weight bytes read from DRAM per single-token decode across all layers + head.
    #[must_use]
    pub fn total_active_weight_bytes_per_token(&self) -> u64 {
        let layer_sum = self.layers.iter().fold(0_u64, |acc, l| {
            acc.saturating_add(l.active_weight_bytes_per_token)
        });
        let head_read = if self.tie_word_embeddings {
            self.embed_weight_bytes
                .saturating_add(self.head_weight_bytes)
        } else {
            self.head_weight_bytes
        };
        layer_sum.saturating_add(head_read)
    }

    /// Total KV + recurrent state bytes across all layers for `context_len` tokens and `sessions`.
    #[must_use]
    pub fn total_state_bytes(
        &self,
        context_len: usize,
        kv_elem_bytes: usize,
        sessions: usize,
    ) -> u64 {
        self.layers.iter().fold(0_u64, |acc, layer| {
            acc.saturating_add(layer.state_bytes_for_context(context_len, kv_elem_bytes, sessions))
        })
    }

    /// Looks up a built-in reference profile by preset slug (`deepseek-v3-671b`,
    /// `qwen3-next-80b-a3b` / `qwen-flash`, `qwen3.5-397b-a17b`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] on unknown preset names or invalid `bits_per_weight`.
    pub fn from_preset(preset: &str, bits_per_weight: f64) -> Result<Self> {
        validate_bits_per_weight(bits_per_weight)?;
        match preset.trim().to_ascii_lowercase().as_str() {
            "deepseek-v3-671b" | "deepseek-v3" | "deepseek-r1" | "deepseek-r1-671b" => {
                Ok(Self::deepseek_v3_671b(bits_per_weight))
            }
            "qwen3-next-80b-a3b" | "qwen3-next" | "qwen-flash" | "qwen3-flash" => {
                Ok(Self::qwen3_next_80b_a3b(bits_per_weight))
            }
            "qwen3.5-397b-a17b" | "qwen3_5-397b-a17b" | "qwen3.5-397b" => {
                Ok(Self::qwen3_5_397b_a17b(bits_per_weight))
            }
            "qwen3.8-flash-next"
            | "qwen3_8-flash-next"
            | "qwen-3.8-flash-next"
            | "qwen3.8-flash"
            | "qwen4exp" => Ok(Self::qwen3_8_flash_next(bits_per_weight)),
            other => Err(Error::Config(format!(
                "unknown cluster planner model preset '{other}'; expected '{PRESET_DEEPSEEK_V3_671B}', '{PRESET_QWEN3_NEXT_80B_A3B}', '{PRESET_QWEN3_5_397B_A17B}', or '{PRESET_QWEN3_8_FLASH_NEXT}'"
            ))),
        }
    }

    /// Reference architecture profile for **DeepSeek-V3 / DeepSeek-R1 671B-A37B**:
    /// 61 layers (`0..3` dense `inter=18432`, `3..61` MoE with `256` routed + `1` shared expert
    /// `moe_inter=2048`, `top_k=8`), MLA (`kv_lora_rank=512`, `qk_rope_head_dim=64`,
    /// `q_lora_rank=1536`, `qk_nope_head_dim=128`, `v_head_dim=128`, `num_heads=128`),
    /// `hidden=7168`, `vocab=129280`.
    #[must_use]
    pub fn deepseek_v3_671b(bits_per_weight: f64) -> Self {
        let bpw = sanitize_bpw(bits_per_weight);
        let hidden: u64 = 7168;
        let vocab: u64 = 129_280;
        let num_layers: usize = 61;
        let dense_prefix: usize = 3;
        let dense_inter: u64 = 18_432;
        let moe_inter: u64 = 2048;
        let n_routed: usize = 256;
        let top_k: usize = 8;
        let n_heads: u64 = 128;
        let q_lora: u64 = 1536;
        let kv_lora: u64 = 512;
        let nope_dim: u64 = 128;
        let rope_dim: u64 = 64;
        let v_dim: u64 = 128;

        let q_down_params = hidden * q_lora;
        let q_up_params = q_lora * n_heads * (nope_dim + rope_dim);
        let kv_down_params = hidden * (kv_lora + rope_dim);
        let kv_up_params = kv_lora * n_heads * (nope_dim + v_dim);
        let o_params = (n_heads * v_dim) * hidden;
        let mla_quant_params =
            q_down_params + q_up_params + kv_down_params + kv_up_params + o_params;
        let layer_norm_bytes = (2 * hidden + q_lora + kv_lora) * F32_BYTES_U64;
        let mla_bytes = params_to_bytes(mla_quant_params, bpw).saturating_add(layer_norm_bytes);

        let dense_mlp_bytes = params_to_bytes(SWIGLU_MATRIX_COUNT * hidden * dense_inter, bpw);
        let one_expert_bytes = params_to_bytes(SWIGLU_MATRIX_COUNT * hidden * moe_inter, bpw);
        let router_bytes =
            (n_routed as u64) * hidden * BF16_BYTES_U64 + (n_routed as u64) * F32_BYTES_U64;
        let shared_bytes = one_expert_bytes;
        let all_routed_bytes = one_expert_bytes.saturating_mul(n_routed as u64);
        let active_routed_bytes = one_expert_bytes.saturating_mul(top_k as u64);

        let mla_state = LayerStateKind::Mla {
            latent_dim: 512 + 64,
        };
        let mut layers = Vec::with_capacity(num_layers);
        for layer_index in 0..num_layers {
            if layer_index < dense_prefix {
                let total = mla_bytes.saturating_add(dense_mlp_bytes);
                layers.push(LayerCostProfile {
                    layer_index,
                    attention_kind: mla_state,
                    is_moe: false,
                    total_experts: 0,
                    active_experts: 0,
                    resident_weight_bytes: total,
                    active_weight_bytes_per_token: total,
                    shard_files: Vec::new(),
                });
            } else {
                let base_non_routed = mla_bytes
                    .saturating_add(router_bytes)
                    .saturating_add(shared_bytes);
                layers.push(LayerCostProfile {
                    layer_index,
                    attention_kind: mla_state,
                    is_moe: true,
                    total_experts: n_routed,
                    active_experts: top_k,
                    resident_weight_bytes: base_non_routed.saturating_add(all_routed_bytes),
                    active_weight_bytes_per_token: base_non_routed
                        .saturating_add(active_routed_bytes),
                    shard_files: Vec::new(),
                });
            }
        }

        let embed_bytes = params_to_bytes(vocab * hidden, bpw);
        let head_bytes = embed_bytes.saturating_add(hidden * F32_BYTES_U64);
        // DeepSeek-V3/R1 layer 61 native `nextn` MTP block: `enorm` + `hnorm` + `shared_head.norm`
        // + `eh_proj` (`[7168, 14336]`) + 1 full MLA + 256-expert MoE + shared-expert block
        // (sharing trunk `embed_tokens` and `lm_head`).
        let mtp_fusion_bytes =
            params_to_bytes(2 * hidden * hidden, bpw).saturating_add(3 * hidden * F32_BYTES_U64);
        let mtp_decoder_bytes = mla_bytes
            .saturating_add(router_bytes)
            .saturating_add(shared_bytes)
            .saturating_add(all_routed_bytes);
        let mtp_bytes = mtp_fusion_bytes.saturating_add(mtp_decoder_bytes);
        Self {
            model_name: PRESET_DEEPSEEK_V3_671B.to_owned(),
            architecture: flm_common::ARCH_DEEPSEEK_V3.to_owned(),
            bits_per_weight: bpw,
            hidden_size: 7168,
            hc_count: 1,
            vocab_size: 129_280,
            max_position_embeddings: 163_840,
            tie_word_embeddings: false,
            embed_weight_bytes: embed_bytes,
            head_weight_bytes: head_bytes,
            mtp_layers: 1,
            mtp_bytes,
            ple_layers: Vec::new(),
            ple_table_bytes: 0,
            embed_shard_files: Vec::new(),
            head_shard_files: Vec::new(),
            mtp_shard_files: Vec::new(),
            ple_shard_files: Vec::new(),
            layers,
        }
    }

    /// Reference architecture profile for **`Qwen3-Next` 80B-A3B (Qwen Flash)**:
    /// 48 layers with 3:1 hybrid Gated `DeltaNet` (`36` constant-state layers) + gated Full-Attention
    /// GQA (`12` layers, `kv_heads=2`, `head_dim=256`), `512` routed experts (`top_k=10`) + `1`
    /// shared expert (`moe_inter=512`), `hidden=2048`, `vocab=151936`, `256K` context.
    #[must_use]
    pub fn qwen3_next_80b_a3b(bits_per_weight: f64) -> Self {
        build_hybrid_qwen_moe_profile(
            &HybridQwenMoeParams {
                name: PRESET_QWEN3_NEXT_80B_A3B,
                arch: "qwen3_next",
                num_layers: 48,
                hidden_size: 2048,
                vocab_size: 151_936,
                max_position_embeddings: 262_144,
                full_attn_interval: 4,
                q_heads: 16,
                kv_heads: 2,
                head_dim: 256,
                lin_k_heads: 16,
                lin_k_dim: 128,
                lin_v_heads: 32,
                lin_v_dim: 128,
                lin_conv_kernel: 4,
                num_experts: 512,
                top_k: 10,
                moe_inter: 512,
                shared_inter: 512,
            },
            bits_per_weight,
        )
    }

    /// Reference architecture profile for **`Qwen3.5` 397B-A17B**:
    /// 60 layers with 3:1 hybrid Gated `DeltaNet` (`45` constant-state layers) + gated Full-Attention
    /// GQA (`15` layers, `kv_heads=2`, `head_dim=256`), `512` routed experts (`top_k=10`) + `1`
    /// shared expert (`moe_inter=1024`), `hidden=4096`, `vocab=248320`, `256K` context.
    #[must_use]
    pub fn qwen3_5_397b_a17b(bits_per_weight: f64) -> Self {
        build_hybrid_qwen_moe_profile(
            &HybridQwenMoeParams {
                name: PRESET_QWEN3_5_397B_A17B,
                arch: flm_common::ARCH_QWEN35_MOE,
                num_layers: 60,
                hidden_size: 4096,
                vocab_size: 248_320,
                max_position_embeddings: 262_144,
                full_attn_interval: 4,
                q_heads: 32,
                kv_heads: 2,
                head_dim: 256,
                lin_k_heads: 16,
                lin_k_dim: 128,
                lin_v_heads: 64,
                lin_v_dim: 128,
                lin_conv_kernel: 4,
                num_experts: 512,
                top_k: 10,
                moe_inter: 1024,
                shared_inter: 1024,
            },
            bits_per_weight,
        )
    }

    /// Reference architecture profile for **`Qwen 3.8 Flash Next` (`qwen4exp`)**:
    /// 48 layers (`36` Gated `DeltaNet` + `12` QSA indexed attention layers), `hidden=2560`,
    /// `hc_count=4` (`10_240` flattened wire residual), `512` routed experts (`top_k=10`,
    /// `moe_inter=640`) + `1` shared expert, `ple_layers=[1]` hosting the `28.8 GiB` `Q4_0`
    /// (`54.4 GiB` `Q8_0`) 16-head `per_layer_token_embd` n-gram table, and `1` `MTP` layer
    /// (`2.2 GiB` `Q4_0`).
    #[must_use]
    pub fn qwen3_8_flash_next(bits_per_weight: f64) -> Self {
        let bpw = sanitize_bpw(bits_per_weight);
        let mut profile = build_hybrid_qwen_moe_profile(
            &HybridQwenMoeParams {
                name: PRESET_QWEN3_8_FLASH_NEXT,
                arch: ARCH_QWEN4EXP,
                num_layers: 48,
                hidden_size: 2560,
                vocab_size: 248_320,
                max_position_embeddings: 262_144,
                full_attn_interval: 4,
                q_heads: 24,
                kv_heads: 2,
                head_dim: 256,
                lin_k_heads: 16,
                lin_k_dim: 128,
                lin_v_heads: 48,
                lin_v_dim: 128,
                lin_conv_kernel: 4,
                num_experts: 512,
                top_k: 10,
                moe_inter: 640,
                shared_inter: 640,
            },
            bpw,
        );
        profile.hc_count = QWEN4EXP_DEFAULT_HC_COUNT;
        profile.ple_layers = vec![DEFAULT_QWEN4EXP_PLE_LAYER];
        profile.ple_table_bytes = estimate_qwen4exp_ple_table_bytes(bpw);
        profile.mtp_layers = 1;
        profile.mtp_bytes = estimate_qwen4exp_mtp_bytes(bpw);
        profile
    }

    /// Builds an exact analytical per-layer sharding profile directly from a [`ModelSpec`].
    #[must_use]
    pub fn from_model_spec(name: &str, spec: &ModelSpec, bits_per_weight: f64) -> Self {
        let bpw = sanitize_bpw(bits_per_weight);
        let hidden = spec.dims.hidden_size;
        let vocab = spec.dims.vocab_size;
        let hidden_u64 = hidden as u64;
        let vocab_u64 = vocab as u64;
        let norm_pair_bytes = 2_u64
            .saturating_mul(hidden_u64)
            .saturating_mul(F32_BYTES_U64);

        let mut layers = Vec::with_capacity(spec.layers.len());
        for (layer_index, plan) in spec.layers.iter().enumerate() {
            let (attention_kind, attn_bytes) = match spec.attn_cfgs.get(plan.attn_cfg.get()) {
                Some(attn) => profile_attention_spec(attn, hidden_u64, bpw, spec.arch),
                None => (
                    LayerStateKind::KvAttention {
                        kv_heads: 1,
                        head_dim: hidden,
                        sliding_window: None,
                    },
                    0,
                ),
            };
            let (is_moe, total_experts, active_experts, mlp_resident, mlp_active) =
                match spec.mlp_cfgs.get(plan.mlp_cfg.get()) {
                    Some(mlp) => profile_mlp_spec(mlp, hidden_u64, bpw),
                    None => (false, 0, 0, 0, 0),
                };
            let base = norm_pair_bytes.saturating_add(attn_bytes);
            layers.push(LayerCostProfile {
                layer_index,
                attention_kind,
                is_moe,
                total_experts,
                active_experts,
                resident_weight_bytes: base.saturating_add(mlp_resident),
                active_weight_bytes_per_token: base.saturating_add(mlp_active),
                shard_files: Vec::new(),
            });
        }

        let embed_weight_bytes = params_to_bytes(vocab_u64.saturating_mul(hidden_u64), bpw);
        let final_norm_bytes = hidden_u64.saturating_mul(F32_BYTES_U64);
        let head_weight_bytes = if spec.dims.tie_word_embeddings {
            final_norm_bytes
        } else {
            embed_weight_bytes.saturating_add(final_norm_bytes)
        };

        Self {
            model_name: name.to_owned(),
            architecture: spec.arch.as_str().to_owned(),
            bits_per_weight: bpw,
            hidden_size: hidden,
            hc_count: 1,
            vocab_size: vocab,
            max_position_embeddings: spec.dims.max_position_embeddings,
            tie_word_embeddings: spec.dims.tie_word_embeddings,
            embed_weight_bytes,
            head_weight_bytes,
            mtp_layers: 0,
            mtp_bytes: 0,
            ple_layers: Vec::new(),
            ple_table_bytes: 0,
            embed_shard_files: Vec::new(),
            head_shard_files: Vec::new(),
            mtp_shard_files: Vec::new(),
            ple_shard_files: Vec::new(),
            layers,
        }
    }

    /// Analytical estimate of a single in-model `MTP` predictor module's resident bytes (full-attn
    /// + MLP decoder layer + `[H, 2*H]` `eh_proj`/`fc` + 3 `RMSNorm` vectors).
    #[must_use]
    pub fn estimate_single_mtp_module_bytes(&self) -> u64 {
        let h = self.hidden_size as u64;
        let fusion = params_to_bytes(
            2_u64.saturating_mul(h).saturating_mul(h),
            self.bits_per_weight,
        )
        .saturating_add(3_u64.saturating_mul(h).saturating_mul(F32_BYTES_U64));
        let ref_layer = self
            .layers
            .iter()
            .rev()
            .find(|l| !matches!(l.attention_kind, LayerStateKind::LinearRecurrent { .. }))
            .or_else(|| self.layers.last())
            .map_or(0, |l| l.resident_weight_bytes);
        fusion.saturating_add(ref_layer)
    }

    /// Profiles a model directory (or single `.gguf` file) strictly from metadata and tensor
    /// headers (`config.json`, optional `model.safetensors.index.json`, `.safetensors` 8-byte+JSON
    /// headers, or `.gguf` header) without loading weight payloads into RAM.
    ///
    /// # Errors
    /// Returns [`Error`] if `dir` does not contain a readable `config.json` or `.gguf` file,
    /// architecture resolution fails, or header metadata is malformed.
    pub fn from_model_dir(
        dir: &Path,
        arch_hint: Option<&str>,
        weight_bits_override: Option<f64>,
    ) -> Result<Self> {
        if let Some(override_bpw) = weight_bits_override {
            validate_bits_per_weight(override_bpw)?;
        }
        let model_name = dir
            .file_name()
            .and_then(|os| os.to_str())
            .unwrap_or("model")
            .to_owned();

        if dir.is_file()
            && dir
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case(GGUF_FILE_EXTENSION))
        {
            return profile_gguf_file(dir, &model_name, arch_hint, weight_bits_override);
        }

        let config_path = dir.join(CONFIG_JSON_FILENAME);
        if !config_path.is_file() {
            if let Some(gguf_file) = find_first_gguf_in_dir(dir)? {
                return profile_gguf_file(&gguf_file, &model_name, arch_hint, weight_bits_override);
            }
            return Err(Error::Config(format!(
                "model directory '{}' contains neither '{CONFIG_JSON_FILENAME}' nor a '.{GGUF_FILE_EXTENSION}' checkpoint",
                dir.display()
            )));
        }

        let config_bytes = std::fs::read(&config_path)?;
        let config_val: serde_json::Value =
            serde_json::from_slice(&config_bytes).map_err(|err| {
                Error::Config(format!("failed parsing '{}': {err}", config_path.display()))
            })?;
        let adapter = ArchRegistry::resolve(arch_hint, &config_val)
            .map_err(|err| Error::Config(err.to_string()))?;
        let spec = adapter
            .spec(&config_val)
            .map_err(|err| Error::Config(err.to_string()))?;
        let default_bpw =
            weight_bits_override.unwrap_or_else(|| quant_scheme_bits_per_weight(spec.quant));
        let mut profile = Self::from_model_spec(&model_name, &spec, default_bpw);
        if let Some(cfg_mtp_layers) = extract_config_mtp_layers(&config_val)
            && cfg_mtp_layers > 0
        {
            profile.mtp_layers = cfg_mtp_layers;
            profile.mtp_bytes = profile
                .estimate_single_mtp_module_bytes()
                .saturating_mul(cfg_mtp_layers as u64);
        }

        let index_path = dir.join(FILE_SAFETENSORS_INDEX);
        let single_path = dir.join(FILE_MODEL_SAFETENSORS);
        if index_path.is_file() {
            apply_safetensors_index(
                dir,
                &index_path,
                &mut profile,
                weight_bits_override.is_none(),
            )?;
        } else if single_path.is_file() {
            apply_single_safetensors_header(
                &single_path,
                &mut profile,
                weight_bits_override.is_none(),
            )?;
        }
        Ok(profile)
    }
}

fn build_hybrid_qwen_moe_profile(
    p: &HybridQwenMoeParams,
    bits_per_weight: f64,
) -> ModelShardingProfile {
    let bpw = sanitize_bpw(bits_per_weight);
    let h = p.hidden_size as u64;
    let vocab = p.vocab_size as u64;

    // Gated Full-Attention GQA: q_proj has 2x output channels (query + sigmoid output gate).
    let q_dim = (p.q_heads * p.head_dim) as u64;
    let kv_dim = (p.kv_heads * p.head_dim) as u64;
    let gqa_params = (2 * q_dim + 2 * kv_dim) * h + q_dim * h;
    let gqa_norm_bytes = (2 * h + 2 * (p.head_dim as u64)) * F32_BYTES_U64;
    let gqa_bytes = params_to_bytes(gqa_params, bpw).saturating_add(gqa_norm_bytes);
    let gqa_state = LayerStateKind::KvAttention {
        kv_heads: p.kv_heads,
        head_dim: p.head_dim,
        sliding_window: None,
    };

    // Gated DeltaNet linear attention: q/k (`lin_k_heads * lin_k_dim`), v/z (`lin_v_heads * lin_v_dim`),
    // beta/alpha (`2 * lin_v_heads`), depthwise short conv over `q+k+v`, and `out_proj`.
    let k_total = (p.lin_k_heads * p.lin_k_dim) as u64;
    let v_total = (p.lin_v_heads * p.lin_v_dim) as u64;
    let conv_channels = 2 * k_total + v_total;
    let gdn_quant_params = (2 * k_total + 2 * v_total) * h + v_total * h;
    let gdn_aux_bytes = (2 * (p.lin_v_heads as u64) * h) * BF16_BYTES_U64
        + conv_channels * (p.lin_conv_kernel as u64) * BF16_BYTES_U64
        + (2 * h + (p.lin_v_dim as u64) + 2 * (p.lin_v_heads as u64)) * F32_BYTES_U64;
    let gdn_bytes = params_to_bytes(gdn_quant_params, bpw).saturating_add(gdn_aux_bytes);
    let ssm_state_bytes = (p.lin_v_heads as u64)
        .saturating_mul(p.lin_k_dim as u64)
        .saturating_mul(p.lin_v_dim as u64)
        .saturating_mul(F32_BYTES_U64);
    let conv_state_bytes = conv_channels
        .saturating_mul(p.lin_conv_kernel.saturating_sub(1) as u64)
        .saturating_mul(F32_BYTES_U64);
    let gdn_state = LayerStateKind::LinearRecurrent {
        fixed_state_bytes: ssm_state_bytes.saturating_add(conv_state_bytes),
    };

    // Sparse MoE block: `num_experts` routed (`top_k` active) + 1 gated shared expert.
    let one_routed_bytes = params_to_bytes(SWIGLU_MATRIX_COUNT * h * (p.moe_inter as u64), bpw);
    let shared_bytes = params_to_bytes(SWIGLU_MATRIX_COUNT * h * (p.shared_inter as u64), bpw)
        .saturating_add(h * BF16_BYTES_U64);
    let router_bytes = (p.num_experts as u64) * h * BF16_BYTES_U64;
    let all_routed_bytes = one_routed_bytes.saturating_mul(p.num_experts as u64);
    let active_routed_bytes = one_routed_bytes.saturating_mul(p.top_k as u64);

    let interval = p.full_attn_interval.max(1);
    let mut layers = Vec::with_capacity(p.num_layers);
    for layer_index in 0..p.num_layers {
        let is_full_attn = layer_index.saturating_add(1).is_multiple_of(interval);
        let (attention_kind, attn_bytes) = if is_full_attn {
            (gqa_state, gqa_bytes)
        } else {
            (gdn_state, gdn_bytes)
        };
        let base = attn_bytes
            .saturating_add(router_bytes)
            .saturating_add(shared_bytes);
        layers.push(LayerCostProfile {
            layer_index,
            attention_kind,
            is_moe: true,
            total_experts: p.num_experts,
            active_experts: p.top_k,
            resident_weight_bytes: base.saturating_add(all_routed_bytes),
            active_weight_bytes_per_token: base.saturating_add(active_routed_bytes),
            shard_files: Vec::new(),
        });
    }

    let embed_bytes = params_to_bytes(vocab * h, bpw);
    let head_bytes = embed_bytes.saturating_add(h * F32_BYTES_U64);
    // Qwen3-Next / Qwen3.5 native `mtp.*` block: `pre_fc_norm_embedding` + `pre_fc_norm_hidden`
    // + `mtp.norm` + `mtp.fc` (`[H, 2*H]`) + 1 gated full-attention GQA + MoE + shared-expert layer.
    let mtp_fusion_bytes = params_to_bytes(2 * h * h, bpw).saturating_add(3 * h * F32_BYTES_U64);
    let mtp_layer_bytes = gqa_bytes
        .saturating_add(router_bytes)
        .saturating_add(shared_bytes)
        .saturating_add(all_routed_bytes);
    let mtp_bytes = mtp_fusion_bytes.saturating_add(mtp_layer_bytes);
    ModelShardingProfile {
        model_name: p.name.to_owned(),
        architecture: p.arch.to_owned(),
        bits_per_weight: bpw,
        hidden_size: p.hidden_size,
        hc_count: 1,
        vocab_size: p.vocab_size,
        max_position_embeddings: p.max_position_embeddings,
        tie_word_embeddings: false,
        embed_weight_bytes: embed_bytes,
        head_weight_bytes: head_bytes,
        mtp_layers: 1,
        mtp_bytes,
        ple_layers: Vec::new(),
        ple_table_bytes: 0,
        embed_shard_files: Vec::new(),
        head_shard_files: Vec::new(),
        mtp_shard_files: Vec::new(),
        ple_shard_files: Vec::new(),
        layers,
    }
}

#[must_use]
pub(crate) fn estimate_qwen4exp_ple_table_bytes(bpw: f64) -> u64 {
    if (bpw - BITS_PER_WEIGHT_Q4_K).abs() <= 0.35 {
        QWEN4EXP_PLE_TABLE_Q4_0_BYTES
    } else if (bpw - BITS_PER_WEIGHT_Q8_0).abs() <= 0.6 {
        QWEN4EXP_PLE_TABLE_Q8_0_BYTES
    } else {
        f64_to_u64_ceil(u64_to_f64(QWEN4EXP_PLE_TABLE_Q4_0_BYTES) * (bpw / BITS_PER_WEIGHT_Q4_K))
    }
}

#[must_use]
fn estimate_qwen4exp_mtp_bytes(bpw: f64) -> u64 {
    if (bpw - BITS_PER_WEIGHT_Q4_K).abs() <= 0.35 {
        QWEN4EXP_MTP_Q4_0_BYTES
    } else {
        f64_to_u64_ceil(u64_to_f64(QWEN4EXP_MTP_Q4_0_BYTES) * (bpw / BITS_PER_WEIGHT_Q4_K))
    }
}

fn extract_config_mtp_layers(config_val: &serde_json::Value) -> Option<usize> {
    const KEY_TEXT_CFG: &str = "text_config";
    for key in ["mtp_num_hidden_layers", "num_nextn_predict_layers"] {
        let raw = config_val
            .get(KEY_TEXT_CFG)
            .and_then(|tc| tc.get(key))
            .or_else(|| config_val.get(key))
            .and_then(serde_json::Value::as_u64);
        if let Some(n) = raw
            && let Ok(parsed) = usize::try_from(n)
        {
            return Some(parsed);
        }
    }
    None
}

fn profile_attention_spec(
    attn: &AttentionSpec,
    hidden: u64,
    bpw: f64,
    arch: flm_common::ArchId,
) -> (LayerStateKind, u64) {
    match attn {
        AttentionSpec::Gqa(gqa) => {
            let q_dim = (gqa.q_heads.get() * gqa.head_dim) as u64;
            let q_out = if gqa.attn_output_gate {
                2 * q_dim
            } else {
                q_dim
            };
            let kv_dim = (gqa.kv_heads.get() * gqa.head_dim) as u64;
            let proj_params = (q_out + 2 * kv_dim) * hidden + q_dim * hidden;
            let qk_norm_bytes = if gqa.qk_norm.is_some() {
                2 * (gqa.head_dim as u64) * F32_BYTES_U64
            } else {
                0
            };
            let sliding_window = gqa
                .sliding_window
                .map(flm_common::WindowSize::get)
                .filter(|&w| w > 0);
            (
                LayerStateKind::KvAttention {
                    kv_heads: gqa.kv_heads.get(),
                    head_dim: gqa.head_dim,
                    sliding_window,
                },
                params_to_bytes(proj_params, bpw).saturating_add(qk_norm_bytes),
            )
        }
        AttentionSpec::Mla(mla) => {
            let nh = mla.num_heads.get() as u64;
            let ql = mla.q_lora_rank as u64;
            let kvl = mla.kv_lora_rank as u64;
            let nope_dim = mla.qk_nope_head_dim as u64;
            let rope_dim = mla.qk_rope_head_dim as u64;
            let vd = mla.v_head_dim as u64;
            let q_params = if ql > 0 {
                hidden * ql + ql * nh * (nope_dim + rope_dim)
            } else {
                hidden * nh * (nope_dim + rope_dim)
            };
            let kv_params = hidden * (kvl + rope_dim) + kvl * nh * (nope_dim + vd);
            let o_params = nh * vd * hidden;
            let g_params = if arch == flm_common::ArchId::BAILING {
                nh * hidden
            } else {
                0
            };
            let norm_bytes = (ql + kvl) * F32_BYTES_U64;
            (
                LayerStateKind::Mla {
                    latent_dim: mla.kv_lora_rank.saturating_add(mla.qk_rope_head_dim),
                },
                params_to_bytes(q_params + kv_params + o_params + g_params, bpw)
                    .saturating_add(norm_bytes),
            )
        }
        AttentionSpec::Kda(kda) => {
            let proj = (kda.num_heads.get() * kda.head_dim) as u64;
            let conv_dim = if proj > 0 { proj } else { kda.conv_dim as u64 };
            let quant_params = 5_u64.saturating_mul(conv_dim).saturating_mul(hidden);
            let conv_w_bytes = 3_u64
                .saturating_mul(conv_dim)
                .saturating_mul(kda.conv_kernel_size as u64)
                .saturating_mul(BF16_BYTES_U64);
            let ssm_bytes = (kda.num_heads.get() as u64)
                .saturating_mul(kda.head_dim as u64)
                .saturating_mul(kda.head_dim as u64)
                .saturating_mul(F32_BYTES_U64);
            let conv_state_bytes = 3_u64
                .saturating_mul(conv_dim)
                .saturating_mul(kda.conv_kernel_size.saturating_sub(1) as u64)
                .saturating_mul(F32_BYTES_U64);
            (
                LayerStateKind::LinearRecurrent {
                    fixed_state_bytes: ssm_bytes.saturating_add(conv_state_bytes),
                },
                params_to_bytes(quant_params, bpw).saturating_add(conv_w_bytes),
            )
        }
        AttentionSpec::Mamba2(m) => {
            let nh = m.num_heads.get() as u64;
            let d_inner = nh.saturating_mul(m.head_dim as u64);
            let d_state = m.d_state as u64;
            let in_rows = 2 * d_inner + 2 * nh * d_state + nh;
            let quant_params = in_rows * hidden + d_inner * hidden;
            let conv_bytes = d_inner * (m.conv_kernel_size as u64) * F32_BYTES_U64;
            let state_elems = d_inner
                .saturating_mul(m.conv_kernel_size.saturating_sub(1) as u64)
                .saturating_add(d_inner.saturating_mul(d_state));
            (
                LayerStateKind::LinearRecurrent {
                    fixed_state_bytes: state_elems.saturating_mul(F32_BYTES_U64),
                },
                params_to_bytes(quant_params, bpw).saturating_add(conv_bytes),
            )
        }
        AttentionSpec::Rwkv7(r) => {
            let channels = (r.num_heads.get() * r.head_dim) as u64;
            let quant_params = 4 * channels * hidden;
            let state_elems = channels
                .saturating_mul(2)
                .saturating_add(channels.saturating_mul(r.head_dim as u64));
            (
                LayerStateKind::LinearRecurrent {
                    fixed_state_bytes: state_elems.saturating_mul(F32_BYTES_U64),
                },
                params_to_bytes(quant_params, bpw),
            )
        }
    }
}

fn profile_mlp_spec(mlp: &MlpSpec, hidden: u64, bpw: f64) -> (bool, usize, usize, u64, u64) {
    match mlp {
        MlpSpec::Dense(dense) => {
            let bytes = params_to_bytes(
                SWIGLU_MATRIX_COUNT * hidden * (dense.intermediate as u64),
                bpw,
            );
            (false, 0, 0, bytes, bytes)
        }
        MlpSpec::Moe(moe) => {
            let n_routed = moe.n_routed.get();
            let top_k = moe.top_k.get().min(n_routed);
            let router_bytes = (n_routed as u64) * hidden * BF16_BYTES_U64;
            let shared_bytes = match &moe.shared {
                Some(shared) => {
                    let base = params_to_bytes(
                        SWIGLU_MATRIX_COUNT * hidden * (shared.intermediate as u64),
                        bpw,
                    );
                    if shared.gated {
                        base.saturating_add(hidden * BF16_BYTES_U64)
                    } else {
                        base
                    }
                }
                None => 0,
            };
            let single_expert = params_to_bytes(
                SWIGLU_MATRIX_COUNT * hidden * (moe.intermediate as u64),
                bpw,
            );
            let non_routed = router_bytes.saturating_add(shared_bytes);
            let resident = non_routed.saturating_add(single_expert.saturating_mul(n_routed as u64));
            let active = non_routed.saturating_add(single_expert.saturating_mul(top_k as u64));
            (true, n_routed, top_k, resident, active)
        }
    }
}

fn validate_bits_per_weight(bits_per_weight: f64) -> Result<()> {
    if !bits_per_weight.is_finite() || bits_per_weight <= 0.0 || bits_per_weight > 32.0 {
        return Err(Error::Config(format!(
            "bits_per_weight must be in (0.0, 32.0], got {bits_per_weight}"
        )));
    }
    Ok(())
}

fn sanitize_bpw(bits_per_weight: f64) -> f64 {
    if bits_per_weight.is_finite() && bits_per_weight > 0.0 {
        bits_per_weight.min(32.0)
    } else {
        BITS_PER_WEIGHT_Q4_K
    }
}

fn params_to_bytes(param_count: u64, bits_per_weight: f64) -> u64 {
    f64_to_u64_ceil(u64_to_f64(param_count) * (bits_per_weight / 8.0))
}

#[must_use]
pub(crate) fn quant_scheme_bits_per_weight(scheme: QuantScheme) -> f64 {
    match scheme {
        QuantScheme::Q2K => BITS_PER_WEIGHT_Q2_K,
        QuantScheme::Q3K => BITS_PER_WEIGHT_Q3_K,
        QuantScheme::Iq4Xs | QuantScheme::Mxfp4 => BITS_PER_WEIGHT_IQ4_XS,
        QuantScheme::Q4K
        | QuantScheme::Iq4Nl
        | QuantScheme::Affine4Bit { .. }
        | QuantScheme::Gptq4 { .. }
        | QuantScheme::Awq4 { .. } => BITS_PER_WEIGHT_Q4_K,
        QuantScheme::Q5K => BITS_PER_WEIGHT_Q5_K,
        QuantScheme::Q6K => BITS_PER_WEIGHT_Q6_K,
        QuantScheme::Fp8E4m3 { .. } => BITS_PER_WEIGHT_FP8,
        QuantScheme::Affine8Bit { .. } => BITS_PER_WEIGHT_Q8_0,
        QuantScheme::Plain { dtype } => usize_to_f64(dtype.size_bytes().saturating_mul(8)),
    }
}
