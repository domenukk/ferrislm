//! Architectural constants and hyper-parameters for Flm-8B.
//!
//! All dimensions, layer counts, epsilons, and trap parameters are declared here
//! to eliminate magic numbers and hardcoded strings.

/// Model hidden dimension ($d = 1536$).
pub const HIDDEN_SIZE: usize = 1536;

/// Vocabulary size ($V = 157\,184$).
pub const VOCAB_SIZE: usize = 157_184;

/// Total number of transformer hidden layers ($N = 24$).
pub const NUM_HIDDEN_LAYERS: usize = 24;

/// Layer group size for attention schedule: every 4th layer (3, 7, 11, 15, 19, 23) is MLA.
pub const LAYER_GROUP_SIZE: usize = 4;

/// Number of dense replacement layers at the base (Layer 0 is dense MLP).
pub const FIRST_K_DENSE_REPLACE: usize = 1;

/// Quantization block group size (64 elements per scale/bias pair).
pub const QUANT_GROUP_SIZE: usize = 64;

/// Packed 4-bit nibbles per 32-bit word ($32 / 4 = 8$).
pub const NIBBLES_PER_U32: usize = 8;

/// Intermediate hidden size of the layer-0 dense MLP ($4608$).
pub const DENSE_INTERMEDIATE_SIZE: usize = 4608;

/// Total number of routed experts in `MoE` layers ($128$).
pub const NUM_EXPERTS: usize = 128;

/// Number of routed experts activated per token ($K = 8$).
pub const NUM_EXPERTS_PER_TOK: usize = 8;

/// Intermediate dimension of each routed expert ($512$).
pub const MOE_INTERMEDIATE_SIZE: usize = 512;

/// Intermediate dimension of the shared expert ($512$).
pub const SHARED_EXPERT_INTERMEDIATE_SIZE: usize = 512;

/// Number of shared experts ($1$).
pub const NUM_SHARED_EXPERTS: usize = 1;

/// Number of expert routing groups ($8$).
pub const ROUTING_NUM_GROUPS: usize = 8;

/// Number of expert routing groups selected ($4$).
pub const ROUTING_TOPK_GROUPS: usize = 4;

/// Experts per group ($128 / 8 = 16$).
pub const EXPERTS_PER_GROUP: usize = NUM_EXPERTS.div_euclid(ROUTING_NUM_GROUPS);

/// Scaling factor applied to normalized routed expert probabilities ($2.5$).
pub const ROUTED_SCALING_FACTOR: f32 = 2.5;

/// Epsilon added in denominator of routing weight normalization (Trap T7: $10^{-20}$).
pub const ROUTING_EPS_DENOMINATOR: f32 = 1e-20;

/// Number of attention heads for both MLA and KDA ($16$).
pub const NUM_ATTENTION_HEADS: usize = 16;

/// KDA head dimension ($128$).
pub const KDA_HEAD_DIM: usize = 128;

/// KDA total projection dimension ($16 \times 128 = 2048$).
pub const KDA_PROJ_DIM: usize = NUM_ATTENTION_HEADS * KDA_HEAD_DIM;

/// KDA short causal depthwise convolution kernel size ($4$).
pub const KDA_CONV_KERNEL_SIZE: usize = 4;

/// KDA convolution state history frames ($4 - 1 = 3$).
pub const KDA_CONV_STATE_FRAMES: usize = KDA_CONV_KERNEL_SIZE - 1;

/// KDA safe gate lower bound clamp ($-5.0$).
pub const KDA_SAFE_GATE_LOWER_BOUND: f32 = -5.0;

/// KDA L2 normalization numerical stability epsilon ($10^{-6}$).
pub const KDA_L2_NORM_EPS: f32 = 1e-6;

/// MLA query `LoRA` rank ($256$).
pub const MLA_Q_LORA_RANK: usize = 256;

/// MLA query/key head dimension ($192$).
pub const MLA_QK_HEAD_DIM: usize = 192;

/// MLA non-rotary head dimension ($128$).
pub const MLA_QK_NOPE_HEAD_DIM: usize = 128;

/// MLA rotary head dimension ($64$).
pub const MLA_QK_ROPE_HEAD_DIM: usize = 64;

/// MLA value head dimension ($128$).
pub const MLA_V_HEAD_DIM: usize = 128;

/// MLA key-value `LoRA` latent rank ($512$).
pub const MLA_KV_LORA_RANK: usize = 512;

/// MLA compressed latent KV cache dimension per token ($512 \text{ latent} + 64 \text{ rope} =
/// 576$).
pub const MLA_LATENT_CACHE_DIM: usize = MLA_KV_LORA_RANK + MLA_QK_ROPE_HEAD_DIM;

/// Prerouter input feature vector dimension ($1536 + 128 + 128 = 1792$).
pub const PREROUTER_FEAT_DIM: usize = HIDDEN_SIZE + 2 * NUM_EXPERTS;

/// Prerouter hidden layer dimension ($512$).
pub const PREROUTER_HIDDEN_DIM: usize = 512;

/// First layer owning a trained prerouter head ($7$).
pub const PREROUTER_START_LAYER: usize = 7;

/// Last layer owning a trained prerouter head ($22$).
pub const PREROUTER_END_LAYER: usize = 22;

/// Total number of prerouter heads ($22 - 7 + 1 = 16$).
pub const PREROUTER_HEAD_COUNT: usize = PREROUTER_END_LAYER - PREROUTER_START_LAYER + 1;

/// Canonical number of prerouter heads in `edge0-8b` (`16`, equal to [`PREROUTER_HEAD_COUNT`]).
pub const NUM_PREROUTER_HEADS_EDGE0_8B: usize = PREROUTER_HEAD_COUNT;

/// `LoRA` rank ($r = 16$).
pub const LORA_RANK: usize = 16;

/// `LoRA` alpha ($\alpha = 32.0$).
pub const LORA_ALPHA: f32 = 32.0;

/// `LoRA` scaling factor ($\alpha / r = 32.0 / 16.0 = 2.0$).
pub const LORA_SCALE: f32 = {
    const _: () = assert!(LORA_RANK == 16);
    LORA_ALPHA / 16.0
};

/// Trap T1: Post-layer hidden-state clipping threshold ($1000.0$).
pub const LING_HIDDEN_CLIP: f32 = 1000.0;

/// Default `RMSNorm` epsilon ($10^{-6}$).
pub const RMS_NORM_EPS_DEFAULT: f32 = 1e-6;

pub use flm_common::HARD_CEILING_BYTES;

/// Default inference context window length ($4096$ tokens) per `docs/design/target_model.md` §2.7.
pub const DEFAULT_MAX_CONTEXT_LEN: usize = 4096;
