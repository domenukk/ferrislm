//! Non-universal architecture quirks and operational traps (`docs/design/target_model.md` §2.9).

use serde::{Deserialize, Serialize};

use super::{
    ArchExtensions, ArchId, DeepSeekV4AttnSpec, ErgoExtensionSpec, FlungExtensionSpec,
    Gemma4UnifiedSpec, HyperConnectionSpec, IndexedAttentionSpec, Lfm3ConvSpec, LoopedModelSpec,
    Qwen3TtsExtensionSpec, Qwen4IndexerSpec, Qwen4PleSpec, RopeSpec, UltravoxExtensionSpec,
    ZeroTailRopeSpec,
};
use crate::dtype::DType;

/// Default hidden state clipping threshold for architectures that require Trap T1 guard (1000.0).
pub const DEFAULT_HIDDEN_CLIP: f32 = 1000.0;

/// Optional architecture-specific scaling multipliers (`Granite`, `Cohere-2`, `MiniCPM`, `L179.C`)
/// and late-2026 typed architecture extensions (`Track L207.B`).
///
/// Boxed inside [`ArchQuirks`] when active so the common `None` case occupies a single pointer word.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ScalingMultipliers {
    /// Optional multiplier applied to token embeddings after lookup (`Granite` `embedding_multiplier`, `MiniCPM` `scale_emb`).
    #[serde(default)]
    pub embedding_multiplier: Option<f32>,
    /// Optional override for $QK^\top$ attention softmax scale (`Granite` `attention_multiplier`).
    #[serde(default)]
    pub attention_multiplier: Option<f32>,
    /// Optional multiplier applied to residual sub-layer outputs before addition (`Granite` `residual_multiplier`, `MiniCPM` `scale_depth / sqrt(num_hidden_layers)`).
    #[serde(default)]
    pub residual_multiplier: Option<f32>,
    /// Optional multiplicative factor applied to final `lm_head` logits (`1 / logits_scaling` for `Granite`, `logit_scale` for `Cohere-2`, `dim_model_base / hidden_size` for `MiniCPM`).
    #[serde(default)]
    pub logit_scale: Option<f32>,
    /// Optional late-2026 typed architecture extensions (`mHC`, `Ergo`, `LFM3`, `DeepSeek-V4`, `Qwen4`, `Gemma4-Unified`).
    #[serde(default)]
    pub extensions: Option<Box<ArchExtensions>>,
}

/// Non-universal architecture quirks and operational traps (`docs/design/target_model.md` §2.9).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArchQuirks {
    /// Trap T1: Post-layer hidden state clipping threshold (e.g. `Some(1000.0)` for Bailing and Qwen).
    pub hidden_clip: Option<f32>,
    /// Trap T2: Force greedy argmax sampling for the first generated token.
    pub first_token_greedy: bool,
    /// Trap T10: Router gate computation data type (e.g. `DType::BF16` unquantized).
    pub router_dtype: DType,
    /// Pregate inference enabled (Trap T9 / §2.5).
    pub pregate_inference: bool,
    /// Skip prefill router evaluation when whole layer is loaded.
    pub skip_prefill_router: bool,
    /// Safe gate lower-bound clamp for linear attention (e.g. `Some(-5.0)`).
    pub kda_lower_bound: Option<f32>,
    /// Optional boxed scaling multipliers (`Granite`, `Cohere-2`, `MiniCPM`, `L179.C`).
    #[serde(default)]
    pub scaling: Option<Box<ScalingMultipliers>>,
}

impl ArchQuirks {
    /// Default `ArchQuirks` tailored for a specific architecture identifier (`docs/design/target_model.md` §2.9).
    ///
    /// Architectures with prone fp16 residual overflows (`Bailing`, `Qwen3.5-MoE`, `Qwen3.6-35B`,
    /// `Qwen3-MoE`, `Qwen2`, `Qwen3`) default to `hidden_clip = Some(1000.0)` (Trap T1).
    #[must_use]
    pub fn for_arch(arch: ArchId) -> Self {
        let hidden_clip = match arch {
            ArchId::BAILING
            | ArchId::QWEN2
            | ArchId::QWEN3
            | ArchId::QWEN3_MOE
            | ArchId::QWEN35_MOE
            | ArchId::QWEN36_35B
            | ArchId::QWEN4_MOE => Some(DEFAULT_HIDDEN_CLIP),
            _ => None,
        };
        let first_token_greedy = arch == ArchId::BAILING;
        let pregate_inference = arch == ArchId::BAILING;
        let router_dtype = DType::BF16;
        Self {
            hidden_clip,
            first_token_greedy,
            router_dtype,
            pregate_inference,
            skip_prefill_router: false,
            kda_lower_bound: None,
            scaling: None,
        }
    }

    /// Return a mutable reference to [`ScalingMultipliers`], allocating the box on first write.
    pub fn scaling_mut(&mut self) -> &mut ScalingMultipliers {
        self.scaling
            .get_or_insert_with(|| Box::new(ScalingMultipliers::default()))
    }

    /// Optional token-embedding multiplier (`Granite` / `MiniCPM`).
    #[must_use]
    pub fn embedding_multiplier(&self) -> Option<f32> {
        self.scaling.as_deref().and_then(|s| s.embedding_multiplier)
    }

    /// Optional $QK^\top$ attention softmax multiplier (`Granite`).
    #[must_use]
    pub fn attention_multiplier(&self) -> Option<f32> {
        self.scaling.as_deref().and_then(|s| s.attention_multiplier)
    }

    /// Optional residual sub-layer multiplier (`Granite` / `MiniCPM`).
    #[must_use]
    pub fn residual_multiplier(&self) -> Option<f32> {
        self.scaling.as_deref().and_then(|s| s.residual_multiplier)
    }

    /// Optional final `lm_head` logit scale (`Granite` / `Cohere-2` / `MiniCPM`).
    #[must_use]
    pub fn logit_scale(&self) -> Option<f32> {
        self.scaling.as_deref().and_then(|s| s.logit_scale)
    }

    /// Borrow optional late-2026 typed architecture extensions (`Track L207.B`).
    #[must_use]
    pub fn extensions(&self) -> Option<&ArchExtensions> {
        self.scaling
            .as_deref()
            .and_then(|s| s.extensions.as_deref())
    }

    /// Return a mutable reference to [`ArchExtensions`], allocating on first write.
    pub fn extensions_mut(&mut self) -> &mut ArchExtensions {
        self.scaling_mut()
            .extensions
            .get_or_insert_with(|| Box::new(ArchExtensions::default()))
    }

    /// Optional multi-stream Hyper-Connection (`mHC` / low-rank `HC`) configuration.
    #[must_use]
    pub fn hyper_connection(&self) -> Option<&HyperConnectionSpec> {
        self.extensions().and_then(|e| e.hyper_connection.as_ref())
    }

    /// Optional `Qwen4` per-layer n-gram embedding (`PLE`) metadata.
    #[must_use]
    pub fn qwen4_ple(&self) -> Option<&Qwen4PleSpec> {
        self.extensions().and_then(|e| e.qwen4_ple.as_ref())
    }

    /// Optional `Qwen4` full-attention sparse indexer metadata.
    #[must_use]
    pub fn qwen4_indexer(&self) -> Option<&Qwen4IndexerSpec> {
        self.extensions().and_then(|e| e.qwen4_indexer.as_ref())
    }

    /// Optional `Gemma-4-12B-it` (`gemma4_unified`) metadata.
    #[must_use]
    pub fn gemma4_unified(&self) -> Option<&Gemma4UnifiedSpec> {
        self.extensions().and_then(|e| e.gemma4_unified.as_ref())
    }

    /// Optional `Amazon-FMR/Ergo` extension metadata.
    #[must_use]
    pub fn ergo(&self) -> Option<&ErgoExtensionSpec> {
        self.extensions().and_then(|e| e.ergo.as_ref())
    }

    /// Optional `DeepSeek-V4` low-rank output projection (`o_lora_rank`) & `wkv` metadata.
    #[must_use]
    pub fn deepseek_v4_attn(&self) -> Option<&DeepSeekV4AttnSpec> {
        self.extensions().and_then(|e| e.deepseek_v4_attn.as_ref())
    }

    /// Optional zero-tail partial `RoPE` and per-layer `rope_parameters` schedule.
    #[must_use]
    pub fn zero_tail_rope(&self) -> Option<&ZeroTailRopeSpec> {
        self.extensions().and_then(|e| e.zero_tail_rope.as_ref())
    }

    /// Optional `LiquidAI/LFM3` short-conv (`conv_L_cache = 7`) and sandwich-norm metadata.
    #[must_use]
    pub fn lfm3(&self) -> Option<&Lfm3ConvSpec> {
        self.extensions().and_then(|e| e.lfm3.as_ref())
    }

    /// Optional per-layer `RopeSpec` overrides (`Aion-1.0` / heterogeneous `rope_parameters`).
    #[must_use]
    pub fn layer_rope(&self, layer_idx: usize) -> Option<&RopeSpec> {
        self.extensions()
            .and_then(|e| e.layer_rope.get(layer_idx))
            .and_then(Option::as_ref)
    }

    /// Whether KDA/GDN linear attention enables negative eigenvalues (`beta = 2 * sigmoid(beta_raw)`).
    #[must_use]
    pub fn linear_allow_neg_eigval(&self) -> bool {
        self.extensions().is_some_and(|e| e.linear_allow_neg_eigval)
    }

    /// Optional sparse `indexed_attention` configuration (`Kolibri-1.1`).
    #[must_use]
    pub fn indexed_attention(&self) -> Option<&IndexedAttentionSpec> {
        self.extensions().and_then(|e| e.indexed_attention.as_ref())
    }

    /// Optional `black-forest-labs/flung-8b` `TextDiT` flow-map specification.
    #[must_use]
    pub fn flung(&self) -> Option<&FlungExtensionSpec> {
        self.extensions().and_then(|e| e.flung.as_ref())
    }

    /// Optional `Qwen3-TTS-12Hz` talker + 15-codebook acoustic `code_predictor` metadata.
    #[must_use]
    pub fn qwen3_tts(&self) -> Option<&Qwen3TtsExtensionSpec> {
        self.extensions().and_then(|e| e.qwen3_tts.as_ref())
    }

    /// Optional `UltravoxModel` (`SOV-Omni-1-Mini`) audio-stacking metadata.
    #[must_use]
    pub fn ultravox(&self) -> Option<&UltravoxExtensionSpec> {
        self.extensions().and_then(|e| e.ultravox.as_ref())
    }

    /// Optional end-to-end multi-pass / variable-depth looped transformer schedule metadata.
    #[must_use]
    pub fn looped_model(&self) -> Option<&LoopedModelSpec> {
        self.extensions().and_then(|e| e.looped_model.as_ref())
    }

    /// Optional single-mixer block pattern (`Nemotron-H`).
    #[must_use]
    pub fn mixer_stack(&self) -> Option<&super::MixerStackSpec> {
        self.extensions().and_then(|e| e.mixer_stack.as_ref())
    }

    /// Optional `Muse-Glimmer` text-path constants.
    #[must_use]
    pub fn muse_glimmer(&self) -> Option<&super::MuseGlimmerSpec> {
        self.extensions().and_then(|e| e.muse_glimmer.as_ref())
    }

    /// Optional weight-shared layer block executed a fixed number of times per token.
    #[must_use]
    pub fn stack_loop(&self) -> Option<&super::StackLoopSpec> {
        self.extensions().and_then(|e| e.stack_loop.as_ref())
    }
}

impl Default for ArchQuirks {
    fn default() -> Self {
        Self {
            hidden_clip: None,
            first_token_greedy: false,
            router_dtype: DType::BF16,
            pregate_inference: false,
            skip_prefill_router: false,
            kda_lower_bound: None,
            scaling: None,
        }
    }
}
