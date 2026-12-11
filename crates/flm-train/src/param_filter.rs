//! Unified parameter-selection predicates and roles (`docs/design/training_and_quant.md` §1.3, §9.1, §9.5).
use flm_model::modules::lora::LoraTargetKind;
use serde::{Deserialize, Serialize};

/// Canonical CLI flag value for attention and router `LoRA` parameter filter.
pub const PARAM_FILTER_ATTENTION_AND_ROUTER_LORA: &str = "attention-and-router-lora";
/// Canonical CLI flag value for sparse active expert `LoRA` parameter filter.
pub const PARAM_FILTER_SPARSE_ACTIVE_EXPERT_LORA: &str = "sparse-active-expert-lora";
/// Canonical CLI flag value for layer streamed full parameter filter.
pub const PARAM_FILTER_LAYER_STREAMED_FULL_PARAM: &str = "layer-streamed-full-param";
/// Canonical CLI flag value for all parameters filter.
pub const PARAM_FILTER_ALL_PARAMETERS: &str = "all-parameters";

/// Unified parameter filter mode controlling which tensors receive gradients and optimizer updates.
///
/// Supports `QLoRA`, Sparse Active-Expert `MoE` `QLoRA`, Layer-Streamed Full-Parameter
/// (`LOMO`/`GaLore`), and Full Student Scratch training (`docs/design/training_and_quant.md`
/// §1.3, §9.1, §9.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ParamFilterMode {
    /// Update attention projections (`q/k/v/o`), shared experts (`shared_experts.*`), and `MoE`
    /// router gate adapters (`gate.weight`), while keeping routed experts frozen.
    AttentionAndRouterLora,
    /// Update attention projections, shared experts, `MoE` router gate (`gate.weight`), and paged
    /// per-expert `LoRA` banks `(A_e, B_e)` strictly for the active top-`k` routed experts per micro-batch.
    SparseActiveExpertLora,
    /// Layer-streamed full-parameter `LOMO`/`GaLore` update: fuse gradient application into layer `l`'s
    /// backward pass and immediately drop layer gradients so only `O(1 layer)` working set resides in RAM.
    LayerStreamedFullParam,
    /// Full parameter updates across all model parameters (used for small student scratch training).
    AllParameters,
}

/// Logical role of a parameter tensor in the model graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ParamRole {
    /// `LoRA` adapter $(A, B)$ attached to an attention or shared-MLP projection.
    AttentionLora {
        /// Decoder layer index.
        layer_idx: usize,
    },
    /// `LoRA` adapter $(A, B)$ attached to an MoE router gate (`gate.weight`).
    RouterGateLora {
        /// Decoder layer index.
        layer_idx: usize,
    },
    /// Paged per-expert `LoRA` adapter `(A_e, B_e)` for expert `expert_idx` in `layer_idx`.
    ExpertLora {
        /// Decoder layer index.
        layer_idx: usize,
        /// Routed expert index within the layer.
        expert_idx: usize,
    },
    /// Full-parameter layer projection or norm weight inside decoder layer `layer_idx`.
    LayerFullWeight {
        /// Decoder layer index.
        layer_idx: usize,
    },
    /// Token embedding (`tok_embd`) or output language model head (`lm_head`).
    EmbeddingOrHead,
}

impl ParamFilterMode {
    /// All supported parameter filter modes in canonical order.
    pub const ALL: [Self; 4] = [
        Self::AttentionAndRouterLora,
        Self::SparseActiveExpertLora,
        Self::LayerStreamedFullParam,
        Self::AllParameters,
    ];

    /// Canonical CLI flag string for `--param-filter`.
    #[must_use]
    pub const fn as_cli_flag(self) -> &'static str {
        match self {
            Self::AttentionAndRouterLora => PARAM_FILTER_ATTENTION_AND_ROUTER_LORA,
            Self::SparseActiveExpertLora => PARAM_FILTER_SPARSE_ACTIVE_EXPERT_LORA,
            Self::LayerStreamedFullParam => PARAM_FILTER_LAYER_STREAMED_FULL_PARAM,
            Self::AllParameters => PARAM_FILTER_ALL_PARAMETERS,
        }
    }

    /// Alias for [`Self::as_cli_flag`].
    #[must_use]
    pub const fn as_cli_str(self) -> &'static str {
        self.as_cli_flag()
    }

    /// Parse a `--param-filter` CLI flag string into `Option<ParamFilterMode>`.
    #[must_use]
    pub fn from_cli_flag(raw: &str) -> Option<Self> {
        match raw.trim() {
            PARAM_FILTER_ATTENTION_AND_ROUTER_LORA | "attn-router-lora" => {
                Some(Self::AttentionAndRouterLora)
            }
            PARAM_FILTER_SPARSE_ACTIVE_EXPERT_LORA | "sparse-expert-lora" => {
                Some(Self::SparseActiveExpertLora)
            }
            PARAM_FILTER_LAYER_STREAMED_FULL_PARAM | "lomo-full" => {
                Some(Self::LayerStreamedFullParam)
            }
            PARAM_FILTER_ALL_PARAMETERS | "all-params" => Some(Self::AllParameters),
            _ => None,
        }
    }

    /// Parse a `--param-filter` CLI string into [`ParamFilterMode`].
    ///
    /// # Errors
    /// Returns an error message if `raw` does not match any supported parameter filter mode.
    pub fn from_cli_str(raw: &str) -> Result<Self, String> {
        Self::from_cli_flag(raw).ok_or_else(|| {
            format!(
                "unsupported ParamFilterMode '{raw}'; expected one of: \
                 {PARAM_FILTER_ATTENTION_AND_ROUTER_LORA}, \
                 {PARAM_FILTER_SPARSE_ACTIVE_EXPERT_LORA}, \
                 {PARAM_FILTER_LAYER_STREAMED_FULL_PARAM}, \
                 {PARAM_FILTER_ALL_PARAMETERS}"
            )
        })
    }

    /// Evaluate whether a parameter tensor with `role` is trainable in the current step/layer scope.
    #[must_use]
    pub fn selects(
        self,
        role: ParamRole,
        active_streamed_layer: Option<usize>,
        active_routed_experts: &[usize],
    ) -> bool {
        match self {
            Self::AttentionAndRouterLora => matches!(
                role,
                ParamRole::AttentionLora { .. } | ParamRole::RouterGateLora { .. }
            ),
            Self::SparseActiveExpertLora => match role {
                ParamRole::AttentionLora { .. } | ParamRole::RouterGateLora { .. } => true,
                ParamRole::ExpertLora { expert_idx, .. } => {
                    active_routed_experts.contains(&expert_idx)
                }
                ParamRole::LayerFullWeight { .. } | ParamRole::EmbeddingOrHead => false,
            },
            Self::LayerStreamedFullParam => match role {
                ParamRole::LayerFullWeight { layer_idx } => {
                    active_streamed_layer == Some(layer_idx)
                }
                ParamRole::AttentionLora { .. }
                | ParamRole::RouterGateLora { .. }
                | ParamRole::ExpertLora { .. }
                | ParamRole::EmbeddingOrHead => false,
            },
            Self::AllParameters => match role {
                ParamRole::ExpertLora { expert_idx, .. } => {
                    active_routed_experts.contains(&expert_idx)
                }
                ParamRole::AttentionLora { .. }
                | ParamRole::RouterGateLora { .. }
                | ParamRole::LayerFullWeight { .. }
                | ParamRole::EmbeddingOrHead => true,
            },
        }
    }

    /// Determine whether `param_name` requires a gradient and parameter update on the current step.
    #[must_use]
    pub fn requires_grad(
        self,
        param_name: &str,
        active_layer: Option<usize>,
        active_experts: &[usize],
    ) -> bool {
        let is_lora = param_name.contains(".lora_")
            || param_name.contains("lora_A")
            || param_name.contains("lora_B");
        match self {
            Self::AllParameters => true,
            Self::LayerStreamedFullParam => {
                if is_lora {
                    return false;
                }
                match active_layer {
                    Some(l) => {
                        let pat_hf = format!("layers.{l}.");
                        let pat_gguf = format!("blk.{l}.");
                        param_name.contains(&pat_hf) || param_name.contains(&pat_gguf)
                    }
                    None => param_name.contains("layers.") || param_name.contains("blk."),
                }
            }
            Self::AttentionAndRouterLora => {
                if !is_lora {
                    return false;
                }
                let kind = flm_model::LoraDelta::classify_target(param_name);
                matches!(
                    kind,
                    LoraTargetKind::AttentionOrDense
                        | LoraTargetKind::SharedExpert
                        | LoraTargetKind::RouterGate
                )
            }
            Self::SparseActiveExpertLora => {
                if !is_lora {
                    return false;
                }
                let kind = flm_model::LoraDelta::classify_target(param_name);
                match kind {
                    LoraTargetKind::AttentionOrDense
                    | LoraTargetKind::SharedExpert
                    | LoraTargetKind::RouterGate => true,
                    LoraTargetKind::RoutedExpert { expert_id, .. } => {
                        active_experts.contains(&expert_id)
                    }
                }
            }
        }
    }

    /// Convenience wrapper around [`Self::requires_grad`] when `active_layer` is `None`.
    #[must_use]
    pub fn should_update_parameter(self, param_name: &str, active_experts: &[usize]) -> bool {
        self.requires_grad(param_name, None, active_experts)
    }

    /// Returns true if this filter mode optimizes routed expert `LoRA` adapters.
    #[must_use]
    pub const fn uses_expert_lora(self) -> bool {
        matches!(self, Self::SparseActiveExpertLora | Self::AllParameters)
    }

    /// Returns true if this filter mode optimizes attention projections or router gate `LoRA` adapters.
    #[must_use]
    pub const fn uses_attn_or_router_lora(self) -> bool {
        matches!(
            self,
            Self::AttentionAndRouterLora | Self::SparseActiveExpertLora | Self::AllParameters
        )
    }

    /// Returns true if this filter mode applies full-parameter updates to layer projections.
    #[must_use]
    pub const fn is_full_param_layer(self) -> bool {
        matches!(self, Self::LayerStreamedFullParam | Self::AllParameters)
    }
}

impl std::fmt::Display for ParamFilterMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_cli_flag())
    }
}

impl std::str::FromStr for ParamFilterMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_cli_str(s)
    }
}
