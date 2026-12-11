//! Typed, versioned per-tensor quantization policy table (`L74.B.1`, `docs/design/training_and_quant.md` §3.4).

/// Canonical weight quantization scheme re-exported from `flm-common` (`L144.A.3`).
pub use flm_common::WeightScheme;
use serde::{Deserialize, Serialize};

use crate::{Estimator, GROUP_SIZE, QuantError};

/// Canonical schema version for [`QuantizationPolicyTable`].
pub const POLICY_TABLE_VERSION: u32 = 1;

/// Closed classification of model checkpoint tensors (`docs/design/training_and_quant.md` §3.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorClass {
    /// Layer norms (`RMSNorm`, `LayerNorm`), biases, and 1-D scale vectors (`WeightScheme::Plain`).
    NormOrBias,
    /// Token embedding tables (`embed_tokens`, `tok_embeddings`) (`WeightScheme::Affine8`).
    TokenEmbedding,
    /// Output vocabulary head (`lm_head`) (`WeightScheme::Affine8`).
    LmHead,
    /// MoE router gate weights (`router`, `mlp.gate.weight`) (`WeightScheme::Affine8`).
    RouterGate,
    /// Routed MoE expert bundle matrices (`experts.*`, `switch_mlp.*`) following `docs/moe.md` layout (`WeightScheme::Affine4`).
    RoutedExpertBundle,
    /// Dense attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) (`WeightScheme::Affine4`).
    AttentionOrMlpProjection,
}

/// A single data-driven rule in [`QuantizationPolicyTable`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolicyRule {
    /// Substring pattern matched against the canonical safetensors tensor name.
    pub name_pattern: String,
    /// Assigned [`TensorClass`].
    pub tensor_class: TensorClass,
    /// Target [`WeightScheme`] for matching tensors.
    pub scheme: WeightScheme,
    /// Group size for group-quantized schemes (`64`).
    pub group_size: usize,
    /// Scale/bias estimator (`RoundToNearest` or `MseSearch`).
    pub estimator: Estimator,
}

impl PolicyRule {
    /// Construct a `Q4_K` super-block policy rule (`L137.B.1`).
    #[must_use]
    pub fn q4_k(
        name_pattern: impl Into<String>,
        tensor_class: TensorClass,
        estimator: Estimator,
    ) -> Self {
        Self {
            name_pattern: name_pattern.into(),
            tensor_class,
            scheme: WeightScheme::Q4K,
            group_size: WeightScheme::Q4K.block_elems(),
            estimator,
        }
    }

    /// Construct an `IQ4_NL` non-linear codebook policy rule (`group_size = 32`, `L137.B.1`).
    #[must_use]
    pub fn iq4_nl(
        name_pattern: impl Into<String>,
        tensor_class: TensorClass,
        estimator: Estimator,
    ) -> Self {
        Self {
            name_pattern: name_pattern.into(),
            tensor_class,
            scheme: WeightScheme::Iq4Nl,
            group_size: WeightScheme::Iq4Nl.block_elems(),
            estimator,
        }
    }
}

/// Resolved quantization decision for a specific checkpoint tensor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolicyDecision {
    /// Tensor name in the safetensors archive.
    pub tensor_name: String,
    /// Resolved [`TensorClass`].
    pub tensor_class: TensorClass,
    /// Target [`WeightScheme`].
    pub scheme: WeightScheme,
    /// Quantization group size (`GROUP_SIZE = 64`).
    pub group_size: usize,
    /// Quantization scale/bias estimator.
    pub estimator: Estimator,
}

/// Versioned data-driven policy table mapping tensor names and shapes to [`WeightScheme`]s (`docs/design/training_and_quant.md` §3.4).
///
/// Can be serialized to or loaded from JSON via `--policy <file>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantizationPolicyTable {
    /// Policy schema version (`POLICY_TABLE_VERSION = 1`).
    pub version: u32,
    /// Ordered matching rules evaluated in declaration order.
    pub rules: Vec<PolicyRule>,
    /// Fallback scheme for 2-D+ projection matrices not matched by an earlier specific rule.
    pub default_projection_scheme: WeightScheme,
    /// Default quantization group size (`64`).
    pub default_group_size: usize,
    /// Default quantization estimator (`RoundToNearest` or `MseSearch`).
    pub default_estimator: Estimator,
}

impl Default for QuantizationPolicyTable {
    fn default() -> Self {
        Self::default_v1(
            WeightScheme::affine4_default(),
            GROUP_SIZE,
            Estimator::RoundToNearest,
        )
    }
}

impl QuantizationPolicyTable {
    /// Build the canonical v1 policy table (`docs/design/training_and_quant.md` §3.4).
    ///
    /// - Norms & biases -> `Plain`
    /// - Embeddings, `lm_head`, and router gates -> `Affine8`
    /// - Routed expert bundles (`docs/moe.md`) -> `default_projection_scheme` (`Affine4`)
    /// - Attention & MLP projections -> `default_projection_scheme` (`Affine4`)
    #[must_use]
    pub fn default_v1(
        default_projection_scheme: WeightScheme,
        group_size: usize,
        estimator: Estimator,
    ) -> Self {
        let mut rules = Vec::with_capacity(14);
        for pat in ["norm", "layernorm", ".bias", "dt_bias", "a_log"] {
            rules.push(PolicyRule {
                name_pattern: pat.to_owned(),
                tensor_class: TensorClass::NormOrBias,
                scheme: WeightScheme::Plain,
                group_size,
                estimator,
            });
        }
        for pat in ["embed_tokens", "tok_embeddings", "wte"] {
            rules.push(PolicyRule {
                name_pattern: pat.to_owned(),
                tensor_class: TensorClass::TokenEmbedding,
                scheme: WeightScheme::Affine8 { group: group_size },
                group_size,
                estimator,
            });
        }
        for pat in ["lm_head", "output.weight"] {
            rules.push(PolicyRule {
                name_pattern: pat.to_owned(),
                tensor_class: TensorClass::LmHead,
                scheme: WeightScheme::Affine8 { group: group_size },
                group_size,
                estimator,
            });
        }
        for pat in ["router", "mlp.gate.weight", "block_sparse_moe.gate"] {
            rules.push(PolicyRule {
                name_pattern: pat.to_owned(),
                tensor_class: TensorClass::RouterGate,
                scheme: WeightScheme::Affine8 { group: group_size },
                group_size,
                estimator,
            });
        }
        for pat in ["experts.", "switch_mlp."] {
            let rule = match default_projection_scheme {
                WeightScheme::Q4K => {
                    PolicyRule::q4_k(pat, TensorClass::RoutedExpertBundle, estimator)
                }
                WeightScheme::Iq4Nl => {
                    PolicyRule::iq4_nl(pat, TensorClass::RoutedExpertBundle, estimator)
                }
                _ => PolicyRule {
                    name_pattern: pat.to_owned(),
                    tensor_class: TensorClass::RoutedExpertBundle,
                    scheme: default_projection_scheme,
                    group_size,
                    estimator,
                },
            };
            rules.push(rule);
        }
        Self {
            version: POLICY_TABLE_VERSION,
            rules,
            default_projection_scheme,
            default_group_size: group_size,
            default_estimator: estimator,
        }
    }

    /// Parse and validate a [`QuantizationPolicyTable`] from JSON (`--policy <file>`).
    ///
    /// # Errors
    /// Returns [`QuantError::PolicyParse`] if the JSON is malformed, `version != POLICY_TABLE_VERSION`, or `default_group_size == 0`.
    pub fn from_json_str(json_str: &str) -> Result<Self, QuantError> {
        let table: Self = serde_json::from_str(json_str)
            .map_err(|e| QuantError::PolicyParse(format!("invalid policy JSON: {e}")))?;
        if table.version != POLICY_TABLE_VERSION {
            return Err(QuantError::PolicyParse(format!(
                "unsupported policy version {} (expected {})",
                table.version, POLICY_TABLE_VERSION
            )));
        }
        if table.default_group_size == 0 {
            return Err(QuantError::InvalidGroupSize(0));
        }
        Ok(table)
    }

    /// Serialize this policy table to pretty JSON.
    ///
    /// # Errors
    /// Returns [`QuantError::PolicyParse`] if serialization fails.
    pub fn to_json_pretty(&self) -> Result<String, QuantError> {
        serde_json::to_string_pretty(self)
            .map_err(|e| QuantError::PolicyParse(format!("failed to serialize policy JSON: {e}")))
    }

    /// Resolve a single tensor's [`PolicyDecision`] from its name and shape.
    ///
    /// 1-D tensors (`shape.len < 2`) or tensors whose innermost dimension is not divisible by `group_size`
    /// automatically stay `WeightScheme::Plain` (`TensorClass::NormOrBias`).
    #[must_use]
    pub fn resolve_tensor(&self, name: &str, shape: &[usize]) -> PolicyDecision {
        // Rank >= 2 with the innermost dimension bound in one slice pattern.
        let [_, .., in_features] = shape else {
            return PolicyDecision {
                tensor_name: name.to_owned(),
                tensor_class: TensorClass::NormOrBias,
                scheme: WeightScheme::Plain,
                group_size: self.default_group_size,
                estimator: self.default_estimator,
            };
        };
        let in_features = *in_features;
        for rule in &self.rules {
            if name.contains(&rule.name_pattern) {
                let effective_scheme = if rule.scheme != WeightScheme::Plain
                    && !in_features.is_multiple_of(rule.group_size)
                {
                    WeightScheme::Plain
                } else {
                    rule.scheme
                };
                return PolicyDecision {
                    tensor_name: name.to_owned(),
                    tensor_class: rule.tensor_class,
                    scheme: effective_scheme,
                    group_size: rule.group_size,
                    estimator: rule.estimator,
                };
            }
        }
        let effective_scheme = if self.default_projection_scheme != WeightScheme::Plain
            && !in_features.is_multiple_of(self.default_group_size)
        {
            WeightScheme::Plain
        } else {
            self.default_projection_scheme
        };
        PolicyDecision {
            tensor_name: name.to_owned(),
            tensor_class: TensorClass::AttentionOrMlpProjection,
            scheme: effective_scheme,
            group_size: self.default_group_size,
            estimator: self.default_estimator,
        }
    }

    /// Resolve every tensor in a checkpoint while enforcing the tied `lm_head` invariant (`L74.B.1`).
    ///
    /// When `tie_word_embeddings` is `true`, if both a `TokenEmbedding` tensor and an `LmHead` tensor are present
    /// and resolve to different schemes, returns [`QuantError::TiedEmbeddingSchemeMismatch`].
    ///
    /// # Errors
    /// Returns [`QuantError::TiedEmbeddingSchemeMismatch`] when tied embeddings and `lm_head` disagree on scheme.
    pub fn resolve_checkpoint_tensors(
        &self,
        tensors: &[(&str, &[usize])],
        tie_word_embeddings: bool,
    ) -> Result<Vec<PolicyDecision>, QuantError> {
        let mut decisions = Vec::with_capacity(tensors.len());
        let mut embed_scheme: Option<WeightScheme> = None;
        let mut embed_name: Option<&str> = None;
        let mut lm_head_scheme: Option<WeightScheme> = None;
        let mut lm_head_name: Option<&str> = None;

        for &(name, shape) in tensors {
            let decision = self.resolve_tensor(name, shape);
            if decision.tensor_class == TensorClass::TokenEmbedding {
                embed_scheme = Some(decision.scheme);
                embed_name = Some(name);
            } else if decision.tensor_class == TensorClass::LmHead {
                lm_head_scheme = Some(decision.scheme);
                lm_head_name = Some(name);
            }
            decisions.push(decision);
        }

        if tie_word_embeddings {
            // Check both actual tensors and rule definitions so a policy that assigns different schemes to tied embeddings is rejected
            let rule_embed = self
                .rules
                .iter()
                .find(|r| r.tensor_class == TensorClass::TokenEmbedding)
                .map(|r| r.scheme);
            let rule_lm_head = self
                .rules
                .iter()
                .find(|r| r.tensor_class == TensorClass::LmHead)
                .map(|r| r.scheme);
            if let (Some(es), Some(ls)) =
                (embed_scheme.or(rule_embed), lm_head_scheme.or(rule_lm_head))
                && es != ls
            {
                return Err(QuantError::TiedEmbeddingSchemeMismatch {
                    embed_tensor: embed_name.unwrap_or("model.embed_tokens.weight").to_owned(),
                    lm_head_tensor: lm_head_name.unwrap_or("lm_head.weight").to_owned(),
                    embed_scheme: format!("{es:?}"),
                    lm_head_scheme: format!("{ls:?}"),
                });
            }
        }

        Ok(decisions)
    }
}
