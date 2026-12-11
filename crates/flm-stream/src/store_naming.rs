//! Naming scheme resolution and zero-allocation tensor name formatting for `ExpertStore`.

use flm_common::{ExpertId, LayerIdx, Projection, WeightPart};
use flm_safetensors::SafeTensors;

/// Naming scheme for resolving expert tensor names in safetensors files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NamingScheme {
    /// Standard `HuggingFace` / Flm format: `model.layers.{layer}.mlp.experts.{proj}.{part}`.
    ModelLayers,
    /// Multimodal `language_model.model` format: `language_model.model.layers.{layer}.mlp.experts.{proj}.{part}`.
    LanguageModelLayers,
    /// Stacked `switch_mlp` format: `model.layers.{layer}.mlp.switch_mlp.{proj}.{part}`.
    SwitchMlp,
    /// Multimodal stacked `switch_mlp` format: `language_model.model.layers.{layer}.mlp.switch_mlp.{proj}.{part}`.
    LanguageModelSwitchMlp,
    /// Flat layers format: `layers.{layer}.mlp.experts.{proj}.{part}`.
    Layers,
    /// Mixtral `PerExpert` format: `model.layers.{layer}.block_sparse_moe.experts.{expert}.{w1/w3/w2}.{part}`.
    Mixtral,
    /// Generic per-expert format: `model.layers.{layer}.mlp.experts.{expert}.{proj}.{part}`.
    PerExpertLayers,
    /// Custom prefix before `{layer}.mlp.experts.{proj}.{part}`.
    CustomPrefix(String),
}

/// Standard weight tensor part suffix (`weight`).
pub const PART_SUFFIX_WEIGHT: &str = "weight";
/// Standard quantization scale tensor part suffix (`scales`).
pub const PART_SUFFIX_SCALES: &str = "scales";
/// Standard affine quantization bias/zero-point tensor part suffix (`biases`).
pub const PART_SUFFIX_BIASES: &str = "biases";
/// Packed `bf16x2` `(scale, bias)` tensor part suffix (`packed_sb`, `L180.D`).
pub const PART_SUFFIX_PACKED_SB: &str = "packed_sb";
/// `GPTQ` quantized weight tensor part suffix (`qweight`).
pub const PART_SUFFIX_QWEIGHT: &str = "qweight";
/// `GPTQ` quantized zero-point tensor part suffix (`qzeros`).
pub const PART_SUFFIX_QZEROS: &str = "qzeros";
/// `GPTQ` activation-order group-index tensor part suffix (`g_idx`).
pub const PART_SUFFIX_G_IDX: &str = "g_idx";
/// `FP8` `E4M3` block inverse-scale tensor part suffix (`weight_scale_inv`).
pub const PART_SUFFIX_WEIGHT_SCALE_INV: &str = "weight_scale_inv";
/// Fused `gate + up` MoE projection stem (`gate_up_proj`).
pub const FUSED_GATE_UP_PROJ_NAME: &str = "gate_up_proj";

/// All recognized expert projection part suffixes across affine, packed `bf16x2`, `GPTQ`, `FP8`,
/// `MXFP4`, and plain checkpoints (`L180.D`).
pub const ALL_EXPERT_PART_SUFFIXES: &[&str] = &[
    PART_SUFFIX_WEIGHT,
    PART_SUFFIX_SCALES,
    PART_SUFFIX_BIASES,
    PART_SUFFIX_PACKED_SB,
    PART_SUFFIX_QWEIGHT,
    PART_SUFFIX_QZEROS,
    PART_SUFFIX_G_IDX,
    PART_SUFFIX_WEIGHT_SCALE_INV,
];

const MIXTRAL_GATE_PROJ: &str = "w1";
const MIXTRAL_UP_PROJ: &str = "w3";
const MIXTRAL_DOWN_PROJ: &str = "w2";

const fn mixtral_proj_name(proj: Projection) -> &'static str {
    match proj {
        Projection::Gate => MIXTRAL_GATE_PROJ,
        Projection::Up => MIXTRAL_UP_PROJ,
        Projection::Down => MIXTRAL_DOWN_PROJ,
    }
}

/// Stack-allocated UTF-8 buffer for formatting tensor names without heap allocation on the hot I/O path.
const MAX_STACK_TENSOR_NAME_BYTES: usize = 160;

pub(crate) struct StackTensorName {
    buf: [u8; MAX_STACK_TENSOR_NAME_BYTES],
    len: usize,
}

impl StackTensorName {
    const fn new() -> Self {
        Self {
            buf: [0u8; MAX_STACK_TENSOR_NAME_BYTES],
            len: 0,
        }
    }

    pub(crate) fn as_str(&self) -> &str {
        let slice = self.buf.get(..self.len).unwrap_or(&[]);
        std::str::from_utf8(slice).unwrap_or_else(|err| {
            tracing::debug!(error = %err, "invalid UTF-8 in StackTensorName; returning empty string");
            ""
        })
    }
}

impl std::fmt::Write for StackTensorName {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let bytes = s.as_bytes();
        let next_len = self.len.saturating_add(bytes.len());
        let Some(dst) = self.buf.get_mut(self.len..next_len) else {
            return Err(std::fmt::Error);
        };
        dst.copy_from_slice(bytes);
        self.len = next_len;
        Ok(())
    }
}

impl NamingScheme {
    /// Formats a stacked tensor name with explicit projection stem and optional bare suffix on the
    /// stack (`0` heap allocations, `L180.D`).
    #[must_use]
    pub(crate) fn write_proj_part_name(
        &self,
        layer: LayerIdx,
        proj_name: &str,
        suffix: &str,
    ) -> StackTensorName {
        use std::fmt::Write as _;
        let mut out = StackTensorName::new();
        let sep = if suffix.is_empty() { "" } else { "." };
        let res = match self {
            Self::ModelLayers => write!(
                out,
                "model.layers.{}.mlp.experts.{proj_name}{sep}{suffix}",
                layer.get(),
            ),
            Self::LanguageModelLayers => write!(
                out,
                "language_model.model.layers.{}.mlp.experts.{proj_name}{sep}{suffix}",
                layer.get(),
            ),
            Self::SwitchMlp => write!(
                out,
                "model.layers.{}.mlp.switch_mlp.{proj_name}{sep}{suffix}",
                layer.get(),
            ),
            Self::LanguageModelSwitchMlp => write!(
                out,
                "language_model.model.layers.{}.mlp.switch_mlp.{proj_name}{sep}{suffix}",
                layer.get(),
            ),
            Self::Layers => write!(
                out,
                "layers.{}.mlp.experts.{proj_name}{sep}{suffix}",
                layer.get(),
            ),
            Self::Mixtral => write!(
                out,
                "model.layers.{}.block_sparse_moe.experts.0.{proj_name}{sep}{suffix}",
                layer.get(),
            ),
            Self::PerExpertLayers => write!(
                out,
                "model.layers.{}.mlp.experts.0.{proj_name}{sep}{suffix}",
                layer.get(),
            ),
            Self::CustomPrefix(p) => write!(
                out,
                "{p}{}.mlp.experts.{proj_name}{sep}{suffix}",
                layer.get(),
            ),
        };
        if let Err(err) = res {
            tracing::error!(%err, "StackTensorName overflow in write_proj_part_name");
        }
        out
    }

    /// Formats a per-expert tensor name with explicit projection stem and optional suffix (`L180.D`).
    #[must_use]
    pub(crate) fn write_expert_proj_part_name(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
        proj_name: &str,
        suffix: &str,
    ) -> StackTensorName {
        use std::fmt::Write as _;
        let sep = if suffix.is_empty() { "" } else { "." };
        match self {
            Self::ModelLayers
            | Self::LanguageModelLayers
            | Self::SwitchMlp
            | Self::LanguageModelSwitchMlp
            | Self::Layers
            | Self::CustomPrefix(_) => self.write_proj_part_name(layer, proj_name, suffix),
            Self::Mixtral => {
                let mut out = StackTensorName::new();
                if let Err(err) = write!(
                    out,
                    "model.layers.{}.block_sparse_moe.experts.{}.{proj_name}{sep}{suffix}",
                    layer.get(),
                    expert.get(),
                ) {
                    tracing::error!(%err, "StackTensorName overflow in write_expert_proj_part_name");
                }
                out
            }
            Self::PerExpertLayers => {
                let mut out = StackTensorName::new();
                if let Err(err) = write!(
                    out,
                    "model.layers.{}.mlp.experts.{}.{proj_name}{sep}{suffix}",
                    layer.get(),
                    expert.get(),
                ) {
                    tracing::error!(%err, "StackTensorName overflow in write_expert_proj_part_name");
                }
                out
            }
        }
    }

    /// Formats the tensor name with a custom bare suffix into a stack buffer with 0 heap allocations.
    #[must_use]
    pub(crate) fn write_tensor_name_with_suffix(
        &self,
        layer: LayerIdx,
        proj: Projection,
        suffix: &str,
    ) -> StackTensorName {
        let proj_str = if matches!(self, Self::Mixtral) {
            mixtral_proj_name(proj)
        } else {
            proj.as_str()
        };
        self.write_proj_part_name(layer, proj_str, suffix)
    }

    /// Formats the tensor name into a stack buffer with 0 heap allocations.
    #[must_use]
    pub(crate) fn write_tensor_name(
        &self,
        layer: LayerIdx,
        proj: Projection,
        part: WeightPart,
    ) -> StackTensorName {
        self.write_tensor_name_with_suffix(layer, proj, part.as_str())
    }

    /// Formats the per-expert tensor name with a custom bare suffix into a stack buffer with 0 heap allocations.
    #[must_use]
    pub(crate) fn write_expert_tensor_name_with_suffix(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
        proj: Projection,
        suffix: &str,
    ) -> StackTensorName {
        use std::fmt::Write as _;
        match self {
            Self::ModelLayers
            | Self::LanguageModelLayers
            | Self::SwitchMlp
            | Self::LanguageModelSwitchMlp
            | Self::Layers
            | Self::CustomPrefix(_) => self.write_tensor_name_with_suffix(layer, proj, suffix),
            Self::Mixtral => {
                let mut out = StackTensorName::new();
                let p = mixtral_proj_name(proj);
                if let Err(err) = write!(
                    out,
                    "model.layers.{}.block_sparse_moe.experts.{}.{p}.{suffix}",
                    layer.get(),
                    expert.get(),
                ) {
                    tracing::error!(%err, "StackTensorName overflow in write_expert_tensor_name_with_suffix");
                }
                out
            }
            Self::PerExpertLayers => {
                let mut out = StackTensorName::new();
                if let Err(err) = write!(
                    out,
                    "model.layers.{}.mlp.experts.{}.{}.{suffix}",
                    layer.get(),
                    expert.get(),
                    proj.as_str(),
                ) {
                    tracing::error!(%err, "StackTensorName overflow in write_expert_tensor_name_with_suffix");
                }
                out
            }
        }
    }

    /// Formats the per-expert tensor name into a stack buffer with 0 heap allocations.
    #[must_use]
    pub(crate) fn write_tensor_name_for_expert(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
        proj: Projection,
        part: WeightPart,
    ) -> StackTensorName {
        self.write_expert_tensor_name_with_suffix(layer, expert, proj, part.as_str())
    }

    /// Formats the full tensor name for the given layer, projection, and part (stacked format).
    #[must_use]
    pub fn tensor_name(&self, layer: LayerIdx, proj: Projection, part: WeightPart) -> String {
        self.write_tensor_name(layer, proj, part)
            .as_str()
            .to_owned()
    }

    /// Formats the full tensor name for a specific expert (per-expert format).
    #[must_use]
    pub fn tensor_name_for_expert(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
        proj: Projection,
        part: WeightPart,
    ) -> String {
        self.write_tensor_name_for_expert(layer, expert, proj, part)
            .as_str()
            .to_owned()
    }

    /// Detect naming scheme from tensor names present in a `SafeTensors` archive.
    #[must_use]
    pub fn detect(st: &SafeTensors) -> Self {
        Self::detect_from_keys(st.tensor_names())
    }

    /// Detect naming scheme from an arbitrary iterator of tensor names (`L103.A.1`).
    #[must_use]
    pub fn detect_from_keys<'a, I>(names: I) -> Self
    where
        I: IntoIterator<Item = &'a str>,
    {
        for name in names {
            if name.contains(".block_sparse_moe.experts.") {
                return Self::Mixtral;
            }
            if name.starts_with("language_model.model.layers.") && name.contains(".mlp.switch_mlp.")
            {
                return Self::LanguageModelSwitchMlp;
            }
            if name.starts_with("model.layers.") && name.contains(".mlp.switch_mlp.") {
                return Self::SwitchMlp;
            }
            if name.starts_with("language_model.model.layers.") && name.contains(".mlp.experts.") {
                return Self::LanguageModelLayers;
            }
            if name.starts_with("model.layers.") && name.contains(".mlp.experts.") {
                if let Some(pos) = name.find(".mlp.experts.") {
                    let after = &name[pos + ".mlp.experts.".len()..];
                    if let Some(first_seg) = after.split('.').next()
                        && first_seg.parse::<usize>().is_ok()
                    {
                        return Self::PerExpertLayers;
                    }
                }
                return Self::ModelLayers;
            }
            if name.starts_with("layers.") && name.contains(".mlp.experts.") {
                return Self::Layers;
            }
        }
        Self::ModelLayers
    }
}
