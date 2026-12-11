//! `BitNet` (`b1.58`) ternary architecture adapter, namer, and `TQ1_0` / `TQ2_0` linear module with
//! `sub_norm` activation scaling (`L137.G.1`, `docs/design/llama_cpp_parity.md` §3.4, §7.1).

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Dims, Error,
    GqaSpec, HeadCount, LayerIdx, LayerPlan, MlpKind, MlpSpec, ModelSpec, NormKind, NormSpec,
    ResidencyPolicy, Result, RopeStyle, WindowSize, spec::parse_hf_rope,
};
use flm_quant::{
    BLOCK_TQ1_0_BYTES, BLOCK_TQ2_0_BYTES, BlockTQ1_0, BlockTQ2_0, QK_K, dequantize_row_tq1_0,
    dequantize_row_tq2_0, qmv_tq1_0, qmv_tq2_0, quantize_row_tq1_0, quantize_row_tq2_0,
};
use serde_json::Value;

use crate::{
    arch::{
        helpers::{
            extract_max_position_embeddings, extract_quant_scheme, extract_strict_gqa_heads,
            get_bool_opt, get_f64_opt, parse_positive_usize_any, require_positive_usize,
        },
        llama::namer::LLAMA_NAMER,
        namer::{TensorName, TensorNamer, TensorRole, WeightPart},
        registry::{
            ArchError, Architecture, Confidence, Detection, ERR_EXPECTED_JSON_OBJECT, RejectReason,
        },
    },
    modules::norm::RmsNorm,
};

/// Architecture ID for `BitNet` (`b1.58`, `"bitnet"`, `L137.G.1`).
pub const ARCH_ID_BITNET: ArchId = ArchId("bitnet");

/// Default `rope_theta` for `BitNet` (`b1.58`) checkpoints.
const BITNET_DEFAULT_ROPE_THETA: f64 = 500_000.0;

/// Global static instance of [`BitNetNamer`].
pub static BITNET_NAMER: BitNetNamer = BitNetNamer;

/// Tensor namer for `BitNet` (`b1.58`) checkpoints (`attn_sub_norm`, `ffn_sub_norm`, and Llama projections).
#[derive(Debug, Clone, Copy, Default)]
pub struct BitNetNamer;

impl TensorNamer for BitNetNamer {
    fn name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        match role {
            TensorRole::BitNetAttnSubNorm(l) => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(format!(
                        "model.layers.{l}.self_attn.attn_sub_norm.weight"
                    )))
                } else {
                    None
                }
            }
            TensorRole::BitNetFfnSubNorm(l) => {
                if part == WeightPart::Weight {
                    Some(TensorName::new(format!(
                        "model.layers.{l}.mlp.ffn_sub_norm.weight"
                    )))
                } else {
                    None
                }
            }
            other => LLAMA_NAMER.name(other, part),
        }
    }
}

/// Ternary super-block packing format for `BitNet` (`b1.58`, `L137.G.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BitNetTernaryScheme {
    /// Base-3 packed 256-weight super-blocks ([`BlockTQ1_0`], `54` bytes / block = `1.6875 bpw`).
    Tq1_0,
    /// 2-bit packed 256-weight super-blocks ([`BlockTQ2_0`], `66` bytes / block = `2.0625 bpw`).
    Tq2_0,
}

impl BitNetTernaryScheme {
    /// Parse a ternary scheme identifier (`"tq1_0"` or `"tq2_0"`).
    #[must_use]
    pub const fn from_str_tag(tag: &str) -> Option<Self> {
        if tag.eq_ignore_ascii_case("tq1_0") || tag.eq_ignore_ascii_case("tq1") {
            Some(Self::Tq1_0)
        } else if tag.eq_ignore_ascii_case("tq2_0") || tag.eq_ignore_ascii_case("tq2") {
            Some(Self::Tq2_0)
        } else {
            None
        }
    }

    /// Extract the configured [`BitNetTernaryScheme`] from a `BitNet` `config.json` (defaults to [`Self::Tq1_0`]).
    #[must_use]
    pub fn from_config_json(config_json: &Value) -> Self {
        let quant_mode = config_json
            .get("quantization_config")
            .or_else(|| config_json.get("quantization"))
            .and_then(|q| {
                q.get("quant_method")
                    .or_else(|| q.get("scheme"))
                    .or_else(|| q.get("mode"))
            })
            .and_then(Value::as_str)
            .or_else(|| config_json.get("ternary_scheme").and_then(Value::as_str));
        quant_mode
            .and_then(Self::from_str_tag)
            .unwrap_or(Self::Tq1_0)
    }

    /// Exact byte size of one 256-element super-block.
    #[must_use]
    pub const fn bytes_per_superblock(self) -> usize {
        match self {
            Self::Tq1_0 => BLOCK_TQ1_0_BYTES,
            Self::Tq2_0 => BLOCK_TQ2_0_BYTES,
        }
    }
}

/// Ternary super-block storage for [`BitNetLinear`] (`L137.G.1`).
#[derive(Debug, Clone)]
pub enum BitNetTernaryWeights {
    /// `TQ1_0` base-3 super-blocks (`54` bytes per 256 weights).
    Tq1_0(Vec<BlockTQ1_0>),
    /// `TQ2_0` 2-bit super-blocks (`66` bytes per 256 weights).
    Tq2_0(Vec<BlockTQ2_0>),
}

impl BitNetTernaryWeights {
    /// Returns the [`BitNetTernaryScheme`] of this weight buffer.
    #[must_use]
    pub const fn scheme(&self) -> BitNetTernaryScheme {
        match self {
            Self::Tq1_0(_) => BitNetTernaryScheme::Tq1_0,
            Self::Tq2_0(_) => BitNetTernaryScheme::Tq2_0,
        }
    }

    /// Total number of 256-weight super-blocks across all output rows.
    #[must_use]
    pub const fn num_superblocks(&self) -> usize {
        match self {
            Self::Tq1_0(blocks) => blocks.len(),
            Self::Tq2_0(blocks) => blocks.len(),
        }
    }

    /// Total packed byte footprint of the ternary weight super-blocks.
    #[must_use]
    pub const fn packed_bytes(&self) -> usize {
        self.num_superblocks()
            .saturating_mul(self.scheme().bytes_per_superblock())
    }
}

/// `BitNet` (`b1.58`) linear projection with pre-projection `sub_norm` ([`RmsNorm`]) activation scaling
/// and `TQ1_0` / `TQ2_0` ternary weights (`{-1, 0, +1}`, `L137.G.1`).
#[derive(Debug, Clone)]
pub struct BitNetLinear {
    /// Logical input feature dimension.
    pub in_features: usize,
    /// Logical output feature dimension.
    pub out_features: usize,
    /// `QK_K` (256)-aligned input feature dimension used for super-block packing.
    pub padded_in_features: usize,
    /// `SubLN` (`attn_sub_norm` / `ffn_sub_norm`) activation scaling applied before ternary matmul.
    pub sub_norm: RmsNorm,
    /// Packed `TQ1_0` or `TQ2_0` ternary weight super-blocks.
    pub weights: BitNetTernaryWeights,
}

impl BitNetLinear {
    /// Quantize an `[out_features, in_features]` floating-point weight matrix into [`BitNetLinear`]
    /// using [`BitNetTernaryScheme::Tq1_0`] or [`BitNetTernaryScheme::Tq2_0`] and attach `sub_norm`
    /// activation scaling (`L137.G.1`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions are zero or slice lengths mismatch.
    pub fn quantize_from_f32(
        in_features: usize,
        out_features: usize,
        weights_f32: &[f32],
        sub_norm_weight: Vec<f32>,
        eps: f32,
        scheme: BitNetTernaryScheme,
    ) -> Result<Self> {
        if in_features == 0 || out_features == 0 {
            return Err(Error::InvalidShape(format!(
                "BitNetLinear::quantize_from_f32 requires non-zero dimensions ({in_features}, {out_features})"
            )));
        }
        if weights_f32.len() != out_features.saturating_mul(in_features) {
            return Err(Error::InvalidShape(format!(
                "BitNetLinear::quantize_from_f32 weights_f32 length ({}) != out_features ({out_features}) * in_features ({in_features})",
                weights_f32.len()
            )));
        }
        if sub_norm_weight.len() != in_features {
            return Err(Error::InvalidShape(format!(
                "BitNetLinear::quantize_from_f32 sub_norm_weight length ({}) != in_features ({in_features})",
                sub_norm_weight.len()
            )));
        }

        let blocks_per_row = in_features.div_ceil(QK_K);
        let padded_in_features = blocks_per_row.saturating_mul(QK_K);
        let total_blocks = out_features.saturating_mul(blocks_per_row);

        let mut padded_row = vec![0.0_f32; padded_in_features];
        let weights = match scheme {
            BitNetTernaryScheme::Tq1_0 => {
                let mut blocks = vec![BlockTQ1_0::default(); total_blocks];
                for (src_row, dst_blocks) in weights_f32
                    .chunks_exact(in_features)
                    .zip(blocks.chunks_exact_mut(blocks_per_row))
                {
                    padded_row.fill(0.0);
                    if let Some(prefix) = padded_row.get_mut(..in_features) {
                        prefix.copy_from_slice(src_row);
                    }
                    quantize_row_tq1_0(&padded_row, dst_blocks);
                }
                BitNetTernaryWeights::Tq1_0(blocks)
            }
            BitNetTernaryScheme::Tq2_0 => {
                let mut blocks = vec![BlockTQ2_0::default(); total_blocks];
                for (src_row, dst_blocks) in weights_f32
                    .chunks_exact(in_features)
                    .zip(blocks.chunks_exact_mut(blocks_per_row))
                {
                    padded_row.fill(0.0);
                    if let Some(prefix) = padded_row.get_mut(..in_features) {
                        prefix.copy_from_slice(src_row);
                    }
                    quantize_row_tq2_0(&padded_row, dst_blocks);
                }
                BitNetTernaryWeights::Tq2_0(blocks)
            }
        };

        Ok(Self {
            in_features,
            out_features,
            padded_in_features,
            sub_norm: RmsNorm::new(in_features, eps, sub_norm_weight),
            weights,
        })
    }

    /// Execute `out = W_ternary * sub_norm(x)` for a single token `x` (`[in_features]`) (`L137.G.1`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `x.len() != self.in_features` or `out.len() != self.out_features`.
    pub fn forward(&self, x: &[f32], out: &mut [f32]) -> Result<()> {
        if x.len() != self.in_features || out.len() != self.out_features {
            return Err(Error::InvalidShape(format!(
                "BitNetLinear::forward dimension mismatch: expected ({}, {}), got ({}, {})",
                self.in_features,
                self.out_features,
                x.len(),
                out.len()
            )));
        }

        let mut x_normed = vec![0.0_f32; self.in_features];
        self.sub_norm.forward(x, &mut x_normed);

        let mut x_padded = vec![0.0_f32; self.padded_in_features];
        if let Some(prefix) = x_padded.get_mut(..self.in_features) {
            prefix.copy_from_slice(&x_normed);
        }

        match &self.weights {
            BitNetTernaryWeights::Tq1_0(blocks) => {
                qmv_tq1_0(
                    blocks,
                    self.out_features,
                    self.padded_in_features,
                    &x_padded,
                    out,
                )?;
            }
            BitNetTernaryWeights::Tq2_0(blocks) => {
                qmv_tq2_0(
                    blocks,
                    self.out_features,
                    self.padded_in_features,
                    &x_padded,
                    out,
                )?;
            }
        }
        Ok(())
    }

    /// Execute `forward` across a batch of `num_tokens` tokens (`x_batch` of shape `[num_tokens, in_features]`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if slice lengths do not match `num_tokens`.
    pub fn forward_batch(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        out_batch: &mut [f32],
    ) -> Result<()> {
        if x_batch.len() != num_tokens.saturating_mul(self.in_features)
            || out_batch.len() != num_tokens.saturating_mul(self.out_features)
        {
            return Err(Error::InvalidShape(
                "BitNetLinear::forward_batch slice length mismatch".to_owned(),
            ));
        }
        for (x_tok, out_tok) in x_batch
            .chunks_exact(self.in_features)
            .zip(out_batch.chunks_exact_mut(self.out_features))
        {
            self.forward(x_tok, out_tok)?;
        }
        Ok(())
    }

    /// Dequantize row `row_idx` into `in_features` floating-point weights (`{-d, 0, +d}`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `row_idx >= self.out_features`.
    pub fn dequantize_row(&self, row_idx: usize) -> Result<Vec<f32>> {
        if row_idx >= self.out_features {
            return Err(Error::InvalidShape(format!(
                "BitNetLinear::dequantize_row row_idx ({row_idx}) >= out_features ({})",
                self.out_features
            )));
        }
        let blocks_per_row = self.padded_in_features.div_euclid(QK_K);
        let mut padded_out = vec![0.0_f32; self.padded_in_features];
        let row_range = row_idx * blocks_per_row..(row_idx + 1) * blocks_per_row;
        match &self.weights {
            BitNetTernaryWeights::Tq1_0(blocks) => {
                if let Some(slice) = blocks.get(row_range) {
                    dequantize_row_tq1_0(slice, &mut padded_out);
                }
            }
            BitNetTernaryWeights::Tq2_0(blocks) => {
                if let Some(slice) = blocks.get(row_range) {
                    dequantize_row_tq2_0(slice, &mut padded_out);
                }
            }
        }
        padded_out.truncate(self.in_features);
        Ok(padded_out)
    }
}

/// `BitNet` (`b1.58`) architecture adapter (`L137.G.1`).
#[derive(Debug)]
pub struct BitNetArch;

impl BitNetArch {
    /// Construct a [`BitNetLinear`] module configured from `config_json` (`TQ1_0` or `TQ2_0` + `rms_norm_eps`).
    ///
    /// # Errors
    /// Returns [`Error`] if `build_bitnet_linear_for_config` fails.
    pub fn build_ternary_linear(
        config_json: &Value,
        in_features: usize,
        out_features: usize,
        weights_f32: &[f32],
        sub_norm_weight: Vec<f32>,
    ) -> Result<BitNetLinear> {
        let scheme = BitNetTernaryScheme::from_config_json(config_json);
        crate::arch::registry::ArchRegistry::build_bitnet_linear_for_config(
            config_json,
            in_features,
            out_features,
            weights_f32,
            sub_norm_weight,
            scheme,
        )
        .map_err(|err| Error::Config(err.to_string()))
    }
}

impl Architecture for BitNetArch {
    fn id(&self) -> ArchId {
        ARCH_ID_BITNET
    }

    fn detect(&self, config_json: &Value) -> Detection {
        let Some(map) = config_json.as_object() else {
            return Detection::Reject(RejectReason::Custom(ERR_EXPECTED_JSON_OBJECT.to_owned()));
        };
        if let Some(archs) = config_json
            .get(flm_common::FIELD_ARCHITECTURES)
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
        {
            let matched = archs.iter().filter_map(Value::as_str).any(|s| {
                s.eq_ignore_ascii_case("BitNetForCausalLM")
                    || s.eq_ignore_ascii_case("BitnetForCausalLM")
                    || s.eq_ignore_ascii_case("BitNetb158ForCausalLM")
            });
            if matched {
                return Detection::Claim(Confidence::Exact);
            }
            return Detection::Reject(RejectReason::MismatchedArchitecture(
                "Missing 'BitNetForCausalLM' in architectures array".to_owned(),
            ));
        }
        if let Some(mt) = map
            .get(flm_common::FIELD_MODEL_TYPE)
            .and_then(Value::as_str)
            && (mt.eq_ignore_ascii_case("bitnet") || mt.eq_ignore_ascii_case("bitnet_b158"))
        {
            return Detection::Claim(Confidence::Exact);
        }
        Detection::Reject(RejectReason::MismatchedArchitecture(
            "Missing BitNet architecture tag".to_owned(),
        ))
    }

    fn spec(&self, config_json: &Value) -> std::result::Result<ModelSpec, ArchError> {
        let map = config_json
            .as_object()
            .ok_or_else(|| ArchError::ParseError {
                arch: self.id(),
                err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
            })?;

        let arch_id = self.id();
        let hidden_size = require_positive_usize(map, "hidden_size", arch_id)?;
        let num_hidden_layers = require_positive_usize(map, "num_hidden_layers", arch_id)?;
        let vocab_size = require_positive_usize(map, "vocab_size", arch_id)?;
        let max_position_embeddings = extract_max_position_embeddings(map, None, arch_id)?;
        let tie_word_embeddings = get_bool_opt(map, "tie_word_embeddings", false);

        let dims = Dims {
            hidden_size,
            vocab_size,
            num_hidden_layers,
            max_position_embeddings,
            tie_word_embeddings,
        };

        let (num_attention_heads, num_key_value_heads, head_dim) =
            extract_strict_gqa_heads(map, hidden_size, arch_id)?;
        let sliding_window =
            parse_positive_usize_any(map, &["sliding_window"], arch_id)?.map(WindowSize::new);

        let attn_cfg = AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(num_attention_heads),
            kv_heads: HeadCount::new(num_key_value_heads),
            head_dim,
            qkv_bias: get_bool_opt(map, "attention_bias", false),
            qk_norm: None,
            sliding_window,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: flm_common::GqaRopeMode::Rotary,
        });

        let intermediate = require_positive_usize(map, "intermediate_size", arch_id)?;
        let act = match map.get("hidden_act").and_then(Value::as_str) {
            Some("relu2" | " squared_relu" | "gelu") => ActKind::Gelu,
            _ => ActKind::Silu,
        };
        let mlp_cfg = MlpSpec::Dense(DenseMlpSpec { intermediate, act });

        let layers = (0..num_hidden_layers)
            .map(|idx| LayerPlan {
                layer_idx: LayerIdx::new(idx),
                attention: AttentionKind::Gqa,
                attn_cfg: CfgIdx::new(0),
                mlp: MlpKind::Dense,
                mlp_cfg: CfgIdx::new(0),
            })
            .collect();

        let rms_norm_eps = get_f64_opt(map, "rms_norm_eps", 1e-5);
        let rope = parse_hf_rope(
            map,
            RopeStyle::Neox,
            dims.max_position_embeddings,
            Some(BITNET_DEFAULT_ROPE_THETA),
        )
        .map_err(|err| ArchError::ParseError {
            arch: self.id(),
            err: err.to_string(),
        })?;

        Ok(ModelSpec {
            arch: self.id(),
            dims,
            layers,
            attn_cfgs: vec![attn_cfg],
            mlp_cfgs: vec![mlp_cfg],
            rope,
            norm: NormSpec {
                eps: rms_norm_eps,
                kind: NormKind::RmsNorm,
            },
            quant: extract_quant_scheme(config_json),
            residency: ResidencyPolicy::Resident,
            quirks: ArchQuirks::for_arch(self.id()),
        })
    }

    fn namer(&self) -> &dyn TensorNamer {
        &BITNET_NAMER
    }
}
