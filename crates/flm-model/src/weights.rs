//! Logical weight map resolving checkpoint tensor names and validating model weights.

use std::collections::HashMap;

use flm_common::{
    ArchId, AttentionSpec, DType, ExpertLayout, GqaSpec, KdaSpec, MlaSpec, MlpSpec, ModelSpec,
    QuantScheme, Shape, TensorDesc,
};
use flm_quant::NIBBLES_PER_U32;
use flm_safetensors::SafeTensors;
use thiserror::Error;

use crate::{
    ModelConfig,
    arch::namer::{TensorNamer, TensorRole, WeightPart},
    error::ModelError,
    loader::constants::{
        PREFIX_LANGUAGE_MODEL, SUBSTR_ROUTED_EXPERTS, SUBSTR_SWITCH_MLP, SUFFIX_BIASES,
        SUFFIX_CONV1D_WEIGHT, SUFFIX_MLP_GATE_WEIGHT, SUFFIX_SCALES, SUFFIX_WEIGHT,
        TENSOR_EMBED_TOKENS_PREFIX, TENSOR_LM_EMBED_TOKENS_PREFIX, TENSOR_LM_HEAD_PREFIX,
    },
};

/// Errors encountered during weight map validation and resolution.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum WeightError {
    /// An expected tensor was missing from the checkpoint archive.
    #[error("Missing expected checkpoint tensor '{name}': {reason}")]
    MissingTensor {
        /// Name of the missing tensor.
        name: String,
        /// Context or rationale for why this tensor was expected.
        reason: &'static str,
    },

    /// A tensor was present but had an unexpected shape.
    #[error("Tensor '{name}' shape mismatch: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        /// Name of the tensor.
        name: String,
        /// Expected dimension shape.
        expected: Box<Shape>,
        /// Actual shape found in the safetensors header.
        actual: Box<Shape>,
    },

    /// A tensor was present but had an unexpected data type.
    #[error("Tensor '{name}' dtype mismatch: expected {expected:?}, got {actual:?}")]
    DTypeMismatch {
        /// Name of the tensor.
        name: String,
        /// Expected data type.
        expected: DType,
        /// Actual data type found in the safetensors header.
        actual: DType,
    },

    /// Trap T10 violation: the router gate weight was quantised instead of plain BF16.
    #[error(
        "Trap T10 violation for '{name}': router gate weight must be plain BF16, found {found:?}"
    )]
    TrapT10RouterQuantised {
        /// Name of the router gate tensor.
        name: String,
        /// Unexpected quantised dtype found.
        found: DType,
    },

    /// Unrecognized or unsupported architecture.
    #[error("Unsupported architecture: '{0}'")]
    UnsupportedArchitecture(ArchId),
}

/// Specification of an expected tensor in the checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedTensor {
    /// Exact safetensors key name.
    pub name: String,
    /// Expected data type.
    pub dtype: DType,
    /// Expected shape dimensions.
    pub shape: Shape,
    /// Descriptive purpose for error messages.
    pub description: &'static str,
}

impl ExpectedTensor {
    /// Create a new expected tensor descriptor.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        dtype: DType,
        shape: impl Into<Shape>,
        description: &'static str,
    ) -> Self {
        Self {
            name: name.into(),
            dtype,
            shape: shape.into(),
            description,
        }
    }
}

/// Logical weight map resolving canonical and logical tensor paths to safetensors keys.
#[derive(Debug, Clone, Default)]
pub struct WeightMap {
    /// Map of logical query path (e.g. `layer[4].attn.q_proj.weight`) to checkpoint key.
    pub logical_to_canonical: HashMap<String, String>,
    /// Set of all expected canonical checkpoint keys.
    pub canonical_keys: Vec<String>,
}

#[inline]
const fn packed_dim(dim: usize) -> usize {
    dim.div_euclid(NIBBLES_PER_U32)
}

#[inline]
const fn quant_blocks(dim: usize, quant_gs: usize) -> usize {
    match dim.checked_div(quant_gs) {
        Some(blocks) => blocks,
        None => dim,
    }
}

impl WeightMap {
    /// Create a new empty weight map.
    #[must_use]
    pub fn new() -> Self {
        Self {
            logical_to_canonical: HashMap::new(),
            canonical_keys: Vec::new(),
        }
    }

    /// Resolve a logical or canonical tensor path to the checkpoint tensor key.
    #[must_use]
    pub fn resolve<'a>(&'a self, logical_path: &str) -> Option<&'a str> {
        if let Some(canonical) = self.logical_to_canonical.get(logical_path) {
            return Some(canonical.as_str());
        }
        if let Some(canonical) = self.canonical_keys.iter().find(|&k| k == logical_path) {
            return Some(canonical.as_str());
        }
        None
    }

    /// Derives the architecture tensor namer for a given `ArchId`.
    ///
    /// # Errors
    /// Returns [`ModelError::UnsupportedArchitecture`] if the architecture is unrecognized.
    pub fn resolve_namer(arch: ArchId) -> Result<&'static dyn TensorNamer, ModelError> {
        for &a in crate::arch::ArchRegistry::builtin()
            .iter()
            .chain(crate::arch::ArchRegistry::extended_families().iter())
        {
            if a.id() == arch {
                return Ok(a.namer());
            }
        }
        Err(ModelError::UnsupportedArchitecture(arch))
    }

    pub(crate) fn append_quant_linear(
        expected: &mut Vec<ExpectedTensor>,
        namer: &dyn TensorNamer,
        role: TensorRole,
        out_dim: usize,
        in_dim: usize,
        quant: &QuantScheme,
        desc: &'static str,
    ) {
        match *quant {
            QuantScheme::Plain { dtype } => {
                if let Some(name) = namer.name(role, WeightPart::Weight) {
                    expected.push(ExpectedTensor::new(name.0, dtype, [out_dim, in_dim], desc));
                }
            }
            QuantScheme::Affine4Bit { group_size }
            | QuantScheme::Affine8Bit { group_size }
            | QuantScheme::Awq4 { group_size }
            | QuantScheme::Gptq4 { group_size, .. } => {
                let w_cols = if matches!(*quant, QuantScheme::Affine8Bit { .. }) {
                    in_dim.div_ceil(4)
                } else {
                    packed_dim(in_dim)
                };
                let b_cols = quant_blocks(in_dim, group_size);
                if let Some(name) = namer.name(role, WeightPart::Weight) {
                    expected.push(ExpectedTensor::new(
                        name.0,
                        DType::U32,
                        [out_dim, w_cols],
                        desc,
                    ));
                }
                if let Some(name) = namer.name(role, WeightPart::Scales) {
                    expected.push(ExpectedTensor::new(
                        name.0,
                        DType::BF16,
                        [out_dim, b_cols],
                        desc,
                    ));
                }
                if let Some(name) = namer.name(role, WeightPart::Biases) {
                    expected.push(ExpectedTensor::new(
                        name.0,
                        DType::BF16,
                        [out_dim, b_cols],
                        desc,
                    ));
                }
                if matches!(
                    *quant,
                    QuantScheme::Gptq4 {
                        act_order: true,
                        ..
                    }
                ) && let Some(name) = namer.name(role, WeightPart::GIdx)
                {
                    expected.push(ExpectedTensor::new(name.0, DType::I32, [in_dim], desc));
                }
            }
            QuantScheme::Mxfp4 | QuantScheme::Fp8E4m3 { .. } => {
                let (w_cols, s_dtype, s_cols) = match *quant {
                    QuantScheme::Fp8E4m3 { block_size } => (
                        in_dim.div_ceil(4),
                        DType::F32,
                        quant_blocks(in_dim, block_size),
                    ),
                    _ => (packed_dim(in_dim), DType::U8, quant_blocks(in_dim, 32)),
                };
                if let Some(name) = namer.name(role, WeightPart::Weight) {
                    expected.push(ExpectedTensor::new(
                        name.0,
                        DType::U32,
                        [out_dim, w_cols],
                        desc,
                    ));
                }
                if let Some(name) = namer.name(role, WeightPart::Scales) {
                    expected.push(ExpectedTensor::new(
                        name.0,
                        s_dtype,
                        [out_dim, s_cols],
                        desc,
                    ));
                }
            }
            QuantScheme::Q4K
            | QuantScheme::Iq4Nl
            | QuantScheme::Q6K
            | QuantScheme::Q5K
            | QuantScheme::Q3K
            | QuantScheme::Q2K
            | QuantScheme::Iq4Xs => {
                if let Some(name) = namer.name(role, WeightPart::Weight) {
                    expected.push(ExpectedTensor::new(
                        name.0,
                        DType::U8,
                        [out_dim, quant.row_bytes(in_dim)],
                        desc,
                    ));
                }
            }
        }
    }

    fn append_stacked_quant_linear(
        expected: &mut Vec<ExpectedTensor>,
        namer: &dyn TensorNamer,
        role: TensorRole,
        n_experts: usize,
        dims: [usize; 2],
        quant: &QuantScheme,
        desc: &'static str,
    ) {
        let [out_dim, in_dim] = dims;
        match *quant {
            QuantScheme::Plain { dtype } => {
                if let Some(name) = namer.name(role, WeightPart::Weight) {
                    expected.push(ExpectedTensor::new(
                        name.0,
                        dtype,
                        [n_experts, out_dim, in_dim],
                        desc,
                    ));
                }
            }
            QuantScheme::Affine4Bit { group_size }
            | QuantScheme::Affine8Bit { group_size }
            | QuantScheme::Awq4 { group_size }
            | QuantScheme::Gptq4 { group_size, .. } => {
                let w_cols = if matches!(*quant, QuantScheme::Affine8Bit { .. }) {
                    in_dim.div_ceil(4)
                } else {
                    packed_dim(in_dim)
                };
                let b_cols = quant_blocks(in_dim, group_size);
                if let Some(name) = namer.name(role, WeightPart::Weight) {
                    expected.push(ExpectedTensor::new(
                        name.0,
                        DType::U32,
                        [n_experts, out_dim, w_cols],
                        desc,
                    ));
                }
                if let Some(name) = namer.name(role, WeightPart::Scales) {
                    expected.push(ExpectedTensor::new(
                        name.0,
                        DType::BF16,
                        [n_experts, out_dim, b_cols],
                        desc,
                    ));
                }
                if let Some(name) = namer.name(role, WeightPart::Biases) {
                    expected.push(ExpectedTensor::new(
                        name.0,
                        DType::BF16,
                        [n_experts, out_dim, b_cols],
                        desc,
                    ));
                }
                if matches!(
                    *quant,
                    QuantScheme::Gptq4 {
                        act_order: true,
                        ..
                    }
                ) && let Some(name) = namer.name(role, WeightPart::GIdx)
                {
                    expected.push(ExpectedTensor::new(
                        name.0,
                        DType::I32,
                        [n_experts, in_dim],
                        desc,
                    ));
                }
            }
            QuantScheme::Mxfp4 | QuantScheme::Fp8E4m3 { .. } => {
                let (w_cols, s_dtype, s_cols) = match *quant {
                    QuantScheme::Fp8E4m3 { block_size } => (
                        in_dim.div_ceil(4),
                        DType::F32,
                        quant_blocks(in_dim, block_size),
                    ),
                    _ => (packed_dim(in_dim), DType::U8, quant_blocks(in_dim, 32)),
                };
                if let Some(name) = namer.name(role, WeightPart::Weight) {
                    expected.push(ExpectedTensor::new(
                        name.0,
                        DType::U32,
                        [n_experts, out_dim, w_cols],
                        desc,
                    ));
                }
                if let Some(name) = namer.name(role, WeightPart::Scales) {
                    expected.push(ExpectedTensor::new(
                        name.0,
                        s_dtype,
                        [n_experts, out_dim, s_cols],
                        desc,
                    ));
                }
            }
            QuantScheme::Q4K
            | QuantScheme::Iq4Nl
            | QuantScheme::Q6K
            | QuantScheme::Q5K
            | QuantScheme::Q3K
            | QuantScheme::Q2K
            | QuantScheme::Iq4Xs => {
                if let Some(name) = namer.name(role, WeightPart::Weight) {
                    expected.push(ExpectedTensor::new(
                        name.0,
                        DType::U8,
                        [n_experts, out_dim, quant.row_bytes(in_dim)],
                        desc,
                    ));
                }
            }
        }
    }

    fn append_global_expected(
        expected: &mut Vec<ExpectedTensor>,
        namer: &dyn TensorNamer,
        vocab: usize,
        hidden: usize,
        tie_word_embeddings: bool,
        quant: &QuantScheme,
    ) {
        Self::append_quant_linear(
            expected,
            namer,
            TensorRole::TokenEmbedding,
            vocab,
            hidden,
            quant,
            "Token word embeddings",
        );
        if let Some(name) = namer.name(TensorRole::FinalNorm, WeightPart::Weight) {
            expected.push(ExpectedTensor::new(
                name.0,
                DType::BF16,
                [hidden],
                "Final model RMSNorm scale weight",
            ));
        }
        if !tie_word_embeddings {
            Self::append_quant_linear(
                expected,
                namer,
                TensorRole::LmHead,
                vocab,
                hidden,
                quant,
                "Output LM head",
            );
        }
    }

    /// Build the complete list of expected tensors from a `ModelSpec` using the provided `TensorNamer`.
    #[must_use]
    pub fn expected_tensors(spec: &ModelSpec, namer: &dyn TensorNamer) -> Vec<ExpectedTensor> {
        let mut expected = Vec::with_capacity(1200);

        let vocab = spec.dims.vocab_size;
        let hidden = spec.dims.hidden_size;
        let tie = spec.dims.tie_word_embeddings;

        Self::append_global_expected(&mut expected, namer, vocab, hidden, tie, &spec.quant);

        for plan in &spec.layers {
            let l = plan.layer_idx.get();

            if let Some(name) = namer.name(TensorRole::LayerInputNorm(l), WeightPart::Weight) {
                expected.push(ExpectedTensor::new(
                    name.0,
                    DType::BF16,
                    [hidden],
                    "Input RMSNorm weight",
                ));
            }
            if let Some(name) =
                namer.name(TensorRole::LayerPostAttentionNorm(l), WeightPart::Weight)
            {
                expected.push(ExpectedTensor::new(
                    name.0,
                    DType::BF16,
                    [hidden],
                    "Post-attention RMSNorm weight",
                ));
            }

            if let Some(attn_spec) = spec.attn_cfgs.get(plan.attn_cfg.get()) {
                match attn_spec {
                    AttentionSpec::Kda(kda) => {
                        Self::append_kda_expected(
                            &mut expected,
                            namer,
                            l,
                            hidden,
                            kda,
                            &spec.quant,
                        );
                    }
                    AttentionSpec::Mla(mla) => {
                        Self::append_mla_expected(
                            &mut expected,
                            namer,
                            l,
                            hidden,
                            mla,
                            &spec.quant,
                            spec.arch == crate::arch::gigachat4::ARCH_ID_GIGACHAT4,
                        );
                    }
                    AttentionSpec::Gqa(gqa) => {
                        Self::append_gqa_expected(
                            &mut expected,
                            namer,
                            l,
                            hidden,
                            gqa,
                            &spec.quant,
                        );
                    }
                    AttentionSpec::Mamba2(_) | AttentionSpec::Rwkv7(_) => {}
                }
            }

            if let Some(mlp_spec) = spec.mlp_cfgs.get(plan.mlp_cfg.get()) {
                match mlp_spec {
                    MlpSpec::Dense(dense) => {
                        Self::append_dense_mlp_expected(
                            &mut expected,
                            namer,
                            l,
                            hidden,
                            dense.intermediate,
                            &spec.quant,
                        );
                    }
                    MlpSpec::Moe(moe) => {
                        Self::append_moe_expected(
                            &mut expected,
                            namer,
                            l,
                            hidden,
                            moe,
                            spec.quirks.router_dtype,
                            &spec.quant,
                        );
                    }
                }
            }
        }

        expected
    }

    /// Build expected tensors for a model spec using its architecture namer.
    ///
    /// # Errors
    /// Returns [`ModelError`] if the architecture is not recognized.
    pub fn expected_tensors_for_spec(spec: &ModelSpec) -> Result<Vec<ExpectedTensor>, ModelError> {
        let namer = Self::resolve_namer(spec.arch)?;
        Ok(Self::expected_tensors(spec, namer))
    }

    /// Build expected tensors from a `ModelConfig`.
    ///
    /// # Errors
    /// Returns [`ModelError`] if the architecture is not recognized.
    pub fn expected_tensors_for_config(
        config: &ModelConfig,
    ) -> Result<Vec<ExpectedTensor>, ModelError> {
        let spec = config.to_spec();
        Self::expected_tensors_for_spec(&spec)
    }

    fn append_kda_expected(
        expected: &mut Vec<ExpectedTensor>,
        namer: &dyn TensorNamer,
        l: usize,
        hidden: usize,
        kda: &KdaSpec,
        quant: &QuantScheme,
    ) {
        crate::weights_kda::append_kda_expected(expected, namer, l, hidden, kda, quant);
    }

    fn append_mla_expected(
        expected: &mut Vec<ExpectedTensor>,
        namer: &dyn TensorNamer,
        l: usize,
        hidden: usize,
        mla: &MlaSpec,
        quant: &QuantScheme,
        elementwise_gate: bool,
    ) {
        let q_lora_rank = mla.q_lora_rank;
        let kv_lora_rank = mla.kv_lora_rank;
        let nope_dim = mla.qk_nope_head_dim;
        let rope_dim = mla.qk_rope_head_dim;
        let v_head_dim = mla.v_head_dim;
        let num_heads = mla.num_heads.get();

        let q_out_dim = num_heads * (nope_dim + rope_dim);
        let kv_down_dim = kv_lora_rank + rope_dim;
        let kv_up_dim = num_heads * (nope_dim + v_head_dim);
        let dense_in_dim = num_heads * v_head_dim;

        Self::append_quant_linear(
            expected,
            namer,
            TensorRole::MlaQaProj(l),
            q_lora_rank,
            hidden,
            quant,
            "MLA query down-projection",
        );
        if let Some(name) = namer.name(TensorRole::MlaQaLayernorm(l), WeightPart::Weight) {
            expected.push(ExpectedTensor::new(
                name.0,
                DType::BF16,
                [q_lora_rank],
                "MLA query rank layernorm weight",
            ));
        }
        for (role, out_d, in_d, desc) in [
            (
                TensorRole::MlaQbProj(l),
                q_out_dim,
                q_lora_rank,
                "MLA query up-projection",
            ),
            (
                TensorRole::MlaKvAProj(l),
                kv_down_dim,
                hidden,
                "MLA KV down-projection",
            ),
        ] {
            Self::append_quant_linear(expected, namer, role, out_d, in_d, quant, desc);
        }
        if let Some(name) = namer.name(TensorRole::MlaKvALayernorm(l), WeightPart::Weight) {
            expected.push(ExpectedTensor::new(
                name.0,
                DType::BF16,
                [kv_lora_rank],
                "MLA KV latent layernorm weight",
            ));
        }
        for (role, out_d, in_d, desc) in [
            (
                TensorRole::MlaKvBProj(l),
                kv_up_dim,
                kv_lora_rank,
                "MLA KV up-projection",
            ),
            (
                TensorRole::MlaGProj(l),
                if elementwise_gate {
                    dense_in_dim
                } else {
                    num_heads
                },
                hidden,
                "MLA output gate projection",
            ),
            (
                TensorRole::MlaDense(l),
                hidden,
                dense_in_dim,
                "MLA output projection (dense)",
            ),
        ] {
            Self::append_quant_linear(expected, namer, role, out_d, in_d, quant, desc);
        }
    }

    fn append_gqa_expected(
        expected: &mut Vec<ExpectedTensor>,
        namer: &dyn TensorNamer,
        l: usize,
        hidden: usize,
        gqa: &GqaSpec,
        quant: &QuantScheme,
    ) {
        let q_dim = gqa.q_heads.get() * gqa.head_dim;
        let q_proj_dim = if gqa.attn_output_gate {
            q_dim * 2
        } else {
            q_dim
        };
        let kv_dim = gqa.kv_heads.get() * gqa.head_dim;

        for (role, out_d, in_d, desc) in [
            (
                TensorRole::GqaQProj(l),
                q_proj_dim,
                hidden,
                "GQA query projection",
            ),
            (
                TensorRole::GqaKProj(l),
                kv_dim,
                hidden,
                "GQA key projection",
            ),
            (
                TensorRole::GqaVProj(l),
                kv_dim,
                hidden,
                "GQA value projection",
            ),
            (
                TensorRole::GqaOProj(l),
                hidden,
                q_dim,
                "GQA output projection",
            ),
        ] {
            Self::append_quant_linear(expected, namer, role, out_d, in_d, quant, desc);
        }
    }

    fn append_dense_mlp_expected(
        expected: &mut Vec<ExpectedTensor>,
        namer: &dyn TensorNamer,
        l: usize,
        hidden: usize,
        inter: usize,
        quant: &QuantScheme,
    ) {
        for (role, out_d, in_d, desc) in [
            (
                TensorRole::DenseGateProj(l),
                inter,
                hidden,
                "Dense MLP gate projection",
            ),
            (
                TensorRole::DenseUpProj(l),
                inter,
                hidden,
                "Dense MLP up projection",
            ),
            (
                TensorRole::DenseDownProj(l),
                hidden,
                inter,
                "Dense MLP down projection",
            ),
        ] {
            Self::append_quant_linear(expected, namer, role, out_d, in_d, quant, desc);
        }
    }

    fn append_moe_shared_expected(
        expected: &mut Vec<ExpectedTensor>,
        namer: &dyn TensorNamer,
        l: usize,
        hidden: usize,
        shared: &flm_common::SharedExpertSpec,
        quant: &QuantScheme,
    ) {
        let s_inter = shared.intermediate;
        for (role, out_d, in_d, desc) in [
            (
                TensorRole::MoeSharedGateProj(l),
                s_inter,
                hidden,
                "Shared expert gate projection",
            ),
            (
                TensorRole::MoeSharedUpProj(l),
                s_inter,
                hidden,
                "Shared expert up projection",
            ),
            (
                TensorRole::MoeSharedDownProj(l),
                hidden,
                s_inter,
                "Shared expert down projection",
            ),
        ] {
            Self::append_quant_linear(expected, namer, role, out_d, in_d, quant, desc);
        }
    }

    fn append_moe_expected(
        expected: &mut Vec<ExpectedTensor>,
        namer: &dyn TensorNamer,
        l: usize,
        hidden: usize,
        moe: &flm_common::MoeSpec,
        router_dtype: DType,
        quant: &QuantScheme,
    ) {
        let num_experts = moe.n_routed.get();
        let r_inter = moe.intermediate;

        // Router Gate (Trap T10: gate.weight is plain BF16/router_dtype, NOT quantised!)
        if router_dtype == DType::U32 {
            if let Some(name) = namer.name(TensorRole::MoeRouterGate(l), WeightPart::Weight) {
                expected.push(ExpectedTensor::new(
                    name.0,
                    DType::U32,
                    [num_experts, hidden.div_euclid(4)],
                    "Router gating matrix (quantised 8-bit U32 words)",
                ));
            }
            if let Some(name) = namer.name(TensorRole::MoeRouterGate(l), WeightPart::Scales) {
                expected.push(ExpectedTensor::new(
                    name.0,
                    DType::BF16,
                    [num_experts, quant_blocks(hidden, 64)],
                    "Router gating matrix affine scales",
                ));
            }
            if let Some(name) = namer.name(TensorRole::MoeRouterGate(l), WeightPart::Biases) {
                expected.push(ExpectedTensor::new(
                    name.0,
                    DType::BF16,
                    [num_experts, quant_blocks(hidden, 64)],
                    "Router gating matrix affine biases",
                ));
            }
        } else if let Some(name) = namer.name(TensorRole::MoeRouterGate(l), WeightPart::Weight) {
            expected.push(ExpectedTensor::new(
                name.0,
                router_dtype,
                [num_experts, hidden],
                "Router gating matrix (unquantised BF16, Trap T10)",
            ));
        }
        if let Some(name) = namer.name(TensorRole::MoeExpertBias(l), WeightPart::Weight) {
            expected.push(ExpectedTensor::new(
                name.0,
                DType::BF16,
                [num_experts],
                "Router expert selection bias (BF16)",
            ));
        }

        // Shared expert
        if let Some(shared) = &moe.shared {
            Self::append_moe_shared_expected(expected, namer, l, hidden, shared, quant);
        }

        // Routed experts
        match moe.layout {
            ExpertLayout::Stacked | ExpertLayout::ContiguousBundle => {
                for (role, dims, desc) in [
                    (
                        TensorRole::MoeExpertsGateProj(l),
                        [r_inter, hidden],
                        "Stacked routed experts gate projection",
                    ),
                    (
                        TensorRole::MoeExpertsUpProj(l),
                        [r_inter, hidden],
                        "Stacked routed experts up projection",
                    ),
                    (
                        TensorRole::MoeExpertsDownProj(l),
                        [hidden, r_inter],
                        "Stacked routed experts down projection",
                    ),
                ] {
                    Self::append_stacked_quant_linear(
                        expected,
                        namer,
                        role,
                        num_experts,
                        dims,
                        quant,
                        desc,
                    );
                }
            }
            ExpertLayout::PerExpert => {
                for e in 0..num_experts {
                    for (role, out_d, in_d, desc) in [
                        (
                            TensorRole::MoeExpertGateProj {
                                layer: l,
                                expert: e,
                            },
                            r_inter,
                            hidden,
                            "Per-expert gate projection",
                        ),
                        (
                            TensorRole::MoeExpertUpProj {
                                layer: l,
                                expert: e,
                            },
                            r_inter,
                            hidden,
                            "Per-expert up projection",
                        ),
                        (
                            TensorRole::MoeExpertDownProj {
                                layer: l,
                                expert: e,
                            },
                            hidden,
                            r_inter,
                            "Per-expert down projection",
                        ),
                    ] {
                        Self::append_quant_linear(expected, namer, role, out_d, in_d, quant, desc);
                    }
                }
            }
        }
    }

    /// Validate the safetensors archive against the expected tensors and construct the `WeightMap`.
    ///
    /// # Errors
    /// Returns `WeightError` if any tensor is missing, has an unexpected shape, unexpected dtype,
    /// or violates Trap T10.
    pub fn validate(safetensors: &SafeTensors, config: &ModelConfig) -> Result<Self, WeightError> {
        let spec = config.to_spec();
        Self::validate_spec(safetensors, &spec)
    }

    /// Validate the safetensors archive against the expected tensors using a `ModelSpec`.
    ///
    /// # Errors
    /// Returns `WeightError` if any tensor is missing, has an unexpected shape, unexpected dtype,
    /// or violates Trap T10.
    pub fn validate_spec(safetensors: &SafeTensors, spec: &ModelSpec) -> Result<Self, WeightError> {
        let namer = Self::resolve_namer(spec.arch).map_err(|e| match e {
            ModelError::UnsupportedArchitecture(arch) => WeightError::UnsupportedArchitecture(arch),
            _ => WeightError::MissingTensor {
                name: String::new(),
                reason: "Unsupported architecture",
            },
        })?;
        Self::validate_with_namer(safetensors, spec, namer)
    }

    fn resolve_checkpoint_desc<'a>(
        safetensors: &'a SafeTensors,
        name: &str,
    ) -> Option<&'a TensorDesc> {
        let lm_prefixed = format!("{PREFIX_LANGUAGE_MODEL}{name}");
        let switch_mlp = name.replace(SUBSTR_ROUTED_EXPERTS, SUBSTR_SWITCH_MLP);
        let lm_switch_mlp = lm_prefixed.replace(SUBSTR_ROUTED_EXPERTS, SUBSTR_SWITCH_MLP);
        safetensors
            .desc(name)
            .or_else(|| safetensors.desc(&lm_prefixed))
            .or_else(|| safetensors.desc(&switch_mlp))
            .or_else(|| safetensors.desc(&lm_switch_mlp))
            .or_else(|| {
                let suffix = name.strip_prefix(TENSOR_LM_HEAD_PREFIX)?;
                let embed_key = format!("{TENSOR_EMBED_TOKENS_PREFIX}{suffix}");
                let lm_embed_key = format!("{TENSOR_LM_EMBED_TOKENS_PREFIX}{suffix}");
                safetensors
                    .desc(&embed_key)
                    .or_else(|| safetensors.desc(&lm_embed_key))
            })
    }

    /// Validate the safetensors archive against the expected tensors using a `ModelSpec` and custom `TensorNamer`.
    ///
    /// # Errors
    /// Returns `WeightError` if any tensor is missing, has an unexpected shape, unexpected dtype,
    /// or violates Trap T10.
    pub fn validate_with_namer(
        safetensors: &SafeTensors,
        spec: &ModelSpec,
        namer: &dyn TensorNamer,
    ) -> Result<Self, WeightError> {
        let expected_list = Self::expected_tensors(spec, namer);
        let mut map = Self::new();

        let is_gigachat4 = spec.arch == crate::arch::gigachat4::ARCH_ID_GIGACHAT4;
        for exp in expected_list {
            let Some(desc) = Self::resolve_checkpoint_desc(safetensors, &exp.name) else {
                if let Some(stem) = exp
                    .name
                    .strip_suffix(SUFFIX_SCALES)
                    .or_else(|| exp.name.strip_suffix(SUFFIX_BIASES))
                {
                    let weight_key = format!("{stem}{SUFFIX_WEIGHT}");
                    if Self::resolve_checkpoint_desc(safetensors, &weight_key)
                        .is_some_and(|w| matches!(w.dtype, DType::BF16 | DType::F16 | DType::F32))
                    {
                        continue;
                    }
                }
                if is_gigachat4
                    && let Some(attn_prefix) = exp
                        .name
                        .strip_suffix(".kv_b_proj.weight")
                        .or_else(|| exp.name.strip_suffix(".kv_b_proj.scales"))
                        .or_else(|| exp.name.strip_suffix(".kv_b_proj.biases"))
                {
                    let embed_q = format!("{attn_prefix}.embed_q.weight");
                    let unembed_out = format!("{attn_prefix}.unembed_out.weight");
                    if safetensors.desc(&embed_q).is_some()
                        && safetensors.desc(&unembed_out).is_some()
                    {
                        continue;
                    }
                }
                return Err(WeightError::MissingTensor {
                    name: exp.name.clone(),
                    reason: exp.description,
                });
            };

            let is_float_desc = matches!(desc.dtype, DType::BF16 | DType::F16 | DType::F32);
            let is_transposed_conv1d = exp.name.ends_with(SUFFIX_CONV1D_WEIGHT)
                && matches!(
                    (desc.shape.as_slice(), exp.shape.as_slice()),
                    (&[d0, d1, d2], &[e0, e1, e2]) if d0 == e0 && d2 == e1 && d1 == e2
                );
            let is_unquantized_linear_weight = exp.dtype == DType::U32
                && is_float_desc
                && matches!(
                    (desc.shape.as_slice(), exp.shape.as_slice()),
                    (&[d0, d1], &[e0, e1]) if d0 == e0 && packed_dim(d1) == e1
                );
            let is_mixed_affine8_weight = exp.dtype == DType::U32
                && desc.dtype == DType::U32
                && matches!(
                    (desc.shape.as_slice(), exp.shape.as_slice()),
                    (&[d0, d1], &[e0, e1]) if d0 == e0 && d1 == e1.saturating_mul(2)
                );
            let has_scales_and_biases = exp.name.strip_suffix(SUFFIX_WEIGHT).is_some_and(|stem| {
                Self::resolve_checkpoint_desc(safetensors, &format!("{stem}{SUFFIX_SCALES}"))
                    .is_some()
                    && Self::resolve_checkpoint_desc(safetensors, &format!("{stem}{SUFFIX_BIASES}"))
                        .is_some()
            });
            let is_mlx_affine_bits_weight =
                crate::loader::affine_bits::is_mlx_affine_bits_weight_shape(
                    exp.dtype,
                    exp.shape.as_slice(),
                    desc,
                    &spec.quant,
                    has_scales_and_biases,
                );

            if desc.shape != exp.shape
                && !is_transposed_conv1d
                && !is_unquantized_linear_weight
                && !is_mixed_affine8_weight
                && !is_mlx_affine_bits_weight
            {
                return Err(WeightError::ShapeMismatch {
                    name: exp.name.clone(),
                    expected: Box::new(exp.shape),
                    actual: Box::new(desc.shape),
                });
            }

            if desc.dtype != exp.dtype && !is_unquantized_linear_weight {
                if exp.dtype == DType::BF16
                    && exp.name.ends_with(SUFFIX_MLP_GATE_WEIGHT)
                    && !is_float_desc
                {
                    return Err(WeightError::TrapT10RouterQuantised {
                        name: exp.name.clone(),
                        found: desc.dtype,
                    });
                }
                if !(exp.dtype == DType::BF16 && is_float_desc) {
                    return Err(WeightError::DTypeMismatch {
                        name: exp.name.clone(),
                        expected: exp.dtype,
                        actual: desc.dtype,
                    });
                }
            }

            map.canonical_keys.push(exp.name.clone());
            map.register_aliases(&exp.name);
        }

        Ok(map)
    }

    fn register_aliases(&mut self, canonical: &str) {
        self.logical_to_canonical
            .insert(canonical.to_owned(), canonical.to_owned());

        // Alias `model.layers.{l}.` to `layer[{l}].`
        if let Some(rest) = canonical.strip_prefix("model.layers.")
            && let Some((layer_str, sub)) = rest.split_once('.')
        {
            let logical = format!("layer[{layer_str}].{sub}");
            self.logical_to_canonical
                .insert(logical, canonical.to_owned());

            // Also provide shortened `.attn.` for `.attention.`
            if let Some(attn_sub) = sub.strip_prefix("attention.") {
                let short_attn = format!("layer[{layer_str}].attn.{attn_sub}");
                self.logical_to_canonical
                    .insert(short_attn, canonical.to_owned());
            }
        }

        // Word embeddings aliases
        if let Some(sub) = canonical.strip_prefix("model.word_embeddings.") {
            self.logical_to_canonical
                .insert(format!("embed_tokens.{sub}"), canonical.to_owned());
            self.logical_to_canonical
                .insert(format!("word_embeddings.{sub}"), canonical.to_owned());
        }

        // Final norm aliases
        if let Some(sub) = canonical.strip_prefix("model.norm.") {
            self.logical_to_canonical
                .insert(format!("norm.{sub}"), canonical.to_owned());
        }
    }
}
