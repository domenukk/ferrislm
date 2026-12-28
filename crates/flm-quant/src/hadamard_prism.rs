//! `PrismML` `prism.hadamard.*` metadata parser and Sylvester Walsh-Hadamard rotation (`Track L207.C`).
//!
//! Supports power-of-two `block_size` up to `1024` with explicit or identity `±1` sign vectors.
//!
//! Matches `PrismML-Eng/llama.cpp` (`prism-b12220-41c86f7`) `src/llama-model.cpp` and
//! `src/llama-graph.cpp`:
//! - Forward input rotation (for folded weights in `prism.hadamard.weight_names`):
//!   `y = (H_B / sqrt(B)) * (signs * x)` (element-wise signs first, then normalized Sylvester FWHT).
//! - Inverse output rotation (for inverse-folded weights in `prism.hadamard.inverse_weight_names`,
//!   e.g. `token_embd.weight`):
//!   `y = signs * ((H_B / sqrt(B)) * x)` (normalized Sylvester FWHT first, then element-wise signs).
//!
//! `sign_mode = "explicit-post"` stores `W_f = W * H * D` instead of `W * D * H`, so the signs multiply
//! the input after the transform: `y = signs * ((H_B / sqrt(B)) * x)`. That mode is defined by
//! `runtime/llama-cpp-explicit-post.patch` in `LoyalAI/loyal-6gb`.

use std::collections::{BTreeMap, BTreeSet};

use flm_common::{Error, Result, sampling::f64_to_f32_lossy};
use flm_safetensors::{GgufMappedStore, GgufMetadataValue, GgufTensorType};
use serde::{Deserialize, Serialize};
use wide::f32x8;

use crate::gguf_blocks::dequantize_gguf_row;

/// Common GGUF metadata prefix for `PrismML` Hadamard descriptors.
pub const META_PRISM_HADAMARD_PREFIX: &str = "prism.hadamard.";
/// GGUF KV key for Prism Hadamard schema version (`1` or `2`).
pub const META_PRISM_HADAMARD_VERSION: &str = "prism.hadamard.version";
/// GGUF KV key indicating tied output embedding (`true` when `version == 2`).
pub const META_PRISM_HADAMARD_TIED_OUTPUT: &str = "prism.hadamard.tied_output";
/// GGUF KV key for Hadamard block size (power-of-two up to `1024`).
pub const META_PRISM_HADAMARD_BLOCK_SIZE: &str = "prism.hadamard.block_size";
/// GGUF KV key for transform name (`"normalized-sylvester-walsh-hadamard"`).
pub const META_PRISM_HADAMARD_TRANSFORM: &str = "prism.hadamard.transform";
/// GGUF KV key for transform axis (`"input-last-dimension"`).
pub const META_PRISM_HADAMARD_AXIS: &str = "prism.hadamard.axis";
/// GGUF KV key for sign mode (`"identity"`, `"explicit"` or `"explicit-post"`).
pub const META_PRISM_HADAMARD_SIGN_MODE: &str = "prism.hadamard.sign_mode";
/// GGUF KV key listing tensor names requiring forward input rotation.
pub const META_PRISM_HADAMARD_WEIGHT_NAMES: &str = "prism.hadamard.weight_names";
/// GGUF KV key listing tensor names requiring inverse output rotation (e.g. `token_embd.weight`).
pub const META_PRISM_HADAMARD_INVERSE_WEIGHT_NAMES: &str = "prism.hadamard.inverse_weight_names";
/// GGUF KV key listing widths of explicit sign vectors (`[2048, 6144]` or `[5120, 6144, 17408]`).
pub const META_PRISM_HADAMARD_SIGN_WIDTHS: &str = "prism.hadamard.sign_widths";
/// GGUF KV key storing concatenated explicit `±1` sign values in `sign_widths` order.
pub const META_PRISM_HADAMARD_SIGN_VALUES: &str = "prism.hadamard.sign_values";
/// GGUF KV key set when folded `ssm_out` weights keep the checkpoint's grouped value-head order.
pub const META_PRISM_HADAMARD_GDN_V_GROUPED: &str = "prism.hadamard.gdn_v_grouped";
/// Companion GGUF tensor name prefix for explicit sign tensors (`prism.hadamard.signs.{width}`).
pub const TENSOR_PRISM_HADAMARD_SIGNS_PREFIX: &str = "prism.hadamard.signs.";

/// Canonical transform identifier in `PrismML` GGUF headers.
pub const PRISM_TRANSFORM_NORMALIZED_SYLVESTER: &str = "normalized-sylvester-walsh-hadamard";
/// Canonical axis identifier in `PrismML` GGUF headers.
pub const PRISM_AXIS_INPUT_LAST_DIM: &str = "input-last-dimension";
/// Canonical sign mode for all-`+1` identity signs.
pub const PRISM_SIGN_MODE_IDENTITY: &str = "identity";
/// Canonical sign mode for explicit `±1` sign vectors.
pub const PRISM_SIGN_MODE_EXPLICIT: &str = "explicit";
/// Sign mode for explicit `±1` sign vectors applied after the transform.
pub const PRISM_SIGN_MODE_EXPLICIT_POST: &str = "explicit-post";

/// Minimum supported Sylvester Hadamard block size (`16`).
pub const PRISM_HADAMARD_MIN_BLOCK_SIZE: usize = 16;
/// Maximum supported Sylvester Hadamard block size (`1024`).
pub const PRISM_HADAMARD_MAX_BLOCK_SIZE: usize = 1024;
/// `PrismML` Hadamard schema version `1` (untied output).
pub const PRISM_HADAMARD_VERSION_1: u32 = 1;
/// `PrismML` Hadamard schema version `2` (tied output with `inverse_weight_names`).
pub const PRISM_HADAMARD_VERSION_2: u32 = 2;

const SIMD_LANES: usize = 8;
const POS_ONE_F32: f32 = 1.0;
const NEG_ONE_F32: f32 = -1.0;
const SIGN_EPS_F32: f32 = 1.0e-6;

/// Supported `PrismML` Hadamard transform family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrismHadamardTransform {
    /// Normalized Sylvester Walsh-Hadamard transform `H_B / sqrt(B)`.
    #[serde(rename = "normalized-sylvester-walsh-hadamard")]
    NormalizedSylvesterWalshHadamard,
}

impl PrismHadamardTransform {
    /// Parses a GGUF metadata transform string.
    ///
    /// # Errors
    /// Returns [`Error::Config`] for unknown transform strings.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw {
            PRISM_TRANSFORM_NORMALIZED_SYLVESTER => Ok(Self::NormalizedSylvesterWalshHadamard),
            other => Err(Error::Config(format!(
                "unsupported {META_PRISM_HADAMARD_TRANSFORM} value '{other}'"
            ))),
        }
    }

    /// Canonical wire identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NormalizedSylvesterWalshHadamard => PRISM_TRANSFORM_NORMALIZED_SYLVESTER,
        }
    }
}

/// Supported `PrismML` Hadamard transform axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrismHadamardAxis {
    /// Applies block-wise along the trailing input feature dimension.
    #[serde(rename = "input-last-dimension")]
    InputLastDimension,
}

impl PrismHadamardAxis {
    /// Parses a GGUF metadata axis string.
    ///
    /// # Errors
    /// Returns [`Error::Config`] for unsupported axes.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw {
            PRISM_AXIS_INPUT_LAST_DIM => Ok(Self::InputLastDimension),
            other => Err(Error::Config(format!(
                "unsupported {META_PRISM_HADAMARD_AXIS} value '{other}'"
            ))),
        }
    }

    /// Canonical wire identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InputLastDimension => PRISM_AXIS_INPUT_LAST_DIM,
        }
    }
}

/// Sign-flip vector mode for `PrismML` Hadamard rotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrismHadamardSignMode {
    /// All signs are `+1.0` (pure Sylvester FWHT without sign-flip diagonal).
    #[serde(rename = "identity")]
    Identity,
    /// Explicit per-width `±1` diagonal sign vectors provided in GGUF KV or companion tensors.
    #[serde(rename = "explicit")]
    Explicit,
    /// Explicit per-width `±1` sign vectors applied after the transform instead of before it.
    #[serde(rename = "explicit-post")]
    ExplicitPost,
}

impl PrismHadamardSignMode {
    /// Parses a GGUF metadata sign-mode string.
    ///
    /// # Errors
    /// Returns [`Error::Config`] for unknown sign modes.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw {
            PRISM_SIGN_MODE_IDENTITY => Ok(Self::Identity),
            PRISM_SIGN_MODE_EXPLICIT => Ok(Self::Explicit),
            PRISM_SIGN_MODE_EXPLICIT_POST => Ok(Self::ExplicitPost),
            other => Err(Error::Config(format!(
                "unsupported {META_PRISM_HADAMARD_SIGN_MODE} value '{other}'"
            ))),
        }
    }

    /// Canonical wire identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Identity => PRISM_SIGN_MODE_IDENTITY,
            Self::Explicit => PRISM_SIGN_MODE_EXPLICIT,
            Self::ExplicitPost => PRISM_SIGN_MODE_EXPLICIT_POST,
        }
    }

    /// Returns `true` when the checkpoint must provide sign vectors.
    #[must_use]
    pub const fn has_signs(self) -> bool {
        match self {
            Self::Identity => false,
            Self::Explicit | Self::ExplicitPost => true,
        }
    }

    /// Order of the sign flip and the transform for the inputs of folded weights.
    #[must_use]
    pub const fn input_direction(self) -> PrismRotationDirection {
        match self {
            Self::Identity | Self::Explicit => PrismRotationDirection::ForwardInput,
            Self::ExplicitPost => PrismRotationDirection::InverseOutput,
        }
    }
}

/// Direction of a `PrismML` Hadamard orthogonal rotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrismRotationDirection {
    /// Forward rotation for folded linear inputs: `(H_B / sqrt(B)) * (signs * x)`.
    ForwardInput,
    /// Inverse rotation for inverse-folded weights (e.g. `token_embd.weight`): `signs * ((H_B / sqrt(B)) * x)`.
    InverseOutput,
}

/// Validated `PrismML` `prism.hadamard.*` GGUF metadata and explicit sign vectors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrismHadamardMetadata {
    /// Schema version (`1` or `2`).
    pub version: u32,
    /// Whether output head is tied (`true` iff `version == 2`).
    pub tied_output: bool,
    /// Sylvester Walsh-Hadamard block size (power-of-two in `16..=1024`).
    pub block_size: usize,
    /// Transform family (`NormalizedSylvesterWalshHadamard`).
    pub transform: PrismHadamardTransform,
    /// Transform axis (`InputLastDimension`).
    pub axis: PrismHadamardAxis,
    /// Sign diagonal mode.
    pub sign_mode: PrismHadamardSignMode,
    /// Folded `ssm_out` weights expect their value heads grouped by key head instead of tiled.
    pub gdn_v_grouped: bool,
    /// Weight tensor names requiring forward input rotation.
    pub weight_names: BTreeSet<String>,
    /// Weight tensor names requiring inverse output rotation (e.g. `token_embd.weight`).
    pub inverse_weight_names: BTreeSet<String>,
    /// Declared sign widths in header order (e.g. `[5120, 6144, 17408]`).
    pub sign_widths: Vec<usize>,
    /// Validated `±1.0` sign vectors indexed by feature width.
    pub signs_by_width: BTreeMap<usize, Vec<f32>>,
}

impl PrismHadamardMetadata {
    /// Parses `prism.hadamard.*` metadata from a GGUF metadata KV map.
    ///
    /// Returns `Ok(None)` when no `prism.hadamard.*` keys exist in `metadata`.
    /// When `sign_mode` needs signs and `prism.hadamard.sign_values` is absent (for checkpoints
    /// storing companion `prism.hadamard.signs.{width}` tensors instead), use
    /// [`Self::from_gguf_store`] so companion tensors are loaded and validated.
    ///
    /// # Errors
    /// Returns [`Error::Config`] or [`Error::InvalidShape`] on partial, malformed, or out-of-range
    /// `prism.hadamard.*` metadata.
    pub fn from_gguf_metadata(
        metadata: &BTreeMap<String, GgufMetadataValue>,
    ) -> Result<Option<Self>> {
        Self::parse_inner(metadata, None)
    }

    /// Parses `prism.hadamard.*` metadata from a [`GgufMappedStore`], resolving explicit sign
    /// vectors from either `prism.hadamard.sign_values` KV or companion
    /// `prism.hadamard.signs.{width}` tensors.
    ///
    /// # Errors
    /// Returns [`Error::Config`] or [`Error::InvalidShape`] on malformed metadata or invalid signs.
    pub fn from_gguf_store(store: &GgufMappedStore) -> Result<Option<Self>> {
        Self::parse_inner(store.metadata(), Some(store))
    }

    fn parse_inner(
        metadata: &BTreeMap<String, GgufMetadataValue>,
        store: Option<&GgufMappedStore>,
    ) -> Result<Option<Self>> {
        let has_any = metadata
            .keys()
            .any(|k| k.starts_with(META_PRISM_HADAMARD_PREFIX));
        if !has_any {
            return Ok(None);
        }

        let version = req_meta_u32(metadata, META_PRISM_HADAMARD_VERSION)?;
        if version != PRISM_HADAMARD_VERSION_1 && version != PRISM_HADAMARD_VERSION_2 {
            return Err(Error::Config(format!(
                "unsupported {META_PRISM_HADAMARD_VERSION} {version} (expected 1 or 2)"
            )));
        }
        let tied_output = match metadata.get(META_PRISM_HADAMARD_TIED_OUTPUT) {
            Some(GgufMetadataValue::Bool(b)) => *b,
            Some(other) => {
                return Err(Error::Config(format!(
                    "{META_PRISM_HADAMARD_TIED_OUTPUT} must be bool, got {other:?}"
                )));
            }
            None => version == PRISM_HADAMARD_VERSION_2,
        };
        if tied_output && version != PRISM_HADAMARD_VERSION_2 {
            return Err(Error::Config(format!(
                "{META_PRISM_HADAMARD_TIED_OUTPUT}=true requires {META_PRISM_HADAMARD_VERSION}=2, got {version}"
            )));
        }

        let block_size =
            usize::try_from(req_meta_u32(metadata, META_PRISM_HADAMARD_BLOCK_SIZE)?)
                .map_err(|err| Error::InvalidShape(format!("block_size overflow: {err}")))?;
        validate_prism_block_size(block_size)?;

        let transform =
            PrismHadamardTransform::parse(req_meta_str(metadata, META_PRISM_HADAMARD_TRANSFORM)?)?;
        let axis = PrismHadamardAxis::parse(req_meta_str(metadata, META_PRISM_HADAMARD_AXIS)?)?;
        let sign_mode =
            PrismHadamardSignMode::parse(req_meta_str(metadata, META_PRISM_HADAMARD_SIGN_MODE)?)?;

        let weight_names: BTreeSet<String> =
            req_meta_string_array(metadata, META_PRISM_HADAMARD_WEIGHT_NAMES)?
                .into_iter()
                .collect();
        let inverse_weight_names: BTreeSet<String> =
            opt_meta_string_array(metadata, META_PRISM_HADAMARD_INVERSE_WEIGHT_NAMES)?
                .into_iter()
                .collect();

        // The order of signs and transform for inverse lookups in this mode is not defined upstream.
        if sign_mode == PrismHadamardSignMode::ExplicitPost && !inverse_weight_names.is_empty() {
            return Err(Error::Config(format!(
                "{META_PRISM_HADAMARD_SIGN_MODE}={PRISM_SIGN_MODE_EXPLICIT_POST} does not define {META_PRISM_HADAMARD_INVERSE_WEIGHT_NAMES}"
            )));
        }
        let gdn_v_grouped = match metadata.get(META_PRISM_HADAMARD_GDN_V_GROUPED) {
            Some(GgufMetadataValue::Bool(flag)) => *flag,
            Some(other) => {
                return Err(Error::Config(format!(
                    "{META_PRISM_HADAMARD_GDN_V_GROUPED} must be bool, got {other:?}"
                )));
            }
            None => false,
        };

        let sign_widths = opt_meta_usize_array(metadata, META_PRISM_HADAMARD_SIGN_WIDTHS)?;
        let mut signs_by_width = BTreeMap::new();
        let sign_wire = sign_mode.as_str();
        if sign_mode.has_signs() {
            if sign_widths.is_empty() {
                return Err(Error::Config(format!(
                    "{META_PRISM_HADAMARD_SIGN_MODE}={sign_wire} requires non-empty {META_PRISM_HADAMARD_SIGN_WIDTHS}"
                )));
            }
            for &w in &sign_widths {
                if w == 0 || !w.is_multiple_of(block_size) {
                    return Err(Error::InvalidShape(format!(
                        "{META_PRISM_HADAMARD_SIGN_WIDTHS} entry {w} must be a positive multiple of block_size {block_size}"
                    )));
                }
            }
            if let Some(raw_vals) = metadata.get(META_PRISM_HADAMARD_SIGN_VALUES) {
                let flat = parse_sign_values_kv(raw_vals)?;
                let total_expected: usize = sign_widths
                    .iter()
                    .try_fold(0usize, |acc, &w| acc.checked_add(w))
                    .ok_or_else(|| Error::InvalidShape("sign_widths sum overflow".to_owned()))?;
                if flat.len() != total_expected {
                    return Err(Error::InvalidShape(format!(
                        "{META_PRISM_HADAMARD_SIGN_VALUES} len {} != sum({META_PRISM_HADAMARD_SIGN_WIDTHS}) {total_expected}",
                        flat.len()
                    )));
                }
                let mut cursor = 0usize;
                for &w in &sign_widths {
                    let slice = flat
                        .get(cursor..cursor + w)
                        .ok_or_else(|| Error::InvalidShape("sign_values slice OOB".to_owned()))?;
                    if signs_by_width.insert(w, slice.to_vec()).is_some() {
                        return Err(Error::Config(format!(
                            "duplicate width {w} in {META_PRISM_HADAMARD_SIGN_WIDTHS}"
                        )));
                    }
                    cursor += w;
                }
            } else if let Some(gguf) = store {
                for &w in &sign_widths {
                    let tensor_name = format!("{TENSOR_PRISM_HADAMARD_SIGNS_PREFIX}{w}");
                    let signs = load_companion_sign_tensor(gguf, &tensor_name, w)?;
                    if signs_by_width.insert(w, signs).is_some() {
                        return Err(Error::Config(format!(
                            "duplicate width {w} in {META_PRISM_HADAMARD_SIGN_WIDTHS}"
                        )));
                    }
                }
            } else {
                return Err(Error::Config(format!(
                    "{META_PRISM_HADAMARD_SIGN_MODE}={sign_wire} missing {META_PRISM_HADAMARD_SIGN_VALUES} and no GGUF store provided for companion sign tensors"
                )));
            }
        }

        Ok(Some(Self {
            version,
            tied_output,
            block_size,
            transform,
            axis,
            sign_mode,
            gdn_v_grouped,
            weight_names,
            inverse_weight_names,
            sign_widths,
            signs_by_width,
        }))
    }

    /// Returns `true` if `tensor_name` requires forward input Hadamard rotation.
    #[must_use]
    pub fn requires_input_rotation(&self, tensor_name: &str) -> bool {
        self.weight_names.contains(tensor_name)
    }

    /// Returns `true` if `tensor_name` requires inverse output Hadamard rotation.
    #[must_use]
    pub fn requires_inverse_output_rotation(&self, tensor_name: &str) -> bool {
        self.inverse_weight_names.contains(tensor_name)
    }

    /// Returns the explicit `±1.0` sign slice for `width` when `sign_mode == Explicit`, or `None`
    /// when `sign_mode == Identity`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] when `sign_mode == Explicit` and `width` is missing.
    pub fn signs_for_width(&self, width: usize) -> Result<Option<&[f32]>> {
        match self.sign_mode {
            PrismHadamardSignMode::Identity => Ok(None),
            PrismHadamardSignMode::Explicit | PrismHadamardSignMode::ExplicitPost => self
                .signs_by_width
                .get(&width)
                .map(|v| Some(v.as_slice()))
                .ok_or_else(|| {
                    Error::InvalidShape(format!(
                        "missing explicit Prism Hadamard sign vector for width {width}"
                    ))
                }),
        }
    }

    /// Rotates an input `row` in place so that a folded weight can consume it.
    ///
    /// Signs come first, then the transform; [`PrismHadamardSignMode::ExplicitPost`] swaps the two.
    ///
    /// # Errors
    /// Propagates missing sign vectors or invalid dimensions.
    pub fn rotate_input_row_inplace(&self, row: &mut [f32]) -> Result<()> {
        let signs = self.signs_for_width(row.len())?;
        match self.sign_mode.input_direction() {
            PrismRotationDirection::ForwardInput => {
                prism_rotate_input_row_inplace(row, self.block_size, signs)
            }
            PrismRotationDirection::InverseOutput => {
                prism_unrotate_inverse_row_inplace(row, self.block_size, signs)
            }
        }
    }

    /// Undoes the folding of a weight `row` in place, the exact inverse of
    /// [`Self::rotate_input_row_inplace`].
    ///
    /// # Errors
    /// Propagates missing sign vectors or invalid dimensions.
    pub fn unrotate_inverse_row_inplace(&self, row: &mut [f32]) -> Result<()> {
        let signs = self.signs_for_width(row.len())?;
        match self.sign_mode.input_direction() {
            PrismRotationDirection::ForwardInput => {
                prism_unrotate_inverse_row_inplace(row, self.block_size, signs)
            }
            PrismRotationDirection::InverseOutput => {
                prism_rotate_input_row_inplace(row, self.block_size, signs)
            }
        }
    }
}

/// Validates that `block_size` is a power of two in `16..=1024`.
///
/// # Errors
/// Returns [`Error::InvalidArgument`] if `block_size` is out of range or not a power of two.
pub fn validate_prism_block_size(block_size: usize) -> Result<()> {
    if !(PRISM_HADAMARD_MIN_BLOCK_SIZE..=PRISM_HADAMARD_MAX_BLOCK_SIZE).contains(&block_size)
        || !block_size.is_power_of_two()
    {
        return Err(Error::InvalidArgument(format!(
            "Prism Hadamard block_size must be a power of two in {PRISM_HADAMARD_MIN_BLOCK_SIZE}..={PRISM_HADAMARD_MAX_BLOCK_SIZE}, got {block_size}"
        )));
    }
    Ok(())
}

/// Returns the exact normalization factor `1.0 / sqrt(block_size)` for a validated block size.
///
/// # Errors
/// Returns [`Error::InvalidArgument`] if `block_size` is not a supported power of two.
pub fn prism_inv_sqrt_block(block_size: usize) -> Result<f32> {
    validate_prism_block_size(block_size)?;
    let block_u32 = u32::try_from(block_size)
        .map_err(|err| Error::InvalidArgument(format!("block_size overflow: {err}")))?;
    Ok(f64_to_f32_lossy(
        1.0_f64 / f64::from(block_u32).sqrt(),
        POS_ONE_F32,
    ))
}

#[inline]
fn fwht8_array(v: [f32; SIMD_LANES]) -> [f32; SIMD_LANES] {
    let a0 = v[0] + v[1];
    let a1 = v[0] - v[1];
    let a2 = v[2] + v[3];
    let a3 = v[2] - v[3];
    let a4 = v[4] + v[5];
    let a5 = v[4] - v[5];
    let a6 = v[6] + v[7];
    let a7 = v[6] - v[7];

    let b0 = a0 + a2;
    let b1 = a1 + a3;
    let b2 = a0 - a2;
    let b3 = a1 - a3;
    let b4 = a4 + a6;
    let b5 = a5 + a7;
    let b6 = a4 - a6;
    let b7 = a5 - a7;

    [
        b0 + b4,
        b1 + b5,
        b2 + b6,
        b3 + b7,
        b0 - b4,
        b1 - b5,
        b2 - b6,
        b3 - b7,
    ]
}

/// Unnormalized in-place Sylvester Walsh-Hadamard transform `H_B x` over `block` (`16..=1024`,
/// power of two) using 8-lane SIMD butterfly stages with zero heap allocation.
///
/// # Errors
/// Returns [`Error::InvalidArgument`] if `block.len()` is not a power of two in `16..=1024`.
pub fn prism_fwht_block_inplace(block: &mut [f32]) -> Result<()> {
    validate_prism_block_size(block.len())?;
    let (chunks, _) = block.as_chunks_mut::<SIMD_LANES>();
    for chunk in chunks.iter_mut() {
        *chunk = fwht8_array(*chunk);
    }
    let num_chunks = chunks.len();
    let mut h_chunks = 1usize;
    while h_chunks < num_chunks {
        let step = h_chunks * 2;
        for group in chunks.chunks_exact_mut(step) {
            let (lo_half, hi_half) = group.split_at_mut(h_chunks);
            for (lo_slot, hi_slot) in lo_half.iter_mut().zip(hi_half.iter_mut()) {
                let lo = f32x8::new(*lo_slot);
                let hi = f32x8::new(*hi_slot);
                *lo_slot = (lo + hi).to_array();
                *hi_slot = (lo - hi).to_array();
            }
        }
        h_chunks = step;
    }
    Ok(())
}

/// Normalized in-place Sylvester Walsh-Hadamard transform `(H_B / sqrt(B)) x` over `block`.
///
/// # Errors
/// Returns [`Error::InvalidArgument`] if `block.len()` is not a power of two in `16..=1024`.
pub fn prism_normalized_fwht_block_inplace(block: &mut [f32]) -> Result<()> {
    let inv_sqrt = prism_inv_sqrt_block(block.len())?;
    prism_fwht_block_inplace(block)?;
    let scale_v = f32x8::splat(inv_sqrt);
    let (chunks, _) = block.as_chunks_mut::<SIMD_LANES>();
    for chunk in chunks.iter_mut() {
        *chunk = (f32x8::new(*chunk) * scale_v).to_array();
    }
    Ok(())
}

fn validate_sign_slice(signs: &[f32], expected_len: usize) -> Result<()> {
    if signs.len() != expected_len {
        return Err(Error::InvalidShape(format!(
            "Prism Hadamard sign vector length {} != row width {expected_len}",
            signs.len()
        )));
    }
    for (idx, &s) in signs.iter().enumerate() {
        if (s - POS_ONE_F32).abs() > SIGN_EPS_F32 && (s - NEG_ONE_F32).abs() > SIGN_EPS_F32 {
            return Err(Error::InvalidArgument(format!(
                "Prism Hadamard sign[{idx}] = {s} is not ±1.0"
            )));
        }
    }
    Ok(())
}

#[inline]
fn mul_signs_inplace(row: &mut [f32], signs: &[f32]) {
    let (r_chunks, r_rem) = row.as_chunks_mut::<SIMD_LANES>();
    let (s_chunks, s_rem) = signs.as_chunks::<SIMD_LANES>();
    for (rc, &sc) in r_chunks.iter_mut().zip(s_chunks.iter()) {
        *rc = (f32x8::new(*rc) * f32x8::new(sc)).to_array();
    }
    for (r, &s) in r_rem.iter_mut().zip(s_rem.iter()) {
        *r *= s;
    }
}

/// Applies forward input Prism Hadamard rotation to `row` in place.
///
/// Order: `(1)` optional element-wise sign flip `row *= signs`, `(2)` block-wise normalized
/// Sylvester FWHT `H_B / sqrt(B)`.
///
/// # Errors
/// Returns [`Error::InvalidArgument`] or [`Error::InvalidShape`] on invalid `block_size`,
/// misaligned `row.len()`, or mismatched/non-`±1` `signs`.
pub fn prism_rotate_input_row_inplace(
    row: &mut [f32],
    block_size: usize,
    signs: Option<&[f32]>,
) -> Result<()> {
    let inv_sqrt = prism_inv_sqrt_block(block_size)?;
    if row.is_empty() || !row.len().is_multiple_of(block_size) {
        return Err(Error::InvalidShape(format!(
            "row length {} must be a non-zero multiple of block_size {block_size}",
            row.len()
        )));
    }
    if let Some(s) = signs {
        validate_sign_slice(s, row.len())?;
        mul_signs_inplace(row, s);
    }
    let scale_v = f32x8::splat(inv_sqrt);
    for blk in row.chunks_exact_mut(block_size) {
        prism_fwht_block_inplace(blk)?;
        let (chunks, _) = blk.as_chunks_mut::<SIMD_LANES>();
        for chunk in chunks.iter_mut() {
            *chunk = (f32x8::new(*chunk) * scale_v).to_array();
        }
    }
    Ok(())
}

/// Applies inverse Prism Hadamard rotation to `row` in place.
///
/// Exact orthogonal inverse of [`prism_rotate_input_row_inplace`]: `(1)` block-wise normalized
/// Sylvester FWHT `H_B / sqrt(B)`, `(2)` optional element-wise sign flip `row *= signs`.
///
/// # Errors
/// Returns [`Error::InvalidArgument`] or [`Error::InvalidShape`] on invalid `block_size`,
/// misaligned `row.len()`, or mismatched/non-`±1` `signs`.
pub fn prism_unrotate_inverse_row_inplace(
    row: &mut [f32],
    block_size: usize,
    signs: Option<&[f32]>,
) -> Result<()> {
    let inv_sqrt = prism_inv_sqrt_block(block_size)?;
    if row.is_empty() || !row.len().is_multiple_of(block_size) {
        return Err(Error::InvalidShape(format!(
            "row length {} must be a non-zero multiple of block_size {block_size}",
            row.len()
        )));
    }
    if let Some(s) = signs {
        validate_sign_slice(s, row.len())?;
    }
    let scale_v = f32x8::splat(inv_sqrt);
    for blk in row.chunks_exact_mut(block_size) {
        prism_fwht_block_inplace(blk)?;
        let (chunks, _) = blk.as_chunks_mut::<SIMD_LANES>();
        for chunk in chunks.iter_mut() {
            *chunk = (f32x8::new(*chunk) * scale_v).to_array();
        }
    }
    if let Some(s) = signs {
        mul_signs_inplace(row, s);
    }
    Ok(())
}

/// Applies forward or inverse Prism Hadamard rotation across every row of a flattened
/// `[num_rows, row_dim]` buffer.
///
/// # Errors
/// Propagates shape, block-size, or sign-vector validation errors.
pub fn prism_rotate_matrix_rows(
    data: &mut [f32],
    row_dim: usize,
    block_size: usize,
    signs: Option<&[f32]>,
    direction: PrismRotationDirection,
) -> Result<()> {
    if row_dim == 0 || data.is_empty() || !data.len().is_multiple_of(row_dim) {
        return Err(Error::InvalidShape(format!(
            "prism_rotate_matrix_rows invalid shape: len={}, row_dim={row_dim}",
            data.len()
        )));
    }
    for row in data.chunks_exact_mut(row_dim) {
        match direction {
            PrismRotationDirection::ForwardInput => {
                prism_rotate_input_row_inplace(row, block_size, signs)?;
            }
            PrismRotationDirection::InverseOutput => {
                prism_unrotate_inverse_row_inplace(row, block_size, signs)?;
            }
        }
    }
    Ok(())
}

fn req_meta_u32(meta: &BTreeMap<String, GgufMetadataValue>, key: &str) -> Result<u32> {
    match meta.get(key) {
        Some(GgufMetadataValue::U32(v)) => Ok(*v),
        Some(GgufMetadataValue::I32(v)) if *v >= 0 => {
            u32::try_from(*v).map_err(|err| Error::Config(format!("{key} overflow: {err}")))
        }
        Some(GgufMetadataValue::U64(v)) => {
            u32::try_from(*v).map_err(|err| Error::Config(format!("{key} overflow: {err}")))
        }
        Some(GgufMetadataValue::I64(v)) if *v >= 0 => {
            u32::try_from(*v).map_err(|err| Error::Config(format!("{key} overflow: {err}")))
        }
        Some(other) => Err(Error::Config(format!(
            "{key} expected non-negative integer, got {other:?}"
        ))),
        None => Err(Error::Config(format!(
            "missing required GGUF metadata '{key}'"
        ))),
    }
}

fn req_meta_str<'a>(meta: &'a BTreeMap<String, GgufMetadataValue>, key: &str) -> Result<&'a str> {
    match meta.get(key) {
        Some(GgufMetadataValue::String(s)) => Ok(s.as_str()),
        Some(other) => Err(Error::Config(format!(
            "{key} expected string, got {other:?}"
        ))),
        None => Err(Error::Config(format!(
            "missing required GGUF metadata '{key}'"
        ))),
    }
}

fn req_meta_string_array(
    meta: &BTreeMap<String, GgufMetadataValue>,
    key: &str,
) -> Result<Vec<String>> {
    match meta.get(key) {
        Some(GgufMetadataValue::StringArray(arr)) => Ok(arr.clone()),
        Some(other) => Err(Error::Config(format!(
            "{key} expected string array, got {other:?}"
        ))),
        None => Err(Error::Config(format!(
            "missing required GGUF metadata '{key}'"
        ))),
    }
}

fn opt_meta_string_array(
    meta: &BTreeMap<String, GgufMetadataValue>,
    key: &str,
) -> Result<Vec<String>> {
    match meta.get(key) {
        None => Ok(Vec::new()),
        Some(GgufMetadataValue::StringArray(arr)) => Ok(arr.clone()),
        Some(other) => Err(Error::Config(format!(
            "{key} expected string array, got {other:?}"
        ))),
    }
}

fn opt_meta_usize_array(
    meta: &BTreeMap<String, GgufMetadataValue>,
    key: &str,
) -> Result<Vec<usize>> {
    match meta.get(key) {
        None => Ok(Vec::new()),
        Some(GgufMetadataValue::U32Array(arr)) => arr
            .iter()
            .map(|&v| usize::try_from(v).map_err(|e| Error::Config(format!("{key}: {e}"))))
            .collect(),
        Some(GgufMetadataValue::I32Array(arr)) => arr
            .iter()
            .map(|&v| usize::try_from(v).map_err(|e| Error::Config(format!("{key}: {e}"))))
            .collect(),
        Some(GgufMetadataValue::U64Array(arr)) => arr
            .iter()
            .map(|&v| usize::try_from(v).map_err(|e| Error::Config(format!("{key}: {e}"))))
            .collect(),
        Some(GgufMetadataValue::I64Array(arr)) => arr
            .iter()
            .map(|&v| usize::try_from(v).map_err(|e| Error::Config(format!("{key}: {e}"))))
            .collect(),
        Some(other) => Err(Error::Config(format!(
            "{key} expected integer array, got {other:?}"
        ))),
    }
}

fn parse_sign_values_kv(raw: &GgufMetadataValue) -> Result<Vec<f32>> {
    let parsed: Vec<f32> = match raw {
        GgufMetadataValue::I8Array(v) => v.iter().map(|&x| f32::from(x)).collect(),
        GgufMetadataValue::I16Array(v) => v.iter().map(|&x| f32::from(x)).collect(),
        GgufMetadataValue::I32Array(v) => {
            let mut out = Vec::with_capacity(v.len());
            for &x in v {
                match x {
                    1 => out.push(POS_ONE_F32),
                    -1 => out.push(NEG_ONE_F32),
                    other => {
                        return Err(Error::Config(format!(
                            "{META_PRISM_HADAMARD_SIGN_VALUES} contains invalid sign {other} (expected ±1)"
                        )));
                    }
                }
            }
            return Ok(out);
        }
        GgufMetadataValue::F32Array(v) => v.clone(),
        other => {
            return Err(Error::Config(format!(
                "{META_PRISM_HADAMARD_SIGN_VALUES} expected I8/I16/I32/F32 array, got {other:?}"
            )));
        }
    };
    validate_sign_slice(&parsed, parsed.len())?;
    Ok(parsed)
}

fn load_companion_sign_tensor(
    store: &GgufMappedStore,
    tensor_name: &str,
    expected_width: usize,
) -> Result<Vec<f32>> {
    let desc = store.tensors().get(tensor_name).ok_or_else(|| {
        Error::Config(format!(
            "missing companion Prism Hadamard sign tensor '{tensor_name}'"
        ))
    })?;
    let raw = store.tensor_bytes(tensor_name)?;
    let mut numel = 1usize;
    for &d in &desc.dimensions {
        let d_usize = usize::try_from(d).map_err(|err| {
            Error::InvalidShape(format!("sign tensor '{tensor_name}' dim overflow: {err}"))
        })?;
        numel = numel.checked_mul(d_usize).ok_or_else(|| {
            Error::InvalidShape(format!("sign tensor '{tensor_name}' shape overflow"))
        })?;
    }
    if numel != expected_width {
        return Err(Error::InvalidShape(format!(
            "companion sign tensor '{tensor_name}' has {numel} elems, expected {expected_width}"
        )));
    }
    let mut signs = vec![0.0_f32; expected_width];
    match desc.ggml_type {
        GgufTensorType::F32
        | GgufTensorType::F16
        | GgufTensorType::BF16
        | GgufTensorType::I8
        | GgufTensorType::I32 => {
            dequantize_gguf_row(desc.ggml_type, raw, &mut signs)?;
        }
        other => {
            return Err(Error::Config(format!(
                "unsupported dtype {other:?} for companion sign tensor '{tensor_name}'"
            )));
        }
    }
    validate_sign_slice(&signs, expected_width)?;
    Ok(signs)
}

#[cfg(test)]
mod tests {
    use flm_safetensors::{GGUF_DEFAULT_ALIGNMENT, build_gguf_v3_bytes};

    use super::*;

    fn idx_f32(i: usize) -> f32 {
        match u16::try_from(i) {
            Ok(v) => f32::from(v),
            Err(_overflow) => 0.0,
        }
    }

    #[test]
    fn sylvester_fwht_1024_and_512_orthogonality_and_sign_roundtrip() -> Result<()> {
        for &block_size in &[16usize, 64, 128, 512, 1024] {
            let width = block_size * 2;
            let orig_x: Vec<f32> = (0..width)
                .map(|i| (idx_f32(i) * 0.37).sin() * 2.5)
                .collect();
            let orig_w: Vec<f32> = (0..width)
                .map(|i| (idx_f32(i) * 0.23).cos() * 1.7)
                .collect();
            let signs: Vec<f32> = (0..width)
                .map(|i| if (i * 7 + 3) % 3 == 0 { -1.0 } else { 1.0 })
                .collect();

            let mut rot_x = orig_x.clone();
            let mut rot_w = orig_w.clone();
            prism_rotate_input_row_inplace(&mut rot_x, block_size, Some(&signs))?;
            prism_rotate_input_row_inplace(&mut rot_w, block_size, Some(&signs))?;

            // Orthogonal rotation preserves inner product: <R x, R w> == <x, w>.
            let dot_orig: f32 = orig_x.iter().zip(orig_w.iter()).map(|(a, b)| a * b).sum();
            let dot_rot: f32 = rot_x.iter().zip(rot_w.iter()).map(|(a, b)| a * b).sum();
            assert!(
                (dot_orig - dot_rot).abs() < 1e-3,
                "block_size={block_size} inner product drift: {dot_orig} vs {dot_rot}"
            );

            // Inverse rotation recovers original vector exactly.
            prism_unrotate_inverse_row_inplace(&mut rot_x, block_size, Some(&signs))?;
            let max_err = orig_x
                .iter()
                .zip(rot_x.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 1e-4,
                "block_size={block_size} roundtrip max_err={max_err}"
            );
        }
        Ok(())
    }

    fn sign_mode_metadata(sign_mode: &str, inverse: &[&str]) -> Result<PrismHadamardMetadata> {
        let text = |v: &str| GgufMetadataValue::String(v.to_owned());
        let names = |v: &[&str]| {
            GgufMetadataValue::StringArray(v.iter().map(|n| (*n).to_owned()).collect())
        };
        let signs = (0..32).map(|i| if i % 5 < 2 { -1 } else { 1 }).collect();
        let metadata = [
            (META_PRISM_HADAMARD_VERSION, GgufMetadataValue::U32(1)),
            (META_PRISM_HADAMARD_BLOCK_SIZE, GgufMetadataValue::U32(16)),
            (
                META_PRISM_HADAMARD_TRANSFORM,
                text(PRISM_TRANSFORM_NORMALIZED_SYLVESTER),
            ),
            (META_PRISM_HADAMARD_AXIS, text(PRISM_AXIS_INPUT_LAST_DIM)),
            (META_PRISM_HADAMARD_SIGN_MODE, text(sign_mode)),
            (
                META_PRISM_HADAMARD_WEIGHT_NAMES,
                names(&["blk.0.ffn_up.weight"]),
            ),
            (META_PRISM_HADAMARD_INVERSE_WEIGHT_NAMES, names(inverse)),
            (
                META_PRISM_HADAMARD_SIGN_WIDTHS,
                GgufMetadataValue::I32Array(vec![32]),
            ),
            (
                META_PRISM_HADAMARD_SIGN_VALUES,
                GgufMetadataValue::I32Array(signs),
            ),
        ]
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value))
        .collect();
        PrismHadamardMetadata::from_gguf_metadata(&metadata)?
            .ok_or_else(|| Error::Config("metadata has no Hadamard keys".to_owned()))
    }

    /// `row * M` for `M = H * D` (`explicit-post`) or `M = D * H` (`explicit`), from the matrix
    /// definition of the normalized Sylvester transform.
    fn fold_by_definition(row: &[f32], block: usize, signs: &[f32], signs_after: bool) -> Vec<f32> {
        let norm = 1.0 / idx_f32(block).sqrt();
        (0..row.len())
            .map(|col| {
                let start = col - col % block;
                (start..start + block)
                    .map(|src| {
                        let parity = ((src - start) & (col - start)).count_ones() % 2;
                        let hadamard = if parity == 0 { norm } else { -norm };
                        let sign = if signs_after { signs[col] } else { signs[src] };
                        row[src] * hadamard * sign
                    })
                    .sum()
            })
            .collect()
    }

    #[test]
    fn folded_weights_and_rotated_inputs_reproduce_the_primal_product() -> Result<()> {
        let weight: Vec<f32> = (0..32).map(|i| (idx_f32(i) * 0.7).sin()).collect();
        let input: Vec<f32> = (0..32).map(|i| (idx_f32(i) * 1.3).cos()).collect();
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        for (sign_mode, signs_after) in [
            (PRISM_SIGN_MODE_EXPLICIT, false),
            (PRISM_SIGN_MODE_EXPLICIT_POST, true),
        ] {
            let meta = sign_mode_metadata(sign_mode, &[])?;
            let signs = meta
                .signs_for_width(weight.len())?
                .ok_or_else(|| Error::Config("no signs".to_owned()))?;
            let folded = fold_by_definition(&weight, meta.block_size, signs, signs_after);

            let mut rotated = input.clone();
            meta.rotate_input_row_inplace(&mut rotated)?;
            let error = (dot(&folded, &rotated) - dot(&weight, &input)).abs();
            assert!(error < 1e-5, "{sign_mode}: product is off by {error}");

            let mut unfolded = folded;
            meta.unrotate_inverse_row_inplace(&mut unfolded)?;
            for (got, want) in unfolded.iter().zip(&weight) {
                assert!((got - want).abs() < 1e-5, "{sign_mode}: {got} vs {want}");
            }
        }
        Ok(())
    }

    #[test]
    fn explicit_post_rejects_inverse_lookup_tables() {
        let err = sign_mode_metadata(PRISM_SIGN_MODE_EXPLICIT_POST, &["token_embd.weight"])
            .expect_err("the mode does not define inverse lookups");
        assert!(err.to_string().contains("inverse_weight_names"), "{err}");
    }

    #[test]
    fn parse_prism_hadamard_v2_kv_and_companion_sign_tensor_fallback() -> Result<()> {
        let signs_512: Vec<i32> = (0..512).map(|i| if i % 2 == 0 { 1 } else { -1 }).collect();
        let signs_1024: Vec<i32> = (0..1024).map(|i| if i % 3 == 0 { -1 } else { 1 }).collect();
        let mut concat = signs_512;
        concat.extend_from_slice(&signs_1024);

        let kv = [
            (META_PRISM_HADAMARD_VERSION, GgufMetadataValue::U32(2)),
            (
                META_PRISM_HADAMARD_TIED_OUTPUT,
                GgufMetadataValue::Bool(true),
            ),
            (META_PRISM_HADAMARD_BLOCK_SIZE, GgufMetadataValue::U32(512)),
            (
                META_PRISM_HADAMARD_TRANSFORM,
                GgufMetadataValue::String(PRISM_TRANSFORM_NORMALIZED_SYLVESTER.to_owned()),
            ),
            (
                META_PRISM_HADAMARD_AXIS,
                GgufMetadataValue::String(PRISM_AXIS_INPUT_LAST_DIM.to_owned()),
            ),
            (
                META_PRISM_HADAMARD_SIGN_MODE,
                GgufMetadataValue::String(PRISM_SIGN_MODE_EXPLICIT.to_owned()),
            ),
            (
                META_PRISM_HADAMARD_WEIGHT_NAMES,
                GgufMetadataValue::StringArray(vec!["blk.0.attn_q.weight".to_owned()]),
            ),
            (
                META_PRISM_HADAMARD_INVERSE_WEIGHT_NAMES,
                GgufMetadataValue::StringArray(vec!["token_embd.weight".to_owned()]),
            ),
            (
                META_PRISM_HADAMARD_SIGN_WIDTHS,
                GgufMetadataValue::I32Array(vec![512, 1024]),
            ),
            (
                META_PRISM_HADAMARD_SIGN_VALUES,
                GgufMetadataValue::I32Array(concat),
            ),
        ];
        let raw = build_gguf_v3_bytes(&kv, &[], GGUF_DEFAULT_ALIGNMENT)?;
        let store = GgufMappedStore::from_vec(raw)?;
        let parsed =
            PrismHadamardMetadata::from_gguf_store(&store)?.expect("prism metadata present");
        assert_eq!(parsed.version, 2);
        assert!(parsed.tied_output);
        assert_eq!(parsed.block_size, 512);
        assert!(parsed.requires_input_rotation("blk.0.attn_q.weight"));
        assert!(parsed.requires_inverse_output_rotation("token_embd.weight"));
        assert_eq!(parsed.signs_for_width(512)?.map(<[f32]>::len), Some(512));
        assert_eq!(parsed.signs_for_width(1024)?.map(<[f32]>::len), Some(1024));

        // Companion sign tensor fallback (version 1, sign_values omitted, signs stored in tensor).
        let sign_tensor_bytes: Vec<u8> = signs_1024
            .iter()
            .flat_map(|&v| (if v < 0 { -1.0_f32 } else { 1.0_f32 }).to_le_bytes())
            .collect();
        let kv_v1 = [
            (META_PRISM_HADAMARD_VERSION, GgufMetadataValue::U32(1)),
            (META_PRISM_HADAMARD_BLOCK_SIZE, GgufMetadataValue::U32(1024)),
            (
                META_PRISM_HADAMARD_TRANSFORM,
                GgufMetadataValue::String(PRISM_TRANSFORM_NORMALIZED_SYLVESTER.to_owned()),
            ),
            (
                META_PRISM_HADAMARD_AXIS,
                GgufMetadataValue::String(PRISM_AXIS_INPUT_LAST_DIM.to_owned()),
            ),
            (
                META_PRISM_HADAMARD_SIGN_MODE,
                GgufMetadataValue::String(PRISM_SIGN_MODE_EXPLICIT.to_owned()),
            ),
            (
                META_PRISM_HADAMARD_WEIGHT_NAMES,
                GgufMetadataValue::StringArray(vec!["blk.0.ffn_down.weight".to_owned()]),
            ),
            (
                META_PRISM_HADAMARD_SIGN_WIDTHS,
                GgufMetadataValue::U32Array(vec![1024]),
            ),
        ];
        let raw_v1 = build_gguf_v3_bytes(
            &kv_v1,
            &[(
                "prism.hadamard.signs.1024",
                &[1024u64],
                GgufTensorType::F32,
                &sign_tensor_bytes,
            )],
            GGUF_DEFAULT_ALIGNMENT,
        )?;
        let store_v1 = GgufMappedStore::from_vec(raw_v1)?;
        let parsed_v1 =
            PrismHadamardMetadata::from_gguf_store(&store_v1)?.expect("v1 prism metadata");
        assert_eq!(parsed_v1.version, 1);
        assert!(!parsed_v1.tied_output);
        assert_eq!(
            parsed_v1.signs_for_width(1024)?.map(<[f32]>::len),
            Some(1024)
        );
        Ok(())
    }
}
