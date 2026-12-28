//! Quantization compatibility validation, MLX affine parameter checks, `PQ2_0` custom ternary
//! GGUF rejection, and nominal bit-width inference (`L198`, `L201`, `L202`).
#![forbid(unsafe_code)]

use super::{
    super::{
        GGUF_QUANT_TAG_PREFIX, HubModelConfigWire, HubQuantizationConfigWire, HubSiblingWire,
        QuantOverrideEntry,
    },
    arch::{contains_bounded_token, contains_left_bounded_prefix},
    has_base_gguf_sibling, has_base_safetensors_sibling, is_base_gguf_sibling,
    sibling_basename_lower,
};

const PREFIX_UNSLOTH_DYNAMIC_DASH: &str = "UD-";
const PREFIX_UNSLOTH_DYNAMIC_UNDER: &str = "UD_";
const PREFIX_GSQ_RCO_DASH: &str = "GSQ-RCO-";
const PREFIX_GSQ_RCO_UNDER: &str = "GSQ_RCO_";
const PREFIX_GSQ_DASH: &str = "GSQ-";
const PREFIX_GSQ_UNDER: &str = "GSQ_";

const QUANT_MODE_AFFINE: &str = "affine";
const QUANT_MODE_NVFP4: &str = "nvfp4";
const QUANT_METHOD_MLX: &str = "mlx";
const QUANT_METHOD_MODELOPT: &str = "modelopt";
const MLX_AFFINE_SUPPORTED_GROUP_SIZES: &[u32] = &[32, 64, 128];
const MLX_AFFINE_PACK_BITS: u32 = 32;
const MLX_EXACT_TAGS: &[&str] = &["mlx", "mlx-lm", "mlx-vlm", "mlx_lm", "mlx_vlm"];

const FP4_QUANT_TAGS: &[&str] = &["nvfp4", "mxfp4", "fp4"];
const FP8_QUANT_TAGS: &[&str] = &["mxfp8", "fp8_e4m3", "f8_e4m3", "fp8_e5m2", "f8_e5m2"];

const TOKEN_MXFP4: &str = "mxfp4";
const PREFIX_MXFP4_UNDER: &str = "mxfp4_";
const PREFIX_MXFP4_DASH: &str = "mxfp4-";

const TOKEN_OQ4E: &str = "oq4e";
const PREFIX_OQ4E_UNDER: &str = "oq4e_";
const PREFIX_OQ4E_DASH: &str = "oq4e-";

const UNSUPPORTED_EXLLAMA_TOKENS: &[&str] = &["exl2", "exl3", "exllamav2", "exllamav3", "aqlm"];
const UNSUPPORTED_EXLLAMA_PREFIXES: &[&str] =
    &["exl2-", "exl2_", "exl3-", "exl3_", "aqlm-", "aqlm_"];

const REASON_EXLLAMA_QUANT_UNSUPPORTED: &str = "ExLlamaV2/ExLlamaV3/AQLM (EXL2/EXL3/AQLM) quantization is not supported; use GGUF, MLX affine, or supported SafeTensors weights";
const OQ_NAME_PREFIX: &str = "oq";
const OQ_TRELLIS_SUFFIX: char = 'h';
const TAG_OQH_TRELLIS: &str = "oqh-trellis";
const REASON_OQH_UNSUPPORTED: &str = "SafeTensors oQh (trellis-coded) quantization is not supported; use MLX affine, GGUF, or unquantized weights";
const REASON_INKLING2_OQ4E_UNSUPPORTED: &str = "SafeTensors oq4e quantization is not supported for 'inkling2_loop'; use GGUF, modelopt (NVFP4/MXFP8), or unquantized BF16/F16/F32";
const REASON_INKLING2_MLX_UNSUPPORTED: &str = "SafeTensors MLX affine quantization is not supported for 'inkling2_loop'; use GGUF, modelopt (NVFP4/MXFP8), or unquantized BF16/F16/F32";

const QUANT_BITS_1: u8 = 1;
const QUANT_BITS_2: u8 = 2;
const QUANT_BITS_3: u8 = 3;
const QUANT_BITS_4: u8 = 4;
const QUANT_BITS_5: u8 = 5;
const QUANT_BITS_6: u8 = 6;
const QUANT_BITS_8: u8 = 8;

const QUANT_EXACT_BIT_RULES: &[(u8, &[&str])] = &[
    (QUANT_BITS_1, &["1BIT", "1-BIT", "INT1"]),
    (QUANT_BITS_2, &["2BIT", "2-BIT", "INT2"]),
    (QUANT_BITS_3, &["3BIT", "3-BIT", "INT3", "Q3K"]),
    (
        QUANT_BITS_4,
        &["4BIT", "4-BIT", "INT4", "FP4", "NVFP4", "MXFP4", "Q4K"],
    ),
    (QUANT_BITS_5, &["5BIT", "5-BIT", "INT5"]),
    (QUANT_BITS_6, &["6BIT", "6-BIT", "INT6"]),
    (
        QUANT_BITS_8,
        &[
            "8BIT", "8-BIT", "INT8", "FP8", "MXFP8", "FP8_E4M3", "F8_E4M3", "FP8_E5M2", "F8_E5M2",
        ],
    ),
];
const QUANT_UNQUANTIZED_HINTS: &[&str] = &["BF16", "FP16", "F16", "F32", "FP32"];
const QUANT_PREFIX_BIT_RULES: &[(u8, &[&str])] = &[
    (QUANT_BITS_1, &["Q1_", "IQ1", "TQ1", "PTQ1", "GSQ1"]),
    (QUANT_BITS_2, &["Q2_", "IQ2", "TQ2", "PQ2", "GSQ2"]),
    (QUANT_BITS_3, &["Q3_", "IQ3", "GSQ3"]),
    (QUANT_BITS_4, &["Q4_", "IQ4", "NVFP4", "MXFP4", "GSQ4"]),
    (QUANT_BITS_5, &["Q5_", "IQ5", "GSQ5"]),
    (QUANT_BITS_6, &["Q6_", "IQ6", "GSQ6"]),
    (QUANT_BITS_8, &["Q8_", "MXFP8", "FP8_", "F8_", "GSQ8"]),
];

pub(super) struct QuantValidationContext<'a> {
    pub(super) lower_repo: &'a str,
    pub(super) lower_tags: &'a [String],
    pub(super) siblings: &'a [HubSiblingWire],
    pub(super) config: Option<&'a HubModelConfigWire>,
    pub(super) quantization_hint: Option<&'a str>,
    pub(super) is_gguf_only: bool,
    pub(super) has_supported_gguf_alt: bool,
    pub(super) is_strata_pack: bool,
    pub(super) is_inkling2: bool,
    pub(super) is_inkling2_family: bool,
}

pub(crate) fn is_valid_mlx_affine_params(bits: u8, group_size: u32) -> bool {
    bits > 0
        && MLX_AFFINE_SUPPORTED_GROUP_SIZES.contains(&group_size)
        && group_size
            .saturating_mul(u32::from(bits))
            .is_multiple_of(MLX_AFFINE_PACK_BITS)
}

pub(super) fn has_nvfp4_tag(lower_tags: &[String]) -> bool {
    lower_tags.iter().any(|t| t == QUANT_MODE_NVFP4)
}

fn is_nvfp4_str(raw: Option<&str>) -> bool {
    raw.map(str::trim)
        .is_some_and(|s| s.eq_ignore_ascii_case(QUANT_MODE_NVFP4))
}

fn is_mxfp4_token(lower: &str) -> bool {
    contains_bounded_token(lower, TOKEN_MXFP4)
        || contains_left_bounded_prefix(lower, PREFIX_MXFP4_UNDER)
        || contains_left_bounded_prefix(lower, PREFIX_MXFP4_DASH)
}

/// Returns `true` when `quantization_hint` names OCP `MXFP4` (`"MXFP4"`, `"MXFP4_MOE"`, `"UD-MXFP4"`).
#[must_use]
pub(crate) fn is_mxfp4_hint(quantization_hint: Option<&str>) -> bool {
    let Some(hint) = quantization_hint.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let lower = hint.to_ascii_lowercase();
    is_mxfp4_token(&lower)
}

/// Returns `true` when `q` explicitly declares OCP `MXFP4` quantization in `config.json`.
#[must_use]
pub(crate) fn is_mxfp4_quant_wire(q: &HubQuantizationConfigWire) -> bool {
    is_mxfp4_hint(q.quant_method.as_deref())
        || is_mxfp4_hint(q.quant_algo.as_deref())
        || is_mxfp4_hint(q.mode.as_deref())
}

fn is_oq4e_token(lower: &str) -> bool {
    contains_bounded_token(lower, TOKEN_OQ4E)
        || contains_left_bounded_prefix(lower, PREFIX_OQ4E_UNDER)
        || contains_left_bounded_prefix(lower, PREFIX_OQ4E_DASH)
}

fn is_oq4e_str(raw: Option<&str>) -> bool {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .is_some_and(|s| is_oq4e_token(&s.to_ascii_lowercase()))
}

fn is_modelopt_quant(q: &HubQuantizationConfigWire) -> bool {
    q.quant_method
        .as_deref()
        .map(str::trim)
        .is_some_and(|m| m.eq_ignore_ascii_case(QUANT_METHOD_MODELOPT))
}

fn is_mlx_affine_quant(q: &HubQuantizationConfigWire) -> bool {
    if let Some(mode) = q.mode.as_deref().map(str::trim) {
        return mode.eq_ignore_ascii_case(QUANT_MODE_AFFINE);
    }
    if q.group_size.is_none() {
        return false;
    }
    match q.quant_method.as_deref().map(str::trim) {
        None => true,
        Some(method) => {
            method.eq_ignore_ascii_case(QUANT_METHOD_MLX)
                || method.eq_ignore_ascii_case(QUANT_MODE_AFFINE)
        }
    }
}

fn validate_quant_wire(q: &HubQuantizationConfigWire, allow_nvfp4: bool) -> Option<String> {
    if !allow_nvfp4
        && (is_nvfp4_str(q.mode.as_deref())
            || is_nvfp4_str(q.quant_method.as_deref())
            || is_nvfp4_str(q.quant_algo.as_deref()))
    {
        return Some("SafeTensors NVFP4 quantization format is not yet supported".to_owned());
    }
    let top_affine = is_mlx_affine_quant(q);
    if top_affine && let Some(gs) = q.group_size {
        if !MLX_AFFINE_SUPPORTED_GROUP_SIZES.contains(&gs) {
            return Some(format!(
                "Unsupported MLX affine group_size={gs} (expected one of 32, 64, 128)"
            ));
        }
        if let Some(bits) = q.bits
            && !is_valid_mlx_affine_params(bits, gs)
        {
            return Some(format!(
                "Unsupported MLX affine packing group_size={gs} bits={bits} ((group_size * bits) % 32 != 0)"
            ));
        }
    }
    for (layer_key, entry) in &q.overrides {
        let QuantOverrideEntry::Layer(layer) = entry else {
            continue;
        };
        if layer.bits.is_none() && layer.group_size.is_none() && layer.mode.is_none() {
            continue;
        }
        if !allow_nvfp4 && is_nvfp4_str(layer.mode.as_deref()) {
            return Some(format!(
                "SafeTensors NVFP4 layer override '{layer_key}' is not yet supported"
            ));
        }
        let layer_affine = match layer.mode.as_deref().map(str::trim) {
            Some(m) => m.eq_ignore_ascii_case(QUANT_MODE_AFFINE),
            None => top_affine || layer.group_size.is_some(),
        };
        if layer_affine && let Some(gs) = layer.group_size.or(q.group_size) {
            if !MLX_AFFINE_SUPPORTED_GROUP_SIZES.contains(&gs) {
                return Some(format!(
                    "Unsupported MLX affine override '{layer_key}' group_size={gs} (expected 32, 64, or 128)"
                ));
            }
            if let Some(bits) = layer.bits.or(q.bits)
                && !is_valid_mlx_affine_params(bits, gs)
            {
                return Some(format!(
                    "Unsupported MLX affine override '{layer_key}' group_size={gs} bits={bits} ((group_size * bits) % 32 != 0)"
                ));
            }
        }
    }
    None
}

fn is_exllama_token(lower: &str) -> bool {
    UNSUPPORTED_EXLLAMA_TOKENS
        .iter()
        .any(|tok| contains_bounded_token(lower, tok))
        || UNSUPPORTED_EXLLAMA_PREFIXES
            .iter()
            .any(|prefix| contains_left_bounded_prefix(lower, prefix))
}

fn is_exllama_str(raw: Option<&str>) -> bool {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .is_some_and(|s| is_exllama_token(&s.to_ascii_lowercase()))
}

/// Returns `true` for the oMLX `oQ<bits>h` name part, as in `Model-oQ6h-mtp`.
fn has_oqh_name_token(lower_name: &str) -> bool {
    lower_name
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter_map(|token| token.strip_prefix(OQ_NAME_PREFIX))
        .filter_map(|rest| rest.strip_suffix(OQ_TRELLIS_SUFFIX))
        .any(|bits| !bits.is_empty() && bits.bytes().all(|b| b.is_ascii_digit()))
}

/// Rejects oMLX `oQh` checkpoints, whose `config.json` lists trellis-coded tensors under
/// `omlx_oqh`. Listings leave that key out, so the tag and name the exporter writes count too.
/// The sibling `oQe` format is plain MLX affine with per-layer bit widths.
fn detect_unsupported_oqh_quant_reason(ctx: &QuantValidationContext<'_>) -> Option<String> {
    let is_oqh = ctx.lower_tags.iter().any(|tag| tag == TAG_OQH_TRELLIS)
        || ctx.config.is_some_and(|cfg| cfg.omlx_oqh.is_some())
        || has_oqh_name_token(ctx.lower_repo);
    is_oqh.then(|| REASON_OQH_UNSUPPORTED.to_owned())
}

fn detect_unsupported_exllama_quant_reason(ctx: &QuantValidationContext<'_>) -> Option<String> {
    if ctx.is_gguf_only || ctx.is_strata_pack {
        return None;
    }
    let has_exllama_wire = ctx.config.is_some_and(|cfg| {
        [cfg.quantization.as_ref(), cfg.quantization_config.as_ref()]
            .into_iter()
            .flatten()
            .any(|q| {
                is_exllama_str(q.mode.as_deref())
                    || is_exllama_str(q.quant_method.as_deref())
                    || is_exllama_str(q.quant_algo.as_deref())
            })
    });
    let has_exllama_marker = is_exllama_token(ctx.lower_repo)
        || ctx.lower_tags.iter().any(|t| is_exllama_token(t))
        || is_exllama_str(ctx.quantization_hint)
        || has_exllama_wire;
    has_exllama_marker.then(|| REASON_EXLLAMA_QUANT_UNSUPPORTED.to_owned())
}

fn quant_wire_is_oq4e(q: &HubQuantizationConfigWire) -> bool {
    if is_oq4e_str(q.mode.as_deref())
        || is_oq4e_str(q.quant_method.as_deref())
        || is_oq4e_str(q.quant_algo.as_deref())
    {
        return true;
    }
    q.overrides.values().any(|entry| match entry {
        QuantOverrideEntry::Layer(layer) => is_oq4e_str(layer.mode.as_deref()),
        QuantOverrideEntry::Other(_) => false,
    })
}

fn quant_wire_is_mlx_affine_for_inkling2(q: &HubQuantizationConfigWire) -> bool {
    if is_mlx_affine_quant(q) {
        return true;
    }
    if q.quant_method
        .as_deref()
        .map(str::trim)
        .is_some_and(|m| m.eq_ignore_ascii_case(QUANT_METHOD_MLX))
    {
        return true;
    }
    if q.bits.is_some() && !is_modelopt_quant(q) {
        return true;
    }
    q.overrides.values().any(|entry| match entry {
        QuantOverrideEntry::Layer(layer) => layer
            .mode
            .as_deref()
            .map(str::trim)
            .is_some_and(|m| m.eq_ignore_ascii_case(QUANT_MODE_AFFINE)),
        QuantOverrideEntry::Other(_) => false,
    })
}

fn detect_unsupported_inkling2_safetensors_quant_reason(
    ctx: &QuantValidationContext<'_>,
) -> Option<String> {
    if !ctx.is_inkling2_family || ctx.is_gguf_only || ctx.is_strata_pack {
        return None;
    }
    let has_oq4e_wire = ctx.config.is_some_and(|cfg| {
        [cfg.quantization.as_ref(), cfg.quantization_config.as_ref()]
            .into_iter()
            .flatten()
            .any(quant_wire_is_oq4e)
    });
    let has_oq4e = is_oq4e_token(ctx.lower_repo)
        || ctx.lower_tags.iter().any(|t| is_oq4e_token(t))
        || ctx
            .quantization_hint
            .is_some_and(|h| is_oq4e_token(&h.to_ascii_lowercase()))
        || ctx
            .siblings
            .iter()
            .any(|s| is_oq4e_token(&sibling_basename_lower(&s.rfilename)))
        || has_oq4e_wire;
    if has_oq4e {
        return Some(REASON_INKLING2_OQ4E_UNSUPPORTED.to_owned());
    }

    let has_mlx_wire = ctx.config.is_some_and(|cfg| {
        [cfg.quantization.as_ref(), cfg.quantization_config.as_ref()]
            .into_iter()
            .flatten()
            .any(quant_wire_is_mlx_affine_for_inkling2)
    });
    let has_mlx_tag = ctx
        .lower_tags
        .iter()
        .any(|t| MLX_EXACT_TAGS.contains(&t.as_str()));
    let has_mlx_repo = contains_bounded_token(ctx.lower_repo, QUANT_METHOD_MLX);
    if has_mlx_wire || has_mlx_tag || has_mlx_repo {
        return Some(REASON_INKLING2_MLX_UNSUPPORTED.to_owned());
    }
    None
}

pub(super) fn detect_unsupported_quantization_reason(
    ctx: &QuantValidationContext<'_>,
) -> Option<String> {
    if let Some(reason) = detect_unsupported_exllama_quant_reason(ctx) {
        return Some(reason);
    }
    if let Some(reason) = detect_unsupported_oqh_quant_reason(ctx) {
        return Some(reason);
    }
    if let Some(reason) = detect_unsupported_inkling2_safetensors_quant_reason(ctx) {
        return Some(reason);
    }
    let allow_nvfp4 =
        ctx.is_gguf_only || ctx.has_supported_gguf_alt || ctx.is_strata_pack || ctx.is_inkling2;
    if !allow_nvfp4
        && (has_nvfp4_tag(ctx.lower_tags)
            || contains_bounded_token(ctx.lower_repo, QUANT_MODE_NVFP4))
    {
        return Some("SafeTensors NVFP4 quantization format is not yet supported".to_owned());
    }
    let cfg = ctx.config?;
    for quant in [cfg.quantization.as_ref(), cfg.quantization_config.as_ref()]
        .into_iter()
        .flatten()
    {
        if let Some(reason) = validate_quant_wire(quant, allow_nvfp4) {
            return Some(reason);
        }
    }
    None
}

fn strip_quant_prefix(upper: &str) -> &str {
    let without_ud = upper
        .strip_prefix(PREFIX_UNSLOTH_DYNAMIC_DASH)
        .or_else(|| upper.strip_prefix(PREFIX_UNSLOTH_DYNAMIC_UNDER))
        .unwrap_or(upper);
    without_ud
        .strip_prefix(PREFIX_GSQ_RCO_DASH)
        .or_else(|| without_ud.strip_prefix(PREFIX_GSQ_RCO_UNDER))
        .or_else(|| without_ud.strip_prefix(PREFIX_GSQ_DASH))
        .or_else(|| without_ud.strip_prefix(PREFIX_GSQ_UNDER))
        .unwrap_or(without_ud)
}

/// Maps a quantization hint (`"2bit"`, `"3bit"`, `"4bit"`, `"5bit"`, `"6bit"`, `"8bit"`,
/// `"NVFP4"`, `"MXFP4"`, `"MXFP8"`, `"FP8_E4M3"`, `"Q4_K_M"`, `"UD-Q4_K_XL"`, `"GSQ-RCO-IQ2_S"`,
/// `"Q1_0"`, `"TQ1_0"`, `"TQ2_0"`, etc.) to its nominal bit width, or `None` for unquantized
/// FP16/BF16/F32 or unsupported/unsized hints.
#[must_use]
pub(crate) fn quant_bits_from_hint(quantization_hint: Option<&str>) -> Option<u8> {
    let hint = quantization_hint?.trim();
    if hint.is_empty() {
        return None;
    }
    let upper = hint.to_ascii_uppercase();
    let stripped = strip_quant_prefix(&upper);
    if QUANT_UNQUANTIZED_HINTS.contains(&stripped) {
        return None;
    }
    for &(bits, exact_tokens) in QUANT_EXACT_BIT_RULES {
        if exact_tokens.contains(&stripped) {
            return Some(bits);
        }
    }
    for &(bits, prefixes) in QUANT_PREFIX_BIT_RULES {
        if prefixes.iter().any(|prefix| stripped.starts_with(prefix)) {
            return Some(bits);
        }
    }
    None
}

/// Returns `true` when `quantization_hint` explicitly names an unquantized floating-point format
/// (`BF16`, `FP16`, `F16`, `F32`, `FP32`).
#[must_use]
pub(crate) fn is_unquantized_hint(quantization_hint: Option<&str>) -> bool {
    let Some(hint) = quantization_hint.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let upper = hint.to_ascii_uppercase();
    let stripped = strip_quant_prefix(&upper);
    QUANT_UNQUANTIZED_HINTS.contains(&stripped)
}

pub(super) fn resolve_effective_quant_bits(
    quantization_hint: Option<&str>,
    lower_tags: &[String],
    siblings: &[HubSiblingWire],
    config: Option<&HubModelConfigWire>,
) -> Option<u8> {
    let hint_bits = quant_bits_from_hint(quantization_hint).or_else(|| {
        config
            .and_then(HubModelConfigWire::active_quantization)
            .and_then(HubQuantizationConfigWire::effective_bits)
    });
    let is_gguf_repo = !has_base_safetensors_sibling(siblings) && has_base_gguf_sibling(siblings);
    if is_gguf_repo {
        if hint_bits.is_none() {
            let has_mxfp4_gguf = siblings.iter().any(|s| {
                is_base_gguf_sibling(s) && is_mxfp4_token(&sibling_basename_lower(&s.rfilename))
            }) || lower_tags.iter().any(|tag| {
                tag.strip_prefix(GGUF_QUANT_TAG_PREFIX)
                    .is_some_and(is_mxfp4_token)
            });
            if has_mxfp4_gguf {
                return Some(QUANT_BITS_4);
            }
        }
        return hint_bits;
    }
    let has_fp4_tag = lower_tags
        .iter()
        .any(|tag| FP4_QUANT_TAGS.contains(&tag.as_str()));
    if has_fp4_tag && matches!(hint_bits, None | Some(QUANT_BITS_8)) {
        return Some(QUANT_BITS_4);
    }
    if hint_bits.is_none()
        && lower_tags
            .iter()
            .any(|tag| FP8_QUANT_TAGS.contains(&tag.as_str()))
    {
        return Some(QUANT_BITS_8);
    }
    hint_bits
}
