//! Pre-adapter structural unsupported-feature checks (`L198`).

use flm_common::ArchId;
use serde::{Deserialize, Deserializer};

/// Architecture ID attached to structural pre-adapter unsupported-feature rejections (`L198`).
pub(super) const ARCH_ID_UNSUPPORTED: ArchId = ArchId("unsupported");

const FIELD_LOOP_SETTINGS: &str = "loop_settings";
const FIELD_LOOP_CONFIG: &str = "loop_config";
const FIELD_MHC: &str = "mhc";
const FIELD_HC_MULT: &str = "hc_mult";
const FIELD_HC_COUNT: &str = "hc_count";
const FIELD_HIDDEN_ACT: &str = "hidden_act";
const FIELD_HIDDEN_ACTIVATION: &str = "hidden_activation";
const FIELD_D_REL: &str = "d_rel";
const FIELD_NORM_TYPE: &str = "norm_type";
const FIELD_SOFTMAX_TYPE: &str = "softmax_type";
const FIELD_SWA_HEAD_DIM: &str = "swa_head_dim";
const FIELD_SWA_V_HEAD_DIM: &str = "swa_v_head_dim";
const FIELD_USE_SANDWICH_NORM: &str = "use_sandwich_norm";
const FIELD_CONV_L_CACHE: &str = "conv_L_cache";
const UNSUPPORTED_ACT_SITU: &str = "situ";
const UNSUPPORTED_NORM_GATED: &str = "gatednorm";
const UNSUPPORTED_SOFTMAX_LEARNABLE: &str = "learnable";
const LITERAL_TRUE: &str = "true";
const MAX_SUPPORTED_SHORT_CONV_WIDTH: u64 = 4;
const MAX_SUPPORTED_LFM3_SHORT_CONV_WIDTH: u64 = 7;

#[derive(Deserialize)]
#[serde(untagged)]
enum LenientOpt<T> {
    Expected(T),
    Other(serde::de::IgnoredAny),
}

fn de_opt<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    match Option::<LenientOpt<T>>::deserialize(deserializer)? {
        Some(LenientOpt::Expected(val)) => Ok(Some(val)),
        Some(LenientOpt::Other(_)) | None => Ok(None),
    }
}

fn de_str_elems<'de, D>(deserializer: D) -> Result<Option<Vec<String>>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = match Option::<LenientOpt<Vec<LenientOpt<String>>>>::deserialize(deserializer)? {
        Some(LenientOpt::Expected(items)) => items,
        Some(LenientOpt::Other(_)) | None => return Ok(None),
    };
    let mut strings = Vec::with_capacity(raw.len());
    for item in raw {
        if let LenientOpt::Expected(s) = item {
            strings.push(s);
        }
    }
    Ok(Some(strings))
}

#[derive(Default, Deserialize)]
struct MhcObjProbe {
    #[serde(default, deserialize_with = "de_opt")]
    enabled: Option<bool>,
    #[serde(default, deserialize_with = "de_opt")]
    streams: Option<u64>,
    #[serde(default, deserialize_with = "de_opt")]
    num_streams: Option<u64>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum MhcFieldProbe {
    Flag(bool),
    Config(MhcObjProbe),
    Other(serde::de::IgnoredAny),
}

impl MhcFieldProbe {
    fn active_desc(&self) -> Option<String> {
        const MIN_ACTIVE_STREAMS: u64 = 2;
        match self {
            Self::Flag(true) => Some(LITERAL_TRUE.to_owned()),
            Self::Config(cfg) => {
                if cfg.enabled == Some(false) {
                    return None;
                }
                if let Some(s) = cfg.streams.or(cfg.num_streams)
                    && s >= MIN_ACTIVE_STREAMS
                {
                    return Some(format!("streams={s}"));
                }
                (cfg.enabled == Some(true)).then(|| LITERAL_TRUE.to_owned())
            }
            Self::Flag(false) | Self::Other(_) => None,
        }
    }
}

#[derive(Default, Deserialize)]
struct UnsupportedProbeSection {
    #[serde(default, deserialize_with = "de_opt")]
    model_type: Option<String>,
    #[serde(default, deserialize_with = "de_str_elems")]
    architectures: Option<Vec<String>>,
    #[serde(default)]
    loop_settings: Option<serde_json::Value>,
    #[serde(default)]
    loop_config: Option<serde_json::Value>,
    #[serde(default)]
    mhc: Option<MhcFieldProbe>,
    #[serde(default, deserialize_with = "de_opt")]
    hc_mult: Option<u64>,
    #[serde(default, deserialize_with = "de_opt")]
    hc_count: Option<u64>,
    #[serde(default, deserialize_with = "de_opt")]
    hidden_act: Option<String>,
    #[serde(default, deserialize_with = "de_opt")]
    hidden_activation: Option<String>,
    #[serde(default, deserialize_with = "de_opt")]
    d_rel: Option<u64>,
    #[serde(default, deserialize_with = "de_opt")]
    norm_type: Option<String>,
    #[serde(default, deserialize_with = "de_opt")]
    softmax_type: Option<String>,
    #[serde(default, deserialize_with = "de_opt")]
    swa_head_dim: Option<u64>,
    #[serde(default, deserialize_with = "de_opt")]
    swa_v_head_dim: Option<u64>,
    #[serde(default, deserialize_with = "de_opt")]
    #[serde(rename = "conv_L_cache")]
    conv_l_cache: Option<u64>,
    #[serde(default, deserialize_with = "de_opt")]
    use_sandwich_norm: Option<bool>,
}

#[derive(Default, Deserialize)]
struct UnsupportedProbeRoot {
    #[serde(flatten)]
    top: UnsupportedProbeSection,
    #[serde(default, deserialize_with = "de_opt")]
    text_config: Option<UnsupportedProbeSection>,
}

impl UnsupportedProbeRoot {
    fn parse(config_json: &serde_json::Value) -> Option<Self> {
        match Self::deserialize(config_json) {
            Ok(parsed) => Some(parsed),
            Err(err) => {
                tracing::debug!(error = %err, "config JSON is not an object for unsupported-feature probe");
                None
            }
        }
    }

    const fn sections(&self) -> [Option<&UnsupportedProbeSection>; 2] {
        [Some(&self.top), self.text_config.as_ref()]
    }
}

fn is_active_loop_value(val: &serde_json::Value) -> bool {
    match val {
        serde_json::Value::Null => false,
        serde_json::Value::Bool(enabled) => *enabled,
        serde_json::Value::Object(obj) => !obj.is_empty(),
        serde_json::Value::Array(arr) => !arr.is_empty(),
        serde_json::Value::Number(_) | serde_json::Value::String(_) => true,
    }
}

/// Returns `(field, rendered_value)` if `config_json` (or nested `text_config`) declares an active
/// multi-pass recurrent loop (`loop_settings` or `loop_config`).
pub(crate) fn detect_active_loop_feature(
    config_json: &serde_json::Value,
) -> Option<(&'static str, String)> {
    let root = UnsupportedProbeRoot::parse(config_json)?;
    for sec in root.sections().into_iter().flatten() {
        for (field, slot) in [
            (FIELD_LOOP_SETTINGS, sec.loop_settings.as_ref()),
            (FIELD_LOOP_CONFIG, sec.loop_config.as_ref()),
        ] {
            if let Some(val) = slot
                && is_active_loop_value(val)
            {
                return Some((field, val.to_string()));
            }
        }
    }
    None
}

/// Returns `(field, rendered_value)` if `config_json` (or nested `text_config`) enables multi-stream
/// `mHC` (`mhc: true`, `mhc: { streams: >= 2 }`, `hc_mult > 1`, or `hc_count > 1`).
pub(crate) fn detect_active_mhc_feature(
    config_json: &serde_json::Value,
) -> Option<(&'static str, String)> {
    const MIN_ACTIVE_STREAMS: u64 = 2;
    let root = UnsupportedProbeRoot::parse(config_json)?;
    for sec in root.sections().into_iter().flatten() {
        if let Some(desc) = sec.mhc.as_ref().and_then(MhcFieldProbe::active_desc) {
            return Some((FIELD_MHC, desc));
        }
        for (field, val) in [(FIELD_HC_MULT, sec.hc_mult), (FIELD_HC_COUNT, sec.hc_count)] {
            if let Some(count) = val
                && count >= MIN_ACTIVE_STREAMS
            {
                return Some((field, count.to_string()));
            }
        }
    }
    None
}

/// Returns `(field, value)` if `config_json` (or nested `text_config`) requests an unimplemented
/// activation function such as `SiTU` (`hidden_act == "situ"`).
pub(crate) fn detect_unsupported_activation(
    config_json: &serde_json::Value,
) -> Option<(&'static str, String)> {
    let root = UnsupportedProbeRoot::parse(config_json)?;
    for sec in root.sections().into_iter().flatten() {
        for (field, slot) in [
            (FIELD_HIDDEN_ACT, sec.hidden_act.as_deref()),
            (FIELD_HIDDEN_ACTIVATION, sec.hidden_activation.as_deref()),
        ] {
            if let Some(act) = slot
                && act.eq_ignore_ascii_case(UNSUPPORTED_ACT_SITU)
            {
                return Some((field, act.to_owned()));
            }
        }
    }
    None
}

fn is_gigachat4_section(sec: &UnsupportedProbeSection) -> bool {
    let model_match =
        sec.model_type.as_deref() == Some(crate::arch::gigachat4::MODEL_TYPE_GIGACHAT4);
    let arch_match = sec.architectures.as_deref().is_some_and(|arr| {
        arr.iter()
            .any(|tag| tag == crate::arch::gigachat4::ARCH_TAG_GIGACHAT4)
    });
    model_match || arch_match
}

fn is_lfm3_section(sec: &UnsupportedProbeSection) -> bool {
    let model_match = sec.model_type.as_deref().is_some_and(|mt| {
        crate::arch::lfm3::LFM3_MODEL_TYPES
            .iter()
            .any(|expected| mt.eq_ignore_ascii_case(expected))
    });
    let arch_match = sec.architectures.as_deref().is_some_and(|arr| {
        arr.iter().any(|tag| {
            crate::arch::lfm3::LFM3_ARCH_TAGS
                .iter()
                .any(|expected| tag.eq_ignore_ascii_case(expected))
        })
    });
    model_match || arch_match
}

fn check_section_unsupported_feature(
    sec: &UnsupportedProbeSection,
    allow_gated_norm: bool,
    allow_lfm3: bool,
) -> Option<(&'static str, String)> {
    if let Some(d_rel) = sec.d_rel
        && d_rel > 0
    {
        return Some((FIELD_D_REL, d_rel.to_string()));
    }
    if let Some(norm) = sec.norm_type.as_deref()
        && norm.eq_ignore_ascii_case(UNSUPPORTED_NORM_GATED)
        && !(allow_gated_norm && norm == crate::arch::gigachat4::EXPECTED_NORM_TYPE)
    {
        return Some((FIELD_NORM_TYPE, norm.to_owned()));
    }
    if let Some(sm) = sec.softmax_type.as_deref()
        && sm.eq_ignore_ascii_case(UNSUPPORTED_SOFTMAX_LEARNABLE)
    {
        return Some((FIELD_SOFTMAX_TYPE, sm.to_owned()));
    }
    if let (Some(hd), Some(vd)) = (sec.swa_head_dim, sec.swa_v_head_dim)
        && hd != vd
    {
        return Some((
            FIELD_SWA_HEAD_DIM,
            format!("{hd} != {FIELD_SWA_V_HEAD_DIM} {vd}"),
        ));
    }
    let max_conv_width = if allow_lfm3 {
        MAX_SUPPORTED_LFM3_SHORT_CONV_WIDTH
    } else {
        MAX_SUPPORTED_SHORT_CONV_WIDTH
    };
    if let Some(w) = sec.conv_l_cache
        && w > max_conv_width
    {
        return Some((FIELD_CONV_L_CACHE, w.to_string()));
    }
    if sec.use_sandwich_norm == Some(true) && !allow_lfm3 {
        return Some((FIELD_USE_SANDWICH_NORM, LITERAL_TRUE.to_owned()));
    }
    None
}

pub(super) fn detect_unmatched_unsupported_feature(
    config_json: &serde_json::Value,
) -> Option<(&'static str, String)> {
    if let Some(found) = detect_active_loop_feature(config_json)
        .or_else(|| detect_active_mhc_feature(config_json))
        .or_else(|| detect_unsupported_activation(config_json))
    {
        return Some(found);
    }
    let root = UnsupportedProbeRoot::parse(config_json)?;
    let sections = root.sections();
    let allow_gated_norm = sections.into_iter().flatten().any(is_gigachat4_section);
    let allow_lfm3 = sections.into_iter().flatten().any(is_lfm3_section);
    for sec in sections.into_iter().flatten() {
        if let Some(found) = check_section_unsupported_feature(sec, allow_gated_norm, allow_lfm3) {
            return Some(found);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::detect_unmatched_unsupported_feature;

    #[test]
    fn test_gated_norm_allowed_only_for_gigachat4() {
        let by_model_type = json!({
            "model_type": "gigachat4",
            "norm_type": "GatedNorm"
        });
        assert_eq!(detect_unmatched_unsupported_feature(&by_model_type), None);

        let by_arch = json!({
            "architectures": ["GigaChat4ForCausalLM"],
            "norm_type": "GatedNorm"
        });
        assert_eq!(detect_unmatched_unsupported_feature(&by_arch), None);

        let unknown = json!({
            "architectures": ["OtherModelForCausalLM"],
            "model_type": "other_model",
            "norm_type": "GatedNorm"
        });
        assert_eq!(
            detect_unmatched_unsupported_feature(&unknown),
            Some(("norm_type", "GatedNorm".to_owned()))
        );
    }
}
