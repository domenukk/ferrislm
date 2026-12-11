//! Bailing architecture adapter implementation.

use flm_common::{ArchId, ModelSpec};
use serde::Deserialize;

use crate::arch::{
    ARCH_ID_BAILING, BailingConfig,
    bailing::{
        config::{
            ARCH_TAG_BAILING_MOE_V3_VL, ARCH_TAG_FLM_FOR_CAUSAL_LM, FIELD_DTYPE,
            FIELD_MROPE_SECTION, FIELD_NORM_QUERY_EMBEDS, FIELD_QUANTIZATION,
            FIELD_QUANTIZATION_CONFIG, FIELD_TEXT_CONFIG, FIELD_TIE_WORD_EMBEDDINGS,
            FIELD_TORCH_DTYPE, MODEL_TYPE_BAILING_HYBRID, MODEL_TYPE_BAILING_MOE_V3_VL,
            is_known_bailing_field, is_known_bailing_vl_top_level_field,
        },
        namer::BAILING_NAMER,
    },
    namer::TensorNamer,
    registry::{
        ArchError, Architecture, Confidence, Detection, ERR_EXPECTED_JSON_OBJECT, MATCH_BAILING,
        REASON_MISSING_BAILING, RejectReason,
    },
};

const VL_INHERITED_FIELDS: &[&str] = &[
    flm_common::FIELD_ARCHITECTURES,
    FIELD_QUANTIZATION_CONFIG,
    FIELD_QUANTIZATION,
    FIELD_DTYPE,
    FIELD_TORCH_DTYPE,
    FIELD_TIE_WORD_EMBEDDINGS,
    FIELD_NORM_QUERY_EMBEDS,
    FIELD_MROPE_SECTION,
];

/// Bailing architecture adapter.
#[derive(Debug)]
pub struct BailingArch;

impl BailingArch {
    fn parse_and_validate(
        &self,
        config_json: &serde_json::Value,
    ) -> Result<BailingConfig, ArchError> {
        let top_map = config_json
            .as_object()
            .ok_or_else(|| ArchError::ParseError {
                arch: self.id(),
                err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
            })?;

        let mut config = if let Some(raw_text_cfg) = top_map.get(FIELD_TEXT_CONFIG) {
            let Some(text_map) = raw_text_cfg.as_object() else {
                return Err(ArchError::ParseError {
                    arch: self.id(),
                    err: format!(
                        "Field '{FIELD_TEXT_CONFIG}' must be a JSON object, got {raw_text_cfg}"
                    ),
                });
            };
            for (key, val) in top_map {
                if !is_known_bailing_vl_top_level_field(key) {
                    return Err(ArchError::UnsupportedFeature {
                        arch: self.id(),
                        feature: key.clone(),
                        value: val.to_string(),
                    });
                }
            }
            for (key, val) in text_map {
                if !is_known_bailing_field(key) {
                    return Err(ArchError::UnsupportedFeature {
                        arch: self.id(),
                        feature: key.clone(),
                        value: val.to_string(),
                    });
                }
            }
            let mut merged = text_map.clone();
            for &inherited in VL_INHERITED_FIELDS {
                if !merged.contains_key(inherited)
                    && let Some(val) = top_map.get(inherited)
                {
                    merged.insert(inherited.to_owned(), val.clone());
                }
            }
            BailingConfig::deserialize(serde_json::Value::Object(merged)).map_err(|e| {
                ArchError::ParseError {
                    arch: self.id(),
                    err: e.to_string(),
                }
            })?
        } else {
            for (key, val) in top_map {
                if !is_known_bailing_field(key) {
                    return Err(ArchError::UnsupportedFeature {
                        arch: self.id(),
                        feature: key.clone(),
                        value: val.to_string(),
                    });
                }
            }
            BailingConfig::deserialize(config_json).map_err(|e| ArchError::ParseError {
                arch: self.id(),
                err: e.to_string(),
            })?
        };

        if config.qk_head_dim == 0 {
            config.qk_head_dim = config
                .qk_nope_head_dim
                .saturating_add(config.qk_rope_head_dim);
        }
        config.validate_supported()?;
        Ok(config)
    }
}

impl Architecture for BailingArch {
    fn id(&self) -> ArchId {
        ARCH_ID_BAILING
    }

    fn detect(&self, config_json: &serde_json::Value) -> Detection {
        let Some(map) = config_json.as_object() else {
            return Detection::Reject(RejectReason::Custom(ERR_EXPECTED_JSON_OBJECT.to_owned()));
        };

        let archs = config_json
            .get(flm_common::FIELD_ARCHITECTURES)
            .and_then(serde_json::Value::as_array);

        if let Some(a) = archs.filter(|a| !a.is_empty()) {
            let has_bailing = a.iter().filter_map(serde_json::Value::as_str).any(|s| {
                s.contains(MATCH_BAILING)
                    || s == ARCH_TAG_BAILING_MOE_V3_VL
                    || s.contains(ARCH_TAG_FLM_FOR_CAUSAL_LM)
            });
            if has_bailing {
                return Detection::Claim(Confidence::Exact);
            }
            return Detection::Reject(RejectReason::MismatchedArchitecture(
                REASON_MISSING_BAILING.to_owned(),
            ));
        }

        if let Some(mt) = map
            .get(flm_common::FIELD_MODEL_TYPE)
            .and_then(serde_json::Value::as_str)
            && (mt.eq_ignore_ascii_case(MODEL_TYPE_BAILING_MOE_V3_VL)
                || mt.eq_ignore_ascii_case(MODEL_TYPE_BAILING_HYBRID))
        {
            return Detection::Claim(Confidence::Heuristic);
        }

        match self.parse_and_validate(config_json) {
            Ok(_) => Detection::Claim(Confidence::Heuristic),
            Err(ArchError::UnsupportedFeature { feature, value, .. }) => {
                Detection::Reject(RejectReason::UnsupportedField {
                    field: feature,
                    value,
                })
            }
            Err(ArchError::ParseError { err, .. }) => {
                if err.contains("missing field") {
                    Detection::Reject(RejectReason::MissingRequiredField(err))
                } else {
                    Detection::Reject(RejectReason::Custom(err))
                }
            }
            Err(other) => Detection::Reject(RejectReason::Custom(other.to_string())),
        }
    }

    fn spec(&self, config_json: &serde_json::Value) -> Result<ModelSpec, ArchError> {
        let config = self.parse_and_validate(config_json)?;
        config.try_to_spec()
    }

    fn namer(&self) -> &dyn TensorNamer {
        &BAILING_NAMER
    }
}
