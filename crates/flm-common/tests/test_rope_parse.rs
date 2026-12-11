// verification-level: V5
//! Parsing of HF `config.json` `RoPE` fields (`rope_theta`, `rope_parameters`, `rope_scaling`)
//! against the semantics of `transformers/modeling_rope_utils.py`.
#![cfg(test)]

use flm_common::{
    Error,
    spec::{
        FULL_ROTARY_FACTOR, RopeScaling, RopeSpec, RopeStyle, YARN_DEFAULT_BETA_FAST,
        YARN_DEFAULT_BETA_SLOW, YARN_DEFAULT_TRUNCATE, parse_hf_rope,
    },
};
use serde_json::{Value, json};

const MAX_POSITION_EMBEDDINGS: usize = 131_072;
const ORIGINAL_MAX_POSITION_EMBEDDINGS: usize = 32_768;
const THETA: f64 = 1.0e7;
const DEFAULT_THETA: f64 = 10_000.0;
const PARTIAL_FACTOR: f64 = 0.25;
const LINEAR_FACTOR: f64 = 8.0;
const YARN_FACTOR: f64 = 4.0;
const LLAMA3_FACTOR: f64 = 8.0;
const LLAMA3_LOW_FREQ_FACTOR: f64 = 1.0;
const LLAMA3_HIGH_FREQ_FACTOR: f64 = 4.0;
const MSCALE: f64 = 0.707;
const MSCALE_ALL_DIM: f64 = 1.0;
const EXPLICIT_ATTENTION_FACTOR: f64 = 1.25;
const TOLERANCE: f64 = 1.0e-12;

#[cfg(test)]
mod support {
    use super::{Error, RopeSpec, RopeStyle, TOLERANCE, Value, parse_hf_rope};

    /// HF `get_mscale(scale, mscale)`, written out independently of the crate implementation.
    pub(super) fn hf_get_mscale(scale: f64, mscale: f64) -> f64 {
        if scale <= 1.0 {
            1.0
        } else {
            0.1 * mscale * scale.ln() + 1.0
        }
    }

    pub(super) fn parse(
        config: &Value,
        max_pos: usize,
        default_theta: Option<f64>,
    ) -> Result<RopeSpec, Error> {
        let map = config.as_object().expect("test config is a JSON object");
        parse_hf_rope(map, RopeStyle::Neox, max_pos, default_theta)
    }

    pub(super) fn assert_close(actual: f64, expected: f64, what: &str) {
        assert!(
            (actual - expected).abs() <= TOLERANCE,
            "{what}: got {actual}, expected {expected}"
        );
    }

    pub(super) fn assert_config_error(result: Result<RopeSpec, Error>, needle: &str) {
        match result {
            Err(Error::Config(message)) => assert!(
                message.contains(needle),
                "error '{message}' does not mention '{needle}'"
            ),
            other => panic!("expected a config error mentioning '{needle}', got {other:?}"),
        }
    }
}

use support::{assert_close, assert_config_error, hf_get_mscale, parse};

#[test]
fn test_rope_parameters_theta_partial_factor_and_default_type() {
    let config = json!({
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": THETA,
            "partial_rotary_factor": PARTIAL_FACTOR,
        },
        "rope_theta": DEFAULT_THETA,
    });
    let spec = parse(&config, MAX_POSITION_EMBEDDINGS, None).expect("valid config");
    assert_close(spec.theta, THETA, "nested theta wins over top level");
    assert_close(spec.partial_rotary_factor, PARTIAL_FACTOR, "partial factor");
    assert_eq!(spec.scaling, RopeScaling::None);
    assert_eq!(spec.style, RopeStyle::Neox);
}

#[test]
fn test_top_level_theta_and_full_rotary_default() {
    let config = json!({ "rope_theta": THETA });
    let spec = parse(&config, MAX_POSITION_EMBEDDINGS, None).expect("valid config");
    assert_close(spec.theta, THETA, "top-level theta");
    assert_close(
        spec.partial_rotary_factor,
        FULL_ROTARY_FACTOR,
        "full rotary",
    );
    assert_eq!(spec.scaling, RopeScaling::None);
}

#[test]
fn test_missing_theta_is_an_error_without_default() {
    let config = json!({ "partial_rotary_factor": PARTIAL_FACTOR });
    assert_config_error(parse(&config, MAX_POSITION_EMBEDDINGS, None), "rope_theta");
}

#[test]
fn test_missing_theta_uses_explicit_architecture_default() {
    let config = json!({});
    let spec = parse(&config, MAX_POSITION_EMBEDDINGS, Some(DEFAULT_THETA)).expect("valid");
    assert_close(spec.theta, DEFAULT_THETA, "architecture default theta");
}

#[test]
fn test_non_positive_theta_is_an_error() {
    let config = json!({ "rope_theta": 0.0 });
    assert_config_error(parse(&config, MAX_POSITION_EMBEDDINGS, None), "rope_theta");
}

#[test]
fn test_partial_rotary_factor_out_of_range_is_an_error() {
    for factor in [0.0, -0.5, 1.5] {
        let config = json!({ "rope_theta": THETA, "partial_rotary_factor": factor });
        assert_config_error(
            parse(&config, MAX_POSITION_EMBEDDINGS, None),
            "partial_rotary_factor",
        );
    }
}

#[test]
fn test_legacy_linear_rope_scaling() {
    let config = json!({
        "rope_theta": THETA,
        "rope_scaling": { "type": "linear", "factor": LINEAR_FACTOR },
    });
    let spec = parse(&config, MAX_POSITION_EMBEDDINGS, None).expect("valid config");
    assert_eq!(
        spec.scaling,
        RopeScaling::Linear {
            factor: LINEAR_FACTOR
        }
    );
    assert_close(
        spec.scaling.attention_scaling(),
        1.0,
        "linear attention scaling",
    );
}

#[test]
fn test_llama3_rope_scaling() {
    let config = json!({
        "rope_theta": THETA,
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": LLAMA3_FACTOR,
            "low_freq_factor": LLAMA3_LOW_FREQ_FACTOR,
            "high_freq_factor": LLAMA3_HIGH_FREQ_FACTOR,
            "original_max_position_embeddings": ORIGINAL_MAX_POSITION_EMBEDDINGS,
        },
    });
    let spec = parse(&config, MAX_POSITION_EMBEDDINGS, None).expect("valid config");
    assert_eq!(
        spec.scaling,
        RopeScaling::Llama3 {
            factor: LLAMA3_FACTOR,
            low_freq_factor: LLAMA3_LOW_FREQ_FACTOR,
            high_freq_factor: LLAMA3_HIGH_FREQ_FACTOR,
            original_max_position_embeddings: ORIGINAL_MAX_POSITION_EMBEDDINGS,
        }
    );
}

#[test]
fn test_llama3_missing_parameter_is_an_error() {
    let config = json!({
        "rope_theta": THETA,
        "rope_scaling": { "rope_type": "llama3", "factor": LLAMA3_FACTOR },
    });
    assert_config_error(
        parse(&config, MAX_POSITION_EMBEDDINGS, None),
        "low_freq_factor",
    );
}

#[test]
fn test_yarn_defaults_follow_hf() {
    let config = json!({
        "rope_parameters": {
            "rope_type": "yarn",
            "rope_theta": THETA,
            "factor": YARN_FACTOR,
            "original_max_position_embeddings": ORIGINAL_MAX_POSITION_EMBEDDINGS,
        },
    });
    let spec = parse(&config, MAX_POSITION_EMBEDDINGS, None).expect("valid config");
    let RopeScaling::Yarn {
        factor,
        original_max_position_embeddings,
        beta_fast,
        beta_slow,
        truncate,
        attention_factor,
    } = spec.scaling
    else {
        panic!("expected yarn scaling, got {:?}", spec.scaling);
    };
    assert_close(factor, YARN_FACTOR, "yarn factor");
    assert_eq!(
        original_max_position_embeddings,
        ORIGINAL_MAX_POSITION_EMBEDDINGS
    );
    assert_close(beta_fast, YARN_DEFAULT_BETA_FAST, "beta_fast");
    assert_close(beta_slow, YARN_DEFAULT_BETA_SLOW, "beta_slow");
    assert_eq!(truncate, YARN_DEFAULT_TRUNCATE);
    assert_close(
        attention_factor,
        hf_get_mscale(YARN_FACTOR, 1.0),
        "yarn attention factor",
    );
    assert_close(
        spec.scaling.attention_scaling(),
        attention_factor,
        "attention_scaling()",
    );
}

#[test]
fn test_yarn_factor_derived_from_context_ratio() {
    let config = json!({
        "rope_theta": THETA,
        "rope_scaling": {
            "rope_type": "yarn",
            "original_max_position_embeddings": ORIGINAL_MAX_POSITION_EMBEDDINGS,
        },
    });
    let spec = parse(&config, MAX_POSITION_EMBEDDINGS, None).expect("valid config");
    let RopeScaling::Yarn { factor, .. } = spec.scaling else {
        panic!("expected yarn scaling, got {:?}", spec.scaling);
    };
    // 131072 / 32768: HF derives the factor from the context ratio when it is omitted.
    assert_close(factor, YARN_FACTOR, "derived yarn factor");
}

#[test]
fn test_yarn_mscale_ratio_and_explicit_attention_factor() {
    let mscale_config = json!({
        "rope_theta": THETA,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": YARN_FACTOR,
            "original_max_position_embeddings": ORIGINAL_MAX_POSITION_EMBEDDINGS,
            "mscale": MSCALE,
            "mscale_all_dim": MSCALE_ALL_DIM,
        },
    });
    let spec = parse(&mscale_config, MAX_POSITION_EMBEDDINGS, None).expect("valid config");
    assert_close(
        spec.scaling.attention_scaling(),
        hf_get_mscale(YARN_FACTOR, MSCALE) / hf_get_mscale(YARN_FACTOR, MSCALE_ALL_DIM),
        "mscale / mscale_all_dim",
    );

    let explicit_config = json!({
        "rope_theta": THETA,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": YARN_FACTOR,
            "original_max_position_embeddings": ORIGINAL_MAX_POSITION_EMBEDDINGS,
            "attention_factor": EXPLICIT_ATTENTION_FACTOR,
            "mscale": MSCALE,
            "mscale_all_dim": MSCALE_ALL_DIM,
        },
    });
    let spec = parse(&explicit_config, MAX_POSITION_EMBEDDINGS, None).expect("valid config");
    assert_close(
        spec.scaling.attention_scaling(),
        EXPLICIT_ATTENTION_FACTOR,
        "explicit attention_factor wins",
    );
}

#[test]
fn test_dynamic_and_unknown_rope_types_are_errors() {
    for (rope_type, needle) in [("dynamic", "dynamic"), ("longrope", "longrope")] {
        let config = json!({
            "rope_theta": THETA,
            "rope_scaling": { "rope_type": rope_type, "factor": LINEAR_FACTOR },
        });
        assert_config_error(parse(&config, MAX_POSITION_EMBEDDINGS, None), needle);
    }
}

#[test]
fn test_both_scaling_objects_are_an_error() {
    let config = json!({
        "rope_parameters": { "rope_type": "default", "rope_theta": THETA },
        "rope_scaling": { "type": "linear", "factor": LINEAR_FACTOR },
    });
    assert_config_error(
        parse(&config, MAX_POSITION_EMBEDDINGS, None),
        "rope_scaling",
    );
}

#[test]
fn test_null_rope_scaling_means_no_scaling() {
    let config = json!({ "rope_theta": THETA, "rope_scaling": null });
    let spec = parse(&config, MAX_POSITION_EMBEDDINGS, None).expect("valid config");
    assert_eq!(spec.scaling, RopeScaling::None);
}
