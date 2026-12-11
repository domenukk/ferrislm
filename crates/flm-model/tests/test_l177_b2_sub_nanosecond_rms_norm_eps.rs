// verification-level: V5
#![forbid(unsafe_code)]
#![cfg(test)]
//! Behavioral V5 tests for Track `L177.B.2`:
//! Preserves sub-nanosecond `rms_norm_eps` (e.g. `1e-12`) in [`flm_model::loader::load_model_with_spec`]
//! and [`flm_model::loader::load_model_with_spec_and_mask`] without `std::time::Duration` `1e-9` truncation.

use std::sync::Arc;

use flm_model::{
    ModelConfig,
    loader::{ActiveLayerMask, load_model_with_spec, load_model_with_spec_and_mask},
    model::AttentionModule,
};
use flm_ops::CpuDevice;
use flm_safetensors::SafeTensors;
use flm_testkit::tiny::TinyBailingSpec;

const SUB_NANOSECOND_EPS_F64: f64 = 1e-12;
const SUB_NANOSECOND_EPS_F32: f32 = 1e-12;
const DEFAULT_LOADER_EPS_F32: f32 = 1e-5;

#[test]
fn load_model_with_spec_preserves_sub_nanosecond_rms_norm_eps_and_avoids_zero_div_nan()
-> flm_common::Result<()> {
    let tiny = TinyBailingSpec::default();
    let mut cfg: ModelConfig =
        serde_json::from_str(&tiny.config_json_string()).expect("parse tiny bailing config");
    cfg.rms_norm_eps = SUB_NANOSECOND_EPS_F64;

    let mut spec = cfg.to_spec();
    spec.norm.eps = SUB_NANOSECOND_EPS_F64;

    let bytes = tiny.generate_safetensors_bytes();
    let st = Arc::new(SafeTensors::from_bytes(&bytes)?);
    let dev = Arc::new(CpuDevice::new());

    let model = load_model_with_spec(dev, &cfg, &spec, &st)?;
    let expected_bits = SUB_NANOSECOND_EPS_F32.to_bits();

    assert_eq!(
        model.norm.eps.to_bits(),
        expected_bits,
        "final model RmsNorm eps must preserve 1e-12_f32 bit-exactly instead of truncating to 0.0"
    );
    assert!(!model.layers.is_empty());

    for (idx, layer) in model.layers.iter().enumerate() {
        assert_eq!(
            layer.input_layernorm.eps.to_bits(),
            expected_bits,
            "layer {idx} input_layernorm.eps truncated"
        );
        assert_eq!(
            layer.post_attention_layernorm.eps.to_bits(),
            expected_bits,
            "layer {idx} post_attention_layernorm.eps truncated"
        );
        match &layer.attention {
            AttentionModule::Mla(mla) => {
                assert_eq!(mla.q_a_layernorm.eps.to_bits(), expected_bits);
                assert_eq!(mla.kv_a_layernorm.eps.to_bits(), expected_bits);
            }
            AttentionModule::Kda(kda) => {
                assert_eq!(kda.o_norm.eps.to_bits(), expected_bits);
            }
            AttentionModule::Gqa(gqa) => {
                if let Some(ref q_norm) = gqa.q_norm {
                    assert_eq!(q_norm.eps.to_bits(), expected_bits);
                }
                if let Some(ref k_norm) = gqa.k_norm {
                    assert_eq!(k_norm.eps.to_bits(), expected_bits);
                }
            }
            AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => {}
        }
    }

    // Behavioral numerical proof: on an all-zero hidden state, eps == 0.0_f32 produces
    // `0.0 * (1.0 / sqrt(0.0)) == NaN`, whereas eps == 1e-12_f32 stays finite!
    let zeros = vec![0.0_f32; spec.dims.hidden_size];
    let mut normed = vec![1.0_f32; spec.dims.hidden_size];
    model.norm.forward(&zeros, &mut normed);
    assert!(
        normed.iter().all(|v| v.is_finite() && *v == 0.0),
        "RmsNorm on zero input must stay finite (no 0/0 NaN from eps truncation): {normed:?}"
    );
    model.layers[0].input_layernorm.forward(&zeros, &mut normed);
    assert!(
        normed.iter().all(|v| v.is_finite() && *v == 0.0),
        "DecoderLayer input_layernorm on zero input must stay finite: {normed:?}"
    );

    Ok(())
}

#[test]
fn load_model_with_spec_and_mask_handles_masked_layers_and_invalid_eps_fallbacks()
-> flm_common::Result<()> {
    let tiny = TinyBailingSpec::default();
    let mut cfg: ModelConfig =
        serde_json::from_str(&tiny.config_json_string()).expect("parse tiny bailing config");
    cfg.rms_norm_eps = SUB_NANOSECOND_EPS_F64;
    let mut spec = cfg.to_spec();
    spec.norm.eps = SUB_NANOSECOND_EPS_F64;

    let bytes = tiny.generate_safetensors_bytes();
    let st = Arc::new(SafeTensors::from_bytes(&bytes)?);

    let mask = ActiveLayerMask::for_worker_range(0, 1);
    let masked_model =
        load_model_with_spec_and_mask(Arc::new(CpuDevice::new()), &cfg, &spec, &st, mask)?;
    assert_eq!(
        masked_model.norm.eps.to_bits(),
        SUB_NANOSECOND_EPS_F32.to_bits()
    );
    for layer in &masked_model.layers {
        assert_eq!(
            layer.input_layernorm.eps.to_bits(),
            SUB_NANOSECOND_EPS_F32.to_bits()
        );
    }

    for invalid_eps in [0.0_f64, -1e-6_f64, f64::NAN, f64::INFINITY, 1e-300_f64] {
        let mut fallback_spec = spec.clone();
        fallback_spec.norm.eps = invalid_eps;
        let fallback_model =
            load_model_with_spec(Arc::new(CpuDevice::new()), &cfg, &fallback_spec, &st)?;
        assert_eq!(
            fallback_model.norm.eps.to_bits(),
            DEFAULT_LOADER_EPS_F32.to_bits(),
            "invalid or underflowing eps {invalid_eps:e} must fall back to 1e-5_f32"
        );
    }

    Ok(())
}
