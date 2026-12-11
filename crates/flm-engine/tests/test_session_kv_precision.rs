// verification-level: V5
//! Unit tests for `SessionState` KV precision and load-time weight scheme validation.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{KvPrecision, QuantScheme, WeightScheme};
use flm_engine::SessionState;
use flm_model::{ModelConfig, error::ModelError, validate_weight_scheme_on_registry};
use flm_ops::kernels::mxfp4_fp8::{KERNEL_QMV_FP8_E4M3, KERNEL_QMV_MXFP4};
use gpu_compute::ComputeDevice;

const TEST_FP8_BLOCK: usize = 128;

#[test]
fn test_session_state_kv_precision_and_load_time_weight_scheme_check() {
    assert_eq!(KvPrecision::default(), KvPrecision::F32);

    let tiny = flm_testkit::TinyModelSpec::default();
    let config = ModelConfig::from_json_str(&tiny.config_json_string())
        .expect("ModelConfig::from_json_str must succeed on TinyModelSpec");
    let mut session = SessionState::from_config(&config);
    assert_eq!(session.kv_precision(), KvPrecision::F32);

    session.set_kv_precision(KvPrecision::Bf16);
    assert_eq!(session.kv_precision(), KvPrecision::Bf16);
    assert_eq!(session.model_state.kv_precision(), KvPrecision::Bf16);

    session.set_kv_precision(KvPrecision::Fp8E4m3);
    assert_eq!(session.kv_precision(), KvPrecision::Fp8E4m3);
    assert_eq!(session.model_state.kv_precision(), KvPrecision::Fp8E4m3);

    let _guard = flm_testkit::gpu::serial_guard();
    let Ok(vk_ctx) = gpu_compute::vulkan::Context::new() else {
        flm_testkit::warn_no_gpu();
        return;
    };
    let dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
    let mut registry = flm_ops::registry::KernelRegistry::new(dev)
        .expect("KernelRegistry::new must succeed on Vulkan Context");

    let mxfp4 = WeightScheme::from(QuantScheme::Mxfp4);
    let fp8 = WeightScheme::from(QuantScheme::Fp8E4m3 {
        block_size: TEST_FP8_BLOCK,
    });
    assert!(validate_weight_scheme_on_registry(mxfp4, &registry).is_ok());
    assert!(validate_weight_scheme_on_registry(fp8, &registry).is_ok());

    registry.disable_kernel(KERNEL_QMV_MXFP4);
    let mxfp4_err = validate_weight_scheme_on_registry(mxfp4, &registry)
        .expect_err("disabled qmv_mxfp4 must fail at load time");
    assert!(matches!(
        mxfp4_err,
        ModelError::UnsupportedWeightSchemeKernel {
            scheme: WeightScheme::Mxfp4,
            missing_kernel: KERNEL_QMV_MXFP4,
        }
    ));

    registry.disable_kernel(KERNEL_QMV_FP8_E4M3);
    let fp8_err = validate_weight_scheme_on_registry(fp8, &registry)
        .expect_err("disabled qmv_fp8_e4m3 must fail at load time");
    assert!(matches!(
        fp8_err,
        ModelError::UnsupportedWeightSchemeKernel {
            scheme: WeightScheme::Fp8E4m3 {
                block: TEST_FP8_BLOCK
            },
            missing_kernel: KERNEL_QMV_FP8_E4M3,
        }
    ));
}
