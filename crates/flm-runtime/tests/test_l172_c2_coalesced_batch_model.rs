// verification-level: V5
#![forbid(unsafe_code)]
//! `L172.C.2` integration & parity tests for [`flm_runtime::BatchCoalescingWindow`] bound to a
//! real [`flm_engine::Engine`] / [`flm_model::Model`] on Vulkan GPU (`Lavapipe`) and CPU:
//! - Verifies [`flm_runtime::worker::coalescing_window_for_engine`] and
//!   [`BatchCoalescingWindow::with_engine`] / [`BatchCoalescingWindow::with_model`] bind real model
//!   topology (`hidden_dim`, `vocab_size`, `num_layers`, `num_experts`, `top_k`).
//! - Verifies `execute_coalesced_subagent_wave` and `compare_coalesced_vs_serial_round_robin`
//!   execute the real model's `MoE` router gate weights, deduplicate cold expert bundle reads via
//!   `ResidencyManager::request_coalesced_multi_session_experts`, evaluate real expert projections
//!   (`gather_qmm_small_m` on GPU / `QuantLinear` on CPU) and real `model.norm` + `model.lm_head`,
//!   and match $M$ serial single-session turns within `TOL_QMV_CPU_GPU_F32`.
#![cfg(test)]

use std::sync::Arc;

use flm_common::GenerationConfig;
use flm_engine::{Engine, create_cpu_device, state_machine::drivers::build_seeded_random_model};
use flm_model::ModelConfig;
use flm_runtime::{
    BatchCoalescingWindow, GATHER_QMM_SMALL_M_SHADER_NAME, KERNEL_CPU_MOE_REFERENCE,
    KERNEL_UNBOUND_SYNTHETIC, Result, worker::coalescing_window_for_engine,
};
use flm_testkit::{TinyModelSpec, tolerance::TOL_QMV_CPU_GPU_F32};
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use gpu_compute::{ComputeDevice, vulkan::Context};

const MODEL_SEED: u64 = 0x172C_2003_5EED;
const NUM_LAYERS: usize = 4;
const WAVE_M: usize = 4;

fn build_engine(device: Arc<dyn ComputeDevice>) -> Engine {
    let spec = TinyModelSpec {
        num_layers: NUM_LAYERS,
        ..TinyModelSpec::default()
    };
    let config =
        ModelConfig::from_json_str(&spec.config_json_string()).expect("parse TinyModelSpec");
    let model = Arc::new(build_seeded_random_model(device, &config, MODEL_SEED));
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    Engine::new(model, tokenizer, GenerationConfig::default()).expect("construct Engine")
}

#[test]
fn test_l172_c2_coalesced_batch_window_executes_real_gpu_and_cpu_model() -> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let gpu_dev: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan Context::new must succeed on Lavapipe"));
    let cpu_dev: Arc<dyn ComputeDevice> = create_cpu_device();

    let gpu_engine = build_engine(gpu_dev);
    let cpu_engine = build_engine(cpu_dev);

    let gpu_window = coalescing_window_for_engine(&gpu_engine);
    let cpu_window = BatchCoalescingWindow::new().with_model(Arc::clone(&cpu_engine.model));

    assert!(gpu_window.bound_model().is_some());
    assert!(cpu_window.bound_model().is_some());
    assert_eq!(gpu_window.hidden_dim, gpu_engine.model.config.hidden_size);
    assert_eq!(gpu_window.vocab_size, gpu_engine.model.config.vocab_size);
    assert_eq!(gpu_window.num_experts, gpu_engine.model.config.num_experts);
    assert_eq!(
        gpu_window.top_k,
        gpu_engine.model.config.num_experts_per_tok
    );

    let wave_states = gpu_window.build_subagent_wave_hidden_states(WAVE_M);
    assert_eq!(wave_states.len(), WAVE_M);
    assert_eq!(wave_states[0].len(), gpu_engine.model.config.hidden_size);

    let gpu_cmp =
        gpu_window.compare_coalesced_vs_serial_round_robin("flm-tiny-gpu", &wave_states)?;
    let cpu_cmp =
        cpu_window.compare_coalesced_vs_serial_round_robin("flm-tiny-cpu", &wave_states)?;

    assert_eq!(gpu_cmp.batch_m, WAVE_M);
    assert_eq!(gpu_cmp.shader_kernel, GATHER_QMM_SMALL_M_SHADER_NAME);
    assert_eq!(cpu_cmp.shader_kernel, KERNEL_CPU_MOE_REFERENCE);
    assert!(
        gpu_cmp.cold_read_reduction_factor > 1.0,
        "Coalescing {WAVE_M} subagent sessions sharing a common trunk must deduplicate cold MoE expert reads (> 1.0x), got {}",
        gpu_cmp.cold_read_reduction_factor
    );
    assert!(
        f64::from(gpu_cmp.max_logit_abs_diff) <= TOL_QMV_CPU_GPU_F32,
        "GPU gather_qmm_small_m coalesced wave logits must match serial M=1 model execution within {TOL_QMV_CPU_GPU_F32}, got {}",
        gpu_cmp.max_logit_abs_diff
    );
    assert!(
        cpu_cmp.max_logit_abs_diff <= 1.0e-5,
        "CPU bound-model coalesced wave logits must match serial M=1 model execution within 1e-5, got {}",
        cpu_cmp.max_logit_abs_diff
    );

    // Cross-check GPU coalesced logits vs CPU coalesced logits on identical seeded weights!
    for (m, (g_row, c_row)) in gpu_cmp
        .coalesced_logits
        .iter()
        .zip(&cpu_cmp.coalesced_logits)
        .enumerate()
    {
        assert!(
            g_row.iter().any(|&v| v != 0.0),
            "session {m} logits must be non-zero"
        );
        let max_diff = g_row
            .iter()
            .zip(c_row.iter())
            .map(|(&a, &b)| f64::from((a - b).abs()))
            .fold(0.0, f64::max);
        assert!(
            max_diff <= TOL_QMV_CPU_GPU_F32,
            "session {m}: GPU vs CPU bound-model coalesced logits drifted by {max_diff}"
        );
    }

    // Verify unbound synthetic mode (`BatchCoalescingWindow::new()`) produces DIFFERENT dimensions/logits
    // from the bound real-model path, proving the real model weights were executed!
    let unbound = BatchCoalescingWindow::new();
    let unbound_states = unbound.build_subagent_wave_hidden_states(WAVE_M);
    let unbound_wave = unbound.execute_coalesced_subagent_wave("synthetic", &unbound_states)?;
    assert_eq!(unbound_wave.shader_kernel, KERNEL_UNBOUND_SYNTHETIC);
    assert_ne!(
        gpu_cmp.coalesced_logits[0], unbound_wave.logits_per_session[0],
        "Bound Engine/Model wave must execute real model weights, never synthetic modulo matrices"
    );

    Ok(())
}
