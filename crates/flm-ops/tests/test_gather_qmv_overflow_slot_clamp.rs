// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L83.F.4`: `gather_qmv` / `gather_qmm_small_m` Trap T8 overflow slot clamp.
//!
//! Verifies that out-of-range slot/expert indices (`>= overflow_slot_idx`) are clamped via
//! `let safe_slot = min(slot_idx, params.overflow_slot_idx);` in both WGSL and `ComputeDevice`
//! execution, safely reading the zeroed Trap T8 overflow slot without out-of-bounds memory access.
#![cfg(test)]

use std::sync::Arc;

use flm_common::Shape;
use flm_ops::{
    device::cpu::CpuDevice,
    kernels::qgemm::{GatherQmvParams, GatherQmvTensors, QUANT_GROUP_SIZE},
    tensor::GpuTensor,
};
use gpu_compute::{ComputeDevice, Dispatch};

const OUT_FEATURES: usize = 4;
const IN_FEATURES: usize = QUANT_GROUP_SIZE;
const NUM_SLOTS: usize = 2;
const TOP_K: usize = 3;

#[test]
fn test_gather_qmv_wgsl_and_small_m_contain_overflow_slot_clamp() {
    let gather_qmv_wgsl = flm_ops::shader::gather_qmv::Params::builder()
        .scalar(flm_ops::shader::gather_qmv::Scalar::F32)
        .nibbles_per_word(8)
        .workgroup_size(64)
        .quant_group_size(32)
        .words_per_group(4)
        .subgroup(false)
        .build()
        .expand()
        .expect("expand gather_qmv WGSL");
    assert!(
        gather_qmv_wgsl.contains("overflow_slot_idx: u32"),
        "gather_qmv WGSL must declare overflow_slot_idx in GatherQmvParams"
    );
    assert!(
        gather_qmv_wgsl.contains("let safe_slot = min(slot_idx, params.overflow_slot_idx);"),
        "gather_qmv WGSL must clamp slot_idx via min(slot_idx, params.overflow_slot_idx)"
    );

    let small_m_wgsl = flm_ops::shader::gather_qmm_small_m::Params::builder()
        .scalar(flm_ops::shader::gather_qmm_small_m::Scalar::F32)
        .workgroup_size(64)
        .quant_group_size(32)
        .max_m(8)
        .use_q8_1_activation(false)
        .has_packed_dot4(false)
        .with_slot_pool(false)
        .build()
        .expand()
        .expect("expand gather_qmm_small_m WGSL");
    assert!(
        small_m_wgsl.contains("overflow_slot_idx: u32"),
        "gather_qmm_small_m WGSL must declare overflow_slot_idx in GatherQmmSmallMParams"
    );
    assert!(
        small_m_wgsl.contains("let safe_slot = min(slot_idx, params.overflow_slot_idx);"),
        "gather_qmm_small_m WGSL must clamp slot_idx via min(slot_idx, params.overflow_slot_idx)"
    );
}

#[test]
fn test_gather_qmv_overflow_slot_clamp_reads_zeroed_trap_t8_slot() {
    let device: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let gather_qmv_wgsl = flm_ops::shader::gather_qmv::Params::builder()
        .scalar(flm_ops::shader::gather_qmv::Scalar::F32)
        .nibbles_per_word(8)
        .workgroup_size(64)
        .quant_group_size(32)
        .words_per_group(4)
        .subgroup(false)
        .build()
        .expand()
        .expect("expand gather_qmv WGSL");
    let kernel = device
        .compile(&gpu_compute::KernelSpec {
            id: flm_ops::kernels::qgemm::ID_GATHER_QMV_4BIT,
            entry_point: "gather_qmv_4bit_kernel",
            source: gpu_compute::KernelSource::Wgsl {
                source: &gather_qmv_wgsl,
                template: None,
            },
        })
        .expect("compile gather_qmv_4bit kernel");

    let u32_per_row = IN_FEATURES.div_euclid(8);
    let words_per_slot = OUT_FEATURES * u32_per_row;
    // Allocate `NUM_SLOTS + 1` slots: slots 0 and 1 have non-zero weights (`0x1111_1111`),
    // while slot 2 (`slot_idx == NUM_SLOTS == overflow_slot_idx`) is the zeroed Trap T8 overflow slot.
    let mut w_q_host = vec![0x1111_1111u32; words_per_slot * NUM_SLOTS];
    w_q_host.extend(std::iter::repeat_n(0u32, words_per_slot));

    let x_host = vec![1.0f32; IN_FEATURES];
    let scales_host = vec![1.0f32; OUT_FEATURES * (NUM_SLOTS + 1)];
    let biases_host = vec![0.0f32; OUT_FEATURES * (NUM_SLOTS + 1)];
    // Select valid slot 0, out-of-range slot 999, and out-of-range slot u32::MAX.
    let expert_indices_host: Vec<u32> = vec![0, 999, u32::MAX];

    let x_gpu = GpuTensor::from_f32(Arc::clone(&device), Shape::from([IN_FEATURES]), &x_host)
        .expect("x_gpu");
    let idx_gpu = GpuTensor::from_u32(
        Arc::clone(&device),
        Shape::from([TOP_K]),
        &expert_indices_host,
    )
    .expect("idx_gpu");
    let w_gpu = GpuTensor::from_u32(
        Arc::clone(&device),
        Shape::from([w_q_host.len()]),
        &w_q_host,
    )
    .expect("w_gpu");
    let s_gpu = GpuTensor::from_f32(
        Arc::clone(&device),
        Shape::from([scales_host.len()]),
        &scales_host,
    )
    .expect("s_gpu");
    let b_gpu = GpuTensor::from_f32(
        Arc::clone(&device),
        Shape::from([biases_host.len()]),
        &biases_host,
    )
    .expect("b_gpu");
    let out_gpu = GpuTensor::alloc_f32(Arc::clone(&device), Shape::from([TOP_K * OUT_FEATURES]))
        .expect("out_gpu");

    let params = GatherQmvParams {
        out_features: u32::try_from(OUT_FEATURES).expect("out_features"),
        in_features: u32::try_from(IN_FEATURES).expect("in_features"),
        top_k: u32::try_from(TOP_K).expect("top_k"),
        num_experts: u32::try_from(NUM_SLOTS).expect("num_experts"),
        slot_stride_words: u32::try_from(words_per_slot).expect("slot_stride_words"),
        proj_w_offset_words: 0,
        proj_s_offset_bytes: 0,
        proj_b_offset_bytes: 0,
        window_base_slot: 0,
        window_slot_count: u32::try_from(NUM_SLOTS).expect("window_slot_count"),
        overflow_slot_idx: u32::try_from(NUM_SLOTS).expect("overflow_slot_idx"),
    };

    let tensors = GatherQmvTensors {
        x: &x_gpu,
        expert_indices: &idx_gpu,
        w_q: &w_gpu,
        scales: &s_gpu,
        biases: &b_gpu,
        out: &out_gpu,
    };
    flm_ops::kernels::dispatch_kernel_sync(
        device.as_ref(),
        kernel.as_ref(),
        Dispatch::new(params.out_features, params.top_k, 1),
        &[
            tensors.x,
            tensors.expert_indices,
            tensors.w_q,
            tensors.scales,
            tensors.biases,
            tensors.out,
        ],
        &params,
    )
    .expect("dispatch gather_qmv_4bit with out-of-range slot indices");

    let out_host = out_gpu.read_f32().expect("read back out_gpu");
    // Slot 0 (`k_idx = 0`): each nibble is 1, scale = 1.0, bias = 0.0, x = 1.0 across 32 inputs -> 32.0 per row.
    let expected_row_sum = f32::from(match u16::try_from(IN_FEATURES).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    });
    for (row, &val) in out_host.iter().enumerate().take(OUT_FEATURES) {
        assert!(
            (val - expected_row_sum).abs() < 1e-4,
            "valid slot 0 row {row} must equal {expected_row_sum}, got {val}"
        );
    }
    // Out-of-range slot 999 (`k_idx = 1`) and u32::MAX (`k_idx = 2`) clamp to `overflow_slot_idx = 2` (Trap T8 zeroed slot) -> 0.0.
    for k_idx in 1..TOP_K {
        for row in 0..OUT_FEATURES {
            let val = out_host
                .get(k_idx * OUT_FEATURES + row)
                .copied()
                .unwrap_or(1.0);
            assert_eq!(
                val.to_bits(),
                0,
                "out-of-range k_idx={k_idx} row={row} clamped to Trap T8 overflow slot must equal 0.0, got {val}"
            );
        }
    }
}

#[test]
fn test_wgsl_moe_kda_mla_no_eager_select_oob_and_small_m_bounds_guard() {
    let gather_qmv_wgsl = flm_ops::shader::gather_qmv::Params::builder()
        .scalar(flm_ops::shader::gather_qmv::Scalar::F32)
        .nibbles_per_word(8)
        .workgroup_size(64)
        .quant_group_size(32)
        .words_per_group(4)
        .subgroup(false)
        .build()
        .expand()
        .expect("expand gather_qmv WGSL");
    assert!(
        !gather_qmv_wgsl.contains("select(0u, expert_indices[k_idx], valid_row)"),
        "moe_window_guard must not use eager select() on expert_indices[k_idx]"
    );

    let moe_wgsl = flm_ops::shader::moe::Params::builder()
        .scalar(flm_ops::shader::moe::Scalar::F32)
        .workgroup_size(128)
        .experts_per_group(16)
        .num_experts(128)
        .num_groups(8)
        .top_k(8)
        .fused_router(true)
        .softmax_router(false)
        .subgroup(true)
        .build()
        .expand()
        .expect("expand moe WGSL");
    assert!(
        !moe_wgsl.contains("select(NEG_INF, select_scores["),
        "moe WGSL must not use eager select() on select_scores[]"
    );

    let kda_wgsl = flm_ops::shader::kda::Params::builder()
        .scalar(flm_ops::shader::kda::Scalar::F32)
        .workgroup_size(128)
        .subgroup(true)
        .build()
        .expand()
        .expect("expand kda WGSL");
    assert!(
        !kda_wgsl.contains("select(Scalar(0.0), decay["),
        "kda WGSL must not use eager select() on decay[]"
    );

    let mla_dsa_wgsl = flm_ops::shader::mla::Params::builder()
        .scalar(flm_ops::shader::mla::Scalar::F32)
        .workgroup_size(128)
        .kv_lora_rank(512)
        .latent_cache_dim(576)
        .num_heads(16)
        .qk_head_dim(192)
        .qk_nope_dim(128)
        .qk_rope_dim(64)
        .v_head_dim(128)
        .subgroup(false)
        .dsa_indexed(true)
        .build()
        .expand()
        .expect("expand mla DSA WGSL");
    assert!(
        !mla_dsa_wgsl.contains("select(Scalar(0.0), in_q["),
        "mla WGSL must not use eager select() on in_q[]"
    );
    assert!(
        mla_dsa_wgsl.contains("arrayLength(&selected_positions)"),
        "mla DSA WGSL must bounds-check selected_positions"
    );

    let small_m_slot_pool_wgsl = flm_ops::shader::gather_qmm_small_m::Params::builder()
        .scalar(flm_ops::shader::gather_qmm_small_m::Scalar::F32)
        .workgroup_size(64)
        .quant_group_size(32)
        .max_m(8)
        .use_q8_1_activation(false)
        .has_packed_dot4(false)
        .with_slot_pool(true)
        .build()
        .expand()
        .expect("expand gather_qmm_small_m slot_pool WGSL");
    assert!(
        !small_m_slot_pool_wgsl
            .contains("expert_to_slot_buf[params.layer_idx * params.lut_stride + raw_expert_id]"),
        "gather_qmm_small_m slot_pool WGSL must bounds-check expert_to_slot_buf before indexing"
    );
}
