// verification-level: V5
//! MoE Batch Expert Deduplication (`MoE Compact Token-Bucket Gather`) & Fused `Gate+Up+SwiGLU` Verification (`L110.B.2`).
//!
//! Peak RSS budget: `< 32 MB` (single `MoeBlock` with `32` 4-bit experts, `d_model = 256`, `d_ff = 128`).
#![cfg(test)]

use std::sync::Arc;

use flm_model::modules::{
    QuantProjBindings,
    linear::QuantLinear,
    moe::{ExpertBundle, MoeBlock, MoeDedupBucketBindings, MoeDedupInputs, MoeDedupRecordKernels},
};
use flm_ops::{
    kernels::{
        elementwise::swiglu_cpu,
        moe::{
            ID_GATHER_QMM_SWIGLU, compile_gather_qmm_swiglu_kernels, moe_build_expert_buckets_cpu,
        },
        qgemm::{GatherQmvCpuInputs, gather_qmv_cpu},
    },
    registry::KernelRegistry,
};
use gpu_compute::{CommandStream, ComputeDevice, vulkan::Context};

const HIDDEN_SIZE: usize = 256;
const INTERMEDIATE_SIZE: usize = 128;
const NUM_EXPERTS: usize = 32;
const TOP_K: usize = 6;
const MAX_ABS_TOLERANCE: f32 = 5.0e-3;
const MIN_SIGNAL_FLOOR: f32 = 1.0e-4;

fn seeded_f32_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed ^ 0xA5A5_5A5A_1234_5678;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = f32::from(u16::try_from(state >> 48).expect("top 16 bits fit in u16"))
            * (1.0 / 65_536.0)
            - 0.5;
        out.push(unit * scale);
    }
    out
}

fn seeded_quant_linear(in_features: usize, out_features: usize, seed: u64) -> QuantLinear {
    let words_per_row = in_features.div_euclid(8);
    let groups_per_row = in_features.div_euclid(64);
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut w_q = Vec::with_capacity(out_features * words_per_row);
    for _ in 0..(out_features * words_per_row) {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        w_q.push(u32::try_from(state >> 32).expect("top 32 bits fit in u32"));
    }
    let scales_f32 = seeded_f32_vec(out_features * groups_per_row, seed.wrapping_add(17), 0.03);
    let biases_f32 = seeded_f32_vec(out_features * groups_per_row, seed.wrapping_add(31), 0.004);
    let scales = scales_f32.into_iter().map(half::bf16::from_f32).collect();
    let biases = biases_f32.into_iter().map(half::bf16::from_f32).collect();
    QuantLinear::new(in_features, out_features, 64, w_q, scales, biases)
}

fn build_seeded_moe_block(seed: u64) -> MoeBlock {
    let mut experts = Vec::with_capacity(NUM_EXPERTS);
    for e in 0..NUM_EXPERTS {
        let e_seed = seed.wrapping_add((e as u64) * 101);
        experts.push(ExpertBundle::new(
            e,
            seeded_quant_linear(HIDDEN_SIZE, INTERMEDIATE_SIZE, e_seed.wrapping_add(1)),
            seeded_quant_linear(HIDDEN_SIZE, INTERMEDIATE_SIZE, e_seed.wrapping_add(2)),
            seeded_quant_linear(INTERMEDIATE_SIZE, HIDDEN_SIZE, e_seed.wrapping_add(3)),
        ));
    }
    let gate_weight = seeded_f32_vec(NUM_EXPERTS * HIDDEN_SIZE, seed.wrapping_add(9100), 0.1);
    let expert_bias = seeded_f32_vec(NUM_EXPERTS, seed.wrapping_add(9200), 0.01);
    let shared_up = seeded_quant_linear(HIDDEN_SIZE, INTERMEDIATE_SIZE, seed.wrapping_add(9001));
    let shared_gate = seeded_quant_linear(HIDDEN_SIZE, INTERMEDIATE_SIZE, seed.wrapping_add(9002));
    let shared_down = seeded_quant_linear(INTERMEDIATE_SIZE, HIDDEN_SIZE, seed.wrapping_add(9003));
    let mut block = MoeBlock::new(
        gate_weight,
        expert_bias,
        shared_up,
        shared_gate,
        shared_down,
        experts,
    )
    .expect("valid MoeBlock");
    block.top_k = TOP_K;
    block
}

fn stack_expert_weights(
    experts: &[ExpertBundle],
    take_gate: bool,
) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let mut w_q = Vec::new();
    let mut scales = Vec::new();
    let mut biases = Vec::new();
    for exp in experts {
        let proj = if take_gate {
            &exp.gate_proj
        } else {
            &exp.up_proj
        };
        w_q.extend_from_slice(proj.w_q.as_slice());
        scales.extend(proj.scales.as_slice().iter().map(|&v| v.to_f32()));
        biases.extend(proj.biases.as_slice().iter().map(|&v| v.to_f32()));
    }
    (w_q, scales, biases)
}

/// Builds forced high-collision routing for `num_tokens` tokens (`top_k = 6`):
/// - For `T = 1`: 6 distinct experts (`U = 6`)
/// - For `T = 6`: all 6 speculative draft tokens pick 4 shared hot experts `[0, 1, 2, 3]` +
///   1 pair-shared expert `4 + (t / 2)` (`[4, 5, 6]`) + 1 trio-shared expert `7 + (t / 2)` (`[7, 8, 9]`),
///   so `T * top_k = 36` routes collapse into `U = 10` unique expert buckets (`10 / 36 = 0.277 < 0.35`)!
/// - For `T = 32`: all 32 prefill tokens pick 4 shared hot experts `[0, 1, 2, 3]` +
///   2 group-shared experts from `[4..12]`, so `T * top_k = 192` routes collapse into `U = 12`
///   unique expert buckets (`12 / 192 = 0.0625 < 0.35`)!
fn build_high_collision_routing(num_tokens: usize) -> Vec<u32> {
    let mut selected = Vec::with_capacity(num_tokens * TOP_K);
    for t in 0..num_tokens {
        let e4 = u32::try_from(4 + t.div_euclid(2) % 3).expect("e4 fits in u32");
        let e5 = if num_tokens <= 6 {
            u32::try_from(7 + t.div_euclid(2) % 3).expect("e5 fits in u32")
        } else {
            u32::try_from(7 + t.div_euclid(4) % 5).expect("e5 fits in u32")
        };
        selected.extend_from_slice(&[0, 1, 2, 3, e4, e5]);
    }
    selected
}

#[test]
fn test_moe_bucket_compaction_and_fused_swiglu_parity() {
    let ctx = Arc::new(Context::new().expect("Vulkan GPU context must initialize for L110.B.2"));
    let device: Arc<dyn ComputeDevice> = ctx.clone();
    let _reg = KernelRegistry::new(Arc::clone(&device)).expect("KernelRegistry must initialize");
    let dedup_kernels = compile_gather_qmm_swiglu_kernels(device.as_ref())
        .expect("gather_qmm_swiglu kernels must compile on Vulkan");

    let moe = build_seeded_moe_block(2026_1102);
    let (gate_wq, gate_sc, gate_bi) = stack_expert_weights(&moe.experts, true);
    let (up_wq, up_sc, up_bi) = stack_expert_weights(&moe.experts, false);

    let mut gate_up_wq = gate_wq.clone();
    gate_up_wq.extend_from_slice(&up_wq);
    let mut gate_up_sc = gate_sc.clone();
    gate_up_sc.extend_from_slice(&up_sc);
    let mut gate_up_bi = gate_bi.clone();
    gate_up_bi.extend_from_slice(&up_bi);

    let gate_up_wq_buf = ctx
        .storage::<u32>(gate_up_wq.len())
        .expect("gate_up_wq_buf");
    gate_up_wq_buf.write(&gate_up_wq).expect("write gate_up_wq");
    let gate_up_sc_buf = ctx
        .storage::<f32>(gate_up_sc.len())
        .expect("gate_up_sc_buf");
    gate_up_sc_buf.write(&gate_up_sc).expect("write gate_up_sc");
    let gate_up_bi_buf = ctx
        .storage::<f32>(gate_up_bi.len())
        .expect("gate_up_bi_buf");
    gate_up_bi_buf.write(&gate_up_bi).expect("write gate_up_bi");

    let gate_up_proj =
        QuantProjBindings::separate_f32(&gate_up_wq_buf, &gate_up_sc_buf, &gate_up_bi_buf);

    for &num_tokens in &[1usize, 6, 32] {
        let total_routes = num_tokens * TOP_K;
        let x_batch = seeded_f32_vec(num_tokens * HIDDEN_SIZE, 8000 + (num_tokens as u64), 0.5);
        let selected_indices = build_high_collision_routing(num_tokens);
        let (expected_unique, expected_offsets, _expected_slots) =
            moe_build_expert_buckets_cpu(&selected_indices, NUM_EXPERTS);
        let u_count = expected_unique.len();

        if num_tokens == 6 {
            assert_eq!(
                u_count, 10,
                "T=6 forced high-collision routing must collapse 36 routes into U=10 unique experts"
            );
        }

        // Compute 3-pass baseline (gate + up + silu_and_mul) per token
        let mut baseline_inter = vec![0.0f32; total_routes * INTERMEDIATE_SIZE];
        for t in 0..num_tokens {
            let x_tok = &x_batch[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE];
            let idx_tok = &selected_indices[t * TOP_K..(t + 1) * TOP_K];
            let mut gate_tok = vec![0.0f32; TOP_K * INTERMEDIATE_SIZE];
            let mut up_tok = vec![0.0f32; TOP_K * INTERMEDIATE_SIZE];
            gather_qmv_cpu(&mut GatherQmvCpuInputs {
                x: x_tok,
                expert_indices: idx_tok,
                w_q: &gate_wq,
                scales: &gate_sc,
                biases: &gate_bi,
                out_features: INTERMEDIATE_SIZE,
                in_features: HIDDEN_SIZE,
                out: &mut gate_tok,
            })
            .expect("gather_qmv_cpu gate must succeed");
            gather_qmv_cpu(&mut GatherQmvCpuInputs {
                x: x_tok,
                expert_indices: idx_tok,
                w_q: &up_wq,
                scales: &up_sc,
                biases: &up_bi,
                out_features: INTERMEDIATE_SIZE,
                in_features: HIDDEN_SIZE,
                out: &mut up_tok,
            })
            .expect("gather_qmv_cpu up must succeed");
            let out_tok = &mut baseline_inter
                [t * TOP_K * INTERMEDIATE_SIZE..(t + 1) * TOP_K * INTERMEDIATE_SIZE];
            swiglu_cpu(&gate_tok, &up_tok, out_tok);
        }

        let max_signal = baseline_inter
            .iter()
            .fold(0.0f32, |acc, &v| acc.max(v.abs()));
        assert!(
            max_signal > MIN_SIGNAL_FLOOR,
            "T={num_tokens}: expected non-trivial SwiGLU signal, got {max_signal}"
        );

        let in_x_buf = ctx.storage::<f32>(x_batch.len()).expect("in_x_buf");
        in_x_buf.write(&x_batch).expect("write in_x");

        let sel_buf = ctx.storage::<u32>(selected_indices.len()).expect("sel_buf");
        sel_buf
            .write(&selected_indices)
            .expect("write selected_indices");

        let unique_buf = ctx.storage::<u32>(NUM_EXPERTS).expect("unique_buf");
        unique_buf
            .write(&vec![0u32; NUM_EXPERTS])
            .expect("clear unique_buf");

        let offsets_buf = ctx.storage::<u32>(NUM_EXPERTS + 1).expect("offsets_buf");
        offsets_buf
            .write(&vec![0u32; NUM_EXPERTS + 1])
            .expect("clear offsets_buf");

        let slots_buf = ctx.storage::<u32>(total_routes).expect("slots_buf");
        slots_buf
            .write(&vec![0u32; total_routes])
            .expect("clear slots_buf");

        let out_inter_buf = ctx
            .storage::<f32>(baseline_inter.len())
            .expect("out_inter_buf");
        out_inter_buf
            .write(&vec![0.0f32; baseline_inter.len()])
            .expect("clear out_inter_buf");

        let record_kernels = MoeDedupRecordKernels {
            build_buckets: dedup_kernels.build_buckets.as_ref(),
            gather_qmm_swiglu: dedup_kernels.gather_qmm_swiglu.as_ref(),
        };
        let bucket_bindings = MoeDedupBucketBindings {
            unique_experts: &unique_buf,
            bucket_offsets: &offsets_buf,
            token_slot_indices: &slots_buf,
            out_inter: &out_inter_buf,
        };

        let dedup_inputs = MoeDedupInputs {
            in_x: &in_x_buf,
            selected_indices: &sel_buf,
            num_tokens,
            num_unique_experts: u_count,
        };

        let mut cmd = CommandStream::recording(Arc::clone(&device)).expect("recording stream");
        moe.record_dedup_fused_swiglu(
            &mut cmd,
            &record_kernels,
            &dedup_inputs,
            gate_up_proj,
            &bucket_bindings,
        )
        .expect("record_dedup_fused_swiglu must succeed");
        cmd.submit_and_wait().expect("submit_and_wait must succeed");

        assert_eq!(
            cmd.dispatch_count_for("silu_and_mul"),
            0,
            "T={num_tokens}: fused gather_qmm_swiglu must execute with 0 silu_and_mul dispatches"
        );
        assert_eq!(
            cmd.dispatch_count_for("swiglu"),
            0,
            "T={num_tokens}: fused gather_qmm_swiglu must execute with 0 swiglu dispatches"
        );

        let col_tiles = INTERMEDIATE_SIZE;
        let unique_expert_workgroups_launched =
            cmd.workgroups_launched_for(ID_GATHER_QMM_SWIGLU.as_str());
        assert_eq!(
            unique_expert_workgroups_launched,
            u_count * col_tiles,
            "T={num_tokens}: unique_expert_workgroups_launched must equal U * col_tiles"
        );
        if num_tokens >= 6 {
            let uncompacted_wgs = total_routes * col_tiles;
            assert!(
                unique_expert_workgroups_launched * 100 < 35 * uncompacted_wgs,
                "T={num_tokens}: unique_expert_workgroups_launched ({unique_expert_workgroups_launched}) must be < 0.35 * T * top_k * col_tiles ({uncompacted_wgs})"
            );
        }

        let gpu_offsets = offsets_buf.read().expect("read offsets_buf");
        assert_eq!(
            &gpu_offsets[..=u_count],
            expected_offsets.as_slice(),
            "T={num_tokens}: GPU bucket_offsets must match CPU reference"
        );

        let gpu_inter = out_inter_buf.read().expect("read out_inter_buf");

        let mut max_abs_diff = 0.0f32;
        for (idx, (&g, &b)) in gpu_inter.iter().zip(baseline_inter.iter()).enumerate() {
            let diff = (g - b).abs();
            if diff > max_abs_diff {
                max_abs_diff = diff;
            }
            assert!(
                diff < MAX_ABS_TOLERANCE,
                "T={num_tokens} mismatch at index {idx} (route {} col {}): gpu={g}, baseline={b}, diff={diff}",
                idx.div_euclid(INTERMEDIATE_SIZE),
                idx % INTERMEDIATE_SIZE
            );
        }
        assert!(
            max_abs_diff < MAX_ABS_TOLERANCE,
            "T={num_tokens}: max_abs_diff={max_abs_diff} exceeded {MAX_ABS_TOLERANCE}"
        );
    }
}
