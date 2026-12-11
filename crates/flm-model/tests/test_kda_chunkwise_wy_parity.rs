// verification-level: V5
//! Chunkwise Parallel WY / UT Transform Kernel for KDA (`Qwen3.5-9B`) Prefill Verification (`L110.C.1`).
//!
//! Peak RSS budget: `< 48 MB` (single `KdaAttention` module with `num_heads = 16`, `head_dim = 128`).
#![cfg(test)]

use std::sync::Arc;

use flm_model::modules::{
    kda::{
        KdaAttention, KdaConvState, KdaCpuWeights, KdaPrefillBindings, KdaPrefillKernels,
        KdaProjections, KdaRecurrentState,
    },
    linear::QuantLinear,
    norm::RmsNorm,
};
use flm_ops::kernels::kda::{
    ID_KDA_CHUNKWISE_WY, ID_KDA_RECURRENT_STEP_KERNEL, KdaChunkInputs,
    compile_kda_chunkwise_wy_kernel_with_chunk_size, compile_kda_recurrent_step_batch_kernel,
    kda_chunk_cpu,
};
use gpu_compute::{CommandStream, ComputeDevice, vulkan::Context};

const HIDDEN_SIZE: usize = 512;
const NUM_HEADS: usize = 16;
const HEAD_DIM: usize = 128;
const PROJ_DIM: usize = NUM_HEADS * HEAD_DIM;
const CONV_KERNEL_SIZE: usize = 4;
const MAX_REL_TOLERANCE: f64 = 1.0e-4;
const MIN_SIGNAL_FLOOR: f32 = 1.0e-4;

fn seeded_f32_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed ^ 0xCAFE_BABE_DEAD_BEEF;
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
    let groups_per_row = in_features.div_euclid(32);
    let mut state = seed ^ 0x1234_5678_9ABC_DEF0;
    let mut w_q = Vec::with_capacity(out_features * words_per_row);
    for _ in 0..(out_features * words_per_row) {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        w_q.push(u32::try_from(state >> 32).expect("top 32 bits fit in u32"));
    }
    let scales_f32 = seeded_f32_vec(out_features * groups_per_row, seed.wrapping_add(13), 0.025);
    let biases_f32 = seeded_f32_vec(out_features * groups_per_row, seed.wrapping_add(29), 0.003);
    let scales = scales_f32.into_iter().map(half::bf16::from_f32).collect();
    let biases = biases_f32.into_iter().map(half::bf16::from_f32).collect();
    QuantLinear::new(in_features, out_features, 32, w_q, scales, biases)
}

fn build_seeded_kda_attention(seed: u64) -> KdaAttention {
    let projections = KdaProjections {
        q_proj: seeded_quant_linear(HIDDEN_SIZE, PROJ_DIM, seed.wrapping_add(1)),
        k_proj: seeded_quant_linear(HIDDEN_SIZE, PROJ_DIM, seed.wrapping_add(2)),
        v_proj: seeded_quant_linear(HIDDEN_SIZE, PROJ_DIM, seed.wrapping_add(3)),
        f_proj: seeded_quant_linear(HIDDEN_SIZE, PROJ_DIM, seed.wrapping_add(4)),
        b_proj: seeded_quant_linear(HIDDEN_SIZE, NUM_HEADS, seed.wrapping_add(5)),
        g_proj: seeded_quant_linear(HIDDEN_SIZE, PROJ_DIM, seed.wrapping_add(6)),
        o_proj: seeded_quant_linear(PROJ_DIM, HIDDEN_SIZE, seed.wrapping_add(7)),
    };
    let weights = KdaCpuWeights {
        q_conv_weight: seeded_f32_vec(PROJ_DIM * CONV_KERNEL_SIZE, seed.wrapping_add(11), 0.3),
        k_conv_weight: seeded_f32_vec(PROJ_DIM * CONV_KERNEL_SIZE, seed.wrapping_add(12), 0.3),
        v_conv_weight: seeded_f32_vec(PROJ_DIM * CONV_KERNEL_SIZE, seed.wrapping_add(13), 0.3),
        a_log: seeded_f32_vec(NUM_HEADS, seed.wrapping_add(14), 0.5),
        dt_bias: seeded_f32_vec(PROJ_DIM, seed.wrapping_add(15), 0.2),
        o_norm: RmsNorm::new(
            HEAD_DIM,
            1e-6,
            seeded_f32_vec(HEAD_DIM, seed.wrapping_add(16), 1.0),
        ),
    };
    KdaAttention::new(projections, weights).with_qwen_mode(true)
}

fn l2_relative_error(actual: &[f32], reference: &[f32]) -> f64 {
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&a, &r) in actual.iter().zip(reference.iter()) {
        let d = f64::from(a) - f64::from(r);
        diff_sq += d * d;
        ref_sq += f64::from(r) * f64::from(r);
    }
    diff_sq.sqrt() / ref_sq.sqrt().max(1.0e-12)
}

#[test]
fn test_kda_chunkwise_wy_output_and_final_state_parity() {
    let ctx = Arc::new(Context::new().expect("Vulkan GPU context must initialize for L110.C.1"));
    let device: Arc<dyn ComputeDevice> = ctx.clone();

    let wy_kernel_64 = compile_kda_chunkwise_wy_kernel_with_chunk_size(device.as_ref(), 64)
        .expect("kda_chunkwise_wy (chunk_size=64) must compile on Vulkan");
    let wy_kernel_32 = compile_kda_chunkwise_wy_kernel_with_chunk_size(device.as_ref(), 32)
        .expect("kda_chunkwise_wy (chunk_size=32) must compile on Vulkan");
    let rec_step_kernel = compile_kda_recurrent_step_batch_kernel(device.as_ref())
        .expect("kda_recurrent_step_kernel must compile on Vulkan");

    let kda = build_seeded_kda_attention(2026_1103);

    for &num_tokens in &[64usize, 128, 195] {
        let x_batch = seeded_f32_vec(num_tokens * HIDDEN_SIZE, 9000 + (num_tokens as u64), 0.6);

        // 1. CPU sequential token-by-token reference (forward token by token + next token T + 1)
        let mut seq_conv_q = KdaConvState::new();
        let mut seq_conv_k = KdaConvState::new();
        let mut seq_conv_v = KdaConvState::new();
        let mut seq_ssm = KdaRecurrentState::new();
        let mut seq_out_batch = vec![0.0f32; num_tokens * HIDDEN_SIZE];
        for t in 0..num_tokens {
            let x_tok = &x_batch[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE];
            let out_tok = &mut seq_out_batch[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE];
            kda.forward(
                x_tok,
                &mut seq_conv_q,
                &mut seq_conv_k,
                &mut seq_conv_v,
                &mut seq_ssm,
                out_tok,
            );
        }

        // 2. CPU forward_batch (chunkwise WY representation, chunk_size = 64)
        let mut wy_conv_q = KdaConvState::new();
        let mut wy_conv_k = KdaConvState::new();
        let mut wy_conv_v = KdaConvState::new();
        let mut wy_ssm = KdaRecurrentState::new();
        let mut wy_out_batch = vec![0.0f32; num_tokens * HIDDEN_SIZE];
        kda.forward_batch(
            &x_batch,
            num_tokens,
            (&mut wy_conv_q, &mut wy_conv_k, &mut wy_conv_v),
            &mut wy_ssm,
            &mut wy_out_batch,
        );

        let cpu_out_rel_err = l2_relative_error(&wy_out_batch, &seq_out_batch);
        let cpu_state_rel_err = l2_relative_error(&wy_ssm.state, &seq_ssm.state);
        assert!(
            cpu_out_rel_err < MAX_REL_TOLERANCE,
            "T={num_tokens} CPU forward_batch output rel_err={cpu_out_rel_err} >= {MAX_REL_TOLERANCE}"
        );
        assert!(
            cpu_state_rel_err < MAX_REL_TOLERANCE,
            "T={num_tokens} CPU forward_batch final state S_T rel_err={cpu_state_rel_err} >= {MAX_REL_TOLERANCE}"
        );

        // Verify next decode step (T + 1) matches between sequential state and WY state
        let x_next = seeded_f32_vec(HIDDEN_SIZE, 12_345 + (num_tokens as u64), 0.6);
        let mut next_seq_out = vec![0.0f32; HIDDEN_SIZE];
        let mut next_wy_out = vec![0.0f32; HIDDEN_SIZE];
        kda.forward(
            &x_next,
            &mut seq_conv_q,
            &mut seq_conv_k,
            &mut seq_conv_v,
            &mut seq_ssm,
            &mut next_seq_out,
        );
        kda.forward(
            &x_next,
            &mut wy_conv_q,
            &mut wy_conv_k,
            &mut wy_conv_v,
            &mut wy_ssm,
            &mut next_wy_out,
        );
        let next_decode_rel_err = l2_relative_error(&next_wy_out, &next_seq_out);
        assert!(
            next_decode_rel_err < MAX_REL_TOLERANCE,
            "T={num_tokens} decode step T+1 rel_err={next_decode_rel_err} >= {MAX_REL_TOLERANCE}"
        );

        // 3. GPU record_prefill parity for both chunk_size = 64 and chunk_size = 32
        let mut prep_conv_q = KdaConvState::new();
        let mut prep_conv_k = KdaConvState::new();
        let mut prep_conv_v = KdaConvState::new();
        let (q_batch, k_batch, v_batch, decay_batch, beta_batch) = kda
            .prepare_prefill_qkv_decay_beta(
                &x_batch,
                num_tokens,
                (&mut prep_conv_q, &mut prep_conv_k, &mut prep_conv_v),
            );

        let mut ref_ssm_state = vec![0.0f32; NUM_HEADS * HEAD_DIM * HEAD_DIM];
        let mut ref_y_heads = vec![0.0f32; num_tokens * PROJ_DIM];
        kda_chunk_cpu(&mut KdaChunkInputs {
            q: &q_batch,
            k: &k_batch,
            v: &v_batch,
            decay: &decay_batch,
            beta: &beta_batch,
            state: &mut ref_ssm_state,
            seq_len: num_tokens,
            out: &mut ref_y_heads,
        });

        let max_signal = ref_y_heads.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        assert!(
            max_signal > MIN_SIGNAL_FLOOR,
            "T={num_tokens}: expected non-trivial KDA signal, got {max_signal}"
        );

        let q_buf = ctx.storage::<f32>(q_batch.len()).expect("q_buf");
        q_buf.write(&q_batch).expect("write q_buf");
        let k_buf = ctx.storage::<f32>(k_batch.len()).expect("k_buf");
        k_buf.write(&k_batch).expect("write k_buf");
        let v_buf = ctx.storage::<f32>(v_batch.len()).expect("v_buf");
        v_buf.write(&v_batch).expect("write v_buf");
        let decay_buf = ctx.storage::<f32>(decay_batch.len()).expect("decay_buf");
        decay_buf.write(&decay_batch).expect("write decay_buf");
        let beta_buf = ctx.storage::<f32>(beta_batch.len()).expect("beta_buf");
        beta_buf.write(&beta_batch).expect("write beta_buf");

        for (chunk_size, wy_kernel) in [
            (64usize, wy_kernel_64.as_ref()),
            (32usize, wy_kernel_32.as_ref()),
        ] {
            let state_buf = ctx.storage::<f32>(ref_ssm_state.len()).expect("state_buf");
            state_buf
                .write(&vec![0.0f32; ref_ssm_state.len()])
                .expect("zero state_buf");
            let out_y_buf = ctx.storage::<f32>(ref_y_heads.len()).expect("out_y_buf");
            out_y_buf
                .write(&vec![0.0f32; ref_y_heads.len()])
                .expect("zero out_y_buf");

            let prefill_kernels = KdaPrefillKernels {
                kda_chunkwise_wy: wy_kernel,
                kda_recurrent_step: rec_step_kernel.as_ref(),
            };
            let prefill_bindings = KdaPrefillBindings {
                q: &q_buf,
                k: &k_buf,
                v: &v_buf,
                decay: &decay_buf,
                beta: &beta_buf,
                state: &state_buf,
                out_y: &out_y_buf,
            };

            let mut cmd = CommandStream::recording(Arc::clone(&device)).expect("recording stream");
            kda.record_prefill(
                &mut cmd,
                &prefill_kernels,
                &prefill_bindings,
                num_tokens,
                chunk_size,
            )
            .expect("record_prefill must succeed");
            cmd.submit_and_wait().expect("submit_and_wait must succeed");

            if chunk_size == 64 {
                let rec_dispatches = cmd.dispatch_count_for(ID_KDA_RECURRENT_STEP_KERNEL.as_str());
                let wy_dispatches = cmd.dispatch_count_for(ID_KDA_CHUNKWISE_WY.as_str());
                assert!(
                    rec_dispatches <= 3,
                    "T={num_tokens}: expected kda_recurrent_step_kernel dispatches <= 3, got {rec_dispatches}"
                );
                assert_eq!(
                    rec_dispatches,
                    num_tokens % 64,
                    "T={num_tokens}: kda_recurrent_step_kernel must run only for the tail tokens"
                );
                assert_eq!(
                    wy_dispatches,
                    num_tokens.div_euclid(64),
                    "T={num_tokens}: kda_chunkwise_wy must run once per 64-token chunk"
                );
            }

            let gpu_y = out_y_buf.read().expect("read out_y_buf");
            let gpu_state = state_buf.read().expect("read state_buf");

            let gpu_out_rel_err = l2_relative_error(&gpu_y, &ref_y_heads);
            let gpu_state_rel_err = l2_relative_error(&gpu_state, &ref_ssm_state);
            assert!(
                gpu_out_rel_err < MAX_REL_TOLERANCE,
                "T={num_tokens} (chunk_size={chunk_size}) GPU output rel_err={gpu_out_rel_err} >= {MAX_REL_TOLERANCE}"
            );
            assert!(
                gpu_state_rel_err < MAX_REL_TOLERANCE,
                "T={num_tokens} (chunk_size={chunk_size}) GPU final state S_T rel_err={gpu_state_rel_err} >= {MAX_REL_TOLERANCE}"
            );
        }
    }
}
