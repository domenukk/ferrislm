// verification-level: V5
//! GPU Absorbed Multi-Token MLA Prefill (`1 < T < 170`) & Expanded Crossover Verification (`L110.B.1`).
//!
//! Peak RSS budget: `< 64 MB` (single `MlaAttention` layer + `[682, 4096]` f32 GPU scratch).
#![cfg(test)]

use std::sync::Arc;

use flm_model::modules::{
    ProjBindings, QuantProjBindings,
    linear::QuantLinear,
    mla::{
        MlaAttention, MlaNormBindings, MlaPrefillKernels, MlaProjBindings, MlaProjections,
        MlaRecordBindings, MlaRecordKernels, MlaScratchBindings,
    },
    norm::RmsNorm,
};
use flm_ops::{
    kernels::mla::{
        compile_mla_prefill_absorbed_kernels_for_spec, mla_prefill_expanded_with_past_spec_cpu,
    },
    registry::KernelRegistry,
};
use gpu_compute::{CommandStream, ComputeDevice, vulkan::Context};

const HIDDEN_SIZE: usize = 128;
const Q_LORA_RANK: usize = 32;
const KV_LORA_RANK: usize = 64;
const NUM_HEADS: usize = 4;
const QK_NOPE_HEAD_DIM: usize = 32;
const QK_ROPE_HEAD_DIM: usize = 16;
const QK_HEAD_DIM: usize = QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM;
const V_HEAD_DIM: usize = 32;
const LATENT_CACHE_DIM: usize = KV_LORA_RANK + QK_ROPE_HEAD_DIM;
const TOTAL_EXPANDED_DIM: usize = NUM_HEADS * (QK_NOPE_HEAD_DIM + V_HEAD_DIM);
const PAST_LEN: usize = 16;
const MAX_TOLERANCE: f32 = 1.0e-4;
const MIN_SIGNAL_FLOOR: f32 = 1.0e-4;
const OUTLIER_SCALE: f32 = 1.0e6;

fn test_mla_spec() -> flm_common::MlaSpec {
    flm_common::MlaSpec {
        q_lora_rank: Q_LORA_RANK,
        kv_lora_rank: KV_LORA_RANK,
        qk_nope_head_dim: QK_NOPE_HEAD_DIM,
        qk_rope_head_dim: QK_ROPE_HEAD_DIM,
        v_head_dim: V_HEAD_DIM,
        num_heads: flm_common::HeadCount(NUM_HEADS),
    }
}

fn seeded_f32_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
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
    let mut state = seed ^ 0xD1B5_4A32_D192_ED03;
    let mut w_q = Vec::with_capacity(out_features * words_per_row);
    for _ in 0..(out_features * words_per_row) {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        w_q.push(u32::try_from(state >> 32).expect("top 32 bits fit in u32"));
    }
    let scales_f32 = seeded_f32_vec(out_features * groups_per_row, seed.wrapping_add(11), 0.02);
    let biases_f32 = seeded_f32_vec(out_features * groups_per_row, seed.wrapping_add(23), 0.005);
    let scales: Vec<half::bf16> = scales_f32.into_iter().map(half::bf16::from_f32).collect();
    let biases: Vec<half::bf16> = biases_f32.into_iter().map(half::bf16::from_f32).collect();
    QuantLinear::new(in_features, out_features, 32, w_q, scales, biases)
}

fn build_seeded_mla_module(seed: u64) -> MlaAttention {
    let q_out_dim = NUM_HEADS * QK_HEAD_DIM;
    let kv_b_dim = NUM_HEADS * (QK_NOPE_HEAD_DIM + V_HEAD_DIM);
    let v_full_dim = NUM_HEADS * V_HEAD_DIM;

    let projs = MlaProjections {
        q_a_proj: seeded_quant_linear(HIDDEN_SIZE, Q_LORA_RANK, seed.wrapping_add(1)),
        q_a_layernorm: RmsNorm::new(
            Q_LORA_RANK,
            1e-6,
            seeded_f32_vec(Q_LORA_RANK, seed.wrapping_add(2), 1.0),
        ),
        q_b_proj: seeded_quant_linear(Q_LORA_RANK, q_out_dim, seed.wrapping_add(3)),
        kv_a_proj_with_mqa: seeded_quant_linear(
            HIDDEN_SIZE,
            LATENT_CACHE_DIM,
            seed.wrapping_add(4),
        ),
        kv_a_layernorm: RmsNorm::new(
            KV_LORA_RANK,
            1e-6,
            seeded_f32_vec(KV_LORA_RANK, seed.wrapping_add(5), 1.0),
        ),
        kv_b_proj: seeded_quant_linear(KV_LORA_RANK, kv_b_dim, seed.wrapping_add(6)),
        g_proj: None,
        dense: seeded_quant_linear(v_full_dim, HIDDEN_SIZE, seed.wrapping_add(7)),
    };
    MlaAttention::from_spec(projs, &test_mla_spec(), flm_ops::kernels::rope::ROPE_THETA)
}

#[test]
fn test_mla_gpu_absorbed_prefill_vs_expanded_crossover() {
    let ctx = Arc::new(Context::new().expect("Vulkan GPU context must initialize for L110.B.1"));
    let device: Arc<dyn ComputeDevice> = ctx.clone();
    let reg = KernelRegistry::new(Arc::clone(&device)).expect("KernelRegistry must initialize");
    let spec = test_mla_spec();
    let prefill_kernels = compile_mla_prefill_absorbed_kernels_for_spec(device.as_ref(), &spec)
        .expect("mla_prefill_absorbed kernels must compile on Vulkan");

    let mla = build_seeded_mla_module(2026_0923);
    let kv_b_dense = mla.dequantized_kv_b_proj();

    let past_embeddings = seeded_f32_vec(PAST_LEN * HIDDEN_SIZE, 1001, 0.5);
    let (_past_q, past_kv_compressed) = mla.project_prefill_q_and_kv(&past_embeddings, 0, PAST_LEN);

    let dummy_buf = ctx.storage::<f32>(16).expect("dummy_buf");
    let dummy_u32 = ctx.storage::<u32>(16).expect("dummy_u32");
    let kv_b_weights_buf = ctx.storage::<f32>(kv_b_dense.len()).expect("kv_b_weights");
    kv_b_weights_buf
        .write(&kv_b_dense)
        .expect("write kv_b_weights");

    let dummy_qproj = QuantProjBindings::separate_f32(&dummy_u32, &dummy_buf, &dummy_buf);

    for &num_tokens in &[2usize, 6, 32, 169, 170] {
        let total_seq = PAST_LEN + num_tokens;
        let chunk_embeddings =
            seeded_f32_vec(num_tokens * HIDDEN_SIZE, 5000 + (num_tokens as u64), 0.5);
        let (q_batch, chunk_kv_compressed) =
            mla.project_prefill_q_and_kv(&chunk_embeddings, PAST_LEN, num_tokens);

        let mut full_kv_cache = Vec::with_capacity(total_seq * LATENT_CACHE_DIM);
        full_kv_cache.extend_from_slice(&past_kv_compressed);
        full_kv_cache.extend_from_slice(&chunk_kv_compressed);

        let mut expected_out = vec![0.0f32; num_tokens * NUM_HEADS * V_HEAD_DIM];
        mla_prefill_expanded_with_past_spec_cpu(
            &spec,
            &q_batch,
            &full_kv_cache,
            &kv_b_dense,
            PAST_LEN,
            num_tokens,
            &mut expected_out,
        );

        let max_signal = expected_out.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        assert!(
            max_signal > MIN_SIGNAL_FLOOR,
            "T={num_tokens}: expected non-trivial MLA signal, got max_abs={max_signal}"
        );

        let q_full_buf = ctx.storage::<f32>(q_batch.len()).expect("q_full_buf");
        q_full_buf.write(&q_batch).expect("write q_batch");

        let kv_cache_buf = ctx
            .storage::<f32>(full_kv_cache.len())
            .expect("kv_cache_buf");
        kv_cache_buf
            .write(&full_kv_cache)
            .expect("write full_kv_cache");

        let attn_out_buf = ctx
            .storage::<f32>(expected_out.len())
            .expect("attn_out_buf");
        attn_out_buf
            .write(&vec![0.0f32; expected_out.len()])
            .expect("zero attn_out_buf");

        let expanded_kv_buf = ctx
            .storage::<f32>(total_seq * TOTAL_EXPANDED_DIM)
            .expect("expanded_kv_buf");

        let mut kernels = MlaRecordKernels::from(&reg);
        kernels.prefill_absorbed = Some(MlaPrefillKernels {
            prefill_absorbed: prefill_kernels.prefill_absorbed.as_ref(),
            kv_b_proj: prefill_kernels.kv_b_proj.as_ref(),
            prefill_expanded: prefill_kernels.prefill_expanded.as_ref(),
        });

        let bindings = MlaRecordBindings {
            in_x: &dummy_buf,
            out_y: &dummy_buf,
            proj: MlaProjBindings {
                q_a: dummy_qproj,
                q_b: ProjBindings::base(dummy_qproj),
                kv_a: dummy_qproj,
                dense: ProjBindings::base(dummy_qproj),
                head_gate: None,
            },
            norms: MlaNormBindings {
                q_a: &dummy_buf,
                kv_a: &dummy_buf,
            },
            scratch: MlaScratchBindings {
                q_a: &dummy_buf,
                q_normed: &dummy_buf,
                q_full: &q_full_buf,
                kv_a: &dummy_buf,
                attn_out: &attn_out_buf,
                splitk: None,
                expanded_kv: Some(&expanded_kv_buf),
            },
            kv_cache: &kv_cache_buf,
            kv_b_weights: Some(&kv_b_weights_buf),
            lora_scratch: None,
        };

        let mut cmd = CommandStream::recording(Arc::clone(&device)).expect("recording stream");
        mla.record_prefill(&mut cmd, &kernels, &bindings, PAST_LEN, num_tokens)
            .expect("record_prefill must succeed");
        cmd.submit_and_wait().expect("submit_and_wait must succeed");

        let kv_b_dispatches = match cmd.shader_histogram().get("kv_b_proj") {
            Some(&val) => val,
            None => 0,
        };
        if num_tokens <= 169 {
            assert_eq!(
                kv_b_dispatches, 0,
                "T={num_tokens} (< 170) must execute absorbed path with 0 kv_b_proj dispatches"
            );
            assert_eq!(
                cmd.dispatch_count_for("mla_prefill_absorbed"),
                1,
                "T={num_tokens} must dispatch mla_prefill_absorbed once"
            );
        } else {
            assert_eq!(
                kv_b_dispatches, 1,
                "T={num_tokens} (>= 170) must execute expanded path with 1 kv_b_proj dispatch"
            );
            assert_eq!(
                cmd.dispatch_count_for("mla_prefill_expanded"),
                1,
                "T={num_tokens} must dispatch mla_prefill_expanded once"
            );
        }

        let gpu_out = attn_out_buf.read().expect("read gpu_out");

        let mut max_abs_diff = 0.0f32;
        for (&g, &e) in gpu_out.iter().zip(expected_out.iter()) {
            max_abs_diff = max_abs_diff.max((g - e).abs());
        }

        assert!(
            max_abs_diff < MAX_TOLERANCE,
            "T={num_tokens}: max_abs_diff={max_abs_diff} exceeded {MAX_TOLERANCE}"
        );
    }
}

#[test]
fn test_mla_gpu_absorbed_prefill_causal_mask_invariance() {
    let ctx = Arc::new(Context::new().expect("Vulkan GPU context must initialize for L110.B.1"));
    let device: Arc<dyn ComputeDevice> = ctx.clone();
    let reg = KernelRegistry::new(Arc::clone(&device)).expect("KernelRegistry must initialize");
    let prefill_kernels =
        compile_mla_prefill_absorbed_kernels_for_spec(device.as_ref(), &test_mla_spec())
            .expect("mla_prefill_absorbed kernels must compile on Vulkan");

    let mla = build_seeded_mla_module(9988_7766);
    let kv_b_dense = mla.dequantized_kv_b_proj();

    let past_len = 16usize;
    let t_prefix = 6usize;
    let t_full = t_prefix + 1;

    let past_embeddings = seeded_f32_vec(past_len * HIDDEN_SIZE, 3101, 0.5);
    let (_past_q, past_kv_compressed) = mla.project_prefill_q_and_kv(&past_embeddings, 0, past_len);

    let base_chunk = seeded_f32_vec(t_prefix * HIDDEN_SIZE, 4202, 0.5);
    let mut outlier_chunk = base_chunk.clone();
    let outlier_tail = seeded_f32_vec(HIDDEN_SIZE, 7777, OUTLIER_SCALE);
    outlier_chunk.extend_from_slice(&outlier_tail);

    let dummy_buf = ctx.storage::<f32>(16).expect("dummy_buf");
    let dummy_u32 = ctx.storage::<u32>(16).expect("dummy_u32");
    let kv_b_weights_buf = ctx.storage::<f32>(kv_b_dense.len()).expect("kv_b_weights");
    kv_b_weights_buf
        .write(&kv_b_dense)
        .expect("write kv_b_weights");
    let dummy_qproj = QuantProjBindings::separate_f32(&dummy_u32, &dummy_buf, &dummy_buf);

    let run_gpu_prefill = |chunk_emb: &[f32], num_tok: usize| -> Vec<f32> {
        let (q_batch, chunk_kv) = mla.project_prefill_q_and_kv(chunk_emb, past_len, num_tok);
        let mut full_kv = Vec::with_capacity((past_len + num_tok) * LATENT_CACHE_DIM);
        full_kv.extend_from_slice(&past_kv_compressed);
        full_kv.extend_from_slice(&chunk_kv);

        let q_buf = ctx.storage::<f32>(q_batch.len()).expect("q_buf");
        q_buf.write(&q_batch).expect("write q_buf");
        let kv_buf = ctx.storage::<f32>(full_kv.len()).expect("kv_buf");
        kv_buf.write(&full_kv).expect("write kv_buf");
        let out_len = num_tok * NUM_HEADS * V_HEAD_DIM;
        let out_buf = ctx.storage::<f32>(out_len).expect("out_buf");
        out_buf.write(&vec![0.0f32; out_len]).expect("zero out_buf");

        let mut kernels = MlaRecordKernels::from(&reg);
        kernels.prefill_absorbed = Some(MlaPrefillKernels {
            prefill_absorbed: prefill_kernels.prefill_absorbed.as_ref(),
            kv_b_proj: prefill_kernels.kv_b_proj.as_ref(),
            prefill_expanded: prefill_kernels.prefill_expanded.as_ref(),
        });
        let bindings = MlaRecordBindings {
            in_x: &dummy_buf,
            out_y: &dummy_buf,
            proj: MlaProjBindings {
                q_a: dummy_qproj,
                q_b: ProjBindings::base(dummy_qproj),
                kv_a: dummy_qproj,
                dense: ProjBindings::base(dummy_qproj),
                head_gate: None,
            },
            norms: MlaNormBindings {
                q_a: &dummy_buf,
                kv_a: &dummy_buf,
            },
            scratch: MlaScratchBindings {
                q_a: &dummy_buf,
                q_normed: &dummy_buf,
                q_full: &q_buf,
                kv_a: &dummy_buf,
                attn_out: &out_buf,
                splitk: None,
                expanded_kv: None,
            },
            kv_cache: &kv_buf,
            kv_b_weights: Some(&kv_b_weights_buf),
            lora_scratch: None,
        };
        let mut cmd = CommandStream::recording(Arc::clone(&device)).expect("recording stream");
        mla.record_prefill(&mut cmd, &kernels, &bindings, past_len, num_tok)
            .expect("record_prefill");
        cmd.submit_and_wait().expect("submit_and_wait");
        out_buf.read().expect("read out_buf")
    };

    let out_prefix = run_gpu_prefill(&base_chunk, t_prefix);
    let out_with_outlier = run_gpu_prefill(&outlier_chunk, t_full);

    let row_stride = NUM_HEADS * V_HEAD_DIM;
    for row in 0..t_prefix {
        let slice_prefix = &out_prefix[row * row_stride..(row + 1) * row_stride];
        let slice_outlier = &out_with_outlier[row * row_stride..(row + 1) * row_stride];
        for (col, (&a, &b)) in slice_prefix.iter().zip(slice_outlier.iter()).enumerate() {
            let diff = (a - b).abs();
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "Causal violation at query row {row}, col {col}: prefix={a}, with_outlier={b}, diff={diff}"
            );
        }
    }
}
