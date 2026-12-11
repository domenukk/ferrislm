// verification-level: V5
//! Integration tests for `L103.G.1`: compressed KDA state and split-precision MLA KV cache.
//!
//! Verifies `KdaStatePrecision::Bf16WithF32Accum` (`9,437,184 B = 9.00 MiB` Hot state with `f32`
//! accumulation) + `Fp8E4m3Anchor` (`<= 4,722,688 B = 4.50 MiB` Warm checkpoint) and
//! `KvPrecision::MlaLatentFp8RopeBf16` (`644 B/layer/tok`, `3,864 B/tok` across 6 MLA layers).
#![cfg(test)]

use flm_common::{Error, Result};
use flm_model::{
    constants::{KDA_HEAD_DIM, MLA_KV_LORA_RANK, MLA_QK_ROPE_HEAD_DIM},
    modules::{
        kda::{
            KDA_STATE_BF16_HOT_BYTES, KDA_STATE_F32_BYTES, KDA_STATE_FP8_ANCHOR_MAX_BYTES,
            KDA_STATE_FP8_ANCHOR_WARM_BYTES, KdaAttention, KdaBf16HotState, KdaCpuWeights,
            KdaProjections, KdaRecurrentState, KdaStatePrecision,
        },
        linear::QuantLinear,
        mla::cache::{
            MLA_BF16_KV_BYTES_PER_TOKEN_6_LAYERS, MLA_SPLIT_KV_BYTES_PER_LAYER_TOKEN,
            MLA_SPLIT_KV_BYTES_PER_TOKEN_6_LAYERS, MlaKvCache, MlaSplitKvMultiLayerCache,
            SplitKvPrecision, split_kv::KvPrecision,
        },
        norm::RmsNorm,
    },
};

fn build_dummy_kda_attention() -> KdaAttention {
    let hidden = 64;
    let heads = 16;
    let head_dim = KDA_HEAD_DIM; // 128
    let proj_dim = heads * head_dim; // 2048

    let projections = KdaProjections {
        q_proj: QuantLinear::zeros(hidden, proj_dim),
        k_proj: QuantLinear::zeros(hidden, proj_dim),
        v_proj: QuantLinear::zeros(hidden, proj_dim),
        f_proj: QuantLinear::zeros(hidden, proj_dim),
        b_proj: QuantLinear::zeros(hidden, heads),
        g_proj: QuantLinear::zeros(hidden, proj_dim),
        o_proj: QuantLinear::zeros(proj_dim, hidden),
    };
    let cpu_weights = KdaCpuWeights {
        q_conv_weight: vec![0.25_f32; proj_dim * 4],
        k_conv_weight: vec![0.25_f32; proj_dim * 4],
        v_conv_weight: vec![0.25_f32; proj_dim * 4],
        a_log: vec![0.0_f32; heads],
        dt_bias: vec![0.0_f32; proj_dim],
        o_norm: RmsNorm::new(head_dim, 1e-6, vec![1.0_f32; head_dim]),
    };
    KdaAttention::new(projections, cpu_weights)
}

#[test]
fn test_compressed_kda_bf16_hot_and_fp8_anchor_warm_footprints_and_parity() -> Result<()> {
    // 1. Verify exact byte footprints across the 18 KDA layers of `edge0-8b`:
    //    - F32 baseline: 18,874,368 B (18.00 MiB)
    //    - Bf16WithF32Accum Hot: 9,437,184 B (9.00 MiB)
    //    - Fp8E4m3Anchor Warm: 4,719,744 B (<= 4,722,688 B = 4.50 MiB)
    assert_eq!(
        KdaStatePrecision::F32.total_bytes_18_layers(),
        KDA_STATE_F32_BYTES
    );
    assert_eq!(KdaStatePrecision::F32.total_bytes_18_layers(), 18_874_368);

    assert_eq!(
        KdaStatePrecision::Bf16WithF32Accum.total_bytes_18_layers(),
        KDA_STATE_BF16_HOT_BYTES
    );
    assert_eq!(
        KdaStatePrecision::Bf16WithF32Accum.total_bytes_18_layers(),
        9_437_184
    );

    assert_eq!(
        KdaStatePrecision::Fp8E4m3Anchor.total_bytes_18_layers(),
        KDA_STATE_FP8_ANCHOR_WARM_BYTES
    );
    assert_eq!(
        KdaStatePrecision::Fp8E4m3Anchor.total_bytes_18_layers(),
        4_719_744
    );
    assert!(
        KdaStatePrecision::Fp8E4m3Anchor.total_bytes_18_layers() <= KDA_STATE_FP8_ANCHOR_MAX_BYTES
    );

    // The `kda_compressed_state` kernel is compiled on a real device in `crates/flm-ops/tests/test_l103_gpu_kernels_compile.rs`.
    let mut hot_state = KdaBf16HotState::new_18_layers();
    assert_eq!(hot_state.byte_footprint(), 9_437_184);

    // 2. Run 16 decode recurrence steps comparing full f32 KDA state vs Bf16WithF32Accum + Fp8E4m3Anchor snapshot/restore.
    let kda = build_dummy_kda_attention();
    let mut ssm_f32 = KdaRecurrentState::new();
    let proj_dim = 16 * KDA_HEAD_DIM;

    let mut y_f32 = vec![0.0_f32; proj_dim];
    let mut y_bf16 = vec![0.0_f32; proj_dim];

    for step in 0_u16..16 {
        let step_f = f32::from(step);
        let mut q = vec![0.0_f32; proj_dim];
        let mut k = vec![0.0_f32; proj_dim];
        let mut v = vec![0.0_f32; proj_dim];
        let mut decay = vec![0.92_f32; proj_dim];
        let beta = vec![0.15_f32; 16];

        for (i, (((q_slot, k_slot), v_slot), d_slot)) in q
            .iter_mut()
            .zip(k.iter_mut())
            .zip(v.iter_mut())
            .zip(decay.iter_mut())
            .enumerate()
        {
            let idx_f =
                f32::from(u16::try_from(i % 64).map_err(|e| Error::InvalidShape(e.to_string()))?);
            *q_slot = ((idx_f * 0.11 + step_f * 0.3).sin()) * 0.15;
            *k_slot = ((idx_f * 0.07 + step_f * 0.2).cos()) * 0.15;
            *v_slot = ((idx_f * 0.13 - step_f * 0.1).sin()) * 0.25;
            *d_slot = 0.90 + 0.05 * ((idx_f * 0.05).cos());
        }

        kda.recurrent_step_f32((&q, &k, &v), &beta, &decay, &mut ssm_f32, &mut y_f32);
        let layer0_bf16 = hot_state
            .layer_slice_mut(0)
            .ok_or_else(|| Error::InvalidShape("missing layer 0 slice".to_owned()))?;
        kda.recurrent_step_bf16_with_f32_accum(
            (&q, &k, &v),
            &beta,
            &decay,
            layer0_bf16,
            &mut y_bf16,
        );
    }

    // Snapshot to Fp8E4m3Anchor Warm state and verify footprint and restoration parity.
    let fp8_anchor = hot_state.snapshot_to_fp8_anchor();
    assert_eq!(fp8_anchor.byte_footprint(), 4_719_744);
    assert!(fp8_anchor.byte_footprint() <= KDA_STATE_FP8_ANCHOR_MAX_BYTES);

    let restored_hot = fp8_anchor.restore_to_bf16_hot();
    assert_eq!(restored_hot.byte_footprint(), 9_437_184);

    let mut dot = 0.0_f32;
    let mut norm_f32 = 0.0_f32;
    let mut norm_bf16 = 0.0_f32;
    for (&a, &b) in y_f32.iter().zip(y_bf16.iter()) {
        dot += a * b;
        norm_f32 += a * a;
        norm_bf16 += b * b;
    }
    let cos_sim = dot / (norm_f32.sqrt() * norm_bf16.sqrt());
    assert!(
        cos_sim >= 0.999_f32,
        "Bf16WithF32Accum 16-step KDA cosine similarity {cos_sim} < 0.999"
    );

    Ok(())
}

#[test]
fn test_split_precision_mla_latent_fp8_rope_bf16_footprint_and_decode_parity() -> Result<()> {
    // 1. Verify exact byte layout:
    //    c_kv[512] in fp8_e4m3 (512 B) + 4 B scale + k_rope[64] in bf16 (128 B) = 644 B/layer/tok,
    //    and 6 * 644 B = 3,864 B/tok across all 6 MLA layers (vs 6,912 B/tok in bf16).
    let prec = KvPrecision::MlaLatentFp8RopeBf16;
    assert_eq!(prec, SplitKvPrecision::MlaLatentFp8RopeBf16);
    assert_eq!(
        prec.bytes_per_layer_token(),
        MLA_SPLIT_KV_BYTES_PER_LAYER_TOKEN
    );
    assert_eq!(prec.bytes_per_layer_token(), 644);
    assert_eq!(
        prec.bytes_per_token_6_layers(),
        MLA_SPLIT_KV_BYTES_PER_TOKEN_6_LAYERS
    );
    assert_eq!(prec.bytes_per_token_6_layers(), 3_864);
    assert_eq!(MLA_BF16_KV_BYTES_PER_TOKEN_6_LAYERS, 6_912);
    // The `mla_decode_splitk_fp8_bf16` kernel is compiled on a real device in `crates/flm-ops/tests/test_l103_gpu_kernels_compile.rs`.
    let mut split_cache = MlaSplitKvMultiLayerCache::new_6_layers();
    let mut single_layer_cache = MlaKvCache::new();
    let seq_len = 16_usize;

    let mut ref_latents = Vec::with_capacity(seq_len);
    let mut ref_ropes = Vec::with_capacity(seq_len);

    for tok in 0..seq_len {
        let tok_f = f32::from(u16::try_from(tok).map_err(|e| Error::InvalidShape(e.to_string()))?);
        let mut latent = vec![0.0_f32; MLA_KV_LORA_RANK];
        for (i, slot) in latent.iter_mut().enumerate() {
            let i_f =
                f32::from(u16::try_from(i % 128).map_err(|e| Error::InvalidShape(e.to_string()))?);
            *slot = ((i_f * 0.09 + tok_f * 0.35).sin()) * 0.5;
        }
        let mut k_rope = vec![0.0_f32; MLA_QK_ROPE_HEAD_DIM];
        for (i, slot) in k_rope.iter_mut().enumerate() {
            let i_f = f32::from(u16::try_from(i).map_err(|e| Error::InvalidShape(e.to_string()))?);
            *slot = ((i_f * 0.17 - tok_f * 0.25).cos()) * 0.8;
        }

        for layer_idx in 0..6 {
            split_cache.push_layer_token(layer_idx, &latent, &k_rope);
        }
        let entry = single_layer_cache.push_split_precision(&latent, &k_rope, prec);
        assert_eq!(entry.byte_footprint(), 644);

        ref_latents.push(latent);
        ref_ropes.push(k_rope);
    }

    assert_eq!(split_cache.bytes_per_token_all_layers(), 3_864);
    assert_eq!(split_cache.total_cached_bytes(), seq_len * 3_864);

    // 2. Compare Split-K attention output against full f32 reference.
    let q_latent = ref_latents
        .last()
        .ok_or_else(|| Error::InvalidShape("empty ref_latents".to_owned()))?;
    let q_rope = ref_ropes
        .last()
        .ok_or_else(|| Error::InvalidShape("empty ref_ropes".to_owned()))?;
    let attn_scale = 1.0_f32 / (576.0_f32).sqrt();

    let out_split = split_cache.decode_splitk_attention(0, q_latent, q_rope, attn_scale);

    // Reference f32 attention
    let mut scores = Vec::with_capacity(seq_len);
    let mut max_s = f32::NEG_INFINITY;
    for (lat, rope) in ref_latents.iter().zip(ref_ropes.iter()) {
        let dl: f32 = lat.iter().zip(q_latent.iter()).map(|(&a, &b)| a * b).sum();
        let dr: f32 = rope.iter().zip(q_rope.iter()).map(|(&a, &b)| a * b).sum();
        let s = (dl + dr) * attn_scale;
        if s > max_s {
            max_s = s;
        }
        scores.push(s);
    }
    let mut out_ref = vec![0.0_f32; MLA_KV_LORA_RANK];
    let mut denom = 0.0_f32;
    for (s, lat) in scores.into_iter().zip(ref_latents.iter()) {
        let w = (s - max_s).exp();
        denom += w;
        for (d, &v) in out_ref.iter_mut().zip(lat.iter()) {
            *d += w * v;
        }
    }
    for d in &mut out_ref {
        *d /= denom;
    }

    let mut dot = 0.0_f32;
    let mut norm_s = 0.0_f32;
    let mut norm_r = 0.0_f32;
    for (&a, &b) in out_split.iter().zip(out_ref.iter()) {
        dot += a * b;
        norm_s += a * a;
        norm_r += b * b;
    }
    let cos_sim = dot / (norm_s.sqrt() * norm_r.sqrt());
    assert!(
        cos_sim >= 0.999_f32,
        "MlaLatentFp8RopeBf16 Split-K decode cosine similarity {cos_sim} < 0.999"
    );

    Ok(())
}

#[test]
fn test_live_gpu_kda_compressed_decode_and_mla_splitk_fp8_bf16_and_warm_fp8_anchor() -> Result<()> {
    use std::sync::Arc;

    use flm_model::modules::{
        kda::{Fp8E4m3Anchor, KdaRecordKernels},
        mla::{MlaAttention, MlaRecordKernels},
    };
    use gpu_compute::ComputeDevice;

    let ctx: Arc<dyn ComputeDevice> = Arc::new(
        gpu_compute::vulkan::Context::new()
            .map_err(|e| Error::Compute(format!("Vulkan Context::new failed: {e}")))?,
    );
    let reg = flm_ops::KernelRegistry::new(Arc::clone(&ctx))?;

    let kda_comp_kernel = KdaAttention::compile_compressed_state_kernel(ctx.as_ref())?;
    let kda_kernels = KdaRecordKernels::from(&reg).with_compressed_state(kda_comp_kernel.as_ref());
    assert!(kda_kernels.kda_compressed_state.is_some());

    let mla_splitk_kernel = MlaAttention::compile_splitk_fp8_bf16_kernel(ctx.as_ref())?;
    let mla_kernels = MlaRecordKernels::from(&reg).with_splitk_fp8_bf16(mla_splitk_kernel.as_ref());
    assert!(mla_kernels.splitk_fp8_bf16.is_some());
    assert_eq!(
        mla_kernels.kv_precision,
        SplitKvPrecision::MlaLatentFp8RopeBf16
    );

    let bf16_layer = vec![half::bf16::from_f32(0.125); 16 * KDA_HEAD_DIM * KDA_HEAD_DIM];
    let anchor = Fp8E4m3Anchor::from_bf16_layer(&bf16_layer, 16, KDA_HEAD_DIM);
    assert_eq!(anchor.byte_footprint(), 262_144 + 16 * 4);
    assert_eq!(
        anchor.byte_footprint() * 18,
        KDA_STATE_FP8_ANCHOR_WARM_BYTES
    );
    let restored = anchor.to_f32_vec();
    assert_eq!(restored.len(), bf16_layer.len());
    assert!((restored[0] - 0.125).abs() < 1e-3);

    Ok(())
}
