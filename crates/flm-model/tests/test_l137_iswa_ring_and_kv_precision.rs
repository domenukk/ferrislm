// verification-level: V5
//! Integration tests for `L137.C.1`: ISWA per-layer ring KV cache (`KvLayout::Ring`)
//! and KV cache precision parity (`Iq4Nl`, packed `MlaKvCache` `Bf16`/`Fp8E4m3`).
#![cfg(test)]

use std::sync::Arc;

use flm_common::{KvPrecision as CoreKvPrecision, Result, Shape};
use flm_model::modules::{
    gqa::cache::{
        GqaKvCache, GqaKvPrecision, KvLayout, KvPolicy, RING_CAPACITY_ALIGNMENT,
        pack_kv_slice_words, unpack_kv_slice_words,
    },
    mla::MlaKvCache,
};
use flm_ops::{
    kernels::{
        attention_gqa::{GqaParams, gqa_decode_cpu},
        kv_precision::{
            KV_IQ4_NL_GROUP_SIZE, KV_IQ4_NL_WORDS_PER_PAIR, KVALUES_IQ4NL, gqa_decode_kv_gpu,
            pack_kv_iq4_nl_words, quantize_kv_iq4_nl_f32, unpack_kv_iq4_nl_words,
        },
    },
    registry::KernelRegistry,
    tensor::GpuTensor,
};
use gpu_compute::{ComputeDevice, vulkan::Context};

fn ulp_distance(a: f32, b: f32) -> u32 {
    if a.to_bits() == b.to_bits() {
        return 0;
    }
    if a.is_nan() || b.is_nan() {
        return u32::MAX;
    }
    let ai = a.to_bits();
    let bi = b.to_bits();
    let a_ord = if (ai & 0x8000_0000) != 0 {
        0x8000_0000_u32.wrapping_sub(ai & 0x7FFF_FFFF)
    } else {
        ai | 0x8000_0000
    };
    let b_ord = if (bi & 0x8000_0000) != 0 {
        0x8000_0000_u32.wrapping_sub(bi & 0x7FFF_FFFF)
    } else {
        bi | 0x8000_0000
    };
    a_ord.abs_diff(b_ord)
}

#[test]
fn test_iswa_footprint_matches_formula() {
    // 36-layer ISWA architecture (Gemma-3 / Gemma-4 5:1 interleaving):
    // 30 SWA layers with W = 1024, 6 full-attention layers, kv_heads = 4, head_dim = 256.
    const NUM_SWA_LAYERS: usize = 30;
    const NUM_FULL_LAYERS: usize = 6;
    const WINDOW: usize = 1024;
    const KV_HEADS: usize = 4;
    const HEAD_DIM: usize = 256;

    let build_layers = |prec: GqaKvPrecision, swa_full: bool| -> Vec<GqaKvCache> {
        let mut layers = Vec::with_capacity(NUM_SWA_LAYERS + NUM_FULL_LAYERS);
        for layer_idx in 0..(NUM_SWA_LAYERS + NUM_FULL_LAYERS) {
            let is_full = (layer_idx + 1) % 6 == 0;
            let layout = if is_full {
                KvLayout::Linear { capacity: 0 }
            } else {
                KvLayout::Ring {
                    window: WINDOW,
                    ubatch_slack: 0,
                }
            };
            let cache = GqaKvCache::with_precision(KV_HEADS, HEAD_DIM, prec)
                .with_layout(layout)
                .with_policy(KvPolicy::SwaFull(swa_full));
            layers.push(cache);
        }
        layers
    };

    assert_eq!(RING_CAPACITY_ALIGNMENT, 256);

    for &(seq_len, expected_bf16_linear_mib, expected_bf16_iswa_mib) in &[
        (4_096_usize, 576.0_f64, 216.0_f64),
        (32_768_usize, 4_608.0_f64, 888.0_f64),
        (131_072_usize, 18_432.0_f64, 3_188.0_f64),
    ] {
        let iswa_bf16: usize = build_layers(GqaKvPrecision::Bf16, false)
            .iter()
            .map(|c| c.footprint_bytes(seq_len))
            .sum();
        let full_bf16: usize = build_layers(GqaKvPrecision::Bf16, true)
            .iter()
            .map(|c| c.footprint_bytes(seq_len))
            .sum();

        let expected_iswa_bytes = expected_bf16_iswa_mib * 1024.0 * 1024.0;
        let expected_linear_bytes = expected_bf16_linear_mib * 1024.0 * 1024.0;

        let usize_to_f64 = |val: usize| -> f64 {
            let [b0, b1, b2, b3, b4, b5, b6, b7] = (val as u64).to_le_bytes();
            f64::from(u32::from_le_bytes([b4, b5, b6, b7])) * 4_294_967_296.0
                + f64::from(u32::from_le_bytes([b0, b1, b2, b3]))
        };
        let iswa_rel_err =
            (usize_to_f64(iswa_bf16) - expected_iswa_bytes).abs() / expected_iswa_bytes;
        let linear_rel_err =
            (usize_to_f64(full_bf16) - expected_linear_bytes).abs() / expected_linear_bytes;

        assert!(
            iswa_rel_err <= 0.01,
            "ISWA Bf16 footprint at L={seq_len} ({iswa_bf16} B) diverged from formula ({expected_iswa_bytes} B) by {iswa_rel_err}"
        );
        assert!(
            linear_rel_err <= 0.01,
            "SwaFull(true) Bf16 footprint at L={seq_len} ({full_bf16} B) diverged from formula ({expected_linear_bytes} B) by {linear_rel_err}"
        );

        // Verify Q8_0 (1.125 B/elem = 9/16 of Bf16) and Q4_0 / Iq4Nl (0.5625 B/elem = 9/32 of Bf16)
        let footprint_q8_0: usize = build_layers(GqaKvPrecision::Q8_0, false)
            .iter()
            .map(|c| c.footprint_bytes(seq_len))
            .sum();
        let footprint_q4_0: usize = build_layers(GqaKvPrecision::Q4_0, false)
            .iter()
            .map(|c| c.footprint_bytes(seq_len))
            .sum();
        let footprint_iq4_nl: usize = build_layers(GqaKvPrecision::Iq4Nl, false)
            .iter()
            .map(|c| c.footprint_bytes(seq_len))
            .sum();

        assert_eq!(footprint_q8_0 * 16, iswa_bf16 * 9);
        assert_eq!(footprint_q4_0 * 32, iswa_bf16 * 9);
        assert_eq!(footprint_iq4_nl, footprint_q4_0);
    }
}

#[test]
fn test_ring_kv_attention_equivalence() -> Result<()> {
    const SEQ_LEN: usize = 8192;
    const WINDOW: usize = 1024;
    const SLACK: usize = 256;
    const NUM_HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 64;
    const KV_STRIDE: usize = KV_HEADS * HEAD_DIM;

    for prec in [
        GqaKvPrecision::F32,
        GqaKvPrecision::Bf16,
        GqaKvPrecision::Fp8E4m3,
        GqaKvPrecision::Q8_0,
        GqaKvPrecision::Q4_0,
        GqaKvPrecision::Iq4Nl,
    ] {
        let mut ring_cache =
            GqaKvCache::with_precision(KV_HEADS, HEAD_DIM, prec).with_layout(KvLayout::Ring {
                window: WINDOW,
                ubatch_slack: SLACK,
            });
        let mut linear_cache = GqaKvCache::with_precision(KV_HEADS, HEAD_DIM, prec)
            .with_layout(KvLayout::Ring {
                window: WINDOW,
                ubatch_slack: SLACK,
            })
            .with_policy(KvPolicy::SwaFull(true));

        let mut k_tok = vec![0.0_f32; KV_STRIDE];
        let mut v_tok = vec![0.0_f32; KV_STRIDE];
        for t in 0..SEQ_LEN {
            for i in 0..KV_STRIDE {
                let seed = f32::from(match u8::try_from((t * 31 + i * 17) % 251).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                });
                k_tok[i] = (seed - 125.0_f32) * 0.01_f32;
                v_tok[i] = (seed * 1.3_f32).sin() * 0.5_f32;
            }
            ring_cache.push(&k_tok, &v_tok);
            linear_cache.push(&k_tok, &v_tok);
        }

        assert_eq!(ring_cache.len(), SEQ_LEN);
        assert_eq!(linear_cache.len(), SEQ_LEN);
        assert_eq!(ring_cache.stored_tokens(), WINDOW + SLACK);
        assert_eq!(linear_cache.stored_tokens(), SEQ_LEN);

        let q: Vec<f32> = (0..(NUM_HEADS * HEAD_DIM))
            .map(|i| {
                let v = f32::from(u16::try_from(i).unwrap_or(0));
                (v * 0.13_f32).cos() * 0.4_f32
            })
            .collect();
        let scale = 1.0_f32 / f32::from(u16::try_from(HEAD_DIM).unwrap_or(64)).sqrt();

        // 1. CPU attention equivalence: 0 ULP between Ring and Linear SWA
        let mut out_ring_cpu = vec![0.0_f32; NUM_HEADS * HEAD_DIM];
        ring_cache.decode_attend_cpu(&q, NUM_HEADS, scale, 0.0, WINDOW, &mut out_ring_cpu)?;

        let k_linear_f32 = linear_cache.unpack_k_f32();
        let v_linear_f32 = linear_cache.unpack_v_f32();
        let mut out_linear_cpu = vec![0.0_f32; NUM_HEADS * HEAD_DIM];
        let linear_params = GqaParams {
            seq_len: u32::try_from(SEQ_LEN).expect("SEQ_LEN fits in u32"),
            num_heads: u32::try_from(NUM_HEADS).expect("NUM_HEADS fits in u32"),
            num_kv_heads: u32::try_from(KV_HEADS).expect("KV_HEADS fits in u32"),
            head_dim: u32::try_from(HEAD_DIM).expect("HEAD_DIM fits in u32"),
            scale,
            softcap: 0.0,
            sliding_window: u32::try_from(WINDOW).expect("WINDOW fits in u32"),
        };
        gqa_decode_cpu(
            &q,
            &k_linear_f32,
            &v_linear_f32,
            &linear_params,
            &mut out_linear_cpu,
        )?;

        for (idx, (&a, &b)) in out_ring_cpu.iter().zip(out_linear_cpu.iter()).enumerate() {
            assert_eq!(
                ulp_distance(a, b),
                0,
                "CPU ring vs linear SWA mismatch at prec={prec:?} lane={idx}: ring={a} linear={b}"
            );
        }

        // 2. PrefixWindowMeta roundtrip: 0 ULP
        let meta = ring_cache.capture_prefix_window_meta();
        assert_eq!(meta.window_start, SEQ_LEN - WINDOW);
        assert_eq!(meta.logical_len, SEQ_LEN);
        let mut restored_ring =
            GqaKvCache::with_precision(KV_HEADS, HEAD_DIM, prec).with_layout(KvLayout::Ring {
                window: WINDOW,
                ubatch_slack: SLACK,
            });
        restored_ring.restore_from_prefix_window_meta(&meta);
        let mut out_restored_cpu = vec![0.0_f32; NUM_HEADS * HEAD_DIM];
        restored_ring.decode_attend_cpu(
            &q,
            NUM_HEADS,
            scale,
            0.0,
            WINDOW,
            &mut out_restored_cpu,
        )?;
        assert_eq!(out_ring_cpu, out_restored_cpu);

        // 3. Speculative RingSlackSnapshot rollback after wrap-around: 0 ULP
        let draft_budget = 8;
        let slack_snap = ring_cache.snapshot_ring_slack(draft_budget);
        for d in 0..draft_budget {
            let df = f32::from(match u8::try_from(d + 1).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            let draft_k = vec![df * 0.25_f32; KV_STRIDE];
            let draft_v = vec![-df * 0.15_f32; KV_STRIDE];
            ring_cache.push(&draft_k, &draft_v);
        }
        ring_cache.rollback_ring_slack(&slack_snap, 0);
        let mut out_after_rollback = vec![0.0_f32; NUM_HEADS * HEAD_DIM];
        ring_cache.decode_attend_cpu(&q, NUM_HEADS, scale, 0.0, WINDOW, &mut out_after_rollback)?;
        assert_eq!(out_ring_cpu, out_after_rollback);
    }

    // 4. GPU ring vs linear SWA equivalence (<= 2 ULP) at L = 8192
    let ctx = Context::new().map_err(|e| flm_common::Error::Compute(format!("{e}")))?;
    let dev: Arc<dyn ComputeDevice> = Arc::new(ctx);
    verify_gpu_ring_linear_equivalence(&dev)?;
    Ok(())
}

fn verify_gpu_ring_linear_equivalence(dev: &Arc<dyn ComputeDevice>) -> Result<()> {
    const SEQ_LEN: usize = 8192;
    const WINDOW: usize = 1024;
    const SLACK: usize = 256;
    const NUM_HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 64;
    const KV_STRIDE: usize = KV_HEADS * HEAD_DIM;

    let mut ring_bf16 = GqaKvCache::with_precision(KV_HEADS, HEAD_DIM, GqaKvPrecision::Bf16)
        .with_layout(KvLayout::Ring {
            window: WINDOW,
            ubatch_slack: SLACK,
        });
    let mut linear_bf16 = GqaKvCache::with_precision(KV_HEADS, HEAD_DIM, GqaKvPrecision::Bf16);
    for t in 0..SEQ_LEN {
        let tf = (f32::from(match u8::try_from(t % 113).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        }) - 56.0_f32)
            * 0.02_f32;
        let k_tok = vec![tf; KV_STRIDE];
        let v_tok = vec![tf * 0.5_f32; KV_STRIDE];
        ring_bf16.push(&k_tok, &v_tok);
        linear_bf16.push(&k_tok, &v_tok);
    }
    let q_host = vec![0.25_f32; NUM_HEADS * HEAD_DIM];
    let q_gpu = GpuTensor::from_f32(
        Arc::clone(dev),
        Shape::new(&[1, NUM_HEADS * HEAD_DIM])?,
        &q_host,
    )?;
    let (_, ring_key_words, ring_val_words) = ring_bf16.active_window_packed_words();
    let ring_gpu_keys = GpuTensor::from_f32(
        Arc::clone(dev),
        Shape::new(&[1, ring_key_words.len()])?,
        &ring_key_words,
    )?;
    let ring_gpu_values = GpuTensor::from_f32(
        Arc::clone(dev),
        Shape::new(&[1, ring_val_words.len()])?,
        &ring_val_words,
    )?;
    let linear_gpu_keys = GpuTensor::from_f32(
        Arc::clone(dev),
        Shape::new(&[1, linear_bf16.k.len()])?,
        &linear_bf16.k,
    )?;
    let linear_gpu_values = GpuTensor::from_f32(
        Arc::clone(dev),
        Shape::new(&[1, linear_bf16.v.len()])?,
        &linear_bf16.v,
    )?;
    let out_ring_gpu =
        GpuTensor::alloc_f32(Arc::clone(dev), Shape::new(&[1, NUM_HEADS * HEAD_DIM])?)?;
    let out_lin_gpu =
        GpuTensor::alloc_f32(Arc::clone(dev), Shape::new(&[1, NUM_HEADS * HEAD_DIM])?)?;

    let registry = KernelRegistry::new(Arc::clone(dev))?;
    let kernel = &registry.gqa_decode_bf16;
    let scale = 1.0_f32 / f32::from(u16::try_from(HEAD_DIM).unwrap_or(64)).sqrt();
    gqa_decode_kv_gpu(
        kernel.as_ref(),
        &q_gpu,
        &ring_gpu_keys,
        &ring_gpu_values,
        &out_ring_gpu,
        GqaParams {
            seq_len: u32::try_from(WINDOW).expect("WINDOW fits in u32"),
            num_heads: u32::try_from(NUM_HEADS).expect("NUM_HEADS fits in u32"),
            num_kv_heads: u32::try_from(KV_HEADS).expect("KV_HEADS fits in u32"),
            head_dim: u32::try_from(HEAD_DIM).expect("HEAD_DIM fits in u32"),
            scale,
            softcap: 0.0,
            sliding_window: u32::try_from(WINDOW).expect("WINDOW fits in u32"),
        },
        (1.0, 1.0),
    )?;
    gqa_decode_kv_gpu(
        kernel.as_ref(),
        &q_gpu,
        &linear_gpu_keys,
        &linear_gpu_values,
        &out_lin_gpu,
        GqaParams {
            seq_len: u32::try_from(SEQ_LEN).expect("SEQ_LEN fits in u32"),
            num_heads: u32::try_from(NUM_HEADS).expect("NUM_HEADS fits in u32"),
            num_kv_heads: u32::try_from(KV_HEADS).expect("KV_HEADS fits in u32"),
            head_dim: u32::try_from(HEAD_DIM).expect("HEAD_DIM fits in u32"),
            scale,
            softcap: 0.0,
            sliding_window: u32::try_from(WINDOW).expect("WINDOW fits in u32"),
        },
        (1.0, 1.0),
    )?;

    let ring_gpu_vec = out_ring_gpu.read_f32()?;
    let lin_gpu_vec = out_lin_gpu.read_f32()?;
    for (idx, (&a, &b)) in ring_gpu_vec.iter().zip(lin_gpu_vec.iter()).enumerate() {
        let ulp = ulp_distance(a, b);
        assert!(
            ulp <= 2,
            "GPU ring vs linear SWA exceeded 2 ULP at lane {idx}: ring={a} linear={b} ({ulp} ULP)"
        );
    }
    Ok(())
}

#[test]
fn test_iq4_nl_kv_precision_and_mla_packed_storage() {
    assert_eq!(KV_IQ4_NL_GROUP_SIZE, 32);
    assert_eq!(KV_IQ4_NL_WORDS_PER_PAIR, 9);
    assert_eq!(KVALUES_IQ4NL.len(), 16);

    let input: Vec<f32> = (0..128)
        .map(|i| {
            let x = f32::from(u8::try_from(i).unwrap_or(0));
            (x - 64.0_f32) * 0.03125_f32
        })
        .collect();
    let raw_packed_iq4_words = pack_kv_iq4_nl_words(&input);
    assert_eq!(raw_packed_iq4_words.len(), 18); // 2 pairs of 64 elements * 9 words = 18 words = 72 B
    let unpacked = unpack_kv_iq4_nl_words(&raw_packed_iq4_words, input.len());
    let rounded = quantize_kv_iq4_nl_f32(&input);
    assert_eq!(unpacked, rounded);

    let generic_packed_slice = pack_kv_slice_words(&input, GqaKvPrecision::Iq4Nl);
    assert_eq!(generic_packed_slice.len(), 18);
    let unpacked_slice =
        unpack_kv_slice_words(&generic_packed_slice, GqaKvPrecision::Iq4Nl, input.len());
    assert_eq!(unpacked_slice, unpacked);

    // Verify MlaKvCache true packed storage for Bf16 (1152 B/tok) and Fp8E4m3 (576 B/tok) vs F32 (2304 B/tok)
    let c_kv = vec![0.25_f32; 512];
    let k_pe = vec![-0.125_f32; 64];

    let mut cache_mla_f32 = MlaKvCache::with_precision(CoreKvPrecision::F32);
    let mut cache_mla_bfloat16 = MlaKvCache::with_precision(CoreKvPrecision::Bf16);
    let mut cache_mla_fp8_e4m3 = MlaKvCache::with_precision(CoreKvPrecision::Fp8E4m3);

    cache_mla_f32.push(&c_kv, &k_pe);
    cache_mla_bfloat16.push(&c_kv, &k_pe);
    cache_mla_fp8_e4m3.push(&c_kv, &k_pe);

    assert_eq!(cache_mla_f32.host_bytes(), 2304);
    assert_eq!(cache_mla_bfloat16.host_bytes(), 1152);
    assert_eq!(cache_mla_fp8_e4m3.host_bytes(), 576);

    let (bf16_lat, bf16_pe) = cache_mla_bfloat16
        .unpack_entry_f32(0, 512, 64)
        .expect("Bf16 MLA entry 0 must unpack");
    let (fp8_lat, fp8_pe) = cache_mla_fp8_e4m3
        .unpack_entry_f32(0, 512, 64)
        .expect("Fp8E4m3 MLA entry 0 must unpack");
    assert_eq!(bf16_lat.len() + bf16_pe.len(), 576);
    assert_eq!(fp8_lat.len() + fp8_pe.len(), 576);
    assert!((bf16_lat[0] - 0.25_f32).abs() < 1e-3);
    assert!((bf16_pe[0] + 0.125_f32).abs() < 1e-3);
    assert!((fp8_lat[0] - 0.25_f32).abs() < 1e-2);
    assert!((fp8_pe[0] + 0.125_f32).abs() < 1e-2);
}
