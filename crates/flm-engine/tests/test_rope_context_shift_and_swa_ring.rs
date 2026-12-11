// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L110.L.1`:
//! 1. `test_rope_shift_inplace_exact_key_identity_gqa_and_mla`
//! 2. `test_same_batch_multimodal_atomic_discard_guard`
//! 3. `test_two_horizon_swa_can_resume_and_gather_ring_cols`
#![cfg(test)]

use flm_engine::{
    SameBatchSpan, TwoHorizonSwaCache, compute_discard_span,
    context_shift::{GqaShiftLayer, MlaShiftLayer},
    detect_best_device, shift_context_window,
};
use flm_model::{
    constants::{MLA_KV_LORA_RANK, MLA_QK_ROPE_HEAD_DIM},
    modules::{
        gqa::{GqaKvCache, cache::KeyRope},
        mla::{MlaKvCache, MlaKvEntry, MlaTokenDims},
    },
};
use flm_ops::kernels::rope::{
    ROPE_THETA, ROTARY_DIM, RopeLayout, compute_inv_freq_standard, rope_interleaved_cpu,
};

const PREFILL_TOKENS_512: usize = 512;
const N_KEEP_64: usize = 64;
const N_DISCARD_192: usize = 192;
const REMAINING_TOKENS_320: usize = 320;
const GQA_KV_HEADS: usize = 4;
const GQA_HEAD_DIM: usize = 128;

fn raw_token_gqa_kv(token_id: usize) -> (Vec<f32>, Vec<f32>) {
    let stride = GQA_KV_HEADS * GQA_HEAD_DIM;
    let mut k = Vec::with_capacity(stride);
    let mut v = Vec::with_capacity(stride);
    for i in 0..stride {
        let val = match u16::try_from((token_id * 31 + i * 7) % 65535).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let angle = f32::from(val) * 0.017;
        k.push(angle.sin());
        v.push(angle.cos());
    }
    (k, v)
}

fn raw_token_mla_entry(token_id: usize) -> (Vec<f32>, Vec<f32>) {
    let mut latent = Vec::with_capacity(MLA_KV_LORA_RANK);
    let mut k_pe = Vec::with_capacity(MLA_QK_ROPE_HEAD_DIM);
    for i in 0..MLA_KV_LORA_RANK {
        let raw = match u16::try_from((token_id * 19 + i * 3) % 65535).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let val = f32::from(raw) * 0.011;
        latent.push(val.cos());
    }
    for i in 0..MLA_QK_ROPE_HEAD_DIM {
        let raw = match u16::try_from((token_id * 23 + i * 5) % 65535).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let val = f32::from(raw) * 0.019;
        k_pe.push(val.sin());
    }
    (latent, k_pe)
}

#[test]
fn test_rope_shift_inplace_exact_key_identity_gqa_and_mla() {
    let device_res = detect_best_device();
    assert!(
        device_res.is_ok(),
        "detect_best_device must succeed: {device_res:?}"
    );
    let device = device_res.expect("valid compute device");
    let dev_ref = Some(device.as_ref());

    // 1. Prefill 512 tokens into GqaKvCache and MlaKvCache at original positions 0..512
    let mut gqa_cache = GqaKvCache::new(GQA_KV_HEADS, GQA_HEAD_DIM);
    let mut mla_cache = MlaKvCache::new();
    for pos in 0..PREFILL_TOKENS_512 {
        let (mut k_tok, v_tok) = raw_token_gqa_kv(pos);
        rope_interleaved_cpu(&mut k_tok, 1, GQA_KV_HEADS, GQA_HEAD_DIM, pos);
        gqa_cache.push(&k_tok, &v_tok);

        let (latent, mut k_pe) = raw_token_mla_entry(pos);
        rope_interleaved_cpu(&mut k_pe, 1, 1, MLA_QK_ROPE_HEAD_DIM, pos);
        mla_cache.entries.push(MlaKvEntry { latent, k_pe });
    }
    mla_cache.ensure_cow_pages_synced();

    if let Some(dev) = dev_ref {
        gqa_cache
            .allocate_device(dev, PREFILL_TOKENS_512)
            .expect("allocate GQA device buffer");
        mla_cache
            .allocate_device(dev, PREFILL_TOKENS_512)
            .expect("allocate MLA device buffer");
    }

    // 2. Shift context window on GPU: retain [0..64), discard [64..256), rotate [256..512) -> [64..320)
    //    with the forward geometry of `rope_interleaved_cpu` (trailing 64 lanes, theta 6e6).
    let inv_freqs = compute_inv_freq_standard(ROTARY_DIM, ROPE_THETA);
    let key_rope = KeyRope {
        inv_freqs: &inv_freqs,
        layout: RopeLayout::Interleaved,
    };
    let report = shift_context_window(
        dev_ref,
        &mut [GqaShiftLayer {
            cache: &mut gqa_cache,
            rope: key_rope,
        }],
        &mut [MlaShiftLayer {
            cache: &mut mla_cache,
            dims: MlaTokenDims {
                latent: MLA_KV_LORA_RANK,
                rope: MLA_QK_ROPE_HEAD_DIM,
            },
            rope: key_rope,
        }],
        N_KEEP_64,
        N_DISCARD_192,
        &[],
    )
    .expect("shift_context_window succeeds");

    assert_eq!(report.n_keep, N_KEEP_64);
    assert_eq!(report.actual_discard, N_DISCARD_192);
    assert_eq!(report.new_seq_len, REMAINING_TOKENS_320);
    assert_eq!(
        report.transformer_layer_dispatches, 0,
        "Context shift must execute 0 transformer layer dispatches"
    );

    let shifted_gqa = &gqa_cache;
    let shifted_mla = &mla_cache;
    assert_eq!(shifted_gqa.len(), REMAINING_TOKENS_320);
    assert_eq!(shifted_mla.entries.len(), REMAINING_TOKENS_320);

    // 3. Build a fresh 320-token prefill of tokens[0..64] ++ tokens[256..512] at positions 0..320
    let retained_token_ids: Vec<usize> = (0..N_KEEP_64)
        .chain((N_KEEP_64 + N_DISCARD_192)..PREFILL_TOKENS_512)
        .collect();
    assert_eq!(retained_token_ids.len(), REMAINING_TOKENS_320);

    let mut fresh_gqa = GqaKvCache::new(GQA_KV_HEADS, GQA_HEAD_DIM);
    let mut fresh_mla = MlaKvCache::new();
    for (new_pos, &orig_tok_id) in retained_token_ids.iter().enumerate() {
        let (mut k_tok, v_tok) = raw_token_gqa_kv(orig_tok_id);
        rope_interleaved_cpu(&mut k_tok, 1, GQA_KV_HEADS, GQA_HEAD_DIM, new_pos);
        fresh_gqa.push(&k_tok, &v_tok);

        let (latent, mut k_pe) = raw_token_mla_entry(orig_tok_id);
        rope_interleaved_cpu(&mut k_pe, 1, 1, MLA_QK_ROPE_HEAD_DIM, new_pos);
        fresh_mla.entries.push(MlaKvEntry { latent, k_pe });
    }

    // 4. Verify GQA shifted key cache matches fresh 320-token prefill within < 1e-5
    let gqa_max_diff = shifted_gqa
        .k
        .iter()
        .zip(fresh_gqa.k.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        gqa_max_diff < 1e-5,
        "GQA shifted key cache max_abs_diff ({gqa_max_diff}) exceeded 1e-5"
    );

    // 5. Verify MLA shifted k_pe matches fresh 320-token prefill within < 1e-5 while c_kv is bit-identical (0.0 diff)
    let mut mla_k_pe_max_diff = 0.0f32;
    let mut mla_c_kv_max_diff = 0.0f32;
    for (shifted_entry, fresh_entry) in shifted_mla.entries.iter().zip(fresh_mla.entries.iter()) {
        for (&a, &b) in shifted_entry.latent.iter().zip(fresh_entry.latent.iter()) {
            mla_c_kv_max_diff = mla_c_kv_max_diff.max((a - b).abs());
        }
        for (&a, &b) in shifted_entry.k_pe.iter().zip(fresh_entry.k_pe.iter()) {
            mla_k_pe_max_diff = mla_k_pe_max_diff.max((a - b).abs());
        }
    }
    assert!(
        mla_c_kv_max_diff <= f32::EPSILON,
        "MLA 512-dim c_kv latent vector is position-invariant and must remain untouched"
    );
    assert!(
        mla_k_pe_max_diff < 1e-5,
        "MLA shifted 64-dim k_pe max_abs_diff ({mla_k_pe_max_diff}) exceeded 1e-5"
    );
}

#[test]
fn test_same_batch_multimodal_atomic_discard_guard() {
    // 256-token SameBatch vision embedding span at positions [100..356)
    let vision_span = SameBatchSpan::new(100, 356);
    assert_eq!(vision_span.len(), 256);

    // Naive cut at n_keep (64) + requested_discard (128) = 192 lands inside [100..356)
    let actual_discard = compute_discard_span(64, 128, &[vision_span]);
    assert_eq!(
        actual_discard,
        356 - 64,
        "compute_discard_span must atomically advance actual_discard to 292 (356 - 64) so zero partial image tokens remain"
    );
    assert_eq!(actual_discard, 292);
}

#[test]
fn test_two_horizon_swa_can_resume_and_gather_ring_cols() {
    let swa_window_size = 128;
    let swa_memory_size = 256;
    let head_dim = 32;
    let total_decode_tokens = 300; // > 2 * swa_window_size (2 ring wrap-arounds)

    let mut ring_swa = TwoHorizonSwaCache::new(swa_window_size, swa_memory_size, head_dim);
    let mut reference_keys_history: Vec<Vec<f32>> = Vec::with_capacity(total_decode_tokens);
    let mut reference_values_history: Vec<Vec<f32>> = Vec::with_capacity(total_decode_tokens);

    let head_dim_u16 = match u16::try_from(head_dim).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let scale = 1.0f32 / f32::from(head_dim_u16).sqrt();

    for pos in 0..total_decode_tokens {
        let k_tok: Vec<f32> = (0..head_dim)
            .map(|d| {
                let val = match u16::try_from((pos * 17 + d * 11) % 65535).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                (f32::from(val) * 0.031).sin()
            })
            .collect();
        let v_tok: Vec<f32> = (0..head_dim)
            .map(|d| {
                let val = match u16::try_from((pos * 13 + d * 7) % 65535).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                (f32::from(val) * 0.029).cos()
            })
            .collect();
        let q_tok: Vec<f32> = (0..head_dim)
            .map(|d| {
                let val = match u16::try_from((pos * 29 + d * 5) % 65535).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                (f32::from(val) * 0.023).sin()
            })
            .collect();

        ring_swa.write_decode_token(pos, &k_tok, &v_tok);
        reference_keys_history.push(k_tok);
        reference_values_history.push(v_tok);

        // Compute ring-ordered SWA attention output via `gather_ring_cols`
        let ring_out = ring_swa.decode_attention_with_ring_cols(pos, &q_tok, scale);

        // Compute reference linear SWA attention output over `[max(0, pos + 1 - 128)..=pos]`
        let win_start = (pos + 1).saturating_sub(swa_window_size);
        let mut scores = Vec::with_capacity(pos + 1 - win_start);
        let mut max_s = f32::NEG_INFINITY;
        for k_vec in &reference_keys_history[win_start..=pos] {
            let dot: f32 = q_tok.iter().zip(k_vec.iter()).map(|(&q, &k)| q * k).sum();
            let s = dot * scale;
            if s > max_s {
                max_s = s;
            }
            scores.push(s);
        }
        let mut linear_out = vec![0.0f32; head_dim];
        let mut sum_exp = 0.0f32;
        for (s, v_vec) in scores
            .iter()
            .zip(reference_values_history[win_start..=pos].iter())
        {
            let w = (s - max_s).exp();
            sum_exp += w;
            for (dst, &vi) in linear_out.iter_mut().zip(v_vec.iter()) {
                *dst += w * vi;
            }
        }
        for dst in &mut linear_out {
            *dst /= sum_exp.max(1e-20f32);
        }

        let max_diff = ring_out
            .iter()
            .zip(linear_out.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-6,
            "Ring SWA attention mismatch at pos {pos}: max_diff = {max_diff}"
        );
    }

    assert_eq!(
        ring_swa.buffer_copy_dispatches, 0,
        "Rotating SWA cache must execute 0 circular buffer-copy dispatches"
    );

    // Verify Two-Horizon `can_resume(branch_pos)` at max_pos = 299:
    // Horizon slack = swa_memory_size (256) - swa_window_size (128) = 128
    let max_pos = ring_swa.max_pos;
    assert_eq!(max_pos, 299);
    assert!(
        ring_swa.can_resume(max_pos - 1),
        "can_resume(max_pos - 1) must be true when swa_memory_size (256) > swa_window_size (128)"
    );
    assert!(
        ring_swa.can_resume(max_pos - 128),
        "can_resume(max_pos - 128) must be true at exact horizon boundary (256 - 128 = 128)"
    );
    assert!(
        !ring_swa.can_resume(max_pos - 129),
        "can_resume(max_pos - 129) must be false because oldest required window key was overwritten"
    );
}
