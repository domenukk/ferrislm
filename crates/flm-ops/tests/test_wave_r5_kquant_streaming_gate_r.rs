// verification-level: V5
//! Wave R5 Gate R integration suite for zero-heap streaming CPU K-quant matmul and
//! single-superblock byte decoding (`kquant_blocks.rs` & `qmv_kquant.rs`).
//!
//! Verifies:
//! 1. Exact IEEE-754 bit-for-bit (`to_bits()`) parity of [`kquant_matmul_cpu`] and
//!    [`dequantize_superblock_bytes_into`] against [`KquantBlocks::decode`]?.[`dequantize_all`]()
//!    across all 6 K-quant / I-quant schemes (`Q6K`, `Q5K`, `Q4K`, `Q3K`, `Q2K`, `Iq4Xs`) for both
//!    `m = 1` and `m = 4`, `out_features = 17`, `in_features = 512` (2 super-blocks/row).
//! 2. Strictly `0` heap allocations (`0` alloc calls and `0` bytes) during both
//!    [`dequantize_superblock_bytes_into`] and [`kquant_matmul_cpu`].
//! 3. Loud error rejection on truncated/undersized `w_bytes`, `x`, `out`, non-multiple-of-`256`
//!    `in_features`, wrong single-superblock byte lengths, and non-K-quant [`WeightScheme`]s.
#![cfg(test)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

use flm_common::{Error, Result, WeightScheme};
use flm_ops::kernels::{
    KQUANT_SCHEMES, KquantBlocks, kquant_blocks::dequantize_superblock_bytes_into,
    kquant_matmul_cpu, kquant_row_bytes,
};
use flm_quant::{
    BLOCK_IQ4_XS_BYTES, BLOCK_Q2_K_BYTES, BLOCK_Q3_K_BYTES, BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES,
    BLOCK_Q6_K_BYTES, BlockIQ4_XS, BlockQ2_K, BlockQ3_K, BlockQ4_K, BlockQ5_K, BlockQ6_K, QK_K,
};

struct ZeroHeapAllocTracker;

// SAFETY: Delegates directly to `std::alloc::System` while incrementing thread-local counters.
unsafe impl GlobalAlloc for ZeroHeapAllocTracker {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        THREAD_ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
        THREAD_ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
        // SAFETY: Forwards `layout` unchanged to the global `System` allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` and `layout` come directly from `System::alloc` via `Self::alloc`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC_TRACKER: ZeroHeapAllocTracker = ZeroHeapAllocTracker;

thread_local! {
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

fn alloc_snapshot() -> (usize, usize) {
    (
        THREAD_ALLOC_COUNT.with(Cell::get),
        THREAD_ALLOC_BYTES.with(Cell::get),
    )
}

const OUT_FEATURES: usize = 17;
const BLOCKS_PER_ROW: usize = 2;
const IN_FEATURES: usize = BLOCKS_PER_ROW * QK_K;
const BATCH_M_SINGLE: usize = 1;
const BATCH_M_MULTI: usize = 4;
const STALE_OUTPUT_SENTINEL: f32 = -42.5_f32;
const TAIL_GUARD_SENTINEL: f32 = 99.25_f32;
const TAIL_GUARD_ELEMS: usize = 5;
const WEIGHT_SEED_BASE: usize = 1_301;
const WEIGHT_SEED_STEP: usize = 109;
const ACT_SEED_M1: usize = 4_007;
const ACT_SEED_M4: usize = 8_191;

const NON_GGUF_BLOCK_SCHEMES: [WeightScheme; 7] = [
    WeightScheme::Plain,
    WeightScheme::Affine4 { group: 64 },
    WeightScheme::Affine8 { group: 64 },
    WeightScheme::Gptq4 {
        group: 128,
        act_order: false,
    },
    WeightScheme::Awq4 { group: 128 },
    WeightScheme::Mxfp4,
    WeightScheme::Fp8E4m3 { block: 128 },
];

fn deterministic_wave(len: usize, seed: usize, amplitude: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let phase_u16 = match u16::try_from((i.wrapping_add(seed)) % 32_749).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0_u16,
            };
            let phase = f32::from(phase_u16);
            amplitude * (0.63 * (phase * 0.179).sin() - 0.37 * (phase * 0.071).cos())
        })
        .collect()
}

fn quantize_test_blocks(scheme: WeightScheme, dense: &[f32]) -> Result<KquantBlocks> {
    let supers: Vec<[f32; QK_K]> = dense
        .as_chunks::<QK_K>()
        .0
        .iter()
        .map(|chunk| {
            let mut sb = [0.0_f32; QK_K];
            sb.copy_from_slice(chunk);
            sb
        })
        .collect();
    match scheme {
        WeightScheme::Q6K => Ok(KquantBlocks::Q6K(
            supers.iter().map(BlockQ6_K::quantize_superblock).collect(),
        )),
        WeightScheme::Q5K => Ok(KquantBlocks::Q5K(
            supers.iter().map(BlockQ5_K::quantize_superblock).collect(),
        )),
        WeightScheme::Q4K => Ok(KquantBlocks::Q4K(
            supers.iter().map(BlockQ4_K::quantize_superblock).collect(),
        )),
        WeightScheme::Q3K => Ok(KquantBlocks::Q3K(
            supers.iter().map(BlockQ3_K::quantize_superblock).collect(),
        )),
        WeightScheme::Q2K => Ok(KquantBlocks::Q2K(
            supers.iter().map(BlockQ2_K::quantize_superblock).collect(),
        )),
        WeightScheme::Iq4Xs => Ok(KquantBlocks::Iq4Xs(
            supers
                .iter()
                .map(BlockIQ4_XS::quantize_superblock)
                .collect(),
        )),
        other => Err(Error::InvalidDType(format!(
            "unexpected non-K-quant scheme in fixture builder: {other:?}"
        ))),
    }
}

const fn expected_superblock_bytes(scheme: WeightScheme) -> usize {
    match scheme {
        WeightScheme::Q6K => BLOCK_Q6_K_BYTES,
        WeightScheme::Q5K => BLOCK_Q5_K_BYTES,
        WeightScheme::Q4K => BLOCK_Q4_K_BYTES,
        WeightScheme::Q3K => BLOCK_Q3_K_BYTES,
        WeightScheme::Q2K => BLOCK_Q2_K_BYTES,
        WeightScheme::Iq4Xs => BLOCK_IQ4_XS_BYTES,
        WeightScheme::Plain
        | WeightScheme::Affine4 { .. }
        | WeightScheme::Affine8 { .. }
        | WeightScheme::Gptq4 { .. }
        | WeightScheme::Awq4 { .. }
        | WeightScheme::Mxfp4
        | WeightScheme::Fp8E4m3 { .. }
        | WeightScheme::Iq4Nl => 0,
    }
}

fn dense_oracle_matmul(
    dense_w: &[f32],
    x: &[f32],
    (m, out_features, in_features): (usize, usize, usize),
) -> Result<Vec<f32>> {
    let mut reference = vec![0.0_f32; m * out_features];
    for (m_idx, out_row) in reference.chunks_exact_mut(out_features).take(m).enumerate() {
        let x_row = x
            .get(m_idx * in_features..(m_idx + 1) * in_features)
            .ok_or_else(|| Error::InvalidShape("oracle x_row out of bounds".to_owned()))?;
        for (w_row, dst) in dense_w.chunks_exact(in_features).zip(out_row.iter_mut()) {
            let mut sum = 0.0_f32;
            for (w_sb, x_sb) in w_row
                .as_chunks::<QK_K>()
                .0
                .iter()
                .zip(x_row.as_chunks::<QK_K>().0.iter())
            {
                sum += flm_simd::dot_f32(w_sb, x_sb);
            }
            *dst = sum;
        }
    }
    Ok(reference)
}

#[test]
fn test_wave_r5_kquant_streaming_bit_exact_parity_and_zero_heap_alloc() -> Result<()> {
    let x_m1 = deterministic_wave(BATCH_M_SINGLE * IN_FEATURES, ACT_SEED_M1, 1.25);
    let x_m4 = deterministic_wave(BATCH_M_MULTI * IN_FEATURES, ACT_SEED_M4, 0.95);

    for (scheme_idx, scheme) in KQUANT_SCHEMES.into_iter().enumerate() {
        let sb_bytes_len = expected_superblock_bytes(scheme);
        assert_eq!(sb_bytes_len, scheme.bytes_per_block());
        let row_bytes = kquant_row_bytes(scheme, IN_FEATURES)?;
        assert_eq!(row_bytes, BLOCKS_PER_ROW * sb_bytes_len);

        let src_weights = deterministic_wave(
            OUT_FEATURES * IN_FEATURES,
            WEIGHT_SEED_BASE + scheme_idx * WEIGHT_SEED_STEP,
            1.1,
        );
        let blocks = quantize_test_blocks(scheme, &src_weights)?;
        let encoded = blocks.encode();
        assert_eq!(encoded.len(), OUT_FEATURES * row_bytes);

        let decoded_oracle = KquantBlocks::decode(scheme, &encoded)?;
        assert_eq!(decoded_oracle, blocks);
        let dense_oracle = decoded_oracle.dequantize_all()?;

        // 1. Single-superblock streaming helper: 0-ULP bit parity + 0 heap allocations.
        let mut sb_streaming = [0.0_f32; QK_K];
        let mut sb_reference = [0.0_f32; QK_K];
        for (sb_idx, raw_sb) in encoded.chunks_exact(sb_bytes_len).enumerate() {
            decoded_oracle.dequantize_block_into(sb_idx, &mut sb_reference)?;

            let (allocs_before, bytes_before) = alloc_snapshot();
            dequantize_superblock_bytes_into(scheme, raw_sb, &mut sb_streaming)?;
            let (allocs_after, bytes_after) = alloc_snapshot();

            assert_eq!(
                allocs_after - allocs_before,
                0,
                "{scheme:?} superblock {sb_idx}: dequantize_superblock_bytes_into allocated on heap ({} allocs, {} bytes)",
                allocs_after - allocs_before,
                bytes_after - bytes_before
            );
            assert_eq!(bytes_after - bytes_before, 0);

            for (elem_idx, (&got, &want)) in
                sb_streaming.iter().zip(sb_reference.iter()).enumerate()
            {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{scheme:?} superblock {sb_idx} elem {elem_idx}: got {got} ({:#010x}) != want {want} ({:#010x})",
                    got.to_bits(),
                    want.to_bits()
                );
            }
        }

        // 2. Streaming CPU matmul: exact IEEE-754 bit parity (`0 ULP`) + 0 heap allocations for m=1 and m=4.
        for (m, x) in [(BATCH_M_SINGLE, &x_m1), (BATCH_M_MULTI, &x_m4)] {
            let want = dense_oracle_matmul(&dense_oracle, x, (m, OUT_FEATURES, IN_FEATURES))?;
            let active_len = m * OUT_FEATURES;
            let mut got = vec![STALE_OUTPUT_SENTINEL; active_len + TAIL_GUARD_ELEMS];
            if let Some(tail) = got.get_mut(active_len..) {
                tail.fill(TAIL_GUARD_SENTINEL);
            }

            let (allocs_before, bytes_before) = alloc_snapshot();
            kquant_matmul_cpu(
                scheme,
                &encoded,
                x,
                &mut got,
                (m, OUT_FEATURES, IN_FEATURES),
            )?;
            let (allocs_after, bytes_after) = alloc_snapshot();

            assert_eq!(
                allocs_after - allocs_before,
                0,
                "Gate R ({scheme:?}, m={m}): kquant_matmul_cpu must perform 0 heap allocations, got {} allocs ({} bytes)",
                allocs_after - allocs_before,
                bytes_after - bytes_before
            );
            assert_eq!(bytes_after - bytes_before, 0);

            let got_active = got
                .get(..active_len)
                .ok_or_else(|| Error::InvalidShape("got_active slice out of bounds".to_owned()))?;
            for (idx, (&g, &w)) in got_active.iter().zip(want.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "Gate R ({scheme:?}, m={m}) output[{idx}] bit mismatch: got {g} ({:#010x}) != want {w} ({:#010x})",
                    g.to_bits(),
                    w.to_bits()
                );
            }

            // Trailing elements past `m * out_features` must remain untouched.
            let got_tail = got
                .get(active_len..)
                .ok_or_else(|| Error::InvalidShape("got_tail slice out of bounds".to_owned()))?;
            for &tail_val in got_tail {
                assert_eq!(tail_val.to_bits(), TAIL_GUARD_SENTINEL.to_bits());
            }
        }
    }
    Ok(())
}

#[test]
fn test_wave_r5_kquant_streaming_rejects_malformed_buffers_shapes_and_schemes() -> Result<()> {
    let valid_x = vec![0.25_f32; BATCH_M_MULTI * IN_FEATURES];
    let mut valid_out = vec![0.0_f32; BATCH_M_MULTI * OUT_FEATURES];
    let mut sb_out = [0.0_f32; QK_K];

    for scheme in KQUANT_SCHEMES {
        let sb_len = expected_superblock_bytes(scheme);
        let row_bytes = kquant_row_bytes(scheme, IN_FEATURES)?;
        let need_w = OUT_FEATURES * row_bytes;
        let valid_w = vec![0_u8; need_w];

        // Single-superblock length validation: empty, truncated, and oversized slices must fail.
        assert!(matches!(
            dequantize_superblock_bytes_into(scheme, &[], &mut sb_out),
            Err(Error::Quant(_))
        ));
        let short_sb = vec![0_u8; sb_len - 1];
        assert!(matches!(
            dequantize_superblock_bytes_into(scheme, &short_sb, &mut sb_out),
            Err(Error::Quant(_))
        ));
        let long_sb = vec![0_u8; sb_len + 1];
        assert!(matches!(
            dequantize_superblock_bytes_into(scheme, &long_sb, &mut sb_out),
            Err(Error::Quant(_))
        ));

        // Truncated/undersized `w_bytes`
        let truncated_weights = vec![0_u8; need_w - 1];
        let truncated_weights_res = kquant_matmul_cpu(
            scheme,
            &truncated_weights,
            &valid_x,
            &mut valid_out,
            (BATCH_M_MULTI, OUT_FEATURES, IN_FEATURES),
        );
        assert!(
            matches!(truncated_weights_res, Err(Error::InvalidShape(_))),
            "{scheme:?}: undersized w_bytes must return Error::InvalidShape"
        );

        // Undersized `x`
        let undersized_activations = vec![0.0_f32; BATCH_M_MULTI * IN_FEATURES - 1];
        let undersized_activations_res = kquant_matmul_cpu(
            scheme,
            &valid_w,
            &undersized_activations,
            &mut valid_out,
            (BATCH_M_MULTI, OUT_FEATURES, IN_FEATURES),
        );
        assert!(
            matches!(undersized_activations_res, Err(Error::InvalidShape(_))),
            "{scheme:?}: undersized x must return Error::InvalidShape"
        );

        // Undersized `out`
        let mut undersized_output = vec![0.0_f32; BATCH_M_MULTI * OUT_FEATURES - 1];
        let undersized_output_res = kquant_matmul_cpu(
            scheme,
            &valid_w,
            &valid_x,
            &mut undersized_output,
            (BATCH_M_MULTI, OUT_FEATURES, IN_FEATURES),
        );
        assert!(
            matches!(undersized_output_res, Err(Error::InvalidShape(_))),
            "{scheme:?}: undersized out must return Error::InvalidShape"
        );

        // Non-multiple-of-256 and zero `in_features`
        for bad_k in [0_usize, 1, 128, 255, 257, 384] {
            let big_w = vec![0_u8; OUT_FEATURES * 4 * sb_len];
            let big_x = vec![0.0_f32; BATCH_M_MULTI * 1_024];
            let bad_k_res = kquant_matmul_cpu(
                scheme,
                &big_w,
                &big_x,
                &mut valid_out,
                (BATCH_M_MULTI, OUT_FEATURES, bad_k),
            );
            assert!(
                matches!(bad_k_res, Err(Error::InvalidShape(_))),
                "{scheme:?}: invalid in_features={bad_k} must return Error::InvalidShape"
            );
        }
    }

    // Non-GGUF schemes rejected by both single-superblock helper and CPU matmul; 32-weight Iq4Nl
    // is rejected by the 256-weight super-block codecs (`dequantize_superblock_bytes_into` /
    // `KquantBlocks::decode`).
    let dummy_bytes = vec![0_u8; OUT_FEATURES * BLOCKS_PER_ROW * BLOCK_Q6_K_BYTES];
    assert!(matches!(
        dequantize_superblock_bytes_into(
            WeightScheme::Iq4Nl,
            &dummy_bytes[..BLOCK_Q4_K_BYTES],
            &mut sb_out,
        ),
        Err(Error::Quant(_))
    ));
    assert!(matches!(
        KquantBlocks::decode(WeightScheme::Iq4Nl, &[]),
        Err(Error::Quant(_))
    ));
    for bad_scheme in NON_GGUF_BLOCK_SCHEMES {
        let block_err = dequantize_superblock_bytes_into(
            bad_scheme,
            &dummy_bytes[..BLOCK_Q4_K_BYTES],
            &mut sb_out,
        );
        let decode_err = KquantBlocks::decode(bad_scheme, &[]);
        assert!(
            matches!(block_err, Err(Error::Quant(_))),
            "{bad_scheme:?}: dequantize_superblock_bytes_into must return Error::Quant"
        );
        assert!(
            matches!(decode_err, Err(Error::Quant(_))),
            "{bad_scheme:?}: KquantBlocks::decode must return Error::Quant"
        );
        let bad_scheme_res = kquant_matmul_cpu(
            bad_scheme,
            &dummy_bytes,
            &valid_x,
            &mut valid_out,
            (BATCH_M_SINGLE, OUT_FEATURES, IN_FEATURES),
        );
        assert!(
            matches!(bad_scheme_res, Err(Error::InvalidDType(_))),
            "{bad_scheme:?}: kquant_matmul_cpu must return Error::InvalidDType"
        );
    }

    Ok(())
}
