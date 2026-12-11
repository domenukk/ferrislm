//! Unit tests for sub-byte MLX affine quantization (`2`, `3`, `5`, and `6` bits).

use super::*;

const QWEN36_IN_FEATURES: usize = 2048;
const QWEN36_6BIT_ROW_WORDS: usize = 384;
const STRADDLE_2B_INDICES: [usize; 4] = [0, 15, 16, 31];
const STRADDLE_3B_INDICES: [usize; 4] = [10, 21, 42, 53];
const STRADDLE_5B_INDICES: [usize; 4] = [6, 12, 19, 25];
const STRADDLE_6B_INDICES: [usize; 4] = [5, 10, 21, 26];

fn det_signal(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _idx in 0..len {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let [b0, b1, ..] = (z >> 48).to_le_bytes();
        let u = f32::from(u16::from_le_bytes([b0, b1])) * (1.0_f32 / 65_536.0_f32);
        out.push((u * 2.0_f32 - 1.0_f32) * scale);
    }
    out
}

#[test]
fn affine_bits_metadata_and_word_counts() {
    assert_eq!(
        AffineSubByteBits::from_bits(2),
        Some(AffineSubByteBits::Two)
    );
    assert_eq!(
        AffineSubByteBits::from_bits(3),
        Some(AffineSubByteBits::Three)
    );
    assert_eq!(
        AffineSubByteBits::from_bits(5),
        Some(AffineSubByteBits::Five)
    );
    assert_eq!(
        AffineSubByteBits::from_bits(6),
        Some(AffineSubByteBits::Six)
    );
    for unsupported in [0usize, 1, 4, 7, 8, 16] {
        assert_eq!(AffineSubByteBits::from_bits(unsupported), None);
    }

    assert_eq!(
        packed_affine_bits_row_words(QWEN36_IN_FEATURES, AffineSubByteBits::Six),
        Some(QWEN36_6BIT_ROW_WORDS)
    );
    assert_eq!(
        affine_bits_words_per_group(64, AffineSubByteBits::Two),
        Some(4)
    );
    assert_eq!(
        affine_bits_words_per_group(64, AffineSubByteBits::Three),
        Some(6)
    );
    assert_eq!(
        affine_bits_words_per_group(64, AffineSubByteBits::Five),
        Some(10)
    );
    assert_eq!(
        affine_bits_words_per_group(64, AffineSubByteBits::Six),
        Some(12)
    );
    assert_eq!(affine_bits_words_per_group(0, AffineSubByteBits::Six), None);
    assert_eq!(
        packed_affine_bits_row_words(3, AffineSubByteBits::Six),
        None
    );

    let encoded = serde_json::to_string(&AffineSubByteBits::Six).unwrap();
    let decoded: AffineSubByteBits = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded, AffineSubByteBits::Six);
}

#[test]
fn affine_bits_pack_unpack_straddling_indices_exact() {
    let len = 128usize;
    for bits in AffineSubByteBits::ALL {
        let words_len = packed_affine_bits_row_words(len, bits).unwrap();
        let modulus = usize::from(bits.max_level_u8()) + 1;
        let mut words = vec![0u32; words_len];
        let mut expected = Vec::with_capacity(len);
        for i in 0..len {
            let code_usize = (i * 7 + 3) % modulus;
            let code = u8::try_from(code_usize).unwrap();
            expected.push(u32::from(code));
            pack_affine_bits_code(&mut words, i, code, bits).unwrap();
        }
        for (i, &want) in expected.iter().enumerate() {
            let got = unpack_affine_bits_code(&words, i, bits).unwrap();
            assert_eq!(got, want, "mismatch at bits={} idx={i}", bits.bits());
        }
        let straddle_indices = match bits {
            AffineSubByteBits::Two => STRADDLE_2B_INDICES,
            AffineSubByteBits::Three => STRADDLE_3B_INDICES,
            AffineSubByteBits::Five => STRADDLE_5B_INDICES,
            AffineSubByteBits::Six => STRADDLE_6B_INDICES,
        };
        for idx in straddle_indices {
            let bit = idx * bits.bits();
            let sh = bit & U32_BIT_MASK;
            if bits != AffineSubByteBits::Two {
                assert!(
                    sh + bits.bits() > AFFINE_BITS_PER_U32,
                    "expected straddle for bits={} at idx={idx}",
                    bits.bits()
                );
            }
            let mut single = vec![0u32; words_len];
            let max_code = bits.max_level_u8();
            pack_affine_bits_code(&mut single, idx, max_code, bits).unwrap();
            assert_eq!(
                unpack_affine_bits_code(&single, idx, bits),
                Some(u32::from(max_code))
            );
            if idx > 0 {
                assert_eq!(unpack_affine_bits_code(&single, idx - 1, bits), Some(0));
            }
            if idx + 1 < len {
                assert_eq!(unpack_affine_bits_code(&single, idx + 1, bits), Some(0));
            }
        }
    }
}

#[test]
fn affine_bits_exact_grid_roundtrip_all_bits_and_groups() {
    let out_features = 4usize;
    for bits in AffineSubByteBits::ALL {
        let max_code = usize::from(bits.max_level_u8());
        for group_size in AFFINE_BITS_SUPPORTED_GROUP_SIZES {
            let in_features = group_size * 3;
            let mut input = Vec::with_capacity(out_features * in_features);
            for row in 0..out_features {
                for g in 0..3usize {
                    let bias = -2.0_f32 + f32::from(u8::try_from(row + g).unwrap()) * 0.5_f32;
                    for j in 0..group_size {
                        let level = if j == 0 {
                            0
                        } else if j == 1 {
                            max_code
                        } else {
                            (j * 5 + row * 3 + g) % (max_code + 1)
                        };
                        let val = bias + f32::from(u8::try_from(level).unwrap()) * 0.25_f32;
                        input.push(val);
                    }
                }
            }
            for scales_are_bf16 in [false, true] {
                let mat = quantize_affine_bits_with_scale_dtype(
                    &input,
                    out_features,
                    in_features,
                    group_size,
                    bits,
                    scales_are_bf16,
                )
                .unwrap();
                assert_eq!(mat.scales_are_bf16, scales_are_bf16);
                let recon = mat.dequant().unwrap();
                assert_eq!(recon.len(), input.len());
                for (i, (&got, &want)) in recon.iter().zip(input.iter()).enumerate() {
                    assert!(
                        (got - want).abs() == 0.0_f32,
                        "non-exact grid roundtrip bits={} g={group_size} bf16={scales_are_bf16} idx={i}: got={got}, want={want}",
                        bits.bits()
                    );
                }
                let row_words = packed_affine_bits_row_words(in_features, bits).unwrap();
                let row_groups = 3usize;
                for row in 0..out_features {
                    let mut single_row = vec![0.0_f32; in_features];
                    dequant_affine_bits_row_bf16_or_f16(
                        &mat.w_q[row * row_words..(row + 1) * row_words],
                        &mat.scales_f16[row * row_groups..(row + 1) * row_groups],
                        &mat.biases_f16[row * row_groups..(row + 1) * row_groups],
                        group_size,
                        bits,
                        scales_are_bf16,
                        &mut single_row,
                    )
                    .unwrap();
                    assert_eq!(
                        single_row,
                        recon[row * in_features..(row + 1) * in_features]
                    );
                }
            }
        }
    }
}

#[test]
fn affine_bits_qmv_matches_dequant_and_bf16_avoids_underflow() {
    let out_features = 5usize;
    let in_features = 192usize;
    let group_size = 64usize;
    let weights = det_signal(out_features * in_features, 0xCAFE_1234, 1.5_f32);
    let x = det_signal(in_features, 0xBEEF_5678, 0.75_f32);

    for bits in AffineSubByteBits::ALL {
        for scales_are_bf16 in [false, true] {
            let mat = if scales_are_bf16 {
                quantize_affine_bits_with_scale_dtype(
                    &weights,
                    out_features,
                    in_features,
                    group_size,
                    bits,
                    true,
                )
                .unwrap()
            } else {
                quantize_affine_bits(&weights, out_features, in_features, group_size, bits).unwrap()
            };
            let deq = mat.dequant().unwrap();
            let y_packed = mat.qmv(&x).unwrap();
            let scales = mat.scales_f32();
            let biases = mat.biases_f32();
            let mut y_f32 = vec![0.0_f32; out_features];
            qmv_affine_bits(
                &mat.w_q,
                &scales,
                &biases,
                &x,
                mat.shape(),
                bits,
                &mut y_f32,
            )
            .unwrap();

            for r in 0..out_features {
                let ref_dot: f32 = deq[r * in_features..(r + 1) * in_features]
                    .iter()
                    .zip(x.iter())
                    .map(|(&w, &xv)| w * xv)
                    .sum();
                assert_eq!((y_packed[r] - y_f32[r]).abs().to_bits(), 0);
                assert!(
                    (y_packed[r] - ref_dot).abs() < 1.0e-4_f32,
                    "qmv mismatch bits={} bf16={scales_are_bf16} row={r}: got={} want={ref_dot}",
                    bits.bits(),
                    y_packed[r]
                );
            }

            // Pack u16 pairs matches total odd group count (5 * 3 = 15 -> 8 u32 words).
            let packed_s = mat.scales_packed_u32();
            assert_eq!(
                packed_s.len(),
                packed_affine_bits_sb_words(out_features * 3)
            );
            assert_eq!(packed_s[7] >> 16, 0);
        }
    }

    // Tiny scale (~1e-9) underflows IEEE-754 F16 to zero, while BF16 preserves it accurately.
    let tiny_input: Vec<f32> = (0..64usize)
        .map(|i| f32::from(u8::try_from(i).unwrap()) * 1.0e-9_f32)
        .collect();
    let mat_f16 = quantize_affine_bits(&tiny_input, 1, 64, 64, AffineSubByteBits::Six).unwrap();
    let bf16_scaled_mat =
        quantize_affine_bits_with_scale_dtype(&tiny_input, 1, 64, 64, AffineSubByteBits::Six, true)
            .unwrap();
    assert_eq!(mat_f16.scales_f16[0], 0);
    assert_ne!(bf16_scaled_mat.scales_f16[0], 0);
    let recon_bf16 = bf16_scaled_mat.dequant().unwrap();
    let max_err = recon_bf16
        .iter()
        .zip(tiny_input.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_err < 1.0e-9_f32, "bf16 tiny-scale error {max_err}");
}

#[test]
fn affine_bits_rejects_invalid_inputs() {
    let nan_in = vec![f32::NAN; 64];
    assert!(quantize_affine_bits(&nan_in, 1, 64, 64, AffineSubByteBits::Six).is_err());

    let valid = vec![0.5_f32; 64];
    assert!(quantize_affine_bits(&valid, 1, 64, 0, AffineSubByteBits::Six).is_err());
    assert!(quantize_affine_bits(&valid, 1, 64, 63, AffineSubByteBits::Six).is_err());
    assert!(quantize_affine_bits(&valid[..32], 1, 64, 64, AffineSubByteBits::Six).is_err());

    let mat = quantize_affine_bits(&valid, 1, 64, 64, AffineSubByteBits::Three).unwrap();
    let mut short_y = vec![0.0_f32; 0];
    assert!(qmv_affine_bits_packed_sb(&mat, &valid, &mut short_y).is_err());
}
