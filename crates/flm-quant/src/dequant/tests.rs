use flm_common::{BundleView, DType, Error, QuantScheme, Result};

use super::*;
use crate::format::{GROUP_SIZE, NIBBLES_PER_U32, num_groups, packed_row_words};

#[test]
fn test_simple_dequant() {
    let scales = vec![0.5f32];
    let biases = vec![-1.0f32];
    let w_q = vec![0x2222_2222u32; 8];
    let deq = dequant(&w_q, &scales, &biases, 1, 64, GROUP_SIZE).expect("dequant");
    assert_eq!(deq.len(), 64);
    for &val in &deq {
        assert!((val - 0.0).abs() < 1e-6);
    }
}

#[test]
fn test_slice_row_single_row_bounds() {
    let one_row = [10u32, 20, 30, 40];
    let r0 = slice_row(&one_row, 0, 4, "test_row").expect("row 0");
    assert_eq!(r0, &[10, 20, 30, 40]);

    let r1 = slice_row(&one_row, 1, 4, "test_row");
    assert!(r1.is_err(), "row 1 on 1-row slice must return Err");
}

#[test]
fn test_simd_dequant_exact_scalar_parity() {
    let out_features = 7;
    let in_features = 115;
    let group_size = 24;
    let words_per_row = packed_row_words(in_features);
    let groups_per_row = num_groups(in_features, group_size).expect("groups");

    let w_q: Vec<u32> = (0..out_features * words_per_row)
        .map(|i| 0x7654_3210_u32.wrapping_add(u32::try_from(i).expect("fits in u32") * 0x0102_0304))
        .collect();
    let scales: Vec<f32> = (0..out_features * groups_per_row)
        .map(|i| 0.125 + (u16::try_from(i % 11).map_or(0.0, f32::from)) * 0.03125)
        .collect();
    let biases: Vec<f32> = (0..out_features * groups_per_row)
        .map(|i| -0.5 + (u16::try_from(i % 7).map_or(0.0, f32::from)) * 0.0625)
        .collect();

    let simd_out = dequant(
        &w_q,
        &scales,
        &biases,
        out_features,
        in_features,
        group_size,
    )
    .expect("simd dequant");

    let mut scalar_out = vec![0.0f32; out_features * in_features];
    for (r, out_row) in scalar_out.chunks_exact_mut(in_features).enumerate() {
        for (c, dst) in out_row.iter_mut().enumerate() {
            let g = c.div_euclid(group_size);
            let scale = scales
                .get(r * groups_per_row + g)
                .copied()
                .expect("scale in bounds");
            let bias = biases
                .get(r * groups_per_row + g)
                .copied()
                .expect("bias in bounds");
            let word_idx = c.div_euclid(NIBBLES_PER_U32);
            let nibble_idx = c % NIBBLES_PER_U32;
            let word = w_q
                .get(r * words_per_row + word_idx)
                .copied()
                .expect("word in bounds");
            let nibble = crate::format::unpack_nibble(word, nibble_idx);
            *dst = scale * f32::from(nibble) + bias;
        }
    }

    assert_eq!(simd_out.len(), scalar_out.len());
    for (idx, (&got, &expected)) in simd_out.iter().zip(&scalar_out).enumerate() {
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "Bit mismatch at index {idx}: got {got}, expected {expected}"
        );
    }
}

#[test]
fn test_l174_a2_dequant_affine8_bf16_multirow_bundle_4x128() -> Result<()> {
    const OUT_FEATURES: usize = 4;
    const IN_FEATURES: usize = 128;
    const TEST_GROUP_SIZE: usize = 32;
    const GROUPS_PER_ROW: usize = 4;

    let mut w_bytes = Vec::with_capacity(OUT_FEATURES * IN_FEATURES);
    for r in 0..OUT_FEATURES {
        for c in 0..IN_FEATURES {
            let val = u8::try_from((r * 17 + c * 3) % 251)
                .map_err(|err| Error::Quant(err.to_string()))?;
            w_bytes.push(val);
        }
    }

    let scale_vals: [f32; OUT_FEATURES * GROUPS_PER_ROW] = [
        0.125, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 0.0625, 0.375, 0.625, 0.875, 2.0, 2.5, 3.0,
        3.5,
    ];
    let bias_vals: [f32; OUT_FEATURES * GROUPS_PER_ROW] = [
        -1.0, -0.5, 0.0, 0.5, -2.0, -1.5, 1.0, 1.5, -0.25, 0.25, -0.75, 0.75, -3.0, -2.5, 2.0, 2.5,
    ];

    let mut s_bytes = Vec::with_capacity(scale_vals.len() * 2);
    let mut b_bytes = Vec::with_capacity(bias_vals.len() * 2);
    for &s in &scale_vals {
        s_bytes.extend_from_slice(&half::bf16::from_f32(s).to_bits().to_le_bytes());
    }
    for &b in &bias_vals {
        b_bytes.extend_from_slice(&half::bf16::from_f32(b).to_bits().to_le_bytes());
    }

    let bundle = BundleView::new(
        vec![&w_bytes, &s_bytes, &b_bytes],
        flm_common::ExpertLayout::Stacked,
        QuantScheme::Affine8Bit {
            group_size: TEST_GROUP_SIZE,
        },
    );

    let mut out_row = [0.0_f32; IN_FEATURES];
    assert!(
        dequant_row(&bundle, 0, &mut out_row).is_err(),
        "ambiguous 16-bit affine8 scales must require explicit scale_dtype"
    );
    for r in 0..OUT_FEATURES {
        dequant_row_with_scale_dtype(&bundle, DType::BF16, r, &mut out_row)?;
        for (c, &got) in out_row.iter().enumerate() {
            let g = c.div_euclid(TEST_GROUP_SIZE);
            let s_bits = half::bf16::from_f32(
                *scale_vals
                    .get(r * GROUPS_PER_ROW + g)
                    .ok_or_else(|| Error::Quant("scale index out of bounds".to_owned()))?,
            );
            let b_bits = half::bf16::from_f32(
                *bias_vals
                    .get(r * GROUPS_PER_ROW + g)
                    .ok_or_else(|| Error::Quant("bias index out of bounds".to_owned()))?,
            );
            let q = *w_bytes
                .get(r * IN_FEATURES + c)
                .ok_or_else(|| Error::Quant("weight index out of bounds".to_owned()))?;
            let expected = s_bits.to_f32() * f32::from(q) + b_bits.to_f32();
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "row {r} col {c}: got {got}, expected {expected}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_kquant_bundle_dequant_row_parity() -> Result<()> {
    let mut src = [0.0_f32; crate::QK_K];
    for (i, slot) in src.iter_mut().enumerate() {
        let rem = (i % 23).to_le_bytes()[0];
        *slot = (f32::from(rem) - 11.0) * 0.0625;
    }
    let b0 = crate::BlockQ5_K::quantize_superblock(&src);
    let mut src1 = src;
    for v in &mut src1 {
        *v = -*v;
    }
    let b1 = crate::BlockQ5_K::quantize_superblock(&src1);
    let mut raw = Vec::new();
    for b in [b0, b1] {
        raw.extend_from_slice(&b.d.to_le_bytes());
        raw.extend_from_slice(&b.dmin.to_le_bytes());
        raw.extend_from_slice(&b.scales);
        raw.extend_from_slice(&b.qh);
        raw.extend_from_slice(&b.qs);
    }
    let bundle = BundleView::new(
        vec![&raw],
        flm_common::ExpertLayout::Stacked,
        QuantScheme::Q5K,
    );
    let mut got0 = [0.0_f32; crate::QK_K];
    let mut got1 = [0.0_f32; crate::QK_K];
    let mut exp1 = [0.0_f32; crate::QK_K];
    dequant_row(&bundle, 0, &mut got0)?;
    dequant_row(&bundle, 1, &mut got1)?;
    b1.dequantize_into(&mut exp1);
    assert_eq!(got1.map(f32::to_bits), exp1.map(f32::to_bits));
    Ok(())
}
