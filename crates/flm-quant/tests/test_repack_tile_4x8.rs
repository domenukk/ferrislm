// verification-level: V5
//! Integration & `Gate R` Red-Before-Green tests for `L110.A.3` (`Q4Tile4x8Matrix` 4-row tile repacking).
#![forbid(unsafe_code)]
#![cfg(test)]

use fast_rands::{Rand, RomuDuoJrRand};
use flm_quant::{
    Estimator, QuantizedMatrix, REPACK_ROWS_PER_BLOCK, compute_qmv_repacked_4x8, qmv_q8_1,
    quantize_affine4_row, repack_q4_tile_4x8, repack_q4_tile_4x8_rows, unpack_q4_tile_4x8,
};

#[inline]
fn next_unit_f32(rng: &mut RomuDuoJrRand) -> f32 {
    let low16 = match u16::try_from(rng.next() & 0xFFFF).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    f32::from(low16) / f32::from(u16::MAX)
}

fn build_seeded_matrix(
    seed: u64,
    out_features: usize,
    in_features: usize,
    group_size: usize,
) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let words_per_row = in_features.div_ceil(8);
    let groups_per_row = in_features.div_ceil(group_size);
    let mut w_q = vec![0u32; out_features * words_per_row];
    let mut scales = vec![0.0f32; out_features * groups_per_row];
    let mut biases = vec![0.0f32; out_features * groups_per_row];
    let mut row_f32 = vec![0.0f32; in_features];

    for r in 0..out_features {
        let r_f32 = f32::from(match u16::try_from(r).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        });
        for v in &mut row_f32 {
            let u = next_unit_f32(&mut rng);
            *v = (u * 4.0 - 1.7) + r_f32 * 0.001;
        }
        let w_slice = w_q
            .get_mut(r * words_per_row..(r + 1) * words_per_row)
            .unwrap_or(&mut []);
        let s_slice = scales
            .get_mut(r * groups_per_row..(r + 1) * groups_per_row)
            .unwrap_or(&mut []);
        let b_slice = biases
            .get_mut(r * groups_per_row..(r + 1) * groups_per_row)
            .unwrap_or(&mut []);
        let quant_res = quantize_affine4_row(
            &row_f32,
            group_size,
            Estimator::RoundToNearest,
            w_slice,
            s_slice,
            b_slice,
        );
        assert!(quant_res.is_ok(), "quantize_affine4_row must succeed");
    }

    (w_q, scales, biases)
}

#[test]
fn test_repack_q4_tile_4x8_bijective_and_bit_exact() {
    // Test both canonical aligned `(N=2048, K=2048, G=32)` and odd tail-padded `(N=2051, K=2080, G=32)`
    // plus `G=64` shapes.
    let shapes = [
        (2048usize, 2048usize, 32usize),
        (2051usize, 2080usize, 32usize),
        (67usize, 384usize, 64usize),
    ];

    let mut rng = RomuDuoJrRand::with_seed(0x4C31_3130_4133_0001);

    for &(out_features, in_features, group_size) in &shapes {
        let (w_q, scales, biases) = build_seeded_matrix(
            0x00A3_0000
                + (match u64::try_from(out_features).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }),
            out_features,
            in_features,
            group_size,
        );
        let mat = QuantizedMatrix::from_dims(
            &w_q,
            &scales,
            &biases,
            out_features,
            in_features,
            group_size,
        );

        let Ok(repacked) = repack_q4_tile_4x8(&mat) else {
            panic!("repack_q4_tile_4x8 should succeed");
        };
        let unpacked = unpack_q4_tile_4x8(&repacked);

        // 1. Bijective byte-for-byte identity: `unpack(repack(W)) == W`.
        assert_eq!(unpacked.shape, mat.shape);
        assert_eq!(
            unpacked.w_q, w_q,
            "Unpacked w_q diverged for shape ({out_features}, {in_features})"
        );
        assert_eq!(unpacked.scales, scales, "Unpacked scales diverged");
        assert_eq!(unpacked.biases, biases, "Unpacked biases diverged");

        // 2. 0-ULP bit-for-bit f32 equivalence between `compute_qmv_repacked_4x8` and un-repacked `qmv_q8_1`.
        let mut x = vec![0.0f32; in_features];
        for v in &mut x {
            let u = next_unit_f32(&mut rng);
            *v = u * 2.5 - 0.8;
        }

        let mut y_unrepacked = vec![0.0f32; out_features];
        let mut y_repacked = vec![0.0f32; out_features];
        assert!(qmv_q8_1(&mat, &x, &mut y_unrepacked).is_ok());
        assert!(compute_qmv_repacked_4x8(&repacked, &x, &mut y_repacked).is_ok());

        for (row, (&yr, &yu)) in y_repacked.iter().zip(y_unrepacked.iter()).enumerate() {
            assert_eq!(
                yr.to_bits(),
                yu.to_bits(),
                "0-ULP bit parity failed at row {row} for shape ({out_features}, {in_features}): repacked={yr} vs unrepacked={yu}"
            );
        }
    }
}

#[test]
fn test_row_streamed_repack_matches_in_memory_repack() {
    // `1283` rows span three staging blocks with a ragged (non-multiple-of-4) tail.
    for &(out_features, in_features, group_size) in &[(1283usize, 256usize, 64usize), (7, 96, 32)] {
        let (w_q, scales, biases) =
            build_seeded_matrix(0x00B2_0000, out_features, in_features, group_size);
        let mat = QuantizedMatrix::from_dims(
            &w_q,
            &scales,
            &biases,
            out_features,
            in_features,
            group_size,
        );
        let Ok(expected) = repack_q4_tile_4x8(&mat) else {
            panic!("repack_q4_tile_4x8 should succeed");
        };
        let (wpr, gpr) = (mat.shape.words_per_row(), mat.shape.groups_per_row());
        let mut calls = 0usize;
        let streamed = repack_q4_tile_4x8_rows(mat.shape, |rows, w, s, b| {
            calls += 1;
            assert!(rows.len() <= REPACK_ROWS_PER_BLOCK);
            let copy = |dst: &mut [f32], src: &[f32], per_row: usize| {
                dst.copy_from_slice(
                    src.get(rows.start * per_row..rows.end * per_row)
                        .unwrap_or(&[]),
                );
            };
            w.copy_from_slice(w_q.get(rows.start * wpr..rows.end * wpr).unwrap_or(&[]));
            copy(s, &scales, gpr);
            copy(b, &biases, gpr);
            Ok(())
        });
        let Ok(streamed) = streamed else {
            panic!("repack_q4_tile_4x8_rows should succeed");
        };
        assert_eq!(calls, out_features.div_ceil(REPACK_ROWS_PER_BLOCK));
        assert_eq!(
            streamed, expected,
            "row-streamed repack diverged for {out_features} rows"
        );
        assert!(streamed.validate().is_ok());
    }
}

#[test]
fn test_gate_r_repack_row_stride_swap_fails() {
    let out_features = 16;
    let in_features = 128;
    let group_size = 32;
    let (w_q, scales, biases) =
        build_seeded_matrix(0x00DE_ADA3, out_features, in_features, group_size);
    let mat = QuantizedMatrix::from_dims(
        &w_q,
        &scales,
        &biases,
        out_features,
        in_features,
        group_size,
    );

    let Ok(mut repacked) = repack_q4_tile_4x8(&mat) else {
        panic!("repack_q4_tile_4x8 should succeed");
    };
    let x: Vec<f32> = (0..in_features)
        .map(|i| {
            let i_f32 = f32::from(u8::try_from(i).expect("i < 128"));
            (i_f32 * 0.13).sin() + 0.5
        })
        .collect();

    let mut y_clean = vec![0.0f32; out_features];
    assert!(compute_qmv_repacked_4x8(&repacked, &x, &mut y_clean).is_ok());

    // Gate R Mutation: swap lane `1` and lane `0` (`row_idx ^ 1`) in tile 0.
    let tile_words_mut = std::sync::Arc::make_mut(&mut repacked.tile_words);
    for blk in 0..repacked.col_blocks32 {
        if let Some(tile) = tile_words_mut.get_mut(blk) {
            for w_i in 0..4 {
                tile.swap(w_i, 4 + w_i);
            }
        }
    }

    let mut y_corrupt = vec![0.0f32; out_features];
    assert!(compute_qmv_repacked_4x8(&repacked, &x, &mut y_corrupt).is_ok());

    let y_corr_0 = y_corrupt.first().copied().unwrap_or(0.0);
    let y_clean_0 = y_clean.first().copied().unwrap_or(0.0);
    let y_corr_1 = y_corrupt.get(1).copied().unwrap_or(0.0);
    let y_clean_1 = y_clean.get(1).copied().unwrap_or(0.0);

    assert_ne!(
        y_corr_0.to_bits(),
        y_clean_0.to_bits(),
        "Gate R failure: swapping row stride inside Q4Tile4x8Matrix must corrupt row 0"
    );
    assert_ne!(
        y_corr_1.to_bits(),
        y_clean_1.to_bits(),
        "Gate R failure: swapping row stride inside Q4Tile4x8Matrix must corrupt row 1"
    );
}

#[test]
fn test_gguf_tile_4x8_batched_qmm_group_and_glu_bit_exact() {
    use flm_quant::{
        BlockIQ4_NL, BlockQ4_K, BlockQ6_K, BlockQ8_0, quantize_row_iq4_nl, quantize_row_q4_k,
        quantize_row_q6_k,
        repack_gguf::{
            GgufTile4x8Matrix, quantize_row_q8_0, repack_iq4_nl_tile_4x8, repack_q4_k_tile_4x8,
            repack_q6_k_tile_4x8, repack_q8_0_tile_4x8,
        },
    };

    let mut rng = RomuDuoJrRand::with_seed(0x4C31_3431_4331_0007);
    let in_features = 256;
    let out_q = 19; // intentionally non-multiple of 4
    let out_kv = 12;
    let out_mlp = 23; // intentionally non-multiple of 4
    let num_tokens = 11; // spans multiple TOKEN_BLOCK = 4 chunks

    let mut make_f32_mat = |rows: usize| -> Vec<f32> {
        std::iter::repeat_with(|| next_unit_f32(&mut rng) * 2.4 - 1.2)
            .take(rows * in_features)
            .collect()
    };

    let w_q4k_f32 = make_f32_mat(out_q);
    let mut q4k_blocks = vec![
        BlockQ4_K {
            d: 0,
            dmin: 0,
            scales: [0; 12],
            qs: [0; 128],
        };
        out_q
    ];
    for (row_f32, dst) in w_q4k_f32
        .chunks_exact(in_features)
        .zip(q4k_blocks.as_chunks_mut::<1>().0.iter_mut())
    {
        quantize_row_q4_k(row_f32, dst);
    }
    let q4k_mat = GgufTile4x8Matrix::Q4K(
        repack_q4_k_tile_4x8(&q4k_blocks, out_q, in_features).expect("repack Q4_K"),
    );

    let w_q6k_f32 = make_f32_mat(out_kv);
    let mut q6k_blocks = vec![
        BlockQ6_K {
            ql: [0; 128],
            qh: [0; 64],
            scales: [0; 16],
            d: 0,
        };
        out_kv
    ];
    for (row_f32, dst) in w_q6k_f32
        .chunks_exact(in_features)
        .zip(q6k_blocks.as_chunks_mut::<1>().0.iter_mut())
    {
        quantize_row_q6_k(row_f32, dst);
    }
    let q6k_mat = GgufTile4x8Matrix::Q6K(
        repack_q6_k_tile_4x8(&q6k_blocks, out_kv, in_features).expect("repack Q6_K"),
    );

    let w_q8_f32 = make_f32_mat(out_mlp);
    let mut q8_blocks = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; out_mlp * 8];
    for (row_f32, dst) in w_q8_f32
        .chunks_exact(in_features)
        .zip(q8_blocks.as_chunks_mut::<8>().0.iter_mut())
    {
        quantize_row_q8_0(row_f32, dst);
    }
    let gate_mat = GgufTile4x8Matrix::Q8_0(
        repack_q8_0_tile_4x8(&q8_blocks, out_mlp, in_features).expect("repack Q8_0"),
    );

    let w_iq4_f32 = make_f32_mat(out_mlp);
    let mut iq4_blocks = vec![BlockIQ4_NL { d: 0, qs: [0; 16] }; out_mlp * 8];
    for (row_f32, dst) in w_iq4_f32
        .chunks_exact(in_features)
        .zip(iq4_blocks.as_chunks_mut::<8>().0.iter_mut())
    {
        quantize_row_iq4_nl(row_f32, dst);
    }
    let up_mat = GgufTile4x8Matrix::Iq4Nl(
        repack_iq4_nl_tile_4x8(&iq4_blocks, out_mlp, in_features).expect("repack IQ4_NL"),
    );

    let x_batch: Vec<f32> = std::iter::repeat_with(|| next_unit_f32(&mut rng) * 2.0 - 0.9)
        .take(num_tokens * in_features)
        .collect();

    // 1. Single-matrix `compute_qmm` vs token-by-token `compute_qmv`
    let mut out_qmm = vec![0.0f32; num_tokens * out_q];
    q4k_mat
        .compute_qmm(&x_batch, num_tokens, &mut out_qmm)
        .expect("compute_qmm Q4_K");
    let mut out_qmv_ref = vec![0.0f32; num_tokens * out_q];
    for (x_tok, y_tok) in x_batch
        .chunks_exact(in_features)
        .zip(out_qmv_ref.chunks_exact_mut(out_q))
    {
        q4k_mat.compute_qmv(x_tok, y_tok).expect("compute_qmv Q4_K");
    }
    for (idx, (&got, &expected)) in out_qmm.iter().zip(out_qmv_ref.iter()).enumerate() {
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "compute_qmm 0-ULP mismatch at idx {idx}: got {got} vs expected {expected}"
        );
    }

    // 2. Mixed-dtype `qmm_group` (`Q4_K` + `Q6_K` + `Q8_0`) sharing one activation quantization pass
    let mut grp_q = vec![0.0f32; num_tokens * out_q];
    let mut grp_kv = vec![0.0f32; num_tokens * out_kv];
    let mut grp_mlp = vec![0.0f32; num_tokens * out_mlp];
    GgufTile4x8Matrix::qmm_group(
        [&q4k_mat, &q6k_mat, &gate_mat],
        &x_batch,
        num_tokens,
        [&mut grp_q, &mut grp_kv, &mut grp_mlp],
    )
    .expect("qmm_group mixed dtypes");
    for (t, x_tok) in x_batch.chunks_exact(in_features).enumerate() {
        let mut ref_kv = vec![0.0f32; out_kv];
        let mut ref_mlp = vec![0.0f32; out_mlp];
        q6k_mat
            .compute_qmv(x_tok, &mut ref_kv)
            .expect("compute_qmv Q6_K");
        gate_mat
            .compute_qmv(x_tok, &mut ref_mlp)
            .expect("compute_qmv Q8_0");
        assert_eq!(
            grp_q[t * out_q..(t + 1) * out_q]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            out_qmv_ref[t * out_q..(t + 1) * out_q]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        for (c, (&got, &exp)) in grp_kv[t * out_kv..(t + 1) * out_kv]
            .iter()
            .zip(ref_kv.iter())
            .enumerate()
        {
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "qmm_group Q6_K mismatch at ({t}, {c})"
            );
        }
        for (c, (&got, &exp)) in grp_mlp[t * out_mlp..(t + 1) * out_mlp]
            .iter()
            .zip(ref_mlp.iter())
            .enumerate()
        {
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "qmm_group Q8_0 mismatch at ({t}, {c})"
            );
        }
    }

    // 3. Fused `qmm_glu` (`Q8_0` gate + `IQ4_NL` up) vs separate `compute_qmv` + activation
    let activation = |g: &mut [f32], u: &[f32]| {
        for (gv, &uv) in g.iter_mut().zip(u.iter()) {
            *gv = (*gv * 0.5) * uv;
        }
    };
    let mut glu_out = vec![0.0f32; num_tokens * out_mlp];
    GgufTile4x8Matrix::qmm_glu(
        &gate_mat,
        &up_mat,
        &x_batch,
        num_tokens,
        &activation,
        &mut glu_out,
    )
    .expect("qmm_glu");
    for (t, x_tok) in x_batch.chunks_exact(in_features).enumerate() {
        let mut ref_g = vec![0.0f32; out_mlp];
        let mut ref_u = vec![0.0f32; out_mlp];
        gate_mat
            .compute_qmv(x_tok, &mut ref_g)
            .expect("compute_qmv gate");
        up_mat
            .compute_qmv(x_tok, &mut ref_u)
            .expect("compute_qmv up");
        activation(&mut ref_g, &ref_u);
        for (c, (&got, &exp)) in glu_out[t * out_mlp..(t + 1) * out_mlp]
            .iter()
            .zip(ref_g.iter())
            .enumerate()
        {
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "qmm_glu mismatch at ({t}, {c})"
            );
        }
    }
}

#[test]
fn test_l180_b_repack_gguf_bytes_tile_4x8_single_pass_roundtrip() -> flm_common::Result<()> {
    use flm_quant::{
        BlockIQ4_NL, BlockQ4_K, BlockQ6_K, BlockQ8_0, quantize_row_iq4_nl, quantize_row_q4_k,
        quantize_row_q6_k,
        repack_gguf::{
            GgufTile4x8Matrix, quantize_row_q8_0, repack_gguf_bytes_tile_4x8,
            repack_iq4_nl_tile_4x8, repack_q4_k_tile_4x8, repack_q6_k_tile_4x8,
            repack_q8_0_tile_4x8, unpack_gguf_bytes_tile_4x8,
        },
    };
    use flm_safetensors::GgufTensorType;

    const IN_F: usize = 256;
    const ODD_ROWS: usize = 7;

    let mut rng = RomuDuoJrRand::with_seed(0x180B_0001_CAFE_BEEF);
    let src: Vec<f32> = std::iter::repeat_with(|| next_unit_f32(&mut rng) * 2.0 - 1.0)
        .take(ODD_ROWS * IN_F)
        .collect();

    let mut q4k = vec![BlockQ4_K::zeroed(); ODD_ROWS];
    let mut q6k = vec![BlockQ6_K::zeroed(); ODD_ROWS];
    let mut q8_0 = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; ODD_ROWS * 8];
    let mut iq4 = vec![BlockIQ4_NL::zeroed(); ODD_ROWS * 8];
    for (r, row_f32) in src.as_chunks::<IN_F>().0.iter().enumerate() {
        quantize_row_q4_k(row_f32, &mut q4k[r..=r]);
        quantize_row_q6_k(row_f32, &mut q6k[r..=r]);
        quantize_row_q8_0(row_f32, &mut q8_0[r * 8..(r + 1) * 8]);
        quantize_row_iq4_nl(row_f32, &mut iq4[r * 8..(r + 1) * 8]);
    }

    let cases = [
        (
            GgufTensorType::Q4K,
            GgufTile4x8Matrix::Q4K(repack_q4_k_tile_4x8(&q4k, ODD_ROWS, IN_F)?),
        ),
        (
            GgufTensorType::Q6K,
            GgufTile4x8Matrix::Q6K(repack_q6_k_tile_4x8(&q6k, ODD_ROWS, IN_F)?),
        ),
        (
            GgufTensorType::Q8_0,
            GgufTile4x8Matrix::Q8_0(repack_q8_0_tile_4x8(&q8_0, ODD_ROWS, IN_F)?),
        ),
        (
            GgufTensorType::Iq4Nl,
            GgufTile4x8Matrix::Iq4Nl(repack_iq4_nl_tile_4x8(&iq4, ODD_ROWS, IN_F)?),
        ),
    ];

    let x_vec = &src[..IN_F];
    for (dtype, reference) in &cases {
        let wire_bytes = unpack_gguf_bytes_tile_4x8(reference);
        let direct = repack_gguf_bytes_tile_4x8(*dtype, &wire_bytes, ODD_ROWS, IN_F)?
            .ok_or_else(|| flm_common::Error::Quant(format!("expected Some for {dtype:?}")))?;
        assert_eq!(&direct, reference, "mismatch for {dtype:?}");
        assert_eq!(unpack_gguf_bytes_tile_4x8(&direct), wire_bytes);

        let mut y_ref = [0.0_f32; ODD_ROWS];
        let mut y_direct = [0.0_f32; ODD_ROWS];
        reference.compute_qmv(x_vec, &mut y_ref)?;
        direct.compute_qmv(x_vec, &mut y_direct)?;
        for (got, exp) in y_direct.iter().zip(y_ref.iter()) {
            assert_eq!(got.to_bits(), exp.to_bits());
        }
    }
    Ok(())
}
