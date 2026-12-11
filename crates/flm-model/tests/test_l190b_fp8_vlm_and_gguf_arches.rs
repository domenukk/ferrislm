// verification-level: V5
//! End-to-end V5 tests for L190.B (`flm-model`):
//! 1. Exact OCP FP8 E4M3FN and E5M2 byte decoding (subnormals, negative zero, max finite, ±Inf, NaN).
//! 2. FP8 block-scale weight dequantization & native `QuantLinear` loading for scalar/per-tensor,
//!    per-channel `[out, 1]`, and 2D `128×128` `.weight_scale_inv` / `.weight_scale` tensors.
//! 3. Upstream HF `model.language_model.*` -> `model.*` prefix aliasing integrated through
//!    `load_quant_linear` and `load_rmsnorm`.
//! 4. GGUF `"qwen35"` (dense 3:1 KDA/GatedDeltaNet + full GQA with llama.cpp `attn_qkv`/`attn_gate`/
//!    `post_attention_norm` tensor names), `"qwen35moe"`, `"gemma3"` (5:1 SWA+full GQA, QK `GemmaRmsNorm`,
//!    `GeluTanh`), and `"gemma4"` (4:1 dual-head-dim SWA+full GQA + `k_eq_v` fallback) registration,
//!    spec synthesis, full model loading, and CPU forward execution.
#![cfg(test)]

use std::{collections::BTreeMap, sync::Arc};

use flm_common::{ActKind, AttentionKind, AttentionSpec, Dims, MlpSpec, NormKind, Result};
use flm_model::{
    AttentionModule, MlpModule,
    arch::ArchRegistry,
    loader::{
        gguf::{build_gguf_model_spec, load_model_from_gguf_store},
        tensors::{
            Fp8ScaleLayout, decode_fp8_e4m3fn, decode_fp8_e5m2, dequant_fp8_tensor,
            load_fp8_tensor_as_f32, load_quant_linear, load_rmsnorm, load_tensor_as_f32,
            resolve_fp8_scale_layout,
        },
    },
};
use flm_safetensors::{
    GgufMappedStore, GgufMetadataValue as MV, GgufTensorType as GT, SafeTensors,
    build_gguf_v3_bytes,
};
use gpu_compute::ComputeDevice;

fn build_safetensors_bytes(entries: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
    let mut payload = Vec::new();
    let mut header_parts = Vec::with_capacity(entries.len());
    for &(name, dtype, shape, data) in entries {
        let start = payload.len();
        payload.extend_from_slice(data);
        let end = payload.len();
        let shape_json: Vec<String> = shape.iter().map(usize::to_string).collect();
        header_parts.push(format!(
            r#""{name}":{{"dtype":"{dtype}","shape":[{}],"data_offsets":[{start},{end}]}}"#,
            shape_json.join(",")
        ));
    }
    let header_json = format!("{{{}}}", header_parts.join(","));
    let header_bytes = header_json.as_bytes();
    let header_len = u64::try_from(header_bytes.len()).expect("header len fits u64");
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(header_bytes);
    out.extend_from_slice(&payload);
    out
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn dims_u64(dims: &[usize]) -> Vec<u64> {
    dims.iter()
        .map(|&d| u64::try_from(d).expect("dim fits u64"))
        .collect()
}

fn usize_to_f32_exact(v: usize) -> f32 {
    f32::from(u16::try_from(v).expect("test index fits u16"))
}

fn seeded_f32_bytes(n: usize, seed: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 4);
    for i in 0..n {
        let rem = u8::try_from((i.wrapping_mul(13) + seed.wrapping_mul(7)) % 23).expect("rem < 23");
        let v = (f32::from(rem) - 11.0) * scale;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn test_l190b_ocp_fp8_e4m3fn_and_e5m2_exact_bit_decoding() {
    // 1. OCP FP8 E4M3FN (1 sign, 4 exp bias 7, 3 mantissa, no Inf, 0x7F/0xFF NaN)
    let pos_zero = decode_fp8_e4m3fn(0x00);
    assert_eq!(pos_zero, 0.0_f32);
    assert!(pos_zero.is_sign_positive());

    let neg_zero = decode_fp8_e4m3fn(0x80);
    assert_eq!(neg_zero, 0.0_f32);
    assert!(neg_zero.is_sign_negative(), "0x80 must decode to -0.0");

    // Subnormals: m * 2^-9 for m = 1..=7
    for m in 1u8..=7 {
        let expected = f32::from(m) / 512.0_f32;
        assert_eq!(decode_fp8_e4m3fn(m), expected);
        assert_eq!(decode_fp8_e4m3fn(0x80 | m), -expected);
    }
    // Min normal (exp=1, mant=0 => 2^-6 = 1/64)
    assert_eq!(decode_fp8_e4m3fn(0x08), 1.0_f32 / 64.0_f32);
    assert_eq!(decode_fp8_e4m3fn(0x88), -1.0_f32 / 64.0_f32);
    // Exact 1.0 and -1.0 (exp=7, mant=0 => 0x38 / 0xB8)
    assert_eq!(decode_fp8_e4m3fn(0x38), 1.0_f32);
    assert_eq!(decode_fp8_e4m3fn(0xB8), -1.0_f32);
    // 1.5 (exp=7, mant=4 => 0x3C)
    assert_eq!(decode_fp8_e4m3fn(0x3C), 1.5_f32);
    // Max finite: exp=15, mant=6 => 2^8 * 1.75 = 448.0 (0x7E / 0xFE)
    assert_eq!(decode_fp8_e4m3fn(0x7E), 448.0_f32);
    assert_eq!(decode_fp8_e4m3fn(0xFE), -448.0_f32);
    // NaN: 0x7F and 0xFF
    assert!(decode_fp8_e4m3fn(0x7F).is_nan());
    assert!(decode_fp8_e4m3fn(0xFF).is_nan());

    // 2. OCP FP8 E5M2 (1 sign, 5 exp bias 15, 2 mantissa, ±Inf at 0x7C/0xFC, NaN at 0x7D..0x7F/0xFD..0xFF)
    let e5_pos_zero = decode_fp8_e5m2(0x00);
    assert_eq!(e5_pos_zero, 0.0_f32);
    assert!(e5_pos_zero.is_sign_positive());
    let e5_neg_zero = decode_fp8_e5m2(0x80);
    assert_eq!(e5_neg_zero, 0.0_f32);
    assert!(e5_neg_zero.is_sign_negative());

    // Subnormals: m * 2^-16 for m = 1..=3
    for m in 1u8..=3 {
        let expected = f32::from(m) / 65_536.0_f32;
        assert_eq!(decode_fp8_e5m2(m), expected);
        assert_eq!(decode_fp8_e5m2(0x80 | m), -expected);
    }
    // Min normal (exp=1, mant=0 => 2^-14 = 1/16384)
    assert_eq!(decode_fp8_e5m2(0x04), 1.0_f32 / 16_384.0_f32);
    // Exact 1.0 and -1.0 (exp=15, mant=0 => 0x3C / 0xBC)
    assert_eq!(decode_fp8_e5m2(0x3C), 1.0_f32);
    assert_eq!(decode_fp8_e5m2(0xBC), -1.0_f32);
    // Max finite: exp=30, mant=3 => 2^15 * 1.75 = 57344.0 (0x7B / 0xFB)
    assert_eq!(decode_fp8_e5m2(0x7B), 57_344.0_f32);
    assert_eq!(decode_fp8_e5m2(0xFB), -57_344.0_f32);
    // ±Inf
    assert_eq!(decode_fp8_e5m2(0x7C), f32::INFINITY);
    assert_eq!(decode_fp8_e5m2(0xFC), f32::NEG_INFINITY);
    // NaN
    for nan_byte in [0x7D, 0x7E, 0x7F, 0xFD, 0xFE, 0xFF] {
        assert!(
            decode_fp8_e5m2(nan_byte).is_nan(),
            "E5M2 byte 0x{nan_byte:02X} must decode to NaN"
        );
    }
}

#[test]
fn test_l190b_fp8_block_scale_2d_128x128_per_tensor_per_row_and_e5m2_linear() -> Result<()> {
    // 256 x 256 weight matrix with 2x2 grid of 128x128 FP8 E4M3FN blocks
    let rows = 256usize;
    let cols = 256usize;
    let palette: [u8; 8] = [0x38, 0x3C, 0x40, 0xB8, 0xBC, 0xC0, 0x04, 0x84];
    let mut fp8_256 = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            fp8_256.push(palette[(r * 7 + c * 3) % palette.len()]);
        }
    }
    let block_scales_2x2: [f32; 4] = [0.25_f32, 0.5_f32, 1.25_f32, 0.125_f32];

    assert_eq!(
        resolve_fp8_scale_layout(rows, cols, &[2, 2], None)?,
        Fp8ScaleLayout::Block2D {
            block_rows: 128,
            block_cols: 128,
        }
    );
    // Non-multiple-of-128 dimensions (e.g. 200x192 with 128x128 blocks -> [2, 2])
    assert_eq!(
        resolve_fp8_scale_layout(200, 192, &[2, 2], None)?,
        Fp8ScaleLayout::Block2D {
            block_rows: 128,
            block_cols: 128,
        }
    );

    // Exact mathematical reference: dequant[r, c] = decode_fp8_e4m3fn(q[r, c]) * scale_inv[r/128, c/128]
    let mut exact_ref = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let s = block_scales_2x2[r.div_euclid(128) * 2 + c.div_euclid(128)];
            exact_ref.push(decode_fp8_e4m3fn(fp8_256[r * cols + c]) * s);
        }
    }

    // Per-row [16, 1] scale and per-tensor [1] scale and E5M2 16x16 weight
    let small_rows = 16usize;
    let small_cols = 16usize;
    let mut small_e4m3 = Vec::with_capacity(small_rows * small_cols);
    let mut small_e5m2 = Vec::with_capacity(small_rows * small_cols);
    for idx in 0..(small_rows * small_cols) {
        small_e4m3.push(palette[idx % palette.len()]);
        small_e5m2.push([0x3C_u8, 0xBC, 0x40, 0xC0][idx % 4]);
    }
    let per_row_scales: Vec<f32> = (0..small_rows)
        .map(|r| 0.125 * (usize_to_f32_exact(r) + 1.0))
        .collect();
    let per_tensor_scale = [0.75_f32];

    let st_bytes = build_safetensors_bytes(&[
        ("blk2d.weight", "F8_E4M3", &[rows, cols], &fp8_256),
        (
            "blk2d.weight_scale_inv",
            "F32",
            &[2, 2],
            &f32_bytes(&block_scales_2x2),
        ),
        (
            "per_row.weight",
            "F8_E4M3",
            &[small_rows, small_cols],
            &small_e4m3,
        ),
        (
            "per_row.weight_scale_inv",
            "F32",
            &[small_rows, 1],
            &f32_bytes(&per_row_scales),
        ),
        (
            "per_tensor.weight",
            "F8_E4M3",
            &[small_rows, small_cols],
            &small_e4m3,
        ),
        (
            "per_tensor.weight_scale",
            "F32",
            &[1],
            &f32_bytes(&per_tensor_scale),
        ),
        (
            "e5m2.weight",
            "F8_E5M2",
            &[small_rows, small_cols],
            &small_e5m2,
        ),
        ("e5m2.weight_scale_inv", "F32", &[1], &f32_bytes(&[0.5_f32])),
    ]);
    let st = Arc::new(SafeTensors::from_bytes(st_bytes)?);

    // 1. Exact 2D 128x128 block-scale dequantization check (0 ULP drift)
    let loaded_2d = load_fp8_tensor_as_f32(&st, "blk2d.weight", None)?;
    assert_eq!(loaded_2d, exact_ref);
    assert_eq!(load_tensor_as_f32(&st, "blk2d.weight")?, exact_ref);

    // 2. Native QuantLinear loading for 2D 128x128 F8_E4M3 + forward parity vs exact f32 matvec
    let lin_2d = load_quant_linear(&st, "blk2d", cols, rows, 64)?;
    assert!(
        lin_2d.is_non_affine4(),
        "F8_E4M3 128x128 checkpoint must load into native RepackedTiles::Fp8E4m3 without Affine4 requantization"
    );
    let x_256: Vec<f32> = (0..cols)
        .map(|i| (usize_to_f32_exact(i % 17) - 8.0) * 0.05)
        .collect();
    let mut y_fp8 = vec![0.0_f32; rows];
    lin_2d.forward(&x_256, &mut y_fp8);
    let mut max_err = 0.0_f32;
    for r in 0..rows {
        let ref_dot: f32 = exact_ref[r * cols..(r + 1) * cols]
            .iter()
            .zip(&x_256)
            .map(|(&w, &xv)| w * xv)
            .sum();
        max_err = max_err.max((y_fp8[r] - ref_dot).abs());
    }
    assert!(
        max_err < 1e-4,
        "2D 128x128 FP8 QuantLinear forward max_err={max_err} exceeded 1e-4"
    );

    // 3. Per-row [16, 1] and per-tensor [1] scale checks
    let loaded_row = load_fp8_tensor_as_f32(&st, "per_row.weight", None)?;
    for r in 0..small_rows {
        for c in 0..small_cols {
            let expected = decode_fp8_e4m3fn(small_e4m3[r * small_cols + c]) * per_row_scales[r];
            assert_eq!(loaded_row[r * small_cols + c], expected);
        }
    }
    let loaded_tensor = load_fp8_tensor_as_f32(&st, "per_tensor.weight", None)?;
    for idx in 0..(small_rows * small_cols) {
        assert_eq!(
            loaded_tensor[idx],
            decode_fp8_e4m3fn(small_e4m3[idx]) * per_tensor_scale[0]
        );
    }

    // 4. E5M2 dequant + QuantLinear loading check
    let loaded_e5m2 = dequant_fp8_tensor(
        flm_common::DType::F8E5M2,
        &small_e5m2,
        small_rows,
        small_cols,
        Some((&[0.5_f32], &[1])),
        None,
    )?;
    assert_eq!(load_tensor_as_f32(&st, "e5m2.weight")?, loaded_e5m2);
    let lin_e5m2 = load_quant_linear(&st, "e5m2", small_cols, small_rows, 8)?;
    let x_16: Vec<f32> = (0..small_cols)
        .map(|i| (usize_to_f32_exact(i) + 1.0) * 0.1)
        .collect();
    let mut y_e5m2 = vec![0.0_f32; small_rows];
    lin_e5m2.forward(&x_16, &mut y_e5m2);
    for r in 0..small_rows {
        let ref_dot: f32 = loaded_e5m2[r * small_cols..(r + 1) * small_cols]
            .iter()
            .zip(&x_16)
            .map(|(&w, &xv)| w * xv)
            .sum();
        assert!(
            (y_e5m2[r] - ref_dot).abs() < 0.05,
            "E5M2 QuantLinear forward mismatch at row {r}: got {}, expected {ref_dot}",
            y_e5m2[r]
        );
    }
    Ok(())
}

#[test]
fn test_l190b_hf_model_language_model_fp8_vlm_prefix_aliasing_through_model_loader() -> Result<()> {
    let rows = 16usize;
    let cols = 16usize;
    let q_fp8 = vec![0x38_u8; rows * cols]; // all 1.0 in FP8 E4M3FN
    let q_scale = [0.5_f32];
    let norm_w: Vec<f32> = vec![1.0_f32; cols];

    let st_bytes = build_safetensors_bytes(&[
        (
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "F8_E4M3",
            &[rows, cols],
            &q_fp8,
        ),
        (
            "model.language_model.layers.0.self_attn.q_proj.weight_scale_inv",
            "F32",
            &[1],
            &f32_bytes(&q_scale),
        ),
        (
            "model.language_model.norm.weight",
            "F32",
            &[cols],
            &f32_bytes(&norm_w),
        ),
    ]);
    let st = Arc::new(SafeTensors::from_bytes(st_bytes)?);

    // Resolve purely through canonical `model.*` keys!
    let q_lin = load_quant_linear(&st, "model.layers.0.self_attn.q_proj", cols, rows, 8)?;
    let x = vec![1.0_f32; cols];
    let mut out = vec![0.0_f32; rows];
    q_lin.forward(&x, &mut out);
    for &v in &out {
        assert!(
            (v - 8.0_f32).abs() < 1e-4,
            "expected 16 * 0.5 = 8.0, got {v}"
        );
    }
    let norm = load_rmsnorm(&st, "model.norm.weight", cols, 1e-6)?;
    assert_eq!(norm.weight, norm_w);
    Ok(())
}

fn build_qwen35_dense_gguf_tensors(
    h: usize,
    vocab: usize,
    inter: usize,
    nh: usize,
    hd: usize,
) -> Vec<(String, Vec<u64>, GT, Vec<u8>)> {
    let mut tensors: Vec<(String, Vec<u64>, GT, Vec<u8>)> = vec![
        (
            "token_embd.weight".to_owned(),
            dims_u64(&[h, vocab]),
            GT::F32,
            seeded_f32_bytes(h * vocab, 1, 0.05),
        ),
        (
            "output_norm.weight".to_owned(),
            dims_u64(&[h]),
            GT::F32,
            f32_bytes(&vec![1.0_f32; h]),
        ),
        (
            "output.weight".to_owned(),
            dims_u64(&[h, vocab]),
            GT::F32,
            seeded_f32_bytes(h * vocab, 2, 0.05),
        ),
    ];

    for l in 0..4usize {
        tensors.push((
            format!("blk.{l}.attn_norm.weight"),
            dims_u64(&[h]),
            GT::F32,
            f32_bytes(&vec![1.0_f32; h]),
        ));
        // Use llama.cpp Qwen3.5 `post_attention_norm.weight` (no ffn_norm.weight!) to test remapping
        tensors.push((
            format!("blk.{l}.post_attention_norm.weight"),
            dims_u64(&[h]),
            GT::F32,
            f32_bytes(&vec![1.0_f32; h]),
        ));
        if l < 3 {
            tensors.extend([
                (
                    format!("blk.{l}.attn_qkv.weight"),
                    dims_u64(&[h, h * 3]),
                    GT::F32,
                    seeded_f32_bytes(h * h * 3, 10 + l, 0.02),
                ),
                (
                    format!("blk.{l}.attn_gate.weight"),
                    dims_u64(&[h, h]),
                    GT::F32,
                    seeded_f32_bytes(h * h, 20 + l, 0.02),
                ),
                (
                    format!("blk.{l}.ssm_alpha.weight"),
                    dims_u64(&[h, nh]),
                    GT::F32,
                    seeded_f32_bytes(h * nh, 30 + l, 0.02),
                ),
                (
                    format!("blk.{l}.ssm_beta.weight"),
                    dims_u64(&[h, nh]),
                    GT::F32,
                    seeded_f32_bytes(h * nh, 40 + l, 0.02),
                ),
                (
                    format!("blk.{l}.ssm_out.weight"),
                    dims_u64(&[h, h]),
                    GT::F32,
                    seeded_f32_bytes(h * h, 50 + l, 0.02),
                ),
                (
                    format!("blk.{l}.ssm_conv1d.weight"),
                    dims_u64(&[4, h * 3]),
                    GT::F32,
                    seeded_f32_bytes(4 * h * 3, 60 + l, 0.02),
                ),
                (
                    format!("blk.{l}.ssm_a"),
                    dims_u64(&[nh]),
                    GT::F32,
                    f32_bytes(&vec![-1.0_f32; nh]),
                ),
                (
                    format!("blk.{l}.ssm_dt.bias"),
                    dims_u64(&[nh]),
                    GT::F32,
                    f32_bytes(&vec![0.1_f32; nh]),
                ),
                (
                    format!("blk.{l}.ssm_norm.weight"),
                    dims_u64(&[hd]),
                    GT::F32,
                    f32_bytes(&vec![1.0_f32; hd]),
                ),
            ]);
        } else {
            tensors.extend([
                (
                    format!("blk.{l}.attn_q.weight"),
                    dims_u64(&[h, h * 2]),
                    GT::F32,
                    seeded_f32_bytes(h * h * 2, 70, 0.02),
                ),
                (
                    format!("blk.{l}.attn_k.weight"),
                    dims_u64(&[h, h]),
                    GT::F32,
                    seeded_f32_bytes(h * h, 71, 0.02),
                ),
                (
                    format!("blk.{l}.attn_v.weight"),
                    dims_u64(&[h, h]),
                    GT::F32,
                    seeded_f32_bytes(h * h, 72, 0.02),
                ),
                (
                    format!("blk.{l}.attn_output.weight"),
                    dims_u64(&[h, h]),
                    GT::F32,
                    seeded_f32_bytes(h * h, 73, 0.02),
                ),
                (
                    format!("blk.{l}.attn_q_norm.weight"),
                    dims_u64(&[hd]),
                    GT::F32,
                    f32_bytes(&vec![1.0_f32; hd]),
                ),
                (
                    format!("blk.{l}.attn_k_norm.weight"),
                    dims_u64(&[hd]),
                    GT::F32,
                    f32_bytes(&vec![1.0_f32; hd]),
                ),
            ]);
        }
        tensors.extend([
            (
                format!("blk.{l}.ffn_gate.weight"),
                dims_u64(&[h, inter]),
                GT::F32,
                seeded_f32_bytes(h * inter, 80 + l, 0.02),
            ),
            (
                format!("blk.{l}.ffn_up.weight"),
                dims_u64(&[h, inter]),
                GT::F32,
                seeded_f32_bytes(h * inter, 90 + l, 0.02),
            ),
            (
                format!("blk.{l}.ffn_down.weight"),
                dims_u64(&[inter, h]),
                GT::F32,
                seeded_f32_bytes(inter * h, 100 + l, 0.02),
            ),
        ]);
    }
    tensors
}

#[test]
fn test_l190b_gguf_arch_registry_and_qwen35_dense_3_to_1_kda_gqa_load_and_forward() -> Result<()> {
    let supported = ArchRegistry::supported_gguf_architectures();
    for arch in ["qwen35", "qwen35moe", "gemma3", "gemma4"] {
        assert!(
            supported.contains(&arch),
            "ArchRegistry::supported_gguf_architectures missing '{arch}': {supported:?}"
        );
        let adapter = ArchRegistry::resolve_gguf(arch)
            .unwrap_or_else(|e| panic!("resolve_gguf('{arch}') failed: {e}"));
        assert_ne!(adapter.id().as_str(), "");
    }

    // Verify qwen35moe spec synthesis produces MoE + 3:1 KDA/GQA
    let moe_dims = Dims {
        hidden_size: 64,
        vocab_size: 32,
        num_hidden_layers: 4,
        max_position_embeddings: 128,
        tie_word_embeddings: true,
    };
    let mut moe_meta = BTreeMap::new();
    for (k, v) in [
        ("qwen35moe.attention.head_count", 4u32),
        ("qwen35moe.attention.head_count_kv", 2),
        ("qwen35moe.attention.key_length", 16),
        ("qwen35moe.full_attention_interval", 4),
        ("qwen35moe.ssm.conv_kernel", 4),
        ("qwen35moe.ssm.time_step_rank", 4),
        ("qwen35moe.ssm.inner_size", 64),
        ("qwen35moe.expert_count", 4),
        ("qwen35moe.expert_used_count", 2),
        ("qwen35moe.expert_feed_forward_length", 32),
        ("qwen35moe.expert_shared_feed_forward_length", 32),
    ] {
        moe_meta.insert(k.to_owned(), MV::U32(v));
    }
    let moe_adapter = ArchRegistry::resolve_gguf("qwen35moe").expect("resolve qwen35moe");
    let moe_spec = build_gguf_model_spec(moe_adapter, "qwen35moe", &moe_dims, &moe_meta)?;
    assert_eq!(moe_spec.layers[0].attention, AttentionKind::Kda);
    assert_eq!(moe_spec.layers[1].attention, AttentionKind::Kda);
    assert_eq!(moe_spec.layers[2].attention, AttentionKind::Kda);
    assert_eq!(moe_spec.layers[3].attention, AttentionKind::Gqa);
    assert!(matches!(moe_spec.mlp_cfgs.get(1), Some(MlpSpec::Moe(_))));

    let vocab = 32usize;
    let tensors = build_qwen35_dense_gguf_tensors(32, vocab, 64, 2, 16);
    let meta = vec![
        ("general.architecture", MV::String("qwen35".to_owned())),
        ("qwen35.block_count", MV::U32(4)),
        ("qwen35.embedding_length", MV::U32(32)),
        ("qwen35.context_length", MV::U32(128)),
        ("qwen35.vocab_size", MV::U32(32)),
        ("qwen35.feed_forward_length", MV::U32(64)),
        ("qwen35.attention.head_count", MV::U32(2)),
        ("qwen35.attention.head_count_kv", MV::U32(2)),
        ("qwen35.attention.key_length", MV::U32(16)),
        ("qwen35.full_attention_interval", MV::U32(4)),
        ("qwen35.ssm.conv_kernel", MV::U32(4)),
        ("qwen35.ssm.time_step_rank", MV::U32(2)),
        ("qwen35.ssm.inner_size", MV::U32(32)),
        ("qwen35.rope.dimension_count", MV::U32(8)),
    ];
    let refs: Vec<_> = tensors
        .iter()
        .map(|(n, d, gt, b)| (n.as_str(), d.as_slice(), *gt, b.as_slice()))
        .collect();
    let gguf_bytes = build_gguf_v3_bytes(&meta, &refs, 32)?;
    let store = Arc::new(GgufMappedStore::from_vec(gguf_bytes)?);
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());

    let model = load_model_from_gguf_store(cpu_dev, &store, None, None)?;
    assert_eq!(model.layers.len(), 4);
    assert!(matches!(model.layers[0].attention, AttentionModule::Kda(_)));
    assert!(matches!(model.layers[1].attention, AttentionModule::Kda(_)));
    assert!(matches!(model.layers[2].attention, AttentionModule::Kda(_)));
    assert!(matches!(model.layers[3].attention, AttentionModule::Gqa(_)));
    for layer in &model.layers {
        assert!(matches!(layer.mlp, MlpModule::Dense(_)));
    }
    let spec = model.spec();
    assert_eq!(spec.norm.kind, NormKind::RmsNorm);
    assert!((spec.rope.partial_rotary_factor - 0.5).abs() < 1e-6);

    let mut state = model.create_state();
    let mut logits = vec![0.0_f32; vocab];
    model.forward(&[3], &mut state, &mut logits)?;
    assert!(logits.iter().all(|v| v.is_finite()));
    assert!(logits.iter().any(|v| v.abs() > 1e-5));
    Ok(())
}

#[test]
fn test_l190b_gguf_gemma3_registration_spec_load_and_forward() -> Result<()> {
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let h = 32usize;
    let vocab = 32usize;
    let inter = 64usize;

    // Gemma 3 (6 layers: 5 sliding + 1 full, QK GemmaRmsNorm, GeluTanh, tied embeddings)
    let mut g3_tensors: Vec<(String, Vec<u64>, GT, Vec<u8>)> = vec![
        (
            "token_embd.weight".to_owned(),
            dims_u64(&[h, vocab]),
            GT::F32,
            seeded_f32_bytes(h * vocab, 201, 0.05),
        ),
        (
            "output_norm.weight".to_owned(),
            dims_u64(&[h]),
            GT::F32,
            f32_bytes(&vec![0.0_f32; h]),
        ),
    ];
    for l in 0..6usize {
        g3_tensors.extend([
            (
                format!("blk.{l}.attn_norm.weight"),
                dims_u64(&[h]),
                GT::F32,
                f32_bytes(&vec![0.0_f32; h]),
            ),
            (
                format!("blk.{l}.ffn_norm.weight"),
                dims_u64(&[h]),
                GT::F32,
                f32_bytes(&vec![0.0_f32; h]),
            ),
            (
                format!("blk.{l}.attn_q.weight"),
                dims_u64(&[h, h]),
                GT::F32,
                seeded_f32_bytes(h * h, 210 + l, 0.02),
            ),
            (
                format!("blk.{l}.attn_k.weight"),
                dims_u64(&[h, 16]),
                GT::F32,
                seeded_f32_bytes(h * 16, 220 + l, 0.02),
            ),
            (
                format!("blk.{l}.attn_v.weight"),
                dims_u64(&[h, 16]),
                GT::F32,
                seeded_f32_bytes(h * 16, 230 + l, 0.02),
            ),
            (
                format!("blk.{l}.attn_output.weight"),
                dims_u64(&[h, h]),
                GT::F32,
                seeded_f32_bytes(h * h, 240 + l, 0.02),
            ),
            (
                format!("blk.{l}.attn_q_norm.weight"),
                dims_u64(&[16]),
                GT::F32,
                f32_bytes(&vec![0.0_f32; 16]),
            ),
            (
                format!("blk.{l}.attn_k_norm.weight"),
                dims_u64(&[16]),
                GT::F32,
                f32_bytes(&vec![0.0_f32; 16]),
            ),
            (
                format!("blk.{l}.ffn_gate.weight"),
                dims_u64(&[h, inter]),
                GT::F32,
                seeded_f32_bytes(h * inter, 250 + l, 0.02),
            ),
            (
                format!("blk.{l}.ffn_up.weight"),
                dims_u64(&[h, inter]),
                GT::F32,
                seeded_f32_bytes(h * inter, 260 + l, 0.02),
            ),
            (
                format!("blk.{l}.ffn_down.weight"),
                dims_u64(&[inter, h]),
                GT::F32,
                seeded_f32_bytes(inter * h, 270 + l, 0.02),
            ),
        ]);
    }
    let g3_meta = vec![
        ("general.architecture", MV::String("gemma3".to_owned())),
        ("gemma3.block_count", MV::U32(6)),
        ("gemma3.embedding_length", MV::U32(32)),
        ("gemma3.context_length", MV::U32(256)),
        ("gemma3.vocab_size", MV::U32(32)),
        ("gemma3.feed_forward_length", MV::U32(64)),
        ("gemma3.attention.head_count", MV::U32(2)),
        ("gemma3.attention.head_count_kv", MV::U32(1)),
        ("gemma3.attention.key_length", MV::U32(16)),
        ("gemma3.attention.sliding_window", MV::U32(64)),
        ("gemma3.attention.sliding_window_pattern", MV::U32(6)),
    ];
    let g3_refs: Vec<_> = g3_tensors
        .iter()
        .map(|(n, d, gt, b)| (n.as_str(), d.as_slice(), *gt, b.as_slice()))
        .collect();
    let g3_store = Arc::new(GgufMappedStore::from_vec(build_gguf_v3_bytes(
        &g3_meta, &g3_refs, 32,
    )?)?);
    let g3_model = load_model_from_gguf_store(cpu_dev, &g3_store, None, None)?;
    let g3_spec = g3_model.spec();
    assert_eq!(g3_spec.norm.kind, NormKind::GemmaRmsNorm);
    assert!(matches!(
        g3_spec.mlp_cfgs.first(),
        Some(MlpSpec::Dense(d)) if d.act == ActKind::GeluTanh
    ));
    assert_eq!(g3_spec.attn_cfgs.len(), 2);
    assert_eq!(g3_spec.layers[0].attn_cfg.get(), 0); // sliding
    assert_eq!(g3_spec.layers[4].attn_cfg.get(), 0); // sliding
    assert_eq!(g3_spec.layers[5].attn_cfg.get(), 1); // full
    assert!(matches!(
        g3_spec.attn_cfgs[0],
        AttentionSpec::Gqa(ref g)
            if g.sliding_window.map(flm_common::WindowSize::get) == Some(64)
                && g.qk_norm == Some(NormKind::GemmaRmsNorm)
    ));
    assert!(matches!(
        g3_spec.attn_cfgs[1],
        AttentionSpec::Gqa(ref g) if g.sliding_window.is_none() && g.qk_norm == Some(NormKind::GemmaRmsNorm)
    ));
    let mut g3_state = g3_model.create_state();
    let mut g3_logits = vec![0.0_f32; vocab];
    g3_model.forward(&[2], &mut g3_state, &mut g3_logits)?;
    assert!(g3_logits.iter().all(|v| v.is_finite()));
    assert!(g3_logits.iter().any(|v| v.abs() > 1e-5));
    Ok(())
}

#[test]
fn test_l190b_gguf_gemma4_registration_spec_load_and_forward() -> Result<()> {
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let h = 32usize;
    let vocab = 32usize;
    let inter = 64usize;

    // Gemma 4 (5 layers: 4 sliding [hd=16, kv=1] + 1 global full [hd=32, kv=2, k_eq_v omitting attn_v])
    let mut g4_tensors: Vec<(String, Vec<u64>, GT, Vec<u8>)> = vec![
        (
            "token_embd.weight".to_owned(),
            dims_u64(&[h, vocab]),
            GT::F32,
            seeded_f32_bytes(h * vocab, 301, 0.05),
        ),
        (
            "output_norm.weight".to_owned(),
            dims_u64(&[h]),
            GT::F32,
            f32_bytes(&vec![0.0_f32; h]),
        ),
    ];
    for l in 0..5usize {
        let is_full = l == 4;
        let hd = if is_full { 32usize } else { 16usize };
        let kv_heads = if is_full { 2usize } else { 1usize };
        let q_dim = 2 * hd;
        let kv_dim = kv_heads * hd;
        g4_tensors.extend([
            (
                format!("blk.{l}.attn_norm.weight"),
                dims_u64(&[h]),
                GT::F32,
                f32_bytes(&vec![0.0_f32; h]),
            ),
            (
                format!("blk.{l}.post_attention_norm.weight"),
                dims_u64(&[h]),
                GT::F32,
                f32_bytes(&vec![0.0_f32; h]),
            ),
            (
                format!("blk.{l}.attn_q.weight"),
                dims_u64(&[h, q_dim]),
                GT::F32,
                seeded_f32_bytes(h * q_dim, 310 + l, 0.02),
            ),
            (
                format!("blk.{l}.attn_k.weight"),
                dims_u64(&[h, kv_dim]),
                GT::F32,
                seeded_f32_bytes(h * kv_dim, 320 + l, 0.02),
            ),
            (
                format!("blk.{l}.attn_output.weight"),
                dims_u64(&[q_dim, h]),
                GT::F32,
                seeded_f32_bytes(q_dim * h, 340 + l, 0.02),
            ),
            (
                format!("blk.{l}.attn_q_norm.weight"),
                dims_u64(&[hd]),
                GT::F32,
                f32_bytes(&vec![0.0_f32; hd]),
            ),
            (
                format!("blk.{l}.attn_k_norm.weight"),
                dims_u64(&[hd]),
                GT::F32,
                f32_bytes(&vec![0.0_f32; hd]),
            ),
            (
                format!("blk.{l}.ffn_gate.weight"),
                dims_u64(&[h, inter]),
                GT::F32,
                seeded_f32_bytes(h * inter, 350 + l, 0.02),
            ),
            (
                format!("blk.{l}.ffn_up.weight"),
                dims_u64(&[h, inter]),
                GT::F32,
                seeded_f32_bytes(h * inter, 360 + l, 0.02),
            ),
            (
                format!("blk.{l}.ffn_down.weight"),
                dims_u64(&[inter, h]),
                GT::F32,
                seeded_f32_bytes(inter * h, 370 + l, 0.02),
            ),
        ]);
        // Omit attn_v on layer 4 to verify Gemma 4 `k_eq_v` fallback
        if !is_full {
            g4_tensors.push((
                format!("blk.{l}.attn_v.weight"),
                dims_u64(&[h, kv_dim]),
                GT::F32,
                seeded_f32_bytes(h * kv_dim, 330 + l, 0.02),
            ));
        }
    }
    let g4_meta = vec![
        ("general.architecture", MV::String("gemma4".to_owned())),
        ("gemma4.block_count", MV::U32(5)),
        ("gemma4.embedding_length", MV::U32(32)),
        ("gemma4.context_length", MV::U32(256)),
        ("gemma4.vocab_size", MV::U32(32)),
        ("gemma4.feed_forward_length", MV::U32(64)),
        ("gemma4.attention.head_count", MV::U32(2)),
        ("gemma4.attention.head_count_kv", MV::U32(2)),
        ("gemma4.attention.head_count_kv_swa", MV::U32(1)),
        ("gemma4.attention.key_length", MV::U32(32)),
        ("gemma4.attention.key_length_swa", MV::U32(16)),
        ("gemma4.attention.sliding_window", MV::U32(64)),
        ("gemma4.full_attention_interval", MV::U32(5)),
    ];
    let g4_refs: Vec<_> = g4_tensors
        .iter()
        .map(|(n, d, gt, b)| (n.as_str(), d.as_slice(), *gt, b.as_slice()))
        .collect();
    let g4_store = Arc::new(GgufMappedStore::from_vec(build_gguf_v3_bytes(
        &g4_meta, &g4_refs, 32,
    )?)?);
    let g4_model = load_model_from_gguf_store(cpu_dev, &g4_store, None, None)?;
    let g4_spec = g4_model.spec();
    assert_eq!(g4_spec.norm.kind, NormKind::GemmaRmsNorm);
    assert_eq!(g4_spec.layers[0].attn_cfg.get(), 0);
    assert_eq!(g4_spec.layers[3].attn_cfg.get(), 0);
    assert_eq!(g4_spec.layers[4].attn_cfg.get(), 1);
    assert!(matches!(
        g4_spec.attn_cfgs[0],
        AttentionSpec::Gqa(ref g)
            if g.head_dim == 16
                && g.kv_heads.get() == 1
                && g.sliding_window.map(flm_common::WindowSize::get) == Some(64)
    ));
    assert!(matches!(
        g4_spec.attn_cfgs[1],
        AttentionSpec::Gqa(ref g) if g.head_dim == 32 && g.kv_heads.get() == 2 && g.sliding_window.is_none()
    ));
    let mut g4_state = g4_model.create_state();
    let mut g4_logits = vec![0.0_f32; vocab];
    g4_model.forward(&[2], &mut g4_state, &mut g4_logits)?;
    assert!(g4_logits.iter().all(|v| v.is_finite()));
    assert!(g4_logits.iter().any(|v| v.abs() > 1e-5));
    Ok(())
}

#[test]
fn test_l190b_fp8_zero_dim_no_panic_and_qwen35_zero_ssm_inner_guard() -> Result<()> {
    // 1. Zero-column (`in_features == 0`) with PerRow, PerCol, Block2D, PerTensor, and unscaled:
    //    must return Ok(Vec::new()) and NEVER panic in `chunks_exact(0)`.
    let per_row_scales = [1.0_f32; 4];
    let block_scales = [1.0_f32; 2];
    let scalar_scale = [1.0_f32];
    assert_eq!(
        dequant_fp8_tensor(
            flm_common::DType::F8E4M3,
            &[],
            4,
            0,
            Some((&per_row_scales, &[4, 1])),
            None,
        )?,
        Vec::<f32>::new()
    );
    assert_eq!(
        dequant_fp8_tensor(
            flm_common::DType::F8E4M3,
            &[],
            4,
            0,
            Some((&[], &[1, 0])),
            None,
        )?,
        Vec::<f32>::new()
    );
    assert_eq!(
        dequant_fp8_tensor(
            flm_common::DType::F8E4M3,
            &[],
            4,
            0,
            Some((&block_scales, &[2, 1])),
            None,
        )?,
        Vec::<f32>::new()
    );
    assert_eq!(
        dequant_fp8_tensor(
            flm_common::DType::F8E4M3,
            &[],
            4,
            0,
            Some((&scalar_scale, &[1])),
            None,
        )?,
        Vec::<f32>::new()
    );
    assert_eq!(
        dequant_fp8_tensor(flm_common::DType::F8E5M2, &[], 4, 0, None, None)?,
        Vec::<f32>::new()
    );

    // 2. Zero-row (`out_features == 0`) with PerTensor, PerRow, and unscaled.
    assert_eq!(
        dequant_fp8_tensor(
            flm_common::DType::F8E4M3,
            &[],
            0,
            4,
            Some((&scalar_scale, &[1])),
            None,
        )?,
        Vec::<f32>::new()
    );
    assert_eq!(
        dequant_fp8_tensor(
            flm_common::DType::F8E4M3,
            &[],
            0,
            4,
            Some((&[], &[0, 1])),
            None,
        )?,
        Vec::<f32>::new()
    );
    assert_eq!(
        dequant_fp8_tensor(flm_common::DType::F8E4M3, &[], 0, 0, None, None)?,
        Vec::<f32>::new()
    );

    // 3. Mismatched non-empty payload for zero-dim shape must return explicit Err (not panic).
    let mismatch_err =
        dequant_fp8_tensor(flm_common::DType::F8E4M3, &[0x38], 4, 0, None, None).unwrap_err();
    assert!(
        mismatch_err.to_string().contains("does not match"),
        "unexpected error for mismatched zero-dim payload: {mismatch_err}"
    );

    // 4. 3D FP8 tensor shape `[2, 3, 4]` through `load_fp8_tensor_as_f32` (`split_last` path).
    let fp8_3d = vec![0x38_u8; 2 * 3 * 4]; // 1.0 in F8E4M3FN
    let st_bytes = build_safetensors_bytes(&[
        ("tensor3d.weight", "F8_E4M3", &[2, 3, 4], &fp8_3d),
        (
            "tensor3d.weight_scale_inv",
            "F32",
            &[1],
            &f32_bytes(&[0.5_f32]),
        ),
    ]);
    let st = SafeTensors::from_bytes(st_bytes)?;
    let loaded_3d = load_fp8_tensor_as_f32(&st, "tensor3d.weight", None)?;
    assert_eq!(loaded_3d, vec![0.5_f32; 2 * 3 * 4]);

    // 5. GGUF qwen35 with `ssm.inner_size == 0` must never produce `KdaSpec.head_dim == 0`.
    let q35_dims = Dims {
        hidden_size: 64,
        vocab_size: 32,
        num_hidden_layers: 4,
        max_position_embeddings: 128,
        tie_word_embeddings: true,
    };
    let mut q35_meta = BTreeMap::new();
    for (k, v) in [
        ("qwen35.attention.head_count", 4u32),
        ("qwen35.attention.head_count_kv", 2),
        ("qwen35.attention.key_length", 16),
        ("qwen35.full_attention_interval", 4),
        ("qwen35.ssm.conv_kernel", 4),
        ("qwen35.ssm.time_step_rank", 4),
        ("qwen35.ssm.inner_size", 0),
    ] {
        q35_meta.insert(k.to_owned(), MV::U32(v));
    }
    let q35_adapter = ArchRegistry::resolve_gguf("qwen35").expect("resolve qwen35");
    let q35_spec = build_gguf_model_spec(q35_adapter, "qwen35", &q35_dims, &q35_meta)?;
    let kda_hd = match q35_spec.attn_cfgs.first() {
        Some(AttentionSpec::Kda(kda)) => kda.head_dim,
        other => panic!("expected KDA attention spec first, got {other:?}"),
    };
    assert_eq!(
        kda_hd, 16,
        "ssm.inner_size == 0 must fall back to non-zero head_dim, got {kda_hd}"
    );
    Ok(())
}
