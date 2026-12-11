//! `LoRA` / MLA / F32-GEMV parity tests for Metal decode kernels.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{CommandStream, Dispatch, layout::BindingType};

use super::{
    MetalF32GemvKind, MetalMlaKvBLoraKind, MetalMlaKvBLoraParams, MetalQmvKind, MetalQmvShape,
    get_or_compile_metal_f32_gemv_kernel, get_or_compile_metal_mla_kv_b_lora_kernel,
    get_or_compile_metal_qmv_kernel, metal_f32_gemv_grid, metal_qmv_grid,
    tests::{alloc_and_write, cpu_qmv_row, make_q4_weights, read_vec, try_metal_wgpu_device},
};
use crate::kernels::gemv_lora::{LoraDownBatchParams, QmvLoraEpilogueParams};

fn test_idx_f32(i: usize, modulus: usize) -> f32 {
    match u16::try_from(i % modulus) {
        Ok(v) => f32::from(v),
        Err(_err) => 0.0,
    }
}

#[test]
fn metal_qmv_lora_matches_cpu_reference() -> Result<()> {
    const RANK: usize = 16;
    let Some(dev) = try_metal_wgpu_device() else {
        return Ok(());
    };
    for (out_feat, in_feat, shape, accumulate, slot_rows) in [
        (37usize, 256usize, MetalQmvShape::Narrow, false, None),
        (131usize, 1536usize, MetalQmvShape::MidWide, true, None),
        (
            168usize,
            256usize,
            MetalQmvShape::MidWide,
            false,
            Some(32usize),
        ),
    ] {
        let (w_q, packed_sb) = make_q4_weights(out_feat, in_feat, 71);
        let x: Vec<f32> = (0..in_feat)
            .map(|i| ((test_idx_f32(i, 4096) * 0.13).sin()) * 0.6)
            .collect();
        let lora_offset = 16usize;
        let lora_scale = 0.75f32;
        let lora_z: Vec<f32> = (0..96)
            .map(|i| ((test_idx_f32(i, 4096) * 0.29).cos()) * 0.4)
            .collect();
        let lora_b: Vec<f32> = (0..out_feat * RANK)
            .map(|i| ((test_idx_f32(i, 4096) * 0.17).sin()) * 0.25)
            .collect();
        let init_y: Vec<f32> = (0..out_feat)
            .map(|i| {
                if accumulate {
                    0.5 + test_idx_f32(i, 4096) * 0.01
                } else {
                    0.0
                }
            })
            .collect();

        let x_buf = alloc_and_write(&dev, &x, BindingType::StorageReadOnly, "ql_x")?;
        let w_buf = alloc_and_write(&dev, &w_q, BindingType::StorageReadOnly, "ql_wq")?;
        let sb_buf = alloc_and_write(&dev, &packed_sb, BindingType::StorageReadOnly, "ql_sb")?;
        let y_buf = alloc_and_write(&dev, &init_y, BindingType::Storage, "ql_y")?;
        let z_buf = alloc_and_write(&dev, &lora_z, BindingType::StorageReadOnly, "ql_z")?;
        let b_buf = alloc_and_write(&dev, &lora_b, BindingType::StorageReadOnly, "ql_b")?;

        let out_u32 = u32::try_from(out_feat).map_err(|e| Error::Compute(e.to_string()))?;
        let in_u32 = u32::try_from(in_feat).map_err(|e| Error::Compute(e.to_string()))?;
        let off_u32 = match slot_rows {
            Some(sr) => {
                super::METAL_QMV_LORA_STRIDED_FLAG
                    | u32::try_from(sr).map_err(|e| Error::Compute(e.to_string()))?
            }
            None => u32::try_from(lora_offset).map_err(|e| Error::Compute(e.to_string()))?,
        };
        let params = QmvLoraEpilogueParams {
            out_features: if accumulate {
                out_u32 | 0x8000_0000
            } else {
                out_u32
            },
            in_features: in_u32,
            lora_scale,
            lora_offset: off_u32,
        };
        let kernel = get_or_compile_metal_qmv_kernel(&dev, MetalQmvKind::QmvLora { shape })?;
        let mut cmd = CommandStream::new(Arc::clone(&dev));
        cmd.begin().map_err(|e| Error::Compute(e.to_string()))?;
        cmd.dispatch_with(
            kernel.as_ref(),
            metal_qmv_grid(out_u32, shape),
            &[&x_buf, &w_buf, &sb_buf, &y_buf, &z_buf, &b_buf],
            bytemuck::bytes_of(&params),
        )
        .map_err(|e| Error::Compute(e.to_string()))?;
        cmd.submit_and_wait()
            .map_err(|e| Error::Compute(e.to_string()))?;
        let got = read_vec::<f32>(&y_buf, out_feat)?;
        for r in 0..out_feat {
            let base = cpu_qmv_row(&w_q, &packed_sb, &x, r, in_feat);
            let z_off = slot_rows.map_or(lora_offset, |sr| r.div_euclid(sr) * RANK);
            let mut ldot = 0.0f32;
            for k in 0..RANK {
                ldot += lora_z[z_off + k] * lora_b[r * RANK + k];
            }
            let expected = (if accumulate { init_y[r] } else { 0.0 }) + base + ldot * lora_scale;
            let err = (got[r] - expected).abs();
            assert!(
                err < 2e-3,
                "metal_qmv_lora ({shape:?}, acc={accumulate}) row {r}: got={} expected={} err={err}",
                got[r],
                expected
            );
        }
    }
    Ok(())
}

#[test]
fn metal_mla_kv_b_lora_matches_cpu_reference() -> Result<()> {
    const HEADS: usize = 16;
    const QK_HEAD: usize = 192;
    const NOPE: usize = 128;
    const KV_RANK: usize = 512;
    const LATENT: usize = 576;
    const V_DIM: usize = 128;
    const RANK: usize = 16;
    const B_K_STRIDE: usize = (RANK * NOPE + 63) & !63;
    const B_V_STRIDE: usize = (V_DIM * RANK + 63) & !63;
    let Some(dev) = try_metal_wgpu_device() else {
        return Ok(());
    };
    let scale = 0.5f32;

    let q_full: Vec<f32> = (0..HEADS * QK_HEAD)
        .map(|i| ((test_idx_f32(i, 2048) * 0.07).sin()) * 0.5)
        .collect();
    let b_k_t: Vec<f32> = (0..HEADS * B_K_STRIDE)
        .map(|i| ((test_idx_f32(i, 2048) * 0.11).cos()) * 0.2)
        .collect();
    let a_t: Vec<f32> = (0..KV_RANK * RANK)
        .map(|i| ((test_idx_f32(i, 2048) * 0.19).sin()) * 0.3)
        .collect();
    let init_q_abs: Vec<f32> = (0..HEADS * LATENT)
        .map(|i| test_idx_f32(i, 64) * 0.01)
        .collect();

    let query_buf = alloc_and_write(&dev, &q_full, BindingType::StorageReadOnly, "ml_q")?;
    let bk_transposed_buf = alloc_and_write(&dev, &b_k_t, BindingType::StorageReadOnly, "ml_bk")?;
    let absorb_at_buf = alloc_and_write(&dev, &a_t, BindingType::StorageReadOnly, "ml_at")?;
    let absorbed_q_buf = alloc_and_write(&dev, &init_q_abs, BindingType::Storage, "ml_qa")?;
    let absorb_k = get_or_compile_metal_mla_kv_b_lora_kernel(&dev, MetalMlaKvBLoraKind::AbsorbQ)?;
    let absorb_p = MetalMlaKvBLoraParams {
        num_heads: 16,
        qk_head_dim: 192,
        inner_dim: 128,
        kv_lora_rank: 512,
        latent_cache_dim: 576,
        rank: 16,
        b_stride_elems: u32::try_from(B_K_STRIDE).map_err(|e| Error::Compute(e.to_string()))?,
        scale,
    };
    let mut cmd = CommandStream::new(Arc::clone(&dev));
    cmd.begin().map_err(|e| Error::Compute(e.to_string()))?;
    cmd.dispatch_with(
        absorb_k.as_ref(),
        Dispatch::linear(16),
        &[
            &query_buf,
            &bk_transposed_buf,
            &absorb_at_buf,
            &absorbed_q_buf,
        ],
        bytemuck::bytes_of(&absorb_p),
    )
    .map_err(|e| Error::Compute(e.to_string()))?;
    cmd.submit_and_wait()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let got_qa = read_vec::<f32>(&absorbed_q_buf, HEADS * LATENT)?;
    for h in 0..HEADS {
        let mut z = [0.0f32; RANK];
        for (r, zr) in z.iter_mut().enumerate() {
            for k in 0..NOPE {
                *zr += q_full[h * QK_HEAD + k] * b_k_t[h * B_K_STRIDE + r * NOPE + k];
            }
        }
        for c in 0..LATENT {
            let mut expected = init_q_abs[h * LATENT + c];
            if c < KV_RANK {
                let mut acc = 0.0f32;
                for (r, &zr) in z.iter().enumerate() {
                    acc += zr * a_t[c * RANK + r];
                }
                expected += scale * acc;
            }
            let err = (got_qa[h * LATENT + c] - expected).abs();
            assert!(
                err < 1e-4,
                "absorb_q h={h} c={c}: got={} exp={expected}",
                got_qa[h * LATENT + c]
            );
        }
    }

    let c_weighted: Vec<f32> = (0..HEADS * KV_RANK)
        .map(|i| ((test_idx_f32(i, 2048) * 0.09).cos()) * 0.4)
        .collect();
    let a_mat: Vec<f32> = (0..RANK * KV_RANK)
        .map(|i| ((test_idx_f32(i, 2048) * 0.13).sin()) * 0.2)
        .collect();
    let b_v: Vec<f32> = (0..HEADS * B_V_STRIDE)
        .map(|i| ((test_idx_f32(i, 2048) * 0.23).cos()) * 0.3)
        .collect();
    let init_attn: Vec<f32> = (0..HEADS * V_DIM)
        .map(|i| test_idx_f32(i, 64) * 0.02)
        .collect();

    let cw_buf = alloc_and_write(&dev, &c_weighted, BindingType::StorageReadOnly, "ml_cw")?;
    let val_down_a_buf = alloc_and_write(&dev, &a_mat, BindingType::StorageReadOnly, "ml_a")?;
    let val_up_bv_buf = alloc_and_write(&dev, &b_v, BindingType::StorageReadOnly, "ml_bv")?;
    let out_buf = alloc_and_write(&dev, &init_attn, BindingType::Storage, "ml_out")?;
    let val_k = get_or_compile_metal_mla_kv_b_lora_kernel(&dev, MetalMlaKvBLoraKind::ValueOut)?;
    let val_p = MetalMlaKvBLoraParams {
        num_heads: 16,
        qk_head_dim: 0,
        inner_dim: 128,
        kv_lora_rank: 512,
        latent_cache_dim: 0,
        rank: 16,
        b_stride_elems: u32::try_from(B_V_STRIDE).map_err(|e| Error::Compute(e.to_string()))?,
        scale,
    };
    let mut cmd2 = CommandStream::new(Arc::clone(&dev));
    cmd2.begin().map_err(|e| Error::Compute(e.to_string()))?;
    cmd2.dispatch_with(
        val_k.as_ref(),
        Dispatch::linear(16),
        &[&cw_buf, &val_down_a_buf, &val_up_bv_buf, &out_buf],
        bytemuck::bytes_of(&val_p),
    )
    .map_err(|e| Error::Compute(e.to_string()))?;
    cmd2.submit_and_wait()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let got_out = read_vec::<f32>(&out_buf, HEADS * V_DIM)?;
    for h in 0..HEADS {
        let mut z = [0.0f32; RANK];
        for (r, zr) in z.iter_mut().enumerate() {
            for k in 0..KV_RANK {
                *zr += c_weighted[h * KV_RANK + k] * a_mat[r * KV_RANK + k];
            }
        }
        for d in 0..V_DIM {
            let mut acc = 0.0f32;
            for (r, &zr) in z.iter().enumerate() {
                acc += zr * b_v[h * B_V_STRIDE + d * RANK + r];
            }
            let expected = init_attn[h * V_DIM + d] + scale * acc;
            let err = (got_out[h * V_DIM + d] - expected).abs();
            assert!(
                err < 1e-4,
                "value_out h={h} d={d}: got={} exp={expected}",
                got_out[h * V_DIM + d]
            );
        }
    }
    Ok(())
}

#[test]
fn metal_f32_gemv_router_and_lora_down_match_cpu_reference() -> Result<()> {
    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct RouterGemvParams {
        hidden_dim: u32,
        routed_scaling: f32,
        topk_group: u32,
        router_denom_eps: f32,
        slot_base: u32,
        num_experts: u32,
        is_softmax: u32,
        top_k: u32,
    }
    let Some(dev) = try_metal_wgpu_device() else {
        return Ok(());
    };
    for (rows, cols) in [(128usize, 1536usize), (13usize, 131usize)] {
        let x: Vec<f32> = (0..cols)
            .map(|i| ((test_idx_f32(i, 4096) * 0.11).sin()) * 0.5)
            .collect();
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((test_idx_f32(i, 2048) * 0.07).cos()) * 0.2)
            .collect();
        let x_buf = alloc_and_write(&dev, &x, BindingType::StorageReadOnly, "rg_x")?;
        let w_buf = alloc_and_write(&dev, &w, BindingType::StorageReadOnly, "rg_w")?;
        let y_buf = alloc_and_write(&dev, &vec![0.0f32; rows], BindingType::Storage, "rg_y")?;
        let rows_u32 = u32::try_from(rows).map_err(|e| Error::Compute(e.to_string()))?;
        let cols_u32 = u32::try_from(cols).map_err(|e| Error::Compute(e.to_string()))?;
        let rp = RouterGemvParams {
            hidden_dim: cols_u32,
            routed_scaling: 1.0,
            topk_group: 4,
            router_denom_eps: 1e-6,
            slot_base: 0,
            num_experts: rows_u32,
            is_softmax: 0,
            top_k: 8,
        };
        let rk = get_or_compile_metal_f32_gemv_kernel(&dev, MetalF32GemvKind::MoeRouterLogits)?;
        let mut cmd = CommandStream::new(Arc::clone(&dev));
        cmd.begin().map_err(|e| Error::Compute(e.to_string()))?;
        cmd.dispatch_with(
            rk.as_ref(),
            metal_f32_gemv_grid(rows_u32),
            &[&x_buf, &w_buf, &y_buf],
            bytemuck::bytes_of(&rp),
        )
        .map_err(|e| Error::Compute(e.to_string()))?;
        cmd.submit_and_wait()
            .map_err(|e| Error::Compute(e.to_string()))?;
        let got = read_vec::<f32>(&y_buf, rows)?;
        for r in 0..rows {
            let expected: f32 = (0..cols).map(|k| w[r * cols + k] * x[k]).sum();
            assert!(
                (got[r] - expected).abs() < 2e-4,
                "metal_f32_gemv router ({rows}x{cols}) r={r}: got={} exp={expected}",
                got[r]
            );
        }
    }

    let in_f = 1536usize;
    let rank = 16usize;
    let offset = 32usize;
    let x: Vec<f32> = (0..in_f)
        .map(|i| ((test_idx_f32(i, 4096) * 0.13).cos()) * 0.5)
        .collect();
    let a: Vec<f32> = (0..rank * in_f)
        .map(|i| ((test_idx_f32(i, 2048) * 0.05).sin()) * 0.3)
        .collect();
    let x_buf = alloc_and_write(&dev, &x, BindingType::StorageReadOnly, "ld_x")?;
    let a_buf = alloc_and_write(&dev, &a, BindingType::StorageReadOnly, "ld_a")?;
    let z_buf = alloc_and_write(&dev, &vec![-1.0f32; 64], BindingType::Storage, "ld_z")?;
    let lp = LoraDownBatchParams {
        in_features: 1536,
        total_rank_rows: 16,
        pad0: 32,
        pad1: 64,
    };
    let lk = get_or_compile_metal_f32_gemv_kernel(&dev, MetalF32GemvKind::LoraDownBatch)?;
    let mut cmd = CommandStream::new(Arc::clone(&dev));
    cmd.begin().map_err(|e| Error::Compute(e.to_string()))?;
    cmd.dispatch_with(
        lk.as_ref(),
        metal_f32_gemv_grid(16),
        &[&x_buf, &a_buf, &z_buf],
        bytemuck::bytes_of(&lp),
    )
    .map_err(|e| Error::Compute(e.to_string()))?;
    cmd.submit_and_wait()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let got_z = read_vec::<f32>(&z_buf, 64)?;
    for r in 0..rank {
        let expected: f32 = (0..in_f).map(|k| a[r * in_f + k] * x[k]).sum();
        assert!(
            (got_z[offset + r] - expected).abs() < 2e-4,
            "metal_f32_gemv lora_down r={r}: got={} exp={expected}",
            got_z[offset + r]
        );
    }
    assert!((got_z[0] - (-1.0)).abs() < 1e-6);
    assert!((got_z[offset + rank] - (-1.0)).abs() < 1e-6);
    Ok(())
}
