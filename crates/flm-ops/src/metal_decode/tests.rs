use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{
    BufferDesc, CommandStream, ComputeDevice, Dispatch, ShaderType, TypedBuffer,
    layout::BindingType, wgpu::WgpuDevice,
};

use super::{
    MetalKdaDecodePlan, MetalMoeQmvKind, MetalQmvKind, MetalQmvShape,
    get_or_compile_metal_kda_decode_kernel, get_or_compile_metal_moe_qmv_kernel,
    get_or_compile_metal_qmv_kernel, metal_moe_qmv_grid, metal_qmv_grid, supports_metal_decode_msl,
};
use crate::kernels::qgemm::{GatherQmvParams, QmvParams, RmsnormQmvParams, SwigluDownProjParams};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SwigluDownParams {
    out_features: u32,
    in_features: u32,
    clip_alpha: f32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ClampedSwigluDownParams {
    out_features: u32,
    in_features: u32,
    clip_alpha: f32,
    flags: u32,
    swiglu_limit: f32,
    reserved_0: u32,
    reserved_1: u32,
    reserved_2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct KdaFusedParams {
    num_heads: u32,
    scale: f32,
    qk_eps: f32,
    lower_bound: f32,
    o_norm_eps: f32,
    flags: u32,
    head_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct KdaRecurrentParams {
    num_heads: u32,
    head_dim: u32,
    eps: f32,
    use_silu: u32,
}

pub(super) fn try_metal_wgpu_device() -> Option<Arc<dyn ComputeDevice>> {
    match WgpuDevice::new() {
        Ok(dev) if supports_metal_decode_msl(&dev) => Some(Arc::new(dev)),
        Ok(_) => None,
        Err(err) => {
            tracing::debug!(error = %err, "wgpu Metal device unavailable for metal_decode test");
            None
        }
    }
}

pub(super) fn alloc_and_write<T: Pod + ShaderType + Send + Sync + 'static>(
    dev: &Arc<dyn ComputeDevice>,
    data: &[T],
    binding_type: BindingType,
    label: &'static str,
) -> Result<TypedBuffer<T>> {
    let bytes = bytemuck::cast_slice(data);
    let size = u64::try_from(bytes.len()).map_err(|e| Error::Compute(e.to_string()))?;
    let raw = dev
        .alloc(&BufferDesc {
            size_bytes: size.max(4),
            binding_type,
            host_visible: true,
            label: Some(label),
        })
        .map_err(|e| Error::Compute(e.to_string()))?;
    if !bytes.is_empty() {
        raw.write_bytes(0, bytes)
            .map_err(|e| Error::Compute(e.to_string()))?;
    }
    TypedBuffer::from_raw(raw, binding_type).map_err(|e| Error::Compute(e.to_string()))
}

pub(super) fn read_vec<T: Pod + ShaderType + Send + Sync + 'static>(
    buf: &TypedBuffer<T>,
    len: usize,
) -> Result<Vec<T>> {
    let mut out = vec![T::zeroed(); len];
    buf.device_buffer()
        .read_bytes(0, bytemuck::cast_slice_mut(&mut out))
        .map_err(|e| Error::Compute(e.to_string()))?;
    Ok(out)
}

fn f32_to_bf16_u16(v: f32) -> u16 {
    let [_, _, b2, b3] = v.to_bits().to_le_bytes();
    u16::from_le_bytes([b2, b3])
}

fn pack_bf16x2(scale: f32, bias: f32) -> u32 {
    u32::from(f32_to_bf16_u16(scale)) | (u32::from(f32_to_bf16_u16(bias)) << 16)
}

fn usize_to_f32_exact(val: usize) -> f32 {
    f32::from(u16::try_from(val).expect("test dimension/index fits in u16"))
}

pub(super) fn make_q4_weights(rows: usize, in_feat: usize, seed: u32) -> (Vec<u32>, Vec<u32>) {
    let u32_per_row = in_feat >> 3;
    let num_groups = in_feat >> 6;
    let mut w_q = vec![0u32; rows * u32_per_row];
    let mut packed_sb = vec![0u32; rows * num_groups];
    let mut state = seed.wrapping_add(0x9E37_79B9);
    let mut next_u32 = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for word in &mut w_q {
        *word = next_u32();
    }
    for sb in &mut packed_sb {
        let s_raw = (f32::from(next_u32().to_le_bytes()[0]) - 127.5) * 0.004;
        let b_raw = (f32::from(next_u32().to_le_bytes()[0]) - 127.5) * 0.006;
        *sb = pack_bf16x2(s_raw, b_raw);
    }
    (w_q, packed_sb)
}

pub(super) fn cpu_qmv_row(
    w_q: &[u32],
    packed_sb: &[u32],
    x: &[f32],
    row: usize,
    in_feat: usize,
) -> f32 {
    let u32_per_row = in_feat >> 3;
    let num_groups = in_feat >> 6;
    let mut acc = 0.0f32;
    for g in 0..num_groups {
        let sb = packed_sb[row * num_groups + g];
        let scale = f32::from_bits(sb << 16);
        let bias = f32::from_bits(sb & 0xFFFF_0000);
        let mut q_dot = 0.0f32;
        let mut x_sum = 0.0f32;
        for w_off in 0..8 {
            let word = w_q[row * u32_per_row + g * 8 + w_off];
            for n in 0..8 {
                let col = g * 64 + w_off * 8 + n;
                let [low_byte, ..] = (word >> (n * 4)).to_le_bytes();
                let nib = f32::from(low_byte & 0xF);
                q_dot += nib * x[col];
                x_sum += x[col];
            }
        }
        acc += scale * q_dot + bias * x_sum;
    }
    acc
}

pub(super) fn assert_close(got: &[f32], expected: &[f32], tol: f32, ctx: &str) {
    assert_eq!(got.len(), expected.len(), "{ctx}: len mismatch");
    let mut max_diff = 0.0f32;
    for (idx, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
        let diff = (a - b).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        assert!(
            diff <= tol,
            "{ctx}: idx={idx} got={a} expected={b} diff={diff} tol={tol}"
        );
    }
}

#[test]
fn test_metal_qmv_packed_and_rmsnorm_qmv_parity() -> Result<()> {
    let Some(dev) = try_metal_wgpu_device() else {
        return Ok(());
    };
    for (out_feat, in_feat, shape) in [
        (71usize, 128usize, MetalQmvShape::Narrow),
        (4101usize, 256usize, MetalQmvShape::MidWide),
        (137usize, 192usize, MetalQmvShape::VocabWide),
    ] {
        let x: Vec<f32> = (0..in_feat)
            .map(|i| (usize_to_f32_exact(i) * 0.137).sin() * 0.8)
            .collect();
        let norm_w: Vec<f32> = (0..in_feat)
            .map(|i| 0.75 + 0.25 * (usize_to_f32_exact(i) * 0.21).cos())
            .collect();
        let (w_q, packed_sb) = make_q4_weights(out_feat, in_feat, 17);
        let init_y: Vec<f32> = (0..out_feat)
            .map(|i| (usize_to_f32_exact(i) * 0.05).cos())
            .collect();

        let x_buf = alloc_and_write(&dev, &x, BindingType::StorageReadOnly, "mq_x")?;
        let nw_buf = alloc_and_write(&dev, &norm_w, BindingType::StorageReadOnly, "mq_nw")?;
        let w_buf = alloc_and_write(&dev, &w_q, BindingType::StorageReadOnly, "mq_wq")?;
        let sb_buf = alloc_and_write(&dev, &packed_sb, BindingType::StorageReadOnly, "mq_sb")?;
        let y_buf = alloc_and_write(&dev, &init_y, BindingType::Storage, "mq_y")?;

        // 1. QMV overwrite & accumulate
        let qmv_k = get_or_compile_metal_qmv_kernel(&dev, MetalQmvKind::Qmv { shape })?;
        let out_u32 = u32::try_from(out_feat).map_err(|e| Error::Compute(e.to_string()))?;
        let in_u32 = u32::try_from(in_feat).map_err(|e| Error::Compute(e.to_string()))?;
        let grid = metal_qmv_grid(out_u32, shape);

        let params = QmvParams {
            out_features: out_u32,
            in_features: in_u32,
        };
        let mut cmd = CommandStream::new(Arc::clone(&dev));
        cmd.begin().map_err(|e| Error::Compute(e.to_string()))?;
        cmd.dispatch_with(
            qmv_k.as_ref(),
            grid,
            &[&x_buf, &w_buf, &sb_buf, &y_buf],
            bytemuck::bytes_of(&params),
        )
        .map_err(|e| Error::Compute(e.to_string()))?;
        cmd.submit_and_wait()
            .map_err(|e| Error::Compute(e.to_string()))?;
        let got = read_vec::<f32>(&y_buf, out_feat)?;
        let exp: Vec<f32> = (0..out_feat)
            .map(|r| cpu_qmv_row(&w_q, &packed_sb, &x, r, in_feat))
            .collect();
        assert_close(&got, &exp, 2e-4, "metal_qmv overwrite");

        let params_acc = QmvParams {
            out_features: out_u32 | 0x8000_0000,
            in_features: in_u32,
        };
        let mut cmd = CommandStream::new(Arc::clone(&dev));
        cmd.begin().map_err(|e| Error::Compute(e.to_string()))?;
        cmd.dispatch_with(
            qmv_k.as_ref(),
            grid,
            &[&x_buf, &w_buf, &sb_buf, &y_buf],
            bytemuck::bytes_of(&params_acc),
        )
        .map_err(|e| Error::Compute(e.to_string()))?;
        cmd.submit_and_wait()
            .map_err(|e| Error::Compute(e.to_string()))?;
        let got_acc = read_vec::<f32>(&y_buf, out_feat)?;
        let exp_acc: Vec<f32> = exp.iter().map(|v| v * 2.0).collect();
        assert_close(&got_acc, &exp_acc, 4e-4, "metal_qmv accumulate");

        // 2. RMSNorm + QMV
        let eps = 1e-6f32;
        let rms_k = get_or_compile_metal_qmv_kernel(&dev, MetalQmvKind::RmsnormQmv { shape })?;
        let rms_params = RmsnormQmvParams {
            out_features: out_u32,
            in_features: in_u32,
            eps,
        };
        let mut cmd = CommandStream::new(Arc::clone(&dev));
        cmd.begin().map_err(|e| Error::Compute(e.to_string()))?;
        cmd.dispatch_with(
            rms_k.as_ref(),
            grid,
            &[&x_buf, &nw_buf, &w_buf, &sb_buf, &y_buf],
            bytemuck::bytes_of(&rms_params),
        )
        .map_err(|e| Error::Compute(e.to_string()))?;
        cmd.submit_and_wait()
            .map_err(|e| Error::Compute(e.to_string()))?;
        let got_rms = read_vec::<f32>(&y_buf, out_feat)?;
        let sum_sq: f32 = x.iter().map(|v| v * v).sum();
        let inv_rms = 1.0 / (sum_sq / usize_to_f32_exact(in_feat) + eps).sqrt();
        let x_norm: Vec<f32> = x
            .iter()
            .zip(norm_w.iter())
            .map(|(&xi, &wi)| (xi * inv_rms) * wi)
            .collect();
        let exp_rms: Vec<f32> = (0..out_feat)
            .map(|r| cpu_qmv_row(&w_q, &packed_sb, &x_norm, r, in_feat))
            .collect();
        assert_close(&got_rms, &exp_rms, 2e-4, "metal_rmsnorm_qmv");
    }
    Ok(())
}

#[test]
fn test_metal_swiglu_down_packed_variants_and_trap_t1_clip() -> Result<()> {
    let Some(dev) = try_metal_wgpu_device() else {
        return Ok(());
    };
    let out_feat = 73usize;
    let in_feat = 192usize;
    let out_u32 = u32::try_from(out_feat).map_err(|e| Error::Compute(e.to_string()))?;
    let in_u32 = u32::try_from(in_feat).map_err(|e| Error::Compute(e.to_string()))?;
    let gate: Vec<f32> = (0..in_feat)
        .map(|i| (usize_to_f32_exact(i) * 0.19).sin() * 3.5)
        .collect();
    let up: Vec<f32> = (0..in_feat)
        .map(|i| (usize_to_f32_exact(i) * 0.27).cos() * 2.5)
        .collect();
    let (w_q, packed_sb) = make_q4_weights(out_feat, in_feat, 99);
    let init_y: Vec<f32> = (0..out_feat)
        .map(|i| usize_to_f32_exact(i) * 0.01 - 0.3)
        .collect();

    let g_buf = alloc_and_write(&dev, &gate, BindingType::StorageReadOnly, "ms_g")?;
    let u_buf = alloc_and_write(&dev, &up, BindingType::StorageReadOnly, "ms_u")?;
    let w_buf = alloc_and_write(&dev, &w_q, BindingType::StorageReadOnly, "ms_wq")?;
    let sb_buf = alloc_and_write(&dev, &packed_sb, BindingType::StorageReadOnly, "ms_sb")?;
    let y_buf = alloc_and_write(&dev, &init_y, BindingType::Storage, "ms_y")?;
    let fc_buf = alloc_and_write(&dev, &[0u32], BindingType::Storage, "ms_fc")?;

    // 1. Standard SwiGLU + accumulate + clip
    let k_swiglu = get_or_compile_metal_qmv_kernel(
        &dev,
        MetalQmvKind::SwigluDown {
            mid_wide: false,
            use_geglu: false,
            clamp_swiglu: false,
        },
    )?;
    let clip_alpha = 0.5f32;
    let params = SwigluDownParams {
        out_features: out_u32,
        in_features: in_u32,
        clip_alpha,
        flags: 3, // clip | accumulate
    };
    let mut cmd = CommandStream::new(Arc::clone(&dev));
    cmd.begin().map_err(|e| Error::Compute(e.to_string()))?;
    cmd.dispatch_with(
        k_swiglu.as_ref(),
        metal_qmv_grid(out_u32, MetalQmvShape::Narrow),
        &[&g_buf, &u_buf, &w_buf, &sb_buf, &y_buf, &fc_buf],
        bytemuck::bytes_of(&params),
    )
    .map_err(|e| Error::Compute(e.to_string()))?;
    cmd.submit_and_wait()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let got = read_vec::<f32>(&y_buf, out_feat)?;
    let fire = read_vec::<u32>(&fc_buf, 1)?[0];
    let act_swiglu: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    let mut exp_fire = 0u32;
    let exp: Vec<f32> = (0..out_feat)
        .map(|r| {
            let v = init_y[r] + cpu_qmv_row(&w_q, &packed_sb, &act_swiglu, r, in_feat);
            if v.abs() > clip_alpha {
                exp_fire += 1;
            }
            v.clamp(-clip_alpha, clip_alpha)
        })
        .collect();
    assert_close(&got, &exp, 4e-4, "metal_swiglu_down accum+clip");
    assert_eq!(fire, exp_fire, "Trap T1 fire_counter mismatch");

    // 2. GeGLU overwrite
    let k_geglu = get_or_compile_metal_qmv_kernel(
        &dev,
        MetalQmvKind::SwigluDown {
            mid_wide: false,
            use_geglu: true,
            clamp_swiglu: false,
        },
    )?;
    let params_geglu = SwigluDownParams {
        out_features: out_u32,
        in_features: in_u32,
        clip_alpha: 0.0,
        flags: 0,
    };
    let mut cmd = CommandStream::new(Arc::clone(&dev));
    cmd.begin().map_err(|e| Error::Compute(e.to_string()))?;
    cmd.dispatch_with(
        k_geglu.as_ref(),
        metal_qmv_grid(out_u32, MetalQmvShape::Narrow),
        &[&g_buf, &u_buf, &w_buf, &sb_buf, &y_buf, &fc_buf],
        bytemuck::bytes_of(&params_geglu),
    )
    .map_err(|e| Error::Compute(e.to_string()))?;
    cmd.submit_and_wait()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let got_geglu = read_vec::<f32>(&y_buf, out_feat)?;
    let act_geglu: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| {
            let inner = 0.797_884_6 * (g + 0.044_715 * g * g * g);
            let cx = inner.clamp(-10.0, 10.0);
            (g / (1.0 + (-2.0 * cx).exp())) * u
        })
        .collect();
    let exp_geglu: Vec<f32> = (0..out_feat)
        .map(|r| cpu_qmv_row(&w_q, &packed_sb, &act_geglu, r, in_feat))
        .collect();
    assert_close(&got_geglu, &exp_geglu, 4e-4, "metal_geglu_down");

    // 3. ClampedSwiGLU with NaN propagation -> Trap T1 zeroes output and fires counter
    let mut gate_nan = gate;
    gate_nan[0] = f32::NAN;
    let g_nan_buf = alloc_and_write(&dev, &gate_nan, BindingType::StorageReadOnly, "ms_gnan")?;
    let fc_zero = alloc_and_write(&dev, &[0u32], BindingType::Storage, "ms_fc2")?;
    let k_clamp = get_or_compile_metal_qmv_kernel(
        &dev,
        MetalQmvKind::SwigluDown {
            mid_wide: false,
            use_geglu: false,
            clamp_swiglu: true,
        },
    )?;
    let params_clamp = ClampedSwigluDownParams {
        out_features: out_u32,
        in_features: in_u32,
        clip_alpha: 100.0,
        flags: 1,
        swiglu_limit: 2.0,
        reserved_0: 0,
        reserved_1: 0,
        reserved_2: 0,
    };
    let mut cmd = CommandStream::new(Arc::clone(&dev));
    cmd.begin().map_err(|e| Error::Compute(e.to_string()))?;
    cmd.dispatch_with(
        k_clamp.as_ref(),
        metal_qmv_grid(out_u32, MetalQmvShape::Narrow),
        &[&g_nan_buf, &u_buf, &w_buf, &sb_buf, &y_buf, &fc_zero],
        bytemuck::bytes_of(&params_clamp),
    )
    .map_err(|e| Error::Compute(e.to_string()))?;
    cmd.submit_and_wait()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let got_nan = read_vec::<f32>(&y_buf, out_feat)?;
    let fire_nan = read_vec::<u32>(&fc_zero, 1)?[0];
    assert_eq!(fire_nan, out_u32, "NaN must trigger Trap T1 on every row");
    assert!(
        got_nan.iter().all(|&v| v == 0.0),
        "NaN rows must be sanitized to 0.0"
    );
    Ok(())
}

#[test]
fn test_metal_moe_qmv_flat_and_slot_pool_parity() -> Result<()> {
    let Some(dev) = try_metal_wgpu_device() else {
        return Ok(());
    };
    let num_experts = 4usize;
    let top_k = 3usize;
    let out_feat = 37usize;
    let in_feat = 128usize;
    let out_u32 = u32::try_from(out_feat).map_err(|e| Error::Compute(e.to_string()))?;
    let in_u32 = u32::try_from(in_feat).map_err(|e| Error::Compute(e.to_string()))?;
    let top_k_u32 = u32::try_from(top_k).map_err(|e| Error::Compute(e.to_string()))?;
    let num_exp_u32 = u32::try_from(num_experts).map_err(|e| Error::Compute(e.to_string()))?;

    let (w_all, sb_all) = make_q4_weights(num_experts * out_feat, in_feat, 303);
    let x: Vec<f32> = (0..in_feat)
        .map(|i| (usize_to_f32_exact(i) * 0.17).sin() * 0.6)
        .collect();
    // Slot 2 duplicates slot 0 -> must produce 0.0!
    let indices = [2u32, 0u32, 2u32];

    let x_buf = alloc_and_write(&dev, &x, BindingType::StorageReadOnly, "mm_x")?;
    let idx_buf = alloc_and_write(&dev, &indices, BindingType::StorageReadOnly, "mm_idx")?;
    let w_buf = alloc_and_write(&dev, &w_all, BindingType::StorageReadOnly, "mm_wq")?;
    let sb_buf = alloc_and_write(&dev, &sb_all, BindingType::StorageReadOnly, "mm_sb")?;
    let y_buf = alloc_and_write(
        &dev,
        &vec![99.0f32; top_k * out_feat],
        BindingType::Storage,
        "mm_y",
    )?;

    let k_gather = get_or_compile_metal_moe_qmv_kernel(&dev, MetalMoeQmvKind::GatherQmv)?;
    let gather_p = GatherQmvParams {
        out_features: out_u32,
        in_features: in_u32,
        top_k: top_k_u32,
        num_experts: num_exp_u32,
        slot_stride_words: 0,
        proj_w_offset_words: 0,
        proj_s_offset_bytes: 0,
        proj_b_offset_bytes: 0,
        window_base_slot: 0,
        window_slot_count: 0,
        overflow_slot_idx: num_exp_u32,
    };
    let mut cmd = CommandStream::new(Arc::clone(&dev));
    cmd.begin().map_err(|e| Error::Compute(e.to_string()))?;
    cmd.dispatch_with(
        k_gather.as_ref(),
        metal_moe_qmv_grid(out_u32, top_k_u32),
        &[&x_buf, &idx_buf, &w_buf, &sb_buf, &y_buf],
        bytemuck::bytes_of(&gather_p),
    )
    .map_err(|e| Error::Compute(e.to_string()))?;
    cmd.submit_and_wait()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let got_flat = read_vec::<f32>(&y_buf, top_k * out_feat)?;
    let mut exp_flat = vec![0.0f32; top_k * out_feat];
    for (k, &eid) in indices.iter().enumerate() {
        if k > 0 && eid == indices[0] {
            continue;
        }
        for r in 0..out_feat {
            exp_flat[k * out_feat + r] =
                cpu_qmv_row(&w_all, &sb_all, &x, (eid as usize) * out_feat + r, in_feat);
        }
    }
    assert_close(&got_flat, &exp_flat, 2e-4, "metal_moe gather flat+dup");

    // SlotPool SwiGLU down-projection test with interleaved weights + bf16 scales + bf16 biases
    let u32_per_row = in_feat >> 3;
    let num_groups = in_feat >> 6;
    let w_words_per_exp = out_feat * u32_per_row;
    let sb_half_words = (out_feat * num_groups).div_ceil(2);
    let proj_w_off_words = 3u32; // intentionally odd word offset to verify unaligned uint2 safety!
    let proj_scale_off_bytes = (proj_w_off_words as usize + w_words_per_exp) * 4;
    let proj_bias_off_bytes = proj_scale_off_bytes + sb_half_words * 4;
    let slot_stride_words = proj_bias_off_bytes.div_euclid(4) + sb_half_words + 1;
    let mut arena = vec![0u32; num_experts * slot_stride_words];
    for e in 0..num_experts {
        let base_w = e * slot_stride_words + (proj_w_off_words as usize);
        let src_w = e * w_words_per_exp;
        arena[base_w..base_w + w_words_per_exp]
            .copy_from_slice(&w_all[src_w..src_w + w_words_per_exp]);
        for grp in 0..(out_feat * num_groups) {
            let [lo0, lo1, hi0, hi1] = sb_all[e * out_feat * num_groups + grp].to_le_bytes();
            let s16 = u16::from_le_bytes([lo0, lo1]);
            let b16 = u16::from_le_bytes([hi0, hi1]);
            let s_byte = proj_scale_off_bytes + grp * 2;
            let b_byte = proj_bias_off_bytes + grp * 2;
            let s_word = e * slot_stride_words + (s_byte >> 2);
            let b_word = e * slot_stride_words + (b_byte >> 2);
            if (s_byte & 2) == 0 {
                arena[s_word] |= u32::from(s16);
            } else {
                arena[s_word] |= u32::from(s16) << 16;
            }
            if (b_byte & 2) == 0 {
                arena[b_word] |= u32::from(b16);
            } else {
                arena[b_word] |= u32::from(b16) << 16;
            }
        }
    }
    let gate_s: Vec<f32> = (0..top_k * in_feat)
        .map(|i| (usize_to_f32_exact(i) * 0.11).sin() * 2.0)
        .collect();
    let up_s: Vec<f32> = (0..top_k * in_feat)
        .map(|i| (usize_to_f32_exact(i) * 0.13).cos() * 1.5)
        .collect();
    let g_buf = alloc_and_write(&dev, &gate_s, BindingType::StorageReadOnly, "mm_g")?;
    let u_buf = alloc_and_write(&dev, &up_s, BindingType::StorageReadOnly, "mm_u")?;
    let arena_buf = alloc_and_write(&dev, &arena, BindingType::StorageReadOnly, "mm_arena")?;
    let dummy_sb = alloc_and_write(&dev, &[0u32; 4], BindingType::StorageReadOnly, "mm_dsb")?;
    let out_sp = alloc_and_write(
        &dev,
        &vec![0.0f32; top_k * out_feat],
        BindingType::Storage,
        "mm_outsp",
    )?;
    let k_down = get_or_compile_metal_moe_qmv_kernel(
        &dev,
        MetalMoeQmvKind::SwigluDown {
            clamp_swiglu: false,
        },
    )?;
    let down_p = SwigluDownProjParams {
        out_features: out_u32,
        in_features: in_u32,
        num_experts: num_exp_u32,
        slot_stride_words: u32::try_from(slot_stride_words)
            .map_err(|e| Error::Compute(e.to_string()))?,
        proj_w_offset_words: proj_w_off_words,
        proj_s_offset_bytes: u32::try_from(proj_scale_off_bytes)
            .map_err(|e| Error::Compute(e.to_string()))?,
        proj_b_offset_bytes: u32::try_from(proj_bias_off_bytes)
            .map_err(|e| Error::Compute(e.to_string()))?,
        window_base_slot: 0,
        window_slot_count: num_exp_u32,
        overflow_slot_idx: num_exp_u32,
        swiglu_limit: 0.0,
        reserved_align: 0,
    };
    let mut cmd = CommandStream::new(Arc::clone(&dev));
    cmd.begin().map_err(|e| Error::Compute(e.to_string()))?;
    cmd.dispatch_with(
        k_down.as_ref(),
        metal_moe_qmv_grid(out_u32, top_k_u32),
        &[&g_buf, &u_buf, &idx_buf, &arena_buf, &dummy_sb, &out_sp],
        bytemuck::bytes_of(&down_p),
    )
    .map_err(|e| Error::Compute(e.to_string()))?;
    cmd.submit_and_wait()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let got_sp = read_vec::<f32>(&out_sp, top_k * out_feat)?;
    let mut exp_sp = vec![0.0f32; top_k * out_feat];
    for (k, &eid) in indices.iter().enumerate() {
        if k > 0 && eid == indices[0] {
            continue;
        }
        let act: Vec<f32> = (0..in_feat)
            .map(|c| {
                let gv = gate_s[k * in_feat + c];
                let uv = up_s[k * in_feat + c];
                (gv / (1.0 + (-gv).exp())) * uv
            })
            .collect();
        for r in 0..out_feat {
            exp_sp[k * out_feat + r] = cpu_qmv_row(
                &w_all,
                &sb_all,
                &act,
                (eid as usize) * out_feat + r,
                in_feat,
            );
        }
    }
    assert_close(&got_sp, &exp_sp, 3e-4, "metal_moe swiglu_down slot_pool");
    Ok(())
}

struct KdaTestFixture {
    num_heads: usize,
    head_dim: usize,
    in_proj: Vec<f32>,
    q_conv_w: Vec<f32>,
    k_conv_w: Vec<f32>,
    v_conv_w: Vec<f32>,
    q_conv_state: Vec<f32>,
    k_conv_state: Vec<f32>,
    v_conv_state: Vec<f32>,
    a_log: [f32; 2],
    dt_bias: Vec<f32>,
    state_init: Vec<f32>,
    norm_w: Vec<f32>,
    scale: f32,
    qk_eps: f32,
    o_norm_eps: f32,
}

fn build_kda_test_fixture() -> KdaTestFixture {
    let num_heads = 2usize;
    let head_dim = 128usize;
    let proj = num_heads * head_dim;
    KdaTestFixture {
        num_heads,
        head_dim,
        in_proj: (0..(4 * proj + 2 * num_heads))
            .map(|i| (usize_to_f32_exact(i) * 0.073).sin() * 0.5)
            .collect(),
        q_conv_w: (0..proj * 4)
            .map(|i| (usize_to_f32_exact(i) * 0.11).cos() * 0.4)
            .collect(),
        k_conv_w: (0..proj * 4)
            .map(|i| (usize_to_f32_exact(i) * 0.13).sin() * 0.4)
            .collect(),
        v_conv_w: (0..proj * 4)
            .map(|i| (usize_to_f32_exact(i) * 0.17).cos() * 0.4)
            .collect(),
        q_conv_state: (0..proj * 3)
            .map(|i| (usize_to_f32_exact(i) * 0.05).sin() * 0.3)
            .collect(),
        k_conv_state: (0..proj * 3)
            .map(|i| (usize_to_f32_exact(i) * 0.09).cos() * 0.3)
            .collect(),
        v_conv_state: (0..proj * 3)
            .map(|i| (usize_to_f32_exact(i) * 0.06).sin() * 0.3)
            .collect(),
        a_log: [-1.2f32, -0.7f32],
        dt_bias: (0..proj)
            .map(|i| -0.3 + 0.002 * usize_to_f32_exact(i))
            .collect(),
        state_init: (0..num_heads * head_dim * head_dim)
            .map(|i| (usize_to_f32_exact(i) * 0.031).sin() * 0.1)
            .collect(),
        norm_w: (0..head_dim)
            .map(|i| 0.8 + 0.2 * (usize_to_f32_exact(i) * 0.09).cos())
            .collect(),
        scale: usize_to_f32_exact(head_dim).powf(-0.5),
        qk_eps: 1e-6f32,
        o_norm_eps: 1e-6f32,
    }
}

fn compute_kda_cpu_reference(fx: &KdaTestFixture) -> (Vec<f32>, Vec<f32>) {
    let proj = fx.num_heads * fx.head_dim;
    // CPU reference (compact Qwen flags = RMS | SOFTPLUS | SILU | COMPACT_F = 1 | 2 | 4 | 8 = 15)
    let mut expected_state_s = fx.state_init.clone();
    let mut expected_out_y = vec![0.0f32; proj];
    let silu = |val: f32| val / (1.0 + (-val).exp());
    for h in 0..fx.num_heads {
        let base = h * fx.head_dim;
        let mut qv = [0.0f32; 128];
        let mut kv = [0.0f32; 128];
        let mut vv = [0.0f32; 128];
        let mut dv = [0.0f32; 128];
        for t in 0..fx.head_dim {
            let c = base + t;
            qv[t] = silu(
                fx.q_conv_state[c * 3] * fx.q_conv_w[c * 4]
                    + fx.q_conv_state[c * 3 + 1] * fx.q_conv_w[c * 4 + 1]
                    + fx.q_conv_state[c * 3 + 2] * fx.q_conv_w[c * 4 + 2]
                    + fx.in_proj[c] * fx.q_conv_w[c * 4 + 3],
            );
            kv[t] = silu(
                fx.k_conv_state[c * 3] * fx.k_conv_w[c * 4]
                    + fx.k_conv_state[c * 3 + 1] * fx.k_conv_w[c * 4 + 1]
                    + fx.k_conv_state[c * 3 + 2] * fx.k_conv_w[c * 4 + 2]
                    + fx.in_proj[proj + c] * fx.k_conv_w[c * 4 + 3],
            );
            vv[t] = silu(
                fx.v_conv_state[c * 3] * fx.v_conv_w[c * 4]
                    + fx.v_conv_state[c * 3 + 1] * fx.v_conv_w[c * 4 + 1]
                    + fx.v_conv_state[c * 3 + 2] * fx.v_conv_w[c * 4 + 2]
                    + fx.in_proj[2 * proj + c] * fx.v_conv_w[c * 4 + 3],
            );
            let decay_alpha = fx.a_log[h].exp();
            let gp = fx.in_proj[4 * proj + h] + fx.dt_bias[c];
            let sp = if gp > 20.0 { gp } else { gp.exp().ln_1p() };
            dv[t] = (-decay_alpha * sp).exp();
        }
        let beta = 1.0 / (1.0 + (-fx.in_proj[4 * proj + fx.num_heads + h]).exp());
        let query_sum_sq: f32 = qv.iter().map(|v| v * v).sum();
        let key_sum_sq: f32 = kv.iter().map(|v| v * v).sum();
        let query_norm_scale = (fx.scale * fx.scale) / (query_sum_sq / 128.0 + fx.qk_eps).sqrt();
        let key_norm_scale = fx.scale / (key_sum_sq / 128.0 + fx.qk_eps).sqrt();
        for t in 0..fx.head_dim {
            qv[t] *= query_norm_scale;
            kv[t] *= key_norm_scale;
        }
        let mut proj_out = [0.0f32; 128];
        for r in 0..fx.head_dim {
            let row_off = (base + r) * fx.head_dim;
            let mut ret = 0.0f32;
            for c in 0..fx.head_dim {
                ret += expected_state_s[row_off + c] * dv[c] * kv[c];
            }
            let err = (vv[r] - ret) * beta;
            let mut pout = 0.0f32;
            for c in 0..fx.head_dim {
                let s_new = expected_state_s[row_off + c] * dv[c] + err * kv[c];
                expected_state_s[row_off + c] = s_new;
                pout += s_new * qv[c];
            }
            proj_out[r] = pout;
        }
        let out_sum_sq: f32 = proj_out.iter().map(|v| v * v).sum();
        let rsqrt = 1.0 / (out_sum_sq / 128.0 + fx.o_norm_eps).sqrt();
        for t in 0..fx.head_dim {
            let gate_val = fx.in_proj[3 * proj + base + t];
            expected_out_y[base + t] = proj_out[t] * rsqrt * fx.norm_w[t] * silu(gate_val);
        }
    }
    (expected_out_y, expected_state_s)
}

fn run_kda_standalone_recurrent_smoke(
    dev: &Arc<dyn ComputeDevice>,
    fx: &KdaTestFixture,
    tg_threads: u32,
    state_buf: &TypedBuffer<f32>,
    norm_weight_buf: &TypedBuffer<f32>,
    output_y_buf: &TypedBuffer<f32>,
) -> Result<()> {
    let proj = fx.num_heads * fx.head_dim;
    let num_heads_u32 = u32::try_from(fx.num_heads).map_err(|e| Error::Compute(e.to_string()))?;
    // Also compile standalone recurrent variant so all 4 KDA variants are runtime-verified.
    let recurrent_kernel = get_or_compile_metal_kda_decode_kernel(
        dev,
        MetalKdaDecodePlan {
            tg_threads,
            fused_prologue: false,
        },
    )?;
    let rec_query_buf =
        alloc_and_write(dev, &vec![0.1f32; proj], BindingType::StorageReadOnly, "rq")?;
    let rec_key_buf =
        alloc_and_write(dev, &vec![0.1f32; proj], BindingType::StorageReadOnly, "rk")?;
    let rec_val_buf =
        alloc_and_write(dev, &vec![0.2f32; proj], BindingType::StorageReadOnly, "rv")?;
    let rec_decay_buf =
        alloc_and_write(dev, &vec![0.9f32; proj], BindingType::StorageReadOnly, "rd")?;
    let rec_beta_buf = alloc_and_write(dev, &[0.5f32; 2], BindingType::StorageReadOnly, "rb")?;
    let rec_gate_buf =
        alloc_and_write(dev, &vec![0.3f32; proj], BindingType::StorageReadOnly, "rg")?;
    let recurrent_params = KdaRecurrentParams {
        num_heads: num_heads_u32,
        head_dim: 128,
        eps: fx.o_norm_eps,
        use_silu: 1,
    };
    let mut cmd = CommandStream::new(Arc::clone(dev));
    cmd.begin().map_err(|e| Error::Compute(e.to_string()))?;
    cmd.dispatch_with(
        recurrent_kernel.as_ref(),
        Dispatch::linear(num_heads_u32),
        &[
            &rec_query_buf,
            &rec_key_buf,
            &rec_val_buf,
            &rec_decay_buf,
            &rec_beta_buf,
            state_buf,
            norm_weight_buf,
            &rec_gate_buf,
            output_y_buf,
        ],
        bytemuck::bytes_of(&recurrent_params),
    )
    .map_err(|e| Error::Compute(e.to_string()))?;
    cmd.submit_and_wait()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let got_rec = read_vec::<f32>(output_y_buf, proj)?;
    assert!(got_rec.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn test_metal_kda_decode_fused_and_recurrent_parity() -> Result<()> {
    let Some(dev) = try_metal_wgpu_device() else {
        return Ok(());
    };
    let fx = build_kda_test_fixture();
    let proj = fx.num_heads * fx.head_dim;
    let (expected_out_y, expected_state_s) = compute_kda_cpu_reference(&fx);

    for tg_threads in [256u32, 512u32] {
        let in_proj_buf =
            alloc_and_write(&dev, &fx.in_proj, BindingType::StorageReadOnly, "kda_in")?;
        let query_weight_buf =
            alloc_and_write(&dev, &fx.q_conv_w, BindingType::StorageReadOnly, "kda_qw")?;
        let query_conv_buf =
            alloc_and_write(&dev, &fx.q_conv_state, BindingType::Storage, "kda_qs")?;
        let key_weight_buf =
            alloc_and_write(&dev, &fx.k_conv_w, BindingType::StorageReadOnly, "kda_kw")?;
        let key_conv_buf = alloc_and_write(&dev, &fx.k_conv_state, BindingType::Storage, "kda_ks")?;
        let val_weight_buf =
            alloc_and_write(&dev, &fx.v_conv_w, BindingType::StorageReadOnly, "kda_vw")?;
        let val_conv_buf = alloc_and_write(&dev, &fx.v_conv_state, BindingType::Storage, "kda_vs")?;
        let a_log_buf = alloc_and_write(&dev, &fx.a_log, BindingType::StorageReadOnly, "kda_al")?;
        let dt_bias_buf =
            alloc_and_write(&dev, &fx.dt_bias, BindingType::StorageReadOnly, "kda_dt")?;
        let recurrent_s_buf = alloc_and_write(&dev, &fx.state_init, BindingType::Storage, "kda_s")?;
        let norm_weight_buf =
            alloc_and_write(&dev, &fx.norm_w, BindingType::StorageReadOnly, "kda_nw")?;
        let output_y_buf =
            alloc_and_write(&dev, &vec![0.0f32; proj], BindingType::Storage, "kda_y")?;

        let kernel = get_or_compile_metal_kda_decode_kernel(
            &dev,
            MetalKdaDecodePlan {
                tg_threads,
                fused_prologue: true,
            },
        )?;
        let params = KdaFusedParams {
            num_heads: u32::try_from(fx.num_heads).map_err(|e| Error::Compute(e.to_string()))?,
            scale: fx.scale,
            qk_eps: fx.qk_eps,
            lower_bound: -5.0,
            o_norm_eps: fx.o_norm_eps,
            flags: 15,
            head_dim: 128,
        };
        let mut cmd = CommandStream::new(Arc::clone(&dev));
        cmd.begin().map_err(|e| Error::Compute(e.to_string()))?;
        cmd.dispatch_with(
            kernel.as_ref(),
            Dispatch::linear(params.num_heads),
            &[
                &in_proj_buf,
                &query_weight_buf,
                &query_conv_buf,
                &key_weight_buf,
                &key_conv_buf,
                &val_weight_buf,
                &val_conv_buf,
                &a_log_buf,
                &dt_bias_buf,
                &recurrent_s_buf,
                &norm_weight_buf,
                &output_y_buf,
            ],
            bytemuck::bytes_of(&params),
        )
        .map_err(|e| Error::Compute(e.to_string()))?;
        cmd.submit_and_wait()
            .map_err(|e| Error::Compute(e.to_string()))?;

        let actual_out_y = read_vec::<f32>(&output_y_buf, proj)?;
        let actual_state_s = read_vec::<f32>(&recurrent_s_buf, expected_state_s.len())?;
        assert_close(
            &actual_out_y,
            &expected_out_y,
            1e-4,
            "metal_kda_fused out_y",
        );
        assert_close(
            &actual_state_s,
            &expected_state_s,
            1e-4,
            "metal_kda_fused state_s",
        );

        run_kda_standalone_recurrent_smoke(
            &dev,
            &fx,
            tg_threads,
            &recurrent_s_buf,
            &norm_weight_buf,
            &output_y_buf,
        )?;
    }
    Ok(())
}
