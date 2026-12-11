// verification-level: V2
//! `Track L200` dual-backend (`Vulkan` + `wgpu` default + `wgpu` `Checked`) and dual-path
//! (`SUBGROUP = false` and `SUBGROUP = true`) GPU vs CPU parity suite for all `inkling2_loop`
//! WGSL kernels plus windowed per-slot `moe_kquant` dispatch.

#![forbid(unsafe_code)]

use std::{error::Error, sync::Arc};

use flm_common::{DType, Shape, WeightScheme};
use flm_ops::{
    GpuTensor,
    kernels::{
        inkling::{
            INKLING_ARGMAX_STAGE1_CHUNKS, InklingCtrlApplyBindings, InklingKernelSet,
            InklingMoeNvfp4Bindings, InklingMoeNvfp4Dims, InklingSconvBindings,
            device_supports_inkling_subgroups, nvfp4_expert_words, record_inkling_argmax_f32,
            record_inkling_ctrl_apply, record_inkling_f32_gemv, record_inkling_logit_softcap,
            record_inkling_mix_states, record_inkling_moe_combine, record_inkling_moe_nvfp4,
            record_inkling_qk_clip_scale, record_inkling_rmsnorm_rows,
            record_inkling_router_sigmoid_topk, record_inkling_sconv_step,
            record_inkling_sigmoid_gate_mul, record_inkling_situ_act,
        },
        moe_kquant::{
            MoeKquantDispatchDims, compile_gather_qmv_kquant_kernel,
            record_gather_qmv_kquant_windowed,
        },
        qmv_kquant::kquant_weight_words,
        strata::{
            compile_strata_nvfp4_gemv_kernel, strata_nvfp4_gemv_gpu, strata_pack_le_u32_words,
        },
    },
};
use flm_quant::{
    BLOCK_Q8_0_BYTES, Q8_BLOCK_ELEMS, dot_nvfp4_f32, f32_to_f16_bits,
    strata::{BLOCK_NVFP4_BYTES, BLOCK_NVFP4_ELEMS},
};
use gpu_compute::{CommandStream, ComputeDevice, WgpuShaderBoundsPolicy};

type TestResult = Result<(), Box<dyn Error>>;

const INV_U16_SCALE: f32 = 1.0 / 65_536.0;
const PARITY_TOL_F32: f32 = 2.5e-4;
const PARITY_TOL_NVFP4: f32 = 5.0e-4;
const RMS_EPS: f32 = 1.0e-6;
const TANH_CLAMP: f32 = 20.0;
const SIGMOID_CLAMP: f32 = 80.0;
const UE4M3_BYTE_COUNT: usize = 256;
const UE4M3_ZERO_BYTE: usize = 0x00;
const UE4M3_HIGH_START_BYTE: usize = 0x40;
const UE4M3_MAX_FINITE_POS_BYTE: usize = 0x7E;
const UE4M3_NAN_BYTE: usize = 0x7F;
const UE4M3_NEG_ZERO_BYTE: usize = 0x80;
const UE4M3_MAX_FINITE_SIGN_BYTE: usize = 0xFE;
const UE4M3_NEG_NAN_BYTE: usize = 0xFF;
const UE4M3_SIGN_BIT_STRIDE: usize = 0x80;
const NVFP4_SUBBLOCKS_PER_BLOCK: usize = 4;
const NVFP4_PACKED_BYTES_PER_BLOCK: usize = 32;
const NVFP4_TEST_PACKED_POS_ONE_TWO: u8 = 0x42;
const NVFP4_TEST_UNIT_ACT: f32 = 0.25;

struct DetRng {
    state: u64,
}

impl DetRng {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    const fn next_u8(&mut self) -> u8 {
        let [b0, ..] = (self.next_u64() >> 56).to_le_bytes();
        b0
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let [b0, b1, ..] = (self.next_u64() >> 48).to_le_bytes();
        let u = f32::from(u16::from_le_bytes([b0, b1])) * INV_U16_SCALE;
        (u * 2.0 - 1.0) * scale
    }

    fn vec_f32(&mut self, len: usize, scale: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _idx in 0..len {
            out.push(self.next_f32(scale));
        }
        out
    }
}

fn collect_gpu_devices() -> Vec<(String, Arc<dyn ComputeDevice>)> {
    let mut out: Vec<(String, Arc<dyn ComputeDevice>)> = Vec::new();
    #[cfg(feature = "vulkan")]
    match gpu_compute::vulkan::Context::new() {
        Ok(vk_ctx) => {
            let label = format!("vulkan:{}", vk_ctx.device_name());
            let dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
            out.push((label, dev));
        }
        Err(err) => {
            tracing::warn!(error = %err, "VulkanDevice unavailable");
        }
    }
    #[cfg(feature = "wgpu")]
    {
        match gpu_compute::wgpu::WgpuDevice::new() {
            Ok(dev) => {
                let arc: Arc<dyn ComputeDevice> = Arc::new(dev);
                let label = format!("wgpu-default:{:?}", arc.caps().architecture);
                out.push((label, arc));
            }
            Err(err) => {
                tracing::warn!(error = %err, "WgpuDevice (default) unavailable");
            }
        }
        let checked_opts = gpu_compute::wgpu::WgpuDeviceOptions {
            shader_bounds_policy: WgpuShaderBoundsPolicy::Checked,
            ..Default::default()
        };
        match gpu_compute::wgpu::WgpuDevice::new_with_options(checked_opts) {
            Ok(dev) => {
                let arc: Arc<dyn ComputeDevice> = Arc::new(dev);
                let label = format!("wgpu-checked:{:?}", arc.caps().architecture);
                out.push((label, arc));
            }
            Err(err) => {
                tracing::warn!(error = %err, "WgpuDevice (Checked) unavailable");
            }
        }
    }
    out
}

fn tf32(dev: &Arc<dyn ComputeDevice>, data: &[f32]) -> Result<GpuTensor, Box<dyn Error>> {
    Ok(GpuTensor::from_f32(
        Arc::clone(dev),
        Shape::from([data.len()]),
        data,
    )?)
}

fn tu32(dev: &Arc<dyn ComputeDevice>, data: &[u32]) -> Result<GpuTensor, Box<dyn Error>> {
    Ok(GpuTensor::from_u32(
        Arc::clone(dev),
        Shape::from([data.len()]),
        data,
    )?)
}

fn run_stream(
    dev: &Arc<dyn ComputeDevice>,
    record_fn: impl FnOnce(&mut CommandStream) -> flm_common::Result<()>,
) -> TestResult {
    let mut stream = CommandStream::new(Arc::clone(dev));
    stream.begin()?;
    record_fn(&mut stream)?;
    stream.submit_async()?;
    stream.wait()?;
    Ok(())
}

fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) -> TestResult {
    if got.len() != want.len() {
        return Err(format!("[{label}] len mismatch {} vs {}", got.len(), want.len()).into());
    }
    let mut max_diff = 0.0f32;
    let mut worst_idx = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if !g.is_finite() || !w.is_finite() {
            return Err(format!("[{label}] non-finite at {i}: got={g}, want={w}").into());
        }
        let d = (g - w).abs();
        if d > max_diff {
            max_diff = d;
            worst_idx = i;
        }
    }
    if max_diff > tol {
        let gv = got.get(worst_idx).copied().ok_or("worst_idx OOB")?;
        let wv = want.get(worst_idx).copied().ok_or("worst_idx OOB")?;
        return Err(format!(
            "[{label}] max_diff={max_diff:.6e} > tol={tol:.6e} at idx={worst_idx} (got={gv}, want={wv})"
        )
        .into());
    }
    Ok(())
}

fn stable_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-SIGMOID_CLAMP, SIGMOID_CLAMP)).exp())
}

fn softcap(x: f32, cap: f32) -> f32 {
    if cap > 0.0 {
        cap * (x / cap).clamp(-TANH_CLAMP, TANH_CLAMP).tanh()
    } else {
        x
    }
}

fn situ(g: f32, u: f32, gcap: f32, ucap: f32) -> f32 {
    (softcap(g, gcap) * stable_sigmoid(g)) * softcap(u, ucap)
}

fn gen_nvfp4_bytes(rng: &mut DetRng, rows: usize, cols: usize) -> Vec<u8> {
    let blocks_per_row = cols.div_euclid(BLOCK_NVFP4_ELEMS);
    let mut raw = Vec::with_capacity(rows * blocks_per_row * BLOCK_NVFP4_BYTES);
    for _ in 0..(rows * blocks_per_row) {
        // 4 valid UE4M3 scale bytes (avoid 0x7F NaN, include subnormals and normal values).
        for _ in 0..4 {
            let b = rng.next_u8() & 0x3F;
            raw.push(b);
        }
        for _ in 0..32 {
            raw.push(rng.next_u8());
        }
    }
    raw
}

fn check_moe_nvfp4(dev: &Arc<dyn ComputeDevice>, ks: &InklingKernelSet, tag: &str) -> TestResult {
    let mut rng = DetRng::new(0x1111_2222_3333_4444);
    let num_experts = 6usize;
    let top_k = 3usize;
    let in_dim = 192usize;
    let inter = 128usize;
    let gu_out = inter * 2;
    let scales = vec![0.45f32, 1.25, 0.8, 1.6, 0.3, 0.95];
    let indices = vec![4u32, 1, 5];
    let x = rng.vec_f32(in_dim, 0.8);

    let gu_bytes_per_exp = gu_out * in_dim.div_euclid(BLOCK_NVFP4_ELEMS) * BLOCK_NVFP4_BYTES;
    let mut gu_raw = Vec::with_capacity(num_experts * gu_bytes_per_exp);
    for _ in 0..num_experts {
        gu_raw.extend(gen_nvfp4_bytes(&mut rng, gu_out, in_dim));
    }
    let gu_words = strata_pack_le_u32_words(&gu_raw)?;
    let gu_stride = nvfp4_expert_words(gu_out, in_dim)?;

    let mut want_gu = vec![0.0f32; top_k * gu_out];
    let row_bytes = in_dim.div_euclid(BLOCK_NVFP4_ELEMS) * BLOCK_NVFP4_BYTES;
    for (k, &exp) in indices.iter().enumerate() {
        let e = exp as usize;
        let sc = scales.get(e).copied().ok_or("scale OOB")?;
        let e_off = e * gu_bytes_per_exp;
        for r in 0..gu_out {
            let row = gu_raw
                .get(e_off + r * row_bytes..e_off + (r + 1) * row_bytes)
                .ok_or("row OOB")?;
            let dst = want_gu.get_mut(k * gu_out + r).ok_or("dst OOB")?;
            *dst = dot_nvfp4_f32(row, &x)? * sc;
        }
    }

    let g_x = tf32(dev, &x)?;
    let g_idx = tu32(dev, &indices)?;
    let g_sc = tf32(dev, &scales)?;
    let g_gu_all = tu32(dev, &gu_words)?;
    let g_gu_out = tf32(dev, &vec![0.0f32; top_k * gu_out])?;

    let dims_unbanked = InklingMoeNvfp4Dims {
        out_features: gu_out,
        in_features: in_dim,
        top_k,
        num_experts,
        expert_stride_words: gu_stride,
        bank: None,
        is_situ_down: false,
        per_slot_input: false,
        gate_softcap: 0.0,
        up_softcap: 0.0,
    };
    run_stream(dev, |s| {
        record_inkling_moe_nvfp4(
            s,
            ks.moe_nvfp4.as_ref(),
            &InklingMoeNvfp4Bindings {
                in_x: &g_x,
                expert_indices: &g_idx,
                w_nvfp4: &g_gu_all,
                expert_scales: &g_sc,
                out_y: &g_gu_out,
            },
            &dims_unbanked,
        )
    })?;
    assert_close(
        &format!("{tag}/nvfp4_unbanked"),
        &g_gu_out.read_f32()?,
        &want_gu,
        PARITY_TOL_NVFP4,
    )?;

    // Multi-bank split across 2 banks of 3 experts each (0..3 and 3..6).
    let b0 = tu32(dev, gu_words.get(..3 * gu_stride).ok_or("bank0 slice OOB")?)?;
    let b1 = tu32(dev, gu_words.get(3 * gu_stride..).ok_or("bank1 slice OOB")?)?;
    let g_gu_banked = tf32(dev, &vec![-999.0f32; top_k * gu_out])?;
    run_stream(dev, |s| {
        for (base, buf) in [(0usize, &b0), (3usize, &b1)] {
            let mut d = dims_unbanked;
            d.bank = Some((base, 3));
            record_inkling_moe_nvfp4(
                s,
                ks.moe_nvfp4.as_ref(),
                &InklingMoeNvfp4Bindings {
                    in_x: &g_x,
                    expert_indices: &g_idx,
                    w_nvfp4: buf,
                    expert_scales: &g_sc,
                    out_y: &g_gu_banked,
                },
                &d,
            )?;
        }
        Ok(())
    })?;
    assert_close(
        &format!("{tag}/nvfp4_banked"),
        &g_gu_banked.read_f32()?,
        &want_gu,
        PARITY_TOL_NVFP4,
    )?;

    // Fused SiTU down-projection (also banked 2x3).
    let dn_out = 130usize; // non-multiple of ROWS_PER_WG=4 to test row tail guard
    let gate_cap = 4.0f32;
    let up_cap = 25.0f32;
    let dn_scales = vec![0.7f32, 0.5, 1.1, 0.9, 1.3, 0.6];
    let dn_bytes_per_exp = dn_out * inter.div_euclid(BLOCK_NVFP4_ELEMS) * BLOCK_NVFP4_BYTES;
    let mut dn_raw = Vec::with_capacity(num_experts * dn_bytes_per_exp);
    for _ in 0..num_experts {
        dn_raw.extend(gen_nvfp4_bytes(&mut rng, dn_out, inter));
    }
    let dn_words = strata_pack_le_u32_words(&dn_raw)?;
    let dn_stride = nvfp4_expert_words(dn_out, inter)?;
    let dn_row_bytes = inter.div_euclid(BLOCK_NVFP4_ELEMS) * BLOCK_NVFP4_BYTES;
    let mut want_dn = vec![0.0f32; top_k * dn_out];
    for (k, &exp) in indices.iter().enumerate() {
        let e = exp as usize;
        let sc = dn_scales.get(e).copied().ok_or("dn scale OOB")?;
        let mut act = vec![0.0f32; inter];
        for c in 0..inter {
            let g = want_gu.get(k * gu_out + c).copied().ok_or("g OOB")?;
            let u = want_gu
                .get(k * gu_out + inter + c)
                .copied()
                .ok_or("u OOB")?;
            let dst = act.get_mut(c).ok_or("act OOB")?;
            *dst = situ(g, u, gate_cap, up_cap);
        }
        let e_off = e * dn_bytes_per_exp;
        for r in 0..dn_out {
            let row = dn_raw
                .get(e_off + r * dn_row_bytes..e_off + (r + 1) * dn_row_bytes)
                .ok_or("dn row OOB")?;
            let dst = want_dn.get_mut(k * dn_out + r).ok_or("dn dst OOB")?;
            *dst = dot_nvfp4_f32(row, &act)? * sc;
        }
    }
    let g_dn_sc = tf32(dev, &dn_scales)?;
    let d0 = tu32(dev, dn_words.get(..3 * dn_stride).ok_or("d0 OOB")?)?;
    let d1 = tu32(dev, dn_words.get(3 * dn_stride..).ok_or("d1 OOB")?)?;
    let g_dn_out = tf32(dev, &vec![0.0f32; top_k * dn_out])?;
    run_stream(dev, |s| {
        for (base, buf) in [(0usize, &d0), (3usize, &d1)] {
            record_inkling_moe_nvfp4(
                s,
                ks.moe_nvfp4_situ_down.as_ref(),
                &InklingMoeNvfp4Bindings {
                    in_x: &g_gu_banked,
                    expert_indices: &g_idx,
                    w_nvfp4: buf,
                    expert_scales: &g_dn_sc,
                    out_y: &g_dn_out,
                },
                &InklingMoeNvfp4Dims {
                    out_features: dn_out,
                    in_features: inter,
                    top_k,
                    num_experts,
                    expert_stride_words: dn_stride,
                    bank: Some((base, 3)),
                    is_situ_down: true,
                    per_slot_input: false,
                    gate_softcap: gate_cap,
                    up_softcap: up_cap,
                },
            )?;
        }
        Ok(())
    })?;
    assert_close(
        &format!("{tag}/nvfp4_situ_down_banked"),
        &g_dn_out.read_f32()?,
        &want_dn,
        PARITY_TOL_NVFP4,
    )
}

fn check_kquant_windowed_per_slot(dev: &Arc<dyn ComputeDevice>, tag: &str) -> TestResult {
    let mut rng = DetRng::new(0x5555_6666_7777_8888);
    let num_experts = 4usize;
    let top_k = 2usize;
    let in_dim = 64usize;
    let out_dim = 33usize;
    let blocks_per_row = in_dim.div_euclid(Q8_BLOCK_ELEMS);
    let row_bytes = blocks_per_row * BLOCK_Q8_0_BYTES;
    let exp_bytes = out_dim * row_bytes;
    let mut raw = vec![0u8; num_experts * exp_bytes];
    let mut deq = vec![0.0f32; num_experts * out_dim * in_dim];
    for e in 0..num_experts {
        for r in 0..out_dim {
            for b in 0..blocks_per_row {
                let scale = 0.02f32 + 0.01f32 * f32::from(u8::try_from((e + r + b) % 5)?);
                let s_bits = f32_to_f16_bits(scale);
                let s_f32 = flm_quant::f16_bits_to_f32(s_bits);
                let boff = e * exp_bytes + r * row_bytes + b * BLOCK_Q8_0_BYTES;
                let dst_hdr = raw.get_mut(boff..boff + 2).ok_or("q8 hdr OOB")?;
                dst_hdr.copy_from_slice(&s_bits.to_le_bytes());
                for i in 0..Q8_BLOCK_ELEMS {
                    let q = i8::from_le_bytes([rng.next_u8() % 31]).wrapping_sub(15);
                    let qb = raw.get_mut(boff + 2 + i).ok_or("q8 data OOB")?;
                    *qb = q.to_le_bytes()[0];
                    let dd = deq
                        .get_mut((e * out_dim + r) * in_dim + b * Q8_BLOCK_ELEMS + i)
                        .ok_or("deq OOB")?;
                    *dd = s_f32 * f32::from(q);
                }
            }
        }
    }
    let exp_words = kquant_weight_words(
        WeightScheme::Affine8 {
            group: Q8_BLOCK_ELEMS,
        },
        out_dim,
        in_dim,
    )?;
    let mut words = Vec::with_capacity(num_experts * exp_words);
    for e in 0..num_experts {
        let mut padded = raw
            .get(e * exp_bytes..(e + 1) * exp_bytes)
            .ok_or("q8 exp slice OOB")?
            .to_vec();
        padded.resize(exp_words * 4, 0u8);
        words.extend(strata_pack_le_u32_words(&padded)?);
    }
    let indices = vec![3u32, 0u32];
    let per_slot_x = rng.vec_f32(top_k * in_dim, 0.9);
    let mut want = vec![0.0f32; top_k * out_dim];
    for (k, &exp) in indices.iter().enumerate() {
        let xk = per_slot_x
            .get(k * in_dim..(k + 1) * in_dim)
            .ok_or("xk OOB")?;
        for r in 0..out_dim {
            let wr = deq
                .get(
                    (exp as usize * out_dim + r) * in_dim
                        ..(exp as usize * out_dim + r + 1) * in_dim,
                )
                .ok_or("wr OOB")?;
            let dst = want.get_mut(k * out_dim + r).ok_or("want OOB")?;
            *dst = wr.iter().zip(xk.iter()).map(|(&a, &b)| a * b).sum();
        }
    }
    let kernel = compile_gather_qmv_kquant_kernel(
        dev.as_ref(),
        WeightScheme::Affine8 {
            group: Q8_BLOCK_ELEMS,
        },
        DType::F32,
    )?;
    let g_x = tf32(dev, &per_slot_x)?;
    let g_idx = tu32(dev, &indices)?;
    let g_b0 = tu32(dev, words.get(..2 * exp_words).ok_or("qb0 OOB")?)?;
    let g_b1 = tu32(dev, words.get(2 * exp_words..).ok_or("qb1 OOB")?)?;
    let g_out = tf32(dev, &vec![-50.0f32; top_k * out_dim])?;
    let dims = MoeKquantDispatchDims {
        out_features: out_dim,
        in_features: in_dim,
        slots: top_k,
        num_experts,
        expert_stride_words: exp_words,
    };
    run_stream(dev, |s| {
        record_gather_qmv_kquant_windowed(
            s,
            kernel.as_ref(),
            (&g_x, &g_idx, &g_b0, &g_out),
            WeightScheme::Affine8 {
                group: Q8_BLOCK_ELEMS,
            },
            dims,
            Some((0, 2)),
            true,
        )?;
        record_gather_qmv_kquant_windowed(
            s,
            kernel.as_ref(),
            (&g_x, &g_idx, &g_b1, &g_out),
            WeightScheme::Affine8 {
                group: Q8_BLOCK_ELEMS,
            },
            dims,
            Some((2, 2)),
            true,
        )
    })?;
    assert_close(
        &format!("{tag}/moe_kquant_q8_windowed_per_slot"),
        &g_out.read_f32()?,
        &want,
        PARITY_TOL_F32,
    )
}

fn check_loop_ops(dev: &Arc<dyn ComputeDevice>, ks: &InklingKernelSet, tag: &str) -> TestResult {
    let mut rng = DetRng::new(0xAAAA_BBBB_CCCC_DDDD);
    check_loop_ops_core(dev, ks, &mut rng, tag)?;
    check_loop_ops_conv_and_qk(dev, ks, &mut rng, tag)?;
    check_loop_ops_routing_and_head(dev, ks, &mut rng, tag)
}

fn check_loop_ops_core(
    dev: &Arc<dyn ComputeDevice>,
    ks: &InklingKernelSet,
    rng: &mut DetRng,
    tag: &str,
) -> TestResult {
    let dummy = tf32(dev, &[0.0f32])?;

    // 1. F32 GEMV with non-multiple-of-4 cols + offsets + scale.
    let (out_f, in_f, in_off, out_off) = (19usize, 131usize, 7usize, 5usize);
    let scale = 0.75f32;
    let x_buf = rng.vec_f32(in_off + in_f + 3, 1.0);
    let w_buf = rng.vec_f32(out_f * in_f, 0.5);
    let mut want_gemv = vec![1.25f32; out_off + out_f + 2];
    for r in 0..out_f {
        let mut s = 0.0f32;
        for c in 0..in_f {
            let wv = w_buf.get(r * in_f + c).copied().ok_or("w OOB")?;
            let xv = x_buf.get(in_off + c).copied().ok_or("x OOB")?;
            s += wv * xv;
        }
        let d = want_gemv.get_mut(out_off + r).ok_or("d OOB")?;
        *d = s * scale;
    }
    let gx = tf32(dev, &x_buf)?;
    let gw = tf32(dev, &w_buf)?;
    let gy = tf32(dev, &vec![1.25f32; out_off + out_f + 2])?;
    run_stream(dev, |s| {
        record_inkling_f32_gemv(
            s,
            ks.f32_gemv.as_ref(),
            (&gx, &gw, &gy),
            (out_f, in_f),
            (in_off, out_off),
            scale,
        )
    })?;
    assert_close(
        &format!("{tag}/f32_gemv"),
        &gy.read_f32()?,
        &want_gemv,
        PARITY_TOL_F32,
    )?;

    // 2. RMSNorm rows (weighted and parameter-free).
    let (n_rows, dim) = (4usize, 130usize);
    let dim_f32 = f32::from(u16::try_from(dim)?);
    let r_in = rng.vec_f32(n_rows * dim, 1.2);
    let gamma = rng.vec_f32(dim, 1.5);
    let mut want_w = vec![0.0f32; n_rows * dim];
    let mut want_ng = vec![0.0f32; n_rows * dim];
    for r in 0..n_rows {
        let row = r_in.get(r * dim..(r + 1) * dim).ok_or("row OOB")?;
        let sq: f32 = row.iter().map(|&v| v * v).sum();
        let inv = 1.0 / (sq / dim_f32 + RMS_EPS).sqrt();
        for c in 0..dim {
            let v = row.get(c).copied().ok_or("c OOB")? * inv;
            let gm = gamma.get(c).copied().ok_or("g OOB")?;
            *want_w.get_mut(r * dim + c).ok_or("w OOB")? = v * gm;
            *want_ng.get_mut(r * dim + c).ok_or("ng OOB")? = v;
        }
    }
    let g_rin = tf32(dev, &r_in)?;
    let g_gam = tf32(dev, &gamma)?;
    let rms_weighted_gpu = tf32(dev, &vec![0.0f32; n_rows * dim])?;
    let rms_plain_gpu = tf32(dev, &vec![0.0f32; n_rows * dim])?;
    run_stream(dev, |s| {
        record_inkling_rmsnorm_rows(
            s,
            ks.rmsnorm_rows.as_ref(),
            (&g_rin, &g_gam, &rms_weighted_gpu),
            (n_rows, dim),
            true,
            (0, 0),
            RMS_EPS,
        )?;
        record_inkling_rmsnorm_rows(
            s,
            ks.rmsnorm_rows.as_ref(),
            (&g_rin, &dummy, &rms_plain_gpu),
            (n_rows, dim),
            false,
            (0, 0),
            RMS_EPS,
        )
    })?;
    assert_close(
        &format!("{tag}/rmsnorm_weighted"),
        &rms_weighted_gpu.read_f32()?,
        &want_w,
        PARITY_TOL_F32,
    )?;
    assert_close(
        &format!("{tag}/rmsnorm_no_gamma"),
        &rms_plain_gpu.read_f32()?,
        &want_ng,
        PARITY_TOL_F32,
    )?;

    // 3. mix_states over 4 pre-normalized states and 3 queries.
    let n_q = 3usize;
    let queries = rng.vec_f32(n_q * dim, 1.0);
    let inv_sqrt_h = 1.0 / dim_f32.sqrt();
    let mut want_mix = vec![0.0f32; n_q * dim];
    for q in 0..n_q {
        let qv = queries.get(q * dim..(q + 1) * dim).ok_or("qv OOB")?;
        let mut scores = Vec::with_capacity(n_rows);
        for st in 0..n_rows {
            let sv = want_ng.get(st * dim..(st + 1) * dim).ok_or("sv OOB")?;
            scores.push(qv.iter().zip(sv.iter()).map(|(&a, &b)| a * b).sum::<f32>() * inv_sqrt_h);
        }
        let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
        let sum_e: f32 = exps.iter().sum();
        for st in 0..n_rows {
            let w = exps.get(st).copied().ok_or("e OOB")? / sum_e;
            for c in 0..dim {
                let sv = want_ng.get(st * dim + c).copied().ok_or("sv OOB")?;
                *want_mix.get_mut(q * dim + c).ok_or("mix OOB")? += w * sv;
            }
        }
    }
    let g_q = tf32(dev, &queries)?;
    let g_mix = tf32(dev, &vec![0.0f32; n_q * dim])?;
    run_stream(dev, |s| {
        record_inkling_mix_states(
            s,
            ks.mix_states.as_ref(),
            (&rms_plain_gpu, &g_q, &g_mix),
            (n_q, n_rows, dim),
            inv_sqrt_h,
        )
    })?;
    assert_close(
        &format!("{tag}/mix_states"),
        &g_mix.read_f32()?,
        &want_mix,
        PARITY_TOL_F32,
    )?;

    // 4. ctrl_apply with offsets.
    let cx = rng.vec_f32(dim * 2, 1.0);
    let cm = rng.vec_f32(dim * 2, 1.0);
    let cg = rng.vec_f32(dim, 2.0);
    let cf = rng.vec_f32(dim, 2.0);
    let mut want_ctrl = vec![0.0f32; dim * 2];
    for i in 0..dim {
        let xv = cx.get(dim + i).copied().ok_or("cx OOB")?;
        let mv = cm.get(i).copied().ok_or("cm OOB")?;
        let gv = cg.get(i).copied().ok_or("cg OOB")?.tanh();
        let fv = cf.get(i).copied().ok_or("cf OOB")?.tanh();
        *want_ctrl.get_mut(dim + i).ok_or("wc OOB")? = (xv - fv * xv) + gv * mv;
    }
    let (gcx, gcm, gcg, gcf, gco) = (
        tf32(dev, &cx)?,
        tf32(dev, &cm)?,
        tf32(dev, &cg)?,
        tf32(dev, &cf)?,
        tf32(dev, &vec![0.0f32; dim * 2])?,
    );
    run_stream(dev, |s| {
        record_inkling_ctrl_apply(
            s,
            ks.ctrl_apply.as_ref(),
            &InklingCtrlApplyBindings {
                x: &gcx,
                msg: &gcm,
                gain: &gcg,
                forget: &gcf,
                out: &gco,
            },
            dim,
            (dim, 0, dim),
        )
    })?;
    assert_close(
        &format!("{tag}/ctrl_apply"),
        &gco.read_f32()?,
        &want_ctrl,
        PARITY_TOL_F32,
    )
}

fn check_loop_ops_conv_and_qk(
    dev: &Arc<dyn ComputeDevice>,
    ks: &InklingKernelSet,
    rng: &mut DetRng,
    tag: &str,
) -> TestResult {
    // 5. sconv_step across 5 sequential steps (wrap ring len = 3), dynamic taps + residual.
    let (kv_h, hd, n_conv) = (2usize, 32usize, 4usize);
    let ch = kv_h * hd;
    let hist = n_conv - 1;
    let w_static = rng.vec_f32(ch * n_conv, 0.4);
    let inv_s_dyn = 1.0 / f32::from(u16::try_from(2 * n_conv + 1)?).sqrt();
    let mut cpu_ring = vec![0.0f32; hist * ch];
    let g_ws = tf32(dev, &w_static)?;
    let ring_gpu = tf32(dev, &cpu_ring)?;
    let g_out = tf32(dev, &vec![0.0f32; ch])?;
    for step in 0..5usize {
        let cur = rng.vec_f32(ch, 1.0);
        let dyn_taps = rng.vec_f32(kv_h * n_conv, 0.3);
        let res = rng.vec_f32(ch, 0.5);
        let ws = step % hist;
        let mut want_s = vec![0.0f32; ch];
        for c in 0..ch {
            let cv = cur.get(c).copied().ok_or("cv OOB")?;
            let mut acc = cv * w_static.get(c * n_conv + hist).copied().ok_or("ws OOB")?;
            for age in 0..hist {
                let sl = (ws + age) % hist;
                let pv = cpu_ring.get(sl * ch + c).copied().ok_or("pv OOB")?;
                acc += pv * w_static.get(c * n_conv + age).copied().ok_or("wp OOB")?;
            }
            let h = c.div_euclid(hd);
            for lag in 0..n_conv {
                let x_idx = hist - lag;
                let fv = if x_idx == hist {
                    cv
                } else {
                    let sl = (ws + x_idx) % hist;
                    cpu_ring.get(sl * ch + c).copied().ok_or("fv OOB")?
                };
                acc += fv * dyn_taps.get(h * n_conv + lag).copied().ok_or("dt OOB")?;
            }
            let rv = res.get(c).copied().ok_or("rv OOB")?;
            *want_s.get_mut(c).ok_or("want_s OOB")? = (cv + acc) * inv_s_dyn + rv;
        }
        let ring_dst = cpu_ring
            .get_mut(ws * ch..(ws + 1) * ch)
            .ok_or("ring dst OOB")?;
        ring_dst.copy_from_slice(&cur);
        let (gc, gd, gr) = (tf32(dev, &cur)?, tf32(dev, &dyn_taps)?, tf32(dev, &res)?);
        run_stream(dev, |s| {
            record_inkling_sconv_step(
                s,
                ks.sconv_step.as_ref(),
                &InklingSconvBindings {
                    cur: &gc,
                    static_weight: &g_ws,
                    dyn_taps: &gd,
                    residual: &gr,
                    out: &g_out,
                    ring: &ring_gpu,
                },
                (ch, n_conv, ws),
                hd,
                true,
                inv_s_dyn,
            )
        })?;
        assert_close(
            &format!("{tag}/sconv_step_{step}"),
            &g_out.read_f32()?,
            &want_s,
            PARITY_TOL_F32,
        )?;
    }

    // 6. qk_clip_scale (one head below threshold, one above, with tau > 1).
    let qk_in = vec![0.1f32; 16]
        .into_iter()
        .chain(vec![3.0f32; 16])
        .collect::<Vec<_>>();
    let qk_sc = rng.vec_f32(32, 1.2);
    let thr = 4.0f32;
    let tau = 1.15f32;
    let mut want_qk = qk_in
        .iter()
        .zip(qk_sc.iter())
        .map(|(&a, &b)| a * b)
        .collect::<Vec<_>>();
    for head in want_qk.as_chunks_mut::<16>().0 {
        let norm = head.iter().map(|&v| v * v).sum::<f32>().sqrt();
        let mult = if norm > thr { thr / norm } else { 1.0 } * tau;
        for v in head {
            *v *= mult;
        }
    }
    let g_qks = tf32(dev, &qk_sc)?;
    let g_qk = tf32(dev, &qk_in)?;
    run_stream(dev, |s| {
        record_inkling_qk_clip_scale(
            s,
            ks.qk_clip_scale.as_ref(),
            (&g_qks, &g_qk),
            (2, 16),
            true,
            thr,
            tau,
        )
    })?;
    assert_close(
        &format!("{tag}/qk_clip_scale"),
        &g_qk.read_f32()?,
        &want_qk,
        PARITY_TOL_F32,
    )
}

fn check_loop_ops_routing_and_head(
    dev: &Arc<dyn ComputeDevice>,
    ks: &InklingKernelSet,
    rng: &mut DetRng,
    tag: &str,
) -> TestResult {
    // 7. router_sigmoid_topk with exact tie-break (lower index wins).
    let n_exp = 128usize;
    let top_k = 8usize;
    let mut r_logits = rng.vec_f32(n_exp, 2.0);
    let mut r_bias = rng.vec_f32(n_exp, 0.2);
    // Force exact tie at indices 10 and 42 above all other scores.
    *r_logits.get_mut(10).ok_or("r10")? = 5.0;
    *r_logits.get_mut(42).ok_or("r42")? = 5.0;
    *r_bias.get_mut(10).ok_or("b10")? = 3.0;
    *r_bias.get_mut(42).ok_or("b42")? = 3.0;
    let mut ranked: Vec<(u32, f32, f32)> = Vec::with_capacity(n_exp);
    for (i, (&l, &b)) in r_logits.iter().zip(r_bias.iter()).enumerate() {
        let sig = stable_sigmoid(l);
        ranked.push((u32::try_from(i)?, sig + b, sig));
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(top_k);
    let sum_sig: f32 = ranked.iter().map(|e| e.2).sum();
    let route_scale = 8.0f32;
    let want_idx: Vec<u32> = ranked.iter().map(|e| e.0).collect();
    let want_w: Vec<f32> = ranked
        .iter()
        .map(|e| e.2 * (route_scale / (sum_sig + 1.0e-20)))
        .collect();
    let (router_logits_gpu, router_bias_gpu, router_weights_gpu, router_indices_gpu) = (
        tf32(dev, &r_logits)?,
        tf32(dev, &r_bias)?,
        tf32(dev, &vec![0.0f32; top_k])?,
        tu32(dev, &vec![0u32; top_k])?,
    );
    run_stream(dev, |s| {
        record_inkling_router_sigmoid_topk(
            s,
            ks.router_sigmoid_topk.as_ref(),
            (
                &router_logits_gpu,
                &router_bias_gpu,
                &router_weights_gpu,
                &router_indices_gpu,
            ),
            (n_exp, top_k),
            route_scale,
        )
    })?;
    let got_idx = router_indices_gpu.read_u32()?;
    if got_idx != want_idx {
        return Err(format!("[{tag}/router] indices got={got_idx:?} != want={want_idx:?}").into());
    }
    assert_close(
        &format!("{tag}/router_weights"),
        &router_weights_gpu.read_f32()?,
        &want_w,
        PARITY_TOL_F32,
    )?;

    // 8. situ_act, moe_combine, sigmoid_gate_mul, logit_softcap, argmax.
    let gu = rng.vec_f32(2 * 2 * 64, 5.0);
    let mut want_situ = vec![0.0f32; 2 * 64];
    for k in 0..2 {
        for c in 0..64 {
            let gv = gu.get(k * 128 + c).copied().ok_or("g")?;
            let uv = gu.get(k * 128 + 64 + c).copied().ok_or("u")?;
            *want_situ.get_mut(k * 64 + c).ok_or("ws")? = situ(gv, uv, 4.0, 25.0);
        }
    }
    let gate_up_gpu = tf32(dev, &gu)?;
    let g_act = tf32(dev, &vec![0.0f32; 128])?;
    let comb_w = vec![1.5f32, -0.75f32];
    let comb_weights_gpu = tf32(dev, &comb_w)?;
    let g_comb = tf32(dev, &vec![0.0f32; 64])?;
    let gate_l = rng.vec_f32(64, 3.0);
    let gate_logits_gpu = tf32(dev, &gate_l)?;
    let mut logits_vocab = rng.vec_f32(4099, 10.0);
    *logits_vocab.get_mut(3137).ok_or("peak")? = 42.5;
    let g_logits = tf32(dev, &logits_vocab)?;
    let stage1_vals_gpu = tf32(dev, &vec![0.0f32; INKLING_ARGMAX_STAGE1_CHUNKS])?;
    let stage1_idx_gpu = tu32(dev, &vec![0u32; INKLING_ARGMAX_STAGE1_CHUNKS])?;
    let g_tok = tu32(dev, &[0u32])?;
    run_stream(dev, |s| {
        record_inkling_situ_act(
            s,
            ks.situ_act.as_ref(),
            (&gate_up_gpu, &g_act),
            (2, 64),
            (4.0, 25.0),
        )?;
        record_inkling_moe_combine(
            s,
            ks.moe_combine.as_ref(),
            (&g_act, &comb_weights_gpu, &g_comb),
            (64, 2),
        )?;
        record_inkling_sigmoid_gate_mul(
            s,
            ks.sigmoid_gate_mul.as_ref(),
            (&gate_logits_gpu, &g_comb),
            64,
        )?;
        record_inkling_logit_softcap(s, ks.logit_softcap.as_ref(), &g_logits, 4099, 30.0)?;
        record_inkling_argmax_f32(
            s,
            &ks.argmax,
            (&g_logits, &stage1_vals_gpu, &stage1_idx_gpu, &g_tok),
            4099,
        )
    })?;
    assert_close(
        &format!("{tag}/situ_act"),
        &g_act.read_f32()?,
        &want_situ,
        PARITY_TOL_F32,
    )?;
    let mut want_comb = Vec::with_capacity(64);
    for i in 0..64 {
        let a0 = want_situ.get(i).copied().ok_or("a0 OOB")?;
        let a1 = want_situ.get(64 + i).copied().ok_or("a1 OOB")?;
        let gl = gate_l.get(i).copied().ok_or("gl OOB")?;
        want_comb.push((1.5 * a0 - 0.75 * a1) * stable_sigmoid(gl));
    }
    assert_close(
        &format!("{tag}/moe_combine_and_sigmoid_gate"),
        &g_comb.read_f32()?,
        &want_comb,
        PARITY_TOL_F32,
    )?;
    let want_logits: Vec<f32> = logits_vocab.iter().map(|&v| softcap(v, 30.0)).collect();
    assert_close(
        &format!("{tag}/logit_softcap"),
        &g_logits.read_f32()?,
        &want_logits,
        PARITY_TOL_F32,
    )?;
    let got_tok = g_tok.read_u32()?;
    if got_tok != [3137u32] {
        return Err(format!("[{tag}/argmax] got {got_tok:?}, want [3137]").into());
    }
    Ok(())
}

type Ue4m3FullRangeFixture = (Vec<f32>, Vec<u32>, Vec<f32>);

fn build_ue4m3_full_range_fixture() -> Result<Ue4m3FullRangeFixture, Box<dyn Error>> {
    let x = vec![NVFP4_TEST_UNIT_ACT; BLOCK_NVFP4_ELEMS];
    let mut raw = Vec::with_capacity(UE4M3_BYTE_COUNT * BLOCK_NVFP4_BYTES);
    let mut want = Vec::with_capacity(UE4M3_BYTE_COUNT);
    for code in 0..UE4M3_BYTE_COUNT {
        let [byte, ..] = code.to_le_bytes();
        let row_start = raw.len();
        for _sub in 0..NVFP4_SUBBLOCKS_PER_BLOCK {
            raw.push(byte);
        }
        for _q in 0..NVFP4_PACKED_BYTES_PER_BLOCK {
            raw.push(NVFP4_TEST_PACKED_POS_ONE_TWO);
        }
        let row = raw.get(row_start..).ok_or("ue4m3 row OOB")?;
        want.push(dot_nvfp4_f32(row, &x)?);
    }
    let words = strata_pack_le_u32_words(&raw)?;
    Ok((x, words, want))
}

fn verify_ue4m3_full_range_outputs(label: &str, got: &[f32], want: &[f32]) -> TestResult {
    assert_close(label, got, want, PARITY_TOL_NVFP4)?;
    for zero_code in [
        UE4M3_ZERO_BYTE,
        UE4M3_NAN_BYTE,
        UE4M3_NEG_ZERO_BYTE,
        UE4M3_NEG_NAN_BYTE,
    ] {
        let g = got.get(zero_code).copied().ok_or("ue4m3 zero_code OOB")?;
        let w = want
            .get(zero_code)
            .copied()
            .ok_or("ue4m3 want zero_code OOB")?;
        if !g.is_finite() || g.abs() > 0.0 || !w.is_finite() || w.abs() > 0.0 {
            return Err(format!(
                "[{label}] UE4M3 sentinel 0x{zero_code:02X} expected 0.0, got gpu={g} cpu={w}"
            )
            .into());
        }
    }
    for code in UE4M3_HIGH_START_BYTE..=UE4M3_MAX_FINITE_POS_BYTE {
        let pos_g = got.get(code).copied().ok_or("ue4m3 pos OOB")?;
        let sign_code = code + UE4M3_SIGN_BIT_STRIDE;
        let sign_g = got.get(sign_code).copied().ok_or("ue4m3 sign OOB")?;
        if !pos_g.is_finite() || pos_g <= 0.0 || (pos_g - sign_g).abs() > PARITY_TOL_NVFP4 {
            return Err(format!(
                "[{label}] UE4M3 code 0x{code:02X} ({pos_g}) vs 0x{sign_code:02X} ({sign_g}) mismatch"
            )
            .into());
        }
    }
    let max_pos = got
        .get(UE4M3_MAX_FINITE_POS_BYTE)
        .copied()
        .ok_or("ue4m3 0x7E OOB")?;
    let max_sign = got
        .get(UE4M3_MAX_FINITE_SIGN_BYTE)
        .copied()
        .ok_or("ue4m3 0xFE OOB")?;
    if (max_pos - max_sign).abs() > PARITY_TOL_NVFP4 {
        return Err(format!("[{label}] UE4M3 0x7E ({max_pos}) != 0xFE ({max_sign})").into());
    }
    Ok(())
}

fn check_moe_nvfp4_ue4m3_full_range(
    dev: &Arc<dyn ComputeDevice>,
    ks: &InklingKernelSet,
    tag: &str,
) -> TestResult {
    let (x, words, want) = build_ue4m3_full_range_fixture()?;
    let stride = nvfp4_expert_words(UE4M3_BYTE_COUNT, BLOCK_NVFP4_ELEMS)?;
    let g_x = tf32(dev, &x)?;
    let g_idx = tu32(dev, &[0u32])?;
    let g_w = tu32(dev, &words)?;
    let g_sc = tf32(dev, &[1.0f32])?;
    let g_out = tf32(dev, &vec![-1.0f32; UE4M3_BYTE_COUNT])?;
    let dims = InklingMoeNvfp4Dims {
        out_features: UE4M3_BYTE_COUNT,
        in_features: BLOCK_NVFP4_ELEMS,
        top_k: 1,
        num_experts: 1,
        expert_stride_words: stride,
        bank: None,
        is_situ_down: false,
        per_slot_input: false,
        gate_softcap: 0.0,
        up_softcap: 0.0,
    };
    run_stream(dev, |s| {
        record_inkling_moe_nvfp4(
            s,
            ks.moe_nvfp4.as_ref(),
            &InklingMoeNvfp4Bindings {
                in_x: &g_x,
                expert_indices: &g_idx,
                w_nvfp4: &g_w,
                expert_scales: &g_sc,
                out_y: &g_out,
            },
            &dims,
        )
    })?;
    verify_ue4m3_full_range_outputs(
        &format!("{tag}/nvfp4_ue4m3_full_range"),
        &g_out.read_f32()?,
        &want,
    )
}

fn check_strata_nvfp4_ue4m3_full_range(dev: &Arc<dyn ComputeDevice>, tag: &str) -> TestResult {
    let (x, words, want) = build_ue4m3_full_range_fixture()?;
    let kernel = compile_strata_nvfp4_gemv_kernel(dev.as_ref())?;
    let g_x = tf32(dev, &x)?;
    let g_w = tu32(dev, &words)?;
    let g_out = tf32(dev, &vec![-1.0f32; UE4M3_BYTE_COUNT])?;
    strata_nvfp4_gemv_gpu(
        dev.as_ref(),
        &kernel,
        &g_x,
        &g_w,
        &g_out,
        (1, UE4M3_BYTE_COUNT, BLOCK_NVFP4_ELEMS),
        1.0,
    )?;
    verify_ue4m3_full_range_outputs(
        &format!("{tag}/strata_nvfp4_ue4m3_full_range"),
        &g_out.read_f32()?,
        &want,
    )
}

#[test]
fn l200_inkling_wgsl_kernels_dual_backend_parity() -> TestResult {
    let devices = collect_gpu_devices();
    if devices.is_empty() {
        return Err("no GPU compute device (Vulkan or wgpu) available for L200 kernel test".into());
    }
    for (label, dev) in &devices {
        let mut modes = vec![false];
        if device_supports_inkling_subgroups(dev.as_ref()) {
            modes.push(true);
        }
        for sg in modes {
            let tag = format!("{label}/sg={sg}");
            let ks = InklingKernelSet::compile_with_subgroup(dev.as_ref(), Some(sg))?;
            check_moe_nvfp4(dev, &ks, &tag)?;
            check_moe_nvfp4_ue4m3_full_range(dev, &ks, &tag)?;
            check_loop_ops(dev, &ks, &tag)?;
            eprintln!("[L200] PASS {tag}");
        }
        check_strata_nvfp4_ue4m3_full_range(dev, label)?;
        eprintln!("[L200] PASS {label}/strata_nvfp4_ue4m3_full_range");
        check_kquant_windowed_per_slot(dev, label)?;
        eprintln!("[L200] PASS {label}/moe_kquant_windowed_per_slot");
    }
    Ok(())
}
