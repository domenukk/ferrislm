// verification-level: V2
//! `Track L200` dual-backend (`Vulkan` + `wgpu` default + `wgpu` `Checked`) and dual-path
//! (`SUBGROUP = false` and `SUBGROUP = true`) GPU vs CPU parity tests for `inkling_kv_append_f32`,
//! `inkling_nope_attn_f32`, and `inkling_nope_attn_wht_kv4` (with and without frozen `dc_mean`).

#![forbid(unsafe_code)]

use std::{error::Error, sync::Arc};

use flm_common::{Shape, policy::wht_kv4_words_for_elements};
use flm_ops::{
    GpuTensor,
    kernels::{
        inkling::{
            InklingKernelSet, InklingNopeAttnF32Bindings, InklingNopeAttnParams,
            InklingNopeAttnWhtBindings, InklingNopeAttnWhtParams,
            compile_inkling_nope_attn_wht_kv4, device_supports_inkling_subgroups,
            record_inkling_kv_append_f32, record_inkling_nope_attn_f32,
            record_inkling_nope_attn_wht_kv4, record_inkling_wht_kv_pack,
        },
        wht_kv::{
            WHT_GPU_BLOCK_64, WHT_GPU_BLOCK_128, WhtKvPackBindings, WhtKvPackParams, WhtKvPackSpec,
            get_or_compile_wht_kv_pack_kernel,
        },
    },
};
use flm_quant::wht_kv::{compute_key_dc_mean, pack_wht_kv4_row, unpack_wht_kv4_row};
use gpu_compute::{CommandStream, ComputeDevice, WgpuShaderBoundsPolicy};

type TestResult = Result<(), Box<dyn Error>>;

const INV_U16_SCALE: f32 = 1.0 / 65_536.0;
const PARITY_TOL_F32: f32 = 2.5e-4;
const PARITY_TOL_WHT: f32 = 2.0e-3;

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
                out.push((format!("wgpu-default:{:?}", arc.caps().architecture), arc));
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
                out.push((format!("wgpu-checked:{:?}", arc.caps().architecture), arc));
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

struct CpuAttendRefInputs<'a> {
    q: &'a [f32],
    r: &'a [f32],
    rel_bias: &'a [f32],
    sinks: &'a [f32],
    keys: &'a [Vec<f32>],
    vals: &'a [Vec<f32>],
}

#[derive(Clone, Copy)]
struct AttendShape {
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    d_rel: usize,
    rel_extent: usize,
}

fn inv_sqrt_head_dim(head_dim: usize) -> Result<f32, Box<dyn Error>> {
    let head_dim_u16 = u16::try_from(head_dim)?;
    Ok(1.0 / f32::from(head_dim_u16).sqrt())
}

fn cpu_attend_ref(
    inputs: &CpuAttendRefInputs<'_>,
    shape: AttendShape,
    (start_pos, query_pos): (usize, usize),
) -> Result<Vec<f32>, Box<dyn Error>> {
    let inv_sqrt_d = inv_sqrt_head_dim(shape.head_dim)?;
    let grp = shape.q_heads.div_euclid(shape.kv_heads);
    let mut out = vec![0.0f32; shape.q_heads * shape.head_dim];
    for qh in 0..shape.q_heads {
        let kvh = qh.div_euclid(grp);
        let qv = inputs
            .q
            .get(qh * shape.head_dim..(qh + 1) * shape.head_dim)
            .ok_or("qv")?;
        let rv = inputs
            .r
            .get(qh * shape.d_rel..(qh + 1) * shape.d_rel)
            .ok_or("rv")?;
        let sink = inputs.sinks.get(qh).copied().ok_or("sink")?;
        let mut scores = Vec::new();
        let mut max_s = sink;
        for kp in start_pos..=query_pos {
            let kv = inputs
                .keys
                .get(kp)
                .ok_or("kp")?
                .get(kvh * shape.head_dim..(kvh + 1) * shape.head_dim)
                .ok_or("kh")?;
            let qk: f32 = qv.iter().zip(kv.iter()).map(|(&a, &b)| a * b).sum();
            let dist = query_pos - kp;
            let rb = if dist < shape.rel_extent {
                let row = inputs
                    .rel_bias
                    .get(dist * shape.d_rel..(dist + 1) * shape.d_rel)
                    .ok_or("rb")?;
                rv.iter().zip(row.iter()).map(|(&a, &b)| a * b).sum::<f32>()
            } else {
                0.0
            };
            let sc = qk * inv_sqrt_d + rb;
            max_s = max_s.max(sc);
            scores.push(sc);
        }
        let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
        let denom = (sink - max_s).exp() + exps.iter().sum::<f32>();
        for (off, &ew) in exps.iter().enumerate() {
            let p = ew / denom;
            let vv = inputs
                .vals
                .get(start_pos + off)
                .ok_or("vp")?
                .get(kvh * shape.head_dim..(kvh + 1) * shape.head_dim)
                .ok_or("vh")?;
            for d in 0..shape.head_dim {
                let x = vv.get(d).copied().ok_or("vd")?;
                *out.get_mut(qh * shape.head_dim + d).ok_or("od")? += p * x;
            }
        }
    }
    Ok(out)
}

struct NopeAttnFixture {
    shape: AttendShape,
    cap: usize,
    total_toks: usize,
    q: Vec<f32>,
    r: Vec<f32>,
    rel_bias: Vec<f32>,
    sinks: Vec<f32>,
    keys: Vec<Vec<f32>>,
    vals: Vec<Vec<f32>>,
    gq: GpuTensor,
    gr: GpuTensor,
    grb: GpuTensor,
    gs: GpuTensor,
}

fn check_nope_attn_f32_case(
    dev: &Arc<dyn ComputeDevice>,
    ks: &InklingKernelSet,
    fx: &NopeAttnFixture,
    tag: &str,
) -> TestResult {
    let shape = fx.shape;
    let kv_dim = shape.kv_heads * shape.head_dim;
    let base_elems = 32usize;
    let inv_sqrt_d = inv_sqrt_head_dim(shape.head_dim)?;
    let key_cache_gpu = tf32(dev, &vec![0.0f32; base_elems + fx.cap * kv_dim])?;
    let val_cache_gpu = tf32(dev, &vec![0.0f32; base_elems + fx.cap * kv_dim])?;
    for pos in 0..fx.total_toks {
        let gk = tf32(dev, fx.keys.get(pos).ok_or("k")?)?;
        let gv = tf32(dev, fx.vals.get(pos).ok_or("v")?)?;
        let p = InklingNopeAttnParams {
            q_heads: u32::try_from(shape.q_heads)?,
            kv_heads: u32::try_from(shape.kv_heads)?,
            head_dim: u32::try_from(shape.head_dim)?,
            d_rel: u32::try_from(shape.d_rel)?,
            rel_extent: u32::try_from(shape.rel_extent)?,
            query_pos: u32::try_from(pos)?,
            start_pos: 0,
            kv_capacity: u32::try_from(fx.cap)?,
            kv_base_elems: u32::try_from(base_elems)?,
            inv_sqrt_d,
            pad0: 0,
            pad1: 0,
        };
        run_stream(dev, |s| {
            record_inkling_kv_append_f32(
                s,
                ks.kv_append_f32.as_ref(),
                (&gk, &gv, &key_cache_gpu, &val_cache_gpu),
                &p,
            )
        })?;
    }
    let query_pos = fx.total_toks - 1;
    let start_pos = fx.total_toks - fx.cap;
    let p_attn = InklingNopeAttnParams {
        q_heads: u32::try_from(shape.q_heads)?,
        kv_heads: u32::try_from(shape.kv_heads)?,
        head_dim: u32::try_from(shape.head_dim)?,
        d_rel: u32::try_from(shape.d_rel)?,
        rel_extent: u32::try_from(shape.rel_extent)?,
        query_pos: u32::try_from(query_pos)?,
        start_pos: u32::try_from(start_pos)?,
        kv_capacity: u32::try_from(fx.cap)?,
        kv_base_elems: u32::try_from(base_elems)?,
        inv_sqrt_d,
        pad0: 0,
        pad1: 0,
    };
    let out_f32_gpu = tf32(dev, &vec![0.0f32; shape.q_heads * shape.head_dim])?;
    run_stream(dev, |s| {
        record_inkling_nope_attn_f32(
            s,
            ks.nope_attn_f32.as_ref(),
            &InklingNopeAttnF32Bindings {
                q: &fx.gq,
                r: &fx.gr,
                rel_bias: &fx.grb,
                sinks: &fx.gs,
                k_cache: &key_cache_gpu,
                v_cache: &val_cache_gpu,
                out_ctx: &out_f32_gpu,
            },
            &p_attn,
        )
    })?;
    let want_f32 = cpu_attend_ref(
        &CpuAttendRefInputs {
            q: &fx.q,
            r: &fx.r,
            rel_bias: &fx.rel_bias,
            sinks: &fx.sinks,
            keys: &fx.keys,
            vals: &fx.vals,
        },
        shape,
        (start_pos, query_pos),
    )?;
    assert_close(
        &format!("{tag}/nope_attn_f32_d{}", shape.head_dim),
        &out_f32_gpu.read_f32()?,
        &want_f32,
        PARITY_TOL_F32,
    )
}

fn check_nope_attn_wht_case(
    dev: &Arc<dyn ComputeDevice>,
    fx: &NopeAttnFixture,
    subgroup: bool,
    tag: &str,
) -> TestResult {
    let shape = fx.shape;
    let kv_dim = shape.kv_heads * shape.head_dim;
    let query_pos = fx.total_toks - 1;
    let start_pos = fx.total_toks - fx.cap;
    let inv_sqrt_d = inv_sqrt_head_dim(shape.head_dim)?;
    let wht_block = u32::try_from(shape.head_dim)?;
    let words_per_head = wht_kv4_words_for_elements(shape.head_dim);
    let words_per_tok = shape.kv_heads * words_per_head;
    let wht_attn_k = compile_inkling_nope_attn_wht_kv4(dev.as_ref(), wht_block, Some(subgroup))?;
    let flat_k: Vec<f32> = fx.keys.iter().flat_map(|v| v.iter().copied()).collect();
    let dc_vec = compute_key_dc_mean(&flat_k, kv_dim)?;
    let dc_mean_gpu = tf32(dev, &dc_vec)?;
    let dummy_gpu = tf32(dev, &[0.0f32])?;

    for use_dc in [false, true] {
        let pack_k = get_or_compile_wht_kv_pack_kernel(
            dev,
            WhtKvPackSpec {
                wht_block,
                use_dc_mean: use_dc,
                emit_sketch: false,
                indirect_pos: false,
            },
        )?;
        let pack_v = get_or_compile_wht_kv_pack_kernel(
            dev,
            WhtKvPackSpec {
                wht_block,
                use_dc_mean: false,
                emit_sketch: false,
                indirect_pos: false,
            },
        )?;
        let key_words_gpu = tu32(dev, &vec![0u32; fx.cap * words_per_tok])?;
        let val_words_gpu = tu32(dev, &vec![0u32; fx.cap * words_per_tok])?;
        let mut deq_k = Vec::with_capacity(fx.total_toks);
        let mut deq_v = Vec::with_capacity(fx.total_toks);
        for pos in 0..fx.total_toks {
            let k_row = fx.keys.get(pos).ok_or("kr")?;
            let v_row = fx.vals.get(pos).ok_or("vr")?;
            let slot = pos % fx.cap;
            let gk = tf32(dev, k_row)?;
            let gv = tf32(dev, v_row)?;
            let kp = WhtKvPackParams {
                num_tokens: 1,
                row_dim: u32::try_from(kv_dim)?,
                kv4_base_word_offset: u32::try_from(slot * words_per_tok)?,
                kv4_words_per_token: u32::try_from(words_per_tok)?,
                sketch_base_word_offset: 0,
                sketch_words_per_token: 0,
                cap_tokens: 0,
                dc_mean_dim: if use_dc { u32::try_from(kv_dim)? } else { 0 },
            };
            let vp = WhtKvPackParams {
                dc_mean_dim: 0,
                ..kp
            };
            let dc_binding: &dyn gpu_compute::Binding = &dc_mean_gpu;
            run_stream(dev, |s| {
                record_inkling_wht_kv_pack(
                    s,
                    pack_k.as_ref(),
                    wht_block,
                    &WhtKvPackBindings {
                        in_f32: &gk,
                        out_kv4_words: &key_words_gpu,
                        dc_mean: use_dc.then_some(dc_binding),
                        out_sketch_words: None,
                        step_words: None,
                    },
                    &kp,
                )?;
                record_inkling_wht_kv_pack(
                    s,
                    pack_v.as_ref(),
                    wht_block,
                    &WhtKvPackBindings {
                        in_f32: &gv,
                        out_kv4_words: &val_words_gpu,
                        dc_mean: None,
                        out_sketch_words: None,
                        step_words: None,
                    },
                    &vp,
                )
            })?;
            let mut dk = vec![0.0f32; kv_dim];
            let mut dv = vec![0.0f32; kv_dim];
            for kvh in 0..shape.kv_heads {
                let mut pkw = vec![0u32; words_per_head];
                let mut pvw = vec![0u32; words_per_head];
                let mu = if use_dc {
                    Some(
                        dc_vec
                            .get(kvh * shape.head_dim..(kvh + 1) * shape.head_dim)
                            .ok_or("mu")?,
                    )
                } else {
                    None
                };
                pack_wht_kv4_row(
                    k_row
                        .get(kvh * shape.head_dim..(kvh + 1) * shape.head_dim)
                        .ok_or("kh")?,
                    mu,
                    shape.head_dim,
                    &mut pkw,
                )?;
                unpack_wht_kv4_row(
                    &pkw,
                    mu,
                    shape.head_dim,
                    shape.head_dim,
                    dk.get_mut(kvh * shape.head_dim..(kvh + 1) * shape.head_dim)
                        .ok_or("dkh")?,
                )?;
                pack_wht_kv4_row(
                    v_row
                        .get(kvh * shape.head_dim..(kvh + 1) * shape.head_dim)
                        .ok_or("vh")?,
                    None,
                    shape.head_dim,
                    &mut pvw,
                )?;
                unpack_wht_kv4_row(
                    &pvw,
                    None,
                    shape.head_dim,
                    shape.head_dim,
                    dv.get_mut(kvh * shape.head_dim..(kvh + 1) * shape.head_dim)
                        .ok_or("dvh")?,
                )?;
            }
            deq_k.push(dk);
            deq_v.push(dv);
        }
        let wht_out_gpu = tf32(dev, &vec![0.0f32; shape.q_heads * shape.head_dim])?;
        let wp = InklingNopeAttnWhtParams {
            q_heads: u32::try_from(shape.q_heads)?,
            kv_heads: u32::try_from(shape.kv_heads)?,
            head_dim: u32::try_from(shape.head_dim)?,
            d_rel: u32::try_from(shape.d_rel)?,
            rel_extent: u32::try_from(shape.rel_extent)?,
            query_pos: u32::try_from(query_pos)?,
            start_pos: u32::try_from(start_pos)?,
            kv_capacity: u32::try_from(fx.cap)?,
            kv_base_words: 0,
            words_per_head: u32::try_from(words_per_head)?,
            use_dc_mean: u32::from(use_dc),
            inv_sqrt_d,
        };
        run_stream(dev, |s| {
            record_inkling_nope_attn_wht_kv4(
                s,
                wht_attn_k.as_ref(),
                &InklingNopeAttnWhtBindings {
                    q: &fx.gq,
                    r: &fx.gr,
                    rel_bias: &fx.grb,
                    sinks: &fx.gs,
                    dc_mean: if use_dc { &dc_mean_gpu } else { &dummy_gpu },
                    k_kv4_words: &key_words_gpu,
                    v_kv4_words: &val_words_gpu,
                    out_ctx: &wht_out_gpu,
                },
                &wp,
            )
        })?;
        let want_wht = cpu_attend_ref(
            &CpuAttendRefInputs {
                q: &fx.q,
                r: &fx.r,
                rel_bias: &fx.rel_bias,
                sinks: &fx.sinks,
                keys: &deq_k,
                vals: &deq_v,
            },
            shape,
            (start_pos, query_pos),
        )?;
        assert_close(
            &format!("{tag}/nope_attn_wht_d{}_dc{use_dc}", shape.head_dim),
            &wht_out_gpu.read_f32()?,
            &want_wht,
            PARITY_TOL_WHT,
        )?;
    }
    Ok(())
}

fn check_nope_attn_f32_and_wht(
    dev: &Arc<dyn ComputeDevice>,
    ks: &InklingKernelSet,
    subgroup: bool,
    tag: &str,
) -> TestResult {
    let mut rng = DetRng::new(0xDEAD_BEEF_CAFE_BABE);
    let (q_heads, kv_heads, d_rel, rel_extent, cap, total_toks) = (6usize, 2, 16, 4, 6, 10);
    for head_dim in [WHT_GPU_BLOCK_64 as usize, WHT_GPU_BLOCK_128 as usize] {
        let shape = AttendShape {
            q_heads,
            kv_heads,
            head_dim,
            d_rel,
            rel_extent,
        };
        let kv_dim = kv_heads * head_dim;
        let q = rng.vec_f32(q_heads * head_dim, 0.7);
        let r = rng.vec_f32(q_heads * d_rel, 0.7);
        let rel_bias = rng.vec_f32(rel_extent * d_rel, 0.5);
        let sinks = rng.vec_f32(q_heads, 0.8);
        let mut keys = Vec::with_capacity(total_toks);
        let mut vals = Vec::with_capacity(total_toks);
        for _ in 0..total_toks {
            keys.push(rng.vec_f32(kv_dim, 0.7));
            vals.push(rng.vec_f32(kv_dim, 0.7));
        }
        let fx = NopeAttnFixture {
            shape,
            cap,
            total_toks,
            gq: tf32(dev, &q)?,
            gr: tf32(dev, &r)?,
            grb: tf32(dev, &rel_bias)?,
            gs: tf32(dev, &sinks)?,
            q,
            r,
            rel_bias,
            sinks,
            keys,
            vals,
        };
        check_nope_attn_f32_case(dev, ks, &fx, tag)?;
        check_nope_attn_wht_case(dev, &fx, subgroup, tag)?;
    }
    Ok(())
}

const INV_SQRT_64: f32 = 0.125;

fn expect_record_err(
    label: &str,
    res: flm_common::Result<()>,
    expected_substr: &str,
) -> TestResult {
    match res {
        Ok(()) => {
            Err(format!("[{label}] expected Err containing '{expected_substr}', got Ok").into())
        }
        Err(err) => {
            let msg = err.to_string();
            if !msg.contains(expected_substr) {
                return Err(format!(
                    "[{label}] expected Err containing '{expected_substr}', got: {msg}"
                )
                .into());
            }
            Ok(())
        }
    }
}

fn check_nope_attn_bounds_guards(
    dev: &Arc<dyn ComputeDevice>,
    ks: &InklingKernelSet,
    subgroup: bool,
    tag: &str,
) -> TestResult {
    let q_heads_u32 = 2u32;
    let kv_heads_u32 = 2u32;
    let d_rel_u32 = 16u32;
    let rel_extent_u32 = 4u32;
    let cap_u32 = 4u32;
    let q_heads = usize::try_from(q_heads_u32)?;
    let kv_heads = usize::try_from(kv_heads_u32)?;
    let d_rel = usize::try_from(d_rel_u32)?;
    let rel_extent = usize::try_from(rel_extent_u32)?;
    let cap = usize::try_from(cap_u32)?;
    let head_dim_64 = usize::try_from(WHT_GPU_BLOCK_64)?;
    let max_head_dim = usize::try_from(WHT_GPU_BLOCK_128)?;
    let words_per_head_64 = wht_kv4_words_for_elements(head_dim_64);
    let words_per_head_128 = wht_kv4_words_for_elements(max_head_dim);
    let words_per_head_64_u32 = u32::try_from(words_per_head_64)?;
    let words_per_head_128_u32 = u32::try_from(words_per_head_128)?;
    let g_q = tf32(dev, &vec![0.0f32; q_heads * max_head_dim])?;
    let g_r = tf32(dev, &vec![0.0f32; q_heads * d_rel])?;
    let g_rb = tf32(dev, &vec![0.0f32; rel_extent * d_rel])?;
    let g_sinks = tf32(dev, &vec![0.0f32; q_heads])?;
    let dc_mean_gpu = tf32(dev, &vec![0.0f32; kv_heads * max_head_dim])?;
    let key_cache_gpu = tf32(dev, &vec![0.0f32; cap * kv_heads * max_head_dim])?;
    let val_cache_gpu = tf32(dev, &vec![0.0f32; cap * kv_heads * max_head_dim])?;
    let key_words_gpu = tu32(dev, &vec![0u32; cap * kv_heads * words_per_head_128])?;
    let val_words_gpu = tu32(dev, &vec![0u32; cap * kv_heads * words_per_head_128])?;
    let g_out = tf32(dev, &vec![0.0f32; q_heads * max_head_dim])?;

    let wht_k64 =
        compile_inkling_nope_attn_wht_kv4(dev.as_ref(), WHT_GPU_BLOCK_64, Some(subgroup))?;
    let wht_k128 =
        compile_inkling_nope_attn_wht_kv4(dev.as_ref(), WHT_GPU_BLOCK_128, Some(subgroup))?;
    let wht_bindings = InklingNopeAttnWhtBindings {
        q: &g_q,
        r: &g_r,
        rel_bias: &g_rb,
        sinks: &g_sinks,
        dc_mean: &dc_mean_gpu,
        k_kv4_words: &key_words_gpu,
        v_kv4_words: &val_words_gpu,
        out_ctx: &g_out,
    };
    let f32_bindings = InklingNopeAttnF32Bindings {
        q: &g_q,
        r: &g_r,
        rel_bias: &g_rb,
        sinks: &g_sinks,
        k_cache: &key_cache_gpu,
        v_cache: &val_cache_gpu,
        out_ctx: &g_out,
    };

    let base_wht = InklingNopeAttnWhtParams {
        q_heads: q_heads_u32,
        kv_heads: kv_heads_u32,
        head_dim: WHT_GPU_BLOCK_64,
        d_rel: d_rel_u32,
        rel_extent: rel_extent_u32,
        query_pos: 1,
        start_pos: 0,
        kv_capacity: cap_u32,
        kv_base_words: 0,
        words_per_head: words_per_head_64_u32,
        use_dc_mean: 0,
        inv_sqrt_d: INV_SQRT_64,
    };
    let mut stream = CommandStream::recording(Arc::clone(dev))?;

    // 1. head_dim != kernel.workgroup_size()[0] (both 128 on wg64 and 64 on wg128).
    let mismatch_128_on_64 = InklingNopeAttnWhtParams {
        head_dim: WHT_GPU_BLOCK_128,
        words_per_head: words_per_head_128_u32,
        ..base_wht
    };
    expect_record_err(
        &format!("{tag}/wht_head_dim_128_on_wg64"),
        record_inkling_nope_attn_wht_kv4(
            &mut stream,
            wht_k64.as_ref(),
            &wht_bindings,
            &mismatch_128_on_64,
        ),
        "workgroup_size",
    )?;
    expect_record_err(
        &format!("{tag}/wht_head_dim_64_on_wg128"),
        record_inkling_nope_attn_wht_kv4(&mut stream, wht_k128.as_ref(), &wht_bindings, &base_wht),
        "workgroup_size",
    )?;

    // 2. words_per_head < expected_words ((head_dim / 64) * 9).
    let short_words_64 = InklingNopeAttnWhtParams {
        words_per_head: words_per_head_64_u32 - 1,
        ..base_wht
    };
    expect_record_err(
        &format!("{tag}/wht_short_words_64"),
        record_inkling_nope_attn_wht_kv4(
            &mut stream,
            wht_k64.as_ref(),
            &wht_bindings,
            &short_words_64,
        ),
        "words_per_head",
    )?;
    let short_words_128 = InklingNopeAttnWhtParams {
        head_dim: WHT_GPU_BLOCK_128,
        words_per_head: words_per_head_128_u32 - 1,
        ..base_wht
    };
    expect_record_err(
        &format!("{tag}/wht_short_words_128"),
        record_inkling_nope_attn_wht_kv4(
            &mut stream,
            wht_k128.as_ref(),
            &wht_bindings,
            &short_words_128,
        ),
        "words_per_head",
    )?;

    // 3. query_pos == u32::MAX rejected on WHT-KV4 recorder.
    let overflow_wht = InklingNopeAttnWhtParams {
        query_pos: u32::MAX,
        start_pos: u32::MAX,
        ..base_wht
    };
    expect_record_err(
        &format!("{tag}/wht_query_pos_u32_max"),
        record_inkling_nope_attn_wht_kv4(
            &mut stream,
            wht_k64.as_ref(),
            &wht_bindings,
            &overflow_wht,
        ),
        "u32::MAX",
    )?;

    // 4. query_pos == u32::MAX rejected on F32 recorder.
    let overflow_f32 = InklingNopeAttnParams {
        q_heads: q_heads_u32,
        kv_heads: kv_heads_u32,
        head_dim: WHT_GPU_BLOCK_64,
        d_rel: d_rel_u32,
        rel_extent: rel_extent_u32,
        query_pos: u32::MAX,
        start_pos: u32::MAX,
        kv_capacity: cap_u32,
        kv_base_elems: 0,
        inv_sqrt_d: INV_SQRT_64,
        pad0: 0,
        pad1: 0,
    };
    expect_record_err(
        &format!("{tag}/f32_query_pos_u32_max"),
        record_inkling_nope_attn_f32(
            &mut stream,
            ks.nope_attn_f32.as_ref(),
            &f32_bindings,
            &overflow_f32,
        ),
        "u32::MAX",
    )
}

#[test]
fn l200_inkling_attn_wgsl_dual_backend_parity() -> TestResult {
    let devices = collect_gpu_devices();
    if devices.is_empty() {
        return Err("no GPU compute device (Vulkan or wgpu) available for L200 attn test".into());
    }
    for (label, dev) in &devices {
        let mut modes = vec![false];
        if device_supports_inkling_subgroups(dev.as_ref()) {
            modes.push(true);
        }
        for sg in modes {
            let tag = format!("{label}/sg={sg}");
            let ks = InklingKernelSet::compile_with_subgroup(dev.as_ref(), Some(sg))?;
            check_nope_attn_f32_and_wht(dev, &ks, sg, &tag)?;
            check_nope_attn_bounds_guards(dev, &ks, sg, &tag)?;
            eprintln!("[L200-ATTN] PASS {tag}");
        }
    }
    Ok(())
}
