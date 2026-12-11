// verification-level: V2
//! `Track L197.A` GPU vs CPU parity suite for `wht_kv_pack`, `gqa_decode_wht_kv4`,
//! `mla_decode_wht_kv4`, `wht_page_score`, and `wht_page_topk` across `CpuDevice`,
//! `VulkanDevice` (physical GPU and Lavapipe), and `WgpuDevice` (`Trusted` and `Checked` bounds).

#![forbid(unsafe_code)]

use std::{error::Error, sync::Arc};

use flm_common::{
    Shape,
    policy::{wht_kv4_words_for_elements, wht_sketch_2bit_words_for_elements},
};
use flm_ops::{
    CpuDevice, GpuTensor,
    kernels::wht_kv::{
        GqaWhtKv4Bindings, GqaWhtKv4CpuInputs, GqaWhtKv4Params, GqaWhtKv4Spec, MlaKvBBindings,
        MlaKvBWeightsRef, MlaWhtKv4Bindings, MlaWhtKv4CpuInputs, MlaWhtKv4Params,
        WHT_ATTN_FLAG_HAS_SINK, WHT_ATTN_FLAG_USE_DC_MEAN, WHT_GPU_BLOCK_64, WHT_GPU_BLOCK_128,
        WHT_PAGE_FLAG_Q_PREROTATED, WhtKvPackBindings, WhtKvPackParams, WhtPageScoreParams,
        WhtPageTopkParams, centroid_record_words, get_or_compile_gqa_wht_kv4_kernel,
        gqa_decode_wht_kv4_cpu, gqa_decode_wht_kv4_gpu, mla_decode_wht_kv4_cpu,
        mla_decode_wht_kv4_gpu, mla_wht_kv4_token_words, pack_mla_wht_kv4_token_cpu,
        pack_page_centroid_record, select_gpu_wht_block, wht_kv_pack_cpu, wht_kv_pack_gpu,
        wht_page_score_cpu, wht_page_score_gpu, wht_page_topk_cpu, wht_page_topk_gpu,
    },
};
use flm_quant::{
    BF16_SIGN_SHIFT, f32_to_bf16_bits,
    wht_kv::{
        PageCentroid, compute_key_dc_mean, pack_wht_2bit_sketch_row, pack_wht_kv4_row,
        unpack_wht_kv4_row, wht_rotate_row_inplace,
    },
};
use gpu_compute::{ComputeDevice, WgpuShaderBoundsPolicy};

type TestResult = Result<(), Box<dyn Error>>;

const GQA_PARITY_TOL: f32 = 2.5e-4;
const MLA_PARITY_TOL: f32 = 5.0e-4;
const SCORE_PARITY_TOL: f32 = 5.0e-4;
const CENTROID_DENSE_TOL: f32 = 2.0e-3;
const PACK_UNPACK_TOL: f32 = 5.0e-3;
const LOW_U16_MASK: u32 = 0xFFFF;
const Q4_GROUP_ELEMS: usize = 64;
const NIBBLE_BITS: u32 = 4;
const INV_U16_SCALE: f32 = 1.0 / 65_536.0;

fn to_u32(val: usize) -> Result<u32, Box<dyn Error>> {
    u32::try_from(val).map_err(|err| format!("usize {val} overflows u32: {err}").into())
}

fn inv_sqrt_dim(dim: usize) -> Result<f32, Box<dyn Error>> {
    let dim_u16 = u16::try_from(dim).map_err(|err| format!("dim {dim} overflows u16: {err}"))?;
    Ok(1.0 / f32::from(dim_u16).sqrt())
}

fn range_ref<T>(slice: &[T], start: usize, end: usize) -> Result<&[T], Box<dyn Error>> {
    slice.get(start..end).ok_or_else(|| {
        format!(
            "slice range {start}..{end} out of bounds (len={})",
            slice.len()
        )
        .into()
    })
}

fn range_mut<T>(slice: &mut [T], start: usize, end: usize) -> Result<&mut [T], Box<dyn Error>> {
    let len = slice.len();
    slice
        .get_mut(start..end)
        .ok_or_else(|| format!("slice range {start}..{end} out of bounds (len={len})").into())
}

fn nearest_u4(scaled: f32) -> u32 {
    let mut best = 0u32;
    let mut best_dist = f32::INFINITY;
    for q in 0u8..=15u8 {
        let dist = (scaled - f32::from(q)).abs();
        if dist < best_dist {
            best_dist = dist;
            best = u32::from(q);
        }
    }
    best
}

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
}

fn collect_test_devices() -> Vec<(String, Arc<dyn ComputeDevice>)> {
    let mut out: Vec<(String, Arc<dyn ComputeDevice>)> = Vec::new();
    let cpu: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    out.push(("cpu".to_owned(), cpu));

    #[cfg(feature = "vulkan")]
    match gpu_compute::vulkan::Context::new() {
        Ok(vk_ctx) => {
            let label = format!("vulkan:{}", vk_ctx.device_name());
            let dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
            out.push((label, dev));
        }
        Err(err) => {
            tracing::warn!(error = %err, "VulkanDevice unavailable in test environment");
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

fn shape_of(dims: &[usize]) -> Shape {
    match dims {
        [a] => Shape::from([*a]),
        [a, b] => Shape::from([*a, *b]),
        [a, b, c] => Shape::from([*a, *b, *c]),
        _ => Shape::from([dims.iter().product::<usize>()]),
    }
}

fn tf32(
    dev: &Arc<dyn ComputeDevice>,
    dims: &[usize],
    data: &[f32],
) -> flm_common::Result<GpuTensor> {
    GpuTensor::from_f32(Arc::clone(dev), shape_of(dims), data)
}

fn tu32(
    dev: &Arc<dyn ComputeDevice>,
    dims: &[usize],
    data: &[u32],
) -> flm_common::Result<GpuTensor> {
    GpuTensor::from_u32(Arc::clone(dev), shape_of(dims), data)
}

fn tzf32(dev: &Arc<dyn ComputeDevice>, dims: &[usize]) -> flm_common::Result<GpuTensor> {
    let n: usize = dims.iter().product();
    GpuTensor::from_f32(Arc::clone(dev), shape_of(dims), &vec![0.0f32; n])
}

fn tzu32(dev: &Arc<dyn ComputeDevice>, dims: &[usize]) -> flm_common::Result<GpuTensor> {
    let n: usize = dims.iter().product();
    GpuTensor::from_u32(Arc::clone(dev), shape_of(dims), &vec![0u32; n])
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()))
}

/// Checks that every sub-block scale agrees within 1 bf16 ULP and every nibble code within `<= 1` step.
fn verify_kv4_words_parity(
    label: &str,
    gpu_words: &[u32],
    cpu_words: &[u32],
    row_dim: usize,
    wht_block: usize,
) -> TestResult {
    if gpu_words.len() != cpu_words.len() {
        return Err(format!(
            "[{label}] kv4 len mismatch: {} vs {}",
            gpu_words.len(),
            cpu_words.len()
        )
        .into());
    }
    let (g_sbs, _) = gpu_words.as_chunks::<9>();
    let (c_sbs, _) = cpu_words.as_chunks::<9>();
    for (sb, (&[g_sw, g1, g2, g3, g4, g5, g6, g7, g8], &[c_sw, c1, c2, c3, c4, c5, c6, c7, c8])) in
        g_sbs.iter().zip(c_sbs.iter()).enumerate()
    {
        for sub in 0..2u32 {
            let gs = (g_sw >> (sub * 16)) & LOW_U16_MASK;
            let cs = (c_sw >> (sub * 16)) & LOW_U16_MASK;
            let diff = gs.abs_diff(cs);
            if diff > 1 {
                return Err(format!(
                    "[{label}] sb={sb} sub={sub}: bf16 scale mismatch gpu=0x{gs:04X} cpu=0x{cs:04X}"
                )
                .into());
            }
        }
        let g_nib_words = [g1, g2, g3, g4, g5, g6, g7, g8];
        let c_nib_words = [c1, c2, c3, c4, c5, c6, c7, c8];
        for (w, (&gw_word, &cw_word)) in g_nib_words.iter().zip(c_nib_words.iter()).enumerate() {
            for lane in 0..8u32 {
                let gn = (gw_word >> (lane * 4)) & 0x0F;
                let cn = (cw_word >> (lane * 4)) & 0x0F;
                if gn == cn {
                    continue;
                }
                // Boundary cross at zero flips between -m0 (0) and +m0 (8); adjacent levels differ by 1.
                let zero_flip = (gn == 0 && cn == 8) || (gn == 8 && cn == 0);
                let same_sign_adj = (gn & 8) == (cn & 8) && (gn & 7).abs_diff(cn & 7) <= 1;
                if !zero_flip && !same_sign_adj {
                    return Err(format!(
                        "[{label}] sb={sb} w={} lane={lane}: code mismatch gpu={gn} cpu={cn}",
                        w + 1
                    )
                    .into());
                }
            }
        }
    }
    let words_per_row = wht_kv4_words_for_elements(row_dim);
    let mut g_unp = vec![0.0f32; row_dim];
    let mut c_unp = vec![0.0f32; row_dim];
    for (gr, cr) in gpu_words
        .chunks_exact(words_per_row)
        .zip(cpu_words.chunks_exact(words_per_row))
    {
        unpack_wht_kv4_row(gr, None, row_dim, wht_block, &mut g_unp)?;
        unpack_wht_kv4_row(cr, None, row_dim, wht_block, &mut c_unp)?;
        let err = max_abs_diff(&g_unp, &c_unp);
        if err > PACK_UNPACK_TOL {
            return Err(format!("[{label}] unpacked parity err {err} > {PACK_UNPACK_TOL}").into());
        }
    }
    Ok(())
}

/// Quantizes an `f32` matrix `[rows, cols]` (`cols % 64 == 0`) into group-64 affine Q4 `(wq, packed_sb)`.
fn quantize_matrix_q4_group64(src: &[f32], rows: usize, cols: usize) -> (Vec<u32>, Vec<u32>) {
    let words_per_row = cols >> 3;
    let groups_per_row = cols >> 6;
    let mut wq = vec![0u32; rows * words_per_row];
    let mut sb = vec![0u32; rows * groups_per_row];
    let (src_groups, _) = src.as_chunks::<Q4_GROUP_ELEMS>();
    let (wq_groups, _) = wq.as_chunks_mut::<8>();
    for ((grp, sb_slot), wq_grp) in src_groups
        .iter()
        .zip(sb.iter_mut())
        .zip(wq_groups.iter_mut())
    {
        let vmin = grp.iter().copied().fold(f32::INFINITY, f32::min);
        let vmax = grp.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let raw_s = if vmax > vmin {
            (vmax - vmin) / 15.0
        } else {
            0.0
        };
        let s_bits = f32_to_bf16_bits(raw_s);
        let b_bits = f32_to_bf16_bits(vmin);
        *sb_slot = u32::from(s_bits) | (u32::from(b_bits) << BF16_SIGN_SHIFT);
        let s_f = flm_quant::bf16_bits_to_f32(s_bits);
        let b_f = flm_quant::bf16_bits_to_f32(b_bits);
        let inv_s = if s_f > 0.0 { 1.0 / s_f } else { 0.0 };
        let (grp8s, _) = grp.as_chunks::<8>();
        for (lanes, w_slot) in grp8s.iter().zip(wq_grp.iter_mut()) {
            let mut packed = 0u32;
            let mut shift = 0u32;
            for &v in lanes {
                packed |= (nearest_u4((v - b_f) * inv_s) & 0x0F) << shift;
                shift += NIBBLE_BITS;
            }
            *w_slot = packed;
        }
    }
    (wq, sb)
}

fn check_pack_parity_on_device(label: &str, dev: &Arc<dyn ComputeDevice>) -> TestResult {
    let mut rng = DetRng::new(0x1970_0001);
    for &(row_dim, wht_block) in &[
        (64usize, WHT_GPU_BLOCK_64),
        (128, WHT_GPU_BLOCK_128),
        (512, WHT_GPU_BLOCK_128),
    ] {
        let num_tokens = 6usize;
        let kv4_w = wht_kv4_words_for_elements(row_dim);
        let blocks = row_dim
            .checked_div(wht_block as usize)
            .ok_or("zero wht_block")?;
        let sk_w = blocks * wht_sketch_2bit_words_for_elements(wht_block as usize);
        let input: Vec<f32> = (0..num_tokens * row_dim)
            .map(|i| {
                let spike = if i % 29 == 0 { 12.0 } else { 1.0 };
                rng.next_f32(spike)
            })
            .collect();
        let dc_mean = compute_key_dc_mean(&input, row_dim)?;

        // Mode A: Direct, no DC-mean, no sketch.
        let p_plain = WhtKvPackParams {
            num_tokens: to_u32(num_tokens)?,
            row_dim: to_u32(row_dim)?,
            kv4_base_word_offset: 0,
            kv4_words_per_token: to_u32(kv4_w)?,
            sketch_base_word_offset: 0,
            sketch_words_per_token: 0,
            cap_tokens: 0,
            dc_mean_dim: 0,
        };
        let mut cpu_kv4 = vec![0u32; num_tokens * kv4_w];
        wht_kv_pack_cpu(
            &input,
            None,
            &p_plain,
            wht_block as usize,
            None,
            &mut cpu_kv4,
            None,
        )?;

        let t_in = tf32(dev, &[num_tokens, row_dim], &input)?;
        let t_kv4 = tzu32(dev, &[num_tokens * kv4_w])?;
        wht_kv_pack_gpu(
            dev,
            wht_block,
            &WhtKvPackBindings {
                in_f32: &t_in,
                out_kv4_words: &t_kv4,
                dc_mean: None,
                out_sketch_words: None,
                step_words: None,
            },
            &p_plain,
        )?;
        let gpu_kv4 = t_kv4.read_u32()?;
        verify_kv4_words_parity(
            &format!("{label}/pack_plain_{row_dim}"),
            &gpu_kv4,
            &cpu_kv4,
            row_dim,
            wht_block as usize,
        )?;

        // Mode B: DC-mean + EMIT_SKETCH + INDIRECT_POS with ring wrap (pos = 11, cap = 8).
        let cap_tokens = 8usize;
        let step = [11u32, 12u32];
        let p_full = WhtKvPackParams {
            num_tokens: 1,
            row_dim: to_u32(row_dim)?,
            kv4_base_word_offset: 4,
            kv4_words_per_token: to_u32(kv4_w)?,
            sketch_base_word_offset: 2,
            sketch_words_per_token: to_u32(sk_w)?,
            cap_tokens: to_u32(cap_tokens)?,
            dc_mean_dim: to_u32(row_dim)?,
        };
        let single = range_ref(&input, 0, row_dim)?;
        let mut cpu_ring_kv4 = vec![0xA5A5_5A5Au32; 4 + cap_tokens * kv4_w];
        let mut cpu_ring_sk = vec![0x5A5A_A5A5u32; 2 + cap_tokens * sk_w];
        wht_kv_pack_cpu(
            single,
            Some(&dc_mean),
            &p_full,
            wht_block as usize,
            Some(&step),
            &mut cpu_ring_kv4,
            Some(&mut cpu_ring_sk),
        )?;

        let t_single = tf32(dev, &[1, row_dim], single)?;
        let t_dc = tf32(dev, &[row_dim], &dc_mean)?;
        let t_ring_kv4 = tu32(
            dev,
            &[cpu_ring_kv4.len()],
            &vec![0xA5A5_5A5Au32; cpu_ring_kv4.len()],
        )?;
        let t_ring_sk = tu32(
            dev,
            &[cpu_ring_sk.len()],
            &vec![0x5A5A_A5A5u32; cpu_ring_sk.len()],
        )?;
        let t_step = tu32(dev, &[2], &step)?;
        wht_kv_pack_gpu(
            dev,
            wht_block,
            &WhtKvPackBindings {
                in_f32: &t_single,
                out_kv4_words: &t_ring_kv4,
                dc_mean: Some(&t_dc),
                out_sketch_words: Some(&t_ring_sk),
                step_words: Some(&t_step),
            },
            &p_full,
        )?;
        let gpu_ring_kv4 = t_ring_kv4.read_u32()?;
        let gpu_ring_sk = t_ring_sk.read_u32()?;

        // Untouched slots must be preserved bit-for-bit; target slot 11 % 8 == 3 must match!
        let target_slot = 3usize;
        let kv_off = 4 + target_slot * kv4_w;
        assert_eq!(
            range_ref(&gpu_ring_kv4, 0, kv_off)?,
            range_ref(&cpu_ring_kv4, 0, kv_off)?
        );
        assert_eq!(
            range_ref(&gpu_ring_kv4, kv_off + kv4_w, gpu_ring_kv4.len())?,
            range_ref(&cpu_ring_kv4, kv_off + kv4_w, cpu_ring_kv4.len())?
        );
        verify_kv4_words_parity(
            &format!("{label}/pack_full_{row_dim}"),
            range_ref(&gpu_ring_kv4, kv_off, kv_off + kv4_w)?,
            range_ref(&cpu_ring_kv4, kv_off, kv_off + kv4_w)?,
            row_dim,
            wht_block as usize,
        )?;
        let sk_off = 2 + target_slot * sk_w;
        assert_eq!(
            range_ref(&gpu_ring_sk, 0, sk_off)?,
            range_ref(&cpu_ring_sk, 0, sk_off)?
        );
        assert_eq!(
            range_ref(&gpu_ring_sk, sk_off + sk_w, gpu_ring_sk.len())?,
            range_ref(&cpu_ring_sk, sk_off + sk_w, cpu_ring_sk.len())?
        );
        let g_sk_word = *gpu_ring_sk.get(sk_off).ok_or("missing gpu sketch scale")?;
        let c_sk_word = *cpu_ring_sk.get(sk_off).ok_or("missing cpu sketch scale")?;
        assert!((g_sk_word & LOW_U16_MASK).abs_diff(c_sk_word & LOW_U16_MASK) <= 1);
    }
    Ok(())
}

fn check_gqa_dense_parity_on_device(
    label: &str,
    dev: &Arc<dyn ComputeDevice>,
    rng: &mut DetRng,
) -> TestResult {
    // 1. Dense + sliding_window + softcap + explicit sink across head_dim = 64, 128, 256.
    for &head_dim in &[64usize, 128, 256] {
        let wht_block = select_gpu_wht_block(head_dim)?;
        let num_heads = 8usize;
        let num_kv_heads = 2usize;
        let seq_len = 40usize;
        let words_per_head = wht_kv4_words_for_elements(head_dim);
        let row_dim = num_kv_heads * head_dim;

        let q: Vec<f32> = std::iter::repeat_with(|| rng.next_f32(1.0))
            .take(num_heads * head_dim)
            .collect();
        let k_raw: Vec<f32> = (0..seq_len * row_dim)
            .map(|i| rng.next_f32(if i % 17 == 0 { 6.0 } else { 1.0 }) + 1.5)
            .collect();
        let v_raw: Vec<f32> = std::iter::repeat_with(|| rng.next_f32(1.2))
            .take(seq_len * row_dim)
            .collect();
        let dc_mean = compute_key_dc_mean(&k_raw, row_dim)?;

        let mut k_words = vec![0u32; seq_len * num_kv_heads * words_per_head];
        let mut v_words = vec![0u32; seq_len * num_kv_heads * words_per_head];
        for t in 0..seq_len {
            for kh in 0..num_kv_heads {
                let off = (t * num_kv_heads + kh) * head_dim;
                let woff = (t * num_kv_heads + kh) * words_per_head;
                pack_wht_kv4_row(
                    range_ref(&k_raw, off, off + head_dim)?,
                    Some(range_ref(&dc_mean, kh * head_dim, (kh + 1) * head_dim)?),
                    wht_block as usize,
                    range_mut(&mut k_words, woff, woff + words_per_head)?,
                )?;
                pack_wht_kv4_row(
                    range_ref(&v_raw, off, off + head_dim)?,
                    None,
                    wht_block as usize,
                    range_mut(&mut v_words, woff, woff + words_per_head)?,
                )?;
            }
        }

        let t_q = tf32(dev, &[num_heads, head_dim], &q)?;
        let t_k = tu32(dev, &[k_words.len()], &k_words)?;
        let t_v = tu32(dev, &[v_words.len()], &v_words)?;
        let t_dc = tf32(dev, &[row_dim], &dc_mean)?;
        let t_out = tzf32(dev, &[num_heads, head_dim])?;

        // Subcase (a): dense + explicit sink + DC-mean folding + INDIRECT_POS.
        let step = [28u32, 29u32];
        let t_step = tu32(dev, &[2], &step)?;
        let p_dense_sink = GqaWhtKv4Params {
            seq_len: to_u32(seq_len)?,
            num_heads: to_u32(num_heads)?,
            num_kv_heads: to_u32(num_kv_heads)?,
            head_dim: to_u32(head_dim)?,
            scale: inv_sqrt_dim(head_dim)?,
            softcap: 0.0,
            sliding_window: 0,
            flags: WHT_ATTN_FLAG_USE_DC_MEAN | WHT_ATTN_FLAG_HAS_SINK,
            sink_logit: 0.85,
            cap_tokens: to_u32(seq_len)?,
            anchor_tokens: 0,
            recent_window: 0,
            page_tokens: 0,
            num_selected_pages: 0,
            selected_pages_stride: 0,
            num_far_pages: 0,
        };
        let mut cpu_out = vec![0.0f32; num_heads * head_dim];
        gqa_decode_wht_kv4_cpu(
            &GqaWhtKv4CpuInputs {
                in_q: &q,
                in_k_words: &k_words,
                in_v_words: &v_words,
                dc_mean: &dc_mean,
                selected_pages: None,
                page_centroids: None,
                step_words: Some(&step),
                wht_block: wht_block as usize,
            },
            &p_dense_sink,
            &mut cpu_out,
        )?;
        gqa_decode_wht_kv4_gpu(
            dev,
            wht_block,
            &GqaWhtKv4Bindings {
                in_q: &t_q,
                in_k_words: &t_k,
                in_v_words: &t_v,
                dc_mean: &t_dc,
                out_attn: &t_out,
                selected_pages: None,
                page_centroids: None,
                step_words: Some(&t_step),
            },
            &p_dense_sink,
        )?;
        let gpu_out = t_out.read_f32()?;
        let err = max_abs_diff(&gpu_out, &cpu_out);
        assert!(
            err < GQA_PARITY_TOL,
            "[{label}] GQA dense+sink+indirect dim={head_dim} err={err}"
        );

        // Subcase (b): sliding_window + softcap + explicit sink.
        let p_sw_sc = GqaWhtKv4Params {
            softcap: 30.0,
            sliding_window: 16,
            ..p_dense_sink
        };
        gqa_decode_wht_kv4_cpu(
            &GqaWhtKv4CpuInputs {
                in_q: &q,
                in_k_words: &k_words,
                in_v_words: &v_words,
                dc_mean: &dc_mean,
                selected_pages: None,
                page_centroids: None,
                step_words: None,
                wht_block: wht_block as usize,
            },
            &p_sw_sc,
            &mut cpu_out,
        )?;
        gqa_decode_wht_kv4_gpu(
            dev,
            wht_block,
            &GqaWhtKv4Bindings {
                in_q: &t_q,
                in_k_words: &t_k,
                in_v_words: &t_v,
                dc_mean: &t_dc,
                out_attn: &t_out,
                selected_pages: None,
                page_centroids: None,
                step_words: None,
            },
            &p_sw_sc,
        )?;
        let err_sw = max_abs_diff(&t_out.read_f32()?, &cpu_out);
        assert!(
            err_sw < GQA_PARITY_TOL,
            "[{label}] GQA sliding_window+softcap dim={head_dim} err={err_sw}"
        );
    }
    Ok(())
}

fn build_sparse_gqa_centroids(
    k_words: &[u32],
    v_words: &[u32],
    head_dim: usize,
    num_kv_heads: usize,
    anchor: usize,
    page_tokens: usize,
    num_far_pages: usize,
) -> Result<Vec<u32>, Box<dyn Error>> {
    let words_per_head = wht_kv4_words_for_elements(head_dim);
    let rec_words = centroid_record_words(head_dim);
    let mut centroid_buf = vec![0u32; num_far_pages * num_kv_heads * rec_words];
    for p in 0..num_far_pages {
        for kh in 0..num_kv_heads {
            let mut kp = Vec::with_capacity(page_tokens * words_per_head);
            let mut vp = Vec::with_capacity(page_tokens * words_per_head);
            for off in 0..page_tokens {
                let woff = ((anchor + p * page_tokens + off) * num_kv_heads + kh) * words_per_head;
                kp.extend_from_slice(range_ref(k_words, woff, woff + words_per_head)?);
                vp.extend_from_slice(range_ref(v_words, woff, woff + words_per_head)?);
            }
            let c = PageCentroid::from_packed_wht_kv4_page(&kp, &vp, head_dim, page_tokens)?;
            let dst_off = (p * num_kv_heads + kh) * rec_words;
            pack_page_centroid_record(
                &c,
                range_mut(&mut centroid_buf, dst_off, dst_off + rec_words)?,
            )?;
        }
    }
    Ok(centroid_buf)
}

fn check_gqa_parity_on_device(label: &str, dev: &Arc<dyn ComputeDevice>) -> TestResult {
    let mut rng = DetRng::new(0x1970_0002);
    check_gqa_dense_parity_on_device(label, dev, &mut rng)?;

    // 2. SPARSE_PAGED + USE_CENTROIDS + INDIRECT_POS parity and cold-page centroid exactness.
    let (head_dim, wht_block, num_heads, num_kv_heads) =
        (128usize, WHT_GPU_BLOCK_128, 4usize, 2usize);
    let (anchor, recent, page_tokens, num_far_pages) = (8usize, 12usize, 16usize, 6usize);
    let seq_len = anchor + num_far_pages * page_tokens + recent; // 116 tokens
    let words_per_head = wht_kv4_words_for_elements(head_dim);

    let q: Vec<f32> = std::iter::repeat_with(|| rng.next_f32(0.8))
        .take(num_heads * head_dim)
        .collect();
    let dc_mean: Vec<f32> = std::iter::repeat_with(|| rng.next_f32(2.0))
        .take(num_kv_heads * head_dim)
        .collect();
    let mut k_words = vec![0u32; seq_len * num_kv_heads * words_per_head];
    let mut v_words = vec![0u32; seq_len * num_kv_heads * words_per_head];

    // Fill anchor, selected pages, and recent with varied tokens; unselected pages with
    // per-page identical tokens so we also check dense-vs-sparse+centroid agreement!
    let sel_pages_per_kv = [[1u32, 4u32], [0u32, 3u32]];
    let mut cold_key_const = vec![0.0f32; num_far_pages * num_kv_heads * head_dim];
    let mut cold_val_const = vec![0.0f32; num_far_pages * num_kv_heads * head_dim];
    for p in 0..num_far_pages {
        for kh in 0..num_kv_heads {
            let base = (p * num_kv_heads + kh) * head_dim;
            let mu_h = range_ref(&dc_mean, kh * head_dim, (kh + 1) * head_dim)?;
            let k_dst = range_mut(&mut cold_key_const, base, base + head_dim)?;
            let v_dst = range_mut(&mut cold_val_const, base, base + head_dim)?;
            for ((ks, vs), &mu) in k_dst.iter_mut().zip(v_dst.iter_mut()).zip(mu_h.iter()) {
                *ks = mu + rng.next_f32(0.9);
                *vs = rng.next_f32(1.0);
            }
        }
    }

    for t in 0..seq_len {
        let far_page = (t >= anchor && t < anchor + num_far_pages * page_tokens)
            .then_some((t.saturating_sub(anchor)) >> 4);
        for (kh, sel_kh) in sel_pages_per_kv.iter().enumerate() {
            let woff = (t * num_kv_heads + kh) * words_per_head;
            let mu_h = range_ref(&dc_mean, kh * head_dim, (kh + 1) * head_dim)?;
            let k_slot = range_mut(&mut k_words, woff, woff + words_per_head)?;
            let v_slot = range_mut(&mut v_words, woff, woff + words_per_head)?;
            if let Some(p) = far_page
                && !sel_kh.contains(&to_u32(p)?)
            {
                let cbase = (p * num_kv_heads + kh) * head_dim;
                pack_wht_kv4_row(
                    range_ref(&cold_key_const, cbase, cbase + head_dim)?,
                    Some(mu_h),
                    head_dim,
                    k_slot,
                )?;
                pack_wht_kv4_row(
                    range_ref(&cold_val_const, cbase, cbase + head_dim)?,
                    None,
                    head_dim,
                    v_slot,
                )?;
            } else {
                let kv: Vec<f32> = mu_h.iter().map(|&mu| mu + rng.next_f32(1.2)).collect();
                let vv: Vec<f32> = std::iter::repeat_with(|| rng.next_f32(1.2))
                    .take(head_dim)
                    .collect();
                pack_wht_kv4_row(&kv, Some(mu_h), head_dim, k_slot)?;
                pack_wht_kv4_row(&vv, None, head_dim, v_slot)?;
            }
        }
    }

    let centroid_buf = build_sparse_gqa_centroids(
        &k_words,
        &v_words,
        head_dim,
        num_kv_heads,
        anchor,
        page_tokens,
        num_far_pages,
    )?;
    let sel_flat = [
        sel_pages_per_kv[0][0],
        sel_pages_per_kv[0][1],
        sel_pages_per_kv[1][0],
        sel_pages_per_kv[1][1],
    ];
    let step = [to_u32(seq_len - 1)?, to_u32(seq_len)?];

    let t_q = tf32(dev, &[num_heads, head_dim], &q)?;
    let t_k = tu32(dev, &[k_words.len()], &k_words)?;
    let t_v = tu32(dev, &[v_words.len()], &v_words)?;
    let t_dc = tf32(dev, &[dc_mean.len()], &dc_mean)?;
    let t_sel = tu32(dev, &[sel_flat.len()], &sel_flat)?;
    let t_cen = tu32(dev, &[centroid_buf.len()], &centroid_buf)?;
    let t_step = tu32(dev, &[2], &step)?;
    let t_out = tzf32(dev, &[num_heads, head_dim])?;

    let p_sparse = GqaWhtKv4Params {
        seq_len: to_u32(seq_len)?,
        num_heads: to_u32(num_heads)?,
        num_kv_heads: to_u32(num_kv_heads)?,
        head_dim: to_u32(head_dim)?,
        scale: inv_sqrt_dim(head_dim)?,
        softcap: 0.0,
        sliding_window: 0,
        flags: WHT_ATTN_FLAG_USE_DC_MEAN | WHT_ATTN_FLAG_HAS_SINK,
        sink_logit: 0.5,
        cap_tokens: 0,
        anchor_tokens: to_u32(anchor)?,
        recent_window: to_u32(recent)?,
        page_tokens: to_u32(page_tokens)?,
        num_selected_pages: 2,
        selected_pages_stride: 2,
        num_far_pages: 0,
    };
    let cpu_base = GqaWhtKv4CpuInputs {
        in_q: &q,
        in_k_words: &k_words,
        in_v_words: &v_words,
        dc_mean: &dc_mean,
        selected_pages: Some(&sel_flat),
        page_centroids: None,
        step_words: Some(&step),
        wht_block: wht_block as usize,
    };
    let gpu_base = GqaWhtKv4Bindings {
        in_q: &t_q,
        in_k_words: &t_k,
        in_v_words: &t_v,
        dc_mean: &t_dc,
        out_attn: &t_out,
        selected_pages: Some(&t_sel),
        page_centroids: None,
        step_words: Some(&t_step),
    };
    let mut cpu_sparse = vec![0.0f32; num_heads * head_dim];
    gqa_decode_wht_kv4_cpu(&cpu_base, &p_sparse, &mut cpu_sparse)?;
    gqa_decode_wht_kv4_gpu(dev, wht_block, &gpu_base, &p_sparse)?;
    assert!(
        max_abs_diff(&t_out.read_f32()?, &cpu_sparse) < GQA_PARITY_TOL,
        "[{label}] GQA sparse (no centroids) parity failed"
    );

    let p_cen = GqaWhtKv4Params {
        num_far_pages: to_u32(num_far_pages)?,
        ..p_sparse
    };
    let mut cpu_cen = vec![0.0f32; num_heads * head_dim];
    gqa_decode_wht_kv4_cpu(
        &GqaWhtKv4CpuInputs {
            page_centroids: Some(&centroid_buf),
            ..cpu_base
        },
        &p_cen,
        &mut cpu_cen,
    )?;
    gqa_decode_wht_kv4_gpu(
        dev,
        wht_block,
        &GqaWhtKv4Bindings {
            page_centroids: Some(&t_cen),
            ..gpu_base
        },
        &p_cen,
    )?;
    let gpu_cen = t_out.read_f32()?;
    assert!(
        max_abs_diff(&gpu_cen, &cpu_cen) < GQA_PARITY_TOL,
        "[{label}] GQA sparse+centroids parity failed"
    );

    let p_dense_cmp = GqaWhtKv4Params {
        page_tokens: 0,
        num_selected_pages: 0,
        selected_pages_stride: 0,
        num_far_pages: 0,
        ..p_sparse
    };
    let mut cpu_dense = vec![0.0f32; num_heads * head_dim];
    gqa_decode_wht_kv4_cpu(
        &GqaWhtKv4CpuInputs {
            selected_pages: None,
            ..cpu_base
        },
        &p_dense_cmp,
        &mut cpu_dense,
    )?;
    let cen_vs_dense = max_abs_diff(&gpu_cen, &cpu_dense);
    assert!(
        cen_vs_dense < CENTROID_DENSE_TOL,
        "[{label}] GQA GPU sparse+centroids vs dense err={cen_vs_dense} >= {CENTROID_DENSE_TOL}"
    );
    Ok(())
}

fn check_mla_parity_on_device(label: &str, dev: &Arc<dyn ComputeDevice>) -> TestResult {
    let mut rng = DetRng::new(0x1970_0003);
    for &(kv_lora_rank, qk_rope_dim, nope_dim, v_dim) in &[
        (512usize, 64usize, 64usize, 64usize),
        (256, 64, 64, 64),
        (64, 16, 32, 32),
    ] {
        let wht_block = select_gpu_wht_block(kv_lora_rank)?;
        let num_heads = 4usize;
        let seq_len = 52usize;
        let q_head_dim = nope_dim + qk_rope_dim;
        let tok_words = mla_wht_kv4_token_words(kv_lora_rank, qk_rope_dim);

        let q: Vec<f32> = std::iter::repeat_with(|| rng.next_f32(0.5))
            .take(num_heads * q_head_dim)
            .collect();
        let latents: Vec<f32> = (0..seq_len * kv_lora_rank)
            .map(|i| rng.next_f32(if i % 41 == 0 { 5.0 } else { 0.8 }) + 0.9)
            .collect();
        let ropes: Vec<f32> = std::iter::repeat_with(|| rng.next_f32(0.7))
            .take(seq_len * qk_rope_dim)
            .collect();
        let dc_mean = compute_key_dc_mean(&latents, kv_lora_rank)?;

        let mut cache_words = vec![0u32; seq_len * tok_words];
        for ((lat, rope), cache_slot) in latents
            .chunks_exact(kv_lora_rank)
            .zip(ropes.chunks_exact(qk_rope_dim))
            .zip(cache_words.chunks_exact_mut(tok_words))
        {
            pack_mla_wht_kv4_token_cpu(lat, rope, Some(&dc_mean), cache_slot)?;
        }

        let kvb_rows = num_heads * (nope_dim + v_dim);
        let kv_b_f32: Vec<f32> = std::iter::repeat_with(|| rng.next_f32(0.15))
            .take(kvb_rows * kv_lora_rank)
            .collect();
        let (kv_b_wq, kv_b_sb) = quantize_matrix_q4_group64(&kv_b_f32, kvb_rows, kv_lora_rank);

        let t_q = tf32(dev, &[num_heads, q_head_dim], &q)?;
        let t_kv = tu32(dev, &[cache_words.len()], &cache_words)?;
        let t_dc = tf32(dev, &[kv_lora_rank], &dc_mean)?;
        let t_kvb = tf32(dev, &[kvb_rows, kv_lora_rank], &kv_b_f32)?;
        let t_q4_words = tu32(dev, &[kv_b_wq.len()], &kv_b_wq)?;
        let t_sb = tu32(dev, &[kv_b_sb.len()], &kv_b_sb)?;
        let t_out = tzf32(dev, &[num_heads, v_dim])?;

        // (a) F32 kv_b dense + DC mean.
        let p_dense = MlaWhtKv4Params {
            seq_len: to_u32(seq_len)?,
            num_heads: to_u32(num_heads)?,
            qk_nope_dim: to_u32(nope_dim)?,
            v_head_dim: to_u32(v_dim)?,
            scale: inv_sqrt_dim(q_head_dim)?,
            softcap: 0.0,
            sliding_window: 0,
            flags: WHT_ATTN_FLAG_USE_DC_MEAN,
            sink_logit: 0.0,
            cap_tokens: 0,
            anchor_tokens: 0,
            recent_window: 0,
            page_tokens: 0,
            num_selected_pages: 0,
            selected_pages_stride: 0,
            pad0: 0,
        };
        let mut cpu_out = vec![0.0f32; num_heads * v_dim];
        mla_decode_wht_kv4_cpu(
            &MlaWhtKv4CpuInputs {
                in_q: &q,
                kv_latent_words: &cache_words,
                dc_mean: &dc_mean,
                kv_b: MlaKvBWeightsRef::F32(&kv_b_f32),
                selected_pages: None,
                step_words: None,
                kv_lora_rank,
                qk_rope_dim,
                wht_block: wht_block as usize,
            },
            &p_dense,
            &mut cpu_out,
        )?;
        mla_decode_wht_kv4_gpu(
            dev,
            to_u32(kv_lora_rank)?,
            to_u32(qk_rope_dim)?,
            wht_block,
            &MlaWhtKv4Bindings {
                in_q: &t_q,
                kv_latent_words: &t_kv,
                dc_mean: &t_dc,
                kv_b: MlaKvBBindings::F32(&t_kvb),
                out_attn: &t_out,
                selected_pages: None,
                step_words: None,
            },
            &p_dense,
        )?;
        let err_f32 = max_abs_diff(&t_out.read_f32()?, &cpu_out);
        assert!(
            err_f32 < MLA_PARITY_TOL,
            "[{label}] MLA dense F32 ({kv_lora_rank}/{qk_rope_dim}) err={err_f32}"
        );

        // (b) Q4 kv_b + SPARSE_PAGED + INDIRECT_POS + explicit sink.
        let sel = [0u32, 2u32];
        let step = [47u32, 48u32];
        let t_sel = tu32(dev, &[sel.len()], &sel)?;
        let t_step = tu32(dev, &[2], &step)?;
        let p_q4_sparse = MlaWhtKv4Params {
            flags: WHT_ATTN_FLAG_USE_DC_MEAN | WHT_ATTN_FLAG_HAS_SINK,
            sink_logit: 0.4,
            cap_tokens: to_u32(seq_len)?,
            anchor_tokens: 4,
            recent_window: 8,
            page_tokens: 8,
            num_selected_pages: to_u32(sel.len())?,
            selected_pages_stride: to_u32(sel.len())?,
            ..p_dense
        };
        mla_decode_wht_kv4_cpu(
            &MlaWhtKv4CpuInputs {
                in_q: &q,
                kv_latent_words: &cache_words,
                dc_mean: &dc_mean,
                kv_b: MlaKvBWeightsRef::Q4 {
                    wq: &kv_b_wq,
                    packed_sb: &kv_b_sb,
                },
                selected_pages: Some(&sel),
                step_words: Some(&step),
                kv_lora_rank,
                qk_rope_dim,
                wht_block: wht_block as usize,
            },
            &p_q4_sparse,
            &mut cpu_out,
        )?;
        mla_decode_wht_kv4_gpu(
            dev,
            to_u32(kv_lora_rank)?,
            to_u32(qk_rope_dim)?,
            wht_block,
            &MlaWhtKv4Bindings {
                in_q: &t_q,
                kv_latent_words: &t_kv,
                dc_mean: &t_dc,
                kv_b: MlaKvBBindings::Q4 {
                    wq: &t_q4_words,
                    packed_sb: &t_sb,
                },
                out_attn: &t_out,
                selected_pages: Some(&t_sel),
                step_words: Some(&t_step),
            },
            &p_q4_sparse,
        )?;
        let err_q4 = max_abs_diff(&t_out.read_f32()?, &cpu_out);
        assert!(
            err_q4 < MLA_PARITY_TOL,
            "[{label}] MLA Q4+sparse+indirect ({kv_lora_rank}/{qk_rope_dim}) err={err_q4}"
        );
    }
    Ok(())
}

fn check_page_score_and_topk_parity_on_device(
    label: &str,
    dev: &Arc<dyn ComputeDevice>,
) -> TestResult {
    let mut rng = DetRng::new(0x1970_0004);
    for &(head_dim, num_heads, num_groups, prerotated) in &[
        (64usize, 4usize, 2usize, false),
        (128, 8, 2, false),
        (512, 4, 1, true),
    ] {
        let wht_block = select_gpu_wht_block(head_dim)?;
        let anchor = 16usize;
        let recent = 32usize;
        let page_tokens = 64usize;
        let num_far_pages = 24usize;
        let seq_len = anchor + num_far_pages * page_tokens + recent;
        let sk_grp_w = wht_sketch_2bit_words_for_elements(head_dim);
        let sk_tok_w = num_groups * sk_grp_w;

        let mut q: Vec<f32> = std::iter::repeat_with(|| rng.next_f32(1.0))
            .take(num_heads * head_dim)
            .collect();
        if prerotated {
            for q_head in q.chunks_exact_mut(head_dim) {
                wht_rotate_row_inplace(q_head, wht_block as usize)?;
            }
        }
        let mut sk_words = vec![0u32; seq_len * sk_tok_w];
        for sk_slot in sk_words.chunks_exact_mut(sk_grp_w) {
            let row: Vec<f32> = std::iter::repeat_with(|| rng.next_f32(1.5))
                .take(head_dim)
                .collect();
            pack_wht_2bit_sketch_row(&row, None, wht_block as usize, sk_slot)?;
        }

        let step = [to_u32(seq_len - 1)?, to_u32(seq_len)?];
        let score_params = WhtPageScoreParams {
            seq_len: to_u32(seq_len)?,
            num_heads: to_u32(num_heads)?,
            num_kv_groups: to_u32(num_groups)?,
            head_dim: to_u32(head_dim)?,
            anchor_tokens: to_u32(anchor)?,
            recent_window: to_u32(recent)?,
            page_tokens: to_u32(page_tokens)?,
            score_stride: to_u32(num_far_pages)?,
            cap_tokens: 0,
            sketch_words_per_token: to_u32(sk_tok_w)?,
            sketch_words_per_group: to_u32(sk_grp_w)?,
            flags: if prerotated {
                WHT_PAGE_FLAG_Q_PREROTATED
            } else {
                0
            },
        };

        let mut cpu_scores = vec![0.0f32; num_groups * num_far_pages];
        wht_page_score_cpu(
            &q,
            &sk_words,
            Some(&step),
            &score_params,
            wht_block as usize,
            &mut cpu_scores,
        )?;

        let t_q = tf32(dev, &[num_heads, head_dim], &q)?;
        let t_sk = tu32(dev, &[sk_words.len()], &sk_words)?;
        let t_scores = tzf32(dev, &[num_groups, num_far_pages])?;
        let t_step = tu32(dev, &[2], &step)?;

        wht_page_score_gpu(
            dev,
            wht_block,
            &t_q,
            &t_sk,
            &t_scores,
            Some(&t_step),
            &score_params,
        )?;
        let gpu_scores = t_scores.read_f32()?;
        let s_err = max_abs_diff(&gpu_scores, &cpu_scores);
        assert!(
            s_err < SCORE_PARITY_TOL,
            "[{label}] page_score dim={head_dim} err={s_err}"
        );

        // Top-K selection exact index set match vs CPU reference.
        let top_k = 6usize;
        let topk_params = WhtPageTopkParams {
            seq_len: to_u32(seq_len)?,
            num_kv_groups: to_u32(num_groups)?,
            top_k: to_u32(top_k)?,
            score_stride: to_u32(num_far_pages)?,
            out_stride: to_u32(top_k)?,
            anchor_tokens: to_u32(anchor)?,
            recent_window: to_u32(recent)?,
            page_tokens: to_u32(page_tokens)?,
        };
        let mut cpu_topk = vec![0u32; num_groups * top_k];
        wht_page_topk_cpu(&cpu_scores, Some(&step), &topk_params, &mut cpu_topk)?;

        let t_topk = tzu32(dev, &[num_groups * top_k])?;
        wht_page_topk_gpu(dev, &t_scores, &t_topk, Some(&t_step), &topk_params)?;
        let gpu_topk = t_topk.read_u32()?;
        assert_eq!(
            gpu_topk, cpu_topk,
            "[{label}] page_topk index set mismatch for dim={head_dim}"
        );
    }

    // Exact tie-breaking parity on equal scores.
    let tied_scores = [1.0f32, 4.0, 2.0, 4.0, 4.0, 3.0, 0.5, 4.0];
    let tie_params = WhtPageTopkParams {
        seq_len: to_u32(tied_scores.len())?,
        num_kv_groups: 1,
        top_k: 3,
        score_stride: to_u32(tied_scores.len())?,
        out_stride: 3,
        anchor_tokens: 0,
        recent_window: 0,
        page_tokens: 0,
    };
    let mut cpu_tie = [0u32; 3];
    wht_page_topk_cpu(&tied_scores, None, &tie_params, &mut cpu_tie)?;
    let t_tied_scores = tf32(dev, &[tied_scores.len()], &tied_scores)?;
    let t_tied_out = tzu32(dev, &[3])?;
    wht_page_topk_gpu(dev, &t_tied_scores, &t_tied_out, None, &tie_params)?;
    assert_eq!(t_tied_out.read_u32()?, vec![1, 3, 4]);
    assert_eq!(cpu_tie, [1, 3, 4]);
    Ok(())
}

#[test]
fn test_l197_wht_kv_all_backends_parity() -> TestResult {
    let devices = collect_test_devices();
    assert!(!devices.is_empty());
    for (label, dev) in &devices {
        println!("Running L197.A GPU/CPU parity suite on backend: {label}");
        // Verify kernel cache deduplication (second compile returns identical Arc).
        let spec = GqaWhtKv4Spec {
            wht_block: WHT_GPU_BLOCK_128,
            sparse_paged: true,
            use_centroids: true,
            indirect_pos: true,
        };
        let k1 = get_or_compile_gqa_wht_kv4_kernel(dev, spec)?;
        let k2 = get_or_compile_gqa_wht_kv4_kernel(dev, spec)?;
        assert!(
            Arc::ptr_eq(&k1, &k2),
            "[{label}] expected cached kernel Arc reuse"
        );

        check_pack_parity_on_device(label, dev)?;
        check_gqa_parity_on_device(label, dev)?;
        check_mla_parity_on_device(label, dev)?;
        check_page_score_and_topk_parity_on_device(label, dev)?;
    }
    Ok(())
}
