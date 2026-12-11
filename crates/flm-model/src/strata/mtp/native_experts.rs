//! Zero-allocation 2-bit routed-expert dequantization and parallel `sdot` / `AVX-VNNI` dispatch
//! for native `mtp/experts.bin` archives.

#[cfg(not(target_arch = "wasm32"))]
use flm_common::{Result, parallel_scoped::scoped_chunks_mut};
#[cfg(not(target_arch = "wasm32"))]
use flm_quant::q8_act::{BlockQ8_1, quantize_row_q8_1};
use flm_simd::Q8_BLOCK_ELEMS;
use wide::i32x4;

#[cfg(not(target_arch = "wasm32"))]
use super::super::{
    num::{sub, sub_mut},
    ops_hc_ple::silu_f32,
};
#[cfg(not(target_arch = "wasm32"))]
use super::native_dir::{MtpNative2BitExperts, NativeMtpCrumbLaw, STRATA_MTP_EXPERTS_BIN};

pub(super) const MTP_EXPERT_GROUP_ELEMS: usize = 64;
pub(super) const CRUMBS_PER_BYTE: usize = 4;
const BYTES_PER_GROUP: usize = MTP_EXPERT_GROUP_ELEMS.div_euclid(CRUMBS_PER_BYTE);
const BYTES_PER_HALF_GROUP: usize = Q8_BLOCK_ELEMS.div_euclid(CRUMBS_PER_BYTE);
pub(super) const BYTES_PER_F16: usize = 2;
pub(super) const EXPERT_MATRICES_COUNT: usize = 3;
const HALF_SCALE_FACTOR: f32 = 0.5;

#[inline]
const fn map_crumb(table: [i8; 4], crumb: usize) -> i8 {
    let [v0, v1, v2, v3] = table;
    match crumb & 3 {
        0 => v0,
        1 => v1,
        2 => v2,
        _ => v3,
    }
}

#[inline]
const fn unpack_crumb_byte(byte: u8, table: [i8; 4], msb_first: bool) -> [i8; 4] {
    let b = byte as usize;
    let c0 = map_crumb(table, b);
    let c1 = map_crumb(table, b >> 2);
    let c2 = map_crumb(table, b >> 4);
    let c3 = map_crumb(table, b >> 6);
    if msb_first {
        [c3, c2, c1, c0]
    } else {
        [c0, c1, c2, c3]
    }
}

fn build_crumb_lut(table: [i8; 4], msb_first: bool) -> [[i8; 4]; 256] {
    let mut lut = [[0i8; 4]; 256];
    for (b, dst) in (0u8..=u8::MAX).zip(lut.iter_mut()) {
        *dst = unpack_crumb_byte(b, table, msb_first);
    }
    lut
}

fn crumb_lut_offset_m1_lsb() -> &'static [[i8; 4]; 256] {
    static LUT: std::sync::OnceLock<[[i8; 4]; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| build_crumb_lut([-1, 0, 1, 2], false))
}

fn crumb_lut_offset_m1_msb() -> &'static [[i8; 4]; 256] {
    static LUT: std::sync::OnceLock<[[i8; 4]; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| build_crumb_lut([-1, 0, 1, 2], true))
}

fn crumb_lut_sym_2x_lsb() -> &'static [[i8; 4]; 256] {
    static LUT: std::sync::OnceLock<[[i8; 4]; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| build_crumb_lut([-3, -1, 1, 3], false))
}

#[inline]
fn unpack_8_bytes_lut(src: &[u8], lut: &[[i8; 4]; 256], dst: &mut [i8; Q8_BLOCK_ELEMS]) {
    let (dst_quads, _) = dst.as_chunks_mut::<CRUMBS_PER_BYTE>();
    for (&byte, quad) in src.iter().zip(dst_quads.iter_mut()) {
        if let Some(&entry) = lut.get(usize::from(byte)) {
            *quad = entry;
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn dot_2bit_row_q8_1(
    q_row: &[u8],
    s_row: &[u8],
    x_q8_1: &[BlockQ8_1],
    lut: &[[i8; 4]; 256],
    scale_mult: f32,
    dot_i8_fn: fn(&[i8], &[i8]) -> i32,
) -> f32 {
    let mut acc = 0.0_f32;
    let mut w_lo = [0i8; Q8_BLOCK_ELEMS];
    let mut w_hi = [0i8; Q8_BLOCK_ELEMS];
    let (q_groups, _) = q_row.as_chunks::<BYTES_PER_GROUP>();
    let (s_pairs, _) = s_row.as_chunks::<BYTES_PER_F16>();
    for (g, (q_grp, s_pair)) in q_groups.iter().zip(s_pairs.iter()).enumerate() {
        let scale_w = half::f16::from_le_bytes(*s_pair).to_f32() * scale_mult;
        let (q_lo, q_hi) = q_grp.split_at(BYTES_PER_HALF_GROUP);
        unpack_8_bytes_lut(q_lo, lut, &mut w_lo);
        unpack_8_bytes_lut(q_hi, lut, &mut w_hi);
        if let (Some(b0), Some(b1)) = (x_q8_1.get(2 * g), x_q8_1.get(2 * g + 1)) {
            let d0 = dot_i8_fn(&w_lo, &b0.qs);
            let d1 = dot_i8_fn(&w_hi, &b1.qs);
            let [f0, f1, _, _] = i32x4::new([d0, d1, 0, 0]).round_float().to_array();
            acc = scale_w.mul_add(f0.mul_add(b0.d, f1 * b1.d), acc);
        }
    }
    acc
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn dot_2bit_row_bitplane16_q8_1(
    q_row: &[u8],
    s_row: &[u8],
    x_q8_1: &[BlockQ8_1],
    dot_i8_fn: fn(&[i8], &[i8]) -> i32,
) -> f32 {
    const TABLE: [i8; 4] = [-1, 0, 1, 2];
    const PLANE_STRIDE: usize = BYTES_PER_GROUP;
    let mut acc = 0.0_f32;
    let mut w_all = [0i8; MTP_EXPERT_GROUP_ELEMS];
    let (q_groups, _) = q_row.as_chunks::<BYTES_PER_GROUP>();
    let (s_pairs, _) = s_row.as_chunks::<BYTES_PER_F16>();
    for (g, (q_grp, s_pair)) in q_groups.iter().zip(s_pairs.iter()).enumerate() {
        let scale_w = half::f16::from_le_bytes(*s_pair).to_f32();
        let (w_lo_mut, w_hi_mut) = w_all.split_at_mut(Q8_BLOCK_ELEMS);
        let (p0, p1) = w_lo_mut.split_at_mut(PLANE_STRIDE);
        let (p2, p3) = w_hi_mut.split_at_mut(PLANE_STRIDE);
        for ((((&b, d0), d1), d2), d3) in q_grp
            .iter()
            .zip(p0.iter_mut())
            .zip(p1.iter_mut())
            .zip(p2.iter_mut())
            .zip(p3.iter_mut())
        {
            let bu = usize::from(b);
            *d0 = map_crumb(TABLE, bu);
            *d1 = map_crumb(TABLE, bu >> 2);
            *d2 = map_crumb(TABLE, bu >> 4);
            *d3 = map_crumb(TABLE, bu >> 6);
        }
        let (w_lo, w_hi) = w_all.split_at(Q8_BLOCK_ELEMS);
        if let (Some(b0), Some(b1)) = (x_q8_1.get(2 * g), x_q8_1.get(2 * g + 1)) {
            let d0 = dot_i8_fn(w_lo, &b0.qs);
            let d1 = dot_i8_fn(w_hi, &b1.qs);
            let [f0, f1, _, _] = i32x4::new([d0, d1, 0, 0]).round_float().to_array();
            acc = scale_w.mul_add(f0.mul_add(b0.d, f1 * b1.d), acc);
        }
    }
    acc
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn eval_2bit_row(
    q_row: &[u8],
    s_row: &[u8],
    x_q8_1: &[BlockQ8_1],
    law: NativeMtpCrumbLaw,
    dot_i8_fn: fn(&[i8], &[i8]) -> i32,
) -> f32 {
    match law {
        NativeMtpCrumbLaw::Bitplane16Lsb => {
            dot_2bit_row_bitplane16_q8_1(q_row, s_row, x_q8_1, dot_i8_fn)
        }
        NativeMtpCrumbLaw::OffsetMinus1Lsb => dot_2bit_row_q8_1(
            q_row,
            s_row,
            x_q8_1,
            crumb_lut_offset_m1_lsb(),
            1.0_f32,
            dot_i8_fn,
        ),
        NativeMtpCrumbLaw::OffsetMinus1Msb => dot_2bit_row_q8_1(
            q_row,
            s_row,
            x_q8_1,
            crumb_lut_offset_m1_msb(),
            1.0_f32,
            dot_i8_fn,
        ),
        NativeMtpCrumbLaw::SymmetricHalfLsb => dot_2bit_row_q8_1(
            q_row,
            s_row,
            x_q8_1,
            crumb_lut_sym_2x_lsb(),
            HALF_SCALE_FACTOR,
            dot_i8_fn,
        ),
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Default)]
struct NativeExpertSlotScratch {
    out: Vec<f32>,
    mid: Vec<f32>,
    mid_q8: Vec<BlockQ8_1>,
}

/// Preallocated per-session scratch slots for zero-allocation native 2-bit routed-expert dispatch.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Default)]
pub(super) struct Native2BitExpertScratch {
    slots: Vec<NativeExpertSlotScratch>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Native2BitExpertScratch {
    pub(super) fn new(top_k: usize, hidden_dim: usize, expert_ff: usize) -> Self {
        let ff_bpr = expert_ff.div_euclid(Q8_BLOCK_ELEMS);
        let mut slots = Vec::with_capacity(top_k);
        for _ in 0..top_k {
            slots.push(NativeExpertSlotScratch {
                out: vec![0.0_f32; hidden_dim],
                mid: vec![0.0_f32; expert_ff],
                mid_q8: vec![BlockQ8_1::zeroed(); ff_bpr],
            });
        }
        Self { slots }
    }

    fn ensure_capacity(&mut self, k: usize, hidden_dim: usize, expert_ff: usize) {
        let ff_bpr = expert_ff.div_euclid(Q8_BLOCK_ELEMS);
        if self.slots.len() < k {
            self.slots.resize_with(k, NativeExpertSlotScratch::default);
        }
        for slot in self.slots.iter_mut().take(k) {
            if slot.out.len() < hidden_dim {
                slot.out.resize(hidden_dim, 0.0);
            } else if let Some(prefix) = slot.out.get_mut(..hidden_dim) {
                prefix.fill(0.0);
            }
            if slot.mid.len() < expert_ff {
                slot.mid.resize(expert_ff, 0.0);
            }
            if slot.mid_q8.len() < ff_bpr {
                slot.mid_q8.resize(ff_bpr, BlockQ8_1::zeroed());
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn eval_single_2bit_expert(
    exps: &MtpNative2BitExperts,
    eb: &[u8],
    x_q8_1: &[BlockQ8_1],
    dot_i8_fn: fn(&[i8], &[i8]) -> i32,
    slot: &mut NativeExpertSlotScratch,
) {
    let h = exps.hidden_dim;
    let ff = exps.expert_ff;
    let cm = exps.crumbs_per_matrix;
    let sm = exps.scales_per_matrix;
    let s_base = EXPERT_MATRICES_COUNT * cm;
    let g_q = sub(eb, 0, cm);
    let u_q = sub(eb, cm, cm);
    let d_q = sub(eb, 2 * cm, cm);
    let g_s = sub(eb, s_base, sm);
    let u_s = sub(eb, s_base + sm, sm);
    let d_s = sub(eb, s_base + 2 * sm, sm);

    let gu_crumb_row_bytes = h.div_euclid(CRUMBS_PER_BYTE);
    let gu_scale_row_bytes = h.div_euclid(MTP_EXPERT_GROUP_ELEMS) * BYTES_PER_F16;
    let down_crumb_row_bytes = ff.div_euclid(CRUMBS_PER_BYTE);
    let down_scale_row_bytes = ff.div_euclid(MTP_EXPERT_GROUP_ELEMS) * BYTES_PER_F16;
    let ff_bpr = ff.div_euclid(Q8_BLOCK_ELEMS);

    let mid = sub_mut(&mut slot.mid, 0, ff);
    for (r, mid_slot) in mid.iter_mut().enumerate() {
        let g_val = eval_2bit_row(
            sub(g_q, r * gu_crumb_row_bytes, gu_crumb_row_bytes),
            sub(g_s, r * gu_scale_row_bytes, gu_scale_row_bytes),
            x_q8_1,
            exps.crumb_law,
            dot_i8_fn,
        );
        let u_val = eval_2bit_row(
            sub(u_q, r * gu_crumb_row_bytes, gu_crumb_row_bytes),
            sub(u_s, r * gu_scale_row_bytes, gu_scale_row_bytes),
            x_q8_1,
            exps.crumb_law,
            dot_i8_fn,
        );
        *mid_slot = silu_f32(g_val) * u_val;
    }
    let mid_q8 = sub_mut(&mut slot.mid_q8, 0, ff_bpr);
    quantize_row_q8_1(mid, mid_q8);
    let out_h = sub_mut(&mut slot.out, 0, h);
    for (r, dst) in out_h.iter_mut().enumerate() {
        *dst = eval_2bit_row(
            sub(d_q, r * down_crumb_row_bytes, down_crumb_row_bytes),
            sub(d_s, r * down_scale_row_bytes, down_scale_row_bytes),
            mid_q8,
            exps.crumb_law,
            dot_i8_fn,
        );
    }
}

/// Evaluate all `top_k` active 2-bit routed experts in a single parallel barrier using
/// preallocated `scratch` buffers and accumulate weighted outputs into `block_out`.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn eval_native_2bit_routed_experts(
    exps: &MtpNative2BitExperts,
    x_q8_1: &[BlockQ8_1],
    top_ids: &[usize],
    top_weights: &[f32],
    scratch: &mut Native2BitExpertScratch,
    block_out: &mut [f32],
) -> Result<()> {
    let all_bytes = super::super::storage::require_mapped_bytes(
        exps.experts_mmap.as_ref(),
        STRATA_MTP_EXPERTS_BIN,
    )?;
    let h = exps.hidden_dim;
    let k = exps.n_expert_used.min(top_ids.len()).min(top_weights.len());
    if k == 0 {
        return Ok(());
    }
    scratch.ensure_capacity(k, h, exps.expert_ff);
    let dot_i8_fn = flm_quant::q8_act::flm_cpu_kernels::active_table().vec_dot_i8;
    let slots_len = scratch.slots.len();
    let active_slots = scratch.slots.get_mut(..k).ok_or_else(|| {
        flm_common::Error::InvalidShape(format!(
            "native MTP scratch slots {slots_len} < active top_k {k}"
        ))
    })?;
    scoped_chunks_mut(active_slots, 1, |ki, slot_slice| {
        let (Some(slot), Some(&eid)) = (slot_slice.first_mut(), top_ids.get(ki)) else {
            return;
        };
        let weight = match top_weights.get(ki) {
            Some(&w) => w,
            None => 0.0,
        };
        if eid >= exps.n_expert || weight == 0.0 {
            return;
        }
        let base = eid * exps.expert_stride_bytes;
        if let Some(eb) = all_bytes.get(base..base + exps.expert_stride_bytes) {
            eval_single_2bit_expert(exps, eb, x_q8_1, dot_i8_fn, slot);
        }
    });

    for (ki, slot) in scratch.slots.iter().enumerate().take(k) {
        let weight = match top_weights.get(ki) {
            Some(&w) => w,
            None => 0.0,
        };
        if weight == 0.0 {
            continue;
        }
        for (dst, &ev) in block_out.iter_mut().zip(slot.out.iter().take(h)) {
            *dst = ev.mul_add(weight, *dst);
        }
    }
    Ok(())
}
