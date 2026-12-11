//! Direct hardware-dispatched tiled `Q3_K × Q8_K` and zero-copy contiguous `IQ4_NL × Q8_1`
//! routed expert kernels and branchless `Q8_K` activation quantizer (`L189.B`, `L195.C`).
//!
//! - [`quantize_row_q8_k_fast`]: branchless IEEE-754 magic-bias `f32 -> i8` quantization bit-exact to
//!   `BlockQ8_K::quantize_superblock` without the 255-step scalar linear search.
//! - `Q3_K`: zero-copy `RawQ3kWire` view fed directly into `flm-cpu-kernels` `qmv_tile_pair_q3_k_q8_k`
//!   (`Avx512Vnni` `_mm512_dpbusd_epi32` / `Avx2Fma` `_mm256_maddubs_epi16` / `NeonDotprod` `sdot`)
//!   with zero TLS `Vec` roundtrip, zero `sc == -32` overflow fixups, and bit-for-bit `prefill == decode` parity.
//! - `IQ4_NL`: zero-copy contiguous 8-row / 4-row / 4×4 raw slice kernels (`vqtbl1q_s8`/`vpshufb` +
//!   `sdot`/VNNI) running straight off `down_bytes` with zero stack pointer-transpose arrays.

use bytemuck::{Pod, Zeroable};
use flm_common::parallel_scoped::scoped_chunks_mut;
use flm_cpu_kernels::{CpuKernelTable, blocks::BlockQ8_1, kernels::tile_gguf::Q3kBlock};

use super::{
    kernels::vec_dot_q3_k_raw_q8_k,
    tiled_q8_q4::{
        TILE_ROWS_4, TILE_ROWS_8, cast_wire_rows, parallel_chunk_rows_aligned, slice_4_rows,
        slice_8_rows,
    },
};
use crate::{
    iq4_nl::BLOCK_IQ4_NL_BYTES,
    k_quants::{BLOCK_Q3_K_BYTES, BlockQ8_K, QK_K},
};

const BYTES_PER_F16: usize = 2;
const Q3_K_HMASK_BYTES: usize = 32;
const Q3_K_QS_BYTES: usize = 64;
const Q3_K_SCALE_BYTES: usize = 12;
const Q3_SUB16_ELEMS: usize = 16;
const Q3_TILE_ROWS_8: usize = 8;
const Q3_MAX_SUPER_STRIP: usize = 32;
const IQ4_GEMM_TOK_TILE: usize = 4;
/// L1D-resident K-strip (`64` blocks = `2,048` elems) for multi-token `IQ4_NL` expert `down`.
const IQ4_GEMM_K_STRIP: usize = 64;
const Q8_K_MAX_MAG_F32: f32 = 127.0;
const Q8_K_MIN_MAG_F32: f32 = -127.0;
const Q8_K_BSUMS_LEN: usize = 16;
/// IEEE-754 magic bias (`1.5 * 2^23`) placing any rounded integer in `[-128, 127]` verbatim in low 8 bits.
const IEEE_F32_INT_MAGIC_BIAS: f32 = 12_582_912.0;
const WIDE_F32_LANES: usize = 8;
const Q8_BLOCK_ELEMS: usize = flm_simd::Q8_BLOCK_ELEMS;

/// Zero-copy 110-byte `Q3_K` wire-format super-block (`align = 1`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct RawQ3kWire {
    hmask: [u8; Q3_K_HMASK_BYTES],
    qs: [u8; Q3_K_QS_BYTES],
    scales: [u8; Q3_K_SCALE_BYTES],
    d: [u8; BYTES_PER_F16],
}

impl Q3kBlock for &RawQ3kWire {
    #[inline]
    fn d_bits(&self) -> u16 {
        u16::from_le_bytes(self.d)
    }

    #[inline]
    fn hmask(&self) -> &[u8; Q3_K_HMASK_BYTES] {
        &self.hmask
    }

    #[inline]
    fn qs(&self) -> &[u8; Q3_K_QS_BYTES] {
        &self.qs
    }

    #[inline]
    fn scales(&self) -> &[u8; Q3_K_SCALE_BYTES] {
        &self.scales
    }
}

const ZERO_Q3K_WIRE: RawQ3kWire = RawQ3kWire {
    hmask: [0xFF; Q3_K_HMASK_BYTES],
    qs: [0; Q3_K_QS_BYTES],
    scales: [0x20; Q3_K_SCALE_BYTES],
    d: [0; BYTES_PER_F16],
};

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn fast_round_clamp_i8_127(val: f32) -> i8 {
    if !val.is_finite() {
        return 0;
    }
    let clamped = val.round().clamp(Q8_K_MIN_MAG_F32, Q8_K_MAX_MAG_F32);
    let bits = (clamped + IEEE_F32_INT_MAGIC_BIAS).to_bits();
    bits.to_le_bytes()[0].cast_signed()
}

/// Branchless, bit-exact `f32 -> BlockQ8_K` activation quantizer (`L189.B`).
///
/// Produces identical `(d, qs, bsums)` to [`crate::k_quants::quantize_row_q8_k`] without the
/// 255-iteration scalar search loop in `round_clamp_i8`.
pub fn quantize_row_q8_k_fast(x: &[f32], out: &mut [BlockQ8_K]) {
    let (chunks, _) = x.as_chunks::<QK_K>();
    for (dst, src) in out.iter_mut().zip(chunks.iter()) {
        let (src8, _) = src.as_chunks::<WIDE_F32_LANES>();
        let mut amax_v = wide::f32x8::ZERO;
        for &c in src8 {
            amax_v = amax_v.max(wide::f32x8::new(c).abs());
        }
        let amax = amax_v.to_array().into_iter().fold(0.0f32, f32::max);
        if amax == 0.0 || !amax.is_finite() {
            *dst = BlockQ8_K::zeroed();
            continue;
        }
        let d = amax / Q8_K_MAX_MAG_F32;
        let inv_d = 1.0 / d;
        let mut qs = [0i8; QK_K];
        let mut bsums = [0i16; Q8_K_BSUMS_LEN];
        let (src_subs, _) = src.as_chunks::<Q3_SUB16_ELEMS>();
        let (qs_subs, _) = qs.as_chunks_mut::<Q3_SUB16_ELEMS>();
        for ((bs_slot, src16), qs16) in bsums
            .iter_mut()
            .zip(src_subs.iter())
            .zip(qs_subs.iter_mut())
        {
            let mut seg_sum = 0i16;
            for (q_slot, &v) in qs16.iter_mut().zip(src16.iter()) {
                let q = fast_round_clamp_i8_127(v * inv_d);
                *q_slot = q;
                seg_sum = seg_sum.saturating_add(i16::from(q));
            }
            *bs_slot = seg_sum;
        }
        *dst = BlockQ8_K { d, qs, bsums };
    }
}

#[inline]
fn fill_4row_tile<'a, T>(
    wires: &'a [T],
    bpr: usize,
    row_base: usize,
    kb: usize,
    dst: &mut [[&'a T; TILE_ROWS_4]],
) -> bool {
    let take = dst.len();
    let (Some(s0), Some(s1), Some(s2), Some(s3)) = (
        wires.get(row_base * bpr + kb..row_base * bpr + kb + take),
        wires.get((row_base + 1) * bpr + kb..(row_base + 1) * bpr + kb + take),
        wires.get((row_base + 2) * bpr + kb..(row_base + 2) * bpr + kb + take),
        wires.get((row_base + 3) * bpr + kb..(row_base + 3) * bpr + kb + take),
    ) else {
        return false;
    };
    for (slot, (((b0, b1), b2), b3)) in dst.iter_mut().zip(s0.iter().zip(s1).zip(s2).zip(s3)) {
        *slot = [b0, b1, b2, b3];
    }
    true
}

#[derive(Clone, Copy)]
struct Iq4StripCtx<'a> {
    h_q8_all: &'a [BlockQ8_1],
    n_quads: usize,
    bpr: usize,
    kb: usize,
    take: usize,
    ell: usize,
    first_strip: bool,
}

#[inline]
fn load_tile4x4_flat(
    out: &[f32],
    ell: usize,
    ti_base: usize,
    row_off: usize,
) -> [[f32; TILE_ROWS_4]; IQ4_GEMM_TOK_TILE] {
    let mut acc = [[0.0f32; TILE_ROWS_4]; IQ4_GEMM_TOK_TILE];
    for (dt, slot) in acc.iter_mut().enumerate() {
        let off = (ti_base + dt) * ell + row_off;
        if let Some(src) = out.get(off..off + TILE_ROWS_4) {
            slot.copy_from_slice(src);
        }
    }
    acc
}

#[inline]
fn store_tile4x4_flat(
    out: &mut [f32],
    ell: usize,
    ti_base: usize,
    row_off: usize,
    acc: &[[f32; TILE_ROWS_4]; IQ4_GEMM_TOK_TILE],
) {
    for (dt, vals) in acc.iter().enumerate() {
        let off = (ti_base + dt) * ell + row_off;
        if let Some(dst) = out.get_mut(off..off + TILE_ROWS_4) {
            dst.copy_from_slice(vals);
        }
    }
}

#[inline]
fn iq4_nl_rows4_quads(
    table: &CpuKernelTable,
    rows4: [&[u8]; TILE_ROWS_4],
    ctx: Iq4StripCtx<'_>,
    row_off: usize,
    out_yl: &mut [f32],
) {
    for q in 0..ctx.n_quads {
        let ti = q * IQ4_GEMM_TOK_TILE;
        let b0 = ti * ctx.bpr + ctx.kb;
        if let (Some(x0), Some(x1), Some(x2), Some(x3)) = (
            ctx.h_q8_all.get(b0..b0 + ctx.take),
            ctx.h_q8_all.get(b0 + ctx.bpr..b0 + ctx.bpr + ctx.take),
            ctx.h_q8_all
                .get(b0 + 2 * ctx.bpr..b0 + 2 * ctx.bpr + ctx.take),
            ctx.h_q8_all
                .get(b0 + 3 * ctx.bpr..b0 + 3 * ctx.bpr + ctx.take),
        ) {
            let mut acc = if ctx.first_strip {
                [[0.0f32; TILE_ROWS_4]; IQ4_GEMM_TOK_TILE]
            } else {
                load_tile4x4_flat(out_yl, ctx.ell, ti, row_off)
            };
            table.qmm_rows4_tok4_iq4_nl_q8_1_acc(rows4, [x0, x1, x2, x3], &mut acc);
            store_tile4x4_flat(out_yl, ctx.ell, ti, row_off, &acc);
        }
    }
}

/// Hardware-dispatched zero-copy contiguous 8-row/4-row `IQ4_NL` expert `down` sweep (`L189.B`).
pub(super) fn iq4_nl_down_rows_q8_1_tiled(
    down_bytes: &[u8],
    row_bytes: usize,
    h_q8_1: &[BlockQ8_1],
    out: &mut [f32],
) {
    let n_rows = out.len();
    if row_bytes == 0 || n_rows == 0 {
        out.fill(0.0);
        return;
    }
    let bpr = row_bytes.div_euclid(BLOCK_IQ4_NL_BYTES);
    let Some(hs) = h_q8_1.get(..bpr) else {
        out.fill(0.0);
        return;
    };
    let table = flm_cpu_kernels::active_table();
    let mut r = 0usize;
    while r + TILE_ROWS_8 <= n_rows {
        if let (Some(rows8), Some(dst8)) = (
            slice_8_rows(down_bytes, r, row_bytes, 0, row_bytes),
            out.get_mut(r..r + TILE_ROWS_8),
        ) {
            dst8.copy_from_slice(&table.qmv_rows8_iq4_nl_q8_1(rows8, hs));
        }
        r += TILE_ROWS_8;
    }
    if r + TILE_ROWS_4 <= n_rows {
        if let (Some(rows4), Some(dst4)) = (
            slice_4_rows(down_bytes, r, row_bytes, 0, row_bytes),
            out.get_mut(r..r + TILE_ROWS_4),
        ) {
            dst4.copy_from_slice(&table.qmv_rows4_iq4_nl_q8_1(rows4, hs));
        }
        r += TILE_ROWS_4;
    }
    while r < n_rows {
        if let (Some(w_row), Some(slot)) = (
            down_bytes.get(r * row_bytes..(r + 1) * row_bytes),
            out.get_mut(r),
        ) {
            *slot = table.dot_row_iq4_nl_q8_1(w_row, hs);
        }
        r += 1;
    }
}

/// Multi-token zero-copy L1D-tiled `IQ4_NL` expert `down` sweep for bucketed prefill (`L189.B`).
pub fn iq4_nl_down_multi_q8_1(
    down_bytes: &[u8],
    row_bytes: usize,
    h_q8_all: &[BlockQ8_1],
    count: usize,
    ell: usize,
    out_yl: &mut [f32],
) {
    if count == 0 || ell == 0 || row_bytes == 0 {
        return;
    }
    let bpr = row_bytes.div_euclid(BLOCK_IQ4_NL_BYTES);
    if count == 1 {
        if let (Some(h0), Some(y0)) = (h_q8_all.get(..bpr), out_yl.get_mut(..ell)) {
            iq4_nl_down_rows_q8_1_tiled(down_bytes, row_bytes, h0, y0);
        }
        return;
    }
    let table = flm_cpu_kernels::active_table();
    let n_quads = count.div_euclid(IQ4_GEMM_TOK_TILE);
    let tail_tok_start = n_quads * IQ4_GEMM_TOK_TILE;
    let mut r = 0usize;
    while r + TILE_ROWS_8 <= ell {
        if n_quads > 0 {
            let mut kb = 0usize;
            let mut first_strip = true;
            while kb < bpr {
                let take = (bpr - kb).min(IQ4_GEMM_K_STRIP);
                let sub_lo = kb * BLOCK_IQ4_NL_BYTES;
                let sub_len = take * BLOCK_IQ4_NL_BYTES;
                let strip_ctx = Iq4StripCtx {
                    h_q8_all,
                    n_quads,
                    bpr,
                    kb,
                    take,
                    ell,
                    first_strip,
                };
                if let Some(lo4) = slice_4_rows(down_bytes, r, row_bytes, sub_lo, sub_len) {
                    iq4_nl_rows4_quads(table, lo4, strip_ctx, r, out_yl);
                }
                if let Some(hi4) =
                    slice_4_rows(down_bytes, r + TILE_ROWS_4, row_bytes, sub_lo, sub_len)
                {
                    iq4_nl_rows4_quads(table, hi4, strip_ctx, r + TILE_ROWS_4, out_yl);
                }
                first_strip = false;
                kb += take;
            }
        }
        if tail_tok_start < count
            && let Some(rows8) = slice_8_rows(down_bytes, r, row_bytes, 0, row_bytes)
        {
            for ti in tail_tok_start..count {
                let y_off = ti * ell + r;
                if let (Some(hs), Some(dst8)) = (
                    h_q8_all.get(ti * bpr..(ti + 1) * bpr),
                    out_yl.get_mut(y_off..y_off + TILE_ROWS_8),
                ) {
                    dst8.copy_from_slice(&table.qmv_rows8_iq4_nl_q8_1(rows8, hs));
                }
            }
        }
        r += TILE_ROWS_8;
    }
    if r + TILE_ROWS_4 <= ell {
        if n_quads > 0 {
            let mut kb = 0usize;
            let mut first_strip = true;
            while kb < bpr {
                let take = (bpr - kb).min(IQ4_GEMM_K_STRIP);
                let sub_lo = kb * BLOCK_IQ4_NL_BYTES;
                let sub_len = take * BLOCK_IQ4_NL_BYTES;
                let strip_ctx = Iq4StripCtx {
                    h_q8_all,
                    n_quads,
                    bpr,
                    kb,
                    take,
                    ell,
                    first_strip,
                };
                if let Some(rows4) = slice_4_rows(down_bytes, r, row_bytes, sub_lo, sub_len) {
                    iq4_nl_rows4_quads(table, rows4, strip_ctx, r, out_yl);
                }
                first_strip = false;
                kb += take;
            }
        }
        if tail_tok_start < count
            && let Some(rows4) = slice_4_rows(down_bytes, r, row_bytes, 0, row_bytes)
        {
            for ti in tail_tok_start..count {
                let y_off = ti * ell + r;
                if let (Some(hs), Some(dst4)) = (
                    h_q8_all.get(ti * bpr..(ti + 1) * bpr),
                    out_yl.get_mut(y_off..y_off + TILE_ROWS_4),
                ) {
                    dst4.copy_from_slice(&table.qmv_rows4_iq4_nl_q8_1(rows4, hs));
                }
            }
        }
        r += TILE_ROWS_4;
    }
    while r < ell {
        if let Some(w_row) = down_bytes.get(r * row_bytes..(r + 1) * row_bytes) {
            for ti in 0..count {
                if let (Some(hs), Some(slot)) = (
                    h_q8_all.get(ti * bpr..(ti + 1) * bpr),
                    out_yl.get_mut(ti * ell + r),
                ) {
                    *slot = table.dot_row_iq4_nl_q8_1(w_row, hs);
                }
            }
        }
        r += 1;
    }
}

#[inline]
fn write_swiglu_4(dst: &mut [f32], gate: &[f32; TILE_ROWS_4], up: &[f32; TILE_ROWS_4]) {
    for ((slot, &g), &u) in dst.iter_mut().zip(gate.iter()).zip(up.iter()) {
        *slot = silu_f32(g) * u;
    }
}

#[inline]
fn q3_k_gate_up_rows4_single(
    table: &CpuKernelTable,
    g_wires: &[RawQ3kWire],
    u_wires: &[RawQ3kWire],
    bpr: usize,
    row_base: usize,
    x_q8_k: &[BlockQ8_K],
) -> ([f32; TILE_ROWS_4], [f32; TILE_ROWS_4]) {
    let mut gate_tile = [[&ZERO_Q3K_WIRE; TILE_ROWS_4]; Q3_MAX_SUPER_STRIP];
    let mut up_tile = [[&ZERO_Q3K_WIRE; TILE_ROWS_4]; Q3_MAX_SUPER_STRIP];
    let mut acc_g = [0.0f32; TILE_ROWS_4];
    let mut acc_u = [0.0f32; TILE_ROWS_4];
    let mut sb0 = 0usize;
    while sb0 < bpr {
        let take = (bpr - sb0).min(Q3_MAX_SUPER_STRIP);
        let (Some(gt), Some(ut), Some(xs)) = (
            gate_tile.get_mut(..take),
            up_tile.get_mut(..take),
            x_q8_k.get(sb0..sb0 + take),
        ) else {
            break;
        };
        if fill_4row_tile(g_wires, bpr, row_base, sb0, gt)
            && fill_4row_tile(u_wires, bpr, row_base, sb0, ut)
        {
            let (pg, pu) = table.qmv_tile_pair_q3_k_q8_k(gt, ut, xs);
            for (dst, &val) in acc_g.iter_mut().zip(pg.iter()) {
                *dst += val;
            }
            for (dst, &val) in acc_u.iter_mut().zip(pu.iter()) {
                *dst += val;
            }
        }
        sb0 += take;
    }
    (acc_g, acc_u)
}

#[inline]
fn q3_k_rows8_single(
    table: &CpuKernelTable,
    wires: &[RawQ3kWire],
    bpr: usize,
    row_base: usize,
    x_q8_k: &[BlockQ8_K],
) -> [f32; Q3_TILE_ROWS_8] {
    let mut tile_a = [[&ZERO_Q3K_WIRE; TILE_ROWS_4]; Q3_MAX_SUPER_STRIP];
    let mut tile_b = [[&ZERO_Q3K_WIRE; TILE_ROWS_4]; Q3_MAX_SUPER_STRIP];
    let mut acc = [0.0f32; Q3_TILE_ROWS_8];
    let mut sb0 = 0usize;
    while sb0 < bpr {
        let take = (bpr - sb0).min(Q3_MAX_SUPER_STRIP);
        let (Some(ta), Some(tb), Some(xs)) = (
            tile_a.get_mut(..take),
            tile_b.get_mut(..take),
            x_q8_k.get(sb0..sb0 + take),
        ) else {
            break;
        };
        if fill_4row_tile(wires, bpr, row_base, sb0, ta)
            && fill_4row_tile(wires, bpr, row_base + TILE_ROWS_4, sb0, tb)
        {
            let (pa, pb) = table.qmv_tile_pair_q3_k_q8_k(ta, tb, xs);
            let (lo, hi) = acc.split_at_mut(TILE_ROWS_4);
            for (dst, &val) in lo.iter_mut().zip(pa.iter()) {
                *dst += val;
            }
            for (dst, &val) in hi.iter_mut().zip(pb.iter()) {
                *dst += val;
            }
        }
        sb0 += take;
    }
    acc
}

/// Direct hardware-dispatched (`Avx512Vnni` / `Avx2Fma` / `NeonDotprod`) `Q3_K` expert `gate` + `up` + `SwiGLU` sweep (`L195.C`).
pub(super) fn q3_k_gate_up_swiglu_rows_q8_k_tiled(
    gate_bytes: &[u8],
    up_bytes: &[u8],
    row_bytes: usize,
    x_q8_k: &[BlockQ8_K],
    out: &mut [f32],
) {
    let n_rows = out.len();
    if row_bytes == 0 || n_rows == 0 {
        out.fill(0.0);
        return;
    }
    let bpr = row_bytes.div_euclid(BLOCK_Q3_K_BYTES);
    let table = flm_cpu_kernels::active_table();
    let g_wires = cast_wire_rows::<RawQ3kWire>(gate_bytes, n_rows * bpr);
    let u_wires = cast_wire_rows::<RawQ3kWire>(up_bytes, n_rows * bpr);
    let mut r = 0usize;
    while r + TILE_ROWS_4 <= n_rows {
        if let Some(dst4) = out.get_mut(r..r + TILE_ROWS_4) {
            let (g4, u4) = q3_k_gate_up_rows4_single(table, g_wires, u_wires, bpr, r, x_q8_k);
            write_swiglu_4(dst4, &g4, &u4);
        }
        r += TILE_ROWS_4;
    }
    while r < n_rows {
        if let (Some(g_row), Some(u_row), Some(slot)) = (
            gate_bytes.get(r * row_bytes..(r + 1) * row_bytes),
            up_bytes.get(r * row_bytes..(r + 1) * row_bytes),
            out.get_mut(r),
        ) {
            let g = vec_dot_q3_k_raw_q8_k(g_row, x_q8_k);
            let u = vec_dot_q3_k_raw_q8_k(u_row, x_q8_k);
            *slot = silu_f32(g) * u;
        }
        r += 1;
    }
}

/// Multi-token L1D-tiled direct `Avx512Vnni` / `NeonDotprod` `Q3_K` `gate` + `up` + `SwiGLU` sweep (`L195.C`).
///
/// Keeps each 4-row `(gate, up)` `Q3_K` tile (`<= 6.2 KB`) hot in L1D cache across all `x_ptrs`
/// tokens with zero TLS `Vec` allocations, bit-identical to single-token decode.
pub fn q3_k_gate_up_swiglu_multi_q8_k(
    gate_bytes: &[u8],
    up_bytes: &[u8],
    row_bytes: usize,
    x_ptrs: &[&[BlockQ8_K]],
    ff: usize,
    out_mid: &mut [f32],
) {
    let count = x_ptrs.len();
    if count == 0 || ff == 0 || row_bytes == 0 {
        return;
    }
    if count == 1 {
        if let (Some(&x0), Some(m0)) = (x_ptrs.first(), out_mid.get_mut(..ff)) {
            q3_k_gate_up_swiglu_rows_q8_k_tiled(gate_bytes, up_bytes, row_bytes, x0, m0);
        }
        return;
    }
    let bpr = row_bytes.div_euclid(BLOCK_Q3_K_BYTES);
    let table = flm_cpu_kernels::active_table();
    let g_wires = cast_wire_rows::<RawQ3kWire>(gate_bytes, ff * bpr);
    let u_wires = cast_wire_rows::<RawQ3kWire>(up_bytes, ff * bpr);
    let mut gate_tile = [[&ZERO_Q3K_WIRE; TILE_ROWS_4]; Q3_MAX_SUPER_STRIP];
    let mut up_tile = [[&ZERO_Q3K_WIRE; TILE_ROWS_4]; Q3_MAX_SUPER_STRIP];

    let mut r = 0usize;
    while r + TILE_ROWS_4 <= ff {
        if bpr <= Q3_MAX_SUPER_STRIP
            && let (Some(gt), Some(ut)) = (gate_tile.get_mut(..bpr), up_tile.get_mut(..bpr))
            && fill_4row_tile(g_wires, bpr, r, 0, gt)
            && fill_4row_tile(u_wires, bpr, r, 0, ut)
        {
            for (ti, &x_t) in x_ptrs.iter().enumerate() {
                if let (Some(xs), Some(dst4)) = (
                    x_t.get(..bpr),
                    out_mid.get_mut(ti * ff + r..ti * ff + r + TILE_ROWS_4),
                ) {
                    let (g4, u4) = table.qmv_tile_pair_q3_k_q8_k(gt, ut, xs);
                    write_swiglu_4(dst4, &g4, &u4);
                }
            }
        } else {
            for (ti, &x_t) in x_ptrs.iter().enumerate() {
                if let Some(dst4) = out_mid.get_mut(ti * ff + r..ti * ff + r + TILE_ROWS_4) {
                    let (g4, u4) = q3_k_gate_up_rows4_single(table, g_wires, u_wires, bpr, r, x_t);
                    write_swiglu_4(dst4, &g4, &u4);
                }
            }
        }
        r += TILE_ROWS_4;
    }
    while r < ff {
        if let (Some(g_row), Some(u_row)) = (
            gate_bytes.get(r * row_bytes..(r + 1) * row_bytes),
            up_bytes.get(r * row_bytes..(r + 1) * row_bytes),
        ) {
            for (ti, &x_t) in x_ptrs.iter().enumerate() {
                if let Some(slot) = out_mid.get_mut(ti * ff + r) {
                    let g = vec_dot_q3_k_raw_q8_k(g_row, x_t);
                    let u = vec_dot_q3_k_raw_q8_k(u_row, x_t);
                    *slot = silu_f32(g) * u;
                }
            }
        }
        r += 1;
    }
}

/// Parallel `IQ4_NL × Q8_1 -> F32` tiled GEMV (`L189.B`).
pub(super) fn gemv_iq4_nl_q8_1_tiled(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    x_q8_1: &[BlockQ8_1],
    y: &mut [f32],
) {
    let bpr = in_cols.div_euclid(Q8_BLOCK_ELEMS);
    let row_bytes = bpr * BLOCK_IQ4_NL_BYTES;
    let Some(target) = y.get_mut(..out_rows.min(y.len())) else {
        return;
    };
    let chunk = parallel_chunk_rows_aligned(target.len(), row_bytes, TILE_ROWS_8);
    if chunk >= target.len() {
        iq4_nl_down_rows_q8_1_tiled(weights, row_bytes, x_q8_1, target);
        return;
    }
    scoped_chunks_mut(target, chunk, |ci, y_chunk| {
        let start = ci * chunk * row_bytes;
        let len = y_chunk.len() * row_bytes;
        if let Some(w_sub) = weights.get(start..start + len) {
            iq4_nl_down_rows_q8_1_tiled(w_sub, row_bytes, x_q8_1, y_chunk);
        }
    });
}

/// Parallel direct `Q3_K × Q8_K -> F32` VNNI/`DotProd` GEMV (`L195.C`).
pub(super) fn gemv_q3_k_q8_k_tiled(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    x_q8_k: &[BlockQ8_K],
    y: &mut [f32],
) {
    let bpr = in_cols.div_euclid(QK_K);
    let row_bytes = bpr * BLOCK_Q3_K_BYTES;
    let Some(target) = y.get_mut(..out_rows.min(y.len())) else {
        return;
    };
    if row_bytes == 0 || target.is_empty() {
        target.fill(0.0);
        return;
    }
    let eval_chunk = |w_sub: &[u8], dst: &mut [f32]| {
        let table = flm_cpu_kernels::active_table();
        let n = dst.len();
        let wires = cast_wire_rows::<RawQ3kWire>(w_sub, n * bpr);
        let mut r = 0usize;
        while r + Q3_TILE_ROWS_8 <= n {
            if let Some(d8) = dst.get_mut(r..r + Q3_TILE_ROWS_8) {
                d8.copy_from_slice(&q3_k_rows8_single(table, wires, bpr, r, x_q8_k));
            }
            r += Q3_TILE_ROWS_8;
        }
        while r < n {
            if let (Some(w_row), Some(slot)) = (
                w_sub.get(r * row_bytes..(r + 1) * row_bytes),
                dst.get_mut(r),
            ) {
                *slot = vec_dot_q3_k_raw_q8_k(w_row, x_q8_k);
            }
            r += 1;
        }
    };
    let chunk = parallel_chunk_rows_aligned(target.len(), row_bytes, Q3_TILE_ROWS_8);
    if chunk >= target.len() {
        eval_chunk(weights, target);
        return;
    }
    scoped_chunks_mut(target, chunk, |ci, y_chunk| {
        let start = ci * chunk * row_bytes;
        let len = y_chunk.len() * row_bytes;
        if let Some(w_sub) = weights.get(start..start + len) {
            eval_chunk(w_sub, y_chunk);
        }
    });
}
