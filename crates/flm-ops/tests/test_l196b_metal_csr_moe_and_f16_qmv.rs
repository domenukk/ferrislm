// verification-level: V2
//! `L196.B` verification of Apple Metal `simdgroup_matrix` CSR MoE template/ABI/prebaked coverage,
//! exact `16x32x32` FP32 tile-loop + Apple A18 (`g17`) NAX clamp parity, and dual-GPU (`Vulkan` +
//! `Wgpu`) packed `f32`/`f16` `qmv_packed` + `rmsnorm_qmv_packed` numerical & overflow parity.

use core::mem::{align_of, offset_of, size_of};
use std::sync::Arc;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{Error, Result};
use flm_ops::{
    kernels::moe_csr::{
        GatherQmmCsrParams, GatherQmmCsrSwigluParams, MOE_CSR_TILE_K, MOE_CSR_TILE_M,
        MOE_CSR_TILE_N, MoeCsrActiveTile, compute_csr_buckets_and_tiles_cpu,
    },
    metal_simdgroup::{
        METAL_CSR_QMM_PARAMS_BYTES, METAL_CSR_SWIGLU_PARAMS_BYTES, METAL_NAX_HALF_MAX_FINITE,
        MetalCsrMoeMode, MetalCsrMoePlan, MetalSimdgroupInputScalar, build_metal_csr_moe_spec,
        can_use_metal_csr_moe, expand_metal_csr_moe_msl, lookup_prebaked_metallib_for_msl,
        validate_metal_csr_moe_msl,
    },
};
use gpu_compute::{
    BufferDesc, BufferRef, ComputeDevice, DeviceBuffer, DeviceError, Dispatch, KernelId,
    KernelSource, KernelSpec,
};
use half::{bf16, f16};

const APPLE_HALF_THREADGROUP_BUDGET_BYTES: usize = 16_512;
const NIBBLES_PER_WORD: usize = 8;
const QMV_GROUP_SIZE: usize = 64;
const NIBBLE_MASK: u32 = 0xF;
const CSR_SLOT_UNMAPPED: u32 = 0xFFFF_FFFF;
const CSR_LUT_MISS_BIT: u32 = 0x8000_0000;
const CSR_LUT_SLOT_MASK: u32 = 0x7FFF_FFFF;
const PREBAKED_CSR_MATRIX_COUNT: usize = 11;
const FULL_CSR_MATRIX_COUNT: usize = 72;
const QMV_WORKGROUP_SIZE: u32 = 128;

const TEST_SEED_CSR: u64 = 0x0196_BC52_CAFE_0001;
const TEST_SEED_QMV: u64 = 0x0196_BF16_D075_0002;
const EXTREME_ACT_VALUE: f32 = 95_000.0;
const RMS_EPS: f32 = 1e-5;

fn at<T: Copy + bytemuck::Zeroable>(slice: &[T], index: usize) -> T {
    let Some(val) = slice.get(index).copied() else {
        assert!(index < slice.len(), "oob {index} >= {}", slice.len());
        return T::zeroed();
    };
    val
}

fn set_at<T>(slice: &mut [T], index: usize, value: T) {
    let len = slice.len();
    let Some(dst) = slice.get_mut(index) else {
        assert!(index < len, "mut oob {index} >= {len}");
        return;
    };
    *dst = value;
}

fn set_2d<const R: usize, const C: usize>(g: &mut [[f32; C]; R], row: usize, col: usize, val: f32) {
    if let Some(dst) = g.get_mut(row).and_then(|r| r.get_mut(col)) {
        *dst = val;
    } else {
        assert!(row < R && col < C, "2d oob ({row}, {col})");
    }
}
fn add_2d<const R: usize, const C: usize>(g: &mut [[f32; C]; R], row: usize, col: usize, d: f32) {
    let cur = get_2d(g, row, col);
    set_2d(g, row, col, cur + d);
}

fn get_2d<const R: usize, const C: usize>(g: &[[f32; C]; R], row: usize, col: usize) -> f32 {
    let Some(val) = g.get(row).and_then(|r| r.get(col)).copied() else {
        assert!(row < R && col < C, "2d oob ({row}, {col})");
        return 0.0;
    };
    val
}

fn subslice<T>(slice: &[T], len: usize) -> &[T] {
    let Some(prefix) = slice.get(..len) else {
        assert!(len <= slice.len(), "prefix oob {len} > {}", slice.len());
        return &[];
    };
    prefix
}

const fn csr_plan(
    mode: MetalCsrMoeMode,
    scalar: MetalSimdgroupInputScalar,
    group_size: u32,
    with_slot_pool: bool,
    packed_sb: bool,
) -> MetalCsrMoePlan {
    MetalCsrMoePlan {
        mode,
        scalar,
        group_size,
        with_slot_pool,
        packed_sb,
        nax_clamp_guard: true,
    }
}

fn to_u32(val: usize) -> u32 {
    u32::try_from(val).unwrap_or_else(|err| {
        assert_eq!(val, 0, "{err}");
        0
    })
}
fn to_u64(val: usize) -> u64 {
    u64::try_from(val).unwrap_or_else(|err| {
        assert_eq!(val, 0, "{err}");
        0
    })
}
fn to_usize(val: u32) -> usize {
    usize::try_from(val).unwrap_or_else(|err| {
        assert_eq!(val, 0, "{err}");
        0
    })
}

fn nibble_f32(packed: u32, nib_idx: usize) -> f32 {
    let [low, ..] = ((packed >> (nib_idx * 4)) & NIBBLE_MASK).to_le_bytes();
    f32::from(low)
}

fn next_u32_word(rng: &mut RomuDuoJrRand) -> u32 {
    let [b0, b1, b2, b3, ..] = rng.next().to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

fn next_signed_unit(rng: &mut RomuDuoJrRand) -> f32 {
    let [b0, b1, ..] = rng.next().to_le_bytes();
    (f32::from(u16::from_le_bytes([b0, b1])) / f32::from(u16::MAX)) * 2.0 - 1.0
}

fn pack_bf16_bits(v: f32) -> u32 {
    u32::from(bf16::from_f32(v).to_bits())
}
fn pack_bf16x2(scale: f32, bias: f32) -> u32 {
    pack_bf16_bits(scale) | (pack_bf16_bits(bias) << 16)
}
const fn unpack_bf16x2(word: u32) -> (f32, f32) {
    (
        f32::from_bits(word << 16),
        f32::from_bits(word & 0xFFFF_0000),
    )
}
fn nax_guarded_cast(val: f32, scalar: MetalSimdgroupInputScalar, guard: bool) -> f32 {
    let f = if guard && val.is_nan() { 0.0 } else { val };
    match scalar {
        MetalSimdgroupInputScalar::F32 => f,
        MetalSimdgroupInputScalar::F16 if guard => f32::from(f16::from_f32(
            f.clamp(-METAL_NAX_HALF_MAX_FINITE, METAL_NAX_HALF_MAX_FINITE),
        )),
        MetalSimdgroupInputScalar::F16 => f32::from(f16::from_f32(f)),
        MetalSimdgroupInputScalar::Bf16 => f32::from(bf16::from_f32(f)),
    }
}

fn silu_f32(val: f32) -> f32 {
    val / (1.0 + (-val).exp())
}

fn rel_l2_err(reference: &[f64], actual: &[f32]) -> f64 {
    assert_eq!(reference.len(), actual.len());
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (&ref_val, &act_val) in reference.iter().zip(actual.iter()) {
        let delta = ref_val - f64::from(act_val);
        diff_sq += delta * delta;
        ref_sq += ref_val * ref_val;
    }
    if ref_sq == 0.0 {
        diff_sq.sqrt()
    } else {
        (diff_sq / ref_sq).sqrt()
    }
}

fn gather_csr_tile_a(
    in_x: &[f32],
    slots: &[usize; 16],
    (m_count, in_feat, top_k, k_base): (usize, usize, usize, usize),
    input_is_token: bool,
    plan: MetalCsrMoePlan,
) -> [[f32; 32]; 16] {
    let mut tile_a = [[0.0_f32; 32]; 16];
    for (row_a, &slot) in tile_a.iter_mut().zip(slots.iter()).take(m_count) {
        let in_row = if input_is_token {
            slot.div_euclid(top_k)
        } else {
            slot
        };
        for (lk, cell_a) in row_a.iter_mut().enumerate() {
            let gk = k_base + lk;
            let av = if gk < in_feat {
                at(in_x, in_row * in_feat + gk)
            } else {
                0.0
            };
            *cell_a = nax_guarded_cast(av, plan.scalar, plan.nax_clamp_guard);
        }
    }
    tile_a
}

fn dequant_csr_row_words(
    w_q: &[u32],
    (row_w_base, k_base, words_per_row, ln): (usize, usize, usize, usize),
    (scale, bias): (f32, f32),
    plan: MetalCsrMoePlan,
    tile_w: &mut [[f32; 32]; 32],
) {
    let word0 = k_base.div_euclid(NIBBLES_PER_WORD);
    for kw in 0..4 {
        if word0 + kw >= words_per_row {
            continue;
        }
        let pw = at(w_q, row_w_base + word0 + kw);
        for nib in 0..NIBBLES_PER_WORD {
            let raw = nibble_f32(pw, nib).mul_add(scale, bias);
            set_2d(
                tile_w,
                kw * NIBBLES_PER_WORD + nib,
                ln,
                nax_guarded_cast(raw, plan.scalar, plan.nax_clamp_guard),
            );
        }
    }
}

/// Scalar CPU emulator executing the exact `16x32x32` tiled `simdgroup_matrix` loop of
/// `gather_qmm_csr_swiglu_4bit_simdgroup_kernel` (FP32 accumulation + A18 `g17` NAX clamping).
fn emulate_metal_csr_swiglu_flat(
    in_x: &[f32],
    active_tiles: &[MoeCsrActiveTile],
    token_slot_indices: &[u32],
    (gate_w_q, gate_sb, up_w_q, up_sb): (&[u32], &[u32], &[u32], &[u32]),
    params: &GatherQmmCsrSwigluParams,
    plan: MetalCsrMoePlan,
    out_act: &mut [f32],
) {
    let (in_feat, out_feat) = (to_usize(params.in_features), to_usize(params.out_features));
    let (top_k, gs) = (to_usize(params.top_k.max(1)), to_usize(plan.group_size));
    let (words_per_row, groups_per_row) =
        (in_feat.div_euclid(NIBBLES_PER_WORD), in_feat.div_euclid(gs));
    let (tile_m, tile_n, tile_k) = (
        to_usize(MOE_CSR_TILE_M),
        to_usize(MOE_CSR_TILE_N),
        to_usize(MOE_CSR_TILE_K),
    );

    for tile in active_tiles {
        let (exp_id, m_count) = (
            to_usize(tile.expert_id),
            to_usize(tile.tile_count).min(tile_m),
        );
        if m_count == 0 || exp_id >= to_usize(params.num_experts) {
            continue;
        }
        let mut slots = [0usize; 16];
        for (m_i, dst) in slots.iter_mut().enumerate().take(m_count) {
            *dst = to_usize(at(token_slot_indices, to_usize(tile.tile_start) + m_i));
        }

        for nb in 0..out_feat.div_ceil(tile_n) {
            let n_base = nb * tile_n;
            let (mut g_acc, mut u_acc) = ([[0.0_f32; 32]; 16], [[0.0_f32; 32]; 16]);
            for k_base in (0..in_feat).step_by(tile_k) {
                let tile_a =
                    gather_csr_tile_a(in_x, &slots, (m_count, in_feat, top_k, k_base), true, plan);
                let (mut tile_g, mut tile_u) = ([[0.0_f32; 32]; 32], [[0.0_f32; 32]; 32]);
                let g_in_row = k_base.div_euclid(gs);
                for ln in 0..tile_n {
                    if n_base + ln >= out_feat {
                        continue;
                    }
                    let flat_row = exp_id * out_feat + n_base + ln;
                    let sb_idx = flat_row * groups_per_row + g_in_row;
                    let row_w = (flat_row * words_per_row, k_base, words_per_row, ln);
                    dequant_csr_row_words(
                        gate_w_q,
                        row_w,
                        unpack_bf16x2(at(gate_sb, sb_idx)),
                        plan,
                        &mut tile_g,
                    );
                    dequant_csr_row_words(
                        up_w_q,
                        row_w,
                        unpack_bf16x2(at(up_sb, sb_idx)),
                        plan,
                        &mut tile_u,
                    );
                }
                for r in 0..if m_count > 8 { 16 } else { 8 } {
                    for c in 0..tile_n {
                        let (mut gd, mut ud) = (0.0_f32, 0.0_f32);
                        for lk in 0..tile_k {
                            let av = get_2d(&tile_a, r, lk);
                            gd += av * get_2d(&tile_g, lk, c);
                            ud += av * get_2d(&tile_u, lk, c);
                        }
                        add_2d(&mut g_acc, r, c, gd);
                        add_2d(&mut u_acc, r, c, ud);
                    }
                }
            }
            for lr in 0..m_count {
                let base = at(&slots, lr) * out_feat;
                for lc in 0..tile_n.min(out_feat.saturating_sub(n_base)) {
                    let act = silu_f32(get_2d(&g_acc, lr, lc)) * get_2d(&u_acc, lr, lc);
                    set_at(out_act, base + n_base + lc, act);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum CsrScaleBias<'a> {
    Packed(&'a [u32]),
    Separate(&'a [f32], &'a [f32]),
    SlotPool(&'a [u32], &'a [u32]),
}

struct CsrQmmInputs<'a> {
    in_x: &'a [f32],
    active_tiles: &'a [MoeCsrActiveTile],
    token_slot_indices: &'a [u32],
    w_q: &'a [u32],
    sb_mode: CsrScaleBias<'a>,
}

fn load_slot_bf16_cpu(arena: &[u32], slot_base_word: usize, local_byte_offset: usize) -> f32 {
    let word = at(arena, slot_base_word + (local_byte_offset >> 2));
    let bits = (word >> ((local_byte_offset & 2) * 8)) & 0xFFFF;
    f32::from_bits(bits << 16)
}

/// Scalar CPU emulator reproducing `gather_qmm_csr_4bit_simdgroup_kernel` across flat
/// `PackedBf16x2`, flat `SeparateF32`, and windowed `SlotPool` layouts.
fn emulate_metal_csr_qmm(
    inputs: &CsrQmmInputs<'_>,
    params: &GatherQmmCsrParams,
    plan: MetalCsrMoePlan,
    out_y: &mut [f32],
) {
    let in_feat = to_usize(params.in_features);
    let out_feat = to_usize(params.out_features);
    let top_k = to_usize(params.top_k.max(1));
    let gs = to_usize(plan.group_size);
    let words_per_row = in_feat.div_euclid(NIBBLES_PER_WORD);
    let groups_per_row = in_feat.div_euclid(gs);
    let tile_m = to_usize(MOE_CSR_TILE_M);
    let tile_n = to_usize(MOE_CSR_TILE_N);
    let tile_k = to_usize(MOE_CSR_TILE_K);
    let n_blocks = out_feat.div_ceil(tile_n);

    for tile in inputs.active_tiles {
        let exp_id = tile.expert_id;
        let m_count = to_usize(tile.tile_count).min(tile_m);
        if m_count == 0 || exp_id >= params.num_experts {
            continue;
        }
        let resolved_slot = if let CsrScaleBias::SlotPool(_, lut) = inputs.sb_mode
            && params.lut_stride > 0
        {
            if exp_id < params.lut_stride {
                let entry = at(lut, to_usize(params.layer_idx * params.lut_stride + exp_id));
                if (entry & CSR_LUT_MISS_BIT) != 0 {
                    CSR_SLOT_UNMAPPED
                } else {
                    entry & CSR_LUT_SLOT_MASK
                }
            } else {
                CSR_SLOT_UNMAPPED
            }
        } else {
            exp_id
        };

        let t_start = to_usize(tile.tile_start);
        if matches!(inputs.sb_mode, CsrScaleBias::SlotPool(..)) {
            let in_win = resolved_slot != CSR_SLOT_UNMAPPED
                && resolved_slot >= params.window_base_slot
                && resolved_slot < params.window_base_slot + params.window_slot_count
                && (params.overflow_slot_idx == 0 || resolved_slot < params.overflow_slot_idx);
            let unmapped = resolved_slot == CSR_SLOT_UNMAPPED
                || (params.overflow_slot_idx > 0 && resolved_slot >= params.overflow_slot_idx);
            if !in_win {
                if unmapped && params.zero_unmapped != 0 {
                    for dm in 0..m_count {
                        let ts = to_usize(at(inputs.token_slot_indices, t_start + dm));
                        for col in 0..out_feat {
                            set_at(out_y, ts * out_feat + col, 0.0);
                        }
                    }
                }
                continue;
            }
        }

        let local_slot = if params.slot_stride_words > 0 {
            to_usize(resolved_slot - params.window_base_slot)
        } else {
            to_usize(resolved_slot)
        };
        let mut slots = [0usize; 16];
        for (m_i, dst) in slots.iter_mut().enumerate().take(m_count) {
            *dst = to_usize(at(inputs.token_slot_indices, t_start + m_i));
        }

        for nb in 0..n_blocks {
            let n_base = nb * tile_n;
            let mut acc = [[0.0_f32; 32]; 16];
            for k_base in (0..in_feat).step_by(tile_k) {
                let tile_a = gather_csr_tile_a(
                    inputs.in_x,
                    &slots,
                    (m_count, in_feat, top_k, k_base),
                    params.input_is_token != 0,
                    plan,
                );
                let mut tile_w = [[0.0_f32; 32]; 32];
                let g_in_row = k_base.div_euclid(gs);
                for ln in 0..tile_n.min(out_feat.saturating_sub(n_base)) {
                    let gn = n_base + ln;
                    let (scale_val, bias_val, row_w_base) = match inputs.sb_mode {
                        CsrScaleBias::Packed(packed_sb) => {
                            let fr = local_slot * out_feat + gn;
                            let (sv, bv) =
                                unpack_bf16x2(at(packed_sb, fr * groups_per_row + g_in_row));
                            (sv, bv, fr * words_per_row)
                        }
                        CsrScaleBias::Separate(scales, biases) => {
                            let fr = local_slot * out_feat + gn;
                            let gi = fr * groups_per_row + g_in_row;
                            (at(scales, gi), at(biases, gi), fr * words_per_row)
                        }
                        CsrScaleBias::SlotPool(arena, _) => {
                            let sb_word = local_slot * to_usize(params.slot_stride_words);
                            let base_u32 =
                                sb_word + to_usize(params.proj_w_offset_words) + gn * words_per_row;
                            let off = (gn * groups_per_row + g_in_row) * 2;
                            let sv = load_slot_bf16_cpu(
                                arena,
                                sb_word,
                                to_usize(params.proj_s_offset_bytes) + off,
                            );
                            let bv = load_slot_bf16_cpu(
                                arena,
                                sb_word,
                                to_usize(params.proj_b_offset_bytes) + off,
                            );
                            (sv, bv, base_u32)
                        }
                    };
                    dequant_csr_row_words(
                        inputs.w_q,
                        (row_w_base, k_base, words_per_row, ln),
                        (scale_val, bias_val),
                        plan,
                        &mut tile_w,
                    );
                }
                for r in 0..if m_count > 8 { 16 } else { 8 } {
                    for c in 0..tile_n {
                        let mut delta = 0.0_f32;
                        for lk in 0..tile_k {
                            delta += get_2d(&tile_a, r, lk) * get_2d(&tile_w, lk, c);
                        }
                        add_2d(&mut acc, r, c, delta);
                    }
                }
            }
            for lr in 0..m_count {
                let base = at(&slots, lr) * out_feat;
                for lc in 0..tile_n.min(out_feat.saturating_sub(n_base)) {
                    set_at(out_y, base + n_base + lc, get_2d(&acc, lr, lc));
                }
            }
        }
    }
}

fn check_csr_moe_plan(plan: MetalCsrMoePlan) -> Result<bool> {
    let msl = expand_metal_csr_moe_msl(plan)?;
    validate_metal_csr_moe_msl(&msl, plan).map_err(Error::Compute)?;
    assert!(plan.threadgroup_memory_bytes() <= APPLE_HALF_THREADGROUP_BUDGET_BYTES);
    let hit = lookup_prebaked_metallib_for_msl(&msl).is_some();
    let spec = build_metal_csr_moe_spec(plan, &msl);
    assert_eq!(
        (spec.id, spec.entry_point),
        (plan.mode.kernel_id(), plan.mode.entry_point())
    );
    match &spec.source {
        KernelSource::Msl {
            bindings,
            workgroup_size,
            push_constant_size,
            ..
        }
        | KernelSource::Metallib {
            bindings,
            workgroup_size,
            push_constant_size,
            ..
        } => {
            assert_eq!(*bindings, plan.bindings());
            assert_eq!(
                (*workgroup_size, *push_constant_size),
                ([QMV_WORKGROUP_SIZE, 1, 1], plan.mode.params_size_bytes())
            );
            Ok(hit)
        }
        other => Err(Error::Compute(format!("unexpected source: {other:?}"))),
    }
}

#[test]
fn l196b_metal_csr_moe_template_matrix_params_abi_and_binding_parity() -> Result<()> {
    assert_eq!(size_of::<GatherQmmCsrParams>(), 64);
    assert_eq!(align_of::<GatherQmmCsrParams>(), 4);
    assert_eq!(METAL_CSR_QMM_PARAMS_BYTES, 64);
    assert_eq!(offset_of!(GatherQmmCsrParams, input_is_token), 16);
    assert_eq!(offset_of!(GatherQmmCsrParams, slot_stride_words), 36);
    assert_eq!(offset_of!(GatherQmmCsrParams, window_base_slot), 52);
    assert_eq!(offset_of!(GatherQmmCsrParams, zero_unmapped), 60);
    assert_eq!(size_of::<GatherQmmCsrSwigluParams>(), 72);
    assert_eq!(align_of::<GatherQmmCsrSwigluParams>(), 4);
    assert_eq!(METAL_CSR_SWIGLU_PARAMS_BYTES, 72);
    assert_eq!(
        offset_of!(GatherQmmCsrSwigluParams, gate_w_offset_words),
        32
    );
    assert_eq!(offset_of!(GatherQmmCsrSwigluParams, up_w_offset_words), 44);
    assert_eq!(offset_of!(GatherQmmCsrSwigluParams, window_base_slot), 56);
    assert_eq!(offset_of!(GatherQmmCsrSwigluParams, pad0), 68);

    let (mut rendered_count, mut prebaked_hits) = (0usize, 0usize);
    let modes = [
        MetalCsrMoeMode::FusedGateUpSwiglu,
        MetalCsrMoeMode::SingleProjection,
    ];
    let scalars = [
        MetalSimdgroupInputScalar::F16,
        MetalSimdgroupInputScalar::Bf16,
        MetalSimdgroupInputScalar::F32,
    ];
    for mode in modes {
        for scalar in scalars {
            for group_size in [32u32, 64u32] {
                for idx in 0..8u8 {
                    let (with_slot_pool, packed_sb, nax_clamp_guard) =
                        (idx & 1 != 0, idx & 2 != 0, idx & 4 != 0);
                    if mode == MetalCsrMoeMode::FusedGateUpSwiglu && !packed_sb {
                        continue;
                    }
                    let plan = MetalCsrMoePlan {
                        mode,
                        scalar,
                        group_size,
                        with_slot_pool,
                        packed_sb,
                        nax_clamp_guard,
                    };
                    prebaked_hits += usize::from(check_csr_moe_plan(plan)?);
                    rendered_count += 1;
                }
            }
        }
    }
    assert_eq!(rendered_count, FULL_CSR_MATRIX_COUNT);
    assert_eq!(prebaked_hits, PREBAKED_CSR_MATRIX_COUNT);
    assert!(!can_use_metal_csr_moe(&flm_ops::CpuDevice::new(), 64));
    Ok(())
}

#[derive(Clone, Copy)]
struct CsrMoeWeightSet<'a> {
    gate_w: &'a [u32],
    gate_sb: &'a [u32],
    up_w: &'a [u32],
    up_sb: &'a [u32],
    down_w: &'a [u32],
    down_sb: &'a [u32],
}

fn compute_csr_moe_reference_f64(
    in_x: &[f32],
    selected: &[u32],
    weights: CsrMoeWeightSet<'_>,
    (top_k, hidden, inter, gs): (usize, usize, usize, usize),
) -> (Vec<f64>, Vec<f64>) {
    let CsrMoeWeightSet {
        gate_w,
        gate_sb,
        up_w,
        up_sb,
        down_w,
        down_sb,
    } = weights;
    let gu_words = hidden.div_euclid(NIBBLES_PER_WORD);
    let gu_groups = hidden.div_euclid(gs);
    let dn_words = inter.div_euclid(NIBBLES_PER_WORD);
    let dn_groups = inter.div_euclid(gs);
    let total_routes = selected.len();
    let mut ref_act = vec![0.0_f64; total_routes * inter];
    let mut ref_down = vec![0.0_f64; total_routes * hidden];

    for (r_idx, &exp_u32) in selected.iter().enumerate() {
        let tok = r_idx.div_euclid(top_k);
        let exp = to_usize(exp_u32);
        for col in 0..inter {
            let row = exp * inter + col;
            let mut g_sum = 0.0_f64;
            let mut u_sum = 0.0_f64;
            for k in 0..hidden {
                let xv = f64::from(at(in_x, tok * hidden + k));
                let w_i = row * gu_words + k.div_euclid(NIBBLES_PER_WORD);
                let shift = (k % NIBBLES_PER_WORD) * 4;
                let g_i = row * gu_groups + k.div_euclid(gs);
                let (gate_scale, gate_bias) = unpack_bf16x2(at(gate_sb, g_i));
                let (up_scale, up_bias) = unpack_bf16x2(at(up_sb, g_i));
                let gq = f64::from((at(gate_w, w_i) >> shift) & NIBBLE_MASK);
                let uq = f64::from((at(up_w, w_i) >> shift) & NIBBLE_MASK);
                g_sum += xv * (gq * f64::from(gate_scale) + f64::from(gate_bias));
                u_sum += xv * (uq * f64::from(up_scale) + f64::from(up_bias));
            }
            let silu = g_sum / (1.0 + (-g_sum).exp());
            set_at(&mut ref_act, r_idx * inter + col, silu * u_sum);
        }
        for col in 0..hidden {
            let row = exp * hidden + col;
            let mut d_sum = 0.0_f64;
            for k in 0..inter {
                let av = at(&ref_act, r_idx * inter + k);
                let w_i = row * dn_words + k.div_euclid(NIBBLES_PER_WORD);
                let dq = f64::from((at(down_w, w_i) >> ((k % NIBBLES_PER_WORD) * 4)) & NIBBLE_MASK);
                let (down_scale, down_bias) =
                    unpack_bf16x2(at(down_sb, row * dn_groups + k.div_euclid(gs)));
                d_sum += av * (dq * f64::from(down_scale) + f64::from(down_bias));
            }
            set_at(&mut ref_down, r_idx * hidden + col, d_sum);
        }
    }
    (ref_act, ref_down)
}

fn verify_csr_moe_group_size(rng: &mut RomuDuoJrRand, gs: usize) {
    let num_tokens = 19usize;
    let top_k = 3usize;
    let num_experts = 6usize;
    let dim: usize = if gs == 64 { 128 } else { 96 };
    let words = dim.div_euclid(NIBBLES_PER_WORD);
    let groups = dim.div_euclid(gs);

    let mut selected = Vec::with_capacity(num_tokens * top_k);
    for tok in 0..num_tokens {
        selected.push(0u32);
        selected.push(if tok < 11 { 5 } else { 3 });
        selected.push(if tok % 3 == 0 { 1 } else { 4 });
    }
    let (_offsets, token_slots, active_tiles) =
        compute_csr_buckets_and_tiles_cpu(&selected, num_tokens, top_k, top_k, num_experts);
    assert!(
        active_tiles
            .iter()
            .all(|t| t.expert_id != 2 && t.tile_count > 0)
    );
    assert!(active_tiles.iter().any(|t| t.tile_count == 16));
    assert!(active_tiles.iter().any(|t| t.tile_count < 8));
    assert!(
        active_tiles
            .iter()
            .any(|t| t.tile_count > 8 && t.tile_count < 16)
    );

    let mut gen_words = |count: usize| -> Vec<u32> {
        std::iter::repeat_with(|| next_u32_word(rng))
            .take(count)
            .collect()
    };
    let w_len = num_experts * dim * words;
    let gate_w = gen_words(w_len);
    let up_w = gen_words(w_len);
    let down_w = gen_words(w_len);
    let in_x: Vec<f32> = std::iter::repeat_with(|| next_signed_unit(rng) * 1.5)
        .take(num_tokens * dim)
        .collect();
    let make_sb = |len: usize, r: &mut RomuDuoJrRand| -> Vec<u32> {
        std::iter::repeat_with(|| {
            let s = 0.02 + 0.04 * next_signed_unit(r).abs();
            pack_bf16x2(s, -7.5 * s + 0.01 * next_signed_unit(r))
        })
        .take(len)
        .collect()
    };
    let sb_len = num_experts * dim * groups;
    let (gate_sb, up_sb, down_sb) = (
        make_sb(sb_len, rng),
        make_sb(sb_len, rng),
        make_sb(sb_len, rng),
    );
    let weight_set = CsrMoeWeightSet {
        gate_w: &gate_w,
        gate_sb: &gate_sb,
        up_w: &up_w,
        up_sb: &up_sb,
        down_w: &down_w,
        down_sb: &down_sb,
    };
    let (ref_act_f64, ref_down_f64) =
        compute_csr_moe_reference_f64(&in_x, &selected, weight_set, (top_k, dim, dim, gs));
    let dim_u32 = to_u32(dim);
    let exp_u32 = to_u32(num_experts);
    let gs_u32 = to_u32(gs);
    let swiglu_params = GatherQmmCsrSwigluParams {
        out_features: dim_u32,
        in_features: dim_u32,
        top_k: to_u32(top_k),
        num_experts: exp_u32,
        overflow_slot_idx: exp_u32,
        window_slot_count: exp_u32,
        zero_unmapped: 1,
        ..bytemuck::Zeroable::zeroed()
    };
    let down_params = GatherQmmCsrParams {
        out_features: dim_u32,
        in_features: dim_u32,
        top_k: to_u32(top_k),
        num_experts: exp_u32,
        overflow_slot_idx: exp_u32,
        window_slot_count: exp_u32,
        zero_unmapped: 1,
        ..bytemuck::Zeroable::zeroed()
    };

    let total_routes = selected.len();
    for (scalar, tol) in [
        (MetalSimdgroupInputScalar::F16, 1e-3_f64),
        (MetalSimdgroupInputScalar::F32, 1e-5_f64),
        (MetalSimdgroupInputScalar::Bf16, 8e-3_f64),
    ] {
        let sw_plan = csr_plan(
            MetalCsrMoeMode::FusedGateUpSwiglu,
            scalar,
            gs_u32,
            false,
            true,
        );
        let mut got_act = vec![0.0_f32; total_routes * dim];
        emulate_metal_csr_swiglu_flat(
            &in_x,
            &active_tiles,
            &token_slots,
            (&gate_w, &gate_sb, &up_w, &up_sb),
            &swiglu_params,
            sw_plan,
            &mut got_act,
        );
        assert!(rel_l2_err(&ref_act_f64, &got_act) < tol, "{scalar:?} {gs}");

        let dn_plan = csr_plan(
            MetalCsrMoeMode::SingleProjection,
            scalar,
            gs_u32,
            false,
            true,
        );
        let qmm_in = CsrQmmInputs {
            in_x: &got_act,
            active_tiles: &active_tiles,
            token_slot_indices: &token_slots,
            w_q: &down_w,
            sb_mode: CsrScaleBias::Packed(&down_sb),
        };
        let mut got_down = vec![0.0_f32; total_routes * dim];
        emulate_metal_csr_qmm(&qmm_in, &down_params, dn_plan, &mut got_down);
        assert!(
            rel_l2_err(&ref_down_f64, &got_down) < tol,
            "{scalar:?} {gs}"
        );
    }

    verify_csr_edge_nax_and_slot_pool(
        in_x,
        (&selected, &token_slots, &active_tiles),
        weight_set,
        (&swiglu_params, &down_params),
        (top_k, num_experts, dim, gs),
    );
}

fn verify_csr_edge_nax_and_slot_pool(
    mut in_x: Vec<f32>,
    (selected, token_slots, active_tiles): (&[u32], &[u32], &[MoeCsrActiveTile]),
    weights: CsrMoeWeightSet<'_>,
    (swiglu_params, down_params): (&GatherQmmCsrSwigluParams, &GatherQmmCsrParams),
    (top_k, num_experts, dim, gs): (usize, usize, usize, usize),
) {
    let CsrMoeWeightSet {
        gate_w,
        gate_sb,
        up_w,
        up_sb,
        down_sb,
        ..
    } = weights;
    let odd_n = 50usize;
    let words = dim.div_euclid(NIBBLES_PER_WORD);
    let groups = dim.div_euclid(gs);
    let total_routes = selected.len();
    let sep_scales: Vec<f32> = down_sb.iter().map(|&w| unpack_bf16x2(w).0).collect();
    let sep_biases: Vec<f32> = down_sb.iter().map(|&w| unpack_bf16x2(w).1).collect();
    let odd_sb_len = num_experts * odd_n * groups;

    let mut odd_params = *down_params;
    odd_params.out_features = to_u32(odd_n);
    odd_params.input_is_token = 1;
    let gs_u32 = to_u32(gs);
    let mut got_odd = vec![0.0_f32; total_routes * odd_n];
    emulate_metal_csr_qmm(
        &CsrQmmInputs {
            in_x: &in_x,
            active_tiles,
            token_slot_indices: token_slots,
            w_q: gate_w,
            sb_mode: CsrScaleBias::Separate(
                subslice(&sep_scales, odd_sb_len),
                subslice(&sep_biases, odd_sb_len),
            ),
        },
        &odd_params,
        csr_plan(
            MetalCsrMoeMode::SingleProjection,
            MetalSimdgroupInputScalar::F16,
            gs_u32,
            false,
            false,
        ),
        &mut got_odd,
    );
    let mut ref_odd = vec![0.0_f64; total_routes * odd_n];
    for (r_idx, &exp_u32) in selected.iter().enumerate() {
        let (tok, exp) = (r_idx.div_euclid(top_k), to_usize(exp_u32));
        for col in 0..odd_n {
            let row = exp * odd_n + col;
            let mut acc = 0.0_f64;
            for k in 0..dim {
                let w_i = row * words + k.div_euclid(NIBBLES_PER_WORD);
                let qv = f64::from((at(gate_w, w_i) >> ((k % NIBBLES_PER_WORD) * 4)) & NIBBLE_MASK);
                let gi = row * groups + k.div_euclid(gs);
                acc += f64::from(at(&in_x, tok * dim + k))
                    * (qv * f64::from(at(&sep_scales, gi)) + f64::from(at(&sep_biases, gi)));
            }
            set_at(&mut ref_odd, r_idx * odd_n + col, acc);
        }
    }
    assert!(rel_l2_err(&ref_odd, &got_odd) < 1e-3);

    set_at(&mut in_x, 0, EXTREME_ACT_VALUE);
    set_at(&mut in_x, 1, -EXTREME_ACT_VALUE);
    set_at(&mut in_x, 2, f32::NAN);
    let mut extreme_out = vec![0.0_f32; total_routes * dim];
    emulate_metal_csr_swiglu_flat(
        &in_x,
        active_tiles,
        token_slots,
        (gate_w, gate_sb, up_w, up_sb),
        swiglu_params,
        csr_plan(
            MetalCsrMoeMode::FusedGateUpSwiglu,
            MetalSimdgroupInputScalar::F16,
            gs_u32,
            false,
            true,
        ),
        &mut extreme_out,
    );
    assert!(extreme_out.iter().all(|v| v.is_finite()));

    let lut = vec![CSR_LUT_MISS_BIT; num_experts];
    let sp_params = GatherQmmCsrParams {
        lut_stride: to_u32(num_experts),
        slot_stride_words: 1024,
        window_slot_count: 2,
        overflow_slot_idx: 4,
        ..odd_params
    };
    let mut sp_out = vec![7.0_f32; total_routes * odd_n];
    emulate_metal_csr_qmm(
        &CsrQmmInputs {
            in_x: &in_x,
            active_tiles,
            token_slot_indices: token_slots,
            w_q: gate_w,
            sb_mode: CsrScaleBias::SlotPool(gate_w, &lut),
        },
        &sp_params,
        csr_plan(
            MetalCsrMoeMode::SingleProjection,
            MetalSimdgroupInputScalar::F16,
            gs_u32,
            true,
            true,
        ),
        &mut sp_out,
    );
    assert!(sp_out.iter().all(|&v| v == 0.0));
}

#[test]
fn l196b_metal_csr_moe_cpu_tile_emulator_parity_and_a18_nax_guard() {
    let mut rng = RomuDuoJrRand::with_seed(TEST_SEED_CSR);
    for gs in [32usize, 64usize] {
        verify_csr_moe_group_size(&mut rng, gs);
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct QmvPackedPush {
    out_features: u32,
    in_features: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RmsnormQmvPackedPush {
    out_features: u32,
    in_features: u32,
    eps: f32,
}

fn compute_qmv_packed_references(
    x_f32: &[f32],
    norm_f32: &[f32],
    w_q: &[u32],
    packed_sb: &[u32],
    (in_feat, out_feat): (usize, usize),
    use_f16: bool,
) -> (Vec<f64>, Vec<f64>) {
    let words_per_row = in_feat.div_euclid(NIBBLES_PER_WORD);
    let num_groups = in_feat.div_euclid(QMV_GROUP_SIZE);
    let round_in = |v: f32| -> f64 {
        if use_f16 {
            f64::from(f32::from(f16::from_f32(v)))
        } else {
            f64::from(v)
        }
    };
    let mean_sq = x_f32
        .iter()
        .map(|&v| {
            let fv = round_in(v);
            fv * fv
        })
        .sum::<f64>()
        / f64::from(to_u32(in_feat));
    let inv_rms = 1.0_f64 / (mean_sq + f64::from(RMS_EPS)).sqrt();

    let mut ref_qmv = vec![0.0_f64; out_feat];
    let mut ref_rms = vec![0.0_f64; out_feat];
    for row in 0..out_feat {
        let mut sum_plain = 0.0_f64;
        let mut sum_normed = 0.0_f64;
        for k in 0..in_feat {
            let xv = round_in(at(x_f32, k));
            let nv = round_in(at(norm_f32, k));
            let w_i = row * words_per_row + k.div_euclid(NIBBLES_PER_WORD);
            let qv = f64::from((at(w_q, w_i) >> ((k % NIBBLES_PER_WORD) * 4)) & NIBBLE_MASK);
            let (scale, bias) = unpack_bf16x2(at(
                packed_sb,
                row * num_groups + k.div_euclid(QMV_GROUP_SIZE),
            ));
            let wv = qv * f64::from(scale) + f64::from(bias);
            sum_plain += xv * wv;
            sum_normed += (xv * inv_rms * nv) * wv;
        }
        set_at(&mut ref_qmv, row, sum_plain);
        set_at(&mut ref_rms, row, sum_normed);
    }
    (ref_qmv, ref_rms)
}

fn encode_scalar_bytes(values: &[f32], use_f16: bool) -> Vec<u8> {
    if use_f16 {
        let bits: Vec<u16> = values.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        bytemuck::cast_slice(&bits).to_vec()
    } else {
        bytemuck::cast_slice(values).to_vec()
    }
}

fn readback_scalar_vec(
    buf: &dyn DeviceBuffer,
    byte_len: usize,
    elem_count: usize,
    use_f16: bool,
) -> Result<Vec<f32>> {
    let mut raw = vec![0u8; byte_len];
    buf.read_bytes(0, &mut raw)
        .map_err(|err| Error::Compute(err.to_string()))?;
    if use_f16 {
        let halfs: &[u16] = bytemuck::cast_slice(&raw);
        Ok(subslice(halfs, elem_count)
            .iter()
            .map(|&bits| f32::from(f16::from_bits(bits)))
            .collect())
    } else {
        let floats: &[f32] = bytemuck::cast_slice(&raw);
        Ok(subslice(floats, elem_count).to_vec())
    }
}

fn verify_qmv_packed_on_device(device: &Arc<dyn ComputeDevice>, use_f16: bool) -> Result<()> {
    let caps = device.caps();
    if !caps.subgroup.supports_arithmetic || caps.subgroup.subgroup_size < 32 {
        return Ok(());
    }
    if use_f16 && !caps.supports_f16 {
        return Ok(());
    }

    let mut rng = RomuDuoJrRand::with_seed(TEST_SEED_QMV);
    let cases: &[(usize, usize, bool, f32)] = &[
        (512, 960, true, 1.2),
        (2048, 132, false, 1.2),
        (1024, 68, true, 1_200.0),
    ];
    let map = |err: DeviceError| Error::Compute(err.to_string());

    for &(in_feat, out_feat, reg_cache, amp) in cases {
        let num_groups = in_feat.div_euclid(QMV_GROUP_SIZE);
        let words_per_row = in_feat.div_euclid(NIBBLES_PER_WORD);
        let x_f32: Vec<f32> = std::iter::repeat_with(|| next_signed_unit(&mut rng) * amp)
            .take(in_feat)
            .collect();
        let norm_f32: Vec<f32> = std::iter::repeat_with(|| 0.5 + 0.5 * next_signed_unit(&mut rng))
            .take(in_feat)
            .collect();
        let w_q: Vec<u32> = std::iter::repeat_with(|| next_u32_word(&mut rng))
            .take(out_feat * words_per_row)
            .collect();
        let packed_sb: Vec<u32> = std::iter::repeat_with(|| {
            let scale = 0.002 + 0.003 * next_signed_unit(&mut rng).abs();
            pack_bf16x2(scale, -7.5 * scale)
        })
        .take(out_feat * num_groups)
        .collect();

        let (ref_qmv, ref_rms_qmv) = compute_qmv_packed_references(
            &x_f32,
            &norm_f32,
            &w_q,
            &packed_sb,
            (in_feat, out_feat),
            use_f16,
        );

        let qmv_tpl = flm_ops::shader::qmv_packed::Params::builder()
            .scalar(if use_f16 {
                flm_ops::shader::qmv_packed::Scalar::F16
            } else {
                flm_ops::shader::qmv_packed::Scalar::F32
            })
            .workgroup_size(QMV_WORKGROUP_SIZE)
            .sg16(false)
            .reg_cache(reg_cache)
            .build()
            .template();
        let q_spec = KernelSpec::from_template(KernelId::new("l196b_qmv"), &qmv_tpl)
            .with_entry_point("qmv_packed_kernel");
        let qmv_k = device.compile(&q_spec).map_err(map)?;
        let r_scalar = if use_f16 {
            flm_ops::shader::rmsnorm_qmv_packed::Scalar::F16
        } else {
            flm_ops::shader::rmsnorm_qmv_packed::Scalar::F32
        };
        let rms_tpl = flm_ops::shader::rmsnorm_qmv_packed::Params::builder()
            .scalar(r_scalar)
            .workgroup_size(QMV_WORKGROUP_SIZE)
            .sg16(false)
            .reg_cache(reg_cache)
            .build()
            .template();
        let r_spec = KernelSpec::from_template(KernelId::new("l196b_rms_qmv"), &rms_tpl)
            .with_entry_point("rmsnorm_qmv_packed_kernel");
        let rms_k = device.compile(&r_spec).map_err(map)?;

        let upload = |bytes: &[u8]| -> Result<Arc<dyn DeviceBuffer>> {
            device
                .alloc_init(&BufferDesc::storage(to_u64(bytes.len())), bytes)
                .map_err(map)
        };
        let x_buf = upload(&encode_scalar_bytes(&x_f32, use_f16))?;
        let n_buf = upload(&encode_scalar_bytes(&norm_f32, use_f16))?;
        let w_buf = upload(bytemuck::cast_slice(&w_q))?;
        let sb_buf = upload(bytemuck::cast_slice(&packed_sb))?;
        let out_bytes = (out_feat * if use_f16 { 2 } else { 4 }).next_multiple_of(4);
        let out_desc = BufferDesc::storage(to_u64(out_bytes));
        let y_qmv = device.alloc(&out_desc).map_err(map)?;
        let y_rms = device.alloc(&out_desc).map_err(map)?;

        let rpw = if out_feat >= 896 { 2 } else { 1 };
        let grid = Dispatch::x(to_u32(out_feat.div_ceil(4 * rpw)).max(1));
        let (q_push, r_push) = (
            QmvPackedPush {
                out_features: to_u32(out_feat),
                in_features: to_u32(in_feat),
            },
            RmsnormQmvPackedPush {
                out_features: to_u32(out_feat),
                in_features: to_u32(in_feat),
                eps: RMS_EPS,
            },
        );
        let q_refs = [
            BufferRef::entire(x_buf.as_ref()),
            BufferRef::entire(w_buf.as_ref()),
            BufferRef::entire(sb_buf.as_ref()),
            BufferRef::entire(y_qmv.as_ref()),
        ];
        let r_refs = [
            BufferRef::entire(x_buf.as_ref()),
            BufferRef::entire(n_buf.as_ref()),
            BufferRef::entire(w_buf.as_ref()),
            BufferRef::entire(sb_buf.as_ref()),
            BufferRef::entire(y_rms.as_ref()),
        ];
        let mut rec = device.recorder().map_err(map)?;
        rec.dispatch(qmv_k.as_ref(), grid, &q_refs, bytemuck::bytes_of(&q_push))
            .map_err(map)?;
        rec.dispatch(rms_k.as_ref(), grid, &r_refs, bytemuck::bytes_of(&r_push))
            .map_err(map)?;
        rec.submit().map_err(map)?.wait().map_err(map)?;

        let got_qmv = readback_scalar_vec(y_qmv.as_ref(), out_bytes, out_feat, use_f16)?;
        let got_rms = readback_scalar_vec(y_rms.as_ref(), out_bytes, out_feat, use_f16)?;
        assert!(got_qmv.iter().all(|v| v.is_finite()) && got_rms.iter().all(|v| v.is_finite()));
        let (plain_limit, normed_limit) = if use_f16 { (6e-4, 1e-3) } else { (1e-5, 1e-5) };
        let (err_plain, err_normed) = (
            rel_l2_err(&ref_qmv, &got_qmv),
            rel_l2_err(&ref_rms_qmv, &got_rms),
        );
        let (dev_name, dev_kind) = (device.name(), device.backend_kind());
        assert!(
            err_plain < plain_limit,
            "qmv_packed parity failed on {dev_name} ({dev_kind:?}, f16={use_f16}, in={in_feat}, rc={reg_cache}, amp={amp}): {err_plain:.4e} >= {plain_limit:.1e}"
        );
        assert!(
            err_normed < normed_limit,
            "rmsnorm_qmv_packed parity failed on {dev_name} ({dev_kind:?}, f16={use_f16}, in={in_feat}, rc={reg_cache}, amp={amp}): {err_normed:.4e} >= {normed_limit:.1e}"
        );
    }
    Ok(())
}

fn check_optional_gpu_backend<D: ComputeDevice + 'static, E: core::fmt::Display>(
    init: std::result::Result<D, E>,
    label: &str,
) -> Result<()> {
    match init {
        Ok(dev) => {
            let arc: Arc<dyn ComputeDevice> = Arc::new(dev);
            verify_qmv_packed_on_device(&arc, false)?;
            verify_qmv_packed_on_device(&arc, true)
        }
        Err(err) => {
            assert!(
                std::env::var_os("FLM_REQUIRE_GPU").is_none(),
                "{label}: {err}"
            );
            Ok(())
        }
    }
}

#[test]
fn l196b_qmv_packed_f32_and_f16_live_vulkan_and_wgpu_parity() -> Result<()> {
    check_optional_gpu_backend(gpu_compute::vulkan::Context::new(), "Vulkan")?;
    check_optional_gpu_backend(gpu_compute::wgpu::WgpuDevice::new(), "Wgpu")
}
