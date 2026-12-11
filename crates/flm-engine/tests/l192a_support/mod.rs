//! Shared math, PRNG, affine-4bit reference, and GPU device helpers for `L192.A` CSR MoE tests.
#![forbid(unsafe_code)]

use std::sync::Arc;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{Error, Result};
use flm_model::modules::moe::csr::MoeCsrIndirectSummary;
use flm_testkit::gpu::{DEVICE_NAME_VULKAN, require_gpu_env, warn_gpu_skip};
use gpu_compute::{ComputeDevice, vulkan::Context, wgpu::WgpuDevice};

const NIBBLES_PER_WORD: usize = 8;
const NIBBLE_MASK: u32 = 0xF;
const MANTISSA_TOP_BYTE_SCALE: f32 = 65_536.0;
const SIGNED_UNIT_DIVISOR: f32 = 8_388_608.0;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct CombineParams {
    pub(crate) total_tokens: u32,
    pub(crate) top_k: u32,
    pub(crate) hidden_dim: u32,
    pub(crate) router_tok_stride: u32,
    pub(crate) flags: u32,
    pub(crate) clip_alpha: f32,
    pub(crate) pad0: u32,
    pub(crate) pad1: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RoutingPattern {
    SkewedTwo,
    SkewedTopK,
    SparseOnePerExpert,
    StridedZipf,
}

pub(crate) fn to_u32(val: usize) -> Result<u32> {
    u32::try_from(val).map_err(|e| Error::InvalidShape(e.to_string()))
}

pub(crate) fn map_dev<E: core::fmt::Display>(err: E) -> Error {
    Error::Compute(err.to_string())
}

pub(crate) fn assert_empty_chunk(cs: &MoeCsrIndirectSummary) {
    assert_eq!(cs.active_tile_count, 0);
    assert_eq!(cs.gate_up_grid, [0, 0, 0]);
    assert_eq!(cs.down_grid, [0, 0, 0]);
}

pub(crate) fn vulkan_device() -> Option<Arc<dyn ComputeDevice>> {
    match Context::new() {
        Ok(ctx) => Some(Arc::new(ctx)),
        Err(err) => {
            assert!(
                !require_gpu_env(),
                "FLM_REQUIRE_GPU=1 but Vulkan failed: {err}"
            );
            warn_gpu_skip(DEVICE_NAME_VULKAN, &err.to_string());
            None
        }
    }
}

pub(crate) fn optional_wgpu_device() -> Option<Arc<dyn ComputeDevice>> {
    match WgpuDevice::new() {
        Ok(dev) => Some(Arc::new(dev)),
        Err(err) => {
            eprintln!("[L192.A] WgpuDevice unavailable: {err}");
            None
        }
    }
}

pub(crate) fn rel_l2_vs_f64(got: &[f32], reference: &[f64]) -> f64 {
    assert_eq!(got.len(), reference.len());
    let (mut num, mut den) = (0.0_f64, 0.0_f64);
    for (&g, &r) in got.iter().zip(reference.iter()) {
        assert!(
            g.is_finite() && r.is_finite(),
            "non-finite value: gpu={g} ref={r}"
        );
        let d = f64::from(g) - r;
        num = d.mul_add(d, num);
        den = r.mul_add(r, den);
    }
    if den > 1e-24 {
        (num / den).sqrt()
    } else {
        num.sqrt()
    }
}

pub(crate) fn argmax_idx(vals: &[f32]) -> usize {
    let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
    for (i, &v) in vals.iter().enumerate() {
        if v > bv {
            bv = v;
            bi = i;
        }
    }
    bi
}

fn f32_to_bf16_bits(val: f32) -> u16 {
    let b = val.to_bits();
    ((b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) & 0xFFFF) as u16
}

fn pack_bf16x2(sc: f32, bi: f32) -> u32 {
    u32::from(f32_to_bf16_bits(sc)) | (u32::from(f32_to_bf16_bits(bi)) << 16)
}

fn unpack_bf16x2_f64(w: u32) -> (f64, f64) {
    (
        f64::from(f32::from_bits(w << 16)),
        f64::from(f32::from_bits(w & 0xFFFF_0000)),
    )
}

pub(crate) fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

pub(crate) fn sample_f32_signed(rng: &mut RomuDuoJrRand, amp: f32) -> f32 {
    let [b0, b1, b2, ..] = (rng.next() >> 40).to_le_bytes();
    let lo16 = u16::from_le_bytes([b0, b1]);
    let exact_f32 = f32::from(b2).mul_add(MANTISSA_TOP_BYTE_SCALE, f32::from(lo16));
    (exact_f32 / SIGNED_UNIT_DIVISOR - 1.0) * amp
}

pub(crate) fn random_f32_vec(rng: &mut RomuDuoJrRand, len: usize, amp: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(sample_f32_signed(rng, amp));
    }
    out
}

#[derive(Debug)]
pub(crate) struct StackedAffine4Fixture {
    pub(crate) w_q: Vec<u32>,
    pub(crate) packed_sb: Vec<u32>,
    pub(crate) out_features: usize,
    pub(crate) in_features: usize,
    pub(crate) group_size: usize,
}

impl StackedAffine4Fixture {
    pub(crate) fn generate(rng: &mut RomuDuoJrRand, dims: [usize; 4]) -> Self {
        let [num_experts, out_features, in_features, group_size] = dims;
        let (wpr, gpr, rows) = (
            in_features
                .checked_div(NIBBLES_PER_WORD)
                .expect("non-zero NIBBLES_PER_WORD"),
            in_features
                .checked_div(group_size)
                .expect("non-zero group_size"),
            num_experts * out_features,
        );
        let mut w_q = Vec::with_capacity(rows * wpr);
        for _ in 0..rows * wpr {
            let [w0, w1, w2, w3, ..] = rng.next().to_le_bytes();
            w_q.push(u32::from_le_bytes([w0, w1, w2, w3]));
        }
        let mut packed_sb = Vec::with_capacity(rows * gpr);
        for _ in 0..rows * gpr {
            let sc = 0.015 + sample_f32_signed(rng, 0.01).abs();
            packed_sb.push(pack_bf16x2(sc, -7.5 * sc + sample_f32_signed(rng, 0.02)));
        }
        Self {
            w_q,
            packed_sb,
            out_features,
            in_features,
            group_size,
        }
    }

    pub(crate) fn matvec_f64(&self, expert_id: usize, x_row: &[f64], out: &mut [f64]) {
        let (wpr, gpr) = (
            self.in_features
                .checked_div(NIBBLES_PER_WORD)
                .expect("non-zero NIBBLES_PER_WORD"),
            self.in_features
                .checked_div(self.group_size)
                .expect("non-zero group_size"),
        );
        for (n, dst) in out.iter_mut().enumerate().take(self.out_features) {
            let row = expert_id * self.out_features + n;
            let mut sum = 0.0_f64;
            for wi in 0..wpr {
                let (packed, c0) = (self.w_q[row * wpr + wi], wi * NIBBLES_PER_WORD);
                let g_idx = c0
                    .checked_div(self.group_size)
                    .expect("non-zero group_size");
                let (sc, bi) = unpack_bf16x2_f64(self.packed_sb[row * gpr + g_idx]);
                for nib in 0..NIBBLES_PER_WORD {
                    sum = x_row[c0 + nib].mul_add(
                        f64::from((packed >> (nib * 4)) & NIBBLE_MASK).mul_add(sc, bi),
                        sum,
                    );
                }
            }
            *dst = sum;
        }
    }
}
