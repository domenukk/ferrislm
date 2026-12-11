// verification-level: V5
//! Dedicated GPU vs scalar CPU parity tests for the 6 `L182.B` compute shaders:
//! 1. `gemm_4bit_tiled_m16` (`16 x 64` register-blocked 4-bit GEMM, overwrite & accumulate)
//! 2. `gemm_4bit_tiled_m24` (`24 x 64` register-blocked 4-bit GEMM, overwrite & accumulate)
//! 3. `gemm_4bit_tiled_m48` (`48 x 32` register-blocked 4-bit GEMM, overwrite & accumulate)
//! 4. `ple_geglu_strided` (Gemma-4 / Gemma-3n per-layer embedding strided `GeGLU`)
//! 5. `kv_pack` (`Bf16`, `Fp8E4m3`, and `Q4_0` KV cache packing, direct & indirect `step_words`)
//! 6. `vit_rope_2d` (2D Vision Transformer spatial `RoPE` in both Interleaved and `NeoX` layouts)
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{Arc, OnceLock};

use bytemuck::{Pod, Zeroable};
use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::DType;
use flm_ops::{
    embedded_spirv::resolve_kernel_spec,
    kernels::{
        elementwise::record_ple_geglu_strided_inplace_f32,
        gemm::{
            GEMM_TILED_M16_M, GEMM_TILED_M16_N, GEMM_TILED_M24_M, GEMM_TILED_M24_N,
            GEMM_TILED_M48_M, GEMM_TILED_M48_N, GemmParams,
            get_or_compile_gemm_4bit_tiled_m16_kernel, get_or_compile_gemm_4bit_tiled_m24_kernel,
            get_or_compile_gemm_4bit_tiled_m48_kernel,
        },
        kv_precision::{KvPackMode, PackKvIndirectParams, compile_kv_pack_kernel},
    },
};
use flm_testkit::{
    gpu::{DEVICE_NAME_CPU, TestDevice, devices_under_test},
    tolerance::TOL_CPU_GPU_F32,
};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, ComputeKernel, Dispatch, KernelId, ShaderType,
    TypedBuffer,
};

const SEED_GEMM_M16: u64 = 0x182B_0016_A11C_E001;
const SEED_GEMM_M24: u64 = 0x182B_0024_B0B5_5002;
const SEED_GEMM_M48: u64 = 0x182B_0048_CA5E_1003;
const SEED_PLE_GEGLU: u64 = 0x182B_9E91_D00D_2004;
const SEED_KV_PACK: u64 = 0x182B_4B56_7AC4_3005;
const SEED_VIT_ROPE_2D: u64 = 0x182B_2D70_9E00_4006;

const RNG_MODULO_U16: u64 = 65_535;
const RNG_DIVISOR_F32: f32 = 65_535.0;
const MASK_U32_LOW: u64 = 0xFFFF_FFFF;

const GEMM_ACCUMULATE_FLAG: u32 = 0x8000_0000;
const QUANT_GROUP_ELEMS: usize = 64;
const NIBBLES_PER_U32: usize = 8;
const NIBBLE_BITS: usize = 4;
const NIBBLE_MASK: u32 = 0xF;
const BF16_HI_SHIFT: u32 = 16;

const SUBNORMAL_ADJACENT_POS: f32 = 1.25e-37;
const SUBNORMAL_ADJACENT_NEG: f32 = -2.75e-37;

const PLE_GELU_SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
const PLE_GELU_CUBIC_COEFF: f64 = 0.044_715;
const PLE_GELU_CLAMP_LIMIT: f64 = 10.0;
const PLE_CLAMP_SAT_NEG: f32 = -14.5;
const PLE_CLAMP_SAT_POS: f32 = 14.5;
const TOL_PLE_MAX_ABS: f64 = 2.0e-5;

const KV_PACK_WG_SIZE: u32 = 64;
const Q4_0_SUPERBLOCK_LEN: usize = 64;
const Q4_0_SUBBLOCK_LEN: usize = 32;
const Q4_0_WORDS_PER_SB: usize = 9;
const Q4_0_WORDS_PER_SUB: usize = 4;
const Q4_0_LANES_PER_WORD: usize = 8;
const Q4_0_MAX_INT: f32 = 7.0;
const Q4_0_MIN_INT: f32 = -8.0;
const Q4_0_BIAS: i16 = 8;
const FP8_MAX_MAG: f32 = 448.0;
const FP8_MIN_NORMAL: f32 = 0.015_625;
const FP8_SUBNORMAL_SCALE: f32 = 512.0;
const SENTINEL_GUARD_WORD: u32 = 0xDEAD_BEEF;
const SENTINEL_PREFIX_WORDS: usize = 5;
const SENTINEL_SUFFIX_WORDS: usize = 7;

const VIT_ROPE_2D_KERNEL_ID: KernelId = KernelId::new("vit_rope_2d_general");
const VIT_ROPE_2D_ENTRY: &str = "vit_rope_2d_main";
const VIT_ROPE_2D_WG_SIZE: u32 = 64;
const LAYOUT_INTERLEAVED: u32 = 0;
const LAYOUT_NEOX: u32 = 1;
const ROPE_THETA_STANDARD: f32 = 10_000.0;
const ROPE_THETA_WIDE: f32 = 100_000.0;
const TOL_VIT_ROPE_MAX_ABS: f64 = 2.5e-5;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
struct PackKvDirectParams {
    num_elements: u32,
    out_word_offset: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
struct VitRope2dPushParams {
    num_tokens: u32,
    head_dim: u32,
    half_dim: u32,
    pair_count: u32,
    layout_mode: u32,
    theta: f32,
    pad0: u32,
    pad1: u32,
}

struct SeededRng(RomuDuoJrRand);

impl SeededRng {
    fn new(seed: u64) -> Self {
        Self(RomuDuoJrRand::with_seed(seed))
    }

    fn next_f32(&mut self, min: f32, max: f32) -> f32 {
        let rem = u16::try_from(self.0.next().rem_euclid(RNG_MODULO_U16)).expect("modulo fits u16");
        let unit = f32::from(rem) / RNG_DIVISOR_F32;
        min + (max - min) * unit
    }

    fn fill_f32(&mut self, len: usize, min: f32, max: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.next_f32(min, max));
        }
        out
    }

    fn fill_u32(&mut self, len: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(u32::try_from(self.0.next() & MASK_U32_LOW).expect("masked 32-bit fits u32"));
        }
        out
    }
}

fn gpu_devices() -> &'static [TestDevice] {
    static GPU_DEVICES: OnceLock<Vec<TestDevice>> = OnceLock::new();
    let list = GPU_DEVICES.get_or_init(|| {
        devices_under_test()
            .into_iter()
            .filter(|td| td.name != DEVICE_NAME_CPU)
            .collect()
    });
    assert!(
        !list.is_empty(),
        "At least one real GPU backend must be active for L182.B shader parity tests"
    );
    list
}

fn to_u32(val: usize) -> u32 {
    u32::try_from(val).expect("dimension fits u32")
}

fn upload<T: ShaderType + Send + Sync + 'static>(
    device: &Arc<dyn ComputeDevice>,
    data: &[T],
) -> TypedBuffer<T> {
    TypedBuffer::storage_from(device.as_ref(), data).expect("GPU buffer upload must succeed")
}

fn submit_single_dispatch(
    device: &Arc<dyn ComputeDevice>,
    kernel: &dyn ComputeKernel,
    grid: Dispatch,
    bindings: &[&dyn Binding],
    push_bytes: &[u8],
) {
    let mut cmd = CommandStream::recording(Arc::clone(device)).expect("start CommandStream");
    cmd.dispatch_with(kernel, grid, bindings, push_bytes)
        .expect("record compute dispatch");
    cmd.submit_and_wait().expect("submit and wait GPU dispatch");
}

fn inject_edge_floats(values: &mut [f32]) {
    if let Some(v0) = values.get_mut(0) {
        *v0 = SUBNORMAL_ADJACENT_POS;
    }
    if let Some(v1) = values.get_mut(1) {
        *v1 = SUBNORMAL_ADJACENT_NEG;
    }
    if let Some(v2) = values.get_mut(2) {
        *v2 = 0.0;
    }
}

fn scalar_gemm_4bit_ref_f64(
    a: &[f32],
    (w_q, scales, biases): (&[u32], &[f32], &[f32]),
    (m, n, k): (usize, usize, usize),
    init_c: Option<&[f32]>,
) -> Vec<f64> {
    let words_per_row = k.div_euclid(NIBBLES_PER_U32);
    let groups_per_row = k.div_euclid(QUANT_GROUP_ELEMS);
    let mut out = vec![0.0_f64; m * n];
    for row in 0..m {
        let a_row = &a[row * k..(row + 1) * k];
        for col in 0..n {
            let mut sum = 0.0_f64;
            for kk in 0..k {
                let word = w_q[col * words_per_row + kk.div_euclid(NIBBLES_PER_U32)];
                let shift = kk.rem_euclid(NIBBLES_PER_U32) * NIBBLE_BITS;
                let nib = u8::try_from((word >> shift) & NIBBLE_MASK).expect("4-bit nibble");
                let grp = col * groups_per_row + kk.div_euclid(QUANT_GROUP_ELEMS);
                let w_val = scales[grp] * f32::from(nib) + biases[grp];
                sum += f64::from(a_row[kk]) * f64::from(w_val);
            }
            if let Some(prev) = init_c {
                sum += f64::from(prev[row * n + col]);
            }
            out[row * n + col] = sum;
        }
    }
    out
}

fn errors_vs_f64(actual: &[f32], expected: &[f64]) -> (f64, f64) {
    assert_eq!(actual.len(), expected.len());
    let (max_abs, diff_sq, norm_sq) = actual.iter().zip(expected).fold(
        (0.0_f64, 0.0_f64, 0.0_f64),
        |(m_acc, d_acc, n_acc), (&a, &r)| {
            assert!(a.is_finite(), "GPU output contains non-finite value {a}");
            let d = (f64::from(a) - r).abs();
            (m_acc.max(d), d.mul_add(d, d_acc), r.mul_add(r, n_acc))
        },
    );
    (max_abs, (diff_sq / norm_sq.max(f64::MIN_POSITIVE)).sqrt())
}

fn verify_tiled_gemm_variant(
    label: &str,
    device_name: &str,
    device: &Arc<dyn ComputeDevice>,
    kernel: &dyn ComputeKernel,
    (tile_m, tile_n): (u32, u32),
    shapes: &[(usize, usize, usize)],
    seed: u64,
) {
    let mut rng = SeededRng::new(seed);
    for &(m, n, k) in shapes {
        let mut a = rng.fill_f32(m * k, -1.75, 1.75);
        inject_edge_floats(&mut a);
        let w_q = rng.fill_u32((n * k).div_euclid(NIBBLES_PER_U32));
        let group_count = (n * k).div_euclid(QUANT_GROUP_ELEMS);
        let raw_scales = rng.fill_f32(group_count, -0.08, 0.08);
        let raw_biases = rng.fill_f32(group_count, -0.35, 0.35);
        let scales: Vec<f32> = raw_scales
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_f32())
            .collect();
        let biases: Vec<f32> = raw_biases
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_f32())
            .collect();
        let packed_sb: Vec<u32> = scales
            .iter()
            .zip(&biases)
            .map(|(&s, &b)| {
                u32::from(half::bf16::from_f32(s).to_bits())
                    | (u32::from(half::bf16::from_f32(b).to_bits()) << BF16_HI_SHIFT)
            })
            .collect();

        let a_buf = upload(device, &a);
        let w_buf = upload(device, &w_q);
        let sb_buf = upload(device, &packed_sb);
        let grid = Dispatch::xy(to_u32(n).div_ceil(tile_n), to_u32(m).div_ceil(tile_m));

        let expected_overwrite =
            scalar_gemm_4bit_ref_f64(&a, (&w_q, &scales, &biases), (m, n, k), None);
        let init_garbage = rng.fill_f32(m * n, 50.0, 100.0);
        let out_overwrite = upload(device, &init_garbage);
        let params_overwrite = GemmParams {
            m: to_u32(m),
            n: to_u32(n),
            k: to_u32(k),
        };
        submit_single_dispatch(
            device,
            kernel,
            grid,
            &[&a_buf, &w_buf, &sb_buf, &out_overwrite],
            bytemuck::bytes_of(&params_overwrite),
        );
        let got_overwrite = out_overwrite.read().expect("read overwrite output");
        let (_, err_overwrite) = errors_vs_f64(&got_overwrite, &expected_overwrite);
        assert!(
            err_overwrite < TOL_CPU_GPU_F32,
            "[{device_name}] {label} overwrite (m={m}, n={n}, k={k}) rel_l2={err_overwrite:.3e} >= {TOL_CPU_GPU_F32:.3e}"
        );

        let init_accum = rng.fill_f32(m * n, -1.25, 1.25);
        let expected_accum =
            scalar_gemm_4bit_ref_f64(&a, (&w_q, &scales, &biases), (m, n, k), Some(&init_accum));
        let out_accum = upload(device, &init_accum);
        let params_accum = GemmParams {
            m: to_u32(m),
            n: to_u32(n) | GEMM_ACCUMULATE_FLAG,
            k: to_u32(k),
        };
        submit_single_dispatch(
            device,
            kernel,
            grid,
            &[&a_buf, &w_buf, &sb_buf, &out_accum],
            bytemuck::bytes_of(&params_accum),
        );
        let got_accum = out_accum.read().expect("read accumulate output");
        let (_, err_accum) = errors_vs_f64(&got_accum, &expected_accum);
        assert!(
            err_accum < TOL_CPU_GPU_F32,
            "[{device_name}] {label} accumulate (m={m}, n={n}, k={k}) rel_l2={err_accum:.3e} >= {TOL_CPU_GPU_F32:.3e}"
        );
    }
}

#[test]
fn gemm_4bit_tiled_m16_matches_scalar_cpu_reference() {
    const SHAPES_M16: [(usize, usize, usize); 4] =
        [(1, 64, 64), (11, 93, 192), (16, 130, 320), (19, 77, 128)];
    for TestDevice { name, device } in gpu_devices() {
        let kernel = get_or_compile_gemm_4bit_tiled_m16_kernel(device, DType::F32)
            .expect("compile gemm_4bit_tiled_m16");
        verify_tiled_gemm_variant(
            "gemm_4bit_tiled_m16",
            name,
            device,
            kernel.as_ref(),
            (GEMM_TILED_M16_M, GEMM_TILED_M16_N),
            &SHAPES_M16,
            SEED_GEMM_M16,
        );
    }
}

#[test]
fn gemm_4bit_tiled_m24_matches_scalar_cpu_reference() {
    const SHAPES_M24: [(usize, usize, usize); 4] =
        [(17, 64, 64), (23, 101, 192), (24, 160, 384), (29, 85, 128)];
    for TestDevice { name, device } in gpu_devices() {
        let kernel = get_or_compile_gemm_4bit_tiled_m24_kernel(device, DType::F32)
            .expect("compile gemm_4bit_tiled_m24");
        verify_tiled_gemm_variant(
            "gemm_4bit_tiled_m24",
            name,
            device,
            kernel.as_ref(),
            (GEMM_TILED_M24_M, GEMM_TILED_M24_N),
            &SHAPES_M24,
            SEED_GEMM_M24,
        );
    }
}

#[test]
fn gemm_4bit_tiled_m48_matches_scalar_cpu_reference() {
    const SHAPES_M48: [(usize, usize, usize); 4] =
        [(33, 32, 64), (47, 71, 192), (48, 100, 320), (53, 55, 128)];
    for TestDevice { name, device } in gpu_devices() {
        let kernel = get_or_compile_gemm_4bit_tiled_m48_kernel(device, DType::F32)
            .expect("compile gemm_4bit_tiled_m48");
        verify_tiled_gemm_variant(
            "gemm_4bit_tiled_m48",
            name,
            device,
            kernel.as_ref(),
            (GEMM_TILED_M48_M, GEMM_TILED_M48_N),
            &SHAPES_M48,
            SEED_GEMM_M48,
        );
    }
}

fn scalar_ple_geglu_strided_ref_f64(
    gate: &[f32],
    ple_proj: &[f32],
    (num_tokens, ple_dim, num_layers, layer_idx): (usize, usize, usize, usize),
) -> Vec<f64> {
    let mut out = vec![0.0_f64; num_tokens * ple_dim];
    for tok in 0..num_tokens {
        for col in 0..ple_dim {
            let idx = tok * ple_dim + col;
            let ple_idx = (tok * num_layers + layer_idx) * ple_dim + col;
            let g = f64::from(gate[idx]);
            let inner = PLE_GELU_SQRT_2_OVER_PI * (g + PLE_GELU_CUBIC_COEFF * g * g * g);
            let cx = inner.clamp(-PLE_GELU_CLAMP_LIMIT, PLE_GELU_CLAMP_LIMIT);
            let exp2x = (2.0 * cx).exp();
            let gelu_g = 0.5 * g * (1.0 + (exp2x - 1.0) / (exp2x + 1.0));
            out[idx] = gelu_g * f64::from(ple_proj[ple_idx]);
        }
    }
    out
}

#[test]
fn ple_geglu_strided_matches_scalar_cpu_reference() {
    const PLE_CASES: [(usize, usize, usize); 3] = [(1, 13, 4), (7, 77, 5), (19, 259, 6)];
    for TestDevice { name, device } in gpu_devices() {
        let mut rng = SeededRng::new(SEED_PLE_GEGLU);
        for (num_tokens, ple_dim, num_layers) in PLE_CASES {
            for layer_idx in [0, num_layers.div_euclid(2), num_layers - 1] {
                let mut gate = rng.fill_f32(num_tokens * ple_dim, -4.0, 4.0);
                inject_edge_floats(&mut gate);
                if gate.len() >= 6 {
                    gate[4] = PLE_CLAMP_SAT_NEG;
                    gate[5] = PLE_CLAMP_SAT_POS;
                }
                let ple_proj = rng.fill_f32(num_tokens * num_layers * ple_dim, -2.5, 2.5);
                let expected = scalar_ple_geglu_strided_ref_f64(
                    &gate,
                    &ple_proj,
                    (num_tokens, ple_dim, num_layers, layer_idx),
                );

                let gate_buf = upload(device, &gate);
                let ple_buf = upload(device, &ple_proj);
                let mut cmd = CommandStream::recording(Arc::clone(device)).expect("record stream");
                record_ple_geglu_strided_inplace_f32(
                    &mut cmd,
                    &gate_buf,
                    &ple_buf,
                    (num_tokens, ple_dim, num_layers, layer_idx),
                )
                .expect("record ple_geglu_strided");
                cmd.submit_and_wait().expect("submit ple_geglu_strided");

                let actual = gate_buf.read().expect("read ple_geglu_strided output");
                let (abs_err, l2_err) = errors_vs_f64(&actual, &expected);
                assert!(
                    abs_err <= TOL_PLE_MAX_ABS && l2_err <= TOL_CPU_GPU_F32,
                    "[{name}] ple_geglu_strided (tokens={num_tokens}, dim={ple_dim}, layers={num_layers}, layer={layer_idx}) max_abs={abs_err:.3e}, rel_l2={l2_err:.3e}"
                );
            }
        }
    }
}

fn pack_bf16_pair_u32_ref(v0: f32, v1: f32) -> u32 {
    u32::from(half::bf16::from_f32(v0).to_bits())
        | (u32::from(half::bf16::from_f32(v1).to_bits()) << BF16_HI_SHIFT)
}

fn nearest_u8_code(rounded_val: f32, max_code: u8) -> u32 {
    let clamped = rounded_val.clamp(0.0, f32::from(max_code));
    let mut best = 0_u8;
    let mut best_diff = f32::INFINITY;
    for cand in 0..=max_code {
        let diff = (clamped - f32::from(cand)).abs();
        if diff < best_diff {
            best_diff = diff;
            best = cand;
        }
    }
    u32::from(best)
}

fn f32_to_fp8_e4m3_byte_ref(val: f32) -> u32 {
    let bits = val.to_bits();
    let sign_bit = ((bits >> 31) & 1) << 7;
    let mag = val.abs();
    if mag == 0.0 || !val.is_finite() {
        return 0;
    }
    let clamped_mag = mag.min(FP8_MAX_MAG);
    if clamped_mag < FP8_MIN_NORMAL {
        let sub = (clamped_mag * FP8_SUBNORMAL_SCALE).round_ties_even();
        let m = nearest_u8_code(sub, 7);
        return if m == 0 { 0 } else { sign_bit | m };
    }
    let mag_bits = clamped_mag.to_bits();
    let exp_u8 = u8::try_from((mag_bits >> 23) & 0xFF).expect("8-bit exponent");
    let f32_exp = i16::from(exp_u8) - 127;
    let biased = (f32_exp + 7).clamp(1, 15);
    let biased_u8 = u8::try_from(biased).expect("biased exponent in 1..=15");
    let scale_exp = u32::from(biased_u8) + 120;
    let scale = f32::from_bits(scale_exp << 23);
    let norm_mant = ((clamped_mag / scale) - 1.0) * 8.0;
    let mut m = nearest_u8_code(norm_mant.round_ties_even(), 8);
    let mut e = u32::from(biased_u8);
    if m == 8 {
        if e < 15 {
            e += 1;
            m = 0;
        } else {
            m = 6;
        }
    }
    if e == 15 && m >= 7 {
        m = 6;
    }
    sign_bit | (e << 3) | (m & 7)
}

fn fp8_e4m3_byte_to_f32(code: u32) -> f32 {
    let sign = if (code & 0x80) != 0 {
        -1.0_f32
    } else {
        1.0_f32
    };
    let e = (code >> 3) & 0xF;
    let m_u8 = u8::try_from(code & 0x7).expect("3-bit mantissa");
    if e == 0 {
        return if m_u8 == 0 {
            0.0
        } else {
            sign * f32::from(m_u8) * (1.0 / FP8_SUBNORMAL_SCALE)
        };
    }
    let scale = f32::from_bits((e + 120) << 23);
    sign * scale * (1.0 + f32::from(m_u8) * 0.125)
}

fn round_ties_away_nibble(scaled: f32) -> u32 {
    let rounded = if scaled >= 0.0 {
        (scaled + 0.5).floor()
    } else {
        (scaled - 0.5).ceil()
    };
    let clamped = rounded.clamp(Q4_0_MIN_INT, Q4_0_MAX_INT);
    let mut best_nib = 0_u8;
    let mut best_diff = f32::INFINITY;
    for nib in 0_u8..16_u8 {
        let q_val = i16::from(nib) - Q4_0_BIAS;
        let diff = (clamped - f32::from(q_val)).abs();
        if diff < best_diff {
            best_diff = diff;
            best_nib = nib;
        }
    }
    u32::from(best_nib)
}

fn scalar_kv_pack_words_ref(mode: KvPackMode, input: &[f32]) -> Vec<u32> {
    let n = input.len();
    match mode {
        KvPackMode::Bf16 => {
            let total_words = n.div_ceil(2);
            (0..total_words)
                .map(|w| {
                    let v0 = input[2 * w];
                    let v1 = match input.get(2 * w + 1) {
                        Some(&val) => val,
                        None => 0.0,
                    };
                    pack_bf16_pair_u32_ref(v0, v1)
                })
                .collect()
        }
        KvPackMode::Fp8E4m3 => {
            let total_words = n.div_ceil(4);
            (0..total_words)
                .map(|w| {
                    let mut word = 0_u32;
                    for b in 0..4 {
                        let v = match input.get(4 * w + b) {
                            Some(&val) => val,
                            None => 0.0,
                        };
                        word |= f32_to_fp8_e4m3_byte_ref(v) << (b * 8);
                    }
                    word
                })
                .collect()
        }
        KvPackMode::Q4_0 => {
            let total_sbs = n.div_ceil(Q4_0_SUPERBLOCK_LEN);
            let mut out = vec![0_u32; total_sbs * Q4_0_WORDS_PER_SB];
            for sb in 0..total_sbs {
                let elem_base = sb * Q4_0_SUPERBLOCK_LEN;
                let mut max0 = 0.0_f32;
                let mut max1 = 0.0_f32;
                for i in 0..Q4_0_SUBBLOCK_LEN {
                    if let Some(&v0) = input.get(elem_base + i) {
                        max0 = max0.max(v0.abs());
                    }
                    if let Some(&v1) = input.get(elem_base + Q4_0_SUBBLOCK_LEN + i) {
                        max1 = max1.max(v1.abs());
                    }
                }
                let raw_d0 = if max0 > 0.0 { max0 / Q4_0_MAX_INT } else { 0.0 };
                let raw_d1 = if max1 > 0.0 { max1 / Q4_0_MAX_INT } else { 0.0 };
                let scales_word = pack_bf16_pair_u32_ref(raw_d0, raw_d1);
                let d0 = f32::from_bits((scales_word & 0xFFFF) << 16);
                let d1 = f32::from_bits(scales_word & 0xFFFF_0000);
                let out_base = sb * Q4_0_WORDS_PER_SB;
                out[out_base] = scales_word;

                for sub in 0..2 {
                    let d_val = if sub == 1 { d1 } else { d0 };
                    let inv = if d_val > 0.0 { 1.0 / d_val } else { 0.0 };
                    let sub_elem = elem_base + sub * Q4_0_SUBBLOCK_LEN;
                    let sub_word = out_base + 1 + sub * Q4_0_WORDS_PER_SUB;
                    for w in 0..Q4_0_WORDS_PER_SUB {
                        let mut packed = 0_u32;
                        for lane in 0..Q4_0_LANES_PER_WORD {
                            let v = match input.get(sub_elem + w * Q4_0_LANES_PER_WORD + lane) {
                                Some(&val) => val,
                                None => 0.0,
                            };
                            let nib = round_ties_away_nibble(v * inv);
                            packed |= nib << (lane * 4);
                        }
                        out[sub_word + w] = packed;
                    }
                }
            }
            out
        }
    }
}

fn assert_kv_packed_slice_matches(
    backend: &str,
    mode: KvPackMode,
    actual: &[u32],
    expected: &[u32],
    num_elements: usize,
) {
    assert_eq!(actual.len(), expected.len());
    match mode {
        KvPackMode::Bf16 => {
            assert_eq!(
                actual, expected,
                "[{backend}] kv_pack Bf16 words must match IEEE RNE scalar reference bit-for-bit (len={num_elements})"
            );
        }
        KvPackMode::Fp8E4m3 => {
            for (w_idx, (&got_w, &exp_w)) in actual.iter().zip(expected).enumerate() {
                for b in 0..4 {
                    let got_code = (got_w >> (b * 8)) & 0xFF;
                    let exp_code = (exp_w >> (b * 8)) & 0xFF;
                    if got_code != exp_code {
                        let got_f = fp8_e4m3_byte_to_f32(got_code);
                        let exp_f = fp8_e4m3_byte_to_f32(exp_code);
                        let ulp = got_code.abs_diff(exp_code);
                        assert!(
                            ulp <= 1
                                && (got_f - exp_f).abs() <= exp_f.abs().max(FP8_MIN_NORMAL) * 0.13,
                            "[{backend}] kv_pack Fp8E4m3 mismatch at word {w_idx} byte {b}: got {got_code:#04x} ({got_f}) vs {exp_code:#04x} ({exp_f})"
                        );
                    }
                }
            }
        }
        KvPackMode::Q4_0 => {
            for (sb, (got_sb, exp_sb)) in actual
                .as_chunks::<Q4_0_WORDS_PER_SB>()
                .0
                .iter()
                .zip(expected.as_chunks::<Q4_0_WORDS_PER_SB>().0.iter())
                .enumerate()
            {
                assert_eq!(
                    got_sb[0], exp_sb[0],
                    "[{backend}] kv_pack Q4_0 superblock {sb} bf16 scales word mismatch"
                );
                for w in 1..Q4_0_WORDS_PER_SB {
                    for lane in 0..Q4_0_LANES_PER_WORD {
                        let got_nib = (got_sb[w] >> (lane * 4)) & 0xF;
                        let exp_nib = (exp_sb[w] >> (lane * 4)) & 0xF;
                        assert!(
                            got_nib.abs_diff(exp_nib) <= 1,
                            "[{backend}] kv_pack Q4_0 superblock {sb} word {w} lane {lane}: got {got_nib} vs {exp_nib}"
                        );
                    }
                }
            }
        }
    }
}

fn dispatch_grid_for_kv_pack(mode: KvPackMode, num_elements: usize) -> Dispatch {
    let work_items = match mode {
        KvPackMode::Bf16 => num_elements.div_ceil(2),
        KvPackMode::Fp8E4m3 => num_elements.div_ceil(4),
        KvPackMode::Q4_0 => num_elements.div_ceil(Q4_0_SUPERBLOCK_LEN),
    };
    Dispatch::x(to_u32(work_items).div_ceil(KV_PACK_WG_SIZE))
}

#[test]
fn kv_pack_direct_and_indirect_matches_scalar_cpu_reference() {
    const ELEMENT_LENGTHS: [usize; 5] = [1, 19, 67, 133, 263];
    for TestDevice { name, device } in gpu_devices() {
        let mut rng = SeededRng::new(SEED_KV_PACK);
        for mode in [KvPackMode::Bf16, KvPackMode::Fp8E4m3, KvPackMode::Q4_0] {
            let direct_kernel = compile_kv_pack_kernel(device.as_ref(), mode, false)
                .expect("compile direct kv_pack");
            let indirect_kernel = compile_kv_pack_kernel(device.as_ref(), mode, true)
                .expect("compile indirect kv_pack");

            for num_elems in ELEMENT_LENGTHS {
                let mut src = rng.fill_f32(num_elems, -12.0, 12.0);
                inject_edge_floats(&mut src);
                if src.len() >= 6 {
                    src[3] = 0.006;
                    src[4] = -512.0;
                    src[5] = 512.0;
                }
                let expected_words = scalar_kv_pack_words_ref(mode, &src);
                let words_per_tok = mode.words_per_token(num_elems);
                assert_eq!(expected_words.len(), words_per_tok);

                let in_buf = upload(device, &src);
                let grid = dispatch_grid_for_kv_pack(mode, num_elems);

                let total_direct = SENTINEL_PREFIX_WORDS + words_per_tok + SENTINEL_SUFFIX_WORDS;
                let out_direct = upload(device, &vec![SENTINEL_GUARD_WORD; total_direct]);
                let direct_params = PackKvDirectParams {
                    num_elements: to_u32(num_elems),
                    out_word_offset: to_u32(SENTINEL_PREFIX_WORDS),
                };
                submit_single_dispatch(
                    device,
                    direct_kernel.as_ref(),
                    grid,
                    &[&in_buf, &out_direct],
                    bytemuck::bytes_of(&direct_params),
                );
                let got_direct = out_direct.read().expect("read direct kv_pack");
                assert!(
                    got_direct[..SENTINEL_PREFIX_WORDS]
                        .iter()
                        .all(|&w| w == SENTINEL_GUARD_WORD)
                        && got_direct[SENTINEL_PREFIX_WORDS + words_per_tok..]
                            .iter()
                            .all(|&w| w == SENTINEL_GUARD_WORD),
                    "[{name}] direct kv_pack ({mode:?}, n={num_elems}) overwrote guard words"
                );
                assert_kv_packed_slice_matches(
                    name,
                    mode,
                    &got_direct[SENTINEL_PREFIX_WORDS..SENTINEL_PREFIX_WORDS + words_per_tok],
                    &expected_words,
                    num_elems,
                );

                let cap_tokens = 7_usize;
                let cur_pos = 19_u32;
                let cur_pos_usize = usize::try_from(cur_pos).expect("cur_pos fits usize");
                let expected_slot = cur_pos_usize.rem_euclid(cap_tokens);
                let write_off = SENTINEL_PREFIX_WORDS + expected_slot * words_per_tok;
                let total_indirect =
                    SENTINEL_PREFIX_WORDS + cap_tokens * words_per_tok + SENTINEL_SUFFIX_WORDS;
                let out_indirect = upload(device, &vec![SENTINEL_GUARD_WORD; total_indirect]);
                let step_words = upload(device, &[cur_pos, cur_pos + 1, 0, 0]);
                let indirect_params = PackKvIndirectParams {
                    num_elements: to_u32(num_elems),
                    base_word_offset: to_u32(SENTINEL_PREFIX_WORDS),
                    cap_tokens: to_u32(cap_tokens),
                    words_per_token: to_u32(words_per_tok),
                };
                submit_single_dispatch(
                    device,
                    indirect_kernel.as_ref(),
                    grid,
                    &[&in_buf, &out_indirect, &step_words],
                    bytemuck::bytes_of(&indirect_params),
                );
                let got_indirect = out_indirect.read().expect("read indirect kv_pack");
                assert!(
                    got_indirect[..write_off]
                        .iter()
                        .all(|&w| w == SENTINEL_GUARD_WORD)
                        && got_indirect[write_off + words_per_tok..]
                            .iter()
                            .all(|&w| w == SENTINEL_GUARD_WORD),
                    "[{name}] indirect kv_pack ({mode:?}, n={num_elems}) wrote outside wrapped slot {expected_slot}"
                );
                assert_kv_packed_slice_matches(
                    name,
                    mode,
                    &got_indirect[write_off..write_off + words_per_tok],
                    &expected_words,
                    num_elems,
                );
            }
        }
    }
}

fn scalar_vit_rope_2d_ref_f64(
    input: &[f32],
    coords: &[u32],
    (num_tokens, head_dim, layout_mode, theta): (usize, usize, u32, f32),
) -> Vec<f64> {
    let half_dim = head_dim.div_euclid(2);
    let pair_count = half_dim.div_euclid(2);
    let mut out: Vec<f64> = input.iter().map(|&v| f64::from(v)).collect();
    for tok in 0..num_tokens {
        let row_base = tok * head_dim;
        let pos_y = f64::from(coords[2 * tok]);
        let pos_x = f64::from(coords[2 * tok + 1]);
        for pair in 0..pair_count {
            let exponent = f64::from(to_u32(2 * pair)) / f64::from(to_u32(half_dim));
            let freq = 1.0 / f64::from(theta).powf(exponent);
            let (sin_y, cos_y) = (pos_y * freq).sin_cos();
            let (sin_x, cos_x) = (pos_x * freq).sin_cos();
            let (y_i0, y_i1, x_i0, x_i1) = if layout_mode == LAYOUT_NEOX {
                (
                    row_base + pair,
                    row_base + pair + pair_count,
                    row_base + half_dim + pair,
                    row_base + half_dim + pair + pair_count,
                )
            } else {
                (
                    row_base + 2 * pair,
                    row_base + 2 * pair + 1,
                    row_base + half_dim + 2 * pair,
                    row_base + half_dim + 2 * pair + 1,
                )
            };
            let vy0 = out[y_i0];
            let vy1 = out[y_i1];
            out[y_i0] = vy0 * cos_y - vy1 * sin_y;
            out[y_i1] = vy0 * sin_y + vy1 * cos_y;

            let vx0 = out[x_i0];
            let vx1 = out[x_i1];
            out[x_i0] = vx0 * cos_x - vx1 * sin_x;
            out[x_i1] = vx0 * sin_x + vx1 * cos_x;
        }
    }
    out
}

#[test]
fn vit_rope_2d_interleaved_and_neox_matches_scalar_cpu_reference() {
    const VIT_SHAPES: [(usize, usize, f32); 4] = [
        (1, 12, ROPE_THETA_STANDARD),
        (13, 28, ROPE_THETA_STANDARD),
        (67, 64, ROPE_THETA_WIDE),
        (23, 80, ROPE_THETA_STANDARD),
    ];
    for TestDevice { name, device } in gpu_devices() {
        let tpl = flm_ops::shader::vit_rope_2d::Params::builder()
            .scalar(flm_ops::shader::vit_rope_2d::Scalar::F32)
            .workgroup_size(VIT_ROPE_2D_WG_SIZE)
            .build()
            .template();
        let spec = resolve_kernel_spec(
            device.as_ref(),
            VIT_ROPE_2D_KERNEL_ID,
            VIT_ROPE_2D_ENTRY,
            Some(&tpl),
            None,
        );
        let kernel = device.compile(&spec).expect("compile vit_rope_2d_general");

        let mut rng = SeededRng::new(SEED_VIT_ROPE_2D);
        for (num_tokens, head_dim, theta) in VIT_SHAPES {
            let half_dim = head_dim.div_euclid(2);
            let pair_count = half_dim.div_euclid(2);
            let mut coords = Vec::with_capacity(num_tokens * 2);
            for tok in 0..num_tokens {
                coords.push(to_u32((tok * 7 + 3).rem_euclid(59)));
                coords.push(to_u32((tok * 11 + 5).rem_euclid(61)));
            }
            if coords.len() >= 2 {
                coords[0] = 0;
                coords[1] = 0;
            }
            let coords_buf = upload(device, &coords);

            for layout_mode in [LAYOUT_INTERLEAVED, LAYOUT_NEOX] {
                let mut init_qk = rng.fill_f32(num_tokens * head_dim, -3.0, 3.0);
                inject_edge_floats(&mut init_qk);
                let expected = scalar_vit_rope_2d_ref_f64(
                    &init_qk,
                    &coords,
                    (num_tokens, head_dim, layout_mode, theta),
                );

                let qk_buf = upload(device, &init_qk);
                let total_items = to_u32(num_tokens * pair_count);
                let params = VitRope2dPushParams {
                    num_tokens: to_u32(num_tokens),
                    head_dim: to_u32(head_dim),
                    half_dim: to_u32(half_dim),
                    pair_count: to_u32(pair_count),
                    layout_mode,
                    theta,
                    pad0: 0,
                    pad1: 0,
                };
                submit_single_dispatch(
                    device,
                    kernel.as_ref(),
                    Dispatch::x(total_items.div_ceil(VIT_ROPE_2D_WG_SIZE)),
                    &[&qk_buf, &coords_buf],
                    bytemuck::bytes_of(&params),
                );

                let actual = qk_buf.read().expect("read vit_rope_2d output");
                let (abs_err, l2_err) = errors_vs_f64(&actual, &expected);
                assert!(
                    abs_err <= TOL_VIT_ROPE_MAX_ABS && l2_err <= TOL_CPU_GPU_F32,
                    "[{name}] vit_rope_2d (tokens={num_tokens}, head_dim={head_dim}, layout={layout_mode}) max_abs={abs_err:.3e}, rel_l2={l2_err:.3e}"
                );
            }
        }
    }
}
