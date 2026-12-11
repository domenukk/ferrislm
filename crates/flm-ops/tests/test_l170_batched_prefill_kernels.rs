// verification-level: V5
//! GPU/CPU parity of the batched-prefill kernels (`L170.B.2`) at model-sized shapes.
//!
//! - `gemm_4bit_tiled` (register-blocked 4-bit GEMM) against an exact `f64` product, including
//!   tiles ragged in M and N and long reductions.
//! - `kda_chunk_rows` (register-resident gated delta scan) against [`kda_chunk_cpu`]: outputs and
//!   the advanced state, for full and partial head geometries.
//! - `gqa_prefill_chunk` (causal attention of a chunk over the cached history) against
//!   [`gqa_prefill_cpu`] over the whole history, with and without a sliding window, and its
//!   packed-cache variants over `Bf16` / `Fp8E4m3` caches against the same reference on the values
//!   those caches decode to.
//! - `gqa_decode` dispatched one workgroup per query head (the decode path for heads wider than
//!   the grouped kernel covers) and per KV head group, against [`gqa_decode_cpu`].
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{Arc, OnceLock};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::DType;
use flm_ops::{
    kernels::{
        attention_gqa::{
            GQA_HEAD_GROUP_FLAG, GqaParams, get_or_compile_gqa_prefill_chunk_kernel,
            gqa_decode_cpu, gqa_prefill_cpu,
        },
        gemm::{GEMM_TILED_M, GEMM_TILED_N, GemmParams, get_or_compile_gemm_4bit_tiled_kernel},
        kda::{
            KDA_CHUNK_ROWS_PER_WORKGROUP, KdaChunkInputs, KdaParams,
            get_or_compile_kda_chunk_rows_kernel, kda_chunk_cpu, kda_chunk_rows_supports,
        },
        kv_precision::{
            GqaKvQuantParams, get_or_compile_gqa_prefill_chunk_packed_kernel, pack_kv_bf16_words,
            pack_kv_fp8_e4m3_words, quantize_kv_bf16_f32, quantize_kv_fp8_e4m3_f32,
        },
    },
    registry::KernelRegistry,
};
use flm_testkit::{
    gpu::{DEVICE_NAME_CPU, TestDevice, devices_under_test},
    tolerance::{TOL_CPU_GPU_F32, rel_l2},
};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, Dispatch, TypedBuffer, layout::ShaderType,
};

/// Deterministic uniform values in `[min, max)`.
struct Uniform(RomuDuoJrRand);

impl Uniform {
    fn new(seed: u64) -> Self {
        Self(RomuDuoJrRand::with_seed(seed))
    }

    fn next(&mut self, min: f32, max: f32) -> f32 {
        let rem = u16::try_from(self.0.next() % 65_535).expect("modulo 65_535 fits in u16");
        let unit = f32::from(rem) / 65_535.0;
        min + (max - min) * unit
    }

    fn fill(&mut self, len: usize, min: f32, max: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.next(min, max));
        }
        out
    }

    fn words(&mut self, len: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(
                u32::try_from(self.0.next() & 0xFFFF_FFFF)
                    .expect("masked 32-bit value fits in u32"),
            );
        }
        out
    }
}

fn gpu_devices() -> &'static [TestDevice] {
    static GPU_DEVICES: OnceLock<Vec<TestDevice>> = OnceLock::new();
    GPU_DEVICES.get_or_init(|| {
        devices_under_test()
            .into_iter()
            .filter(|td| td.name != DEVICE_NAME_CPU)
            .collect()
    })
}

fn upload<T: ShaderType + Send + Sync + 'static>(
    device: &Arc<dyn ComputeDevice>,
    data: &[T],
) -> TypedBuffer<T> {
    TypedBuffer::storage_from(device.as_ref(), data).expect("upload must succeed")
}

fn dispatch(
    device: &Arc<dyn ComputeDevice>,
    kernel: &dyn gpu_compute::ComputeKernel,
    grid: Dispatch,
    bindings: &[&dyn Binding],
    push: &[u8],
) {
    let mut cmd = CommandStream::recording(Arc::clone(device)).expect("recording must start");
    cmd.dispatch_with(kernel, grid, bindings, push)
        .expect("dispatch must record");
    cmd.submit_and_wait().expect("submission must complete");
}

fn to_u32(value: usize) -> u32 {
    u32::try_from(value).expect("test dimension fits u32")
}

/// Exact `out = a · Wᵀ` for affine 4-bit `W` (`scale * q + bias` per 64-element group, as the
/// shaders dequantize), accumulated in `f64`. (`flm_ops::kernels::gemm::gemm_cpu` is not exact at
/// model sizes: it quantizes the activations to `q8_1` for large matrices.)
fn gemm_reference(
    a: &[f32],
    (w_q, scales, biases): (&[u32], &[f32], &[f32]),
    (m, n, k): (usize, usize, usize),
) -> Vec<f64> {
    let words_per_row = k.div_euclid(8);
    let groups_per_row = k.div_euclid(64);
    let dequant = |row: usize, col: usize| {
        let word = w_q[row * words_per_row + col.div_euclid(8)];
        let nibble = (word >> (4 * col.rem_euclid(8))) & 0xF;
        let group = row * groups_per_row + col.div_euclid(64);
        scales[group] * f32::from(u8::try_from(nibble).expect("nibble fits u8")) + biases[group]
    };
    let weights: Vec<f32> = (0..n * k)
        .map(|i| dequant(i.div_euclid(k), i.rem_euclid(k)))
        .collect();
    let mut out = vec![0.0_f64; m * n];
    for (row, out_row) in out.chunks_exact_mut(n).enumerate() {
        let a_row = &a[row * k..(row + 1) * k];
        for (col, out_val) in out_row.iter_mut().enumerate() {
            let w_row = &weights[col * k..(col + 1) * k];
            *out_val = a_row
                .iter()
                .zip(w_row)
                .map(|(&x, &w)| f64::from(x) * f64::from(w))
                .sum();
        }
    }
    out
}

/// Relative L2 error of `actual` against the `f64` `reference`.
fn rel_l2_f64(actual: &[f32], reference: &[f64]) -> f64 {
    assert_eq!(actual.len(), reference.len(), "length mismatch");
    let (diff, norm) =
        actual
            .iter()
            .zip(reference)
            .fold((0.0_f64, 0.0_f64), |(diff, norm), (&a, &r)| {
                let d = f64::from(a) - r;
                (d.mul_add(d, diff), r.mul_add(r, norm))
            });
    (diff / norm.max(f64::MIN_POSITIVE)).sqrt()
}

#[test]
fn gemm_4bit_tiled_matches_exact_reference() {
    for TestDevice {
        name: backend,
        device,
    } in gpu_devices()
    {
        let kernel =
            get_or_compile_gemm_4bit_tiled_kernel(device, DType::F32).expect("kernel must compile");
        let mut rng = Uniform::new(0x170B_3001);
        // Single row, ragged M and N tiles, a full 128-token block, and a long reduction.
        for (m, n, k) in [
            (1, 16, 64),
            (5, 70, 128),
            (37, 100, 192),
            (128, 512, 1024),
            (33, 64, 3584),
        ] {
            let a = rng.fill(m * k, -1.0, 1.0);
            let w_q = rng.words((n * k).div_euclid(8));
            let raw_scales = rng.fill((n * k).div_euclid(64), 0.001, 0.05);
            let raw_biases = rng.fill((n * k).div_euclid(64), -0.2, 0.2);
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
                .zip(biases.iter())
                .map(|(&s, &b)| {
                    u32::from(half::bf16::from_f32(s).to_bits())
                        | (u32::from(half::bf16::from_f32(b).to_bits()) << 16)
                })
                .collect();
            let expected = gemm_reference(&a, (&w_q, &scales, &biases), (m, n, k));

            let out = upload(device, &vec![0.0_f32; m * n]);
            let params = GemmParams {
                m: to_u32(m),
                n: to_u32(n),
                k: to_u32(k),
            };
            dispatch(
                device,
                kernel.as_ref(),
                Dispatch::xy(
                    params.n.div_ceil(GEMM_TILED_N),
                    params.m.div_ceil(GEMM_TILED_M),
                ),
                &[
                    &upload(device, &a),
                    &upload(device, &w_q),
                    &upload(device, &packed_sb),
                    &out,
                ],
                bytemuck::bytes_of(&params),
            );
            let actual = out.read().expect("readback must succeed");
            let err = rel_l2_f64(&actual, &expected);
            assert!(
                err < TOL_CPU_GPU_F32,
                "[{backend}] gemm_4bit_tiled m={m} n={n} k={k}: rel_l2 {err} >= {TOL_CPU_GPU_F32}"
            );
        }
    }
}

#[test]
fn kda_chunk_rows_matches_cpu_reference() {
    for TestDevice {
        name: backend,
        device,
    } in gpu_devices()
    {
        let kernel =
            get_or_compile_kda_chunk_rows_kernel(device, DType::F32).expect("kernel must compile");
        let mut rng = Uniform::new(0x170B_3002);
        // The production geometry, a narrow head over more than one 128-token block, and one token.
        for (heads, head_dim, seq_len) in [(16, 128, 37), (2, 32, 130), (3, 64, 1)] {
            assert!(kda_chunk_rows_supports(head_dim));
            let tokens = seq_len * heads * head_dim;
            let q = rng.fill(tokens, -1.0, 1.0);
            let k = rng.fill(tokens, -1.0, 1.0);
            let v = rng.fill(tokens, -1.0, 1.0);
            let decay = rng.fill(tokens, 0.7, 0.99);
            let beta = rng.fill(seq_len * heads, 0.1, 0.9);
            let state = rng.fill(heads * head_dim * head_dim, -0.5, 0.5);

            let mut expected_state = state.clone();
            let mut expected_out = vec![0.0_f32; tokens];
            kda_chunk_cpu(&mut KdaChunkInputs {
                q: &q,
                k: &k,
                v: &v,
                decay: &decay,
                beta: &beta,
                state: &mut expected_state,
                seq_len,
                out: &mut expected_out,
            });

            let state_buf = upload(device, &state);
            let out = upload(device, &vec![0.0_f32; tokens]);
            let params = KdaParams {
                num_heads: to_u32(heads),
                head_dim: to_u32(head_dim),
                seq_len: to_u32(seq_len),
            };
            dispatch(
                device,
                kernel.as_ref(),
                Dispatch::new(
                    params.num_heads,
                    params.head_dim.div_ceil(KDA_CHUNK_ROWS_PER_WORKGROUP),
                    1,
                ),
                &[
                    &upload(device, &q),
                    &upload(device, &k),
                    &upload(device, &v),
                    &upload(device, &decay),
                    &upload(device, &beta),
                    &state_buf,
                    &out,
                ],
                bytemuck::bytes_of(&params),
            );
            let label = format!(
                "[{backend}] kda_chunk_rows heads={heads} head_dim={head_dim} seq={seq_len}"
            );
            let out_err = rel_l2(&out.read().expect("readback"), &expected_out);
            assert!(out_err < TOL_CPU_GPU_F32, "{label}: out rel_l2 {out_err}");
            let state_err = rel_l2(&state_buf.read().expect("readback"), &expected_state);
            assert!(
                state_err < TOL_CPU_GPU_F32,
                "{label}: state rel_l2 {state_err}"
            );
        }
    }
}

#[test]
fn gqa_decode_per_head_dispatch_matches_reference_at_wide_heads() {
    for TestDevice {
        name: backend,
        device,
    } in gpu_devices()
    {
        let registry = KernelRegistry::new(Arc::clone(device)).expect("registry must compile");
        let mut rng = Uniform::new(0x170B_3004);
        // `Qwen3.5-0.8B-MLX-4bit` attention heads (256 wide, four query heads per KV head) are past
        // the grouped decode kernel's register layout, so decode dispatches one workgroup per query
        // head; the grouped dispatch (one per KV head) must give the same result.
        let (heads, kv_heads, head_dim, history) = (8, 2, 256, 300);
        let q = rng.fill(heads * head_dim, -1.0, 1.0);
        let k = rng.fill(history * kv_heads * head_dim, -1.0, 1.0);
        let v = rng.fill(history * kv_heads * head_dim, -1.0, 1.0);
        let head_dim_f32 = f32::from(u16::try_from(head_dim).expect("head_dim fits u16"));
        let params = GqaParams {
            seq_len: to_u32(history),
            num_heads: to_u32(heads),
            num_kv_heads: to_u32(kv_heads),
            head_dim: to_u32(head_dim),
            scale: head_dim_f32.sqrt().recip(),
            softcap: 0.0,
            sliding_window: 0,
        };
        let mut expected = vec![0.0_f32; heads * head_dim];
        gqa_decode_cpu(&q, &k, &v, &params, &mut expected).expect("CPU reference must run");
        let (q_buf, k_buf, v_buf) = (upload(device, &q), upload(device, &k), upload(device, &v));
        for (label, grid, window) in [
            ("per-head", params.num_heads, 0),
            ("grouped", params.num_kv_heads, GQA_HEAD_GROUP_FLAG),
        ] {
            let out = upload(device, &vec![0.0_f32; heads * head_dim]);
            let dispatch_params = GqaParams {
                sliding_window: window,
                ..params
            };
            dispatch(
                device,
                registry.gqa_decode.as_ref(),
                Dispatch::x(grid),
                &[&q_buf, &k_buf, &v_buf, &out],
                bytemuck::bytes_of(&dispatch_params),
            );
            let err = rel_l2(&out.read().expect("readback"), &expected);
            assert!(
                err < TOL_CPU_GPU_F32,
                "[{backend}] gqa_decode {label}: rel_l2 {err}"
            );
        }
    }
}

#[test]
fn gqa_prefill_chunk_packed_matches_quantized_reference() {
    for TestDevice {
        name: backend,
        device,
    } in gpu_devices()
    {
        let mut rng = Uniform::new(0x170B_3005);
        let (heads, kv_heads, head_dim, start, rows) = (8, 2, 256, 70, 37);
        let history = start + rows;
        let capacity = history + 5;
        let q_stride = heads * head_dim;
        let kv_stride = kv_heads * head_dim;
        let q = rng.fill(history * q_stride, -1.0, 1.0);
        let k = rng.fill(capacity * kv_stride, -1.0, 1.0);
        let v = rng.fill(capacity * kv_stride, -1.0, 1.0);
        let head_dim_f32 = f32::from(u16::try_from(head_dim).expect("head_dim fits u16"));
        let attention = GqaParams {
            seq_len: to_u32(history),
            num_heads: to_u32(heads),
            num_kv_heads: to_u32(kv_heads),
            head_dim: to_u32(head_dim),
            scale: head_dim_f32.sqrt().recip(),
            softcap: 0.0,
            sliding_window: 0,
        };
        // Each format: packed cache words, the values they decode to, and the per-tensor scales.
        let (k_fp8, k_scale) = pack_kv_fp8_e4m3_words(&k);
        let (v_fp8, v_scale) = pack_kv_fp8_e4m3_words(&v);
        let formats = [
            (
                false,
                (pack_kv_bf16_words(&k), pack_kv_bf16_words(&v)),
                (quantize_kv_bf16_f32(&k), quantize_kv_bf16_f32(&v)),
                (1.0, 1.0),
            ),
            (
                true,
                (k_fp8, v_fp8),
                (
                    quantize_kv_fp8_e4m3_f32(&k).0,
                    quantize_kv_fp8_e4m3_f32(&v).0,
                ),
                (k_scale, v_scale),
            ),
        ];
        for (is_fp8, (k_words, v_words), (k_values, v_values), (k_scale, v_scale)) in formats {
            let history_kv = history * kv_stride;
            let mut expected = vec![0.0_f32; history * q_stride];
            gqa_prefill_cpu(
                &q,
                &k_values[..history_kv],
                &v_values[..history_kv],
                &attention,
                &mut expected,
            )
            .expect("CPU reference must run");
            let kernel = get_or_compile_gqa_prefill_chunk_packed_kernel(device, is_fp8)
                .expect("kernel must compile");
            let params = GqaKvQuantParams {
                seq_len: attention.seq_len,
                num_heads: attention.num_heads,
                num_kv_heads: attention.num_kv_heads,
                head_dim: attention.head_dim,
                scale: attention.scale,
                softcap: attention.softcap,
                sliding_window: attention.sliding_window,
                k_scale,
                v_scale,
                pad0: 0,
                pad1: u32::from(is_fp8),
                pad2: 0,
            };
            let out = upload(device, &vec![0.0_f32; rows * q_stride]);
            dispatch(
                device,
                kernel.as_ref(),
                Dispatch::new(params.num_heads, to_u32(rows), 1),
                &[
                    &upload(device, &q[start * q_stride..]),
                    &upload(device, &k_words),
                    &upload(device, &v_words),
                    &out,
                ],
                bytemuck::bytes_of(&params),
            );
            let err = rel_l2(
                &out.read().expect("readback"),
                &expected[start * q_stride..],
            );
            assert!(
                err < TOL_CPU_GPU_F32,
                "[{backend}] gqa_prefill_chunk packed (fp8={is_fp8}): rel_l2 {err} >= {TOL_CPU_GPU_F32}"
            );
        }
    }
}

#[test]
fn gqa_prefill_chunk_matches_full_history_reference() {
    for TestDevice {
        name: backend,
        device,
    } in gpu_devices()
    {
        let kernel = get_or_compile_gqa_prefill_chunk_kernel(device, DType::F32)
            .expect("kernel must compile");
        let mut rng = Uniform::new(0x170B_3003);
        // `Qwen3.5-0.8B-MLX-4bit` attention geometry mid-prompt, a sliding window shorter than the
        // chunk, and a single-row chunk; the cache always has spare capacity past the history.
        for (heads, kv_heads, head_dim, start, rows, window) in [
            (8, 2, 256, 100, 37, 0),
            (4, 4, 64, 0, 50, 16),
            (2, 1, 32, 5, 1, 0),
        ] {
            let history = start + rows;
            let capacity = history + 7;
            let q_stride = heads * head_dim;
            let kv_stride = kv_heads * head_dim;
            let q = rng.fill(history * q_stride, -1.0, 1.0);
            let k = rng.fill(history * kv_stride, -1.0, 1.0);
            let v = rng.fill(history * kv_stride, -1.0, 1.0);
            let head_dim_f32 = f32::from(u16::try_from(head_dim).expect("head_dim fits u16"));
            let params = GqaParams {
                seq_len: to_u32(history),
                num_heads: to_u32(heads),
                num_kv_heads: to_u32(kv_heads),
                head_dim: to_u32(head_dim),
                scale: head_dim_f32.sqrt().recip(),
                softcap: 0.0,
                sliding_window: to_u32(window),
            };
            let mut expected = vec![0.0_f32; history * q_stride];
            gqa_prefill_cpu(&q, &k, &v, &params, &mut expected).expect("CPU reference must run");

            let mut k_cache = vec![0.0_f32; capacity * kv_stride];
            let mut v_cache = vec![0.0_f32; capacity * kv_stride];
            k_cache[..k.len()].copy_from_slice(&k);
            v_cache[..v.len()].copy_from_slice(&v);
            let out = upload(device, &vec![0.0_f32; rows * q_stride]);
            dispatch(
                device,
                kernel.as_ref(),
                Dispatch::new(params.num_heads, to_u32(rows), 1),
                &[
                    &upload(device, &q[start * q_stride..]),
                    &upload(device, &k_cache),
                    &upload(device, &v_cache),
                    &out,
                ],
                bytemuck::bytes_of(&params),
            );
            let err = rel_l2(
                &out.read().expect("readback"),
                &expected[start * q_stride..],
            );
            assert!(
                err < TOL_CPU_GPU_F32,
                "[{backend}] gqa_prefill_chunk heads={heads}/{kv_heads} head_dim={head_dim} start={start} \
                 rows={rows} window={window}: rel_l2 {err} >= {TOL_CPU_GPU_F32}"
            );
        }
    }
}

#[test]
fn qmv_packed_lora_hits_embedded_spirv() {
    let rank = u32::try_from(flm_ops::kernels::gemv_lora::DEFAULT_FUSED_LORA_RANK)
        .expect("DEFAULT_FUSED_LORA_RANK fits u32");
    for (label, wg, sg16, reg_cache) in [
        ("sg16", 64_u32, true, false),
        ("sg32_direct", 128_u32, false, false),
        ("sg32_reg1024", 128_u32, false, true),
    ] {
        let tpl = flm_ops::shader::qmv_packed_lora::Params::builder()
            .scalar(flm_ops::shader::qmv_packed_lora::Scalar::F32)
            .workgroup_size(wg)
            .sg16(sg16)
            .reg_cache(reg_cache)
            .lora_rank(rank)
            .build()
            .template();
        let entry: &str = flm_ops::shader::qmv_packed_lora::ENTRY_POINT.into();
        let spv = flm_ops::embedded_spirv::lookup_embedded_for_template(
            flm_ops::kernels::gemv_lora::ID_QMV_LORA_EPILOGUE.as_str(),
            entry,
            &tpl,
        )
        .unwrap_or_else(|| panic!("qmv_packed_lora ({label}) must hit embedded SPIR-V"));
        assert_eq!(spv.kernel_id, "qmv_lora_epilogue");
        assert_eq!(spv.bindings().len(), 6);
        assert_ne!(spv.words().len(), 0);
    }
}
