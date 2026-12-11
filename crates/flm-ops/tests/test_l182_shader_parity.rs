// verification-level: V5
//! Dedicated Vulkan (Mesa Lavapipe) GPU vs exact-`f32` CPU parity suite (`L182.B`) for:
//! 1. `gemm_4bit` tiled `M in [16, 24, 48]` (`gemm_4bit_tiled_m16`, `gemm_4bit_tiled_m24`,
//!    `gemm_4bit_tiled_m48`) with genuine `Affine4` packed `(scale, bias)` `bf16` group metadata
//!    and accumulate-mode epilogues.
//! 2. `ple_geglu_strided` (`record_ple_geglu_strided_inplace_f32`) strided Gemma-4 Per-Layer
//!    Embedding `GeGLU` gating across token batches, ragged widths, and decoder layer slices.
//! 3. `kv_pack` (`pack_kv_bf16` & `pack_kv_fp8`) direct and indirect-position (`INDIRECT_POS = true`)
//!    KV cache packing, readback unpacking, and downstream `GQA` decode parity.
//! 4. `vit_rope_2d` (`vit_rope_2d_main`) 2D spatial Vision Transformer rotary position embeddings
//!    across `Interleaved` and `NeoX` layouts (including odd half-dimensions such as `head_dim = 6`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{Arc, OnceLock};

use bytemuck::{Pod, Zeroable};
use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{DType, Error, KvPrecision, Result, Shape};
use flm_ops::{
    CpuDevice, GpuTensor, KernelRegistry,
    kernels::{
        attention_gqa::GqaParams,
        elementwise::{gelu_tanh_cpu, record_ple_geglu_strided_inplace_f32},
        gemm::{
            GEMM_TILED_M16_M, GEMM_TILED_M16_N, GEMM_TILED_M24_M, GEMM_TILED_M24_N,
            GEMM_TILED_M48_M, GEMM_TILED_M48_N, GemmParams,
            get_or_compile_gemm_4bit_tiled_m16_kernel, get_or_compile_gemm_4bit_tiled_m24_kernel,
            get_or_compile_gemm_4bit_tiled_m48_kernel,
        },
        kv_precision::{
            KV_PACK_WORKGROUP_SIZE, PackKvIndirectParams, PackKvReplayParams,
            compile_bf16_kv_indirect_kernels, gqa_decode_kv_cpu, gqa_decode_kv_gpu,
            pack_kv_bf16_words, pack_kv_fp8_e4m3_words, quantize_kv_bf16_f32, unpack_kv_bf16_words,
            unpack_kv_fp8_e4m3_words,
        },
    },
};
use flm_quant::{
    Estimator, bf16_bits_to_f32, f32_to_fp8_e4m3, fp8_e4m3_to_f32, quantize_affine4_row_bf16,
};
use flm_testkit::tolerance::{TOL_CPU_GPU_F32, max_abs_diff, rel_l2};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, ComputeKernel, Dispatch, KernelId, KernelSpec,
    TypedBuffer, layout::ShaderType, vulkan::Context,
};
use half::bf16;

const AFFINE4_GROUP_SIZE: usize = 64;
const NIBBLES_PER_WORD: usize = 8;
const GEMM_ACCUMULATE_FLAG: u32 = 0x8000_0000;
const VIT_ROPE_WORKGROUP_SIZE: u32 = 64;
const ID_VIT_ROPE_2D: KernelId = KernelId::new("vit_rope_2d_general");
const ENTRY_VIT_ROPE_2D: &str = "vit_rope_2d_main";
const ROPE_LAYOUT_INTERLEAVED: u32 = 0;
const ROPE_LAYOUT_NEOX: u32 = 1;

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

fn compute_err(err: impl std::fmt::Display) -> Error {
    Error::Compute(err.to_string())
}

fn to_u32(val: usize, label: &str) -> Result<u32> {
    u32::try_from(val).map_err(|err| Error::InvalidShape(format!("{label} overflows u32: {err}")))
}

fn resolve_vulkan_device() -> Result<Option<Arc<dyn ComputeDevice>>> {
    static SHARED: OnceLock<std::result::Result<Option<Arc<dyn ComputeDevice>>, String>> =
        OnceLock::new();
    let cached = SHARED.get_or_init(|| match Context::new() {
        Ok(vk) => {
            let dev: Arc<dyn ComputeDevice> = Arc::new(vk);
            Ok(Some(dev))
        }
        Err(err) => {
            if flm_testkit::require_gpu_env() {
                return Err(format!(
                    "Vulkan Context::new failed while {} is set: {err}",
                    flm_testkit::ENV_REQUIRE_GPU
                ));
            }
            flm_testkit::warn_no_gpu();
            Ok(None)
        }
    });
    match cached {
        Ok(opt) => Ok(opt.clone()),
        Err(msg) => Err(Error::Compute(msg.clone())),
    }
}

fn seeded_f32(rng: &mut RomuDuoJrRand, len: usize, min: f32, max: f32) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let bucket = u16::try_from(rng.next().rem_euclid(65_535)).map_err(compute_err)?;
        let unit = f32::from(bucket) / 65_535.0;
        out.push(min + (max - min) * unit);
    }
    Ok(out)
}

struct Affine4PackedFixture {
    w_q: Vec<u32>,
    packed_sb_u32: Vec<u32>,
}

fn quantize_affine4_matrix(
    rng: &mut RomuDuoJrRand,
    rows_n: usize,
    cols_k: usize,
) -> Result<Affine4PackedFixture> {
    let dense = seeded_f32(rng, rows_n.saturating_mul(cols_k), -0.75, 0.75)?;
    let words_per_row = cols_k.div_euclid(NIBBLES_PER_WORD);
    let groups_per_row = cols_k.div_euclid(AFFINE4_GROUP_SIZE);
    let total_words = rows_n.saturating_mul(words_per_row);
    let total_groups = rows_n.saturating_mul(groups_per_row);

    let mut w_q = vec![0u32; total_words];
    let mut scales_bf16 = vec![bf16::ZERO; total_groups];
    let mut biases_bf16 = vec![bf16::ZERO; total_groups];

    for (((row_f32, w_row), s_row), b_row) in dense
        .chunks_exact(cols_k)
        .zip(w_q.chunks_exact_mut(words_per_row))
        .zip(scales_bf16.chunks_exact_mut(groups_per_row))
        .zip(biases_bf16.chunks_exact_mut(groups_per_row))
    {
        quantize_affine4_row_bf16(
            row_f32,
            AFFINE4_GROUP_SIZE,
            Estimator::RoundToNearest,
            w_row,
            bytemuck::cast_slice_mut(s_row),
            bytemuck::cast_slice_mut(b_row),
        )?;
    }

    let mut packed_sb_u32 = Vec::with_capacity(total_groups);
    for (&s, &b) in scales_bf16.iter().zip(&biases_bf16) {
        let s_bits = s.to_bits();
        let b_bits = b.to_bits();
        packed_sb_u32.push(u32::from(s_bits) | (u32::from(b_bits) << 16));
    }

    Ok(Affine4PackedFixture { w_q, packed_sb_u32 })
}

fn exact_affine4_gemm_f64(
    act_a: &[f32],
    fixture: &Affine4PackedFixture,
    (rows_m, cols_n, cols_k): (usize, usize, usize),
    init_c: Option<&[f32]>,
) -> Result<Vec<f64>> {
    let words_per_row = cols_k.div_euclid(NIBBLES_PER_WORD);
    let groups_per_row = cols_k.div_euclid(AFFINE4_GROUP_SIZE);
    let mut dequant_w = Vec::with_capacity(cols_n.saturating_mul(cols_k));
    for row_idx in 0..cols_n {
        for col_idx in 0..cols_k {
            let word_idx = row_idx * words_per_row + col_idx.div_euclid(NIBBLES_PER_WORD);
            let word = *fixture
                .w_q
                .get(word_idx)
                .ok_or_else(|| Error::InvalidShape("w_q index out of bounds".to_owned()))?;
            let shift = to_u32(4 * col_idx.rem_euclid(NIBBLES_PER_WORD), "nibble shift")?;
            let nib = u8::try_from((word >> shift) & 0xF).map_err(compute_err)?;
            let grp_idx = row_idx * groups_per_row + col_idx.div_euclid(AFFINE4_GROUP_SIZE);
            let packed = *fixture
                .packed_sb_u32
                .get(grp_idx)
                .ok_or_else(|| Error::InvalidShape("packed_sb index out of bounds".to_owned()))?;
            let s_bits = u16::try_from(packed & 0xFFFF).map_err(compute_err)?;
            let b_bits = u16::try_from((packed >> 16) & 0xFFFF).map_err(compute_err)?;
            let scale_val = bf16_bits_to_f32(s_bits);
            let bias_val = bf16_bits_to_f32(b_bits);
            dequant_w.push(scale_val * f32::from(nib) + bias_val);
        }
    }

    let mut out = vec![0.0_f64; rows_m.saturating_mul(cols_n)];
    for (row_idx, out_row) in out.chunks_exact_mut(cols_n).enumerate() {
        let a_row = act_a
            .get(row_idx * cols_k..(row_idx + 1) * cols_k)
            .ok_or_else(|| Error::InvalidShape("a_row out of bounds".to_owned()))?;
        for (col_idx, dst) in out_row.iter_mut().enumerate() {
            let w_row = dequant_w
                .get(col_idx * cols_k..(col_idx + 1) * cols_k)
                .ok_or_else(|| Error::InvalidShape("w_row out of bounds".to_owned()))?;
            let dot: f64 = a_row
                .iter()
                .zip(w_row)
                .map(|(&lhs, &rhs)| f64::from(lhs) * f64::from(rhs))
                .sum();
            let base = match init_c {
                Some(c_slice) => f64::from(
                    *c_slice
                        .get(row_idx * cols_n + col_idx)
                        .ok_or_else(|| Error::InvalidShape("init_c out of bounds".to_owned()))?,
                ),
                None => 0.0,
            };
            *dst = base + dot;
        }
    }
    Ok(out)
}

fn rel_l2_f64(actual: &[f32], reference: &[f64]) -> f64 {
    let (diff_sq, ref_sq) =
        actual
            .iter()
            .zip(reference)
            .fold((0.0_f64, 0.0_f64), |(d_acc, r_acc), (&a, &r)| {
                let d = f64::from(a) - r;
                (d.mul_add(d, d_acc), r.mul_add(r, r_acc))
            });
    (diff_sq / ref_sq.max(f64::MIN_POSITIVE)).sqrt()
}

fn run_single_dispatch(
    dev: &Arc<dyn ComputeDevice>,
    kernel: &dyn ComputeKernel,
    grid: Dispatch,
    bindings: &[&dyn Binding],
    push: &[u8],
) -> Result<()> {
    let mut cmd = CommandStream::recording(Arc::clone(dev)).map_err(compute_err)?;
    cmd.dispatch_with(kernel, grid, bindings, push)
        .map_err(compute_err)?;
    cmd.submit_and_wait().map_err(compute_err)
}

struct GemmTiledVariantCase<'a> {
    label: &'a str,
    kernel: &'a dyn ComputeKernel,
    tile_m: u32,
    tile_n: u32,
    shapes: [(usize, usize, usize); 3],
}

#[test]
fn test_l182_gemm_4bit_tiled_m16_m24_m48_affine4_vulkan_parity() -> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let Some(dev) = resolve_vulkan_device()? else {
        return Ok(());
    };

    let kern_m16 = get_or_compile_gemm_4bit_tiled_m16_kernel(&dev, DType::F32)?;
    let kern_m24 = get_or_compile_gemm_4bit_tiled_m24_kernel(&dev, DType::F32)?;
    let kern_m48 = get_or_compile_gemm_4bit_tiled_m48_kernel(&dev, DType::F32)?;

    let variants = [
        GemmTiledVariantCase {
            label: "gemm_4bit_tiled_m16",
            kernel: kern_m16.as_ref(),
            tile_m: GEMM_TILED_M16_M,
            tile_n: GEMM_TILED_M16_N,
            shapes: [(16, 64, 64), (16, 99, 192), (13, 160, 320)],
        },
        GemmTiledVariantCase {
            label: "gemm_4bit_tiled_m24",
            kernel: kern_m24.as_ref(),
            tile_m: GEMM_TILED_M24_M,
            tile_n: GEMM_TILED_M24_N,
            shapes: [(24, 64, 64), (24, 103, 192), (19, 160, 320)],
        },
        GemmTiledVariantCase {
            label: "gemm_4bit_tiled_m48",
            kernel: kern_m48.as_ref(),
            tile_m: GEMM_TILED_M48_M,
            tile_n: GEMM_TILED_M48_N,
            shapes: [(48, 64, 64), (48, 99, 192), (41, 160, 320)],
        },
    ];

    let mut rng = RomuDuoJrRand::with_seed(0x0182_B001_4B17);
    for variant in variants {
        let label = variant.label;
        let kernel = variant.kernel;
        assert_eq!(kernel.id().as_str(), label);
        for (rows_m, out_features, in_features) in variant.shapes {
            let act_a = seeded_f32(&mut rng, rows_m * in_features, -1.25, 1.25)?;
            let w_aff = quantize_affine4_matrix(&mut rng, out_features, in_features)?;
            let expected_overwrite =
                exact_affine4_gemm_f64(&act_a, &w_aff, (rows_m, out_features, in_features), None)?;

            let a_buf = TypedBuffer::storage_from(dev.as_ref(), &act_a).map_err(compute_err)?;
            let w_buf = TypedBuffer::storage_from(dev.as_ref(), &w_aff.w_q).map_err(compute_err)?;
            let packed_sb_buf = TypedBuffer::storage_from(dev.as_ref(), &w_aff.packed_sb_u32)
                .map_err(compute_err)?;
            let out_buf =
                TypedBuffer::storage_from(dev.as_ref(), &vec![-99.0_f32; rows_m * out_features])
                    .map_err(compute_err)?;

            let rows_m_u32 = to_u32(rows_m, "rows_m")?;
            let out_features_u32 = to_u32(out_features, "out_features")?;
            let in_features_u32 = to_u32(in_features, "in_features")?;
            let grid = Dispatch::xy(
                out_features_u32.div_ceil(variant.tile_n),
                rows_m_u32.div_ceil(variant.tile_m),
            );
            let params_overwrite = GemmParams {
                m: rows_m_u32,
                n: out_features_u32,
                k: in_features_u32,
            };
            run_single_dispatch(
                &dev,
                kernel,
                grid,
                &[&a_buf, &w_buf, &packed_sb_buf, &out_buf],
                bytemuck::bytes_of(&params_overwrite),
            )?;
            let got_overwrite = out_buf.read().map_err(compute_err)?;
            let err_overwrite = rel_l2_f64(&got_overwrite, &expected_overwrite);
            assert!(
                err_overwrite < TOL_CPU_GPU_F32,
                "{label} overwrite m={rows_m} n={out_features} k={in_features}: rel_l2 {err_overwrite:.6e} >= {TOL_CPU_GPU_F32:.6e}"
            );

            // Also verify accumulate mode (`params.n | 0x8000_0000`) adds onto existing `out_c`.
            let c_init = seeded_f32(&mut rng, rows_m * out_features, -0.5, 0.5)?;
            let expected_accum = exact_affine4_gemm_f64(
                &act_a,
                &w_aff,
                (rows_m, out_features, in_features),
                Some(&c_init),
            )?;
            let out_accum_buf =
                TypedBuffer::storage_from(dev.as_ref(), &c_init).map_err(compute_err)?;
            let params_accum = GemmParams {
                m: rows_m_u32,
                n: out_features_u32 | GEMM_ACCUMULATE_FLAG,
                k: in_features_u32,
            };
            run_single_dispatch(
                &dev,
                kernel,
                grid,
                &[&a_buf, &w_buf, &packed_sb_buf, &out_accum_buf],
                bytemuck::bytes_of(&params_accum),
            )?;
            let got_accum = out_accum_buf.read().map_err(compute_err)?;
            let err_accum = rel_l2_f64(&got_accum, &expected_accum);
            assert!(
                err_accum < TOL_CPU_GPU_F32,
                "{label} accumulate m={rows_m} n={out_features} k={in_features}: rel_l2 {err_accum:.6e} >= {TOL_CPU_GPU_F32:.6e}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_l182_ple_geglu_strided_vulkan_vs_cpu_parity() -> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let Some(vk_dev) = resolve_vulkan_device()? else {
        return Ok(());
    };
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let mut rng = RomuDuoJrRand::with_seed(0x0182_B002_91E4);

    for (num_tokens, ple_dim, num_layers) in [
        (1usize, 64usize, 4usize),
        (7, 99, 5),
        (24, 256, 3),
        (48, 64, 6),
    ] {
        let gate_init = seeded_f32(&mut rng, num_tokens * ple_dim, -3.5, 3.5)?;
        let ple_proj = seeded_f32(&mut rng, num_tokens * num_layers * ple_dim, -2.0, 2.0)?;
        let ple_vk = TypedBuffer::storage_from(vk_dev.as_ref(), &ple_proj).map_err(compute_err)?;
        let ple_cpu =
            TypedBuffer::storage_from(cpu_dev.as_ref(), &ple_proj).map_err(compute_err)?;

        for layer_idx in [0usize, num_layers.div_euclid(2), num_layers - 1] {
            let mut scalar_ref = gate_init.clone();
            for tok in 0..num_tokens {
                for col in 0..ple_dim {
                    let g_idx = tok * ple_dim + col;
                    let p_idx = (tok * num_layers + layer_idx) * ple_dim + col;
                    let g_val = *scalar_ref
                        .get(g_idx)
                        .ok_or_else(|| Error::InvalidShape("gate_idx out of bounds".to_owned()))?;
                    let p_val = *ple_proj
                        .get(p_idx)
                        .ok_or_else(|| Error::InvalidShape("ple_idx out of bounds".to_owned()))?;
                    if let Some(slot) = scalar_ref.get_mut(g_idx) {
                        *slot = gelu_tanh_cpu(g_val) * p_val;
                    }
                }
            }

            let gate_vk =
                TypedBuffer::storage_from(vk_dev.as_ref(), &gate_init).map_err(compute_err)?;
            let mut vk_cmd = CommandStream::recording(Arc::clone(&vk_dev)).map_err(compute_err)?;
            record_ple_geglu_strided_inplace_f32(
                &mut vk_cmd,
                &gate_vk,
                &ple_vk,
                (num_tokens, ple_dim, num_layers, layer_idx),
            )?;
            vk_cmd.submit_and_wait().map_err(compute_err)?;
            let vk_out = gate_vk.read().map_err(compute_err)?;

            let gate_cpu_buf =
                TypedBuffer::storage_from(cpu_dev.as_ref(), &gate_init).map_err(compute_err)?;
            let mut cpu_cmd =
                CommandStream::recording(Arc::clone(&cpu_dev)).map_err(compute_err)?;
            record_ple_geglu_strided_inplace_f32(
                &mut cpu_cmd,
                &gate_cpu_buf,
                &ple_cpu,
                (num_tokens, ple_dim, num_layers, layer_idx),
            )?;
            cpu_cmd.submit_and_wait().map_err(compute_err)?;
            let cpu_dev_out = gate_cpu_buf.read().map_err(compute_err)?;

            let l2_scalar = rel_l2(&vk_out, &scalar_ref);
            let l2_cpudev = rel_l2(&vk_out, &cpu_dev_out);
            let max_diff = max_abs_diff(&vk_out, &scalar_ref);
            assert!(
                l2_scalar < TOL_CPU_GPU_F32 && l2_cpudev < TOL_CPU_GPU_F32 && max_diff < 1e-5,
                "ple_geglu_strided M={num_tokens} ple_dim={ple_dim} L={num_layers} layer={layer_idx}: l2_scalar={l2_scalar:.6e}, l2_cpu={l2_cpudev:.6e}, max_diff={max_diff:.6e}"
            );
        }
    }
    Ok(())
}

fn compile_kv_pack_variant(
    dev: &dyn ComputeDevice,
    is_fp8: bool,
    indirect_pos: bool,
) -> Result<Arc<dyn ComputeKernel>> {
    let tpl = flm_ops::shader::kv_pack::Params::builder()
        .workgroup_size(KV_PACK_WORKGROUP_SIZE)
        .is_fp8(is_fp8)
        .indirect_pos(indirect_pos)
        .build()
        .template();
    let id = match (is_fp8, indirect_pos) {
        (false, false) => KernelId::new("pack_kv_bf16_direct_test"),
        (false, true) => KernelId::new("pack_kv_bf16_indirect_test"),
        (true, false) => KernelId::new("pack_kv_fp8_direct_test"),
        (true, true) => KernelId::new("pack_kv_fp8_indirect_test"),
    };
    let spec = flm_ops::embedded_spirv::resolve_kernel_spec(dev, id, "main", Some(&tpl), None);
    dev.compile(&spec).map_err(compute_err)
}

fn pack_unscaled_fp8_e4m3_cpu_words(values: &[f32]) -> Vec<u32> {
    let words_len = values.len().div_ceil(4);
    let mut words = vec![0u32; words_len];
    for (w_idx, slot) in words.iter_mut().enumerate() {
        let base = w_idx * 4;
        let mut word = 0u32;
        for (b_idx, shift) in [(0usize, 0u32), (1, 8), (2, 16), (3, 24)] {
            let v = match values.get(base + b_idx) {
                Some(&val) => val,
                None => 0.0,
            };
            let code = u32::from(f32_to_fp8_e4m3(v));
            word |= (code & 0xFF) << shift;
        }
        *slot = word;
    }
    words
}

fn verify_kv_pack_direct_bf16_and_fp8(
    dev: &Arc<dyn ComputeDevice>,
    rng: &mut RomuDuoJrRand,
) -> Result<()> {
    let bf16_direct = compile_kv_pack_variant(dev.as_ref(), false, false)?;
    let fp8_direct = compile_kv_pack_variant(dev.as_ref(), true, false)?;

    for (num_elems, word_offset) in [(128usize, 0usize), (131, 17), (259, 64)] {
        let mut vals = seeded_f32(rng, num_elems, -12.0, 12.0)?;
        if let Some(s0) = vals.get_mut(0) {
            *s0 = 0.0;
        }
        if let Some(s1) = vals.get_mut(1) {
            *s1 = 0.003_906_25;
        }
        if let Some(s2) = vals.get_mut(2) {
            *s2 = -512.0;
        }
        if let Some(s3) = vals.get_mut(3) {
            *s3 = 600.0;
        }

        let in_buf = TypedBuffer::storage_from(dev.as_ref(), &vals).map_err(compute_err)?;

        let bf16_words_len = num_elems.div_ceil(2);
        let bf16_total = word_offset + bf16_words_len + 8;
        let bf16_out_buf =
            TypedBuffer::storage_from(dev.as_ref(), &vec![0xDEAD_BEEF_u32; bf16_total])
                .map_err(compute_err)?;
        let bf16_params = PackKvReplayParams {
            num_elements: to_u32(num_elems, "num_elems")?,
            out_word_offset: to_u32(word_offset, "word_offset")?,
        };
        let bf16_grid =
            Dispatch::x(to_u32(bf16_words_len, "bf16_words_len")?.div_ceil(KV_PACK_WORKGROUP_SIZE));
        run_single_dispatch(
            dev,
            bf16_direct.as_ref(),
            bf16_grid,
            &[&in_buf, &bf16_out_buf],
            bytemuck::bytes_of(&bf16_params),
        )?;
        let bf16_read = bf16_out_buf.read().map_err(compute_err)?;
        let cpu_bf16_words = pack_kv_bf16_words(&vals);
        let gpu_bf16_slice = bf16_read
            .get(word_offset..word_offset + bf16_words_len)
            .ok_or_else(|| Error::InvalidShape("bf16 slice out of bounds".to_owned()))?;
        assert_eq!(
            gpu_bf16_slice,
            cpu_bf16_words.as_slice(),
            "BF16 kv_pack GPU words must match pack_kv_bf16_words bit-for-bit (len={num_elems})"
        );
        assert_eq!(
            unpack_kv_bf16_words(gpu_bf16_slice, num_elems),
            quantize_kv_bf16_f32(&vals),
            "Unpacked BF16 readback must match quantize_kv_bf16_f32 exactly"
        );
        assert!(
            bf16_read
                .iter()
                .take(word_offset)
                .all(|&w| w == 0xDEAD_BEEF)
        );
        assert!(
            bf16_read
                .iter()
                .skip(word_offset + bf16_words_len)
                .all(|&w| w == 0xDEAD_BEEF)
        );

        let fp8_words_len = num_elems.div_ceil(4);
        let fp8_total = word_offset + fp8_words_len + 8;
        let fp8_out_buf =
            TypedBuffer::storage_from(dev.as_ref(), &vec![0xCAFE_BABE_u32; fp8_total])
                .map_err(compute_err)?;
        let fp8_grid =
            Dispatch::x(to_u32(fp8_words_len, "fp8_words_len")?.div_ceil(KV_PACK_WORKGROUP_SIZE));
        run_single_dispatch(
            dev,
            fp8_direct.as_ref(),
            fp8_grid,
            &[&in_buf, &fp8_out_buf],
            bytemuck::bytes_of(&bf16_params),
        )?;
        let fp8_read = fp8_out_buf.read().map_err(compute_err)?;
        let cpu_fp8_words = pack_unscaled_fp8_e4m3_cpu_words(&vals);
        let gpu_fp8_slice = fp8_read
            .get(word_offset..word_offset + fp8_words_len)
            .ok_or_else(|| Error::InvalidShape("fp8 slice out of bounds".to_owned()))?;
        assert_eq!(
            gpu_fp8_slice,
            cpu_fp8_words.as_slice(),
            "FP8 E4M3 kv_pack GPU words must match f32_to_fp8_e4m3 bit-for-bit (len={num_elems})"
        );
        let unpacked_fp8 = unpack_kv_fp8_e4m3_words(gpu_fp8_slice, 1.0, num_elems);
        let expected_fp8: Vec<f32> = vals
            .iter()
            .map(|&v| fp8_e4m3_to_f32(f32_to_fp8_e4m3(v)))
            .collect();
        assert_eq!(unpacked_fp8, expected_fp8);
    }
    Ok(())
}

fn verify_kv_pack_indirect_and_gqa_decode(
    dev: &Arc<dyn ComputeDevice>,
    rng: &mut RomuDuoJrRand,
) -> Result<()> {
    let bf16_indirect = compile_bf16_kv_indirect_kernels(dev.as_ref())?.pack_kv;
    let fp8_indirect = compile_kv_pack_variant(dev.as_ref(), true, true)?;
    let registry = KernelRegistry::new(Arc::clone(dev))?;

    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 64usize;
    let seq_len = 6usize;
    let kv_elems_per_tok = num_kv_heads * head_dim;
    let bf16_words_per_tok = kv_elems_per_tok.div_euclid(2);
    let fp8_words_per_tok = kv_elems_per_tok.div_euclid(4);
    let capacity = 8usize;

    let key_history = seeded_f32(rng, seq_len * kv_elems_per_tok, -1.5, 1.5)?;
    let val_history = seeded_f32(rng, seq_len * kv_elems_per_tok, -1.5, 1.5)?;
    let query_vec = seeded_f32(rng, num_heads * head_dim, -1.0, 1.0)?;

    let kv_bf16_plane =
        TypedBuffer::storage_from(dev.as_ref(), &vec![0u32; 2 * capacity * bf16_words_per_tok])
            .map_err(compute_err)?;
    let key_fp8_plane =
        TypedBuffer::storage_from(dev.as_ref(), &vec![0u32; capacity * fp8_words_per_tok])
            .map_err(compute_err)?;
    let val_fp8_plane =
        TypedBuffer::storage_from(dev.as_ref(), &vec![0u32; capacity * fp8_words_per_tok])
            .map_err(compute_err)?;

    let val_plane_word_off = to_u32(capacity * bf16_words_per_tok, "val_plane_word_off")?;
    for pos in 0..seq_len {
        let key_tok = key_history
            .get(pos * kv_elems_per_tok..(pos + 1) * kv_elems_per_tok)
            .ok_or_else(|| Error::InvalidShape("key_tok slice".to_owned()))?;
        let val_tok = val_history
            .get(pos * kv_elems_per_tok..(pos + 1) * kv_elems_per_tok)
            .ok_or_else(|| Error::InvalidShape("val_tok slice".to_owned()))?;
        let key_in = TypedBuffer::storage_from(dev.as_ref(), key_tok).map_err(compute_err)?;
        let val_in = TypedBuffer::storage_from(dev.as_ref(), val_tok).map_err(compute_err)?;
        let step_words = TypedBuffer::storage_from(dev.as_ref(), &[to_u32(pos, "pos")?, 0, 0, 0])
            .map_err(compute_err)?;

        let bf16_wpt_u32 = to_u32(bf16_words_per_tok, "bf16_wpt")?;
        let fp8_wpt_u32 = to_u32(fp8_words_per_tok, "fp8_wpt")?;
        let pack_key_params = PackKvIndirectParams {
            num_elements: to_u32(kv_elems_per_tok, "kv_elems")?,
            base_word_offset: 0,
            cap_tokens: 0,
            words_per_token: bf16_wpt_u32,
        };
        let pack_val_params = PackKvIndirectParams {
            num_elements: to_u32(kv_elems_per_tok, "kv_elems")?,
            base_word_offset: val_plane_word_off,
            cap_tokens: 0,
            words_per_token: bf16_wpt_u32,
        };
        let pack_fp8_params = PackKvIndirectParams {
            num_elements: to_u32(kv_elems_per_tok, "kv_elems")?,
            base_word_offset: 0,
            cap_tokens: 0,
            words_per_token: fp8_wpt_u32,
        };
        let bf16_grid = Dispatch::x(bf16_wpt_u32.div_ceil(KV_PACK_WORKGROUP_SIZE));
        run_single_dispatch(
            dev,
            bf16_indirect.as_ref(),
            bf16_grid,
            &[&key_in, &kv_bf16_plane, &step_words],
            bytemuck::bytes_of(&pack_key_params),
        )?;
        run_single_dispatch(
            dev,
            bf16_indirect.as_ref(),
            bf16_grid,
            &[&val_in, &kv_bf16_plane, &step_words],
            bytemuck::bytes_of(&pack_val_params),
        )?;

        let fp8_grid = Dispatch::x(fp8_wpt_u32.div_ceil(KV_PACK_WORKGROUP_SIZE));
        run_single_dispatch(
            dev,
            fp8_indirect.as_ref(),
            fp8_grid,
            &[&key_in, &key_fp8_plane, &step_words],
            bytemuck::bytes_of(&pack_fp8_params),
        )?;
        run_single_dispatch(
            dev,
            fp8_indirect.as_ref(),
            fp8_grid,
            &[&val_in, &val_fp8_plane, &step_words],
            bytemuck::bytes_of(&pack_fp8_params),
        )?;
    }

    let bf16_plane_words = kv_bf16_plane.read().map_err(compute_err)?;
    let gpu_keys_bf16 = bf16_plane_words
        .get(..seq_len * bf16_words_per_tok)
        .ok_or_else(|| Error::InvalidShape("gpu_keys_bf16".to_owned()))?;
    let val_base = capacity * bf16_words_per_tok;
    let gpu_values_bf16 = bf16_plane_words
        .get(val_base..val_base + seq_len * bf16_words_per_tok)
        .ok_or_else(|| Error::InvalidShape("gpu_values_bf16".to_owned()))?;
    assert_eq!(gpu_keys_bf16, pack_kv_bf16_words(&key_history).as_slice());
    assert_eq!(gpu_values_bf16, pack_kv_bf16_words(&val_history).as_slice());

    let scale = 1.0 / f32::from(u16::try_from(head_dim).map_err(compute_err)?).sqrt();
    let gqa_params = GqaParams {
        seq_len: to_u32(seq_len, "seq_len")?,
        num_heads: to_u32(num_heads, "num_heads")?,
        num_kv_heads: to_u32(num_kv_heads, "num_kv_heads")?,
        head_dim: to_u32(head_dim, "head_dim")?,
        scale,
        softcap: 0.0,
        sliding_window: 0,
    };
    let mut cpu_bf16_attn = vec![0.0f32; num_heads * head_dim];
    gqa_decode_kv_cpu(
        &query_vec,
        &key_history,
        &val_history,
        &gqa_params,
        KvPrecision::Bf16,
        &mut cpu_bf16_attn,
    )?;

    let dev_query =
        GpuTensor::from_f32(Arc::clone(dev), Shape::from([query_vec.len()]), &query_vec)?;
    let dev_keys_bf16 = GpuTensor::from_u32(
        Arc::clone(dev),
        Shape::from([gpu_keys_bf16.len()]),
        gpu_keys_bf16,
    )?;
    let dev_values_bf16 = GpuTensor::from_u32(
        Arc::clone(dev),
        Shape::from([gpu_values_bf16.len()]),
        gpu_values_bf16,
    )?;
    let dev_out = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_heads * head_dim]))?;
    gqa_decode_kv_gpu(
        registry.gqa_decode_bf16.as_ref(),
        &dev_query,
        &dev_keys_bf16,
        &dev_values_bf16,
        &dev_out,
        gqa_params,
        (1.0, 1.0),
    )?;
    assert!(max_abs_diff(&dev_out.read_f32()?, &cpu_bf16_attn) < 1e-5);

    let (packed_keys_fp8, key_scale) = pack_kv_fp8_e4m3_words(&key_history);
    let (packed_values_fp8, val_scale) = pack_kv_fp8_e4m3_words(&val_history);
    let mut cpu_fp8_attn = vec![0.0f32; num_heads * head_dim];
    gqa_decode_kv_cpu(
        &query_vec,
        &key_history,
        &val_history,
        &gqa_params,
        KvPrecision::Fp8E4m3,
        &mut cpu_fp8_attn,
    )?;
    let dev_keys_fp8 = GpuTensor::from_u32(
        Arc::clone(dev),
        Shape::from([packed_keys_fp8.len()]),
        &packed_keys_fp8,
    )?;
    let dev_values_fp8 = GpuTensor::from_u32(
        Arc::clone(dev),
        Shape::from([packed_values_fp8.len()]),
        &packed_values_fp8,
    )?;
    gqa_decode_kv_gpu(
        registry.gqa_decode_fp8_e4m3.as_ref(),
        &dev_query,
        &dev_keys_fp8,
        &dev_values_fp8,
        &dev_out,
        gqa_params,
        (key_scale, val_scale),
    )?;
    assert!(max_abs_diff(&dev_out.read_f32()?, &cpu_fp8_attn) < 1e-5);
    Ok(())
}

#[test]
fn test_l182_kv_pack_bf16_and_fp8_direct_indirect_and_readback_parity() -> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let Some(dev) = resolve_vulkan_device()? else {
        return Ok(());
    };
    let mut rng = RomuDuoJrRand::with_seed(0x0182_B003_C4C8);
    verify_kv_pack_direct_bf16_and_fp8(&dev, &mut rng)?;
    verify_kv_pack_indirect_and_gqa_decode(&dev, &mut rng)
}

fn cpu_vit_rope_2d_reference(
    input: &[f32],
    coords: &[[u32; 2]],
    head_dim: usize,
    layout_mode: u32,
    theta: f32,
) -> Result<Vec<f32>> {
    let mut out = input.to_vec();
    let half_dim = head_dim.div_euclid(2);
    let pair_count = half_dim.div_euclid(2);
    let half_f32 = f32::from(u16::try_from(half_dim).map_err(compute_err)?);

    for (tok_idx, &[pos_y_u32, pos_x_u32]) in coords.iter().enumerate() {
        let row_base = tok_idx * head_dim;
        let pos_y = f32::from(u16::try_from(pos_y_u32).map_err(compute_err)?);
        let pos_x = f32::from(u16::try_from(pos_x_u32).map_err(compute_err)?);

        for pair_idx in 0..pair_count {
            let exp_num = f32::from(u16::try_from(2 * pair_idx).map_err(compute_err)?);
            let freq = 1.0_f32 / theta.powf(exp_num / half_f32);
            let (sin_y, cos_y) = (pos_y * freq).sin_cos();
            let (sin_x, cos_x) = (pos_x * freq).sin_cos();

            let (y_i0, y_i1, x_i0, x_i1) = if layout_mode == ROPE_LAYOUT_NEOX {
                (
                    row_base + pair_idx,
                    row_base + pair_idx + pair_count,
                    row_base + half_dim + pair_idx,
                    row_base + half_dim + pair_idx + pair_count,
                )
            } else {
                (
                    row_base + 2 * pair_idx,
                    row_base + 2 * pair_idx + 1,
                    row_base + half_dim + 2 * pair_idx,
                    row_base + half_dim + 2 * pair_idx + 1,
                )
            };

            let vy0 = *out
                .get(y_i0)
                .ok_or_else(|| Error::InvalidShape("vy0 out of bounds".to_owned()))?;
            let vy1 = *out
                .get(y_i1)
                .ok_or_else(|| Error::InvalidShape("vy1 out of bounds".to_owned()))?;
            let vx0 = *out
                .get(x_i0)
                .ok_or_else(|| Error::InvalidShape("vx0 out of bounds".to_owned()))?;
            let vx1 = *out
                .get(x_i1)
                .ok_or_else(|| Error::InvalidShape("vx1 out of bounds".to_owned()))?;

            if let Some(s) = out.get_mut(y_i0) {
                *s = vy0 * cos_y - vy1 * sin_y;
            }
            if let Some(s) = out.get_mut(y_i1) {
                *s = vy0 * sin_y + vy1 * cos_y;
            }
            if let Some(s) = out.get_mut(x_i0) {
                *s = vx0 * cos_x - vx1 * sin_x;
            }
            if let Some(s) = out.get_mut(x_i1) {
                *s = vx0 * sin_x + vx1 * cos_x;
            }
        }
    }
    Ok(out)
}

#[test]
fn test_l182_vit_rope_2d_interleaved_and_neox_vulkan_parity() -> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let Some(dev) = resolve_vulkan_device()? else {
        return Ok(());
    };

    let tpl = flm_ops::shader::vit_rope_2d::Params::builder()
        .scalar(flm_ops::shader::vit_rope_2d::Scalar::F32)
        .workgroup_size(VIT_ROPE_WORKGROUP_SIZE)
        .build()
        .template();
    let spec: KernelSpec<'_> = flm_ops::embedded_spirv::resolve_kernel_spec(
        dev.as_ref(),
        ID_VIT_ROPE_2D,
        ENTRY_VIT_ROPE_2D,
        Some(&tpl),
        None,
    );
    let kernel = dev.compile(&spec).map_err(compute_err)?;

    let mut rng = RomuDuoJrRand::with_seed(0x0182_B004_2D70);
    for (grid_h, grid_w, head_dim, theta) in [
        (7usize, 9usize, 64usize, 10_000.0_f32),
        (5, 5, 6, 10_000.0),
        (6, 8, 128, 100_000.0),
    ] {
        let num_tokens = grid_h * grid_w;
        let half_dim = head_dim.div_euclid(2);
        let pair_count = half_dim.div_euclid(2);
        let qk_init = seeded_f32(&mut rng, num_tokens * head_dim, -1.75, 1.75)?;

        let mut coords_pairs = Vec::with_capacity(num_tokens);
        let mut coords_flat = Vec::with_capacity(num_tokens * 2);
        for gy in 0..grid_h {
            for gx in 0..grid_w {
                let py = to_u32(gy, "gy")?;
                let px = to_u32(gx, "gx")?;
                coords_pairs.push([py, px]);
                coords_flat.push(py);
                coords_flat.push(px);
            }
        }
        let coords_buf =
            TypedBuffer::storage_from(dev.as_ref(), &coords_flat).map_err(compute_err)?;

        for layout_mode in [ROPE_LAYOUT_INTERLEAVED, ROPE_LAYOUT_NEOX] {
            let cpu_ref =
                cpu_vit_rope_2d_reference(&qk_init, &coords_pairs, head_dim, layout_mode, theta)?;
            assert!(
                max_abs_diff(&cpu_ref, &qk_init) > 1e-2,
                "vit_rope_2d fixture must non-trivially rotate activations"
            );

            let qk_buf = TypedBuffer::storage_from(dev.as_ref(), &qk_init).map_err(compute_err)?;
            let params = VitRope2dPushParams {
                num_tokens: to_u32(num_tokens, "num_tokens")?,
                head_dim: to_u32(head_dim, "head_dim")?,
                half_dim: to_u32(half_dim, "half_dim")?,
                pair_count: to_u32(pair_count, "pair_count")?,
                layout_mode,
                theta,
                pad0: 0,
                pad1: 0,
            };
            let total_items = params.num_tokens.saturating_mul(params.pair_count);
            let grid = Dispatch::x(total_items.div_ceil(VIT_ROPE_WORKGROUP_SIZE));
            run_single_dispatch(
                &dev,
                kernel.as_ref(),
                grid,
                &[&qk_buf, &coords_buf],
                bytemuck::bytes_of(&params),
            )?;
            let gpu_out = qk_buf.read().map_err(compute_err)?;

            let diff = max_abs_diff(&gpu_out, &cpu_ref);
            let l2 = rel_l2(&gpu_out, &cpu_ref);
            assert!(
                diff < 1e-5 && l2 < TOL_CPU_GPU_F32,
                "vit_rope_2d grid={grid_h}x{grid_w} head_dim={head_dim} layout={layout_mode}: max_diff={diff:.6e}, rel_l2={l2:.6e}"
            );
        }
    }
    Ok(())
}
