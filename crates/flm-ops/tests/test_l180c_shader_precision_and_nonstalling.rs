// verification-level: V5
//! V5 Vulkan GPU integration tests for `L180.C` shader precision, barrier/subgroup paths, dynamic
//! Split-K MLA `num_splits`, deduplicated `gemm_4bit_tiled*`, and non-stalling `record_*` APIs.
#![cfg(all(test, feature = "vulkan", not(target_arch = "wasm32")))]

use std::{fmt::Display, sync::Arc};

use flm_common::{DType, Error, Result, Shape, WeightScheme};
use flm_ops::{
    coop_matrix_qmm::{QmmBackendVariant, record_coop_matrix_or_fallback_qmm},
    kernels::{
        attention_gqa::{
            AttentionGqaParams, COOPMAT_FA_TILE_BR, GQA_ATTENTION_WORKGROUP_SIZE,
            GQA_HEAD_GROUP_FLAG, GqaParams, ID_GQA_DECODE, attention_gqa_coopmat_gpu,
            compile_attention_gqa_coopmat_kernel_typed, gqa_decode_cpu, gqa_prefill_cpu,
        },
        gemm::{
            GEMM_TILED_M, GEMM_TILED_M16_M, GEMM_TILED_M16_N, GEMM_TILED_M24_M, GEMM_TILED_M24_N,
            GEMM_TILED_M48_M, GEMM_TILED_M48_N, GEMM_TILED_N, GemmCpuInputs, GemmParams,
            GemmTensors, gemm_cpu, get_or_compile_gemm_4bit_packed_kernel,
            get_or_compile_gemm_4bit_tiled_kernel, get_or_compile_gemm_4bit_tiled_m16_kernel,
            get_or_compile_gemm_4bit_tiled_m24_kernel, get_or_compile_gemm_4bit_tiled_m48_kernel,
            record_gemm_gpu,
        },
        kda::{
            ID_KDA_CHUNK, ID_KDA_NORM_QK, ID_KDA_RECURRENT, KDA_HEAD_DIM, KDA_NUM_HEADS,
            KDA_WORKGROUP_SIZE, KdaChunkInputs, KdaNormQkParams, KdaTensors, kda_chunk_cpu,
            kda_chunk_gpu, kda_norm_qk_cpu, kda_recurrent_cpu, kda_recurrent_gpu,
        },
        kquant_blocks::{encode_q4_k_blocks, encode_q6_k_blocks},
        mla::{
            MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_NUM_HEADS, MLA_QK_HEAD_DIM,
            MLA_QK_NOPE_DIM, MLA_V_HEAD_DIM, MlaReduceParams, MlaSplitKParams,
            compile_mla_decode_reduce_indirect_kernel, compile_mla_decode_splitk_kernels,
            get_or_compile_mla_q4_kernels, mla_decode_splitk_gpu,
            mla_decode_splitk_preprojected_cpu, mla_splitk_num_splits,
            preproject_mla_q_absorbed_cpu,
        },
        q8_1::compile_quantize_q8_1_kernel,
        qgemm::QUANT_GROUP_SIZE,
        qmv_kquant::{
            KquantMatmulTensors, compile_mmq_kquant_kernel, compile_qmv_kquant_kernel,
            kquant_bytes_to_words, kquant_matmul_cpu, mmq_kquant_gpu, mmq_kquant_scratch_words,
            qmv_kquant_gpu, record_mmq_kquant, record_qmv_kquant,
        },
    },
    registry::KernelRegistry,
    shader,
    tensor::GpuTensor,
};
use flm_quant::{BlockQ4_K, BlockQ6_K};
use gpu_compute::{
    CommandStream, ComputeDevice, ComputeKernel, Dispatch, KernelSpec, Stage, TypedBuffer,
    vulkan::Context,
};
use half::f16;

const LCG_MUL: u64 = 6_364_136_223_846_793_005;
const LCG_INC: u64 = 1_442_695_040_888_963_407;
const LCG_INV_U16: f32 = 1.0 / 65_536.0;

const COOPMAT_SEQ_LEN: u32 = 160;
const COOPMAT_NUM_HEADS: u32 = 4;
const COOPMAT_NUM_KV_HEADS: u32 = 2;
const COOPMAT_HEAD_DIM: u32 = 64;
const COOPMAT_SOFTCAP: f32 = 30.0;
const COOPMAT_SLIDING_WINDOW: u32 = 96;
const COOPMAT_F32_MAX_DIFF: f32 = 2e-5;
const COOPMAT_F16_MAX_DIFF: f32 = 6e-3;
const COOPMAT_VALUE_AMPLITUDE: f32 = 1.5;
const COOPMAT_CHANNEL_BIAS: f32 = 1.25;

const GQA_GROUP_SEQ_LEN: u32 = 192;
const GQA_GROUP_NUM_HEADS: u32 = 8;
const GQA_GROUP_NUM_KV_HEADS: u32 = 2;
const GQA_GROUP_HEAD_DIM: u32 = 128;
const GQA_GROUP_SOFTCAP: f32 = 20.0;
const GQA_GROUP_WINDOW: u32 = 112;
const GQA_GROUP_TOL: f32 = 2e-5;
const GQA_PORTABLE_SUBGROUP_TOL: f32 = 5e-6;
const GQA_DECODE_ENTRY: &str = "gqa_decode_kernel";

const KDA_RECURRENT_STEPS: u64 = 6;
const KDA_CHUNK_SEQ_LEN: usize = 12;
const KDA_NORM_EPS: f32 = 1e-6;
const KDA_TOL: f32 = 5e-5;
const KDA_SUBGROUP_VS_PORTABLE_TOL: f32 = 2e-5;
const KDA_RECURRENT_ENTRY: &str = "kda_recurrent_kernel";
const KDA_CHUNK_ENTRY: &str = "kda_chunk_kernel";
const KDA_NORM_ENTRY: &str = "kda_norm_qk_kernel";

const GEMM_K: usize = 128;
const GEMM_N: usize = 96;
const GEMM_ACCUMULATE_BIT: u32 = 0x8000_0000;
const GEMM_UNTILED_TILE: u32 = 16;
const GEMM_M_CASES: [usize; 5] = [13, 21, 29, 45, 19];
const GEMM_TOL: f32 = 2e-4;
const BF16_HIGH_SHIFT: u32 = 16;
const NIBBLES_PER_WORD: usize = 8;
const NIBBLE_BITS: usize = 4;
const Q4_LEVELS: u8 = 16;
const Q4_SCALE_DIVISOR: f32 = 15.0;

const SPLITK_MAX_SEQ: usize = 520;
const SPLITK_TEST_LENS: [usize; 11] = [1, 17, 128, 255, 256, 257, 384, 511, 512, 513, 520];
const SPLITK_CPU_TOL: f32 = 2e-4;
const SPLITK_EXACT_TOL: f32 = 0.0;
const SPLITK_Q4_REDUCE_TOL: f32 = 1e-5;
const SPLITK_LSE_PAIR: usize = 2;
const SPLITK_POISON_LSE: f32 = 80.0;
const SPLITK_POISON_LATENT: f32 = 999.0;
const STEP_WORDS_LEN: usize = 8;

const KQUANT_IN: usize = 256;
const KQUANT_OUT: usize = 32;
const KQUANT_BATCH_M: usize = 6;
const KQUANT_QMV_CPU_TOL: f32 = 5e-4;
const KQUANT_MMQ_Q8_1_CPU_TOL: f32 = 0.08;
const RECORD_VS_SYNC_EXACT_TOL: f32 = 0.0;
const NONSTALL_GEMM_M: usize = 16;
const NONSTALL_GEMM_N: usize = 64;
const NONSTALL_GEMM_K: usize = 128;
const EXPECTED_BUFFERED_DISPATCHES: usize = 5;

const SEED_COOPMAT: u64 = 0x180C_0001;
const SEED_GQA_GROUP: u64 = 0x180C_0002;
const SEED_KDA: u64 = 0x180C_0003;
const SEED_GEMM: u64 = 0x180C_0004;
const SEED_MLA_SPLITK: u64 = 0x180C_0005;
const SEED_NONSTALL: u64 = 0x180C_0006;

fn cerr(err: impl Display) -> Error {
    Error::Compute(err.to_string())
}

fn to_u32(val: usize) -> Result<u32> {
    u32::try_from(val).map_err(cerr)
}

fn inv_sqrt_u32(dim: u32) -> Result<f32> {
    let dim_u16 = u16::try_from(dim).map_err(cerr)?;
    Ok(f32::from(dim_u16).powf(-0.5))
}

fn vulkan_device() -> Result<Arc<dyn ComputeDevice>> {
    let ctx = Context::new().map_err(cerr)?;
    assert!(
        ctx.caps().subgroup.supports_basic && ctx.caps().subgroup.supports_arithmetic,
        "L180.C V5 test requires Vulkan subgroup arithmetic support"
    );
    Ok(Arc::new(ctx))
}

const fn next_u16(state: &mut u64) -> u16 {
    *state = state.wrapping_mul(LCG_MUL).wrapping_add(LCG_INC);
    let [_, _, _, _, _, _, b6, b7] = state.to_le_bytes();
    u16::from_le_bytes([b6, b7])
}

fn seeded_f32s(seed: u64, len: usize, amplitude: f32) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let unit = f32::from(next_u16(&mut state)) * LCG_INV_U16;
        out.push((unit * 2.0 - 1.0) * amplitude);
    }
    out
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    assert_eq!(lhs.len(), rhs.len(), "slice length mismatch");
    lhs.iter().zip(rhs.iter()).fold(0.0_f32, |acc, (&a, &b)| {
        assert!(a.is_finite() && b.is_finite(), "non-finite value");
        acc.max((a - b).abs())
    })
}

fn nearest_nibble(scaled: f32) -> u32 {
    let mut best = 0_u8;
    let mut best_err = f32::INFINITY;
    for level in 0..Q4_LEVELS {
        let err = (scaled - f32::from(level)).abs();
        if err < best_err {
            best_err = err;
            best = level;
        }
    }
    u32::from(best)
}

struct Affine4Packed {
    w_q: Vec<u32>,
    scales: Vec<f32>,
    biases: Vec<f32>,
    packed_sb: Vec<u32>,
}

fn quantize_affine4_bf16_sb(weights: &[f32], rows: usize, cols: usize) -> Affine4Packed {
    assert_eq!(weights.len(), rows * cols);
    assert!(cols.is_multiple_of(QUANT_GROUP_SIZE));
    let groups_total = weights.len().div_euclid(QUANT_GROUP_SIZE);
    let mut w_q = Vec::with_capacity(weights.len().div_euclid(NIBBLES_PER_WORD));
    let mut scales = Vec::with_capacity(groups_total);
    let mut biases = Vec::with_capacity(groups_total);
    let mut packed_sb = Vec::with_capacity(groups_total);

    for grp in weights.as_chunks::<QUANT_GROUP_SIZE>().0 {
        let min_v = grp.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = grp.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let s_bits = half::bf16::from_f32((max_v - min_v) / Q4_SCALE_DIVISOR).to_bits();
        let b_bits = half::bf16::from_f32(min_v).to_bits();
        let s_f32 = f32::from_bits(u32::from(s_bits) << BF16_HIGH_SHIFT);
        let b_f32 = f32::from_bits(u32::from(b_bits) << BF16_HIGH_SHIFT);
        scales.push(s_f32);
        biases.push(b_f32);
        packed_sb.push(u32::from(s_bits) | (u32::from(b_bits) << BF16_HIGH_SHIFT));
        let inv = if s_f32 > 0.0 { 1.0 / s_f32 } else { 0.0 };
        for word_chunk in grp.as_chunks::<NIBBLES_PER_WORD>().0 {
            let mut packed = 0_u32;
            for (lane, &val) in word_chunk.iter().enumerate() {
                packed |= nearest_nibble((val - b_f32) * inv) << (lane * NIBBLE_BITS);
            }
            w_q.push(packed);
        }
    }
    Affine4Packed {
        w_q,
        scales,
        biases,
        packed_sb,
    }
}

/// Verifies `attention_gqa_coopmat` keeps exact `f32` running tile accumulators across multi-tile
/// causal, sliding-window, and softcap histories for both `F32` and `F16` activations.
#[test]
fn test_l180c_attention_gqa_coopmat_multi_tile_f32_accumulator_precision() -> Result<()> {
    let dev = vulkan_device()?;
    let seq = COOPMAT_SEQ_LEN as usize;
    let hd = COOPMAT_HEAD_DIM as usize;
    let q_len = seq * (COOPMAT_NUM_HEADS as usize) * hd;
    let kv_len = seq * (COOPMAT_NUM_KV_HEADS as usize) * hd;
    let q_host = seeded_f32s(SEED_COOPMAT, q_len, COOPMAT_VALUE_AMPLITUDE);
    let k_host = seeded_f32s(SEED_COOPMAT ^ 0x11, kv_len, COOPMAT_VALUE_AMPLITUDE);
    let mut v_host = seeded_f32s(SEED_COOPMAT ^ 0x22, kv_len, COOPMAT_VALUE_AMPLITUDE);
    for (idx, val) in v_host.iter_mut().enumerate() {
        *val += if (idx % hd).is_multiple_of(2) {
            COOPMAT_CHANNEL_BIAS
        } else {
            -COOPMAT_CHANNEL_BIAS
        };
    }

    let scale = inv_sqrt_u32(COOPMAT_HEAD_DIM)?;
    for (softcap, window) in [(0.0_f32, 0_u32), (COOPMAT_SOFTCAP, COOPMAT_SLIDING_WINDOW)] {
        let gqa_params = GqaParams {
            seq_len: COOPMAT_SEQ_LEN,
            num_heads: COOPMAT_NUM_HEADS,
            num_kv_heads: COOPMAT_NUM_KV_HEADS,
            head_dim: COOPMAT_HEAD_DIM,
            scale,
            softcap,
            sliding_window: window,
        };
        let coop_params = AttentionGqaParams {
            seq_len: COOPMAT_SEQ_LEN,
            num_heads: COOPMAT_NUM_HEADS,
            num_kv_heads: COOPMAT_NUM_KV_HEADS,
            head_dim: COOPMAT_HEAD_DIM,
            scale,
            softcap,
            sliding_window: window,
            mask_opt_skip_flags: 0,
        };
        let mut cpu_ref = vec![0.0_f32; q_len];
        gqa_prefill_cpu(&q_host, &k_host, &v_host, &gqa_params, &mut cpu_ref)?;

        let coop_f32 = compile_attention_gqa_coopmat_kernel_typed(dev.as_ref(), DType::F32)?;
        let q_gpu = GpuTensor::from_f32(Arc::clone(&dev), Shape::new(&[q_len])?, &q_host)?;
        let k_gpu = GpuTensor::from_f32(Arc::clone(&dev), Shape::new(&[kv_len])?, &k_host)?;
        let v_gpu = GpuTensor::from_f32(Arc::clone(&dev), Shape::new(&[kv_len])?, &v_host)?;
        let out_gpu = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::new(&[q_len])?)?;
        attention_gqa_coopmat_gpu(&*coop_f32, &q_gpu, &k_gpu, &v_gpu, &out_gpu, coop_params)?;
        let diff_f32 = max_abs_diff(&out_gpu.read_f32()?, &cpu_ref);
        assert!(
            diff_f32 <= COOPMAT_F32_MAX_DIFF,
            "attention_gqa_coopmat F32 diff={diff_f32} > {COOPMAT_F32_MAX_DIFF}"
        );

        if dev.caps().supports_f16 {
            let diff_f16 =
                run_coopmat_f16(&dev, (&q_host, &k_host, &v_host), coop_params, &cpu_ref)?;
            assert!(
                diff_f16 <= COOPMAT_F16_MAX_DIFF,
                "attention_gqa_coopmat F16 diff={diff_f16} > {COOPMAT_F16_MAX_DIFF}"
            );
        }
    }
    Ok(())
}

fn run_coopmat_f16(
    dev: &Arc<dyn ComputeDevice>,
    (q_host, k_host, v_host): (&[f32], &[f32], &[f32]),
    params: AttentionGqaParams,
    cpu_ref: &[f32],
) -> Result<f32> {
    let kernel = compile_attention_gqa_coopmat_kernel_typed(dev.as_ref(), DType::F16)?;
    let to_bits = |xs: &[f32]| -> Vec<u16> {
        xs.iter()
            .copied()
            .map(|v| f16::from_f32(v).to_bits())
            .collect()
    };
    let q_buf = TypedBuffer::<u16>::storage_from(dev.as_ref(), &to_bits(q_host)).map_err(cerr)?;
    let k_buf = TypedBuffer::<u16>::storage_from(dev.as_ref(), &to_bits(k_host)).map_err(cerr)?;
    let v_buf = TypedBuffer::<u16>::storage_from(dev.as_ref(), &to_bits(v_host)).map_err(cerr)?;
    let out_buf = TypedBuffer::<u16>::storage(dev.as_ref(), q_host.len()).map_err(cerr)?;
    let num_q_tiles = params.seq_len.div_ceil(COOPMAT_FA_TILE_BR);
    let mut cmd = CommandStream::recording(Arc::clone(dev)).map_err(cerr)?;
    cmd.dispatch_pushed(
        kernel.as_ref(),
        Dispatch::new(params.num_heads, num_q_tiles, 1),
        &[&q_buf, &k_buf, &v_buf, &out_buf],
        &params,
    )
    .map_err(cerr)?;
    cmd.barrier(Stage::Compute, Stage::Host).map_err(cerr)?;
    cmd.submit_and_wait().map_err(cerr)?;
    let got: Vec<f32> = out_buf
        .read()
        .map_err(cerr)?
        .into_iter()
        .map(|bits| f16::from_bits(bits).to_f32())
        .collect();
    Ok(max_abs_diff(&got, cpu_ref))
}

/// Verifies reduced-barrier `gqa_decode_kv_group` subgroup vs portable and CPU `f32` parity.
#[test]
fn test_l180c_gqa_decode_kv_group_subgroup_and_portable_parity() -> Result<()> {
    let dev = vulkan_device()?;
    let compile_variant = |subgroup: bool| -> Result<Arc<dyn ComputeKernel>> {
        let wgsl = shader::attention_gqa::Params::builder()
            .scalar(shader::attention_gqa::Scalar::F32)
            .workgroup_size(GQA_ATTENTION_WORKGROUP_SIZE)
            .subgroup(subgroup)
            .build()
            .expand()
            .map_err(cerr)?;
        dev.compile(&KernelSpec::new(ID_GQA_DECODE, &wgsl).with_entry_point(GQA_DECODE_ENTRY))
            .map_err(cerr)
    };
    let kernel_sg = compile_variant(true)?;
    let kernel_port = compile_variant(false)?;

    let q_len = (GQA_GROUP_NUM_HEADS * GQA_GROUP_HEAD_DIM) as usize;
    let kv_len = (GQA_GROUP_SEQ_LEN * GQA_GROUP_NUM_KV_HEADS * GQA_GROUP_HEAD_DIM) as usize;
    let q_host = seeded_f32s(SEED_GQA_GROUP, q_len, 1.0);
    let k_host = seeded_f32s(SEED_GQA_GROUP ^ 0x33, kv_len, 1.0);
    let v_host = seeded_f32s(SEED_GQA_GROUP ^ 0x44, kv_len, 1.0);
    let q_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &q_host).map_err(cerr)?;
    let k_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &k_host).map_err(cerr)?;
    let v_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &v_host).map_err(cerr)?;

    let scale = inv_sqrt_u32(GQA_GROUP_HEAD_DIM)?;
    for (softcap, window) in [(0.0_f32, 0_u32), (GQA_GROUP_SOFTCAP, GQA_GROUP_WINDOW)] {
        let cpu_params = GqaParams {
            seq_len: GQA_GROUP_SEQ_LEN,
            num_heads: GQA_GROUP_NUM_HEADS,
            num_kv_heads: GQA_GROUP_NUM_KV_HEADS,
            head_dim: GQA_GROUP_HEAD_DIM,
            scale,
            softcap,
            sliding_window: window,
        };
        let mut cpu_out = vec![0.0_f32; q_len];
        gqa_decode_cpu(&q_host, &k_host, &v_host, &cpu_params, &mut cpu_out)?;
        let gpu_params = GqaParams {
            sliding_window: window | GQA_HEAD_GROUP_FLAG,
            ..cpu_params
        };
        let run = |kernel: &dyn ComputeKernel| -> Result<Vec<f32>> {
            let out_buf = TypedBuffer::<f32>::storage(dev.as_ref(), q_len).map_err(cerr)?;
            let mut cmd = CommandStream::recording(Arc::clone(&dev)).map_err(cerr)?;
            cmd.dispatch_pushed(
                kernel,
                Dispatch::x(GQA_GROUP_NUM_KV_HEADS),
                &[&q_buf, &k_buf, &v_buf, &out_buf],
                &gpu_params,
            )
            .map_err(cerr)?;
            cmd.barrier(Stage::Compute, Stage::Host).map_err(cerr)?;
            cmd.submit_and_wait().map_err(cerr)?;
            out_buf.read().map_err(cerr)
        };
        let sg_out = run(kernel_sg.as_ref())?;
        let port_out = run(kernel_port.as_ref())?;
        assert!(max_abs_diff(&sg_out, &cpu_out) <= GQA_GROUP_TOL);
        assert!(max_abs_diff(&port_out, &cpu_out) <= GQA_GROUP_TOL);
        assert!(max_abs_diff(&sg_out, &port_out) <= GQA_PORTABLE_SUBGROUP_TOL);
    }
    Ok(())
}

/// Verifies `kda.tmpl.wgsl` and `kda_norm_qk.tmpl.wgsl` subgroup vs portable and CPU parity.
#[test]
fn test_l180c_kda_subgroup_vs_portable_and_cpu_parity() -> Result<()> {
    let dev = vulkan_device()?;
    let heads_u32 = to_u32(KDA_NUM_HEADS)?;
    let dim_u32 = to_u32(KDA_HEAD_DIM)?;
    let compile_kda = |subgroup: bool| -> Result<(Arc<dyn ComputeKernel>, Arc<dyn ComputeKernel>)> {
        let wgsl = shader::kda::Params::builder()
            .scalar(shader::kda::Scalar::F32)
            .workgroup_size(KDA_WORKGROUP_SIZE)
            .subgroup(subgroup)
            .build()
            .expand()
            .map_err(cerr)?;
        let rec = dev
            .compile(
                &KernelSpec::new(ID_KDA_RECURRENT, &wgsl).with_entry_point(KDA_RECURRENT_ENTRY),
            )
            .map_err(cerr)?;
        let chk = dev
            .compile(&KernelSpec::new(ID_KDA_CHUNK, &wgsl).with_entry_point(KDA_CHUNK_ENTRY))
            .map_err(cerr)?;
        Ok((rec, chk))
    };
    let (rec_sg, chk_sg) = compile_kda(true)?;
    let (rec_pt, chk_pt) = compile_kda(false)?;
    verify_kda_recurrent(&dev, rec_sg.as_ref(), rec_pt.as_ref())?;
    verify_kda_chunk(&dev, chk_sg.as_ref(), chk_pt.as_ref())?;
    verify_kda_norm_qk_subgroup(&dev, heads_u32, dim_u32)
}

fn verify_kda_recurrent(
    dev: &Arc<dyn ComputeDevice>,
    rec_sg: &dyn ComputeKernel,
    rec_pt: &dyn ComputeKernel,
) -> Result<()> {
    let vec_dim = KDA_NUM_HEADS * KDA_HEAD_DIM;
    let state_len = KDA_NUM_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM;
    let init_state = seeded_f32s(SEED_KDA, state_len, 0.05);
    let mut cpu_state = init_state.clone();
    let st_sg = GpuTensor::from_f32(Arc::clone(dev), Shape::new(&[state_len])?, &init_state)?;
    let st_pt = GpuTensor::from_f32(Arc::clone(dev), Shape::new(&[state_len])?, &init_state)?;

    for step in 0..KDA_RECURRENT_STEPS {
        let s = SEED_KDA.wrapping_add((step + 1) * 0x101);
        let q_vec = seeded_f32s(s, vec_dim, 0.4);
        let k_vec = seeded_f32s(s ^ 1, vec_dim, 0.4);
        let v_vec = seeded_f32s(s ^ 2, vec_dim, 0.4);
        let decay: Vec<f32> = seeded_f32s(s ^ 3, vec_dim, 0.5)
            .into_iter()
            .map(|x| -x.abs() - 0.1)
            .collect();
        let beta: Vec<f32> = seeded_f32s(s ^ 4, KDA_NUM_HEADS, 0.4)
            .into_iter()
            .map(|x| x.abs() + 0.05)
            .collect();
        let mut cpu_out = vec![0.0_f32; vec_dim];
        kda_recurrent_cpu(
            &q_vec,
            &k_vec,
            &v_vec,
            &decay,
            &beta,
            &mut cpu_state,
            &mut cpu_out,
        );

        let q_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::new(&[vec_dim])?, &q_vec)?;
        let k_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::new(&[vec_dim])?, &k_vec)?;
        let v_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::new(&[vec_dim])?, &v_vec)?;
        let d_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::new(&[vec_dim])?, &decay)?;
        let b_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::new(&[KDA_NUM_HEADS])?, &beta)?;
        let out_sg = GpuTensor::alloc_f32(Arc::clone(dev), Shape::new(&[vec_dim])?)?;
        let out_pt = GpuTensor::alloc_f32(Arc::clone(dev), Shape::new(&[vec_dim])?)?;
        for (kernel, st, out) in [(rec_sg, &st_sg, &out_sg), (rec_pt, &st_pt, &out_pt)] {
            kda_recurrent_gpu(
                kernel,
                &KdaTensors {
                    q: &q_gpu,
                    k: &k_gpu,
                    v: &v_gpu,
                    decay: &d_gpu,
                    beta: &b_gpu,
                    state: st,
                    out,
                },
            )?;
        }
        let sg_v = out_sg.read_f32()?;
        let pt_v = out_pt.read_f32()?;
        assert!(max_abs_diff(&sg_v, &cpu_out) <= KDA_TOL);
        assert!(max_abs_diff(&sg_v, &pt_v) <= KDA_SUBGROUP_VS_PORTABLE_TOL);
    }
    let final_sg = st_sg.read_f32()?;
    assert!(max_abs_diff(&final_sg, &cpu_state) <= KDA_TOL);
    assert!(max_abs_diff(&final_sg, &st_pt.read_f32()?) <= KDA_SUBGROUP_VS_PORTABLE_TOL);
    Ok(())
}

fn verify_kda_chunk(
    dev: &Arc<dyn ComputeDevice>,
    chk_sg: &dyn ComputeKernel,
    chk_pt: &dyn ComputeKernel,
) -> Result<()> {
    let vec_dim = KDA_NUM_HEADS * KDA_HEAD_DIM;
    let seq_dim = KDA_CHUNK_SEQ_LEN * vec_dim;
    let state_len = KDA_NUM_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM;
    let init_state = seeded_f32s(SEED_KDA ^ 0x99, state_len, 0.05);
    let q_seq = seeded_f32s(SEED_KDA ^ 0xAA, seq_dim, 0.35);
    let k_seq = seeded_f32s(SEED_KDA ^ 0xBB, seq_dim, 0.35);
    let v_seq = seeded_f32s(SEED_KDA ^ 0xCC, seq_dim, 0.35);
    let decay: Vec<f32> = seeded_f32s(SEED_KDA ^ 0xDD, seq_dim, 0.4)
        .into_iter()
        .map(|x| -x.abs() - 0.1)
        .collect();
    let beta: Vec<f32> = seeded_f32s(SEED_KDA ^ 0xEE, KDA_CHUNK_SEQ_LEN * KDA_NUM_HEADS, 0.3)
        .into_iter()
        .map(|x| x.abs() + 0.05)
        .collect();
    let mut cpu_state = init_state.clone();
    let mut cpu_out = vec![0.0_f32; seq_dim];
    kda_chunk_cpu(&mut KdaChunkInputs {
        q: &q_seq,
        k: &k_seq,
        v: &v_seq,
        decay: &decay,
        beta: &beta,
        state: &mut cpu_state,
        out: &mut cpu_out,
        seq_len: KDA_CHUNK_SEQ_LEN,
    });
    let q_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::new(&[seq_dim])?, &q_seq)?;
    let k_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::new(&[seq_dim])?, &k_seq)?;
    let v_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::new(&[seq_dim])?, &v_seq)?;
    let d_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::new(&[seq_dim])?, &decay)?;
    let b_gpu = GpuTensor::from_f32(Arc::clone(dev), Shape::new(&[beta.len()])?, &beta)?;
    let st_sg = GpuTensor::from_f32(Arc::clone(dev), Shape::new(&[state_len])?, &init_state)?;
    let st_pt = GpuTensor::from_f32(Arc::clone(dev), Shape::new(&[state_len])?, &init_state)?;
    let out_sg = GpuTensor::alloc_f32(Arc::clone(dev), Shape::new(&[seq_dim])?)?;
    let out_pt = GpuTensor::alloc_f32(Arc::clone(dev), Shape::new(&[seq_dim])?)?;
    for (kernel, st, out) in [(chk_sg, &st_sg, &out_sg), (chk_pt, &st_pt, &out_pt)] {
        kda_chunk_gpu(
            kernel,
            &KdaTensors {
                q: &q_gpu,
                k: &k_gpu,
                v: &v_gpu,
                decay: &d_gpu,
                beta: &b_gpu,
                state: st,
                out,
            },
            KDA_CHUNK_SEQ_LEN,
        )?;
    }
    let sg_v = out_sg.read_f32()?;
    assert!(max_abs_diff(&sg_v, &cpu_out) <= KDA_TOL);
    assert!(max_abs_diff(&sg_v, &out_pt.read_f32()?) <= KDA_SUBGROUP_VS_PORTABLE_TOL);
    Ok(())
}

fn verify_kda_norm_qk_subgroup(
    dev: &Arc<dyn ComputeDevice>,
    heads_u32: u32,
    dim_u32: u32,
) -> Result<()> {
    let wgsl = shader::kda_norm_qk::Params::builder()
        .scalar(shader::kda_norm_qk::Scalar::F32)
        .workgroup_size(KDA_WORKGROUP_SIZE)
        .subgroup(true)
        .build()
        .expand()
        .map_err(cerr)?;
    let kernel = dev
        .compile(&KernelSpec::new(ID_KDA_NORM_QK, &wgsl).with_entry_point(KDA_NORM_ENTRY))
        .map_err(cerr)?;
    let vec_dim = KDA_NUM_HEADS * KDA_HEAD_DIM;
    let mut q_cpu = seeded_f32s(SEED_KDA ^ 0x55, vec_dim, 1.2);
    let mut k_cpu = seeded_f32s(SEED_KDA ^ 0x66, vec_dim, 1.2);
    let q_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &q_cpu).map_err(cerr)?;
    let k_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &k_cpu).map_err(cerr)?;
    let scale = inv_sqrt_u32(dim_u32)?;
    kda_norm_qk_cpu(
        &mut q_cpu,
        &mut k_cpu,
        KDA_NUM_HEADS,
        KDA_HEAD_DIM,
        scale,
        KDA_NORM_EPS,
    );
    let params = KdaNormQkParams {
        num_heads: heads_u32,
        head_dim: dim_u32,
        scale,
        eps: KDA_NORM_EPS,
        use_rms_norm: 0,
    };
    let mut cmd = CommandStream::recording(Arc::clone(dev)).map_err(cerr)?;
    cmd.dispatch_pushed(
        kernel.as_ref(),
        Dispatch::x(heads_u32),
        &[&q_buf, &k_buf],
        &params,
    )
    .map_err(cerr)?;
    cmd.barrier(Stage::Compute, Stage::Host).map_err(cerr)?;
    cmd.submit_and_wait().map_err(cerr)?;
    assert!(max_abs_diff(&q_buf.read().map_err(cerr)?, &q_cpu) <= KDA_TOL);
    assert!(max_abs_diff(&k_buf.read().map_err(cerr)?, &k_cpu) <= KDA_TOL);
    Ok(())
}

/// Verifies deduplicated `gemm_4bit_tiled*` (`M16`, `M24`, `M32`, `M48`, `gemm_4bit_packed`)
/// via `include/gemm_tiled_core.tmpl.wgsl` in overwrite and residual-accumulate modes.
#[test]
fn test_l180c_deduplicated_gemm_4bit_tiled_variants_parity() -> Result<()> {
    let dev = vulkan_device()?;
    let quant = quantize_affine4_bf16_sb(
        &seeded_f32s(SEED_GEMM, GEMM_N * GEMM_K, 0.8),
        GEMM_N,
        GEMM_K,
    );
    let wq_buf = TypedBuffer::<u32>::storage_from(dev.as_ref(), &quant.w_q).map_err(cerr)?;
    let sb_buf = TypedBuffer::<u32>::storage_from(dev.as_ref(), &quant.packed_sb).map_err(cerr)?;
    let variants = [
        (
            get_or_compile_gemm_4bit_tiled_m16_kernel(&dev, DType::F32)?,
            GEMM_TILED_M16_M,
            GEMM_TILED_M16_N,
        ),
        (
            get_or_compile_gemm_4bit_tiled_m24_kernel(&dev, DType::F32)?,
            GEMM_TILED_M24_M,
            GEMM_TILED_M24_N,
        ),
        (
            get_or_compile_gemm_4bit_tiled_kernel(&dev, DType::F32)?,
            GEMM_TILED_M,
            GEMM_TILED_N,
        ),
        (
            get_or_compile_gemm_4bit_tiled_m48_kernel(&dev, DType::F32)?,
            GEMM_TILED_M48_M,
            GEMM_TILED_M48_N,
        ),
        (
            get_or_compile_gemm_4bit_packed_kernel(&dev, DType::F32)?,
            GEMM_UNTILED_TILE,
            GEMM_UNTILED_TILE,
        ),
    ];
    let n_u32 = to_u32(GEMM_N)?;
    let k_u32 = to_u32(GEMM_K)?;

    for (idx, ((kernel, tile_m, tile_n), rows)) in variants.iter().zip(GEMM_M_CASES).enumerate() {
        let step = u64::try_from(idx).map_err(cerr)?;
        let a_host = seeded_f32s(SEED_GEMM.wrapping_add(step + 10), rows * GEMM_K, 0.9);
        let init_c = seeded_f32s(SEED_GEMM.wrapping_add(step + 90), rows * GEMM_N, 0.5);
        let mut cpu_out = vec![0.0_f32; rows * GEMM_N];
        gemm_cpu(&mut GemmCpuInputs {
            a: &a_host,
            w_q: &quant.w_q,
            scales: &quant.scales,
            biases: &quant.biases,
            proj_bias: None,
            out_c: &mut cpu_out,
            m: rows,
            n: GEMM_N,
            k: GEMM_K,
        })?;
        let m_u32 = to_u32(rows)?;
        let grid = Dispatch::xy(n_u32.div_ceil(*tile_n), m_u32.div_ceil(*tile_m));
        let a_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &a_host).map_err(cerr)?;
        let out_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &init_c).map_err(cerr)?;

        for (n_flag, expect_acc) in [(n_u32, false), (n_u32 | GEMM_ACCUMULATE_BIT, true)] {
            out_buf.write(&init_c).map_err(cerr)?;
            let mut cmd = CommandStream::recording(Arc::clone(&dev)).map_err(cerr)?;
            cmd.dispatch_pushed(
                kernel.as_ref(),
                grid,
                &[&a_buf, &wq_buf, &sb_buf, &out_buf],
                &GemmParams {
                    m: m_u32,
                    n: n_flag,
                    k: k_u32,
                },
            )
            .map_err(cerr)?;
            cmd.barrier(Stage::Compute, Stage::Host).map_err(cerr)?;
            cmd.submit_and_wait().map_err(cerr)?;
            let got = out_buf.read().map_err(cerr)?;
            if expect_acc {
                let want: Vec<f32> = init_c.iter().zip(&cpu_out).map(|(&r, &c)| r + c).collect();
                assert!(max_abs_diff(&got, &want) <= GEMM_TOL);
            } else {
                assert!(max_abs_diff(&got, &cpu_out) <= GEMM_TOL);
            }
        }
    }
    Ok(())
}

/// Verifies dynamic Split-K MLA (`INDIRECT_POS = true` on `mla_decode_splitk`,
/// `mla_decode_reduce`, and `mla_decode_reduce_q4`) across `seq_len` in `1..=520`.
#[test]
fn test_l180c_mla_dynamic_splitk_num_splits_across_boundaries() -> Result<()> {
    let dev = vulkan_device()?;
    let reg = KernelRegistry::new_for_device(Arc::clone(&dev))?;
    let (eager_sk, eager_red) = compile_mla_decode_splitk_kernels(dev.as_ref())?;
    let ind_sk = Arc::clone(&reg.decode_indirect_kernels()?.mla_decode_splitk);
    let ind_red = compile_mla_decode_reduce_indirect_kernel(dev.as_ref(), DType::F32)?;
    let q4 = get_or_compile_mla_q4_kernels(&dev)?;

    let q_host = seeded_f32s(SEED_MLA_SPLITK, MLA_NUM_HEADS * MLA_QK_HEAD_DIM, 0.3);
    let kv_host = seeded_f32s(
        SEED_MLA_SPLITK ^ 0x12,
        SPLITK_MAX_SEQ * MLA_LATENT_CACHE_DIM,
        0.3,
    );
    let kv_b_rows = MLA_NUM_HEADS * (MLA_QK_NOPE_DIM + MLA_V_HEAD_DIM);
    let kv_b_host = seeded_f32s(SEED_MLA_SPLITK ^ 0x34, kv_b_rows * MLA_KV_LORA_RANK, 0.15);
    let mut q_abs = vec![0.0_f32; MLA_NUM_HEADS * MLA_LATENT_CACHE_DIM];
    preproject_mla_q_absorbed_cpu(&q_host, &kv_b_host, &mut q_abs);

    let out_len = MLA_NUM_HEADS * MLA_V_HEAD_DIM;
    let max_splits = mla_splitk_num_splits(SPLITK_MAX_SEQ);
    assert_eq!(max_splits, 3);
    let max_splits_u32 = to_u32(max_splits)?;
    let heads_u32 = to_u32(MLA_NUM_HEADS)?;

    let q_gpu = GpuTensor::from_f32(Arc::clone(&dev), Shape::new(&[q_abs.len()])?, &q_abs)?;
    let kv_gpu = GpuTensor::from_f32(Arc::clone(&dev), Shape::new(&[kv_host.len()])?, &kv_host)?;
    let proj_gpu = GpuTensor::from_f32(
        Arc::clone(&dev),
        Shape::new(&[kv_b_host.len()])?,
        &kv_b_host,
    )?;
    let out_eager = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::new(&[out_len])?)?;
    let out_ind = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::new(&[out_len])?)?;

    let lse_poison = vec![SPLITK_POISON_LSE; max_splits * MLA_NUM_HEADS * SPLITK_LSE_PAIR];
    let lat_poison = vec![SPLITK_POISON_LATENT; max_splits * MLA_NUM_HEADS * MLA_KV_LORA_RANK];
    let p_lse = TypedBuffer::<f32>::storage_from(dev.as_ref(), &lse_poison).map_err(cerr)?;
    let p_lat = TypedBuffer::<f32>::storage_from(dev.as_ref(), &lat_poison).map_err(cerr)?;
    let step_words = TypedBuffer::<u32>::storage(dev.as_ref(), STEP_WORDS_LEN).map_err(cerr)?;

    let kvb_q4 = quantize_affine4_bf16_sb(&kv_b_host, kv_b_rows, MLA_KV_LORA_RANK);
    let q4_wq = TypedBuffer::<u32>::storage_from(dev.as_ref(), &kvb_q4.w_q).map_err(cerr)?;
    let q4_sb = TypedBuffer::<u32>::storage_from(dev.as_ref(), &kvb_q4.packed_sb).map_err(cerr)?;
    let out_q4_ref = TypedBuffer::<f32>::storage(dev.as_ref(), out_len).map_err(cerr)?;
    let out_q4_ind = TypedBuffer::<f32>::storage(dev.as_ref(), out_len).map_err(cerr)?;

    for seq_len in SPLITK_TEST_LENS {
        let mut cpu_out = vec![0.0_f32; out_len];
        mla_decode_splitk_preprojected_cpu(&q_abs, &kv_host, &kv_b_host, seq_len, &mut cpu_out);
        mla_decode_splitk_gpu(
            eager_sk.as_ref(),
            eager_red.as_ref(),
            &q_gpu,
            &kv_gpu,
            &proj_gpu,
            &out_eager,
            seq_len,
        )?;

        p_lse.write(&lse_poison).map_err(cerr)?;
        p_lat.write(&lat_poison).map_err(cerr)?;
        let words = [to_u32(seq_len - 1)?, to_u32(seq_len)?, 0, 0, 0, 0, 0, 0];
        step_words.write(&words).map_err(cerr)?;

        let mla_scale = inv_sqrt_u32(to_u32(MLA_QK_HEAD_DIM)?)?;
        let mut cmd = CommandStream::recording(Arc::clone(&dev)).map_err(cerr)?;
        cmd.dispatch_pushed(
            ind_sk.as_ref(),
            Dispatch::linear(max_splits_u32),
            &[&q_gpu, &kv_gpu, &p_lse, &p_lat, &step_words],
            &MlaSplitKParams {
                seq_len: 0,
                num_splits: max_splits_u32,
                scale: mla_scale,
                pad0: 0,
            },
        )
        .map_err(cerr)?;
        cmd.barrier_compute().map_err(cerr)?;
        cmd.dispatch_pushed(
            ind_red.as_ref(),
            Dispatch::linear(heads_u32),
            &[&p_lse, &p_lat, &proj_gpu, &out_ind, &step_words],
            &MlaReduceParams {
                num_splits: max_splits_u32,
                num_heads: heads_u32,
                pad0: 0,
                pad1: 0,
            },
        )
        .map_err(cerr)?;
        cmd.barrier_compute().map_err(cerr)?;
        let active_splits = to_u32(mla_splitk_num_splits(seq_len))?;
        cmd.dispatch_pushed(
            q4.reduce.as_ref(),
            Dispatch::linear(heads_u32),
            &[&p_lse, &p_lat, &q4_wq, &q4_sb, &out_q4_ref],
            &MlaReduceParams {
                num_splits: active_splits,
                num_heads: heads_u32,
                pad0: 0,
                pad1: 0,
            },
        )
        .map_err(cerr)?;
        cmd.dispatch_pushed(
            q4.reduce_indirect.as_ref(),
            Dispatch::linear(heads_u32),
            &[&p_lse, &p_lat, &q4_wq, &q4_sb, &out_q4_ind, &step_words],
            &MlaReduceParams {
                num_splits: max_splits_u32,
                num_heads: heads_u32,
                pad0: 0,
                pad1: 0,
            },
        )
        .map_err(cerr)?;
        cmd.barrier(Stage::Compute, Stage::Host).map_err(cerr)?;
        cmd.submit_and_wait().map_err(cerr)?;

        let ind_vec = out_ind.read_f32()?;
        assert!(max_abs_diff(&ind_vec, &out_eager.read_f32()?) <= SPLITK_EXACT_TOL);
        assert!(max_abs_diff(&ind_vec, &cpu_out) <= SPLITK_CPU_TOL);
        let q4_diff = max_abs_diff(
            &out_q4_ind.read().map_err(cerr)?,
            &out_q4_ref.read().map_err(cerr)?,
        );
        assert!(q4_diff <= SPLITK_Q4_REDUCE_TOL);
    }
    assert_eq!(size_of::<MlaSplitKParams>(), 4 * size_of::<u32>());
    Ok(())
}

fn build_seeded_kquant_payloads(seed: u64) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut rng = seed;
    let mut next_byte = || -> u8 {
        rng = rng.wrapping_mul(LCG_MUL).wrapping_add(LCG_INC);
        rng.to_le_bytes()[7]
    };
    let mut q4k = Vec::with_capacity(KQUANT_OUT);
    let mut q6k = Vec::with_capacity(KQUANT_OUT);
    for row in 0..KQUANT_OUT {
        let row_f = f32::from(u16::try_from(row).map_err(cerr)?);
        let mut scales4 = [0_u8; 12];
        scales4.fill_with(&mut next_byte);
        let mut qs = [0_u8; 128];
        qs.fill_with(&mut next_byte);
        q4k.push(BlockQ4_K {
            d: f16::from_f32(0.02 + row_f * 0.001).to_bits(),
            dmin: f16::from_f32(0.01 + row_f * 0.0005).to_bits(),
            scales: scales4,
            qs,
        });
        let mut ql = [0_u8; 128];
        ql.fill_with(&mut next_byte);
        let mut qh = [0_u8; 64];
        qh.fill_with(&mut next_byte);
        let mut scales6 = [0_i8; 16];
        scales6.fill_with(|| (next_byte() % 31).cast_signed() - 15);
        q6k.push(BlockQ6_K {
            ql,
            qh,
            scales: scales6,
            d: f16::from_f32(0.002 + row_f * 0.0001).to_bits(),
        });
    }
    Ok((encode_q4_k_blocks(&q4k), encode_q6_k_blocks(&q6k)))
}

/// Verifies non-stalling `record_qmv_kquant`, `record_mmq_kquant`, `record_gemm_gpu`, and
/// `record_coop_matrix_or_fallback_qmm` execute together in a single command submission.
#[test]
fn test_l180c_nonstalling_record_qmv_mmq_kquant_and_coop_qmm_single_submission() -> Result<()> {
    let dev = vulkan_device()?;
    let registry = KernelRegistry::new(Arc::clone(&dev))?;
    let (q4k_bytes, q6k_bytes) = build_seeded_kquant_payloads(SEED_NONSTALL)?;
    let q4k_words = kquant_bytes_to_words(&q4k_bytes);
    let q6k_words = kquant_bytes_to_words(&q6k_bytes);

    let act_single = seeded_f32s(SEED_NONSTALL ^ 0x20, KQUANT_IN, 0.8);
    let act_batch = seeded_f32s(SEED_NONSTALL ^ 0x30, KQUANT_BATCH_M * KQUANT_IN, 0.8);
    let bias = seeded_f32s(SEED_NONSTALL ^ 0x40, KQUANT_OUT, 0.25);

    let mut cpu_qmv = vec![0.0_f32; KQUANT_OUT];
    kquant_matmul_cpu(
        WeightScheme::Q4K,
        &q4k_bytes,
        &act_single,
        &mut cpu_qmv,
        (1, KQUANT_OUT, KQUANT_IN),
    )?;
    for (dst, &b) in cpu_qmv.iter_mut().zip(&bias) {
        *dst += b;
    }
    let mut cpu_mmq = vec![0.0_f32; KQUANT_BATCH_M * KQUANT_OUT];
    kquant_matmul_cpu(
        WeightScheme::Q6K,
        &q6k_bytes,
        &act_batch,
        &mut cpu_mmq,
        (KQUANT_BATCH_M, KQUANT_OUT, KQUANT_IN),
    )?;

    let k_qmv = compile_qmv_kquant_kernel(dev.as_ref(), WeightScheme::Q4K, DType::F32, true)?;
    let k_mmq = compile_mmq_kquant_kernel(dev.as_ref(), WeightScheme::Q6K, DType::F32, false)?;
    let k_q8 = compile_quantize_q8_1_kernel(dev.as_ref())?;

    let single_gpu = GpuTensor::from_f32(
        Arc::clone(&dev),
        Shape::new(&[act_single.len()])?,
        &act_single,
    )?;
    let batch_gpu = GpuTensor::from_f32(
        Arc::clone(&dev),
        Shape::new(&[act_batch.len()])?,
        &act_batch,
    )?;
    let wq4_gpu = GpuTensor::from_u32(
        Arc::clone(&dev),
        Shape::new(&[q4k_words.len()])?,
        &q4k_words,
    )?;
    let wq6_gpu = GpuTensor::from_u32(
        Arc::clone(&dev),
        Shape::new(&[q6k_words.len()])?,
        &q6k_words,
    )?;
    let bias_gpu = GpuTensor::from_f32(Arc::clone(&dev), Shape::new(&[bias.len()])?, &bias)?;
    let out_qmv = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::new(&[KQUANT_OUT])?)?;
    let out_mmq = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::new(&[cpu_mmq.len()])?)?;
    let q8_scratch = TypedBuffer::<u32>::storage(
        dev.as_ref(),
        mmq_kquant_scratch_words(KQUANT_BATCH_M, KQUANT_IN),
    )
    .map_err(cerr)?;

    let (ref_gemm, qmm_in, qmm_wq, qmm_s, qmm_b) = build_qmm_fixture(&dev)?;
    let out_coop = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::new(&[ref_gemm.len()])?)?;
    let out_gemm = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::new(&[ref_gemm.len()])?)?;

    let mut stream = CommandStream::recording(Arc::clone(&dev)).map_err(cerr)?;
    record_qmv_kquant(
        &mut stream,
        k_qmv.as_ref(),
        &KquantMatmulTensors {
            x: &single_gpu,
            w_q: &wq4_gpu,
            out: &out_qmv,
            proj_bias: Some(&bias_gpu),
        },
        WeightScheme::Q4K,
        (KQUANT_OUT, KQUANT_IN),
    )?;
    record_mmq_kquant(
        &mut stream,
        (k_mmq.as_ref(), k_q8.as_ref()),
        &q8_scratch,
        &KquantMatmulTensors {
            x: &batch_gpu,
            w_q: &wq6_gpu,
            out: &out_mmq,
            proj_bias: None,
        },
        WeightScheme::Q6K,
        (KQUANT_BATCH_M, KQUANT_OUT, KQUANT_IN),
    )?;
    let variant = record_coop_matrix_or_fallback_qmm(
        &mut stream,
        &registry,
        &GemmTensors {
            a: &qmm_in,
            w_q: &qmm_wq,
            scales: &qmm_s,
            biases: &qmm_b,
            proj_bias: None,
            out_c: &out_coop,
        },
        NONSTALL_GEMM_M,
        NONSTALL_GEMM_N,
        NONSTALL_GEMM_K,
    )?;
    assert!(matches!(
        variant,
        QmmBackendVariant::VulkanCooperativeMatrix | QmmBackendVariant::HandTiledWgsl
    ));
    record_gemm_gpu(
        &mut stream,
        registry.gemm_4bit.as_ref(),
        &GemmTensors {
            a: &qmm_in,
            w_q: &qmm_wq,
            scales: &qmm_s,
            biases: &qmm_b,
            proj_bias: None,
            out_c: &out_gemm,
        },
        NONSTALL_GEMM_M,
        NONSTALL_GEMM_N,
        NONSTALL_GEMM_K,
    )?;
    assert_eq!(
        stream.dispatch_access_log().len(),
        EXPECTED_BUFFERED_DISPATCHES
    );
    stream.barrier(Stage::Compute, Stage::Host).map_err(cerr)?;
    stream.submit_async().map_err(cerr)?;
    stream.wait().map_err(cerr)?;

    let rec_qmv = out_qmv.read_f32()?;
    let rec_mmq = out_mmq.read_f32()?;
    assert!(max_abs_diff(&rec_qmv, &cpu_qmv) <= KQUANT_QMV_CPU_TOL);
    assert!(max_abs_diff(&rec_mmq, &cpu_mmq) <= KQUANT_MMQ_Q8_1_CPU_TOL);
    assert!(max_abs_diff(&out_coop.read_f32()?, &ref_gemm) <= GEMM_TOL);
    assert!(max_abs_diff(&out_gemm.read_f32()?, &ref_gemm) <= GEMM_TOL);

    let sync_qmv = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::new(&[KQUANT_OUT])?)?;
    qmv_kquant_gpu(
        k_qmv.as_ref(),
        &KquantMatmulTensors {
            x: &single_gpu,
            w_q: &wq4_gpu,
            out: &sync_qmv,
            proj_bias: Some(&bias_gpu),
        },
        WeightScheme::Q4K,
        (KQUANT_OUT, KQUANT_IN),
    )?;
    let sync_mmq = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::new(&[cpu_mmq.len()])?)?;
    mmq_kquant_gpu(
        k_mmq.as_ref(),
        k_q8.as_ref(),
        &KquantMatmulTensors {
            x: &batch_gpu,
            w_q: &wq6_gpu,
            out: &sync_mmq,
            proj_bias: None,
        },
        WeightScheme::Q6K,
        (KQUANT_BATCH_M, KQUANT_OUT, KQUANT_IN),
    )?;
    assert!(max_abs_diff(&rec_qmv, &sync_qmv.read_f32()?) <= RECORD_VS_SYNC_EXACT_TOL);
    assert!(max_abs_diff(&rec_mmq, &sync_mmq.read_f32()?) <= RECORD_VS_SYNC_EXACT_TOL);
    Ok(())
}

fn build_qmm_fixture(
    dev: &Arc<dyn ComputeDevice>,
) -> Result<(Vec<f32>, GpuTensor, GpuTensor, GpuTensor, GpuTensor)> {
    let qmm_a = seeded_f32s(SEED_NONSTALL ^ 0x50, NONSTALL_GEMM_M * NONSTALL_GEMM_K, 0.6);
    let qmm_w = seeded_f32s(SEED_NONSTALL ^ 0x60, NONSTALL_GEMM_N * NONSTALL_GEMM_K, 0.6);
    let quant = quantize_affine4_bf16_sb(&qmm_w, NONSTALL_GEMM_N, NONSTALL_GEMM_K);
    let mut cpu_out = vec![0.0_f32; NONSTALL_GEMM_M * NONSTALL_GEMM_N];
    gemm_cpu(&mut GemmCpuInputs {
        a: &qmm_a,
        w_q: &quant.w_q,
        scales: &quant.scales,
        biases: &quant.biases,
        proj_bias: None,
        out_c: &mut cpu_out,
        m: NONSTALL_GEMM_M,
        n: NONSTALL_GEMM_N,
        k: NONSTALL_GEMM_K,
    })?;
    let in_t = GpuTensor::from_f32(Arc::clone(dev), Shape::new(&[qmm_a.len()])?, &qmm_a)?;
    let wq_t = GpuTensor::from_u32(Arc::clone(dev), Shape::new(&[quant.w_q.len()])?, &quant.w_q)?;
    let sc_t = GpuTensor::from_f32(
        Arc::clone(dev),
        Shape::new(&[quant.scales.len()])?,
        &quant.scales,
    )?;
    let bi_t = GpuTensor::from_f32(
        Arc::clone(dev),
        Shape::new(&[quant.biases.len()])?,
        &quant.biases,
    )?;
    Ok((cpu_out, in_t, wq_t, sc_t, bi_t))
}
