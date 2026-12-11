// verification-level: V5
//! CPU absorbed-KV (`F32` / `Bf16`) and Vulkan 4-bit `kv_b_proj` MLA decode parity tests (`L173.A.2`).
#![cfg(test)]

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{KvPrecision, Shape};
use flm_ops::{
    GpuTensor,
    kernels::{
        kv_precision::{MlaKvGeom, mla_decode_absorbed_kv_cpu},
        mla::{
            ID_MLA_ABSORB_Q_Q4, ID_MLA_DECODE_DSA_Q4, ID_MLA_DECODE_Q4, ID_MLA_DECODE_REDUCE_Q4,
            MLA_HEAD_PROJ_STRIDE, MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_NUM_HEADS,
            MLA_QK_HEAD_DIM, MLA_V_HEAD_DIM, MlaParams, compile_mla_decode_splitk_kernels,
            device_supports_mla_q4, get_or_compile_mla_q4_kernels, mla_decode_cpu,
            mla_splitk_num_splits, preproject_mla_q_absorbed_cpu,
        },
    },
};
use flm_testkit::tolerance::rel_l2;
use gpu_compute::{CommandStream, ComputeDevice, Dispatch, TypedBuffer, vulkan::Context};
use half::bf16;

const KV_B_ROWS: usize = MLA_NUM_HEADS * MLA_HEAD_PROJ_STRIDE;
const QUANT_GROUP_SIZE: usize = 64;
const NIBBLES_PER_WORD: usize = 8;
const WORDS_PER_ROW: usize = MLA_KV_LORA_RANK.div_euclid(NIBBLES_PER_WORD);
const GROUPS_PER_ROW: usize = MLA_KV_LORA_RANK.div_euclid(QUANT_GROUP_SIZE);
const SHORT_SEQ_LEN: usize = 12;
const SPLITK_SEQ_LEN: usize = 560;
const DSA_SELECTED_COUNT: usize = 6;
const QK_SCALE_DENOM: f32 = 192.0;
const ABSORBED_F32_TOL: f32 = 1e-5;
const ABSORBED_BF16_TOL: f32 = 5e-3;
const Q4_EXACT_DEQUANT_MAX_ABS_TOL: f32 = 5e-4;
const Q4_EXACT_DEQUANT_REL_L2_TOL: f64 = 1e-4;
const Q4_VS_ORIG_REL_L2_TOL: f64 = 0.08;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SplitKPushParams {
    seq_len: u32,
    num_splits: u32,
    scale: f32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ReduceQ4PushParams {
    num_splits: u32,
    num_heads: u32,
    pad0: u32,
    pad1: u32,
}

fn idx_to_f32(idx: usize) -> f32 {
    let hi = match u16::try_from(idx.div_euclid(1024)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let lo = match u16::try_from(idx.rem_euclid(1024)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    f32::from(hi) * 1024.0 + f32::from(lo)
}

/// Quantizes `weights` (`[rows, 512]`) to 4-bit group-64 affine `(w_q, packed_sb)` and returns the
/// exact `bf16`-scale/bias dequantized `f32` matrix so GPU Q4 kernels can be verified to `< 5e-4`
/// against [`mla_decode_cpu`] without quantization-noise ambiguity.
fn quantize_kv_b_proj_group64(weights: &[f32], rows: usize) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    assert_eq!(weights.len(), rows * MLA_KV_LORA_RANK);
    let mut w_q = vec![0u32; rows * WORDS_PER_ROW];
    let mut packed_sb = vec![0u32; rows * GROUPS_PER_ROW];
    let mut dequant = vec![0.0f32; weights.len()];

    for r in 0..rows {
        let row_src = &weights[r * MLA_KV_LORA_RANK..(r + 1) * MLA_KV_LORA_RANK];
        for g in 0..GROUPS_PER_ROW {
            let grp = &row_src[g * QUANT_GROUP_SIZE..(g + 1) * QUANT_GROUP_SIZE];
            let min_v = grp.iter().copied().fold(f32::INFINITY, f32::min);
            let max_v = grp.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let raw_scale = (max_v - min_v) / 15.0;
            let scale_bf16 = bf16::from_f32(if raw_scale > 0.0 { raw_scale } else { 1e-6 });
            let bias_bf16 = bf16::from_f32(min_v);
            let scale = f32::from(scale_bf16);
            let bias = f32::from(bias_bf16);
            packed_sb[r * GROUPS_PER_ROW + g] =
                u32::from(scale_bf16.to_bits()) | (u32::from(bias_bf16.to_bits()) << 16);

            for w_in_g in 0..NIBBLES_PER_WORD {
                let mut word = 0u32;
                let base_col = g * QUANT_GROUP_SIZE + w_in_g * NIBBLES_PER_WORD;
                for nib in 0..NIBBLES_PER_WORD {
                    let v = row_src[base_col + nib];
                    let quant_rounded = ((v - bias) / scale).round().clamp(0.0, 15.0);
                    let quant_nibble = (0u8..=15u8)
                        .find(|&cand| (f32::from(cand) - quant_rounded).abs() < 0.25)
                        .map_or(0u32, u32::from);
                    word |= quant_nibble << (nib * 4);
                    let dequant_level = u8::try_from(quant_nibble).map_or(0.0, f32::from);
                    dequant[r * MLA_KV_LORA_RANK + base_col + nib] = scale * dequant_level + bias;
                }
                w_q[r * WORDS_PER_ROW + g * NIBBLES_PER_WORD + w_in_g] = word;
            }
        }
    }
    (w_q, packed_sb, dequant)
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    assert_eq!(lhs.len(), rhs.len());
    lhs.iter()
        .zip(rhs.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn test_mla_decode_absorbed_kv_cpu_f32_and_bf16_parity() {
    let seq_len = 4;
    let geom = MlaKvGeom::standard();
    let q_absorbed: Vec<f32> = (0..(geom.num_heads * geom.qk_head_dim()))
        .map(|i| (f32::from(i.to_le_bytes()[0] % 29) - 14.0) * 0.025)
        .collect();
    let kv_cache: Vec<f32> = (0..(seq_len * geom.latent_cache_dim()))
        .map(|i| (f32::from(i.to_le_bytes()[0] % 31) - 15.0) * 0.03)
        .collect();
    let kv_b_proj: Vec<f32> = (0..(geom.num_heads * MLA_HEAD_PROJ_STRIDE * geom.kv_lora_rank))
        .map(|i| (f32::from(i.to_le_bytes()[0] % 23) - 11.0) * 0.015)
        .collect();

    let mut out_ref = vec![0.0f32; geom.num_heads * geom.v_head_dim];
    mla_decode_cpu(&q_absorbed, &kv_cache, &kv_b_proj, seq_len, &mut out_ref);

    let mut out_f32 = vec![0.0f32; geom.num_heads * geom.v_head_dim];
    mla_decode_absorbed_kv_cpu(
        &q_absorbed,
        &kv_cache,
        &kv_b_proj,
        seq_len,
        geom,
        KvPrecision::F32,
        &mut out_f32,
    );
    let diff_f32 = max_abs_diff(&out_ref, &out_f32);
    assert!(
        diff_f32 <= ABSORBED_F32_TOL,
        "F32 absorbed MLA decode diverged from reference: max_abs_diff={diff_f32}"
    );

    let mut out_bf16 = vec![0.0f32; geom.num_heads * geom.v_head_dim];
    mla_decode_absorbed_kv_cpu(
        &q_absorbed,
        &kv_cache,
        &kv_b_proj,
        seq_len,
        geom,
        KvPrecision::Bf16,
        &mut out_bf16,
    );
    let diff_bf16 = max_abs_diff(&out_ref, &out_bf16);
    assert!(
        diff_bf16 <= ABSORBED_BF16_TOL,
        "BF16 absorbed MLA decode diverged from F32 reference: max_abs_diff={diff_bf16}"
    );
}

#[test]
fn test_mla_q4_kernels_vulkan_parity_against_cpu_reference() {
    let ctx = Context::new().expect("Vulkan Context::new must succeed for MLA Q4 parity test");
    let device: Arc<dyn ComputeDevice> = Arc::new(ctx);

    let kernels_a = get_or_compile_mla_q4_kernels(&device)
        .expect("get_or_compile_mla_q4_kernels first call must succeed");
    assert_eq!(kernels_a.decode.id(), ID_MLA_DECODE_Q4);
    assert_eq!(kernels_a.decode_dsa.id(), ID_MLA_DECODE_DSA_Q4);
    assert_eq!(kernels_a.absorb_q.id(), ID_MLA_ABSORB_Q_Q4);
    assert_eq!(kernels_a.reduce.id(), ID_MLA_DECODE_REDUCE_Q4);
    let kernels_b = get_or_compile_mla_q4_kernels(&device)
        .expect("get_or_compile_mla_q4_kernels cached call must succeed");
    assert!(
        Arc::ptr_eq(&kernels_a.decode, &kernels_b.decode)
            && Arc::ptr_eq(&kernels_a.decode_dsa, &kernels_b.decode_dsa)
            && Arc::ptr_eq(&kernels_a.absorb_q, &kernels_b.absorb_q)
            && Arc::ptr_eq(&kernels_a.reduce, &kernels_b.reduce),
        "get_or_compile_mla_q4_kernels must memoize compiled pipelines per device"
    );

    if !device_supports_mla_q4(device.caps()) {
        // Software adapters with 8-wide AVX2 subgroups cannot execute 16-lane shuffles; verify
        // `absorb_q` (which uses workgroup memory without 16-lane subgroup shuffles) regardless!
        verify_absorb_q_q4_on_vulkan(&device, &kernels_a);
        return;
    }

    verify_absorb_q_q4_on_vulkan(&device, &kernels_a);
    verify_decode_and_dsa_and_splitk_q4_on_vulkan(&device, &kernels_a);
}

struct MlaQ4Fixture {
    q: Vec<f32>,
    kv_cache: Vec<f32>,
    kv_b_orig: Vec<f32>,
    w_q: Vec<u32>,
    packed_sb: Vec<u32>,
    kv_b_dequant: Vec<f32>,
}

fn build_q4_fixture(seq_len: usize) -> MlaQ4Fixture {
    let q: Vec<f32> = (0..MLA_NUM_HEADS * MLA_QK_HEAD_DIM)
        .map(|i| ((idx_to_f32(i) + 1.0) * 0.013).sin() * 0.35)
        .collect();
    let kv_b_orig: Vec<f32> = (0..KV_B_ROWS * MLA_KV_LORA_RANK)
        .map(|i| ((idx_to_f32(i) + 5.0) * 0.0029).cos() * 0.06)
        .collect();
    let kv_cache: Vec<f32> = (0..seq_len * MLA_LATENT_CACHE_DIM)
        .map(|i| ((idx_to_f32(i) + 9.0) * 0.0061).sin() * 0.22)
        .collect();
    let (w_q, packed_sb, kv_b_dequant) = quantize_kv_b_proj_group64(&kv_b_orig, KV_B_ROWS);
    MlaQ4Fixture {
        q,
        kv_cache,
        kv_b_orig,
        w_q,
        packed_sb,
        kv_b_dequant,
    }
}

fn verify_absorb_q_q4_on_vulkan(
    device: &Arc<dyn ComputeDevice>,
    kernels: &flm_ops::kernels::mla::MlaQ4Kernels,
) {
    let MlaQ4Fixture {
        q,
        kv_cache,
        kv_b_orig: _,
        w_q,
        packed_sb,
        kv_b_dequant,
    } = build_q4_fixture(SHORT_SEQ_LEN);
    let mut cpu_absorbed = vec![0.0f32; MLA_NUM_HEADS * MLA_LATENT_CACHE_DIM];
    preproject_mla_q_absorbed_cpu(&q, &kv_b_dequant, &mut cpu_absorbed);

    let q_gpu = GpuTensor::from_f32(
        Arc::clone(device),
        Shape::new(&[MLA_NUM_HEADS, MLA_QK_HEAD_DIM]).expect("q shape"),
        &q,
    )
    .expect("upload q");
    let kv_gpu = GpuTensor::from_f32(
        Arc::clone(device),
        Shape::new(&[SHORT_SEQ_LEN, MLA_LATENT_CACHE_DIM]).expect("kv shape"),
        &kv_cache,
    )
    .expect("upload kv_cache");
    let wq_buf = TypedBuffer::<u32>::storage_from(device.as_ref(), &w_q).expect("upload kv_b_wq");
    let sb_buf = TypedBuffer::<u32>::storage_from(device.as_ref(), &packed_sb)
        .expect("upload kv_b_packed_sb");
    let out_absorbed_gpu = GpuTensor::alloc_f32(
        Arc::clone(device),
        Shape::new(&[MLA_NUM_HEADS, MLA_LATENT_CACHE_DIM]).expect("q_absorbed shape"),
    )
    .expect("alloc out_absorbed_gpu");

    let num_heads_u32 = u32::try_from(MLA_NUM_HEADS).expect("num_heads fits u32");
    let seq_len_u32 = u32::try_from(SHORT_SEQ_LEN).expect("seq_len fits u32");
    let push = MlaParams {
        seq_len: seq_len_u32,
        num_heads: num_heads_u32,
        scale: QK_SCALE_DENOM.powf(-0.5),
    };
    let mut cmd = CommandStream::recording(Arc::clone(device)).expect("CommandStream::recording");
    cmd.dispatch_with(
        kernels.absorb_q.as_ref(),
        Dispatch::linear(num_heads_u32),
        &[&q_gpu, &kv_gpu, &wq_buf, &sb_buf, &out_absorbed_gpu],
        bytemuck::bytes_of(&push),
    )
    .expect("dispatch mla_absorb_q_q4");
    cmd.submit_and_wait().expect("submit mla_absorb_q_q4");

    let gpu_absorbed = out_absorbed_gpu.read_f32().expect("readback q_absorbed");
    let abs_diff = max_abs_diff(&gpu_absorbed, &cpu_absorbed);
    let l2 = rel_l2(&gpu_absorbed, &cpu_absorbed);
    assert!(
        abs_diff <= Q4_EXACT_DEQUANT_MAX_ABS_TOL && l2 <= Q4_EXACT_DEQUANT_REL_L2_TOL,
        "mla_absorb_q_q4 diverged from CPU preproject: max_abs_diff={abs_diff:.6e}, rel_l2={l2:.6e}"
    );
}

fn verify_decode_and_dsa_and_splitk_q4_on_vulkan(
    device: &Arc<dyn ComputeDevice>,
    kernels: &flm_ops::kernels::mla::MlaQ4Kernels,
) {
    let MlaQ4Fixture {
        q,
        kv_cache,
        kv_b_orig,
        w_q,
        packed_sb,
        kv_b_dequant,
    } = build_q4_fixture(SPLITK_SEQ_LEN);

    // 1. Single-split `mla_decode_q4_kernel` vs exact dequantized CPU & original float CPU.
    let short_kv = &kv_cache[..SHORT_SEQ_LEN * MLA_LATENT_CACHE_DIM];
    let mut cpu_dequant_short = vec![0.0f32; MLA_NUM_HEADS * MLA_V_HEAD_DIM];
    let mut cpu_orig_short = vec![0.0f32; MLA_NUM_HEADS * MLA_V_HEAD_DIM];
    mla_decode_cpu(
        &q,
        short_kv,
        &kv_b_dequant,
        SHORT_SEQ_LEN,
        &mut cpu_dequant_short,
    );
    mla_decode_cpu(&q, short_kv, &kv_b_orig, SHORT_SEQ_LEN, &mut cpu_orig_short);

    let q_gpu = GpuTensor::from_f32(
        Arc::clone(device),
        Shape::new(&[MLA_NUM_HEADS, MLA_QK_HEAD_DIM]).expect("q shape"),
        &q,
    )
    .expect("upload q");
    let short_kv_gpu = GpuTensor::from_f32(
        Arc::clone(device),
        Shape::new(&[SHORT_SEQ_LEN, MLA_LATENT_CACHE_DIM]).expect("short kv shape"),
        short_kv,
    )
    .expect("upload short kv");
    let full_kv_gpu = GpuTensor::from_f32(
        Arc::clone(device),
        Shape::new(&[SPLITK_SEQ_LEN, MLA_LATENT_CACHE_DIM]).expect("full kv shape"),
        &kv_cache,
    )
    .expect("upload full kv");
    let wq_buf = TypedBuffer::<u32>::storage_from(device.as_ref(), &w_q).expect("upload kv_b_wq");
    let sb_buf = TypedBuffer::<u32>::storage_from(device.as_ref(), &packed_sb)
        .expect("upload kv_b_packed_sb");
    let out_gpu = GpuTensor::alloc_f32(
        Arc::clone(device),
        Shape::new(&[MLA_NUM_HEADS, MLA_V_HEAD_DIM]).expect("out shape"),
    )
    .expect("alloc out_gpu");

    let num_heads_u32 = u32::try_from(MLA_NUM_HEADS).expect("num_heads fits u32");
    let short_push = MlaParams {
        seq_len: u32::try_from(SHORT_SEQ_LEN).expect("SHORT_SEQ_LEN fits u32"),
        num_heads: num_heads_u32,
        scale: QK_SCALE_DENOM.powf(-0.5),
    };
    let mut cmd = CommandStream::recording(Arc::clone(device)).expect("CommandStream::recording");
    cmd.dispatch_with(
        kernels.decode.as_ref(),
        Dispatch::linear(num_heads_u32),
        &[&q_gpu, &short_kv_gpu, &wq_buf, &sb_buf, &out_gpu],
        bytemuck::bytes_of(&short_push),
    )
    .expect("dispatch mla_decode_q4");
    cmd.submit_and_wait().expect("submit mla_decode_q4");

    let gpu_short = out_gpu.read_f32().expect("readback short decode");
    let short_abs = max_abs_diff(&gpu_short, &cpu_dequant_short);
    let short_l2 = rel_l2(&gpu_short, &cpu_dequant_short);
    let short_orig_l2 = rel_l2(&gpu_short, &cpu_orig_short);
    assert!(
        short_abs <= Q4_EXACT_DEQUANT_MAX_ABS_TOL && short_l2 <= Q4_EXACT_DEQUANT_REL_L2_TOL,
        "mla_decode_q4 diverged from dequant CPU: max_abs_diff={short_abs:.6e}, rel_l2={short_l2:.6e}"
    );
    assert!(
        short_orig_l2 <= Q4_VS_ORIG_REL_L2_TOL,
        "mla_decode_q4 diverged from unquantized f32 kv_b_proj: rel_l2={short_orig_l2:.6e}"
    );

    // 2. Indexed sparse `mla_decode_dsa_q4_kernel` over non-contiguous selected token positions.
    let selected_positions: [u32; DSA_SELECTED_COUNT] = [1, 3, 4, 7, 9, 11];
    let mut gathered_kv = Vec::with_capacity(DSA_SELECTED_COUNT * MLA_LATENT_CACHE_DIM);
    for &pos in &selected_positions {
        let p = usize::try_from(pos).expect("pos fits usize");
        gathered_kv
            .extend_from_slice(&short_kv[p * MLA_LATENT_CACHE_DIM..(p + 1) * MLA_LATENT_CACHE_DIM]);
    }
    let mut cpu_dsa_ref = vec![0.0f32; MLA_NUM_HEADS * MLA_V_HEAD_DIM];
    mla_decode_cpu(
        &q,
        &gathered_kv,
        &kv_b_dequant,
        DSA_SELECTED_COUNT,
        &mut cpu_dsa_ref,
    );

    let sel_buf = TypedBuffer::<u32>::storage_from(device.as_ref(), &selected_positions)
        .expect("upload selected_positions");
    let dsa_push = MlaParams {
        seq_len: u32::try_from(DSA_SELECTED_COUNT).expect("DSA_SELECTED_COUNT fits u32"),
        num_heads: num_heads_u32,
        scale: QK_SCALE_DENOM.powf(-0.5),
    };
    let mut cmd_dsa = CommandStream::recording(Arc::clone(device)).expect("CommandStream dsa");
    cmd_dsa
        .dispatch_with(
            kernels.decode_dsa.as_ref(),
            Dispatch::linear(num_heads_u32),
            &[&q_gpu, &short_kv_gpu, &wq_buf, &sb_buf, &out_gpu, &sel_buf],
            bytemuck::bytes_of(&dsa_push),
        )
        .expect("dispatch mla_decode_dsa_q4");
    cmd_dsa.submit_and_wait().expect("submit mla_decode_dsa_q4");

    let gpu_dsa = out_gpu.read_f32().expect("readback dsa decode");
    let dsa_abs = max_abs_diff(&gpu_dsa, &cpu_dsa_ref);
    let dsa_l2 = rel_l2(&gpu_dsa, &cpu_dsa_ref);
    assert!(
        dsa_abs <= Q4_EXACT_DEQUANT_MAX_ABS_TOL && dsa_l2 <= Q4_EXACT_DEQUANT_REL_L2_TOL,
        "mla_decode_dsa_q4 diverged from gathered CPU reference: max_abs_diff={dsa_abs:.6e}, rel_l2={dsa_l2:.6e}"
    );

    // 3. Multi-split `mla_absorb_q_q4` -> `mla_decode_splitk` -> `mla_decode_reduce_q4` pipeline.
    let mut cpu_full_ref = vec![0.0f32; MLA_NUM_HEADS * MLA_V_HEAD_DIM];
    mla_decode_cpu(
        &q,
        &kv_cache,
        &kv_b_dequant,
        SPLITK_SEQ_LEN,
        &mut cpu_full_ref,
    );

    let (splitk_kernel, _f32_reduce) = compile_mla_decode_splitk_kernels(device.as_ref())
        .expect("compile_mla_decode_splitk_kernels must succeed");
    let num_splits = mla_splitk_num_splits(SPLITK_SEQ_LEN);
    assert!(
        num_splits >= 2,
        "SPLITK_SEQ_LEN must exercise multi-split reduction"
    );
    let num_splits_u32 = u32::try_from(num_splits).expect("num_splits fits u32");
    let full_seq_u32 = u32::try_from(SPLITK_SEQ_LEN).expect("SPLITK_SEQ_LEN fits u32");

    let q_absorbed_gpu = GpuTensor::alloc_f32(
        Arc::clone(device),
        Shape::new(&[MLA_NUM_HEADS, MLA_LATENT_CACHE_DIM]).expect("q_absorbed shape"),
    )
    .expect("alloc q_absorbed_gpu");
    let partial_lse = GpuTensor::alloc_f32(
        Arc::clone(device),
        Shape::new(&[num_splits, MLA_NUM_HEADS, 2]).expect("partial_lse shape"),
    )
    .expect("alloc partial_lse");
    let partial_latent = GpuTensor::alloc_f32(
        Arc::clone(device),
        Shape::new(&[num_splits, MLA_NUM_HEADS, MLA_KV_LORA_RANK]).expect("partial_latent shape"),
    )
    .expect("alloc partial_latent");

    let absorb_push = MlaParams {
        seq_len: full_seq_u32,
        num_heads: num_heads_u32,
        scale: QK_SCALE_DENOM.powf(-0.5),
    };
    let splitk_push = SplitKPushParams {
        seq_len: full_seq_u32,
        num_splits: num_splits_u32,
        scale: QK_SCALE_DENOM.powf(-0.5),
        pad0: 0,
    };
    let reduce_push = ReduceQ4PushParams {
        num_splits: num_splits_u32,
        num_heads: num_heads_u32,
        pad0: 0,
        pad1: 0,
    };

    let mut cmd_splitk =
        CommandStream::recording(Arc::clone(device)).expect("CommandStream splitk");
    cmd_splitk
        .dispatch_with(
            kernels.absorb_q.as_ref(),
            Dispatch::linear(num_heads_u32),
            &[&q_gpu, &full_kv_gpu, &wq_buf, &sb_buf, &q_absorbed_gpu],
            bytemuck::bytes_of(&absorb_push),
        )
        .expect("dispatch mla_absorb_q_q4 stage 0");
    cmd_splitk
        .barrier_compute()
        .expect("barrier after absorb_q");
    cmd_splitk
        .dispatch_with(
            splitk_kernel.as_ref(),
            Dispatch::linear(num_splits_u32),
            &[&q_absorbed_gpu, &full_kv_gpu, &partial_lse, &partial_latent],
            bytemuck::bytes_of(&splitk_push),
        )
        .expect("dispatch mla_decode_splitk stage 1");
    cmd_splitk.barrier_compute().expect("barrier after splitk");
    cmd_splitk
        .dispatch_with(
            kernels.reduce.as_ref(),
            Dispatch::linear(num_heads_u32),
            &[&partial_lse, &partial_latent, &wq_buf, &sb_buf, &out_gpu],
            bytemuck::bytes_of(&reduce_push),
        )
        .expect("dispatch mla_decode_reduce_q4 stage 2");
    cmd_splitk
        .submit_and_wait()
        .expect("submit 3-stage Q4 Split-K MLA pipeline");

    let gpu_splitk = out_gpu.read_f32().expect("readback splitk q4 decode");
    let splitk_abs = max_abs_diff(&gpu_splitk, &cpu_full_ref);
    let splitk_l2 = rel_l2(&gpu_splitk, &cpu_full_ref);
    assert!(
        splitk_abs <= Q4_EXACT_DEQUANT_MAX_ABS_TOL && splitk_l2 <= Q4_EXACT_DEQUANT_REL_L2_TOL,
        "mla_decode_reduce_q4 Split-K diverged from CPU reference: max_abs_diff={splitk_abs:.6e}, rel_l2={splitk_l2:.6e}"
    );
}
