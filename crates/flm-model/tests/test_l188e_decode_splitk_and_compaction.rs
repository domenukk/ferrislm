// verification-level: V5
//! V5 GPU-vs-CPU parity and feature verification suite for `L188.E`:
//! 1. MLA Split-K (`seq_len = 32, 512, 3072`) 16x KV-shared + high-occupancy splits + subgroup reduce.
//! 2. Small-KV-head GQA (`num_kv_heads = 2`, `num_heads = 8/16`, `head_dim = 128/256`, `seq_len = 512, 2048`)
//!    true 2-stage sequence Split-K decode + `Br x Bc` tiled chunk prefill parity.
//! 3. `try_compact_qwen_f_proj` active when `supports_aliased_storage_bindings == false` (`<= 1/64` size)
//!    and non-aliasing sibling-weight concatenation + compact KDA decode on `wgpu`.
//! 4. `qmv_packed` `vec4<u32>` + hoisted `packed_sb` + `lm_head` `reg_cache` parity vs CPU on Vulkan & `wgpu`.
//! 5. `wgpu` dynamic `@builtin(subgroup_size)` enablement + synthetic multi-block forward parity on W6400.

#![cfg(all(test, not(target_arch = "wasm32")))]

use std::{fmt::Display, sync::Arc};

use flm_common::{
    AttentionKind, CfgIdx, DType, Error, LayerIdx, LayerPlan, MlpKind, Result, Shape,
    spec::RopeStyle,
};
use flm_model::{
    ModelConfig,
    model::{
        AttentionModule, DecoderLayer, ForwardParams, GraphWeights, LayerState, MlpModule, Model,
        ScratchRegionPool,
        graph_weights::{
            AttentionWeights, DeviceQuantWeights, TensorRole, WeightRef,
            attention::try_compact_qwen_f_proj,
        },
    },
    modules::{
        ProjBindings, ProjDispatch,
        dense_mlp::DenseMlp,
        gqa::{
            GqaAttention, GqaBatchBindings, GqaCacheBindings, GqaConfig, GqaKvCache,
            GqaNormBindings, GqaProjBindings, GqaProjections, GqaRecordBindings, GqaRecordKernels,
            GqaRecordParams, GqaScratchBindings, cache::GqaKvPrecision,
            splitk_decode::gqa_decode_splitk_splits,
        },
        kda::{KdaAttention, KdaCpuWeights, KdaProjections},
        linear::QuantLinear,
        norm::RmsNorm,
    },
};
use flm_ops::{
    GpuTensor,
    kernels::{
        attention_gqa::{GqaParams, gqa_decode_cpu, gqa_prefill_cpu},
        mla::{
            MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_NUM_HEADS, MLA_QK_HEAD_DIM,
            MLA_QK_NOPE_DIM, MLA_SPLITK_MAX_SPLITS, MLA_V_HEAD_DIM, MlaReduceParams,
            MlaSplitKParams, compile_mla_decode_indirect_kernels,
            compile_mla_decode_reduce_indirect_kernel, compile_mla_decode_splitk_kernels,
            mla_decode_cpu, mla_decode_splitk_gpu, mla_splitk_num_splits,
            preproject_mla_q_absorbed_cpu, record_mla_decode_splitk,
        },
    },
    registry::KernelRegistry,
};
use flm_testkit::tolerance::rel_l2;
use gpu_compute::{
    BackendKind, CommandStream, ComputeDevice, DeviceCaps, Dispatch, TypedBuffer,
    vulkan::Context as VulkanContext, wgpu::WgpuDevice,
};

const PARITY_TOL: f64 = 1e-4;
const Q8_ACT_CPU_TOL: f64 = 2e-2;
const QUANT_GS: usize = 64;
const NIBBLES_PER_WORD: usize = 8;
const MLA_KV_B_ROWS: usize = MLA_NUM_HEADS * (MLA_QK_NOPE_DIM + MLA_V_HEAD_DIM);
const LSE_PAIR_LEN: usize = 2;
const COMPACT_MAX_RATIO_DENOM: usize = 64;

fn quant_linear_exact_f32_cpu(lin: &QuantLinear, x: &[f32], out: &mut [f32]) {
    let mut w_row = vec![0.0_f32; lin.in_features];
    for (r, dst) in out.iter_mut().enumerate().take(lin.out_features) {
        lin.dequant_row(r, &mut w_row);
        *dst = w_row.iter().zip(x.iter()).map(|(&w, &xv)| w * xv).sum();
    }
}

fn cerr<E: Display>(err: E) -> Error {
    Error::Compute(err.to_string())
}

fn to_u32(val: usize) -> Result<u32> {
    u32::try_from(val).map_err(|e| Error::Config(format!("u32 overflow ({val}): {e}")))
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for () in std::iter::repeat_n((), len) {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bytes = state.to_le_bytes();
        let top = u16::from_le_bytes([bytes[6], bytes[7]]);
        let centered = (f32::from(top) / 32_768.0) - 1.0;
        out.push(centered * scale);
    }
    out
}

fn make_affine4_linear(in_f: usize, out_f: usize, seed: u32) -> QuantLinear {
    let words = out_f.saturating_mul(in_f.div_euclid(NIBBLES_PER_WORD));
    let groups = out_f.saturating_mul(in_f.div_euclid(QUANT_GS));
    let mut w_q = Vec::with_capacity(words);
    for idx in 0..words {
        let bytes = idx.to_le_bytes();
        let idx_u32 = u32::from(u16::from_le_bytes([bytes[0], bytes[1]]));
        let mut word = 0_u32;
        for nib in 0..8_u32 {
            let q = idx_u32
                .wrapping_mul(13)
                .wrapping_add(seed)
                .wrapping_add(nib.wrapping_mul(7))
                .rem_euclid(15)
                .saturating_add(1);
            word |= q << (nib * 4);
        }
        w_q.push(word);
    }
    let scales: Vec<half::bf16> = (0..groups)
        .map(|g| {
            let rem = (g + seed as usize).rem_euclid(7).to_le_bytes()[0];
            let v = 0.015 + 0.002 * f32::from(rem);
            half::bf16::from_f32(v)
        })
        .collect();
    let biases: Vec<half::bf16> = (0..groups)
        .map(|g| {
            let rem = (g + seed as usize + 3).rem_euclid(5).to_le_bytes()[0];
            let v = -0.12 - 0.01 * f32::from(rem);
            half::bf16::from_f32(v)
        })
        .collect();
    QuantLinear::new(in_f, out_f, QUANT_GS, w_q, scales, biases)
}

fn make_replicated_qwen_f_proj(
    in_f: usize,
    num_heads: usize,
    head_dim: usize,
    seed: u32,
) -> QuantLinear {
    let base = make_affine4_linear(in_f, num_heads, seed);
    let words_per_row = in_f.div_euclid(NIBBLES_PER_WORD);
    let groups_per_row = in_f.div_euclid(QUANT_GS);
    let proj_dim = num_heads.saturating_mul(head_dim);
    let mut w_q = Vec::with_capacity(proj_dim.saturating_mul(words_per_row));
    let mut scales = Vec::with_capacity(proj_dim.saturating_mul(groups_per_row));
    let mut biases = Vec::with_capacity(proj_dim.saturating_mul(groups_per_row));
    let src_wq = base.w_q.as_slice();
    let src_s = base.scales.as_slice();
    let src_b = base.biases.as_slice();
    for ((w_row, s_row), b_row) in src_wq
        .chunks_exact(words_per_row)
        .zip(src_s.chunks_exact(groups_per_row))
        .zip(src_b.chunks_exact(groups_per_row))
        .take(num_heads)
    {
        for () in std::iter::repeat_n((), head_dim) {
            w_q.extend_from_slice(w_row);
            scales.extend_from_slice(s_row);
            biases.extend_from_slice(b_row);
        }
    }
    QuantLinear::new(in_f, proj_dim, QUANT_GS, w_q, scales, biases)
}

fn make_qwen_kda(hidden: usize, num_heads: usize, head_dim: usize, seed: u32) -> KdaAttention {
    let proj_dim = num_heads.saturating_mul(head_dim);
    let conv_len = proj_dim.saturating_mul(4);
    KdaAttention::new(
        KdaProjections {
            q_proj: make_affine4_linear(hidden, proj_dim, seed + 1),
            k_proj: make_affine4_linear(hidden, proj_dim, seed + 3),
            v_proj: make_affine4_linear(hidden, proj_dim, seed + 5),
            f_proj: make_replicated_qwen_f_proj(hidden, num_heads, head_dim, seed + 7),
            b_proj: make_affine4_linear(hidden, num_heads, seed + 11),
            g_proj: make_affine4_linear(hidden, proj_dim, seed + 13),
            o_proj: make_affine4_linear(proj_dim, hidden, seed + 17),
        },
        KdaCpuWeights {
            q_conv_weight: det_vec(conv_len, u64::from(seed) + 101, 0.25),
            k_conv_weight: det_vec(conv_len, u64::from(seed) + 202, 0.25),
            v_conv_weight: det_vec(conv_len, u64::from(seed) + 303, 0.25),
            a_log: vec![-1.2_f32; num_heads],
            dt_bias: det_vec(proj_dim, u64::from(seed) + 404, 0.1),
            o_norm: RmsNorm::new(head_dim, 1e-6, vec![1.05_f32; head_dim]),
        },
    )
    .with_qwen_mode(true)
}

fn require_vulkan_device() -> Result<Arc<dyn ComputeDevice>> {
    let ctx = VulkanContext::new().map_err(cerr)?;
    Ok(Arc::new(ctx))
}

#[derive(Debug)]
struct NonAliasingCapsWrapper {
    inner: Arc<dyn ComputeDevice>,
    caps: DeviceCaps,
}

impl ComputeDevice for NonAliasingCapsWrapper {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn backend_kind(&self) -> BackendKind {
        self.inner.backend_kind()
    }

    fn supports_spirv(&self) -> bool {
        self.inner.supports_spirv()
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    fn alloc(
        &self,
        desc: &gpu_compute::BufferDesc,
    ) -> core::result::Result<Arc<dyn gpu_compute::DeviceBuffer>, gpu_compute::DeviceError> {
        self.inner.alloc(desc)
    }

    fn compile(
        &self,
        spec: &gpu_compute::KernelSpec<'_>,
    ) -> core::result::Result<Arc<dyn gpu_compute::ComputeKernel>, gpu_compute::DeviceError> {
        self.inner.compile(spec)
    }

    fn recorder(
        &self,
    ) -> core::result::Result<Box<dyn gpu_compute::CommandRecorder>, gpu_compute::DeviceError> {
        self.inner.recorder()
    }

    fn enqueue_read(
        &self,
        buffer: &dyn gpu_compute::DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> core::result::Result<gpu_compute::ReadbackTicket, gpu_compute::DeviceError> {
        self.inner.enqueue_read(buffer, offset, len)
    }

    fn poll_read(
        &self,
        ticket: gpu_compute::ReadbackTicket,
    ) -> core::result::Result<Option<Vec<u8>>, gpu_compute::DeviceError> {
        self.inner.poll_read(ticket)
    }
}

#[test]
fn test_l188e_mla_splitk_16x_shared_kv_and_subgroup_reduce_parity() -> Result<()> {
    let dev = require_vulkan_device()?;
    let (splitk_k, reduce_k) = compile_mla_decode_splitk_kernels(dev.as_ref())?;
    let (_mla_ind, splitk_ind) = compile_mla_decode_indirect_kernels(dev.as_ref(), DType::F32)?;
    let reduce_ind = compile_mla_decode_reduce_indirect_kernel(dev.as_ref(), DType::F32)?;

    let max_seq = 3072usize;
    let q = det_vec(MLA_NUM_HEADS * MLA_QK_HEAD_DIM, 0x188E_0001, 0.3);
    let kv_b = det_vec(MLA_KV_B_ROWS * MLA_KV_LORA_RANK, 0x188E_0002, 0.06);
    let kv_full = det_vec(max_seq * MLA_LATENT_CACHE_DIM, 0x188E_0003, 0.25);

    let mut q_abs = vec![0.0_f32; MLA_NUM_HEADS * MLA_LATENT_CACHE_DIM];
    preproject_mla_q_absorbed_cpu(&q, &kv_b, &mut q_abs);

    let q_abs_gpu = GpuTensor::from_f32(
        Arc::clone(&dev),
        Shape::new(&[MLA_NUM_HEADS, MLA_LATENT_CACHE_DIM])?,
        &q_abs,
    )?;
    let kv_b_gpu = GpuTensor::from_f32(
        Arc::clone(&dev),
        Shape::new(&[MLA_KV_B_ROWS, MLA_KV_LORA_RANK])?,
        &kv_b,
    )?;
    let kv_gpu = GpuTensor::from_f32(
        Arc::clone(&dev),
        Shape::new(&[max_seq, MLA_LATENT_CACHE_DIM])?,
        &kv_full,
    )?;
    let out_gpu = GpuTensor::alloc_f32(
        Arc::clone(&dev),
        Shape::new(&[MLA_NUM_HEADS, MLA_V_HEAD_DIM])?,
    )?;
    let out_high_occ = GpuTensor::alloc_f32(
        Arc::clone(&dev),
        Shape::new(&[MLA_NUM_HEADS, MLA_V_HEAD_DIM])?,
    )?;
    let out_ind = GpuTensor::alloc_f32(
        Arc::clone(&dev),
        Shape::new(&[MLA_NUM_HEADS, MLA_V_HEAD_DIM])?,
    )?;

    let partial_lse_64 = GpuTensor::alloc_f32(
        Arc::clone(&dev),
        Shape::new(&[MLA_SPLITK_MAX_SPLITS, MLA_NUM_HEADS, LSE_PAIR_LEN])?,
    )?;
    let partial_lat_64 = GpuTensor::alloc_f32(
        Arc::clone(&dev),
        Shape::new(&[MLA_SPLITK_MAX_SPLITS, MLA_NUM_HEADS, MLA_KV_LORA_RANK])?,
    )?;
    let step_words = TypedBuffer::<u32>::storage(dev.as_ref(), 8).map_err(cerr)?;
    let qk_dim_u16 = u16::try_from(MLA_QK_HEAD_DIM)
        .map_err(|e| Error::Config(format!("MLA_QK_HEAD_DIM overflow: {e}")))?;
    let scale = f32::from(qk_dim_u16).powf(-0.5);

    for seq_len in [32usize, 512, 3072] {
        let mut cpu_ref = vec![0.0_f32; MLA_NUM_HEADS * MLA_V_HEAD_DIM];
        mla_decode_cpu(
            &q,
            &kv_full[..seq_len * MLA_LATENT_CACHE_DIM],
            &kv_b,
            seq_len,
            &mut cpu_ref,
        );

        mla_decode_splitk_gpu(
            splitk_k.as_ref(),
            reduce_k.as_ref(),
            &q_abs_gpu,
            &kv_gpu,
            &kv_b_gpu,
            &out_gpu,
            seq_len,
        )?;
        let eager_vec = out_gpu.read_f32()?;
        let err_eager = rel_l2(&eager_vec, &cpu_ref);
        assert!(
            err_eager < PARITY_TOL,
            "MLA splitk eager L={seq_len} rel_l2={err_eager:.3e} >= {PARITY_TOL:.1e}"
        );

        let mut cmd = CommandStream::recording(Arc::clone(&dev)).map_err(cerr)?;
        record_mla_decode_splitk(
            &mut cmd,
            (splitk_k.as_ref(), reduce_k.as_ref()),
            &q_abs_gpu,
            &kv_gpu,
            (&partial_lse_64, &partial_lat_64),
            (&kv_b_gpu, &out_high_occ),
            seq_len,
        )?;
        cmd.submit_and_wait().map_err(cerr)?;
        let high_vec = out_high_occ.read_f32()?;
        let err_high = rel_l2(&high_vec, &cpu_ref);
        assert!(
            err_high < PARITY_TOL,
            "MLA splitk high-occupancy L={seq_len} rel_l2={err_high:.3e} >= {PARITY_TOL:.1e}"
        );

        let seq_u32 =
            u32::try_from(seq_len).map_err(|e| Error::Config(format!("seq_len overflow: {e}")))?;
        let max_splits_u32 = u32::try_from(mla_splitk_num_splits(max_seq))
            .map_err(|e| Error::Config(format!("max_splits overflow: {e}")))?;
        let heads_u32 = u32::try_from(MLA_NUM_HEADS)
            .map_err(|e| Error::Config(format!("heads overflow: {e}")))?;
        step_words
            .write(&[seq_u32.saturating_sub(1), seq_u32, 0, 0, 0, 0, 0, 0])
            .map_err(cerr)?;
        let mut ind_cmd = CommandStream::recording(Arc::clone(&dev)).map_err(cerr)?;
        ind_cmd
            .dispatch_pushed(
                splitk_ind.as_ref(),
                Dispatch::linear(max_splits_u32),
                &[
                    &q_abs_gpu,
                    &kv_gpu,
                    &partial_lse_64,
                    &partial_lat_64,
                    &step_words,
                ],
                &MlaSplitKParams {
                    seq_len: 0,
                    num_splits: max_splits_u32,
                    scale,
                    pad0: 0,
                },
            )
            .map_err(cerr)?;
        ind_cmd.barrier_compute().map_err(cerr)?;
        ind_cmd
            .dispatch_pushed(
                reduce_ind.as_ref(),
                Dispatch::linear(heads_u32),
                &[
                    &partial_lse_64,
                    &partial_lat_64,
                    &kv_b_gpu,
                    &out_ind,
                    &step_words,
                ],
                &MlaReduceParams {
                    num_splits: max_splits_u32,
                    num_heads: heads_u32,
                    pad0: 0,
                    pad1: 0,
                },
            )
            .map_err(cerr)?;
        ind_cmd.submit_and_wait().map_err(cerr)?;
        let ind_vec = out_ind.read_f32()?;
        let err_ind = rel_l2(&ind_vec, &cpu_ref);
        assert!(
            err_ind < PARITY_TOL,
            "MLA splitk indirect L={seq_len} rel_l2={err_ind:.3e} >= {PARITY_TOL:.1e}"
        );
    }
    Ok(())
}

fn build_test_gqa(
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    attn_output_gate: bool,
    sliding_window: usize,
) -> GqaAttention {
    let hidden = 128;
    let q_out = num_heads
        .saturating_mul(head_dim)
        .saturating_mul(if attn_output_gate { 2 } else { 1 });
    let kv_dim = num_kv_heads.saturating_mul(head_dim);
    let o_in = num_heads.saturating_mul(head_dim);
    GqaAttention::new(
        GqaConfig {
            num_heads,
            num_kv_heads,
            head_dim,
            softcap: 0.0,
            sliding_window,
            rope_theta: 10_000.0,
            rope_style: RopeStyle::Neox,
            attn_output_gate,
            partial_rotary_factor: 1.0,
        },
        GqaProjections {
            q_proj: make_affine4_linear(hidden, q_out, 1),
            k_proj: make_affine4_linear(hidden, kv_dim, 2),
            v_proj: make_affine4_linear(hidden, kv_dim, 3),
            o_proj: make_affine4_linear(o_in, hidden, 4),
            q_norm: None,
            k_norm: None,
        },
    )
}

struct GqaLiveDecodeCase<'a> {
    gqa: &'a GqaAttention,
    kernels: &'a GqaRecordKernels<'a>,
    proj_bindings: GqaProjBindings<'a>,
    gqa_params: GqaParams,
    k_host: &'a [f32],
    v_host: &'a [f32],
    kv_packed: &'a [f32],
    gated: bool,
    seed_base: u64,
}

fn verify_gqa_live_splitk_record_decode(
    dev: &Arc<dyn ComputeDevice>,
    case: &GqaLiveDecodeCase<'_>,
) -> Result<()> {
    let gqa = case.gqa;
    let num_heads = gqa.num_heads;
    let num_kv_heads = gqa.num_kv_heads;
    let head_dim = gqa.head_dim;
    let seq_len = case.gqa_params.seq_len as usize;
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let q_total = if case.gated { q_dim * 2 } else { q_dim };

    let mut cache_cpu = GqaKvCache::new(num_kv_heads, head_dim);
    for (k_row, v_row) in case
        .k_host
        .chunks_exact(kv_dim)
        .zip(case.v_host.chunks_exact(kv_dim))
        .take(seq_len.saturating_sub(1))
    {
        cache_cpu.push(k_row, v_row);
    }
    let x_tok = det_vec(gqa.hidden_size, case.seed_base + 99, 0.25);
    let mut cpu_full = vec![0.0_f32; gqa.hidden_size];
    gqa.forward(&x_tok, seq_len - 1, &mut cache_cpu, &mut cpu_full);

    let x_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &x_tok).map_err(cerr)?;
    let y_buf = TypedBuffer::<f32>::storage(dev.as_ref(), gqa.hidden_size).map_err(cerr)?;
    let q_scr = TypedBuffer::<f32>::storage(dev.as_ref(), q_total).map_err(cerr)?;
    let k_scr = TypedBuffer::<f32>::storage(dev.as_ref(), kv_dim).map_err(cerr)?;
    let v_scr = TypedBuffer::<f32>::storage(dev.as_ref(), kv_dim).map_err(cerr)?;
    let a_scr = TypedBuffer::<f32>::storage(dev.as_ref(), q_dim).map_err(cerr)?;
    let kv_live = TypedBuffer::<f32>::storage_from(dev.as_ref(), case.kv_packed).map_err(cerr)?;
    let key_slice_live = kv_live.try_slice(0..seq_len * kv_dim).map_err(cerr)?;
    let val_slice_live = kv_live
        .try_slice(seq_len * kv_dim..2 * seq_len * kv_dim)
        .map_err(cerr)?;
    let live_bindings = GqaRecordBindings {
        in_x: &x_buf,
        out_y: &y_buf,
        proj: case.proj_bindings,
        scratch: GqaScratchBindings {
            q: &q_scr,
            k: &k_scr,
            v: &v_scr,
            attn_out: &a_scr,
        },
        cache: GqaCacheBindings {
            kv_cache: &kv_live,
            k_slice: &key_slice_live,
            v_slice: &val_slice_live,
        },
        norm: GqaNormBindings::default(),
        lora_scratch: None,
    };
    let mut live_cmd = CommandStream::recording(Arc::clone(dev)).map_err(cerr)?;
    gqa.record_decode(
        &mut live_cmd,
        case.kernels,
        &live_bindings,
        GqaRecordParams {
            pos: seq_len - 1,
            seq_len,
            max_seq_len: seq_len,
            cache_precision: None,
        },
    )?;
    live_cmd.submit_and_wait().map_err(cerr)?;
    let gpu_full = y_buf.read().map_err(cerr)?;
    let gpu_attn = a_scr.read().map_err(cerr)?;
    let q_post_rope = q_scr.read().map_err(cerr)?;
    let kv_post = kv_live.read().map_err(cerr)?;
    let q_head_slice = q_post_rope
        .get(..q_dim)
        .ok_or_else(|| Error::Config("q_post_rope shorter than q_dim".into()))?;
    let kv_elems = seq_len * kv_dim;
    let key_post = kv_post
        .get(..kv_elems)
        .ok_or_else(|| Error::Config("kv_post shorter than k_elems".into()))?;
    let val_post = kv_post
        .get(kv_elems..2 * kv_elems)
        .ok_or_else(|| Error::Config("kv_post shorter than 2*kv_elems".into()))?;
    let mut exact_attn_cpu = vec![0.0_f32; q_dim];
    gqa_decode_cpu(
        q_head_slice,
        key_post,
        val_post,
        &case.gqa_params,
        &mut exact_attn_cpu,
    )?;
    if case.gated {
        let gate_slice = q_post_rope
            .get(q_dim..q_dim * 2)
            .ok_or_else(|| Error::Config("q_post_rope shorter than 2*q_dim".into()))?;
        for (o, &g_logit) in exact_attn_cpu.iter_mut().zip(gate_slice) {
            *o /= 1.0 + (-g_logit).exp();
        }
    }
    let attn_err = rel_l2(&gpu_attn, &exact_attn_cpu);
    assert!(
        attn_err < PARITY_TOL,
        "GQA record_decode live 2-stage Split-K attn vs exact CPU (H={num_heads}, KV={num_kv_heads}, D={head_dim}, L={seq_len}, gated={}) rel_l2={attn_err:.3e}",
        case.gated
    );
    let mut exact_y_cpu = vec![0.0_f32; gqa.hidden_size];
    quant_linear_exact_f32_cpu(&gqa.o_proj, &exact_attn_cpu, &mut exact_y_cpu);
    let exact_err = rel_l2(&gpu_full, &exact_y_cpu);
    assert!(
        exact_err < PARITY_TOL,
        "GQA record_decode 2-stage Split-K o_proj vs exact f32 CPU (H={num_heads}, KV={num_kv_heads}, D={head_dim}, L={seq_len}) rel_l2={exact_err:.3e}"
    );
    let q8_cpu_err = rel_l2(&gpu_full, &cpu_full);
    assert!(
        q8_cpu_err < Q8_ACT_CPU_TOL,
        "GQA record_decode vs q8_act CPU (H={num_heads}, KV={num_kv_heads}, D={head_dim}, L={seq_len}) rel_l2={q8_cpu_err:.3e}"
    );
    Ok(())
}

#[test]
fn test_l188e_gqa_small_kv_two_stage_splitk_decode_parity() -> Result<()> {
    assert_eq!(gqa_decode_splitk_splits(2, 128), 1);
    assert_eq!(gqa_decode_splitk_splits(2, 512), 16);
    assert_eq!(gqa_decode_splitk_splits(2, 2048), 32);
    assert_eq!(gqa_decode_splitk_splits(8, 2048), 1);

    let dev = require_vulkan_device()?;
    let registry = KernelRegistry::new(Arc::clone(&dev))?;

    let decode_cases = [
        (16usize, 2usize, 128usize, 512usize, false),
        (16, 2, 128, 2048, false),
        (8, 2, 256, 512, true),
        (8, 2, 256, 2048, true),
        (16, 2, 256, 512, false),
    ];
    for (idx, &(num_heads, num_kv_heads, head_dim, seq_len, gated)) in
        decode_cases.iter().enumerate()
    {
        let gqa = build_test_gqa(num_heads, num_kv_heads, head_dim, gated, 0);
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let q_total = if gated { q_dim * 2 } else { q_dim };
        let seed_base = 0x288E_0000_u64 + (idx as u64) * 16;
        let q_host = det_vec(q_total, seed_base + 1, 0.35);
        let k_host = det_vec(seq_len * kv_dim, seed_base + 2, 0.35);
        let v_host = det_vec(seq_len * kv_dim, seed_base + 3, 0.35);

        let mut cpu_out = vec![0.0_f32; q_dim];
        let gqa_params = GqaParams {
            seq_len: to_u32(seq_len)?,
            num_heads: to_u32(num_heads)?,
            num_kv_heads: to_u32(num_kv_heads)?,
            head_dim: to_u32(head_dim)?,
            scale: gqa.scale,
            softcap: 0.0,
            sliding_window: 0,
        };
        gqa_decode_cpu(
            &q_host[..q_dim],
            &k_host,
            &v_host,
            &gqa_params,
            &mut cpu_out,
        )?;
        if gated {
            for (o, &g_logit) in cpu_out.iter_mut().zip(&q_host[q_dim..q_dim * 2]) {
                *o /= 1.0 + (-g_logit).exp();
            }
        }

        let mut kv_packed = Vec::with_capacity(2 * seq_len * kv_dim);
        kv_packed.extend_from_slice(&k_host);
        kv_packed.extend_from_slice(&v_host);
        let kv_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &kv_packed).map_err(cerr)?;
        let k_slice = kv_buf.try_slice(0..seq_len * kv_dim).map_err(cerr)?;
        let v_slice = kv_buf
            .try_slice(seq_len * kv_dim..2 * seq_len * kv_dim)
            .map_err(cerr)?;
        let q_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &q_host).map_err(cerr)?;
        let out_buf = TypedBuffer::<f32>::storage(dev.as_ref(), q_dim).map_err(cerr)?;
        let o_w = DeviceQuantWeights::upload(
            dev.as_ref(),
            &gqa.o_proj,
            WeightRef::layer(LayerIdx::new(0), TensorRole::GqaOProj),
        )?;
        let q_w = DeviceQuantWeights::upload(
            dev.as_ref(),
            &gqa.q_proj,
            WeightRef::layer(LayerIdx::new(0), TensorRole::GqaQProj),
        )?;
        let k_w = DeviceQuantWeights::upload(
            dev.as_ref(),
            &gqa.k_proj,
            WeightRef::layer(LayerIdx::new(0), TensorRole::GqaKProj),
        )?;
        let v_w = DeviceQuantWeights::upload(
            dev.as_ref(),
            &gqa.v_proj,
            WeightRef::layer(LayerIdx::new(0), TensorRole::GqaVProj),
        )?;

        let kernels = GqaRecordKernels::from_registry(&registry, RopeStyle::Neox);
        let proj_bindings = GqaProjBindings {
            q: ProjBindings::base((&q_w).into()),
            k: ProjBindings::base((&k_w).into()),
            v: ProjBindings::base((&v_w).into()),
            o: ProjBindings::base((&o_w).into()),
        };

        let split_k = gqa_decode_splitk_splits(num_kv_heads, seq_len);
        assert!(split_k >= 16);
        let split_k_u32 =
            u32::try_from(split_k).map_err(|e| Error::Config(format!("split_k overflow: {e}")))?;
        let partial_buf =
            TypedBuffer::<f32>::storage(dev.as_ref(), split_k * num_heads * (head_dim + 2))
                .map_err(cerr)?;
        let split_bits = (split_k_u32 - 1) << 24;
        let stage1_params = GqaParams {
            sliding_window: flm_ops::kernels::attention_gqa::GQA_HEAD_GROUP_FLAG | split_bits,
            ..gqa_params
        };
        let gate_flag = if gated {
            flm_ops::kernels::attention_gqa::GQA_OUTPUT_GATE_FLAG
        } else {
            0
        };
        let stage2_params = GqaParams {
            seq_len: split_k_u32,
            sliding_window: 0x2000_0000 | split_bits | gate_flag,
            ..gqa_params
        };
        let mut cmd = CommandStream::recording(Arc::clone(&dev)).map_err(cerr)?;
        cmd.dispatch_with(
            kernels.gqa_decode,
            Dispatch::x(gqa_params.num_kv_heads * split_k_u32),
            &[&q_buf, &k_slice, &v_slice, &partial_buf],
            bytemuck::bytes_of(&stage1_params),
        )
        .map_err(cerr)?;
        cmd.barrier_compute().map_err(cerr)?;
        cmd.dispatch_with(
            kernels.gqa_decode,
            Dispatch::x(gqa_params.num_heads),
            &[&q_buf, &partial_buf, &partial_buf, &out_buf],
            bytemuck::bytes_of(&stage2_params),
        )
        .map_err(cerr)?;
        cmd.submit_and_wait().map_err(cerr)?;
        let gpu_out = out_buf.read().map_err(cerr)?;
        let err = rel_l2(&gpu_out, &cpu_out);
        assert!(
            err < PARITY_TOL,
            "GQA 2-stage Split-K (H={num_heads}, KV={num_kv_heads}, D={head_dim}, L={seq_len}, gated={gated}) rel_l2={err:.3e} >= {PARITY_TOL:.1e}"
        );

        verify_gqa_live_splitk_record_decode(
            &dev,
            &GqaLiveDecodeCase {
                gqa: &gqa,
                kernels: &kernels,
                proj_bindings,
                gqa_params,
                k_host: &k_host,
                v_host: &v_host,
                kv_packed: &kv_packed,
                gated,
                seed_base,
            },
        )?;
    }

    Ok(())
}

#[test]
fn test_l188e_gqa_tiled_prefill_parity() -> Result<()> {
    let dev = require_vulkan_device()?;
    let registry = KernelRegistry::new(Arc::clone(&dev))?;

    for &(num_heads, num_kv_heads, head_dim, start, rows, window) in &[
        (8usize, 2usize, 256usize, 0usize, 37usize, 0usize),
        (8, 2, 256, 64, 32, 48),
        (16, 2, 128, 32, 45, 0),
    ] {
        let gqa = build_test_gqa(num_heads, num_kv_heads, head_dim, false, window);
        let total_seq = start + rows;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let q_all = det_vec(total_seq * q_dim, 0x388E_0001 + head_dim as u64, 0.3);
        let k_all = det_vec(total_seq * kv_dim, 0x388E_0002 + start as u64, 0.3);
        let v_all = det_vec(total_seq * kv_dim, 0x388E_0003 + rows as u64, 0.3);

        let mut cpu_full = vec![0.0_f32; total_seq * q_dim];
        let full_params = GqaParams {
            seq_len: to_u32(total_seq)?,
            num_heads: to_u32(num_heads)?,
            num_kv_heads: to_u32(num_kv_heads)?,
            head_dim: to_u32(head_dim)?,
            scale: gqa.scale,
            softcap: 0.0,
            sliding_window: to_u32(window)?,
        };
        gqa_prefill_cpu(&q_all, &k_all, &v_all, &full_params, &mut cpu_full)?;
        let cpu_chunk = &cpu_full[start * q_dim..total_seq * q_dim];

        let mut kv_packed = Vec::with_capacity(2 * total_seq * kv_dim);
        kv_packed.extend_from_slice(&k_all);
        kv_packed.extend_from_slice(&v_all);
        let kv_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &kv_packed).map_err(cerr)?;
        let k_slice = kv_buf.try_slice(0..total_seq * kv_dim).map_err(cerr)?;
        let v_slice = kv_buf
            .try_slice(total_seq * kv_dim..2 * total_seq * kv_dim)
            .map_err(cerr)?;
        let q_chunk_buf = TypedBuffer::<f32>::storage_from(
            dev.as_ref(),
            &q_all[start * q_dim..total_seq * q_dim],
        )
        .map_err(cerr)?;
        let dummy_k = TypedBuffer::<f32>::storage(dev.as_ref(), rows * kv_dim).map_err(cerr)?;
        let dummy_v = TypedBuffer::<f32>::storage(dev.as_ref(), rows * kv_dim).map_err(cerr)?;
        let out_chunk_buf =
            TypedBuffer::<f32>::storage(dev.as_ref(), rows * q_dim).map_err(cerr)?;

        let batch_bindings = GqaBatchBindings {
            q: &q_chunk_buf,
            k: &dummy_k,
            v: &dummy_v,
            gate: None,
            norm: GqaNormBindings::default(),
            cache: GqaCacheBindings {
                kv_cache: &kv_buf,
                k_slice: &k_slice,
                v_slice: &v_slice,
            },
            precision: GqaKvPrecision::F32,
            value_offset: total_seq * kv_dim,
            attn_out: &out_chunk_buf,
        };
        let mut cmd = CommandStream::recording(Arc::clone(&dev)).map_err(cerr)?;
        gqa.record_batch_attention_and_gate(&mut cmd, &registry, &batch_bindings, (start, rows))?;
        cmd.submit_and_wait().map_err(cerr)?;
        let gpu_chunk = out_chunk_buf.read().map_err(cerr)?;
        let err = rel_l2(&gpu_chunk, cpu_chunk);
        assert!(
            err < PARITY_TOL,
            "GQA Br x Bc tiled prefill (H={num_heads}, KV={num_kv_heads}, D={head_dim}, start={start}, rows={rows}, win={window}) rel_l2={err:.3e}"
        );
    }

    Ok(())
}

fn make_test_dense_layer(
    idx: usize,
    attn_kind: AttentionKind,
    (h, inter): (usize, usize),
    attention: AttentionModule,
    seeds: [u32; 3],
) -> (LayerPlan, DecoderLayer) {
    let plan = LayerPlan {
        layer_idx: LayerIdx::new(idx),
        attention: attn_kind,
        attn_cfg: CfgIdx::new(0),
        mlp: MlpKind::Dense,
        mlp_cfg: CfgIdx::new(0),
    };
    let norm = || RmsNorm::new(h, 1e-6, vec![1.0_f32; h]);
    let mlp = MlpModule::Dense(Box::new(DenseMlp::new(
        make_affine4_linear(h, inter, seeds[0]),
        make_affine4_linear(h, inter, seeds[1]),
        make_affine4_linear(inter, h, seeds[2]),
    )));
    (
        plan,
        DecoderLayer {
            layer_idx: plan.layer_idx,
            plan,
            input_layernorm: norm(),
            post_self_attn_layernorm: None,
            attention,
            post_attention_layernorm: norm(),
            post_feedforward_layernorm: None,
            mlp,
            prerouter: None,
        },
    )
}

#[test]
fn test_l188e_qwen_f_proj_compaction_and_non_aliasing_concat_active_without_aliasing() -> Result<()>
{
    let inner = require_vulkan_device()?;
    let mut caps = inner.caps().clone();
    caps.kind_hint = gpu_compute::DeviceKindHint::DiscreteGpu;
    caps.supports_aliased_storage_bindings = false;
    caps.min_storage_buffer_offset_alignment = 256;
    let non_aliasing_dev: Arc<dyn ComputeDevice> = Arc::new(NonAliasingCapsWrapper { inner, caps });

    let kda = make_qwen_kda(1024, 16, 128, 71);
    let compact = try_compact_qwen_f_proj(&kda).ok_or_else(|| {
        Error::Compute("try_compact_qwen_f_proj must succeed for Qwen KDA".to_owned())
    })?;
    assert_eq!(compact.out_features, 16);
    assert_eq!(kda.f_proj.out_features, 2048);
    assert!(
        compact.w_q.len().saturating_mul(COMPACT_MAX_RATIO_DENOM) <= kda.f_proj.w_q.len(),
        "compact f_proj w_q ({}) must be <= 1/{COMPACT_MAX_RATIO_DENOM} of replicated f_proj ({})",
        compact.w_q.len(),
        kda.f_proj.w_q.len()
    );

    let (plan, layer) = make_test_dense_layer(
        0,
        AttentionKind::Kda,
        (1024, 256),
        AttentionModule::Kda(kda),
        [81, 83, 85],
    );
    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())?;
    cfg.hidden_size = 1024;
    cfg.vocab_size = 128;
    cfg.num_hidden_layers = 1;
    let model = Model::new(
        Arc::clone(&non_aliasing_dev),
        cfg,
        vec![plan],
        make_affine4_linear(1024, 128, 87),
        vec![layer],
        RmsNorm::new(1024, 1e-6, vec![1.0_f32; 1024]),
        make_affine4_linear(1024, 128, 89),
    );
    let gw = GraphWeights::upload(&model)?;
    let layer0 = gw.layer(LayerIdx::new(0))?;
    let AttentionWeights::Kda(ref kw) = layer0.attention else {
        return Err(Error::Compute("expected KDA attention weights".to_owned()));
    };
    assert!(
        kw.in_proj.is_some(),
        "non-aliasing device must still upload contiguous read-only KdaWeights::in_proj"
    );
    assert!(
        kw.in_proj_compact_f,
        "try_compact_qwen_f_proj must remain active when supports_aliased_storage_bindings == false"
    );

    let in_proj = kw
        .in_proj
        .as_ref()
        .ok_or_else(|| Error::Compute("missing in_proj".to_owned()))?;
    let expected_compact_wq_bytes =
        u64::try_from((4 * 2048 + 2 * 16) * 1024usize.div_euclid(NIBBLES_PER_WORD) * 4)
            .map_err(|e| Error::Config(format!("expected bytes overflow: {e}")))?;
    assert_eq!(in_proj.w_q.size_bytes(), expected_compact_wq_bytes);

    Ok(())
}

#[test]
fn test_l188e_qmv_packed_vec4_hoisted_sb_and_lm_head_reg_cache_parity() -> Result<()> {
    let devices: Vec<(String, Arc<dyn ComputeDevice>)> = vec![
        ("vulkan".to_owned(), require_vulkan_device()?),
        (
            "wgpu".to_owned(),
            Arc::new(WgpuDevice::new().map_err(cerr)?),
        ),
    ];

    let shapes = [
        (512usize, 512usize),
        (1024, 1024),
        (1024, 4608),
        (2048, 1024),
        (3584, 4096),
    ];

    for (label, dev) in &devices {
        let registry = KernelRegistry::new(Arc::clone(dev))?;
        for (idx, &(in_f, out_f)) in shapes.iter().enumerate() {
            let idx_u32 = u32::try_from(idx)
                .map_err(|e| Error::Config(format!("shape idx overflow: {e}")))?;
            let lin = make_affine4_linear(in_f, out_f, 300 + idx_u32);
            let x = det_vec(in_f, 0x488E_0000 + idx as u64, 0.4);
            let norm_w = det_vec(in_f, 0x488E_1000 + idx as u64, 0.5)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>();
            let eps = 1e-6_f32;

            let mut cpu_qmv = vec![0.0_f32; out_f];
            quant_linear_exact_f32_cpu(&lin, &x, &mut cpu_qmv);

            let mut x_normed = vec![0.0_f32; in_f];
            RmsNorm::new(in_f, eps, norm_w.clone()).forward(&x, &mut x_normed);
            let mut cpu_rms_qmv = vec![0.0_f32; out_f];
            quant_linear_exact_f32_cpu(&lin, &x_normed, &mut cpu_rms_qmv);

            let dev_w = DeviceQuantWeights::upload(
                dev.as_ref(),
                &lin,
                WeightRef::layer(LayerIdx::new(0), TensorRole::DenseGateProj),
            )?;
            let x_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &x).map_err(cerr)?;
            let nw_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &norm_w).map_err(cerr)?;
            let out_qmv = TypedBuffer::<f32>::storage(dev.as_ref(), out_f).map_err(cerr)?;
            let out_rms = TypedBuffer::<f32>::storage(dev.as_ref(), out_f).map_err(cerr)?;

            let in_u32 =
                u32::try_from(in_f).map_err(|e| Error::Config(format!("in_f overflow: {e}")))?;
            let out_u32 =
                u32::try_from(out_f).map_err(|e| Error::Config(format!("out_f overflow: {e}")))?;
            let lora_kernels = GqaRecordKernels::from(&registry).fused_lora_kernels();
            let mut cmd = CommandStream::recording(Arc::clone(dev)).map_err(cerr)?;
            ProjDispatch {
                proj: ProjBindings::base((&dev_w).into()),
                lora: None,
                input: &x_buf,
                output: &out_qmv,
                in_features: in_u32,
                out_features: out_u32,
            }
            .record_fused_proj(&mut cmd, &lora_kernels, None)?;
            ProjDispatch {
                proj: ProjBindings::base((&dev_w).into()),
                lora: None,
                input: &x_buf,
                output: &out_rms,
                in_features: in_u32,
                out_features: out_u32,
            }
            .record_rmsnorm_qmv(
                &mut cmd,
                registry.rmsnorm_qmv.as_ref(),
                &nw_buf,
                eps,
            )?;
            cmd.submit_and_wait().map_err(cerr)?;

            let gpu_qmv = out_qmv.read().map_err(cerr)?;
            let gpu_rms = out_rms.read().map_err(cerr)?;
            let err_qmv = rel_l2(&gpu_qmv, &cpu_qmv);
            let err_rms = rel_l2(&gpu_rms, &cpu_rms_qmv);
            assert!(
                err_qmv < PARITY_TOL,
                "[{label}] qmv_packed ({out_f}x{in_f}) rel_l2={err_qmv:.3e} >= {PARITY_TOL:.1e}"
            );
            assert!(
                err_rms < PARITY_TOL,
                "[{label}] rmsnorm_qmv_packed ({out_f}x{in_f}) rel_l2={err_rms:.3e} >= {PARITY_TOL:.1e}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_l188e_wgpu_dynamic_subgroups_and_hybrid_kda_gqa_forward_parity() -> Result<()> {
    const HIDDEN: usize = 1024;
    const INTER: usize = 2048;
    const VOCAB: usize = 4096;

    let wgpu_dev = WgpuDevice::new().map_err(cerr)?;
    let caps = wgpu_dev.caps().clone();
    if caps.kind_hint != gpu_compute::DeviceKindHint::Cpu {
        assert!(
            caps.subgroup.supports_basic && caps.subgroup.supports_arithmetic,
            "wgpu hardware adapter ({}) must enable dynamic subgroups (caps={:?})",
            wgpu_dev.name(),
            caps.subgroup
        );
    }

    let dev: Arc<dyn ComputeDevice> = Arc::new(wgpu_dev);
    let registry = KernelRegistry::new(Arc::clone(&dev))?;

    let kda = make_qwen_kda(HIDDEN, 16, 128, 501);
    let gqa = GqaAttention::new(
        GqaConfig {
            num_heads: 8,
            num_kv_heads: 2,
            head_dim: 256,
            softcap: 0.0,
            sliding_window: 0,
            rope_theta: 10_000.0,
            rope_style: RopeStyle::Neox,
            attn_output_gate: true,
            partial_rotary_factor: 0.25,
        },
        GqaProjections {
            q_proj: make_affine4_linear(HIDDEN, 8 * 256 * 2, 601),
            k_proj: make_affine4_linear(HIDDEN, 2 * 256, 603),
            v_proj: make_affine4_linear(HIDDEN, 2 * 256, 605),
            o_proj: make_affine4_linear(8 * 256, HIDDEN, 607),
            q_norm: Some(RmsNorm::new(256, 1e-6, vec![1.0_f32; 256])),
            k_norm: Some(RmsNorm::new(256, 1e-6, vec![1.0_f32; 256])),
        },
    );
    let (plan0, layer0) = make_test_dense_layer(
        0,
        AttentionKind::Kda,
        (HIDDEN, INTER),
        AttentionModule::Kda(kda),
        [701, 703, 705],
    );
    let (plan1, layer1) = make_test_dense_layer(
        1,
        AttentionKind::Gqa,
        (HIDDEN, INTER),
        AttentionModule::Gqa(gqa),
        [711, 713, 715],
    );

    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())?;
    cfg.hidden_size = HIDDEN;
    cfg.vocab_size = VOCAB;
    cfg.num_hidden_layers = 2;
    let model = Model::new(
        Arc::clone(&dev),
        cfg,
        vec![plan0, plan1],
        make_affine4_linear(HIDDEN, VOCAB, 801),
        vec![layer0, layer1],
        RmsNorm::new(HIDDEN, 1e-6, vec![1.0_f32; HIDDEN]),
        make_affine4_linear(HIDDEN, VOCAB, 803),
    );
    let weights = GraphWeights::upload(&model)?;
    let vk_dev = require_vulkan_device()?;
    let vk_registry = KernelRegistry::new(Arc::clone(&vk_dev))?;
    let vk_model = model.rebind_context(Arc::clone(&vk_dev));
    let vk_weights = GraphWeights::upload(&vk_model)?;
    let mut cpu_state = model.create_state();
    let mut gpu_state = model.create_state();
    gpu_state.allocate_device(dev.as_ref(), 32)?;
    let mut vk_state = vk_model.create_state();
    vk_state.allocate_device(vk_dev.as_ref(), 32)?;

    let region_pool = ScratchRegionPool::new();
    let vk_region_pool = ScratchRegionPool::new();
    let arena = TypedBuffer::<u32>::storage(dev.as_ref(), 64 * 1024).map_err(cerr)?;
    let h_buf = TypedBuffer::<f32>::storage(dev.as_ref(), HIDDEN).map_err(cerr)?;
    let out_logits = TypedBuffer::<f32>::storage(dev.as_ref(), VOCAB).map_err(cerr)?;
    let vk_arena = TypedBuffer::<u32>::storage(vk_dev.as_ref(), 256 * 1024).map_err(cerr)?;
    let vk_h_buf = TypedBuffer::<f32>::storage(vk_dev.as_ref(), HIDDEN).map_err(cerr)?;
    let vk_out_logits = TypedBuffer::<f32>::storage(vk_dev.as_ref(), VOCAB).map_err(cerr)?;
    let mut cpu_logits = vec![0.0_f32; VOCAB];
    let mut h_embed = vec![0.0_f32; HIDDEN];

    for (step, token_id) in [3u32, 17, 42].into_iter().enumerate() {
        model.forward_batch(&[token_id], &mut cpu_state, Some(&mut cpu_logits))?;
        model
            .word_embeddings
            .dequant_row(token_id as usize, &mut h_embed);
        h_buf.write(&h_embed).map_err(cerr)?;
        vk_h_buf.write(&h_embed).map_err(cerr)?;

        let mut cmd = CommandStream::recording(Arc::clone(&dev)).map_err(cerr)?;
        let params = ForwardParams {
            kernels: &registry,
            weights: &weights,
            state: &gpu_state,
            h_buf: &h_buf,
            arena: &arena,
            region_pool: Some(&region_pool),
            out_logits: &out_logits,
            hidden_clip: None,
            clip_counter_buf: None,
            out_token_id: None,
            slot_pool: None,
            profiler: None,
            taps: None,
        };
        model.record_forward(&mut cmd, &params)?;
        cmd.submit_and_wait().map_err(cerr)?;

        let mut vk_cmd = CommandStream::recording(Arc::clone(&vk_dev)).map_err(cerr)?;
        let vk_params = ForwardParams {
            kernels: &vk_registry,
            weights: &vk_weights,
            state: &vk_state,
            h_buf: &vk_h_buf,
            arena: &vk_arena,
            region_pool: Some(&vk_region_pool),
            out_logits: &vk_out_logits,
            hidden_clip: None,
            clip_counter_buf: None,
            out_token_id: None,
            slot_pool: None,
            profiler: None,
            taps: None,
        };
        vk_model.record_forward(&mut vk_cmd, &vk_params)?;
        vk_cmd.submit_and_wait().map_err(cerr)?;

        for st in &mut gpu_state.layers {
            if let LayerState::Gqa(cache) = st {
                cache.sync_from_device(step + 1)?;
            }
        }
        for st in &mut vk_state.layers {
            if let LayerState::Gqa(cache) = st {
                cache.sync_from_device(step + 1)?;
            }
        }
        let wgpu_logits = out_logits.read().map_err(cerr)?;
        let vk_logits = vk_out_logits.read().map_err(cerr)?;
        let err_vs_vk = rel_l2(&wgpu_logits, &vk_logits);
        assert!(
            err_vs_vk < PARITY_TOL,
            "wgpu vs vulkan hybrid KDA+GQA+lm_head step={step} token={token_id} rel_l2={err_vs_vk:.3e} >= {PARITY_TOL:.1e}"
        );
        let err_vs_cpu = rel_l2(&wgpu_logits, &cpu_logits);
        assert!(
            err_vs_cpu < Q8_ACT_CPU_TOL,
            "wgpu vs q8_act CPU hybrid KDA+GQA+lm_head step={step} token={token_id} rel_l2={err_vs_cpu:.3e} >= {Q8_ACT_CPU_TOL:.1e}"
        );
    }

    Ok(())
}
