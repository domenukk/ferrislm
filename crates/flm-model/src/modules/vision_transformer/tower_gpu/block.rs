//! Persistent weak-device weight caching and single-recorder GPU execution for [`VisionBlock`] (`L172.D.1`, `L180.E`).
//!
//! Packs per-head `q/k/v/o_cols` and `mlp_*` (`mlp_gate_or_fc1`, `mlp_up`, `mlp_down_or_fc2`)
//! directly inside [`VisionBlockDeviceWeights`] (`VBLOCK_WEIGHT_CACHE`) without inserting head
//! slices or MLP weights into `LINEAR_CACHE`, eliminating cache thrashing on multi-block `16`-head
//! `SwiGLU` vision towers.

use std::sync::Arc;

use flm_common::{Error, Result, Shape};
use flm_ops::{
    kernels::{GemmF32Spec, GemmLayout},
    registry::KernelRegistry,
    tensor::GpuTensor,
};
use gpu_compute::{ComputeDevice, Stage, recorder::CommandRecorder};

use super::{
    LinearDeviceWeights, get_or_upload_ones, push_linear_digest, record_cached_linear_no_barrier,
    record_cached_linear_with_barrier, upload_linear_unpooled,
};
use crate::{
    modules::{
        Linear,
        vision_transformer::{
            VIT_RMSNORM_EPS, WindowMaskKind, build_spatial_window_mask,
            device_cache::{
                CachedDeviceTensor, WeakDeviceWeightCache, WeightDigestBuilder,
                record_vit_submission,
            },
            extract_matrix_cols,
            gpu::{
                Rope2dLayout, build_2d_rope_coords_flat, get_or_compile_rope_2d,
                get_or_compile_row_softmax, is_cpu_device, record_2d_rope_head_no_barrier,
                record_compute_barrier, record_elementwise_unary, record_gemm_step,
                record_gemm_step_no_barrier, record_rmsnorm_rows, record_row_softmax_no_barrier,
                record_swiglu_mul, record_tensor_copy, submit_and_wait_recorder,
            },
            usize_to_f32_nonneg,
        },
    },
    vision::{block::VisionBlock, config::VisionActFn},
};

const VBLOCK_DIGEST_TAG: u64 = 0x5649_535F_424C_4B32;
const VGRID_DIGEST_TAG: u64 = 0x5649_535F_4752_4944;
const VSCRATCH_DIGEST_XOR: u64 = 0x9988;

#[derive(Debug)]
struct VisionBlockHeadWeights {
    q: LinearDeviceWeights,
    k: LinearDeviceWeights,
    v: LinearDeviceWeights,
    o_cols: CachedDeviceTensor,
}

#[derive(Debug)]
struct VisionBlockDeviceWeights {
    norm1: CachedDeviceTensor,
    o_bias: Option<CachedDeviceTensor>,
    heads: Vec<VisionBlockHeadWeights>,
    norm2: CachedDeviceTensor,
    mlp_gate_or_fc1: LinearDeviceWeights,
    mlp_up: Option<LinearDeviceWeights>,
    mlp_down_or_fc2: LinearDeviceWeights,
}

#[derive(Debug)]
struct VisionBlockCoordCache {
    coords_gpu: CachedDeviceTensor,
    win_mask_cpu: Option<Vec<f32>>,
    win_mask_gpu: Option<CachedDeviceTensor>,
}

#[derive(Debug)]
struct VisionBlockScratch {
    norm1_out: CachedDeviceTensor,
    after_attn: CachedDeviceTensor,
    q_heads: Vec<CachedDeviceTensor>,
    k_heads: Vec<CachedDeviceTensor>,
    v_heads: Vec<CachedDeviceTensor>,
    scores_heads: Vec<CachedDeviceTensor>,
    probs_heads: Vec<CachedDeviceTensor>,
    ctx_heads: Vec<CachedDeviceTensor>,
    norm2_out: CachedDeviceTensor,
    h1: CachedDeviceTensor,
    up: CachedDeviceTensor,
    act: CachedDeviceTensor,
}

static VBLOCK_WEIGHT_CACHE: WeakDeviceWeightCache<VisionBlockDeviceWeights> =
    WeakDeviceWeightCache::new();
static VBLOCK_COORD_CACHE: WeakDeviceWeightCache<VisionBlockCoordCache> =
    WeakDeviceWeightCache::new_untracked();
static VBLOCK_SCRATCH_CACHE: WeakDeviceWeightCache<VisionBlockScratch> =
    WeakDeviceWeightCache::new_untracked();

pub(super) fn prune_vision_block_caches() -> usize {
    VBLOCK_COORD_CACHE.prune();
    VBLOCK_SCRATCH_CACHE.prune();
    VBLOCK_WEIGHT_CACHE.prune_and_count()
}

const fn act_fn_digest_code(act_fn: VisionActFn) -> usize {
    match act_fn {
        VisionActFn::GeluErf => 1,
        VisionActFn::GeluTanh => 2,
        VisionActFn::Silu => 3,
        VisionActFn::Swiglu => 4,
    }
}

fn slice_linear_head_rows(linear: &Linear, h_off: usize, head_dim: usize) -> Result<Linear> {
    let in_f = linear.in_features;
    let w_start = h_off * in_f;
    let w_len = head_dim * in_f;
    let src_w = linear
        .weight
        .get(w_start..w_start + w_len)
        .ok_or_else(|| Error::InvalidShape("linear head weight slice out of bounds".to_owned()))?;
    let b = match linear.bias.as_ref() {
        Some(bias) => {
            let src_b = bias.get(h_off..h_off + head_dim).ok_or_else(|| {
                Error::InvalidShape("linear head bias slice out of bounds".to_owned())
            })?;
            Some(src_b.to_vec())
        }
        None => None,
    };
    Ok(Linear::new(in_f, head_dim, src_w.to_vec(), b))
}

impl VisionBlock {
    fn get_or_upload_block_weights(
        &self,
        dev: &Arc<dyn ComputeDevice>,
    ) -> Result<Arc<VisionBlockDeviceWeights>> {
        let mut d = WeightDigestBuilder::new(VBLOCK_DIGEST_TAG);
        d.push_usize(self.config.hidden_size);
        d.push_usize(self.config.num_attention_heads);
        d.push_usize(self.config.head_dim);
        d.push_usize(self.config.intermediate_size);
        d.push_usize(act_fn_digest_code(self.config.act_fn));
        d.push_f32_slice(&self.norm1_weight);
        push_linear_digest(&mut d, &self.q_proj);
        push_linear_digest(&mut d, &self.k_proj);
        push_linear_digest(&mut d, &self.v_proj);
        push_linear_digest(&mut d, &self.o_proj);
        d.push_f32_slice(&self.norm2_weight);
        push_linear_digest(&mut d, &self.mlp_gate_or_fc1);
        match self.mlp_up.as_ref() {
            Some(up) => {
                d.push_usize(1);
                push_linear_digest(&mut d, up);
            }
            None => d.push_usize(0),
        }
        push_linear_digest(&mut d, &self.mlp_down_or_fc2);

        let cache = &VBLOCK_WEIGHT_CACHE;
        cache.get_or_try_insert_with(dev, d.finish(), || {
            let hidden = self.config.hidden_size;
            let head_dim = self.config.head_dim;
            let norm1 = CachedDeviceTensor::upload_f32(
                dev,
                Shape::from([hidden]),
                &self.norm1_weight,
                false,
            )?;
            let o_bias = match self.o_proj.bias.as_ref() {
                Some(b) => Some(CachedDeviceTensor::upload_f32(
                    dev,
                    Shape::from([1, hidden]),
                    b,
                    false,
                )?),
                None => None,
            };
            let mut heads = Vec::with_capacity(self.config.num_attention_heads);
            for h in 0..self.config.num_attention_heads {
                let h_off = h * head_dim;
                let q_lin = slice_linear_head_rows(&self.q_proj, h_off, head_dim)?;
                let k_lin = slice_linear_head_rows(&self.k_proj, h_off, head_dim)?;
                let v_lin = slice_linear_head_rows(&self.v_proj, h_off, head_dim)?;
                let o_cols_vec = extract_matrix_cols(
                    &self.o_proj.weight,
                    self.o_proj.out_features,
                    self.o_proj.in_features,
                    h_off,
                    head_dim,
                )?;
                let o_cols = CachedDeviceTensor::upload_f32(
                    dev,
                    Shape::from([hidden, head_dim]),
                    &o_cols_vec,
                    false,
                )?;
                heads.push(VisionBlockHeadWeights {
                    q: upload_linear_unpooled(dev, &q_lin)?,
                    k: upload_linear_unpooled(dev, &k_lin)?,
                    v: upload_linear_unpooled(dev, &v_lin)?,
                    o_cols,
                });
            }
            let norm2 = CachedDeviceTensor::upload_f32(
                dev,
                Shape::from([hidden]),
                &self.norm2_weight,
                false,
            )?;
            let mlp_gate_or_fc1 = upload_linear_unpooled(dev, &self.mlp_gate_or_fc1)?;
            let mlp_up = match self.mlp_up.as_ref() {
                Some(up) => Some(upload_linear_unpooled(dev, up)?),
                None => None,
            };
            let mlp_down_or_fc2 = upload_linear_unpooled(dev, &self.mlp_down_or_fc2)?;
            Ok(VisionBlockDeviceWeights {
                norm1,
                o_bias,
                heads,
                norm2,
                mlp_gate_or_fc1,
                mlp_up,
                mlp_down_or_fc2,
            })
        })
    }

    fn get_or_upload_coords(
        &self,
        dev: &Arc<dyn ComputeDevice>,
        coords: &[[u32; 2]],
    ) -> Result<Arc<VisionBlockCoordCache>> {
        let coords_flat = build_2d_rope_coords_flat(coords);
        let mut d = WeightDigestBuilder::new(VGRID_DIGEST_TAG);
        d.push_usize(coords.len());
        match self.config.window_size {
            Some(ws) => d.push_usize(ws),
            None => d.push_usize(0),
        }
        for &[cy, cx] in coords {
            d.push_usize(cy as usize);
            d.push_usize(cx as usize);
        }
        let cache = &VBLOCK_COORD_CACHE;
        cache.get_or_try_insert_with(dev, d.finish(), || {
            let coords_gpu = CachedDeviceTensor::upload_u32_uncounted(
                dev,
                Shape::from([coords_flat.len().max(1)]),
                if coords_flat.is_empty() {
                    &[0]
                } else {
                    &coords_flat
                },
            )?;
            let (host_mask_opt, gpu_mask_opt) = match self.config.window_size {
                Some(w) => {
                    let mask = build_spatial_window_mask(coords, WindowMaskKind::CoordRadius(w))?;
                    let n = coords.len().max(1);
                    let mg =
                        CachedDeviceTensor::upload_f32_uncounted(dev, Shape::from([n, n]), &mask)?;
                    (Some(mask), Some(mg))
                }
                None => (None, None),
            };
            Ok(VisionBlockCoordCache {
                coords_gpu,
                win_mask_cpu: host_mask_opt,
                win_mask_gpu: gpu_mask_opt,
            })
        })
    }

    fn get_or_alloc_scratch(
        &self,
        dev: &Arc<dyn ComputeDevice>,
        num_tokens: usize,
    ) -> Result<Arc<VisionBlockScratch>> {
        let hidden = self.config.hidden_size;
        let head_dim = self.config.head_dim;
        let heads = self.config.num_attention_heads;
        let inter = self.config.intermediate_size;
        let mut d = WeightDigestBuilder::new(VBLOCK_DIGEST_TAG ^ VSCRATCH_DIGEST_XOR);
        d.push_usize(num_tokens);
        d.push_usize(hidden);
        d.push_usize(heads);
        d.push_usize(head_dim);
        d.push_usize(inter);
        let cache = &VBLOCK_SCRATCH_CACHE;
        cache.get_or_try_insert_with(dev, d.finish(), || {
            let alloc = |r: usize, c: usize| -> Result<CachedDeviceTensor> {
                CachedDeviceTensor::upload_f32_uncounted(
                    dev,
                    Shape::from([r.max(1), c.max(1)]),
                    &vec![0.0_f32; r.max(1) * c.max(1)],
                )
            };
            let mut q_heads = Vec::with_capacity(heads);
            let mut k_heads = Vec::with_capacity(heads);
            let mut v_heads = Vec::with_capacity(heads);
            let mut scores_heads = Vec::with_capacity(heads);
            let mut probs_heads = Vec::with_capacity(heads);
            let mut ctx_heads = Vec::with_capacity(heads);
            for _ in 0..heads {
                q_heads.push(alloc(num_tokens, head_dim)?);
                k_heads.push(alloc(num_tokens, head_dim)?);
                v_heads.push(alloc(num_tokens, head_dim)?);
                scores_heads.push(alloc(num_tokens, num_tokens)?);
                probs_heads.push(alloc(num_tokens, num_tokens)?);
                ctx_heads.push(alloc(num_tokens, head_dim)?);
            }
            Ok(VisionBlockScratch {
                norm1_out: alloc(num_tokens, hidden)?,
                after_attn: alloc(num_tokens, hidden)?,
                q_heads,
                k_heads,
                v_heads,
                scores_heads,
                probs_heads,
                ctx_heads,
                norm2_out: alloc(num_tokens, hidden)?,
                h1: alloc(num_tokens, inter)?,
                up: alloc(num_tokens, inter)?,
                act: alloc(num_tokens, inter)?,
            })
        })
    }

    /// Execute forward pass of [`VisionBlock`] on GPU via `registry` (`L172.D.1`, `L180.E`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::Compute`] if shapes mismatch or GPU dispatch fails.
    pub fn forward_gpu(
        &self,
        registry: &KernelRegistry,
        tokens: &mut [f32],
        coords: &[[u32; 2]],
    ) -> Result<()> {
        let num_tokens = coords.len();
        let hidden_size = self.config.hidden_size;
        if tokens.len() != num_tokens.saturating_mul(hidden_size) {
            return Err(Error::InvalidShape(format!(
                "VisionBlock::forward_gpu token count mismatch: got {} floats, expected {}",
                tokens.len(),
                num_tokens.saturating_mul(hidden_size)
            )));
        }
        if num_tokens == 0 {
            return Ok(());
        }
        let dev = &registry.device;
        let tok_gpu = GpuTensor::from_f32(
            Arc::clone(dev),
            Shape::from([num_tokens, hidden_size]),
            tokens,
        )?;
        let out_gpu = self.forward_tensor_gpu(registry, &tok_gpu, coords)?;
        let out_vec = out_gpu.read_f32()?;
        tokens.copy_from_slice(&out_vec);
        Ok(())
    }

    pub(super) fn prepare_gpu_caches(
        &self,
        dev: &Arc<dyn ComputeDevice>,
        coords: &[[u32; 2]],
    ) -> Result<()> {
        let num_tokens = coords.len();
        drop(self.get_or_upload_block_weights(dev)?);
        drop(self.get_or_upload_coords(dev, coords)?);
        drop(self.get_or_alloc_scratch(dev, num_tokens)?);
        drop(get_or_upload_ones(dev, num_tokens)?);
        if !is_cpu_device(dev) {
            drop(get_or_compile_rope_2d(dev)?);
            drop(get_or_compile_row_softmax(dev)?);
        }
        Ok(())
    }

    /// Execute [`VisionBlock`] on GPU over a device-resident tensor in a single command submission (`L180.E`).
    ///
    /// # Errors
    /// Returns [`Error`] if shapes mismatch or GPU recording/submission fails.
    pub fn forward_tensor_gpu(
        &self,
        registry: &KernelRegistry,
        tokens_gpu: &GpuTensor,
        coords: &[[u32; 2]],
    ) -> Result<GpuTensor> {
        let num_tokens = coords.len();
        let hidden_size = self.config.hidden_size;
        let dev = &registry.device;
        self.prepare_gpu_caches(dev, coords)?;
        let out_gpu =
            GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([num_tokens, hidden_size]))?;
        let mut keep = Vec::new();
        let mut rec = dev
            .recorder()
            .map_err(|e| Error::Compute(format!("VisionBlock recorder failed: {e}")))?;
        self.record_into_gpu(
            rec.as_mut(),
            registry,
            tokens_gpu,
            &out_gpu,
            coords,
            &mut keep,
        )?;
        submit_and_wait_recorder(rec)?;
        record_vit_submission(1);
        drop(keep);
        Ok(out_gpu)
    }

    pub(crate) fn record_into_gpu(
        &self,
        rec: &mut dyn CommandRecorder,
        registry: &KernelRegistry,
        tokens_gpu: &GpuTensor,
        out_gpu: &GpuTensor,
        coords: &[[u32; 2]],
        keep_alive: &mut Vec<GpuTensor>,
    ) -> Result<()> {
        let num_tokens = coords.len();
        let hidden_size = self.config.hidden_size;
        let head_dim = self.config.head_dim;
        let heads = self.config.num_attention_heads;
        let scale = 1.0_f32 / usize_to_f32_nonneg(head_dim).sqrt();
        let dev = &registry.device;
        let is_cpu = is_cpu_device(dev);

        let bw = self.get_or_upload_block_weights(dev)?;
        let coord_cache = self.get_or_upload_coords(dev, coords)?;
        let sc = self.get_or_alloc_scratch(dev, num_tokens)?;
        let ones_t1 = get_or_upload_ones(dev, num_tokens)?;
        let rope_k = if is_cpu {
            None
        } else {
            Some(get_or_compile_rope_2d(dev)?)
        };
        let softmax_k = if is_cpu {
            None
        } else {
            Some(get_or_compile_row_softmax(dev)?)
        };

        let n1_gpu = bw.norm1.to_gpu_tensor(dev);
        let norm1_out = sc.norm1_out.to_gpu_tensor(dev);
        let after_attn = sc.after_attn.to_gpu_tensor(dev);
        let coords_gpu = coord_cache.coords_gpu.to_gpu_tensor(dev);

        record_tensor_copy(rec, tokens_gpu, &after_attn)?;
        if let Some(ref ob_c) = bw.o_bias {
            let ob_gpu = ob_c.to_gpu_tensor(dev);
            record_gemm_step(
                rec,
                registry,
                &ones_t1,
                &ob_gpu,
                &after_attn,
                GemmF32Spec::new(num_tokens, hidden_size, 1, GemmLayout::NN)
                    .with_alpha_beta(1.0, 1.0),
            )?;
            keep_alive.push(ob_gpu);
        }
        record_rmsnorm_rows(
            rec,
            registry,
            tokens_gpu,
            &n1_gpu,
            &norm1_out,
            (num_tokens, hidden_size, VIT_RMSNORM_EPS),
        )?;

        let mut q_ts = Vec::with_capacity(heads);
        let mut k_ts = Vec::with_capacity(heads);
        let mut v_ts = Vec::with_capacity(heads);
        let mut s_ts = Vec::with_capacity(heads);
        let mut p_ts = Vec::with_capacity(heads);
        let mut c_ts = Vec::with_capacity(heads);
        let mut o_ws = Vec::with_capacity(heads);

        for h in 0..heads {
            let hw = bw
                .heads
                .get(h)
                .ok_or_else(|| Error::InvalidShape("VisionBlock head OOB".to_owned()))?;
            let get_sc = |list: &[CachedDeviceTensor]| -> Result<GpuTensor> {
                list.get(h)
                    .ok_or_else(|| Error::InvalidShape("VisionBlock scratch OOB".to_owned()))
                    .map(|t| t.to_gpu_tensor(dev))
            };
            let q_h = get_sc(&sc.q_heads)?;
            let k_h = get_sc(&sc.k_heads)?;
            let v_h = get_sc(&sc.v_heads)?;
            let s_h = get_sc(&sc.scores_heads)?;
            let p_h = get_sc(&sc.probs_heads)?;
            let c_h = get_sc(&sc.ctx_heads)?;

            for (lin_w, dst_t) in [(&hw.q, &q_h), (&hw.k, &k_h), (&hw.v, &v_h)] {
                record_cached_linear_no_barrier(
                    rec,
                    registry,
                    lin_w,
                    (&norm1_out, &ones_t1, dst_t),
                    (num_tokens, head_dim, hidden_size, 0.0),
                    keep_alive,
                )?;
            }
            o_ws.push(hw.o_cols.to_gpu_tensor(dev));
            q_ts.push(q_h);
            k_ts.push(k_h);
            v_ts.push(v_h);
            s_ts.push(s_h);
            p_ts.push(p_h);
            c_ts.push(c_h);
        }
        if !is_cpu {
            record_compute_barrier(rec)?;
        }

        for (q_h, k_h) in q_ts.iter().zip(k_ts.iter()) {
            record_2d_rope_head_no_barrier(
                rec,
                registry,
                rope_k.as_deref(),
                q_h,
                coords,
                &coords_gpu,
                (head_dim, Rope2dLayout::Neox),
            )?;
            record_2d_rope_head_no_barrier(
                rec,
                registry,
                rope_k.as_deref(),
                k_h,
                coords,
                &coords_gpu,
                (head_dim, Rope2dLayout::Neox),
            )?;
        }
        if !is_cpu {
            record_compute_barrier(rec)?;
        }

        let score_beta = if let (Some(mask_gpu_c), Some(mask_cpu)) =
            (&coord_cache.win_mask_gpu, &coord_cache.win_mask_cpu)
        {
            if is_cpu {
                for s_h in &s_ts {
                    s_h.write_f32(mask_cpu)?;
                }
            } else {
                let mask_gpu = mask_gpu_c.to_gpu_tensor(dev);
                rec.barrier(Stage::Compute, Stage::Transfer)
                    .map_err(|e| Error::Compute(format!("VisionBlock mask barrier: {e}")))?;
                for s_h in &s_ts {
                    rec.copy(mask_gpu.as_buffer_ref(), s_h.as_buffer_ref())
                        .map_err(|e| Error::Compute(format!("VisionBlock mask copy: {e}")))?;
                }
                rec.barrier(Stage::Transfer, Stage::Compute)
                    .map_err(|e| Error::Compute(format!("VisionBlock mask post-barrier: {e}")))?;
                keep_alive.push(mask_gpu);
            }
            1.0_f32
        } else {
            0.0_f32
        };

        let score_spec = GemmF32Spec::new(num_tokens, num_tokens, head_dim, GemmLayout::NT)
            .with_alpha_beta(scale, score_beta);
        for ((q_h, k_h), s_h) in q_ts.iter().zip(k_ts.iter()).zip(s_ts.iter()) {
            record_gemm_step_no_barrier(rec, registry, q_h, k_h, s_h, score_spec)?;
        }
        if !is_cpu {
            record_compute_barrier(rec)?;
        }

        for (s_h, p_h) in s_ts.iter().zip(p_ts.iter()) {
            record_row_softmax_no_barrier(
                rec,
                registry,
                softmax_k.as_deref(),
                s_h,
                p_h,
                num_tokens,
                num_tokens,
            )?;
        }
        if !is_cpu {
            record_compute_barrier(rec)?;
        }

        let ctx_spec = GemmF32Spec::new(num_tokens, head_dim, num_tokens, GemmLayout::NN);
        for ((p_h, v_h), c_h) in p_ts.iter().zip(v_ts.iter()).zip(c_ts.iter()) {
            record_gemm_step_no_barrier(rec, registry, p_h, v_h, c_h, ctx_spec)?;
        }
        if !is_cpu {
            record_compute_barrier(rec)?;
        }

        let out_spec = GemmF32Spec::new(num_tokens, hidden_size, head_dim, GemmLayout::NT)
            .with_alpha_beta(1.0, 1.0);
        for (c_h, o_w) in c_ts.iter().zip(o_ws.iter()) {
            record_gemm_step(rec, registry, c_h, o_w, &after_attn, out_spec)?;
        }

        self.record_mlp_into_gpu(
            rec,
            registry,
            (&bw, &sc),
            (&after_attn, &ones_t1, out_gpu),
            num_tokens,
            keep_alive,
        )?;
        keep_alive.extend([ones_t1, n1_gpu, norm1_out, after_attn, coords_gpu]);
        keep_alive.extend(q_ts);
        keep_alive.extend(k_ts);
        keep_alive.extend(v_ts);
        keep_alive.extend(s_ts);
        keep_alive.extend(p_ts);
        keep_alive.extend(c_ts);
        keep_alive.extend(o_ws);
        Ok(())
    }

    fn record_mlp_into_gpu(
        &self,
        rec: &mut dyn CommandRecorder,
        registry: &KernelRegistry,
        (bw, sc): (&VisionBlockDeviceWeights, &VisionBlockScratch),
        (after_attn, ones_t1, out_gpu): (&GpuTensor, &GpuTensor, &GpuTensor),
        num_tokens: usize,
        keep_alive: &mut Vec<GpuTensor>,
    ) -> Result<()> {
        let dev = &registry.device;
        let hidden_size = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let n2_gpu = bw.norm2.to_gpu_tensor(dev);
        let norm2_out = sc.norm2_out.to_gpu_tensor(dev);
        let h1_gpu = sc.h1.to_gpu_tensor(dev);
        let act_gpu = sc.act.to_gpu_tensor(dev);

        record_tensor_copy(rec, after_attn, out_gpu)?;
        record_rmsnorm_rows(
            rec,
            registry,
            after_attn,
            &n2_gpu,
            &norm2_out,
            (num_tokens, hidden_size, VIT_RMSNORM_EPS),
        )?;
        record_cached_linear_with_barrier(
            rec,
            registry,
            &bw.mlp_gate_or_fc1,
            (&norm2_out, ones_t1, &h1_gpu),
            (
                num_tokens,
                self.mlp_gate_or_fc1.out_features,
                self.mlp_gate_or_fc1.in_features,
                0.0,
            ),
            keep_alive,
        )?;
        match self.config.act_fn {
            VisionActFn::Swiglu => {
                let up_gpu = sc.up.to_gpu_tensor(dev);
                if let (Some(up_lin), Some(up_w)) = (&self.mlp_up, &bw.mlp_up) {
                    record_cached_linear_with_barrier(
                        rec,
                        registry,
                        up_w,
                        (&norm2_out, ones_t1, &up_gpu),
                        (num_tokens, up_lin.out_features, up_lin.in_features, 0.0),
                        keep_alive,
                    )?;
                } else {
                    up_gpu.write_f32(&vec![0.0_f32; num_tokens * inter])?;
                }
                record_swiglu_mul(rec, registry, &h1_gpu, &up_gpu, &act_gpu)?;
                keep_alive.push(up_gpu);
            }
            VisionActFn::GeluErf => {
                record_elementwise_unary(rec, registry.gelu_erf.as_ref(), &h1_gpu, &act_gpu, 1.0)?;
            }
            VisionActFn::GeluTanh => {
                record_elementwise_unary(rec, registry.gelu_tanh.as_ref(), &h1_gpu, &act_gpu, 1.0)?;
            }
            VisionActFn::Silu => {
                record_elementwise_unary(rec, registry.silu.as_ref(), &h1_gpu, &act_gpu, 1.0)?;
            }
        }
        record_cached_linear_with_barrier(
            rec,
            registry,
            &bw.mlp_down_or_fc2,
            (&act_gpu, ones_t1, out_gpu),
            (
                num_tokens,
                self.mlp_down_or_fc2.out_features,
                self.mlp_down_or_fc2.in_features,
                1.0,
            ),
            keep_alive,
        )?;
        keep_alive.extend([n2_gpu, norm2_out, h1_gpu, act_gpu]);
        Ok(())
    }
}
