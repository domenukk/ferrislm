//! GPU-assisted Latent Sparse MoE helpers (`ForceAll` streamed GEMVs and `wasm32` async MoE step, `L191.C`).

use flm_common::{Error, Result, WeightScheme};
use flm_quant::{
    k_quants::QK_K,
    q8_act::quantize_row_q8_1,
    strata::{
        STRATA_TYPE_BF16, STRATA_TYPE_Q4_0, STRATA_TYPE_Q8_0, dot_bf16_row_f32, gemv_bf16_f32,
        parse_nvfp4_expert_tail,
    },
};
use flm_simd::Q8_BLOCK_ELEMS;

use super::{
    BatchedGemvShape, GemvShape, StrataGpuAccel, StrataGpuPolicy,
    moe_batch::{
        AsyncMoePhase1Outputs, AsyncMoePhase1Request, AsyncMoePhase1Result, AsyncMoePhase2Inputs,
        AsyncMoePhase2Outputs, AsyncMoePhase2Result, SharedExpertPhase1Outcome,
    },
};
use crate::strata::{
    config::{StrataExpertFormat, StrataGeometry, StrataLayerExpertSpec},
    layout::{LayerBytes, MoeSharedTensorGroup, TensorSpan},
    num::{copy_at, sub, sub_mut, u64_to_usize},
    ops_hc_ple::{sigmoid_f32, silu_f32},
    ops_moe::{
        LatentQuantStrides, MoeLayerInputs, MoeScratch, RouterTopKBuffers, collect_active_groups,
        eval_routed_experts_step, pack_pooled_active_groups, project_active_d, project_pooled_u,
        router_topk_exact, scale_and_quantize_group_slots,
    },
    storage::{LatentDenseSpec, StrataWeightBackend, StreamStagingBuffers, dispatch_linear_gemv},
};

/// Synchronous pre-pass inside `with_layer_bytes` for [`finish_moe_layer_async`] (`L191.C`).
#[derive(Debug)]
pub(crate) struct AsyncMoeLayerPrep {
    pub(crate) sh_gate_scalar: f32,
    pub(crate) need_gpu_router: bool,
    pub(crate) cpu_shared_down: Option<Vec<f32>>,
}

/// Borrow-free synchronous prep inside `with_layer_bytes` so no `LayerBytes` is held across `.await`.
pub(crate) fn prepare_moe_for_async(
    x: &[f32],
    layer: usize,
    moe_w: &MoeSharedTensorGroup,
    layer_buf: LayerBytes<'_>,
    geom: &StrataGeometry,
    gpu: Option<&StrataGpuAccel>,
    sc: &mut MoeScratch<'_>,
) -> Result<AsyncMoeLayerPrep> {
    let width = geom.n_embd;
    let n_exp = geom.n_expert;
    let sh_ff = geom.n_ff_shared;
    let x_bpr = width.div_euclid(Q8_BLOCK_ELEMS);
    quantize_row_q8_1(x, sub_mut(sc.x_q8_1, 0, x_bpr));

    let sh_gate_scalar = sigmoid_f32(dot_bf16_row_f32(moe_w.shared_gate_inp.slice(layer_buf), x));
    let need_gpu_router = gpu.is_some_and(|g| g.will_dispatch_router(layer));
    if !need_gpu_router {
        gemv_bf16_f32(
            moe_w.router.slice(layer_buf),
            width,
            n_exp,
            x,
            sub_mut(sc.router_logits, 0, n_exp),
        );
    }
    let gpu_sh = gpu.is_some_and(|g| g.will_dispatch_shared_expert(layer));
    let cpu_shared_down = if gpu_sh {
        None
    } else {
        let x_act = sub(sc.x_q8_1, 0, x_bpr);
        let gate_s = sub_mut(sc.sh_gate, 0, sh_ff);
        let up_s = sub_mut(sc.sh_up, 0, sh_ff);
        dispatch_linear_gemv(
            moe_w.shared_gate.ggml_type,
            moe_w.shared_gate.slice(layer_buf),
            width,
            sh_ff,
            x,
            x_act,
            gate_s,
        )?;
        dispatch_linear_gemv(
            moe_w.shared_up.ggml_type,
            moe_w.shared_up.slice(layer_buf),
            width,
            sh_ff,
            x,
            x_act,
            up_s,
        )?;
        for (gv, &uv) in gate_s.iter_mut().zip(up_s.iter()) {
            *gv = silu_f32(*gv) * uv;
        }
        let mut down_vec = vec![0.0f32; width];
        crate::strata::storage::dispatch_linear_gemv_f32(
            moe_w.shared_down.ggml_type,
            moe_w.shared_down.slice(layer_buf),
            sh_ff,
            width,
            gate_s,
            &mut down_vec,
        )?;
        Some(down_vec)
    };
    Ok(AsyncMoeLayerPrep {
        sh_gate_scalar,
        need_gpu_router,
        cpu_shared_down,
    })
}

/// Borrowed per-layer latent MoE metadata for [`finish_moe_layer_async`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct AsyncMoeLayerSpec<'a> {
    pub(crate) exp_spec: &'a StrataLayerExpertSpec,
    pub(crate) du_spec: &'a LatentDenseSpec,
    pub(crate) layer_labels: &'a [u8],
    pub(crate) layer_inv_scale: Option<&'a [f32]>,
}

/// Borrowed immutable runtime handles for [`finish_moe_layer_async`].
#[derive(Clone, Copy)]
pub(crate) struct AsyncMoeRuntime<'a> {
    pub(crate) geom: &'a StrataGeometry,
    pub(crate) backend: &'a StrataWeightBackend,
    pub(crate) gpu: Option<&'a StrataGpuAccel>,
}

/// Resolved storage location for the layer's `shared_expert` `down` projection before residual add.
enum ResolvedSharedDown {
    /// Computed synchronously on CPU during [`prepare_moe_for_async`] or preserved out of `sc.u_tmp`.
    Owned(Vec<f32>),
    /// Computed on GPU directly into `sc.u_tmp[..width]`.
    InScratchUTmp,
}

/// Complete single-token Latent Sparse MoE + Shared Expert asynchronously (`wasm32` WebGPU, `L191.C`).
///
/// Batches the independent `x`-only GPU passes (`router`, `latent_D`, and `shared_expert`) into
/// one `CommandStream` submission and single readback (barrier 1), runs CPU top-k routing and
/// routed experts, then batches `latent_U` (plus any unfused `shared_down`) into a second
/// `CommandStream` submission and readback (barrier 2), cutting per-layer WebGPU sync barriers
/// from 4 (or 5 when unfused) down to at most 2.
pub(crate) async fn finish_moe_layer_async(
    x: &[f32],
    prep: AsyncMoeLayerPrep,
    layer_spec: AsyncMoeLayerSpec<'_>,
    runtime: AsyncMoeRuntime<'_>,
    staging: &mut StreamStagingBuffers,
    sc: &mut MoeScratch<'_>,
    block_out: &mut [f32],
) -> Result<()> {
    let AsyncMoeLayerSpec {
        exp_spec,
        du_spec,
        layer_labels,
        layer_inv_scale,
    } = layer_spec;
    let AsyncMoeRuntime { geom, backend, gpu } = runtime;
    let width = geom.n_embd;
    let n_exp = geom.n_expert;
    let top_k = geom.n_expert_used;
    let sh_ff = geom.n_ff_shared;
    let ell = exp_spec.latent_dim;
    let layer = exp_spec.layer;
    let super_stride = ell.div_euclid(QK_K);
    let block_stride = ell.div_euclid(Q8_BLOCK_ELEMS);

    let need_gpu_shared = prep.cpu_shared_down.is_none();
    let phase1 = match gpu {
        Some(g) => {
            g.try_moe_phase1_gpu_async(
                layer,
                x,
                AsyncMoePhase1Request {
                    include_router: prep.need_gpu_router,
                    include_shared_expert: need_gpu_shared,
                },
                AsyncMoePhase1Outputs {
                    router_logits: sub_mut(sc.router_logits, 0, n_exp),
                    xl_groups: sc.xl_groups,
                    shared_mid: sub_mut(sc.sh_gate, 0, sh_ff),
                    shared_down: sub_mut(sc.u_tmp, 0, width),
                },
            )
            .await?
        }
        None => AsyncMoePhase1Result {
            router_done: false,
            latent_d_done: false,
            shared_outcome: SharedExpertPhase1Outcome::NotDispatched,
        },
    };
    if prep.need_gpu_router && !phase1.router_done {
        return Err(Error::Compute(format!(
            "layer {layer} expected GPU router dispatch in AsyncMoeLayerPrep but router was not dispatched"
        )));
    }
    if need_gpu_shared && phase1.shared_outcome == SharedExpertPhase1Outcome::NotDispatched {
        return Err(Error::Compute(format!(
            "layer {layer} expected GPU shared_expert dispatch in AsyncMoeLayerPrep but shared_expert was not dispatched"
        )));
    }

    router_topk_exact(
        sub(sc.router_logits, 0, n_exp),
        top_k,
        RouterTopKBuffers {
            probs: sc.router_probs,
            taken: sc.router_taken,
            out_ids: sc.top_ids,
            out_weights: sc.top_weights,
        },
    );
    let active_groups =
        collect_active_groups(sub(sc.top_ids, 0, top_k), layer_labels, du_spec.num_groups);

    let zero_span = TensorSpan {
        file_offset: 0,
        rel_offset: 0,
        packed_offset: 0,
        byte_len: 0,
        ggml_type: 0,
        ne0: 0,
        ne1: 0,
    };
    let dummy_moe = MoeSharedTensorGroup {
        router: zero_span,
        shared_gate_inp: zero_span,
        shared_gate: zero_span,
        shared_up: zero_span,
        shared_down: zero_span,
    };
    let inp = MoeLayerInputs {
        moe_w: &dummy_moe,
        layer_buf: LayerBytes::resident(&[]),
        exp_spec,
        du_spec,
        layer_labels,
        layer_inv_scale,
        geom,
        backend,
        gpu,
    };

    let strides = LatentQuantStrides {
        super_stride,
        block_stride,
    };
    if phase1.latent_d_done {
        scale_and_quantize_group_slots(&inp, sc, &active_groups, strides);
    } else {
        project_active_d(x, &inp, staging, sc, &active_groups, strides)?;
    }

    eval_routed_experts_step(&inp, staging, sc, strides)?;

    let need_phase2_shared_down =
        phase1.shared_outcome == SharedExpertPhase1Outcome::MidReadyNeedsDown;
    let phase2 = if let Some(g) = gpu {
        let n_act = active_groups.len();
        let dispatch_u = g.will_dispatch_latent_du(layer);
        if dispatch_u && n_act > 0 {
            pack_pooled_active_groups(&inp, sc, &active_groups);
        }
        let pooled_len = if dispatch_u { n_act * ell } else { 0 };
        g.try_moe_phase2_gpu_async(
            layer,
            AsyncMoePhase2Inputs {
                active_groups: &active_groups,
                pooled_yl_per_active: sub(sc.xl_groups, 0, pooled_len),
                unfused_shared_mid: need_phase2_shared_down.then(|| sub(sc.sh_gate, 0, sh_ff)),
            },
            AsyncMoePhase2Outputs {
                block_out: sub_mut(block_out, 0, width),
                shared_down: sub_mut(sc.u_tmp, 0, width),
            },
        )
        .await?
    } else {
        AsyncMoePhase2Result {
            latent_u_done: false,
            shared_down_done: false,
        }
    };
    if need_phase2_shared_down && !phase2.shared_down_done {
        return Err(Error::Compute(format!(
            "layer {layer} expected unfused GPU shared_down in Phase 2 but it was not dispatched"
        )));
    }

    let mut resolved_shared = match prep.cpu_shared_down {
        Some(cpu_down) => ResolvedSharedDown::Owned(cpu_down),
        None => ResolvedSharedDown::InScratchUTmp,
    };
    if !phase2.latent_u_done {
        // `project_pooled_u` under `ForceAll` reuses `sc.u_tmp` as scratch; preserve GPU
        // `shared_down` before invoking the fallback so it cannot be overwritten.
        if matches!(resolved_shared, ResolvedSharedDown::InScratchUTmp)
            && gpu.is_some_and(|g| g.policy() == StrataGpuPolicy::ForceAll)
        {
            resolved_shared = ResolvedSharedDown::Owned(sub(sc.u_tmp, 0, width).to_vec());
        }
        project_pooled_u(&inp, staging, sc, &active_groups, block_stride, block_out)?;
    }

    match resolved_shared {
        ResolvedSharedDown::Owned(down_vec) => {
            for (dst, &sv) in sub_mut(block_out, 0, width).iter_mut().zip(down_vec.iter()) {
                *dst = prep.sh_gate_scalar.mul_add(sv, *dst);
            }
        }
        ResolvedSharedDown::InScratchUTmp => {
            for (dst, &sv) in sub_mut(block_out, 0, width)
                .iter_mut()
                .zip(sub(sc.u_tmp, 0, width).iter())
            {
                *dst = prep.sh_gate_scalar.mul_add(sv, *dst);
            }
        }
    }
    Ok(())
}

fn round_f32_q8_1(src: &[f32]) -> Vec<f32> {
    let n_blocks = src.len().div_euclid(Q8_BLOCK_ELEMS);
    let mut q8 = vec![flm_quant::q8_act::BlockQ8_1::default(); n_blocks];
    quantize_row_q8_1(src, &mut q8);
    let mut out = vec![0.0f32; src.len()];
    let (chunks, rem) = out.as_chunks_mut::<Q8_BLOCK_ELEMS>();
    debug_assert_eq!(rem.len(), 0);
    for (blk, dst_c) in q8.iter().zip(chunks.iter_mut()) {
        for (d, &q) in dst_c.iter_mut().zip(blk.qs.iter()) {
            *d = f32::from(q) * blk.d;
        }
    }
    out
}

/// Evaluate streamed routed experts (`Q3_K`/`IQ4_NL` or `NVFP4`) on GPU under `ForceAll`.
pub(crate) fn eval_experts_force_gpu(
    gpu: &StrataGpuAccel,
    inp: &MoeLayerInputs<'_>,
    staging: &mut StreamStagingBuffers,
    sc: &mut MoeScratch<'_>,
) -> Result<()> {
    let spec = inp.exp_spec;
    let top_k = inp.geom.n_expert_used;
    let ell = spec.latent_dim;
    let ff = spec.expert_ff;
    let blob_bytes = spec.blob_bytes;
    let dn_bytes_len = ell * spec.down_row_bytes;
    let res_all = inp.backend.resident_experts_bytes()?;
    for (rank, &eid) in sub(sc.top_ids, 0, top_k).iter().enumerate() {
        let blob: &[u8] = if let Some(exp_all) = res_all {
            let off = u64_to_usize(spec.layer_offset) + eid * blob_bytes;
            sub(exp_all, off, blob_bytes)
        } else {
            inp.backend.read_experts_sorted(
                spec.layer_offset,
                blob_bytes,
                std::slice::from_ref(&eid),
                &mut staging.experts_buf,
            )?;
            sub(&staging.experts_buf, 0, blob_bytes)
        };
        let grp = usize::from(copy_at(inp.layer_labels, eid, 0));
        let xl_g = sub(sc.xl_groups, grp * ell, ell);
        let gate_bytes = sub(blob, 0, spec.up_offset);
        let up_bytes = sub(blob, spec.up_offset, spec.down_offset - spec.up_offset);
        let down_bytes = sub(blob, spec.down_offset, dn_bytes_len);
        let yl_dst = sub_mut(sc.exp_yl, rank * ell, ell);
        match spec.format {
            StrataExpertFormat::Q3kIq4Nl => {
                let gu_shape = GemvShape {
                    out_features: ff,
                    in_features: ell,
                };
                let g_out = gpu.run_kquant_gemv(WeightScheme::Q3K, gate_bytes, xl_g, gu_shape)?;
                let u_out = gpu.run_kquant_gemv(WeightScheme::Q3K, up_bytes, xl_g, gu_shape)?;
                let mid = sub_mut(sc.exp_mid, rank * ff, ff);
                for ((dst, &gv), &uv) in mid.iter_mut().zip(g_out.iter()).zip(u_out.iter()) {
                    *dst = silu_f32(gv) * uv;
                }
                let mid_r = round_f32_q8_1(mid);
                let d_out = gpu.run_kquant_gemv(
                    WeightScheme::Iq4Nl,
                    down_bytes,
                    &mid_r,
                    GemvShape {
                        out_features: ell,
                        in_features: ff,
                    },
                )?;
                yl_dst.copy_from_slice(sub(&d_out, 0, ell));
            }
            StrataExpertFormat::Nvfp4 => {
                let tail_off = spec.tail_offset.unwrap_or(spec.down_offset + dn_bytes_len);
                let tail = parse_nvfp4_expert_tail(blob.get(tail_off..).unwrap_or(&[]))?;
                let xl_r = round_f32_q8_1(xl_g);
                let gu_shape = BatchedGemvShape {
                    batch: 1,
                    out_features: ff,
                    in_features: ell,
                };
                let g_out = gpu.run_nvfp4_gemv(gate_bytes, &xl_r, gu_shape, tail.s_gate)?;
                let u_out = gpu.run_nvfp4_gemv(up_bytes, &xl_r, gu_shape, tail.s_up)?;
                let mid = sub_mut(sc.exp_mid, rank * ff, ff);
                for ((dst, &gv), &uv) in mid.iter_mut().zip(g_out.iter()).zip(u_out.iter()) {
                    *dst = silu_f32(gv) * uv;
                }
                let mid_r = round_f32_q8_1(mid);
                let d_out = gpu.run_nvfp4_gemv(
                    down_bytes,
                    &mid_r,
                    BatchedGemvShape {
                        batch: 1,
                        out_features: ell,
                        in_features: ff,
                    },
                    tail.s_down,
                )?;
                yl_dst.copy_from_slice(sub(&d_out, 0, ell));
            }
        }
    }
    Ok(())
}

/// Dispatch an overflow linear GEMV (`Q8_0`, `Q4_0`, or `BF16`) on GPU under `ForceAll`.
pub(crate) fn run_linear_gemv_force_gpu(
    gpu: &StrataGpuAccel,
    ggml_type: u32,
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    x_f32: &[f32],
    y: &mut [f32],
) -> Result<()> {
    run_linear_gemv_force_gpu_impl(
        gpu,
        ggml_type,
        weights,
        GemvShape {
            out_features: out_rows,
            in_features: in_cols,
        },
        x_f32,
        true,
        y,
    )
}

/// Dispatch an overflow linear GEMV over unquantized `f32` activations (`shared_down`, `ForceAll`).
pub(crate) fn run_linear_gemv_force_gpu_f32(
    gpu: &StrataGpuAccel,
    ggml_type: u32,
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    x_f32: &[f32],
    y: &mut [f32],
) -> Result<()> {
    run_linear_gemv_force_gpu_impl(
        gpu,
        ggml_type,
        weights,
        GemvShape {
            out_features: out_rows,
            in_features: in_cols,
        },
        x_f32,
        false,
        y,
    )
}

fn run_linear_gemv_force_gpu_impl(
    gpu: &StrataGpuAccel,
    ggml_type: u32,
    weights: &[u8],
    shape: GemvShape,
    x_f32: &[f32],
    round_q8_1: bool,
    y: &mut [f32],
) -> Result<()> {
    let out_vec = match ggml_type {
        STRATA_TYPE_Q8_0 => {
            let x_buf;
            let x_arg: &[f32] = if round_q8_1 {
                x_buf = round_f32_q8_1(x_f32);
                &x_buf
            } else {
                x_f32
            };
            gpu.run_kquant_gemv(
                WeightScheme::Affine8 {
                    group: Q8_BLOCK_ELEMS,
                },
                weights,
                x_arg,
                shape,
            )?
        }
        STRATA_TYPE_Q4_0 => {
            let x_buf;
            let x_arg: &[f32] = if round_q8_1 {
                x_buf = round_f32_q8_1(x_f32);
                &x_buf
            } else {
                x_f32
            };
            gpu.run_kquant_gemv(
                WeightScheme::Affine4 {
                    group: Q8_BLOCK_ELEMS,
                },
                weights,
                x_arg,
                shape,
            )?
        }
        STRATA_TYPE_BF16 => gpu.run_bf16_gemv(
            weights,
            x_f32,
            BatchedGemvShape {
                batch: 1,
                out_features: shape.out_features,
                in_features: shape.in_features,
            },
            1.0,
        )?,
        other => {
            return Err(Error::InvalidDType(format!(
                "unsupported strata ForceAll GPU linear type {other}"
            )));
        }
    };
    sub_mut(y, 0, shape.out_features).copy_from_slice(sub(&out_vec, 0, shape.out_features));
    Ok(())
}
