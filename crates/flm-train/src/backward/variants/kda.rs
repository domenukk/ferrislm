//! Gated `DeltaNet` (`KDA`) recurrent block forward and GPU/CPU backward dispatchers (`L179.D`).
//!
//! Chains `short_conv1d_backward`, `l2norm_backward`, `fused_kda_gate_backward`,
//! `kda_chunk_backward`, and `rmsnorm_gated_backward` end-to-end across CPU and GPU backends.

use flm_ops::kernels::{
    backward::{
        FusedKdaGateBackwardInputs, KdaChunkBackwardInputs, KdaChunkBackwardSpec,
        RmsNormGatedBackwardInputs, ShortConv1dBackwardSpec, fused_kda_gate_backward_cpu,
        fused_kda_gate_backward_gpu, fused_kda_gate_forward_cpu, kda_chunk_backward_cpu,
        kda_chunk_backward_gpu, l2norm_backward_cpu, l2norm_backward_gpu, l2norm_forward_cpu,
        rmsnorm_gated_backward_cpu, rmsnorm_gated_backward_gpu, short_conv1d_backward_cpu,
        short_conv1d_backward_gpu, short_conv1d_with_bias_forward_cpu,
    },
    elementwise::silu_cpu,
};

use super::sigmoid_scalar;
use crate::{
    backward::{
        BackwardBackend, LoraProjectionTarget, MultiTargetLayerWeights, MultiTargetLoraConfig,
        arch::{KdaDecayMode, KdaLayerParams, NormGateActivation},
        dispatch::{LoraState, add_assign, bwd_linear, fwd_linear_cpu, fwd_linear_with_backend},
    },
    trainer::{TrainableLoraAdapter, gpu_resident::GpuLoraDeviceState, usize_to_f32_bounded},
};

const ERR_MISSING_KDA_PARAMS: &str = "KDA layer missing KdaLayerParams";

#[derive(Clone, Copy)]
pub(super) struct KdaArchOpts {
    pub gate_rank: usize,
    pub decay_mode: KdaDecayMode,
    pub norm_gate: NormGateActivation,
}

pub(in crate::backward) struct KdaFwdState {
    pub q_pre: Vec<f32>,
    pub k_pre: Vec<f32>,
    pub v_pre: Vec<f32>,
    pub q_conv: Vec<f32>,
    pub k_conv: Vec<f32>,
    pub v_conv: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub f_a: Vec<f32>,
    pub b_proj: Vec<f32>,
    pub alpha: Vec<f32>,
    pub beta: Vec<f32>,
    pub kda_out: Vec<f32>,
    pub z_gate: Vec<f32>,
    pub y_gated: Vec<f32>,
}

#[derive(Clone, Copy)]
struct KdaChunkOperands<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    alpha: &'a [f32],
    beta: &'a [f32],
    init_state: &'a [f32],
}

fn kda_chunk_forward_cpu(ops: KdaChunkOperands<'_>, spec: KdaChunkBackwardSpec) -> Vec<f32> {
    let KdaChunkOperands {
        q,
        k,
        v,
        alpha,
        beta,
        init_state,
    } = ops;
    let d = spec.head_dim;
    let hd_total = spec.num_heads * d;
    let mut state = init_state.to_vec();
    let mut out = vec![0.0_f32; spec.seq_len * hd_total];
    for t in 0..spec.seq_len {
        for head in 0..spec.num_heads {
            let hd_base = (t * spec.num_heads + head) * d;
            let b_val = beta.get(t * spec.num_heads + head).copied().unwrap_or(0.0);
            for row_i in 0..d {
                let row_base = (head * d + row_i) * d;
                let mut kv_mem = 0.0_f32;
                for col_j in 0..d {
                    let a_j = alpha.get(hd_base + col_j).copied().unwrap_or(0.0);
                    let k_j = k.get(hd_base + col_j).copied().unwrap_or(0.0);
                    if let Some(s_ij) = state.get_mut(row_base + col_j) {
                        *s_ij *= a_j;
                        kv_mem += *s_ij * k_j;
                    }
                }
                let v_i = v.get(hd_base + row_i).copied().unwrap_or(0.0);
                let delta = b_val * (v_i - kv_mem);
                let mut acc = 0.0_f32;
                for col_j in 0..d {
                    let k_j = k.get(hd_base + col_j).copied().unwrap_or(0.0);
                    let q_j = q.get(hd_base + col_j).copied().unwrap_or(0.0);
                    if let Some(s_ij) = state.get_mut(row_base + col_j) {
                        *s_ij += delta * k_j;
                        acc += *s_ij * q_j;
                    }
                }
                if let Some(dst) = out.get_mut(hd_base + row_i) {
                    *dst = acc;
                }
            }
        }
    }
    out
}

fn rmsnorm_gated_forward_cpu(
    x: &[f32],
    gate_raw: &[f32],
    weight: &[f32],
    hidden_dim: usize,
    eps: f32,
    norm_gate: NormGateActivation,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; x.len()];
    if hidden_dim == 0 {
        return out;
    }
    let dim_f32 = usize_to_f32_bounded(hidden_dim);
    let use_silu = norm_gate.uses_silu();
    for ((x_row, g_row), out_row) in x
        .chunks_exact(hidden_dim)
        .zip(gate_raw.chunks_exact(hidden_dim))
        .zip(out.chunks_exact_mut(hidden_dim))
    {
        let sum_sq: f32 = x_row.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0_f32 / (sum_sq / dim_f32 + eps).sqrt();
        for (((dst, &xv), &gv), &wv) in out_row.iter_mut().zip(x_row).zip(g_row).zip(weight) {
            let gate_val = if use_silu {
                silu_cpu(gv)
            } else {
                sigmoid_scalar(gv)
            };
            *dst = xv * inv_rms * wv * gate_val;
        }
    }
    out
}

pub(super) fn forward_kda_block(
    bk: BackwardBackend<'_>,
    resident: Option<&GpuLoraDeviceState>,
    cfg: &MultiTargetLoraConfig,
    (layer_idx, layer): (usize, &MultiTargetLayerWeights),
    adapters: &[TrainableLoraAdapter],
    (xn1, n): (&[f32], usize),
    opts: KdaArchOpts,
) -> Result<(Vec<f32>, KdaFwdState), String> {
    use LoraProjectionTarget::{KProj, OProj, QProj, VProj};
    let KdaArchOpts {
        gate_rank,
        decay_mode,
        norm_gate,
    } = opts;
    let (h, hd, eps) = (cfg.hidden_size, cfg.head_dim(), cfg.rms_norm_eps);
    let gpu_layer = resident.and_then(|r| r.layers.get(layer_idx));
    let fwd = |t: LoraProjectionTarget, inp: &[f32]| {
        let slot = layer.adapter_idx(t);
        let ad = slot.and_then(|i| adapters.get(i));
        let gp = gpu_layer.and_then(|gl| gl.projections.get(t.slot_index()));
        fwd_linear_with_backend(bk, resident, inp, n, (layer.projection(t), gp), (ad, slot))
    };
    let kp: &KdaLayerParams = layer.kda_params.as_ref().ok_or(ERR_MISSING_KDA_PARAMS)?;
    let q_pre = fwd(QProj, xn1)?;
    let k_pre = fwd(KProj, xn1)?;
    let v_pre = fwd(VProj, xn1)?;
    let conv_spec = ShortConv1dBackwardSpec {
        seq_len: n,
        channels: h,
    };
    let q_conv = short_conv1d_with_bias_forward_cpu(
        &q_pre,
        &kp.conv_q_init,
        &kp.conv_q_weight,
        &kp.conv_q_bias,
        conv_spec,
    );
    let k_conv = short_conv1d_with_bias_forward_cpu(
        &k_pre,
        &kp.conv_k_init,
        &kp.conv_k_weight,
        &kp.conv_k_bias,
        conv_spec,
    );
    let v_conv = short_conv1d_with_bias_forward_cpu(
        &v_pre,
        &kp.conv_v_init,
        &kp.conv_v_weight,
        &kp.conv_v_bias,
        conv_spec,
    );
    let q_norm = l2norm_forward_cpu(&q_conv, n * cfg.num_q_heads, hd, eps);
    let k_norm = l2norm_forward_cpu(&k_conv, n * cfg.num_q_heads, hd, eps);
    let f_a = fwd_linear_cpu(xn1, n, &kp.f_a_proj, None)?;
    let b_proj = fwd_linear_cpu(xn1, n, &kp.b_proj, None)?;
    let (use_softplus, lower_bound) = decay_mode.flags_and_bound();
    let (alpha, beta) = fused_kda_gate_forward_cpu(&FusedKdaGateBackwardInputs {
        f_a: &f_a,
        f_b: &kp.f_b_weight,
        a_log: &kp.a_log,
        dt_bias: &kp.dt_bias,
        b_proj: &b_proj,
        d_alpha: &[],
        d_beta: &[],
        seq_len: n,
        num_heads: cfg.num_q_heads,
        head_dim: hd,
        rank: gate_rank,
        lower_bound,
        use_softplus,
    })
    .map_err(|e| e.to_string())?;
    let kda_spec = KdaChunkBackwardSpec {
        seq_len: n,
        num_heads: cfg.num_q_heads,
        head_dim: hd,
    };
    let kda_out = kda_chunk_forward_cpu(
        KdaChunkOperands {
            q: &q_norm,
            k: &k_norm,
            v: &v_conv,
            alpha: &alpha,
            beta: &beta,
            init_state: &kp.init_state,
        },
        kda_spec,
    );
    let z_gate = fwd_linear_cpu(xn1, n, &kp.z_proj, None)?;
    let y_gated =
        rmsnorm_gated_forward_cpu(&kda_out, &z_gate, &kp.gated_norm_weight, h, eps, norm_gate);
    let o_out = fwd(OProj, &y_gated)?;
    Ok((
        o_out,
        KdaFwdState {
            q_pre,
            k_pre,
            v_pre,
            q_conv,
            k_conv,
            v_conv,
            q_norm,
            k_norm,
            f_a,
            b_proj,
            alpha,
            beta,
            kda_out,
            z_gate,
            y_gated,
        },
    ))
}

pub(super) fn backward_kda_block(
    bk: BackwardBackend<'_>,
    resident: Option<&GpuLoraDeviceState>,
    cfg: &MultiTargetLoraConfig,
    (layer_idx, layer): (usize, &MultiTargetLayerWeights),
    (xn1, d_hm, n): (&[f32], &[f32], usize),
    (st, opts): (&KdaFwdState, KdaArchOpts),
    (ads, grads): LoraState<'_>,
) -> Result<Vec<f32>, String> {
    use LoraProjectionTarget::{KProj, OProj, QProj, VProj};
    let KdaArchOpts {
        gate_rank,
        decay_mode,
        norm_gate,
    } = opts;
    let (h, hd, eps) = (cfg.hidden_size, cfg.head_dim(), cfg.rms_norm_eps);
    let gpu_layer = resident.and_then(|r| r.layers.get(layer_idx));
    let bwd_proj = |tgt: LoraProjectionTarget, inp: &[f32], dy_s: &[f32], grs: &mut [_]| {
        let proj = layer.projection(tgt);
        let gp = gpu_layer.and_then(|gl| gl.projections.get(tgt.slot_index()));
        let slot = layer.adapter_idx(tgt);
        bwd_linear(bk, resident, (inp, dy_s, n), (proj, gp), slot, (ads, grs))
    };
    let kp: &KdaLayerParams = layer.kda_params.as_ref().ok_or(ERR_MISSING_KDA_PARAMS)?;
    let d_y_gated = bwd_proj(OProj, &st.y_gated, d_hm, grads)?;
    let rg_in = RmsNormGatedBackwardInputs {
        x: &st.kda_out,
        gate_raw: &st.z_gate,
        weight: &kp.gated_norm_weight,
        dy: &d_y_gated,
        num_tokens: n,
        hidden_dim: h,
        eps,
        use_silu: norm_gate.uses_silu(),
    };
    let rg = match bk {
        BackwardBackend::Cpu => rmsnorm_gated_backward_cpu(rg_in),
        BackwardBackend::Gpu(dev) => rmsnorm_gated_backward_gpu(dev, rg_in),
    }
    .map_err(|e| e.to_string())?;
    let mut dx1 = bwd_linear(
        bk,
        None,
        (xn1, &rg.dgate, n),
        (&kp.z_proj, None),
        None,
        (ads, grads),
    )?;
    let kda_in = KdaChunkBackwardInputs {
        q: &st.q_norm,
        k: &st.k_norm,
        v: &st.v_conv,
        alpha: &st.alpha,
        beta: &st.beta,
        init_state: &kp.init_state,
        d_out: &rg.dx,
    };
    let kda_spec = KdaChunkBackwardSpec {
        seq_len: n,
        num_heads: cfg.num_q_heads,
        head_dim: hd,
    };
    let kc = match bk {
        BackwardBackend::Cpu => kda_chunk_backward_cpu(kda_in, kda_spec),
        BackwardBackend::Gpu(dev) => kda_chunk_backward_gpu(dev, kda_in, kda_spec),
    }
    .map_err(|e| e.to_string())?;
    let (use_softplus, lower_bound) = decay_mode.flags_and_bound();
    let fg_in = FusedKdaGateBackwardInputs {
        f_a: &st.f_a,
        f_b: &kp.f_b_weight,
        a_log: &kp.a_log,
        dt_bias: &kp.dt_bias,
        b_proj: &st.b_proj,
        d_alpha: &kc.d_alpha,
        d_beta: &kc.d_beta,
        seq_len: n,
        num_heads: cfg.num_q_heads,
        head_dim: hd,
        rank: gate_rank,
        lower_bound,
        use_softplus,
    };
    let fg = match bk {
        BackwardBackend::Cpu => fused_kda_gate_backward_cpu(&fg_in),
        BackwardBackend::Gpu(dev) => fused_kda_gate_backward_gpu(dev, &fg_in),
    }
    .map_err(|e| e.to_string())?;
    add_assign(
        &mut dx1,
        &bwd_linear(
            bk,
            None,
            (xn1, &fg.d_f_a, n),
            (&kp.f_a_proj, None),
            None,
            (ads, grads),
        )?,
    );
    add_assign(
        &mut dx1,
        &bwd_linear(
            bk,
            None,
            (xn1, &fg.d_b_proj, n),
            (&kp.b_proj, None),
            None,
            (ads, grads),
        )?,
    );
    let l2_rows = n * cfg.num_q_heads;
    let grad_query_conv = match bk {
        BackwardBackend::Cpu => l2norm_backward_cpu(&st.q_conv, &kc.dq, l2_rows, hd, eps),
        BackwardBackend::Gpu(dev) => l2norm_backward_gpu(dev, &st.q_conv, &kc.dq, l2_rows, hd, eps),
    }
    .map_err(|e| e.to_string())?;
    let grad_key_conv = match bk {
        BackwardBackend::Cpu => l2norm_backward_cpu(&st.k_conv, &kc.dk, l2_rows, hd, eps),
        BackwardBackend::Gpu(dev) => l2norm_backward_gpu(dev, &st.k_conv, &kc.dk, l2_rows, hd, eps),
    }
    .map_err(|e| e.to_string())?;
    let conv_spec = ShortConv1dBackwardSpec {
        seq_len: n,
        channels: h,
    };
    let sc_q = run_short_conv_bwd(
        bk,
        ShortConvOperands {
            x: &st.q_pre,
            init_state: &kp.conv_q_init,
            weight: &kp.conv_q_weight,
            bias: &kp.conv_q_bias,
            dy: &grad_query_conv,
        },
        conv_spec,
    )?;
    let sc_k = run_short_conv_bwd(
        bk,
        ShortConvOperands {
            x: &st.k_pre,
            init_state: &kp.conv_k_init,
            weight: &kp.conv_k_weight,
            bias: &kp.conv_k_bias,
            dy: &grad_key_conv,
        },
        conv_spec,
    )?;
    let sc_v = run_short_conv_bwd(
        bk,
        ShortConvOperands {
            x: &st.v_pre,
            init_state: &kp.conv_v_init,
            weight: &kp.conv_v_weight,
            bias: &kp.conv_v_bias,
            dy: &kc.dv,
        },
        conv_spec,
    )?;
    add_assign(&mut dx1, &bwd_proj(QProj, xn1, &sc_q, grads)?);
    add_assign(&mut dx1, &bwd_proj(KProj, xn1, &sc_k, grads)?);
    add_assign(&mut dx1, &bwd_proj(VProj, xn1, &sc_v, grads)?);
    Ok(dx1)
}

#[derive(Clone, Copy)]
struct ShortConvOperands<'a> {
    x: &'a [f32],
    init_state: &'a [f32],
    weight: &'a [f32],
    bias: &'a [f32],
    dy: &'a [f32],
}

fn run_short_conv_bwd(
    bk: BackwardBackend<'_>,
    ops: ShortConvOperands<'_>,
    spec: ShortConv1dBackwardSpec,
) -> Result<Vec<f32>, String> {
    let ShortConvOperands {
        x,
        init_state,
        weight,
        bias,
        dy,
    } = ops;
    let grads = match bk {
        BackwardBackend::Cpu => short_conv1d_backward_cpu(x, init_state, weight, bias, dy, spec),
        BackwardBackend::Gpu(dev) => {
            short_conv1d_backward_gpu(dev, x, init_state, weight, bias, dy, spec)
        }
    }
    .map_err(|e| e.to_string())?;
    Ok(grads.dx)
}
