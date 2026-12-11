//! FFN (`SwiGLU`, `GeLU`, `SiLU`, `SparseMoE`) forward/backward dispatchers and [`Tape`] node
//! recording across architectural layer variants (`L179.D`).

use flm_ops::kernels::{
    backward::{
        RouterTopkBackwardSpec, RouterTopkMode, gelu_backward_cpu, gelu_backward_gpu,
        gelu_tanh_forward_cpu, qmv_transposed_4bit_cpu, qmv_transposed_4bit_gpu,
        router_topk_backward_cpu, router_topk_backward_gpu, router_topk_forward_cpu,
        silu_backward_cpu, silu_backward_gpu, swiglu_backward_cpu, swiglu_backward_gpu,
    },
    conv::SHORT_CONV_KERNEL_SIZE,
    elementwise::{silu_cpu, swiglu_cpu},
};

use super::sigmoid_scalar;
use crate::{
    backward::{
        BackwardBackend, LoraProjectionTarget, MultiTargetLayerWeights, MultiTargetLoraConfig,
        arch::{
            GqaQueryMode, LoraAttentionVariant, LoraFfnVariant, LoraLayerArch, LoraRotaryMode,
            MoeLayerParams,
        },
        dispatch::{LoraState, add_assign, bwd_linear, fwd_linear_cpu, fwd_linear_with_backend},
    },
    ops::Op,
    tape::Tape,
    trainer::{
        FrozenLinear4Bit, LoraAdapterGradients, TrainableLoraAdapter,
        gpu_resident::GpuLoraDeviceState,
    },
};

const SOFTMAX_DENOM_EPS: f32 = 1.0e-20;
const SOFTMAX_MAX_SEED: f32 = -1.0e30;
const ERR_MISSING_MOE_PARAMS: &str = "SparseMoe layer missing MoeLayerParams";

pub(in crate::backward) struct MoeActiveTokenCache {
    eg: Vec<f32>,
    eu: Vec<f32>,
}

pub(in crate::backward) enum FfnFwdCache {
    Dense {
        gate: Vec<f32>,
        up: Vec<f32>,
        act_gate: Vec<f32>,
        hidden_ffn: Vec<f32>,
    },
    SparseMoe {
        shared_gate: Vec<f32>,
        shared_up: Vec<f32>,
        shared_sw: Vec<f32>,
        router_logits: Vec<f32>,
        selected_indices: Vec<u32>,
        expert_outputs: Vec<f32>,
        expert_caches: Vec<MoeActiveTokenCache>,
    },
}

fn select_topk_experts_row(logits_row: &[f32], top_k: usize) -> Vec<u32> {
    let mut ranked: Vec<(usize, f32)> = logits_row.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked
        .into_iter()
        .take(top_k)
        .filter_map(|(idx, _)| match u32::try_from(idx) {
            Ok(v) => Some(v),
            Err(err) => {
                tracing::trace!(%err, "expert index overflow");
                None
            }
        })
        .collect()
}

fn compute_router_combine_weights(
    logits_row: &[f32],
    selected: &[u32],
    routed_scaling: f32,
    mode: RouterTopkMode,
) -> Vec<f32> {
    let selected_logits: Vec<f32> = selected
        .iter()
        .map(|&idx| logits_row.get(idx as usize).copied().unwrap_or(0.0))
        .collect();
    match mode {
        RouterTopkMode::ScaledSigmoid => selected_logits
            .iter()
            .map(|&l| routed_scaling * sigmoid_scalar(l))
            .collect(),
        RouterTopkMode::NormalizedSoftmax => {
            let max_s = selected_logits
                .iter()
                .copied()
                .fold(SOFTMAX_MAX_SEED, f32::max);
            let mut probs: Vec<f32> = selected_logits.iter().map(|&l| (l - max_s).exp()).collect();
            let sum_e: f32 = probs.iter().sum();
            let inv = routed_scaling / (sum_e + SOFTMAX_DENOM_EPS);
            for p in &mut probs {
                *p *= inv;
            }
            probs
        }
    }
}

fn bwd_frozen_qmv_single(
    bk: BackwardBackend<'_>,
    proj: &FrozenLinear4Bit,
    dy: &[f32],
) -> Result<Vec<f32>, String> {
    let q = &proj.quantized;
    match bk {
        BackwardBackend::Cpu => qmv_transposed_4bit_cpu(
            dy,
            &q.w_q,
            &q.scales,
            &q.biases,
            proj.out_features,
            proj.in_features,
        ),
        BackwardBackend::Gpu(dev) => qmv_transposed_4bit_gpu(
            dev,
            dy,
            &q.w_q,
            &q.scales,
            &q.biases,
            proj.out_features,
            proj.in_features,
        ),
    }
    .map_err(|e| e.to_string())
}

pub(in crate::backward) fn forward_ffn_variant(
    bk: BackwardBackend<'_>,
    resident: Option<&GpuLoraDeviceState>,
    cfg: &MultiTargetLoraConfig,
    (layer_idx, layer): (usize, &MultiTargetLayerWeights),
    adapters: &[TrainableLoraAdapter],
    xn2: &[f32],
    seq_len: usize,
) -> Result<(Vec<f32>, FfnFwdCache), String> {
    use LoraProjectionTarget::{DownProj, GateProj, UpProj};
    let (h, inter) = (cfg.hidden_size, cfg.intermediate_size);
    let gpu_layer = resident.and_then(|r| r.layers.get(layer_idx));
    let fwd = |t: LoraProjectionTarget, inp: &[f32]| {
        let slot = layer.adapter_idx(t);
        let ad = slot.and_then(|i| adapters.get(i));
        let gp = gpu_layer.and_then(|gl| gl.projections.get(t.slot_index()));
        fwd_linear_with_backend(
            bk,
            resident,
            inp,
            seq_len,
            (layer.projection(t), gp),
            (ad, slot),
        )
    };
    let gate = fwd(GateProj, xn2)?;
    let up = fwd(UpProj, xn2)?;
    match layer.layer_arch.ffn {
        LoraFfnVariant::SwiGlu => {
            let mut hidden_ffn = vec![0.0_f32; seq_len * inter];
            swiglu_cpu(&gate, &up, &mut hidden_ffn);
            let out = fwd(DownProj, &hidden_ffn)?;
            Ok((
                out,
                FfnFwdCache::Dense {
                    gate,
                    up,
                    act_gate: Vec::new(),
                    hidden_ffn,
                },
            ))
        }
        LoraFfnVariant::GeluMlp => {
            let act_gate = gelu_tanh_forward_cpu(&gate);
            let hidden_ffn: Vec<f32> = act_gate.iter().zip(&up).map(|(&a, &u)| a * u).collect();
            let out = fwd(DownProj, &hidden_ffn)?;
            Ok((
                out,
                FfnFwdCache::Dense {
                    gate,
                    up,
                    act_gate,
                    hidden_ffn,
                },
            ))
        }
        LoraFfnVariant::SiluMlp => {
            let act_gate: Vec<f32> = gate.iter().map(|&g| silu_cpu(g)).collect();
            let hidden_ffn: Vec<f32> = act_gate.iter().zip(&up).map(|(&a, &u)| a * u).collect();
            let out = fwd(DownProj, &hidden_ffn)?;
            Ok((
                out,
                FfnFwdCache::Dense {
                    gate,
                    up,
                    act_gate,
                    hidden_ffn,
                },
            ))
        }
        LoraFfnVariant::SparseMoe {
            num_experts,
            top_k,
            routed_scaling,
            router_mode,
        } => {
            let mp: &MoeLayerParams = layer.moe_params.as_ref().ok_or(ERR_MISSING_MOE_PARAMS)?;
            let mut shared_sw = vec![0.0_f32; seq_len * inter];
            swiglu_cpu(&gate, &up, &mut shared_sw);
            let mut mlp_out = fwd(DownProj, &shared_sw)?;
            let router_ad = mp.router_lora_slot.and_then(|s| adapters.get(s));
            let router_logits = fwd_linear_cpu(xn2, seq_len, &mp.router_proj, router_ad)?;
            let mut selected_indices = Vec::with_capacity(seq_len * top_k);
            let mut expert_outputs = Vec::with_capacity(seq_len * top_k * h);
            let mut expert_caches = Vec::with_capacity(seq_len * top_k);
            for (x_tok, logits_row) in xn2
                .chunks_exact(h)
                .zip(router_logits.chunks_exact(num_experts))
            {
                let sel = select_topk_experts_row(logits_row, top_k);
                for &exp_idx in &sel {
                    let Some(exp) = mp.experts.get(exp_idx as usize) else {
                        return Err(ERR_MISSING_MOE_PARAMS.to_owned());
                    };
                    let eg = fwd_linear_cpu(x_tok, 1, &exp.gate_proj, None)?;
                    let eu = fwd_linear_cpu(x_tok, 1, &exp.up_proj, None)?;
                    let mut esw = vec![0.0_f32; inter];
                    swiglu_cpu(&eg, &eu, &mut esw);
                    let e_out = fwd_linear_cpu(&esw, 1, &exp.down_proj, None)?;
                    expert_outputs.extend_from_slice(&e_out);
                    expert_caches.push(MoeActiveTokenCache { eg, eu });
                }
                selected_indices.extend_from_slice(&sel);
            }
            let r_spec = RouterTopkBackwardSpec {
                seq_len,
                num_experts,
                top_k,
                hidden_dim: h,
                routed_scaling,
                mode: router_mode,
            };
            let routed_out =
                router_topk_forward_cpu(&router_logits, &selected_indices, &expert_outputs, r_spec);
            add_assign(&mut mlp_out, &routed_out);
            Ok((
                mlp_out,
                FfnFwdCache::SparseMoe {
                    shared_gate: gate,
                    shared_up: up,
                    shared_sw,
                    router_logits,
                    selected_indices,
                    expert_outputs,
                    expert_caches,
                },
            ))
        }
    }
}

pub(in crate::backward) fn backward_ffn_variant(
    bk: BackwardBackend<'_>,
    resident: Option<&GpuLoraDeviceState>,
    cfg: &MultiTargetLoraConfig,
    (layer_idx, layer): (usize, &MultiTargetLayerWeights),
    (xn2, dy, seq_len): (&[f32], &[f32], usize),
    cache: &FfnFwdCache,
    (ads, grads): LoraState<'_>,
) -> Result<Vec<f32>, String> {
    use LoraProjectionTarget::{DownProj, GateProj, UpProj};
    let h = cfg.hidden_size;
    let gpu_layer = resident.and_then(|r| r.layers.get(layer_idx));
    let bwd_proj =
        |tgt: LoraProjectionTarget, inp: &[f32], dy_s: &[f32], grs: &mut [LoraAdapterGradients]| {
            let proj = layer.projection(tgt);
            let gp = gpu_layer.and_then(|gl| gl.projections.get(tgt.slot_index()));
            let slot = layer.adapter_idx(tgt);
            bwd_linear(
                bk,
                resident,
                (inp, dy_s, seq_len),
                (proj, gp),
                slot,
                (ads, grs),
            )
        };
    match (layer.layer_arch.ffn, cache) {
        (
            LoraFfnVariant::SwiGlu,
            FfnFwdCache::Dense {
                gate,
                up,
                hidden_ffn,
                ..
            },
        ) => {
            let d_sw = bwd_proj(DownProj, hidden_ffn, dy, grads)?;
            let (dg, du) = match bk {
                BackwardBackend::Cpu => swiglu_backward_cpu(gate, up, &d_sw),
                BackwardBackend::Gpu(dev) => swiglu_backward_gpu(dev, gate, up, &d_sw),
            }
            .map_err(|e| e.to_string())?;
            let mut dx2 = bwd_proj(GateProj, xn2, &dg, grads)?;
            add_assign(&mut dx2, &bwd_proj(UpProj, xn2, &du, grads)?);
            Ok(dx2)
        }
        (
            LoraFfnVariant::GeluMlp,
            FfnFwdCache::Dense {
                gate,
                up,
                act_gate,
                hidden_ffn,
            },
        ) => {
            let d_ffn = bwd_proj(DownProj, hidden_ffn, dy, grads)?;
            let du: Vec<f32> = d_ffn.iter().zip(act_gate).map(|(&d, &a)| d * a).collect();
            let d_act: Vec<f32> = d_ffn.iter().zip(up).map(|(&d, &u)| d * u).collect();
            let dg = match bk {
                BackwardBackend::Cpu => gelu_backward_cpu(gate, &d_act),
                BackwardBackend::Gpu(dev) => gelu_backward_gpu(dev, gate, &d_act),
            }
            .map_err(|e| e.to_string())?;
            let mut dx2 = bwd_proj(GateProj, xn2, &dg, grads)?;
            add_assign(&mut dx2, &bwd_proj(UpProj, xn2, &du, grads)?);
            Ok(dx2)
        }
        (
            LoraFfnVariant::SiluMlp,
            FfnFwdCache::Dense {
                gate,
                up,
                act_gate,
                hidden_ffn,
            },
        ) => {
            let d_ffn = bwd_proj(DownProj, hidden_ffn, dy, grads)?;
            let du: Vec<f32> = d_ffn.iter().zip(act_gate).map(|(&d, &a)| d * a).collect();
            let d_act: Vec<f32> = d_ffn.iter().zip(up).map(|(&d, &u)| d * u).collect();
            let dg = match bk {
                BackwardBackend::Cpu => silu_backward_cpu(gate, &d_act),
                BackwardBackend::Gpu(dev) => silu_backward_gpu(dev, gate, &d_act),
            }
            .map_err(|e| e.to_string())?;
            let mut dx2 = bwd_proj(GateProj, xn2, &dg, grads)?;
            add_assign(&mut dx2, &bwd_proj(UpProj, xn2, &du, grads)?);
            Ok(dx2)
        }
        (
            LoraFfnVariant::SparseMoe {
                num_experts,
                top_k,
                routed_scaling,
                router_mode,
            },
            FfnFwdCache::SparseMoe {
                shared_gate,
                shared_up,
                shared_sw,
                router_logits,
                selected_indices,
                expert_outputs,
                expert_caches,
            },
        ) => {
            let mp: &MoeLayerParams = layer.moe_params.as_ref().ok_or(ERR_MISSING_MOE_PARAMS)?;
            let d_sw = bwd_proj(DownProj, shared_sw, dy, grads)?;
            let (dg, du) = match bk {
                BackwardBackend::Cpu => swiglu_backward_cpu(shared_gate, shared_up, &d_sw),
                BackwardBackend::Gpu(dev) => {
                    swiglu_backward_gpu(dev, shared_gate, shared_up, &d_sw)
                }
            }
            .map_err(|e| e.to_string())?;
            let mut dx2 = bwd_proj(GateProj, xn2, &dg, grads)?;
            add_assign(&mut dx2, &bwd_proj(UpProj, xn2, &du, grads)?);

            let r_spec = RouterTopkBackwardSpec {
                seq_len,
                num_experts,
                top_k,
                hidden_dim: h,
                routed_scaling,
                mode: router_mode,
            };
            let d_router_logits = match bk {
                BackwardBackend::Cpu => router_topk_backward_cpu(
                    router_logits,
                    selected_indices,
                    expert_outputs,
                    dy,
                    r_spec,
                ),
                BackwardBackend::Gpu(dev) => router_topk_backward_gpu(
                    dev,
                    router_logits,
                    selected_indices,
                    expert_outputs,
                    dy,
                    r_spec,
                ),
            }
            .map_err(|e| e.to_string())?;
            let dx_router = bwd_linear(
                bk,
                None,
                (xn2, &d_router_logits, seq_len),
                (&mp.router_proj, None),
                mp.router_lora_slot,
                (ads, grads),
            )?;
            add_assign(&mut dx2, &dx_router);

            for (tok_idx, ((dy_tok, logits_row), sel_tok)) in dy
                .chunks_exact(h)
                .zip(router_logits.chunks_exact(num_experts))
                .zip(selected_indices.chunks_exact(top_k))
                .enumerate()
            {
                let combine_w = compute_router_combine_weights(
                    logits_row,
                    sel_tok,
                    routed_scaling,
                    router_mode,
                );
                let Some(dx_tok) = dx2.get_mut(tok_idx * h..(tok_idx + 1) * h) else {
                    continue;
                };
                for (slot_m, (&exp_idx, &w_m)) in sel_tok.iter().zip(&combine_w).enumerate() {
                    let (Some(exp), Some(ec)) = (
                        mp.experts.get(exp_idx as usize),
                        expert_caches.get(tok_idx * top_k + slot_m),
                    ) else {
                        return Err(ERR_MISSING_MOE_PARAMS.to_owned());
                    };
                    let dy_scaled: Vec<f32> = dy_tok.iter().map(|&v| v * w_m).collect();
                    let grad_exp_hidden = bwd_frozen_qmv_single(bk, &exp.down_proj, &dy_scaled)?;
                    let (grad_exp_gate, grad_exp_up) = match bk {
                        BackwardBackend::Cpu => {
                            swiglu_backward_cpu(&ec.eg, &ec.eu, &grad_exp_hidden)
                        }
                        BackwardBackend::Gpu(dev) => {
                            swiglu_backward_gpu(dev, &ec.eg, &ec.eu, &grad_exp_hidden)
                        }
                    }
                    .map_err(|e| e.to_string())?;
                    add_assign(
                        dx_tok,
                        &bwd_frozen_qmv_single(bk, &exp.gate_proj, &grad_exp_gate)?,
                    );
                    add_assign(
                        dx_tok,
                        &bwd_frozen_qmv_single(bk, &exp.up_proj, &grad_exp_up)?,
                    );
                }
            }
            Ok(dx2)
        }
        _ => Err("mismatched FfnFwdCache variant".to_owned()),
    }
}

pub(in crate::backward) fn record_layer_variant_tape_ops(
    tape: &mut Tape,
    cfg: &MultiTargetLoraConfig,
    layer: &MultiTargetLayerWeights,
    adapters: &[TrainableLoraAdapter],
) {
    use LoraProjectionTarget::{DownProj, GateProj, KProj, OProj, QProj, UpProj, VProj};
    let (layer_idx, eps) = (layer.layer_idx, cfg.rms_norm_eps);
    let lin = |t| {
        let s = layer.adapter_idx(t);
        let lora = s.and_then(|i| adapters.get(i)).map(|a| a.lora_ref);
        Op::Linear4Bit { lora }
    };
    let arch: LoraLayerArch = layer.layer_arch;
    tape.record_op(Op::RmsNorm { layer_idx, eps }, Vec::new());
    for op in [lin(QProj), lin(KProj), lin(VProj)] {
        tape.record_op(op, Vec::new());
    }
    let rotary_op = |rdim: usize| match arch.rotary {
        LoraRotaryMode::Standard1D => Op::Rope {
            rotary_dim: rdim,
            theta: cfg.rope_theta,
        },
        LoraRotaryMode::Multimodal3D { .. } => Op::MRope {
            rotary_dim: rdim,
            theta: cfg.rope_theta,
        },
    };
    match arch.attention {
        LoraAttentionVariant::Gqa { query_mode } => {
            tape.record_op(rotary_op(cfg.rotary_dim()), Vec::new());
            tape.record_op(
                Op::AttentionGqa {
                    layer_idx,
                    num_q_heads: cfg.num_q_heads,
                    num_kv_heads: cfg.num_kv_heads,
                    head_dim: cfg.head_dim(),
                },
                Vec::new(),
            );
            if query_mode == GqaQueryMode::SigmoidQGate {
                tape.record_op(
                    Op::GqaQGate {
                        q_dim: cfg.hidden_size,
                    },
                    Vec::new(),
                );
            }
        }
        LoraAttentionVariant::Mla {
            kv_lora_rank,
            rope_dim,
            uncompressed_head_dim,
        } => {
            tape.record_op(rotary_op(rope_dim), Vec::new());
            tape.record_op(
                Op::AttentionMla {
                    layer_idx,
                    num_heads: cfg.num_q_heads,
                    kv_lora_rank,
                    v_head_dim: uncompressed_head_dim,
                },
                Vec::new(),
            );
        }
        LoraAttentionVariant::Kda { .. } => {
            tape.record_op(
                Op::ShortConv1d {
                    layer_idx,
                    kernel_size: SHORT_CONV_KERNEL_SIZE,
                },
                Vec::new(),
            );
            tape.record_op(Op::L2Norm { eps }, Vec::new());
            tape.record_op(
                Op::FusedKdaGate {
                    num_heads: cfg.num_q_heads,
                },
                Vec::new(),
            );
            tape.record_op(
                Op::KdaRecurrentChunk {
                    layer_idx,
                    num_heads: cfg.num_q_heads,
                    head_dim: cfg.head_dim(),
                },
                Vec::new(),
            );
            tape.record_op(Op::RmsNormGated { layer_idx, eps }, Vec::new());
        }
    }
    tape.record_op(lin(OProj), Vec::new());
    tape.record_op(Op::ResidualAdd { layer_idx }, Vec::new());
    tape.record_op(Op::RmsNorm { layer_idx, eps }, Vec::new());
    tape.record_op(lin(GateProj), Vec::new());
    tape.record_op(lin(UpProj), Vec::new());
    match arch.ffn {
        LoraFfnVariant::SwiGlu => {
            tape.record_op(
                Op::SwiGlu {
                    intermediate_size: cfg.intermediate_size,
                },
                Vec::new(),
            );
        }
        LoraFfnVariant::GeluMlp => {
            tape.record_op(Op::Gelu, Vec::new());
        }
        LoraFfnVariant::SiluMlp => {
            tape.record_op(Op::Silu, Vec::new());
        }
        LoraFfnVariant::SparseMoe {
            num_experts, top_k, ..
        } => {
            tape.record_op(
                Op::SwiGlu {
                    intermediate_size: cfg.intermediate_size,
                },
                Vec::new(),
            );
            tape.record_op(
                Op::RouterTopK {
                    layer_idx,
                    num_experts,
                    top_k,
                },
                Vec::new(),
            );
            tape.record_op(Op::MoeGatherCombine { layer_idx, top_k }, Vec::new());
        }
    }
    tape.record_op(lin(DownProj), Vec::new());
    tape.record_op(Op::ResidualAdd { layer_idx }, Vec::new());
}
