//! Native `Kquant` and lossless `Affine8` dispatch helpers for windowed MoE prefill (`L190.C`).

use flm_model::model::graph_weights::{
    DeviceQuantWeights, MoeWeights, affine8_row_workgroups_x,
    get_or_compile_gather_qmv_affine8_kernel, get_or_compile_qmv_affine8_kernel,
    get_or_compile_qmv_kquant_kernel, get_or_compile_swiglu_down_affine8_kernel,
};
use gpu_compute::{Binding, CommandStream, ComputeKernel, Dispatch};

use super::{
    super::{GpuChunkExecEnv, map_compute_error},
    RoutedWindowDispatch,
};

const BYTES_PER_U32_U32: u32 = 4;
const MAX_GRID_DIM_X: u32 = 65_535;
const ERR_AFFINE8_ROUTED_SB: &str = "Affine8 routed experts require SeparateF32 scale/bias buffers";
const ERR_AFFINE8_DOWN_SB: &str =
    "Affine8 routed down_proj requires SeparateF32 scale/bias buffers";
const ERR_AFFINE8_SHARED_PROJ_SB: &str =
    "Affine8 shared gate/up requires SeparateF32 scale/bias buffers";
const ERR_AFFINE8_SHARED_DOWN_SB: &str =
    "Affine8 shared down_proj requires SeparateF32 scale/bias buffers";

pub(super) fn try_dispatch_non_affine4_gate_up(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    moe_weights: &MoeWeights,
    gather: &dyn ComputeKernel,
    desc: &RoutedWindowDispatch<'_>,
    (gate_params, up_params): (
        &flm_ops::kernels::qgemm::GatherQmvParams,
        &flm_ops::kernels::qgemm::GatherQmvParams,
    ),
) -> flm_common::Result<bool> {
    if !moe_weights.experts_gate.is_non_affine4() && !moe_weights.experts_up.is_non_affine4() {
        return Ok(false);
    }
    let (inter, hidden, slots, ne) = (
        desc.inter_u32 as usize,
        env.hidden_u32 as usize,
        desc.slots_u32 as usize,
        desc.num_experts_u32 as usize,
    );
    let affine8_grid = Dispatch::new(affine8_row_workgroups_x(desc.inter_u32), desc.slots_u32, 1);
    for (w, out_b, p) in [
        (&moe_weights.experts_gate, desc.gate_buf, gate_params),
        (&moe_weights.experts_up, desc.up_buf, up_params),
    ] {
        if w.kquant_scheme().is_some() {
            flm_model::modules::moe::record_gather_qmv_kquant(
                cmd,
                flm_common::DType::F32,
                w,
                (desc.m_in_tok, desc.slots_tok, out_b),
                (inter, hidden, slots, ne),
            )?;
        } else if let Some(gs) = w.affine8_group_size() {
            let Some((scales, biases)) = w.scale_bias.separate_f32() else {
                return Err(flm_common::Error::Config(ERR_AFFINE8_ROUTED_SB.to_owned()));
            };
            let kern = get_or_compile_gather_qmv_affine8_kernel(cmd.device().as_ref(), gs)?;
            cmd.dispatch_with(
                kern.as_ref(),
                affine8_grid,
                &[
                    desc.m_in_tok,
                    desc.slots_tok,
                    w.w_q.as_ref(),
                    scales,
                    biases,
                    out_b,
                ],
                bytemuck::bytes_of(p),
            )
            .map_err(|e| map_compute_error(env.model, &e))?;
        } else {
            flm_model::modules::QuantProjBindings::from(w).dispatch_gather_qmv_raw(
                cmd,
                gather,
                (desc.m_in_tok, desc.slots_tok, out_b),
                p,
            )?;
        }
    }
    Ok(true)
}

pub(super) fn try_dispatch_non_affine4_down(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    moe_weights: &MoeWeights,
    desc: &RoutedWindowDispatch<'_>,
    down_params: &flm_ops::kernels::qgemm::SwigluDownProjParams,
) -> flm_common::Result<bool> {
    if moe_weights.experts_down.kquant_scheme().is_some() {
        flm_model::modules::moe::record_swiglu_down_kquant(
            cmd,
            flm_common::DType::F32,
            &moe_weights.experts_down,
            (desc.gate_buf, desc.up_buf, desc.slots_tok, desc.out_buf),
            (
                env.hidden_u32 as usize,
                desc.inter_u32 as usize,
                desc.slots_u32 as usize,
                desc.num_experts_u32 as usize,
            ),
        )?;
        return Ok(true);
    }
    if let Some(d_gs) = moe_weights.experts_down.affine8_group_size() {
        let Some((down_s, down_b)) = moe_weights.experts_down.scale_bias.separate_f32() else {
            return Err(flm_common::Error::Config(ERR_AFFINE8_DOWN_SB.to_owned()));
        };
        let d_kern = get_or_compile_swiglu_down_affine8_kernel(cmd.device().as_ref(), d_gs)?;
        let grid = Dispatch::new(affine8_row_workgroups_x(env.hidden_u32), desc.slots_u32, 1);
        cmd.dispatch_with(
            d_kern.as_ref(),
            grid,
            &[
                desc.gate_buf,
                desc.up_buf,
                desc.slots_tok,
                moe_weights.experts_down.w_q.as_ref(),
                down_s,
                down_b,
                desc.out_buf,
            ],
            bytemuck::bytes_of(down_params),
        )
        .map_err(|e| map_compute_error(env.model, &e))?;
        return Ok(true);
    }
    Ok(false)
}

pub(super) fn try_dispatch_non_affine4_shared_proj(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    proj: &DeviceQuantWeights,
    (m_in_tok, out_buf): (&dyn Binding, &dyn Binding),
    inter_u32: u32,
    qmv_params: super::super::RawQmvParams,
) -> flm_common::Result<bool> {
    if let Some(scheme) = proj.kquant_scheme() {
        let kq_qmv = get_or_compile_qmv_kquant_kernel(
            cmd.device().as_ref(),
            flm_common::DType::F32,
            scheme,
        )?;
        flm_ops::kernels::qmv_kquant::record_qmv_kquant_bindings(
            cmd,
            kq_qmv.as_ref(),
            (m_in_tok, proj.w_q.as_ref(), out_buf, None),
            scheme,
            (inter_u32 as usize, env.hidden_u32 as usize),
        )?;
        return Ok(true);
    }
    if let Some(gs) = proj.affine8_group_size() {
        let Some((scales, biases)) = proj.scale_bias.separate_f32() else {
            return Err(flm_common::Error::Config(
                ERR_AFFINE8_SHARED_PROJ_SB.to_owned(),
            ));
        };
        let k_arc =
            get_or_compile_qmv_affine8_kernel(cmd.device().as_ref(), flm_common::DType::F32, gs)?;
        let wgs_x = flm_ops::kernels::affine8::qmv_affine8_workgroups_x(
            k_arc.workgroup_size()[0],
            inter_u32,
            env.hidden_u32.div_euclid(BYTES_PER_U32_U32),
        );
        let grid = if wgs_x <= MAX_GRID_DIM_X {
            Dispatch::new(wgs_x, 1, 1)
        } else {
            Dispatch::xy(MAX_GRID_DIM_X, wgs_x.div_ceil(MAX_GRID_DIM_X))
        };
        cmd.dispatch_with(
            k_arc.as_ref(),
            grid,
            &[m_in_tok, proj.w_q.as_ref(), scales, biases, out_buf],
            bytemuck::bytes_of(&qmv_params),
        )
        .map_err(|e| map_compute_error(env.model, &e))?;
        return Ok(true);
    }
    Ok(false)
}

pub(super) fn try_dispatch_non_affine4_shared_down(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    moe_weights: &MoeWeights,
    (gate_buf, up_buf, mlp_out_tok): (&dyn Binding, &dyn Binding, &dyn Binding),
    inter_u32: u32,
    down_params: &flm_ops::kernels::qgemm::SwigluDownProjParams,
) -> flm_common::Result<bool> {
    if moe_weights.shared_down.kquant_scheme().is_some() {
        flm_model::modules::moe::record_swiglu_down_kquant(
            cmd,
            flm_common::DType::F32,
            &moe_weights.shared_down,
            (gate_buf, up_buf, env.gpu.weights.zero_index(), mlp_out_tok),
            (env.hidden_u32 as usize, inter_u32 as usize, 1, 1),
        )?;
        return Ok(true);
    }
    if let Some(gs) = moe_weights.shared_down.affine8_group_size() {
        let Some((scales, biases)) = moe_weights.shared_down.scale_bias.separate_f32() else {
            return Err(flm_common::Error::Config(
                ERR_AFFINE8_SHARED_DOWN_SB.to_owned(),
            ));
        };
        let down_arc = get_or_compile_swiglu_down_affine8_kernel(cmd.device().as_ref(), gs)?;
        cmd.dispatch_with(
            down_arc.as_ref(),
            Dispatch::new(affine8_row_workgroups_x(env.hidden_u32), 1, 1),
            &[
                gate_buf,
                up_buf,
                env.gpu.weights.zero_index(),
                moe_weights.shared_down.w_q.as_ref(),
                scales,
                biases,
                mlp_out_tok,
            ],
            bytemuck::bytes_of(down_params),
        )
        .map_err(|e| map_compute_error(env.model, &e))?;
        return Ok(true);
    }
    Ok(false)
}
