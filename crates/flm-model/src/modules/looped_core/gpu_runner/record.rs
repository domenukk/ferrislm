//! Output-head, GPU timestamp aggregation, and single-submit / router-split step drivers for
//! [`super::InklingGpuRunner`] (`Track L200`).

use std::{sync::Arc, time::Instant};

use flm_common::{Error, Result, sampling::f64_to_f32_lossy};
use flm_ops::kernels::inkling::{
    record_inkling_argmax_f32, record_inkling_logit_softcap, record_inkling_rmsnorm_rows,
    record_inkling_situ_act,
};
use flm_safetensors::GgufTensorType;
use gpu_compute::{CommandStream, buffer::BindingSlice};

use super::{
    InklingGpuRunner, InklingStageProfile,
    kv_state::{GpuStepScratch, InklingGpuState},
    record_layer::{
        MIX_CTRL_RMS_EPS, SINGLE_QUERY, VisitInfo, record_layer_up_to_router, record_mix_with_cur,
        record_pass_boundary,
    },
    record_moe::{
        TS_LM_HEAD_END, TS_LM_HEAD_START, TS_MOE_KQ_END, TS_MOE_KQ_START, TS_MOE_NVFP4_END,
        TS_MOE_NVFP4_START, TS_STEM_ATTN_OUT, TS_STEM_ATTN_PROJ, TS_STEM_LM_HEAD, TS_STEM_MOE_KQ,
        TS_STEM_MOE_NVFP4, TS_STEM_NOPE_ATTN, TS_SUFFIX_END, TS_SUFFIX_START, copy_vec, inv_sqrt,
        maybe_ts, record_linear, record_moe_tail, record_resident_moe, record_streamed_pool_proj,
    },
    weights::GpuExpertStorage,
};
use crate::modules::looped_core::{
    gguf_runner::compute_global_tau,
    kv_f32::{ONE_USIZE, ZERO_F32, ZERO_USIZE, shape_err},
};

const INVALID_ARGMAX_TOKEN: u32 = u32::MAX;
const MS_PER_SEC: f64 = 1_000.0;

/// Requested output of a forward token step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StepOutputMode {
    /// Skip `output.weight` completely (leading prefill token).
    None,
    /// Project full softcapped `[unpadded_vocab_size]` logits and read back to host.
    FullLogits,
    /// Project logits, softcap, run GPU argmax, and read back a single `u32` token ID (`4 B`).
    ArgmaxOnly,
}

fn record_head_and_output(
    runner: &InklingGpuRunner,
    stream: &mut CommandStream,
    scratch: &GpuStepScratch,
    blocks_len: usize,
    mode: StepOutputMode,
    prof: bool,
) -> Result<()> {
    if mode == StepOutputMode::None {
        return Ok(());
    }
    let cfg = runner.config();
    let ks = &runner.kernels;
    let qk = &runner.quant_kernels;
    let h = cfg.hidden_size;
    let eps = f64_to_f32_lossy(cfg.rms_norm_eps, MIX_CTRL_RMS_EPS);
    maybe_ts(stream, prof, TS_LM_HEAD_START);
    record_mix_with_cur(
        stream,
        ks,
        scratch,
        blocks_len,
        (&scratch.cur, &runner.output_res_query, &scratch.mix_out),
        (SINGLE_QUERY, h),
        inv_sqrt(h)?,
    )?;
    record_inkling_rmsnorm_rows(
        stream,
        ks.rmsnorm_rows.as_ref(),
        (&scratch.mix_out, &runner.output_norm, &scratch.final_normed),
        (ONE_USIZE, h),
        true,
        (0, 0),
        eps,
    )?;
    for chunk in &runner.output_chunks {
        if chunk.offset_aligned {
            let out_view =
                BindingSlice::elements(&scratch.logits, chunk.row_start, chunk.row_count)
                    .map_err(|e| Error::Compute(e.to_string()))?;
            record_linear(
                stream,
                ks,
                qk,
                &chunk.weight,
                &scratch.final_normed,
                &out_view,
            )?;
        } else {
            record_linear(
                stream,
                ks,
                qk,
                &chunk.weight,
                &scratch.final_normed,
                &scratch.logit_chunk_tmp,
            )?;
            copy_vec(
                stream,
                &scratch.logit_chunk_tmp,
                0,
                &scratch.logits,
                chunk.row_start,
                chunk.row_count,
            )?;
        }
    }
    let vocab = runner.unpadded_vocab_size;
    if let Some(cap) = cfg.final_logit_softcapping {
        record_inkling_logit_softcap(
            stream,
            ks.logit_softcap.as_ref(),
            &scratch.logits,
            vocab,
            cap,
        )?;
    }
    if mode == StepOutputMode::ArgmaxOnly {
        record_inkling_argmax_f32(
            stream,
            &ks.argmax,
            (
                &scratch.logits,
                &scratch.argmax_s1_vals,
                &scratch.argmax_s1_idxs,
                &scratch.argmax_token,
            ),
            vocab,
        )?;
    }
    maybe_ts(stream, prof, TS_LM_HEAD_END);
    Ok(())
}

fn elapsed_ms(start: Option<Instant>) -> f64 {
    start.map_or(0.0, |t| t.elapsed().as_secs_f64() * MS_PER_SEC)
}

fn accumulate_stream_timestamps(stream: &CommandStream, prof: &mut InklingStageProfile) {
    let entries = match stream.timestamp_results_ms() {
        Ok(v) => v,
        Err(err) => {
            tracing::trace!(error = %err, "GPU timestamp readback unavailable");
            return;
        }
    };
    let mut open: Vec<(&str, f64)> = Vec::new();
    for (label, ms) in &entries {
        if let Some(stem) = label.strip_suffix(TS_SUFFIX_START) {
            open.push((stem, *ms));
        } else if let Some(stem) = label.strip_suffix(TS_SUFFIX_END)
            && let Some(pos) = open.iter().rposition(|(s, _start)| *s == stem)
        {
            let (_s, start_ms) = open.remove(pos);
            let dt = (*ms - start_ms).max(0.0);
            match stem {
                TS_STEM_ATTN_PROJ => prof.attn_proj_ms += dt,
                TS_STEM_NOPE_ATTN => prof.nope_attn_ms += dt,
                TS_STEM_ATTN_OUT => prof.attn_out_ms += dt,
                TS_STEM_MOE_NVFP4 => prof.moe_nvfp4_ms += dt,
                TS_STEM_MOE_KQ => prof.moe_kquant_ms += dt,
                TS_STEM_LM_HEAD => prof.lm_head_ms += dt,
                _ => {}
            }
        }
    }
    if let (Some((_first_lbl, first)), Some((_last_lbl, last))) = (entries.first(), entries.last())
    {
        prof.total_gpu_ms += (*last - *first).max(0.0);
    }
}

fn flush_and_profile_split(
    stream: &mut CommandStream,
    prof_enabled: bool,
    prof_ts: bool,
    t_rec: Option<Instant>,
    profile: &mut InklingStageProfile,
) -> Result<()> {
    profile.host_record_ms += elapsed_ms(t_rec);
    let t_wait = prof_enabled.then(Instant::now);
    stream
        .submit_async()
        .map_err(|e| Error::Compute(e.to_string()))?;
    stream.wait().map_err(|e| Error::Compute(e.to_string()))?;
    profile.host_wait_ms += elapsed_ms(t_wait);
    if prof_ts {
        accumulate_stream_timestamps(stream, profile);
    }
    Ok(())
}

fn rollback_failed_step(runner: &InklingGpuRunner, state: &mut InklingGpuState) {
    state.restore_conv_cursors();
    state.stream = CommandStream::new(Arc::clone(&runner.device));
}

pub(super) fn read_argmax_token(state: &InklingGpuState, vocab: usize) -> Result<u32> {
    let out = state.scratch.argmax_token.read_u32()?;
    let tok = *out
        .first()
        .ok_or_else(|| Error::Compute("GPU argmax readback empty".to_owned()))?;
    if tok == INVALID_ARGMAX_TOKEN || (tok as usize) >= vocab {
        return Err(Error::NanPoisoning(format!(
            "GPU argmax returned invalid token {tok} (vocab={vocab})"
        )));
    }
    Ok(tok)
}

#[derive(Debug, Clone, Copy)]
struct ScheduledVisit {
    visit: VisitInfo,
    loop_idx: Option<usize>,
    save_prelude: bool,
    pass_boundary: bool,
}

fn build_visit_schedule(
    runner: &InklingGpuRunner,
    pos: usize,
    tau: f32,
) -> Result<Vec<ScheduledVisit>> {
    let cfg = runner.config();
    let sched = cfg.schedule;
    let mut visits = Vec::with_capacity(cfg.logical_layer_count());
    for ip in ZERO_USIZE..sched.core_start {
        let slot = sched
            .logical_index_for_prelude(ip)
            .ok_or_else(|| shape_err("prelude slot OOB".to_owned()))?;
        visits.push(ScheduledVisit {
            visit: VisitInfo {
                slot,
                phys: ip,
                pos,
                tau,
            },
            loop_idx: None,
            save_prelude: ip + ONE_USIZE == sched.core_start,
            pass_boundary: false,
        });
    }
    for pass in ZERO_USIZE..sched.num_passes {
        for ip in sched.core_range() {
            let slot = sched
                .logical_index_for_core(ip, pass)
                .ok_or_else(|| shape_err("core slot OOB".to_owned()))?;
            let loop_idx = (pass > ZERO_USIZE).then_some(ip - sched.core_start);
            let pass_boundary = pass > ZERO_USIZE && ip == sched.core_start;
            visits.push(ScheduledVisit {
                visit: VisitInfo {
                    slot,
                    phys: ip,
                    pos,
                    tau,
                },
                loop_idx,
                save_prelude: false,
                pass_boundary,
            });
        }
    }
    for ip in sched.core_end..sched.num_physical_layers {
        let slot = sched
            .logical_index_for_coda(ip)
            .ok_or_else(|| shape_err("coda slot OOB".to_owned()))?;
        visits.push(ScheduledVisit {
            visit: VisitInfo {
                slot,
                phys: ip,
                pos,
                tau,
            },
            loop_idx: None,
            save_prelude: false,
            pass_boundary: false,
        });
    }
    Ok(visits)
}

/// Executes one full 48-logical-layer step in a single `CommandStream` (`AllResident`).
pub(super) fn execute_step_single_submit(
    runner: &InklingGpuRunner,
    normed_emb: &[f32],
    state: &mut InklingGpuState,
    mode: StepOutputMode,
) -> Result<()> {
    state.snapshot_conv_cursors();
    if let Err(err) = execute_step_single_submit_inner(runner, normed_emb, state, mode) {
        rollback_failed_step(runner, state);
        return Err(err);
    }
    Ok(())
}

fn execute_step_single_submit_inner(
    runner: &InklingGpuRunner,
    normed_emb: &[f32],
    state: &mut InklingGpuState,
    mode: StepOutputMode,
) -> Result<()> {
    let cfg = runner.config();
    let h = cfg.hidden_size;
    let pos = state.position;
    state
        .kv
        .ensure_global_capacity(&runner.device, pos + ONE_USIZE, pos)?;
    let tau = compute_global_tau(pos, cfg.log_scaling_n_floor, cfg.log_scaling_alpha)?;
    let prof = state.profiling_enabled && runner.device.caps().supports_timestamps;
    let visits = build_visit_schedule(runner, pos, tau)?;

    state.scratch.cur.write_f32(normed_emb)?;
    let t_rec = state.profiling_enabled.then(Instant::now);
    state.stream.set_histogram_enabled(false);
    state
        .stream
        .begin()
        .map_err(|e| Error::Compute(e.to_string()))?;

    let mut blocks_len = ZERO_USIZE;
    let mut prelude_blocks_len = ZERO_USIZE;
    let mut bank_len = ZERO_USIZE;
    for entry in visits {
        let ScheduledVisit {
            visit,
            loop_idx,
            save_prelude,
            pass_boundary,
        } = entry;
        if pass_boundary {
            bank_len = record_pass_boundary(
                &mut state.stream,
                &runner.kernels,
                &state.scratch,
                prelude_blocks_len,
                &mut blocks_len,
                h,
            )?;
        }
        let lw = match loop_idx {
            Some(i) => Some(
                runner
                    .loop_layers
                    .get(i)
                    .ok_or_else(|| shape_err("loop OOB".to_owned()))?,
            ),
            None => None,
        };
        let conv = state
            .conv_slots
            .get_mut(visit.slot)
            .ok_or_else(|| shape_err("conv slot OOB".to_owned()))?;
        record_layer_up_to_router(
            runner,
            (&mut state.stream, &state.scratch, &state.kv),
            conv,
            visit,
            &mut blocks_len,
            lw,
            (bank_len, prof),
        )?;
        let layer = runner
            .layers
            .get(visit.phys)
            .ok_or_else(|| shape_err("layer OOB".to_owned()))?;
        let moe_end_label =
            record_resident_moe(runner, &mut state.stream, &state.scratch, layer, None, prof)?;
        record_moe_tail(
            runner,
            &mut state.stream,
            &state.scratch,
            layer,
            conv,
            prof.then_some(moe_end_label),
        )?;
        if save_prelude {
            copy_vec(
                &mut state.stream,
                &state.scratch.cur,
                0,
                &state.scratch.prelude,
                0,
                h,
            )?;
            prelude_blocks_len = blocks_len;
            if prelude_blocks_len > ZERO_USIZE {
                copy_vec(
                    &mut state.stream,
                    &state.scratch.blocks_norm,
                    0,
                    &state.scratch.prelude_blocks_norm,
                    0,
                    prelude_blocks_len * h,
                )?;
            }
        }
    }
    record_head_and_output(
        runner,
        &mut state.stream,
        &state.scratch,
        blocks_len,
        mode,
        prof,
    )?;
    let rec_ms = elapsed_ms(t_rec);
    let t_wait = state.profiling_enabled.then(Instant::now);
    state
        .stream
        .submit_async()
        .map_err(|e| Error::Compute(e.to_string()))?;
    state
        .stream
        .wait()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let wait_ms = elapsed_ms(t_wait);

    if state.profiling_enabled {
        let mut profile = InklingStageProfile {
            host_record_ms: rec_ms,
            host_wait_ms: wait_ms,
            ..InklingStageProfile::default()
        };
        if prof {
            accumulate_stream_timestamps(&state.stream, &mut profile);
        }
        state.last_profile = Some(profile);
    }
    state.position = pos + ONE_USIZE;
    Ok(())
}

fn record_streamed_layer_moe(
    runner: &InklingGpuRunner,
    state: &mut InklingGpuState,
    phys: usize,
    (gu_meta, dn_meta, prof): (
        &super::weights::StreamedExpertMeta,
        &super::weights::StreamedExpertMeta,
        bool,
    ),
    routed: &[u32],
    (top_k, inter, gcap, ucap): (usize, usize, f32, f32),
) -> Result<&'static str> {
    let is_nvfp4_gu = gu_meta.dtype == GgufTensorType::Nvfp4;
    let is_nvfp4_dn = dn_meta.dtype == GgufTensorType::Nvfp4;
    let cache = state
        .expert_cache
        .as_mut()
        .ok_or_else(|| Error::Compute("StreamedExperts missing expert_cache".to_owned()))?;
    let (gu_slots, gu_pool) =
        cache.ensure_and_resolve(&runner.reader, phys, false, gu_meta, routed)?;
    state
        .scratch
        .slot_indices_gu
        .device_buffer()
        .write_bytes(0, bytemuck::cast_slice(&gu_slots))
        .map_err(|e| Error::Compute(format!("write slot_indices_gu: {e}")))?;
    maybe_ts(
        &mut state.stream,
        prof,
        if is_nvfp4_gu {
            TS_MOE_NVFP4_START
        } else {
            TS_MOE_KQ_START
        },
    );
    record_streamed_pool_proj(
        &mut state.stream,
        (&runner.kernels, &runner.quant_kernels),
        (gu_pool, gu_meta.dtype),
        (
            &state.scratch.ffn_normed,
            &state.scratch.slot_indices_gu,
            &state.scratch.gate_up_out,
        ),
        &gu_slots,
        (gu_meta.out_features, gu_meta.in_features, top_k),
        (None, false),
    )?;
    let (dn_slots, dn_pool) =
        cache.ensure_and_resolve(&runner.reader, phys, true, dn_meta, routed)?;
    state
        .scratch
        .slot_indices_dn
        .device_buffer()
        .write_bytes(0, bytemuck::cast_slice(&dn_slots))
        .map_err(|e| Error::Compute(format!("write slot_indices_dn: {e}")))?;
    if is_nvfp4_dn != is_nvfp4_gu {
        maybe_ts(
            &mut state.stream,
            prof,
            if is_nvfp4_gu {
                TS_MOE_NVFP4_END
            } else {
                TS_MOE_KQ_END
            },
        );
        maybe_ts(
            &mut state.stream,
            prof,
            if is_nvfp4_dn {
                TS_MOE_NVFP4_START
            } else {
                TS_MOE_KQ_START
            },
        );
    }
    record_inkling_situ_act(
        &mut state.stream,
        runner.kernels.situ_act.as_ref(),
        (&state.scratch.gate_up_out, &state.scratch.situ_act),
        (top_k, inter),
        (gcap, ucap),
    )?;
    record_streamed_pool_proj(
        &mut state.stream,
        (&runner.kernels, &runner.quant_kernels),
        (dn_pool, dn_meta.dtype),
        (
            &state.scratch.situ_act,
            &state.scratch.slot_indices_dn,
            &state.scratch.expert_outs,
        ),
        &dn_slots,
        (dn_meta.out_features, dn_meta.in_features, top_k),
        (None, true),
    )?;
    Ok(if is_nvfp4_dn {
        TS_MOE_NVFP4_END
    } else {
        TS_MOE_KQ_END
    })
}

/// Executes one step with per-layer `32 B` router readback (`StreamedExperts` or `ResidentF32`).
pub(super) fn execute_step_router_split(
    runner: &InklingGpuRunner,
    normed_emb: &[f32],
    state: &mut InklingGpuState,
    mode: StepOutputMode,
) -> Result<()> {
    state.snapshot_conv_cursors();
    if let Err(err) = execute_step_router_split_inner(runner, normed_emb, state, mode) {
        rollback_failed_step(runner, state);
        return Err(err);
    }
    Ok(())
}

fn execute_step_router_split_inner(
    runner: &InklingGpuRunner,
    normed_emb: &[f32],
    state: &mut InklingGpuState,
    mode: StepOutputMode,
) -> Result<()> {
    let cfg = runner.config();
    let h = cfg.hidden_size;
    let top_k = cfg.num_experts_per_tok;
    let inter = cfg.intermediate_size;
    let gcap = match cfg.mlp_gate_softcap {
        Some(v) => v,
        None => ZERO_F32,
    };
    let ucap = match cfg.mlp_up_softcap {
        Some(v) => v,
        None => ZERO_F32,
    };
    let pos = state.position;
    state
        .kv
        .ensure_global_capacity(&runner.device, pos + ONE_USIZE, pos)?;
    let tau = compute_global_tau(pos, cfg.log_scaling_n_floor, cfg.log_scaling_alpha)?;
    let prof_enabled = state.profiling_enabled;
    let prof = prof_enabled && runner.device.caps().supports_timestamps;
    let mut profile = InklingStageProfile::default();
    let visits = build_visit_schedule(runner, pos, tau)?;

    state.scratch.cur.write_f32(normed_emb)?;
    state.stream.set_histogram_enabled(false);
    let mut blocks_len = ZERO_USIZE;
    let mut prelude_blocks_len = ZERO_USIZE;
    let mut bank_len = ZERO_USIZE;

    let mut t_rec = prof_enabled.then(Instant::now);
    state
        .stream
        .begin()
        .map_err(|e| Error::Compute(e.to_string()))?;
    for entry in visits {
        let ScheduledVisit {
            visit,
            loop_idx,
            save_prelude,
            pass_boundary,
        } = entry;
        if pass_boundary {
            bank_len = record_pass_boundary(
                &mut state.stream,
                &runner.kernels,
                &state.scratch,
                prelude_blocks_len,
                &mut blocks_len,
                h,
            )?;
        }
        let lw = match loop_idx {
            Some(i) => Some(
                runner
                    .loop_layers
                    .get(i)
                    .ok_or_else(|| shape_err("loop OOB".to_owned()))?,
            ),
            None => None,
        };
        {
            let conv = state
                .conv_slots
                .get_mut(visit.slot)
                .ok_or_else(|| shape_err("conv slot OOB".to_owned()))?;
            record_layer_up_to_router(
                runner,
                (&mut state.stream, &state.scratch, &state.kv),
                conv,
                visit,
                &mut blocks_len,
                lw,
                (bank_len, prof),
            )?;
        }
        flush_and_profile_split(&mut state.stream, prof_enabled, prof, t_rec, &mut profile)?;

        t_rec = prof_enabled.then(Instant::now);
        let layer = runner
            .layers
            .get(visit.phys)
            .ok_or_else(|| shape_err("layer OOB".to_owned()))?;
        let routed = state.scratch.router_indices.read_u32()?;

        state
            .stream
            .begin()
            .map_err(|e| Error::Compute(e.to_string()))?;
        let moe_end_label = match (&layer.gate_up_exps, &layer.down_exps) {
            (GpuExpertStorage::Streamed(gu_meta), GpuExpertStorage::Streamed(dn_meta)) => {
                record_streamed_layer_moe(
                    runner,
                    state,
                    visit.phys,
                    (gu_meta, dn_meta, prof),
                    &routed,
                    (top_k, inter, gcap, ucap),
                )?
            }
            _ => record_resident_moe(
                runner,
                &mut state.stream,
                &state.scratch,
                layer,
                Some(&routed),
                prof,
            )?,
        };
        {
            let conv = state
                .conv_slots
                .get_mut(visit.slot)
                .ok_or_else(|| shape_err("conv slot OOB".to_owned()))?;
            record_moe_tail(
                runner,
                &mut state.stream,
                &state.scratch,
                layer,
                conv,
                prof.then_some(moe_end_label),
            )?;
        }
        if save_prelude {
            copy_vec(
                &mut state.stream,
                &state.scratch.cur,
                0,
                &state.scratch.prelude,
                0,
                h,
            )?;
            prelude_blocks_len = blocks_len;
            if prelude_blocks_len > ZERO_USIZE {
                copy_vec(
                    &mut state.stream,
                    &state.scratch.blocks_norm,
                    0,
                    &state.scratch.prelude_blocks_norm,
                    0,
                    prelude_blocks_len * h,
                )?;
            }
        }
    }
    record_head_and_output(
        runner,
        &mut state.stream,
        &state.scratch,
        blocks_len,
        mode,
        prof,
    )?;
    flush_and_profile_split(&mut state.stream, prof_enabled, prof, t_rec, &mut profile)?;
    if prof_enabled {
        state.last_profile = Some(profile);
    }
    state.position = pos + ONE_USIZE;
    Ok(())
}
