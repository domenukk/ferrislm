//! Decode and batched prefill execution loops for [`StrataLoopAdapter`] (`Track L207.C`).
//!
//! Executes `prelude -> T x (HCWorkspaceEntry + core + HCCrossPassMixer) -> LoopCD-Hidden -> coda`
//! with per-pass isolated `(GdnLayerState, QsaLayerState)` slots and zero-overhead optional `LoRA`
//! hooks.

use flm_common::{Error, Result};

use super::{
    CorePassSwapGuard, LoopCdRef, LoopLoraHook, StrataLoopAdapter, StrataLoopSessionState,
    ZERO_F32, apply_active_loras_at_hook, apply_hc_cross_pass_mixer, apply_hc_workspace_entry,
    apply_loop_cd_hidden,
    ops::{CrossPassMixerStep, WorkspaceEntryStep},
};
use crate::strata::{
    forward::{
        StrataModel, StrataSessionState, StrataStageProfile, session_residual, session_residual_mut,
    },
    gpu_accel::StrataGpuPolicy,
    num::{sub, sub_mut},
    ops_batch::{LayerSlice, TokenBatchSpan},
    ops_moe::MoeLayerInputs,
};

struct DecodeRangeSpec {
    range: std::ops::Range<usize>,
    pos: usize,
    pass_idx: Option<usize>,
}

fn run_single_layer_range_decode(
    model: &StrataModel,
    adapter: &StrataLoopAdapter,
    spec: DecodeRangeSpec,
    state: &mut StrataSessionState,
    scratch: &mut super::LoopAdapterScratch,
    mut profile: Option<&mut StrataStageProfile>,
) -> Result<()> {
    let hcd = adapter.manifest.hc_dim();
    for l in spec.range {
        let Some(layer) = model.layout.layers.get(l) else {
            continue;
        };
        let next_layer = model.layout.layers.get(l + 1);
        model
            .backend
            .with_layer_bytes(layer, next_layer, |layer_buf| {
                model.run_single_layer_on_token(
                    layer,
                    layer_buf,
                    spec.pos,
                    None,
                    state,
                    profile.as_deref_mut(),
                )
            })?;
        apply_active_loras_at_hook(
            &adapter.active_loras,
            LoopLoraHook::AfterLayer {
                layer_idx: l,
                pass_idx: spec.pass_idx,
            },
            sub_mut(session_residual_mut(state), 0, hcd),
            1,
            &adapter.manifest,
            scratch,
        )?;
    }
    Ok(())
}

/// Executes a single-token decode pass over `prelude -> T x (entry + core + mixers) -> LoopCD -> coda`
/// with per-pass isolated `(GdnLayerState, QsaLayerState)` slots.
pub(crate) fn run_looped_decode_layers(
    model: &StrataModel,
    adapter: &StrataLoopAdapter,
    pos: usize,
    state: &mut StrataSessionState,
    loop_state: &mut StrataLoopSessionState,
    mut profile: Option<&mut StrataStageProfile>,
) -> Result<()> {
    let m = &adapter.manifest;
    let hcd = m.hc_dim();
    let eps = model.geom.rms_eps;

    run_single_layer_range_decode(
        model,
        adapter,
        DecodeRangeSpec {
            range: 0..m.core_start,
            pos,
            pass_idx: None,
        },
        state,
        &mut loop_state.scratch,
        profile.as_deref_mut(),
    )?;
    loop_state
        .anchor
        .copy_from_slice(sub(session_residual(state), 0, hcd));

    for pass in 0..m.num_passes {
        if pass >= 1 {
            loop_state
                .core_exit
                .copy_from_slice(sub(session_residual(state), 0, hcd));
            apply_hc_workspace_entry(
                WorkspaceEntryStep {
                    anchor: &loop_state.anchor,
                    prev_exit: &loop_state.core_exit,
                    pass_idx: pass,
                    rms_eps: eps,
                },
                &adapter.workspace_entry,
                m,
                &mut loop_state.scratch,
                &mut loop_state.entry_out,
            )?;
            let res_mut = sub_mut(session_residual_mut(state), 0, hcd);
            res_mut.copy_from_slice(&loop_state.entry_out);
            apply_active_loras_at_hook(
                &adapter.active_loras,
                LoopLoraHook::WorkspaceEntry { pass_idx: pass },
                res_mut,
                1,
                m,
                &mut loop_state.scratch,
            )?;
        }

        if pass == 0 {
            run_single_layer_range_decode(
                model,
                adapter,
                DecodeRangeSpec {
                    range: m.core_start..m.core_end,
                    pos,
                    pass_idx: Some(pass),
                },
                state,
                &mut loop_state.scratch,
                profile.as_deref_mut(),
            )?;
        } else {
            let pass_slot = loop_state
                .extra_passes
                .get_mut(pass - 1)
                .ok_or_else(|| Error::InvalidShape(format!("missing loop pass slot {pass}")))?;
            let guard = CorePassSwapGuard::enter(state, pass_slot);
            for l in m.core_start..m.core_end {
                let Some(layer) = model.layout.layers.get(l) else {
                    continue;
                };
                let next_layer = model.layout.layers.get(l + 1);
                model
                    .backend
                    .with_layer_bytes(layer, next_layer, |layer_buf| {
                        model.run_single_layer_on_token(
                            layer,
                            layer_buf,
                            pos,
                            None,
                            guard.state,
                            profile.as_deref_mut(),
                        )
                    })?;
                if let Some(mixer) = adapter.mixer_for_layer(l) {
                    apply_hc_cross_pass_mixer(
                        sub_mut(session_residual_mut(guard.state), 0, hcd),
                        CrossPassMixerStep {
                            core_exit: &loop_state.core_exit,
                            pass_idx: pass,
                            rms_eps: eps,
                        },
                        mixer,
                        m,
                        &mut loop_state.scratch,
                    )?;
                }
                apply_active_loras_at_hook(
                    &adapter.active_loras,
                    LoopLoraHook::AfterLayer {
                        layer_idx: l,
                        pass_idx: Some(pass),
                    },
                    sub_mut(session_residual_mut(guard.state), 0, hcd),
                    1,
                    m,
                    &mut loop_state.scratch,
                )?;
            }
        }

        let record_cd_ref = (m.loop_cd_ref == LoopCdRef::First && pass == 0)
            || (m.loop_cd_ref == LoopCdRef::Prev && pass + 2 == m.num_passes);
        if record_cd_ref {
            loop_state
                .cd_ref
                .copy_from_slice(sub(session_residual(state), 0, hcd));
        }
    }

    if m.loop_cd_omega > ZERO_F32 && m.num_passes >= 2 {
        apply_loop_cd_hidden(
            sub_mut(session_residual_mut(state), 0, hcd),
            &loop_state.cd_ref,
            m,
        )?;
    }

    run_single_layer_range_decode(
        model,
        adapter,
        DecodeRangeSpec {
            range: m.core_end..model.geom.n_layers,
            pos,
            pass_idx: None,
        },
        state,
        &mut loop_state.scratch,
        profile,
    )?;
    apply_active_loras_at_hook(
        &adapter.active_loras,
        LoopLoraHook::PostCoda,
        sub_mut(session_residual_mut(state), 0, hcd),
        1,
        m,
        &mut loop_state.scratch,
    )
}

fn run_batch_layer_once(
    model: &StrataModel,
    layer_idx: usize,
    base_pos: usize,
    nt: usize,
    state: &mut StrataSessionState,
    mut profile: Option<&mut StrataStageProfile>,
) -> Result<()> {
    let Some(layer) = model.layout.layers.get(layer_idx) else {
        return Ok(());
    };
    let next_layer = model.layout.layers.get(layer_idx + 1);
    model
        .backend
        .with_layer_bytes(layer, next_layer, |layer_buf| {
            let force_all_gpu = model
                .gpu
                .as_ref()
                .is_some_and(|g| g.policy() == StrataGpuPolicy::ForceAll);
            if nt >= 2 && !force_all_gpu {
                let ell = model.experts.latent_dim;
                let n_exp = model.geom.n_expert;
                let Some(exp_spec) = model.experts.layers.get(layer_idx) else {
                    return Ok(());
                };
                let moe_inp = MoeLayerInputs {
                    moe_w: &layer.moe,
                    layer_buf,
                    exp_spec,
                    du_spec: &model.du_spec,
                    layer_labels: sub(&model.labels, layer_idx * n_exp, n_exp),
                    layer_inv_scale: model
                        .inv_colscales
                        .as_deref()
                        .map(|all| sub(all, layer_idx * ell, ell)),
                    geom: &model.geom,
                    backend: &model.backend,
                    gpu: model.gpu.as_ref(),
                };
                crate::strata::ops_batch::run_layer_batch(
                    LayerSlice {
                        layout: layer,
                        bytes: layer_buf,
                    },
                    TokenBatchSpan {
                        base_pos,
                        count: nt,
                    },
                    &model.rope,
                    &moe_inp,
                    state,
                    profile.as_deref_mut(),
                )
            } else {
                for ti in 0..nt {
                    model.run_single_layer_on_token(
                        layer,
                        layer_buf,
                        base_pos + ti,
                        Some(ti),
                        state,
                        profile.as_deref_mut(),
                    )?;
                }
                Ok(())
            }
        })
}

pub(crate) fn run_looped_prefill_with_ple(
    model: &StrataModel,
    adapter: &StrataLoopAdapter,
    span: TokenBatchSpan,
    all_row_ids: &[u32],
    state: &mut StrataSessionState,
    loop_state: &mut StrataLoopSessionState,
    profile: Option<&mut StrataStageProfile>,
) -> Result<u64> {
    let g_ns = if !all_row_ids.is_empty()
        && let Some(ref reader) = model.ple_reader
    {
        let t_pg = flm_common::Instant::now();
        let dst = sub_mut(&mut state.batch_ple_embs, 0, span.count * model.geom.n_embd);
        match model.ple_prefetcher() {
            Some(pf) => pf.gather_rows_into(reader, all_row_ids, dst)?,
            None => reader.gather_batch_into(all_row_ids, dst)?,
        }
        crate::strata::num::elapsed_ns(t_pg)
    } else {
        0u64
    };
    run_looped_prefill_chunk(model, adapter, span, state, loop_state, profile)?;
    Ok(g_ns)
}

/// Executes a batched prefill chunk (`nt` tokens) over `prelude -> T x (entry + core + mixers) ->
/// LoopCD -> coda` with bit-bounded parity against token-by-token [`run_looped_decode_layers`].
pub(crate) fn run_looped_prefill_chunk(
    model: &StrataModel,
    adapter: &StrataLoopAdapter,
    span: TokenBatchSpan,
    state: &mut StrataSessionState,
    loop_state: &mut StrataLoopSessionState,
    mut profile: Option<&mut StrataStageProfile>,
) -> Result<()> {
    let base_pos = span.base_pos;
    let nt = span.count;
    let m = &adapter.manifest;
    let hcd = m.hc_dim();
    let total_elems = nt * hcd;
    let eps = model.geom.rms_eps;
    loop_state.scratch.ensure_batch_capacity(nt, hcd);

    for l in 0..m.core_start {
        run_batch_layer_once(model, l, base_pos, nt, state, profile.as_deref_mut())?;
        apply_active_loras_at_hook(
            &adapter.active_loras,
            LoopLoraHook::AfterLayer {
                layer_idx: l,
                pass_idx: None,
            },
            sub_mut(&mut state.batch_residuals, 0, total_elems),
            nt,
            m,
            &mut loop_state.scratch,
        )?;
    }
    sub_mut(&mut loop_state.scratch.batch_anchor, 0, total_elems).copy_from_slice(sub(
        &state.batch_residuals,
        0,
        total_elems,
    ));

    for pass in 0..m.num_passes {
        if pass >= 1 {
            sub_mut(&mut loop_state.scratch.batch_core_exit, 0, total_elems).copy_from_slice(sub(
                &state.batch_residuals,
                0,
                total_elems,
            ));
            for ti in 0..nt {
                let off = ti * hcd;
                loop_state
                    .anchor
                    .copy_from_slice(sub(&loop_state.scratch.batch_anchor, off, hcd));
                loop_state.core_exit.copy_from_slice(sub(
                    &loop_state.scratch.batch_core_exit,
                    off,
                    hcd,
                ));
                apply_hc_workspace_entry(
                    WorkspaceEntryStep {
                        anchor: &loop_state.anchor,
                        prev_exit: &loop_state.core_exit,
                        pass_idx: pass,
                        rms_eps: eps,
                    },
                    &adapter.workspace_entry,
                    m,
                    &mut loop_state.scratch,
                    &mut loop_state.entry_out,
                )?;
                sub_mut(&mut state.batch_residuals, off, hcd)
                    .copy_from_slice(&loop_state.entry_out);
            }
            apply_active_loras_at_hook(
                &adapter.active_loras,
                LoopLoraHook::WorkspaceEntry { pass_idx: pass },
                sub_mut(&mut state.batch_residuals, 0, total_elems),
                nt,
                m,
                &mut loop_state.scratch,
            )?;
        }

        if pass == 0 {
            for l in m.core_start..m.core_end {
                run_batch_layer_once(model, l, base_pos, nt, state, profile.as_deref_mut())?;
                apply_active_loras_at_hook(
                    &adapter.active_loras,
                    LoopLoraHook::AfterLayer {
                        layer_idx: l,
                        pass_idx: Some(pass),
                    },
                    sub_mut(&mut state.batch_residuals, 0, total_elems),
                    nt,
                    m,
                    &mut loop_state.scratch,
                )?;
            }
        } else {
            let pass_slot = loop_state
                .extra_passes
                .get_mut(pass - 1)
                .ok_or_else(|| Error::InvalidShape(format!("missing loop pass slot {pass}")))?;
            let guard = CorePassSwapGuard::enter(state, pass_slot);
            for l in m.core_start..m.core_end {
                run_batch_layer_once(model, l, base_pos, nt, guard.state, profile.as_deref_mut())?;
                if let Some(mixer) = adapter.mixer_for_layer(l) {
                    for ti in 0..nt {
                        let off = ti * hcd;
                        loop_state.core_exit.copy_from_slice(sub(
                            &loop_state.scratch.batch_core_exit,
                            off,
                            hcd,
                        ));
                        apply_hc_cross_pass_mixer(
                            sub_mut(&mut guard.state.batch_residuals, off, hcd),
                            CrossPassMixerStep {
                                core_exit: &loop_state.core_exit,
                                pass_idx: pass,
                                rms_eps: eps,
                            },
                            mixer,
                            m,
                            &mut loop_state.scratch,
                        )?;
                    }
                }
                apply_active_loras_at_hook(
                    &adapter.active_loras,
                    LoopLoraHook::AfterLayer {
                        layer_idx: l,
                        pass_idx: Some(pass),
                    },
                    sub_mut(&mut guard.state.batch_residuals, 0, total_elems),
                    nt,
                    m,
                    &mut loop_state.scratch,
                )?;
            }
        }

        let record_cd_ref = (m.loop_cd_ref == LoopCdRef::First && pass == 0)
            || (m.loop_cd_ref == LoopCdRef::Prev && pass + 2 == m.num_passes);
        if record_cd_ref {
            sub_mut(&mut loop_state.scratch.batch_cd_ref, 0, total_elems).copy_from_slice(sub(
                &state.batch_residuals,
                0,
                total_elems,
            ));
        }
    }

    if m.loop_cd_omega > ZERO_F32 && m.num_passes >= 2 {
        for ti in 0..nt {
            let off = ti * hcd;
            apply_loop_cd_hidden(
                sub_mut(&mut state.batch_residuals, off, hcd),
                sub(&loop_state.scratch.batch_cd_ref, off, hcd),
                m,
            )?;
        }
    }

    for l in m.core_end..model.geom.n_layers {
        run_batch_layer_once(model, l, base_pos, nt, state, profile.as_deref_mut())?;
        apply_active_loras_at_hook(
            &adapter.active_loras,
            LoopLoraHook::AfterLayer {
                layer_idx: l,
                pass_idx: None,
            },
            sub_mut(&mut state.batch_residuals, 0, total_elems),
            nt,
            m,
            &mut loop_state.scratch,
        )?;
    }
    apply_active_loras_at_hook(
        &adapter.active_loras,
        LoopLoraHook::PostCoda,
        sub_mut(&mut state.batch_residuals, 0, total_elems),
        nt,
        m,
        &mut loop_state.scratch,
    )
}
