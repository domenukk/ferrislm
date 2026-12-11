//! Layer-major multi-token speculative verification with per-token GDN/QSA/PLE rollback snapshots
//! and reusable zero-allocation batch projection scratch (`BatchProjectionScratch`).
//!
//! Runs batched GEMMs across all `nt >= 2` draft tokens (`hc_read_batch_with_scratch`,
//! `project_gdn_batch_into`, `qsa_layer_batch_inner`, `moe_layer_batch`) so weights are read once
//! per layer instead of `nt` times, while recording exact per-token [`StrataRangeStateSnapshot`]
//! rollback states inside the sequential PLE loop, GDN conv/head-parallel recurrence, and QSA
//! KV/indexer append loop.

use flm_common::{Error, Result, parallel_scoped::scoped_chunks2_mut};
use flm_quant::q8_act::BlockQ8_1;
use flm_simd::Q8_BLOCK_ELEMS;

use super::{
    super::{
        config::StrataGeometry,
        forward::StrataSessionState,
        layout::{GdnTensorGroup, LayerBytes, LayerMixerLayout},
        mtp::{QsaLayerBookmark, StrataRangeStateSnapshot},
        num::{sub, sub_mut, usize_to_f32},
        ops_gdn::{
            GdnHeadStep, GdnLayerState, GdnStepCtx, apply_gdn_conv1d_silu_chunk, gdn_l2_norm_heads,
            gdn_update_single_head, read_f32_at, softplus_f32,
        },
        ops_hc_ple::{PleScratch, hc_write_batch, ple_block_step, sigmoid_f32},
        ops_moe::MoeLayerInputs,
        ops_qsa::{QsaLayerCtx, StrataRopeFreqs},
        storage::{LinearGemmShape, dispatch_linear_gemm},
    },
    HcReadBatchBuffers, LayerSlice, TokenBatchSpan, hc_read_batch_with_scratch, moe_batch,
    project_gdn_batch_into, qsa_layer_batch_inner, quantize_rows_q8_1_into,
};

/// Reusable per-session scratch workspace for layer-major batched prefill and speculative
/// verification (`ops_batch::run_layer_batch` and `ops_batch::run_layer_batch_with_snapshots`).
///
/// Buffers grow monotonically on demand and never shrink between verify rounds, eliminating
/// per-layer `mmap`/`munmap` and page-fault churn across repeated speculative batches.
#[derive(Debug, Default)]
pub(crate) struct BatchProjectionScratch {
    pub(crate) q8_a: Vec<BlockQ8_1>,
    pub(crate) bf16_a: Vec<u16>,
    pub(crate) bf16_b: Vec<u16>,
    pub(crate) gdn_qkv: Vec<f32>,
    pub(crate) gdn_gate_z: Vec<f32>,
    pub(crate) gdn_decay: Vec<f32>,
    pub(crate) gdn_beta: Vec<f32>,
    pub(crate) gdn_qkv_ch_major: Vec<f32>,
    pub(crate) gdn_head_out: Vec<f32>,
    pub(crate) gdn_y_all: Vec<f32>,
    pub(crate) gdn_conv_snaps: Vec<Vec<f32>>,
    pub(crate) qsa_keys: Vec<f32>,
    pub(crate) qsa_values: Vec<f32>,
    pub(crate) qsa_query_gates: Vec<f32>,
    pub(crate) qsa_idx_keys_raw: Vec<f32>,
    pub(crate) qsa_idx_queries: Vec<f32>,
    pub(crate) qsa_q_rotated: Vec<f32>,
    pub(crate) qsa_cos: Vec<f32>,
    pub(crate) qsa_sin: Vec<f32>,
    pub(crate) qsa_scored: Vec<(f32, u32)>,
    pub(crate) qsa_sparse_selected: Vec<(bool, Vec<u32>)>,
    pub(crate) qsa_attn_all: Vec<f32>,
    pub(crate) qsa_bookmarks: Vec<QsaLayerBookmark>,
}

impl BatchProjectionScratch {
    #[inline]
    pub(crate) fn ensure_f32(buf: &mut Vec<f32>, len: usize) -> &mut [f32] {
        if buf.len() < len {
            buf.resize(len, 0.0);
        }
        sub_mut(buf, 0, len)
    }

    #[inline]
    pub(crate) fn ensure_u16(buf: &mut Vec<u16>, len: usize) -> &mut [u16] {
        if buf.len() < len {
            buf.resize(len, 0);
        }
        sub_mut(buf, 0, len)
    }

    #[inline]
    pub(crate) fn ensure_q8_1(buf: &mut Vec<BlockQ8_1>, len: usize) -> &mut [BlockQ8_1] {
        if buf.len() < len {
            buf.resize(len, BlockQ8_1::zeroed());
        }
        sub_mut(buf, 0, len)
    }

    pub(crate) fn reset_qsa_sparse_slots(&mut self, nt: usize) {
        if self.qsa_sparse_selected.len() < nt {
            self.qsa_sparse_selected
                .resize_with(nt, || (false, Vec::new()));
        }
        for (active, ids) in self.qsa_sparse_selected.iter_mut().take(nt) {
            *active = false;
            ids.clear();
        }
    }

    /// Clears transient per-round lists on session reset while preserving allocated capacities.
    pub(crate) fn reset_transient(&mut self) {
        self.gdn_conv_snaps.clear();
        self.qsa_scored.clear();
        for (active, ids) in &mut self.qsa_sparse_selected {
            *active = false;
            ids.clear();
        }
        self.qsa_bookmarks.clear();
    }
}

fn apply_gdn_conv_norm_gates_with_snapshots(
    gdn: &GdnTensorGroup,
    layer_buf: LayerBytes<'_>,
    geom: &StrataGeometry,
    nt: usize,
    state: &mut GdnLayerState,
    scratch: &mut BatchProjectionScratch,
) {
    let c_dim = geom.ssm_conv_channels;
    let state_sz = geom.ssm_state_size;
    let group_heads = geom.ssm_k_heads;
    let step_heads = geom.ssm_v_heads;
    let dc = geom.ssm_d_conv;
    let qk_dim = state_sz * group_heads;
    let kw_bytes = gdn.ssm_conv1d.slice(layer_buf);
    let dt_bytes = gdn.ssm_dt_bias.slice(layer_buf);
    let a_bytes = gdn.ssm_a.slice(layer_buf);
    let inv_sqrt_s = 1.0 / usize_to_f32(state_sz).sqrt();

    scratch.gdn_conv_snaps.clear();
    scratch.gdn_conv_snaps.reserve(nt);
    let qkv_all = sub_mut(&mut scratch.gdn_qkv, 0, nt * c_dim);
    let decay_all = sub_mut(&mut scratch.gdn_decay, 0, nt * step_heads);
    let beta_all = sub_mut(&mut scratch.gdn_beta, 0, nt * step_heads);
    for ((qkv_tok, dec_tok), beta_tok) in qkv_all
        .chunks_exact_mut(c_dim)
        .zip(decay_all.chunks_exact_mut(step_heads))
        .zip(beta_all.chunks_exact_mut(step_heads))
        .take(nt)
    {
        apply_gdn_conv1d_silu_chunk(0, dc, kw_bytes, qkv_tok, &mut state.conv_state);
        scratch.gdn_conv_snaps.push(state.conv_state.clone());

        let (q_part, rest) = qkv_tok.split_at_mut(qk_dim);
        let (k_part, _) = rest.split_at_mut(qk_dim);
        gdn_l2_norm_heads(q_part, group_heads, state_sz, geom.rms_eps, inv_sqrt_s);
        gdn_l2_norm_heads(k_part, group_heads, state_sz, geom.rms_eps, 1.0);

        for (head, (dv, bv)) in dec_tok.iter_mut().zip(beta_tok.iter_mut()).enumerate() {
            *bv = sigmoid_f32(*bv);
            let gate = softplus_f32(*dv + read_f32_at(dt_bytes, head)) * read_f32_at(a_bytes, head);
            *dv = gate.exp();
        }
    }
}

fn assemble_gdn_snapshots_and_scatter_y(
    final_state: &[f32],
    scratch: &mut BatchProjectionScratch,
    dims: (usize, usize, usize, usize),
    g_ord: usize,
    snaps: &mut [StrataRangeStateSnapshot],
) -> Result<()> {
    let (step_heads, state_sz, nt, v_dim) = dims;
    let state_stride = state_sz * state_sz;
    let inter_snaps = nt.saturating_sub(1);
    let y_stride = nt * state_sz;
    let head_chunk = y_stride + inter_snaps * state_stride;
    let head_out = sub(&scratch.gdn_head_out, 0, step_heads * head_chunk);

    let mut conv_iter = scratch.gdn_conv_snaps.drain(..);
    for ti in 0..inter_snaps {
        let mut st_ti = Vec::with_capacity(step_heads * state_stride);
        for head in 0..step_heads {
            let src_off = head * head_chunk + y_stride + ti * state_stride;
            let src = head_out
                .get(src_off..src_off + state_stride)
                .ok_or_else(|| {
                    Error::InvalidShape(format!(
                        "GDN speculative head_out truncated at head {head} token {ti}/{nt}"
                    ))
                })?;
            st_ti.extend_from_slice(src);
        }
        let conv_state = conv_iter.next().ok_or_else(|| {
            Error::InvalidShape(format!(
                "GDN speculative batch missing conv snapshot at token {ti}/{nt}"
            ))
        })?;
        if let Some(snap) = snaps.get_mut(ti) {
            snap.push_gdn(
                g_ord,
                GdnLayerState {
                    state: st_ti,
                    conv_state,
                },
            );
        }
    }
    if nt > 0 {
        let conv_state = conv_iter.next().ok_or_else(|| {
            Error::InvalidShape(format!(
                "GDN speculative batch missing terminal conv snapshot for {nt} tokens"
            ))
        })?;
        if let Some(snap) = snaps.get_mut(nt - 1) {
            snap.push_gdn(
                g_ord,
                GdnLayerState {
                    state: final_state.to_vec(),
                    conv_state,
                },
            );
        }
    }

    let y_all = BatchProjectionScratch::ensure_f32(&mut scratch.gdn_y_all, nt * v_dim);
    for (head, h_buf) in head_out
        .chunks_exact(head_chunk)
        .enumerate()
        .take(step_heads)
    {
        let yh_h = sub(h_buf, 0, y_stride);
        let h_lo = head * state_sz;
        for (y_tok, src) in y_all
            .chunks_exact_mut(v_dim)
            .zip(yh_h.chunks_exact(state_sz))
        {
            if let Some(dst) = y_tok.get_mut(h_lo..h_lo + state_sz) {
                dst.copy_from_slice(src);
            }
        }
    }
    Ok(())
}

fn gdn_layer_batch_with_snapshots(
    mixed_all: &[f32],
    ctx: GdnStepCtx<'_>,
    state: &mut GdnLayerState,
    scratch: &mut BatchProjectionScratch,
    nt: usize,
    out_all: &mut [f32],
    snap_target: (usize, &mut [StrataRangeStateSnapshot]),
) -> Result<()> {
    let GdnStepCtx {
        gdn,
        layer_buf,
        geom,
    } = ctx;
    let (g_ord, snaps) = snap_target;
    let width = geom.n_embd;
    let c_dim = geom.ssm_conv_channels;
    let v_dim = geom.ssm_value_dim;
    let state_sz = geom.ssm_state_size;
    let group_heads = geom.ssm_k_heads;
    let step_heads = geom.ssm_v_heads;
    let qk_dim = state_sz * group_heads;
    let v_bpr = v_dim.div_euclid(Q8_BLOCK_ELEMS);

    project_gdn_batch_into(mixed_all, gdn, layer_buf, geom, nt, scratch)?;
    apply_gdn_conv_norm_gates_with_snapshots(gdn, layer_buf, geom, nt, state, scratch);

    let state_stride = state_sz * state_sz;
    let inter_snaps = nt.saturating_sub(1);
    let y_stride = nt * state_sz;
    let head_chunk = y_stride + inter_snaps * state_stride;

    let ssm_norm_bytes = gdn.ssm_norm.slice(layer_buf);
    let eps = geom.rms_eps;
    let head_out =
        BatchProjectionScratch::ensure_f32(&mut scratch.gdn_head_out, step_heads * head_chunk);
    let qkv_ref = sub(&scratch.gdn_qkv, 0, nt * c_dim);
    let gate_z_ref = sub(&scratch.gdn_gate_z, 0, nt * v_dim);
    let decay_ref = sub(&scratch.gdn_decay, 0, nt * step_heads);
    let beta_ref = sub(&scratch.gdn_beta, 0, nt * step_heads);
    let st_all = sub_mut(&mut state.state, 0, step_heads * state_stride);
    scoped_chunks2_mut(
        st_all,
        state_stride,
        head_out,
        head_chunk,
        |head, st_h, h_buf| {
            if head >= step_heads {
                return;
            }
            let (yh_h, snap_h) = h_buf.split_at_mut(y_stride);
            let src_k = head % group_heads;
            for (ti, ((((qkv_t, z_t), dec_t), beta_t), y_dst)) in qkv_ref
                .chunks_exact(c_dim)
                .zip(gate_z_ref.chunks_exact(v_dim))
                .zip(decay_ref.chunks_exact(step_heads))
                .zip(beta_ref.chunks_exact(step_heads))
                .zip(yh_h.chunks_exact_mut(state_sz))
                .take(nt)
                .enumerate()
            {
                let q_lo = src_k * state_sz;
                let k_lo = qk_dim + src_k * state_sz;
                let v_lo = 2 * qk_dim + head * state_sz;
                let z_lo = head * state_sz;
                if let (Some(q_s), Some(k_s), Some(v_s), Some(z_s), Some(&dv), Some(&bv)) = (
                    qkv_t.get(q_lo..q_lo + state_sz),
                    qkv_t.get(k_lo..k_lo + state_sz),
                    qkv_t.get(v_lo..v_lo + state_sz),
                    z_t.get(z_lo..z_lo + state_sz),
                    dec_t.get(head),
                    beta_t.get(head),
                ) {
                    gdn_update_single_head(
                        st_h,
                        GdnHeadStep {
                            q_h: q_s,
                            k_h: k_s,
                            v_h: v_s,
                            z_h: z_s,
                            dec: dv,
                            beta: bv,
                            ssm_norm_bytes,
                            eps,
                            state_size: state_sz,
                        },
                        y_dst,
                    );
                }
                if ti < inter_snaps
                    && let Some(snap_dst) =
                        snap_h.get_mut(ti * state_stride..(ti + 1) * state_stride)
                {
                    snap_dst.copy_from_slice(st_h);
                }
            }
        },
    );

    assemble_gdn_snapshots_and_scatter_y(
        &state.state,
        scratch,
        (step_heads, state_sz, nt, v_dim),
        g_ord,
        snaps,
    )?;
    let y_slice = sub(&scratch.gdn_y_all, 0, nt * v_dim);
    quantize_rows_q8_1_into(y_slice, v_dim, nt, &mut scratch.q8_a);
    let y_q8 = sub(&scratch.q8_a, 0, nt * v_bpr);
    dispatch_linear_gemm(
        gdn.ssm_out.ggml_type,
        gdn.ssm_out.slice(layer_buf),
        LinearGemmShape {
            in_cols: v_dim,
            out_rows: width,
            batch: nt,
        },
        y_slice,
        y_q8,
        out_all,
    )
}

/// Execute one complete `qwen4exp` layer across `span.count >= 2` tokens in layer-major batched
/// order while recording per-token GDN, `O(1)` QSA bookmark, and PLE snapshots into `snaps`.
pub(crate) fn run_layer_batch_with_snapshots(
    layer_slice: LayerSlice<'_>,
    span: TokenBatchSpan,
    rope: &StrataRopeFreqs,
    moe_inp: &MoeLayerInputs<'_>,
    state: &mut StrataSessionState,
    snaps: &mut [StrataRangeStateSnapshot],
) -> Result<()> {
    let LayerSlice {
        layout: layer,
        bytes: layer_buf,
    } = layer_slice;
    let nt = span.count;
    let geom = moe_inp.geom;
    let width = geom.n_embd;
    let streams = geom.hc_count;
    let hcd = geom.hc_dim();
    let x_bpr = width.div_euclid(Q8_BLOCK_ELEMS);

    if let Some(ref ple_w) = layer.ple {
        for ti in 0..nt {
            if let (Some(res_t), Some(emb_t), Some(eq8)) = (
                state.batch_residuals.get_mut(ti * hcd..(ti + 1) * hcd),
                state.batch_ple_embs.get(ti * width..(ti + 1) * width),
                state.x_q8_1.get_mut(..x_bpr),
            ) {
                ple_block_step(
                    res_t,
                    &mut state.ple,
                    ple_w,
                    layer_buf,
                    geom,
                    &mut PleScratch {
                        emb: emb_t,
                        emb_q8_1: eq8,
                        key: &mut state.hc_xn,
                        query: &mut state.hc_up,
                        value: &mut state.mixed,
                        gated: &mut state.ple_gated,
                        normalized: &mut state.ple_norm,
                    },
                )?;
                if let Some(snap) = snaps.get_mut(ti) {
                    snap.set_ple(state.ple.clone());
                }
            }
        }
    }

    state.ensure_batch_capacity(nt, geom);
    hc_read_batch_with_scratch(
        &state.batch_residuals,
        &layer.hc_attn,
        layer_buf,
        geom,
        nt,
        HcReadBatchBuffers {
            xn: &mut state.batch_hc_xn,
            lo: &mut state.batch_hc_lo,
            up: &mut state.batch_hc_up,
            mixed: &mut state.batch_mixed,
            inject: &mut state.batch_inject,
        },
        &mut state.batch_scratch,
    );

    match (&layer.mixer, layer.gdn_ordinal, layer.qsa_ordinal) {
        (LayerMixerLayout::Gdn(gdn_w), Some(g_ord), _) => {
            if let Some(gdn_st) = state.gdn_layers.get_mut(g_ord) {
                gdn_layer_batch_with_snapshots(
                    sub(&state.batch_mixed, 0, nt * width),
                    GdnStepCtx {
                        gdn: gdn_w,
                        layer_buf,
                        geom,
                    },
                    gdn_st,
                    &mut state.batch_scratch,
                    nt,
                    sub_mut(&mut state.batch_block_out, 0, nt * width),
                    (g_ord, snaps),
                )?;
            }
        }
        (LayerMixerLayout::Qsa(qsa_w), _, Some(q_ord)) => {
            if let Some(qsa_st) = state.qsa_layers.get_mut(q_ord) {
                qsa_layer_batch_inner(
                    sub(&state.batch_mixed, 0, nt * width),
                    span,
                    QsaLayerCtx {
                        qsa: qsa_w,
                        layer_buf,
                        geom,
                        rope,
                    },
                    qsa_st,
                    &mut state.batch_scratch,
                    sub_mut(&mut state.batch_block_out, 0, nt * width),
                    true,
                )?;
                for (snap, bm) in snaps
                    .iter_mut()
                    .zip(state.batch_scratch.qsa_bookmarks.drain(..))
                {
                    snap.push_qsa(q_ord, bm);
                }
            }
        }
        _ => {}
    }

    hc_write_batch(
        &mut state.batch_residuals,
        sub(&state.batch_block_out, 0, nt * width),
        sub(&state.batch_inject, 0, nt * streams),
        geom,
        nt,
    );

    hc_read_batch_with_scratch(
        &state.batch_residuals,
        &layer.hc_ffn,
        layer_buf,
        geom,
        nt,
        HcReadBatchBuffers {
            xn: &mut state.batch_hc_xn,
            lo: &mut state.batch_hc_lo,
            up: &mut state.batch_hc_up,
            mixed: &mut state.batch_mixed,
            inject: &mut state.batch_inject,
        },
        &mut state.batch_scratch,
    );

    moe_batch::moe_layer_batch(
        sub(&state.batch_mixed, 0, nt * width),
        moe_inp,
        &mut state.staging,
        &mut state.moe_batch_scratch,
        nt,
        sub_mut(&mut state.batch_block_out, 0, nt * width),
        None,
    )?;

    hc_write_batch(
        &mut state.batch_residuals,
        sub(&state.batch_block_out, 0, nt * width),
        sub(&state.batch_inject, 0, nt * streams),
        geom,
        nt,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use flm_common::{
        memory_budget::{MIB_BYTES, StrataDuChoice, StrataResidencyMode},
        policy::{DeviceProfile, MemoryArchitecture, MemoryPressure, MemoryProfile},
    };

    use super::{super::MoeBatchScratch, BatchProjectionScratch};
    use crate::strata::{
        StrataExpertFormat, StrataGpuPolicy, StrataModel, StrataModelOpenOptions,
        SyntheticStrataOptions, build_synthetic_strata_byte_sources,
    };

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct MoeScratchAllocSnapshot {
        logits_all: (usize, usize),
        top_ids: (usize, usize),
        top_weights: (usize, usize),
        probs_tmp: (usize, usize),
        taken_tmp: (usize, usize),
        tok_grp_pairs: (usize, usize),
        group_counts: (usize, usize),
        group_offsets: (usize, usize),
        group_cursors: (usize, usize),
        group_toks_flat: (usize, usize),
        exp_counts: (usize, usize),
        exp_offsets: (usize, usize),
        exp_cursors: (usize, usize),
        exp_assigns_flat: (usize, usize),
        active_groups: (usize, usize),
        active_eids: (usize, usize),
        slot_to_flat: (usize, usize),
        x_q8_all: (usize, usize),
        tok_grp_slot: (usize, usize),
        group_super_flat: (usize, usize),
        flat_yl: (usize, usize),
        exp_mid_all: (usize, usize),
        exp_mid_q8: (usize, usize),
        pooled_one: (usize, usize),
        yl_pack_q8: (usize, usize),
        u_out: (usize, usize),
        sh_out: (usize, usize),
        sh_gate: (usize, usize),
        sh_up: (usize, usize),
    }

    fn snap_moe_allocs(sc: &MoeBatchScratch) -> MoeScratchAllocSnapshot {
        fn pair<T>(v: &Vec<T>) -> (usize, usize) {
            (v.as_ptr().addr(), v.capacity())
        }
        MoeScratchAllocSnapshot {
            logits_all: pair(&sc.logits_all),
            top_ids: pair(&sc.top_ids),
            top_weights: pair(&sc.top_weights),
            probs_tmp: pair(&sc.probs_tmp),
            taken_tmp: pair(&sc.taken_tmp),
            tok_grp_pairs: pair(&sc.tok_grp_pairs),
            group_counts: pair(&sc.group_counts),
            group_offsets: pair(&sc.group_offsets),
            group_cursors: pair(&sc.group_cursors),
            group_toks_flat: pair(&sc.group_toks_flat),
            exp_counts: pair(&sc.exp_counts),
            exp_offsets: pair(&sc.exp_offsets),
            exp_cursors: pair(&sc.exp_cursors),
            exp_assigns_flat: pair(&sc.exp_assigns_flat),
            active_groups: pair(&sc.active_groups),
            active_eids: pair(&sc.active_eids),
            slot_to_flat: pair(&sc.slot_to_flat),
            x_q8_all: pair(&sc.x_q8_all),
            tok_grp_slot: pair(&sc.tok_grp_slot),
            group_super_flat: pair(&sc.group_super_flat),
            flat_yl: pair(&sc.flat_yl),
            exp_mid_all: pair(&sc.exp_mid_all),
            exp_mid_q8: pair(&sc.exp_mid_q8),
            pooled_one: pair(&sc.pooled_one),
            yl_pack_q8: pair(&sc.yl_pack_q8),
            u_out: pair(&sc.u_out),
            sh_out: pair(&sc.sh_out),
            sh_gate: pair(&sc.sh_gate),
            sh_up: pair(&sc.sh_up),
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct ScratchAllocSnapshot {
        q8_a: (usize, usize),
        bf16_a: (usize, usize),
        bf16_b: (usize, usize),
        gdn_qkv: (usize, usize),
        gdn_gate_z: (usize, usize),
        gdn_decay: (usize, usize),
        gdn_beta: (usize, usize),
        gdn_head_out: (usize, usize),
        gdn_y_all: (usize, usize),
        gdn_conv_snaps: (usize, usize),
        qsa_keys: (usize, usize),
        qsa_values: (usize, usize),
        qsa_query_gates: (usize, usize),
        qsa_idx_keys_raw: (usize, usize),
        qsa_q_rotated: (usize, usize),
        qsa_cos: (usize, usize),
        qsa_sin: (usize, usize),
        qsa_attn_all: (usize, usize),
        qsa_bookmarks: (usize, usize),
    }

    fn snap_allocs(sc: &BatchProjectionScratch) -> ScratchAllocSnapshot {
        fn pair<T>(v: &Vec<T>) -> (usize, usize) {
            (v.as_ptr().addr(), v.capacity())
        }
        ScratchAllocSnapshot {
            q8_a: pair(&sc.q8_a),
            bf16_a: pair(&sc.bf16_a),
            bf16_b: pair(&sc.bf16_b),
            gdn_qkv: pair(&sc.gdn_qkv),
            gdn_gate_z: pair(&sc.gdn_gate_z),
            gdn_decay: pair(&sc.gdn_decay),
            gdn_beta: pair(&sc.gdn_beta),
            gdn_head_out: pair(&sc.gdn_head_out),
            gdn_y_all: pair(&sc.gdn_y_all),
            gdn_conv_snaps: pair(&sc.gdn_conv_snaps),
            qsa_keys: pair(&sc.qsa_keys),
            qsa_values: pair(&sc.qsa_values),
            qsa_query_gates: pair(&sc.qsa_query_gates),
            qsa_idx_keys_raw: pair(&sc.qsa_idx_keys_raw),
            qsa_q_rotated: pair(&sc.qsa_q_rotated),
            qsa_cos: pair(&sc.qsa_cos),
            qsa_sin: pair(&sc.qsa_sin),
            qsa_attn_all: pair(&sc.qsa_attn_all),
            qsa_bookmarks: pair(&sc.qsa_bookmarks),
        }
    }

    fn f32_bits(values: &[f32]) -> Vec<u32> {
        values.iter().copied().map(f32::to_bits).collect()
    }

    fn open_test_strata_model() -> StrataModel {
        const TEST_TOTAL_MIB: u64 = 4_096;
        const TEST_AVAIL_MIB: u64 = 2_048;
        const TEST_CONTEXT_LEN: usize = 64;
        let sources = build_synthetic_strata_byte_sources(SyntheticStrataOptions {
            expert_format: StrataExpertFormat::Q3kIq4Nl,
            seed: 0x5EED_C0DE,
            nvfp4_ple: false,
        })
        .expect("build synthetic strata sources");
        let opts = StrataModelOpenOptions {
            device_profile: DeviceProfile {
                memory: MemoryProfile {
                    total_ram_bytes: TEST_TOTAL_MIB * MIB_BYTES,
                    available_budget_bytes: TEST_AVAIL_MIB * MIB_BYTES,
                    device_local_budget_bytes: TEST_AVAIL_MIB * MIB_BYTES,
                    pressure: MemoryPressure::Normal,
                    architecture: MemoryArchitecture::Unified,
                    reclaimable_breakdown: None,
                },
                ..DeviceProfile::default()
            },
            residency_mode: StrataResidencyMode::ResidentFast,
            du_choice: StrataDuChoice::Q4,
            requested_context_len: TEST_CONTEXT_LEN,
            explicit_memory_budget_bytes: None,
            gpu_device: None,
            gpu_policy: StrataGpuPolicy::Disabled,
        };
        StrataModel::from_byte_sources(sources, opts).expect("open synthetic strata")
    }

    #[test]
    fn spec_batch_bit_exact_rollback_and_reuses_scratch_capacity() {
        let model = open_test_strata_model();
        let n_layers = model.geometry().n_layers;
        let prompt = [3_u32, 7, 11, 19, 23];
        let spec_round1 = [5_u32, 13, 17, 29];
        let spec_round2 = [31_u32, 37, 41, 43];
        let follow_tok = 47_u32;

        // 1. Compare `forward_layer_range_speculative_batch` against `forward_layer_range_batch`
        //    (same batched math without snapshots) -> must be 0-ULP bit-exact!
        let mut st_spec = model.new_session_state().expect("spec state");
        let mut st_batch = model.new_session_state().expect("batch state");
        let mut pf_spec = model
            .begin_shard_batch(&mut st_spec, &prompt, None)
            .expect("begin pf spec");
        let mut pf_batch = model
            .begin_shard_batch(&mut st_batch, &prompt, None)
            .expect("begin pf batch");
        model
            .forward_layer_range_batch(&mut st_spec, 0..n_layers, &mut pf_spec, None)
            .expect("pf spec");
        model
            .forward_layer_range_batch(&mut st_batch, 0..n_layers, &mut pf_batch, None)
            .expect("pf batch");

        let mut prev_steps = Vec::new();
        let mut pkt_spec = model
            .begin_shard_speculative_batch(&mut st_spec, &spec_round1, &mut prev_steps)
            .expect("begin spec r1");
        let mut pkt_batch = model
            .begin_shard_batch(&mut st_batch, &spec_round1, None)
            .expect("begin batch r1");
        let mut snaps = Vec::new();
        model
            .forward_layer_range_speculative_batch(
                &mut st_spec,
                0..n_layers,
                &mut pkt_spec,
                &mut snaps,
            )
            .expect("run spec r1");
        model
            .forward_layer_range_batch(&mut st_batch, 0..n_layers, &mut pkt_batch, None)
            .expect("run batch r1");

        assert_eq!(snaps.len(), spec_round1.len());
        assert_eq!(
            f32_bits(&pkt_spec.residual_hc),
            f32_bits(&pkt_batch.residual_hc),
            "spec_batch residual_hc must be bit-exact with run_layer_batch"
        );
        for (idx, (gs, gb)) in st_spec
            .gdn_layers
            .iter()
            .zip(st_batch.gdn_layers.iter())
            .enumerate()
        {
            assert_eq!(
                f32_bits(&gs.state),
                f32_bits(&gb.state),
                "GDN layer {idx} final state must be bit-exact"
            );
            assert_eq!(
                f32_bits(&gs.conv_state),
                f32_bits(&gb.conv_state),
                "GDN layer {idx} final conv_state must be bit-exact"
            );
        }

        // Capture live scratch allocations after Round 1.
        let allocs_after_r1 = snap_allocs(&st_spec.batch_scratch);
        let moe_allocs_after_r1 = snap_moe_allocs(&st_spec.moe_batch_scratch);
        assert!(allocs_after_r1.gdn_head_out.1 > 0);
        assert!(allocs_after_r1.gdn_qkv.1 > 0);
        assert!(allocs_after_r1.qsa_keys.1 > 0);
        assert!(allocs_after_r1.qsa_attn_all.1 > 0);
        assert!(moe_allocs_after_r1.logits_all.1 > 0);
        assert!(moe_allocs_after_r1.exp_assigns_flat.1 > 0);
        assert!(moe_allocs_after_r1.exp_mid_all.1 > 0);
        assert!(moe_allocs_after_r1.group_super_flat.1 > 0);
        assert!(moe_allocs_after_r1.sh_out.1 > 0);

        // 2. Verify terminal snapshot `k = nt` restores bit-exact state even AFTER advancing further!
        let mut follow_ref = model
            .begin_shard_step(&mut st_batch, follow_tok, None)
            .expect("begin ref follow");
        model
            .forward_layer_range_step(&mut st_batch, 0..n_layers, &mut follow_ref, None)
            .expect("ref follow step");

        // Advance `st_spec` past `k = nt` via a second speculative batch, then verify scratch reuse!
        let mut prev_steps_r2 = Vec::new();
        let mut pkt_r2 = model
            .begin_shard_speculative_batch(&mut st_spec, &spec_round2, &mut prev_steps_r2)
            .expect("begin spec r2");
        let mut snaps_r2 = Vec::new();
        model
            .forward_layer_range_speculative_batch(
                &mut st_spec,
                0..n_layers,
                &mut pkt_r2,
                &mut snaps_r2,
            )
            .expect("run spec r2");

        let allocs_after_r2 = snap_allocs(&st_spec.batch_scratch);
        let moe_allocs_after_r2 = snap_moe_allocs(&st_spec.moe_batch_scratch);
        assert_eq!(
            allocs_after_r2, allocs_after_r1,
            "repeat spec_batch round must reuse every BatchProjectionScratch allocation in place"
        );
        assert_eq!(
            moe_allocs_after_r2, moe_allocs_after_r1,
            "repeat spec_batch round must reuse every MoeBatchScratch flat-CSR allocation in place"
        );

        // Roll back from `pos = 5 + 4 + 4 = 13` to terminal snapshot `k = 4` (`pos = 9`) and step!
        model.restore_range_snapshot(&mut st_spec, &snaps[spec_round1.len() - 1]);
        model.restore_head_ple_prev_tokens(&mut st_spec, &prev_steps[spec_round1.len() - 1]);
        let mut follow_after_term_rb = model
            .begin_shard_step(&mut st_spec, follow_tok, None)
            .expect("begin follow after terminal rollback");
        model
            .forward_layer_range_step(&mut st_spec, 0..n_layers, &mut follow_after_term_rb, None)
            .expect("follow step after terminal rollback");
        assert_eq!(
            f32_bits(&follow_after_term_rb.residual_hc),
            f32_bits(&follow_ref.residual_hc),
            "rollback to terminal snapshot k=nt after further mutation must be bit-exact"
        );

        // 3. Verify intermediate rollback `k = 2` matches a clean `spec_round1[..2]` run bit-for-bit!
        let mut st_clean_k2 = model.new_session_state().expect("clean k2 state");
        let mut pf_k2 = model
            .begin_shard_batch(&mut st_clean_k2, &prompt, None)
            .expect("begin pf k2");
        model
            .forward_layer_range_batch(&mut st_clean_k2, 0..n_layers, &mut pf_k2, None)
            .expect("pf k2");
        let mut pkt_clean_k2 = model
            .begin_shard_batch(&mut st_clean_k2, &spec_round1[..2], None)
            .expect("begin k2 batch");
        model
            .forward_layer_range_batch(&mut st_clean_k2, 0..n_layers, &mut pkt_clean_k2, None)
            .expect("run k2 batch");
        let mut follow_clean_k2 = model
            .begin_shard_step(&mut st_clean_k2, follow_tok, None)
            .expect("begin clean k2 follow");
        model
            .forward_layer_range_step(&mut st_clean_k2, 0..n_layers, &mut follow_clean_k2, None)
            .expect("run clean k2 follow");

        model.restore_range_snapshot(&mut st_spec, &snaps[1]);
        model.restore_head_ple_prev_tokens(&mut st_spec, &prev_steps[1]);
        let mut follow_rb_k2 = model
            .begin_shard_step(&mut st_spec, follow_tok, None)
            .expect("begin rb k2 follow");
        model
            .forward_layer_range_step(&mut st_spec, 0..n_layers, &mut follow_rb_k2, None)
            .expect("run rb k2 follow");
        assert_eq!(
            f32_bits(&follow_rb_k2.residual_hc),
            f32_bits(&follow_clean_k2.residual_hc),
            "rollback to intermediate snapshot k=2 must be bit-exact"
        );
    }
}
