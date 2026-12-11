//! Expert-bucketed, group-batched Latent Sparse MoE + Shared Expert prefill & speculative
//! verification with flat CSR routing tables and zero steady-state per-layer heap allocations
//! (`L189.A`, `L191.C`, `L207.A`).

use flm_common::{Error, Instant, Result, parallel_scoped::scoped_chunks_mut};
use flm_quant::{
    k_quants::{BlockQ8_K, QK_K},
    q8_act::{BlockQ8_1, quantize_row_q8_1},
    strata::{
        dot_bf16_row_f32, gemm_bf16_f32, gemm_q4_0_q8_1, gemm_q8_0_q8_1, iq4_nl_down_multi_q8_1,
        q3_k_gate_up_swiglu_multi_q8_k, quantize_row_q8_k_fast, strata_worker_count,
    },
};
use flm_simd::Q8_BLOCK_ELEMS;

use super::{
    super::{
        config::{StrataExpertFormat, StrataLayerExpertSpec},
        forward::StrataStageProfile,
        gpu_accel::InFlightSharedExpertGpu,
        num::{copy_at, sub, sub_mut, u64_to_usize},
        ops_hc_ple::{sigmoid_f32, silu_f32},
        ops_moe::{
            ExpertLatentAct, MoeLayerInputs, RouterTopKBuffers, router_topk_exact,
            run_single_latent_expert,
        },
        storage::{
            LinearGemmShape, StrataWeightBackend, StreamStagingBuffers, dispatch_linear_gemm,
            dispatch_linear_gemm_f32, dispatch_linear_gemv,
        },
    },
    BatchProjectionScratch, elapsed_u64_ns, quantize_rows_q8_1_into,
};

/// Stack capacity for per-expert token pointer lists (`B <= 32` speculative verify & micro-batches).
const STACK_EXPERT_BUCKET_CAP: usize = 32;
/// Stack capacity for active expert work slots (`B = 2..6, top_k <= 10` -> `<= 60 <= 64` active experts).
const STACK_ACTIVE_EXPERT_SLOTS: usize = 64;
/// Bitmask width for fast group deduplication during per-token routing (`u64` bits).
const ROUTER_GROUP_BITMASK_WIDTH: usize = 64;
/// Minimum token count in a group to parallelize `BlockQ8_K` row quantization across workers.
const PARALLEL_Q8K_MIN_TOKENS: usize = 8;

/// Token index stored inside a flat CSR expert bucket (`Track L207.A`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ExpertAssign {
    pub(crate) token_idx: usize,
}

/// Reusable zero-allocation flat-CSR scratch workspace for expert-bucketed, group-batched Latent
/// Sparse MoE and shared-expert evaluation ([`moe_layer_batch`], `Track L207.A`).
///
/// Every buffer is a flat `Vec` (zero nested `Vec<Vec<...>>`) that grows monotonically on demand
/// and retains its allocated capacity across layers, speculative verify rounds (even when unseen
/// experts or groups are routed), and session resets, eliminating `> 270` heap allocations per
/// layer (`~13,000` per 48-layer speculative verify step).
#[derive(Debug, Default)]
pub(crate) struct MoeBatchScratch {
    pub(crate) logits_all: Vec<f32>,
    pub(crate) top_ids: Vec<usize>,
    pub(crate) top_weights: Vec<f32>,
    pub(crate) probs_tmp: Vec<f32>,
    pub(crate) taken_tmp: Vec<u8>,
    pub(crate) tok_grp_pairs: Vec<(usize, usize)>,
    pub(crate) group_counts: Vec<usize>,
    pub(crate) group_offsets: Vec<usize>,
    pub(crate) group_cursors: Vec<usize>,
    pub(crate) group_toks_flat: Vec<usize>,
    pub(crate) exp_counts: Vec<usize>,
    pub(crate) exp_offsets: Vec<usize>,
    pub(crate) exp_cursors: Vec<usize>,
    pub(crate) exp_assigns_flat: Vec<ExpertAssign>,
    pub(crate) active_groups: Vec<usize>,
    pub(crate) active_eids: Vec<usize>,
    pub(crate) slot_to_flat: Vec<usize>,
    pub(crate) x_q8_all: Vec<BlockQ8_1>,
    pub(crate) tok_grp_slot: Vec<usize>,
    pub(crate) group_super_flat: Vec<BlockQ8_K>,
    pub(crate) group_block_flat: Vec<BlockQ8_1>,
    pub(crate) x_pack: Vec<BlockQ8_1>,
    pub(crate) latent_pack: Vec<f32>,
    pub(crate) flat_yl: Vec<f32>,
    pub(crate) exp_mid_all: Vec<f32>,
    pub(crate) exp_mid_q8: Vec<BlockQ8_1>,
    pub(crate) sorted_eids: Vec<usize>,
    pub(crate) pooled_one: Vec<f32>,
    pub(crate) yl_pack_q8: Vec<BlockQ8_1>,
    pub(crate) u_out: Vec<f32>,
    pub(crate) sh_out: Vec<f32>,
    pub(crate) sh_gate: Vec<f32>,
    pub(crate) sh_up: Vec<f32>,
}

impl MoeBatchScratch {
    #[inline]
    fn ensure_vec<T: Clone>(buf: &mut Vec<T>, len: usize, fill: T) -> &mut [T] {
        if buf.len() < len {
            buf.resize(len, fill);
        }
        sub_mut(buf, 0, len)
    }

    #[inline]
    fn reserve_cap<T>(buf: &mut Vec<T>, cap: usize) {
        if buf.capacity() < cap {
            buf.reserve(cap - buf.len());
        }
    }

    #[inline]
    fn reserve_clear<T>(buf: &mut Vec<T>, cap: usize) {
        Self::reserve_cap(buf, cap);
        buf.clear();
    }

    fn prepare_routing_tables(
        &mut self,
        nt: usize,
        n_groups: usize,
        n_exp: usize,
        top_k: usize,
        (width, ell, super_stride, block_stride, format): (
            usize,
            usize,
            usize,
            usize,
            StrataExpertFormat,
        ),
    ) {
        let max_pairs = nt.saturating_mul(top_k);
        let max_grp_toks = nt.saturating_mul(n_groups.min(top_k));
        let max_active_eids = n_exp.min(max_pairs);
        let x_bpr = width.div_euclid(Q8_BLOCK_ELEMS);
        Self::reserve_clear(&mut self.tok_grp_pairs, max_pairs);
        Self::reserve_clear(&mut self.active_groups, n_groups);
        Self::reserve_clear(&mut self.active_eids, max_active_eids);
        Self::reserve_clear(&mut self.sorted_eids, max_active_eids);
        Self::reserve_cap(&mut self.group_toks_flat, max_grp_toks);
        match format {
            StrataExpertFormat::Q3kIq4Nl => Self::reserve_cap(
                &mut self.group_super_flat,
                max_grp_toks.saturating_mul(super_stride),
            ),
            StrataExpertFormat::Nvfp4 => Self::reserve_cap(
                &mut self.group_block_flat,
                max_grp_toks.saturating_mul(block_stride),
            ),
        }
        Self::reserve_cap(&mut self.x_pack, nt.saturating_mul(x_bpr));
        Self::reserve_cap(&mut self.latent_pack, nt.saturating_mul(ell));
        Self::reserve_cap(&mut self.yl_pack_q8, nt.saturating_mul(block_stride));
        Self::reserve_cap(&mut self.u_out, nt.saturating_mul(width));
        Self::ensure_vec(&mut self.group_counts, n_groups, 0).fill(0);
        Self::ensure_vec(&mut self.group_offsets, n_groups, 0).fill(0);
        Self::ensure_vec(&mut self.group_cursors, n_groups, 0).fill(0);
        Self::ensure_vec(&mut self.exp_counts, n_exp, 0).fill(0);
        Self::ensure_vec(&mut self.exp_offsets, n_exp, 0).fill(0);
        Self::ensure_vec(&mut self.exp_cursors, n_exp, 0).fill(0);
    }

    /// Clears transient per-round lists on session reset while preserving allocated capacities.
    pub(crate) fn reset_transient(&mut self) {
        self.tok_grp_pairs.clear();
        self.active_groups.clear();
        self.active_eids.clear();
        self.sorted_eids.clear();
        self.x_pack.clear();
    }
}

/// Expert-bucketed, group-batched Latent Sparse MoE + Shared Expert across `nt` tokens
/// (`L189.A`, `L207.A`).
pub(super) fn moe_layer_batch(
    x_all: &[f32],
    inp: &MoeLayerInputs<'_>,
    staging: &mut StreamStagingBuffers,
    scratch: &mut MoeBatchScratch,
    nt: usize,
    out_all: &mut [f32],
    mut profile: Option<&mut StrataStageProfile>,
) -> Result<()> {
    let width = inp.geom.n_embd;
    let n_exp = inp.geom.n_expert;
    let top_k = inp.geom.n_expert_used;
    let ell = inp.exp_spec.latent_dim;
    let ff = inp.exp_spec.expert_ff;
    let sh_ff = inp.geom.n_ff_shared;
    let n_groups = inp.du_spec.num_groups;
    let x_bpr = width.div_euclid(Q8_BLOCK_ELEMS);
    let super_stride = ell.div_euclid(QK_K);
    let block_stride = ell.div_euclid(Q8_BLOCK_ELEMS);
    let ff_q8 = ff.div_euclid(Q8_BLOCK_ELEMS);

    // Launch GPU `shared_expert` asynchronously on token `0` while CPU batches `router + D + experts + U` (`L195.C`).
    let pending_gpu_sh = match inp.gpu {
        Some(gpu) if nt >= 1 => {
            gpu.begin_shared_expert_gpu(inp.exp_spec.layer, sub(x_all, 0, width))?
        }
        _ => None,
    };

    // 1. Batched router BF16 GEMM + exact top-k selection into flat CSR group/expert buckets.
    let t0 = profile.is_some().then(Instant::now);
    scratch.prepare_routing_tables(
        nt,
        n_groups,
        n_exp,
        top_k,
        (width, ell, super_stride, block_stride, inp.exp_spec.format),
    );
    let (total_grp_toks, total_assigns) =
        route_tokens_into_csr_buckets(x_all, inp, scratch, (nt, width, n_exp, top_k, n_groups));
    if let (Some(p), Some(st)) = (profile.as_deref_mut(), t0) {
        p.router_ns += elapsed_u64_ns(st);
    }

    // 2. Batched per-group down-projection `D[l, g]` — reads each `D[l, g]` ONCE for all `nt` tokens!
    let t1 = profile.is_some().then(Instant::now);
    quantize_rows_q8_1_into(x_all, width, nt, &mut scratch.x_q8_all);
    project_active_d_batch(
        inp,
        staging,
        scratch,
        (nt, total_grp_toks, super_stride, block_stride),
    )?;
    if let (Some(p), Some(st)) = (profile.as_deref_mut(), t1) {
        p.latent_d_ns += elapsed_u64_ns(st);
    }

    // 3. Expert-bucketed parallel dispatch: each hit expert `e` is loaded ONCE for all its tokens!
    let t2 = profile.is_some().then(Instant::now);
    let flat_yl = BatchProjectionScratch::ensure_f32(&mut scratch.flat_yl, total_assigns * ell);
    let exp_mid_all =
        BatchProjectionScratch::ensure_f32(&mut scratch.exp_mid_all, total_assigns * ff);
    let exp_mid_q8 =
        BatchProjectionScratch::ensure_q8_1(&mut scratch.exp_mid_q8, total_assigns * ff_q8);
    eval_bucketed_experts(
        inp.exp_spec,
        inp.backend,
        staging,
        BucketedExpertInputs {
            layer_labels: inp.layer_labels,
            n_groups,
            active_eids: &scratch.active_eids,
            exp_offsets: sub(&scratch.exp_offsets, 0, n_exp),
            exp_counts: sub(&scratch.exp_counts, 0, n_exp),
            exp_assigns_flat: sub(&scratch.exp_assigns_flat, 0, total_assigns),
            tok_grp_slot: sub(&scratch.tok_grp_slot, 0, nt * n_groups),
            group_super_flat: &scratch.group_super_flat,
            group_block_flat: &scratch.group_block_flat,
        },
        BucketedExpertDims {
            ff,
            ell,
            super_stride,
            block_stride,
        },
        &mut BucketedExpertWorkspace {
            flat_yl,
            exp_mid_all,
            exp_mid_q8,
            sorted_eids: &mut scratch.sorted_eids,
        },
    )?;
    if let (Some(p), Some(st)) = (profile.as_deref_mut(), t2) {
        p.latent_a_ns += elapsed_u64_ns(st);
    }

    let t3 = profile.is_some().then(Instant::now);
    project_pooled_u_batch(
        inp,
        staging,
        scratch,
        (nt, top_k, n_groups, total_grp_toks, total_assigns),
        (ell, width, block_stride),
        out_all,
    )?;
    if let (Some(p), Some(st)) = (profile.as_deref_mut(), t3) {
        p.latent_u_ns += elapsed_u64_ns(st);
    }

    let t4 = profile.is_some().then(Instant::now);
    add_shared_expert_batch(
        x_all,
        inp,
        pending_gpu_sh,
        scratch,
        (width, sh_ff, nt, x_bpr),
        out_all,
    )?;
    if let (Some(p), Some(st)) = (profile, t4) {
        p.shared_exp_ns += elapsed_u64_ns(st);
    }
    Ok(())
}

fn route_tokens_into_csr_buckets(
    x_all: &[f32],
    inp: &MoeLayerInputs<'_>,
    scratch: &mut MoeBatchScratch,
    (nt, width, n_exp, top_k, n_groups): (usize, usize, usize, usize, usize),
) -> (usize, usize) {
    let logits_all = BatchProjectionScratch::ensure_f32(&mut scratch.logits_all, nt * n_exp);
    gemm_bf16_f32(
        inp.moe_w.router.slice(inp.layer_buf),
        width,
        n_exp,
        nt,
        x_all,
        logits_all,
    );
    let top_ids = MoeBatchScratch::ensure_vec(&mut scratch.top_ids, nt * top_k, 0);
    let top_weights = BatchProjectionScratch::ensure_f32(&mut scratch.top_weights, nt * top_k);
    let probs_tmp = BatchProjectionScratch::ensure_f32(&mut scratch.probs_tmp, n_exp);
    let taken_tmp = MoeBatchScratch::ensure_vec(&mut scratch.taken_tmp, n_exp, 0);
    let group_counts = sub_mut(&mut scratch.group_counts, 0, n_groups);
    let exp_counts = sub_mut(&mut scratch.exp_counts, 0, n_exp);
    let tok_grp_pairs = &mut scratch.tok_grp_pairs;

    for (ti, ((lg_t, ids_t), ws_t)) in logits_all
        .chunks_exact(n_exp)
        .zip(top_ids.chunks_exact_mut(top_k))
        .zip(top_weights.chunks_exact_mut(top_k))
        .enumerate()
        .take(nt)
    {
        router_topk_exact(
            lg_t,
            top_k,
            RouterTopKBuffers {
                probs: probs_tmp,
                taken: taken_tmp,
                out_ids: ids_t,
                out_weights: ws_t,
            },
        );
        let mut seen_mask = 0u64;
        let pair_start = tok_grp_pairs.len();
        for &eid in ids_t.iter() {
            if let Some(cnt) = exp_counts.get_mut(eid) {
                *cnt += 1;
            }
            let grp = usize::from(copy_at(inp.layer_labels, eid, 0));
            let already = if grp < ROUTER_GROUP_BITMASK_WIDTH {
                let bit = 1u64 << grp;
                let was = (seen_mask & bit) != 0;
                seen_mask |= bit;
                was
            } else {
                tok_grp_pairs
                    .get(pair_start..)
                    .is_some_and(|tok_pairs| tok_pairs.iter().any(|&(g, _)| g == grp))
            };
            if !already && let Some(cnt) = group_counts.get_mut(grp) {
                *cnt += 1;
                tok_grp_pairs.push((grp, ti));
            }
        }
    }

    let mut total_grp_toks = 0usize;
    let group_offsets = sub_mut(&mut scratch.group_offsets, 0, n_groups);
    let group_cursors = sub_mut(&mut scratch.group_cursors, 0, n_groups);
    for grp in 0..n_groups {
        let cnt = copy_at(group_counts, grp, 0);
        if cnt > 0 {
            scratch.active_groups.push(grp);
            if let Some(off) = group_offsets.get_mut(grp) {
                *off = total_grp_toks;
            }
            if let Some(cur) = group_cursors.get_mut(grp) {
                *cur = total_grp_toks;
            }
            total_grp_toks += cnt;
        }
    }
    let group_toks_flat =
        MoeBatchScratch::ensure_vec(&mut scratch.group_toks_flat, total_grp_toks, 0);
    for &(grp, ti) in &scratch.tok_grp_pairs {
        if let Some(cur) = group_cursors.get_mut(grp) {
            let dst_idx = *cur;
            *cur = dst_idx + 1;
            if let Some(slot) = group_toks_flat.get_mut(dst_idx) {
                *slot = ti;
            }
        }
    }

    let mut total_assigns = 0usize;
    let exp_offsets = sub_mut(&mut scratch.exp_offsets, 0, n_exp);
    let exp_cursors = sub_mut(&mut scratch.exp_cursors, 0, n_exp);
    for eid in 0..n_exp {
        let cnt = copy_at(exp_counts, eid, 0);
        if cnt > 0 {
            scratch.active_eids.push(eid);
            if let Some(off) = exp_offsets.get_mut(eid) {
                *off = total_assigns;
            }
            if let Some(cur) = exp_cursors.get_mut(eid) {
                *cur = total_assigns;
            }
            total_assigns += cnt;
        }
    }
    let exp_assigns_flat = MoeBatchScratch::ensure_vec(
        &mut scratch.exp_assigns_flat,
        total_assigns,
        ExpertAssign::default(),
    );
    let slot_to_flat = MoeBatchScratch::ensure_vec(&mut scratch.slot_to_flat, nt * top_k, 0);
    for (ti, ids_t) in top_ids.chunks_exact(top_k).enumerate().take(nt) {
        for (rank, &eid) in ids_t.iter().enumerate() {
            if let Some(cur) = exp_cursors.get_mut(eid) {
                let flat_i = *cur;
                *cur = flat_i + 1;
                if let Some(dst) = exp_assigns_flat.get_mut(flat_i) {
                    *dst = ExpertAssign { token_idx: ti };
                }
                if let Some(s_dst) = slot_to_flat.get_mut(ti * top_k + rank) {
                    *s_dst = flat_i;
                }
            }
        }
    }

    (total_grp_toks, total_assigns)
}

fn quantize_latent_rows<B: Send>(
    latent_pack: &[f32],
    dst_all: &mut [B],
    (mg, ell, row_stride, workers): (usize, usize, usize, usize),
    quantize_row: fn(&[f32], &mut [B]),
) {
    if mg >= PARALLEL_Q8K_MIN_TOKENS && workers > 1 {
        let t_chunk = mg.div_ceil(workers).max(1);
        scoped_chunks_mut(dst_all, t_chunk * row_stride, |ci, dst_sub| {
            let t0 = ci * t_chunk;
            for (lt, dst) in dst_sub.chunks_exact_mut(row_stride).enumerate() {
                if let Some(src) = latent_pack.get((t0 + lt) * ell..(t0 + lt + 1) * ell) {
                    quantize_row(src, dst);
                }
            }
        });
    } else {
        for (src, dst) in latent_pack
            .chunks_exact(ell)
            .zip(dst_all.chunks_exact_mut(row_stride))
        {
            quantize_row(src, dst);
        }
    }
}

fn project_active_d_batch(
    inp: &MoeLayerInputs<'_>,
    staging: &mut StreamStagingBuffers,
    scratch: &mut MoeBatchScratch,
    (nt, total_grp_toks, super_stride, block_stride): (usize, usize, usize, usize),
) -> Result<()> {
    let width = inp.geom.n_embd;
    let ell = inp.exp_spec.latent_dim;
    let n_groups = inp.du_spec.num_groups;
    let x_bpr = width.div_euclid(Q8_BLOCK_ELEMS);
    let d_layer_off = inp.du_spec.checked_layer_d_offset(inp.exp_spec.layer)?;

    let tok_grp_slot = MoeBatchScratch::ensure_vec(&mut scratch.tok_grp_slot, nt * n_groups, 0);
    tok_grp_slot.fill(usize::MAX);

    let res_du = inp.backend.resident_du_bytes()?;
    if res_du.is_none() && !scratch.active_groups.is_empty() {
        inp.backend.read_du_groups_parallel(
            d_layer_off,
            inp.du_spec.d_group_bytes,
            &scratch.active_groups,
            &mut staging.d_group_buf,
        )?;
    }

    let x_q8_all = sub(&scratch.x_q8_all, 0, nt * x_bpr);
    let active_groups = &scratch.active_groups;
    let group_offsets = sub(&scratch.group_offsets, 0, n_groups);
    let group_counts = sub(&scratch.group_counts, 0, n_groups);
    let group_toks_flat = sub(&scratch.group_toks_flat, 0, total_grp_toks);
    let x_pack = &mut scratch.x_pack;
    let latent_pack_buf = &mut scratch.latent_pack;
    let group_super_flat = match inp.exp_spec.format {
        StrataExpertFormat::Q3kIq4Nl => MoeBatchScratch::ensure_vec(
            &mut scratch.group_super_flat,
            total_grp_toks * super_stride,
            BlockQ8_K::zeroed(),
        ),
        StrataExpertFormat::Nvfp4 => &mut [],
    };
    let group_block_flat = match inp.exp_spec.format {
        StrataExpertFormat::Nvfp4 => BatchProjectionScratch::ensure_q8_1(
            &mut scratch.group_block_flat,
            total_grp_toks * block_stride,
        ),
        StrataExpertFormat::Q3kIq4Nl => &mut [],
    };
    let d_bytes = inp.du_spec.d_group_bytes;
    let workers = strata_worker_count();

    for (staged_slot, &grp) in active_groups.iter().enumerate() {
        let base_row = copy_at(group_offsets, grp, 0);
        let mg = copy_at(group_counts, grp, 0);
        if mg == 0 {
            continue;
        }
        let toks = sub(group_toks_flat, base_row, mg);
        let is_contiguous_all =
            mg == nt && toks.iter().enumerate().all(|(local_i, &ti)| ti == local_i);
        let x_pack_slice: &[BlockQ8_1] = if is_contiguous_all {
            for ti in 0..nt {
                if let Some(slot) = tok_grp_slot.get_mut(ti * n_groups + grp) {
                    *slot = base_row + ti;
                }
            }
            x_q8_all
        } else {
            x_pack.clear();
            let needed = mg * x_bpr;
            if x_pack.capacity() < needed {
                x_pack.reserve(needed - x_pack.len());
            }
            for (local_i, &ti) in toks.iter().enumerate() {
                if let Some(slot) = tok_grp_slot.get_mut(ti * n_groups + grp) {
                    *slot = base_row + local_i;
                }
                if let Some(src) = x_q8_all.get(ti * x_bpr..(ti + 1) * x_bpr) {
                    x_pack.extend_from_slice(src);
                }
            }
            x_pack.as_slice()
        };
        let d_off = d_layer_off + (grp as u64) * (d_bytes as u64);
        let d_slice: &[u8] = if let Some(du_all) = res_du {
            let start = u64_to_usize(d_off);
            sub(du_all, start, d_bytes)
        } else {
            sub(&staging.d_group_buf, staged_slot * d_bytes, d_bytes)
        };
        let latent_pack = BatchProjectionScratch::ensure_f32(latent_pack_buf, mg * ell);
        if inp.du_spec.is_q4 {
            gemm_q4_0_q8_1(d_slice, width, ell, mg, x_pack_slice, latent_pack);
        } else {
            gemm_q8_0_q8_1(d_slice, width, ell, mg, x_pack_slice, latent_pack);
        }
        if let Some(inv_s) = inp.layer_inv_scale {
            for xl_t in latent_pack.chunks_exact_mut(ell) {
                for (val, &inv) in xl_t.iter_mut().zip(inv_s.iter()) {
                    *val *= inv;
                }
            }
        }
        match inp.exp_spec.format {
            StrataExpertFormat::Q3kIq4Nl => {
                let super_slice =
                    sub_mut(group_super_flat, base_row * super_stride, mg * super_stride);
                quantize_latent_rows(
                    latent_pack,
                    super_slice,
                    (mg, ell, super_stride, workers),
                    quantize_row_q8_k_fast,
                );
            }
            StrataExpertFormat::Nvfp4 => {
                let block_slice =
                    sub_mut(group_block_flat, base_row * block_stride, mg * block_stride);
                quantize_latent_rows(
                    latent_pack,
                    block_slice,
                    (mg, ell, block_stride, workers),
                    quantize_row_q8_1,
                );
            }
        }
    }

    Ok(())
}

fn project_pooled_u_batch(
    inp: &MoeLayerInputs<'_>,
    staging: &mut StreamStagingBuffers,
    scratch: &mut MoeBatchScratch,
    (nt, top_k, n_groups, total_grp_toks, total_assigns): (usize, usize, usize, usize, usize),
    (ell, width, block_stride): (usize, usize, usize),
    out_all: &mut [f32],
) -> Result<()> {
    let layer = inp.exp_spec.layer;
    let active_groups = &scratch.active_groups;
    let group_offsets = sub(&scratch.group_offsets, 0, n_groups);
    let group_counts = sub(&scratch.group_counts, 0, n_groups);
    let group_toks_flat = sub(&scratch.group_toks_flat, 0, total_grp_toks);
    let slot_to_flat = sub(&scratch.slot_to_flat, 0, nt * top_k);
    let top_ids = sub(&scratch.top_ids, 0, nt * top_k);
    let top_weights = sub(&scratch.top_weights, 0, nt * top_k);
    let flat_yl = sub(&scratch.flat_yl, 0, total_assigns * ell);

    out_all.fill(0.0);
    let u_layer_off = inp.du_spec.checked_layer_u_offset(layer)?;
    let u_bytes = inp.du_spec.u_group_bytes;
    let res_du = inp.backend.resident_du_bytes()?;
    if res_du.is_none() && !active_groups.is_empty() {
        inp.backend.read_du_groups_parallel(
            u_layer_off,
            u_bytes,
            active_groups,
            &mut staging.u_group_buf,
        )?;
    }
    let pooled_one = BatchProjectionScratch::ensure_f32(&mut scratch.pooled_one, ell);
    for (staged_slot, &grp) in active_groups.iter().enumerate() {
        let base_row = copy_at(group_offsets, grp, 0);
        let mg = copy_at(group_counts, grp, 0);
        if mg == 0 {
            continue;
        }
        let toks = sub(group_toks_flat, base_row, mg);
        let yl_pack_q8 =
            BatchProjectionScratch::ensure_q8_1(&mut scratch.yl_pack_q8, mg * block_stride);
        for (&ti, q8_dst) in toks.iter().zip(yl_pack_q8.chunks_exact_mut(block_stride)) {
            pooled_one.fill(0.0);
            for rank in 0..top_k {
                let eid = copy_at(top_ids, ti * top_k + rank, 0);
                if usize::from(copy_at(inp.layer_labels, eid, 0)) == grp {
                    let wi = copy_at(top_weights, ti * top_k + rank, 0.0);
                    let flat_i = copy_at(slot_to_flat, ti * top_k + rank, 0);
                    if let Some(src) = flat_yl.get(flat_i * ell..(flat_i + 1) * ell) {
                        for (dst, &sv) in pooled_one.iter_mut().zip(src.iter()) {
                            *dst = wi.mul_add(sv, *dst);
                        }
                    }
                }
            }
            quantize_row_q8_1(pooled_one, q8_dst);
        }
        let u_off = u_layer_off + (grp as u64) * (u_bytes as u64);
        let u_slice: &[u8] = if let Some(du_all) = res_du {
            let start = u64_to_usize(u_off);
            sub(du_all, start, u_bytes)
        } else {
            sub(&staging.u_group_buf, staged_slot * u_bytes, u_bytes)
        };
        let u_out = BatchProjectionScratch::ensure_f32(&mut scratch.u_out, mg * width);
        if inp.du_spec.is_q4 {
            gemm_q4_0_q8_1(u_slice, ell, width, mg, yl_pack_q8, u_out);
        } else {
            gemm_q8_0_q8_1(u_slice, ell, width, mg, yl_pack_q8, u_out);
        }
        for (&ti, u_tok) in toks.iter().zip(u_out.chunks_exact(width)) {
            if let Some(dst_tok) = out_all.get_mut(ti * width..(ti + 1) * width) {
                for (dst, &uv) in dst_tok.iter_mut().zip(u_tok.iter()) {
                    *dst += uv;
                }
            }
        }
    }
    Ok(())
}

fn add_shared_expert_batch(
    x_all: &[f32],
    inp: &MoeLayerInputs<'_>,
    pending_gpu_sh: Option<InFlightSharedExpertGpu<'_>>,
    scratch: &mut MoeBatchScratch,
    (width, sh_ff, nt, x_bpr): (usize, usize, usize, usize),
    out_all: &mut [f32],
) -> Result<()> {
    let x_q8_all = sub(&scratch.x_q8_all, 0, nt * x_bpr);
    let sh_out = BatchProjectionScratch::ensure_f32(&mut scratch.sh_out, nt * width);
    let cpu_start = usize::from(pending_gpu_sh.is_some());
    let cpu_nt = nt.saturating_sub(cpu_start);
    if cpu_nt > 0 {
        let x_cpu = sub(x_all, cpu_start * width, cpu_nt * width);
        let x_q8_cpu = sub(x_q8_all, cpu_start * x_bpr, cpu_nt * x_bpr);
        let sh_gate = BatchProjectionScratch::ensure_f32(&mut scratch.sh_gate, cpu_nt * sh_ff);
        let sh_up = BatchProjectionScratch::ensure_f32(&mut scratch.sh_up, cpu_nt * sh_ff);
        let run_shared_in = |ggml_type: u32, w: &[u8], out: &mut [f32]| -> Result<()> {
            if cpu_nt == 1 {
                dispatch_linear_gemv(ggml_type, w, width, sh_ff, x_cpu, x_q8_cpu, out)
            } else {
                dispatch_linear_gemm(
                    ggml_type,
                    w,
                    LinearGemmShape {
                        in_cols: width,
                        out_rows: sh_ff,
                        batch: cpu_nt,
                    },
                    x_cpu,
                    x_q8_cpu,
                    out,
                )
            }
        };
        run_shared_in(
            inp.moe_w.shared_gate.ggml_type,
            inp.moe_w.shared_gate.slice(inp.layer_buf),
            sh_gate,
        )?;
        run_shared_in(
            inp.moe_w.shared_up.ggml_type,
            inp.moe_w.shared_up.slice(inp.layer_buf),
            sh_up,
        )?;
        for (gv, &uv) in sh_gate.iter_mut().zip(sh_up.iter()) {
            *gv = silu_f32(*gv) * uv;
        }
        let dst_cpu = sub_mut(sh_out, cpu_start * width, cpu_nt * width);
        dispatch_linear_gemm_f32(
            inp.moe_w.shared_down.ggml_type,
            inp.moe_w.shared_down.slice(inp.layer_buf),
            LinearGemmShape {
                in_cols: sh_ff,
                out_rows: width,
                batch: cpu_nt,
            },
            sh_gate,
            dst_cpu,
        )?;
    }
    if let Some(in_flight) = pending_gpu_sh {
        in_flight.finish(sub_mut(sh_out, 0, width))?;
    }
    let gate_inp_bytes = inp.moe_w.shared_gate_inp.slice(inp.layer_buf);
    for ((dst_tok, sh_tok), x_tok) in out_all
        .chunks_exact_mut(width)
        .zip(sh_out.chunks_exact(width))
        .zip(x_all.chunks_exact(width))
        .take(nt)
    {
        let scale = sigmoid_f32(dot_bf16_row_f32(gate_inp_bytes, x_tok));
        for (dst, &sv) in dst_tok.iter_mut().zip(sh_tok.iter()) {
            *dst = scale.mul_add(sv, *dst);
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct BucketedExpertInputs<'a> {
    layer_labels: &'a [u8],
    n_groups: usize,
    active_eids: &'a [usize],
    exp_offsets: &'a [usize],
    exp_counts: &'a [usize],
    exp_assigns_flat: &'a [ExpertAssign],
    tok_grp_slot: &'a [usize],
    group_super_flat: &'a [BlockQ8_K],
    group_block_flat: &'a [BlockQ8_1],
}

#[derive(Clone, Copy)]
struct BucketedExpertDims {
    ff: usize,
    ell: usize,
    super_stride: usize,
    block_stride: usize,
}

struct BucketedExpertWorkspace<'a> {
    flat_yl: &'a mut [f32],
    exp_mid_all: &'a mut [f32],
    exp_mid_q8: &'a mut [BlockQ8_1],
    sorted_eids: &'a mut Vec<usize>,
}

struct ExpertBucketCtx<'a> {
    spec: &'a StrataLayerExpertSpec,
    n_groups: usize,
    tok_grp_slot: &'a [usize],
    group_super_flat: &'a [BlockQ8_K],
    group_block_flat: &'a [BlockQ8_1],
    ff: usize,
    ell: usize,
    super_stride: usize,
    block_stride: usize,
    ff_q8: usize,
}

struct ExpertWorkSlot<'a> {
    eid: usize,
    bucket: &'a [ExpertAssign],
    yl_dst: &'a mut [f32],
    mid_buf: &'a mut [f32],
    mid_q8: &'a mut [BlockQ8_1],
    err: Option<Error>,
}

impl ExpertWorkSlot<'_> {
    const fn empty() -> Self {
        Self {
            eid: 0,
            bucket: &[],
            yl_dst: &mut [],
            mid_buf: &mut [],
            mid_q8: &mut [],
            err: None,
        }
    }
}

fn fill_expert_x_ptrs<'a>(
    dst: &mut [&'a [BlockQ8_K]],
    bucket: &[ExpertAssign],
    tok_grp_slot: &[usize],
    group_super_flat: &'a [BlockQ8_K],
    (n_groups, grp, super_stride): (usize, usize, usize),
) {
    for (slot, &ExpertAssign { token_idx }) in dst.iter_mut().zip(bucket.iter()) {
        let abs_row = copy_at(tok_grp_slot, token_idx * n_groups + grp, 0);
        if let Some(super_a) =
            group_super_flat.get(abs_row * super_stride..(abs_row + 1) * super_stride)
        {
            *slot = super_a;
        }
    }
}

fn eval_one_expert_bucket(
    ctx: &ExpertBucketCtx<'_>,
    blob: &[u8],
    grp: usize,
    bucket: &[ExpertAssign],
    (yl_dst, mid_buf, mid_q8): (&mut [f32], &mut [f32], &mut [BlockQ8_1]),
) -> Result<()> {
    let ExpertBucketCtx {
        spec,
        n_groups,
        tok_grp_slot,
        group_super_flat,
        group_block_flat,
        ff,
        ell,
        super_stride,
        block_stride,
        ff_q8,
    } = *ctx;
    let count = bucket.len();
    if spec.format == StrataExpertFormat::Q3kIq4Nl && count >= 2 {
        let gate_bytes = sub(blob, 0, spec.up_offset);
        let up_bytes = sub(blob, spec.up_offset, spec.down_offset - spec.up_offset);
        let down_bytes = sub(blob, spec.down_offset, ell * spec.down_row_bytes);
        if count <= STACK_EXPERT_BUCKET_CAP {
            let mut x_ptrs_stack: [&[BlockQ8_K]; STACK_EXPERT_BUCKET_CAP] =
                [&[]; STACK_EXPERT_BUCKET_CAP];
            let x_ptrs = sub_mut(&mut x_ptrs_stack, 0, count);
            fill_expert_x_ptrs(
                x_ptrs,
                bucket,
                tok_grp_slot,
                group_super_flat,
                (n_groups, grp, super_stride),
            );
            q3_k_gate_up_swiglu_multi_q8_k(
                gate_bytes,
                up_bytes,
                spec.gu_row_bytes,
                x_ptrs,
                ff,
                mid_buf,
            );
        } else {
            let mut x_ptrs: Vec<&[BlockQ8_K]> = vec![&[]; count];
            fill_expert_x_ptrs(
                &mut x_ptrs,
                bucket,
                tok_grp_slot,
                group_super_flat,
                (n_groups, grp, super_stride),
            );
            q3_k_gate_up_swiglu_multi_q8_k(
                gate_bytes,
                up_bytes,
                spec.gu_row_bytes,
                &x_ptrs,
                ff,
                mid_buf,
            );
        }
        for (src, dst) in mid_buf
            .chunks_exact(ff)
            .zip(mid_q8.chunks_exact_mut(ff_q8))
            .take(count)
        {
            quantize_row_q8_1(src, dst);
        }
        iq4_nl_down_multi_q8_1(down_bytes, spec.down_row_bytes, mid_q8, count, ell, yl_dst);
        return Ok(());
    }

    let hidden_buf = sub_mut(mid_buf, 0, ff);
    let act_q8 = sub_mut(mid_q8, 0, ff_q8);
    for (&ExpertAssign { token_idx }, out_one) in bucket.iter().zip(yl_dst.chunks_exact_mut(ell)) {
        let abs_row = copy_at(tok_grp_slot, token_idx * n_groups + grp, 0);
        let super_a =
            match group_super_flat.get(abs_row * super_stride..(abs_row + 1) * super_stride) {
                Some(slice) => slice,
                None => &[],
            };
        let block_a =
            match group_block_flat.get(abs_row * block_stride..(abs_row + 1) * block_stride) {
                Some(slice) => slice,
                None => &[],
            };
        run_single_latent_expert(
            spec,
            blob,
            ExpertLatentAct {
                super_blocks: super_a,
                q8_blocks: block_a,
            },
            hidden_buf,
            act_q8,
            out_one,
        )?;
    }
    Ok(())
}

fn eval_slot_with_blob(
    bucket_ctx: &ExpertBucketCtx<'_>,
    labels: &[u8],
    blob: &[u8],
    slot: &mut ExpertWorkSlot<'_>,
) {
    let grp = usize::from(copy_at(labels, slot.eid, 0));
    if let Err(err) = eval_one_expert_bucket(
        bucket_ctx,
        blob,
        grp,
        slot.bucket,
        (slot.yl_dst, slot.mid_buf, slot.mid_q8),
    ) {
        slot.err = Some(err);
    }
}

fn dispatch_expert_work_slots(
    spec: &StrataLayerExpertSpec,
    backend: &StrataWeightBackend,
    staging: &mut StreamStagingBuffers,
    bucket_ctx: &ExpertBucketCtx<'_>,
    labels: &[u8],
    sorted_eids: &mut Vec<usize>,
    slots: &mut [ExpertWorkSlot<'_>],
) -> Result<()> {
    let blob_bytes = spec.blob_bytes;
    if let Some(exp_all) = backend.resident_experts_bytes()? {
        // Sort descending by bucket length so heaviest experts start first with `chunk = 1` stealing!
        slots.sort_unstable_by_key(|a| std::cmp::Reverse(a.yl_dst.len()));
        let layer_base = u64_to_usize(spec.layer_offset);
        scoped_chunks_mut(slots, 1, |_ci, slot_slice| {
            let Some(slot) = slot_slice.first_mut() else {
                return;
            };
            let off = layer_base + slot.eid * blob_bytes;
            if let Some(blob) = exp_all.get(off..off + blob_bytes) {
                eval_slot_with_blob(bucket_ctx, labels, blob, slot);
            }
        });
    } else {
        let max_staged = staging.experts_buf.len().div_euclid(blob_bytes).max(1);
        for batch in slots.chunks_mut(max_staged) {
            sorted_eids.clear();
            sorted_eids.extend(batch.iter().map(|slot| slot.eid));
            backend.read_experts_sorted(
                spec.layer_offset,
                blob_bytes,
                sorted_eids,
                &mut staging.experts_buf,
            )?;
            let staged_ref: &[u8] = &staging.experts_buf;
            scoped_chunks_mut(batch, 1, |bi, slot_slice| {
                let Some(slot) = slot_slice.first_mut() else {
                    return;
                };
                if let Some(blob) = staged_ref.get(bi * blob_bytes..(bi + 1) * blob_bytes) {
                    eval_slot_with_blob(bucket_ctx, labels, blob, slot);
                }
            });
        }
    }

    for slot in slots.iter_mut() {
        if let Some(err) = slot.err.take() {
            return Err(err);
        }
    }
    Ok(())
}

fn fill_work_slots<'a>(
    dst_slots: &mut [ExpertWorkSlot<'a>],
    active_eids: &[usize],
    (exp_offsets, exp_counts, exp_assigns_flat): (&[usize], &[usize], &'a [ExpertAssign]),
    (mut rem_yl, mut rem_mid, mut rem_q8): (&'a mut [f32], &'a mut [f32], &'a mut [BlockQ8_1]),
    (ell, ff, ff_q8): (usize, usize, usize),
) {
    for (slot, &eid) in dst_slots.iter_mut().zip(active_eids.iter()) {
        let off = copy_at(exp_offsets, eid, 0);
        let count = copy_at(exp_counts, eid, 0);
        let bucket = sub(exp_assigns_flat, off, count);
        let (yl_head, yl_tail) = rem_yl.split_at_mut(count * ell);
        let (mid_head, mid_tail) = rem_mid.split_at_mut(count * ff);
        let (q8_head, q8_tail) = rem_q8.split_at_mut(count * ff_q8);
        *slot = ExpertWorkSlot {
            eid,
            bucket,
            yl_dst: yl_head,
            mid_buf: mid_head,
            mid_q8: q8_head,
            err: None,
        };
        rem_yl = yl_tail;
        rem_mid = mid_tail;
        rem_q8 = q8_tail;
    }
}

fn eval_bucketed_experts(
    spec: &StrataLayerExpertSpec,
    backend: &StrataWeightBackend,
    staging: &mut StreamStagingBuffers,
    inputs: BucketedExpertInputs<'_>,
    dims: BucketedExpertDims,
    ws: &mut BucketedExpertWorkspace<'_>,
) -> Result<()> {
    let BucketedExpertInputs {
        layer_labels: labels,
        n_groups,
        active_eids,
        exp_offsets,
        exp_counts,
        exp_assigns_flat,
        tok_grp_slot,
        group_super_flat,
        group_block_flat,
    } = inputs;
    let BucketedExpertDims {
        ff,
        ell,
        super_stride,
        block_stride,
    } = dims;
    let ff_q8 = ff.div_euclid(Q8_BLOCK_ELEMS);
    let bucket_ctx = ExpertBucketCtx {
        spec,
        n_groups,
        tok_grp_slot,
        group_super_flat,
        group_block_flat,
        ff,
        ell,
        super_stride,
        block_stride,
        ff_q8,
    };

    if active_eids.len() <= STACK_ACTIVE_EXPERT_SLOTS {
        let mut stack_slots: [ExpertWorkSlot<'_>; STACK_ACTIVE_EXPERT_SLOTS] =
            std::array::from_fn(|_slot_idx| ExpertWorkSlot::empty());
        let active_slots = sub_mut(&mut stack_slots, 0, active_eids.len());
        fill_work_slots(
            active_slots,
            active_eids,
            (exp_offsets, exp_counts, exp_assigns_flat),
            (ws.flat_yl, ws.exp_mid_all, ws.exp_mid_q8),
            (ell, ff, ff_q8),
        );
        return dispatch_expert_work_slots(
            spec,
            backend,
            staging,
            &bucket_ctx,
            labels,
            ws.sorted_eids,
            active_slots,
        );
    }

    let mut heap_slots: Vec<ExpertWorkSlot<'_>> = (0..active_eids.len())
        .map(|_slot_idx| ExpertWorkSlot::empty())
        .collect();
    fill_work_slots(
        &mut heap_slots,
        active_eids,
        (exp_offsets, exp_counts, exp_assigns_flat),
        (ws.flat_yl, ws.exp_mid_all, ws.exp_mid_q8),
        (ell, ff, ff_q8),
    );
    dispatch_expert_work_slots(
        spec,
        backend,
        staging,
        &bucket_ctx,
        labels,
        ws.sorted_eids,
        &mut heap_slots,
    )
}
