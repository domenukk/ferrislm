//! Single-barrier parallel routed expert dispatcher (`L195.C`).
//!
//! Collapses the two per-layer thread-pool barriers (`gate+up` barrier + serial `Q8_1` quantize +
//! `down` barrier) into a single barrier across both low-core (`top_k >= workers`) and high-core
//! (`workers > top_k`) hosts using 100% safe Rust and zero per-layer heap allocations for
//! `top_k <= 16`.

use std::sync::{
    Mutex, RwLock,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use flm_common::{
    Result,
    parallel_scoped::{broadcast_all_threads, scoped_chunks_mut},
};
use flm_quant::{
    k_quants::BlockQ8_K,
    q8_act::{BlockQ8_1, quantize_row_q8_1},
    strata::{
        Nvfp4ExpertTail, iq4_nl_down_rows_q8_1, nvfp4_down_rows_q8_1,
        nvfp4_gate_up_swiglu_rows_q8_1, parse_nvfp4_expert_tail, q3_k_gate_up_swiglu_rows_q8_k,
        strata_worker_count,
    },
};
use flm_simd::Q8_BLOCK_ELEMS;

use super::{
    super::{
        config::{StrataExpertFormat, StrataLayerExpertSpec},
        num::{copy_at, sub, sub_mut},
    },
    ExpertLatentAct, LatentQuantStrides, run_single_latent_expert,
};

/// Minimum rows per parallel expert sub-strip (`8`).
const MIN_EXPERT_STRIP_ROWS: usize = 8;
/// Stack-allocated `gate+up` strip capacity (`64` rows = `2` `BlockQ8_1` blocks).
const GU_STACK_STRIP_ROWS: usize = 64;
/// `BlockQ8_1` blocks per [`GU_STACK_STRIP_ROWS`] (`2`).
const GU_STACK_STRIP_BLOCKS: usize = GU_STACK_STRIP_ROWS.div_euclid(Q8_BLOCK_ELEMS);
/// Spin iterations before yielding to OS scheduler while waiting for a peer worker's `gu` strip.
const SPIN_BEFORE_YIELD: usize = 1024;
/// Maximum stack-bounded active experts per token without heap fallback (`16`; `Edge0-120B`/`145B` use `10`).
const MAX_STACK_ACTIVE_EXPERTS: usize = 16;
/// Maximum stack-bounded `down` sub-strip output slots without heap fallback (`256`, `<= 12 KiB` across all targets).
const MAX_STACK_DN_SLOTS: usize = 256;

#[derive(Clone, Copy)]
pub(super) struct GroupQuantActs<'a> {
    pub(super) super_all: &'a [BlockQ8_K],
    pub(super) block_all: &'a [BlockQ8_1],
    pub(super) strides: LatentQuantStrides,
}

pub(super) struct ExpertEvalScratch<'a> {
    pub(super) mid: &'a mut [f32],
    pub(super) mid_q8: &'a mut [BlockQ8_1],
    pub(super) yl: &'a mut [f32],
}

struct SingleExpertTask<'a> {
    rank: usize,
    mid_buf: &'a mut [f32],
    quant_buf: &'a mut [BlockQ8_1],
    out_yl: &'a mut [f32],
}

struct SharedExpertDispatchCtx<'a> {
    spec: &'a StrataLayerExpertSpec,
    top_ids: &'a [usize],
    labels: &'a [u8],
    acts: GroupQuantActs<'a>,
    nvfp4_tails: &'a [Nvfp4ExpertTail],
}

struct SubStripedState<'a, 's> {
    gu_strip_rows: usize,
    gu_strips_per_exp: usize,
    total_gu_items: usize,
    dn_strip_rows: usize,
    dn_strips_per_exp: usize,
    rem_gu: &'a [AtomicUsize],
    gu_q8_locks: &'a [RwLock<&'s mut [BlockQ8_1]>],
    ready_gu: &'a [AtomicBool],
    next_dn_rank: &'a [AtomicUsize],
    dn_slots: &'a [Mutex<Option<&'s mut [f32]>>],
    total_dn_items: usize,
}

pub(super) fn eval_experts_parallel<'b, F>(
    spec: &StrataLayerExpertSpec,
    top_ids: &[usize],
    labels: &[u8],
    blob_for: F,
    acts: GroupQuantActs<'_>,
    scratch: ExpertEvalScratch<'_>,
) -> Result<()>
where
    F: Fn(usize, usize) -> &'b [u8] + Sync,
{
    let top_k = top_ids.len();
    if top_k == 0 {
        return Ok(());
    }
    let ff = spec.expert_ff;
    let ff_bpr = ff.div_euclid(Q8_BLOCK_ELEMS);
    let ell = spec.latent_dim;
    let workers = strata_worker_count();

    if workers <= 1 {
        let LatentQuantStrides {
            super_stride,
            block_stride,
        } = acts.strides;
        for (rank, (((&eid, mid_buf), quant_buf), out_yl)) in top_ids
            .iter()
            .zip(scratch.mid.chunks_exact_mut(ff))
            .zip(scratch.mid_q8.chunks_exact_mut(ff_bpr))
            .zip(scratch.yl.chunks_exact_mut(ell))
            .enumerate()
        {
            let grp = usize::from(copy_at(labels, eid, 0));
            run_single_latent_expert(
                spec,
                blob_for(rank, eid),
                ExpertLatentAct {
                    super_blocks: sub(acts.super_all, grp * super_stride, super_stride),
                    q8_blocks: sub(acts.block_all, grp * block_stride, block_stride),
                },
                mid_buf,
                quant_buf,
                out_yl,
            )?;
        }
        return Ok(());
    }

    let dn_end = spec.down_offset + ell * spec.down_row_bytes;
    let mut stack_tails = [Nvfp4ExpertTail {
        s_gate: 0.0,
        s_up: 0.0,
        s_down: 0.0,
    }; MAX_STACK_ACTIVE_EXPERTS];
    let mut heap_tails: Vec<Nvfp4ExpertTail> = Vec::new();
    let nvfp4_tails: &[Nvfp4ExpertTail] = if spec.format == StrataExpertFormat::Nvfp4 {
        let tail_off = spec.tail_offset.unwrap_or(dn_end);
        if top_k <= MAX_STACK_ACTIVE_EXPERTS {
            for (dst, (rank, &eid)) in stack_tails.iter_mut().zip(top_ids.iter().enumerate()) {
                let blob = blob_for(rank, eid);
                *dst = parse_nvfp4_expert_tail(blob.get(tail_off..).unwrap_or(&[]))?;
            }
            stack_tails.get(..top_k).unwrap_or(&[])
        } else {
            heap_tails.reserve_exact(top_k);
            for (rank, &eid) in top_ids.iter().enumerate() {
                let blob = blob_for(rank, eid);
                heap_tails.push(parse_nvfp4_expert_tail(
                    blob.get(tail_off..).unwrap_or(&[]),
                )?);
            }
            &heap_tails
        }
    } else {
        &[]
    };

    let ctx = SharedExpertDispatchCtx {
        spec,
        top_ids,
        labels,
        acts,
        nvfp4_tails,
    };

    if top_k >= workers || !ff.is_multiple_of(Q8_BLOCK_ELEMS) {
        eval_experts_per_rank(&ctx, &blob_for, scratch);
        return Ok(());
    }

    eval_experts_sub_striped(&ctx, &blob_for, workers, scratch.mid_q8, scratch.yl);
    Ok(())
}

fn run_per_rank_tasks<'b, F>(
    ctx: &SharedExpertDispatchCtx<'_>,
    blob_for: &F,
    exp_tasks: &mut [SingleExpertTask<'_>],
) where
    F: Fn(usize, usize) -> &'b [u8] + Sync,
{
    let spec = ctx.spec;
    let ff = spec.expert_ff;
    let ell = spec.latent_dim;
    let LatentQuantStrides {
        super_stride,
        block_stride,
    } = ctx.acts.strides;

    scoped_chunks_mut(exp_tasks, 1, |_ci, slot| {
        let Some(task) = slot.first_mut() else {
            return;
        };
        let rank = task.rank;
        let eid = copy_at(ctx.top_ids, rank, 0);
        let grp = usize::from(copy_at(ctx.labels, eid, 0));
        let blob = blob_for(rank, eid);
        let g_sub = sub(blob, 0, ff * spec.gu_row_bytes);
        let u_sub = sub(blob, spec.up_offset, ff * spec.gu_row_bytes);
        let d_sub = sub(blob, spec.down_offset, ell * spec.down_row_bytes);
        match spec.format {
            StrataExpertFormat::Q3kIq4Nl => {
                q3_k_gate_up_swiglu_rows_q8_k(
                    g_sub,
                    u_sub,
                    spec.gu_row_bytes,
                    sub(ctx.acts.super_all, grp * super_stride, super_stride),
                    task.mid_buf,
                );
                quantize_row_q8_1(task.mid_buf, task.quant_buf);
                iq4_nl_down_rows_q8_1(d_sub, spec.down_row_bytes, task.quant_buf, task.out_yl);
            }
            StrataExpertFormat::Nvfp4 => {
                if let Some(&tail) = ctx.nvfp4_tails.get(rank) {
                    nvfp4_gate_up_swiglu_rows_q8_1(
                        g_sub,
                        u_sub,
                        spec.gu_row_bytes,
                        sub(ctx.acts.block_all, grp * block_stride, block_stride),
                        tail.s_gate,
                        tail.s_up,
                        task.mid_buf,
                    );
                    quantize_row_q8_1(task.mid_buf, task.quant_buf);
                    nvfp4_down_rows_q8_1(
                        d_sub,
                        spec.down_row_bytes,
                        task.quant_buf,
                        tail.s_down,
                        task.out_yl,
                    );
                }
            }
        }
    });
}

fn eval_experts_per_rank<'b, F>(
    ctx: &SharedExpertDispatchCtx<'_>,
    blob_for: &F,
    scratch: ExpertEvalScratch<'_>,
) where
    F: Fn(usize, usize) -> &'b [u8] + Sync,
{
    let spec = ctx.spec;
    let ff = spec.expert_ff;
    let ff_bpr = ff.div_euclid(Q8_BLOCK_ELEMS);
    let ell = spec.latent_dim;
    let top_k = ctx.top_ids.len();
    let ExpertEvalScratch { mid, mid_q8, yl } = scratch;

    if top_k <= MAX_STACK_ACTIVE_EXPERTS {
        let mut stack_tasks: [SingleExpertTask<'_>; MAX_STACK_ACTIVE_EXPERTS] =
            std::array::from_fn(|rank| SingleExpertTask {
                rank,
                mid_buf: &mut [],
                quant_buf: &mut [],
                out_yl: &mut [],
            });
        let mut count = 0usize;
        for (dst, (rank, ((mid_buf, quant_buf), out_yl))) in stack_tasks.iter_mut().zip(
            mid.chunks_exact_mut(ff)
                .zip(mid_q8.chunks_exact_mut(ff_bpr))
                .zip(yl.chunks_exact_mut(ell))
                .enumerate()
                .take(top_k),
        ) {
            *dst = SingleExpertTask {
                rank,
                mid_buf,
                quant_buf,
                out_yl,
            };
            count += 1;
        }
        if let Some(active_slice) = stack_tasks.get_mut(..count) {
            run_per_rank_tasks(ctx, blob_for, active_slice);
        }
        return;
    }

    let mut exp_tasks: Vec<SingleExpertTask<'_>> = Vec::with_capacity(top_k);
    for (rank, ((mid_buf, quant_buf), out_yl)) in mid
        .chunks_exact_mut(ff)
        .zip(mid_q8.chunks_exact_mut(ff_bpr))
        .zip(yl.chunks_exact_mut(ell))
        .enumerate()
        .take(top_k)
    {
        exp_tasks.push(SingleExpertTask {
            rank,
            mid_buf,
            quant_buf,
            out_yl,
        });
    }
    run_per_rank_tasks(ctx, blob_for, &mut exp_tasks);
}

fn eval_gu_strip<'b, F>(
    ctx: &SharedExpertDispatchCtx<'_>,
    blob_for: &F,
    rank: usize,
    row_in_exp: usize,
    dst_f32: &mut [f32],
    q8_sub: &mut [BlockQ8_1],
) where
    F: Fn(usize, usize) -> &'b [u8] + Sync,
{
    let spec = ctx.spec;
    let take = dst_f32.len();
    let eid = copy_at(ctx.top_ids, rank, 0);
    let grp = usize::from(copy_at(ctx.labels, eid, 0));
    let blob = blob_for(rank, eid);
    let g_lo = row_in_exp * spec.gu_row_bytes;
    let span_b = take * spec.gu_row_bytes;
    let LatentQuantStrides {
        super_stride,
        block_stride,
    } = ctx.acts.strides;
    match spec.format {
        StrataExpertFormat::Q3kIq4Nl => {
            q3_k_gate_up_swiglu_rows_q8_k(
                sub(blob, g_lo, span_b),
                sub(blob, spec.up_offset + g_lo, span_b),
                spec.gu_row_bytes,
                sub(ctx.acts.super_all, grp * super_stride, super_stride),
                dst_f32,
            );
        }
        StrataExpertFormat::Nvfp4 => {
            if let Some(&tail) = ctx.nvfp4_tails.get(rank) {
                nvfp4_gate_up_swiglu_rows_q8_1(
                    sub(blob, g_lo, span_b),
                    sub(blob, spec.up_offset + g_lo, span_b),
                    spec.gu_row_bytes,
                    sub(ctx.acts.block_all, grp * block_stride, block_stride),
                    tail.s_gate,
                    tail.s_up,
                    dst_f32,
                );
            }
        }
    }
    quantize_row_q8_1(dst_f32, q8_sub);
}

fn eval_dn_strip<'b, F>(
    ctx: &SharedExpertDispatchCtx<'_>,
    blob_for: &F,
    rank: usize,
    row_in_exp: usize,
    h_act: &[BlockQ8_1],
    dst_sub: &mut [f32],
) where
    F: Fn(usize, usize) -> &'b [u8] + Sync,
{
    let spec = ctx.spec;
    let take = dst_sub.len();
    let eid = copy_at(ctx.top_ids, rank, 0);
    let blob = blob_for(rank, eid);
    let d_lo = spec.down_offset + row_in_exp * spec.down_row_bytes;
    let dn_sub = sub(blob, d_lo, take * spec.down_row_bytes);
    match spec.format {
        StrataExpertFormat::Q3kIq4Nl => {
            iq4_nl_down_rows_q8_1(dn_sub, spec.down_row_bytes, h_act, dst_sub);
        }
        StrataExpertFormat::Nvfp4 => {
            if let Some(&tail) = ctx.nvfp4_tails.get(rank) {
                nvfp4_down_rows_q8_1(dn_sub, spec.down_row_bytes, h_act, tail.s_down, dst_sub);
            }
        }
    }
}

fn run_sub_striped_pool<'b, F>(
    ctx: &SharedExpertDispatchCtx<'_>,
    blob_for: &F,
    state: &SubStripedState<'_, '_>,
) where
    F: Fn(usize, usize) -> &'b [u8] + Sync,
{
    let ff = ctx.spec.expert_ff;
    let next_gu_item = AtomicUsize::new(0);
    let rem_dn_total = AtomicUsize::new(state.total_dn_items);

    let ran_pool = broadcast_all_threads(&|| {
        let mut mid_stack = [0.0f32; GU_STACK_STRIP_ROWS];
        let mut q8_stack = [BlockQ8_1::zeroed(); GU_STACK_STRIP_BLOCKS];
        loop {
            let gu_item = next_gu_item.fetch_add(1, Ordering::Relaxed);
            if gu_item >= state.total_gu_items {
                break;
            }
            let rank = gu_item.div_euclid(state.gu_strips_per_exp);
            let strip_idx = gu_item % state.gu_strips_per_exp;
            let row_in_exp = strip_idx * state.gu_strip_rows;
            let take = (ff - row_in_exp).min(state.gu_strip_rows);
            let b_off = row_in_exp.div_euclid(Q8_BLOCK_ELEMS);
            let b_take = take.div_euclid(Q8_BLOCK_ELEMS);
            let dst_f32 = sub_mut(&mut mid_stack, 0, take);
            let q8_sub = sub_mut(&mut q8_stack, 0, b_take);
            eval_gu_strip(ctx, blob_for, rank, row_in_exp, dst_f32, q8_sub);
            if let Some(q8_lock) = state.gu_q8_locks.get(rank) {
                let mut guard = match q8_lock.write() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                sub_mut(&mut guard, b_off, b_take).copy_from_slice(q8_sub);
                drop(guard);
            }
            if let Some(rem) = state.rem_gu.get(rank)
                && rem.fetch_sub(1, Ordering::AcqRel) == 1
                && let Some(ready_flag) = state.ready_gu.get(rank)
            {
                ready_flag.store(true, Ordering::Release);
            }
        }

        let mut spin_iters = 0usize;
        while rem_dn_total.load(Ordering::Acquire) > 0 {
            let mut did_work = false;
            for (rank, ((ready_flag, q8_lock), next_dn)) in state
                .ready_gu
                .iter()
                .zip(state.gu_q8_locks.iter())
                .zip(state.next_dn_rank.iter())
                .enumerate()
            {
                if !ready_flag.load(Ordering::Acquire)
                    || next_dn.load(Ordering::Relaxed) >= state.dn_strips_per_exp
                {
                    continue;
                }
                let read_guard = match q8_lock.read() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                loop {
                    let s_idx = next_dn.fetch_add(1, Ordering::Relaxed);
                    if s_idx >= state.dn_strips_per_exp {
                        break;
                    }
                    did_work = true;
                    let slot_opt = state
                        .dn_slots
                        .get(rank * state.dn_strips_per_exp + s_idx)
                        .and_then(|mtx| match mtx.lock() {
                            Ok(mut g) => g.take(),
                            Err(p) => p.into_inner().take(),
                        });
                    if let Some(dst_sub) = slot_opt {
                        eval_dn_strip(
                            ctx,
                            blob_for,
                            rank,
                            s_idx * state.dn_strip_rows,
                            &read_guard,
                            dst_sub,
                        );
                    }
                    rem_dn_total.fetch_sub(1, Ordering::AcqRel);
                }
                drop(read_guard);
            }
            if did_work {
                spin_iters = 0;
            } else {
                spin_iters = spin_iters.wrapping_add(1);
                if spin_iters.is_multiple_of(SPIN_BEFORE_YIELD) {
                    std::thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
            }
        }
    });
    debug_assert!(ran_pool || rem_dn_total.load(Ordering::Acquire) == 0);
}

fn eval_experts_sub_striped<'b, F>(
    ctx: &SharedExpertDispatchCtx<'_>,
    blob_for: &F,
    workers: usize,
    mid_q8_all: &mut [BlockQ8_1],
    yl_all: &mut [f32],
) where
    F: Fn(usize, usize) -> &'b [u8] + Sync,
{
    let spec = ctx.spec;
    let top_k = ctx.top_ids.len();
    let ff = spec.expert_ff;
    let ff_bpr = ff.div_euclid(Q8_BLOCK_ELEMS);
    let ell = spec.latent_dim;

    let gu_strip_rows = GU_STACK_STRIP_ROWS.min(ff).max(Q8_BLOCK_ELEMS);
    let gu_strips_per_exp = ff.div_ceil(gu_strip_rows);
    let total_gu_items = top_k * gu_strips_per_exp;

    let dn_strip_raw = (top_k * ell)
        .div_ceil(workers * 2)
        .max(MIN_EXPERT_STRIP_ROWS);
    let dn_strip_rows = dn_strip_raw.div_ceil(MIN_EXPERT_STRIP_ROWS) * MIN_EXPERT_STRIP_ROWS;
    let dn_strips_per_exp = ell.div_ceil(dn_strip_rows);
    let total_dn_items = top_k * dn_strips_per_exp;

    if top_k <= MAX_STACK_ACTIVE_EXPERTS && total_dn_items <= MAX_STACK_DN_SLOTS {
        let rem_gu: [AtomicUsize; MAX_STACK_ACTIVE_EXPERTS] = std::array::from_fn(|slot| {
            AtomicUsize::new(if slot < top_k { gu_strips_per_exp } else { 0 })
        });
        let ready_gu: [AtomicBool; MAX_STACK_ACTIVE_EXPERTS] =
            std::array::from_fn(|slot| AtomicBool::new(slot >= top_k));
        let next_dn_rank: [AtomicUsize; MAX_STACK_ACTIVE_EXPERTS] = std::array::from_fn(|slot| {
            AtomicUsize::new(if slot < top_k { 0 } else { dn_strips_per_exp })
        });
        let mut gu_q8_locks: [RwLock<&mut [BlockQ8_1]>; MAX_STACK_ACTIVE_EXPERTS] =
            std::array::from_fn(|slot| {
                debug_assert!(slot < MAX_STACK_ACTIVE_EXPERTS);
                RwLock::new(&mut [][..])
            });
        for (dst, q8_chunk) in gu_q8_locks
            .iter_mut()
            .zip(mid_q8_all.chunks_exact_mut(ff_bpr).take(top_k))
        {
            *dst = RwLock::new(q8_chunk);
        }
        let mut dn_slots: [Mutex<Option<&mut [f32]>>; MAX_STACK_DN_SLOTS] =
            std::array::from_fn(|slot| {
                debug_assert!(slot < MAX_STACK_DN_SLOTS);
                Mutex::new(None)
            });
        let mut filled_dn = 0usize;
        for y_exp in yl_all.chunks_exact_mut(ell).take(top_k) {
            for y_strip in y_exp.chunks_mut(dn_strip_rows) {
                if let Some(dst) = dn_slots.get_mut(filled_dn) {
                    *dst = Mutex::new(Some(y_strip));
                    filled_dn += 1;
                }
            }
        }
        let state = SubStripedState {
            gu_strip_rows,
            gu_strips_per_exp,
            total_gu_items,
            dn_strip_rows,
            dn_strips_per_exp,
            rem_gu: rem_gu.get(..top_k).unwrap_or(&[]),
            gu_q8_locks: gu_q8_locks.get(..top_k).unwrap_or(&[]),
            ready_gu: ready_gu.get(..top_k).unwrap_or(&[]),
            next_dn_rank: next_dn_rank.get(..top_k).unwrap_or(&[]),
            dn_slots: dn_slots.get(..filled_dn).unwrap_or(&[]),
            total_dn_items: filled_dn,
        };
        run_sub_striped_pool(ctx, blob_for, &state);
        return;
    }

    let rem_gu: Vec<AtomicUsize> = (0..top_k)
        .map(|_rank| AtomicUsize::new(gu_strips_per_exp))
        .collect();
    let ready_gu: Vec<AtomicBool> = (0..top_k).map(|_rank| AtomicBool::new(false)).collect();
    let next_dn_rank: Vec<AtomicUsize> = (0..top_k).map(|_rank| AtomicUsize::new(0)).collect();
    let gu_q8_locks: Vec<RwLock<&mut [BlockQ8_1]>> = mid_q8_all
        .chunks_exact_mut(ff_bpr)
        .take(top_k)
        .map(RwLock::new)
        .collect();
    let mut dn_slots: Vec<Mutex<Option<&mut [f32]>>> = Vec::with_capacity(total_dn_items);
    for y_exp in yl_all.chunks_exact_mut(ell).take(top_k) {
        for y_strip in y_exp.chunks_mut(dn_strip_rows) {
            dn_slots.push(Mutex::new(Some(y_strip)));
        }
    }
    let state = SubStripedState {
        gu_strip_rows,
        gu_strips_per_exp,
        total_gu_items,
        dn_strip_rows,
        dn_strips_per_exp,
        rem_gu: &rem_gu,
        gu_q8_locks: &gu_q8_locks,
        ready_gu: &ready_gu,
        next_dn_rank: &next_dn_rank,
        dn_slots: &dn_slots,
        total_dn_items: dn_slots.len(),
    };
    run_sub_striped_pool(ctx, blob_for, &state);
}
