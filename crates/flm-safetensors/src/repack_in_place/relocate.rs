//! Monotonic WAL-backed range relocation and zero-padding for non-zero-shift in-place repacks.

use std::fs::File;

use flm_common::{Error, Result};

use super::{
    EXPERT_BUNDLE_COMPONENT_COUNT, ExpertBundleLayerPlan, ExpertBundleRepackPlan,
    RepackInPlaceOptions, WAL_HEADER_BYTES, read_at_exact,
    reader::{
        WAL_PHASE_CYCLE, WAL_PHASE_HEADER, WAL_PHASE_RELOCATE, WalRecord, write_at_all,
        write_wal_record,
    },
};

const ZERO_PAD_BUF_BYTES: usize = 16_384;

const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Computes staged relative `[begin, end)` byte offsets for the 9 components inside `[0..E * raw_bundle_bytes)`,
/// ordered monotonically by `src_data_offsets.0`.
pub(super) fn compute_staged_comp_spans(
    layer: &ExpertBundleLayerPlan,
) -> [(u64, u64); EXPERT_BUNDLE_COMPONENT_COUNT] {
    let mut order: [usize; EXPERT_BUNDLE_COMPONENT_COUNT] = [0, 1, 2, 3, 4, 5, 6, 7, 8];
    order.sort_by_key(|&idx| match layer.components.get(idx) {
        Some(c) => c.src_data_offsets.0,
        None => u64::MAX,
    });
    let mut spans = [(0u64, 0u64); EXPERT_BUNDLE_COMPONENT_COUNT];
    let mut cursor = 0u64;
    let num_experts_u64 = layer.num_experts as u64;
    for idx in order {
        if let (Some(comp), Some(slot)) = (layer.components.get(idx), spans.get_mut(idx)) {
            let len = num_experts_u64 * comp.slice_bytes;
            *slot = (cursor, cursor + len);
            cursor += len;
        }
    }
    spans
}

/// Computes the largest block unit dividing every component's `slice_bytes` (and tail padding)
/// while keeping `WAL_HEADER_BYTES + 2 * unit_bytes <= slot_stride`.
pub(super) fn choose_cycle_unit_bytes(layer: &ExpertBundleLayerPlan, slot_stride: u64) -> u64 {
    let [first, rest @ ..] = &layer.components;
    let mut g = first.slice_bytes;
    for comp in rest {
        g = gcd_u64(g, comp.slice_bytes);
    }
    let pad_per_expert = layer
        .aligned_bundle_bytes
        .saturating_sub(layer.raw_bundle_bytes);
    if pad_per_expert > 0 {
        g = gcd_u64(g, pad_per_expert);
    }
    let max_unit = slot_stride.saturating_sub(WAL_HEADER_BYTES as u64) >> 1;
    if max_unit == 0 {
        return 1;
    }
    while g > max_unit && g.is_multiple_of(2) {
        g >>= 1;
    }
    if g > max_unit {
        for candidate in (1..=max_unit).rev() {
            if g.is_multiple_of(candidate) {
                return candidate;
            }
        }
        1
    } else {
        g.max(1)
    }
}

fn map_src_block_to_dst_block(
    layer: &ExpertBundleLayerPlan,
    staged_spans: &[(u64, u64); EXPERT_BUNDLE_COMPONENT_COUNT],
    unit_bytes: u64,
    src_block: usize,
) -> Result<usize> {
    let src_byte_rel = (src_block as u64) * unit_bytes;
    let raw_layer_bytes = (layer.num_experts as u64) * layer.raw_bundle_bytes;

    for (comp, &(c_begin, c_end)) in layer.components.iter().zip(staged_spans.iter()) {
        if src_byte_rel >= c_begin && src_byte_rel < c_end {
            let offset_in_comp = src_byte_rel - c_begin;
            let expert_id = offset_in_comp
                .checked_div(comp.slice_bytes)
                .ok_or_else(|| Error::Header("component slice_bytes is zero".to_owned()))?;
            let offset_in_slice = offset_in_comp.rem_euclid(comp.slice_bytes);
            let dst_byte_rel =
                expert_id * layer.aligned_bundle_bytes + comp.bundle_slice_offset + offset_in_slice;
            let dst_blk_u64 = dst_byte_rel
                .checked_div(unit_bytes)
                .ok_or_else(|| Error::Header("unit_bytes is zero".to_owned()))?;
            return usize::try_from(dst_blk_u64)
                .map_err(|e| Error::Header(format!("dst_blk_u64 overflow: {e}")));
        }
    }

    let pad_per_expert = layer
        .aligned_bundle_bytes
        .saturating_sub(layer.raw_bundle_bytes);
    if pad_per_expert > 0 && src_byte_rel >= raw_layer_bytes {
        let offset_in_pad_region = src_byte_rel - raw_layer_bytes;
        let expert_id = offset_in_pad_region
            .checked_div(pad_per_expert)
            .ok_or_else(|| Error::Header("pad_per_expert is zero".to_owned()))?;
        let offset_in_pad = offset_in_pad_region.rem_euclid(pad_per_expert);
        let dst_byte_rel =
            expert_id * layer.aligned_bundle_bytes + layer.raw_bundle_bytes + offset_in_pad;
        let dst_blk_u64 = dst_byte_rel
            .checked_div(unit_bytes)
            .ok_or_else(|| Error::Header("unit_bytes is zero".to_owned()))?;
        return usize::try_from(dst_blk_u64)
            .map_err(|e| Error::Header(format!("dst_blk_u64 overflow: {e}")));
    }

    Ok(src_block)
}

/// Decomposes the block transpose permutation of `layer` into canonical disjoint cycles.
pub(super) fn decompose_layer_cycles(
    layer: &ExpertBundleLayerPlan,
    unit_bytes: u64,
) -> Result<Vec<Vec<usize>>> {
    let staged_spans = compute_staged_comp_spans(layer);
    let layer_bytes = (layer.num_experts as u64) * layer.aligned_bundle_bytes;
    let total_blocks_u64 = layer_bytes
        .checked_div(unit_bytes)
        .ok_or_else(|| Error::Header("unit_bytes is zero".to_owned()))?;
    let total_blocks = usize::try_from(total_blocks_u64)
        .map_err(|e| Error::Header(format!("total_blocks overflow: {e}")))?;
    let mut seen_dst = vec![false; total_blocks];
    for blk in 0..total_blocks {
        let dst = map_src_block_to_dst_block(layer, &staged_spans, unit_bytes, blk)?;
        let slot = seen_dst.get_mut(dst).ok_or_else(|| {
            Error::Header(format!(
                "cycle permutation dst {dst} out of range {total_blocks}"
            ))
        })?;
        if *slot {
            return Err(Error::Header(format!(
                "non-bijective block map in layer {}: duplicate dst block {dst}",
                layer.layer_idx
            )));
        }
        *slot = true;
    }
    let mut visited = vec![false; total_blocks];
    let mut cycles = Vec::new();

    for start in 0..total_blocks {
        if matches!(visited.get(start), None | Some(true)) {
            continue;
        }
        let next = map_src_block_to_dst_block(layer, &staged_spans, unit_bytes, start)?;
        if next == start {
            if let Some(v) = visited.get_mut(start) {
                *v = true;
            }
            continue;
        }
        let mut cycle = Vec::new();
        let mut curr = start;
        while matches!(visited.get(curr), Some(false)) {
            if let Some(v) = visited.get_mut(curr) {
                *v = true;
            }
            cycle.push(curr);
            curr = map_src_block_to_dst_block(layer, &staged_spans, unit_bytes, curr)?;
        }
        if cycle.len() > 1 {
            cycles.push(cycle);
        }
    }
    Ok(cycles)
}

#[derive(Clone, Copy)]
pub(super) struct RelocationMove {
    pub(super) src_abs: u64,
    pub(super) dst_abs: u64,
    pub(super) len: u64,
}

pub(super) fn build_relocation_moves(plan: &ExpertBundleRepackPlan) -> Result<Vec<RelocationMove>> {
    let mut moves = Vec::with_capacity(
        plan.passthrough_tensors.len() + plan.layers.len() * EXPERT_BUNDLE_COMPONENT_COUNT,
    );
    for pt in &plan.passthrough_tensors {
        let len = pt.src_data_offsets.1.saturating_sub(pt.src_data_offsets.0);
        if len > 0 {
            let src_abs = plan
                .separate_payload_base
                .checked_add(pt.src_data_offsets.0)
                .ok_or_else(|| Error::Header("Relocation passthrough src overflow".to_owned()))?;
            let dst_abs = plan
                .packed_payload_base
                .checked_add(pt.dst_data_offsets.0)
                .ok_or_else(|| Error::Header("Relocation passthrough dst overflow".to_owned()))?;
            moves.push(RelocationMove {
                src_abs,
                dst_abs,
                len,
            });
        }
    }
    for layer in &plan.layers {
        let staged_spans = compute_staged_comp_spans(layer);
        for (comp, &(s_begin, s_end)) in layer.components.iter().zip(staged_spans.iter()) {
            let len = s_end.saturating_sub(s_begin);
            if len > 0 {
                let src_abs = plan
                    .separate_payload_base
                    .checked_add(comp.src_data_offsets.0)
                    .ok_or_else(|| Error::Header("Relocation component src overflow".to_owned()))?;
                let dst_abs = plan
                    .packed_payload_base
                    .checked_add(layer.dst_data_offsets.0)
                    .and_then(|v| v.checked_add(s_begin))
                    .ok_or_else(|| Error::Header("Relocation component dst overflow".to_owned()))?;
                moves.push(RelocationMove {
                    src_abs,
                    dst_abs,
                    len,
                });
            }
        }
    }
    moves.sort_by_key(|m| m.src_abs);
    for pair in moves.windows(2) {
        if let [prev, next] = pair {
            let prev_end = prev
                .dst_abs
                .checked_add(prev.len)
                .ok_or_else(|| Error::Header("Relocation move end offset overflow".to_owned()))?;
            if prev_end > next.dst_abs {
                return Err(Error::Header(
                    "Interleaved passthrough tensor inside MoE layer component span cannot be relocated monotonically".to_owned(),
                ));
            }
        }
    }
    Ok(moves)
}

pub(super) struct RelocationCtx<'a> {
    pub(super) file: &'a File,
    pub(super) wal_file: &'a File,
    pub(super) existing_wal: Option<&'a WalRecord>,
    pub(super) options: &'a RepackInPlaceOptions,
    pub(super) slot_stride: u64,
    pub(super) max_wal_bytes: u64,
    pub(super) max_chunk: u64,
    pub(super) next_seq: &'a mut u64,
    pub(super) peak_wal_bytes: &'a mut u64,
    pub(super) steps_executed: &'a mut usize,
}

pub(super) fn execute_relocation_and_padding(
    ctx: &mut RelocationCtx<'_>,
    plan: &ExpertBundleRepackPlan,
) -> Result<()> {
    if ctx
        .existing_wal
        .is_some_and(|w| w.phase == WAL_PHASE_CYCLE || w.phase == WAL_PHASE_HEADER)
    {
        return Ok(());
    }
    let max_chunk = ctx.max_chunk.max(1);
    let moves = build_relocation_moves(plan)?;

    let mut chunks: Vec<(u64, u64, usize)> = Vec::new();
    for m in moves.iter().copied().filter(|m| m.dst_abs < m.src_abs) {
        let mut off = 0u64;
        while off < m.len {
            let take = (m.len - off).min(max_chunk);
            let take_u = usize::try_from(take).map_err(|e| Error::Header(e.to_string()))?;
            chunks.push((m.src_abs + off, m.dst_abs + off, take_u));
            off += take;
        }
    }
    for m in moves
        .iter()
        .rev()
        .copied()
        .filter(|m| m.dst_abs > m.src_abs)
    {
        let mut rem = m.len;
        while rem > 0 {
            let take = rem.min(max_chunk);
            let off = rem - take;
            let take_u = usize::try_from(take).map_err(|e| Error::Header(e.to_string()))?;
            chunks.push((m.src_abs + off, m.dst_abs + off, take_u));
            rem = off;
        }
    }

    let start_idx = if let Some(wal_rec) = ctx.existing_wal
        && wal_rec.phase == WAL_PHASE_RELOCATE
    {
        write_at_all(
            ctx.file,
            wal_rec.relocate_dst_offset,
            &wal_rec.payload_block,
        )?;
        (wal_rec.step_idx as usize).saturating_add(1)
    } else {
        0usize
    };

    let mut buf = Vec::new();
    for (step_idx, &(src_off, dst_off, len_u)) in chunks.iter().enumerate().skip(start_idx) {
        buf.resize(len_u, 0);
        read_at_exact(ctx.file, src_off, &mut buf)?;
        let step_u32 = u32::try_from(step_idx).map_err(|e| Error::Header(e.to_string()))?;
        let unit_u32 = u32::try_from(len_u).map_err(|e| Error::Header(e.to_string()))?;
        let seq = *ctx.next_seq;
        *ctx.next_seq = seq
            .checked_add(1)
            .ok_or_else(|| Error::Header("WAL sequence overflow".to_owned()))?;
        let wal_rec = WalRecord {
            seq,
            slot_stride: ctx.slot_stride,
            max_wal_bytes: ctx.max_wal_bytes,
            max_chunk,
            phase: WAL_PHASE_RELOCATE,
            layer_idx: 0,
            cycle_idx: 0,
            step_idx: step_u32,
            dst_block_idx: 0,
            unit_bytes: unit_u32,
            relocate_dst_offset: dst_off,
            packed_payload_base: plan.packed_payload_base,
            packed_total_bytes: plan.packed_total_bytes,
            leader_block: Vec::new(),
            payload_block: buf.clone(),
        };
        *ctx.peak_wal_bytes = (*ctx.peak_wal_bytes).max(write_wal_record(ctx.wal_file, &wal_rec)?);
        write_at_all(ctx.file, dst_off, &buf)?;
        *ctx.steps_executed += 1;
        if ctx
            .options
            .crash_after_wal_steps
            .is_some_and(|lim| *ctx.steps_executed >= lim)
        {
            ctx.file.sync_data()?;
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "simulated relocation crash after WAL step",
            )));
        }
    }

    let mut occupied: Vec<(u64, u64)> = Vec::with_capacity(moves.len());
    for m in &moves {
        let end = m
            .dst_abs
            .checked_add(m.len)
            .ok_or_else(|| Error::Header("Occupied end offset overflow".to_owned()))?;
        occupied.push((m.dst_abs, end));
    }
    occupied.sort_by_key(|r| r.0);
    let zeros = [0u8; ZERO_PAD_BUF_BYTES];
    let mut cursor = plan.packed_payload_base;
    for (occ_start, occ_end) in occupied {
        while cursor < occ_start {
            let take = usize::try_from((occ_start - cursor).min(zeros.len() as u64))
                .map_err(|e| Error::Header(e.to_string()))?;
            if let Some(z_slice) = zeros.get(..take) {
                write_at_all(ctx.file, cursor, z_slice)?;
            }
            cursor += take as u64;
        }
        cursor = cursor.max(occ_end);
    }
    while cursor < plan.packed_total_bytes {
        let take = usize::try_from((plan.packed_total_bytes - cursor).min(zeros.len() as u64))
            .map_err(|e| Error::Header(e.to_string()))?;
        if let Some(z_slice) = zeros.get(..take) {
            write_at_all(ctx.file, cursor, z_slice)?;
        }
        cursor += take as u64;
    }
    ctx.file.sync_data()?;
    Ok(())
}
