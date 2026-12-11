//! Expert bundle byte-range resolution, `EXPERT_BUNDLE_PACKED` indexing, and contiguous range coalescing.

use std::{collections::HashMap, ops::Range};

use flm_common::{ExpertId, LayerIdx, Projection, WeightPart};
use flm_safetensors::{
    METADATA_LAYOUT_EXPERT_BUNDLE_PACKED, METADATA_LAYOUT_KEY, PACKED_EXPERT_TENSOR_SUFFIX,
};

use super::{
    AlignedPageBuffer, DirectIoReader,
    shards::{ShardIdx, ShardSpan, coalesce_contiguous_shard_ranges},
};
use crate::{
    error::{Result, StreamError},
    residency::Ticket,
    slots::SlotPool,
    store::{ExpertLayout, QuantScheme},
};

/// Number of tensor projections and weight parts in an expert bundle (9).
pub const EXPERT_BUNDLE_TENSOR_COUNT: usize = 9;

/// Fixed array of projections and parts in up-first order (`Trap T4`).
pub const UP_FIRST_PROJECTION_PARTS: [(Projection, WeightPart); EXPERT_BUNDLE_TENSOR_COUNT] = [
    (Projection::Up, WeightPart::Weight),
    (Projection::Up, WeightPart::Scales),
    (Projection::Up, WeightPart::Biases),
    (Projection::Gate, WeightPart::Weight),
    (Projection::Gate, WeightPart::Scales),
    (Projection::Gate, WeightPart::Biases),
    (Projection::Down, WeightPart::Weight),
    (Projection::Down, WeightPart::Scales),
    (Projection::Down, WeightPart::Biases),
];

const ERR_EMPTY_TENSOR_SHAPE: &str = "empty tensor shape";
const ERR_ZERO_EXPERTS: &str = "expert tensor first dimension is zero";
const ERR_EXPERT_ROW_OVERFLOW: &str = "Expert row byte offset overflowed u64";
const ERR_TOTAL_BUNDLE_OVERFLOW: &str = "Total bundle bytes overflow";
const ERR_BUFFER_SLICE_OVERFLOW: &str = "Buffer slice overflow";
const ERR_SLOT_SLICE_OVERFLOW: &str = "Slot slice overflow";
const LAYERS_SEGMENT_PREFIX: &str = "layers.";
const DOT_CHAR: char = '.';

#[must_use]
pub(super) fn is_packed_bundle_header(header: &flm_safetensors::Header) -> bool {
    header.metadata.get(METADATA_LAYOUT_KEY).map(String::as_str)
        == Some(METADATA_LAYOUT_EXPERT_BUNDLE_PACKED)
}

#[must_use]
pub(super) fn index_packed_layer_tensors(
    header: &flm_safetensors::Header,
    layout: ExpertLayout,
) -> HashMap<LayerIdx, String> {
    let mut map = HashMap::new();
    if layout != ExpertLayout::ContiguousBundle {
        return map;
    }
    for name in header.tensor_infos.keys() {
        let Some(stem) = name
            .strip_suffix(PACKED_EXPERT_TENSOR_SUFFIX)
            .and_then(|s| s.strip_suffix(DOT_CHAR))
        else {
            continue;
        };
        let Some((_, after_layers)) = stem.split_once(LAYERS_SEGMENT_PREFIX) else {
            continue;
        };
        let digit_len = after_layers.bytes().take_while(u8::is_ascii_digit).count();
        if let Some(digits) = after_layers.get(..digit_len)
            && let Ok(layer_idx) = digits.parse::<usize>()
        {
            map.insert(LayerIdx::new(layer_idx), name.clone());
        }
    }
    map
}

/// Stack-allocated coalesced non-empty file byte spans (`0` heap allocations).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoalescedRanges {
    spans: [Range<u64>; EXPERT_BUNDLE_TENSOR_COUNT],
    count: usize,
}

impl CoalescedRanges {
    /// Active coalesced non-empty byte ranges in file read order.
    #[must_use]
    pub fn as_slice(&self) -> &[Range<u64>] {
        match self.spans.get(..self.count) {
            Some(active) => active,
            None => &self.spans,
        }
    }

    /// Number of coalesced spans (`1` when all non-empty expert sub-tensors are contiguous).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` if every input sub-tensor range was empty (`0..0`).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// Merge adjacent contiguous `Range<u64>` spans (`prev.end == next.start`), skipping empty `0..0`
/// ranges, into a stack-allocated [`CoalescedRanges`] with zero heap allocations.
#[must_use]
pub fn coalesce_contiguous_ranges(
    ranges: &[(Projection, WeightPart, Range<u64>)],
) -> CoalescedRanges {
    let mut spans: [Range<u64>; EXPERT_BUNDLE_TENSOR_COUNT] =
        [0..0, 0..0, 0..0, 0..0, 0..0, 0..0, 0..0, 0..0, 0..0];
    let mut count = 0usize;
    for (_, _, r) in ranges {
        if r.start >= r.end {
            continue;
        }
        if count > 0
            && let Some(prev) = spans.get_mut(count - 1)
            && prev.end == r.start
        {
            prev.end = r.end;
            continue;
        }
        if let Some(slot) = spans.get_mut(count) {
            *slot = r.start..r.end;
            count += 1;
        }
    }
    CoalescedRanges { spans, count }
}

fn expert_row_range_from_info(
    payload_base_u64: u64,
    info: &flm_safetensors::TensorInfo,
    layer: LayerIdx,
    expert: ExpertId,
) -> Result<Range<u64>> {
    let num_experts = info.shape.first().copied().ok_or_else(|| {
        StreamError::Core(flm_common::Error::InvalidShape(
            ERR_EMPTY_TENSOR_SHAPE.to_owned(),
        ))
    })?;
    if expert.get() >= num_experts {
        return Err(StreamError::ExpertNotFound { layer, expert });
    }
    let total_bytes = info.data_offsets.1.saturating_sub(info.data_offsets.0);
    let num_experts_u64 = u64::try_from(num_experts).map_err(|err| {
        StreamError::Core(flm_common::Error::InvalidShape(format!(
            "num_experts exceeds u64: {err}"
        )))
    })?;
    let per_expert = total_bytes.checked_div(num_experts_u64).ok_or_else(|| {
        StreamError::Core(flm_common::Error::InvalidShape(ERR_ZERO_EXPERTS.to_owned()))
    })?;
    let expert_offset = (expert.get() as u64)
        .checked_mul(per_expert)
        .ok_or_else(|| {
            StreamError::Core(flm_common::Error::Tensor(
                ERR_EXPERT_ROW_OVERFLOW.to_owned(),
            ))
        })?;
    let start = payload_base_u64
        .checked_add(info.data_offsets.0)
        .and_then(|b| b.checked_add(expert_offset))
        .ok_or_else(|| {
            StreamError::Core(flm_common::Error::Tensor(
                ERR_EXPERT_ROW_OVERFLOW.to_owned(),
            ))
        })?;
    let end = start.checked_add(per_expert).ok_or_else(|| {
        StreamError::Core(flm_common::Error::Tensor(
            ERR_EXPERT_ROW_OVERFLOW.to_owned(),
        ))
    })?;
    Ok(start..end)
}

impl DirectIoReader {
    fn lookup_shard_and_info(
        &self,
        name: &str,
    ) -> Option<(ShardIdx, u64, &flm_safetensors::TensorInfo)> {
        let shard_id = *self.tensor_to_shard.get(name)?;
        let shard = self.shard_at(shard_id)?;
        let info = shard.header.tensor_infos.get(name)?;
        Some((shard_id, shard.header.payload_base_u64, info))
    }

    const fn is_optional_part(&self, part: WeightPart) -> bool {
        match part {
            WeightPart::Biases | WeightPart::GIdx => true,
            WeightPart::Scales => matches!(self.quant(), QuantScheme::Plain { .. }),
            WeightPart::Weight => false,
        }
    }

    fn stacked_tensor_span(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
        proj: Projection,
        part: WeightPart,
    ) -> Result<ShardSpan> {
        let name = self.naming.write_tensor_name(layer, proj, part);
        if let Some((shard, payload_base, info)) = self.lookup_shard_and_info(name.as_str()) {
            let range = expert_row_range_from_info(payload_base, info, layer, expert)?;
            return Ok(ShardSpan { shard, range });
        }
        for &alt_suffix in fallback_part_suffixes(part) {
            let alt = self
                .naming
                .write_tensor_name_with_suffix(layer, proj, alt_suffix);
            if let Some((shard, payload_base, info)) = self.lookup_shard_and_info(alt.as_str()) {
                let range = expert_row_range_from_info(payload_base, info, layer, expert)?;
                return Ok(ShardSpan { shard, range });
            }
        }
        if self.is_optional_part(part) {
            Ok(ShardSpan::empty())
        } else {
            Err(StreamError::ExpertNotFound { layer, expert })
        }
    }

    fn per_expert_tensor_span(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
        proj: Projection,
        part: WeightPart,
    ) -> Result<ShardSpan> {
        let name = self
            .naming
            .write_tensor_name_for_expert(layer, expert, proj, part);
        let found = self.lookup_shard_and_info(name.as_str()).or_else(|| {
            for &alt_suffix in fallback_part_suffixes(part) {
                let alt = self
                    .naming
                    .write_expert_tensor_name_with_suffix(layer, expert, proj, alt_suffix);
                if let Some(hit) = self.lookup_shard_and_info(alt.as_str()) {
                    return Some(hit);
                }
            }
            None
        });
        match found {
            Some((shard, payload_base, info)) => {
                let start = payload_base
                    .checked_add(info.data_offsets.0)
                    .ok_or_else(|| {
                        StreamError::Core(flm_common::Error::Tensor(
                            ERR_EXPERT_ROW_OVERFLOW.to_owned(),
                        ))
                    })?;
                let end = payload_base
                    .checked_add(info.data_offsets.1)
                    .ok_or_else(|| {
                        StreamError::Core(flm_common::Error::Tensor(
                            ERR_EXPERT_ROW_OVERFLOW.to_owned(),
                        ))
                    })?;
                Ok(ShardSpan {
                    shard,
                    range: start..end,
                })
            }
            None if self.is_optional_part(part) => Ok(ShardSpan::empty()),
            None => Err(StreamError::ExpertNotFound { layer, expert }),
        }
    }

    /// Resolve shard-qualified 64-bit absolute file spans `(shard_idx, offset..end)` for all 9
    /// projection and weight parts of `(layer, expert)` in canonical up-first order (`L180.D`).
    ///
    /// Supports both single-shard and multi-shard checkpoints, including layers distributed across
    /// shards and individual experts whose projections span a shard boundary.
    ///
    /// # Errors
    /// Returns [`StreamError`] if a required expert tensor is missing or out of bounds.
    pub fn bundle_shard_ranges(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
    ) -> Result<[(Projection, WeightPart, ShardSpan); EXPERT_BUNDLE_TENSOR_COUNT]> {
        let mut out: [(Projection, WeightPart, ShardSpan); EXPERT_BUNDLE_TENSOR_COUNT] =
            UP_FIRST_PROJECTION_PARTS.map(|(proj, part)| (proj, part, ShardSpan::empty()));

        if self.layout == ExpertLayout::ContiguousBundle
            && let Some((shard_id, packed_name)) = self.packed_layer_tensors.get(&layer)
        {
            let shard = self
                .shard_at(*shard_id)
                .ok_or(StreamError::ExpertNotFound { layer, expert })?;
            let info = shard
                .header
                .tensor_infos
                .get(packed_name.as_str())
                .ok_or(StreamError::ExpertNotFound { layer, expert })?;
            let packed_range =
                expert_row_range_from_info(shard.header.payload_base_u64, info, layer, expert)?;
            out[0] = (
                Projection::Up,
                WeightPart::Weight,
                ShardSpan {
                    shard: *shard_id,
                    range: packed_range,
                },
            );
            return Ok(out);
        }

        for (idx, &(proj, part)) in UP_FIRST_PROJECTION_PARTS.iter().enumerate() {
            let span = match self.layout {
                ExpertLayout::Stacked | ExpertLayout::ContiguousBundle => {
                    self.stacked_tensor_span(layer, expert, proj, part)?
                }
                ExpertLayout::PerExpert => {
                    self.per_expert_tensor_span(layer, expert, proj, part)?
                }
            };
            if let Some(entry) = out.get_mut(idx) {
                *entry = (proj, part, span);
            }
        }

        Ok(out)
    }

    /// Resolve 64-bit absolute file ranges for the 9 projection and weight parts of an expert bundle.
    ///
    /// For single-shard readers, returns shard-local file offsets; for multi-shard readers, returns
    /// virtual concatenated offsets matching [`Self::read_exact_at`]. Prefer
    /// [`Self::bundle_shard_ranges`] when inspecting per-shard `(shard_idx, offset..end)` spans.
    ///
    /// # Errors
    /// Returns [`StreamError`] if expert or tensor is not found.
    pub fn bundle_tensor_ranges(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
    ) -> Result<[(Projection, WeightPart, Range<u64>); EXPERT_BUNDLE_TENSOR_COUNT]> {
        let shard_ranges = self.bundle_shard_ranges(layer, expert)?;
        let out = shard_ranges.map(|(proj, part, span)| {
            if span.is_empty() {
                (proj, part, 0..0)
            } else {
                let base = self.shard_at(span.shard).map_or(0, |s| s.virtual_base);
                let start = base.saturating_add(span.range.start);
                let end = base.saturating_add(span.range.end);
                (proj, part, start..end)
            }
        });
        Ok(out)
    }

    fn bundle_total_bytes(ranges: &[(Projection, WeightPart, ShardSpan)]) -> Result<usize> {
        let mut total_bytes: usize = 0;
        for (_, _, span) in ranges {
            let len = usize::try_from(span.len()).map_err(|err| {
                StreamError::Core(flm_common::Error::InvalidShape(format!(
                    "Tensor range exceeds usize: {err}"
                )))
            })?;
            total_bytes = total_bytes.checked_add(len).ok_or_else(|| {
                StreamError::Core(flm_common::Error::InvalidShape(
                    ERR_TOTAL_BUNDLE_OVERFLOW.to_owned(),
                ))
            })?;
        }
        Ok(total_bytes)
    }

    fn read_shard_ranges_into_slice(
        &self,
        ranges: &[(Projection, WeightPart, ShardSpan)],
        dst_slice: &mut [u8],
        overflow_msg: &str,
    ) -> Result<()> {
        let coalesced = coalesce_contiguous_shard_ranges(ranges);
        let mut cur_offset = 0usize;
        for span in coalesced.as_slice() {
            let len = usize::try_from(span.len()).map_err(|err| {
                StreamError::Core(flm_common::Error::InvalidShape(format!(
                    "Tensor range exceeds usize: {err}"
                )))
            })?;
            if len > 0 {
                let dest = dst_slice
                    .get_mut(cur_offset..cur_offset + len)
                    .ok_or_else(|| {
                        StreamError::Core(flm_common::Error::InvalidShape(overflow_msg.to_owned()))
                    })?;
                self.read_shard_exact_at(span.shard, span.range.start, dest)?;
                cur_offset = cur_offset.saturating_add(len);
            }
        }
        Ok(())
    }

    /// Read an entire expert bundle into a 4096-byte page-aligned buffer using unbuffered Direct I/O.
    ///
    /// # Errors
    /// Returns [`StreamError`] if expert resolution or read fails.
    pub fn read_expert_bundle(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
    ) -> Result<AlignedPageBuffer> {
        let ranges = self.bundle_shard_ranges(layer, expert)?;
        let total_bytes = Self::bundle_total_bytes(&ranges)?;
        let mut buffer = AlignedPageBuffer::new(total_bytes)?;
        self.read_shard_ranges_into_slice(&ranges, &mut buffer, ERR_BUFFER_SLICE_OVERFLOW)?;
        Ok(buffer)
    }

    /// Transfer an expert bundle directly into the designated [`SlotPool`] slot (`L71.A.1`, `L71.A.2`, `L180.D`).
    ///
    /// Streams 4096-byte aligned expert payloads across single- or multi-shard checkpoints directly
    /// into persistently-mapped slot memory (or into `StagingPool` on unmapped discrete VRAM) with
    /// zero steady-state host heap allocations.
    ///
    /// Returns the number of bytes written to the slot.
    ///
    /// # Errors
    /// Returns [`StreamError`] if expert resolution, slot write, or reading fails.
    pub fn transfer_expert_to_slot(
        &self,
        slot_pool: &dyn SlotPool,
        ticket: &Ticket,
    ) -> Result<usize> {
        let ranges = self.bundle_shard_ranges(ticket.layer, ticket.expert)?;
        let total_bytes = Self::bundle_total_bytes(&ranges)?;
        slot_pool.write_slot_with(ticket.slot, total_bytes, &mut |slot_slice| {
            self.read_shard_ranges_into_slice(&ranges, slot_slice, ERR_SLOT_SLICE_OVERFLOW)
        })
    }
}

const WEIGHT_ALT_SUFFIXES: &[&str] = &[crate::store_naming::PART_SUFFIX_QWEIGHT];
const SCALES_ALT_SUFFIXES: &[&str] = &[
    crate::store_naming::PART_SUFFIX_PACKED_SB,
    crate::store_naming::PART_SUFFIX_WEIGHT_SCALE_INV,
];
const EMPTY_ALT_SUFFIXES: &[&str] = &[];

const fn fallback_part_suffixes(part: WeightPart) -> &'static [&'static str] {
    match part {
        WeightPart::Weight => WEIGHT_ALT_SUFFIXES,
        WeightPart::Scales => SCALES_ALT_SUFFIXES,
        WeightPart::Biases | WeightPart::GIdx => EMPTY_ALT_SUFFIXES,
    }
}

#[cfg(test)]
mod tests {
    use flm_common::{Projection, WeightPart};

    use super::coalesce_contiguous_ranges;

    #[test]
    fn coalesce_contiguous_ranges_merges_adjacent_and_skips_empty_spans() {
        let input = [
            (Projection::Up, WeightPart::Weight, 4096..12288),
            (Projection::Up, WeightPart::Scales, 12288..12800),
            (Projection::Up, WeightPart::Biases, 0..0),
            (Projection::Gate, WeightPart::Weight, 12800..20992),
            (Projection::Gate, WeightPart::Scales, 20992..21504),
            (Projection::Gate, WeightPart::Biases, 0..0),
            // Disjoint Down projection after a gap
            (Projection::Down, WeightPart::Weight, 32768..40960),
            (Projection::Down, WeightPart::Scales, 40960..42496),
            (Projection::Down, WeightPart::Biases, 42496..45056),
        ];
        let coalesced = coalesce_contiguous_ranges(&input);
        assert_eq!(coalesced.len(), 2);
        assert_eq!(coalesced.as_slice(), &[4096..21504, 32768..45056]);
    }
}
