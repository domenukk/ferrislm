//! Physical read locality diagnostics, page-cache warming, and `madvise` helpers for [`ExpertStore`].

use std::ops::Range;

use flm_common::{ExpertId, ExpertLayout, LayerIdx, Projection};
use flm_safetensors::Advice;

use super::{ExpertStore, PACKED_EXPERT_TENSOR_SUFFIX};
use crate::{
    error::{Result, StreamError},
    store_naming::{ALL_EXPERT_PART_SUFFIXES, FUSED_GATE_UP_PROJ_NAME},
};

const UP_FIRST_PROJECTIONS: [Projection; 3] = [Projection::Up, Projection::Gate, Projection::Down];
const EMPTY_PART_SUFFIX: &str = "";
const MAX_SINGLE_EXPERT_ADVISE_SPANS: usize = 32;
const MAX_STACK_BATCH_ADVISE_SPANS: usize = 96;
const MLP_EXPERTS_MARKER: &str = ".mlp.experts.";
const SWITCH_MLP_MARKER: &str = ".mlp.switch_mlp.";
const BLOCK_SPARSE_EXPERTS_MARKER: &str = ".block_sparse_moe.experts.";
const U32_HIGH_SCALE_F64: f64 = 4_294_967_296.0;

fn is_expert_archive_tensor(name: &str) -> bool {
    name.contains(MLP_EXPERTS_MARKER)
        || name.contains(SWITCH_MLP_MARKER)
        || name.contains(BLOCK_SPARSE_EXPERTS_MARKER)
        || name.ends_with(PACKED_EXPERT_TENSOR_SUFFIX)
}

/// Detailed metric report for expert bundle physical read locality.
#[derive(Debug, Clone, PartialEq)]
pub struct ReadLocalityReport {
    /// Layer index.
    pub layer: LayerIdx,
    /// Expert index.
    pub expert: ExpertId,
    /// Physical expert layout.
    pub layout: ExpertLayout,
    /// Total payload bytes of the expert bundle.
    pub total_bytes: usize,
    /// Total span in the file between the lowest and highest byte offsets.
    pub file_span_bytes: usize,
    /// Ratio of file span to total bytes (1.0 = perfectly contiguous).
    pub fragmentation_ratio: f64,
    /// Number of separate non-contiguous file ranges.
    pub chunk_count: usize,
    /// Total seek jump distance in bytes across all chunks in execution order.
    pub total_seek_distance: usize,
}

impl ExpertStore {
    fn resolve_present_expert_range(
        &self,
        name: &str,
        expert: ExpertId,
        stacked: bool,
    ) -> Option<Range<u64>> {
        if !self.safetensors.tensor_infos().contains_key(name) {
            return None;
        }
        let res = if stacked {
            self.safetensors.row_range_u64(name, expert)
        } else {
            self.safetensors.tensor_file_range_u64(name)
        };
        match res {
            Ok(range) if range.start < range.end => Some(range),
            Ok(_) => None,
            Err(err) => {
                tracing::trace!(%err, tensor = name, expert = expert.get(), "expert range lookup skipped");
                None
            }
        }
    }

    /// Visits every non-empty archive byte range belonging to `(layer, expert)`, recognizing
    /// packed contiguous `.expert_bundle` tensors, standard `weight`/`scales`/`biases`, packed
    /// `bf16x2` `packed_sb`, `GPTQ` (`qweight`/`qzeros`/`g_idx`), `FP8` (`weight_scale_inv`), and
    /// fused `gate_up_proj` tensors with zero heap allocations (`L180.D`).
    fn for_each_expert_file_range(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
        push: &mut dyn FnMut(Range<u64>),
    ) {
        if let Some(packed_name) = self.packed_layer_tensor_name(layer) {
            if let Some(range) = self.resolve_present_expert_range(packed_name, expert, true) {
                push(range);
            }
            return;
        }
        let fallback_packed =
            self.naming
                .write_proj_part_name(layer, PACKED_EXPERT_TENSOR_SUFFIX, EMPTY_PART_SUFFIX);
        if let Some(range) =
            self.resolve_present_expert_range(fallback_packed.as_str(), expert, true)
        {
            push(range);
            return;
        }

        let is_stacked = matches!(
            self.layout,
            ExpertLayout::Stacked | ExpertLayout::ContiguousBundle
        );
        for proj in UP_FIRST_PROJECTIONS {
            for &suffix in ALL_EXPERT_PART_SUFFIXES {
                let name = if is_stacked {
                    self.naming
                        .write_tensor_name_with_suffix(layer, proj, suffix)
                } else {
                    self.naming
                        .write_expert_tensor_name_with_suffix(layer, expert, proj, suffix)
                };
                if let Some(range) =
                    self.resolve_present_expert_range(name.as_str(), expert, is_stacked)
                {
                    push(range);
                }
            }
            if is_stacked {
                let bare =
                    self.naming
                        .write_tensor_name_with_suffix(layer, proj, EMPTY_PART_SUFFIX);
                if let Some(range) = self.resolve_present_expert_range(bare.as_str(), expert, true)
                {
                    push(range);
                }
            }
        }

        for &suffix in ALL_EXPERT_PART_SUFFIXES {
            let fused = if is_stacked {
                self.naming
                    .write_proj_part_name(layer, FUSED_GATE_UP_PROJ_NAME, suffix)
            } else {
                self.naming.write_expert_proj_part_name(
                    layer,
                    expert,
                    FUSED_GATE_UP_PROJ_NAME,
                    suffix,
                )
            };
            if let Some(range) =
                self.resolve_present_expert_range(fused.as_str(), expert, is_stacked)
            {
                push(range);
            }
        }
        if is_stacked {
            let bare_fused =
                self.naming
                    .write_proj_part_name(layer, FUSED_GATE_UP_PROJ_NAME, EMPTY_PART_SUFFIX);
            if let Some(range) =
                self.resolve_present_expert_range(bare_fused.as_str(), expert, true)
            {
                push(range);
            }
        }
    }

    fn issue_coalesced_advice(&self, spans: &mut [Range<u64>], advice: Advice) -> usize {
        if spans.is_empty() {
            return 0;
        }
        let page_size = flm_safetensors::system_page_size() as u64;
        let merged = flm_safetensors::advise::coalesce_advice_ranges(spans, page_size, advice);
        let Some(active) = spans.get(..merged) else {
            return 0;
        };
        let mut issued = 0usize;
        for range_u64 in active {
            if let (Ok(start), Ok(end)) = (
                usize::try_from(range_u64.start),
                usize::try_from(range_u64.end),
            ) && start < end
            {
                match self.safetensors.advise(start..end, advice) {
                    Ok(()) => issued += 1,
                    Err(err) => {
                        tracing::trace!(
                            %err,
                            start,
                            end,
                            ?advice,
                            "advise_expert: madvise skipped"
                        );
                    }
                }
            }
        }
        issued
    }

    fn warm_tensor_if_present(&self, name: &str) {
        if !self.safetensors.tensor_infos().contains_key(name) {
            return;
        }
        match self.safetensors.tensor_file_range_u64(name) {
            Ok(range_u64) => {
                if let (Ok(start), Ok(end)) = (
                    usize::try_from(range_u64.start),
                    usize::try_from(range_u64.end),
                ) && start < end
                {
                    self.safetensors.warm(start..end);
                }
            }
            Err(err) => {
                tracing::trace!(%err, tensor = name, "warm_layer: tensor range lookup failed");
            }
        }
    }

    /// Force sequential read touch of all expert tensors in `layer` (including `.expert_bundle`,
    /// `.scales`, `.biases`, `.packed_sb`, and fused `gate_up_proj`) to populate the OS page cache.
    pub fn warm_layer(&self, layer: LayerIdx) {
        if let Some(packed_name) = self.packed_layer_tensor_name(layer) {
            self.warm_tensor_if_present(packed_name);
            return;
        }
        let fallback_packed =
            self.naming
                .write_proj_part_name(layer, PACKED_EXPERT_TENSOR_SUFFIX, EMPTY_PART_SUFFIX);
        if self
            .safetensors
            .tensor_infos()
            .contains_key(fallback_packed.as_str())
        {
            self.warm_tensor_if_present(fallback_packed.as_str());
            return;
        }
        for proj in UP_FIRST_PROJECTIONS {
            for &suffix in ALL_EXPERT_PART_SUFFIXES {
                let name = self
                    .naming
                    .write_tensor_name_with_suffix(layer, proj, suffix);
                self.warm_tensor_if_present(name.as_str());
            }
        }
        for &suffix in ALL_EXPERT_PART_SUFFIXES {
            let fused = self
                .naming
                .write_proj_part_name(layer, FUSED_GATE_UP_PROJ_NAME, suffix);
            self.warm_tensor_if_present(fused.as_str());
        }
    }

    /// Force sequential touch of all routed expert tensors in the archive to warm the page cache.
    pub fn warm_all(&self) {
        for name in self.safetensors.tensor_names() {
            if is_expert_archive_tensor(name) {
                self.warm_tensor_if_present(name);
            }
        }
    }

    /// Issue coalesced, page-safe OS `madvise` hints for one `(layer, expert)` (`L180.D`).
    ///
    /// Covers all weight, scale, bias, `packed_sb`, and packed-bundle spans of the expert and
    /// returns the number of coalesced ranges advised. Adjacent and same-page spans are merged
    /// on the stack with zero heap allocations, and [`Advice::DontNeed`] trims partial boundary
    /// pages inside `flm-safetensors` so neighboring resident experts are never evicted.
    #[must_use]
    pub fn advise_expert_coalesced(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
        advice: Advice,
    ) -> usize {
        let mut stack_spans: [Range<u64>; MAX_SINGLE_EXPERT_ADVISE_SPANS] =
            [const { 0u64..0u64 }; MAX_SINGLE_EXPERT_ADVISE_SPANS];
        let mut count = 0usize;
        self.for_each_expert_file_range(layer, expert, &mut |range| {
            if let Some(slot) = stack_spans.get_mut(count) {
                *slot = range;
                count += 1;
            }
        });
        let Some(active) = stack_spans.get_mut(..count) else {
            return 0;
        };
        self.issue_coalesced_advice(active, advice)
    }

    /// Issue coalesced, page-safe OS `madvise` hints across a `(layer, expert)` batch (`L180.D`).
    ///
    /// Merges adjacent and shared-page sub-tensors across the batch into minimal syscalls and
    /// returns the number of coalesced ranges advised.
    #[must_use]
    pub fn advise_experts_coalesced(
        &self,
        experts: &[(LayerIdx, ExpertId)],
        advice: Advice,
    ) -> usize {
        if experts.is_empty() {
            return 0;
        }
        let mut stack_spans: [Range<u64>; MAX_STACK_BATCH_ADVISE_SPANS] =
            [const { 0u64..0u64 }; MAX_STACK_BATCH_ADVISE_SPANS];
        let mut count = 0usize;
        let mut overflow: Option<Vec<Range<u64>>> = None;

        for &(layer, expert) in experts {
            self.for_each_expert_file_range(layer, expert, &mut |range| {
                if let Some(ref mut vec) = overflow {
                    vec.push(range);
                } else if let Some(slot) = stack_spans.get_mut(count) {
                    *slot = range;
                    count += 1;
                } else {
                    let mut vec = Vec::with_capacity(MAX_STACK_BATCH_ADVISE_SPANS * 2);
                    vec.extend_from_slice(&stack_spans);
                    vec.push(range);
                    overflow = Some(vec);
                }
            });
        }

        if let Some(mut vec) = overflow {
            self.issue_coalesced_advice(&mut vec, advice)
        } else if let Some(active) = stack_spans.get_mut(..count) {
            self.issue_coalesced_advice(active, advice)
        } else {
            0
        }
    }

    /// Issue an OS-level `madvise` hint (`WillNeed` / `DontNeed`) for all weight parts of a single expert.
    pub fn advise_expert(&self, layer: LayerIdx, expert: ExpertId, advice: Advice) {
        let merged_spans = self.advise_expert_coalesced(layer, expert, advice);
        tracing::trace!(
            layer = layer.get(),
            expert = expert.get(),
            ?advice,
            merged_spans,
            "Issued coalesced advise_expert"
        );
    }

    /// Measure the physical read locality metrics for an expert bundle.
    ///
    /// Evaluates file span, fragmentation ratio, chunk count, and seek distances across separate,
    /// `packed_sb`, and `EXPERT_BUNDLE_PACKED` layouts (`L180.D`).
    ///
    /// # Errors
    /// Returns `StreamError` if tensor descriptors are missing.
    pub fn measure_read_locality(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
    ) -> Result<ReadLocalityReport> {
        let bundle = self.bundle(layer, expert)?;
        let total_bytes = bundle.total_bytes();
        let mut ranges: Vec<Range<u64>> = Vec::with_capacity(MAX_SINGLE_EXPERT_ADVISE_SPANS);
        self.for_each_expert_file_range(layer, expert, &mut |range| {
            ranges.push(range);
        });

        if ranges.is_empty() {
            return Ok(ReadLocalityReport {
                layer,
                expert,
                layout: self.layout,
                total_bytes,
                file_span_bytes: total_bytes,
                fragmentation_ratio: 1.0,
                chunk_count: 1,
                total_seek_distance: 0,
            });
        }

        let min_offset = ranges.iter().map(|r| r.start).min().ok_or_else(|| {
            StreamError::InvalidTrace("No tensor ranges found for locality".to_owned())
        })?;
        let max_offset = ranges.iter().map(|r| r.end).max().ok_or_else(|| {
            StreamError::InvalidTrace("No tensor ranges found for locality".to_owned())
        })?;
        let file_span_u64 = max_offset.saturating_sub(min_offset);
        let file_span_bytes = match usize::try_from(file_span_u64) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(%err, file_span_u64, "locality file_span_bytes exceeds usize::MAX");
                usize::MAX
            }
        };
        let u64_to_f64 = |val: u64| -> f64 {
            let [b0, b1, b2, b3, b4, b5, b6, b7] = val.to_le_bytes();
            f64::from(u32::from_le_bytes([b4, b5, b6, b7])) * U32_HIGH_SCALE_F64
                + f64::from(u32::from_le_bytes([b0, b1, b2, b3]))
        };
        let fragmentation_ratio = if total_bytes > 0 {
            u64_to_f64(file_span_u64) / u64_to_f64(total_bytes as u64)
        } else {
            1.0
        };

        let mut total_seek_u64 = 0u64;
        let mut chunk_count = 1usize;
        for pair in ranges.windows(2) {
            if let [prev, curr] = pair
                && prev.end != curr.start
            {
                chunk_count += 1;
                let dist = curr.start.abs_diff(prev.end);
                total_seek_u64 = total_seek_u64.saturating_add(dist);
            }
        }
        let total_seek_distance = match usize::try_from(total_seek_u64) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(%err, total_seek_u64, "locality total_seek_distance exceeds usize::MAX");
                usize::MAX
            }
        };

        Ok(ReadLocalityReport {
            layer,
            expert,
            layout: self.layout,
            total_bytes,
            file_span_bytes,
            fragmentation_ratio,
            chunk_count,
            total_seek_distance,
        })
    }

    /// Return the 64-bit physical file byte offset (`LBA` order) of `(layer, expert)` in the safetensors archive (`L83.A.7`).
    ///
    /// # Errors
    /// Returns [`StreamError`] if the expert tensor descriptor or row range is missing.
    pub fn bundle_offset_bytes_u64(&self, layer: LayerIdx, expert: ExpertId) -> Result<u64> {
        let mut first_offset: Option<u64> = None;
        self.for_each_expert_file_range(layer, expert, &mut |range| {
            if first_offset.is_none() {
                first_offset = Some(range.start);
            }
        });
        first_offset.ok_or(StreamError::ExpertNotFound { layer, expert })
    }

    /// Return the physical file byte offset (`LBA` order) of `(layer, expert)` in the safetensors archive (`L83.A.7`).
    ///
    /// # Errors
    /// Returns [`StreamError`] if the expert tensor descriptor or row range is missing or exceeds `usize`.
    pub fn bundle_offset_bytes(&self, layer: LayerIdx, expert: ExpertId) -> Result<usize> {
        let offset_u64 = self.bundle_offset_bytes_u64(layer, expert)?;
        usize::try_from(offset_u64).map_err(|err| {
            StreamError::Core(flm_common::Error::Tensor(format!(
                "Expert ({}, {}) file offset {offset_u64} exceeds usize: {err}",
                layer.get(),
                expert.get()
            )))
        })
    }
}

#[cfg(test)]
mod tests {
    use flm_common::{DType, ExpertId, LayerIdx};
    use flm_safetensors::{
        COMPONENT_SUFFIXES_UP_FIRST, EXPERT_BUNDLE_ALIGNMENT, repack_safetensors_in_place,
    };

    use super::super::{BundleReadBackend, ExpertStore};
    use crate::error::Result;

    const TEST_EXPERTS: usize = 4;
    const TEST_SLICE_BYTES: [usize; 9] = [
        16_384, 2_048, 2_048, 16_384, 2_048, 2_048, 16_384, 4_096, 4_096,
    ];
    const TEST_BUNDLE_BYTES: usize = 65_536;

    #[test]
    fn test_expert_store_auto_detects_separate_and_packed_backends() -> Result<()> {
        let dir_path = std::env::temp_dir().join(format!(
            "flm-stream-locality-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir_path).map_err(flm_common::Error::Io)?;
        let sep_path = dir_path.join("sep.safetensors");
        let packed_path = dir_path.join("packed.safetensors");

        let mut root = serde_json::Map::new();
        let mut cursor = 0u64;
        let mut payload = Vec::new();
        for (comp_idx, (&suffix, &slice_len)) in COMPONENT_SUFFIXES_UP_FIRST
            .iter()
            .zip(TEST_SLICE_BYTES.iter())
            .enumerate()
        {
            let total = (TEST_EXPERTS * slice_len) as u64;
            let begin = cursor;
            cursor += total;
            root.insert(
                format!("model.layers.0.mlp.experts.{suffix}"),
                serde_json::json!({
                    "dtype": DType::U8.as_safetensors_str(),
                    "shape": [TEST_EXPERTS, slice_len],
                    "data_offsets": [begin, cursor],
                }),
            );
            for exp in 0..TEST_EXPERTS {
                let fill = ((comp_idx * 17 + exp * 3) & 0xFF).to_le_bytes()[0];
                payload.extend(std::iter::repeat_n(fill, slice_len));
            }
        }
        let mut json_bytes = serde_json::to_vec(&root)
            .map_err(|e| flm_common::Error::Header(format!("json error: {e}")))?;
        let align_usize = usize::try_from(EXPERT_BUNDLE_ALIGNMENT).unwrap_or(16_384);
        let hdr_len = align_usize.saturating_sub(8);
        json_bytes.resize(hdr_len, b' ');
        let mut file_bytes = Vec::with_capacity(align_usize + payload.len());
        file_bytes.extend_from_slice(&(hdr_len as u64).to_le_bytes());
        file_bytes.extend_from_slice(&json_bytes);
        file_bytes.extend_from_slice(&payload);
        std::fs::write(&sep_path, &file_bytes).map_err(flm_common::Error::Io)?;
        std::fs::copy(&sep_path, &packed_path).map_err(flm_common::Error::Io)?;

        let receipt = repack_safetensors_in_place(&packed_path)?;
        assert!(receipt.layers_repacked > 0);

        let sep_store = ExpertStore::open(&sep_path)?;
        assert!(matches!(
            sep_store.bundle_read_backend(),
            BundleReadBackend::SeparateVectoredPinnedScales(_)
        ));
        assert_eq!(sep_store.io_syscalls_per_expert(), 1);

        let packed_store = ExpertStore::open(&packed_path)?;
        assert!(matches!(
            packed_store.bundle_read_backend(),
            BundleReadBackend::PackedDirect(_)
        ));
        assert_eq!(packed_store.io_syscalls_per_expert(), 1);

        let st_packed = std::sync::Arc::new(flm_safetensors::SafeTensors::open(&packed_path)?);
        let packed_from_new = ExpertStore::new(std::sync::Arc::clone(&st_packed));
        assert_eq!(
            packed_from_new.layout(),
            flm_common::ExpertLayout::ContiguousBundle
        );
        assert!(
            matches!(
                packed_from_new.bundle_read_backend(),
                BundleReadBackend::PackedSafeTensors
            ),
            "ExpertStore::new must detect EXPERT_BUNDLE_PACKED metadata and use PackedSafeTensors"
        );
        assert_eq!(packed_from_new.io_syscalls_per_expert(), 1);

        let mut sep_buf = vec![0u8; TEST_BUNDLE_BYTES];
        let mut packed_buf = vec![0u8; TEST_BUNDLE_BYTES];
        let mut packed_st_buf = vec![0u8; TEST_BUNDLE_BYTES];
        for exp in 0..TEST_EXPERTS {
            let sep_rep =
                sep_store.load_bundle_into(LayerIdx::new(0), ExpertId::new(exp), &mut sep_buf)?;
            assert_eq!(sep_rep.logical_vectored_calls, 1);
            assert_eq!(sep_rep.iovec_count, 3);
            assert_eq!(sep_rep.disk_syscalls_for_scales_and_biases, 0);

            let pk_rep = packed_store.load_bundle_into(
                LayerIdx::new(0),
                ExpertId::new(exp),
                &mut packed_buf,
            )?;
            assert_eq!(pk_rep.logical_vectored_calls, 1);
            assert_eq!(pk_rep.iovec_count, 1);
            assert_eq!(sep_buf, packed_buf);

            let st_rep = packed_from_new.load_bundle_into(
                LayerIdx::new(0),
                ExpertId::new(exp),
                &mut packed_st_buf,
            )?;
            assert_eq!(st_rep.logical_vectored_calls, 1);
            assert_eq!(st_rep.iovec_count, 1);
            assert_eq!(sep_buf, packed_st_buf);
        }
        std::fs::remove_dir_all(&dir_path).map_err(flm_common::Error::Io)?;
        Ok(())
    }
}
