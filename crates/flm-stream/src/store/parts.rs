//! Per-projection spans of an up-first expert bundle for parallel positional reads (`L165.E.2`).
//!
//! An up-first bundle stores `up`, `gate`, then `down`, each as `weight`, `scales`, `biases`. On a
//! positional-read (`pread`) source each part is a separate file range, so reading one bundle is a
//! chain of up to nine dependent reads. Splitting it into its three projection spans lets
//! independent workers read the spans concurrently and write them into disjoint slot ranges.

use std::ops::Range;

use super::{ExpertId, ExpertStore, LayerIdx, Projection, WeightPart};
use crate::error::{Result, StreamError};

/// Projections of an up-first expert bundle, in slot order.
pub const BUNDLE_PROJECTIONS: [Projection; 3] =
    [Projection::Up, Projection::Gate, Projection::Down];

/// Parts of one projection in bundle order; only the weight is required.
const PROJECTION_PARTS: [(WeightPart, bool); 3] = [
    (WeightPart::Weight, true),
    (WeightPart::Scales, false),
    (WeightPart::Biases, false),
];

/// One projection's share of an up-first expert bundle: the file ranges it reads and the slot
/// bytes they fill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundlePartSpan {
    /// Projection these ranges belong to.
    pub projection: Projection,
    /// Byte offset of this projection inside the up-first bundle, and therefore inside its slot.
    pub bundle_offset: usize,
    /// Total bytes of the present ranges.
    pub len: usize,
    /// File ranges of the weight, scales, and biases parts; absent optional parts are `None`.
    pub ranges: [Option<Range<u64>>; 3],
}

impl BundlePartSpan {
    /// Slot byte range this span fills.
    #[must_use]
    pub const fn slot_range(&self) -> Range<usize> {
        self.bundle_offset..self.bundle_offset.saturating_add(self.len)
    }
}

fn range_len(range: &Range<u64>) -> Result<usize> {
    usize::try_from(range.end.saturating_sub(range.start)).map_err(|err| {
        StreamError::Core(flm_common::Error::Tensor(format!(
            "expert slice size overflow: {err}"
        )))
    })
}

fn checked_add(lhs: usize, rhs: usize) -> Result<usize> {
    lhs.checked_add(rhs).ok_or_else(|| {
        StreamError::Core(flm_common::Error::Tensor(
            "expert bundle size overflow".to_owned(),
        ))
    })
}

impl ExpertStore {
    /// Splits the up-first bundle of `(layer, expert)` into its three projection spans, in slot
    /// order, with contiguous `bundle_offset`s that sum to the bundle size.
    ///
    /// # Errors
    /// Returns [`StreamError::ExpertNotFound`] if a required weight part is missing, or a size
    /// error if a range does not fit in `usize`.
    pub fn bundle_part_spans(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
    ) -> Result<[BundlePartSpan; 3]> {
        let mut spans = BUNDLE_PROJECTIONS.map(|projection| BundlePartSpan {
            projection,
            bundle_offset: 0,
            len: 0,
            ranges: [None, None, None],
        });
        let mut bundle_offset = 0usize;
        for span in &mut spans {
            span.bundle_offset = bundle_offset;
            for (dst, (part, required)) in span.ranges.iter_mut().zip(PROJECTION_PARTS) {
                match self.expert_part_range(layer, expert, span.projection, part) {
                    Ok(range) => {
                        span.len = checked_add(span.len, range_len(&range)?)?;
                        *dst = Some(range);
                    }
                    Err(err) if required => {
                        tracing::error!(?layer, ?expert, projection = ?span.projection, ?part, error = %err, "required expert slice missing for pread bundle read");
                        return Err(StreamError::ExpertNotFound { layer, expert });
                    }
                    Err(err) => {
                        tracing::trace!(?layer, ?expert, projection = ?span.projection, ?part, error = %err, "optional expert slice not present; skipping");
                    }
                }
            }
            bundle_offset = checked_add(bundle_offset, span.len)?;
        }
        Ok(spans)
    }

    /// Positional-reads the ranges of `span` back to back into `dst`, which must hold exactly
    /// `span.len` bytes.
    ///
    /// # Errors
    /// Returns [`StreamError::SlotTooSmall`] if `dst` does not match `span.len`, or the source
    /// read error.
    pub fn read_part_span(&self, span: &BundlePartSpan, dst: &mut [u8]) -> Result<()> {
        if dst.len() != span.len {
            return Err(StreamError::SlotTooSmall {
                slot_bytes: dst.len(),
                bundle_bytes: span.len,
            });
        }
        let mut offset = 0usize;
        let mut iter = span.ranges.iter().flatten().peekable();
        while let Some(first) = iter.next() {
            let mut file_end = first.end;
            let mut chunk_len = range_len(first)?;
            while let Some(next_range) = iter.next_if(|r| r.start == file_end) {
                chunk_len = checked_add(chunk_len, range_len(next_range)?)?;
                file_end = next_range.end;
            }
            let next = checked_add(offset, chunk_len)?;
            let target = dst.get_mut(offset..next).ok_or(StreamError::SlotTooSmall {
                slot_bytes: span.len,
                bundle_bytes: next,
            })?;
            self.safetensors
                .source()
                .read_exact_at_u64(first.start, target)
                .map_err(StreamError::Core)?;
            offset = next;
        }
        Ok(())
    }
}
