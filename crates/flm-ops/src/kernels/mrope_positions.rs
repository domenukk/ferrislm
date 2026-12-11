//! M-RoPE 3D position coordinate generation kernel (`mrope_positions`).
//!
//! Generates `(temporal, height, width)` coordinate triples per token in multimodal prefill,
//! matching the Qwen2/2.5-VL positional indexing specification.

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

use crate::tensor::GpuTensor;

/// Kernel identifier for M-RoPE position computation.
pub const ID_MROPE_POSITIONS: KernelId = KernelId::new("mrope_positions");

/// Entry point function in `mrope_positions.tmpl.wgsl`.
pub const MROPE_POSITIONS_ENTRY: &str = "mrope_positions_kernel";

/// Default workgroup size for `mrope_positions.tmpl.wgsl`.
pub const MROPE_POSITIONS_WORKGROUP_SIZE: u32 = 256;

/// Segment modality kind for M-RoPE coordinate generation.
pub const MROPE_SEGMENT_KIND_TEXT: u32 = 0;
/// Media segment modality kind.
pub const MROPE_SEGMENT_KIND_MEDIA: u32 = 1;

/// Error message when total tokens exceeds u32 capacity.
const ERR_TOTAL_TOKENS_OVERFLOW: &str = "total_tokens exceeds u32 capacity";
/// Error message when num segments exceeds u32 capacity.
const ERR_NUM_SEGMENTS_OVERFLOW: &str = "num_segments exceeds u32 capacity";
/// Error message when out positions buffer length is invalid.
const ERR_OUT_BUFFER_LENGTH_MISMATCH: &str =
    "out_positions buffer length does not match total_tokens * 3";

/// Push constant parameters for `mrope_positions` kernel.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct MropeParams {
    /// Total number of tokens in the sequence.
    pub total_tokens: u32,
    /// Total number of segment descriptors.
    pub num_segments: u32,
}

/// GPU segment descriptor for M-RoPE coordinate expansion.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable, ShaderType)]
pub struct MropeSegment {
    /// Start token index in the global sequence.
    pub token_start: u32,
    /// Number of tokens in this segment.
    pub token_count: u32,
    /// Base position coordinate offset.
    pub base_pos: u32,
    /// Segment kind (0 = Text/Repeat, 1 = Media).
    pub kind: u32,
    /// Temporal grid dimension (1 for text or image).
    pub grid_t: u32,
    /// Vertical grid dimension (1 for text).
    pub grid_h: u32,
    /// Horizontal grid dimension (1 for text).
    pub grid_w: u32,
    /// Explicit 4-byte padding for 16-byte struct alignment.
    pub pad: u32,
}

impl MropeSegment {
    /// Create a text or repeat segment descriptor.
    #[must_use]
    pub const fn text(token_start: u32, token_count: u32, base_pos: u32) -> Self {
        Self {
            token_start,
            token_count,
            base_pos,
            kind: MROPE_SEGMENT_KIND_TEXT,
            grid_t: 1,
            grid_h: 1,
            grid_w: 1,
            pad: 0,
        }
    }

    /// Create a media segment descriptor.
    #[must_use]
    pub const fn media(
        token_start: u32,
        base_pos: u32,
        grid_t: u32,
        grid_h: u32,
        grid_w: u32,
    ) -> Self {
        let token_count = grid_t.saturating_mul(grid_h).saturating_mul(grid_w);
        Self {
            token_start,
            token_count,
            base_pos,
            kind: MROPE_SEGMENT_KIND_MEDIA,
            grid_t,
            grid_h,
            grid_w,
            pad: 0,
        }
    }
}

/// Exact CPU reference for generating M-RoPE `(t, h, w)` triples.
///
/// # Errors
///
/// Returns an error if `out_positions.len != total_tokens`.
pub fn mrope_positions_cpu(
    segments: &[MropeSegment],
    total_tokens: usize,
    out_positions: &mut [[u32; 3]],
) -> Result<()> {
    if out_positions.len() != total_tokens {
        return Err(Error::InvalidShape(
            ERR_OUT_BUFFER_LENGTH_MISMATCH.to_owned(),
        ));
    }

    for (token_idx, out_coord) in out_positions.iter_mut().enumerate() {
        let tid = u32::try_from(token_idx)
            .map_err(|e| Error::Compute(format!("{ERR_TOTAL_TOKENS_OVERFLOW}: {e}")))?;

        let mut matched_seg = None;
        for seg in segments {
            if tid >= seg.token_start && tid < seg.token_start.saturating_add(seg.token_count) {
                matched_seg = Some(seg);
                break;
            }
        }

        let default_seg = MropeSegment::text(0, 0, 0);
        let seg = matched_seg.unwrap_or(&default_seg);
        let local_idx = tid.saturating_sub(seg.token_start);

        if seg.kind == MROPE_SEGMENT_KIND_TEXT {
            let pos = seg.base_pos.saturating_add(local_idx);
            *out_coord = [pos, pos, pos];
        } else {
            let gw = seg.grid_w.max(1);
            let gh = seg.grid_h.max(1);
            let w = local_idx % gw;
            let rem = local_idx.div_euclid(gw);
            let h = rem % gh;
            let t = rem.div_euclid(gh);

            *out_coord = [
                seg.base_pos.saturating_add(t),
                seg.base_pos.saturating_add(h),
                seg.base_pos.saturating_add(w),
            ];
        }
    }

    Ok(())
}

/// Exact CPU reference for generating flat M-RoPE `[len * 3]` `u32` positions.
///
/// # Errors
///
/// Returns an error if `out_flat.len != total_tokens * 3`.
pub fn mrope_positions_flat_cpu(
    segments: &[MropeSegment],
    total_tokens: usize,
    out_flat: &mut [u32],
) -> Result<()> {
    if out_flat.len() != total_tokens.saturating_mul(3) {
        return Err(Error::InvalidShape(
            ERR_OUT_BUFFER_LENGTH_MISMATCH.to_owned(),
        ));
    }

    for (token_idx, out_chunk) in out_flat.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let tid = u32::try_from(token_idx)
            .map_err(|e| Error::Compute(format!("{ERR_TOTAL_TOKENS_OVERFLOW}: {e}")))?;

        let mut matched_seg = None;
        for seg in segments {
            if tid >= seg.token_start && tid < seg.token_start.saturating_add(seg.token_count) {
                matched_seg = Some(seg);
                break;
            }
        }

        let default_seg = MropeSegment::text(0, 0, 0);
        let seg = matched_seg.unwrap_or(&default_seg);
        let local_idx = tid.saturating_sub(seg.token_start);

        if seg.kind == MROPE_SEGMENT_KIND_TEXT {
            let pos = seg.base_pos.saturating_add(local_idx);
            out_chunk.copy_from_slice(&[pos, pos, pos]);
        } else {
            let gw = seg.grid_w.max(1);
            let gh = seg.grid_h.max(1);
            let w = local_idx % gw;
            let rem = local_idx.div_euclid(gw);
            let h = rem % gh;
            let t = rem.div_euclid(gh);

            out_chunk.copy_from_slice(&[
                seg.base_pos.saturating_add(t),
                seg.base_pos.saturating_add(h),
                seg.base_pos.saturating_add(w),
            ]);
        }
    }

    Ok(())
}

/// Dispatch `mrope_positions` GPU kernel.
///
/// # Errors
///
/// Returns an error if kernel execution fails or parameter dimensions overflow.
pub fn mrope_positions_gpu(
    kernel: &dyn ComputeKernel,
    segments: &GpuTensor,
    out_positions: &GpuTensor,
    total_tokens: usize,
    num_segments: usize,
) -> Result<()> {
    let params = MropeParams {
        total_tokens: u32::try_from(total_tokens)
            .map_err(|e| Error::Compute(format!("{ERR_TOTAL_TOKENS_OVERFLOW}: {e}")))?,
        num_segments: u32::try_from(num_segments)
            .map_err(|e| Error::Compute(format!("{ERR_NUM_SEGMENTS_OVERFLOW}: {e}")))?,
    };

    let workgroup_count = params.total_tokens.div_ceil(MROPE_POSITIONS_WORKGROUP_SIZE);
    let grid = Dispatch::new(workgroup_count.max(1), 1, 1);

    crate::kernels::dispatch_kernel_sync(
        segments.device().as_ref(),
        kernel,
        grid,
        &[segments, out_positions],
        &params,
    )
}
