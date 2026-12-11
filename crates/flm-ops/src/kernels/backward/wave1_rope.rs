//! Wave 1 (`L74.C.3`) `RoPE` and 3D `M-RoPE` backward kernels (`rope_backward`, `mrope_backward`)
//! with dual WGSL GPU and CPU reference implementations (`docs/design/training_and_quant.md` §4.3).

use std::sync::Arc;

use flm_common::{Error, Result};
use gpu_compute::{device::ComputeDevice, dispatch::Dispatch};

use super::wave1::{
    BACKWARD_WAVE1_WORKGROUP_SIZE, ENTRY_ROPE_BACKWARD, ID_ROPE_BACKWARD, Wave1BackwardParams,
    checked_prefix, compile_wave1_kernel, exact_f32, gpu_from_f32, gpu_from_u32, gpu_zeros_f32,
    gpu_zeros_u32,
};
use crate::kernels::{dispatch_kernel_sync, rope::RopeLayout};

/// Number of position planes in 3D `M-RoPE` (`temporal`, `height`, `width`).
const MROPE_PLANES: usize = 3;
/// `rope_backward_kernel` flag bit selecting the `NeoX` half-split pairing.
const FLAG_NEOX: u32 = 1;
/// `rope_backward_kernel` flag bit selecting 3D `M-RoPE` positions.
const FLAG_MROPE: u32 = 1 << 1;
/// Bit offset of the 8-bit `rotary_dim` field packed into [`Wave1BackwardParams::flags`].
const ROTARY_DIM_FLAG_SHIFT: u32 = 8;
/// Bit offset of the 8-bit temporal `M-RoPE` section packed into [`Wave1BackwardParams::flags`].
const SECTION0_FLAG_SHIFT: u32 = 16;
/// Bit offset of the 8-bit height `M-RoPE` section packed into [`Wave1BackwardParams::flags`].
const SECTION1_FLAG_SHIFT: u32 = 24;
/// Width of every field packed into [`Wave1BackwardParams::flags`].
const FLAG_FIELD_MASK: u32 = 0xFF;

/// Tensor geometry and rotation parameters shared by `rope_backward` and `mrope_backward`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeBackwardSpec {
    /// Number of tokens (`total_tokens`).
    pub total_tokens: usize,
    /// Number of heads per token.
    pub num_heads: usize,
    /// Dimension per head.
    pub head_dim: usize,
    /// Rotated width (`rotary_dim <= head_dim`, even).
    pub rotary_dim: usize,
    /// Base frequency `theta`.
    pub theta: f32,
    /// Coordinate pairing layout (`Interleaved` rotates the head suffix, `NeoX` the prefix halves).
    pub layout: RopeLayout,
}

impl RopeBackwardSpec {
    /// Total element count `total_tokens * num_heads * head_dim`, after validating the geometry.
    fn validated_total(self, dy_len: usize, kernel: &str) -> Result<usize> {
        let total = self.total_tokens * self.num_heads * self.head_dim;
        if dy_len < total || self.rotary_dim > self.head_dim || !self.rotary_dim.is_multiple_of(2) {
            return Err(Error::InvalidShape(format!(
                "{kernel}: invalid dimensions (dy len {dy_len}, total {total}, rotary_dim {}, head_dim {})",
                self.rotary_dim, self.head_dim
            )));
        }
        Ok(total)
    }

    /// Inverse frequency `theta^(-2p / rotary_dim)` for every rotated pair `p`.
    fn inverse_frequencies(self) -> Result<Vec<f32>> {
        let rotary_dim_f32 = exact_f32(self.rotary_dim)?;
        (0..self.rotary_dim.div_euclid(2))
            .map(|pair| Ok(self.theta.powf(-(exact_f32(2 * pair)? / rotary_dim_f32))))
            .collect()
    }

    /// `(total_tokens, num_heads, head_dim, rotary_dim)` as push-constant `u32` values.
    fn u32_dims(self) -> Result<(u32, u32, u32, u32)> {
        let to_u32 = |value: usize, name: &str| {
            u32::try_from(value)
                .map_err(|err| Error::Compute(format!("rope_backward: {name} overflow: {err}")))
        };
        Ok((
            to_u32(self.total_tokens, "total_tokens")?,
            to_u32(self.num_heads, "num_heads")?,
            to_u32(self.head_dim, "head_dim")?,
            to_u32(self.rotary_dim, "rotary_dim")?,
        ))
    }

    /// `FLAG_NEOX` when the layout is `NeoX`, `0` otherwise.
    const fn layout_flag(self) -> u32 {
        match self.layout {
            RopeLayout::NeoX => FLAG_NEOX,
            RopeLayout::Interleaved => 0,
        }
    }
}

fn rope_bounds_error(kernel: &str) -> Error {
    Error::InvalidShape(format!("{kernel}: rotated pair range exceeds head_dim"))
}

/// Inverse rotation of one `(x0, x1)` pair: `dx = R(angle)^T dy`.
#[inline]
fn rotate_pair_inverse(dx0: &mut f32, dx1: &mut f32, dy0: f32, dy1: f32, angle: f32) {
    let (sin, cos) = angle.sin_cos();
    *dx0 = dy0 * cos + dy1 * sin;
    *dx1 = -dy0 * sin + dy1 * cos;
}

/// Apply the inverse rotation of every pair in one head, using one angle per pair.
fn apply_inverse_rope_head(
    grad_head: &mut [f32],
    upstream_head: &[f32],
    angles: &[f32],
    spec: RopeBackwardSpec,
) -> Result<()> {
    const KERNEL: &str = "rope_backward_cpu";
    match spec.layout {
        RopeLayout::NeoX => {
            let half = angles.len();
            let (grad_lo, grad_hi) = grad_head
                .get_mut(..spec.rotary_dim)
                .and_then(|rotated| rotated.split_at_mut_checked(half))
                .ok_or_else(|| rope_bounds_error(KERNEL))?;
            let (upstream_lo, upstream_hi) = upstream_head
                .get(..spec.rotary_dim)
                .and_then(|rotated| rotated.split_at_checked(half))
                .ok_or_else(|| rope_bounds_error(KERNEL))?;
            let pairs = grad_lo.iter_mut().zip(grad_hi.iter_mut());
            for (((dx0, dx1), (&dy0, &dy1)), &angle) in
                pairs.zip(upstream_lo.iter().zip(upstream_hi)).zip(angles)
            {
                rotate_pair_inverse(dx0, dx1, dy0, dy1, angle);
            }
        }
        RopeLayout::Interleaved => {
            let start = spec.head_dim - spec.rotary_dim;
            let grad_rotated = grad_head
                .get_mut(start..)
                .ok_or_else(|| rope_bounds_error(KERNEL))?;
            let upstream_rotated = upstream_head
                .get(start..)
                .ok_or_else(|| rope_bounds_error(KERNEL))?;
            for (([dx0, dx1], &[dy0, dy1]), &angle) in grad_rotated
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(upstream_rotated.as_chunks::<2>().0.iter())
                .zip(angles)
            {
                rotate_pair_inverse(dx0, dx1, dy0, dy1, angle);
            }
        }
    }
    Ok(())
}

/// Shared CPU driver: rotates every head of every token, where pair `p` of token `t` sits at
/// position `position_of(t, p)` and angle `position * theta^(-2p / rotary_dim)`.
fn rope_backward_cpu_with<F>(
    dy: &[f32],
    spec: RopeBackwardSpec,
    kernel: &str,
    mut position_of: F,
) -> Result<Vec<f32>>
where
    F: FnMut(usize, usize) -> Result<f32>,
{
    let total = spec.validated_total(dy.len(), kernel)?;
    let upstream = checked_prefix(dy, total, kernel)?;
    let mut dx = upstream.to_vec();
    let token_stride = spec.num_heads * spec.head_dim;
    if total == 0 || token_stride == 0 {
        return Ok(dx);
    }
    let inv_freq = spec.inverse_frequencies()?;
    let mut angles = vec![0.0_f32; inv_freq.len()];
    let tokens = dx
        .chunks_exact_mut(token_stride)
        .zip(upstream.chunks_exact(token_stride));
    for (token, (dx_token, dy_token)) in tokens.enumerate() {
        for (pair, (angle, &freq)) in angles.iter_mut().zip(&inv_freq).enumerate() {
            *angle = position_of(token, pair)? * freq;
        }
        let heads = dx_token
            .chunks_exact_mut(spec.head_dim)
            .zip(dy_token.chunks_exact(spec.head_dim));
        for (dx_head, dy_head) in heads {
            apply_inverse_rope_head(dx_head, dy_head, &angles, spec)?;
        }
    }
    Ok(dx)
}

/// CPU reference for `rope_backward` (supports partial `rotary_dim <= head_dim` and both `Interleaved` / `NeoX` layouts).
///
/// Token `t` is rotated at position `pos_offset + t`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if dimensions or buffer sizes are invalid.
pub fn rope_backward_cpu(
    dy: &[f32],
    pos_offset: usize,
    spec: RopeBackwardSpec,
) -> Result<Vec<f32>> {
    rope_backward_cpu_with(dy, spec, "rope_backward_cpu", |token, _pair| {
        exact_f32(pos_offset + token)
    })
}

/// GPU implementation of `rope_backward`.
///
/// # Errors
///
/// Returns [`Error::Compute`] if GPU execution fails.
pub fn rope_backward_gpu(
    device: &Arc<dyn ComputeDevice>,
    dy: &[f32],
    pos_offset: usize,
    spec: RopeBackwardSpec,
) -> Result<Vec<f32>> {
    const KERNEL: &str = "rope_backward_gpu";
    let kernel = compile_wave1_kernel(device.as_ref(), ID_ROPE_BACKWARD, ENTRY_ROPE_BACKWARD)?;
    let total = spec.total_tokens * spec.num_heads * spec.head_dim;
    let upstream_gpu = gpu_from_f32(device, checked_prefix(dy, total, KERNEL)?)?;
    let input_grad_gpu = gpu_zeros_f32(device, total)?;
    let dummy_floats = gpu_zeros_f32(device, 1)?;
    let dummy_words = gpu_zeros_u32(device, 1)?;

    let (tok_u32, heads_u32, dim_u32, rot_u32) = spec.u32_dims()?;
    let flags = spec.layout_flag() | ((rot_u32 & FLAG_FIELD_MASK) << ROTARY_DIM_FLAG_SHIFT);
    let params = Wave1BackwardParams {
        dim0: tok_u32,
        dim1: heads_u32,
        dim2: dim_u32,
        flags,
        scalar0: spec.theta,
        scalar1: exact_f32(pos_offset)?,
        scalar2: 0.0,
        scalar3: 0.0,
    };

    let total_heads = tok_u32 * heads_u32;
    dispatch_kernel_sync(
        device.as_ref(),
        kernel.as_ref(),
        Dispatch::linear(total_heads.div_ceil(BACKWARD_WAVE1_WORKGROUP_SIZE)),
        &[
            &upstream_gpu,
            &dummy_floats,
            &dummy_floats,
            &dummy_words,
            &input_grad_gpu,
            &dummy_floats,
            &dummy_floats,
        ],
        &params,
    )?;

    input_grad_gpu.read_f32()
}

/// CPU reference for 3D `M-RoPE` backward (`mrope_backward_cpu`), including partial `rotary_dim` and `NeoX` / `Interleaved` layouts.
///
/// `positions_3d` is laid out plane-major as `[3 * total_tokens]`; pair `p` reads the temporal,
/// height, or width plane selected by `section`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if dimensions or `positions_3d` (`[3 * total_tokens]`) are invalid.
pub fn mrope_backward_cpu(
    dy: &[f32],
    positions_3d: &[u32],
    section: [u32; 3],
    spec: RopeBackwardSpec,
) -> Result<Vec<f32>> {
    const KERNEL: &str = "mrope_backward_cpu";
    let planes = checked_prefix(positions_3d, MROPE_PLANES * spec.total_tokens, KERNEL)?;
    let [section0, section1, _] = section;
    let sec0 = usize::try_from(section0)
        .map_err(|err| Error::InvalidShape(format!("{KERNEL}: section[0]: {err}")))?;
    let sec1 = usize::try_from(section1)
        .map_err(|err| Error::InvalidShape(format!("{KERNEL}: section[1]: {err}")))?;
    rope_backward_cpu_with(dy, spec, KERNEL, |token, pair| {
        let plane = usize::from(pair >= sec0) + usize::from(pair >= sec0 + sec1);
        let position = planes
            .get(plane * spec.total_tokens + token)
            .copied()
            .ok_or_else(|| Error::InvalidShape(format!("{KERNEL}: positions_3d too short")))?;
        let position = usize::try_from(position)
            .map_err(|err| Error::InvalidShape(format!("{KERNEL}: position {position}: {err}")))?;
        exact_f32(position)
    })
}

/// GPU implementation of 3D `M-RoPE` backward (`mrope_backward_gpu`).
///
/// # Errors
///
/// Returns [`Error::Compute`] if GPU execution fails.
pub fn mrope_backward_gpu(
    device: &Arc<dyn ComputeDevice>,
    dy: &[f32],
    positions_3d: &[u32],
    section: [u32; 3],
    spec: RopeBackwardSpec,
) -> Result<Vec<f32>> {
    const KERNEL: &str = "mrope_backward_gpu";
    let kernel = compile_wave1_kernel(device.as_ref(), ID_ROPE_BACKWARD, ENTRY_ROPE_BACKWARD)?;
    let total = spec.total_tokens * spec.num_heads * spec.head_dim;
    let upstream_gpu = gpu_from_f32(device, checked_prefix(dy, total, KERNEL)?)?;
    let positions_gpu = gpu_from_u32(device, positions_3d)?;
    let input_grad_gpu = gpu_zeros_f32(device, total)?;
    let dummy_floats = gpu_zeros_f32(device, 1)?;

    let (tok_u32, heads_u32, dim_u32, rot_u32) = spec.u32_dims()?;
    let [section0, section1, _] = section;
    let flags = spec.layout_flag()
        | FLAG_MROPE
        | ((rot_u32 & FLAG_FIELD_MASK) << ROTARY_DIM_FLAG_SHIFT)
        | ((section0 & FLAG_FIELD_MASK) << SECTION0_FLAG_SHIFT)
        | ((section1 & FLAG_FIELD_MASK) << SECTION1_FLAG_SHIFT);
    let params = Wave1BackwardParams {
        dim0: tok_u32,
        dim1: heads_u32,
        dim2: dim_u32,
        flags,
        scalar0: spec.theta,
        scalar1: 0.0,
        scalar2: 0.0,
        scalar3: 0.0,
    };

    let total_heads = tok_u32 * heads_u32;
    dispatch_kernel_sync(
        device.as_ref(),
        kernel.as_ref(),
        Dispatch::linear(total_heads.div_ceil(BACKWARD_WAVE1_WORKGROUP_SIZE)),
        &[
            &upstream_gpu,
            &dummy_floats,
            &dummy_floats,
            &positions_gpu,
            &input_grad_gpu,
            &dummy_floats,
            &dummy_floats,
        ],
        &params,
    )?;

    input_grad_gpu.read_f32()
}
