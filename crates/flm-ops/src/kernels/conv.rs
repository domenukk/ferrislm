//! Causal depthwise short 1D convolution kernels with `SiLU` activation.

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

/// Kernel identifier for short conv1d decode.
pub const ID_SHORT_CONV1D_DECODE: KernelId = KernelId::new("short_conv1d_decode");
/// Kernel identifier for short conv1d prefill.
pub const ID_SHORT_CONV1D_PREFILL: KernelId = KernelId::new("short_conv1d_prefill");

use crate::{kernels::elementwise::silu_cpu, tensor::GpuTensor};

/// Kernel size for short conv (4).
pub const SHORT_CONV_KERNEL_SIZE: usize = 4;
/// State history length per channel (3 = `kernel_size - 1`).
pub const SHORT_CONV_STATE_LEN: usize = 3;

/// `@workgroup_size` of `conv.wgsl` (`short_conv1d_decode_kernel`,
/// `short_conv1d_prefill_kernel`): one thread per channel.
///
/// The registry compiles the template with this value; every host-side dispatch must size its
/// grid as `channels.div_ceil(CONV_WORKGROUP_SIZE)`.
pub const CONV_WORKGROUP_SIZE: u32 = 256;

/// Push constant parameters for short conv1d decode and prefill.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct ConvParams {
    /// Number of channels.
    pub channels: u32,
    /// Number of tokens in sequence (1 for decode, T for prefill).
    pub seq_len: u32,
}

/// Exact CPU reference for causal depthwise short conv decode.
///
/// Shapes:
/// - `x`: `[channels]`
/// - `weight`: `[channels, 4]`
/// - `state`: `[channels, 3]` (modified in place)
/// - `out`: `[channels]`
///
/// # Panics
///
/// Panics if the lengths of `weight`, `state`, or `out` do not match the expected dimensions for `x.len` channels.
pub fn short_conv1d_decode_cpu(x: &[f32], weight: &[f32], state: &mut [f32], out: &mut [f32]) {
    let channels = x.len();
    assert_eq!(weight.len(), channels * SHORT_CONV_KERNEL_SIZE);
    assert_eq!(state.len(), channels * SHORT_CONV_STATE_LEN);
    assert_eq!(out.len(), channels);

    for (c, (&cur, out_elem)) in x.iter().zip(out.iter_mut()).enumerate() {
        let s_base = c * SHORT_CONV_STATE_LEN;
        let w_base = c * SHORT_CONV_KERNEL_SIZE;

        if let (Some(s_chunk), Some(w_chunk)) = (
            state.get_mut(s_base..s_base + SHORT_CONV_STATE_LEN),
            weight.get(w_base..w_base + SHORT_CONV_KERNEL_SIZE),
        ) {
            let s0 = s_chunk.first().copied().unwrap_or(0.0);
            let s1 = s_chunk.get(1).copied().unwrap_or(0.0);
            let s2 = s_chunk.get(2).copied().unwrap_or(0.0);

            let w0 = w_chunk.first().copied().unwrap_or(0.0);
            let w1 = w_chunk.get(1).copied().unwrap_or(0.0);
            let w2 = w_chunk.get(2).copied().unwrap_or(0.0);
            let w3 = w_chunk.get(3).copied().unwrap_or(0.0);

            let dot = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
            *out_elem = silu_cpu(dot);

            if let Some(slot) = s_chunk.first_mut() {
                *slot = s1;
            }
            if let Some(slot) = s_chunk.get_mut(1) {
                *slot = s2;
            }
            if let Some(slot) = s_chunk.get_mut(2) {
                *slot = cur;
            }
        }
    }
}

/// Exact CPU reference for causal depthwise short conv prefill over T tokens.
///
/// Shapes:
/// - `x`: `[seq_len, channels]`
/// - `weight`: `[channels, 4]`
/// - `state`: `[channels, 3]` (initial state on entry, updated to final state on exit)
/// - `out`: `[seq_len, channels]`
///
/// # Panics
///
/// Panics if the input slices do not match the specified `seq_len` and `channels` dimensions.
pub fn short_conv1d_prefill_cpu(
    x: &[f32],
    weight: &[f32],
    state: &mut [f32],
    seq_len: usize,
    channels: usize,
    out: &mut [f32],
) {
    assert_eq!(x.len(), seq_len * channels);
    assert_eq!(weight.len(), channels * SHORT_CONV_KERNEL_SIZE);
    assert_eq!(state.len(), channels * SHORT_CONV_STATE_LEN);
    assert_eq!(out.len(), seq_len * channels);

    for c in 0..channels {
        let s_base = c * SHORT_CONV_STATE_LEN;
        let w_base = c * SHORT_CONV_KERNEL_SIZE;

        if let (Some(s_chunk), Some(w_chunk)) = (
            state.get_mut(s_base..s_base + SHORT_CONV_STATE_LEN),
            weight.get(w_base..w_base + SHORT_CONV_KERNEL_SIZE),
        ) {
            let w0 = w_chunk.first().copied().unwrap_or(0.0);
            let w1 = w_chunk.get(1).copied().unwrap_or(0.0);
            let w2 = w_chunk.get(2).copied().unwrap_or(0.0);
            let w3 = w_chunk.get(3).copied().unwrap_or(0.0);

            let mut s0 = s_chunk.first().copied().unwrap_or(0.0);
            let mut s1 = s_chunk.get(1).copied().unwrap_or(0.0);
            let mut s2 = s_chunk.get(2).copied().unwrap_or(0.0);

            for t in 0..seq_len {
                let cur = x.get(t * channels + c).copied().unwrap_or(0.0);
                let dot = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
                if let Some(out_slot) = out.get_mut(t * channels + c) {
                    *out_slot = silu_cpu(dot);
                }

                s0 = s1;
                s1 = s2;
                s2 = cur;
            }

            if let Some(slot) = s_chunk.first_mut() {
                *slot = s0;
            }
            if let Some(slot) = s_chunk.get_mut(1) {
                *slot = s1;
            }
            if let Some(slot) = s_chunk.get_mut(2) {
                *slot = s2;
            }
        }
    }
}

/// Dispatch causal short conv1d decode on GPU.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or dimension overflows `u32`.
pub fn short_conv1d_decode_gpu(
    kernel: &dyn ComputeKernel,
    in_x: &GpuTensor,
    weight: &GpuTensor,
    state: &GpuTensor,
    out: &GpuTensor,
) -> Result<()> {
    let channels = u32::try_from(in_x.numel())
        .map_err(|e| Error::Compute(format!("channels overflow: {e}")))?;
    let params = ConvParams {
        channels,
        seq_len: 1,
    };

    let grid_size = channels.div_ceil(CONV_WORKGROUP_SIZE);
    crate::kernels::dispatch_kernel_sync(
        in_x.device().as_ref(),
        kernel,
        Dispatch::linear(grid_size),
        &[in_x, weight, state, out],
        &params,
    )
}

/// Dispatch causal short conv1d prefill on GPU.
///
/// # Errors
///
/// Returns an error if dispatching the GPU kernel fails or dimension overflows `u32`.
pub fn short_conv1d_prefill_gpu(
    kernel: &dyn ComputeKernel,
    in_x: &GpuTensor,
    weight: &GpuTensor,
    state: &GpuTensor,
    out: &GpuTensor,
    seq_len: usize,
    channels: usize,
) -> Result<()> {
    let params = ConvParams {
        channels: u32::try_from(channels)
            .map_err(|e| Error::Compute(format!("channels overflow: {e}")))?,
        seq_len: u32::try_from(seq_len)
            .map_err(|e| Error::Compute(format!("seq_len overflow: {e}")))?,
    };

    let grid_size = params.channels.div_ceil(CONV_WORKGROUP_SIZE);
    crate::kernels::dispatch_kernel_sync(
        in_x.device().as_ref(),
        kernel,
        Dispatch::linear(grid_size),
        &[in_x, weight, state, out],
        &params,
    )
}
