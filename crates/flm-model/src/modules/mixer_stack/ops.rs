//! Scalar building blocks shared by the recurrent mixers.

use flm_common::{Error, Result};

const ONE: f32 = 1.0;

/// `x * sigmoid(x)`.
#[must_use]
pub fn silu(x: f32) -> f32 {
    x / (ONE + (-x).exp())
}

/// `ln(1 + e^x)` without overflow for large `x`.
#[must_use]
pub fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// `max(x, 0)^2` in place.
pub fn squared_relu_inplace(values: &mut [f32]) {
    for v in values {
        let positive = v.max(0.0);
        *v = positive * positive;
    }
}

/// One step of a causal depthwise convolution.
///
/// `kernel` is `[channels, width]` with the oldest tap first; `history` holds the previous
/// `width - 1` inputs of every channel in the same order and is shifted by one.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if the extents disagree.
pub fn causal_conv_step(
    input: &[f32],
    kernel: &[f32],
    history: &mut [f32],
    out: &mut [f32],
) -> Result<()> {
    let channels = input.len();
    let width = match kernel.len().checked_div(channels) {
        Some(width) if width > 0 && width.saturating_mul(channels) == kernel.len() => width,
        _ => 0,
    };
    let kept = width.saturating_sub(1);
    if width == 0 || out.len() != channels || history.len() != kept.saturating_mul(channels) {
        return Err(Error::InvalidShape(format!(
            "convolution step: {channels} channels, kernel {}, history {}, output {}",
            kernel.len(),
            history.len(),
            out.len()
        )));
    }
    if kept == 0 {
        for ((o, x), k) in out.iter_mut().zip(input).zip(kernel) {
            *o = x * k;
        }
        return Ok(());
    }
    for (((o, &x), taps), past) in out
        .iter_mut()
        .zip(input)
        .zip(kernel.chunks_exact(width))
        .zip(history.chunks_exact_mut(kept))
    {
        let (newest, older) = taps.split_last().unwrap_or((&0.0, &[]));
        *o = newest.mul_add(x, older.iter().zip(past.iter()).map(|(k, p)| k * p).sum());
        past.rotate_left(1);
        if let Some(slot) = past.last_mut() {
            *slot = x;
        }
    }
    Ok(())
}

/// `y = weight * group_rms_norm(y * silu(gate))` over consecutive groups of `group_dim` channels.
pub fn gated_group_rms_norm(
    y: &mut [f32],
    gate: &[f32],
    weight: &[f32],
    group_dim: usize,
    eps: f32,
) {
    let group_dim = group_dim.max(1);
    let count = crate::modules::dim_to_f32_checked(group_dim);
    for ((group, gates), scales) in y
        .chunks_exact_mut(group_dim)
        .zip(gate.chunks_exact(group_dim))
        .zip(weight.chunks_exact(group_dim))
    {
        for (v, g) in group.iter_mut().zip(gates) {
            *v *= silu(*g);
        }
        let mean_square = flm_simd::dot_f32(group, group) / count;
        let inv_rms = (mean_square + eps).sqrt().recip();
        for (v, s) in group.iter_mut().zip(scales) {
            *v *= inv_rms * s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{causal_conv_step, silu, softplus};

    const TOLERANCE: f32 = 1e-6;

    #[test]
    fn convolution_step_matches_direct_sum() -> flm_common::Result<()> {
        // Two channels, width 3, oldest tap first.
        let kernel = [1.0, 2.0, 3.0, -1.0, 0.5, 4.0];
        let inputs = [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]];
        let mut history = [0.0; 4];
        let mut out = [0.0; 2];
        for input in &inputs {
            causal_conv_step(input, &kernel, &mut history, &mut out)?;
        }
        assert!((out[0] - (2.0 + 2.0 * 3.0 + 3.0 * 4.0)).abs() < TOLERANCE);
        assert!((out[1] - (-20.0 + 0.5 * 30.0 + 4.0 * 40.0)).abs() < TOLERANCE);
        assert!(causal_conv_step(&[1.0], &kernel, &mut history, &mut out).is_err());
        Ok(())
    }

    #[test]
    fn activations_are_finite_at_extremes() {
        assert!((softplus(0.0) - core::f32::consts::LN_2).abs() < TOLERANCE);
        assert!((softplus(100.0) - 100.0).abs() < TOLERANCE);
        assert!(softplus(-200.0).abs() < TOLERANCE);
        assert!(silu(-200.0).abs() < TOLERANCE);
        assert!((silu(200.0) - 200.0).abs() < TOLERANCE);
    }
}
