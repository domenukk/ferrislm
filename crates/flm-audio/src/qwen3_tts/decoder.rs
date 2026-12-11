//! Causal transposed-convolution + dilated residual waveform upsampler for `Qwen3-TTS-12Hz`
//! (`upsample_rates = [8, 5, 4, 3]` -> `1920×` = `12.5 Hz -> 24,000 Hz`) (`Track L207.D`).

#![forbid(unsafe_code)]

use flm_common::{Error, Result};

use crate::tensors::vec_dot_f32_cpu;

pub(super) const RESBLOCK_KERNEL_SIZE: usize = 3;
pub(super) const RESBLOCK_DILATIONS: [usize; 2] = [1, 3];
const U16_MAX_F32: f32 = 65_535.0;

#[inline]
fn usize_to_f32_clamped(val: usize) -> f32 {
    u16::try_from(val).map_or(U16_MAX_F32, f32::from)
}

#[inline]
fn snake_activation(x: f32, alpha: f32) -> f32 {
    let a = alpha.abs().max(0.1_f32);
    let s = (a * x).sin();
    x + (s * s) / a
}

/// Causal 1D convolution with configurable dilation operating on `[time, channels]` frames.
#[derive(Debug, Clone)]
pub(super) struct DilatedCausalConv1d {
    in_ch: usize,
    out_ch: usize,
    kernel_size: usize,
    dilation: usize,
    /// Layout `[out_ch, kernel_size, in_ch]`.
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl DilatedCausalConv1d {
    pub(super) fn from_weights(
        in_ch: usize,
        out_ch: usize,
        kernel_size: usize,
        dilation: usize,
        weight: Vec<f32>,
        bias: Vec<f32>,
    ) -> Result<Self> {
        let expected_w = out_ch.saturating_mul(kernel_size).saturating_mul(in_ch);
        if in_ch == 0
            || out_ch == 0
            || kernel_size == 0
            || weight.len() != expected_w
            || bias.len() != out_ch
        {
            return Err(Error::InvalidShape(format!(
                "DilatedCausalConv1d shape mismatch: weight={} (expected {expected_w}), bias={} (expected {out_ch})",
                weight.len(),
                bias.len()
            )));
        }
        Ok(Self {
            in_ch,
            out_ch,
            kernel_size,
            dilation: dilation.max(1),
            weight,
            bias,
        })
    }

    pub(super) fn weight(&self) -> &[f32] {
        &self.weight
    }

    pub(super) fn bias(&self) -> &[f32] {
        &self.bias
    }

    pub(super) const fn in_channels(&self) -> usize {
        self.in_ch
    }

    pub(super) const fn out_channels(&self) -> usize {
        self.out_ch
    }

    pub(super) const fn kernel_size(&self) -> usize {
        self.kernel_size
    }

    pub(super) fn from_deterministic(
        in_ch: usize,
        out_ch: usize,
        kernel_size: usize,
        dilation: usize,
        seed_idx: usize,
    ) -> Self {
        let scale = 1.0_f32 / usize_to_f32_clamped(in_ch.saturating_mul(kernel_size)).sqrt();
        let mut weight =
            Vec::with_capacity(out_ch.saturating_mul(kernel_size).saturating_mul(in_ch));
        let mut bias = Vec::with_capacity(out_ch);
        let s_f = usize_to_f32_clamped(seed_idx.saturating_add(1));
        for oc in 0..out_ch {
            let oc_f = usize_to_f32_clamped(oc.saturating_add(1));
            for k in 0..kernel_size {
                let k_f = usize_to_f32_clamped(k.saturating_add(1));
                for ic in 0..in_ch {
                    let ic_f = usize_to_f32_clamped(ic.saturating_add(1));
                    let angle = (oc_f * 0.43) + (ic_f * 0.29) + (k_f * 0.83) + (s_f * 1.17);
                    weight.push(angle.sin() * 0.45 * scale);
                }
            }
            bias.push(((oc_f * 0.19) + (s_f * 0.37)).cos() * 0.015);
        }
        Self {
            in_ch,
            out_ch,
            kernel_size,
            dilation: dilation.max(1),
            weight,
            bias,
        }
    }

    pub(super) fn forward(&self, input: &[f32], num_steps: usize) -> Result<Vec<f32>> {
        if input.len() != num_steps.saturating_mul(self.in_ch) {
            return Err(Error::InvalidShape(format!(
                "DilatedCausalConv1d input len {} != {} * {}",
                input.len(),
                num_steps,
                self.in_ch
            )));
        }
        let mut out = vec![0.0_f32; num_steps.saturating_mul(self.out_ch)];
        let k_stride = self.kernel_size.saturating_mul(self.in_ch);
        for t in 0..num_steps {
            let dst_base = t.saturating_mul(self.out_ch);
            for oc in 0..self.out_ch {
                let mut acc = self.bias.get(oc).copied().unwrap_or(0.0);
                let w_oc = oc.saturating_mul(k_stride);
                for k in 0..self.kernel_size {
                    let lag = self
                        .kernel_size
                        .saturating_sub(1)
                        .saturating_sub(k)
                        .saturating_mul(self.dilation);
                    if let Some(src_t) = t.checked_sub(lag) {
                        let src_off = src_t.saturating_mul(self.in_ch);
                        let w_off = w_oc.saturating_add(k.saturating_mul(self.in_ch));
                        if let (Some(src_vec), Some(w_vec)) = (
                            input.get(src_off..src_off.saturating_add(self.in_ch)),
                            self.weight.get(w_off..w_off.saturating_add(self.in_ch)),
                        ) {
                            acc += vec_dot_f32_cpu(w_vec, src_vec);
                        }
                    }
                }
                if let Some(slot) = out.get_mut(dst_base.saturating_add(oc)) {
                    *slot = acc;
                }
            }
        }
        Ok(out)
    }
}

/// Causal 1D transposed-convolution upsampling stage (`stride` = upsample factor, `kernel = 2 * stride`).
#[derive(Debug, Clone)]
pub(super) struct CausalConvTranspose1d {
    in_ch: usize,
    out_ch: usize,
    stride: usize,
    kernel_size: usize,
    /// Layout `[in_ch, kernel_size, out_ch]` for contiguous scatter-add over `out_ch`.
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl CausalConvTranspose1d {
    pub(super) fn from_weights(
        in_ch: usize,
        out_ch: usize,
        stride: usize,
        kernel_size: usize,
        weight: Vec<f32>,
        bias: Vec<f32>,
    ) -> Result<Self> {
        let expected_w = in_ch.saturating_mul(kernel_size).saturating_mul(out_ch);
        if in_ch == 0
            || out_ch == 0
            || stride == 0
            || kernel_size == 0
            || weight.len() != expected_w
            || bias.len() != out_ch
        {
            return Err(Error::InvalidShape(format!(
                "CausalConvTranspose1d shape mismatch: weight={} (expected {expected_w}), bias={} (expected {out_ch})",
                weight.len(),
                bias.len()
            )));
        }
        Ok(Self {
            in_ch,
            out_ch,
            stride,
            kernel_size,
            weight,
            bias,
        })
    }

    pub(super) fn weight(&self) -> &[f32] {
        &self.weight
    }

    pub(super) fn bias(&self) -> &[f32] {
        &self.bias
    }

    pub(super) const fn in_channels(&self) -> usize {
        self.in_ch
    }

    pub(super) const fn out_channels(&self) -> usize {
        self.out_ch
    }

    pub(super) const fn kernel_size(&self) -> usize {
        self.kernel_size
    }

    pub(super) fn from_deterministic(
        in_ch: usize,
        out_ch: usize,
        stride: usize,
        stage_idx: usize,
    ) -> Self {
        let kernel_size = stride.saturating_mul(2).max(2);
        let scale = 1.0_f32 / usize_to_f32_clamped(in_ch.saturating_mul(2)).sqrt();
        let mut weight =
            Vec::with_capacity(in_ch.saturating_mul(kernel_size).saturating_mul(out_ch));
        let mut bias = Vec::with_capacity(out_ch);
        let st_f = usize_to_f32_clamped(stage_idx.saturating_add(1));
        for ic in 0..in_ch {
            let ic_f = usize_to_f32_clamped(ic.saturating_add(1));
            for k in 0..kernel_size {
                let k_f = usize_to_f32_clamped(k.saturating_add(1));
                for oc in 0..out_ch {
                    let oc_f = usize_to_f32_clamped(oc.saturating_add(1));
                    let angle = (ic_f * 0.53) + (oc_f * 0.37) + (k_f * 0.67) + (st_f * 1.41);
                    weight.push(angle.sin() * 0.55 * scale);
                }
            }
        }
        for oc in 0..out_ch {
            let oc_f = usize_to_f32_clamped(oc.saturating_add(1));
            bias.push(((oc_f * 0.23) + (st_f * 0.41)).cos() * 0.01);
        }
        Self {
            in_ch,
            out_ch,
            stride: stride.max(1),
            kernel_size,
            weight,
            bias,
        }
    }

    pub(super) fn forward(&self, input: &[f32], in_steps: usize) -> Result<Vec<f32>> {
        if input.len() != in_steps.saturating_mul(self.in_ch) {
            return Err(Error::InvalidShape(format!(
                "CausalConvTranspose1d input len {} != {} * {}",
                input.len(),
                in_steps,
                self.in_ch
            )));
        }
        let out_steps = in_steps.saturating_mul(self.stride);
        let mut out = vec![0.0_f32; out_steps.saturating_mul(self.out_ch)];
        for dst_frame in out.chunks_exact_mut(self.out_ch) {
            dst_frame.copy_from_slice(&self.bias);
        }
        let k_stride = self.kernel_size.saturating_mul(self.out_ch);
        for t in 0..in_steps {
            let src_off = t.saturating_mul(self.in_ch);
            let Some(in_frame) = input.get(src_off..src_off.saturating_add(self.in_ch)) else {
                return Err(Error::InvalidShape(
                    "CausalConvTranspose1d input frame out of bounds".to_owned(),
                ));
            };
            let out_base_t = t.saturating_mul(self.stride);
            for (ic, &x_val) in in_frame.iter().enumerate() {
                if x_val == 0.0 {
                    continue;
                }
                let w_ic = ic.saturating_mul(k_stride);
                for k in 0..self.kernel_size {
                    let out_t = out_base_t.saturating_add(k);
                    if out_t >= out_steps {
                        break;
                    }
                    let dst_off = out_t.saturating_mul(self.out_ch);
                    let w_off = w_ic.saturating_add(k.saturating_mul(self.out_ch));
                    if let (Some(dst_vec), Some(w_vec)) = (
                        out.get_mut(dst_off..dst_off.saturating_add(self.out_ch)),
                        self.weight.get(w_off..w_off.saturating_add(self.out_ch)),
                    ) {
                        for (dst, &w) in dst_vec.iter_mut().zip(w_vec.iter()) {
                            *dst = x_val.mul_add(w, *dst);
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Residual dilated causal block with learnable Snake activation (`Qwen3-TTS` waveform decoder).
#[derive(Debug, Clone)]
pub(super) struct Qwen3TtsResBlock {
    channels: usize,
    snake_alpha: Vec<f32>,
    conv1: DilatedCausalConv1d,
    conv2: DilatedCausalConv1d,
}

impl Qwen3TtsResBlock {
    pub(super) fn from_weights(
        channels: usize,
        snake_alpha: Vec<f32>,
        conv1: DilatedCausalConv1d,
        conv2: DilatedCausalConv1d,
    ) -> Result<Self> {
        if channels == 0 || snake_alpha.len() != channels {
            return Err(Error::InvalidShape(format!(
                "Qwen3TtsResBlock snake_alpha len {} != channels {channels}",
                snake_alpha.len()
            )));
        }
        Ok(Self {
            channels,
            snake_alpha,
            conv1,
            conv2,
        })
    }

    pub(super) fn snake_alpha(&self) -> &[f32] {
        &self.snake_alpha
    }

    pub(super) const fn conv1(&self) -> &DilatedCausalConv1d {
        &self.conv1
    }

    pub(super) const fn conv2(&self) -> &DilatedCausalConv1d {
        &self.conv2
    }

    pub(super) fn from_deterministic(channels: usize, dilation: usize, seed_idx: usize) -> Self {
        let snake_alpha: Vec<f32> = (0..channels)
            .map(|c| 0.8_f32 + 0.4_f32 * ((usize_to_f32_clamped(c) * 0.31).sin().abs()))
            .collect();
        let conv1 = DilatedCausalConv1d::from_deterministic(
            channels,
            channels,
            RESBLOCK_KERNEL_SIZE,
            dilation,
            seed_idx,
        );
        let conv2 = DilatedCausalConv1d::from_deterministic(
            channels,
            channels,
            1,
            1,
            seed_idx.saturating_add(17),
        );
        Self {
            channels,
            snake_alpha,
            conv1,
            conv2,
        }
    }

    pub(super) fn forward_in_place(&self, buf: &mut [f32], num_steps: usize) -> Result<()> {
        let mut activated = vec![0.0_f32; buf.len()];
        for (src_frame, dst_frame) in buf
            .chunks_exact(self.channels)
            .zip(activated.chunks_exact_mut(self.channels))
        {
            for ((dst, &x), &alpha) in dst_frame
                .iter_mut()
                .zip(src_frame.iter())
                .zip(self.snake_alpha.iter())
            {
                *dst = snake_activation(x, alpha);
            }
        }
        let mut mid = self.conv1.forward(&activated, num_steps)?;
        for frame in mid.chunks_exact_mut(self.channels) {
            for (v, &alpha) in frame.iter_mut().zip(self.snake_alpha.iter()) {
                *v = snake_activation(*v, alpha);
            }
        }
        let delta = self.conv2.forward(&mid, num_steps)?;
        for (dst, &d) in buf.iter_mut().zip(delta.iter()) {
            *dst += d;
        }
        Ok(())
    }
}

/// Single upsampling stage (`CausalConvTranspose1d` + multi-dilation residual blocks).
#[derive(Debug, Clone)]
pub(super) struct Qwen3TtsUpsampleStage {
    upsample: CausalConvTranspose1d,
    resblocks: Vec<Qwen3TtsResBlock>,
    out_ch: usize,
    stride: usize,
}

impl Qwen3TtsUpsampleStage {
    pub(super) const fn from_weights(
        upsample: CausalConvTranspose1d,
        resblocks: Vec<Qwen3TtsResBlock>,
        out_ch: usize,
        stride: usize,
    ) -> Self {
        Self {
            upsample,
            resblocks,
            out_ch,
            stride,
        }
    }

    pub(super) const fn upsample(&self) -> &CausalConvTranspose1d {
        &self.upsample
    }

    pub(super) fn resblocks(&self) -> &[Qwen3TtsResBlock] {
        &self.resblocks
    }

    pub(super) fn from_deterministic(
        in_ch: usize,
        out_ch: usize,
        stride: usize,
        stage_idx: usize,
    ) -> Self {
        let upsample = CausalConvTranspose1d::from_deterministic(in_ch, out_ch, stride, stage_idx);
        let resblocks = RESBLOCK_DILATIONS
            .iter()
            .enumerate()
            .map(|(r_idx, &dil)| {
                Qwen3TtsResBlock::from_deterministic(
                    out_ch,
                    dil,
                    stage_idx.saturating_mul(10).saturating_add(r_idx),
                )
            })
            .collect();
        Self {
            upsample,
            resblocks,
            out_ch,
            stride,
        }
    }

    pub(super) fn forward(&self, input: &[f32], in_steps: usize) -> Result<(Vec<f32>, usize)> {
        let mut h = self.upsample.forward(input, in_steps)?;
        let out_steps = in_steps.saturating_mul(self.stride);
        for rb in &self.resblocks {
            rb.forward_in_place(&mut h, out_steps)?;
        }
        Ok((h, out_steps))
    }

    pub(super) const fn out_channels(&self) -> usize {
        self.out_ch
    }
}
