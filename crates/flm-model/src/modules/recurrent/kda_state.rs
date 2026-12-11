//! [`RecurrentLayerState`] implementation for [`KdaRecurrentState`].

use flm_common::{Error, Result};

use super::{
    RECURRENT_NORM_EPS, RecurrentLayerState, dim_to_f32_checked, gpu, read_f32_slice_le,
    write_f32_slice_le,
};
use crate::modules::{kda::KdaRecurrentState, vision_transformer::gpu::is_cpu_device};

const KDA_DECAY_BASE: f32 = -0.12;
const KDA_DECAY_HEAD_SCALE: f32 = 0.1;

impl RecurrentLayerState for KdaRecurrentState {
    fn state_bytes(&self) -> usize {
        self.state.len().saturating_mul(size_of::<f32>())
    }

    fn snapshot_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.state_bytes());
        if let Some(ref tensor) = self.device_tensor
            && !is_cpu_device(&tensor.context)
        {
            match tensor.read_f32() {
                Ok(dev_vals) if dev_vals.len() == self.state.len() => {
                    write_f32_slice_le(&dev_vals, &mut out);
                    return out;
                }
                Ok(_) => {
                    tracing::warn!("KdaRecurrentState::snapshot_bytes device_tensor len mismatch");
                }
                Err(err) => {
                    tracing::warn!(error = %err, "KdaRecurrentState::snapshot_bytes read_f32 failed");
                }
            }
        }
        write_f32_slice_le(&self.state, &mut out);
        out
    }

    fn restore_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        read_f32_slice_le(bytes, &mut self.state)?;
        self.device_tensor = None;
        self.sync_to_device()
    }

    fn reset(&mut self) {
        self.device_tensor = None;
        Self::reset(self);
    }

    fn step_token(&mut self, x: &[f32], out: &mut [f32]) -> Result<()> {
        if let Some(tensor) = self.device_tensor.take()
            && !is_cpu_device(&tensor.context)
        {
            let dev_vals = tensor.read_f32()?;
            if dev_vals.len() == self.state.len() {
                self.state.copy_from_slice(&dev_vals);
            }
        }

        let d_proj = out.len();
        if d_proj == 0 || self.state.is_empty() || !self.state.len().is_multiple_of(d_proj) {
            return Err(Error::InvalidShape(format!(
                "KdaRecurrentState::step_token incompatible out.len() ({d_proj}) for state.len() ({})",
                self.state.len()
            )));
        }
        let head_dim = self.state.len().div_euclid(d_proj);
        if head_dim == 0 || !d_proj.is_multiple_of(head_dim) {
            return Err(Error::InvalidShape(format!(
                "KdaRecurrentState::step_token invalid head_dim ({head_dim}) for d_proj ({d_proj})"
            )));
        }
        let num_heads = d_proj.div_euclid(head_dim);
        if x.len() != d_proj && x.len() != d_proj.saturating_mul(3) {
            return Err(Error::InvalidShape(format!(
                "KdaRecurrentState::step_token x.len() ({}) must equal d_proj ({d_proj}) or 3 * d_proj",
                x.len()
            )));
        }

        let head_sq = head_dim * head_dim;
        let scale = 1.0_f32 / dim_to_f32_checked(head_dim).sqrt();

        for (h, (state_head, out_head)) in self
            .state
            .chunks_exact_mut(head_sq)
            .zip(out.chunks_exact_mut(head_dim))
            .enumerate()
            .take(num_heads)
        {
            let h_start = h * head_dim;
            let (q_raw, k_raw, v_raw): (&[f32], &[f32], &[f32]) = if x.len() == d_proj * 3 {
                (
                    x.get(h_start..h_start + head_dim).ok_or_else(|| {
                        Error::InvalidShape("KdaRecurrentState q_raw slice OOB".to_owned())
                    })?,
                    x.get(d_proj + h_start..d_proj + h_start + head_dim)
                        .ok_or_else(|| {
                            Error::InvalidShape("KdaRecurrentState k_raw slice OOB".to_owned())
                        })?,
                    x.get(2 * d_proj + h_start..2 * d_proj + head_dim + h_start)
                        .ok_or_else(|| {
                            Error::InvalidShape("KdaRecurrentState v_raw slice OOB".to_owned())
                        })?,
                )
            } else {
                let slice = x.get(h_start..h_start + head_dim).ok_or_else(|| {
                    Error::InvalidShape("KdaRecurrentState x slice OOB".to_owned())
                })?;
                (slice, slice, slice)
            };

            let q_scale =
                scale / (q_raw.iter().map(|&v| v * v).sum::<f32>() + RECURRENT_NORM_EPS).sqrt();
            let k_scale =
                1.0_f32 / (k_raw.iter().map(|&v| v * v).sum::<f32>() + RECURRENT_NORM_EPS).sqrt();
            let mean_act: f32 = v_raw.iter().copied().sum::<f32>() / dim_to_f32_checked(head_dim);
            let beta = 1.0_f32 / (1.0_f32 + (-mean_act).exp());
            let decay =
                (KDA_DECAY_BASE * (1.0_f32 + KDA_DECAY_HEAD_SCALE * dim_to_f32_checked(h))).exp();

            let mut v_old = vec![0.0_f32; head_dim];
            for (v_old_elem, s_row) in v_old.iter_mut().zip(state_head.chunks_exact(head_dim)) {
                let sum: f32 = s_row
                    .iter()
                    .zip(k_raw.iter())
                    .map(|(&s, &k)| s * decay * (k * k_scale))
                    .sum();
                *v_old_elem = if sum.is_nan() { 0.0 } else { sum };
            }

            for ((out_elem, (&v_val, &v_old_val)), s_row) in out_head
                .iter_mut()
                .zip(v_raw.iter().zip(v_old.iter()))
                .zip(state_head.chunks_exact_mut(head_dim))
            {
                let v_delta = v_val - v_old_val;
                let mut acc = 0.0_f32;
                for (s_elem, (&k_val, &q_val)) in
                    s_row.iter_mut().zip(k_raw.iter().zip(q_raw.iter()))
                {
                    let new_s = (*s_elem) * decay + beta * v_delta * (k_val * k_scale);
                    *s_elem = new_s;
                    acc += new_s * (q_val * q_scale);
                }
                *out_elem = acc;
            }
        }
        Ok(())
    }

    fn family_name(&self) -> &'static str {
        "kda"
    }

    fn step_token_gpu(
        &mut self,
        registry: &flm_ops::registry::KernelRegistry,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        gpu::step_kda_token_gpu(self, registry, x, out)
    }
}
