//! Shared device, tensor, RNG, and parity helpers for `test_l201_gigachat_mhc_affine_bits`.

use std::{error::Error, sync::Arc};

use flm_common::Shape;
use flm_ops::{CpuDevice, GpuTensor};
use flm_quant::{AffineBitsQuantizedMat, bf16_bits_to_f32, f32_to_bf16_bits, pack_u16_sb_words};
use gpu_compute::{CommandStream, ComputeDevice, WgpuShaderBoundsPolicy};

pub(crate) type TestResult = Result<(), Box<dyn Error>>;
pub(crate) type NamedDevice = (String, Arc<dyn ComputeDevice>);

const INV_U16_SCALE: f32 = 1.0_f32 / 65_536.0_f32;
pub(crate) const SENTINEL_F32: f32 = -999.0_f32;

pub(crate) struct DetRng {
    state: u64,
}

impl DetRng {
    pub(crate) const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub(crate) const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(crate) fn next_f32(&mut self, scale: f32) -> f32 {
        let [b0, b1, ..] = (self.next_u64() >> 48).to_le_bytes();
        let u = f32::from(u16::from_le_bytes([b0, b1])) * INV_U16_SCALE;
        (u * 2.0_f32 - 1.0_f32) * scale
    }

    pub(crate) fn vec_f32(&mut self, len: usize, scale: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _idx in 0..len {
            out.push(self.next_f32(scale));
        }
        out
    }
}

pub(crate) fn collect_gpu_devices() -> Vec<NamedDevice> {
    let mut out: Vec<NamedDevice> = Vec::new();
    #[cfg(feature = "vulkan")]
    match gpu_compute::vulkan::Context::new() {
        Ok(vk_ctx) => {
            let label = format!("vulkan:{}", vk_ctx.device_name());
            let dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
            out.push((label, dev));
        }
        Err(err) => {
            tracing::warn!(error = %err, "VulkanDevice unavailable");
        }
    }
    #[cfg(feature = "wgpu")]
    {
        match gpu_compute::wgpu::WgpuDevice::new() {
            Ok(dev) => {
                let arc: Arc<dyn ComputeDevice> = Arc::new(dev);
                let label = format!("wgpu-default:{:?}", arc.caps().architecture);
                out.push((label, arc));
            }
            Err(err) => {
                tracing::warn!(error = %err, "WgpuDevice (default) unavailable");
            }
        }
        let checked_opts = gpu_compute::wgpu::WgpuDeviceOptions {
            shader_bounds_policy: WgpuShaderBoundsPolicy::Checked,
            ..Default::default()
        };
        match gpu_compute::wgpu::WgpuDevice::new_with_options(checked_opts) {
            Ok(dev) => {
                let arc: Arc<dyn ComputeDevice> = Arc::new(dev);
                let label = format!("wgpu-checked:{:?}", arc.caps().architecture);
                out.push((label, arc));
            }
            Err(err) => {
                tracing::warn!(error = %err, "WgpuDevice (Checked) unavailable");
            }
        }
    }
    out
}

pub(crate) fn require_gpu_devices() -> Result<Vec<NamedDevice>, Box<dyn Error>> {
    let devices = collect_gpu_devices();
    if devices.is_empty() {
        return Err(
            "expected at least one GPU device (vulkan / wgpu-default / wgpu-checked)".into(),
        );
    }
    Ok(devices)
}

pub(crate) fn collect_all_devices() -> Result<Vec<NamedDevice>, Box<dyn Error>> {
    let mut devs = require_gpu_devices()?;
    let cpu: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    devs.push(("cpu-device".to_owned(), cpu));
    Ok(devs)
}

pub(crate) fn tf32(
    dev: &Arc<dyn ComputeDevice>,
    data: &[f32],
) -> Result<GpuTensor, Box<dyn Error>> {
    Ok(GpuTensor::from_f32(
        Arc::clone(dev),
        Shape::from([data.len()]),
        data,
    )?)
}

pub(crate) fn tf32_sentinel(
    dev: &Arc<dyn ComputeDevice>,
    len: usize,
) -> Result<GpuTensor, Box<dyn Error>> {
    tf32(dev, &vec![SENTINEL_F32; len])
}

pub(crate) fn round_bf16_vec(vals: &[f32]) -> Vec<f32> {
    vals.iter()
        .map(|&v| bf16_bits_to_f32(f32_to_bf16_bits(v)))
        .collect()
}

pub(crate) fn tu32(
    dev: &Arc<dyn ComputeDevice>,
    data: &[u32],
) -> Result<GpuTensor, Box<dyn Error>> {
    Ok(GpuTensor::from_u32(
        Arc::clone(dev),
        Shape::from([data.len()]),
        data,
    )?)
}

pub(crate) fn run_stream(
    dev: &Arc<dyn ComputeDevice>,
    record_fn: impl FnOnce(&mut CommandStream) -> flm_common::Result<()>,
) -> TestResult {
    let mut stream = CommandStream::new(Arc::clone(dev));
    stream.begin()?;
    record_fn(&mut stream)?;
    stream.submit_async()?;
    stream.wait()?;
    Ok(())
}

pub(crate) fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) -> TestResult {
    if got.len() != want.len() {
        return Err(format!("[{label}] len mismatch {} vs {}", got.len(), want.len()).into());
    }
    let mut max_diff = 0.0_f32;
    let mut worst_idx = 0usize;
    for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if !g.is_finite() || !w.is_finite() {
            return Err(format!("[{label}] non-finite at {idx}: got={g}, want={w}").into());
        }
        let diff = (g - w).abs();
        if diff > max_diff {
            max_diff = diff;
            worst_idx = idx;
        }
    }
    if max_diff > tol {
        let gv = got.get(worst_idx).copied().ok_or("worst_idx OOB")?;
        let wv = want.get(worst_idx).copied().ok_or("worst_idx OOB")?;
        return Err(format!(
            "[{label}] max_diff={max_diff:.6e} > tol={tol:.6e} at idx={worst_idx} (got={gv}, want={wv})"
        )
        .into());
    }
    Ok(())
}

pub(crate) fn subgroup_modes(supported: bool) -> Vec<bool> {
    if supported {
        vec![false, true]
    } else {
        vec![false]
    }
}

pub(crate) fn stack_experts_packed(
    experts: &[AffineBitsQuantizedMat],
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut w_all = Vec::new();
    let mut s_u16_all = Vec::new();
    let mut b_u16_all = Vec::new();
    for mat in experts {
        w_all.extend_from_slice(&mat.w_q);
        s_u16_all.extend_from_slice(&mat.scales_f16);
        b_u16_all.extend_from_slice(&mat.biases_f16);
    }
    (
        w_all,
        pack_u16_sb_words(&s_u16_all),
        pack_u16_sb_words(&b_u16_all),
    )
}
