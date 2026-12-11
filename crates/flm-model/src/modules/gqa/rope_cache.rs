//! Per-device `RoPE` frequency table, `QKV` bias uploads, and Split-K kernel proxy caches for GQA.

use std::sync::{
    Arc, Mutex, OnceLock, Weak,
    atomic::{AtomicBool, Ordering},
};

use flm_common::DType;
use flm_ops::kernels::rope::{RopeLayout, compile_rope_table_kernel};
use gpu_compute::{ComputeDevice, ComputeKernel, KernelId, PerDevice, TypedBuffer};

use super::record::ID_GQA_DECODE_SPLITK_KERNEL;
use crate::modules::{
    ComputeResultExt,
    device_kernel_cache::{CachedKernel, get_or_compile_per_device},
};

const EMPTY_ROPE_INV_FREQS_PLACEHOLDER: [f32; 1] = [0.0];

#[derive(Debug)]
pub(super) struct SplitkKernelProxy {
    inner: Arc<dyn ComputeKernel>,
    is_cpu: bool,
    cpu_toggle: AtomicBool,
}

impl ComputeKernel for SplitkKernelProxy {
    fn as_any(&self) -> &dyn std::any::Any {
        self.inner.as_any()
    }

    fn id(&self) -> KernelId {
        if self.is_cpu && !self.cpu_toggle.fetch_xor(true, Ordering::SeqCst) {
            return self.inner.id();
        }
        ID_GQA_DECODE_SPLITK_KERNEL
    }

    fn workgroup_size(&self) -> [u32; 3] {
        self.inner.workgroup_size()
    }
}

#[must_use]
pub(super) fn splitk_proxy_for(inner: &Arc<dyn ComputeKernel>) -> SplitkKernelProxy {
    let is_cpu = inner.as_any().is::<flm_ops::device::cpu::CpuKernel>();
    SplitkKernelProxy {
        inner: Arc::clone(inner),
        is_cpu,
        cpu_toggle: AtomicBool::new(false),
    }
}

/// Returns the table-driven `RoPE` kernel ([`compile_rope_table_kernel`]) for `(device, dtype, layout)`,
/// compiling it once per live device and layout.
pub(crate) fn rope_table_kernel(
    device: &Arc<dyn ComputeDevice>,
    dtype: DType,
    layout: RopeLayout,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    static CACHE_F32_INTERLEAVED: PerDevice<CachedKernel> = PerDevice::new();
    static CACHE_F32_NEOX: PerDevice<CachedKernel> = PerDevice::new();
    static CACHE_F16_INTERLEAVED: PerDevice<CachedKernel> = PerDevice::new();
    static CACHE_F16_NEOX: PerDevice<CachedKernel> = PerDevice::new();
    let cache = match (dtype, layout) {
        (DType::F32, RopeLayout::Interleaved) => &CACHE_F32_INTERLEAVED,
        (DType::F32, RopeLayout::NeoX) => &CACHE_F32_NEOX,
        (DType::F16, RopeLayout::Interleaved) => &CACHE_F16_INTERLEAVED,
        (DType::F16, RopeLayout::NeoX) => &CACHE_F16_NEOX,
        (other, _) => {
            return Err(flm_common::Error::Compute(format!(
                "RoPE table kernel supports F32 / F16 activations, not {other:?}"
            )));
        }
    };
    get_or_compile_per_device(cache, device, || {
        compile_rope_table_kernel(device.as_ref(), dtype, layout)
    })
}

/// A layer's forward `RoPE` table uploaded to one device.
#[derive(Debug)]
struct DeviceInvFreq {
    device: Weak<dyn ComputeDevice>,
    buffer: TypedBuffer<f32>,
}

#[derive(Debug)]
struct FastInvFreq {
    dev_ptr: usize,
    device: Weak<dyn ComputeDevice>,
    buffer: TypedBuffer<f32>,
}

/// Per-device uploads of a GQA layer's forward `RoPE` table ([`super::GqaAttention::inv_freqs`]).
///
/// Clones share the uploads, which stay valid because clones share the table; installing a new
/// table replaces this cache.
#[derive(Debug, Clone, Default)]
pub(crate) struct DeviceInvFreqs {
    fast: Arc<OnceLock<FastInvFreq>>,
    slow: Arc<Mutex<Vec<DeviceInvFreq>>>,
}

/// Per-device uploads of optional additive Q, K, V, O projection biases and per-head attention sinks.
#[derive(Debug, Clone, Default)]
pub(crate) struct DeviceQkvBiases {
    pub(crate) q: DeviceInvFreqs,
    pub(crate) k: DeviceInvFreqs,
    pub(crate) v: DeviceInvFreqs,
    pub(crate) o: DeviceInvFreqs,
    pub(crate) sinks: DeviceInvFreqs,
}

impl DeviceInvFreqs {
    /// Returns `inv_freqs` resident on `device`, uploading it on first use.
    pub(crate) fn buffer_for(
        &self,
        device: &Arc<dyn ComputeDevice>,
        inv_freqs: &[f32],
    ) -> flm_common::Result<TypedBuffer<f32>> {
        let dev_ptr = Arc::as_ptr(device).cast::<()>() as usize;
        if let Some(fast) = self.fast.get()
            && fast.dev_ptr == dev_ptr
            && fast.device.strong_count() > 0
        {
            return Ok(fast.buffer.clone());
        }
        let key = Arc::downgrade(device);
        let mut uploads = self
            .slow
            .lock()
            .map_err(|err| flm_common::Error::Compute(format!("GQA RoPE table uploads: {err}")))?;
        if let Some(buf) = uploads
            .iter()
            .find(|upload| Weak::ptr_eq(&upload.device, &key))
            .map(|upload| upload.buffer.clone())
        {
            drop(self.fast.set(FastInvFreq {
                dev_ptr,
                device: key,
                buffer: buf.clone(),
            }));
            return Ok(buf);
        }
        uploads.retain(|upload| upload.device.strong_count() > 0);
        let upload_slice = if inv_freqs.is_empty() {
            &EMPTY_ROPE_INV_FREQS_PLACEHOLDER[..]
        } else {
            inv_freqs
        };
        let buffer = TypedBuffer::storage_from(device.as_ref(), upload_slice).compute()?;
        drop(self.fast.set(FastInvFreq {
            dev_ptr,
            device: key.clone(),
            buffer: buffer.clone(),
        }));
        uploads.push(DeviceInvFreq {
            device: key,
            buffer: buffer.clone(),
        });
        drop(uploads);
        Ok(buffer)
    }
}
