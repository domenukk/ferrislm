//! Non-owning per-device compute-kernel memoization helpers built on [`gpu_compute::PerDevice`].
//!
//! GPU backends (Vulkan [`gpu_compute::vulkan::Context`] and [`gpu_compute::WgpuDevice`]) keep
//! strong [`Arc<dyn ComputeKernel>`] handles inside their device-owned `kernel_cache` for the
//! lifetime of the device. Storing [`Weak<dyn ComputeKernel>`] in [`PerDevice`] ensures:
//!
//! - repeat lookups on a live device return the cached pipeline without template expansion or
//!   recompilation,
//! - dropping `Arc<dyn ComputeDevice>` releases backend `VkDevice` / `wgpu::Device` inner contexts
//!   immediately rather than pinning them in a `static` until another device probes the cache, and
//! - stale device slots are automatically evicted without pointer-reuse ABA hazards.
//!
//! Stateless [`flm_ops::device::cpu::CpuKernel`] values carry no device reference, so they are
//! retained directly to avoid repeating WGSL template expansion on [`flm_ops::CpuDevice`].

use std::sync::{Arc, Weak};

use gpu_compute::{ComputeDevice, ComputeKernel, PerDevice};

/// One cached compute kernel entry stored inside [`gpu_compute::PerDevice`].
#[derive(Clone)]
pub(crate) enum CachedKernel {
    /// Non-owning weak handle for GPU kernels owned by the device's `kernel_cache`.
    WeakGpu(Weak<dyn ComputeKernel>),
    /// Owning handle for stateless [`flm_ops::device::cpu::CpuKernel`] values.
    StrongCpu(Arc<dyn ComputeKernel>),
}

impl CachedKernel {
    /// Wraps `kernel` as a non-owning weak GPU entry or a stateless CPU entry.
    #[must_use]
    pub(crate) fn from_arc(kernel: &Arc<dyn ComputeKernel>) -> Self {
        if kernel.as_any().is::<flm_ops::device::cpu::CpuKernel>() {
            Self::StrongCpu(Arc::clone(kernel))
        } else {
            Self::WeakGpu(Arc::downgrade(kernel))
        }
    }

    /// Returns a live strong handle if the kernel is still resident.
    #[must_use]
    pub(crate) fn upgrade(&self) -> Option<Arc<dyn ComputeKernel>> {
        match self {
            Self::WeakGpu(weak) => weak.upgrade(),
            Self::StrongCpu(strong) => Some(Arc::clone(strong)),
        }
    }
}

/// Result of probing a [`CachedOptKernel`].
pub(crate) enum OptKernelLookup {
    /// Cached as unsupported on this device.
    Absent,
    /// Cached kernel is still resident and was upgraded to a strong handle.
    Live(Arc<dyn ComputeKernel>),
    /// Previously cached weak GPU kernel expired and must be recompiled.
    Expired,
}

/// Optional [`CachedKernel`] entry that distinguishes a cached `None` (unsupported on this device)
/// from an expired weak GPU kernel that needs recompilation.
#[derive(Clone)]
pub(crate) enum CachedOptKernel {
    /// Kernel is unsupported on this device; do not re-run capability checks or compilation.
    Absent,
    /// Kernel was compiled on this device.
    Present(CachedKernel),
}

impl CachedOptKernel {
    /// Wraps an optional compiled kernel.
    #[must_use]
    pub(crate) fn from_option(opt: Option<&Arc<dyn ComputeKernel>>) -> Self {
        match opt {
            Some(kernel) => Self::Present(CachedKernel::from_arc(kernel)),
            None => Self::Absent,
        }
    }

    /// Resolves this optional entry into [`OptKernelLookup::Absent`], [`OptKernelLookup::Live`],
    /// or [`OptKernelLookup::Expired`].
    #[must_use]
    pub(crate) fn upgrade(&self) -> OptKernelLookup {
        match self {
            Self::Absent => OptKernelLookup::Absent,
            Self::Present(cached) => match cached.upgrade() {
                Some(kernel) => OptKernelLookup::Live(kernel),
                None => OptKernelLookup::Expired,
            },
        }
    }
}

/// Weakly-stored kernel bundle cached inside [`gpu_compute::PerDevice`].
pub(crate) trait WeakKernelBundle: Clone + Sized {
    /// Strong handle type returned to callers.
    type Strong;

    /// Converts a freshly compiled strong bundle into its cacheable form.
    #[must_use]
    fn downgrade_from(strong: &Self::Strong) -> Self;

    /// Upgrades the cached entry to a live strong bundle, returning `None` if any weak handle expired.
    #[must_use]
    fn upgrade(&self) -> Option<Self::Strong>;
}

impl WeakKernelBundle for CachedKernel {
    type Strong = Arc<dyn ComputeKernel>;

    fn downgrade_from(strong: &Self::Strong) -> Self {
        Self::from_arc(strong)
    }

    fn upgrade(&self) -> Option<Self::Strong> {
        Self::upgrade(self)
    }
}

/// Retrieves a live kernel or bundle for `device` from `cache`, running `compile` outside the
/// cache lock on a miss.
///
/// Compilation errors are never cached, so a subsequent call retries cleanly.
///
/// # Errors
/// Propagates any error returned by `compile`.
pub(crate) fn get_or_compile_per_device<W, E>(
    cache: &PerDevice<W>,
    device: &Arc<dyn ComputeDevice>,
    compile: impl FnOnce() -> Result<W::Strong, E>,
) -> Result<W::Strong, E>
where
    W: WeakKernelBundle,
{
    if let Some(entry) = cache.get(device) {
        if let Some(live) = entry.upgrade() {
            return Ok(live);
        }
        cache.forget(device);
    }
    let compiled = compile()?;
    let weak_bundle = W::downgrade_from(&compiled);
    drop(cache.get_or_init(device, || weak_bundle));
    Ok(compiled)
}

#[cfg(test)]
mod tests {
    use core::any::Any;
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    use flm_ops::CpuDevice;
    use gpu_compute::{
        BufferDesc, ComputeDevice, ComputeKernel, DeviceBuffer, DeviceCaps, DeviceError, KernelId,
        KernelSpec, PerDevice, ReadbackTicket, recorder::CommandRecorder,
    };

    use super::{
        CachedKernel, CachedOptKernel, OptKernelLookup, WeakKernelBundle, get_or_compile_per_device,
    };

    const ID_TEST_GPU_KERNEL: KernelId = KernelId::new("test_per_device_gpu_kernel");
    const TEST_WG_SIZE: [u32; 3] = [64, 1, 1];
    const TEST_ERR_MSG: &str = "simulated compile failure";

    #[derive(Debug)]
    struct TestGpuKernel {
        id: KernelId,
    }

    impl ComputeKernel for TestGpuKernel {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn id(&self) -> KernelId {
            self.id
        }

        fn workgroup_size(&self) -> [u32; 3] {
            TEST_WG_SIZE
        }
    }

    #[derive(Debug)]
    struct CachingStubGpuDevice {
        caps: DeviceCaps,
        compiles: AtomicUsize,
        owned_kernels: Mutex<Vec<Arc<dyn ComputeKernel>>>,
    }

    impl CachingStubGpuDevice {
        fn new() -> Arc<Self> {
            let caps = CpuDevice::new().caps().clone();
            Arc::new(Self {
                caps,
                compiles: AtomicUsize::new(0),
                owned_kernels: Mutex::new(Vec::new()),
            })
        }

        fn compile_and_retain(&self) -> Arc<dyn ComputeKernel> {
            self.compiles.fetch_add(1, Ordering::Relaxed);
            let k: Arc<dyn ComputeKernel> = Arc::new(TestGpuKernel {
                id: ID_TEST_GPU_KERNEL,
            });
            self.owned_kernels
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(Arc::clone(&k));
            k
        }
    }

    impl ComputeDevice for CachingStubGpuDevice {
        fn caps(&self) -> &DeviceCaps {
            &self.caps
        }

        fn alloc(&self, _desc: &BufferDesc) -> gpu_compute::Result<Arc<dyn DeviceBuffer>> {
            Err(DeviceError::Unsupported("stub".to_owned()))
        }

        fn compile(&self, _spec: &KernelSpec<'_>) -> gpu_compute::Result<Arc<dyn ComputeKernel>> {
            Ok(self.compile_and_retain())
        }

        fn recorder(&self) -> gpu_compute::Result<Box<dyn CommandRecorder>> {
            Err(DeviceError::Unsupported("stub".to_owned()))
        }

        fn enqueue_read(
            &self,
            _buffer: &dyn DeviceBuffer,
            _offset: usize,
            _len: usize,
        ) -> gpu_compute::Result<ReadbackTicket> {
            Err(DeviceError::Unsupported("stub".to_owned()))
        }

        fn poll_read(&self, _ticket: ReadbackTicket) -> gpu_compute::Result<Option<Vec<u8>>> {
            Err(DeviceError::Unsupported("stub".to_owned()))
        }

        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    #[derive(Clone)]
    struct WeakOptPair {
        present: CachedOptKernel,
        absent: CachedOptKernel,
    }

    impl WeakKernelBundle for WeakOptPair {
        type Strong = (
            Option<Arc<dyn ComputeKernel>>,
            Option<Arc<dyn ComputeKernel>>,
        );

        fn downgrade_from(strong: &Self::Strong) -> Self {
            Self {
                present: CachedOptKernel::from_option(strong.0.as_ref()),
                absent: CachedOptKernel::from_option(strong.1.as_ref()),
            }
        }

        fn upgrade(&self) -> Option<Self::Strong> {
            let first = match self.present.upgrade() {
                OptKernelLookup::Absent => None,
                OptKernelLookup::Live(k) => Some(k),
                OptKernelLookup::Expired => return None,
            };
            let second = match self.absent.upgrade() {
                OptKernelLookup::Absent => None,
                OptKernelLookup::Live(k) => Some(k),
                OptKernelLookup::Expired => return None,
            };
            Some((first, second))
        }
    }

    fn as_device<D: ComputeDevice + 'static>(dev: &Arc<D>) -> Arc<dyn ComputeDevice> {
        let cloned: Arc<D> = Arc::clone(dev);
        cloned
    }

    #[test]
    fn gpu_weak_cache_reuses_isolates_and_releases_on_drop() {
        let cache: PerDevice<CachedKernel> = PerDevice::new();
        let stub_a = CachingStubGpuDevice::new();
        let dev_a = as_device(&stub_a);
        let stub_b = CachingStubGpuDevice::new();
        let dev_b = as_device(&stub_b);

        let err_res: Result<Arc<dyn ComputeKernel>, &'static str> =
            get_or_compile_per_device(&cache, &dev_a, || Err(TEST_ERR_MSG));
        assert_eq!(err_res.unwrap_err(), TEST_ERR_MSG);
        assert_eq!(stub_a.compiles.load(Ordering::Relaxed), 0);

        let ka1 = get_or_compile_per_device::<CachedKernel, &'static str>(&cache, &dev_a, || {
            Ok(stub_a.compile_and_retain())
        })
        .expect("initial compile on dev_a");
        let ka2 = get_or_compile_per_device::<CachedKernel, &'static str>(&cache, &dev_a, || {
            Ok(stub_a.compile_and_retain())
        })
        .expect("cached hit on dev_a");
        assert!(Arc::ptr_eq(&ka1, &ka2));
        assert_eq!(stub_a.compiles.load(Ordering::Relaxed), 1);

        let kb1 = get_or_compile_per_device::<CachedKernel, &'static str>(&cache, &dev_b, || {
            Ok(stub_b.compile_and_retain())
        })
        .expect("initial compile on dev_b");
        assert!(!Arc::ptr_eq(&ka1, &kb1));
        assert_eq!(stub_b.compiles.load(Ordering::Relaxed), 1);

        let weak_dev_a = Arc::downgrade(&dev_a);
        let weak_ka = Arc::downgrade(&ka1);
        drop(ka1);
        drop(ka2);
        drop(stub_a);
        drop(dev_a);

        assert_eq!(
            weak_dev_a.strong_count(),
            0,
            "PerDevice must not keep dropped ComputeDevice alive"
        );
        assert_eq!(
            weak_ka.strong_count(),
            0,
            "weak GPU kernel cache must release kernel immediately when device drops"
        );
        assert_eq!(
            cache.purge_stale(),
            1,
            "stale slot for dropped device must be pruned"
        );
    }

    #[test]
    fn cpu_kernel_entry_reuses_without_pinning_device() {
        let cache: PerDevice<CachedKernel> = PerDevice::new();
        let cpu = Arc::new(CpuDevice::new());
        let dev = as_device(&cpu);
        let spec = KernelSpec::new(flm_ops::kernels::kv_precision::ID_PACK_KV_BF16, "");

        let k1 = get_or_compile_per_device(&cache, &dev, || dev.compile(&spec))
            .expect("compile on CpuDevice");
        let k2 = get_or_compile_per_device(&cache, &dev, || dev.compile(&spec))
            .expect("cached hit on CpuDevice");
        assert!(Arc::ptr_eq(&k1, &k2));
        assert_eq!(cpu.compile_count(), 1);

        let weak_dev = Arc::downgrade(&dev);
        drop(k1);
        drop(k2);
        drop(cpu);
        drop(dev);
        assert_eq!(weak_dev.strong_count(), 0);
        assert_eq!(cache.purge_stale(), 1);
    }

    #[test]
    fn cached_opt_kernel_preserves_absent_without_recompiling() {
        let cache: PerDevice<WeakOptPair> = PerDevice::new();
        let stub = CachingStubGpuDevice::new();
        let dev = as_device(&stub);
        let calls = AtomicUsize::new(0);

        let first = get_or_compile_per_device::<WeakOptPair, &'static str>(&cache, &dev, || {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok((Some(stub.compile_and_retain()), None))
        })
        .expect("first opt compile");
        let second = get_or_compile_per_device::<WeakOptPair, &'static str>(&cache, &dev, || {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok((Some(stub.compile_and_retain()), None))
        })
        .expect("cached opt hit");

        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(second.1.is_none());
        assert!(Arc::ptr_eq(
            first.0.as_ref().expect("present"),
            second.0.as_ref().expect("present"),
        ));

        // Drop all strong kernel handles while keeping `dev` alive to exercise
        // `OptKernelLookup::Expired` + `cache.forget(device)` and clean recompilation.
        let expired_weak = Arc::downgrade(first.0.as_ref().expect("present"));
        drop(first);
        drop(second);
        stub.owned_kernels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        assert_eq!(expired_weak.strong_count(), 0);
        assert!(matches!(
            cache
                .get(&dev)
                .expect("slot still present")
                .present
                .upgrade(),
            OptKernelLookup::Expired
        ));

        let recompiled =
            get_or_compile_per_device::<WeakOptPair, &'static str>(&cache, &dev, || {
                calls.fetch_add(1, Ordering::Relaxed);
                Ok((Some(stub.compile_and_retain()), None))
            })
            .expect("recompile after weak expiry");
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert!(recompiled.1.is_none());

        let cached_again =
            get_or_compile_per_device::<WeakOptPair, &'static str>(&cache, &dev, || {
                calls.fetch_add(1, Ordering::Relaxed);
                Ok((Some(stub.compile_and_retain()), None))
            })
            .expect("hit after forget and recompile");
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert!(Arc::ptr_eq(
            recompiled.0.as_ref().expect("present"),
            cached_again.0.as_ref().expect("present"),
        ));
    }
}
