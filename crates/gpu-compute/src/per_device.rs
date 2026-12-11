//! [`PerDevice`]: a `static`-friendly memo of one value per live [`ComputeDevice`].
//!
//! Libraries that build a *bundle* of kernels (or any other device-derived state, such as
//! lookup tables uploaded once) want "compute once per device, drop when the device drops".
//! [`ComputeDevice::compile`] already memoizes individual kernels, but a bundle still costs a
//! template build plus several cache probes; [`PerDevice`] reduces it to one pointer compare.
//!
//! ```rust
//! use std::sync::Arc;
//!
//! use gpu_compute::{ComputeDevice, ComputeKernel, DeviceError, PerDevice};
//!
//! #[derive(Clone)]
//! struct MyKernels {
//!     scale: Arc<dyn ComputeKernel>,
//! }
//!
//! fn my_kernels(device: &Arc<dyn ComputeDevice>) -> Result<MyKernels, DeviceError> {
//!     static KERNELS: PerDevice<MyKernels> = PerDevice::new();
//!     KERNELS.get_or_try_init(device, || {
//!         # let spec = gpu_compute::KernelSpec::new(gpu_compute::KernelId::new("scale"), "");
//!         Ok(MyKernels { scale: device.compile(&spec)? })
//!     })
//! }
//! ```

use std::sync::{Arc, Mutex, PoisonError, Weak};

use crate::device::ComputeDevice;

/// One value of type `T` per live [`ComputeDevice`], usable in a `static`.
///
/// Entries are keyed by device identity and hold only a [`Weak`] reference, so a dropped device
/// is never kept alive; its entry is pruned on the next access. Initialization runs **outside**
/// the internal lock, and evicted or cleared `T` values are also **dropped outside** the internal
/// lock so a `Drop` implementation may safely touch other [`PerDevice`] statics or even call back
/// into this one without deadlocking. If two threads initialize the same device concurrently, both
/// run their initializer and the first to finish wins; `T` should therefore be cheap to discard
/// (kernel bundles are, since compiled kernels are memoized by the device).
///
/// # Strong-reference cycle caveat
///
/// Values stored in [`PerDevice`] should **not** hold a strong `Arc<dyn ComputeDevice>` to the
/// same device (directly or transitively via `T`). Doing so forms a reference cycle with the
/// memo slot and prevents the [`Weak`] key's `strong_count()` from dropping to zero until
/// [`PerDevice::forget`] or [`PerDevice::clear`] is called. Compiled backend kernels that retain
/// only a backend-internal `Arc<Inner>` without pinning the outer `Arc<dyn ComputeDevice>` are
/// unaffected once callers drop the `Arc<dyn ComputeDevice>`, although the GPU inner context stays
/// alive until the stale slot is collected by [`PerDevice::purge_stale`], [`PerDevice::clear`], or
/// the next access.
pub struct PerDevice<T> {
    entries: Mutex<Vec<(Weak<dyn ComputeDevice>, T)>>,
}

impl<T> Default for PerDevice<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> core::fmt::Debug for PerDevice<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let live = self
            .entries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|(weak, _)| weak.strong_count() > 0)
            .count();
        f.debug_struct("PerDevice")
            .field("live_devices", &live)
            .finish()
    }
}

/// Returns `true` if `weak` still points at the live `device`.
fn is_same_device(weak: &Weak<dyn ComputeDevice>, device: &Arc<dyn ComputeDevice>) -> bool {
    weak.strong_count() > 0 && core::ptr::addr_eq(weak.as_ptr(), Arc::as_ptr(device))
}

/// Extracts entries failing `keep` so they can be dropped after the mutex guard is released.
fn drain_where<T>(
    entries: &mut Vec<(Weak<dyn ComputeDevice>, T)>,
    mut keep: impl FnMut(&Weak<dyn ComputeDevice>) -> bool,
) -> Vec<(Weak<dyn ComputeDevice>, T)> {
    let mut evicted = Vec::new();
    let mut idx = 0;
    while idx < entries.len() {
        let should_keep = entries.get(idx).is_some_and(|(weak, _)| keep(weak));
        if should_keep {
            idx = idx.saturating_add(1);
        } else {
            evicted.push(entries.swap_remove(idx));
        }
    }
    evicted
}

impl<T> PerDevice<T> {
    /// Creates an empty memo; `const`, so it can initialize a `static`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Mutex::new(Vec::new()),
        }
    }

    /// Drops the value cached for `device` (plus any stale entries whose device has been
    /// dropped), releasing all evicted `T` values **after** dropping the internal lock.
    pub fn forget(&self, device: &Arc<dyn ComputeDevice>) {
        let evicted = {
            let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
            drain_where(&mut entries, |weak| {
                weak.strong_count() > 0 && !is_same_device(weak, device)
            })
        };
        drop(evicted);
    }

    /// Prunes entries whose backing [`ComputeDevice`] has already been dropped, returning the
    /// number of stale entries removed.
    ///
    /// Removed `T` values are dropped **outside** the internal mutex.
    pub fn purge_stale(&self) -> usize {
        let evicted = {
            let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
            drain_where(&mut entries, |weak| weak.strong_count() > 0)
        };
        let count = evicted.len();
        drop(evicted);
        count
    }

    /// Removes and drops every cached entry in this memo, both live and stale.
    ///
    /// All dropped `T` values run their destructors **outside** the internal mutex.
    pub fn clear(&self) {
        let evicted = {
            let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
            core::mem::take(&mut *entries)
        };
        drop(evicted);
    }
}

impl<T: Clone> PerDevice<T> {
    /// Returns the value for `device` if one has been initialized.
    #[must_use]
    pub fn get(&self, device: &Arc<dyn ComputeDevice>) -> Option<T> {
        let (found, evicted) = {
            let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
            let evicted = drain_where(&mut entries, |weak| weak.strong_count() > 0);
            let found = entries
                .iter()
                .find(|(weak, _)| is_same_device(weak, device))
                .map(|(_, value)| value.clone());
            drop(entries);
            (found, evicted)
        };
        drop(evicted);
        found
    }

    /// Returns the value for `device`, running `init` on first use.
    ///
    /// # Errors
    /// Returns whatever `init` returns; nothing is cached on error, so the next call retries.
    pub fn get_or_try_init<E>(
        &self,
        device: &Arc<dyn ComputeDevice>,
        init: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E> {
        if let Some(existing) = self.get(device) {
            return Ok(existing);
        }
        let value = init()?;
        let (winner, evicted, discarded) = {
            let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
            let evicted = drain_where(&mut entries, |weak| weak.strong_count() > 0);
            let found = entries
                .iter()
                .find(|(weak, _)| is_same_device(weak, device))
                .map(|(_, existing)| existing.clone());
            let (winner, discarded) = if let Some(existing) = found {
                (existing, Some(value))
            } else {
                entries.push((Arc::downgrade(device), value.clone()));
                (value, None)
            };
            drop(entries);
            (winner, evicted, discarded)
        };
        drop(evicted);
        drop(discarded);
        Ok(winner)
    }

    /// Returns the value for `device`, running the infallible `init` on first use.
    pub fn get_or_init(&self, device: &Arc<dyn ComputeDevice>, init: impl FnOnce() -> T) -> T {
        match self.get_or_try_init::<core::convert::Infallible>(device, || Ok(init())) {
            Ok(value) => value,
            Err(never) => match never {},
        }
    }
}

#[cfg(test)]
mod tests {
    use core::any::Any;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use super::PerDevice;
    use crate::{
        buffer::{BufferDesc, DeviceBuffer},
        caps::DeviceCaps,
        device::ComputeDevice,
        error::DeviceError,
        kernel::{ComputeKernel, KernelSpec},
        recorder::CommandRecorder,
    };

    #[derive(Debug)]
    struct DummyDevice;

    impl ComputeDevice for DummyDevice {
        fn caps(&self) -> &DeviceCaps {
            static CAPS: std::sync::OnceLock<DeviceCaps> = std::sync::OnceLock::new();
            CAPS.get_or_init(crate::caps::stub_test_caps)
        }

        fn alloc(&self, _desc: &BufferDesc) -> crate::Result<Arc<dyn DeviceBuffer>> {
            Err(DeviceError::Unsupported("dummy".to_owned()))
        }

        fn compile(&self, _spec: &KernelSpec<'_>) -> crate::Result<Arc<dyn ComputeKernel>> {
            Err(DeviceError::Unsupported("dummy".to_owned()))
        }

        fn recorder(&self) -> crate::Result<Box<dyn CommandRecorder>> {
            Err(DeviceError::Unsupported("dummy".to_owned()))
        }

        fn enqueue_read(
            &self,
            _buffer: &dyn DeviceBuffer,
            _offset: usize,
            _len: usize,
        ) -> crate::Result<crate::device::ReadbackTicket> {
            Err(DeviceError::Unsupported("dummy".to_owned()))
        }

        fn poll_read(
            &self,
            _ticket: crate::device::ReadbackTicket,
        ) -> crate::Result<Option<Vec<u8>>> {
            Err(DeviceError::Unsupported("dummy".to_owned()))
        }

        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    #[test]
    fn reentrant_drop_on_eviction_and_clear_does_not_deadlock() {
        #[derive(Clone)]
        struct Reentrant {
            memo: Arc<PerDevice<Self>>,
            drops: Arc<AtomicUsize>,
            recurse_on_drop: bool,
        }

        impl Drop for Reentrant {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::Relaxed);
                if self.recurse_on_drop {
                    // Would deadlock immediately if the MutexGuard were still held during Drop.
                    let _purged = self.memo.purge_stale();
                }
            }
        }

        let memo: Arc<PerDevice<Reentrant>> = Arc::new(PerDevice::new());
        let drops = Arc::new(AtomicUsize::new(0));
        let dev: Arc<dyn ComputeDevice> = Arc::new(DummyDevice);
        let stored = Reentrant {
            memo: Arc::clone(&memo),
            drops: Arc::clone(&drops),
            recurse_on_drop: true,
        };
        let returned = memo.get_or_init(&dev, || stored);
        drop(returned);

        // Drop the device so the entry becomes stale, then purge it.
        drop(dev);
        assert_eq!(memo.purge_stale(), 1);
        assert_eq!(memo.purge_stale(), 0);
        assert!(drops.load(Ordering::Relaxed) >= 1);

        // Also test `clear()` re-entrancy on a live device.
        let live: Arc<dyn ComputeDevice> = Arc::new(DummyDevice);
        let v = memo.get_or_init(&live, || Reentrant {
            memo: Arc::clone(&memo),
            drops: Arc::clone(&drops),
            recurse_on_drop: true,
        });
        drop(v);
        memo.clear();
        assert!(memo.get(&live).is_none());
    }
}
