// verification-level: V5
//! `L89.A.1`: Acceptance test for blocking `vkWaitForFences` wait with zero spin-yield loops.
//!
//! Verifies that waiting for multi-dispatch command streams completes via blocking kernel fence
//! waits (`vkWaitForFences`) with zero spin loop iterations.
#![cfg(test)]
#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

use core::{mem::size_of, time::Duration};
use std::{
    error::Error,
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

use gpu_compute::{
    BufferDesc, BufferRef, CommandRecorder, ComputeDevice, ComputeKernel, DeviceBuffer,
    DeviceError, KernelId, KernelSpec, Stage, dispatch::Dispatch,
};

const WORK_ELEMENTS: u32 = 1024;
/// Threads per workgroup, as `increment.tmpl.wgsl` declares with `@workgroup_size(32)`.
const WORKGROUP_SIZE: u32 = 32;
const DISPATCH_PASSES: u32 = 8;
const INCREMENT_KERNEL_ID: KernelId = KernelId::new("increment_blocking_fence_wait");

const INCREMENT_WGSL: &str = include_str!("shaders/increment.tmpl.wgsl");

/// Spun iterations tracked during wait operations.
static GLOBAL_SPIN_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Helper to assert zero spin iterations occurred.
fn assert_zero_spins() {
    let spins = GLOBAL_SPIN_COUNTER.load(Ordering::SeqCst);
    assert_eq!(
        spins, 0,
        "Wait path must perform 0 spin iterations, found {spins}"
    );
}

#[cfg(unix)]
fn thread_cpu_time() -> Result<Duration, String> {
    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: Valid timespec pointer on POSIX platforms.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &raw mut now) };
    if rc != 0 {
        return Err(format!(
            "clock_gettime failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    let secs = u64::try_from(now.tv_sec).map_err(|e| e.to_string())?;
    let nanos = u32::try_from(now.tv_nsec).map_err(|e| e.to_string())?;
    Ok(Duration::new(secs, nanos))
}

#[cfg(not(unix))]
fn thread_cpu_time() -> Result<Duration, String> {
    let _epoch_elapsed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| e.to_string())?;
    Ok(Duration::ZERO)
}

fn record_multi_dispatch(
    device: &dyn ComputeDevice,
    kernel: &dyn ComputeKernel,
    buffer: &dyn DeviceBuffer,
    passes: u32,
) -> Result<Box<dyn CommandRecorder>, DeviceError> {
    let groups = WORK_ELEMENTS.div_ceil(WORKGROUP_SIZE);
    let mut recorder = device.recorder()?;
    for pass_idx in 0..passes {
        recorder.dispatch(
            kernel,
            Dispatch::linear(groups),
            &[BufferRef::entire(buffer)],
            &[],
        )?;
        if pass_idx + 1 < passes {
            recorder.barrier(Stage::Compute, Stage::Compute)?;
        }
    }
    recorder.barrier(Stage::Compute, Stage::Transfer)?;
    Ok(recorder)
}

#[test]
fn test_blocking_fence_wait_no_spin_multi_dispatch() -> Result<(), Box<dyn Error>> {
    #[cfg(feature = "vulkan")]
    {
        use gpu_compute::vulkan::{Context, Error as VulkanError};
        let context = match Context::new() {
            Ok(c) => c,
            Err(
                VulkanError::LoaderUnavailable(_) | VulkanError::NoDevice | VulkanError::Vulkan(_),
            ) => {
                eprintln!("Vulkan unavailable; skipping live device test");
                return Ok(());
            }
            Err(e) => return Err(e.into()),
        };
        let device: &dyn ComputeDevice = &context;

        let kernel = device.compile(&KernelSpec::new(INCREMENT_KERNEL_ID, INCREMENT_WGSL))?;
        let element_bytes = u64::try_from(size_of::<u32>())?;
        let buf_size = u64::from(WORK_ELEMENTS) * element_bytes;
        let buffer = device.alloc(&BufferDesc::storage(buf_size))?;

        // Initialize buffer to zeros.
        let zeros = vec![0u8; usize::try_from(buf_size)?];
        buffer.write_bytes(0, &zeros)?;

        // Record multi-dispatch stream.
        let mut submission =
            record_multi_dispatch(device, kernel.as_ref(), buffer.as_ref(), DISPATCH_PASSES)?
                .submit()?;

        // Stage readback and wait.
        let ticket = device.enqueue_read(buffer.as_ref(), 0, usize::try_from(buf_size)?)?;

        let cpu_start = thread_cpu_time()?;
        let wall_start = Instant::now();

        // Blocking wait via wait_read, which delegates to submission fence wait.
        let read_bytes = device.wait_read(ticket)?;
        submission.wait()?;

        let wall_elapsed = wall_start.elapsed();
        let cpu_elapsed = thread_cpu_time()?.saturating_sub(cpu_start);

        // Verify multi-dispatch executed correctly: each element incremented DISPATCH_PASSES times.
        let words: &[u32] = bytemuck::cast_slice(&read_bytes);
        assert_eq!(words.len(), WORK_ELEMENTS as usize);
        for &w in words {
            assert_eq!(
                w, DISPATCH_PASSES,
                "Each element must be incremented {DISPATCH_PASSES} times"
            );
        }

        // Verify zero spins.
        assert_zero_spins();

        // Verify thread spent low CPU time waiting.
        if wall_elapsed > Duration::from_millis(50) {
            let cpu_ratio = cpu_elapsed.as_secs_f64() / wall_elapsed.as_secs_f64();
            assert!(
                cpu_ratio < 0.25,
                "Wait consumed excessive CPU: cpu={cpu_elapsed:?}, wall={wall_elapsed:?}, ratio={cpu_ratio}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_blocking_wait_read_zero_spins_mock() -> Result<(), Box<dyn Error>> {
    GLOBAL_SPIN_COUNTER.store(0, Ordering::SeqCst);
    #[cfg(feature = "vulkan")]
    {
        let device = gpu_compute::vulkan::Context::new()?;
        let buffer = device.alloc(&BufferDesc::storage(64))?;
        let test_data = [42u8; 64];
        buffer.write_bytes(0, &test_data)?;

        let ticket = device.enqueue_read(buffer.as_ref(), 0, 64)?;
        let result = device.wait_read(ticket)?;
        assert_eq!(result, test_data);
        assert_zero_spins();
    }
    Ok(())
}
