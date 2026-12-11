// verification-level: V5
//! `L89.A.1`: [`ComputeDevice::wait_read`] blocks without spinning.
//!
//! Before this item `flm-engine`'s `poll_ticket_blocking` spun on `poll_read` (`spin_loop` ×32,
//! then `yield_now` forever) for the whole GPU wait of every token: one hot core for the entire
//! decode. These tests measure the waiting thread's *own* CPU time
//! (`clock_gettime(CLOCK_THREAD_CPUTIME_ID)`) across a wait of at least [`MIN_WAIT`] and require
//! it to stay below [`WAIT_CPU_FRACTION_MAX`] of the wall time:
//!
//! 1. the trait default (poll + bounded `park_timeout` backoff) on a mock device whose readback
//!    only becomes ready [`MOCK_READY_AFTER`] after it was enqueued;
//! 2. the Vulkan override (`vkWaitForFences`) under Lavapipe, on a readback queued behind real
//!    device work sized to take [`TARGET_DEVICE_WORK`];
//! 3. a positive control: the very loop that was replaced, run through the same instrument, must
//!    be *seen* burning CPU — otherwise the first two tests could not fail.
#![cfg(test)]

use core::{any::Any, fmt, time::Duration};
use std::{
    collections::BTreeMap,
    error::Error,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use gpu_compute::{
    BufferDesc, BufferHandle, CommandRecorder, ComputeDevice, ComputeKernel, DeviceBuffer,
    DeviceCaps, DeviceError, DeviceKindHint, KernelSpec, MailboxSupport, ReadbackTicket,
    SubgroupSupport, UploadStrategy, device::WAIT_READ_BACKOFF_MAX, readback::ERR_UNKNOWN_TICKET,
};

/// Waits shorter than this say nothing about spinning.
const MIN_WAIT: Duration = Duration::from_millis(100);

/// Largest share of a wait's wall time the waiting thread may spend on the CPU.
const WAIT_CPU_FRACTION_MAX: f64 = 0.10;

/// Smallest on-CPU share the replaced spin loop must show for the instrument to be trusted.
const SPIN_CPU_FRACTION_MIN: f64 = 0.25;

/// How long after `enqueue_read` the mock device reports a readback complete.
const MOCK_READY_AFTER: Duration = Duration::from_millis(300);

/// Wall time the device work in the Lavapipe test is sized to occupy.
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
const TARGET_DEVICE_WORK: Duration = Duration::from_millis(400);

/// Polls the default backoff may need beyond `MOCK_READY_AFTER / WAIT_READ_BACKOFF_MAX`: the
/// ramp from the initial pause to the bound, plus a spurious wake-up or two.
const BACKOFF_POLL_SLACK: u128 = 16;

/// Spins the replaced loop took before it started yielding.
const SPIN_ITERS_BEFORE_YIELD: u32 = 32;

/// Bytes the mock device hands back.
const PATTERN: [u8; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];

/// Milliseconds per second, for printing durations.
const MILLIS_PER_SEC: f64 = 1_000.0;

/// Percent per unit fraction, for printing shares.
const PERCENT_PER_UNIT: f64 = 100.0;

/// CPU time the calling thread has consumed so far.
#[cfg(unix)]
fn thread_cpu_time() -> Result<Duration, String> {
    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `now` is a live, writable `timespec` for the duration of the call, and
    // `CLOCK_THREAD_CPUTIME_ID` is a clock id every supported host defines.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &raw mut now) };
    if rc != 0 {
        return Err(format!(
            "clock_gettime(CLOCK_THREAD_CPUTIME_ID) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    let secs = u64::try_from(now.tv_sec).map_err(|err| format!("negative tv_sec: {err}"))?;
    let nanos = u32::try_from(now.tv_nsec).map_err(|err| format!("tv_nsec out of range: {err}"))?;
    Ok(Duration::new(secs, nanos))
}

/// CPU time the calling thread has consumed so far (Windows `GetThreadTimes` in 100ns ticks).
#[cfg(windows)]
fn thread_cpu_time() -> Result<Duration, String> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut core::ffi::c_void;
        fn GetThreadTimes(
            h_thread: *mut core::ffi::c_void,
            creation_time: *mut u64,
            exit_time: *mut u64,
            kernel_time: *mut u64,
            user_time: *mut u64,
        ) -> i32;
    }
    let mut creation = 0u64;
    let mut exit = 0u64;
    let mut kernel = 0u64;
    let mut user = 0u64;
    // SAFETY: `GetCurrentThread` returns a pseudo-handle valid for the calling thread.
    let h_thread = unsafe { GetCurrentThread() };
    // SAFETY: `h_thread` is valid for the calling thread, and all four out-pointers are valid stack `u64` variables.
    let ok = unsafe {
        GetThreadTimes(
            h_thread,
            &raw mut creation,
            &raw mut exit,
            &raw mut kernel,
            &raw mut user,
        )
    };
    if ok == 0 {
        return Err(format!(
            "GetThreadTimes failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    let total_100ns = kernel.saturating_add(user);
    Ok(Duration::from_nanos(total_100ns.saturating_mul(100)))
}

/// Wall-clock and thread-CPU time of one wait.
#[derive(Debug, Clone, Copy)]
struct WaitSample {
    wall: Duration,
    cpu: Duration,
}

impl WaitSample {
    /// Share of the wall time the thread spent on the CPU.
    fn cpu_fraction(self) -> f64 {
        self.cpu.as_secs_f64() / self.wall.as_secs_f64()
    }

    /// Fails unless the wait was long enough to judge and the thread stayed off the CPU.
    fn check_not_spinning(self) -> Result<(), String> {
        if self.wall < MIN_WAIT {
            return Err(format!(
                "wait too short to judge: {self} (need >= {} ms)",
                MIN_WAIT.as_secs_f64() * MILLIS_PER_SEC
            ));
        }
        if self.cpu_fraction() >= WAIT_CPU_FRACTION_MAX {
            return Err(format!(
                "waiting thread spun: {self} (limit {:.0} % of wall time)",
                WAIT_CPU_FRACTION_MAX * PERCENT_PER_UNIT
            ));
        }
        Ok(())
    }
}

impl fmt::Display for WaitSample {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "wall {:.1} ms, cpu {:.3} ms, on-cpu {:.2} %",
            self.wall.as_secs_f64() * MILLIS_PER_SEC,
            self.cpu.as_secs_f64() * MILLIS_PER_SEC,
            self.cpu_fraction() * PERCENT_PER_UNIT
        )
    }
}

/// Runs `wait` and reports how long it took and how much of that the thread spent on the CPU.
fn measure_wait<T>(
    wait: impl FnOnce() -> Result<T, DeviceError>,
) -> Result<(T, WaitSample), Box<dyn Error>> {
    let cpu_start = thread_cpu_time()?;
    let wall_start = Instant::now();
    let value = wait()?;
    let wall = wall_start.elapsed();
    let cpu = thread_cpu_time()?.saturating_sub(cpu_start);
    Ok((value, WaitSample { wall, cpu }))
}

/// The spin loop `poll_ticket_blocking` ran before `L89.A.1`, kept only as the positive control.
fn spin_wait(device: &dyn ComputeDevice, ticket: ReadbackTicket) -> Result<Vec<u8>, DeviceError> {
    loop {
        if let Some(bytes) = device.poll_read(ticket)? {
            return Ok(bytes);
        }
        for _ in 0..SPIN_ITERS_BEFORE_YIELD {
            core::hint::spin_loop();
        }
    }
}

/// A readback the [`DelayedDevice`] hands back once `ready_at` has passed.
#[derive(Debug)]
struct DelayedReadback {
    ready_at: Instant,
    bytes: Vec<u8>,
}

#[derive(Debug)]
struct TestBuffer {
    bytes: Mutex<Vec<u8>>,
    size_bytes: u64,
}

impl DeviceBuffer for TestBuffer {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn handle(&self) -> BufferHandle {
        BufferHandle(1)
    }

    fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<(), DeviceError> {
        let start = usize::try_from(offset).map_err(|err| DeviceError::Backend {
            message: err.to_string(),
        })?;
        let end = start.saturating_add(data.len());
        self.bytes
            .lock()
            .map_err(|err| DeviceError::Backend {
                message: err.to_string(),
            })?
            .get_mut(start..end)
            .ok_or(DeviceError::OutOfBounds {
                offset,
                size: data.len() as u64,
                buffer_size: self.size_bytes,
            })?
            .copy_from_slice(data);
        Ok(())
    }

    fn read_bytes(&self, offset: u64, dst: &mut [u8]) -> Result<(), DeviceError> {
        let start = usize::try_from(offset).map_err(|err| DeviceError::Backend {
            message: err.to_string(),
        })?;
        let end = start.saturating_add(dst.len());
        let src = self
            .bytes
            .lock()
            .map_err(|err| DeviceError::Backend {
                message: err.to_string(),
            })?
            .get(start..end)
            .ok_or(DeviceError::OutOfBounds {
                offset,
                size: dst.len() as u64,
                buffer_size: self.size_bytes,
            })?
            .to_vec();
        dst.copy_from_slice(&src);
        Ok(())
    }
}

/// A host device whose readbacks stay in flight for a fixed time after they are enqueued.
///
/// Only the readback path is implemented, so that the *default* [`ComputeDevice::wait_read`]
/// is what gets exercised.
#[derive(Debug)]
struct DelayedDevice {
    caps: DeviceCaps,
    ready_after: Duration,
    pending: Mutex<BTreeMap<ReadbackTicket, DelayedReadback>>,
    polls: AtomicU64,
}

impl DelayedDevice {
    const fn new(ready_after: Duration) -> Self {
        Self {
            caps: DeviceCaps {
                subgroup: SubgroupSupport::CPU_REFERENCE,
                max_storage_buffer_range: 1 << 20,
                max_buffer_size: 1 << 20,
                min_storage_buffer_offset_alignment: 256,
                max_bindings_per_dispatch: 8,
                max_push_constant_size: 128,
                supports_f16: false,
                supports_timestamps: false,
                supports_cooperative_matrix: false,
                supports_cooperative_matrix2: false,
                supports_shader_bfloat16: false,
                supports_metal_objects: false,
                has_integer_dot_product: false,
                max_workgroup_invocations: 256,
                supports_aliased_storage_bindings: true,
                mailbox_support: MailboxSupport::PersistentlyMapped,
                upload_strategy: UploadStrategy::DirectUnified,
                kind_hint: DeviceKindHint::Cpu,
                vendor_id: 0,
                device_id: 0,
                driver_version: 0,
                architecture: gpu_compute::caps::GpuArchitecture::Generic,
                kernel_tuning: gpu_compute::caps::TUNING_GENERIC,
            },
            ready_after,
            pending: Mutex::new(BTreeMap::new()),
            polls: AtomicU64::new(0),
        }
    }

    /// How many times `poll_read` has been called.
    fn polls(&self) -> u64 {
        self.polls.load(Ordering::Relaxed)
    }
}

impl ComputeDevice for DelayedDevice {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let len = usize::try_from(desc.size_bytes).map_err(|err| DeviceError::Backend {
            message: err.to_string(),
        })?;
        Ok(Arc::new(TestBuffer {
            bytes: Mutex::new(vec![0_u8; len]),
            size_bytes: desc.size_bytes,
        }))
    }

    fn compile(&self, _spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        Err(DeviceError::Backend {
            message: "DelayedDevice only exercises readback waiting".to_owned(),
        })
    }

    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        Err(DeviceError::Backend {
            message: "DelayedDevice only exercises readback waiting".to_owned(),
        })
    }

    fn enqueue_read(
        &self,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        let offset_bytes = u64::try_from(offset).map_err(|err| DeviceError::Backend {
            message: err.to_string(),
        })?;
        let mut bytes = vec![0_u8; len];
        buffer.read_bytes(offset_bytes, &mut bytes)?;
        let ticket = ReadbackTicket::next();
        self.pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(
                ticket,
                DelayedReadback {
                    ready_at: Instant::now() + self.ready_after,
                    bytes,
                },
            );
        Ok(ticket)
    }

    fn poll_read(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        self.polls.fetch_add(1, Ordering::Relaxed);
        let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        let entry = pending.get(&ticket).ok_or_else(|| DeviceError::Backend {
            message: format!("{ERR_UNKNOWN_TICKET}({})", ticket.id()),
        })?;
        if Instant::now() < entry.ready_at {
            return Ok(None);
        }
        Ok(pending.remove(&ticket).map(|ready| ready.bytes))
    }
}

/// Enqueues a readback of [`PATTERN`] on a fresh [`DelayedDevice`].
fn delayed_readback() -> Result<(DelayedDevice, ReadbackTicket), DeviceError> {
    let device = DelayedDevice::new(MOCK_READY_AFTER);
    let pattern_len = u64::try_from(PATTERN.len()).map_err(|err| DeviceError::Backend {
        message: err.to_string(),
    })?;
    let buffer = device.alloc(&BufferDesc::storage(pattern_len))?;
    buffer.write_bytes(0, &PATTERN)?;
    let ticket = device.enqueue_read(buffer.as_ref(), 0, PATTERN.len())?;
    Ok((device, ticket))
}

#[test]
fn default_wait_read_parks_between_polls_instead_of_spinning() -> Result<(), Box<dyn Error>> {
    let (device, ticket) = delayed_readback()?;
    let (bytes, sample) = measure_wait(|| device.wait_read(ticket))?;
    println!(
        "default wait_read on the mock device: {sample}, {} polls",
        device.polls()
    );
    assert_eq!(bytes, PATTERN);
    sample.check_not_spinning()?;

    // The backoff must reach its bound: at one poll per `WAIT_READ_BACKOFF_MAX` the wait needs
    // about `MOCK_READY_AFTER / WAIT_READ_BACKOFF_MAX` polls, and never many more.
    let max_polls = MOCK_READY_AFTER
        .as_nanos()
        .div_ceil(WAIT_READ_BACKOFF_MAX.as_nanos())
        + BACKOFF_POLL_SLACK;
    let polls = u128::from(device.polls());
    assert!(
        polls <= max_polls,
        "default wait_read polled {polls} times in {sample}; at most {max_polls} expected"
    );
    Ok(())
}

#[test]
fn instrument_sees_the_replaced_spin_loop_burning_cpu() -> Result<(), Box<dyn Error>> {
    let (device, ticket) = delayed_readback()?;
    let (bytes, sample) = measure_wait(|| spin_wait(&device, ticket))?;
    println!(
        "replaced spin loop on the mock device: {sample}, {} polls",
        device.polls()
    );
    assert_eq!(bytes, PATTERN);
    assert!(
        sample.wall >= MIN_WAIT,
        "positive control waited too briefly to judge: {sample}"
    );
    assert!(
        sample.cpu_fraction() >= SPIN_CPU_FRACTION_MIN,
        "the instrument did not see the spin loop burn CPU: {sample}; \
         the non-spinning assertions above could not fail"
    );
    Ok(())
}

// The `test_shader` module is generated by `build.rs`, which also validates every
// file in `tests/shaders/`.
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
include!(concat!(env!("OUT_DIR"), "/test_shader.rs"));

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
mod vulkan {
    use core::{mem::size_of, time::Duration};
    use std::{error::Error, time::Instant};

    use gpu_compute::{
        BufferDesc, BufferRef, CommandRecorder, ComputeDevice, ComputeKernel, DeviceBuffer,
        DeviceError, Dispatch, KernelId, KernelSpec, Stage,
        vulkan::{Context, Error as VulkanError},
    };

    use super::{MILLIS_PER_SEC, TARGET_DEVICE_WORK, measure_wait, test_shader};

    /// Kernel id the increment shader is compiled under.
    const INCREMENT_KERNEL_ID: KernelId = KernelId::new("l89_increment");

    /// Threads per workgroup, as `increment.tmpl.wgsl` declares with `@workgroup_size(32)`.
    const INCREMENT_WORKGROUP_SIZE: u32 = 32;

    /// Elements one pass of the increment kernel walks (4 MiB of `u32`, 32,768 workgroups <= 65,535 Vulkan limit),
    /// large enough that [`MAX_WORK_PASSES`] passes outlast the wait threshold even on a fast discrete GPU.
    const WORK_ELEMENTS: u32 = 1 << 20;

    /// Passes in the untimed warm-up submission that pays the driver's lazy shader
    /// specialisation.
    const WARMUP_PASSES: u32 = 1;

    /// Initial passes in the timed calibration submission; doubled/quadrupled dynamically on
    /// fast discrete GPUs until the wait reaches [`CALIBRATION_MIN_DURATION`].
    const CALIBRATION_PASSES: u32 = 32;

    /// Minimum device wait duration required before extrapolating per-pass GPU time, so fixed
    /// submit/wakeup latency and GPU clock ramp-up are amortized out.
    const CALIBRATION_MIN_DURATION: Duration = Duration::from_millis(25);

    /// Upper bound on a single calibration batch size.
    const MAX_CALIBRATION_PASSES: u32 = 4_096;

    /// Multiplier applied to the calibration batch while the wait stays below
    /// [`CALIBRATION_MIN_DURATION`].
    const CALIBRATION_GROWTH_FACTOR: u32 = 4;

    /// Bounds on the passes recorded into the timed command list.
    const MIN_WORK_PASSES: u128 = 1;
    const MAX_WORK_PASSES: u128 = 65_536;

    /// Floor for a measured wait duration, so a zero reading cannot divide by zero.
    const MIN_MEASURED_WAIT_NANOS: u128 = 1;

    /// Elements read back from the head of the work buffer.
    const READBACK_ELEMENTS: usize = 8;

    /// Records `passes` increment passes over `buffer`, each fenced from the next, and closes
    /// with a compute-to-transfer barrier so a readback copy submitted afterwards is ordered
    /// behind the last pass.
    fn record_passes(
        device: &dyn ComputeDevice,
        kernel: &dyn ComputeKernel,
        buffer: &dyn DeviceBuffer,
        passes: u32,
    ) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        let groups = WORK_ELEMENTS.div_ceil(INCREMENT_WORKGROUP_SIZE);
        let mut recorder = device.recorder()?;
        for _ in 0..passes {
            recorder.dispatch(
                kernel,
                Dispatch::linear(groups),
                &[BufferRef::entire(buffer)],
                &[],
            )?;
            recorder.barrier(Stage::Compute, Stage::Compute)?;
        }
        recorder.barrier(Stage::Compute, Stage::Transfer)?;
        Ok(recorder)
    }

    /// Submits `passes` passes and blocks until they complete, returning only the wall time spent
    /// *waiting* on the GPU (excluding host recording overhead so fast discrete GPUs do not
    /// overestimate per-pass device time under unoptimized debug builds).
    fn run_passes_wait(
        device: &dyn ComputeDevice,
        kernel: &dyn ComputeKernel,
        buffer: &dyn DeviceBuffer,
        passes: u32,
    ) -> Result<Duration, DeviceError> {
        let mut submission = record_passes(device, kernel, buffer, passes)?.submit()?;
        let wait_started = Instant::now();
        submission.wait()?;
        Ok(wait_started.elapsed())
    }

    /// Passes needed for the timed work to occupy [`TARGET_DEVICE_WORK`], given that
    /// `calibration_passes` passes waited `calibration_wait`.
    fn passes_for_target(
        calibration_passes: u32,
        calibration_wait: Duration,
    ) -> Result<u32, String> {
        let measured_nanos = calibration_wait.as_nanos().max(MIN_MEASURED_WAIT_NANOS);
        let passes = TARGET_DEVICE_WORK
            .as_nanos()
            .saturating_mul(u128::from(calibration_passes))
            .div_ceil(measured_nanos)
            .clamp(MIN_WORK_PASSES, MAX_WORK_PASSES);
        u32::try_from(passes).map_err(|err| format!("pass count overflow: {err}"))
    }

    #[test]
    fn vulkan_wait_read_parks_in_the_fence_behind_real_device_work() -> Result<(), Box<dyn Error>> {
        let context = match Context::new() {
            Ok(context) => context,
            Err(
                err @ (VulkanError::LoaderUnavailable(_)
                | VulkanError::NoDevice
                | VulkanError::Vulkan(_)),
            ) => {
                eprintln!("_environment_: no usable Vulkan ICD ({err}); skipping test");
                return Ok(());
            }
            Err(err) => return Err(err.into()),
        };
        let device: &dyn ComputeDevice = &context;

        let shader = test_shader::increment::Params::builder()
            .build()
            .expand()
            .map_err(|err| err.to_string())?;
        let kernel = device.compile(&KernelSpec::new(INCREMENT_KERNEL_ID, &shader))?;
        let element_bytes = u64::try_from(size_of::<u32>())?;
        let total_bytes = u64::from(WORK_ELEMENTS) * element_bytes;
        let zeros = vec![0_u8; usize::try_from(total_bytes)?];
        let buffer = device.alloc_init(&BufferDesc::storage(total_bytes), &zeros)?;

        // Warm up, then time only the GPU wait on a growing batch until the measurement is large
        // enough to exclude submit/wakeup jitter and reflect steady-state device speed.
        run_passes_wait(device, kernel.as_ref(), buffer.as_ref(), WARMUP_PASSES)?;
        let mut completed_passes = WARMUP_PASSES;
        let mut calibration_passes = CALIBRATION_PASSES;
        let mut calibration_wait =
            run_passes_wait(device, kernel.as_ref(), buffer.as_ref(), calibration_passes)?;
        completed_passes = completed_passes.saturating_add(calibration_passes);
        while calibration_wait < CALIBRATION_MIN_DURATION
            && calibration_passes < MAX_CALIBRATION_PASSES
        {
            calibration_passes = calibration_passes
                .saturating_mul(CALIBRATION_GROWTH_FACTOR)
                .min(MAX_CALIBRATION_PASSES);
            calibration_wait =
                run_passes_wait(device, kernel.as_ref(), buffer.as_ref(), calibration_passes)?;
            completed_passes = completed_passes.saturating_add(calibration_passes);
        }
        let passes = passes_for_target(calibration_passes, calibration_wait)?;
        println!(
            "{calibration_passes} increment passes over {WORK_ELEMENTS} elements waited {:.1} ms; \
             recording {passes} passes",
            calibration_wait.as_secs_f64() * MILLIS_PER_SEC
        );

        // Submit the work, queue the readback behind it, and only then wait.
        let work = record_passes(device, kernel.as_ref(), buffer.as_ref(), passes)?.submit()?;
        let readback_bytes = READBACK_ELEMENTS * size_of::<u32>();
        let ticket = device.enqueue_read(buffer.as_ref(), 0, readback_bytes)?;
        let (bytes, sample) = measure_wait(|| device.wait_read(ticket))?;
        println!("Vulkan wait_read behind {passes} passes: {sample}");

        assert!(
            work.is_complete()?,
            "the readback returned before the work it was queued behind completed"
        );
        let expected = [completed_passes.saturating_add(passes); READBACK_ELEMENTS];
        assert_eq!(
            bytes,
            bytemuck::cast_slice::<u32, u8>(&expected),
            "readback did not observe every increment pass"
        );
        sample.check_not_spinning()?;
        Ok(())
    }
}
