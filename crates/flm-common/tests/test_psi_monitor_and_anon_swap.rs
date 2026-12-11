// verification-level: V5
//! Integration and zero-allocation verification tests for `L110.H.1`:
//! - `test_psi_and_proc_status_zero_alloc_parser`
//! - `test_monotonic_binary_search_slot_pool_probe_steps_down_on_psi_delta`
#![cfg(test)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::atomic::{AtomicUsize, Ordering},
};

use flm_common::{
    BrowserNone, DarwinMemoryPressure, DecodeLoopSlotShrinker, KIB, LinuxPsi, MIB, PressureSource,
    ProbeAllocError, SlotPoolProbeAllocator, WindowsResourceNotification,
    poll_and_shrink_slot_pool_on_decode_step, poll_android_psi_and_anon_swap,
    probe_fit_slot_pool_capacity,
};

struct CountingAllocator;

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}
static ALLOCATION_COUNT: AtomicUsize = AtomicUsize::new(0);
static TEST_SERIAL_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

// SAFETY: Delegates directly to `std::alloc::System` while incrementing an atomic counter when enabled on this thread.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let is_tracked = TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false);
        if is_tracked {
            ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwards the caller-validated `layout` invariant directly to `std::alloc::System::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwards the caller-validated `(ptr, layout)` pair directly to `std::alloc::System::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

struct MockDecodeSlotPool {
    slot_pool_bytes: u64,
    shrink_calls: usize,
    madvise_dontneed_calls: usize,
}

impl DecodeLoopSlotShrinker for MockDecodeSlotPool {
    fn current_slot_pool_bytes(&self) -> u64 {
        self.slot_pool_bytes
    }

    fn shrink_to_bytes_and_madvise_dontneed(&mut self, target_bytes: u64) -> u64 {
        self.shrink_calls += 1;
        self.madvise_dontneed_calls += 1;
        self.slot_pool_bytes = target_bytes.min(self.slot_pool_bytes);
        self.slot_pool_bytes
    }
}

#[test]
fn test_psi_and_proc_status_zero_alloc_parser() {
    let _test_guard = TEST_SERIAL_LOCK.lock().expect("serial lock acquired");
    let synthetic_psi = b"some avg10=6.25 avg60=1.10 avg300=0.15 total=482910\nfull avg10=1.35 avg60=0.20 avg300=0.00 total=91024\n";
    let synthetic_status = b"Name:\tflm-worker\nVmRSS:\t 4988928 kB\nRssAnon:\t 1843200 kB\nRssFile:\t 3145728 kB\nVmSwap:\t  524288 kB\nVmPin:\t       0 kB\n";

    let linux_psi = LinuxPsi::from_byte_slices(synthetic_psi, synthetic_status, 0);
    let anon_budget_bytes = 2_600 * MIB;
    let mut mock_pool = MockDecodeSlotPool {
        slot_pool_bytes: 800 * MIB,
        shrink_calls: 0,
        madvise_dontneed_calls: 0,
    };

    ALLOCATION_COUNT.store(0, Ordering::SeqCst);
    TRACK_THIS_THREAD.with(|cell| cell.set(true));
    let (snapshot, shrunk_to) =
        poll_and_shrink_slot_pool_on_decode_step(&linux_psi, anon_budget_bytes, &mut mock_pool);
    TRACK_THIS_THREAD.with(|cell| cell.set(false));
    let allocations_during_poll = ALLOCATION_COUNT.load(Ordering::SeqCst);

    assert_eq!(
        allocations_during_poll, 0,
        "PSI and /proc/self/status fast-path parser must perform 0 heap allocations per poll"
    );

    assert!((snapshot.psi.some_avg10 - 6.25).abs() < 1e-6);
    assert!((snapshot.psi.some_avg60 - 1.10).abs() < 1e-6);
    assert!((snapshot.psi.some_avg300 - 0.15).abs() < 1e-6);
    assert_eq!(snapshot.psi.some_total_us, 482_910);
    assert!((snapshot.psi.full_avg10 - 1.35).abs() < 1e-6);
    assert!((snapshot.psi.full_avg60 - 0.20).abs() < 1e-6);
    assert!((snapshot.psi.full_avg300 - 0.00).abs() < 1e-6);
    assert_eq!(snapshot.psi.full_total_us, 91_024);

    let expected_rss_anon = 1_843_200 * KIB;
    let expected_vm_swap = 524_288 * KIB;
    let expected_rss_file = 3_145_728 * KIB;
    assert_eq!(snapshot.status.rss_anon_bytes, expected_rss_anon);
    assert_eq!(snapshot.status.vm_swap_bytes, expected_vm_swap);
    assert_eq!(snapshot.status.rss_file_bytes, expected_rss_file);
    assert_eq!(snapshot.status.vm_pin_bytes, 0);

    // RssFile (3 GiB clean .flm mmap) MUST be excluded while VmSwap (512 MiB ZRAM swap) MUST be included.
    assert_eq!(
        snapshot.true_anon_footprint_bytes,
        expected_rss_anon + expected_vm_swap,
        "true_anon_footprint_bytes must include RssAnon + VmSwap and exclude RssFile"
    );
    assert!(
        shrunk_to.is_some(),
        "psi_some_avg10 == 6.25 and RssAnon+VmSwap must trigger immediate synchronous SlotPool::shrink_to"
    );
    assert_eq!(mock_pool.shrink_calls, 1);
    assert_eq!(mock_pool.madvise_dontneed_calls, 1);

    // Gate R verification: when PSI is 0.0 but kswapd0 compresses 512 MiB into VmSwap (RssAnon = 1800 MiB < 85% of 2600 MiB = 2210 MiB,
    // while RssAnon + VmSwap = 2312 MiB > 2210 MiB), poll_and_shrink_slot_pool_on_decode_step MUST still trigger immediate shrink!
    let zero_psi =
        b"some avg10=0.00 avg60=0.00 avg300=0.00 total=100\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n";
    let zram_swap_source = LinuxPsi::from_byte_slices(zero_psi, synthetic_status, 0);
    let zram_snap = poll_android_psi_and_anon_swap(&zram_swap_source, anon_budget_bytes);
    assert!(
        zram_snap.should_trigger_immediate_shrink(),
        "kswapd0 pushing 512 MiB into VmSwap must breach 85% anon watermark even when RssAnon alone is below 85%"
    );

    // Also exercise Darwin, Windows, and Browser PressureSource implementations.
    let darwin = DarwinMemoryPressure {
        metal_current_allocated_bytes: 2_300 * MIB,
        metal_recommended_max_bytes: 2_600 * MIB,
        os_proc_available_bytes: 400 * MIB,
        vm_pressure_level: 2,
    };
    assert!(
        darwin
            .poll_pressure(anon_budget_bytes)
            .should_trigger_immediate_shrink()
    );

    let windows = WindowsResourceNotification {
        dxgi_current_usage_bytes: 2_000 * MIB,
        dxgi_budget_bytes: 2_600 * MIB,
        low_memory_signaled: true,
    };
    assert!(
        windows
            .poll_pressure(anon_budget_bytes)
            .should_trigger_immediate_shrink()
    );

    let browser = BrowserNone {
        worker_allocated_bytes: 1_000 * MIB,
        webgpu_oom_signaled: false,
    };
    assert!(
        !browser
            .poll_pressure(anon_budget_bytes)
            .should_trigger_immediate_shrink()
    );
}

struct MockGpuProbeAllocator {
    slot_bytes: u64,
    max_allocatable_slots: usize,
    psi_spike_threshold_slots: usize,
    psi_some_total_us: u64,
    allocated_probe_bytes: u64,
}

impl SlotPoolProbeAllocator for MockGpuProbeAllocator {
    fn slot_bytes(&self) -> u64 {
        self.slot_bytes
    }

    fn current_psi_some_total_us(&self) -> u64 {
        self.psi_some_total_us
    }

    fn try_allocate_probe_slots(&mut self, slot_count: usize) -> Result<u64, ProbeAllocError> {
        if slot_count > self.max_allocatable_slots {
            return Err(ProbeAllocError);
        }
        let slot_count_u64 = u64::try_from(slot_count).map_err(|_err| ProbeAllocError)?;
        let bytes = slot_count_u64.saturating_mul(self.slot_bytes);
        self.allocated_probe_bytes = self.allocated_probe_bytes.saturating_add(bytes);
        if slot_count > self.psi_spike_threshold_slots {
            // Emit +12,000 us PSI some total stall spike when allocation exceeds 220 slots.
            self.psi_some_total_us = self.psi_some_total_us.saturating_add(12_000);
        }
        Ok(bytes)
    }

    fn free_probe_allocation(&mut self, allocated_bytes: u64) {
        self.allocated_probe_bytes = self.allocated_probe_bytes.saturating_sub(allocated_bytes);
    }

    fn allocated_probe_bytes_remaining(&self) -> u64 {
        self.allocated_probe_bytes
    }
}

#[test]
fn test_monotonic_binary_search_slot_pool_probe_steps_down_on_psi_delta() {
    let _test_guard = TEST_SERIAL_LOCK.lock().expect("serial lock acquired");
    // 280 slots = ~371 MiB (1_389_363 B per slot).
    let mut mock_gpu = MockGpuProbeAllocator {
        slot_bytes: 1_389_363,
        max_allocatable_slots: 280,
        psi_spike_threshold_slots: 220,
        psi_some_total_us: 50_000,
        allocated_probe_bytes: 0,
    };

    let report = probe_fit_slot_pool_capacity(128..512, &mut mock_gpu);
    assert_eq!(
        report.safe_slot_count, 220,
        "probe_fit_slot_pool_capacity(128..512) must converge deterministically to 220 slots"
    );
    assert!(
        report.iterations <= 9,
        "binary search on 128..512 must converge in <= 9 iterations, got {}",
        report.iterations
    );
    assert_eq!(
        report.allocated_probe_bytes_remaining, 0,
        "all temporary probe buffers must be released"
    );
    assert_eq!(mock_gpu.allocated_probe_bytes_remaining(), 0);
}
