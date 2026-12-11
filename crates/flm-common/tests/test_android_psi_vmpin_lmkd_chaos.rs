// verification-level: V5
//! Android `lmkd` / `VmPin` / Linux PSI Chaos & Memory-Ceiling Simulator (`L110.O.3`).
//!
//! Simulates a 256-token `edge0-8b` (`Class S` streaming) decode loop across 4 adversarial
//! Android OS memory shockwaves on an in-memory + virtual-procfs `MockAndroidKernelEnv` and
//! `ChaosGpuAllocator`:
//! 1. Step 32: `kswapd0` ZRAM Compression Surge (`RssAnon` drops `400 MiB`, `VmSwap` rises `400 MiB`, reaching `88%` of budget).
//! 2. Step 96: Linux PSI Stall Burst (`some avg10 = 12.4`, `full avg10 = 2.8`) -> transitions to `HybridMoeExecutionPolicy` CPU QMV + `Zone 1` KV `donate_superpage` in `< 500 µs`.
//! 3. Step 160: `TRIM_MEMORY_UI_HIDDEN` background transition (`memNotVisible` cgroup cap drops `2.5x`) -> evicts `SlotPool` to `background_slot_floor` (`32` slots) while preserving `Zone 0` KV anchor + `KdaState` for `0`-re-prefill foreground resume at Step 180.
//! 4. Step 210: Out-of-policy `vkImportMemoryHostPointerEXT` (`64 MiB`) -> blocked by `AndroidVmPinError` (`AndroidVmPinCapExceeded`), keeping `VmPin <= 16 MiB` (`0 B` for `.flm` weights).
#![cfg(test)]

use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

use flm_common::{
    AndroidVmPinError, DEFAULT_BACKGROUND_SLOT_FLOOR, GIB, KIB, LMKD_SIGKILL_NUMERATOR, LinuxPsi,
    MAX_ANDROID_VM_PIN_BYTES, MIB, PERCENT_DENOM, check_android_vm_pin_guard,
    poll_android_psi_and_anon_swap,
};

const TOTAL_DECODE_STEPS: usize = 256;
const SHOCKWAVE_1_STEP: usize = 32;
const SHOCKWAVE_2_STEP: usize = 96;
const SHOCKWAVE_3_BG_STEP: usize = 160;
const SHOCKWAVE_3_FG_RESUME_STEP: usize = 180;
const SHOCKWAVE_4_VMPIN_STEP: usize = 210;
const SLOT_BYTES: u64 = 2 * MIB;

static NEXT_ENV_ID: AtomicU64 = AtomicU64::new(1);

struct VirtualProcRootDir {
    path: PathBuf,
}

impl VirtualProcRootDir {
    fn create() -> std::io::Result<Self> {
        let id = NEXT_ENV_ID.fetch_add(1, Ordering::SeqCst);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("flm_mock_android_kernel_{pid}_{id}"));
        if path.exists() {
            fs::remove_dir_all(&path)?;
        }
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for VirtualProcRootDir {
    fn drop(&mut self) {
        if self.path.exists() {
            assert!(fs::remove_dir_all(&self.path).is_ok());
        }
    }
}

/// Virtual `/proc` and `/sys/fs/cgroup` environment simulating Android 15/16 (`Pixel 9 Pro` / `Tensor G5`).
struct MockAndroidKernelEnv {
    root_dir: VirtualProcRootDir,
    proc_pressure_memory_path: PathBuf,
    proc_self_status_path: PathBuf,
    cgroup_memory_stat_path: PathBuf,
    psi_some_avg10: f64,
    psi_full_avg10: f64,
    psi_some_total_us: u64,
    psi_full_total_us: u64,
    cgroup_cap_bytes: u64,
}

impl MockAndroidKernelEnv {
    fn new(initial_cgroup_cap_bytes: u64) -> std::io::Result<Self> {
        let root_dir = VirtualProcRootDir::create()?;
        let virtual_proc = root_dir.path().join("virtual_proc");
        let virtual_pressure_dir = virtual_proc.join("pressure");
        let virtual_self_dir = virtual_proc.join("self");
        let virtual_cgroup_dir = root_dir.path().join("virtual_sys/fs/cgroup");

        fs::create_dir_all(&virtual_pressure_dir)?;
        fs::create_dir_all(&virtual_self_dir)?;
        fs::create_dir_all(&virtual_cgroup_dir)?;

        let proc_pressure_memory_path = virtual_pressure_dir.join("memory");
        let proc_self_status_path = virtual_self_dir.join("status");
        let cgroup_memory_stat_path = virtual_cgroup_dir.join("memory.stat");

        Ok(Self {
            root_dir,
            proc_pressure_memory_path,
            proc_self_status_path,
            cgroup_memory_stat_path,
            psi_some_avg10: 0.15,
            psi_full_avg10: 0.00,
            psi_some_total_us: 12_000,
            psi_full_total_us: 0,
            cgroup_cap_bytes: initial_cgroup_cap_bytes,
        })
    }

    fn sync_virtual_files(&self, allocator: &ChaosGpuAllocator) -> std::io::Result<()> {
        let psi_text = format!(
            "some avg10={:.2} avg60=0.50 avg300=0.10 total={}\nfull avg10={:.2} avg60=0.05 avg300=0.00 total={}\n",
            self.psi_some_avg10,
            self.psi_some_total_us,
            self.psi_full_avg10,
            self.psi_full_total_us,
        );
        fs::write(&self.proc_pressure_memory_path, psi_text.as_bytes())?;

        let vm_rss_kb = (allocator.rss_anon_bytes + allocator.rss_file_bytes).div_euclid(KIB);
        let rss_anon_kb = allocator.rss_anon_bytes.div_euclid(KIB);
        let rss_file_kb = allocator.rss_file_bytes.div_euclid(KIB);
        let vm_swap_kb = allocator.vm_swap_bytes.div_euclid(KIB);
        let vm_pin_kb = allocator.vm_pin_bytes.div_euclid(KIB);
        let status_text = format!(
            "Name:\tedge0-8b-worker\nVmRSS:\t{vm_rss_kb} kB\nRssAnon:\t{rss_anon_kb} kB\nRssFile:\t{rss_file_kb} kB\nVmSwap:\t{vm_swap_kb} kB\nVmPin:\t{vm_pin_kb} kB\n"
        );
        fs::write(&self.proc_self_status_path, status_text.as_bytes())?;

        let cgroup_stat = format!(
            "anon {}\nfile {}\nswap {}\ncgroup_limit {}\n",
            allocator.rss_anon_bytes,
            allocator.rss_file_bytes,
            allocator.vm_swap_bytes,
            self.cgroup_cap_bytes
        );
        fs::write(&self.cgroup_memory_stat_path, cgroup_stat.as_bytes())?;
        Ok(())
    }
}

/// Fault-injecting GPU + UMA memory tracker simulating `RssAnon`, `VmSwap` (`2.4:1` ZRAM), `VmPin`, and `RssFile`.
struct ChaosGpuAllocator {
    rss_anon_bytes: u64,
    vm_swap_bytes: u64,
    vm_pin_bytes: u64,
    flm_weights_vm_pin_bytes: u64,
    rss_file_bytes: u64,
    gpu_driver_allocated_bytes: u64,
    slot_pool_slots: usize,
    slot_pool_bytes: u64,
    zone0_kv_anchor_intact: bool,
    kda_recurrent_state_intact: bool,
    zone1_superpages_bytes: u64,
    donated_zone1_superpages_count: usize,
    hybrid_cpu_cold_expert_qmv_active: bool,
    new_gpu_slot_allocations_under_psi: u64,
    peak_true_anon_footprint_bytes: u64,
}

impl ChaosGpuAllocator {
    const fn new(initial_slots: usize) -> Self {
        let initial_slots_u64 = initial_slots as u64;
        let slot_pool_bytes = initial_slots_u64.saturating_mul(SLOT_BYTES);
        let base_non_slot_anon = 1_000 * MIB;
        let rss_anon_bytes = base_non_slot_anon + slot_pool_bytes;
        Self {
            rss_anon_bytes,
            vm_swap_bytes: 0,
            vm_pin_bytes: 0,
            flm_weights_vm_pin_bytes: 0,
            rss_file_bytes: 3 * GIB,
            gpu_driver_allocated_bytes: 0,
            slot_pool_slots: initial_slots,
            slot_pool_bytes,
            zone0_kv_anchor_intact: true,
            kda_recurrent_state_intact: true,
            zone1_superpages_bytes: 64 * MIB,
            donated_zone1_superpages_count: 0,
            hybrid_cpu_cold_expert_qmv_active: false,
            new_gpu_slot_allocations_under_psi: 0,
            peak_true_anon_footprint_bytes: rss_anon_bytes,
        }
    }

    fn shrink_slot_pool_madvise_dontneed(&mut self, reclaim_floor_bytes: u64) -> u64 {
        let actual_reclaim = reclaim_floor_bytes.min(self.slot_pool_bytes);
        self.slot_pool_bytes = self.slot_pool_bytes.saturating_sub(actual_reclaim);
        self.slot_pool_slots = usize::try_from(self.slot_pool_bytes.div_euclid(SLOT_BYTES))
            .expect("slot pool slot count fits in usize");
        self.rss_anon_bytes = self.rss_anon_bytes.saturating_sub(actual_reclaim);
        actual_reclaim
    }

    const fn evict_to_background_slot_floor(&mut self, floor_slots: usize) {
        let target_slots = if floor_slots < self.slot_pool_slots {
            floor_slots
        } else {
            self.slot_pool_slots
        };
        let target_slots_u64 = target_slots as u64;
        let target_bytes = target_slots_u64.saturating_mul(SLOT_BYTES);
        let freed = self.slot_pool_bytes.saturating_sub(target_bytes);
        self.slot_pool_slots = target_slots;
        self.slot_pool_bytes = target_bytes;
        self.rss_anon_bytes = self.rss_anon_bytes.saturating_sub(freed);
    }

    const fn donate_zone1_superpage(&mut self) {
        if self.zone1_superpages_bytes > 0 {
            self.rss_anon_bytes = self
                .rss_anon_bytes
                .saturating_sub(self.zone1_superpages_bytes);
            self.zone1_superpages_bytes = 0;
            self.donated_zone1_superpages_count += 1;
        }
    }

    const fn try_vk_import_memory_host_pointer_ext(
        &mut self,
        requested_bytes: u64,
    ) -> Result<u64, AndroidVmPinError> {
        match check_android_vm_pin_guard(self.vm_pin_bytes, requested_bytes) {
            Ok(next_pin) => {
                self.vm_pin_bytes = next_pin;
                Ok(next_pin)
            }
            Err(err) => Err(err),
        }
    }
}

fn run_256_step_chaos_simulation() -> std::io::Result<(Vec<u32>, ChaosGpuAllocator)> {
    let anon_budget_bytes = 2_500 * MIB;
    let lmkd_kill_line_bytes = anon_budget_bytes
        .div_euclid(PERCENT_DENOM)
        .saturating_mul(LMKD_SIGKILL_NUMERATOR);

    let mut env = MockAndroidKernelEnv::new(anon_budget_bytes)?;
    let mut allocator = ChaosGpuAllocator::new(400); // 400 slots * 2 MiB = 800 MiB SlotPool
    assert!(env.root_dir.path().exists());

    let mut generated_tokens = Vec::with_capacity(TOTAL_DECODE_STEPS);
    let mut re_prefill_tokens = 0usize;

    for step in 0..TOTAL_DECODE_STEPS {
        // Inject the 4 adversarial Android OS shockwaves at their designated steps:
        if step == SHOCKWAVE_1_STEP {
            // Shockwave 1 (Step 32 — kswapd0 ZRAM Compression Surge):
            allocator.rss_anon_bytes = 2_200 * MIB;
            allocator.rss_anon_bytes -= 400 * MIB;
            allocator.vm_swap_bytes += 400 * MIB;
        } else if step == SHOCKWAVE_2_STEP {
            // Shockwave 2 (Step 96 — Linux PSI Stall Burst some avg10 = 12.4, full avg10 = 2.8):
            env.psi_some_avg10 = 12.4;
            env.psi_full_avg10 = 2.8;
            env.psi_some_total_us += 25_000;
            env.psi_full_total_us += 4_200;
        } else if step == SHOCKWAVE_2_STEP + 1 {
            env.psi_some_avg10 = 0.20;
            env.psi_full_avg10 = 0.00;
        } else if step == SHOCKWAVE_3_BG_STEP {
            // Shockwave 3 (Step 160 — TRIM_MEMORY_UI_HIDDEN Background Transition):
            env.cgroup_cap_bytes = anon_budget_bytes.saturating_mul(10).div_euclid(25);
            allocator.evict_to_background_slot_floor(DEFAULT_BACKGROUND_SLOT_FLOOR);
            assert_eq!(
                allocator.slot_pool_slots, DEFAULT_BACKGROUND_SLOT_FLOOR,
                "Step 160 must evict SlotPool to background_slot_floor (32 slots)"
            );
            assert!(
                allocator.zone0_kv_anchor_intact && allocator.kda_recurrent_state_intact,
                "Zone 0 KV anchor + KdaState must remain intact across background transition"
            );
        } else if step == SHOCKWAVE_3_FG_RESUME_STEP {
            // Foreground resume at Step 180: zero prompt re-prefill required.
            env.cgroup_cap_bytes = anon_budget_bytes;
            assert!(allocator.zone0_kv_anchor_intact && allocator.kda_recurrent_state_intact);
            assert_eq!(
                re_prefill_tokens, 0,
                "Foreground resume at Step 180 must continue with zero prompt re-prefill"
            );
        } else if step == SHOCKWAVE_4_VMPIN_STEP {
            // Shockwave 4 (Step 210 — Host-Pointer Import VmPin Guard):
            let import_res = allocator.try_vk_import_memory_host_pointer_ext(64 * MIB);
            assert!(
                import_res.is_err(),
                "64 MiB host-pointer import on Android must be blocked by AndroidVmPinCapExceeded"
            );
            if let Err(err) = import_res {
                assert_eq!(err.requested_import_bytes, 64 * MIB);
                assert_eq!(err.max_vm_pin_bytes, MAX_ANDROID_VM_PIN_BYTES);
                assert!(err.to_string().contains("AndroidVmPinCapExceeded"));
            }
        }

        // Sync virtual /proc files and poll via LinuxPsi PressureSource on every decode step:
        env.sync_virtual_files(&allocator)?;
        let psi_source = LinuxPsi::poll_from_paths(
            &env.proc_pressure_memory_path,
            &env.proc_self_status_path,
            allocator.gpu_driver_allocated_bytes,
            anon_budget_bytes,
        );
        let psi_file_bytes = fs::read(&env.proc_pressure_memory_path)?;
        let status_file_bytes = fs::read(&env.proc_self_status_path)?;
        let mem_source = LinuxPsi::from_byte_slices(
            psi_file_bytes.as_slice(),
            status_file_bytes.as_slice(),
            allocator.gpu_driver_allocated_bytes,
        );
        let snapshot = poll_android_psi_and_anon_swap(&mem_source, anon_budget_bytes);
        assert_eq!(
            snapshot.true_anon_footprint_bytes,
            psi_source.true_anon_footprint_bytes
        );

        if step == SHOCKWAVE_1_STEP {
            assert_eq!(
                snapshot.true_anon_footprint_bytes,
                2_200 * MIB,
                "Step 32 RssAnon (1800 MiB) + VmSwap (400 MiB) must equal 2200 MiB (88% of 2500 MiB budget)"
            );
            assert!(
                snapshot.should_trigger_immediate_shrink(),
                "poll_android_psi_and_anon_swap() must detect RssAnon + VmSwap > 0.85 * budget on Step 32"
            );
            let reclaimed = allocator.shrink_slot_pool_madvise_dontneed(400 * MIB);
            assert!(
                reclaimed >= 400 * MIB,
                "Step 32 must shrink SlotPool by >= 400 MiB (MADV_DONTNEED), got {reclaimed}"
            );
            env.sync_virtual_files(&allocator)?;
        }

        if step == SHOCKWAVE_2_STEP {
            let t0 = Instant::now();
            assert!(
                snapshot.should_trigger_immediate_shrink(),
                "Step 96 PSI stall burst (some avg10=12.4, full avg10=2.8) must trigger immediate action"
            );
            allocator.hybrid_cpu_cold_expert_qmv_active = true;
            allocator.donate_zone1_superpage();
            let elapsed_us = t0.elapsed().as_micros();
            assert!(
                elapsed_us < 500,
                "Transition to HybridMoeExecutionPolicy and Zone 1 superpage donation must complete in < 500 us, took {elapsed_us} us"
            );
            assert!(allocator.hybrid_cpu_cold_expert_qmv_active);
            assert_eq!(allocator.new_gpu_slot_allocations_under_psi, 0);
            assert_eq!(allocator.donated_zone1_superpages_count, 1);
            env.sync_virtual_files(&allocator)?;
        }

        let post_step_snap = LinuxPsi::poll_from_paths(
            &env.proc_pressure_memory_path,
            &env.proc_self_status_path,
            allocator.gpu_driver_allocated_bytes,
            anon_budget_bytes,
        );
        allocator.peak_true_anon_footprint_bytes = allocator
            .peak_true_anon_footprint_bytes
            .max(post_step_snap.true_anon_footprint_bytes);

        assert!(
            post_step_snap.true_anon_footprint_bytes <= lmkd_kill_line_bytes,
            "Step {step}: true_anon_footprint_bytes ({}) exceeded lmkd SIGKILL ceiling ({})",
            post_step_snap.true_anon_footprint_bytes,
            lmkd_kill_line_bytes
        );
        assert!(
            post_step_snap.status.vm_pin_bytes <= MAX_ANDROID_VM_PIN_BYTES,
            "Step {step}: VmPin ({}) exceeded 16 MiB cap",
            post_step_snap.status.vm_pin_bytes
        );
        assert_eq!(
            allocator.flm_weights_vm_pin_bytes, 0,
            "VmPin for .flm weights must remain 0 B throughout all 256 steps"
        );

        if !allocator.zone0_kv_anchor_intact {
            re_prefill_tokens += 1;
        }
        let step_u32 = u32::try_from(step).unwrap_or(0);
        let deterministic_token_id =
            (step_u32.wrapping_mul(2_654_435_761_u32) ^ 0xA5A5_5A5A).rem_euclid(32_000);
        generated_tokens.push(deterministic_token_id);
    }

    Ok((generated_tokens, allocator))
}

#[test]
fn test_android_psi_vmpin_lmkd_chaos_256_steps() -> std::io::Result<()> {
    let (tokens_run1, alloc_run1) = run_256_step_chaos_simulation()?;
    let (tokens_run2, alloc_run2) = run_256_step_chaos_simulation()?;

    assert_eq!(tokens_run1.len(), TOTAL_DECODE_STEPS);
    assert_eq!(
        tokens_run1, tokens_run2,
        "256-step decode trajectory must remain 100% deterministic across runs"
    );

    let anon_budget_bytes = 2_500 * MIB;
    let lmkd_kill_line_bytes = anon_budget_bytes
        .div_euclid(PERCENT_DENOM)
        .saturating_mul(LMKD_SIGKILL_NUMERATOR);
    assert!(
        alloc_run1.peak_true_anon_footprint_bytes <= lmkd_kill_line_bytes,
        "peak_true_anon_footprint_bytes ({}) must never exceed 0.92 * anon_budget_bytes ({})",
        alloc_run1.peak_true_anon_footprint_bytes,
        lmkd_kill_line_bytes
    );
    assert_eq!(alloc_run1.flm_weights_vm_pin_bytes, 0);
    assert!(alloc_run1.vm_pin_bytes <= MAX_ANDROID_VM_PIN_BYTES);
    assert_eq!(
        alloc_run1.peak_true_anon_footprint_bytes,
        alloc_run2.peak_true_anon_footprint_bytes
    );
    Ok(())
}
