// verification-level: V5
//! Integration tests for L106.F.1: Zero-Subprocess OS/Metal Memory Probing,
//! Apple Silicon `recommendedMaxWorkingSetSize` & Wired Residency Limit,
//! Linux `cgroup v2` Ceiling Clamping, and AMD APU `GTT` Unified Promotion.
#![cfg(test)]

use std::path::Path;

use flm_common::{
    DarwinHostVmPageCounts, compute_darwin_host_vm_meminfo,
    constants::GIB,
    memory_budget::{
        apply_amd_apu_gtt_fixture, cap_apple_silicon_device_local_budget,
        compute_metal_wired_residency_limit, derive_default_memory_budget,
        promote_amd_apu_gtt_profile, promote_amd_apu_gtt_profile_for_device,
    },
    policy::{DeviceProfile, MemoryArchitecture},
    spec::{ArchId, ModelSpec},
    sys_mem::{
        SysMemInfo, apply_cgroup_v2_ceiling, parse_proc_meminfo_with_cgroup_texts,
        probe_host_memory_from_paths,
    },
    telemetry::{HostSystemTelemetry, probe_os_disk_space_bytes, probe_os_meminfo_bytes},
};
use gpu_compute::metal::{
    MetalObjectsExport, cap_device_local_budget_with_working_set,
    last_configured_metal_wired_limit_bytes, set_simulated_metal_recommended_max_working_set_size,
};

const HOST_64_GIB: u64 = 64 * GIB;
const HOST_48_GIB: u64 = 48 * GIB;
const CGROUP_MAX_4_GIB: u64 = 4 * GIB;
const CGROUP_CURRENT_1_GIB: u64 = GIB;
const EXPECTED_AVAIL_3_GIB: u64 = 3 * GIB;
const STRIX_HALO_VRAM_2_GIB: u64 = 2 * GIB;
const STRIX_HALO_GTT_64_GIB: u64 = 64 * GIB;
const IPHONE_JETSAM_CEILING_BYTES: u64 = 2 * GIB;
const APPLE_WORKING_SET_12_GIB: u64 = 12 * GIB;
const TRUNK_WEIGHTS_1_5_GIB: u64 = 1_536 * 1024 * 1024;
const SLOT_POOL_2_GIB: u64 = 2 * GIB;

const SAMPLE_64GIB_PROC_MEMINFO: &str = "\
MemTotal:       67108864 kB
MemFree:        33554432 kB
MemAvailable:   50331648 kB
Buffers:          524288 kB
Cached:         16777216 kB
";

fn scan_dir_for_forbidden_subprocesses(dir: &Path, violations: &mut Vec<String>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::debug!(path = %dir.display(), error = %err, "skipping unreadable dir");
            return;
        }
    };
    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::debug!(error = %err, "skipping unreadable dir entry");
                continue;
            }
        };
        let path = entry.path();
        if path.is_dir() {
            if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n == "target" || n == "tests")
            {
                continue;
            }
            scan_dir_for_forbidden_subprocesses(&path, violations);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            let content = match std::fs::read_to_string(&path) {
                Ok(c) => c,
                Err(err) => {
                    tracing::debug!(path = %path.display(), error = %err, "failed to read source file");
                    continue;
                }
            };
            for (line_idx, line) in content.lines().enumerate() {
                let has_cmd = line.contains("Command::new(");
                let has_forbidden = line.contains("sysctl")
                    || line.contains("vm_stat")
                    || line.contains("wmic")
                    || line.contains("systeminfo");
                if has_cmd && has_forbidden {
                    violations.push(format!("{}:{}: {}", path.display(), line_idx + 1, line));
                }
            }
        }
    }
}

#[test]
fn test_zero_subprocess_spawns_and_in_process_darwin_metal_probes() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let crates_dir = manifest_dir
        .parent()
        .expect("crates directory must be parent of flm-common");
    let mut violations = Vec::new();
    scan_dir_for_forbidden_subprocesses(crates_dir, &mut violations);
    assert!(
        violations.is_empty(),
        "Found forbidden subprocess spawns (sysctl/vm_stat/wmic/systeminfo) in crates/: {violations:#?}"
    );

    // Also verify telemetry.rs has zero Command::new calls of any kind.
    let telemetry_rs = std::fs::read_to_string(manifest_dir.join("src/telemetry.rs"))
        .expect("read crates/flm-common/src/telemetry.rs");
    assert!(
        !telemetry_rs.contains("Command::new"),
        "telemetry.rs must not contain any std::process::Command::new calls"
    );

    // Verify live in-process host probes succeed without spawning subprocesses.
    let mem = probe_os_meminfo_bytes().expect("in-process OS meminfo probe must succeed");
    assert!(mem.total_bytes > 0);
    assert!(mem.available_bytes > 0 && mem.available_bytes <= mem.total_bytes);
    let disk = probe_os_disk_space_bytes().expect("in-process OS disk probe must succeed");
    assert!(disk.total_bytes > 0 && disk.free_bytes <= disk.total_bytes);
    let telemetry = HostSystemTelemetry::probe_host_system(1024, 32_768, 512 * 1024 * 1024);
    assert!(telemetry.total_ram_bytes > 0);
    assert!(telemetry.peak_rss_bytes > 0);

    // Verify Darwin host_statistics64 + iPhone os_proc_available_memory() Jetsam ceiling (1.0–2.5 GB).
    let counts = DarwinHostVmPageCounts {
        free_count: 131_072,
        speculative_count: 16_384,
        inactive_count: 131_072,
        purgeable_count: 4_096,
        external_page_count: 65_536,
    };
    let darwin_mem =
        compute_darwin_host_vm_meminfo(8 * GIB, 16_384, counts, Some(IPHONE_JETSAM_CEILING_BYTES));
    assert_eq!(darwin_mem.total_bytes, 8 * GIB);
    assert_eq!(
        darwin_mem.available_bytes, IPHONE_JETSAM_CEILING_BYTES,
        "iOS os_proc_available_memory() Jetsam ceiling must cap available_bytes to 2 GiB"
    );

    // Verify Apple Silicon MTLDevice.recommendedMaxWorkingSetSize caps device_local_budget_bytes
    // and configures the wired residency limit after weight load.
    set_simulated_metal_recommended_max_working_set_size(Some(APPLE_WORKING_SET_12_GIB));
    let metal_export = MetalObjectsExport::new(
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    );
    assert_eq!(
        metal_export.query_recommended_max_working_set_size(),
        Some(APPLE_WORKING_SET_12_GIB)
    );
    let mut apple_profile = DeviceProfile::default();
    apple_profile.memory.architecture = MemoryArchitecture::Unified;
    apple_profile.memory.total_ram_bytes = 24 * GIB;
    apple_profile.memory.available_budget_bytes = 20 * GIB;
    apple_profile.memory.device_local_budget_bytes = 18 * GIB;
    let capped_budget =
        cap_apple_silicon_device_local_budget(&mut apple_profile, APPLE_WORKING_SET_12_GIB);
    assert_eq!(capped_budget, APPLE_WORKING_SET_12_GIB);
    assert_eq!(
        apple_profile.memory.device_local_budget_bytes,
        APPLE_WORKING_SET_12_GIB
    );
    assert_eq!(
        cap_device_local_budget_with_working_set(18 * GIB, APPLE_WORKING_SET_12_GIB),
        APPLE_WORKING_SET_12_GIB
    );

    let requested_wired = compute_metal_wired_residency_limit(
        TRUNK_WEIGHTS_1_5_GIB,
        SLOT_POOL_2_GIB,
        APPLE_WORKING_SET_12_GIB,
    );
    let wired_limit =
        metal_export.configure_wired_residency_limit(requested_wired, APPLE_WORKING_SET_12_GIB);
    assert_eq!(wired_limit, TRUNK_WEIGHTS_1_5_GIB + SLOT_POOL_2_GIB);
    assert_eq!(last_configured_metal_wired_limit_bytes(), wired_limit);
    assert_eq!(
        compute_metal_wired_residency_limit(10 * GIB, 6 * GIB, APPLE_WORKING_SET_12_GIB),
        APPLE_WORKING_SET_12_GIB,
        "Wired residency limit must be clamped to recommendedMaxWorkingSetSize when trunk + slots exceed it"
    );
    set_simulated_metal_recommended_max_working_set_size(None);
}

#[test]
fn test_simulated_cgroup_v2_fixtures_clamp_total_and_available_bytes() {
    // Requirement 2: simulated cgroup v2 fixtures (memory.max = 4 GiB, memory.current = 1 GiB
    // on a 64 GiB host) clamp total_bytes == 4 GiB and available_bytes == 3 GiB.
    let cgroup_max_str = format!("{CGROUP_MAX_4_GIB}\n");
    let cgroup_current_str = format!("{CGROUP_CURRENT_1_GIB}\n");

    let parsed = parse_proc_meminfo_with_cgroup_texts(
        SAMPLE_64GIB_PROC_MEMINFO,
        Some(&cgroup_max_str),
        Some(&cgroup_current_str),
    )
    .expect("parse_proc_meminfo_with_cgroup_texts must succeed");
    assert_eq!(parsed.total_bytes, CGROUP_MAX_4_GIB);
    assert_eq!(parsed.available_bytes, EXPECTED_AVAIL_3_GIB);
    assert!(parsed.free_bytes <= parsed.available_bytes);

    // Also verify struct-level apply_cgroup_v2_ceiling and filesystem path fixture probing.
    let host_64 = SysMemInfo::new(HOST_64_GIB, HOST_48_GIB, 32 * GIB);
    let clamped =
        apply_cgroup_v2_ceiling(host_64, Some(CGROUP_MAX_4_GIB), Some(CGROUP_CURRENT_1_GIB));
    assert_eq!(clamped.total_bytes, CGROUP_MAX_4_GIB);
    assert_eq!(clamped.available_bytes, EXPECTED_AVAIL_3_GIB);

    let tmp_dir = std::env::temp_dir().join(format!("flm_cgroup_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("create temp dir for cgroup fixture");
    let meminfo_path = tmp_dir.join("meminfo");
    let max_path = tmp_dir.join("memory.max");
    let cur_path = tmp_dir.join("memory.current");
    std::fs::write(&meminfo_path, SAMPLE_64GIB_PROC_MEMINFO).expect("write meminfo");
    std::fs::write(&max_path, &cgroup_max_str).expect("write memory.max");
    std::fs::write(&cur_path, &cgroup_current_str).expect("write memory.current");

    let from_files = probe_host_memory_from_paths(&meminfo_path, &max_path, &cur_path)
        .expect("probe_host_memory_from_paths must succeed");
    assert_eq!(from_files.total_bytes, CGROUP_MAX_4_GIB);
    assert_eq!(from_files.available_bytes, EXPECTED_AVAIL_3_GIB);

    if let Err(err) = std::fs::remove_dir_all(&tmp_dir) {
        tracing::debug!(error = %err, "failed to clean up cgroup test temp dir");
    }
}

#[test]
fn test_amd_strix_halo_apu_gtt_promotion_to_unified_64_gib() {
    // Requirement 3: an AMD Strix Halo APU fixture (vram = 2 GiB, gtt = 64 GiB) promotes to
    // MemoryArchitecture::Unified with 64 GiB budget.
    let strix_profile = apply_amd_apu_gtt_fixture(STRIX_HALO_VRAM_2_GIB, STRIX_HALO_GTT_64_GIB, 0);
    assert_eq!(
        strix_profile.memory.architecture,
        MemoryArchitecture::Unified
    );
    assert_eq!(
        strix_profile.memory.device_local_budget_bytes,
        STRIX_HALO_GTT_64_GIB
    );

    let spec = ModelSpec {
        arch: ArchId::BAILING,
        dims: flm_common::Dims {
            hidden_size: 2048,
            vocab_size: 32_000,
            num_hidden_layers: 16,
            max_position_embeddings: 32_768,
            tie_word_embeddings: false,
        },
        layers: Vec::new(),
        attn_cfgs: Vec::new(),
        mlp_cfgs: Vec::new(),
        rope: flm_common::RopeSpec {
            theta: 10_000.0,
            style: flm_common::RopeStyle::Interleaved,
            partial_rotary_factor: 1.0,
            scaling: flm_common::RopeScaling::None,
        },
        norm: flm_common::NormSpec {
            eps: 1e-6,
            kind: flm_common::NormKind::RmsNorm,
        },
        quant: flm_common::QuantScheme::Affine4Bit { group_size: 64 },
        residency: flm_common::ResidencyPolicy::Resident,
        quirks: flm_common::ArchQuirks::for_arch(ArchId::BAILING),
    };
    let derived_budget = derive_default_memory_budget(&strix_profile, &spec);
    assert_eq!(derived_budget.usable_pool_bytes, STRIX_HALO_GTT_64_GIB);

    // Verify discrete GPU (e.g. 16 GiB VRAM, 32 GiB GTT) is NOT promoted to Unified.
    let mut discrete_profile = DeviceProfile::default();
    discrete_profile.memory.architecture = MemoryArchitecture::Discrete;
    discrete_profile.memory.device_local_budget_bytes = 16 * GIB;
    let promoted = promote_amd_apu_gtt_profile(&mut discrete_profile, 16 * GIB, 32 * GIB, 0);
    assert!(!promoted);
    assert_eq!(
        discrete_profile.memory.architecture,
        MemoryArchitecture::Discrete
    );

    // Verify 4 GiB discrete PCIe card (e.g. Radeon PRO W6400: 3.98 GiB VRAM, 125 GiB GTT)
    // is NOT promoted when `is_integrated_gpu == false`.
    let mut w6400_profile = DeviceProfile::default();
    w6400_profile.memory.architecture = MemoryArchitecture::Discrete;
    w6400_profile.memory.device_local_budget_bytes = 4_278_190_080;
    let promoted_w6400 = promote_amd_apu_gtt_profile_for_device(
        &mut w6400_profile,
        false,
        4_278_190_080,
        134_649_753_600,
        0,
    );
    assert!(!promoted_w6400);
    assert_eq!(
        w6400_profile.memory.architecture,
        MemoryArchitecture::Discrete
    );
}

#[test]
fn test_darwin_zero_jetsam_headroom_falls_back_to_vm_page_availability() {
    // `os_proc_available_memory()` returns 0 when no Jetsam limit applies to the caller (iOS
    // simulator, iOS apps running on a Mac, non-app processes). A zero reading must fall back to
    // the `vm_statistics64` availability instead of advertising a 0/1-byte budget that would make
    // every model mount fail in those contexts.
    let counts = DarwinHostVmPageCounts {
        free_count: 131_072,
        speculative_count: 16_384,
        inactive_count: 131_072,
        purgeable_count: 4_096,
        external_page_count: 0,
    };
    let page_bytes = 16_384;
    let no_jetsam = compute_darwin_host_vm_meminfo(8 * GIB, page_bytes, counts, None);
    let zero_jetsam = compute_darwin_host_vm_meminfo(8 * GIB, page_bytes, counts, Some(0));
    let expected_pages = 131_072 + 16_384 + 131_072 + 4_096;
    assert_eq!(no_jetsam.available_bytes, expected_pages * page_bytes);
    assert_eq!(
        zero_jetsam, no_jetsam,
        "a zero Jetsam reading must behave exactly like an absent Jetsam limit"
    );

    let capped = compute_darwin_host_vm_meminfo(8 * GIB, page_bytes, counts, Some(GIB));
    assert_eq!(
        capped.available_bytes, GIB,
        "a positive Jetsam reading caps availability"
    );
    assert!(capped.free_bytes <= capped.available_bytes);
}

#[test]
fn test_memory_killer_platforms_keep_unplanned_headroom() {
    use flm_common::memory_budget::{
        MOBILE_UNPLANNED_HEADROOM_FLOOR_BYTES, mobile_unplanned_headroom_bytes,
        plannable_memory_bytes,
    };

    // iPhone 16 Pro mount budgets observed on device: 2.29 GB (ran), 2.44 / 2.58 GB (planned to
    // 99.3 % and failed). Below 4 GiB the 512 MiB floor stays unplanned, above it an eighth.
    let failing_budget: u64 = 2_580_050_780;
    assert_eq!(
        mobile_unplanned_headroom_bytes(failing_budget),
        MOBILE_UNPLANNED_HEADROOM_FLOOR_BYTES
    );
    assert_eq!(
        MOBILE_UNPLANNED_HEADROOM_FLOOR_BYTES,
        flm_common::memory_budget::LIVE_UMA_HEADROOM_BYTES,
        "the slot pool never claims headroom the mount plan withholds"
    );
    let large_budget = 6 * GIB;
    assert_eq!(
        mobile_unplanned_headroom_bytes(large_budget),
        large_budget >> 3
    );
    assert_eq!(
        plannable_memory_bytes(large_budget, true),
        large_budget - (large_budget >> 3)
    );

    // Small budgets keep at least the floor; budgets below it plan nothing rather than wrap.
    assert_eq!(
        mobile_unplanned_headroom_bytes(GIB),
        MOBILE_UNPLANNED_HEADROOM_FLOOR_BYTES
    );
    assert_eq!(
        plannable_memory_bytes(GIB, true),
        GIB - MOBILE_UNPLANNED_HEADROOM_FLOOR_BYTES
    );
    assert_eq!(plannable_memory_bytes(100 * 1024 * 1024, true), 0);

    // Desktops and servers page under pressure and keep planning the full budget.
    assert_eq!(
        plannable_memory_bytes(failing_budget, false),
        failing_budget
    );
    assert_eq!(plannable_memory_bytes(HOST_64_GIB, false), HOST_64_GIB);
}
