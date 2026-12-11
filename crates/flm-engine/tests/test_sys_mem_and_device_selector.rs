// verification-level: V5
//! Integration tests for centralized host memory probing and compute device selection (`L76.B.5`).
#![cfg(test)]

use flm_common::{
    policy::MemoryPressure,
    sys_mem::{
        SysMemInfo, detect_memory_pressure, parse_proc_meminfo, read_mem_available_bytes,
        read_mem_total_bytes, set_simulated_mem_available, simulated_mem_available,
    },
};
use flm_engine::device::{
    DeviceBackendKind, DevicePreference, backend_kind_of, detect_best_device,
    is_software_rasterizer, select_compute_device, select_compute_device_by_name,
};

const SAMPLE_MEMINFO_LINUX: &str = "\
MemTotal:       32649080 kB
MemFree:         8123400 kB
MemAvailable:   18432100 kB
Buffers:         1204000 kB
Cached:          8400000 kB
";

#[test]
fn test_proc_meminfo_centralized_parser_and_pressure() {
    let mem = parse_proc_meminfo(SAMPLE_MEMINFO_LINUX).expect("parsed meminfo");
    assert_eq!(mem.total_bytes, 32_649_080 * 1024);
    assert_eq!(mem.available_bytes, 18_432_100 * 1024);
    assert_eq!(mem.free_bytes, 8_123_400 * 1024);

    // Available is ~56% of total -> Normal pressure
    assert_eq!(mem.pressure(), MemoryPressure::Normal);

    // Test moderate pressure (15% available)
    let mod_mem = SysMemInfo::new(
        mem.total_bytes,
        (mem.total_bytes * 15).div_euclid(100),
        1024 * 1024 * 1024,
    );
    assert_eq!(mod_mem.pressure(), MemoryPressure::Moderate);

    // Test critical pressure (5% available)
    let crit_mem = SysMemInfo::new(
        mem.total_bytes,
        (mem.total_bytes * 5).div_euclid(100),
        500 * 1024 * 1024,
    );
    assert_eq!(crit_mem.pressure(), MemoryPressure::Critical);
}

#[test]
fn test_simulated_memory_and_detection() {
    let sim_bytes = 4 * 1024 * 1024 * 1024u64; // 4 GiB
    set_simulated_mem_available(Some(sim_bytes));
    assert_eq!(simulated_mem_available(), Some(sim_bytes));

    let avail = read_mem_available_bytes().expect("read available");
    assert_eq!(avail, sim_bytes);

    let total = read_mem_total_bytes().expect("read total");
    assert!(total >= sim_bytes);

    // Test global pressure detection under simulation
    let pressure = detect_memory_pressure();
    assert!(matches!(
        pressure,
        MemoryPressure::Normal | MemoryPressure::Moderate | MemoryPressure::Critical
    ));

    set_simulated_mem_available(None);
    assert_eq!(simulated_mem_available(), None);
}

#[test]
fn test_device_selector_and_preference_parsing() {
    // Check string preference parsing
    assert_eq!(DevicePreference::parse("cpu"), DevicePreference::Cpu);
    assert_eq!(DevicePreference::parse("VULKAN"), DevicePreference::Vulkan);
    assert_eq!(DevicePreference::parse("wgpu"), DevicePreference::Wgpu);
    assert_eq!(DevicePreference::parse("auto"), DevicePreference::Auto);
    assert_eq!(
        DevicePreference::parse("unknown_xyz"),
        DevicePreference::Auto
    );

    // Explicit CPU device selection
    let cpu_dev = select_compute_device(DevicePreference::Cpu).expect("cpu device creation");
    assert_eq!(backend_kind_of(cpu_dev.as_ref()), DeviceBackendKind::Cpu);

    // Select by name
    let cpu_by_name = select_compute_device_by_name(Some("cpu")).expect("cpu by name");
    assert_eq!(
        backend_kind_of(cpu_by_name.as_ref()),
        DeviceBackendKind::Cpu
    );

    // Auto / best device detection cascade
    let best_dev = detect_best_device().expect("auto device cascade");
    let kind = backend_kind_of(best_dev.as_ref());
    assert!(matches!(
        kind,
        DeviceBackendKind::Vulkan | DeviceBackendKind::Wgpu | DeviceBackendKind::Cpu
    ));
}

#[test]
fn test_auto_cascade_software_rasterizer_fallback() {
    let best_dev = detect_best_device().expect("auto device cascade");
    if backend_kind_of(best_dev.as_ref()) != DeviceBackendKind::Cpu {
        assert!(
            !is_software_rasterizer(best_dev.as_ref()),
            "Auto device cascade must never choose a software rasterizer over CPU: {}",
            best_dev.name()
        );
    }
}
