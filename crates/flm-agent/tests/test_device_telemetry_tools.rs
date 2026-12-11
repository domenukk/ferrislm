// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L73.B.1`:
//! Comprehensive `device_info` & `device_status` Telemetry Tools via `HostDeviceBridge`.
#![cfg(test)]

mod common;

use std::sync::Arc;

use common::TestDeviceBridge as SampleDeviceBridge;
use flm_agent::{
    Tool,
    tools::{
        AppLifecycleState, BatteryChargingStatus, DeviceInfoDto, DeviceInfoTool, DeviceStatusDto,
        DeviceStatusTool, NetworkConnectivityType, ThermalState,
    },
};
use serde_json::json;

#[tokio::test]
async fn test_device_info_tool_returns_complete_hardware_display_and_system_telemetry() {
    let bridge = Arc::new(SampleDeviceBridge::new().with_info(DeviceInfoDto::sample_android()));
    let tool = DeviceInfoTool::with_bridge(Some(bridge));

    let parsed = tool
        .execute(&json!({}))
        .await
        .expect("execute device_info tool");

    assert_eq!(parsed["os_family"], "android");
    assert_eq!(parsed["os_version"], "15");
    assert_eq!(parsed["api_level"], 35);
    assert_eq!(parsed["device_model"], "Pixel 9 Pro");
    assert_eq!(parsed["manufacturer"], "Google");
    assert_eq!(parsed["cpu_arch"], "aarch64");
    assert_eq!(parsed["cpu_cores"], 8);
    assert_eq!(parsed["physical_cores"], 8);
    assert_eq!(
        parsed["gpu_npu_adapter"],
        "Google Tensor G4 TPU / Mali-G715"
    );
    assert_eq!(parsed["gpu_driver_info"], "OpenCL 3.0 / Vulkan 1.3");
    assert_eq!(parsed["total_ram_bytes"], 16_u64 * 1024 * 1024 * 1024);
    assert_eq!(parsed["swap_ceiling_bytes"], 8_u64 * 1024 * 1024 * 1024);
    assert_eq!(parsed["display_width_px"], 1280);
    assert_eq!(parsed["display_height_px"], 2856);
    assert_eq!(parsed["display_dpi"], 495.0);
    assert_eq!(parsed["display_refresh_rate_hz"], 120.0);
    assert_eq!(parsed["locale"], "en_US");
    assert_eq!(parsed["timezone"], "America/Los_Angeles");
    assert_eq!(parsed["app_version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(parsed["app_build"], "101");
}

#[tokio::test]
async fn test_device_info_tool_supports_ios_and_desktop_profiles() {
    let ios_bridge = Arc::new(SampleDeviceBridge::new().with_info(DeviceInfoDto::sample_ios()));
    let ios_tool = DeviceInfoTool::with_bridge(Some(ios_bridge));
    let ios_out = ios_tool
        .execute(&json!({}))
        .await
        .expect("execute ios device_info");
    assert_eq!(ios_out["os_family"], "ios");
    assert_eq!(ios_out["system_version"], "18.3");
    assert_eq!(ios_out["device_model"], "iPhone 16 Pro");
    assert_eq!(ios_out["manufacturer"], "Apple");
    assert_eq!(
        ios_out["gpu_npu_adapter"],
        "Apple A18 Pro 16-core Neural Engine / 6-core GPU"
    );

    let desktop_tool = DeviceInfoTool::new();
    let desktop_out = desktop_tool
        .execute(&json!({}))
        .await
        .expect("execute default desktop device_info");
    assert!(desktop_out["os_family"].is_string());
    assert!(desktop_out["cpu_cores"].as_u64().unwrap_or(0) >= 1);
    assert!(desktop_out["total_ram_bytes"].as_u64().unwrap_or(0) > 0);
}

#[tokio::test]
async fn test_device_status_tool_returns_complete_battery_thermal_memory_storage_and_network_telemetry()
 {
    let sample_status = DeviceStatusDto::sample_android_metered();
    assert_eq!(
        sample_status.charging_status,
        BatteryChargingStatus::Discharging
    );
    assert_eq!(
        sample_status.network_connectivity,
        NetworkConnectivityType::Cellular
    );
    assert_eq!(sample_status.thermal_state, ThermalState::Fair);
    assert_eq!(
        sample_status.app_lifecycle_state,
        AppLifecycleState::Foreground
    );

    let bridge = Arc::new(SampleDeviceBridge::new().with_status(sample_status));
    let tool = DeviceStatusTool::new(bridge);

    let parsed = tool
        .execute(&json!({}))
        .await
        .expect("execute device_status tool");

    assert_eq!(parsed["battery_percent"], 18);
    assert_eq!(parsed["charging_status"], "discharging");
    assert_eq!(parsed["is_charging"], false);
    assert_eq!(parsed["is_low_power_mode"], true);
    assert_eq!(parsed["is_battery_saver"], true);
    let temp = parsed["battery_temperature_celsius"]
        .as_f64()
        .expect("battery_temperature_celsius f64");
    assert!((temp - 38.2).abs() < 0.05);
    assert_eq!(parsed["battery_current_microamps"], -650_000);
    assert_eq!(parsed["thermal_state"], "fair");
    assert_eq!(parsed["process_rss_bytes"], 84 * 1024 * 1024);
    assert_eq!(parsed["available_ram_bytes"], 2_u64 * 1024 * 1024 * 1024);
    assert_eq!(
        parsed["last_on_trim_memory_level"],
        "TRIM_MEMORY_RUNNING_LOW"
    );
    assert_eq!(parsed["memory_warning_count"], 0);
    assert_eq!(parsed["free_storage_bytes"], 12_u64 * 1024 * 1024 * 1024);
    assert_eq!(parsed["total_storage_bytes"], 128_u64 * 1024 * 1024 * 1024);
    assert_eq!(
        parsed["external_free_storage_bytes"],
        40_u64 * 1024 * 1024 * 1024
    );
    assert_eq!(
        parsed["external_total_storage_bytes"],
        64_u64 * 1024 * 1024 * 1024
    );
    assert_eq!(parsed["network_connectivity"], "cellular");
    assert_eq!(parsed["is_metered"], true);
    assert_eq!(parsed["is_metered_network"], true);
    assert_eq!(parsed["app_lifecycle_state"], "foreground");
    assert_eq!(parsed["audio_output_route"], "bluetooth_a2dp");
}
