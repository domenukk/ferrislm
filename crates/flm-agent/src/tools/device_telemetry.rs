#![forbid(unsafe_code)]
//! Comprehensive host device telemetry DTOs for `device_info` and `device_status` (`L73.B.1`).

use serde::{Deserialize, Serialize};

use crate::tools::device::ThermalState;

/// Default audio output route identifier for internal speakers.
pub const DEFAULT_AUDIO_ROUTE_BUILTIN_SPEAKER: &str = "builtin_speaker";
/// Audio output route identifier for Bluetooth A2DP audio peripherals.
pub const AUDIO_ROUTE_BLUETOOTH_A2DP: &str = "bluetooth_a2dp";
/// Audio output route identifier for wired stereo headphones.
pub const AUDIO_ROUTE_WIRED_HEADPHONES: &str = "wired_headphones";
/// Default application version identifier when unspecified by host.
pub const DEFAULT_APP_VERSION: &str = env!("CARGO_PKG_VERSION");
/// Default application build number when unspecified by host.
pub const DEFAULT_APP_BUILD: &str = "1";
/// Default engine identifier reported by telemetry tools.
pub const TELEMETRY_ENGINE_FLM: &str = "flm";
/// Default system locale when host query is unavailable.
pub const DEFAULT_SYSTEM_LOCALE: &str = "en_US";
/// Default IANA timezone identifier when host query is unavailable.
pub const DEFAULT_IANA_TIMEZONE: &str = "UTC";

/// Default baseline process RSS memory estimate (`48 MiB`).
pub const DEFAULT_BASELINE_PROCESS_RSS_BYTES: u64 = 48 * 1024 * 1024;
/// Default baseline available system RAM estimate (`8 GiB`).
pub const DEFAULT_BASELINE_AVAILABLE_RAM_BYTES: u64 = 8 * 1024 * 1024 * 1024;
/// Default baseline total physical RAM estimate (`16 GiB`).
pub const DEFAULT_BASELINE_TOTAL_RAM_BYTES: u64 = 16 * 1024 * 1024 * 1024;
/// Default baseline free storage estimate (`32 GiB`).
pub const DEFAULT_BASELINE_FREE_STORAGE_BYTES: u64 = 32 * 1024 * 1024 * 1024;
/// Default baseline total storage estimate (`128 GiB`).
pub const DEFAULT_BASELINE_TOTAL_STORAGE_BYTES: u64 = 128 * 1024 * 1024 * 1024;

/// Physical power supply topology of the host device (`L179.B`).
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Default,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum DevicePowerSource {
    /// Device has a physical battery pack (`BAT*` or mobile battery hardware).
    Battery,
    /// AC mains-powered desktop or server with online `AC*`/`ADP*` supply and no battery pack.
    AcMains,
    /// Desktop, server, or container host with no battery hardware detected.
    #[default]
    NoBattery,
}

impl DevicePowerSource {
    /// Returns the canonical `snake_case` wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Battery => "battery",
            Self::AcMains => "ac_mains",
            Self::NoBattery => "no_battery",
        }
    }

    /// Returns `true` when physical battery hardware is present.
    #[must_use]
    pub const fn has_battery(self) -> bool {
        matches!(self, Self::Battery)
    }
}

/// Battery charging and power connection status (`L73.B.1`, `L179.B`).
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Default,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum BatteryChargingStatus {
    /// Battery is actively charging from external AC/USB/wireless power.
    Charging,
    /// Battery is discharging while powering device components.
    Discharging,
    /// Battery is at 100% capacity and maintained by external power.
    Full,
    /// Device battery is unplugged / not charging.
    Unplugged,
    /// AC-powered desktop/server with no physical battery hardware present.
    #[default]
    NoBattery,
}

impl BatteryChargingStatus {
    /// Returns the canonical `snake_case` wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Charging => "charging",
            Self::Discharging => "discharging",
            Self::Full => "full",
            Self::Unplugged => "unplugged",
            Self::NoBattery => "no_battery",
        }
    }
}

/// Network connection category reported by the host operating system (`L73.B.1`).
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Default,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum NetworkConnectivityType {
    /// High-speed local Wi-Fi connection.
    #[default]
    Wifi,
    /// Mobile cellular carrier data connection.
    Cellular,
    /// Wired Ethernet connection.
    Ethernet,
    /// Host is completely offline with no default network route.
    None,
}

impl NetworkConnectivityType {
    /// Returns the canonical `snake_case` wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wifi => "wifi",
            Self::Cellular => "cellular",
            Self::Ethernet => "ethernet",
            Self::None => "none",
        }
    }
}

/// Host application execution lifecycle state (`L73.B.1`).
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Default,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum AppLifecycleState {
    /// Active interactive foreground application.
    #[default]
    Foreground,
    /// Suspended or background task execution.
    Background,
    /// Headless background daemon or system service.
    HeadlessService,
}

impl AppLifecycleState {
    /// Returns the canonical `snake_case` wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Foreground => "foreground",
            Self::Background => "background",
            Self::HeadlessService => "headless_service",
        }
    }
}

/// Comprehensive hardware and platform environment details (`device_info`, `L73.B.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DeviceInfoDto {
    /// Operating system family (`android`, `ios`, `macos`, `linux`, `windows`).
    pub os_family: String,
    /// Operating system release version.
    pub os_version: String,
    /// Android API level (e.g. `35`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub android_api_level: Option<u32>,
    /// iOS systemVersion string (e.g. `"18.3"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ios_system_version: Option<String>,
    /// Canonical system version alias.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_version: Option<String>,
    /// Canonical API level alias.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_level: Option<u32>,
    /// Commercial device model identifier.
    pub device_model: String,
    /// Device hardware manufacturer.
    pub manufacturer: String,
    /// Target CPU architecture.
    pub cpu_architecture: String,
    /// Target CPU architecture alias.
    #[serde(default)]
    pub cpu_arch: String,
    /// Number of available logical CPU execution threads.
    pub cpu_cores: usize,
    /// Optional number of physical CPU cores.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub physical_cores: Option<usize>,
    /// Primary GPU or NPU adapter name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_npu_adapter: Option<String>,
    /// GPU driver vendor and version string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_driver_info: Option<String>,
    /// Total physical RAM installed on host in bytes.
    pub total_physical_ram_bytes: u64,
    /// Total physical RAM alias.
    #[serde(default)]
    pub total_ram_bytes: u64,
    /// Optional virtual swap capacity ceiling in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swap_ceiling_bytes: Option<u64>,
    /// Physical display resolution width in pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_width_px: Option<u32>,
    /// Physical display resolution height in pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_height_px: Option<u32>,
    /// Display density in dots per inch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_dpi: Option<f32>,
    /// Display refresh rate in Hertz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_refresh_rate_hz: Option<f32>,
    /// User system locale (e.g. `"en_US"`).
    pub system_locale: String,
    /// System locale alias.
    #[serde(default)]
    pub locale: String,
    /// IANA timezone identifier (e.g. `"Europe/Zurich"`).
    pub iana_timezone: String,
    /// Timezone alias.
    #[serde(default)]
    pub timezone: String,
    /// Application package version string.
    pub app_version: String,
    /// Application build or compilation number.
    pub app_build: String,
    /// Application package identifier with version (e.g. `"com.ferrislm.app@0.1.0"`).
    pub app_package_version: String,

    // Legacy fields for backward compatibility with basic DeviceInfoResult
    /// Legacy OS name.
    #[serde(default)]
    pub os: String,
    /// Legacy architecture name.
    #[serde(default)]
    pub arch: String,
    /// Legacy family name.
    #[serde(default)]
    pub family: String,
    /// Legacy CPU count.
    #[serde(default)]
    pub num_cpus: usize,
    /// Engine identifier (`flm`).
    #[serde(default)]
    pub engine: String,
}

impl Default for DeviceInfoDto {
    fn default() -> Self {
        Self::default_desktop()
    }
}

impl DeviceInfoDto {
    /// Creates a [`DeviceInfoDto`] representing a standard host desktop environment probed from the OS.
    #[must_use]
    pub fn default_desktop() -> Self {
        let num_cpus = flm_common::Parallelism::current().worker_count();
        let os = std::env::consts::OS.to_owned();
        let arch = std::env::consts::ARCH.to_owned();
        let family = std::env::consts::FAMILY.to_owned();
        let total_ram_bytes = flm_common::sys_mem::probe_host_memory()
            .map_or(DEFAULT_BASELINE_TOTAL_RAM_BYTES, |m| m.total_bytes);
        let device_model = flm_common::sys_mem::probe_device_hostname();
        Self {
            os_family: family.clone(),
            os_version: os.clone(),
            android_api_level: None,
            ios_system_version: None,
            system_version: Some(os.clone()),
            api_level: None,
            device_model,
            manufacturer: os.clone(),
            cpu_architecture: arch.clone(),
            cpu_arch: arch.clone(),
            cpu_cores: num_cpus,
            physical_cores: Some(num_cpus),
            gpu_npu_adapter: None,
            gpu_driver_info: None,
            total_physical_ram_bytes: total_ram_bytes,
            total_ram_bytes,
            swap_ceiling_bytes: None,
            display_width_px: None,
            display_height_px: None,
            display_dpi: None,
            display_refresh_rate_hz: None,
            system_locale: DEFAULT_SYSTEM_LOCALE.to_owned(),
            locale: DEFAULT_SYSTEM_LOCALE.to_owned(),
            iana_timezone: DEFAULT_IANA_TIMEZONE.to_owned(),
            timezone: DEFAULT_IANA_TIMEZONE.to_owned(),
            app_version: DEFAULT_APP_VERSION.to_owned(),
            app_build: DEFAULT_APP_BUILD.to_owned(),
            app_package_version: format!("com.ferrislm.app@{DEFAULT_APP_VERSION}"),
            os,
            arch,
            family,
            num_cpus,
            engine: TELEMETRY_ENGINE_FLM.to_owned(),
        }
    }

    /// Creates a [`DeviceInfoDto`] representing an Android mobile device.
    #[cfg(any(test, debug_assertions))]
    #[doc(hidden)]
    #[must_use]
    pub fn sample_android() -> Self {
        Self {
            os_family: "android".to_owned(),
            os_version: "15".to_owned(),
            android_api_level: Some(35),
            ios_system_version: None,
            system_version: Some("Android 15 (Vanilla Ice Cream)".to_owned()),
            api_level: Some(35),
            device_model: "Pixel 9 Pro".to_owned(),
            manufacturer: "Google".to_owned(),
            cpu_architecture: "aarch64".to_owned(),
            cpu_arch: "aarch64".to_owned(),
            cpu_cores: 8,
            physical_cores: Some(8),
            gpu_npu_adapter: Some("Google Tensor G4 TPU / Mali-G715".to_owned()),
            gpu_driver_info: Some("OpenCL 3.0 / Vulkan 1.3".to_owned()),
            total_physical_ram_bytes: 16 * 1024 * 1024 * 1024,
            total_ram_bytes: 16 * 1024 * 1024 * 1024,
            swap_ceiling_bytes: Some(8 * 1024 * 1024 * 1024),
            display_width_px: Some(1280),
            display_height_px: Some(2856),
            display_dpi: Some(495.0),
            display_refresh_rate_hz: Some(120.0),
            system_locale: "en_US".to_owned(),
            locale: "en_US".to_owned(),
            iana_timezone: "America/Los_Angeles".to_owned(),
            timezone: "America/Los_Angeles".to_owned(),
            app_version: DEFAULT_APP_VERSION.to_owned(),
            app_build: "101".to_owned(),
            app_package_version: format!("com.ferrislm.app@{DEFAULT_APP_VERSION}"),
            os: "android".to_owned(),
            arch: "aarch64".to_owned(),
            family: "unix".to_owned(),
            num_cpus: 8,
            engine: TELEMETRY_ENGINE_FLM.to_owned(),
        }
    }

    /// Creates a [`DeviceInfoDto`] representing an Apple iOS mobile device.
    #[cfg(any(test, debug_assertions))]
    #[doc(hidden)]
    #[must_use]
    pub fn sample_ios() -> Self {
        Self {
            os_family: "ios".to_owned(),
            os_version: "18.3".to_owned(),
            android_api_level: None,
            ios_system_version: Some("18.3".to_owned()),
            system_version: Some("18.3".to_owned()),
            api_level: None,
            device_model: "iPhone 16 Pro".to_owned(),
            manufacturer: "Apple".to_owned(),
            cpu_architecture: "aarch64".to_owned(),
            cpu_arch: "aarch64".to_owned(),
            cpu_cores: 6,
            physical_cores: Some(6),
            gpu_npu_adapter: Some("Apple A18 Pro 16-core Neural Engine / 6-core GPU".to_owned()),
            gpu_driver_info: Some("Metal 3.1".to_owned()),
            total_physical_ram_bytes: 8 * 1024 * 1024 * 1024,
            total_ram_bytes: 8 * 1024 * 1024 * 1024,
            swap_ceiling_bytes: None,
            display_width_px: Some(1206),
            display_height_px: Some(2622),
            display_dpi: Some(460.0),
            display_refresh_rate_hz: Some(120.0),
            system_locale: "en_GB".to_owned(),
            locale: "en_GB".to_owned(),
            iana_timezone: "Europe/London".to_owned(),
            timezone: "Europe/London".to_owned(),
            app_version: DEFAULT_APP_VERSION.to_owned(),
            app_build: "201".to_owned(),
            app_package_version: format!("ai.ferrislm.ios@{DEFAULT_APP_VERSION}"),
            os: "ios".to_owned(),
            arch: "aarch64".to_owned(),
            family: "unix".to_owned(),
            num_cpus: 6,
            engine: TELEMETRY_ENGINE_FLM.to_owned(),
        }
    }
}

/// Real-time battery, power supply, thermal state, memory, and telemetry (`device_status`, `L73.B.1`, `L179.B`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DeviceStatusDto {
    /// Remaining battery charge percentage (`0..=100`), or `None` when no battery hardware exists.
    #[serde(default)]
    pub battery_percent: Option<u8>,
    /// Battery level percentage alias for platform channel wire format (`None` when no battery hardware exists).
    #[serde(default)]
    pub battery_level_percent: Option<u8>,
    /// Physical power source topology (`battery`, `ac_mains`, `no_battery`).
    #[serde(default)]
    pub power_source: DevicePowerSource,
    /// True if external AC/USB/wireless power is connected.
    pub is_charging: bool,
    /// Strongly-typed charging lifecycle status (`charging`, `discharging`, `full`, `unplugged`, `no_battery`).
    #[serde(default)]
    pub charging_status: BatteryChargingStatus,
    /// True if OS battery-saver or low-power mode is active.
    #[serde(default)]
    pub is_low_power_mode: bool,
    /// Battery-saver mode alias.
    #[serde(default)]
    pub is_battery_saver: bool,
    /// Battery temperature in degrees Celsius (`°C`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub battery_temperature_celsius: Option<f32>,
    /// Instantaneous battery current draw in microamperes (`µA`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub battery_current_microamps: Option<i64>,
    /// Host operating system thermal pressure tier (`Nominal`, `Fair`, `Serious`, `Critical`).
    pub thermal_state: ThermalState,
    /// Resident Set Size (RSS) of the application process in bytes.
    #[serde(default)]
    pub process_rss_bytes: u64,
    /// Currently available free/reclaimable host RAM in bytes.
    pub available_ram_bytes: u64,
    /// Last Android memory trim warning level (e.g. `"TRIM_MEMORY_RUNNING_CRITICAL"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_on_trim_memory_level: Option<String>,
    /// Count of iOS `didReceiveMemoryWarning` signals delivered to the process.
    #[serde(default)]
    pub memory_warning_count: u32,
    /// Free storage space on the primary app volume in bytes.
    #[serde(default)]
    pub free_storage_bytes: u64,
    /// Total storage capacity on the primary app volume in bytes.
    #[serde(default)]
    pub total_storage_bytes: u64,
    /// Free storage space on secondary external/SD storage in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_free_storage_bytes: Option<u64>,
    /// Total storage capacity on secondary external/SD storage in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_total_storage_bytes: Option<u64>,
    /// Network connection classification (`wifi`, `cellular`, `ethernet`, `none`).
    #[serde(default)]
    pub network_connectivity: NetworkConnectivityType,
    /// True if the current network route is flagged as metered by the host OS.
    #[serde(default)]
    pub is_metered: bool,
    /// True if the current network route is metered (alias for Python scripts).
    #[serde(default)]
    pub is_metered_network: bool,
    /// Application execution lifecycle state (`foreground`, `background`, `headless_service`).
    #[serde(default)]
    pub app_lifecycle_state: AppLifecycleState,
    /// Current audio routing destination (e.g. `"builtin_speaker"`, `"bluetooth_a2dp"`).
    #[serde(default)]
    pub audio_output_route: String,
}

impl Default for DeviceStatusDto {
    fn default() -> Self {
        Self::default_nominal()
    }
}

impl DeviceStatusDto {
    /// Creates a baseline [`DeviceStatusDto`] without fabricating battery readings on sensorless hosts.
    #[must_use]
    pub fn default_nominal() -> Self {
        Self {
            battery_percent: None,
            battery_level_percent: None,
            power_source: DevicePowerSource::NoBattery,
            is_charging: false,
            charging_status: BatteryChargingStatus::NoBattery,
            is_low_power_mode: false,
            is_battery_saver: false,
            battery_temperature_celsius: None,
            battery_current_microamps: None,
            thermal_state: ThermalState::Nominal,
            process_rss_bytes: DEFAULT_BASELINE_PROCESS_RSS_BYTES,
            available_ram_bytes: DEFAULT_BASELINE_AVAILABLE_RAM_BYTES,
            last_on_trim_memory_level: None,
            memory_warning_count: 0,
            free_storage_bytes: DEFAULT_BASELINE_FREE_STORAGE_BYTES,
            total_storage_bytes: DEFAULT_BASELINE_TOTAL_STORAGE_BYTES,
            external_free_storage_bytes: None,
            external_total_storage_bytes: None,
            network_connectivity: NetworkConnectivityType::Wifi,
            is_metered: false,
            is_metered_network: false,
            app_lifecycle_state: AppLifecycleState::Foreground,
            audio_output_route: DEFAULT_AUDIO_ROUTE_BUILTIN_SPEAKER.to_owned(),
        }
    }

    /// Creates a [`DeviceStatusDto`] simulating an Android device with low battery and metered network.
    #[cfg(any(test, debug_assertions))]
    #[doc(hidden)]
    #[must_use]
    pub fn sample_android_metered() -> Self {
        Self {
            battery_percent: Some(18),
            battery_level_percent: Some(18),
            power_source: DevicePowerSource::Battery,
            is_charging: false,
            charging_status: BatteryChargingStatus::Discharging,
            is_low_power_mode: true,
            is_battery_saver: true,
            battery_temperature_celsius: Some(38.2),
            battery_current_microamps: Some(-650_000),
            thermal_state: ThermalState::Fair,
            process_rss_bytes: 84 * 1024 * 1024,
            available_ram_bytes: 2 * 1024 * 1024 * 1024,
            last_on_trim_memory_level: Some("TRIM_MEMORY_RUNNING_LOW".to_owned()),
            memory_warning_count: 0,
            free_storage_bytes: 12 * 1024 * 1024 * 1024,
            total_storage_bytes: 128 * 1024 * 1024 * 1024,
            external_free_storage_bytes: Some(40 * 1024 * 1024 * 1024),
            external_total_storage_bytes: Some(64 * 1024 * 1024 * 1024),
            network_connectivity: NetworkConnectivityType::Cellular,
            is_metered: true,
            is_metered_network: true,
            app_lifecycle_state: AppLifecycleState::Foreground,
            audio_output_route: AUDIO_ROUTE_BLUETOOTH_A2DP.to_owned(),
        }
    }
}
