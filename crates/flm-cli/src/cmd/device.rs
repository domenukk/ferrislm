#![forbid(unsafe_code)]
//! Desktop and Linux CLI implementation of [`flm_agent::HostDeviceBridge`] (`L65.7`).
//!
//! Probes real Linux kernel interfaces (`/sys/class/power_supply/`, `/sys/class/thermal/`,
//! and `/proc/meminfo`) without ever fabricating placeholder numbers. When a hardware sensor
//! (`BAT*` or `thermal_zone*`) is absent on a desktop/server host, returns an explicit
//! [`flm_agent::DeviceBridgeError::Unavailable`] error.

use std::{
    fs,
    path::{Path, PathBuf},
};

use flm_agent::{
    CalendarEventDto, CalendarQueryRequest, ContactEntryDto, ContactsSearchRequest,
    CreateCalendarEventRequest, DeviceBridgeError, DeviceLocationDto, DeviceStatusDto,
    ExternalIntentSpec, HostDeviceBridge, ImageSourceSpec, IntentExecutionResult,
    OcrExtractionResult, TOOL_NAME_CALENDAR_CREATE, TOOL_NAME_CALENDAR_QUERY,
    TOOL_NAME_CONTACTS_SEARCH, TOOL_NAME_DEVICE_LOCATION, TOOL_NAME_EXTERNAL_INTENT,
    TOOL_NAME_MEDIA_OCR, ThermalState,
};

/// Default Linux sysfs directory for power supply and battery sensors.
pub const DEFAULT_SYSFS_POWER_SUPPLY_DIR: &str = "/sys/class/power_supply";
/// Default Linux sysfs directory for thermal zones.
pub const DEFAULT_SYSFS_THERMAL_DIR: &str = "/sys/class/thermal";
/// Default Linux procfs path for system memory statistics.
pub const DEFAULT_PROC_MEMINFO_PATH: &str = flm_common::sys_mem::PROC_MEMINFO_PATH;

/// Number of bytes per kibibyte (`1024`) used in `/proc/meminfo`.
pub const BYTES_PER_KIB: u64 = 1024;
/// Maximum valid battery percentage (`100`).
pub const MAX_BATTERY_PERCENT: u8 = 100;
/// Millidegrees Celsius threshold for [`ThermalState::Fair`] (`60.0 °C`).
pub const THERMAL_FAIR_MILLICELSIUS: i64 = 60_000;
/// Millidegrees Celsius threshold for [`ThermalState::Serious`] (`78.0 °C`).
pub const THERMAL_SERIOUS_MILLICELSIUS: i64 = 78_000;
/// Millidegrees Celsius threshold for [`ThermalState::Critical`] (`90.0 °C`).
pub const THERMAL_CRITICAL_MILLICELSIUS: i64 = 90_000;

/// Capability name reported when `/proc/meminfo` is missing or malformed.
pub const CAPABILITY_MEMINFO: &str = "meminfo";
/// Capability name reported when `/sys/class/power_supply` has no battery sensor.
pub const CAPABILITY_POWER_SUPPLY: &str = "power_supply";
/// Capability name reported when `/sys/class/thermal` has no `thermal_zone*` sensor.
pub const CAPABILITY_THERMAL_ZONE: &str = "thermal_zone";

/// Desktop CLI implementation of [`HostDeviceBridge`] backed by real OS sysfs/procfs telemetry (`L65.7`).
#[derive(Debug, Clone)]
pub struct DesktopCliDeviceBridge {
    power_supply_dir: PathBuf,
    thermal_dir: PathBuf,
    meminfo_path: PathBuf,
}

impl Default for DesktopCliDeviceBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl DesktopCliDeviceBridge {
    /// Creates a [`DesktopCliDeviceBridge`] pointing at the standard Linux `/sys` and `/proc` paths.
    #[must_use]
    pub fn new() -> Self {
        Self {
            power_supply_dir: PathBuf::from(DEFAULT_SYSFS_POWER_SUPPLY_DIR),
            thermal_dir: PathBuf::from(DEFAULT_SYSFS_THERMAL_DIR),
            meminfo_path: PathBuf::from(DEFAULT_PROC_MEMINFO_PATH),
        }
    }

    /// Creates a [`DesktopCliDeviceBridge`] with custom sysfs and procfs paths for deterministic testing.
    #[must_use]
    pub fn with_paths(
        power_supply_dir: impl Into<PathBuf>,
        thermal_dir: impl Into<PathBuf>,
        meminfo_path: impl Into<PathBuf>,
    ) -> Self {
        Self {
            power_supply_dir: power_supply_dir.into(),
            thermal_dir: thermal_dir.into(),
            meminfo_path: meminfo_path.into(),
        }
    }

    /// Reads available host memory in bytes from `/proc/meminfo` (`MemAvailable:` or `MemFree:`).
    ///
    /// # Errors
    /// Returns [`DeviceBridgeError::Unavailable`] if `/proc/meminfo` cannot be read or parsed.
    pub fn probe_available_ram_bytes(&self) -> Result<u64, DeviceBridgeError> {
        if self.meminfo_path == Path::new(DEFAULT_PROC_MEMINFO_PATH)
            && !self.meminfo_path.exists()
            && let Some(host_mem) = flm_common::sys_mem::probe_host_memory()
        {
            return Ok(host_mem.available_bytes);
        }
        let raw = fs::read_to_string(&self.meminfo_path).map_err(|err| {
            DeviceBridgeError::Unavailable {
                capability: CAPABILITY_MEMINFO.to_owned(),
                reason: format!("failed reading '{}': {err}", self.meminfo_path.display()),
            }
        })?;
        parse_meminfo_available_bytes(&raw).ok_or_else(|| DeviceBridgeError::Unavailable {
            capability: CAPABILITY_MEMINFO.to_owned(),
            reason: format!(
                "missing MemAvailable/MemFree line in '{}'",
                self.meminfo_path.display()
            ),
        })
    }

    /// Probes battery percentage and charging status from `/sys/class/power_supply/`.
    ///
    /// # Errors
    /// Returns [`DeviceBridgeError::Unavailable`] when no `BAT*` battery device exists on the host.
    pub fn probe_battery_sysfs(&self) -> Result<(u8, bool), DeviceBridgeError> {
        let entries =
            fs::read_dir(&self.power_supply_dir).map_err(|err| DeviceBridgeError::Unavailable {
                capability: CAPABILITY_POWER_SUPPLY.to_owned(),
                reason: format!(
                    "failed reading directory '{}': {err}",
                    self.power_supply_dir.display()
                ),
            })?;

        let mut battery_capacity: Option<u8> = None;
        let mut is_charging = false;
        let mut explicitly_not_charging = false;
        let mut ac_online = false;

        for entry_res in entries {
            let entry = entry_res.map_err(|err| DeviceBridgeError::Unavailable {
                capability: CAPABILITY_POWER_SUPPLY.to_owned(),
                reason: format!("error iterating power_supply directory: {err}"),
            })?;
            let file_name = entry.file_name();
            let name_str = file_name.to_string_lossy();
            let supply_path = entry.path();

            if name_str.starts_with("BAT") || is_battery_supply(&supply_path) {
                let cap_path = supply_path.join("capacity");
                let cap_raw = fs::read_to_string(&cap_path).map_err(|err| {
                    DeviceBridgeError::Unavailable {
                        capability: CAPABILITY_POWER_SUPPLY.to_owned(),
                        reason: format!("failed reading '{}': {err}", cap_path.display()),
                    }
                })?;
                let parsed_cap =
                    cap_raw
                        .trim()
                        .parse::<u8>()
                        .map_err(|err| DeviceBridgeError::Unavailable {
                            capability: CAPABILITY_POWER_SUPPLY.to_owned(),
                            reason: format!(
                                "invalid battery capacity '{}' in '{}': {err}",
                                cap_raw.trim(),
                                cap_path.display()
                            ),
                        })?;
                battery_capacity = Some(parsed_cap.min(MAX_BATTERY_PERCENT));

                let status_path = supply_path.join("status");
                match fs::read_to_string(&status_path) {
                    Ok(status_raw) => {
                        let st = status_raw.trim();
                        if st.eq_ignore_ascii_case("Charging") || st.eq_ignore_ascii_case("Full") {
                            is_charging = true;
                        } else if st.eq_ignore_ascii_case("Discharging")
                            || st.eq_ignore_ascii_case("Not charging")
                        {
                            explicitly_not_charging = true;
                        }
                    }
                    Err(err) => {
                        tracing::debug!(
                            "could not read battery status from {}: {err}",
                            status_path.display()
                        );
                    }
                }
            } else if name_str.starts_with("AC") || name_str.starts_with("ADP") {
                let online_path = supply_path.join("online");
                if fs::read_to_string(&online_path).is_ok_and(|s| s.trim() == "1") {
                    ac_online = true;
                }
            }
        }
        if ac_online && !explicitly_not_charging {
            is_charging = true;
        }

        let capacity = battery_capacity.ok_or_else(|| DeviceBridgeError::Unavailable {
            capability: CAPABILITY_POWER_SUPPLY.to_owned(),
            reason: format!(
                "no hardware battery (BAT*) found in '{}'",
                self.power_supply_dir.display()
            ),
        })?;

        Ok((capacity, is_charging))
    }

    /// Probes thermal state across all `thermal_zone*` entries in `/sys/class/thermal/`.
    ///
    /// # Errors
    /// Returns [`DeviceBridgeError::Unavailable`] when no `thermal_zone*` sensor is present.
    pub fn probe_thermal_sysfs(&self) -> Result<ThermalState, DeviceBridgeError> {
        let entries =
            fs::read_dir(&self.thermal_dir).map_err(|err| DeviceBridgeError::Unavailable {
                capability: CAPABILITY_THERMAL_ZONE.to_owned(),
                reason: format!(
                    "failed reading directory '{}': {err}",
                    self.thermal_dir.display()
                ),
            })?;

        let mut max_millicelsius: Option<i64> = None;

        for entry_res in entries {
            let entry = entry_res.map_err(|err| DeviceBridgeError::Unavailable {
                capability: CAPABILITY_THERMAL_ZONE.to_owned(),
                reason: format!("error iterating thermal directory: {err}"),
            })?;
            let name_str = entry.file_name().to_string_lossy().into_owned();
            if !name_str.starts_with("thermal_zone") {
                continue;
            }
            let temp_path = entry.path().join("temp");
            let Ok(temp_raw) = fs::read_to_string(&temp_path) else {
                continue;
            };
            let Ok(millicelsius) = temp_raw.trim().parse::<i64>() else {
                continue;
            };
            max_millicelsius =
                Some(max_millicelsius.map_or(millicelsius, |prev| prev.max(millicelsius)));
        }

        let peak_temp = max_millicelsius.ok_or_else(|| DeviceBridgeError::Unavailable {
            capability: CAPABILITY_THERMAL_ZONE.to_owned(),
            reason: format!(
                "no readable thermal_zone*/temp sensor found in '{}'",
                self.thermal_dir.display()
            ),
        })?;

        Ok(classify_millicelsius(peak_temp))
    }
}

fn is_battery_supply(supply_path: &Path) -> bool {
    let type_path = supply_path.join("type");
    let Ok(raw_type) = fs::read_to_string(type_path) else {
        return false;
    };
    raw_type.trim().eq_ignore_ascii_case("Battery")
}

/// Maps kernel millidegrees Celsius (`1000` = `1.0 °C`) into [`ThermalState`].
#[must_use]
pub const fn classify_millicelsius(millicelsius: i64) -> ThermalState {
    if millicelsius >= THERMAL_CRITICAL_MILLICELSIUS {
        ThermalState::Critical
    } else if millicelsius >= THERMAL_SERIOUS_MILLICELSIUS {
        ThermalState::Serious
    } else if millicelsius >= THERMAL_FAIR_MILLICELSIUS {
        ThermalState::Fair
    } else {
        ThermalState::Nominal
    }
}

/// Parses `MemAvailable:` (or falls back to `MemFree:`) in `/proc/meminfo` into bytes.
#[must_use]
pub fn parse_meminfo_available_bytes(meminfo_text: &str) -> Option<u64> {
    flm_common::sys_mem::parse_proc_meminfo(meminfo_text).map(|m| m.available_bytes)
}

impl HostDeviceBridge for DesktopCliDeviceBridge {
    fn query_calendar(
        &self,
        _req: &CalendarQueryRequest,
    ) -> Result<Vec<CalendarEventDto>, DeviceBridgeError> {
        Err(DeviceBridgeError::Unavailable {
            capability: TOOL_NAME_CALENDAR_QUERY.to_owned(),
            reason: "native desktop calendar provider is not configured in headless CLI mode"
                .to_owned(),
        })
    }

    fn create_calendar_event(
        &self,
        _req: &CreateCalendarEventRequest,
    ) -> Result<CalendarEventDto, DeviceBridgeError> {
        Err(DeviceBridgeError::Unavailable {
            capability: TOOL_NAME_CALENDAR_CREATE.to_owned(),
            reason: "native desktop calendar creation is not configured in headless CLI mode"
                .to_owned(),
        })
    }

    fn search_contacts(
        &self,
        _req: &ContactsSearchRequest,
    ) -> Result<Vec<ContactEntryDto>, DeviceBridgeError> {
        Err(DeviceBridgeError::Unavailable {
            capability: TOOL_NAME_CONTACTS_SEARCH.to_owned(),
            reason: "native desktop contacts store is not configured in headless CLI mode"
                .to_owned(),
        })
    }

    fn query_location_and_motion(
        &self,
        _include_reverse_geocode: bool,
    ) -> Result<DeviceLocationDto, DeviceBridgeError> {
        Err(DeviceBridgeError::Unavailable {
            capability: TOOL_NAME_DEVICE_LOCATION.to_owned(),
            reason: "GPS and CoreMotion/ActivityRecognition sensors are absent on desktop CLI"
                .to_owned(),
        })
    }

    fn extract_ocr_text(
        &self,
        image_source: &ImageSourceSpec,
    ) -> Result<OcrExtractionResult, DeviceBridgeError> {
        Err(DeviceBridgeError::Unavailable {
            capability: TOOL_NAME_MEDIA_OCR.to_owned(),
            reason: format!(
                "mobile NPU/ANE OCR engine is absent on desktop CLI for source '{}'",
                image_source.path_or_uri
            ),
        })
    }

    fn probe_device_info(&self) -> Result<flm_agent::DeviceInfoDto, DeviceBridgeError> {
        let cpu_cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        let total_ram_bytes =
            flm_common::sys_mem::probe_host_memory().map_or(0, |mem| mem.total_bytes);
        let locale = std::env::var_os("LANG")
            .map_or_else(|| "en-US".to_owned(), |v| v.to_string_lossy().into_owned());
        let timezone = std::env::var_os("TZ")
            .map_or_else(|| "UTC".to_owned(), |v| v.to_string_lossy().into_owned());
        let gpu_npu_adapter = match gpu_compute::vulkan::Context::builder()
            .shader_bundle_blake3(flm_ops::shader_bundle_blake3())
            .build()
        {
            Ok(ctx) => Some(ctx.device_info().name.clone()),
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "Vulkan context unavailable during DesktopCliDeviceBridge::probe_device_info"
                );
                None
            }
        };
        Ok(flm_agent::DeviceInfoDto {
            os_family: std::env::consts::OS.to_owned(),
            os_version: std::env::consts::FAMILY.to_owned(),
            cpu_architecture: std::env::consts::ARCH.to_owned(),
            cpu_cores,
            total_ram_bytes,
            gpu_npu_adapter,
            locale,
            timezone,
            ..flm_agent::DeviceInfoDto::default()
        })
    }

    fn probe_device_status(&self) -> Result<DeviceStatusDto, DeviceBridgeError> {
        let available_ram_bytes = self.probe_available_ram_bytes()?;
        let (battery_percent, is_charging) = self.probe_battery_sysfs()?;
        let thermal_state = self.probe_thermal_sysfs()?;

        Ok(DeviceStatusDto {
            battery_percent: Some(battery_percent),
            battery_level_percent: Some(battery_percent),
            power_source: flm_agent::DevicePowerSource::Battery,
            is_charging,
            thermal_state,
            available_ram_bytes,
            ..Default::default()
        })
    }

    fn launch_external_intent(
        &self,
        intent: &ExternalIntentSpec,
    ) -> Result<IntentExecutionResult, DeviceBridgeError> {
        Err(DeviceBridgeError::Unavailable {
            capability: TOOL_NAME_EXTERNAL_INTENT.to_owned(),
            reason: format!(
                "external URI launching ('{}') is disabled in non-interactive CLI mode",
                intent.target_uri
            ),
        })
    }
}

#[cfg(test)]
mod tests {
    use flm_agent::{DeviceStatusPolicy, MODEL_ID_EDGE0_8B, MODEL_ID_EDGE0_35B};

    use super::*;

    #[test]
    fn test_desktop_device_bridge_status() {
        let temp_dir = tempfile::tempdir().expect("tempdir creation must succeed");
        let power_dir = temp_dir.path().join("power_supply");
        let bat0_dir = power_dir.join("BAT0");
        let thermal_dir = temp_dir.path().join("thermal");
        let zone0_dir = thermal_dir.join("thermal_zone0");
        let meminfo_file = temp_dir.path().join("meminfo");

        fs::create_dir_all(&bat0_dir).expect("create BAT0 dir");
        fs::create_dir_all(&zone0_dir).expect("create thermal_zone0 dir");

        // Write realistic Linux sysfs/procfs telemetry: 17% battery, Discharging, 83.0°C (Serious), 8 GiB MemAvailable
        fs::write(bat0_dir.join("capacity"), "17\n").expect("write capacity");
        fs::write(bat0_dir.join("status"), "Discharging\n").expect("write status");
        fs::write(zone0_dir.join("temp"), "83000\n").expect("write temp");
        fs::write(
            &meminfo_file,
            "MemTotal:       16777216 kB\nMemFree:         2097152 kB\nMemAvailable:    8388608 kB\n",
        )
        .expect("write meminfo");

        let bridge = DesktopCliDeviceBridge::with_paths(&power_dir, &thermal_dir, &meminfo_file);
        let status = bridge
            .probe_device_status()
            .expect("probe_device_status must succeed when sysfs/procfs files exist");

        assert_eq!(status.battery_percent, Some(17));
        assert!(!status.is_charging);
        assert_eq!(status.thermal_state, ThermalState::Serious);
        assert_eq!(status.available_ram_bytes, 8_388_608 * BYTES_PER_KIB);

        // Verify DeviceStatusPolicy downgrades edge0-35b -> edge0-8b under this telemetry
        let routing = DeviceStatusPolicy::select_autonomous_model(&status, MODEL_ID_EDGE0_35B);
        assert_eq!(routing.selected_model, MODEL_ID_EDGE0_8B);
        assert!(routing.downgraded);
        assert!(routing.pause_speculative_prefetch);

        // Verify honest Unavailable error when hardware sensors are absent (zero fabricated numbers)
        let empty_power = temp_dir.path().join("empty_power");
        fs::create_dir_all(&empty_power).expect("create empty_power");
        let sensorless_bridge =
            DesktopCliDeviceBridge::with_paths(&empty_power, &thermal_dir, &meminfo_file);
        let err = sensorless_bridge.probe_device_status().expect_err(
            "sensorless desktop must return Unavailable rather than fabricating values",
        );
        assert!(matches!(
            err,
            DeviceBridgeError::Unavailable { capability, .. } if capability == CAPABILITY_POWER_SUPPLY
        ));
    }

    #[test]
    fn test_desktop_device_bridge_info_probes_vulkan_adapter() {
        let bridge = DesktopCliDeviceBridge::new();
        let info = bridge
            .probe_device_info()
            .expect("probe_device_info must succeed on host");
        assert!(info.cpu_cores >= 1);
        assert_ne!(info.os_family, "");
        if gpu_compute::vulkan::Context::builder()
            .shader_bundle_blake3(flm_ops::shader_bundle_blake3())
            .build()
            .is_ok()
        {
            assert!(
                info.gpu_npu_adapter
                    .as_deref()
                    .is_some_and(|name| !name.trim().is_empty()),
                "probe_device_info must populate gpu_npu_adapter when Vulkan context is available, got: {:?}",
                info.gpu_npu_adapter
            );
        }
    }
}
