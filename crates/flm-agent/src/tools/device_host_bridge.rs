#![forbid(unsafe_code)]
//! Production [`HostDeviceBridge`] combining live OS kernel telemetry with mobile FFI state sync (`L85.D.1`).
//!
//! Reads `/proc/meminfo`, `/sys/class/power_supply`, and `/sys/class/thermal` on Linux/Android
//! and synchronizes with `iOS` / `Android` Flutter `MethodChannel` state.

use serde::{Deserialize, Serialize};

use crate::tools::device::{
    BatteryChargingStatus, CalendarEventDto, CalendarQueryRequest, ContactEntryDto,
    ContactsSearchRequest, CreateCalendarEventRequest, DeviceBridgeError, DeviceInfoDto,
    DeviceLocationDto, DevicePowerSource, DeviceStatusDto, ExternalIntentSpec, HealthQueryRequest,
    HealthSummaryDto, HostDeviceBridge, ImageSourceSpec, IntentExecutionResult,
    MotionActivityState, OcrExtractionResult, TOOL_NAME_CALENDAR_CREATE, TOOL_NAME_CALENDAR_QUERY,
    TOOL_NAME_CONTACTS_SEARCH, TOOL_NAME_DEVICE_LOCATION, TOOL_NAME_HEALTH_SUMMARY, ThermalState,
};

/// Canonical tool name for creating a native address book contact (`contacts_create`).
pub const TOOL_NAME_CONTACTS_CREATE: &str = "contacts_create";

const DEFAULT_CALENDAR_QUERY_LIMIT: usize = 50;
const MAX_CALENDAR_QUERY_LIMIT: usize = 250;
const DEFAULT_CONTACTS_SEARCH_LIMIT: usize = 20;
const MAX_CONTACTS_SEARCH_LIMIT: usize = 100;
const MILLIS_PER_SEC: i64 = 1_000;
const SECS_PER_MIN_I64: i64 = 60;
const SECS_PER_HOUR_I64: i64 = 3_600;
const SECS_PER_DAY_I64: i64 = 86_400;
const END_OF_DAY_MILLIS: i64 = SECS_PER_DAY_I64 * MILLIS_PER_SEC - 1;
const CIVIL_EPOCH_DAY_OFFSET: i64 = 719_468;
const DAYS_PER_400_YEAR_ERA: i64 = 146_097;

/// Queued native contact creation request emitted by `contacts_create` for host OS flush (`P1-1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PendingContactCreate {
    /// Full display name of the new contact (must be non-empty).
    pub display_name: String,
    /// Optional primary phone number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phone: Option<String>,
    /// Optional primary email address.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub email: Option<String>,
    /// Optional company or organization name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub organization: Option<String>,
    /// Optional free-form contact note.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

const SYSFS_POWER_SUPPLY_PATH: &str = "/sys/class/power_supply";
const SYSFS_BAT_PREFIX: &str = "BAT";
const SYSFS_AC_PREFIX: &str = "AC";
const SYSFS_ADP_PREFIX: &str = "ADP";
const SYSFS_CAPACITY_FILE: &str = "capacity";
const SYSFS_STATUS_FILE: &str = "status";
const SYSFS_TEMP_FILE: &str = "temp";
const SYSFS_CURRENT_NOW_FILE: &str = "current_now";
const SYSFS_ONLINE_FILE: &str = "online";
const SYSFS_TYPE_FILE: &str = "type";
const SYSFS_SCOPE_FILE: &str = "scope";
const SYSFS_TYPE_MAINS: &str = "Mains";
const SYSFS_SCOPE_DEVICE: &str = "Device";
const SYSFS_STATUS_CHARGING: &str = "Charging";
const SYSFS_STATUS_FULL: &str = "Full";
const SYSFS_STATUS_DISCHARGING: &str = "Discharging";
const SYSFS_ONLINE_ACTIVE: &str = "1";
const MAX_BATTERY_CAPACITY_PERCENT: u8 = 100;
const SYSFS_DECI_CELSIUS_DIVISOR: f32 = 10.0;

#[derive(Debug, Clone, Copy, PartialEq)]
struct SysfsPowerSupplyReading {
    battery_percent: Option<u8>,
    power_source: DevicePowerSource,
    is_charging: bool,
    charging_status: BatteryChargingStatus,
    battery_temperature_celsius: Option<f32>,
    battery_current_microamps: Option<i64>,
}

/// Shared in-memory snapshot for mobile/host device state synced from Flutter (`MethodChannel`)
/// or native OS telemetry.
#[derive(Debug, Default, Clone)]
pub struct SyncedHostDeviceState {
    /// Latest static device hardware/OS/display snapshot pushed from mobile `MethodChannel`.
    pub device_info: Option<DeviceInfoDto>,
    /// Latest device battery/thermal/RAM status pushed from mobile or probed from OS.
    pub status: Option<DeviceStatusDto>,
    /// Latest GPS coordinates and motion activity state pushed from mobile OS.
    pub location: Option<DeviceLocationDto>,
    /// Synced calendar events from mobile `EventKit` / `CalendarContract`.
    pub calendar_events: Vec<CalendarEventDto>,
    /// Newly created calendar events awaiting flush to the native calendar.
    pub created_calendar_events: Vec<CalendarEventDto>,
    /// Synced address book contacts from mobile Contacts / `ContactsContract`.
    pub contacts: Vec<ContactEntryDto>,
    /// Newly created contacts awaiting flush to native `ContactsContract` / Contacts.
    pub created_contacts: Vec<PendingContactCreate>,
    /// Latest health summary from `HealthKit` / Health Connect.
    pub health_summary: Option<HealthSummaryDto>,
    /// Cached hardware NPU/ANE OCR results keyed by `path_or_uri`.
    pub ocr_cache: std::collections::BTreeMap<String, OcrExtractionResult>,
    /// Optional sandbox root directory allowlist confining local `perform_ocr` file reads.
    pub allowed_ocr_roots: Vec<std::path::PathBuf>,
    /// Queued external intents (`mailto:`, `tel:`, `sms:`, `maps:`, `https://`) launched by the agent.
    pub launched_intents: Vec<ExternalIntentSpec>,
}

/// Production [`HostDeviceBridge`] combining live OS telemetry with mobile FFI state sync.
///
/// Uses `/proc/meminfo`, `/sys/class/power_supply`, and `/sys/class/thermal` on Linux/Android
/// alongside `iOS` / `Android` Flutter `MethodChannel` state synchronization.
#[derive(Debug, Clone)]
pub struct SystemHostDeviceBridge {
    state: std::sync::Arc<std::sync::RwLock<SyncedHostDeviceState>>,
}

impl Default for SystemHostDeviceBridge {
    fn default() -> Self {
        Self::shared()
    }
}

impl SystemHostDeviceBridge {
    /// Returns the process-wide shared [`SystemHostDeviceBridge`] instance so FFI calls
    /// from Flutter (`Android` / `iOS`) immediately update the bridge used by `ToolRegistry`
    /// and `ChatApp`.
    #[must_use]
    pub fn shared() -> Self {
        static GLOBAL: std::sync::OnceLock<SystemHostDeviceBridge> = std::sync::OnceLock::new();
        GLOBAL
            .get_or_init(|| Self {
                state: std::sync::Arc::new(
                    std::sync::RwLock::new(SyncedHostDeviceState::default()),
                ),
            })
            .clone()
    }

    /// Creates a new isolated [`SystemHostDeviceBridge`] instance (for unit tests).
    #[must_use]
    pub fn new_isolated() -> Self {
        Self {
            state: std::sync::Arc::new(std::sync::RwLock::new(SyncedHostDeviceState::default())),
        }
    }

    fn read_state(&self, op: &str) -> std::sync::RwLockReadGuard<'_, SyncedHostDeviceState> {
        match self.state.read() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, op, "HostDeviceBridge state read lock poisoned; recovering");
                poisoned.into_inner()
            }
        }
    }

    fn write_state(&self, op: &str) -> std::sync::RwLockWriteGuard<'_, SyncedHostDeviceState> {
        match self.state.write() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, op, "HostDeviceBridge state write lock poisoned; recovering");
                poisoned.into_inner()
            }
        }
    }

    fn trim_non_empty(value: Option<&str>) -> Option<String> {
        value
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    }

    /// Updates the live [`DeviceInfoDto`] snapshot pushed from mobile `MethodChannel` (`Android` / `iOS`).
    pub fn set_device_info(&self, info: DeviceInfoDto) {
        self.write_state("set_device_info").device_info = Some(info);
    }

    /// Returns the most recently synced [`DeviceStatusDto`] snapshot pushed from mobile FFI, if any.
    #[must_use]
    pub fn synced_device_status(&self) -> Option<DeviceStatusDto> {
        self.read_state("synced_device_status").status.clone()
    }

    /// Updates the live [`DeviceStatusDto`] snapshot (called by mobile FFI or background telemetry).
    pub fn set_device_status(&self, mut status: DeviceStatusDto) {
        if status.battery_percent.is_none() && status.battery_level_percent.is_some() {
            status.battery_percent = status.battery_level_percent;
        } else if status.battery_level_percent.is_none() && status.battery_percent.is_some() {
            status.battery_level_percent = status.battery_percent;
        }
        if status.battery_percent.is_some() && !status.power_source.has_battery() {
            status.power_source = DevicePowerSource::Battery;
        }
        self.write_state("set_device_status").status = Some(status);
    }

    /// Updates the live [`DeviceLocationDto`] snapshot (called by mobile FFI).
    pub fn set_device_location(&self, location: DeviceLocationDto) {
        self.write_state("set_device_location").location = Some(location);
    }

    /// Replaces the synced calendar events snapshot (called by mobile FFI).
    pub fn set_calendar_events(&self, events: Vec<CalendarEventDto>) {
        self.write_state("set_calendar_events").calendar_events = events;
    }

    /// Drains all newly created calendar events so the Flutter host can flush them to `EventKit` / `CalendarContract`.
    #[must_use]
    pub fn drain_created_calendar_events(&self) -> Vec<CalendarEventDto> {
        std::mem::take(
            &mut self
                .write_state("drain_created_calendar_events")
                .created_calendar_events,
        )
    }

    /// Replaces the synced contacts snapshot (called by mobile FFI).
    pub fn set_contacts(&self, contacts: Vec<ContactEntryDto>) {
        self.write_state("set_contacts").contacts = contacts;
    }

    /// Queues a new contact creation request for native host flush and updates the in-memory contact snapshot (`P1-1`).
    ///
    /// # Errors
    /// Returns [`DeviceBridgeError::InvalidInput`] if `display_name` is empty or
    /// [`DeviceBridgeError::ExecutionFailed`] if the bridge state lock cannot be acquired.
    pub fn create_contact(
        &self,
        req: &PendingContactCreate,
    ) -> Result<ContactEntryDto, DeviceBridgeError> {
        let display_name = req.display_name.trim();
        if display_name.is_empty() {
            return Err(DeviceBridgeError::InvalidInput {
                reason: "contacts_create display_name must not be empty".to_owned(),
            });
        }
        let phone = Self::trim_non_empty(req.phone.as_deref());
        let email = Self::trim_non_empty(req.email.as_deref());
        let organization = Self::trim_non_empty(req.organization.as_deref());
        let note = Self::trim_non_empty(req.note.as_deref());
        let mut guard = self
            .state
            .write()
            .map_err(|err| DeviceBridgeError::ExecutionFailed {
                capability: TOOL_NAME_CONTACTS_CREATE.to_owned(),
                reason: err.to_string(),
            })?;
        let next_idx = guard.contacts.len().saturating_add(1);
        let created = ContactEntryDto {
            contact_id: format!("cnt_created_{next_idx}"),
            display_name: display_name.to_owned(),
            emails: email.clone().into_iter().collect(),
            phones: phone.clone().into_iter().collect(),
            organization: organization.clone(),
            birthday: None,
        };
        guard.contacts.push(created.clone());
        guard.created_contacts.push(PendingContactCreate {
            display_name: display_name.to_owned(),
            phone,
            email,
            organization,
            note,
        });
        drop(guard);
        Ok(created)
    }

    /// Drains all newly created contacts queued by `contacts_create` for host OS flush (`P1-1`).
    #[must_use]
    pub fn drain_created_contacts(&self) -> Vec<PendingContactCreate> {
        std::mem::take(&mut self.write_state("drain_created_contacts").created_contacts)
    }

    /// Updates the synced health summary snapshot (called by mobile FFI).
    pub fn set_health_summary(&self, summary: HealthSummaryDto) {
        self.write_state("set_health_summary").health_summary = Some(summary);
    }

    /// Records a hardware NPU/ANE OCR result in the bridge cache (called by mobile/desktop FFI).
    pub fn set_ocr_result(&self, path_or_uri: String, result: OcrExtractionResult) {
        self.write_state("set_ocr_result")
            .ocr_cache
            .insert(path_or_uri, result);
    }

    /// Returns `true` when newly created calendar events, contacts, or external intents are queued for host OS execution.
    #[must_use]
    pub fn has_pending_side_effects(&self) -> bool {
        let g = self.read_state("has_pending_side_effects");
        !g.created_calendar_events.is_empty()
            || !g.created_contacts.is_empty()
            || !g.launched_intents.is_empty()
    }

    /// Drains all external intents queued by [`HostDeviceBridge::launch_external_intent`].
    #[must_use]
    pub fn drain_launched_intents(&self) -> Vec<ExternalIntentSpec> {
        std::mem::take(&mut self.write_state("drain_launched_intents").launched_intents)
    }

    fn probe_host_timezone() -> String {
        if let Some(tz_os) = std::env::var_os("TZ") {
            let tz = tz_os.to_string_lossy();
            if !tz.trim().is_empty() {
                return tz.trim().to_owned();
            }
        }
        match std::fs::read_to_string("/etc/timezone") {
            Ok(raw) if !raw.trim().is_empty() => return raw.trim().to_owned(),
            Ok(_) => {}
            Err(err) => {
                tracing::trace!(error = %err, "Host /etc/timezone unavailable; defaulting to UTC");
            }
        }
        "UTC".to_owned()
    }

    /// Probes real OS battery, thermal, process RSS, disk space, and available RAM telemetry when no mobile snapshot override is set.
    fn probe_os_device_status() -> DeviceStatusDto {
        Self::probe_os_device_status_from_sysfs(std::path::Path::new(SYSFS_POWER_SUPPLY_PATH))
    }

    /// Probes live host telemetry reading power-supply attributes from `power_supply_dir` (`L179.B`).
    ///
    /// Returns `battery_percent = None` with [`DevicePowerSource::AcMains`] or
    /// [`DevicePowerSource::NoBattery`] whenever no `BAT*` system battery exists instead of
    /// fabricating nominal desktop percentages.
    #[must_use]
    pub fn probe_os_device_status_from_sysfs(
        power_supply_dir: &std::path::Path,
    ) -> DeviceStatusDto {
        let available_ram_bytes = flm_common::sys_mem::probe_host_memory().map_or(
            crate::tools::device::DEFAULT_BASELINE_AVAILABLE_RAM_BYTES,
            |m| m.available_bytes,
        );
        let process_rss_bytes = flm_common::telemetry::probe_process_peak_rss_bytes()
            .unwrap_or(crate::tools::device::DEFAULT_BASELINE_PROCESS_RSS_BYTES);
        let (free_storage_bytes, total_storage_bytes) =
            flm_common::telemetry::probe_os_disk_space_bytes().map_or(
                (
                    crate::tools::device::DEFAULT_BASELINE_FREE_STORAGE_BYTES,
                    crate::tools::device::DEFAULT_BASELINE_TOTAL_STORAGE_BYTES,
                ),
                |d| (d.free_bytes, d.total_bytes),
            );
        let power = Self::probe_sysfs_power_supply(power_supply_dir);
        let thermal_state = Self::probe_sysfs_thermal().unwrap_or(ThermalState::Nominal);
        let mut status = DeviceStatusDto::default_nominal();
        status.battery_percent = power.battery_percent;
        status.battery_level_percent = power.battery_percent;
        status.power_source = power.power_source;
        status.is_charging = power.is_charging;
        status.charging_status = power.charging_status;
        status.battery_temperature_celsius = power.battery_temperature_celsius;
        status.battery_current_microamps = power.battery_current_microamps;
        status.thermal_state = thermal_state;
        status.process_rss_bytes = process_rss_bytes;
        status.available_ram_bytes = available_ram_bytes;
        status.free_storage_bytes = free_storage_bytes;
        status.total_storage_bytes = total_storage_bytes;
        status.is_low_power_mode = false;
        status.is_battery_saver = false;
        status
    }

    fn read_sysfs_trimmed(path: &std::path::Path) -> Option<String> {
        match std::fs::read_to_string(path) {
            Ok(raw) => Some(raw.trim().to_owned()),
            Err(err) => {
                tracing::trace!(path = %path.display(), error = %err, "sysfs attribute absent");
                None
            }
        }
    }

    fn read_sysfs_parsed<T>(path: &std::path::Path, label: &str) -> Option<T>
    where
        T: std::str::FromStr,
        T::Err: std::fmt::Display,
    {
        let raw = Self::read_sysfs_trimmed(path)?;
        match raw.parse::<T>() {
            Ok(val) => Some(val),
            Err(err) => {
                tracing::debug!(error = %err, label, "Failed parsing sysfs attribute");
                None
            }
        }
    }

    const fn no_battery_reading(ac_online: bool) -> SysfsPowerSupplyReading {
        SysfsPowerSupplyReading {
            battery_percent: None,
            power_source: if ac_online {
                DevicePowerSource::AcMains
            } else {
                DevicePowerSource::NoBattery
            },
            is_charging: ac_online,
            charging_status: BatteryChargingStatus::NoBattery,
            battery_temperature_celsius: None,
            battery_current_microamps: None,
        }
    }

    const fn parse_sysfs_charging_status(st: &str) -> BatteryChargingStatus {
        if st.eq_ignore_ascii_case(SYSFS_STATUS_FULL) {
            BatteryChargingStatus::Full
        } else if st.eq_ignore_ascii_case(SYSFS_STATUS_CHARGING) {
            BatteryChargingStatus::Charging
        } else if st.eq_ignore_ascii_case(SYSFS_STATUS_DISCHARGING) {
            BatteryChargingStatus::Discharging
        } else {
            BatteryChargingStatus::Unplugged
        }
    }

    fn probe_sysfs_power_supply(power_supply_dir: &std::path::Path) -> SysfsPowerSupplyReading {
        let entries = match std::fs::read_dir(power_supply_dir) {
            Ok(dir) => dir,
            Err(err) => {
                tracing::debug!(
                    path = %power_supply_dir.display(),
                    error = %err,
                    "sysfs power_supply directory unavailable; reporting no battery"
                );
                return Self::no_battery_reading(false);
            }
        };
        let mut capacity: Option<u8> = None;
        let mut bat_status: Option<BatteryChargingStatus> = None;
        let mut ac_online = false;
        let mut temp_celsius: Option<f32> = None;
        let mut current_ua: Option<i64> = None;
        for entry_res in entries {
            let entry = match entry_res {
                Ok(e) => e,
                Err(err) => {
                    tracing::debug!(error = %err, "Failed reading power_supply entry");
                    continue;
                }
            };
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            let path = entry.path();
            let is_peripheral_battery = Self::read_sysfs_trimmed(&path.join(SYSFS_SCOPE_FILE))
                .is_some_and(|scope| scope.eq_ignore_ascii_case(SYSFS_SCOPE_DEVICE));
            let is_android_primary_battery = name_str.eq_ignore_ascii_case("battery")
                && Self::read_sysfs_trimmed(&path.join(SYSFS_TYPE_FILE))
                    .is_some_and(|t| t.eq_ignore_ascii_case("Battery"));
            if (name_str.starts_with(SYSFS_BAT_PREFIX) || is_android_primary_battery)
                && !is_peripheral_battery
            {
                if let Some(p) =
                    Self::read_sysfs_parsed::<u8>(&path.join(SYSFS_CAPACITY_FILE), "capacity")
                {
                    capacity = Some(p.min(MAX_BATTERY_CAPACITY_PERCENT));
                }
                if let Some(st) = Self::read_sysfs_trimmed(&path.join(SYSFS_STATUS_FILE)) {
                    bat_status = Some(Self::parse_sysfs_charging_status(&st));
                }
                if let Some(t) = Self::read_sysfs_parsed::<i16>(&path.join(SYSFS_TEMP_FILE), "temp")
                {
                    temp_celsius = Some(f32::from(t) / SYSFS_DECI_CELSIUS_DIVISOR);
                }
                if let Some(c) =
                    Self::read_sysfs_parsed::<i64>(&path.join(SYSFS_CURRENT_NOW_FILE), "current")
                {
                    current_ua = Some(c);
                }
            } else {
                let is_mains = name_str.starts_with(SYSFS_AC_PREFIX)
                    || name_str.starts_with(SYSFS_ADP_PREFIX)
                    || Self::read_sysfs_trimmed(&path.join(SYSFS_TYPE_FILE))
                        .is_some_and(|t| t.eq_ignore_ascii_case(SYSFS_TYPE_MAINS));
                if is_mains
                    && Self::read_sysfs_trimmed(&path.join(SYSFS_ONLINE_FILE))
                        .is_some_and(|online| online == SYSFS_ONLINE_ACTIVE)
                {
                    ac_online = true;
                }
            }
        }
        let Some(pct) = capacity else {
            return Self::no_battery_reading(ac_online);
        };
        let is_charging = match bat_status {
            Some(BatteryChargingStatus::Charging | BatteryChargingStatus::Full) => true,
            Some(BatteryChargingStatus::Discharging) => false,
            Some(BatteryChargingStatus::Unplugged | BatteryChargingStatus::NoBattery) | None => {
                ac_online
            }
        };
        let charging_status = if is_charging {
            if pct >= MAX_BATTERY_CAPACITY_PERCENT
                || bat_status == Some(BatteryChargingStatus::Full)
            {
                BatteryChargingStatus::Full
            } else {
                BatteryChargingStatus::Charging
            }
        } else if bat_status == Some(BatteryChargingStatus::Unplugged) {
            BatteryChargingStatus::Unplugged
        } else {
            BatteryChargingStatus::Discharging
        };
        SysfsPowerSupplyReading {
            battery_percent: Some(pct),
            power_source: DevicePowerSource::Battery,
            is_charging,
            charging_status,
            battery_temperature_celsius: temp_celsius,
            battery_current_microamps: current_ua,
        }
    }

    fn probe_sysfs_thermal() -> Option<ThermalState> {
        if cfg!(target_os = "android") {
            return None;
        }
        let entries = match std::fs::read_dir("/sys/class/thermal") {
            Ok(dir) => dir,
            Err(err) => {
                tracing::debug!(error = %err, "Failed reading /sys/class/thermal");
                return None;
            }
        };
        let mut max_mc: Option<i64> = None;
        for entry_res in entries {
            let entry = match entry_res {
                Ok(e) => e,
                Err(err) => {
                    tracing::debug!(error = %err, "Failed reading /sys/class/thermal entry");
                    continue;
                }
            };
            if entry
                .file_name()
                .to_string_lossy()
                .starts_with("thermal_zone")
                && let Some(raw) = Self::read_sysfs_trimmed(&entry.path().join("temp"))
            {
                match raw.parse::<i64>() {
                    Ok(val) => max_mc = Some(max_mc.map_or(val, |prev| prev.max(val))),
                    Err(err) => {
                        tracing::trace!(error = %err, "Failed parsing thermal_zone temp");
                    }
                }
            }
        }
        max_mc.map(|mc| match mc {
            90_000.. => ThermalState::Critical,
            78_000.. => ThermalState::Serious,
            60_000.. => ThermalState::Fair,
            _ => ThermalState::Nominal,
        })
    }

    fn env_trimmed(key: &str) -> Option<String> {
        match std::env::var(key) {
            Ok(s) => Self::trim_non_empty(Some(&s)),
            Err(err) => {
                tracing::trace!(error = %err, key, "env var not set");
                None
            }
        }
    }

    fn env_f64(key: &str) -> Option<f64> {
        let s = Self::env_trimmed(key)?;
        match s.parse::<f64>() {
            Ok(v) => Some(v),
            Err(err) => {
                tracing::trace!(error = %err, key, "invalid float env var");
                None
            }
        }
    }

    /// Returns the current device geographic location from cached state or platform environment.
    ///
    /// # Errors
    /// Returns [`DeviceBridgeError`] if location state cannot be read or no valid coordinates are available.
    pub fn current_location(&self) -> Result<DeviceLocationDto, DeviceBridgeError> {
        let cached_location = self
            .state
            .read()
            .map_err(|err| DeviceBridgeError::ExecutionFailed {
                capability: TOOL_NAME_DEVICE_LOCATION.to_owned(),
                reason: err.to_string(),
            })?
            .location
            .clone();
        if let Some(loc) = cached_location {
            return Ok(loc);
        }

        let (lat_str, lon_str) = match (
            Self::env_trimmed("FLM_DEVICE_LATITUDE"),
            Self::env_trimmed("FLM_DEVICE_LONGITUDE"),
        ) {
            (Some(lat), Some(lon)) => (lat, lon),
            (None, None) => {
                return Err(DeviceBridgeError::Unavailable {
                    capability: TOOL_NAME_DEVICE_LOCATION.to_owned(),
                    reason: "Host GPS/location sensor unavailable: no native location provider attached and FLM_DEVICE_LATITUDE/FLM_DEVICE_LONGITUDE not configured".to_owned(),
                });
            }
            _ => {
                return Err(DeviceBridgeError::InvalidInput {
                    reason: "Both FLM_DEVICE_LATITUDE and FLM_DEVICE_LONGITUDE must be configured together".to_owned(),
                });
            }
        };

        let latitude_deg = Self::parse_env_metric::<f64>(Some(lat_str), "FLM_DEVICE_LATITUDE")?
            .ok_or_else(|| DeviceBridgeError::InvalidInput {
                reason: "missing FLM_DEVICE_LATITUDE".to_owned(),
            })?;
        let longitude_deg = Self::parse_env_metric::<f64>(Some(lon_str), "FLM_DEVICE_LONGITUDE")?
            .ok_or_else(|| DeviceBridgeError::InvalidInput {
            reason: "missing FLM_DEVICE_LONGITUDE".to_owned(),
        })?;
        if !latitude_deg.is_finite() || !(-90.0..=90.0).contains(&latitude_deg) {
            return Err(DeviceBridgeError::InvalidInput {
                reason: format!("FLM_DEVICE_LATITUDE out of range [-90, 90]: {latitude_deg}"),
            });
        }
        if !longitude_deg.is_finite() || !(-180.0..=180.0).contains(&longitude_deg) {
            return Err(DeviceBridgeError::InvalidInput {
                reason: format!("FLM_DEVICE_LONGITUDE out of range [-180, 180]: {longitude_deg}"),
            });
        }

        let motion_state = match Self::env_trimmed("FLM_DEVICE_MOTION_STATE")
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("walking") => MotionActivityState::Walking,
            Some("running") => MotionActivityState::Running,
            Some("driving") => MotionActivityState::Driving,
            Some("cycling") => MotionActivityState::Cycling,
            Some("unknown") => MotionActivityState::Unknown,
            _ => MotionActivityState::Stationary,
        };

        Ok(DeviceLocationDto {
            latitude_deg,
            longitude_deg,
            altitude_m: Self::env_f64("FLM_DEVICE_ALTITUDE_M").filter(|v| v.is_finite()),
            accuracy_m: Self::env_f64("FLM_DEVICE_ACCURACY_M")
                .filter(|v| v.is_finite() && *v >= 0.0)
                .or(Some(50.0)),
            street_address: Self::env_trimmed("FLM_DEVICE_STREET_ADDRESS"),
            city: Self::env_trimmed("FLM_DEVICE_CITY"),
            postal_code: Self::env_trimmed("FLM_DEVICE_POSTAL_CODE"),
            country: Self::env_trimmed("FLM_DEVICE_COUNTRY"),
            timezone: Some(Self::probe_host_timezone()),
            motion_state,
            headphones_connected: false,
        })
    }

    /// Extracts OCR text from a cached hardware NPU/ANE result or embedded image metadata (`PNG tEXt`/`iTXt`, `JPEG COM`, `SVG <text>`).
    ///
    /// Rejects raw binary image bytes without embedded text metadata when no native OCR engine is attached.
    ///
    /// # Errors
    /// Returns [`DeviceBridgeError::Unavailable`] when the file is missing or contains binary image data
    /// without embedded text metadata and no native OCR provider is attached.
    pub fn perform_ocr(
        &self,
        image_source: &ImageSourceSpec,
    ) -> Result<OcrExtractionResult, DeviceBridgeError> {
        let (cached_ocr, allowed_roots) = {
            let guard = self.read_state("perform_ocr");
            (
                guard.ocr_cache.get(&image_source.path_or_uri).cloned(),
                guard.allowed_ocr_roots.clone(),
            )
        };
        if let Some(cached) = cached_ocr {
            return Ok(cached);
        }
        crate::tools::device_ocr_parser::perform_ocr_on_file_within_roots(
            &image_source.path_or_uri,
            &allowed_roots,
        )
    }

    /// Configures allowed sandbox root directories confining local `perform_ocr` file reads.
    pub fn set_allowed_ocr_roots(&self, roots: Vec<std::path::PathBuf>) {
        self.write_state("set_allowed_ocr_roots").allowed_ocr_roots = roots;
    }

    /// Validates an [`ExternalIntentSpec`] against the per-kind URI scheme allowlist and
    /// `com.ferrislm.app` self-package denylist (`P0-5`).
    ///
    /// # Errors
    /// Returns [`DeviceBridgeError::InvalidInput`] when the URI is disallowed or malformed.
    pub fn validate_external_intent(
        intent: &ExternalIntentSpec,
    ) -> Result<String, DeviceBridgeError> {
        crate::tools::device_tools::validate_external_intent(intent)
    }

    fn parse_env_metric<T>(raw: Option<String>, name: &str) -> Result<Option<T>, DeviceBridgeError>
    where
        T: std::str::FromStr,
        T::Err: std::fmt::Display,
    {
        raw.map(|val| {
            val.trim()
                .parse::<T>()
                .map_err(|err| DeviceBridgeError::InvalidInput {
                    reason: format!("invalid {name} '{val}': {err}"),
                })
        })
        .transpose()
    }

    /// Queries aggregated health metrics from FFI state or `FLM_HEALTH_*` environment telemetry.
    ///
    /// # Errors
    /// Returns [`DeviceBridgeError::Unavailable`] when no `HealthKit` / Health Connect provider or
    /// `FLM_HEALTH_*` telemetry is configured on this host.
    pub fn query_health_summary(
        &self,
        _req: &HealthQueryRequest,
    ) -> Result<HealthSummaryDto, DeviceBridgeError> {
        let guard = self
            .state
            .read()
            .map_err(|err| DeviceBridgeError::ExecutionFailed {
                capability: TOOL_NAME_HEALTH_SUMMARY.to_owned(),
                reason: err.to_string(),
            })?;
        if let Some(summary) = guard.health_summary.clone() {
            return Ok(summary);
        }
        drop(guard);

        let steps_env = Self::env_trimmed("FLM_HEALTH_TOTAL_STEPS");
        let sleep_env = Self::env_trimmed("FLM_HEALTH_AVERAGE_SLEEP_HOURS");
        let hr_env = Self::env_trimmed("FLM_HEALTH_RESTING_HEART_RATE_BPM");
        let workouts_env = Self::env_trimmed("FLM_HEALTH_WORKOUT_SESSIONS");

        if steps_env.is_none() && sleep_env.is_none() && hr_env.is_none() && workouts_env.is_none()
        {
            return Err(DeviceBridgeError::Unavailable {
                capability: TOOL_NAME_HEALTH_SUMMARY.to_owned(),
                reason: "HealthKit / Health Connect provider is not attached on this host"
                    .to_owned(),
            });
        }

        let total_steps = Self::parse_env_metric::<u64>(steps_env, "FLM_HEALTH_TOTAL_STEPS")?
            .unwrap_or_else(|| {
                tracing::trace!("FLM_HEALTH_TOTAL_STEPS unset; reporting 0");
                0
            });
        let average_sleep_hours =
            Self::parse_env_metric::<f32>(sleep_env, "FLM_HEALTH_AVERAGE_SLEEP_HOURS")?
                .unwrap_or_else(|| {
                    tracing::trace!("FLM_HEALTH_AVERAGE_SLEEP_HOURS unset; reporting 0.0");
                    0.0
                });
        let resting_heart_rate_bpm =
            Self::parse_env_metric::<u16>(hr_env, "FLM_HEALTH_RESTING_HEART_RATE_BPM")?;
        let workout_sessions =
            Self::parse_env_metric::<usize>(workouts_env, "FLM_HEALTH_WORKOUT_SESSIONS")?
                .unwrap_or_else(|| {
                    tracing::trace!("FLM_HEALTH_WORKOUT_SESSIONS unset; reporting 0");
                    0
                });

        Ok(HealthSummaryDto {
            total_steps,
            average_sleep_hours,
            resting_heart_rate_bpm,
            workout_sessions,
        })
    }
}

const fn days_in_month(year: i32, month: u32) -> u32 {
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => 0,
    }
}

fn days_from_civil(year: i32, month: u32, day: u32) -> i64 {
    let y = i64::from(year) - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = i64::from(month);
    let doy = (153 * if m > 2 { m - 3 } else { m + 9 } + 2).div_euclid(5) + i64::from(day) - 1;
    let doe = yoe * 365 + yoe.div_euclid(4) - yoe.div_euclid(100) + doy;
    era * DAYS_PER_400_YEAR_ERA + doe - CIVIL_EPOCH_DAY_OFFSET
}

fn parse_ascii_u32(raw: &str) -> Option<u32> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    match raw.parse::<u32>() {
        Ok(v) => Some(v),
        Err(err) => {
            tracing::trace!(error = %err, raw, "failed parsing calendar timestamp integer");
            None
        }
    }
}

fn parse_tz_offset_secs(tail: &str) -> Option<i64> {
    if tail.is_empty() || tail.eq_ignore_ascii_case("z") {
        return Some(0);
    }
    let (sign, digits) = match tail.as_bytes().first().copied()? {
        b'+' => (1_i64, tail.get(1..)?),
        b'-' => (-1_i64, tail.get(1..)?),
        _ => return None,
    };
    let (h_str, m_str) = if digits.len() == 5 && digits.as_bytes().get(2) == Some(&b':') {
        (digits.get(..2)?, digits.get(3..5)?)
    } else if digits.len() == 4 {
        (digits.get(..2)?, digits.get(2..4)?)
    } else {
        return None;
    };
    let (tz_h, tz_m) = (parse_ascii_u32(h_str)?, parse_ascii_u32(m_str)?);
    (tz_h <= 23 && tz_m <= 59)
        .then(|| sign * (i64::from(tz_h) * SECS_PER_HOUR_I64 + i64::from(tz_m) * SECS_PER_MIN_I64))
}

fn parse_iso8601_epoch_millis(raw: &str, is_range_end: bool) -> Option<i64> {
    let trimmed = raw.trim();
    let date_str = trimmed.get(..10)?;
    if date_str.as_bytes().get(4) != Some(&b'-') || date_str.as_bytes().get(7) != Some(&b'-') {
        return None;
    }
    let year = match i32::try_from(parse_ascii_u32(date_str.get(..4)?)?) {
        Ok(y) => y,
        Err(err) => {
            tracing::trace!(error = %err, raw, "calendar timestamp year out of i32 range");
            return None;
        }
    };
    let (month, day) = (
        parse_ascii_u32(date_str.get(5..7)?)?,
        parse_ascii_u32(date_str.get(8..10)?)?,
    );
    if !(1..=12).contains(&month) || day == 0 || day > days_in_month(year, month) {
        return None;
    }
    let days = days_from_civil(year, month, day);
    let rest = trimmed.get(10..)?;
    if rest.is_empty() {
        return days
            .checked_mul(SECS_PER_DAY_I64)?
            .checked_mul(MILLIS_PER_SEC)?
            .checked_add(if is_range_end { END_OF_DAY_MILLIS } else { 0 });
    }
    if !matches!(rest.as_bytes().first(), Some(b'T' | b't' | b' ')) {
        return None;
    }
    let time_and_tz = rest.get(1..)?;
    let hms = time_and_tz.get(..8)?;
    if hms.as_bytes().get(2) != Some(&b':') || hms.as_bytes().get(5) != Some(&b':') {
        return None;
    }
    let (hour, minute, second_raw) = (
        parse_ascii_u32(hms.get(..2)?)?,
        parse_ascii_u32(hms.get(3..5)?)?,
        parse_ascii_u32(hms.get(6..8)?)?,
    );
    if hour > 23 || minute > 59 || second_raw > 60 {
        return None;
    }
    let mut tail = time_and_tz.get(8..)?;
    let mut millis = 0_i64;
    if let Some(after_dot) = tail.strip_prefix('.') {
        let frac_len = after_dot.bytes().take_while(u8::is_ascii_digit).count();
        if frac_len == 0 {
            return None;
        }
        let mut scale = 100_i64;
        for byte in after_dot.get(..frac_len)?.bytes().take(3) {
            millis += i64::from(byte - b'0') * scale;
            scale /= 10;
        }
        tail = after_dot.get(frac_len..)?;
    }
    let day_secs = i64::from(hour) * SECS_PER_HOUR_I64
        + i64::from(minute) * SECS_PER_MIN_I64
        + i64::from(second_raw.min(59));
    days.checked_mul(SECS_PER_DAY_I64)?
        .checked_add(day_secs)?
        .checked_sub(parse_tz_offset_secs(tail)?)?
        .checked_mul(MILLIS_PER_SEC)?
        .checked_add(millis)
}

fn opt_contains_ci(value: Option<&str>, needle_lower: &str) -> bool {
    value.is_some_and(|v| v.to_ascii_lowercase().contains(needle_lower))
}

fn calendar_event_matches_query(
    ev: &CalendarEventDto,
    req: &CalendarQueryRequest,
    req_window: (Option<i64>, Option<i64>),
    search_needle: Option<&str>,
    cal_needle: Option<&str>,
) -> bool {
    let overlaps = if let (Some(es), Some(ee), Some(rs), Some(re)) = (
        parse_iso8601_epoch_millis(&ev.start_time_iso, false),
        parse_iso8601_epoch_millis(&ev.end_time_iso, true),
        req_window.0,
        req_window.1,
    ) {
        ee >= rs && es <= re
    } else {
        tracing::debug!(
            event_id = %ev.event_id,
            "non-ISO calendar timestamp; falling back to lexicographical comparison"
        );
        ev.end_time_iso >= req.start_time_iso && ev.start_time_iso <= req.end_time_iso
    };
    if !overlaps {
        return false;
    }
    let matches_search = search_needle.is_none_or(|needle| {
        ev.title.to_ascii_lowercase().contains(needle)
            || opt_contains_ci(ev.location.as_deref(), needle)
            || opt_contains_ci(ev.notes.as_deref(), needle)
            || ev
                .attendees
                .iter()
                .any(|att| att.to_ascii_lowercase().contains(needle))
    });
    let matches_cal = cal_needle.is_none_or(|cal| {
        ev.event_id.to_ascii_lowercase().contains(cal)
            || ev.title.to_ascii_lowercase().contains(cal)
            || opt_contains_ci(ev.location.as_deref(), cal)
            || opt_contains_ci(ev.notes.as_deref(), cal)
    });
    matches_search && matches_cal
}

impl HostDeviceBridge for SystemHostDeviceBridge {
    fn query_calendar(
        &self,
        req: &CalendarQueryRequest,
    ) -> Result<Vec<CalendarEventDto>, DeviceBridgeError> {
        let guard = self
            .state
            .read()
            .map_err(|err| DeviceBridgeError::ExecutionFailed {
                capability: TOOL_NAME_CALENDAR_QUERY.to_owned(),
                reason: err.to_string(),
            })?;
        let max_items = req
            .limit
            .unwrap_or(DEFAULT_CALENDAR_QUERY_LIMIT)
            .clamp(1, MAX_CALENDAR_QUERY_LIMIT);
        let req_window = (
            parse_iso8601_epoch_millis(&req.start_time_iso, false),
            parse_iso8601_epoch_millis(&req.end_time_iso, true),
        );
        let search_needle =
            Self::trim_non_empty(req.search_query.as_deref()).map(|s| s.to_ascii_lowercase());
        let cal_needle =
            Self::trim_non_empty(req.calendar_name.as_deref()).map(|s| s.to_ascii_lowercase());
        let filtered = guard
            .calendar_events
            .iter()
            .filter(|ev| {
                calendar_event_matches_query(
                    ev,
                    req,
                    req_window,
                    search_needle.as_deref(),
                    cal_needle.as_deref(),
                )
            })
            .take(max_items)
            .cloned()
            .collect();
        drop(guard);
        Ok(filtered)
    }

    fn create_calendar_event(
        &self,
        req: &CreateCalendarEventRequest,
    ) -> Result<CalendarEventDto, DeviceBridgeError> {
        let mut guard = self
            .state
            .write()
            .map_err(|err| DeviceBridgeError::ExecutionFailed {
                capability: TOOL_NAME_CALENDAR_CREATE.to_owned(),
                reason: err.to_string(),
            })?;
        let next_idx = guard.calendar_events.len().saturating_add(1);
        let created = CalendarEventDto {
            event_id: format!("cal_ev_{next_idx}"),
            title: req.title.clone(),
            start_time_iso: req.start_time_iso.clone(),
            end_time_iso: req.end_time_iso.clone(),
            location: req.location.clone(),
            attendees: req.attendees.clone(),
            notes: req.notes.clone(),
        };
        guard.calendar_events.push(created.clone());
        guard.created_calendar_events.push(created.clone());
        drop(guard);
        Ok(created)
    }

    fn search_contacts(
        &self,
        req: &ContactsSearchRequest,
    ) -> Result<Vec<ContactEntryDto>, DeviceBridgeError> {
        let guard = self
            .state
            .read()
            .map_err(|err| DeviceBridgeError::ExecutionFailed {
                capability: TOOL_NAME_CONTACTS_SEARCH.to_owned(),
                reason: err.to_string(),
            })?;
        let needle = req.query.trim().to_ascii_lowercase();
        let org_needle =
            Self::trim_non_empty(req.organization.as_deref()).map(|s| s.to_ascii_lowercase());
        let max_items = req
            .limit
            .unwrap_or(DEFAULT_CONTACTS_SEARCH_LIMIT)
            .clamp(1, MAX_CONTACTS_SEARCH_LIMIT);
        let matched = guard
            .contacts
            .iter()
            .filter(|c| {
                let matches_query = needle.is_empty()
                    || c.display_name.to_ascii_lowercase().contains(&needle)
                    || c.emails
                        .iter()
                        .any(|e| e.to_ascii_lowercase().contains(&needle))
                    || c.phones
                        .iter()
                        .any(|p| p.to_ascii_lowercase().contains(&needle))
                    || opt_contains_ci(c.organization.as_deref(), &needle);
                let matches_org = org_needle
                    .as_deref()
                    .is_none_or(|org| opt_contains_ci(c.organization.as_deref(), org));
                matches_query && matches_org
            })
            .take(max_items)
            .cloned()
            .collect();
        drop(guard);
        Ok(matched)
    }

    fn create_contact(
        &self,
        req: &PendingContactCreate,
    ) -> Result<ContactEntryDto, DeviceBridgeError> {
        Self::create_contact(self, req)
    }

    fn query_location_and_motion(
        &self,
        _include_reverse_geocode: bool,
    ) -> Result<DeviceLocationDto, DeviceBridgeError> {
        self.current_location()
    }

    fn extract_ocr_text(
        &self,
        image_source: &ImageSourceSpec,
    ) -> Result<OcrExtractionResult, DeviceBridgeError> {
        self.perform_ocr(image_source)
    }

    fn probe_device_info(&self) -> Result<DeviceInfoDto, DeviceBridgeError> {
        Ok(self
            .read_state("probe_device_info")
            .device_info
            .clone()
            .unwrap_or_else(DeviceInfoDto::default_desktop))
    }

    fn probe_device_status(&self) -> Result<DeviceStatusDto, DeviceBridgeError> {
        Ok(self
            .read_state("probe_device_status")
            .status
            .clone()
            .unwrap_or_else(Self::probe_os_device_status))
    }

    fn launch_external_intent(
        &self,
        intent: &ExternalIntentSpec,
    ) -> Result<IntentExecutionResult, DeviceBridgeError> {
        let scheme = Self::validate_external_intent(intent)?;
        tracing::trace!(%scheme, "validated external intent uri scheme");

        if std::env::var("FLM_ENABLE_OS_INTENT_LAUNCH").as_deref() == Ok("1") {
            let uri = intent.target_uri.trim();
            if cfg!(target_os = "windows")
                && uri.chars().any(|c| {
                    matches!(
                        c,
                        '&' | '|' | '^' | '%' | '<' | '>' | '"' | '\'' | '`' | ';' | '(' | ')'
                    )
                })
            {
                return Err(DeviceBridgeError::ExecutionFailed {
                    capability: crate::tools::device::TOOL_NAME_EXTERNAL_INTENT.to_owned(),
                    reason: format!(
                        "refusing external intent URI with shell metacharacters: '{uri}'"
                    ),
                });
            }
            let status_res = if cfg!(target_os = "macos") {
                std::process::Command::new("open").arg(uri).status()
            } else if cfg!(target_os = "windows") {
                std::process::Command::new("cmd")
                    .args(["/C", "start", "", uri])
                    .status()
            } else {
                std::process::Command::new("xdg-open").arg(uri).status()
            };
            match status_res {
                Ok(status) if status.success() => {}
                Ok(status) => {
                    return Err(DeviceBridgeError::ExecutionFailed {
                        capability: crate::tools::device::TOOL_NAME_EXTERNAL_INTENT.to_owned(),
                        reason: format!(
                            "platform intent opener exited with status {status} for '{uri}'"
                        ),
                    });
                }
                Err(err) => {
                    return Err(DeviceBridgeError::ExecutionFailed {
                        capability: crate::tools::device::TOOL_NAME_EXTERNAL_INTENT.to_owned(),
                        reason: format!(
                            "failed spawning platform intent opener for '{uri}': {err}"
                        ),
                    });
                }
            }
        }

        self.write_state("launch_external_intent")
            .launched_intents
            .push(intent.clone());

        Ok(IntentExecutionResult {
            intent_id: None,
            launched: true,
            resolved_handler: intent.target_uri.clone(),
            requires_user_confirmation: false,
        })
    }

    fn query_health_summary(
        &self,
        req: &HealthQueryRequest,
    ) -> Result<HealthSummaryDto, DeviceBridgeError> {
        Self::query_health_summary(self, req)
    }
}
