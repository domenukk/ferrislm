//! Battery status tool querying hardware power source and charge levels.

#[cfg(any(target_os = "linux", target_os = "android"))]
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
};

/// Strongly typed battery information result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatteryResult {
    /// Whether battery hardware is available.
    pub available: bool,
    /// Optional device hardware name (e.g. "BAT0").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    /// Charge level percentage (0-100), or None.
    pub level_percent: Option<u32>,
    /// Whether device is actively charging, or None if unknown/not present.
    pub charging: Option<bool>,
    /// Hardware power status description string.
    pub status: String,
    /// Power source classification ("battery" or "`external_power`").
    pub power_source: String,
}

/// Built-in tool for querying device battery and power supply state.
#[derive(Debug, Clone)]
pub struct BatteryTool {
    spec: ToolSpec,
}

impl BatteryTool {
    /// Creates a new `BatteryTool` instance.
    #[must_use]
    pub fn new() -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_battery_description());

        Self { spec }
    }
}

crate::impl_rust_tool_for!(
    BatteryTool,
    llm_tool::EmptyParams,
    crate::names::TOOL_NAME_BATTERY,
    "Query device battery and power supply state.",
    crate::prompts::render_tool_battery_description
);

impl Default for BatteryTool {
    fn default() -> Self {
        Self::new()
    }
}

impl Tool for BatteryTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;

        if let Some(synced) = crate::tools::SystemHostDeviceBridge::shared().synced_device_status()
            && let Some(percent) = synced.battery_percent.or(synced.battery_level_percent)
        {
            let info = BatteryResult {
                available: true,
                device: Some("host_battery".to_owned()),
                level_percent: Some(u32::from(percent)),
                charging: Some(synced.is_charging),
                status: synced.charging_status.as_str().to_owned(),
                power_source: synced.power_source.as_str().to_owned(),
            };
            return serde_json::to_value(info).map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed serializing battery status: {err}"),
            });
        }

        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            if let Some(info) = read_linux_power_supply() {
                return serde_json::to_value(info).map_err(|err| ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed serializing battery status: {err}"),
                });
            }
        }

        // Default / fallback when no hardware battery is detected (e.g. desktop/server/VM)
        let fallback = BatteryResult {
            available: false,
            device: None,
            level_percent: None,
            charging: None,
            status: "not_present".to_owned(),
            power_source: "external_power".to_owned(),
        };
        serde_json::to_value(fallback).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing battery status: {err}"),
        })
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn read_linux_power_supply() -> Option<BatteryResult> {
    let power_supply_path = Path::new("/sys/class/power_supply");
    let entries = match std::fs::read_dir(power_supply_path) {
        Ok(entries) => entries,
        Err(err) => {
            tracing::debug!(error = %err, "No sysfs power_supply directory readable");
            return None;
        }
    };

    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::debug!(error = %err, "Failed reading power_supply directory entry");
                continue;
            }
        };
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with("BAT") || name_str.eq_ignore_ascii_case("battery") {
            let bat_dir = entry.path();
            let capacity_path = bat_dir.join("capacity");
            let status_path = bat_dir.join("status");

            let capacity = match std::fs::read_to_string(&capacity_path) {
                Ok(content) => match content.trim().parse::<u32>() {
                    Ok(cap) => Some(cap),
                    Err(parse_err) => {
                        tracing::debug!(error = %parse_err, "Failed parsing battery capacity");
                        None
                    }
                },
                Err(io_err) => {
                    tracing::debug!(error = %io_err, "Failed reading battery capacity sysfs path");
                    None
                }
            };

            let status_str = match std::fs::read_to_string(&status_path) {
                Ok(s) => s.trim().to_ascii_lowercase(),
                Err(err) => {
                    tracing::debug!(error = %err, "Failed reading battery status sysfs path");
                    "unknown".to_owned()
                }
            };

            let is_charging = match status_str.as_str() {
                "charging" => Some(true),
                "discharging" | "not charging" | "full" => Some(false),
                _ => None,
            };

            return Some(BatteryResult {
                available: true,
                device: Some(name_str.into_owned()),
                level_percent: capacity,
                charging: is_charging,
                status: status_str,
                power_source: "battery".to_owned(),
            });
        }
    }

    None
}
