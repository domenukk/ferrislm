#![forbid(unsafe_code)]
//! `flm device info|status` CLI surface backed by `DesktopCliDeviceBridge` (`L73.B.1`, `L73.G.2`).

use clap::{Args, Subcommand};
use flm_agent::HostDeviceBridge;
use flm_common::{Error, Result};

use super::DesktopCliDeviceBridge;

const BYTES_PER_GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;

/// CLI arguments for `flm device` (`L73.G.2`).
#[derive(Args, Debug, Clone, Default)]
pub struct DeviceCliArgs {
    /// Optional device subcommand (`info` or `status`; defaults to showing both when omitted).
    #[command(subcommand)]
    pub command: Option<DeviceSubcommand>,
}

/// Subcommands for `flm device` (`L73.G.2`).
#[derive(Subcommand, Debug, Clone)]
pub enum DeviceSubcommand {
    /// Display static hardware/OS/accelerator capabilities (`HostDeviceBridge::device_info`).
    Info,
    /// Display live battery, thermal, RAM, and network status (`HostDeviceBridge::device_status`).
    Status,
}

fn format_gib(bytes: u64) -> String {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = bytes.to_le_bytes();
    let bytes_f64 = f64::from(u32::from_le_bytes([b4, b5, b6, b7])) * 4_294_967_296.0
        + f64::from(u32::from_le_bytes([b0, b1, b2, b3]));
    let gib = bytes_f64 / BYTES_PER_GIB_F64;
    format!("{gib:.2} GiB ({bytes} bytes)")
}

/// Executes `flm device info|status` against any [`HostDeviceBridge`] (`L73.G.2`).
///
/// # Errors
/// Returns an error if querying the device bridge or serializing JSON fails.
pub fn execute_device_command(
    bridge: &dyn HostDeviceBridge,
    command: &DeviceSubcommand,
    json_output: bool,
) -> Result<String> {
    match command {
        DeviceSubcommand::Info => {
            let info = bridge.probe_device_info().map_err(|e| {
                Error::Io(std::io::Error::other(format!("device_info failed: {e}")))
            })?;
            if json_output {
                serde_json::to_string_pretty(&info).map_err(Error::Json)
            } else {
                Ok(format!(
                    "OS: {} ({})\nCPU Cores: {}\nTotal RAM: {}\nAccelerator: {}",
                    info.os_family,
                    info.cpu_architecture,
                    info.cpu_cores,
                    format_gib(info.total_ram_bytes),
                    info.gpu_npu_adapter.as_deref().unwrap_or("CPU (host)")
                ))
            }
        }
        DeviceSubcommand::Status => match bridge.probe_device_status() {
            Ok(status) => {
                if json_output {
                    serde_json::to_string_pretty(&status).map_err(Error::Json)
                } else {
                    let power_line = match status.battery_percent {
                        Some(pct) => {
                            format!("Battery: {pct}% (charging={})", status.is_charging)
                        }
                        None => format!(
                            "Power: AC / Desktop Host (source={})",
                            status.power_source.as_str()
                        ),
                    };
                    Ok(format!(
                        "{power_line}\nThermal: {}\nAvailable RAM: {}\nNetwork: {:?} (metered={})",
                        status.thermal_state,
                        format_gib(status.available_ram_bytes),
                        status.network_connectivity,
                        status.is_metered
                    ))
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "Hardware battery/thermal sysfs unavailable on desktop host; probing OS memory directly");
                let avail_bytes =
                    flm_common::sys_mem::probe_host_memory().map_or(0, |m| m.available_bytes);
                let mut status = flm_agent::DeviceStatusDto::default_nominal();
                status.available_ram_bytes = avail_bytes;
                if json_output {
                    serde_json::to_string_pretty(&status).map_err(Error::Json)
                } else {
                    Ok(format!(
                        "Power: AC / Desktop Host (no battery sensor)\nThermal: {}\nAvailable RAM: {}\nNetwork: {:?} (metered={})",
                        status.thermal_state,
                        format_gib(status.available_ram_bytes),
                        status.network_connectivity,
                        status.is_metered
                    ))
                }
            }
        },
    }
}

/// Entrypoint invoked by `flm device` (`L73.G.2`).
///
/// # Errors
/// Returns an error if `execute_device_command` fails.
pub fn run_device_cmd(args: &DeviceCliArgs, json_output: bool) -> Result<()> {
    let bridge = DesktopCliDeviceBridge::new();
    if let Some(sub) = &args.command {
        let rendered = execute_device_command(&bridge, sub, json_output)?;
        if json_output || !crate::output::is_quiet() {
            crate::output::write_stdout_line(format_args!("{rendered}"));
        }
    } else {
        let info_str = execute_device_command(&bridge, &DeviceSubcommand::Info, json_output)?;
        let status_str = execute_device_command(&bridge, &DeviceSubcommand::Status, json_output)?;
        if json_output {
            let info_val: serde_json::Value =
                serde_json::from_str(&info_str).map_err(Error::Json)?;
            let status_val: serde_json::Value =
                serde_json::from_str(&status_str).map_err(Error::Json)?;
            let mut merged = match info_val.clone() {
                serde_json::Value::Object(map) => map,
                _ => serde_json::Map::new(),
            };
            merged.insert("info".to_owned(), info_val);
            merged.insert("status".to_owned(), status_val);
            let out = serde_json::to_string_pretty(&serde_json::Value::Object(merged))
                .map_err(Error::Json)?;
            crate::output::write_stdout_line(format_args!("{out}"));
        } else if !crate::output::is_quiet() {
            crate::output::write_stdout_line(format_args!("{info_str}\n{status_str}"));
        }
    }
    Ok(())
}
