//! Hardware Energy Measurements Telemetry.

use std::{
    fs,
    path::{Path, PathBuf},
};

/// Hardware energy telemetry source identifier.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum EnergySensorSource {
    /// Intel/AMD RAPL interface via sysfs interface.
    LinuxRapl,
    /// Android mobile device PMIC battery sysfs interface.
    AndroidPmicSysfs,
    /// Energy measurement unavailable on this host (VM, unsupported bare-metal).
    UnavailableOnHost {
        /// The reason why energy measurement is unavailable.
        reason: String,
    },
}

/// Telemetry metrics for hardware energy measurement.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EnergyMeasurement {
    /// Sensor source used to collect the measurements.
    pub source: EnergySensorSource,
    /// Total energy consumed during the benchmark in Joules.
    pub total_joules: Option<f64>,
    /// Energy consumed per decoded token in Joules.
    pub joules_per_token: Option<f64>,
    /// Average power draw during the benchmark in Watts.
    pub avg_watts: Option<f64>,
}

impl Default for EnergyMeasurement {
    fn default() -> Self {
        Self {
            source: EnergySensorSource::UnavailableOnHost {
                reason: "Uninitialized".to_owned(),
            },
            total_joules: None,
            joules_per_token: None,
            avg_watts: None,
        }
    }
}

/// Utility for scraping telemetry measurements during benchmark execution.
#[derive(Debug)]
pub struct EnergyMonitor {
    source: EnergySensorSource,
    sysfs_path: PathBuf,
    start_measurement: f64,
    start_time: std::time::Instant,
}

impl Default for EnergyMonitor {
    fn default() -> Self {
        Self::new()
    }
}

const RAPL_SYSFS_REL_PATH: &str = "powercap/intel-rapl:0/energy_uj";
const RAPL_SYSFS_FALLBACK_REL_PATH: &str = "powercap/intel-rapl-0/energy_uj";

impl EnergyMonitor {
    /// Intuit available energy sensors from `/sys/class` and initialize monitoring.
    #[must_use]
    pub fn new() -> Self {
        Self::new_from_sysfs_root(Path::new("/sys/class"))
    }

    /// Read energy values natively or simulate read targets inside `tempfile::tempdir`.
    #[must_use]
    pub fn new_from_sysfs_root(sysfs_root: &Path) -> Self {
        let primary_rapl_path = sysfs_root.join(RAPL_SYSFS_REL_PATH);
        let rapl_path = if primary_rapl_path.exists() {
            primary_rapl_path
        } else {
            sysfs_root.join(RAPL_SYSFS_FALLBACK_REL_PATH)
        };
        if rapl_path.exists() {
            let Ok(content) = fs::read_to_string(&rapl_path) else {
                return Self {
                    source: EnergySensorSource::UnavailableOnHost {
                        reason: "Failed reading RAPL energy_uj".to_owned(),
                    },
                    sysfs_path: PathBuf::new(),
                    start_measurement: 0.0,
                    start_time: std::time::Instant::now(),
                };
            };
            let Ok(uj_curr) = content.trim().parse::<f64>() else {
                return Self {
                    source: EnergySensorSource::UnavailableOnHost {
                        reason: "Failed parsing RAPL energy_uj".to_owned(),
                    },
                    sysfs_path: PathBuf::new(),
                    start_measurement: 0.0,
                    start_time: std::time::Instant::now(),
                };
            };
            return Self {
                source: EnergySensorSource::LinuxRapl,
                sysfs_path: rapl_path,
                start_measurement: uj_curr / 1_000_000.0,
                start_time: std::time::Instant::now(),
            };
        }

        let battery_path = sysfs_root.join("power_supply/battery");
        if battery_path.exists() {
            let power_watts = read_android_battery_watts(&battery_path);

            if let Some(pw) = power_watts {
                return Self {
                    source: EnergySensorSource::AndroidPmicSysfs,
                    sysfs_path: battery_path,
                    start_measurement: pw,
                    start_time: std::time::Instant::now(),
                };
            }
            return Self {
                source: EnergySensorSource::UnavailableOnHost {
                    reason: "Failed reading PMIC stats".to_owned(),
                },
                sysfs_path: PathBuf::new(),
                start_measurement: 0.0,
                start_time: std::time::Instant::now(),
            };
        }

        Self {
            source: EnergySensorSource::UnavailableOnHost {
                reason: "No sensors found".to_owned(),
            },
            sysfs_path: PathBuf::new(),
            start_measurement: 0.0,
            start_time: std::time::Instant::now(),
        }
    }

    /// Read the final energy state and construct the delta metric `EnergyMeasurement`.
    #[must_use]
    pub fn finish(&self, tokens: usize) -> Option<EnergyMeasurement> {
        self.finish_with_elapsed(tokens, self.start_time.elapsed())
    }

    /// Read the final energy state using a deterministic elapsed time.
    #[must_use]
    pub fn finish_with_elapsed(
        &self,
        tokens: usize,
        elapsed: std::time::Duration,
    ) -> Option<EnergyMeasurement> {
        if matches!(self.source, EnergySensorSource::UnavailableOnHost { .. }) {
            return None;
        }

        if tokens == 0 {
            return None;
        }

        let Ok(tokens_u32) = u32::try_from(tokens) else {
            return None;
        };
        let elapsed_secs = elapsed.as_secs_f64().max(1e-6);

        match &self.source {
            EnergySensorSource::LinuxRapl => {
                let content = match fs::read_to_string(&self.sysfs_path) {
                    Ok(v) => v,
                    Err(e) => {
                        tracing::debug!("Failed reading RAPL energy_uj: {}", e);
                        return None;
                    }
                };
                let uj_curr = match content.trim().parse::<f64>() {
                    Ok(v) => v,
                    Err(e) => {
                        tracing::debug!("Failed parsing RAPL energy_uj: {}", e);
                        return None;
                    }
                };

                let final_j = uj_curr / 1_000_000.0;
                let mut delta_j = final_j - self.start_measurement;
                if delta_j < 0.0 {
                    delta_j = 0.0;
                }
                let avg_watts = delta_j / elapsed_secs;
                let joules_per_token = delta_j / f64::from(tokens_u32);

                Some(EnergyMeasurement {
                    source: self.source.clone(),
                    total_joules: Some(delta_j),
                    joules_per_token: Some(joules_per_token),
                    avg_watts: Some(avg_watts),
                })
            }
            EnergySensorSource::AndroidPmicSysfs => {
                let end_power_watts = read_android_battery_watts(&self.sysfs_path)?;
                let avg_watts = f64::midpoint(self.start_measurement, end_power_watts);
                let total_joules = avg_watts * elapsed_secs;
                let joules_per_token = total_joules / f64::from(tokens_u32);

                Some(EnergyMeasurement {
                    source: self.source.clone(),
                    total_joules: Some(total_joules),
                    joules_per_token: Some(joules_per_token),
                    avg_watts: Some(avg_watts),
                })
            }
            EnergySensorSource::UnavailableOnHost { .. } => None,
        }
    }
}

/// Read instantaneous power in Watts from an Android `/sys/class/power_supply/battery` directory.
fn read_sysfs_f64(path: &Path) -> Option<f64> {
    match fs::read_to_string(path) {
        Ok(s) => match s.trim().parse::<f64>() {
            Ok(v) => Some(v),
            Err(err) => {
                tracing::debug!(path = %path.display(), error = %err, "Failed to parse sysfs float");
                None
            }
        },
        Err(err) => {
            tracing::debug!(path = %path.display(), error = %err, "Failed to read sysfs metric");
            None
        }
    }
}

fn read_android_battery_watts(battery_path: &Path) -> Option<f64> {
    const MICRO_PER_UNIT: f64 = 1_000_000.0;
    const MILLI_PER_UNIT: f64 = 1_000.0;
    const CHARGE_FULL_UAH_THRESHOLD: f64 = 100_000.0;
    const FALLBACK_MA_THRESHOLD: f64 = 5_000.0;

    let power_now_path = battery_path.join("power_now");
    if power_now_path.exists()
        && let Some(val) = read_sysfs_f64(&power_now_path)
    {
        return Some((val / MICRO_PER_UNIT).abs());
    }

    let current_now_path = battery_path.join("current_now");
    let voltage_now_path = battery_path.join("voltage_now");
    if !current_now_path.exists() || !voltage_now_path.exists() {
        return None;
    }

    let c_raw = read_sysfs_f64(&current_now_path)?;
    let v_uv = read_sysfs_f64(&voltage_now_path)?;

    let charge_full = read_sysfs_f64(&battery_path.join("charge_full"))
        .or_else(|| read_sysfs_f64(&battery_path.join("charge_full_design")));

    let is_milliamps = match charge_full {
        Some(cf) => cf > 0.0 && cf < CHARGE_FULL_UAH_THRESHOLD,
        None => c_raw.abs() > 0.0 && c_raw.abs() < FALLBACK_MA_THRESHOLD,
    };

    let c_amps = if is_milliamps {
        c_raw.abs() / MILLI_PER_UNIT
    } else {
        c_raw.abs() / MICRO_PER_UNIT
    };
    let v_volts = v_uv.abs() / MICRO_PER_UNIT;
    Some(c_amps * v_volts)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::tempdir;

    use super::*;

    #[test]
    fn test_energy_rapl() {
        let dir = tempdir().unwrap();
        let rapl_leaf = if cfg!(windows) {
            "intel-rapl-0"
        } else {
            "intel-rapl:0"
        };
        let rapl_dir = dir.path().join("powercap").join(rapl_leaf);
        fs::create_dir_all(&rapl_dir).unwrap();
        let energy_path = rapl_dir.join("energy_uj");

        fs::write(&energy_path, "1000000\n").unwrap(); // 1 J
        let monitor = EnergyMonitor::new_from_sysfs_root(dir.path());

        fs::write(&energy_path, "3000000\n").unwrap(); // 3 J

        let meas = monitor
            .finish_with_elapsed(10, std::time::Duration::from_secs(1))
            .unwrap();
        assert_eq!(meas.source, EnergySensorSource::LinuxRapl);
        let total_j = meas.total_joules.unwrap();
        assert!((total_j - 2.0).abs() < 1e-6);
        let w = meas.avg_watts.unwrap();
        assert!((w - 2.0).abs() < 1e-4);
        let j_per_tok = meas.joules_per_token.unwrap();
        assert!((j_per_tok - 0.2).abs() < 1e-6);
    }

    #[test]
    fn test_energy_android_pmic() {
        let dir = tempdir().unwrap();
        let bat_dir = dir.path().join("power_supply").join("battery");
        fs::create_dir_all(&bat_dir).unwrap();
        let curr_path = bat_dir.join("current_now");
        let volt_path = bat_dir.join("voltage_now");

        // 1A = 1000000 uA, 5V = 5000000 uV -> 5 W
        fs::write(&curr_path, "1000000\n").unwrap();
        fs::write(&volt_path, "5000000\n").unwrap();

        let monitor = EnergyMonitor::new_from_sysfs_root(dir.path());

        // End power: 2A, 5V -> 10 W
        fs::write(&curr_path, "2000000\n").unwrap();
        fs::write(&volt_path, "5000000\n").unwrap();

        let meas = monitor
            .finish_with_elapsed(20, std::time::Duration::from_secs(2))
            .unwrap();
        assert_eq!(meas.source, EnergySensorSource::AndroidPmicSysfs);
        // avg power = 7.5 W. over 2 sec -> 15 J
        let total_j = meas.total_joules.unwrap();
        assert!((total_j - 15.0).abs() < 1e-4); // allow timing wiggle room
    }
}
