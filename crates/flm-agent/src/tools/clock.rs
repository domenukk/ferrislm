//! Clock tool providing current timestamps, ISO 8601 dates, and epoch measurements.

use serde::{Deserialize, Serialize};

use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
};

/// Format option for the clock tool output.
pub const FORMAT_ISO8601: &str = "iso8601";
/// UTC format option.
pub const FORMAT_UTC: &str = "utc";
/// Epoch-only format option.
pub const FORMAT_EPOCH: &str = "epoch";
/// All-formats option.
pub const FORMAT_ALL: &str = "all";

/// Seconds per standard 24-hour day (86,400).
pub const SECS_PER_DAY: u64 = 86_400;
/// Seconds per hour (3,600).
pub const SECS_PER_HOUR: u64 = 3600;
/// Seconds per hour as u32 (3,600).
pub const SECS_PER_HOUR_U32: u32 = 3600;
/// Seconds per minute (60).
pub const SECS_PER_MINUTE: u64 = 60;
/// Seconds per minute as u32 (60).
pub const SECS_PER_MINUTE_U32: u32 = 60;
/// Days offset between 0000-03-01 and Unix epoch 1970-01-01 in civil calendar math (719,468).
pub const CIVIL_EPOCH_DAY_OFFSET: i64 = 719_468;
/// Number of days in a 400-year Gregorian cycle (146,097).
pub const DAYS_PER_400_YEAR_ERA: i64 = 146_097;
/// Number of days in 400 years minus 1 (146,096).
pub const DAYS_PER_400_YEAR_ERA_MINUS_ONE: i64 = 146_096;
/// Number of days in 400 years minus 1 as u32 (146,096).
pub const DAYS_PER_400_YEAR_ERA_MINUS_ONE_U32: u32 = 146_096;
/// Number of days in a 4-year leap cycle (1,460).
pub const DAYS_PER_4_YEAR_CYCLE: u32 = 1460;
/// Number of days in a century (100 years, non-leap century: 36,524).
pub const DAYS_PER_CENTURY: u32 = 36_524;
/// Number of days in a non-leap year (365).
pub const DAYS_PER_YEAR: u32 = 365;
/// Number of years in a Gregorian era (400).
pub const YEARS_PER_ERA: i64 = 400;
/// Months calculation multiplier in civil algorithm (5).
pub const CIVIL_MONTH_MULTIPLIER: u32 = 5;
/// Days in 5-month cycle divisor in civil algorithm (153).
pub const CIVIL_5_MONTH_CYCLE_DAYS: u32 = 153;
/// Civil calendar base offset for day calculation (2).
pub const CIVIL_DAY_OFFSET: u32 = 2;
/// March offset month threshold (10).
pub const CIVIL_MONTH_THRESHOLD: u32 = 10;
/// Month start adjustment for Jan/Feb (3).
pub const CIVIL_MONTH_START_ADJUST: u32 = 3;
/// Month shift for Jan/Feb in civil algorithm (9).
pub const CIVIL_MONTH_SHIFT: u32 = 9;
/// Leap year 4-year divisor (4).
pub const LEAP_DIVISOR_4: u32 = 4;
/// Century divisor (100).
pub const CENTURY_DIVISOR_100: u32 = 100;

/// Strongly typed arguments for the clock tool.
/// The format of the returned value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ClockFormat {
    /// Return ISO8601 format.
    Iso8601,
    /// Return UTC format.
    Utc,
    /// Return Unix epoch format.
    Epoch,
    /// Return all formats.
    All,
}

/// Strongly typed arguments for the clock tool.
#[derive(
    Debug, Clone, PartialEq, Eq, Serialize, serde::Deserialize, Default, schemars::JsonSchema,
)]
pub struct ClockArgs {
    /// Optional timestamp format string.
    #[serde(default)]
    pub format: Option<ClockFormat>,
}

/// Strongly typed epoch timestamp result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClockEpochResult {
    /// Unix timestamp in seconds.
    pub epoch_seconds: u64,
    /// Unix timestamp in milliseconds.
    pub epoch_millis: u128,
}

/// Strongly typed ISO/UTC timestamp result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClockIsoResult {
    /// Formatted ISO 8601 UTC timestamp.
    pub iso8601: String,
    /// Formatted UTC timestamp string.
    pub utc: String,
}

/// Strongly typed comprehensive timestamp result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClockAllResult {
    /// Formatted ISO 8601 UTC timestamp.
    pub iso8601: String,
    /// Formatted UTC timestamp string.
    pub utc: String,
    /// Unix timestamp in seconds.
    pub epoch_seconds: u64,
    /// Unix timestamp in milliseconds.
    pub epoch_millis: u128,
    /// Timezone designation.
    pub timezone: &'static str,
}

/// Built-in tool for querying current system date, time, and epoch timestamps.
#[derive(Debug, Clone)]
pub struct ClockTool {
    spec: ToolSpec,
}

impl ClockTool {
    /// Creates a new `ClockTool` instance.
    #[must_use]
    pub fn new() -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_clock_description());

        Self { spec }
    }
}

crate::impl_rust_tool_for!(
    ClockTool,
    ClockArgs,
    crate::names::TOOL_NAME_CLOCK,
    "Query current system date, time, and epoch timestamps.",
    crate::prompts::render_tool_clock_description
);

impl Default for ClockTool {
    fn default() -> Self {
        Self::new()
    }
}

impl Tool for ClockTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;

        let parsed_args: ClockArgs =
            serde_json::from_value(args.clone()).map_err(|e| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid format: {e}"),
            })?;
        let format_choice = parsed_args.format.as_ref().map_or(FORMAT_ALL, |f| match f {
            ClockFormat::Iso8601 => FORMAT_ISO8601,
            ClockFormat::Utc => FORMAT_UTC,
            ClockFormat::Epoch => FORMAT_EPOCH,
            ClockFormat::All => FORMAT_ALL,
        });

        let now_ms = flm_common::Clock::now_epoch_ms();
        let epoch_seconds = now_ms.div_euclid(1000);
        let epoch_millis = u128::from(now_ms);
        let iso_utc = format_iso8601_utc(epoch_seconds);

        match format_choice {
            FORMAT_EPOCH => {
                let res = ClockEpochResult {
                    epoch_seconds,
                    epoch_millis,
                };
                serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed serializing clock epoch: {err}"),
                })
            }
            FORMAT_ISO8601 | FORMAT_UTC => {
                let res = ClockIsoResult {
                    iso8601: iso_utc.clone(),
                    utc: iso_utc,
                };
                serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed serializing clock iso: {err}"),
                })
            }
            _ => {
                let res = ClockAllResult {
                    iso8601: iso_utc.clone(),
                    utc: iso_utc,
                    epoch_seconds,
                    epoch_millis,
                    timezone: "UTC",
                };
                serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed serializing clock all: {err}"),
                })
            }
        }
    }
}

/// Converts Unix epoch seconds into an ISO 8601 UTC string (YYYY-MM-DDTHH:MM:SSZ).
#[must_use]
pub fn format_iso8601_utc(epoch_seconds: u64) -> String {
    let days_u64 = epoch_seconds.div_euclid(SECS_PER_DAY);
    let rem_seconds_u64 = epoch_seconds.rem_euclid(SECS_PER_DAY);

    let days = match i64::try_from(days_u64) {
        Ok(d) => d,
        Err(err) => {
            tracing::warn!(error = %err, days_u64, "Days calculation exceeded i64, defaulting to 0");
            0
        }
    };
    let rem_seconds = match u32::try_from(rem_seconds_u64) {
        Ok(s) => s,
        Err(err) => {
            tracing::warn!(error = %err, rem_seconds_u64, "Remaining seconds exceeded u32, defaulting to 0");
            0
        }
    };

    let hours = rem_seconds.div_euclid(SECS_PER_HOUR_U32);
    let rem_mins = rem_seconds.rem_euclid(SECS_PER_HOUR_U32);
    let mins = rem_mins.div_euclid(SECS_PER_MINUTE_U32);
    let secs = rem_mins.rem_euclid(SECS_PER_MINUTE_U32);

    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hours:02}:{mins:02}:{secs:02}Z")
}

/// Computes the Gregorian calendar (year, month, day) from days since Unix epoch.
#[must_use]
pub fn civil_from_days(days: i64) -> (i32, u32, u32) {
    let z = days.saturating_add(CIVIL_EPOCH_DAY_OFFSET);
    let era = if z >= 0 {
        z.div_euclid(DAYS_PER_400_YEAR_ERA)
    } else {
        z.saturating_sub(DAYS_PER_400_YEAR_ERA_MINUS_ONE)
            .div_euclid(DAYS_PER_400_YEAR_ERA)
    };
    let doe = match u32::try_from(z.saturating_sub(era.saturating_mul(DAYS_PER_400_YEAR_ERA))) {
        Ok(d) => d,
        Err(err) => {
            tracing::warn!(error = %err, "Day of era calculation out of u32 range, defaulting to 0");
            0
        }
    };
    let yoe = doe
        .saturating_sub(doe.div_euclid(DAYS_PER_4_YEAR_CYCLE))
        .saturating_add(doe.div_euclid(DAYS_PER_CENTURY))
        .saturating_sub(doe.div_euclid(DAYS_PER_400_YEAR_ERA_MINUS_ONE_U32))
        .div_euclid(DAYS_PER_YEAR);
    let y = i64::from(yoe).saturating_add(era.saturating_mul(YEARS_PER_ERA));
    let doy = doe.saturating_sub(
        DAYS_PER_YEAR
            .saturating_mul(yoe)
            .saturating_add(yoe.div_euclid(LEAP_DIVISOR_4))
            .saturating_sub(yoe.div_euclid(CENTURY_DIVISOR_100)),
    );
    let mp = CIVIL_MONTH_MULTIPLIER
        .saturating_mul(doy)
        .saturating_add(CIVIL_DAY_OFFSET)
        .div_euclid(CIVIL_5_MONTH_CYCLE_DAYS);
    let d = doy
        .saturating_sub(
            CIVIL_5_MONTH_CYCLE_DAYS
                .saturating_mul(mp)
                .saturating_add(CIVIL_DAY_OFFSET)
                .div_euclid(CIVIL_MONTH_MULTIPLIER),
        )
        .saturating_add(1);
    let m = if mp < CIVIL_MONTH_THRESHOLD {
        mp.saturating_add(CIVIL_MONTH_START_ADJUST)
    } else {
        mp.saturating_sub(CIVIL_MONTH_SHIFT)
    };
    let raw_year = if m <= 2 { y.saturating_add(1) } else { y };
    let year = match i32::try_from(raw_year) {
        Ok(yr) => yr,
        Err(err) => {
            tracing::debug!(error = %err, raw_year, "Civil year overflowed i32 in clock conversion");
            0
        }
    };
    (year, m, d)
}

/// Wall-clock time provider trait for production scheduling and deterministic virtual-clock tests (`L80.I.1`).
pub trait Clock: std::fmt::Debug + Send + Sync {
    /// Returns the current Unix epoch timestamp in milliseconds.
    fn now_ms(&self) -> u64;
}

/// Production wall-clock returning real Unix epoch milliseconds (`L80.I.1`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl SystemClock {
    /// Creates a new [`SystemClock`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        crate::tools::schedule::UnixTimestampMs::now().as_u64()
    }
}

/// Deterministic virtual clock for testing timer wheels, task leases, and scheduling (`L80.I.1`).
#[derive(Debug, Clone)]
pub struct VirtualClock {
    now_ms: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl Default for VirtualClock {
    fn default() -> Self {
        Self::new(0)
    }
}

impl VirtualClock {
    /// Creates a new [`VirtualClock`] initialized at `initial_ms`.
    #[must_use]
    pub fn new(initial_ms: u64) -> Self {
        Self {
            now_ms: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(initial_ms)),
        }
    }

    /// Sets the virtual clock to `now_ms`.
    pub fn set_ms(&self, now_ms: u64) {
        self.now_ms
            .store(now_ms, std::sync::atomic::Ordering::SeqCst);
    }

    /// Advances the virtual clock by `delta_ms` and returns the updated timestamp.
    #[must_use]
    pub fn advance_ms(&self, delta_ms: u64) -> u64 {
        self.now_ms
            .fetch_add(delta_ms, std::sync::atomic::Ordering::SeqCst)
            .saturating_add(delta_ms)
    }
}

impl Clock for VirtualClock {
    fn now_ms(&self) -> u64 {
        self.now_ms.load(std::sync::atomic::Ordering::SeqCst)
    }
}
