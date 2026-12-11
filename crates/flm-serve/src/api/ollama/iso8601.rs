//! ISO-8601 UTC timestamp formatting for Ollama compatibility.
//!
//! Implements civil calendar conversion without external crates or bare magic numbers.

#![forbid(unsafe_code)]

use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Seconds per standard 24-hour day (86,400).
pub const SECS_PER_DAY: u64 = 86_400;
/// Seconds per hour (3,600).
pub const SECS_PER_HOUR: u64 = 3600;
/// Seconds per minute (60).
pub const SECS_PER_MINUTE: u64 = 60;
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

/// Format a [`SystemTime`] into an ISO-8601 (RFC 3339) UTC timestamp string.
#[must_use]
pub fn format_iso8601(time: SystemTime) -> String {
    let dur = match time.duration_since(UNIX_EPOCH) {
        Ok(d) => d,
        Err(e) => {
            tracing::warn!("SystemTime is before UNIX_EPOCH: {e}");
            Duration::ZERO
        }
    };
    let total_secs = dur.as_secs();
    let nanos = dur.subsec_nanos();

    let days = total_secs.div_euclid(SECS_PER_DAY);
    let day_secs = total_secs.rem_euclid(SECS_PER_DAY);
    let hours = day_secs.div_euclid(SECS_PER_HOUR);
    let rem_hours = day_secs.rem_euclid(SECS_PER_HOUR);
    let minutes = rem_hours.div_euclid(SECS_PER_MINUTE);
    let seconds = rem_hours.rem_euclid(SECS_PER_MINUTE);

    let z = match i64::try_from(days) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, "days count overflowed i64");
            i64::MAX
        }
    }
    .saturating_add(CIVIL_EPOCH_DAY_OFFSET);
    let era = if z >= 0 {
        z.div_euclid(DAYS_PER_400_YEAR_ERA)
    } else {
        z.saturating_sub(DAYS_PER_400_YEAR_ERA_MINUS_ONE)
            .div_euclid(DAYS_PER_400_YEAR_ERA)
    };
    let doe = match u32::try_from(z.saturating_sub(era.saturating_mul(DAYS_PER_400_YEAR_ERA))) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, "day of era overflowed u32");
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
    let final_y = if m <= 2 { y.saturating_add(1) } else { y };

    format!("{final_y:04}-{m:02}-{d:02}T{hours:02}:{minutes:02}:{seconds:02}.{nanos:09}Z")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_iso8601_epoch() {
        let formatted = format_iso8601(UNIX_EPOCH);
        assert_eq!(formatted, "1970-01-01T00:00:00.000000000Z");
    }
}
