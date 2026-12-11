#![forbid(unsafe_code)]
//! Cron schedule parser, notification records, and argument schemas for `schedule` and `manage_tasks`.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::{
    durable::{TimerCancelCondition, TimerId},
    tools::{
        clock::civil_from_days,
        schedule::{MS_PER_MINUTE, SECONDS_PER_DAY},
    },
};

/// Parsed POSIX 5-field cron expression (`minute hour day_of_month month day_of_week`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CronSchedule {
    raw_expr: String,
    minutes: BTreeSet<u32>,
    hours: BTreeSet<u32>,
    days_of_month: BTreeSet<u32>,
    months: BTreeSet<u32>,
    days_of_week: BTreeSet<u32>,
    #[serde(default)]
    dom_restricted: bool,
    #[serde(default)]
    dow_restricted: bool,
}

const CRON_MACRO_ALIASES: &[(&str, &str)] = &[
    ("@yearly", "0 0 1 1 *"),
    ("@annually", "0 0 1 1 *"),
    ("@monthly", "0 0 1 * *"),
    ("@weekly", "0 0 * * 0"),
    ("@daily", "0 0 * * *"),
    ("@midnight", "0 0 * * *"),
    ("@hourly", "0 * * * *"),
];

const CRON_MONTH_NAMES: &[(&str, u32)] = &[
    ("JAN", 1),
    ("FEB", 2),
    ("MAR", 3),
    ("APR", 4),
    ("MAY", 5),
    ("JUN", 6),
    ("JUL", 7),
    ("AUG", 8),
    ("SEP", 9),
    ("OCT", 10),
    ("NOV", 11),
    ("DEC", 12),
];

const CRON_DOW_NAMES: &[(&str, u32)] = &[
    ("SUN", 0),
    ("MON", 1),
    ("TUE", 2),
    ("WED", 3),
    ("THU", 4),
    ("FRI", 5),
    ("SAT", 6),
];

impl CronSchedule {
    /// Returns the original trimmed cron expression string.
    #[must_use]
    pub fn raw_expr(&self) -> &str {
        &self.raw_expr
    }

    /// Parses a standard 5-field POSIX cron expression (e.g. `"*/5 * * * *"`, `"0 9 * * 1-5"`,
    /// `"0 9 * * MON-FRI"`, or `@daily` / `@hourly` / `@weekly` / `@monthly` / `@yearly`).
    ///
    /// # Errors
    /// Returns an error description if the expression does not have 5 fields or has out-of-range values.
    pub fn parse(expr: &str) -> Result<Self, String> {
        let trimmed = expr.trim();
        let expanded = CRON_MACRO_ALIASES
            .iter()
            .find(|(alias, _)| alias.eq_ignore_ascii_case(trimmed))
            .map_or(trimmed, |(_, target)| *target);
        let fields: Vec<&str> = expanded.split_whitespace().collect();
        let [
            minute_spec,
            hour_spec,
            day_of_month_spec,
            month_spec,
            day_of_week_spec,
        ] = fields.as_slice()
        else {
            return Err(format!(
                "POSIX cron expression must contain exactly 5 fields (minute hour dom month dow), got {}: '{expr}'",
                fields.len()
            ));
        };

        let minutes = parse_cron_field(minute_spec, 0, 59, &[])?;
        let hours = parse_cron_field(hour_spec, 0, 23, &[])?;
        let days_of_month = parse_cron_field(day_of_month_spec, 1, 31, &[])?;
        let months = parse_cron_field(month_spec, 1, 12, CRON_MONTH_NAMES)?;
        let mut days_of_week = parse_cron_field(day_of_week_spec, 0, 7, CRON_DOW_NAMES)?;
        if days_of_week.remove(&7) {
            days_of_week.insert(0);
        }
        let has_day_of_month_filter = *day_of_month_spec != "*";
        let has_weekday_filter = *day_of_week_spec != "*";

        Ok(Self {
            raw_expr: trimmed.to_owned(),
            minutes,
            hours,
            days_of_month,
            months,
            days_of_week,
            dom_restricted: has_day_of_month_filter,
            dow_restricted: has_weekday_filter,
        })
    }

    /// Computes the next firing timestamp (in milliseconds since Unix epoch) strictly after `after_unix_ms`.
    #[must_use]
    pub fn next_fire_after_unix_ms(&self, after_unix_ms: u64) -> Option<u64> {
        let start_minute_epoch = after_unix_ms.div_euclid(MS_PER_MINUTE).saturating_add(1);
        // Search up to 366 days ahead (527,040 minutes)
        for offset in 0..527_040u64 {
            let candidate_min = start_minute_epoch.saturating_add(offset);
            let candidate_secs = match i64::try_from(candidate_min.saturating_mul(60)) {
                Ok(s) => s,
                Err(err) => {
                    tracing::debug!(?err, candidate_min, "cron candidate seconds overflowed i64");
                    return None;
                }
            };
            let days = candidate_secs.div_euclid(SECONDS_PER_DAY);
            let rem_secs = candidate_secs.rem_euclid(SECONDS_PER_DAY);
            let hour = match u32::try_from(rem_secs.div_euclid(3600)) {
                Ok(h) => h,
                Err(err) => {
                    tracing::debug!(?err, rem_secs, "cron hour conversion to u32 failed");
                    return None;
                }
            };
            let minute = match u32::try_from(rem_secs.rem_euclid(3600).div_euclid(60)) {
                Ok(m) => m,
                Err(err) => {
                    tracing::debug!(?err, rem_secs, "cron minute conversion to u32 failed");
                    return None;
                }
            };
            let (_year, month, dom) = civil_from_days(days);
            // 1970-01-01 was Thursday (4)
            let dow = match u32::try_from((days + 4).rem_euclid(7)) {
                Ok(d) => d,
                Err(err) => {
                    tracing::debug!(?err, days, "cron day-of-week conversion to u32 failed");
                    return None;
                }
            };

            let day_match = if self.dom_restricted && self.dow_restricted {
                self.days_of_month.contains(&dom) || self.days_of_week.contains(&dow)
            } else {
                self.days_of_month.contains(&dom) && self.days_of_week.contains(&dow)
            };

            if self.months.contains(&month)
                && day_match
                && self.hours.contains(&hour)
                && self.minutes.contains(&minute)
            {
                return Some(candidate_min.saturating_mul(MS_PER_MINUTE));
            }
        }
        None
    }
}

fn parse_cron_atom(atom: &str, names: &[(&str, u32)]) -> Result<u32, String> {
    if let Some((_, val)) = names.iter().find(|(n, _)| n.eq_ignore_ascii_case(atom)) {
        return Ok(*val);
    }
    atom.parse::<u32>()
        .map_err(|err| format!("invalid cron value '{atom}': {err}"))
}

fn parse_cron_field(
    field: &str,
    min: u32,
    max: u32,
    names: &[(&str, u32)],
) -> Result<BTreeSet<u32>, String> {
    let mut values = BTreeSet::new();
    for part in field.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return Err("empty cron subfield".to_owned());
        }
        let (range_part, step) = if let Some((r, s)) = part.split_once('/') {
            let parsed_step = s
                .parse::<u32>()
                .map_err(|err| format!("invalid step value '{s}' in '{field}': {err}"))?;
            if parsed_step == 0 {
                return Err("cron step cannot be 0".to_owned());
            }
            (r, parsed_step)
        } else {
            (part, 1)
        };

        let (start, end) = if range_part == "*" {
            (min, max)
        } else if let Some((a, b)) = range_part.split_once('-') {
            let start_v = parse_cron_atom(a, names)?;
            let end_v = parse_cron_atom(b, names)?;
            if start_v < min || end_v > max || start_v > end_v {
                return Err(format!(
                    "cron range '{start_v}-{end_v}' out of bounds [{min}, {max}]"
                ));
            }
            (start_v, end_v)
        } else {
            let val = parse_cron_atom(range_part, names)?;
            if val < min || val > max {
                return Err(format!("cron value '{val}' out of bounds [{min}, {max}]"));
            }
            if part.contains('/') {
                (val, max)
            } else {
                (val, val)
            }
        };

        let mut curr = start;
        while curr <= end {
            values.insert(curr);
            curr = curr.saturating_add(step);
        }
    }
    Ok(values)
}

/// Native OS background notification descriptor scheduled when `notify_user_os: true` (`L56.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OsNotificationRecord {
    /// Associated timer identifier.
    pub timer_id: TimerId,
    /// Notification body / wakeup prompt.
    pub body: String,
    /// Scheduled firing timestamp (ms since Unix epoch).
    pub fire_at_unix_ms: u64,
}

pub(crate) fn parse_cancel_condition(raw: Option<&str>) -> Result<TimerCancelCondition, String> {
    let Some(s) = raw else {
        return Ok(TimerCancelCondition::Never);
    };
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("never") {
        Ok(TimerCancelCondition::Never)
    } else if trimmed.eq_ignore_ascii_case("on_any_inbox_message")
        || trimmed.eq_ignore_ascii_case("any")
    {
        Ok(TimerCancelCondition::OnAnyInboxMessage)
    } else if let Some(task_id_raw) = trimmed.strip_prefix("on_task_completed:") {
        let target_task_id = crate::durable::AsyncTaskId::parse(task_id_raw.trim())
            .map_err(|e| format!("invalid cancel_condition task id '{task_id_raw}': {e}"))?;
        Ok(TimerCancelCondition::OnTaskCompleted { target_task_id })
    } else {
        Err(format!("unknown cancel_condition: '{trimmed}'"))
    }
}

const fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

const fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(year) => 29,
        2 => 28,
        _ => 0,
    }
}

fn days_from_civil_1970(year: i64, month: u32, day: u32) -> Result<i64, String> {
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = match u64::try_from(y - era * 400).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let shifted_m = u64::from(month) + if month > 2 { 0 } else { 12 } - 3;
    let doy = (153 * shifted_m + 2).div_euclid(5) + u64::from(day) - 1;
    let doe = yoe * 365 + yoe.div_euclid(4) - yoe.div_euclid(100) + doy;
    let doe_i64 = i64::try_from(doe).map_err(|e| format!("civil day overflow: {e}"))?;
    Ok(era * 146_097 + doe_i64 - 719_468)
}

fn parse_rfc3339_iso8601_unix_ms(trimmed: &str) -> Result<u64, String> {
    let (date_part, time_and_tz) = trimmed
        .split_once('T')
        .or_else(|| trimmed.split_once('t'))
        .or_else(|| trimmed.split_once(' '))
        .ok_or_else(|| format!("missing 'T' separator in ISO-8601 timestamp '{trimmed}'"))?;

    let mut date_iter = date_part.splitn(3, '-');
    let year: i64 = date_iter
        .next()
        .ok_or_else(|| format!("missing year in '{trimmed}'"))?
        .parse::<i64>()
        .map_err(|e| format!("invalid year in '{trimmed}': {e}"))?;
    let month: u32 = date_iter
        .next()
        .ok_or_else(|| format!("missing month in '{trimmed}'"))?
        .parse::<u32>()
        .map_err(|e| format!("invalid month in '{trimmed}': {e}"))?;
    let day: u32 = date_iter
        .next()
        .ok_or_else(|| format!("missing day in '{trimmed}'"))?
        .parse::<u32>()
        .map_err(|e| format!("invalid day in '{trimmed}': {e}"))?;
    if !(1970..=9999).contains(&year) || !(1..=12).contains(&month) {
        return Err(format!("date out of range (1970..=9999) in '{trimmed}'"));
    }
    let max_day = days_in_month(year, month);
    if day < 1 || day > max_day {
        return Err(format!("day {day} out of range for {year}-{month:02}"));
    }

    let (time_core, offset_secs): (&str, i64) = if let Some(t) = time_and_tz
        .strip_suffix('Z')
        .or_else(|| time_and_tz.strip_suffix('z'))
    {
        (t, 0)
    } else if let Some((t, off)) = time_and_tz.rsplit_once('+') {
        (t, parse_tz_offset_seconds(off, 1, trimmed)?)
    } else if let Some((t, off)) = time_and_tz.rsplit_once('-') {
        (t, parse_tz_offset_seconds(off, -1, trimmed)?)
    } else {
        return Err(format!(
            "ISO-8601 timestamp '{trimmed}' must end with 'Z' or explicit '±HH:MM' offset"
        ));
    };

    let (hms_part, frac_ms) = match time_core.split_once('.') {
        Some((hms, frac)) => {
            if frac.is_empty() || !frac.bytes().all(|b| b.is_ascii_digit()) {
                return Err(format!("invalid fractional seconds in '{trimmed}'"));
            }
            let padded = format!("{:0<3}", frac.get(..3.min(frac.len())).unwrap_or("0"));
            let ms = padded
                .parse::<u64>()
                .map_err(|e| format!("invalid millisecond fraction in '{trimmed}': {e}"))?;
            (hms, ms)
        }
        None => (time_core, 0_u64),
    };

    let mut hms_iter = hms_part.splitn(3, ':');
    let hour: u32 = hms_iter
        .next()
        .ok_or_else(|| format!("missing hour in '{trimmed}'"))?
        .parse::<u32>()
        .map_err(|e| format!("invalid hour in '{trimmed}': {e}"))?;
    let minute: u32 = hms_iter
        .next()
        .ok_or_else(|| format!("missing minute in '{trimmed}'"))?
        .parse::<u32>()
        .map_err(|e| format!("invalid minute in '{trimmed}': {e}"))?;
    let second: u32 = match hms_iter.next() {
        Some(sec_s) => sec_s
            .parse::<u32>()
            .map_err(|e| format!("invalid second in '{trimmed}': {e}"))?,
        None => 0,
    };
    if hour > 23 || minute > 59 || second > 60 {
        return Err(format!("time-of-day out of range in '{trimmed}'"));
    }

    let days = days_from_civil_1970(year, month, day)?;
    let utc_secs = days
        .saturating_mul(86_400)
        .saturating_add(i64::from(hour) * 3_600)
        .saturating_add(i64::from(minute) * 60)
        .saturating_add(i64::from(second))
        .saturating_sub(offset_secs);
    let utc_secs_u64 = u64::try_from(utc_secs)
        .map_err(|_err| format!("timestamp '{trimmed}' precedes UNIX epoch"))?;
    Ok(utc_secs_u64.saturating_mul(1_000).saturating_add(frac_ms))
}

fn parse_tz_offset_seconds(raw_off: &str, sign: i64, full: &str) -> Result<i64, String> {
    let (hh_s, mm_s) = if let Some(pair) = raw_off.split_once(':') {
        pair
    } else if raw_off.len() == 4 {
        (
            raw_off.get(..2).unwrap_or("0"),
            raw_off.get(2..).unwrap_or("0"),
        )
    } else {
        return Err(format!("invalid timezone offset '{raw_off}' in '{full}'"));
    };
    let hh = hh_s
        .parse::<i64>()
        .map_err(|e| format!("invalid tz hour in '{full}': {e}"))?;
    let mm = mm_s
        .parse::<i64>()
        .map_err(|e| format!("invalid tz minute in '{full}': {e}"))?;
    if !(0..=23).contains(&hh) || !(0..=59).contains(&mm) {
        return Err(format!("timezone offset out of range in '{full}'"));
    }
    Ok(sign * (hh * 3_600 + mm * 60))
}

/// Parses `fire_at_iso` / `fire_at_unix_ms` accepting BOTH Unix-epoch milliseconds (`"1793905200000"`)
/// AND RFC-3339 / ISO-8601 timestamps (`"2026-11-05T19:00:00Z"`, `"2026-11-05T20:00:00+01:00"`).
pub(crate) fn parse_fire_at_unix_ms(raw: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
    match trimmed.parse::<u64>() {
        Ok(epoch_ms) => Ok(epoch_ms),
        Err(epoch_err) => parse_rfc3339_iso8601_unix_ms(trimmed).map_err(|iso_err| {
            format!(
                "fire_at_iso must be RFC-3339 / ISO-8601 (e.g. '2026-11-05T19:00:00Z') or absolute unix-epoch milliseconds; got '{raw}' ({epoch_err}; {iso_err})"
            )
        }),
    }
}

fn deserialize_optional_fire_at_spec<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum StringOrEpochInt {
        Str(String),
        Uint(u64),
        Int(i64),
    }

    let opt = Option::<StringOrEpochInt>::deserialize(deserializer)?;
    match opt {
        None => Ok(None),
        Some(StringOrEpochInt::Str(s)) => Ok(Some(s)),
        Some(StringOrEpochInt::Uint(ms)) => Ok(Some(ms.to_string())),
        Some(StringOrEpochInt::Int(ms)) => {
            if ms < 0 {
                return Err(serde::de::Error::custom(format!(
                    "fire_at_unix_ms must be non-negative, got {ms}"
                )));
            }
            Ok(Some(ms.to_string()))
        }
    }
}

/// Prefix used to encode structured [`ScheduledPayload`] JSON inside `DurableTimerRecord::prompt` (`L73.C.1`).
pub const SCHEDULED_PAYLOAD_WIRE_PREFIX: &str = "__flm_scheduled_payload__:";

/// Prefix used to encode [`ScheduledTimerWireEnvelope`] (payload + schedule metadata) inside
/// `DurableTimerRecord::prompt` while remaining backwards-compatible with legacy `redb` rows.
pub const SCHEDULED_ENVELOPE_WIRE_PREFIX: &str = "__flm_scheduled_envelope__:";

const fn default_persisted_timer_enabled() -> bool {
    true
}

/// Durable timer metadata persisted alongside [`ScheduledPayload`] in `DurableTimerRecord::prompt`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersistedTimerMeta {
    /// Optional 5-field POSIX cron expression for recurring schedules.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cron_expr: Option<String>,
    /// Optional maximum recurring executions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    /// Number of times this timer has already fired.
    #[serde(default)]
    pub iterations_fired: u32,
    /// Whether this timer is currently enabled (`false` when paused).
    #[serde(default = "default_persisted_timer_enabled")]
    pub enabled: bool,
    /// Optional RAM budget class (`"foreground_interactive"` or `"background_service"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_budget_class: Option<String>,
}

impl Default for PersistedTimerMeta {
    fn default() -> Self {
        Self {
            cron_expr: None,
            max_iterations: None,
            iterations_fired: 0,
            enabled: true,
            ram_budget_class: None,
        }
    }
}

impl PersistedTimerMeta {
    /// Returns `true` when any metadata field differs from legacy implicit defaults.
    #[must_use]
    pub const fn has_non_default_fields(&self) -> bool {
        self.cron_expr.is_some()
            || self.max_iterations.is_some()
            || self.iterations_fired > 0
            || !self.enabled
            || self.ram_budget_class.is_some()
    }
}

/// Wire envelope pairing a [`ScheduledPayload`] with [`PersistedTimerMeta`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduledTimerWireEnvelope {
    /// Strongly-typed scheduled payload.
    pub payload: ScheduledPayload,
    /// Durable schedule metadata (`cron_expr`, `max_iterations`, `iterations_fired`, `enabled`, `ram_budget_class`).
    #[serde(default)]
    pub meta: PersistedTimerMeta,
}

/// Workspace script execution request carried inside [`ScheduledPayload::WorkspaceScript`] (`L73.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ScheduledWorkspaceScriptRequest {
    /// Workspace root identifier.
    #[serde(default = "default_workspace_root_id")]
    pub root_id: String,
    /// Relative path to the script inside the workspace root.
    pub rel_path: String,
    /// Script runner (`"embedded_python"`, `"system_python"`, `"system_shell"`).
    #[serde(default = "default_embedded_python_runner")]
    pub runner: String,
    /// Optional positional arguments passed to the script.
    #[serde(default)]
    pub args: Vec<String>,
    /// Optional inline Python source code when scheduled directly via the `schedule` tool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inline_code: Option<String>,
}

fn default_workspace_root_id() -> String {
    "default".to_owned()
}

fn default_embedded_python_runner() -> String {
    "embedded_python".to_owned()
}

/// Strongly-typed payload executed when a [`crate::durable::DurableTimerRecord`] fires (`L73.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScheduledPayload {
    /// Standard agent wakeup prompt delivered via `AgentInboxMessage::TimerFired`.
    AgentWakeupPrompt {
        /// Wakeup instruction delivered to `AgentInbox`.
        prompt: String,
    },
    /// Sandboxed `monty` Python script executed directly when the timer fires (`L73.C.1`).
    PythonScript {
        /// Python source code executed via `PythonTool`.
        code: String,
        /// Optional human-readable label or description.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
    },
    /// Workspace script execution request (`L73.C.1`).
    WorkspaceScript {
        /// Workspace script execution specification.
        request: ScheduledWorkspaceScriptRequest,
    },
}

impl Default for ScheduledPayload {
    fn default() -> Self {
        Self::AgentWakeupPrompt {
            prompt: String::new(),
        }
    }
}

impl ScheduledPayload {
    /// Encodes this payload into the wire string stored in `DurableTimerRecord::prompt`.
    #[must_use]
    pub fn to_wire_prompt(&self) -> String {
        match self {
            Self::AgentWakeupPrompt { prompt } => prompt.clone(),
            Self::PythonScript { .. } | Self::WorkspaceScript { .. } => {
                match serde_json::to_string(self) {
                    Ok(json) => format!("{SCHEDULED_PAYLOAD_WIRE_PREFIX}{json}"),
                    Err(err) => {
                        tracing::error!(
                            error = %err,
                            "failed to encode scheduled script payload; storing an empty wire prompt"
                        );
                        String::new()
                    }
                }
            }
        }
    }

    /// Encodes this payload together with [`PersistedTimerMeta`] into the wire string stored in
    /// `DurableTimerRecord::prompt`.
    #[must_use]
    pub fn to_wire_prompt_with_meta(&self, meta: &PersistedTimerMeta) -> String {
        if !meta.has_non_default_fields() {
            return self.to_wire_prompt();
        }
        let envelope = ScheduledTimerWireEnvelope {
            payload: self.clone(),
            meta: meta.clone(),
        };
        match serde_json::to_string(&envelope) {
            Ok(json) => format!("{SCHEDULED_ENVELOPE_WIRE_PREFIX}{json}"),
            Err(err) => {
                tracing::error!(
                    error = %err,
                    "failed to encode scheduled timer envelope; falling back to payload wire prompt"
                );
                self.to_wire_prompt()
            }
        }
    }

    /// Decodes both [`ScheduledPayload`] and [`PersistedTimerMeta`] from `DurableTimerRecord::prompt`.
    #[must_use]
    pub fn decode_wire_prompt(raw_prompt: &str) -> (Self, PersistedTimerMeta) {
        if let Some(json_part) = raw_prompt.strip_prefix(SCHEDULED_ENVELOPE_WIRE_PREFIX) {
            match serde_json::from_str::<ScheduledTimerWireEnvelope>(json_part) {
                Ok(env) => return (env.payload, env.meta),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "failed to decode ScheduledTimerWireEnvelope from durable timer prompt"
                    );
                }
            }
        }
        if let Some(json_part) = raw_prompt.strip_prefix(SCHEDULED_PAYLOAD_WIRE_PREFIX) {
            match serde_json::from_str::<Self>(json_part) {
                Ok(parsed) => return (parsed, PersistedTimerMeta::default()),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "failed to decode ScheduledPayload from durable timer prompt"
                    );
                }
            }
        }
        (
            Self::AgentWakeupPrompt {
                prompt: raw_prompt.to_owned(),
            },
            PersistedTimerMeta::default(),
        )
    }

    /// Decodes a [`ScheduledPayload`] from `DurableTimerRecord::prompt`.
    #[must_use]
    pub fn from_wire_prompt(raw_prompt: &str) -> Self {
        Self::decode_wire_prompt(raw_prompt).0
    }

    /// Returns the human-readable description or prompt label for this payload.
    #[must_use]
    pub fn display_label(&self) -> String {
        match self {
            Self::AgentWakeupPrompt { prompt } => prompt.clone(),
            Self::PythonScript { code, description } => {
                description.clone().unwrap_or_else(|| code.clone())
            }
            Self::WorkspaceScript { request } => request.rel_path.clone(),
        }
    }

    /// Returns the summary label for this payload.
    #[must_use]
    pub fn summary_label(&self) -> String {
        self.display_label()
    }

    /// Returns the inline Python source code if this payload is a Python script.
    #[must_use]
    pub fn python_code(&self) -> Option<&str> {
        match self {
            Self::PythonScript { code, .. } => Some(code.as_str()),
            Self::WorkspaceScript { request } => request.inline_code.as_deref(),
            Self::AgentWakeupPrompt { .. } => None,
        }
    }
}

/// Arguments for the `schedule` tool.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ScheduleToolArgs {
    /// Wakeup prompt delivered on expiry.
    #[serde(default)]
    pub prompt: String,
    /// Optional inline Python script (`monty`).
    #[serde(default)]
    pub python_code: Option<String>,
    /// Optional workspace script path.
    #[serde(default)]
    pub script_path: Option<String>,
    /// Optional structured payload.
    #[serde(default)]
    pub payload: Option<ScheduledPayload>,
    /// One-shot delay in seconds.
    #[serde(
        default,
        alias = "delay_secs",
        alias = "duration_seconds",
        alias = "duration_secs"
    )]
    pub delay_seconds: Option<u64>,
    /// One-shot RFC-3339 / ISO-8601 timestamp (`"2026-11-05T19:00:00Z"`) or unix-epoch milliseconds (`1793905200000` / `"1793905200000"`).
    #[serde(
        default,
        alias = "fire_at_unix_ms",
        alias = "fire_at_ms",
        alias = "fire_at",
        deserialize_with = "deserialize_optional_fire_at_spec"
    )]
    pub fire_at_iso: Option<String>,
    /// Recurring interval in seconds.
    #[serde(
        default,
        alias = "interval_secs",
        alias = "every_seconds",
        alias = "every_secs"
    )]
    pub interval_seconds: Option<u64>,
    /// 5-field POSIX cron expression.
    #[serde(default, alias = "cron", alias = "cron_expression")]
    pub cron_expr: Option<String>,
    /// Max recurring executions.
    #[serde(default)]
    pub max_iterations: Option<u32>,
    /// Cancel rule (`never`, `on_any_inbox_message`, `on_task_completed:<id>`).
    #[serde(default)]
    pub cancel_condition: Option<String>,
    /// Emit native OS notification.
    #[serde(default)]
    pub notify_user_os: bool,
    /// Optional RAM budget class (`"foreground_interactive"` or `"background_service"`, `L73.C.3`).
    #[serde(default)]
    pub ram_budget_class: Option<String>,
}

impl ScheduleToolArgs {
    /// Creates a one-shot delay schedule (`delay_seconds`, `prompt`).
    #[must_use]
    pub fn new_delay(delay_seconds: u64, prompt: impl Into<String>) -> Self {
        Self {
            delay_seconds: Some(delay_seconds),
            fire_at_iso: None,
            interval_seconds: None,
            cron_expr: None,
            max_iterations: None,
            prompt: prompt.into(),
            cancel_condition: None,
            notify_user_os: false,
            python_code: None,
            script_path: None,
            payload: None,
            ram_budget_class: None,
        }
    }

    /// Creates a recurring cron schedule (`cron_expr`, `prompt`).
    #[must_use]
    pub fn new_cron(cron_expr: impl Into<String>, prompt: impl Into<String>) -> Self {
        Self {
            delay_seconds: None,
            fire_at_iso: None,
            interval_seconds: None,
            cron_expr: Some(cron_expr.into()),
            max_iterations: None,
            prompt: prompt.into(),
            cancel_condition: None,
            notify_user_os: false,
            python_code: None,
            script_path: None,
            payload: None,
            ram_budget_class: None,
        }
    }

    /// Creates a recurring interval schedule (`interval_seconds`, `prompt`).
    #[must_use]
    pub fn new_interval(interval_seconds: u64, prompt: impl Into<String>) -> Self {
        Self {
            delay_seconds: None,
            fire_at_iso: None,
            interval_seconds: Some(interval_seconds),
            cron_expr: None,
            max_iterations: None,
            prompt: prompt.into(),
            cancel_condition: None,
            notify_user_os: false,
            python_code: None,
            script_path: None,
            payload: None,
            ram_budget_class: None,
        }
    }

    /// Resolves the strongly-typed [`ScheduledPayload`] for these schedule arguments (`L73.C.1`).
    #[must_use]
    pub fn resolved_payload(&self) -> ScheduledPayload {
        if let Some(ref p) = self.payload {
            return p.clone();
        }
        if let Some(ref code) = self.python_code {
            return ScheduledPayload::PythonScript {
                code: code.clone(),
                description: if self.prompt.is_empty() {
                    None
                } else {
                    Some(self.prompt.clone())
                },
            };
        }
        if let Some(ref rel_path) = self.script_path {
            return ScheduledPayload::WorkspaceScript {
                request: ScheduledWorkspaceScriptRequest {
                    root_id: "default".to_owned(),
                    rel_path: rel_path.clone(),
                    runner: "embedded_python".to_owned(),
                    args: Vec::new(),
                    inline_code: None,
                },
            };
        }
        ScheduledPayload::AgentWakeupPrompt {
            prompt: self.prompt.clone(),
        }
    }
}

/// Millisecond value of the UNIX epoch itself, reported when the system clock precedes it.
#[cfg(not(target_arch = "wasm32"))]
const UNIX_EPOCH_MS: u64 = 0;

/// Ceiling of the millisecond timestamp / duration domain (`u64::MAX` ms ≈ 584 million years).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const MAX_TIMESTAMP_MS: u64 = u64::MAX;

/// Converts `duration` to whole milliseconds, logging and clamping to [`MAX_TIMESTAMP_MS`] when the
/// span cannot be expressed by a `u64` millisecond counter; `what` names the measured span.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn duration_to_millis(duration: std::time::Duration, what: &'static str) -> u64 {
    match u64::try_from(duration.as_millis()) {
        Ok(ms) => ms,
        Err(err) => {
            tracing::error!(
                error = %err,
                what,
                secs = duration.as_secs(),
                "duration exceeds the u64 millisecond domain; clamped to MAX_TIMESTAMP_MS"
            );
            MAX_TIMESTAMP_MS
        }
    }
}

/// Monotonic or wall unix timestamp in milliseconds (`L72.B.3`, `L72.B.5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct UnixTimestampMs(pub u64);

impl UnixTimestampMs {
    /// Create timestamp from raw milliseconds since UNIX epoch.
    #[must_use]
    pub const fn new(ms: u64) -> Self {
        Self(ms)
    }

    /// Create timestamp from raw milliseconds (`from_raw`).
    #[must_use]
    pub const fn from_raw(ms: u64) -> Self {
        Self(ms)
    }

    /// Current wall clock timestamp in milliseconds.
    #[must_use]
    pub fn now() -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            let rounded = format!("{:.0}", js_sys::Date::now().max(0.0));
            let ms = match rounded.parse::<u64>() {
                Ok(val) => val,
                Err(err) => {
                    tracing::warn!(error = %err, raw = %rounded, "wasm Date::now() conversion failed");
                    0
                }
            };
            Self(ms)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let ms = match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
                Ok(since_epoch) => duration_to_millis(since_epoch, "wall clock since UNIX epoch"),
                Err(err) => {
                    tracing::error!(
                        error = %err,
                        "system clock is before the UNIX epoch; reporting the epoch itself"
                    );
                    UNIX_EPOCH_MS
                }
            };
            Self(ms)
        }
    }

    /// Raw millisecond value.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Monotonic clock instant in milliseconds (`L72.C.3`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct MonotonicInstant(pub u64);

impl MonotonicInstant {
    /// Creates a [`MonotonicInstant`] from raw elapsed milliseconds.
    #[must_use]
    pub const fn from_millis(ms: u64) -> Self {
        Self(ms)
    }

    /// Returns the raw monotonic millisecond counter.
    #[must_use]
    pub const fn as_millis(self) -> u64 {
        self.0
    }

    /// Samples the current host monotonic instant in milliseconds.
    #[must_use]
    pub fn now() -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            Self(UnixTimestampMs::now().as_u64())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let base = EPOCH.get_or_init(std::time::Instant::now);
            Self(duration_to_millis(
                base.elapsed(),
                "monotonic instant since process epoch",
            ))
        }
    }
}

/// Cross-platform OS lifecycle transition event for timer basis reconciliation (`L72.C.3`).
///
/// Covers iOS `0xdead10cc` suspend/resume, Android Doze/`onResume`, and Web `visibilitychange`/`bfcache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LifecycleTransition {
    /// Host entered OS suspend / background freeze at `(monotonic_ms, wall_unix_ms)`.
    Suspend {
        /// Monotonic clock reading when suspend began.
        monotonic_ms: u64,
        /// Wall-clock unix timestamp when suspend began.
        wall_unix_ms: u64,
    },
    /// Host resumed from OS suspend after `suspended_duration_ms` at `(monotonic_ms, wall_unix_ms)`.
    Resume {
        /// Monotonic clock reading upon resume (which may have paused during sleep).
        monotonic_ms: u64,
        /// Wall-clock unix timestamp upon resume.
        wall_unix_ms: u64,
        /// Elapsed real duration spent suspended in milliseconds.
        suspended_duration_ms: u64,
    },
    /// Host wall-clock jumped (NTP step, timezone change, or manual adjustment).
    WallClockJump {
        /// Monotonic clock reading when the jump was observed.
        monotonic_ms: u64,
        /// Previous wall-clock unix timestamp before the jump.
        previous_wall_unix_ms: u64,
        /// New wall-clock unix timestamp after the jump.
        new_wall_unix_ms: u64,
    },
}

/// Dual monotonic + wall-clock timer basis record (`L72.C.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduledTimerRecord {
    /// Underlying durable timer record (`timer_id`, `owner_run_id`, `fire_at_unix_ms`, `state`, etc.).
    pub durable: crate::durable::DurableTimerRecord,
    /// Monotonic clock basis when the timer was armed or re-armed (`L72.C.3`).
    pub armed_monotonic_ms: MonotonicInstant,
    /// Wall-clock unix timestamp when the timer was armed or re-armed (`L72.C.3`).
    pub armed_wall_unix_ms: u64,
    /// Intended delay from `armed_wall_unix_ms` to `fire_at_unix_ms` in milliseconds (`L72.C.3`).
    pub target_delay_ms: u64,
}
