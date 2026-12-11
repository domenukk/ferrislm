//! Single Source of Truth RFC 9110 §5.6.7 HTTP-date and `Retry-After` delay parser (`L104.E.1`).
//!
//! Strictly validates calendar month lengths (including Gregorian leap years), `00..=23` hours,
//! `00..=59` minutes, `00..=60` seconds, and the mandatory `"GMT"` timezone token.

#![forbid(unsafe_code)]

use std::time::Duration;

const TIMEZONE_GMT: &str = "GMT";
const MIN_HTTP_DATE_YEAR: i64 = 1970;
const MAX_HTTP_DATE_YEAR: i64 = 9999;
const MAX_HOUR: u64 = 23;
const MAX_MINUTE: u64 = 59;
const MAX_SECOND: u64 = 60;
const SECS_PER_MINUTE: u64 = 60;
const SECS_PER_HOUR: u64 = 3_600;
const SECS_PER_DAY: u64 = 86_400;
const MS_PER_SEC: u64 = 1_000;
const TWO_DIGIT_LEN: usize = 2;
const FOUR_DIGIT_LEN: usize = 4;

const fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

const fn max_days_in_month(year: i64, month: u32) -> Option<u32> {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => Some(31),
        4 | 6 | 9 | 11 => Some(30),
        2 => Some(if is_leap_year(year) { 29 } else { 28 }),
        _ => None,
    }
}

const fn is_valid_day_name(day_name: &str) -> bool {
    matches!(
        day_name.as_bytes(),
        b"Mon"
            | b"Tue"
            | b"Wed"
            | b"Thu"
            | b"Fri"
            | b"Sat"
            | b"Sun"
            | b"Monday"
            | b"Tuesday"
            | b"Wednesday"
            | b"Thursday"
            | b"Friday"
            | b"Saturday"
            | b"Sunday"
    )
}

const fn parse_month_token(token: &str) -> Option<u32> {
    match token.as_bytes() {
        b"Jan" => Some(1),
        b"Feb" => Some(2),
        b"Mar" => Some(3),
        b"Apr" => Some(4),
        b"May" => Some(5),
        b"Jun" => Some(6),
        b"Jul" => Some(7),
        b"Aug" => Some(8),
        b"Sep" => Some(9),
        b"Oct" => Some(10),
        b"Nov" => Some(11),
        b"Dec" => Some(12),
        _ => None,
    }
}

const fn days_from_civil(year: i64, month: u32, day: u32) -> Option<u64> {
    let m = month as i64;
    let d = day as i64;
    let y = if m <= 2 { year - 1 } else { year };
    let era = (if y >= 0 { y } else { y - 399 }).div_euclid(400);
    let yoe = y - era * 400;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2).div_euclid(5) + d - 1;
    let doe = yoe * 365 + yoe.div_euclid(4) - yoe.div_euclid(100) + doy;
    let days_since_epoch = era * 146_097 + doe - 719_468;
    if days_since_epoch < 0 {
        None
    } else {
        Some(days_since_epoch.cast_unsigned())
    }
}

fn parse_ascii_uint(raw: &str, expected_digits: Option<usize>) -> Option<u64> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if let Some(len) = expected_digits
        && raw.len() != len
    {
        return None;
    }
    match raw.parse::<u64>() {
        Ok(v) => Some(v),
        Err(err) => {
            tracing::trace!(error = %err, raw, "HTTP-date integer overflow");
            None
        }
    }
}

/// Parse an RFC 9110 §5.6.7 HTTP-date (`"Sun, 06 Nov 1994 08:49:37 GMT"`) into Unix epoch milliseconds.
///
/// Rejects impossible calendar dates (such as `31 Feb`, `31 Apr`, or `29 Feb` on non-leap years),
/// out-of-range clock components (`hour >= 24`, `minute >= 60`, `second > 60`), non-`GMT` zones,
/// and extra trailing tokens.
#[must_use]
pub fn parse_rfc9110_http_date_epoch_ms(date_str: &str) -> Option<u64> {
    let trimmed = date_str.trim();
    if trimmed.is_empty() {
        return None;
    }
    let after_comma = if let Some((day_name, rest)) = trimmed.split_once(',') {
        if !is_valid_day_name(day_name.trim()) {
            return None;
        }
        rest.trim()
    } else {
        return None;
    };

    let mut fields = after_comma.split_ascii_whitespace();
    let day_tok = fields.next()?;
    let month_tok = fields.next()?;
    let year_tok = fields.next()?;
    let time_tok = fields.next()?;
    let tz_tok = fields.next()?;
    if fields.next().is_some() {
        return None;
    }

    if tz_tok != TIMEZONE_GMT {
        return None;
    }
    if day_tok.is_empty() || day_tok.len() > TWO_DIGIT_LEN {
        return None;
    }
    let day_u64 = parse_ascii_uint(day_tok, None)?;
    let day = match u32::try_from(day_u64) {
        Ok(d) => d,
        Err(err) => {
            tracing::trace!(error = %err, "HTTP-date day overflowed u32");
            return None;
        }
    };
    let month = parse_month_token(month_tok)?;
    let year_u64 = parse_ascii_uint(year_tok, Some(FOUR_DIGIT_LEN))?;
    let year = match i64::try_from(year_u64) {
        Ok(y) => y,
        Err(err) => {
            tracing::trace!(error = %err, "HTTP-date year overflowed i64");
            return None;
        }
    };
    if !(MIN_HTTP_DATE_YEAR..=MAX_HTTP_DATE_YEAR).contains(&year) {
        return None;
    }
    let max_day = max_days_in_month(year, month)?;
    if day == 0 || day > max_day {
        return None;
    }

    let mut hms_iter = time_tok.split(':');
    let h_str = hms_iter.next()?;
    let m_str = hms_iter.next()?;
    let s_str = hms_iter.next()?;
    if hms_iter.next().is_some() {
        return None;
    }

    let hour = parse_ascii_uint(h_str, Some(TWO_DIGIT_LEN))?;
    let minute = parse_ascii_uint(m_str, Some(TWO_DIGIT_LEN))?;
    let second = parse_ascii_uint(s_str, Some(TWO_DIGIT_LEN))?;
    if hour > MAX_HOUR || minute > MAX_MINUTE || second > MAX_SECOND {
        return None;
    }

    let days = days_from_civil(year, month, day)?;
    let total_secs = days
        .saturating_mul(SECS_PER_DAY)
        .saturating_add(hour.saturating_mul(SECS_PER_HOUR))
        .saturating_add(minute.saturating_mul(SECS_PER_MINUTE))
        .saturating_add(second);
    Some(total_secs.saturating_mul(MS_PER_SEC))
}

fn clamp_delay(delay_ms: u64, max_retry_duration_ms: Option<u64>) -> u64 {
    match max_retry_duration_ms {
        Some(cap) => delay_ms.min(cap),
        None => delay_ms,
    }
}

/// Compute a `Retry-After` delay in milliseconds from delta-seconds or an RFC 9110 HTTP-date.
#[must_use]
pub fn compute_retry_after_delay_ms(
    raw_header: &str,
    now_epoch_ms: u64,
    max_retry_duration_ms: Option<u64>,
) -> Option<u64> {
    let trimmed = raw_header.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return match trimmed.parse::<u64>() {
            Ok(secs) => Some(clamp_delay(
                secs.saturating_mul(MS_PER_SEC),
                max_retry_duration_ms,
            )),
            Err(err) => {
                tracing::trace!(error = %err, trimmed, "Retry-After integer overflowed u64");
                Some(clamp_delay(u64::MAX, max_retry_duration_ms))
            }
        };
    }
    match trimmed.parse::<f64>() {
        Ok(secs_f) if secs_f.is_finite() && secs_f >= 0.0 => {
            let ceil_ms_f = (secs_f * 1_000.0).ceil();
            let ms = match Duration::try_from_secs_f64(ceil_ms_f / 1_000.0) {
                Ok(dur) => match u64::try_from(dur.as_millis()) {
                    Ok(v) => v,
                    Err(err) => {
                        tracing::trace!(error = %err, "Retry-After millis overflowed u64");
                        u64::MAX
                    }
                },
                Err(err) => {
                    tracing::trace!(error = %err, "Retry-After float overflowed Duration");
                    u64::MAX
                }
            };
            return Some(clamp_delay(ms, max_retry_duration_ms));
        }
        Ok(_) => return None,
        Err(err) => {
            tracing::trace!(error = %err, trimmed, "Retry-After is not numeric; trying RFC 9110 HTTP-date");
        }
    }
    let target_epoch_ms = parse_rfc9110_http_date_epoch_ms(trimmed)?;
    let delta_ms = target_epoch_ms.saturating_sub(now_epoch_ms);
    Some(clamp_delay(delta_ms, max_retry_duration_ms))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc9110_http_date_validates_calendar_days_leap_years_and_gmt() {
        assert_eq!(
            parse_rfc9110_http_date_epoch_ms("Sun, 06 Nov 1994 08:49:37 GMT"),
            Some(784_111_777_000)
        );
        assert!(parse_rfc9110_http_date_epoch_ms("Thu, 29 Feb 2024 12:00:00 GMT").is_some());
        assert!(parse_rfc9110_http_date_epoch_ms("Mon, 29 Feb 2028 23:59:59 GMT").is_some());

        // Impossible calendar days & non-leap Feb 29 rejected
        assert_eq!(
            parse_rfc9110_http_date_epoch_ms("Sun, 31 Feb 2027 08:49:37 GMT"),
            None
        );
        assert_eq!(
            parse_rfc9110_http_date_epoch_ms("Mon, 29 Feb 2027 08:49:37 GMT"),
            None
        );
        assert_eq!(
            parse_rfc9110_http_date_epoch_ms("Wed, 31 Apr 2027 08:49:37 GMT"),
            None
        );
        assert_eq!(
            parse_rfc9110_http_date_epoch_ms("Wed, 31 Sep 2027 08:49:37 GMT"),
            None
        );
        // Out-of-bounds clock & non-GMT rejected
        assert_eq!(
            parse_rfc9110_http_date_epoch_ms("Sun, 06 Nov 2027 24:00:00 GMT"),
            None
        );
        assert_eq!(
            parse_rfc9110_http_date_epoch_ms("Sun, 06 Nov 2027 08:60:00 GMT"),
            None
        );
        assert_eq!(
            parse_rfc9110_http_date_epoch_ms("Sun, 06 Nov 2027 08:49:61 GMT"),
            None
        );
        assert_eq!(
            parse_rfc9110_http_date_epoch_ms("Sun, 06 Nov 2027 08:49:37 UTC"),
            None
        );
        assert_eq!(
            parse_rfc9110_http_date_epoch_ms("Sun, 06 Nov 2027 08:49:37 PST"),
            None
        );
        assert_eq!(
            parse_rfc9110_http_date_epoch_ms("06 Nov 2027 08:49:37 GMT"),
            None
        );
    }
}
