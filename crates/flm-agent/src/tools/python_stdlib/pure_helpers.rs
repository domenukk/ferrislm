#![forbid(unsafe_code)]
//! Pure (filesystem-independent) Python standard library helpers for the embedded `monty` VM.
//!
//! Aligns `hashlib` (raw bytes + genuine SHA-1/SHA-256/MD5), `time.strftime`, `fromisoformat`,
//! monotonic-entropy `uuid.uuid4`, POSIX `os.path.basename`/`dirname`/`abspath`, and builtin
//! `dir([obj])` with `CPython` semantics.

use std::{
    collections::BTreeSet,
    path::{Component, Path},
    sync::atomic::{AtomicU64, Ordering},
};

use flm_box::{compute_rfc1321_md5_hex, compute_sha1_hex};
use flm_common::Clock;
use monty_types::{ExcType, MontyException, MontyObject, unstable::MontyNode};
use sha2::{Digest, Sha256};

use super::python_stdlib_fs::{
    PATH_SEPARATOR_CHAR, PATH_SEPARATOR_STR, VIRTUAL_WORKSPACE_PREFIX, VIRTUAL_WORKSPACE_ROOT,
};
use crate::tools::clock::{SECS_PER_DAY, civil_from_days};

const UUID_V4_VERSION_NIBBLE_MASK: u8 = 0x0f;
const UUID_RFC4122_VARIANT_MASK: u8 = 0x3f;
const UUID_RFC4122_VARIANT_BITS: u8 = 0x80;
const SECS_PER_DAY_I64: i64 = 86_400;
const SECS_PER_HOUR_I64: i64 = 3_600;
const SECS_PER_MINUTE_I64: i64 = 60;
const MAX_ISO_FRACTION_DIGITS: usize = 6;

static UUID_SEQUENCE_COUNTER: AtomicU64 = AtomicU64::new(1);

const WEEKDAY_ABBR: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const WEEKDAY_FULL: [&str; 7] = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
];
const MONTH_ABBR: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];
const MONTH_FULL: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
const DAYS_BEFORE_MONTH_COMMON: [u32; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
const DAYS_IN_MONTH_COMMON: [u32; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];

const DICT_DIR_METHODS: &[&str] = &[
    "clear",
    "copy",
    "fromkeys",
    "get",
    "items",
    "keys",
    "pop",
    "popitem",
    "setdefault",
    "update",
    "values",
];
const LIST_DIR_METHODS: &[&str] = &[
    "append", "clear", "copy", "count", "extend", "index", "insert", "pop", "remove", "reverse",
    "sort",
];
const TUPLE_DIR_METHODS: &[&str] = &["count", "index"];
const SET_DIR_METHODS: &[&str] = &[
    "add",
    "clear",
    "copy",
    "difference",
    "difference_update",
    "discard",
    "intersection",
    "intersection_update",
    "isdisjoint",
    "issubset",
    "issuperset",
    "pop",
    "remove",
    "symmetric_difference",
    "symmetric_difference_update",
    "union",
    "update",
];
const FROZENSET_DIR_METHODS: &[&str] = &[
    "copy",
    "difference",
    "intersection",
    "isdisjoint",
    "issubset",
    "issuperset",
    "symmetric_difference",
    "union",
];
const STR_DIR_METHODS: &[&str] = &[
    "capitalize",
    "casefold",
    "center",
    "count",
    "encode",
    "endswith",
    "expandtabs",
    "find",
    "format",
    "index",
    "isalnum",
    "isalpha",
    "isascii",
    "isdecimal",
    "isdigit",
    "isidentifier",
    "islower",
    "isnumeric",
    "isprintable",
    "isspace",
    "istitle",
    "isupper",
    "join",
    "ljust",
    "lower",
    "lstrip",
    "partition",
    "removeprefix",
    "removesuffix",
    "replace",
    "rfind",
    "rindex",
    "rjust",
    "rpartition",
    "rsplit",
    "rstrip",
    "split",
    "splitlines",
    "startswith",
    "strip",
    "swapcase",
    "title",
    "upper",
    "zfill",
];
const BYTES_DIR_METHODS: &[&str] = &[
    "capitalize",
    "center",
    "count",
    "decode",
    "endswith",
    "find",
    "fromhex",
    "hex",
    "index",
    "isalnum",
    "isalpha",
    "isascii",
    "isdigit",
    "islower",
    "isspace",
    "istitle",
    "isupper",
    "join",
    "ljust",
    "lower",
    "lstrip",
    "partition",
    "removeprefix",
    "removesuffix",
    "replace",
    "rfind",
    "rindex",
    "rjust",
    "rpartition",
    "rsplit",
    "rstrip",
    "split",
    "splitlines",
    "startswith",
    "strip",
    "swapcase",
    "title",
    "upper",
    "zfill",
];
const INT_DIR_METHODS: &[&str] = &[
    "as_integer_ratio",
    "bit_count",
    "bit_length",
    "conjugate",
    "denominator",
    "from_bytes",
    "imag",
    "is_integer",
    "numerator",
    "real",
    "to_bytes",
];
const FLOAT_DIR_METHODS: &[&str] = &[
    "as_integer_ratio",
    "conjugate",
    "fromhex",
    "hex",
    "imag",
    "is_integer",
    "real",
];
const DEFAULT_GLOBAL_DIR_NAMES: &[&str] = &[
    "__builtins__",
    "__name__",
    "abs",
    "all",
    "any",
    "bool",
    "bytearray",
    "bytes",
    "callable",
    "chr",
    "dict",
    "dir",
    "divmod",
    "enumerate",
    "eval",
    "exec",
    "filter",
    "float",
    "getattr",
    "globals",
    "hasattr",
    "hash",
    "hex",
    "inputs",
    "int",
    "isinstance",
    "len",
    "list",
    "locals",
    "map",
    "max",
    "min",
    "next",
    "open",
    "ord",
    "pow",
    "print",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "setattr",
    "sorted",
    "str",
    "sum",
    "tools",
    "tuple",
    "type",
    "vars",
    "zip",
];

/// Supported cryptographic digest algorithms exposed by the sandboxed `hashlib` shim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HashAlgorithm {
    /// FIPS 180-4 SHA-256.
    Sha256,
    /// FIPS 180-4 SHA-1.
    Sha1,
    /// RFC 1321 MD5.
    Md5,
}

/// Extracts raw bytes from a `bytes` or `str` [`MontyObject`] without lossy UTF-8 replacement.
pub(crate) fn extract_monty_raw_bytes(obj: &MontyObject) -> Result<&[u8], MontyException> {
    match obj.as_ref().node_ref() {
        MontyNode::Bytes(raw) => Ok(raw.as_slice()),
        MontyNode::String(text) => Ok(text.as_bytes()),
        MontyNode::None => Ok(&[]),
        _ => Err(MontyException::new(
            ExcType::TypeError,
            Some(format!(
                "expected bytes or str for digest input, got {}",
                obj.type_name()
            )),
        )),
    }
}

/// Computes a lowercase hex digest for `algo` from `args[0]` (empty slice when omitted).
pub(crate) fn compute_hash_hex(
    algo: HashAlgorithm,
    args: &[MontyObject],
) -> Result<MontyObject, MontyException> {
    let bytes = match args.first() {
        Some(arg) => extract_monty_raw_bytes(arg)?,
        None => &[],
    };
    let hex_digest = match algo {
        HashAlgorithm::Sha256 => {
            let mut hasher = Sha256::new();
            hasher.update(bytes);
            hex::encode(hasher.finalize())
        }
        HashAlgorithm::Sha1 => compute_sha1_hex(bytes),
        HashAlgorithm::Md5 => compute_rfc1321_md5_hex(bytes),
    };
    Ok(MontyObject::string(hex_digest))
}

/// Generates a unique RFC 4122 version-4 UUID string using wall-clock time plus an atomic sequence
/// counter mixed through SHA-256 so same-millisecond calls never collide.
#[must_use]
pub(crate) fn generate_uuid4_string() -> String {
    let ms = Clock::now_epoch_ms();
    let seq = UUID_SEQUENCE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut hasher = Sha256::new();
    hasher.update(b"flm-monty-uuid4-v1:");
    hasher.update(ms.to_le_bytes());
    hasher.update(seq.to_le_bytes());
    hasher.update(std::process::id().to_le_bytes());
    let digest = hasher.finalize();
    let &[
        b0,
        b1,
        b2,
        b3,
        b4,
        b5,
        b6,
        b7,
        b8,
        b9,
        b10,
        b11,
        b12,
        b13,
        b14,
        b15,
        ..,
    ] = digest.as_slice()
    else {
        return String::new();
    };
    format!(
        "{b0:02x}{b1:02x}{b2:02x}{b3:02x}-{b4:02x}{b5:02x}-4{:01x}{b7:02x}-{:02x}{b9:02x}-{b10:02x}{b11:02x}{b12:02x}{b13:02x}{b14:02x}{b15:02x}",
        b6 & UUID_V4_VERSION_NIBBLE_MASK,
        (b8 & UUID_RFC4122_VARIANT_MASK) | UUID_RFC4122_VARIANT_BITS,
    )
}

/// `CPython` `posixpath.basename` semantics (`"/foo/bar/" -> ""`, `"/foo/bar" -> "bar"`).
#[must_use]
pub(crate) fn posix_basename(p: &str) -> String {
    match p.rfind(PATH_SEPARATOR_CHAR) {
        Some(idx) => p
            .get(idx.saturating_add(1)..)
            .map_or_else(String::new, str::to_owned),
        None => p.to_owned(),
    }
}

/// `CPython` `posixpath.dirname` semantics (`"/foo/bar/" -> "/foo/bar"`, `"/foo/bar" -> "/foo"`,
/// `"/" -> "/"`, `"foo" -> ""`).
#[must_use]
pub(crate) fn posix_dirname(p: &str) -> String {
    let Some(idx) = p.rfind(PATH_SEPARATOR_CHAR) else {
        return String::new();
    };
    let head = p.get(..idx.saturating_add(1)).unwrap_or("");
    if head.bytes().all(|b| b == b'/') {
        return head.to_owned();
    }
    head.trim_end_matches(PATH_SEPARATOR_CHAR).to_owned()
}

/// Resolves a virtual relative or absolute path against `cwd_display` inside `/workspace`,
/// avoiding double `/workspace/workspace/...` prefixes.
#[must_use]
pub(crate) fn resolve_virtual_abspath(raw: &str, cwd_display: &str) -> String {
    let combined = if raw.starts_with(PATH_SEPARATOR_CHAR) {
        raw.to_owned()
    } else if cwd_display.ends_with(PATH_SEPARATOR_CHAR) {
        format!("{cwd_display}{raw}")
    } else {
        format!("{cwd_display}/{raw}")
    };
    let stripped = combined
        .strip_prefix(VIRTUAL_WORKSPACE_PREFIX)
        .or_else(|| (combined == VIRTUAL_WORKSPACE_ROOT).then_some(""))
        .unwrap_or(combined.as_str());
    let mut parts: Vec<String> = Vec::new();
    for comp in Path::new(stripped).components() {
        match comp {
            Component::ParentDir => {
                drop(parts.pop());
            }
            Component::Normal(seg) => parts.push(seg.to_string_lossy().into_owned()),
            Component::RootDir | Component::CurDir | Component::Prefix(_) => {}
        }
    }
    if parts.is_empty() {
        VIRTUAL_WORKSPACE_ROOT.to_owned()
    } else {
        format!(
            "{VIRTUAL_WORKSPACE_PREFIX}{}",
            parts.join(PATH_SEPARATOR_STR)
        )
    }
}

const fn is_leap_year(year: i64) -> bool {
    (year.rem_euclid(4) == 0 && year.rem_euclid(100) != 0) || year.rem_euclid(400) == 0
}

fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let m_adj = if month > 2 {
        i64::from(month - 3)
    } else {
        i64::from(month + 9)
    };
    let doy = (153 * m_adj + 2).div_euclid(5) + i64::from(day) - 1;
    let doe = yoe * 365 + yoe.div_euclid(4) - yoe.div_euclid(100) + doy;
    era * 146_097 + doe - 719_468
}

fn append_fmt(out: &mut String, args: std::fmt::Arguments<'_>) {
    if let Err(err) = std::fmt::Write::write_fmt(out, args) {
        tracing::warn!(error = %err, "in-memory strftime formatting failed");
    }
}

/// Formats `epoch_secs` (UTC) according to standard `CPython` `time.strftime` directives.
#[must_use]
pub(crate) fn format_strftime_utc(fmt_spec: &str, epoch_secs: i64) -> String {
    let days = epoch_secs.div_euclid(SECS_PER_DAY_I64);
    let sec_of_day = epoch_secs.rem_euclid(SECS_PER_DAY_I64);
    let hour = sec_of_day.div_euclid(SECS_PER_HOUR_I64);
    let minute = (sec_of_day % SECS_PER_HOUR_I64).div_euclid(SECS_PER_MINUTE_I64);
    let second = sec_of_day % SECS_PER_MINUTE_I64;
    let (year, month, day) = civil_from_days(days);
    // 1970-01-01 was Thursday (index 4 in Sun=0..Sat=6).
    let wday_sun0: usize = match (days + 4).rem_euclid(7) {
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        5 => 5,
        6 => 6,
        _ => 0,
    };
    let iso_wday = if wday_sun0 == 0 { 7 } else { wday_sun0 };
    let month_idx: usize = match month {
        1 => 0,
        2 => 1,
        3 => 2,
        4 => 3,
        5 => 4,
        6 => 5,
        7 => 6,
        8 => 7,
        9 => 8,
        10 => 9,
        11 => 10,
        _ => 11,
    };
    let leap_bonus = u32::from(month > 2 && is_leap_year(i64::from(year)));
    let base_yday = match DAYS_BEFORE_MONTH_COMMON.get(month_idx) {
        Some(&base) => base,
        None => 0,
    };
    let yday = base_yday.saturating_add(day).saturating_add(leap_bonus);
    let hour12 = match hour % 12 {
        0 => 12,
        other => other,
    };

    let mut out = String::with_capacity(fmt_spec.len().saturating_add(16));
    let mut chars = fmt_spec.chars();
    while let Some(ch) = chars.next() {
        if ch != '%' {
            out.push(ch);
            continue;
        }
        let Some(code) = chars.next() else {
            out.push('%');
            break;
        };
        match code {
            'Y' => append_fmt(&mut out, format_args!("{year:04}")),
            'y' => append_fmt(&mut out, format_args!("{:02}", year.rem_euclid(100))),
            'm' => append_fmt(&mut out, format_args!("{month:02}")),
            'd' => append_fmt(&mut out, format_args!("{day:02}")),
            'H' => append_fmt(&mut out, format_args!("{hour:02}")),
            'I' => append_fmt(&mut out, format_args!("{hour12:02}")),
            'M' => append_fmt(&mut out, format_args!("{minute:02}")),
            'S' => append_fmt(&mut out, format_args!("{second:02}")),
            'p' => out.push_str(if hour < 12 { "AM" } else { "PM" }),
            'a' => out.push_str(WEEKDAY_ABBR.get(wday_sun0).copied().unwrap_or("")),
            'A' => out.push_str(WEEKDAY_FULL.get(wday_sun0).copied().unwrap_or("")),
            'b' | 'h' => out.push_str(MONTH_ABBR.get(month_idx).copied().unwrap_or("")),
            'B' => out.push_str(MONTH_FULL.get(month_idx).copied().unwrap_or("")),
            'w' => append_fmt(&mut out, format_args!("{wday_sun0}")),
            'u' => append_fmt(&mut out, format_args!("{iso_wday}")),
            'j' => append_fmt(&mut out, format_args!("{yday:03}")),
            's' => append_fmt(&mut out, format_args!("{epoch_secs}")),
            'F' => append_fmt(&mut out, format_args!("{year:04}-{month:02}-{day:02}")),
            'T' => append_fmt(&mut out, format_args!("{hour:02}:{minute:02}:{second:02}")),
            'Z' => out.push_str("UTC"),
            'z' => out.push_str("+0000"),
            '%' => out.push('%'),
            other => {
                out.push('%');
                out.push(other);
            }
        }
    }
    out
}

/// Extracts optional Unix epoch seconds from `args[1]` (float or int), defaulting to `now`.
pub(crate) fn extract_strftime_epoch_secs(args: &[MontyObject]) -> Result<i64, MontyException> {
    let now_i64 = || {
        let now_secs = Clock::now_epoch_ms().div_euclid(1_000);
        i64::try_from(now_secs).map_err(|err| {
            MontyException::new(
                ExcType::OverflowError,
                Some(format!("clock timestamp overflow: {err}")),
            )
        })
    };
    let Some(ts_arg) = args.get(1) else {
        return now_i64();
    };
    if matches!(ts_arg.as_ref().node_ref(), MontyNode::None) {
        return now_i64();
    }
    if let Some(i) = ts_arg.as_ref().as_int() {
        return Ok(i);
    }
    if let Some(f) = ts_arg.as_ref().as_float() {
        if !f.is_finite() {
            return Err(MontyException::new(
                ExcType::ValueError,
                Some("timestamp must be finite".to_owned()),
            ));
        }
        return format!("{:.0}", f.floor()).parse::<i64>().map_err(|err| {
            MontyException::new(
                ExcType::OverflowError,
                Some(format!("timestamp out of range: {err}")),
            )
        });
    }
    Err(MontyException::new(
        ExcType::TypeError,
        Some(format!(
            "time.strftime() timestamp must be int or float, got {}",
            ts_arg.type_name()
        )),
    ))
}

fn parse_u32_exact(src: &str, expected_len: usize, raw: &str) -> Result<u32, MontyException> {
    if src.len() != expected_len || !src.bytes().all(|b| b.is_ascii_digit()) {
        return Err(invalid_iso_err(raw));
    }
    src.parse::<u32>().map_err(|_err| invalid_iso_err(raw))
}

fn invalid_iso_err(raw: &str) -> MontyException {
    MontyException::new(
        ExcType::ValueError,
        Some(format!("Invalid isoformat string: '{raw}'")),
    )
}

/// Parses an ISO-8601 date or datetime string (`YYYY-MM-DD[T| HH:MM[:SS[.ffffff]][Z|±HH:MM]]`)
/// into Unix epoch seconds, raising `ValueError` on malformed inputs.
pub(crate) fn parse_iso8601_to_epoch_secs(raw: &str) -> Result<f64, MontyException> {
    let trimmed = raw.trim();
    let (date_str, time_and_tz) = match trimmed.find(['T', 't', ' ']) {
        Some(idx) => {
            let d = trimmed.get(..idx).ok_or_else(|| invalid_iso_err(raw))?;
            let t = trimmed
                .get(idx.saturating_add(1)..)
                .ok_or_else(|| invalid_iso_err(raw))?;
            (d, Some(t))
        }
        None => (trimmed, None),
    };
    let date_parts: Vec<&str> = date_str.split('-').collect();
    let [y_str, m_str, d_str] = date_parts.as_slice() else {
        return Err(invalid_iso_err(raw));
    };
    let year = i64::from(parse_u32_exact(y_str, 4, raw)?);
    let month = parse_u32_exact(m_str, 2, raw)?;
    let day = parse_u32_exact(d_str, 2, raw)?;
    if !(1..=12).contains(&month) {
        return Err(invalid_iso_err(raw));
    }
    let month_idx = usize::try_from(month - 1).map_err(|_err| invalid_iso_err(raw))?;
    let max_day = DAYS_IN_MONTH_COMMON
        .get(month_idx)
        .copied()
        .unwrap_or(31)
        .saturating_add(u32::from(month == 2 && is_leap_year(year)));
    if day < 1 || day > max_day {
        return Err(invalid_iso_err(raw));
    }
    let days = days_from_civil(year, month, day);
    let mut total_secs =
        days.saturating_mul(i64::try_from(SECS_PER_DAY).unwrap_or(SECS_PER_DAY_I64));
    let mut frac_secs = 0.0_f64;

    if let Some(rest) = time_and_tz {
        let (time_no_tz, tz_offset_secs) = split_iso_timezone(rest, raw)?;
        let (hms_part, frac_part) = match time_no_tz.split_once('.') {
            Some((hms, frac)) => (hms, Some(frac)),
            None => (time_no_tz, None),
        };
        let t_parts: Vec<&str> = hms_part.split(':').collect();
        let (h_str, min_str, sec_opt) = match t_parts.as_slice() {
            [h, m] => (*h, *m, None),
            [h, m, s] => (*h, *m, Some(*s)),
            _ => return Err(invalid_iso_err(raw)),
        };
        let hour = parse_u32_exact(h_str, 2, raw)?;
        let minute = parse_u32_exact(min_str, 2, raw)?;
        let second = match sec_opt {
            Some(sec_str) => parse_u32_exact(sec_str, 2, raw)?,
            None => 0,
        };
        if hour > 23 || minute > 59 || second > 59 {
            return Err(invalid_iso_err(raw));
        }
        if let Some(frac) = frac_part {
            if frac.is_empty() || !frac.bytes().all(|b| b.is_ascii_digit()) {
                return Err(invalid_iso_err(raw));
            }
            let clamped = frac
                .get(..frac.len().min(MAX_ISO_FRACTION_DIGITS))
                .unwrap_or("");
            let padded = format!("{clamped:0<MAX_ISO_FRACTION_DIGITS$}");
            let micros = padded.parse::<u32>().map_err(|_err| invalid_iso_err(raw))?;
            frac_secs = f64::from(micros) / 1_000_000.0;
        }
        total_secs = total_secs
            .saturating_add(i64::from(hour) * SECS_PER_HOUR_I64)
            .saturating_add(i64::from(minute) * SECS_PER_MINUTE_I64)
            .saturating_add(i64::from(second))
            .saturating_sub(tz_offset_secs);
    }

    let whole_days = i32::try_from(total_secs.div_euclid(SECS_PER_DAY_I64))
        .map_err(|_err| invalid_iso_err(raw))?;
    let rem_secs = i32::try_from(total_secs.rem_euclid(SECS_PER_DAY_I64))
        .map_err(|_err| invalid_iso_err(raw))?;
    Ok(f64::from(whole_days) * 86_400.0 + f64::from(rem_secs) + frac_secs)
}

fn split_iso_timezone<'a>(rest: &'a str, raw: &str) -> Result<(&'a str, i64), MontyException> {
    if let Some(stripped) = rest.strip_suffix(['Z', 'z']) {
        return Ok((stripped, 0));
    }
    if let Some(sign_pos) = rest.rfind(['+', '-']) {
        let sign: i64 = if rest.as_bytes().get(sign_pos) == Some(&b'-') {
            -1
        } else {
            1
        };
        let time_part = rest.get(..sign_pos).ok_or_else(|| invalid_iso_err(raw))?;
        let tz_part = rest
            .get(sign_pos.saturating_add(1)..)
            .ok_or_else(|| invalid_iso_err(raw))?;
        let (tz_h, tz_m) = match tz_part.split_once(':') {
            Some((h, m)) => (parse_u32_exact(h, 2, raw)?, parse_u32_exact(m, 2, raw)?),
            None if tz_part.len() == 4 => (
                parse_u32_exact(tz_part.get(..2).unwrap_or(""), 2, raw)?,
                parse_u32_exact(tz_part.get(2..).unwrap_or(""), 2, raw)?,
            ),
            None => return Err(invalid_iso_err(raw)),
        };
        if tz_h > 23 || tz_m > 59 {
            return Err(invalid_iso_err(raw));
        }
        let offset =
            sign * (i64::from(tz_h) * SECS_PER_HOUR_I64 + i64::from(tz_m) * SECS_PER_MINUTE_I64);
        return Ok((time_part, offset));
    }
    Ok((rest, 0))
}

/// Implements `CPython`'s `dir([object])` builtin for Monty objects.
///
/// Note: across the host suspension boundary, `monty 1.7.0` populates `ClassInstance.attrs`,
/// `Module.attrs`, `NamedTuple.field_names`, and host-defined `ClassType.attrs`, while exporting
/// sandbox-defined `ClassType.attrs` as empty (`object_bridge.rs::sandbox_class_node`).
pub(crate) fn compute_python_dir(args: &[MontyObject]) -> Result<MontyObject, MontyException> {
    if args.len() > 1 {
        return Err(MontyException::new(
            ExcType::TypeError,
            Some(format!(
                "dir expected at most 1 argument, got {}",
                args.len()
            )),
        ));
    }
    let mut names = BTreeSet::<String>::new();
    let Some(target) = args.first() else {
        for &builtin in DEFAULT_GLOBAL_DIR_NAMES {
            names.insert(builtin.to_owned());
        }
        return Ok(MontyObject::list(
            names.into_iter().map(MontyObject::string),
        ));
    };
    let obj_ref = target.as_ref();
    match obj_ref.node_ref() {
        MontyNode::ClassInstance { class_type, .. } => {
            if let Some(pairs) = obj_ref.pairs() {
                for (k, _) in pairs {
                    if let Some(s) = k.as_str() {
                        names.insert(s.to_owned());
                    }
                }
            }
            if let Some(cls_pairs) = obj_ref.class_pairs(*class_type) {
                for (k, _) in cls_pairs {
                    if let Some(s) = k.as_str() {
                        names.insert(s.to_owned());
                    }
                }
            }
        }
        MontyNode::ClassType(_) | MontyNode::Module { .. } => {
            if let Some(pairs) = obj_ref.pairs() {
                for (k, _) in pairs {
                    if let Some(s) = k.as_str() {
                        names.insert(s.to_owned());
                    }
                }
            }
        }
        MontyNode::Dict(_) => {
            for &m in DICT_DIR_METHODS {
                names.insert(m.to_owned());
            }
        }
        MontyNode::List(_) => {
            for &m in LIST_DIR_METHODS {
                names.insert(m.to_owned());
            }
        }
        MontyNode::Tuple(_) | MontyNode::NamedTuple { .. } => {
            for &m in TUPLE_DIR_METHODS {
                names.insert(m.to_owned());
            }
            if let MontyNode::NamedTuple { field_names, .. } = obj_ref.node_ref() {
                for f in field_names {
                    names.insert(f.clone());
                }
            }
        }
        MontyNode::Set(_) => {
            for &m in SET_DIR_METHODS {
                names.insert(m.to_owned());
            }
        }
        MontyNode::FrozenSet(_) => {
            for &m in FROZENSET_DIR_METHODS {
                names.insert(m.to_owned());
            }
        }
        MontyNode::String(_) => {
            for &m in STR_DIR_METHODS {
                names.insert(m.to_owned());
            }
        }
        MontyNode::Bytes(_) => {
            for &m in BYTES_DIR_METHODS {
                names.insert(m.to_owned());
            }
        }
        MontyNode::Int(_) | MontyNode::BigInt(_) | MontyNode::Bool(_) => {
            for &m in INT_DIR_METHODS {
                names.insert(m.to_owned());
            }
        }
        MontyNode::Float(_) => {
            for &m in FLOAT_DIR_METHODS {
                names.insert(m.to_owned());
            }
        }
        _ => {}
    }
    Ok(MontyObject::list(
        names.into_iter().map(MontyObject::string),
    ))
}

/// Handles pure (filesystem-independent) stdlib host functions (`os.path.*`, `os.getenv`,
/// `hashlib`, `time`, `uuid`, `dir`) shared between `PythonTool` and `MontyBoxCommandHandler`.
pub(crate) fn try_handle_pure_stdlib_function(
    host_fn: super::StdlibHostFunction,
    args: &[MontyObject],
    cwd_display: &str,
) -> Option<Result<MontyObject, MontyException>> {
    use super::StdlibHostFunction;
    use crate::tools::python_vfs::extract_monty_str;

    match host_fn {
        StdlibHostFunction::OsPathJoin => {
            let mut joined = String::new();
            for arg in args {
                if let Some(part) = extract_monty_str(arg) {
                    if part.is_empty() {
                        continue;
                    }
                    if part.starts_with(PATH_SEPARATOR_CHAR) || joined.is_empty() {
                        joined = part;
                    } else if joined.ends_with(PATH_SEPARATOR_CHAR) {
                        joined.push_str(&part);
                    } else {
                        joined.push(PATH_SEPARATOR_CHAR);
                        joined.push_str(&part);
                    }
                }
            }
            Some(Ok(MontyObject::string(joined)))
        }
        StdlibHostFunction::OsPathBasename => {
            let res = super::require_str_arg(args, 0, super::FN_OS_PATH_BASENAME)
                .map(|p| MontyObject::string(posix_basename(&p)));
            Some(res)
        }
        StdlibHostFunction::OsPathDirname => {
            let res = super::require_str_arg(args, 0, super::FN_OS_PATH_DIRNAME)
                .map(|p| MontyObject::string(posix_dirname(&p)));
            Some(res)
        }
        StdlibHostFunction::OsPathSplitext => {
            let res = super::require_str_arg(args, 0, super::FN_OS_PATH_SPLITEXT).map(|p| {
                let min_dot_idx = match p.rfind(PATH_SEPARATOR_CHAR) {
                    Some(slash_idx) => slash_idx + 1,
                    None => 0,
                };
                let (stem, ext) = match p.rfind(super::DOT_EXTENSION_CHAR) {
                    Some(dot_idx) if dot_idx > min_dot_idx => {
                        let s = p.get(..dot_idx).unwrap_or(p.as_str());
                        let e = p.get(dot_idx..).unwrap_or("");
                        (s, e)
                    }
                    _ => (p.as_str(), ""),
                };
                MontyObject::tuple([MontyObject::string(stem), MontyObject::string(ext)])
            });
            Some(res)
        }
        StdlibHostFunction::OsPathAbspath => {
            let res = super::require_str_arg(args, 0, super::FN_OS_PATH_ABSPATH)
                .map(|p| MontyObject::string(resolve_virtual_abspath(&p, cwd_display)));
            Some(res)
        }
        StdlibHostFunction::OsGetenv => {
            let res = super::require_str_arg(args, 0, super::FN_OS_GETENV).map(|key| {
                let default_val = args.get(1).cloned().unwrap_or_else(MontyObject::none);
                if key == super::ENV_KEY_PWD || key == super::ENV_KEY_HOME {
                    MontyObject::string(cwd_display)
                } else {
                    default_val
                }
            });
            Some(res)
        }
        StdlibHostFunction::HashlibSha256Hex => Some(compute_hash_hex(HashAlgorithm::Sha256, args)),
        StdlibHostFunction::HashlibSha1Hex => Some(compute_hash_hex(HashAlgorithm::Sha1, args)),
        StdlibHostFunction::HashlibMd5Hex => Some(compute_hash_hex(HashAlgorithm::Md5, args)),
        StdlibHostFunction::TimeTime => {
            let ms = Clock::now_epoch_ms();
            let secs = std::time::Duration::from_millis(ms).as_secs_f64();
            Some(Ok(MontyObject::float(secs)))
        }
        StdlibHostFunction::TimeSleep => {
            let secs = args
                .first()
                .and_then(|v| v.as_ref().as_float())
                .unwrap_or(super::MIN_SLEEP_DURATION_SECS);
            let clamped = secs.clamp(
                super::MIN_SLEEP_DURATION_SECS,
                super::MAX_SLEEP_DURATION_SECS,
            );
            if clamped > super::MIN_SLEEP_DURATION_SECS {
                let target_dur = std::time::Duration::from_secs_f64(clamped);
                #[cfg(not(target_arch = "wasm32"))]
                std::thread::sleep(target_dur);
                #[cfg(target_arch = "wasm32")]
                {
                    let start = flm_common::Instant::now();
                    while start.elapsed() < target_dur {
                        core::hint::spin_loop();
                    }
                }
            }
            Some(Ok(MontyObject::none()))
        }
        StdlibHostFunction::TimeStrftime => {
            let fmt_spec = match args.first().and_then(extract_monty_str) {
                Some(s) => s,
                None => super::DEFAULT_STRFTIME_ISO8601_FMT.to_owned(),
            };
            let res = extract_strftime_epoch_secs(args)
                .map(|secs| MontyObject::string(format_strftime_utc(&fmt_spec, secs)));
            Some(res)
        }
        StdlibHostFunction::TimeParseIso => {
            let res = super::require_str_arg(args, 0, super::FN_TIME_PARSE_ISO)
                .and_then(|iso| parse_iso8601_to_epoch_secs(&iso))
                .map(MontyObject::float);
            Some(res)
        }
        StdlibHostFunction::UuidUuid4 => Some(Ok(MontyObject::string(generate_uuid4_string()))),
        StdlibHostFunction::BuiltinDir => Some(compute_python_dir(args)),
        StdlibHostFunction::BuiltinVars => Some(compute_python_vars(args)),
        StdlibHostFunction::BuiltinCallable => Some(compute_python_callable(args)),
        StdlibHostFunction::OsPathGetsize
        | StdlibHostFunction::OsWalk
        | StdlibHostFunction::OsRename
        | StdlibHostFunction::GlobGlob
        | StdlibHostFunction::ShutilCopy
        | StdlibHostFunction::ShutilRmtree
        | StdlibHostFunction::HttpServerStart
        | StdlibHostFunction::HttpServerStop => None,
    }
}

trait ObjectRefExt<'a> {
    fn node_ref(self) -> &'a MontyNode;
    fn class_pairs(self, class_id: monty_types::unstable::NodeId) -> Option<Vec<(Self, Self)>>
    where
        Self: Sized;
}

impl<'a> ObjectRefExt<'a> for monty_types::ObjectRef<'a> {
    fn node_ref(self) -> &'a MontyNode {
        monty_types::unstable::node(self)
    }

    fn class_pairs(self, class_id: monty_types::unstable::NodeId) -> Option<Vec<(Self, Self)>> {
        monty_types::unstable::child(self, class_id).pairs()
    }
}

pub(crate) fn compute_python_vars(args: &[MontyObject]) -> Result<MontyObject, MontyException> {
    if args.is_empty() {
        return Err(MontyException::new(
            ExcType::TypeError,
            Some(
                "vars() without an argument is not supported in monty; use locals() instead"
                    .to_owned(),
            ),
        ));
    }
    if args.len() > 1 {
        return Err(MontyException::new(
            ExcType::TypeError,
            Some(format!(
                "vars() takes at most 1 argument ({} given)",
                args.len()
            )),
        ));
    }
    let Some(first_arg) = args.first() else {
        return Err(MontyException::new(
            ExcType::TypeError,
            Some(
                "vars() without an argument is not supported in monty; use locals() instead"
                    .to_owned(),
            ),
        ));
    };
    let obj_ref = first_arg.as_ref();
    match obj_ref.node_ref() {
        MontyNode::ClassInstance { .. } | MontyNode::Module { .. } | MontyNode::ClassType(_) => {
            let pairs = match obj_ref.pairs() {
                Some(raw_pairs) => raw_pairs
                    .into_iter()
                    .map(|(k, v)| (k.to_owned(), v.to_owned()))
                    .collect::<Vec<_>>(),
                None => Vec::new(),
            };
            Ok(MontyObject::dict(pairs))
        }
        _ => Err(MontyException::new(
            ExcType::TypeError,
            Some("vars() argument must have __dict__ attribute".to_owned()),
        )),
    }
}

pub(crate) fn compute_python_callable(args: &[MontyObject]) -> Result<MontyObject, MontyException> {
    let [first_arg] = args else {
        return Err(MontyException::new(
            ExcType::TypeError,
            Some(format!(
                "callable() takes exactly one argument ({} given)",
                args.len()
            )),
        ));
    };
    let obj_ref = first_arg.as_ref();
    let is_callable = match obj_ref.node_ref() {
        MontyNode::Function { .. }
        | MontyNode::BuiltinFunction(_)
        | MontyNode::Type(_)
        | MontyNode::ClassType(_) => true,
        MontyNode::ClassInstance { class_type, .. } => obj_ref
            .class_pairs(*class_type)
            .is_some_and(|pairs| pairs.iter().any(|(k, _)| k.as_str() == Some("__call__"))),
        MontyNode::Repr(repr) => {
            repr.starts_with("<function ")
                || repr.starts_with("<class '")
                || repr == "<bound method>"
                || repr.starts_with("<bound method ")
                || repr.starts_with("<built-in method ")
        }
        _ => false,
    };
    Ok(MontyObject::bool(is_callable))
}
