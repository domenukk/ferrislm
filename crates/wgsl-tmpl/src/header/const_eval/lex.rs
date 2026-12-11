//! Tokenization, comparison type hints, and cross-template stem extraction for [`super`].

use super::ConstExprParser;
use crate::{
    header::{Header, include_stem, reload::split_cross_template_ref},
    names::{is_identifier, is_identifier_char},
    param::ScalarType,
};

/// Returns `true` when a `raw_stem` split before `.CONST` is actually an unspaced division or
/// subtraction expression (`TOTAL/common`, `TOTAL-common`, `16-common`) rather than a file stem.
pub(in crate::header) fn is_disguised_arith_stem(header: &Header, raw_stem: &str) -> bool {
    let has_rel = raw_stem.starts_with("./") || raw_stem.starts_with("../");
    if !has_rel
        && let Some((lhs, _rhs)) = raw_stem.split_once('/')
        && (lhs.is_empty()
            || lhs.bytes().all(|b| b.is_ascii_digit() || b == b'_')
            || lhs.bytes().any(|b| b.is_ascii_uppercase())
            || header.consts.contains_key(lhs)
            || header.params.contains_key(lhs))
    {
        return true;
    }
    let tail = raw_stem.rsplit('/').next().unwrap_or(raw_stem);
    if let Some((lhs, _rhs)) = tail.split_once('-')
        && !lhs.is_empty()
        && (lhs.bytes().all(|b| b.is_ascii_digit() || b == b'_')
            || (!has_rel
                && (lhs.bytes().any(|b| b.is_ascii_uppercase())
                    || header.consts.contains_key(lhs)
                    || header.params.contains_key(lhs))))
    {
        return true;
    }
    false
}

/// Returns `true` when `raw` looks like a compound constant expression rather than a bare atom.
pub(in crate::header) fn looks_like_const_expr(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    let bytes = trimmed.as_bytes();
    let mut i = 0_usize;
    // Skip an optional leading `-` only on a bare negative numeric literal (`-1`, `-2.5e-3`);
    // `-CONST`, `-stem.CONST`, and `-(...)` are unary negation expressions.
    if bytes.first() == Some(&b'-') {
        if bytes.get(1).is_some_and(u8::is_ascii_digit) {
            i = 1;
        } else {
            return true;
        }
    }
    let starts_numeric = bytes.get(i).is_some_and(u8::is_ascii_digit);
    let is_hex = starts_numeric
        && trimmed
            .get(i..)
            .is_some_and(|s| s.starts_with("0x") || s.starts_with("0X"));
    // Skip relative stem prefixes (`./`, `../`) when checking for expression operators.
    if !starts_numeric {
        while let Some(rem) = trimmed.get(i..) {
            if rem.starts_with("../") {
                i = i.saturating_add(3);
            } else if rem.starts_with("./") {
                i = i.saturating_add(2);
            } else {
                break;
            }
        }
    }
    while let Some(&b) = bytes.get(i) {
        match b {
            b'+' | b'-' => {
                // Only treat `+`/`-` as a float exponent inside a numeric literal (`1e-5`, `0x1p+2`),
                // never after an identifier ending in `E` (`TILE-1`, `BASE+1`).
                let prev = i.checked_sub(1).and_then(|p| bytes.get(p)).copied();
                let is_exp = starts_numeric
                    && if is_hex {
                        matches!(prev, Some(b'p' | b'P'))
                    } else {
                        matches!(prev, Some(b'e' | b'E'))
                    };
                if !is_exp {
                    return true;
                }
            }
            b'*' | b'/' | b'%' | b'(' | b')' | b'!' | b'&' | b'|' | b'=' | b'<' | b'>' => {
                return true;
            }
            _ => {}
        }
        i = i.saturating_add(1);
    }
    false
}

impl<'a> ConstExprParser<'a> {
    /// Consumes a local identifier (`TILE_X`) or cross-template reference (`common.PI`,
    /// `../shared/math.PI`, `3d_lut.SIZE`), leaving `self.cursor` untouched on numeric literals.
    pub(super) fn try_take_ref_token(&mut self) -> Option<&'a str> {
        self.skip_ws();
        let s = self.cursor;
        let bytes = s.as_bytes();
        let mut i = 0_usize;
        let mut had_rel_prefix = false;
        while let Some(rem) = s.get(i..) {
            if rem.starts_with("../") {
                i = i.saturating_add(3);
                had_rel_prefix = true;
            } else if rem.starts_with("./") {
                i = i.saturating_add(2);
                had_rel_prefix = true;
            } else {
                break;
            }
        }
        // Check for a digit-leading stem like `3d_lut.SIZE` before rejecting leading digits.
        if !had_rel_prefix && bytes.get(i).is_some_and(u8::is_ascii_digit) {
            let mut j = i;
            let mut saw_alpha = false;
            while let Some(&b) = bytes.get(j) {
                if b.is_ascii_alphabetic() || b == b'_' {
                    saw_alpha = true;
                    j = j.saturating_add(1);
                } else if b.is_ascii_digit() || (b == b'-' && saw_alpha) {
                    j = j.saturating_add(1);
                } else {
                    break;
                }
            }
            if saw_alpha && bytes.get(j) == Some(&b'.') {
                let mut k = j.saturating_add(1);
                while let Some(&b) = bytes.get(k) {
                    if b.is_ascii_alphanumeric() || b == b'_' {
                        k = k.saturating_add(1);
                    } else {
                        break;
                    }
                }
                let candidate = s.get(..k)?;
                if split_cross_template_ref(candidate).is_some() {
                    self.cursor = &s[k..];
                    return Some(candidate);
                }
            }
            return None;
        }

        let first_ch = s.get(i..)?.chars().next()?;
        if !(first_ch.is_ascii_alphabetic() || first_ch == '_') {
            return None;
        }
        // Scan path/stem segments until we hit `.IDENT` or end of a bare identifier.
        let mut j = i;
        while let Some(&b) = bytes.get(j) {
            if b.is_ascii_alphanumeric() || b == b'_' {
                j = j.saturating_add(1);
            } else if b == b'/' && had_rel_prefix {
                // Only treat `/` as a path separator when anchored by `./` or `../`
                // (`../dir/math.PI`), never on unspaced division (`TOTAL/common.TILE`).
                let mut probe = j.saturating_add(1);
                let mut has_dot_ident = false;
                while let Some(&pb) = bytes.get(probe) {
                    if pb.is_ascii_alphanumeric() || pb == b'_' || pb == b'-' || pb == b'/' {
                        probe = probe.saturating_add(1);
                    } else if pb == b'.' {
                        let after_dot = probe.saturating_add(1);
                        let mut end = after_dot;
                        while let Some(&eb) = bytes.get(end) {
                            if eb.is_ascii_alphanumeric() || eb == b'_' {
                                end = end.saturating_add(1);
                            } else {
                                break;
                            }
                        }
                        if let Some(cand) = s.get(..end)
                            && split_cross_template_ref(cand).is_some()
                        {
                            j = end;
                            has_dot_ident = true;
                        }
                        break;
                    } else {
                        break;
                    }
                }
                if !has_dot_ident {
                    break;
                }
                let tok = s.get(..j)?;
                self.cursor = &s[j..];
                return Some(tok);
            } else if b == b'-' {
                // Hyphenated stem (`my-lib.CONST`) vs subtraction (`TOTAL-common.TILE`, `TILE-1`).
                let prefix = s.get(i..j).unwrap_or("");
                let prefix_is_const_or_upper = prefix.bytes().any(|c| c.is_ascii_uppercase())
                    || self.header.consts.contains_key(prefix)
                    || self.header.params.contains_key(prefix);
                if prefix_is_const_or_upper {
                    break;
                }
                let mut probe = j.saturating_add(1);
                while let Some(&pb) = bytes.get(probe) {
                    if pb.is_ascii_alphanumeric() || pb == b'_' || pb == b'-' {
                        probe = probe.saturating_add(1);
                    } else {
                        break;
                    }
                }
                if bytes.get(probe) == Some(&b'.') {
                    let mut end = probe.saturating_add(1);
                    while let Some(&eb) = bytes.get(end) {
                        if eb.is_ascii_alphanumeric() || eb == b'_' {
                            end = end.saturating_add(1);
                        } else {
                            break;
                        }
                    }
                    if let Some(cand) = s.get(..end)
                        && split_cross_template_ref(cand).is_some()
                    {
                        self.cursor = &s[end..];
                        return Some(cand);
                    }
                }
                break;
            } else if b == b'.' {
                let mut end = j.saturating_add(1);
                while let Some(ch) = s.get(end..).and_then(|r| r.chars().next()) {
                    if is_identifier_char(ch) {
                        end = end.saturating_add(ch.len_utf8());
                    } else {
                        break;
                    }
                }
                let cand = s.get(..end)?;
                if split_cross_template_ref(cand).is_some() {
                    self.cursor = &s[end..];
                    return Some(cand);
                }
                return None;
            } else {
                break;
            }
        }
        if had_rel_prefix {
            return None;
        }
        let tok = s.get(..j)?;
        if is_identifier(tok) {
            self.cursor = &s[j..];
            Some(tok)
        } else {
            None
        }
    }

    /// Consumes a single unsigned integer or floating-point literal (including `1e-5` / `0x1p+2`
    /// exponents and WGSL `u`/`i`/`f`/`h` suffixes).
    pub(super) fn take_number_token(&mut self) -> &'a str {
        self.skip_ws();
        let s = self.cursor;
        let bytes = s.as_bytes();
        if !bytes.first().is_some_and(u8::is_ascii_digit) {
            return "";
        }
        let is_hex = s.starts_with("0x") || s.starts_with("0X");
        let mut i = if is_hex { 2 } else { 0 };
        while let Some(&b) = bytes.get(i) {
            if b.is_ascii_alphanumeric() || b == b'_' || b == b'.' {
                i = i.saturating_add(1);
            } else if b == b'+' || b == b'-' {
                let prev = i.checked_sub(1).and_then(|p| bytes.get(p)).copied();
                let is_exp = if is_hex {
                    matches!(prev, Some(b'p' | b'P'))
                } else {
                    matches!(prev, Some(b'e' | b'E'))
                };
                if is_exp {
                    i = i.saturating_add(1);
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        let tok = &s[..i];
        self.cursor = &s[i..];
        tok
    }
}

/// Classifies an unsigned numeric token (`0x1e`, `8u`, `1.5`, `0.5h`, `0x1.0p-2`) for comparison inference.
pub(super) fn classify_unsigned_number_hint(num: &str) -> Option<ScalarType> {
    let is_hex = num.starts_with("0x") || num.starts_with("0X");
    if is_hex {
        if num.ends_with('h') {
            return Some(ScalarType::F16);
        }
        if num.contains('.') || num.contains('p') || num.contains('P') {
            return Some(ScalarType::F32);
        }
        if num.ends_with('i') {
            return Some(ScalarType::I32);
        }
        if num.ends_with('u') {
            return Some(ScalarType::U32);
        }
        return None;
    }
    if num.ends_with('h') {
        Some(ScalarType::F16)
    } else if num.contains('.') || num.ends_with('f') || num.contains('e') || num.contains('E') {
        Some(ScalarType::F32)
    } else if num.ends_with('i') {
        Some(ScalarType::I32)
    } else if num.ends_with('u') {
        Some(ScalarType::U32)
    } else {
        None
    }
}

pub(super) fn classify_number_hint(num: &str, negated: bool) -> ScalarType {
    match classify_unsigned_number_hint(num) {
        Some(ty) => ty,
        None if negated => ScalarType::I32,
        None => ScalarType::U32,
    }
}

/// Extracts every cross-template `<stem>` referenced inside an initializer token or expression
/// (including unspaced `sibling.TILE/2`, `sibling.TILE-1`, `TOTAL/common.TILE`, `16-common.TILE`,
/// and `../dir/my-lib.TILE/2`), feeding incremental build-cache and sibling-kernel tracking.
pub(in crate::header) fn collect_expr_ref_stems(raw: &str, out: &mut Vec<String>) {
    let trimmed = raw.trim();
    let bytes = trimmed.as_bytes();
    for (dot_idx, &b) in bytes.iter().enumerate() {
        if b != b'.' {
            continue;
        }
        // Parse identifier immediately to the right of `.`.
        let after_start = dot_idx.saturating_add(1);
        let Some(first_right) = trimmed.get(after_start..).and_then(|s| s.chars().next()) else {
            continue;
        };
        if !(first_right.is_ascii_alphabetic() || first_right == '_') {
            continue;
        }
        let mut right_end = after_start;
        while let Some(ch) = trimmed.get(right_end..).and_then(|s| s.chars().next()) {
            if is_identifier_char(ch) {
                right_end = right_end.saturating_add(ch.len_utf8());
            } else {
                break;
            }
        }
        // Walk left over stem characters (`[A-Za-z0-9_-]`), optionally preceded by `./`/`../path/`.
        let mut left = dot_idx;
        while let Some(prev_idx) = left.checked_sub(1)
            && let Some(&prev) = bytes.get(prev_idx)
        {
            if prev.is_ascii_alphanumeric() || prev == b'_' || prev == b'-' {
                left = prev_idx;
            } else {
                break;
            }
        }
        if left == dot_idx {
            continue;
        }
        // Trim any unspaced subtraction prefix (`TOTAL-common` or `16-common`) to the rightmost
        // genuine stem segment (`common`), while preserving `my-lib` and `3d-lut`.
        while let Some(rel_dash) = trimmed[left..dot_idx].find('-') {
            let lhs = &trimmed[left..left + rel_dash];
            if lhs.is_empty()
                || lhs.bytes().all(|c| c.is_ascii_digit() || c == b'_')
                || lhs.bytes().any(|c| c.is_ascii_uppercase())
            {
                left = left.saturating_add(rel_dash).saturating_add(1);
            } else {
                break;
            }
        }
        // Include an optional leading path prefix (`../dir/` or `./`) for validation.
        let mut full_left = left;
        while let Some(prev_idx) = full_left.checked_sub(1)
            && let Some(&prev) = bytes.get(prev_idx)
        {
            if prev.is_ascii_alphanumeric() || matches!(prev, b'_' | b'-' | b'/' | b'.') {
                full_left = prev_idx;
            } else {
                break;
            }
        }
        let candidate =
            if trimmed[full_left..].starts_with("./") || trimmed[full_left..].starts_with("../") {
                &trimmed[full_left..right_end]
            } else {
                &trimmed[left..right_end]
            };
        if let Some((raw_stem, _item)) = split_cross_template_ref(candidate) {
            let stem = include_stem(raw_stem).to_owned();
            if !stem.is_empty() && !out.contains(&stem) {
                out.push(stem);
            }
        }
    }
}
