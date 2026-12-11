//! Scalar parameter types (`ScalarType`) and typed values (`ScalarValue`) with dialect-exact literal emission.

use core::{cmp::Ordering, fmt, str::FromStr};

use super::{UnknownToken, ValueError};

/// Suffix marking a WGSL/MSL/GLSL `u32` literal.
const SUFFIX_U32: char = 'u';

/// Suffix marking a WGSL `i32` literal.
const SUFFIX_I32: char = 'i';

/// Suffix marking a concrete `f32` literal in WGSL, MSL, and GLSL.
const SUFFIX_F32: char = 'f';

/// Suffix marking a WGSL/MSL `f16` literal (`1.0h`).
const SUFFIX_F16: char = 'h';

/// Suffix marking a GLSL `float16_t` literal (`1.0hf`).
const SUFFIX_GLSL_F16: &str = "hf";

/// Hexadecimal integer literal lowercase prefix.
const HEX_PREFIX_LOWER: &str = "0x";

/// Hexadecimal integer literal uppercase prefix.
const HEX_PREFIX_UPPER: &str = "0X";

/// Radix for hexadecimal integer parsing.
const HEX_RADIX: u32 = 16;

/// WGSL-safe expression for `i32::MIN` (W3C WGSL §6.1.3 rejects `-2147483648i` as `i32` overflow).
const WGSL_I32_MIN_LITERAL: &str = "(-2147483647i - 1i)";

/// MSL/GLSL-safe expression for `i32::MIN` (avoids signed literal overflow on `-2147483648`).
const CLANG_I32_MIN_LITERAL: &str = "(-2147483647 - 1)";

/// Maximum finite magnitude representable in IEEE-754 binary16 (`f16`).
pub const F16_MAX_FINITE: f32 = 65_504.0;

/// Decimal point, used to keep a whole-numbered float literal floating-point.
const DECIMAL_POINT: char = '.';

/// Trailing fragment appended to a whole-numbered float literal without exponent.
const FRACTIONAL_ZERO: &str = ".0";

/// WGSL spelling of boolean truth, accepted in headers and emitted in generated WGSL.
const LITERAL_TRUE: &str = "true";

/// WGSL spelling of boolean falsity, accepted in headers and emitted in generated WGSL.
const LITERAL_FALSE: &str = "false";

/// Group size for digit separators in large Rust integer/float literals.
const DIGIT_GROUP_SIZE: usize = 3;

/// Maximum consecutive digits permitted without separators before triggering `clippy::unreadable_literal`.
const MAX_UNSEPARATED_DIGITS: usize = 4;

/// Underscore digit separator character in Rust literals.
const DIGIT_SEPARATOR: char = '_';

/// Negative sign string literal.
const SIGN_NEGATIVE: &str = "-";

/// Empty string literal for positive numbers.
const EMPTY_SIGN: &str = "";

/// The declared type of a value parameter, i.e. the type of the WGSL `const` or `override` it lowers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScalarType {
    /// `u32` — lowers to `const NAME: u32 = 256u;`.
    U32,
    /// `i32` — lowers to `const NAME: i32 = -1i;`.
    I32,
    /// `f32` — lowers to `const NAME: f32 = 1.0f;`.
    F32,
    /// `f16` — lowers to `const NAME: f16 = 1.0h;` and synthesizes `enable f16;`.
    F16,
    /// `bool` — lowers to `const NAME: bool = false;`.
    Bool,
}

impl ScalarType {
    /// Every accepted `params:` / `overrides:` scalar annotation, for diagnostics.
    ///
    /// Kept beside [`FromStr`] so the message can only ever list what the parser accepts.
    pub const SPELLINGS: &'static [&'static str] = &[
        Self::U32.as_str(),
        Self::I32.as_str(),
        Self::F32.as_str(),
        Self::F16.as_str(),
        Self::Bool.as_str(),
    ];

    /// Returns the WGSL spelling of the type, which is also its frontmatter spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::U32 => "u32",
            Self::I32 => "i32",
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bool => "bool",
        }
    }

    /// Returns the Metal Shading Language (MSL) spelling of the scalar type.
    #[must_use]
    pub const fn as_msl_str(self) -> &'static str {
        match self {
            Self::U32 => "uint",
            Self::I32 => "int",
            Self::F32 => "float",
            Self::F16 => "half",
            Self::Bool => "bool",
        }
    }

    /// Returns the GLSL 460 spelling of the scalar type.
    #[must_use]
    pub const fn as_glsl_str(self) -> &'static str {
        match self {
            Self::U32 => "uint",
            Self::I32 => "int",
            Self::F32 => "float",
            Self::F16 => "float16_t",
            Self::Bool => "bool",
        }
    }

    /// Returns the Rust primitive type spelling used in generated `Params` structs.
    #[must_use]
    pub const fn as_rust_str(self) -> &'static str {
        match self {
            Self::U32 => "u32",
            Self::I32 => "i32",
            Self::F32 | Self::F16 => "f32",
            Self::Bool => "bool",
        }
    }

    /// Returns `true` if a WGSL module using this scalar type must declare `enable f16;`.
    #[must_use]
    pub const fn requires_f16_enable(self) -> bool {
        matches!(self, Self::F16)
    }

    /// A value of this type carrying no information: zero, or `false`.
    ///
    /// Build-time validation binds every declared parameter to its witness and evaluates
    /// each `//!if` against them.
    #[must_use]
    pub const fn witness(self) -> ScalarValue {
        match self {
            Self::U32 => ScalarValue::U32(0),
            Self::I32 => ScalarValue::I32(0),
            Self::F32 => ScalarValue::F32(0.0),
            Self::F16 => ScalarValue::F16(0.0),
            Self::Bool => ScalarValue::Bool(false),
        }
    }

    /// Parses a literal against this type, returning a typed [`ScalarValue`].
    ///
    /// Supports decimal literals, hexadecimal integer literals (`0x10`, `-0x10`),
    /// scientific notation floats (`1e-6`), and optional type suffixes (`u`, `i`, `f`, `h`).
    ///
    /// # Errors
    ///
    /// Returns [`ValueError`] if `raw` is not a literal of this type, including when it is
    /// numerically out of range (`u32 = -1`, `u32 = 5000000000`, `f16 = 70000.0`).
    pub fn parse_value(self, raw: &str) -> Result<ScalarValue, ValueError> {
        let trimmed = raw.trim();
        let digits = |suffix: char| trimmed.strip_suffix(suffix).unwrap_or(trimmed);
        let err = || ValueError {
            expected: self,
            actual: trimmed.to_owned(),
        };
        match self {
            Self::U32 => parse_u32_literal(digits(SUFFIX_U32))
                .map(ScalarValue::U32)
                .ok_or_else(err),
            Self::I32 => parse_i32_literal(digits(SUFFIX_I32))
                .map(ScalarValue::I32)
                .ok_or_else(err),
            Self::F32 => match digits(SUFFIX_F32).parse::<f32>() {
                Ok(val) if val.is_finite() => Ok(ScalarValue::F32(val)),
                Ok(_non_finite) => Err(err()),
                Err(parse_err) => {
                    tracing::trace!("wgsl-tmpl: failed parsing f32 from {trimmed:?}: {parse_err}");
                    Err(err())
                }
            },
            Self::F16 => match digits(SUFFIX_F16).parse::<f32>() {
                Ok(val) if val.is_finite() && val.abs() <= F16_MAX_FINITE => {
                    Ok(ScalarValue::F16(val))
                }
                Ok(_out_of_range) => Err(err()),
                Err(parse_err) => {
                    tracing::trace!("wgsl-tmpl: failed parsing f16 from {trimmed:?}: {parse_err}");
                    Err(err())
                }
            },
            Self::Bool => match trimmed {
                LITERAL_TRUE => Ok(ScalarValue::Bool(true)),
                LITERAL_FALSE => Ok(ScalarValue::Bool(false)),
                _ => Err(err()),
            },
        }
    }
}

/// Parses a decimal or `0x`/`0X`-prefixed hexadecimal `u32` literal (rejecting leading `+`).
fn parse_u32_literal(raw: &str) -> Option<u32> {
    if raw.starts_with('+') {
        return None;
    }
    if let Some(hex) = raw
        .strip_prefix(HEX_PREFIX_LOWER)
        .or_else(|| raw.strip_prefix(HEX_PREFIX_UPPER))
    {
        if hex.is_empty() || hex.starts_with('+') || hex.starts_with('-') {
            return None;
        }
        return match u32::from_str_radix(hex, HEX_RADIX) {
            Ok(val) => Some(val),
            Err(err) => {
                tracing::trace!("wgsl-tmpl: failed parsing hex u32 {raw:?}: {err}");
                None
            }
        };
    }
    match raw.parse::<u32>() {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::trace!("wgsl-tmpl: failed parsing decimal u32 {raw:?}: {err}");
            None
        }
    }
}

/// Parses a decimal or `-?0x`/`-?0X` hexadecimal `i32` literal (including `i32::MIN`).
fn parse_i32_literal(raw: &str) -> Option<i32> {
    if raw.starts_with('+') {
        return None;
    }
    let (negative, unsigned) = match raw.strip_prefix(SIGN_NEGATIVE) {
        Some(rest) => (true, rest),
        None => (false, raw),
    };
    if let Some(hex) = unsigned
        .strip_prefix(HEX_PREFIX_LOWER)
        .or_else(|| unsigned.strip_prefix(HEX_PREFIX_UPPER))
    {
        if hex.is_empty() || hex.starts_with('+') || hex.starts_with('-') {
            return None;
        }
        let mag = match u32::from_str_radix(hex, HEX_RADIX) {
            Ok(val) => val,
            Err(err) => {
                tracing::trace!("wgsl-tmpl: failed parsing hex i32 {raw:?}: {err}");
                return None;
            }
        };
        if negative {
            if mag == i32::MIN.unsigned_abs() {
                return Some(i32::MIN);
            }
            return match i32::try_from(mag) {
                Ok(pos) => pos.checked_neg(),
                Err(err) => {
                    tracing::trace!("wgsl-tmpl: negative hex i32 {raw:?} overflow: {err}");
                    None
                }
            };
        }
        return match i32::try_from(mag) {
            Ok(pos) => Some(pos),
            Err(err) => {
                tracing::trace!("wgsl-tmpl: positive hex i32 {raw:?} overflow: {err}");
                None
            }
        };
    }
    match raw.parse::<i32>() {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::trace!("wgsl-tmpl: failed parsing decimal i32 {raw:?}: {err}");
            None
        }
    }
}

impl fmt::Display for ScalarType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ScalarType {
    type Err = UnknownToken;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim() {
            "u32" => Ok(Self::U32),
            "i32" => Ok(Self::I32),
            "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            "bool" => Ok(Self::Bool),
            other => Err(UnknownToken {
                token: other.to_owned(),
            }),
        }
    }
}

/// A typed, range-checked value bound to a [`super::ValueParam`] or [`super::OverrideParam`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScalarValue {
    /// An unsigned 32-bit integer.
    U32(u32),
    /// A signed 32-bit integer.
    I32(i32),
    /// A 32-bit float. Always finite.
    F32(f32),
    /// A 16-bit float stored as its finite `f32` value (`|v| <= 65504.0`).
    F16(f32),
    /// A boolean.
    Bool(bool),
}

impl ScalarValue {
    /// Returns the declared type this value satisfies.
    #[must_use]
    pub const fn ty(self) -> ScalarType {
        match self {
            Self::U32(_) => ScalarType::U32,
            Self::I32(_) => ScalarType::I32,
            Self::F32(_) => ScalarType::F32,
            Self::F16(_) => ScalarType::F16,
            Self::Bool(_) => ScalarType::Bool,
        }
    }

    /// The value's truth in an `//!if`, by `md-tmpl`'s rule: a `bool` is itself, a
    /// number is `true` unless it is zero.
    #[must_use]
    pub const fn is_truthy(self) -> bool {
        match self {
            Self::Bool(v) => v,
            Self::U32(v) => v != 0,
            Self::I32(v) => v != 0,
            Self::F32(v) | Self::F16(v) => v != 0.0,
        }
    }

    /// Returns `true` when this value is finite (and within `f16` finite bounds for [`Self::F16`]).
    #[must_use]
    pub fn is_finite(self) -> bool {
        match self {
            Self::U32(_) | Self::I32(_) | Self::Bool(_) => true,
            Self::F32(v) => v.is_finite(),
            Self::F16(v) => v.is_finite() && v.abs() <= F16_MAX_FINITE,
        }
    }

    /// Renders the value as a concrete WGSL literal suitable for a `const` or `override` initializer.
    ///
    /// - `i32::MIN` renders as `(-2147483647i - 1i)` per W3C WGSL §6.1.3.
    /// - `f32` renders with an explicit concrete `f` suffix (`10000.0f`, `3.4028235e38f`, `-0.0f`).
    /// - `f16` renders with an explicit `h` suffix (`1.0h`).
    #[must_use]
    pub fn to_wgsl_literal(self) -> String {
        self.to_string()
    }

    /// Renders the value as a Metal Shading Language (MSL) literal suitable for a `constant` initializer.
    #[must_use]
    pub fn to_msl_literal(self) -> String {
        match self {
            Self::U32(v) => format!("{v}{SUFFIX_U32}"),
            Self::I32(i32::MIN) => CLANG_I32_MIN_LITERAL.to_owned(),
            Self::I32(v) => format!("{v}"),
            Self::F32(v) => format!("{}{SUFFIX_F32}", format_float_core(v)),
            Self::F16(v) => format!("{}{SUFFIX_F16}", format_float_core(v)),
            Self::Bool(v) => if v { LITERAL_TRUE } else { LITERAL_FALSE }.to_owned(),
        }
    }

    /// Renders the value as a GLSL 460 literal suitable for a `const` initializer.
    #[must_use]
    pub fn to_glsl_literal(self) -> String {
        match self {
            Self::U32(v) => format!("{v}{SUFFIX_U32}"),
            Self::I32(i32::MIN) => CLANG_I32_MIN_LITERAL.to_owned(),
            Self::I32(v) => format!("{v}"),
            Self::F32(v) => format!("{}{SUFFIX_F32}", format_float_core(v)),
            Self::F16(v) => format!("{}{SUFFIX_GLSL_F16}", format_float_core(v)),
            Self::Bool(v) => if v { LITERAL_TRUE } else { LITERAL_FALSE }.to_owned(),
        }
    }

    /// Renders the value as a suffixed Rust literal, for generated code.
    #[must_use]
    pub fn to_rust_literal(self) -> String {
        match self {
            Self::U32(v) => {
                let formatted = format!("{v}");
                let separated = format_with_digit_separators(&formatted);
                format!("{separated}{}", ScalarType::U32.as_str())
            }
            Self::I32(v) => {
                let formatted = format!("{v}");
                let separated = format_with_digit_separators(&formatted);
                format!("{separated}{}", ScalarType::I32.as_str())
            }
            Self::F32(v) | Self::F16(v) => {
                let formatted = format!("{v:?}");
                let separated = format_with_digit_separators(&formatted);
                format!("{separated}{}", ScalarType::F32.as_str())
            }
            Self::Bool(v) => if v { LITERAL_TRUE } else { LITERAL_FALSE }.to_owned(),
        }
    }

    /// Renders a Rust enum variant identifier for integer closed-domain enums (`16` -> `V16`, `-1` -> `Neg1`).
    #[must_use]
    pub fn rust_value_variant_ident(self) -> Option<String> {
        match self {
            Self::U32(v) => Some(tmpl_core::constraint::int_enum_variant_ident(i64::from(v))),
            Self::I32(v) => Some(tmpl_core::constraint::int_enum_variant_ident(i64::from(v))),
            Self::F32(_) | Self::F16(_) | Self::Bool(_) => None,
        }
    }
}

/// Formats a finite `f32` into its shortest exact round-trippable decimal or scientific
/// representation without a type suffix (`10000.0`, `-0.0`, `3.4028235e38`, `1e-45`).
fn format_float_core(v: f32) -> String {
    let raw = format!("{v:?}");
    if !raw.contains(DECIMAL_POINT) && !raw.contains('e') && !raw.contains('E') && v.is_finite() {
        format!("{raw}{FRACTIONAL_ZERO}")
    } else {
        raw
    }
}

/// Formats decimal or scientific number strings with digit group separators for literals
/// exceeding [`MAX_UNSEPARATED_DIGITS`] so `clippy::unreadable_literal` never fires.
fn format_with_digit_separators(s: &str) -> String {
    let (mantissa, exp_suffix) = if let Some(exp_idx) = s.find(['e', 'E']) {
        (s.get(..exp_idx).unwrap_or(s), s.get(exp_idx..))
    } else {
        (s, None)
    };
    let (int_part, frac_part) = match mantissa.split_once(DECIMAL_POINT) {
        Some((i, f)) => (i, Some(f)),
        None => (mantissa, None),
    };
    let (sign, digits) = match int_part.strip_prefix(SIGN_NEGATIVE) {
        Some(stripped) => (SIGN_NEGATIVE, stripped),
        None => (EMPTY_SIGN, int_part),
    };
    let int_needs_sep = digits.len() > MAX_UNSEPARATED_DIGITS;
    let frac_needs_sep = frac_part.is_some_and(|f| f.len() > MAX_UNSEPARATED_DIGITS);
    if !int_needs_sep && !frac_needs_sep {
        return s.to_owned();
    }

    let mut separated = String::with_capacity(s.len().saturating_add(8));
    separated.push_str(sign);
    if int_needs_sep {
        let rem = digits.len() % DIGIT_GROUP_SIZE;
        let initial_chunk_len = if rem == 0 { DIGIT_GROUP_SIZE } else { rem };
        let Some((head, tail)) = digits.split_at_checked(initial_chunk_len) else {
            return s.to_owned();
        };
        separated.push_str(head);
        for chunk in tail.as_bytes().chunks(DIGIT_GROUP_SIZE) {
            separated.push(DIGIT_SEPARATOR);
            let Ok(part) = core::str::from_utf8(chunk) else {
                return s.to_owned();
            };
            separated.push_str(part);
        }
    } else {
        separated.push_str(digits);
    }

    if let Some(frac) = frac_part {
        separated.push(DECIMAL_POINT);
        if frac_needs_sep {
            for (idx, chunk) in frac.as_bytes().chunks(DIGIT_GROUP_SIZE).enumerate() {
                if idx > 0 {
                    separated.push(DIGIT_SEPARATOR);
                }
                let Ok(part) = core::str::from_utf8(chunk) else {
                    return s.to_owned();
                };
                separated.push_str(part);
            }
        } else {
            separated.push_str(frac);
        }
    }
    if let Some(exp) = exp_suffix {
        separated.push_str(exp);
    }
    separated
}

/// Orders two values of the same type; values of different types are incomparable, as
/// is a NaN float.
impl PartialOrd for ScalarValue {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match (self, other) {
            (Self::U32(a), Self::U32(b)) => Some(a.cmp(b)),
            (Self::I32(a), Self::I32(b)) => Some(a.cmp(b)),
            (Self::F32(a), Self::F32(b)) | (Self::F16(a), Self::F16(b)) => a.partial_cmp(b),
            (Self::Bool(a), Self::Bool(b)) => Some(a.cmp(b)),
            (Self::U32(_) | Self::I32(_) | Self::F32(_) | Self::F16(_) | Self::Bool(_), _) => None,
        }
    }
}

impl fmt::Display for ScalarValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::U32(v) => write!(f, "{v}{SUFFIX_U32}"),
            Self::I32(i32::MIN) => f.write_str(WGSL_I32_MIN_LITERAL),
            Self::I32(v) => write!(f, "{v}{SUFFIX_I32}"),
            Self::F32(v) => write!(f, "{}{SUFFIX_F32}", format_float_core(v)),
            Self::F16(v) => write!(f, "{}{SUFFIX_F16}", format_float_core(v)),
            Self::Bool(v) => f.write_str(if v { LITERAL_TRUE } else { LITERAL_FALSE }),
        }
    }
}

/// Little-endian byte encoding of a specialization-constant [`ScalarValue`].
///
/// Contains `2` bytes of IEEE-754 `binary16` for [`ScalarValue::F16`] and `4` bytes for `u32`,
/// `i32`, `f32`, and `VkBool32` `bool` (per Vulkan 1.3 §11.7.1 and Metal `MTLFunctionConstantValues`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpecConstantBytes {
    bytes: [u8; 4],
    len: u8,
}

impl SpecConstantBytes {
    const fn from_u16(bits: u16) -> Self {
        let [b0, b1] = bits.to_le_bytes();
        Self {
            bytes: [b0, b1, 0, 0],
            len: 2,
        }
    }

    const fn from_u32(bits: u32) -> Self {
        Self {
            bytes: bits.to_le_bytes(),
            len: 4,
        }
    }

    /// Exact active little-endian byte slice (`2` bytes for `f16`, `4` bytes otherwise).
    #[must_use]
    pub const fn as_slice(&self) -> &[u8] {
        if self.len == 2 {
            self.bytes.split_at(2).0
        } else {
            &self.bytes
        }
    }

    /// Byte width of this encoded constant (`2` for `f16`, `4` for all 32-bit/bool scalars).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Always returns `false` (every [`ScalarValue`] encodes to `2` or `4` bytes).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl AsRef<[u8]> for SpecConstantBytes {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

const fn low_u16(val: u32) -> u16 {
    let [b0, b1, _, _] = val.to_le_bytes();
    u16::from_le_bytes([b0, b1])
}

/// Converts an IEEE-754 `binary32` (`f32`) value to IEEE-754 `binary16` (`f16`) bits using
/// round-to-nearest-ties-to-even, preserving `-0.0`, subnormals, `±Infinity`, and quiet `NaN`.
#[must_use]
pub const fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = low_u16((bits >> 16) & 0x8000);
    let exp = ((bits >> 23) & 0xFF).cast_signed();
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | low_u16(mant >> 13);
    }

    let unbiased = exp - 127 + 15;
    if unbiased >= 31 {
        return sign | 0x7C00;
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let shift = (14 - unbiased).cast_unsigned();
        let half_bit = 1_u32 << (shift - 1);
        let low_mask = half_bit - 1;
        let mut rounded = full_mant >> shift;
        let rem = full_mant & (half_bit | low_mask);
        if rem > half_bit || (rem == half_bit && (rounded & 1) != 0) {
            rounded += 1;
        }
        return sign | low_u16(rounded);
    }

    let half_exp = unbiased.cast_unsigned() << 10;
    let mut half_mant = mant >> 13;
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0) {
        half_mant += 1;
    }
    sign | low_u16(half_exp + half_mant)
}

impl ScalarValue {
    /// Converts this specialization-constant value into the `f64` representation accepted by
    /// W3C WebGPU / `wgpu::PipelineCompilationOptions::constants` (`bool` maps to `1.0`/`0.0`).
    #[must_use]
    pub const fn to_wgpu_constant_f64(self) -> f64 {
        match self {
            Self::U32(v) => v as f64,
            Self::I32(v) => v as f64,
            Self::F32(v) | Self::F16(v) => v as f64,
            Self::Bool(true) => 1.0,
            Self::Bool(false) => 0.0,
        }
    }

    /// Encodes this specialization-constant value into exact little-endian bytes for Vulkan
    /// `VkSpecializationInfo` and Metal `MTLFunctionConstantValues`: `2` IEEE-754 `binary16`
    /// bytes for [`Self::F16`], and `4` bytes for `u32`, `i32`, `f32`, and `VkBool32` `bool`.
    #[must_use]
    pub const fn to_spec_constant_le_bytes(self) -> SpecConstantBytes {
        match self {
            Self::U32(v) => SpecConstantBytes::from_u32(v),
            Self::I32(v) => SpecConstantBytes::from_u32(v.cast_unsigned()),
            Self::F32(v) => SpecConstantBytes::from_u32(v.to_bits()),
            Self::F16(v) => SpecConstantBytes::from_u16(f32_to_f16_bits(v)),
            Self::Bool(v) => SpecConstantBytes::from_u32(v as u32),
        }
    }
}
