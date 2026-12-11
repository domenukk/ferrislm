//! Supported numerical data types in Flm-rs.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Canonical `SafeTensors` dtype identifier strings.
const DTYPE_STR_F32: &str = "F32";
const DTYPE_STR_F16: &str = "F16";
const DTYPE_STR_BF16: &str = "BF16";
const DTYPE_STR_F8_E4M3: &str = "F8_E4M3";
const DTYPE_STR_F8_E5M2: &str = "F8_E5M2";
const DTYPE_STR_U32: &str = "U32";
const DTYPE_STR_I32: &str = "I32";
const DTYPE_STR_I64: &str = "I64";
const DTYPE_STR_U16: &str = "U16";
const DTYPE_STR_I16: &str = "I16";
const DTYPE_STR_U8: &str = "U8";
const DTYPE_STR_I8: &str = "I8";

/// Element byte sizes for supported [`DType`] variants.
const BYTES_PER_8BIT: usize = 1;
const BYTES_PER_16BIT: usize = 2;
const BYTES_PER_32BIT: usize = 4;
const BYTES_PER_64BIT: usize = 8;

/// Data types supported across Flm checkpoints and compute buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum DType {
    /// 32-bit IEEE-754 floating point.
    F32,
    /// 16-bit IEEE-754 floating point.
    F16,
    /// 16-bit Brain floating point.
    BF16,
    /// 8-bit OCP FP8 E4M3FN floating point (`"F8_E4M3"`).
    F8E4M3,
    /// 8-bit OCP FP8 E5M2 floating point (`"F8_E5M2"`).
    F8E5M2,
    /// 32-bit unsigned integer (often used for packed 4-bit weights).
    U32,
    /// 32-bit signed integer.
    I32,
    /// 64-bit signed integer (`"I64"`).
    I64,
    /// 16-bit unsigned integer (`"U16"`).
    U16,
    /// 16-bit signed integer (`"I16"`).
    I16,
    /// 8-bit unsigned integer.
    U8,
    /// 8-bit signed integer (`"I8"`).
    I8,
}

impl DType {
    /// Returns the size in bytes of a single element of this data type.
    #[must_use]
    pub const fn size_bytes(self) -> usize {
        match self {
            Self::I64 => BYTES_PER_64BIT,
            Self::F32 | Self::U32 | Self::I32 => BYTES_PER_32BIT,
            Self::F16 | Self::BF16 | Self::U16 | Self::I16 => BYTES_PER_16BIT,
            Self::F8E4M3 | Self::F8E5M2 | Self::U8 | Self::I8 => BYTES_PER_8BIT,
        }
    }

    /// Returns `true` if this data type is an 8-bit floating-point format (`F8E4M3` or `F8E5M2`).
    #[must_use]
    pub const fn is_fp8(self) -> bool {
        matches!(self, Self::F8E4M3 | Self::F8E5M2)
    }

    /// Parse a safetensors dtype string (e.g. `"F32"`, `"BF16"`, `"F8_E4M3"`, `"I64"`).
    #[must_use]
    pub fn from_safetensors_str(s: &str) -> Option<Self> {
        match s {
            DTYPE_STR_F32 => Some(Self::F32),
            DTYPE_STR_F16 => Some(Self::F16),
            DTYPE_STR_BF16 => Some(Self::BF16),
            DTYPE_STR_F8_E4M3 => Some(Self::F8E4M3),
            DTYPE_STR_F8_E5M2 => Some(Self::F8E5M2),
            DTYPE_STR_U32 => Some(Self::U32),
            DTYPE_STR_I32 => Some(Self::I32),
            DTYPE_STR_I64 => Some(Self::I64),
            DTYPE_STR_U16 => Some(Self::U16),
            DTYPE_STR_I16 => Some(Self::I16),
            DTYPE_STR_U8 => Some(Self::U8),
            DTYPE_STR_I8 => Some(Self::I8),
            _ => None,
        }
    }

    /// Returns the canonical safetensors name for this dtype.
    #[must_use]
    pub const fn as_safetensors_str(self) -> &'static str {
        match self {
            Self::F32 => DTYPE_STR_F32,
            Self::F16 => DTYPE_STR_F16,
            Self::BF16 => DTYPE_STR_BF16,
            Self::F8E4M3 => DTYPE_STR_F8_E4M3,
            Self::F8E5M2 => DTYPE_STR_F8_E5M2,
            Self::U32 => DTYPE_STR_U32,
            Self::I32 => DTYPE_STR_I32,
            Self::I64 => DTYPE_STR_I64,
            Self::U16 => DTYPE_STR_U16,
            Self::I16 => DTYPE_STR_I16,
            Self::U8 => DTYPE_STR_U8,
            Self::I8 => DTYPE_STR_I8,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_safetensors_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dtype_sizes() {
        assert_eq!(DType::I64.size_bytes(), 8);
        assert_eq!(DType::F32.size_bytes(), 4);
        assert_eq!(DType::U32.size_bytes(), 4);
        assert_eq!(DType::I32.size_bytes(), 4);
        assert_eq!(DType::F16.size_bytes(), 2);
        assert_eq!(DType::BF16.size_bytes(), 2);
        assert_eq!(DType::U16.size_bytes(), 2);
        assert_eq!(DType::I16.size_bytes(), 2);
        assert_eq!(DType::F8E4M3.size_bytes(), 1);
        assert_eq!(DType::F8E5M2.size_bytes(), 1);
        assert_eq!(DType::U8.size_bytes(), 1);
        assert_eq!(DType::I8.size_bytes(), 1);
        assert!(DType::F8E4M3.is_fp8());
        assert!(DType::F8E5M2.is_fp8());
        assert!(!DType::F16.is_fp8());
        assert!(!DType::I8.is_fp8());
    }

    #[test]
    fn test_safetensors_str() {
        let dtypes = [
            (DType::F32, "F32"),
            (DType::F16, "F16"),
            (DType::BF16, "BF16"),
            (DType::F8E4M3, "F8_E4M3"),
            (DType::F8E5M2, "F8_E5M2"),
            (DType::U32, "U32"),
            (DType::I32, "I32"),
            (DType::I64, "I64"),
            (DType::U16, "U16"),
            (DType::I16, "I16"),
            (DType::U8, "U8"),
            (DType::I8, "I8"),
        ];
        for (dt, s) in dtypes {
            assert_eq!(dt.as_safetensors_str(), s);
            assert_eq!(DType::from_safetensors_str(s), Some(dt));
            assert_eq!(dt.to_string(), s);
        }
        assert_eq!(DType::from_safetensors_str("UNKNOWN"), None);
    }
}
