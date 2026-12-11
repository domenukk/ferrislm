//! Golden vector loading, serialization, and verification utilities.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use flm_common::{DType, Error as CoreError};
use flm_safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::tolerance::{assert_rel_l2, rel_l2};

/// Errors encountered while loading or validating golden vector fixtures.
#[derive(Debug, Error)]
pub enum GoldenError {
    /// IO error during file read.
    #[error("IO error reading golden fixture: {0}")]
    Io(#[from] std::io::Error),

    /// Core / safetensors error.
    #[error("Safetensors error in golden fixture: {0}")]
    Core(#[from] CoreError),

    /// JSON serialization/deserialization error.
    #[error("JSON error in golden fixture: {0}")]
    Json(#[from] serde_json::Error),

    /// JSON structure, element type, or shape validation error.
    #[error("JSON parse error in golden fixture: {0}")]
    JsonParse(String),

    /// Requested tensor was not found in fixture.
    #[error("Tensor '{0}' not found in golden fixture")]
    TensorNotFound(String),

    /// Tensor data type is unsupported for conversion to f32.
    #[error("Unsupported data type {0:?} for golden vector conversion")]
    UnsupportedDType(DType),

    /// Shape mismatch between golden tensor and expected shape.
    #[error("Shape mismatch for '{name}': expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        /// Name of the tensor.
        name: String,
        /// Expected shape.
        expected: Vec<usize>,
        /// Actual shape found.
        actual: Vec<usize>,
    },

    /// Numerical tolerance exceeded during verification.
    #[error("Tolerance exceeded for '{name}': rel_l2 is {actual:.6e}, expected <= {tol:.6e}")]
    ToleranceExceeded {
        /// Name of the tensor.
        name: String,
        /// Observed relative L2 difference.
        actual: f64,
        /// Maximum allowed tolerance.
        tol: f64,
    },
}

/// A named vector from a golden reference fixture.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GoldenVector {
    /// Tensor or vector name.
    pub name: String,
    /// Native data type.
    pub dtype: DType,
    /// Shape dimensions.
    pub shape: Vec<usize>,
    /// Floating point payload converted to f32.
    #[serde(default)]
    pub data: Vec<f32>,
    /// Raw u32 payload preserving exact integer bit patterns.
    #[serde(default)]
    pub u32_data: Vec<u32>,
}

impl GoldenVector {
    /// Create a new golden vector with shape and data.
    #[must_use]
    pub fn new(name: impl Into<String>, dtype: DType, shape: Vec<usize>, data: Vec<f32>) -> Self {
        Self {
            name: name.into(),
            dtype,
            shape,
            data,
            u32_data: Vec::new(),
        }
    }

    /// Create a new golden vector with exact u32 data.
    #[must_use]
    pub fn new_u32(
        name: impl Into<String>,
        dtype: DType,
        shape: Vec<usize>,
        data: Vec<f32>,
        u32_data: Vec<u32>,
    ) -> Self {
        Self {
            name: name.into(),
            dtype,
            shape,
            data,
            u32_data,
        }
    }

    /// Number of elements.
    #[must_use]
    pub const fn numel(&self) -> usize {
        self.data.len()
    }
}

#[derive(Deserialize)]
struct RawGoldenRecord {
    name: String,
    dtype: DType,
    shape: Vec<usize>,
    data: Vec<serde_json::Value>,
}

fn parse_raw_golden_record(rec: RawGoldenRecord) -> Result<GoldenVector, GoldenError> {
    let is_u32 = rec.dtype == DType::U32;
    let mut f32_vec = Vec::with_capacity(rec.data.len());
    let mut u32_vec = Vec::with_capacity(if is_u32 { rec.data.len() } else { 0 });
    for val in rec.data {
        if let Some(u) = val.as_u64() {
            let f = serde_json::from_value::<f32>(val)
                .map_err(|e| GoldenError::JsonParse(e.to_string()))?;
            if !f.is_finite() {
                return Err(GoldenError::JsonParse(format!(
                    "non-finite element in tensor '{}'",
                    rec.name
                )));
            }
            f32_vec.push(f);
            if is_u32 {
                let word = u32::try_from(u).map_err(|e| {
                    GoldenError::JsonParse(format!(
                        "u32 out of range in tensor '{}': {e}",
                        rec.name
                    ))
                })?;
                u32_vec.push(word);
            }
        } else if let Some(n) = val.as_f64() {
            if !n.is_finite() {
                return Err(GoldenError::JsonParse(format!(
                    "non-finite f64 element in tensor '{}'",
                    rec.name
                )));
            }
            let f = serde_json::from_value::<f32>(val.clone())
                .map_err(|e| GoldenError::JsonParse(e.to_string()))?;
            if !f.is_finite() {
                return Err(GoldenError::JsonParse(format!(
                    "non-finite f32 element in tensor '{}'",
                    rec.name
                )));
            }
            f32_vec.push(f);
            if is_u32 {
                let word = serde_json::from_value::<u32>(val).or_else(|_err| {
                    std::time::Duration::try_from_secs_f64(n.max(0.0))
                        .map_err(|e| GoldenError::JsonParse(e.to_string()))
                        .and_then(|d| {
                            u32::try_from(d.as_secs())
                                .map_err(|e| GoldenError::JsonParse(e.to_string()))
                        })
                })?;
                u32_vec.push(word);
            }
        } else {
            return Err(GoldenError::JsonParse(format!(
                "element in tensor '{}' is neither finite f64 nor u64: {val}",
                rec.name
            )));
        }
    }
    if !rec.shape.is_empty() {
        let expected_len: usize = rec.shape.iter().copied().product();
        if f32_vec.len() != expected_len {
            return Err(GoldenError::JsonParse(format!(
                "shape {:?} requires {expected_len} elements for '{}', got {}",
                rec.shape,
                rec.name,
                f32_vec.len()
            )));
        }
    }
    Ok(GoldenVector {
        name: rec.name,
        dtype: rec.dtype,
        shape: rec.shape,
        data: f32_vec,
        u32_data: u32_vec,
    })
}

/// A collection of golden reference tensors loaded from a file or byte buffer.
#[derive(Debug, Clone, Default)]
pub struct GoldenFixture {
    /// Map of tensor name to `GoldenVector`.
    pub tensors: HashMap<String, GoldenVector>,
}

impl GoldenFixture {
    /// Create an empty golden fixture.
    #[must_use]
    pub fn new() -> Self {
        Self {
            tensors: HashMap::new(),
        }
    }

    /// Number of tensors in fixture.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Check if fixture is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Retrieve a golden vector by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&GoldenVector> {
        self.tensors.get(name)
    }

    /// Retrieve raw f32 slice for a named tensor.
    ///
    /// # Errors
    /// Returns `GoldenError::TensorNotFound` if the tensor is missing.
    pub fn data(&self, name: &str) -> Result<&[f32], GoldenError> {
        self.tensors
            .get(name)
            .map(|v| v.data.as_slice())
            .ok_or_else(|| GoldenError::TensorNotFound(name.to_owned()))
    }

    /// Retrieve raw u32 slice for a named integer tensor (e.g. packed 4-bit quantization words).
    ///
    /// # Errors
    /// Returns `GoldenError::TensorNotFound` if the tensor is missing.
    pub fn u32_data(&self, name: &str) -> Result<&[u32], GoldenError> {
        self.tensors
            .get(name)
            .map(|v| v.u32_data.as_slice())
            .ok_or_else(|| GoldenError::TensorNotFound(name.to_owned()))
    }

    /// Parse a golden fixture from a byte slice containing `.safetensors` format data.
    ///
    /// # Errors
    /// Returns `GoldenError::SafeTensors` if header or offsets are invalid.
    pub fn from_safetensors_bytes(bytes: &[u8]) -> Result<Self, GoldenError> {
        let st = SafeTensors::from_bytes(bytes)?;
        let mut fixture = Self::new();

        for (name, desc) in st.tensors() {
            let tensor_bytes = st.bytes(name)?;
            let (f32_data, u32_vec) = match desc.dtype {
                DType::F32 => {
                    let chunks = tensor_bytes.as_chunks::<4>().0;
                    let mut data = Vec::with_capacity(chunks.len());
                    for &arr in chunks {
                        data.push(f32::from_le_bytes(arr));
                    }
                    (data, Vec::new())
                }
                DType::BF16 => (flm_quant::bf16_bytes_to_f32_vec(tensor_bytes)?, Vec::new()),
                DType::F16 => (flm_quant::f16_bytes_to_f32_vec(tensor_bytes)?, Vec::new()),
                DType::U32 => {
                    let chunks = tensor_bytes.as_chunks::<4>().0;
                    let mut data = Vec::with_capacity(chunks.len());
                    let mut u32_data = Vec::with_capacity(chunks.len());
                    for &arr in chunks {
                        let word = u32::from_le_bytes(arr);
                        let [b0, b1, b2, b3] = arr;
                        let low = u16::from_le_bytes([b0, b1]);
                        let high = u16::from_le_bytes([b2, b3]);
                        data.push(f32::from(high).mul_add(65_536.0, f32::from(low)));
                        u32_data.push(word);
                    }
                    (data, u32_data)
                }
                DType::I32 => {
                    let chunks = tensor_bytes.as_chunks::<4>().0;
                    let mut data = Vec::with_capacity(chunks.len());
                    for &arr in chunks {
                        let [b0, b1, b2, b3] = arr;
                        let low = u16::from_le_bytes([b0, b1]);
                        let high = i16::from_le_bytes([b2, b3]);
                        data.push(f32::from(high).mul_add(65_536.0, f32::from(low)));
                    }
                    (data, Vec::new())
                }
                DType::U8 => (
                    tensor_bytes.iter().map(|&b| f32::from(b)).collect(),
                    Vec::new(),
                ),
                _ => {
                    return Err(GoldenError::Core(flm_common::Error::InvalidDType(format!(
                        "{:?}",
                        desc.dtype
                    ))));
                }
            };

            let shape_vec = desc.shape.as_slice().to_vec();
            fixture.tensors.insert(
                name.to_owned(),
                GoldenVector::new_u32(name, desc.dtype, shape_vec, f32_data, u32_vec),
            );
        }

        Ok(fixture)
    }

    /// Load a golden fixture from a `.safetensors` file path.
    ///
    /// # Errors
    /// Returns `GoldenError` if IO or safetensors parsing fails.
    pub fn from_safetensors_file<P: AsRef<Path>>(path: P) -> Result<Self, GoldenError> {
        let bytes = std::fs::read(path.as_ref())?;
        Self::from_safetensors_bytes(&bytes)
    }

    /// Load golden vectors from a JSON file.
    ///
    /// Supports a JSON array of `GoldenVector` or a map of `name -> [f32]`.
    ///
    /// # Errors
    /// Returns `GoldenError` on IO or JSON parse failure.
    pub fn from_json_str(json: &str) -> Result<Self, GoldenError> {
        match serde_json::from_str::<Vec<RawGoldenRecord>>(json) {
            Ok(records) => {
                let mut fixture = Self::new();
                for rec in records {
                    let vec = parse_raw_golden_record(rec)?;
                    fixture.tensors.insert(vec.name.clone(), vec);
                }
                Ok(fixture)
            }
            Err(rec_err) => match serde_json::from_str::<HashMap<String, Vec<f32>>>(json) {
                Ok(map) => {
                    let mut fixture = Self::new();
                    for (k, v) in map {
                        let len = v.len();
                        fixture
                            .tensors
                            .insert(k.clone(), GoldenVector::new(k, DType::F32, vec![len], v));
                    }
                    Ok(fixture)
                }
                Err(map_err) => {
                    tracing::debug!(error = %map_err, "golden fixture neither record nor flat tensor map");
                    Err(GoldenError::Json(rec_err))
                }
            },
        }
    }

    /// Assert that an actual slice matches a golden tensor within tolerance `tol`.
    ///
    /// # Errors
    /// Returns `GoldenError` if tensor not found or tolerance exceeded.
    pub fn assert_matches(&self, name: &str, actual: &[f32], tol: f64) -> Result<(), GoldenError> {
        let golden = self.data(name)?;
        if golden.len() != actual.len() {
            return Err(GoldenError::ShapeMismatch {
                name: name.to_owned(),
                expected: vec![golden.len()],
                actual: vec![actual.len()],
            });
        }
        let diff = rel_l2(actual, golden);
        if !diff.is_finite() || diff > tol {
            return Err(GoldenError::ToleranceExceeded {
                name: name.to_owned(),
                actual: diff,
                tol,
            });
        }
        Ok(())
    }

    /// Convenience assertion that panics with detailed error if matching fails.
    ///
    /// # Panics
    /// Panics if the tensor is missing from fixture or if difference exceeds `tol`.
    #[track_caller]
    pub fn check(&self, name: &str, actual: &[f32], tol: f64) {
        let empty: &[f32] = &[];
        let (found, err_msg, golden) = match self.data(name) {
            Ok(slice) => (true, String::new(), slice),
            Err(e) => (false, e.to_string(), empty),
        };
        assert!(found, "Failed to get golden tensor '{name}': {err_msg}");
        assert_rel_l2(actual, golden, tol);
    }
}

/// Retrieve the golden fixtures directory, consulting `FLM_GOLDEN_DIR` or defaulting to
/// `tests/golden`.
#[must_use]
pub fn golden_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("FLM_GOLDEN_DIR") {
        return PathBuf::from(dir);
    }
    // Search relative to workspace or manifest
    let manifest_golden = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden");
    if manifest_golden.exists() {
        return manifest_golden;
    }
    let local_golden = PathBuf::from("tests/golden");
    if local_golden.exists() {
        return local_golden;
    }
    PathBuf::from("tests/golden")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_golden_json_roundtrip() {
        let json = r#"[
            {
                "name": "attn_out",
                "dtype": "F32",
                "shape": [4],
                "data": [1.0, 2.0, 3.0, 4.0]
            }
        ]"#;

        let fixture = GoldenFixture::from_json_str(json).unwrap();
        assert_eq!(fixture.len(), 1);
        let vec = fixture.get("attn_out").unwrap();
        assert_eq!(vec.data, vec![1.0, 2.0, 3.0, 4.0]);

        assert!(
            fixture
                .assert_matches("attn_out", &[1.0, 2.0, 3.0, 4.0], 1e-6)
                .is_ok()
        );
        assert!(
            fixture
                .assert_matches("attn_out", &[1.0, 2.0, 3.0, 5.0], 1e-6)
                .is_err()
        );
        assert!(
            fixture
                .assert_matches("attn_out", &[1.0, f32::NAN, 3.0, 4.0], 1e-6)
                .is_err()
        );
    }

    #[test]
    fn test_golden_assert_matches_rejects_nan_and_json_validation() {
        let mut fixture = GoldenFixture::new();
        fixture.tensors.insert(
            "nan_golden".to_owned(),
            GoldenVector::new("nan_golden", DType::F32, vec![2], vec![1.0, f32::NAN]),
        );
        assert!(matches!(
            fixture.assert_matches("nan_golden", &[1.0, 2.0], 1.0),
            Err(GoldenError::ToleranceExceeded { .. })
        ));

        let bad_elem_json = r#"[{"name":"x","dtype":"F32","shape":[2],"data":[1.0,"bad"]}]"#;
        assert!(matches!(
            GoldenFixture::from_json_str(bad_elem_json),
            Err(GoldenError::JsonParse(_))
        ));

        let bad_shape_json = r#"[{"name":"x","dtype":"F32","shape":[2,2],"data":[1.0,2.0]}]"#;
        assert!(matches!(
            GoldenFixture::from_json_str(bad_shape_json),
            Err(GoldenError::JsonParse(_))
        ));
    }

    #[test]
    fn test_golden_json_map_format() {
        let json = r#"{
            "mlp_out": [0.1, 0.2, 0.3]
        }"#;

        let fixture = GoldenFixture::from_json_str(json).unwrap();
        assert_eq!(fixture.len(), 1);
        let data = fixture.data("mlp_out").unwrap();
        assert_eq!(data, &[0.1, 0.2, 0.3]);
    }
}
