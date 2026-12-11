//! Tensor descriptor describing name, data type, shape, and byte offsets.

use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::{dtype::DType, shape::Shape};

/// Metadata describing a tensor within a safetensors file or memory buffer.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorDesc {
    /// Name of the tensor (e.g. `model.layers.1.mlp.experts.gate_proj.weight`).
    pub name: String,
    /// Element data type.
    pub dtype: DType,
    /// Dimensions of the tensor.
    pub shape: Shape,
    /// Byte offsets `[begin, end)` within the payload buffer.
    pub data_offsets: (usize, usize),
}

impl TensorDesc {
    /// Create a new tensor descriptor.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        dtype: DType,
        shape: Shape,
        data_offsets: (usize, usize),
    ) -> Self {
        Self {
            name: name.into(),
            dtype,
            shape,
            data_offsets,
        }
    }

    /// Returns the length in bytes of the tensor data slice as declared by `data_offsets`.
    #[must_use]
    pub const fn byte_size(&self) -> usize {
        self.data_offsets.1.saturating_sub(self.data_offsets.0)
    }

    /// Returns the expected length in bytes computed as `numel * dtype.size_bytes`.
    ///
    /// # Errors
    /// Returns [`crate::shape::ShapeError`] if dimension multiplication or byte size calculation overflows.
    pub fn expected_byte_size(&self) -> Result<usize, crate::shape::ShapeError> {
        self.shape.byte_size(self.dtype.size_bytes())
    }

    /// Returns the total number of elements in the tensor.
    ///
    /// # Errors
    /// Returns [`crate::shape::ShapeError::NumelOverflow`] if dimension multiplication overflows.
    pub fn numel(&self) -> Result<usize, crate::shape::ShapeError> {
        self.shape.numel()
    }

    /// Returns the byte range `[begin..end)` of this tensor within the payload.
    #[must_use]
    pub const fn data_range(&self) -> Range<usize> {
        self.data_offsets.0..self.data_offsets.1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tensor_desc() {
        let shape = Shape::from([128, 512, 192]);
        let desc = TensorDesc::new(
            "experts.gate_proj.weight",
            DType::U32,
            shape,
            (100, 100 + 128 * 512 * 192 * 4),
        );
        assert_eq!(desc.numel(), Ok(128 * 512 * 192));
        assert_eq!(desc.byte_size(), 128 * 512 * 192 * 4);
        assert_eq!(desc.expected_byte_size(), Ok(desc.byte_size()));
        assert_eq!(desc.data_range(), 100..(100 + 128 * 512 * 192 * 4));
    }
}
