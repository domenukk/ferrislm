//! Tensor shape representation with up to 6 inline dimensions.

use std::{
    fmt,
    ops::{Deref, Index},
};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Maximum number of dimensions stored inline without heap allocation.
pub const MAX_DIMS: usize = 6;

/// Errors related to tensor shapes and dimensional calculations.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ShapeError {
    /// Dimension count exceeds maximum supported inline dimensions.
    #[error("Shape dimension count {actual} exceeds maximum supported inline dimensions {max}")]
    TooManyDimensions {
        /// Actual number of dimensions.
        actual: usize,
        /// Maximum allowed inline dimensions.
        max: usize,
    },

    /// Dimension count overflows `u8`.
    #[error("Shape dimension count overflows u8: {0}")]
    DimensionCountOverflow(String),

    /// Total element count (`numel`) calculation overflowed `usize`.
    #[error("Integer overflow calculating shape element count (numel)")]
    NumelOverflow,

    /// Stride calculation at a specific dimension overflowed `usize`.
    #[error("Integer overflow calculating stride at dimension {dim}")]
    StrideOverflow {
        /// Dimension index where overflow occurred.
        dim: usize,
    },

    /// Byte size calculation overflowed `usize`.
    #[error("Integer overflow calculating byte size (numel={numel}, element_size={element_size})")]
    ByteSizeOverflow {
        /// Number of elements.
        numel: usize,
        /// Size in bytes per element.
        element_size: usize,
    },
}

/// A tensor shape stored inline with at most 4 dimensions.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Shape {
    dims: [usize; MAX_DIMS],
    len: u8,
}

impl Shape {
    /// Create a shape from a slice of dimensions.
    ///
    /// # Errors
    /// Returns [`ShapeError::TooManyDimensions`] if `dims.len > MAX_DIMS`.
    pub fn new(dims: &[usize]) -> Result<Self, ShapeError> {
        if dims.len() > MAX_DIMS {
            return Err(ShapeError::TooManyDimensions {
                actual: dims.len(),
                max: MAX_DIMS,
            });
        }
        let mut storage = [0usize; MAX_DIMS];
        if let Some(target) = storage.get_mut(..dims.len()) {
            target.copy_from_slice(dims);
        }
        let len = match u8::try_from(dims.len()) {
            Ok(l) => l,
            Err(err) => return Err(ShapeError::DimensionCountOverflow(err.to_string())),
        };
        Ok(Self { dims: storage, len })
    }

    /// Create an empty (scalar / rank-0) shape.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            dims: [0; MAX_DIMS],
            len: 0,
        }
    }

    /// Number of dimensions (rank).
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.len as usize
    }

    /// Number of dimensions (alias for `rank`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `true` if this shape has rank 0 (scalar).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the dimensions as a slice.
    #[must_use]
    pub fn as_slice(&self) -> &[usize] {
        self.dims.get(..self.len as usize).unwrap_or(&[])
    }

    /// Total number of elements (product of dimensions).
    /// Returns 1 for scalar (rank 0) shapes.
    ///
    /// # Errors
    /// Returns [`ShapeError::NumelOverflow`] if multiplying dimensions overflows `usize`.
    pub fn numel(&self) -> Result<usize, ShapeError> {
        if self.len == 0 {
            Ok(1)
        } else {
            let mut acc = 1usize;
            for &dim in self.as_slice() {
                acc = match acc.checked_mul(dim) {
                    Some(val) => val,
                    None => return Err(ShapeError::NumelOverflow),
                };
            }
            Ok(acc)
        }
    }

    /// Returns the contiguous row-major strides for this shape.
    ///
    /// For example, shape `[2, 3, 4]` produces strides `[12, 4, 1]`.
    ///
    /// # Errors
    /// Returns [`ShapeError::StrideOverflow`] if any stride multiplication overflows `usize`.
    pub fn strides(&self) -> Result<Self, ShapeError> {
        let r = self.rank();
        if r == 0 {
            return Ok(Self::empty());
        }
        let mut strides = [0usize; MAX_DIMS];
        let mut stride = 1usize;
        for i in (0..r).rev() {
            if let Some(s) = strides.get_mut(i) {
                *s = stride;
            }
            if let Some(&dim) = self.dims.get(i) {
                stride = match stride.checked_mul(dim) {
                    Some(val) => val,
                    None => return Err(ShapeError::StrideOverflow { dim: i }),
                };
            }
        }
        Ok(Self {
            dims: strides,
            len: self.len,
        })
    }

    /// Returns the total size in bytes for elements of the given `element_size` in bytes.
    ///
    /// # Errors
    /// Returns [`ShapeError::NumelOverflow`] if `numel` overflows, or
    /// [`ShapeError::ByteSizeOverflow`] if `numel * element_size` overflows `usize`.
    pub fn byte_size(&self, element_size: usize) -> Result<usize, ShapeError> {
        let n = self.numel()?;
        match n.checked_mul(element_size) {
            Some(bytes) => Ok(bytes),
            None => Err(ShapeError::ByteSizeOverflow {
                numel: n,
                element_size,
            }),
        }
    }
}

impl Deref for Shape {
    type Target = [usize];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<I: std::slice::SliceIndex<[usize]>> Index<I> for Shape {
    type Output = I::Output;

    fn index(&self, index: I) -> &Self::Output {
        Index::index(self.as_slice(), index)
    }
}

impl TryFrom<&[usize]> for Shape {
    type Error = ShapeError;

    fn try_from(slice: &[usize]) -> Result<Self, Self::Error> {
        Self::new(slice)
    }
}

impl TryFrom<Vec<usize>> for Shape {
    type Error = ShapeError;

    fn try_from(vec: Vec<usize>) -> Result<Self, Self::Error> {
        Self::new(&vec)
    }
}

impl From<()> for Shape {
    fn from((): ()) -> Self {
        Self::empty()
    }
}

impl From<[usize; 1]> for Shape {
    fn from(arr: [usize; 1]) -> Self {
        Self {
            dims: [arr[0], 0, 0, 0, 0, 0],
            len: 1,
        }
    }
}

impl From<[usize; 2]> for Shape {
    fn from(arr: [usize; 2]) -> Self {
        Self {
            dims: [arr[0], arr[1], 0, 0, 0, 0],
            len: 2,
        }
    }
}

impl From<[usize; 3]> for Shape {
    fn from(arr: [usize; 3]) -> Self {
        Self {
            dims: [arr[0], arr[1], arr[2], 0, 0, 0],
            len: 3,
        }
    }
}

impl From<[usize; 4]> for Shape {
    fn from(arr: [usize; 4]) -> Self {
        Self {
            dims: [arr[0], arr[1], arr[2], arr[3], 0, 0],
            len: 4,
        }
    }
}

impl From<[usize; 5]> for Shape {
    fn from(arr: [usize; 5]) -> Self {
        Self {
            dims: [arr[0], arr[1], arr[2], arr[3], arr[4], 0],
            len: 5,
        }
    }
}

impl From<[usize; 6]> for Shape {
    fn from(arr: [usize; 6]) -> Self {
        Self { dims: arr, len: 6 }
    }
}

impl fmt::Debug for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Shape").field(&self.as_slice()).finish()
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[")?;
        for (i, d) in self.as_slice().iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{d}")?;
        }
        f.write_str("]")
    }
}

impl Serialize for Shape {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.as_slice().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Shape {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let dims = Vec::<usize>::deserialize(deserializer)?;
        Self::new(&dims).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shape_basics() {
        let s = Shape::from([128, 512, 192]);
        assert_eq!(s.rank(), 3);
        assert_eq!(s.numel(), Ok(128 * 512 * 192));
        assert_eq!(&s[..], &[128, 512, 192]);
        assert_eq!(s[0], 128);
        assert_eq!(s[1], 512);
        assert_eq!(s[2], 192);

        let strides = s.strides().expect("valid strides");
        assert_eq!(strides.as_slice(), &[512 * 192, 192, 1]);
        assert_eq!(s.byte_size(4), Ok(128 * 512 * 192 * 4));
    }

    #[test]
    fn test_shape_scalar() {
        let s = Shape::empty();
        assert_eq!(s.rank(), 0);
        assert_eq!(s.numel(), Ok(1));
        assert!(s.is_empty());
        assert_eq!(
            s.strides().expect("scalar strides").as_slice(),
            <&[usize]>::default()
        );
        assert_eq!(s.byte_size(4), Ok(4));
    }

    #[test]
    fn test_shape_max_dims() {
        assert!(Shape::new(&[1, 2, 3, 4]).is_ok());
        assert!(Shape::new(&[1280, 2, 14, 14, 3]).is_ok());
        assert!(Shape::new(&[1, 2, 3, 4, 5, 6]).is_ok());
        assert_eq!(
            Shape::new(&[1, 2, 3, 4, 5, 6, 7]),
            Err(ShapeError::TooManyDimensions {
                actual: 7,
                max: MAX_DIMS,
            })
        );
    }

    #[test]
    fn test_shape_overflow_handling() {
        let overflow_shape = Shape::new(&[usize::MAX, 2]).expect("valid 2D shape");
        assert_eq!(overflow_shape.numel(), Err(ShapeError::NumelOverflow));

        let stride_overflow = Shape::new(&[2, usize::MAX]).expect("valid 2D shape");
        assert_eq!(
            stride_overflow.strides(),
            Err(ShapeError::StrideOverflow { dim: 0 })
        );

        let byte_overflow = Shape::new(&[usize::MAX]).expect("valid 1D shape");
        assert_eq!(
            byte_overflow.byte_size(2),
            Err(ShapeError::ByteSizeOverflow {
                numel: usize::MAX,
                element_size: 2,
            })
        );
    }

    #[test]
    fn test_shape_serde() {
        let s = Shape::from([2, 4, 8]);
        let json = serde_json::to_string(&s).expect("serialize");
        assert_eq!(json, "[2,4,8]");
        let parsed: Shape = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(s, parsed);
    }
}
