//! Serialized graph payloads and source definitions.

use std::path::{Path, PathBuf};

/// Source payload or artifact representation for preparing a [`crate::PreparedGraph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphSource {
    /// In-memory serialized model payload (flatbuffer, AOT binary, or weight bytes).
    Bytes(Vec<u8>),
    /// Path to an on-disk serialized model or graph file.
    File(PathBuf),
    /// Native in-tree graph implementation (WGSL shader or scalar CPU fallback).
    Native,
}

impl GraphSource {
    /// Constructs a [`GraphSource::Bytes`] from an owned byte buffer.
    #[must_use]
    pub const fn from_bytes(bytes: Vec<u8>) -> Self {
        Self::Bytes(bytes)
    }

    /// Constructs a [`GraphSource::Bytes`] by copying a byte slice.
    #[must_use]
    pub fn from_slice(slice: &[u8]) -> Self {
        Self::Bytes(slice.to_vec())
    }

    /// Constructs a [`GraphSource::Bytes`] by casting a slice of 32-bit floats.
    #[must_use]
    pub fn from_f32_slice(slice: &[f32]) -> Self {
        let byte_slice: &[u8] = bytemuck::cast_slice(slice);
        Self::Bytes(byte_slice.to_vec())
    }

    /// Constructs a [`GraphSource::File`] pointing to the given path.
    #[must_use]
    pub fn from_path(path: impl Into<PathBuf>) -> Self {
        Self::File(path.into())
    }

    /// Constructs a [`GraphSource::Native`] representing an in-tree runtime implementation.
    #[must_use]
    pub const fn native() -> Self {
        Self::Native
    }

    /// Returns a borrowed slice of payload bytes if this is a [`GraphSource::Bytes`].
    #[must_use]
    pub const fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Bytes(bytes) => Some(bytes.as_slice()),
            _ => None,
        }
    }

    /// Returns a borrowed slice of 32-bit floats if this is a valid float-aligned [`GraphSource::Bytes`].
    #[must_use]
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match self {
            Self::Bytes(bytes) => match bytemuck::try_cast_slice(bytes) {
                Ok(slice) => Some(slice),
                Err(err) => {
                    tracing::debug!("GraphSource byte slice is not aligned for f32: {err}");
                    None
                }
            },
            _ => None,
        }
    }

    /// Returns a reference to the file path if this is a [`GraphSource::File`].
    #[must_use]
    pub fn as_path(&self) -> Option<&Path> {
        match self {
            Self::File(path) => Some(path.as_path()),
            _ => None,
        }
    }

    /// Returns `true` if this source is [`GraphSource::Native`].
    #[must_use]
    pub const fn is_native(&self) -> bool {
        matches!(self, Self::Native)
    }

    /// Returns `true` if this source is [`GraphSource::Bytes`].
    #[must_use]
    pub const fn is_bytes(&self) -> bool {
        matches!(self, Self::Bytes(_))
    }

    /// Returns `true` if this source is [`GraphSource::File`].
    #[must_use]
    pub const fn is_file(&self) -> bool {
        matches!(self, Self::File(_))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_source_variants_and_accessors() {
        let raw_bytes = vec![1u8, 2, 3, 4];
        let src_bytes = GraphSource::from_bytes(raw_bytes.clone());
        assert!(src_bytes.is_bytes());
        assert!(!src_bytes.is_file());
        assert!(!src_bytes.is_native());
        assert_eq!(src_bytes.as_bytes(), Some(raw_bytes.as_slice()));

        let floats = [1.0f32, 2.0, 3.0];
        let src_f32 = GraphSource::from_f32_slice(&floats);
        assert_eq!(src_f32.as_f32_slice(), Some(floats.as_slice()));

        let path = PathBuf::from("models/prerouter.bin");
        let src_file = GraphSource::from_path(path.clone());
        assert!(src_file.is_file());
        assert_eq!(src_file.as_path(), Some(path.as_path()));

        let src_native = GraphSource::native();
        assert!(src_native.is_native());
        assert_eq!(src_native.as_bytes(), None);
        assert_eq!(src_native.as_path(), None);
    }
}
