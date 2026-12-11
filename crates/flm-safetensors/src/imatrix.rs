//! Per-tensor input-column importance matrices (`ImportanceMatrix` / `ImportanceRow`) for GGUF calibration (`L137.B.2`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use flm_common::{Error, Result};

use crate::gguf::{
    GGUF_DEFAULT_ALIGNMENT, GgufMappedStore, GgufMetadataValue, GgufTensorType, build_gguf_v3_bytes,
};

/// Per-input-column second-moment importance vector (`I_i = \sum_t x_{t,i}^2`, length `K`) for one weight tensor (`L137.B.2`).
#[derive(Debug, Clone, PartialEq)]
pub struct ImportanceRow {
    /// Non-negative column importance values `I_i` of length `K`.
    pub values: Vec<f32>,
    /// Number of calibration chunks accumulated into this row.
    pub chunk_count: u32,
}

impl ImportanceRow {
    /// Construct a validated [`Self`] from column second moments (`L137.B.2`).
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if `values` is empty or contains non-finite / negative entries.
    pub fn new(values: Vec<f32>, chunk_count: u32) -> Result<Self> {
        if values.is_empty() {
            return Err(Error::Tensor(
                "ImportanceRow values must not be empty".to_owned(),
            ));
        }
        if values.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(Error::Tensor(
                "ImportanceRow values must be finite and non-negative".to_owned(),
            ));
        }
        Ok(Self {
            values,
            chunk_count,
        })
    }

    /// Return the positive importance weight at column `idx`, clamped to $\ge 10^{-8}$.
    #[must_use]
    pub fn weight_at(&self, idx: usize) -> f32 {
        match self.values.get(idx) {
            Some(&w) if w.is_finite() => w.max(1e-8),
            _ => 1.0,
        }
    }

    /// Borrow a sub-slice `[start..start + len]` when in bounds.
    #[must_use]
    pub fn slice_range(&self, start: usize, len: usize) -> Option<&[f32]> {
        let end = start.checked_add(len)?;
        self.values.get(start..end)
    }
}

/// Collection of per-tensor [`ImportanceRow`]s serialized in `.imatrix.gguf` v3 format (`L137.B.2`).
#[derive(Debug, Clone, PartialEq)]
pub struct ImportanceMatrix {
    /// Map from canonical weight tensor name to its 1-D input-column importance vector.
    pub entries: BTreeMap<String, ImportanceRow>,
    /// Calibration dataset labels (`imatrix.datasets`).
    pub datasets: Vec<String>,
    /// Total calibration chunks processed (`imatrix.chunk_count`).
    pub chunk_count: u32,
    /// Calibration tokens per chunk (`imatrix.chunk_size`).
    pub chunk_size: u32,
}

impl ImportanceMatrix {
    /// Create a new [`Self`] (`L137.B.2`).
    #[must_use]
    pub const fn new(
        entries: BTreeMap<String, ImportanceRow>,
        datasets: Vec<String>,
        chunk_count: u32,
        chunk_size: u32,
    ) -> Self {
        Self {
            entries,
            datasets,
            chunk_count,
            chunk_size,
        }
    }

    /// Look up the [`ImportanceRow`] for `tensor_name` (matching exact name, `<name>.imatrix`, or `<stem>.imatrix`).
    #[must_use]
    pub fn row_for_tensor(&self, tensor_name: &str) -> Option<&ImportanceRow> {
        if let Some(row) = self.entries.get(tensor_name) {
            return Some(row);
        }
        let with_suffix = format!("{tensor_name}.imatrix");
        if let Some(row) = self.entries.get(&with_suffix) {
            return Some(row);
        }
        if let Some(stem) = tensor_name.strip_suffix(".weight") {
            let alt = format!("{stem}.imatrix");
            if let Some(row) = self.entries.get(&alt) {
                return Some(row);
            }
        }
        None
    }

    /// Encode this [`Self`] into a GGUF v3 `.imatrix.gguf` binary buffer (`L137.B.2`).
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if any row dimension overflows or GGUF encoding fails.
    pub fn to_gguf_bytes(&self) -> Result<Vec<u8>> {
        let metadata = [
            (
                "general.architecture",
                GgufMetadataValue::String("imatrix".to_owned()),
            ),
            (
                "imatrix.datasets",
                GgufMetadataValue::StringArray(self.datasets.clone()),
            ),
            (
                "imatrix.chunk_count",
                GgufMetadataValue::U32(self.chunk_count),
            ),
            (
                "imatrix.chunk_size",
                GgufMetadataValue::U32(self.chunk_size),
            ),
        ];
        let mut shapes: Vec<[u64; 1]> = Vec::with_capacity(self.entries.len());
        let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(self.entries.len());
        let mut names: Vec<&str> = Vec::with_capacity(self.entries.len());
        for (name, row) in &self.entries {
            let len_u64 = u64::try_from(row.values.len())
                .map_err(|e| Error::Tensor(format!("imatrix row length overflow: {e}")))?;
            shapes.push([len_u64]);
            let mut bytes = Vec::with_capacity(row.values.len() * 4);
            for &v in &row.values {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            payloads.push(bytes);
            names.push(name.as_str());
        }
        let mut tensor_specs = Vec::with_capacity(self.entries.len());
        for ((&name, shape), payload) in names.iter().zip(shapes.iter()).zip(payloads.iter()) {
            tensor_specs.push((
                name,
                shape.as_slice(),
                GgufTensorType::F32,
                payload.as_slice(),
            ));
        }
        build_gguf_v3_bytes(&metadata, &tensor_specs, GGUF_DEFAULT_ALIGNMENT)
    }

    /// Decode an [`Self`] from an open [`GgufMappedStore`] (`L137.B.2`).
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if any tensor in `store` is not 1-D `F32` or contains invalid values.
    pub fn from_gguf_store(store: &GgufMappedStore) -> Result<Self> {
        if store.shard_count() == 0 {
            return Err(Error::Tensor(
                "imatrix GGUF store has zero shards".to_owned(),
            ));
        }
        let datasets = match store.metadata().get("imatrix.datasets") {
            Some(GgufMetadataValue::StringArray(v)) => v.clone(),
            Some(GgufMetadataValue::String(s)) => vec![s.clone()],
            _ => Vec::new(),
        };
        let chunk_count = match store.metadata().get("imatrix.chunk_count") {
            Some(GgufMetadataValue::U32(c)) => *c,
            Some(GgufMetadataValue::I32(c)) if *c >= 0 => u32::try_from(*c)
                .map_err(|e| Error::Tensor(format!("imatrix.chunk_count overflow: {e}")))?,
            _ => 1,
        };
        let chunk_size = match store.metadata().get("imatrix.chunk_size") {
            Some(GgufMetadataValue::U32(s)) => *s,
            Some(GgufMetadataValue::I32(s)) if *s >= 0 => u32::try_from(*s)
                .map_err(|e| Error::Tensor(format!("imatrix.chunk_size overflow: {e}")))?,
            _ => 512,
        };
        let mut entries = BTreeMap::new();
        for (name, desc) in store.tensors() {
            if desc.ggml_type != GgufTensorType::F32 {
                return Err(Error::Tensor(format!(
                    "imatrix tensor '{name}' must have ggml_type F32, got {:?}",
                    desc.ggml_type
                )));
            }
            if desc.dimensions.len() != 1 {
                return Err(Error::Tensor(format!(
                    "imatrix tensor '{name}' must be 1-D, got {:?}",
                    desc.dimensions
                )));
            }
            let raw = store.tensor_bytes(name)?;
            let mut values = Vec::with_capacity(raw.len() >> 2);
            for chunk in raw.as_chunks::<4>().0 {
                let mut arr = [0u8; 4];
                arr.copy_from_slice(chunk);
                values.push(f32::from_le_bytes(arr));
            }
            let canonical_name = name
                .strip_suffix(".imatrix")
                .map_or_else(|| name.clone(), str::to_owned);
            entries.insert(canonical_name, ImportanceRow::new(values, chunk_count)?);
        }
        if entries.is_empty() {
            return Err(Error::Tensor(
                "imatrix GGUF store contains zero importance tensors".to_owned(),
            ));
        }
        Ok(Self {
            entries,
            datasets,
            chunk_count,
            chunk_size,
        })
    }

    /// Load a `.imatrix.gguf` file from disk (`L137.B.2`).
    ///
    /// # Errors
    /// Returns [`Error`] if the file cannot be mapped or fails `.imatrix.gguf` validation.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_imatrix_gguf<P: AsRef<Path>>(path: P) -> Result<Self> {
        let store = GgufMappedStore::open_mmap(path)?;
        Self::from_gguf_store(&store)
    }

    /// Write this [`Self`] to a `.imatrix.gguf` file on disk (`L137.B.2`).
    ///
    /// # Errors
    /// Returns [`Error`] if serialization or file I/O fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn write_imatrix_gguf<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let bytes = self.to_gguf_bytes()?;
        std::fs::write(path, bytes)?;
        Ok(())
    }
}
