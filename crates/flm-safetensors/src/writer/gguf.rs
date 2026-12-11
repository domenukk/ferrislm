//! GGUF v3 binary writer with 32-byte tensor alignment padding (`L144.C.2`).
//!
//! Serializes architecture metadata, hyper-parameters, embedded tokenizer tokens,
//! chat templates, and tensor weights in canonical GGUF v3 binary format.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

use flm_common::{Error, Result};

use crate::gguf::{
    GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION_V3, GgufMappedStore, GgufMetadataValue,
    GgufMetadataValueType, GgufTensorType, GgufWireHeader,
};

/// Entry describing a tensor to be written into a GGUF archive (`L144.C.2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorEntry {
    /// Canonical GGUF tensor name (e.g. `token_embd.weight`, `blk.0.attn_q.weight`).
    pub name: String,
    /// Tensor dimensions in GGUF column-major order (e.g. `[in_features, out_features]`).
    pub dimensions: Vec<u64>,
    /// Storage element format (`ggml_type`).
    pub tensor_type: GgufTensorType,
    /// Encoded tensor byte payload.
    pub payload: Vec<u8>,
}

impl GgufTensorEntry {
    /// Construct a new [`GgufTensorEntry`].
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        dimensions: Vec<u64>,
        tensor_type: GgufTensorType,
        payload: Vec<u8>,
    ) -> Self {
        Self {
            name: name.into(),
            dimensions,
            tensor_type,
            payload,
        }
    }
}

/// Execution receipt describing layout and offsets produced by [`GgufWriter`] (`L144.C.2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufWriterReceipt {
    /// Total binary byte size of the written GGUF archive.
    pub total_bytes: u64,
    /// Number of tensor descriptors written.
    pub tensor_count: usize,
    /// Number of metadata key-value pairs written.
    pub metadata_kv_count: usize,
    /// Absolute byte offset in the archive where the aligned data section starts.
    pub data_section_offset: u64,
    /// Map of tensor name to `(rel_offset, abs_offset)`.
    pub tensor_offsets: BTreeMap<String, (u64, u64)>,
}

/// GGUF v3 checkpoint writer serializing metadata and aligned tensors (`L144.C.2`).
#[derive(Debug, Clone)]
pub struct GgufWriter {
    alignment: usize,
    unaligned_tensor_padding: bool,
    metadata: Vec<(String, GgufMetadataValue)>,
    tensors: Vec<GgufTensorEntry>,
}

impl Default for GgufWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufWriter {
    /// Create a new, empty [`GgufWriter`] with default 32-byte alignment.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            alignment: GGUF_DEFAULT_ALIGNMENT,
            unaligned_tensor_padding: false,
            metadata: Vec::new(),
            tensors: Vec::new(),
        }
    }

    /// Override the tensor alignment in bytes (must be at least 32).
    #[must_use]
    pub const fn with_alignment(mut self, alignment: usize) -> Self {
        self.alignment = if alignment >= GGUF_DEFAULT_ALIGNMENT {
            alignment
        } else {
            GGUF_DEFAULT_ALIGNMENT
        };
        self
    }

    /// Gate R testing hook: disable 32-byte alignment padding between tensor payloads.
    #[must_use]
    pub const fn with_unaligned_tensor_padding(mut self, unaligned: bool) -> Self {
        self.unaligned_tensor_padding = unaligned;
        self
    }

    /// Add a typed metadata key-value pair.
    pub fn add_metadata(&mut self, key: impl Into<String>, value: GgufMetadataValue) {
        self.metadata.push((key.into(), value));
    }

    /// Add a string metadata key-value pair.
    pub fn add_string(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.metadata
            .push((key.into(), GgufMetadataValue::String(value.into())));
    }

    /// Add an unsigned 32-bit integer metadata entry.
    pub fn add_u32(&mut self, key: impl Into<String>, value: u32) {
        self.metadata
            .push((key.into(), GgufMetadataValue::U32(value)));
    }

    /// Add a signed 32-bit integer metadata entry.
    pub fn add_i32(&mut self, key: impl Into<String>, value: i32) {
        self.metadata
            .push((key.into(), GgufMetadataValue::I32(value)));
    }

    /// Add a 32-bit float metadata entry.
    pub fn add_f32(&mut self, key: impl Into<String>, value: f32) {
        self.metadata
            .push((key.into(), GgufMetadataValue::F32(value)));
    }

    /// Add an unsigned 64-bit integer metadata entry.
    pub fn add_u64(&mut self, key: impl Into<String>, value: u64) {
        self.metadata
            .push((key.into(), GgufMetadataValue::U64(value)));
    }

    /// Add a string array metadata entry (e.g. `tokenizer.ggml.tokens`).
    pub fn add_string_array(&mut self, key: impl Into<String>, values: Vec<String>) {
        self.metadata
            .push((key.into(), GgufMetadataValue::StringArray(values)));
    }

    /// Add a tensor to be written into the GGUF archive.
    pub fn add_tensor(
        &mut self,
        name: impl Into<String>,
        dimensions: Vec<u64>,
        tensor_type: GgufTensorType,
        payload: Vec<u8>,
    ) {
        self.tensors
            .push(GgufTensorEntry::new(name, dimensions, tensor_type, payload));
    }

    /// Returns a slice of declared metadata entries.
    #[must_use]
    pub fn metadata(&self) -> &[(String, GgufMetadataValue)] {
        &self.metadata
    }

    /// Returns a slice of declared tensor entries.
    #[must_use]
    pub fn tensors(&self) -> &[GgufTensorEntry] {
        &self.tensors
    }

    fn write_tensor_descriptors(&self, buf: &mut Vec<u8>, eff_align: usize) -> Result<Vec<usize>> {
        let mut rel_offset = 0usize;
        let mut rel_offsets = Vec::with_capacity(self.tensors.len());

        for entry in &self.tensors {
            let mut numel = 1usize;
            for &d in &entry.dimensions {
                let d_usize = usize::try_from(d)
                    .map_err(|e| Error::Tensor(format!("GGUF dimension overflow: {e}")))?;
                numel = numel
                    .checked_mul(d_usize)
                    .ok_or_else(|| Error::Tensor("GGUF tensor numel overflow".to_owned()))?;
            }
            let expected_bytes = entry.tensor_type.byte_len_for_numel(numel)?;
            if entry.payload.len() != expected_bytes {
                return Err(Error::Tensor(format!(
                    "GGUF tensor '{}' payload length {} != expected {expected_bytes} for numel {numel}",
                    entry.name,
                    entry.payload.len()
                )));
            }

            if !self.unaligned_tensor_padding {
                rel_offset = rel_offset.next_multiple_of(eff_align);
            } else if rel_offset.is_multiple_of(eff_align) {
                rel_offset = rel_offset.saturating_add(1);
            }
            rel_offsets.push(rel_offset);

            push_str_checked(buf, &entry.name)?;
            let dims_len_u32 = u32::try_from(entry.dimensions.len())
                .map_err(|e| Error::Tensor(format!("GGUF dimensions rank overflow: {e}")))?;
            buf.extend_from_slice(&dims_len_u32.to_le_bytes());
            for &d in &entry.dimensions {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&entry.tensor_type.to_u32().to_le_bytes());
            let rel_offset_u64 = u64::try_from(rel_offset)
                .map_err(|e| Error::Tensor(format!("rel_offset overflow: {e}")))?;
            buf.extend_from_slice(&rel_offset_u64.to_le_bytes());

            rel_offset = rel_offset
                .checked_add(entry.payload.len())
                .ok_or_else(|| Error::Tensor("rel_offset payload addition overflow".to_owned()))?;
        }

        Ok(rel_offsets)
    }

    /// Build the binary GGUF v3 image in memory, returning the buffer and execution receipt.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if any tensor payload length mismatches its declared type and dimensions.
    pub fn build_bytes(&self) -> Result<(Vec<u8>, GgufWriterReceipt)> {
        let eff_align = if self.unaligned_tensor_padding {
            1
        } else {
            self.alignment.max(GGUF_DEFAULT_ALIGNMENT)
        };

        let mut buf = Vec::new();

        let tensor_count_u64 = u64::try_from(self.tensors.len())
            .map_err(|e| Error::Tensor(format!("tensor count overflow: {e}")))?;
        let kv_count_u64 = u64::try_from(self.metadata.len())
            .map_err(|e| Error::Tensor(format!("metadata count overflow: {e}")))?;

        let wire_header = GgufWireHeader {
            magic: *GGUF_MAGIC,
            version_le: GGUF_VERSION_V3.to_le(),
            tensor_count_le: tensor_count_u64.to_le(),
            metadata_kv_count_le: kv_count_u64.to_le(),
        };
        buf.extend_from_slice(bytemuck::bytes_of(&wire_header));

        for (k, v) in &self.metadata {
            write_metadata_entry(&mut buf, k, v)?;
        }

        let rel_offsets = self.write_tensor_descriptors(&mut buf, eff_align)?;

        let standard_align = self.alignment.max(GGUF_DEFAULT_ALIGNMENT);
        let data_section_offset = buf.len().next_multiple_of(standard_align);
        buf.resize(data_section_offset, 0);

        let mut tensor_offsets = BTreeMap::new();
        for (entry, &off) in self.tensors.iter().zip(rel_offsets.iter()) {
            let target_pos = data_section_offset
                .checked_add(off)
                .ok_or_else(|| Error::Tensor("target_pos overflow".to_owned()))?;
            if buf.len() < target_pos {
                buf.resize(target_pos, 0);
            }
            buf.extend_from_slice(&entry.payload);
            tensor_offsets.insert(
                entry.name.clone(),
                (
                    u64::try_from(off)
                        .map_err(|e| Error::Tensor(format!("offset overflow: {e}")))?,
                    u64::try_from(target_pos)
                        .map_err(|e| Error::Tensor(format!("target_pos overflow: {e}")))?,
                ),
            );
        }

        let total_bytes = u64::try_from(buf.len())
            .map_err(|e| Error::Tensor(format!("total bytes overflow: {e}")))?;
        let data_offset_u64 = u64::try_from(data_section_offset)
            .map_err(|e| Error::Tensor(format!("data_section_offset overflow: {e}")))?;

        let receipt = GgufWriterReceipt {
            total_bytes,
            tensor_count: self.tensors.len(),
            metadata_kv_count: self.metadata.len(),
            data_section_offset: data_offset_u64,
            tensor_offsets,
        };

        Ok((buf, receipt))
    }

    /// Write GGUF archive directly to a streaming writer.
    ///
    /// # Errors
    /// Returns [`Error`] if serialization or write I/O fails.
    pub fn write_to<W: Write>(&self, writer: &mut W) -> Result<GgufWriterReceipt> {
        let (bytes, receipt) = self.build_bytes()?;
        writer.write_all(&bytes)?;
        writer.flush()?;
        Ok(receipt)
    }

    /// Atomically write GGUF archive to disk via temporary file rename.
    ///
    /// # Errors
    /// Returns [`Error`] if serialization, filesystem writes, or rename fails.
    pub fn write_to_file(&self, path: impl AsRef<Path>) -> Result<GgufWriterReceipt> {
        let p = path.as_ref();
        if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let tmp_path = p.with_extension(format!("tmp.{}", std::process::id()));
        let (bytes, receipt) = self.build_bytes()?;
        {
            let file = File::create(&tmp_path)?;
            let mut writer = BufWriter::new(file);
            writer.write_all(&bytes)?;
            writer.flush()?;
        }
        std::fs::rename(&tmp_path, p)?;
        Ok(receipt)
    }
}

fn push_str_checked(b: &mut Vec<u8>, s: &str) -> Result<()> {
    let len_u64 = u64::try_from(s.len())
        .map_err(|e| Error::Tensor(format!("string length overflow: {e}")))?;
    b.extend_from_slice(&len_u64.to_le_bytes());
    b.extend_from_slice(s.as_bytes());
    Ok(())
}

fn push_array_header_checked(
    b: &mut Vec<u8>,
    element: GgufMetadataValueType,
    len: usize,
) -> Result<()> {
    let len_u64 =
        u64::try_from(len).map_err(|e| Error::Tensor(format!("array length overflow: {e}")))?;
    b.extend_from_slice(&element.as_u32().to_le_bytes());
    b.extend_from_slice(&len_u64.to_le_bytes());
    Ok(())
}

fn write_metadata_array_payload(buf: &mut Vec<u8>, value: &GgufMetadataValue) -> Result<()> {
    match value {
        GgufMetadataValue::U8Array(items) => {
            push_array_header_checked(buf, GgufMetadataValueType::Uint8, items.len())?;
            buf.extend_from_slice(items);
        }
        GgufMetadataValue::I8Array(items) => {
            push_array_header_checked(buf, GgufMetadataValueType::Int8, items.len())?;
            for item in items {
                buf.extend_from_slice(&item.to_le_bytes());
            }
        }
        GgufMetadataValue::U16Array(items) => {
            push_array_header_checked(buf, GgufMetadataValueType::Uint16, items.len())?;
            for item in items {
                buf.extend_from_slice(&item.to_le_bytes());
            }
        }
        GgufMetadataValue::I16Array(items) => {
            push_array_header_checked(buf, GgufMetadataValueType::Int16, items.len())?;
            for item in items {
                buf.extend_from_slice(&item.to_le_bytes());
            }
        }
        GgufMetadataValue::U32Array(items) => {
            push_array_header_checked(buf, GgufMetadataValueType::Uint32, items.len())?;
            for item in items {
                buf.extend_from_slice(&item.to_le_bytes());
            }
        }
        GgufMetadataValue::I32Array(items) => {
            push_array_header_checked(buf, GgufMetadataValueType::Int32, items.len())?;
            for item in items {
                buf.extend_from_slice(&item.to_le_bytes());
            }
        }
        GgufMetadataValue::F32Array(items) => {
            push_array_header_checked(buf, GgufMetadataValueType::Float32, items.len())?;
            for item in items {
                buf.extend_from_slice(&item.to_le_bytes());
            }
        }
        GgufMetadataValue::BoolArray(items) => {
            push_array_header_checked(buf, GgufMetadataValueType::Bool, items.len())?;
            for item in items {
                buf.push(u8::from(*item));
            }
        }
        GgufMetadataValue::StringArray(items) => {
            push_array_header_checked(buf, GgufMetadataValueType::String, items.len())?;
            for item in items {
                push_str_checked(buf, item)?;
            }
        }
        GgufMetadataValue::U64Array(items) => {
            push_array_header_checked(buf, GgufMetadataValueType::Uint64, items.len())?;
            for item in items {
                buf.extend_from_slice(&item.to_le_bytes());
            }
        }
        GgufMetadataValue::I64Array(items) => {
            push_array_header_checked(buf, GgufMetadataValueType::Int64, items.len())?;
            for item in items {
                buf.extend_from_slice(&item.to_le_bytes());
            }
        }
        GgufMetadataValue::F64Array(items) => {
            push_array_header_checked(buf, GgufMetadataValueType::Float64, items.len())?;
            for item in items {
                buf.extend_from_slice(&item.to_le_bytes());
            }
        }
        GgufMetadataValue::Array(items) => {
            let elem_type = items
                .first()
                .map_or(GgufMetadataValueType::Uint8, GgufMetadataValue::value_type);
            push_array_header_checked(buf, elem_type, items.len())?;
            for item in items {
                write_metadata_payload(buf, item)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn write_metadata_payload(buf: &mut Vec<u8>, value: &GgufMetadataValue) -> Result<()> {
    match value {
        GgufMetadataValue::U8(x) => buf.push(*x),
        GgufMetadataValue::I8(x) => buf.extend_from_slice(&x.to_le_bytes()),
        GgufMetadataValue::U16(x) => buf.extend_from_slice(&x.to_le_bytes()),
        GgufMetadataValue::I16(x) => buf.extend_from_slice(&x.to_le_bytes()),
        GgufMetadataValue::U32(x) => buf.extend_from_slice(&x.to_le_bytes()),
        GgufMetadataValue::I32(x) => buf.extend_from_slice(&x.to_le_bytes()),
        GgufMetadataValue::F32(x) => buf.extend_from_slice(&x.to_le_bytes()),
        GgufMetadataValue::Bool(b) => buf.push(u8::from(*b)),
        GgufMetadataValue::String(s) => push_str_checked(buf, s)?,
        GgufMetadataValue::U64(x) => buf.extend_from_slice(&x.to_le_bytes()),
        GgufMetadataValue::I64(x) => buf.extend_from_slice(&x.to_le_bytes()),
        GgufMetadataValue::F64(x) => buf.extend_from_slice(&x.to_le_bytes()),
        GgufMetadataValue::Array(_)
        | GgufMetadataValue::U8Array(_)
        | GgufMetadataValue::I8Array(_)
        | GgufMetadataValue::U16Array(_)
        | GgufMetadataValue::I16Array(_)
        | GgufMetadataValue::U32Array(_)
        | GgufMetadataValue::I32Array(_)
        | GgufMetadataValue::F32Array(_)
        | GgufMetadataValue::BoolArray(_)
        | GgufMetadataValue::StringArray(_)
        | GgufMetadataValue::U64Array(_)
        | GgufMetadataValue::I64Array(_)
        | GgufMetadataValue::F64Array(_) => write_metadata_array_payload(buf, value)?,
    }
    Ok(())
}

pub(crate) fn write_metadata_entry(
    buf: &mut Vec<u8>,
    key: &str,
    value: &GgufMetadataValue,
) -> Result<()> {
    push_str_checked(buf, key)?;
    buf.extend_from_slice(&value.value_type().as_u32().to_le_bytes());
    write_metadata_payload(buf, value)
}

/// Validate that every tensor in `store` satisfies 32-byte (or `general.alignment`) alignment padding (`L144.C.2`).
///
/// # Errors
/// Returns [`Error::Tensor`] if any tensor offset is not aligned.
pub fn verify_gguf_tensor_alignment(store: &GgufMappedStore) -> Result<()> {
    let alignment = store.alignment().max(GGUF_DEFAULT_ALIGNMENT);
    let align_u64 = u64::try_from(alignment)
        .map_err(|e| Error::Tensor(format!("alignment u64 conversion failed: {e}")))?;
    for (name, desc) in store.tensors() {
        if desc.rel_offset % align_u64 != 0 {
            return Err(Error::Tensor(format!(
                "GGUF tensor '{name}' rel_offset {} is not aligned to {alignment} bytes",
                desc.rel_offset
            )));
        }
        if desc.abs_offset % alignment != 0 {
            return Err(Error::Tensor(format!(
                "GGUF tensor '{name}' abs_offset {} is not aligned to {alignment} bytes",
                desc.abs_offset
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gguf_writer_roundtrip_aligned() -> Result<()> {
        let mut writer = GgufWriter::new();
        writer.add_string("general.architecture", "llama");
        writer.add_u32("llama.block_count", 2);
        writer.add_u64("llama.context_length", 512);
        writer.add_f32("llama.rope.freq_base", 10_000.0);
        writer.add_string_array(
            "tokenizer.ggml.tokens",
            vec!["<unk>".to_owned(), "<s>".to_owned(), "</s>".to_owned()],
        );

        // 17 f32s = 68 bytes (not a multiple of 32)
        let t1_data: Vec<u8> = (0..68u8).collect();
        writer.add_tensor(
            "token_embd.weight",
            vec![17],
            GgufTensorType::F32,
            t1_data.clone(),
        );

        // 32 bf16s = 64 bytes
        let t2_data: Vec<u8> = (0..64u8).map(|x| x.wrapping_add(10)).collect();
        writer.add_tensor(
            "output_norm.weight",
            vec![32],
            GgufTensorType::BF16,
            t2_data.clone(),
        );

        let (bytes, receipt) = writer.build_bytes()?;
        assert_eq!(receipt.tensor_count, 2);
        assert_eq!(receipt.metadata_kv_count, 5);
        assert_eq!(receipt.data_section_offset % 32, 0);

        let store = GgufMappedStore::from_vec(bytes)?;
        verify_gguf_tensor_alignment(&store)?;

        assert_eq!(store.architecture(), Some("llama"));
        assert_eq!(store.tensor_bytes("token_embd.weight")?, t1_data.as_slice());
        assert_eq!(
            store.tensor_bytes("output_norm.weight")?,
            t2_data.as_slice()
        );

        Ok(())
    }

    #[test]
    fn test_gguf_writer_unaligned_fails_alignment_verification() -> Result<()> {
        let mut writer = GgufWriter::new().with_unaligned_tensor_padding(true);
        writer.add_string("general.architecture", "llama");

        // 17 f32s = 68 bytes -> unaligned subsequent tensor offset
        let t1_data: Vec<u8> = vec![1u8; 68];
        writer.add_tensor("t1", vec![17], GgufTensorType::F32, t1_data);
        let t2_data: Vec<u8> = vec![2u8; 32];
        writer.add_tensor("t2", vec![16], GgufTensorType::BF16, t2_data);

        let (bytes, _receipt) = writer.build_bytes()?;
        let store = GgufMappedStore::from_vec(bytes)?;

        let result = verify_gguf_tensor_alignment(&store);
        assert!(
            result.is_err(),
            "unaligned tensor padding must fail alignment check"
        );
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("is not aligned to 32 bytes"),
            "error message must mention alignment: {err_msg}"
        );

        Ok(())
    }

    #[test]
    fn test_gguf_writer_write_to_file() -> Result<()> {
        let temp_dir = tempfile::tempdir()?;
        let file_path = temp_dir.path().join("sub").join("test_model.gguf");

        let mut writer = GgufWriter::new();
        writer.add_string("general.architecture", "llama");
        let t_data = vec![0u8; 64];
        writer.add_tensor("w", vec![32], GgufTensorType::BF16, t_data.clone());

        let receipt = writer.write_to_file(&file_path)?;
        assert!(file_path.exists());
        assert_eq!(receipt.tensor_count, 1);

        let store = GgufMappedStore::open(&file_path)?;
        verify_gguf_tensor_alignment(&store)?;
        assert_eq!(store.tensor_bytes("w")?, t_data.as_slice());

        Ok(())
    }
}
