//! Zero-mmap GGUF v3 header, metadata KV, and tensor descriptor parser (`L189.A`).
//!
//! Reads only the header prefix of a GGUF file via `Read + Seek` so multi-tens-of-gibibyte
//! sidecars (`ple-fp8.gguf` `47.68 GiB`, `model-skeleton.gguf` `5.58 GiB`) can be inspected and
//! streamed via `pread` without ever mapping the tensor payload into virtual memory or page cache.

use std::{
    collections::HashMap,
    io::{BufReader, Read, Seek, SeekFrom},
};

use flm_common::{Error, Result};
use flm_quant::strata::strata_type_row_bytes;

/// GGUF 4-byte ASCII magic (`b"GGUF"`).
pub const GGUF_V3_MAGIC: &[u8; 4] = b"GGUF";
/// Supported GGUF format version (`3`).
pub const GGUF_V3_VERSION: u32 = 3;
/// Default GGUF data-section byte alignment (`32`).
pub const GGUF_V3_DEFAULT_ALIGNMENT: u64 = 32;
/// Fixed GGUF v3 leading header byte length (`magic[4] + version[4] + n_tensors[8] + n_kv[8] = 24`).
pub const GGUF_V3_PREFIX_BYTES: u64 = 24;
/// Metadata key overriding default data alignment.
const KV_GENERAL_ALIGNMENT: &str = "general.alignment";
/// Maximum allowed tensor count in a single GGUF header (`1_048_576`).
const MAX_TENSOR_COUNT: u64 = 1_048_576;
/// Maximum allowed KV entry count in a single GGUF header (`262_144`).
const MAX_KV_COUNT: u64 = 262_144;
/// Maximum allowed string byte length in a single GGUF header (`64 MiB`).
const MAX_STRING_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum allowed array element count in a single GGUF header (`4_194_304`).
const MAX_ARRAY_LEN: u64 = 4_194_304;
/// Maximum allowed tensor dimensionality (`4`).
const MAX_TENSOR_DIMS: u32 = 4;
/// Buffered reader capacity for GGUF header parsing (`256 KiB`).
const HEADER_READER_CAPACITY: usize = 256 * 1024;

// GGUF v3 metadata value type tags.
const META_U8: u32 = 0;
const META_I8: u32 = 1;
const META_U16: u32 = 2;
const META_I16: u32 = 3;
const META_U32: u32 = 4;
const META_I32: u32 = 5;
const META_F32: u32 = 6;
const META_BOOL: u32 = 7;
const META_STRING: u32 = 8;
const META_ARRAY: u32 = 9;
const META_U64: u32 = 10;
const META_I64: u32 = 11;
const META_F64: u32 = 12;

/// Keys holding large embedded BPE tokenizer arrays that are skipped during header-only skeleton
/// parsing so opening `model-skeleton.gguf` allocates `< 1 MiB` instead of duplicating `248,320`
/// strings already read from `tokenizer/`.
const SKIPPED_BULK_KV_KEYS: &[&str] = &[
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.scores",
];

/// Typed metadata value parsed from a GGUF v3 header.
#[derive(Debug, Clone, PartialEq)]
pub enum StrataGgufValue {
    /// Unsigned integer widened to `u64`.
    UInt(u64),
    /// Signed integer widened to `i64`.
    Int(i64),
    /// Floating-point scalar widened to `f64`.
    Float(f64),
    /// Boolean scalar.
    Bool(bool),
    /// UTF-8 string value.
    String(String),
    /// Array of unsigned integers.
    UIntArray(Vec<u64>),
    /// Array of signed integers.
    IntArray(Vec<i64>),
    /// Array of booleans.
    BoolArray(Vec<bool>),
    /// Skipped bulk array recording only its element count (e.g. `tokenizer.ggml.tokens`).
    SkippedArray {
        /// Number of elements declared in the skipped array.
        len: usize,
    },
}

impl StrataGgufValue {
    /// Extract a string slice if this value is [`Self::String`].
    #[must_use]
    pub const fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Extract a non-negative `u64` integer from [`Self::UInt`] or non-negative [`Self::Int`].
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::UInt(v) => Some(v),
            Self::Int(v) => (v >= 0).then_some(v.cast_unsigned()),
            _ => None,
        }
    }

    /// Extract an `f64` scalar from [`Self::Float`], [`Self::UInt`], or [`Self::Int`].
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Float(v) => Some(v),
            Self::UInt(v) => Some(super::num::u64_to_f64(v)),
            Self::Int(v) => Some(super::num::i64_to_f64(v)),
            _ => None,
        }
    }

    /// Extract a `bool` scalar.
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    /// Extract a `u64` list from [`Self::UIntArray`] or non-negative [`Self::IntArray`].
    #[must_use]
    pub fn to_u64_vec(&self) -> Option<Vec<u64>> {
        match self {
            Self::UIntArray(v) => Some(v.clone()),
            Self::IntArray(v) => {
                let mut out = Vec::with_capacity(v.len());
                for &item in v {
                    let Ok(u) = u64::try_from(item) else {
                        return None;
                    };
                    out.push(u);
                }
                Some(out)
            }
            _ => None,
        }
    }

    /// Extract a boolean slice from [`Self::BoolArray`].
    #[must_use]
    pub const fn as_bool_slice(&self) -> Option<&[bool]> {
        match self {
            Self::BoolArray(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Return the declared array length for any array variant (including [`Self::SkippedArray`]).
    #[must_use]
    pub const fn array_len(&self) -> Option<usize> {
        match self {
            Self::UIntArray(v) => Some(v.len()),
            Self::IntArray(v) => Some(v.len()),
            Self::BoolArray(v) => Some(v.len()),
            Self::SkippedArray { len } => Some(*len),
            _ => None,
        }
    }
}

/// Validated tensor descriptor inside a parsed GGUF v3 file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrataGgufTensor {
    /// Tensor name (e.g. `"blk.0.attn_qkv.weight"`).
    pub name: String,
    /// GGML dimensions `[ne0, ne1, ...]` with `ne0` fastest (contiguous inner axis).
    pub dims: Vec<u64>,
    /// Raw GGML tensor type ID (`F32`, `F16`, `Q4_0`, `Q8_0`, `Q3_K`, `IQ4_NL`, `I8`, `BF16`, `NVFP4`).
    pub ggml_type: u32,
    /// Byte offset relative to [`StrataGgufHeader::data_offset`].
    pub rel_offset: u64,
    /// Absolute file byte offset (`data_offset + rel_offset`).
    pub file_offset: u64,
    /// Validated payload byte length derived from `dims` and `ggml_type`.
    pub byte_len: u64,
}

/// Parsed GGUF v3 header containing metadata KVs, validated tensor table, and payload offset.
#[derive(Debug, Clone)]
pub struct StrataGgufHeader {
    /// Total file size in bytes.
    pub file_size: u64,
    /// Payload alignment in bytes (default `32`).
    pub alignment: u64,
    /// Byte offset where the tensor data section begins.
    pub data_offset: u64,
    /// Parsed metadata key-value map.
    pub metadata: HashMap<String, StrataGgufValue>,
    /// Validated tensor map keyed by tensor name.
    pub tensors: HashMap<String, StrataGgufTensor>,
}

/// Ordered raw tensor descriptor parsed from a GGUF v3 header for streaming shard slicing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorHeaderEntry {
    /// Tensor name (e.g. `"blk.0.attn_qkv.weight"`).
    pub name: String,
    /// GGML dimensions `[ne0, ne1, ...]`.
    pub dims: Vec<u64>,
    /// Raw GGML tensor type ID.
    pub ggml_type: u32,
    /// Absolute byte offset in the source file (`data_offset + rel_offset`).
    pub abs_data_offset: u64,
    /// Validated payload length in bytes.
    pub byte_len: u64,
    /// Data section byte alignment (`general.alignment`, default `32`).
    pub alignment: u64,
}

/// Complete GGUF v3 header framing with exact KV-section boundary and ordered tensor descriptors.
#[derive(Debug, Clone)]
pub struct GgufV3RawLayout {
    /// Raw `kv_count` stored at bytes `16..24` of the source GGUF header.
    pub kv_count: u64,
    /// Exact byte offset immediately following the last KV entry (start of the tensor descriptor table).
    pub kv_end_offset: u64,
    /// Validated data section byte alignment (`general.alignment`, default `32`).
    pub alignment: u64,
    /// Ordered list of validated tensor entries in source file order.
    pub tensors: Vec<TensorHeaderEntry>,
    /// Parsed [`StrataGgufHeader`] sharing metadata and tensor map.
    pub header: StrataGgufHeader,
}

fn read_u8<R: Read>(r: &mut R, ctx: &str) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)
        .map_err(|e| Error::Config(format!("{ctx}: truncated GGUF u8: {e}")))?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R, ctx: &str) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)
        .map_err(|e| Error::Config(format!("{ctx}: truncated GGUF u16: {e}")))?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R, ctx: &str) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)
        .map_err(|e| Error::Config(format!("{ctx}: truncated GGUF u32: {e}")))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R, ctx: &str) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)
        .map_err(|e| Error::Config(format!("{ctx}: truncated GGUF u64: {e}")))?;
    Ok(u64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R, ctx: &str) -> Result<String> {
    let len = read_u64(r, ctx)?;
    if len > MAX_STRING_BYTES {
        return Err(Error::Config(format!(
            "{ctx}: GGUF string length {len} exceeds limit {MAX_STRING_BYTES}"
        )));
    }
    let len_usize = usize::try_from(len)
        .map_err(|_e| Error::Config(format!("{ctx}: GGUF string length {len} overflows usize")))?;
    let mut buf = vec![0u8; len_usize];
    r.read_exact(&mut buf)
        .map_err(|e| Error::Config(format!("{ctx}: truncated GGUF string ({len} B): {e}")))?;
    String::from_utf8(buf)
        .map_err(|e| Error::Config(format!("{ctx}: invalid UTF-8 in GGUF string: {e}")))
}

const fn fixed_meta_elem_size(vtype: u32) -> Option<u64> {
    match vtype {
        META_U8 | META_I8 | META_BOOL => Some(1),
        META_U16 | META_I16 => Some(2),
        META_U32 | META_I32 | META_F32 => Some(4),
        META_U64 | META_I64 | META_F64 => Some(8),
        _ => None,
    }
}

fn skip_meta_value<R: Read + Seek>(r: &mut BufReader<R>, vtype: u32, ctx: &str) -> Result<()> {
    if let Some(sz) = fixed_meta_elem_size(vtype) {
        let delta =
            i64::try_from(sz).map_err(|_e| Error::Config(format!("{ctx}: GGUF skip overflow")))?;
        r.seek_relative(delta)
            .map_err(|e| Error::Config(format!("{ctx}: GGUF seek failed: {e}")))?;
        return Ok(());
    }
    match vtype {
        META_STRING => {
            let len = read_u64(r, ctx)?;
            if len > MAX_STRING_BYTES {
                return Err(Error::Config(format!(
                    "{ctx}: GGUF skipped string length {len} exceeds limit"
                )));
            }
            let delta = i64::try_from(len)
                .map_err(|_e| Error::Config(format!("{ctx}: GGUF string skip overflow")))?;
            r.seek_relative(delta)
                .map_err(|e| Error::Config(format!("{ctx}: GGUF string seek failed: {e}")))?;
            Ok(())
        }
        META_ARRAY => {
            let elem_type = read_u32(r, ctx)?;
            let count = read_u64(r, ctx)?;
            if count > MAX_ARRAY_LEN {
                return Err(Error::Config(format!(
                    "{ctx}: GGUF array length {count} exceeds limit {MAX_ARRAY_LEN}"
                )));
            }
            if let Some(esz) = fixed_meta_elem_size(elem_type) {
                let bytes_u64 = count
                    .checked_mul(esz)
                    .ok_or_else(|| Error::Config(format!("{ctx}: GGUF array byte overflow")))?;
                let bytes = i64::try_from(bytes_u64)
                    .map_err(|_e| Error::Config(format!("{ctx}: GGUF array byte overflow")))?;
                r.seek_relative(bytes)
                    .map_err(|e| Error::Config(format!("{ctx}: GGUF array seek failed: {e}")))?;
            } else {
                for _ in 0..count {
                    skip_meta_value(r, elem_type, ctx)?;
                }
            }
            Ok(())
        }
        other => Err(Error::Config(format!(
            "{ctx}: unknown GGUF metadata value type {other}"
        ))),
    }
}

fn read_meta_value<R: Read + Seek>(
    r: &mut BufReader<R>,
    key: &str,
    vtype: u32,
    ctx: &str,
) -> Result<StrataGgufValue> {
    match vtype {
        META_U8 => Ok(StrataGgufValue::UInt(u64::from(read_u8(r, ctx)?))),
        META_I8 => Ok(StrataGgufValue::Int(i64::from(
            read_u8(r, ctx)?.cast_signed(),
        ))),
        META_U16 => Ok(StrataGgufValue::UInt(u64::from(read_u16(r, ctx)?))),
        META_I16 => Ok(StrataGgufValue::Int(i64::from(
            read_u16(r, ctx)?.cast_signed(),
        ))),
        META_U32 => Ok(StrataGgufValue::UInt(u64::from(read_u32(r, ctx)?))),
        META_I32 => Ok(StrataGgufValue::Int(i64::from(
            read_u32(r, ctx)?.cast_signed(),
        ))),
        META_U64 => Ok(StrataGgufValue::UInt(read_u64(r, ctx)?)),
        META_I64 => Ok(StrataGgufValue::Int(read_u64(r, ctx)?.cast_signed())),
        META_F32 => Ok(StrataGgufValue::Float(f64::from(f32::from_bits(read_u32(
            r, ctx,
        )?)))),
        META_F64 => Ok(StrataGgufValue::Float(f64::from_bits(read_u64(r, ctx)?))),
        META_BOOL => {
            let b = read_u8(r, ctx)?;
            match b {
                0 => Ok(StrataGgufValue::Bool(false)),
                1 => Ok(StrataGgufValue::Bool(true)),
                other => Err(Error::Config(format!(
                    "{ctx}: invalid GGUF bool byte {other} for key '{key}'"
                ))),
            }
        }
        META_STRING => Ok(StrataGgufValue::String(read_string(r, ctx)?)),
        META_ARRAY => {
            let elem_type = read_u32(r, ctx)?;
            let count = read_u64(r, ctx)?;
            if count > MAX_ARRAY_LEN {
                return Err(Error::Config(format!(
                    "{ctx}: GGUF array '{key}' length {count} exceeds limit {MAX_ARRAY_LEN}"
                )));
            }
            let count_usize = usize::try_from(count).map_err(|_e| {
                Error::Config(format!("{ctx}: GGUF array '{key}' length overflows usize"))
            })?;
            if SKIPPED_BULK_KV_KEYS.contains(&key) {
                if let Some(esz) = fixed_meta_elem_size(elem_type) {
                    let bytes_u64 = count
                        .checked_mul(esz)
                        .ok_or_else(|| Error::Config(format!("{ctx}: GGUF array skip overflow")))?;
                    let bytes = i64::try_from(bytes_u64)
                        .map_err(|_e| Error::Config(format!("{ctx}: GGUF array skip overflow")))?;
                    r.seek_relative(bytes)
                        .map_err(|e| Error::Config(format!("{ctx}: GGUF seek failed: {e}")))?;
                } else {
                    for _ in 0..count {
                        skip_meta_value(r, elem_type, ctx)?;
                    }
                }
                return Ok(StrataGgufValue::SkippedArray { len: count_usize });
            }
            match elem_type {
                META_U8 | META_U16 | META_U32 | META_U64 => {
                    let mut out = Vec::with_capacity(count_usize);
                    for _ in 0..count_usize {
                        let v = match elem_type {
                            META_U8 => u64::from(read_u8(r, ctx)?),
                            META_U16 => u64::from(read_u16(r, ctx)?),
                            META_U32 => u64::from(read_u32(r, ctx)?),
                            _ => read_u64(r, ctx)?,
                        };
                        out.push(v);
                    }
                    Ok(StrataGgufValue::UIntArray(out))
                }
                META_I8 | META_I16 | META_I32 | META_I64 => {
                    let mut out = Vec::with_capacity(count_usize);
                    for _ in 0..count_usize {
                        let v = match elem_type {
                            META_I8 => i64::from(read_u8(r, ctx)?.cast_signed()),
                            META_I16 => i64::from(read_u16(r, ctx)?.cast_signed()),
                            META_I32 => i64::from(read_u32(r, ctx)?.cast_signed()),
                            _ => read_u64(r, ctx)?.cast_signed(),
                        };
                        out.push(v);
                    }
                    Ok(StrataGgufValue::IntArray(out))
                }
                META_BOOL => {
                    let mut out = Vec::with_capacity(count_usize);
                    for _ in 0..count_usize {
                        let b = read_u8(r, ctx)?;
                        if b > 1 {
                            return Err(Error::Config(format!(
                                "{ctx}: invalid GGUF bool element {b} in '{key}'"
                            )));
                        }
                        out.push(b != 0);
                    }
                    Ok(StrataGgufValue::BoolArray(out))
                }
                _ => {
                    for _ in 0..count {
                        skip_meta_value(r, elem_type, ctx)?;
                    }
                    Ok(StrataGgufValue::SkippedArray { len: count_usize })
                }
            }
        }
        other => Err(Error::Config(format!(
            "{ctx}: unknown GGUF metadata value type {other} for key '{key}'"
        ))),
    }
}

fn compute_tensor_bytes(name: &str, dims: &[u64], ggml_type: u32, ctx: &str) -> Result<u64> {
    let Some(&ne0) = dims.first() else {
        return Err(Error::InvalidShape(format!(
            "{ctx}: tensor '{name}' has zero dimensions"
        )));
    };
    if dims.contains(&0) {
        return Err(Error::InvalidShape(format!(
            "{ctx}: tensor '{name}' has zero extent in dims {dims:?}"
        )));
    }
    let ne0_usize = usize::try_from(ne0).map_err(|_e| {
        Error::InvalidShape(format!("{ctx}: tensor '{name}' ne0={ne0} overflows usize"))
    })?;
    let row_bytes = strata_type_row_bytes(ggml_type, ne0_usize).map_err(|err| {
        Error::InvalidShape(format!("{ctx}: tensor '{name}' (dims={dims:?}): {err}"))
    })? as u64;
    let mut total = row_bytes;
    for &d in dims.iter().skip(1) {
        total = total.checked_mul(d).ok_or_else(|| {
            Error::InvalidShape(format!("{ctx}: tensor '{name}' byte count overflows u64"))
        })?;
    }
    Ok(total)
}

/// Parse and strictly validate a GGUF v3 header, returning exact KV-section end offset and
/// ordered tensor descriptors for zero-copy streaming shard slicing.
///
/// # Errors
/// Returns [`Error::Config`] or [`Error::InvalidShape`] on bad magic, unsupported version,
/// duplicate keys/tensors, invalid types/shapes, or truncated payload bounds.
pub fn parse_gguf_v3_raw_layout<R: Read + Seek>(
    mut raw_reader: R,
    file_size: u64,
    ctx: &str,
) -> Result<GgufV3RawLayout> {
    raw_reader
        .seek(SeekFrom::Start(0))
        .map_err(|e| Error::Config(format!("{ctx}: failed seeking GGUF start: {e}")))?;
    let mut r = BufReader::with_capacity(HEADER_READER_CAPACITY, raw_reader);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)
        .map_err(|e| Error::Config(format!("{ctx}: truncated GGUF magic: {e}")))?;
    if &magic != GGUF_V3_MAGIC {
        return Err(Error::Config(format!(
            "{ctx}: invalid GGUF magic {magic:?} (expected b\"GGUF\")"
        )));
    }
    let version = read_u32(&mut r, ctx)?;
    if version != GGUF_V3_VERSION {
        return Err(Error::Config(format!(
            "{ctx}: unsupported GGUF version {version} (expected {GGUF_V3_VERSION})"
        )));
    }
    let n_tensors = read_u64(&mut r, ctx)?;
    let n_kv = read_u64(&mut r, ctx)?;
    if n_tensors > MAX_TENSOR_COUNT || n_kv > MAX_KV_COUNT {
        return Err(Error::Config(format!(
            "{ctx}: GGUF header counts out of bounds (n_tensors={n_tensors}, n_kv={n_kv})"
        )));
    }

    let kv_cap = usize::try_from(n_kv)
        .map_err(|_e| Error::Config(format!("{ctx}: n_kv={n_kv} overflows usize")))?;
    let mut metadata = HashMap::with_capacity(kv_cap);
    for _ in 0..n_kv {
        let key = read_string(&mut r, ctx)?;
        let vtype = read_u32(&mut r, ctx)?;
        let val = read_meta_value(&mut r, &key, vtype, ctx)?;
        if metadata.insert(key.clone(), val).is_some() {
            return Err(Error::Config(format!(
                "{ctx}: duplicate GGUF metadata key '{key}'"
            )));
        }
    }
    let kv_end_offset = r
        .stream_position()
        .map_err(|e| Error::Config(format!("{ctx}: failed reading KV end position: {e}")))?;

    let alignment = match metadata.get(KV_GENERAL_ALIGNMENT) {
        Some(v) => {
            let a = v.as_u64().ok_or_else(|| {
                Error::Config(format!("{ctx}: non-integer {KV_GENERAL_ALIGNMENT}"))
            })?;
            if a == 0 || !a.is_power_of_two() {
                return Err(Error::Config(format!(
                    "{ctx}: {KV_GENERAL_ALIGNMENT}={a} must be a non-zero power of two"
                )));
            }
            a
        }
        None => GGUF_V3_DEFAULT_ALIGNMENT,
    };

    let tensor_cap = usize::try_from(n_tensors)
        .map_err(|_e| Error::Config(format!("{ctx}: n_tensors={n_tensors} overflows usize")))?;
    let mut raw_tensors = Vec::with_capacity(tensor_cap);
    for _ in 0..n_tensors {
        let name = read_string(&mut r, ctx)?;
        let n_dims = read_u32(&mut r, ctx)?;
        if n_dims == 0 || n_dims > MAX_TENSOR_DIMS {
            return Err(Error::InvalidShape(format!(
                "{ctx}: tensor '{name}' has invalid n_dims={n_dims}"
            )));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(read_u64(&mut r, ctx)?);
        }
        let ggml_type = read_u32(&mut r, ctx)?;
        let rel_offset = read_u64(&mut r, ctx)?;
        let byte_len = compute_tensor_bytes(&name, &dims, ggml_type, ctx)?;
        raw_tensors.push((name, dims, ggml_type, rel_offset, byte_len));
    }

    let header_end = r
        .stream_position()
        .map_err(|e| Error::Config(format!("{ctx}: failed reading stream position: {e}")))?;
    let rem = header_end % alignment;
    let pad = if rem == 0 { 0 } else { alignment - rem };
    let data_offset = header_end
        .checked_add(pad)
        .ok_or_else(|| Error::Config(format!("{ctx}: GGUF data_offset overflow")))?;
    if data_offset > file_size {
        return Err(Error::Config(format!(
            "{ctx}: GGUF data_offset {data_offset} exceeds file size {file_size}"
        )));
    }
    let payload_avail = file_size - data_offset;

    let mut tensors = HashMap::with_capacity(raw_tensors.len());
    let mut ordered_tensors = Vec::with_capacity(raw_tensors.len());
    for (name, dims, ggml_type, rel_offset, byte_len) in raw_tensors {
        if rel_offset > payload_avail || byte_len > payload_avail - rel_offset {
            return Err(Error::Config(format!(
                "{ctx}: truncated GGUF tensor '{name}': rel_offset={rel_offset} + len={byte_len} exceeds payload {payload_avail}"
            )));
        }
        let file_offset = data_offset + rel_offset;
        ordered_tensors.push(TensorHeaderEntry {
            name: name.clone(),
            dims: dims.clone(),
            ggml_type,
            abs_data_offset: file_offset,
            byte_len,
            alignment,
        });
        let desc = StrataGgufTensor {
            name: name.clone(),
            dims,
            ggml_type,
            rel_offset,
            file_offset,
            byte_len,
        };
        if tensors.insert(name.clone(), desc).is_some() {
            return Err(Error::Config(format!(
                "{ctx}: duplicate GGUF tensor name '{name}'"
            )));
        }
    }

    Ok(GgufV3RawLayout {
        kv_count: n_kv,
        kv_end_offset,
        alignment,
        tensors: ordered_tensors,
        header: StrataGgufHeader {
            file_size,
            alignment,
            data_offset,
            metadata,
            tensors,
        },
    })
}

/// Parse and strictly validate a GGUF v3 header from any seekable reader without mapping the data
/// section (`L189.A`).
///
/// # Errors
/// Returns [`Error::Config`] or [`Error::InvalidShape`] on bad magic, unsupported version,
/// duplicate keys/tensors, invalid types/shapes, or truncated payload bounds.
pub fn parse_gguf_v3_header<R: Read + Seek>(
    raw_reader: R,
    file_size: u64,
    ctx: &str,
) -> Result<StrataGgufHeader> {
    parse_gguf_v3_raw_layout(raw_reader, file_size, ctx).map(|layout| layout.header)
}

/// Seekable 64-bit [`Read`] + [`Seek`] adapter over any [`flm_safetensors::ByteSource`] (`L191.C`).
///
/// Streams only header metadata/tensor-table bytes via [`flm_safetensors::ByteSource::read_exact_at_u64`],
/// avoiding full-file allocation on multi-tens-of-gibibyte OPFS or `pread` sidecars.
pub struct ByteSourceReader<'a> {
    source: &'a dyn flm_safetensors::ByteSource,
    pos: u64,
}

impl std::fmt::Debug for ByteSourceReader<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ByteSourceReader")
            .field("len", &self.source.len_u64())
            .field("pos", &self.pos)
            .finish()
    }
}

impl<'a> ByteSourceReader<'a> {
    /// Wrap `source` starting at byte offset `0`.
    #[inline]
    #[must_use]
    pub const fn new(source: &'a dyn flm_safetensors::ByteSource) -> Self {
        Self { source, pos: 0 }
    }
}

impl Read for ByteSourceReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let total = self.source.len_u64();
        if self.pos >= total || buf.is_empty() {
            return Ok(0);
        }
        let avail = total - self.pos;
        let max_buf = buf.len() as u64;
        let clamped = avail.min(max_buf);
        let to_read = match usize::try_from(clamped) {
            Ok(n) => n,
            Err(_overflow) => buf.len(),
        };
        let dst = super::num::sub_mut(buf, 0, to_read);
        self.source
            .read_exact_at_u64(self.pos, dst)
            .map_err(|err| std::io::Error::other(err.to_string()))?;
        self.pos = self.pos.saturating_add(dst.len() as u64);
        Ok(dst.len())
    }
}

impl Seek for ByteSourceReader<'_> {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        let total = self.source.len_u64();
        let next = match pos {
            SeekFrom::Start(off) => Some(off),
            SeekFrom::Current(delta) => {
                if delta >= 0 {
                    self.pos.checked_add(delta.cast_unsigned())
                } else {
                    self.pos.checked_sub(delta.unsigned_abs())
                }
            }
            SeekFrom::End(delta) => {
                if delta >= 0 {
                    total.checked_add(delta.cast_unsigned())
                } else {
                    total.checked_sub(delta.unsigned_abs())
                }
            }
        }
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "invalid seek offset on Strata ByteSource",
            )
        })?;
        self.pos = next;
        Ok(next)
    }
}

/// Parse and validate a GGUF v3 header directly from a [`flm_safetensors::ByteSource`] (`L191.C`).
///
/// # Errors
/// Propagates any [`parse_gguf_v3_header`] validation or read error.
pub fn parse_gguf_v3_header_from_byte_source(
    source: &dyn flm_safetensors::ByteSource,
    ctx: &str,
) -> Result<StrataGgufHeader> {
    parse_gguf_v3_header(ByteSourceReader::new(source), source.len_u64(), ctx)
}

/// Parse and validate a GGUF v3 raw layout directly from a [`flm_safetensors::ByteSource`].
///
/// # Errors
/// Propagates any [`parse_gguf_v3_raw_layout`] validation or read error.
pub fn parse_gguf_v3_raw_layout_from_byte_source(
    source: &dyn flm_safetensors::ByteSource,
    ctx: &str,
) -> Result<GgufV3RawLayout> {
    parse_gguf_v3_raw_layout(ByteSourceReader::new(source), source.len_u64(), ctx)
}
