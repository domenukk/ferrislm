//! Zero-copy GGUF v3 checkpoint reader ([`GgufMappedStore`]) and Ollama `Modelfile` parser (`L115.C.2`).
//!
//! Parses GGUF v3 headers, KV metadata (`general.architecture`, `tokenizer.ggml.*`, `rope.freq_base`,
//! `tokenizer.chat_template`), and 32/256-aligned `Q4_K`, `IQ4_NL`, `Q8_0`, `F16`, `BF16`, and `F32`
//! tensor byte ranges directly over [`ByteSource`] / [`MmapSource`] with `0 B` weight conversion copy.

#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
use std::{collections::BTreeMap, path::Path, sync::Arc};

use flm_common::{Error, Result};

#[cfg(not(target_arch = "wasm32"))]
use crate::source::MmapSource;
use crate::source::{ByteSource, SliceSource};

/// GGUF 4-byte file magic (`"GGUF"`).
pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
/// Supported GGUF specification version (`v3`).
pub const GGUF_VERSION_V3: u32 = 3;
/// Default tensor payload byte alignment in GGUF v3 (`32` bytes).
pub const GGUF_DEFAULT_ALIGNMENT: usize = 32;

/// GGUF tensor quantization / storage element type (`ggml_type`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgufTensorType {
    /// 32-bit float (`0`).
    F32 = 0,
    /// 16-bit float (`1`).
    F16 = 1,
    /// 4-bit block quant (`2`).
    Q4_0 = 2,
    /// 4-bit block quant with min (`3`).
    Q4_1 = 3,
    /// 5-bit block quant (`6`).
    Q5_0 = 6,
    /// 5-bit block quant with min (`7`).
    Q5_1 = 7,
    /// 8-bit block quant (`8`).
    Q8_0 = 8,
    /// 8-bit block quant with sum (`9`).
    Q8_1 = 9,
    /// 2-bit K-quant super-block (`10`).
    Q2K = 10,
    /// 3-bit K-quant super-block (`11`).
    Q3K = 11,
    /// 4-bit K-quant super-block (`12`).
    Q4K = 12,
    /// 5-bit K-quant super-block (`13`).
    Q5K = 13,
    /// 6-bit K-quant super-block (`14`).
    Q6K = 14,
    /// 8-bit K-quant activation block (`15`).
    Q8K = 15,
    /// 2-bit non-linear XXS quant (`16`).
    Iq2Xxs = 16,
    /// 2-bit non-linear XS quant (`17`).
    Iq2Xs = 17,
    /// 3-bit non-linear XXS quant (`18`).
    Iq3Xxs = 18,
    /// 1-bit non-linear S quant (`19`).
    Iq1S = 19,
    /// 4-bit non-linear NL quant (`20`).
    Iq4Nl = 20,
    /// 3-bit non-linear S quant (`21`).
    Iq3S = 21,
    /// 2-bit non-linear S quant (`22`).
    Iq2S = 22,
    /// 4-bit non-linear XS quant (`23`).
    Iq4Xs = 23,
    /// Signed 8-bit int (`24`).
    I8 = 24,
    /// Signed 16-bit int (`25`).
    I16 = 25,
    /// Signed 32-bit int (`26`).
    I32 = 26,
    /// Signed 64-bit int (`27`).
    I64 = 27,
    /// 64-bit float (`28`).
    F64 = 28,
    /// 1-bit non-linear M quant (`29`).
    Iq1M = 29,
    /// 16-bit brain float (`30`).
    BF16 = 30,
    /// Base-3 ternary quant (`34`).
    Tq1_0 = 34,
    /// 2-bit ternary quant (`35`).
    Tq2_0 = 35,
    /// Micro-scaling 4-bit floating-point quant (`39`, `32` elems / `17` bytes).
    Mxfp4 = 39,
    /// NVIDIA micro-scaling 4-bit floating-point quant (`40`, `64` elems / `36` bytes).
    Nvfp4 = 40,
    /// 1-bit sign quant (`41`, `128` elems / `18` bytes: `f16 d` + `qs[16]`).
    Q1_0 = 41,
    /// Mainline `llama.cpp` group-64 2-bit quant (`42`, `64` elems / `18` bytes: `f16 d` + `qs[16]`).
    Q2_0 = 42,
    /// `PrismML` group-128 packed 2-bit ternary quant (`142`, `128` elems / `34` bytes: `f16 d` + `qs[32]`).
    Pq2_0 = 142,
    /// `PrismML` 1.75 bpw base-3 ternary quant (`143`, `128` elems / `28` bytes: `qs[24]` + `qh[2]` + `f16 d`).
    Ptq1_0 = 143,
}

const MXFP4_TYPE_CODE: u32 = 39;
const MXFP4_BLOCK_ELEMS: usize = 32;
const MXFP4_BLOCK_SHIFT: u32 = 5;
const MXFP4_BLOCK_BYTES: usize = 17;

const NVFP4_TYPE_CODE: u32 = 40;
const NVFP4_BLOCK_ELEMS: usize = 64;
const NVFP4_BLOCK_SHIFT: u32 = 6;
const NVFP4_BLOCK_BYTES: usize = 36;

const Q1_0_TYPE_CODE: u32 = 41;
const Q1_0_BLOCK_ELEMS: usize = 128;
const Q1_0_BLOCK_SHIFT: u32 = 7;
const Q1_0_BLOCK_BYTES: usize = 18;

const Q2_0_TYPE_CODE: u32 = 42;
const Q2_0_BLOCK_ELEMS: usize = 64;
const Q2_0_BLOCK_SHIFT: u32 = 6;
const Q2_0_BLOCK_BYTES: usize = 18;

const PQ2_0_TYPE_CODE: u32 = 142;
pub(super) const PQ2_0_BLOCK_ELEMS: usize = 128;
pub(super) const PQ2_0_BLOCK_SHIFT: u32 = 7;
pub(super) const PQ2_0_BLOCK_BYTES: usize = 34;

const PTQ1_0_TYPE_CODE: u32 = 143;
/// Size of a dimension that does not change a tensor's shape.
const UNIT_DIM: u64 = 1;
const PTQ1_0_BLOCK_ELEMS: usize = 128;
const PTQ1_0_BLOCK_SHIFT: u32 = 7;
const PTQ1_0_BLOCK_BYTES: usize = 28;

impl GgufTensorType {
    /// Convert a raw `ggml_type` `u32` code into [`Self`].
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if the type code is unknown.
    pub fn from_u32(code: u32) -> Result<Self> {
        let t = match code {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::Iq1M,
            30 => Self::BF16,
            34 => Self::Tq1_0,
            35 => Self::Tq2_0,
            MXFP4_TYPE_CODE => Self::Mxfp4,
            NVFP4_TYPE_CODE => Self::Nvfp4,
            Q1_0_TYPE_CODE => Self::Q1_0,
            Q2_0_TYPE_CODE => Self::Q2_0,
            PQ2_0_TYPE_CODE => Self::Pq2_0,
            PTQ1_0_TYPE_CODE => Self::Ptq1_0,
            other => {
                return Err(Error::Tensor(format!(
                    "unsupported GGUF ggml_type: {other}"
                )));
            }
        };
        Ok(t)
    }

    /// Raw `ggml_type` `u32` discriminant.
    #[inline]
    #[must_use]
    pub const fn to_u32(self) -> u32 {
        self as u32
    }

    /// Return `(block_elems, block_shift, block_bytes)` for this tensor type.
    #[must_use]
    pub const fn block_traits(self) -> (usize, u32, usize) {
        match self {
            Self::F32 | Self::I32 => (1, 0, 4),
            Self::F16 | Self::BF16 | Self::I16 => (1, 0, 2),
            Self::I8 => (1, 0, 1),
            Self::F64 | Self::I64 => (1, 0, 8),
            Self::Q4_0 | Self::Iq4Nl => (32, 5, 18),
            Self::Q4_1 => (32, 5, 20),
            Self::Q5_0 => (32, 5, 22),
            Self::Q5_1 => (32, 5, 24),
            Self::Q8_0 => (32, 5, 34),
            Self::Q8_1 => (32, 5, 36),
            Self::Q2K => (256, 8, 84),
            Self::Q3K | Self::Iq3S => (256, 8, 110),
            Self::Q4K => (256, 8, 144),
            Self::Q5K => (256, 8, 176),
            Self::Q6K => (256, 8, 210),
            Self::Q8K => (256, 8, 292),
            Self::Iq2Xxs | Self::Tq2_0 => (256, 8, 66),
            Self::Iq2Xs => (256, 8, 74),
            Self::Iq2S => (256, 8, 82),
            Self::Iq3Xxs => (256, 8, 98),
            Self::Iq1S => (256, 8, 50),
            Self::Iq1M => (256, 8, 56),
            Self::Iq4Xs => (256, 8, 136),
            Self::Tq1_0 => (256, 8, 54),
            Self::Mxfp4 => (MXFP4_BLOCK_ELEMS, MXFP4_BLOCK_SHIFT, MXFP4_BLOCK_BYTES),
            Self::Nvfp4 => (NVFP4_BLOCK_ELEMS, NVFP4_BLOCK_SHIFT, NVFP4_BLOCK_BYTES),
            Self::Q1_0 => (Q1_0_BLOCK_ELEMS, Q1_0_BLOCK_SHIFT, Q1_0_BLOCK_BYTES),
            Self::Q2_0 => (Q2_0_BLOCK_ELEMS, Q2_0_BLOCK_SHIFT, Q2_0_BLOCK_BYTES),
            Self::Pq2_0 => (PQ2_0_BLOCK_ELEMS, PQ2_0_BLOCK_SHIFT, PQ2_0_BLOCK_BYTES),
            Self::Ptq1_0 => (PTQ1_0_BLOCK_ELEMS, PTQ1_0_BLOCK_SHIFT, PTQ1_0_BLOCK_BYTES),
        }
    }

    /// Exact byte size for `numel` elements encoded in this [`GgufTensorType`].
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if `numel` is not divisible by the block size.
    pub fn byte_len_for_numel(self, numel: usize) -> Result<usize> {
        let (block_elems, block_shift, block_bytes) = self.block_traits();
        if !numel.is_multiple_of(block_elems) {
            return Err(Error::Tensor(format!(
                "GGUF tensor numel {numel} is not divisible by block size {block_elems} for {self:?}"
            )));
        }
        Ok((numel >> block_shift) * block_bytes)
    }
}

/// Fixed 24-byte GGUF v3 binary file wire header (`0..24`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GgufWireHeader {
    /// 4-byte file magic (`*b"GGUF"`).
    pub magic: [u8; 4],
    /// Little-endian GGUF specification version (`3`).
    pub version_le: u32,
    /// Little-endian number of tensor descriptors.
    pub tensor_count_le: u64,
    /// Little-endian number of metadata key-value pairs.
    pub metadata_kv_count_le: u64,
}

/// GGUF metadata value type discriminant (`gguf_metadata_value_type`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufMetadataValueType {
    /// 8-bit unsigned integer (`0`).
    Uint8 = 0,
    /// 8-bit signed integer (`1`).
    Int8 = 1,
    /// 16-bit unsigned integer (`2`).
    Uint16 = 2,
    /// 16-bit signed integer (`3`).
    Int16 = 3,
    /// 32-bit unsigned integer (`4`).
    Uint32 = 4,
    /// 32-bit signed integer (`5`).
    Int32 = 5,
    /// 32-bit IEEE-754 float (`6`).
    Float32 = 6,
    /// 1-byte boolean (`7`).
    Bool = 7,
    /// Length-prefixed UTF-8 string (`8`).
    String = 8,
    /// Homogeneous typed array (`9`).
    Array = 9,
    /// 64-bit unsigned integer (`10`).
    Uint64 = 10,
    /// 64-bit signed integer (`11`).
    Int64 = 11,
    /// 64-bit IEEE-754 float (`12`).
    Float64 = 12,
}

const MIN_GGUF_KV_ENTRY_BYTES: usize = 13;
const MIN_GGUF_TENSOR_ENTRY_BYTES: usize = 24;
const GGUF_DIM_ENTRY_BYTES: usize = size_of::<u64>();
pub(super) const MAX_GGUF_ARRAY_NESTING_DEPTH: usize = 4;

impl GgufMetadataValueType {
    /// Raw `u32` discriminant for GGUF binary encoding.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Minimum serialized byte width of a single element of this type on the wire.
    #[must_use]
    pub const fn min_wire_bytes(self) -> usize {
        match self {
            Self::Uint8 | Self::Int8 | Self::Bool => 1,
            Self::Uint16 | Self::Int16 => 2,
            Self::Uint32 | Self::Int32 | Self::Float32 => 4,
            Self::Uint64 | Self::Int64 | Self::Float64 | Self::String => 8,
            Self::Array => 12,
        }
    }
}

impl TryFrom<u32> for GgufMetadataValueType {
    type Error = Error;

    fn try_from(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::Uint8),
            1 => Ok(Self::Int8),
            2 => Ok(Self::Uint16),
            3 => Ok(Self::Int16),
            4 => Ok(Self::Uint32),
            5 => Ok(Self::Int32),
            6 => Ok(Self::Float32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::Uint64),
            11 => Ok(Self::Int64),
            12 => Ok(Self::Float64),
            other => Err(Error::Tensor(format!(
                "unsupported GGUF metadata value type: {other}"
            ))),
        }
    }
}

/// Typed GGUF metadata value covering all 13 GGUF v3 scalar and array types (`L174.A.2`).
#[derive(Debug, Clone, PartialEq)]
pub enum GgufMetadataValue {
    /// Unsigned 8-bit integer (`0`).
    U8(u8),
    /// Signed 8-bit integer (`1`).
    I8(i8),
    /// Unsigned 16-bit integer (`2`).
    U16(u16),
    /// Signed 16-bit integer (`3`).
    I16(i16),
    /// Unsigned 32-bit integer (`4`).
    U32(u32),
    /// Signed 32-bit integer (`5`).
    I32(i32),
    /// 32-bit float (`6`).
    F32(f32),
    /// Boolean (`7`).
    Bool(bool),
    /// UTF-8 string (`8`).
    String(String),
    /// Nested homogeneous array (`9` with element type `9`).
    Array(Vec<Self>),
    /// Array of unsigned 8-bit integers (`9` with element type `0`).
    U8Array(Vec<u8>),
    /// Array of signed 8-bit integers (`9` with element type `1`).
    I8Array(Vec<i8>),
    /// Array of unsigned 16-bit integers (`9` with element type `2`).
    U16Array(Vec<u16>),
    /// Array of signed 16-bit integers (`9` with element type `3`).
    I16Array(Vec<i16>),
    /// Array of unsigned 32-bit integers (`9` with element type `4`).
    U32Array(Vec<u32>),
    /// Array of signed 32-bit integers (`9` with element type `5`, e.g. `tokenizer.ggml.token_type`).
    I32Array(Vec<i32>),
    /// Array of 32-bit floats (`9` with element type `6`, e.g. `tokenizer.ggml.scores`).
    F32Array(Vec<f32>),
    /// Array of booleans (`9` with element type `7`).
    BoolArray(Vec<bool>),
    /// Array of UTF-8 strings (`9` with element type `8`).
    StringArray(Vec<String>),
    /// Array of unsigned 64-bit integers (`9` with element type `10`).
    U64Array(Vec<u64>),
    /// Array of signed 64-bit integers (`9` with element type `11`).
    I64Array(Vec<i64>),
    /// Array of 64-bit floats (`9` with element type `12`).
    F64Array(Vec<f64>),
    /// Unsigned 64-bit integer (`10`).
    U64(u64),
    /// Signed 64-bit integer (`11`).
    I64(i64),
    /// 64-bit float (`12`).
    F64(f64),
}

impl GgufMetadataValue {
    /// Return the wire [`GgufMetadataValueType`] discriminant for this value.
    #[must_use]
    pub const fn value_type(&self) -> GgufMetadataValueType {
        match self {
            Self::U8(_) => GgufMetadataValueType::Uint8,
            Self::I8(_) => GgufMetadataValueType::Int8,
            Self::U16(_) => GgufMetadataValueType::Uint16,
            Self::I16(_) => GgufMetadataValueType::Int16,
            Self::U32(_) => GgufMetadataValueType::Uint32,
            Self::I32(_) => GgufMetadataValueType::Int32,
            Self::F32(_) => GgufMetadataValueType::Float32,
            Self::Bool(_) => GgufMetadataValueType::Bool,
            Self::String(_) => GgufMetadataValueType::String,
            Self::Array(_)
            | Self::U8Array(_)
            | Self::I8Array(_)
            | Self::U16Array(_)
            | Self::I16Array(_)
            | Self::U32Array(_)
            | Self::I32Array(_)
            | Self::F32Array(_)
            | Self::BoolArray(_)
            | Self::StringArray(_)
            | Self::U64Array(_)
            | Self::I64Array(_)
            | Self::F64Array(_) => GgufMetadataValueType::Array,
            Self::U64(_) => GgufMetadataValueType::Uint64,
            Self::I64(_) => GgufMetadataValueType::Int64,
            Self::F64(_) => GgufMetadataValueType::Float64,
        }
    }

    pub(super) fn as_non_negative_usize(&self, field: &str) -> Result<Option<usize>> {
        match self {
            Self::U8(v) => Ok(Some(usize::from(*v))),
            Self::U16(v) => Ok(Some(usize::from(*v))),
            Self::U32(v) => usize::try_from(*v)
                .map(Some)
                .map_err(|e| Error::Tensor(format!("{field} overflow: {e}"))),
            Self::U64(v) => usize::try_from(*v)
                .map(Some)
                .map_err(|e| Error::Tensor(format!("{field} overflow: {e}"))),
            Self::I8(v) if *v >= 0 => usize::try_from(*v)
                .map(Some)
                .map_err(|e| Error::Tensor(format!("{field} overflow: {e}"))),
            Self::I16(v) if *v >= 0 => usize::try_from(*v)
                .map(Some)
                .map_err(|e| Error::Tensor(format!("{field} overflow: {e}"))),
            Self::I32(v) if *v >= 0 => usize::try_from(*v)
                .map(Some)
                .map_err(|e| Error::Tensor(format!("{field} overflow: {e}"))),
            Self::I64(v) if *v >= 0 => usize::try_from(*v)
                .map(Some)
                .map_err(|e| Error::Tensor(format!("{field} overflow: {e}"))),
            _ => Ok(None),
        }
    }
}

/// Descriptor for one tensor inside a [`GgufMappedStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorDesc {
    /// Tensor name (e.g. `blk.0.attn_q.weight`).
    pub name: String,
    /// Dimensions in GGUF order, normalized by dropping trailing unit dimensions.
    pub dimensions: Vec<u64>,
    /// Storage block format.
    pub ggml_type: GgufTensorType,
    /// Relative byte offset from the start of the aligned data section.
    pub rel_offset: u64,
    /// Absolute byte offset within the underlying [`ByteSource`].
    pub abs_offset: usize,
    /// Byte length of the tensor payload.
    pub byte_len: usize,
    /// Zero-based index into [`GgufMappedStore`] shard sources (`0` for single-file GGUF).
    pub shard_idx: usize,
}

/// Zero-copy GGUF v3 checkpoint store backed by one or more [`ByteSource`] / [`MmapSource`] shards (`L115.C.2`, `L137.B.2`).
#[derive(Debug)]
pub struct GgufMappedStore {
    shards: Vec<Arc<dyn ByteSource>>,
    version: u32,
    alignment: usize,
    data_section_offset: usize,
    metadata: BTreeMap<String, GgufMetadataValue>,
    tensors: BTreeMap<String, GgufTensorDesc>,
}

/// Drops trailing unit dimensions, keeping at least one, exactly like upstream `ggml_n_dims`.
///
/// Some converters write every tensor with all four `ggml` dimensions (`[2048, 6144, 1, 1]`), others
/// write only the significant ones (`[2048, 6144]`). Both describe the same tensor, so the parser
/// normalizes them here and no consumer has to match on two spellings of one shape.
fn trim_trailing_unit_dims(dimensions: &mut Vec<u64>) {
    while dimensions.len() > 1 && dimensions.last() == Some(&UNIT_DIM) {
        dimensions.truncate(dimensions.len() - 1);
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

fn ensure_entry_budget(
    count: usize,
    remaining_bytes: usize,
    min_entry_bytes: usize,
    label: &str,
) -> Result<()> {
    let max_entries = remaining_bytes.div_euclid(min_entry_bytes.max(1));
    if count > max_entries {
        return Err(Error::Tensor(format!(
            "GGUF {label} count {count} exceeds remaining header capacity ({remaining_bytes} bytes, min {min_entry_bytes} bytes/entry)"
        )));
    }
    Ok(())
}

impl<'a> Cursor<'a> {
    const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| Error::Tensor("GGUF cursor overflow".to_owned()))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| Error::Tensor("unexpected EOF in GGUF header".to_owned()))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_arr<const N: usize>(&mut self) -> Result<[u8; N]> {
        let b = self.read_exact(N)?;
        let mut arr = [0u8; N];
        arr.copy_from_slice(b);
        Ok(arr)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(u8::from_le_bytes(self.read_arr()?))
    }
    fn read_i8(&mut self) -> Result<i8> {
        Ok(i8::from_le_bytes(self.read_arr()?))
    }
    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_arr()?))
    }
    fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.read_arr()?))
    }
    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_arr()?))
    }
    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_arr()?))
    }
    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_arr()?))
    }
    fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_arr()?))
    }
    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_arr()?))
    }
    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_arr()?))
    }
    fn read_bool(&mut self) -> Result<bool> {
        Ok(self.read_u8()? != 0)
    }

    fn read_string(&mut self) -> Result<String> {
        let len_u64 = self.read_u64()?;
        let len = usize::try_from(len_u64)
            .map_err(|e| Error::Tensor(format!("GGUF string length overflow: {e}")))?;
        let bytes = self.read_exact(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|e| Error::Tensor(format!("invalid UTF-8 in GGUF string: {e}")))
    }

    fn read_vec<T>(
        &mut self,
        count: usize,
        mut read_one: impl FnMut(&mut Self) -> Result<T>,
    ) -> Result<Vec<T>> {
        let mut items = Vec::with_capacity(count);
        for _ in 0..count {
            items.push(read_one(self)?);
        }
        Ok(items)
    }

    fn read_metadata_value(&mut self) -> Result<GgufMetadataValue> {
        self.read_metadata_value_depth(0)
    }

    fn read_metadata_value_depth(&mut self, depth: usize) -> Result<GgufMetadataValue> {
        let vtype = GgufMetadataValueType::try_from(self.read_u32()?)?;
        self.read_typed_value(vtype, depth)
    }

    fn read_typed_value(
        &mut self,
        vtype: GgufMetadataValueType,
        depth: usize,
    ) -> Result<GgufMetadataValue> {
        match vtype {
            GgufMetadataValueType::Uint8 => Ok(GgufMetadataValue::U8(self.read_u8()?)),
            GgufMetadataValueType::Int8 => Ok(GgufMetadataValue::I8(self.read_i8()?)),
            GgufMetadataValueType::Uint16 => Ok(GgufMetadataValue::U16(self.read_u16()?)),
            GgufMetadataValueType::Int16 => Ok(GgufMetadataValue::I16(self.read_i16()?)),
            GgufMetadataValueType::Uint32 => Ok(GgufMetadataValue::U32(self.read_u32()?)),
            GgufMetadataValueType::Int32 => Ok(GgufMetadataValue::I32(self.read_i32()?)),
            GgufMetadataValueType::Float32 => Ok(GgufMetadataValue::F32(self.read_f32()?)),
            GgufMetadataValueType::Bool => Ok(GgufMetadataValue::Bool(self.read_bool()?)),
            GgufMetadataValueType::String => Ok(GgufMetadataValue::String(self.read_string()?)),
            GgufMetadataValueType::Array => self.read_metadata_array(depth),
            GgufMetadataValueType::Uint64 => Ok(GgufMetadataValue::U64(self.read_u64()?)),
            GgufMetadataValueType::Int64 => Ok(GgufMetadataValue::I64(self.read_i64()?)),
            GgufMetadataValueType::Float64 => Ok(GgufMetadataValue::F64(self.read_f64()?)),
        }
    }

    fn read_metadata_array(&mut self, depth: usize) -> Result<GgufMetadataValue> {
        if depth >= MAX_GGUF_ARRAY_NESTING_DEPTH {
            return Err(Error::Tensor(format!(
                "GGUF nested array depth exceeds maximum {MAX_GGUF_ARRAY_NESTING_DEPTH}"
            )));
        }
        let elem_type = GgufMetadataValueType::try_from(self.read_u32()?)?;
        let count = usize::try_from(self.read_u64()?)
            .map_err(|e| Error::Tensor(format!("GGUF array count overflow: {e}")))?;
        ensure_entry_budget(count, self.remaining(), elem_type.min_wire_bytes(), "array")?;
        match elem_type {
            GgufMetadataValueType::Uint8 => self
                .read_vec(count, Self::read_u8)
                .map(GgufMetadataValue::U8Array),
            GgufMetadataValueType::Int8 => self
                .read_vec(count, Self::read_i8)
                .map(GgufMetadataValue::I8Array),
            GgufMetadataValueType::Uint16 => self
                .read_vec(count, Self::read_u16)
                .map(GgufMetadataValue::U16Array),
            GgufMetadataValueType::Int16 => self
                .read_vec(count, Self::read_i16)
                .map(GgufMetadataValue::I16Array),
            GgufMetadataValueType::Uint32 => self
                .read_vec(count, Self::read_u32)
                .map(GgufMetadataValue::U32Array),
            GgufMetadataValueType::Int32 => self
                .read_vec(count, Self::read_i32)
                .map(GgufMetadataValue::I32Array),
            GgufMetadataValueType::Float32 => self
                .read_vec(count, Self::read_f32)
                .map(GgufMetadataValue::F32Array),
            GgufMetadataValueType::Bool => self
                .read_vec(count, Self::read_bool)
                .map(GgufMetadataValue::BoolArray),
            GgufMetadataValueType::String => self
                .read_vec(count, Self::read_string)
                .map(GgufMetadataValue::StringArray),
            GgufMetadataValueType::Array => self
                .read_vec(count, |cur| cur.read_metadata_array(depth + 1))
                .map(GgufMetadataValue::Array),
            GgufMetadataValueType::Uint64 => self
                .read_vec(count, Self::read_u64)
                .map(GgufMetadataValue::U64Array),
            GgufMetadataValueType::Int64 => self
                .read_vec(count, Self::read_i64)
                .map(GgufMetadataValue::I64Array),
            GgufMetadataValueType::Float64 => self
                .read_vec(count, Self::read_f64)
                .map(GgufMetadataValue::F64Array),
        }
    }

    fn read_raw_tensor_entry(&mut self) -> Result<(String, Vec<u64>, GgufTensorType, u64, usize)> {
        let name = self.read_string()?;
        let n_dims = usize::try_from(self.read_u32()?)
            .map_err(|e| Error::Tensor(format!("n_dims overflow: {e}")))?;
        ensure_entry_budget(n_dims, self.remaining(), GGUF_DIM_ENTRY_BYTES, "n_dims")?;
        let mut dimensions = Vec::with_capacity(n_dims);
        let mut numel = 1usize;
        for _ in 0..n_dims {
            let d = self.read_u64()?;
            let d_usize = usize::try_from(d)
                .map_err(|e| Error::Tensor(format!("dimension overflow: {e}")))?;
            numel = numel
                .checked_mul(d_usize)
                .ok_or_else(|| Error::Tensor("tensor numel overflow".to_owned()))?;
            dimensions.push(d);
        }
        trim_trailing_unit_dims(&mut dimensions);
        let ggml_type = GgufTensorType::from_u32(self.read_u32()?)?;
        let rel_offset = self.read_u64()?;
        let byte_len = ggml_type.byte_len_for_numel(numel)?;
        Ok((name, dimensions, ggml_type, rel_offset, byte_len))
    }
}

/// Discover all sibling shards for a `<prefix>-<DDDDD>-of-<DDDDD>.gguf` split GGUF path (`L137.B.2`).
///
/// For non-split `.gguf` filenames, returns a single-element vector containing `path`.
///
/// # Errors
/// Returns [`Error::Tensor`] if `path` matches the split-GGUF naming pattern and any sibling shard
/// `00001..=N` is missing on disk.
#[cfg(not(target_arch = "wasm32"))]
pub fn discover_split_gguf_shards(path: &Path) -> Result<Vec<PathBuf>> {
    let ext_is_gguf = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    let stem = path.file_stem().and_then(|s| s.to_str());
    if let (true, Some(stem_str)) = (ext_is_gguf, stem)
        && let Some((prefix, _idx, count)) = split_filtered::parse_split_gguf_stem(stem_str)
    {
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let mut shards = Vec::with_capacity(count);
        for shard_one_based in 1..=count {
            let file_name = format!("{prefix}-{shard_one_based:05}-of-{count:05}.gguf");
            let shard_path = parent.join(&file_name);
            if !shard_path.exists() {
                return Err(Error::Tensor(format!(
                    "missing split GGUF shard {shard_one_based} of {count}: '{}'",
                    shard_path.display()
                )));
            }
            shards.push(shard_path);
        }
        return Ok(shards);
    }
    Ok(vec![path.to_path_buf()])
}

pub(super) struct ParsedSingleShard {
    version: u32,
    alignment: usize,
    data_section_offset: usize,
    metadata: BTreeMap<String, GgufMetadataValue>,
    tensors: BTreeMap<String, GgufTensorDesc>,
}

impl GgufMappedStore {
    /// Open a `.gguf` file or split-GGUF shard family via OS page-table `mmap` (`MmapSource`) with `0 B` tensor copy (`L115.C.2`, `L137.B.2`).
    ///
    /// # Errors
    /// Returns [`Error`] if any shard cannot be mapped or fails GGUF v3 validation.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open_mmap<P: AsRef<Path>>(path: P) -> Result<Self> {
        let shard_paths = discover_split_gguf_shards(path.as_ref())?;
        let mut sources: Vec<Arc<dyn ByteSource>> = Vec::with_capacity(shard_paths.len());
        for shard_path in shard_paths {
            let mmap = MmapSource::open(shard_path)?;
            sources.push(Arc::new(mmap));
        }
        Self::from_shard_sources(sources)
    }

    /// Open a `.gguf` checkpoint or split-GGUF shard family from disk (`L137.B.2`).
    ///
    /// # Errors
    /// Returns [`Error`] if any shard cannot be mapped or fails GGUF v3 validation.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::open_mmap(path)
    }

    /// Filesystem `mmap` opening is unsupported on `wasm32-unknown-unknown`; use [`Self::from_source`].
    ///
    /// # Errors
    /// Always returns `Error::Header` on `wasm32`.
    #[cfg(target_arch = "wasm32")]
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        Err(Error::Header(format!(
            "GgufMappedStore::open('{}') is unsupported on wasm32; use GgufMappedStore::from_source",
            path.as_ref().display()
        )))
    }

    /// Open a `.gguf` store from an owned byte vector via [`SliceSource`], adopting standard
    /// `8`-byte aligned `Vec<u8>` buffers with zero host payload copy (`L180.B`).
    ///
    /// # Errors
    /// Returns [`Error`] if the buffer fails GGUF v3 validation.
    pub fn from_vec(bytes: Vec<u8>) -> Result<Self> {
        Self::from_source(Arc::new(SliceSource::new(bytes)))
    }

    /// Parse a single GGUF v3 checkpoint over an arbitrary [`ByteSource`].
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if header magic, version, metadata, or tensor bounds are invalid.
    pub fn from_source(source: Arc<dyn ByteSource>) -> Result<Self> {
        Self::from_shard_sources(vec![source])
    }

    /// Parse and merge one or more split-GGUF v3 shards into a single logical [`Self`] (`L137.B.2`).
    ///
    /// Validates `split.no` (`0..N`) and `split.count == N` across shard headers when present,
    /// and merges tensor descriptors into a unified map routing [`Self::tensor_bytes`] to the owning shard.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if `shards` is empty, any shard header is malformed, split metadata is
    /// inconsistent, or duplicate tensor names appear across shards.
    pub fn from_shard_sources(shards: Vec<Arc<dyn ByteSource>>) -> Result<Self> {
        if shards.is_empty() {
            return Err(Error::Tensor(
                "GgufMappedStore requires at least one shard source".to_owned(),
            ));
        }
        let shard_count = shards.len();
        let mut merged_metadata = BTreeMap::new();
        let mut merged_tensors = BTreeMap::new();
        let mut primary_version = GGUF_VERSION_V3;
        let mut primary_alignment = GGUF_DEFAULT_ALIGNMENT;
        let mut primary_data_offset = 0usize;

        for (shard_idx, source) in shards.iter().enumerate() {
            let parsed = Self::parse_single_shard(source.as_ref(), shard_idx)?;

            let meta_split_count = match parsed.metadata.get("split.count") {
                Some(val) => val.as_non_negative_usize("split.count")?,
                None => None,
            };
            if let Some(expected_count) = meta_split_count
                && expected_count != shard_count
            {
                return Err(Error::Tensor(format!(
                    "GGUF shard {shard_idx} declares split.count={expected_count}, but {shard_count} shard(s) were provided"
                )));
            }

            let meta_split_no = match parsed.metadata.get("split.no") {
                Some(val) => val.as_non_negative_usize("split.no")?,
                None => None,
            };
            if let Some(split_no) = meta_split_no
                && split_no != shard_idx
            {
                return Err(Error::Tensor(format!(
                    "GGUF shard {shard_idx} declares split.no={split_no}, expected contiguous index {shard_idx}"
                )));
            }
            if shard_count > 1 && meta_split_no.is_none() && meta_split_count.is_none() {
                return Err(Error::Tensor(format!(
                    "multi-shard GGUF shard {shard_idx} is missing split.no / split.count header metadata"
                )));
            }

            if shard_idx == 0 {
                primary_version = parsed.version;
                primary_alignment = parsed.alignment;
                primary_data_offset = parsed.data_section_offset;
                merged_metadata = parsed.metadata;
            } else {
                for (k, v) in parsed.metadata {
                    merged_metadata.entry(k).or_insert(v);
                }
            }

            for (name, desc) in parsed.tensors {
                if merged_tensors.insert(name.clone(), desc).is_some() {
                    return Err(Error::Tensor(format!(
                        "duplicate tensor '{name}' across split GGUF shards"
                    )));
                }
            }
        }

        Ok(Self {
            shards,
            version: primary_version,
            alignment: primary_alignment,
            data_section_offset: primary_data_offset,
            metadata: merged_metadata,
            tensors: merged_tensors,
        })
    }

    pub(super) fn parse_single_shard(
        source: &dyn ByteSource,
        shard_idx: usize,
    ) -> Result<ParsedSingleShard> {
        let total_len = source.len_u64();
        let all_bytes = source.slice_u64(0..total_len)?;
        let mut cur = Cursor {
            bytes: all_bytes,
            pos: 0,
        };
        let hdr_slice = cur.read_exact(size_of::<GgufWireHeader>())?;
        let wire_header = bytemuck::try_from_bytes::<GgufWireHeader>(hdr_slice)
            .copied()
            .unwrap_or_else(|_unaligned| bytemuck::pod_read_unaligned::<GgufWireHeader>(hdr_slice));
        if &wire_header.magic != GGUF_MAGIC {
            return Err(Error::Tensor(format!(
                "invalid GGUF magic: {:?}",
                wire_header.magic
            )));
        }
        let version = u32::from_le(wire_header.version_le);
        if version != GGUF_VERSION_V3 {
            return Err(Error::Tensor(format!(
                "unsupported GGUF version {version} (expected {GGUF_VERSION_V3})"
            )));
        }
        let tensor_count = usize::try_from(u64::from_le(wire_header.tensor_count_le))
            .map_err(|e| Error::Tensor(format!("tensor_count overflow: {e}")))?;
        let kv_count = usize::try_from(u64::from_le(wire_header.metadata_kv_count_le))
            .map_err(|e| Error::Tensor(format!("kv_count overflow: {e}")))?;
        ensure_entry_budget(kv_count, cur.remaining(), MIN_GGUF_KV_ENTRY_BYTES, "kv")?;

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = cur.read_string()?;
            let val = cur.read_metadata_value()?;
            metadata.insert(key, val);
        }

        let alignment = match metadata.get("general.alignment") {
            Some(val) => match val.as_non_negative_usize("alignment")? {
                Some(a) if a > 0 => a,
                _ => GGUF_DEFAULT_ALIGNMENT,
            },
            None => GGUF_DEFAULT_ALIGNMENT,
        };

        ensure_entry_budget(
            tensor_count,
            cur.remaining(),
            MIN_GGUF_TENSOR_ENTRY_BYTES,
            "tensor",
        )?;
        let mut raw_tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            raw_tensors.push(cur.read_raw_tensor_entry()?);
        }

        let data_section_offset = cur.pos.next_multiple_of(alignment);
        let mut tensors = BTreeMap::new();
        let mut spans: Vec<(usize, usize, String, GgufTensorType)> =
            Vec::with_capacity(raw_tensors.len());
        for (name, dimensions, ggml_type, rel_offset, byte_len) in raw_tensors {
            let rel_usize = usize::try_from(rel_offset)
                .map_err(|e| Error::Tensor(format!("rel_offset overflow: {e}")))?;
            let abs_offset = data_section_offset
                .checked_add(rel_usize)
                .ok_or_else(|| Error::Tensor("abs_offset overflow".to_owned()))?;
            let end = abs_offset
                .checked_add(byte_len)
                .ok_or_else(|| Error::Tensor("tensor end overflow".to_owned()))?;
            let end_u64 = u64::try_from(end)
                .map_err(|e| Error::Tensor(format!("tensor end u64 overflow: {e}")))?;
            if end_u64 > total_len {
                let extra = if ggml_type == GgufTensorType::Q2_0 {
                    " (possible deprecated legacy group-128 type-42 payload; expected mainline group-64 Q2_0)"
                } else {
                    ""
                };
                return Err(Error::Tensor(format!(
                    "GGUF tensor '{name}' range {abs_offset}..{end} exceeds file length {total_len}{extra}"
                )));
            }
            spans.push((abs_offset, end, name.clone(), ggml_type));
            tensors.insert(
                name.clone(),
                GgufTensorDesc {
                    name,
                    dimensions,
                    ggml_type,
                    rel_offset,
                    abs_offset,
                    byte_len,
                    shard_idx,
                },
            );
        }
        spans.sort_unstable_by_key(|(start, end, _, _)| (*start, *end));
        for pair in spans.windows(2) {
            if let [prev, next] = pair
                && prev.1 > next.0
            {
                let extra = if prev.3 == GgufTensorType::Q2_0 {
                    " (deprecated legacy group-128 type-42 layout conflicts with mainline group-64 Q2_0)"
                } else {
                    ""
                };
                return Err(Error::Tensor(format!(
                    "GGUF tensor '{}' range {}..{} overlaps '{}' starting at {}{extra}",
                    prev.2, prev.0, prev.1, next.2, next.0
                )));
            }
        }

        Ok(ParsedSingleShard {
            version,
            alignment,
            data_section_offset,
            metadata,
            tensors,
        })
    }

    /// Number of underlying `.gguf` shards backing this store (`1` for unsplit files).
    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// GGUF version (`3`).
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Data section byte alignment (`32` or `256`).
    #[must_use]
    pub const fn alignment(&self) -> usize {
        self.alignment
    }

    /// Byte offset where the aligned tensor data section starts in shard `0`.
    #[must_use]
    pub const fn data_section_offset(&self) -> usize {
        self.data_section_offset
    }

    /// Metadata key-value map.
    #[must_use]
    pub const fn metadata(&self) -> &BTreeMap<String, GgufMetadataValue> {
        &self.metadata
    }

    /// Architecture identifier (`general.architecture`).
    #[must_use]
    pub fn architecture(&self) -> Option<&str> {
        match self.metadata.get("general.architecture") {
            Some(GgufMetadataValue::String(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Embedded vocabulary tokens (`tokenizer.ggml.tokens`).
    #[must_use]
    pub fn vocabulary_tokens(&self) -> Option<&[String]> {
        match self.metadata.get("tokenizer.ggml.tokens") {
            Some(GgufMetadataValue::StringArray(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Tensor descriptors keyed by name.
    #[must_use]
    pub const fn tensors(&self) -> &BTreeMap<String, GgufTensorDesc> {
        &self.tensors
    }

    /// Borrow the raw zero-copy byte slice of `name` directly from its owning shard [`ByteSource`] (`0 B` copy).
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if `name` is absent or reading fails.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let desc = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Tensor(format!("tensor not found: {name}")))?;
        let shard = self.shards.get(desc.shard_idx).ok_or_else(|| {
            Error::Tensor(format!(
                "GGUF shard index {} out of bounds for '{name}'",
                desc.shard_idx
            ))
        })?;
        let start = u64::try_from(desc.abs_offset)
            .map_err(|e| Error::Tensor(format!("abs_offset u64 overflow: {e}")))?;
        let len = u64::try_from(desc.byte_len)
            .map_err(|e| Error::Tensor(format!("byte_len u64 overflow: {e}")))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| Error::Tensor("GGUF tensor slice range overflow".to_owned()))?;
        shard.slice_u64(start..end)
    }

    /// Issue [`crate::advise::Advice::DontNeed`] on `name`'s mapped byte range to reclaim `RssFile`.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] or [`Error::Io`] if `name` is absent, overflows `usize`, or advice fails.
    pub fn advise_tensor_dontneed(&self, name: &str) -> Result<()> {
        let desc = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Tensor(format!("tensor not found: {name}")))?;
        let shard = self.shards.get(desc.shard_idx).ok_or_else(|| {
            Error::Tensor(format!(
                "GGUF shard index {} out of bounds for '{name}'",
                desc.shard_idx
            ))
        })?;
        let end = desc
            .abs_offset
            .checked_add(desc.byte_len)
            .ok_or_else(|| Error::Tensor("GGUF tensor advise range overflow".to_owned()))?;
        shard.advise(desc.abs_offset..end, crate::advise::Advice::DontNeed)
    }
}

pub use crate::imatrix::{ImportanceMatrix, ImportanceRow};

mod builder;
mod modelfile;
pub mod split_filtered;
pub use builder::{build_gguf_v3_bytes, validate_q2_0_tensor_byte_len};
pub use modelfile::ModelfileSpec;
pub use split_filtered::{parse_gguf_tensor_names_from_prefix, parse_split_gguf_filename};

#[cfg(test)]
mod tests;
