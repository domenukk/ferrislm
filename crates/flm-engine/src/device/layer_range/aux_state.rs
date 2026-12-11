//! Cross-shard Gemma-4 auxiliary state (`kv_shared_from` donor KV cache deltas and precomputed
//! `PLE` slices) plus compact little-endian binary wire encoding shared across HTTP and `FLMR`
//! WebSocket layer-range hops (`L203.F(2)`).

use flm_common::{Error, Result};
use flm_model::model::Gemma4ModelExt;

use super::wire::ActivationDType;

/// 4-byte binary magic prefix identifying a [`LayerRangeAuxiliaryState`] wire envelope.
pub const AUX_STATE_WIRE_MAGIC: [u8; 4] = *b"FLMA";
/// Wire format version for [`LayerRangeAuxiliaryState`].
pub const AUX_STATE_WIRE_VERSION: u8 = 1;
/// HTTP header carrying the byte length of the appended `FLMA` auxiliary state trailer.
///
/// Omitted completely (zero wire overhead) when auxiliary state is empty.
pub const HEADER_FLM_AUX_BYTES: &str = "x-flm-aux-bytes";
/// Maximum donor KV cache delta slices carried in a single auxiliary wire envelope.
pub const MAX_AUX_DONOR_KV_SLICES: usize = 64;
/// Maximum byte length of an encoded auxiliary state envelope (`64 MiB`).
pub const MAX_AUX_WIRE_BYTES: usize = 64 * 1024 * 1024;

const AUX_FLAG_DONOR_KV: u8 = 0x01;
const AUX_FLAG_PLE: u8 = 0x02;
const AUX_FLAG_KNOWN_MASK: u8 = AUX_FLAG_DONOR_KV | AUX_FLAG_PLE;

const AUX_ENVELOPE_HEADER_BYTES: usize = 7; // 4-byte magic + version + flags + dtype tag
const AUX_DONOR_COUNT_BYTES: usize = 2; // u16 slice count
const AUX_DONOR_SLICE_HEADER_BYTES: usize = 5 * 4; // 5 x u32 metadata fields
const AUX_PLE_SLICE_HEADER_BYTES: usize = 4 * 4; // 4 x u32 metadata fields
const AUX_ENCODED_ARRAY_LEN_BYTES: usize = 4; // u32 byte length prefix per encoded float array

/// Computes the worst-case `FLMA` v1 wire trailer size in bytes for `batch_tokens`.
///
/// Accounts for optional precomputed PLE (`ple_layers * ple_dim` scalars/token) and
/// cross-shard shared-KV donor slices (`donor_kv_elems_per_token` listing `kv_heads * head_dim`
/// per unique donor layer). Returns `0` when both PLE and donor KV lists are empty.
#[must_use]
pub fn estimate_gemma4_aux_wire_bytes(
    dtype: ActivationDType,
    batch_tokens: usize,
    ple_layers: usize,
    ple_dim: usize,
    donor_kv_elems_per_token: &[usize],
) -> usize {
    let has_ple = ple_layers > 0 && ple_dim > 0 && batch_tokens > 0;
    let has_donors = !donor_kv_elems_per_token.is_empty() && batch_tokens > 0;
    if !has_ple && !has_donors {
        return 0;
    }
    let wire_dtype = dtype.aux_wire_dtype();
    let mut total = AUX_ENVELOPE_HEADER_BYTES;
    if has_donors {
        total = total.saturating_add(AUX_DONOR_COUNT_BYTES);
        for &kv_elems_per_tok in donor_kv_elems_per_token {
            let single_len =
                wire_dtype.wire_byte_len(batch_tokens.saturating_mul(kv_elems_per_tok));
            total = total
                .saturating_add(AUX_DONOR_SLICE_HEADER_BYTES)
                .saturating_add(AUX_ENCODED_ARRAY_LEN_BYTES.saturating_mul(2))
                .saturating_add(single_len.saturating_mul(2));
        }
    }
    if has_ple {
        let ple_elems = batch_tokens
            .saturating_mul(ple_layers)
            .saturating_mul(ple_dim);
        total = total
            .saturating_add(AUX_PLE_SLICE_HEADER_BYTES)
            .saturating_add(AUX_ENCODED_ARRAY_LEN_BYTES)
            .saturating_add(wire_dtype.wire_byte_len(ple_elems));
    }
    total
}

const AUX_DTYPE_F16: u8 = 1;
const AUX_DTYPE_BF16: u8 = 2;
const AUX_DTYPE_F32: u8 = 3;
const AUX_DTYPE_Q8_0: u8 = 4;

/// Newly appended `(K, V)` cache delta for one upstream Gemma-4 `kv_shared_from` donor layer
/// covering `[seq_pos .. seq_pos + batch_tokens)`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SharedKvDonorSlice {
    /// Global donor layer index (e.g., layer `22` sliding or `23` full in Gemma-4-E4B).
    pub donor_layer_idx: usize,
    /// Number of KV heads in this donor layer.
    pub kv_heads: usize,
    /// Per-head dimension (`256` sliding / `512` full in Gemma-4-E4B).
    pub head_dim: usize,
    /// Starting logical sequence position of this delta (`req.seq_pos`).
    pub seq_pos: usize,
    /// Number of tokens in this delta (`req.batch_tokens`).
    pub batch_tokens: usize,
    /// Flattened key vectors `[batch_tokens * kv_heads * head_dim]` in `f32`.
    pub k_data: Vec<f32>,
    /// Flattened value vectors `[batch_tokens * kv_heads * head_dim]` in `f32`.
    pub v_data: Vec<f32>,
}

impl SharedKvDonorSlice {
    /// Exact scalar element count for either `k_data` or `v_data`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on arithmetic overflow or zero dimension.
    pub fn expected_elements(&self) -> Result<usize> {
        if self.kv_heads == 0 || self.head_dim == 0 || self.batch_tokens == 0 {
            return Err(Error::InvalidShape(format!(
                "donor layer {} slice requires non-zero (kv_heads={}, head_dim={}, batch_tokens={})",
                self.donor_layer_idx, self.kv_heads, self.head_dim, self.batch_tokens
            )));
        }
        self.batch_tokens
            .checked_mul(self.kv_heads)
            .and_then(|v| v.checked_mul(self.head_dim))
            .ok_or_else(|| {
                Error::InvalidShape(format!(
                    "donor layer {} slice element count overflow",
                    self.donor_layer_idx
                ))
            })
    }

    /// Validates slice geometry and exact `k_data`/`v_data` lengths.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on dimension mismatch or overflow.
    pub fn validate(&self) -> Result<()> {
        let expected = self.expected_elements()?;
        if self.k_data.len() != expected || self.v_data.len() != expected {
            return Err(Error::InvalidShape(format!(
                "donor layer {} KV length mismatch: k={}, v={}, expected={expected}",
                self.donor_layer_idx,
                self.k_data.len(),
                self.v_data.len()
            )));
        }
        Ok(())
    }
}

/// Precomputed Gemma-4 per-layer input embedding (`PLE`) slice covering layers `[start_layer..end_layer)`.
///
/// Computed once on the head node (which holds `embed_tokens_per_layer` and `word_embeddings`)
/// and carried downstream so sparse worker shards never need to load the multi-GB PLE tables.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Gemma4PleSlice {
    /// Per-layer embedding width (`ple_dim`, e.g. `256`).
    pub ple_dim: usize,
    /// Number of tokens in this micro-batch (`req.batch_tokens`).
    pub batch_tokens: usize,
    /// Inclusive starting global layer index represented in `data`.
    pub start_layer: usize,
    /// Exclusive ending global layer index represented in `data`.
    pub end_layer: usize,
    /// Row-major `[batch_tokens, (end_layer - start_layer), ple_dim]` PLE values.
    pub data: Vec<f32>,
}

impl Gemma4PleSlice {
    /// Number of decoder layers covered by this slice.
    #[must_use]
    pub const fn num_layers(&self) -> usize {
        self.end_layer.saturating_sub(self.start_layer)
    }

    /// Exact scalar element count `batch_tokens * (end_layer - start_layer) * ple_dim`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on empty range, zero dimension, or overflow.
    pub fn expected_elements(&self) -> Result<usize> {
        if self.ple_dim == 0 || self.batch_tokens == 0 || self.start_layer >= self.end_layer {
            return Err(Error::InvalidShape(format!(
                "invalid Gemma4PleSlice geometry: ple_dim={}, batch_tokens={}, layers={}..{}",
                self.ple_dim, self.batch_tokens, self.start_layer, self.end_layer
            )));
        }
        let layers = self.num_layers();
        self.batch_tokens
            .checked_mul(layers)
            .and_then(|v| v.checked_mul(self.ple_dim))
            .ok_or_else(|| Error::InvalidShape("Gemma4PleSlice element count overflow".to_owned()))
    }

    /// Validates dimensions and exact `data.len()`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] when invalid.
    pub fn validate(&self) -> Result<()> {
        let expected = self.expected_elements()?;
        if self.data.len() != expected {
            return Err(Error::InvalidShape(format!(
                "Gemma4PleSlice data holds {} elements, expected {expected} for [{}, {}..{}, {}]",
                self.data.len(),
                self.batch_tokens,
                self.start_layer,
                self.end_layer,
                self.ple_dim
            )));
        }
        Ok(())
    }

    /// Borrows the `[ple_dim]` PLE row for `(tok_idx, layer_idx)`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `tok_idx` or `layer_idx` is out of bounds.
    pub fn row_for(&self, tok_idx: usize, layer_idx: usize) -> Result<&[f32]> {
        let local_layer = layer_idx.checked_sub(self.start_layer).ok_or_else(|| {
            Error::InvalidShape(format!(
                "PLE lookup layer {layer_idx} < slice start_layer {}",
                self.start_layer
            ))
        })?;
        let layers = self.num_layers();
        if tok_idx >= self.batch_tokens || local_layer >= layers {
            return Err(Error::InvalidShape(format!(
                "PLE lookup (tok={tok_idx}, layer={layer_idx}) out of bounds for batch={}, layers={}..{}",
                self.batch_tokens, self.start_layer, self.end_layer
            )));
        }
        let row_stride = layers.saturating_mul(self.ple_dim);
        let offset = tok_idx
            .saturating_mul(row_stride)
            .saturating_add(local_layer.saturating_mul(self.ple_dim));
        let end = offset.saturating_add(self.ple_dim);
        self.data.get(offset..end).ok_or_else(|| {
            Error::InvalidShape(format!(
                "PLE slice offset {offset}..{end} out of bounds for len {}",
                self.data.len()
            ))
        })
    }

    /// Extracts a narrower sub-slice covering `[sub_start..sub_end)` for downstream shards.
    /// Returns `Ok(None)` when `sub_start >= sub_end`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `[sub_start..sub_end)` lies outside `[self.start_layer..self.end_layer)`.
    pub fn slice_for_range(&self, sub_start: usize, sub_end: usize) -> Result<Option<Self>> {
        if sub_start >= sub_end {
            return Ok(None);
        }
        self.validate()?;
        if sub_start < self.start_layer || sub_end > self.end_layer {
            return Err(Error::InvalidShape(format!(
                "cannot slice PLE range {sub_start}..{sub_end} from {}..{}",
                self.start_layer, self.end_layer
            )));
        }
        if sub_start == self.start_layer && sub_end == self.end_layer {
            return Ok(Some(self.clone()));
        }
        let sub_layers = sub_end.saturating_sub(sub_start);
        let src_layers = self.num_layers();
        let src_tok_stride = src_layers.saturating_mul(self.ple_dim);
        let rel_start = sub_start.saturating_sub(self.start_layer);
        let rel_off = rel_start.saturating_mul(self.ple_dim);
        let copy_elems = sub_layers.saturating_mul(self.ple_dim);
        let mut out = Vec::with_capacity(self.batch_tokens.saturating_mul(copy_elems));
        for tok_idx in 0..self.batch_tokens {
            let base = tok_idx
                .saturating_mul(src_tok_stride)
                .saturating_add(rel_off);
            let slice = self
                .data
                .get(base..base.saturating_add(copy_elems))
                .ok_or_else(|| {
                    Error::InvalidShape(format!(
                        "PLE sub-slice source {base}..{} out of bounds for len {}",
                        base.saturating_add(copy_elems),
                        self.data.len()
                    ))
                })?;
            out.extend_from_slice(slice);
        }
        Ok(Some(Self {
            ple_dim: self.ple_dim,
            batch_tokens: self.batch_tokens,
            start_layer: sub_start,
            end_layer: sub_end,
            data: out,
        }))
    }
}

/// Optional cross-shard auxiliary state carried downstream alongside residual activations.
///
/// Always empty for non-Gemma-4 models (zero wire bytes, 100% backwards-compatible).
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LayerRangeAuxiliaryState {
    /// Donor KV cache deltas produced by earlier shards for downstream `kv_shared_from` layers.
    pub donor_kv: Vec<SharedKvDonorSlice>,
    /// Precomputed Gemma-4 per-layer embedding (`PLE`) inputs for downstream layers.
    pub ple_slice: Option<Gemma4PleSlice>,
}

impl LayerRangeAuxiliaryState {
    /// Returns `true` when neither donor KV deltas nor PLE inputs are present.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.donor_kv.is_empty() && self.ple_slice.is_none()
    }

    /// Inserts or replaces the donor KV slice for `slice.donor_layer_idx`.
    pub fn upsert_donor(&mut self, slice: SharedKvDonorSlice) {
        if let Some(existing) = self
            .donor_kv
            .iter_mut()
            .find(|item| item.donor_layer_idx == slice.donor_layer_idx)
        {
            *existing = slice;
        } else {
            self.donor_kv.push(slice);
        }
    }

    /// Looks up the donor KV delta for `donor_layer_idx`.
    #[must_use]
    pub fn find_donor(&self, donor_layer_idx: usize) -> Option<&SharedKvDonorSlice> {
        self.donor_kv
            .iter()
            .find(|item| item.donor_layer_idx == donor_layer_idx)
    }

    /// Serializes this auxiliary state into a compact little-endian `FLMA` v1 binary envelope.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] when any contained slice fails validation or exceeds wire caps.
    pub fn encode_wire(&self, dtype: ActivationDType) -> Result<Vec<u8>> {
        if self.donor_kv.len() > MAX_AUX_DONOR_KV_SLICES {
            return Err(Error::InvalidShape(format!(
                "donor KV slice count ({}) exceeds maximum ({MAX_AUX_DONOR_KV_SLICES})",
                self.donor_kv.len()
            )));
        }
        let wire_dtype = dtype.aux_wire_dtype();
        let mut flags = 0_u8;
        if !self.donor_kv.is_empty() {
            flags |= AUX_FLAG_DONOR_KV;
        }
        if self.ple_slice.is_some() {
            flags |= AUX_FLAG_PLE;
        }
        let mut out = Vec::with_capacity(64);
        out.extend_from_slice(&AUX_STATE_WIRE_MAGIC);
        out.push(AUX_STATE_WIRE_VERSION);
        out.push(flags);
        out.push(encode_aux_dtype_tag(wire_dtype));

        if !self.donor_kv.is_empty() {
            let count_u16 = u16::try_from(self.donor_kv.len())
                .map_err(|err| Error::InvalidShape(format!("donor count overflow: {err}")))?;
            out.extend_from_slice(&count_u16.to_le_bytes());
            for slice in &self.donor_kv {
                slice.validate()?;
                push_usize_u32(&mut out, slice.donor_layer_idx, "donor_layer_idx")?;
                push_usize_u32(&mut out, slice.kv_heads, "kv_heads")?;
                push_usize_u32(&mut out, slice.head_dim, "head_dim")?;
                push_usize_u32(&mut out, slice.seq_pos, "seq_pos")?;
                push_usize_u32(&mut out, slice.batch_tokens, "batch_tokens")?;
                push_encoded_floats(&mut out, wire_dtype, &slice.k_data, "donor.k_data")?;
                push_encoded_floats(&mut out, wire_dtype, &slice.v_data, "donor.v_data")?;
            }
        }
        if let Some(ref ple) = self.ple_slice {
            ple.validate()?;
            push_usize_u32(&mut out, ple.ple_dim, "ple_dim")?;
            push_usize_u32(&mut out, ple.batch_tokens, "ple.batch_tokens")?;
            push_usize_u32(&mut out, ple.start_layer, "ple.start_layer")?;
            push_usize_u32(&mut out, ple.end_layer, "ple.end_layer")?;
            push_encoded_floats(&mut out, wire_dtype, &ple.data, "ple.data")?;
        }
        if out.len() > MAX_AUX_WIRE_BYTES {
            return Err(Error::InvalidShape(format!(
                "encoded auxiliary state ({} B) exceeds maximum ({MAX_AUX_WIRE_BYTES} B)",
                out.len()
            )));
        }
        Ok(out)
    }

    /// Deserializes a compact little-endian `FLMA` v1 binary envelope.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::InvalidDType`] on malformed, truncated, or
    /// oversized wire payloads.
    pub fn decode_wire(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > MAX_AUX_WIRE_BYTES {
            return Err(Error::InvalidShape(format!(
                "auxiliary state wire payload ({} B) exceeds maximum ({MAX_AUX_WIRE_BYTES} B)",
                bytes.len()
            )));
        }
        let mut r = AuxWireReader::new(bytes);
        let magic = r.take(4, "magic")?;
        if magic != AUX_STATE_WIRE_MAGIC {
            return Err(Error::InvalidShape(
                "invalid FLMA auxiliary state wire magic".to_owned(),
            ));
        }
        let version = r.read_u8("version")?;
        if version != AUX_STATE_WIRE_VERSION {
            return Err(Error::InvalidShape(format!(
                "unsupported FLMA auxiliary state wire version {version} (expected {AUX_STATE_WIRE_VERSION})"
            )));
        }
        let flags = r.read_u8("flags")?;
        if flags & !AUX_FLAG_KNOWN_MASK != 0 {
            return Err(Error::InvalidShape(format!(
                "unknown FLMA auxiliary state flags {flags:#04x}"
            )));
        }
        let wire_dtype = decode_aux_dtype_tag(r.read_u8("dtype")?)?;

        let mut donor_kv = Vec::new();
        if flags & AUX_FLAG_DONOR_KV != 0 {
            let count = usize::from(r.read_u16("donor_count")?);
            if count > MAX_AUX_DONOR_KV_SLICES {
                return Err(Error::InvalidShape(format!(
                    "donor KV slice count ({count}) exceeds maximum ({MAX_AUX_DONOR_KV_SLICES})"
                )));
            }
            donor_kv.reserve(count);
            for _ in 0..count {
                let donor_layer_idx = r.read_u32_usize("donor_layer_idx")?;
                let kv_heads = r.read_u32_usize("kv_heads")?;
                let head_dim = r.read_u32_usize("head_dim")?;
                let seq_pos = r.read_u32_usize("seq_pos")?;
                let batch_tokens = r.read_u32_usize("batch_tokens")?;
                let elems = batch_tokens
                    .checked_mul(kv_heads)
                    .and_then(|v| v.checked_mul(head_dim))
                    .ok_or_else(|| {
                        Error::InvalidShape("donor KV decoded element count overflow".to_owned())
                    })?;
                let k_data = r.read_decoded_floats(wire_dtype, elems, "donor.k_data")?;
                let v_data = r.read_decoded_floats(wire_dtype, elems, "donor.v_data")?;
                let slice = SharedKvDonorSlice {
                    donor_layer_idx,
                    kv_heads,
                    head_dim,
                    seq_pos,
                    batch_tokens,
                    k_data,
                    v_data,
                };
                slice.validate()?;
                donor_kv.push(slice);
            }
        }
        let ple_slice = if flags & AUX_FLAG_PLE != 0 {
            let ple_dim = r.read_u32_usize("ple_dim")?;
            let batch_tokens = r.read_u32_usize("ple.batch_tokens")?;
            let start_layer = r.read_u32_usize("ple.start_layer")?;
            let end_layer = r.read_u32_usize("ple.end_layer")?;
            let layers = end_layer.checked_sub(start_layer).ok_or_else(|| {
                Error::InvalidShape(format!(
                    "invalid PLE layer range {start_layer}..{end_layer}"
                ))
            })?;
            let elems = batch_tokens
                .checked_mul(layers)
                .and_then(|v| v.checked_mul(ple_dim))
                .ok_or_else(|| {
                    Error::InvalidShape("PLE decoded element count overflow".to_owned())
                })?;
            let data = r.read_decoded_floats(wire_dtype, elems, "ple.data")?;
            let slice = Gemma4PleSlice {
                ple_dim,
                batch_tokens,
                start_layer,
                end_layer,
                data,
            };
            slice.validate()?;
            Some(slice)
        } else {
            None
        };
        r.finish()?;
        Ok(Self {
            donor_kv,
            ple_slice,
        })
    }
}

/// Returns the sorted unique global donor layer indices `< after_layer` referenced via
/// `kv_shared_from` by any downstream decoder layer `>= after_layer`.
#[must_use]
pub fn downstream_needed_donors(ext: &Gemma4ModelExt, after_layer: usize) -> Vec<usize> {
    let mut donors = Vec::new();
    for le in ext.layers.iter().skip(after_layer) {
        if let Some(src_idx) = le.kv_shared_from
            && src_idx < after_layer
            && !donors.contains(&src_idx)
        {
            donors.push(src_idx);
        }
    }
    donors.sort_unstable();
    donors
}

const fn encode_aux_dtype_tag(dtype: ActivationDType) -> u8 {
    match dtype {
        ActivationDType::F16 => AUX_DTYPE_F16,
        ActivationDType::Bf16 => AUX_DTYPE_BF16,
        ActivationDType::F32 => AUX_DTYPE_F32,
        ActivationDType::Q8_0 => AUX_DTYPE_Q8_0,
    }
}

fn decode_aux_dtype_tag(tag: u8) -> Result<ActivationDType> {
    match tag {
        AUX_DTYPE_F16 => Ok(ActivationDType::F16),
        AUX_DTYPE_BF16 => Ok(ActivationDType::Bf16),
        AUX_DTYPE_F32 => Ok(ActivationDType::F32),
        AUX_DTYPE_Q8_0 => Ok(ActivationDType::Q8_0),
        other => Err(Error::InvalidDType(format!(
            "unknown FLMA auxiliary wire dtype tag {other}"
        ))),
    }
}

fn push_usize_u32(out: &mut Vec<u8>, value: usize, field: &'static str) -> Result<()> {
    let v = u32::try_from(value)
        .map_err(|err| Error::InvalidShape(format!("FLMA {field} overflows u32: {err}")))?;
    out.extend_from_slice(&v.to_le_bytes());
    Ok(())
}

fn push_encoded_floats(
    out: &mut Vec<u8>,
    dtype: ActivationDType,
    values: &[f32],
    field: &'static str,
) -> Result<()> {
    let byte_len = dtype.wire_byte_len(values.len());
    let len_u32 = u32::try_from(byte_len)
        .map_err(|err| Error::InvalidShape(format!("FLMA {field} byte length overflow: {err}")))?;
    out.extend_from_slice(&len_u32.to_le_bytes());
    dtype.encode(values, out);
    Ok(())
}

struct AuxWireReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> AuxWireReader<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, len: usize, field: &'static str) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| Error::InvalidShape(format!("FLMA {field} offset overflow")))?;
        let slice = self.buf.get(self.pos..end).ok_or_else(|| {
            Error::InvalidShape(format!(
                "truncated FLMA frame reading {field}: needed {len} B, had {} B",
                self.buf.len().saturating_sub(self.pos)
            ))
        })?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self, field: &'static str) -> Result<u8> {
        let &[b] = self.take(1, field)? else {
            return Err(Error::InvalidShape(format!("FLMA short u8 for {field}")));
        };
        Ok(b)
    }

    fn read_u16(&mut self, field: &'static str) -> Result<u16> {
        let &[b0, b1] = self.take(2, field)? else {
            return Err(Error::InvalidShape(format!("FLMA short u16 for {field}")));
        };
        Ok(u16::from_le_bytes([b0, b1]))
    }

    fn read_u32_usize(&mut self, field: &'static str) -> Result<usize> {
        let &[b0, b1, b2, b3] = self.take(4, field)? else {
            return Err(Error::InvalidShape(format!("FLMA short u32 for {field}")));
        };
        usize::try_from(u32::from_le_bytes([b0, b1, b2, b3]))
            .map_err(|err| Error::InvalidShape(format!("FLMA {field} usize overflow: {err}")))
    }

    fn read_decoded_floats(
        &mut self,
        dtype: ActivationDType,
        elems: usize,
        field: &'static str,
    ) -> Result<Vec<f32>> {
        let byte_len = self.read_u32_usize(field)?;
        let expected_bytes = dtype.wire_byte_len(elems);
        if byte_len != expected_bytes {
            return Err(Error::InvalidShape(format!(
                "FLMA {field} wire bytes ({byte_len}) != expected {expected_bytes} for {elems} elems of {}",
                dtype.as_str()
            )));
        }
        let raw = self.take(byte_len, field)?;
        let mut out = vec![0.0_f32; elems];
        dtype.decode(raw, &mut out)?;
        Ok(out)
    }

    fn finish(&self) -> Result<()> {
        if self.pos == self.buf.len() {
            Ok(())
        } else {
            Err(Error::InvalidShape(format!(
                "unexpected {} trailing byte(s) in FLMA auxiliary frame",
                self.buf.len().saturating_sub(self.pos)
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aux_state_binary_roundtrip_f32_and_bf16_and_subslice() -> Result<()> {
        let donor = SharedKvDonorSlice {
            donor_layer_idx: 22,
            kv_heads: 2,
            head_dim: 4,
            seq_pos: 3,
            batch_tokens: 2,
            k_data: (0_u16..16).map(|i| f32::from(i) * 0.25 - 1.5).collect(),
            v_data: (0_u16..16).map(|i| -f32::from(i) * 0.125 + 0.5).collect(),
        };
        let ple = Gemma4PleSlice {
            ple_dim: 4,
            batch_tokens: 2,
            start_layer: 0,
            end_layer: 4,
            data: (0_u16..32).map(|i| f32::from(i) * 0.5 - 4.0).collect(),
        };
        let aux = LayerRangeAuxiliaryState {
            donor_kv: vec![donor],
            ple_slice: Some(ple.clone()),
        };

        // F32 lossless roundtrip
        let wire_f32 = aux.encode_wire(ActivationDType::F32)?;
        let decoded_f32 = LayerRangeAuxiliaryState::decode_wire(&wire_f32)?;
        assert_eq!(decoded_f32, aux);

        // Q8_0 hops safely promote auxiliary KV/PLE encoding to Bf16
        let wire_q8 = aux.encode_wire(ActivationDType::Q8_0)?;
        assert_eq!(wire_q8.get(6).copied(), Some(AUX_DTYPE_BF16));
        let decoded_bf16 = LayerRangeAuxiliaryState::decode_wire(&wire_q8)?;
        assert_eq!(decoded_bf16.donor_kv.len(), 1);
        assert!(decoded_bf16.ple_slice.is_some());

        // PLE sub-slicing preserves exact rows for downstream layers
        let tail = ple
            .slice_for_range(2, 4)?
            .ok_or_else(|| Error::InvalidShape("expected non-empty tail".to_owned()))?;
        assert_eq!(tail.start_layer, 2);
        assert_eq!(tail.end_layer, 4);
        assert_eq!(tail.row_for(0, 2)?, ple.row_for(0, 2)?);
        assert_eq!(tail.row_for(1, 3)?, ple.row_for(1, 3)?);
        assert!(ple.slice_for_range(4, 4)?.is_none());

        // Trailing bytes are rejected loudly
        let mut corrupt = wire_f32;
        corrupt.push(0xAA);
        assert!(LayerRangeAuxiliaryState::decode_wire(&corrupt).is_err());
        Ok(())
    }
}
