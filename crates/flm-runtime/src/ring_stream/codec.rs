//! Compact little-endian binary wire codec (`FLMR` v1) for distributed ring activation streaming.
//!
//! Every frame starts with a fixed 6-byte preamble:
//! - `[0..4]`: [`RING_FRAME_MAGIC`] (`b"FLMR"`)
//! - `[4]`: [`RING_FRAME_VERSION`] (`1`)
//! - `[5]`: [`RingFrameKind`] discriminant (`1..=7`)
//!
//! All integers are encoded in little-endian byte order with strict length bounds and zero
//! trailing bytes permitted. Zero JSON serialization occurs anywhere on the hot path.

use flm_engine::device::{ActivationDType, RingHopSpec};

use super::{
    MAX_RING_WS_MESSAGE_BYTES, RingStreamError,
    keepalive::{RingBinaryGpuWakeFrame, RingFrameControl, RingStageTelemetry},
};

/// 4-byte binary magic prefix identifying a ferrisLM ring streaming frame.
pub const RING_FRAME_MAGIC: [u8; 4] = *b"FLMR";

/// Wire format version for the `FLMR` binary ring streaming protocol.
pub const RING_FRAME_VERSION: u8 = 1;

/// Byte length of the common `(magic, version, kind)` preamble.
pub const RING_FRAME_HEADER_BYTES: usize = 6;

/// Maximum downstream hop descriptors accepted in a single binary frame (`64`).
pub const MAX_WIRE_DOWNSTREAM_HOPS: usize = 64;

/// Maximum activation or `STSB` payload byte count accepted in a single binary frame (`64 MiB`).
pub const MAX_WIRE_PAYLOAD_BYTES: usize = MAX_RING_WS_MESSAGE_BYTES;

/// Maximum byte length of a serialized endpoint or return URL string.
pub const MAX_WIRE_URL_BYTES: usize = 2048;

/// Maximum byte length of a serialized bearer token string.
pub const MAX_WIRE_BEARER_BYTES: usize = 4096;

/// Maximum byte length of a serialized session identifier string.
pub const MAX_WIRE_SESSION_ID_BYTES: usize = 256;

/// Maximum token ID count carried in a single layer-range forward frame.
pub const MAX_WIRE_TOKEN_COUNT: usize = 131_072;

/// Maximum byte length of a UTF-8 error message inside [`RingBinaryErrorFrame`].
pub const MAX_WIRE_ERROR_MESSAGE_BYTES: usize = 8192;

pub(super) const MAX_WIRE_ERROR_MESSAGE_BYTES_U16: u16 = 8192;

const DTYPE_TAG_F16: u8 = 1;
const DTYPE_TAG_BF16: u8 = 2;
const DTYPE_TAG_F32: u8 = 3;
const DTYPE_TAG_Q8_0: u8 = 4;

const FWD_FLAG_SESSION_ID: u8 = 0x01;
const FWD_FLAG_TOKENS: u8 = 0x02;
const FWD_FLAG_DIRECT_RETURN: u8 = 0x04;
const FWD_FLAG_CONTROL: u8 = 0x08;
const FWD_FLAG_STAGE_TELEMETRY: u8 = 0x10;
const FWD_FLAG_AUX: u8 = 0x20;
const FWD_FLAG_KNOWN_MASK: u8 = FWD_FLAG_SESSION_ID
    | FWD_FLAG_TOKENS
    | FWD_FLAG_DIRECT_RETURN
    | FWD_FLAG_CONTROL
    | FWD_FLAG_STAGE_TELEMETRY
    | FWD_FLAG_AUX;

const RESULT_FLAG_STAGE_TELEMETRY: u8 = 0x80;
const RESULT_FLAG_AUX: u8 = 0x40;
const RESULT_DTYPE_MASK: u8 = 0x3F;

pub(super) const STRATA_FLAG_SESSION_ID: u8 = 0x01;
pub(super) const STRATA_FLAG_DIRECT_RETURN: u8 = 0x04;
pub(super) const STRATA_FLAG_KNOWN_MASK: u8 = STRATA_FLAG_SESSION_ID | STRATA_FLAG_DIRECT_RETURN;

const HOP_FLAG_BEARER: u8 = 0x01;
const RETURN_FLAG_BEARER: u8 = 0x01;

/// Strongly-typed discriminant for all `FLMR` v1 binary ring frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RingFrameKind {
    /// Forward residual activation batch across a standard `LayerRangeExecutor` worker.
    LayerRangeForward = 1,
    /// Final activation result returned by a `LayerRangeExecutor` ring tail.
    LayerRangeResult = 2,
    /// Lightweight enqueue acknowledgment for a `LayerRangeForward` frame.
    LayerRangeForwardAck = 3,
    /// Forward `StrataShardBatchPacket` across a `StrataLayerRangeWorker`.
    StrataForward = 4,
    /// Final `StrataShardBatchPacket` returned by a `Strata` ring tail.
    StrataResult = 5,
    /// Lightweight enqueue acknowledgment for a `StrataForward` frame.
    StrataForwardAck = 6,
    /// Structured error frame delivered back to caller or directly to `Phone 0`.
    Error = 7,
    /// Header-only 6-byte Wi-Fi power-save keep-alive frame sent strictly during active laps.
    KeepAlive = 8,
    /// Strictly opt-in 12-byte GPU pre-wake hint frame (`gpu_prewake = false` by default).
    GpuWake = 9,
}

impl RingFrameKind {
    /// Parses a raw 1-byte wire tag into a [`RingFrameKind`].
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] on unknown discriminant bytes.
    pub fn from_tag(tag: u8) -> Result<Self, RingStreamError> {
        match tag {
            1 => Ok(Self::LayerRangeForward),
            2 => Ok(Self::LayerRangeResult),
            3 => Ok(Self::LayerRangeForwardAck),
            4 => Ok(Self::StrataForward),
            5 => Ok(Self::StrataResult),
            6 => Ok(Self::StrataForwardAck),
            7 => Ok(Self::Error),
            8 => Ok(Self::KeepAlive),
            9 => Ok(Self::GpuWake),
            other => Err(RingStreamError::Codec(format!(
                "unknown FLMR frame kind tag {other}"
            ))),
        }
    }

    /// Returns the canonical 1-byte wire tag.
    #[must_use]
    pub const fn as_tag(self) -> u8 {
        self as u8
    }
}

/// Capability-protected direct-return address for 1-hop `Tail Phone (N-1) -> Head Phone (0)` delivery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectReturnTarget {
    /// Return WebSocket endpoint URL (e.g. `ws://192.168.1.10:8080/v1/flm/layer-range/return`).
    pub return_ws_url: String,
    /// Optional Bearer credential presented to `return_ws_url`.
    pub bearer_token: Option<String>,
    /// Single-use 128-bit random capability registered on `Phone 0` for this `request_id`.
    pub return_ticket: u128,
}

/// Owned `LayerRangeForward` binary wire frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerRangeBinaryForwardFrame {
    /// Unique 128-bit request correlation identifier.
    pub request_id: u128,
    /// Monotonic hop depth (`0` from head, incremented by `1` per worker forward).
    pub ring_depth: u16,
    /// Wire precision of `payload`.
    pub dtype: ActivationDType,
    /// Inclusive starting layer of the first worker in the ring chain (reported by the tail).
    pub origin_start_layer: u32,
    /// Inclusive starting layer to execute on the receiving worker.
    pub start_layer: u32,
    /// Exclusive ending layer to execute on the receiving worker.
    pub end_layer: u32,
    /// Starting KV/recurrent sequence position.
    pub seq_pos: u32,
    /// Number of tokens `M` in this micro-batch.
    pub batch_tokens: u32,
    /// Hidden state width `D`.
    pub hidden_size: u32,
    /// Optional validated session identifier for stateful KV isolation.
    pub session_id: Option<String>,
    /// Optional token IDs (`M` elements) required by per-layer token embeddings (`Gemma-4` PLE).
    pub tokens: Option<Vec<u32>>,
    /// Ordered remaining downstream hops (`[Phone k+1, ..., Phone N-1]`).
    pub downstream_hops: Vec<RingHopSpec>,
    /// Optional direct-return capability target on `Phone 0` enabling one-way forwarding.
    pub direct_return: Option<DirectReturnTarget>,
    /// In-band session control directives (`spec`, `reset`, `rollback`, checkpoint slots).
    pub control: RingFrameControl,
    /// Per-hop worker compute EMA and `wire_amax` telemetry accumulated from upstream stages.
    pub stage_telemetry: RingStageTelemetry,
    /// Raw little-endian `dtype`-encoded `[batch_tokens, hidden_size]` activation bytes.
    pub payload: Vec<u8>,
}

/// Zero-copy borrowed decode view of a [`LayerRangeBinaryForwardFrame`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerRangeBinaryForwardView<'a> {
    /// Unique 128-bit request correlation identifier.
    pub request_id: u128,
    /// Monotonic hop depth (`0` from head, incremented per hop).
    pub ring_depth: u16,
    /// Wire precision of `payload`.
    pub dtype: ActivationDType,
    /// Inclusive starting layer of the first worker in this ring chain.
    pub origin_start_layer: u32,
    /// Inclusive starting layer for this worker.
    pub start_layer: u32,
    /// Exclusive ending layer for this worker.
    pub end_layer: u32,
    /// Starting sequence position.
    pub seq_pos: u32,
    /// Micro-batch token count `M`.
    pub batch_tokens: u32,
    /// Hidden width `D`.
    pub hidden_size: u32,
    /// Optional session identifier.
    pub session_id: Option<String>,
    /// Optional token ID slice decoded from wire.
    pub tokens: Option<Vec<u32>>,
    /// Remaining downstream hops.
    pub downstream_hops: Vec<RingHopSpec>,
    /// Optional direct `Tail -> Head` return target.
    pub direct_return: Option<DirectReturnTarget>,
    /// In-band session control directives (`spec`, `reset`, `rollback`, checkpoint slots).
    pub control: RingFrameControl,
    /// Per-hop worker compute EMA and `wire_amax` telemetry accumulated from upstream stages.
    pub stage_telemetry: RingStageTelemetry,
    /// Borrowed raw `dtype`-encoded activation slice inside the inbound WebSocket buffer.
    pub payload: &'a [u8],
}

impl LayerRangeBinaryForwardView<'_> {
    /// Converts this borrowed view into an owned [`LayerRangeBinaryForwardFrame`].
    #[must_use]
    pub fn into_owned(self) -> LayerRangeBinaryForwardFrame {
        LayerRangeBinaryForwardFrame {
            request_id: self.request_id,
            ring_depth: self.ring_depth,
            dtype: self.dtype,
            origin_start_layer: self.origin_start_layer,
            start_layer: self.start_layer,
            end_layer: self.end_layer,
            seq_pos: self.seq_pos,
            batch_tokens: self.batch_tokens,
            hidden_size: self.hidden_size,
            session_id: self.session_id,
            tokens: self.tokens,
            downstream_hops: self.downstream_hops,
            direct_return: self.direct_return,
            control: self.control,
            stage_telemetry: self.stage_telemetry,
            payload: self.payload.to_vec(),
        }
    }
}

/// Binary result frame carrying completed layer-range activations back to `Phone 0`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerRangeBinaryResultFrame {
    /// Request identifier matching the originating forward frame.
    pub request_id: u128,
    /// Single-use capability ticket (`0` in chained mode, verified in constant time in direct mode).
    pub return_ticket: u128,
    /// Wire activation precision of `payload`.
    pub dtype: ActivationDType,
    /// Inclusive starting layer of the executed chain (`origin_start_layer`).
    pub start_layer: u32,
    /// Exclusive ending layer of the tail worker.
    pub end_layer: u32,
    /// Micro-batch token count `M`.
    pub batch_tokens: u32,
    /// Hidden width `D`.
    pub hidden_size: u32,
    /// Executed worker device index reported by the tail executor.
    pub device: u32,
    /// Raw little-endian `dtype`-encoded output activations.
    pub payload: Vec<u8>,
}

/// Lightweight binary forward-enqueue acknowledgment frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingBinaryForwardAckFrame {
    /// Request identifier acknowledged.
    pub request_id: u128,
    /// Hop depth of the acknowledging worker.
    pub ring_depth: u16,
}

/// Owned `StrataForward` binary wire frame carrying a serialized `StrataShardBatchPacket`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrataBinaryForwardFrame {
    /// Unique 128-bit request correlation identifier.
    pub request_id: u128,
    /// Monotonic ring hop depth (`0` from head).
    pub ring_depth: u16,
    /// Wire precision of `payload` (`F32`, `Bf16`, or `Q8_0`).
    pub dtype: ActivationDType,
    /// Inclusive starting layer of the first worker in the chain.
    pub origin_start_layer: u32,
    /// Inclusive starting layer for this worker.
    pub start_layer: u32,
    /// Exclusive ending layer for this worker.
    pub end_layer: u32,
    /// Optional validated session identifier.
    pub session_id: Option<String>,
    /// Ordered remaining downstream hops.
    pub downstream_hops: Vec<RingHopSpec>,
    /// Optional direct-return capability target on `Phone 0`.
    pub direct_return: Option<DirectReturnTarget>,
    /// Raw binary `STSB` packet bytes produced by `StrataShardBatchPacket::encode_wire_*`.
    pub payload: Vec<u8>,
}

/// Zero-copy borrowed decode view of a [`StrataBinaryForwardFrame`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrataBinaryForwardView<'a> {
    /// Unique 128-bit request correlation identifier.
    pub request_id: u128,
    /// Monotonic ring hop depth.
    pub ring_depth: u16,
    /// Wire precision of `payload`.
    pub dtype: ActivationDType,
    /// Inclusive starting layer of the chain origin.
    pub origin_start_layer: u32,
    /// Inclusive starting layer for this worker.
    pub start_layer: u32,
    /// Exclusive ending layer for this worker.
    pub end_layer: u32,
    /// Optional validated session identifier.
    pub session_id: Option<String>,
    /// Remaining downstream ring hops.
    pub downstream_hops: Vec<RingHopSpec>,
    /// Optional direct `Tail -> Head` return target.
    pub direct_return: Option<DirectReturnTarget>,
    /// Borrowed `STSB` packet bytes inside the inbound WebSocket buffer.
    pub payload: &'a [u8],
}

impl StrataBinaryForwardView<'_> {
    /// Converts this borrowed view into an owned [`StrataBinaryForwardFrame`].
    #[must_use]
    pub fn into_owned(self) -> StrataBinaryForwardFrame {
        StrataBinaryForwardFrame {
            request_id: self.request_id,
            ring_depth: self.ring_depth,
            dtype: self.dtype,
            origin_start_layer: self.origin_start_layer,
            start_layer: self.start_layer,
            end_layer: self.end_layer,
            session_id: self.session_id,
            downstream_hops: self.downstream_hops,
            direct_return: self.direct_return,
            payload: self.payload.to_vec(),
        }
    }
}

/// Binary result frame carrying a completed `StrataShardBatchPacket` back to `Phone 0`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrataBinaryResultFrame {
    /// Request identifier matching the originating forward frame.
    pub request_id: u128,
    /// Single-use capability ticket (`0` in chained mode).
    pub return_ticket: u128,
    /// Wire precision of `payload`.
    pub dtype: ActivationDType,
    /// Inclusive starting layer of the executed chain (`origin_start_layer`).
    pub start_layer: u32,
    /// Exclusive ending layer of the tail worker.
    pub end_layer: u32,
    /// Micro-batch token count `M`.
    pub batch_tokens: u32,
    /// Starting sequence position of the executed batch.
    pub seq_pos: u32,
    /// Raw binary `STSB` packet bytes.
    pub payload: Vec<u8>,
}

/// Structured binary error frame emitted by any failing ring worker (including direct delivery to
/// `direct_return.return_ws_url` so `Phone 0` wakes immediately on mid-ring failures).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RingBinaryErrorFrame {
    /// Request identifier that failed.
    pub request_id: u128,
    /// Single-use capability ticket when delivered via `direct_return` (`0` otherwise).
    pub return_ticket: u128,
    /// HTTP-equivalent status code (`400`, `401`, `403`, `429`, `500`, `501`, `503`).
    pub status_code: u16,
    /// Bounded UTF-8 diagnostic message.
    pub message: String,
}

/// Decoded tagged union over all seven `FLMR` v1 frame types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RingBinaryFrame {
    /// Standard layer-range activation forward frame.
    LayerRangeForward(LayerRangeBinaryForwardFrame),
    /// Standard layer-range activation result frame.
    LayerRangeResult(LayerRangeBinaryResultFrame),
    /// Standard layer-range enqueue acknowledgment.
    LayerRangeForwardAck(RingBinaryForwardAckFrame),
    /// `Strata` shard batch forward frame.
    StrataForward(StrataBinaryForwardFrame),
    /// `Strata` shard batch result frame.
    StrataResult(StrataBinaryResultFrame),
    /// `Strata` shard enqueue acknowledgment.
    StrataForwardAck(RingBinaryForwardAckFrame),
    /// Structured worker error frame.
    Error(RingBinaryErrorFrame),
    /// Header-only 6-byte active Wi-Fi keep-alive frame.
    KeepAlive,
    /// Strictly opt-in 12-byte GPU pre-wake hint frame.
    GpuWake(RingBinaryGpuWakeFrame),
}

pub(super) const fn encode_dtype_tag(dtype: ActivationDType) -> u8 {
    match dtype {
        ActivationDType::F16 => DTYPE_TAG_F16,
        ActivationDType::Bf16 => DTYPE_TAG_BF16,
        ActivationDType::F32 => DTYPE_TAG_F32,
        ActivationDType::Q8_0 => DTYPE_TAG_Q8_0,
    }
}

pub(super) fn decode_dtype_tag(tag: u8) -> Result<ActivationDType, RingStreamError> {
    match tag {
        DTYPE_TAG_F16 => Ok(ActivationDType::F16),
        DTYPE_TAG_BF16 => Ok(ActivationDType::Bf16),
        DTYPE_TAG_F32 => Ok(ActivationDType::F32),
        DTYPE_TAG_Q8_0 => Ok(ActivationDType::Q8_0),
        other => Err(RingStreamError::Codec(format!(
            "unknown activation dtype wire tag {other}"
        ))),
    }
}

pub(super) fn push_preamble(out: &mut Vec<u8>, kind: RingFrameKind) {
    out.extend_from_slice(&RING_FRAME_MAGIC);
    out.push(RING_FRAME_VERSION);
    out.push(kind.as_tag());
}

pub(super) fn push_u16_str(
    out: &mut Vec<u8>,
    value: &str,
    cap: usize,
    field: &'static str,
) -> Result<(), RingStreamError> {
    if value.len() > cap {
        return Err(RingStreamError::Codec(format!(
            "{field} length ({} B) exceeds maximum ({cap} B)",
            value.len()
        )));
    }
    let len_u16 = u16::try_from(value.len())
        .map_err(|_e| RingStreamError::Codec(format!("{field} length overflows u16")))?;
    out.extend_from_slice(&len_u16.to_le_bytes());
    out.extend_from_slice(value.as_bytes());
    Ok(())
}

pub(super) fn push_payload(out: &mut Vec<u8>, payload: &[u8]) -> Result<(), RingStreamError> {
    if payload.len() > MAX_WIRE_PAYLOAD_BYTES {
        return Err(RingStreamError::Codec(format!(
            "payload length ({} B) exceeds maximum ({MAX_WIRE_PAYLOAD_BYTES} B)",
            payload.len()
        )));
    }
    let len_u32 = u32::try_from(payload.len())
        .map_err(|_e| RingStreamError::Codec("payload length overflows u32".to_owned()))?;
    out.extend_from_slice(&len_u32.to_le_bytes());
    out.extend_from_slice(payload);
    Ok(())
}

pub(super) fn push_hops(out: &mut Vec<u8>, hops: &[RingHopSpec]) -> Result<(), RingStreamError> {
    if hops.len() > MAX_WIRE_DOWNSTREAM_HOPS {
        return Err(RingStreamError::Codec(format!(
            "downstream hop count ({}) exceeds maximum ({MAX_WIRE_DOWNSTREAM_HOPS})",
            hops.len()
        )));
    }
    let count = u16::try_from(hops.len())
        .map_err(|_e| RingStreamError::Codec("hop count overflows u16".to_owned()))?;
    out.extend_from_slice(&count.to_le_bytes());
    for hop in hops {
        push_u16_str(out, &hop.endpoint, MAX_WIRE_URL_BYTES, "hop.endpoint")?;
        let start = u32::try_from(hop.start_layer)
            .map_err(|_e| RingStreamError::Codec("hop.start_layer overflows u32".to_owned()))?;
        let end = u32::try_from(hop.end_layer)
            .map_err(|_e| RingStreamError::Codec("hop.end_layer overflows u32".to_owned()))?;
        out.extend_from_slice(&start.to_le_bytes());
        out.extend_from_slice(&end.to_le_bytes());
        out.push(encode_dtype_tag(hop.dtype));
        match hop.bearer_token.as_deref() {
            Some(tok) => {
                out.push(HOP_FLAG_BEARER);
                push_u16_str(out, tok, MAX_WIRE_BEARER_BYTES, "hop.bearer_token")?;
            }
            None => out.push(0),
        }
    }
    Ok(())
}

pub(super) fn push_direct_return(
    out: &mut Vec<u8>,
    target: &DirectReturnTarget,
) -> Result<(), RingStreamError> {
    out.extend_from_slice(&target.return_ticket.to_le_bytes());
    if let Some(tok) = target.bearer_token.as_deref() {
        out.push(RETURN_FLAG_BEARER);
        push_u16_str(
            out,
            &target.return_ws_url,
            MAX_WIRE_URL_BYTES,
            "return_ws_url",
        )?;
        push_u16_str(out, tok, MAX_WIRE_BEARER_BYTES, "return.bearer_token")?;
    } else {
        out.push(0);
        push_u16_str(
            out,
            &target.return_ws_url,
            MAX_WIRE_URL_BYTES,
            "return_ws_url",
        )?;
    }
    Ok(())
}

pub(super) struct WireReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    pub(super) const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, len: usize, field: &'static str) -> Result<&'a [u8], RingStreamError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| RingStreamError::Codec(format!("{field} offset overflow")))?;
        let slice = self.buf.get(self.pos..end).ok_or_else(|| {
            RingStreamError::Codec(format!(
                "truncated frame reading {field}: needed {len} B, had {} B",
                self.remaining()
            ))
        })?;
        self.pos = end;
        Ok(slice)
    }

    pub(super) fn read_u8(&mut self, field: &'static str) -> Result<u8, RingStreamError> {
        let &[b] = self.take(1, field)? else {
            return Err(RingStreamError::Codec(format!("short u8 for {field}")));
        };
        Ok(b)
    }

    pub(super) fn read_u16(&mut self, field: &'static str) -> Result<u16, RingStreamError> {
        let &[b0, b1] = self.take(2, field)? else {
            return Err(RingStreamError::Codec(format!("short u16 for {field}")));
        };
        Ok(u16::from_le_bytes([b0, b1]))
    }

    pub(super) fn read_u32(&mut self, field: &'static str) -> Result<u32, RingStreamError> {
        let &[b0, b1, b2, b3] = self.take(4, field)? else {
            return Err(RingStreamError::Codec(format!("short u32 for {field}")));
        };
        Ok(u32::from_le_bytes([b0, b1, b2, b3]))
    }

    pub(super) fn read_u128(&mut self, field: &'static str) -> Result<u128, RingStreamError> {
        let bytes = self.take(16, field)?;
        let arr: [u8; 16] = bytes
            .try_into()
            .map_err(|_e| RingStreamError::Codec(format!("short u128 for {field}")))?;
        Ok(u128::from_le_bytes(arr))
    }

    pub(super) fn read_u16_str(
        &mut self,
        cap: usize,
        field: &'static str,
    ) -> Result<String, RingStreamError> {
        let len = usize::from(self.read_u16(field)?);
        if len > cap {
            return Err(RingStreamError::Codec(format!(
                "{field} length ({len} B) exceeds maximum ({cap} B)"
            )));
        }
        let raw = self.take(len, field)?;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|err| RingStreamError::Codec(format!("invalid UTF-8 in {field}: {err}")))
    }

    pub(super) fn read_payload_slice(&mut self) -> Result<&'a [u8], RingStreamError> {
        let len_u32 = self.read_u32("payload_len")?;
        let len = usize::try_from(len_u32)
            .map_err(|_e| RingStreamError::Codec("payload length overflows usize".to_owned()))?;
        if len > MAX_WIRE_PAYLOAD_BYTES {
            return Err(RingStreamError::Codec(format!(
                "payload length ({len} B) exceeds maximum ({MAX_WIRE_PAYLOAD_BYTES} B)"
            )));
        }
        self.take(len, "payload")
    }

    pub(super) fn read_hops(&mut self) -> Result<Vec<RingHopSpec>, RingStreamError> {
        let count = usize::from(self.read_u16("hop_count")?);
        if count > MAX_WIRE_DOWNSTREAM_HOPS {
            return Err(RingStreamError::Codec(format!(
                "downstream hop count ({count}) exceeds maximum ({MAX_WIRE_DOWNSTREAM_HOPS})"
            )));
        }
        let mut hops = Vec::with_capacity(count);
        for _ in 0..count {
            let endpoint = self.read_u16_str(MAX_WIRE_URL_BYTES, "hop.endpoint")?;
            let start_layer = usize::try_from(self.read_u32("hop.start_layer")?)
                .map_err(|_e| RingStreamError::Codec("hop.start_layer overflow".to_owned()))?;
            let end_layer = usize::try_from(self.read_u32("hop.end_layer")?)
                .map_err(|_e| RingStreamError::Codec("hop.end_layer overflow".to_owned()))?;
            let dtype = decode_dtype_tag(self.read_u8("hop.dtype")?)?;
            let hop_flags = self.read_u8("hop.flags")?;
            let bearer_token = match hop_flags {
                0 => None,
                HOP_FLAG_BEARER => {
                    Some(self.read_u16_str(MAX_WIRE_BEARER_BYTES, "hop.bearer_token")?)
                }
                other => {
                    return Err(RingStreamError::Codec(format!(
                        "invalid hop flags {other:#04x}"
                    )));
                }
            };
            hops.push(RingHopSpec {
                endpoint,
                start_layer,
                end_layer,
                dtype,
                bearer_token,
            });
        }
        Ok(hops)
    }

    pub(super) fn read_direct_return(&mut self) -> Result<DirectReturnTarget, RingStreamError> {
        let return_ticket = self.read_u128("return_ticket")?;
        let ret_flags = self.read_u8("return_flags")?;
        if ret_flags & !RETURN_FLAG_BEARER != 0 {
            return Err(RingStreamError::Codec(format!(
                "invalid direct_return flags {ret_flags:#04x}"
            )));
        }
        let return_ws_url = self.read_u16_str(MAX_WIRE_URL_BYTES, "return_ws_url")?;
        let bearer_token = if ret_flags & RETURN_FLAG_BEARER != 0 {
            Some(self.read_u16_str(MAX_WIRE_BEARER_BYTES, "return.bearer_token")?)
        } else {
            None
        };
        Ok(DirectReturnTarget {
            return_ws_url,
            bearer_token,
            return_ticket,
        })
    }

    pub(super) fn read_preamble(&mut self) -> Result<RingFrameKind, RingStreamError> {
        let magic = self.take(4, "magic")?;
        if magic != RING_FRAME_MAGIC {
            return Err(RingStreamError::Codec(
                "invalid FLMR frame magic".to_owned(),
            ));
        }
        let version = self.read_u8("version")?;
        if version != RING_FRAME_VERSION {
            return Err(RingStreamError::Codec(format!(
                "unsupported FLMR frame version {version} (expected {RING_FRAME_VERSION})"
            )));
        }
        RingFrameKind::from_tag(self.read_u8("kind")?)
    }

    pub(super) fn finish(&self) -> Result<(), RingStreamError> {
        if self.remaining() == 0 {
            Ok(())
        } else {
            Err(RingStreamError::Codec(format!(
                "unexpected {} trailing byte(s) after FLMR frame",
                self.remaining()
            )))
        }
    }
}

/// Peeks only [`RingFrameKind`] in `O(1)` from the 6-byte `FLMR` preamble.
///
/// # Errors
/// Returns [`RingStreamError::Codec`] if the 6-byte preamble is malformed or truncated.
pub fn peek_frame_kind(bytes: &[u8]) -> Result<RingFrameKind, RingStreamError> {
    let mut r = WireReader::new(bytes);
    r.read_preamble()
}

/// Peeks `(RingFrameKind, request_id)` in `O(1)` from any `FLMR` v1 request/reply frame.
///
/// # Errors
/// Returns [`RingStreamError::Codec`] if the preamble or 16-byte `request_id` is invalid/truncated.
pub fn peek_frame_request_id(bytes: &[u8]) -> Result<(RingFrameKind, u128), RingStreamError> {
    let mut r = WireReader::new(bytes);
    let kind = r.read_preamble()?;
    let request_id = r.read_u128("request_id")?;
    Ok((kind, request_id))
}

/// Peeks `(RingFrameKind, request_id, return_ticket)` in `O(1)` from a return-eligible frame
/// (`LayerRangeResult`, `StrataResult`, or `Error`).
///
/// # Errors
/// Returns [`RingStreamError::Codec`] if the header is malformed or the frame kind is not returnable.
pub fn peek_return_envelope(bytes: &[u8]) -> Result<(RingFrameKind, u128, u128), RingStreamError> {
    let mut r = WireReader::new(bytes);
    let kind = r.read_preamble()?;
    match kind {
        RingFrameKind::LayerRangeResult | RingFrameKind::StrataResult | RingFrameKind::Error => {
            let request_id = r.read_u128("request_id")?;
            let return_ticket = r.read_u128("return_ticket")?;
            Ok((kind, request_id, return_ticket))
        }
        other => Err(RingStreamError::Codec(format!(
            "frame kind {other:?} is not valid on the direct-return channel"
        ))),
    }
}

impl LayerRangeBinaryForwardFrame {
    /// Serializes this frame together with its embedded [`Self::control`] and [`Self::stage_telemetry`].
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] when any field or payload exceeds wire caps.
    pub fn encode(&self) -> Result<Vec<u8>, RingStreamError> {
        self.encode_with_meta(self.control, self.stage_telemetry)
    }

    /// Serializes this frame together with in-band [`RingFrameControl`] and [`RingStageTelemetry`].
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] when any control slot, string, hop list, or payload is invalid.
    pub fn encode_with_meta(
        &self,
        control: RingFrameControl,
        stage_telemetry: RingStageTelemetry,
    ) -> Result<Vec<u8>, RingStreamError> {
        self.encode_with_meta_and_aux(control, stage_telemetry, None)
    }

    /// Serializes this frame together with in-band [`RingFrameControl`], [`RingStageTelemetry`],
    /// and an optional `FLMA` auxiliary state payload (`FWD_FLAG_AUX`).
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] when any control slot, string, hop list, or payload is invalid.
    pub fn encode_with_meta_and_aux(
        &self,
        control: RingFrameControl,
        stage_telemetry: RingStageTelemetry,
        aux_bytes: Option<&[u8]>,
    ) -> Result<Vec<u8>, RingStreamError> {
        control.validate()?;
        let has_ctrl = !control.is_empty();
        let has_tel = !stage_telemetry.is_empty();
        let aux_slice = aux_bytes.filter(|b| !b.is_empty());
        let mut flags = 0_u8;
        if self.session_id.is_some() {
            flags |= FWD_FLAG_SESSION_ID;
        }
        if self.tokens.is_some() {
            flags |= FWD_FLAG_TOKENS;
        }
        if self.direct_return.is_some() {
            flags |= FWD_FLAG_DIRECT_RETURN;
        }
        if has_ctrl {
            flags |= FWD_FLAG_CONTROL;
        }
        if has_tel {
            flags |= FWD_FLAG_STAGE_TELEMETRY;
        }
        if aux_slice.is_some() {
            flags |= FWD_FLAG_AUX;
        }
        let aux_cap = aux_slice.map_or(0, |b| b.len().saturating_add(4));
        let mut out = Vec::with_capacity(
            96usize
                .saturating_add(self.payload.len())
                .saturating_add(aux_cap),
        );
        push_preamble(&mut out, RingFrameKind::LayerRangeForward);
        out.extend_from_slice(&self.request_id.to_le_bytes());
        out.extend_from_slice(&self.ring_depth.to_le_bytes());
        out.push(encode_dtype_tag(self.dtype));
        out.push(flags);
        out.extend_from_slice(&self.origin_start_layer.to_le_bytes());
        out.extend_from_slice(&self.start_layer.to_le_bytes());
        out.extend_from_slice(&self.end_layer.to_le_bytes());
        out.extend_from_slice(&self.seq_pos.to_le_bytes());
        out.extend_from_slice(&self.batch_tokens.to_le_bytes());
        out.extend_from_slice(&self.hidden_size.to_le_bytes());
        if let Some(ref sid) = self.session_id {
            push_u16_str(&mut out, sid, MAX_WIRE_SESSION_ID_BYTES, "session_id")?;
        }
        if let Some(ref toks) = self.tokens {
            if toks.len() > MAX_WIRE_TOKEN_COUNT {
                return Err(RingStreamError::Codec(format!(
                    "token count ({}) exceeds maximum ({MAX_WIRE_TOKEN_COUNT})",
                    toks.len()
                )));
            }
            let count = u32::try_from(toks.len())
                .map_err(|_e| RingStreamError::Codec("token count overflows u32".to_owned()))?;
            out.extend_from_slice(&count.to_le_bytes());
            for &tok in toks {
                out.extend_from_slice(&tok.to_le_bytes());
            }
        }
        push_hops(&mut out, &self.downstream_hops)?;
        if let Some(ref ret) = self.direct_return {
            push_direct_return(&mut out, ret)?;
        }
        if has_ctrl {
            control.push_wire(&mut out)?;
        }
        if has_tel {
            stage_telemetry.push_wire(&mut out);
        }
        push_payload(&mut out, &self.payload)?;
        if let Some(aux) = aux_slice {
            push_payload(&mut out, aux)?;
        }
        Ok(out)
    }

    /// Decodes a `LayerRangeForward` frame, borrowing `payload` without copying activation bytes.
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] if malformed, wrong kind, truncated, or oversized.
    pub fn decode_view(bytes: &[u8]) -> Result<LayerRangeBinaryForwardView<'_>, RingStreamError> {
        Self::decode_view_with_aux(bytes).map(|(view, _aux)| view)
    }

    /// Decodes a `LayerRangeForward` frame along with any optional `FLMA` auxiliary state slice.
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] if malformed, wrong kind, truncated, or oversized.
    pub fn decode_view_with_aux(
        bytes: &[u8],
    ) -> Result<(LayerRangeBinaryForwardView<'_>, Option<&[u8]>), RingStreamError> {
        let mut r = WireReader::new(bytes);
        let kind = r.read_preamble()?;
        if kind != RingFrameKind::LayerRangeForward {
            return Err(RingStreamError::Codec(format!(
                "expected LayerRangeForward, got {kind:?}"
            )));
        }
        let pair = decode_layer_range_forward_body_with_aux(&mut r)?;
        r.finish()?;
        Ok(pair)
    }

    /// Decodes an owned `LayerRangeBinaryForwardFrame`.
    ///
    /// # Errors
    /// Propagates any [`Self::decode_view`] error.
    pub fn decode(bytes: &[u8]) -> Result<Self, RingStreamError> {
        Self::decode_view(bytes).map(LayerRangeBinaryForwardView::into_owned)
    }
}

pub(super) fn decode_layer_range_forward_body<'a>(
    r: &mut WireReader<'a>,
) -> Result<LayerRangeBinaryForwardView<'a>, RingStreamError> {
    decode_layer_range_forward_body_with_aux(r).map(|(view, _aux)| view)
}

fn decode_layer_range_forward_body_with_aux<'a>(
    r: &mut WireReader<'a>,
) -> Result<(LayerRangeBinaryForwardView<'a>, Option<&'a [u8]>), RingStreamError> {
    let request_id = r.read_u128("request_id")?;
    let ring_depth = r.read_u16("ring_depth")?;
    let dtype = decode_dtype_tag(r.read_u8("dtype")?)?;
    let flags = r.read_u8("flags")?;
    if flags & !FWD_FLAG_KNOWN_MASK != 0 {
        return Err(RingStreamError::Codec(format!(
            "unknown LayerRangeForward flags {flags:#04x}"
        )));
    }
    let origin_start_layer = r.read_u32("origin_start_layer")?;
    let start_layer = r.read_u32("start_layer")?;
    let end_layer = r.read_u32("end_layer")?;
    let seq_pos = r.read_u32("seq_pos")?;
    let batch_tokens = r.read_u32("batch_tokens")?;
    let hidden_size = r.read_u32("hidden_size")?;
    let session_id = if flags & FWD_FLAG_SESSION_ID != 0 {
        Some(r.read_u16_str(MAX_WIRE_SESSION_ID_BYTES, "session_id")?)
    } else {
        None
    };
    let tokens = if flags & FWD_FLAG_TOKENS != 0 {
        let count = usize::try_from(r.read_u32("token_count")?)
            .map_err(|_e| RingStreamError::Codec("token count overflow".to_owned()))?;
        if count > MAX_WIRE_TOKEN_COUNT {
            return Err(RingStreamError::Codec(format!(
                "token count ({count}) exceeds maximum ({MAX_WIRE_TOKEN_COUNT})"
            )));
        }
        let byte_len = count
            .checked_mul(size_of::<u32>())
            .ok_or_else(|| RingStreamError::Codec("token byte length overflow".to_owned()))?;
        let raw_toks = r.take(byte_len, "tokens")?;
        let (chunks, _) = raw_toks.as_chunks::<4>();
        Some(chunks.iter().map(|c| u32::from_le_bytes(*c)).collect())
    } else {
        None
    };
    let downstream_hops = r.read_hops()?;
    let direct_return = if flags & FWD_FLAG_DIRECT_RETURN != 0 {
        Some(r.read_direct_return()?)
    } else {
        None
    };
    let control = if flags & FWD_FLAG_CONTROL != 0 {
        RingFrameControl::read_wire(r)?
    } else {
        RingFrameControl::default()
    };
    let stage_telemetry = if flags & FWD_FLAG_STAGE_TELEMETRY != 0 {
        RingStageTelemetry::read_wire(r)?
    } else {
        RingStageTelemetry::default()
    };
    let payload = r.read_payload_slice()?;
    let elem_count = checked_activation_elem_count(batch_tokens, hidden_size)?;
    let expected_bytes = dtype.wire_byte_len(elem_count);
    if payload.len() != expected_bytes {
        return Err(RingStreamError::Codec(format!(
            "LayerRangeForward payload holds {} B, expected {expected_bytes} B for [{batch_tokens}, {hidden_size}] {}",
            payload.len(),
            dtype.as_str()
        )));
    }
    let aux_bytes = if flags & FWD_FLAG_AUX != 0 {
        Some(r.read_payload_slice()?)
    } else {
        None
    };
    Ok((
        LayerRangeBinaryForwardView {
            request_id,
            ring_depth,
            dtype,
            origin_start_layer,
            start_layer,
            end_layer,
            seq_pos,
            batch_tokens,
            hidden_size,
            session_id,
            tokens,
            downstream_hops,
            direct_return,
            control,
            stage_telemetry,
            payload,
        },
        aux_bytes,
    ))
}

impl LayerRangeBinaryResultFrame {
    /// Serializes this result frame into compact little-endian `FLMR` bytes.
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] if `payload` exceeds [`MAX_WIRE_PAYLOAD_BYTES`].
    pub fn encode(&self) -> Result<Vec<u8>, RingStreamError> {
        self.encode_with_telemetry(RingStageTelemetry::default())
    }

    /// Serializes this result frame together with accumulated [`RingStageTelemetry`].
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] if `payload` exceeds [`MAX_WIRE_PAYLOAD_BYTES`].
    pub fn encode_with_telemetry(
        &self,
        stage_telemetry: RingStageTelemetry,
    ) -> Result<Vec<u8>, RingStreamError> {
        self.encode_with_telemetry_and_aux(stage_telemetry, None)
    }

    /// Serializes this result frame together with [`RingStageTelemetry`] and optional `FLMA`
    /// auxiliary state bytes (`RESULT_FLAG_AUX`).
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] if `payload` or `aux_bytes` exceeds [`MAX_WIRE_PAYLOAD_BYTES`].
    pub fn encode_with_telemetry_and_aux(
        &self,
        stage_telemetry: RingStageTelemetry,
        aux_bytes: Option<&[u8]>,
    ) -> Result<Vec<u8>, RingStreamError> {
        let has_tel = !stage_telemetry.is_empty();
        let aux_slice = aux_bytes.filter(|b| !b.is_empty());
        let mut dtype_byte = encode_dtype_tag(self.dtype);
        if has_tel {
            dtype_byte |= RESULT_FLAG_STAGE_TELEMETRY;
        }
        if aux_slice.is_some() {
            dtype_byte |= RESULT_FLAG_AUX;
        }
        let aux_cap = aux_slice.map_or(0, |b| b.len().saturating_add(4));
        let mut out = Vec::with_capacity(
            96usize
                .saturating_add(self.payload.len())
                .saturating_add(aux_cap),
        );
        push_preamble(&mut out, RingFrameKind::LayerRangeResult);
        out.extend_from_slice(&self.request_id.to_le_bytes());
        out.extend_from_slice(&self.return_ticket.to_le_bytes());
        out.push(dtype_byte);
        out.extend_from_slice(&self.start_layer.to_le_bytes());
        out.extend_from_slice(&self.end_layer.to_le_bytes());
        out.extend_from_slice(&self.batch_tokens.to_le_bytes());
        out.extend_from_slice(&self.hidden_size.to_le_bytes());
        out.extend_from_slice(&self.device.to_le_bytes());
        if has_tel {
            stage_telemetry.push_wire(&mut out);
        }
        push_payload(&mut out, &self.payload)?;
        if let Some(aux) = aux_slice {
            push_payload(&mut out, aux)?;
        }
        Ok(out)
    }

    /// Decodes a `LayerRangeResult` frame and validates its exact payload byte length.
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] on malformed headers, shape mismatch, or trailing bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, RingStreamError> {
        Self::decode_with_telemetry(bytes).map(|(frame, _tel)| frame)
    }

    /// Decodes a `LayerRangeResult` frame along with any accumulated [`RingStageTelemetry`].
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] on malformed headers, shape mismatch, or trailing bytes.
    pub fn decode_with_telemetry(
        bytes: &[u8],
    ) -> Result<(Self, RingStageTelemetry), RingStreamError> {
        Self::decode_with_telemetry_and_aux(bytes).map(|(frame, tel, _aux)| (frame, tel))
    }

    /// Decodes a `LayerRangeResult` frame along with [`RingStageTelemetry`] and any optional `FLMA`
    /// auxiliary state payload bytes.
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] on malformed headers, shape mismatch, or trailing bytes.
    pub fn decode_with_telemetry_and_aux(
        bytes: &[u8],
    ) -> Result<(Self, RingStageTelemetry, Option<Vec<u8>>), RingStreamError> {
        let mut r = WireReader::new(bytes);
        let kind = r.read_preamble()?;
        if kind != RingFrameKind::LayerRangeResult {
            return Err(RingStreamError::Codec(format!(
                "expected LayerRangeResult, got {kind:?}"
            )));
        }
        let triple = decode_layer_range_result_body_with_telemetry_and_aux(&mut r)?;
        r.finish()?;
        Ok(triple)
    }
}

fn checked_activation_elem_count(
    batch_tokens: u32,
    hidden_size: u32,
) -> Result<usize, RingStreamError> {
    let b = usize::try_from(batch_tokens)
        .map_err(|_e| RingStreamError::Codec("batch_tokens overflow".to_owned()))?;
    let h = usize::try_from(hidden_size)
        .map_err(|_e| RingStreamError::Codec("hidden_size overflow".to_owned()))?;
    b.checked_mul(h)
        .ok_or_else(|| RingStreamError::Codec("batch_tokens * hidden_size overflow".to_owned()))
}

pub(super) fn decode_layer_range_result_body(
    r: &mut WireReader<'_>,
) -> Result<LayerRangeBinaryResultFrame, RingStreamError> {
    decode_layer_range_result_body_with_telemetry_and_aux(r).map(|(frame, _tel, _aux)| frame)
}

fn decode_layer_range_result_body_with_telemetry_and_aux(
    r: &mut WireReader<'_>,
) -> Result<
    (
        LayerRangeBinaryResultFrame,
        RingStageTelemetry,
        Option<Vec<u8>>,
    ),
    RingStreamError,
> {
    let request_id = r.read_u128("request_id")?;
    let return_ticket = r.read_u128("return_ticket")?;
    let dtype_byte = r.read_u8("dtype")?;
    let has_tel = dtype_byte & RESULT_FLAG_STAGE_TELEMETRY != 0;
    let has_aux = dtype_byte & RESULT_FLAG_AUX != 0;
    let dtype = decode_dtype_tag(dtype_byte & RESULT_DTYPE_MASK)?;
    let start_layer = r.read_u32("start_layer")?;
    let end_layer = r.read_u32("end_layer")?;
    let batch_tokens = r.read_u32("batch_tokens")?;
    let hidden_size = r.read_u32("hidden_size")?;
    let device = r.read_u32("device")?;
    let stage_telemetry = if has_tel {
        RingStageTelemetry::read_wire(r)?
    } else {
        RingStageTelemetry::default()
    };
    let payload = r.read_payload_slice()?;
    let expected = dtype.wire_byte_len(checked_activation_elem_count(batch_tokens, hidden_size)?);
    if payload.len() != expected {
        return Err(RingStreamError::Codec(format!(
            "LayerRangeResult payload holds {} B, expected {expected} B",
            payload.len()
        )));
    }
    let aux_bytes = if has_aux {
        Some(r.read_payload_slice()?.to_vec())
    } else {
        None
    };
    Ok((
        LayerRangeBinaryResultFrame {
            request_id,
            return_ticket,
            dtype,
            start_layer,
            end_layer,
            batch_tokens,
            hidden_size,
            device,
            payload: payload.to_vec(),
        },
        stage_telemetry,
        aux_bytes,
    ))
}
