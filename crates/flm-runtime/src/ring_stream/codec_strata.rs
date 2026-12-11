//! Serialization and zero-copy decoding for `RingBinaryForwardAckFrame`, `StrataBinaryForwardFrame`,
//! `StrataBinaryResultFrame`, `RingBinaryErrorFrame`, and unified `RingBinaryFrame` dispatch.

use super::{
    RingStreamError,
    codec::{
        MAX_WIRE_ERROR_MESSAGE_BYTES, MAX_WIRE_ERROR_MESSAGE_BYTES_U16, MAX_WIRE_SESSION_ID_BYTES,
        RingBinaryErrorFrame, RingBinaryForwardAckFrame, RingBinaryFrame, RingFrameKind,
        STRATA_FLAG_DIRECT_RETURN, STRATA_FLAG_KNOWN_MASK, STRATA_FLAG_SESSION_ID,
        StrataBinaryForwardFrame, StrataBinaryForwardView, StrataBinaryResultFrame, WireReader,
        decode_dtype_tag, decode_layer_range_forward_body, decode_layer_range_result_body,
        encode_dtype_tag, push_direct_return, push_hops, push_payload, push_preamble, push_u16_str,
    },
};

impl RingBinaryForwardAckFrame {
    /// Serializes a `LayerRangeForwardAck` frame (`24 B`).
    #[must_use]
    pub fn encode_layer_range(&self) -> Vec<u8> {
        self.encode_with_kind(RingFrameKind::LayerRangeForwardAck)
    }

    /// Serializes a `StrataForwardAck` frame (`24 B`).
    #[must_use]
    pub fn encode_strata(&self) -> Vec<u8> {
        self.encode_with_kind(RingFrameKind::StrataForwardAck)
    }

    fn encode_with_kind(self, kind: RingFrameKind) -> Vec<u8> {
        let mut out = Vec::with_capacity(24);
        push_preamble(&mut out, kind);
        out.extend_from_slice(&self.request_id.to_le_bytes());
        out.extend_from_slice(&self.ring_depth.to_le_bytes());
        out
    }

    /// Decodes either a `LayerRangeForwardAck` or `StrataForwardAck` frame.
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] if malformed or of another kind.
    pub fn decode(bytes: &[u8]) -> Result<(RingFrameKind, Self), RingStreamError> {
        let mut r = WireReader::new(bytes);
        let kind = r.read_preamble()?;
        if !matches!(
            kind,
            RingFrameKind::LayerRangeForwardAck | RingFrameKind::StrataForwardAck
        ) {
            return Err(RingStreamError::Codec(format!(
                "expected forward ack frame, got {kind:?}"
            )));
        }
        let ack = decode_ack_body(&mut r)?;
        r.finish()?;
        Ok((kind, ack))
    }
}

fn decode_ack_body(r: &mut WireReader<'_>) -> Result<RingBinaryForwardAckFrame, RingStreamError> {
    let request_id = r.read_u128("request_id")?;
    let ring_depth = r.read_u16("ring_depth")?;
    Ok(RingBinaryForwardAckFrame {
        request_id,
        ring_depth,
    })
}

impl StrataBinaryForwardFrame {
    /// Serializes this `Strata` forward frame into compact little-endian `FLMR` bytes.
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] when any string, hop list, or payload exceeds wire caps.
    pub fn encode(&self) -> Result<Vec<u8>, RingStreamError> {
        let mut flags = 0_u8;
        if self.session_id.is_some() {
            flags |= STRATA_FLAG_SESSION_ID;
        }
        if self.direct_return.is_some() {
            flags |= STRATA_FLAG_DIRECT_RETURN;
        }
        let mut out = Vec::with_capacity(64usize.saturating_add(self.payload.len()));
        push_preamble(&mut out, RingFrameKind::StrataForward);
        out.extend_from_slice(&self.request_id.to_le_bytes());
        out.extend_from_slice(&self.ring_depth.to_le_bytes());
        out.push(encode_dtype_tag(self.dtype));
        out.push(flags);
        out.extend_from_slice(&self.origin_start_layer.to_le_bytes());
        out.extend_from_slice(&self.start_layer.to_le_bytes());
        out.extend_from_slice(&self.end_layer.to_le_bytes());
        if let Some(ref sid) = self.session_id {
            push_u16_str(&mut out, sid, MAX_WIRE_SESSION_ID_BYTES, "session_id")?;
        }
        push_hops(&mut out, &self.downstream_hops)?;
        if let Some(ref ret) = self.direct_return {
            push_direct_return(&mut out, ret)?;
        }
        push_payload(&mut out, &self.payload)?;
        Ok(out)
    }

    /// Decodes a borrowed `StrataBinaryForwardView` without copying the `STSB` payload slice.
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] on malformed headers, empty payload, or trailing bytes.
    pub fn decode_view(bytes: &[u8]) -> Result<StrataBinaryForwardView<'_>, RingStreamError> {
        let mut r = WireReader::new(bytes);
        let kind = r.read_preamble()?;
        if kind != RingFrameKind::StrataForward {
            return Err(RingStreamError::Codec(format!(
                "expected StrataForward, got {kind:?}"
            )));
        }
        let view = decode_strata_forward_body(&mut r)?;
        r.finish()?;
        Ok(view)
    }

    /// Decodes an owned `StrataBinaryForwardFrame`.
    ///
    /// # Errors
    /// Propagates any [`Self::decode_view`] error.
    pub fn decode(bytes: &[u8]) -> Result<Self, RingStreamError> {
        Self::decode_view(bytes).map(StrataBinaryForwardView::into_owned)
    }
}

fn decode_strata_forward_body<'a>(
    r: &mut WireReader<'a>,
) -> Result<StrataBinaryForwardView<'a>, RingStreamError> {
    let request_id = r.read_u128("request_id")?;
    let ring_depth = r.read_u16("ring_depth")?;
    let dtype = decode_dtype_tag(r.read_u8("dtype")?)?;
    let flags = r.read_u8("flags")?;
    if flags & !STRATA_FLAG_KNOWN_MASK != 0 {
        return Err(RingStreamError::Codec(format!(
            "unknown StrataForward flags {flags:#04x}"
        )));
    }
    let origin_start_layer = r.read_u32("origin_start_layer")?;
    let start_layer = r.read_u32("start_layer")?;
    let end_layer = r.read_u32("end_layer")?;
    let session_id = if flags & STRATA_FLAG_SESSION_ID != 0 {
        Some(r.read_u16_str(MAX_WIRE_SESSION_ID_BYTES, "session_id")?)
    } else {
        None
    };
    let downstream_hops = r.read_hops()?;
    let direct_return = if flags & STRATA_FLAG_DIRECT_RETURN != 0 {
        Some(r.read_direct_return()?)
    } else {
        None
    };
    let payload = r.read_payload_slice()?;
    if payload.is_empty() {
        return Err(RingStreamError::Codec(
            "StrataForward payload must not be empty".to_owned(),
        ));
    }
    Ok(StrataBinaryForwardView {
        request_id,
        ring_depth,
        dtype,
        origin_start_layer,
        start_layer,
        end_layer,
        session_id,
        downstream_hops,
        direct_return,
        payload,
    })
}

impl StrataBinaryResultFrame {
    /// Serializes this `Strata` result frame into compact little-endian `FLMR` bytes.
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] if `payload` is empty or exceeds the wire cap.
    pub fn encode(&self) -> Result<Vec<u8>, RingStreamError> {
        if self.payload.is_empty() {
            return Err(RingStreamError::Codec(
                "StrataResult payload must not be empty".to_owned(),
            ));
        }
        let mut out = Vec::with_capacity(64usize.saturating_add(self.payload.len()));
        push_preamble(&mut out, RingFrameKind::StrataResult);
        out.extend_from_slice(&self.request_id.to_le_bytes());
        out.extend_from_slice(&self.return_ticket.to_le_bytes());
        out.push(encode_dtype_tag(self.dtype));
        out.extend_from_slice(&self.start_layer.to_le_bytes());
        out.extend_from_slice(&self.end_layer.to_le_bytes());
        out.extend_from_slice(&self.batch_tokens.to_le_bytes());
        out.extend_from_slice(&self.seq_pos.to_le_bytes());
        push_payload(&mut out, &self.payload)?;
        Ok(out)
    }

    /// Decodes a `StrataResult` frame.
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] on malformed headers, empty payload, or trailing bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, RingStreamError> {
        let mut r = WireReader::new(bytes);
        let kind = r.read_preamble()?;
        if kind != RingFrameKind::StrataResult {
            return Err(RingStreamError::Codec(format!(
                "expected StrataResult, got {kind:?}"
            )));
        }
        let frame = decode_strata_result_body(&mut r)?;
        r.finish()?;
        Ok(frame)
    }
}

fn decode_strata_result_body(
    r: &mut WireReader<'_>,
) -> Result<StrataBinaryResultFrame, RingStreamError> {
    let request_id = r.read_u128("request_id")?;
    let return_ticket = r.read_u128("return_ticket")?;
    let dtype = decode_dtype_tag(r.read_u8("dtype")?)?;
    let start_layer = r.read_u32("start_layer")?;
    let end_layer = r.read_u32("end_layer")?;
    let batch_tokens = r.read_u32("batch_tokens")?;
    let seq_pos = r.read_u32("seq_pos")?;
    let payload = r.read_payload_slice()?;
    if payload.is_empty() {
        return Err(RingStreamError::Codec(
            "StrataResult payload must not be empty".to_owned(),
        ));
    }
    Ok(StrataBinaryResultFrame {
        request_id,
        return_ticket,
        dtype,
        start_layer,
        end_layer,
        batch_tokens,
        seq_pos,
        payload: payload.to_vec(),
    })
}

impl RingBinaryErrorFrame {
    /// Serializes this error frame into little-endian `FLMR` bytes (truncating oversized text on a
    /// valid UTF-8 boundary bounded by [`MAX_WIRE_ERROR_MESSAGE_BYTES`]).
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let msg = truncate_utf8(&self.message, MAX_WIRE_ERROR_MESSAGE_BYTES);
        let len_u16 = u16::try_from(msg.len()).unwrap_or(MAX_WIRE_ERROR_MESSAGE_BYTES_U16);
        let mut out = Vec::with_capacity(42usize.saturating_add(msg.len()));
        push_preamble(&mut out, RingFrameKind::Error);
        out.extend_from_slice(&self.request_id.to_le_bytes());
        out.extend_from_slice(&self.return_ticket.to_le_bytes());
        out.extend_from_slice(&self.status_code.to_le_bytes());
        out.extend_from_slice(&len_u16.to_le_bytes());
        out.extend_from_slice(msg.as_bytes());
        out
    }

    /// Decodes a `RingBinaryErrorFrame`.
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] on malformed headers, invalid UTF-8, or trailing bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, RingStreamError> {
        let mut r = WireReader::new(bytes);
        let kind = r.read_preamble()?;
        if kind != RingFrameKind::Error {
            return Err(RingStreamError::Codec(format!(
                "expected Error frame, got {kind:?}"
            )));
        }
        let frame = decode_error_body(&mut r)?;
        r.finish()?;
        Ok(frame)
    }
}

fn truncate_utf8(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut cut = max_bytes;
    while cut > 0 && !text.is_char_boundary(cut) {
        cut = cut.saturating_sub(1);
    }
    text.get(..cut).unwrap_or("")
}

fn decode_error_body(r: &mut WireReader<'_>) -> Result<RingBinaryErrorFrame, RingStreamError> {
    let request_id = r.read_u128("request_id")?;
    let return_ticket = r.read_u128("return_ticket")?;
    let status_code = r.read_u16("status_code")?;
    let message = r.read_u16_str(MAX_WIRE_ERROR_MESSAGE_BYTES, "error.message")?;
    Ok(RingBinaryErrorFrame {
        request_id,
        return_ticket,
        status_code,
        message,
    })
}

impl RingBinaryFrame {
    /// Decodes any `FLMR` v1 binary frame into its typed [`RingBinaryFrame`] variant.
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] on any header, bounds, UTF-8, or trailing-byte violation.
    pub fn decode(bytes: &[u8]) -> Result<Self, RingStreamError> {
        let mut r = WireReader::new(bytes);
        let kind = r.read_preamble()?;
        let frame = match kind {
            RingFrameKind::LayerRangeForward => {
                Self::LayerRangeForward(decode_layer_range_forward_body(&mut r)?.into_owned())
            }
            RingFrameKind::LayerRangeResult => {
                Self::LayerRangeResult(decode_layer_range_result_body(&mut r)?)
            }
            RingFrameKind::LayerRangeForwardAck => {
                Self::LayerRangeForwardAck(decode_ack_body(&mut r)?)
            }
            RingFrameKind::StrataForward => {
                Self::StrataForward(decode_strata_forward_body(&mut r)?.into_owned())
            }
            RingFrameKind::StrataResult => Self::StrataResult(decode_strata_result_body(&mut r)?),
            RingFrameKind::StrataForwardAck => Self::StrataForwardAck(decode_ack_body(&mut r)?),
            RingFrameKind::Error => Self::Error(decode_error_body(&mut r)?),
            RingFrameKind::KeepAlive => Self::KeepAlive,
            RingFrameKind::GpuWake => Self::GpuWake(
                super::keepalive::RingBinaryGpuWakeFrame::decode_body(&mut r)?,
            ),
        };
        r.finish()?;
        Ok(frame)
    }
}
