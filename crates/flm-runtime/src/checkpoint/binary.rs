//! Zero-copy skeleton decomposition and compact binary serialization for [`ContextCheckpoint`].

use flm_model::modules::gqa::PrefixWindowMeta;

use super::{ContextCheckpoint, FullAttentionKvSnapshot, LayerCheckpointState};

/// Binary magic header for compact `ContextCheckpoint` disk files.
const CHECKPOINT_BINARY_MAGIC: &[u8; 8] = b"FLMCKPT1";
const HEADER_LEN_OFFSET: usize = 8;
const HEADER_PAYLOAD_OFFSET: usize = 16;

impl ContextCheckpoint {
    /// Decompose `self` into a metadata-only skeleton (with empty `Vec<f32>` fields),
    /// the element count of each `Vec<f32>` in deterministic traversal order, and
    /// borrowed `&[f32]` slices for zero-copy binary serialization.
    #[must_use]
    pub fn to_skeleton_and_f32_slices<'a>(&'a self) -> (Self, Vec<usize>, Vec<&'a [f32]>) {
        let mut lengths = Vec::new();
        let mut slices: Vec<&'a [f32]> = Vec::new();
        let mut push_slice = |s: &'a [f32]| {
            lengths.push(s.len());
            slices.push(s);
        };
        push_slice(&self.logits);
        push_slice(&self.last_hidden);
        push_slice(&self.h);
        let layer_m_in = self
            .layer_m_in
            .iter()
            .map(|m| {
                push_slice(m);
                Vec::new()
            })
            .collect();
        let layers = self
            .layers
            .iter()
            .map(|layer| match layer {
                LayerCheckpointState::FullAttention => LayerCheckpointState::FullAttention,
                LayerCheckpointState::Kda {
                    conv_q,
                    conv_k,
                    conv_v,
                    ssm,
                } => {
                    push_slice(conv_q);
                    push_slice(conv_k);
                    push_slice(conv_v);
                    push_slice(ssm);
                    LayerCheckpointState::Kda {
                        conv_q: Vec::new(),
                        conv_k: Vec::new(),
                        conv_v: Vec::new(),
                        ssm: Vec::new(),
                    }
                }
                LayerCheckpointState::SwaRing {
                    meta,
                    k,
                    k_v_len,
                    v,
                } => {
                    push_slice(&meta.k_entries);
                    push_slice(&meta.v_entries);
                    push_slice(k);
                    push_slice(v);
                    LayerCheckpointState::SwaRing {
                        meta: PrefixWindowMeta {
                            window_start: meta.window_start,
                            logical_len: meta.logical_len,
                            window: meta.window,
                            k_entries: Vec::new(),
                            v_entries: Vec::new(),
                        },
                        k: Vec::new(),
                        k_v_len: *k_v_len,
                        v: Vec::new(),
                    }
                }
                LayerCheckpointState::RecurrentBytes { bytes } => {
                    LayerCheckpointState::RecurrentBytes {
                        bytes: bytes.clone(),
                    }
                }
            })
            .collect();
        let attention_kv = self
            .attention_kv
            .iter()
            .map(|kv| match kv {
                FullAttentionKvSnapshot::None => FullAttentionKvSnapshot::None,
                FullAttentionKvSnapshot::Gqa {
                    k,
                    v,
                    len,
                    kv_heads,
                    head_dim,
                    max_seq_len,
                    precision,
                } => {
                    push_slice(k);
                    push_slice(v);
                    FullAttentionKvSnapshot::Gqa {
                        k: Vec::new(),
                        v: Vec::new(),
                        len: *len,
                        kv_heads: *kv_heads,
                        head_dim: *head_dim,
                        max_seq_len: *max_seq_len,
                        precision: *precision,
                    }
                }
                FullAttentionKvSnapshot::Mla {
                    pages,
                    remainder,
                    dims,
                    precision,
                } => {
                    let empty_pages = pages
                        .iter()
                        .map(|p| {
                            push_slice(p);
                            Vec::new()
                        })
                        .collect();
                    push_slice(remainder);
                    FullAttentionKvSnapshot::Mla {
                        pages: empty_pages,
                        remainder: Vec::new(),
                        dims: *dims,
                        precision: *precision,
                    }
                }
            })
            .collect();
        let skeleton = Self {
            position: self.position,
            prefix_hash: self.prefix_hash,
            token_prefix: self.token_prefix.clone(),
            logits: Vec::new(),
            last_hidden: Vec::new(),
            h: Vec::new(),
            prev_topk: self.prev_topk.clone(),
            prev_prev_topk: self.prev_prev_topk.clone(),
            layer_m_in,
            layers,
            attention_kv,
        };
        (skeleton, lengths, slices)
    }

    /// Rehydrate `Vec<f32>` fields of a skeleton [`ContextCheckpoint`] from `lengths` and raw `f32` bytes.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if `lengths` or `raw_f32_bytes` is truncated or has trailing data.
    pub fn hydrate_from_f32_bytes(
        &mut self,
        lengths: &[usize],
        mut raw_f32_bytes: &[u8],
    ) -> flm_common::Result<()> {
        let mut len_iter = lengths.iter().copied();
        let mut take_vec = |dst: &mut Vec<f32>| -> flm_common::Result<()> {
            let count = len_iter.next().ok_or_else(|| {
                flm_common::Error::Compute(
                    "Truncated ContextCheckpoint f32 length table".to_owned(),
                )
            })?;
            let byte_len = count.checked_mul(size_of::<f32>()).ok_or_else(|| {
                flm_common::Error::Compute(
                    "Overflow in ContextCheckpoint f32 byte length".to_owned(),
                )
            })?;
            let chunk = raw_f32_bytes.get(..byte_len).ok_or_else(|| {
                flm_common::Error::Compute(
                    "Truncated ContextCheckpoint f32 binary payload".to_owned(),
                )
            })?;
            raw_f32_bytes = raw_f32_bytes.get(byte_len..).unwrap_or(&[]);
            *dst = bytemuck::pod_collect_to_vec::<u8, f32>(chunk);
            Ok(())
        };
        take_vec(&mut self.logits)?;
        take_vec(&mut self.last_hidden)?;
        take_vec(&mut self.h)?;
        for m in &mut self.layer_m_in {
            take_vec(m)?;
        }
        for layer in &mut self.layers {
            match layer {
                LayerCheckpointState::FullAttention
                | LayerCheckpointState::RecurrentBytes { .. } => {}
                LayerCheckpointState::Kda {
                    conv_q,
                    conv_k,
                    conv_v,
                    ssm,
                } => {
                    take_vec(conv_q)?;
                    take_vec(conv_k)?;
                    take_vec(conv_v)?;
                    take_vec(ssm)?;
                }
                LayerCheckpointState::SwaRing { meta, k, v, .. } => {
                    take_vec(&mut meta.k_entries)?;
                    take_vec(&mut meta.v_entries)?;
                    take_vec(k)?;
                    take_vec(v)?;
                }
            }
        }
        for kv in &mut self.attention_kv {
            match kv {
                FullAttentionKvSnapshot::None => {}
                FullAttentionKvSnapshot::Gqa { k, v, .. } => {
                    take_vec(k)?;
                    take_vec(v)?;
                }
                FullAttentionKvSnapshot::Mla {
                    pages, remainder, ..
                } => {
                    for p in pages {
                        take_vec(p)?;
                    }
                    take_vec(remainder)?;
                }
            }
        }
        if len_iter.next().is_some() || !raw_f32_bytes.is_empty() {
            return Err(flm_common::Error::Compute(
                "Trailing bytes in ContextCheckpoint binary payload".to_owned(),
            ));
        }
        Ok(())
    }

    /// Pack this [`ContextCheckpoint`] into a compact binary envelope (`CHECKPOINT_BINARY_MAGIC` + JSON skeleton + raw `f32` bytes).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if skeleton serialization fails.
    pub fn pack_binary(&self) -> flm_common::Result<Vec<u8>> {
        let (skeleton, lengths, slices) = self.to_skeleton_and_f32_slices();
        let header_json = serde_json::to_vec(&(skeleton, lengths)).map_err(|e| {
            flm_common::Error::Compute(format!("Failed to serialize ContextCheckpoint header: {e}"))
        })?;
        let f32_byte_len: usize = slices.iter().map(|s| size_of_val(*s)).sum();
        let mut out = Vec::with_capacity(HEADER_PAYLOAD_OFFSET + header_json.len() + f32_byte_len);
        out.extend_from_slice(CHECKPOINT_BINARY_MAGIC);
        out.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_json);
        for slice in slices {
            out.extend_from_slice(bytemuck::cast_slice::<f32, u8>(slice));
        }
        Ok(out)
    }

    /// Unpack a [`ContextCheckpoint`] from either a compact binary envelope (`CHECKPOINT_BINARY_MAGIC`) or legacy JSON.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if deserialization fails.
    pub fn unpack_binary_or_json(bytes: &[u8]) -> flm_common::Result<Self> {
        if bytes.starts_with(CHECKPOINT_BINARY_MAGIC) {
            let len_bytes: [u8; 8] = bytes
                .get(HEADER_LEN_OFFSET..HEADER_PAYLOAD_OFFSET)
                .and_then(|s| match s.try_into() {
                    Ok(arr) => Some(arr),
                    Err(err) => {
                        tracing::debug!(
                            error = %err,
                            "ContextCheckpoint header length slice conversion failed"
                        );
                        None
                    }
                })
                .ok_or_else(|| {
                    flm_common::Error::Compute(
                        "Truncated ContextCheckpoint binary header".to_owned(),
                    )
                })?;
            let header_len = usize::try_from(u64::from_le_bytes(len_bytes)).map_err(|e| {
                flm_common::Error::Compute(format!("Invalid ContextCheckpoint header length: {e}"))
            })?;
            let header_end = HEADER_PAYLOAD_OFFSET
                .checked_add(header_len)
                .ok_or_else(|| {
                    flm_common::Error::Compute(
                        "Overflow in ContextCheckpoint header end".to_owned(),
                    )
                })?;
            let header_slice = bytes
                .get(HEADER_PAYLOAD_OFFSET..header_end)
                .ok_or_else(|| {
                    flm_common::Error::Compute(
                        "Truncated ContextCheckpoint JSON skeleton header".to_owned(),
                    )
                })?;
            let (mut ckpt, lengths): (Self, Vec<usize>) = serde_json::from_slice(header_slice)
                .map_err(|e| {
                    flm_common::Error::Compute(format!(
                        "Failed to deserialize ContextCheckpoint skeleton: {e}"
                    ))
                })?;
            let raw_f32_bytes = bytes.get(header_end..).unwrap_or(&[]);
            ckpt.hydrate_from_f32_bytes(&lengths, raw_f32_bytes)?;
            return Ok(ckpt);
        }
        serde_json::from_slice(bytes).map_err(|err| {
            flm_common::Error::Compute(format!("Failed to deserialize disk anchor: {err}"))
        })
    }
}
