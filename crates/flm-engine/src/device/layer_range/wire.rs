//! Wire activation codec, header names, and [`LayerRangeExecutor`] trait shared across
//! `flm-engine`, `flm-runtime`, and `flm-serve`.

use std::{sync::mpsc, time::Duration};

use flm_common::{Error, Result};

use super::{
    super::{
        LayerRange, RemoteLayerRangeRequest, RemoteLayerRangeResponse, RingHopSpec,
        layer_range_prefill::LayerRangeWorkerInfo,
    },
    aux_state::LayerRangeAuxiliaryState,
};

/// MIME type of the raw little-endian activation body.
pub const CONTENT_TYPE_OCTET_STREAM: &str = "application/octet-stream";
/// Request/response header naming the activation element type (`f16`, `bf16`, `f32`).
pub const HEADER_ACTIVATION_DTYPE: &str = "x-flm-activation-dtype";
/// Request/response header carrying the micro-batch token count `M`.
pub const HEADER_BATCH_TOKENS: &str = "x-flm-batch-tokens";
/// Request/response header carrying the hidden dimension `D`.
pub const HEADER_HIDDEN_SIZE: &str = "x-flm-hidden-size";
/// Request/response header carrying the inclusive starting layer index.
pub const HEADER_START_LAYER: &str = "x-flm-start-layer";
/// Request/response header carrying the exclusive ending layer index.
pub const HEADER_END_LAYER: &str = "x-flm-end-layer";
/// Request header carrying the starting sequence position (`0` starts a fresh KV sequence).
pub const HEADER_SEQ_POS: &str = "x-flm-seq-pos";
/// Response header carrying the device index that executed the range.
pub const HEADER_EXECUTED_DEVICE: &str = "x-flm-device";
/// Request header carrying the session ID for multi-session sequence isolation (`L148.B.2`).
pub const HEADER_FLM_SESSION: &str = "x-flm-session";
/// Request header carrying comma-separated micro-batch token IDs for per-layer token embeddings (`L162.E.1`).
pub const HEADER_FLM_TOKENS: &str = "x-flm-tokens";
/// Optional request header requesting per-token speculative KDA rollback snapshots (`"1"`).
pub const HEADER_FLM_SPEC_SNAPSHOTS: &str = "x-flm-spec-snapshots";
/// Canonical wire header value enabling [`HEADER_FLM_SPEC_SNAPSHOTS`].
pub const HEADER_FLM_SPEC_SNAPSHOTS_ENABLED: &str = "1";

/// Number of `f32` elements per `Q8_0` wire activation block (`32`).
pub const Q8_0_WIRE_BLOCK_ELEMS: usize = 32;

/// Wire size in bytes for one full 32-element `Q8_0` activation block (`2-byte f16 scale + 32 i8 quants = 34 B`).
pub const Q8_0_WIRE_BLOCK_BYTES: usize = 34;

/// Sentinel slot passed to [`LayerRangeExecutor::drop_checkpoint_slot`] to clear every slot for a session.
pub const CHECKPOINT_DROP_ALL_SLOTS: u16 = u16::MAX;

/// Maximum number of checkpoint slots retained per session on a worker (`2` rolling turns + `1` pinned prefix + `1` lap-overlap snapshot).
pub const MAX_CHECKPOINT_SLOTS_PER_SESSION: usize = 4;

/// Minimum end-to-end request timeout floor for head-initiated layer-range forwards (`120s`).
pub const LAYER_RANGE_HEAD_MIN_TIMEOUT: Duration = Duration::from_secs(120);
/// Base request timeout in seconds for multi-hop layer-range forwarding (`60s`).
pub const LAYER_RANGE_BASE_TIMEOUT_SECS: u64 = 60;
/// Additional timeout in seconds granted per active stage in a downstream chain (`20s`).
pub const LAYER_RANGE_PER_STAGE_TIMEOUT_SECS: u64 = 20;
/// Additional timeout in seconds granted per decoder layer executed across the chain (`4s`).
pub const LAYER_RANGE_PER_LAYER_TIMEOUT_SECS: u64 = 4;
/// Prefill batch token cap applied to the proportional `(layers * batch_tokens)` bonus (`32`).
pub const LAYER_RANGE_PREFILL_TOKEN_CAP: usize = 32;
/// Divisor converting `(total_layers * min(batch_tokens, 32))` into prefill bonus seconds (`4`).
pub const LAYER_RANGE_PREFILL_LAYER_TOKEN_DIVISOR: u64 = 4;
/// Maximum automatically scaled timeout in seconds (`1_200s` = `20` minutes).
pub const LAYER_RANGE_AUTO_MAX_TIMEOUT_SECS: u64 = 1_200;

/// Computes the per-request / per-lap layer-range timeout (`L203.F(5)`).
///
/// Covers `downstream_hops + 1` stages, `total_layers` decoder layers, and `batch_tokens`
/// tokens. Honors an explicit `[placement].worker_request_timeout_secs` override (`override_secs`)
/// when provided; otherwise scales monotonically with `(stages, total_layers, batch_tokens)` up to
/// [`LAYER_RANGE_AUTO_MAX_TIMEOUT_SECS`] so `64L` dense `13p` prefill receives `>= 600s` while
/// small decode hops retain tight fail-fast bounds.
#[must_use]
pub fn compute_layer_range_request_timeout(
    downstream_hops: usize,
    total_layers: usize,
    batch_tokens: usize,
    override_secs: Option<u64>,
    apply_head_floor: bool,
) -> Duration {
    if let Some(secs) = override_secs {
        let clamped = secs.clamp(1, flm_config::placement::MAX_WORKER_REQUEST_TIMEOUT_SECS);
        return Duration::from_secs(clamped);
    }
    let stages = downstream_hops.saturating_add(1) as u64;
    let layers = total_layers as u64;
    let prefill_bonus = if batch_tokens > 1 {
        let capped_tokens = batch_tokens.min(LAYER_RANGE_PREFILL_TOKEN_CAP) as u64;
        layers
            .saturating_mul(capped_tokens)
            .div_ceil(LAYER_RANGE_PREFILL_LAYER_TOKEN_DIVISOR)
    } else {
        0
    };
    let scaled_secs = LAYER_RANGE_BASE_TIMEOUT_SECS
        .saturating_add(LAYER_RANGE_PER_STAGE_TIMEOUT_SECS.saturating_mul(stages))
        .saturating_add(LAYER_RANGE_PER_LAYER_TIMEOUT_SECS.saturating_mul(layers))
        .saturating_add(prefill_bonus)
        .min(LAYER_RANGE_AUTO_MAX_TIMEOUT_SECS);
    let dur = Duration::from_secs(scaled_secs);
    if apply_head_floor {
        dur.max(LAYER_RANGE_HEAD_MIN_TIMEOUT)
    } else {
        dur
    }
}

/// Counts total decoder layers executed across an entry stage `[start_layer..end_layer)` and all
/// `downstream_hops`.
#[must_use]
pub fn total_chain_layers(
    start_layer: usize,
    end_layer: usize,
    downstream_hops: &[RingHopSpec],
) -> usize {
    let mut total = end_layer.saturating_sub(start_layer);
    for hop in downstream_hops {
        total = total.saturating_add(hop.end_layer.saturating_sub(hop.start_layer));
    }
    total
}

/// Element type of the activation tensor travelling over the wire.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum ActivationDType {
    /// IEEE-754 binary16.
    F16,
    /// Brain floating point 16.
    Bf16,
    /// IEEE-754 binary32 (lossless; the default).
    #[default]
    F32,
    /// Block-quantized 8-bit symmetric integer (`32` elements + `f16` scale = `34 B` per block, `L162.E.3`).
    #[serde(rename = "q8_0")]
    Q8_0,
}

impl ActivationDType {
    /// Canonical wire spelling of this element type.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
            Self::Q8_0 => "q8_0",
        }
    }

    /// Wire precision used for auxiliary state (`PLE` and donor KV deltas): keeps `F32`/`Bf16`/`F16`
    /// lossless/matching and promotes `Q8_0` to `Bf16` to avoid block-quantization drift on rotary K.
    #[must_use]
    pub const fn aux_wire_dtype(self) -> Self {
        match self {
            Self::Q8_0 => Self::Bf16,
            other => other,
        }
    }

    /// Parses the wire spelling produced by [`Self::as_str`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidDType`] for any other spelling.
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim() {
            "f16" => Ok(Self::F16),
            "bf16" => Ok(Self::Bf16),
            "f32" => Ok(Self::F32),
            "q8_0" => Ok(Self::Q8_0),
            other => Err(Error::InvalidDType(format!(
                "unsupported activation dtype '{other}'; expected 'f16', 'bf16', 'f32' or 'q8_0'"
            ))),
        }
    }

    /// Nominal bytes per scalar element on the wire (`1` for `Q8_0`, `2` for `F16`/`Bf16`, `4` for `F32`).
    /// For exact wire body byte length (including `Q8_0` block scales), use [`Self::wire_byte_len`].
    #[must_use]
    pub const fn bytes_per_element(self) -> usize {
        match self {
            Self::Q8_0 => 1,
            Self::F16 | Self::Bf16 => size_of::<u16>(),
            Self::F32 => size_of::<f32>(),
        }
    }

    /// Exact wire byte length required to encode `element_count` scalar values.
    #[must_use]
    pub const fn wire_byte_len(self, element_count: usize) -> usize {
        match self {
            Self::F16 | Self::Bf16 => element_count.saturating_mul(size_of::<u16>()),
            Self::F32 => element_count.saturating_mul(size_of::<f32>()),
            Self::Q8_0 => {
                let full_blocks = element_count.div_euclid(Q8_0_WIRE_BLOCK_ELEMS);
                let rem = element_count.rem_euclid(Q8_0_WIRE_BLOCK_ELEMS);
                let tail_bytes = if rem == 0 { 0 } else { size_of::<u16>() + rem };
                full_blocks
                    .saturating_mul(Q8_0_WIRE_BLOCK_BYTES)
                    .saturating_add(tail_bytes)
            }
        }
    }

    /// Appends `values` to `out` as little-endian bytes in this element type.
    pub fn encode(self, values: &[f32], out: &mut Vec<u8>) {
        out.reserve(self.wire_byte_len(values.len()));
        match self {
            Self::F16 => values
                .iter()
                .for_each(|&v| out.extend_from_slice(&half::f16::from_f32(v).to_le_bytes())),
            Self::Bf16 => values
                .iter()
                .for_each(|&v| out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes())),
            Self::F32 => values
                .iter()
                .for_each(|&v| out.extend_from_slice(&v.to_le_bytes())),
            Self::Q8_0 => super::super::layer_range_gpu::encode_q8_0_blocks(values, out),
        }
    }

    /// Decodes little-endian `bytes` in this element type into `out`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `bytes.len() != self.wire_byte_len(out.len())`.
    pub fn decode(self, bytes: &[u8], out: &mut [f32]) -> Result<()> {
        let expected = self.wire_byte_len(out.len());
        if bytes.len() != expected {
            return Err(Error::InvalidShape(format!(
                "activation body holds {} bytes but {} elements of {} require {expected}",
                bytes.len(),
                out.len(),
                self.as_str()
            )));
        }
        match self {
            Self::F16 => out
                .iter_mut()
                .zip(exact_chunks(bytes)?)
                .for_each(|(d, c)| *d = half::f16::from_le_bytes(*c).to_f32()),
            Self::Bf16 => out
                .iter_mut()
                .zip(exact_chunks(bytes)?)
                .for_each(|(d, c)| *d = half::bf16::from_le_bytes(*c).to_f32()),
            Self::F32 => out
                .iter_mut()
                .zip(exact_chunks(bytes)?)
                .for_each(|(d, c)| *d = f32::from_le_bytes(*c)),
            Self::Q8_0 => super::super::layer_range_gpu::decode_q8_0_blocks(bytes, out)?,
        }
        Ok(())
    }
}

/// Splits `bytes` into `N`-byte element chunks, rejecting a ragged tail.
fn exact_chunks<const N: usize>(bytes: &[u8]) -> Result<&[[u8; N]]> {
    let (chunks, rest) = bytes.as_chunks::<N>();
    if rest.is_empty() {
        Ok(chunks)
    } else {
        Err(Error::InvalidShape(format!(
            "activation body length {} is not a multiple of the {N}-byte element size",
            bytes.len()
        )))
    }
}

/// Typed header set accompanying a raw activation body on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerRangeWireHeader {
    /// Element type of the body.
    pub dtype: ActivationDType,
    /// Micro-batch token count `M`.
    pub batch_tokens: usize,
    /// Hidden dimension `D`.
    pub hidden_size: usize,
    /// Inclusive starting layer index.
    pub start_layer: usize,
    /// Exclusive ending layer index.
    pub end_layer: usize,
    /// Starting sequence position for KV indexing (`0` starts a fresh sequence).
    pub seq_pos: usize,
}

impl LayerRangeWireHeader {
    /// Builds the header describing `req` when its activation is sent as `dtype`.
    #[must_use]
    pub const fn for_request(req: &RemoteLayerRangeRequest, dtype: ActivationDType) -> Self {
        Self {
            dtype,
            batch_tokens: req.batch_tokens,
            hidden_size: req.hidden_size,
            start_layer: req.start_layer,
            end_layer: req.end_layer,
            seq_pos: req.seq_pos,
        }
    }

    /// Number of activation elements described by this header (`M * D`).
    #[must_use]
    pub const fn element_count(&self) -> usize {
        self.batch_tokens.saturating_mul(self.hidden_size)
    }

    /// Exact wire byte length of the activation body described by this header.
    #[must_use]
    pub const fn wire_byte_len(&self) -> usize {
        self.dtype.wire_byte_len(self.element_count())
    }

    /// Encodes `hidden_state` as the little-endian body matching this header.
    #[must_use]
    pub fn encode_body(&self, hidden_state: &[f32]) -> Vec<u8> {
        let mut body = Vec::new();
        self.dtype.encode(hidden_state, &mut body);
        body
    }

    /// Decodes a raw body into a typed [`RemoteLayerRangeRequest`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if the body length does not match `self.wire_byte_len()`.
    pub fn decode_request(&self, body: &[u8]) -> Result<RemoteLayerRangeRequest> {
        let mut hidden_state = vec![0.0_f32; self.element_count()];
        self.dtype.decode(body, &mut hidden_state)?;
        Ok(RemoteLayerRangeRequest {
            start_layer: self.start_layer,
            end_layer: self.end_layer,
            seq_pos: self.seq_pos,
            batch_tokens: self.batch_tokens,
            hidden_size: self.hidden_size,
            hidden_state,
            session_id: None,
            tokens: None,
            capture_speculative_snapshots: false,
        })
    }
}

/// Executes contiguous transformer layer ranges over a host-resident residual activation.
pub trait LayerRangeExecutor: Send + Sync + std::fmt::Debug {
    /// The layer range this executor is able to run.
    fn served_range(&self) -> LayerRange;

    /// Runs `[req.start_layer, req.end_layer)` over `req.hidden_state`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on a `hidden_size` / `batch_tokens` / body mismatch,
    /// [`Error::InvalidArgument`] when the requested range or sequence position is not
    /// servable, and any transport or compute error of the concrete executor.
    fn forward_layer_range(
        &self,
        req: &RemoteLayerRangeRequest,
    ) -> Result<RemoteLayerRangeResponse>;

    /// Runs `[req.start_layer, req.end_layer)` over `req.hidden_state` carrying optional cross-shard
    /// auxiliary state (Gemma-4 donor KV deltas and precomputed `PLE` slices) and returning both
    /// the updated residual activation and any auxiliary state needed by downstream shards.
    ///
    /// # Errors
    /// Propagates any validation, auxiliary state, transport, or compute error.
    fn forward_layer_range_with_aux(
        &self,
        req: &RemoteLayerRangeRequest,
        aux: &LayerRangeAuxiliaryState,
    ) -> Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)> {
        let resp = self.forward_layer_range(req)?;
        Ok((resp, aux.clone()))
    }

    /// Returns a [`RingHopSpec`] when this executor represents a remote HTTP peer that can
    /// participate in peer-to-peer daisy-chained ring forwarding (`L162.F.1`).
    fn ring_hop_spec(&self, _start_layer: usize, _end_layer: usize) -> Option<RingHopSpec> {
        None
    }

    /// Executes `[req.start_layer, req.end_layer)` on this executor and forwards the resulting
    /// activation directly through `downstream_hops` in a peer-to-peer ring (`L162.F.1`).
    ///
    /// # Errors
    /// Returns [`Error`] if local execution or any downstream hop fails.
    fn forward_layer_range_chain(
        &self,
        req: &RemoteLayerRangeRequest,
        downstream_hops: &[RingHopSpec],
    ) -> Result<RemoteLayerRangeResponse> {
        if !downstream_hops.is_empty() {
            return Err(Error::InvalidArgument(
                "executor does not support downstream ring forwarding".to_owned(),
            ));
        }
        self.forward_layer_range(req)
    }

    /// Executes `[req.start_layer, req.end_layer)` with cross-shard auxiliary state and forwards
    /// both activation and updated auxiliary state through `downstream_hops`.
    ///
    /// # Errors
    /// Returns [`Error`] if local execution or any downstream hop fails.
    fn forward_layer_range_chain_with_aux(
        &self,
        req: &RemoteLayerRangeRequest,
        aux: &LayerRangeAuxiliaryState,
        downstream_hops: &[RingHopSpec],
    ) -> Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)> {
        if !downstream_hops.is_empty() {
            if aux.is_empty() {
                return Ok((
                    self.forward_layer_range_chain(req, downstream_hops)?,
                    LayerRangeAuxiliaryState::default(),
                ));
            }
            return Err(Error::InvalidArgument(
                "executor does not support downstream ring forwarding with auxiliary state"
                    .to_owned(),
            ));
        }
        self.forward_layer_range_with_aux(req, aux)
    }

    /// Executes `requests` back-to-back as a pipelined ring wavefront through `downstream_hops`.
    ///
    /// # Errors
    /// Returns [`Error`] if local execution or any downstream hop fails.
    fn forward_layer_range_chain_wavefront(
        &self,
        requests: &[RemoteLayerRangeRequest],
        downstream_hops: &[RingHopSpec],
    ) -> Result<Vec<RemoteLayerRangeResponse>> {
        let mut out = Vec::with_capacity(requests.len());
        for req in requests {
            out.push(self.forward_layer_range_chain(req, downstream_hops)?);
        }
        Ok(out)
    }

    /// Executes `(req, aux)` micro-batches back-to-back as a pipelined ring wavefront.
    ///
    /// # Errors
    /// Returns [`Error`] if local execution or any downstream hop fails.
    fn forward_layer_range_chain_wavefront_with_aux(
        &self,
        requests: &[(RemoteLayerRangeRequest, LayerRangeAuxiliaryState)],
        downstream_hops: &[RingHopSpec],
    ) -> Result<Vec<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)>> {
        if requests.iter().all(|(_, aux)| aux.is_empty()) {
            let bare: Vec<RemoteLayerRangeRequest> =
                requests.iter().map(|(req, _)| req.clone()).collect();
            let resps = self.forward_layer_range_chain_wavefront(&bare, downstream_hops)?;
            return Ok(resps
                .into_iter()
                .map(|r| (r, LayerRangeAuxiliaryState::default()))
                .collect());
        }
        let mut out = Vec::with_capacity(requests.len());
        for (req, aux) in requests {
            out.push(self.forward_layer_range_chain_with_aux(req, aux, downstream_hops)?);
        }
        Ok(out)
    }

    /// Streams ordered micro-batches from `rx` concurrently into `downstream_hops` as each upstream
    /// stage finishes, collecting responses in exact input order.
    ///
    /// # Errors
    /// Returns [`Error`] if local execution or any downstream hop fails.
    fn forward_layer_range_chain_wavefront_stream(
        &self,
        rx: mpsc::Receiver<RemoteLayerRangeRequest>,
        expected_count: usize,
        downstream_hops: &[RingHopSpec],
    ) -> Result<Vec<RemoteLayerRangeResponse>> {
        let mut requests = Vec::with_capacity(expected_count);
        for req in rx {
            requests.push(req);
        }
        self.forward_layer_range_chain_wavefront(&requests, downstream_hops)
    }

    /// Streams ordered `(req, aux)` micro-batches from `rx` concurrently into `downstream_hops`.
    ///
    /// # Errors
    /// Returns [`Error`] if local execution or any downstream hop fails.
    fn forward_layer_range_chain_wavefront_stream_with_aux(
        &self,
        rx: mpsc::Receiver<(RemoteLayerRangeRequest, LayerRangeAuxiliaryState)>,
        expected_count: usize,
        downstream_hops: &[RingHopSpec],
    ) -> Result<Vec<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)>> {
        let mut requests = Vec::with_capacity(expected_count);
        for item in rx {
            requests.push(item);
        }
        self.forward_layer_range_chain_wavefront_with_aux(&requests, downstream_hops)
    }

    /// Returns `true` when this executor manages one or more hot-standby failover replicas.
    fn has_standby_replicas(&self) -> bool {
        false
    }

    /// Returns live shard coverage and session capacity telemetry when backed by a local worker.
    fn worker_info(&self) -> Option<LayerRangeWorkerInfo> {
        None
    }

    /// Returns the fitted maximum context length (in tokens) enforced by this executor, if known.
    fn fitted_max_context(&self) -> Option<usize> {
        None
    }

    /// Evaluates final `RMSNorm` + `lm_head` (+ optional `softcap`) on GPU when this executor
    /// hosts a GPU-resident `lm_head` matching `model_instance_id`.
    ///
    /// Returns `Ok(true)` when GPU evaluation ran, `Ok(false)` when unavailable.
    ///
    /// # Errors
    /// Returns [`Error`] on shape mismatch or GPU compute/readback failure.
    fn evaluate_head_gpu(
        &self,
        _model_instance_id: u64,
        _hidden: &[f32],
        _batch_tokens: usize,
        _all_steps: bool,
        _out_logits: &mut [f32],
    ) -> Result<bool> {
        Ok(false)
    }

    /// Snapshots this worker's active layer-range state and committed `seq_pos` into `slot`.
    ///
    /// # Errors
    /// Returns [`Error`] if the session does not exist, the mutex is poisoned, or device state readback fails.
    fn save_checkpoint_slot(&self, _session_id: Option<&str>, _slot: u16) -> Result<()> {
        Ok(())
    }

    /// Restores this worker's active layer-range state and committed `seq_pos` from `slot`.
    ///
    /// Returns `Ok(true)` when a matching checkpoint existed and was restored, or `Ok(false)` on miss.
    ///
    /// # Errors
    /// Returns [`Error`] if the stored checkpoint fails state-signature validation or device sync fails.
    fn load_checkpoint_slot(&self, _session_id: Option<&str>, _slot: u16) -> Result<bool> {
        Ok(false)
    }

    /// Drops checkpoint `slot` for `session_id`, or every slot when `slot == CHECKPOINT_DROP_ALL_SLOTS`.
    ///
    /// # Errors
    /// Returns [`Error`] if the session mutex is poisoned or remote transport fails.
    fn drop_checkpoint_slot(&self, _session_id: Option<&str>, _slot: u16) -> Result<()> {
        Ok(())
    }

    /// Rolls back `session_id`'s KV and recurrent state to `seq_pos`.
    ///
    /// # Errors
    /// Returns [`Error`] if `seq_pos` exceeds active length or rollback fails.
    fn rollback_session(&self, _session_id: Option<&str>, _seq_pos: usize) -> Result<()> {
        Ok(())
    }

    /// Resets `session_id`'s KV and recurrent state back to position `0`.
    ///
    /// # Errors
    /// Returns [`Error`] if resetting session state fails.
    fn reset_session(&self, _session_id: Option<&str>) -> Result<()> {
        Ok(())
    }

    /// Clears staged in-band control directives for `session_id`.
    fn clear_pending_control(&self, _session_id: Option<&str>) {}

    /// Marks the next forward request for `session_id` as a speculative verification batch.
    fn queue_spec_verify(&self, _session_id: Option<&str>) {}

    /// Returns `true` when this executor has opt-in GPU pre-wake enabled (`false` by default).
    fn is_gpu_prewake_enabled(&self) -> bool {
        false
    }

    /// Submits an opt-in bounded GPU pre-wake probe (`budget_ms` clamped to `1..=35` ms) when explicitly enabled.
    ///
    /// Disabled by default for mobile battery safety; returns `false` with zero GPU work when disabled.
    fn prewake_gpu(&self, _budget_ms: u16) -> bool {
        false
    }

    /// Returns the most recent `(lap_ms, worker_compute_ms)` hop timing sample when available.
    fn latest_network_share(&self) -> Option<(f32, f32)> {
        None
    }
}
