//! Device-resident `ResidualGateCascade` execution and lookahead buffers (`L103.D.1`).
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use flm_common::Error;
use flm_model::{
    model::Model,
    modules::prerouter::{LayerLookaheadCandidates, ResidualGateCascade},
};
use flm_ops::kernels::prerouter::compile_residual_gate_lookahead_kernel;
use gpu_compute::{CommandStream, ComputeDevice, ComputeKernel, TypedBuffer, dispatch::Dispatch};

use crate::{
    prerouter_device::{CascadeLookaheadParams, compute_err},
    state::SessionState,
};

const DEFAULT_CASCADE_PROBE_VAL: f32 = 0.01;
const BF16_PAIR_LEN: usize = 2;
const BF16_SECOND_LANE_IDX: usize = 1;
const BF16_HIGH_HALF_SHIFT_BITS: u32 = 16;
const BF16_ZERO_WORD: u32 = 0;
const MIN_CASCADE_BUF_LEN: usize = 1;
const EMPTY_PROB_SENTINEL: f32 = 0.0;
const EMPTY_TOP_M_SENTINEL: u32 = 0;

/// Immutable device-resident `ResidualGateCascade` weights and lookahead kernel (`L184.A`).
///
/// Shared across concurrent [`GpuDecodeState`](crate::gpu_decode_state::GpuDecodeState) slots.
#[derive(Debug)]
pub struct SharedResidualGateCascadeWeights {
    /// Compute device owning the shared cascade weight buffers and kernel.
    pub device: Arc<dyn ComputeDevice>,
    /// Host-side `ResidualGateCascade` weights and configuration.
    pub cascade: ResidualGateCascade,
    /// Stacked pre-MLP `RMSNorm` weights (`[num_layers, hidden_dim]`).
    pub rms_norm_weights_buf: TypedBuffer<f32>,
    /// Stacked `bf16` router gate weights packed as `u32` pairs (`[num_layers, num_experts, hidden_dim / 2]`).
    pub cascade_gate_weights_buf: TypedBuffer<u32>,
    /// Compiled `residual_gate_lookahead` GPU kernel.
    pub kernel: Arc<dyn ComputeKernel>,
    init_top_candidates: Vec<(usize, Vec<usize>)>,
    init_probs: Vec<f32>,
    init_top_m: Vec<u32>,
}

impl SharedResidualGateCascadeWeights {
    /// Build and upload immutable `SharedResidualGateCascadeWeights` if `model` has MoE layers in `1..=7` (`L184.A`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation, kernel compilation, or initial lookahead evaluation fails.
    pub fn from_model(
        device: &Arc<dyn ComputeDevice>,
        model: &Model,
    ) -> flm_common::Result<Option<Self>> {
        let Some(cascade) = build_residual_gate_cascade_for_model(model) else {
            return Ok(None);
        };
        let (num_layers, hidden_dim, num_experts, m_early) = (
            cascade.layers.len(),
            cascade.hidden_dim,
            cascade.num_experts,
            cascade.m_early,
        );
        let mut rms_weights = Vec::with_capacity(num_layers * hidden_dim);
        let mut packed_gate_u32 =
            Vec::with_capacity((num_layers * num_experts * hidden_dim).div_ceil(BF16_PAIR_LEN));
        for layer in &cascade.layers {
            rms_weights.extend_from_slice(&layer.rms_norm_weight);
            for pair in layer.gate_weight_bf16.chunks(BF16_PAIR_LEN) {
                let lo = match pair.first() {
                    Some(&v) => u32::from(v),
                    None => BF16_ZERO_WORD,
                };
                let hi = match pair.get(BF16_SECOND_LANE_IDX) {
                    Some(&v) => u32::from(v),
                    None => BF16_ZERO_WORD,
                };
                packed_gate_u32.push(lo | (hi << BF16_HIGH_HALF_SHIFT_BITS));
            }
        }
        let alloc = device.as_ref();
        let default_probe = vec![DEFAULT_CASCADE_PROBE_VAL; hidden_dim.max(MIN_CASCADE_BUF_LEN)];
        let init_cands = cascade
            .evaluate_layer0_lookahead(&default_probe)
            .map_err(|e| Error::Compute(format!("cascade initial evaluate: {e}")))?;
        let mut init_probs =
            Vec::with_capacity((num_layers * num_experts).max(MIN_CASCADE_BUF_LEN));
        let mut init_top_m = Vec::with_capacity((num_layers * m_early).max(MIN_CASCADE_BUF_LEN));
        let mut init_top_candidates = Vec::with_capacity(init_cands.len());
        for cand in &init_cands {
            init_probs.extend_from_slice(&cand.probabilities);
            for &idx in &cand.top_candidates {
                let idx_u32 =
                    u32::try_from(idx).map_err(|e| compute_err("cascade init top_m", &e))?;
                init_top_m.push(idx_u32);
            }
            init_top_candidates.push((cand.layer_idx, cand.top_candidates.clone()));
        }
        if init_probs.is_empty() {
            init_probs.push(EMPTY_PROB_SENTINEL);
        }
        if init_top_m.is_empty() {
            init_top_m.push(EMPTY_TOP_M_SENTINEL);
        }
        Ok(Some(Self {
            device: Arc::clone(device),
            rms_norm_weights_buf: TypedBuffer::storage_from(alloc, &rms_weights)
                .map_err(|e| compute_err("cascade rms_norm_weights_buf", &e))?,
            cascade_gate_weights_buf: TypedBuffer::storage_from(alloc, &packed_gate_u32)
                .map_err(|e| compute_err("cascade_gate_weights_buf", &e))?,
            kernel: compile_residual_gate_lookahead_kernel(alloc)?,
            cascade,
            init_top_candidates,
            init_probs,
            init_top_m,
        }))
    }

    /// Total device buffer bytes owned by this shared immutable cascade weight bundle (`L184.A`).
    #[must_use]
    pub const fn immutable_buffer_bytes(&self) -> u64 {
        self.rms_norm_weights_buf
            .size_bytes()
            .saturating_add(self.cascade_gate_weights_buf.size_bytes())
    }
}

/// Per-session `ResidualGateCascade` lookahead buffers backed by [`SharedResidualGateCascadeWeights`].
///
/// Evaluates Layer-0 (`h_0 -> L_1..L_3`) and Layer-3 (`h_3 -> L_4..L_7`) MoE lookahead (`L103.D.1`, `L184.A`).
#[derive(Debug)]
pub struct DeviceResidualGateCascade {
    shared: Arc<SharedResidualGateCascadeWeights>,
    /// Scratch probe hidden-state buffer (`[hidden_dim]`) for synchronous GPU lookahead evaluation.
    pub probe_h_buf: TypedBuffer<f32>,
    /// Output softmax probabilities buffer (`[num_layers, num_experts]`).
    pub out_probs_buf: TypedBuffer<f32>,
    /// Output top-`M_early` expert indices buffer (`[num_layers, m_early]`).
    pub out_top_m_early_buf: TypedBuffer<u32>,
    aux_stream: Mutex<CommandStream>,
}

impl std::ops::Deref for DeviceResidualGateCascade {
    type Target = SharedResidualGateCascadeWeights;

    fn deref(&self) -> &Self::Target {
        &self.shared
    }
}

impl DeviceResidualGateCascade {
    /// Allocate per-session mutable cascade output and probe scratch buffers backed by `shared` (`L184.A`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if scratch buffer allocation fails.
    pub fn from_shared(shared: Arc<SharedResidualGateCascadeWeights>) -> flm_common::Result<Self> {
        let alloc = shared.device.as_ref();
        let default_probe =
            vec![DEFAULT_CASCADE_PROBE_VAL; shared.cascade.hidden_dim.max(MIN_CASCADE_BUF_LEN)];
        let probe_h_buf = TypedBuffer::storage_from(alloc, &default_probe)
            .map_err(|e| compute_err("cascade probe_h_buf", &e))?;
        let out_probs_buf = TypedBuffer::storage_from(alloc, &shared.init_probs)
            .map_err(|e| compute_err("cascade out_probs_buf", &e))?;
        let out_top_m_early_buf = TypedBuffer::storage_from(alloc, &shared.init_top_m)
            .map_err(|e| compute_err("cascade out_top_m_early_buf", &e))?;
        let aux_stream = Mutex::new(CommandStream::new(Arc::clone(&shared.device)));
        Ok(Self {
            shared,
            probe_h_buf,
            out_probs_buf,
            out_top_m_early_buf,
            aux_stream,
        })
    }

    /// Build and upload `DeviceResidualGateCascade` if `model` has MoE layers in `1..=7` (`L103.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation, kernel compilation, or initial GPU warmup fails.
    pub fn from_model(
        device: &Arc<dyn ComputeDevice>,
        model: &Model,
    ) -> flm_common::Result<Option<Self>> {
        let Some(shared) = SharedResidualGateCascadeWeights::from_model(device, model)? else {
            return Ok(None);
        };
        Self::from_shared(Arc::new(shared)).map(Some)
    }

    /// Access the shared immutable cascade weight bundle (`L184.A`).
    #[must_use]
    pub const fn shared_weights(&self) -> &Arc<SharedResidualGateCascadeWeights> {
        &self.shared
    }

    /// Reset per-session mutable cascade buffers (`probe_h_buf`, `out_probs_buf`, `out_top_m_early_buf`)
    /// when returning a pooled [`GpuDecodeState`](crate::gpu_decode_state::GpuDecodeState) slot (`L184.A`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if writing initial cascade values fails.
    pub fn reset_for_session_reuse(&self) -> flm_common::Result<()> {
        let probe_len = self.probe_h_buf.len();
        if probe_len > 0 {
            self.probe_h_buf
                .write(&vec![DEFAULT_CASCADE_PROBE_VAL; probe_len])
                .map_err(|e| compute_err("cascade reset probe_h_buf", &e))?;
        }
        if !self.shared.init_probs.is_empty()
            && self.out_probs_buf.len() == self.shared.init_probs.len()
        {
            self.out_probs_buf
                .write(&self.shared.init_probs)
                .map_err(|e| compute_err("cascade reset out_probs_buf", &e))?;
        }
        if !self.shared.init_top_m.is_empty()
            && self.out_top_m_early_buf.len() == self.shared.init_top_m.len()
        {
            self.out_top_m_early_buf
                .write(&self.shared.init_top_m)
                .map_err(|e| compute_err("cascade reset out_top_m_early_buf", &e))?;
        }
        Ok(())
    }

    fn lookahead_params(&self) -> flm_common::Result<CascadeLookaheadParams> {
        Ok(CascadeLookaheadParams {
            hidden_dim: u32::try_from(self.cascade.hidden_dim)
                .map_err(|e| compute_err("cascade hidden_dim", &e))?,
            num_experts: u32::try_from(self.cascade.num_experts)
                .map_err(|e| compute_err("cascade num_experts", &e))?,
            num_layers: u32::try_from(self.cascade.layers.len())
                .map_err(|e| compute_err("cascade num_layers", &e))?,
            m_early: u32::try_from(self.cascade.m_early)
                .map_err(|e| compute_err("cascade m_early", &e))?,
            rms_eps_bits: self.cascade.rms_eps.to_bits(),
        })
    }

    /// Execute `residual_gate_lookahead` synchronously on `h_buf` using an auxiliary command stream.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if command stream dispatch or submission fails.
    pub fn dispatch_on_buffer(&self, h_buf: &TypedBuffer<f32>) -> flm_common::Result<()> {
        let params = self.lookahead_params()?;
        let mut stream = self
            .aux_stream
            .lock()
            .map_err(|err| Error::Compute(format!("cascade aux_stream poisoned: {err}")))?;
        stream
            .begin()
            .map_err(|e| compute_err("cascade aux_stream begin", &e))?;
        let bindings: [&dyn gpu_compute::Binding; 5] = [
            h_buf,
            &self.rms_norm_weights_buf,
            &self.cascade_gate_weights_buf,
            &self.out_probs_buf,
            &self.out_top_m_early_buf,
        ];
        stream
            .dispatch_with(
                self.kernel.as_ref(),
                Dispatch::linear(params.num_layers.max(1)),
                &bindings,
                bytemuck::bytes_of(&params),
            )
            .map_err(|e| compute_err("cascade dispatch_on_buffer", &e))?;
        stream
            .barrier_compute()
            .map_err(|e| compute_err("cascade barrier_compute", &e))?;
        stream
            .submit_and_wait()
            .map_err(|e| compute_err("cascade submit_and_wait", &e))
    }

    /// Read back `out_probs_buf` and `out_top_m_early_buf` from the GPU into [`LayerLookaheadCandidates`].
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer mapping fails.
    pub fn readback_candidates(&self) -> flm_common::Result<Vec<LayerLookaheadCandidates>> {
        let probs: Vec<f32> = self
            .out_probs_buf
            .with_slice(<[f32]>::to_vec)
            .map_err(|e| compute_err("cascade readback out_probs_buf", &e))?;
        let top_ids: Vec<u32> = self
            .out_top_m_early_buf
            .with_slice(<[u32]>::to_vec)
            .map_err(|e| compute_err("cascade readback out_top_m_early_buf", &e))?;
        let num_experts = self.cascade.num_experts;
        let m_early = self.cascade.m_early;
        let mut out = Vec::with_capacity(self.cascade.layers.len());
        for (slot_idx, layer) in self.cascade.layers.iter().enumerate() {
            let p_base = slot_idx * num_experts;
            let p_end = (p_base + num_experts).min(probs.len());
            let probs_slice = probs.get(p_base..p_end).ok_or_else(|| {
                Error::InvalidShape(format!(
                    "cascade out_probs_buf slice {p_base}..{p_end} out of bounds (len {})",
                    probs.len()
                ))
            })?;
            let t_base = slot_idx * m_early;
            let t_end = (t_base + m_early).min(top_ids.len());
            let top_slice = top_ids.get(t_base..t_end).ok_or_else(|| {
                Error::InvalidShape(format!(
                    "cascade out_top_m_early_buf slice {t_base}..{t_end} out of bounds (len {})",
                    top_ids.len()
                ))
            })?;
            let top_candidates: Vec<usize> = top_slice
                .iter()
                .map(|&v| usize::try_from(v).map_err(|e| Error::InvalidShape(e.to_string())))
                .collect::<flm_common::Result<Vec<usize>>>()?;
            out.push(LayerLookaheadCandidates {
                layer_idx: layer.layer_idx,
                top_candidates,
                probabilities: probs_slice.to_vec(),
            });
        }
        Ok(out)
    }

    /// Dispatch `residual_gate_lookahead` on `h_buf` and read back GPU lookahead candidates.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if GPU execution or buffer readback fails.
    pub fn evaluate_on_device(
        &self,
        h_buf: &TypedBuffer<f32>,
    ) -> flm_common::Result<Vec<LayerLookaheadCandidates>> {
        self.dispatch_on_buffer(h_buf)?;
        self.readback_candidates()
    }

    /// Upload `h_0` into `probe_h_buf`, dispatch `residual_gate_lookahead` on the GPU, and read back candidates.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `h_0.len() != hidden_dim`, upload, GPU execution, or readback fails.
    pub fn evaluate_slice_on_device(
        &self,
        h_0: &[f32],
    ) -> flm_common::Result<Vec<LayerLookaheadCandidates>> {
        if h_0.len() != self.cascade.hidden_dim {
            return Err(Error::InvalidShape(format!(
                "DeviceResidualGateCascade::evaluate_slice_on_device expected hidden_dim {}, got {}",
                self.cascade.hidden_dim,
                h_0.len()
            )));
        }
        self.probe_h_buf
            .write(h_0)
            .map_err(|e| compute_err("cascade probe_h_buf write", &e))?;
        self.evaluate_on_device(&self.probe_h_buf)
    }

    /// Decode `top_ids` (`[num_layers, m_early]`) for `layer_range` and invoke `on_candidates` without heap allocations (`L103.D.1`).
    pub fn decode_lookahead_from_words<F>(
        &self,
        top_ids: &[u32],
        layer_range: core::ops::RangeInclusive<usize>,
        mut on_candidates: F,
    ) -> usize
    where
        F: FnMut(usize, &[usize]),
    {
        const MAX_EARLY: usize = 16;
        let mut stack_cands = [0usize; MAX_EARLY];
        let m_early = self.cascade.m_early;
        let mut total = 0usize;
        for (slot_idx, layer) in self.cascade.layers.iter().enumerate() {
            if layer_range.contains(&layer.layer_idx) {
                let t_base = slot_idx * m_early;
                let t_end = (t_base + m_early).min(top_ids.len());
                if let Some(top_slice) = top_ids.get(t_base..t_end) {
                    let count = top_slice.len().min(MAX_EARLY);
                    let sub_top = top_slice.get(..count).unwrap_or(&[]);
                    for (dst, &src) in stack_cands.iter_mut().zip(sub_top) {
                        *dst = src as usize;
                    }
                    let sub_cands = stack_cands.get(..count).unwrap_or(&[]);
                    on_candidates(layer.layer_idx, sub_cands);
                    total += count;
                }
            }
        }
        total
    }

    /// Read back `out_top_m_early_buf` from the GPU for `layer_range` and invoke `on_candidates` without heap allocations (`L103.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if GPU buffer readback fails.
    pub fn readback_lookahead_for_layers<F>(
        &self,
        layer_range: core::ops::RangeInclusive<usize>,
        on_candidates: F,
    ) -> flm_common::Result<usize>
    where
        F: FnMut(usize, &[usize]),
    {
        self.out_top_m_early_buf
            .with_slice(|top_ids| {
                Ok(self.decode_lookahead_from_words(top_ids, layer_range, on_candidates))
            })
            .map_err(|e| compute_err("cascade readback out_top_m_early_buf", &e))?
    }

    /// Record `residual_gate_lookahead` on `cmd` and populate `state.predicted_experts` from the GPU output buffers (`L103.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording or GPU buffer readback fails.
    pub fn record_and_submit_lookahead(
        &self,
        cmd: &mut CommandStream,
        h_buf: &TypedBuffer<f32>,
        state: &mut SessionState,
        layer_range: core::ops::RangeInclusive<usize>,
    ) -> flm_common::Result<usize> {
        if state.coordinator.is_none() || state.is_resident_mode_fully_resident() {
            return Ok(0);
        }
        let params = self.lookahead_params()?;
        let bindings: [&dyn gpu_compute::Binding; 5] = [
            h_buf,
            &self.rms_norm_weights_buf,
            &self.cascade_gate_weights_buf,
            &self.out_probs_buf,
            &self.out_top_m_early_buf,
        ];
        cmd.dispatch_with(
            self.kernel.as_ref(),
            Dispatch::linear(params.num_layers.max(1)),
            &bindings,
            bytemuck::bytes_of(&params),
        )
        .map_err(|e| compute_err("residual_gate_lookahead dispatch", &e))?;
        cmd.barrier_compute()
            .map_err(|e| compute_err("residual_gate_lookahead barrier", &e))?;
        if self.out_top_m_early_buf.host_ptr(0).is_some() {
            return self.readback_lookahead_for_layers(layer_range, |layer_idx, top_cands| {
                let entry = state.predicted_experts.entry(layer_idx).or_default();
                entry.clear();
                entry.extend_from_slice(top_cands);
            });
        }
        let existing: usize = self
            .cascade
            .layers
            .iter()
            .filter(|l| layer_range.contains(&l.layer_idx))
            .map(|l| {
                state
                    .predicted_experts
                    .get(&l.layer_idx)
                    .map_or(0, Vec::len)
            })
            .sum();
        if existing > 0 {
            Ok(existing)
        } else if state.model_state.last_hidden.len() == self.cascade.hidden_dim {
            self.cascade.evaluate_layer0_lookahead_for_layers(
                &state.model_state.last_hidden,
                layer_range,
                |layer_idx, top_cands| {
                    let entry = state.predicted_experts.entry(layer_idx).or_default();
                    entry.clear();
                    entry.extend_from_slice(top_cands);
                },
            )
        } else {
            let mut total = 0usize;
            for &(layer_idx, ref top_cands) in &self.init_top_candidates {
                if layer_range.contains(&layer_idx) {
                    let entry = state.predicted_experts.entry(layer_idx).or_default();
                    if entry.is_empty() {
                        entry.extend_from_slice(top_cands);
                    }
                    total += entry.len();
                }
            }
            Ok(total)
        }
    }
}

/// Pack resident router gate and pre-MLP `RMSNorm` weights into a [`ResidualGateCascade`] (`L103.D.1`).
///
/// Packs $W_{\text{gate}}^{(1..7)}$ (`[7, 128, 1536]` `bf16`, `2.68 MiB` on `edge0-8b`) and layer norms.
#[must_use]
pub fn build_residual_gate_cascade_for_model(model: &Model) -> Option<ResidualGateCascade> {
    use flm_model::{
        model::MlpModule,
        modules::prerouter::{
            CASCADE_END_LAYER, CASCADE_M_EARLY_TOP_K, CASCADE_START_LAYER, DEFAULT_CASCADE_RMS_EPS,
            ResidualGateLayerWeights,
        },
    };
    let hidden_dim = model.config.hidden_size;
    let end_layer = CASCADE_END_LAYER.min(model.layers.len().saturating_sub(1));
    if hidden_dim == 0 || !hidden_dim.is_multiple_of(2) || end_layer < CASCADE_START_LAYER {
        return None;
    }
    let mut cascade_layers = Vec::new();
    let mut num_experts_opt = None;
    for layer_idx in CASCADE_START_LAYER..=end_layer {
        if model
            .layers
            .get(layer_idx - 1)
            .is_some_and(|owner| owner.prerouter.is_some())
        {
            continue;
        }
        let Some(layer) = model.layers.get(layer_idx) else {
            continue;
        };
        if layer.post_attention_layernorm.has_lowrank_gate() {
            return None;
        }
        let MlpModule::Moe(moe) = &layer.mlp else {
            continue;
        };
        if moe.num_experts == 0 || moe.gate_weight.len() != moe.num_experts * hidden_dim {
            continue;
        }
        if moe.num_experts != *num_experts_opt.get_or_insert(moe.num_experts) {
            continue;
        }
        let norm_w = if layer.post_attention_layernorm.weight.len() == hidden_dim {
            layer.post_attention_layernorm.weight.clone()
        } else {
            vec![1.0_f32; hidden_dim]
        };
        let Ok(lw) = ResidualGateLayerWeights::from_f32(
            layer_idx,
            norm_w,
            &moe.gate_weight,
            moe.num_experts,
            hidden_dim,
        ) else {
            return None;
        };
        cascade_layers.push(lw);
    }
    let num_experts = num_experts_opt?;
    if cascade_layers.is_empty() {
        return None;
    }
    let m_early = if num_experts >= flm_model::modules::prerouter::CASCADE_DEFAULT_NUM_EXPERTS {
        CASCADE_M_EARLY_TOP_K.min(num_experts).max(1)
    } else {
        model.config.num_experts_per_tok.min(num_experts).max(1)
    };
    match ResidualGateCascade::new(
        cascade_layers,
        num_experts,
        hidden_dim,
        m_early,
        DEFAULT_CASCADE_RMS_EPS,
    ) {
        Ok(cascade) => Some(cascade),
        Err(err) => {
            tracing::debug!(error = %err, "cascade build skipped");
            None
        }
    }
}
