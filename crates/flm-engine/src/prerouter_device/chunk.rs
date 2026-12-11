//! Per-layer single-head recording and boundary-only prefill prerouter staging (`L100.D.2`, `L192.C`).

use std::sync::atomic::{AtomicU64, Ordering};

use flm_common::Error;
use flm_model::model::Model;
use flm_ops::{
    KernelRegistry,
    kernels::{
        ExpertHistorySlot, PrerouterFeaturesBindings, PrerouterFeaturesGeometry,
        prerouter::{PrerouterF16Dispatch, record_prerouter_f16_mlp},
        record_prerouter_features,
    },
};
use gpu_compute::{Binding, BindingSlice, CommandStream, TypedBuffer, recorder::Stage};

use super::{
    CONSUMER_LAYER_OFFSET, DevicePrerouterStage, ERR_CHUNK_FINAL_BARRIER, ERR_CHUNK_FINAL_COPY,
    ERR_HISTORY_ROLL_BARRIER, ERR_HISTORY_ROLL_COPY, PrerouterStagedStep, byte_len, compute_err,
};
use crate::state::SessionState;

/// Minimum storage-buffer offset alignment floor in bytes when resolving sliced token bindings.
const MIN_STORAGE_ALIGN_BYTES: u64 = 16;
/// WebGPU default storage-buffer offset alignment when a device reports `0`.
const DEFAULT_STORAGE_ALIGN_BYTES: u64 = 256;
/// Initial counter value for boundary prerouter head evaluations.
const ZERO_COUNTER: u64 = 0;

static PREFILL_PREROUTER_HEAD_EVALS_TOTAL: AtomicU64 = AtomicU64::new(ZERO_COUNTER);

/// Total single-head device prerouter evaluations recorded during GPU prefill (`L192.C`).
///
/// Under boundary-only staging, a prompt of length `M >= 1` across any number of chunks records
/// at most `num_heads` evaluations (strictly on final token `M - 1`, `0` on `0..M - 1`).
#[must_use]
pub fn prefill_prerouter_head_evals_total() -> u64 {
    PREFILL_PREROUTER_HEAD_EVALS_TOTAL.load(Ordering::Relaxed)
}

/// Resets [`prefill_prerouter_head_evals_total`] to zero (`L192.C`).
pub fn reset_prefill_prerouter_head_evals_total() {
    PREFILL_PREROUTER_HEAD_EVALS_TOTAL.store(ZERO_COUNTER, Ordering::Relaxed);
}

/// Input arguments for [`DevicePrerouterStage::record_chunk_layer_lookahead`] (`L100.D.2`).
#[derive(Debug)]
pub struct ChunkLayerLookaheadInput<'a> {
    /// Owner layer index (`l` predicting `l + 1`).
    pub owner_layer: usize,
    /// Whether `owner_layer` is an MoE layer with routed `indices_tokens`.
    pub is_owner_moe: bool,
    /// Per-token post-attention activations (`[m_len][hidden_dim]` or single packed batch buffer).
    pub m_in_tokens: &'a [TypedBuffer<f32>],
    /// Per-token routed expert indices (`[m_len][top_k]` or single strided batch buffer).
    pub indices_tokens: &'a [TypedBuffer<u32>],
    /// Number of active tokens in this chunk (`m_len`).
    pub m_len: usize,
    /// Output buffer receiving the boundary token's `[top_k]` predicted expert ids at offset `0`.
    pub out_chunk_predictions: &'a TypedBuffer<u32>,
}

/// Input arguments for boundary-only GPU prefill prerouter + `prev_token_topk_idx` staging (`L192.C`).
#[derive(Debug)]
pub(crate) struct BoundaryLayerPrerouterInput<'a> {
    /// Owner layer index (`l`, predicting consumer `l + 1` when a head exists).
    pub owner_layer: usize,
    /// Whether `owner_layer` is an MoE layer producing routed `indices_tokens`.
    pub is_owner_moe: bool,
    /// Packed `[max_chunk_m, hidden_dim]` post-attention normalized activation buffer.
    pub m_in_batch: &'a TypedBuffer<f32>,
    /// Optional unpacked per-token `m_in` buffers (`len > 1` only in unpacked mode).
    pub m_in_tokens: &'a [TypedBuffer<f32>],
    /// Aligned single-token staging buffer used when `last_t * hidden_bytes` is unaligned.
    pub m_in_align_scratch: &'a TypedBuffer<f32>,
    /// Routed expert index buffer(s) (`len == 1` strided by `router_tok_stride`, or unpacked).
    pub indices_tokens: &'a [TypedBuffer<u32>],
    /// Element stride between consecutive tokens in packed `indices_tokens[0]`.
    pub router_tok_stride: usize,
    /// Active token count in this prefill chunk (`m_len >= 1`).
    pub m_len: usize,
    /// Output buffer receiving the boundary token's `[top_k]` predicted expert ids at offset `0`.
    pub out_chunk_predictions: &'a TypedBuffer<u32>,
    /// Decode `moe_topk_idx` (`[num_layers, top_k]`) seeded from token `m_len - 1`.
    pub moe_topk_idx: &'a TypedBuffer<u32>,
    /// Decode `prev_token_topk_idx` (`[num_layers, top_k]`) seeded from token `m_len - 1`.
    pub prev_token_topk_idx: &'a TypedBuffer<u32>,
    /// `true` strictly on the final prompt chunk (`M - 1 -> decode step 0`); `false` on earlier chunks.
    pub evaluate_head: bool,
}

fn token_indices_source(
    indices_tokens: &[TypedBuffer<u32>],
    tok_idx: usize,
    router_tok_stride: usize,
    top_k: usize,
) -> flm_common::Result<Option<(&TypedBuffer<u32>, u64)>> {
    if indices_tokens.len() > 1 {
        return Ok(indices_tokens.get(tok_idx).map(|buf| (buf, 0_u64)));
    }
    let Some(packed) = indices_tokens.first() else {
        return Ok(None);
    };
    let stride = router_tok_stride.max(top_k);
    let elem_off = tok_idx.saturating_mul(stride);
    if elem_off.saturating_add(top_k) > packed.len() {
        return Ok(None);
    }
    Ok(Some((packed, byte_len(elem_off)?)))
}

fn storage_alignment_bytes(cmd: &CommandStream) -> u64 {
    match cmd.device().caps().min_storage_buffer_offset_alignment {
        0 => DEFAULT_STORAGE_ALIGN_BYTES,
        raw => raw.max(MIN_STORAGE_ALIGN_BYTES),
    }
}

impl DevicePrerouterStage {
    fn roll_headless_history(
        &self,
        cmd: &mut CommandStream,
        hist_offset_bytes: u64,
        prev_hist_offset_bytes: u64,
        topk_bytes: u64,
    ) -> flm_common::Result<()> {
        let history_buf = self.expert_history();
        cmd.barrier(Stage::Transfer, Stage::Transfer)
            .map_err(|e| compute_err(ERR_HISTORY_ROLL_BARRIER, &e))?;
        cmd.copy_buffer_offsets(
            history_buf,
            hist_offset_bytes,
            history_buf,
            prev_hist_offset_bytes,
            topk_bytes,
        )
        .map_err(|e| compute_err(ERR_HISTORY_ROLL_COPY, &e))?;
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|e| compute_err(ERR_HISTORY_ROLL_BARRIER, &e))
    }

    fn dispatch_single_head_mlp(
        &self,
        cmd: &mut CommandStream,
        kernels: &KernelRegistry,
        head_idx: usize,
        m_in: &dyn Binding,
    ) -> flm_common::Result<()> {
        let owner_buf = self
            .single_owner_bufs
            .get(head_idx)
            .ok_or_else(|| compute_err("single owner buf", &"missing owner buffer"))?;
        let single_geometry = PrerouterFeaturesGeometry {
            hidden_dim: self.geometry.hidden_dim,
            num_experts: self.geometry.num_experts,
            top_k: self.geometry.top_k,
            num_layers: self.geometry.num_layers,
            num_heads: 1,
        };
        record_prerouter_features(
            cmd,
            self.features_kernel.as_ref(),
            &PrerouterFeaturesBindings {
                hidden: m_in,
                expert_history: self.expert_history(),
                owner_layers: owner_buf,
                out_feats: &self.single_feats_buf,
            },
            &single_geometry,
        )?;
        record_prerouter_f16_mlp(
            cmd,
            &PrerouterF16Dispatch {
                fc1_kernel: self.fc1_f16_kernel.as_ref(),
                out_kernel: self.out_f16_kernel.as_ref(),
                in_feats: &self.single_feats_buf,
                h1_scratch: &self.single_h1_buf,
                w_init_f16x2: &self.heads.w_init_f16x2,
                w_fc1_f16x2: &self.heads.w_fc1_f16x2,
                w_fc2_f16x2: &self.heads.w_fc2_f16x2,
                out_logits: &self.single_logits_buf,
                feat_dim: self.geometry.feat_dim(),
                hidden_dim: self.heads.hidden_dim,
                num_experts: self.geometry.num_experts,
                batch_heads: 1,
                head_offset: head_idx,
            },
        )?;
        self.dispatch_head_router(
            cmd,
            kernels,
            &self.single_logits_buf,
            &self.single_indices_scratch,
            &self.single_weights_scratch,
        )
    }

    /// Record the single-head prerouter evaluation for `owner_layer` into `cmd` (`L100.B.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if command recording fails.
    pub fn record_single_head(
        &self,
        cmd: &mut CommandStream,
        kernels: &KernelRegistry,
        owner_layer: usize,
        m_in: &dyn Binding,
        top_k_indices: &dyn Binding,
        (out_predictions, out_prediction_byte_offset): (&dyn Binding, u64),
    ) -> flm_common::Result<()> {
        if owner_layer >= self.geometry.num_layers {
            return Ok(());
        }
        let hist_offset_bytes = byte_len(
            self.geometry
                .history_offset(ExpertHistorySlot::Current, owner_layer),
        )?;
        let prev_hist_offset_bytes = byte_len(
            self.geometry
                .history_offset(ExpertHistorySlot::Previous, owner_layer),
        )?;
        let topk_bytes = byte_len(self.geometry.top_k)?;
        let history_buf = self.expert_history();
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| compute_err("history pre-copy barrier", &e))?;
        cmd.copy_buffer_offsets(top_k_indices, 0, history_buf, hist_offset_bytes, topk_bytes)
            .map_err(|e| compute_err("history copy", &e))?;

        let Some(head_idx) = self
            .heads
            .owner_layers
            .iter()
            .position(|&l| l == owner_layer)
        else {
            return self.roll_headless_history(
                cmd,
                hist_offset_bytes,
                prev_hist_offset_bytes,
                topk_bytes,
            );
        };

        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|e| compute_err("history barrier", &e))?;
        self.dispatch_single_head_mlp(cmd, kernels, head_idx, m_in)?;
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| compute_err("router transfer barrier", &e))?;
        cmd.copy_buffer_offsets(
            &self.single_indices_scratch,
            0,
            out_predictions,
            out_prediction_byte_offset,
            topk_bytes,
        )
        .map_err(|e| compute_err("prediction pack", &e))?;
        let consumer_layer = owner_layer.saturating_add(CONSUMER_LAYER_OFFSET);
        if consumer_layer < self.geometry.num_layers {
            let consumer_dst_off = byte_len(consumer_layer * self.router_scratch_stride)?;
            cmd.copy_buffer_offsets(
                &self.single_indices_scratch,
                0,
                &self.next_predicted_indices_buf,
                consumer_dst_off,
                topk_bytes,
            )
            .map_err(|e| compute_err("single next predicted indices copy", &e))?;
            cmd.copy_buffer_offsets(
                &self.single_weights_scratch,
                0,
                &self.next_predicted_weights_buf,
                consumer_dst_off,
                topk_bytes,
            )
            .map_err(|e| compute_err("single next predicted weights copy", &e))?;
        }
        cmd.copy_buffer_offsets(
            history_buf,
            hist_offset_bytes,
            history_buf,
            prev_hist_offset_bytes,
            topk_bytes,
        )
        .map_err(|e| compute_err(ERR_HISTORY_ROLL_COPY, &e))?;
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|e| compute_err("prediction barrier", &e))?;
        self.has_gpu_predicted_routing
            .store(true, Ordering::Release);
        Ok(())
    }

    fn copy_single_head_outputs(
        &self,
        cmd: &mut CommandStream,
        owner_layer: usize,
        head_idx: usize,
        out_chunk_predictions: &dyn Binding,
        topk_bytes: u64,
    ) -> flm_common::Result<()> {
        let head_dst_off = byte_len(head_idx * self.geometry.top_k)?;
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| compute_err(ERR_CHUNK_FINAL_BARRIER, &e))?;
        cmd.copy_buffer_offsets(
            &self.single_indices_scratch,
            0,
            self.predictions(),
            head_dst_off,
            topk_bytes,
        )
        .map_err(|e| compute_err(ERR_CHUNK_FINAL_COPY, &e))?;
        cmd.copy_buffer_offsets(
            &self.single_indices_scratch,
            0,
            out_chunk_predictions,
            0,
            topk_bytes,
        )
        .map_err(|e| compute_err("boundary chunk prediction copy", &e))?;
        let consumer_layer = owner_layer.saturating_add(CONSUMER_LAYER_OFFSET);
        if consumer_layer < self.geometry.num_layers {
            let consumer_dst_off = byte_len(consumer_layer * self.router_scratch_stride)?;
            cmd.copy_buffer_offsets(
                &self.single_indices_scratch,
                0,
                &self.next_predicted_indices_buf,
                consumer_dst_off,
                topk_bytes,
            )
            .map_err(|e| compute_err("boundary next predicted indices copy", &e))?;
            cmd.copy_buffer_offsets(
                &self.single_weights_scratch,
                0,
                &self.next_predicted_weights_buf,
                consumer_dst_off,
                topk_bytes,
            )
            .map_err(|e| compute_err("boundary next predicted weights copy", &e))?;
        }
        Ok(())
    }

    /// Seed decode `prev_token_topk_idx` and evaluate boundary prerouter at token `m_len - 1` (`L192.C`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if command recording or buffer slicing fails.
    pub(crate) fn record_boundary_layer_prerouter(
        &self,
        cmd: &mut CommandStream,
        kernels: &KernelRegistry,
        input: &BoundaryLayerPrerouterInput<'_>,
    ) -> flm_common::Result<bool> {
        if input.m_len == 0 || input.owner_layer >= self.geometry.num_layers {
            return Ok(false);
        }
        let owner_layer = input.owner_layer;
        let last_t = input.m_len - 1;
        let top_k = self.geometry.top_k;
        let topk_bytes = byte_len(top_k)?;
        let history_buf = self.expert_history();
        let cur_hist_off = byte_len(
            self.geometry
                .history_offset(ExpertHistorySlot::Current, owner_layer),
        )?;
        let prev_hist_off = byte_len(
            self.geometry
                .history_offset(ExpertHistorySlot::Previous, owner_layer),
        )?;

        if input.is_owner_moe
            && let Some((last_idx_buf, last_idx_off)) =
                token_indices_source(input.indices_tokens, last_t, input.router_tok_stride, top_k)?
        {
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .map_err(|e| compute_err("boundary history pre-copy barrier", &e))?;
            let live_slot_end = owner_layer.saturating_add(1).saturating_mul(top_k);
            let live_dst_off = byte_len(owner_layer * top_k)?;
            if live_slot_end <= input.prev_token_topk_idx.len() {
                cmd.copy_buffer_offsets(
                    last_idx_buf,
                    last_idx_off,
                    input.prev_token_topk_idx,
                    live_dst_off,
                    topk_bytes,
                )
                .map_err(|e| compute_err("boundary prev_token_topk_idx copy", &e))?;
            }
            if live_slot_end <= input.moe_topk_idx.len() {
                cmd.copy_buffer_offsets(
                    last_idx_buf,
                    last_idx_off,
                    input.moe_topk_idx,
                    live_dst_off,
                    topk_bytes,
                )
                .map_err(|e| compute_err("boundary moe_topk_idx copy", &e))?;
            }
            if !input.evaluate_head {
                cmd.copy_buffer_offsets(
                    last_idx_buf,
                    last_idx_off,
                    history_buf,
                    prev_hist_off,
                    topk_bytes,
                )
                .map_err(|e| compute_err(ERR_HISTORY_ROLL_COPY, &e))?;
                cmd.barrier(Stage::Transfer, Stage::Compute)
                    .map_err(|e| compute_err(ERR_HISTORY_ROLL_BARRIER, &e))?;
                return Ok(false);
            }
            if input.m_len >= 2
                && let Some((prev_idx_buf, prev_idx_off)) = token_indices_source(
                    input.indices_tokens,
                    last_t - 1,
                    input.router_tok_stride,
                    top_k,
                )?
            {
                cmd.copy_buffer_offsets(
                    prev_idx_buf,
                    prev_idx_off,
                    history_buf,
                    prev_hist_off,
                    topk_bytes,
                )
                .map_err(|e| compute_err("boundary m-2 history copy", &e))?;
            }
            cmd.copy_buffer_offsets(
                last_idx_buf,
                last_idx_off,
                history_buf,
                cur_hist_off,
                topk_bytes,
            )
            .map_err(|e| compute_err("boundary m-1 history copy", &e))?;
            let Some(head_idx) = self
                .heads
                .owner_layers
                .iter()
                .position(|&l| l == owner_layer)
            else {
                self.roll_headless_history(cmd, cur_hist_off, prev_hist_off, topk_bytes)?;
                return Ok(false);
            };
            cmd.barrier(Stage::Transfer, Stage::Compute)
                .map_err(|e| compute_err("boundary history barrier", &e))?;
            self.dispatch_boundary_head_on_last_token(cmd, kernels, head_idx, input, last_t)?;
            self.copy_single_head_outputs(
                cmd,
                owner_layer,
                head_idx,
                input.out_chunk_predictions,
                topk_bytes,
            )?;
            cmd.copy_buffer_offsets(
                history_buf,
                cur_hist_off,
                history_buf,
                prev_hist_off,
                topk_bytes,
            )
            .map_err(|e| compute_err(ERR_HISTORY_ROLL_COPY, &e))?;
            cmd.barrier(Stage::Transfer, Stage::Compute)
                .map_err(|e| compute_err("boundary prediction barrier", &e))?;
            self.has_gpu_predicted_routing
                .store(true, Ordering::Release);
            PREFILL_PREROUTER_HEAD_EVALS_TOTAL.fetch_add(1, Ordering::Relaxed);
            return Ok(true);
        }

        if !input.evaluate_head {
            return Ok(false);
        }
        let Some(head_idx) = self
            .heads
            .owner_layers
            .iter()
            .position(|&l| l == owner_layer)
        else {
            return Ok(false);
        };
        self.dispatch_boundary_head_on_last_token(cmd, kernels, head_idx, input, last_t)?;
        self.copy_single_head_outputs(
            cmd,
            owner_layer,
            head_idx,
            input.out_chunk_predictions,
            topk_bytes,
        )?;
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|e| compute_err("boundary dense-owner prediction barrier", &e))?;
        self.has_gpu_predicted_routing
            .store(true, Ordering::Release);
        PREFILL_PREROUTER_HEAD_EVALS_TOTAL.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }

    fn dispatch_boundary_head_on_last_token(
        &self,
        cmd: &mut CommandStream,
        kernels: &KernelRegistry,
        head_idx: usize,
        input: &BoundaryLayerPrerouterInput<'_>,
        last_t: usize,
    ) -> flm_common::Result<()> {
        let hidden_dim = self.geometry.hidden_dim;
        if input.m_in_tokens.len() > 1
            && let Some(tok_buf) = input.m_in_tokens.get(last_t)
        {
            return self.dispatch_single_head_mlp(cmd, kernels, head_idx, tok_buf);
        }
        let elem_off = last_t.saturating_mul(hidden_dim);
        let byte_off = byte_len(elem_off)?;
        let hidden_bytes = byte_len(hidden_dim)?;
        let min_align = storage_alignment_bytes(cmd);
        if byte_off.is_multiple_of(min_align)
            && elem_off.saturating_add(hidden_dim) <= input.m_in_batch.len()
        {
            let slice = BindingSlice::elements(input.m_in_batch, elem_off, hidden_dim)
                .map_err(|e| compute_err("boundary m_in binding slice", &e))?;
            return self.dispatch_single_head_mlp(cmd, kernels, head_idx, &slice);
        }
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| compute_err("boundary m_in align pre-copy barrier", &e))?;
        cmd.copy_buffer_offsets(
            input.m_in_batch,
            byte_off,
            input.m_in_align_scratch,
            0,
            hidden_bytes,
        )
        .map_err(|e| compute_err("boundary m_in align copy", &e))?;
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|e| compute_err("boundary m_in align post-copy barrier", &e))?;
        let aligned_slice = BindingSlice::elements(input.m_in_align_scratch, 0, hidden_dim)
            .map_err(|e| compute_err("boundary m_in aligned scratch slice", &e))?;
        self.dispatch_single_head_mlp(cmd, kernels, head_idx, &aligned_slice)
    }

    /// Record boundary-only device prerouter lookahead for `input.owner_layer` at final chunk
    /// position `m_len - 1` (`L100.D.2`, `L192.C`).
    ///
    /// Skips redundant prerouter evaluations on positions `0..m_len - 1`, seeding previous-token
    /// routing history from `m_len - 2` when available and writing the boundary `[top_k]`
    /// prediction into both `input.out_chunk_predictions[0..top_k]` and `self.predictions()`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if command recording fails.
    pub fn record_chunk_layer_lookahead(
        &self,
        cmd: &mut CommandStream,
        kernels: &KernelRegistry,
        input: &ChunkLayerLookaheadInput<'_>,
    ) -> flm_common::Result<bool> {
        if input.m_len == 0 {
            return Ok(false);
        }
        let Some(head_idx) = self
            .heads
            .owner_layers
            .iter()
            .position(|&l| l == input.owner_layer)
        else {
            return Ok(false);
        };
        let last_t = input.m_len - 1;
        let top_k = self.geometry.top_k;
        let topk_bytes = byte_len(top_k)?;
        let hidden_dim = self.geometry.hidden_dim;

        let packed_m_slice;
        let m_in_binding: &dyn Binding = if input.m_in_tokens.len() > 1 {
            let Some(buf) = input.m_in_tokens.get(last_t) else {
                return Ok(false);
            };
            buf
        } else {
            let Some(batch) = input.m_in_tokens.first() else {
                return Ok(false);
            };
            let elem_off = last_t.saturating_mul(hidden_dim);
            let byte_off = byte_len(elem_off)?;
            let use_off = if byte_off.is_multiple_of(storage_alignment_bytes(cmd))
                && elem_off.saturating_add(hidden_dim) <= batch.len()
            {
                elem_off
            } else {
                0
            };
            packed_m_slice = BindingSlice::elements(batch, use_off, hidden_dim.min(batch.len()))
                .map_err(|e| compute_err("chunk boundary m_in slice", &e))?;
            &packed_m_slice
        };

        if input.is_owner_moe {
            let history_buf = self.expert_history();
            let prev_hist_off = byte_len(
                self.geometry
                    .history_offset(ExpertHistorySlot::Previous, input.owner_layer),
            )?;
            if input.m_len >= 2
                && let Some((prev_buf, prev_off)) =
                    token_indices_source(input.indices_tokens, last_t - 1, top_k, top_k)?
            {
                cmd.barrier(Stage::Compute, Stage::Transfer)
                    .map_err(|e| compute_err("chunk boundary m-2 pre-barrier", &e))?;
                cmd.copy_buffer_offsets(prev_buf, prev_off, history_buf, prev_hist_off, topk_bytes)
                    .map_err(|e| compute_err("chunk boundary m-2 copy", &e))?;
                cmd.barrier(Stage::Transfer, Stage::Compute)
                    .map_err(|e| compute_err("chunk boundary m-2 post-barrier", &e))?;
            }
            if let Some((last_buf, last_off)) =
                token_indices_source(input.indices_tokens, last_t, top_k, top_k)?
            {
                let cur_hist_off = byte_len(
                    self.geometry
                        .history_offset(ExpertHistorySlot::Current, input.owner_layer),
                )?;
                cmd.barrier(Stage::Compute, Stage::Transfer)
                    .map_err(|e| compute_err("chunk boundary m-1 pre-barrier", &e))?;
                cmd.copy_buffer_offsets(last_buf, last_off, history_buf, cur_hist_off, topk_bytes)
                    .map_err(|e| compute_err("chunk boundary m-1 copy", &e))?;
                cmd.barrier(Stage::Transfer, Stage::Compute)
                    .map_err(|e| compute_err("chunk boundary m-1 post-barrier", &e))?;
                self.dispatch_single_head_mlp(cmd, kernels, head_idx, m_in_binding)?;
                self.copy_single_head_outputs(
                    cmd,
                    input.owner_layer,
                    head_idx,
                    input.out_chunk_predictions,
                    topk_bytes,
                )?;
                cmd.copy_buffer_offsets(
                    history_buf,
                    cur_hist_off,
                    history_buf,
                    prev_hist_off,
                    topk_bytes,
                )
                .map_err(|e| compute_err(ERR_HISTORY_ROLL_COPY, &e))?;
                cmd.barrier(Stage::Transfer, Stage::Compute)
                    .map_err(|e| compute_err(ERR_CHUNK_FINAL_BARRIER, &e))?;
                self.has_gpu_predicted_routing
                    .store(true, Ordering::Release);
                PREFILL_PREROUTER_HEAD_EVALS_TOTAL.fetch_add(1, Ordering::Relaxed);
                return Ok(true);
            }
        }

        self.dispatch_single_head_mlp(cmd, kernels, head_idx, m_in_binding)?;
        self.copy_single_head_outputs(
            cmd,
            input.owner_layer,
            head_idx,
            input.out_chunk_predictions,
            topk_bytes,
        )?;
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|e| compute_err(ERR_CHUNK_FINAL_BARRIER, &e))?;
        self.has_gpu_predicted_routing
            .store(true, Ordering::Release);
        PREFILL_PREROUTER_HEAD_EVALS_TOTAL.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }

    /// Deduplicate and rank the `[m_len][top_k]` predicted expert ids across a prefill chunk (`L100.D.2`).
    #[must_use]
    pub fn union_chunk_predictions(
        raw_predictions: &[u32],
        m_len: usize,
        top_k: usize,
        num_experts: usize,
        max_budget: usize,
    ) -> Vec<usize> {
        let valid_len = m_len.saturating_mul(top_k).min(raw_predictions.len());
        let mut scores = vec![0usize; num_experts.max(1)];
        let mut seen = vec![false; num_experts.max(1)];
        for (idx, &exp_u32) in raw_predictions.iter().take(valid_len).enumerate() {
            let exp = exp_u32 as usize;
            if exp < num_experts
                && let (Some(sc), Some(sn)) = (scores.get_mut(exp), seen.get_mut(exp))
            {
                *sn = true;
                *sc = sc.saturating_add(top_k.saturating_sub(idx % top_k.max(1)));
            }
        }
        let mut ranked: Vec<(usize, usize)> = scores
            .into_iter()
            .enumerate()
            .filter(|&(exp, _)| matches!(seen.get(exp), Some(true)))
            .collect();
        ranked.sort_by(|&(ea, sa), &(eb, sb)| sb.cmp(&sa).then_with(|| ea.cmp(&eb)));
        ranked
            .into_iter()
            .take(max_budget.max(1))
            .map(|(e, _)| e)
            .collect()
    }

    /// Stage a read-back `[num_heads][top_k]` prediction block into `state.predicted_experts` (`L100.D.2`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `predictions` length does not equal `num_heads * top_k`.
    pub fn stage_all_consumer_predictions(
        &self,
        state: &mut SessionState,
        predictions: &[u32],
    ) -> flm_common::Result<()> {
        let expected = self.geometry.num_heads * self.geometry.top_k;
        if predictions.len() != expected {
            return Err(Error::InvalidShape(format!(
                "device prerouter predictions: got {} ids, expected {expected}",
                predictions.len()
            )));
        }
        state.predicted_experts.clear();
        state.predicted_logits.clear();
        state.record_prerouter_sync_if_streaming();
        for (&owner, row) in self
            .heads
            .owner_layers
            .iter()
            .zip(predictions.chunks_exact(self.geometry.top_k))
        {
            let consumer = owner + CONSUMER_LAYER_OFFSET;
            let indices = row
                .iter()
                .map(|&e| {
                    usize::try_from(e)
                        .map_err(|err| Error::InvalidShape(format!("expert id {e}: {err}")))
                })
                .collect::<flm_common::Result<Vec<usize>>>()?;
            state.predicted_experts.insert(consumer, indices.clone());
            if let Some(oracle) = &mut state.oracle {
                oracle.stage_prediction(consumer, Vec::new(), indices);
            }
        }
        state.prerouter_staged_step = PrerouterStagedStep::Staged(state.step);
        Ok(())
    }
}

impl SessionState {
    /// Stage predictions for **all** consumer layers of decode step 0 from the final prefill chunk
    /// (never truncating by `prefetch_depth`) and issue boundary prefetch tickets (`L100.D.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if boundary prefetch submission fails.
    pub fn finalize_prefill_decode_step0_predictions(
        &mut self,
        model: &Model,
        device_predictions: Option<&[u32]>,
    ) -> flm_common::Result<()> {
        if !model.has_prerouter() || !crate::prefill::is_prefill_prerouter_enabled(self) {
            return Ok(());
        }
        let pre_staged = self.predicted_experts.clone();
        if let Some(preds) = device_predictions
            && let Some(gpu) = self.gpu_state.clone()
            && let Some(prerouter_stage) = gpu.prerouter.as_ref()
        {
            prerouter_stage.stage_all_consumer_predictions(self, preds)?;
        } else {
            self.stage_prerouter_at_token_boundary(model);
        }

        let is_consumer_layer = |idx: usize| -> bool {
            if let Some(batched) = &model.batched_prerouter
                && batched.owner_layers.iter().any(|&o| o + 1 == idx)
            {
                return true;
            }
            if idx > 0
                && let Some(prev_layer) = model.layers.get(idx - 1)
                && prev_layer.prerouter.is_some()
            {
                return true;
            }
            false
        };

        let hidden_dim = model.config.hidden_size;
        for (layer_idx, layer) in model.layers.iter().enumerate() {
            let flm_model::MlpModule::Moe(moe) = &layer.mlp else {
                continue;
            };
            if !is_consumer_layer(layer_idx) {
                continue;
            }
            if self
                .predicted_experts
                .get(&layer_idx)
                .is_none_or(Vec::is_empty)
            {
                let fallback = pre_staged
                    .get(&layer_idx)
                    .filter(|v| !v.is_empty())
                    .cloned()
                    .or_else(|| {
                        self.model_state
                            .prev_topk
                            .get(layer_idx)
                            .and_then(Option::as_ref)
                            .filter(|v| !v.is_empty())
                            .cloned()
                    })
                    .unwrap_or_else(|| {
                        let h_slice = self
                            .model_state
                            .last_hidden
                            .get(..hidden_dim)
                            .unwrap_or(&[]);
                        predict_layer_gate_topk(moe, h_slice)
                    });
                if !fallback.is_empty() {
                    self.predicted_experts.insert(layer_idx, fallback);
                }
            }
        }
        if let Some(oracle) = &mut self.oracle {
            for (&consumer_layer, indices) in &self.predicted_experts {
                oracle.stage_prediction(consumer_layer, Vec::new(), indices.clone());
            }
        }
        self.prerouter_staged_step = PrerouterStagedStep::Staged(self.step);
        if self.is_streaming_active() {
            let saved_predictions = self.predicted_experts.clone();
            let _prefetched = self.trigger_prerouter_prefetch_all_with_model(model)?;
            self.predicted_experts = saved_predictions;
            if let Some(oracle) = &mut self.oracle {
                for (&consumer_layer, indices) in &self.predicted_experts {
                    oracle.stage_prediction(consumer_layer, Vec::new(), indices.clone());
                }
            }
        }
        Ok(())
    }
}

fn predict_layer_gate_topk(moe: &flm_model::modules::MoeBlock, hidden: &[f32]) -> Vec<usize> {
    let top_k = moe.top_k.max(1).min(moe.num_experts.max(1));
    if hidden.is_empty() || moe.gate_weight.len() < moe.num_experts * hidden.len() {
        return (0..top_k).collect();
    }
    let h_dim = hidden.len();
    let mut scored: Vec<(usize, f32)> = (0..moe.num_experts)
        .map(|exp| {
            let row = moe
                .gate_weight
                .get(exp * h_dim..(exp + 1) * h_dim)
                .unwrap_or(&[]);
            (exp, row.iter().zip(hidden).map(|(&w, &x)| w * x).sum())
        })
        .collect();
    scored.sort_by(|&(ea, sa), &(eb, sb)| sb.total_cmp(&sa).then_with(|| ea.cmp(&eb)));
    scored.into_iter().take(top_k).map(|(e, _)| e).collect()
}
