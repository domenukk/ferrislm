//! Multi-device / multi-phone layer-range pipeline sharding for `qwen4exp` / Strata models.
//!
//! Splits the `n_layers` (`48`) Latent Sparse MoE stack into contiguous `[start_layer..end_layer)`
//! shards so each phone holds its assigned trunk, `latent_dense` (`D`/`U`), and all `512` routed
//! MoE experts permanently resident in unified memory (`0` per-token flash expert streaming),
//! forwarding single-token ([`StrataShardActivationPacket`]) or batched multi-token
//! ([`StrataShardBatchPacket`]) Hyper-Connection + PLE frames in `f32`, `bf16`, or `q8_0` format.

use std::{ops::Range, sync::Arc};

use flm_common::{Error, Instant, Result};
use flm_quant::strata::{
    STRATA_TYPE_BF16, STRATA_TYPE_Q4_0, STRATA_TYPE_Q8_0, strata_type_row_bytes,
};
use gpu_compute::device::ComputeDevice;

pub(super) use super::shard_wire::{WIRE_HEADER_BYTES, q8_0_encoded_bytes};
use super::{
    super::{
        gpu_accel::{
            HotWeightPackSpec, StrataGpuAccel, StrataGpuPolicy, align_f32_stride,
            should_skip_small_uma_shared_expert, usize_to_u64_saturating,
        },
        layout::TrunkLayout,
        mtp::StrataRangeStateSnapshot,
        num::{elapsed_ns, sub, sub_mut},
        ops_batch::{
            HcReadBatchBuffers, LayerSlice, TokenBatchSpan, hc_read_batch, quantize_rows_q8_1,
            run_layer_batch, run_layer_batch_with_snapshots,
        },
        ops_moe::MoeLayerInputs,
        ple_prefetch::compute_batch_ngram_rows_advancing,
        storage::{LatentDenseSpec, LinearGemmShape, StrataWeightBackend, dispatch_linear_gemm},
    },
    StrataModel, StrataSessionState, StrataStageProfile,
    shard_wire::{StrataShardActivationPacket, StrataShardBatchPacket},
};

#[inline]
const fn is_gpu_linear_type(ggml_type: u32) -> bool {
    matches!(
        ggml_type,
        STRATA_TYPE_Q8_0 | STRATA_TYPE_Q4_0 | STRATA_TYPE_BF16
    )
}

/// Checks before compiling WGSL shaders whether `StrataGpuPolicy::Auto` on a native resident-`mmap`
/// UMA shard would upload zero weights (skipping redundant 9-shader startup compile).
pub(super) fn auto_policy_will_upload_any_weight(
    dev: &dyn ComputeDevice,
    budget_bytes: u64,
    backend: &StrataWeightBackend,
    layout: &TrunkLayout,
    profile_is_uma: bool,
) -> bool {
    if !should_skip_small_uma_shared_expert(backend, profile_is_uma, 0) {
        return true;
    }
    let caps = dev.caps();
    let max_bind = caps.max_storage_buffer_range.min(caps.max_buffer_size);

    for layer in &layout.layers {
        let (g_sp, u_sp, d_sp) = (
            layer.moe.shared_gate,
            layer.moe.shared_up,
            layer.moe.shared_down,
        );
        if layer.span_bytes == 0 || g_sp.byte_len == 0 || u_sp.byte_len == 0 || d_sp.byte_len == 0 {
            continue;
        }
        let weight_bytes = usize_to_u64_saturating(g_sp.byte_len + u_sp.byte_len + d_sp.byte_len);
        if should_skip_small_uma_shared_expert(backend, profile_is_uma, weight_bytes) {
            continue;
        }
        if !is_gpu_linear_type(g_sp.ggml_type)
            || !is_gpu_linear_type(u_sp.ggml_type)
            || !is_gpu_linear_type(d_sp.ggml_type)
        {
            continue;
        }
        let max_sh_bind =
            usize_to_u64_saturating(g_sp.byte_len.max(u_sp.byte_len).max(d_sp.byte_len));
        let has_fused_down = matches!(d_sp.ggml_type, STRATA_TYPE_Q8_0 | STRATA_TYPE_Q4_0);
        let mid_extra = if has_fused_down { 0 } else { g_sp.ne1 };
        let sh_need = weight_bytes.saturating_add(usize_to_u64_saturating(
            (2 * g_sp.ne0 + 2 * align_f32_stride(g_sp.ne1) + mid_extra) * size_of::<f32>(),
        ));
        if max_sh_bind <= max_bind && sh_need <= budget_bytes {
            return true;
        }
    }
    false
}

pub(in super::super) fn open_optional_gpu_with_uma(
    device: Option<Arc<dyn ComputeDevice>>,
    policy: StrataGpuPolicy,
    budget_bytes: u64,
    backend: &StrataWeightBackend,
    layout: &TrunkLayout,
    (du_spec, profile_is_uma): (&LatentDenseSpec, bool),
) -> Result<Option<StrataGpuAccel>> {
    let Some(dev) = device else {
        return Ok(None);
    };
    if policy == StrataGpuPolicy::Disabled {
        return Ok(None);
    }
    if policy == StrataGpuPolicy::Auto
        && !auto_policy_will_upload_any_weight(
            dev.as_ref(),
            budget_bytes,
            backend,
            layout,
            profile_is_uma,
        )
    {
        tracing::info!(
            device = %dev.name(),
            profile_is_uma,
            "skipping Strata WGSL shader compile under Auto: zero weights qualify for GPU upload"
        );
        return Ok(None);
    }
    if profile_is_uma {
        StrataGpuAccel::open_from_backend_with_uma(
            dev,
            policy,
            budget_bytes,
            backend,
            layout,
            HotWeightPackSpec {
                du: du_spec,
                profile_is_uma: true,
            },
        )
        .map(Some)
    } else {
        StrataGpuAccel::open_from_backend(dev, policy, budget_bytes, backend, layout, du_spec)
            .map(Some)
    }
}

pub(in super::super) fn open_optional_gpu(
    device: Option<Arc<dyn ComputeDevice>>,
    policy: StrataGpuPolicy,
    budget_bytes: u64,
    backend: &StrataWeightBackend,
    layout: &TrunkLayout,
    du_spec: &LatentDenseSpec,
) -> Result<Option<StrataGpuAccel>> {
    open_optional_gpu_with_uma(
        device,
        policy,
        budget_bytes,
        backend,
        layout,
        (du_spec, false),
    )
}

impl StrataModel {
    fn validate_batch_ple_dim(&self, layer_range: &Range<usize>, ple_dim: usize) -> Result<()> {
        let h = self.geom.n_embd;
        let range_needs_ple = self
            .geom
            .ple
            .layers
            .iter()
            .any(|&pl| layer_range.contains(&pl));
        if range_needs_ple && ple_dim != h {
            return Err(Error::InvalidShape(format!(
                "batch packet ple_dim {ple_dim} != expected {h} for PLE-containing range {layer_range:?}"
            )));
        }
        if !range_needs_ple && ple_dim != 0 && ple_dim != h {
            return Err(Error::InvalidShape(format!(
                "batch packet ple_dim {ple_dim} must be 0 or {h} for non-PLE range {layer_range:?}"
            )));
        }
        Ok(())
    }

    fn strip_consumed_ple_from_batch(
        &self,
        layer_range: &Range<usize>,
        packet: &mut StrataShardBatchPacket,
    ) {
        if !self.geom.ple.layers.is_empty()
            && self.geom.ple.layers.iter().all(|&pl| pl < layer_range.end)
            && !packet.ple_emb.is_empty()
        {
            packet.ple_emb.clear();
            packet.ple_dim = 0;
        }
    }

    /// Embed `token_id` and gather its 3-gram PLE vector on the head shard (`layer 0`), returning
    /// the initial [`StrataShardActivationPacket`].
    ///
    /// # Errors
    /// Propagates out-of-range token or PLE/embedding read errors.
    pub fn begin_shard_step(
        &self,
        state: &mut StrataSessionState,
        token_id: u32,
        profile: Option<&mut StrataStageProfile>,
    ) -> Result<StrataShardActivationPacket> {
        self.require_embed_tensor("begin_shard_step")?;
        if state.pos >= self.fit_plan.context_len {
            return Err(Error::InvalidShape(format!(
                "shard decode at pos {} >= context_len {}",
                state.pos, self.fit_plan.context_len
            )));
        }
        let h = self.geom.n_embd;
        let hcd = self.geom.hc_dim();
        self.embed_and_gather_ple_single(state, token_id, profile)?;
        let residual_hc = sub(&state.residual, 0, hcd).to_vec();
        let ple_emb = if self.geom.ple.layers.is_empty() {
            Vec::new()
        } else {
            sub(&state.ple_emb, 0, h).to_vec()
        };
        Ok(StrataShardActivationPacket {
            pos: state.pos,
            residual_hc,
            ple_emb,
        })
    }

    /// Execute contiguous `layer_range` (`start..end`) on `packet` using `state`'s per-layer GDN,
    /// QSA KV, and PLE conv states, updating `packet.residual_hc` in place.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on invalid `layer_range` or packet dimensions, or propagates
    /// storage/GPU execution errors.
    pub fn forward_layer_range_step(
        &self,
        state: &mut StrataSessionState,
        layer_range: Range<usize>,
        packet: &mut StrataShardActivationPacket,
        mut profile: Option<&mut StrataStageProfile>,
    ) -> Result<()> {
        if layer_range.is_empty() || layer_range.end > self.geom.n_layers {
            return Err(Error::InvalidShape(format!(
                "invalid Strata layer_range {:?} for n_layers={}",
                layer_range, self.geom.n_layers
            )));
        }
        self.require_loaded_layer_range(&layer_range, "forward_layer_range_step")?;
        let h = self.geom.n_embd;
        let hcd = self.geom.hc_dim();
        if packet.residual_hc.len() != hcd {
            return Err(Error::InvalidShape(format!(
                "packet residual_hc len {} != expected {hcd}",
                packet.residual_hc.len()
            )));
        }
        if !self.geom.ple.layers.is_empty() && packet.ple_emb.len() != h {
            return Err(Error::InvalidShape(format!(
                "packet ple_emb len {} != expected {h}",
                packet.ple_emb.len()
            )));
        }
        sub_mut(&mut state.residual, 0, hcd).copy_from_slice(&packet.residual_hc);
        if !packet.ple_emb.is_empty() {
            sub_mut(&mut state.ple_emb, 0, h).copy_from_slice(&packet.ple_emb);
        }
        let pos = packet.pos;
        for l in layer_range.clone() {
            let Some(layer) = self.layout.layers.get(l) else {
                continue;
            };
            let next_layer = (l + 1 < layer_range.end)
                .then(|| self.layout.layers.get(l + 1))
                .flatten();
            self.backend
                .with_layer_bytes(layer, next_layer, |layer_buf| {
                    self.run_single_layer_on_token(
                        layer,
                        layer_buf,
                        pos,
                        None,
                        state,
                        profile.as_deref_mut(),
                    )
                })?;
        }
        packet
            .residual_hc
            .copy_from_slice(sub(&state.residual, 0, hcd));
        state.pos = pos + 1;
        Ok(())
    }

    /// Run the final `output_hc` readout and `output.weight` LM head on the tail shard (`end == n_layers`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on dimension mismatch or propagates storage/GPU errors.
    pub fn finish_shard_step_lm_head(
        &self,
        state: &mut StrataSessionState,
        packet: &StrataShardActivationPacket,
        logits_out: &mut [f32],
        profile: Option<&mut StrataStageProfile>,
    ) -> Result<()> {
        self.require_lm_head_tensors("finish_shard_step_lm_head")?;
        if logits_out.len() != self.geom.n_vocab {
            return Err(Error::InvalidShape(format!(
                "logits_out len {} != vocab {}",
                logits_out.len(),
                self.geom.n_vocab
            )));
        }
        let hcd = self.geom.hc_dim();
        if packet.residual_hc.len() != hcd {
            return Err(Error::InvalidShape(format!(
                "packet residual_hc len {} != expected {hcd}",
                packet.residual_hc.len()
            )));
        }
        sub_mut(&mut state.residual, 0, hcd).copy_from_slice(&packet.residual_hc);
        self.compute_lm_head(state, logits_out, profile)
    }

    /// Embed a contiguous multi-token chunk (`prefill` or speculative draft batch) and gather its
    /// 3-gram PLE table rows on the head phone, returning a single [`StrataShardBatchPacket`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on empty batch or context overflow, or propagates storage errors.
    pub fn begin_shard_batch(
        &self,
        state: &mut StrataSessionState,
        tokens: &[u32],
        profile: Option<&mut StrataStageProfile>,
    ) -> Result<StrataShardBatchPacket> {
        self.require_embed_tensor("begin_shard_batch")?;
        if tokens.is_empty() {
            return Err(Error::InvalidShape(
                "begin_shard_batch requires at least one token".to_owned(),
            ));
        }
        let nt = tokens.len();
        let start_pos = state.pos;
        if start_pos.saturating_add(nt) > self.fit_plan.context_len {
            return Err(Error::InvalidShape(format!(
                "shard batch [{}..{}) exceeds context_len {}",
                start_pos,
                start_pos.saturating_add(nt),
                self.fit_plan.context_len
            )));
        }

        let h = self.geom.n_embd;
        let hcd = self.geom.hc_dim();
        state.ensure_batch_capacity(nt, &self.geom);

        let has_ple = !self.geom.ple.layers.is_empty();
        let all_row_ids = if has_ple && self.ple_reader.is_some() {
            let mut ids = vec![0u32; nt * self.geom.ple.total_heads];
            compute_batch_ngram_rows_advancing(tokens, &mut state.ple, &self.geom.ple, &mut ids)?;
            ids
        } else {
            Vec::new()
        };

        let track_profile = profile.is_some();
        let mut ple_emb = if has_ple {
            vec![0.0_f32; nt * h]
        } else {
            Vec::new()
        };
        let (emb_ns, ple_ns) = {
            let embed_fn = |st: &mut StrataSessionState| -> Result<u64> {
                let t0 = track_profile.then(Instant::now);
                for (ti, &tok) in tokens.iter().enumerate() {
                    self.backend.embed_token(
                        &self.layout,
                        &self.geom,
                        tok,
                        &mut st.staging,
                        sub_mut(&mut st.mixed, 0, h),
                    )?;
                    let r_tok = sub_mut(&mut st.batch_residuals, ti * hcd, hcd);
                    for c in 0..self.geom.hc_count {
                        sub_mut(r_tok, c * h, h).copy_from_slice(sub(&st.mixed, 0, h));
                    }
                }
                Ok(t0.map_or(0, elapsed_ns))
            };
            let ple_fn = |dst: &mut [f32]| -> Result<u64> {
                let Some(ref reader) = self.ple_reader else {
                    return Ok(0);
                };
                let t0 = track_profile.then(Instant::now);
                if let Some(pf) = self.ple_prefetcher() {
                    pf.gather_rows_into(reader, &all_row_ids, dst)?;
                } else {
                    reader.gather_batch_into(&all_row_ids, dst)?;
                }
                Ok(t0.map_or(0, elapsed_ns))
            };
            #[cfg(not(target_arch = "wasm32"))]
            if all_row_ids.is_empty() {
                (embed_fn(state)?, 0)
            } else {
                std::thread::scope(|scope| {
                    let hdl = scope.spawn(|| ple_fn(&mut ple_emb));
                    let emb_ns = embed_fn(state)?;
                    let ple_ns = match hdl.join() {
                        Ok(res) => res?,
                        Err(_panic) => {
                            return Err(Error::Compute("PLE gather thread panicked".to_owned()));
                        }
                    };
                    Ok((emb_ns, ple_ns))
                })?
            }
            #[cfg(target_arch = "wasm32")]
            {
                let emb_ns = embed_fn(state)?;
                let ple_ns = if all_row_ids.is_empty() {
                    0
                } else {
                    ple_fn(&mut ple_emb)?
                };
                (emb_ns, ple_ns)
            }
        };
        if let Some(prof) = profile {
            prof.embed_ns += emb_ns;
            prof.ple_gather_ns += ple_ns;
        }
        let ple_dim = if has_ple {
            sub_mut(&mut state.batch_ple_embs, 0, nt * h).copy_from_slice(&ple_emb);
            h
        } else {
            0
        };

        Ok(StrataShardBatchPacket {
            start_pos,
            batch_tokens: nt,
            hc_dim: hcd,
            ple_dim,
            residual_hc: sub(&state.batch_residuals, 0, nt * hcd).to_vec(),
            ple_emb,
        })
    }

    /// Execute contiguous `layer_range` (`start..end`) across all `packet.batch_tokens` tokens in
    /// layer-major order, updating per-layer GDN/QSA/PLE state and `packet.residual_hc` in place.
    ///
    /// Strips `packet.ple_emb` (`ple_dim = 0`) once every configured PLE layer lies strictly below
    /// `layer_range.end`, eliminating wasted PLE wire bytes on all downstream stages.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on invalid `layer_range`, context bounds, or packet shape,
    /// or propagates storage/GPU execution errors.
    pub fn forward_layer_range_batch(
        &self,
        state: &mut StrataSessionState,
        layer_range: Range<usize>,
        packet: &mut StrataShardBatchPacket,
        mut profile: Option<&mut StrataStageProfile>,
    ) -> Result<()> {
        if layer_range.is_empty() || layer_range.end > self.geom.n_layers {
            return Err(Error::InvalidShape(format!(
                "invalid Strata layer_range {:?} for n_layers={}",
                layer_range, self.geom.n_layers
            )));
        }
        self.require_loaded_layer_range(&layer_range, "forward_layer_range_batch")?;
        let (res_len, ple_len) = packet.validate_shape()?;
        let nt = packet.batch_tokens;
        let base_pos = packet.start_pos;
        if base_pos.saturating_add(nt) > self.fit_plan.context_len {
            return Err(Error::InvalidShape(format!(
                "shard batch [{}..{}) exceeds context_len {}",
                base_pos,
                base_pos.saturating_add(nt),
                self.fit_plan.context_len
            )));
        }
        let h = self.geom.n_embd;
        let hcd = self.geom.hc_dim();
        if packet.hc_dim != hcd {
            return Err(Error::InvalidShape(format!(
                "batch packet hc_dim {} != expected {hcd}",
                packet.hc_dim
            )));
        }
        self.validate_batch_ple_dim(&layer_range, packet.ple_dim)?;

        state.ensure_batch_capacity(nt, &self.geom);
        sub_mut(&mut state.batch_residuals, 0, res_len).copy_from_slice(&packet.residual_hc);
        if ple_len > 0 && packet.ple_dim == h {
            sub_mut(&mut state.batch_ple_embs, 0, ple_len).copy_from_slice(&packet.ple_emb);
        }

        let force_all_gpu = self
            .gpu
            .as_ref()
            .is_some_and(|gpu| gpu.policy() == StrataGpuPolicy::ForceAll);
        for l in layer_range.clone() {
            let Some(layer) = self.layout.layers.get(l) else {
                continue;
            };
            let next_layer = (l + 1 < layer_range.end)
                .then(|| self.layout.layers.get(l + 1))
                .flatten();
            self.backend
                .with_layer_bytes(layer, next_layer, |layer_buf| {
                    if nt >= 2 && !force_all_gpu {
                        let ell = self.experts.latent_dim;
                        let n_exp = self.geom.n_expert;
                        let Some(exp_spec) = self.experts.layers.get(l) else {
                            return Ok(());
                        };
                        let moe_inp = MoeLayerInputs {
                            moe_w: &layer.moe,
                            layer_buf,
                            exp_spec,
                            du_spec: &self.du_spec,
                            layer_labels: sub(&self.labels, l * n_exp, n_exp),
                            layer_inv_scale: self
                                .inv_colscales
                                .as_deref()
                                .map(|all| sub(all, l * ell, ell)),
                            geom: &self.geom,
                            backend: &self.backend,
                            gpu: self.gpu.as_ref(),
                        };
                        run_layer_batch(
                            LayerSlice {
                                layout: layer,
                                bytes: layer_buf,
                            },
                            TokenBatchSpan {
                                base_pos,
                                count: nt,
                            },
                            &self.rope,
                            &moe_inp,
                            state,
                            profile.as_deref_mut(),
                        )
                    } else {
                        for ti in 0..nt {
                            self.run_single_layer_on_token(
                                layer,
                                layer_buf,
                                base_pos + ti,
                                Some(ti),
                                state,
                                profile.as_deref_mut(),
                            )?;
                        }
                        Ok(())
                    }
                })?;
        }

        packet
            .residual_hc
            .copy_from_slice(sub(&state.batch_residuals, 0, res_len));
        self.strip_consumed_ple_from_batch(&layer_range, packet);
        state.pos = base_pos + nt;
        if let Some(prof) = profile {
            prof.tokens += nt as u64;
        }
        Ok(())
    }

    fn compute_lm_head_batch_cpu(
        &self,
        state: &mut StrataSessionState,
        residual_hc: &[f32],
        nt: usize,
        logits_out: &mut [f32],
        mut profile: Option<&mut StrataStageProfile>,
    ) -> Result<()> {
        let h = self.geom.n_embd;
        let vocab = self.geom.n_vocab;
        state.ensure_batch_capacity(nt, &self.geom);

        let t_hc = profile.is_some().then(Instant::now);
        let out_hc_buf = self.backend.output_hc_slice(&self.layout)?;
        hc_read_batch(
            residual_hc,
            &self.layout.output_hc,
            out_hc_buf,
            &self.geom,
            nt,
            HcReadBatchBuffers {
                xn: &mut state.batch_hc_xn,
                lo: &mut state.batch_hc_lo,
                up: &mut state.batch_hc_up,
                mixed: &mut state.batch_mixed,
                inject: &mut state.batch_inject,
            },
        );
        if let (Some(p), Some(st)) = (profile.as_deref_mut(), t_hc) {
            p.hc_ns += elapsed_ns(st);
        }

        let t_lm = profile.is_some().then(Instant::now);
        let mixed_all = sub(&state.batch_mixed, 0, nt * h);
        let span = self.layout.output_weight;
        let x_q8_all = if span.ggml_type == STRATA_TYPE_BF16 {
            Vec::new()
        } else {
            quantize_rows_q8_1(mixed_all, h, nt)
        };
        if let Some(w_bytes) = self.backend.resident_lm_head_bytes(&self.layout)? {
            dispatch_linear_gemm(
                span.ggml_type,
                w_bytes,
                LinearGemmShape {
                    in_cols: h,
                    out_rows: vocab,
                    batch: nt,
                },
                mixed_all,
                &x_q8_all,
                logits_out,
            )?;
        } else {
            let row_bytes = strata_type_row_bytes(span.ggml_type, h)?;
            let chunk_rows = state
                .staging
                .lm_head_chunk
                .len()
                .div_euclid(row_bytes.max(1))
                .max(1)
                .min(vocab);
            let mut chunk_logits = vec![0.0_f32; nt * chunk_rows];
            let mut r0 = 0usize;
            while r0 < vocab {
                let take = (vocab - r0).min(chunk_rows);
                let need_bytes = take * row_bytes;
                if state.staging.lm_head_chunk.len() < need_bytes {
                    state.staging.lm_head_chunk.resize(need_bytes, 0);
                }
                let off = span.file_offset.saturating_add(
                    usize_to_u64_saturating(r0).saturating_mul(usize_to_u64_saturating(row_bytes)),
                );
                let w_slice = sub_mut(&mut state.staging.lm_head_chunk, 0, need_bytes);
                self.backend.read_skeleton_range(off, w_slice)?;
                let out_chunk = sub_mut(&mut chunk_logits, 0, nt * take);
                dispatch_linear_gemm(
                    span.ggml_type,
                    w_slice,
                    LinearGemmShape {
                        in_cols: h,
                        out_rows: take,
                        batch: nt,
                    },
                    mixed_all,
                    &x_q8_all,
                    out_chunk,
                )?;
                for ti in 0..nt {
                    sub_mut(logits_out, ti * vocab + r0, take).copy_from_slice(sub(
                        out_chunk,
                        ti * take,
                        take,
                    ));
                }
                r0 += take;
            }
        }
        if let (Some(p), Some(st)) = (profile, t_lm) {
            p.lm_head_ns += elapsed_ns(st);
        }
        Ok(())
    }

    /// Run `output_hc` readout and `output.weight` LM head for a completed [`StrataShardBatchPacket`].
    ///
    /// Accepts either `logits_out.len() == n_vocab` (computes last-token logits for prefill) or
    /// `logits_out.len() == batch_tokens * n_vocab` (computes per-token logits for speculative
    /// draft verification via a single batched GEMM reading `output.weight` once).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on packet or output length mismatch, or propagates LM head errors.
    pub fn finish_shard_batch_lm_head(
        &self,
        state: &mut StrataSessionState,
        packet: &StrataShardBatchPacket,
        logits_out: &mut [f32],
        mut profile: Option<&mut StrataStageProfile>,
    ) -> Result<()> {
        self.require_lm_head_tensors("finish_shard_batch_lm_head")?;
        let _dims = packet.validate_shape()?;
        let hcd = self.geom.hc_dim();
        let vocab = self.geom.n_vocab;
        let nt = packet.batch_tokens;
        if packet.hc_dim != hcd {
            return Err(Error::InvalidShape(format!(
                "batch packet hc_dim {} != expected {hcd}",
                packet.hc_dim
            )));
        }
        let all_tokens_len = nt
            .checked_mul(vocab)
            .ok_or_else(|| Error::InvalidShape("batch logits length overflow".to_owned()))?;
        if logits_out.len() == vocab {
            let last_r = sub(&packet.residual_hc, (nt - 1) * hcd, hcd);
            sub_mut(&mut state.residual, 0, hcd).copy_from_slice(last_r);
            return self.compute_lm_head(state, logits_out, profile);
        }
        if logits_out.len() == all_tokens_len {
            let use_gpu_lm = self
                .gpu
                .as_ref()
                .is_some_and(StrataGpuAccel::has_gpu_lm_head);
            if nt >= 2 && !use_gpu_lm {
                return self.compute_lm_head_batch_cpu(
                    state,
                    &packet.residual_hc,
                    nt,
                    logits_out,
                    profile,
                );
            }
            for ti in 0..nt {
                let tok_r = sub(&packet.residual_hc, ti * hcd, hcd);
                sub_mut(&mut state.residual, 0, hcd).copy_from_slice(tok_r);
                let out_slice = sub_mut(logits_out, ti * vocab, vocab);
                self.compute_lm_head(state, out_slice, profile.as_deref_mut())?;
            }
            return Ok(());
        }
        Err(Error::InvalidShape(format!(
            "batch logits_out len {} must equal vocab ({vocab}) or batch_tokens * vocab ({all_tokens_len})",
            logits_out.len()
        )))
    }

    /// Embeds a speculative `[last_token, d_1..d_K]` batch and records the post-step `prev_tokens`
    /// n-gram window after every token into `prev_tokens_steps` for exact rejection rollback.
    ///
    /// # Errors
    /// Propagates empty-batch, context-overflow, embedding, or PLE prefetch/gather errors.
    pub fn begin_shard_speculative_batch(
        &self,
        state: &mut StrataSessionState,
        tokens: &[u32],
        prev_tokens_steps: &mut Vec<Vec<i32>>,
    ) -> Result<StrataShardBatchPacket> {
        prev_tokens_steps.clear();
        let saved_prev = state.ple.prev_tokens.clone();
        let pkt = self.begin_shard_batch(state, tokens, None)?;
        let mut cursor = saved_prev;
        for &tok in tokens {
            let tok_i32 = i32::try_from(tok)
                .map_err(|err| Error::InvalidShape(format!("token_id overflows i32: {err}")))?;
            if !cursor.is_empty() {
                cursor.rotate_left(1);
                if let Some(last) = cursor.last_mut() {
                    *last = tok_i32;
                }
            }
            prev_tokens_steps.push(cursor.clone());
        }
        Ok(pkt)
    }

    /// Restores the head session's 3-gram PLE predecessor window after a speculative rollback.
    pub fn restore_head_ple_prev_tokens(&self, state: &mut StrataSessionState, prev: &[i32]) {
        if state.ple.prev_tokens.len() == prev.len() {
            state.ple.prev_tokens.copy_from_slice(prev);
        } else {
            tracing::debug!(
                expected = self.geom.ple.ngram_size.saturating_sub(1),
                got = prev.len(),
                "ignored mismatched PLE prev_tokens rollback slice"
            );
        }
    }

    /// Executes `layer_range` across `packet` in layer-major batched order (`nt >= 2`) and appends
    /// a per-token [`StrataRangeStateSnapshot`] (`base_pos + ti + 1`) to `snapshots_out` so
    /// speculative draft rejections roll back GDN, QSA, and Layer-1 PLE state cleanly.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on invalid range/shape or propagates storage/GPU errors.
    pub fn forward_layer_range_speculative_batch(
        &self,
        state: &mut StrataSessionState,
        layer_range: Range<usize>,
        packet: &mut StrataShardBatchPacket,
        snapshots_out: &mut Vec<StrataRangeStateSnapshot>,
    ) -> Result<()> {
        if layer_range.is_empty() || layer_range.end > self.geom.n_layers {
            return Err(Error::InvalidShape(format!(
                "invalid Strata layer_range {:?} for n_layers={}",
                layer_range, self.geom.n_layers
            )));
        }
        self.require_loaded_layer_range(&layer_range, "forward_layer_range_speculative_batch")?;
        let (res_len, ple_len) = packet.validate_shape()?;
        let nt = packet.batch_tokens;
        let base_pos = packet.start_pos;
        if base_pos.saturating_add(nt) > self.fit_plan.context_len {
            return Err(Error::InvalidShape(format!(
                "shard speculative batch [{}..{}) exceeds context_len {}",
                base_pos,
                base_pos.saturating_add(nt),
                self.fit_plan.context_len
            )));
        }
        let h = self.geom.n_embd;
        let hcd = self.geom.hc_dim();
        if packet.hc_dim != hcd {
            return Err(Error::InvalidShape(format!(
                "shard speculative batch hc_dim {} != expected {hcd}",
                packet.hc_dim
            )));
        }
        self.validate_batch_ple_dim(&layer_range, packet.ple_dim)?;

        state.ensure_batch_capacity(nt, &self.geom);
        sub_mut(&mut state.batch_residuals, 0, res_len).copy_from_slice(&packet.residual_hc);
        if ple_len > 0 && packet.ple_dim == h {
            sub_mut(&mut state.batch_ple_embs, 0, ple_len).copy_from_slice(&packet.ple_emb);
        }

        let force_all_gpu = self
            .gpu
            .as_ref()
            .is_some_and(|gpu| gpu.policy() == StrataGpuPolicy::ForceAll);
        if nt >= 2 && !force_all_gpu {
            let mut n_gdn = 0usize;
            let mut n_qsa = 0usize;
            for l in layer_range.clone() {
                if let Some(layer) = self.layout.layers.get(l) {
                    n_gdn += usize::from(layer.gdn_ordinal.is_some());
                    n_qsa += usize::from(layer.qsa_ordinal.is_some());
                }
            }
            let mut batch_snaps: Vec<StrataRangeStateSnapshot> = (0..nt)
                .map(|ti| {
                    StrataRangeStateSnapshot::with_capacities(base_pos + ti + 1, n_gdn, n_qsa)
                })
                .collect();
            for l in layer_range.clone() {
                let Some(layer) = self.layout.layers.get(l) else {
                    continue;
                };
                let next_layer = (l + 1 < layer_range.end)
                    .then(|| self.layout.layers.get(l + 1))
                    .flatten();
                self.backend
                    .with_layer_bytes(layer, next_layer, |layer_buf| {
                        let ell = self.experts.latent_dim;
                        let n_exp = self.geom.n_expert;
                        let Some(exp_spec) = self.experts.layers.get(l) else {
                            return Ok(());
                        };
                        let moe_inp = MoeLayerInputs {
                            moe_w: &layer.moe,
                            layer_buf,
                            exp_spec,
                            du_spec: &self.du_spec,
                            layer_labels: sub(&self.labels, l * n_exp, n_exp),
                            layer_inv_scale: self
                                .inv_colscales
                                .as_deref()
                                .map(|all| sub(all, l * ell, ell)),
                            geom: &self.geom,
                            backend: &self.backend,
                            gpu: self.gpu.as_ref(),
                        };
                        run_layer_batch_with_snapshots(
                            LayerSlice {
                                layout: layer,
                                bytes: layer_buf,
                            },
                            TokenBatchSpan {
                                base_pos,
                                count: nt,
                            },
                            &self.rope,
                            &moe_inp,
                            state,
                            &mut batch_snaps,
                        )
                    })?;
            }
            snapshots_out.extend(batch_snaps);
        } else {
            for ti in 0..nt {
                let pos = base_pos + ti;
                for l in layer_range.clone() {
                    let Some(layer) = self.layout.layers.get(l) else {
                        continue;
                    };
                    let next_layer = (l + 1 < layer_range.end)
                        .then(|| self.layout.layers.get(l + 1))
                        .flatten();
                    self.backend
                        .with_layer_bytes(layer, next_layer, |layer_buf| {
                            self.run_single_layer_on_token(
                                layer,
                                layer_buf,
                                pos,
                                Some(ti),
                                state,
                                None,
                            )
                        })?;
                }
                snapshots_out.push(self.capture_range_snapshot(
                    state,
                    layer_range.clone(),
                    pos + 1,
                ));
            }
        }

        packet
            .residual_hc
            .copy_from_slice(sub(&state.batch_residuals, 0, res_len));
        self.strip_consumed_ple_from_batch(&layer_range, packet);
        state.pos = base_pos + nt;
        Ok(())
    }

    pub(super) fn run_with_ple_readahead(
        &self,
        row_ids: &[u32],
        state: &mut StrataSessionState,
        ple_into_batch: bool,
        ple_elems: usize,
        mut run_range: impl FnMut(&mut StrataSessionState, Range<usize>) -> Result<()>,
    ) -> Result<u64> {
        let n_layers = self.geom.n_layers;
        let first_ple = self.geom.ple.layers.iter().copied().min();
        let (Some(_ple_layer), Some(reader)) = (first_ple, self.ple_reader.as_ref()) else {
            run_range(state, 0..n_layers)?;
            return Ok(0);
        };
        if row_ids.is_empty() {
            run_range(state, 0..n_layers)?;
            return Ok(0);
        }
        let gather = |st: &mut StrataSessionState,
                      pf: Option<&super::super::ple_prefetch::PleRowPrefetcher>|
         -> Result<u64> {
            let started = Instant::now();
            let dst = sub_mut(
                if ple_into_batch {
                    &mut st.batch_ple_embs
                } else {
                    &mut st.ple_emb
                },
                0,
                ple_elems,
            );
            match pf {
                Some(p) => p.gather_rows_into(reader, row_ids, dst)?,
                None => reader.gather_batch_into(row_ids, dst)?,
            }
            Ok(elapsed_ns(started))
        };
        let prefetcher = self.ple_prefetcher();
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ple_layer) = first_ple.filter(|&p| p > 0 && p < n_layers)
            && let Some(ref pf) = prefetcher
        {
            std::thread::scope(|scope| -> Result<()> {
                let pf_ref = pf.as_ref();
                let handle = scope.spawn(move || pf_ref.prefetch_rows(reader, row_ids));
                let layers_res = run_range(state, 0..ple_layer);
                let pf_join = match handle.join() {
                    Ok(res) => res,
                    Err(_panic) => Err(Error::Compute("PLE prefetch thread panicked".to_owned())),
                };
                layers_res?;
                let warmed = pf_join?;
                tracing::trace!(warmed, ple_layer, "overlapped pre-PLE row prefetch");
                Ok(())
            })?;
            let gather_ns = gather(state, Some(pf.as_ref()))?;
            run_range(state, ple_layer..n_layers)?;
            return Ok(gather_ns);
        }
        let gather_ns = gather(state, prefetcher.as_deref())?;
        run_range(state, 0..n_layers)?;
        Ok(gather_ns)
    }
}

pub(crate) const fn set_strata_session_pos(state: &mut StrataSessionState, pos: usize) {
    state.pos = pos;
}
