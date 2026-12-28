//! Byte-footprint and MoE-topology sizing queries on [`super::ModelSpec`].

use std::mem::size_of;

use super::{AttentionSpec, ExpertBundleLayout, ExpertLayout, MlpSpec, ModelSpec, ResidencyPolicy};
use crate::{Error, plan::MlpKind};

impl ModelSpec {
    /// Returns the maximum sequence / context length (`max_position_embeddings`).
    #[must_use]
    pub const fn max_position_embeddings(&self) -> usize {
        self.dims.max_position_embeddings
    }

    /// Compute the byte size of one expert bundle from the model dimensions and quantization scheme.
    ///
    /// Formula: `intermediate * row_bytes(hidden) * 2 + hidden * row_bytes(intermediate)` (`docs/design/multi_arch.md` §14.8).
    #[must_use]
    pub fn expert_bundle_bytes(&self) -> usize {
        let hidden = self.dims.hidden_size;
        for mlp in &self.mlp_cfgs {
            if let MlpSpec::Moe(moe) = mlp {
                let intermediate = moe.intermediate;
                if matches!(self.quant, super::QuantScheme::Mxfp4) {
                    let proj = |out_f: usize, in_f: usize| {
                        let w = out_f.saturating_mul(
                            self.quant.part_row_bytes(super::WeightPart::Weight, in_f),
                        );
                        let s = out_f
                            .saturating_mul(
                                self.quant.part_row_bytes(super::WeightPart::Scales, in_f),
                            )
                            .next_multiple_of(4);
                        w.saturating_add(s)
                    };
                    return proj(intermediate, hidden)
                        .saturating_mul(2)
                        .saturating_add(proj(hidden, intermediate));
                }
                let gate_up = intermediate
                    .saturating_mul(self.quant.row_bytes(hidden))
                    .saturating_mul(moe.act.num_up_projections());
                let down = hidden.saturating_mul(self.quant.row_bytes(intermediate));
                return gate_up.saturating_add(down);
            }
        }
        0
    }

    /// Derive the packed byte layout of one streamed expert bundle for this model.
    ///
    /// Returns `Ok(None)` for dense architectures, which have no expert bundles.
    ///
    /// # Errors
    /// Returns [`Error`] if the quantisation scheme or expert geometry cannot be
    /// addressed by the streamed slot-pool gather kernels.
    pub fn expert_bundle_layout(&self) -> Result<Option<ExpertBundleLayout>, Error> {
        for mlp in &self.mlp_cfgs {
            if let MlpSpec::Moe(moe) = mlp {
                return ExpertBundleLayout::new(
                    self.quant,
                    self.dims.hidden_size,
                    moe.intermediate,
                )
                .map(Some);
            }
        }
        Ok(None)
    }

    /// Returns `true` if this model architecture is dense (no `MoE` layers).
    #[must_use]
    pub fn is_dense(&self) -> bool {
        !self
            .mlp_cfgs
            .iter()
            .any(|mlp| matches!(mlp, MlpSpec::Moe(_)))
    }

    /// Returns the total number of routed experts ($`N_e`$) per layer if sparse, or 0 if dense.
    #[must_use]
    pub fn n_routed(&self) -> usize {
        for mlp in &self.mlp_cfgs {
            if let MlpSpec::Moe(moe) = mlp {
                return moe.n_routed.get();
            }
        }
        0
    }

    /// Returns the maximum number of routed experts across any layer in the model, or 0 if dense.
    #[must_use]
    pub fn max_routed_experts_per_layer(&self) -> usize {
        let mut max_n = 0usize;
        for mlp in &self.mlp_cfgs {
            if let MlpSpec::Moe(moe) = mlp {
                max_n = max_n.max(moe.n_routed.get());
            }
        }
        max_n
    }

    /// Returns the total number of routed experts across all layers in the model.
    #[must_use]
    pub fn total_routed_experts(&self) -> usize {
        let mut sum = 0usize;
        for plan in &self.layers {
            if let Some(MlpSpec::Moe(moe)) = self.mlp_cfgs.get(plan.mlp_cfg.get()) {
                sum = sum.saturating_add(moe.n_routed.get());
            }
        }
        sum
    }

    /// Returns the expert layout if sparse, or [`ExpertLayout::Stacked`] if dense.
    #[must_use]
    pub fn expert_layout(&self) -> ExpertLayout {
        for plan in &self.layers {
            if let Some(MlpSpec::Moe(moe)) = self.mlp_cfgs.get(plan.mlp_cfg.get()) {
                return moe.layout;
            }
        }
        ExpertLayout::Stacked
    }

    /// Returns the number of layers utilizing an `MoE` block.
    #[must_use]
    pub fn num_moe_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|p| matches!(self.mlp_cfgs.get(p.mlp_cfg.get()), Some(MlpSpec::Moe(_))))
            .count()
    }

    /// Returns the number of routed experts activated per token ($K$), or 0 if dense.
    #[must_use]
    pub fn num_experts_per_tok(&self) -> usize {
        for mlp in &self.mlp_cfgs {
            if let MlpSpec::Moe(moe) = mlp {
                return moe.top_k.get();
            }
        }
        0
    }

    /// Minimum viable expert slots required to run inference without cache deadlock (`docs/design/target_model.md` §2.11.3).
    ///
    /// Formula: `MIN_SLOTS = active_experts_per_token * 2` (minimum 16 for sparse models, 0 for dense).
    #[must_use]
    pub fn min_slots(&self) -> usize {
        if self.is_dense() {
            0
        } else {
            self.active_experts_per_token().saturating_mul(2).max(16)
        }
    }

    /// Number of routed experts touched across all MoE layers in a single decode token step (`num_moe_layers * top_k`).
    #[must_use]
    pub fn active_experts_per_token(&self) -> usize {
        let moe_layers = self
            .layers
            .iter()
            .filter(|l| matches!(l.mlp, MlpKind::Moe))
            .count();
        moe_layers.saturating_mul(self.num_experts_per_tok())
    }

    /// Total byte size of fixed per-session recurrent and causal-conv/token-shift states (`docs/design/target_model.md` §2.7, `docs/design/gpu_and_streaming.md` §7.7).
    ///
    /// Evaluates per-layer `f32` recurrent state across `Kda`, `Mamba2`, and `Rwkv7` layers.
    #[must_use]
    pub fn recurrent_state_bytes(&self) -> usize {
        let f32_bytes = size_of::<f32>();
        let mut total = 0usize;
        for plan in &self.layers {
            match self.attn_cfgs.get(plan.attn_cfg.get()) {
                Some(AttentionSpec::Kda(kda)) => {
                    let s_bytes = kda
                        .num_heads
                        .get()
                        .saturating_mul(kda.head_dim)
                        .saturating_mul(kda.head_dim)
                        .saturating_mul(f32_bytes);
                    let conv_bytes = 3usize
                        .saturating_mul(kda.conv_dim)
                        .saturating_mul(kda.conv_kernel_size.saturating_sub(1))
                        .saturating_mul(f32_bytes);
                    total = total.saturating_add(s_bytes).saturating_add(conv_bytes);
                }
                Some(AttentionSpec::Mamba2(m)) => {
                    let d_inner = m.num_heads.get().saturating_mul(m.head_dim);
                    let conv_channels = self
                        .quirks
                        .mixer_stack()
                        .and_then(|s| s.delta_product)
                        .map_or(d_inner, |d| d.conv_channels(d_inner));
                    let conv_elems = m
                        .conv_kernel_size
                        .saturating_sub(1)
                        .saturating_mul(conv_channels);
                    let ssm_elems = d_inner.saturating_mul(m.d_state);
                    total = total.saturating_add(
                        conv_elems
                            .saturating_add(ssm_elems)
                            .saturating_mul(f32_bytes),
                    );
                }
                Some(AttentionSpec::Rwkv7(r)) => {
                    let channels = r.num_heads.get().saturating_mul(r.head_dim);
                    let shift_elems = channels.saturating_mul(2);
                    let wkv_elems = channels.saturating_mul(r.head_dim);
                    total = total.saturating_add(
                        shift_elems
                            .saturating_add(wkv_elems)
                            .saturating_mul(f32_bytes),
                    );
                }
                Some(AttentionSpec::Gqa(_) | AttentionSpec::Mla(_)) | None => {}
            }
        }
        total.saturating_mul(self.pending_loop_state_copies())
    }

    /// Byte length of one token in the KV cache across all attention layers for the given precision (`L140.A.3`).
    #[must_use]
    pub fn kv_cache_bytes_per_token(&self, precision: crate::policy::KvPrecision) -> usize {
        let mut per_token_bytes = 0usize;
        for plan in &self.layers {
            if let Some(attn) = self.attn_cfgs.get(plan.attn_cfg.get()) {
                match attn {
                    AttentionSpec::Gqa(gqa) => {
                        let kv_dim = gqa.kv_heads.get().saturating_mul(gqa.head_dim);
                        per_token_bytes = per_token_bytes
                            .saturating_add(precision.bytes_for_elements(kv_dim).saturating_mul(2));
                    }
                    AttentionSpec::Mla(mla) => {
                        let layer_bytes = if precision == crate::policy::KvPrecision::WhtKv4 {
                            crate::policy::mla_wht_kv4_bytes_per_token(
                                mla.kv_lora_rank,
                                mla.qk_rope_head_dim,
                            )
                        } else {
                            precision
                                .bytes_for_elements(mla.kv_lora_rank)
                                .saturating_add(precision.bytes_for_elements(mla.qk_rope_head_dim))
                        };
                        per_token_bytes = per_token_bytes.saturating_add(layer_bytes);
                    }
                    AttentionSpec::Kda(_) | AttentionSpec::Mamba2(_) | AttentionSpec::Rwkv7(_) => {}
                }
            }
        }
        per_token_bytes.saturating_mul(self.pending_loop_state_copies())
    }

    /// Total memory footprint in bytes for a single session with `context_tokens` length (`L80.C.5`).
    ///
    /// Sums paged KV cache bytes for the given context length with the fixed per-session recurrent state.
    #[must_use]
    pub fn session_state_bytes(&self, context_tokens: usize) -> usize {
        let per_token_bytes = self.kv_cache_bytes_per_token(crate::policy::KvPrecision::Bf16);
        let kv_bytes = context_tokens.saturating_mul(per_token_bytes);
        kv_bytes.saturating_add(self.recurrent_state_bytes())
    }

    const fn attention_resident_bytes(&self, attn: &AttentionSpec) -> usize {
        let hidden = self.dims.hidden_size;
        match attn {
            AttentionSpec::Gqa(gqa) => {
                let q_dim = gqa.q_heads.get().saturating_mul(gqa.head_dim);
                let q_proj_out = if gqa.attn_output_gate {
                    q_dim.saturating_mul(2)
                } else {
                    q_dim
                };
                let kv_dim = gqa.kv_heads.get().saturating_mul(gqa.head_dim);
                let q_bytes = q_proj_out.saturating_mul(self.quant.row_bytes(hidden));
                let k_bytes = kv_dim.saturating_mul(self.quant.row_bytes(hidden));
                let v_bytes = kv_dim.saturating_mul(self.quant.row_bytes(hidden));
                let o_bytes = hidden.saturating_mul(self.quant.row_bytes(q_dim));
                let qk_norm_bytes = if gqa.qk_norm.is_some() {
                    gqa.head_dim
                        .saturating_mul(size_of::<f32>())
                        .saturating_mul(2)
                } else {
                    0
                };
                q_bytes
                    .saturating_add(k_bytes)
                    .saturating_add(v_bytes)
                    .saturating_add(o_bytes)
                    .saturating_add(qk_norm_bytes)
            }
            AttentionSpec::Mla(mla) => {
                let q_nope_rope = mla.qk_nope_head_dim.saturating_add(mla.qk_rope_head_dim);
                let q_b_dim = mla.num_heads.get().saturating_mul(q_nope_rope);
                let dim_kv_a = mla.kv_lora_rank.saturating_add(mla.qk_rope_head_dim);
                let dim_kv_b = mla
                    .num_heads
                    .get()
                    .saturating_mul(mla.qk_nope_head_dim.saturating_add(mla.v_head_dim));
                let v_total = mla.num_heads.get().saturating_mul(mla.v_head_dim);

                let qa = mla.q_lora_rank.saturating_mul(self.quant.row_bytes(hidden));
                let qa_norm = mla.q_lora_rank.saturating_mul(4);
                let qb = q_b_dim.saturating_mul(self.quant.row_bytes(mla.q_lora_rank));
                let kva = dim_kv_a.saturating_mul(self.quant.row_bytes(hidden));
                let kva_norm = mla.kv_lora_rank.saturating_mul(4);
                let kvb = dim_kv_b.saturating_mul(self.quant.row_bytes(mla.kv_lora_rank));
                let g = mla
                    .num_heads
                    .get()
                    .saturating_mul(self.quant.row_bytes(hidden));
                let dense = hidden.saturating_mul(self.quant.row_bytes(v_total));

                qa.saturating_add(qa_norm)
                    .saturating_add(qb)
                    .saturating_add(kva)
                    .saturating_add(kva_norm)
                    .saturating_add(kvb)
                    .saturating_add(g)
                    .saturating_add(dense)
            }
            AttentionSpec::Kda(kda) => {
                let proj_dim = kda.num_heads.get().saturating_mul(kda.head_dim);
                let conv_dim = if proj_dim > 0 { proj_dim } else { kda.conv_dim };
                let q_bytes = conv_dim.saturating_mul(self.quant.row_bytes(hidden));
                let k_bytes = conv_dim.saturating_mul(self.quant.row_bytes(hidden));
                let v_bytes = conv_dim.saturating_mul(self.quant.row_bytes(hidden));
                let g_bytes = conv_dim.saturating_mul(self.quant.row_bytes(hidden));
                let o_bytes = hidden.saturating_mul(self.quant.row_bytes(conv_dim));
                let conv_w = 3usize
                    .saturating_mul(conv_dim)
                    .saturating_mul(kda.conv_kernel_size)
                    .saturating_mul(2);
                let norms = conv_dim.saturating_mul(8);
                q_bytes
                    .saturating_add(k_bytes)
                    .saturating_add(v_bytes)
                    .saturating_add(g_bytes)
                    .saturating_add(o_bytes)
                    .saturating_add(conv_w)
                    .saturating_add(norms)
            }
            AttentionSpec::Mamba2(m) => {
                let d_inner = m.num_heads.get().saturating_mul(m.head_dim);
                let in_rows = d_inner
                    .saturating_mul(2)
                    .saturating_add(
                        m.num_heads
                            .get()
                            .saturating_mul(m.d_state)
                            .saturating_mul(2),
                    )
                    .saturating_add(m.num_heads.get());
                let in_bytes = in_rows.saturating_mul(self.quant.row_bytes(hidden));
                let out_bytes = hidden.saturating_mul(self.quant.row_bytes(d_inner));
                let conv_bytes = d_inner
                    .saturating_mul(m.conv_kernel_size)
                    .saturating_mul(size_of::<f32>());
                let head_vec_bytes = m
                    .num_heads
                    .get()
                    .saturating_mul(size_of::<f32>())
                    .saturating_mul(4);
                in_bytes
                    .saturating_add(out_bytes)
                    .saturating_add(conv_bytes)
                    .saturating_add(head_vec_bytes)
            }
            AttentionSpec::Rwkv7(r) => {
                let channels = r.num_heads.get().saturating_mul(r.head_dim);
                let proj_bytes = 4usize
                    .saturating_mul(channels)
                    .saturating_mul(self.quant.row_bytes(hidden));
                let vec_bytes = channels.saturating_mul(size_of::<f32>()).saturating_mul(4);
                proj_bytes.saturating_add(vec_bytes)
            }
        }
    }

    const fn mlp_resident_non_expert_bytes(&self, mlp: &MlpSpec) -> usize {
        let hidden = self.dims.hidden_size;
        match mlp {
            MlpSpec::Dense(dense) => {
                let gate_up = dense
                    .intermediate
                    .saturating_mul(self.quant.row_bytes(hidden))
                    .saturating_mul(dense.act.num_up_projections());
                let down = hidden.saturating_mul(self.quant.row_bytes(dense.intermediate));
                gate_up.saturating_add(down)
            }
            MlpSpec::Moe(moe) => {
                let router_bytes = moe.n_routed.get().saturating_mul(hidden).saturating_mul(2);
                let shared_bytes = if let Some(ref shared) = moe.shared {
                    let s_gate = if shared.gated {
                        shared
                            .intermediate
                            .saturating_mul(self.quant.row_bytes(hidden))
                    } else {
                        0
                    };
                    let s_up = shared
                        .intermediate
                        .saturating_mul(self.quant.row_bytes(hidden));
                    let s_down = hidden.saturating_mul(self.quant.row_bytes(shared.intermediate));
                    s_gate.saturating_add(s_up).saturating_add(s_down)
                } else {
                    0
                };
                router_bytes.saturating_add(shared_bytes)
            }
        }
    }

    /// Compute exact total byte size of non-expert resident weights (`docs/design/target_model.md` §2.11.3).
    ///
    /// Sums input embeddings, output projection (`lm_head`), layer norms, attention
    /// projections, router weights, shared expert MLPs, and dense layer weights.
    #[must_use]
    pub fn non_expert_resident_bytes(&self) -> usize {
        let hidden = self.dims.hidden_size;
        let vocab = self.dims.vocab_size;

        // 1. Embed tokens
        let mut total = vocab.saturating_mul(self.quant.row_bytes(hidden));

        // 2. LM head (if not tied)
        if !self.dims.tie_word_embeddings {
            total = total.saturating_add(vocab.saturating_mul(self.quant.row_bytes(hidden)));
        }

        // 3. Final model norm
        total = total.saturating_add(hidden.saturating_mul(size_of::<f32>()));

        // 4. Per-layer weights
        for plan in self.weight_owning_layers() {
            // Pre & post layer norms
            total = total.saturating_add(hidden.saturating_mul(size_of::<f32>()).saturating_mul(2));

            // Attention weights
            if let Some(attn_spec) = self.attn_cfgs.get(plan.attn_cfg.get()) {
                total = total.saturating_add(self.attention_resident_bytes(attn_spec));
            }

            // MLP weights (non-expert portion)
            if let Some(mlp_spec) = self.mlp_cfgs.get(plan.mlp_cfg.get()) {
                total = total.saturating_add(self.mlp_resident_non_expert_bytes(mlp_spec));
            }
        }

        total
    }

    /// Validates residency policy compatibility with this model.
    ///
    /// # Errors
    /// Returns `Error::Config` if streaming residency is configured on a dense model (`docs/design/multi_arch.md` §14.2).
    pub fn validate_streaming(&self) -> crate::error::Result<()> {
        if self.is_dense() && matches!(self.residency, ResidencyPolicy::StreamedExperts(_)) {
            return Err(Error::Config(format!(
                "Streaming residency is not supported for dense models (architecture '{}'): 100% of weights are active on every token. Dense checkpoints must use Resident residency.",
                self.arch
            )));
        }
        Ok(())
    }
}
