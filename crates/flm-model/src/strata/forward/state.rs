//! Per-session recurrent, KV, Lightning Indexer, PLE, and zero-allocation scratch state (`L189.A`, `L191.C`).

use flm_common::Result;
use flm_quant::{
    k_quants::{BlockQ8_K, QK_K},
    q8_act::BlockQ8_1,
    strata::strata_type_row_bytes,
};
use flm_simd::Q8_BLOCK_ELEMS;

use super::{
    super::{
        ops_batch::{BatchProjectionScratch, MoeBatchScratch},
        ops_gdn::GdnLayerState,
        ops_hc_ple::PleSessionState,
        ops_qsa::QsaLayerState,
        ple::PleTableReader,
        storage::StreamStagingBuffers,
    },
    StrataModel,
};

/// Complete per-sequence state (GDN recurrent states, QSA KV + indexer caches, PLE history) and
/// pre-allocated zero-allocation forward workspace for [`StrataModel`] (`L189.A`, `L191.C`).
#[derive(Debug)]
pub struct StrataSessionState {
    pub(super) pos: usize,
    pub(crate) gdn_layers: Vec<GdnLayerState>,
    pub(crate) qsa_layers: Vec<QsaLayerState>,
    pub(crate) ple: PleSessionState,
    /// Zero-allocation streaming I/O staging buffers for this session.
    pub staging: StreamStagingBuffers,
    // Single-token residual & HC / PLE scratch
    pub(super) residual: Vec<f32>,
    pub(crate) mixed: Vec<f32>,
    pub(super) block_out: Vec<f32>,
    pub(super) inject: Vec<f32>,
    pub(crate) hc_xn: Vec<f32>,
    pub(super) hc_lo: Vec<f32>,
    pub(crate) hc_up: Vec<f32>,
    pub(super) ple_row_ids: Vec<u32>,
    pub(super) ple_raw_row: Vec<u8>,
    pub(super) ple_emb: Vec<f32>,
    pub(crate) ple_gated: Vec<f32>,
    pub(crate) ple_norm: Vec<f32>,
    // Batch prefill residual, PLE embedding, and HC/mixer scratch (grown on demand up to chunk_cap)
    pub(crate) batch_residuals: Vec<f32>,
    pub(crate) batch_ple_embs: Vec<f32>,
    pub(crate) batch_mixed: Vec<f32>,
    pub(crate) batch_inject: Vec<f32>,
    pub(crate) batch_block_out: Vec<f32>,
    pub(crate) batch_hc_xn: Vec<f32>,
    pub(crate) batch_hc_lo: Vec<f32>,
    pub(crate) batch_hc_up: Vec<f32>,
    pub(crate) batch_scratch: BatchProjectionScratch,
    pub(crate) moe_batch_scratch: MoeBatchScratch,
    // Quantized activation scratch
    pub(crate) x_q8_1: Vec<BlockQ8_1>,
    pub(super) mid_wide_q8_1: Vec<BlockQ8_1>,
    // GDN scratch
    pub(super) gdn_qkv: Vec<f32>,
    pub(super) gdn_z: Vec<f32>,
    pub(super) gdn_alpha: Vec<f32>,
    pub(super) gdn_beta: Vec<f32>,
    pub(super) gdn_y: Vec<f32>,
    // QSA scratch
    pub(super) qsa_q_full: Vec<f32>,
    pub(super) qsa_qcur: Vec<f32>,
    pub(super) qsa_kcur: Vec<f32>,
    pub(super) qsa_vcur: Vec<f32>,
    pub(super) qsa_idx_raw: Vec<f32>,
    pub(super) qsa_q_idx: Vec<f32>,
    pub(super) rope_cos: Vec<f32>,
    pub(super) rope_sin: Vec<f32>,
    pub(super) qsa_scored: Vec<(f32, u32)>,
    pub(super) qsa_selected: Vec<u32>,
    pub(super) qsa_attn_out: Vec<f32>,
    // MoE scratch
    pub(super) moe_logits: Vec<f32>,
    pub(super) moe_probs: Vec<f32>,
    pub(super) moe_taken: Vec<u8>,
    pub(super) moe_top_ids: Vec<usize>,
    pub(super) moe_top_weights: Vec<f32>,
    pub(super) moe_xl_groups: Vec<f32>,
    pub(super) moe_xl_q8k: Vec<BlockQ8_K>,
    pub(super) moe_xl_q81: Vec<BlockQ8_1>,
    pub(super) moe_exp_mid: Vec<f32>,
    pub(super) moe_exp_mid_q81: Vec<BlockQ8_1>,
    pub(super) moe_exp_yl: Vec<f32>,
    pub(super) moe_u_tmp: Vec<f32>,
    pub(super) moe_sh_gate: Vec<f32>,
    pub(super) moe_sh_up: Vec<f32>,
    pub(super) moe_sh_q81: Vec<BlockQ8_1>,
}

impl StrataSessionState {
    pub(super) fn allocate(model: &StrataModel) -> Result<Self> {
        let g = &model.geom;
        let h = g.n_embd;
        let hcd = g.hc_dim();
        let ell = model.experts.latent_dim;
        let ff = model.experts.expert_ff;
        let groups = model.du_spec.num_groups;
        let k = g.n_expert_used;
        let q_dim = g.n_head * g.head_dim;
        let kv_dim = g.n_head_kv * g.head_dim;
        let max_wide = g.ssm_value_dim.max(q_dim);

        let emb_rb = if model.layout.token_embd.byte_len > 0 {
            strata_type_row_bytes(model.layout.token_embd.ggml_type, h)?
        } else {
            0
        };
        let lm_rb = if model.layout.output_weight.byte_len > 0 {
            strata_type_row_bytes(model.layout.output_weight.ggml_type, h)?
        } else {
            0
        };
        let staging = StreamStagingBuffers::allocate_for_backend(
            &model.backend,
            &model.layout,
            &model.du_spec,
            &model.experts,
            k,
            emb_rb,
            lm_rb,
        )?;
        let ple_row_bytes = model
            .ple_reader
            .as_ref()
            .map_or(0, |r: &PleTableReader| r.meta().row_bytes);

        let mut gdn_layers = Vec::with_capacity(g.num_gdn_layers());
        let mut qsa_layers = Vec::with_capacity(g.num_qsa_layers());
        for layer in &model.layout.layers {
            if layer.gdn_ordinal.is_some() {
                gdn_layers.push(if layer.span_bytes > 0 {
                    GdnLayerState::new(g)
                } else {
                    GdnLayerState::empty()
                });
            }
            if layer.qsa_ordinal.is_some() {
                qsa_layers.push(if layer.span_bytes > 0 {
                    QsaLayerState::new(g, model.fit_plan.context_len)
                } else {
                    QsaLayerState::empty()
                });
            }
        }

        Ok(Self {
            pos: 0,
            gdn_layers,
            qsa_layers,
            ple: PleSessionState::new(g),
            staging,
            residual: vec![0.0; hcd],
            mixed: vec![0.0; h],
            block_out: vec![0.0; h],
            inject: vec![0.0; g.hc_count],
            hc_xn: vec![0.0; hcd],
            hc_lo: vec![0.0; g.hc_low_rank],
            hc_up: vec![0.0; hcd],
            ple_row_ids: vec![0; g.ple.total_heads],
            ple_raw_row: vec![0; ple_row_bytes],
            ple_emb: vec![0.0; h],
            ple_gated: vec![0.0; hcd],
            ple_norm: vec![0.0; hcd],
            batch_residuals: Vec::new(),
            batch_ple_embs: Vec::new(),
            batch_mixed: Vec::new(),
            batch_inject: Vec::new(),
            batch_block_out: Vec::new(),
            batch_hc_xn: Vec::new(),
            batch_hc_lo: Vec::new(),
            batch_hc_up: Vec::new(),
            batch_scratch: BatchProjectionScratch::default(),
            moe_batch_scratch: MoeBatchScratch::default(),
            x_q8_1: vec![BlockQ8_1::zeroed(); h.div_euclid(Q8_BLOCK_ELEMS)],
            mid_wide_q8_1: vec![BlockQ8_1::zeroed(); max_wide.div_euclid(Q8_BLOCK_ELEMS)],
            gdn_qkv: vec![0.0; g.ssm_conv_channels],
            gdn_z: vec![0.0; g.ssm_value_dim],
            gdn_alpha: vec![0.0; g.ssm_v_heads],
            gdn_beta: vec![0.0; g.ssm_v_heads],
            gdn_y: vec![0.0; g.ssm_value_dim],
            qsa_q_full: vec![0.0; 2 * q_dim],
            qsa_qcur: vec![0.0; q_dim],
            qsa_kcur: vec![0.0; kv_dim],
            qsa_vcur: vec![0.0; kv_dim],
            qsa_idx_raw: vec![0.0; g.idx_key_dim],
            qsa_q_idx: vec![0.0; g.idx_q_heads * g.idx_key_dim],
            rope_cos: vec![0.0; g.n_rot.div_euclid(2)],
            rope_sin: vec![0.0; g.n_rot.div_euclid(2)],
            qsa_scored: Vec::new(),
            qsa_selected: Vec::new(),
            qsa_attn_out: vec![0.0; q_dim],
            moe_logits: vec![0.0; g.n_expert],
            moe_probs: vec![0.0; g.n_expert],
            moe_taken: vec![0; g.n_expert],
            moe_top_ids: vec![0; k],
            moe_top_weights: vec![0.0; k],
            moe_xl_groups: vec![0.0; groups * ell],
            moe_xl_q8k: vec![BlockQ8_K::zeroed(); groups * ell.div_euclid(QK_K)],
            moe_xl_q81: vec![BlockQ8_1::zeroed(); groups * ell.div_euclid(Q8_BLOCK_ELEMS)],
            moe_exp_mid: vec![
                0.0;
                moe_exp_mid_capacity(
                    k,
                    ff,
                    g.ssm_conv_channels,
                    g.ssm_value_dim,
                    g.ssm_v_heads,
                )
            ],
            moe_exp_mid_q81: vec![BlockQ8_1::zeroed(); k * ff.div_euclid(Q8_BLOCK_ELEMS)],
            moe_exp_yl: vec![0.0; k * ell],
            moe_u_tmp: vec![0.0; h],
            moe_sh_gate: vec![0.0; g.n_ff_shared],
            moe_sh_up: vec![0.0; g.n_ff_shared],
            moe_sh_q81: vec![BlockQ8_1::zeroed(); g.n_ff_shared.div_euclid(Q8_BLOCK_ELEMS)],
        })
    }

    pub(crate) fn ensure_batch_capacity(
        &mut self,
        nt: usize,
        geom: &super::super::config::StrataGeometry,
    ) {
        let h = geom.n_embd;
        let hcd = geom.hc_dim();
        let lr = geom.hc_low_rank;
        let streams = geom.hc_count;
        if self.batch_residuals.len() < nt * hcd {
            self.batch_residuals.resize(nt * hcd, 0.0);
        }
        if self.batch_ple_embs.len() < nt * h {
            self.batch_ple_embs.resize(nt * h, 0.0);
        }
        if self.batch_mixed.len() < nt * h {
            self.batch_mixed.resize(nt * h, 0.0);
        }
        if self.batch_inject.len() < nt * streams {
            self.batch_inject.resize(nt * streams, 0.0);
        }
        if self.batch_block_out.len() < nt * h {
            self.batch_block_out.resize(nt * h, 0.0);
        }
        if self.batch_hc_xn.len() < nt * hcd {
            self.batch_hc_xn.resize(nt * hcd, 0.0);
        }
        if self.batch_hc_lo.len() < nt * lr {
            self.batch_hc_lo.resize(nt * lr, 0.0);
        }
        if self.batch_hc_up.len() < nt * hcd {
            self.batch_hc_up.resize(nt * hcd, 0.0);
        }
    }

    /// Returns `true` if this session allocated an anonymous `lm_head_chunk` streaming buffer (`L195.C`).
    #[inline]
    #[must_use]
    pub const fn has_lm_head_staging(&self) -> bool {
        !self.staging.lm_head_chunk.is_empty()
    }

    /// Current sequence position (number of processed tokens).
    #[inline]
    #[must_use]
    pub const fn position(&self) -> usize {
        self.pos
    }

    /// Reset all recurrent, KV, indexer, and PLE states to position `0` with zero reallocation.
    pub fn reset(&mut self) {
        self.pos = 0;
        for g in &mut self.gdn_layers {
            g.reset();
        }
        for q in &mut self.qsa_layers {
            q.reset();
        }
        self.ple.reset();
        self.residual.fill(0.0);
        self.batch_scratch.reset_transient();
        self.moe_batch_scratch.reset_transient();
    }
}

/// Computes `moe_exp_mid` element count so it holds both `top_k * expert_ff` MoE intermediates
/// and the single-barrier packed GDN projection arena (`c_dim + v_dim + 2 * ssm_v_heads`).
#[must_use]
const fn moe_exp_mid_capacity(
    k: usize,
    ff: usize,
    ssm_conv_channels: usize,
    ssm_value_dim: usize,
    ssm_v_heads: usize,
) -> usize {
    let moe_len = k.saturating_mul(ff);
    let gdn_packed_len = ssm_conv_channels
        .saturating_add(ssm_value_dim)
        .saturating_add(ssm_v_heads.saturating_mul(2));
    if moe_len >= gdn_packed_len {
        moe_len
    } else {
        gdn_packed_len
    }
}

#[cfg(test)]
mod tests {
    use super::moe_exp_mid_capacity;

    #[test]
    fn moe_exp_mid_capacity_covers_single_barrier_gdn_packed_arena() {
        const TOP_K: usize = 10;
        const EXPERT_FF: usize = 640;
        const CONV_CHANNELS: usize = 10_240;
        const VALUE_DIM: usize = 6_144;
        const V_HEADS: usize = 48;
        assert_eq!(TOP_K * EXPERT_FF, 6_400);
        assert_eq!(
            moe_exp_mid_capacity(TOP_K, EXPERT_FF, CONV_CHANNELS, VALUE_DIM, V_HEADS),
            16_480
        );
        // When `k * ff` exceeds GDN packed length, preserve the larger MoE length.
        assert_eq!(
            moe_exp_mid_capacity(32, 1024, CONV_CHANNELS, VALUE_DIM, V_HEADS),
            32_768
        );
    }
}
