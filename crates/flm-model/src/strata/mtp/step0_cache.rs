//! Speculative rollback snapshots and bit-exact step-0 teacher-forced mixer caching for
//! [`super::StrataMtpHead`].
//!
//! During [`super::StrataMtpHead::draft_tokens`], step `0` evaluates the exact teacher-forced
//! `(base_pos, last_token, prev_trunk_residual_hc)` transition that
//! [`super::StrataMtpHead::commit_verified_step`] will immediately commit once trunk verification
//! returns. Capturing the compact mixer delta right after step `0` avoids recomputing that full
//! dense + MoE + mixer block on every decode verification round while preserving bit-identical
//! [`GdnLayerState`] and [`QsaLayerState`].

use std::collections::BTreeMap;

use flm_common::{Error, Result};

use super::{
    super::{ops_gdn::GdnLayerState, ops_qsa::QsaLayerState},
    loader::{QsaBookmarkShape, QsaLayerBookmark},
};

/// Maximum active-window speculative rollback snapshots retained inside [`MtpRollbackStore`].
const MAX_MTP_STATE_SNAPSHOTS: usize = 16;

#[derive(Debug, Clone)]
pub(super) enum MtpMixerState {
    Gdn(GdnLayerState),
    Qsa(QsaLayerState),
}

impl MtpMixerState {
    pub(super) fn reset(&mut self) {
        match self {
            Self::Gdn(g) => g.reset(),
            Self::Qsa(q) => q.reset(),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) enum MtpMixerSnapshot {
    Gdn(GdnLayerState),
    Qsa(QsaLayerBookmark),
}

impl MtpMixerSnapshot {
    pub(super) fn capture(state: &MtpMixerState, pos: usize) -> Self {
        match state {
            MtpMixerState::Gdn(g) => Self::Gdn(g.clone()),
            MtpMixerState::Qsa(q) => Self::Qsa(QsaLayerBookmark::capture(q, pos)),
        }
    }

    pub(super) fn restore_into(&self, state: &mut MtpMixerState, qsa_shape: QsaBookmarkShape) {
        match (self, state) {
            (Self::Gdn(saved), MtpMixerState::Gdn(dst)) => dst.clone_from(saved),
            (Self::Qsa(bm), MtpMixerState::Qsa(dst)) => bm.restore_with_shape(dst, qsa_shape),
            _ => tracing::warn!("MtpMixerSnapshot variant disagreed with active MtpMixerState"),
        }
    }
}

#[derive(Debug, Clone)]
struct QsaStep0Delta {
    k_row: Vec<u16>,
    v_row: Vec<u16>,
    idx_tail: Vec<f32>,
    idx_dead: Vec<f32>,
    completed_pooled_block: Option<(usize, Vec<f32>)>,
}

impl QsaStep0Delta {
    fn capture(qsa: &QsaLayerState, shape: QsaBookmarkShape, base_pos: usize) -> Option<Self> {
        let k_start = base_pos.checked_mul(shape.kv_stride)?;
        let k_end = k_start.checked_add(shape.kv_stride)?;
        let k_row = qsa.k_cache.get(k_start..k_end)?.to_vec();
        let v_row = qsa.v_cache.get(k_start..k_end)?.to_vec();
        let idx_block = shape.idx_block.max(1);
        let idx_dim = shape.idx_dim;
        let completed_pooled_block = if base_pos % idx_block == idx_block - 1 && idx_dim > 0 {
            let blk_idx = base_pos.div_euclid(idx_block);
            let p_start = blk_idx.checked_mul(idx_dim)?;
            let p_end = p_start.checked_add(idx_dim)?;
            Some((blk_idx, qsa.idx_pooled.get(p_start..p_end)?.to_vec()))
        } else {
            None
        };
        Some(Self {
            k_row,
            v_row,
            idx_tail: qsa.idx_tail.clone(),
            idx_dead: qsa.idx_dead.clone(),
            completed_pooled_block,
        })
    }

    fn apply_into(
        &self,
        qsa: &mut QsaLayerState,
        shape: QsaBookmarkShape,
        base_pos: usize,
    ) -> bool {
        let expected_kv_len = base_pos.saturating_mul(shape.kv_stride);
        if qsa.k_cache.len() != expected_kv_len
            || qsa.v_cache.len() != expected_kv_len
            || self.k_row.len() != shape.kv_stride
            || self.v_row.len() != shape.kv_stride
        {
            tracing::debug!(
                expected_kv_len,
                k_len = qsa.k_cache.len(),
                v_len = qsa.v_cache.len(),
                "skipped MTP step-0 QSA cache due to KV cache length mismatch"
            );
            return false;
        }
        qsa.k_cache.extend_from_slice(&self.k_row);
        qsa.v_cache.extend_from_slice(&self.v_row);
        qsa.idx_tail.clone_from(&self.idx_tail);
        qsa.idx_dead.clone_from(&self.idx_dead);
        let idx_dim = shape.idx_dim;
        if idx_dim > 0 {
            let idx_block = shape.idx_block.max(1);
            let completed_blocks = base_pos.saturating_add(1).div_euclid(idx_block);
            let need_pooled = completed_blocks.saturating_add(1).saturating_mul(idx_dim);
            if qsa.idx_pooled.len() < need_pooled {
                qsa.idx_pooled.resize(need_pooled, 0.0);
            }
            if let Some((blk_idx, ref blk)) = self.completed_pooled_block {
                let p_start = blk_idx.saturating_mul(idx_dim);
                if let Some(dst) = qsa.idx_pooled.get_mut(p_start..p_start + idx_dim)
                    && dst.len() == blk.len()
                {
                    dst.copy_from_slice(blk);
                }
            }
            let dead_off = completed_blocks.saturating_mul(idx_dim);
            if let Some(dead_dst) = qsa.idx_pooled.get_mut(dead_off..dead_off + idx_dim)
                && dead_dst.len() == self.idx_dead.len()
            {
                dead_dst.copy_from_slice(&self.idx_dead);
            }
            qsa.idx_pooled.truncate(need_pooled);
        }
        true
    }
}

#[derive(Debug, Clone)]
enum MtpStep0Delta {
    Gdn(GdnLayerState),
    Qsa(QsaStep0Delta),
}

#[derive(Debug, Clone)]
pub(super) struct CachedMtpStep0 {
    base_pos: usize,
    token_id: u32,
    residual_bits: Vec<u32>,
    delta: MtpStep0Delta,
}

impl CachedMtpStep0 {
    pub(super) fn capture(
        state: &MtpMixerState,
        qsa_shape: QsaBookmarkShape,
        base_pos: usize,
        token_id: u32,
        prev_residual_hc: &[f32],
    ) -> Option<Self> {
        let delta = match state {
            MtpMixerState::Gdn(g) => MtpStep0Delta::Gdn(g.clone()),
            MtpMixerState::Qsa(q) => {
                MtpStep0Delta::Qsa(QsaStep0Delta::capture(q, qsa_shape, base_pos)?)
            }
        };
        let residual_bits = prev_residual_hc.iter().copied().map(f32::to_bits).collect();
        Some(Self {
            base_pos,
            token_id,
            residual_bits,
            delta,
        })
    }

    pub(super) fn try_apply(
        &self,
        pos: usize,
        token_id: u32,
        prev_residual_hc: &[f32],
        state: &mut MtpMixerState,
        qsa_shape: QsaBookmarkShape,
    ) -> bool {
        if self.base_pos != pos
            || self.token_id != token_id
            || self.residual_bits.len() != prev_residual_hc.len()
            || !self
                .residual_bits
                .iter()
                .zip(prev_residual_hc.iter())
                .all(|(&saved_bits, &cur)| saved_bits == cur.to_bits())
        {
            return false;
        }
        match (&self.delta, state) {
            (MtpStep0Delta::Gdn(saved), MtpMixerState::Gdn(dst)) => {
                dst.clone_from(saved);
                true
            }
            (MtpStep0Delta::Qsa(delta), MtpMixerState::Qsa(dst)) => {
                delta.apply_into(dst, qsa_shape, pos)
            }
            _ => {
                tracing::warn!("CachedMtpStep0 variant disagreed with active MtpMixerState");
                false
            }
        }
    }
}

/// Bounded rollback snapshot ring and step-0 teacher-forced mixer cache for [`super::StrataMtpState`].
#[derive(Debug, Clone, Default)]
pub(super) struct MtpRollbackStore {
    snapshots: BTreeMap<usize, MtpMixerSnapshot>,
    cached_step0: Option<CachedMtpStep0>,
    step0_cache_hits: u64,
}

impl MtpRollbackStore {
    pub(super) fn prune_before(&mut self, min_pos: usize) {
        self.snapshots.retain(|&pos, _| pos >= min_pos);
    }

    #[must_use]
    pub(super) fn snapshot_count(&self) -> usize {
        self.snapshots.len()
    }

    #[must_use]
    pub(super) const fn step0_cache_hits(&self) -> u64 {
        self.step0_cache_hits
    }

    pub(super) fn clear_window(&mut self) {
        self.snapshots.clear();
        self.cached_step0 = None;
    }

    pub(super) fn set_cached_step0(&mut self, cached: Option<CachedMtpStep0>) {
        self.cached_step0 = cached;
    }

    pub(super) fn try_apply_step0(
        &mut self,
        pos: usize,
        next_token_id: u32,
        prev_trunk_residual_hc: &[f32],
        mixer_state: &mut MtpMixerState,
        qsa_shape: QsaBookmarkShape,
    ) -> bool {
        let hit = self.cached_step0.take().is_some_and(|cached| {
            cached.try_apply(
                pos,
                next_token_id,
                prev_trunk_residual_hc,
                mixer_state,
                qsa_shape,
            )
        });
        if hit {
            self.step0_cache_hits = self.step0_cache_hits.saturating_add(1);
        }
        hit
    }

    pub(super) fn record_snapshot(&mut self, mixer_state: &MtpMixerState, pos_after: usize) {
        let snap = MtpMixerSnapshot::capture(mixer_state, pos_after);
        self.snapshots.insert(pos_after, snap);
        while self.snapshots.len() > MAX_MTP_STATE_SNAPSHOTS {
            let Some(&oldest) = self.snapshots.keys().next() else {
                break;
            };
            self.snapshots.remove(&oldest);
        }
    }

    pub(super) fn restore_snapshot(
        &mut self,
        target_pos: usize,
        mixer_state: &mut MtpMixerState,
        qsa_shape: QsaBookmarkShape,
    ) -> Result<()> {
        let Some(saved) = self.snapshots.get(&target_pos) else {
            return Err(Error::InvalidArgument(format!(
                "StrataMtpState missing rollback snapshot at position {target_pos}"
            )));
        };
        saved.restore_into(mixer_state, qsa_shape);
        drop(self.snapshots.split_off(&(target_pos.saturating_add(1))));
        self.cached_step0 = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        super::super::{
            config::{StrataGeometry, StrataPleConfig},
            ops_qsa::{QsaLayerState, RopeCosSinScratch, StrataRopeFreqs, WeightedRmsNorm},
        },
        CachedMtpStep0, MtpMixerSnapshot, MtpMixerState, QsaBookmarkShape,
    };

    #[test]
    fn test_qsa_step0_cache_bit_exact_across_idx_block_boundaries() {
        let geom = StrataGeometry {
            n_embd: 16,
            n_layers: 1,
            trained_context_len: 64,
            n_vocab: 32,
            rms_eps: 1e-6,
            rope_freq_base: 10_000.0,
            n_rot: 4,
            mrope_sections: [2, 0, 0, 0],
            recurrent_layers: vec![false],
            qsa_interval: 1,
            ssm_state_size: 4,
            ssm_k_heads: 1,
            ssm_v_heads: 1,
            ssm_d_conv: 4,
            ssm_value_dim: 4,
            ssm_conv_channels: 12,
            n_head: 2,
            n_head_kv: 2,
            head_dim: 4,
            idx_q_heads: 1,
            idx_key_dim: 4,
            idx_block: 4,
            idx_top_k: 8,
            hc_count: 1,
            hc_low_rank: 4,
            n_expert: 1,
            n_expert_used: 1,
            n_ff: 8,
            n_ff_shared: 8,
            ple: StrataPleConfig {
                layers: Vec::new(),
                ngram_size: 1,
                heads_per_ngram: 0,
                total_heads: 0,
                head_dim: 0,
                conv_kernel: 0,
                hist_rows: 0,
                eos_token_id: 2,
                image_token_id: 3,
                layer_multipliers: Vec::new(),
                head_vocab_sizes: Vec::new(),
                head_offsets: Vec::new(),
            },
            default_temp: 0.0,
            default_top_p: 1.0,
            default_top_k: 1,
            eos_token_id: 2,
            pad_token_id: 0,
            add_bos_token: false,
        };
        let shape = QsaBookmarkShape::from_geom(&geom);
        let rope = StrataRopeFreqs::new(geom.n_rot, geom.rope_freq_base);
        let k_norm_bytes: Vec<u8> = [1.0_f32, 0.75, 1.25, 0.5]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let half_rot = geom.n_rot.div_euclid(2);
        let mut cos = vec![0.0_f32; half_rot];
        let mut sin = vec![0.0_f32; half_rot];

        let mut reference = MtpMixerState::Qsa(QsaLayerState::new(&geom, 16));
        let mut cached_state = MtpMixerState::Qsa(QsaLayerState::new(&geom, 16));
        let step_qsa = |st: &mut MtpMixerState,
                        pos: usize,
                        seed: f32,
                        cos_b: &mut [f32],
                        sin_b: &mut [f32]| {
            let MtpMixerState::Qsa(qsa) = st else {
                panic!("expected QSA mixer state");
            };
            let k: Vec<f32> = (0_u16..8).map(|i| seed + f32::from(i) * 0.1).collect();
            let v: Vec<f32> = (0_u16..8).map(|i| -seed + f32::from(i) * 0.05).collect();
            let raw: Vec<f32> = (0_u16..4)
                .map(|i| seed * 0.5 + f32::from(i) * 0.2 + 0.1)
                .collect();
            qsa.write_kv_cell(pos, &k, &v).expect("write kv");
            qsa.append_indexer_key(
                pos,
                &raw,
                WeightedRmsNorm {
                    weights_le: &k_norm_bytes,
                    eps: 1e-6,
                },
                &rope,
                RopeCosSinScratch {
                    cos: cos_b,
                    sin: sin_b,
                },
            );
        };

        for pos in 0..9 {
            let tok = u32::try_from(100 + pos).expect("tok fits u32");
            let pos_scalar = f32::from(u16::try_from(pos).expect("pos fits u16"));
            let resid = vec![0.25_f32 * pos_scalar, -0.0_f32, 1.5, -2.25];
            let seed = 0.3 + pos_scalar * 0.17;

            // Reference: single teacher-forced advance at `pos`.
            step_qsa(&mut reference, pos, seed, &mut cos, &mut sin);

            // Cached flow: draft step 0 (`pos`) + speculative step 1 (`pos+1`), restore to `pos`,
            // then replay cached step-0 delta instead of recomputing.
            let base_snap = MtpMixerSnapshot::capture(&cached_state, pos);
            step_qsa(&mut cached_state, pos, seed, &mut cos, &mut sin);
            let step0 = CachedMtpStep0::capture(&cached_state, shape, pos, tok, &resid)
                .expect("capture step0");
            // Simulate speculative step 1 mutating KV + idx_tail + idx_pooled further!
            step_qsa(&mut cached_state, pos + 1, seed + 9.0, &mut cos, &mut sin);
            base_snap.restore_into(&mut cached_state, shape);

            // Reject mismatched token, position, or -0.0 vs +0.0 residual bit pattern.
            assert!(!step0.try_apply(pos, tok + 1, &resid, &mut cached_state, shape));
            assert!(!step0.try_apply(pos + 1, tok, &resid, &mut cached_state, shape));
            let pos_zero_resid = vec![0.25_f32 * pos_scalar, 0.0_f32, 1.5, -2.25];
            assert!(!step0.try_apply(pos, tok, &pos_zero_resid, &mut cached_state, shape));

            assert!(
                step0.try_apply(pos, tok, &resid, &mut cached_state, shape),
                "step0 cache must hit at pos={pos}"
            );

            let (MtpMixerState::Qsa(rq), MtpMixerState::Qsa(cq)) = (&reference, &cached_state)
            else {
                panic!("expected QSA");
            };
            assert_eq!(cq.k_cache, rq.k_cache, "k_cache mismatch at pos={pos}");
            assert_eq!(cq.v_cache, rq.v_cache, "v_cache mismatch at pos={pos}");
            assert_eq!(cq.idx_tail, rq.idx_tail, "idx_tail mismatch at pos={pos}");
            assert_eq!(cq.idx_dead, rq.idx_dead, "idx_dead mismatch at pos={pos}");
            assert_eq!(
                cq.idx_pooled, rq.idx_pooled,
                "idx_pooled mismatch at pos={pos}"
            );
        }
    }
}
