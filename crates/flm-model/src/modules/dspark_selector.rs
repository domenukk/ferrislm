//! `DSpark` parameter-light Markov bilinear joint block path selector (`L120.A.1`).

use super::dflash::{SharedTargetVocabView, matvec_row_major, rms_norm_vec, seeded_weights};

/// `DSpark` parameter-light Markov bilinear joint block path selector (`L120.A.1`).
///
/// Scores adjacent draft transitions via
/// `S(u, v) = <W_q * RMSNorm(e(u) + h_m), W_k * RMSNorm(e(v) + h_{m+1})> / sqrt(r)`
/// and solves the exact Viterbi max-sum lattice path over the top-$C$ candidates per block position.
#[derive(Debug, Clone)]
pub struct DSparkMarkovSelector {
    /// Query `RMSNorm` weight (`[hidden_size]`).
    pub q_norm: Vec<f32>,
    /// Key `RMSNorm` weight (`[hidden_size]`).
    pub k_norm: Vec<f32>,
    /// Low-rank query projection $W_{q,\text{sel}} \in \mathbb{R}^{r \times d}$.
    pub wq: Vec<f32>,
    /// Low-rank key projection $W_{k,\text{sel}} \in \mathbb{R}^{r \times d}$.
    pub wk: Vec<f32>,
    /// Hidden dimension $d$.
    pub hidden_size: usize,
    /// Low-rank bilinear feature dimension $r$.
    pub rank: usize,
}

struct ViterbiLatticeState {
    dp_scores: Vec<Vec<f32>>,
    backpointers: Vec<Vec<usize>>,
    trans_tables: Vec<Vec<Vec<f32>>>,
}

struct ViterbiForwardParams<'a> {
    block_hidden: &'a [f32],
    candidate_ids_per_pos: &'a [Vec<u32>],
    candidate_logprobs_per_pos: &'a [Vec<f32>],
    vocab: &'a SharedTargetVocabView<'a>,
    inv_sqrt_r: f32,
    b_len: usize,
}

impl DSparkMarkovSelector {
    /// Create a new [`DSparkMarkovSelector`] from explicit weight buffers.
    #[must_use]
    pub fn new(
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        wq: Vec<f32>,
        wk: Vec<f32>,
        hidden_size: usize,
        rank: usize,
    ) -> Self {
        Self {
            q_norm,
            k_norm,
            wq,
            wk,
            hidden_size: hidden_size.max(1),
            rank: rank.max(1),
        }
    }

    /// Construct a deterministically seeded [`DSparkMarkovSelector`].
    #[must_use]
    pub fn from_seeded_weights(hidden_size: usize, rank: usize, seed: u64) -> Self {
        let d = hidden_size.max(1);
        let r = rank.max(1);
        let scale = crate::modules::dim_to_f32(d).unwrap_or(1.0).powf(-0.5);
        Self {
            q_norm: vec![1.0_f32; d],
            k_norm: vec![1.0_f32; d],
            wq: seeded_weights(r * d, seed.wrapping_add(201), scale),
            wk: seeded_weights(r * d, seed.wrapping_add(202), scale),
            hidden_size: d,
            rank: r,
        }
    }

    fn project_query(
        &self,
        token_u: u32,
        hidden_m: &[f32],
        vocab: &SharedTargetVocabView<'_>,
    ) -> Vec<f32> {
        let d = self.hidden_size;
        let emb_u = vocab.embed_token(token_u);
        let mut sum_vec = Vec::with_capacity(d);
        for i in 0..d {
            let e = emb_u.get(i).copied().unwrap_or(0.0);
            let h = hidden_m.get(i).copied().unwrap_or(0.0);
            sum_vec.push(e + h);
        }
        let normed = rms_norm_vec(&sum_vec, &self.q_norm);
        matvec_row_major(&self.wq, self.rank, d, &normed)
    }

    fn project_key(
        &self,
        token_v: u32,
        hidden_m_plus_1: &[f32],
        vocab: &SharedTargetVocabView<'_>,
    ) -> Vec<f32> {
        let d = self.hidden_size;
        let emb_v = vocab.embed_token(token_v);
        let mut sum_vec = Vec::with_capacity(d);
        for i in 0..d {
            let e = emb_v.get(i).copied().unwrap_or(0.0);
            let h = hidden_m_plus_1.get(i).copied().unwrap_or(0.0);
            sum_vec.push(e + h);
        }
        let normed = rms_norm_vec(&sum_vec, &self.k_norm);
        matvec_row_major(&self.wk, self.rank, d, &normed)
    }

    /// Compute low-rank bilinear transition score $S_{m \to m+1}(u, v)$.
    #[must_use]
    pub fn transition_score(
        &self,
        token_u: u32,
        hidden_m: &[f32],
        token_v: u32,
        hidden_m_plus_1: &[f32],
        vocab: &SharedTargetVocabView<'_>,
    ) -> f32 {
        let q = self.project_query(token_u, hidden_m, vocab);
        let k = self.project_key(token_v, hidden_m_plus_1, vocab);
        let inv_sqrt_r = crate::modules::dim_to_f32(self.rank)
            .unwrap_or(1.0)
            .sqrt()
            .recip();
        let mut dot = 0.0_f32;
        for (&qv, &kv) in q.iter().zip(k.iter()) {
            dot = qv.mul_add(kv, dot);
        }
        dot * inv_sqrt_r
    }

    /// Select the globally optimal joint block token sequence `(y_1, ..., y_B)` via Viterbi dynamic programming,
    /// returning `(selected_tokens, posterior_confidences)`.
    #[must_use]
    pub fn select_joint_block_path(
        &self,
        block_hidden: &[f32],
        candidate_ids_per_pos: &[Vec<u32>],
        candidate_logprobs_per_pos: &[Vec<f32>],
        vocab: &SharedTargetVocabView<'_>,
    ) -> (Vec<u32>, Vec<f32>) {
        let b_len = candidate_ids_per_pos
            .len()
            .min(candidate_logprobs_per_pos.len());
        let d = self.hidden_size;
        if b_len == 0 || d == 0 {
            return (Vec::new(), Vec::new());
        }

        let inv_sqrt_r = crate::modules::dim_to_f32(self.rank)
            .unwrap_or(1.0)
            .sqrt()
            .recip();

        let mut state =
            Self::init_viterbi_state(candidate_ids_per_pos, candidate_logprobs_per_pos, b_len);
        if state.dp_scores.is_empty() {
            return (Vec::new(), Vec::new());
        }

        let params = ViterbiForwardParams {
            block_hidden,
            candidate_ids_per_pos,
            candidate_logprobs_per_pos,
            vocab,
            inv_sqrt_r,
            b_len,
        };
        self.forward_viterbi_lattice(&params, &mut state);

        let effective_len = state.dp_scores.len();
        let selected_indices =
            Self::backtrack_viterbi_path(&state.dp_scores, &state.backpointers, effective_len);
        let confidences = Self::compute_viterbi_confidences(
            &state.dp_scores,
            &state.trans_tables,
            &selected_indices,
            effective_len,
        );

        let mut selected_tokens = Vec::with_capacity(effective_len);
        for (pos, &c_idx) in selected_indices.iter().enumerate() {
            let tok = match candidate_ids_per_pos
                .get(pos)
                .and_then(|ids| ids.get(c_idx))
            {
                Some(&t) => t,
                None => 0,
            };
            selected_tokens.push(tok);
        }

        (selected_tokens, confidences)
    }

    fn init_viterbi_state(
        candidate_ids_per_pos: &[Vec<u32>],
        candidate_logprobs_per_pos: &[Vec<f32>],
        b_len: usize,
    ) -> ViterbiLatticeState {
        let mut dp_scores: Vec<Vec<f32>> = Vec::with_capacity(b_len);
        let mut backpointers: Vec<Vec<usize>> = Vec::with_capacity(b_len);
        let mut trans_tables: Vec<Vec<Vec<f32>>> = Vec::with_capacity(b_len);

        let (Some(ids0), Some(lps0)) = (
            candidate_ids_per_pos.first(),
            candidate_logprobs_per_pos.first(),
        ) else {
            return ViterbiLatticeState {
                dp_scores,
                backpointers,
                trans_tables,
            };
        };
        let c0_len = ids0.len().min(lps0.len());
        let Some(lps0_prefix) = lps0.get(..c0_len) else {
            return ViterbiLatticeState {
                dp_scores,
                backpointers,
                trans_tables,
            };
        };
        if c0_len == 0 {
            return ViterbiLatticeState {
                dp_scores,
                backpointers,
                trans_tables,
            };
        }
        dp_scores.push(lps0_prefix.to_vec());
        backpointers.push(vec![0usize; c0_len]);
        trans_tables.push(Vec::new());

        ViterbiLatticeState {
            dp_scores,
            backpointers,
            trans_tables,
        }
    }

    fn forward_viterbi_lattice(
        &self,
        params: &ViterbiForwardParams<'_>,
        state: &mut ViterbiLatticeState,
    ) {
        let d = self.hidden_size;
        for pos in 1..params.b_len {
            let prev_c_len = state.dp_scores.get(pos - 1).map_or(0, Vec::len);
            let cur_ids = params
                .candidate_ids_per_pos
                .get(pos)
                .map_or(&[][..], Vec::as_slice);
            let cur_lps = params
                .candidate_logprobs_per_pos
                .get(pos)
                .map_or(&[][..], Vec::as_slice);
            let cur_c_len = cur_ids.len().min(cur_lps.len());
            if cur_c_len == 0 {
                break;
            }
            let prev_h_start = (pos - 1).saturating_mul(d);
            let prev_h_end = prev_h_start.saturating_add(d);
            let prev_h = params
                .block_hidden
                .get(prev_h_start..prev_h_end)
                .unwrap_or(&[]);

            let cur_h_start = pos.saturating_mul(d);
            let cur_h_end = cur_h_start.saturating_add(d);
            let cur_h = params
                .block_hidden
                .get(cur_h_start..cur_h_end)
                .unwrap_or(&[]);

            let prev_ids = params
                .candidate_ids_per_pos
                .get(pos - 1)
                .and_then(|v| v.get(..prev_c_len))
                .unwrap_or(&[]);
            let prev_queries: Vec<Vec<f32>> = prev_ids
                .iter()
                .map(|&u| self.project_query(u, prev_h, params.vocab))
                .collect();
            let cur_keys: Vec<Vec<f32>> = cur_ids
                .get(..cur_c_len)
                .unwrap_or(&[])
                .iter()
                .map(|&v| self.project_key(v, cur_h, params.vocab))
                .collect();

            let mut cur_scores = vec![f32::NEG_INFINITY; cur_c_len];
            let mut cur_back = vec![0usize; cur_c_len];
            let mut step_trans = vec![vec![0.0_f32; cur_c_len]; prev_c_len];

            for (v_idx, k_vec) in cur_keys.iter().enumerate() {
                let unary_lp = cur_lps.get(v_idx).copied().unwrap_or(f32::NEG_INFINITY);
                let mut best_prev_score = f32::NEG_INFINITY;
                let mut best_prev_idx = 0usize;
                for (u_idx, q_vec) in prev_queries.iter().enumerate() {
                    let mut dot = 0.0_f32;
                    for (&qv, &kv) in q_vec.iter().zip(k_vec.iter()) {
                        dot = qv.mul_add(kv, dot);
                    }
                    let trans = dot * params.inv_sqrt_r;
                    if let Some(row) = step_trans.get_mut(u_idx)
                        && let Some(cell) = row.get_mut(v_idx)
                    {
                        *cell = trans + unary_lp;
                    }
                    let prev_score = state
                        .dp_scores
                        .get(pos - 1)
                        .and_then(|s| s.get(u_idx))
                        .copied()
                        .unwrap_or(f32::NEG_INFINITY);
                    let total = prev_score + trans + unary_lp;
                    if total > best_prev_score {
                        best_prev_score = total;
                        best_prev_idx = u_idx;
                    }
                }
                if let Some(s) = cur_scores.get_mut(v_idx) {
                    *s = best_prev_score;
                }
                if let Some(b) = cur_back.get_mut(v_idx) {
                    *b = best_prev_idx;
                }
            }
            state.dp_scores.push(cur_scores);
            state.backpointers.push(cur_back);
            state.trans_tables.push(step_trans);
        }
    }

    fn backtrack_viterbi_path(
        dp_scores: &[Vec<f32>],
        backpointers: &[Vec<usize>],
        effective_len: usize,
    ) -> Vec<usize> {
        let mut selected_indices = vec![0usize; effective_len];
        let last_scores = dp_scores
            .get(effective_len.saturating_sub(1))
            .map_or(&[][..], Vec::as_slice);
        let mut best_final_idx = 0usize;
        let mut best_final_val = f32::NEG_INFINITY;
        for (idx, &val) in last_scores.iter().enumerate() {
            if val > best_final_val {
                best_final_val = val;
                best_final_idx = idx;
            }
        }
        if let Some(last_sel) = selected_indices.get_mut(effective_len.saturating_sub(1)) {
            *last_sel = best_final_idx;
        }
        for pos in (1..effective_len).rev() {
            let chosen_cur = match selected_indices.get(pos) {
                Some(&idx) => idx,
                None => 0,
            };
            let prev_idx = match backpointers.get(pos).and_then(|bp| bp.get(chosen_cur)) {
                Some(&idx) => idx,
                None => 0,
            };
            if let Some(prev_sel) = selected_indices.get_mut(pos - 1) {
                *prev_sel = prev_idx;
            }
        }
        selected_indices
    }

    fn compute_viterbi_confidences(
        dp_scores: &[Vec<f32>],
        trans_tables: &[Vec<Vec<f32>>],
        selected_indices: &[usize],
        effective_len: usize,
    ) -> Vec<f32> {
        let mut beta: Vec<Vec<f32>> = dp_scores
            .iter()
            .map(|scores| vec![0.0_f32; scores.len()])
            .collect();
        for pos in (0..effective_len.saturating_sub(1)).rev() {
            let prev_len = beta.get(pos).map_or(0, Vec::len);
            let next_len = beta.get(pos + 1).map_or(0, Vec::len);
            for u_idx in 0..prev_len {
                let mut best_b = f32::NEG_INFINITY;
                for v_idx in 0..next_len {
                    let st_val = trans_tables
                        .get(pos + 1)
                        .and_then(|t| t.get(u_idx))
                        .and_then(|r| r.get(v_idx))
                        .copied()
                        .unwrap_or(0.0);
                    let b_val = beta
                        .get(pos + 1)
                        .and_then(|b| b.get(v_idx))
                        .copied()
                        .unwrap_or(0.0);
                    let val = st_val + b_val;
                    if val > best_b {
                        best_b = val;
                    }
                }
                if let Some(row) = beta.get_mut(pos)
                    && let Some(cell) = row.get_mut(u_idx)
                {
                    *cell = if best_b.is_finite() { best_b } else { 0.0 };
                }
            }
        }

        let mut confidences = Vec::with_capacity(effective_len);
        for (pos, &c_idx) in selected_indices.iter().enumerate() {
            let pos_alpha = dp_scores.get(pos).map_or(&[][..], Vec::as_slice);
            let pos_beta = beta.get(pos).map_or(&[][..], Vec::as_slice);
            let mut max_m = f32::NEG_INFINITY;
            for (a, b) in pos_alpha.iter().zip(pos_beta.iter()) {
                let m = *a + *b;
                if m > max_m {
                    max_m = m;
                }
            }
            let mut denom = 0.0_f32;
            for (a, b) in pos_alpha.iter().zip(pos_beta.iter()) {
                denom += ((*a + *b) - max_m).exp();
            }
            let chosen_m = pos_alpha.get(c_idx).copied().unwrap_or(0.0)
                + pos_beta.get(c_idx).copied().unwrap_or(0.0);
            let conf = if denom > 0.0 {
                ((chosen_m - max_m).exp() / denom).clamp(0.0, 1.0)
            } else {
                1.0
            };
            confidences.push(conf);
        }
        confidences
    }
}
