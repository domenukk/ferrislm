//! Streaming quality gate evaluation (`ppl` and per-position `kl` against a reference model) without materializing full-corpus logits (`L74.B.2`, `docs/design/training_and_quant.md` §3.6).

use flm_ops::kernels::{
    elementwise::{add_cpu, swiglu_cpu},
    norm::rmsnorm_cpu,
};

use crate::trainer::{TinyCpuTrainer, apply_rope_interleaved_token};

/// Error returned when streaming evaluation receives fewer than 2 tokens (`1` causal transition).
pub const ERR_EVAL_CORPUS_TOO_SHORT: &str =
    "Streaming evaluation corpus must contain at least 2 tokens (1 next-token transition)";

/// Error returned when candidate and reference models report different vocabulary sizes.
pub const ERR_EVAL_VOCAB_MISMATCH: &str =
    "Candidate and reference models must have identical vocabulary sizes for KL evaluation";

/// Closed metric selection for `flm eval --metric ...` (`docs/design/training_and_quant.md` §3.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalMetricSet {
    /// Compute only streaming perplexity (`ppl`).
    PerplexityOnly,
    /// Compute only per-position KL divergence (`kl`) against a reference model.
    KlOnly,
    /// Compute both streaming perplexity (`ppl`) and per-position KL divergence (`kl`).
    PerplexityAndKl,
}

impl EvalMetricSet {
    /// Parse `--metric ppl`, `--metric kl`, or `--metric ppl,kl`.
    ///
    /// # Errors
    /// Returns an error naming the unsupported metric token if parsing fails.
    pub fn parse_cli_spec(spec: &str) -> Result<Self, String> {
        let mut want_ppl = false;
        let mut want_kl = false;
        for part in spec.split(',') {
            match part.trim() {
                "ppl" | "perplexity" => want_ppl = true,
                "kl" => want_kl = true,
                other => {
                    return Err(format!(
                        "unsupported eval metric '{other}' (expected 'ppl', 'kl', or 'ppl,kl')"
                    ));
                }
            }
        }
        match (want_ppl, want_kl) {
            (true, true) => Ok(Self::PerplexityAndKl),
            (true, false) => Ok(Self::PerplexityOnly),
            (false, true) => Ok(Self::KlOnly),
            (false, false) => {
                Err("at least one eval metric ('ppl' or 'kl') is required".to_owned())
            }
        }
    }

    /// Whether perplexity (`ppl`) is enabled.
    #[must_use]
    pub const fn includes_ppl(self) -> bool {
        matches!(self, Self::PerplexityOnly | Self::PerplexityAndKl)
    }

    /// Whether KL divergence (`kl`) is enabled.
    #[must_use]
    pub const fn includes_kl(self) -> bool {
        matches!(self, Self::KlOnly | Self::PerplexityAndKl)
    }
}

/// Streaming next-token logit provider for `flm eval` (`docs/design/training_and_quant.md` §3.6).
pub trait StreamingLogitModel {
    /// Vocabulary size (`out_features` of `lm_head`).
    fn vocab_size(&self) -> usize;

    /// Reset any internal sequence state before starting a new corpus stream.
    fn reset_state(&mut self);

    /// Advance one token position `(pos, token_id)` and write the unnormalized next-token logits (`[vocab_size]`) into `out_logits`.
    ///
    /// # Errors
    /// Returns an error if `out_logits.len != self.vocab_size` or model execution fails.
    fn step_next_token_logits(
        &mut self,
        pos: usize,
        token_id: u32,
        out_logits: &mut [f32],
    ) -> Result<(), String>;
}

/// Result of a streaming quality gate evaluation (`L74.B.2`).
#[derive(Debug, Clone, PartialEq)]
pub struct StreamingEvalReport {
    /// Number of next-token transitions evaluated (`corpus.len - 1`).
    pub evaluated_positions: usize,
    /// Mean negative log-likelihood (nats per token) of the candidate model on the corpus.
    pub mean_nll: f64,
    /// Candidate model perplexity (`exp(mean_nll)`).
    pub perplexity: f64,
    /// Mean KL divergence `KL(P_ref || P_cand)` across all evaluated positions (`None` if no reference model was provided).
    pub mean_kl: Option<f64>,
    /// Maximum single-position KL divergence `KL(P_ref || P_cand)` across all evaluated positions (`None` if no reference model was provided).
    pub max_kl: Option<f64>,
    /// Peak live `f32` logit elements allocated at any instant (`vocab_size` without reference, `2 * vocab_size` with reference).
    pub peak_live_logit_elements: usize,
}

fn compute_log_softmax_f64(logits: &[f32], log_probs: &mut [f64]) {
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let max_f64 = f64::from(max_val);
    let mut sum_exp = 0.0_f64;
    for (lp, &z) in log_probs.iter_mut().zip(logits) {
        let shifted = f64::from(z) - max_f64;
        *lp = shifted;
        sum_exp += shifted.exp();
    }
    let lse = sum_exp.ln();
    for lp in log_probs.iter_mut() {
        *lp -= lse;
    }
}

fn compute_position_kl(
    cand_logits: &[f32],
    cand_log_probs: &[f64],
    ref_logits: &[f32],
    ref_log_probs: &mut [f64],
) -> f64 {
    if cand_logits
        .iter()
        .zip(ref_logits.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits())
    {
        return 0.0_f64;
    }
    compute_log_softmax_f64(ref_logits, ref_log_probs);
    let mut kl_sum = 0.0_f64;
    for (&log_p_ref, &log_p_cand) in ref_log_probs.iter().zip(cand_log_probs) {
        let p_ref = log_p_ref.exp();
        if p_ref > 0.0 {
            kl_sum += p_ref * (log_p_ref - log_p_cand);
        }
    }
    kl_sum.max(0.0)
}

/// Evaluate streaming perplexity (`ppl`) and optional per-position KL divergence (`kl`) against `reference` on `corpus_tokens` without ever materializing `[corpus_len, vocab_size]` logits (`L74.B.2`).
///
/// # Errors
/// Returns an error if `corpus_tokens.len < 2`, if `reference` has a mismatched `vocab_size`, or if a model step fails.
pub fn evaluate_streaming_ppl_and_kl(
    candidate: &mut dyn StreamingLogitModel,
    mut reference: Option<&mut dyn StreamingLogitModel>,
    corpus_tokens: &[u32],
) -> Result<StreamingEvalReport, String> {
    if corpus_tokens.len() < 2 {
        return Err(ERR_EVAL_CORPUS_TOO_SHORT.to_owned());
    }
    let vocab_size = candidate.vocab_size();
    if vocab_size == 0 {
        return Err("candidate model vocab_size must be >= 1".to_owned());
    }
    if let Some(ref_model) = reference.as_deref()
        && ref_model.vocab_size() != vocab_size
    {
        return Err(ERR_EVAL_VOCAB_MISMATCH.to_owned());
    }

    candidate.reset_state();
    if let Some(ref_model) = reference.as_deref_mut() {
        ref_model.reset_state();
    }

    let num_transitions = corpus_tokens.len() - 1;
    let mut cand_logits = vec![0.0_f32; vocab_size];
    let mut cand_log_probs = vec![0.0_f64; vocab_size];
    let mut ref_logits = if reference.is_some() {
        vec![0.0_f32; vocab_size]
    } else {
        Vec::new()
    };
    let mut ref_log_probs = if reference.is_some() {
        vec![0.0_f64; vocab_size]
    } else {
        Vec::new()
    };
    let peak_live_logit_elements = cand_logits.len() + ref_logits.len();

    let (mut total_nll, mut total_kl, mut max_kl) = (0.0_f64, 0.0_f64, 0.0_f64);
    let transitions = corpus_tokens.iter().zip(corpus_tokens.iter().skip(1));
    for (pos, (&input_token, &next_token)) in transitions.enumerate() {
        let target_token = usize::try_from(next_token)
            .map_err(|err| format!("target token {next_token} does not fit usize: {err}"))?;
        if target_token >= vocab_size {
            return Err(format!(
                "target token {target_token} outside candidate vocab_size {vocab_size}"
            ));
        }

        candidate.step_next_token_logits(pos, input_token, &mut cand_logits)?;
        compute_log_softmax_f64(&cand_logits, &mut cand_log_probs);

        let nll_pos = -cand_log_probs.get(target_token).ok_or_else(|| {
            format!("target token {target_token} outside candidate vocab_size {vocab_size}")
        })?;
        total_nll += nll_pos;

        if let Some(ref_model) = reference.as_deref_mut() {
            ref_model.step_next_token_logits(pos, input_token, &mut ref_logits)?;
            let kl_pos = compute_position_kl(
                &cand_logits,
                &cand_log_probs,
                &ref_logits,
                &mut ref_log_probs,
            );
            total_kl += kl_pos;
            max_kl = max_kl.max(kl_pos);
        }
    }

    let num_transitions_f64 = f64::from(u32::try_from(num_transitions).map_err(|err| {
        format!("evaluated position count {num_transitions} does not fit u32: {err}")
    })?);
    let mean_nll = total_nll / num_transitions_f64;
    let perplexity = mean_nll.exp();
    let (mean_kl, max_kl) = if reference.is_some() {
        (Some(total_kl / num_transitions_f64), Some(max_kl))
    } else {
        (None, None)
    };

    Ok(StreamingEvalReport {
        evaluated_positions: num_transitions,
        mean_nll,
        perplexity,
        mean_kl,
        max_kl,
        peak_live_logit_elements,
    })
}

impl StreamingLogitModel for TinyCpuTrainer {
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn reset_state(&mut self) {}

    fn step_next_token_logits(
        &mut self,
        pos: usize,
        token_id: u32,
        out_logits: &mut [f32],
    ) -> Result<(), String> {
        let h = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let v = self.config.vocab_size;
        let eps = self.config.rms_norm_eps;
        if out_logits.len() != v {
            return Err(format!(
                "out_logits length {} does not match vocab_size {}",
                out_logits.len(),
                v
            ));
        }
        let id = usize::try_from(token_id)
            .map_err(|err| format!("token id {token_id} does not fit usize: {err}"))?;
        if id >= v {
            return Err(format!("token id {id} outside vocab_size {v}"));
        }
        let mut current_h = self
            .embeddings
            .get(id * h..(id + 1) * h)
            .ok_or_else(|| format!("embedding row {id} exceeds table of {v} rows"))?
            .to_vec();
        let mut next_h = vec![0.0_f32; h];

        let mut x_norm1 = vec![0.0_f32; h];
        let mut attn_vec = vec![0.0_f32; h];
        let mut h_mid = vec![0.0_f32; h];
        let mut x_norm2 = vec![0.0_f32; h];
        let mut gate = vec![0.0_f32; inter];
        let mut up = vec![0.0_f32; inter];
        let mut swiglu = vec![0.0_f32; inter];
        let mut mlp_out = vec![0.0_f32; h];

        for layer in &self.layers {
            let attn_adapter = self.adapters.get(layer.attn_lora_idx).ok_or_else(|| {
                format!(
                    "attention adapter index {} out of range",
                    layer.attn_lora_idx
                )
            })?;
            let down_adapter = self.adapters.get(layer.down_lora_idx).ok_or_else(|| {
                format!("down adapter index {} out of range", layer.down_lora_idx)
            })?;
            rmsnorm_cpu(&current_h, &layer.input_layernorm, eps, &mut x_norm1);
            layer.attn_proj.forward_token(&x_norm1, &mut attn_vec);
            attn_adapter.forward_add_token(&x_norm1, &mut attn_vec);
            apply_rope_interleaved_token(&mut attn_vec, pos);
            add_cpu(&current_h, &attn_vec, &mut h_mid);

            rmsnorm_cpu(&h_mid, &layer.post_attention_layernorm, eps, &mut x_norm2);
            layer.gate_proj.forward_token(&x_norm2, &mut gate);
            layer.up_proj.forward_token(&x_norm2, &mut up);
            swiglu_cpu(&gate, &up, &mut swiglu);

            layer.down_proj.forward_token(&swiglu, &mut mlp_out);
            down_adapter.forward_add_token(&swiglu, &mut mlp_out);
            add_cpu(&h_mid, &mlp_out, &mut next_h);
            std::mem::swap(&mut current_h, &mut next_h);
        }

        let mut final_h = vec![0.0_f32; h];
        rmsnorm_cpu(&current_h, &self.final_norm, eps, &mut final_h);
        self.lm_head.forward_token(&final_h, out_logits);
        Ok(())
    }
}

impl StreamingLogitModel for flm_quant::TinyCheckpointModel {
    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn reset_state(&mut self) {}

    fn step_next_token_logits(
        &mut self,
        _pos: usize,
        token_id: u32,
        out_logits: &mut [f32],
    ) -> Result<(), String> {
        self.forward_token_logits(token_id, out_logits)
            .map_err(|e| e.to_string())
    }
}
