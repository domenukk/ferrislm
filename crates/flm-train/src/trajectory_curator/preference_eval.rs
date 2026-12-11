//! Preference training (`ORPO` / `DPO`) and zero-prompt-gradient leakage auditing (`L119.B.3`).

use serde::{Deserialize, Serialize};

use super::{
    CuratedSftTrajectoryExample, DEFAULT_DPO_BETA, DEFAULT_ORPO_LAMBDA, ERR_EMPTY_CURATED_DATASET,
    LoraAdapterGradients, PROB_CLAMP_MAX, PROB_CLAMP_MIN, PostTrainMode, PreferencePairExample,
    TinyCpuTrainer, forward_and_backward_masked_sft, usize_to_f32_bounded,
};

/// Audit report proving exact `0.0` prompt-token and tool-stdout gradient leakage (`L119.B.3`, §9.5 T3).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PromptGradientLeakageAudit {
    /// Count of positions with `label_mask == 0` (`System`, `User`, and `ToolStdout`).
    pub prompt_and_stdout_positions: usize,
    /// Count of positions with `label_mask == 1` (`Assistant` and passing `ToolCall`).
    pub supervised_assistant_and_tool_positions: usize,
    /// Maximum absolute gradient on `d_final_normed` at any position with `label_mask == 0` (`must be == 0.0`).
    pub max_prompt_or_stdout_logit_grad_abs: f32,
    /// Global `LoRA` parameter gradient norm when `label_mask` is zeroed on assistant tokens (`must be == 0.0`).
    pub prompt_only_adapter_grad_norm: f32,
    /// Absolute difference in loss when mutating target token IDs at all `label_mask == 0` positions (`must be == 0.0`).
    pub mutated_prompt_target_loss_diff: f32,
    /// Maximum absolute difference in `LoRA` gradients when mutating target token IDs at all `label_mask == 0` positions (`must be == 0.0`).
    pub mutated_prompt_target_grad_max_abs_diff: f32,
    /// Global `LoRA` parameter gradient norm on the supervised tokens (`must be > 0.0`).
    pub supervised_adapter_grad_norm: f32,
}

fn total_adapter_grad_norm(grads: &[LoraAdapterGradients]) -> f32 {
    grads
        .iter()
        .map(LoraAdapterGradients::norm_sq)
        .sum::<f32>()
        .sqrt()
}

fn max_adapter_grad_abs_diff(a: &[LoraAdapterGradients], b: &[LoraAdapterGradients]) -> f32 {
    let mut max_diff = 0.0_f32;
    for (ga, gb) in a.iter().zip(b.iter()) {
        for (&va, &vb) in ga.d_lora_a.iter().zip(gb.d_lora_a.iter()) {
            max_diff = max_diff.max((va - vb).abs());
        }
        for (&va, &vb) in ga.d_lora_b.iter().zip(gb.d_lora_b.iter()) {
            max_diff = max_diff.max((va - vb).abs());
        }
    }
    max_diff
}

/// Audit a [`CuratedSftTrajectoryExample`] on `trainer` to prove `0.0` prompt-token and tool-stdout gradient leakage (`L119.B.3`).
///
/// # Errors
/// Returns an error string if the sequence or mask dimensions are invalid.
pub fn audit_prompt_token_zero_gradient_leakage(
    trainer: &TinyCpuTrainer,
    example: &CuratedSftTrajectoryExample,
) -> Result<PromptGradientLeakageAudit, String> {
    let (loss_orig, grads_orig, d_final_normed) = forward_and_backward_masked_sft(
        trainer,
        &example.input_ids,
        &example.target_ids,
        &example.label_mask,
    )?;

    let h = trainer.config.hidden_size;
    let mut max_prompt_or_stdout_logit_grad_abs = 0.0_f32;
    for (d_tok, &mask_bit) in d_final_normed
        .chunks_exact(h)
        .zip(example.label_mask.iter())
    {
        if mask_bit == 0 {
            for &val in d_tok {
                max_prompt_or_stdout_logit_grad_abs =
                    max_prompt_or_stdout_logit_grad_abs.max(val.abs());
            }
        }
    }

    // 1. Run with all assistant/tool positions masked to 0 (pure prompt + tool stdout mask)
    let zero_mask = vec![0_u8; example.label_mask.len()];
    let (_loss_zero, grads_zero, _d_norm_zero) = forward_and_backward_masked_sft(
        trainer,
        &example.input_ids,
        &example.target_ids,
        &zero_mask,
    )?;
    let prompt_only_adapter_grad_norm = total_adapter_grad_norm(&grads_zero);

    // 2. Perturb every prompt/system/tool_stdout target token ID (`label_mask == 0`) and prove exact 0.0 change in loss & gradients
    let mutated_targets: Vec<u32> = example
        .target_ids
        .iter()
        .zip(example.label_mask.iter())
        .map(|(&tgt, &mask_bit)| {
            if mask_bit == 0 {
                tgt.wrapping_add(13)
            } else {
                tgt
            }
        })
        .collect();
    let (loss_mutated, grads_mutated, _d_norm_mut) = forward_and_backward_masked_sft(
        trainer,
        &example.input_ids,
        &mutated_targets,
        &example.label_mask,
    )?;

    Ok(PromptGradientLeakageAudit {
        prompt_and_stdout_positions: example.masked_prompt_and_stdout_token_count,
        supervised_assistant_and_tool_positions: example.supervised_token_count,
        max_prompt_or_stdout_logit_grad_abs,
        prompt_only_adapter_grad_norm,
        mutated_prompt_target_loss_diff: (loss_orig - loss_mutated).abs(),
        mutated_prompt_target_grad_max_abs_diff: max_adapter_grad_abs_diff(
            &grads_orig,
            &grads_mutated,
        ),
        supervised_adapter_grad_norm: total_adapter_grad_norm(&grads_orig),
    })
}

/// Per-step metrics recorded during `ORPO` or `DPO` preference training (`L119.B.3`, §9.5 T3).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PreferenceStepMetrics {
    /// Zero-based optimization step index.
    pub step: usize,
    /// Total `ORPO` or `DPO` objective loss at this step.
    pub objective_loss: f32,
    /// Mean negative log-likelihood on winning completions $y_{\text{win}}$.
    pub sft_win_nll: f32,
    /// Mean completion token log-probability $\bar{\log p}_\theta(y_{\text{win}} \mid x)$.
    pub win_mean_logprob: f32,
    /// Mean completion token log-probability $\bar{\log p}_\theta(y_{\text{lose}} \mid x)$.
    pub lose_mean_logprob: f32,
    /// Winning completion log-odds $\log \frac{p_{\text{win}}}{1 - p_{\text{win}}}$.
    pub win_log_odds: f32,
    /// Rejected completion log-odds $\log \frac{p_{\text{lose}}}{1 - p_{\text{lose}}}$.
    pub lose_log_odds: f32,
    /// Preference log-odds margin $\Delta_{\text{log-odds}} = \log \text{odds}(y_{\text{win}} \mid x) - \log \text{odds}(y_{\text{lose}} \mid x)$.
    pub log_odds_margin: f32,
}

/// Summary report for an `ORPO` or `DPO` preference post-training run (`L119.B.3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreferenceTrainingReport {
    /// Mode executed (`Orpo` or `Dpo`).
    pub mode: PostTrainMode,
    /// Per-step metrics across all optimization steps.
    pub steps: Vec<PreferenceStepMetrics>,
    /// Initial log-odds preference margin at step `0`.
    pub initial_log_odds_margin: f32,
    /// Final log-odds preference margin at step `steps - 1`.
    pub final_log_odds_margin: f32,
    /// Whether `log_odds_margin` increased strictly monotonically across all steps.
    pub is_strictly_monotonic_margin_increase: bool,
    /// Maximum absolute gradient leakage on prompt tokens (`must be == 0.0`).
    pub prompt_grad_leakage_max_abs: f32,
}

fn compute_log_odds_from_mean_logprob(mean_logprob: f32) -> (f32, f32) {
    let prob = mean_logprob.exp().clamp(PROB_CLAMP_MIN, PROB_CLAMP_MAX);
    let log_odds = (prob / (1.0 - prob)).ln();
    (prob, log_odds)
}

fn accumulate_scaled_adapter_grads(
    dst: &mut [LoraAdapterGradients],
    src: &[LoraAdapterGradients],
    scale: f32,
) {
    for (d_grad, s_grad) in dst.iter_mut().zip(src.iter()) {
        for (da, &sa) in d_grad.d_lora_a.iter_mut().zip(s_grad.d_lora_a.iter()) {
            *da += scale * sa;
        }
        for (db, &sb) in d_grad.d_lora_b.iter_mut().zip(s_grad.d_lora_b.iter()) {
            *db += scale * sb;
        }
    }
}

/// Run `steps` iterations of `ORPO` or `DPO` preference optimization over `pairs` on `trainer` (`L119.B.3`).
///
/// - For [`PostTrainMode::Orpo`]: optimizes `L_ORPO = L_SFT(y_win | x) - lambda * log(sigma(Delta_log_odds))`.
/// - For [`PostTrainMode::Dpo`]: uses the initial frozen 4-bit model state as the zero-extra-memory reference policy `pi_ref`
///   and optimizes `L_DPO = -log(sigma(beta * ((log_p_theta(y_w) - log_p_ref(y_w)) - (log_p_theta(y_l) - log_p_ref(y_l)))))`.
///
/// # Errors
/// Returns an error string if `pairs` is empty or forward/backward evaluation fails.
pub fn run_preference_training_steps(
    trainer: &mut TinyCpuTrainer,
    pairs: &[PreferencePairExample],
    mode: PostTrainMode,
    steps: usize,
    lr: f32,
) -> Result<PreferenceTrainingReport, String> {
    if pairs.is_empty() || steps == 0 {
        return Err(ERR_EMPTY_CURATED_DATASET.to_owned());
    }

    let mut ref_logprobs = Vec::with_capacity(pairs.len());
    for pair in pairs {
        let (win_in, win_tgt, win_mask) = pair.build_winning_sequence();
        let (lose_in, lose_tgt, lose_mask) = pair.build_losing_sequence();
        let (win_nll_0, _, _) =
            forward_and_backward_masked_sft(trainer, &win_in, &win_tgt, &win_mask)?;
        let (lose_nll_0, _, _) =
            forward_and_backward_masked_sft(trainer, &lose_in, &lose_tgt, &lose_mask)?;
        ref_logprobs.push((-win_nll_0, -lose_nll_0));
    }

    let inv_pairs = 1.0 / usize_to_f32_bounded(pairs.len()).max(1.0);
    let mut step_metrics = Vec::with_capacity(steps);
    let mut prompt_grad_leakage_max_abs = 0.0_f32;
    let h = trainer.config.hidden_size;

    for step in 0..steps {
        let mut combined_grads: Vec<LoraAdapterGradients> = trainer
            .adapters
            .iter()
            .map(LoraAdapterGradients::zeros_like)
            .collect();

        let mut total_obj_loss = 0.0_f32;
        let mut total_win_nll = 0.0_f32;
        let mut total_win_logprob = 0.0_f32;
        let mut total_lose_logprob = 0.0_f32;
        let mut total_win_log_odds = 0.0_f32;
        let mut total_lose_log_odds = 0.0_f32;

        for (pair, &(ref_win_lp, ref_lose_lp)) in pairs.iter().zip(ref_logprobs.iter()) {
            let (win_in, win_tgt, win_mask) = pair.build_winning_sequence();
            let (lose_in, lose_tgt, lose_mask) = pair.build_losing_sequence();

            let (win_nll, win_grads, win_d_norm) =
                forward_and_backward_masked_sft(trainer, &win_in, &win_tgt, &win_mask)?;
            let (lose_nll, lose_grads, lose_d_norm) =
                forward_and_backward_masked_sft(trainer, &lose_in, &lose_tgt, &lose_mask)?;

            for (d_tok, &m) in win_d_norm.chunks_exact(h).zip(win_mask.iter()) {
                if m == 0 {
                    for &v in d_tok {
                        prompt_grad_leakage_max_abs = prompt_grad_leakage_max_abs.max(v.abs());
                    }
                }
            }
            for (d_tok, &m) in lose_d_norm.chunks_exact(h).zip(lose_mask.iter()) {
                if m == 0 {
                    for &v in d_tok {
                        prompt_grad_leakage_max_abs = prompt_grad_leakage_max_abs.max(v.abs());
                    }
                }
            }

            let win_lp = -win_nll;
            let lose_lp = -lose_nll;
            let (p_win, lo_win) = compute_log_odds_from_mean_logprob(win_lp);
            let (p_lose, lo_lose) = compute_log_odds_from_mean_logprob(lose_lp);
            let delta_log_odds = lo_win - lo_lose;

            let (pair_loss, w_win, w_lose) = match mode {
                PostTrainMode::Orpo | PostTrainMode::Sft => {
                    let sig = 1.0 / (1.0 + (-delta_log_odds).exp());
                    let log_sig = sig.clamp(PROB_CLAMP_MIN, 1.0).ln();
                    let obj = win_nll - DEFAULT_ORPO_LAMBDA * log_sig;
                    let coeff = DEFAULT_ORPO_LAMBDA * (1.0 - sig);
                    let weight_win = 1.0 + coeff / (1.0 - p_win).max(1.0e-3);
                    let weight_lose = -coeff / (1.0 - p_lose).max(1.0e-3);
                    (obj, weight_win, weight_lose)
                }
                PostTrainMode::Dpo => {
                    let u = DEFAULT_DPO_BETA * ((win_lp - ref_win_lp) - (lose_lp - ref_lose_lp));
                    let sig = 1.0 / (1.0 + (-u).exp());
                    let obj = -sig.clamp(PROB_CLAMP_MIN, 1.0).ln();
                    let coeff = DEFAULT_DPO_BETA * (1.0 - sig);
                    (obj, 1.0 + coeff, -coeff)
                }
            };

            accumulate_scaled_adapter_grads(&mut combined_grads, &win_grads, w_win * inv_pairs);
            accumulate_scaled_adapter_grads(&mut combined_grads, &lose_grads, w_lose * inv_pairs);

            total_obj_loss += pair_loss * inv_pairs;
            total_win_nll += win_nll * inv_pairs;
            total_win_logprob += win_lp * inv_pairs;
            total_lose_logprob += lose_lp * inv_pairs;
            total_win_log_odds += lo_win * inv_pairs;
            total_lose_log_odds += lo_lose * inv_pairs;
        }

        let margin = total_win_log_odds - total_lose_log_odds;
        step_metrics.push(PreferenceStepMetrics {
            step,
            objective_loss: total_obj_loss,
            sft_win_nll: total_win_nll,
            win_mean_logprob: total_win_logprob,
            lose_mean_logprob: total_lose_logprob,
            win_log_odds: total_win_log_odds,
            lose_log_odds: total_lose_log_odds,
            log_odds_margin: margin,
        });

        trainer.apply_sgd_step(&combined_grads, lr);
    }

    let initial_log_odds_margin = step_metrics.first().map_or(0.0, |m| m.log_odds_margin);
    let final_log_odds_margin = step_metrics.last().map_or(0.0, |m| m.log_odds_margin);
    let is_strictly_monotonic_margin_increase = step_metrics
        .windows(2)
        .all(|w| matches!(w, [prev, next] if next.log_odds_margin > prev.log_odds_margin));

    Ok(PreferenceTrainingReport {
        mode,
        steps: step_metrics,
        initial_log_odds_margin,
        final_log_odds_margin,
        is_strictly_monotonic_margin_increase,
        prompt_grad_leakage_max_abs,
    })
}

#[cfg(test)]
mod tests {
    use super::super::{u32_to_vocab_index, usize_to_f32_bounded};

    #[test]
    fn u32_to_vocab_index_preserves_high_bits_above_u16_max() {
        let vocab_size = 151_936_usize;
        assert_eq!(u32_to_vocab_index(65_536, vocab_size), Ok(65_536));
        assert_eq!(u32_to_vocab_index(128_000, vocab_size), Ok(128_000));
        assert!(u32_to_vocab_index(200_000, vocab_size).is_err());
    }

    #[test]
    fn usize_to_f32_bounded_handles_values_above_u16_max() {
        assert_eq!(
            usize_to_f32_bounded(65_536).to_bits(),
            65_536.0_f32.to_bits()
        );
        assert_eq!(
            usize_to_f32_bounded(100_000).to_bits(),
            100_000.0_f32.to_bits()
        );
        assert_eq!(
            usize_to_f32_bounded(1_000_000).to_bits(),
            1_000_000.0_f32.to_bits()
        );
    }
}
