//! Two-in-flight overlapping speculative laps (`PipeInfer`-style) and hybrid prompt-lookup + native
//! `MTP` draft planning for [`super::LayerRangePipelineBackend`].

#![forbid(unsafe_code)]

use std::{sync::atomic::Ordering, time::Instant};

use flm_common::sampling::SamplingOptions;
use flm_engine::{
    device::{LayerRangePipeline, OverlappedVerifyOutcome},
    sampling::SamplingWorkspace,
    speculative::{PromptLookupConfig, STRONG_PROMPT_LOOKUP_MIN_NGRAM, lookup_prompt_continuation},
};

use super::{
    LayerRangePipelineBackend, MSG_LAYER_RANGE_EMPTY_PROMPT, MSG_LAYER_RANGE_PIPELINE_POISONED,
    is_unpenalized_greedy,
};
use crate::backend::InferenceBackend;

#[derive(Clone, Copy)]
pub(super) struct HybridStreamSpec<'a> {
    pub(super) prompt: &'a str,
    pub(super) budget: usize,
    pub(super) fixed_k: usize,
    pub(super) use_mtp: bool,
    pub(super) use_lookup: bool,
}

struct DecodeStreamCursor {
    eos_id: u32,
    budget: usize,
    emitted: usize,
    last_token: u32,
    full_history: Vec<u32>,
    output: String,
}

#[derive(Clone, Copy)]
struct DraftPlanArgs<'a> {
    full_history: &'a [u32],
    last_token: u32,
    max_w0_k: usize,
    max_w1_k: usize,
    lookup_cfg: Option<&'a PromptLookupConfig>,
    last_lookup_full_accept: bool,
}

/// Minimum remote stages required for [`SpeculativeLapOverlapMode::Auto`] activation.
pub const AUTO_OVERLAP_MIN_REMOTE_STAGES: usize = 2;
/// Minimum ring network share required for [`SpeculativeLapOverlapMode::Auto`] activation.
pub const AUTO_OVERLAP_MIN_NETWORK_SHARE: f32 = 0.40;
/// Minimum draft acceptance EMA required for [`SpeculativeLapOverlapMode::Auto`] activation.
pub const AUTO_OVERLAP_MIN_ALPHA: f32 = 0.70;

/// Policy controlling 2-window overlapping speculative ring execution on [`super::LayerRangePipelineBackend`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum SpeculativeLapOverlapMode {
    /// Never launch a second speculative lap in flight.
    Off,
    /// Activate automatically when `remote_stages >= 2`, `network_share >= 0.40`, and `alpha >= 0.70`.
    #[default]
    Auto,
    /// Activate whenever `remote_stages >= 1` and enough output token budget remains (`>= K + 2`).
    ForceOn,
}

impl SpeculativeLapOverlapMode {
    /// Returns `true` when a second continuation window `w1` should be launched in flight.
    #[must_use]
    pub fn should_overlap(self, remote_stages: usize, network_share: f32, alpha: f32) -> bool {
        match self {
            Self::Off => false,
            Self::ForceOn => remote_stages >= 1,
            Self::Auto => {
                remote_stages >= AUTO_OVERLAP_MIN_REMOTE_STAGES
                    && network_share >= AUTO_OVERLAP_MIN_NETWORK_SHARE
                    && alpha >= AUTO_OVERLAP_MIN_ALPHA
            }
        }
    }
}

/// Source that produced a speculative draft token sequence on Phone 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftSource {
    /// No draft tokens proposed (`M = 1` single-token step).
    None,
    /// Zero-cost suffix n-gram continuation from recent prompt/output history.
    PromptLookup,
    /// In-model neural Multi-Token Prediction (`MTP` / `nextn`) head.
    NativeMtp,
}

/// Planned primary (`w0`) and optional overlapped continuation (`w1`) draft windows.
#[derive(Debug, Clone)]
pub struct PlannedDraftWindows {
    /// Primary draft tokens `[d_1, ..., d_K]` verified in batch `b0 = [last_token, d_1..d_K]`.
    pub w0: Vec<u32>,
    /// Source of [`Self::w0`].
    pub w0_source: DraftSource,
    /// Optional continuation `[d_{K+1}, ..., d_{2K}]` dispatched concurrently at `seq_pos = p + 1 + K`.
    pub w1: Vec<u32>,
    /// Source of [`Self::w1`].
    pub w1_source: DraftSource,
}

/// Drafts `w0` (`<= max_w0_k`) and optional `w1` (`<= max_w1_k`) on Phone 0 with zero network hops,
/// preferring zero-cost suffix prompt-lookup on strong (`>= 3`-gram) matches or when no `MTP` head
/// is active (`>= 2`-gram), and falling back to native `MTP` otherwise.
fn plan_hybrid_draft_windows(
    pipeline: &mut LayerRangePipeline,
    args: DraftPlanArgs<'_>,
) -> Result<PlannedDraftWindows, String> {
    let DraftPlanArgs {
        full_history,
        last_token,
        max_w0_k,
        max_w1_k,
        lookup_cfg,
        last_lookup_full_accept,
    } = args;
    if max_w0_k == 0 {
        return Ok(PlannedDraftWindows {
            w0: Vec::new(),
            w0_source: DraftSource::None,
            w1: Vec::new(),
            w1_source: DraftSource::None,
        });
    }
    let mtp_active = pipeline.is_mtp_enabled();
    let total_chain_cap = max_w0_k.saturating_add(max_w1_k);

    if let Some(cfg) = lookup_cfg {
        let min_required = if mtp_active {
            STRONG_PROMPT_LOOKUP_MIN_NGRAM
        } else {
            cfg.min_ngram
        };
        let first_req = if max_w1_k > 0 {
            total_chain_cap
        } else {
            max_w0_k
        };
        let hit = lookup_prompt_continuation(full_history, first_req, cfg, last_lookup_full_accept);
        if hit.matched_ngram_len >= min_required && !hit.tokens.is_empty() {
            let split_at = hit.tokens.len().min(max_w0_k);
            let w0 = hit
                .tokens
                .get(..split_at)
                .map_or_else(Vec::new, <[u32]>::to_vec);
            let mut w1 = if max_w1_k > 0 && w0.len() == max_w0_k {
                hit.tokens
                    .get(split_at..split_at.saturating_add(max_w1_k).min(hit.tokens.len()))
                    .map_or_else(Vec::new, <[u32]>::to_vec)
            } else {
                Vec::new()
            };
            // If `lookup_prompt_continuation` capped at `initial_cap == w0.len()`, extend `w1`
            // speculatively from `full_history + w0` assuming `w0` fully accepts.
            if w1.is_empty() && max_w1_k > 0 && w0.len() == max_w0_k {
                let mut spec_hist = Vec::with_capacity(full_history.len().saturating_add(w0.len()));
                spec_hist.extend_from_slice(full_history);
                spec_hist.extend_from_slice(&w0);
                let cont = lookup_prompt_continuation(&spec_hist, max_w1_k, cfg, true);
                if cont.matched_ngram_len >= cfg.min_ngram {
                    w1 = cont.tokens;
                }
            }
            let w1_source = if w1.is_empty() {
                DraftSource::None
            } else {
                DraftSource::PromptLookup
            };
            return Ok(PlannedDraftWindows {
                w0,
                w0_source: DraftSource::PromptLookup,
                w1,
                w1_source,
            });
        }
    }

    if !mtp_active {
        return Ok(PlannedDraftWindows {
            w0: Vec::new(),
            w0_source: DraftSource::None,
            w1: Vec::new(),
            w1_source: DraftSource::None,
        });
    }

    let all_mtp = pipeline
        .draft_native_mtp(last_token, total_chain_cap)
        .map_err(|e| e.to_string())?;
    let split_at = all_mtp.len().min(max_w0_k);
    let w0 = all_mtp
        .get(..split_at)
        .map_or_else(Vec::new, <[u32]>::to_vec);
    let w1 = if max_w1_k > 0 && split_at == max_w0_k {
        all_mtp
            .get(split_at..split_at.saturating_add(max_w1_k).min(all_mtp.len()))
            .map_or_else(Vec::new, <[u32]>::to_vec)
    } else {
        Vec::new()
    };
    Ok(PlannedDraftWindows {
        w0_source: if w0.is_empty() {
            DraftSource::None
        } else {
            DraftSource::NativeMtp
        },
        w1_source: if w1.is_empty() {
            DraftSource::None
        } else {
            DraftSource::NativeMtp
        },
        w0,
        w1,
    })
}

/// Executes an overlapped 2-window verify cycle over `pipeline`, mapping errors to serving strings.
pub(super) fn run_overlapped_verify_step(
    pipeline: &mut LayerRangePipeline,
    last_token: u32,
    planned: &PlannedDraftWindows,
    sampling: Option<(&SamplingOptions, &mut SamplingWorkspace)>,
    is_stop_token: &dyn Fn(u32) -> bool,
    logits: &mut [f32],
) -> Result<OverlappedVerifyOutcome, String> {
    pipeline
        .verify_overlapped_draft_windows(
            last_token,
            &planned.w0,
            &planned.w1,
            sampling,
            is_stop_token,
            logits,
        )
        .map_err(|e| e.to_string())
}

impl LayerRangePipelineBackend {
    pub(super) fn generate_stream_plain_single_token(
        &self,
        prompt: &str,
        budget: usize,
        base_options: &SamplingOptions,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let prompt_tokens = self.encode(prompt, true)?;
        if prompt_tokens.is_empty() {
            return Err(MSG_LAYER_RANGE_EMPTY_PROMPT.to_owned());
        }
        let eos_id = self.engine.eos_token_id().map_err(|e| e.to_string())?;
        let first_token_greedy = self.engine.first_token_greedy();
        let mut pipeline = self
            .pipeline
            .lock()
            .map_err(|e| format!("{MSG_LAYER_RANGE_PIPELINE_POISONED}: {e}"))?;
        pipeline.set_mtp_enabled(false);
        let chunk_tokens = self.effective_chunk_tokens(&pipeline)?;
        let mut workspace = self
            .workspace
            .lock()
            .map_err(|e| format!("sampling workspace lock is poisoned: {e}"))?;
        pipeline.begin_sequence();
        let mut logits = vec![0.0_f32; self.engine.model.config.vocab_size];
        pipeline
            .forward_prefill_pipelined(&prompt_tokens, chunk_tokens, &mut logits)
            .map_err(|e| e.to_string())?;
        let mut output = String::new();
        for step in 0..budget {
            let options = base_options.for_step(step == 0, first_token_greedy);
            let token = workspace
                .sample_token_step(&mut logits, pipeline.token_history(), &options, None, None)
                .map_err(|e| e.to_string())?;
            if self.is_stop_token(token, eos_id) {
                break;
            }
            let piece = self.decode(&[token])?;
            output.push_str(&piece);
            if !callback(&piece, token)? {
                break;
            }
            if step.saturating_add(1) < budget {
                pipeline
                    .forward(&[token], &mut logits)
                    .map_err(|e| e.to_string())?;
            }
        }
        drop(workspace);
        drop(pipeline);
        Ok(output)
    }

    /// Runs greedy speculative generation with a caller-supplied `drafter` closure (`L162.C.3`).
    ///
    /// # Errors
    /// Returns an error string if tokenisation, pipeline execution, or `callback` fails.
    pub fn generate_stream_speculative(
        &self,
        prompt: &str,
        max_tokens: Option<usize>,
        max_draft_tokens: usize,
        drafter: &mut dyn FnMut(&[u32], usize) -> Vec<u32>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let greedy_opts = SamplingOptions::greedy();
        self.generate_stream_speculative_with_options(
            prompt,
            max_tokens,
            max_draft_tokens,
            &greedy_opts,
            drafter,
            callback,
        )
    }

    /// Runs speculative generation (greedy or stochastic) with a caller-supplied `drafter` (`L162.F.3`).
    ///
    /// # Errors
    /// Returns an error string if tokenisation, pipeline execution, or `callback` fails.
    pub fn generate_stream_speculative_with_options(
        &self,
        prompt: &str,
        max_tokens: Option<usize>,
        max_draft_tokens: usize,
        base_options: &SamplingOptions,
        drafter: &mut dyn FnMut(&[u32], usize) -> Vec<u32>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let budget = max_tokens
            .or(self.engine.default_gen_config.max_new_tokens)
            .unwrap_or(crate::config::DEFAULT_MAX_TOKENS);
        let prompt_tokens = self.encode(prompt, true)?;
        if prompt_tokens.is_empty() {
            return Err(MSG_LAYER_RANGE_EMPTY_PROMPT.to_owned());
        }
        let eos_id = self.engine.eos_token_id().map_err(|e| e.to_string())?;
        let first_token_greedy = self.engine.first_token_greedy();
        let mut pipeline = self
            .pipeline
            .lock()
            .map_err(|e| format!("{MSG_LAYER_RANGE_PIPELINE_POISONED}: {e}"))?;
        let chunk_tokens = self.effective_chunk_tokens(&pipeline)?;
        let mut workspace = self
            .workspace
            .lock()
            .map_err(|e| format!("sampling workspace lock is poisoned: {e}"))?;

        pipeline.begin_sequence();
        let mut logits = vec![0.0_f32; self.engine.model.config.vocab_size];
        pipeline
            .forward_prefill_pipelined(&prompt_tokens, chunk_tokens, &mut logits)
            .map_err(|e| e.to_string())?;
        if budget == 0 {
            return Ok(String::new());
        }
        let first_opts = base_options.for_step(true, first_token_greedy);
        let first_tok = workspace
            .sample_token_step(
                &mut logits,
                pipeline.token_history(),
                &first_opts,
                None,
                None,
            )
            .map_err(|e| e.to_string())?;
        if self.is_stop_token(first_tok, eos_id) {
            return Ok(String::new());
        }
        let first_piece = self.decode(&[first_tok])?;
        if !callback(&first_piece, first_tok)? || budget == 1 {
            return Ok(first_piece);
        }

        let step_opts = base_options.for_step(false, first_token_greedy);
        let pure_greedy = is_unpenalized_greedy(&step_opts);
        let mut full_history = prompt_tokens;
        full_history.push(first_tok);
        let mut output = first_piece;
        let mut emitted = 1usize;
        let mut last_token = first_tok;

        while emitted < budget {
            let max_k = max_draft_tokens.min(budget.saturating_sub(emitted));
            let draft_tokens = drafter(&full_history, max_k);
            let verify = if pure_greedy {
                pipeline
                    .verify_speculative_draft_batch(last_token, &draft_tokens, &mut logits)
                    .map_err(|e| e.to_string())?
            } else {
                pipeline
                    .verify_speculative_draft_batch_with_options(
                        last_token,
                        &draft_tokens,
                        &step_opts,
                        &mut workspace,
                        &mut logits,
                    )
                    .map_err(|e| e.to_string())?
            };
            for &tok in &verify.accepted_tokens {
                if self.is_stop_token(tok, eos_id) {
                    return Ok(output);
                }
                let piece = self.decode(&[tok])?;
                output.push_str(&piece);
                full_history.push(tok);
                last_token = tok;
                emitted = emitted.saturating_add(1);
                if !callback(&piece, tok)? || emitted >= budget {
                    return Ok(output);
                }
            }
        }
        drop(workspace);
        drop(pipeline);
        Ok(output)
    }

    pub(super) fn generate_stream_hybrid_speculative(
        &self,
        spec: HybridStreamSpec<'_>,
        base_options: &SamplingOptions,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let prompt_tokens = self.encode(spec.prompt, true)?;
        if prompt_tokens.is_empty() {
            return Err(MSG_LAYER_RANGE_EMPTY_PROMPT.to_owned());
        }
        let eos_id = self.engine.eos_token_id().map_err(|e| e.to_string())?;
        let first_token_greedy = self.engine.first_token_greedy();
        let mut pipeline = self
            .pipeline
            .lock()
            .map_err(|e| format!("{MSG_LAYER_RANGE_PIPELINE_POISONED}: {e}"))?;
        pipeline.set_mtp_enabled(spec.use_mtp);
        let chunk_tokens = self.effective_chunk_tokens(&pipeline)?;
        let remote_stages = pipeline.remote_stage_count();
        let adaptive_on = self.is_adaptive_draft_depth_enabled();
        let mut ctrl = self
            .adaptive_ctrl
            .lock()
            .map_err(|e| format!("adaptive draft controller lock is poisoned: {e}"))?;
        ctrl.reset_for_stream(remote_stages);
        let mut workspace = self
            .workspace
            .lock()
            .map_err(|e| format!("sampling workspace lock is poisoned: {e}"))?;

        pipeline.begin_sequence();
        let mut logits = vec![0.0_f32; self.engine.model.config.vocab_size];
        pipeline
            .forward_prefill_pipelined(&prompt_tokens, chunk_tokens, &mut logits)
            .map_err(|e| e.to_string())?;
        if spec.budget == 0 {
            return Ok(String::new());
        }

        let first_opts = base_options.for_step(true, first_token_greedy);
        let first_tok = workspace
            .sample_token_step(
                &mut logits,
                pipeline.token_history(),
                &first_opts,
                None,
                None,
            )
            .map_err(|e| e.to_string())?;
        pipeline.observe_mtp_verified_token(first_tok);
        if self.is_stop_token(first_tok, eos_id) {
            return Ok(String::new());
        }
        let first_piece = self.decode(&[first_tok])?;
        self.mtp_stats
            .emitted_tokens
            .fetch_add(1, Ordering::Relaxed);
        if !callback(&first_piece, first_tok)? || spec.budget == 1 {
            return Ok(first_piece);
        }

        let step_opts = base_options.for_step(false, first_token_greedy);
        let pure_greedy = is_unpenalized_greedy(&step_opts);
        let lookup_cfg = spec.use_lookup.then_some(&self.prompt_lookup_config);
        let overlap_mode = self.lap_overlap_mode();
        let mut full_history = prompt_tokens;
        full_history.push(first_tok);
        let mut cursor = DecodeStreamCursor {
            eos_id,
            budget: spec.budget,
            emitted: 1,
            last_token: first_tok,
            full_history,
            output: first_piece,
        };
        let mut last_lookup_full_accept = false;

        while cursor.emitted < cursor.budget {
            let remaining = cursor.budget.saturating_sub(cursor.emitted);
            let target_k = if adaptive_on {
                ctrl.select_depth()
            } else {
                spec.fixed_k
            };
            let max_w0_k = target_k.min(remaining.saturating_sub(1));
            let want_overlap =
                overlap_mode.should_overlap(remote_stages, ctrl.network_share(), ctrl.alpha());
            let rem_after_w0 = remaining.saturating_sub(max_w0_k.saturating_add(1));
            let max_w1_k = if want_overlap && max_w0_k > 0 && rem_after_w0 > 0 {
                target_k.min(rem_after_w0)
            } else {
                0
            };
            let planned = plan_hybrid_draft_windows(
                &mut pipeline,
                DraftPlanArgs {
                    full_history: &cursor.full_history,
                    last_token: cursor.last_token,
                    max_w0_k,
                    max_w1_k,
                    lookup_cfg,
                    last_lookup_full_accept,
                },
            )?;
            if !planned.w0.is_empty() {
                self.mtp_stats.record_depth(planned.w0.len());
            }

            let step_t0 = Instant::now();
            self.mtp_stats.verify_steps.fetch_add(1, Ordering::Relaxed);
            let stop_check = |tok: u32| self.is_stop_token(tok, cursor.eos_id);

            let (emitted_batch, full_lookup_hit) = if planned.w1.is_empty() {
                let verify = if pure_greedy {
                    pipeline
                        .verify_speculative_draft_batch(cursor.last_token, &planned.w0, &mut logits)
                        .map_err(|e| e.to_string())?
                } else {
                    pipeline
                        .verify_speculative_draft_batch_with_options(
                            cursor.last_token,
                            &planned.w0,
                            &step_opts,
                            &mut workspace,
                            &mut logits,
                        )
                        .map_err(|e| e.to_string())?
                };
                let step_ms = step_t0.elapsed().as_secs_f32() * 1000.0;
                let hop_timing = pipeline.latest_network_share();
                self.mtp_stats.record_window(
                    planned.w0_source,
                    planned.w0.len(),
                    verify.draft_accepted_count,
                );
                ctrl.observe_step(
                    verify.draft_accepted_count,
                    planned.w0.len(),
                    step_ms,
                    hop_timing,
                );
                let streak = planned.w0_source == DraftSource::PromptLookup
                    && !planned.w0.is_empty()
                    && verify.draft_accepted_count == planned.w0.len();
                (verify.accepted_tokens, streak)
            } else {
                self.mtp_stats
                    .overlap_launched
                    .fetch_add(1, Ordering::Relaxed);
                let sampling_arg = (!pure_greedy).then_some((&step_opts, &mut *workspace));
                let out = run_overlapped_verify_step(
                    &mut pipeline,
                    cursor.last_token,
                    &planned,
                    sampling_arg,
                    &stop_check,
                    &mut logits,
                )?;
                let step_ms = step_t0.elapsed().as_secs_f32() * 1000.0;
                let hop_timing = pipeline.latest_network_share();
                self.mtp_stats.record_window(
                    planned.w0_source,
                    planned.w0.len(),
                    out.first.draft_accepted_count,
                );
                let hit_second = if out.overlap_hit { out.second } else { None };
                if let Some(second) = hit_second {
                    self.mtp_stats.overlap_hits.fetch_add(1, Ordering::Relaxed);
                    let w1_acc = second.draft_accepted_count.saturating_add(1);
                    self.mtp_stats
                        .record_window(planned.w1_source, planned.w1.len(), w1_acc);
                    let total_prop = planned.w0.len().saturating_add(planned.w1.len());
                    let total_acc = out.first.draft_accepted_count.saturating_add(w1_acc);
                    ctrl.observe_step(total_acc, total_prop, step_ms, hop_timing);
                    let streak =
                        planned.w0_source == DraftSource::PromptLookup && total_acc == total_prop;
                    let joined: Vec<u32> = out
                        .first
                        .accepted_tokens
                        .into_iter()
                        .chain(second.accepted_tokens)
                        .collect();
                    (joined, streak)
                } else {
                    self.mtp_stats
                        .overlap_cancels
                        .fetch_add(1, Ordering::Relaxed);
                    ctrl.observe_step(
                        out.first.draft_accepted_count,
                        planned.w0.len(),
                        step_ms,
                        hop_timing,
                    );
                    let streak = planned.w0_source == DraftSource::PromptLookup
                        && out.first.draft_accepted_count == planned.w0.len();
                    (out.first.accepted_tokens, streak)
                }
            };

            last_lookup_full_accept = full_lookup_hit;
            if !self.append_verified_tokens(&emitted_batch, &mut cursor, callback)? {
                return Ok(cursor.output);
            }
        }
        drop(workspace);
        drop(ctrl);
        drop(pipeline);
        Ok(cursor.output)
    }

    fn append_verified_tokens(
        &self,
        tokens: &[u32],
        cursor: &mut DecodeStreamCursor,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<bool, String> {
        for &tok in tokens {
            if self.is_stop_token(tok, cursor.eos_id) {
                return Ok(false);
            }
            let piece = self.decode(&[tok])?;
            cursor.output.push_str(&piece);
            cursor.full_history.push(tok);
            cursor.last_token = tok;
            cursor.emitted = cursor.emitted.saturating_add(1);
            self.mtp_stats
                .emitted_tokens
                .fetch_add(1, Ordering::Relaxed);
            if !callback(&piece, tok)? || cursor.emitted >= cursor.budget {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_mode_activation_predicates_match_thresholds() {
        assert!(!SpeculativeLapOverlapMode::Off.should_overlap(8, 0.9, 0.95));
        assert!(!SpeculativeLapOverlapMode::ForceOn.should_overlap(0, 0.9, 0.95));
        assert!(SpeculativeLapOverlapMode::ForceOn.should_overlap(1, 0.05, 0.10));

        assert!(!SpeculativeLapOverlapMode::Auto.should_overlap(1, 0.80, 0.90));
        assert!(!SpeculativeLapOverlapMode::Auto.should_overlap(3, 0.35, 0.90));
        assert!(!SpeculativeLapOverlapMode::Auto.should_overlap(3, 0.60, 0.65));
        assert!(SpeculativeLapOverlapMode::Auto.should_overlap(2, 0.40, 0.70));
    }
}
