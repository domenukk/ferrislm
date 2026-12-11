//! Sidecar `MTP`, suffix prompt-lookup speculative drafting, verified slice commitment, and
//! UTF-8 token emission helpers for [`super::StrataPipelineBackend`].

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicU64, Ordering};

use flm_common::{Error, Result, sampling::SamplingOptions};
use flm_config::placement::PlacementConfig;
use flm_engine::{
    device::{MAX_STANDBY_REPLAY_ATTEMPTS, is_standby_replay_required},
    sampling::SamplingWorkspace,
    speculative::{PromptLookupConfig, STRONG_PROMPT_LOOKUP_MIN_NGRAM, lookup_prompt_continuation},
};
use flm_model::strata::{
    StrataModel, StrataMtpState, StrataSessionState, StrataTokenizer, THINK_CLOSE_TAG,
    THINK_OPEN_TAG,
    forward::StrataShardBatchPacket,
    mtp::{MtpConfidenceConfig, MtpDraftRequest},
    storage::StreamStagingBuffers,
};
use flm_tokenizer::Utf8StreamDecoder;

use super::StrataPipelineBackend;

/// Default speculative draft token budget (`K = 3`) for [`StrataPipelineBackend`].
pub(super) const DEFAULT_STRATA_SPECULATIVE_DRAFT_TOKENS: usize = 3;
/// Minimum matched suffix n-gram length required before prompt-lookup preempts a ready native
/// `StrataMtpHead` on a cold (non-streak) round, avoiding short `0/2` false-positive rounds.
pub(super) const STRATA_MTP_PROMPT_LOOKUP_MIN_NGRAM: usize = 6;

/// Cumulative sidecar `MTP` (`qwen4exp`) and suffix prompt-lookup telemetry on
/// [`StrataPipelineBackend`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StrataSpeculativeStats {
    /// Number of batched shard verification passes executed during decode.
    pub verify_steps: u64,
    /// Speculative draft tokens proposed by the `qwen4exp` `StrataMtpHead` sidecar/block.
    pub mtp_drafts_proposed: u64,
    /// Speculative `MTP` draft tokens accepted by trunk verification.
    pub mtp_drafts_accepted: u64,
    /// Speculative draft tokens proposed by zero-cost suffix prompt-lookup.
    pub lookup_drafts_proposed: u64,
    /// Speculative suffix prompt-lookup draft tokens accepted by trunk verification.
    pub lookup_drafts_accepted: u64,
    /// Total generated tokens emitted to the caller (including first post-prefill token).
    pub emitted_tokens: u64,
}

#[derive(Debug, Default)]
pub(super) struct AtomicStrataSpeculativeStats {
    pub(super) verify_steps: AtomicU64,
    pub(super) mtp_drafts_proposed: AtomicU64,
    pub(super) mtp_drafts_accepted: AtomicU64,
    pub(super) lookup_drafts_proposed: AtomicU64,
    pub(super) lookup_drafts_accepted: AtomicU64,
    pub(super) emitted_tokens: AtomicU64,
}

impl AtomicStrataSpeculativeStats {
    pub(super) fn snapshot(&self) -> StrataSpeculativeStats {
        StrataSpeculativeStats {
            verify_steps: self.verify_steps.load(Ordering::Relaxed),
            mtp_drafts_proposed: self.mtp_drafts_proposed.load(Ordering::Relaxed),
            mtp_drafts_accepted: self.mtp_drafts_accepted.load(Ordering::Relaxed),
            lookup_drafts_proposed: self.lookup_drafts_proposed.load(Ordering::Relaxed),
            lookup_drafts_accepted: self.lookup_drafts_accepted.load(Ordering::Relaxed),
            emitted_tokens: self.emitted_tokens.load(Ordering::Relaxed),
        }
    }

    pub(super) fn reset(&self) {
        self.verify_steps.store(0, Ordering::Relaxed);
        self.mtp_drafts_proposed.store(0, Ordering::Relaxed);
        self.mtp_drafts_accepted.store(0, Ordering::Relaxed);
        self.lookup_drafts_proposed.store(0, Ordering::Relaxed);
        self.lookup_drafts_accepted.store(0, Ordering::Relaxed);
        self.emitted_tokens.store(0, Ordering::Relaxed);
    }

    pub(super) fn record_round(&self, from_lookup: bool, proposed: usize, accepted: usize) {
        self.verify_steps.fetch_add(1, Ordering::Relaxed);
        if proposed == 0 {
            return;
        }
        if from_lookup {
            self.lookup_drafts_proposed
                .fetch_add(proposed as u64, Ordering::Relaxed);
            self.lookup_drafts_accepted
                .fetch_add(accepted as u64, Ordering::Relaxed);
        } else {
            self.mtp_drafts_proposed
                .fetch_add(proposed as u64, Ordering::Relaxed);
            self.mtp_drafts_accepted
                .fetch_add(accepted as u64, Ordering::Relaxed);
        }
    }
}

pub(super) struct StrataDecodeLoopState {
    pub(super) last_tok: u32,
    pub(super) last_lookup_full: bool,
    pub(super) ple_prev_steps: Vec<Vec<i32>>,
    pub(super) batch_logits: Vec<f32>,
    pub(super) draft_us: u64,
    pub(super) ring_us: u64,
    pub(super) lm_head_us: u64,
    pub(super) commit_us: u64,
    pub(super) conf_early_stops: u64,
}

const MICROS_PER_SECOND: u64 = 1_000_000;

fn elapsed_us_saturating(start: std::time::Instant) -> u64 {
    let elapsed = start.elapsed();
    elapsed
        .as_secs()
        .saturating_mul(MICROS_PER_SECOND)
        .saturating_add(u64::from(elapsed.subsec_micros()))
}

pub(super) struct StrataDraftArgs<'a> {
    pub(super) model: &'a StrataModel,
    pub(super) staging: &'a mut StreamStagingBuffers,
    pub(super) mtp_state: Option<&'a mut StrataMtpState>,
    pub(super) last_residual_hc: &'a [f32],
    pub(super) history: &'a [u32],
    pub(super) max_k: usize,
    pub(super) lookup_cfg: &'a PromptLookupConfig,
    pub(super) last_lookup_full_accept: bool,
}

pub(super) struct StrataCommitArgs<'a> {
    pub(super) model: &'a StrataModel,
    pub(super) staging: &'a mut StreamStagingBuffers,
    pub(super) mtp_state: Option<&'a mut StrataMtpState>,
    pub(super) last_residual_hc: &'a mut Vec<f32>,
    pub(super) start_pos: usize,
    pub(super) tokens: &'a [u32],
    pub(super) residual_hc: &'a [f32],
}

pub(super) struct StrataEmitCtx<'a> {
    pub(super) tokenizer: &'a StrataTokenizer,
    pub(super) think_ids: (Option<u32>, Option<u32>),
    pub(super) in_thinking: bool,
    pub(super) utf8_dec: Utf8StreamDecoder,
    pub(super) piece_buf: String,
    pub(super) raw_output: String,
    pub(super) history: Vec<u32>,
    pub(super) emitted: usize,
    pub(super) budget: usize,
}

impl StrataEmitCtx<'_> {
    pub(super) fn emit(
        &mut self,
        tok: u32,
        stats: &AtomicStrataSpeculativeStats,
        callback: &mut dyn FnMut(&str, u32) -> std::result::Result<bool, String>,
    ) -> std::result::Result<bool, String> {
        if self.tokenizer.is_stop_token(tok) {
            return Ok(false);
        }
        self.history.push(tok);
        self.emitted = self.emitted.saturating_add(1);
        stats.emitted_tokens.fetch_add(1, Ordering::Relaxed);
        if Some(tok) == self.think_ids.0 || Some(tok) == self.think_ids.1 {
            let opening = Some(tok) == self.think_ids.0;
            self.piece_buf.clear();
            self.utf8_dec.finish_into(&mut self.piece_buf);
            if !self.piece_buf.is_empty() {
                self.raw_output.push_str(&self.piece_buf);
                if !callback(&self.piece_buf, tok)? {
                    return Ok(false);
                }
            }
            self.utf8_dec = Utf8StreamDecoder::new();
            let tags = if opening && !self.in_thinking {
                self.in_thinking = true;
                Some((THINK_OPEN_TAG, "<think>\n"))
            } else if !opening && self.in_thinking {
                self.in_thinking = false;
                Some((THINK_CLOSE_TAG, "</think>\n"))
            } else {
                None
            };
            if let Some((raw_t, cb_t)) = tags {
                self.raw_output.push_str(raw_t);
                if !callback(cb_t, tok)? {
                    return Ok(false);
                }
            }
        } else {
            let raw_bytes = self
                .tokenizer
                .inner()
                .decode_bytes(&[tok], false)
                .map_err(|err| err.to_string())?;
            self.piece_buf.clear();
            self.utf8_dec.push_into(&raw_bytes, &mut self.piece_buf);
            if !self.piece_buf.is_empty() {
                self.raw_output.push_str(&self.piece_buf);
                if !callback(&self.piece_buf, tok)? {
                    return Ok(false);
                }
            }
        }
        Ok(self.emitted < self.budget)
    }

    pub(super) fn finish(
        mut self,
        callback: &mut dyn FnMut(&str, u32) -> std::result::Result<bool, String>,
    ) -> std::result::Result<String, String> {
        self.piece_buf.clear();
        self.utf8_dec.finish_into(&mut self.piece_buf);
        if !self.piece_buf.is_empty() {
            self.raw_output.push_str(&self.piece_buf);
            let cont = callback(&self.piece_buf, 0)?;
            tracing::trace!(continued = cont, "flushed trailing Strata UTF-8 bytes");
        }
        Ok(self.raw_output)
    }
}

/// Speculative continuation planned for one decode verify round on [`StrataPipelineBackend`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct StrataDraftPlan {
    pub(super) tokens: Vec<u32>,
    pub(super) from_lookup: bool,
    pub(super) conf_early_stopped: bool,
}

/// Computes the effective `(min_ngram, PromptLookupConfig)` used before preempting a native MTP
/// head with suffix prompt-lookup.
pub(super) fn resolve_strata_prompt_lookup_config(
    lookup_cfg: &PromptLookupConfig,
    has_ready_mtp: bool,
    last_lookup_full_accept: bool,
) -> (usize, PromptLookupConfig) {
    if !has_ready_mtp {
        return (lookup_cfg.min_ngram, *lookup_cfg);
    }
    let base_min = if last_lookup_full_accept {
        STRONG_PROMPT_LOOKUP_MIN_NGRAM
    } else {
        STRONG_PROMPT_LOOKUP_MIN_NGRAM.max(STRATA_MTP_PROMPT_LOOKUP_MIN_NGRAM)
    };
    let min_ngram = if lookup_cfg.min_ngram > 0 {
        base_min.max(lookup_cfg.min_ngram)
    } else {
        base_min
    };
    if lookup_cfg.min_ngram == 0 || lookup_cfg.max_ngram < lookup_cfg.min_ngram {
        return (min_ngram, *lookup_cfg);
    }
    let effective_max = lookup_cfg
        .max_ngram
        .max(min_ngram)
        .max(STRATA_MTP_PROMPT_LOOKUP_MIN_NGRAM);
    (
        min_ngram,
        PromptLookupConfig {
            max_ngram: effective_max,
            min_ngram,
            ..*lookup_cfg
        },
    )
}

/// Plans speculative draft tokens (`<= max_k`) for [`StrataPipelineBackend`] in zero network hops.
pub(super) fn draft_strata_continuation(args: StrataDraftArgs<'_>) -> Result<StrataDraftPlan> {
    let StrataDraftArgs {
        model,
        staging,
        mtp_state,
        last_residual_hc,
        history,
        max_k,
        lookup_cfg,
        last_lookup_full_accept,
    } = args;
    if max_k == 0 {
        return Ok(StrataDraftPlan {
            tokens: Vec::new(),
            from_lookup: false,
            conf_early_stopped: false,
        });
    }
    let mtp_head = model.mtp_head();
    let has_ready_mtp = mtp_head.is_some()
        && mtp_state.is_some()
        && last_residual_hc.len() == model.geometry().hc_dim();
    let (min_ngram, effective_lookup_cfg) =
        resolve_strata_prompt_lookup_config(lookup_cfg, has_ready_mtp, last_lookup_full_accept);
    let hit = lookup_prompt_continuation(
        history,
        max_k,
        &effective_lookup_cfg,
        last_lookup_full_accept,
    );
    if hit.matched_ngram_len >= min_ngram && !hit.tokens.is_empty() {
        return Ok(StrataDraftPlan {
            tokens: hit.tokens,
            from_lookup: true,
            conf_early_stopped: false,
        });
    }
    let (Some(head), Some(st), Some(&last_tok)) = (mtp_head, mtp_state, history.last()) else {
        return Ok(StrataDraftPlan {
            tokens: Vec::new(),
            from_lookup: false,
            conf_early_stopped: false,
        });
    };
    if last_residual_hc.len() != model.geometry().hc_dim() {
        return Ok(StrataDraftPlan {
            tokens: Vec::new(),
            from_lookup: false,
            conf_early_stopped: false,
        });
    }
    let outcome = head.draft_tokens_with_confidence(
        model,
        staging,
        MtpDraftRequest {
            last_token: last_tok,
            prev_trunk_residual_hc: last_residual_hc,
            max_draft_tokens: max_k,
            confidence: MtpConfidenceConfig::ring_gated(),
        },
        st,
    )?;
    Ok(StrataDraftPlan {
        tokens: outcome.tokens,
        from_lookup: false,
        conf_early_stopped: outcome.early_stopped,
    })
}

/// Advances `mtp_state` and `last_residual_hc` across a verified `(tokens, residual_hc)` slice.
pub(super) fn commit_strata_mtp_verified_slice(args: StrataCommitArgs<'_>) -> Result<()> {
    let StrataCommitArgs {
        model,
        staging,
        mtp_state,
        last_residual_hc,
        start_pos,
        tokens,
        residual_hc,
    } = args;
    let hcd = model.geometry().hc_dim();
    if tokens.is_empty() || residual_hc.len() < tokens.len().saturating_mul(hcd) {
        return Ok(());
    }
    if let (Some(head), Some(st)) = (model.mtp_head(), mtp_state) {
        if start_pos == 0 {
            st.reset();
            if let Some(&first_tok) = tokens.first() {
                st.observe_verified_token(first_tok);
            }
            for idx in 0..tokens.len().saturating_sub(1) {
                if let (Some(&next_tok), Some(r_prev)) = (
                    tokens.get(idx + 1),
                    residual_hc.get(idx * hcd..(idx + 1) * hcd),
                ) {
                    head.commit_verified_step(model, staging, next_tok, r_prev, st)?;
                }
            }
        } else {
            if last_residual_hc.len() == hcd
                && let Some(&first_tok) = tokens.first()
            {
                head.commit_verified_step(model, staging, first_tok, last_residual_hc, st)?;
            }
            for idx in 1..tokens.len() {
                if let (Some(&tok), Some(r_prev)) =
                    (tokens.get(idx), residual_hc.get((idx - 1) * hcd..idx * hcd))
                {
                    head.commit_verified_step(model, staging, tok, r_prev, st)?;
                }
            }
        }
    }
    let last_off = (tokens.len() - 1) * hcd;
    if let Some(tail) = residual_hc.get(last_off..last_off + hcd) {
        last_residual_hc.clear();
        last_residual_hc.extend_from_slice(tail);
    }
    Ok(())
}

pub(super) fn step_speculative_with_failover(
    backend: &StrataPipelineBackend,
    runner: &mut StrataSequenceRunner,
    batch: &[u32],
    ple_prev_steps: &mut Vec<Vec<i32>>,
    session_id: Option<&str>,
) -> Result<StrataShardBatchPacket> {
    let model = backend.model_ref();
    let saved_prev = StrataModel::ple_prev_tokens(&runner.head_state).to_vec();
    let run_once = |r: &mut StrataSequenceRunner,
                    prev_out: &mut Vec<Vec<i32>>,
                    force_star: bool| {
        let mut pkt = model.begin_shard_speculative_batch(&mut r.head_state, batch, prev_out)?;
        pkt.start_pos = r.seq_pos;
        backend.dispatch_stages_once(pkt, session_id, force_star)
    };
    match run_once(runner, ple_prev_steps, runner.force_star_after_failover) {
        Ok(pkt) => return Ok(pkt),
        Err(err) if is_standby_replay_required(&err) => {
            tracing::warn!(error = %err, "Replaying Strata prefix for speculative batch failover");
        }
        Err(err) => {
            model.restore_head_ple_prev_tokens(&mut runner.head_state, &saved_prev);
            return Err(err);
        }
    }
    let mut last_err: Option<Error> = None;
    for attempt in 0..MAX_STANDBY_REPLAY_ATTEMPTS {
        let try_star = runner.force_star_after_failover || attempt > 0;
        let replay_res = backend
            .replay_full_sequence_and_step(runner, &[], session_id, try_star)
            .and_then(|_pkt| run_once(runner, ple_prev_steps, try_star));
        match replay_res {
            Ok(pkt) => {
                if try_star {
                    runner.force_star_after_failover = true;
                }
                return Ok(pkt);
            }
            Err(err) if is_standby_replay_required(&err) => last_err = Some(err),
            Err(err) => return Err(err),
        }
    }
    Err(last_err.unwrap_or_else(|| {
        Error::Compute("exhausted Strata speculative failover replay attempts".to_owned())
    }))
}

pub(super) fn find_peer_tls_fp(placement: &PlacementConfig, url: &str) -> Option<String> {
    let target = url.trim().trim_end_matches('/');
    placement
        .peers
        .iter()
        .find(|p| p.url.trim().trim_end_matches('/') == target)
        .and_then(|p| p.tls_cert_fp.clone())
}

#[derive(Debug)]
pub(super) struct StrataSequenceRunner {
    pub(super) head_state: StrataSessionState,
    pub(super) mtp_state: Option<StrataMtpState>,
    pub(super) last_residual_hc: Vec<f32>,
    pub(super) seq_pos: usize,
    pub(super) prefill_tokens: Vec<u32>,
    pub(super) decode_tokens: Vec<u32>,
    pub(super) force_star_after_failover: bool,
}

impl StrataSequenceRunner {
    pub(super) fn reset(&mut self) {
        self.head_state.reset();
        if let Some(ref mut mtp) = self.mtp_state {
            mtp.reset();
        }
        self.last_residual_hc.clear();
        self.seq_pos = 0;
        self.prefill_tokens.clear();
        self.decode_tokens.clear();
    }

    pub(super) const fn total_history_len(&self) -> usize {
        self.prefill_tokens
            .len()
            .saturating_add(self.decode_tokens.len())
    }
}

impl StrataPipelineBackend {
    pub(super) fn run_one_decode_iteration(
        &self,
        env: (&StrataModel, &SamplingOptions, Option<&str>),
        runner: &mut StrataSequenceRunner,
        sampler: &mut SamplingWorkspace,
        emit_ctx: &mut StrataEmitCtx<'_>,
        bufs: (&mut StrataDecodeLoopState, &mut [f32]),
        callback: &mut dyn FnMut(&str, u32) -> std::result::Result<bool, String>,
    ) -> std::result::Result<bool, String> {
        let (model, step_opts, session_id) = env;
        let (loop_st, logits) = bufs;
        let ctx_len = model.fit_plan().context_len;
        let vocab = model.geometry().n_vocab;
        let rem = emit_ctx.budget.saturating_sub(emit_ctx.emitted);
        let max_k = self.speculative_max_k(rem, runner.seq_pos.saturating_add(1), ctx_len);
        let prev_ple_snap = (!model.geometry().ple.layers.is_empty()
            && model.ple_prefetcher().is_some())
        .then(|| StrataModel::ple_prev_tokens(&runner.head_state).to_vec());
        let draft_args = StrataDraftArgs {
            model,
            staging: &mut runner.head_state.staging,
            mtp_state: runner.mtp_state.as_mut(),
            last_residual_hc: &runner.last_residual_hc,
            history: &emit_ctx.history,
            max_k,
            lookup_cfg: &self.lookup_config,
            last_lookup_full_accept: loop_st.last_lookup_full,
        };
        let t_draft = std::time::Instant::now();
        let StrataDraftPlan {
            tokens: drafts,
            from_lookup,
            conf_early_stopped,
        } = if let Some(ref prev_toks) = prev_ple_snap {
            let lead_tok = loop_st.last_tok;
            std::thread::scope(|scope| {
                let pf_handle =
                    scope.spawn(|| model.prefetch_ple_tokens_with_prev(prev_toks, &[lead_tok]));
                let drafted = draft_strata_continuation(draft_args);
                let pf_res = match pf_handle.join() {
                    Ok(res) => res,
                    Err(_panic) => Err(Error::Compute(
                        "Strata PLE decode prefetch panicked".to_owned(),
                    )),
                };
                let warmed = pf_res?;
                tracing::trace!(warmed, "overlapped Strata PLE prefetch with drafting");
                drafted
            })
        } else {
            draft_strata_continuation(draft_args)
        }
        .map_err(|e| e.to_string())?;
        loop_st.draft_us = loop_st
            .draft_us
            .saturating_add(elapsed_us_saturating(t_draft));
        if conf_early_stopped {
            loop_st.conf_early_stops = loop_st.conf_early_stops.saturating_add(1);
        }

        if drafts.is_empty() {
            let start_pos = runner.seq_pos;
            let t_ring = std::time::Instant::now();
            let pkt = self
                .step_with_failover(runner, &[loop_st.last_tok], session_id)
                .map_err(|err| err.to_string())?;
            loop_st.ring_us = loop_st
                .ring_us
                .saturating_add(elapsed_us_saturating(t_ring));
            runner.decode_tokens.push(loop_st.last_tok);
            let t_commit = std::time::Instant::now();
            commit_strata_mtp_verified_slice(StrataCommitArgs {
                model,
                staging: &mut runner.head_state.staging,
                mtp_state: runner.mtp_state.as_mut(),
                last_residual_hc: &mut runner.last_residual_hc,
                start_pos,
                tokens: &[loop_st.last_tok],
                residual_hc: &pkt.residual_hc,
            })
            .map_err(|e| e.to_string())?;
            loop_st.commit_us = loop_st
                .commit_us
                .saturating_add(elapsed_us_saturating(t_commit));
            let t_lm = std::time::Instant::now();
            model
                .finish_shard_batch_lm_head(&mut runner.head_state, &pkt, logits, None)
                .map_err(|err| err.to_string())?;
            loop_st.lm_head_us = loop_st
                .lm_head_us
                .saturating_add(elapsed_us_saturating(t_lm));
            self.spec_stats.record_round(false, 0, 0);
            let next_tok = sampler
                .sample_token_step(logits, &emit_ctx.history, step_opts, None, None)
                .map_err(|err| err.to_string())?;
            if let Some(ref mut mtp) = runner.mtp_state {
                mtp.observe_pending_verified_token(next_tok);
                mtp.prune_snapshots_before(mtp.committed_pos());
            }
            loop_st.last_tok = next_tok;
            loop_st.last_lookup_full = false;
            return emit_ctx.emit(next_tok, &self.spec_stats, callback);
        }

        let mut batch = Vec::with_capacity(drafts.len() + 1);
        batch.push(loop_st.last_tok);
        batch.extend_from_slice(&drafts);
        let start_pos = runner.seq_pos;
        let t_ring = std::time::Instant::now();
        let out_pkt = step_speculative_with_failover(
            self,
            runner,
            &batch,
            &mut loop_st.ple_prev_steps,
            session_id,
        )
        .map_err(|e| e.to_string())?;
        loop_st.ring_us = loop_st
            .ring_us
            .saturating_add(elapsed_us_saturating(t_ring));
        loop_st.batch_logits.resize(batch.len() * vocab, 0.0);
        let t_lm = std::time::Instant::now();
        model
            .finish_shard_batch_lm_head(
                &mut runner.head_state,
                &out_pkt,
                &mut loop_st.batch_logits,
                None,
            )
            .map_err(|e| e.to_string())?;
        loop_st.lm_head_us = loop_st
            .lm_head_us
            .saturating_add(elapsed_us_saturating(t_lm));

        let mut accepted = 0usize;
        let mut keep_going = true;
        let mut extra_sampled_tok: Option<u32> = None;
        for (si, &d_tok) in drafts.iter().enumerate() {
            let row = loop_st
                .batch_logits
                .get_mut(si * vocab..(si + 1) * vocab)
                .ok_or_else(|| "speculative logits slice out of bounds".to_owned())?;
            let tgt = sampler
                .sample_token_step(row, &emit_ctx.history, step_opts, None, None)
                .map_err(|e| e.to_string())?;
            loop_st.last_tok = tgt;
            if tgt == d_tok {
                accepted += 1;
                if !emit_ctx.emit(d_tok, &self.spec_stats, callback)? {
                    keep_going = false;
                    break;
                }
            } else {
                extra_sampled_tok = Some(tgt);
                keep_going = emit_ctx.emit(tgt, &self.spec_stats, callback)?;
                break;
            }
        }
        let full_hit = accepted == drafts.len();
        if full_hit && keep_going {
            let b_row = loop_st
                .batch_logits
                .get_mut(drafts.len() * vocab..batch.len() * vocab)
                .ok_or_else(|| "speculative bonus logits slice out of bounds".to_owned())?;
            let bonus = sampler
                .sample_token_step(b_row, &emit_ctx.history, step_opts, None, None)
                .map_err(|e| e.to_string())?;
            loop_st.last_tok = bonus;
            extra_sampled_tok = Some(bonus);
            keep_going = emit_ctx.emit(bonus, &self.spec_stats, callback)?;
        }
        let committed_len = if full_hit { batch.len() } else { accepted + 1 };
        runner.seq_pos = start_pos + committed_len;
        if let Some(committed_toks) = batch.get(..committed_len) {
            runner.decode_tokens.extend_from_slice(committed_toks);
            let t_commit = std::time::Instant::now();
            commit_strata_mtp_verified_slice(StrataCommitArgs {
                model,
                staging: &mut runner.head_state.staging,
                mtp_state: runner.mtp_state.as_mut(),
                last_residual_hc: &mut runner.last_residual_hc,
                start_pos,
                tokens: committed_toks,
                residual_hc: &out_pkt.residual_hc,
            })
            .map_err(|e| e.to_string())?;
            loop_st.commit_us = loop_st
                .commit_us
                .saturating_add(elapsed_us_saturating(t_commit));
        }
        if let Some(ref mut mtp) = runner.mtp_state {
            if let Some(extra_tok) = extra_sampled_tok {
                mtp.observe_pending_verified_token(extra_tok);
            }
            mtp.prune_snapshots_before(mtp.committed_pos());
        }
        if !full_hit && let Some(saved_prev) = loop_st.ple_prev_steps.get(committed_len - 1) {
            model.restore_head_ple_prev_tokens(&mut runner.head_state, saved_prev);
        }
        self.spec_stats
            .record_round(from_lookup, drafts.len(), accepted);
        loop_st.last_lookup_full = from_lookup && full_hit;
        Ok(keep_going)
    }
}

#[cfg(test)]
mod tests {
    use flm_engine::speculative::{
        PromptLookupConfig, STRONG_PROMPT_LOOKUP_MIN_NGRAM, lookup_prompt_continuation,
    };

    use super::{STRATA_MTP_PROMPT_LOOKUP_MIN_NGRAM, resolve_strata_prompt_lookup_config};

    #[test]
    fn prompt_lookup_guard_blocks_short_false_triggers_when_mtp_ready() {
        let cfg = PromptLookupConfig::default();
        // 3-token repeat (typical factual QA prompt echo like "capital of France") must NOT fire
        // when native MTP is ready and not on an active prompt-lookup streak.
        let short_repeat = [10_u32, 20, 30, 99, 100, 1, 2, 10, 20, 30];
        let (min_n, eff_cfg) = resolve_strata_prompt_lookup_config(&cfg, true, false);
        assert_eq!(
            min_n,
            STRONG_PROMPT_LOOKUP_MIN_NGRAM.max(STRATA_MTP_PROMPT_LOOKUP_MIN_NGRAM)
        );
        let cold_hit = lookup_prompt_continuation(&short_repeat, 3, &eff_cfg, false);
        assert!(
            cold_hit.matched_ngram_len < min_n,
            "3-gram must not preempt ready MTP on cold round: {cold_hit:?}"
        );

        // Once on a proven full-accept streak (`last_lookup_full_accept = true`), 3-gram resumes.
        let (streak_min, streak_cfg) = resolve_strata_prompt_lookup_config(&cfg, true, true);
        assert_eq!(streak_min, STRONG_PROMPT_LOOKUP_MIN_NGRAM);
        let streak_hit = lookup_prompt_continuation(&short_repeat, 3, &streak_cfg, true);
        assert_eq!(streak_hit.matched_ngram_len, 3);
        assert_eq!(streak_hit.tokens, vec![99, 100, 1]);

        // Without ready MTP, default min_ngram (2) remains active.
        let (no_mtp_min, no_mtp_cfg) = resolve_strata_prompt_lookup_config(&cfg, false, false);
        assert_eq!(no_mtp_min, cfg.min_ngram);
        let no_mtp_hit = lookup_prompt_continuation(&short_repeat, 3, &no_mtp_cfg, false);
        assert_eq!(no_mtp_hit.matched_ngram_len, 3);
        assert_eq!(no_mtp_hit.tokens, vec![99, 100, 1]);
    }

    #[test]
    fn prompt_lookup_guard_preserves_genuine_six_gram_code_matches() {
        let cfg = PromptLookupConfig::default();
        let code_repeat = [
            101_u32, 102, 103, 104, 105, 106, 201, 202, 203, 5, 6, 101, 102, 103, 104, 105, 106,
        ];
        let (min_n, eff_cfg) = resolve_strata_prompt_lookup_config(&cfg, true, false);
        let hit = lookup_prompt_continuation(&code_repeat, 3, &eff_cfg, false);
        assert_eq!(hit.matched_ngram_len, STRATA_MTP_PROMPT_LOOKUP_MIN_NGRAM);
        assert!(hit.matched_ngram_len >= min_n);
        assert_eq!(hit.tokens, vec![201, 202, 203]);
    }
}
