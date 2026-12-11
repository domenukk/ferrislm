#![forbid(unsafe_code)]
//! The single host sampler chain entry point (`L164.C.1`) and grammar check/resample (`L164.C.3`).
//!
//! * Every host sampling path runs the transform and truncation stages through
//!   [`flm_common::sampling::LogitSamplerPipeline::apply_chain`], so `min_p`, `typical_p` and
//!   `mirostat_v2` apply on the decode path exactly as on the extended `L137.E.1` path.
//! * A schema constraint follows `llama.cpp`'s sample-check-resample order: the unconstrained chain
//!   draws first and the draw is kept when the grammar accepts it (one automaton check per step).
//!   Otherwise the pre-chain logits are restored, the grammar masks them *before* any truncation
//!   stage, the whole chain runs again and an independent draw selects the token. The grammar never
//!   intersects an already-truncated candidate set.

use std::sync::Mutex;

use flm_common::{
    TokenId,
    sampling::{
        CandidateLogit, ChainExecutionMode, ChainExecutionSummary, SampleOutput,
        SamplingParams as CoreSamplingParams,
    },
};

use super::{
    LogitsProcessor, SamplingOptions, SamplingParams, SamplingWorkspace,
    categorical::draw_categorical_from_indexed, check_fast_gpu_argmax, derive_step_seed,
    resolve_step_seed,
};
use crate::constrained::SchemaConstraint;

/// Stream index mixed into a step seed for the grammar resample draw, keeping it independent of
/// the rejected first draw (re-using the same uniform would bias the resample toward the rejected
/// region of the CDF).
const GRAMMAR_RESAMPLE_STREAM: u64 = 1;

/// Which draw of a step is running.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SamplingPass {
    /// The unconstrained chain and draw.
    Primary,
    /// The grammar-masked chain and draw after the primary token was rejected.
    GrammarResample,
}

impl SamplingPass {
    /// The categorical seed of this pass at token `position`.
    fn seed(self, base_seed: Option<u64>, position: usize) -> u64 {
        let step_seed = resolve_step_seed(base_seed, position);
        match self {
            Self::Primary => step_seed,
            Self::GrammarResample => derive_step_seed(step_seed, GRAMMAR_RESAMPLE_STREAM),
        }
    }
}

/// Stateful pipeline fields a rejected primary pass must not advance.
#[derive(Debug, Clone, Copy)]
struct PipelineStateSnapshot {
    mirostat_mu: f32,
    adaptive_p_ema: f32,
}

/// Whether `value` is a selectable logit (neither NaN nor `-inf`).
fn is_candidate(value: f32) -> bool {
    !value.is_nan() && value > f32::NEG_INFINITY
}

/// Argmax over `logits` without consulting the fast GPU argmax cache.
fn argmax_token(logits: &[f32]) -> flm_common::Result<u32> {
    flm_ops::kernels::sampling::argmax_cpu(logits).map(TokenId::get)
}

/// The constraint when its grammar gates this step (synced, gate active, lazy trigger fired).
fn active_grammar<'c>(
    constraint: Option<&'c SchemaConstraint>,
    history: &[u32],
    core: &CoreSamplingParams,
) -> flm_common::Result<Option<&'c SchemaConstraint>> {
    let Some(constraint) = constraint else {
        return Ok(None);
    };
    constraint.sync_history(history)?;
    Ok((constraint.is_grammar_active() && core.grammar_triggered(history)).then_some(constraint))
}

/// Mask every candidate the grammar refuses to `-inf`.
///
/// # Errors
/// Returns [`flm_common::Error::Config`] when the grammar admits no candidate at this step.
fn mask_disallowed_tokens(
    logits: &mut [f32],
    grammar: &SchemaConstraint,
) -> flm_common::Result<()> {
    let mut any_allowed = false;
    for (idx, logit) in logits.iter_mut().enumerate() {
        if !is_candidate(*logit) {
            continue;
        }
        let token = u32::try_from(idx).map_err(|err| {
            flm_common::Error::InvalidShape(format!("token index overflow in grammar mask: {err}"))
        })?;
        if grammar.is_token_allowed(token) {
            any_allowed = true;
        } else {
            *logit = f32::NEG_INFINITY;
        }
    }
    if any_allowed {
        Ok(())
    } else {
        Err(flm_common::Error::Config(
            "Schema constraint admits no token with a finite logit at this sampling step"
                .to_owned(),
        ))
    }
}

/// Run `logits_processor` over `logits`.
fn run_logits_processor(
    logits_processor: Option<&Mutex<dyn LogitsProcessor>>,
    history: &[u32],
    logits: &mut [f32],
) -> flm_common::Result<()> {
    if let Some(processor) = logits_processor {
        processor
            .lock()
            .map_err(|err| {
                flm_common::Error::Compute(format!("logits processor mutex poisoned: {err}"))
            })?
            .process_logits(history, logits);
    }
    Ok(())
}

/// Sample one token from compact [`CandidateLogit`] survivors using the shared 53-bit
/// inverse-CDF categorical draw, avoiding any scan over the full vocabulary slice.
fn sample_categorical_from_candidates(
    candidates: &[CandidateLogit],
    indexed_vals: &mut Vec<(usize, f32)>,
    seed: Option<u64>,
) -> flm_common::Result<u32> {
    let mut max_val = f32::NEG_INFINITY;
    let mut found_valid = false;
    for cand in candidates {
        let logit = cand.logit;
        if is_candidate(logit) {
            found_valid = true;
            if logit > max_val {
                max_val = logit;
            }
        }
    }
    if !found_valid || max_val <= f32::NEG_INFINITY {
        return Err(flm_common::Error::NanPoisoning(
            "All logits are NaN or -infinity during categorical sampling".to_owned(),
        ));
    }
    indexed_vals.clear();
    let needed = candidates.len().saturating_sub(indexed_vals.capacity());
    if needed > 0 {
        indexed_vals.reserve(needed);
    }
    let mut sum_prob = 0.0_f64;
    for cand in candidates {
        let logit = cand.logit;
        if is_candidate(logit) {
            let prob = (logit - max_val).exp();
            if prob.is_finite() && prob > 0.0 {
                let token_idx = usize::try_from(cand.token_id).map_err(|err| {
                    flm_common::Error::InvalidShape(format!(
                        "token index overflow in compact categorical sampling: {err}"
                    ))
                })?;
                sum_prob += f64::from(prob);
                indexed_vals.push((token_idx, prob));
            }
        }
    }
    draw_categorical_from_indexed(indexed_vals, sum_prob, seed)
}

impl SamplingWorkspace {
    const fn pipeline_state(&self) -> PipelineStateSnapshot {
        PipelineStateSnapshot {
            mirostat_mu: self.pipeline.mirostat_mu,
            adaptive_p_ema: self.pipeline.adaptive_p_ema,
        }
    }

    const fn restore_pipeline_state(&mut self, snapshot: PipelineStateSnapshot) {
        self.pipeline.mirostat_mu = snapshot.mirostat_mu;
        self.pipeline.adaptive_p_ema = snapshot.adaptive_p_ema;
    }

    /// Run the shared chain over `logits` in-place without drawing (`L164.C.1`).
    fn apply_chain(&mut self, logits: &mut [f32], history: &[u32], core: &CoreSamplingParams) {
        let executed_stages = self.pipeline.apply_chain(logits, history, None, core);
        tracing::trace!(executed_stages, "Applied host sampler chain");
    }

    /// Run the shared chain without drawing, retaining post-`TopK` survivors in
    /// [`flm_common::sampling::LogitSamplerPipeline::compact_candidates`] whenever compact top-K
    /// activates.
    fn apply_chain_compact(
        &mut self,
        logits: &mut [f32],
        history: &[u32],
        core: &CoreSamplingParams,
    ) -> ChainExecutionSummary {
        let summary = self
            .pipeline
            .apply_chain_compact(logits, history, None, core);
        tracing::trace!(
            executed_stages = summary.executed_stages,
            mode = ?summary.mode,
            "Applied host sampler chain"
        );
        summary
    }

    /// Sample one token from compact [`CandidateLogit`] survivors using the workspace's reusable
    /// scratch buffer and 53-bit inverse-CDF categorical draw.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::NanPoisoning`] if `candidates` contains no selectable finite
    /// probability mass, or [`flm_common::Error::InvalidShape`] / [`flm_common::Error::Compute`]
    /// if a token index overflows or CDF inversion fails.
    pub fn sample_categorical_candidates(
        &mut self,
        candidates: &[CandidateLogit],
        seed: Option<u64>,
    ) -> flm_common::Result<u32> {
        sample_categorical_from_candidates(candidates, &mut self.indexed_vals, seed)
    }

    /// Draw one token per pass, re-drawing from grammar-masked pre-chain logits when the grammar
    /// rejects the primary token (`L164.C.3`).
    fn sample_with_grammar<T>(
        &mut self,
        logits: &mut [f32],
        grammar: Option<&SchemaConstraint>,
        mut pass: impl FnMut(&mut Self, &mut [f32], SamplingPass) -> flm_common::Result<T>,
        token_of: impl Fn(&T) -> u32,
    ) -> flm_common::Result<T> {
        let Some(grammar) = grammar else {
            return pass(self, logits, SamplingPass::Primary);
        };
        self.ensure_capacity(logits.len());
        self.chain_snapshot.clear();
        self.chain_snapshot.extend_from_slice(logits);
        let state = self.pipeline_state();
        let primary = pass(self, logits, SamplingPass::Primary)?;
        if grammar.is_token_allowed(token_of(&primary)) {
            return Ok(primary);
        }
        logits.copy_from_slice(&self.chain_snapshot);
        self.restore_pipeline_state(state);
        mask_disallowed_tokens(logits, grammar)?;
        pass(self, logits, SamplingPass::GrammarResample)
    }

    /// Apply temperature scaling, top-k truncation, and top-p filtering in-place through the shared
    /// chain; a non-positive or non-finite temperature keeps only the maximal logits.
    pub fn mask_logits(
        &mut self,
        logits: &mut [f32],
        temperature: f32,
        top_k: Option<usize>,
        top_p: Option<f32>,
    ) {
        let core = SamplingOptions {
            temperature,
            top_k,
            top_p,
            greedy: false,
            ..SamplingOptions::greedy()
        }
        .to_sampling_params();
        self.apply_chain(logits, &[], &core);
        if core.is_greedy() {
            super::apply_greedy_cutoff(logits);
        }
    }

    /// Execute one zero-allocation sampling step through the shared chain (`L164.C.1`, `L164.C.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::NanPoisoning`] if all logits are NaN or -infinity, or
    /// [`flm_common::Error::Config`] if an active grammar admits no candidate.
    pub fn sample_token_step(
        &mut self,
        logits: &mut [f32],
        history: &[u32],
        options: &SamplingOptions,
        schema_constraint: Option<&SchemaConstraint>,
        logits_processor: Option<&Mutex<dyn LogitsProcessor>>,
    ) -> flm_common::Result<u32> {
        if logits.is_empty() {
            return Err(flm_common::Error::InvalidShape(
                "Logits slice is empty".to_owned(),
            ));
        }
        let core = options.to_sampling_params();

        if schema_constraint.is_none()
            && logits_processor.is_none()
            && let Some(fast_tok) = check_fast_gpu_argmax(logits)
        {
            return Ok(fast_tok);
        }
        if !logits.iter().copied().any(is_candidate) {
            return Err(flm_common::Error::NanPoisoning(
                "All logits are NaN or -infinity before sampling step".to_owned(),
            ));
        }
        run_logits_processor(logits_processor, history, logits)?;
        let grammar = active_grammar(schema_constraint, history, &core)?;
        let draw = |ws: &mut Self, logits: &mut [f32], pass: SamplingPass| {
            let summary = ws.apply_chain_compact(logits, history, &core);
            if core.is_greedy() {
                argmax_token(logits)
            } else {
                let step_seed = Some(pass.seed(options.seed, history.len()));
                match summary.mode {
                    ChainExecutionMode::CompactCandidates => sample_categorical_from_candidates(
                        ws.pipeline.compact_candidates(),
                        &mut ws.indexed_vals,
                        step_seed,
                    ),
                    ChainExecutionMode::FullVocab => ws.sample_categorical(logits, step_seed),
                }
            }
        };
        self.sample_with_grammar(logits, grammar, draw, |&token| token)
    }

    /// Execute the full 15-stage `llama.cpp` sampler chain and record logprobs (`L137.E.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if all logits are NaN or -infinity, or if an active grammar
    /// admits no candidate.
    pub fn sample_token_with_output(
        &mut self,
        logits: &mut [f32],
        history: &[u32],
        params: &SamplingParams,
    ) -> flm_common::Result<SampleOutput> {
        if logits.is_empty() {
            return Err(flm_common::Error::InvalidShape(
                "Logits slice is empty".to_owned(),
            ));
        }
        let mut core = params.to_core_params();
        let base_seed = core.seed;
        run_logits_processor(params.logits_processor.as_deref(), history, logits)?;
        let grammar = active_grammar(params.schema_constraint.as_ref(), history, &core)?;
        let draw = |ws: &mut Self, logits: &mut [f32], pass: SamplingPass| {
            ws.pipeline.set_seed(pass.seed(base_seed, history.len()));
            core.seed = None;
            ws.pipeline.sample_with_output(logits, history, None, &core)
        };
        let mut out = self.sample_with_grammar(logits, grammar, draw, |out: &SampleOutput| {
            out.token_id.get()
        })?;
        self.device_token_state.advance(out.token_id.get());
        if let Some(lp) = out.logprob {
            self.device_token_state
                .record_logprobs(lp, &out.top_logprobs);
            out.top_logprobs = self.device_token_state.top_logprobs();
        }
        self.last_output = Some(out.clone());
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use fast_rands::{Rand, RomuDuoJrRand};
    use flm_common::sampling::MirostatV2Config;

    use super::*;

    const ENGINE_COMPACT_VOCAB: usize = 1_024;
    const ENGINE_LARGE_VOCAB: usize = 152_064;
    const ENGINE_LOGIT_SEED: u64 = 0xE661_0001_2026;
    const ENGINE_SEED_STEP: u64 = 0x0001_0007;

    fn seeded_engine_logits(seed: u64, len: usize) -> Vec<f32> {
        let mut rng = RomuDuoJrRand::with_seed(seed);
        let mut out = Vec::with_capacity(len);
        for idx in 0..len {
            let raw = u16::try_from(rng.next() & 0x3FFF).expect("14-bit value fits u16");
            let base = f32::from(raw) * (1.0_f32 / 1_024.0_f32) - 8.0_f32;
            let spiked = if idx % 73 == 0 { base + 4.0_f32 } else { base };
            out.push(spiked);
        }
        out
    }

    fn full_vocab_reference_step(
        ws: &mut SamplingWorkspace,
        logits: &mut [f32],
        history: &[u32],
        options: &SamplingOptions,
    ) -> flm_common::Result<u32> {
        let core = options.to_sampling_params();
        ws.apply_chain(logits, history, &core);
        if core.is_greedy() {
            argmax_token(logits)
        } else {
            let step_seed = resolve_step_seed(options.seed, history.len());
            ws.sample_categorical(logits, Some(step_seed))
        }
    }

    #[test]
    fn test_sample_token_with_output_advances_rng_seed_across_steps() {
        let mut ws = SamplingWorkspace::new(4);
        let params = SamplingParams {
            temperature: 1.0,
            seed: Some(42),
            greedy: false,
            ..SamplingParams::default()
        };
        let mut tokens = Vec::new();
        let mut history = Vec::new();
        for _ in 0..16 {
            let mut logits = [1.0_f32, 1.0, 1.0, 1.0];
            let out = ws
                .sample_token_with_output(&mut logits, &history, &params)
                .expect("sample_token_with_output");
            tokens.push(out.token_id.get());
            history.push(out.token_id.get());
        }
        let first = tokens[0];
        assert!(
            tokens.iter().any(|&t| t != first),
            "uniform logits with fixed base seed must advance RNG across history positions, got {tokens:?}"
        );
    }

    #[test]
    fn test_multi_session_fast_gpu_argmax_preserves_independent_slots() {
        let mut logits_a = vec![f32::NEG_INFINITY; 8];
        let mut logits_b = vec![f32::NEG_INFINITY; 8];
        let mut logits_c = vec![f32::NEG_INFINITY; 8];
        logits_a[2] = 1.0;
        logits_b[5] = 1.0;
        logits_c[7] = 1.0;

        crate::sampling::record_fast_gpu_argmax(
            logits_a.as_ptr() as usize,
            logits_a.len(),
            2,
            1.0_f32.to_bits(),
        );
        crate::sampling::record_fast_gpu_argmax(
            logits_b.as_ptr() as usize,
            logits_b.len(),
            5,
            1.0_f32.to_bits(),
        );
        crate::sampling::record_fast_gpu_argmax(
            logits_c.as_ptr() as usize,
            logits_c.len(),
            7,
            1.0_f32.to_bits(),
        );

        assert_eq!(check_fast_gpu_argmax(&logits_a), Some(2));
        assert_eq!(check_fast_gpu_argmax(&logits_b), Some(5));
        assert_eq!(check_fast_gpu_argmax(&logits_c), Some(7));

        crate::sampling::invalidate_fast_gpu_argmax_for_ptr(logits_b.as_ptr() as usize);
        assert_eq!(check_fast_gpu_argmax(&logits_a), Some(2));
        assert_eq!(check_fast_gpu_argmax(&logits_b), None);
        assert_eq!(check_fast_gpu_argmax(&logits_c), Some(7));
    }

    #[test]
    fn test_compact_top_k_sample_token_step_matches_full_vocab_reference() {
        let base_logits = seeded_engine_logits(ENGINE_LOGIT_SEED, ENGINE_COMPACT_VOCAB);
        let history = [0_u32, 73, 146, 73, 292];

        let option_cases = [
            SamplingOptions {
                temperature: 0.7,
                top_k: Some(40),
                top_p: Some(0.9),
                min_p: Some(0.05),
                repetition_penalty: Some(1.15),
                greedy: false,
                ..SamplingOptions::default()
            },
            SamplingOptions {
                temperature: 1.25,
                top_k: Some(128),
                top_p: Some(0.95),
                typical_p: Some(0.85),
                min_p: Some(0.02),
                greedy: false,
                ..SamplingOptions::default()
            },
            SamplingOptions {
                temperature: 0.85,
                top_k: Some(32),
                top_p: Some(0.92),
                mirostat_v2: Some(MirostatV2Config { tau: 4.5, eta: 0.1 }),
                greedy: false,
                ..SamplingOptions::default()
            },
            SamplingOptions {
                temperature: 0.5,
                top_k: Some(1),
                top_p: Some(0.9),
                min_p: Some(0.1),
                greedy: false,
                ..SamplingOptions::default()
            },
        ];

        for (case_idx, base_opts) in option_cases.iter().enumerate() {
            let mut ws_compact = SamplingWorkspace::new(ENGINE_COMPACT_VOCAB);
            let mut ws_ref = SamplingWorkspace::new(ENGINE_COMPACT_VOCAB);

            for draw_idx in 0..12_u64 {
                let opts = SamplingOptions {
                    seed: Some(0xFACE_0000 + draw_idx.wrapping_mul(ENGINE_SEED_STEP)),
                    ..*base_opts
                };
                let mut compact_logits = base_logits.clone();
                let mut ref_logits = base_logits.clone();

                let compact_tok = ws_compact
                    .sample_token_step(&mut compact_logits, &history, &opts, None, None)
                    .expect("compact sample_token_step must succeed");
                let ref_tok =
                    full_vocab_reference_step(&mut ws_ref, &mut ref_logits, &history, &opts)
                        .expect("reference step must succeed");

                assert_eq!(
                    compact_tok, ref_tok,
                    "compact vs full-vocab token mismatch on case={case_idx} draw={draw_idx}"
                );
                let top_k = opts.top_k.expect("fixture defines top_k");
                assert!(
                    !ws_compact.pipeline.compact_candidates().is_empty()
                        && ws_compact.pipeline.compact_candidates().len() <= top_k,
                    "compact_candidates must be populated and bounded by top_k={top_k}"
                );
                assert!(
                    ws_compact
                        .pipeline
                        .compact_candidates()
                        .windows(2)
                        .all(|pair| pair[0].token_id < pair[1].token_id),
                    "compact_candidates must stay strictly sorted by ascending token_id"
                );
                assert_eq!(
                    ws_compact.pipeline.mirostat_mu.to_bits(),
                    ws_ref.pipeline.mirostat_mu.to_bits(),
                    "mirostat_mu diverged on case={case_idx} draw={draw_idx}"
                );
            }
        }
    }

    #[test]
    fn test_compact_top_k_chain_edge_cases_match_full_vocab_reference() {
        struct ChainEdgeFixture {
            name: &'static str,
            logits: Vec<f32>,
            options: SamplingOptions,
        }

        let base_small = seeded_engine_logits(ENGINE_LOGIT_SEED ^ 0xAA, 32);
        let fixtures = [
            ChainEdgeFixture {
                name: "greedy_temp_zero_ignores_top_k",
                logits: base_small.clone(),
                options: SamplingOptions {
                    temperature: 0.0,
                    top_k: Some(8),
                    top_p: Some(0.9),
                    seed: Some(11),
                    greedy: false,
                    ..SamplingOptions::default()
                },
            },
            ChainEdgeFixture {
                name: "top_k_none",
                logits: base_small.clone(),
                options: SamplingOptions {
                    temperature: 0.8,
                    top_k: None,
                    top_p: Some(0.9),
                    min_p: Some(0.05),
                    seed: Some(12),
                    greedy: false,
                    ..SamplingOptions::default()
                },
            },
            ChainEdgeFixture {
                name: "top_k_zero",
                logits: base_small.clone(),
                options: SamplingOptions {
                    temperature: 0.8,
                    top_k: Some(0),
                    top_p: Some(0.9),
                    seed: Some(13),
                    greedy: false,
                    ..SamplingOptions::default()
                },
            },
            ChainEdgeFixture {
                name: "top_k_ge_vocab",
                logits: base_small,
                options: SamplingOptions {
                    temperature: 0.8,
                    top_k: Some(64),
                    top_p: Some(0.9),
                    seed: Some(14),
                    greedy: false,
                    ..SamplingOptions::default()
                },
            },
            ChainEdgeFixture {
                name: "ties_at_k_threshold",
                logits: vec![1.0, 5.0, 2.0, 2.0, 2.0, 0.5],
                options: SamplingOptions {
                    temperature: 0.9,
                    top_k: Some(2),
                    top_p: Some(0.95),
                    min_p: Some(0.02),
                    seed: Some(15),
                    greedy: false,
                    ..SamplingOptions::default()
                },
            },
            ChainEdgeFixture {
                name: "all_equal_logits",
                logits: vec![1.0_f32; 12],
                options: SamplingOptions {
                    temperature: 1.0,
                    top_k: Some(3),
                    top_p: Some(0.8),
                    seed: Some(16),
                    greedy: false,
                    ..SamplingOptions::default()
                },
            },
            ChainEdgeFixture {
                name: "fewer_than_k_finite_with_nan",
                logits: vec![f32::NEG_INFINITY, 3.0, f32::NAN, 1.5, f32::NEG_INFINITY],
                options: SamplingOptions {
                    temperature: 0.7,
                    top_k: Some(4),
                    top_p: Some(0.95),
                    seed: Some(17),
                    greedy: false,
                    ..SamplingOptions::default()
                },
            },
        ];

        for fixture in &fixtures {
            let mut ws_compact = SamplingWorkspace::new(fixture.logits.len());
            let mut ws_ref = SamplingWorkspace::new(fixture.logits.len());
            let mut compact_logits = fixture.logits.clone();
            let mut ref_logits = fixture.logits.clone();
            let got = ws_compact
                .sample_token_step(&mut compact_logits, &[], &fixture.options, None, None)
                .expect("compact edge fixture succeeds");
            let want =
                full_vocab_reference_step(&mut ws_ref, &mut ref_logits, &[], &fixture.options)
                    .expect("reference edge fixture succeeds");
            assert_eq!(got, want, "edge fixture mismatch: {}", fixture.name);
        }

        // All-NaN / -inf, +inf-poisoned, and empty compact candidate slices return NanPoisoning
        let mut ws_err = SamplingWorkspace::new(4);
        let mut ws_err_ref = SamplingWorkspace::new(4);
        let err_opts = SamplingOptions {
            temperature: 0.7,
            top_k: Some(2),
            seed: Some(21),
            greedy: false,
            ..SamplingOptions::default()
        };
        let mut all_bad = vec![f32::NAN, f32::NEG_INFINITY, f32::NAN, f32::NEG_INFINITY];
        assert!(matches!(
            ws_err.sample_token_step(&mut all_bad, &[], &err_opts, None, None),
            Err(flm_common::Error::NanPoisoning(_))
        ));
        let mut pos_inf_compact = vec![f32::INFINITY, 2.0, 1.0, 0.5];
        let mut pos_inf_ref = pos_inf_compact.clone();
        assert!(matches!(
            ws_err.sample_token_step(&mut pos_inf_compact, &[], &err_opts, None, None),
            Err(flm_common::Error::NanPoisoning(_))
        ));
        assert!(matches!(
            full_vocab_reference_step(&mut ws_err_ref, &mut pos_inf_ref, &[], &err_opts),
            Err(flm_common::Error::NanPoisoning(_))
        ));
        assert!(matches!(
            ws_err.sample_categorical_candidates(&[], Some(21)),
            Err(flm_common::Error::NanPoisoning(_))
        ));
    }

    #[test]
    fn test_compact_top_k_152k_vocab_parity_and_zero_alloc() {
        let large_base = seeded_engine_logits(ENGINE_LOGIT_SEED ^ 0x55, ENGINE_LARGE_VOCAB);
        let mut ws_large = SamplingWorkspace::new(ENGINE_LARGE_VOCAB);
        let mut ws_large_ref = SamplingWorkspace::new(ENGINE_LARGE_VOCAB);
        let large_opts = SamplingOptions {
            temperature: 0.7,
            top_k: Some(50),
            top_p: Some(0.9),
            min_p: Some(0.05),
            seed: Some(900),
            greedy: false,
            ..SamplingOptions::default()
        };

        let mut warm = large_base.clone();
        let warm_tok = ws_large
            .sample_token_step(&mut warm, &[], &large_opts, None, None)
            .expect("warmup large compact sample");
        let mut warm_ref = large_base.clone();
        let warm_ref_tok =
            full_vocab_reference_step(&mut ws_large_ref, &mut warm_ref, &[], &large_opts)
                .expect("warmup large ref sample");
        assert_eq!(warm_tok, warm_ref_tok);

        let cap_seen = ws_large.seen_bitset.capacity();
        let cap_indexed = ws_large.indexed_vals.capacity();
        let cap_snapshot = ws_large.chain_snapshot.capacity();

        for step in 1..4_u64 {
            let step_opts = SamplingOptions {
                seed: Some(900 + step),
                ..large_opts
            };
            let mut compact_logits = large_base.clone();
            let mut ref_logits = large_base.clone();
            let got = ws_large
                .sample_token_step(&mut compact_logits, &[], &step_opts, None, None)
                .expect("large compact sample");
            let want =
                full_vocab_reference_step(&mut ws_large_ref, &mut ref_logits, &[], &step_opts)
                    .expect("large ref sample");
            assert_eq!(got, want, "152K vocab parity mismatch on step={step}");
            assert_eq!(ws_large.seen_bitset.capacity(), cap_seen);
            assert_eq!(ws_large.indexed_vals.capacity(), cap_indexed);
            assert_eq!(ws_large.chain_snapshot.capacity(), cap_snapshot);
        }
    }
}
