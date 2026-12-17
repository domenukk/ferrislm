//! Multi-device placement decode loop and speculative/constrained token streaming for `flm run`.

use std::io::{self, Write};

use flm_agent::{ParserDialect, StreamEvent, StreamingToolParser};
use flm_common::Result;
use flm_tokenizer::{ChatTemplateStyle, chat_template::dialects::harmony};
use serde::Serialize;

use super::{RunArgs, is_run_interrupted, sampling::truncate_stop_sequences};

const CLI_THINK_OPEN: &str = "<think>\n";
const CLI_THINK_CLOSE: &str = "\n</think>\n\n";
const CLI_THINK_CLOSE_TRAILING: &str = "\n</think>";
const MIN_RUN_FORCED_CLOSE_RESERVE_TOKENS: usize = 4;
const THOUGHT_BLOCK_JOIN_SEP: &str = "\n\n";

/// Why a `flm run` decode stream terminated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum RunFinishReason {
    /// Model emitted an end-of-sequence token naturally.
    Stop,
    /// Generation reached `--max-tokens`.
    Length,
    /// Generation matched an active stop sequence.
    StopSequence,
    /// Cooperative Ctrl-C / SIGINT interruption.
    Interrupted,
}

impl RunFinishReason {
    const fn classify(
        interrupted: bool,
        hit_stop_seq: bool,
        generated_count: usize,
        max_tokens: usize,
    ) -> Self {
        if interrupted {
            Self::Interrupted
        } else if hit_stop_seq {
            Self::StopSequence
        } else if max_tokens > 0 && generated_count >= max_tokens {
            Self::Length
        } else {
            Self::Stop
        }
    }
}

/// Separated thinking and visible answer text from a `flm run` decode stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SplitRunThinkingText {
    pub(super) thinking: Option<String>,
    pub(super) text: String,
    pub(super) truncated_in_thinking: bool,
}

/// Final structured result of one `flm run` decode loop.
#[derive(Debug, Clone)]
pub(super) struct RunStreamOutcome {
    pub(super) thinking: Option<String>,
    pub(super) text: String,
    pub(super) truncated_in_thinking: bool,
    pub(super) finish_reason: RunFinishReason,
    pub(super) acceptance_count: u64,
    pub(super) device_hops: usize,
}

fn find_earliest_open_marker(text: &str) -> Option<(usize, &'static flm_engine::ThinkMarkerPair)> {
    flm_engine::THINK_MARKER_PAIRS
        .iter()
        .filter_map(|pair| text.find(pair.open).map(|idx| (idx, pair)))
        .min_by_key(|(idx, _)| *idx)
}

fn split_inline_think_blocks(mut rest: &str, mut thoughts: Vec<String>) -> SplitRunThinkingText {
    let mut visible = String::new();
    let mut truncated_in_thinking = false;
    while let Some((open_idx, pair)) = find_earliest_open_marker(rest) {
        if let Some(before) = rest.get(..open_idx) {
            visible.push_str(before);
        }
        let after_open = rest
            .get(open_idx.saturating_add(pair.open.len())..)
            .unwrap_or("");
        if let Some(close_idx) = after_open.find(pair.close) {
            let block = after_open.get(..close_idx).unwrap_or("").trim();
            if !block.is_empty() {
                thoughts.push(block.to_owned());
            } else if thoughts.is_empty() {
                thoughts.push(String::new());
            }
            rest = after_open
                .get(close_idx.saturating_add(pair.close.len())..)
                .unwrap_or("");
        } else {
            thoughts.push(after_open.trim().to_owned());
            truncated_in_thinking = true;
            rest = "";
            break;
        }
    }
    visible.push_str(rest);
    let thinking = if thoughts.is_empty() {
        None
    } else {
        Some(thoughts.join(THOUGHT_BLOCK_JOIN_SEP))
    };
    SplitRunThinkingText {
        thinking,
        text: visible.trim().to_owned(),
        truncated_in_thinking,
    }
}

/// Splits raw generated output into separate `thinking` and `text` channels, accounting for
/// chat templates that already opened `<think>\n` (or another [`flm_engine::THINK_MARKER_PAIRS`]
/// delimiter) at the tail of the prompt.
#[must_use]
pub(super) fn split_run_thinking_and_text(
    raw_generated: &str,
    opened_think_pair: Option<usize>,
) -> SplitRunThinkingText {
    if let Some(pair_idx) = opened_think_pair
        && let Some(pair) = flm_engine::THINK_MARKER_PAIRS.get(pair_idx)
    {
        if let Some(close_idx) = raw_generated.find(pair.close) {
            let first_thought = raw_generated
                .get(..close_idx)
                .unwrap_or("")
                .trim()
                .to_owned();
            let after_close = raw_generated
                .get(close_idx.saturating_add(pair.close.len())..)
                .unwrap_or("");
            return split_inline_think_blocks(after_close, vec![first_thought]);
        }
        return SplitRunThinkingText {
            thinking: Some(raw_generated.trim().to_owned()),
            text: String::new(),
            truncated_in_thinking: true,
        };
    }
    split_inline_think_blocks(raw_generated, Vec::new())
}

/// Builds a [`flm_engine::ReasoningGovernor`] when `--reasoning-budget <N>` (`N > 0`) is passed.
#[must_use]
pub(super) fn build_run_reasoning_governor(
    args: &RunArgs<'_>,
    tokenizer: &dyn flm_tokenizer::Tokenizer,
    prompt_tokens: &[u32],
    is_harmony: bool,
) -> Option<flm_engine::ReasoningGovernor> {
    if is_harmony || args.no_thinking {
        return None;
    }
    let requested = args.reasoning_budget.filter(|&b| b > 0)?;
    let effective_budget = if requested < args.max_tokens {
        requested
    } else {
        args.max_tokens
            .saturating_sub(MIN_RUN_FORCED_CLOSE_RESERVE_TOKENS)
            .max(1)
    };
    Some(flm_engine::build_reasoning_governor_for_prompt(
        tokenizer,
        prompt_tokens,
        effective_budget,
    ))
}

/// Streaming CLI channel filter for `OpenAI` Harmony (`gpt-oss`) outputs in `flm run`.
///
/// Routes raw model chunks through [`StreamingToolParser`] (`ParserDialect::Harmony`) so zero
/// `<|channel|>`, `<|message|>`, `<|end|>`, `<|start|>`, `<|return|>`, or `<|call|>` tags leak
/// to stdout, rendering `<think>...</think>` only when `show_thinking` is enabled.
#[derive(Debug, Clone)]
pub(super) struct HarmonyRunStreamFilter {
    parser: StreamingToolParser,
    show_thinking: bool,
    in_thinking: bool,
    had_reasoning: bool,
    truncated_in_thinking: bool,
    reasoning: String,
    rendered: String,
    visible: String,
}

impl HarmonyRunStreamFilter {
    /// Creates a new [`HarmonyRunStreamFilter`].
    #[must_use]
    pub(super) fn new(show_thinking: bool) -> Self {
        Self {
            parser: StreamingToolParser::new().with_dialect(ParserDialect::Harmony),
            show_thinking,
            in_thinking: false,
            had_reasoning: false,
            truncated_in_thinking: false,
            reasoning: String::new(),
            rendered: String::new(),
            visible: String::new(),
        }
    }

    /// Feeds one decoded text chunk and returns the display delta ready to write to stdout.
    pub(super) fn push_chunk(&mut self, piece: &str) -> String {
        let events = self.parser.push(piece);
        self.format_events(events)
    }

    /// Flushes any buffered trailing channel text at end-of-stream.
    pub(super) fn finish(&mut self) -> String {
        let events = self.parser.finish();
        let mut out = self.format_events(events);
        if self.in_thinking || (self.had_reasoning && self.visible.trim().is_empty()) {
            self.truncated_in_thinking = true;
        }
        if self.in_thinking {
            out.push_str(CLI_THINK_CLOSE_TRAILING);
            self.rendered.push_str(CLI_THINK_CLOSE_TRAILING);
            self.in_thinking = false;
        }
        out
    }

    /// Returns the clean visible `final` channel text collected so far.
    #[must_use]
    pub(super) fn visible_text(&self) -> &str {
        &self.visible
    }

    /// Returns the collected `analysis` channel reasoning text, if any was emitted.
    #[must_use]
    pub(super) fn reasoning_text(&self) -> Option<String> {
        self.had_reasoning.then(|| self.reasoning.trim().to_owned())
    }

    /// Returns `true` when generation ended while still inside the `analysis` channel.
    #[must_use]
    pub(super) const fn was_truncated_in_thinking(&self) -> bool {
        self.truncated_in_thinking
    }

    /// Returns `true` if the model emitted any `analysis` channel reasoning tokens.
    #[must_use]
    pub(super) const fn had_reasoning(&self) -> bool {
        self.had_reasoning
    }

    fn format_events(&mut self, events: Vec<StreamEvent>) -> String {
        let mut delta = String::new();
        for ev in events {
            match ev {
                StreamEvent::Reasoning(r) => {
                    if !r.is_empty() {
                        self.had_reasoning = true;
                        self.reasoning.push_str(&r);
                        if self.show_thinking {
                            if !self.in_thinking {
                                delta.push_str(CLI_THINK_OPEN);
                                self.rendered.push_str(CLI_THINK_OPEN);
                                self.in_thinking = true;
                            }
                            delta.push_str(&r);
                            self.rendered.push_str(&r);
                        }
                    }
                }
                StreamEvent::Content(c) => {
                    if !c.is_empty() {
                        if self.in_thinking {
                            delta.push_str(CLI_THINK_CLOSE);
                            self.rendered.push_str(CLI_THINK_CLOSE);
                            self.in_thinking = false;
                        }
                        delta.push_str(&c);
                        self.rendered.push_str(&c);
                        self.visible.push_str(&c);
                    }
                }
                StreamEvent::ToolCall(tc) => {
                    if self.in_thinking {
                        delta.push_str(CLI_THINK_CLOSE);
                        self.rendered.push_str(CLI_THINK_CLOSE);
                        self.in_thinking = false;
                    }
                    if let Some(name) = tc.name {
                        let summary = format!("{name}({})", tc.arguments_buffer);
                        delta.push_str(&summary);
                        self.rendered.push_str(&summary);
                        self.visible.push_str(&summary);
                    }
                }
            }
        }
        delta
    }
}

fn build_effective_stop_sequences(
    user_stops: &[String],
    style: Option<ChatTemplateStyle>,
) -> Vec<String> {
    let mut stops = user_stops.to_vec();
    if style == Some(ChatTemplateStyle::Harmony) {
        for marker in [
            harmony::HARMONY_RETURN,
            harmony::HARMONY_ENDOFTEXT,
            harmony::HARMONY_CALL,
        ] {
            if !stops.iter().any(|s| s == marker) {
                stops.push(marker.to_owned());
            }
        }
    }
    stops
}

fn warn_if_harmony_budget_exhausted_in_analysis(
    filter: &HarmonyRunStreamFilter,
    max_tokens: usize,
) {
    if !filter.show_thinking && filter.visible_text().trim().is_empty() && filter.had_reasoning() {
        tracing::warn!(
            max_tokens,
            "Harmony model exhausted --max-tokens inside the analysis channel before emitting a final answer"
        );
        if !crate::output::is_json() {
            crate::out_println!(
                "Note: model was still in its Harmony analysis channel when --max-tokens {max_tokens} was reached; pass a higher --max-tokens or --thinking to view reasoning."
            );
        }
    }
}

fn execute_placement_step_and_log_hops(
    model: &flm_model::Model,
    placement_devices: &[std::sync::Arc<dyn gpu_compute::ComputeDevice>],
    placement_plan: &flm_engine::device::DevicePlacementPlan,
    tok: u32,
    session: &mut flm_engine::SessionState,
    logits: &mut [f32],
) -> Result<usize> {
    let stages = flm_engine::state_machine::drivers::decode_step_with_placement_plan(
        model,
        placement_devices,
        placement_plan,
        tok,
        session,
        logits,
    )?;
    crate::backend::record_placement_stages(&stages);
    let mut hops = 0usize;
    for s in &stages {
        if let flm_engine::state_machine::step::Stage::DeviceHop { from, to, bytes } = s {
            tracing::info!(from, to, bytes, "DeviceHop: layer range boundary transfer");
            crate::out_println!(
                "DeviceHop: transfer from device {from} to device {to} ({bytes} bytes)"
            );
            hops += 1;
        }
    }
    Ok(hops)
}

fn sample_placement_token(
    session: &flm_engine::SessionState,
    logits: &mut [f32],
    greedy: bool,
    sampling_options: &flm_engine::SamplingOptions,
    constraint: Option<&flm_engine::constrained::SchemaConstraint>,
) -> Result<u32> {
    if greedy {
        let (mut best_idx, mut best_val) = (0u32, f32::NEG_INFINITY);
        for (idx, &val) in logits.iter().enumerate() {
            if val > best_val {
                best_val = val;
                best_idx = match u32::try_from(idx).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => u32::MAX,
                };
            }
        }
        Ok(best_idx)
    } else {
        session.sample_token_step_with_workspace(
            logits,
            &session.token_history,
            sampling_options,
            constraint,
            None,
        )
    }
}

fn emit_filtered_chunk(
    harmony_filter: &mut Option<HarmonyRunStreamFilter>,
    piece: &str,
    stdout: &mut io::Stdout,
) -> Result<()> {
    if let Some(filter) = harmony_filter.as_mut() {
        let visible_delta = filter.push_chunk(piece);
        if !visible_delta.is_empty() {
            crate::out_print!("{visible_delta}");
            stdout.flush()?;
        }
    } else {
        crate::out_print!("{piece}");
        stdout.flush()?;
    }
    Ok(())
}

struct FinalizeStreamParams<'a> {
    raw_decoded: String,
    effective_stops: &'a [String],
    opened_think_pair: Option<usize>,
    args: &'a RunArgs<'a>,
    finish_reason: RunFinishReason,
    acceptance_count: u64,
    device_hops: usize,
}

fn finalize_stream_outcome(
    harmony_filter: &mut Option<HarmonyRunStreamFilter>,
    params: FinalizeStreamParams<'_>,
    stdout: &mut io::Stdout,
) -> Result<RunStreamOutcome> {
    if let Some(filter) = harmony_filter.as_mut() {
        let tail_delta = filter.finish();
        if !tail_delta.is_empty() {
            crate::out_print!("{tail_delta}");
            stdout.flush()?;
        }
        warn_if_harmony_budget_exhausted_in_analysis(filter, params.args.max_tokens);
        return Ok(RunStreamOutcome {
            thinking: filter.reasoning_text(),
            text: truncate_stop_sequences(filter.visible_text().to_owned(), params.effective_stops)
                .trim()
                .to_owned(),
            truncated_in_thinking: filter.was_truncated_in_thinking(),
            finish_reason: params.finish_reason,
            acceptance_count: params.acceptance_count,
            device_hops: params.device_hops,
        });
    }
    let truncated = truncate_stop_sequences(params.raw_decoded, params.effective_stops);
    let split = split_run_thinking_and_text(&truncated, params.opened_think_pair);
    Ok(RunStreamOutcome {
        thinking: split.thinking,
        text: split.text,
        truncated_in_thinking: split.truncated_in_thinking,
        finish_reason: params.finish_reason,
        acceptance_count: params.acceptance_count,
        device_hops: params.device_hops,
    })
}

struct GovernedSampledToken {
    token: u32,
    was_forced: bool,
}

struct GovernedSampleStep<'a> {
    session: &'a flm_engine::SessionState,
    greedy: bool,
    sampling_options: &'a flm_engine::SamplingOptions,
    constraint: Option<&'a flm_engine::constrained::SchemaConstraint>,
    eos_id: u32,
    tokenizer: &'a dyn flm_tokenizer::Tokenizer,
}

fn sample_with_optional_governor(
    tok_gov: &mut Option<flm_engine::TokenGeneratorGovernor>,
    logits: &mut [f32],
    step: &GovernedSampleStep<'_>,
) -> Result<Option<GovernedSampledToken>> {
    let mut forced = tok_gov
        .as_mut()
        .and_then(flm_engine::TokenGeneratorGovernor::next_forced_token);
    loop {
        if let Some(forced_tok) = forced {
            return Ok(Some(GovernedSampledToken {
                token: forced_tok,
                was_forced: true,
            }));
        }
        if let Some(gov) = tok_gov.as_ref()
            && gov.suppress_eos_if_needed(logits)
        {
            tracing::trace!("Suppressed post-think EOS logits in run decode");
        }
        let sampled = sample_placement_token(
            step.session,
            logits,
            step.greedy,
            step.sampling_options,
            step.constraint,
        )?;
        if sampled == step.eos_id || step.tokenizer.is_eos(sampled) {
            if tok_gov
                .as_mut()
                .is_some_and(flm_engine::TokenGeneratorGovernor::should_retry_suppressed_eos)
            {
                forced = None;
                continue;
            }
            return Ok(None);
        }
        return Ok(Some(GovernedSampledToken {
            token: sampled,
            was_forced: false,
        }));
    }
}

/// Bundled inputs for [`run_multi_device_placement_loop`].
pub(super) struct MultiDevicePlacementRun<'a> {
    pub(super) engine: &'a flm_engine::Engine,
    pub(super) args: &'a RunArgs<'a>,
    pub(super) config: &'a flm_config::FlmConfig,
    pub(super) placement_plan: &'a flm_engine::device::DevicePlacementPlan,
    pub(super) prompt_tokens: &'a [u32],
    pub(super) sampling_options: &'a flm_engine::SamplingOptions,
    pub(super) constraint: Option<&'a flm_engine::constrained::SchemaConstraint>,
    pub(super) style: Option<ChatTemplateStyle>,
    pub(super) governor: Option<flm_engine::ReasoningGovernor>,
    pub(super) opened_think_pair: Option<usize>,
}

pub(super) fn run_multi_device_placement_loop(
    run: &MultiDevicePlacementRun<'_>,
) -> Result<RunStreamOutcome> {
    let MultiDevicePlacementRun {
        engine,
        args,
        config,
        placement_plan,
        prompt_tokens,
        sampling_options,
        constraint,
        style,
        ref governor,
        opened_think_pair,
    } = *run;
    let mut stdout = io::stdout();
    crate::backend::clear_placement_stages();
    let placement_devices =
        crate::backend::init_placement_devices(args.backend, &config.engine.placement.devices)?;
    let mut session = engine.create_session()?;
    let mut logits = vec![0.0f32; engine.model.config.vocab_size];
    let mut hop_count = 0usize;

    for &tok in prompt_tokens {
        hop_count += execute_placement_step_and_log_hops(
            &engine.model,
            &placement_devices,
            placement_plan,
            tok,
            &mut session,
            &mut logits,
        )?;
    }

    let mut generated_ids = Vec::new();
    let mut stream_decoder = flm_tokenizer::Utf8StreamDecoder::new();
    let effective_stops = build_effective_stop_sequences(args.stop, style);
    let mut harmony_filter = (style == Some(ChatTemplateStyle::Harmony))
        .then(|| HarmonyRunStreamFilter::new(args.thinking));
    let eos_id = engine.eos_token_id().unwrap_or_else(|err| {
        tracing::debug!(error = %err, "No eos_token_id, using u32::MAX");
        u32::MAX
    });
    let mut tok_gov = governor
        .clone()
        .map(|g| flm_engine::TokenGeneratorGovernor::new(g, eos_id, engine.tokenizer.as_ref()));
    let sampling_options = sampling_options.with_resolved_seed();
    let (mut accumulated, mut hit_stop_seq, mut interrupted) = (String::new(), false, false);

    for _ in 0..args.max_tokens {
        if is_run_interrupted() {
            interrupted = true;
            break;
        }
        let Some(GovernedSampledToken { token, was_forced }) = sample_with_optional_governor(
            &mut tok_gov,
            &mut logits,
            &GovernedSampleStep {
                session: &session,
                greedy: args.greedy,
                sampling_options: &sampling_options,
                constraint,
                eos_id,
                tokenizer: engine.tokenizer.as_ref(),
            },
        )?
        else {
            break;
        };
        generated_ids.push(token);
        if !was_forced && let Some(gov) = tok_gov.as_mut() {
            gov.observe_sampled_token(token, engine.tokenizer.as_ref());
        }
        let token_bytes = engine.tokenizer.decode_bytes(&[token], false)?;
        let piece = stream_decoder.push_bytes(&token_bytes);
        if !piece.is_empty() {
            accumulated.push_str(&piece);
            if effective_stops
                .iter()
                .any(|s| !s.is_empty() && accumulated.contains(s.as_str()))
            {
                hit_stop_seq = true;
                break;
            }
            emit_filtered_chunk(&mut harmony_filter, &piece, &mut stdout)?;
        }
        hop_count += execute_placement_step_and_log_hops(
            &engine.model,
            &placement_devices,
            placement_plan,
            token,
            &mut session,
            &mut logits,
        )?;
    }

    let tail = stream_decoder.finish();
    if !tail.is_empty() && !hit_stop_seq && !interrupted {
        emit_filtered_chunk(&mut harmony_filter, &tail, &mut stdout)?;
    }
    let finish_reason = RunFinishReason::classify(
        interrupted,
        hit_stop_seq,
        generated_ids.len(),
        args.max_tokens,
    );
    let raw_decoded = engine.tokenizer.decode(&generated_ids, true)?;
    finalize_stream_outcome(
        &mut harmony_filter,
        FinalizeStreamParams {
            raw_decoded,
            effective_stops: &effective_stops,
            opened_think_pair,
            args,
            finish_reason,
            acceptance_count: 0u64,
            device_hops: hop_count,
        },
        &mut stdout,
    )
}

/// Bundled inputs for [`stream_speculative_or_constrained_run`].
pub(super) struct SingleDeviceStreamRun<'a> {
    pub(super) engine: &'a flm_engine::Engine,
    pub(super) args: &'a RunArgs<'a>,
    pub(super) prompt_to_run: &'a str,
    pub(super) cfg: &'a flm_common::GenerationConfig,
    pub(super) constraint: Option<flm_engine::constrained::SchemaConstraint>,
    pub(super) maybe_spec_gen: Option<flm_engine::speculative::SpeculativeTokenGenerator<'a>>,
    pub(super) style: Option<ChatTemplateStyle>,
    pub(super) governor: Option<flm_engine::ReasoningGovernor>,
    pub(super) opened_think_pair: Option<usize>,
}

pub(super) fn stream_speculative_or_constrained_run(
    run: SingleDeviceStreamRun<'_>,
) -> Result<RunStreamOutcome> {
    let SingleDeviceStreamRun {
        engine,
        args,
        prompt_to_run,
        cfg,
        constraint,
        maybe_spec_gen,
        style,
        governor,
        opened_think_pair,
    } = run;
    let mut stdout = io::stdout();
    let effective_stops = build_effective_stop_sequences(args.stop, style);
    let mut harmony_filter = (style == Some(ChatTemplateStyle::Harmony))
        .then(|| HarmonyRunStreamFilter::new(args.thinking));
    if let Some(mut spec_gen) = maybe_spec_gen {
        let mut generated_ids = Vec::new();
        let mut stream_decoder = flm_tokenizer::Utf8StreamDecoder::new();
        let mut accumulated = String::new();
        let (mut hit_stop_seq, mut interrupted) = (false, false);
        for token_res in &mut spec_gen {
            if is_run_interrupted() {
                interrupted = true;
                break;
            }
            let token = token_res?;
            if engine.tokenizer.is_eos(token) {
                break;
            }
            generated_ids.push(token);
            let token_bytes = engine.tokenizer.decode_bytes(&[token], false)?;
            let piece = stream_decoder.push_bytes(&token_bytes);
            if !piece.is_empty() {
                accumulated.push_str(&piece);
                if effective_stops
                    .iter()
                    .any(|s| !s.is_empty() && accumulated.contains(s.as_str()))
                {
                    hit_stop_seq = true;
                    break;
                }
                emit_filtered_chunk(&mut harmony_filter, &piece, &mut stdout)?;
            }
        }
        let tail = stream_decoder.finish();
        if !tail.is_empty() && !hit_stop_seq && !interrupted {
            emit_filtered_chunk(&mut harmony_filter, &tail, &mut stdout)?;
        }
        let accepted = spec_gen.metrics().accepted_tokens_total;
        let finish_reason = RunFinishReason::classify(
            interrupted,
            hit_stop_seq,
            generated_ids.len(),
            args.max_tokens,
        );
        let raw_decoded = engine.tokenizer.decode(&generated_ids, true)?;
        finalize_stream_outcome(
            &mut harmony_filter,
            FinalizeStreamParams {
                raw_decoded,
                effective_stops: &effective_stops,
                opened_think_pair,
                args,
                finish_reason,
                acceptance_count: accepted,
                device_hops: 0usize,
            },
            &mut stdout,
        )
    } else {
        let mut accumulated = String::new();
        let (mut hit_stop_seq, mut interrupted) = (false, false);
        let mut generated_count = 0usize;
        let eos_opt = match engine.eos_token_id() {
            Ok(id) => Some(id),
            Err(err) => {
                tracing::debug!(error = %err, "No eos_token_id in constrained stream");
                None
            }
        };
        let gen_text = engine.generate_stream_constrained_with_governor(
            prompt_to_run,
            flm_engine::SpeculativeOptions {
                cfg_override: Some(cfg),
                max_tokens: Some(args.max_tokens),
                seed: args.seed,
                greedy: args.greedy,
            },
            constraint,
            governor,
            |token_str, id| {
                if hit_stop_seq || interrupted {
                    return Ok(false);
                }
                if is_run_interrupted() {
                    interrupted = true;
                    return Ok(false);
                }
                if eos_opt != Some(id) && !engine.tokenizer.is_eos(id) {
                    generated_count = generated_count.saturating_add(1);
                }
                accumulated.push_str(token_str);
                if effective_stops
                    .iter()
                    .any(|s| !s.is_empty() && accumulated.contains(s.as_str()))
                {
                    hit_stop_seq = true;
                    return Ok(false);
                }
                tracing::debug!(token_id = id, token_str = %token_str, "Streaming token");
                emit_filtered_chunk(&mut harmony_filter, token_str, &mut stdout)?;
                Ok(true)
            },
        )?;
        let finish_reason =
            RunFinishReason::classify(interrupted, hit_stop_seq, generated_count, args.max_tokens);
        finalize_stream_outcome(
            &mut harmony_filter,
            FinalizeStreamParams {
                raw_decoded: gen_text,
                effective_stops: &effective_stops,
                opened_think_pair,
                args,
                finish_reason,
                acceptance_count: 0u64,
                device_hops: 0usize,
            },
            &mut stdout,
        )
    }
}

/// Prefill a multimodal [`flm_tokenizer::PromptPlan`] via `engine.prefill_plan_with_media` and
/// stream decoded tokens to stdout (`flm run --image / --audio / --video`, `L208.B`).
pub(super) fn run_multimodal_plan_generation(
    engine: &flm_engine::Engine,
    args: &RunArgs<'_>,
    prompt_plan: &flm_tokenizer::PromptPlan,
    sampling_options: &flm_engine::SamplingOptions,
    constraint: Option<&flm_engine::constrained::SchemaConstraint>,
    style: Option<ChatTemplateStyle>,
    opened_think_pair: Option<usize>,
) -> Result<RunStreamOutcome> {
    let mut stdout = io::stdout();
    let mut session = engine.create_session()?;
    let mut logits = vec![0.0f32; engine.model.config.vocab_size];
    engine.prefill_plan_with_media(
        prompt_plan,
        &[],
        &mut session,
        Some(engine.prefill_chunk_size),
        &mut logits,
    )?;

    let mut generated_ids = Vec::new();
    let mut stream_decoder = flm_tokenizer::Utf8StreamDecoder::new();
    let effective_stops = build_effective_stop_sequences(args.stop, style);
    let is_harmony = style == Some(ChatTemplateStyle::Harmony);
    let mut harmony_filter = is_harmony.then(|| HarmonyRunStreamFilter::new(args.thinking));
    let eos_id = engine.eos_token_id().unwrap_or_else(|err| {
        tracing::debug!(error = %err, "No eos_token_id in multimodal run, using u32::MAX");
        u32::MAX
    });
    let governor = build_run_reasoning_governor(
        args,
        engine.tokenizer.as_ref(),
        &session.token_history,
        is_harmony,
    );
    let mut tok_gov = governor
        .map(|g| flm_engine::TokenGeneratorGovernor::new(g, eos_id, engine.tokenizer.as_ref()));
    let sampling_options = sampling_options.with_resolved_seed();
    let (mut accumulated, mut hit_stop_seq, mut interrupted) = (String::new(), false, false);

    for step_idx in 0..args.max_tokens {
        if is_run_interrupted() {
            interrupted = true;
            break;
        }
        let Some(GovernedSampledToken { token, was_forced }) = sample_with_optional_governor(
            &mut tok_gov,
            &mut logits,
            &GovernedSampleStep {
                session: &session,
                greedy: args.greedy,
                sampling_options: &sampling_options,
                constraint,
                eos_id,
                tokenizer: engine.tokenizer.as_ref(),
            },
        )?
        else {
            break;
        };
        generated_ids.push(token);
        if !was_forced && let Some(gov) = tok_gov.as_mut() {
            gov.observe_sampled_token(token, engine.tokenizer.as_ref());
        }
        let token_bytes = engine.tokenizer.decode_bytes(&[token], false)?;
        let piece = stream_decoder.push_bytes(&token_bytes);
        if !piece.is_empty() {
            accumulated.push_str(&piece);
            if effective_stops
                .iter()
                .any(|s| !s.is_empty() && accumulated.contains(s.as_str()))
            {
                hit_stop_seq = true;
                break;
            }
            emit_filtered_chunk(&mut harmony_filter, &piece, &mut stdout)?;
        }
        if step_idx + 1 < args.max_tokens {
            flm_engine::decode_step(&engine.model, token, &mut session, &mut logits)?;
        }
    }

    let tail = stream_decoder.finish();
    if !tail.is_empty() && !hit_stop_seq && !interrupted {
        emit_filtered_chunk(&mut harmony_filter, &tail, &mut stdout)?;
    }
    let finish_reason = RunFinishReason::classify(
        interrupted,
        hit_stop_seq,
        generated_ids.len(),
        args.max_tokens,
    );
    let raw_decoded = engine.tokenizer.decode(&generated_ids, true)?;
    finalize_stream_outcome(
        &mut harmony_filter,
        FinalizeStreamParams {
            raw_decoded,
            effective_stops: &effective_stops,
            opened_think_pair,
            args,
            finish_reason,
            acceptance_count: 0u64,
            device_hops: 0usize,
        },
        &mut stdout,
    )
}

#[cfg(test)]
mod tests {
    use super::{HarmonyRunStreamFilter, split_run_thinking_and_text};

    #[test]
    fn test_harmony_run_stream_filter_clean_final_and_optional_thinking_1char_splits() {
        let raw = concat!(
            "<|channel|>analysis<|message|>The user asks for the capital of France.<|end|>",
            "<|start|>assistant<|channel|>final<|message|>The capital of France is Paris.<|return|>"
        );

        let mut hidden = HarmonyRunStreamFilter::new(false);
        let mut hidden_out = String::new();
        for ch in raw.chars() {
            hidden_out.push_str(&hidden.push_chunk(&ch.to_string()));
        }
        hidden_out.push_str(&hidden.finish());
        assert_eq!(hidden_out, "The capital of France is Paris.");
        assert_eq!(hidden.visible_text(), "The capital of France is Paris.");
        assert!(hidden.had_reasoning());
        assert!(!hidden.was_truncated_in_thinking());
        assert_eq!(
            hidden.reasoning_text().as_deref(),
            Some("The user asks for the capital of France.")
        );
        assert!(!hidden_out.contains("<|"));

        let mut shown = HarmonyRunStreamFilter::new(true);
        let mut shown_out = String::new();
        for ch in raw.chars() {
            shown_out.push_str(&shown.push_chunk(&ch.to_string()));
        }
        shown_out.push_str(&shown.finish());
        assert_eq!(
            shown_out,
            "<think>\nThe user asks for the capital of France.\n</think>\n\nThe capital of France is Paris."
        );
        assert!(!shown_out.contains("<|"));

        // Truncated inside analysis channel flags `had_reasoning` + `was_truncated_in_thinking` with empty `visible_text`.
        let mut truncated = HarmonyRunStreamFilter::new(false);
        assert_eq!(
            truncated.push_chunk("<|channel|>analysis<|message|>Still thinking..."),
            ""
        );
        assert_eq!(truncated.finish(), "");
        assert!(truncated.had_reasoning());
        assert!(truncated.was_truncated_in_thinking());
        assert_eq!(truncated.visible_text(), "");
    }

    #[test]
    fn split_run_thinking_and_text_separates_prompt_opened_and_truncated_reasoning() {
        let unclosed = split_run_thinking_and_text("17 * 24 = (17 * 20) + (17 * 4)...", Some(0));
        assert_eq!(
            unclosed.thinking.as_deref(),
            Some("17 * 24 = (17 * 20) + (17 * 4)...")
        );
        assert_eq!(unclosed.text, "");
        assert!(unclosed.truncated_in_thinking);

        let closed =
            split_run_thinking_and_text("17 * 20 = 340, 17 * 4 = 68\n</think>\n\n408", Some(0));
        assert_eq!(
            closed.thinking.as_deref(),
            Some("17 * 20 = 340, 17 * 4 = 68")
        );
        assert_eq!(closed.text, "408");
        assert!(!closed.truncated_in_thinking);

        let inline_gemma =
            split_run_thinking_and_text("<|channel>thought\nstep 1\n<channel|>408", None);
        assert_eq!(inline_gemma.thinking.as_deref(), Some("step 1"));
        assert_eq!(inline_gemma.text, "408");
        assert!(!inline_gemma.truncated_in_thinking);

        let plain = split_run_thinking_and_text("408", None);
        assert_eq!(plain.thinking, None);
        assert_eq!(plain.text, "408");
        assert!(!plain.truncated_in_thinking);
    }
}
