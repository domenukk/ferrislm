//! Multi-device placement decode loop and speculative/constrained token streaming for `flm run`.

use std::io::{self, Write};

use flm_agent::{ParserDialect, StreamEvent, StreamingToolParser};
use flm_common::Result;
use flm_tokenizer::{ChatTemplateStyle, chat_template::dialects::harmony};

use super::{RunArgs, is_run_interrupted, sampling::truncate_stop_sequences};

const CLI_THINK_OPEN: &str = "<think>\n";
const CLI_THINK_CLOSE: &str = "\n</think>\n\n";
const CLI_THINK_CLOSE_TRAILING: &str = "\n</think>";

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

    /// Returns the full rendered text (including `<think>...</think>` when `show_thinking` is true).
    #[must_use]
    pub(super) fn rendered_text(&self) -> &str {
        &self.rendered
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

fn finish_filtered_stream(
    harmony_filter: &mut Option<HarmonyRunStreamFilter>,
    args: &RunArgs<'_>,
    stdout: &mut io::Stdout,
) -> Result<Option<String>> {
    let Some(filter) = harmony_filter.as_mut() else {
        return Ok(None);
    };
    let tail_delta = filter.finish();
    if !tail_delta.is_empty() {
        crate::out_print!("{tail_delta}");
        stdout.flush()?;
    }
    warn_if_harmony_budget_exhausted_in_analysis(filter, args.max_tokens);
    let final_text = if args.thinking {
        filter.rendered_text().to_owned()
    } else {
        filter.visible_text().to_owned()
    };
    Ok(Some(final_text))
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
}

pub(super) fn run_multi_device_placement_loop(
    run: &MultiDevicePlacementRun<'_>,
) -> Result<(String, u64, usize)> {
    let MultiDevicePlacementRun {
        engine,
        args,
        config,
        placement_plan,
        prompt_tokens,
        sampling_options,
        constraint,
        style,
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
    let sampling_options = sampling_options.with_resolved_seed();
    let (mut accumulated, mut hit_stop) = (String::new(), false);

    for _ in 0..args.max_tokens {
        if is_run_interrupted() {
            hit_stop = true;
            break;
        }
        let token = sample_placement_token(
            &session,
            &mut logits,
            args.greedy,
            &sampling_options,
            constraint,
        )?;
        if token == eos_id || engine.tokenizer.is_eos(token) {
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
                hit_stop = true;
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
    if !tail.is_empty() && !hit_stop {
        emit_filtered_chunk(&mut harmony_filter, &tail, &mut stdout)?;
    }
    if let Some(filtered_text) = finish_filtered_stream(&mut harmony_filter, args, &mut stdout)? {
        return Ok((
            truncate_stop_sequences(filtered_text, &effective_stops),
            0u64,
            hop_count,
        ));
    }
    let decoded = truncate_stop_sequences(
        engine.tokenizer.decode(&generated_ids, true)?,
        &effective_stops,
    );
    Ok((decoded, 0u64, hop_count))
}

pub(super) fn stream_speculative_or_constrained_run<'a>(
    engine: &'a flm_engine::Engine,
    args: &RunArgs<'_>,
    prompt_to_run: &str,
    cfg: &flm_common::GenerationConfig,
    constraint: Option<flm_engine::constrained::SchemaConstraint>,
    maybe_spec_gen: Option<flm_engine::speculative::SpeculativeTokenGenerator<'a>>,
    style: Option<ChatTemplateStyle>,
) -> Result<(String, u64, usize)> {
    let mut stdout = io::stdout();
    let effective_stops = build_effective_stop_sequences(args.stop, style);
    let mut harmony_filter = (style == Some(ChatTemplateStyle::Harmony))
        .then(|| HarmonyRunStreamFilter::new(args.thinking));
    if let Some(mut spec_gen) = maybe_spec_gen {
        let mut generated_ids = Vec::new();
        let mut stream_decoder = flm_tokenizer::Utf8StreamDecoder::new();
        let mut accumulated = String::new();
        let mut hit_stop = false;
        for token_res in &mut spec_gen {
            if is_run_interrupted() {
                hit_stop = true;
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
                    hit_stop = true;
                    break;
                }
                emit_filtered_chunk(&mut harmony_filter, &piece, &mut stdout)?;
            }
        }
        let tail = stream_decoder.finish();
        if !tail.is_empty() && !hit_stop {
            emit_filtered_chunk(&mut harmony_filter, &tail, &mut stdout)?;
        }
        let accepted = spec_gen.metrics().accepted_tokens_total;
        if let Some(filtered_text) = finish_filtered_stream(&mut harmony_filter, args, &mut stdout)?
        {
            return Ok((
                truncate_stop_sequences(filtered_text, &effective_stops),
                accepted,
                0usize,
            ));
        }
        let decoded = truncate_stop_sequences(
            engine.tokenizer.decode(&generated_ids, true)?,
            &effective_stops,
        );
        Ok((decoded, accepted, 0usize))
    } else {
        let mut accumulated = String::new();
        let mut hit_stop = false;
        let gen_text = engine.generate_stream_constrained(
            prompt_to_run,
            flm_engine::SpeculativeOptions {
                cfg_override: Some(cfg),
                max_tokens: Some(args.max_tokens),
                seed: args.seed,
                greedy: args.greedy,
            },
            constraint,
            |token_str, id| {
                if hit_stop || is_run_interrupted() {
                    hit_stop = true;
                    return Ok(false);
                }
                accumulated.push_str(token_str);
                if effective_stops
                    .iter()
                    .any(|s| !s.is_empty() && accumulated.contains(s.as_str()))
                {
                    hit_stop = true;
                    return Ok(false);
                }
                tracing::debug!(token_id = id, token_str = %token_str, "Streaming token");
                emit_filtered_chunk(&mut harmony_filter, token_str, &mut stdout)?;
                Ok(true)
            },
        )?;
        if let Some(filtered_text) = finish_filtered_stream(&mut harmony_filter, args, &mut stdout)?
        {
            return Ok((
                truncate_stop_sequences(filtered_text, &effective_stops),
                0u64,
                0usize,
            ));
        }
        Ok((
            truncate_stop_sequences(gen_text, &effective_stops),
            0u64,
            0usize,
        ))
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
) -> Result<(String, u64, usize)> {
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
    let mut harmony_filter = (style == Some(ChatTemplateStyle::Harmony))
        .then(|| HarmonyRunStreamFilter::new(args.thinking));
    let eos_id = engine.eos_token_id().unwrap_or_else(|err| {
        tracing::debug!(error = %err, "No eos_token_id in multimodal run, using u32::MAX");
        u32::MAX
    });
    let sampling_options = sampling_options.with_resolved_seed();
    let (mut accumulated, mut hit_stop) = (String::new(), false);

    for step_idx in 0..args.max_tokens {
        if is_run_interrupted() {
            hit_stop = true;
            break;
        }
        let token = sample_placement_token(
            &session,
            &mut logits,
            args.greedy,
            &sampling_options,
            constraint,
        )?;
        if token == eos_id || engine.tokenizer.is_eos(token) {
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
                hit_stop = true;
                break;
            }
            emit_filtered_chunk(&mut harmony_filter, &piece, &mut stdout)?;
        }
        if step_idx + 1 < args.max_tokens {
            flm_engine::decode_step(&engine.model, token, &mut session, &mut logits)?;
        }
    }

    let tail = stream_decoder.finish();
    if !tail.is_empty() && !hit_stop {
        emit_filtered_chunk(&mut harmony_filter, &tail, &mut stdout)?;
    }
    if let Some(filtered_text) = finish_filtered_stream(&mut harmony_filter, args, &mut stdout)? {
        return Ok((
            truncate_stop_sequences(filtered_text, &effective_stops),
            0u64,
            0usize,
        ));
    }
    let decoded = truncate_stop_sequences(
        engine.tokenizer.decode(&generated_ids, true)?,
        &effective_stops,
    );
    Ok((decoded, 0u64, 0usize))
}

#[cfg(test)]
mod tests {
    use super::HarmonyRunStreamFilter;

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

        // Truncated inside analysis channel flags `had_reasoning` with empty `visible_text`.
        let mut truncated = HarmonyRunStreamFilter::new(false);
        assert_eq!(
            truncated.push_chunk("<|channel|>analysis<|message|>Still thinking..."),
            ""
        );
        assert_eq!(truncated.finish(), "");
        assert!(truncated.had_reasoning());
        assert_eq!(truncated.visible_text(), "");
    }
}
