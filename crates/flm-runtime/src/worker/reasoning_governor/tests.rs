use super::{
    AWAIT_THINK_OPEN_MAX_TOKENS, DEFAULT_REASONING_BUDGET_LARGE, DEFAULT_REASONING_BUDGET_SMALL,
    DEFAULT_REASONING_BUDGET_TINY, DecodeStream, ForceCloseReason, GovernorAction, ModelParamShape,
    REASONING_ANSWER_RESERVE_TOKENS, ReasoningGovernor, STREAMING_REASONING_CAP_CHAT,
    STREAMING_REASONING_CAP_HUGE_CPU, STREAMING_REASONING_CAP_TOOLS,
    STREAMING_REASONING_HUGE_CPU_MIN_PARAMS, default_reasoning_budget_for_params,
    forced_think_close_text, is_visible_answer_text, resolve_reasoning_budget,
    streaming_reasoning_cap, think_pair_opened_by_prompt_tail,
};

const PAIR_THINK: usize = 0;
const PAIR_MINISTRAL: usize = 1;
const LARGE_BUDGET: usize = 100_000;

/// Synthetic vocabulary mapping token ids to text pieces for mock decode streams.
#[derive(Default)]
struct MockVocab {
    pieces: Vec<String>,
}

impl MockVocab {
    fn id(&mut self, piece: &str) -> u32 {
        if let Some(pos) = self.pieces.iter().position(|p| p == piece) {
            return u32::try_from(pos).expect("vocab fits u32");
        }
        self.pieces.push(piece.to_owned());
        u32::try_from(self.pieces.len() - 1).expect("vocab fits u32")
    }

    fn text(&self, id: u32) -> &str {
        &self.pieces[usize::try_from(id).expect("id fits usize")]
    }

    /// Whitespace-preserving word tokenization: `"a b\n"` -> `["a", " b", "\n"]`.
    fn tokenize(&mut self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut cur = String::new();
        for ch in text.chars() {
            if ch == '\n' {
                if !cur.is_empty() {
                    out.push(self.id(&cur));
                    cur.clear();
                }
                out.push(self.id("\n"));
            } else if ch == ' ' && !cur.is_empty() {
                out.push(self.id(&cur));
                cur.clear();
                cur.push(ch);
            } else {
                cur.push(ch);
            }
        }
        if !cur.is_empty() {
            out.push(self.id(&cur));
        }
        out
    }

    /// Encoder recognizing `</think>` / `[/THINK]` as single special tokens.
    fn encode_template(&mut self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let marker = ["</think>", "[/THINK]"]
                .iter()
                .filter_map(|m| rest.find(m).map(|i| (i, *m)))
                .min_by_key(|(i, _)| *i);
            match marker {
                Some((0, m)) => {
                    out.push(self.id(m));
                    rest = &rest[m.len()..];
                }
                Some((i, _)) => {
                    out.extend(self.tokenize(&rest[..i]));
                    rest = &rest[i..];
                }
                None => {
                    out.extend(self.tokenize(rest));
                    rest = "";
                }
            }
        }
        out
    }
}

fn feed(gov: &mut ReasoningGovernor, vocab: &mut MockVocab, text: &str) -> Vec<GovernorAction> {
    vocab
        .tokenize(text)
        .into_iter()
        .map(|id| {
            let piece = vocab.text(id).to_owned();
            gov.observe(id, &piece)
        })
        .collect()
}

fn first_force_close(actions: &[GovernorAction]) -> Option<(usize, ForceCloseReason)> {
    actions.iter().enumerate().find_map(|(i, a)| match a {
        GovernorAction::ForceClose { reason, .. } => Some((i, *reason)),
        GovernorAction::Continue => None,
    })
}

#[test]
fn default_budget_scales_with_model_size() {
    assert_eq!(
        default_reasoning_budget_for_params(800_000_000),
        DEFAULT_REASONING_BUDGET_TINY
    );
    assert_eq!(
        default_reasoning_budget_for_params(1_999_999_999),
        DEFAULT_REASONING_BUDGET_TINY
    );
    assert_eq!(
        default_reasoning_budget_for_params(2_000_000_000),
        DEFAULT_REASONING_BUDGET_SMALL
    );
    assert_eq!(
        default_reasoning_budget_for_params(7_600_000_000),
        DEFAULT_REASONING_BUDGET_SMALL
    );
    assert_eq!(
        default_reasoning_budget_for_params(8_000_000_000),
        DEFAULT_REASONING_BUDGET_LARGE
    );
    assert_eq!(
        default_reasoning_budget_for_params(35_000_000_000),
        DEFAULT_REASONING_BUDGET_LARGE
    );
    assert_eq!(
        default_reasoning_budget_for_params(0),
        DEFAULT_REASONING_BUDGET_LARGE
    );
}

#[test]
fn resolved_budget_takes_min_of_request_and_default_and_reserves_answer_room() {
    let tiny = 800_000_000;
    assert_eq!(
        resolve_reasoning_budget(None, tiny, 4096),
        DEFAULT_REASONING_BUDGET_TINY
    );
    assert_eq!(resolve_reasoning_budget(Some(100), tiny, 4096), 100);
    assert_eq!(
        resolve_reasoning_budget(Some(10_000), tiny, 4096),
        DEFAULT_REASONING_BUDGET_TINY
    );
    // max_tokens close to the budget: the answer reserve wins.
    assert_eq!(
        resolve_reasoning_budget(None, 0, 2048),
        2048 - REASONING_ANSWER_RESERVE_TOKENS
    );
    // Tiny max_tokens: reserve is capped at half of max_tokens.
    assert_eq!(resolve_reasoning_budget(None, tiny, 64), 32);
    assert_eq!(resolve_reasoning_budget(Some(0), tiny, 4096), 0);
}

#[test]
fn param_estimate_buckets_realistic_shapes() {
    let qwen_0_8b = ModelParamShape {
        vocab_size: 248_320,
        hidden_size: 1024,
        num_layers: 24,
        intermediate_size: 3584,
        num_attention_heads: 8,
        num_kv_heads: 2,
        head_dim: 256,
        ..ModelParamShape::default()
    };
    let p = qwen_0_8b.estimate_total_params();
    assert!(p > 300_000_000 && p < 2_000_000_000, "estimate {p}");
    assert_eq!(
        default_reasoning_budget_for_params(p),
        DEFAULT_REASONING_BUDGET_TINY
    );

    let dense_4b = ModelParamShape {
        vocab_size: 151_936,
        hidden_size: 2560,
        num_layers: 36,
        intermediate_size: 9728,
        num_attention_heads: 32,
        num_kv_heads: 8,
        head_dim: 128,
        ..ModelParamShape::default()
    };
    let p = dense_4b.estimate_total_params();
    assert_eq!(
        default_reasoning_budget_for_params(p),
        DEFAULT_REASONING_BUDGET_SMALL,
        "{p}"
    );

    let moe_35b = ModelParamShape {
        vocab_size: 151_936,
        hidden_size: 2048,
        num_layers: 48,
        intermediate_size: 6144,
        num_attention_heads: 32,
        num_kv_heads: 4,
        head_dim: 128,
        num_experts: 128,
        moe_intermediate_size: 768,
        first_k_dense: 0,
        ..ModelParamShape::default()
    };
    let p = moe_35b.estimate_total_params();
    assert_eq!(
        default_reasoning_budget_for_params(p),
        DEFAULT_REASONING_BUDGET_LARGE,
        "{p}"
    );
}

#[test]
fn normal_reasoning_with_natural_close_never_trips() {
    let mut vocab = MockVocab::default();
    let mut gov = ReasoningGovernor::inside_think(PAIR_THINK, 512);
    let reasoning = "The user asks how RAFT elects a leader.\n\
        Followers time out and become candidates.\n\
        A candidate requests votes from a majority of peers.\n\
        Wait, terms also matter for stale leaders.\n\
        So the answer should mention terms, timeouts and majorities.\n";
    let actions = feed(&mut gov, &mut vocab, reasoning);
    assert_eq!(first_force_close(&actions), None);
    assert!(gov.is_reasoning());
    let used = gov.reasoning_tokens();
    assert_eq!(used, actions.len());

    let close = vocab.id("</think>");
    assert_eq!(gov.observe(close, "</think>"), GovernorAction::Continue);
    assert!(!gov.is_reasoning());
    // Answer tokens are never counted nor governed, even if repetitive.
    let answer = "Leader election works like this.\n".repeat(20);
    assert_eq!(
        first_force_close(&feed(&mut gov, &mut vocab, &answer)),
        None
    );
    assert_eq!(gov.reasoning_tokens(), used);
    assert_eq!(gov.forced_close(), None);
}

#[test]
fn budget_trips_exactly_at_budget() {
    let mut gov = ReasoningGovernor::inside_think(PAIR_THINK, 10);
    for i in 0..9_u32 {
        assert_eq!(
            gov.observe(1000 + i, &format!(" word{i}")),
            GovernorAction::Continue
        );
    }
    assert_eq!(
        gov.observe(2000, " last"),
        GovernorAction::ForceClose {
            reason: ForceCloseReason::Budget,
            close_marker: "</think>",
        }
    );
    assert_eq!(gov.forced_close(), Some(ForceCloseReason::Budget));
    assert!(!gov.is_reasoning());
    assert_eq!(gov.observe(2001, " after"), GovernorAction::Continue);
}

#[test]
fn zero_budget_closes_on_first_reasoning_token() {
    let mut gov = ReasoningGovernor::inside_think(PAIR_MINISTRAL, 0);
    assert_eq!(
        gov.observe(1, "Hmm"),
        GovernorAction::ForceClose {
            reason: ForceCloseReason::Budget,
            close_marker: "[/THINK]",
        }
    );
}

#[test]
fn observed_two_line_device_loop_trips_line_detector() {
    // Unique token ids per occurrence isolate the line detector from the exact-cycle detector.
    let mut gov = ReasoningGovernor::inside_think(PAIR_THINK, LARGE_BUDGET);
    let mut next_id = 10_000_u32;
    let mut trip = None;
    let lines = [
        "Wait, I should check if I can make it even shorter.",
        "Okay, I'll write the final version.",
    ];
    'outer: for round in 0..10 {
        for line in lines {
            for piece in line.split_inclusive(' ').chain(std::iter::once("\n")) {
                next_id += 1;
                if let GovernorAction::ForceClose { reason, .. } = gov.observe(next_id, piece) {
                    trip = Some((round, reason));
                    break 'outer;
                }
            }
        }
    }
    let (round, reason) = trip.expect("loop must trip");
    assert_eq!(reason, ForceCloseReason::Loop);
    assert_eq!(round, 2, "trips on the third repetition");
    assert!(gov.reasoning_tokens() < 60);
}

#[test]
fn exact_token_cycle_without_newlines_trips() {
    let mut vocab = MockVocab::default();
    let mut gov = ReasoningGovernor::inside_think(PAIR_THINK, LARGE_BUDGET);
    let actions = feed(&mut gov, &mut vocab, &" so the answer is maybe".repeat(20));
    let (idx, reason) = first_force_close(&actions).expect("cycle must trip");
    assert_eq!(reason, ForceCloseReason::Loop);
    // Period 5 needs ceil(24 / 5) = 5 repeats -> trips at token 25.
    assert_eq!(idx + 1, 25);
}

#[test]
fn single_token_runs_need_long_span() {
    let mut gov = ReasoningGovernor::inside_think(PAIR_THINK, LARGE_BUDGET);
    for _ in 0..23 {
        assert_eq!(gov.observe(7, "="), GovernorAction::Continue);
    }
    assert!(matches!(
        gov.observe(7, "="),
        GovernorAction::ForceClose {
            reason: ForceCloseReason::Loop,
            ..
        }
    ));
}

#[test]
fn short_repeated_lines_and_near_repeats_do_not_trip() {
    use std::fmt::Write as _;

    let mut vocab = MockVocab::default();
    let mut gov = ReasoningGovernor::inside_think(PAIR_THINK, LARGE_BUDGET);
    let mut text = String::new();
    for i in 0..12 {
        text.push_str("Wait.\n");
        writeln!(text, "Step {i}: compute the partial sum for index {i}.")
            .expect("write to String");
    }
    assert_eq!(first_force_close(&feed(&mut gov, &mut vocab, &text)), None);
}

#[test]
fn split_close_marker_is_detected() {
    let mut gov = ReasoningGovernor::inside_think(PAIR_THINK, 6);
    assert_eq!(gov.observe(1, "done"), GovernorAction::Continue);
    assert_eq!(gov.observe(2, "</"), GovernorAction::Continue);
    assert_eq!(gov.observe(3, "think"), GovernorAction::Continue);
    assert_eq!(gov.observe(4, ">"), GovernorAction::Continue);
    assert!(!gov.is_reasoning());
    for i in 0..20 {
        assert_eq!(gov.observe(10 + i, " answer"), GovernorAction::Continue);
    }
}

#[test]
fn inert_governor_never_intervenes() {
    let mut gov = ReasoningGovernor::inert();
    for _ in 0..10_000 {
        assert_eq!(gov.observe(7, "loop "), GovernorAction::Continue);
    }
    assert_eq!(gov.reasoning_tokens(), 0);
    assert_eq!(
        ReasoningGovernor::inside_think(99, 1).observe(1, "x"),
        GovernorAction::Continue
    );
}

#[test]
fn awaiting_open_tracks_model_opened_think_block() {
    let mut gov = ReasoningGovernor::awaiting_open(3);
    assert_eq!(gov.observe(1, "<think>"), GovernorAction::Continue);
    assert!(gov.is_reasoning());
    assert_eq!(gov.observe(2, "a"), GovernorAction::Continue);
    assert_eq!(gov.observe(3, "b"), GovernorAction::Continue);
    assert!(matches!(
        gov.observe(4, "c"),
        GovernorAction::ForceClose { .. }
    ));
}

#[test]
fn awaiting_open_goes_inert_when_model_answers_directly() {
    let mut gov = ReasoningGovernor::awaiting_open(1);
    for i in 0..AWAIT_THINK_OPEN_MAX_TOKENS {
        assert_eq!(
            gov.observe(u32::try_from(i).expect("small"), " Hello"),
            GovernorAction::Continue
        );
    }
    assert!(!gov.is_reasoning());
    for _ in 0..100 {
        assert_eq!(gov.observe(1, " there"), GovernorAction::Continue);
    }
}

#[test]
fn prompt_tail_detection_and_forced_text() {
    assert_eq!(
        think_pair_opened_by_prompt_tail("<|im_start|>assistant\n<think>\n"),
        Some(PAIR_THINK)
    );
    assert_eq!(
        think_pair_opened_by_prompt_tail("[INST]hi[/INST][THINK]"),
        Some(PAIR_MINISTRAL)
    );
    assert_eq!(
        think_pair_opened_by_prompt_tail("<|im_start|>assistant\n"),
        None
    );
    assert_eq!(
        think_pair_opened_by_prompt_tail("<think>\n\n</think>\n\n"),
        None
    );
    assert_eq!(forced_think_close_text("</think>"), "\n</think>\n\n");
}

/// Mock model: loops on two reasoning lines until a `</think>` appears in its history, then
/// answers with `answer` and EOS.
struct LoopingMockModel {
    loop_tokens: Vec<u32>,
    answer_tokens: Vec<u32>,
    close_id: u32,
    eos_id: u32,
}

impl LoopingMockModel {
    fn next(&self, history: &[u32]) -> u32 {
        match history.iter().position(|t| *t == self.close_id) {
            None => self.loop_tokens[history.len() % self.loop_tokens.len()],
            Some(close_at) => {
                let after = history.len() - close_at - 1;
                // Skip the forced "\n\n" framing tokens the model saw after the marker.
                let answer_idx = after.saturating_sub(2);
                if after < 2 {
                    // The model would never get to sample here: forced tokens are pending.
                    self.eos_id
                } else {
                    self.answer_tokens
                        .get(answer_idx)
                        .copied()
                        .unwrap_or(self.eos_id)
                }
            }
        }
    }
}

#[derive(Debug, Default)]
struct SimOutcome {
    reasoning: String,
    content: String,
    generated: usize,
    forced: Option<ForceCloseReason>,
}

/// Mirrors the runtime decode step: forced tokens take precedence over sampling; only sampled
/// tokens are observed by the governor; text before the close marker is reasoning, after is content.
fn simulate(
    stream: &mut DecodeStream,
    vocab: &mut MockVocab,
    model: &LoopingMockModel,
    max_tokens: usize,
) -> SimOutcome {
    let mut out = SimOutcome::default();
    let mut history = Vec::new();
    let mut closed = false;
    while out.generated < max_tokens {
        let forced = stream.next_forced_token();
        let token = forced.unwrap_or_else(|| model.next(&history));
        out.generated += 1;
        if token == model.eos_id {
            break;
        }
        let text = vocab.text(token).to_owned();
        if forced.is_none() {
            let mut encoder_vocab = std::mem::take(vocab);
            if let Some(reason) = stream
                .observe_and_queue_close(token, &text, |s| Some(encoder_vocab.encode_template(s)))
            {
                out.forced = Some(reason);
            }
            *vocab = encoder_vocab;
        }
        if text == "</think>" {
            closed = true;
        } else if closed {
            out.content.push_str(&text);
        } else {
            out.reasoning.push_str(&text);
        }
        history.push(token);
    }
    out
}

fn looping_model(vocab: &mut MockVocab) -> LoopingMockModel {
    let loop_text = "Wait, I should check if I can make it even shorter.\nOkay, I'll write the final version.\n";
    LoopingMockModel {
        loop_tokens: vocab.tokenize(loop_text),
        answer_tokens: vocab.tokenize("Here is the short poem."),
        close_id: vocab.id("</think>"),
        eos_id: vocab.id("<eos>"),
    }
}

#[test]
fn loop_trip_force_closes_and_answer_follows() {
    let mut vocab = MockVocab::default();
    let model = looping_model(&mut vocab);
    let mut stream = DecodeStream::new();
    stream.configure_governor(ReasoningGovernor::inside_think(PAIR_THINK, 512));
    let out = simulate(&mut stream, &mut vocab, &model, 2048);
    assert_eq!(out.forced, Some(ForceCloseReason::Loop));
    assert_eq!(out.content.trim_start(), "Here is the short poem.");
    assert!(out.generated < 100, "loop closed early: {}", out.generated);
    assert_eq!(stream.forced_token_count(), 0);
}

#[test]
fn budget_trip_force_closes_and_answer_follows_within_max_tokens() {
    let mut vocab = MockVocab::default();
    let mut model = looping_model(&mut vocab);
    // Non-repeating reasoning so only the budget can trip.
    model.loop_tokens = (0..4000).map(|i| vocab.id(&format!(" r{i}"))).collect();
    let max_tokens = 300;
    let budget = resolve_reasoning_budget(None, 800_000_000, max_tokens);
    assert_eq!(budget, 150);
    let mut stream = DecodeStream::new();
    stream.configure_governor(ReasoningGovernor::inside_think(PAIR_THINK, budget));
    let out = simulate(&mut stream, &mut vocab, &model, max_tokens);
    assert_eq!(out.forced, Some(ForceCloseReason::Budget));
    assert_eq!(
        stream.governor().map(ReasoningGovernor::reasoning_tokens),
        Some(budget)
    );
    assert_eq!(out.content.trim_start(), "Here is the short poem.");
    assert!(
        out.reasoning.ends_with('\n'),
        "forced prefix newline is reasoning text"
    );
    assert!(out.generated <= max_tokens);
}

#[test]
fn unconfigured_or_inert_stream_leaves_generation_untouched() {
    for configure in [false, true] {
        let mut vocab = MockVocab::default();
        let model = looping_model(&mut vocab);
        let mut stream = DecodeStream::new();
        if configure {
            stream.configure_governor(ReasoningGovernor::inert());
        }
        let out = simulate(&mut stream, &mut vocab, &model, 500);
        assert_eq!(out.forced, None);
        assert_eq!(out.generated, 500, "runs to max_tokens like before");
        assert_eq!(out.content, "");
    }
}

#[test]
fn failed_close_encoding_does_not_queue_tokens() {
    let mut stream = DecodeStream::new();
    stream.configure_governor(ReasoningGovernor::inside_think(PAIR_THINK, 1));
    assert_eq!(stream.observe_and_queue_close(1, "x", |_| None), None);
    assert_eq!(stream.forced_token_count(), 0);
    let mut stream = DecodeStream::new();
    stream.configure_governor(ReasoningGovernor::inside_think(PAIR_THINK, 1));
    assert_eq!(
        stream.observe_and_queue_close(1, "x", |_| Some(Vec::new())),
        None
    );
    assert_eq!(stream.forced_token_count(), 0);
}

fn assert_all_continue(actions: &[GovernorAction]) {
    assert!(
        actions.iter().all(|a| *a == GovernorAction::Continue),
        "unexpected force-close: {actions:?}"
    );
}

#[test]
fn natural_close_awaits_visible_answer_content() {
    let mut vocab = MockVocab::default();
    let mut gov = ReasoningGovernor::inside_think(PAIR_THINK, LARGE_BUDGET);
    assert!(!gov.awaits_answer_content(), "still reasoning");
    assert_all_continue(&feed(&mut gov, &mut vocab, "Let me think about this.\n"));
    assert!(!gov.awaits_answer_content());
    let close = vocab.id("</think>");
    assert_eq!(gov.observe(close, "</think>"), GovernorAction::Continue);
    assert!(!gov.is_reasoning());
    assert!(
        gov.awaits_answer_content(),
        "think closed with no answer yet"
    );
    assert_all_continue(&feed(&mut gov, &mut vocab, "\n\n"));
    assert!(gov.awaits_answer_content(), "whitespace is not an answer");
    assert_all_continue(&feed(&mut gov, &mut vocab, "Paris"));
    assert!(!gov.awaits_answer_content(), "visible text ends the wait");
    assert_all_continue(&feed(&mut gov, &mut vocab, "\n"));
    assert!(!gov.awaits_answer_content(), "never re-armed after content");
}

#[test]
fn close_marker_and_answer_text_in_one_token() {
    let mut gov = ReasoningGovernor::inside_think(PAIR_THINK, LARGE_BUDGET);
    assert_eq!(gov.observe(1, "hmm"), GovernorAction::Continue);
    assert_eq!(gov.observe(2, "</think>Paris"), GovernorAction::Continue);
    assert!(!gov.is_reasoning());
    assert!(
        !gov.awaits_answer_content(),
        "answer text arrived with the marker"
    );

    let mut gov = ReasoningGovernor::inside_think(PAIR_THINK, LARGE_BUDGET);
    assert_eq!(gov.observe(2, "</think>\n\n"), GovernorAction::Continue);
    assert!(gov.awaits_answer_content());
}

#[test]
fn split_close_marker_arms_the_answer_wait() {
    let mut gov = ReasoningGovernor::inside_think(PAIR_THINK, LARGE_BUDGET);
    assert_eq!(gov.observe(1, "done</thi"), GovernorAction::Continue);
    assert!(gov.is_reasoning());
    assert!(!gov.awaits_answer_content());
    assert_eq!(gov.observe(2, "nk>"), GovernorAction::Continue);
    assert!(!gov.is_reasoning());
    assert!(gov.awaits_answer_content());
}

#[test]
fn forced_close_waits_for_queued_marker_then_suppresses_until_content() {
    let mut vocab = MockVocab::default();
    let mut stream = DecodeStream::new();
    stream.configure_governor(ReasoningGovernor::inside_think(PAIR_THINK, 2));
    let first = vocab.id(" step");
    let second = vocab.id(" two");
    let mut encoder = std::mem::take(&mut vocab);
    assert_eq!(
        stream.observe_and_queue_close(first, " step", |s| Some(encoder.encode_template(s))),
        None
    );
    assert_eq!(
        stream.observe_and_queue_close(second, " two", |s| Some(encoder.encode_template(s))),
        Some(ForceCloseReason::Budget)
    );
    assert!(stream.forced_token_count() > 0);
    assert!(
        !stream.needs_post_think_eos_suppression(),
        "queued marker tokens are emitted before anything is sampled"
    );
    while stream.next_forced_token().is_some() {}
    assert!(
        stream.needs_post_think_eos_suppression(),
        "the first sampled token after a forced close must not end the turn"
    );
    assert_eq!(
        stream.observe(encoder.id("\n"), "\n"),
        GovernorAction::Continue
    );
    assert!(stream.needs_post_think_eos_suppression());
    assert_eq!(
        stream.observe(encoder.id("Answer"), "Answer"),
        GovernorAction::Continue
    );
    assert!(!stream.needs_post_think_eos_suppression());
}

#[test]
fn inert_unconfigured_and_direct_answers_never_suppress_end_of_turn() {
    let mut vocab = MockVocab::default();
    let mut inert = ReasoningGovernor::inert();
    assert_all_continue(&feed(&mut inert, &mut vocab, "</think>\n\n"));
    assert!(!inert.awaits_answer_content());

    let mut direct = ReasoningGovernor::awaiting_open(LARGE_BUDGET);
    assert_all_continue(&feed(&mut direct, &mut vocab, "\n\n\n\n\n"));
    assert!(!direct.is_reasoning());
    assert!(
        !direct.awaits_answer_content(),
        "no think block was ever opened"
    );

    let mut stream = DecodeStream::new();
    assert!(!stream.needs_post_think_eos_suppression(), "unconfigured");
    stream.configure_governor(ReasoningGovernor::inert());
    assert!(!stream.needs_post_think_eos_suppression());
}

#[test]
fn visible_answer_text_ignores_whitespace_and_think_markers() {
    for invisible in [
        "",
        " ",
        "\n\n",
        "\t",
        "</think>",
        "\n</think>\n\n",
        "<think>",
        "[THINK]",
        "[/THINK]\n",
    ] {
        assert!(!is_visible_answer_text(invisible), "{invisible:?}");
    }
    for visible in [
        "Paris",
        " a",
        "<tool_call>",
        "[1]",
        "</think>Paris",
        "<b>",
        "x</think>",
    ] {
        assert!(is_visible_answer_text(visible), "{visible:?}");
    }
}

#[test]
fn streaming_reasoning_cap_by_turn_kind_and_device() {
    let eight_b = 8_000_000_000;
    assert_eq!(
        streaming_reasoning_cap(false, eight_b, false),
        STREAMING_REASONING_CAP_CHAT
    );
    assert_eq!(
        streaming_reasoning_cap(false, eight_b, true),
        STREAMING_REASONING_CAP_TOOLS
    );
    assert_eq!(
        streaming_reasoning_cap(true, eight_b, true),
        STREAMING_REASONING_CAP_TOOLS,
        "small CPU-run models keep the tool cap"
    );
    assert_eq!(
        streaming_reasoning_cap(true, STREAMING_REASONING_HUGE_CPU_MIN_PARAMS, true),
        STREAMING_REASONING_CAP_HUGE_CPU
    );
    assert_eq!(
        streaming_reasoning_cap(false, STREAMING_REASONING_HUGE_CPU_MIN_PARAMS, false),
        STREAMING_REASONING_CAP_CHAT,
        "huge models streamed on the GPU use the chat cap"
    );
}
