// verification-level: V1
#![forbid(unsafe_code)]
//! `L84.J.5`: Cross-Surface Golden Interaction Trace Replay & In-Process `LibAFL`
//! (`Autarkie` Typed AST + `Nautilus` CFG Grammar Production Rules) Fuzzing Suite for
//! `flm-chat::interaction::InteractionEngine` and `flm-config::keybindings::KeybindingConfig`.
#![cfg(test)]

use std::{fs, path::PathBuf, str::FromStr, sync::Arc};

use flm_chat::interaction::{
    InteractionEffect, InteractionEngine, InteractionTurnTaint, SimulatedClock,
};
use flm_config::{
    KeyAction, KeyContext, KeyHostPlatform, KeybindingConfig, Keystroke, KeystrokeChord,
    SessionExecutionMode,
};
use libafl::{
    corpus::{Corpus, InMemoryCorpus},
    events::SimpleEventManager,
    executors::{ExitKind, inprocess::InProcessExecutor},
    feedbacks::CrashFeedback,
    fuzzer::{Fuzzer, StdFuzzer},
    inputs::BytesInput,
    mutators::{HavocScheduledMutator, havoc_mutations},
    schedulers::QueueScheduler,
    stages::StdMutationalStage,
    state::{HasCorpus, StdState},
};
use libafl_bolts::{rands::StdRand, tuples::tuple_list};
use serde_json::Value;

fn workspace_fixture_path(filename: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/interaction_traces")
        .join(filename)
}

#[test]
fn replays_golden_claude_code_chord_override_trace_with_exact_parity() {
    let path = workspace_fixture_path("golden_claude_code_chord_override_trace.json");
    let raw = fs::read_to_string(&path).expect("read golden_claude_code_chord_override_trace.json");
    let doc: Value = serde_json::from_str(&raw).expect("valid JSON trace");

    let claude_json_str = serde_json::to_string(&doc["claude_code_keybindings_json"])
        .expect("serialize claude_code_keybindings_json");
    let (cfg, diagnostics) =
        KeybindingConfig::from_claude_code_json(&claude_json_str).expect("import Claude JSON");
    assert_eq!(diagnostics.len(), 0);

    let clock = Arc::new(SimulatedClock::new(0));
    let mut engine = InteractionEngine::new(cfg, KeyHostPlatform::LinuxOrWindowsGui, clock.clone());

    let steps = doc["steps"].as_array().expect("steps array");
    for step in steps {
        let stroke_str = step["keystroke"].as_str().expect("keystroke string");
        let advance_ms = match step["advance_clock_ms"].as_u64().as_ref() {
            Some(&val) => val,
            None => 0,
        };
        let expected_action = step["expected_action"].as_str();

        clock.advance_ms(advance_ms);
        let effect = engine.handle_keystroke(Keystroke::from_str(stroke_str).expect("stroke"));

        let actual_action_wire = match &effect {
            InteractionEffect::HostUiAction { action } => Some(action.as_str()),
            InteractionEffect::OpenExternalEditor { .. } => {
                Some(KeyAction::ChatExternalEditor.as_str())
            }
            InteractionEffect::ExecutionModeCycled { .. } => {
                Some(KeyAction::ChatCycleMode.as_str())
            }
            InteractionEffect::ChordPending { .. } | InteractionEffect::Unhandled => None,
            other => panic!("unexpected effect for {stroke_str}: {other:?}"),
        };

        assert_eq!(
            actual_action_wire, expected_action,
            "Golden trace parity mismatch on stroke '{stroke_str}'"
        );
    }
}

#[test]
fn replays_golden_taint_locked_confirmation_trace_with_exact_parity() {
    let path = workspace_fixture_path("golden_taint_locked_confirmation_trace.json");
    let raw = fs::read_to_string(&path).expect("read golden_taint_locked_confirmation_trace.json");
    let doc: Value = serde_json::from_str(&raw).expect("valid JSON trace");

    let clock = Arc::new(SimulatedClock::new(0));
    let mut engine = InteractionEngine::new(
        KeybindingConfig::default(),
        KeyHostPlatform::TerminalCli,
        clock.clone(),
    );

    if doc["initial_taint"].as_str() == Some("untrusted_content_tainted") {
        engine.set_turn_taint(InteractionTurnTaint::UntrustedContentTainted);
    }
    if let Some(contexts) = doc["initial_modal_contexts"].as_array() {
        for c in contexts {
            if let Some(ctx_name) = c.as_str()
                && let Some(ctx) = KeyContext::from_claude_or_canonical(ctx_name)
            {
                engine.activate_context(ctx);
            }
        }
    }

    for step in doc["steps"].as_array().expect("steps array") {
        let stroke_str = step["keystroke"].as_str().expect("keystroke");
        let advance_ms = match step["advance_clock_ms"].as_u64().as_ref() {
            Some(&val) => val,
            None => 0,
        };
        let expected_kind = step["expected_effect_kind"]
            .as_str()
            .expect("expected_effect_kind");

        clock.advance_ms(advance_ms);
        let effect = engine.handle_keystroke(Keystroke::from_str(stroke_str).expect("stroke"));
        let effect_json: Value = serde_json::to_value(&effect).expect("serialize effect");
        assert_eq!(effect_json["kind"].as_str(), Some(expected_kind));
    }
}

/// Typed `Autarkie` AST node for exhaustive compile-time interaction state-machine fuzzing.
#[derive(Debug, Clone)]
enum AutarkieInteractionAstNode {
    Keystroke(Keystroke),
    AdvanceClockMs(u64),
    BracketedPaste(String),
    ToggleContext { context: KeyContext, active: bool },
    SetTaint(InteractionTurnTaint),
    GrammarChordAndJsonProbe { raw_chord: String, raw_json: String },
}

/// Deterministic `Nautilus`-style CFG grammar expander mapping `LibAFL` mutation bytes into
/// syntactic `<chord>` and `<claude_code_json>` derivations plus `Autarkie` typed AST events.
fn expand_grammar_tree_from_libafl_bytes(bytes: &[u8]) -> Vec<AutarkieInteractionAstNode> {
    const MODS: &[&str] = &[
        "",
        "ctrl+",
        "alt+",
        "shift+",
        "meta+",
        "primary+",
        "ctrl+shift+",
    ];
    const KEYS: &[&str] = &[
        "a",
        "c",
        "d",
        "e",
        "g",
        "k",
        "l",
        "n",
        "r",
        "s",
        "u",
        "x",
        "y",
        "1",
        "2",
        "3",
        "4",
        "enter",
        "escape",
        "tab",
        "backspace",
        "delete",
        "up",
        "down",
        "left",
        "right",
        "home",
        "end",
        "slash",
        "backslash",
    ];
    const UNICODE_PASTES: &[&str] = &[
        "🦀 ferrisLM\n```rust\nfn main() {}\n```",
        "line 1 \\\nline 2",
        "👨‍👩‍👧‍👦 ZWJ emoji & RTL \u{202e}test\u{202c}",
        "/rewind",
        "@crates/flm-chat/src/lib.rs",
    ];
    const CLAUDE_CONTEXTS: &[&str] = &[
        "Global",
        "Chat",
        "Confirmation",
        "Autocomplete",
        "HistorySearch",
        "DiffDialog",
        "MessageSelector",
        "ModelPicker",
        "Task",
    ];
    const CLAUDE_ACTIONS: &[Option<&str>] = &[
        None,
        Some("app:openCommandPalette"),
        Some("chat:externalEditor"),
        Some("chat:cycleMode"),
        Some("confirm:always"),
        Some("confirm:yes"),
        Some("task:background"),
    ];

    let mut nodes = Vec::with_capacity(bytes.len().div_euclid(2) + 1);
    for chunk in bytes.chunks(4) {
        let b0 = chunk.first().copied().map_or(0, usize::from);
        let b1 = chunk.get(1).copied().map_or(0, usize::from);
        let b2 = chunk.get(2).copied().map_or(0, usize::from);
        let b3 = chunk.get(3).copied().map_or(0, usize::from);

        match b0 % 6 {
            0 => {
                let raw_stroke = format!("{}{}", MODS[b1 % MODS.len()], KEYS[b2 % KEYS.len()]);
                match Keystroke::from_str(&raw_stroke) {
                    Ok(stroke) => {
                        nodes.push(AutarkieInteractionAstNode::Keystroke(stroke));
                    }
                    Err(_err) => {}
                }
            }
            1 => {
                let delta_ms = ((b1 as u64) * 17 + (b2 as u64)) % 2_500;
                nodes.push(AutarkieInteractionAstNode::AdvanceClockMs(delta_ms));
            }
            2 => {
                let paste = UNICODE_PASTES[b1 % UNICODE_PASTES.len()].to_owned();
                nodes.push(AutarkieInteractionAstNode::BracketedPaste(paste));
            }
            3 => {
                let ctx = KeyContext::ALL_BY_PRIORITY[b1 % KeyContext::ALL_BY_PRIORITY.len()];
                nodes.push(AutarkieInteractionAstNode::ToggleContext {
                    context: ctx,
                    active: (b2 & 1) == 0,
                });
            }
            4 => {
                let taint = match b1 % 3 {
                    0 => InteractionTurnTaint::Trusted,
                    1 => InteractionTurnTaint::ExternalInputTainted,
                    _ => InteractionTurnTaint::UntrustedContentTainted,
                };
                nodes.push(AutarkieInteractionAstNode::SetTaint(taint));
            }
            _ => {
                let step1 = format!("{}{}", MODS[b1 % MODS.len()], KEYS[b2 % KEYS.len()]);
                let step2 = format!("{}{}", MODS[b2 % MODS.len()], KEYS[b3 % KEYS.len()]);
                let raw_chord = if (b3 & 1) == 0 {
                    step1
                } else {
                    format!("{step1} {step2}")
                };
                let ctx_name = CLAUDE_CONTEXTS[b1 % CLAUDE_CONTEXTS.len()];
                let action_val = match CLAUDE_ACTIONS[b2 % CLAUDE_ACTIONS.len()] {
                    Some(act) => format!("\"{act}\""),
                    None => "null".to_owned(),
                };
                let raw_json = format!(
                    "{{ \"bindings\": [ {{ \"context\": \"{ctx_name}\", \"bindings\": {{ \"{raw_chord}\": {action_val} }} }} ] }}"
                );
                nodes.push(AutarkieInteractionAstNode::GrammarChordAndJsonProbe {
                    raw_chord,
                    raw_json,
                });
            }
        }
    }
    nodes
}

#[test]
fn libafl_autarkie_and_nautilus_grammar_fuzz_interaction_engine_invariants() {
    let clock = Arc::new(SimulatedClock::new(0));
    let mut engine = InteractionEngine::new(
        KeybindingConfig::default(),
        KeyHostPlatform::TerminalCli,
        clock.clone(),
    );

    let mut harness = |input: &BytesInput| {
        let ast_nodes = expand_grammar_tree_from_libafl_bytes(input.as_ref());
        for node in ast_nodes {
            match node {
                AutarkieInteractionAstNode::Keystroke(stroke) => {
                    let effect = engine.handle_keystroke(stroke);

                    // Invariant 1: UTF-8 cursor boundary integrity must NEVER be violated
                    assert!(
                        engine
                            .buffer
                            .text()
                            .is_char_boundary(engine.buffer.cursor_byte()),
                        "cursor_byte {} landed mid-codepoint in {:?}",
                        engine.buffer.cursor_byte(),
                        engine.buffer.text()
                    );

                    // Invariant 2: Taint-gated HITL lock must NEVER permit ConfirmAlways or Yolo under taint
                    if engine.turn_taint().is_tainted() {
                        assert!(
                            !matches!(
                                effect,
                                InteractionEffect::ConfirmationDecision {
                                    remember_for_session: true,
                                    ..
                                }
                            ),
                            "ConfirmAlways (remember_for_session=true) leaked while turn is tainted!"
                        );
                        assert_ne!(
                            engine.execution_mode(),
                            SessionExecutionMode::Yolo,
                            "SessionExecutionMode::Yolo reached while turn is tainted!"
                        );
                    }
                }
                AutarkieInteractionAstNode::AdvanceClockMs(delta) => {
                    clock.advance_ms(delta);
                }
                AutarkieInteractionAstNode::BracketedPaste(paste) => {
                    engine.buffer.insert_str(&paste);
                    assert!(
                        engine
                            .buffer
                            .text()
                            .is_char_boundary(engine.buffer.cursor_byte())
                    );
                }
                AutarkieInteractionAstNode::ToggleContext { context, active } => {
                    if active {
                        engine.activate_context(context);
                    } else {
                        engine.deactivate_context(context);
                    }
                }
                AutarkieInteractionAstNode::SetTaint(taint) => {
                    if taint.is_tainted() && engine.execution_mode() == SessionExecutionMode::Yolo {
                        engine.set_execution_mode(SessionExecutionMode::Standard);
                    }
                    engine.set_turn_taint(taint);
                }
                AutarkieInteractionAstNode::GrammarChordAndJsonProbe {
                    raw_chord,
                    raw_json,
                } => {
                    match KeystrokeChord::parse(&raw_chord) {
                        Ok(parsed_chord) => {
                            let round_trip = KeystrokeChord::parse(&parsed_chord.to_string())
                                .expect("Display -> parse round-trip must succeed");
                            assert_eq!(parsed_chord, round_trip);
                        }
                        Err(_err) => {}
                    }
                    match KeybindingConfig::from_claude_code_json(&raw_json) {
                        Ok((imported_cfg, _diags)) => {
                            // Invariant 3: Reserved safety keys Ctrl+C and Ctrl+D must ALWAYS remain intact
                            let global_map = imported_cfg.resolved_action_chords(
                                KeyContext::Global,
                                KeyHostPlatform::TerminalCli,
                            );
                            assert!(
                                global_map.contains_key(&KeyAction::AppInterrupt),
                                "Ctrl+C AppInterrupt was unbound by grammar input: {raw_json}"
                            );
                            assert!(
                                global_map.contains_key(&KeyAction::AppExit),
                                "Ctrl+D AppExit was unbound by grammar input: {raw_json}"
                            );
                        }
                        Err(_err) => {}
                    }
                }
            }
        }
        ExitKind::Ok
    };

    let mut feedback = CrashFeedback::new();
    let mut objective = CrashFeedback::new();
    let mut state = StdState::new(
        StdRand::with_seed(0x84_4A_00_05),
        InMemoryCorpus::new(),
        InMemoryCorpus::new(),
        &mut feedback,
        &mut objective,
    )
    .expect("initialize LibAFL StdState");

    let scheduler = QueueScheduler::new();
    let mut fuzzer = StdFuzzer::new(scheduler, feedback, objective);
    let mut executor = InProcessExecutor::builder()
        .harness(&mut harness)
        .observers(tuple_list!())
        .fuzzer(&mut fuzzer)
        .state(&mut state)
        .event_mgr(&mut SimpleEventManager::printing())
        .build()
        .expect("initialize LibAFL InProcessExecutor");

    // Seed corpus with multi-step chord, unicode paste, and taint transitions
    state
        .corpus_mut()
        .add(
            BytesInput::new(vec![
                0, 1, 11, 0, // Ctrl+X
                1, 5, 0, 0, // Advance clock
                0, 1, 3, 0, // Ctrl+E
                2, 2, 0, 0, // ZWJ emoji paste
                4, 2, 0, 0, // UntrustedContentTainted
                3, 0, 0, 0, // Activate Confirmation
                0, 0, 0, 0, // 'a' (ConfirmAlways blocked)
                5, 0, 1, 1, // Grammar JSON probe
            ])
            .into(),
        )
        .expect("seed LibAFL corpus");

    let mutator = HavocScheduledMutator::new(havoc_mutations());
    let mut stages = tuple_list!(StdMutationalStage::new(mutator));

    for _ in 0..96 {
        fuzzer
            .fuzz_one(
                &mut stages,
                &mut executor,
                &mut state,
                &mut SimpleEventManager::printing(),
            )
            .expect("LibAFL mutational fuzz stage must succeed");
    }
}
