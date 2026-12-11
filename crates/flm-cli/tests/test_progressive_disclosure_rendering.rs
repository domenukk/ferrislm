// verification-level: V5
//! Integration tests for Three-Tier Progressive Disclosure rendering (`L134.A.1`).
#![cfg(test)]

pub use flm_cli::tui_views;
use tui_views::{
    ActiveTurnStickyFooter, ExplorationStepKind, MAX_NORMAL_TURN_VISIBLE_LINES, ModalInspectionTab,
    ProgressiveDisclosureKeyEvent, ProgressiveDisclosureTier, TIER1_FAILED_STDERR_EXPAND_LINES,
    TIER1_ROLLING_SHELL_TAIL_LINES, TIER2_INLINE_OUTPUT_TAIL_LINES, Tier1ExplorationGroup,
    Tier1FileEditCard, Tier1ShellExecutionCard, Tier1SubagentMiniCard, Tier1ThinkingHeader,
    TuiProgressiveDisclosureWorkbench, TurnChangesSummaryBanner, TurnProgressiveTrajectoryView,
    extract_thinking_topic,
};

fn sample_turn_view() -> TurnProgressiveTrajectoryView {
    let output_lines: Vec<String> = (1..=20).map(|i| format!("output line #{i}")).collect();
    TurnProgressiveTrajectoryView {
        tier: ProgressiveDisclosureTier::Tier1Compact,
        thinking_expanded: false,
        active_modal_tab: ModalInspectionTab::Diff,
        focused_subagent_index: 0,
        undo_count: 0,
        redo_count: 0,
        exploration: Some(Tier1ExplorationGroup {
            files_read: 5,
            patterns_searched: 2,
            duration_ms: 1100,
            active_reading_path: None,
            active_line_range: None,
        }),
        thinking: Some(Tier1ThinkingHeader {
            reasoning_text: "<think>
# Checking Windows path rules
Inspecting verbatim prefixes.
Verifying symlink containment.
Confirming Job Object cleanup."
                .to_owned(),
            duration_ms: 1800,
            token_count: 142,
            is_active: false,
        }),
        file_edits: vec![Tier1FileEditCard {
            path: "crates/flm-cli/src/cmd/chat.rs".to_owned(),
            added_lines: 18,
            removed_lines: 4,
            formatter_name: Some("rustfmt".to_owned()),
            lsp_error_count: 0,
            diff_preview_lines: vec![
                "@@ -600,4 +600,18 @@".to_owned(),
                "-let old_mode = false;".to_owned(),
                "+let progressive_tier = ProgressiveDisclosureTier::Tier1Compact;".to_owned(),
                "+let sticky_footer = true;".to_owned(),
            ],
        }],
        shell_commands: vec![Tier1ShellExecutionCard {
            command: "cargo test".to_owned(),
            duration_ms: 300,
            exit_code: Some(0),
            stdout_lines: vec!["running 4 tests".to_owned(), "test result: ok.".to_owned()],
            stderr_lines: Vec::new(),
        }],
        subagents: vec![
            Tier1SubagentMiniCard {
                index: 1,
                role_title: "Windows Researcher".to_owned(),
                model_badge: "flash".to_owned(),
                step_number: 3,
                active_tool: "shell: cargo check".to_owned(),
                is_running: true,
            },
            Tier1SubagentMiniCard {
                index: 2,
                role_title: "Test Verifier".to_owned(),
                model_badge: "flash".to_owned(),
                step_number: 2,
                active_tool: "shell: cargo test".to_owned(),
                is_running: true,
            },
        ],
        unified_diff: "--- a/crates/flm-cli/src/cmd/chat.rs
+++ b/crates/flm-cli/src/cmd/chat.rs
@@ -600,4 +600,18 @@
-let old_mode = false;
+let progressive_tier = ProgressiveDisclosureTier::Tier1Compact;"
            .to_owned(),
        output_lines,
        raw_json:
            r#"{"tool":"edit_file","path":"crates/flm-cli/src/cmd/chat.rs","added":18,"removed":4}"#
                .to_owned(),
        sticky_footer: ActiveTurnStickyFooter {
            agent_profile: "build".to_owned(),
            wave_index: 2,
            completed_tools: 2,
            total_tools: 3,
            added_lines: 18,
            removed_lines: 4,
            duration_ms: 2100,
            active_subagents: 2,
            tok_per_sec: 68.4,
            context_utilization_pct: 11,
            folded_step_count: 7,
        },
        changes_banner: Some(TurnChangesSummaryBanner {
            modified_files: 2,
            added_lines: 34,
            removed_lines: 8,
        }),
        final_answer: Some(
            "Implemented the Three-Tier Progressive Disclosure renderer.
All tests pass."
                .to_owned(),
        ),
    }
}

#[test]
fn test_tier1_single_line_status_pills_and_visible_line_budget() {
    let view = sample_turn_view();
    let workbench = TuiProgressiveDisclosureWorkbench::new(view.clone(), false);

    // Verify normal turn visible lines stay strictly <= 4
    let visible_lines = workbench.tier1_visible_lines();
    assert!(
        visible_lines.len() <= MAX_NORMAL_TURN_VISIBLE_LINES,
        "Expected <= 4 visible lines in Tier 1, got {}: {visible_lines:?}",
        visible_lines.len()
    );
    assert_eq!(MAX_NORMAL_TURN_VISIBLE_LINES, 4);

    // Check individual status pills and coalesced exploration header
    let exp = view.exploration.as_ref().expect("exploration present");
    assert_eq!(
        exp.format_status_pill(),
        "Read 5 files · Searched 2 patterns"
    );
    assert!(
        exp.format_coalesced_pill()
            .contains("▸ Explored 5 files · Searched 2 patterns (1.1s)  [Ctrl+O to expand]")
    );

    let edit = &view.file_edits[0];
    assert_eq!(
        edit.format_status_pill(),
        "Edited crates/flm-cli/src/cmd/chat.rs (+18 -4)"
    );
    assert_eq!(
        edit.format_compact_card(false),
        "✎ Edited crates/flm-cli/src/cmd/chat.rs (+18 -4) · ✓ rustfmt · ✓ LSP: 0 errors"
    );

    let shell = &view.shell_commands[0];
    assert_eq!(shell.format_status_pill(), "Ran cargo test (0.3s, exit 0)");
    assert!(
        shell
            .format_tier1_view(false)
            .contains("✓ $ cargo test (0.3s)")
    );

    assert_eq!(
        Tier1SubagentMiniCard::format_running_count_pill(2),
        "2 subagents running"
    );
    assert_eq!(
        view.subagents[0].format_mini_card(),
        "▣ Subagent #1 · Windows Researcher [flash] · Step 3 · ⠋ shell: cargo check  [Ctrl+X ↓ Inspect]"
    );
    assert_eq!(
        ExplorationStepKind::from_tool_name("read_file"),
        Some(ExplorationStepKind::ReadFile)
    );
    assert_eq!(
        ExplorationStepKind::from_tool_name("grep"),
        Some(ExplorationStepKind::SearchPattern)
    );
}

#[test]
fn test_tier1b_thinking_topic_extraction_and_auto_collapse() {
    let topic = extract_thinking_topic(
        "<think>
**Checking Windows path rules**
More details",
    );
    assert_eq!(topic, "Checking Windows path rules");

    let active_thinking = Tier1ThinkingHeader {
        reasoning_text: "<think>
# Checking Windows path rules
Line 1
Line 2
Line 3
Line 4"
            .to_owned(),
        duration_ms: 1400,
        token_count: 98,
        is_active: true,
    };
    let active_rendered = active_thinking.format_header();
    assert!(active_rendered.starts_with("⠋ Thinking: Checking Windows path rules… (1.4s)"));
    assert_eq!(active_rendered.lines().count(), 1 + 3);

    let mut collapsed_thinking = active_thinking;
    collapsed_thinking.is_active = false;
    collapsed_thinking.duration_ms = 1800;
    collapsed_thinking.token_count = 142;
    assert_eq!(
        collapsed_thinking.format_header(),
        "▸ Thought · Checking Windows path rules (1.8s · 142 tok)  [Alt+T to view]"
    );
}

#[test]
fn test_tier1c_shell_rolling_tail_and_failed_stderr_auto_expansion() {
    let running_shell = Tier1ShellExecutionCard {
        command: "cargo build".to_owned(),
        duration_ms: 500,
        exit_code: None,
        stdout_lines: (1..=8).map(|i| format!("compiling crate #{i}")).collect(),
        stderr_lines: Vec::new(),
    };
    let running_rendered = running_shell.format_tier1_view(false);
    // Header + 5 rolling tail lines
    assert_eq!(
        running_rendered.lines().count(),
        1 + TIER1_ROLLING_SHELL_TAIL_LINES
    );
    assert!(running_rendered.contains("compiling crate #8"));
    assert!(!running_rendered.contains("compiling crate #2"));

    let failed_shell = Tier1ShellExecutionCard {
        command: "cargo test --locked".to_owned(),
        duration_ms: 1200,
        exit_code: Some(101),
        stdout_lines: vec!["running 10 tests".to_owned()],
        stderr_lines: (1..=20).map(|i| format!("error line #{i}")).collect(),
    };
    let failed_rendered_ansi = failed_shell.format_tier1_view(true);
    assert_eq!(
        failed_rendered_ansi.lines().count(),
        1 + TIER1_FAILED_STDERR_EXPAND_LINES
    );
    assert!(failed_rendered_ansi.contains("[31m  │ error line #6[0m"));
    assert!(failed_rendered_ansi.contains("[31m  │ error line #20[0m"));
    assert!(!failed_rendered_ansi.contains("error line #5"));
}

#[test]
fn test_tier2_inline_expansion_and_tier3_fullscreen_modal_workflow() {
    let view = sample_turn_view();
    let mut workbench = TuiProgressiveDisclosureWorkbench::new(view, false);

    // Press Ctrl+O -> transitions to Tier 2 inline expansion
    let tier2_frame = workbench.on_key(ProgressiveDisclosureKeyEvent::CtrlO);
    assert_eq!(
        workbench.view.tier,
        ProgressiveDisclosureTier::Tier2InlineExpanded
    );
    assert!(tier2_frame.contains("Reasoning:"));
    assert!(tier2_frame.contains("Unified Diff:"));
    assert!(tier2_frame.contains(&format!(
        "Last {TIER2_INLINE_OUTPUT_TAIL_LINES} Output Lines (12 shown):"
    )));
    assert!(tier2_frame.contains("output line #9"));
    assert!(tier2_frame.contains("output line #20"));
    assert!(!tier2_frame.contains("output line #8"));
    assert!(tier2_frame.contains(
        "⠋ [Wave 2 · 2/3 tools] · Subagents: 2 active · Local GPU: 68.4 tok/s · Context: 11%"
    ));
    assert!(tier2_frame.contains(
        "[Esc] Stop  [Ctrl+O] Details (7 folded)  [Alt+T] Thoughts  [Ctrl+B] Background  [Enter] Steer"
    ));
    assert!(tier2_frame.contains("│ [build] · 3 tools · +18 -4 · 2.1s"));

    // Press Enter -> transitions to Tier 3 full-screen inspection modal
    let tier3_diff_frame = workbench.on_key(ProgressiveDisclosureKeyEvent::Enter);
    assert_eq!(
        workbench.view.tier,
        ProgressiveDisclosureTier::Tier3FullscreenModal
    );
    assert!(tier3_diff_frame.contains("*[1] Diff*"));
    assert!(tier3_diff_frame.contains("[2] Full Output"));
    assert!(tier3_diff_frame.contains("[3] Subagent Tree"));
    assert!(tier3_diff_frame.contains("[4] Raw JSON"));
    assert!(
        tier3_diff_frame
            .contains("+let progressive_tier = ProgressiveDisclosureTier::Tier1Compact;")
    );
    assert!(tier3_diff_frame.contains("✎ Modified 2 files (+34 -8) · [Ctrl+X U] Undo · [Diff]"));
    assert!(
        tier3_diff_frame.contains("┃ Implemented the Three-Tier Progressive Disclosure renderer.")
    );
    assert!(tier3_diff_frame.ends_with("│ [build] · 3 tools · +18 -4 · 2.1s"));

    // Switch across [2] Full Output, [3] Subagent Tree, and [4] Raw JSON
    let tier3_output_frame = workbench.on_key(ProgressiveDisclosureKeyEvent::Tab2);
    assert!(tier3_output_frame.contains("*[2] Full Output*"));
    assert!(tier3_output_frame.contains("output line #1"));
    assert!(tier3_output_frame.contains("output line #20"));

    let tier3_tree_frame = workbench.on_key(ProgressiveDisclosureKeyEvent::Tab3);
    assert!(tier3_tree_frame.contains("*[3] Subagent Tree*"));
    assert!(tier3_tree_frame.contains("Windows Researcher"));

    let tier3_json_frame = workbench.on_key(ProgressiveDisclosureKeyEvent::Tab4);
    assert!(tier3_json_frame.contains("*[4] Raw JSON*"));
    assert!(tier3_json_frame.contains(r#""tool":"edit_file""#));

    // Subagent focus navigation (Ctrl+X Down / Right / Left / Up) and Undo/Redo (Ctrl+X U / R)
    workbench.on_key(ProgressiveDisclosureKeyEvent::CtrlXDown);
    assert_eq!(workbench.view.focused_subagent_index, 1);
    workbench.on_key(ProgressiveDisclosureKeyEvent::CtrlXRight);
    assert_eq!(workbench.view.focused_subagent_index, 2);
    workbench.on_key(ProgressiveDisclosureKeyEvent::CtrlXLeft);
    assert_eq!(workbench.view.focused_subagent_index, 1);
    workbench.on_key(ProgressiveDisclosureKeyEvent::CtrlXUp);
    assert_eq!(workbench.view.focused_subagent_index, 0);

    workbench.on_key(ProgressiveDisclosureKeyEvent::CtrlXUndo);
    assert_eq!(workbench.view.undo_count, 1);
    workbench.on_key(ProgressiveDisclosureKeyEvent::CtrlXRedo);
    assert_eq!(workbench.view.redo_count, 1);
}
