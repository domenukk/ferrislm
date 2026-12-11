// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for the `flm-markdown`-backed terminal streamer and braille tool spinners.
//!
//! Verifies:
//! - All 10 braille spinner frames cycle and format tool call/result banners.
//! - Fence tokens resolve through `flm_markdown::highlight::resolve_syntax`.
//! - A fenced Rust block gets keyword-coloured spans under `ColorMode::Always` and the same
//!   input produces zero escape bytes under `NO_COLOR=1`.
//! - A GFM table renders with aligned columns.
//! - A code block split across chunk boundaries is held back until its fence closes.
//! - `<think>...</think>` streaming blocks emit dimmed ANSI styling and elapsed timer headers.
//! - DeepSeek-style native reasoning channel streaming transitions into content with timer headers.
//! - End-to-end integration of `TerminalMarkdownStreamer` and `BrailleSpinner` within `TurnDriver`.
#![cfg(test)]

use std::{env, error::Error, process::Command, sync::Arc, time::Duration};

use flm_agent::{
    BackendCaps, GenerationHandle, InferenceBackend, NextEventFuture, TokenCount, TokenEvent,
};
use flm_chat::{ChatApp, ChatConfig, DEFAULT_MODEL_NAME, ModelStatus, PresetId, UserInput};
use flm_cli::{
    BRAILLE_SPINNER_FRAMES, BrailleSpinner, TerminalMarkdownStreamer,
    cmd::turn_driver::{InputLineFuture, RenderStyle, ToolNoiseMode, TurnDriveOutcome, TurnDriver},
    resolve_stdout_color,
};
use flm_markdown::{
    ColorMode, DEFAULT_RENDER_WIDTH, NO_COLOR_ENV, RenderOptions,
    ansi::{SGR_BOLD_MAGENTA, SGR_FG_BRIGHT_BLACK},
    resolve_syntax,
};

const EXPECTED_BRAILLE_FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const OVERRIDE_ELAPSED_MILLIS: u64 = 1200;
const TEST_ELAPSED_HEADER: &str = "💭 Thinking (1.2s)...";
const ESCAPE: char = '\u{1b}';
/// Set by the parent test process on the child that runs under `NO_COLOR=1`.
const NO_COLOR_CHILD_ENV: &str = "FLM_TEST_NO_COLOR_CHILD";
const NO_COLOR_TEST_NAME: &str = "test_no_color_env_disables_every_escape";
const RUST_FENCE_INPUT: &str =
    "Intro line.\n\n```rust\nfn main() {\n    let x = 42;\n}\n```\n\nDone.\n";
const TABLE_INPUT: &str = "| Name | Qty |\n|:-----|----:|\n| apple | 1 |\n| kiwi fruit | 20 |\n";
const TABLE_BAR: char = '│';

fn streamer_with(color: ColorMode) -> TerminalMarkdownStreamer {
    TerminalMarkdownStreamer::with_options(RenderOptions {
        width: DEFAULT_RENDER_WIDTH,
        color,
    })
}

fn render_all(streamer: &mut TerminalMarkdownStreamer, chunks: &[&str]) -> String {
    let mut output = String::new();
    for chunk in chunks {
        output.push_str(&streamer.process_chunk(chunk));
    }
    output.push_str(&streamer.finish());
    output
}

fn bar_columns(line: &str) -> Vec<usize> {
    line.chars()
        .enumerate()
        .filter(|(_, ch)| *ch == TABLE_BAR)
        .map(|(column, _)| column)
        .collect()
}

#[test]
fn test_braille_spinner_frames_and_progression() {
    assert_eq!(
        BRAILLE_SPINNER_FRAMES, EXPECTED_BRAILLE_FRAMES,
        "BRAILLE_SPINNER_FRAMES must define the 10 standard frames"
    );

    let mut spinner = BrailleSpinner::with_color(ColorMode::Always);
    assert_eq!(spinner.current_frame(), "⠋");

    for (index, expected) in EXPECTED_BRAILLE_FRAMES.iter().enumerate() {
        assert_eq!(spinner.frame(index), *expected);
    }

    // Verify tick cycles through all 10 frames and loops back
    for expected in EXPECTED_BRAILLE_FRAMES {
        let frame = spinner.tick();
        assert_eq!(frame, *expected);
    }
    assert_eq!(
        spinner.current_frame(),
        "⠋",
        "spinner must wrap back to frame 0 after 10 ticks"
    );

    // Verify tool call rendering with arguments
    let call_line = spinner.render_tool_call("grep_search", Some("path: 'src/'"));
    assert!(call_line.contains("⠋"));
    assert!(call_line.contains("grep_search"));
    assert!(call_line.contains("path: 'src/'"));
    assert!(call_line.contains(ESCAPE), "colour on must style the line");

    // Verify tool call rendering without arguments
    let call_bare = spinner.render_tool_call("list_dir", None);
    assert!(call_bare.contains("⠋"));
    assert!(call_bare.contains("list_dir"));

    // Verify tool result rendering (success and failure)
    let dur = Duration::from_millis(35);
    let ok_res = spinner.render_tool_result(true, "grep_search", Some(dur), "found 3 hits");
    assert!(ok_res.contains("Tool succeeded"));
    assert!(ok_res.contains("grep_search"));
    assert!(ok_res.contains("[35ms]"));
    assert!(ok_res.contains("found 3 hits"));

    let err_res = spinner.render_tool_result(false, "run_cmd", None, "exit code 1");
    assert!(err_res.contains("Tool failed"));
    assert!(err_res.contains("run_cmd"));
    assert!(err_res.contains("exit code 1"));

    // With colour off the same lines carry no escape byte at all.
    let plain = BrailleSpinner::with_color(ColorMode::Never);
    let plain_call = plain.render_tool_call("grep_search", Some("path: 'src/'"));
    let plain_res = plain.render_tool_result(false, "run_cmd", Some(dur), "exit code 1");
    assert!(!plain_call.contains(ESCAPE), "{plain_call:?}");
    assert!(!plain_res.contains(ESCAPE), "{plain_res:?}");
    assert!(plain_res.contains("Tool failed (run_cmd) [35ms]: exit code 1"));
}

#[test]
fn test_fence_tokens_resolve_through_flm_markdown() {
    for token in ["rust", "rs", "python", "py", "bash", "sh", "json"] {
        assert!(
            resolve_syntax(token).is_some(),
            "fence token {token:?} must resolve to a bundled syntax"
        );
    }
    assert!(resolve_syntax("no-such-language").is_none());
    assert!(
        resolve_syntax("text").is_none(),
        "explicit plain-text tokens must not highlight"
    );
}

#[test]
fn test_rust_fence_is_keyword_coloured_when_colour_is_on() {
    let mut streamer = streamer_with(ColorMode::Always);
    let output = render_all(&mut streamer, &[RUST_FENCE_INPUT]);

    let keyword_span = format!("{SGR_BOLD_MAGENTA}fn");
    assert!(
        output.contains(&keyword_span),
        "expected a keyword-coloured `fn` span in {output:?}"
    );
    assert!(output.contains("Intro line."));
    assert!(output.contains("42"));
    assert!(output.contains("Done."));
}

/// Runs the assertions in a child process so `NO_COLOR=1` is really in the environment.
#[test]
fn test_no_color_env_disables_every_escape() -> Result<(), Box<dyn Error>> {
    if env::var_os(NO_COLOR_CHILD_ENV).is_some() {
        assert_eq!(
            env::var(NO_COLOR_ENV)?,
            "1",
            "child must run with NO_COLOR=1"
        );
        assert_eq!(resolve_stdout_color(ColorMode::Auto), ColorMode::Never);
        let mut streamer = TerminalMarkdownStreamer::new();
        let output = render_all(&mut streamer, &[RUST_FENCE_INPUT]);
        assert!(
            !output.contains(ESCAPE),
            "NO_COLOR output must be escape-free: {output:?}"
        );
        assert!(output.contains("fn main() {"));
        return Ok(());
    }

    // Explicit `Never` must be escape-free in this process as well.
    let mut plain = streamer_with(ColorMode::Never);
    let plain_output = render_all(&mut plain, &[RUST_FENCE_INPUT]);
    assert!(!plain_output.contains(ESCAPE), "{plain_output:?}");
    assert!(plain_output.contains("fn main() {"));

    let status = Command::new(env::current_exe()?)
        .arg(NO_COLOR_TEST_NAME)
        .arg("--exact")
        .env(NO_COLOR_ENV, "1")
        .env(NO_COLOR_CHILD_ENV, "1")
        .status()?;
    assert!(status.success(), "NO_COLOR child test failed: {status}");
    Ok(())
}

#[test]
fn test_gfm_table_renders_aligned_columns() {
    let mut streamer = streamer_with(ColorMode::Never);
    let output = render_all(&mut streamer, &[TABLE_INPUT]);
    let lines: Vec<&str> = output.lines().collect();

    let first_width = lines.first().map_or(0, |line| line.chars().count());
    assert!(first_width > 0, "table must render: {output:?}");
    assert!(
        lines.iter().all(|line| line.chars().count() == first_width),
        "every table line must have the same width: {output}"
    );

    let content_lines: Vec<&str> = lines
        .iter()
        .copied()
        .filter(|line| {
            ["Name", "apple", "kiwi fruit"]
                .iter()
                .any(|c| line.contains(c))
        })
        .collect();
    assert_eq!(content_lines.len(), 3, "{output}");
    let columns: Vec<Vec<usize>> = content_lines.iter().map(|l| bar_columns(l)).collect();
    assert!(
        columns.windows(2).all(|pair| pair.first() == pair.get(1)),
        "column separators must line up: {output}"
    );
    assert!(
        columns.first().is_some_and(|cols| cols.len() == 3),
        "two columns need three separators: {output}"
    );
}

/// Removes CSI escape sequences (`ESC [ … <final byte>`) so content assertions do not depend on
/// where the highlighter places its colour spans (`fn` and `main` are coloured separately).
fn strip_ansi(text: &str) -> String {
    let mut plain = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == ESCAPE && chars.peek() == Some(&'[') {
            // Consume the introducer and every parameter byte up to the alphabetic final byte.
            for next in chars.by_ref() {
                if next.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            plain.push(ch);
        }
    }
    plain
}

#[test]
fn test_streaming_code_block_held_until_fence_closes() {
    let mut streamer = streamer_with(ColorMode::Always);
    let mut output = String::new();

    output.push_str(&streamer.process_chunk("Here is some Rust code:\n\n```"));
    output.push_str(&streamer.process_chunk("rust\nfn main() {\n"));
    output.push_str(&streamer.process_chunk("    let x = 42;\n"));
    output.push_str(&streamer.process_chunk("    // calculate next\n"));
    let held = strip_ansi(&output);
    assert!(
        !held.contains("fn main"),
        "an open fence must not be rendered yet: {output:?}"
    );
    assert!(!held.contains("calculate next"));

    output.push_str(&streamer.process_chunk("}\n```"));
    assert!(
        !strip_ansi(&output).contains("fn main"),
        "the closing fence needs its line terminator first: {output:?}"
    );

    output.push_str(&streamer.process_chunk("\n\nAll finished!\n"));
    let rendered = strip_ansi(&output);
    assert!(
        rendered.contains("fn main() {"),
        "a closed fence must render once the next block starts: {output:?}"
    );
    assert!(output.contains(&format!("{SGR_BOLD_MAGENTA}fn")));
    assert!(rendered.contains("// calculate next"));
    assert!(
        !rendered.contains("All finished!"),
        "the trailing paragraph is still open: {output:?}"
    );

    output.push_str(&streamer.finish());
    let finished = strip_ansi(&output);
    assert!(finished.contains("Here is some Rust code:"));
    assert!(finished.contains("All finished!"));
    assert_eq!(
        finished.matches("fn main() {").count(),
        1,
        "committed blocks render exactly once: {output:?}"
    );
}

#[test]
fn test_streaming_think_block_with_timer_headers_and_dim_styling() {
    let mut streamer = streamer_with(ColorMode::Always);
    streamer.set_elapsed_override(Duration::from_millis(OVERRIDE_ELAPSED_MILLIS));

    let chunks = [
        "Thinking about your question.\n<thi",
        "nk>\nFirst, consider edge cases.\n",
        "Second, verify boundary constraints.\n</th",
        "ink>\nThe final answer is 42.\n",
    ];
    let output = render_all(&mut streamer, &chunks);

    assert!(
        output.contains("💭 Thinking..."),
        "must emit initial thinking header: {output:?}"
    );
    assert!(
        output.contains(SGR_FG_BRIGHT_BLACK),
        "thinking content must be dimmed: {output:?}"
    );
    assert!(
        output.contains("First, consider edge cases."),
        "thinking content must be preserved"
    );
    assert!(
        output.contains(TEST_ELAPSED_HEADER),
        "must emit formatted elapsed timer header: expected {TEST_ELAPSED_HEADER} in {output}"
    );
    assert!(
        output.contains("Thinking about your question."),
        "text before the think tag must be rendered: {output:?}"
    );
    assert!(
        output.contains("The final answer is 42."),
        "subsequent response text must be rendered"
    );
    assert!(
        !output.contains("<think>") && !output.contains("</think>"),
        "tags themselves are never shown: {output:?}"
    );
}

#[test]
fn test_streaming_native_reasoning_channel() {
    let mut streamer = streamer_with(ColorMode::Always);
    streamer.set_elapsed_override(Duration::from_millis(OVERRIDE_ELAPSED_MILLIS));

    let reasoning_chunks = ["Analyzing problem space...\n", "Deriving formula.\n"];

    let mut output = String::new();
    for r in &reasoning_chunks {
        output.push_str(&streamer.process_reasoning_chunk(r));
    }

    assert!(output.contains("💭 Thinking..."));
    assert!(output.contains("Analyzing problem space..."));
    assert!(output.contains(SGR_FG_BRIGHT_BLACK));

    // Transitioning from reasoning channel to content delta emits elapsed timer header
    let content_chunks = ["Result is ready:\n```json\n{\"ok\": true}\n```\n"];
    for c in &content_chunks {
        output.push_str(&streamer.process_chunk(c));
    }
    output.push_str(&streamer.finish());

    assert!(output.contains(TEST_ELAPSED_HEADER), "{output:?}");
    assert!(output.contains("Result is ready:"));
    assert!(
        output.contains("json"),
        "code label must name the fence: {output:?}"
    );
    assert!(output.contains("true"));
}

#[derive(Debug)]
struct MockGenHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl GenerationHandle for MockGenHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }
    fn abort(&mut self) {}
}

#[derive(Debug)]
struct MockBackend {
    caps: BackendCaps,
    events: std::sync::Mutex<Vec<Vec<TokenEvent>>>,
}

impl MockBackend {
    fn new(events: Vec<Vec<TokenEvent>>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: flm_agent::ExecutionPath::Mock,
            },
            events: std::sync::Mutex::new(events),
        }
    }
}

impl InferenceBackend for MockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: flm_agent::GenerateRequest) -> flm_agent::GenerateFuture<'_> {
        let mut guard = self
            .events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let evs = if guard.is_empty() {
            vec![TokenEvent::Content("Done.".to_owned()), TokenEvent::Finish]
        } else {
            guard.remove(0)
        };
        drop(guard);
        let handle: Box<dyn GenerationHandle> = Box::new(MockGenHandle {
            events: evs.into_iter(),
        });
        Box::pin(async move { Ok(handle) })
    }
}

fn answer_dummy() -> InputLineFuture {
    Box::pin(async { None })
}

#[tokio::test]
async fn test_turn_driver_integration_with_markdown_and_spinners() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let mock_backend = Arc::new(MockBackend::new(vec![vec![
        TokenEvent::Content("<think>\nThinking about hello world\n</think>\n".to_owned()),
        TokenEvent::Content("```rust\nfn hello() {\n    let x = 1;\n}\n```\n".to_owned()),
        TokenEvent::Finish,
    ]]));

    let mut cfg = ChatConfig::new(dir.path());
    cfg.auto_title = false;
    cfg.agent_config.sandbox.app_local_root = dir.path().to_string_lossy().to_string();

    let app = ChatApp::open(cfg, mock_backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let conv_id = app.create(PresetId::assistant()).await?;
    let mut stream = app
        .send(conv_id, UserInput::text("Show hello world in rust."))
        .await?;

    let driver = TurnDriver {
        app: &app,
        style: RenderStyle::Chat,
        read_input_line: answer_dummy,
        noise_mode: ToolNoiseMode::Compact,
    };

    let outcome = tokio::time::timeout(
        Duration::from_secs(5),
        driver.drive(&mut stream, std::future::pending::<()>),
    )
    .await?;

    assert_eq!(outcome, TurnDriveOutcome::Completed);
    Ok(())
}

#[test]
fn test_streamer_renders_math_2d_matrices_alerts_and_ascii_art() {
    let mut streamer = streamer_with(ColorMode::Always);
    let chunks = [
        "# CLI Math & Diagrams\n\nRelation $x_1 + x_2 = y_1 * y_2$ and \\(\\alpha + \\beta \\leq \\gamma\\).\n\n",
        "$$I_2 = \\begin{pmatrix} 1 & 0 \\\\ 0 & 1 \\end{pmatrix}$$\n\n",
        "> [!TIP]\n> Use `flm chat` for interactive sessions.\n\n",
        "+-------+     +-------+\n| Input | --> | Model |\n+-------+     +-------+\n",
    ];
    let coloured = render_all(&mut streamer, &chunks);
    let plain = strip_ansi(&coloured);

    assert!(plain.contains("Relation x₁ + x₂ = y₁ · y₂ and α + β ≤ γ."));
    assert!(plain.contains("⎛ 1  0 ⎞"));
    assert!(plain.contains("I₂ = ⎝ 0  1 ⎠"));
    assert!(plain.contains("│ 💡 Tip") && !plain.contains("[!TIP]"));
    assert!(plain.contains("▸ ascii"));
    assert!(plain.contains("│ | Input | --> | Model |"));
}
