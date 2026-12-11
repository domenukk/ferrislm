//! Streaming terminal markdown renderer and tool braille spinners.
//!
//! All markdown rendering goes through `flm-markdown`: [`StreamingMarkdown`] splits the
//! streamed assistant text into blocks that no later delta can change — each rendered exactly
//! once through [`render_ansi`] — and a pending tail that is held back until its block closes
//! (a code fence is therefore never shown half-highlighted) or until
//! [`TerminalMarkdownStreamer::finish`] runs. `<think>…</think>` spans and the backend's native
//! reasoning channel bypass markdown: they are written as dimmed raw text between a header line
//! and an elapsed-time footer.
//!
//! Colour follows [`ColorMode`]. [`ColorMode::Auto`] honours `NO_COLOR`, `CLICOLOR_FORCE` and
//! whether stdout is a terminal (see [`resolve_stdout_color`]); with colour off the output
//! contains no escape byte at all.

use std::{
    io::{self, IsTerminal},
    mem,
    time::{Duration, Instant},
};

use flm_markdown::{
    ColorMode, DEFAULT_RENDER_WIDTH, MdBlock, MdDocument, RenderOptions, StreamingMarkdown,
    ansi::{
        SGR_BOLD, SGR_FG_BRIGHT_BLACK, SGR_FG_CYAN, SGR_FG_GREEN, SGR_FG_RED, SGR_NONE, SGR_RESET,
    },
    color_mode_from_env, render_ansi,
};

/// The 10 standard braille spinner animation frames.
pub const BRAILLE_SPINNER_FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Frame used if the frame table were ever empty; keeps [`BrailleSpinner::frame`] total.
const FALLBACK_SPINNER_FRAME: &str = "⠋";

const THINK_TAG_OPEN: &str = "<think>";
const THINK_TAG_CLOSE: &str = "</think>";
/// Tags the content stream is scanned for. A chunk ending in a proper prefix of one of them is
/// held back until the next chunk decides whether it is a tag.
const THINK_TAGS: [&str; 2] = [THINK_TAG_OPEN, THINK_TAG_CLOSE];
/// First character of every think tag.
const TAG_START: char = '<';
const THINK_ICON_PREFIX: &str = "💭 Thinking";
const ELLIPSIS: &str = "...";
const TOOL_CALL_LABEL: &str = "Executing tool:";
const TOOL_OK_GLYPH: &str = "✔";
const TOOL_OK_LABEL: &str = "Tool succeeded";
const TOOL_ERR_GLYPH: &str = "✖";
const TOOL_ERR_LABEL: &str = "Tool failed";
const MILLIS_PER_SECOND: f64 = 1000.0;

/// Resolves a colour mode for stdout.
///
/// Explicit modes are returned unchanged; [`ColorMode::Auto`] consults `NO_COLOR`,
/// `CLICOLOR_FORCE` and whether stdout is a terminal via [`color_mode_from_env`].
#[must_use]
pub fn resolve_stdout_color(mode: ColorMode) -> ColorMode {
    match mode {
        ColorMode::Auto => color_mode_from_env(io::stdout().is_terminal()),
        resolved @ (ColorMode::Always | ColorMode::Never) => resolved,
    }
}

/// Escape sequences for the chrome this module draws itself (think header/footer, tool lines).
///
/// Every field is empty when colour is off, mirroring `AnsiTheme::plain`, so such output has no
/// escape byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ChromeStyles {
    dim: &'static str,
    bold: &'static str,
    accent: &'static str,
    ok: &'static str,
    err: &'static str,
    reset: &'static str,
}

impl ChromeStyles {
    const PLAIN: Self = Self {
        dim: SGR_NONE,
        bold: SGR_NONE,
        accent: SGR_NONE,
        ok: SGR_NONE,
        err: SGR_NONE,
        reset: SGR_NONE,
    };

    const COLORED: Self = Self {
        dim: SGR_FG_BRIGHT_BLACK,
        bold: SGR_BOLD,
        accent: SGR_FG_CYAN,
        ok: SGR_FG_GREEN,
        err: SGR_FG_RED,
        reset: SGR_RESET,
    };

    /// Styles for a colour mode, resolving [`ColorMode::Auto`] against stdout.
    fn for_mode(mode: ColorMode) -> Self {
        match resolve_stdout_color(mode) {
            ColorMode::Always => Self::COLORED,
            ColorMode::Never | ColorMode::Auto => Self::PLAIN,
        }
    }

    /// Wraps `text` in `style` plus a reset, or returns it unchanged when either is empty.
    fn paint(&self, style: &str, text: &str) -> String {
        if style.is_empty() || text.is_empty() {
            return text.to_owned();
        }
        format!("{style}{text}{}", self.reset)
    }
}

/// State of braille spinner animation for executing tools.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BrailleSpinner {
    frame_index: usize,
    color: ColorMode,
}

impl BrailleSpinner {
    /// Creates a spinner at frame 0 whose colour follows the environment ([`ColorMode::Auto`]).
    #[must_use]
    pub const fn new() -> Self {
        Self::with_color(ColorMode::Auto)
    }

    /// Creates a spinner at frame 0 with an explicit colour mode.
    #[must_use]
    pub const fn with_color(color: ColorMode) -> Self {
        Self {
            frame_index: 0,
            color,
        }
    }

    fn styles(&self) -> ChromeStyles {
        ChromeStyles::for_mode(self.color)
    }

    /// Returns the braille glyph for the specified frame index.
    #[must_use]
    pub fn frame(&self, index: usize) -> &'static str {
        let len = BRAILLE_SPINNER_FRAMES.len();
        if len == 0 {
            return FALLBACK_SPINNER_FRAME;
        }
        BRAILLE_SPINNER_FRAMES
            .get(index % len)
            .copied()
            .unwrap_or(FALLBACK_SPINNER_FRAME)
    }

    /// Returns the current braille frame.
    #[must_use]
    pub fn current_frame(&self) -> &'static str {
        self.frame(self.frame_index)
    }

    /// Advances the spinner by one frame and returns the glyph that was current before.
    pub fn tick(&mut self) -> &'static str {
        let frame = self.current_frame();
        self.frame_index = (self.frame_index + 1) % BRAILLE_SPINNER_FRAMES.len().max(1);
        frame
    }

    /// Formats a tool execution progress line with the active braille spinner frame.
    #[must_use]
    pub fn render_tool_call(&self, tool_name: &str, args_preview: Option<&str>) -> String {
        let styles = self.styles();
        let frame = self.current_frame();
        let args = args_preview.map(str::trim).filter(|args| !args.is_empty());
        let tail = args.map_or_else(|| ELLIPSIS.to_owned(), |args| format!("({args}){ELLIPSIS}"));
        let mut line = styles.paint(styles.accent, &format!("{frame} {TOOL_CALL_LABEL} "));
        line.push_str(&styles.paint(styles.bold, tool_name));
        line.push_str(&styles.paint(styles.accent, &tail));
        line
    }

    /// Formats a tool completion outcome line with duration and status indicator.
    #[must_use]
    pub fn render_tool_result(
        &self,
        ok: bool,
        tool_name: &str,
        duration: Option<Duration>,
        preview: &str,
    ) -> String {
        let styles = self.styles();
        let (style, glyph, label) = if ok {
            (styles.ok, TOOL_OK_GLYPH, TOOL_OK_LABEL)
        } else {
            (styles.err, TOOL_ERR_GLYPH, TOOL_ERR_LABEL)
        };
        let dur_str = duration.map_or_else(String::new, |d| {
            format!(" [{:.0}ms]", d.as_secs_f64() * MILLIS_PER_SECOND)
        });
        let name_str = if tool_name.trim().is_empty() {
            String::new()
        } else {
            format!(" ({tool_name})")
        };
        if preview.trim().is_empty() {
            styles.paint(style, &format!("{glyph} {label}{name_str}{dur_str}"))
        } else {
            let head = styles.paint(style, &format!("{glyph} {label}{name_str}{dur_str}:"));
            format!("{head} {preview}")
        }
    }
}

/// Which kind of thinking section, if any, is currently open.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ThinkSection {
    /// Content flows through the markdown stream.
    #[default]
    None,
    /// Inside an inline `<think>…</think>` span of the content stream.
    Tagged,
    /// The backend's native reasoning channel is streaming.
    Reasoning,
}

/// Incremental streaming markdown formatter backed by `flm-markdown`, with think timers.
#[derive(Debug)]
pub struct TerminalMarkdownStreamer {
    /// Layout width and *resolved* colour mode (never [`ColorMode::Auto`]).
    options: RenderOptions,
    styles: ChromeStyles,
    stream: StreamingMarkdown,
    /// Committed blocks of `stream` that were already written out.
    rendered_blocks: usize,
    /// Whether a block was written since the last section break (controls the blank separator).
    emitted_block: bool,
    /// Trailing text that may still turn out to be a think tag.
    tag_buffer: String,
    think_section: ThinkSection,
    /// Whether the last think character written was a line terminator.
    think_at_line_start: bool,
    think_start: Option<Instant>,
    think_elapsed_override: Option<Duration>,
    spinner: BrailleSpinner,
}

impl Default for TerminalMarkdownStreamer {
    fn default() -> Self {
        Self::new()
    }
}

impl TerminalMarkdownStreamer {
    /// Creates a streamer at [`DEFAULT_RENDER_WIDTH`] whose colour follows the environment.
    #[must_use]
    pub fn new() -> Self {
        Self::with_options(RenderOptions {
            width: DEFAULT_RENDER_WIDTH,
            color: ColorMode::Auto,
        })
    }

    /// Creates a streamer with an explicit layout width and colour mode.
    ///
    /// [`ColorMode::Auto`] is resolved once, here, through [`resolve_stdout_color`].
    #[must_use]
    pub fn with_options(options: RenderOptions) -> Self {
        let color = resolve_stdout_color(options.color);
        Self {
            options: RenderOptions {
                width: options.width,
                color,
            },
            styles: ChromeStyles::for_mode(color),
            stream: StreamingMarkdown::new(),
            rendered_blocks: 0,
            emitted_block: false,
            tag_buffer: String::new(),
            think_section: ThinkSection::None,
            think_at_line_start: true,
            think_start: None,
            think_elapsed_override: None,
            spinner: BrailleSpinner::with_color(color),
        }
    }

    /// Sets an explicit thinking duration override (useful for deterministic tests).
    pub const fn set_elapsed_override(&mut self, duration: Duration) {
        self.think_elapsed_override = Some(duration);
    }

    /// Accesses the underlying braille spinner.
    #[must_use]
    pub const fn spinner(&self) -> &BrailleSpinner {
        &self.spinner
    }

    /// Mutable reference to the underlying braille spinner.
    pub const fn spinner_mut(&mut self) -> &mut BrailleSpinner {
        &mut self.spinner
    }

    /// Formats the footer line that closes a thinking section with its elapsed time.
    #[must_use]
    pub fn render_think_header(&self, elapsed: Duration) -> String {
        let text = format!(
            "{THINK_ICON_PREFIX} ({:.1}s){ELLIPSIS}",
            elapsed.as_secs_f64()
        );
        format!("{}\n", self.styles.paint(self.styles.dim, &text))
    }

    fn render_think_opening(&self) -> String {
        let text = format!("{THINK_ICON_PREFIX}{ELLIPSIS}");
        format!("{}\n", self.styles.paint(self.styles.dim, &text))
    }

    fn compute_think_elapsed(&self) -> Duration {
        match (self.think_elapsed_override, self.think_start) {
            (Some(elapsed), _) => elapsed,
            (None, Some(start)) => start.elapsed(),
            (None, None) => Duration::ZERO,
        }
    }

    /// Processes an incremental content delta chunk from LLM streaming.
    ///
    /// Returns the text to write now: markdown blocks that just closed (rendered once) plus any
    /// think-section chrome. Text whose block is still open is held back until the block closes
    /// or [`Self::finish`] runs.
    #[must_use]
    pub fn process_chunk(&mut self, chunk: &str) -> String {
        let mut out = String::new();
        if self.think_section == ThinkSection::Reasoning {
            self.close_think_section(&mut out);
        }
        self.tag_buffer.push_str(chunk);
        let held = held_tag_prefix_len(&self.tag_buffer);
        let emit_len = self.tag_buffer.len().saturating_sub(held);
        let emit: String = self.tag_buffer.drain(..emit_len).collect();
        self.consume_text(&emit, &mut out);
        out
    }

    /// Processes an incremental reasoning delta chunk (e.g. the `DeepSeek-R1` reasoning channel).
    #[must_use]
    pub fn process_reasoning_chunk(&mut self, reasoning: &str) -> String {
        let mut out = String::new();
        if self.think_section != ThinkSection::Reasoning {
            self.end_content_flow(&mut out);
            self.think_section = ThinkSection::Reasoning;
            self.think_start = Some(Instant::now());
            self.think_at_line_start = true;
            out.push_str(&self.render_think_opening());
        }
        self.write_think_text(reasoning, &mut out);
        out
    }

    /// Flushes everything still pending — a held tag prefix, an open think section and open
    /// markdown blocks — and resets the streamer for the next message.
    #[must_use]
    pub fn finish(&mut self) -> String {
        let mut out = String::new();
        self.end_content_flow(&mut out);
        if self.think_section == ThinkSection::Reasoning {
            self.close_think_section(&mut out);
        }
        self.emitted_block = false;
        out
    }

    /// Writes out everything the content stream still holds — a held tag prefix, an open
    /// `<think>` span and pending markdown — so a new section can start on a clean line.
    fn end_content_flow(&mut self, out: &mut String) {
        let held = mem::take(&mut self.tag_buffer);
        self.consume_text(&held, out);
        if self.think_section == ThinkSection::Tagged {
            self.close_think_section(out);
        }
        self.flush_markdown(out);
    }

    /// Routes text to the markdown stream or the think section, switching on think tags.
    fn consume_text(&mut self, text: &str, out: &mut String) {
        let mut rest = text;
        while !rest.is_empty() {
            let tag = match self.think_section {
                ThinkSection::Tagged => THINK_TAG_CLOSE,
                ThinkSection::None | ThinkSection::Reasoning => THINK_TAG_OPEN,
            };
            let Some((before, after)) = rest.split_once(tag) else {
                self.emit_segment(rest, out);
                return;
            };
            self.emit_segment(before, out);
            if self.think_section == ThinkSection::Tagged {
                self.close_think_section(out);
            } else {
                self.open_think_section(out);
            }
            rest = after;
        }
    }

    fn emit_segment(&mut self, text: &str, out: &mut String) {
        if text.is_empty() {
            return;
        }
        match self.think_section {
            ThinkSection::Tagged | ThinkSection::Reasoning => self.write_think_text(text, out),
            ThinkSection::None => self.push_markdown(text, out),
        }
    }

    fn write_think_text(&mut self, text: &str, out: &mut String) {
        if text.is_empty() {
            return;
        }
        out.push_str(&self.styles.paint(self.styles.dim, text));
        self.think_at_line_start = text.ends_with('\n');
    }

    /// Starts a tagged think section: closes the markdown flow so far, then writes the header.
    fn open_think_section(&mut self, out: &mut String) {
        self.flush_markdown(out);
        self.think_section = ThinkSection::Tagged;
        self.think_start = Some(Instant::now());
        self.think_at_line_start = true;
        out.push_str(&self.render_think_opening());
    }

    /// Ends the open think section (tagged or reasoning channel) with the elapsed-time footer.
    fn close_think_section(&mut self, out: &mut String) {
        if !self.think_at_line_start {
            out.push('\n');
        }
        let elapsed = self.compute_think_elapsed();
        out.push_str(&self.render_think_header(elapsed));
        self.think_section = ThinkSection::None;
        self.think_start = None;
        self.think_at_line_start = true;
        self.emitted_block = false;
    }

    /// Feeds text to the markdown stream and writes any block that just became final.
    fn push_markdown(&mut self, text: &str, out: &mut String) {
        self.stream.push(text);
        let committed = self.stream.committed();
        let Some(fresh) = committed.get(self.rendered_blocks..) else {
            return;
        };
        if fresh.is_empty() {
            return;
        }
        let doc = MdDocument::new(fresh.to_vec());
        self.rendered_blocks = committed.len();
        self.write_document(&doc, out);
    }

    /// Writes a rendered document, separated from the previous block by a blank line.
    fn write_document(&mut self, doc: &MdDocument, out: &mut String) {
        if doc.is_empty() {
            return;
        }
        if self.emitted_block {
            out.push('\n');
        }
        out.push_str(&render_ansi(doc, &self.options));
        self.emitted_block = true;
    }

    /// Renders everything still pending in the markdown stream and starts a fresh one.
    fn flush_markdown(&mut self, out: &mut String) {
        let stream = mem::take(&mut self.stream);
        let remaining: Vec<MdBlock> = stream
            .finish()
            .blocks
            .into_iter()
            .skip(self.rendered_blocks)
            .collect();
        self.rendered_blocks = 0;
        self.write_document(&MdDocument::new(remaining), out);
    }
}

/// Byte length of the longest suffix of `text` that is a proper prefix of a think tag, i.e. the
/// text that must wait for the next chunk before it can be classified.
fn held_tag_prefix_len(text: &str) -> usize {
    let Some(start) = text.rfind(TAG_START) else {
        return 0;
    };
    let Some(suffix) = text.get(start..) else {
        return 0;
    };
    let is_partial_tag = THINK_TAGS
        .iter()
        .any(|tag| tag.len() > suffix.len() && tag.starts_with(suffix));
    if is_partial_tag { suffix.len() } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_prefix_covers_partial_tags_only() {
        assert_eq!(held_tag_prefix_len("text <thi"), 4);
        assert_eq!(held_tag_prefix_len("text </thin"), 6);
        assert_eq!(held_tag_prefix_len("a <"), 1);
        assert_eq!(held_tag_prefix_len("<think>"), 0);
        assert_eq!(held_tag_prefix_len("a < b"), 0);
        assert_eq!(held_tag_prefix_len("x<y<thi"), 4);
        assert_eq!(held_tag_prefix_len("plain"), 0);
        assert_eq!(held_tag_prefix_len(""), 0);
    }

    #[test]
    fn plain_styles_have_no_escapes() {
        let streamer = TerminalMarkdownStreamer::with_options(RenderOptions {
            width: DEFAULT_RENDER_WIDTH,
            color: ColorMode::Never,
        });
        let header = streamer.render_think_header(Duration::from_millis(1500));
        assert_eq!(header, "💭 Thinking (1.5s)...\n");
        assert!(!streamer.render_think_opening().contains('\u{1b}'));
    }

    #[test]
    fn explicit_modes_resolve_to_themselves() {
        assert_eq!(resolve_stdout_color(ColorMode::Always), ColorMode::Always);
        assert_eq!(resolve_stdout_color(ColorMode::Never), ColorMode::Never);
        assert_ne!(resolve_stdout_color(ColorMode::Auto), ColorMode::Auto);
    }
}
