//! Raw-mode terminal I/O backend, Kitty/bracketed-paste parser, and live session driver.
#![forbid(unsafe_code)]
use std::{
    collections::VecDeque,
    fs,
    io::{self, IsTerminal, Read, Write},
    path::PathBuf,
    process::Command,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use flm_chat::interaction::SimulatedClock;
use flm_config::{KeyCodeName, KeyModifiers, Keystroke};
/// Documentation.
pub const BRACKETED_PASTE_ENABLE: &str = "\x1b[?2004h";
/// Documentation.
pub const BRACKETED_PASTE_DISABLE: &str = "\x1b[?2004l";
/// Documentation.
pub const BRACKETED_PASTE_BEGIN: &str = "\x1b[200~";
/// Documentation.
pub const BRACKETED_PASTE_END: &str = "\x1b[201~";
/// Documentation.
pub const KITTY_KEYBOARD_ENABLE: &str = "\x1b[>1u";
/// Documentation.
pub const KITTY_KEYBOARD_DISABLE: &str = "\x1b[<u";
/// Documentation.
pub const PASTE_COLLAPSE_LINE_THRESHOLD: usize = 5;
/// Documentation.
pub const DEC_SYNC_OUTPUT_BEGIN: &str = "\x1b[?2026h";
/// Documentation.
pub const DEC_SYNC_OUTPUT_END: &str = "\x1b[?2026l";
/// Environment variable overriding the visual external prompt editor.
const ENV_VISUAL: &str = "VISUAL";
/// Environment variable overriding the fallback external prompt editor.
const ENV_EDITOR: &str = "EDITOR";
/// Platform-native default external editor when `VISUAL` / `EDITOR` are unset.
#[cfg(windows)]
const DEFAULT_EXTERNAL_EDITOR: &str = "notepad";
/// Platform-native default external editor when `VISUAL` / `EDITOR` are unset.
#[cfg(not(windows))]
const DEFAULT_EXTERNAL_EDITOR: &str = "vi";
/// Documentation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TerminalInputEvent {
    /// Documentation.
    Key(Keystroke),
    /// Documentation.
    BracketedPaste(String),
    /// Documentation.
    AdvanceClockMs(u64),
    /// Documentation.
    Eof,
}
fn plain_key(code: KeyCodeName) -> TerminalInputEvent {
    TerminalInputEvent::Key(Keystroke::new(KeyModifiers::default(), code))
}
/// Documentation.
pub trait TerminalIo: Send {
    /// Enter raw terminal mode.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if raw mode cannot be enabled.
    fn enter_raw_mode(&mut self) -> io::Result<()>;
    /// Leave raw terminal mode.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if raw mode cannot be restored.
    fn leave_raw_mode(&mut self) -> io::Result<()>;
    /// Documentation.
    fn is_raw_mode(&self) -> bool;
    /// Read the next terminal input event.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if reading from the input stream fails.
    fn next_event(&mut self) -> io::Result<TerminalInputEvent>;
    /// Render the composer frame.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if writing or flushing the frame fails.
    fn render_composer_frame(
        &mut self,
        buffer: &str,
        cursor_byte: usize,
        status_banner: Option<&str>,
    ) -> io::Result<()>;
}
/// Documentation.
#[derive(Debug)]
pub struct RawModeSessionGuard {
    active_flag: Arc<AtomicBool>,
}
impl RawModeSessionGuard {
    /// Enter raw mode and return an active session guard.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if entering raw mode fails.
    pub fn enter<T: TerminalIo + ?Sized>(
        io: &mut T,
        active_flag: Arc<AtomicBool>,
    ) -> io::Result<Self> {
        io.enter_raw_mode()?;
        active_flag.store(true, Ordering::SeqCst);
        Ok(Self { active_flag })
    }
    /// Leave raw mode explicitly and clear the session flag.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if leaving raw mode fails.
    pub fn leave<T: TerminalIo + ?Sized>(self, io: &mut T) -> io::Result<()> {
        io.leave_raw_mode()?;
        self.active_flag.store(false, Ordering::SeqCst);
        Ok(())
    }
}
impl Drop for RawModeSessionGuard {
    fn drop(&mut self) {
        self.active_flag.store(false, Ordering::SeqCst);
    }
}
/// Documentation.
#[must_use]
pub fn format_synchronized_redraw(content: &str) -> String {
    format!("{DEC_SYNC_OUTPUT_BEGIN}{content}{DEC_SYNC_OUTPUT_END}")
}
/// Documentation.
#[must_use]
pub fn format_composer_frame_redraw(
    buffer: &str,
    cursor_byte: usize,
    status_banner: Option<&str>,
) -> String {
    let body = match status_banner {
        Some(b) => format!("\r\x1b[2K[{b}]\n\x1b[2K>>> {buffer} (cursor={cursor_byte})"),
        None => format!("\r\x1b[2K>>> {buffer} (cursor={cursor_byte})"),
    };
    format_synchronized_redraw(&body)
}
/// Documentation.
#[derive(Debug)]
pub struct CrosstermTerminalIo<R = io::Stdin, W = io::Stdout> {
    reader: R,
    writer: W,
    pending_bytes: VecDeque<u8>,
    raw_mode_active: Arc<AtomicBool>,
    raw_mode_transitions: Vec<bool>,
    manage_os_tty: bool,
    #[cfg(windows)]
    saved_console_mode: Option<flm_common::host_os::WindowsSavedConsoleMode>,
    rendered_frames: Vec<(String, usize, Option<String>)>,
}
impl CrosstermTerminalIo<io::Stdin, io::Stdout> {
    /// Documentation.
    #[must_use]
    pub fn new_stdio() -> Self {
        let is_tty = io::stdin().is_terminal() && io::stdout().is_terminal();
        let mut io = Self::from_streams(io::stdin(), io::stdout());
        io.manage_os_tty = is_tty;
        io
    }
}
impl<R: Read + Send, W: Write + Send> CrosstermTerminalIo<R, W> {
    /// Documentation.
    pub fn from_streams(reader: R, writer: W) -> Self {
        Self {
            reader,
            writer,
            pending_bytes: VecDeque::new(),
            raw_mode_active: Arc::new(AtomicBool::new(false)),
            raw_mode_transitions: Vec::new(),
            manage_os_tty: false,
            #[cfg(windows)]
            saved_console_mode: None,
            rendered_frames: Vec::new(),
        }
    }

    /// Documentation.
    pub fn into_writer(self) -> W {
        self.writer
    }

    fn fill_buffer(&mut self) -> io::Result<usize> {
        let mut chunk = [0_u8; 256];
        let n = self.reader.read(&mut chunk)?;
        if let Some(read_bytes) = chunk.get(..n) {
            self.pending_bytes.extend(read_bytes);
        }
        Ok(n)
    }
    fn ensure_bytes(&mut self, min_len: usize) -> io::Result<()> {
        while self.pending_bytes.len() < min_len && self.fill_buffer()? > 0 {}
        Ok(())
    }
    fn starts_with_bytes(&self, prefix: &[u8]) -> bool {
        self.pending_bytes.len() >= prefix.len()
            && prefix
                .iter()
                .enumerate()
                .all(|(idx, &b)| self.pending_bytes.get(idx) == Some(&b))
    }
    fn consume_n(&mut self, count: usize) {
        for _ in 0..count {
            self.pending_bytes.pop_front();
        }
    }
    fn read_bracketed_paste(&mut self) -> io::Result<TerminalInputEvent> {
        let end_bytes = BRACKETED_PASTE_END.as_bytes();
        let mut collected = Vec::new();
        loop {
            self.ensure_bytes(end_bytes.len())?;
            if self.pending_bytes.is_empty() {
                break;
            }
            if self.starts_with_bytes(end_bytes) {
                self.consume_n(end_bytes.len());
                break;
            }
            if let Some(b) = self.pending_bytes.pop_front() {
                collected.push(b);
            }
        }
        Ok(TerminalInputEvent::BracketedPaste(
            String::from_utf8_lossy(&collected).into_owned(),
        ))
    }
    fn parse_csi_sequence(&mut self) -> io::Result<TerminalInputEvent> {
        let mut params = Vec::new();
        let mut final_byte: Option<u8> = None;
        while params.len() < 32 {
            if self.pending_bytes.is_empty() && self.fill_buffer()? == 0 {
                break;
            }
            let Some(b) = self.pending_bytes.pop_front() else {
                break;
            };
            if (0x40..=0x7e).contains(&b) {
                final_byte = Some(b);
                break;
            }
            params.push(b);
        }
        let param_str = String::from_utf8_lossy(&params);
        let key = match final_byte {
            Some(b'u') => decode_kitty_csi_u(&param_str),
            Some(b'A') => decode_modified_key(KeyCodeName::Up, &param_str),
            Some(b'B') => decode_modified_key(KeyCodeName::Down, &param_str),
            Some(b'C') => decode_modified_key(KeyCodeName::Right, &param_str),
            Some(b'D') => decode_modified_key(KeyCodeName::Left, &param_str),
            Some(b'H') => decode_modified_key(KeyCodeName::Home, &param_str),
            Some(b'F') => decode_modified_key(KeyCodeName::End, &param_str),
            Some(b'Z') => {
                let mut mods = KeyModifiers::default();
                mods.set_shift(true);
                Keystroke::new(mods, KeyCodeName::Tab)
            }
            Some(b'~') => match param_str.as_ref() {
                "3" => Keystroke::new(KeyModifiers::default(), KeyCodeName::Delete),
                "5" => Keystroke::new(KeyModifiers::default(), KeyCodeName::PageUp),
                "6" => Keystroke::new(KeyModifiers::default(), KeyCodeName::PageDown),
                _ => Keystroke::new(KeyModifiers::default(), KeyCodeName::Escape),
            },
            _ => Keystroke::new(KeyModifiers::default(), KeyCodeName::Escape),
        };
        Ok(TerminalInputEvent::Key(key))
    }
}
fn parse_u32_opt(raw: &str) -> Option<u32> {
    match raw.parse::<u32>() {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::trace!(error = %err, "invalid CSI parameter");
            None
        }
    }
}
const fn decode_xterm_modifier_mask(mod_param: u32) -> KeyModifiers {
    let bits = mod_param.saturating_sub(1);
    KeyModifiers {
        ctrl: (bits & 4) != 0,
        alt: (bits & 2) != 0,
        shift: (bits & 1) != 0,
        meta: (bits & 8) != 0,
        primary: false,
    }
}
fn decode_modified_key(code: KeyCodeName, param_str: &str) -> Keystroke {
    let mods = param_str
        .split(';')
        .nth(1)
        .and_then(parse_u32_opt)
        .map_or_else(KeyModifiers::default, decode_xterm_modifier_mask);
    Keystroke::new(mods, code)
}
fn decode_kitty_csi_u(param_str: &str) -> Keystroke {
    let mut parts = param_str.trim_start_matches(['>', '?', '=']).split(';');
    let codepoint = parts
        .next()
        .and_then(|s| s.split(':').next())
        .and_then(parse_u32_opt)
        .unwrap_or(27);
    let mods = parts
        .next()
        .and_then(|s| s.split(':').next())
        .and_then(parse_u32_opt)
        .map_or_else(KeyModifiers::default, decode_xterm_modifier_mask);
    let code = match codepoint {
        13 => KeyCodeName::Enter,
        9 => KeyCodeName::Tab,
        27 => KeyCodeName::Escape,
        127 | 8 => KeyCodeName::Backspace,
        32 => KeyCodeName::Space,
        cp => char::from_u32(cp).map_or(KeyCodeName::Escape, |ch| {
            KeyCodeName::Char(ch.to_ascii_lowercase())
        }),
    };
    Keystroke::new(mods, code)
}
impl<R: Read + Send, W: Write + Send> TerminalIo for CrosstermTerminalIo<R, W> {
    fn enter_raw_mode(&mut self) -> io::Result<()> {
        if self.manage_os_tty {
            #[cfg(windows)]
            match flm_common::host_os::enable_windows_raw_console_mode() {
                Ok(saved) => {
                    self.saved_console_mode = Some(saved);
                }
                Err(err) => {
                    tracing::debug!(error = %err, "Win32 console raw mode setup failed");
                }
            }
            #[cfg(not(windows))]
            if let Err(err) = Command::new("stty").args(["raw", "-echo"]).status() {
                tracing::debug!(error = %err, "stty raw -echo failed");
            }
        }
        self.writer
            .write_all(format!("{BRACKETED_PASTE_ENABLE}{KITTY_KEYBOARD_ENABLE}").as_bytes())?;
        self.writer.flush()?;
        self.raw_mode_active.store(true, Ordering::SeqCst);
        self.raw_mode_transitions.push(true);
        Ok(())
    }
    fn leave_raw_mode(&mut self) -> io::Result<()> {
        self.writer
            .write_all(format!("{KITTY_KEYBOARD_DISABLE}{BRACKETED_PASTE_DISABLE}").as_bytes())?;
        self.writer.flush()?;
        if self.manage_os_tty {
            #[cfg(windows)]
            if let Some(saved) = self.saved_console_mode.take()
                && let Err(err) = flm_common::host_os::restore_windows_console_mode(saved)
            {
                tracing::debug!(error = %err, "Win32 console raw mode restore failed");
            }
            #[cfg(not(windows))]
            if let Err(err) = Command::new("stty").arg("sane").status() {
                tracing::debug!(error = %err, "stty sane failed");
            }
        }
        self.raw_mode_active.store(false, Ordering::SeqCst);
        self.raw_mode_transitions.push(false);
        Ok(())
    }
    fn is_raw_mode(&self) -> bool {
        self.raw_mode_active.load(Ordering::SeqCst)
    }
    fn next_event(&mut self) -> io::Result<TerminalInputEvent> {
        self.ensure_bytes(1)?;
        if self.pending_bytes.is_empty() {
            return Ok(TerminalInputEvent::Eof);
        }
        let paste_begin = BRACKETED_PASTE_BEGIN.as_bytes();
        if self.pending_bytes.front() == Some(&0x1b) {
            self.ensure_bytes(paste_begin.len())?;
            if self.starts_with_bytes(paste_begin) {
                self.consume_n(paste_begin.len());
                return self.read_bracketed_paste();
            }
        }
        let Some(first) = self.pending_bytes.pop_front() else {
            return Ok(TerminalInputEvent::Eof);
        };
        match first {
            0x1b => {
                self.ensure_bytes(1)?;
                match self.pending_bytes.front().copied() {
                    Some(b'[') => {
                        self.pending_bytes.pop_front();
                        self.parse_csi_sequence()
                    }
                    Some(b) if b.is_ascii_graphic() => {
                        self.pending_bytes.pop_front();
                        let mut mods = KeyModifiers::default();
                        mods.set_alt(true);
                        Ok(TerminalInputEvent::Key(Keystroke::new(
                            mods,
                            KeyCodeName::Char((b as char).to_ascii_lowercase()),
                        )))
                    }
                    _ => Ok(plain_key(KeyCodeName::Escape)),
                }
            }
            b'\r' | b'\n' => Ok(plain_key(KeyCodeName::Enter)),
            b'\t' => Ok(plain_key(KeyCodeName::Tab)),
            0x7f | 0x08 => Ok(plain_key(KeyCodeName::Backspace)),
            b' ' => Ok(plain_key(KeyCodeName::Space)),
            ctrl @ 0x01..=0x1a => {
                let mut mods = KeyModifiers::default();
                mods.set_ctrl(true);
                Ok(TerminalInputEvent::Key(Keystroke::new(
                    mods,
                    KeyCodeName::Char((b'a' + (ctrl - 1)) as char),
                )))
            }
            byte => {
                let mut utf8_bytes = vec![byte];
                let width: usize = match byte {
                    0x00..=0x7f | 0x80..=0xbf | 0xf8..=0xff => 1,
                    0xc0..=0xdf => 2,
                    0xe0..=0xef => 3,
                    0xf0..=0xf7 => 4,
                };
                self.ensure_bytes(width.saturating_sub(1))?;
                for _ in 1..width {
                    if let Some(next_b) = self.pending_bytes.pop_front() {
                        utf8_bytes.push(next_b);
                    }
                }
                let ch = match std::str::from_utf8(&utf8_bytes) {
                    Ok(s) => s.chars().next().unwrap_or(byte as char),
                    Err(err) => {
                        tracing::trace!(error = %err, "non-utf8 byte");
                        byte as char
                    }
                };
                Ok(plain_key(KeyCodeName::Char(ch)))
            }
        }
    }
    /// Documentation.
    fn render_composer_frame(
        &mut self,
        buffer: &str,
        cursor_byte: usize,
        status_banner: Option<&str>,
    ) -> io::Result<()> {
        let owned_banner = status_banner.map(str::to_owned);
        self.rendered_frames
            .push((buffer.to_owned(), cursor_byte, owned_banner));
        let formatted = format_composer_frame_redraw(buffer, cursor_byte, status_banner);
        self.writer.write_all(formatted.as_bytes())?;
        self.writer.flush()
    }
}
/// Documentation.
#[derive(Debug)]
pub struct ScriptedMemoryTerminalIo {
    events: VecDeque<TerminalInputEvent>,
    clock: Arc<SimulatedClock>,
    raw_mode_active: Arc<AtomicBool>,
    raw_mode_transitions: Vec<bool>,
    rendered_frames: Vec<(String, usize, Option<String>)>,
    rendered_sync_buffers: Vec<String>,
}
impl ScriptedMemoryTerminalIo {
    /// Documentation.
    pub fn new(
        events: impl IntoIterator<Item = TerminalInputEvent>,
        clock: Arc<SimulatedClock>,
    ) -> Self {
        Self {
            events: events.into_iter().collect(),
            clock,
            raw_mode_active: Arc::new(AtomicBool::new(false)),
            raw_mode_transitions: Vec::new(),
            rendered_frames: Vec::new(),
            rendered_sync_buffers: Vec::new(),
        }
    }
    /// Documentation.
    #[must_use]
    pub fn raw_mode_flag(&self) -> Arc<AtomicBool> {
        self.raw_mode_active.clone()
    }
    /// Documentation.
    #[must_use]
    pub fn rendered_sync_buffers(&self) -> &[String] {
        &self.rendered_sync_buffers
    }
    /// Documentation.
    #[must_use]
    pub fn raw_mode_transitions(&self) -> &[bool] {
        &self.raw_mode_transitions
    }
}
impl TerminalIo for ScriptedMemoryTerminalIo {
    fn enter_raw_mode(&mut self) -> io::Result<()> {
        self.raw_mode_active.store(true, Ordering::SeqCst);
        self.raw_mode_transitions.push(true);
        Ok(())
    }
    fn leave_raw_mode(&mut self) -> io::Result<()> {
        self.raw_mode_active.store(false, Ordering::SeqCst);
        self.raw_mode_transitions.push(false);
        Ok(())
    }
    fn is_raw_mode(&self) -> bool {
        self.raw_mode_active.load(Ordering::SeqCst)
    }
    fn next_event(&mut self) -> io::Result<TerminalInputEvent> {
        while let Some(ev) = self.events.pop_front() {
            if let TerminalInputEvent::AdvanceClockMs(delta) = ev {
                self.clock.advance_ms(delta);
                continue;
            }
            return Ok(ev);
        }
        Ok(TerminalInputEvent::Eof)
    }
    /// Documentation.
    fn render_composer_frame(
        &mut self,
        buffer: &str,
        cursor_byte: usize,
        status_banner: Option<&str>,
    ) -> io::Result<()> {
        let owned_banner = status_banner.map(str::to_owned);
        self.rendered_frames
            .push((buffer.to_owned(), cursor_byte, owned_banner));
        let redraw = format_composer_frame_redraw(buffer, cursor_byte, status_banner);
        self.rendered_sync_buffers.push(redraw);
        Ok(())
    }
}
/// Documentation.
#[derive(Debug, Clone, Default)]
pub struct ExternalEditorRunner {
    /// Documentation.
    pub editor_command_override: Option<(String, Vec<String>)>,
}
impl ExternalEditorRunner {
    /// Documentation.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            editor_command_override: None,
        }
    }
    /// Documentation.
    pub fn with_command(program: impl Into<String>, args: Vec<String>) -> Self {
        Self {
            editor_command_override: Some((program.into(), args)),
        }
    }
    fn resolve_command(&self) -> (String, Vec<String>) {
        if let Some((prog, args)) = &self.editor_command_override {
            return (prog.clone(), args.clone());
        }
        let raw = [ENV_VISUAL, ENV_EDITOR]
            .into_iter()
            .find_map(|k| match std::env::var(k) {
                Ok(v) if !v.trim().is_empty() => Some(v),
                Ok(_) => None,
                Err(err) => {
                    tracing::trace!(error = %err, key = %k, "env var unset");
                    None
                }
            })
            .unwrap_or_else(|| DEFAULT_EXTERNAL_EDITOR.to_owned());
        let mut parts = raw.split_whitespace();
        let prog = parts.next().unwrap_or(DEFAULT_EXTERNAL_EDITOR).to_owned();
        let args = parts.map(str::to_owned).collect();
        (prog, args)
    }
    /// Open the draft in an external editor, temporarily leaving raw mode.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if spawning the editor, reading the temporary file, or toggling raw mode fails.
    pub fn edit_draft<T: TerminalIo + ?Sized>(
        &self,
        terminal: &mut T,
        initial_draft: &str,
    ) -> io::Result<String> {
        let was_raw = terminal.is_raw_mode();
        if was_raw {
            terminal.leave_raw_mode()?;
        }
        let edit_result = self.run_editor_on_temp_file(initial_draft);
        if was_raw {
            terminal.enter_raw_mode()?;
        }
        edit_result
    }
    fn run_editor_on_temp_file(&self, initial_draft: &str) -> io::Result<String> {
        let temp_dir = tempfile::tempdir()?;
        let file_path: PathBuf = temp_dir.path().join("ferrislm_prompt.md");
        fs::write(&file_path, initial_draft.as_bytes())?;
        let (prog, args) = self.resolve_command();
        let status = Command::new(&prog)
            .args(&args)
            .arg(file_path.as_os_str())
            .status()?;
        if !status.success() {
            return Err(io::Error::other(format!(
                "external editor '{prog}' exited with non-zero status: {status}"
            )));
        }
        fs::read_to_string(&file_path)
    }
}
pub mod raw_terminal_session;
pub use raw_terminal_session::*;

#[cfg(test)]
mod default_editor_tests {
    use super::DEFAULT_EXTERNAL_EDITOR;

    #[test]
    fn platform_default_external_editor_is_native() {
        #[cfg(windows)]
        assert_eq!(DEFAULT_EXTERNAL_EDITOR, "notepad");
        #[cfg(not(windows))]
        assert_eq!(DEFAULT_EXTERNAL_EDITOR, "vi");
    }
}
