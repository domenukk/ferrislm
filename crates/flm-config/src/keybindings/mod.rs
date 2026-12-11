#![forbid(unsafe_code)]
//! Unified keyboard interaction and `[keybindings]` configuration.
//!
//! Includes the lossless Claude Code `keybindings.json` 17->7 context importer, safety locks,
//! and multiplexer environment diagnostics (`docs/design/user_control_plane.md` §11, `Track L84.J.1`).

use std::{collections::BTreeMap, fmt, str::FromStr};

use serde::{Deserialize, Serialize};

use crate::error::ConfigError;

/// Default multi-key chord timeout in milliseconds (`ctrl+x` -> `ctrl+e`).
pub const DEFAULT_CHORD_TIMEOUT_MS: u64 = 1_000;

/// Default double-tap window in milliseconds (`escape escape` -> `/rewind`).
pub const DEFAULT_DOUBLE_TAP_WINDOW_MS: u64 = 400;

/// Default double-`Ctrl+C` force-exit window in milliseconds (`2000 ms`).
pub const DEFAULT_DOUBLE_SIGINT_EXIT_WINDOW_MS: u64 = 2_000;

/// Default Vim / modal editor leader key (`"<Space>"`).
pub const DEFAULT_LEADER_KEY: &str = "<Space>";

/// Explicit string literal used in `agent.toml` to unbind a default keybinding.
pub const UNBOUND_SPEC_STR: &str = "none";

mod keybindings_actions;
pub use keybindings_actions::{KeyAction, KeyContext, KeyHostPlatform};

/// Normalized modifier flags for a single keystroke.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
pub struct KeyModifiers {
    /// Whether `Control` (`ctrl`) is active.
    #[serde(default)]
    pub ctrl: bool,
    /// Whether `Alt` / `Option` (`alt` / `opt`) is active.
    #[serde(default)]
    pub alt: bool,
    /// Whether `Shift` (`shift`) is active.
    #[serde(default)]
    pub shift: bool,
    /// Whether `Meta` / `Command` / `Super` (`meta` / `cmd` / `super`) is active.
    #[serde(default)]
    pub meta: bool,
    /// Whether the platform-adaptive primary modifier (`primary` / `mod`) is active.
    #[serde(default)]
    pub primary: bool,
}

impl KeyModifiers {
    /// Returns `true` if `Control` (`ctrl`) is set.
    #[must_use]
    pub const fn ctrl(self) -> bool {
        self.ctrl
    }

    /// Sets or clears the `Control` (`ctrl`) modifier flag.
    pub const fn set_ctrl(&mut self, enabled: bool) {
        self.ctrl = enabled;
    }

    /// Returns `true` if `Alt` / `Option` (`alt` / `opt`) is set.
    #[must_use]
    pub const fn alt(self) -> bool {
        self.alt
    }

    /// Sets or clears the `Alt` / `Option` (`alt` / `opt`) modifier flag.
    pub const fn set_alt(&mut self, enabled: bool) {
        self.alt = enabled;
    }

    /// Returns `true` if `Shift` (`shift`) is set.
    #[must_use]
    pub const fn shift(self) -> bool {
        self.shift
    }

    /// Sets or clears the `Shift` (`shift`) modifier flag.
    pub const fn set_shift(&mut self, enabled: bool) {
        self.shift = enabled;
    }

    /// Returns `true` if `Meta` / `Command` / `Super` (`meta` / `cmd` / `super`) is set.
    #[must_use]
    pub const fn meta(self) -> bool {
        self.meta
    }

    /// Sets or clears the `Meta` / `Command` / `Super` (`meta`) modifier flag.
    pub const fn set_meta(&mut self, enabled: bool) {
        self.meta = enabled;
    }

    /// Returns `true` if the platform-adaptive primary modifier (`primary` / `mod`) is set.
    #[must_use]
    pub const fn primary(self) -> bool {
        self.primary
    }

    /// Sets or clears the platform-adaptive primary modifier (`primary` / `mod`) flag.
    pub const fn set_primary(&mut self, enabled: bool) {
        self.primary = enabled;
    }

    /// Resolves `primary` into concrete `meta` (macOS GUI) or `ctrl` (Linux/Windows/Terminal) flags.
    #[must_use]
    pub const fn resolve_for_platform(mut self, platform: KeyHostPlatform) -> Self {
        if self.primary() {
            self.set_primary(false);
            match platform {
                KeyHostPlatform::MacOsGui => self.set_meta(true),
                KeyHostPlatform::LinuxOrWindowsGui | KeyHostPlatform::TerminalCli => {
                    self.set_ctrl(true);
                }
            }
        }
        self
    }
}

/// Named key code for a single keystroke.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyCodeName {
    /// Single lowercase ASCII / Unicode character (`a`..`z`, `0`..`9`, `/`, `?`, etc.).
    Char(char),
    /// `Enter` / `Return`.
    Enter,
    /// `Escape` (`esc`).
    Escape,
    /// `Tab`.
    Tab,
    /// `Backspace`.
    Backspace,
    /// `Delete` (`del`).
    Delete,
    /// `Space`.
    Space,
    /// `Up` arrow.
    Up,
    /// `Down` arrow.
    Down,
    /// `Left` arrow.
    Left,
    /// `Right` arrow.
    Right,
    /// `Home`.
    Home,
    /// `End`.
    End,
    /// `PageUp` (`pageup` / `pgup`).
    PageUp,
    /// `PageDown` (`pagedown` / `pgdn`).
    PageDown,
    /// Function key `F1`..`F12`.
    F(u32),
}

impl fmt::Display for KeyCodeName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Char(c) => write!(f, "{c}"),
            Self::Enter => f.write_str("enter"),
            Self::Escape => f.write_str("escape"),
            Self::Tab => f.write_str("tab"),
            Self::Backspace => f.write_str("backspace"),
            Self::Delete => f.write_str("delete"),
            Self::Space => f.write_str("space"),
            Self::Up => f.write_str("up"),
            Self::Down => f.write_str("down"),
            Self::Left => f.write_str("left"),
            Self::Right => f.write_str("right"),
            Self::Home => f.write_str("home"),
            Self::End => f.write_str("end"),
            Self::PageUp => f.write_str("pageup"),
            Self::PageDown => f.write_str("pagedown"),
            Self::F(n) => write!(f, "f{n}"),
        }
    }
}

/// A single keystroke (`modifiers + key`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Keystroke {
    /// Active modifier keys.
    pub modifiers: KeyModifiers,
    /// Key code.
    pub code: KeyCodeName,
}

impl Keystroke {
    /// Constructs a new keystroke from `modifiers` and `code`.
    #[must_use]
    pub const fn new(modifiers: KeyModifiers, code: KeyCodeName) -> Self {
        Self { modifiers, code }
    }

    /// Resolves `PrimaryMod` for `platform`.
    #[must_use]
    pub const fn resolve_for_platform(self, platform: KeyHostPlatform) -> Self {
        Self {
            modifiers: self.modifiers.resolve_for_platform(platform),
            code: self.code,
        }
    }
}

impl fmt::Display for Keystroke {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut parts: Vec<String> = Vec::with_capacity(6);
        if self.modifiers.primary() {
            parts.push("primary".to_owned());
        }
        if self.modifiers.ctrl() {
            parts.push("ctrl".to_owned());
        }
        if self.modifiers.alt() {
            parts.push("alt".to_owned());
        }
        if self.modifiers.shift() {
            parts.push("shift".to_owned());
        }
        if self.modifiers.meta() {
            parts.push("meta".to_owned());
        }
        parts.push(self.code.to_string());
        f.write_str(&parts.join("+"))
    }
}

impl FromStr for Keystroke {
    type Err = ConfigError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let trimmed = raw.trim().to_ascii_lowercase();
        if trimmed.is_empty() {
            return Err(ConfigError::InvalidValue {
                key: "keybindings.chord".to_owned(),
                value: raw.to_owned(),
                expected: "non-empty keystroke (e.g. 'ctrl+k', 'shift+tab', 'escape')".to_owned(),
            });
        }
        let mut modifiers = KeyModifiers::default();
        let tokens: Vec<&str> = trimmed.split('+').collect();
        let Some((&last_tok, mod_tokens)) = tokens.split_last() else {
            return Err(ConfigError::InvalidValue {
                key: "keybindings.chord".to_owned(),
                value: raw.to_owned(),
                expected: "non-empty keystroke (e.g. 'ctrl+k', 'shift+tab', 'escape')".to_owned(),
            });
        };
        for &mod_tok in mod_tokens {
            match mod_tok.trim() {
                "ctrl" | "control" => modifiers.set_ctrl(true),
                "alt" | "opt" | "option" => modifiers.set_alt(true),
                "shift" => modifiers.set_shift(true),
                "meta" | "cmd" | "command" | "super" | "win" => modifiers.set_meta(true),
                "primary" | "mod" | "cmd_or_ctrl" => modifiers.set_primary(true),
                other => {
                    return Err(ConfigError::InvalidValue {
                        key: "keybindings.modifier".to_owned(),
                        value: other.to_owned(),
                        expected: "'ctrl', 'alt', 'shift', 'meta', or 'primary'".to_owned(),
                    });
                }
            }
        }
        let key_tok = last_tok.trim();
        let code = match key_tok {
            "enter" | "return" => KeyCodeName::Enter,
            "esc" | "escape" => KeyCodeName::Escape,
            "tab" => KeyCodeName::Tab,
            "backspace" | "bs" => KeyCodeName::Backspace,
            "delete" | "del" => KeyCodeName::Delete,
            "space" => KeyCodeName::Space,
            "up" | "arrowup" => KeyCodeName::Up,
            "down" | "arrowdown" => KeyCodeName::Down,
            "left" | "arrowleft" => KeyCodeName::Left,
            "right" | "arrowright" => KeyCodeName::Right,
            "home" => KeyCodeName::Home,
            "end" => KeyCodeName::End,
            "pageup" | "pgup" => KeyCodeName::PageUp,
            "pagedown" | "pgdn" => KeyCodeName::PageDown,
            "slash" => KeyCodeName::Char('/'),
            "backslash" => KeyCodeName::Char('\\'),
            "question" => KeyCodeName::Char('?'),
            "plus" => KeyCodeName::Char('+'),
            s if s.starts_with('f') && s.len() >= 2 => match s[1..].parse::<u32>() {
                Ok(n) if (1..=12).contains(&n) => KeyCodeName::F(n),
                Ok(n) => {
                    return Err(ConfigError::InvalidValue {
                        key: "keybindings.key".to_owned(),
                        value: format!("f{n}"),
                        expected: "function key f1..f12".to_owned(),
                    });
                }
                Err(err) => {
                    return Err(ConfigError::InvalidValue {
                        key: "keybindings.key".to_owned(),
                        value: format!("{s} ({err})"),
                        expected: "function key f1..f12".to_owned(),
                    });
                }
            },
            other => {
                let mut chars = other.chars();
                match (chars.next(), chars.next()) {
                    (Some(ch), None) => KeyCodeName::Char(ch),
                    _ => {
                        return Err(ConfigError::InvalidValue {
                            key: "keybindings.key".to_owned(),
                            value: other.to_owned(),
                            expected: "valid key name or single character".to_owned(),
                        });
                    }
                }
            }
        };
        Ok(Self { modifiers, code })
    }
}

/// A 1-step or 2-step keystroke chord sequence (e.g. `ctrl+g`, `ctrl+x ctrl+e`, `escape escape`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct KeystrokeChord {
    /// Ordered sequence of 1 or 2 keystrokes.
    pub steps: Vec<Keystroke>,
}

impl KeystrokeChord {
    /// Construct a single-step keystroke chord.
    #[must_use]
    pub fn single(code: KeyCodeName, modifiers: KeyModifiers) -> Self {
        Self {
            steps: vec![Keystroke { modifiers, code }],
        }
    }

    /// Construct a two-step keystroke chord (`prefix` followed by `second`).
    #[must_use]
    pub fn double(first: Keystroke, second: Keystroke) -> Self {
        Self {
            steps: vec![first, second],
        }
    }

    /// Parses a chord string (`"ctrl+x ctrl+e"`, `"shift+tab"`, `"escape escape"`).
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] if the chord is empty or exceeds 2 steps.
    pub fn parse(raw: &str) -> Result<Self, ConfigError> {
        let steps: Result<Vec<Keystroke>, ConfigError> =
            raw.split_whitespace().map(Keystroke::from_str).collect();
        let steps = steps?;
        if steps.is_empty() || steps.len() > 2 {
            return Err(ConfigError::InvalidValue {
                key: "keybindings.chord".to_owned(),
                value: raw.to_owned(),
                expected:
                    "1 or 2 whitespace-separated keystrokes (e.g. 'ctrl+k' or 'ctrl+x ctrl+e')"
                        .to_owned(),
            });
        }
        Ok(Self { steps })
    }

    /// Resolve any `primary` modifiers across all steps for the target host platform.
    #[must_use]
    pub fn resolve_for_platform(&self, platform: KeyHostPlatform) -> Self {
        Self {
            steps: self
                .steps
                .iter()
                .map(|s| s.resolve_for_platform(platform))
                .collect(),
        }
    }

    /// Returns `true` if this chord is the hard-reserved `Ctrl+C` interrupt keystroke.
    #[must_use]
    pub fn is_reserved_ctrl_c(&self) -> bool {
        matches!(
            self.steps.as_slice(),
            [step]
                if step.code == KeyCodeName::Char('c')
                    && step.modifiers.ctrl()
                    && !step.modifiers.alt()
                    && !step.modifiers.shift()
                    && !step.modifiers.meta()
        )
    }

    /// Returns `true` if this chord is the hard-reserved `Ctrl+D` EOF exit keystroke.
    #[must_use]
    pub fn is_reserved_ctrl_d(&self) -> bool {
        matches!(
            self.steps.as_slice(),
            [step]
                if step.code == KeyCodeName::Char('d')
                    && step.modifiers.ctrl()
                    && !step.modifiers.alt()
                    && !step.modifiers.shift()
                    && !step.modifiers.meta()
        )
    }
}

impl fmt::Display for KeystrokeChord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let formatted: Vec<String> = self.steps.iter().map(ToString::to_string).collect();
        f.write_str(&formatted.join(" "))
    }
}

impl FromStr for KeystrokeChord {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl TryFrom<String> for KeystrokeChord {
    type Error = ConfigError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(&value)
    }
}

impl From<KeystrokeChord> for String {
    fn from(value: KeystrokeChord) -> Self {
        value.to_string()
    }
}

/// Binding specification for an action in `agent.toml` (`"ctrl+g"`, `["ctrl+g", "ctrl+x ctrl+e"]`, or `"none"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ChordBindingSpec {
    /// Single chord string (`"ctrl+g"`) or `"none"` to unbind.
    Single(String),
    /// Multiple alternative chords (`["ctrl+g", "ctrl+x ctrl+e"]`).
    Multiple(Vec<String>),
}

impl ChordBindingSpec {
    /// Returns `true` if this specification explicitly unbinds the action (`"none"` or empty list).
    #[must_use]
    pub fn is_unbound(&self) -> bool {
        match self {
            Self::Single(s) => {
                s.trim().eq_ignore_ascii_case(UNBOUND_SPEC_STR) || s.trim().is_empty()
            }
            Self::Multiple(list) => {
                list.is_empty()
                    || list
                        .iter()
                        .all(|s| s.trim().eq_ignore_ascii_case(UNBOUND_SPEC_STR))
            }
        }
    }

    /// Parses all configured chords in this spec (returning an empty `Vec` if unbound).
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] if any chord string is malformed.
    pub fn parse_chords(&self) -> Result<Vec<KeystrokeChord>, ConfigError> {
        if self.is_unbound() {
            return Ok(Vec::new());
        }
        match self {
            Self::Single(s) => Ok(vec![KeystrokeChord::parse(s)?]),
            Self::Multiple(list) => list
                .iter()
                .filter(|s| !s.trim().eq_ignore_ascii_case(UNBOUND_SPEC_STR))
                .map(|s| KeystrokeChord::parse(s))
                .collect(),
        }
    }
}

/// Environment probe used by [`KeybindingConfig::diagnose_environment`] (`flm doctor` / `/keybindings`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct EnvProbe {
    /// True when running inside a `tmux` client session (`$TMUX` is non-empty).
    pub is_tmux: bool,
    /// True when running inside a GNU `screen` session (`$STY` is non-empty).
    pub is_gnu_screen: bool,
    /// True when running on a Unix TTY where `Ctrl+Z` triggers `SIGTSTP` if not in raw mode.
    pub is_unix_tty: bool,
    /// Target host platform.
    pub platform: KeyHostPlatform,
}

impl EnvProbe {
    /// Detects the live process environment (`$TMUX`, `$STY`, Unix platform).
    #[must_use]
    pub fn from_process_env(platform: KeyHostPlatform) -> Self {
        let is_tmux = std::env::var_os("TMUX").is_some_and(|v| !v.is_empty());
        let is_gnu_screen = std::env::var_os("STY").is_some_and(|v| !v.is_empty());
        Self {
            is_tmux,
            is_gnu_screen,
            is_unix_tty: cfg!(unix),
            platform,
        }
    }
}

/// Structured keybinding diagnostic emitted by validation, Claude Code import, or `flm doctor`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum KeybindingDiagnostic {
    /// Attempted to unbind or reassign hard-reserved `Ctrl+C` or `Ctrl+D`.
    ReservedSafetyKey {
        /// Offending chord string.
        chord: String,
        /// Attempted target action.
        attempted_action: String,
    },
    /// Binding conflicts with `tmux` prefix key (`Ctrl+B` when `$TMUX` is active).
    TmuxPrefixConflict {
        /// Context containing the binding.
        context: KeyContext,
        /// Action bound to `Ctrl+B`.
        action: KeyAction,
        /// Recommended alternative (`"ctrl+shift+b"`).
        recommendation: String,
    },
    /// Binding conflicts with GNU `screen` prefix key (`Ctrl+A` when `$STY` is active).
    GnuScreenPrefixConflict {
        /// Context containing the binding.
        context: KeyContext,
        /// Action bound to `Ctrl+A`.
        action: KeyAction,
        /// Recommended alternative.
        recommendation: String,
    },
    /// Two actions in the same `KeyContext` share the exact same chord.
    DuplicateChordInContext {
        /// Context where collision occurred.
        context: KeyContext,
        /// Colliding chord string.
        chord: String,
        /// First action.
        first_action: KeyAction,
        /// Second action overwriting the first.
        second_action: KeyAction,
    },
}

/// Unified `[keybindings]` configuration section in `agent.toml` (`Track L84.J.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeybindingConfig {
    /// Enable modal Vim editing (`INSERT` / `NORMAL` mode) inside the composer.
    #[serde(default)]
    pub vim_mode: bool,
    /// Modal Vim / editor leader key (`"<Space>"`, `","`, `"\\"`).
    #[serde(default = "default_leader_key")]
    pub leader_key: String,
    /// Timeout in milliseconds for 2-step chord prefixes (`ctrl+x` waiting for `ctrl+e`).
    #[serde(default = "default_chord_timeout_ms")]
    pub chord_timeout_ms: u64,
    /// Maximum interval in milliseconds between double-taps (`escape escape` for `/rewind`).
    #[serde(default = "default_double_tap_window_ms")]
    pub double_tap_window_ms: u64,
    /// Maximum interval in milliseconds between double-`Ctrl+C` presses to force exit.
    #[serde(default = "default_double_sigint_window_ms")]
    pub double_sigint_exit_window_ms: u64,
    /// Overrides for [`KeyContext::Global`] (`action_name -> chord_spec`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub global: BTreeMap<String, ChordBindingSpec>,
    /// Overrides for [`KeyContext::Chat`].
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub chat: BTreeMap<String, ChordBindingSpec>,
    /// Overrides for [`KeyContext::Autocomplete`].
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub autocomplete: BTreeMap<String, ChordBindingSpec>,
    /// Overrides for [`KeyContext::Confirmation`].
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub confirmation: BTreeMap<String, ChordBindingSpec>,
    /// Overrides for [`KeyContext::HistorySearch`].
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub history_search: BTreeMap<String, ChordBindingSpec>,
    /// Overrides for [`KeyContext::DiffAndRewind`].
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub diff_and_rewind: BTreeMap<String, ChordBindingSpec>,
    /// Overrides for [`KeyContext::ModalPicker`].
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub modal_picker: BTreeMap<String, ChordBindingSpec>,
}

fn default_leader_key() -> String {
    DEFAULT_LEADER_KEY.to_owned()
}

const fn default_chord_timeout_ms() -> u64 {
    DEFAULT_CHORD_TIMEOUT_MS
}

const fn default_double_tap_window_ms() -> u64 {
    DEFAULT_DOUBLE_TAP_WINDOW_MS
}

const fn default_double_sigint_window_ms() -> u64 {
    DEFAULT_DOUBLE_SIGINT_EXIT_WINDOW_MS
}

impl Default for KeybindingConfig {
    fn default() -> Self {
        Self {
            vim_mode: false,
            leader_key: default_leader_key(),
            chord_timeout_ms: DEFAULT_CHORD_TIMEOUT_MS,
            double_tap_window_ms: DEFAULT_DOUBLE_TAP_WINDOW_MS,
            double_sigint_exit_window_ms: DEFAULT_DOUBLE_SIGINT_EXIT_WINDOW_MS,
            global: BTreeMap::new(),
            chat: BTreeMap::new(),
            autocomplete: BTreeMap::new(),
            confirmation: BTreeMap::new(),
            history_search: BTreeMap::new(),
            diff_and_rewind: BTreeMap::new(),
            modal_picker: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct ClaudeCodeKeybindingsFile {
    #[serde(default)]
    bindings: Vec<ClaudeCodeContextBlock>,
}

#[derive(Debug, Deserialize)]
struct ClaudeCodeContextBlock {
    context: String,
    #[serde(default)]
    bindings: BTreeMap<String, Option<String>>,
}

impl KeybindingConfig {
    /// Returns `true` if all override maps and flags match `KeybindingConfig::default`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Returns a reference to the override map for `context`.
    #[must_use]
    pub const fn context_overrides(
        &self,
        context: KeyContext,
    ) -> &BTreeMap<String, ChordBindingSpec> {
        match context {
            KeyContext::Global => &self.global,
            KeyContext::Chat => &self.chat,
            KeyContext::Autocomplete => &self.autocomplete,
            KeyContext::Confirmation => &self.confirmation,
            KeyContext::HistorySearch => &self.history_search,
            KeyContext::DiffAndRewind => &self.diff_and_rewind,
            KeyContext::ModalPicker => &self.modal_picker,
        }
    }

    /// Returns a mutable reference to the override map for `context`.
    pub const fn context_overrides_mut(
        &mut self,
        context: KeyContext,
    ) -> &mut BTreeMap<String, ChordBindingSpec> {
        match context {
            KeyContext::Global => &mut self.global,
            KeyContext::Chat => &mut self.chat,
            KeyContext::Autocomplete => &mut self.autocomplete,
            KeyContext::Confirmation => &mut self.confirmation,
            KeyContext::HistorySearch => &mut self.history_search,
            KeyContext::DiffAndRewind => &mut self.diff_and_rewind,
            KeyContext::ModalPicker => &mut self.modal_picker,
        }
    }

    const GLOBAL_DEFAULT_SPECS: &[(KeyAction, &[&str])] = &[
        (KeyAction::AppInterrupt, &["ctrl+c"]),
        (KeyAction::AppExit, &["ctrl+d"]),
        (KeyAction::AppCommandPalette, &["primary+k"]),
        (KeyAction::AppNewConversation, &["primary+n"]),
        (KeyAction::AppSearchConversations, &["primary+f"]),
        (KeyAction::AppClearScreen, &["ctrl+l"]),
        (KeyAction::AppToggleTranscript, &["ctrl+o", "ctrl+x d"]),
        (KeyAction::AppToggleTodos, &["ctrl+t"]),
        (KeyAction::AppToggleLeftRail, &["primary+b"]),
        (KeyAction::AppToggleRightInspector, &["primary+j"]),
        (KeyAction::AppToggleStudio, &["primary+backslash"]),
        (
            KeyAction::AppShortcutsHelp,
            &["primary+slash", "f1", "ctrl+x ?"],
        ),
        (KeyAction::AppQuickEntry, &["alt+space"]),
        (KeyAction::AppWorkbenchTab1, &["primary+1"]),
        (KeyAction::AppWorkbenchTab2, &["primary+2"]),
        (KeyAction::AppWorkbenchTab3, &["primary+3"]),
        (KeyAction::AppWorkbenchTab4, &["primary+4"]),
        (KeyAction::AppWorkbenchTab5, &["primary+5"]),
        (KeyAction::AppWorkbenchTab6, &["primary+6"]),
    ];

    const CHAT_DEFAULT_SPECS: &[(KeyAction, &[&str])] = &[
        (KeyAction::ChatSubmit, &["enter"]),
        (
            KeyAction::ChatNewline,
            &["shift+enter", "ctrl+j", "alt+enter"],
        ),
        (KeyAction::ChatCancelOrClear, &["escape"]),
        (KeyAction::ChatRewindPicker, &["escape escape"]),
        (KeyAction::ChatCycleMode, &["shift+tab"]),
        (
            KeyAction::ChatExternalEditor,
            &["ctrl+g", "ctrl+x ctrl+e", "ctrl+x e"],
        ),
        (KeyAction::ChatStashPush, &["ctrl+s", "ctrl+x s"]),
        (KeyAction::ChatStashPop, &["ctrl+u"]),
        (KeyAction::ChatPasteImage, &["ctrl+v", "alt+v"]),
        (
            KeyAction::ChatThinkingToggle,
            &["alt+t", "primary+shift+t", "ctrl+x t"],
        ),
        (
            KeyAction::ChatModelPicker,
            &["alt+p", "primary+shift+m", "ctrl+x m"],
        ),
        (KeyAction::ChatHistoryPrev, &["up"]),
        (KeyAction::ChatHistoryNext, &["down"]),
        (KeyAction::TaskBackground, &["ctrl+shift+b", "ctrl+b"]),
        (KeyAction::ChatQueueSteer, &["ctrl+x enter"]),
        (KeyAction::SessionChildEnter, &["ctrl+x down"]),
        (KeyAction::SessionChildNext, &["ctrl+x right", "alt+]"]),
        (KeyAction::SessionChildPrev, &["ctrl+x left", "alt+["]),
        (KeyAction::SessionParent, &["ctrl+x up"]),
        (KeyAction::MessagesUndo, &["ctrl+x u"]),
        (KeyAction::MessagesRedo, &["ctrl+x r"]),
        (KeyAction::MessagesCopy, &["ctrl+x y"]),
        (KeyAction::SessionCompact, &["ctrl+x c"]),
        (KeyAction::SessionTimeline, &["ctrl+x g"]),
    ];

    /// Canonical builtin default `(KeyAction, &[&str])` bindings for `context`.
    #[must_use]
    pub const fn builtin_default_specs(
        context: KeyContext,
    ) -> &'static [(KeyAction, &'static [&'static str])] {
        match context {
            KeyContext::Global => Self::GLOBAL_DEFAULT_SPECS,
            KeyContext::Chat => Self::CHAT_DEFAULT_SPECS,
            KeyContext::Confirmation => &[
                (KeyAction::ConfirmYes, &["y", "enter"]),
                (KeyAction::ConfirmNo, &["n", "escape"]),
                (KeyAction::ConfirmAlways, &["a"]),
                (KeyAction::ConfirmCycleMode, &["shift+tab"]),
                (KeyAction::ConfirmExplainTaint, &["ctrl+e"]),
                (KeyAction::ConfirmNextOption, &["tab", "down"]),
                (KeyAction::ConfirmPrevOption, &["up"]),
            ],
            KeyContext::Autocomplete => &[
                (KeyAction::AutocompleteAccept, &["tab", "enter"]),
                (KeyAction::AutocompleteDismiss, &["escape"]),
                (KeyAction::AutocompleteNext, &["down", "ctrl+n"]),
                (KeyAction::AutocompletePrev, &["up", "ctrl+p"]),
            ],
            KeyContext::HistorySearch => &[
                (KeyAction::HistorySearchNext, &["ctrl+r"]),
                (KeyAction::HistorySearchPrev, &["ctrl+s"]),
                (KeyAction::HistorySearchAccept, &["enter"]),
                (KeyAction::HistorySearchInsert, &["tab"]),
                (KeyAction::HistorySearchCancel, &["escape", "ctrl+g"]),
            ],
            KeyContext::DiffAndRewind => &[
                (KeyAction::RewindModeBoth, &["1"]),
                (KeyAction::RewindModeConversationOnly, &["2"]),
                (KeyAction::RewindModeCodeOnly, &["3"]),
                (KeyAction::RewindModeSummarize, &["4"]),
                (KeyAction::DiffNextFile, &["right", "l"]),
                (KeyAction::DiffPrevFile, &["left", "h"]),
                (KeyAction::DiffNextHunk, &["down", "j"]),
                (KeyAction::DiffPrevHunk, &["up", "k"]),
                (KeyAction::TranscriptExpandAll, &["ctrl+e"]),
                (KeyAction::DiffClose, &["escape", "q"]),
            ],
            KeyContext::ModalPicker => &[
                (KeyAction::PickerNext, &["down", "ctrl+n", "j"]),
                (KeyAction::PickerPrev, &["up", "ctrl+p", "k"]),
                (KeyAction::PickerAccept, &["enter"]),
                (KeyAction::PickerToggleSelect, &["space"]),
                (KeyAction::PickerRemoveItem, &["backspace", "delete"]),
                (KeyAction::PickerNextTab, &["tab", "right"]),
                (KeyAction::PickerPrevTab, &["shift+tab", "left"]),
                (KeyAction::PickerDismiss, &["escape"]),
            ],
        }
    }

    /// Resolves the active `KeyAction -> Vec<KeystrokeChord>` map for `context` on `platform`,
    /// merging builtin defaults with user/workspace overrides and respecting `"none"` unbindings.
    #[must_use]
    pub fn resolved_action_chords(
        &self,
        context: KeyContext,
        platform: KeyHostPlatform,
    ) -> BTreeMap<KeyAction, Vec<KeystrokeChord>> {
        let mut table: BTreeMap<KeyAction, Vec<KeystrokeChord>> = BTreeMap::new();
        for &(action, default_raws) in Self::builtin_default_specs(context) {
            let chords: Vec<KeystrokeChord> = default_raws
                .iter()
                .filter_map(|r| match KeystrokeChord::parse(r) {
                    Ok(c) => Some(c.resolve_for_platform(platform)),
                    Err(_parse_err) => None,
                })
                .collect();
            table.insert(action, chords);
        }

        for (action_key, spec) in self.context_overrides(context) {
            if let Some(action) = KeyAction::from_action_id(action_key) {
                if spec.is_unbound() {
                    if !matches!(action, KeyAction::AppInterrupt | KeyAction::AppExit) {
                        table.remove(&action);
                    }
                } else {
                    match spec.parse_chords() {
                        Ok(parsed) => {
                            let resolved: Vec<KeystrokeChord> = parsed
                                .into_iter()
                                .map(|c| c.resolve_for_platform(platform))
                                .collect();
                            // Remove these chords from any previous default action in the same context
                            for existing_chords in table.values_mut() {
                                existing_chords.retain(|c| !resolved.contains(c));
                            }
                            table.insert(action, resolved);
                        }
                        Err(err) => {
                            tracing::warn!(
                                action = %action_key,
                                error = %err,
                                "Ignoring invalid keybinding chord override"
                            );
                        }
                    }
                }
            }
        }
        table
    }

    /// Resolves the inverse lookup `KeystrokeChord -> KeyAction` for `context` on `platform`.
    #[must_use]
    pub fn resolved_chord_map(
        &self,
        context: KeyContext,
        platform: KeyHostPlatform,
    ) -> BTreeMap<KeystrokeChord, KeyAction> {
        let mut map = BTreeMap::new();
        for (action, chords) in self.resolved_action_chords(context, platform) {
            for chord in chords {
                map.insert(chord, action);
            }
        }
        map
    }

    /// Validates all configured keybindings, enforcing hard safety locks on `Ctrl+C` (`AppInterrupt`)
    /// and `Ctrl+D` (`AppExit`).
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] if an action ID is unknown, a chord syntax is invalid,
    /// or a user config attempts to unbind or hijack `Ctrl+C` / `Ctrl+D`.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.chord_timeout_ms == 0 || self.double_tap_window_ms == 0 {
            return Err(ConfigError::InvalidValue {
                key: "keybindings.chord_timeout_ms".to_owned(),
                value: "0".to_owned(),
                expected: "> 0 milliseconds".to_owned(),
            });
        }

        for &ctx in KeyContext::ALL_BY_PRIORITY {
            for (action_id, spec) in self.context_overrides(ctx) {
                let Some(action) = KeyAction::from_action_id(action_id) else {
                    return Err(ConfigError::InvalidValue {
                        key: format!("keybindings.{}.{action_id}", ctx.as_str()),
                        value: action_id.clone(),
                        expected: "known canonical KeyAction or Claude Code namespace:verb action"
                            .to_owned(),
                    });
                };

                if spec.is_unbound()
                    && matches!(action, KeyAction::AppInterrupt | KeyAction::AppExit)
                {
                    return Err(ConfigError::InvalidValue {
                        key: format!("keybindings.{}.{action_id}", ctx.as_str()),
                        value: UNBOUND_SPEC_STR.to_owned(),
                        expected:
                            "reserved safety actions (app_interrupt Ctrl+C, app_exit Ctrl+D) cannot be unbound"
                                .to_owned(),
                    });
                }

                let chords = spec.parse_chords()?;
                for chord in &chords {
                    if chord.is_reserved_ctrl_c() && action != KeyAction::AppInterrupt {
                        return Err(ConfigError::InvalidValue {
                            key: format!("keybindings.{}.{action_id}", ctx.as_str()),
                            value: chord.to_string(),
                            expected:
                                "Ctrl+C is hard-reserved for app_interrupt and cannot be rebound"
                                    .to_owned(),
                        });
                    }
                    if chord.is_reserved_ctrl_d() && action != KeyAction::AppExit {
                        return Err(ConfigError::InvalidValue {
                            key: format!("keybindings.{}.{action_id}", ctx.as_str()),
                            value: chord.to_string(),
                            expected: "Ctrl+D is hard-reserved for app_exit and cannot be rebound"
                                .to_owned(),
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// Imports a Claude Code `keybindings.json` document into a validated [`KeybindingConfig`].
    ///
    /// Translates Claude Code's 17 contexts into `ferrisLM`'s 7 canonical contexts and returns
    /// any safety/conflict diagnostics.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if the JSON document is malformed or violates safety locks.
    pub fn from_claude_code_json(
        raw_json: &str,
    ) -> Result<(Self, Vec<KeybindingDiagnostic>), ConfigError> {
        let parsed: ClaudeCodeKeybindingsFile =
            serde_json::from_str(raw_json).map_err(|err| ConfigError::InvalidValue {
                key: "keybindings.json".to_owned(),
                value: "malformed JSON".to_owned(),
                expected: format!("valid Claude Code keybindings.json ({err})"),
            })?;

        let mut cfg = Self::default();
        let mut diagnostics = Vec::new();

        for block in parsed.bindings {
            let Some(ctx) = KeyContext::from_claude_or_canonical(&block.context) else {
                return Err(ConfigError::InvalidValue {
                    key: "keybindings.json.context".to_owned(),
                    value: block.context,
                    expected: "one of the 17 Claude Code contexts or 7 ferrisLM contexts"
                        .to_owned(),
                });
            };

            for (raw_chord, maybe_action_str) in block.bindings {
                let chord = KeystrokeChord::parse(&raw_chord)?;
                self_apply_claude_code_binding(
                    &mut cfg,
                    &mut diagnostics,
                    ctx,
                    &raw_chord,
                    &chord,
                    maybe_action_str,
                )?;
            }
        }

        cfg.validate()?;
        Ok((cfg, diagnostics))
    }
}

fn self_apply_claude_code_binding(
    cfg: &mut KeybindingConfig,
    diagnostics: &mut Vec<KeybindingDiagnostic>,
    ctx: KeyContext,
    raw_chord: &str,
    chord: &KeystrokeChord,
    maybe_action_str: Option<String>,
) -> Result<(), ConfigError> {
    match maybe_action_str {
        None => {
            if chord.is_reserved_ctrl_c() || chord.is_reserved_ctrl_d() {
                diagnostics.push(KeybindingDiagnostic::ReservedSafetyKey {
                    chord: chord.to_string(),
                    attempted_action: UNBOUND_SPEC_STR.to_owned(),
                });
                return Err(ConfigError::InvalidValue {
                    key: format!("keybindings.{}", ctx.as_str()),
                    value: raw_chord.to_owned(),
                    expected: "Ctrl+C and Ctrl+D cannot be unbound via null".to_owned(),
                });
            }
            for &(default_action, default_chords) in KeybindingConfig::builtin_default_specs(ctx) {
                if default_chords
                    .iter()
                    .any(|c| matches!(KeystrokeChord::parse(c), Ok(ref parsed) if parsed == chord))
                {
                    cfg.context_overrides_mut(ctx).insert(
                        default_action.as_str().to_owned(),
                        ChordBindingSpec::Single(UNBOUND_SPEC_STR.to_owned()),
                    );
                }
            }
        }
        Some(action_str) => {
            let Some(action) = KeyAction::from_action_id(&action_str) else {
                return Err(ConfigError::InvalidValue {
                    key: format!("keybindings.{}", ctx.as_str()),
                    value: action_str,
                    expected: "known Claude Code or ferrisLM action ID".to_owned(),
                });
            };
            if (chord.is_reserved_ctrl_c() && action != KeyAction::AppInterrupt)
                || (chord.is_reserved_ctrl_d() && action != KeyAction::AppExit)
            {
                diagnostics.push(KeybindingDiagnostic::ReservedSafetyKey {
                    chord: chord.to_string(),
                    attempted_action: action.as_str().to_owned(),
                });
                return Err(ConfigError::InvalidValue {
                    key: format!("keybindings.{}", ctx.as_str()),
                    value: raw_chord.to_owned(),
                    expected: "Ctrl+C and Ctrl+D are reserved safety keys".to_owned(),
                });
            }
            let entry = cfg
                .context_overrides_mut(ctx)
                .entry(action.as_str().to_owned())
                .or_insert_with(|| ChordBindingSpec::Multiple(Vec::new()));
            match entry {
                ChordBindingSpec::Single(prev) => {
                    *entry = ChordBindingSpec::Multiple(vec![prev.clone(), chord.to_string()]);
                }
                ChordBindingSpec::Multiple(list) => {
                    let s = chord.to_string();
                    if !list.contains(&s) {
                        list.push(s);
                    }
                }
            }
        }
    }
    Ok(())
}

impl KeybindingConfig {
    /// Runs environment and collision diagnostics (`$TMUX`, `$STY`, duplicate chords in a context)
    /// for `flm doctor`, `/keybindings`, and the Flutter Settings UI.
    #[must_use]
    pub fn diagnose_environment(&self, env: &EnvProbe) -> Vec<KeybindingDiagnostic> {
        let mut out = Vec::new();
        let mut ctrl_mod = KeyModifiers::default();
        ctrl_mod.set_ctrl(true);
        let ctrl_b = KeystrokeChord {
            steps: vec![Keystroke::new(ctrl_mod, KeyCodeName::Char('b'))],
        };
        let ctrl_a = KeystrokeChord {
            steps: vec![Keystroke::new(ctrl_mod, KeyCodeName::Char('a'))],
        };

        for &ctx in KeyContext::ALL_BY_PRIORITY {
            let mut seen_chords: BTreeMap<KeystrokeChord, KeyAction> = BTreeMap::new();
            for (action, chords) in self.resolved_action_chords(ctx, env.platform) {
                for chord in chords {
                    if env.is_tmux && chord == ctrl_b {
                        out.push(KeybindingDiagnostic::TmuxPrefixConflict {
                            context: ctx,
                            action,
                            recommendation: "ctrl+shift+b".to_owned(),
                        });
                    }
                    if env.is_gnu_screen && chord == ctrl_a {
                        out.push(KeybindingDiagnostic::GnuScreenPrefixConflict {
                            context: ctx,
                            action,
                            recommendation: "ctrl+shift+a".to_owned(),
                        });
                    }
                    if let Some(prev_action) = seen_chords.insert(chord.clone(), action)
                        && prev_action != action
                    {
                        out.push(KeybindingDiagnostic::DuplicateChordInContext {
                            context: ctx,
                            chord: chord.to_string(),
                            first_action: prev_action,
                            second_action: action,
                        });
                    }
                }
            }
        }
        out
    }
}
