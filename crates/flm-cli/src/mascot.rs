//! Unicode half-block (`▀` / `▄` / `█`) 24-bit `TrueColor` CLI mascot renderer for `FerrisLM`.
//!
//! Renders the cutified 3D-shaded Ferris crab holding the glowing MoE Attention Chain
//! and apex crystal using terminal character cells (2 vertical sub-pixels per row),
//! with automatic fallback for `NO_COLOR` / non-ANSI environments.

#![forbid(unsafe_code)]

/// Width of the pixel grid in columns.
pub const FERRIS_GRID_WIDTH: usize = 26;

/// Height of the pixel grid in sub-pixel rows (2 sub-pixel rows = 1 terminal line).
pub const FERRIS_GRID_HEIGHT: usize = 22;

/// Number of terminal lines emitted by the half-block renderer (`FERRIS_GRID_HEIGHT / 2`).
pub const FERRIS_TERMINAL_LINES: usize = FERRIS_GRID_HEIGHT.div_euclid(2);

/// Preallocated byte capacity for the rendered ANSI mascot string.
const RENDER_BUFFER_CAPACITY: usize = 4096;

/// ANSI reset sequence.
const ANSI_RESET: &str = "\x1b[0m";

/// ANSI bold cyan sequence for banner titles.
const ANSI_BOLD_CYAN: &str = "\x1b[1;38;2;0;210;255m";

/// ANSI bold orange sequence for brand highlights.
const ANSI_BOLD_ORANGE: &str = "\x1b[1;38;2;255;106;38m";

/// ANSI soft slate sequence for secondary banner text.
const ANSI_MUTED_SLATE: &str = "\x1b[38;2;168;180;204m";

/// Upper half-block character (`U+2580`).
const CHAR_UPPER_HALF: char = '▀';

/// Lower half-block character (`U+2584`).
const CHAR_LOWER_HALF: char = '▄';

/// Full block character (`U+2588`).
const CHAR_FULL_BLOCK: char = '█';

/// Space character for transparent cells.
const CHAR_SPACE: char = ' ';

/// Strongly-typed RGB color tuple for terminal `TrueColor` emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RgbColor {
    /// Red channel (`0..=255`).
    pub r: u8,
    /// Green channel (`0..=255`).
    pub g: u8,
    /// Blue channel (`0..=255`).
    pub b: u8,
    /// Plain-ASCII fallback character when color output is disabled.
    pub ascii_glyph: char,
}

impl RgbColor {
    /// Creates a named constant RGB color with a fallback ASCII character.
    #[must_use]
    pub const fn new(r: u8, g: u8, b: u8, ascii_glyph: char) -> Self {
        Self {
            r,
            g,
            b,
            ascii_glyph,
        }
    }
}

// Named palette constants matching the cutified 3D Ferris design
const PAL_WHITE: RgbColor = RgbColor::new(255, 255, 255, '*');
const PAL_CYAN_GLOW: RgbColor = RgbColor::new(0, 218, 255, '~');
const PAL_SKY_BLUE: RgbColor = RgbColor::new(56, 189, 248, '~');
const PAL_INDIGO: RgbColor = RgbColor::new(129, 140, 248, '~');
const PAL_PURPLE: RgbColor = RgbColor::new(168, 85, 247, '#');
const PAL_PINK: RgbColor = RgbColor::new(236, 72, 153, '~');
const PAL_AMBER: RgbColor = RgbColor::new(251, 191, 36, '+');
const PAL_SHELL_HI: RgbColor = RgbColor::new(255, 162, 74, '@');
const PAL_SHELL_MID: RgbColor = RgbColor::new(255, 98, 36, '@');
const PAL_SHELL_BASE: RgbColor = RgbColor::new(234, 62, 14, '@');
const PAL_SHELL_DEEP: RgbColor = RgbColor::new(184, 38, 6, '%');
const PAL_UNDERBODY: RgbColor = RgbColor::new(124, 25, 7, '=');
const PAL_CLAW_BRIGHT: RgbColor = RgbColor::new(255, 118, 42, '(');
const PAL_EYE_DARK: RgbColor = RgbColor::new(18, 6, 3, 'O');
const PAL_BLUSH_PINK: RgbColor = RgbColor::new(255, 107, 139, ':');
const PAL_TONGUE_CORAL: RgbColor = RgbColor::new(255, 125, 142, 'u');

/// Emotional expression mode for the CLI Ferris mascot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FerrisCliMood {
    /// Default friendly expression with big glossy eyes and white catchlights.
    Friendly,
    /// Celebratory happy expression with curved `^ ^` eyes and wide smile.
    Happy,
}

/// Terminal color rendering policy for the CLI mascot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    /// Emit 24-bit `TrueColor` ANSI escape codes with Unicode half-blocks (`▀`/`▄`/`█`).
    TrueColor,
    /// Emit plain ASCII/Unicode text without ANSI color escape sequences.
    PlainText,
}

impl ColorMode {
    /// Detects the appropriate [`ColorMode`] from standard terminal environment variables.
    #[must_use]
    pub fn detect() -> Self {
        if std::env::var_os("NO_COLOR").is_some() {
            return Self::PlainText;
        }
        if let Some(term) = std::env::var_os("TERM")
            && term == "dumb"
        {
            return Self::PlainText;
        }
        Self::TrueColor
    }
}

/// Maps a single ASCII template character from the 26x22 pixel art grid to its [`RgbColor`].
#[must_use]
const fn decode_pixel_char(ch: u8) -> Option<RgbColor> {
    match ch {
        b'W' => Some(PAL_WHITE),
        b'C' => Some(PAL_CYAN_GLOW),
        b'B' => Some(PAL_SKY_BLUE),
        b'I' => Some(PAL_INDIGO),
        b'P' => Some(PAL_PURPLE),
        b'M' => Some(PAL_PINK),
        b'A' => Some(PAL_AMBER),
        b'H' => Some(PAL_SHELL_HI),
        b'O' => Some(PAL_SHELL_MID),
        b'R' => Some(PAL_SHELL_BASE),
        b'D' => Some(PAL_SHELL_DEEP),
        b'U' => Some(PAL_UNDERBODY),
        b'L' => Some(PAL_CLAW_BRIGHT),
        b'E' => Some(PAL_EYE_DARK),
        b'K' => Some(PAL_BLUSH_PINK),
        b'T' => Some(PAL_TONGUE_CORAL),
        _ => None,
    }
}

/// 26×22 sub-pixel grid for [`FerrisCliMood::Friendly`] (big glossy eyes with white catchlights).
///
/// Legend:
/// - `C`/`W`/`P`: Apex 3D MoE crystal & glowing nodes
/// - `B`/`I`/`M`/`A`: Catenary MoE attention chain
/// - `L`/`O`/`D`: Raised pincer claws & walking legs
/// - `H`/`O`/`R`/`D`/`U`: 3D-shaded round carapace dome & underbody
/// - `E`/`W`: Glossy dark eyes with pure white catchlights
/// - `K`: Rosy cheek blushes, `T`: Happy coral tongue
const FRIENDLY_PIXEL_GRID: [&[u8; FERRIS_GRID_WIDTH]; FERRIS_GRID_HEIGHT] = [
    b"...........CCWW...........",
    b"..........CCWWPP..........",
    b"........BBCCPPPPMM........",
    b"......BBW..CPPP..WMM......",
    b"....CCBB..........MMAA....",
    b"..LLWC..............CAWL..",
    b".LLLO....HO.OO.OH....OLLL.",
    b".LLO...HHOOOOOOOOHH...OLL.",
    b"..LL..HHHOOOOOOOOHHH..LL..",
    b"...LOOHHHOOOOOOOOHHHOOL...",
    b"....OOOOOHHHHHHHHOOOOO....",
    b"...OOOOOWEEOOOOWEEOOOOO...",
    b"...OOOOOEEEOOOOEEEOOOOO...",
    b"...OOOOOEEEOOOOEEEOOOOO...",
    b"...OOOKKOOETWWTEOOKKOOO...",
    b"....OORROOOETTEOOORROO....",
    b"..DD.RRRRRRRRRRRRRRRR.DD..",
    b".DD..DDRRRRRRRRRRRRDD..DD.",
    b".D..DD.DDDDDDDDDDDD.DD..D.",
    b"...DD...UUUUUUUUUU...DD...",
    b".......DD........DD.......",
    b"..........................",
];

/// 26×22 sub-pixel grid for [`FerrisCliMood::Happy`] (curved `^ ^` happy eyes).
const HAPPY_PIXEL_GRID: [&[u8; FERRIS_GRID_WIDTH]; FERRIS_GRID_HEIGHT] = [
    b"...........CCWW...........",
    b"..........CCWWPP..........",
    b"........BBCCPPPPMM........",
    b"......BBW..CPPP..WMM......",
    b"....CCBB..........MMAA....",
    b"..LLWC..............CAWL..",
    b".LLLO....HO.OO.OH....OLLL.",
    b".LLO...HHOOOOOOOOHH...OLL.",
    b"..LL..HHHOOOOOOOOHHH..LL..",
    b"...LOOHHHOOOOOOOOHHHOOL...",
    b"....OOOOOHHHHHHHHOOOOO....",
    b"...OOOOOOEOOOOOOEOOOOOO...",
    b"...OOOOOEOEOOOOEOEOOOOO...",
    b"...OOOOEOOOEOOEOOOEOOOO...",
    b"...OOOKKOOETWWTEOOKKOOO...",
    b"....OORROOOETTEOOORROO....",
    b"..DD.RRRRRRRRRRRRRRRR.DD..",
    b".DD..DDRRRRRRRRRRRRDD..DD.",
    b".D..DD.DDDDDDDDDDDD.DD..D.",
    b"...DD...UUUUUUUUUU...DD...",
    b".......DD........DD.......",
    b"..........................",
];

const DECIMAL_HUNDREDS: u8 = 100;
const DECIMAL_TENS: u8 = 10;
const ASCII_DIGIT_ZERO: u8 = b'0';

fn push_u8_dec(out: &mut String, val: u8) {
    if val >= DECIMAL_HUNDREDS {
        out.push(char::from(
            ASCII_DIGIT_ZERO + val.div_euclid(DECIMAL_HUNDREDS),
        ));
        out.push(char::from(
            ASCII_DIGIT_ZERO + (val % DECIMAL_HUNDREDS).div_euclid(DECIMAL_TENS),
        ));
        out.push(char::from(ASCII_DIGIT_ZERO + (val % DECIMAL_TENS)));
    } else if val >= DECIMAL_TENS {
        out.push(char::from(ASCII_DIGIT_ZERO + val.div_euclid(DECIMAL_TENS)));
        out.push(char::from(ASCII_DIGIT_ZERO + (val % DECIMAL_TENS)));
    } else {
        out.push(char::from(ASCII_DIGIT_ZERO + val));
    }
}

fn append_fg_escape(out: &mut String, color: RgbColor) {
    out.push_str("\x1b[38;2;");
    push_u8_dec(out, color.r);
    out.push(';');
    push_u8_dec(out, color.g);
    out.push(';');
    push_u8_dec(out, color.b);
    out.push('m');
}

fn append_bg_escape(out: &mut String, color: RgbColor) {
    out.push_str("\x1b[48;2;");
    push_u8_dec(out, color.r);
    out.push(';');
    push_u8_dec(out, color.g);
    out.push(';');
    push_u8_dec(out, color.b);
    out.push('m');
}

/// Renders a single terminal row (`y_pair * 2` and `y_pair * 2 + 1`) of the half-block mascot.
pub fn append_ferris_mascot_line(
    out: &mut String,
    row_pair_index: usize,
    mood: FerrisCliMood,
    color_mode: ColorMode,
) {
    let grid = match mood {
        FerrisCliMood::Friendly => &FRIENDLY_PIXEL_GRID,
        FerrisCliMood::Happy => &HAPPY_PIXEL_GRID,
    };
    let top_row_idx = (row_pair_index * 2).min(FERRIS_GRID_HEIGHT - 2);
    let bot_row_idx = top_row_idx + 1;
    let (Some(top_row), Some(bot_row)) = (grid.get(top_row_idx), grid.get(bot_row_idx)) else {
        return;
    };

    for (&top_ch, &bot_ch) in top_row.iter().zip(bot_row.iter()) {
        let top_px = decode_pixel_char(top_ch);
        let bot_px = decode_pixel_char(bot_ch);

        match color_mode {
            ColorMode::PlainText => {
                let glyph = match (top_px, bot_px) {
                    (Some(t), _) => t.ascii_glyph,
                    (None, Some(b)) => b.ascii_glyph,
                    (None, None) => CHAR_SPACE,
                };
                out.push(glyph);
            }
            ColorMode::TrueColor => match (top_px, bot_px) {
                (None, None) => {
                    out.push(CHAR_SPACE);
                }
                (Some(t), None) => {
                    append_fg_escape(out, t);
                    out.push(CHAR_UPPER_HALF);
                    out.push_str(ANSI_RESET);
                }
                (None, Some(b)) => {
                    append_fg_escape(out, b);
                    out.push(CHAR_LOWER_HALF);
                    out.push_str(ANSI_RESET);
                }
                (Some(t), Some(b)) if t == b => {
                    append_fg_escape(out, t);
                    out.push(CHAR_FULL_BLOCK);
                    out.push_str(ANSI_RESET);
                }
                (Some(t), Some(b)) => {
                    append_fg_escape(out, t);
                    append_bg_escape(out, b);
                    out.push(CHAR_UPPER_HALF);
                    out.push_str(ANSI_RESET);
                }
            },
        }
    }
}

/// Default headline displayed next to the CLI Ferris mascot.
pub const DEFAULT_BANNER_HEADLINE: &str = "Fast Local MoE Inference & Coding Agent in Rust";

/// Default subtitle displayed next to the CLI Ferris mascot.
pub const DEFAULT_BANNER_SUBTITLE: &str = "Vulkan · Metal · WebGPU · CPU • /help for commands";

/// Default extra lines displayed when `/ferris` is invoked.
pub const HAPPY_BANNER_EXTRA_LINES: [&str; 2] = [
    "✦ Engine ready — sparse MoE routing and local compute active.",
    "♦ Running locally with zero cloud dependencies.",
];

/// Renders the standalone 11-line colored half-block Ferris mascot.
#[must_use]
pub fn render_ferris_cli_mascot(mood: FerrisCliMood, color_mode: ColorMode) -> String {
    let mut out = String::with_capacity(RENDER_BUFFER_CAPACITY);
    for line_idx in 0..FERRIS_TERMINAL_LINES {
        append_ferris_mascot_line(&mut out, line_idx, mood, color_mode);
        out.push('\n');
    }
    out
}

/// Renders the cutified Ferris mascot with default CLI headline and mood-specific status lines.
#[must_use]
pub fn render_default_ferris_cli_banner(mood: FerrisCliMood, color_mode: ColorMode) -> String {
    let extra: &[&str] = match mood {
        FerrisCliMood::Friendly => &[],
        FerrisCliMood::Happy => &HAPPY_BANNER_EXTRA_LINES,
    };
    render_ferris_cli_banner(
        DEFAULT_BANNER_HEADLINE,
        DEFAULT_BANNER_SUBTITLE,
        extra,
        mood,
        color_mode,
    )
}

/// Renders the cutified Ferris mascot side-by-side with CLI session metadata lines.
#[must_use]
pub fn render_ferris_cli_banner(
    headline: &str,
    subtitle: &str,
    extra_lines: &[&str],
    mood: FerrisCliMood,
    color_mode: ColorMode,
) -> String {
    let mut out = String::with_capacity(RENDER_BUFFER_CAPACITY);
    for line_idx in 0..FERRIS_TERMINAL_LINES {
        out.push_str("  ");
        append_ferris_mascot_line(&mut out, line_idx, mood, color_mode);
        out.push_str("   ");

        match line_idx {
            1 => {
                if color_mode == ColorMode::TrueColor {
                    out.push_str(ANSI_BOLD_ORANGE);
                    out.push_str("◆ ferrisLM");
                    out.push_str(ANSI_RESET);
                    out.push_str(" — ");
                    out.push_str(ANSI_BOLD_CYAN);
                    out.push_str(headline);
                    out.push_str(ANSI_RESET);
                } else {
                    out.push_str("ferrisLM — ");
                    out.push_str(headline);
                }
            }
            2 => {
                if color_mode == ColorMode::TrueColor {
                    out.push_str(ANSI_MUTED_SLATE);
                    out.push_str(subtitle);
                    out.push_str(ANSI_RESET);
                } else {
                    out.push_str(subtitle);
                }
            }
            idx if idx >= 4 => {
                if let Some(&info_line) = extra_lines.get(idx - 4) {
                    out.push_str(info_line);
                }
            }
            _ => {}
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_render_ferris_cli_mascot_truecolor_and_plaintext() {
        let colored = render_ferris_cli_mascot(FerrisCliMood::Friendly, ColorMode::TrueColor);
        assert_eq!(colored.lines().count(), FERRIS_TERMINAL_LINES);
        assert!(
            colored.contains("\x1b[38;2;"),
            "TrueColor mascot output must contain 24-bit ANSI foreground escapes"
        );
        assert!(
            colored.contains(CHAR_UPPER_HALF) || colored.contains(CHAR_FULL_BLOCK),
            "TrueColor mascot output must contain Unicode block characters"
        );

        let plain = render_ferris_cli_mascot(FerrisCliMood::Happy, ColorMode::PlainText);
        assert_eq!(plain.lines().count(), FERRIS_TERMINAL_LINES);
        assert!(
            !plain.contains("\x1b["),
            "PlainText mascot output must not contain ANSI escape codes"
        );
    }

    #[test]
    fn test_render_ferris_cli_banner_includes_metadata() {
        let banner = render_ferris_cli_banner(
            "Interactive Chat",
            "100% On-Device Rust MoE Engine",
            &["Backend: metal", "Mode: Persistent"],
            FerrisCliMood::Happy,
            ColorMode::TrueColor,
        );
        assert_eq!(banner.lines().count(), FERRIS_TERMINAL_LINES);
        assert!(banner.contains("Interactive Chat"));
        assert!(banner.contains("Backend: metal"));
    }
}
