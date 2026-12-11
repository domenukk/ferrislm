// verification-level: V5
//! ANSI renderer: escape-free plain mode, exact table layout, wrapping never splits escapes.
#![cfg(test)]

use flm_markdown::{
    AnsiTheme, ColorEnv, ColorMode, RenderOptions, color_mode_from_values, parse, render_ansi,
    render_ansi_with_theme,
};
use unicode_width::UnicodeWidthStr;

const ESC: char = '\u{1b}';
const CSI: &str = "\u{1b}[";
const SGR_TERMINATOR: char = 'm';
const RESET: &str = "\u{1b}[0m";

const fn opts(width: u16, color: ColorMode) -> RenderOptions {
    RenderOptions { width, color }
}

/// Removes complete SGR sequences; asserts on a malformed one so tests catch split escapes.
fn strip_sgr(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some((before, after)) = rest.split_once(CSI) {
        out.push_str(before);
        let Some((params, tail)) = after.split_once(SGR_TERMINATOR) else {
            assert!(
                after.contains(SGR_TERMINATOR),
                "unterminated escape in {text:?}"
            );
            break;
        };
        assert!(
            params.chars().all(|c| c.is_ascii_digit() || c == ';'),
            "malformed SGR parameters in {text:?}"
        );
        rest = tail;
    }
    out.push_str(rest);
    out
}

#[test]
fn no_color_yields_zero_escape_bytes() {
    let env = ColorEnv {
        no_color: Some("1".to_owned()),
        clicolor_force: Some("1".to_owned()),
    };
    let mode = color_mode_from_values(&env, true);
    assert_eq!(mode, ColorMode::Never);
    let doc = parse(
        "# Heading\n\n**bold** *em* ~~strike~~ `code` [link](https://x.y) ![img](a.png)\n\n- [x] a\n- [ ] b\n\n> quote\n\n```rust\nfn main() { let s = \"hi\"; } // c\n```\n\n| a | b |\n|---|--:|\n| 1 | 2 |\n\n---\n\n<b>raw</b>\n",
    );
    let plain = render_ansi(&doc, &opts(60, mode));
    assert!(
        !plain.contains(ESC),
        "plain output leaked an escape: {plain:?}"
    );
    assert!(!plain.as_bytes().contains(&0x1b));
    let coloured = render_ansi(&doc, &opts(60, ColorMode::Always));
    assert!(coloured.contains(ESC));
    assert_eq!(strip_sgr(&coloured), plain, "colour must not change layout");
}

#[test]
fn plain_theme_matches_never_mode() {
    let doc = parse("# T\n\ntext **b**\n");
    let never = render_ansi(&doc, &opts(40, ColorMode::Never));
    let plain_theme =
        render_ansi_with_theme(&doc, &opts(40, ColorMode::Always), &AnsiTheme::plain());
    assert_eq!(never, plain_theme);
    assert_eq!(never, "# T\n\ntext b\n");
}

#[test]
fn table_borders_align_exactly() {
    let doc = parse(
        "| Name | Qty | Price |\n|:-----|:---:|------:|\n| Apple | 3 | 1.50 |\n| Kiwi | 12 | 0.25 |\n",
    );
    let rendered = render_ansi(&doc, &opts(80, ColorMode::Never));
    let expected = "\
┌───────┬─────┬───────┐
│ Name  │ Qty │ Price │
├───────┼─────┼───────┤
│ Apple │  3  │  1.50 │
│ Kiwi  │ 12  │  0.25 │
└───────┴─────┴───────┘
";
    assert_eq!(rendered, expected);
    let coloured = render_ansi(&doc, &opts(80, ColorMode::Always));
    assert_eq!(strip_sgr(&coloured), expected);
    for line in coloured.lines() {
        assert_eq!(strip_sgr(line).width(), 23, "{line:?}");
    }
}

#[test]
fn wide_table_shrinks_to_the_terminal() {
    let doc = parse(
        "| key | value |\n|---|---|\n| k | a very long value that must wrap inside its column |\n",
    );
    let rendered = render_ansi(&doc, &opts(30, ColorMode::Never));
    let widths: Vec<usize> = rendered.lines().map(UnicodeWidthStr::width).collect();
    assert!(widths.iter().all(|w| *w <= 30), "{rendered}");
    assert!(
        widths
            .windows(2)
            .all(|pair| matches!(pair, [a, b] if a == b)),
        "borders misaligned:\n{rendered}"
    );
    assert!(
        rendered.lines().count() > 5,
        "long cell should wrap:\n{rendered}"
    );
}

#[test]
fn wrapping_never_splits_escape_sequences() {
    let doc = parse(
        "Some **strongly emphasised words that certainly exceed** the *available terminal width* and keep `inline code spans` intact while wrapping across several lines.\n",
    );
    let width = 28;
    let rendered = render_ansi(&doc, &opts(width, ColorMode::Always));
    assert!(rendered.lines().count() > 3);
    for line in rendered.lines() {
        let visible = strip_sgr(line);
        assert!(
            visible.width() <= usize::from(width),
            "{visible:?} is wider than {width}"
        );
        assert!(!visible.ends_with(' '), "trailing space in {visible:?}");
        if line.contains(ESC) {
            assert!(
                line.ends_with(RESET),
                "style leaks past the line end: {line:?}"
            );
        }
    }
    let plain = render_ansi(&doc, &opts(width, ColorMode::Never));
    assert_eq!(strip_sgr(&rendered), plain);
}

#[test]
fn block_layout_snapshot() {
    let doc = parse(
        "## Title\n\n1. first\n2. second\n   - nested\n\n- [x] done\n- [ ] todo\n\n> quoted *text*\n>\n> more\n\n```py\nprint(\"hi\")\n```\n\n```\nplain\n```\n\n---\n\nSee [docs](https://example.com) and <https://auto.link>.\n",
    );
    let rendered = render_ansi(&doc, &opts(40, ColorMode::Never));
    let expected = "\
## Title

1. first
2. second
   • nested

• [x] done
• [ ] todo

│ quoted text
│
│ more

▸ py
│ print(\"hi\")

▸ text
│ plain

────────────────────────────────────────

See docs (https://example.com) and
https://auto.link.
";
    assert_eq!(rendered, expected);
}

#[test]
fn code_lines_are_not_wrapped_but_styles_are_closed_per_line() {
    let long = "x".repeat(120);
    let doc = parse(&format!("```rust\n// {long}\nfn f() {{}}\n```\n"));
    let rendered = render_ansi(&doc, &opts(40, ColorMode::Always));
    let lines: Vec<&str> = rendered.lines().collect();
    assert_eq!(lines.len(), 3, "label + two code lines: {rendered:?}");
    assert!(
        lines.get(1).is_some_and(|l| strip_sgr(l).width() > 40),
        "code is never wrapped"
    );
    for line in lines.iter().skip(1) {
        assert!(line.contains(CSI), "code line without any escape: {line:?}");
        assert!(
            line.rsplit_once(CSI)
                .is_some_and(|(_, tail)| tail.starts_with("0m")),
            "style leaks past the end of {line:?}"
        );
    }
}

#[test]
fn empty_document_renders_empty_string() {
    assert_eq!(render_ansi(&parse(""), &opts(80, ColorMode::Never)), "");
}

#[test]
fn renders_inline_math_display_math_and_unfenced_ascii_art_in_terminal() {
    let md = "Relation $\\alpha + \\beta \\leq \\gamma$ and $x_1 + x_2 = y_1 * y_2$ in prose.\n\n\
              $$\\frac{x_1 + 1}{y_2 - 1}$$\n\n\
              $$I_2 = \\begin{pmatrix} 1 & 0 \\\\ 0 & 1 \\end{pmatrix}$$\n\n\
              > [!TIP]\n\
              > Verify with `cargo test`.\n\n\
              +-------+     +-------+\n\
              | Input | --> | Model |\n\
              +-------+     +-------+\n";
    let doc = parse(md);
    let plain = render_ansi(&doc, &opts(80, ColorMode::Never));
    assert!(
        plain.contains("α + β ≤ γ"),
        "expected inline Unicode math in:\n{plain}"
    );
    assert!(
        plain.contains("x₁ + x₂ = y₁ · y₂"),
        "expected underscored/asterisked math in:\n{plain}"
    );
    assert!(
        plain.contains("▸ math"),
        "expected display math block label in:\n{plain}"
    );
    assert!(
        plain.contains("(x₁ + 1)/(y₂ − 1)"),
        "expected display fraction in:\n{plain}"
    );
    assert!(
        plain.contains("⎛ 1  0 ⎞") && plain.contains("I₂ = ⎝ 0  1 ⎠"),
        "expected 2D matrix in:\n{plain}"
    );
    assert!(
        plain.contains("│ 💡 Tip") && !plain.contains("[!TIP]"),
        "expected styled GitHub alert header in:\n{plain}"
    );
    assert!(
        plain.contains("▸ ascii"),
        "expected promoted ascii block in:\n{plain}"
    );
    assert!(
        plain.contains("| Input | --> | Model |"),
        "expected ascii diagram in:\n{plain}"
    );
    let coloured = render_ansi(&doc, &opts(80, ColorMode::Always));
    assert_eq!(strip_sgr(&coloured), plain);
}
