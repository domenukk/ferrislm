//! Deterministic glob matching (`*`, `?`, `[...]`) and discovered instruction document models.

use serde::{Deserialize, Serialize};

const fn default_true() -> bool {
    true
}

fn match_char_class(pat: &[char], open_bracket: usize, tch: char) -> Option<(bool, usize)> {
    let mut idx = open_bracket.saturating_add(1);
    let negated = matches!(pat.get(idx), Some('!' | '^'));
    if negated {
        idx = idx.saturating_add(1);
    }
    let first_member_idx = idx;
    let mut matched = false;
    while let Some(&ch) = pat.get(idx) {
        if ch == ']' && idx > first_member_idx {
            let ok = if negated { !matched } else { matched };
            return Some((ok, idx.saturating_add(1)));
        }
        if pat.get(idx.saturating_add(1)) == Some(&'-')
            && let Some(&end_ch) = pat.get(idx.saturating_add(2))
            && end_ch != ']'
        {
            if (ch..=end_ch).contains(&tch) {
                matched = true;
            }
            idx = idx.saturating_add(3);
        } else {
            if ch == tch {
                matched = true;
            }
            idx = idx.saturating_add(1);
        }
    }
    None
}

fn glob_match_slice(pat: &[char], subject: &[char]) -> bool {
    let mut p = 0usize;
    let mut t = 0usize;
    let mut star_idx: Option<usize> = None;
    let mut match_t = 0usize;
    while let Some(&tch) = subject.get(t) {
        if pat.get(p) == Some(&'[')
            && let Some((class_ok, next_p)) = match_char_class(pat, p, tch)
        {
            if class_ok {
                p = next_p;
                t += 1;
                continue;
            }
        } else if let Some(&pch) = pat.get(p)
            && (pch == '?' || (pch != '*' && pch == tch))
        {
            p += 1;
            t += 1;
            continue;
        } else if pat.get(p) == Some(&'*') {
            star_idx = Some(p);
            match_t = t;
            p += 1;
            continue;
        }
        if let Some(s_idx) = star_idx {
            p = s_idx + 1;
            match_t += 1;
            t = match_t;
        } else {
            return false;
        }
    }
    while pat.get(p) == Some(&'*') {
        p += 1;
    }
    p == pat.len()
}

/// Deterministic glob matcher supporting `*`, `?`, and `[...]` character classes.
#[must_use]
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let pat: Vec<char> = pattern.trim().chars().collect();
    let subject: Vec<char> = text.trim().chars().collect();
    glob_match_slice(&pat, &subject)
}

/// Source ecosystem of a discovered instruction document (`L132.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EcosystemSourceKind {
    /// `.flm/` project configuration directory.
    Flm,
    /// `.ferrislm/` project configuration directory.
    FerrisLm,
    /// `.claude/` or `CLAUDE.md` ecosystem files.
    Claude,
    /// `.opencode/` or `opencode.json` ecosystem files.
    OpenCode,
    /// `.cursor/rules/*.mdc` rule files.
    CursorRule,
    /// `.github/copilot-instructions.md` instructions file.
    CopilotInstructions,
}

/// Instruction or rule document discovered via zero-migration ecosystem compatibility (`L132.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstructionDocument {
    /// Path where the document was loaded from.
    pub source_path: String,
    /// Ecosystem classification.
    pub kind: EcosystemSourceKind,
    /// Optional rule description (e.g. from `.cursor/rules/*.mdc` frontmatter).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Optional file glob patterns this rule applies to.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub globs: Vec<String>,
    /// Whether this instruction document applies unconditionally to every turn.
    #[serde(default = "default_true")]
    pub always_apply: bool,
    /// Markdown instruction content.
    pub content: String,
}
