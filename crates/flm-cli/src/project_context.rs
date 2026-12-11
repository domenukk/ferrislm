#![forbid(unsafe_code)]
//! Automatic project context discovery for CLI sessions.
//!
//! Walks from the working directory up to the project/git root discovering project instructions
//! (`CLAUDE.md`, `FLM.md`, `AGENTS.md`, `.ferrislm/instructions.md`) and VCS state (`git status --short`,
//! `git log -n 3 --oneline`), formatting them into `<project_context>` for initial prompt injection.

use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
};

/// Candidate instruction file names searched from `workdir` up to project root.
pub const INSTRUCTION_FILE_NAMES: &[&str] = &[
    "CLAUDE.md",
    "FLM.md",
    "AGENTS.md",
    ".ferrislm/instructions.md",
];

/// Discovered project context elements for initial system prompt injection.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ProjectContext {
    /// Discovered instruction files with relative labels and trimmed content: `[(label, content)]`.
    pub instructions: Vec<(String, String)>,
    /// Formatted output of `git status --short`, if inside a git repository.
    pub git_status: Option<String>,
    /// Formatted output of `git log -n 3 --oneline`, if inside a git repository.
    pub recent_commits: Option<String>,
}

impl ProjectContext {
    /// Returns true if no project context elements (instructions or git state) were found.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.instructions.is_empty()
            && self.git_status.as_deref().unwrap_or("").is_empty()
            && self.recent_commits.as_deref().unwrap_or("").is_empty()
    }

    /// Formats the project context into a `<project_context>` block for system prompt injection.
    #[must_use]
    pub fn render(&self) -> Option<String> {
        if self.is_empty() {
            return None;
        }

        let mut out = String::from("<project_context>\n");

        for (name, content) in &self.instructions {
            let safe_name = sanitize_single_line_label(name);
            let safe_content = sanitize_project_context_body(content);
            out.push_str("## Instructions from ");
            out.push_str(&safe_name);
            out.push('\n');
            out.push_str(&safe_content);
            out.push_str("\n\n");
        }

        if let Some(ref status) = self.git_status {
            out.push_str("## Git Status (`git status --short`)\n");
            if status.is_empty() {
                out.push_str("(clean)\n\n");
            } else {
                let safe_status = sanitize_git_status(status);
                out.push_str(&safe_status);
                out.push_str("\n\n");
            }
        }

        if let Some(ref commits) = self.recent_commits
            && !commits.is_empty()
        {
            let safe_commits = sanitize_git_commits(commits);
            out.push_str("## Recent Commits (`git log -n 3 --oneline`)\n");
            out.push_str(&safe_commits);
            out.push_str("\n\n");
        }

        let trimmed = out.trim_end();
        Some(format!("{trimmed}\n</project_context>"))
    }
}

/// Sanitizes a file path or label to a single line with neutralized control characters and role delimiters.
#[must_use]
pub fn sanitize_single_line_label(label: &str) -> String {
    let mut flat = String::with_capacity(label.len());
    for ch in label.chars() {
        match ch {
            '\n' => flat.push_str("\\n"),
            '\r' => flat.push_str("\\r"),
            '\0' => flat.push_str("\\0"),
            '<' => flat.push_str("&lt;"),
            '>' => flat.push_str("&gt;"),
            c if c.is_control() => flat.push(' '),
            c => flat.push(c),
        }
    }
    flm_agent::hardening::neutralize_chatml_delimiters(&flat)
}

/// Sanitizes instruction body text (`AGENTS.md`, `CLAUDE.md`, etc.) using `llm_tool` quarantine features
/// so it cannot inject actions, tool calls, or break out of `<project_context>`.
#[must_use]
pub fn sanitize_project_context_body(text: &str) -> String {
    flm_agent::hardening::sanitize_project_instructions(text)
}

fn is_valid_git_status_line(line: &str) -> bool {
    let bytes = line.as_bytes();
    if bytes.len() < 4 || bytes.get(2).copied() != Some(b' ') {
        return false;
    }
    let is_status_char = |b: Option<u8>| {
        matches!(
            b,
            Some(b' ' | b'M' | b'T' | b'A' | b'D' | b'R' | b'C' | b'U' | b'?' | b'!')
        )
    };
    let b0 = bytes.first().copied();
    let b1 = bytes.get(1).copied();
    is_status_char(b0) && is_status_char(b1) && !(b0 == Some(b' ') && b1 == Some(b' '))
}

fn is_valid_git_commit_line(line: &str) -> bool {
    let Some((sha, _rest)) = line.split_once(' ') else {
        return false;
    };
    sha.len() >= 7 && sha.len() <= 40 && sha.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Sanitizes `git status --short` output.
///
/// Multiline filenames are folded onto their status line (`\n` -> `\\n`)
/// and XML/role delimiters or markdown headers cannot be injected.
#[must_use]
pub fn sanitize_git_status(raw: &str) -> String {
    let neutralized = sanitize_project_context_body(raw);
    let mut entries: Vec<String> = Vec::new();
    for line in neutralized.lines() {
        let clean_line = line
            .replace('\r', "\\r")
            .replace('<', "&lt;")
            .replace('>', "&gt;");
        if is_valid_git_status_line(&clean_line) || entries.is_empty() {
            let safe_entry = if clean_line.trim_start().starts_with('#') {
                clean_line.replace('#', "&#35;")
            } else {
                clean_line
            };
            entries.push(safe_entry);
        } else if let Some(last) = entries.last_mut() {
            last.push_str("\\n");
            last.push_str(&clean_line.replace('#', "&#35;"));
        }
    }
    entries.join("\n")
}

/// Sanitizes `git log --oneline` output so multiline commit subjects are folded onto their commit line (`\n` -> `\\n`)
/// and XML/role delimiters or markdown headers cannot be injected.
#[must_use]
pub fn sanitize_git_commits(raw: &str) -> String {
    let neutralized = sanitize_project_context_body(raw);
    let mut entries: Vec<String> = Vec::new();
    for line in neutralized.lines() {
        let clean_line = line
            .replace('\r', "\\r")
            .replace('<', "&lt;")
            .replace('>', "&gt;");
        if is_valid_git_commit_line(&clean_line) || entries.is_empty() {
            let safe_entry = if clean_line.trim_start().starts_with('#') {
                clean_line.replace('#', "&#35;")
            } else {
                clean_line
            };
            entries.push(safe_entry);
        } else if let Some(last) = entries.last_mut() {
            last.push_str("\\n");
            last.push_str(&clean_line.replace('#', "&#35;"));
        }
    }
    entries.join("\n")
}

fn execute_git_command(args: &[&str], workdir: &Path) -> Option<String> {
    let output = match std::process::Command::new("git")
        .arg("-c")
        .arg("core.quotePath=true")
        .args(args)
        .current_dir(workdir)
        .output()
    {
        Ok(out) => out,
        Err(err) => {
            tracing::debug!("git command {:?} failed: {err}", args);
            return None;
        }
    };

    if output.status.success() {
        let text = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        Some(text)
    } else {
        None
    }
}

/// Gathers `git status --short` output in `workdir`.
#[must_use]
pub fn get_git_status(workdir: &Path) -> Option<String> {
    execute_git_command(&["status", "--short"], workdir).map(|s| sanitize_git_status(&s))
}

/// Gathers `git log -n 3 --oneline` output in `workdir`.
#[must_use]
pub fn get_git_recent_commits(workdir: &Path) -> Option<String> {
    execute_git_command(&["log", "-n", "3", "--oneline"], workdir).map(|s| sanitize_git_commits(&s))
}

const WINDOWS_PATH_SEP: char = '\\';
const POSIX_PATH_SEP: &str = "/";

/// Collects instruction files by traversing from `workdir` up to `git_root`.
#[must_use]
pub fn collect_project_instructions(workdir: &Path) -> Vec<(String, String)> {
    let mut current = if workdir.is_relative() {
        std::env::current_dir()
            .unwrap_or_else(|err| {
                tracing::debug!("current_dir failed: {err}");
                PathBuf::from(".")
            })
            .join(workdir)
    } else {
        workdir.to_path_buf()
    };
    match flm_config::security::canonicalize_clean(&current) {
        Ok(canon) => current = canon,
        Err(err) => tracing::debug!("canonicalize failed: {err}"),
    }

    let root = flm_config::find_project_root(&current);
    let mut dir_chain = Vec::new();
    let mut d = current.as_path();
    loop {
        dir_chain.push(d.to_path_buf());
        if d == root.as_path() {
            break;
        }
        match d.parent() {
            Some(p) => d = p,
            None => break,
        }
    }
    dir_chain.reverse();

    let mut instructions = Vec::new();
    let mut seen_paths = HashSet::new();

    for dir in &dir_chain {
        for &rel_name in INSTRUCTION_FILE_NAMES {
            let candidate = dir.join(rel_name);
            if candidate.is_file() {
                let canon =
                    flm_config::security::canonicalize_clean(&candidate).unwrap_or_else(|err| {
                        tracing::debug!("canonicalize candidate failed: {err}");
                        candidate.clone()
                    });
                if seen_paths.insert(canon) {
                    match fs::read_to_string(&candidate) {
                        Ok(content) => {
                            let trimmed = content.trim();
                            if !trimmed.is_empty() {
                                let label = candidate
                                    .strip_prefix(&root)
                                    .unwrap_or(&candidate)
                                    .to_string_lossy()
                                    .replace(WINDOWS_PATH_SEP, POSIX_PATH_SEP);
                                instructions.push((label, trimmed.to_owned()));
                            }
                        }
                        Err(err) => {
                            tracing::debug!(
                                "read_to_string failed for {}: {err}",
                                candidate.display()
                            );
                        }
                    }
                }
            }
        }
    }

    instructions
}

/// Collects full project context including instruction files and git status.
#[must_use]
pub fn collect_project_context(workdir: &Path) -> ProjectContext {
    let instructions = collect_project_instructions(workdir);
    let git_status = get_git_status(workdir);
    let recent_commits = get_git_recent_commits(workdir);

    ProjectContext {
        instructions,
        git_status,
        recent_commits,
    }
}

/// Discovers project context starting from `workdir` and renders it as `<project_context>`.
#[must_use]
pub fn discover_project_context(workdir: &Path) -> Option<String> {
    let ctx = collect_project_context(workdir);
    ctx.render()
}
