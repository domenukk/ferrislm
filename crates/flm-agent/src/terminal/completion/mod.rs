#![forbid(unsafe_code)]
//! Shared Rust Interactive Shell (`flm-box`) & IPython-Grade Python (`MontyRepl`) Intelligence (`L116.A.1`, `L116.C.1`, `L181.B`).
//!
//! - Context-aware `Tab` completion (`complete_terminal_input`) for `sh` applets, `--flags`, `$ENV`, `BoxVfs` paths,
//!   Python keywords/builtins, `%magic` commands, `!cmd` escapes, live session variables, and `tools.*` / `llm.*` / `agent.*` / `mobile.*` namespaces.
//! - Semantic syntax highlighting (`highlight_terminal_input`) returning typed [`HighlightedSpan`]s for both CLI and Flutter UI.
//! - `IPython` introspection & magic preprocessor (`preprocess_ipython_command`: `obj?`, `obj??`, `%pwd`, `%cd`, `%env`,
//!   `%whos`, `%who`, `%time`, `%timeit`, `%history`, `%reset`, `%lsmagic`, and `!shell_cmd`).

mod ipython;

use std::collections::BTreeMap;

use flm_box::{BoxEnv, BoxVfs, MAN_PAGES, lookup_man_page};
use flm_common::terminal::TerminalEngineKind;
pub use ipython::{
    IpythonEnvAction, IpythonEnvDirective, IpythonPreprocessOutcome, is_hidden_ipython_var,
    preprocess_ipython_command,
};
use serde::{Deserialize, Serialize};

use super::flm_box::sandboxed_python_tool_names_slice;

const BADGE_APPLET: &str = "applet";
const BADGE_FLAG: &str = "flag";
const BADGE_SUBCOMMAND: &str = "subcmd";
const BADGE_MAN: &str = "man";
const BADGE_DIR: &str = "dir";
const BADGE_FILE: &str = "file";
const BADGE_ENV: &str = "env";
const BADGE_MAGIC: &str = "magic";
const BADGE_BRIDGE: &str = "bridge";
const BADGE_NAMESPACE: &str = "namespace";
const BADGE_BUILTIN: &str = "builtin";
const BADGE_KEYWORD: &str = "keyword";
const BADGE_VARIABLE: &str = "variable";

/// Strongly-typed category badge for a [`CompletionCandidate`] (`L181.B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompletionBadgeKind {
    /// Built-in shell applet (`ls`, `rg`, `cargo`, `git`, `jj`).
    Applet,
    /// CLI flag (`-n`, `--line-number`).
    Flag,
    /// CLI subcommand (`cargo check`, `jj status`).
    Subcommand,
    /// Manual page topic (`man rg`).
    ManPage,
    /// Virtual or workspace directory path.
    Directory,
    /// Virtual or workspace regular file path.
    File,
    /// Shell environment variable (`$PWD`, `$PATH`).
    EnvVar,
    /// `IPython` `%magic` command (`%whos`, `%timeit`, `%cd`).
    Magic,
    /// Dynamic host/tool bridge method (`llm.models`, `tools.grep`, `agent.run`, `mobile.poll_events`).
    Bridge,
    /// Dynamic bridge namespace (`llm.*`, `tools.*`, `agent.*`, `mobile.*`).
    Namespace,
    /// Python 3.12 built-in function (`len`, `sorted`, `enumerate`).
    Builtin,
    /// Shell or Python keyword (`if`, `for`, `def`, `import`).
    Keyword,
    /// Live interactive REPL session variable.
    Variable,
}

impl CompletionBadgeKind {
    /// Returns the canonical lowercase badge identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Applet => BADGE_APPLET,
            Self::Flag => BADGE_FLAG,
            Self::Subcommand => BADGE_SUBCOMMAND,
            Self::ManPage => BADGE_MAN,
            Self::Directory => BADGE_DIR,
            Self::File => BADGE_FILE,
            Self::EnvVar => BADGE_ENV,
            Self::Magic => BADGE_MAGIC,
            Self::Bridge => BADGE_BRIDGE,
            Self::Namespace => BADGE_NAMESPACE,
            Self::Builtin => BADGE_BUILTIN,
            Self::Keyword => BADGE_KEYWORD,
            Self::Variable => BADGE_VARIABLE,
        }
    }

    /// Classifies a badge string (falling back to [`Self::Variable`] for runtime Python type names like `"int"`/`"list"`).
    #[must_use]
    pub fn classify(raw: &str) -> Self {
        match raw {
            BADGE_APPLET => Self::Applet,
            BADGE_FLAG => Self::Flag,
            BADGE_SUBCOMMAND => Self::Subcommand,
            BADGE_MAN => Self::ManPage,
            BADGE_DIR => Self::Directory,
            BADGE_FILE => Self::File,
            BADGE_ENV => Self::EnvVar,
            BADGE_MAGIC => Self::Magic,
            BADGE_BRIDGE => Self::Bridge,
            BADGE_NAMESPACE => Self::Namespace,
            BADGE_BUILTIN => Self::Builtin,
            BADGE_KEYWORD => Self::Keyword,
            _ => Self::Variable,
        }
    }
}

/// Single completion candidate returned by [`complete_terminal_input`] (`L116.C.1`, `L181.B`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletionCandidate {
    /// Text to insert (or full token replacement).
    pub insert_text: String,
    /// Display label in the autocomplete popup.
    pub display_label: String,
    /// Kind/type badge (`"applet"`, `"flag"`, `"dir"`, `"file"`, `"magic"`, `"bridge"`, or Python type).
    pub kind_badge: String,
    /// Brief documentation or signature summary.
    pub detail: String,
}

impl CompletionCandidate {
    /// Returns the strongly-typed [`CompletionBadgeKind`] for this candidate (`L181.B`).
    #[must_use]
    pub fn badge_kind(&self) -> CompletionBadgeKind {
        CompletionBadgeKind::classify(&self.kind_badge)
    }
}

/// Result of completing `line` at `cursor_byte_pos` (`L116.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TerminalCompletionResult {
    /// Start byte offset of the token being replaced in `line`.
    pub replace_start: usize,
    /// End byte offset of the token being replaced in `line`.
    pub replace_end: usize,
    /// Longest common prefix across all `candidates` (for single-`Tab` inline expansion).
    pub common_prefix: String,
    /// Ranked completion candidates.
    pub candidates: Vec<CompletionCandidate>,
}

/// Semantic token classification for terminal input syntax highlighting (`L116.C.1`, `L181.B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TerminalHighlightKind {
    /// Valid command/applet or Python built-in function.
    CommandOrBuiltin,
    /// Language keyword (`if`, `for`, `def`, `return`, `import`, `export`).
    Keyword,
    /// CLI flag (`-n`, `--help`, `--sort`) or `IPython` `%magic` / `?` introspection / `!cmd`.
    FlagOrMagic,
    /// Quoted string literal (`"..."` or `'...'`).
    StringLiteral,
    /// Environment variable (`$PATH`) or Python bridge namespace (`tools.`, `llm.`, `agent.`, `mobile.`).
    VariableOrNamespace,
    /// Pipe, redirection, arithmetic, comparison, or job-control operator (`|`, `&&`, `||`, `>`, `==`).
    Operator,
    /// Trailing comment (`# ...`).
    Comment,
    /// Numeric literal.
    Number,
    /// Ordinary identifier or path argument.
    Identifier,
}

/// Contiguous highlighted span `[start_byte..end_byte)` in an input string (`L116.C.1`, `L181.B`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HighlightedSpan {
    /// Inclusive start UTF-8 byte index in `line`.
    pub start_byte: usize,
    /// Exclusive end UTF-8 byte index in `line`.
    pub end_byte: usize,
    /// Semantic token classification.
    pub kind: TerminalHighlightKind,
}

const PYTHON_KEYWORDS: &[&str] = &[
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue",
    "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if", "import",
    "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try", "while",
    "with", "yield",
];

pub(super) const PYTHON_BUILTINS: &[(&str, &str)] = &[
    (
        "len",
        "len(obj) -> int: Return number of items in a container",
    ),
    (
        "print",
        "print(*values) -> None: Print values to terminal stdout",
    ),
    (
        "range",
        "range(stop) or range(start, stop[, step]) -> list[int]",
    ),
    ("sorted", "sorted(iterable, *, reverse=False) -> list"),
    ("sum", "sum(iterable, start=0) -> number"),
    ("min", "min(iterable) -> minimum element"),
    ("max", "max(iterable) -> maximum element"),
    ("abs", "abs(x) -> absolute magnitude"),
    ("round", "round(number[, ndigits]) -> rounded value"),
    (
        "enumerate",
        "enumerate(iterable, start=0) -> iterator of (index, value)",
    ),
    ("zip", "zip(*iterables) -> list of tuples"),
    ("dict", "dict(**kwargs) -> dictionary mapping"),
    ("list", "list(iterable) -> mutable list"),
    ("set", "set(iterable) -> unique element set"),
    ("tuple", "tuple(iterable) -> immutable tuple"),
    ("int", "int(x) -> integer"),
    ("float", "float(x) -> floating-point number"),
    ("str", "str(x) -> string representation"),
    ("bool", "bool(x) -> boolean truth value"),
    ("repr", "repr(obj) -> canonical string representation"),
    ("isinstance", "isinstance(obj, class_or_tuple) -> bool"),
    (
        "dir",
        "dir([obj]) -> list[str]: List names in scope or attributes on obj",
    ),
    (
        "help",
        "help([obj]) -> str: Display interactive documentation and signatures",
    ),
    ("type", "type(obj) -> str: Return runtime type name of obj"),
    ("open", "open(path, mode='r', encoding='utf-8') -> handle"),
];

pub(super) const IPYTHON_MAGICS: &[(&str, &str)] = &[
    (
        "%pwd",
        "Print current working directory shared with flm-box",
    ),
    (
        "%cd",
        "Change current working directory shared with flm-box (%cd <path> | -)",
    ),
    (
        "%env",
        "Inspect or update session environment variables (%env [KEY[=VAL]])",
    ),
    (
        "%whos",
        "Display table of all interactive session variables, types, and values",
    ),
    (
        "%who",
        "Print compact list of interactive session variable names",
    ),
    (
        "%time",
        "Measure wall-clock execution time of a single statement (%time stmt)",
    ),
    (
        "%timeit",
        "Benchmark expression across measured runs (%timeit [-n N] [-r R] expr)",
    ),
    ("%history", "Print numbered In [n] / Out[n] command history"),
    (
        "%reset",
        "Clear all interactive session variables and history",
    ),
    ("%lsmagic", "List all available IPython line magics"),
];

pub(super) const PYTHON_BRIDGE_METHODS: &[(&str, &str, &str)] = &[
    (
        "llm",
        "llm.models",
        "llm.models() -> list[dict]: List dynamically registered runtime models",
    ),
    (
        "llm",
        "llm.chat",
        "llm.chat(prompt_or_messages, model=None, think=False, format=None) -> dict",
    ),
    (
        "llm",
        "llm.generate",
        "llm.generate(prompt, model=None, think=False, format=None) -> str",
    ),
    (
        "llm",
        "llm.complete",
        "llm.complete(prompt, model=None, think=False, format=None) -> str",
    ),
    (
        "llm",
        "llm.query",
        "llm.query(prompt, model=None, think=False, format=None) -> str",
    ),
    (
        "llm",
        "llm.batch",
        "llm.batch(prompts, model=None) -> list[str]",
    ),
    (
        "llm",
        "llm.embed",
        "llm.embed(input, model=None) -> list[float]",
    ),
    (
        "agent",
        "agent.run",
        "agent.run(prompt, role='assistant', model_tier='default', max_steps=16) -> dict",
    ),
    (
        "agent",
        "agent.spawn",
        "agent.spawn(prompt, role='worker', model_tier='compact') -> dict",
    ),
    (
        "agent",
        "agent.consult_advisor",
        "agent.consult_advisor(question, context=None) -> dict",
    ),
    (
        "agent",
        "agent.status",
        "agent.status() -> dict: Inspect active agent runtime state",
    ),
    (
        "agents",
        "agents.spawn",
        "agents.spawn(prompt, role='worker', model_tier='compact') -> dict",
    ),
    (
        "agents",
        "agents.status",
        "agents.status() -> dict: Inspect active SubagentSupervisor tasks",
    ),
    (
        "mobile",
        "mobile.device_status",
        "mobile.device_status() -> dict: Query attached mobile device bridge status",
    ),
    (
        "mobile",
        "mobile.start_activity",
        "mobile.start_activity(action, uri=None, extras=None) -> dict",
    ),
    (
        "mobile",
        "mobile.poll_events",
        "mobile.poll_events() -> list[dict]",
    ),
    (
        "tools",
        "tools.file_read",
        "tools.file_read(path, start_line=None, end_line=None) -> str",
    ),
    (
        "tools",
        "tools.file_write",
        "tools.file_write(path, content) -> dict",
    ),
    (
        "tools",
        "tools.search_files",
        "tools.search_files(query, path=None) -> list[dict]",
    ),
    (
        "tools",
        "tools.find_files",
        "tools.find_files(pattern, path=None) -> list[str]",
    ),
    (
        "tools",
        "tools.runtime_status",
        "tools.runtime_status() -> dict",
    ),
];

const PYTHON_NAMESPACES: &[&str] = &["llm", "tools", "agent", "agents", "mobile"];

const SHELL_KEYWORDS: &[&str] = &[
    "if", "then", "elif", "else", "fi", "for", "in", "do", "done", "while", "until", "case",
    "esac", "export", "unset", "local", "read", "shift", "eval", "source", "return", "exit",
    "break", "continue", "set",
];

const CARGO_SUBCOMMANDS: &[(&str, &str)] = &[
    (
        "check",
        "Analyze the current package and report compiler errors",
    ),
    ("test", "Compile and execute unit and integration tests"),
    ("clippy", "Run lint checks to catch common mistakes"),
    ("fmt", "Format all Rust source files in the workspace"),
    ("run", "Compile and execute src/main.rs"),
    ("build", "Compile the current package"),
    ("new", "Create a new Cargo binary or library package"),
    (
        "init",
        "Create a new Cargo package in an existing directory",
    ),
    ("eval", "Compile and execute a standalone .rs script"),
    ("clean", "Remove artifacts that cargo has generated"),
];

const JJ_SUBCOMMANDS: &[(&str, &str)] = &[
    ("status", "Show working copy changes and parent commit"),
    ("diff", "Show unified diff of modified files"),
    ("log", "Show commit DAG history"),
    ("commit", "Record working-copy changes into a commit"),
    ("branch", "Manage branches"),
    ("restore", "Restore paths from parent commit"),
];

const GIT_SUBCOMMANDS: &[(&str, &str)] = &[
    ("status", "Show working tree status"),
    ("diff", "Show changes between commits and working tree"),
    ("log", "Show commit logs"),
    ("commit", "Record changes to the repository"),
    ("branch", "List, create, or delete branches"),
    ("checkout", "Switch branches or restore working tree files"),
    ("restore", "Restore working tree files"),
    (
        "blame",
        "Show what revision and author last modified each line",
    ),
];

fn clamp_to_char_boundary(s: &str, byte_idx: usize) -> usize {
    let mut idx = byte_idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn longest_common_prefix(items: &[CompletionCandidate]) -> String {
    let Some(first) = items.first() else {
        return String::new();
    };
    let mut prefix = first.insert_text.clone();
    for item in items.iter().skip(1) {
        let common_len = prefix
            .chars()
            .zip(item.insert_text.chars())
            .take_while(|(a, b)| a == b)
            .map(|(c, _)| c.len_utf8())
            .sum::<usize>();
        prefix.truncate(common_len);
    }
    prefix
}

fn push_vfs_path_candidates(
    current_token: &str,
    dirs_only: bool,
    box_vfs: &dyn BoxVfs,
    box_env: &BoxEnv,
    candidates: &mut Vec<CompletionCandidate>,
) {
    let (dir_part, file_prefix) = match current_token.rfind('/') {
        Some(slash_idx) => (
            &current_token[..=slash_idx],
            &current_token[slash_idx + 1..],
        ),
        None => ("", current_token),
    };
    let target_dir = if dir_part.is_empty() {
        box_env.cwd.clone()
    } else {
        box_env
            .resolve_path(dir_part)
            .unwrap_or_else(|_err| box_env.cwd.clone())
    };
    match box_vfs.list_dir(&target_dir) {
        Ok(entries) => {
            for entry in entries {
                let is_dir = entry.kind == flm_box::VfsNodeKind::Directory;
                if dirs_only && !is_dir {
                    continue;
                }
                if entry.name.starts_with(file_prefix) {
                    let suffix = if is_dir { "/" } else { "" };
                    let completed = format!("{dir_part}{}{suffix}", entry.name);
                    candidates.push(CompletionCandidate {
                        insert_text: completed,
                        display_label: format!("{}{suffix}", entry.name),
                        kind_badge: if is_dir { BADGE_DIR } else { BADGE_FILE }.to_owned(),
                        detail: if is_dir {
                            "directory".to_owned()
                        } else {
                            format!("{} B", entry.size_bytes)
                        },
                    });
                }
            }
        }
        Err(err) => {
            tracing::debug!(
                ?err,
                ?target_dir,
                "skipping unreadable directory in terminal completion"
            );
        }
    }
}

fn complete_monty_repl_input(
    before_token: &str,
    current_token: &str,
    vfs: Option<&dyn BoxVfs>,
    env: Option<&BoxEnv>,
    repl_vars: &BTreeMap<String, (String, String)>,
    candidates: &mut Vec<CompletionCandidate>,
) {
    if before_token == "%cd" {
        if let (Some(box_vfs), Some(box_env)) = (vfs, env) {
            push_vfs_path_candidates(current_token, true, box_vfs, box_env, candidates);
        }
        return;
    }
    if before_token == "%env" {
        if let Some(box_env) = env {
            for (k, v) in &box_env.vars {
                if k.starts_with(current_token) {
                    candidates.push(CompletionCandidate {
                        insert_text: k.clone(),
                        display_label: k.clone(),
                        kind_badge: BADGE_ENV.to_owned(),
                        detail: v.clone(),
                    });
                }
            }
        }
        return;
    }
    if current_token.starts_with('%') {
        for &(magic, desc) in IPYTHON_MAGICS {
            if magic.starts_with(current_token) {
                candidates.push(CompletionCandidate {
                    insert_text: magic.to_owned(),
                    display_label: magic.to_owned(),
                    kind_badge: BADGE_MAGIC.to_owned(),
                    detail: desc.to_owned(),
                });
            }
        }
    } else if current_token.contains('.') {
        for &(ns, full_method, sig) in PYTHON_BRIDGE_METHODS {
            if full_method.starts_with(current_token) || current_token.strip_prefix(ns) == Some(".")
            {
                candidates.push(CompletionCandidate {
                    insert_text: full_method.to_owned(),
                    display_label: full_method.to_owned(),
                    kind_badge: BADGE_BRIDGE.to_owned(),
                    detail: sig.to_owned(),
                });
            }
        }
        if current_token.starts_with("tools.") {
            for tool_name in sandboxed_python_tool_names_slice() {
                let full = format!("tools.{tool_name}");
                if full.starts_with(current_token)
                    && !candidates.iter().any(|c| c.insert_text == full)
                {
                    candidates.push(CompletionCandidate {
                        insert_text: full.clone(),
                        display_label: format!("{full}()"),
                        kind_badge: BADGE_BRIDGE.to_owned(),
                        detail: format!("Sandboxed agent tool `{full}`"),
                    });
                }
            }
        }
    } else {
        for (var_name, (var_type, var_preview)) in repl_vars {
            if !var_name.starts_with("__") && var_name.starts_with(current_token) {
                candidates.push(CompletionCandidate {
                    insert_text: var_name.clone(),
                    display_label: var_name.clone(),
                    kind_badge: var_type.clone(),
                    detail: var_preview.clone(),
                });
            }
        }
        for &ns in PYTHON_NAMESPACES {
            if ns.starts_with(current_token) {
                candidates.push(CompletionCandidate {
                    insert_text: format!("{ns}."),
                    display_label: format!("{ns}.*"),
                    kind_badge: BADGE_NAMESPACE.to_owned(),
                    detail: format!("ferrisLM {ns} in-process bridge namespace"),
                });
            }
        }
        for &(builtin_name, sig) in PYTHON_BUILTINS {
            if builtin_name.starts_with(current_token) {
                candidates.push(CompletionCandidate {
                    insert_text: builtin_name.to_owned(),
                    display_label: format!("{builtin_name}()"),
                    kind_badge: BADGE_BUILTIN.to_owned(),
                    detail: sig.to_owned(),
                });
            }
        }
        for &kw in PYTHON_KEYWORDS {
            if kw.starts_with(current_token) {
                candidates.push(CompletionCandidate {
                    insert_text: kw.to_owned(),
                    display_label: kw.to_owned(),
                    kind_badge: BADGE_KEYWORD.to_owned(),
                    detail: "Python keyword".to_owned(),
                });
            }
        }
    }
}

fn complete_shell_input(
    before_token: &str,
    current_token: &str,
    vfs: Option<&dyn BoxVfs>,
    env: Option<&BoxEnv>,
    candidates: &mut Vec<CompletionCandidate>,
) {
    let is_command_position = before_token.is_empty()
        || before_token.ends_with('|')
        || before_token.ends_with("&&")
        || before_token.ends_with("||")
        || before_token.ends_with(';');

    if let Some(var_prefix) = current_token.strip_prefix('$') {
        if let Some(box_env) = env {
            for (k, v) in &box_env.vars {
                if k.starts_with(var_prefix) {
                    candidates.push(CompletionCandidate {
                        insert_text: format!("${k}"),
                        display_label: format!("${k}"),
                        kind_badge: BADGE_ENV.to_owned(),
                        detail: v.clone(),
                    });
                }
            }
        }
        return;
    }
    if is_command_position {
        for page in MAN_PAGES {
            if page.name.starts_with(current_token) {
                candidates.push(CompletionCandidate {
                    insert_text: page.name.to_owned(),
                    display_label: page.name.to_owned(),
                    kind_badge: BADGE_APPLET.to_owned(),
                    detail: page.summary.to_owned(),
                });
            }
        }
        for &applet in flm_box::ALL_SUPPORTED_APPLETS
            .iter()
            .chain(flm_box::AGENT_EXTRA_APPLETS.iter())
            .chain(flm_box::EXTRA_MULTICALL_APPLETS.iter())
        {
            if applet.starts_with(current_token)
                && !candidates.iter().any(|c| c.insert_text == applet)
            {
                candidates.push(CompletionCandidate {
                    insert_text: applet.to_owned(),
                    display_label: applet.to_owned(),
                    kind_badge: BADGE_APPLET.to_owned(),
                    detail: format!("flm-box built-in {applet}"),
                });
            }
        }
        for &kw in SHELL_KEYWORDS {
            if kw.starts_with(current_token) && !candidates.iter().any(|c| c.insert_text == kw) {
                candidates.push(CompletionCandidate {
                    insert_text: kw.to_owned(),
                    display_label: kw.to_owned(),
                    kind_badge: BADGE_KEYWORD.to_owned(),
                    detail: format!("POSIX shell keyword `{kw}`"),
                });
            }
        }
        return;
    }

    let segment = before_token
        .rsplit(['|', ';'])
        .next()
        .unwrap_or(before_token);
    let active_cmd = segment.split_whitespace().next().unwrap_or("");
    let subcommands_for_cmd: Option<&[(&str, &str)]> = match active_cmd {
        "cargo" => Some(CARGO_SUBCOMMANDS),
        "jj" => Some(JJ_SUBCOMMANDS),
        "git" => Some(GIT_SUBCOMMANDS),
        _ => None,
    };

    if current_token.starts_with('-') {
        if let Some(page) = lookup_man_page(active_cmd) {
            for &(flag_spec, desc) in page.flags {
                for part in flag_spec.split(',') {
                    let flag_tok = part.split_whitespace().next().map_or("", str::trim);
                    if !flag_tok.is_empty() && flag_tok.starts_with(current_token) {
                        candidates.push(CompletionCandidate {
                            insert_text: flag_tok.to_owned(),
                            display_label: flag_spec.to_owned(),
                            kind_badge: BADGE_FLAG.to_owned(),
                            detail: desc.to_owned(),
                        });
                    }
                }
            }
        }
    } else if active_cmd == "man" || active_cmd == "help" {
        for page in MAN_PAGES {
            if page.name.starts_with(current_token) {
                candidates.push(CompletionCandidate {
                    insert_text: page.name.to_owned(),
                    display_label: page.name.to_owned(),
                    kind_badge: BADGE_MAN.to_owned(),
                    detail: page.summary.to_owned(),
                });
            }
        }
    } else {
        if let Some(subcmds) = subcommands_for_cmd {
            for &(sub_name, sub_desc) in subcmds {
                if sub_name.starts_with(current_token) {
                    candidates.push(CompletionCandidate {
                        insert_text: sub_name.to_owned(),
                        display_label: sub_name.to_owned(),
                        kind_badge: BADGE_SUBCOMMAND.to_owned(),
                        detail: sub_desc.to_owned(),
                    });
                }
            }
        }
        if let (Some(box_vfs), Some(box_env)) = (vfs, env) {
            let dirs_only = active_cmd == "cd" || active_cmd == "rmdir";
            push_vfs_path_candidates(current_token, dirs_only, box_vfs, box_env, candidates);
        }
    }
}

/// Compute context-aware `Tab` completions for `sh` (`FlmBox` / `SandboxedShell` / `PtyHost`) or
/// `Python` (`MontyRepl`) (`L116.C.1`, `L181.B`).
#[must_use]
pub fn complete_terminal_input(
    engine_kind: TerminalEngineKind,
    line: &str,
    cursor_byte_pos: usize,
    vfs: Option<&dyn BoxVfs>,
    env: Option<&BoxEnv>,
    repl_vars: &BTreeMap<String, (String, String)>,
) -> TerminalCompletionResult {
    let clamped_cursor = clamp_to_char_boundary(line, cursor_byte_pos);
    let prefix_slice = &line[..clamped_cursor];

    // Inside MontyRepl, `!<cmd>` delegates directly to sandboxed flm-box shell completion.
    if engine_kind == TerminalEngineKind::MontyRepl {
        let leading_ws = prefix_slice.len() - prefix_slice.trim_start().len();
        let after_ws = &prefix_slice[leading_ws..];
        if after_ws.starts_with('!') && !after_ws.starts_with("!=") {
            let bang_offset = leading_ws + '!'.len_utf8();
            let sub_line = &prefix_slice[bang_offset..];
            let mut sub_res = complete_terminal_input(
                TerminalEngineKind::FlmBox,
                sub_line,
                sub_line.len(),
                vfs,
                env,
                repl_vars,
            );
            sub_res.replace_start += bang_offset;
            sub_res.replace_end += bang_offset;
            return sub_res;
        }
    }

    let token_start = prefix_slice
        .rfind(|c: char| c.is_whitespace() || matches!(c, '|' | ';' | '(' | '[' | '{' | ','))
        .map_or(0, |idx| {
            let ch_len = prefix_slice[idx..].chars().next().map_or(1, char::len_utf8);
            idx + ch_len
        });
    let current_token = &prefix_slice[token_start..];
    let before_token = prefix_slice[..token_start].trim();

    let mut candidates = Vec::new();
    if engine_kind == TerminalEngineKind::MontyRepl {
        complete_monty_repl_input(
            before_token,
            current_token,
            vfs,
            env,
            repl_vars,
            &mut candidates,
        );
    } else {
        complete_shell_input(before_token, current_token, vfs, env, &mut candidates);
    }

    let common_prefix = longest_common_prefix(&candidates);
    TerminalCompletionResult {
        replace_start: token_start,
        replace_end: clamped_cursor,
        common_prefix,
        candidates,
    }
}

fn is_numeric_token(word: &str) -> bool {
    !word.is_empty()
        && word.bytes().any(|b| b.is_ascii_digit())
        && word
            .bytes()
            .all(|b| b.is_ascii_digit() || b == b'.' || b == b'_')
}

/// Tokenize and classify `line` into semantic syntax-highlighting spans for `sh` or `Python` (`L116.C.1`, `L181.B`).
#[must_use]
pub fn highlight_terminal_input(
    engine_kind: TerminalEngineKind,
    line: &str,
) -> Vec<HighlightedSpan> {
    let mut spans = Vec::new();
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut is_first_word = true;
    let is_python = engine_kind == TerminalEngineKind::MontyRepl;

    while let Some(&b) = bytes.get(i) {
        if b == b'\n' {
            i += 1;
            is_first_word = true;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'#' {
            let start = i;
            while bytes.get(i).is_some_and(|&cur| cur != b'\n') {
                i += 1;
            }
            spans.push(HighlightedSpan {
                start_byte: start,
                end_byte: i,
                kind: TerminalHighlightKind::Comment,
            });
            continue;
        }
        if b == b'"' || b == b'\'' {
            let quote = b;
            let start = i;
            i += 1;
            while let Some(&cur) = bytes.get(i) {
                if cur == b'\\' && i + 1 < len {
                    let next_char_len = line[i + 1..].chars().next().map_or(1, char::len_utf8);
                    i += 1 + next_char_len;
                    continue;
                }
                if cur == quote {
                    i += 1;
                    break;
                }
                let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
                i += ch_len;
            }
            spans.push(HighlightedSpan {
                start_byte: start,
                end_byte: i,
                kind: TerminalHighlightKind::StringLiteral,
            });
            is_first_word = false;
            continue;
        }
        if matches!(b, b'|' | b'&' | b';' | b'>' | b'<')
            || (is_python && matches!(b, b'=' | b'+' | b'*' | b'/'))
        {
            let start = i;
            while bytes.get(i).is_some_and(|&cur| {
                matches!(cur, b'|' | b'&' | b';' | b'>' | b'<')
                    || (is_python && matches!(cur, b'=' | b'+' | b'*' | b'/'))
            }) {
                i += 1;
            }
            let op_text = &line[start..i];
            spans.push(HighlightedSpan {
                start_byte: start,
                end_byte: i,
                kind: TerminalHighlightKind::Operator,
            });
            is_first_word = matches!(op_text, "|" | "&&" | "||" | ";");
            continue;
        }
        if is_python && matches!(b, b'(' | b')' | b'[' | b']' | b'{' | b'}' | b',' | b':') {
            i += 1;
            is_first_word = false;
            continue;
        }

        let start = i;
        while let Some(&cur) = bytes.get(i) {
            if cur.is_ascii_whitespace()
                || matches!(cur, b'|' | b'&' | b';' | b'>' | b'<' | b'"' | b'\'' | b'#')
                || (is_python
                    && matches!(
                        cur,
                        b'(' | b')'
                            | b'['
                            | b']'
                            | b'{'
                            | b'}'
                            | b','
                            | b':'
                            | b'='
                            | b'+'
                            | b'*'
                            | b'/'
                    ))
            {
                break;
            }
            let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
            i += ch_len;
        }
        let word = &line[start..i];
        let kind = classify_word_highlight(is_python, is_first_word, word);
        spans.push(HighlightedSpan {
            start_byte: start,
            end_byte: i,
            kind,
        });
        is_first_word = false;
    }

    spans
}

fn classify_word_highlight(
    is_python: bool,
    is_first_word: bool,
    word: &str,
) -> TerminalHighlightKind {
    if is_python {
        if word == "!=" || word == "-" || word == "->" {
            TerminalHighlightKind::Operator
        } else if word.starts_with('%') || word.ends_with('?') || word.starts_with('!') {
            TerminalHighlightKind::FlagOrMagic
        } else if PYTHON_KEYWORDS.contains(&word) {
            TerminalHighlightKind::Keyword
        } else if PYTHON_BUILTINS.iter().any(|&(b_name, _)| word == b_name) {
            TerminalHighlightKind::CommandOrBuiltin
        } else if PYTHON_NAMESPACES.iter().any(|&ns| {
            word == ns
                || word
                    .strip_prefix(ns)
                    .is_some_and(|rest| rest.starts_with('.'))
        }) {
            TerminalHighlightKind::VariableOrNamespace
        } else if is_numeric_token(word) {
            TerminalHighlightKind::Number
        } else {
            TerminalHighlightKind::Identifier
        }
    } else if word.starts_with('$') {
        TerminalHighlightKind::VariableOrNamespace
    } else if word.starts_with('-') {
        TerminalHighlightKind::FlagOrMagic
    } else if SHELL_KEYWORDS.contains(&word) {
        TerminalHighlightKind::Keyword
    } else if is_first_word {
        TerminalHighlightKind::CommandOrBuiltin
    } else if is_numeric_token(word) {
        TerminalHighlightKind::Number
    } else {
        TerminalHighlightKind::Identifier
    }
}
