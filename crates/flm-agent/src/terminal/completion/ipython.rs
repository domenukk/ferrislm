#![forbid(unsafe_code)]
//! `IPython` line-magic parser, `!cmd` shell-escape detector, and `obj?`/`obj??` introspection
//! preprocessor for [`crate::terminal::MontyReplEngine`] (`L116.A.1`, `L181.B`).

use std::collections::BTreeMap;

use super::{IPYTHON_MAGICS, PYTHON_BRIDGE_METHODS, PYTHON_BUILTINS};

const MAGIC_WHOS: &str = "%whos";
const MAGIC_WHO: &str = "%who";
const MAGIC_HISTORY: &str = "%history";
const MAGIC_RESET: &str = "%reset";
const MAGIC_RESET_FORCE: &str = "%reset -f";
const MAGIC_PWD: &str = "%pwd";
const MAGIC_CD: &str = "%cd";
const MAGIC_ENV: &str = "%env";
const MAGIC_LSMAGIC: &str = "%lsmagic";
const MAGIC_MAGIC: &str = "%magic";
const MAGIC_TIMEIT: &str = "%timeit";
const MAGIC_TIME: &str = "%time";
const FLAG_LOOPS: &str = "-n";
const FLAG_REPEATS: &str = "-r";
const FLAG_QUIET: &str = "-q";
const FLAG_HISTORY_OUTPUTS: &str = "-o";
const FLAG_HISTORY_NUMBERS: &str = "-n";
const DIR_NO_ARGS: &str = "dir()";
const HELP_PREFIX: &str = "help(";
const DOUBLE_QUESTION: &str = "??";
const SINGLE_QUESTION_CHAR: char = '?';
const SHELL_ESCAPE_CHAR: char = '!';
const SHELL_NOT_EQ_PREFIX: &str = "!=";

const DEFAULT_TIMEIT_REPEATS: usize = 3;
const MIN_BENCH_COUNT: usize = 1;
const MAX_TIMEIT_LOOPS: usize = 10_000;
const MAX_TIMEIT_REPEATS: usize = 25;
const HELP_METHOD_COL_WIDTH: usize = 26;
const WHOS_NAME_MIN_WIDTH: usize = 17;
const WHOS_TYPE_MIN_WIDTH: usize = 11;

/// Action parsed from an `IPython` `%env` line magic (`L181.B`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IpythonEnvAction {
    /// `%env` — list all active session environment variables.
    ListAll,
    /// `%env KEY` — print the value of `KEY` (or fail if unset).
    Get {
        /// Environment variable key.
        key: String,
    },
    /// `%env KEY=VAL` or `%env KEY VAL` — set `KEY` to `VAL` in the session environment.
    Set {
        /// Environment variable key.
        key: String,
        /// Assigned string value.
        value: String,
    },
}

/// Alias for [`IpythonEnvAction`] retained for callers referencing the directive name.
pub type IpythonEnvDirective = IpythonEnvAction;

/// Outcome of preprocessing an `IPython` magic, `!cmd` shell escape, or `?` introspection command
/// in [`crate::terminal::MontyReplEngine`] (`L116.A.1`, `L181.B`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IpythonPreprocessOutcome {
    /// Handled directly by the `IPython` introspection/magic layer (`stdout`).
    HandledDirect(String),
    /// Print the active working directory (`%pwd`).
    PrintWorkingDirectory,
    /// Change the active session working directory (`%cd [path]`).
    ChangeDirectory {
        /// Target path (`None` returns to default workspace root; `"-"` returns to `OLDPWD`).
        target: Option<String>,
    },
    /// Query or mutate the active session environment (`%env [KEY[=VAL]]`).
    Environment(IpythonEnvAction),
    /// Execute a sandboxed `FlmBox` command (`!cmd` or `var = !cmd`).
    ShellEscape {
        /// Sandboxed shell pipeline string (with leading `!` stripped).
        command: String,
        /// Optional Python identifier receiving captured stdout lines (`var = !cmd`).
        capture_var: Option<String>,
    },
    /// Execute a Python statement and measure genuine wall-clock elapsed time (`%time` / `%timeit`).
    TimeExecution {
        /// Statement or expression to execute.
        code: String,
        /// Explicit iteration count (`Some(1)` for `%time`, `Some(N)` for `%timeit -n N`,
        /// `None` for auto-calibrated `%timeit <expr>`).
        loops: Option<usize>,
        /// Number of benchmark runs (`1` for `%time`, `R` for `%timeit [-r R]`).
        repeats: usize,
        /// True when invoked via `%timeit` (rather than single-shot `%time`).
        is_timeit: bool,
    },
    /// Invalid magic invocation or missing argument (reported on `stderr` with non-zero exit code).
    UsageError(String),
    /// Clear the interactive REPL namespace and history (`%reset`).
    ResetSession,
    /// Pass through to `MontyRepl` execution.
    ExecutePython(String),
}

/// Returns `true` if `name` is an `IPython` automatic history variable (`_`, `_1`, `In`, `Out`)
/// or dunder binding excluded from `%who` / `%whos`.
#[must_use]
pub fn is_hidden_ipython_var(name: &str) -> bool {
    if name == "_" || name == "In" || name == "Out" || name.starts_with("__") {
        return true;
    }
    if let Some(rest) = name.strip_prefix('_') {
        return !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit());
    }
    false
}

/// Returns `true` if `s` is a valid Python identifier (`[A-Za-z_][A-Za-z0-9_]*`).
#[must_use]
pub(crate) fn is_valid_python_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn is_valid_dotted_symbol(s: &str) -> bool {
    !s.is_empty() && s.split('.').all(is_valid_python_ident)
}

fn is_valid_env_key(key: &str) -> bool {
    let mut chars = key.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn unquote_magic_arg(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        return trimmed[1..trimmed.len() - 1].to_owned();
    }
    trimmed.to_owned()
}

fn detect_introspection_target(trimmed: &str) -> Option<(&str, bool)> {
    if trimmed.contains('\n') {
        return None;
    }
    if let Some(base) = trimmed.strip_suffix(DOUBLE_QUESTION) {
        let candidate = base.trim();
        if candidate.is_empty() || is_valid_dotted_symbol(candidate) {
            return Some((candidate, true));
        }
        return None;
    }
    if let Some(base) = trimmed.strip_suffix(SINGLE_QUESTION_CHAR) {
        let candidate = base.trim();
        if candidate.is_empty() || is_valid_dotted_symbol(candidate) {
            return Some((candidate, false));
        }
        return None;
    }
    if let Some(inner) = trimmed
        .strip_prefix(HELP_PREFIX)
        .and_then(|s| s.strip_suffix(')'))
    {
        let candidate = inner.trim();
        if candidate.is_empty() || is_valid_dotted_symbol(candidate) {
            return Some((candidate, false));
        }
    }
    None
}

fn render_introspection(
    symbol: &str,
    include_source: bool,
    vars: &BTreeMap<String, (String, String)>,
) -> String {
    if symbol.is_empty() {
        let mut help_text = String::from(
            "ferrisLM Interactive IPython (Monty 3.12) — Introspection & Magics:\n  obj? / obj??      Inspect type, signature, docstring, and value of any symbol\n  %pwd / %cd <dir>  Inspect or change shared sandboxed working directory\n  %env [K[=V]]      Inspect or set session environment variables\n  %whos / %who      Table or list of active session variables\n  %time <stmt>      Measure wall-clock execution time of a statement\n  %timeit <expr>    Benchmark expression across measured iterations\n  %history          Show numbered In [n] / Out[n] history\n  %reset            Reset interactive namespace\n  !<cmd>            Execute command in shared sandboxed flm-box shell\n  llm.* / tools.*   Dynamic host bridges & workspace tools\n",
        );
        for &(_, method, sig) in PYTHON_BRIDGE_METHODS {
            help_text.push_str("  ");
            help_text.push_str(method);
            for _ in method.len()..HELP_METHOD_COL_WIDTH {
                help_text.push(' ');
            }
            help_text.push(' ');
            help_text.push_str(sig);
            help_text.push('\n');
        }
        return help_text;
    }
    if let Some((var_type, var_val)) = vars.get(symbol) {
        let mut out = format!(
            "Type:        {var_type}\nString form: {var_val}\nNamespace:   Interactive user global\n"
        );
        if include_source {
            out.push_str("Repr:        ");
            out.push_str(symbol);
            out.push_str(" = ");
            out.push_str(var_val);
            out.push('\n');
        }
        return out;
    }
    if let Some(&(_, method, sig)) = PYTHON_BRIDGE_METHODS.iter().find(|&&(_, m, _)| m == symbol) {
        return format!(
            "Type:        builtin_bridge_function\nSignature:   {sig}\nNamespace:   ferrisLM in-process agent bridge ({method})\n"
        );
    }
    if let Some(&(b_name, sig)) = PYTHON_BUILTINS.iter().find(|&&(b, _)| b == symbol) {
        return format!(
            "Type:        builtin_function_or_method\nSignature:   {sig}\nDocstring:   Built-in Python 3.12 function `{b_name}`.\n"
        );
    }
    if let Some(&(magic_name, desc)) = IPYTHON_MAGICS.iter().find(|&&(m, _)| m == symbol) {
        return format!(
            "Type:        line_magic\nMagic:       {magic_name}\nDocstring:   {desc}\n"
        );
    }
    format!("Object `{symbol}` not found in namespace. Use `%whos` to list active variables.\n")
}

fn detect_shell_escape(trimmed: &str) -> Option<IpythonPreprocessOutcome> {
    if trimmed.starts_with(SHELL_ESCAPE_CHAR) && !trimmed.starts_with(SHELL_NOT_EQ_PREFIX) {
        let cmd = trimmed[SHELL_ESCAPE_CHAR.len_utf8()..].trim();
        if cmd.is_empty() {
            return Some(IpythonPreprocessOutcome::UsageError(
                "UsageError: !<cmd> requires a non-empty shell command\n".to_owned(),
            ));
        }
        return Some(IpythonPreprocessOutcome::ShellEscape {
            command: cmd.to_owned(),
            capture_var: None,
        });
    }
    if !trimmed.contains('\n')
        && let Some((lhs, rhs)) = trimmed.split_once('=')
        && !lhs.ends_with(['=', '!', '<', '>', '+', '-', '*', '/'])
    {
        let lhs_ident = lhs.trim();
        let rhs_trimmed = rhs.trim();
        if is_valid_python_ident(lhs_ident)
            && rhs_trimmed.starts_with(SHELL_ESCAPE_CHAR)
            && !rhs_trimmed.starts_with(SHELL_NOT_EQ_PREFIX)
        {
            let cmd = rhs_trimmed[SHELL_ESCAPE_CHAR.len_utf8()..].trim();
            if cmd.is_empty() {
                return Some(IpythonPreprocessOutcome::UsageError(format!(
                    "UsageError: `{lhs_ident} = !<cmd>` requires a non-empty shell command\n"
                )));
            }
            return Some(IpythonPreprocessOutcome::ShellEscape {
                command: cmd.to_owned(),
                capture_var: Some(lhs_ident.to_owned()),
            });
        }
    }
    None
}

fn strip_magic_command<'a>(trimmed: &'a str, magic: &str) -> Option<&'a str> {
    let rest = trimmed.strip_prefix(magic)?;
    if rest.is_empty() {
        return Some("");
    }
    let first = rest.chars().next()?;
    if first.is_whitespace() {
        Some(rest.trim())
    } else {
        None
    }
}

fn parse_env_magic(rest: &str) -> IpythonPreprocessOutcome {
    if rest.is_empty() {
        return IpythonPreprocessOutcome::Environment(IpythonEnvAction::ListAll);
    }
    if let Some((raw_key, raw_val)) = rest.split_once('=') {
        let key = raw_key.trim();
        if !is_valid_env_key(key) {
            return IpythonPreprocessOutcome::UsageError(format!(
                "UsageError: invalid environment variable name '{key}'\n"
            ));
        }
        let value = unquote_magic_arg(raw_val);
        return IpythonPreprocessOutcome::Environment(IpythonEnvAction::Set {
            key: key.to_owned(),
            value,
        });
    }
    let mut parts = rest.splitn(2, char::is_whitespace);
    let key = parts.next().map_or("", str::trim);
    if !is_valid_env_key(key) {
        return IpythonPreprocessOutcome::UsageError(format!(
            "UsageError: invalid environment variable name '{key}'\n"
        ));
    }
    if let Some(raw_val) = parts.next() {
        let trimmed_val = raw_val.trim();
        if !trimmed_val.is_empty() {
            return IpythonPreprocessOutcome::Environment(IpythonEnvAction::Set {
                key: key.to_owned(),
                value: unquote_magic_arg(trimmed_val),
            });
        }
    }
    IpythonPreprocessOutcome::Environment(IpythonEnvAction::Get {
        key: key.to_owned(),
    })
}

fn parse_timeit_magic(rest: &str) -> IpythonPreprocessOutcome {
    let mut cursor = rest.trim();
    let mut explicit_loops: Option<usize> = None;
    let mut repeats: usize = DEFAULT_TIMEIT_REPEATS;

    loop {
        if let Some(after_q) = strip_magic_command(cursor, FLAG_QUIET) {
            cursor = after_q;
            continue;
        }
        if let Some(after_n) = cursor.strip_prefix(FLAG_LOOPS) {
            let trimmed_after = after_n.trim_start();
            let mut parts = trimmed_after.splitn(2, char::is_whitespace);
            let Some(num_tok) = parts.next().filter(|s| !s.is_empty()) else {
                return IpythonPreprocessOutcome::UsageError(
                    "UsageError: %timeit -n requires a positive integer loop count\n".to_owned(),
                );
            };
            let parsed = match num_tok.parse::<usize>() {
                Ok(n) if n >= MIN_BENCH_COUNT => n.min(MAX_TIMEIT_LOOPS),
                Ok(zero) => {
                    return IpythonPreprocessOutcome::UsageError(format!(
                        "UsageError: %timeit -n loop count must be >= 1, got {zero}\n"
                    ));
                }
                Err(parse_err) => {
                    return IpythonPreprocessOutcome::UsageError(format!(
                        "UsageError: invalid %timeit -n loop count '{num_tok}': {parse_err}\n"
                    ));
                }
            };
            explicit_loops = Some(parsed);
            cursor = parts.next().map_or("", str::trim);
            continue;
        }
        if let Some(after_r) = cursor.strip_prefix(FLAG_REPEATS) {
            let trimmed_after = after_r.trim_start();
            let mut parts = trimmed_after.splitn(2, char::is_whitespace);
            let Some(num_tok) = parts.next().filter(|s| !s.is_empty()) else {
                return IpythonPreprocessOutcome::UsageError(
                    "UsageError: %timeit -r requires a positive integer repeat count\n".to_owned(),
                );
            };
            let parsed = match num_tok.parse::<usize>() {
                Ok(r) if r >= MIN_BENCH_COUNT => r.min(MAX_TIMEIT_REPEATS),
                Ok(zero) => {
                    return IpythonPreprocessOutcome::UsageError(format!(
                        "UsageError: %timeit -r repeat count must be >= 1, got {zero}\n"
                    ));
                }
                Err(parse_err) => {
                    return IpythonPreprocessOutcome::UsageError(format!(
                        "UsageError: invalid %timeit -r repeat count '{num_tok}': {parse_err}\n"
                    ));
                }
            };
            repeats = parsed;
            cursor = parts.next().map_or("", str::trim);
            continue;
        }
        break;
    }

    if cursor.is_empty() {
        return IpythonPreprocessOutcome::UsageError(
            "UsageError: %timeit requires a Python statement or expression\n".to_owned(),
        );
    }

    IpythonPreprocessOutcome::TimeExecution {
        code: cursor.to_owned(),
        loops: explicit_loops,
        repeats,
        is_timeit: true,
    }
}

fn render_whos(type_filter: &str, vars: &BTreeMap<String, (String, String)>) -> String {
    let filters: Vec<&str> = type_filter.split_whitespace().collect();
    let visible: Vec<(&str, &str, &str)> = vars
        .iter()
        .filter(|(name, (ty, _))| {
            !is_hidden_ipython_var(name) && (filters.is_empty() || filters.contains(&ty.as_str()))
        })
        .map(|(name, (ty, val))| (name.as_str(), ty.as_str(), val.as_str()))
        .collect();
    if visible.is_empty() {
        return "Interactive namespace is empty.\n".to_owned();
    }
    let name_w = visible
        .iter()
        .map(|(n, _, _)| n.chars().count())
        .max()
        .map_or(WHOS_NAME_MIN_WIDTH, |w| w.max(WHOS_NAME_MIN_WIDTH));
    let type_w = visible
        .iter()
        .map(|(_, t, _)| t.chars().count())
        .max()
        .map_or(WHOS_TYPE_MIN_WIDTH, |w| w.max(WHOS_TYPE_MIN_WIDTH));
    let mut out = String::new();
    out.push_str("Variable");
    for _ in "Variable".len()..name_w {
        out.push(' ');
    }
    out.push(' ');
    out.push_str("Type");
    for _ in "Type".len()..type_w {
        out.push(' ');
    }
    out.push_str(" Data/Info\n");
    for _ in 0..(name_w + type_w + 11) {
        out.push('-');
    }
    out.push('\n');
    for (name, ty, val) in visible {
        out.push_str(name);
        for _ in name.chars().count()..name_w {
            out.push(' ');
        }
        out.push(' ');
        out.push_str(ty);
        for _ in ty.chars().count()..type_w {
            out.push(' ');
        }
        out.push(' ');
        out.push_str(val);
        out.push('\n');
    }
    out
}

fn render_who(type_filter: &str, vars: &BTreeMap<String, (String, String)>) -> String {
    let filters: Vec<&str> = type_filter.split_whitespace().collect();
    let names: Vec<&str> = vars
        .iter()
        .filter(|(name, (ty, _))| {
            !is_hidden_ipython_var(name) && (filters.is_empty() || filters.contains(&ty.as_str()))
        })
        .map(|(name, _)| name.as_str())
        .collect();
    if names.is_empty() {
        return "Interactive namespace is empty.\n".to_owned();
    }
    format!("{}\n", names.join("   "))
}

fn render_history(flags: &str, history: &[(usize, String, Option<String>)]) -> String {
    let mut include_outputs = true;
    for tok in flags.split_whitespace() {
        match tok {
            FLAG_HISTORY_OUTPUTS | FLAG_HISTORY_NUMBERS => {
                include_outputs = true;
            }
            _ => {}
        }
    }
    let mut out = String::new();
    for (idx, cmd, opt_out) in history {
        let idx_str = idx.to_string();
        out.push_str("In [");
        out.push_str(&idx_str);
        out.push_str("]: ");
        out.push_str(cmd);
        out.push('\n');
        if include_outputs && let Some(o) = opt_out {
            out.push_str("Out[");
            out.push_str(&idx_str);
            out.push_str("]: ");
            out.push_str(o);
            out.push('\n');
        }
    }
    out
}

fn render_lsmagic() -> String {
    let names: Vec<&str> = IPYTHON_MAGICS.iter().map(|&(m, _)| m).collect();
    format!(
        "Available line magics:\n{}\nShell escape: !<shell_cmd> (sandboxed flm-box)\n",
        names.join("  ")
    )
}

/// Preprocess an interactive Python REPL command for `IPython` magics and introspection (`L181.B`).
///
/// Handles `%pwd`, `%cd`, `%env`, `%whos`, `%who`, `%time`, `%timeit`, `%history`, `%reset`,
/// `%lsmagic`, `!cmd` sandboxed shell escapes, and `obj?` / `obj??` / `help(obj)` / `dir()`.
#[must_use]
pub fn preprocess_ipython_command(
    command: &str,
    history: &[(usize, String, Option<String>)],
    vars: &BTreeMap<String, (String, String)>,
) -> IpythonPreprocessOutcome {
    let trimmed = command.trim();
    if trimmed.is_empty() {
        return IpythonPreprocessOutcome::HandledDirect(String::new());
    }

    if let Some(shell_escape) = detect_shell_escape(trimmed) {
        return shell_escape;
    }

    if let Some((symbol, include_source)) = detect_introspection_target(trimmed) {
        return IpythonPreprocessOutcome::HandledDirect(render_introspection(
            symbol,
            include_source,
            vars,
        ));
    }

    if trimmed == DIR_NO_ARGS {
        let mut names: Vec<String> = vec![
            "'In'".to_owned(),
            "'Out'".to_owned(),
            "'__builtins__'".to_owned(),
            "'agent'".to_owned(),
            "'agents'".to_owned(),
            "'llm'".to_owned(),
            "'mobile'".to_owned(),
            "'tools'".to_owned(),
        ];
        for k in vars.keys() {
            let quoted = format!("'{k}'");
            if !names.contains(&quoted) {
                names.push(quoted);
            }
        }
        names.sort();
        return IpythonPreprocessOutcome::HandledDirect(format!("[{}]\n", names.join(", ")));
    }

    if let Some(rest) = strip_magic_command(trimmed, MAGIC_PWD) {
        if !rest.is_empty() {
            return IpythonPreprocessOutcome::UsageError(
                "UsageError: %pwd does not accept positional arguments\n".to_owned(),
            );
        }
        return IpythonPreprocessOutcome::PrintWorkingDirectory;
    }
    if let Some(rest) = strip_magic_command(trimmed, MAGIC_CD) {
        let target = if rest.is_empty() {
            None
        } else {
            Some(unquote_magic_arg(rest))
        };
        return IpythonPreprocessOutcome::ChangeDirectory { target };
    }
    if let Some(rest) = strip_magic_command(trimmed, MAGIC_ENV) {
        return parse_env_magic(rest);
    }
    if let Some(rest) = strip_magic_command(trimmed, MAGIC_WHOS) {
        return IpythonPreprocessOutcome::HandledDirect(render_whos(rest, vars));
    }
    if let Some(rest) = strip_magic_command(trimmed, MAGIC_WHO) {
        return IpythonPreprocessOutcome::HandledDirect(render_who(rest, vars));
    }
    if let Some(rest) = strip_magic_command(trimmed, MAGIC_HISTORY) {
        return IpythonPreprocessOutcome::HandledDirect(render_history(rest, history));
    }
    if trimmed == MAGIC_RESET || trimmed == MAGIC_RESET_FORCE {
        return IpythonPreprocessOutcome::ResetSession;
    }
    if strip_magic_command(trimmed, MAGIC_LSMAGIC).is_some()
        || strip_magic_command(trimmed, MAGIC_MAGIC).is_some()
    {
        return IpythonPreprocessOutcome::HandledDirect(render_lsmagic());
    }
    if let Some(rest) = strip_magic_command(trimmed, MAGIC_TIMEIT) {
        return parse_timeit_magic(rest);
    }
    if let Some(rest) = strip_magic_command(trimmed, MAGIC_TIME) {
        if rest.is_empty() {
            return IpythonPreprocessOutcome::UsageError(
                "UsageError: %time requires a Python statement or expression\n".to_owned(),
            );
        }
        return IpythonPreprocessOutcome::TimeExecution {
            code: rest.to_owned(),
            loops: Some(MIN_BENCH_COUNT),
            repeats: MIN_BENCH_COUNT,
            is_timeit: false,
        };
    }
    if trimmed.starts_with('%') && !trimmed.contains('\n') {
        let unknown_magic = trimmed.split_whitespace().next().unwrap_or(trimmed);
        return IpythonPreprocessOutcome::UsageError(format!(
            "UsageError: Line magic function `{unknown_magic}` not found. Run `%lsmagic` to list available magics.\n"
        ));
    }

    IpythonPreprocessOutcome::ExecutePython(command.to_owned())
}
