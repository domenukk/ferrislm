//! POSIX shell control-flow evaluator.
//!
//! Evaluates `if`/`elif`/`else`/`fi`, `for`/`in`/`do`/`done`, `while`/`until`,
//! `case`/`in`/`esac`, subshells `(...)`, brace groups `{ ...; }`,
//! shell functions `name() { ... }`, and builtins (`unset`, `local`, `read`,
//! `shift`, `eval`, `source`/`.`, `return`, `exit`).

use crate::{
    applets::execute_pipeline,
    shell_expand::{
        VAR_POSITIONAL_ALL, VAR_POSITIONAL_COUNT, expand_env_vars_mut, expand_vfs_globs_for_words,
        glob_match, tokenize_shell_words_with_quotes,
    },
    vfs::{BoxEnv, BoxError, BoxVfs, CommandOutput, EXIT_CODE_ERROR, EXIT_CODE_SUCCESS},
};

/// Maximum loop iterations permitted in a single `for`, `while`, or `until` loop in `flm-box`.
pub const MAX_SHELL_LOOP_ITERATIONS: usize = 10_000;
/// Maximum shell function / `eval` / `source` recursion depth in `flm-box`.
pub const MAX_SHELL_RECURSION_DEPTH: usize = 32;

/// Internal variable prefix used to store shell function bodies in [`BoxEnv::vars`].
pub const SHELL_FN_VAR_PREFIX: &str = "__FLM_SHELL_FN_";
/// Internal variable key used to signal `break` / `continue` / `return` / `exit` across nested blocks.
pub const SHELL_FLOW_SIGNAL_VAR: &str = "__FLM_SHELL_FLOW_SIGNAL";

const FLOW_BREAK: &str = "break";
const FLOW_CONTINUE: &str = "continue";
const FLOW_RETURN_PREFIX: &str = "return:";
const FLOW_EXIT_PREFIX: &str = "exit:";

const KW_IF: &str = "if";
const KW_THEN: &str = "then";
const KW_ELIF: &str = "elif";
const KW_ELSE: &str = "else";
const KW_FI: &str = "fi";
const KW_FOR: &str = "for";
const KW_IN: &str = "in";
const KW_WHILE: &str = "while";
const KW_UNTIL: &str = "until";
const KW_DO: &str = "do";
const KW_DONE: &str = "done";
const KW_CASE: &str = "case";
const KW_ESAC: &str = "esac";
const KW_FUNCTION: &str = "function";
const EMPTY_STR: &str = "";

/// Chain operator connecting top-level statements in a script or command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShellChainOp {
    /// First statement in the sequence.
    First,
    /// Unconditional sequence (`;` or `\n`).
    Always,
    /// Execute only if previous exited `0` (`&&`).
    AndThen,
    /// Execute only if previous exited non-zero (`||`).
    OrElse,
}

#[derive(Debug, Default, Clone, Copy)]
struct NestingState {
    ifs: usize,
    loops: usize,
    cases: usize,
    parens: usize,
    braces: usize,
}

impl NestingState {
    const fn is_top_level(self) -> bool {
        self.ifs == 0 && self.loops == 0 && self.cases == 0 && self.parens == 0 && self.braces == 0
    }

    fn observe_word(&mut self, word: &str, at_cmd_start: bool) {
        if !at_cmd_start && !matches!(word, KW_DO | KW_THEN | KW_FI | KW_DONE | KW_ESAC | "}") {
            return;
        }
        match word {
            KW_IF => self.ifs = self.ifs.saturating_add(1),
            KW_FI => self.ifs = self.ifs.saturating_sub(1),
            KW_FOR | KW_WHILE | KW_UNTIL => {
                self.loops = self.loops.saturating_add(1);
            }
            KW_DONE => self.loops = self.loops.saturating_sub(1),
            KW_CASE => self.cases = self.cases.saturating_add(1),
            KW_ESAC => self.cases = self.cases.saturating_sub(1),
            "{" => self.braces = self.braces.saturating_add(1),
            "}" => self.braces = self.braces.saturating_sub(1),
            _ => {}
        }
    }
}

/// Splits a shell script into top-level `(ShellChainOp, statement)` pairs.
///
/// Keeps compound constructs (`if...fi`, `for...done`, `while...done`, `case...esac`, `{ ... }`, `(...)`)
/// intact across `;`, `\n`, `&&`, and `||`.
#[must_use]
pub fn split_compound_aware_chains(input: &str) -> Vec<(ShellChainOp, String)> {
    let mut result = Vec::new();
    let mut current = String::new();
    let mut next_op = ShellChainOp::First;
    let mut in_single = false;
    let mut in_double = false;
    let mut nesting = NestingState::default();
    let mut current_word = String::new();
    let mut at_cmd_start = true;
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;

    while let Some(&ch) = chars.get(i) {
        if ch == '\\' && !in_single {
            current.push(ch);
            if let Some(&next_ch) = chars.get(i + 1) {
                current.push(next_ch);
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            current.push(ch);
            i += 1;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            current.push(ch);
            i += 1;
            continue;
        }
        if !in_single && !in_double {
            if ch == '#'
                && (i == 0
                    || chars
                        .get(i.saturating_sub(1))
                        .is_some_and(|c| c.is_whitespace() || *c == ';'))
            {
                while let Some(&c) = chars.get(i) {
                    if c == '\n' {
                        break;
                    }
                    i += 1;
                }
                continue;
            }
            if ch.is_whitespace() || matches!(ch, ';' | '&' | '|' | '(' | ')') {
                if !current_word.is_empty() {
                    nesting.observe_word(&current_word, at_cmd_start);
                    at_cmd_start = matches!(
                        current_word.as_str(),
                        KW_IF | KW_THEN | KW_ELIF | KW_ELSE | KW_DO
                    );
                    current_word.clear();
                }
            } else {
                current_word.push(ch);
            }

            if ch == '(' {
                nesting.parens = nesting.parens.saturating_add(1);
                at_cmd_start = true;
            } else if ch == ')' {
                nesting.parens = nesting.parens.saturating_sub(1);
            }

            if nesting.is_top_level() {
                if let Some(step) =
                    try_flush_top_level_chain_op(&chars, i, &mut current, &mut next_op, &mut result)
                {
                    at_cmd_start = true;
                    i += step;
                    continue;
                }
            } else if ch == ';' || ch == '\n' {
                at_cmd_start = true;
            }
        }
        current.push(ch);
        i += 1;
    }

    if !current_word.is_empty() {
        nesting.observe_word(&current_word, at_cmd_start);
    }
    let trimmed = current.trim();
    if !trimmed.is_empty() {
        result.push((next_op, trimmed.to_owned()));
    }
    result
}

/// Splits a shell expression into top-level `|` pipeline stages.
///
/// Preserves pipes inside quotes, `(...)` / `$(...)` subshells, `{ ... }` brace groups,
/// `if..fi`, `for/while/until..done`, and `case..esac` arms.
#[must_use]
pub fn split_compound_aware_pipe_stages(input: &str) -> Vec<String> {
    let mut stages = Vec::new();
    let mut current = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut nesting = NestingState::default();
    let mut current_word = String::new();
    let mut at_cmd_start = true;
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;

    while let Some(&ch) = chars.get(i) {
        if ch == '\\' && !in_single {
            current.push(ch);
            if let Some(&next_ch) = chars.get(i + 1) {
                current.push(next_ch);
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            current.push(ch);
            i += 1;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            current.push(ch);
            i += 1;
            continue;
        }
        if !in_single && !in_double {
            if ch.is_whitespace() || matches!(ch, ';' | '&' | '|' | '(' | ')') {
                if !current_word.is_empty() {
                    nesting.observe_word(&current_word, at_cmd_start);
                    at_cmd_start = matches!(
                        current_word.as_str(),
                        KW_IF | KW_THEN | KW_ELIF | KW_ELSE | KW_DO
                    );
                    current_word.clear();
                }
            } else {
                current_word.push(ch);
            }

            if ch == '(' {
                nesting.parens = nesting.parens.saturating_add(1);
                at_cmd_start = true;
            } else if ch == ')' {
                nesting.parens = nesting.parens.saturating_sub(1);
            } else if ch == ';' || ch == '\n' {
                at_cmd_start = true;
            }

            if nesting.is_top_level() && ch == '|' && chars.get(i + 1) != Some(&'|') {
                let trimmed = current.trim();
                if !trimmed.is_empty() {
                    stages.push(trimmed.to_owned());
                }
                current.clear();
                at_cmd_start = true;
                i += 1;
                continue;
            }
            if ch == '|' && chars.get(i + 1) == Some(&'|') {
                current.push('|');
                current.push('|');
                at_cmd_start = true;
                i += 2;
                continue;
            }
        }
        current.push(ch);
        i += 1;
    }

    let tail = current.trim();
    if !tail.is_empty() {
        stages.push(tail.to_owned());
    }
    stages
}

fn ends_with_shell_keyword(s: &str, kw: &str) -> bool {
    let trimmed = s.trim_end();
    let Some(prefix) = trimmed.strip_suffix(kw) else {
        return false;
    };
    prefix.is_empty()
        || prefix
            .chars()
            .last()
            .is_some_and(|c| c.is_whitespace() || c == ';')
}

fn try_flush_top_level_chain_op(
    chars: &[char],
    i: usize,
    current: &mut String,
    next_op: &mut ShellChainOp,
    result: &mut Vec<(ShellChainOp, String)>,
) -> Option<usize> {
    let ch = *chars.get(i)?;
    let (step, op_after) = if ch == ';' || ch == '\n' {
        (1, ShellChainOp::Always)
    } else if ch == '&' && chars.get(i + 1) == Some(&'&') {
        (2, ShellChainOp::AndThen)
    } else if ch == '|' && chars.get(i + 1) == Some(&'|') {
        (2, ShellChainOp::OrElse)
    } else {
        return None;
    };
    let trimmed = current.trim();
    if !trimmed.is_empty() {
        result.push((*next_op, trimmed.to_owned()));
        *next_op = op_after;
    }
    current.clear();
    Some(step)
}

/// Checks if `env` currently holds a pending control-flow signal (`break`, `continue`, `return`, `exit`).
#[must_use]
pub fn has_active_flow_signal(env: &BoxEnv) -> bool {
    env.vars.contains_key(SHELL_FLOW_SIGNAL_VAR)
}

/// Attempts to evaluate `expr` as a compound POSIX shell statement (`if`, `for`, `while`, `until`,
/// `case`, subshell `(...)`, brace group `{ ... }`, or shell function definition).
///
/// Returns `Ok(None)` if `expr` is an ordinary command or pipeline.
///
/// # Errors
/// Returns [`BoxError`] if an inner command encounters a fatal VFS or policy error.
pub fn try_execute_compound_statement(
    expr: &str,
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<Option<CommandOutput>, BoxError> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if split_compound_aware_pipe_stages(trimmed).len() > 1 {
        return Ok(None);
    }

    // 1. Subshell `( ... )`
    if trimmed.starts_with('(') && trimmed.ends_with(')') && is_balanced_outer_parens(trimmed) {
        let inner = trimmed
            .get(1..trimmed.len() - 1)
            .unwrap_or(EMPTY_STR)
            .trim();
        let prev_depth = enter_recursion_guard("subshell", env)?;
        let mut sub_env = env.clone();
        let res = execute_pipeline(inner, vfs, &mut sub_env);
        leave_recursion_guard(prev_depth, env);
        let out = res?;
        env.last_exit_code = out.exit_code;
        return Ok(Some(out));
    }

    // 2. Brace group `{ ... }`
    if trimmed.starts_with('{')
        && trimmed.ends_with('}')
        && trimmed.chars().nth(1).is_some_and(char::is_whitespace)
        && is_balanced_outer_braces(trimmed)
    {
        let inner = trimmed
            .get(1..trimmed.len() - 1)
            .unwrap_or(EMPTY_STR)
            .trim()
            .trim_end_matches(';')
            .trim();
        let prev_depth = enter_recursion_guard("brace_group", env)?;
        let res = execute_pipeline(inner, vfs, env);
        leave_recursion_guard(prev_depth, env);
        return res.map(Some);
    }

    // 3. Shell function definition: `name() { ... }` or `function name { ... }`
    if let Some((fn_name, fn_body)) = parse_shell_function_def(trimmed) {
        let key = format!("{SHELL_FN_VAR_PREFIX}{fn_name}");
        env.set_var(&key, &fn_body);
        return Ok(Some(CommandOutput::success(String::new())));
    }

    let first_word = trimmed.split_whitespace().next().unwrap_or(EMPTY_STR);
    match first_word {
        KW_IF if ends_with_shell_keyword(trimmed, KW_FI) => {
            let prev_depth = enter_recursion_guard(KW_IF, env)?;
            let res = eval_if_statement(trimmed, vfs, env);
            leave_recursion_guard(prev_depth, env);
            res.map(Some)
        }
        KW_FOR if ends_with_shell_keyword(trimmed, KW_DONE) => {
            let prev_depth = enter_recursion_guard(KW_FOR, env)?;
            let res = eval_for_statement(trimmed, vfs, env);
            leave_recursion_guard(prev_depth, env);
            res.map(Some)
        }
        KW_WHILE if ends_with_shell_keyword(trimmed, KW_DONE) => {
            let prev_depth = enter_recursion_guard(KW_WHILE, env)?;
            let res = eval_while_or_until_statement(trimmed, false, vfs, env);
            leave_recursion_guard(prev_depth, env);
            res.map(Some)
        }
        KW_UNTIL if ends_with_shell_keyword(trimmed, KW_DONE) => {
            let prev_depth = enter_recursion_guard(KW_UNTIL, env)?;
            let res = eval_while_or_until_statement(trimmed, true, vfs, env);
            leave_recursion_guard(prev_depth, env);
            res.map(Some)
        }
        KW_CASE if ends_with_shell_keyword(trimmed, KW_ESAC) => {
            let prev_depth = enter_recursion_guard(KW_CASE, env)?;
            let res = eval_case_statement(trimmed, vfs, env);
            leave_recursion_guard(prev_depth, env);
            res.map(Some)
        }
        _ => Ok(None),
    }
}

fn is_balanced_outer_braces(s: &str) -> bool {
    let mut depth = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    for (idx, ch) in s.char_indices() {
        if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if !in_single && !in_double {
            if ch == '{' {
                depth += 1;
            } else if ch == '}' {
                depth = depth.saturating_sub(1);
                if depth == 0 && idx + ch.len_utf8() < s.len() {
                    return false;
                }
            }
        }
    }
    depth == 0
}

fn is_balanced_outer_parens(s: &str) -> bool {
    let mut depth = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    for (idx, ch) in s.char_indices() {
        if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if !in_single && !in_double {
            if ch == '(' {
                depth += 1;
            } else if ch == ')' {
                depth = depth.saturating_sub(1);
                if depth == 0 && idx + ch.len_utf8() < s.len() {
                    return false;
                }
            }
        }
    }
    depth == 0
}

fn parse_shell_function_def(s: &str) -> Option<(String, String)> {
    let rest = s.strip_prefix(KW_FUNCTION).map_or(s, str::trim_start);
    let brace_pos = rest.find('{')?;
    let header = rest.get(..brace_pos)?.trim();
    let clean_name = header.strip_suffix("()").map_or(header, str::trim).trim();
    if clean_name.is_empty()
        || !clean_name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
        || clean_name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_digit())
    {
        return None;
    }
    if !header.ends_with("()") && !s.starts_with(KW_FUNCTION) {
        return None;
    }
    let body_with_close = rest.get(brace_pos + 1..)?.trim();
    let body = body_with_close
        .strip_suffix('}')?
        .trim()
        .trim_end_matches(';')
        .trim();
    Some((clean_name.to_owned(), body.to_owned()))
}

fn enter_recursion_guard(applet: &str, env: &mut BoxEnv) -> Result<usize, BoxError> {
    let depth = env.shell_recursion_depth;
    if depth >= MAX_SHELL_RECURSION_DEPTH {
        return Err(BoxError::InvalidArgument {
            applet: applet.to_owned(),
            detail: format!("maximum shell recursion depth ({MAX_SHELL_RECURSION_DEPTH}) exceeded"),
        });
    }
    env.shell_recursion_depth = depth.saturating_add(1);
    Ok(depth)
}

const fn leave_recursion_guard(prev_depth: usize, env: &mut BoxEnv) {
    env.shell_recursion_depth = prev_depth;
}

/// Invokes a user-defined shell function if registered in `env`.
///
/// # Errors
/// Returns [`BoxError`] if function body execution fails.
pub fn try_invoke_shell_function(
    name: &str,
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Option<Result<CommandOutput, BoxError>> {
    let key = format!("{SHELL_FN_VAR_PREFIX}{name}");
    let body = env.get_var(&key)?.to_owned();
    let prev_depth = match enter_recursion_guard(name, env) {
        Ok(d) => d,
        Err(e) => return Some(Err(e)),
    };

    // Save previous positional parameters
    let prev_count = env.get_var(VAR_POSITIONAL_COUNT).map(ToOwned::to_owned);
    let prev_all = env.get_var(VAR_POSITIONAL_ALL).map(ToOwned::to_owned);
    let mut prev_digits = Vec::with_capacity(9);
    for idx in 1..=9 {
        let k = idx.to_string();
        prev_digits.push((k.clone(), env.get_var(&k).map(ToOwned::to_owned)));
    }

    env.set_var(VAR_POSITIONAL_COUNT, &args.len().to_string());
    env.set_var(VAR_POSITIONAL_ALL, &args.join(" "));
    for idx in 1..=9 {
        let k = idx.to_string();
        if let Some(val) = args.get(idx - 1) {
            env.set_var(&k, val);
        } else {
            env.vars.remove(&k);
        }
    }

    let mut res = execute_pipeline(&body, vfs, env);
    leave_recursion_guard(prev_depth, env);
    if let Some(sig) = env.vars.remove(SHELL_FLOW_SIGNAL_VAR)
        && let Some(code_str) = sig.strip_prefix(FLOW_RETURN_PREFIX)
        && let Ok(mut out) = res
    {
        out.exit_code = code_str.parse::<i32>().unwrap_or(EXIT_CODE_SUCCESS);
        res = Ok(out);
    }

    // Restore positional parameters
    match prev_count {
        Some(v) => env.set_var(VAR_POSITIONAL_COUNT, &v),
        None => {
            env.vars.remove(VAR_POSITIONAL_COUNT);
        }
    }
    match prev_all {
        Some(v) => env.set_var(VAR_POSITIONAL_ALL, &v),
        None => {
            env.vars.remove(VAR_POSITIONAL_ALL);
        }
    }
    for (k, prev_v) in prev_digits {
        match prev_v {
            Some(v) => env.set_var(&k, &v),
            None => {
                env.vars.remove(&k);
            }
        }
    }

    Some(res)
}

/// Executes additional POSIX shell builtins (`unset`, `local`, `read`, `shift`, `eval`, `source`/`.`,
/// `return`, `exit`, `break`, `continue`).
///
/// # Errors
/// Returns [`BoxError`] if `source` or `eval` fails.
pub fn execute_extended_shell_builtin(
    applet: &str,
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Option<Result<CommandOutput, BoxError>> {
    match applet {
        "unset" => {
            for arg in args {
                if arg != "-v" && arg != "-f" {
                    env.vars.remove(arg);
                    env.vars.remove(&format!("{SHELL_FN_VAR_PREFIX}{arg}"));
                }
            }
            Some(Ok(CommandOutput::success(String::new())))
        }
        "local" | "declare" | "typeset" | "readonly" => {
            for arg in args {
                if !arg.starts_with('-')
                    && let Some((k, v)) = arg.split_once('=')
                {
                    env.set_var(k, v);
                }
            }
            Some(Ok(CommandOutput::success(String::new())))
        }
        "read" => Some(Ok(builtin_read(args, env))),
        "shift" => Some(Ok(builtin_shift(args, env))),
        "eval" => {
            let prev_depth = match enter_recursion_guard("eval", env) {
                Ok(d) => d,
                Err(e) => return Some(Err(e)),
            };
            let script = args.join(" ");
            let res = execute_pipeline(&script, vfs, env);
            leave_recursion_guard(prev_depth, env);
            Some(res)
        }
        "source" | "." => Some(builtin_source(applet, args, vfs, env)),
        "break" => {
            env.set_var(SHELL_FLOW_SIGNAL_VAR, FLOW_BREAK);
            Some(Ok(CommandOutput::success(String::new())))
        }
        "continue" => {
            env.set_var(SHELL_FLOW_SIGNAL_VAR, FLOW_CONTINUE);
            Some(Ok(CommandOutput::success(String::new())))
        }
        "return" | "exit" => {
            let prefix = if applet == "return" {
                FLOW_RETURN_PREFIX
            } else {
                FLOW_EXIT_PREFIX
            };
            let code = match args.first() {
                Some(s) => s.parse::<i32>().unwrap_or(env.last_exit_code),
                None => env.last_exit_code,
            };
            env.set_var(SHELL_FLOW_SIGNAL_VAR, &format!("{prefix}{code}"));
            Some(Ok(CommandOutput {
                stdout: String::new(),
                stderr: String::new(),
                exit_code: code,
            }))
        }
        _ => None,
    }
}

fn builtin_read(args: &[String], env: &mut BoxEnv) -> CommandOutput {
    let var_names: Vec<&str> = args
        .iter()
        .map(String::as_str)
        .filter(|a| !a.starts_with('-'))
        .collect();
    let mut lines = env.stdin.lines();
    let Some(first_line) = lines.next().map(ToOwned::to_owned) else {
        return CommandOutput {
            stdout: String::new(),
            stderr: String::new(),
            exit_code: EXIT_CODE_ERROR,
        };
    };
    let rest_stdin: Vec<&str> = lines.collect();
    env.stdin = if rest_stdin.is_empty() {
        String::new()
    } else {
        format!("{}\n", rest_stdin.join("\n"))
    };
    if var_names.is_empty() {
        env.set_var("REPLY", &first_line);
    } else if var_names.len() == 1 {
        if let Some(&first_name) = var_names.first() {
            env.set_var(first_name, first_line.trim());
        }
    } else {
        let mut parts = first_line.split_whitespace();
        for (idx, &vname) in var_names.iter().enumerate() {
            if idx + 1 == var_names.len() {
                let tail: Vec<&str> = parts.by_ref().collect();
                env.set_var(vname, &tail.join(" "));
            } else {
                env.set_var(vname, parts.next().unwrap_or(EMPTY_STR));
            }
        }
    }
    CommandOutput::success(String::new())
}

fn builtin_shift(args: &[String], env: &mut BoxEnv) -> CommandOutput {
    let n = match args.first() {
        Some(s) => s.parse::<usize>().unwrap_or(1),
        None => 1,
    };
    let all_raw = env
        .get_var(VAR_POSITIONAL_ALL)
        .unwrap_or(EMPTY_STR)
        .to_owned();
    let current_args: Vec<&str> = if all_raw.is_empty() {
        Vec::new()
    } else {
        all_raw.split_whitespace().collect()
    };
    let shifted: Vec<&str> = current_args.into_iter().skip(n).collect();
    env.set_var(VAR_POSITIONAL_COUNT, &shifted.len().to_string());
    env.set_var(VAR_POSITIONAL_ALL, &shifted.join(" "));
    for idx in 1..=9 {
        let k = idx.to_string();
        if let Some(&val) = shifted.get(idx - 1) {
            env.set_var(&k, val);
        } else {
            env.vars.remove(&k);
        }
    }
    CommandOutput::success(String::new())
}

fn builtin_source(
    applet: &str,
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let Some(file_arg) = args.first() else {
        return Err(BoxError::InvalidArgument {
            applet: applet.to_owned(),
            detail: "missing filename argument".to_owned(),
        });
    };
    let resolved = env.resolve_path(file_arg)?;
    let script = vfs.read_to_string(&resolved)?;
    let prev_depth = enter_recursion_guard(applet, env)?;
    let res = execute_pipeline(&script, vfs, env);
    leave_recursion_guard(prev_depth, env);
    res
}

fn split_statement_clauses(input: &str) -> Vec<String> {
    let mut clauses = Vec::new();
    let mut current = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut nesting = NestingState::default();
    let mut current_word = String::new();
    let mut at_cmd_start = true;

    for ch in input.chars() {
        if ch == '\'' && !in_double {
            in_single = !in_single;
            current.push(ch);
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            current.push(ch);
            continue;
        }
        if !in_single && !in_double {
            if ch.is_whitespace() || ch == ';' {
                if !current_word.is_empty() {
                    nesting.observe_word(&current_word, at_cmd_start);
                    at_cmd_start = matches!(
                        current_word.as_str(),
                        KW_IF | KW_THEN | KW_ELIF | KW_ELSE | KW_DO
                    );
                    current_word.clear();
                }
            } else {
                current_word.push(ch);
            }
            if nesting.is_top_level() && (ch == ';' || ch == '\n') {
                let trimmed = current.trim();
                if !trimmed.is_empty() {
                    clauses.push(trimmed.to_owned());
                }
                current.clear();
                at_cmd_start = true;
                continue;
            }
            if ch == ';' || ch == '\n' {
                at_cmd_start = true;
            }
        }
        current.push(ch);
    }
    let tail = current.trim();
    if !tail.is_empty() {
        clauses.push(tail.to_owned());
    }
    clauses
}

fn eval_if_statement(
    stmt: &str,
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let without_if = stmt.strip_prefix(KW_IF).unwrap_or(stmt).trim();
    let body = without_if.strip_suffix(KW_FI).unwrap_or(without_if).trim();

    let clauses = split_statement_clauses(body);
    let mut branches: Vec<(Option<String>, Vec<String>)> = Vec::new();
    let mut current_cond: Option<String> = Some(String::new());
    let mut current_body: Vec<String> = Vec::new();
    let mut in_then_body = false;

    for clause in clauses {
        let trimmed = clause.trim();
        if !in_then_body {
            if let Some(after_then) = trimmed.strip_prefix(KW_THEN)
                && (after_then.is_empty() || after_then.starts_with(char::is_whitespace))
            {
                in_then_body = true;
                let rem = after_then.trim();
                if !rem.is_empty() {
                    current_body.push(rem.to_owned());
                }
                continue;
            }
            if let Some(cond_acc) = &mut current_cond {
                if !cond_acc.is_empty() {
                    cond_acc.push_str("; ");
                }
                cond_acc.push_str(trimmed);
            }
        } else if let Some(after_elif) = trimmed.strip_prefix(KW_ELIF)
            && (after_elif.is_empty() || after_elif.starts_with(char::is_whitespace))
        {
            branches.push((current_cond.take(), std::mem::take(&mut current_body)));
            current_cond = Some(after_elif.trim().to_owned());
            in_then_body = false;
        } else if trimmed == KW_ELSE
            || (trimmed.starts_with(KW_ELSE)
                && trimmed
                    .get(KW_ELSE.len()..)
                    .is_some_and(|s| s.starts_with(char::is_whitespace)))
        {
            branches.push((current_cond.take(), std::mem::take(&mut current_body)));
            current_cond = None;
            let rem = trimmed.strip_prefix(KW_ELSE).unwrap_or(EMPTY_STR).trim();
            if !rem.is_empty() {
                current_body.push(rem.to_owned());
            }
        } else {
            current_body.push(trimmed.to_owned());
        }
    }
    branches.push((current_cond, current_body));

    for (cond_opt, branch_stmts) in branches {
        let should_run = match cond_opt {
            Some(cond_script) => {
                let cond_out = execute_pipeline(&cond_script, vfs, env)?;
                cond_out.is_success()
            }
            None => true,
        };
        if should_run {
            let joined = branch_stmts.join("\n");
            return execute_pipeline(&joined, vfs, env);
        }
    }

    Ok(CommandOutput::success(String::new()))
}

fn eval_for_statement(
    stmt: &str,
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let without_for = stmt.strip_prefix(KW_FOR).unwrap_or(stmt).trim();
    let without_done = without_for
        .strip_suffix(KW_DONE)
        .unwrap_or(without_for)
        .trim();

    let clauses = split_statement_clauses(without_done);
    let Some(header) = clauses.first() else {
        return Ok(CommandOutput::success(String::new()));
    };

    let mut body_clauses = Vec::new();
    let mut found_do = false;
    for clause in clauses.iter().skip(1) {
        let t = clause.trim();
        if found_do {
            body_clauses.push(t.to_owned());
        } else if t == KW_DO {
            found_do = true;
        } else if let Some(after_do) = t.strip_prefix(KW_DO)
            && after_do.starts_with(char::is_whitespace)
        {
            found_do = true;
            let rem = after_do.trim();
            if !rem.is_empty() {
                body_clauses.push(rem.to_owned());
            }
        }
    }

    // Parse header: `<var> [in <words...>] [do <first_body>]`
    let (header_part, inline_do) = if let Some(do_pos) = header.find(" do ") {
        (
            header.get(..do_pos).unwrap_or(header),
            header.get(do_pos + 4..),
        )
    } else {
        (header.as_str(), None)
    };
    if let Some(first_b) = inline_do {
        body_clauses.insert(0, first_b.trim().to_owned());
    }

    let raw_words = tokenize_shell_words_with_quotes(header_part);
    let Some(var_word) = raw_words.first() else {
        return Ok(CommandOutput::success(String::new()));
    };
    let var_name = var_word.text.clone();

    let items = expand_for_loop_items(&raw_words, vfs, env)?;

    let body_script = body_clauses.join("\n");
    let mut acc_stdout = String::new();
    let mut acc_stderr = String::new();
    let mut last_code = EXIT_CODE_SUCCESS;

    for (iter_idx, item) in items.into_iter().enumerate() {
        if iter_idx >= MAX_SHELL_LOOP_ITERATIONS {
            break;
        }
        env.set_var(&var_name, &item);
        let out = execute_pipeline(&body_script, vfs, env)?;
        acc_stdout.push_str(&out.stdout);
        acc_stderr.push_str(&out.stderr);
        last_code = out.exit_code;

        if let Some(sig) = env.get_var(SHELL_FLOW_SIGNAL_VAR).map(ToOwned::to_owned) {
            if sig == FLOW_BREAK {
                env.vars.remove(SHELL_FLOW_SIGNAL_VAR);
                break;
            }
            if sig == FLOW_CONTINUE {
                env.vars.remove(SHELL_FLOW_SIGNAL_VAR);
                continue;
            }
            break;
        }
    }

    Ok(CommandOutput {
        stdout: acc_stdout,
        stderr: acc_stderr,
        exit_code: last_code,
    })
}

fn expand_for_loop_items(
    raw_words: &[crate::shell_expand::ShellTokenWord],
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<Vec<String>, BoxError> {
    if raw_words.get(1).map(|w| w.text.as_str()) != Some(KW_IN) {
        return Ok(env
            .get_var(VAR_POSITIONAL_ALL)
            .unwrap_or(EMPTY_STR)
            .split_whitespace()
            .map(ToOwned::to_owned)
            .collect());
    }
    let mut expanded_words = Vec::new();
    for w in raw_words.iter().skip(2) {
        let expanded = if w.single_quoted {
            w.text.clone()
        } else {
            let cmd_expanded = crate::applets::expand_command_substitutions(&w.text, vfs, env)?;
            expand_env_vars_mut(&cmd_expanded, env)
        };
        if !w.quoted && expanded.contains(char::is_whitespace) {
            for sub in expanded.split_whitespace() {
                expanded_words.push(crate::shell_expand::ShellTokenWord {
                    text: sub.to_owned(),
                    quoted: false,
                    single_quoted: false,
                    unquoted_prefix_len: sub.len(),
                });
            }
        } else {
            expanded_words.push(crate::shell_expand::ShellTokenWord {
                text: expanded,
                quoted: w.quoted,
                single_quoted: w.single_quoted,
                unquoted_prefix_len: 0,
            });
        }
    }
    Ok(expand_vfs_globs_for_words(expanded_words, vfs, env))
}

fn eval_while_or_until_statement(
    stmt: &str,
    is_until: bool,
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let kw = if is_until { KW_UNTIL } else { KW_WHILE };
    let without_kw = stmt.strip_prefix(kw).unwrap_or(stmt).trim();
    let without_done = without_kw
        .strip_suffix(KW_DONE)
        .unwrap_or(without_kw)
        .trim();

    let clauses = split_statement_clauses(without_done);
    let mut cond_clauses = Vec::new();
    let mut body_clauses = Vec::new();
    let mut in_do = false;

    for clause in clauses {
        let t = clause.trim();
        if in_do {
            body_clauses.push(t.to_owned());
        } else if t == KW_DO {
            in_do = true;
        } else if let Some(after_do) = t.strip_prefix(KW_DO)
            && after_do.starts_with(char::is_whitespace)
        {
            in_do = true;
            let rem = after_do.trim();
            if !rem.is_empty() {
                body_clauses.push(rem.to_owned());
            }
        } else {
            cond_clauses.push(t.to_owned());
        }
    }

    let cond_script = cond_clauses.join("\n");
    let body_script = body_clauses.join("\n");
    let mut acc_stdout = String::new();
    let mut acc_stderr = String::new();
    let mut last_code = EXIT_CODE_SUCCESS;

    for _ in 0..MAX_SHELL_LOOP_ITERATIONS {
        let cond_out = execute_pipeline(&cond_script, vfs, env)?;
        let cond_satisfied = if is_until {
            !cond_out.is_success()
        } else {
            cond_out.is_success()
        };
        if !cond_satisfied {
            break;
        }
        let out = execute_pipeline(&body_script, vfs, env)?;
        acc_stdout.push_str(&out.stdout);
        acc_stderr.push_str(&out.stderr);
        last_code = out.exit_code;

        if let Some(sig) = env.get_var(SHELL_FLOW_SIGNAL_VAR).map(ToOwned::to_owned) {
            if sig == FLOW_BREAK {
                env.vars.remove(SHELL_FLOW_SIGNAL_VAR);
                break;
            }
            if sig == FLOW_CONTINUE {
                env.vars.remove(SHELL_FLOW_SIGNAL_VAR);
                continue;
            }
            break;
        }
    }

    Ok(CommandOutput {
        stdout: acc_stdout,
        stderr: acc_stderr,
        exit_code: last_code,
    })
}

fn eval_case_statement(
    stmt: &str,
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let without_case = stmt.strip_prefix(KW_CASE).unwrap_or(stmt).trim();
    let body = without_case
        .strip_suffix(KW_ESAC)
        .unwrap_or(without_case)
        .trim();

    let Some(in_idx) = body.find(" in") else {
        return Ok(CommandOutput::success(String::new()));
    };
    let raw_target = body.get(..in_idx).unwrap_or(EMPTY_STR).trim();
    let unquoted_target = raw_target.trim_matches('\'').trim_matches('"');
    let cmd_expanded = crate::applets::expand_command_substitutions(unquoted_target, vfs, env)?;
    let target_val = expand_env_vars_mut(&cmd_expanded, env);

    let arms_section = body
        .get(in_idx + 3..)
        .unwrap_or(EMPTY_STR)
        .trim()
        .trim_start_matches(';')
        .trim();

    for arm_raw in arms_section.split(";;") {
        let arm = arm_raw.trim();
        if arm.is_empty() {
            continue;
        }
        let Some((pat_part, cmd_part)) = arm.split_once(')') else {
            continue;
        };
        let clean_pats = pat_part.trim().trim_start_matches('(').trim();
        let matched = clean_pats.split('|').any(|p| {
            let pat = expand_env_vars_mut(p.trim().trim_matches('\'').trim_matches('"'), env);
            glob_match(&pat, &target_val)
        });
        if matched {
            return execute_pipeline(cmd_part.trim(), vfs, env);
        }
    }

    Ok(CommandOutput::success(String::new()))
}
