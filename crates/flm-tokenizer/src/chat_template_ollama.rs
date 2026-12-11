//! Ollama Go-template translation engine to `md-tmpl` (`L143.A.3`).
//!
//! Translates Go `text/template` syntax used by Ollama (`{{ if ... }}`, `{{ else }}`,
//! `{{ end }}`, `{{ range .Messages }}`, `{{ with ... }}`, `{{ .Role }}`, `{{ .Content }}`,
//! `{{ .Prompt }}`, `{{ .System }}`, `{{ json . }}`) into `md-tmpl` `.tmpl.md` syntax.

use flm_common::{Error, Result};

const OLLAMA_FRONTMATTER_CAPACITY_PADDING: usize = 384;

const OLLAMA_SYNTHESIZED_FRONTMATTER: &str = r#"---
params:
  - system_header = trusted str := ""
  - messages = list(rendered = trusted str, role = str, content = str) := []
  - generation_prompt = trusted str := ""
  - tools = list(name = str, description = str, parameters = trusted str, json = trusted str) := []
  - has_tools = bool := false
  - prompt = str := ""
  - system = trusted str := ""
  - add_generation_prompt = bool := false
  - thinking_option = str := "on"
  - enable_thinking = option(bool) := None
  - bos_token = trusted str := ""
  - eos_token = trusted str := ""
---
"#;

/// Block kind tracked on the translation scope stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    RangeMessages,
    RangeTools,
    If,
    ElseIf,
    Else,
    WithSystem,
    WithPrompt,
    WithTools,
}

/// Scope context during translation to resolve `.` and fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScopeContext {
    TopLevel,
    Messages,
    Tools,
    System,
    Prompt,
}

/// Compute 1-based (line, column) coordinates from a byte position.
fn line_col_at(input: &str, pos: usize) -> (usize, usize) {
    let safe_pos = pos.min(input.len());
    let prefix = input.get(..safe_pos).unwrap_or("");
    let line = prefix.chars().filter(|&c| c == '\n').count() + 1;
    let col = safe_pos - prefix.rfind('\n').map_or(0, |idx| idx + 1) + 1;
    (line, col)
}

/// Build an unsupported construct error with construct name and position.
fn unsupported_error(construct: &str, pos: usize, input: &str) -> Error {
    let (line, col) = line_col_at(input, pos);
    Error::Config(format!(
        "unsupported Go template construct '{construct}' at position {pos} (line {line}, col {col})"
    ))
}

/// Build a syntax error with description and position.
fn syntax_error(msg: &str, pos: usize, input: &str) -> Error {
    let (line, col) = line_col_at(input, pos);
    Error::Config(format!(
        "Go template syntax error: {msg} at position {pos} (line {line}, col {col})"
    ))
}

/// Parsed Go template action tag token.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ActionToken {
    Ident(String, usize),
    StrLit(String, usize),
    NumLit(String, usize),
    ParenOpen(usize),
    ParenClose(usize),
    Pipe(usize),
    Assign(usize),
    Comma(usize),
}

impl ActionToken {
    const fn pos(&self) -> usize {
        match *self {
            Self::Ident(_, pos)
            | Self::StrLit(_, pos)
            | Self::NumLit(_, pos)
            | Self::ParenOpen(pos)
            | Self::ParenClose(pos)
            | Self::Pipe(pos)
            | Self::Assign(pos)
            | Self::Comma(pos) => pos,
        }
    }
}

/// Tokenize an inner action body into tokens.
fn tokenize_action(body: &str, base_pos: usize, full_input: &str) -> Result<Vec<ActionToken>> {
    let mut tokens = Vec::new();
    let bytes = body.as_bytes();
    let mut idx = 0;

    while let Some(&b) = bytes.get(idx) {
        if b.is_ascii_whitespace() {
            idx += 1;
            continue;
        }

        let token_pos = base_pos + idx;
        if b == b'(' {
            tokens.push(ActionToken::ParenOpen(token_pos));
            idx += 1;
        } else if b == b')' {
            tokens.push(ActionToken::ParenClose(token_pos));
            idx += 1;
        } else if b == b'|' {
            tokens.push(ActionToken::Pipe(token_pos));
            idx += 1;
        } else if b == b',' {
            tokens.push(ActionToken::Comma(token_pos));
            idx += 1;
        } else if b == b':' && bytes.get(idx + 1).copied() == Some(b'=') {
            tokens.push(ActionToken::Assign(token_pos));
            idx += 2;
        } else if b == b'=' {
            tokens.push(ActionToken::Assign(token_pos));
            idx += 1;
        } else if b == b'"' || b == b'`' {
            tokens.push(tokenize_string_literal(
                bytes, &mut idx, token_pos, full_input,
            )?);
        } else if b.is_ascii_digit() {
            tokens.push(tokenize_number_literal(
                bytes, &mut idx, token_pos, full_input,
            )?);
        } else {
            tokens.push(tokenize_ident_token(
                bytes, &mut idx, token_pos, full_input,
            )?);
        }
    }

    Ok(tokens)
}

fn tokenize_string_literal(
    bytes: &[u8],
    idx: &mut usize,
    token_pos: usize,
    full_input: &str,
) -> Result<ActionToken> {
    let quote = bytes.get(*idx).copied().unwrap_or(b'"');
    *idx += 1;
    let mut val = String::new();
    let mut closed = false;
    while let Some(&cur_b) = bytes.get(*idx) {
        if cur_b == quote {
            *idx += 1;
            closed = true;
            break;
        }
        if quote == b'"'
            && cur_b == b'\\'
            && let Some(&next_b) = bytes.get(*idx + 1)
        {
            val.push(next_b as char);
            *idx += 2;
        } else {
            val.push(cur_b as char);
            *idx += 1;
        }
    }
    if !closed {
        return Err(syntax_error(
            "unclosed string literal",
            token_pos,
            full_input,
        ));
    }
    Ok(ActionToken::StrLit(val, token_pos))
}

fn tokenize_number_literal(
    bytes: &[u8],
    idx: &mut usize,
    token_pos: usize,
    full_input: &str,
) -> Result<ActionToken> {
    let start = *idx;
    while let Some(&cur_b) = bytes.get(*idx) {
        if cur_b.is_ascii_digit() || cur_b == b'.' {
            *idx += 1;
        } else {
            break;
        }
    }
    let slice = bytes.get(start..*idx).unwrap_or(&[]);
    let s = std::str::from_utf8(slice).map_err(|err| {
        tracing::warn!(error = %err, "Invalid UTF-8 in number literal");
        syntax_error("invalid UTF-8 in number literal", token_pos, full_input)
    })?;
    Ok(ActionToken::NumLit(s.to_owned(), token_pos))
}

fn tokenize_ident_token(
    bytes: &[u8],
    idx: &mut usize,
    token_pos: usize,
    full_input: &str,
) -> Result<ActionToken> {
    let start = *idx;
    while let Some(&c) = bytes.get(*idx) {
        if c.is_ascii_whitespace()
            || matches!(c, b'(' | b')' | b'|' | b',' | b':' | b'=' | b'"' | b'`')
        {
            break;
        }
        *idx += 1;
    }
    let slice = bytes.get(start..*idx).unwrap_or(&[]);
    let s = std::str::from_utf8(slice).map_err(|err| {
        tracing::warn!(error = %err, "Invalid UTF-8 in identifier");
        syntax_error("invalid UTF-8 in identifier", token_pos, full_input)
    })?;
    Ok(ActionToken::Ident(s.to_owned(), token_pos))
}

/// Parse a prefix Go-template condition AST into an `md-tmpl` infix condition string.
fn parse_condition(
    tokens: &[ActionToken],
    scope: ScopeContext,
    full_input: &str,
) -> Result<String> {
    if tokens.is_empty() {
        return Ok(String::new());
    }

    let mut cursor = 0;
    parse_sub_condition(tokens, &mut cursor, scope, full_input)
}

fn parse_sub_condition(
    tokens: &[ActionToken],
    cursor: &mut usize,
    scope: ScopeContext,
    full_input: &str,
) -> Result<String> {
    let Some(tok) = tokens.get(*cursor) else {
        let pos = tokens.last().map_or(0, ActionToken::pos);
        return Err(syntax_error(
            "unexpected end of condition expression",
            pos,
            full_input,
        ));
    };
    *cursor += 1;

    match tok {
        ActionToken::ParenOpen(_) => {
            let inner = parse_sub_condition(tokens, cursor, scope, full_input)?;
            if !matches!(tokens.get(*cursor), Some(ActionToken::ParenClose(_))) {
                let pos = tokens
                    .get(*cursor)
                    .map_or(full_input.len(), ActionToken::pos);
                return Err(syntax_error(
                    "missing closing parenthesis in condition",
                    pos,
                    full_input,
                ));
            }
            *cursor += 1;
            Ok(format!("({inner})"))
        }
        ActionToken::Ident(name, pos) => match name.as_str() {
            "eq" | "ne" | "lt" | "le" | "gt" | "ge" => {
                let op = match name.as_str() {
                    "eq" => "==",
                    "ne" => "!=",
                    "lt" => "<",
                    "le" => "<=",
                    "gt" => ">",
                    _ => ">=",
                };
                let left = parse_operand(tokens, cursor, scope, full_input)?;
                let right = parse_operand(tokens, cursor, scope, full_input)?;
                Ok(format!("{left} {op} {right}"))
            }
            "not" => {
                let arg = parse_sub_condition(tokens, cursor, scope, full_input)?;
                if arg.ends_with("!= \"\"") {
                    Ok(arg.replace("!= \"\"", "== \"\""))
                } else if arg.ends_with("== \"\"") {
                    Ok(arg.replace("== \"\"", "!= \"\""))
                } else if arg.starts_with('(') && arg.ends_with(')') {
                    Ok(format!("!{arg}"))
                } else {
                    Ok(format!("!({arg})"))
                }
            }
            "and" => {
                let c1 = parse_sub_condition(tokens, cursor, scope, full_input)?;
                let c2 = parse_sub_condition(tokens, cursor, scope, full_input)?;
                Ok(format!("({c1}) && ({c2})"))
            }
            "or" => {
                let c1 = parse_sub_condition(tokens, cursor, scope, full_input)?;
                let c2 = parse_sub_condition(tokens, cursor, scope, full_input)?;
                Ok(format!("({c1}) || ({c2})"))
            }
            ".System" | "$.System" | "$system" => Ok("system != \"\"".to_owned()),
            ".Prompt" | "$.Prompt" | "$prompt" => Ok("prompt != \"\"".to_owned()),
            ".Tools" | "$.Tools" | "$tools" => Ok("has_tools".to_owned()),
            ".Messages" | "$.Messages" => Ok("messages != []".to_owned()),
            "$last" => Ok("false".to_owned()),
            other => Err(unsupported_error(other, *pos, full_input)),
        },
        ActionToken::StrLit(s, _) => Ok(format!("\"{s}\"")),
        ActionToken::NumLit(n, _) => Ok(n.clone()),
        other => Err(unsupported_error(
            &format!("{other:?}"),
            other.pos(),
            full_input,
        )),
    }
}

fn parse_operand(
    tokens: &[ActionToken],
    cursor: &mut usize,
    scope: ScopeContext,
    full_input: &str,
) -> Result<String> {
    let Some(tok) = tokens.get(*cursor) else {
        let pos = tokens.last().map_or(0, ActionToken::pos);
        return Err(syntax_error(
            "expected operand in condition",
            pos,
            full_input,
        ));
    };
    *cursor += 1;

    match tok {
        ActionToken::ParenOpen(_) => {
            let inner = parse_sub_condition(tokens, cursor, scope, full_input)?;
            if !matches!(tokens.get(*cursor), Some(ActionToken::ParenClose(_))) {
                let pos = tokens
                    .get(*cursor)
                    .map_or(full_input.len(), ActionToken::pos);
                return Err(syntax_error("missing closing parenthesis", pos, full_input));
            }
            *cursor += 1;
            Ok(inner)
        }
        ActionToken::StrLit(s, _) => Ok(format!("\"{s}\"")),
        ActionToken::NumLit(n, _) => Ok(n.clone()),
        ActionToken::Ident(name, pos) => match name.as_str() {
            ".Role" | "$role" => Ok("message.role".to_owned()),
            ".Content" | "$content" => Ok("message.content".to_owned()),
            ".System" | "$.System" | "$system" => Ok("system".to_owned()),
            ".Prompt" | "$.Prompt" | "$prompt" => Ok("prompt".to_owned()),
            ".Tools" | "$.Tools" => Ok("tools".to_owned()),
            "." => {
                let mapped = match scope {
                    ScopeContext::Messages => "message.content",
                    ScopeContext::Tools => "tool",
                    ScopeContext::System => "system",
                    ScopeContext::Prompt => "prompt",
                    ScopeContext::TopLevel => "content",
                };
                Ok(mapped.to_owned())
            }
            "$index" | "$i" => Ok("idx(message)".to_owned()),
            "true" => Ok("true".to_owned()),
            "false" => Ok("false".to_owned()),
            "len" | "slice" | "printf" | "define" | "template" | "block" | "call" | "html"
            | "js" | "urlquery" => Err(unsupported_error(name, *pos, full_input)),
            other => Err(unsupported_error(other, *pos, full_input)),
        },
        other => Err(unsupported_error(
            &format!("{other:?}"),
            other.pos(),
            full_input,
        )),
    }
}

/// Translates a Go template expression (e.g. `{{ .Role }}`, `{{ json . }}`) to `md-tmpl` syntax.
fn translate_expression(
    tokens: &[ActionToken],
    scope: ScopeContext,
    full_input: &str,
) -> Result<String> {
    let Some(first_token) = tokens.first() else {
        return Ok(String::new());
    };

    // Check for `json .` or `. | json`
    let is_json = (tokens.len() == 2
        && matches!(first_token, ActionToken::Ident(name, _) if name == "json"))
        || (tokens.len() >= 3
            && matches!(tokens.get(1), Some(ActionToken::Pipe(_)))
            && matches!(tokens.get(2), Some(ActionToken::Ident(name, _)) if name == "json"));

    if is_json {
        let target_expr = if tokens.len() == 2 {
            tokens.get(1).unwrap_or(first_token)
        } else {
            first_token
        };

        let target_str = match target_expr {
            ActionToken::Ident(name, pos) => match name.as_str() {
                "." => match scope {
                    ScopeContext::Tools => "tool",
                    ScopeContext::Messages => "message",
                    ScopeContext::System => "system",
                    ScopeContext::Prompt => "prompt",
                    ScopeContext::TopLevel => "content",
                },
                ".Parameters" => "tool.parameters",
                ".Content" => "message.content",
                ".Function" => "tool.function",
                ".Tools" | "$.Tools" => "tools",
                other => return Err(unsupported_error(other, *pos, full_input)),
            },
            other => {
                return Err(unsupported_error(
                    &format!("{other:?}"),
                    other.pos(),
                    full_input,
                ));
            }
        };

        return Ok(format!("{{{{ {target_str} | tojson }}}}"));
    }

    if tokens.len() == 1
        && let ActionToken::Ident(ref name, pos) = *first_token
    {
        let mapped = match name.as_str() {
            ".Role" | "$role" => "{{ message.role }}",
            ".Content" | "$content" => "{{ message.content }}",
            ".ToolCalls" => "{{ message.tool_calls }}",
            ".System" | "$.System" | "$system" => "{{ system }}",
            ".Prompt" | "$.Prompt" | "$prompt" => "{{ prompt }}",
            ".Response" | "$.Response" => "{{ generation_prompt }}",
            ".Tools" | "$.Tools" => "{{ tools }}",
            ".Messages" | "$.Messages" => "{{ messages }}",
            ".Name" => "{{ tool.name }}",
            ".Description" => "{{ tool.description }}",
            ".Parameters" => "{{ tool.parameters }}",
            ".Json" => "{{ tool.json }}",
            ".Function.Name" => "{{ tool.function.name }}",
            ".Function.Description" => "{{ tool.function.description }}",
            ".Function.Parameters" => "{{ tool.function.parameters }}",
            "." => match scope {
                ScopeContext::Messages => "{{ message.content }}",
                ScopeContext::Tools => "{{ tool }}",
                ScopeContext::System => "{{ system }}",
                ScopeContext::Prompt => "{{ prompt }}",
                ScopeContext::TopLevel => "{{ content }}",
            },
            "json" => return Err(unsupported_error("json", pos, full_input)),
            other => return Err(unsupported_error(other, pos, full_input)),
        };
        return Ok(mapped.to_owned());
    }

    // Check for variable declaration / assignment
    if tokens.len() >= 3
        && matches!(tokens.get(1), Some(ActionToken::Assign(_)))
        && let ActionToken::Ident(ref var_name, _) = *first_token
        && var_name == "$system"
    {
        return Ok(String::new());
    }

    let token_repr = match first_token {
        ActionToken::Ident(name, _) => name.as_str(),
        _ => "expression",
    };
    Err(unsupported_error(token_repr, first_token.pos(), full_input))
}

fn is_last_line_tag(s: &str) -> bool {
    let trimmed = s.trim_end_matches('\n');
    let last_line = trimmed.rsplit('\n').next().unwrap_or("");
    let last_trimmed = last_line.trim_start();
    last_trimmed.starts_with("> {%") || last_trimmed.starts_with(">{%")
}

fn emit_statement_tag(out: &mut String, stmt: &str, after_tag: &mut bool) {
    if !out.is_empty() && !out.ends_with("---\n") {
        if is_last_line_tag(out) {
            if !out.ends_with('\n') {
                out.push('\n');
            }
        } else {
            if !out.ends_with('\n') {
                out.push('\n');
            }
            if !out.ends_with("\n\n") {
                out.push('\n');
            }
        }
    } else if out.ends_with("---\n") {
        out.push('\n');
    }
    out.push_str("> {% ");
    out.push_str(stmt);
    out.push_str(" %}\n");
    *after_tag = true;
}

fn emit_content(out: &mut String, content: &str, after_tag: &mut bool) {
    if content.is_empty() {
        return;
    }
    if *after_tag {
        if !out.ends_with("\n\n") {
            out.push('\n');
        }
        *after_tag = false;
    }
    out.push_str(content);
}

/// Translates Go `text/template` syntax used by Ollama into `md-tmpl` `.tmpl.md` syntax (`L143.A.3`).
///
/// Supported constructs:
/// - `{{ if ... }}`, `{{ else if ... }}`, `{{ else }}`, `{{ end }}`
/// - `{{ range .Messages }}`, `{{ range .Tools }}`
/// - `{{ with .System }}`, `{{ with .Prompt }}`, `{{ with .Tools }}`
/// - Variables: `.Role`, `.Content`, `.Prompt`, `.System`, `.Tools`, `.Messages`
/// - Serialization: `{{ json . }}` -> `{{ ... | tojson }}`
///
/// Any unsupported construct returns [`flm_common::Error::Config`] naming the construct and position.
///
/// # Errors
///
/// Returns [`flm_common::Error::Config`] if translation fails.
pub fn convert_ollama_go_template_to_md_tmpl(go_template: &str) -> Result<String> {
    let mut out = String::with_capacity(go_template.len() + OLLAMA_FRONTMATTER_CAPACITY_PADDING);

    if !go_template.trim_start().starts_with("---") {
        out.push_str(OLLAMA_SYNTHESIZED_FRONTMATTER);
    }

    let mut block_stack: Vec<BlockKind> = Vec::new();
    let mut cur_pos = 0;
    let bytes = go_template.as_bytes();
    let len = bytes.len();
    let mut after_tag = true;

    while cur_pos < len {
        let rem_str = go_template.get(cur_pos..).unwrap_or("");
        let open_idx = if let Some(idx) = rem_str.find("{{") {
            cur_pos + idx
        } else {
            emit_content(&mut out, rem_str, &mut after_tag);
            break;
        };

        let literal = go_template.get(cur_pos..open_idx).unwrap_or("");
        let has_trim_left = bytes.get(open_idx + 2).copied() == Some(b'-');
        let raw_literal = if has_trim_left {
            literal.trim_end()
        } else {
            literal
        };

        emit_content(&mut out, raw_literal, &mut after_tag);

        let search_start = open_idx + 2 + usize::from(has_trim_left);
        let search_str = go_template.get(search_start..).unwrap_or("");
        let Some(close_rel) = search_str.find("}}") else {
            return Err(syntax_error(
                "unclosed action tag starting",
                open_idx,
                go_template,
            ));
        };
        let close_idx = search_start + close_rel;
        let has_trim_right =
            close_idx > search_start && bytes.get(close_idx - 1).copied() == Some(b'-');
        let body_end = if has_trim_right {
            close_idx - 1
        } else {
            close_idx
        };
        let tag_body = go_template.get(search_start..body_end).unwrap_or("").trim();
        let next_start = close_idx + 2;

        cur_pos = if has_trim_right {
            let mut rem_start = next_start;
            while bytes.get(rem_start).is_some_and(u8::is_ascii_whitespace) {
                rem_start += 1;
            }
            rem_start
        } else {
            next_start
        };

        if tag_body.starts_with("/*") {
            continue;
        }

        let tokens = tokenize_action(tag_body, search_start, go_template)?;
        dispatch_action_tag(
            &tokens,
            &mut block_stack,
            &mut out,
            &mut after_tag,
            go_template,
        )?;
    }

    if let Some(unclosed) = block_stack.last() {
        return Err(Error::Config(format!(
            "unclosed Go template block '{unclosed:?}' at end of template"
        )));
    }

    Ok(out)
}

fn dispatch_action_tag(
    tokens: &[ActionToken],
    block_stack: &mut Vec<BlockKind>,
    out: &mut String,
    after_tag: &mut bool,
    go_template: &str,
) -> Result<()> {
    let Some(first) = tokens.first() else {
        return Ok(());
    };
    let first_name = match first {
        ActionToken::Ident(name, _) => name.as_str(),
        _ => "",
    };
    let current_scope = match block_stack.last() {
        Some(BlockKind::RangeMessages) => ScopeContext::Messages,
        Some(BlockKind::RangeTools | BlockKind::WithTools) => ScopeContext::Tools,
        Some(BlockKind::WithSystem) => ScopeContext::System,
        Some(BlockKind::WithPrompt) => ScopeContext::Prompt,
        _ => ScopeContext::TopLevel,
    };

    match first_name {
        "range" => handle_range_tag(tokens, first, block_stack, out, after_tag, go_template),
        "if" => {
            let rest = tokens.get(1..).unwrap_or(&[]);
            let cond_str = parse_condition(rest, current_scope, go_template)?;
            block_stack.push(BlockKind::If);
            let stmt_str = format!("if {cond_str}");
            emit_statement_tag(out, &stmt_str, after_tag);
            Ok(())
        }
        "else" => handle_else_tag(
            tokens,
            first,
            current_scope,
            block_stack,
            out,
            after_tag,
            go_template,
        ),
        "with" => handle_with_tag(tokens, first, block_stack, out, after_tag, go_template),
        "end" => {
            let closed = block_stack.pop().ok_or_else(|| {
                syntax_error(
                    "unexpected 'end' without matching open tag",
                    first.pos(),
                    go_template,
                )
            })?;
            let stmt_str = match closed {
                BlockKind::RangeMessages | BlockKind::RangeTools => "/for",
                BlockKind::If
                | BlockKind::ElseIf
                | BlockKind::Else
                | BlockKind::WithSystem
                | BlockKind::WithPrompt
                | BlockKind::WithTools => "/if",
            };
            emit_statement_tag(out, stmt_str, after_tag);
            Ok(())
        }
        "define" | "template" | "block" | "printf" | "len" | "slice" | "index" | "call"
        | "html" | "js" | "urlquery" => {
            Err(unsupported_error(first_name, first.pos(), go_template))
        }
        _ => {
            let expr_str = translate_expression(tokens, current_scope, go_template)?;
            emit_content(out, &expr_str, after_tag);
            Ok(())
        }
    }
}

fn handle_range_tag(
    tokens: &[ActionToken],
    first: &ActionToken,
    block_stack: &mut Vec<BlockKind>,
    out: &mut String,
    after_tag: &mut bool,
    go_template: &str,
) -> Result<()> {
    let mut target_coll = "";
    let mut target_pos = first.pos();
    for t in tokens.get(1..).unwrap_or(&[]) {
        if let ActionToken::Ident(name, pos) = t
            && (name.starts_with('.') || name.starts_with('$'))
        {
            target_coll = name.as_str();
            target_pos = *pos;
        }
    }

    let stmt_str = match target_coll {
        ".Messages" | "$.Messages" => {
            block_stack.push(BlockKind::RangeMessages);
            "for message in messages"
        }
        ".Tools" | "$.Tools" => {
            block_stack.push(BlockKind::RangeTools);
            "for tool in tools"
        }
        "" => {
            return Err(syntax_error(
                "missing collection in range",
                first.pos(),
                go_template,
            ));
        }
        other => return Err(unsupported_error(other, target_pos, go_template)),
    };

    emit_statement_tag(out, stmt_str, after_tag);
    Ok(())
}

fn handle_else_tag(
    tokens: &[ActionToken],
    first: &ActionToken,
    current_scope: ScopeContext,
    block_stack: &mut [BlockKind],
    out: &mut String,
    after_tag: &mut bool,
    go_template: &str,
) -> Result<()> {
    if matches!(tokens.get(1), Some(ActionToken::Ident(name, _)) if name == "if") {
        let rest = tokens.get(2..).unwrap_or(&[]);
        let cond_str = parse_condition(rest, current_scope, go_template)?;
        if let Some(top) = block_stack.last_mut() {
            if matches!(top, BlockKind::If | BlockKind::ElseIf) {
                *top = BlockKind::ElseIf;
            } else {
                return Err(syntax_error(
                    "unexpected 'else if'",
                    first.pos(),
                    go_template,
                ));
            }
        } else {
            return Err(syntax_error(
                "unexpected 'else if' without open if",
                first.pos(),
                go_template,
            ));
        }
        let stmt_str = format!("elif {cond_str}");
        emit_statement_tag(out, &stmt_str, after_tag);
    } else {
        if let Some(top) = block_stack.last_mut() {
            if matches!(
                top,
                BlockKind::If
                    | BlockKind::ElseIf
                    | BlockKind::WithSystem
                    | BlockKind::WithPrompt
                    | BlockKind::WithTools
            ) {
                *top = BlockKind::Else;
            } else {
                return Err(syntax_error("unexpected 'else'", first.pos(), go_template));
            }
        } else {
            return Err(syntax_error(
                "unexpected 'else' without open block",
                first.pos(),
                go_template,
            ));
        }
        emit_statement_tag(out, "else", after_tag);
    }
    Ok(())
}

fn handle_with_tag(
    tokens: &[ActionToken],
    first: &ActionToken,
    block_stack: &mut Vec<BlockKind>,
    out: &mut String,
    after_tag: &mut bool,
    go_template: &str,
) -> Result<()> {
    let mut target = "";
    let mut target_pos = first.pos();
    for t in tokens.get(1..).unwrap_or(&[]) {
        if let ActionToken::Ident(name, pos) = t {
            target = name.as_str();
            target_pos = *pos;
            break;
        }
    }
    let stmt_str = match target {
        ".System" | "$.System" => {
            block_stack.push(BlockKind::WithSystem);
            "if system != \"\""
        }
        ".Prompt" | "$.Prompt" => {
            block_stack.push(BlockKind::WithPrompt);
            "if prompt != \"\""
        }
        ".Tools" | "$.Tools" => {
            block_stack.push(BlockKind::WithTools);
            "if has_tools"
        }
        "" => {
            return Err(syntax_error(
                "missing target in with",
                first.pos(),
                go_template,
            ));
        }
        other => return Err(unsupported_error(other, target_pos, go_template)),
    };
    emit_statement_tag(out, stmt_str, after_tag);
    Ok(())
}
