//! Hugging Face Jinja chat template syntax translation to `md-tmpl` (`L143.A.1`).

const FRONTMATTER_CAPACITY_PADDING: usize = 256;
const COMMENT_OPEN: &str = "{#";
const COMMENT_CLOSE: &str = "#}";
const STMT_OPEN: &str = "{%";
const BLOCKQUOTE_PREFIX: &str = "> ";

const JINJA_FRONTMATTER: &str = r#"---
params:
  - system_header = trusted str := ""
  - messages = list(rendered = trusted str, role = str, content = str) := []
  - generation_prompt = trusted str := ""
  - tools = list(name = str, description = str, parameters = trusted str) := []
  - add_generation_prompt = bool := false
  - thinking_option = str := "on"
  - enable_thinking = option(bool) := None
  - bos_token = trusted str := ""
  - eos_token = trusted str := ""
---
"#;

const SYNTHESIZED_FRONTMATTER: &str = r#"---
params:
  - system_header = trusted str := ""
  - messages = list(rendered = trusted str, role = str, content = str) := []
  - generation_prompt = trusted str := ""
  - tools = list(name = str, description = str, parameters = trusted str) := []
  - prompt = str := ""
  - system = trusted str := ""
  - add_generation_prompt = bool := false
  - thinking_option = str := "on"
  - enable_thinking = option(bool) := None
  - bos_token = trusted str := ""
  - eos_token = trusted str := ""
---
"#;

const BRACKET_PATTERNS: &[(&str, &str)] = &[
    ("['role']", ".role"),
    ("[\"role\"]", ".role"),
    ("['content']", ".content"),
    ("[\"content\"]", ".content"),
    ("['reasoning_content']", ".reasoning_content"),
    ("[\"reasoning_content\"]", ".reasoning_content"),
    ("['tool_calls']", ".tool_calls"),
    ("[\"tool_calls\"]", ".tool_calls"),
    ("['function']", ".function"),
    ("[\"function\"]", ".function"),
    ("['name']", ".name"),
    ("[\"name\"]", ".name"),
    ("['arguments']", ".arguments"),
    ("[\"arguments\"]", ".arguments"),
    ("['description']", ".description"),
    ("[\"description\"]", ".description"),
    ("['parameters']", ".parameters"),
    ("[\"parameters\"]", ".parameters"),
];

const LOOP_PATTERNS: &[(&str, &str)] = &[
    ("not loop.first", "idx(message) != 0"),
    ("!loop.first", "idx(message) != 0"),
    ("not loop.last", "!loop.last"),
    ("!loop.last", "!loop.last"),
    ("loop.first", "(idx(message) == 0)"),
    ("loop.index0", "idx(message)"),
    ("loop.index", "(idx(message) + 1)"),
];

const TAG_REPLACEMENTS: &[(&str, &str)] = &[
    ("{% endif %}", "{% /if %}"),
    ("{%- endif %}", "{%- /if %}"),
    ("{% endif -%}", "{% /if -%}"),
    ("{%- endif -%}", "{%- /if -%}"),
    ("{% endfor %}", "{% /for %}"),
    ("{%- endfor %}", "{%- /for %}"),
    ("{% endfor -%}", "{% /for -%}"),
    ("{%- endfor -%}", "{%- /for -%}"),
];

const CONDITIONAL_STMT_MARKERS: &[&str] = &["{% if ", "{%- if ", "{% elif ", "{%- elif "];
const CONDITION_REPLACEMENTS: &[(&str, &str)] = &[
    (" and ", " && "),
    (" or ", " || "),
    (" not ", " ! "),
    (" not(", " !("),
];

/// Translates Hugging Face Jinja template syntax into `md-tmpl` syntax (`L143.A.1`).
///
/// Converts:
/// - `message['role']` -> `message.role`
/// - `message['content']` -> `message.content`
/// - `tool_call['function']` -> `tool_call.function`
/// - `not loop.first` / `!loop.first` -> `idx(message) != 0`
/// - `loop.first` -> `(idx(message) == 0)`
/// - `loop.index0` -> `idx(message)`
/// - `{% for message in messages %}` -> `> {% for message in messages %}`
/// - `{% endif %}` -> `{% /if %}`
/// - `{% endfor %}` -> `{% /for %}`
/// - conditions: ` and ` -> ` && `, ` or ` -> ` || `, ` not ` -> ` ! `
#[must_use]
pub fn convert_jinja_to_md_tmpl(jinja: &str) -> String {
    let mut out = String::with_capacity(jinja.len() + FRONTMATTER_CAPACITY_PADDING);

    // 1. Synthesize frontmatter
    out.push_str(JINJA_FRONTMATTER);

    // 2. Strip comments `{# ... #}`
    let without_comments = strip_jinja_comments(jinja);

    // 3. Process line by line
    let mut prev_tag = false;
    let mut prev_blank = true;

    for raw_line in without_comments.lines() {
        let trimmed = raw_line.trim_start();
        if trimmed.is_empty() {
            out.push('\n');
            prev_blank = true;
            prev_tag = false;
            continue;
        }

        // Replace bracket syntax: message['key'] -> message.key
        let line = replace_bracket_access(raw_line);

        // Replace Jinja loop keywords with md-tmpl equivalents
        let line = replace_jinja_loop_keywords(&line);

        // Replace Jinja closing tags: {% endif %} -> {% /if %}, {% endfor %} -> {% /for %}
        let line = replace_jinja_closing_tags(&line);

        // Ensure standalone `{%` statements are blockquoted with valid blank-line neighbors
        if line.trim_start().starts_with(STMT_OPEN) {
            if !prev_blank && !prev_tag {
                out.push('\n');
            }
            let inner = line.trim_start();
            let leading_ws = line.get(..line.len() - inner.len()).unwrap_or("");
            let converted_stmt = replace_jinja_stmt_conditions(inner);
            out.push_str(leading_ws);
            out.push_str(BLOCKQUOTE_PREFIX);
            out.push_str(&converted_stmt);
            out.push('\n');
            prev_tag = true;
            prev_blank = false;
        } else {
            if prev_tag && !line.trim().is_empty() {
                out.push('\n');
            }
            out.push_str(&line);
            out.push('\n');
            prev_blank = line.trim().is_empty();
            prev_tag = false;
        }
    }

    out
}

pub(crate) fn synthesize_frontmatter(body: &str) -> String {
    let mut out = String::with_capacity(body.len() + FRONTMATTER_CAPACITY_PADDING);
    out.push_str(SYNTHESIZED_FRONTMATTER);
    out.push_str(body);
    out
}

fn strip_jinja_comments(src: &str) -> String {
    let mut result = String::with_capacity(src.len());
    let mut remaining = src;
    while let Some(start) = remaining.find(COMMENT_OPEN) {
        if let Some(prefix) = remaining.get(..start) {
            result.push_str(prefix);
        }
        let after_start = remaining.get(start + COMMENT_OPEN.len()..).unwrap_or("");
        if let Some(end) = after_start.find(COMMENT_CLOSE) {
            remaining = after_start.get(end + COMMENT_CLOSE.len()..).unwrap_or("");
        } else {
            remaining = "";
            break;
        }
    }
    result.push_str(remaining);
    result
}

fn replace_bracket_access(line: &str) -> String {
    let mut res = line.to_owned();
    for &(pat, repl) in BRACKET_PATTERNS {
        res = res.replace(pat, repl);
    }
    res
}

fn replace_jinja_loop_keywords(line: &str) -> String {
    let mut res = line.to_owned();
    for &(pat, repl) in LOOP_PATTERNS {
        res = res.replace(pat, repl);
    }
    res
}

fn replace_jinja_closing_tags(line: &str) -> String {
    let mut res = line.to_owned();
    for &(pat, repl) in TAG_REPLACEMENTS {
        res = res.replace(pat, repl);
    }
    res
}

fn replace_jinja_stmt_conditions(stmt: &str) -> String {
    let mut res = stmt.to_owned();
    if CONDITIONAL_STMT_MARKERS.iter().any(|&m| res.contains(m)) {
        for &(pat, repl) in CONDITION_REPLACEMENTS {
            res = res.replace(pat, repl);
        }
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_template::{ChatMessage, MdTmplChatTemplate};

    #[test]
    fn test_l174_b1_jinja_not_loop_first_and_unclosed_comment() {
        let stripped = strip_jinja_comments("Prefix {# unclosed trailing comment");
        assert_eq!(
            stripped, "Prefix ",
            "unclosed Jinja comment must not duplicate prefix or leak comment text"
        );
        let converted_unclosed = convert_jinja_to_md_tmpl("Hello {# closed #}World {# unclosed");
        assert!(converted_unclosed.contains("Hello World"));
        assert!(!converted_unclosed.contains("Hello World Hello"));
        assert!(!converted_unclosed.contains("unclosed"));

        let jinja = concat!(
            "{% for message in messages %}\n",
            "{% if not loop.first %}\n",
            "---\n",
            "{% endif %}\n",
            "{% if loop.first %}\n",
            "[FIRST]\n",
            "{% endif %}\n",
            "{% if not  loop.first %}\n",
            "[NONFIRST]\n",
            "{% endif %}\n",
            "{% if not loop.last %}\n",
            "[MORE]\n",
            "{% endif %}\n",
            "{{ message['role'] }}: {{ message['content'] }}\n",
            "{% endfor %}\n{# trailing unclosed comment",
        );
        let tpl = MdTmplChatTemplate::from_jinja(jinja)
            .expect("Jinja template with `{% if not loop.first %}` must compile via md-tmpl");
        let messages = vec![ChatMessage::user("First"), ChatMessage::assistant("Second")];
        let rendered = tpl.render(&messages, false).expect("render chat template");
        assert!(rendered.contains("[FIRST]"));
        assert!(rendered.contains("[MORE]"));
        assert!(rendered.contains("user: First"));
        assert!(rendered.contains("[NONFIRST]"));
        assert!(rendered.contains("assistant: Second"));
        assert!(!rendered.contains("trailing unclosed comment"));
    }
}
