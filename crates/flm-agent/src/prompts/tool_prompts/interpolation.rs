//! Single-pass prompt interpolation sanitizer and `<inbox_batch>` renderers (`L72.F.3`, `L170.B.1`).

use super::{MAX_TURN_INBOX_BATCH_BYTES, raw_tool_templates};

pub(super) const FORBIDDEN_PROMPT_TAGS: &[(&str, &str)] = &[
    ("<tool_call>", "[tool_call]"),
    ("</tool_call>", "[/tool_call]"),
    ("<tool_response>", "[tool_response]"),
    ("</tool_response>", "[/tool_response]"),
    ("<subagent_identity>", "[subagent_identity]"),
    ("</subagent_identity>", "[/subagent_identity]"),
    ("<exchange>", "[exchange]"),
    ("</exchange>", "[/exchange]"),
    ("<turns>", "[turns]"),
    ("</turns>", "[/turns]"),
    ("<diff>", "[diff]"),
    ("</diff>", "[/diff]"),
    ("<goal>", "[goal]"),
    ("</goal>", "[/goal]"),
    ("<transcript>", "[transcript]"),
    ("</transcript>", "[/transcript]"),
    ("<objective>", "[objective]"),
    ("</objective>", "[/objective]"),
    ("<task>", "[task]"),
    ("</task>", "[/task]"),
    ("<since>", "[since]"),
    ("</since>", "[/since]"),
    ("<inbox_batch>", "[inbox_batch]"),
    ("</inbox_batch>", "[/inbox_batch]"),
    ("<turn_context_delta>", "[turn_context_delta]"),
    ("</turn_context_delta>", "[/turn_context_delta]"),
    ("<event>", "[event]"),
    ("<event ", "[event "),
    ("</event>", "[/event]"),
    ("<async_tool_completed>", "[async_tool_completed]"),
    ("<async_tool_completed", "[async_tool_completed"),
    ("</async_tool_completed>", "[/async_tool_completed]"),
    ("<skills>", "[skills]"),
    ("</skills>", "[/skills]"),
    ("<context_attachment>", "[context_attachment]"),
    ("<context_attachment", "[context_attachment"),
    ("</context_attachment>", "[/context_attachment]"),
    ("<attached_context>", "[attached_context]"),
    ("</attached_context>", "[/attached_context]"),
    ("<ref>", "[ref]"),
    ("<ref ", "[ref "),
    ("</ref>", "[/ref]"),
    ("<user_steer>", "[user_steer]"),
    ("<user_steer", "[user_steer"),
    ("</user_steer>", "[/user_steer]"),
    ("<soul_context>", "[soul_context]"),
    ("</soul_context>", "[/soul_context]"),
    ("<user_context>", "[user_context]"),
    ("</user_context>", "[/user_context]"),
    ("<memory_context>", "[memory_context]"),
    ("</memory_context>", "[/memory_context]"),
    ("<memory_catalog>", "[memory_catalog]"),
    ("</memory_catalog>", "[/memory_catalog]"),
    ("<project_context>", "[project_context]"),
    ("</project_context>", "[/project_context]"),
    ("<trajectory_context>", "[trajectory_context]"),
    ("</trajectory_context>", "[/trajectory_context]"),
    (
        "<compacted_untrusted_summary>",
        "[compacted_untrusted_summary]",
    ),
    (
        "</compacted_untrusted_summary>",
        "[/compacted_untrusted_summary]",
    ),
    ("<preserved_todo_plan>", "[preserved_todo_plan]"),
    ("</preserved_todo_plan>", "[/preserved_todo_plan]"),
    ("<artifact>", "[artifact]"),
    ("</artifact>", "[/artifact]"),
    ("<finding>", "[finding]"),
    ("</finding>", "[/finding]"),
    ("<file>", "[file]"),
    ("</file>", "[/file]"),
    ("<attached_file", "[attached_file"),
    ("</attached_file>", "[/attached_file]"),
    ("<review_feedback", "[review_feedback"),
    ("</review_feedback>", "[/review_feedback]"),
    ("<goal_feedback>", "[goal_feedback]"),
    ("</goal_feedback>", "[/goal_feedback]"),
    ("<turn>", "[turn]"),
    ("</turn>", "[/turn]"),
    ("<user>", "[user]"),
    ("</user>", "[/user]"),
    ("<assistant>", "[assistant]"),
    ("</assistant>", "[/assistant]"),
    ("<user_message>", "[user_message]"),
    ("</user_message>", "[/user_message]"),
    ("<assistant_message>", "[assistant_message]"),
    ("</assistant_message>", "[/assistant_message]"),
    ("<btw_question>", "[btw_question]"),
    ("</btw_question>", "[/btw_question]"),
    ("<user_request>", "[user_request]"),
    ("</user_request>", "[/user_request]"),
    ("<partial_output>", "[partial_output]"),
    ("</partial_output>", "[/partial_output]"),
    ("<focus_directive>", "[focus_directive]"),
    ("</focus_directive>", "[/focus_directive]"),
    ("<summary>", "[summary]"),
    ("</summary>", "[/summary]"),
    ("<artifacts>", "[artifacts]"),
    ("</artifacts>", "[/artifacts]"),
    ("<findings>", "[findings]"),
    ("</findings>", "[/findings]"),
    ("<modified_files>", "[modified_files]"),
    ("</modified_files>", "[/modified_files]"),
    ("<tool_result>", "[tool_result]"),
    ("<tool_result ", "[tool_result "),
    ("</tool_result>", "[/tool_result]"),
    ("<tool_error>", "[tool_error]"),
    ("</tool_error>", "[/tool_error]"),
    ("<loop_nudge>", "[loop_nudge]"),
    ("</loop_nudge>", "[/loop_nudge]"),
    ("<zone0_system>", "[zone0_system]"),
    ("</zone0_system>", "[/zone0_system]"),
    ("<tools>", "[tools]"),
    ("</tools>", "[/tools]"),
    ("<model_roster>", "[model_roster]"),
    ("</model_roster>", "[/model_roster]"),
    ("<recent_terminal_activity>", "[recent_terminal_activity]"),
    ("<recent_terminal_activity ", "[recent_terminal_activity "),
    ("</recent_terminal_activity>", "[/recent_terminal_activity]"),
    ("<overflow_digest", "[overflow_digest"),
    ("</overflow_digest>", "[/overflow_digest]"),
    ("<preserved_user_prompts>", "[preserved_user_prompts]"),
    ("</preserved_user_prompts>", "[/preserved_user_prompts]"),
    ("<preserved_workspace_files>", "[preserved_workspace_files]"),
    (
        "</preserved_workspace_files>",
        "[/preserved_workspace_files]",
    ),
    ("<preserved_active_skills>", "[preserved_active_skills]"),
    ("</preserved_active_skills>", "[/preserved_active_skills]"),
    ("<preserved_bookmarks>", "[preserved_bookmarks]"),
    ("</preserved_bookmarks>", "[/preserved_bookmarks]"),
    ("<preserved_plan_state>", "[preserved_plan_state]"),
    ("</preserved_plan_state>", "[/preserved_plan_state]"),
    ("<preserved_todo_checklist>", "[preserved_todo_checklist]"),
    ("</preserved_todo_checklist>", "[/preserved_todo_checklist]"),
    ("<turn ", "[turn "),
    ("<role>", "[role]"),
    ("</role>", "[/role]"),
    ("<|im_start|>", "[|im_start|]"),
    ("<|im_end|>", "[|im_end|]"),
    ("<|endoftext|>", "[|endoftext|]"),
    ("<|eot_id|>", "[|eot_id|]"),
    ("<|begin_of_text|>", "[|begin_of_text|]"),
    ("<|start_header_id|>", "[|start_header_id|]"),
    ("<|end_header_id|>", "[|end_header_id|]"),
    ("<|start|>", "[|start|]"),
    ("<|end|>", "[|end|]"),
    ("<|message|>", "[|message|]"),
    ("<|channel|>", "[|channel|]"),
    ("<|call|>", "[|call|]"),
    ("<|return|>", "[|return|]"),
    ("<|constrain|>", "[|constrain|]"),
    ("<|role_end|>", "[|role_end|]"),
    ("<|user|>", "[|user|]"),
    ("<|assistant|>", "[|assistant|]"),
    ("<|system|>", "[|system|]"),
    ("<|turn>", "[|turn]"),
    ("<turn|>", "[turn|]"),
    ("<|tool>", "[|tool]"),
    ("<tool|>", "[tool|]"),
    ("<|tool_call>", "[|tool_call]"),
    ("<tool_call|>", "[tool_call|]"),
    ("<|tool_response>", "[|tool_response]"),
    ("<tool_response|>", "[tool_response|]"),
    ("<|thought", "[|thought"),
    ("<thought|>", "[thought|]"),
    ("<|think|>", "[|think|]"),
    ("<start_of_turn>", "[start_of_turn]"),
    ("</start_of_turn>", "[/start_of_turn]"),
    ("<end_of_turn>", "[end_of_turn]"),
    ("</end_of_turn>", "[/end_of_turn]"),
    ("<｜User｜>", "[｜User｜]"),
    ("<｜Assistant｜>", "[｜Assistant｜]"),
    ("<｜tool▁calls▁begin｜>", "[｜tool▁calls▁begin｜]"),
    ("<｜tool▁calls▁end｜>", "[｜tool▁calls▁end｜]"),
    ("<｜tool▁call▁begin｜>", "[｜tool▁call▁begin｜]"),
    ("<｜tool▁call▁end｜>", "[｜tool▁call▁end｜]"),
];

const SWAR_U128_LANES: usize = 16;
const SWAR_LO_U128: u128 = 0x0101_0101_0101_0101_0101_0101_0101_0101;
const SWAR_HI_U128: u128 = 0x8080_8080_8080_8080_8080_8080_8080_8080;
const SWAR_SPACE_U128: u128 = 0x2020_2020_2020_2020_2020_2020_2020_2020;
const SWAR_LT_U128: u128 = 0x3C3C_3C3C_3C3C_3C3C_3C3C_3C3C_3C3C_3C3C;
const ASCII_SPACE_BYTE: u8 = 0x20;
const ASCII_TILDE_BYTE: u8 = 0x7E;
const ASCII_LT_BYTE: u8 = b'<';

#[inline]
fn is_clean_printable_ascii_without_lt(bytes: &[u8]) -> bool {
    let (chunks, remainder) = bytes.as_chunks::<SWAR_U128_LANES>();
    for &arr in chunks {
        let w = u128::from_ne_bytes(arr);
        let flagged = w
            | w.wrapping_sub(SWAR_SPACE_U128)
            | w.wrapping_add(SWAR_LO_U128)
            | (w ^ SWAR_LT_U128).wrapping_sub(SWAR_LO_U128);
        if (flagged & SWAR_HI_U128) != 0 {
            return false;
        }
    }
    for &b in remainder {
        if !(ASCII_SPACE_BYTE..=ASCII_TILDE_BYTE).contains(&b) || b == ASCII_LT_BYTE {
            return false;
        }
    }
    true
}

/// Neutralizes structural XML/protocol tags and strips invisible smuggling chars (`L72.F.3`).
///
/// Prevents user inputs, diffs, transcripts, or tool outputs from smuggling Plane-14 Unicode Tags,
/// Bidi overrides, zero-width split tokens, or C0 controls, or breaking out of `<exchange>`,
/// `<turns>`, `<diff>`, `<goal>`, `<transcript>`, `<subagent_identity>`, `<inbox_batch>`, or
/// `<tool_call>` blocks.
///
/// Fast path: returns [`std::borrow::Cow::Borrowed`] with **0 heap allocations** whenever `input`
/// contains neither invisible characters nor forbidden delimiter tags.
#[must_use]
pub fn sanitize_prompt_interpolation(input: &str) -> std::borrow::Cow<'_, str> {
    if is_clean_printable_ascii_without_lt(input.as_bytes()) {
        return std::borrow::Cow::Borrowed(input);
    }
    match md_tmpl::strip_invisible_str(input) {
        std::borrow::Cow::Owned(stripped) => match sanitize_clean_prompt_interpolation(&stripped) {
            std::borrow::Cow::Borrowed(_) => std::borrow::Cow::Owned(stripped),
            std::borrow::Cow::Owned(sanitized) => std::borrow::Cow::Owned(sanitized),
        },
        std::borrow::Cow::Borrowed(clean) => sanitize_clean_prompt_interpolation(clean),
    }
}

fn sanitize_clean_prompt_interpolation(input: &str) -> std::borrow::Cow<'_, str> {
    let Some(lt_pos) = input.find(crate::names::CHAR_LT) else {
        return std::borrow::Cow::Borrowed(input);
    };
    sanitize_clean_prompt_interpolation_from(input, lt_pos)
}

fn sanitize_clean_prompt_interpolation_from(
    input: &str,
    mut lt_pos: usize,
) -> std::borrow::Cow<'_, str> {
    let mut out: Option<String> = None;
    let mut last_copied = 0_usize;

    loop {
        let tail = &input[lt_pos..];
        let mut matched: Option<(&str, &str)> = None;
        if matches!(
            tail.as_bytes().get(1),
            Some(b'/' | b'|' | 0xEF | b'a'..=b'z')
        ) {
            for &(tag, replacement) in FORBIDDEN_PROMPT_TAGS {
                if tail.starts_with(tag) {
                    matched = Some((tag, replacement));
                    break;
                }
            }
        }
        let next_search_from = if let Some((tag, replacement)) = matched {
            let buf = out.get_or_insert_with(|| String::with_capacity(input.len()));
            buf.push_str(&input[last_copied..lt_pos]);
            buf.push_str(replacement);
            let after_tag = lt_pos.saturating_add(tag.len());
            last_copied = after_tag;
            after_tag
        } else {
            lt_pos.saturating_add(1)
        };
        let Some(rel_next) = input[next_search_from..].find(crate::names::CHAR_LT) else {
            break;
        };
        lt_pos = next_search_from.saturating_add(rel_next);
    }

    match out {
        Some(mut buf) => {
            buf.push_str(&input[last_copied..]);
            std::borrow::Cow::Owned(buf)
        }
        None => std::borrow::Cow::Borrowed(input),
    }
}

/// Legacy multi-pass `.replace` baseline retained solely for comparative benchmarking in `L72.F.3`.
#[must_use]
pub fn sanitize_prompt_interpolation_multi_pass_baseline(input: &str) -> String {
    let mut out = md_tmpl::strip_invisible_str(input).into_owned();
    for &(tag, replacement) in FORBIDDEN_PROMPT_TAGS {
        out = out.replace(tag, replacement);
    }
    out
}

/// Renders a wakeup `<inbox_batch>` and optional `<turn_context_delta>` via compile-time validated
/// `prompts/hooks/inbox_wakeup_batch.tmpl.md` (`L72.F.4`, `L170.B.1`).
#[must_use]
pub fn render_inbox_wakeup_batch(envelopes: &[String], context_delta: Option<&str>) -> String {
    let sanitized_envelopes: Vec<String> = envelopes
        .iter()
        .map(|env| {
            let safe = sanitize_prompt_interpolation(env);
            match crate::quarantine::neutralize_delimiter_rules_cow(safe.as_ref()) {
                std::borrow::Cow::Borrowed(_) => safe.into_owned(),
                std::borrow::Cow::Owned(clean) => clean,
            }
        })
        .collect();
    let (has_delta, safe_delta) = match context_delta {
        Some(d) if !d.trim().is_empty() => {
            let safe = sanitize_prompt_interpolation(d);
            match crate::quarantine::neutralize_delimiter_rules_cow(safe.as_ref()) {
                std::borrow::Cow::Borrowed(_) => (true, safe),
                std::borrow::Cow::Owned(clean) => (true, std::borrow::Cow::Owned(clean)),
            }
        }
        _ => (false, std::borrow::Cow::Borrowed("")),
    };
    match raw_tool_templates::hook_inbox_wakeup_batch::Params::builder()
        .envelopes(sanitized_envelopes)
        .has_context_delta(has_delta)
        .context_delta(safe_delta.as_ref())
        .build()
        .render()
    {
        Ok(rendered) => rendered.trim().to_owned(),
        Err(err) => {
            tracing::error!("inbox_wakeup_batch template rendering failed: {err}");
            String::new()
        }
    }
}

/// Renders `<inbox_batch>` and optional `<turn_context_delta>` into a reusable buffer (`L72.F.3`, `L170.B.1`).
///
/// Reuses `String::with_capacity(MAX_TURN_INBOX_BATCH_BYTES)` with zero steady-state allocations.
pub fn render_inbox_batch_into(
    buf: &mut String,
    sorted_envelopes: &[&str],
    context_delta: Option<&str>,
) {
    buf.clear();
    if buf.capacity() < MAX_TURN_INBOX_BATCH_BYTES {
        buf.reserve(MAX_TURN_INBOX_BATCH_BYTES.saturating_sub(buf.capacity()));
    }
    buf.push_str("<inbox_batch>\n");
    for (idx, env) in sorted_envelopes.iter().enumerate() {
        if idx > 0 {
            buf.push('\n');
        }
        let safe_env = sanitize_prompt_interpolation(env);
        let clean = crate::quarantine::neutralize_delimiter_rules_cow(safe_env.as_ref());
        buf.push_str(&clean);
    }
    buf.push_str("\n</inbox_batch>");
    if let Some(delta) = context_delta {
        let trimmed = delta.trim();
        if !trimmed.is_empty() {
            buf.push_str("\n\n<turn_context_delta>\n");
            let safe_delta = sanitize_prompt_interpolation(trimmed);
            let clean = crate::quarantine::neutralize_delimiter_rules_cow(safe_delta.as_ref());
            buf.push_str(&clean);
            buf.push_str("\n</turn_context_delta>");
        }
    }
}
