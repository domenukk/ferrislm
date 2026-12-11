#![forbid(unsafe_code)]
//! Compile-time validated `md-tmpl` renderers for all agent prompt templates.
//!
//! Covers tool descriptions (`prompts/tools/*.tmpl.md`), task prompts (`prompts/tasks/*.tmpl.md`),
//! persona prompts (`prompts/personas/*.tmpl.md`), command prompts, and hook prompts.

pub(crate) mod raw_tool_templates {
    md_tmpl::include_template!("prompts/tools/apply_patch.tmpl.md" => tool_apply_patch);
    md_tmpl::include_template!("prompts/tools/ask_question.tmpl.md" => tool_ask_question);
    md_tmpl::include_template!("prompts/tools/batch.tmpl.md" => tool_batch);
    md_tmpl::include_template!("prompts/tools/battery.tmpl.md" => tool_battery);
    md_tmpl::include_template!("prompts/tools/bookmark_add.tmpl.md" => tool_bookmark_add);
    md_tmpl::include_template!("prompts/tools/bookmark_list.tmpl.md" => tool_bookmark_list);
    md_tmpl::include_template!("prompts/tools/bookmark_remove.tmpl.md" => tool_bookmark_remove);
    md_tmpl::include_template!("prompts/tools/calculator.tmpl.md" => tool_calculator);
    md_tmpl::include_template!("prompts/tools/clock.tmpl.md" => tool_clock);
    md_tmpl::include_template!("prompts/tools/config_get.tmpl.md" => tool_config_get);
    md_tmpl::include_template!("prompts/tools/config_set.tmpl.md" => tool_config_set);
    md_tmpl::include_template!("prompts/tools/consult_advisor.tmpl.md" => tool_consult_advisor);
    md_tmpl::include_template!("prompts/tools/conversation_search.tmpl.md" => tool_conversation_search);
    md_tmpl::include_template!("prompts/tools/device_info.tmpl.md" => tool_device_info);
    md_tmpl::include_template!("prompts/tools/device_status.tmpl.md" => tool_device_status);
    md_tmpl::include_template!("prompts/tools/edit_file.tmpl.md" => tool_edit_file);
    md_tmpl::include_template!("prompts/tools/file_read.tmpl.md" => tool_file_read);
    md_tmpl::include_template!("prompts/tools/file_write.tmpl.md" => tool_file_write);
    md_tmpl::include_template!("prompts/tools/hub_search_models.tmpl.md" => tool_hub_search_models);
    md_tmpl::include_template!("prompts/tools/propose_model_download.tmpl.md" => tool_propose_model_download);
    md_tmpl::include_template!("prompts/tools/http_fetch.tmpl.md" => tool_http_fetch);
    md_tmpl::include_template!("prompts/tools/http_request.tmpl.md" => tool_http_request);
    md_tmpl::include_template!("prompts/tools/list_dir.tmpl.md" => tool_list_dir);
    md_tmpl::include_template!("prompts/tools/manage_tasks.tmpl.md" => tool_manage_tasks);
    md_tmpl::include_template!("prompts/tools/media_ocr.tmpl.md" => tool_media_ocr);
    md_tmpl::include_template!("prompts/tools/memory_get.tmpl.md" => tool_memory_get);
    md_tmpl::include_template!("prompts/tools/memory_put.tmpl.md" => tool_memory_put);
    md_tmpl::include_template!("prompts/tools/notify_user.tmpl.md" => tool_notify_user);
    md_tmpl::include_template!("prompts/tools/python.tmpl.md" => tool_python);
    md_tmpl::include_template!("prompts/tools/random.tmpl.md" => tool_random);
    md_tmpl::include_template!("prompts/tools/read_observation.tmpl.md" => tool_read_observation);
    md_tmpl::include_template!("prompts/tools/read_skill.tmpl.md" => tool_read_skill);
    md_tmpl::include_template!("prompts/tools/report_to_parent.tmpl.md" => tool_report_to_parent);
    md_tmpl::include_template!("prompts/tools/schedule.tmpl.md" => tool_schedule);
    md_tmpl::include_template!("prompts/tools/shell.tmpl.md" => tool_shell);
    md_tmpl::include_template!("prompts/tools/search_files.tmpl.md" => tool_search_files);
    md_tmpl::include_template!("prompts/tools/spawn_subagent.tmpl.md" => tool_spawn_subagent);
    md_tmpl::include_template!("prompts/tools/terminal_read.tmpl.md" => tool_terminal_read);
    md_tmpl::include_template!("prompts/tools/terminal_exec.tmpl.md" => tool_terminal_exec);
    md_tmpl::include_template!("prompts/tools/terminal_send_input.tmpl.md" => tool_terminal_send_input);
    md_tmpl::include_template!("prompts/tools/web_fetch.tmpl.md" => tool_web_fetch);
    md_tmpl::include_template!("prompts/tools/web_search.tmpl.md" => tool_web_search);
    md_tmpl::include_template!("prompts/tools/webview_inspect.tmpl.md" => tool_webview_inspect);
    md_tmpl::include_template!("prompts/tools/wikipedia.tmpl.md" => tool_wikipedia);
    md_tmpl::include_template!("prompts/tools/calendar_query.tmpl.md" => tool_calendar_query);
    md_tmpl::include_template!("prompts/tools/calendar_create.tmpl.md" => tool_calendar_create);
    md_tmpl::include_template!("prompts/tools/contacts_create.tmpl.md" => tool_contacts_create);
    md_tmpl::include_template!("prompts/tools/contacts_search.tmpl.md" => tool_contacts_search);
    md_tmpl::include_template!("prompts/tools/device_location.tmpl.md" => tool_device_location);
    md_tmpl::include_template!("prompts/tools/external_intent.tmpl.md" => tool_external_intent);
    md_tmpl::include_template!("prompts/tools/health_summary.tmpl.md" => tool_health_summary);
    md_tmpl::include_template!("prompts/tools/tool_result_cancelled.tmpl.md" => tool_result_cancelled);
    md_tmpl::include_template!("prompts/tasks/title.tmpl.md" => task_title);
    md_tmpl::include_template!("prompts/tasks/review_feedback.tmpl.md" => task_review_feedback);
    md_tmpl::include_template!("prompts/personas/persona_system.tmpl.md" => persona_system);
    const _: &str = include_str!("../../../prompts/personas/persona_system.tmpl.md");
    md_tmpl::include_template!("prompts/hooks/goal_judge.tmpl.md" => hook_goal_judge);
    md_tmpl::include_template!("prompts/hooks/inbox_wakeup_batch.tmpl.md" => hook_inbox_wakeup_batch);
    md_tmpl::include_template!("prompts/hooks/subagent_termination_reminder.tmpl.md" => hook_subagent_termination_reminder);
    md_tmpl::include_template!("prompts/commands/changelog.tmpl.md" => cmd_changelog);
    md_tmpl::include_template!("prompts/commands/compact.tmpl.md" => cmd_compact);
    md_tmpl::include_template!("prompts/commands/goal.tmpl.md" => cmd_goal);
    md_tmpl::include_template!("prompts/commands/plan.tmpl.md" => cmd_plan);
    md_tmpl::include_template!("prompts/commands/security_review.tmpl.md" => cmd_security_review);
    md_tmpl::include_template!("prompts/commands/simplify.tmpl.md" => cmd_simplify);
    md_tmpl::include_template!("prompts/commands/verify.tmpl.md" => cmd_verify);
    md_tmpl::include_template!("prompts/commands/batch.tmpl.md" => cmd_batch);
    md_tmpl::include_template!("prompts/tools/grep_trajectories.tmpl.md" => tool_grep_trajectories);
    md_tmpl::include_template!("prompts/tools/list_models.tmpl.md" => tool_list_models);
    md_tmpl::include_template!("prompts/tools/list_trajectories.tmpl.md" => tool_list_trajectories);
    md_tmpl::include_template!("prompts/tools/read_trajectory_slice.tmpl.md" => tool_read_trajectory_slice);
    md_tmpl::include_template!("prompts/tools/runtime_status.tmpl.md" => tool_runtime_status);
    md_tmpl::include_template!("prompts/tools/trajectory_search.tmpl.md" => tool_trajectory_search);
    md_tmpl::include_template!("prompts/tools/discover_tools.tmpl.md" => tool_discover_tools);
    md_tmpl::include_template!("prompts/tools/find_files.tmpl.md" => tool_find_files);
    md_tmpl::include_template!("prompts/tools/glob.tmpl.md" => tool_glob);
    md_tmpl::include_template!("prompts/tools/grep.tmpl.md" => tool_grep);
    md_tmpl::include_template!("prompts/tools/read_file.tmpl.md" => tool_read_file);
    md_tmpl::include_template!("prompts/tools/fs_stat.tmpl.md" => tool_fs_stat);
    md_tmpl::include_template!("prompts/tools/fs_copy.tmpl.md" => tool_fs_copy);
    md_tmpl::include_template!("prompts/tools/fs_delete.tmpl.md" => tool_fs_delete);
    md_tmpl::include_template!("prompts/tools/fs_move.tmpl.md" => tool_fs_move);
    md_tmpl::include_template!("prompts/tools/vcs_status.tmpl.md" => tool_vcs_status);
    md_tmpl::include_template!("prompts/tools/vcs_diff.tmpl.md" => tool_vcs_diff);
    md_tmpl::include_template!("prompts/tools/vcs_log.tmpl.md" => tool_vcs_log);
    md_tmpl::include_template!("prompts/tools/vcs_blame.tmpl.md" => tool_vcs_blame);
    md_tmpl::include_template!("prompts/tools/vcs_restore.tmpl.md" => tool_vcs_restore);
    md_tmpl::include_template!("prompts/tools/vcs_clone.tmpl.md" => tool_vcs_clone);
    md_tmpl::include_template!("prompts/tools/storage_recovery.tmpl.md" => tool_storage_recovery);
    md_tmpl::include_template!("prompts/tools/android_intent.tmpl.md" => tool_android_intent);
    md_tmpl::include_template!("prompts/tools/android_broadcast_subscribe.tmpl.md" => tool_android_broadcast_subscribe);
    md_tmpl::include_template!("prompts/tools/ios_shortcut.tmpl.md" => tool_ios_shortcut);
    md_tmpl::include_template!("prompts/tools/ios_live_activity.tmpl.md" => tool_ios_live_activity);
    md_tmpl::include_template!("prompts/tools/ai_intent_reply.tmpl.md" => tool_ai_intent_reply);
    md_tmpl::include_template!("prompts/tools/mobile_events_poll.tmpl.md" => tool_mobile_events_poll);
    md_tmpl::include_template!("prompts/tools/plan_enter.tmpl.md" => tool_plan_enter);
    md_tmpl::include_template!("prompts/tools/plan_exit.tmpl.md" => tool_plan_exit);
    md_tmpl::include_template!("prompts/tools/todowrite.tmpl.md" => tool_todowrite);
    md_tmpl::include_template!("prompts/tools/todoread.tmpl.md" => tool_todoread);
    md_tmpl::include_template!("prompts/tools/send_message.tmpl.md" => tool_send_message);
    md_tmpl::include_template!("prompts/tools/list_agents.tmpl.md" => tool_list_agents);
    md_tmpl::include_template!("prompts/tools/codesearch.tmpl.md" => tool_codesearch);
    md_tmpl::include_template!("prompts/tools/inspect_sibling_branch.tmpl.md" => tool_inspect_sibling_branch);
    md_tmpl::include_template!("prompts/tools/lsp.tmpl.md" => tool_lsp);
    md_tmpl::include_template!("prompts/tools/lsp_diagnostics.tmpl.md" => tool_lsp_diagnostics);
    md_tmpl::include_template!("prompts/tools/memory_condense.tmpl.md" => tool_memory_condense);
    md_tmpl::include_template!("prompts/tools/memory_search.tmpl.md" => tool_memory_search);
    md_tmpl::include_template!("prompts/tools/multiedit.tmpl.md" => tool_multiedit);
    md_tmpl::include_template!("prompts/tools/write_file.tmpl.md" => tool_write_file);
    md_tmpl::include_template!("prompts/tasks/btw_answer.tmpl.md" => task_btw_answer);
    md_tmpl::include_template!("prompts/system/project_context.tmpl.md" => sys_project_context);
    const _: &[u8] = include_bytes!("../../../prompts/tools/schedule.tmpl.md");
}

/// Maximum byte capacity pre-allocated for a single turn's `<inbox_batch>` + `<turn_context_delta>` tail (`8 KiB`, `L72.F.3`).
pub const MAX_TURN_INBOX_BATCH_BYTES: usize = 8 * 1024;

/// Maximum number of whitespace-separated words allowed in any built-in tool description (`L81.K`).
pub const MAX_TOOL_DESCRIPTION_WORDS: usize = 110;

/// Hard upper bound on BPE tokens for any built-in tool description (`L81.K`).
pub const MAX_TOOL_DESCRIPTION_TOKENS: usize = 150;

/// Internal Rust type and runtime tokens that must never leak into model-facing tool descriptions (`L81.K`).
pub const FORBIDDEN_RUST_TYPE_JARGON: &[&str] = &[
    "Arc<",
    "Mutex<",
    "RwLock<",
    "serde_json::",
    "tokio::",
    "Vec<",
    "BTreeMap<",
    "HashMap<",
    "Option<",
    "Result<",
    "&str",
    "usize",
    "pub struct",
    "impl ",
];

/// Estimates the BPE token count of a tool description (`L81.K`).
///
/// Uses the workspace-standard conservative heuristic `max(words * 4 / 3, bytes / 4)`
/// so code identifiers and punctuation are never under-counted.
#[must_use]
pub fn estimate_tool_description_tokens(description: &str) -> usize {
    let words = description.split_whitespace().count();
    let word_based = words.saturating_mul(4).div_ceil(3);
    let byte_based = description.len().div_ceil(4);
    word_based.max(byte_based)
}

/// Renders the title generation prompt (`prompts/tasks/title.tmpl.md`).
#[must_use]
pub fn render_title_generation_prompt(
    user_message: &str,
    assistant_message: &str,
    max_words: usize,
) -> String {
    let max_words_i64 = usize_to_i64(max_words, 6);
    let safe_user = sanitize_prompt_interpolation(user_message);
    let safe_assistant = sanitize_prompt_interpolation(assistant_message);
    match raw_tool_templates::task_title::Params::builder()
        .user_message(safe_user.as_ref())
        .assistant_message(safe_assistant.as_ref())
        .max_words(max_words_i64)
        .build()
        .render()
    {
        Ok(rendered) => rendered.trim().to_owned(),
        Err(err) => {
            tracing::error!("title template rendering failed: {err}");
            String::new()
        }
    }
}

/// Truncates `s` to at most `max_len` bytes on a valid UTF-8 character boundary and trims whitespace.
#[must_use]
pub fn truncate_to_char_boundary(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        return s.trim().to_owned();
    }
    let mut boundary = 0;
    for (idx, ch) in s.char_indices() {
        if idx + ch.len_utf8() > max_len {
            break;
        }
        boundary = idx + ch.len_utf8();
    }
    s[..boundary].trim().to_owned()
}

fn strip_xml_tags_from_title(input: &str) -> String {
    let mut cleaned = input.to_owned();
    for &marker in crate::names::TITLE_ECHOED_TAG_MARKERS {
        if cleaned.contains(marker) {
            cleaned = cleaned.replace(marker, crate::names::WORD_SEPARATOR);
        }
    }
    let mut out = String::with_capacity(cleaned.len());
    let mut in_tag = false;
    for ch in cleaned.chars() {
        if ch == crate::names::CHAR_LT {
            in_tag = true;
            out.push(crate::names::CHAR_SPACE);
        } else if ch == crate::names::CHAR_GT {
            in_tag = false;
            out.push(crate::names::CHAR_SPACE);
        } else if !in_tag {
            out.push(ch);
        }
    }
    out
}

fn strip_leading_title_prefixes(input: &str) -> &str {
    let mut current = input
        .trim()
        .trim_matches(crate::names::TITLE_TRIM_CHARS)
        .trim();
    loop {
        let mut matched = false;
        for &prefix in crate::names::TITLE_PREFIX_LABELS {
            if let Some(rest) = current.get(..prefix.len())
                && rest.eq_ignore_ascii_case(prefix)
                && let Some(after_prefix) = current.get(prefix.len()..)
            {
                current = after_prefix
                    .trim()
                    .trim_matches(crate::names::TITLE_TRIM_CHARS)
                    .trim();
                matched = true;
                break;
            }
        }
        if !matched {
            break;
        }
    }
    current
}

/// Cleans and formats raw model text into a clean, concise 3–6 word title using canonical constants.
#[must_use]
pub fn sanitize_title(raw: &str) -> Option<String> {
    let mut working = raw.trim();
    if working.is_empty() {
        return None;
    }
    for &(open, close) in crate::names::TITLE_ECHOED_TAG_PAIRS {
        let has_open = working.contains(open);
        let has_close = working.contains(close);
        if has_open != has_close {
            return None;
        }
    }
    for &marker in crate::names::TITLE_ECHOED_TAG_MARKERS {
        if let Some(idx) = working.rfind(marker) {
            let after = working[idx + marker.len()..].trim();
            if !after.is_empty() {
                working = after;
            }
        }
    }

    for line in working.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if crate::names::TITLE_LEAKED_PROMPT_MARKERS
            .iter()
            .any(|marker| line.contains(marker))
        {
            continue;
        }
        let without_tags = strip_xml_tags_from_title(line);
        let without_prefix = strip_leading_title_prefixes(&without_tags);
        let cleaned = without_prefix
            .trim_matches(crate::names::TITLE_TRIM_CHARS)
            .trim_end_matches(crate::names::TITLE_TRAILING_PUNCTUATION_CHARS)
            .trim_matches(crate::names::TITLE_TRIM_CHARS)
            .trim();

        let words: Vec<&str> = cleaned.split_whitespace().collect();
        if words.is_empty() {
            continue;
        }

        let take_len = words.len().min(crate::names::MAX_TITLE_WORDS);
        let selected_words = words.get(..take_len).unwrap_or(&[]);
        let candidate = selected_words.join(crate::names::WORD_SEPARATOR);
        if candidate.is_empty() || candidate == crate::names::DEFAULT_CONVERSATION_TITLE {
            continue;
        }

        if candidate.len() > crate::names::MAX_TITLE_CHARS {
            let truncated = truncate_to_char_boundary(&candidate, crate::names::MAX_TITLE_CHARS);
            if !truncated.is_empty() {
                return Some(truncated);
            }
        } else {
            return Some(candidate);
        }
    }

    None
}

/// Builds the compact title generation prompt text from user and assistant excerpts
/// using `prompts/tasks/title.tmpl.md`.
#[must_use]
pub fn build_title_prompt(user_text: &str, asst_text: &str) -> String {
    let user_snippet = truncate_to_char_boundary(user_text, crate::names::MAX_INPUT_SNIPPET_CHARS);
    let asst_snippet = truncate_to_char_boundary(asst_text, crate::names::MAX_INPUT_SNIPPET_CHARS);
    render_title_generation_prompt(&user_snippet, &asst_snippet, crate::names::MAX_TITLE_WORDS)
}

mod descriptions;
mod interpolation;
mod tool_prompts_tail;

#[cfg(test)]
mod tests;

pub use descriptions::*;
pub use interpolation::*;
pub use tool_prompts_tail::{
    PersonaKind, PersonaTone, PersonaVerbosity, ReviewVerdict, Tone, Verbosity,
    render_btw_answer_prompt, render_command_batch_prompt, render_command_changelog_prompt,
    render_command_compact_prompt, render_command_goal_prompt, render_command_plan_prompt,
    render_command_security_review_prompt, render_command_simplify_prompt,
    render_command_verify_prompt, render_goal_judge_prompt, render_persona_autonomous_agent,
    render_persona_code_specialist, render_persona_helpful_assistant, render_persona_system_prompt,
    render_project_context_prompt, render_review_feedback_prompt, render_tool_result_cancelled,
};
