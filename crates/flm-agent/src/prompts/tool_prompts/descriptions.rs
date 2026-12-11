//! Compile-time validated `md-tmpl` description renderers for built-in agent tools (`prompts/tools/*.tmpl.md`).

use super::raw_tool_templates;

pub(super) fn usize_to_i64(val: usize, fallback: i64) -> i64 {
    match i64::try_from(val) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, val, "Template numeric parameter overflowed i64; using fallback");
            fallback
        }
    }
}

macro_rules! define_tool_prompt_renderer {
    ($(($fn_name:ident, $raw_mod:ident, $label:literal)),* $(,)?) => {
        $(
            /// Renders the compile-time validated description template for the specified tool.
            #[must_use]
            pub fn $fn_name() -> String {
                match raw_tool_templates::$raw_mod::Params::builder()
                    .build()
                    .render()
                {
                    Ok(rendered) => rendered.trim().to_owned(),
                    Err(err) => {
                        tracing::error!(concat!($label, " template rendering failed: {}"), err);
                        String::new()
                    }
                }
            }
        )*
    };
}

define_tool_prompt_renderer!(
    (
        render_tool_apply_patch_description,
        tool_apply_patch,
        "apply_patch"
    ),
    (
        render_subagent_termination_reminder_prompt,
        hook_subagent_termination_reminder,
        "subagent_termination_reminder"
    ),
    (
        render_tool_ask_question_description,
        tool_ask_question,
        "ask_question"
    ),
    (render_tool_batch_description, tool_batch, "batch"),
    (render_tool_battery_description, tool_battery, "battery"),
    (
        render_tool_bookmark_add_description,
        tool_bookmark_add,
        "bookmark_add"
    ),
    (
        render_tool_bookmark_list_description,
        tool_bookmark_list,
        "bookmark_list"
    ),
    (
        render_tool_bookmark_remove_description,
        tool_bookmark_remove,
        "bookmark_remove"
    ),
    (
        render_tool_calculator_description,
        tool_calculator,
        "calculator"
    ),
    (render_tool_clock_description, tool_clock, "clock"),
    (
        render_tool_discover_tools_description,
        tool_discover_tools,
        "discover_tools"
    ),
    (
        render_tool_find_files_description,
        tool_find_files,
        "find_files"
    ),
    (render_tool_glob_description, tool_glob, "glob"),
    (render_tool_grep_description, tool_grep, "grep"),
    (
        render_tool_read_file_description,
        tool_read_file,
        "read_file"
    ),
    (render_tool_fs_stat_description, tool_fs_stat, "fs_stat"),
    (render_tool_fs_copy_description, tool_fs_copy, "fs_copy"),
    (
        render_tool_fs_delete_description,
        tool_fs_delete,
        "fs_delete"
    ),
    (render_tool_fs_move_description, tool_fs_move, "fs_move"),
    (
        render_tool_vcs_status_description,
        tool_vcs_status,
        "vcs_status"
    ),
    (render_tool_vcs_diff_description, tool_vcs_diff, "vcs_diff"),
    (render_tool_vcs_log_description, tool_vcs_log, "vcs_log"),
    (
        render_tool_vcs_blame_description,
        tool_vcs_blame,
        "vcs_blame"
    ),
    (
        render_tool_vcs_restore_description,
        tool_vcs_restore,
        "vcs_restore"
    ),
    (
        render_tool_vcs_clone_description,
        tool_vcs_clone,
        "vcs_clone"
    ),
    (
        render_tool_storage_recovery_description,
        tool_storage_recovery,
        "storage_recovery"
    ),
    (
        render_tool_android_intent_description,
        tool_android_intent,
        "android_intent"
    ),
    (
        render_tool_android_broadcast_subscribe_description,
        tool_android_broadcast_subscribe,
        "android_broadcast_subscribe"
    ),
    (
        render_tool_ios_shortcut_description,
        tool_ios_shortcut,
        "ios_shortcut"
    ),
    (
        render_tool_ios_live_activity_description,
        tool_ios_live_activity,
        "ios_live_activity"
    ),
    (
        render_tool_ai_intent_reply_description,
        tool_ai_intent_reply,
        "ai_intent_reply"
    ),
    (
        render_tool_mobile_events_poll_description,
        tool_mobile_events_poll,
        "mobile_events_poll"
    ),
    (
        render_tool_config_get_description,
        tool_config_get,
        "config_get"
    ),
    (
        render_tool_config_set_description,
        tool_config_set,
        "config_set"
    ),
    (
        render_tool_consult_advisor_description,
        tool_consult_advisor,
        "consult_advisor"
    ),
    (
        render_tool_conversation_search_description,
        tool_conversation_search,
        "conversation_search"
    ),
    (
        render_tool_device_info_description,
        tool_device_info,
        "device_info"
    ),
    (
        render_tool_device_status_description,
        tool_device_status,
        "device_status"
    ),
    (
        render_tool_edit_file_description,
        tool_edit_file,
        "edit_file"
    ),
    (
        render_tool_file_read_description,
        tool_file_read,
        "file_read"
    ),
    (
        render_tool_file_write_description,
        tool_file_write,
        "file_write"
    ),
    (
        render_tool_http_fetch_description,
        tool_http_fetch,
        "http_fetch"
    ),
    (
        render_tool_hub_search_models_description,
        tool_hub_search_models,
        "hub_search_models"
    ),
    (
        render_tool_propose_model_download_description,
        tool_propose_model_download,
        "propose_model_download"
    ),
    (
        render_tool_http_request_description,
        tool_http_request,
        "http_request"
    ),
    (render_tool_list_dir_description, tool_list_dir, "list_dir"),
    (
        render_tool_grep_trajectories_description,
        tool_grep_trajectories,
        "grep_trajectories"
    ),
    (
        render_tool_list_models_description,
        tool_list_models,
        "list_models"
    ),
    (
        render_tool_list_trajectories_description,
        tool_list_trajectories,
        "list_trajectories"
    ),
    (
        render_tool_read_trajectory_slice_description,
        tool_read_trajectory_slice,
        "read_trajectory_slice"
    ),
    (
        render_tool_runtime_status_description,
        tool_runtime_status,
        "runtime_status"
    ),
    (
        render_tool_trajectory_search_description,
        tool_trajectory_search,
        "trajectory_search"
    ),
    (
        render_tool_media_ocr_description,
        tool_media_ocr,
        "media_ocr"
    ),
    (
        render_tool_memory_get_description,
        tool_memory_get,
        "memory_get"
    ),
    (
        render_tool_memory_put_description,
        tool_memory_put,
        "memory_put"
    ),
    (
        render_tool_notify_user_description,
        tool_notify_user,
        "notify_user"
    ),
    (render_tool_random_description, tool_random, "random"),
    (
        render_tool_read_observation_description,
        tool_read_observation,
        "read_observation"
    ),
    (
        render_tool_read_skill_description,
        tool_read_skill,
        "read_skill"
    ),
    (
        render_tool_report_to_parent_description,
        tool_report_to_parent,
        "report_to_parent"
    ),
    (render_tool_shell_description, tool_shell, "shell"),
    (render_tool_schedule_description, tool_schedule, "schedule"),
    (
        render_tool_search_files_description,
        tool_search_files,
        "search_files"
    ),
    (
        render_tool_spawn_subagent_description,
        tool_spawn_subagent,
        "spawn_subagent"
    ),
    (
        render_tool_terminal_read_description,
        tool_terminal_read,
        "terminal_read"
    ),
    (
        render_tool_terminal_exec_description,
        tool_terminal_exec,
        "terminal_exec"
    ),
    (
        render_tool_terminal_send_input_description,
        tool_terminal_send_input,
        "terminal_send_input"
    ),
    (
        render_tool_web_fetch_description,
        tool_web_fetch,
        "web_fetch"
    ),
    (
        render_tool_web_search_description,
        tool_web_search,
        "web_search"
    ),
    (
        render_tool_webview_inspect_description,
        tool_webview_inspect,
        "webview_inspect"
    ),
    (
        render_tool_wikipedia_description,
        tool_wikipedia,
        "wikipedia"
    ),
    (
        render_tool_calendar_query_description,
        tool_calendar_query,
        "calendar_query"
    ),
    (
        render_tool_calendar_create_description,
        tool_calendar_create,
        "calendar_create"
    ),
    (
        render_tool_contacts_create_description,
        tool_contacts_create,
        "contacts_create"
    ),
    (
        render_tool_contacts_search_description,
        tool_contacts_search,
        "contacts_search"
    ),
    (
        render_tool_device_location_description,
        tool_device_location,
        "device_location"
    ),
    (
        render_tool_external_intent_description,
        tool_external_intent,
        "external_intent"
    ),
    (
        render_tool_health_summary_description,
        tool_health_summary,
        "health_summary"
    ),
    (
        render_tool_plan_enter_description,
        tool_plan_enter,
        "plan_enter"
    ),
    (
        render_tool_plan_exit_description,
        tool_plan_exit,
        "plan_exit"
    ),
    (
        render_tool_todowrite_description,
        tool_todowrite,
        "todowrite"
    ),
    (render_tool_todoread_description, tool_todoread, "todoread"),
    (
        render_tool_send_message_description,
        tool_send_message,
        "send_message"
    ),
    (
        render_tool_list_agents_description,
        tool_list_agents,
        "list_agents"
    ),
    (
        render_tool_codesearch_description,
        tool_codesearch,
        "codesearch"
    ),
    (
        render_tool_inspect_sibling_branch_description,
        tool_inspect_sibling_branch,
        "inspect_sibling_branch"
    ),
    (render_tool_lsp_description, tool_lsp, "lsp"),
    (
        render_tool_lsp_diagnostics_description,
        tool_lsp_diagnostics,
        "lsp_diagnostics"
    ),
    (
        render_tool_memory_condense_description,
        tool_memory_condense,
        "memory_condense"
    ),
    (
        render_tool_memory_search_description,
        tool_memory_search,
        "memory_search"
    ),
    (
        render_tool_multiedit_description,
        tool_multiedit,
        "multiedit"
    ),
    (
        render_tool_write_file_description,
        tool_write_file,
        "write_file"
    ),
);

/// Renders the compile-time validated description for `manage_tasks` (`L72.A.5`).
///
/// Generates the action list from [`crate::tools::schedule::manage::ManageTasksRequest::ACTION_NAMES`].
#[must_use]
pub fn render_tool_manage_tasks_description() -> String {
    let actions: Vec<String> = crate::tools::schedule::manage::ManageTasksRequest::ACTION_NAMES
        .iter()
        .map(|name| format!("\"{name}\""))
        .collect();
    match raw_tool_templates::tool_manage_tasks::Params::builder()
        .operations(actions)
        .build()
        .render()
    {
        Ok(rendered) => rendered.trim().to_owned(),
        Err(err) => {
            tracing::error!("manage_tasks template rendering failed: {err}");
            String::new()
        }
    }
}

const MAX_INLINE_EXPOSED_PYTHON_TOOLS: usize = 4;
const MAX_PYTHON_TOOL_DESC_BYTES: usize = 580;

/// Renders the compile-time validated description for the sandboxed `python` tool
/// (`prompts/tools/python.tmpl.md`).
#[must_use]
pub fn render_tool_python_description(
    exposed_tools: &[String],
    max_memory_mb: usize,
    max_suspensions: usize,
) -> String {
    let mem_i64 = usize_to_i64(max_memory_mb, 64);
    let susp_i64 = usize_to_i64(max_suspensions, 64);
    match raw_tool_templates::tool_python::Params::builder()
        .max_memory_mb(mem_i64)
        .max_suspensions(susp_i64)
        .build()
        .render()
    {
        Ok(rendered) => {
            let base = rendered.trim().to_owned();
            let Some(first_tool) = exposed_tools.first() else {
                return base;
            };
            let full = format!("{base} Tools: {}.", exposed_tools.join(", "));
            if exposed_tools.len() <= MAX_INLINE_EXPOSED_PYTHON_TOOLS
                && full.len() <= MAX_PYTHON_TOOL_DESC_BYTES
            {
                return full;
            }
            let mut count = exposed_tools.len().min(MAX_INLINE_EXPOSED_PYTHON_TOOLS);
            while count > 1 {
                if let Some(shown) = exposed_tools.get(..count) {
                    let remaining = exposed_tools.len() - count;
                    let candidate =
                        format!("{base} Tools: {} (+{remaining} more).", shown.join(", "));
                    if candidate.len() <= MAX_PYTHON_TOOL_DESC_BYTES {
                        return candidate;
                    }
                }
                count -= 1;
            }
            let remaining = exposed_tools.len().saturating_sub(1);
            if remaining == 0 {
                format!("{base} Tools: {first_tool}.")
            } else {
                format!("{base} Tools: {first_tool} (+{remaining} more).")
            }
        }
        Err(err) => {
            tracing::error!("python tool template rendering failed: {err}");
            String::new()
        }
    }
}
