//! Submodule `tool_prompts_tail` extracted from `tool_prompts.rs` (`L113.B`).

pub(super) use super::*;

/// Persona archetype for model prompt shaping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PersonaKind {
    /// General helpful AI assistant.
    HelpfulAssistant,
    /// Systems engineering and code specialist.
    CodeSpecialist,
    /// Autonomous coding agent for direct workspace tool invocation.
    AutonomousAgent,
}

impl From<PersonaKind> for raw_tool_templates::persona_system::PersonaKind {
    fn from(kind: PersonaKind) -> Self {
        match kind {
            PersonaKind::HelpfulAssistant => Self::HelpfulAssistant,
            PersonaKind::CodeSpecialist => Self::CodeSpecialist,
            PersonaKind::AutonomousAgent => Self::AutonomousAgent,
        }
    }
}

/// Output verbosity level for system prompt generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PersonaVerbosity {
    /// Terse output with minimal explanations.
    Terse,
    /// Concise, focused answers.
    Concise,
    /// Standard balanced verbosity.
    Balanced,
    /// Comprehensive, detailed walkthroughs.
    Detailed,
}

/// Type alias for [`PersonaVerbosity`].
pub type Verbosity = PersonaVerbosity;

impl From<PersonaVerbosity> for raw_tool_templates::persona_system::Verbosity {
    fn from(v: PersonaVerbosity) -> Self {
        match v {
            PersonaVerbosity::Terse => Self::Terse,
            PersonaVerbosity::Concise => Self::Concise,
            PersonaVerbosity::Balanced => Self::Balanced,
            PersonaVerbosity::Detailed => Self::Detailed,
        }
    }
}

/// Tone modifier for system prompt generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PersonaTone {
    /// Neutral and objective tone.
    Neutral,
    /// Direct and matter-of-fact tone.
    Direct,
    /// Warm, encouraging tone.
    Friendly,
    /// Precise and technical tone.
    Technical,
    /// Formal and structured tone.
    Formal,
}

/// Type alias for [`PersonaTone`].
pub type Tone = PersonaTone;

impl From<PersonaTone> for raw_tool_templates::persona_system::Tone {
    fn from(t: PersonaTone) -> Self {
        match t {
            PersonaTone::Neutral => Self::Neutral,
            PersonaTone::Direct => Self::Direct,
            PersonaTone::Friendly => Self::Friendly,
            PersonaTone::Technical => Self::Technical,
            PersonaTone::Formal => Self::Formal,
        }
    }
}

const ERR_PERSONA_SYSTEM_RENDER_FAILED: &str = "persona_system template rendering failed";

/// Renders the helpful assistant persona prompt via [`render_persona_system_prompt`].
#[must_use]
pub fn render_persona_helpful_assistant(verbosity: PersonaVerbosity, tone: PersonaTone) -> String {
    render_persona_system_prompt(PersonaKind::HelpfulAssistant, verbosity, tone)
}

/// Renders the code specialist persona prompt via [`render_persona_system_prompt`].
#[must_use]
pub fn render_persona_code_specialist(verbosity: PersonaVerbosity, tone: PersonaTone) -> String {
    render_persona_system_prompt(PersonaKind::CodeSpecialist, verbosity, tone)
}

/// Renders the autonomous coding agent persona prompt via [`render_persona_system_prompt`].
#[must_use]
pub fn render_persona_autonomous_agent(verbosity: PersonaVerbosity, tone: PersonaTone) -> String {
    render_persona_system_prompt(PersonaKind::AutonomousAgent, verbosity, tone)
}

/// Review verdict accepted by [`render_review_feedback_prompt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReviewVerdict {
    /// Approve changes.
    Approve,
    /// Request changes.
    RequestChanges,
    /// Comment only.
    CommentOnly,
}

impl From<ReviewVerdict> for raw_tool_templates::task_review_feedback::ParamsVerdict {
    fn from(verdict: ReviewVerdict) -> Self {
        match verdict {
            ReviewVerdict::Approve => Self::Approve,
            ReviewVerdict::RequestChanges => Self::RequestChanges,
            ReviewVerdict::CommentOnly => Self::CommentOnly,
        }
    }
}

/// Renders the unified persona system prompt (`prompts/personas/persona_system.tmpl.md`).
#[must_use]
pub fn render_persona_system_prompt(
    persona: PersonaKind,
    verbosity: PersonaVerbosity,
    tone: PersonaTone,
) -> String {
    match raw_tool_templates::persona_system::Params::builder()
        .persona(persona.into())
        .verbosity(verbosity.into())
        .tone(tone.into())
        .build()
        .render()
    {
        Ok(rendered) => rendered.trim().to_owned(),
        Err(err) => {
            tracing::error!(error = %err, "{ERR_PERSONA_SYSTEM_RENDER_FAILED}");
            String::new()
        }
    }
}

/// Renders the structured review feedback prompt (`prompts/tasks/review_feedback.tmpl.md`).
///
/// `diff_text` is untrusted input, so it is passed through
/// [`sanitize_prompt_interpolation`] and cannot close the `<diff>` block.
#[must_use]
pub fn render_review_feedback_prompt(diff_text: &str, verdict: ReviewVerdict) -> String {
    let safe_diff = sanitize_prompt_interpolation(diff_text);
    match raw_tool_templates::task_review_feedback::Params::builder()
        .diff_text(safe_diff.as_ref())
        .verdict(verdict.into())
        .build()
        .render()
    {
        Ok(rendered) => rendered.trim().to_owned(),
        Err(err) => {
            tracing::error!("review_feedback template rendering failed: {err}");
            String::new()
        }
    }
}

/// Renders the `/btw` ephemeral side-question prompt (`prompts/tasks/btw_answer.tmpl.md`).
#[must_use]
pub fn render_btw_answer_prompt(question: &str) -> String {
    let safe_question = sanitize_prompt_interpolation(question);
    match raw_tool_templates::task_btw_answer::Params::builder()
        .question(safe_question.as_ref())
        .build()
        .render()
    {
        Ok(rendered) => rendered.trim().to_owned(),
        Err(err) => {
            tracing::error!("task_btw_answer template rendering failed: {err}");
            String::new()
        }
    }
}

/// Renders the `<project_context>` system block (`prompts/system/project_context.tmpl.md`, `L73.A.1`).
#[must_use]
pub fn render_project_context_prompt(cwd: &str, _pwd: &str) -> String {
    let safe_cwd = sanitize_prompt_interpolation(cwd);
    match raw_tool_templates::sys_project_context::Params::builder()
        .cwd(safe_cwd.as_ref())
        .build()
        .render()
    {
        Ok(rendered) => rendered.trim().to_owned(),
        Err(err) => {
            tracing::error!("sys_project_context template rendering failed: {err}");
            String::new()
        }
    }
}

/// Renders the cancelled tool observation prompt (`prompts/tools/tool_result_cancelled.tmpl.md`, `L75.B.2`, `L113.E.1`).
#[must_use]
pub fn render_tool_result_cancelled(
    tool_name: &str,
    actor: &str,
    elapsed_ms: u64,
    partial_output: &str,
) -> String {
    let safe_tool = sanitize_prompt_interpolation(tool_name);
    let safe_actor = sanitize_prompt_interpolation(actor);
    let safe_partial = sanitize_prompt_interpolation(partial_output);
    let normalized_actor: String = safe_actor
        .chars()
        .filter(|&c| c != crate::names::CHAR_UNDERSCORE)
        .collect();
    let canonical_actor = match normalized_actor.to_ascii_lowercase().as_str() {
        "parent" => "ParentCancel",
        _ => normalized_actor.as_str(),
    };
    let parsed_actor = match <raw_tool_templates::tool_result_cancelled::CancelActor as std::str::FromStr>::from_str(
        canonical_actor,
    ) {
        Ok(a) => a,
        Err(err) => {
            tracing::error!("tool_result_cancelled invalid actor '{safe_actor}': {err}");
            return String::new();
        }
    };
    let actor_enum = match parsed_actor {
        raw_tool_templates::tool_result_cancelled::CancelActor::User => {
            raw_tool_templates::tool_result_cancelled::ParamsActor::User
        }
        raw_tool_templates::tool_result_cancelled::CancelActor::Timeout => {
            raw_tool_templates::tool_result_cancelled::ParamsActor::Timeout
        }
        raw_tool_templates::tool_result_cancelled::CancelActor::ParentCancel => {
            raw_tool_templates::tool_result_cancelled::ParamsActor::ParentCancel
        }
    };
    let elapsed_i64 = i64::try_from(elapsed_ms).unwrap_or_else(|err| {
        tracing::debug!(error = %err, elapsed_ms, "Clamping elapsed_ms to i64::MAX");
        i64::MAX
    });
    match raw_tool_templates::tool_result_cancelled::Params::builder()
        .tool_name(safe_tool.as_ref())
        .actor(actor_enum)
        .elapsed_ms(elapsed_i64)
        .partial_output(safe_partial.as_ref())
        .build()
        .render()
    {
        Ok(rendered) => rendered.trim().to_owned(),
        Err(err) => {
            tracing::error!("tool_result_cancelled template rendering failed: {err}");
            String::new()
        }
    }
}

/// Renders the goal judge evaluation prompt (`prompts/hooks/goal_judge.tmpl.md`).
#[must_use]
pub fn render_goal_judge_prompt(statement: &str, transcript: &str) -> String {
    let safe_stmt = sanitize_prompt_interpolation(statement);
    let safe_tx = sanitize_prompt_interpolation(transcript);
    match raw_tool_templates::hook_goal_judge::Params::builder()
        .statement(safe_stmt.as_ref())
        .transcript(safe_tx.as_ref())
        .build()
        .render()
    {
        Ok(rendered) => rendered.trim().to_owned(),
        Err(err) => {
            tracing::error!("goal_judge template rendering failed: {err}");
            String::new()
        }
    }
}

/// Renders the `/goal` command prompt (`prompts/commands/goal.tmpl.md`).
#[must_use]
pub fn render_command_goal_prompt(objective: &str) -> String {
    let safe_obj = sanitize_prompt_interpolation(objective);
    match raw_tool_templates::cmd_goal::Params::builder()
        .objective(safe_obj.as_ref())
        .build()
        .render()
    {
        Ok(rendered) => rendered.trim().to_owned(),
        Err(err) => {
            tracing::error!("cmd_goal template rendering failed: {err}");
            String::new()
        }
    }
}

/// Renders the `/plan` command prompt (`prompts/commands/plan.tmpl.md`).
#[must_use]
pub fn render_command_plan_prompt(task: &str) -> String {
    let safe_task = sanitize_prompt_interpolation(task);
    match raw_tool_templates::cmd_plan::Params::builder()
        .task(safe_task.as_ref())
        .build()
        .render()
    {
        Ok(rendered) => rendered.trim().to_owned(),
        Err(err) => {
            tracing::error!("cmd_plan template rendering failed: {err}");
            String::new()
        }
    }
}

/// Renders the `/changelog` command prompt (`prompts/commands/changelog.tmpl.md`).
#[must_use]
pub fn render_command_changelog_prompt(since: &str) -> String {
    let safe_since = sanitize_prompt_interpolation(since);
    match raw_tool_templates::cmd_changelog::Params::builder()
        .since(safe_since.as_ref())
        .build()
        .render()
    {
        Ok(rendered) => rendered.trim().to_owned(),
        Err(err) => {
            tracing::error!("cmd_changelog template rendering failed: {err}");
            String::new()
        }
    }
}

/// Renders the `/compact` command prompt (`prompts/commands/compact.tmpl.md`).
#[must_use]
pub fn render_command_compact_prompt(max_tokens: usize) -> String {
    let max_tok_i64 = usize_to_i64(max_tokens, 512);
    match raw_tool_templates::cmd_compact::Params::builder()
        .max_tokens(max_tok_i64)
        .build()
        .render()
    {
        Ok(rendered) => rendered.trim().to_owned(),
        Err(err) => {
            tracing::error!("cmd_compact template rendering failed: {err}");
            String::new()
        }
    }
}

/// Renders the `/security-review` command prompt (`prompts/commands/security_review.tmpl.md`, `L78.E.1`).
#[must_use]
pub fn render_command_security_review_prompt(base_ref: &str, diff_text: &str) -> String {
    let safe_base = sanitize_prompt_interpolation(base_ref);
    let safe_diff = sanitize_prompt_interpolation(diff_text);
    match raw_tool_templates::cmd_security_review::Params::builder()
        .base_ref(safe_base.as_ref())
        .diff_text(safe_diff.as_ref())
        .build()
        .render()
    {
        Ok(rendered) => rendered.trim().to_owned(),
        Err(err) => {
            tracing::error!("cmd_security_review template rendering failed: {err}");
            String::new()
        }
    }
}

fn canonical_auditor_role_token(raw: &str) -> String {
    let stripped: String = raw
        .chars()
        .filter(|&c| c != crate::names::CHAR_UNDERSCORE)
        .collect();
    match stripped.to_ascii_lowercase().as_str() {
        "reuseauditor" => "ReuseAndRedundancy".to_owned(),
        "controlflowsimplifier" => "ControlFlowAndClarity".to_owned(),
        "hotpathefficiencyauditor" => "HotPathAllocations".to_owned(),
        "typehygieneauditor" => "StrongTypeHygiene".to_owned(),
        _ => stripped,
    }
}

/// Renders the `/simplify` command prompt (`prompts/commands/simplify.tmpl.md`, `L78.E.2`, `L113.E.1`).
#[must_use]
pub fn render_command_simplify_prompt(
    auditor_role: &str,
    target_scope: &str,
    diff_or_source: &str,
) -> String {
    let safe_role = sanitize_prompt_interpolation(auditor_role);
    let safe_target = sanitize_prompt_interpolation(target_scope);
    let safe_diff = sanitize_prompt_interpolation(diff_or_source);
    let normalized_role = canonical_auditor_role_token(safe_role.as_ref());
    let parsed_role =
        match <raw_tool_templates::cmd_simplify::AuditorRole as std::str::FromStr>::from_str(
            &normalized_role,
        ) {
            Ok(role) => role,
            Err(err) => {
                tracing::error!("cmd_simplify invalid auditor_role '{safe_role}': {err}");
                return String::new();
            }
        };
    let role_enum = match parsed_role {
        raw_tool_templates::cmd_simplify::AuditorRole::ReuseAndRedundancy => {
            raw_tool_templates::cmd_simplify::ParamsAuditorRole::ReuseAndRedundancy
        }
        raw_tool_templates::cmd_simplify::AuditorRole::ControlFlowAndClarity => {
            raw_tool_templates::cmd_simplify::ParamsAuditorRole::ControlFlowAndClarity
        }
        raw_tool_templates::cmd_simplify::AuditorRole::HotPathAllocations => {
            raw_tool_templates::cmd_simplify::ParamsAuditorRole::HotPathAllocations
        }
        raw_tool_templates::cmd_simplify::AuditorRole::StrongTypeHygiene => {
            raw_tool_templates::cmd_simplify::ParamsAuditorRole::StrongTypeHygiene
        }
    };
    match raw_tool_templates::cmd_simplify::Params::builder()
        .auditor_role(role_enum)
        .target_scope(safe_target.as_ref())
        .diff_or_source(safe_diff.as_ref())
        .build()
        .render()
    {
        Ok(rendered) => rendered.trim().to_owned(),
        Err(err) => {
            tracing::error!("cmd_simplify template rendering failed: {err}");
            String::new()
        }
    }
}

/// Renders the `/verify` command prompt (`prompts/commands/verify.tmpl.md`, `L78.E.3`).
#[must_use]
pub fn render_command_verify_prompt(
    recipe_target: &str,
    build_cmd: &str,
    launch_cmd: &str,
    probe_spec: &str,
) -> String {
    let safe_target = sanitize_prompt_interpolation(recipe_target);
    let safe_build = sanitize_prompt_interpolation(build_cmd);
    let safe_launch = sanitize_prompt_interpolation(launch_cmd);
    let safe_probe = sanitize_prompt_interpolation(probe_spec);
    match raw_tool_templates::cmd_verify::Params::builder()
        .recipe_target(safe_target.as_ref())
        .build_cmd(safe_build.as_ref())
        .launch_cmd(safe_launch.as_ref())
        .probe_spec(safe_probe.as_ref())
        .build()
        .render()
    {
        Ok(rendered) => rendered.trim().to_owned(),
        Err(err) => {
            tracing::error!("cmd_verify template rendering failed: {err}");
            String::new()
        }
    }
}

/// Renders the `/batch` command prompt (`prompts/commands/batch.tmpl.md`, `L78.E.3`).
#[must_use]
pub fn render_command_batch_prompt(
    instruction: &str,
    max_units: usize,
    max_concurrent: usize,
) -> String {
    let safe_instr = sanitize_prompt_interpolation(instruction);
    let max_u = usize_to_i64(max_units, 16);
    let max_c = usize_to_i64(max_concurrent, 4);
    match raw_tool_templates::cmd_batch::Params::builder()
        .instruction(safe_instr.as_ref())
        .max_units(max_u)
        .max_concurrent(max_c)
        .build()
        .render()
    {
        Ok(rendered) => rendered.trim().to_owned(),
        Err(err) => {
            tracing::error!("cmd_batch template rendering failed: {err}");
            String::new()
        }
    }
}
