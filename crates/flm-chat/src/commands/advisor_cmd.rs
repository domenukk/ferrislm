#![forbid(unsafe_code)]
//! Dual-model worker + higher-tier advisor slash commands (`/advisor`) and spend accounting (`L78.B.1`).

use std::sync::Arc;

use flm_agent::{AdvisorCommand, ConsultAdvisorArgs, Role, TOOL_NAME_CONSULT_ADVISOR, ToolName};

use crate::{
    app::ChatApp,
    error::ChatError,
    presets::Preset,
    run::{ModelRef, RunSpend},
    slash_commands::SlashCommandOutcome,
    types::ConversationId,
};

impl ChatApp {
    /// Computes the itemized worker vs. higher-tier advisor token spend (`RunSpend`) for `conv_id` (`L78.B.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the conversation cannot be fetched.
    pub async fn advisor_spend(&self, conv_id: &ConversationId) -> Result<RunSpend, ChatError> {
        let conv = self.get_conversation(conv_id).await?;
        let msgs = conv.active_messages();
        let mut worker_prompt_chars = 0_usize;
        let mut worker_completion_chars = 0_usize;
        for m in &msgs {
            let chars: usize = m
                .content
                .iter()
                .map(|p| match p {
                    flm_agent::ContentPart::Text(t) | flm_agent::ContentPart::Reasoning(t) => {
                        t.len()
                    }
                    _ => 0,
                })
                .sum();
            match m.role {
                Role::User | Role::System | Role::Tool => {
                    worker_prompt_chars = worker_prompt_chars.saturating_add(chars);
                }
                Role::Assistant => {
                    worker_completion_chars = worker_completion_chars.saturating_add(chars);
                }
            }
        }
        let est_prompt = match u32::try_from(worker_prompt_chars.div_ceil(4)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        };
        let est_completion = match u32::try_from(worker_completion_chars.div_ceil(4)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        };
        let stat_prompt = match u32::try_from(conv.stats.total_prompt_tokens).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        };
        let stat_completion = match u32::try_from(conv.stats.total_completion_tokens).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        };
        let worker_prompt_tokens = stat_prompt.max(est_prompt);
        let worker_completion_tokens = stat_completion.max(est_completion);

        let tracker = &self.inner.execution_context.advisor_tracker;
        Ok(RunSpend {
            worker_prompt_tokens,
            worker_completion_tokens,
            advisor_tokens: tracker.total_advisor_tokens(),
            advisor_consultations: tracker.total_consultations(),
        })
    }

    async fn handle_advisor_set_model(
        &self,
        conv_id: &ConversationId,
        model: String,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let (_resolved_id, _verified_backend) =
            self.inner
                .resolve_strict_advisor_backend(&model)
                .map_err(|reason| ChatError::InvalidArgument { reason })?;
        let tracker = &self.inner.execution_context.advisor_tracker;
        let model_ref = ModelRef::new("router", &model);
        let conv = self.get_conversation(conv_id).await?;
        {
            let mut guard = self.inner.presets.write().await;
            let mut preset = guard
                .get(&conv.preset)
                .cloned()
                .unwrap_or_else(Preset::default_assistant);
            preset.advisor_model = Some(model_ref);
            let tool_name = ToolName::new(TOOL_NAME_CONSULT_ADVISOR);
            if !preset.enabled_tools.contains(&tool_name) {
                preset.enabled_tools.push(tool_name);
            }
            guard.register(preset);
        }
        tracker.set_advisor_model(Some(model.clone()));
        let advisor_spec = {
            let mut reg = (*self.inner.tools()).clone();
            reg.set_tool_enabled(TOOL_NAME_CONSULT_ADVISOR, true);
            let spec = reg
                .specs_slice()
                .iter()
                .find(|s| s.name.as_str() == TOOL_NAME_CONSULT_ADVISOR)
                .cloned();
            let mut guard = self
                .inner
                .tools
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *guard = Arc::new(reg);
            spec
        };
        if let Some(spec) = advisor_spec {
            let next_turn = conv
                .active_messages()
                .iter()
                .filter(|m| m.role == Role::User)
                .count()
                .saturating_add(1);
            crate::turn_prompt::enable_conversation_tool(self, conv_id, spec, next_turn);
        }
        self.save_conversation(conv_id, conv).await?;
        let summary = format!(
            "Advisor model set to **`{model}`** (`consult_advisor` enabled, read-only `CapabilitySet::EMPTY`)."
        );
        Ok(SlashCommandOutcome::AdvisorConfigured {
            advisor_model: Some(model),
            summary,
        })
    }

    async fn handle_advisor_off(
        &self,
        conv_id: &ConversationId,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let tracker = &self.inner.execution_context.advisor_tracker;
        let conv = self.get_conversation(conv_id).await?;
        {
            let mut guard = self.inner.presets.write().await;
            let mut preset = guard
                .get(&conv.preset)
                .cloned()
                .unwrap_or_else(Preset::default_assistant);
            preset.advisor_model = None;
            preset
                .enabled_tools
                .retain(|t| t.as_str() != TOOL_NAME_CONSULT_ADVISOR);
            guard.register(preset);
        }
        tracker.set_advisor_model(None);
        {
            let mut reg = (*self.inner.tools()).clone();
            reg.set_tool_enabled(TOOL_NAME_CONSULT_ADVISOR, false);
            let mut guard = self
                .inner
                .tools
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *guard = Arc::new(reg);
        }
        Ok(SlashCommandOutcome::AdvisorConfigured {
            advisor_model: None,
            summary: "Advisor model **disabled** (`consult_advisor` unregistered).".to_owned(),
        })
    }

    /// Executes `/advisor [model|off|ask|status]` on `conv_id` (`L78.B.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if updating the preset or invoking the advisor model fails.
    pub async fn execute_advisor_command(
        &self,
        conv_id: &ConversationId,
        cmd: AdvisorCommand,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let tracker = &self.inner.execution_context.advisor_tracker;
        if tracker.backend_resolver().is_none() {
            self.inner.install_advisor_backend_resolver();
        }

        match cmd {
            AdvisorCommand::SetModel { model } => {
                self.handle_advisor_set_model(conv_id, model).await
            }
            AdvisorCommand::Off => self.handle_advisor_off(conv_id).await,
            AdvisorCommand::Ask { question } => {
                if tracker.advisor_model().is_none() {
                    let conv = self.get_conversation(conv_id).await?;
                    let guard = self.inner.presets.read().await;
                    if let Some(preset) = guard.get(&conv.preset)
                        && let Some(ref mr) = preset.advisor_model
                    {
                        tracker.set_advisor_model(Some(mr.model.clone()));
                    }
                }
                let outcome = tracker
                    .consult_one_shot(&ConsultAdvisorArgs {
                        question,
                        relevant_excerpts: Vec::new(),
                        candidate_approaches: Vec::new(),
                        ..Default::default()
                    })
                    .await
                    .map_err(|err| ChatError::Internal {
                        details: format!("advisor consultation failed: {err}"),
                    })?;

                Ok(SlashCommandOutcome::AdvisorCritique {
                    advisor_model: outcome.advisor_model,
                    guidance: outcome.guidance,
                    advisor_tokens: outcome.total_advisor_tokens,
                })
            }
            AdvisorCommand::Status => {
                let conv = self.get_conversation(conv_id).await?;
                let preset_advisor = {
                    let guard = self.inner.presets.read().await;
                    guard
                        .get(&conv.preset)
                        .and_then(|p| p.advisor_model.as_ref().map(|m| m.model.clone()))
                };
                let model = tracker.advisor_model().or(preset_advisor);
                let spend = self.advisor_spend(conv_id).await?;
                let summary = format!(
                    "### Advisor Status\n\
                     - **Configured Advisor Model**: `{}`\n\
                     - **Consultations Used**: {} ({} in current turn)\n\
                     - **Advisor Token Spend**: {} tokens\n\
                     - **Worker Token Spend**: {} tokens",
                    model.as_deref().unwrap_or("off"),
                    spend.advisor_consultations,
                    tracker.consultations_in_turn(),
                    spend.advisor_tokens,
                    spend.worker_total_tokens(),
                );
                Ok(SlashCommandOutcome::AdvisorConfigured {
                    advisor_model: model,
                    summary,
                })
            }
        }
    }
}
