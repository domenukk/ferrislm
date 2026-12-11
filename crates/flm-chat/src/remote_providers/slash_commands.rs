#![forbid(unsafe_code)]
//! Live `/provider` and `/backend` slash command handlers for [`crate::app::ChatApp`].

use super::{
    ANTHROPIC_MESSAGES_URL, GEMINI_V1BETA_BASE_URL, OPENAI_CHAT_COMPLETIONS_URL,
    OPENROUTER_CHAT_COMPLETIONS_URL,
};

fn require_slash_provider_model(
    parts: &[&str],
    index: usize,
    usage: &str,
) -> Result<String, String> {
    parts
        .get(index)
        .copied()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .ok_or_else(|| format!("Missing explicit `<model_id>`. Usage: `{usage}`"))
}

fn build_slash_provider_config(
    sub: &str,
    parts: &[&str],
) -> Result<(flm_config::RemoteBackendConfig, String), String> {
    match flm_config::RemoteProviderKind::parse_token(sub) {
        flm_config::RemoteProviderKind::Gemini | flm_config::RemoteProviderKind::GeminiOpenAi => {
            let api_key = parts.get(2).map(|s| (*s).to_owned());
            let model =
                require_slash_provider_model(parts, 3, "/provider gemini <API_KEY> <model_id>")?;
            Ok((
                flm_config::RemoteBackendConfig {
                    id: "gemini".to_owned(),
                    provider: Some("gemini".to_owned()),
                    endpoint: GEMINI_V1BETA_BASE_URL.to_owned(),
                    api_key_ref: Some(flm_config::SecretRef::env("GEMINI_API_KEY")),
                    api_key,
                    default_model: Some(model.clone()),
                    models: vec![model.clone()],
                    max_concurrent_runs: None,
                },
                format!("Google Gemini API (`{model}`)"),
            ))
        }
        flm_config::RemoteProviderKind::OpenAi => {
            let api_key = parts.get(2).map(|s| (*s).to_owned());
            let model =
                require_slash_provider_model(parts, 3, "/provider openai <API_KEY> <model_id>")?;
            Ok((
                flm_config::RemoteBackendConfig {
                    id: "openai".to_owned(),
                    provider: Some("openai".to_owned()),
                    endpoint: OPENAI_CHAT_COMPLETIONS_URL.to_owned(),
                    api_key_ref: Some(flm_config::SecretRef::env("OPENAI_API_KEY")),
                    api_key,
                    default_model: Some(model.clone()),
                    models: vec![model.clone()],
                    max_concurrent_runs: None,
                },
                format!("OpenAI API (`{model}`)"),
            ))
        }
        flm_config::RemoteProviderKind::OpenRouter => {
            let api_key = parts.get(2).map(|s| (*s).to_owned());
            let model = require_slash_provider_model(
                parts,
                3,
                "/provider openrouter <API_KEY> <model_id>",
            )?;
            Ok((
                flm_config::RemoteBackendConfig {
                    id: "openrouter".to_owned(),
                    provider: Some("openrouter".to_owned()),
                    endpoint: OPENROUTER_CHAT_COMPLETIONS_URL.to_owned(),
                    api_key_ref: Some(flm_config::SecretRef::env("OPENROUTER_API_KEY")),
                    api_key,
                    default_model: Some(model.clone()),
                    models: vec![model.clone()],
                    max_concurrent_runs: None,
                },
                format!("OpenRouter API (`{model}`)"),
            ))
        }
        flm_config::RemoteProviderKind::Anthropic => {
            let api_key = parts.get(2).map(|s| (*s).to_owned());
            let model =
                require_slash_provider_model(parts, 3, "/provider anthropic <API_KEY> <model_id>")?;
            Ok((
                flm_config::RemoteBackendConfig {
                    id: "anthropic".to_owned(),
                    provider: Some("anthropic".to_owned()),
                    endpoint: ANTHROPIC_MESSAGES_URL.to_owned(),
                    api_key_ref: Some(flm_config::SecretRef::env("ANTHROPIC_API_KEY")),
                    api_key,
                    default_model: Some(model.clone()),
                    models: vec![model.clone()],
                    max_concurrent_runs: None,
                },
                format!("Anthropic API (`{model}`)"),
            ))
        }
        flm_config::RemoteProviderKind::Groq => {
            let api_key = parts.get(2).map(|s| (*s).to_owned());
            let model =
                require_slash_provider_model(parts, 3, "/provider groq <API_KEY> <model_id>")?;
            Ok((
                flm_config::RemoteBackendConfig {
                    id: "groq".to_owned(),
                    provider: Some("groq".to_owned()),
                    endpoint: flm_common::tiers::CloudProviderPreset::Groq
                        .default_endpoint()
                        .to_owned(),
                    api_key_ref: Some(flm_config::SecretRef::env("GROQ_API_KEY")),
                    api_key,
                    default_model: Some(model.clone()),
                    models: vec![model.clone()],
                    max_concurrent_runs: None,
                },
                format!("Groq API (`{model}`)"),
            ))
        }
        flm_config::RemoteProviderKind::DeepSeek => {
            let api_key = parts.get(2).map(|s| (*s).to_owned());
            let model =
                require_slash_provider_model(parts, 3, "/provider deepseek <API_KEY> <model_id>")?;
            Ok((
                flm_config::RemoteBackendConfig {
                    id: "deepseek".to_owned(),
                    provider: Some("deepseek".to_owned()),
                    endpoint: flm_common::tiers::CloudProviderPreset::DeepSeek
                        .default_endpoint()
                        .to_owned(),
                    api_key_ref: Some(flm_config::SecretRef::env("DEEPSEEK_API_KEY")),
                    api_key,
                    default_model: Some(model.clone()),
                    models: vec![model.clone()],
                    max_concurrent_runs: None,
                },
                format!("DeepSeek API (`{model}`)"),
            ))
        }
        flm_config::RemoteProviderKind::FlmServe | flm_config::RemoteProviderKind::Custom => {
            if !sub.eq_ignore_ascii_case("custom")
                && !sub.eq_ignore_ascii_case("flm_serve")
                && !sub.eq_ignore_ascii_case("flm-serve")
            {
                return Err(format!(
                    "Unknown provider `{sub}`. Supported: `gemini`, `openai`, `anthropic`, `openrouter`, `groq`, `deepseek`, `custom`, `status`."
                ));
            }
            let endpoint = parts
                .get(2)
                .copied()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    "Missing explicit `<endpoint_url>`. Usage: `/provider custom <endpoint_url> <API_KEY> <model_id>`"
                        .to_owned()
                })?
                .to_owned();
            let api_key = parts.get(3).map(|s| (*s).to_owned());
            let model = require_slash_provider_model(
                parts,
                4,
                "/provider custom <endpoint_url> <API_KEY> <model_id>",
            )?;
            Ok((
                flm_config::RemoteBackendConfig {
                    id: "custom".to_owned(),
                    provider: Some("custom".to_owned()),
                    endpoint: endpoint.clone(),
                    api_key_ref: None,
                    api_key,
                    default_model: Some(model.clone()),
                    models: vec![model.clone()],
                    max_concurrent_runs: None,
                },
                format!("Custom Remote API (`{endpoint}`, model `{model}`)"),
            ))
        }
        other @ flm_config::RemoteProviderKind::Auto => Err(format!(
            "Unknown provider `{sub}` (`{other:?}`). Supported: `gemini`, `openai`, `anthropic`, `openrouter`, `groq`, `deepseek`, `custom`, `status`."
        )),
    }
}

impl crate::app::ChatApp {
    /// Handles `/provider` and `/backend` slash commands to switch inference providers live.
    #[must_use]
    pub fn handle_provider_slash_command(
        &self,
        cmd_str: &str,
    ) -> Option<Result<crate::slash_commands::SlashCommandOutcome, crate::error::ChatError>> {
        let trimmed = cmd_str.trim();
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        let head = parts.first().copied()?;
        if !head.eq_ignore_ascii_case("/provider") && !head.eq_ignore_ascii_case("/backend") {
            return None;
        }

        let sub = parts.get(1).copied().unwrap_or("status");
        if sub.eq_ignore_ascii_case("status") || sub.eq_ignore_ascii_case("help") {
            let caps = self.inner.backend.caps();
            let msg = format!(
                "### Active Inference Backend\n\
                - **Execution Path**: `{:?}`\n\
                - **Max Context Window**: `{}` tokens\n\
                - **Supports Tools / Reasoning**: `{}` / `{}`\n\n\
                **Switch API Provider Live:**\n\
                - `/provider gemini <API_KEY> <model_id>` *(e.g. `env:GEMINI_API_KEY <your-model-id>`)*\n\
                - `/provider openai <API_KEY> <model_id>` *(e.g. `env:OPENAI_API_KEY <your-model-id>`)*\n\
                - `/provider anthropic <API_KEY> <model_id>` *(e.g. `env:ANTHROPIC_API_KEY <your-model-id>`)*\n\
                - `/provider openrouter <API_KEY> <model_id>` *(e.g. `env:OPENROUTER_API_KEY <your-model-id>`)*\n\
                - `/provider groq <API_KEY> <model_id>` *(e.g. `env:GROQ_API_KEY <your-model-id>`)*\n\
                - `/provider deepseek <API_KEY> <model_id>` *(e.g. `env:DEEPSEEK_API_KEY <your-model-id>`)*\n\
                - `/provider custom <endpoint_url> <API_KEY> <model_id>`",
                caps.execution_path,
                caps.max_context_length.get(),
                caps.supports_tools,
                caps.supports_reasoning,
            );
            return Some(Ok(crate::slash_commands::SlashCommandOutcome::Message(msg)));
        }

        let (cfg, label) = match build_slash_provider_config(sub, &parts) {
            Ok(pair) => pair,
            Err(reason) => {
                return Some(Err(crate::error::ChatError::InvalidArgument { reason }));
            }
        };

        let transport = std::sync::Arc::new(crate::remote_transport::ReqwestTransport::new());
        let remote_backend =
            match crate::remote_transport::RemoteHttpBackend::from_remote_config(&cfg, transport) {
                Ok(b) => b,
                Err(err) => {
                    return Some(Err(crate::error::ChatError::InvalidArgument {
                        reason: err.to_string(),
                    }));
                }
            };
        let protocol = remote_backend.protocol();
        let endpoint = remote_backend.endpoint_url().to_owned();
        if let Err(err) = self.switch_backend(crate::backend::BackendTarget::Remote(
            std::sync::Arc::new(remote_backend),
        )) {
            return Some(Err(err));
        }

        Some(Ok(crate::slash_commands::SlashCommandOutcome::Message(
            format!(
                "Switched active inference backend to **{label}** (`{protocol:?}` @ `{endpoint}`)."
            ),
        )))
    }
}
