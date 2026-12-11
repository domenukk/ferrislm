//! Chat prompt wrapping, thinking-mode resolution, and sampling parameter resolution for `flm run`.

use std::path::Path;

use flm_common::Result;

use super::RunArgs;

/// Prefix of the Bailing special-token family (`<|role_end|>`, `<|endoftext|>`, …).
const SPECIAL_TOKEN_PREFIX: &str = "<|";

#[must_use]
pub(super) const fn resolve_run_thinking_option(
    thinking: bool,
    no_thinking: bool,
    template_default: flm_tokenizer::chat_template::ThinkingOption,
) -> flm_tokenizer::chat_template::ThinkingOption {
    if no_thinking {
        flm_tokenizer::chat_template::ThinkingOption::Off
    } else if thinking {
        flm_tokenizer::chat_template::ThinkingOption::On
    } else {
        template_default
    }
}

/// Rendered chat prompt plus detected template style for `flm run` stream formatting.
#[derive(Debug, Clone)]
pub(super) struct RenderedRunPrompt {
    /// Chat-wrapped prompt, or `None` when the user supplied a pre-templated prompt verbatim.
    pub(super) prompt: Option<String>,
    /// Detected [`flm_tokenizer::ChatTemplateStyle`] used for Harmony stream filtering and stops.
    pub(super) style: Option<flm_tokenizer::ChatTemplateStyle>,
}

/// Wrap a bare user prompt in the chat template so instruction-tuned checkpoints reply
/// conversationally instead of continuing raw text.
///
/// Returns `prompt: None` when `prompt` is already templated — that is, when it opens with a
/// `<role>` tag or a special token — so the caller passes it through byte-for-byte.
///
/// # Errors
/// Returns [`flm_common::Error`] if the chat template cannot be rendered.
pub(super) fn render_chat_prompt(
    model_dir: &Path,
    engine: &flm_engine::Engine,
    prompt: &str,
    thinking: bool,
    no_thinking: bool,
) -> Result<RenderedRunPrompt> {
    use flm_tokenizer::chat_template::{
        ChatMessage, ChatTemplate, ChatTemplateStyle, CheckpointTemplateSource,
        HarmonyReasoningEffort, markers,
    };

    const TOKENIZER_CONFIG_FILENAME: &str = "tokenizer_config.json";
    const CHAT_TEMPLATE_JINJA_FILENAME: &str = "chat_template.jinja";
    const THINK_TAG_SUBSTR: &str = "<think>";
    const CHATML_ASSISTANT_PROMPT_SUFFIX: &str = "<|im_start|>assistant\n";
    const CHATML_EMPTY_THINK_SUFFIX: &str = "<think>\n\n</think>\n\n";

    let already_templated =
        prompt.starts_with(markers::ROLE_START) || prompt.starts_with(SPECIAL_TOKEN_PREFIX);
    let has_native_think_tag = matches!(
        flm_tokenizer::TokenizerConfig::from_file(model_dir.join(TOKENIZER_CONFIG_FILENAME)),
        Ok(cfg) if cfg.chat_template.as_deref().is_some_and(|j| j.contains(THINK_TAG_SUBSTR))
    ) || matches!(
        std::fs::read_to_string(model_dir.join(CHAT_TEMPLATE_JINJA_FILENAME)),
        Ok(jinja) if jinja.contains(THINK_TAG_SUBSTR)
    ) || engine
        .model
        .chat_template
        .as_deref()
        .is_some_and(|j| j.contains(THINK_TAG_SUBSTR));
    let resolved_template = match ChatTemplate::for_model_dir(model_dir) {
        Ok(tpl) => tpl,
        Err(err) if model_dir.is_file() || engine.model.chat_template.is_some() => {
            tracing::debug!(error = %err, path = %model_dir.display(), "Standalone chat template files absent; using embedded checkpoint template");
            let Some(ref gguf_jinja) = engine.model.chat_template else {
                return Ok(RenderedRunPrompt {
                    prompt: None,
                    style: None,
                });
            };
            if gguf_jinja.contains("<|user|>") && gguf_jinja.contains("<|assistant|>") {
                return Ok(RenderedRunPrompt {
                    prompt: (!already_templated)
                        .then(|| format!("<|user|>\n{prompt}</s>\n<|assistant|>\n")),
                    style: None,
                });
            }
            let src = CheckpointTemplateSource::default()
                .with_chat_template_jinja(gguf_jinja.clone())
                .with_model_type(engine.model.spec().arch.as_str());
            match ChatTemplate::resolve(&src) {
                Ok(tpl) => tpl,
                Err(resolve_err) => {
                    tracing::debug!(error = %resolve_err, path = %model_dir.display(), "Embedded GGUF chat template is not a recognized dialect; running raw prompt");
                    return Ok(RenderedRunPrompt {
                        prompt: None,
                        style: None,
                    });
                }
            }
        }
        Err(err) => {
            if already_templated {
                tracing::debug!(error = %err, "Already-templated prompt bypassed template resolution");
                return Ok(RenderedRunPrompt {
                    prompt: None,
                    style: None,
                });
            }
            return Err(err.into());
        }
    };
    let resolved_style = resolved_template.style;
    if already_templated {
        return Ok(RenderedRunPrompt {
            prompt: None,
            style: Some(resolved_style),
        });
    }
    let auto_default = if resolved_template.thinking
        == flm_tokenizer::chat_template::ThinkingOption::On
        && !flm_chat::turn::turn_prompt::should_auto_think_locally(
            &[flm_agent::Message::user(prompt)],
            false,
        ) {
        flm_tokenizer::chat_template::ThinkingOption::Off
    } else {
        resolved_template.thinking
    };
    let thinking_opt = resolve_run_thinking_option(thinking, no_thinking, auto_default);
    let mut template = resolved_template.with_thinking(thinking_opt);
    if resolved_style == ChatTemplateStyle::Harmony {
        template =
            template.with_reasoning_effort(HarmonyReasoningEffort::from_thinking(thinking_opt));
    }
    let default_sys = if resolved_style == ChatTemplateStyle::Harmony {
        None
    } else {
        match flm_tokenizer::TokenizerConfig::from_file(model_dir.join(TOKENIZER_CONFIG_FILENAME)) {
            Ok(cfg) => cfg.chat_template.and_then(|jinja| {
                let start = jinja
                    .find("<|im_start|>system\\n")
                    .map(|i| i + "<|im_start|>system\\n".len())
                    .or_else(|| {
                        jinja
                            .find("<|im_start|>system\n")
                            .map(|i| i + "<|im_start|>system\n".len())
                    })?;
                let rest = jinja.get(start..)?;
                let end = rest.find("<|im_end|>")?;
                let sys = rest.get(..end)?.trim();
                (!sys.is_empty() && !sys.contains("{{") && !sys.contains("{%"))
                    .then(|| sys.to_owned())
            }),
            Err(err) => {
                tracing::debug!(error = %err, "tokenizer_config.json not present for default system prompt extraction");
                None
            }
        }
    };
    let messages = match default_sys {
        Some(sys) => vec![ChatMessage::system(sys), ChatMessage::user(prompt)],
        None => vec![ChatMessage::user(prompt)],
    };
    let mut rendered = template.render(&messages, true)?;
    if !has_native_think_tag
        && thinking_opt == flm_tokenizer::chat_template::ThinkingOption::Off
        && let Some(stripped) = rendered.strip_suffix(CHATML_EMPTY_THINK_SUFFIX)
    {
        rendered.truncate(stripped.len());
    } else if has_native_think_tag
        && thinking_opt == flm_tokenizer::chat_template::ThinkingOption::Off
        && rendered.ends_with(CHATML_ASSISTANT_PROMPT_SUFFIX)
    {
        rendered.push_str(CHATML_EMPTY_THINK_SUFFIX);
    }
    Ok(RenderedRunPrompt {
        prompt: Some(rendered),
        style: Some(resolved_style),
    })
}

/// Resolves generation configuration and sampling options for `flm run`, honouring
/// model defaults from `generation_config.json` while allowing explicit CLI argument overrides (`L149.D.1`).
#[must_use]
pub fn resolve_run_sampling_config(
    default_cfg: &flm_common::GenerationConfig,
    args: &RunArgs<'_>,
) -> (flm_common::GenerationConfig, flm_engine::SamplingOptions) {
    let mut cfg = default_cfg.clone();
    if let Some(t) = args.temp {
        cfg.temperature = f64::from(t);
    }
    if let Some(p) = args.top_p {
        cfg.top_p = f64::from(p);
    }
    if let Some(k) = args.top_k {
        cfg.top_k = k;
    }
    if let Some(r) = args.repeat_penalty {
        cfg.repetition_penalty = Some(f64::from(r));
    }
    cfg.max_new_tokens = Some(args.max_tokens);

    let mut sampling_options =
        flm_engine::SamplingOptions::from_generation_config(&cfg, args.seed, args.greedy);
    sampling_options.min_p = args.min_p;
    (cfg, sampling_options)
}

/// Resolved sampling bundle capturing generation config, options, min-p, and stop sequences (`L149.D.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedRunSampling {
    /// Resolved generation configuration.
    pub cfg: flm_common::GenerationConfig,
    /// Resolved scalar sampling options.
    pub options: flm_engine::SamplingOptions,
    /// Optional min-p probability cutoff override.
    pub min_p: Option<f32>,
    /// Active stop sequences.
    pub stop: Vec<String>,
}

/// Resolves complete sampling bundle for `flm run` (`L149.D.1`).
#[must_use]
pub fn resolve_run_sampling(
    default_cfg: &flm_common::GenerationConfig,
    args: &RunArgs<'_>,
) -> ResolvedRunSampling {
    let (cfg, options) = resolve_run_sampling_config(default_cfg, args);
    ResolvedRunSampling {
        cfg,
        options,
        min_p: args.min_p,
        stop: args.stop.to_vec(),
    }
}

/// Resolves full canonical sampling parameters including `min_p` for `flm run` (`L149.D.1`).
#[must_use]
pub fn resolve_run_sampling_params(
    default_cfg: &flm_common::GenerationConfig,
    args: &RunArgs<'_>,
) -> flm_common::sampling::SamplingParams {
    let (_cfg, options) = resolve_run_sampling_config(default_cfg, args);
    let mut params = options.to_sampling_params();
    if let Some(min_p) = args.min_p {
        params.min_p = Some(min_p);
    }
    if let Some(r) = args.repeat_penalty {
        params.repetition_penalty = Some(r);
    }
    params
}

pub(super) fn truncate_stop_sequences(mut text: String, stop_sequences: &[String]) -> String {
    for stop_seq in stop_sequences {
        if !stop_seq.is_empty()
            && let Some(idx) = text.find(stop_seq.as_str())
        {
            text.truncate(idx);
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use flm_tokenizer::chat_template::ThinkingOption;

    use super::resolve_run_thinking_option;

    #[test]
    fn test_resolve_run_thinking_option_preserves_auto_and_overrides() {
        assert_eq!(
            resolve_run_thinking_option(false, false, ThinkingOption::On),
            ThinkingOption::On
        );
        assert_eq!(
            resolve_run_thinking_option(false, false, ThinkingOption::Off),
            ThinkingOption::Off
        );
        assert_eq!(
            resolve_run_thinking_option(true, false, ThinkingOption::Off),
            ThinkingOption::On
        );
        assert_eq!(
            resolve_run_thinking_option(false, true, ThinkingOption::On),
            ThinkingOption::Off
        );
    }
}
