//! Fallible per-model chat-template style detection (`L84.E.1`).
//!
//! `flm_tokenizer::chat_template::ChatTemplate::for_model_dir` silently falls back to the
//! Bailing style when a directory carries no recognizable evidence. The serving layer must not
//! guess: [`detect_chat_template_style`] inspects the same artefacts but returns a typed
//! [`ChatTemplateDetectError`] when none of them names a style `flm-tokenizer` can render, so
//! `flm serve` fails at startup instead of feeding every request through the wrong template.
//!
//! Evidence, in priority order:
//! 1. the operator's explicit architecture override ([`ArchEvidence::operator_override`]),
//! 2. `chat_template.jinja` next to the weights,
//! 3. the `chat_template` string inside `tokenizer_config.json`,
//! 4. `config.json` `model_type` / `architectures`,
//! 5. the architecture the engine actually loaded ([`ArchEvidence::loaded_arch`]).
//!
//! A shipped template that contains no recognized dialect markers cannot be rendered by
//! `flm-tokenizer`; it is reported as a warning when a later architecture source resolves the
//! style, and as [`ChatTemplateDetectError::UnrecognizedTemplate`] when nothing else does.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

pub use flm_tokenizer::chat_template::ChatTemplateStyle;
use flm_tokenizer::{
    TokenizerConfig,
    chat_template::{CheckpointTemplateSource, dialects::extended},
};

use crate::names;

/// Why an [`crate::InferenceBackend`] cannot name the chat template style of its model.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ChatTemplateStyleError {
    /// A remote/peer adapter whose upstream did not declare a style. `flm-tokenizer` has no
    /// neutral style to fall back to, so chat rendering is refused for this backend.
    #[error("{}: model '{model}'", names::ERR_MSG_CHAT_TEMPLATE_STYLE_UNDECLARED)]
    Undeclared {
        /// Model identifier reported by the backend.
        model: String,
    },
}

/// Failure while detecting a [`ChatTemplateStyle`] from a model directory.
#[derive(Debug, thiserror::Error)]
pub enum ChatTemplateDetectError {
    /// A template or configuration file exists but could not be read.
    #[error("cannot read {path}: {source}")]
    Io {
        /// The unreadable file.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    /// A configuration file exists but is malformed.
    #[error("cannot parse {path}: {source}")]
    Config {
        /// The malformed file.
        path: PathBuf,
        /// Underlying parse error.
        #[source]
        source: flm_common::Error,
    },
    /// A chat template is present but contains no recognized dialect role markers, and no
    /// architecture evidence names a style either.
    #[error(
        "{path} declares a chat template with no recognized dialect role markers and no architecture evidence names a style; flm-tokenizer cannot render it (pass an explicit architecture override to force a style)"
    )]
    UnrecognizedTemplate {
        /// The file holding the unrecognized template.
        path: PathBuf,
    },
    /// Every architecture name inspected maps to no known template style.
    #[error(
        "{path} names model_type/architectures {names:?}, which map to no known chat template style"
    )]
    UnrecognizedModelType {
        /// The configuration file inspected (or the model directory when it has none).
        path: PathBuf,
        /// The architecture names that were inspected.
        names: Vec<String>,
    },
    /// The directory carries no template evidence at all.
    #[error(
        "model directory {path} contains no chat template evidence (none of {jinja}, {tokenizer_config}#chat_template, {config})",
        jinja = names::MODEL_FILE_CHAT_TEMPLATE_JINJA,
        tokenizer_config = names::MODEL_FILE_TOKENIZER_CONFIG,
        config = names::MODEL_FILE_CONFIG_JSON
    )]
    NoEvidence {
        /// The directory inspected.
        path: PathBuf,
    },
}

/// Architecture evidence the caller holds in addition to the model directory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ArchEvidence<'a> {
    /// The operator's explicit architecture override (`flm serve --arch`); consulted before
    /// any file, because it is an explicit statement rather than a heuristic.
    pub operator_override: Option<&'a str>,
    /// The architecture identifier the engine actually loaded the model as; consulted after
    /// `config.json` so file evidence keeps precedence over the engine's resolution.
    pub loaded_arch: Option<&'a str>,
}

/// Classify a raw chat template body by its role markers.
#[must_use]
pub fn classify_template_text(template: &str) -> Option<ChatTemplateStyle> {
    extended::classify_template_markers(template)
}

const MODEL_TYPE_HINT_INKLING2: &str = "inkling2";
const MODEL_TYPE_HINT_INKLING2_HYPHEN: &str = "inkling-2";
const MODEL_TYPE_HINT_GPT_OSS_HYPHEN: &str = "gpt-oss";
const MODEL_TYPE_HINT_GPT_OSS_UNDERSCORE: &str = "gpt_oss";
const MODEL_TYPE_HINT_GPTOSS: &str = "gptoss";
const MODEL_TYPE_HINT_HARMONY: &str = "harmony";

/// Classify an architecture / `model_type` name via exact `flm-tokenizer` lookup or substring hint.
#[must_use]
pub fn classify_model_type(name: &str) -> Option<ChatTemplateStyle> {
    match ChatTemplateStyle::resolve(&CheckpointTemplateSource::from_model_type(name)) {
        Ok(style) => return Some(style),
        Err(err) => {
            tracing::trace!(
                model_type = name,
                error = %err,
                "exact model_type lookup missed, checking substring hints"
            );
        }
    }
    let lower = name.to_ascii_lowercase();
    if lower.contains(MODEL_TYPE_HINT_INKLING2) || lower.contains(MODEL_TYPE_HINT_INKLING2_HYPHEN) {
        Some(ChatTemplateStyle::Inkling2)
    } else if lower.contains(MODEL_TYPE_HINT_GPT_OSS_HYPHEN)
        || lower.contains(MODEL_TYPE_HINT_GPT_OSS_UNDERSCORE)
        || lower.contains(MODEL_TYPE_HINT_GPTOSS)
        || lower.contains(MODEL_TYPE_HINT_HARMONY)
    {
        Some(ChatTemplateStyle::Harmony)
    } else if lower.contains(names::MODEL_TYPE_HINT_GIGACHAT4)
        || lower.contains(names::MODEL_TYPE_HINT_GIGACHAT4_HYPHEN)
        || lower.contains(names::MODEL_TYPE_HINT_GIGACHAT4_UNDERSCORE)
    {
        Some(ChatTemplateStyle::GigaChat4)
    } else if lower.contains(names::MODEL_TYPE_HINT_QWEN) {
        Some(ChatTemplateStyle::ChatMl)
    } else if lower.contains(names::MODEL_TYPE_HINT_BAILING) {
        Some(ChatTemplateStyle::Bailing)
    } else if lower.contains(names::MODEL_TYPE_HINT_GEMMA) {
        Some(ChatTemplateStyle::Gemma4)
    } else {
        None
    }
}

/// Resolves single-token stop IDs for runtime generation from `tokenizer.eos_token_ids()`,
/// the active `style.turn_close_marker()`, and any single-token entries in `stop_sequences` (`CRITICAL-1`).
#[must_use]
pub fn resolve_runtime_stop_tokens(
    tokenizer: &dyn flm_tokenizer::Tokenizer,
    style: Option<ChatTemplateStyle>,
    stop_sequences: &[String],
) -> Vec<u32> {
    let mut stop_tokens = tokenizer.eos_token_ids().to_vec();
    let bos_id = tokenizer.bos_token_id();
    let mut push_if_single_token = |marker: &str| {
        if marker.is_empty() {
            return;
        }
        let encoded = tokenizer
            .encode_with_options(marker, flm_tokenizer::EncodeOptions::TEMPLATE_CONTINUATION)
            .or_else(|err| {
                tracing::trace!(marker, error = %err, "TEMPLATE_CONTINUATION encode failed; retrying encode(true)");
                tokenizer.encode(marker, true)
            });
        match encoded {
            Ok(ids) => {
                let mut slice = ids.as_slice();
                if slice.len() > 1
                    && let Some(bos) = bos_id
                    && slice.first() == Some(&bos)
                {
                    slice = slice.get(1..).unwrap_or(&[]);
                }
                if let [single_id] = slice
                    && !stop_tokens.contains(single_id)
                {
                    stop_tokens.push(*single_id);
                }
            }
            Err(err) => {
                tracing::debug!(marker, error = %err, "failed encoding stop marker for runtime stop_tokens");
            }
        }
    };
    if let Some(s) = style {
        push_if_single_token(s.turn_close_marker());
        if s == ChatTemplateStyle::Harmony {
            push_if_single_token(
                flm_tokenizer::chat_template::dialects::harmony::HARMONY_ENDOFTEXT,
            );
            push_if_single_token(flm_tokenizer::chat_template::dialects::harmony::HARMONY_CALL);
        }
    }
    for seq in stop_sequences {
        push_if_single_token(seq);
    }
    stop_tokens
}

/// Outcome of inspecting one shipped template file.
enum TemplateFileEvidence {
    /// The file does not exist or carries no template.
    Absent,
    /// The file names a renderable style.
    Style(ChatTemplateStyle),
    /// The file carries a template `flm-tokenizer` cannot render.
    Unrecognized(PathBuf),
}

/// Detect the chat template style of the model stored in `model_dir`.
///
/// See the module documentation for the evidence order.
///
/// # Errors
/// Returns [`ChatTemplateDetectError`] if a template/config file is unreadable or malformed,
/// or if no evidence names a style `flm-tokenizer` can render.
pub fn detect_chat_template_style(
    model_dir: &Path,
    evidence: ArchEvidence<'_>,
) -> Result<ChatTemplateStyle, ChatTemplateDetectError> {
    if let Some(style) = evidence.operator_override.and_then(classify_model_type) {
        return Ok(style);
    }
    let mut unrecognized_template: Option<PathBuf> = None;
    match detect_from_jinja(model_dir)? {
        TemplateFileEvidence::Style(style) => return Ok(style),
        TemplateFileEvidence::Unrecognized(path) => unrecognized_template = Some(path),
        TemplateFileEvidence::Absent => {}
    }
    match detect_from_tokenizer_config(model_dir)? {
        TemplateFileEvidence::Style(style) => return Ok(style),
        TemplateFileEvidence::Unrecognized(path) => {
            unrecognized_template.get_or_insert(path);
        }
        TemplateFileEvidence::Absent => {}
    }
    match detect_from_gguf(model_dir) {
        TemplateFileEvidence::Style(style) => return Ok(style),
        TemplateFileEvidence::Unrecognized(path) => {
            unrecognized_template.get_or_insert(path);
        }
        TemplateFileEvidence::Absent => {}
    }
    match detect_from_architecture(model_dir, evidence) {
        Ok(style) => {
            if let Some(path) = unrecognized_template {
                tracing::warn!(
                    template = %path.display(),
                    style = ?style,
                    "shipped chat template has unrecognized role markers; rendering with the architecture's native style"
                );
            }
            Ok(style)
        }
        Err(arch_err) => Err(unrecognized_template.map_or(arch_err, |path| {
            ChatTemplateDetectError::UnrecognizedTemplate { path }
        })),
    }
}

fn detect_from_jinja(model_dir: &Path) -> Result<TemplateFileEvidence, ChatTemplateDetectError> {
    let path = model_dir.join(names::MODEL_FILE_CHAT_TEMPLATE_JINJA);
    if !path.is_file() {
        return Ok(TemplateFileEvidence::Absent);
    }
    let text = std::fs::read_to_string(&path).map_err(|source| ChatTemplateDetectError::Io {
        path: path.clone(),
        source,
    })?;
    Ok(classify_template_text(&text).map_or(
        TemplateFileEvidence::Unrecognized(path),
        TemplateFileEvidence::Style,
    ))
}

fn detect_from_tokenizer_config(
    model_dir: &Path,
) -> Result<TemplateFileEvidence, ChatTemplateDetectError> {
    let path = model_dir.join(names::MODEL_FILE_TOKENIZER_CONFIG);
    if !path.is_file() {
        return Ok(TemplateFileEvidence::Absent);
    }
    let config =
        TokenizerConfig::from_file(&path).map_err(|source| ChatTemplateDetectError::Config {
            path: path.clone(),
            source,
        })?;
    let Some(template) = config.chat_template else {
        return Ok(TemplateFileEvidence::Absent);
    };
    Ok(classify_template_text(&template).map_or(
        TemplateFileEvidence::Unrecognized(path),
        TemplateFileEvidence::Style,
    ))
}

fn detect_from_gguf(model_dir: &Path) -> TemplateFileEvidence {
    let Some(gguf_path) = flm_tokenizer::find_primary_gguf_path(model_dir) else {
        return TemplateFileEvidence::Absent;
    };
    let meta = match flm_tokenizer::read_gguf_tokenizer_metadata_from_file(&gguf_path) {
        Ok(m) => m,
        Err(err) => {
            tracing::debug!(
                path = %gguf_path.display(),
                error = %err,
                "Failed reading GGUF metadata for chat template detection"
            );
            return TemplateFileEvidence::Absent;
        }
    };
    if let Some(ref tpl) = meta.chat_template {
        if let Some(style) = classify_template_text(tpl) {
            return TemplateFileEvidence::Style(style);
        }
        if let Some(ref arch) = meta.architecture
            && let Some(style) = classify_model_type(arch)
        {
            return TemplateFileEvidence::Style(style);
        }
        return TemplateFileEvidence::Unrecognized(gguf_path);
    }
    if let Some(ref arch) = meta.architecture
        && let Some(style) = classify_model_type(arch)
    {
        return TemplateFileEvidence::Style(style);
    }
    TemplateFileEvidence::Absent
}

/// Resolve the style from `config.json` names and the loaded architecture, in that order.
fn detect_from_architecture(
    model_dir: &Path,
    evidence: ArchEvidence<'_>,
) -> Result<ChatTemplateStyle, ChatTemplateDetectError> {
    let path = model_dir.join(names::MODEL_FILE_CONFIG_JSON);
    let mut inspected: Vec<String> = Vec::new();
    inspected.extend(evidence.operator_override.map(str::to_owned));
    if path.is_file() {
        let raw = flm_common::RawConfig::from_file(&path).map_err(|source| {
            ChatTemplateDetectError::Config {
                path: path.clone(),
                source,
            }
        })?;
        inspected.extend(raw.model_type.clone());
        inspected.extend(raw.architectures.iter().cloned());
    }
    inspected.extend(evidence.loaded_arch.map(str::to_owned));
    if inspected.is_empty() {
        return Err(ChatTemplateDetectError::NoEvidence {
            path: model_dir.to_path_buf(),
        });
    }
    inspected
        .iter()
        .find_map(|name| classify_model_type(name))
        .ok_or_else(|| ChatTemplateDetectError::UnrecognizedModelType {
            path: if path.is_file() {
                path
            } else {
                model_dir.to_path_buf()
            },
            names: inspected,
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_dir(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "flm_serve_template_{tag}_{}_{}",
            std::process::id(),
            line!()
        ))
    }

    #[test]
    fn classify_template_text_by_markers() {
        assert_eq!(
            classify_template_text("{{ bos }}<|im_start|>user\n"),
            Some(ChatTemplateStyle::ChatMl)
        );
        assert_eq!(
            classify_template_text("<role>HUMAN</role>hi<|role_end|>"),
            Some(ChatTemplateStyle::Bailing)
        );
        assert_eq!(
            classify_template_text("user<|role_sep|>\nhi<|message_sep|>\n\n"),
            Some(ChatTemplateStyle::GigaChat4)
        );
        assert_eq!(
            classify_template_text("<|unknown_turn|>user<|unknown_end|>"),
            None
        );
    }

    #[test]
    fn classify_model_type_by_substring() {
        assert_eq!(
            classify_model_type("Qwen3_5MoeForConditionalGeneration"),
            Some(ChatTemplateStyle::ChatMl)
        );
        assert_eq!(
            classify_model_type("BailingMoeV3ForCausalLM"),
            Some(ChatTemplateStyle::Bailing)
        );
        assert_eq!(
            classify_model_type("bailing_moe_v3"),
            Some(ChatTemplateStyle::Bailing)
        );
        assert_eq!(
            classify_model_type("gigachat4"),
            Some(ChatTemplateStyle::GigaChat4)
        );
        assert_eq!(
            classify_model_type("GigaChat4ForCausalLM"),
            Some(ChatTemplateStyle::GigaChat4)
        );
        assert_eq!(classify_model_type("UnknownArchForCausalLM"), None);
    }

    #[test]
    fn missing_directory_without_hints_is_no_evidence() {
        let err = detect_chat_template_style(&scratch_dir("missing"), ArchEvidence::default())
            .expect_err("no evidence");
        assert!(matches!(err, ChatTemplateDetectError::NoEvidence { .. }));
    }

    #[test]
    fn operator_override_resolves_without_files() {
        let style = detect_chat_template_style(
            &scratch_dir("override"),
            ArchEvidence {
                operator_override: Some("bailing"),
                loaded_arch: None,
            },
        )
        .expect("override resolves");
        assert_eq!(style, ChatTemplateStyle::Bailing);
    }

    #[test]
    fn loaded_arch_resolves_without_files() {
        let style = detect_chat_template_style(
            &scratch_dir("loaded"),
            ArchEvidence {
                operator_override: None,
                loaded_arch: Some("qwen3_5_moe"),
            },
        )
        .expect("loaded arch resolves");
        assert_eq!(style, ChatTemplateStyle::ChatMl);
    }

    #[test]
    fn unknown_loaded_arch_is_unrecognized_model_type() {
        let err = detect_chat_template_style(
            &scratch_dir("unknown_arch"),
            ArchEvidence {
                operator_override: None,
                loaded_arch: Some("unknown_custom_arch"),
            },
        )
        .expect_err("unknown arch has no renderable style");
        assert!(matches!(
            err,
            ChatTemplateDetectError::UnrecognizedModelType { .. }
        ));
    }

    #[test]
    fn unrecognized_shipped_template_yields_to_architecture_evidence() {
        let dir = scratch_dir("plain_jinja");
        std::fs::create_dir_all(&dir).expect("create dir");
        std::fs::write(
            dir.join(names::MODEL_FILE_CHAT_TEMPLATE_JINJA),
            "{% for m in messages %}{{ m['content'] }}{% endfor %}",
        )
        .expect("write jinja");
        let without_arch = detect_chat_template_style(&dir, ArchEvidence::default())
            .expect_err("plain template with no architecture evidence");
        assert!(matches!(
            without_arch,
            ChatTemplateDetectError::UnrecognizedTemplate { .. }
        ));
        let with_arch = detect_chat_template_style(
            &dir,
            ArchEvidence {
                operator_override: None,
                loaded_arch: Some("bailing_moe_v3"),
            },
        )
        .expect("architecture evidence resolves");
        assert_eq!(with_arch, ChatTemplateStyle::Bailing);
        std::fs::remove_dir_all(&dir).expect("remove dir");
    }

    #[test]
    fn gigachat3_does_not_false_match_gigachat4_hint() {
        assert_eq!(classify_model_type("GigaChat3-10B"), None);
        assert_eq!(classify_model_type("gigachat3"), None);
        assert_eq!(
            classify_model_type("GigaChat4-37B-A4B"),
            Some(ChatTemplateStyle::GigaChat4)
        );
        assert_eq!(
            classify_model_type("gigachat-4"),
            Some(ChatTemplateStyle::GigaChat4)
        );
        assert_eq!(
            classify_model_type("gigachat_4"),
            Some(ChatTemplateStyle::GigaChat4)
        );
    }
}
