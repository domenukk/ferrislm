//! Ollama compatibility metadata and defaults.
//!
//! Model-specific metadata (size, digest, family, parameter count, quantization, format,
//! license, template) is no longer defaulted here: `/api/tags` and `/api/show` render it from
//! [`crate::inference::descriptor::ModelDescriptor`] and
//! [`crate::InferenceBackend::chat_template_style`], and every unknown field is emitted as
//! absent/empty (`L84.E.3`).

#![forbid(unsafe_code)]

/// Default Ollama version string.
pub const DEFAULT_OLLAMA_VERSION: &str = "0.5.4";
/// Latest tag suffix.
pub const TAG_LATEST: &str = ":latest";
/// Default top-k sampling parameter for Ollama.
pub const DEFAULT_TOP_K: usize = 40;
/// Default top-p sampling parameter for Ollama.
pub const DEFAULT_TOP_P: f32 = 0.95;
/// Modelfile template header prefix.
pub const MODELFILE_TEMPLATE_PREFIX: &str = "# Modelfile for Flm\nFROM ";
/// Default system prompt for Ollama show.
pub const DEFAULT_SYSTEM_PROMPT: &str = "";
/// Ollama model info key: architecture.
pub const ARCH_KEY_ARCHITECTURE: &str = "general.architecture";
/// Ollama model info key: parameter count.
pub const ARCH_KEY_PARAMETER_COUNT: &str = "general.parameter_count";
