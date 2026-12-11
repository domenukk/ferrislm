//! Model directory metadata, chat-template detection, and Ollama rendering constants
//! (`L84.E.1`, `L84.E.3`).
//!
//! Every value here names a file, key, marker, or wire token that is *read from* or *derived
//! from* the served model directory. None of them is a stand-in for a value the server does
//! not know: unknown metadata is typed as `None` in
//! [`crate::inference::descriptor::ModelDescriptor`] and rendered as absent/empty.

#![forbid(unsafe_code)]

/// File name of the standalone Jinja chat template shipped next to the weights.
pub const MODEL_FILE_CHAT_TEMPLATE_JINJA: &str = "chat_template.jinja";
/// File name of the tokenizer configuration whose `chat_template` key may embed the template.
pub const MODEL_FILE_TOKENIZER_CONFIG: &str = "tokenizer_config.json";
/// File name of the model topology configuration.
pub const MODEL_FILE_CONFIG_JSON: &str = "config.json";
/// Candidate license file names probed (in order) for the `/api/show` `license` field.
pub const MODEL_LICENSE_FILE_NAMES: [&str; 3] = ["LICENSE", "LICENSE.txt", "LICENSE.md"];
/// File extension (without dot) of safetensors weight shards.
pub const WEIGHT_EXT_SAFETENSORS: &str = "safetensors";

/// `ChatML` turn-start marker; its presence in a template identifies
/// [`flm_tokenizer::chat_template::ChatTemplateStyle::ChatMl`].
pub const CHATML_TURN_START_MARKER: &str = "<|im_start|>";
/// `ChatML` turn-end marker (the stop sequence rendered into the Ollama `parameters` line).
pub const CHATML_TURN_END_MARKER: &str = "<|im_end|>";
/// Case-insensitive `model_type` / `architectures` substring identifying Qwen (`ChatML`) checkpoints.
pub const MODEL_TYPE_HINT_QWEN: &str = "qwen";
/// Case-insensitive `model_type` / `architectures` substring identifying Bailing checkpoints.
pub const MODEL_TYPE_HINT_BAILING: &str = "bailing";
/// Case-insensitive `model_type` / `architectures` substring identifying Gemma checkpoints.
pub const MODEL_TYPE_HINT_GEMMA: &str = "gemma";
/// Case-insensitive `model_type` / `architectures` substrings identifying `GigaChat` 4 checkpoints.
pub const MODEL_TYPE_HINT_GIGACHAT4: &str = "gigachat4";
/// Hyphenated `GigaChat` 4 `model_type` hint.
pub const MODEL_TYPE_HINT_GIGACHAT4_HYPHEN: &str = "gigachat-4";
/// Underscored `GigaChat` 4 `model_type` hint.
pub const MODEL_TYPE_HINT_GIGACHAT4_UNDERSCORE: &str = "gigachat_4";

/// `config.json` key holding the [`flm_common::QuantConfig`] object.
pub const CONFIG_KEY_QUANTIZATION: &str = "quantization";
/// Fallback `config.json` key holding Hugging Face / MLX quantization metadata.
pub const CONFIG_KEY_QUANTIZATION_CONFIG: &str = "quantization_config";
/// Default quantization mode when an MLX `quantization` object omits `"mode"`.
pub const QUANTIZATION_DEFAULT_MODE_AFFINE: &str = "affine";
/// Suffix appended when per-layer quantization overrides differ in bit width (`affine-4bit-mixed`).
pub const QUANTIZATION_LEVEL_MIXED_SUFFIX: &str = "-mixed";
/// Separator between the quantization mode and bit width in the rendered
/// `quantization_level` (e.g. `affine-4bit`).
pub const QUANTIZATION_LEVEL_SEPARATOR: &str = "-";
/// Suffix appended to the bit width in the rendered `quantization_level` (e.g. `affine-4bit`).
pub const QUANTIZATION_LEVEL_BIT_SUFFIX: &str = "bit";

/// Divisor turning a raw parameter count into billions for the Ollama `parameter_size` label.
pub const PARAMETER_COUNT_PER_BILLION: u64 = 1_000_000_000;
/// Divisor turning a raw parameter count into millions for the Ollama `parameter_size` label.
pub const PARAMETER_COUNT_PER_MILLION: u64 = 1_000_000;
/// Number of tenths per unit: the `parameter_size` label carries one decimal place (`8.2B`).
pub const PARAMETER_SIZE_TENTHS_PER_UNIT: u64 = 10;
/// Suffix of the `parameter_size` label when expressed in billions (`8.2B`).
pub const PARAMETER_SIZE_SUFFIX_BILLION: &str = "B";
/// Suffix of the `parameter_size` label when expressed in millions (`494M`).
pub const PARAMETER_SIZE_SUFFIX_MILLION: &str = "M";
/// Separator between the integer and tenths digits of the `parameter_size` label.
pub const PARAMETER_SIZE_DECIMAL_SEPARATOR: &str = ".";

/// Prefix of the rendered model digest (`sha256:<64 lowercase hex>`).
pub const DIGEST_PREFIX_SHA256: &str = "sha256:";
/// Wire name of the safetensors model format in `/api/tags` `details.format`.
pub const MODEL_FORMAT_SAFETENSORS: &str = "safetensors";

/// Ollama Modelfile `stop` parameter line prefix (`stop "<seq>"`).
pub const OLLAMA_PARAM_STOP_PREFIX: &str = "stop \"";
/// Ollama Modelfile `stop` parameter line suffix.
pub const OLLAMA_PARAM_STOP_SUFFIX: &str = "\"\n";
/// Go-template conditional opening the optional system block.
pub const OLLAMA_TPL_IF_SYSTEM: &str = "{{ if .System }}";
/// Go-template system content placeholder.
pub const OLLAMA_TPL_SYSTEM: &str = "{{ .System }}";
/// Go-template conditional opening the optional prompt block.
pub const OLLAMA_TPL_IF_PROMPT: &str = "{{ if .Prompt }}";
/// Go-template prompt content placeholder.
pub const OLLAMA_TPL_PROMPT: &str = "{{ .Prompt }}";
/// Go-template conditional terminator.
pub const OLLAMA_TPL_END: &str = "{{ end }}";
/// `ChatML` role name for the system turn.
pub const CHATML_ROLE_SYSTEM: &str = "system";
/// `ChatML` role name for the user turn.
pub const CHATML_ROLE_USER: &str = "user";
/// `ChatML` role name for the assistant turn.
pub const CHATML_ROLE_ASSISTANT: &str = "assistant";

/// Error message when a remote/peer backend has not declared the served model's chat
/// template style, so the server refuses to render chat prompts rather than guess.
pub const ERR_MSG_CHAT_TEMPLATE_STYLE_UNDECLARED: &str = "Chat templating is unavailable: the backend did not declare the served model's chat template style";
