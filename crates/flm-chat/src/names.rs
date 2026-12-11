#![forbid(unsafe_code)]
//! Canonical named string and character constants for `flm-chat`.
//!
//! Re-exports shared constants from [`flm_agent::names`] and defines chat-layer
//! identifiers, separators, schema keys, and error message templates so modules
//! never embed inline string or character literals.

pub use flm_agent::names::{
    CHAR_COLON, CHAR_GT, CHAR_LT, CHAR_NEWLINE, CHAR_SPACE, CHAR_UNDERSCORE,
    DEFAULT_CONVERSATION_TITLE, DEFAULT_TITLE_MAX_TOKENS, DEFAULT_TITLE_TEMPERATURE,
    DEFAULT_TITLE_TOP_P, MAX_INPUT_SNIPPET_CHARS, MAX_TITLE_CHARS, MAX_TITLE_WORDS,
    MCP_TOOL_PREFIX, MCP_TOOL_SEPARATOR, MIN_TITLE_WORDS, TASK_KIND_TITLE_GEN,
    TITLE_LEAKED_PROMPT_MARKERS, TITLE_PREFIX_LABELS, TITLE_TRAILING_PUNCTUATION_CHARS,
    TITLE_TRIM_CHARS, UNTRUSTED_ASYNC_TOOL_NAMES, UNTRUSTED_NETWORK_TOOL_NAMES, WORD_SEPARATOR,
    WORKSPACE_LOCAL_READ_TOOL_NAMES, is_untrusted_async_tool_name, is_untrusted_network_tool_name,
    is_workspace_local_read_tool_name,
};

// --- Conversation and title synthesis constants ---
/// Prefix identifying incognito conversation identifiers.
pub const INCOGNITO_CONVERSATION_ID_PREFIX: &str = "incognito";
/// Separator between session prefix and conversation identifier (`:`).
pub const SESSION_ID_SEPARATOR: &str = ":";
/// Error prefix when backend title generation fails.
pub const ERR_TITLE_GEN_FAILED_PREFIX: &str = "title generation failed: ";
/// Error message when model response produces an empty sanitized title.
pub const ERR_EMPTY_SYNTHESIZED_TITLE: &str =
    "failed to synthesize a non-empty title from model response";

// --- Model family substrings for tool-calling style resolution ---
/// Model identifier for unconfigured placeholder backends.
pub const MODEL_ID_UNCONFIGURED: &str = "unconfigured";
/// Default fallback model identifier for local backends.
pub const MODEL_ID_LOCAL_DEFAULT: &str = "local/default";
/// Default fallback model identifier for remote backends.
pub const MODEL_ID_REMOTE_DEFAULT: &str = "remote/default";
/// Model identifier substring for Qwen family models.
pub const MODEL_SUBSTR_QWEN: &str = "qwen";
/// Model identifier substring for 35B MoE models.
pub const MODEL_SUBSTR_35B: &str = "35b";
/// Model identifier substring for `DeepSeek` family models.
pub const MODEL_SUBSTR_DEEPSEEK: &str = "deepseek";

// --- JSON Schema normalization keys and values ---
/// JSON Schema `type` key.
pub const SCHEMA_KEY_TYPE: &str = "type";
/// JSON Schema `properties` key.
pub const SCHEMA_KEY_PROPERTIES: &str = "properties";
/// JSON Schema `description` key.
pub const SCHEMA_KEY_DESCRIPTION: &str = "description";
/// JSON Schema `enum` key.
pub const SCHEMA_KEY_ENUM: &str = "enum";
/// JSON Schema `required` key.
pub const SCHEMA_KEY_REQUIRED: &str = "required";
/// JSON Schema `items` key.
pub const SCHEMA_KEY_ITEMS: &str = "items";
/// JSON Schema `nullable` key.
pub const SCHEMA_KEY_NULLABLE: &str = "nullable";
/// JSON Schema `anyOf` key.
pub const SCHEMA_KEY_ANY_OF: &str = "anyOf";
/// JSON Schema `oneOf` key.
pub const SCHEMA_KEY_ONE_OF: &str = "oneOf";
/// JSON Schema `allOf` key.
pub const SCHEMA_KEY_ALL_OF: &str = "allOf";
/// JSON Schema `definitions` key.
pub const SCHEMA_KEY_DEFINITIONS: &str = "definitions";
/// JSON Schema `$defs` key.
pub const SCHEMA_KEY_DEFS: &str = "$defs";
/// JSON Schema `$ref` key.
pub const SCHEMA_KEY_REF: &str = "$ref";
/// JSON Schema `$schema` key.
pub const SCHEMA_KEY_SCHEMA: &str = "$schema";
/// JSON Schema `patternProperties` key.
pub const SCHEMA_KEY_PATTERN_PROPERTIES: &str = "patternProperties";
/// JSON Schema `default` key.
pub const SCHEMA_KEY_DEFAULT: &str = "default";
/// JSON Schema `minItems` key.
pub const SCHEMA_KEY_MIN_ITEMS: &str = "minItems";
/// JSON Schema `additionalProperties` key.
pub const SCHEMA_KEY_ADDITIONAL_PROPERTIES: &str = "additionalProperties";
/// JSON Schema `#/definitions/` reference prefix.
pub const SCHEMA_REF_PREFIX_DEFINITIONS: &str = "#/definitions/";
/// JSON Schema `#/$defs/` reference prefix.
pub const SCHEMA_REF_PREFIX_DEFS: &str = "#/$defs/";
/// JSON Schema `"object"` type name.
pub const SCHEMA_TYPE_OBJECT: &str = "object";
/// JSON Schema `"array"` type name.
pub const SCHEMA_TYPE_ARRAY: &str = "array";
/// JSON Schema `"string"` type name.
pub const SCHEMA_TYPE_STRING: &str = "string";
/// JSON Schema `"null"` type name.
pub const SCHEMA_TYPE_NULL: &str = "null";
