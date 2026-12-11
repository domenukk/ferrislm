//! `OpenAI` wire object descriptors and conversation role strings.

#![forbid(unsafe_code)]

/// Object descriptor for list responses.
pub const OBJECT_LIST: &str = "list";
/// Object descriptor for model metadata.
pub const OBJECT_MODEL: &str = "model";
/// Object descriptor for chat completion responses.
pub const OBJECT_CHAT_COMPLETION: &str = "chat.completion";
/// Object descriptor for streaming chat completion chunks.
pub const OBJECT_CHAT_COMPLETION_CHUNK: &str = "chat.completion.chunk";
/// Object descriptor for text completion responses.
pub const OBJECT_TEXT_COMPLETION: &str = "text_completion";

/// System role in chat conversations.
pub const ROLE_SYSTEM: &str = "system";
/// User role in chat conversations.
pub const ROLE_USER: &str = "user";
/// Assistant role in chat conversations.
pub const ROLE_ASSISTANT: &str = "assistant";
/// Tool execution role in chat conversations.
pub const ROLE_TOOL: &str = "tool";
/// Developer role in chat conversations.
pub const ROLE_DEVELOPER: &str = "developer";
/// Thinking role in chat conversations.
pub const ROLE_THINKING: &str = "thinking";
/// Observation role in chat conversations.
pub const ROLE_OBSERVATION: &str = "observation";

/// Finish reason for normal sequence termination.
pub const FINISH_REASON_STOP: &str = "stop";
/// Finish reason when token generation limit is reached.
pub const FINISH_REASON_LENGTH: &str = "length";
/// Finish reason when tool calls are requested.
pub const FINISH_REASON_TOOL_CALLS: &str = "tool_calls";

/// Tool type for function invocation.
pub const TOOL_TYPE_FUNCTION: &str = "function";
/// Tool choice mode 'none'.
pub const TOOL_CHOICE_NONE: &str = "none";
/// Tool choice mode 'auto'.
pub const TOOL_CHOICE_AUTO: &str = "auto";
/// Tool choice mode 'required'.
pub const TOOL_CHOICE_REQUIRED: &str = "required";

/// Response format type 'text'.
pub const RESPONSE_FORMAT_TEXT: &str = "text";
/// Response format type '`json_object`'.
pub const RESPONSE_FORMAT_JSON_OBJECT: &str = "json_object";
/// Response format type '`json_schema`'.
pub const RESPONSE_FORMAT_JSON_SCHEMA: &str = "json_schema";

/// WebSocket message type 'hello'.
pub const WS_TYPE_HELLO: &str = "hello";
/// WebSocket message type 'send'.
pub const WS_TYPE_SEND: &str = "send";
/// WebSocket message type 'approval'.
pub const WS_TYPE_APPROVAL: &str = "approval";
/// WebSocket message type 'stop'.
pub const WS_TYPE_STOP: &str = "stop";
/// WebSocket message type 'ping'.
pub const WS_TYPE_PING: &str = "ping";
/// WebSocket message type 'pong'.
pub const WS_TYPE_PONG: &str = "pong";

/// Default quantization method string.
pub const QUANTIZATION_4BIT_AFFINE: &str = "4-bit affine";
/// Default platform identifier.
pub const PLATFORM_CPU: &str = "cpu";
/// Default execution path identifier.
pub const EXECUTION_PATH_CPU_REF: &str = "cpu_reference";
/// Vulkan compute execution path identifier.
pub const EXECUTION_PATH_VULKAN: &str = "vulkan_compute";
/// Remote HTTP execution path identifier.
pub const EXECUTION_PATH_REMOTE_HTTP: &str = "remote_http";
/// Prefix for remote backend adapter names.
pub const REMOTE_ADAPTER_PREFIX: &str = "remote:";
/// Adapter name for mock and test backends.
pub const MOCK_ADAPTER_NAME: &str = "Test Mock Backend";
/// Reasoning opening tag string.
pub const TAG_THINK_START: &str = "<think>";
/// Reasoning closing tag string.
pub const TAG_THINK_END: &str = "</think>";
