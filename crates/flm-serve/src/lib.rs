#![doc = include_str!("../README.md")]
//! `OpenAI`-compatible HTTP inference server and serving protocols for Flm.
//!
//! Provides the network-facing serving layer for Flm, implementing `OpenAI` REST
//! endpoints (`/v1/models`, `/v1/models/{id}`, `/v1/chat/completions`) with
//! Server-Sent Events (SSE) streaming and a pluggable [`InferenceBackend`] seam.
//!
//! Enforces AGENTS.md and `docs/design/serve.md` §16:
//! - `#![forbid(unsafe_code)]`
//! - Built on `axum`, `tokio`, and `tower-http` (TODO L14.2)
//! - GPU-free crate: compiles and tests with zero Vulkan dependencies
//! - Modular submodules each under ~300 lines per `docs/design/serve.md` §16.6
//! - Named constants in [`names`] and [`config`] with zero bare string literals

#![forbid(unsafe_code)]

pub mod api;
#[cfg(not(target_arch = "wasm32"))]
pub mod auth;
pub mod auth_keys;
pub mod backend;
#[cfg(not(target_arch = "wasm32"))]
pub mod channels;
#[cfg(feature = "client")]
pub mod client;
#[cfg(not(target_arch = "wasm32"))]
pub mod cluster_pool;
#[cfg(not(target_arch = "wasm32"))]
pub mod cluster_tls;
pub mod config;
pub mod detokenize;
#[cfg(not(target_arch = "wasm32"))]
pub mod embedded;
pub mod endpoint;
pub mod error;
pub mod inference;
#[cfg(not(target_arch = "wasm32"))]
pub mod inkling_backend;
#[cfg(not(target_arch = "wasm32"))]
pub mod middleware;
#[cfg(not(target_arch = "wasm32"))]
pub mod multi_model;
#[cfg(not(target_arch = "wasm32"))]
pub mod multimodal_loaders;
pub mod names;
pub mod quota;
#[cfg(not(target_arch = "wasm32"))]
pub mod router;
pub mod routes;
#[cfg(not(target_arch = "wasm32"))]
pub mod server;
pub mod sse;
#[cfg(not(target_arch = "wasm32"))]
pub mod state;
#[cfg(not(target_arch = "wasm32"))]
pub mod strata_backend;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) mod test_http;

#[cfg(not(target_arch = "wasm32"))]
pub use api::chat_non_stream::extract_thinking_tags;
#[cfg(not(target_arch = "wasm32"))]
pub use api::cluster_router::*;
#[cfg(not(target_arch = "wasm32"))]
pub use api::replay_hub::StreamReplayHub;
pub use api::{
    completion_dto::*,
    dto::*,
    llamacpp_dto::*,
    ollama_dto::*,
    sse_buffer_pool::{
        DEFAULT_SSE_BUFFER_CAPACITY, DEFAULT_SSE_POOL_CAPACITY, PooledSseChunk,
        SSE_CHAT_DELTA_PREFIX, SSE_CHAT_DELTA_SUFFIX, SSE_CHAT_REASONING_DELTA_PREFIX,
        SSE_FRAME_TRAILER, SseByteBuffer, SseByteBufferPool, SseChunkMetadata,
        format_sse_chat_delta_zero_alloc, format_sse_openai_chunk_zero_alloc, with_tls_sse_buffer,
        write_json_escaped_str, write_u64_decimal, write_usize_decimal,
    },
};
pub use auth_keys::{ApiKeyRing, NamedApiKey, TokenQuotaPolicy};
#[cfg(not(target_arch = "wasm32"))]
pub use backend::BertBackend;
pub use backend::{
    ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor,
    StreamGenerationOptions,
};
#[cfg(not(target_arch = "wasm32"))]
pub use channels::{
    CallbackResolution, ChannelAdapter, ChannelApprovalBridge, ChannelCallbackAction,
    ChannelConversationKey, ChannelDispatchError, ChannelGatewayRuntime, ChannelInlineButton,
    ChannelKind, ChannelRouter, ChannelTurnExecutionReceipt, DebouncedChannelStreamEditor,
    DiscordGatewayAdapter, GenericWebhookChannelAdapter, InboundChannelMessage,
    OutboundChannelCard, RoutedChannelTurn, SlackSocketModeAdapter, TelegramPollingAdapter,
    sync_webhooks_from_config,
};
#[cfg(feature = "client")]
pub use client::{RemoteBackend, RemoteClientError, RemoteConfig, RemoteConfigBuilder};
#[cfg(not(target_arch = "wasm32"))]
pub use cluster_pool::*;
pub use config::{ServeConfig, ServeMetricsConfig, ServeOptions, ServeToolsConfig};
pub use detokenize::Utf8ByteDecoder;
pub use endpoint::{
    ListenEndpoint, MAX_UNIX_SOCKET_PATH_BYTES, PlatformComputeSharingSupport, TransportSource,
    UnixSocketAuthPolicy, resolve_safe_unix_socket_path, validate_unix_socket_path,
};
pub use error::{ApiError, ConfigError, ErrorDetails, ErrorResponse};
#[cfg(not(target_arch = "wasm32"))]
pub use flm_agent::{StreamEvent, StreamingToolParser};
#[cfg(not(target_arch = "wasm32"))]
pub use inference::RuntimeBackend;
#[cfg(not(target_arch = "wasm32"))]
pub use inkling_backend::InklingBackend;
#[cfg(not(target_arch = "wasm32"))]
pub use multi_model::{
    DEFAULT_MAX_LOADED_MODELS_ANDROID, DEFAULT_MAX_LOADED_MODELS_DESKTOP, MultiModelLoaderFn,
    MultiModelSwitcherBackend, RegisteredLocalModel, default_max_loaded_models,
};
#[cfg(not(target_arch = "wasm32"))]
pub use multimodal_loaders::{
    LoadedImageModel, LoadedTtsCodec, load_image_model_from_path, load_tts_codec_from_path,
};
pub use quota::{
    QuotaViolation, QuotasOverviewResponse, TokenConcurrencyLease, TokenQuotaEntryDto,
    TokenQuotaTracker, TokenQuotaUsageDto,
};
#[cfg(not(target_arch = "wasm32"))]
pub use router::build_router;
#[cfg(all(unix, not(target_arch = "wasm32")))]
pub use server::run_unix_server;
#[cfg(not(target_arch = "wasm32"))]
pub use server::{
    ServeServerAttachments, Server, run, run_with_attachments_async, run_with_webhook_hub,
    run_with_webhook_hub_and_trajectory_store, run_with_webhook_hub_and_trajectory_store_async,
};
#[cfg(not(target_arch = "wasm32"))]
pub use state::{AppState, RequestGuard};
#[cfg(not(target_arch = "wasm32"))]
pub use strata_backend::StrataBackend;
