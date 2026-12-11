//! HTTP and wire protocol implementations for Flm serving.
//!
//! Enforces `docs/design/serve.md` §16.6: modular endpoints for `OpenAI` REST protocols,
//! status/readiness probes, and wire DTO declarations.

#![forbid(unsafe_code)]

pub mod completion_dto;
pub mod dto;
pub mod llamacpp;
pub use llamacpp::dto as llamacpp_dto;
pub mod multimodal_dto;
pub mod ollama;
pub use ollama::dto as ollama_dto;
pub mod sse_buffer_pool;
pub use sse_buffer_pool::{
    DEFAULT_SSE_BUFFER_CAPACITY, DEFAULT_SSE_POOL_CAPACITY, PooledSseChunk, SSE_CHAT_DELTA_PREFIX,
    SSE_CHAT_DELTA_SUFFIX, SSE_CHAT_REASONING_DELTA_PREFIX, SSE_FRAME_TRAILER, SseByteBuffer,
    SseByteBufferPool, SseChunkMetadata, format_flm_lifecycle_event_payload,
    format_sse_chat_delta_zero_alloc, format_sse_openai_chunk_zero_alloc, with_tls_sse_buffer,
    write_json_escaped_str, write_u64_decimal, write_usize_decimal,
};
pub mod tool_dto;

#[cfg(not(target_arch = "wasm32"))]
pub mod anthropic;
#[cfg(not(target_arch = "wasm32"))]
pub mod audio;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod audio_speech;
#[cfg(not(target_arch = "wasm32"))]
pub mod chat;
#[cfg(not(target_arch = "wasm32"))]
pub mod chat_multimodal_out;
#[cfg(not(target_arch = "wasm32"))]
pub mod chat_non_stream;
#[cfg(not(target_arch = "wasm32"))]
pub mod chat_stream;
#[cfg(not(target_arch = "wasm32"))]
pub mod cluster_router;
#[cfg(not(target_arch = "wasm32"))]
pub use cluster_router::*;
#[cfg(not(target_arch = "wasm32"))]
pub mod completion_validate;
#[cfg(not(target_arch = "wasm32"))]
pub mod completions;
#[cfg(not(target_arch = "wasm32"))]
pub mod embeddings;
#[cfg(not(target_arch = "wasm32"))]
pub mod flm;
#[cfg(not(target_arch = "wasm32"))]
pub mod flm_slash;
#[cfg(not(target_arch = "wasm32"))]
pub mod flm_workspace;
#[cfg(not(target_arch = "wasm32"))]
pub mod health;
#[cfg(not(target_arch = "wasm32"))]
pub mod ide_context;
#[cfg(not(target_arch = "wasm32"))]
pub mod images;
#[cfg(not(target_arch = "wasm32"))]
pub mod layer_range;
#[cfg(not(target_arch = "wasm32"))]
pub mod layer_range_pipeline;
#[cfg(not(target_arch = "wasm32"))]
pub mod lora;
#[cfg(target_arch = "wasm32")]
/// Wire-compatible per-request `LoRA` adapter types for WebAssembly client builds.
pub mod lora {
    use serde::{Deserialize, Serialize};

    /// Identifier for a per-request `LoRA` adapter override.
    #[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(untagged)]
    pub enum RequestLoraId {
        /// Zero-based adapter slot index.
        Index(usize),
        /// Explicit adapter name.
        Name(String),
    }

    /// Per-request `LoRA` adapter scale specification (`{ id, scale }`).
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct RequestLoraAdapter {
        /// Adapter index or name.
        pub id: RequestLoraId,
        /// Per-request scaling factor.
        pub scale: f32,
    }
}
#[cfg(not(target_arch = "wasm32"))]
pub mod mcp;
#[cfg(not(target_arch = "wasm32"))]
pub mod mesh_tunnel;
#[cfg(not(target_arch = "wasm32"))]
pub mod metrics;
#[cfg(not(target_arch = "wasm32"))]
pub mod models;
#[cfg(not(target_arch = "wasm32"))]
pub mod multimodal_plan;
#[cfg(not(target_arch = "wasm32"))]
pub mod prep;
pub mod reasoning_budget;
pub use reasoning_budget::*;
#[cfg(not(target_arch = "wasm32"))]
pub mod replay_hub;
#[cfg(not(target_arch = "wasm32"))]
pub mod rerank;
#[cfg(not(target_arch = "wasm32"))]
pub mod responses;
#[cfg(not(target_arch = "wasm32"))]
pub mod responses_zstd;
#[cfg(not(target_arch = "wasm32"))]
pub mod shard_peer;
#[cfg(not(target_arch = "wasm32"))]
pub mod status;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod stop_holdback;
#[cfg(not(target_arch = "wasm32"))]
pub mod strata_shard;
#[cfg(not(target_arch = "wasm32"))]
pub mod telemetry;
#[cfg(not(target_arch = "wasm32"))]
pub mod trajectory;
#[cfg(not(target_arch = "wasm32"))]
pub mod webhooks;
#[cfg(not(target_arch = "wasm32"))]
pub mod ws;
#[cfg(not(target_arch = "wasm32"))]
pub use audio::{
    AudioSpeechRequest, DecodedAudioTranscriptionInput, RiffWavPcm16Header,
    analyze_wav_or_pcm_bytes, decode_wav_or_raw_pcm16, handle_audio_speech,
    handle_audio_transcriptions, parse_multipart_audio_body,
};
#[cfg(not(target_arch = "wasm32"))]
pub use flm::{
    ModelRecommendationItem, RECOMMENDATIONS_CACHE_FRESH_TTL_SECS, RecommendationsQuery,
    RecommendationsResponse, RecommendationsSwrCache, clear_recommendations_cache_for_state,
    handle_recommendations, mark_recommendations_cache_stale_for_state,
    recommendations_cache_for_state,
};
#[cfg(not(target_arch = "wasm32"))]
pub use ide_context::{
    IdeBridgeEvent, IdeContextBridgeHub, IdeContextSnapshot, IdeContextUpdateRequest,
    IdeDiagnosticEntry, IdeDiagnosticSeverity, IdeSelectionRange, ROUTE_IDE_CONTEXT,
    ROUTE_IDE_EVENTS_SSE, build_ide_fim_prompt, global_ide_context_hub, ide_context_router,
    ide_context_router_with_hub, ide_context_to_infill_extra,
};
#[cfg(not(target_arch = "wasm32"))]
pub use llamacpp::{
    LoadedRouterModelEntry, ModelLifecycleEventKind, ModelLifecycleSseEvent, ModelsSseQuery,
    RouterModelLoadRequest, RouterModelLoadResponse, RouterModelUnloadRequest,
    RouterModelUnloadResponse, StreamControlAction, StreamControlRequest, StreamControlResponse,
    StreamLookupEntry, StreamLookupQuery, StreamLookupResponse, apply_stream_control_action,
    evict_router_model_for_state, handle_chat_completions_control, handle_models_load,
    handle_models_sse, handle_models_unload, handle_streams_lookup, loaded_router_models_for_state,
    lookup_stream_entry, record_active_stream_started, register_controllable_stream,
    set_router_max_loaded_models_for_state, wait_if_stream_paused_or_cancelled,
    wrap_controlled_sse_response,
};
#[cfg(not(target_arch = "wasm32"))]
pub use mcp::{
    HEADER_MCP_SESSION_ID, HEADER_X_MCP_SESSION_ID, HEADER_X_MCP_TOKEN, MSG_MCP_DISABLED,
    MSG_MCP_LOOPBACK_ONLY, MSG_MCP_UNAUTHORIZED_INVALID, MSG_MCP_UNAUTHORIZED_MISSING,
    MSG_MCP_UNIX_SOCKET_ONLY, PATH_MCP, handle_mcp, mcp_routes, set_global_mcp_config,
};
#[cfg(all(not(target_arch = "wasm32"), any(test, debug_assertions)))]
#[doc(hidden)]
pub use ollama::set_web_fetch_fixture_for_state;
#[cfg(not(target_arch = "wasm32"))]
pub use ollama::{
    DEFAULT_OLLAMA_KEEP_ALIVE_SECS, OllamaAliasEntry, apply_ollama_keep_alive_for_state,
    blob_ref_count_for_state, compile_ollama_modelfile, find_ollama_alias_for_state, handle_copy,
    handle_create, handle_delete, handle_experimental_web_fetch, handle_experimental_web_search,
    is_expose_web_enabled_for_state, list_ollama_aliases_for_state, normalize_ollama_tag,
    ollama_flat_error_middleware, ollama_keep_alive_secs_for_state, set_expose_web_for_state,
    set_ollama_keep_alive_secs_for_state, set_web_search_provider_for_state,
};
#[cfg(not(target_arch = "wasm32"))]
pub use rerank::{
    Rerank, RerankDocument, RerankDocumentInput, RerankRequest, RerankResponse, RerankResultItem,
    RerankTemplateStyle, RerankUsage, build_rerank_prefill_super_chunks, execute_rerank,
    handle_rerank, score_rerank_pair,
};
#[cfg(not(target_arch = "wasm32"))]
pub use webhooks::{
    HEADER_WEBHOOK_NONCE, HEADER_WEBHOOK_TIMESTAMP, MAX_WEBHOOK_REPLAY_NONCES,
    ROUTE_INBOUND_WEBHOOK, WEBHOOK_TIMESTAMP_TOLERANCE_SECS, WebhookEventEnvelope, WebhookHub,
    build_quarantined_webhook_envelope, compute_hmac_sha256_bytes, compute_hmac_sha256_hex,
    compute_timestamped_webhook_hmac_hex, current_unix_timestamp_secs, format_github_signature_256,
    format_timestamped_webhook_signature, handle_inbound_webhook, quarantine_tool_output,
    verify_webhook_request_auth, webhook_router_with_hub, webhook_routes,
};
