//! Route paths and network host constants.

#![forbid(unsafe_code)]

/// API route for listing models.
pub const PATH_V1_MODELS: &str = "/v1/models";
/// API route for pulling a model.
pub const PATH_V1_MODELS_PULL: &str = "/v1/models/pull";
/// API route for model by ID.
pub const PATH_V1_MODELS_ID: &str = "/v1/models/{id}";
/// Legacy API route for listing models.
pub const PATH_MODELS: &str = "/models";
/// Legacy API route for model by ID.
pub const PATH_MODELS_ID: &str = "/models/{id}";
/// `OpenAI` chat completions endpoint.
pub const PATH_V1_CHAT_COMPLETIONS: &str = "/v1/chat/completions";
/// Legacy chat completions endpoint.
pub const PATH_CHAT_COMPLETIONS: &str = "/chat/completions";
/// `OpenAI` text completions endpoint.
pub const PATH_V1_COMPLETIONS: &str = "/v1/completions";
/// Legacy text completions endpoint.
pub const PATH_COMPLETIONS: &str = "/completions";
/// `OpenAI` embeddings endpoint.
pub const PATH_V1_EMBEDDINGS: &str = "/v1/embeddings";
/// Legacy embeddings endpoint.
pub const PATH_EMBEDDINGS: &str = "/embeddings";
/// `OpenAI` image generation endpoint (`POST /v1/images/generations`).
pub const PATH_V1_IMAGES_GENERATIONS: &str = "/v1/images/generations";
/// Legacy image generation endpoint (`POST /images/generations`).
pub const PATH_IMAGES_GENERATIONS: &str = "/images/generations";
/// `OpenAI` image editing endpoint (`POST /v1/images/edits`).
pub const PATH_V1_IMAGES_EDITS: &str = "/v1/images/edits";
/// Legacy image editing endpoint (`POST /images/edits`).
pub const PATH_IMAGES_EDITS: &str = "/images/edits";
/// Server liveness health endpoint.
pub const PATH_HEALTH: &str = "/health";
/// Standard Kubernetes liveness endpoint.
pub const PATH_HEALTHZ: &str = "/healthz";
/// Standard Kubernetes readiness endpoint.
pub const PATH_READYZ: &str = "/readyz";
/// Root server status endpoint.
pub const PATH_ROOT: &str = "/";
/// Prometheus metrics scrape endpoint.
pub const PATH_METRICS: &str = "/metrics";
/// Flm stats endpoint.
pub const PATH_V1_FLM_STATS: &str = "/v1/flm/stats";
/// Flm capabilities endpoint.
pub const PATH_V1_FLM_CAPABILITIES: &str = "/v1/flm/capabilities";
/// Flm per-token quotas and usage endpoint.
pub const PATH_V1_FLM_QUOTAS: &str = "/v1/flm/quotas";
/// Flm paired cluster peers live status endpoint (`GET /v1/flm/cluster/peers`, `L162.B.1`).
pub const PATH_V1_FLM_CLUSTER_PEERS: &str = "/v1/flm/cluster/peers";
/// Flm remote layer-range forward endpoint (`docs/design/llama_cpp_parity.md` §2.7, `L148.B.1`);
/// the engine owns the path so server and client cannot drift.
#[cfg(not(target_arch = "wasm32"))]
pub use flm_engine::device::LAYER_RANGE_FORWARD_PATH as PATH_V1_FLM_LAYER_RANGE_FORWARD;
/// Flm persistent binary WebSocket layer-range ring streaming endpoint (`GET /v1/flm/layer-range/stream`).
pub const PATH_V1_FLM_LAYER_RANGE_STREAM: &str = "/v1/flm/layer-range/stream";
/// Flm persistent binary WebSocket direct tail-to-head return endpoint (`GET /v1/flm/layer-range/return`).
pub const PATH_V1_FLM_LAYER_RANGE_RETURN: &str = "/v1/flm/layer-range/return";
/// Flm remote Strata (`qwen4exp`) layer-range shard forward endpoint (`POST /v1/flm/strata-shard/forward`).
pub const PATH_V1_FLM_STRATA_SHARD_FORWARD: &str = "/v1/flm/strata-shard/forward";
/// Flm persistent binary WebSocket Strata shard ring streaming endpoint (`GET /v1/flm/strata-shard/stream`).
pub const PATH_V1_FLM_STRATA_SHARD_STREAM: &str = "/v1/flm/strata-shard/stream";
/// Flm authenticated P2P LAN model shard inventory endpoint (`GET /v1/flm/shards/inventory`).
pub const PATH_V1_FLM_SHARDS_INVENTORY: &str = "/v1/flm/shards/inventory";
/// Flm authenticated P2P LAN model shard byte-range streaming endpoint (`GET /v1/flm/shards/range`).
pub const PATH_V1_FLM_SHARDS_RANGE: &str = "/v1/flm/shards/range";
/// Flm persisted trajectory page endpoint (`?before_index=&limit=`).
pub const PATH_V1_FLM_CONVERSATION_MESSAGES: &str = "/v1/flm/conversations/{id}/messages";
/// Flm persisted full message payload endpoint.
pub const PATH_V1_FLM_CONVERSATION_MESSAGE: &str = "/v1/flm/conversations/{id}/messages/{msg}";
/// Flm conversation fork endpoint (`L158.B.1`).
pub const PATH_V1_FLM_CONVERSATION_FORK: &str = "/v1/flm/conversations/{id}/fork";
/// Flm persisted UI session state endpoint (`GET` / `PUT`).
pub const PATH_V1_FLM_SESSION: &str = "/v1/flm/session";
/// Flm remote slash command evaluation endpoint (`POST /v1/flm/slash`).
pub const PATH_V1_FLM_SLASH: &str = "/v1/flm/slash";
/// Flm WebSocket chat endpoint.
pub const PATH_WS_V1_CHAT: &str = "/ws/v1/chat";
/// Flm status endpoint.
pub const PATH_V1_STATUS: &str = "/v1/status";
/// `LoRA` adapter load endpoint.
pub const PATH_V1_LORA_LOAD: &str = "/v1/lora/load";
/// `LoRA` adapter unload endpoint.
pub const PATH_V1_LORA_UNLOAD: &str = "/v1/lora/unload";
/// `LoRA` adapter list endpoint.
pub const PATH_V1_LORA_LIST: &str = "/v1/lora/list";
/// Flight recorder snapshot endpoint.
pub const PATH_V1_TELEMETRY_FLIGHT_RECORDER: &str = "/v1/telemetry/flight_recorder";
/// Ollama tags endpoint.
pub const PATH_API_TAGS: &str = "/api/tags";
/// Ollama show endpoint.
pub const PATH_API_SHOW: &str = "/api/show";
/// Ollama chat endpoint.
pub const PATH_API_CHAT: &str = "/api/chat";
/// Ollama generate endpoint.
pub const PATH_API_GENERATE: &str = "/api/generate";
/// Ollama version endpoint.
pub const PATH_API_VERSION: &str = "/api/version";
/// Ollama pull endpoint.
pub const PATH_API_PULL: &str = "/api/pull";
/// llama.cpp props endpoint.
pub const PATH_PROPS: &str = "/props";
/// llama.cpp tokenize endpoint.
pub const PATH_TOKENIZE: &str = "/tokenize";
/// llama.cpp detokenize endpoint.
pub const PATH_DETOKENIZE: &str = "/detokenize";
/// llama.cpp completion endpoint.
pub const PATH_COMPLETION: &str = "/completion";
/// llama.cpp slots endpoint.
pub const PATH_SLOTS: &str = "/slots";
/// llama.cpp per-slot action endpoint (`POST /slots/{id}?action=save|restore|erase`, `L137.F.1`).
pub const PATH_SLOTS_ID: &str = "/slots/{id}";
/// `OpenAI` / `llama-server` rerank endpoint (`POST /v1/rerank`, `L137.F.1`).
pub const PATH_V1_RERANK: &str = "/v1/rerank";
/// `OpenAI` / `llama-server` reranking alias endpoint (`POST /v1/reranking`, `L137.F.1`).
pub const PATH_V1_RERANKING: &str = "/v1/reranking";
/// `llama-server` root rerank endpoint (`POST /rerank`, `L137.F.1`).
pub const PATH_RERANK: &str = "/rerank";
/// `llama-server` root reranking alias endpoint (`POST /reranking`, `L137.F.1`).
pub const PATH_RERANKING: &str = "/reranking";
/// `llama-server` Fill-in-the-Middle infill endpoint (`POST /infill`, `L137.F.1`).
pub const PATH_INFILL: &str = "/infill";
/// `OpenAI`-prefixed Fill-in-the-Middle infill alias endpoint (`POST /v1/infill`, `L137.F.1`).
pub const PATH_V1_INFILL: &str = "/v1/infill";
/// `llama-server` chat template rendering endpoint (`POST /apply-template`, `L137.F.1`).
pub const PATH_APPLY_TEMPLATE: &str = "/apply-template";
/// `OpenAI` / `llama-server` chat completions input token count endpoint (`POST /v1/chat/completions/input_tokens`, `L137.F.1`).
pub const PATH_V1_CHAT_COMPLETIONS_INPUT_TOKENS: &str = "/v1/chat/completions/input_tokens";
/// Legacy chat completions input token count endpoint (`POST /chat/completions/input_tokens`, `L137.F.1`).
pub const PATH_CHAT_COMPLETIONS_INPUT_TOKENS: &str = "/chat/completions/input_tokens";
/// `OpenAI` / `llama-server` responses input token count endpoint (`POST /v1/responses/input_tokens`, `L137.F.1`).
pub const PATH_V1_RESPONSES_INPUT_TOKENS: &str = "/v1/responses/input_tokens";
/// Legacy responses input token count endpoint (`POST /responses/input_tokens`, `L137.F.1`).
pub const PATH_RESPONSES_INPUT_TOKENS: &str = "/responses/input_tokens";
/// Anthropic / `llama-server` messages token count endpoint (`POST /v1/messages/count_tokens`, `L137.F.1`).
pub const PATH_V1_MESSAGES_COUNT_TOKENS: &str = "/v1/messages/count_tokens";
/// Legacy messages token count endpoint (`POST /messages/count_tokens`, `L137.F.1`).
pub const PATH_MESSAGES_COUNT_TOKENS: &str = "/messages/count_tokens";
/// `llama-server` `LoRA` adapters list and runtime scale update endpoint (`GET`/`POST /lora-adapters`, `L137.F.1`).
pub const PATH_LORA_ADAPTERS: &str = "/lora-adapters";
/// `llama-server` router-mode model load endpoint (`POST /models/load`, `L137.F.2`).
pub const PATH_MODELS_LOAD: &str = "/models/load";
/// `OpenAI`-prefixed router-mode model load alias (`POST /v1/models/load`, `L137.F.2`).
pub const PATH_V1_MODELS_LOAD: &str = "/v1/models/load";
/// `llama-server` router-mode model unload endpoint (`POST /models/unload`, `L137.F.2`).
pub const PATH_MODELS_UNLOAD: &str = "/models/unload";
/// `OpenAI`-prefixed router-mode model unload alias (`POST /v1/models/unload`, `L137.F.2`).
pub const PATH_V1_MODELS_UNLOAD: &str = "/v1/models/unload";
/// `llama-server` router-mode model lifecycle SSE stream endpoint (`GET /models/sse`, `L137.F.2`).
pub const PATH_MODELS_SSE: &str = "/models/sse";
/// `OpenAI`-prefixed router-mode model lifecycle SSE alias (`GET /v1/models/sse`, `L137.F.2`).
pub const PATH_V1_MODELS_SSE: &str = "/v1/models/sse";
/// `llama-server` resumable stream lookup endpoint (`GET /v1/streams/lookup`, `L137.F.2`).
pub const PATH_V1_STREAMS_LOOKUP: &str = "/v1/streams/lookup";
/// `llama-server` resumable stream alias endpoint (`GET /v1/stream`, `L137.F.2`).
pub const PATH_V1_STREAM: &str = "/v1/stream";
/// `llama-server` active stream control endpoint (`POST /v1/chat/completions/control`, `L137.F.2`).
pub const PATH_V1_CHAT_COMPLETIONS_CONTROL: &str = "/v1/chat/completions/control";
/// Legacy active stream control endpoint (`POST /chat/completions/control`, `L137.F.2`).
pub const PATH_CHAT_COMPLETIONS_CONTROL: &str = "/chat/completions/control";
/// Ollama running models and VRAM residency endpoint (`GET /api/ps`, `L137.F.2`).
pub const PATH_API_PS: &str = "/api/ps";
/// Ollama `Modelfile` compilation and alias registration endpoint (`POST /api/create`, `L137.F.2`).
pub const PATH_API_CREATE: &str = "/api/create";
/// Ollama model alias copy endpoint (`POST /api/copy`, `L137.F.2`).
pub const PATH_API_COPY: &str = "/api/copy";
/// Ollama model alias deletion endpoint (`DELETE /api/delete`, `L137.F.2`).
pub const PATH_API_DELETE: &str = "/api/delete";
/// Ollama batch embeddings endpoint (`POST /api/embed`, `L137.F.2`).
pub const PATH_API_EMBED: &str = "/api/embed";
/// Ollama legacy embeddings endpoint (`POST /api/embeddings`, `L137.F.2`).
pub const PATH_API_EMBEDDINGS: &str = "/api/embeddings";
/// Policy-gated Ollama experimental web search endpoint (`POST /api/experimental/web_search`, `L137.F.2`).
pub const PATH_API_EXPERIMENTAL_WEB_SEARCH: &str = "/api/experimental/web_search";
/// Policy-gated Ollama experimental web fetch endpoint (`POST /api/experimental/web_fetch`, `L137.F.2`).
pub const PATH_API_EXPERIMENTAL_WEB_FETCH: &str = "/api/experimental/web_fetch";
/// Device-fit ranked model recommendations endpoint (`GET /v1/flm/recommendations`, `L137.F.2`).
pub const PATH_V1_FLM_RECOMMENDATIONS: &str = "/v1/flm/recommendations";
/// Localhost hostname string.
pub const HOST_LOCALHOST: &str = "localhost";
/// Local IPv4 origin URL.
pub const ORIGIN_LOCAL_IPV4: &str = "http://127.0.0.1";
/// Localhost origin URL.
pub const ORIGIN_LOCALHOST: &str = "http://localhost";
/// IPv6 loopback address string.
pub const HOST_IPV6_LOOPBACK: &str = "::1";
/// IPv6 bracketed loopback string.
pub const HOST_IPV6_LOOPBACK_BRACKETED: &str = "[::1]";
/// Localhost IPv6 origin URL.
pub const ORIGIN_LOCAL_IPV6: &str = "http://[::1]";
