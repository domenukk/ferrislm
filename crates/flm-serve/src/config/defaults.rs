//! Default values and limits for server configuration.
//!
//! Enforces AGENTS.md §4: all limits, timeouts, and defaults are defined as named constants.

#![forbid(unsafe_code)]

/// Default host to bind to. Loopback is default for security per `docs/design/serve.md` §16.7.
pub const DEFAULT_HOST: &str = "127.0.0.1";

/// Default listen port for HTTP service.
pub const DEFAULT_PORT: u16 = 8080;

/// Default maximum allowed HTTP request body size (2 MiB per `docs/design/serve.md` §16.7: `MAX_BODY_BYTES`).
pub const DEFAULT_MAX_BODY_BYTES: usize = 2 * 1024 * 1024;

/// Default maximum HTTP header count (100).
pub const DEFAULT_MAX_HEADER_COUNT: usize = 100;

/// Default maximum HTTP header total byte size (16 KiB).
pub const DEFAULT_MAX_HEADER_BYTES: usize = 16 * 1024;

/// Default maximum chat messages per request (1024).
pub const DEFAULT_MAX_CHAT_MESSAGES: usize = 1024;

/// Default maximum prompt token count (`131_072`, matching `flm_serve` remote agent context window).
pub const DEFAULT_MAX_PROMPT_TOKENS: usize = 131_072;

/// Default maximum new tokens for generation if unspecified (128).
pub const DEFAULT_MAX_TOKENS: usize = 128;

/// Default server-side clamp cap for `max_tokens` (2048).
pub const DEFAULT_MAX_TOKENS_CAP: usize = 2048;

/// Default temperature for generation if unspecified (1.0).
pub const DEFAULT_TEMPERATURE: f32 = 1.0;

/// Default connection read timeout duration (30 seconds).
pub const DEFAULT_READ_TIMEOUT_SECS: u64 = 30;

/// Default connection write timeout duration (30 seconds).
pub const DEFAULT_WRITE_TIMEOUT_SECS: u64 = 30;

/// Default request wall-clock generation cap (120 seconds).
pub const DEFAULT_REQUEST_TIMEOUT_SECS: u64 = 120;

/// Default max concurrent active sessions (4).
pub const DEFAULT_MAX_SESSIONS: usize = 4;

/// Default max queue depth before admission rejects with 429 (16).
pub const DEFAULT_MAX_QUEUE_DEPTH: usize = 16;

/// Default session idle time-to-live before eviction (600 seconds / 10 minutes).
pub const DEFAULT_SESSION_IDLE_TTL_SECS: u64 = 600;

/// Default stats frame broadcast cadence in Hertz (4 Hz).
pub const DEFAULT_STATS_HZ: u32 = 4;

/// Server-Sent Events keepalive ping interval (15 seconds).
pub const DEFAULT_SSE_KEEPALIVE_SECS: u64 = 15;

/// Default buffer capacity for streaming response mpsc channels (64 items).
pub const DEFAULT_STREAM_CHANNEL_CAPACITY: usize = 64;

/// Default rate limit requests per minute if enabled (600 rpm).
pub const DEFAULT_RATE_LIMIT_RPM: u32 = 600;

/// Default rate limit burst capacity (60).
pub const DEFAULT_RATE_LIMIT_BURST: u32 = 60;

/// Default for whether local OS user is trusted on Unix Domain Socket without bearer token (true).
pub const DEFAULT_UNIX_SOCKET_TRUST_LOCAL_USER: bool = true;

/// Default minimum chunk size in tokens for prompt cache reuse (`0` disables, `L145.A.1`).
pub const DEFAULT_CACHE_REUSE_MIN_TOKENS: usize = 0;
