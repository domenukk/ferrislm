//! Server-Sent Events framing markers and constants.

#![forbid(unsafe_code)]

/// SSE data payload prefix.
pub const SSE_DATA_PREFIX: &str = "data: ";
/// SSE terminal stream payload marker.
pub const SSE_DONE_PAYLOAD: &str = "[DONE]";
/// Complete SSE terminal stream event frame.
pub const SSE_DONE_MARKER: &str = "data: [DONE]\n\n";
/// Complete SSE keepalive comment event frame.
pub const SSE_KEEPALIVE_MARKER: &str = ": keepalive\n\n";
/// SSE keepalive comment text.
pub const SSE_KEEPALIVE_COMMENT: &str = "keepalive";
