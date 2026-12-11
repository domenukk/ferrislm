//! Typed failure variants for remote layer-range forwarding (`L148.B.1`).

use thiserror::Error;

/// Typed failure of a remote layer-range forward.
#[derive(Debug, Error)]
pub enum RemoteLayerRangeError {
    /// The configured peer URL is not a valid absolute HTTP(S) URL.
    #[error("invalid layer-range peer URL '{url}': {reason}")]
    InvalidUrl {
        /// The offending URL.
        url: String,
        /// Parser diagnostic.
        reason: String,
    },
    /// The bearer token cannot be encoded as an HTTP header value.
    #[error("layer-range peer bearer token for {url} is not a valid header value: {reason}")]
    InvalidBearerToken {
        /// Peer endpoint.
        url: String,
        /// Encoder diagnostic.
        reason: String,
    },
    /// The pooled HTTP client could not be constructed.
    #[error("building HTTP client for layer-range peer {url}: {source}")]
    ClientBuild {
        /// Peer endpoint.
        url: String,
        /// Underlying client error.
        #[source]
        source: reqwest::Error,
    },
    /// The request could not be sent or the response body could not be read.
    #[error("layer-range request to {url} failed: {source}")]
    Transport {
        /// Peer endpoint.
        url: String,
        /// Underlying transport error.
        #[source]
        source: reqwest::Error,
    },
    /// The peer answered with a non-success status.
    #[error("layer-range peer {url} answered HTTP {status}: {body}")]
    PeerStatus {
        /// Peer endpoint.
        url: String,
        /// HTTP status code.
        status: u16,
        /// Peer error body (truncated to `PEER_ERROR_BODY_MAX_BYTES`).
        body: String,
    },
    /// A required response header is absent.
    #[error("layer-range peer {url} response is missing header '{header}'")]
    MissingHeader {
        /// Peer endpoint.
        url: String,
        /// Header name.
        header: &'static str,
    },
    /// A response header is present but unparsable.
    #[error("layer-range peer {url} response header '{header}' is invalid: {reason}")]
    InvalidHeader {
        /// Peer endpoint.
        url: String,
        /// Header name.
        header: &'static str,
        /// Parser diagnostic.
        reason: String,
    },
    /// The peer returned an activation of a different `[batch_tokens, hidden_size]` shape.
    #[error(
        "layer-range peer {url} returned shape [{got_batch_tokens}, {got_hidden_size}] but [{want_batch_tokens}, {want_hidden_size}] was requested"
    )]
    ShapeMismatch {
        /// Peer endpoint.
        url: String,
        /// Returned `batch_tokens`.
        got_batch_tokens: usize,
        /// Returned `hidden_size`.
        got_hidden_size: usize,
        /// Requested `batch_tokens`.
        want_batch_tokens: usize,
        /// Requested `hidden_size`.
        want_hidden_size: usize,
    },
    /// The peer executed a different layer range than requested.
    #[error(
        "layer-range peer {url} executed [{got_start}, {got_end}) but [{want_start}, {want_end}) was requested"
    )]
    RangeMismatch {
        /// Peer endpoint.
        url: String,
        /// Executed start layer.
        got_start: usize,
        /// Executed end layer.
        got_end: usize,
        /// Requested start layer.
        want_start: usize,
        /// Requested end layer.
        want_end: usize,
    },
    /// Request validation or activation decoding failed.
    #[error(transparent)]
    Engine(#[from] flm_common::Error),
}

impl From<RemoteLayerRangeError> for flm_common::Error {
    fn from(err: RemoteLayerRangeError) -> Self {
        match err {
            RemoteLayerRangeError::ShapeMismatch { .. } => Self::InvalidShape(err.to_string()),
            RemoteLayerRangeError::InvalidUrl { .. }
            | RemoteLayerRangeError::InvalidBearerToken { .. } => Self::Config(err.to_string()),
            RemoteLayerRangeError::Engine(inner) => inner,
            RemoteLayerRangeError::ClientBuild { .. }
            | RemoteLayerRangeError::Transport { .. }
            | RemoteLayerRangeError::PeerStatus { .. }
            | RemoteLayerRangeError::MissingHeader { .. }
            | RemoteLayerRangeError::InvalidHeader { .. }
            | RemoteLayerRangeError::RangeMismatch { .. } => Self::Compute(err.to_string()),
        }
    }
}
