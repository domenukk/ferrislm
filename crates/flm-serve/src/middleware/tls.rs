//! TLS configuration and transport security enforcement.
//!
//! Enforces `docs/design/serve.md` §16.7 and TODO L14.20:
//! - Plain `http://` and `ws://` to non-loopback hosts are refused unless
//!   `--allow-insecure-transport` is explicitly enabled.
//! - Loopback interfaces (`127.0.0.1`, `localhost`, `::1`) are permitted for plaintext local traffic.

#![forbid(unsafe_code)]

pub use crate::config::{extract_host_from_url, validate_transport_url};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_transport_url_loopback_allowed() {
        assert!(validate_transport_url("http://127.0.0.1:8080/v1", false).is_ok());
        assert!(validate_transport_url("http://localhost:8080/v1", false).is_ok());
        assert!(validate_transport_url("http://[::1]:8080/v1", false).is_ok());
        assert!(validate_transport_url("ws://127.0.0.1:8080/ws/v1/chat", false).is_ok());
    }

    #[test]
    fn test_validate_transport_url_https_allowed() {
        assert!(validate_transport_url("https://api.remote.com/v1", false).is_ok());
        assert!(validate_transport_url("wss://api.remote.com/ws/v1/chat", false).is_ok());
    }

    #[test]
    fn test_validate_transport_url_non_loopback_insecure_refused() {
        let err = validate_transport_url("http://192.168.1.50:8080/v1", false);
        assert!(err.is_err());

        let err2 = validate_transport_url("http://api.remote.com/v1", false);
        assert!(err2.is_err());
    }

    #[test]
    fn test_validate_transport_url_non_loopback_with_flag() {
        assert!(validate_transport_url("http://192.168.1.50:8080/v1", true).is_ok());
    }
}
