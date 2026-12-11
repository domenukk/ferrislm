//! CORS policy configuration and middleware layer.
//!
//! Enforces `docs/design/serve.md` §16.7 (`L84.A.7`):
//! - Default (empty `cors_origins`): only the loopback origins
//!   [`names::ORIGIN_LOCAL_IPV4`], [`names::ORIGIN_LOCALHOST`] and [`names::ORIGIN_LOCAL_IPV6`]
//!   are allowed, regardless of whether an API key is configured.
//! - Wildcard (`Any`) is emitted ONLY when the operator explicitly lists
//!   [`names::CORS_ALLOW_ALL`] AND no API key (primary or named) is configured; credentials are
//!   never allowed together with a wildcard (`tower_http` default `allow_credentials(false)`).
//! - Otherwise the explicit origin allowlist is used verbatim. A wildcard entry listed together
//!   with an API key is warned about and skipped; if nothing valid remains, the loopback
//!   allowlist applies.

#![forbid(unsafe_code)]

use axum::http::{HeaderName, HeaderValue, Method, request::Parts};
use tower_http::cors::{AllowOrigin, Any, CorsLayer};

use crate::{config::ServeConfig, names};

#[derive(Debug, Clone, PartialEq, Eq)]
enum AllowedOriginPolicy {
    AllowAny,
    Loopback,
    AllowList(Vec<HeaderValue>),
}

/// Returns `true` iff `origin` is a strict loopback HTTP/HTTPS origin
/// (`http[s]://localhost[:port]`, `http[s]://127.0.0.1[:port]`, or `http[s]://[::1][:port]`)
/// with no userinfo, path, query, fragment, or suffix spoofing (`SEC-F3`).
#[must_use]
fn is_loopback_origin(origin: &str) -> bool {
    let Some(rest) = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"))
    else {
        return false;
    };
    let host_port = if let Some(after_v6) = rest.strip_prefix("[::1]") {
        after_v6
    } else if let Some(after_v4) = rest.strip_prefix("127.0.0.1") {
        after_v4
    } else if let Some(after_lh) = rest.strip_prefix("localhost") {
        after_lh
    } else {
        return false;
    };
    if host_port.is_empty() {
        return true;
    }
    let Some(port_str) = host_port.strip_prefix(':') else {
        return false;
    };
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    port_str.parse::<u16>().is_ok_and(|port| port > 0)
}

fn resolve_allowed_origins(config: &ServeConfig, log_warnings: bool) -> AllowedOriginPolicy {
    let has_api_key = config.has_api_key_auth();
    let explicit_wildcard = config
        .cors_origins
        .iter()
        .any(|origin| origin == names::CORS_ALLOW_ALL);

    if explicit_wildcard && !has_api_key {
        return AllowedOriginPolicy::AllowAny;
    }

    let mut origins = Vec::with_capacity(config.cors_origins.len());
    for origin in &config.cors_origins {
        if origin == names::CORS_ALLOW_ALL {
            if log_warnings {
                tracing::warn!("Ignoring wildcard CORS origin '*' because API key is enabled");
            }
            continue;
        }
        match HeaderValue::try_from(origin.as_str()) {
            Ok(val) => origins.push(val),
            Err(e) => {
                if log_warnings {
                    tracing::warn!("Invalid CORS origin '{origin}': {e}");
                }
            }
        }
    }
    if origins.is_empty() {
        return AllowedOriginPolicy::Loopback;
    }
    AllowedOriginPolicy::AllowList(origins)
}

/// Return `true` iff a WebSocket upgrade `Origin` header is permitted under [`ServeConfig`] (`SEC-F3`).
///
/// Non-browser clients omitting `Origin` (`None`) are permitted; when `Origin` is present, it
/// must match the exact origin allowlist policy enforced by [`cors_layer`].
#[must_use]
pub fn is_allowed_ws_origin(config: &ServeConfig, origin: Option<&HeaderValue>) -> bool {
    let Some(origin_val) = origin else {
        return true;
    };
    let Ok(origin_str) = origin_val.to_str() else {
        return false;
    };
    if origin_str.trim().is_empty() {
        return false;
    }
    match resolve_allowed_origins(config, false) {
        AllowedOriginPolicy::AllowAny => true,
        AllowedOriginPolicy::Loopback => is_loopback_origin(origin_str),
        AllowedOriginPolicy::AllowList(allowed) => {
            allowed.iter().any(|candidate| candidate == origin_val)
        }
    }
}

/// Construct a [`CorsLayer`] conforming to the security policy in [`ServeConfig`].
pub fn cors_layer(config: &ServeConfig) -> CorsLayer {
    let req_id_hdr = HeaderName::from_static(names::HEADER_X_REQUEST_ID);
    let retry_after_hdr = HeaderName::from_static(names::HEADER_RETRY_AFTER);
    let session_hdr = HeaderName::from_static(names::HEADER_FLM_SESSION);
    let cached_tokens_hdr = HeaderName::from_static(names::HEADER_FLM_CACHED_TOKENS);
    let completion_id_hdr = HeaderName::from_static(crate::api::replay_hub::HEADER_COMPLETION_ID);
    let stream_id_hdr = HeaderName::from_static(crate::api::replay_hub::HEADER_STREAM_ID);
    let last_event_id_hdr = HeaderName::from_static(crate::api::replay_hub::HEADER_LAST_EVENT_ID);

    let base_layer = CorsLayer::new()
        .allow_methods([
            Method::GET,
            Method::POST,
            Method::PUT,
            Method::OPTIONS,
            Method::DELETE,
        ])
        .allow_headers(tower_http::cors::AllowHeaders::mirror_request())
        .expose_headers([
            req_id_hdr,
            retry_after_hdr,
            session_hdr,
            cached_tokens_hdr,
            completion_id_hdr,
            stream_id_hdr,
            last_event_id_hdr,
        ]);

    match resolve_allowed_origins(config, true) {
        AllowedOriginPolicy::AllowAny => base_layer.allow_origin(Any),
        AllowedOriginPolicy::Loopback => base_layer.allow_origin(AllowOrigin::predicate(
            |origin: &HeaderValue, _parts: &Parts| origin.to_str().is_ok_and(is_loopback_origin),
        )),
        AllowedOriginPolicy::AllowList(origins) => base_layer.allow_origin(origins),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth_keys::NamedApiKey;

    #[test]
    fn test_is_allowed_ws_origin_matches_cors_policy() {
        let default_cfg = ServeConfig::default();
        assert!(is_allowed_ws_origin(&default_cfg, None));
        assert!(is_allowed_ws_origin(
            &default_cfg,
            Some(&HeaderValue::from_static(names::ORIGIN_LOCALHOST))
        ));
        assert!(is_allowed_ws_origin(
            &default_cfg,
            Some(&HeaderValue::from_static(names::ORIGIN_LOCAL_IPV4))
        ));
        assert!(is_allowed_ws_origin(
            &default_cfg,
            Some(&HeaderValue::from_static(names::ORIGIN_LOCAL_IPV6))
        ));
        assert!(!is_allowed_ws_origin(
            &default_cfg,
            Some(&HeaderValue::from_static("https://evil.example"))
        ));
        assert!(!is_allowed_ws_origin(
            &default_cfg,
            Some(&HeaderValue::from_static("null"))
        ));
        assert!(!is_allowed_ws_origin(
            &default_cfg,
            Some(&HeaderValue::from_static(""))
        ));
        let non_utf8 = HeaderValue::from_bytes(&[0xFF, 0xFE]).expect("header bytes");
        assert!(!is_allowed_ws_origin(&default_cfg, Some(&non_utf8)));

        let wildcard_open = ServeConfig {
            cors_origins: vec![names::CORS_ALLOW_ALL.to_owned()],
            ..ServeConfig::default()
        };
        assert!(is_allowed_ws_origin(
            &wildcard_open,
            Some(&HeaderValue::from_static("https://evil.example"))
        ));

        let wildcard_with_key = ServeConfig {
            api_key: Some("secret-ws-key".to_owned()),
            cors_origins: vec![names::CORS_ALLOW_ALL.to_owned()],
            ..ServeConfig::default()
        };
        assert!(!is_allowed_ws_origin(
            &wildcard_with_key,
            Some(&HeaderValue::from_static("https://evil.example"))
        ));
        assert!(is_allowed_ws_origin(
            &wildcard_with_key,
            Some(&HeaderValue::from_static(names::ORIGIN_LOCALHOST))
        ));

        let named_key = NamedApiKey::generate("ws-client", 77).expect("generate key");
        let wildcard_with_named = ServeConfig {
            named_api_keys: vec![named_key],
            cors_origins: vec![names::CORS_ALLOW_ALL.to_owned()],
            ..ServeConfig::default()
        };
        assert!(!is_allowed_ws_origin(
            &wildcard_with_named,
            Some(&HeaderValue::from_static("https://evil.example"))
        ));

        let custom_allowlist = ServeConfig {
            cors_origins: vec!["https://app.trusted.test".to_owned()],
            ..ServeConfig::default()
        };
        assert!(is_allowed_ws_origin(
            &custom_allowlist,
            Some(&HeaderValue::from_static("https://app.trusted.test"))
        ));
        assert!(!is_allowed_ws_origin(
            &custom_allowlist,
            Some(&HeaderValue::from_static(names::ORIGIN_LOCALHOST))
        ));
    }

    #[tokio::test]
    async fn test_cors_layer_allows_put_and_exposes_completion_id() {
        use axum::{
            Router,
            body::Body,
            http::{Request, StatusCode, header},
            routing::put,
        };
        use tower::ServiceExt;

        let app = Router::new()
            .route("/v1/config", put(|| async { StatusCode::OK }))
            .layer(cors_layer(&ServeConfig::default()));

        let preflight = Request::builder()
            .method(Method::OPTIONS)
            .uri("/v1/config")
            .header(header::ORIGIN, names::ORIGIN_LOCALHOST)
            .header(header::ACCESS_CONTROL_REQUEST_METHOD, "PUT")
            .body(Body::empty())
            .expect("preflight request");
        let preflight_resp = app.clone().oneshot(preflight).await.expect("response");
        let allow_methods = match preflight_resp
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_METHODS)
        {
            Some(v) => match v.to_str() {
                Ok(s) => s,
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "non-ASCII access-control-allow-methods header in CORS test"
                    );
                    ""
                }
            },
            None => "",
        };
        assert!(
            allow_methods.contains("PUT"),
            "expected PUT in allow_methods, got: {allow_methods}"
        );

        let actual = Request::builder()
            .method(Method::PUT)
            .uri("/v1/config")
            .header(header::ORIGIN, names::ORIGIN_LOCALHOST)
            .body(Body::empty())
            .expect("put request");
        let actual_resp = app.oneshot(actual).await.expect("response");
        let expose_headers = match actual_resp
            .headers()
            .get(header::ACCESS_CONTROL_EXPOSE_HEADERS)
        {
            Some(v) => match v.to_str() {
                Ok(s) => s.to_ascii_lowercase(),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "non-ASCII access-control-expose-headers header in CORS test"
                    );
                    String::new()
                }
            },
            None => String::new(),
        };
        assert!(
            expose_headers.contains(crate::api::replay_hub::HEADER_COMPLETION_ID),
            "expected completion id in expose_headers, got: {expose_headers}"
        );
    }

    #[test]
    fn test_loopback_origin_allows_arbitrary_ports_and_rejects_spoofing() {
        let default_cfg = ServeConfig::default();
        for allowed in [
            "http://127.0.0.1",
            "http://127.0.0.1:8085",
            "https://127.0.0.1:8443",
            "http://localhost",
            "http://localhost:3000",
            "http://[::1]",
            "http://[::1]:18089",
        ] {
            let hdr = HeaderValue::from_str(allowed).expect("valid header");
            assert!(
                is_allowed_ws_origin(&default_cfg, Some(&hdr)),
                "expected loopback origin '{allowed}' to be allowed"
            );
        }
        for rejected in [
            "http://localhost.evil.com",
            "http://127.0.0.1.evil.com",
            "http://127.0.0.1@evil.com",
            "http://127.0.0.1:0",
            "http://127.0.0.1:99999",
            "http://127.0.0.1:8085/path",
            "ftp://127.0.0.1:8085",
            "https://evil.example",
        ] {
            let hdr = HeaderValue::from_str(rejected).expect("valid header");
            assert!(
                !is_allowed_ws_origin(&default_cfg, Some(&hdr)),
                "expected spoofed/non-loopback origin '{rejected}' to be rejected"
            );
        }
    }
}
