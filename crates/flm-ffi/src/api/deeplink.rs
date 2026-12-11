#![forbid(unsafe_code)]
//! Rust-owned `flm://` deep-link parsing and validation FFI surface (`L84.I.3`, `L165.A.3`).
//!
//! Validates `flm://chat`, `flm://open`, and `flm://preset` URIs via
//! [`flm_chat::deeplink::parse_flm_deeplink`] using strict preset ID allowlisting,
//! canonical path component validation, and length/control-character bounds without
//! ever invoking a shell.

#[derive(serde::Serialize)]
struct DeeplinkOkWire<T> {
    ok: bool,
    deeplink: T,
}

#[derive(serde::Serialize)]
struct DeeplinkErrWire {
    ok: bool,
    error: String,
}

/// Parses and validates a raw `flm://` deep-link URI string and serializes the result as JSON (`L165.A.3`).
///
/// Returns `{ "ok": true, "deeplink": { "kind": "chat" | "open" | "preset", ... } }` on success,
/// or `{ "ok": false, "error": "..." }` when validation fails.
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn parse_deeplink_json(raw_uri: &str) -> String {
    match flm_chat::deeplink::parse_flm_deeplink(raw_uri) {
        Ok(link) => serde_json::to_string(&DeeplinkOkWire {
            ok: true,
            deeplink: link,
        })
        .unwrap_or_else(|err| {
            tracing::error!(error = %err, "failed serializing DeeplinkOkWire");
            r#"{"ok":false,"error":"failed to serialize deeplink"}"#.to_owned()
        }),
        Err(err) => serde_json::to_string(&DeeplinkErrWire {
            ok: false,
            error: err.to_string(),
        })
        .unwrap_or_else(|ser_err| {
            tracing::error!(error = %ser_err, "failed serializing DeeplinkErrWire");
            r#"{"ok":false,"error":"invalid deeplink"}"#.to_owned()
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_deeplink_json_accepts_valid_routes_and_rejects_injections() {
        let ok_open = parse_deeplink_json("flm://open?file=/workspace/src/main.rs&line=42");
        let parsed: serde_json::Value =
            serde_json::from_str(&ok_open).expect("valid JSON response");
        assert_eq!(
            parsed.get("ok").and_then(serde_json::Value::as_bool),
            Some(true)
        );

        let rejected = parse_deeplink_json("flm://open?file=/workspace/../etc/passwd");
        let parsed_err: serde_json::Value =
            serde_json::from_str(&rejected).expect("valid JSON response");
        assert_eq!(
            parsed_err.get("ok").and_then(serde_json::Value::as_bool),
            Some(false)
        );
    }
}
