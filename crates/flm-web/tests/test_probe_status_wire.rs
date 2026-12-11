// verification-level: V5
//! Every `WebGpuCapabilityStatus` variant must round-trip through the JSON `WorkerResponse`
//! envelope, including the unit variants that an externally tagged representation could not
//! flatten into the internally tagged `probe_result` message.
#![cfg(test)]
#![cfg(not(target_arch = "wasm32"))]

use flm_web::{WebGpuCapabilityStatus, WorkerResponse};

const KEY_TYPE: &str = "type";
const KEY_STATUS: &str = "status";
const WIRE_PROBE_RESULT: &str = "probe_result";
const LIMITS_REASON: &str = "maxStorageBufferBindingSize below 1 GiB";
const REQUIRED_BYTES: u64 = 4_972_000_000;
const AVAILABLE_BYTES: u64 = 2_000_000_000;
const MODEL_NAME: &str = "edge0-8b";

fn every_status() -> [(WebGpuCapabilityStatus, &'static str); 6] {
    [
        (WebGpuCapabilityStatus::Supported, "supported"),
        (WebGpuCapabilityStatus::MissingWebGpu, "missing_webgpu"),
        (
            WebGpuCapabilityStatus::InsufficientLimits {
                reason: LIMITS_REASON.to_owned(),
            },
            "insufficient_limits",
        ),
        (
            WebGpuCapabilityStatus::QuotaRefused {
                required_bytes: REQUIRED_BYTES,
                available_bytes: AVAILABLE_BYTES,
            },
            "quota_refused",
        ),
        (
            WebGpuCapabilityStatus::PersistenceRefused,
            "persistence_refused",
        ),
        (
            WebGpuCapabilityStatus::ModelMissing {
                model_name: MODEL_NAME.to_owned(),
            },
            "model_missing",
        ),
    ]
}

/// The serde `status` tag and `as_str` are the same single wire name for every
/// variant; the Dart decoder (`gen_worker_protocol.py`) accepts exactly these names.
#[test]
fn serde_status_tag_equals_as_str_for_every_variant() -> Result<(), serde_json::Error> {
    for (status, wire_status) in every_status() {
        assert_eq!(status.as_str(), wire_status);
        let value = serde_json::to_value(&status)?;
        assert_eq!(
            value.get(KEY_STATUS).and_then(serde_json::Value::as_str),
            Some(status.as_str()),
            "{value}"
        );
    }
    Ok(())
}

#[test]
fn every_capability_status_round_trips_through_worker_response() -> Result<(), serde_json::Error> {
    for (status, wire_status) in every_status() {
        let response = WorkerResponse::ProbeResult(status);
        let json = serde_json::to_string(&response)?;
        let value: serde_json::Value = serde_json::from_str(&json)?;
        assert_eq!(
            value.get(KEY_TYPE).and_then(serde_json::Value::as_str),
            Some(WIRE_PROBE_RESULT),
            "{json}"
        );
        assert_eq!(
            value.get(KEY_STATUS).and_then(serde_json::Value::as_str),
            Some(wire_status),
            "{json}"
        );
        let decoded: WorkerResponse = serde_json::from_str(&json)?;
        assert_eq!(decoded, response, "{json}");
    }
    Ok(())
}

#[test]
fn struct_variant_fields_are_flattened_next_to_status() -> Result<(), serde_json::Error> {
    let response = WorkerResponse::ProbeResult(WebGpuCapabilityStatus::QuotaRefused {
        required_bytes: REQUIRED_BYTES,
        available_bytes: AVAILABLE_BYTES,
    });
    let json = serde_json::to_string(&response)?;
    assert_eq!(
        json,
        format!(
            r#"{{"type":"probe_result","status":"quota_refused","required_bytes":{REQUIRED_BYTES},"available_bytes":{AVAILABLE_BYTES}}}"#
        )
    );
    Ok(())
}

#[test]
fn unit_variant_serialises_as_flat_status_object() -> Result<(), serde_json::Error> {
    let json = serde_json::to_string(&WorkerResponse::ProbeResult(
        WebGpuCapabilityStatus::Supported,
    ))?;
    assert_eq!(json, r#"{"type":"probe_result","status":"supported"}"#);
    Ok(())
}
