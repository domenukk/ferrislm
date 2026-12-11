// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `StateBundle` FFI RPC handlers.
#![cfg(test)]

use flm_ffi::api::state_bundle::{
    StateBundleRpcRequest, StateExportOptions, StateImportPolicy, handle_state_bundle_rpc_json,
};

const INVALID_JSON_INPUT: &str = r#"{"op": "nonexistent_op"}"#;
const MALFORMED_PAYLOAD: &str = "{bad json payload";
const EMPTY_STRING_PAYLOAD: &str = "";

#[test]
fn test_handle_state_bundle_rpc_json_malformed_input() {
    let err_msg = handle_state_bundle_rpc_json(MALFORMED_PAYLOAD)
        .expect_err("Malformed JSON should return Err");
    assert!(
        err_msg.contains("invalid StateBundleRpcRequest"),
        "Expected invalid StateBundleRpcRequest in error: {err_msg}"
    );
}

#[test]
fn test_handle_state_bundle_rpc_json_empty_input() {
    let err_msg = handle_state_bundle_rpc_json(EMPTY_STRING_PAYLOAD)
        .expect_err("Empty payload should return Err");
    assert!(
        err_msg.contains("invalid StateBundleRpcRequest"),
        "Expected invalid StateBundleRpcRequest in error: {err_msg}"
    );
}

#[test]
fn test_handle_state_bundle_rpc_json_unknown_op() {
    let err_msg =
        handle_state_bundle_rpc_json(INVALID_JSON_INPUT).expect_err("Unknown op should return Err");
    assert!(
        err_msg.contains("unknown variant") || err_msg.contains("invalid StateBundleRpcRequest"),
        "Expected variant error: {err_msg}"
    );
}

#[test]
fn test_handle_state_bundle_rpc_json_uninitialized_app_export() {
    let req = StateBundleRpcRequest::Export {
        options: StateExportOptions::default(),
    };
    let payload = serde_json::to_string(&req).unwrap_or_else(|err| {
        panic!("failed to serialize Export request: {err}");
    });

    let err_msg = handle_state_bundle_rpc_json(&payload)
        .expect_err("Export against uninitialized app should cleanly return Err");
    assert!(
        err_msg.contains("AppUninitialized")
            || err_msg.contains("not been initialized")
            || err_msg.contains("not initialized")
            || err_msg.contains("uninitialized"),
        "Expected app uninitialized error: {err_msg}"
    );
}

#[test]
fn test_handle_state_bundle_rpc_json_uninitialized_app_import() {
    let req = StateBundleRpcRequest::Import {
        bytes: vec![0x46, 0x4C, 0x4D, 0x53],
        policy: StateImportPolicy::MergeKeepNewer,
    };
    let payload = serde_json::to_string(&req).unwrap_or_else(|err| {
        panic!("failed to serialize Import request: {err}");
    });

    let err_msg = handle_state_bundle_rpc_json(&payload)
        .expect_err("Import against uninitialized app should cleanly return Err");
    assert!(
        err_msg.contains("AppUninitialized")
            || err_msg.contains("not been initialized")
            || err_msg.contains("not initialized")
            || err_msg.contains("uninitialized"),
        "Expected app uninitialized error: {err_msg}"
    );
}

#[test]
fn test_handle_state_bundle_rpc_json_uninitialized_app_recover() {
    let req = StateBundleRpcRequest::Recover { extra_file: None };
    let payload = serde_json::to_string(&req).unwrap_or_else(|err| {
        panic!("failed to serialize Recover request: {err}");
    });

    let err_msg = handle_state_bundle_rpc_json(&payload)
        .expect_err("Recover against uninitialized app should cleanly return Err");
    assert!(
        err_msg.contains("AppUninitialized")
            || err_msg.contains("not been initialized")
            || err_msg.contains("not initialized")
            || err_msg.contains("uninitialized"),
        "Expected app uninitialized error: {err_msg}"
    );
}
