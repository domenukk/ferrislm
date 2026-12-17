//! Dedicated domain FFI dispatchers and C-ABI entrypoints (`L168.A.2`, `L181.A`).

mod catalogue_rpc;
mod diagnostics_rpc;
pub mod host_platform_rpc;
pub mod webview_bridge;

use std::future::Future;

pub use catalogue_rpc::{
    handle_catalogue_inspect_rpc_json, handle_catalogue_rpc_json, handle_catalogue_search_rpc_json,
};
pub use diagnostics_rpc::{
    handle_diagnostics_rpc_json, handle_system_diagnostics_json, handle_system_telemetry_json,
};
pub use host_platform_rpc::handle_host_platform_rpc_json;
use serde::Deserialize;

use crate::state::{
    FfiThreadTextSlot, last_thread_state_bundle_bytes_ptr, last_thread_text_ptr,
    store_thread_state_bundle_bytes, store_thread_text,
};

const MAX_RETAINED_THREAD_BUFFER_BYTES: usize = 65_536;

/// Runs an async domain RPC future on the current or shared background Tokio runtime (`L168.A.2`).
///
/// # Errors
/// Returns an error string if the runtime cannot be built, the worker panics, or `fut` returns `Err`.
pub fn run_domain_rpc_async<F>(fut: F) -> Result<String, String>
where
    F: Future<Output = Result<String, String>> + Send,
{
    match tokio::runtime::Handle::try_current() {
        Ok(handle) => std::thread::scope(|s| {
            s.spawn(move || handle.block_on(fut))
                .join()
                .map_err(|panic_payload| {
                    let msg = if let Some(s) = panic_payload.downcast_ref::<&str>() {
                        (*s).to_owned()
                    } else if let Some(s) = panic_payload.downcast_ref::<String>() {
                        s.clone()
                    } else {
                        "domain rpc worker thread panicked".to_owned()
                    };
                    tracing::error!(error = %msg, "domain rpc worker thread panicked");
                    msg
                })?
        }),
        Err(err) => {
            tracing::trace!("tokio handle unavailable in run_domain_rpc_async: {err}");
            if let Some(rt) = crate::state::bg_runtime() {
                rt.block_on(fut)
            } else {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|build_err| format!("failed to build tokio runtime: {build_err}"))?;
                rt.block_on(fut)
            }
        }
    }
}

fn cache_domain_result(res: Result<String, String>) -> isize {
    match res {
        Ok(json) => {
            let len = store_thread_text(
                FfiThreadTextSlot::DomainRpcJson,
                json,
                Some(MAX_RETAINED_THREAD_BUFFER_BYTES),
            );
            match isize::try_from(len) {
                Ok(n) => n,
                Err(overflow) => {
                    tracing::warn!(error = %overflow, "domain rpc response exceeded isize::MAX");
                    isize::MAX
                }
            }
        }
        Err(err) => {
            let len = store_thread_text(
                FfiThreadTextSlot::DomainRpcJson,
                err,
                Some(MAX_RETAINED_THREAD_BUFFER_BYTES),
            )
            .max(1);
            match isize::try_from(len) {
                Ok(n) => -n,
                Err(overflow) => {
                    tracing::warn!(error = %overflow, "domain rpc error exceeded isize::MAX");
                    -1
                }
            }
        }
    }
}

unsafe fn read_utf8_payload<'a>(
    ptr: *const u8,
    len: usize,
    fn_name: &str,
) -> Result<&'a str, String> {
    if ptr.is_null() || len == 0 {
        return Ok("");
    }
    // SAFETY: Caller guarantees `ptr` is valid for `len` bytes during this call.
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    std::str::from_utf8(slice).map_err(|err| format!("Invalid UTF-8 passed to {fn_name}: {err}"))
}

/// Returns a pointer to the UTF-8 bytes of the last `flm_ffi_*_dispatch` response or error on the current thread (`L168.A.2`).
#[unsafe(no_mangle)]
pub extern "C" fn flm_ffi_last_domain_rpc_ptr() -> *const u8 {
    last_thread_text_ptr(FfiThreadTextSlot::DomainRpcJson)
}

/// Returns a pointer to the bytes of the last `flm_ffi_export_state_bundle_bytes` archive on the current thread (`L168.A.2`).
#[unsafe(no_mangle)]
pub extern "C" fn flm_ffi_last_state_bundle_bytes_ptr() -> *const u8 {
    last_thread_state_bundle_bytes_ptr()
}

#[derive(Debug, Deserialize)]
struct SlashRpcPayload {
    conv_id: Option<String>,
    command: String,
}

/// Executes a slash command JSON request and returns the serialized [`flm_chat::SlashCommandOutcome`] JSON (`L168.A.2`).
///
/// # Errors
/// Returns an error string if the payload is invalid or slash command execution fails.
pub fn handle_slash_rpc_json(payload: &str) -> Result<String, String> {
    let trimmed = payload.trim();
    if trimmed.is_empty() {
        return Err("Slash command RPC payload must not be empty".to_owned());
    }
    let (conv_id, cmd) = if trimmed.starts_with('{') {
        let parsed: SlashRpcPayload = serde_json::from_str(trimmed)
            .map_err(|e| format!("Invalid slash JSON payload: {e}"))?;
        (
            parsed.conv_id.unwrap_or_else(|| "default".to_owned()),
            parsed.command,
        )
    } else {
        ("default".to_owned(), trimmed.to_owned())
    };
    run_domain_rpc_async(async move {
        crate::api::chat::execute_slash_command_json(conv_id, cmd)
            .await
            .map_err(|e| e.to_string())
    })
}

/// Dispatches a slash command request directly over C-FFI (`L168.A.2`).
///
/// # Safety
/// `req_ptr` must be valid for `req_len` bytes during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_slash_dispatch(req_ptr: *const u8, req_len: usize) -> isize {
    // SAFETY: Caller guarantees `req_ptr` is valid for `req_len` bytes.
    let res = unsafe { read_utf8_payload(req_ptr, req_len, "flm_ffi_slash_dispatch") }
        .and_then(handle_slash_rpc_json);
    cache_domain_result(res)
}

/// Dispatches a model benchmark request directly over C-FFI (`L168.A.2`).
///
/// # Safety
/// `req_ptr` must be valid for `req_len` bytes during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_benchmark_dispatch(req_ptr: *const u8, req_len: usize) -> isize {
    // SAFETY: Caller guarantees `req_ptr` is valid for `req_len` bytes.
    let res = unsafe { read_utf8_payload(req_ptr, req_len, "flm_ffi_benchmark_dispatch") }
        .and_then(|body| {
            if body.trim() == "cancel" || body.contains("\"op\":\"cancel\"") {
                crate::api::benchmark::handle_benchmark_cancel_rpc_json()
            } else {
                crate::api::benchmark::handle_benchmark_run_rpc_json(body)
            }
        });
    cache_domain_result(res)
}

/// Dispatches a catalogue request directly over C-FFI (`L168.A.2`).
///
/// # Safety
/// `req_ptr` must be valid for `req_len` bytes during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_catalogue_dispatch(req_ptr: *const u8, req_len: usize) -> isize {
    // SAFETY: Caller guarantees `req_ptr` is valid for `req_len` bytes.
    let res = unsafe { read_utf8_payload(req_ptr, req_len, "flm_ffi_catalogue_dispatch") }
        .and_then(handle_catalogue_rpc_json);
    cache_domain_result(res)
}

/// Dispatches a conversation request directly over C-FFI (`L168.A.2`).
///
/// # Safety
/// `req_ptr` must be valid for `req_len` bytes during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_conversation_dispatch(
    req_ptr: *const u8,
    req_len: usize,
) -> isize {
    // SAFETY: Caller guarantees `req_ptr` is valid for `req_len` bytes.
    let res = unsafe { read_utf8_payload(req_ptr, req_len, "flm_ffi_conversation_dispatch") }
        .and_then(crate::api::conversation::handle_conversation_rpc_json);
    cache_domain_result(res)
}

/// Dispatches a turn-control request directly over C-FFI (`L168.A.2`).
///
/// # Safety
/// `req_ptr` must be valid for `req_len` bytes during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_turn_control_dispatch(
    req_ptr: *const u8,
    req_len: usize,
) -> isize {
    // SAFETY: Caller guarantees `req_ptr` is valid for `req_len` bytes.
    let res = unsafe { read_utf8_payload(req_ptr, req_len, "flm_ffi_turn_control_dispatch") }
        .and_then(crate::api::chat_turn_control::handle_turn_control_rpc_json);
    cache_domain_result(res)
}

/// Dispatches a diagnostics request directly over C-FFI (`L168.A.2`).
///
/// # Safety
/// `req_ptr` must be valid for `req_len` bytes during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_diagnostics_dispatch(req_ptr: *const u8, req_len: usize) -> isize {
    // SAFETY: Caller guarantees `req_ptr` is valid for `req_len` bytes.
    let res = unsafe { read_utf8_payload(req_ptr, req_len, "flm_ffi_diagnostics_dispatch") }
        .and_then(handle_diagnostics_rpc_json);
    cache_domain_result(res)
}

/// Dispatches a host device bridge request directly over C-FFI (`L168.A.2`).
///
/// # Safety
/// `req_ptr` must be valid for `req_len` bytes during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_device_bridge_dispatch(
    req_ptr: *const u8,
    req_len: usize,
) -> isize {
    // SAFETY: Caller guarantees `req_ptr` is valid for `req_len` bytes.
    let res = unsafe { read_utf8_payload(req_ptr, req_len, "flm_ffi_device_bridge_dispatch") }
        .and_then(crate::api::device_bridge::handle_device_bridge_rpc_json);
    cache_domain_result(res)
}

/// Dispatches a personal assistant request directly over C-FFI (`L168.A.2`).
///
/// # Safety
/// `req_ptr` must be valid for `req_len` bytes during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_personal_assistant_dispatch(
    req_ptr: *const u8,
    req_len: usize,
) -> isize {
    // SAFETY: Caller guarantees `req_ptr` is valid for `req_len` bytes.
    let res = unsafe { read_utf8_payload(req_ptr, req_len, "flm_ffi_personal_assistant_dispatch") }
        .and_then(crate::api::personal_assistant::handle_personal_assistant_rpc_json);
    cache_domain_result(res)
}

/// Dispatches a workspace inspect request directly over C-FFI (`L168.A.2`).
///
/// # Safety
/// `req_ptr` must be valid for `req_len` bytes during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_workspace_inspect_dispatch(
    req_ptr: *const u8,
    req_len: usize,
) -> isize {
    // SAFETY: Caller guarantees `req_ptr` is valid for `req_len` bytes.
    let res = unsafe { read_utf8_payload(req_ptr, req_len, "flm_ffi_workspace_inspect_dispatch") }
        .and_then(crate::api::workspace_inspect::handle_workspace_inspect_rpc_json);
    cache_domain_result(res)
}

/// Dispatches a state bundle request directly over C-FFI (`L168.A.2`).
///
/// # Safety
/// `req_ptr` must be valid for `req_len` bytes during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_state_bundle_dispatch(
    req_ptr: *const u8,
    req_len: usize,
) -> isize {
    // SAFETY: Caller guarantees `req_ptr` is valid for `req_len` bytes.
    let res = unsafe { read_utf8_payload(req_ptr, req_len, "flm_ffi_state_bundle_dispatch") }
        .and_then(crate::api::state_bundle::handle_state_bundle_rpc_json);
    cache_domain_result(res)
}

/// Exports `.flmstate` archive bytes directly over C-FFI (`L168.A.2`).
#[unsafe(no_mangle)]
pub extern "C" fn flm_ffi_export_state_bundle_bytes(
    trajectory_days: i32,
    include_attachments: u8,
    include_box_vfs_workspace: u8,
    include_secrets: u8,
) -> isize {
    let days_opt = u32::try_from(trajectory_days).map_or(None, |d| (d > 0).then_some(d));
    let fut = async move {
        crate::api::state_bundle::export_state_bundle_bytes(
            days_opt,
            include_attachments != 0,
            include_box_vfs_workspace != 0,
            include_secrets != 0,
        )
        .await
        .map_err(|e| e.to_string())
    };
    let res = match tokio::runtime::Handle::try_current() {
        Ok(handle) => std::thread::scope(|s| {
            s.spawn(move || handle.block_on(fut))
                .join()
                .map_err(|_panic| "export_state_bundle_bytes worker panicked".to_owned())?
        }),
        Err(_no_rt) => {
            if let Some(rt) = crate::state::bg_runtime() {
                rt.block_on(fut)
            } else {
                match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt.block_on(fut),
                    Err(e) => Err(format!("failed to build tokio runtime: {e}")),
                }
            }
        }
    };
    match res {
        Ok(bytes) => {
            let len =
                store_thread_state_bundle_bytes(bytes, Some(MAX_RETAINED_THREAD_BUFFER_BYTES));
            match isize::try_from(len) {
                Ok(n) => n,
                Err(overflow) => {
                    tracing::warn!(error = %overflow, "state bundle bytes exceeded isize::MAX");
                    isize::MAX
                }
            }
        }
        Err(err) => cache_domain_result(Err(err)),
    }
}

/// Imports `.flmstate` archive bytes directly over C-FFI (`L168.A.2`).
///
/// # Safety
/// `bytes_ptr` must be valid for `bytes_len` bytes during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_import_state_bundle_bytes(
    bytes_ptr: *const u8,
    bytes_len: usize,
    replace_all: u8,
) -> isize {
    let archive_bytes = if bytes_ptr.is_null() || bytes_len == 0 {
        Vec::new()
    } else {
        // SAFETY: Caller guarantees `bytes_ptr` is valid for `bytes_len` bytes.
        unsafe { std::slice::from_raw_parts(bytes_ptr, bytes_len) }.to_vec()
    };
    let policy_str = if replace_all != 0 {
        "ReplaceAll".to_owned()
    } else {
        "MergeKeepNewer".to_owned()
    };
    let res = run_domain_rpc_async(async move {
        let summary =
            crate::api::state_bundle::import_state_bundle_bytes(archive_bytes, policy_str)
                .await
                .map_err(|e| e.to_string())?;
        serde_json::to_string(&summary).map_err(|e| e.to_string())
    });
    cache_domain_result(res)
}

/// Dispatches a storage analyzer request directly over C-FFI (`L168.A.2`).
///
/// # Safety
/// `req_ptr` must be valid for `req_len` bytes during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_storage_dispatch(req_ptr: *const u8, req_len: usize) -> isize {
    // SAFETY: Caller guarantees `req_ptr` is valid for `req_len` bytes.
    let res = unsafe { read_utf8_payload(req_ptr, req_len, "flm_ffi_storage_dispatch") }
        .and_then(crate::api::storage::handle_storage_rpc_json);
    cache_domain_result(res)
}

/// Dispatches a training studio or `LoRA` fine-tune request directly over C-FFI (`L168.A.2`).
///
/// # Safety
/// `req_ptr` must be valid for `req_len` bytes during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_training_dispatch(req_ptr: *const u8, req_len: usize) -> isize {
    // SAFETY: Caller guarantees `req_ptr` is valid for `req_len` bytes.
    let res = unsafe { read_utf8_payload(req_ptr, req_len, "flm_ffi_training_dispatch") }
        .and_then(crate::api::training::handle_training_rpc_json);
    cache_domain_result(res)
}

/// Dispatches an embedded server / mesh / mobile policy request directly over C-FFI (`L168.A.2`).
///
/// # Safety
/// `req_ptr` must be valid for `req_len` bytes during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_embedded_server_dispatch(
    req_ptr: *const u8,
    req_len: usize,
) -> isize {
    // SAFETY: Caller guarantees `req_ptr` is valid for `req_len` bytes.
    let res = unsafe { read_utf8_payload(req_ptr, req_len, "flm_ffi_embedded_server_dispatch") }
        .and_then(crate::api::embedded_server::handle_embedded_server_rpc_json);
    cache_domain_result(res)
}

#[cfg(test)]
mod tests {
    use super::{
        flm_ffi_catalogue_dispatch, flm_ffi_diagnostics_dispatch, flm_ffi_last_domain_rpc_ptr,
    };

    #[tokio::test]
    async fn test_l168_a2_domain_c_ffi_dispatch_and_state_bundle_bytes_validation() {
        let diag_req = r#"{"op":"count_tokens","text":"Rust FFI direct typed endpoint"}"#;
        // SAFETY: `diag_req` pointer and length are valid for the duration of this call.
        let diag_len = unsafe { flm_ffi_diagnostics_dispatch(diag_req.as_ptr(), diag_req.len()) };
        assert!(diag_len > 0);
        let diag_ptr = flm_ffi_last_domain_rpc_ptr();
        assert!(!diag_ptr.is_null());
        let diag_len_usize = usize::try_from(diag_len).expect("non-negative diag_len");
        // SAFETY: `diag_ptr` is valid for `diag_len_usize` bytes on the current thread.
        let diag_bytes = unsafe { std::slice::from_raw_parts(diag_ptr, diag_len_usize) };
        let diag_json: serde_json::Value = serde_json::from_slice(diag_bytes).expect("valid JSON");
        assert!(
            diag_json
                .get("tokens")
                .and_then(serde_json::Value::as_u64)
                .is_some_and(|t| t >= 4)
        );

        let cat_req = r#"{"op":"parse_turn_routing_directive","pin_model_id":"qwen3-4b"}"#;
        // SAFETY: `cat_req` pointer and length are valid for the duration of this call.
        assert!(unsafe { flm_ffi_catalogue_dispatch(cat_req.as_ptr(), cat_req.len()) } > 0);

        let report_req =
            r#"{"op":"inspect_context_report","max_context_tokens":131072,"supports_tools":true}"#;
        // SAFETY: `report_req` pointer and length are valid for the duration of this call.
        let report_len =
            unsafe { flm_ffi_diagnostics_dispatch(report_req.as_ptr(), report_req.len()) };
        assert!(report_len > 0);

        let drill_req = r#"{"op":"inspect_context_drilldown","target":"code_review","max_context_tokens":131072,"supports_tools":true}"#;
        // SAFETY: `drill_req` pointer and length are valid for the duration of this call.
        let drill_len =
            unsafe { flm_ffi_diagnostics_dispatch(drill_req.as_ptr(), drill_req.len()) };
        assert!(drill_len > 0);

        let invalid_policy_res = crate::api::state_bundle::import_state_bundle_bytes(
            vec![1, 2, 3],
            "InvalidPolicyName".to_owned(),
        )
        .await;
        assert!(matches!(
            invalid_policy_res,
            Err(flm_chat::ChatError::InvalidArgument { .. })
        ));
    }
}
