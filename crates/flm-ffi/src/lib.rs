#![doc = include_str!("../README.md")]

pub mod api;
pub mod coalesce;
pub mod domain_ffi;
mod domain_ffi_wire;
#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "flutter_rust_bridge generated glue"
    )
)]
#[cfg_attr(
    all(),
    expect(
        unused_qualifications,
        unreachable_pub,
        let_underscore_drop,
        clippy::unwrap_used,
        clippy::unreachable,
        clippy::cast_sign_loss,
        clippy::semicolon_if_nothing_returned,
        clippy::undocumented_unsafe_blocks,
        clippy::cast_lossless,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::use_self,
        clippy::unimplemented,
        clippy::significant_drop_tightening,
        clippy::redundant_pub_crate,
        clippy::match_same_arms,
        clippy::unreadable_literal,
        clippy::redundant_else,
        clippy::default_trait_access,
        reason = "flutter_rust_bridge generated glue"
    )
)]
mod frb_generated;
pub mod jni_wakeup_bridge;
pub mod log_layer;
pub mod mount;
pub mod names;
pub mod state;
pub mod termux_ffi_bridge;
pub mod wire_event;

pub use api::*;
pub use coalesce::{
    CoalesceMetrics, DEGENERACY_NGRAM_WINDOW, MAX_ALLOWED_FIVE_GRAM_REPEATS, StreamCoalescer,
    Utf8Detokenizer, max_ngram_repetitions, verify_non_degenerate_five_gram_decode,
};
pub use domain_ffi::*;
pub use flm_config::security::{normalize_path, sanitize_path, validate_store_dir};
pub use flm_markdown::ffi::{
    flm_ffi_classify_ascii_art, flm_ffi_dispose_markdown_stream, flm_ffi_expand_inline_math,
    flm_ffi_extract_reader_markdown, flm_ffi_highlight_source_file, flm_ffi_last_markdown_json_ptr,
    flm_ffi_parse_latex_ast, flm_ffi_parse_markdown_ast, flm_ffi_parse_markdown_streaming_ast,
    flm_ffi_parse_markdown_streaming_delta,
};
pub use jni_wakeup_bridge::*;
pub use log_layer::FfiTracingLayer;
pub use mount::*;
pub use names::*;
use state::{
    FfiThreadTextSlot, evict_current_thread_vad_state, last_thread_text_ptr, store_thread_text,
    with_thread_vad_state,
};
pub use state::{
    get_app, get_local_backend, get_or_init_headless_app, reset_app, run_boundary_async,
    run_boundary_sync, set_app, set_custom_backend, set_local_backend,
};
pub use termux_ffi_bridge::*;
pub use wire_event::WireTurnEvent;

/// Probes host hardware and caches the JSON representation in per-thread storage, returning UTF-8 byte length (`L84.I.2`).
#[unsafe(no_mangle)]
pub extern "C" fn flm_ffi_probe_hardware() -> usize {
    store_thread_text(
        FfiThreadTextSlot::HardwareProbeJson,
        probe_hardware_json(),
        None,
    )
}

/// Returns a pointer to the UTF-8 bytes of the last hardware probe JSON string on the current thread (`L84.I.2`).
#[unsafe(no_mangle)]
pub extern "C" fn flm_ffi_last_hardware_probe_ptr() -> *const u8 {
    last_thread_text_ptr(FfiThreadTextSlot::HardwareProbeJson)
}

/// Dispatches a JSON-encoded SSH Vault / VCS request (`L127`).
///
/// Supports `schema`, `parse_remote`, `resolve_transport`, `list`, `generate_ed25519`,
/// `import_private_key`, `delete_key`, and `set_transport_mode` via `flm-vcs` + `flm-config`,
/// caching the JSON response in per-thread storage and returning its UTF-8 byte length.
///
/// # Safety
/// `req_ptr` must be a valid pointer to `req_len` bytes of UTF-8 text for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_ssh_vault_dispatch(req_ptr: *const u8, req_len: usize) -> usize {
    let request_body = if req_ptr.is_null() || req_len == 0 {
        EMPTY_OBJECT_JSON
    } else {
        // SAFETY: Caller guarantees `req_ptr` is valid for `req_len` bytes during this call.
        let slice = unsafe { std::slice::from_raw_parts(req_ptr, req_len) };
        match std::str::from_utf8(slice) {
            Ok(valid) => valid,
            Err(err) => {
                tracing::warn!(
                    target: TARGET_FLM_FFI,
                    error = %err,
                    "Invalid UTF-8 passed to flm_ffi_ssh_vault_dispatch"
                );
                let err_json = flm_vcs::to_ssh_rpc_json(&flm_vcs::SshVaultErrorResponse::simple(
                    format!("Invalid UTF-8 in SSH vault request: {err}"),
                ));
                return store_thread_text(FfiThreadTextSlot::SshVaultJson, err_json, None);
            }
        }
    };
    store_thread_text(
        FfiThreadTextSlot::SshVaultJson,
        ssh_vault_dispatch_json(request_body),
        None,
    )
}

/// Returns a pointer to the UTF-8 bytes of the last SSH Vault JSON response on the current thread.
#[unsafe(no_mangle)]
pub extern "C" fn flm_ffi_last_ssh_vault_ptr() -> *const u8 {
    last_thread_text_ptr(FfiThreadTextSlot::SshVaultJson)
}

/// Resets and evicts the calling thread's [`flm_chat::vad::AcousticVadState`] detector (`L127.C.1`, `[S-04]`).
#[unsafe(no_mangle)]
pub extern "C" fn flm_ffi_vad_reset() {
    evict_current_thread_vad_state();
}

/// Processes a raw little-endian PCM16 frame through the Rust [`flm_chat::vad::AcousticVadState`] detector (`L127.C.1`).
///
/// Caches the serialized [`flm_chat::vad::VadFrameMetrics`] JSON in per-thread storage
/// and returns its UTF-8 byte length.
///
/// # Safety
/// `pcm_ptr` must be a valid pointer to `pcm_len` bytes for the duration of this call (or null when `pcm_len == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_vad_process_pcm16(
    pcm_ptr: *const u8,
    pcm_len: usize,
    sample_rate_hz: u32,
    frame_duration_ms: u32,
    tts_active: u8,
) -> usize {
    let pcm_slice: &[u8] = if pcm_ptr.is_null() || pcm_len == 0 {
        &[]
    } else {
        // SAFETY: Caller guarantees `pcm_ptr` is valid for `pcm_len` bytes during this call.
        unsafe { std::slice::from_raw_parts(pcm_ptr, pcm_len) }
    };
    let duration_opt = (frame_duration_ms > 0).then_some(frame_duration_ms);
    let tts_opt = Some(tts_active != 0);
    let metrics = with_thread_vad_state(|vad| {
        if sample_rate_hz > 0 {
            vad.config.sample_rate_hz = sample_rate_hz;
        }
        vad.process_pcm16_le_bytes(pcm_slice, duration_opt, tts_opt)
    });
    let json = match serde_json::to_string(&metrics) {
        Ok(s) => s,
        Err(err) => {
            tracing::warn!(error = %err, "Failed to serialize VadFrameMetrics JSON");
            String::new()
        }
    };
    store_thread_text(FfiThreadTextSlot::VadMetricsJson, json, None)
}

/// Returns a pointer to the UTF-8 bytes of the last serialized [`flm_chat::vad::VadFrameMetrics`] JSON on the current thread.
#[unsafe(no_mangle)]
pub extern "C" fn flm_ffi_last_vad_metrics_ptr() -> *const u8 {
    last_thread_text_ptr(FfiThreadTextSlot::VadMetricsJson)
}

/// Sanitizes raw assistant text for speech synthesis (`L150.E.3`).
///
/// Strips `<think>`, `<SYSTEM>`, `<flm-artifact>`, fenced code blocks, and markdown formatting
/// via [`crate::api::diagnostics::clean_text_for_speech`], caching the cleaned UTF-8 string in
/// per-thread storage and returning its byte length.
///
/// # Safety
/// `raw_ptr` must be a valid pointer to `raw_len` bytes of UTF-8 text for the duration of this call
/// (or null when `raw_len == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_clean_text_for_speech(
    raw_ptr: *const u8,
    raw_len: usize,
) -> usize {
    let input_text: &str = if raw_ptr.is_null() || raw_len == 0 {
        ""
    } else {
        // SAFETY: Caller guarantees `raw_ptr` is valid for `raw_len` bytes during this call.
        let slice = unsafe { std::slice::from_raw_parts(raw_ptr, raw_len) };
        match std::str::from_utf8(slice) {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!(error = %err, "Invalid UTF-8 passed to flm_ffi_clean_text_for_speech");
                ""
            }
        }
    };
    store_thread_text(
        FfiThreadTextSlot::CleanedSpeech,
        clean_text_for_speech(input_text),
        None,
    )
}

/// Returns a pointer to the UTF-8 bytes of the last sanitized speech string on the current thread (`L150.E.3`).
#[unsafe(no_mangle)]
pub extern "C" fn flm_ffi_last_cleaned_speech_ptr() -> *const u8 {
    last_thread_text_ptr(FfiThreadTextSlot::CleanedSpeech)
}

/// Counts tokens for a UTF-8 text slice using the Rust `flm-tokenizer` BPE pre-tokenizer (`L150.D.1`).
///
/// # Safety
/// `text_ptr` must be a valid pointer to `text_len` bytes of UTF-8 text for the duration of this call
/// (or null when `text_len == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_count_tokens(text_ptr: *const u8, text_len: usize) -> u32 {
    if text_ptr.is_null() || text_len == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees `text_ptr` is valid for `text_len` bytes during this call.
    let slice = unsafe { std::slice::from_raw_parts(text_ptr, text_len) };
    match std::str::from_utf8(slice) {
        Ok(text) => count_tokens(text),
        Err(err) => {
            tracing::warn!(error = %err, "Invalid UTF-8 passed to flm_ffi_count_tokens");
            0
        }
    }
}

/// Dispatches a canonical [`flm_config::KeyAction`] identifier or structured `__<domain>__:` RPC payload.
///
/// Delegates to [`crate::api::keybindings::dispatch_key_action`], caching the UTF-8 response or
/// error string in per-thread storage and returning its signed byte
/// length (`>= 0` on `Ok`, `< 0` negated byte length on `Err`).
///
/// # Safety
/// `action_ptr` must be a valid pointer to `action_len` bytes of UTF-8 text for the duration of
/// this call (or null when `action_len == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_dispatch_key_action(
    action_ptr: *const u8,
    action_len: usize,
) -> isize {
    let raw_action = if action_ptr.is_null() || action_len == 0 {
        String::new()
    } else {
        // SAFETY: Caller guarantees `action_ptr` is valid for `action_len` bytes during this call.
        let slice = unsafe { std::slice::from_raw_parts(action_ptr, action_len) };
        match std::str::from_utf8(slice) {
            Ok(s) => s.to_owned(),
            Err(err) => {
                let msg = format!("Invalid UTF-8 passed to flm_ffi_dispatch_key_action: {err}");
                let len = store_thread_text(FfiThreadTextSlot::KeyActionJson, msg, None).max(1);
                return match isize::try_from(len) {
                    Ok(n) => -n,
                    Err(overflow) => {
                        tracing::warn!(error = %overflow, "key action error exceeded isize::MAX");
                        -1
                    }
                };
            }
        }
    };
    match dispatch_key_action(raw_action) {
        Ok(json) => {
            let len = store_thread_text(FfiThreadTextSlot::KeyActionJson, json, None);
            match isize::try_from(len) {
                Ok(n) => n,
                Err(overflow) => {
                    tracing::warn!(error = %overflow, "key action response exceeded isize::MAX");
                    isize::MAX
                }
            }
        }
        Err(err) => {
            let len = store_thread_text(FfiThreadTextSlot::KeyActionJson, err, None).max(1);
            match isize::try_from(len) {
                Ok(n) => -n,
                Err(overflow) => {
                    tracing::warn!(error = %overflow, "key action error exceeded isize::MAX");
                    -1
                }
            }
        }
    }
}

/// Returns a pointer to the UTF-8 bytes of the last `flm_ffi_dispatch_key_action` response or error on the current thread.
#[unsafe(no_mangle)]
pub extern "C" fn flm_ffi_last_key_action_ptr() -> *const u8 {
    last_thread_text_ptr(FfiThreadTextSlot::KeyActionJson)
}

/// Parses and validates a raw `flm://` deep link URI via `flm_chat::deeplink::parse_flm_deeplink` (`L84.I.3`).
///
/// Serializes `{ "ok": true, "deeplink": { ... } }` or `{ "ok": false, "error": "..." }`
/// to per-thread storage and returns its UTF-8 byte length.
///
/// # Safety
/// `uri_ptr` must be a valid pointer to `uri_len` bytes of UTF-8 text for the duration of this call
/// (or null when `uri_len == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_parse_deeplink(uri_ptr: *const u8, uri_len: usize) -> usize {
    let input = if uri_ptr.is_null() || uri_len == 0 {
        ""
    } else {
        // SAFETY: Caller guarantees `uri_ptr` is valid for `uri_len` bytes during this call.
        let slice = unsafe { std::slice::from_raw_parts(uri_ptr, uri_len) };
        match std::str::from_utf8(slice) {
            Ok(s) => s,
            Err(err) => {
                #[derive(serde::Serialize)]
                struct DeeplinkUtf8ErrorWire {
                    ok: bool,
                    error: String,
                }

                tracing::debug!(?err, "flm_ffi_parse_deeplink: invalid UTF-8");
                let err_wire = DeeplinkUtf8ErrorWire {
                    ok: false,
                    error: format!("invalid UTF-8 in deep-link URI: {err}"),
                };
                let err_json = serde_json::to_string(&err_wire).unwrap_or_else(|ser_err| {
                    tracing::error!(error = %ser_err, "failed serializing DeeplinkUtf8ErrorWire");
                    r#"{"ok":false,"error":"invalid UTF-8 in deep-link URI"}"#.to_owned()
                });
                return store_thread_text(FfiThreadTextSlot::DeeplinkJson, err_json, None);
            }
        }
    };

    store_thread_text(
        FfiThreadTextSlot::DeeplinkJson,
        parse_deeplink_json(input),
        None,
    )
}

/// Returns a pointer to the UTF-8 bytes of the last deep link JSON response on the current thread (`L84.I.3`).
#[unsafe(no_mangle)]
pub extern "C" fn flm_ffi_last_deeplink_ptr() -> *const u8 {
    last_thread_text_ptr(FfiThreadTextSlot::DeeplinkJson)
}

/// Flushes and syncs persistent GPU compute pipelines and Vulkan caches to disk (`L153.D.2`).
///
/// # Errors
/// Returns an error string if syncing the active compute device's pipeline cache fails.
pub fn flush_gpu_caches() -> Result<(), String> {
    match shared_compute_device() {
        Ok(dev) => dev
            .sync_pipeline_cache()
            .map_err(|e| format!("Failed to sync pipeline cache: {e}")),
        Err(err) => {
            tracing::debug!(error = %err, "No compute device active for flush_gpu_caches");
            Ok(())
        }
    }
}
