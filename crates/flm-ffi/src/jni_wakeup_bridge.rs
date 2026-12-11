//! Low-level JNI and C-string pointer extraction for headless scheduled script wake-up (`L109.C.1`, `[S-04]`).
//!
//! Separated from `crate::api` (`#![forbid(unsafe_code)]`) so all safe FFI surfaces remain
//! `unsafe`-free while Android `FerrislmScheduledScriptWorker` can invoke
//! [`Java_com_ferrislm_app_service_FerrislmScheduledScriptWorker_nativeFireDueScheduledTasks`].

use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::{
    api::scripts_wakeups::{
        fire_due_scheduled_tasks_headless_sync, has_pending_host_device_side_effects,
    },
    names::TARGET_FLM_FFI,
    state::format_panic_payload,
};

/// Sentinel returned by [`Java_com_ferrislm_app_service_FerrislmScheduledScriptWorker_nativeFireDueScheduledTasks`]
/// when execution succeeded and no future timers remain armed (`next_due_at_ms == None`).
pub const JNI_WAKEUP_NO_ARMED_TASKS: i64 = -1;

/// Sentinel returned by [`Java_com_ferrislm_app_service_FerrislmScheduledScriptWorker_nativeFireDueScheduledTasks`]
/// when argument extraction or task execution failed.
pub const JNI_WAKEUP_ERROR: i64 = -2;

/// Extracts a Rust `String` from either a C-string pointer (when `env` is null in direct FFI tests)
/// or an Android ART `jstring` via the safe `jni` crate (`EnvUnowned` + `JString::try_to_string`).
///
/// Rejects empty or whitespace-only directory strings and clears any pending JVM exception before
/// returning `None`.
///
/// # Safety
/// When non-null, `env` must be a valid `JNIEnv*` pointer attached to the current JVM thread, and
/// `store_dir_arg` must be either a valid NUL-terminated C string (when `env` is null) or a valid
/// `jstring` local reference for `env`.
#[must_use]
pub unsafe fn extract_jni_or_c_store_dir(
    env: *mut std::ffi::c_void,
    store_dir_arg: *mut std::ffi::c_void,
) -> Option<String> {
    if store_dir_arg.is_null() {
        return None;
    }
    if env.is_null() {
        // SAFETY: When `env` is null (direct Rust/C FFI invocation), `store_dir_arg` points to a valid NUL-terminated C string.
        let c_str = unsafe { std::ffi::CStr::from_ptr(store_dir_arg.cast::<std::ffi::c_char>()) };
        return match c_str.to_str() {
            Ok(s) if !s.trim().is_empty() => Some(s.to_owned()),
            Ok(blank) => {
                tracing::warn!(
                    target: TARGET_FLM_FFI,
                    byte_len = blank.len(),
                    "empty or whitespace-only C store_dir argument"
                );
                None
            }
            Err(err) => {
                tracing::warn!(target: TARGET_FLM_FFI, error = %err, "invalid UTF-8 in C store_dir argument");
                None
            }
        };
    }

    let raw_env = env.cast::<jni::sys::JNIEnv>();
    // SAFETY: `raw_env` is non-null and points to the thread's `JNIEnv` function table pointer.
    if unsafe { (*raw_env).is_null() } {
        return None;
    }

    // SAFETY: `raw_env` is a non-null `JNIEnv*` attached to the calling JVM thread for this frame.
    let mut unowned_env = unsafe { jni::EnvUnowned::from_raw(raw_env) };
    let outcome = unowned_env
        .with_env(|jni_env| -> Result<String, jni::errors::Error> {
            // SAFETY: `store_dir_arg` is a non-null `jobject`/`jstring` valid in `jni_env`'s local frame.
            let jobj = unsafe { jni::objects::JObject::from_raw(jni_env, store_dir_arg.cast()) };
            match jni_env
                .cast_local::<jni::objects::JString<'_>>(jobj)
                .and_then(|jstr| jstr.try_to_string(jni_env))
            {
                Ok(extracted) => Ok(extracted),
                Err(err) => {
                    jni_env.exception_clear();
                    Err(err)
                }
            }
        })
        .into_outcome();

    match outcome {
        jni::Outcome::Ok(owned) if !owned.trim().is_empty() => Some(owned),
        jni::Outcome::Ok(blank) => {
            tracing::warn!(
                target: TARGET_FLM_FFI,
                byte_len = blank.len(),
                "empty or whitespace-only JNI JString store_dir argument"
            );
            None
        }
        jni::Outcome::Err(err) => {
            tracing::warn!(
                target: TARGET_FLM_FFI,
                error = %err,
                "failed extracting JNI JString store_dir argument"
            );
            None
        }
        jni::Outcome::Panic(panic_payload) => {
            tracing::error!(
                target: TARGET_FLM_FFI,
                "panic caught while extracting JNI store_dir argument: {panic_payload:?}"
            );
            None
        }
    }
}

/// Direct JNI wake-up entrypoint (`L109.C.1`) enabling `FerrislmScheduledScriptWorker` to execute due
/// tasks in Rust (`get_or_init_headless_app`) without cold-booting a second `FlutterEngine` / Dart VM.
///
/// Returns:
/// - `>= 0`: the next armed `next_due_at_ms` timestamp for `AlarmManager` re-arming
/// - [`JNI_WAKEUP_NO_ARMED_TASKS`] (`-1`): execution succeeded and no future timers remain armed
/// - [`JNI_WAKEUP_ERROR`] (`-2`): invalid arguments, panic, or execution failure
///
/// # Safety
/// Caller must pass a valid `JNIEnv` pointer (or null in headless tests) and valid `jstring` (or UTF-8 C-string).
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_ferrislm_app_service_FerrislmScheduledScriptWorker_nativeFireDueScheduledTasks(
    env: *mut std::ffi::c_void,
    class: *mut std::ffi::c_void,
    store_dir_jstring: *mut std::ffi::c_void,
) -> i64 {
    match catch_unwind(AssertUnwindSafe(|| {
        tracing::trace!(
            target: TARGET_FLM_FFI,
            has_class = !class.is_null(),
            "executing nativeFireDueScheduledTasks"
        );
        // SAFETY: Invoked by the JVM or C test harness with a valid JNIEnv* or null + C-string pointer.
        let Some(store_dir) = (unsafe { extract_jni_or_c_store_dir(env, store_dir_jstring) })
        else {
            return JNI_WAKEUP_ERROR;
        };
        match fire_due_scheduled_tasks_headless_sync(&store_dir) {
            Ok((fired_ids, plan)) => {
                tracing::debug!(
                    target: TARGET_FLM_FFI,
                    fired_count = fired_ids.len(),
                    ?fired_ids,
                    next_due_at_ms = ?plan.next_due_at_ms,
                    "completed headless scheduled wake-up cycle"
                );
                match plan.next_due_at_ms {
                    Some(due) => match i64::try_from(due) {
                        Ok(val) => val.max(0),
                        Err(err) => {
                            tracing::warn!(target: TARGET_FLM_FFI, error = %err, due, "next_due_at_ms exceeded i64::MAX");
                            i64::MAX
                        }
                    },
                    None => JNI_WAKEUP_NO_ARMED_TASKS,
                }
            }
            Err(err) => {
                tracing::error!(
                    target: TARGET_FLM_FFI,
                    error = %err,
                    "nativeFireDueScheduledTasks failed"
                );
                JNI_WAKEUP_ERROR
            }
        }
    })) {
        Ok(code) => code,
        Err(panic_payload) => {
            let msg = format_panic_payload(&*panic_payload);
            tracing::error!(
                target: TARGET_FLM_FFI,
                "panic caught in nativeFireDueScheduledTasks: {msg}"
            );
            JNI_WAKEUP_ERROR
        }
    }
}

/// Direct JNI probe checking whether scheduled scripts queued host device side effects.
///
/// Returns `true` (`JNI_TRUE`) when created calendar events, Android/iOS intents,
/// `BroadcastReceiver` subscriptions, or Live Activities require `HostDeviceBridgePlugin` flushing.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_ferrislm_app_service_FerrislmScheduledScriptWorker_nativeHasPendingDeviceSideEffects(
    _env: *mut std::ffi::c_void,
    _class: *mut std::ffi::c_void,
) -> jni::sys::jboolean {
    match catch_unwind(AssertUnwindSafe(has_pending_host_device_side_effects)) {
        Ok(has_pending) => has_pending,
        Err(panic_payload) => {
            let msg = format_panic_payload(&*panic_payload);
            tracing::error!(
                target: TARGET_FLM_FFI,
                "panic caught in nativeHasPendingDeviceSideEffects: {msg}"
            );
            false
        }
    }
}
