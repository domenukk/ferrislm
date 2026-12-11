//! C-ABI callback registration for host OS `WebView` sandboxes (`WKWebView` on iOS/macOS,
//! `android.webkit.WebView` on Android).
//!
//! Separated under `domain_ffi` so `flm-agent` remains strictly `#![forbid(unsafe_code)]`.

use std::{fmt, sync::Arc};

use flm_agent::tools::webview_native_bridge::{
    WebSandboxNativeBridge, clear_native_webview_bridge, register_native_webview_bridge,
};
use jni::{
    JavaVM, jni_sig, jni_str,
    objects::{Global, JClass, JString, JValue},
};

/// C callback implemented by the host app (Swift/Kotlin) to execute one serialized
/// `NativeWebViewRequest` JSON command synchronously on the OS `WebView`.
///
/// The callee allocates the UTF-8 response buffer via its own allocator, writes its pointer and
/// byte length to `out_ptr` / `out_len`, and returns `0` on success (or non-zero when `out_ptr`
/// carries an error string). Rust always releases the buffer using [`FlmNativeWebViewFreeFn`].
pub type FlmNativeWebViewInvokeFn = unsafe extern "C" fn(
    req_ptr: *const u8,
    req_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32;

/// Deallocator paired with [`FlmNativeWebViewInvokeFn`] to free host-allocated response buffers.
pub type FlmNativeWebViewFreeFn = unsafe extern "C" fn(ptr: *mut u8, len: usize);

struct CCallbackWebViewBridge {
    invoke: FlmNativeWebViewInvokeFn,
    free_fn: FlmNativeWebViewFreeFn,
}

impl fmt::Debug for CCallbackWebViewBridge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CCallbackWebViewBridge")
            .field("registered", &true)
            .finish()
    }
}

impl WebSandboxNativeBridge for CCallbackWebViewBridge {
    fn dispatch_json(&self, req_json: &str) -> Result<String, String> {
        let mut out_ptr: *mut u8 = std::ptr::null_mut();
        let mut out_len: usize = 0;
        let bytes = req_json.as_bytes();
        // SAFETY: `bytes.as_ptr()` is valid for `bytes.len()` bytes during the call; `out_ptr` and
        // `out_len` are valid writable stack pointers. The host guarantees `invoke` is thread-safe
        // and populates `out_ptr`/`out_len` with a buffer releasable by `free_fn`.
        let status = unsafe {
            (self.invoke)(
                bytes.as_ptr(),
                bytes.len(),
                &raw mut out_ptr,
                &raw mut out_len,
            )
        };
        let owned = if !out_ptr.is_null() && out_len > 0 {
            // SAFETY: `invoke` initialized `out_ptr` for `out_len` readable bytes allocated for us.
            let slice = unsafe { std::slice::from_raw_parts(out_ptr, out_len) };
            let copied = String::from_utf8_lossy(slice).into_owned();
            // SAFETY: `out_ptr` / `out_len` were allocated by `self.invoke` and freed exactly once.
            unsafe { (self.free_fn)(out_ptr, out_len) };
            copied
        } else {
            if !out_ptr.is_null() {
                // SAFETY: Release any zero-length allocation returned by `self.invoke`.
                unsafe { (self.free_fn)(out_ptr, out_len) };
            }
            String::new()
        };
        if status == 0 {
            Ok(owned)
        } else if owned.is_empty() {
            Err(format!("native WebView callback returned status {status}"))
        } else {
            Err(owned)
        }
    }
}

/// Registers (or clears, if either pointer is `None`) the host OS `WebView` bridge callback used
/// by `webview_inspect` (`NativePlatformWebView` backend on iOS/macOS/Android).
///
/// # Safety
/// When `Some`, `invoke` and `free_fn` must remain valid for the lifetime of the process (or until
/// cleared by passing `None`) and `invoke` must be safe to call concurrently from background
/// worker threads.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_register_native_webview_bridge(
    invoke: Option<FlmNativeWebViewInvokeFn>,
    free_fn: Option<FlmNativeWebViewFreeFn>,
) {
    match (invoke, free_fn) {
        (Some(inv), Some(free)) => {
            register_native_webview_bridge(Arc::new(CCallbackWebViewBridge {
                invoke: inv,
                free_fn: free,
            }));
        }
        _ => clear_native_webview_bridge(),
    }
}

struct JniAndroidWebViewBridge {
    vm: JavaVM,
    bridge_class: Global<JClass<'static>>,
}

impl fmt::Debug for JniAndroidWebViewBridge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JniAndroidWebViewBridge")
            .field("registered", &true)
            .finish()
    }
}

impl WebSandboxNativeBridge for JniAndroidWebViewBridge {
    fn dispatch_json(&self, req_json: &str) -> Result<String, String> {
        self.vm
            .attach_current_thread(|env| -> Result<String, jni::errors::Error> {
                let req_jstr = env.new_string(req_json)?;
                let result_val = env.call_static_method(
                    &self.bridge_class,
                    jni_str!("dispatchSyncJson"),
                    jni_sig!("(Ljava/lang/String;)Ljava/lang/String;"),
                    &[JValue::Object(&req_jstr)],
                )?;
                let result_obj = result_val.l()?;
                let result_jstr = env.cast_local::<JString<'_>>(result_obj)?;
                result_jstr.try_to_string(env)
            })
            .map_err(|err| format!("Android HeadlessWebViewBridge JNI dispatch failed: {err}"))
    }
}

/// JNI registration entrypoint invoked by `com.ferrislm.app.HeadlessWebViewBridge.nativeRegisterWebViewBridge()`.
///
/// Captures the process [`JavaVM`] and a [`Global`] reference to `HeadlessWebViewBridge` so
/// background Rust agent threads can invoke `HeadlessWebViewBridge.dispatchSyncJson(String)`
/// on Android's main Looper without classloader lookup failures.
///
/// # Safety
/// `unowned_env` and `class` must be valid JNI arguments supplied by the Android JVM.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_ferrislm_app_HeadlessWebViewBridge_nativeRegisterWebViewBridge(
    mut unowned_env: jni::EnvUnowned<'_>,
    class: JClass<'_>,
) -> u8 {
    let outcome = unowned_env
        .with_env(
            |env| -> Result<(JavaVM, Global<JClass<'static>>), jni::errors::Error> {
                let vm = env.get_java_vm()?;
                let global_class = env.new_global_ref(&class)?;
                Ok((vm, global_class))
            },
        )
        .into_outcome();

    match outcome {
        jni::Outcome::Ok((vm, bridge_class)) => {
            register_native_webview_bridge(Arc::new(JniAndroidWebViewBridge { vm, bridge_class }));
            1
        }
        jni::Outcome::Err(err) => {
            tracing::error!(
                error = %err,
                "Failed to obtain JavaVM or GlobalRef in nativeRegisterWebViewBridge"
            );
            0
        }
        jni::Outcome::Panic(panic_payload) => {
            tracing::error!(
                ?panic_payload,
                "Panic during JNI registration in nativeRegisterWebViewBridge"
            );
            0
        }
    }
}

/// JNI teardown entrypoint invoked by `com.ferrislm.app.HeadlessWebViewBridge.nativeUnregisterWebViewBridge()`.
///
/// # Safety
/// `_unowned_env` and `_class` must be valid JNI arguments supplied by the Android JVM.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_ferrislm_app_HeadlessWebViewBridge_nativeUnregisterWebViewBridge(
    _unowned_env: jni::EnvUnowned<'_>,
    _class: JClass<'_>,
) {
    clear_native_webview_bridge();
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn mock_c_invoke(
        req_ptr: *const u8,
        req_len: usize,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32 {
        // SAFETY: Test caller passes valid UTF-8 request slice and non-null out pointers.
        let req = unsafe { std::slice::from_raw_parts(req_ptr, req_len) };
        let reply = format!(
            "{{\"ok\":true,\"title\":\"echo:{}\"}}",
            String::from_utf8_lossy(req).len()
        )
        .into_bytes()
        .into_boxed_slice();
        let len = reply.len();
        let ptr = Box::into_raw(reply).cast::<u8>();
        // SAFETY: `out_ptr` is a valid writable stack pointer provided by `dispatch_json`.
        unsafe {
            *out_ptr = ptr;
        }
        // SAFETY: `out_len` is a valid writable stack pointer provided by `dispatch_json`.
        unsafe {
            *out_len = len;
        }
        0
    }

    unsafe extern "C" fn mock_c_free(ptr: *mut u8, len: usize) {
        if !ptr.is_null() {
            let slice_ptr = std::ptr::slice_from_raw_parts_mut(ptr, len);
            // SAFETY: Pointer and length were created by `Box::into_raw` in `mock_c_invoke`.
            let owned = unsafe { Box::from_raw(slice_ptr) };
            drop(owned);
        }
    }

    #[test]
    fn test_l188g_c_abi_webview_bridge_register_dispatch_and_clear() {
        // SAFETY: `mock_c_invoke` and `mock_c_free` are static valid C-ABI function pointers.
        unsafe {
            flm_ffi_register_native_webview_bridge(Some(mock_c_invoke), Some(mock_c_free));
        }
        let bridge = flm_agent::tools::webview_native_bridge::active_native_webview_bridge()
            .expect("registered C-ABI webview bridge must be active");
        let reply = bridge
            .dispatch_json("{\"action\":\"snapshot\"}")
            .expect("dispatch_json succeeds");
        assert!(reply.contains("\"ok\":true"));
        assert!(reply.contains("echo:21"));

        // SAFETY: Passing `(None, None)` clears the process-wide bridge safely.
        unsafe {
            flm_ffi_register_native_webview_bridge(None, None);
        }
        assert!(flm_agent::tools::webview_native_bridge::active_native_webview_bridge().is_none());
    }
}
