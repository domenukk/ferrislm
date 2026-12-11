//! Termux `com.termux.RUN_COMMAND` IPC FFI bridge and native runner registration (`L92.E.1`).
//!
//! Provides the bidirectional FFI bridge connecting Rust's [`flm_agent::terminal::TermuxBridgeEngine`]
//! with the Android host IPC implementation in `HostDeviceBridgeHelper.kt` and `HostDeviceBridgePlugin.kt`,
//! preserving Rust as the Single Source of Truth for both the AI Agent and the interactive terminal.

use std::{
    path::Path,
    sync::{Arc, Mutex, OnceLock},
};

use flm_agent::terminal::{
    TerminalError, TermuxCommandRunner, TermuxIpcOutput, clear_global_termux_ipc_runner,
    global_termux_ipc_runner, register_global_termux_ipc_runner,
};
use jni::{
    JavaVM, jni_sig, jni_str,
    objects::{Global, JClass, JString, JValue},
};

/// JSON-based C-ABI callback function pointer type for executing a Termux command across FFI.
///
/// Signature:
/// - `req_json_ptr`, `req_json_len`: UTF-8 pointer and byte length to request JSON:
///   `{"command": "...", "workdir": "...", "background": true}`
/// - `out_resp_json_ptr`, `out_resp_json_len`: Pointer to store allocated UTF-8 response JSON pointer and byte length:
///   `{"stdout": "...", "stderr": "...", "exit_code": 0}`
///
/// Returns 0 on success, or non-zero error code.
pub type TermuxRunCommandJsonFfiFn = unsafe extern "C" fn(
    req_json_ptr: *const u8,
    req_json_len: usize,
    out_resp_json_ptr: *mut *mut u8,
    out_resp_json_len: *mut usize,
) -> i32;

/// C-ABI callback for deallocating strings returned by `TermuxRunCommandJsonFfiFn`.
pub type TermuxFreeStringFfiFn = unsafe extern "C" fn(ptr: *mut u8, len: usize);

/// Thread-safe FFI runner invoking a registered C callback.
#[derive(Debug)]
pub struct FfiTermuxCommandRunner {
    callback: TermuxRunCommandJsonFfiFn,
    free_callback: Option<TermuxFreeStringFfiFn>,
}

impl FfiTermuxCommandRunner {
    /// Creates a new [`FfiTermuxCommandRunner`] wrapping the given C-ABI callbacks.
    #[must_use]
    pub const fn new(
        callback: TermuxRunCommandJsonFfiFn,
        free_callback: Option<TermuxFreeStringFfiFn>,
    ) -> Self {
        Self {
            callback,
            free_callback,
        }
    }
}

impl TermuxCommandRunner for FfiTermuxCommandRunner {
    fn run_termux_command(
        &self,
        command: &str,
        workdir: &Path,
        _env: &[(String, String)],
    ) -> Result<TermuxIpcOutput, TerminalError> {
        #[derive(serde::Serialize)]
        struct TermuxCommandRequestWire<'a> {
            command: &'a str,
            workdir: std::borrow::Cow<'a, str>,
            background: bool,
        }

        let req_json = serde_json::to_string(&TermuxCommandRequestWire {
            command,
            workdir: workdir.to_string_lossy(),
            background: true,
        })
        .map_err(|err| {
            TerminalError::ExecutionFailed(format!("failed serializing Termux IPC request: {err}"))
        })?;

        let mut out_ptr: *mut u8 = std::ptr::null_mut();
        let mut out_len: usize = 0;

        // SAFETY: The caller provides a valid C-ABI function pointer implementing TermuxRunCommandJsonFfiFn.
        let ret = unsafe {
            (self.callback)(
                req_json.as_ptr(),
                req_json.len(),
                &raw mut out_ptr,
                &raw mut out_len,
            )
        };

        if ret != 0 || out_ptr.is_null() {
            return Err(TerminalError::ExecutionFailed(format!(
                "Termux FFI callback execution failed with error code {ret}"
            )));
        }

        // SAFETY: On successful return code and non-null pointer, out_ptr points to out_len valid bytes.
        let slice = unsafe { std::slice::from_raw_parts(out_ptr, out_len) };
        let resp_str = match std::str::from_utf8(slice) {
            Ok(s) => s.to_owned(),
            Err(err) => {
                if let Some(free_fn) = self.free_callback {
                    // SAFETY: free_fn deallocates memory allocated across the FFI boundary.
                    unsafe { free_fn(out_ptr, out_len) };
                }
                return Err(TerminalError::ExecutionFailed(format!(
                    "Invalid UTF-8 in Termux FFI response: {err}"
                )));
            }
        };

        if let Some(free_fn) = self.free_callback {
            // SAFETY: free_fn deallocates memory allocated across the FFI boundary.
            unsafe { free_fn(out_ptr, out_len) };
        }

        let parsed: serde_json::Value = serde_json::from_str(&resp_str).map_err(|err| {
            TerminalError::ExecutionFailed(format!(
                "Malformed JSON from Termux FFI callback: {err}"
            ))
        })?;

        let stdout = parsed
            .get("stdout")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_owned();
        let stderr = parsed
            .get("stderr")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_owned();
        let exit_code = parsed
            .get("exit_code")
            .and_then(serde_json::Value::as_i64)
            .map_or(0, |c| i32::try_from(c).unwrap_or(1));

        Ok(TermuxIpcOutput {
            stdout: stdout.into_bytes(),
            stderr: stderr.into_bytes(),
            exit_code,
        })
    }
}

/// Registers an implementation of [`TermuxCommandRunner`] as the global Termux IPC runner.
pub fn register_termux_ipc_runner(runner: Arc<dyn TermuxCommandRunner>) {
    register_global_termux_ipc_runner(runner);
}

/// Unregisters any active global Termux IPC runner.
pub fn unregister_termux_ipc_runner() {
    clear_global_termux_ipc_runner();
}

/// Returns true if a global Termux IPC runner is currently registered.
#[must_use]
pub fn is_termux_ipc_runner_registered() -> bool {
    global_termux_ipc_runner().is_some()
}

/// Registers an FFI callback runner for Termux command execution across the C-ABI (`L92.E.1`).
///
/// # Safety
/// `callback` must be a valid, thread-safe function pointer adhering to `TermuxRunCommandJsonFfiFn`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flm_ffi_register_termux_runner(
    callback: TermuxRunCommandJsonFfiFn,
    free_callback: Option<TermuxFreeStringFfiFn>,
) -> i32 {
    let runner = Arc::new(FfiTermuxCommandRunner::new(callback, free_callback));
    register_termux_ipc_runner(runner);
    0
}

/// Unregisters any active global Termux IPC runner across the C-ABI.
#[unsafe(no_mangle)]
pub extern "C" fn flm_ffi_unregister_termux_runner() {
    unregister_termux_ipc_runner();
}

/// Returns whether a global Termux IPC runner is registered across the C-ABI.
#[unsafe(no_mangle)]
pub extern "C" fn flm_ffi_is_termux_runner_registered() -> bool {
    is_termux_ipc_runner_registered()
}

static JAVA_VM_INSTANCE: OnceLock<JavaVM> = OnceLock::new();
static HOST_DEVICE_BRIDGE_CLASS: OnceLock<Global<JClass<'static>>> = OnceLock::new();

/// Registers an active `JavaVM` instance for JNI command execution.
pub fn set_java_vm(vm: JavaVM) {
    match JAVA_VM_INSTANCE.set(vm) {
        Ok(()) => {
            tracing::info!("Registered JavaVM instance in termux_ffi_bridge");
        }
        Err(_already_set) => {
            tracing::debug!("JavaVM already initialized in termux_ffi_bridge");
        }
    }
}

/// Registers the global reference to the `HostDeviceBridgeHelper` class.
pub fn set_host_device_bridge_class(class_ref: Global<JClass<'static>>) {
    match HOST_DEVICE_BRIDGE_CLASS.set(class_ref) {
        Ok(()) => {
            tracing::info!(
                "Registered HostDeviceBridgeHelper class Global reference in termux_ffi_bridge"
            );
        }
        Err(_already_set) => {
            tracing::debug!(
                "HostDeviceBridgeHelper class Global reference already initialized in termux_ffi_bridge"
            );
        }
    }
}

/// Returns the registered `JavaVM` reference, if initialized.
#[must_use]
pub fn java_vm() -> Option<&'static JavaVM> {
    JAVA_VM_INSTANCE.get()
}

/// Returns the registered `HostDeviceBridgeHelper` class Global reference, if initialized.
#[must_use]
pub fn host_device_bridge_class() -> Option<&'static Global<JClass<'static>>> {
    HOST_DEVICE_BRIDGE_CLASS.get()
}

/// Simulated callback type for Termux runner in tests.
pub type SimulatedTermuxHandler = Box<dyn Fn(&str, &Path) -> TermuxIpcOutput + Send + Sync>;

/// Android JNI runner routing Termux commands via Android runtime or mock IPC in tests.
pub struct AndroidHostDeviceTermuxRunner {
    simulated_handler: Mutex<Option<SimulatedTermuxHandler>>,
}

impl std::fmt::Debug for AndroidHostDeviceTermuxRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AndroidHostDeviceTermuxRunner").finish()
    }
}

impl AndroidHostDeviceTermuxRunner {
    fn new() -> Self {
        Self {
            simulated_handler: Mutex::new(None),
        }
    }
}

impl TermuxCommandRunner for AndroidHostDeviceTermuxRunner {
    fn run_termux_command(
        &self,
        command: &str,
        workdir: &Path,
        _env: &[(String, String)],
    ) -> Result<TermuxIpcOutput, TerminalError> {
        let guard = match self.simulated_handler.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(ref handler) = *guard {
            return Ok(handler(command, workdir));
        }
        drop(guard);

        let Some(vm) = java_vm() else {
            return Err(TerminalError::ExecutionFailed(
                "Android HostDeviceBridgeHelper JNI runtime is not attached; native JavaVM is unavailable outside Android runtime".to_owned(),
            ));
        };

        let result: Result<TermuxIpcOutput, TerminalError> = vm
            .attach_current_thread(|env| {
                let cmd_jstr = env.new_string(command)?;
                let workdir_lossy = workdir.to_string_lossy();
                let workdir_jstr = env.new_string(&workdir_lossy)?;

                let result_obj = if let Some(class_ref) = host_device_bridge_class() {
                    env.call_static_method(
                        class_ref,
                        jni_str!("executeTermuxRunCommandSyncJson"),
                        jni_sig!("(Ljava/lang/String;Ljava/lang/String;Z)Ljava/lang/String;"),
                        &[
                            JValue::Object(&cmd_jstr),
                            JValue::Object(&workdir_jstr),
                            JValue::Bool(true),
                        ],
                    )?
                } else {
                    let class =
                        env.find_class(jni_str!("com/ferrislm/app/bridge/HostDeviceBridgeHelper"))?;
                    env.call_static_method(
                        class,
                        jni_str!("executeTermuxRunCommandSyncJson"),
                        jni_sig!("(Ljava/lang/String;Ljava/lang/String;Z)Ljava/lang/String;"),
                        &[
                            JValue::Object(&cmd_jstr),
                            JValue::Object(&workdir_jstr),
                            JValue::Bool(true),
                        ],
                    )?
                };

                let jobj = result_obj.l()?;
                let jstr = env.cast_local::<JString<'_>>(jobj)?;
                let json_rust_str = jstr.try_to_string(env)?;
                let parsed: serde_json::Value = serde_json::from_str(&json_rust_str).map_err(
                    |err| {
                        tracing::warn!(error = %err, "Failed to parse JSON from Termux JNI execution");
                        jni::errors::Error::ThrowFailed(1)
                    },
                )?;

                let stdout = parsed
                    .get("stdout")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let stderr = parsed
                    .get("stderr")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let exit_code = parsed
                    .get("exit_code")
                    .and_then(serde_json::Value::as_i64)
                    .map_or(0, |c| i32::try_from(c).unwrap_or(1));

                Ok(TermuxIpcOutput {
                    stdout: stdout.into_bytes(),
                    stderr: stderr.into_bytes(),
                    exit_code,
                })
            })
            .map_err(|err: jni::errors::Error| {
                TerminalError::ExecutionFailed(format!(
                    "executeTermuxRunCommandSyncJson JNI invocation failed: {err}"
                ))
            });

        result
    }
}

static ANDROID_JNI_RUNNER: OnceLock<Arc<AndroidHostDeviceTermuxRunner>> = OnceLock::new();

/// Sets an optional simulation handler for `AndroidHostDeviceTermuxRunner` in tests.
pub fn set_android_jni_test_handler(handler: Option<SimulatedTermuxHandler>) {
    let runner = ANDROID_JNI_RUNNER.get_or_init(|| Arc::new(AndroidHostDeviceTermuxRunner::new()));
    let mut guard = match runner.simulated_handler.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    *guard = handler;
}

/// Registers the Android Host Device JNI Termux runner on the global runner.
pub fn register_android_termux_runner() -> bool {
    let runner = ANDROID_JNI_RUNNER.get_or_init(|| Arc::new(AndroidHostDeviceTermuxRunner::new()));
    let dyn_runner: Arc<dyn TermuxCommandRunner> = runner.clone();
    register_termux_ipc_runner(dyn_runner);
    true
}

/// Direct JNI entrypoint invoked by `HostDeviceBridgeHelper.nativeRegisterTermuxRunner()`.
///
/// Registers [`AndroidHostDeviceTermuxRunner`] on the global runner so both AI Agent and user
/// terminal commands route through the Android `com.termux.RUN_COMMAND` IPC pipeline.
///
/// Stores `class` as a [`Global`] reference so background threads can invoke static methods
/// on `HostDeviceBridgeHelper` without failing on the system classloader.
///
/// # Safety
/// `unowned_env` and `class` must be valid JNI parameters passed from the JVM.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_ferrislm_app_bridge_HostDeviceBridgeHelper_nativeRegisterTermuxRunner(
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
        jni::Outcome::Ok((vm, global_class)) => {
            set_java_vm(vm);
            set_host_device_bridge_class(global_class);
        }
        jni::Outcome::Err(err) => {
            tracing::error!(
                error = %err,
                "Failed to obtain JavaVM or create GlobalRef for HostDeviceBridgeHelper in nativeRegisterTermuxRunner"
            );
        }
        jni::Outcome::Panic(panic_payload) => {
            tracing::error!(
                "Panic during JNI registration in nativeRegisterTermuxRunner: {:?}",
                panic_payload
            );
        }
    }
    u8::from(register_android_termux_runner())
}
