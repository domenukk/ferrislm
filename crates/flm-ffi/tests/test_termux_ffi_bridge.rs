// verification-level: V5
//! Integration tests for Termux FFI and JNI bridge registration (`L92.E.1`).
#![cfg(test)]

use std::{
    path::Path,
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use flm_agent::terminal::{
    TerminalEngine, TerminalEngineKind, TermuxBridgeEngine, TermuxIpcOutput,
    clear_global_termux_ipc_runner,
};
use flm_ffi::{
    flm_ffi_is_termux_runner_registered, flm_ffi_register_termux_runner,
    flm_ffi_unregister_termux_runner, is_termux_ipc_runner_registered,
    register_android_termux_runner, set_android_jni_test_handler,
};

static MOCK_EXECUTION_TRIGGERED: AtomicBool = AtomicBool::new(false);
static LAST_COMMAND: Mutex<Option<String>> = Mutex::new(None);
static TEST_LOCK: Mutex<()> = Mutex::new(());

unsafe extern "C" fn mock_termux_run_command_ffi(
    req_json_ptr: *const u8,
    req_json_len: usize,
    out_resp_json_ptr: *mut *mut u8,
    out_resp_json_len: *mut usize,
) -> i32 {
    if req_json_ptr.is_null() || out_resp_json_ptr.is_null() || out_resp_json_len.is_null() {
        return -1;
    }
    // SAFETY: req_json_ptr points to req_json_len bytes of valid UTF-8 passed from C-ABI caller.
    let slice = unsafe { std::slice::from_raw_parts(req_json_ptr, req_json_len) };
    let Ok(req_str) = std::str::from_utf8(slice) else {
        return -2;
    };
    let Ok(parsed) = serde_json::from_str::<serde_json::Value>(req_str) else {
        return -3;
    };
    let cmd = parsed
        .get("command")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .to_owned();

    MOCK_EXECUTION_TRIGGERED.store(true, Ordering::SeqCst);
    match LAST_COMMAND.lock() {
        Ok(mut guard) => {
            *guard = Some(cmd.clone());
        }
        Err(poisoned) => {
            let mut guard = poisoned.into_inner();
            *guard = Some(cmd.clone());
        }
    }

    let resp = serde_json::json!({
        "stdout": format!("Installed packages successfully: jq (command: {cmd})"),
        "stderr": "",
        "exit_code": 0
    })
    .to_string();

    let resp_bytes = resp.into_bytes().into_boxed_slice();
    let len = resp_bytes.len();
    let ptr = Box::into_raw(resp_bytes).cast::<u8>();

    // SAFETY: out_resp_json_ptr is non-null and writable by the C-ABI contract.
    unsafe {
        *out_resp_json_ptr = ptr;
    }
    // SAFETY: out_resp_json_len is non-null and writable by the C-ABI contract.
    unsafe {
        *out_resp_json_len = len;
    }
    0
}

unsafe extern "C" fn mock_termux_free_string(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        let raw_slice = std::ptr::slice_from_raw_parts_mut(ptr, len);
        // SAFETY: ptr was created from Box::into_raw with length len.
        let reclaimed = unsafe { Box::from_raw(raw_slice) };
        drop(reclaimed);
    }
}

#[test]
fn test_termux_ffi_registration_and_engine_execution() {
    let guard = match TEST_LOCK.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    clear_global_termux_ipc_runner();
    assert!(!flm_ffi_is_termux_runner_registered());
    assert!(!is_termux_ipc_runner_registered());

    // Register C-ABI runner
    // SAFETY: mock_termux_run_command_ffi and mock_termux_free_string adhere to the C-ABI contract.
    let ret = unsafe {
        flm_ffi_register_termux_runner(mock_termux_run_command_ffi, Some(mock_termux_free_string))
    };
    assert_eq!(ret, 0);
    assert!(flm_ffi_is_termux_runner_registered());
    assert!(is_termux_ipc_runner_registered());

    // Execute via TermuxBridgeEngine
    MOCK_EXECUTION_TRIGGERED.store(false, Ordering::SeqCst);
    let mut engine = TermuxBridgeEngine::new(std::env::temp_dir());
    let block = engine
        .exec("pkg install jq")
        .expect("execution via registered FFI runner must succeed");

    assert_eq!(block.engine, TerminalEngineKind::TermuxBridge);
    assert!(MOCK_EXECUTION_TRIGGERED.load(Ordering::SeqCst));
    let stdout_str = String::from_utf8_lossy(&block.stdout_bytes);
    assert!(
        stdout_str.contains("Installed packages successfully: jq"),
        "stdout must contain mock output, got: {stdout_str}"
    );

    // Unregister
    flm_ffi_unregister_termux_runner();
    assert!(!flm_ffi_is_termux_runner_registered());
    assert!(!is_termux_ipc_runner_registered());
    drop(guard);
}

#[test]
fn test_termux_jni_registration_and_mock_handler() {
    let guard = match TEST_LOCK.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    clear_global_termux_ipc_runner();
    assert!(!is_termux_ipc_runner_registered());

    set_android_jni_test_handler(Some(Box::new(|cmd: &str, _workdir: &Path| {
        TermuxIpcOutput {
            stdout: format!("JNI executed: {cmd}\n").into_bytes(),
            stderr: Vec::new(),
            exit_code: 0,
        }
    })));

    let registered = register_android_termux_runner();
    assert!(registered);
    assert!(is_termux_ipc_runner_registered());

    let mut engine = TermuxBridgeEngine::new(std::env::temp_dir());
    let block = engine
        .exec("pkg search python")
        .expect("execution via registered JNI runner must succeed");

    assert_eq!(block.engine, TerminalEngineKind::TermuxBridge);
    let stdout_str = String::from_utf8_lossy(&block.stdout_bytes);
    assert!(
        stdout_str.contains("JNI executed: apt-cache search python"),
        "stdout must contain translated command executed via JNI handler, got: {stdout_str}"
    );

    set_android_jni_test_handler(None);
    clear_global_termux_ipc_runner();
    assert!(!is_termux_ipc_runner_registered());
    drop(guard);
}

#[test]
fn test_host_device_bridge_class_accessors() {
    assert!(flm_ffi::host_device_bridge_class().is_none());
}

#[test]
fn test_termux_terminal_open_write_and_config_wire() {
    let guard = match TEST_LOCK.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    clear_global_termux_ipc_runner();

    set_android_jni_test_handler(Some(Box::new(|cmd: &str, _workdir: &Path| {
        TermuxIpcOutput {
            stdout: format!("TERMUX_IPC_OK:{cmd}\n").into_bytes(),
            stderr: Vec::new(),
            exit_code: 0,
        }
    })));
    assert!(register_android_termux_runner());

    let tmp_dir = std::env::temp_dir().join("flm_test_termux_terminal_open");
    std::fs::create_dir_all(&tmp_dir).expect("must create temp dir");
    let workdir_str = tmp_dir.to_string_lossy().to_string();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("must build tokio runtime");
    rt.block_on(async {
        flm_ffi::api::init_app(flm_ffi::api::AppConfig {
            store_dir: workdir_str,
            models_dir: None,
            max_conversations: None,
            snapshot_interval_turns: None,
            default_preset: None,
            max_turn_tokens: None,
            max_attachment_bytes: None,
            auto_title: Some(false),
        })
        .await
        .expect("init_app must succeed");
    });

    // Verify WireAppConfig -> FlmConfig sets termux_bridge_enabled when default_engine is "termux"
    let mut cfg = flm_config::FlmConfig::default();
    let mut wire = flm_ffi::api::WireAppConfig::from_flm_config(&cfg).expect("wire from config");
    wire.shell.enabled_on_mobile = true;
    wire.shell.default_engine = "termux".to_owned();
    wire.apply_to_flm_config(&mut cfg)
        .expect("apply_to_flm_config must succeed");
    assert!(cfg.shell.termux_bridge_enabled);
    assert!(cfg.shell.is_termux_bridge_active());

    // Open a Termux terminal session via FFI and execute a command
    let term_id =
        flm_ffi::api::terminal_open("termux".to_owned()).expect("terminal_open(termux) must work");
    let out = flm_ffi::api::terminal_write(term_id.clone(), "pkg install git".to_owned())
        .expect("terminal_write must succeed through TermuxBridgeEngine");
    assert!(
        out.contains("TERMUX_IPC_OK:apt install -y git"),
        "expected Termux pkg translation routed via IPC runner, got: {out}"
    );
    flm_ffi::api::terminal_close(term_id).expect("terminal_close must succeed");

    set_android_jni_test_handler(None);
    clear_global_termux_ipc_runner();
    drop(guard);
}

#[test]
fn test_termux_agent_shell_tool_routing() {
    use flm_agent::{Tool, tools::ShellTool};
    let guard = match TEST_LOCK.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    clear_global_termux_ipc_runner();
    set_android_jni_test_handler(Some(Box::new(|cmd: &str, _workdir: &Path| {
        TermuxIpcOutput {
            stdout: format!("AGENT_TERMUX_IPC:{cmd}\n").into_bytes(),
            stderr: Vec::new(),
            exit_code: 0,
        }
    })));
    assert!(register_android_termux_runner());

    let mut cfg = flm_config::FlmConfig::default();
    cfg.shell.enabled_on_mobile = true;
    cfg.shell.termux_bridge_enabled = true;
    cfg.shell.default_engine = Some("termux".to_owned());
    assert!(cfg.shell.is_termux_bridge_active());

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("must build tokio runtime");
    let output = rt.block_on(async {
        let tool = ShellTool::new(cfg).with_workspace_root(std::env::temp_dir());
        let args = serde_json::json!({
            "command": "pkg show openssl"
        });
        tool.execute(&args)
            .await
            .expect("ShellTool must route through TermuxBridgeEngine when termux_bridge_enabled")
    });

    set_android_jni_test_handler(None);
    clear_global_termux_ipc_runner();
    drop(guard);

    let out_str = output.to_string();
    assert!(
        out_str.contains("AGENT_TERMUX_IPC:apt-cache show openssl"),
        "expected Agent ShellTool output from Termux IPC runner, got: {out_str}"
    );
}
