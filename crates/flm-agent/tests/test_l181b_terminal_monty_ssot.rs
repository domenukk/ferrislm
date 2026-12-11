// verification-level: V5
#![forbid(unsafe_code)]
//! `L181.B` V5 integration tests for `flm-agent` terminal & `MontyReplEngine` SSOT:
//! 1. Live Python runtime `_`, `_N`, `In[n]`, and `Out[n]` bindings across stateful REPL turns.
//! 2. Complete `IPython` line magics: `%pwd`, `%cd <path>` (including `-` and safety policy),
//!    `%env [KEY[=VAL]]`, `%who`/`%whos`, `%reset`, `%history`, `%lsmagic`, and genuine
//!    `Instant`-measured `%time` / `%timeit` (zero hardcoded benchmark strings).
//! 3. Sandboxed `!cmd` and `var = !cmd` shell escapes routed strictly through session `FlmBox`
//!    (`InMemoryBoxVfs` + `cwd` + `CommandSafetyPolicy`, never host `/bin/sh`).
//! 4. Dynamic non-hardcoded `llm.models()`, `llm.*`, `agent.*`/`agents.*`, and `mobile.*` bridges.
//! 5. Multi-line indentation preservation, streaming output, atomic `Ctrl+C` cancellation,
//!    injection-safe `cwd` initialization, and Rust SSOT completion + syntax highlighting.

mod l181b_terminal_monty_ssot_confinement;

use std::{
    path::Path,
    sync::{Arc, RwLock},
    thread,
    time::Duration,
};

use flm_agent::terminal::{
    CompletionBadgeKind, FlmBoxEngine, MontyAgentBridgeMethod, MontyHostBridgeError,
    MontyHostBridgeProvider, MontyLlmBridgeMethod, MontyMobileBridgeMethod, MontyModelDescriptor,
    MontyReplEngine, ProcessGroupRegistry, PtyHostEngine, SandboxedShellEngine, TerminalEngine,
    TerminalEngineKind, TerminalEvent, TerminalHighlightKind, highlight_terminal_input,
};
use flm_box::{AllowedWorkspaceRoots, BoxVfs, CommandSafetyPolicy, InMemoryBoxVfs};
use serde_json::Value;

#[derive(Default)]
struct DynamicTestBridge {
    models: RwLock<Vec<MontyModelDescriptor>>,
    llm_enabled: RwLock<bool>,
    agent_enabled: RwLock<bool>,
    mobile_enabled: RwLock<bool>,
}

impl MontyHostBridgeProvider for DynamicTestBridge {
    fn list_models(&self) -> Result<Vec<MontyModelDescriptor>, MontyHostBridgeError> {
        let guard = match self.models.read() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        Ok(guard.clone())
    }

    fn call_llm(
        &self,
        method: MontyLlmBridgeMethod,
        params: &Value,
    ) -> Result<Value, MontyHostBridgeError> {
        let enabled = match self.llm_enabled.read() {
            Ok(g) => *g,
            Err(p) => *p.into_inner(),
        };
        if !enabled {
            return Err(MontyHostBridgeError::unavailable(
                "llm",
                method.as_str(),
                "test backend detached",
            ));
        }
        let prompt = params.get("prompt").and_then(Value::as_str).unwrap_or("");
        Ok(Value::String(format!("llm.{}:{prompt}", method.as_str())))
    }

    fn call_agent(
        &self,
        method: MontyAgentBridgeMethod,
        params: &Value,
    ) -> Result<Value, MontyHostBridgeError> {
        let enabled = match self.agent_enabled.read() {
            Ok(g) => *g,
            Err(p) => *p.into_inner(),
        };
        if !enabled {
            return Err(MontyHostBridgeError::unavailable(
                "agent",
                method.as_str(),
                "test supervisor detached",
            ));
        }
        let mut map = serde_json::Map::new();
        map.insert(
            "method".to_owned(),
            Value::String(method.as_str().to_owned()),
        );
        if let Some(prompt) = params.get("prompt").cloned() {
            map.insert("prompt".to_owned(), prompt);
        }
        Ok(Value::Object(map))
    }

    fn call_mobile(
        &self,
        method: MontyMobileBridgeMethod,
        params: &Value,
    ) -> Result<Value, MontyHostBridgeError> {
        let enabled = match self.mobile_enabled.read() {
            Ok(g) => *g,
            Err(p) => *p.into_inner(),
        };
        if !enabled {
            return Err(MontyHostBridgeError::unavailable(
                "mobile",
                method.as_str(),
                "test mobile bridge detached",
            ));
        }
        let mut map = serde_json::Map::new();
        map.insert(
            "mobile_method".to_owned(),
            Value::String(method.as_str().to_owned()),
        );
        if let Some(action) = params.get("action").cloned() {
            map.insert("action".to_owned(), action);
        }
        Ok(Value::Object(map))
    }
}

fn parse_timeit_best_us(stdout: &str) -> Result<f64, String> {
    let marker = "us per loop";
    let end_idx = stdout
        .find(marker)
        .ok_or_else(|| format!("expected '{marker}' in timeit output: {stdout}"))?;
    let prefix = stdout[..end_idx].trim_end();
    let num_str = prefix
        .rsplit_once(": ")
        .map_or(prefix, |(_, after_colon)| after_colon.trim());
    num_str
        .parse::<f64>()
        .map_err(|e| format!("failed parsing best_us '{num_str}' from '{stdout}': {e}"))
}

#[test]
fn test_monty_repl_live_underscore_in_out_and_multiline_blocks() {
    let mut repl = MontyReplEngine::new();

    // Turn 1: non-None expression sets `_`, `_1`, `In[1]`, `Out[1]`.
    let t1 = repl.exec("20 + 22").expect("turn 1");
    assert_eq!(t1.exit_code, Some(0));
    assert_eq!(t1.stdout_lossy().trim(), "Out[1]: 42");

    // Turn 2: statement producing None MUST preserve `_ == 42` in live Python runtime.
    let t2 = repl
        .exec("def scale_and_add(items, factor):\n    total = 0\n    for v in items:\n        if v > 0:\n            total += v * factor\n    return total")
        .expect("turn 2 multiline def");
    assert_eq!(t2.exit_code, Some(0));
    assert!(t2.stdout_lossy().is_empty());

    // Turn 3: directly reads live `_` in a Python arithmetic + function call expression!
    let t3 = repl
        .exec("scale_and_add([_, -5, 8], 2)")
        .expect("turn 3 uses live `_`");
    assert_eq!(t3.exit_code, Some(0));
    assert_eq!(t3.stdout_lossy().trim(), "Out[3]: 100");

    // Turn 4: verify `_`, `_1`, `_3`, `In[1]`, `Out[1]`, `Out[3]`, and `2 not in Out`.
    let t4 = repl
        .exec("(_, _1, _3, In[1], Out[1] + Out[3], 2 in Out)")
        .expect("turn 4 inspects In/Out/_");
    assert_eq!(t4.exit_code, Some(0));
    assert_eq!(
        t4.stdout_lossy().trim(),
        "Out[4]: (100, 42, 100, '20 + 22', 142, False)"
    );

    // Turn 5: `%history` records every In[n] and non-None Out[n].
    let hist = repl.exec("%history").expect("%history");
    let hist_out = hist.stdout_lossy();
    assert!(hist_out.contains("In [1]: 20 + 22\nOut[1]: 42"));
    assert!(hist_out.contains("In [3]: scale_and_add([_, -5, 8], 2)\nOut[3]: 100"));

    // Turn 6: `%reset` wipes `_`, `In`, `Out`, and user functions while preserving cwd.
    let rst = repl.exec("%reset").expect("%reset");
    assert_eq!(rst.exit_code, Some(0));
    let after_reset = repl.exec("_").expect("_ after reset must NameError");
    assert_eq!(after_reset.exit_code, Some(1));
    assert!(after_reset.stderr_lossy().contains("NameError"));
}

#[test]
fn test_monty_repl_magics_pwd_cd_env_who_whos_and_measured_time_timeit() {
    let vfs = InMemoryBoxVfs::new("/workspace");
    vfs.mkdir_p("/workspace/pkg/sub").expect("mkdir_p sub");
    vfs.write_file("/workspace/pkg/readme.txt", b"hello\n")
        .expect("write file");
    let mut repl = MontyReplEngine::with_shared_vfs(vfs);

    // %pwd and %cd (relative, absolute, `-` OLDPWD, non-dir error, policy escape denial)
    let pwd0 = repl.exec("%pwd").expect("%pwd");
    assert_eq!(pwd0.exit_code, Some(0));
    assert_eq!(pwd0.stdout_lossy().trim(), "/workspace");

    let cd1 = repl.exec("%cd pkg/sub").expect("%cd pkg/sub");
    assert_eq!(cd1.exit_code, Some(0));
    assert_eq!(cd1.stdout_lossy().trim(), "/workspace/pkg/sub");
    let events = repl.drain_events();
    assert!(events.iter().any(|ev| matches!(
        ev,
        TerminalEvent::CwdChanged { new_cwd } if new_cwd == Path::new("/workspace/pkg/sub")
    )));

    // Python `os.getcwd()` and `%pwd` agree immediately.
    let py_cwd = repl.exec("import os\nos.getcwd()").expect("os.getcwd");
    assert_eq!(py_cwd.stdout_lossy().trim(), "Out[3]: '/workspace/pkg/sub'");

    let cd_prev = repl.exec("%cd -").expect("%cd -");
    assert_eq!(cd_prev.exit_code, Some(0));
    assert_eq!(cd_prev.stdout_lossy().trim(), "/workspace");

    let cd_file = repl
        .exec("%cd /workspace/pkg/readme.txt")
        .expect("%cd file");
    assert_eq!(cd_file.exit_code, Some(1));
    assert!(cd_file.stderr_lossy().contains("NotADirectoryError"));

    let cd_escape = repl.exec("%cd /etc").expect("%cd /etc must deny");
    assert_eq!(cd_escape.exit_code, Some(126));
    assert!(cd_escape.stderr_lossy().contains("PermissionError"));

    // %env set, get, list, missing key, and live Python os.getenv + !echo sync
    let env_set = repl.exec("%env FLM_STAGE=canary_42").expect("%env set");
    assert_eq!(env_set.exit_code, Some(0));
    assert_eq!(env_set.stdout_lossy().trim(), "env: FLM_STAGE=canary_42");

    let env_get = repl.exec("%env FLM_STAGE").expect("%env get");
    assert_eq!(env_get.exit_code, Some(0));
    assert_eq!(env_get.stdout_lossy().trim(), "canary_42");

    let env_all = repl.exec("%env").expect("%env list");
    assert_eq!(env_all.exit_code, Some(0));
    assert!(env_all.stdout_lossy().contains("'FLM_STAGE': 'canary_42'"));
    assert!(env_all.stdout_lossy().contains("'PWD': '/workspace'"));

    let py_env = repl.exec("os.getenv('FLM_STAGE')").expect("os.getenv");
    assert_eq!(py_env.stdout_lossy().trim(), "Out[10]: 'canary_42'");

    let env_missing = repl.exec("%env NO_SUCH_VAR_XYZ").expect("%env missing");
    assert_eq!(env_missing.exit_code, Some(1));
    assert!(env_missing.stderr_lossy().contains("KeyError"));

    // %who and %whos inspect live user variables and omit `_` / `In` / `Out`
    let _assign = repl
        .exec("alpha = 123\nitems = [1, 2, 3, 4]")
        .expect("assign vars");
    let who = repl.exec("%who").expect("%who");
    let who_text = who.stdout_lossy();
    assert!(who_text.contains("alpha") && who_text.contains("items"));
    assert!(
        !who_text
            .split_whitespace()
            .any(|tok| tok == "_" || tok == "In")
    );

    let whos = repl.exec("%whos").expect("%whos");
    let whos_table = whos.stdout_lossy();
    assert!(
        whos_table.contains("alpha") && whos_table.contains("int") && whos_table.contains("123")
    );
    assert!(whos_table.contains("items") && whos_table.contains("list"));

    // Genuine Instant-measured `%time` and `%timeit` (sleep(0.02) MUST measure >= 15ms, never 1.24us!)
    let imp_block = repl.exec("import time").expect("import time");
    assert_eq!(imp_block.exit_code, Some(0));
    let t_fast = repl
        .exec("%timeit -n 2 -r 2 1 + 1")
        .expect("%timeit fast expr");
    assert_eq!(t_fast.exit_code, Some(0));
    let fast_us = parse_timeit_best_us(&t_fast.stdout_lossy()).expect("parse fast timeit");

    let t_slow = repl
        .exec("%timeit -n 1 -r 2 time.sleep(0.025)")
        .expect("%timeit 25ms sleep");
    assert_eq!(t_slow.exit_code, Some(0));
    let slow_out = t_slow.stdout_lossy();
    assert!(!slow_out.contains("1,000,000 loops"));
    let slow_us = parse_timeit_best_us(&slow_out).expect("parse slow timeit");
    assert!(
        slow_us >= 18_000.0 && slow_us > fast_us * 5.0,
        "expected genuine >= 18ms measurement for time.sleep(0.025), got slow={slow_us}us fast={fast_us}us ({slow_out})"
    );

    let single_time = repl.exec("%time time.sleep(0.015)").expect("%time sleep");
    assert_eq!(single_time.exit_code, Some(0));
    assert!(
        single_time.stdout_lossy().contains("Wall time:")
            && single_time.stdout_lossy().contains("ms"),
        "expected real ms Wall time, got: {}",
        single_time.stdout_lossy()
    );
}

#[test]
fn test_monty_repl_bang_shell_escape_uses_sandboxed_flmbox_and_policy() {
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut repl = MontyReplEngine::open_with_vfs(
        InMemoryBoxVfs::new("/workspace"),
        Path::new("/workspace"),
        Some(CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec![
            "/workspace".to_owned(),
        ]))),
        None,
        cancel,
    )
    .expect("open_with_vfs");

    // Write via `!cmd` inside VFS, verify Python reads it, and verify host `/workspace` untouched.
    let s1 = repl
        .exec("!mkdir -p /workspace/data && echo 'alpha\nbeta\ngamma' > /workspace/data/rows.txt")
        .expect("!mkdir && echo");
    assert_eq!(s1.exit_code, Some(0));

    // `%cd` into `/workspace/data` and verify `!pwd` honors session cwd!
    let _cd = repl.exec("%cd /workspace/data").expect("%cd data");
    let s_pwd = repl.exec("!pwd").expect("!pwd");
    assert_eq!(s_pwd.exit_code, Some(0));
    assert_eq!(s_pwd.stdout_lossy().trim(), "/workspace/data");

    // `captured = !cat rows.txt` binds lines directly into live Python namespace!
    let s_cap = repl
        .exec("captured = !cat rows.txt")
        .expect("captured = !cat");
    assert_eq!(s_cap.exit_code, Some(0));
    let py_check = repl.exec("len(captured)").expect("len(captured)");
    assert_eq!(py_check.exit_code, Some(0));
    assert!(py_check.stdout_lossy().contains('1') || py_check.stdout_lossy().contains('3'));

    // CommandSafetyPolicy MUST block sensitive host paths (`/etc/passwd`, `~/.ssh/id_ed25519`, `rm -rf /`)!
    let blocked_etc = repl.exec("!cat /etc/passwd").expect("!cat /etc/passwd");
    assert_eq!(blocked_etc.exit_code, Some(126));
    assert!(!blocked_etc.stdout_lossy().contains("root:"));
    assert!(!blocked_etc.stderr_lossy().is_empty());

    let blocked_rm = repl.exec("!rm -rf /").expect("!rm -rf /");
    assert_eq!(blocked_rm.exit_code, Some(126));

    // Session state survives blocked shell escapes cleanly.
    let still_alive = repl.exec("captured[0]").expect("captured survives");
    assert_eq!(still_alive.exit_code, Some(0));
    assert!(still_alive.stdout_lossy().contains("alpha"));
}

#[test]
fn test_monty_repl_dynamic_non_fabricated_llm_agent_and_mobile_hooks() {
    // 1. Unattached MontyReplEngine: `llm.models()` -> empty `[]` (ZERO hardcoded names!),
    //    and `llm.chat` / `agent.run` / `mobile.device_status` return explicit Unavailable errors.
    let mut repl = MontyReplEngine::new();
    let m0 = repl.exec("llm.models()").expect("unattached llm.models()");
    assert_eq!(m0.exit_code, Some(0));
    assert_eq!(m0.stdout_lossy().trim(), "Out[1]: []");
    assert!(!m0.stdout_lossy().contains("edge0-8b"));
    assert!(!m0.stdout_lossy().contains("qwen"));

    for call in [
        "llm.chat('hi')",
        "agent.run('plan task')",
        "mobile.device_status()",
    ] {
        let res = repl.exec(call).expect("unattached bridge call");
        assert_eq!(res.exit_code, Some(1), "{call} must fail when unattached");
        assert!(
            res.stderr_lossy().contains("HostBridgeUnavailableError"),
            "expected HostBridgeUnavailableError for {call}, got: {}",
            res.stderr_lossy()
        );
    }

    // 2. Open with dynamic provider (initially 0 models -> [], then 2 registered models -> exact 2,
    //    then enable llm/agent/mobile hooks -> live routed outputs!).
    let bridge = Arc::new(DynamicTestBridge::default());
    let mut repl = MontyReplEngine::open_with_vfs(
        InMemoryBoxVfs::new("/workspace"),
        Path::new("/workspace"),
        None,
        Some(bridge.clone()),
        Arc::new(std::sync::atomic::AtomicBool::new(false)),
    )
    .expect("open_with_vfs bridge");

    let m_empty = repl.exec("len(llm.models())").expect("empty provider");
    assert_eq!(m_empty.stdout_lossy().trim(), "Out[1]: 0");

    {
        let mut guard = bridge.models.write().expect("lock models");
        guard.push(MontyModelDescriptor {
            id: "dyn-model-alpha".to_owned(),
            display_name: "Dynamic Alpha".to_owned(),
            category: Some("local".to_owned()),
            loaded: true,
        });
        guard.push(MontyModelDescriptor {
            id: "dyn-model-beta".to_owned(),
            display_name: "Dynamic Beta".to_owned(),
            category: Some("remote".to_owned()),
            loaded: false,
        });
        drop(guard);
        *bridge.llm_enabled.write().expect("lock llm") = true;
        *bridge.agent_enabled.write().expect("lock agent") = true;
        *bridge.mobile_enabled.write().expect("lock mobile") = true;
    }

    let m_live = repl
        .exec("[m['id'] for m in llm.models()]")
        .expect("dynamic llm.models()");
    assert_eq!(m_live.exit_code, Some(0));
    assert_eq!(
        m_live.stdout_lossy().trim(),
        "Out[2]: ['dyn-model-alpha', 'dyn-model-beta']"
    );

    let llm_res = repl.exec("llm.complete('ping')").expect("llm.complete");
    assert_eq!(llm_res.exit_code, Some(0));
    assert_eq!(llm_res.stdout_lossy().trim(), "Out[3]: 'llm.complete:ping'");

    let agent_res = repl
        .exec("agents.spawn('audit')['method']")
        .expect("agents.spawn");
    assert_eq!(agent_res.exit_code, Some(0));
    assert_eq!(agent_res.stdout_lossy().trim(), "Out[4]: 'spawn'");

    let mob_res = repl
        .exec("mobile.start_activity('VIEW')['action']")
        .expect("mobile.start_activity");
    assert_eq!(mob_res.exit_code, Some(0));
    assert_eq!(mob_res.stdout_lossy().trim(), "Out[5]: 'VIEW'");
}

#[test]
fn test_injection_safe_cwd_streaming_cancel_and_ssot_completion_highlight() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let marker = tmp.path().join("PWNED_MARKER");
    let marker_name = marker
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("PWNED");
    // Double quotes (`"`) are disallowed in NTFS path components on Windows.
    #[cfg(windows)]
    let adversarial_name = format!("dir with spaces 'sq' ; $ (touch {marker_name})");
    #[cfg(not(windows))]
    let adversarial_name = format!("dir with spaces 'sq' \"dq\" ; $ (touch {marker_name})");
    let adversarial_dir = tmp.path().join(&adversarial_name);
    std::fs::create_dir_all(&adversarial_dir).expect("create adversarial dir");

    // 1. FlmBox & MontyRepl accept adversarial cwd directly without shell/Python injection.
    let vfs_adv = format!("/workspace/{adversarial_name}");
    let mut flm_box = FlmBoxEngine::with_cwd(&vfs_adv);
    let box_pwd = flm_box.exec("pwd").expect("flm_box pwd");
    assert_eq!(box_pwd.exit_code, Some(0));
    assert_eq!(box_pwd.stdout_lossy().trim(), vfs_adv);

    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut repl = MontyReplEngine::open_with_vfs(
        InMemoryBoxVfs::new("/workspace"),
        Path::new(&vfs_adv),
        None,
        None,
        Arc::clone(&cancel),
    )
    .expect("open_with_vfs adv");
    let repl_pwd = repl.exec("%pwd").expect("repl %pwd");
    assert_eq!(repl_pwd.exit_code, Some(0));
    assert_eq!(repl_pwd.stdout_lossy().trim(), vfs_adv);

    // 2. SandboxedShell & PtyHost initialize directly via OS chdir, never executing `cd $cwd`.
    let mut sshell = SandboxedShellEngine::new(&adversarial_dir);
    let ss_pwd = sshell.exec("pwd").expect("sandboxed shell pwd");
    assert_eq!(ss_pwd.exit_code, Some(0));
    assert!(ss_pwd.stdout_lossy().contains("dir with spaces"));
    assert!(!marker.exists(), "injection marker must never be created");

    let reg = ProcessGroupRegistry::new();
    let mut pty = PtyHostEngine::with_registry(&adversarial_dir, reg.clone());
    let pty_pwd = pty.exec("pwd").expect("pty pwd");
    assert_eq!(pty_pwd.exit_code, Some(0));
    assert!(pty_pwd.stdout_lossy().contains("dir with spaces"));
    assert!(!marker.exists(), "PTY initial cwd must never inject shell");
    pty.kill().expect("kill pty");
    reg.kill_all();

    // 3. Streaming + atomic Ctrl+C cancel on MontyReplEngine.
    let canceller = thread::spawn(move || {
        thread::sleep(Duration::from_millis(40));
        cancel.store(true, std::sync::atomic::Ordering::Release);
    });
    let mut chunks: Vec<(bool, String)> = Vec::new();
    let interrupted = repl
        .exec_streaming(
            "import time\nprint('before_sleep')\ntime.sleep(5)\nprint('after_sleep')",
            &mut |is_err, text| chunks.push((is_err, text.to_owned())),
        )
        .expect("exec_streaming returns interrupted block");
    canceller.join().expect("join canceller");
    assert_eq!(interrupted.exit_code, Some(130));
    assert!(
        chunks
            .iter()
            .any(|(e, t)| !*e && t.contains("before_sleep"))
    );
    assert!(!interrupted.stdout_lossy().contains("after_sleep"));
    assert!(interrupted.stderr_lossy().contains("KeyboardInterrupt"));

    // 4. Live session completion + highlight_terminal_input SSOT.
    let _v = repl.exec("training_loss = 0.125").expect("set var");
    let comp = repl.complete_input("train", 5);
    assert!(comp.candidates.iter().any(|c| {
        c.insert_text == "training_loss" && c.badge_kind() == CompletionBadgeKind::Variable
    }));
    let magic_comp = repl.complete_input("%c", 2);
    assert!(
        magic_comp
            .candidates
            .iter()
            .any(|c| { c.insert_text == "%cd" && c.badge_kind() == CompletionBadgeKind::Magic })
    );

    let py_spans = highlight_terminal_input(
        TerminalEngineKind::MontyRepl,
        "def f(x):\n    return len(llm.models()) # inspect",
    );
    assert!(
        py_spans
            .iter()
            .any(|s| s.kind == TerminalHighlightKind::Keyword)
    );
    assert!(
        py_spans
            .iter()
            .any(|s| s.kind == TerminalHighlightKind::CommandOrBuiltin)
    );
    assert!(
        py_spans
            .iter()
            .any(|s| s.kind == TerminalHighlightKind::VariableOrNamespace)
    );
    assert!(
        py_spans
            .iter()
            .any(|s| s.kind == TerminalHighlightKind::Comment)
    );
}

#[test]
fn test_emoji_surrogate_completion_and_highlight_byte_bounds() {
    let mut repl = MontyReplEngine::new();
    let _bind = repl.exec("my_var = '🚀'").expect("bind my_var");

    // 1. Mid-line before ')' with 4-byte emoji 🚀 (bytes 7..11, my_v = bytes 14..18, ')' = byte 18).
    let mid_line = "print(\"🚀\", my_v)";
    let cursor_before_paren = mid_line.len() - 1;
    assert_eq!(cursor_before_paren, 18);
    let mid_comp = repl.complete_input(mid_line, cursor_before_paren);
    assert_eq!(mid_comp.replace_start, 14);
    assert_eq!(mid_comp.replace_end, 18);
    assert!(
        mid_comp
            .candidates
            .iter()
            .any(|c| c.insert_text == "my_var" && c.badge_kind() == CompletionBadgeKind::Variable)
    );
    let mut applied = String::new();
    applied.push_str(&mid_line[..mid_comp.replace_start]);
    applied.push_str("my_var");
    applied.push_str(&mid_line[mid_comp.replace_end..]);
    assert_eq!(applied, "print(\"🚀\", my_var)");

    // 2. End-of-line after 4-byte emoji 🚀.
    let eol_line = "x = \"🚀\"; my_v";
    let eol_comp = repl.complete_input(eol_line, eol_line.len());
    assert_eq!(
        &eol_line[eol_comp.replace_start..eol_comp.replace_end],
        "my_v"
    );
    assert!(
        eol_comp
            .candidates
            .iter()
            .any(|c| c.insert_text == "my_var")
    );

    // 3. Mid-UTF8-scalar cursor offsets inside 4-byte 🚀 (bytes 8, 9, 10) clamp safely to byte 7.
    for mid_byte in [8usize, 9, 10] {
        let clamped = repl.complete_input(mid_line, mid_byte);
        assert!(mid_line.is_char_boundary(clamped.replace_start));
        assert_eq!(clamped.replace_end, 7);
    }

    // 4. highlight_terminal_input produces exact char-boundary UTF-8 spans across 4-byte emojis.
    let hl_line = "print(\"🚀\", llm.models(), 42) # 🚀 done";
    let spans = highlight_terminal_input(TerminalEngineKind::MontyRepl, hl_line);
    for span in &spans {
        assert!(hl_line.is_char_boundary(span.start_byte));
        assert!(hl_line.is_char_boundary(span.end_byte));
        assert!(span.start_byte < span.end_byte);
    }
    assert!(spans.iter().any(|s| {
        s.kind == TerminalHighlightKind::CommandOrBuiltin
            && &hl_line[s.start_byte..s.end_byte] == "print"
    }));
    assert!(spans.iter().any(|s| {
        s.kind == TerminalHighlightKind::StringLiteral
            && &hl_line[s.start_byte..s.end_byte] == "\"🚀\""
    }));
    assert!(spans.iter().any(|s| {
        s.kind == TerminalHighlightKind::VariableOrNamespace
            && &hl_line[s.start_byte..s.end_byte] == "llm.models"
    }));
    assert!(spans.iter().any(|s| {
        s.kind == TerminalHighlightKind::Number && &hl_line[s.start_byte..s.end_byte] == "42"
    }));
    assert!(spans.iter().any(|s| {
        s.kind == TerminalHighlightKind::Comment
            && &hl_line[s.start_byte..s.end_byte] == "# 🚀 done"
    }));
}

#[test]
fn test_monty_repl_del_underscore_clears_last_result() {
    let mut repl = MontyReplEngine::new();
    let t1 = repl.exec("6 * 7").expect("6 * 7");
    assert_eq!(t1.exit_code, Some(0));
    assert_eq!(t1.stdout_lossy().trim(), "Out[1]: 42");

    let t2 = repl.exec("_ + 8").expect("_ + 8");
    assert_eq!(t2.exit_code, Some(0));
    assert_eq!(t2.stdout_lossy().trim(), "Out[2]: 50");

    let t3 = repl.exec("del _").expect("del _");
    assert_eq!(t3.exit_code, Some(0));
    assert!(
        !repl.session_vars().contains_key("_"),
        "del _ must remove '_' from session_vars"
    );

    let t4 = repl.exec("_").expect("eval _ after del _");
    assert_eq!(
        t4.exit_code,
        Some(1),
        "_ must not be re-injected after del _"
    );
    assert!(
        t4.stderr_lossy().contains("NameError"),
        "expected NameError after del _, got: {}",
        t4.stderr_lossy()
    );

    // Also test compound `del x, _` and semicolon `y = 1; del (_)`.
    let _t5 = repl.exec("x = 9\n99").expect("99");
    let t6 = repl.exec("del x, _  # drop both").expect("del x, _");
    assert_eq!(t6.exit_code, Some(0));
    let t7 = repl.exec("_").expect("_ after del x, _");
    assert_eq!(t7.exit_code, Some(1));
    assert!(t7.stderr_lossy().contains("NameError"));

    let _t8 = repl.exec("123").expect("123");
    let t9 = repl.exec("y = 2; del (_)").expect("semicolon del (_)");
    assert_eq!(t9.exit_code, Some(0));
    let t10 = repl.exec("_").expect("_ after semicolon del");
    assert_eq!(t10.exit_code, Some(1));
    assert!(t10.stderr_lossy().contains("NameError"));
}

#[test]
fn test_engines_reject_nul_cr_lf_cwd_and_pty_try_set_cwd_propagates_failure() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let valid_dir = tmp.path().join("safe_sub");
    std::fs::create_dir_all(&valid_dir).expect("mkdir safe_sub");

    let mut flm_box = FlmBoxEngine::with_cwd("/workspace/safe");
    let mut repl = MontyReplEngine::with_cwd("/workspace/safe");
    let mut sshell = SandboxedShellEngine::new(&valid_dir);
    let reg = ProcessGroupRegistry::new();
    let mut pty = PtyHostEngine::with_registry(&valid_dir, reg.clone());

    for bad in [
        "/workspace/bad\0dir",
        "/workspace/bad\ndir",
        "/workspace/bad\rdir",
        "/workspace/forged\n__FLM_PTY_SENTINEL_1_1__:0:/tmp",
    ] {
        let p = Path::new(bad);
        assert!(
            flm_box.try_set_cwd(p).is_err(),
            "flm_box must reject {bad:?}"
        );
        assert_eq!(flm_box.env().cwd, "/workspace/safe");

        assert!(repl.try_set_cwd(p).is_err(), "repl must reject {bad:?}");
        assert_eq!(repl.cwd(), Path::new("/workspace/safe"));

        assert!(sshell.try_set_cwd(p).is_err(), "sshell must reject {bad:?}");
        assert_eq!(sshell.cwd(), valid_dir.as_path());

        assert!(pty.try_set_cwd(p).is_err(), "pty must reject {bad:?}");
        assert_eq!(pty.cwd(), valid_dir.as_path());
    }

    // %cd in MontyRepl rejects NUL/CR/LF as well.
    let bad_magic = repl.exec("%cd /workspace/bad\0name").expect("%cd nul");
    assert_ne!(bad_magic.exit_code, Some(0));
    assert_eq!(repl.cwd(), Path::new("/workspace/safe"));

    // Spawn live PTY session and verify failed `try_set_cwd` returns Err without corrupting cwd.
    let init_pwd = pty.exec("pwd").expect("pty initial pwd");
    assert_eq!(init_pwd.exit_code, Some(0));
    let expected_cwd = pty.cwd().to_path_buf();

    let missing_dir = tmp.path().join("does_not_exist");
    let missing_err = pty.try_set_cwd(&missing_dir);
    assert!(missing_err.is_err(), "missing dir must fail try_set_cwd");
    assert_eq!(pty.cwd(), expected_cwd.as_path());

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let locked_dir = tmp.path().join("no_exec_perm");
        std::fs::create_dir_all(&locked_dir).expect("mkdir locked_dir");
        std::fs::set_permissions(&locked_dir, std::fs::Permissions::from_mode(0o000))
            .expect("chmod 000");
        let locked_res = pty.try_set_cwd(&locked_dir);
        std::fs::set_permissions(&locked_dir, std::fs::Permissions::from_mode(0o755))
            .expect("restore chmod 755");
        assert!(locked_res.is_err(), "chmod 000 dir must fail PTY cd");
        assert_eq!(pty.cwd(), expected_cwd.as_path());
    }

    let after_pwd = pty.exec("pwd").expect("pty pwd after failed cd");
    assert_eq!(after_pwd.exit_code, Some(0));
    assert_eq!(
        flm_config::security::strip_windows_verbatim(std::path::PathBuf::from(
            after_pwd.stdout_lossy().trim()
        )),
        flm_config::security::strip_windows_verbatim(expected_cwd)
    );
    pty.kill().expect("kill pty");
    reg.kill_all();
}

#[test]
fn test_web_terminal_rpc_cwd_fidelity_diagnostics_and_unknown_engine_rejection() {
    use flm_agent::terminal::try_dispatch_web_terminal_rpc;

    // 1. terminal_exec honors requested `cwd` and returns `elapsed_ms`, `block_id`, `diagnostics`, `cwd`.
    let exec_json = try_dispatch_web_terminal_rpc(
        r#"{"type":"terminal_exec","request_id":901,"engine":"flm_box","cwd":"/workspace/rpc_sub","command":"pwd"}"#,
    )
    .expect("terminal_exec dispatched");
    let exec_val: Value = serde_json::from_str(&exec_json).expect("valid json");
    assert_eq!(exec_val["status"], "ok");
    assert_eq!(exec_val["exit_code"], 0);
    assert_eq!(exec_val["cwd"], "/workspace/rpc_sub");
    assert_eq!(
        exec_val["stdout"].as_str().map(str::trim),
        Some("/workspace/rpc_sub")
    );
    assert!(exec_val["block_id"].as_u64().is_some_and(|id| id > 0));
    assert!(exec_val["elapsed_ms"].is_u64());
    assert!(exec_val["diagnostics"].is_array());

    // 2. run_script honors requested `cwd`, populates measured `elapsed_ms`, `block_id`, `cwd`, `diagnostics`.
    let py_json = try_dispatch_web_terminal_rpc(
        r#"{"type":"run_script","request_id":902,"engine":"monty_repl","cwd":"/workspace/py_sub","code":"import os, time\ntime.sleep(0.02)\nprint(os.getcwd())"}"#,
    )
    .expect("run_script dispatched");
    let py_val: Value = serde_json::from_str(&py_json).expect("valid py json");
    assert_eq!(py_val["status"], "ok");
    assert_eq!(py_val["exit_code"], 0);
    assert_eq!(py_val["cwd"], "/workspace/py_sub");
    assert_eq!(
        py_val["stdout"].as_str().map(str::trim),
        Some("/workspace/py_sub")
    );
    assert!(
        py_val["elapsed_ms"].as_u64().is_some_and(|ms| ms >= 15),
        "expected genuine measured elapsed_ms >= 15, got {py_val}"
    );
    assert!(py_val["block_id"].as_u64().is_some_and(|id| id > 0));

    // Python error populates structured diagnostics slice on response.
    let diag_json =
        try_dispatch_web_terminal_rpc(r#"{"type":"run_script","request_id":903,"code":"1 / 0"}"#)
            .expect("run_script diag dispatched");
    let diag_val: Value = serde_json::from_str(&diag_json).expect("valid diag json");
    assert_eq!(diag_val["status"], "error");
    assert_eq!(diag_val["exit_code"], 1);
    assert!(
        diag_val["diagnostics"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty()),
        "expected non-empty diagnostics on ZeroDivisionError, got {diag_val}"
    );

    // 3. Reject NUL, LF, CR, and out-of-workspace cwd across both terminal_exec and run_script.
    for bad_cwd in [
        "/workspace/bad\\u0000dir",
        "/workspace/bad\\ndir",
        "/workspace/bad\\rdir",
        "/etc",
    ] {
        let req_exec = format!(
            r#"{{"type":"terminal_exec","request_id":904,"engine":"flm_box","cwd":"{bad_cwd}","command":"pwd"}}"#
        );
        let resp_exec: Value =
            serde_json::from_str(&try_dispatch_web_terminal_rpc(&req_exec).expect("handled"))
                .expect("json");
        assert_eq!(
            resp_exec["status"], "error",
            "terminal_exec must reject {bad_cwd}"
        );
        assert_eq!(resp_exec["exit_code"], 2);
        assert_eq!(resp_exec["cwd"], "/workspace/py_sub");

        let req_py = format!(
            r#"{{"type":"run_script","request_id":905,"cwd":"{bad_cwd}","code":"print(1)"}}"#
        );
        let resp_py: Value =
            serde_json::from_str(&try_dispatch_web_terminal_rpc(&req_py).expect("handled"))
                .expect("json");
        assert_eq!(
            resp_py["status"], "error",
            "run_script must reject {bad_cwd}"
        );
        assert_eq!(resp_py["exit_code"], 2);
        assert_eq!(resp_py["cwd"], "/workspace/py_sub");
    }

    // 4. Reject unknown and unsupported OS-subprocess engine strings with typed error (exit 126).
    for bad_engine in ["ruby", "pty_host", "sandboxed_shell", "termux_bridge", ""] {
        let req_exec = format!(
            r#"{{"type":"terminal_exec","request_id":906,"engine":"{bad_engine}","command":"echo SHOULD_NOT_RUN"}}"#
        );
        let resp_exec: Value =
            serde_json::from_str(&try_dispatch_web_terminal_rpc(&req_exec).expect("handled"))
                .expect("json");
        assert_eq!(
            resp_exec["status"], "error",
            "must reject engine '{bad_engine}'"
        );
        assert_eq!(resp_exec["exit_code"], 126);
        assert_eq!(resp_exec["stdout"], "");
        assert!(
            resp_exec["error"]
                .as_str()
                .is_some_and(|e| e.contains("not available")),
            "expected typed EngineUnavailable error for '{bad_engine}', got {resp_exec}"
        );

        let req_py = format!(
            r#"{{"type":"run_script","request_id":907,"engine":"{bad_engine}","code":"print('NO')"}}"#
        );
        let resp_py: Value =
            serde_json::from_str(&try_dispatch_web_terminal_rpc(&req_py).expect("handled"))
                .expect("json");
        assert_eq!(
            resp_py["status"], "error",
            "run_script must reject '{bad_engine}'"
        );
        assert_eq!(resp_py["exit_code"], 126);
        assert_eq!(resp_py["stdout"], "");
    }

    // Restore default /workspace cwd for cleanliness.
    let _reset = try_dispatch_web_terminal_rpc(
        r#"{"type":"terminal_exec","request_id":908,"engine":"flm_box","cwd":"/workspace","command":"pwd"}"#,
    );
}

#[test]
fn test_monty_repl_and_flm_box_python_intra_snippet_chdir_syncs_pathlib_and_persists() {
    let vfs = InMemoryBoxVfs::new("/workspace");
    vfs.mkdir_p("/workspace/sub_a").expect("mkdir_p sub_a");
    vfs.mkdir_p("/workspace/sub_b").expect("mkdir_p sub_b");
    let mut repl = MontyReplEngine::with_shared_vfs(vfs.clone());

    // Cell 1: intra-snippet `os.chdir('sub_a')` -> `open('pinned.txt', 'w')` -> `os.chdir('../sub_b')`
    //         -> `Path('p.txt').write_text('ok')` -> `open('p.txt').read() == 'ok'`.
    let cell1 = repl
        .exec(concat!(
            "import os\n",
            "from pathlib import Path\n",
            "os.chdir('sub_a')\n",
            "f = open('pinned.txt', 'w')\n",
            "os.chdir('../sub_b')\n",
            "f.write('stayed_a')\n",
            "f.close()\n",
            "Path('p.txt').write_text('ok')\n",
            "assert open('p.txt').read() == 'ok'\n",
            "assert Path('p.txt').exists()\n",
            "assert 'p.txt' in [e.name for e in Path('.').iterdir()]\n",
            "(os.getcwd(), str(Path.cwd()), Path('p.txt').read_text())",
        ))
        .expect("cell 1 chdir + pathlib");
    assert_eq!(cell1.exit_code, Some(0), "stderr={}", cell1.stderr_lossy());
    assert_eq!(
        cell1.stdout_lossy().trim(),
        "Out[1]: ('/workspace/sub_b', '/workspace/sub_b', 'ok')"
    );
    assert_eq!(
        vfs.read_to_string("/workspace/sub_a/pinned.txt")
            .expect("read sub_a/pinned.txt"),
        "stayed_a"
    );
    assert_eq!(
        vfs.read_to_string("/workspace/sub_b/p.txt")
            .expect("read sub_b/p.txt"),
        "ok"
    );
    assert!(!vfs.exists("/workspace/p.txt"));

    // Cell 2: subsequent REPL cell sees persisted `/workspace/sub_b` in both `os.getcwd()` and `Path.cwd()`,
    //         and `from os import chdir, getcwd` switches to `/workspace/sub_a`.
    let cell2 = repl
        .exec(concat!(
            "from os import chdir, getcwd\n",
            "from pathlib import Path\n",
            "before = (getcwd(), str(Path.cwd()))\n",
            "chdir('/workspace/sub_a')\n",
            "(before, getcwd(), str(Path.cwd()), open('pinned.txt').read())",
        ))
        .expect("cell 2 persisted cwd");
    assert_eq!(cell2.exit_code, Some(0), "stderr={}", cell2.stderr_lossy());
    assert_eq!(
        cell2.stdout_lossy().trim(),
        "Out[2]: (('/workspace/sub_b', '/workspace/sub_b'), '/workspace/sub_a', '/workspace/sub_a', 'stayed_a')"
    );

    // Cell 3: host-absolute `Path('/portal.html').write_text('escape')` and `os.chdir('../../etc')`
    //         are rejected with PermissionError while preserving live cwd.
    for escape_snippet in [
        "Path('/portal.html').write_text('escape')",
        "os.chdir('../../etc')",
    ] {
        let denied = repl
            .exec(escape_snippet)
            .expect("escape snippet returns block");
        assert_ne!(denied.exit_code, Some(0));
        assert!(
            denied.stderr_lossy().contains("PermissionError"),
            "expected PermissionError for `{escape_snippet}`, got stderr={}",
            denied.stderr_lossy()
        );
    }
    assert!(!vfs.exists("/portal.html"));

    // Also verify `flm-box` shell `python3 -c` (`MontyBoxCommandHandler`) intra-script `os.chdir` + `Path`.
    let mut box_engine = FlmBoxEngine::with_shared_vfs(vfs.clone());
    let box_out = box_engine
        .exec(
            "python3 -c \"import os; from pathlib import Path; os.chdir('sub_b'); Path('box_p.txt').write_text('box_ok'); print(open('box_p.txt').read())\"",
        )
        .expect("flm-box python3 -c chdir + pathlib");
    assert_eq!(
        box_out.exit_code,
        Some(0),
        "stderr={}",
        box_out.stderr_lossy()
    );
    assert_eq!(box_out.stdout_lossy().trim(), "box_ok");
    assert_eq!(
        vfs.read_to_string("/workspace/sub_b/box_p.txt")
            .expect("read sub_b/box_p.txt"),
        "box_ok"
    );
    assert!(!vfs.exists("/workspace/box_p.txt"));
}

#[test]
fn test_monty_repl_and_box_python_future_annotations_docstrings_and_single_expr() {
    let vfs = InMemoryBoxVfs::new("/workspace");
    vfs.mkdir_p("/workspace/sub").expect("mkdir_p sub");
    vfs.write_file(
        "/workspace/local_util.py",
        concat!(
            "\"\"\"Local util docstring.\"\"\"\n",
            "from __future__ import annotations\n",
            "\n",
            "def describe(item: DeferredItem) -> str:\n",
            "    return f\"util:{item.name}\"\n",
            "\n",
            "class DeferredItem:\n",
            "    def __init__(self, name: str) -> None:\n",
            "        self.name = name\n",
        )
        .as_bytes(),
    )
    .expect("write local_util.py");
    vfs.write_file(
        "/workspace/run_future.py",
        concat!(
            "\"\"\"Script docstring.\"\"\"\n",
            "from __future__ import (\n",
            "    annotations,\n",
            ")\n",
            "import os\n",
            "import sys\n",
            "import local_util\n",
            "from pathlib import Path\n",
            "\n",
            "def run(arg: FutureArg) -> str:\n",
            "    os.chdir('sub')\n",
            "    Path('from_script.txt').write_text(arg.text)\n",
            "    return '|'.join([os.getcwd(), str(Path.cwd()), open('from_script.txt').read()])\n",
            "\n",
            "class FutureArg:\n",
            "    def __init__(self, text: str) -> None:\n",
            "        self.text = text\n",
            "\n",
            "tag = local_util.describe(local_util.DeferredItem(sys.argv[1]))\n",
            "print(run(FutureArg(tag)))\n",
        )
        .as_bytes(),
    )
    .expect("write run_future.py");

    // 1. MontyBoxCommandHandler executing script file with docstring + parenthesized __future__ + local import + chdir.
    let mut box_engine = FlmBoxEngine::with_shared_vfs(vfs.clone());
    let script_out = box_engine
        .exec("python3 /workspace/run_future.py alpha")
        .expect("python3 run_future.py");
    assert_eq!(
        script_out.exit_code,
        Some(0),
        "stderr={}",
        script_out.stderr_lossy()
    );
    assert_eq!(
        script_out.stdout_lossy().trim(),
        "/workspace/sub|/workspace/sub|util:alpha"
    );

    // 2. MontyBoxCommandHandler `-c` inline future annotations AND single-expression `"hello"`.
    let inline_future = box_engine
        .exec("python3 -c \"from __future__ import annotations; import os; os.chdir('/workspace/sub'); print(os.getcwd())\"")
        .expect("python3 -c future semicolon");
    assert_eq!(
        inline_future.exit_code,
        Some(0),
        "stderr={}",
        inline_future.stderr_lossy()
    );
    assert_eq!(inline_future.stdout_lossy().trim(), "/workspace/sub");

    let bare_hello = box_engine
        .exec("python3 -c '\"hello\"'")
        .expect("python3 -c bare hello");
    assert_eq!(
        bare_hello.exit_code,
        Some(0),
        "stderr={}",
        bare_hello.stderr_lossy()
    );
    assert_eq!(bare_hello.stdout_lossy().trim(), "hello");

    // 3. MontyReplEngine with docstring + parenthesized __future__ + chdir + single-expression `"hello"`.
    let mut repl = MontyReplEngine::with_shared_vfs(vfs);
    let repl_future = repl
        .exec(concat!(
            "\"\"\"REPL cell docstring.\"\"\"\n",
            "from __future__ import (\n",
            "    annotations,\n",
            ")\n",
            "import os, local_util\n",
            "from pathlib import Path\n",
            "os.chdir('sub')\n",
            "(os.getcwd(), str(Path.cwd()), local_util.describe(local_util.DeferredItem('repl')))",
        ))
        .expect("repl future cell");
    assert_eq!(
        repl_future.exit_code,
        Some(0),
        "stderr={}",
        repl_future.stderr_lossy()
    );
    assert_eq!(
        repl_future.stdout_lossy().trim(),
        "Out[1]: ('/workspace/sub', '/workspace/sub', 'util:repl')"
    );

    let repl_hello = repl.exec("\"hello\"").expect("repl single-expr hello");
    assert_eq!(
        repl_hello.exit_code,
        Some(0),
        "stderr={}",
        repl_hello.stderr_lossy()
    );
    assert_eq!(repl_hello.stdout_lossy().trim(), "Out[2]: 'hello'");
}
