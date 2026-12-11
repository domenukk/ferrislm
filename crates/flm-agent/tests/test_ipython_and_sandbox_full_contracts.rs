// verification-level: V5
#![forbid(unsafe_code)]
//! Comprehensive unmocked integration tests for `IPython` (`MontyReplEngine`), `FlmBoxEngine`,
//! `SandboxedShellEngine` (Landlock containment + cancellation), `PtyHostEngine` (exclusive stderr +
//! cancellation), `CalculatorTool` (`**`), and shared workspace VFS interoperability.
#![cfg(test)]

use std::path::Path;
#[cfg(unix)]
use std::time::{Duration, Instant};

use flm_agent::terminal::{
    MontyReplEngine, TerminalEngine, WebTerminalSession, create_shared_box_and_repl_engines,
    dispatch_web_terminal_rpc,
};
#[cfg(unix)]
use flm_agent::terminal::{ProcessGroupRegistry, PtyHostEngine, SandboxedShellEngine};

#[test]
fn test_ipython_output_bindings_magics_shell_escape_and_whos_accuracy() {
    let mut repl = MontyReplEngine::new();
    repl.init().expect("init MontyReplEngine");

    // 1. Multi-line `def` + list comprehension returns `Out[1]` and tracks function without leaking locals.
    let b1 = repl
        .exec("def scale_items(xs, k):\n    local_tmp = [n * k for n in xs]\n    return local_tmp\nvals = scale_items([1, 2, 3, 4], 5)\nvals")
        .expect("exec multi-line def + listcomp");
    assert_eq!(b1.exit_code, Some(0));
    assert_eq!(b1.stdout_lossy(), "Out[1]: [5, 10, 15, 20]\n");

    // 2. Real IPython `_` and `_1` bindings evaluate inside live Python expressions.
    let b2 = repl.exec("sum(_)").expect("exec sum(_)");
    assert_eq!(b2.exit_code, Some(0));
    assert_eq!(b2.stdout_lossy(), "Out[2]: 50\n");

    // 3. `__` holds the second-most-recent output (`[5, 10, 15, 20]`), `_1` holds Out[1], `_2` holds Out[2].
    let b3 = repl
        .exec("print('combining')\nlen(__) + _2 + _1[0]")
        .expect("exec print + trailing expression");
    assert_eq!(b3.exit_code, Some(0));
    let b3_out = b3.stdout_lossy();
    assert!(
        b3_out.contains("combining\n") && b3_out.contains("Out[3]: 59\n"),
        "expected both print output and Out[3]: 59, got: {b3_out:?}"
    );

    // 4. `%pwd` reports `/workspace`; Python `!=` is NOT mistaken for `!cmd`.
    let b_pwd = repl.exec("%pwd").expect("exec %pwd");
    assert_eq!(b_pwd.exit_code, Some(0));
    assert_eq!(b_pwd.stdout_lossy().trim(), "/workspace");

    let b_neq = repl.exec("10 != 20").expect("exec inequality");
    assert_eq!(b_neq.exit_code, Some(0));
    assert!(b_neq.stdout_lossy().contains("True"));

    // 5. `%env` lists, sets, and gets environment variables visible to `!cmd` shell escapes.
    let b_env_set = repl
        .exec("%env FLM_GREETING=hello_ipython")
        .expect("set env");
    assert_eq!(b_env_set.exit_code, Some(0));
    assert!(
        b_env_set
            .stdout_lossy()
            .contains("FLM_GREETING=hello_ipython")
    );

    let b_env_get = repl.exec("%env FLM_GREETING").expect("get env");
    assert_eq!(b_env_get.exit_code, Some(0));
    assert_eq!(b_env_get.stdout_lossy().trim(), "hello_ipython");

    let b_env_all = repl.exec("%env").expect("list env");
    assert_eq!(b_env_all.exit_code, Some(0));
    assert!(
        b_env_all
            .stdout_lossy()
            .contains("'FLM_GREETING': 'hello_ipython'")
    );

    // 6. `!cmd` shell escape writes into shared VFS, expands `$FLM_GREETING`, and updates cwd.
    let b_bang = repl
        .exec("!mkdir -p /workspace/sub && echo \"$FLM_GREETING\" > /workspace/sub/msg.txt && cd /workspace/sub")
        .expect("bang shell escape");
    assert_eq!(b_bang.exit_code, Some(0));
    assert_eq!(repl.cwd(), Path::new("/workspace/sub"));

    let b_read = repl
        .exec("open('msg.txt').read().strip()")
        .expect("read file written by !cmd");
    assert_eq!(b_read.exit_code, Some(0));
    assert!(b_read.stdout_lossy().contains("'hello_ipython'"));

    // 7. `!cmd` enforces CommandSafetyPolicy against reading `.env` secrets.
    let b_seed_env = repl
        .exec("write_file('/workspace/.env', 'API_TOKEN=secret')")
        .expect("seed .env");
    assert_eq!(b_seed_env.exit_code, Some(0));
    let b_denied = repl.exec("!cat /workspace/.env").expect("denied !cat .env");
    assert_ne!(b_denied.exit_code, Some(0));
    assert!(b_denied.stderr_lossy().contains(".env"));

    // 8. `%whos` tracks `class`, tuple unpacking, augmented assign, real container types, and `del`,
    //    while excluding function-local `local_tmp` and hidden `_` / `_1` history entries.
    let b_cls = repl
        .exec("class Metric:\n    pass\ncount, label = 10, 'ok'\ncount += 5\nephemeral = {'a': 1}\ndel ephemeral")
        .expect("class + unpack + aug + del");
    assert_eq!(b_cls.exit_code, Some(0));

    let b_whos = repl.exec("%whos").expect("exec %whos");
    let whos = b_whos.stdout_lossy();
    assert!(
        whos.contains("Metric") && whos.contains("type"),
        "whos={whos}"
    );
    assert!(
        whos.contains("scale_items") && whos.contains("function"),
        "whos={whos}"
    );
    assert!(
        whos.contains("vals") && whos.contains("list"),
        "whos={whos}"
    );
    assert!(whos.contains("count") && whos.contains("15"), "whos={whos}");
    assert!(
        whos.contains("label") && whos.contains("'ok'"),
        "whos={whos}"
    );
    assert!(
        !whos.contains("local_tmp"),
        "local var leaked into %whos: {whos}"
    );
    assert!(
        !whos.contains("ephemeral"),
        "deleted var remained in %whos: {whos}"
    );
    assert!(
        !whos.contains("\n_1 "),
        "hidden _1 leaked into %whos: {whos}"
    );

    // 9. `%lsmagic` lists `%pwd`, `%env`, `%whos`, `%timeit`, and `!<shell_cmd>`.
    let b_magic = repl.exec("%lsmagic").expect("exec %lsmagic");
    assert!(b_magic.stdout_lossy().contains("%pwd"));
    assert!(b_magic.stdout_lossy().contains("%env"));
    assert!(b_magic.stdout_lossy().contains("!<shell_cmd>"));
}

#[test]
fn test_monty_repl_standalone_tools_calculator_power_and_loud_unattached_llm_errors() {
    let mut repl = MontyReplEngine::new();
    repl.init().expect("init repl");

    // 1. Standalone `tools.*` (`calculator` with `**`, `file_write`, `file_read` line slice, `edit_file`, `find_files`, `grep`).
    let b_tools = repl
        .exec(
            "p = tools.calculator(expression='2**10 + 3**2')\n\
             tools.file_write(path='/workspace/notes.txt', content='alpha\\nbeta_target\\ngamma\\n')\n\
             sliced = tools.file_read(path='/workspace/notes.txt', start_line=2, end_line=2)\n\
             tools.edit_file(path='/workspace/notes.txt', old_string='beta_target', new_string='beta_patched')\n\
             found = tools.find_files(pattern='*.txt', path='/workspace')\n\
             hits = tools.grep(query='beta_patched', path='/workspace')\n\
             st = agents.status()\n\
             ms = llm.models()\n\
             print(p['formatted'], sliced['content'], found['files'], hits['count'], isinstance(st, dict), isinstance(ms, list), len(ms))",
        )
        .expect("exec standalone tools + bridges");
    assert_eq!(
        b_tools.exit_code,
        Some(0),
        "stderr={}",
        b_tools.stderr_lossy()
    );
    let out = b_tools.stdout_lossy();
    assert!(out.contains("1033"), "out={out}");
    assert!(out.contains("beta_target"), "out={out}");
    assert!(out.contains("notes.txt"), "out={out}");
    assert!(out.contains(" 1 True True 0"), "out={out}");

    // 2. Unattached `llm.chat(...)` and `mobile.poll_events()` fail loudly with RuntimeError (never silent `None`).
    let b_llm_err = repl
        .exec("llm.chat('hello')")
        .expect("exec unattached llm.chat");
    assert_eq!(b_llm_err.exit_code, Some(1));
    assert!(
        b_llm_err.stderr_lossy().contains("RuntimeError")
            && b_llm_err.stderr_lossy().contains("InferenceBackend"),
        "stderr={}",
        b_llm_err.stderr_lossy()
    );

    let b_mob_err = repl
        .exec("mobile.poll_events()")
        .expect("exec unattached mobile.poll_events");
    assert_eq!(b_mob_err.exit_code, Some(1));
    assert!(
        b_mob_err.stderr_lossy().contains("RuntimeError"),
        "stderr={}",
        b_mob_err.stderr_lossy()
    );

    // 3. Recursion limit fails cleanly without destroying live session variables, and `kill()` preserves globals.
    let b_keep = repl.exec("survivor = 9001").expect("set survivor");
    assert_eq!(b_keep.exit_code, Some(0));
    let b_rec = repl
        .exec("def inf(n):\n    return inf(n + 1)\ninf(0)")
        .expect("infinite recursion caught");
    assert_eq!(b_rec.exit_code, Some(1));
    repl.kill().expect("kill should not destroy session state");
    let b_check = repl.exec("survivor + 1").expect("survivor still bound");
    assert_eq!(b_check.exit_code, Some(0));
    assert!(b_check.stdout_lossy().contains("9002"));

    // 4. `complete_input` completes all sandboxed tools (`tools.calc` -> `tools.calculator`) and live `survivor`.
    let comp_tool = repl.complete_input("tools.calc", 10);
    assert!(
        comp_tool
            .candidates
            .iter()
            .any(|c| c.insert_text == "tools.calculator"),
        "candidates={:?}",
        comp_tool.candidates
    );
    let comp_var = repl.complete_input("surv", 4);
    assert!(
        comp_var
            .candidates
            .iter()
            .any(|c| c.insert_text == "survivor"),
        "candidates={:?}",
        comp_var.candidates
    );
}

#[test]
fn test_web_terminal_rpc_and_host_shared_box_repl_roundtrip() {
    // 1. WebTerminalSession JSON RPC exercises the exact WASM worker path.
    let mut web = WebTerminalSession::new();
    let sh = web
        .exec_shell("mkdir -p /workspace/pkg && echo '{\"v\": 7}' > /workspace/pkg/cfg.json")
        .expect("web exec_shell");
    assert_eq!(sh.exit_code, Some(0));
    let py = web
        .exec_python("import json\njson.load(open('/workspace/pkg/cfg.json'))['v'] * 6")
        .expect("web exec_python");
    assert_eq!(py.stdout_lossy(), "Out[1]: 42\n");
    let py_under = web.exec_python("_ + 8").expect("web _ binding");
    assert_eq!(py_under.stdout_lossy(), "Out[2]: 50\n");

    let raw_rpc =
        dispatch_web_terminal_rpc(r#"{"type":"run_script","engine":"monty_repl","code":"%pwd"}"#);
    assert!(raw_rpc.contains("/workspace"), "raw_rpc={raw_rpc}");

    // 2. Host-directory shared `(FlmBoxEngine, MontyReplEngine)` mirrors real disk files bidirectionally.
    let tmp = tempfile::tempdir().expect("tempdir");
    let (mut box_eng, mut repl_eng) = create_shared_box_and_repl_engines(tmp.path(), true);
    let b_sh = box_eng
        .exec("echo 'host_shared_payload' > from_box.txt")
        .expect("write via host FlmBoxEngine");
    assert_eq!(b_sh.exit_code, Some(0));
    assert!(tmp.path().join("from_box.txt").exists());

    let b_py = repl_eng
        .exec("txt = open('from_box.txt').read().strip()\nwrite_file('from_py.txt', txt.upper())\ntxt")
        .expect("read/write via host MontyReplEngine");
    assert_eq!(b_py.exit_code, Some(0));
    assert!(b_py.stdout_lossy().contains("'host_shared_payload'"));
    let disk_upper = std::fs::read_to_string(tmp.path().join("from_py.txt")).expect("read disk");
    assert_eq!(disk_upper, "HOST_SHARED_PAYLOAD");
}

#[cfg(unix)]
#[test]
fn test_sandboxed_shell_landlock_containment_and_fast_interrupt() {
    let ws = tempfile::tempdir().expect("workspace tempdir");
    let outside = tempfile::tempdir().expect("outside tempdir");
    let outside_probe = outside.path().join("escaped_write.txt");

    let mut shell = SandboxedShellEngine::with_kernel_containment(ws.path());

    // Allowed write inside workspace succeeds, and env persists across commands.
    let ok_block = shell
        .exec("export SANDBOX_TOKEN=kept_42 && echo inside_ok > allowed.txt && cat allowed.txt")
        .expect("exec inside workspace");
    assert_eq!(ok_block.exit_code, Some(0));
    assert_eq!(ok_block.stdout_lossy().trim(), "inside_ok");
    let env_block = shell
        .exec("echo $SANDBOX_TOKEN")
        .expect("read persisted env");
    assert_eq!(env_block.stdout_lossy().trim(), "kept_42");

    // Live completion surfaces both `allowed.txt` and `$SANDBOX_TOKEN`.
    let file_comp = shell.complete_session_input("cat allow", 9);
    assert!(
        file_comp
            .candidates
            .iter()
            .any(|c| c.insert_text == "allowed.txt"),
        "file_comp={:?}",
        file_comp.candidates
    );
    let env_comp = shell.complete_session_input("echo $SANDBOX_", 14);
    assert!(
        env_comp
            .candidates
            .iter()
            .any(|c| c.insert_text == "$SANDBOX_TOKEN"),
        "env_comp={:?}",
        env_comp.candidates
    );

    // On Landlock-enabled Linux kernels, writes outside workspace_root are blocked by the kernel.
    #[cfg(target_os = "linux")]
    {
        let probe_cfg =
            flm_agent::tools::shell_sandbox::ProcessSandboxConfig::from_workspace_root(ws.path());
        match probe_cfg.prepare(flm_agent::tools::shell_sandbox::SandboxPolicy::WarnUnconfined) {
            Ok(flm_agent::tools::shell_sandbox::PreparedContainment::Enforced { .. }) => {
                let escape_cmd = format!("echo nope > '{}'", outside_probe.display());
                let denied = shell.exec(&escape_cmd).expect("exec blocked write");
                assert_ne!(denied.exit_code, Some(0));
                assert!(
                    !outside_probe.exists(),
                    "Landlock must block writes outside workspace_root"
                );
            }
            Ok(flm_agent::tools::shell_sandbox::PreparedContainment::Unconfined { warning }) => {
                assert_ne!(format!("{warning:?}"), "");
            }
            Err(err) => panic!("unexpected Landlock probe error: {err}"),
        }
    }

    // `cd` outside workspace_root is rejected.
    let escape_cd = shell.exec(&format!("cd '{}'", outside.path().display()));
    assert!(escape_cd.is_err(), "cd escaping workspace root must error");

    // Interrupting an in-flight `sleep 60` terminates the child process group quickly.
    let interrupt = shell.interrupt_handle();
    let killer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(80));
        assert!(
            interrupt.interrupt(),
            "active sandboxed shell child should be signalled"
        );
    });
    let started = Instant::now();
    let cancelled = shell.exec("sleep 60").expect("cancelled sleep block");
    let elapsed = started.elapsed();
    killer.join().expect("join killer thread");
    assert_eq!(cancelled.exit_code, Some(130));
    assert!(
        elapsed < Duration::from_secs(2),
        "interrupt must cancel sleep 60 promptly, took {elapsed:?}"
    );
}

#[cfg(unix)]
#[test]
fn test_pty_host_stderr_separation_exit_code_and_fast_interrupt() {
    let ws = tempfile::tempdir().expect("tempdir");
    std::fs::write(ws.path().join("pty_target.rs"), "fn main() {}\n").expect("seed file");
    let registry = ProcessGroupRegistry::new();
    let mut pty = PtyHostEngine::with_registry(ws.path(), registry.clone());

    let fail_block = pty
        .exec("printf 'out_line\\n'; printf 'err_line\\n' >&2; (exit 37)")
        .expect("exec PTY with stderr + exit 37");
    assert_eq!(fail_block.exit_code, Some(37));
    assert_eq!(fail_block.stdout_lossy().trim(), "out_line");
    assert_eq!(fail_block.stderr_lossy().trim(), "err_line");

    let comp = pty.complete_session_input("cat pty_t", 9);
    assert!(
        comp.candidates
            .iter()
            .any(|c| c.insert_text == "pty_target.rs"),
        "comp={:?}",
        comp.candidates
    );

    let interrupt = pty.interrupt_handle();
    let canceller = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(100));
        assert!(
            interrupt.interrupt(),
            "active PTY group should be signalled"
        );
    });
    let started = Instant::now();
    let interrupted = pty.exec("sleep 60").expect("interrupted PTY sleep");
    let elapsed = started.elapsed();
    canceller.join().expect("join canceller");
    assert_eq!(interrupted.exit_code, Some(130));
    assert!(
        elapsed < Duration::from_secs(2),
        "PTY interrupt must finish promptly, took {elapsed:?}"
    );
    drop(pty);
    assert_eq!(
        registry.active_count(),
        0,
        "ProcessGroupRegistry must have zero leaked children after drop"
    );
}
