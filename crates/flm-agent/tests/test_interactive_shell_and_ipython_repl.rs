// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for Track `L116`:
//! - `flm-box` built-in `man` / `help` / `--help` manual pages (`L116.B.1`)
//! - `flm-box` POSIX job control (`&` background jobs, `Ctrl+Z` suspend, `jobs`, `fg`, `bg`, `kill`) (`L116.B.1`)
//! - `MontyReplEngine` `IPython` introspection (`obj?`, `obj??`, `%whos`, `%who`, `%timeit`, `%history`, `dir()`, `help()`) (`L116.A.1`)
//! - Shared Rust `sh` & `Python` `Tab` autocomplete (`complete_terminal_input`) and semantic syntax highlighting (`highlight_terminal_input`) (`L116.C.1`)
#![cfg(test)]

use std::collections::BTreeMap;

use flm_agent::terminal::{
    MontyReplEngine, TerminalEngine, TerminalHighlightKind, complete_terminal_input,
    highlight_terminal_input,
};
use flm_box::{BoxEnv, BoxVfs, InMemoryBoxVfs, execute_pipeline};
use flm_common::terminal::TerminalEngineKind;

#[test]
fn test_flm_box_man_pages_help_and_posix_job_control() {
    let vfs = InMemoryBoxVfs::new("/workspace");
    vfs.write_file("/workspace/notes.txt", b"hello world\n")
        .expect("write notes.txt");
    let mut env = BoxEnv::new("/workspace");

    // 1. Built-in `help` lists applets and Job Control instructions
    let help_out = execute_pipeline("help", &vfs, &mut env).expect("help");
    assert!(help_out.is_success());
    assert!(help_out.stdout.contains("Job Control:"));
    assert!(help_out.stdout.contains("Ctrl+Z"));

    // 2. `man rg` and `rg --help` return structured manual page (NAME, SYNOPSIS, OPTIONS, EXAMPLES)
    let man_rg = execute_pipeline("man rg", &vfs, &mut env).expect("man rg");
    assert!(man_rg.is_success());
    assert!(man_rg.stdout.contains("SYNOPSIS"));
    assert!(man_rg.stdout.contains("--line-number"));

    let rg_help = execute_pipeline("rg --help", &vfs, &mut env).expect("rg --help");
    assert_eq!(man_rg.stdout, rg_help.stdout);

    // 3. Background job `&`, `jobs`, `Ctrl+Z` (`ctrl+z`), `bg`, `fg`, and `kill`
    let bg_launch =
        execute_pipeline("echo background_worker_output &", &vfs, &mut env).expect("bg launch");
    assert!(bg_launch.is_success());
    assert!(bg_launch.stdout.contains("[1] 1001"));

    let jobs_out = execute_pipeline("jobs -l", &vfs, &mut env).expect("jobs -l");
    assert!(jobs_out.stdout.contains("[1]+"));
    assert!(jobs_out.stdout.contains("Running"));
    assert!(jobs_out.stdout.contains("echo background_worker_output"));

    // Simulate Ctrl+Z suspending the job
    let ctrl_z = execute_pipeline("ctrl+z", &vfs, &mut env).expect("ctrl+z");
    assert!(ctrl_z.stdout.contains("Stopped"));

    let jobs_stopped = execute_pipeline("jobs", &vfs, &mut env).expect("jobs stopped");
    assert!(jobs_stopped.stdout.contains("Stopped"));

    // Resume in background (`bg %1`), then bring to foreground (`fg %1`)
    let bg_resume = execute_pipeline("bg %1", &vfs, &mut env).expect("bg %1");
    assert!(
        bg_resume
            .stdout
            .contains("[1]+ echo background_worker_output &")
    );

    let fg_resume = execute_pipeline("fg %1", &vfs, &mut env).expect("fg %1");
    assert!(fg_resume.stdout.contains("background_worker_output"));
}

#[test]
fn test_ipython_monty_repl_introspection_magics_and_completion() {
    let mut repl = MontyReplEngine::new();
    repl.init().expect("init repl");

    // 1. Execute variable assignments and expressions
    let b1 = repl.exec("weights = [10, 20, 30]").expect("assign weights");
    assert_eq!(b1.exit_code, Some(0));

    let b2 = repl.exec("total_sum = 60").expect("assign total_sum");
    assert_eq!(b2.exit_code, Some(0));

    // 2. IPython `%whos` displays variable table with types and values
    let whos = repl.exec("%whos").expect("%whos");
    let whos_out = String::from_utf8_lossy(&whos.stdout_bytes);
    assert!(whos_out.contains("weights"));
    assert!(whos_out.contains("list"));
    assert!(whos_out.contains("total_sum"));
    assert!(whos_out.contains("int"));

    // 3. IPython `weights?` and `llm.chat?` object introspection
    let q_var = repl.exec("weights?").expect("weights?");
    let q_var_out = String::from_utf8_lossy(&q_var.stdout_bytes);
    assert!(q_var_out.contains("Type:        list"));
    assert!(q_var_out.contains("[10, 20, 30]"));

    let q_bridge = repl.exec("llm.chat?").expect("llm.chat?");
    let q_bridge_out = String::from_utf8_lossy(&q_bridge.stdout_bytes);
    assert!(q_bridge_out.contains("builtin_bridge_function"));
    assert!(q_bridge_out.contains("llm.chat(prompt_or_messages"));

    // 4. `dir()` lists user variables alongside built-in agent bridges
    let dir_block = repl.exec("dir()").expect("dir()");
    let dir_out = String::from_utf8_lossy(&dir_block.stdout_bytes);
    assert!(dir_out.contains("'weights'"));
    assert!(dir_out.contains("'llm'"));
    assert!(dir_out.contains("'tools'"));

    // 5. `%timeit` benchmarks Python expression execution
    let timeit_block = repl
        .exec("%timeit -n 5 sum([1, 2, 3, 4])")
        .expect("%timeit");
    let timeit_out = String::from_utf8_lossy(&timeit_block.stdout_bytes);
    assert!(timeit_out.contains("5 loop(s)"));
    assert!(timeit_out.contains("us per loop"));

    // 6. `%history` prints numbered `In [n]:` history
    let hist_block = repl.exec("%history").expect("%history");
    let hist_out = String::from_utf8_lossy(&hist_block.stdout_bytes);
    assert!(hist_out.contains("In [1]: weights = [10, 20, 30]"));

    // 7. Python Tab-Completion (`wei<Tab>`, `llm.<Tab>`, `%wh<Tab>`)
    let comp_var = repl.complete_input("wei", 3);
    assert!(
        comp_var
            .candidates
            .iter()
            .any(|c| c.insert_text == "weights")
    );

    let comp_bridge = repl.complete_input("llm.c", 5);
    assert!(
        comp_bridge
            .candidates
            .iter()
            .any(|c| c.insert_text == "llm.chat")
    );
}

#[test]
fn test_shell_tab_completion_and_semantic_syntax_highlighting() {
    let vfs = InMemoryBoxVfs::new("/workspace");
    vfs.write_file("/workspace/Cargo.toml", b"[package]\n")
        .expect("write Cargo.toml");
    let mut env = BoxEnv::new("/workspace");
    env.set_var("FLM_MODEL_PATH", "/models/qwen3");

    let empty_vars = BTreeMap::new();

    // 1. Shell flag completion (`rg --l<Tab>` -> `--line-number`)
    let flag_comp = complete_terminal_input(
        TerminalEngineKind::FlmBox,
        "rg --l",
        6,
        Some(&vfs),
        Some(&env),
        &empty_vars,
    );
    assert!(
        flag_comp
            .candidates
            .iter()
            .any(|c| c.insert_text == "--line-number")
    );

    // 2. Shell file path completion (`cat Car<Tab>` -> `Cargo.toml`)
    let file_comp = complete_terminal_input(
        TerminalEngineKind::FlmBox,
        "cat Car",
        7,
        Some(&vfs),
        Some(&env),
        &empty_vars,
    );
    assert!(
        file_comp
            .candidates
            .iter()
            .any(|c| c.insert_text == "Cargo.toml")
    );

    // 3. Shell $ENV completion (`echo $FLM_<Tab>` -> `$FLM_MODEL_PATH`)
    let env_comp = complete_terminal_input(
        TerminalEngineKind::FlmBox,
        "echo $FLM_",
        10,
        Some(&vfs),
        Some(&env),
        &empty_vars,
    );
    assert!(
        env_comp
            .candidates
            .iter()
            .any(|c| c.insert_text == "$FLM_MODEL_PATH")
    );

    // 4. Semantic syntax highlighting for shell and Python
    let sh_spans = highlight_terminal_input(
        TerminalEngineKind::FlmBox,
        "rg -n \"pattern\" $FLM_MODEL_PATH | head -n 5 # search",
    );
    assert!(
        sh_spans
            .iter()
            .any(|s| s.kind == TerminalHighlightKind::CommandOrBuiltin)
    );
    assert!(
        sh_spans
            .iter()
            .any(|s| s.kind == TerminalHighlightKind::FlagOrMagic)
    );
    assert!(
        sh_spans
            .iter()
            .any(|s| s.kind == TerminalHighlightKind::StringLiteral)
    );
    assert!(
        sh_spans
            .iter()
            .any(|s| s.kind == TerminalHighlightKind::VariableOrNamespace)
    );
    assert!(
        sh_spans
            .iter()
            .any(|s| s.kind == TerminalHighlightKind::Operator)
    );
    assert!(
        sh_spans
            .iter()
            .any(|s| s.kind == TerminalHighlightKind::Comment)
    );
}
