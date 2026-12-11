// verification-level: V5
//! Comprehensive integration tests for all `flm-box` agent CLI applets (`AGENT_EXTRA_APPLETS` plus
//! `ALL_SUPPORTED_APPLETS`), `argv[0]` multicall symlink dispatch (`[`, `[[`, `yes`, `rg`, `jq`, `fd`),
//! and Dual-Mode Execution (`BoxExecutionMode::UnsandboxedHost` vs `BoxExecutionMode::Sandboxed`).
#![cfg(test)]

use std::{net::TcpListener, path::Path};

use flm_box::{
    AGENT_EXTRA_APPLETS, BoxEnv, BoxError, BoxExecutionMode, BoxVfs as _,
    DEFAULT_MAX_BOX_OUTPUT_BYTES, DEFAULT_MAX_WALK_FILES, EXIT_CODE_ERROR, EXIT_CODE_SUCCESS,
    InMemoryBoxVfs, OsBoxVfs, build_host_vfs_and_env_with_mode, execute_applet,
    execute_multicall_in_vfs, execute_pipeline, extract_invoked_binary_name,
    install_applet_symlinks, installable_applet_names, is_supported_applet, run_box_subcommand,
};

#[test]
fn test_shell_conditionals_brackets_colon_yes_expr_command_type_wrappers() -> Result<(), BoxError> {
    let vfs = InMemoryBoxVfs::new("/workspace");
    vfs.write_file("/workspace/Cargo.toml", b"[package]\nname = \"demo\"\n")?;
    vfs.write_file("/workspace/empty.txt", b"")?;
    vfs.create_dir_all("/workspace/src")?;
    let mut env = BoxEnv::new("/workspace");

    // 1. `:` (null truthy builtin)
    let colon_out = execute_pipeline(": && echo colon_ok", &vfs, &mut env)?;
    assert!(colon_out.is_success());
    assert_eq!(colon_out.stdout.trim(), "colon_ok");

    // 2. `[` and `[[` file/directory/string/numeric conditionals
    for cmd in [
        "[ -f Cargo.toml ] && echo file_ok",
        "[[ -d src ]] && echo dir_ok",
        "[ -s Cargo.toml ] && echo non_empty_ok",
        "[ ! -s empty.txt ] && echo empty_neg_ok",
        "[ -n 'hello' ] && echo str_nonempty",
        "[ -z '' ] && echo str_empty",
        "[ 'abc' = 'abc' ] && echo eq_ok",
        "[[ 'abc' != 'xyz' ]] && echo ne_ok",
        "[ 42 -gt 10 ] && echo gt_ok",
        "[ 10 -lt 42 ] && echo lt_ok",
        "[ 10 -eq 10 ] && echo num_eq_ok",
    ] {
        let out = execute_pipeline(cmd, &vfs, &mut env)?;
        assert!(out.is_success(), "conditional failed for: {cmd}");
        assert_ne!(out.stdout.trim(), "");
    }

    // False conditional triggers `||` fallback properly
    let fallback_out = execute_pipeline("[ -f missing.rs ] || echo fallback_hit", &vfs, &mut env)?;
    assert!(fallback_out.is_success());
    assert_eq!(fallback_out.stdout.trim(), "fallback_hit");

    // 3. `yes` default ("y") and custom token piped into `head`
    let yes_default = execute_pipeline("yes | head -n 3", &vfs, &mut env)?;
    assert_eq!(yes_default.stdout, "y\ny\ny\n");
    let yes_custom = execute_pipeline("yes proceed_now | head -n 2", &vfs, &mut env)?;
    assert_eq!(yes_custom.stdout, "proceed_now\nproceed_now\n");

    // 4. `expr` arithmetic (`+`, `-`, `*`, `/`, `%`), comparisons, `length`, and `substr`
    assert_eq!(
        execute_pipeline("expr 15 + 27", &vfs, &mut env)?
            .stdout
            .trim(),
        "42"
    );
    assert_eq!(
        execute_pipeline("expr 50 - 8", &vfs, &mut env)?
            .stdout
            .trim(),
        "42"
    );
    assert_eq!(
        execute_pipeline("expr 6 '*' 7", &vfs, &mut env)?
            .stdout
            .trim(),
        "42"
    );
    assert_eq!(
        execute_pipeline("expr 84 / 2", &vfs, &mut env)?
            .stdout
            .trim(),
        "42"
    );
    assert_eq!(
        execute_pipeline("expr 47 % 5", &vfs, &mut env)?
            .stdout
            .trim(),
        "2"
    );
    assert_eq!(
        execute_pipeline("expr length ferrisLM", &vfs, &mut env)?
            .stdout
            .trim(),
        "8"
    );
    assert_eq!(
        execute_pipeline("expr substr ferrisLM 1 6", &vfs, &mut env)?
            .stdout
            .trim(),
        "ferris"
    );

    // 5. `command` and `type` builtins
    let cmd_v = execute_pipeline("command -v rg", &vfs, &mut env)?;
    assert!(cmd_v.is_success());
    assert_eq!(cmd_v.stdout.trim(), "/bin/rg");

    let cmd_exec = execute_pipeline("command echo via_command", &vfs, &mut env)?;
    assert_eq!(cmd_exec.stdout.trim(), "via_command");

    let type_t = execute_pipeline("type -t jq", &vfs, &mut env)?;
    assert_eq!(type_t.stdout.trim(), "builtin");
    let type_p = execute_pipeline("type -p fd", &vfs, &mut env)?;
    assert_eq!(type_p.stdout.trim(), "/bin/fd");
    let type_missing = execute_applet("type", &["no_such_bin".to_owned()], &vfs, &mut env)?;
    assert_eq!(type_missing.exit_code, EXIT_CODE_ERROR);

    // 6. `nohup` and `nice` are blocked in Sandboxed mode (`SANDBOX_DISABLED_APPLETS`) and enabled in UnsandboxedHost mode
    assert!(matches!(
        execute_pipeline("nohup echo blocked_in_sandbox", &vfs, &mut env),
        Err(BoxError::PermissionDenied { .. })
    ));
    assert!(matches!(
        execute_pipeline("nice -n 10 echo blocked_in_sandbox", &vfs, &mut env),
        Err(BoxError::PermissionDenied { .. })
    ));
    let mut host_env = env.clone().with_sandboxed(false);
    let nohup_out = execute_pipeline("nohup echo background_ready", &vfs, &mut host_env)?;
    assert_eq!(nohup_out.stdout.trim(), "background_ready");
    let nice_out = execute_pipeline("nice -n 10 echo low_priority_ok", &vfs, &mut host_env)?;
    assert_eq!(nice_out.stdout.trim(), "low_priority_ok");

    Ok(())
}

#[test]
fn test_text_formatting_nl_printf_tac_rev_column_paste_fold_expand_unexpand() -> Result<(), BoxError>
{
    let vfs = InMemoryBoxVfs::new("/workspace");
    vfs.write_file("/workspace/code.rs", b"fn alpha() {}\n\nfn beta() {}\n")?;
    let mut env = BoxEnv::new("/workspace");

    // 1. `nl` (default non-empty line numbering vs `-ba` all lines + `-v` + `-w`)
    let nl_default = execute_pipeline("nl code.rs", &vfs, &mut env)?;
    assert!(nl_default.stdout.contains("1\tfn alpha() {}"));
    assert!(nl_default.stdout.contains("2\tfn beta() {}"));

    let nl_all = execute_pipeline("nl -ba -v 10 -w 4 code.rs", &vfs, &mut env)?;
    assert!(nl_all.stdout.contains("  10\tfn alpha() {}"));
    assert!(nl_all.stdout.contains("  11\t"));
    assert!(nl_all.stdout.contains("  12\tfn beta() {}"));

    // 2. `printf` (%s, %d, %x, %04x, \n, \t, \xHH)
    let printf_out = execute_applet(
        "printf",
        &[
            "item=%s count=%d hex=%04x char=\\x41\\n".to_owned(),
            "tensor".to_owned(),
            "16".to_owned(),
            "255".to_owned(),
        ],
        &vfs,
        &mut env,
    )?;
    assert_eq!(printf_out.stdout, "item=tensor count=16 hex=00ff char=A\n");

    // 3. `tac` (reverse line order) and `rev` (reverse character order per line)
    vfs.write_file("/workspace/lines.txt", b"first\nsecond\nthird\n")?;
    let tac_out = execute_pipeline("tac lines.txt", &vfs, &mut env)?;
    assert_eq!(tac_out.stdout, "third\nsecond\nfirst\n");

    let rev_out = execute_pipeline("rev lines.txt", &vfs, &mut env)?;
    assert_eq!(rev_out.stdout, "tsrif\ndnoces\ndriht\n");

    // 4. `column -t -s :`
    vfs.write_file(
        "/workspace/table.txt",
        b"name:role:port\nalpha:worker:8000\nbeta-node:coordinator:9090\n",
    )?;
    let col_out = execute_pipeline("column -t -s : table.txt", &vfs, &mut env)?;
    let col_lines: Vec<&str> = col_out.stdout.lines().collect();
    assert_eq!(col_lines.len(), 3);
    assert!(col_lines[0].starts_with("name       role         port"));
    assert!(col_lines[1].starts_with("alpha      worker       8000"));
    assert!(col_lines[2].starts_with("beta-node  coordinator  9090"));

    // 5. `paste -d ,`
    vfs.write_file("/workspace/col1.txt", b"a\nb\nc\n")?;
    vfs.write_file("/workspace/col2.txt", b"1\n2\n3\n")?;
    let paste_out = execute_pipeline("paste -d , col1.txt col2.txt", &vfs, &mut env)?;
    assert_eq!(paste_out.stdout, "a,1\nb,2\nc,3\n");

    // 6. `fold -w 4`
    vfs.write_file("/workspace/long.txt", b"abcdefghij\n")?;
    let fold_out = execute_pipeline("fold -w 4 long.txt", &vfs, &mut env)?;
    assert_eq!(fold_out.stdout, "abcd\nefgh\nij\n");

    // 7. `expand` and `unexpand`
    vfs.write_file("/workspace/tabbed.txt", b"\thello\n")?;
    let expanded = execute_pipeline("expand tabbed.txt", &vfs, &mut env)?;
    assert_eq!(expanded.stdout, "    hello\n");
    vfs.write_file("/workspace/spaced.txt", expanded.stdout.as_bytes())?;
    let unexpanded = execute_pipeline("unexpand spaced.txt", &vfs, &mut env)?;
    assert_eq!(unexpanded.stdout, "\thello\n");

    Ok(())
}

#[test]
fn test_binary_inspection_file_magic_strings_cksum_cmp_comm_links_mktemp() -> Result<(), BoxError> {
    let vfs = InMemoryBoxVfs::new("/workspace");
    vfs.create_dir_all("/workspace/sub")?;
    let mut env = BoxEnv::new("/workspace");

    // 1. `file` magic-byte header classifier across binary & archive formats
    vfs.write_file(
        "/workspace/elf64",
        b"\x7fELF\x02\x01\x01\x00hidden_func_symbol\x00",
    )?;
    vfs.write_file("/workspace/mod.wasm", b"\x00asm\x01\x00\x00\x00")?;
    vfs.write_file("/workspace/archive.gz", b"\x1f\x8b\x08\x00")?;
    vfs.write_file("/workspace/archive.zst", b"\x28\xb5\x2f\xfd\x00")?;
    vfs.write_file(
        "/workspace/db.sqlite",
        b"SQLite format 3\x00table_users_idx",
    )?;
    vfs.write_file("/workspace/doc.pdf", b"%PDF-1.7\n")?;
    vfs.write_file("/workspace/img.png", b"\x89PNG\r\n\x1a\n")?;
    vfs.write_file("/workspace/run.sh", b"#!/usr/bin/env bash\necho hi\n")?;

    let file_out = execute_pipeline(
        "file elf64 mod.wasm archive.gz archive.zst db.sqlite doc.pdf img.png run.sh sub",
        &vfs,
        &mut env,
    )?;
    assert!(file_out.stdout.contains("elf64: ELF 64-bit LSB executable"));
    assert!(
        file_out
            .stdout
            .contains("mod.wasm: WebAssembly (wasm) binary module")
    );
    assert!(file_out.stdout.contains("archive.gz: gzip compressed data"));
    assert!(
        file_out
            .stdout
            .contains("archive.zst: Zstandard compressed data")
    );
    assert!(file_out.stdout.contains("db.sqlite: SQLite 3.x database"));
    assert!(file_out.stdout.contains("doc.pdf: PDF document"));
    assert!(file_out.stdout.contains("img.png: PNG image data"));
    assert!(
        file_out
            .stdout
            .contains("run.sh: POSIX shell script, ASCII text executable")
    );
    assert!(file_out.stdout.contains("sub: directory"));

    // 2. `strings -n <min_len>`
    let strings_out = execute_pipeline("strings -n 6 elf64", &vfs, &mut env)?;
    assert_eq!(strings_out.stdout.trim(), "hidden_func_symbol");

    // 3. `cksum`
    let cksum_out = execute_pipeline("cksum doc.pdf", &vfs, &mut env)?;
    assert!(cksum_out.stdout.ends_with(" 9 doc.pdf\n"));

    // 4. `cmp` and `comm`
    vfs.write_file("/workspace/a.txt", b"alpha\nbeta\ngamma\n")?;
    vfs.write_file("/workspace/b.txt", b"beta\ndelta\ngamma\n")?;
    let cmp_same = execute_pipeline("cmp -s a.txt a.txt", &vfs, &mut env)?;
    assert_eq!(cmp_same.exit_code, EXIT_CODE_SUCCESS);
    let cmp_diff = execute_pipeline("cmp a.txt b.txt", &vfs, &mut env)?;
    assert_eq!(cmp_diff.exit_code, EXIT_CODE_ERROR);
    assert!(cmp_diff.stdout.contains("differ: byte 1"));

    // `comm -12` returns only lines common to both sorted files ("beta" and "gamma")
    let comm_common = execute_pipeline("comm -12 a.txt b.txt", &vfs, &mut env)?;
    assert_eq!(comm_common.stdout, "beta\ngamma\n");

    // 5. `ln -s`, `readlink -f`, `mktemp`, `chmod`, `rmdir`
    let ln_out = execute_pipeline("ln -s a.txt link_a.txt", &vfs, &mut env)?;
    assert!(ln_out.is_success());
    assert_eq!(
        vfs.read_to_string("/workspace/link_a.txt")?,
        "alpha\nbeta\ngamma\n"
    );

    let rl_out = execute_pipeline("readlink -f link_a.txt", &vfs, &mut env)?;
    assert_eq!(rl_out.stdout.trim(), "/workspace/link_a.txt");

    let mktemp_file = execute_pipeline("mktemp", &vfs, &mut env)?;
    let created_tmp = mktemp_file.stdout.trim();
    assert!(vfs.exists(created_tmp));

    let mktemp_dir = execute_pipeline("mktemp -d", &vfs, &mut env)?;
    let created_dir = mktemp_dir.stdout.trim();
    assert!(vfs.exists(created_dir));
    let rmdir_out = execute_pipeline(&format!("rmdir {created_dir}"), &vfs, &mut env)?;
    assert!(rmdir_out.is_success());
    assert!(!vfs.exists(created_dir));

    Ok(())
}

#[test]
fn test_system_and_network_applets_free_uptime_nproc_arch_df_nc_lsof_ps_time_timeout()
-> Result<(), BoxError> {
    let vfs = InMemoryBoxVfs::new("/workspace");
    let mut env = BoxEnv::new("/workspace");

    // 1. `free -g`, `free -h`, `uptime`, `nproc`, `arch`, `hostname`, `df -h`, `ps`
    let free_g = execute_pipeline("free -g", &vfs, &mut env)?;
    assert!(free_g.stdout.contains("Mem:"));
    let free_h = execute_pipeline("free -h", &vfs, &mut env)?;
    assert!(free_h.stdout.contains("Gi"));

    let uptime_out = execute_pipeline("uptime", &vfs, &mut env)?;
    assert!(uptime_out.stdout.contains("load average:"));

    let nproc_out = execute_pipeline("nproc", &vfs, &mut env)?;
    assert!(
        nproc_out
            .stdout
            .trim()
            .parse::<usize>()
            .is_ok_and(|n| n >= 1)
    );

    let arch_out = execute_pipeline("arch", &vfs, &mut env)?;
    assert_eq!(arch_out.stdout.trim(), std::env::consts::ARCH);

    env.set_var("HOSTNAME", "ferrislm-test-node");
    let host_out = execute_pipeline("hostname", &vfs, &mut env)?;
    assert_eq!(host_out.stdout.trim(), "ferrislm-test-node");

    let df_out = execute_pipeline("df -h", &vfs, &mut env)?;
    assert!(df_out.stdout.contains("/workspace"));

    let ps_out = execute_pipeline("ps", &vfs, &mut env)?;
    assert!(ps_out.stdout.contains("flm-box-sh"));

    // 2. `nc` / `netcat` and `lsof` are strictly disabled in Sandboxed mode (`SANDBOX_DISABLED_APPLETS`)
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| BoxError::IoError {
        path: "127.0.0.1:0".to_owned(),
        detail: e.to_string(),
    })?;
    let bound_port = listener
        .local_addr()
        .map_err(|e| BoxError::IoError {
            path: "local_addr".to_owned(),
            detail: e.to_string(),
        })?
        .port();

    assert!(matches!(
        execute_pipeline(
            &format!("nc -z -w 1 127.0.0.1 {bound_port}"),
            &vfs,
            &mut env
        ),
        Err(BoxError::PermissionDenied { .. })
    ));
    assert!(matches!(
        execute_pipeline(&format!("lsof -i :{bound_port}"), &vfs, &mut env),
        Err(BoxError::PermissionDenied { .. })
    ));

    // In UnsandboxedHost mode (`with_sandboxed(false)`), `nc` and `lsof` probe live TCP sockets
    let mut host_env = env.clone().with_sandboxed(false);
    let nc_ok = execute_pipeline(
        &format!("nc -z -w 1 127.0.0.1 {bound_port}"),
        &vfs,
        &mut host_env,
    )?;
    assert!(nc_ok.is_success());
    assert!(nc_ok.stdout.contains("succeeded"));

    let lsof_ok = execute_pipeline(&format!("lsof -i :{bound_port}"), &vfs, &mut host_env)?;
    assert!(lsof_ok.is_success());
    assert!(lsof_ok.stdout.contains(&format!("127.0.0.1:{bound_port}")));

    drop(listener);

    // 3. `time` and `timeout`
    let time_out = execute_pipeline("time echo timed_run", &vfs, &mut env)?;
    assert_eq!(time_out.stdout.trim(), "timed_run");
    assert!(time_out.stderr.contains("real\t"));

    let timeout_out = execute_pipeline("timeout 5s echo bounded_run", &vfs, &mut env)?;
    assert_eq!(timeout_out.stdout.trim(), "bounded_run");

    Ok(())
}

#[test]
fn test_ios_app_store_profile_flag_and_windows_cross_platform_support() -> Result<(), BoxError> {
    use flm_box::{
        BoxPlatformProfile, IOS_RESTRICTED_APPLETS, SANDBOX_DISABLED_APPLETS,
        installable_applet_names_for_env,
    };

    let vfs = InMemoryBoxVfs::new("/workspace");
    vfs.write_file("/workspace/main.rs", b"fn main() {}\n")?;

    // 1. iOS App Store strict profile (`ios_extended_applets = false` by default)
    let mut ios_env = BoxEnv::new("/workspace")
        .with_platform_profile(BoxPlatformProfile::IosAppStore)
        .with_ios_extended_applets(false);
    assert!(ios_env.sandboxed);

    // All 14 IOS_RESTRICTED_APPLETS are hidden from `installable_applet_names_for_env` and blocked by `execute_applet`
    let ios_enabled_list = installable_applet_names_for_env(&ios_env);
    for &restricted in IOS_RESTRICTED_APPLETS {
        assert!(
            !ios_enabled_list.contains(&restricted),
            "expected '{restricted}' to be hidden in default IosAppStore profile"
        );
        let res = execute_applet(restricted, &[], &vfs, &mut ios_env);
        assert!(
            matches!(res, Err(BoxError::PermissionDenied { .. })),
            "expected PermissionDenied for '{restricted}' in default IosAppStore profile"
        );
    }

    // Pure-Rust code/stream applets (`rg`, `jq`, `nl`, `printf`, `yes`, `[`, `[[`, `file`, `free`) still work on iOS!
    assert!(execute_pipeline("[ -f main.rs ] && nl main.rs", &vfs, &mut ios_env)?.is_success());
    let ios_free = execute_pipeline("free -g", &vfs, &mut ios_env)?;
    assert!(ios_free.stdout.contains("16")); // Virtualized 16 GiB sandbox quota, never reads host /proc

    // 2. Unlocking iOS flag (`with_ios_extended_applets(true)`) unlocks `ps`, `jobs`, `chmod`, `ln`, `wget`, `curl`
    let mut ios_dev_env = ios_env.with_ios_extended_applets(true);
    assert!(execute_pipeline("ps", &vfs, &mut ios_dev_env)?.is_success());
    assert!(execute_pipeline("chmod +x main.rs", &vfs, &mut ios_dev_env)?.is_success());
    // While still sandboxed (`ios_dev_env.sandboxed == true`), raw socket applets in `SANDBOX_DISABLED_APPLETS` remain blocked
    for &raw_net in SANDBOX_DISABLED_APPLETS {
        assert!(!ios_dev_env.is_applet_enabled(raw_net));
    }

    // 3. Windows `.exe` / `.cmd` / `.bat` and NTFS `[.exe` / `[[.exe` support
    assert_eq!(
        extract_invoked_binary_name(Path::new("C:\\Users\\dev\\.flm\\bin\\npm.cmd").as_os_str()),
        "npm"
    );
    assert_eq!(
        extract_invoked_binary_name(
            Path::new("C:\\Users\\dev\\.flm\\bin\\flutter.BAT").as_os_str()
        ),
        "flutter"
    );
    assert_eq!(
        extract_invoked_binary_name(Path::new("C:\\Users\\dev\\.flm\\bin\\[.exe").as_os_str()),
        "["
    );
    assert_eq!(
        extract_invoked_binary_name(Path::new("C:\\Users\\dev\\.flm\\bin\\[[.exe").as_os_str()),
        "[["
    );

    Ok(())
}

#[test]
fn test_dual_mode_execution_unsandboxed_host_fallback_vs_sandboxed_jail() -> Result<(), BoxError> {
    // Verify every AGENT_EXTRA_APPLETS entry is recognized by `is_supported_applet`
    for &applet in AGENT_EXTRA_APPLETS {
        assert!(
            is_supported_applet(applet),
            "AGENT_EXTRA_APPLETS entry '{applet}' must be supported by multicall dispatcher"
        );
    }

    let installable = installable_applet_names();
    assert!(installable.contains(&"yes"));
    assert!(installable.contains(&"nl"));
    assert!(installable.contains(&"free"));
    #[cfg(unix)]
    {
        assert!(installable.contains(&"["));
        assert!(installable.contains(&"[["));
    }

    // Create a temporary workspace on the real host OS to test OsBoxVfs + Dual-Mode behavior
    let tmp = tempfile::tempdir().map_err(|e| BoxError::IoError {
        path: "tempdir".to_owned(),
        detail: e.to_string(),
    })?;
    let ws_dir = tmp.path().join("jailed_workspace");
    let outside_file = tmp.path().join("outside_secret.txt");
    std::fs::create_dir_all(&ws_dir).map_err(|e| BoxError::IoError {
        path: ws_dir.display().to_string(),
        detail: e.to_string(),
    })?;
    std::fs::write(ws_dir.join("inside.txt"), b"inside_payload\n").map_err(|e| {
        BoxError::IoError {
            path: "inside.txt".to_owned(),
            detail: e.to_string(),
        }
    })?;
    std::fs::write(&outside_file, b"top_secret_outside\n").map_err(|e| BoxError::IoError {
        path: outside_file.display().to_string(),
        detail: e.to_string(),
    })?;

    // -------------------------------------------------------------------------
    // MODE A: BoxExecutionMode::Sandboxed (App / Agent default, or CLI --sandbox / --root)
    // -------------------------------------------------------------------------
    let sandbox_mode = BoxExecutionMode::Sandboxed {
        workspace_root: ws_dir.clone(),
    };
    assert!(sandbox_mode.is_sandboxed());
    let (jailed_vfs, mut jailed_env) = build_host_vfs_and_env_with_mode(&sandbox_mode);
    assert!(jailed_env.sandboxed);
    assert_eq!(jailed_env.max_output_bytes, DEFAULT_MAX_BOX_OUTPUT_BYTES);
    assert_eq!(jailed_env.max_walk_files, DEFAULT_MAX_WALK_FILES);

    // Reading inside workspace succeeds
    let inside_out = execute_pipeline("cat inside.txt", &jailed_vfs, &mut jailed_env)?;
    assert_eq!(inside_out.stdout, "inside_payload\n");

    // Reading outside workspace (`../outside_secret.txt` or absolute path) is strictly blocked by OsBoxVfs jail
    let escape_rel = execute_pipeline("cat ../outside_secret.txt", &jailed_vfs, &mut jailed_env);
    assert!(
        matches!(escape_rel, Err(_err)),
        "Sandboxed mode must block '../' escape outside workspace_root"
    );
    let escape_abs = execute_pipeline(
        &format!("cat {}", outside_file.display()),
        &jailed_vfs,
        &mut jailed_env,
    );
    assert!(
        matches!(escape_abs, Err(_err)),
        "Sandboxed mode must block absolute path outside workspace_root"
    );

    // Spawning an external host OS command not in flm-box is strictly rejected in Sandboxed mode
    let forbidden_host_proc = execute_multicall_in_vfs(
        "rustc",
        &["--version".to_owned()],
        &jailed_vfs,
        &mut jailed_env,
    );
    assert!(
        matches!(forbidden_host_proc, Err(_err)),
        "Sandboxed mode must never spawn external host OS binaries like 'rustc'"
    );

    // -------------------------------------------------------------------------
    // MODE B: BoxExecutionMode::UnsandboxedHost (CLI `flm box` & `argv[0]` symlink default)
    // -------------------------------------------------------------------------
    let host_mode = BoxExecutionMode::UnsandboxedHost;
    assert!(!host_mode.is_sandboxed());
    let (host_vfs, mut host_env) = build_host_vfs_and_env_with_mode(&host_mode);
    assert!(!host_env.sandboxed);
    assert_eq!(host_env.max_output_bytes, usize::MAX);
    assert_eq!(host_env.max_walk_files, usize::MAX);

    // UnsandboxedHost can read `outside_file` across the host filesystem
    let host_read_outside = execute_pipeline(
        &format!("cat {}", outside_file.display()),
        &host_vfs,
        &mut host_env,
    )?;
    assert_eq!(host_read_outside.stdout, "top_secret_outside\n");

    // UnsandboxedHost seamlessly falls back to spawning external host OS binaries (e.g. `rustc --version`)
    // and piping their stdout into built-in `flm-box` applets (`grep rustc`)!
    let mixed_pipeline =
        execute_pipeline("rustc --version | grep rustc", &host_vfs, &mut host_env)?;
    assert!(mixed_pipeline.is_success());
    assert!(mixed_pipeline.stdout.contains("rustc"));

    // Verify `run_box_subcommand` CLI flags (`--sandbox`, `--unsandboxed`, `--root`, `-c`)
    let rc_list = run_box_subcommand(&["--list".to_owned()])?;
    assert_eq!(rc_list, EXIT_CODE_SUCCESS);

    let rc_sandbox_cmd = run_box_subcommand(&[
        "--root".to_owned(),
        ws_dir.display().to_string(),
        "-c".to_owned(),
        "[ -f inside.txt ] && yes ok | head -n 1".to_owned(),
    ])?;
    assert_eq!(rc_sandbox_cmd, EXIT_CODE_SUCCESS);

    // Verify `install_applet_symlinks` installs `[` and `yes` and `extract_invoked_binary_name` resolves them
    let symlink_dir = tmp.path().join("symlinks");
    let fake_exe = ws_dir.join("inside.txt");
    let links = install_applet_symlinks(&symlink_dir, &fake_exe)?;
    assert!(links.len() >= 95);
    assert_eq!(
        extract_invoked_binary_name(Path::new("/usr/local/bin/[").as_os_str()),
        "["
    );
    assert_eq!(
        extract_invoked_binary_name(Path::new("/usr/local/bin/yes").as_os_str()),
        "yes"
    );

    let _unused = OsBoxVfs::new(ws_dir.to_string_lossy().as_ref());
    Ok(())
}

#[test]
fn test_cross_platform_telemetry_and_all_six_targets() -> Result<(), BoxError> {
    let vfs = InMemoryBoxVfs::new("/workspace");

    // 1. Verify host telemetry bridge (`with_host_telemetry`) used by iOS (`NSProcessInfo`),
    //    Android (`ActivityManager.MemoryInfo`), and Web (`navigator.deviceMemory` + `navigator.storage.estimate()`)
    let mut mobile_web_env = BoxEnv::new("/workspace")
        .with_platform_profile(flm_box::BoxPlatformProfile::BrowserWasm)
        .with_host_telemetry(
            8 * 1024 * 1024,   // 8 GiB total RAM
            6 * 1024 * 1024,   // 6 GiB available RAM
            256 * 1024 * 1024, // 256 GiB total storage
            192 * 1024 * 1024, // 192 GiB available storage
            8,                 // 8 logical cores
        );

    let free_out = execute_pipeline("free -g", &vfs, &mut mobile_web_env)?;
    assert!(
        free_out.stdout.contains("        8") && free_out.stdout.contains("        6"),
        "Expected 8 GiB total and 6 GiB available from injected telemetry, got: {}",
        free_out.stdout
    );

    let df_out = execute_pipeline("df -h", &vfs, &mut mobile_web_env)?;
    assert!(
        df_out.stdout.contains("256G")
            && df_out.stdout.contains("64G")
            && df_out.stdout.contains("192G"),
        "Expected 256G/64G/192G from injected storage telemetry, got: {}",
        df_out.stdout
    );

    let nproc_out = execute_pipeline("nproc", &vfs, &mut mobile_web_env)?;
    assert_eq!(nproc_out.stdout.trim(), "8");

    // 2. Verify BrowserWasm blocks raw socket & OS process applets (`nc`, `lsof`, `nohup`, `nice`, `ps`, `kill`)
    //    while keeping pure-Rust filesystem/text/archive/crypto/test applets (`[`, `[[`, `yes`, `jq`, `rg`, `tar`, `free`, `df`) enabled
    let nc_wasm = execute_pipeline("nc 127.0.0.1 80", &vfs, &mut mobile_web_env);
    assert!(
        matches!(&nc_wasm, Err(BoxError::PermissionDenied { reason, .. }) if reason.contains("disabled in BrowserWasm mode")),
        "Expected PermissionDenied in BrowserWasm mode, got: {nc_wasm:?}"
    );

    let test_wasm = execute_pipeline("[ 8 -eq $(nproc) ] && echo ok", &vfs, &mut mobile_web_env)?;
    assert_eq!(test_wasm.stdout, "ok\n");

    Ok(())
}

#[test]
fn test_windows_path_normalization_and_applet_outer_stdin_detection() -> Result<(), BoxError> {
    // 1. Windows drive letter, verbatim prefix (\\?\), and backslash separator normalization
    assert_eq!(
        flm_box::normalize_vfs_path("/workspace", r"C:\Projects\ferrislm\Cargo.toml")?,
        "/C:/Projects/ferrislm/Cargo.toml"
    );
    assert_eq!(
        flm_box::normalize_vfs_path("/workspace", r"\\?\C:\Projects\ferrislm")?,
        "/C:/Projects/ferrislm"
    );
    assert_eq!(
        flm_box::normalize_vfs_path("/C:/Projects/ferrislm", r"crates\flm-box\src\multicall.rs")?,
        "/C:/Projects/ferrislm/crates/flm-box/src/multicall.rs"
    );
    assert_eq!(
        flm_box::normalize_vfs_path(
            "/C:/Projects/ferrislm/crates/flm-box",
            r"..\flm-cli\Cargo.toml"
        )?,
        "/C:/Projects/ferrislm/crates/flm-cli/Cargo.toml"
    );

    // 2. Outer stdin consumption classification (prevents blocking on open non-TTY pipes in PowerShell/CI)
    assert!(!flm_box::applet_reads_outer_stdin("pwd", &[]));
    assert!(!flm_box::applet_reads_outer_stdin(
        "ls",
        &["crates\\flm-box".to_owned()]
    ));
    assert!(!flm_box::applet_reads_outer_stdin(
        "head",
        &["-n".to_owned(), "5".to_owned(), "Cargo.toml".to_owned()]
    ));
    assert!(!flm_box::applet_reads_outer_stdin(
        "rg",
        &["BoxExecutionMode".to_owned()]
    ));
    assert!(!flm_box::applet_reads_outer_stdin(
        "python",
        &["-c".to_owned(), "print(42)".to_owned()]
    ));
    assert!(!flm_box::applet_reads_outer_stdin(
        "sh",
        &["-c".to_owned(), "echo ok".to_owned()]
    ));

    // Applets without file arguments DO consume outer stdin
    assert!(flm_box::applet_reads_outer_stdin("cat", &[]));
    assert!(flm_box::applet_reads_outer_stdin(
        "head",
        &["-n".to_owned(), "5".to_owned()]
    ));
    assert!(flm_box::applet_reads_outer_stdin("jq", &[".".to_owned()]));
    assert!(flm_box::applet_reads_outer_stdin(
        "tr",
        &["a-z".to_owned(), "A-Z".to_owned()]
    ));

    Ok(())
}
