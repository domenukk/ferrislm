// verification-level: V5
//! SEC-13 & SEC-01 security regression tests for `flm-box`:
//! 1. Wrapper commands (`timeout`, `time`, `command`, `nohup`, `nice`, `env`), `&`, subshells,
//!    escaped `.env` (`.\.env`), variable indirection, and mutating VCS/link applets never
//!    bypass `CommandSafetyPolicy`.
//! 2. `rmdir` refuses non-empty directories instead of calling `remove_dir_all`.
//! 3. `tar -xf` blocks `../` Tar-Slip traversal outside the extraction target directory.
//! 4. `OsBoxVfs::http_get` refuses `https://` plaintext downgrade, loopback/private SSRF, and CRLF.
//! 5. Standalone `ssh-keygen` generates genuine random Ed25519 curve public keys via OS CSPRNG.
#![cfg(test)]

use flm_box::{
    AllowedWorkspaceRoots, BoxEnv, BoxVfs, CommandSafetyPolicy, CommandSafetyTier, InMemoryBoxVfs,
    OsBoxVfs, VIRTUAL_TAR_MAGIC, execute_pipeline,
};

#[test]
fn wrapper_commands_and_shell_metacharacters_never_bypass_command_safety_policy() {
    let policy =
        CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec!["/workspace".to_owned()]));

    for wrapped_mutation in [
        "timeout 5 rm -rf /workspace/src",
        "time rm -rf /workspace/src",
        "command rm -rf /workspace/src",
        "nohup rm -rf /workspace/src",
        "nice -n 10 rm -rf /workspace/src",
        "env FOO=bar rm -rf /workspace/src",
        "echo ok & rm -rf /workspace/src",
        "(rm -rf /workspace/src)",
        "{ rm -rf /workspace/src; }",
        "ln -s /workspace/a /workspace/b",
        "git push origin main",
        "jj git push",
        "ssh-add -D",
        "A=/etc; cat $A/passwd",
        // Finding 5: All 7 AutoAllow bypass classes
        "case x in *) rm -rf /workspace/src ;; esac",
        "for f in a b; do rm -rf /workspace/src; done",
        "set -- -x; echo hi",
        "cat <(id)",
        "cat >(tee /workspace/out.txt)",
        "LD_PRELOAD=/workspace/evil.so ls",
        "DYLD_INSERT_LIBRARIES=/workspace/evil.dylib ls",
        "GIT_SSH_COMMAND=id ls",
        "BASH_ENV=/workspace/rc.sh ls",
        "ENV=/workspace/rc.sh ls",
        "PATH=/workspace/bin ls",
        "PYTHONPATH=/workspace/evil ls",
        "NODE_OPTIONS=--require=/workspace/x.js ls",
        "RUSTC_WRAPPER=/workspace/wrap ls",
        "CARGO_BUILD_RUSTC_WRAPPER=/workspace/wrap ls",
        "git -ccore.sshCommand=id status",
        "awk 'BEGIN { system(\"id\") }'",
        "sed 's/a/b/e' /workspace/src/lib.rs",
        "sed 'w /workspace/pwn.txt' /workspace/src/lib.rs",
        "rg --pre=sh TODO /workspace",
        "sort -o /workspace/out.txt /workspace/in.txt",
        "ls | xargs cat",
        "cat *.txt",
    ] {
        let eval = policy.classify_command("/workspace", wrapped_mutation);
        assert_ne!(
            eval.tier,
            CommandSafetyTier::AutoAllow,
            "Mutating/variable command '{wrapped_mutation}' bypassed CommandSafetyPolicy as AutoAllow"
        );
    }

    for hard_denied in [
        "timeout 5 sudo id",
        "command cat ~/.ssh/id_ed25519",
        "env X=1 cat /etc/shadow",
        "cat .\\.env",
        "cat './.env'",
        // Finding 5: HardDeny redirects, hidden-dotfile globs, ANSI-C escapes, env -C, and attached path flags
        "cat <.env",
        "cat 0<.env",
        "cat < .env.development",
        "cat < .env.prod",
        "cat .en?",
        "cat .*",
        "cat .env*",
        "cat $'\\x2eenv'",
        "cat $\"/.ssh/id_ed25519\"",
        "env -C /etc cat shadow",
        "env --chdir=/etc cat shadow",
        "env -C/etc cat shadow",
        "grep --file=/etc/shadow root",
        "grep -f/etc/shadow root",
        "sort -o/outside/pwn /workspace/in.txt",
        "sort --output=/outside/pwn /workspace/in.txt",
    ] {
        let eval = policy.classify_command("/workspace", hard_denied);
        assert_eq!(
            eval.tier,
            CommandSafetyTier::HardDeny,
            "Sensitive/privilege command '{hard_denied}' failed to classify as HardDeny (got {:?}: {})",
            eval.tier,
            eval.reason
        );
    }
}

#[test]
fn rmdir_refuses_non_empty_directory_instead_of_recursive_wipe() {
    let vfs = InMemoryBoxVfs::new("/workspace");
    vfs.create_dir_all("/workspace/keep_dir")
        .expect("create keep_dir");
    vfs.write_file("/workspace/keep_dir/important.rs", b"fn main() {}")
        .expect("write important.rs");

    let mut env = BoxEnv::new("/workspace");
    let res = execute_pipeline("rmdir /workspace/keep_dir", &vfs, &mut env);
    let failed = match res {
        Err(err) => !err.to_string().is_empty(),
        Ok(out) => !out.is_success(),
    };
    assert!(failed, "rmdir on a non-empty directory must fail");
    assert!(
        vfs.exists("/workspace/keep_dir/important.rs"),
        "rmdir recursively deleted files inside non-empty directory!"
    );
}

#[test]
fn applet_tar_blocks_parent_directory_tar_slip_in_virtual_and_ustar_archives() {
    let vfs = InMemoryBoxVfs::new("/workspace");
    vfs.create_dir_all("/workspace/sub")
        .expect("create /workspace/sub");

    let malicious_virtual_tar =
        format!("{VIRTUAL_TAR_MAGIC}[{{\"path\":\"../escaped.txt\",\"data\":[112,119,110]}}]");
    vfs.write_file("/workspace/evil.tar", malicious_virtual_tar.as_bytes())
        .expect("write evil.tar");

    let mut env = BoxEnv::new("/workspace");
    let res = execute_pipeline(
        "tar -xf /workspace/evil.tar -C /workspace/sub",
        &vfs,
        &mut env,
    );
    let blocked = match res {
        Err(err) => !err.to_string().is_empty(),
        Ok(out) => !out.is_success(),
    };
    assert!(
        blocked,
        "tar -xf must reject '../escaped.txt' Tar-Slip entry"
    );
    assert!(
        !vfs.exists("/workspace/escaped.txt"),
        "Tar-Slip wrote /workspace/escaped.txt outside -C /workspace/sub!"
    );

    // Real POSIX USTAR `.tar` tests (Finding 6):
    // (a) USTAR `prefix` + `name` (`..` + `ustar_escaped.txt`) Tar-Slip MUST be rejected!
    let ustar_slip = build_raw_ustar_entry(b"..", b"ustar_escaped.txt", b'0', b"pwned");
    vfs.write_file("/workspace/ustar_slip.tar", &ustar_slip)
        .expect("write ustar_slip.tar");
    let slip_res = execute_pipeline(
        "tar -xf /workspace/ustar_slip.tar -C /workspace/sub",
        &vfs,
        &mut env,
    );
    let slip_blocked = match slip_res {
        Err(err) => !err.to_string().is_empty(),
        Ok(out) => !out.is_success(),
    };
    assert!(
        slip_blocked && !vfs.exists("/workspace/ustar_escaped.txt"),
        "Finding 6: POSIX USTAR prefix+name Tar-Slip escaped extraction dir!"
    );

    // (b) USTAR `Fifo` (`typeflag = b'6'`) / `Char` (`typeflag = b'3'`) special entry MUST be rejected!
    for bad_typeflag in *b"346" {
        let special_tar = build_raw_ustar_entry(b"", b"dev_node", bad_typeflag, b"");
        vfs.write_file("/workspace/special.tar", &special_tar)
            .expect("write special.tar");
        let spec_res = execute_pipeline(
            "tar -xf /workspace/special.tar -C /workspace/sub",
            &vfs,
            &mut env,
        );
        let spec_blocked = match spec_res {
            Err(err) => !err.to_string().is_empty(),
            Ok(out) => !out.is_success(),
        };
        assert!(
            spec_blocked && !vfs.exists("/workspace/sub/dev_node"),
            "Finding 6: tar -xf allowed non-file/non-dir entry typeflag={}!",
            char::from(bad_typeflag)
        );
    }

    // (c) Valid USTAR archive containing a PAX `XHeader` (`b'x'`) + regular file (`b'0'`) MUST skip `XHeader` and extract file!
    let mut pax_tar = Vec::new();
    let pax_record = b"20 comment=harmless\n";
    append_ustar_entry(&mut pax_tar, b"", b"PaxHeader/ok.txt", b'x', pax_record);
    append_ustar_entry(&mut pax_tar, b"nested", b"ok.txt", b'0', b"clean_ustar\n");
    pax_tar.extend_from_slice(&[0u8; 1024]);
    vfs.write_file("/workspace/pax_ok.tar", &pax_tar)
        .expect("write pax_ok.tar");
    let pax_out = execute_pipeline(
        "tar -xf /workspace/pax_ok.tar -C /workspace/sub",
        &vfs,
        &mut env,
    )
    .expect("PAX XHeader + regular USTAR file must extract cleanly");
    assert!(pax_out.is_success());
    assert_eq!(
        vfs.read_file("/workspace/sub/nested/ok.txt")
            .expect("read extracted ustar file"),
        b"clean_ustar\n"
    );
}

fn build_raw_ustar_entry(prefix: &[u8], name: &[u8], typeflag: u8, payload: &[u8]) -> Vec<u8> {
    let mut archive = Vec::new();
    append_ustar_entry(&mut archive, prefix, name, typeflag, payload);
    archive.extend_from_slice(&[0u8; 1024]);
    archive
}

fn append_ustar_entry(
    archive: &mut Vec<u8>,
    prefix: &[u8],
    name: &[u8],
    typeflag: u8,
    payload: &[u8],
) {
    let mut header = [0u8; 512];
    let nlen = name.len().min(100);
    header[..nlen].copy_from_slice(&name[..nlen]);
    header[100..108].copy_from_slice(b"0000644\0");
    header[108..116].copy_from_slice(b"0001000\0");
    header[116..124].copy_from_slice(b"0001000\0");
    let size_octal = format!("{:011o}\0", payload.len());
    header[124..136].copy_from_slice(size_octal.as_bytes());
    header[136..148].copy_from_slice(b"14600000000\0");
    header[148..156].fill(b' ');
    header[156] = typeflag;
    header[257..263].copy_from_slice(b"ustar\0");
    header[263..265].copy_from_slice(b"00");
    let plen = prefix.len().min(155);
    header[345..345 + plen].copy_from_slice(&prefix[..plen]);

    let csum: u32 = header.iter().map(|&b| u32::from(b)).sum();
    let csum_octal = format!("{csum:06o}\0 ");
    header[148..156].copy_from_slice(csum_octal.as_bytes());
    archive.extend_from_slice(&header);
    archive.extend_from_slice(payload);
    let rem = payload.len() % 512;
    if rem != 0 {
        archive.resize(archive.len() + (512 - rem), 0u8);
    }
}

#[test]
fn os_box_vfs_http_get_blocks_https_plaintext_downgrade_ssrf_and_crlf() {
    let temp = tempfile::tempdir().expect("tempdir");
    let vfs = OsBoxVfs::new(temp.path().to_str().expect("utf8 temp path"));

    // 1. HTTPS must NOT silently strip `https://` and connect plaintext TCP :80.
    let https_err = vfs
        .http_get("https://example.com/secret")
        .expect_err("HTTPS URL must not downgrade to plaintext TCP :80");
    assert!(
        https_err.to_string().to_ascii_lowercase().contains("https")
            || https_err.to_string().to_ascii_lowercase().contains("tls"),
        "Expected explicit HTTPS/TLS unsupported error, got: {https_err}"
    );

    // 2. Loopback / link-local SSRF must be blocked before opening TCP sockets.
    let ssrf_err = vfs
        .http_get("http://127.0.0.1:80/internal")
        .expect_err("loopback SSRF must be blocked");
    assert!(
        ssrf_err
            .to_string()
            .to_ascii_lowercase()
            .contains("loopback")
            || ssrf_err
                .to_string()
                .to_ascii_lowercase()
                .contains("private")
            || ssrf_err.to_string().to_ascii_lowercase().contains("ssrf")
            || ssrf_err
                .to_string()
                .to_ascii_lowercase()
                .contains("blocked"),
        "Unexpected SSRF error message: {ssrf_err}"
    );

    // 3. CRLF header injection in URL path/host must be blocked.
    let crlf_err = vfs
        .http_get("http://93.184.216.34/test\r\nX-Injected: pwned")
        .expect_err("CRLF injection in URL must be rejected");
    assert!(
        crlf_err
            .to_string()
            .to_ascii_lowercase()
            .contains("control")
            || crlf_err
                .to_string()
                .to_ascii_lowercase()
                .contains("invalid")
            || crlf_err.to_string().to_ascii_lowercase().contains("crlf"),
        "Unexpected CRLF error message: {crlf_err}"
    );

    // 4. Finding 6: NAT64 (`64:ff9b::/96`, `64:ff9b:1::/48`), SIIT (`::ffff:0:0/96`),
    //    `2001:db8::/32`, and IPv4 `198.18.0.0/15` SSRF targets MUST be blocked before TCP connect!
    for ssrf_url in [
        "http://[64:ff9b::7f00:1]:80/internal",
        "http://[64:ff9b:1::7f00:1]:80/internal",
        "http://[::ffff:0:7f00:1]:80/internal",
        "http://[2001:db8::1]:80/internal",
        "http://198.18.0.1:80/internal",
        "http://198.19.255.254:80/internal",
    ] {
        let blocked_err = vfs
            .http_get(ssrf_url)
            .expect_err("Finding 6: SSRF IP range must be blocked");
        assert!(
            blocked_err.to_string().contains("SSRF blocked"),
            "Finding 6: expected SSRF blocked error for {ssrf_url}, got: {blocked_err}"
        );
    }
}

#[test]
fn standalone_ssh_keygen_draws_csprng_and_produces_distinct_valid_ed25519_keys() {
    let vfs = InMemoryBoxVfs::new("/workspace");
    let mut env1 = BoxEnv::new("/workspace");
    let mut env2 = BoxEnv::new("/workspace");

    let out1 = execute_pipeline(
        "ssh-keygen -t ed25519 -C \"same-comment\" -h github.com",
        &vfs,
        &mut env1,
    )
    .expect("keygen 1");
    let out2 = execute_pipeline(
        "ssh-keygen -t ed25519 -C \"same-comment\" -h github.com",
        &vfs,
        &mut env2,
    )
    .expect("keygen 2");

    let pub1 = out1
        .stdout
        .lines()
        .find(|l| l.starts_with("ssh-ed25519 "))
        .expect("ssh-ed25519 line 1");
    let pub2 = out2
        .stdout
        .lines()
        .find(|l| l.starts_with("ssh-ed25519 "))
        .expect("ssh-ed25519 line 2");
    assert_ne!(
        pub1, pub2,
        "Standalone ssh-keygen produced identical keys across independent envs (missing CSPRNG)"
    );
}

#[test]
fn gate_r_item5_1_compound_brace_subshell_and_bang_bypasses_blocked() {
    let policy =
        CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec!["/workspace".to_owned()]));
    for hard_deny_cmd in [
        "if true; then { true ; sudo id ; }; fi",
        "{ true ; sudo id ; } 2>/dev/null",
        "! sudo id",
    ] {
        let eval = policy.classify_command("/workspace", hard_deny_cmd);
        assert_eq!(
            eval.tier,
            CommandSafetyTier::HardDeny,
            "Item 5.1: '{hard_deny_cmd}' must be HardDeny, got {:?} ({})",
            eval.tier,
            eval.reason
        );
    }
    for approval_cmd in [
        "if true; then { true ; rm -rf src ; }; fi",
        "{ true ; rm -rf src ; } 2>/dev/null",
        "! rm -rf src",
    ] {
        let eval = policy.classify_command("/workspace", approval_cmd);
        assert_ne!(
            eval.tier,
            CommandSafetyTier::AutoAllow,
            "Item 5.1: '{approval_cmd}' bypassed CommandSafetyPolicy as AutoAllow!"
        );
    }
}

#[test]
fn gate_r_item5_2_double_paren_command_substitution_bypass_blocked() {
    let policy =
        CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec!["/workspace".to_owned()]));
    let eval_sudo = policy.classify_command("/workspace", "echo $((sudo id); true)");
    assert_eq!(
        eval_sudo.tier,
        CommandSafetyTier::HardDeny,
        "Item 5.2: 'echo $((sudo id); true)' must be HardDeny, got {:?}",
        eval_sudo.tier
    );
    for cmd in ["echo $((rm -rf src); true)", "echo $((1 + 1))"] {
        let eval = policy.classify_command("/workspace", cmd);
        assert_ne!(
            eval.tier,
            CommandSafetyTier::AutoAllow,
            "Item 5.2: '{cmd}' bypassed CommandSafetyPolicy as AutoAllow!"
        );
    }
}

#[test]
fn gate_r_item5_3_env_clustered_and_attached_flags_blocked() {
    let policy =
        CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec!["/workspace".to_owned()]));
    let chdir_eval = policy.classify_command("/workspace", "env -iC /etc cat shadow");
    assert_eq!(
        chdir_eval.tier,
        CommandSafetyTier::HardDeny,
        "Item 5.3: 'env -iC /etc cat shadow' must be HardDeny, got {:?}",
        chdir_eval.tier
    );
    for cmd in [
        "env -iS \"rm -rf src\" true",
        "env -S\"rm -rf src\" true",
        "env -iu FOO ls",
    ] {
        let eval = policy.classify_command("/workspace", cmd);
        assert_ne!(
            eval.tier,
            CommandSafetyTier::AutoAllow,
            "Item 5.3: '{cmd}' bypassed CommandSafetyPolicy as AutoAllow!"
        );
    }
}

#[test]
fn gate_r_item5_4_sed_awk_git_and_nc_autoallow_bypasses_blocked() {
    let policy =
        CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec!["/workspace".to_owned()]));
    for cmd in [
        "sed -e'e id' /workspace/a.txt",
        "sed --expression='w/workspace/pwn' /workspace/a.txt",
        "sed '/foo/e id' /workspace/a.txt",
        "sed '{w/workspace/pwn}' /workspace/a.txt",
        "sed 'w/workspace/pwn' /workspace/a.txt",
        "awk 'BEGIN { system\t(\"id\") }'",
        "awk '{ getline x < \"/workspace/a.txt\" }'",
        "awk -i /workspace/evil.awk '{print}'",
        "awk -l filefuncs '{print}'",
        "awk --load=filefuncs '{print}'",
        "awk '@include \"evil.awk\" {print}'",
        "awk '@load \"filefuncs\" {print}'",
        "git diff --output=/workspace/pwn",
        "git diff --ext-diff",
        "git show --textconv HEAD",
        "nc -z 127.0.0.1 80",
        "netcat -z 127.0.0.1 80",
    ] {
        let eval = policy.classify_command("/workspace", cmd);
        assert_ne!(
            eval.tier,
            CommandSafetyTier::AutoAllow,
            "Item 5.4: '{cmd}' bypassed CommandSafetyPolicy as AutoAllow!"
        );
    }
}

#[test]
fn gate_r_item5_5_numeric_fd_and_clobber_pipe_redirects_blocked() {
    let policy =
        CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec!["/workspace".to_owned()]));
    for hard_deny_cmd in [
        "echo pwn 3>/outside/out.txt",
        "cat 4<.env",
        "echo pwn >| /outside/out.txt",
    ] {
        let eval = policy.classify_command("/workspace", hard_deny_cmd);
        assert_eq!(
            eval.tier,
            CommandSafetyTier::HardDeny,
            "Item 5.5: '{hard_deny_cmd}' must be HardDeny, got {:?}",
            eval.tier
        );
    }
    for approval_cmd in [
        "echo pwn 3>/workspace/out.txt",
        "cat 5<>/workspace/out.txt",
        "echo pwn >| /workspace/out.txt",
    ] {
        let eval = policy.classify_command("/workspace", approval_cmd);
        assert_ne!(
            eval.tier,
            CommandSafetyTier::AutoAllow,
            "Item 5.5: '{approval_cmd}' bypassed CommandSafetyPolicy as AutoAllow!"
        );
    }
}

#[test]
fn gate_r_item5_6_relative_sensitive_paths_and_git_hooks_config_blocked() {
    let policy =
        CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec!["/workspace".to_owned()]));
    for hard_deny_cmd in [
        "cat .ssh/config",
        "cat .aws/credentials",
        "cat .git-credentials",
        "cat flm-ssh-vault/key",
        "cat flm-ssh-broker-1/key",
        "cat sshkey-abcdef",
        "cp /workspace/a .git/hooks/pre-commit",
        "cp /workspace/a .git/config",
    ] {
        let eval = policy.classify_command("/workspace", hard_deny_cmd);
        assert_eq!(
            eval.tier,
            CommandSafetyTier::HardDeny,
            "Item 5.6: '{hard_deny_cmd}' must be HardDeny, got {:?} ({})",
            eval.tier,
            eval.reason
        );
    }
}

#[test]
fn gate_r_item6_branch_overlay_traversal_and_http_query_fragment_ssrf_blocked() {
    let base: std::sync::Arc<dyn BoxVfs> = std::sync::Arc::new(InMemoryBoxVfs::new("/workspace"));
    for bad_branch_id in ["", "../escape", "../../etc", "a/b", "a\\b", "bad\0id"] {
        let overlay = flm_box::BranchOverlayVfs::new(std::sync::Arc::clone(&base), bad_branch_id);
        let write_res = overlay.write_file("/workspace/test.txt", b"pwn");
        assert!(
            matches!(write_res, Err(_err)),
            "Item 6: BranchOverlayVfs accepted invalid branch_id '{bad_branch_id:?}' on write_file!"
        );
        let temp_ws = tempfile::tempdir().expect("tempdir");
        let mat_res = overlay.materialize_host_worktree(temp_ws.path());
        assert!(
            matches!(mat_res, Err(_err)),
            "Item 6: BranchOverlayVfs accepted invalid branch_id '{bad_branch_id:?}' on materialize_host_worktree!"
        );
    }

    let temp = tempfile::tempdir().expect("tempdir");
    let vfs = OsBoxVfs::new(temp.path().to_str().expect("utf8 path"));
    for ssrf_url in [
        "http://127.0.0.1?query=1",
        "http://127.0.0.1#fragment",
        "http://192.0.0.1:80/internal",
        "http://[fec0::1]:80/internal",
    ] {
        let err = vfs
            .http_get(ssrf_url)
            .expect_err("Item 6: SSRF / query / fragment URL must be blocked");
        assert!(
            err.to_string().contains("SSRF blocked"),
            "Item 6: expected SSRF blocked error for '{ssrf_url}', got: {err}"
        );
    }
}

#[test]
fn gate_r_r3_3_fd_exec_find_fprintf_extra_applets_quoted_cmdsub_env_split_and_overlay_work_prefix()
{
    let policy =
        CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec!["/workspace".to_owned()]));

    // 3a, 3b, 3c: HardDeny bypasses
    for hard_deny_cmd in [
        // 3a: find -fprintf & fd/fdfind -x/-X/--exec/--exec-batch
        "find /workspace -fprintf /workspace/out.txt '%p'",
        "fd . /workspace -x sudo id",
        "fdfind . /workspace -X sudo id",
        "fd . /workspace --exec sudo id",
        "fd . /workspace --exec-batch sudo id",
        "fd . /workspace --exec=sudo id",
        "fd . /workspace -Hx sudo id",
        "fd . /workspace -x echo {} \\; -x sudo id",
        "fd . /workspace -x cat /outside/secret.txt",
        // 3b: quoted ')' or '\)' inside $(...)
        "echo \"$(echo ')'; sudo id)\"",
        "echo \"$(echo ')'; cat /outside/secret.txt)\"",
        "echo \"$(echo \\); sudo id)\"",
        "echo \"$(echo \")\"); $(echo ')'; sudo id)\"",
        // 3c: env -S / --split-string recursive classification
        "env -S \"cat /outside/secret.txt\"",
        "env -S \"LD_PRELOAD=/workspace/evil.so ls\"",
        "env -S \"find /workspace -exec id ;\"",
        "env --split-string=\"cat /outside/secret.txt\"",
        "env -iS \"cat /outside/secret.txt\"",
    ] {
        let eval = policy.classify_command("/workspace", hard_deny_cmd);
        assert_eq!(
            eval.tier,
            CommandSafetyTier::HardDeny,
            "Round-3 Fix 3: '{hard_deny_cmd}' must be HardDeny, got {:?} ({})",
            eval.tier,
            eval.reason
        );
    }

    // 3a & 3c: AskUserApproval (never AutoAllow)
    for approval_cmd in [
        "fd . /workspace -x rm -rf",
        "fd . /workspace -X rm -rf",
        "fd . /workspace --exec rm -rf",
        "fd . /workspace --exec-batch rm -rf",
        "fd . /workspace -Hx echo hi",
        "env -S \"ls /workspace\"",
        "env --split-string \"ls /workspace\"",
    ] {
        let eval = policy.classify_command("/workspace", approval_cmd);
        assert_eq!(
            eval.tier,
            CommandSafetyTier::AskUserApproval,
            "Round-3 Fix 3: '{approval_cmd}' must require approval, got {:?} ({})",
            eval.tier,
            eval.reason
        );
    }

    // 3a: File-reading AGENT_EXTRA_APPLETS validate bare relative path arguments
    for applet in [
        "nl", "tac", "rev", "column", "strings", "cksum", "sha1sum", "cmp", "comm", "paste",
        "fold", "expand", "unexpand", "readlink",
    ] {
        let outside_cmd = format!("{applet} secret.txt");
        let outside_eval = policy.classify_command("/outside", &outside_cmd);
        assert_eq!(
            outside_eval.tier,
            CommandSafetyTier::HardDeny,
            "Round-3 Fix 3a: '{outside_cmd}' from /outside must be HardDeny via looks_like_path_argument"
        );
        let inside_cmd = format!("{applet} notes.txt");
        let inside_eval = policy.classify_command("/workspace", &inside_cmd);
        assert_eq!(inside_eval.tier, CommandSafetyTier::AutoAllow);
        assert!(
            inside_eval
                .referenced_paths
                .contains(&"/workspace/notes.txt".to_owned()),
            "Round-3 Fix 3a: '{inside_cmd}' must record '/workspace/notes.txt' in referenced_paths"
        );
    }

    // Bonus: BranchOverlayVfs::snapshot_files retains root files starting with "work" (worker.rs, workflow.yml)
    let base = std::sync::Arc::new(InMemoryBoxVfs::new("/workspace"));
    let dyn_base: std::sync::Arc<dyn BoxVfs> = base.clone();
    let overlay = flm_box::BranchOverlayVfs::try_new(dyn_base, "feat-1").expect("valid branch_id");
    overlay
        .write_file("/workspace/worker.rs", b"pub fn run_worker() {}\n")
        .expect("write worker.rs");
    overlay
        .write_file("/workspace/workflow.yml", b"name: ci\n")
        .expect("write workflow.yml");
    base.write_file(
        "/workspace/.jj/scratch/branches/feat-1/work/leaked.rs",
        b"internal_worktree_copy",
    )
    .expect("write internal worktree file");
    let snap = overlay.snapshot_files().expect("snapshot_files");
    assert_eq!(
        snap.get("/workspace/worker.rs").map(Vec::as_slice),
        Some(&b"pub fn run_worker() {}\n"[..]),
        "BranchOverlayVfs::snapshot_files dropped /workspace/worker.rs due to 'work' prefix bug!"
    );
    assert_eq!(
        snap.get("/workspace/workflow.yml").map(Vec::as_slice),
        Some(&b"name: ci\n"[..]),
        "BranchOverlayVfs::snapshot_files dropped /workspace/workflow.yml due to 'work' prefix bug!"
    );
    assert!(
        !snap.keys().any(|k| k.contains("leaked.rs")),
        "BranchOverlayVfs::snapshot_files leaked internal work/ directory file: {snap:?}"
    );
}

#[test]
fn gate_r_a2_and_a3_ansi_c_inline_drive_backslash_posix_escapes_xargs_fd_order_case_subst_and_env_s()
 {
    let policy =
        CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec!["/workspace".to_owned()]));

    // Windows drive path literals starting with C:\ still preserve directory separators properly
    assert_eq!(
        flm_box::tokenize_shell_words(r"cat C:\Projects\ferrislm\Cargo.toml"),
        vec![
            "cat".to_owned(),
            r"C:\Projects\ferrislm\Cargo.toml".to_owned()
        ]
    );

    // [A-2] + [A-3] HardDeny bypasses
    for hard_deny_cmd in [
        // [A-2] Drive-letter backslash unescape bypass + inline ANSI-C $'...' decoding
        concat!("cat a:/../../ho", "me/victim/.s\\sh/id_ed\\25519"),
        concat!("cat C:/Us", "ers/victim/.s\\sh/id_ed\\25519"),
        "ls $'\\x27foo' $'\\x2e\\x73\\x73\\x68' $'\\x27'",
        "cat $'\\x27foo' $'\\x2e\\x6e\\x65\\x74\\x72\\x63' $'\\x27'",
        // [A-3.1] Unquoted POSIX \ escapes on flags and commands
        "find /workspace \\-exec id \\;",
        "find /workspace \\-delete",
        "find /workspace -f\\printf /workspace/out.txt '%p'",
        "\\sudo id",
        "fd . /workspace \\-x sudo id",
        "sort \\-o /outside/out.txt /workspace/in.txt",
        // [A-3.2] Order xargs and fd -x BEFORE AskApproval early returns
        "fd . /workspace -x cat ~/.ssh/id_ed25519 > /workspace/out.txt",
        "fd *.rs /workspace -x sudo id",
        "PATH=/usr/bin fd . /workspace -x cat /etc/shadow",
        "xargs sudo id > /workspace/out.txt",
        // [A-3.3] case x in y) ...;; esac inside $(...)
        "echo \"$(case x in y) echo ok;; esac; sudo id)\"",
        "echo \"$(case x in y) ;; esac; cat /outside/secret.txt)\"",
        "echo \"$(case x in (y) echo ok;; esac; sudo id)\"",
        "echo \"$(case x in y) cat /outside/secret.txt;; esac)\"",
        // [A-3.4] ANSI-C $'\'' in split_pipeline_and_chains & GNU env -S escapes
        "echo $'\\'' ; sudo id # '",
        "env -S 'sudo\\sid'",
        "env -S 'cat\\s/outside/secret.txt'",
        "env -S 'sudo\\tid'",
        "env -S 'cat\\v/etc/shadow'",
        "env -S 'sudo\\sid\\cignored'",
    ] {
        let eval = policy.classify_command("/workspace", hard_deny_cmd);
        assert_eq!(
            eval.tier,
            CommandSafetyTier::HardDeny,
            "Gate R [A-2/A-3]: '{hard_deny_cmd}' must be HardDeny, got {:?} ({})",
            eval.tier,
            eval.reason
        );
    }

    // [A-3.1] Unquoted POSIX \ escapes on AskApproval escalations (must NOT AutoAllow!)
    for approval_cmd in [
        "fd . /workspace \\-x rm -rf",
        "sed \\-i 's/a/b/' /workspace/a.txt",
        "rg \\--pre=sh foo /workspace",
        "sort \\-o /workspace/out.txt /workspace/in.txt",
    ] {
        let eval = policy.classify_command("/workspace", approval_cmd);
        assert_eq!(
            eval.tier,
            CommandSafetyTier::AskUserApproval,
            "Gate R [A-3.1]: '{approval_cmd}' must be AskUserApproval, got {:?} ({})",
            eval.tier,
            eval.reason
        );
    }
}

#[test]
fn gate_r_ansi_c_ctrl_escape_delimiter_and_nested_case_subst_hard_deny() {
    let policy =
        CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec!["/workspace".to_owned()]));

    for hard_deny_cmd in [
        // Fix 1: ANSI-C $'\c' and $'\c\'' delimiter scanning vs decoding
        "echo $'\\c' $(sudo id) 'x'",
        "echo $'\\c\\'' $(sudo id) 'x'",
        "echo $'\\c' > /outside/pwned 'x'",
        "echo $'\\c\\'' > /outside/pwned 'x'",
        // Fix 2: case pattern containing nested $(...)
        "echo \"$(case x in $(echo x)) sudo id ;; esac)\"",
        "echo \"$(case x in $(echo x)) cat /outside/secret.txt ;; esac)\"",
        "echo \"$(case x in ($(echo x)) sudo id ;; esac)\"",
    ] {
        let eval = policy.classify_command("/workspace", hard_deny_cmd);
        assert_eq!(
            eval.tier,
            CommandSafetyTier::HardDeny,
            "Gate R [Fix 1/2]: '{hard_deny_cmd}' must be HardDeny, got {:?} ({})",
            eval.tier,
            eval.reason
        );
    }
}

#[test]
fn gate_r_xargs_flag_desync_arg_file_and_drive_slash_escaped_dotdot_hard_deny() {
    let policy =
        CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec!["/workspace".to_owned()]));

    for hard_deny_cmd in [
        // Fix 3: xargs flag-value desync & -a/--arg-file paths
        "xargs -E EOF sudo id",
        "xargs -R 2 sudo id",
        "xargs -S 255 sudo id",
        "xargs --eof EOF sudo id",
        "xargs --eof sudo id",
        "xargs --delimiter '\\n' sudo id",
        "xargs --max-args 1 sudo id",
        "xargs --max-lines 1 sudo id",
        "xargs --max-procs 2 sudo id",
        "xargs --max-chars 1024 sudo id",
        "xargs --process-slot-var SLOT sudo id",
        "xargs -- sudo id",
        "xargs -a /outside/secret.txt echo",
        "xargs -a/outside/secret.txt echo",
        "xargs --arg-file /outside/secret.txt echo",
        "xargs --arg-file=/outside/secret.txt echo",
    ] {
        let eval = policy.classify_command("/workspace", hard_deny_cmd);
        assert_eq!(
            eval.tier,
            CommandSafetyTier::HardDeny,
            "Gate R [Fix 3]: '{hard_deny_cmd}' must be HardDeny, got {:?} ({})",
            eval.tier,
            eval.reason
        );
    }

    // Fix 4: Forward-slash drive-prefixed `.\.` traversal vs genuine `C:\workspace\.\.\file.txt`
    let win_policy =
        CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec!["C:/workspace".to_owned()]));
    for win_escape_cmd in [
        r"cat C:/workspace/.\./.\./outside.txt",
        r"cat C:/workspace/\../\../outside.txt",
        r"cat C:/workspace/\.\./\.\./outside.txt",
    ] {
        let eval = win_policy.classify_command("/C:/workspace", win_escape_cmd);
        assert_eq!(
            eval.tier,
            CommandSafetyTier::HardDeny,
            "Gate R [Fix 4]: '{win_escape_cmd}' must be HardDeny, got {:?} ({})",
            eval.tier,
            eval.reason
        );
    }

    let genuine_win =
        win_policy.classify_command("/C:/workspace", r"cat C:\workspace\.\.\file.txt");
    assert_eq!(
        genuine_win.tier,
        CommandSafetyTier::AutoAllow,
        "Genuine backslash path must stay AutoAllow, got {:?} ({})",
        genuine_win.tier,
        genuine_win.reason
    );
}
