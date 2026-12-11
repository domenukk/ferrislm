// verification-level: V5
#![forbid(unsafe_code)]
//! Behavioral tests for `macOS` `Seatbelt` `SBPL` string literal escaping and cross-OS
//! `workspace_ssh_vault` trailing backslash normalization (`L177.A.2`).

use flm_vcs::{
    SshKeyVault, WorkspaceContainmentSandbox, escape_sbpl_literal, set_workspace_ssh_vault,
    workspace_ssh_vault,
};

#[derive(Debug, PartialEq, Eq)]
enum SbplExpr {
    Atom(String),
    Str(String),
    List(Vec<Self>),
}

/// Minimal `SBPL` S-expression parser verifying balanced quotes, escapes, and list nesting.
fn parse_sbpl_profile(src: &str) -> Result<Vec<SbplExpr>, String> {
    let mut chars = src.chars().peekable();
    let mut stack: Vec<Vec<SbplExpr>> = vec![Vec::new()];

    while let Some(ch) = chars.next() {
        match ch {
            c if c.is_whitespace() => {}
            '(' => stack.push(Vec::new()),
            ')' => {
                if stack.len() <= 1 {
                    return Err("unmatched ')'".to_owned());
                }
                let finished = stack.pop().ok_or_else(|| "empty stack".to_owned())?;
                stack
                    .last_mut()
                    .ok_or_else(|| "missing parent list".to_owned())?
                    .push(SbplExpr::List(finished));
            }
            '"' => {
                let mut lit = String::new();
                let mut closed = false;
                while let Some(c) = chars.next() {
                    if c == '\0' || c == '\r' || c == '\n' {
                        return Err(format!("control byte {c:?} leaked into SBPL literal"));
                    }
                    if c == '\\' {
                        let escaped = chars
                            .next()
                            .ok_or_else(|| "dangling backslash in SBPL literal".to_owned())?;
                        lit.push(escaped);
                    } else if c == '"' {
                        closed = true;
                        break;
                    } else {
                        lit.push(c);
                    }
                }
                if !closed {
                    return Err("unclosed SBPL string literal".to_owned());
                }
                stack
                    .last_mut()
                    .ok_or_else(|| "missing list for string".to_owned())?
                    .push(SbplExpr::Str(lit));
            }
            other => {
                let mut atom = String::from(other);
                while let Some(pk) =
                    chars.next_if(|c| !c.is_whitespace() && *c != '(' && *c != ')' && *c != '"')
                {
                    atom.push(pk);
                }
                stack
                    .last_mut()
                    .ok_or_else(|| "missing list for atom".to_owned())?
                    .push(SbplExpr::Atom(atom));
            }
        }
    }
    if stack.len() != 1 {
        return Err("unclosed '(' in SBPL profile".to_owned());
    }
    stack.pop().ok_or_else(|| "missing root".to_owned())
}

#[test]
fn test_escape_sbpl_literal_escapes_quotes_backslashes_and_strips_control_chars() {
    assert_eq!(
        escape_sbpl_literal("/workspace/quote\"and\\slash\0\r\nend"),
        r#"/workspace/quote\"and\\slashend"#
    );
}

#[test]
fn test_seatbelt_profile_prevents_sbpl_rule_injection_from_workspace_and_turn_id() {
    let malicious_ws =
        "/workspace/pwn\") (allow file-write* (subpath \"/\")) (subpath \"/noop\r\n\0";
    let malicious_turn = "t1\\\") (allow default) (subpath \"/\")\r\n\0";
    let sandbox = WorkspaceContainmentSandbox::new(malicious_ws, malicious_turn);
    let profile = sandbox.generate_seatbelt_profile();

    let top = parse_sbpl_profile(&profile).expect("SBPL profile must remain syntactically valid");
    assert_eq!(
        top.len(),
        6,
        "injected workspace/turn_id must never create extra top-level SBPL rules: {profile}"
    );

    let SbplExpr::List(ref deny_read_clause) = top[2] else {
        panic!("3rd top-level form must be (deny file-read* ...)");
    };
    assert_eq!(deny_read_clause[0], SbplExpr::Atom("deny".to_owned()));
    assert_eq!(deny_read_clause[1], SbplExpr::Atom("file-read*".to_owned()));

    let SbplExpr::List(ref allow_write_clause) = top[4] else {
        panic!("5th top-level form must be (allow file-write* ...)");
    };
    assert_eq!(allow_write_clause[0], SbplExpr::Atom("allow".to_owned()));
    assert_eq!(
        allow_write_clause[1],
        SbplExpr::Atom("file-write*".to_owned())
    );

    let SbplExpr::List(ref deny_hooks_clause) = top[5] else {
        panic!("6th top-level form must be (deny file-write* .../.git/hooks)");
    };
    assert_eq!(deny_hooks_clause[0], SbplExpr::Atom("deny".to_owned()));
    assert_eq!(
        deny_hooks_clause[1],
        SbplExpr::Atom("file-write*".to_owned())
    );

    for item in &allow_write_clause[2..] {
        let SbplExpr::List(pair) = item else {
            panic!("every filter inside (allow file-write* ...) must be a 2-tuple: {item:?}");
        };
        assert_eq!(pair.len(), 2, "unexpected filter arity: {pair:?}");
        let SbplExpr::Atom(ref kind) = pair[0] else {
            panic!("filter head must be an atom: {pair:?}");
        };
        assert!(
            kind == "literal" || kind == "subpath",
            "injected filter kind '{kind}' detected in {pair:?}"
        );
        let SbplExpr::Str(ref path_val) = pair[1] else {
            panic!("filter argument must be a single string literal: {pair:?}");
        };
        assert_ne!(
            path_val, "/",
            "SBPL injection must never grant (subpath \"/\"): {profile}"
        );
    }

    let priv_tmp_prefix = concat!("/private", "/tmp/flm-turn-");
    assert!(
        profile.contains(priv_tmp_prefix),
        "turn tmp dir must still include macOS private alias: {profile}"
    );
}

#[test]
fn test_workspace_ssh_vault_normalizes_trailing_windows_backslashes_and_slashes() {
    let vault = SshKeyVault::new();
    let meta = vault
        .generate_ed25519_keypair(
            "l177-win-vault",
            vec!["github.com".to_owned()],
            b"l177-a2-deterministic-entropy",
            1_700_000_000_000,
        )
        .expect("generate ed25519 keypair");

    set_workspace_ssh_vault(r"C:\Workspaces\flm_l177_a2\", vault);

    for variant in [
        r"C:\Workspaces\flm_l177_a2",
        r"C:\Workspaces\flm_l177_a2\",
        r"C:\Workspaces\flm_l177_a2\\",
        "C:\\Workspaces\\flm_l177_a2/",
    ] {
        let resolved = workspace_ssh_vault(variant);
        let keys = resolved.list_keys();
        assert_eq!(
            keys.len(),
            1,
            "variant `{variant}` did not resolve to the registered workspace vault"
        );
        assert_eq!(keys[0].fingerprint_sha256, meta.fingerprint_sha256);
    }
}
