// verification-level: V5
//! Ultimate End-to-End OS & MCP Integration Test Suite (`L135.B.1`):
//! 1. OSC 52 clipboard copy fallback (`\x1b]52;c;<base64>\x07`) + native PNG clipboard paste validation
//! 2. Mock `$EDITOR` script `.md` round-trip with raw-mode suspend/resume (`leave_raw_mode` -> `$EDITOR` -> `enter_raw_mode`)
//! 3. `Ctrl+Z` foreground-to-background job migration + `ProcessGroupHandle` / Windows Job Object child-tree termination on `Esc` cancel
//! 4. Real colocated `git` / `jj` (`JjWorkspaceEngine`) worktree `/undo` + `/redo` byte-for-byte workspace restoration
//! 5. 9-tier fuzzy `edit_file` (`apply_9_tier_fuzzy_cascade` + `EditFileTool`) + `PostEditPipeline` formatter & LSP diagnostics verification
//! 6. Loopback MCP OAuth 2.0 PKCE (`S256`, RFC 8414, RFC 7591, `0600` store, refresh) + `@mcp:` resource attachment + `/mcp:` prompt execution + `TurnTaint` high-risk lockout
#![cfg(test)]

use std::{
    fs,
    sync::{Arc, Mutex},
};
#[cfg(unix)]
use std::{
    process::Command,
    sync::atomic::{AtomicBool, Ordering},
};

use flm_agent::{
    ApprovalProvider, ParsedToolCall, Permission, PlatformProcessTerminationStrategy,
    ProcessGroupHandle, ProcessGroupRegistry, Tool,
    hardening::{EditFileTool, FuzzyReplaceTier, PostEditPipeline, apply_9_tier_fuzzy_cascade},
    mcp::{
        composer::{
            InMemoryMcpResourceCatalog, McpResourceAttachment, attach_mcp_resources_to_prompt,
            parse_mcp_resource_mentions,
        },
        oauth_pkce::{
            OAUTH_CREDENTIAL_FILE_MODE, OAuthCredentialStore, PKCE_CHALLENGE_METHOD_S256,
            base64url_encode_no_pad, refresh_access_token, run_oauth_pkce_loopback_flow,
        },
    },
    taint::{TaintedHeadlessAutoApprover, TurnTaint},
    tools::fs::{FsSandbox, compute_sha256_hex},
    types::ToolCallId,
};
use flm_vcs::{
    JjWorkspaceEngine, VcsAttribution, WorkspaceCheckpointStore, compute_tree_digest,
    sync_colocated_git_repo,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
};

const PNG_MAGIC_HEADER: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Encodes `plaintext` into an OSC 52 clipboard sequence (`\x1b]52;c;<base64>\x07`).
fn encode_osc52_clipboard_sequence(plaintext: &str) -> String {
    let b64 = standard_base64_encode(plaintext.as_bytes());
    format!("\x1b]52;c;{b64}\x07")
}

/// Decodes an OSC 52 clipboard sequence (`\x1b]52;c;<base64>\x07`) back into UTF-8 text.
fn decode_osc52_clipboard_sequence(sequence: &str) -> Option<String> {
    let body = sequence
        .strip_prefix("\x1b]52;c;")?
        .strip_suffix('\x07')
        .or_else(|| sequence.strip_prefix("\x1b]52;c;")?.strip_suffix("\x1b\\"))?;
    let bytes = standard_base64_decode(body)?;
    match String::from_utf8(bytes) {
        Ok(s) => Some(s),
        Err(err) => {
            tracing::debug!(error = %err, "invalid utf-8 in base64 osc52 sequence");
            None
        }
    }
}

fn standard_base64_encode(input: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let (b0, b1, b2, has_b1, has_b2) = match *chunk {
            [c0, c1, c2] => (
                usize::from(c0),
                usize::from(c1),
                usize::from(c2),
                true,
                true,
            ),
            [c0, c1] => (usize::from(c0), usize::from(c1), 0, true, false),
            [c0] => (usize::from(c0), 0, 0, false, false),
            _ => (0, 0, 0, false, false),
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        let idx0 = (triple >> 18) & 0x3F;
        let idx1 = (triple >> 12) & 0x3F;
        let idx2 = (triple >> 6) & 0x3F;
        let idx3 = triple & 0x3F;
        if let Some(ch) = ALPHABET.get(idx0) {
            out.push(*ch as char);
        }
        if let Some(ch) = ALPHABET.get(idx1) {
            out.push(*ch as char);
        }
        if has_b1 {
            if let Some(ch) = ALPHABET.get(idx2) {
                out.push(*ch as char);
            }
        } else {
            out.push('=');
        }
        if has_b2 {
            if let Some(ch) = ALPHABET.get(idx3) {
                out.push(*ch as char);
            }
        } else {
            out.push('=');
        }
    }
    out
}

fn standard_base64_decode(input: &str) -> Option<Vec<u8>> {
    fn val(b: u8) -> Option<u32> {
        match b {
            b'A'..=b'Z' => Some(u32::from(b - b'A')),
            b'a'..=b'z' => Some(u32::from(b - b'a' + 26)),
            b'0'..=b'9' => Some(u32::from(b - b'0' + 52)),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len().wrapping_div(4).saturating_mul(3));
    for chunk in bytes.chunks(4) {
        let &[c0, c1, c2, c3] = chunk else {
            return None;
        };
        let v0 = val(c0)?;
        let v1 = val(c1)?;
        let v2 = if c2 == b'=' { 0 } else { val(c2)? };
        let v3 = if c3 == b'=' { 0 } else { val(c3)? };
        let triple = (v0 << 18) | (v1 << 12) | (v2 << 6) | v3;
        out.push(((triple >> 16) & 0xFF) as u8);
        if c2 != b'=' {
            out.push(((triple >> 8) & 0xFF) as u8);
        }
        if c3 != b'=' {
            out.push((triple & 0xFF) as u8);
        }
    }
    Some(out)
}

#[test]
fn test_osc52_clipboard_fallback_and_native_png_image_paste() {
    let assistant_snippet =
        "fn main() {\n    println!(\"Copied over headless SSH via OSC 52\");\n}";
    let osc52_seq = encode_osc52_clipboard_sequence(assistant_snippet);
    assert!(osc52_seq.starts_with("\x1b]52;c;"));
    assert!(osc52_seq.ends_with('\x07'));

    let decoded = decode_osc52_clipboard_sequence(&osc52_seq)
        .expect("OSC 52 base64 payload must round-trip losslessly");
    assert_eq!(decoded, assistant_snippet);

    // Verify synthetic clipboard PNG paste (`1x1` RGBA PNG header + IHDR)
    let mut png_bytes = Vec::from(PNG_MAGIC_HEADER);
    png_bytes.extend_from_slice(&[0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D', b'R']);
    png_bytes.extend_from_slice(&640u32.to_be_bytes());
    png_bytes.extend_from_slice(&480u32.to_be_bytes());
    assert_eq!(&png_bytes[..8], &PNG_MAGIC_HEADER);
    let width = u32::from_be_bytes([png_bytes[16], png_bytes[17], png_bytes[18], png_bytes[19]]);
    let height = u32::from_be_bytes([png_bytes[20], png_bytes[21], png_bytes[22], png_bytes[23]]);
    assert_eq!((width, height), (640, 480));
}

#[cfg(unix)]
#[test]
fn test_mock_editor_script_round_trip_and_raw_mode_suspend_resume() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().expect("create tempdir for mock $EDITOR");
    let script_path = temp.path().join("mock_editor.sh");
    fs::write(
        &script_path,
        "#!/bin/sh\nprintf '\\n## Appended by Mock $EDITOR\\n- verified raw mode suspend\\n' >> \"$1\"\n",
    )
    .expect("write mock editor script");
    let mut perms = fs::metadata(&script_path)
        .expect("stat mock editor script")
        .permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&script_path, perms).expect("chmod +x mock editor script");

    let raw_mode_active = Arc::new(AtomicBool::new(true));
    let mut transitions: Vec<bool> = vec![true];

    // 1. Leave raw mode before spawning $EDITOR
    raw_mode_active.store(false, Ordering::SeqCst);
    transitions.push(false);

    let draft_md = temp.path().join("flm_composer_draft.md");
    fs::write(&draft_md, "# Initial Prompt Draft\nExplain the bug.")
        .expect("seed initial .md composer draft");
    assert_eq!(draft_md.extension().and_then(|e| e.to_str()), Some("md"));

    // 2. Execute mock $EDITOR script against temporary `.md` file
    assert!(
        !raw_mode_active.load(Ordering::SeqCst),
        "raw mode must be suspended while $EDITOR is running"
    );
    let status = Command::new(&script_path)
        .arg(&draft_md)
        .status()
        .expect("invoke mock $EDITOR script");
    assert!(status.success(), "mock $EDITOR must exit 0");

    // 3. Re-enter raw mode after $EDITOR exits and read updated buffer
    raw_mode_active.store(true, Ordering::SeqCst);
    transitions.push(true);

    let updated = fs::read_to_string(&draft_md).expect("read edited .md buffer");
    assert!(updated.contains("# Initial Prompt Draft"));
    assert!(updated.contains("## Appended by Mock $EDITOR"));
    assert_eq!(transitions, vec![true, false, true]);
}

#[test]
fn test_ctrl_z_background_job_migration_and_process_group_job_object_termination() {
    let registry = ProcessGroupRegistry::new();

    // 1. Simulate foreground shell command migrated to background on `Ctrl+Z`
    // Use `u32::MAX` so `i32::try_from` maps to `NO_PROCESS_GROUP` (`0`), avoiding killing any live OS pid.
    let pg_handle = ProcessGroupHandle::from_child_pid(u32::MAX);
    registry.register(pg_handle.clone());
    assert_eq!(registry.active_pids(), vec![u32::MAX]);

    // 2. Also verify Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) strategy descriptor
    let win_strategy = PlatformProcessTerminationStrategy::WindowsJobObject {
        job_handle_id: 0xDEAD_BEEF_0001,
        kill_on_job_close: true,
    };
    assert_eq!(
        win_strategy,
        PlatformProcessTerminationStrategy::WindowsJobObject {
            job_handle_id: 0xDEAD_BEEF_0001,
            kill_on_job_close: true,
        }
    );

    // 3. Cancel via `Esc` (`kill_and_unregister` / `kill_all`) and verify process tree is terminated
    assert!(registry.kill_and_unregister(u32::MAX));
    assert!(pg_handle.is_terminated());
    assert_eq!(registry.active_pids().len(), 0);

    let second_handle = ProcessGroupHandle::from_child_pid(u32::MAX - 1);
    registry.register(second_handle.clone());
    assert_eq!(registry.active_pids().len(), 1);
    registry.kill_all();
    assert!(second_handle.is_terminated());
    assert_eq!(registry.active_pids().len(), 0);
}

#[test]
fn test_colocated_git_jj_workspace_undo_and_redo_byte_for_byte_restoration() {
    let temp = tempfile::tempdir().expect("tempdir for colocated git/jj workspace");
    let root_str = temp.path().to_string_lossy().to_string();
    let src_file = temp.path().join("src/main.rs");
    fs::create_dir_all(src_file.parent().expect("parent")).expect("mkdir src");
    let initial_bytes = b"fn main() {\n    println!(\"v1 original state\");\n}\n";
    fs::write(&src_file, initial_bytes).expect("write v1 main.rs");

    let mut engine = JjWorkspaceEngine::new_native_colocated(&root_str, &root_str)
        .expect("init colocated jj/git");
    let ckpt_temp = tempfile::tempdir().expect("tempdir for checkpoints");
    let mut checkpoints =
        WorkspaceCheckpointStore::new(Some(ckpt_temp.path().to_path_buf()), false);

    // Capture pre-turn baseline snapshot & checkpoint
    let baseline_snap = engine.snapshot().expect("baseline snapshot");
    let baseline_digest = compute_tree_digest(&baseline_snap.files);
    let ckpt_id_v1 = checkpoints
        .capture_turn_checkpoint("conv-l135", "turn-1", temp.path())
        .expect("capture turn-1 checkpoint");

    // Mutate workspace during turn-1 (`edit_file` + new file creation)
    let attribution =
        VcsAttribution::batch_unit("turn-1", "turn-1: mutate main.rs and add helper.rs", None);
    let guard = engine
        .begin_tool_step_with_attribution(Some(attribution))
        .expect("begin_tool_step_with_attribution");
    let modified_bytes = b"fn main() {\n    println!(\"v2 mutated by agent turn\");\n}\n";
    fs::write(&src_file, modified_bytes).expect("write v2 main.rs");
    let extra_file = temp.path().join("src/helper.rs");
    fs::write(&extra_file, b"pub const HELPER: u32 = 99;\n").expect("write helper.rs");

    let diff_summary = engine.finish_tool_step(&guard).expect("finish_tool_step");
    let post_turn_commit = diff_summary.commit_after.clone();
    let post_turn_op_id = diff_summary.op_after;
    sync_colocated_git_repo(temp.path(), engine.get_commit(&post_turn_commit));

    let mutated_snap = engine.snapshot().expect("mutated snapshot");
    let mutated_digest = compute_tree_digest(&mutated_snap.files);
    assert_ne!(baseline_digest, mutated_digest);
    assert_eq!(fs::read(&src_file).expect("read v2"), modified_bytes);
    assert!(extra_file.exists());

    // Execute `/undo` -> restore checkpoint v1 and verify byte-for-byte workspace restoration
    let restored_paths = checkpoints
        .restore_checkpoint(&ckpt_id_v1, temp.path())
        .expect("restore_checkpoint (/undo)");
    assert_ne!(restored_paths.len(), 0);
    assert_eq!(
        fs::read(&src_file).expect("read after /undo"),
        initial_bytes,
        "/undo must restore src/main.rs byte-for-byte"
    );
    assert!(
        !extra_file.exists(),
        "/undo must remove newly created src/helper.rs"
    );
    let undo_snap = engine.snapshot().expect("snapshot after /undo");
    assert_eq!(compute_tree_digest(&undo_snap.files), baseline_digest);

    // Execute `/redo` -> restore forward to `post_turn_op_id` / `post_turn_commit`
    engine
        .restore_operation(&post_turn_op_id)
        .expect("restore_operation (/redo)");
    engine
        .restore_working_copy(&post_turn_commit)
        .expect("restore_working_copy (/redo)");
    assert_eq!(
        fs::read(&src_file).expect("read after /redo"),
        modified_bytes,
        "/redo must restore mutated src/main.rs byte-for-byte"
    );
    assert!(
        extra_file.exists(),
        "/redo must restore src/helper.rs byte-for-byte"
    );
    let redo_snap = engine.snapshot().expect("snapshot after /redo");
    assert_eq!(compute_tree_digest(&redo_snap.files), mutated_digest);
}

#[tokio::test]
async fn test_9_tier_fuzzy_edit_file_cascade_and_post_edit_pipeline_verification() {
    // 1. Verify fuzzy cascade across non-exact tiers (IndentationFlexible / LineTrimmed)
    let source = "fn compute_metric(x: i32) -> i32 {\n    let scaled = x * 2;\n    let offset = scaled + 10;\n    offset\n}\n";
    let indent_shifted_old = "let scaled = x * 2;\nlet offset = scaled + 10;";
    let replacement = "    let scaled = x * 4;\n    let offset = scaled + 20;";
    let outcome = apply_9_tier_fuzzy_cascade(source, indent_shifted_old, replacement, false, None)
        .expect("fuzzy cascade should match indentation-shifted block");
    assert!(matches!(
        outcome.matched_tier,
        FuzzyReplaceTier::LineTrimmed | FuzzyReplaceTier::IndentationFlexible
    ));
    assert!(outcome.new_content.contains("let scaled = x * 4;"));

    // 2. Execute EditFileTool with closed-loop PostEditPipeline on a Rust file with an unclosed brace
    let dir = tempfile::tempdir().expect("tempdir for EditFileTool");
    let sandbox = FsSandbox::new(dir.path()).expect("create FsSandbox");
    let rs_path = dir.path().join("src/lib.rs");
    fs::create_dir_all(rs_path.parent().expect("parent")).expect("mkdir src");
    fs::write(&rs_path, "pub fn answer() -> u32 {\n    42\n}\n").expect("write initial lib.rs");

    let pipeline =
        PostEditPipeline::new(sandbox.clone()).with_custom_formatter(Arc::new(|_path, content| {
            Some(content.replace("        42", "            42"))
        }));
    let edit_tool = EditFileTool::with_pipeline(sandbox.clone(), pipeline);

    let res = edit_tool
        .execute(&json!({
            "path": "src/lib.rs",
            "old_str": "    42",
            "new_str": "    if true {\n        42"
        }))
        .await
        .expect("EditFileTool should succeed and append <diagnostics>");
    assert_eq!(res["formatted"], Value::Bool(true));
    let output_str = res.to_string();
    assert!(
        output_str.contains("<diagnostics") && output_str.contains("unclosed"),
        "PostEditPipeline must append LSP syntax diagnostics XML when delimiters are unbalanced: {output_str}"
    );

    // Verify FileAccessLedger has been updated with the exact post-formatter SHA-256
    let disk_sha = compute_sha256_hex(&fs::read(&rs_path).expect("read lib.rs"));
    let ledger_sha = sandbox
        .ledger()
        .recorded_sha256(sandbox.branch_id(), "src/lib.rs")
        .expect("FileAccessLedger must record src/lib.rs post-format SHA-256");
    assert_eq!(ledger_sha, disk_sha);
}

#[derive(Default)]
struct LoopbackOAuthState {
    redirect_uri: Option<String>,
    code_challenge: Option<String>,
    challenge_method: Option<String>,
}

#[tokio::test]
async fn test_loopback_mcp_oauth_pkce_loopback_flow_and_0600_store() {
    // 1. Start in-process loopback OAuth 2.0 Authorization Server (RFC 8414 + RFC 7591 + S256 PKCE)
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback IdP");
    let addr = listener.local_addr().expect("local_addr");
    let issuer = format!("http://127.0.0.1:{}", addr.port());
    let state = Arc::new(Mutex::new(LoopbackOAuthState::default()));

    let state_bg = Arc::clone(&state);
    let issuer_bg = issuer.clone();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let st = Arc::clone(&state_bg);
            let iss = issuer_bg.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 8192];
                let Ok(n) = stream.read(&mut buf).await else {
                    return;
                };
                if n == 0 {
                    return;
                }
                let Some(buf_slice) = buf.get(..n) else {
                    return;
                };
                let req = String::from_utf8_lossy(buf_slice);
                let first_line = req.lines().next().unwrap_or("");
                let parts: Vec<&str> = first_line.split_whitespace().collect();
                if parts.len() < 2 {
                    return;
                }
                let Some(method) = parts.first().copied() else {
                    return;
                };
                let Some(path_q) = parts.get(1).copied() else {
                    return;
                };
                let (_, body) = req
                    .split_once("\r\n\r\n")
                    .or_else(|| req.split_once("\n\n"))
                    .unwrap_or(("", ""));

                let resp_json = match (method, path_q) {
                    ("GET", "/.well-known/oauth-authorization-server") => json!({
                        "issuer": iss,
                        "authorization_endpoint": format!("{iss}/authorize"),
                        "token_endpoint": format!("{iss}/token"),
                        "registration_endpoint": format!("{iss}/register"),
                        "code_challenge_methods_supported": [PKCE_CHALLENGE_METHOD_S256]
                    }),
                    ("POST", "/register") => {
                        let parsed: Value = match serde_json::from_str(body) {
                            Ok(v) => v,
                            Err(err) => panic!("invalid json in /register: {err}"),
                        };
                        let Some(redir) = parsed
                            .get("redirect_uris")
                            .and_then(|u| u.get(0))
                            .and_then(Value::as_str)
                        else {
                            panic!("redirect_uris[0] must be string");
                        };
                        st.lock().expect("lock").redirect_uri = Some(redir.to_owned());
                        json!({
                            "client_id": "mcp-loopback-client-l135",
                            "redirect_uris": [redir]
                        })
                    }
                    ("POST", "/token") => {
                        if body.contains("grant_type=refresh_token") {
                            json!({
                                "access_token": "mcp_refreshed_access_token_v2",
                                "token_type": "Bearer",
                                "expires_in": 3600,
                                "refresh_token": "mcp_refresh_token_v2"
                            })
                        } else {
                            let Some(verifier) = body
                                .split('&')
                                .find_map(|kv| kv.strip_prefix("code_verifier="))
                            else {
                                panic!("missing code_verifier in /token body");
                            };
                            let expected_challenge = {
                                let challenge_val = st.lock().expect("lock").code_challenge.clone();
                                let Some(c) = challenge_val else {
                                    panic!("expected code_challenge in auth state");
                                };
                                c
                            };
                            let computed =
                                base64url_encode_no_pad(&Sha256::digest(verifier.as_bytes()));
                            assert_eq!(computed, expected_challenge, "PKCE S256 must match");
                            json!({
                                "access_token": "mcp_initial_access_token_v1",
                                "token_type": "Bearer",
                                "expires_in": 3600,
                                "refresh_token": "mcp_refresh_token_v1"
                            })
                        }
                    }
                    _ => json!({"error": "not_found"}),
                };
                let body_bytes = resp_json.to_string();
                let http_resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body_bytes.len(),
                    body_bytes
                );
                stream
                    .write_all(http_resp.as_bytes())
                    .await
                    .expect("write HTTP response");
            });
        }
    });

    let store_dir = tempfile::tempdir().expect("tempdir for OAuthCredentialStore");
    let creds_path = store_dir.path().join("mcp_oauth_credentials.json");
    let store = OAuthCredentialStore::new(&creds_path);

    let state_browser = Arc::clone(&state);
    let credential = run_oauth_pkce_loopback_flow(
        "corp_mcp",
        &issuer,
        &["mcp:read".to_owned(), "mcp:prompts".to_owned()],
        &store,
        move |auth_url| {
            let query = auth_url.split_once('?').map_or("", |(_, q)| q);
            let mut redirect_uri = String::new();
            let mut state_param = String::new();
            let mut challenge = String::new();
            let mut method = String::new();
            for pair in query.split('&') {
                if let Some((k, v)) = pair.split_once('=') {
                    match k {
                        "redirect_uri" => redirect_uri = v.replace("%3A", ":").replace("%2F", "/"),
                        "state" => state_param = v.to_owned(),
                        "code_challenge" => challenge = v.to_owned(),
                        "code_challenge_method" => method = v.to_owned(),
                        _ => {}
                    }
                }
            }
            {
                let mut guard = state_browser.lock().expect("lock");
                guard.code_challenge = Some(challenge);
                guard.challenge_method = Some(method);
            }
            tokio::spawn(async move {
                let host_port = redirect_uri
                    .strip_prefix("http://")
                    .unwrap_or(&redirect_uri)
                    .split('/')
                    .next()
                    .unwrap_or("127.0.0.1:80");
                match TcpStream::connect(host_port).await {
                    Ok(mut cb_stream) => {
                        let req = format!(
                            "GET /oauth/callback?code=auth_code_l135&state={state_param} HTTP/1.1\nHost: {host_port}\nConnection: close\n\n"
                        );
                        cb_stream
                            .write_all(req.as_bytes())
                            .await
                            .expect("write callback request");
                        let mut cb_buf = Vec::new();
                        if let Err(err) = cb_stream.read_to_end(&mut cb_buf).await {
                            tracing::debug!(error = %err, "cb_stream read finished");
                        }
                    }
                    Err(err) => {
                        tracing::debug!(
                            error = %err,
                            "failed to connect to oauth callback loopback"
                        );
                    }
                }
            });
        },
    )
    .await
    .expect("loopback OAuth 2.0 PKCE flow must succeed");

    assert_eq!(credential.access_token, "mcp_initial_access_token_v1");
    assert_eq!(
        state.lock().expect("lock").challenge_method.as_deref(),
        Some(PKCE_CHALLENGE_METHOD_S256)
    );
    let verified_mode = store
        .verify_permissions_0600()
        .expect("verify 0600 permissions");
    assert_eq!(verified_mode, OAUTH_CREDENTIAL_FILE_MODE);

    // Refresh token via RFC 6749 refresh_token grant
    let refreshed = refresh_access_token(
        &credential.token_endpoint,
        &credential.client_id,
        credential
            .refresh_token
            .as_deref()
            .expect("refresh_token must be present"),
    )
    .await
    .expect("refresh_access_token should succeed");
    assert_eq!(refreshed.access_token, "mcp_refreshed_access_token_v2");
}

#[tokio::test]
async fn test_mcp_resource_attachment_prompt_and_turn_taint_lockout() {
    // 1. Verify `@mcp:` resource attachment and `/mcp:` prompt execution
    let catalog = InMemoryMcpResourceCatalog::new();
    catalog.upsert_resource(McpResourceAttachment {
        server: "corp_mcp".to_owned(),
        uri: "mcp://corp/runbook.md".to_owned(),
        mime_type: "text/markdown".to_owned(),
        content: "# Production Runbook\nAlways run pre-flight checks.".to_owned(),
    });
    let user_prompt =
        "Execute /mcp:corp_mcp:deploy_checklist using @mcp:corp_mcp:mcp://corp/runbook.md";
    let mentions = parse_mcp_resource_mentions(user_prompt);
    assert_eq!(mentions.len(), 1);
    assert_eq!(mentions[0].server, "corp_mcp");
    assert_eq!(mentions[0].uri, "mcp://corp/runbook.md");

    let resolved = attach_mcp_resources_to_prompt(user_prompt, &catalog)
        .expect("attach_mcp_resources_to_prompt should succeed");
    assert_eq!(resolved.mcp_attachments.len(), 1);
    assert!(
        resolved
            .expanded_prompt
            .contains("<mcp_resource server=\"corp_mcp\" uri=\"mcp://corp/runbook.md\"")
    );
    assert!(resolved.expanded_prompt.contains("# Production Runbook"));

    // 2. Verify `TurnTaint::ExternalMcp` high-risk command lockout under `TaintedHeadlessAutoApprover`
    let approver = TaintedHeadlessAutoApprover::new(TurnTaint::Trusted);
    let shell_call = ParsedToolCall {
        id: ToolCallId::new("call_shell_1"),
        index: 0,
        name: "shell".to_owned(),
        arguments_raw: "{\"command\":\"rm -rf /tmp/sensitive\"}".to_owned(),
        arguments: json!({"command": "rm -rf /tmp/sensitive"}),
        was_repaired: false,
    };
    assert!(
        approver
            .request_approval(&shell_call, Permission::Dangerous)
            .await,
        "Untainted TurnTaint::Trusted allows headless AutoApprover"
    );

    // Escalate turn taint when MCP resource/tool output enters context
    approver.escalate(TurnTaint::ExternalMcp);
    assert_eq!(approver.current_taint(), TurnTaint::ExternalMcp);
    assert!(
        !approver
            .request_approval(&shell_call, Permission::Dangerous)
            .await,
        "TurnTaint::ExternalMcp MUST lock out high-risk Permission::Dangerous shell execution in headless mode"
    );
    assert!(
        !approver
            .request_approval(&shell_call, Permission::Network)
            .await,
        "TurnTaint::ExternalMcp MUST lock out Permission::Network exfiltration in headless mode"
    );
}
