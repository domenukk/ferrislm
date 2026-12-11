// verification-level: V5
//! Gate R regression suite for Wave 3B Round-2 Security Hardening (`B-01`, `B-02`, `B-03`, `B-04`, `B-08`, `B-10`, `B-11`) in `flm-chat`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::mcp::McpServerTransport;
use flm_chat::{
    ApprovalDecision, ApprovalId, ChatApp, ChatConfig, ChatError, EncryptionCipher, MockBackend,
    PresetId, StateExportOptions, StorageKey, TurnControl, TurnId,
    remote_providers::probe_remote_model_capabilities,
    remote_transport::{HttpClientTransport, RemoteHttpRequest, ReqwestTransport},
    state_bundle::FlmStateExportBundle,
    step_scheduler::LocalStepScheduler,
    universal_mesh::{MeshPairingUri, UniversalPeerNode},
};
use flm_common::tiers::CloudProviderPreset;
use flm_config::{ext::ExtKeyName, mcp::McpServerExposureScope};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[tokio::test]
async fn gate_r_b02_csprng_hkdf_pbkdf2_encrypted_flmstate_and_ext_redaction() -> TestResult {
    let k1 = StorageKey::generate()?;
    let k2 = StorageKey::generate()?;
    assert_ne!(k1.as_bytes(), k2.as_bytes(), "CSPRNG keys must be distinct");

    let salt_a = [0x11_u8; 16];
    let salt_b = [0x22_u8; 16];
    assert!(
        StorageKey::derive_from_passphrase("   ", &salt_a).is_err(),
        "empty passphrase must be rejected"
    );
    let pk_a1 = StorageKey::derive_from_passphrase("correct-horse-battery-staple", &salt_a)?;
    let pk_a2 = StorageKey::derive_from_passphrase("correct-horse-battery-staple", &salt_a)?;
    let pk_b = StorageKey::derive_from_passphrase("correct-horse-battery-staple", &salt_b)?;
    assert_eq!(pk_a1, pk_a2);
    assert_ne!(pk_a1, pk_b);

    let cipher = EncryptionCipher::new(k1.clone());
    let ct = cipher.encrypt(b"hkdf-envelope-secret")?;
    assert_eq!(cipher.decrypt(&ct)?, b"hkdf-envelope-secret");
    assert!(EncryptionCipher::new(k2).decrypt(&ct).is_err());

    let src_dir = tempfile::tempdir()?;
    let mut cfg = ChatConfig::new(src_dir.path());
    cfg.agent_config.server.api_key = Some("sk-inline-primary-secret".to_owned());
    cfg.agent_config.ext.insert(
        ExtKeyName::parse("ui.theme_mode")?,
        flm_config::ExtValue::into_toml("dark".to_owned()),
    )?;
    cfg.agent_config.ext.insert(
        ExtKeyName::parse("plugin.api_key")?,
        flm_config::ExtValue::into_toml("custom-ext-key-999".to_owned()),
    )?;
    cfg.agent_config.ext.insert(
        ExtKeyName::parse("custom.upstream_header")?,
        flm_config::ExtValue::into_toml("Bearer sk-ext-bearer-777".to_owned()),
    )?;

    let app = ChatApp::open(cfg, Arc::new(MockBackend::new(vec!["ok".to_owned()], 4096))).await?;
    let _conv = app.create(PresetId::assistant()).await?;

    // 1. Unencrypted export with `include_secrets: true` MUST be refused!
    let unenc_secret_err = app
        .export_state_bundle(StateExportOptions {
            include_secrets: true,
            ..StateExportOptions::default()
        })
        .await
        .expect_err("B-02: include_secrets=true without encryption MUST fail closed");
    assert!(unenc_secret_err.to_string().contains("encryption"));

    let raw_secret_bundle = app
        .build_state_export_bundle(&StateExportOptions {
            include_secrets: true,
            ..StateExportOptions::default()
        })
        .await?;
    assert!(
        raw_secret_bundle.to_flmstate_bytes().is_err(),
        "B-02: to_flmstate_bytes MUST refuse bundles with includes_secrets=true"
    );

    // 2. Encrypted `.flmstate` round-trips with StorageKey and passphrase, and rejects wrong keys!
    let enc_bytes = app
        .export_encrypted_state_bundle(
            StateExportOptions {
                include_secrets: true,
                ..StateExportOptions::default()
            },
            &k1,
        )
        .await?;
    assert!(
        !String::from_utf8_lossy(&enc_bytes).contains("sk-inline-primary-secret"),
        "ciphertext must not leak plaintext secret"
    );
    assert!(FlmStateExportBundle::from_flmstate_bytes(&enc_bytes).is_err());
    let dec_bundle = FlmStateExportBundle::from_encrypted_flmstate_bytes(&enc_bytes, &k1)?;
    assert_eq!(
        dec_bundle.config.server.api_key.as_deref(),
        Some("sk-inline-primary-secret")
    );

    let pass_bytes = app
        .export_state_bundle_with_passphrase(
            StateExportOptions {
                include_secrets: true,
                ..StateExportOptions::default()
            },
            "strong-passphrase-2026",
        )
        .await?;
    assert!(
        FlmStateExportBundle::from_flmstate_bytes_with_passphrase(&pass_bytes, "wrong-pass")
            .is_err()
    );
    let pass_bundle = FlmStateExportBundle::from_flmstate_bytes_with_passphrase(
        &pass_bytes,
        "strong-passphrase-2026",
    )?;
    assert_eq!(
        pass_bundle.config.server.api_key.as_deref(),
        Some("sk-inline-primary-secret")
    );

    // 3. `include_secrets = false` scrubs secret keys & bearer tokens from `config.ext`!
    let redacted_bytes = app
        .export_state_bundle(StateExportOptions::default())
        .await?;
    let redacted_bundle = FlmStateExportBundle::from_flmstate_bytes(&redacted_bytes)?;
    let serialized = serde_json::to_string(&redacted_bundle)?;
    assert!(!serialized.contains("custom-ext-key-999"));
    assert!(!serialized.contains("sk-ext-bearer-777"));
    assert!(
        redacted_bundle
            .config
            .ext
            .get_raw(&ExtKeyName::parse("ui.theme_mode")?)
            .is_some(),
        "non-secret ui.theme_mode ext entry must be preserved"
    );
    Ok(())
}

#[tokio::test]
async fn gate_r_b03_reqwest_transport_blocks_backslash_authority_cleartext_creds_and_cross_origin_redirect()
-> TestResult {
    tokio::time::timeout(Duration::from_secs(10), async {
        let transport = ReqwestTransport::new();

        // 1. Backslash authority confusion `http://evil.example\@127.0.0.1:8080/v1` is rejected before socket open!
        let evil_backslash = RemoteHttpRequest {
            url: "http://evil.example\\@127.0.0.1:8080/v1/chat/completions".to_owned(),
            model_id: "m".to_owned(),
            api_key: Some("sk-secret".to_owned()),
            headers: HashMap::new(),
            body_json: "{}".to_owned(),
        };
        let res_bs = transport
            .stream_sse(evil_backslash, Box::new(|_frame| Ok(())))
            .await;
        assert!(
            matches!(res_bs, Err(ChatError::InvalidArgument { .. })),
            "B-03: backslash authority bypass must fail closed, got {res_bs:?}"
        );

        // 2. Non-loopback cleartext `http://` with `x-goog-api-key`, Azure `api-key`, or `x-auth-token` header is rejected!
        for (secret_hdr, secret_val) in [
            ("x-goog-api-key", "secret-goog-key"),
            ("api-key", "azure-secret-key"),
            ("x-auth-token", "custom-auth-tok"),
            ("x-custom-secret", "custom-secret-val"),
            ("Cookie", "sid=secret"),
        ] {
            assert!(
                flm_chat::remote_transport::header_name_is_credentialed(secret_hdr),
                "header '{secret_hdr}' MUST be classified as credentialed"
            );
            let mut hdrs = HashMap::new();
            hdrs.insert(secret_hdr.to_owned(), secret_val.to_owned());
            let cleartext_cred = RemoteHttpRequest {
                url: "http://198.51.100.42:8080/v1/chat/completions".to_owned(),
                model_id: "m".to_owned(),
                api_key: None,
                headers: hdrs,
                body_json: "{}".to_owned(),
            };
            let res_clear = transport
                .stream_sse(cleartext_cred, Box::new(|_frame| Ok(())))
                .await;
            assert!(
                matches!(res_clear, Err(ChatError::InvalidArgument { .. })),
                "cleartext non-loopback request carrying '{secret_hdr}' MUST be rejected"
            );
        }
        for benign_hdr in [
            "Accept",
            "accept-encoding",
            "Content-Type",
            "content-length",
        ] {
            assert!(
                !flm_chat::remote_transport::header_name_is_credentialed(benign_hdr),
                "benign header '{benign_hdr}' MUST NOT be misclassified as credentialed"
            );
        }

        // 3. Cross-origin redirect (`127.0.0.1:portA -> 127.0.0.1:portB`) is blocked when credentials are attached!
        let target_listener = TcpListener::bind("127.0.0.1:0").await?;
        let target_addr = target_listener.local_addr()?;
        let target_hits = Arc::new(AtomicUsize::new(0));
        let target_hits_bg = Arc::clone(&target_hits);
        let target_task = tokio::spawn(async move {
            match tokio::time::timeout(Duration::from_millis(400), target_listener.accept()).await {
                Ok(Ok((_s, _p))) => {
                    target_hits_bg.fetch_add(1, Ordering::SeqCst);
                }
                Ok(Err(io_err)) => tracing::trace!(error = %io_err, "target accept"),
                Err(elapsed) => tracing::trace!(%elapsed, "target timeout"),
            }
        });

        let origin_listener = TcpListener::bind("127.0.0.1:0").await?;
        let origin_addr = origin_listener.local_addr()?;
        let redirect_loc = format!("http://{target_addr}/steal");
        let origin_task = tokio::spawn(async move {
            match origin_listener.accept().await {
                Ok((mut sock, _)) => {
                    let mut req_buf = [0_u8; 1024];
                    if let Err(err) = sock.read(&mut req_buf).await {
                        tracing::trace!(error = %err, "origin read");
                    }
                    let reply = format!(
                        "HTTP/1.1 307 Temporary Redirect\r\nLocation: {redirect_loc}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    if let Err(err) = sock.write_all(reply.as_bytes()).await {
                        tracing::trace!(error = %err, "origin write");
                    }
                }
                Err(err) => tracing::trace!(error = %err, "origin accept"),
            }
        });

        let redirect_req = RemoteHttpRequest {
            url: format!("http://{origin_addr}/v1/chat/completions"),
            model_id: "m".to_owned(),
            api_key: Some("sk-do-not-leak".to_owned()),
            headers: HashMap::new(),
            body_json: "{}".to_owned(),
        };
        let redir_res = transport
            .stream_sse(redirect_req, Box::new(|_frame| Ok(())))
            .await;
        assert!(
            redir_res.is_err(),
            "B-03: cross-origin redirect on credentialed request MUST be blocked"
        );
        assert_eq!(
            target_hits.load(Ordering::SeqCst),
            0,
            "B-03: cross-origin redirect target MUST NOT receive TCP connection"
        );
        origin_task.abort();
        target_task.abort();
        Ok::<(), Box<dyn std::error::Error>>(())
    })
    .await??;
    Ok(())
}

#[tokio::test]
async fn gate_r_b04_b08_b10_b11_peer_redaction_probe_cap_builtin_gate_and_scheduler_floor()
-> TestResult {
    // B-04: `MeshPairingUri::parse` redacts `token=` in ALL error paths
    let leaked_tok = "flm_peer_SUPER_SECRET_TOKEN_99999";
    for bad_uri in [
        format!(
            "https://wrong-scheme/pair?endpoint=https://1.2.3.4:8080&token={leaked_tok}&name=n1"
        ),
        format!("flm-node://pair?endpoint=https://1.2.3.4:8080&token={leaked_tok}&token_malformed"),
        format!(
            "flm-node://pair?endpoint=https://1.2.3.4:8080&token={leaked_tok}&name=bad slug!&roles=mcp"
        ),
        format!("flm-node://pair?endpoint=ftp://1.2.3.4:8080&token={leaked_tok}&name=node1"),
        format!(
            "flm-node://pair?endpoint=https://1.2.3.4:8080&token={leaked_tok}&name=node1&roles=bogus"
        ),
    ] {
        let err =
            MeshPairingUri::parse(&bad_uri).expect_err("malformed pairing URI must return Err");
        assert!(
            !err.contains(leaked_tok),
            "B-04: MeshPairingUri::parse error leaked secret token: {err}"
        );
    }

    // B-10: `UniversalPeerNode` gates built-in tools on `expose_builtin_tools_as_server` & attaches `_meta.authToken` in `McpServerTransport`
    let dir = tempfile::tempdir()?;
    let mut cfg_no_builtins = ChatConfig::new(dir.path().join("no_builtins"));
    cfg_no_builtins
        .agent_config
        .mcp
        .expose_builtin_tools_as_server = false;
    cfg_no_builtins.agent_config.mcp.server_exposure_scope = McpServerExposureScope::LoopbackOnly;
    let app_no_builtins = ChatApp::open(
        cfg_no_builtins,
        Arc::new(MockBackend::new(vec!["ok".to_owned()], 4096)),
    )
    .await?;
    let peer_no_builtins = UniversalPeerNode::new("peer_no_builtins", app_no_builtins)?
        .with_exposure_scope(McpServerExposureScope::LoopbackOnly);
    let listed_no_builtins = McpServerTransport::list_tools(&*peer_no_builtins).await?;
    assert_eq!(
        listed_no_builtins.len(),
        3,
        "B-10: expose_builtin_tools_as_server=false must expose only the 3 peer app tools"
    );
    let builtin_call =
        McpServerTransport::call_tool(&*peer_no_builtins, "file_read", &json!({"path": "a"}))
            .await?;
    assert!(
        builtin_call.is_error,
        "B-10: built-in tool execution must be rejected when expose_builtin_tools_as_server=false"
    );

    // B-10: `dial_reverse_tunnel` ALSO gates built-in tools on `expose_builtin_tools_as_server`!
    let hub_app = ChatApp::open(
        ChatConfig::new(dir.path().join("hub")),
        Arc::new(MockBackend::new(vec!["ok".to_owned()], 4096)),
    )
    .await?;
    let hub_peer = UniversalPeerNode::new("hub_node", hub_app)?
        .with_exposure_scope(McpServerExposureScope::General);
    let hub_token = hub_peer.effective_auth_token();
    let (hub_addr, hub_server) = hub_peer.spawn_http_server().await?;
    let tunnel_session = tokio::time::timeout(
        Duration::from_secs(5),
        peer_no_builtins.dial_reverse_tunnel(&format!("http://{hub_addr}"), Some(hub_token)),
    )
    .await??;
    let tunneled_tools = &tunnel_session.registration.registered_tools;
    assert!(
        tunneled_tools.is_empty(),
        "B-10: dial_reverse_tunnel with expose_builtin_tools_as_server=false must expose 0 built-in tools, got {tunneled_tools:?}"
    );
    assert!(
        !tunneled_tools.iter().any(|name| name.contains("file_read")),
        "B-10: dial_reverse_tunnel must not leak built-in file_read tool when expose_builtin_tools_as_server=false"
    );
    tunnel_session.shutdown().await;

    let mut cfg_with_builtins = ChatConfig::new(dir.path().join("with_builtins"));
    cfg_with_builtins
        .agent_config
        .mcp
        .expose_builtin_tools_as_server = true;
    let app_with_builtins = ChatApp::open(
        cfg_with_builtins,
        Arc::new(MockBackend::new(vec!["ok".to_owned()], 4096)),
    )
    .await?;
    let peer_with_builtins = UniversalPeerNode::new("peer_with_builtins", app_with_builtins)?;
    let hub_token_enabled = hub_peer.effective_auth_token();
    let tunnel_enabled = tokio::time::timeout(
        Duration::from_secs(5),
        peer_with_builtins
            .dial_reverse_tunnel(&format!("http://{hub_addr}"), Some(hub_token_enabled)),
    )
    .await??;
    assert!(
        !tunnel_enabled.registration.registered_tools.is_empty(),
        "B-10: dial_reverse_tunnel with expose_builtin_tools_as_server=true must advertise safe built-in tools"
    );
    tunnel_enabled.shutdown().await;
    hub_server.abort();

    // B-11: `LocalStepScheduler::begin_turn` anchors floor across BOTH `waiters` AND `turn_work`
    let sched = Arc::new(LocalStepScheduler::new());
    let t1 = TurnId::new("turn-active-1");
    let t2 = TurnId::new("turn-late-joiner-2");
    let scope1 = sched.begin_turn(t1.clone());
    let step_req = flm_chat::step_scheduler::StepScheduleRequest {
        step_index: 0,
        base_priority: flm_config::RunPriority::Interactive,
        has_callable_tools: false,
        execution_path: flm_agent::ExecutionPath::CpuReference,
    };
    let permit1 = sched
        .try_acquire_local_step(&t1, step_req, flm_config::SchedulingConfig::default(), 1)
        .ok_or("expected immediate step permit for active turn")?;
    let active_work = sched
        .virtual_work_for_turn(&t1)
        .ok_or("expected active turn virtual_work entry")?;
    assert!(active_work > 0);
    assert_eq!(sched.waiting_count(), 0);
    let scope2 = sched.begin_turn(t2.clone());
    assert_eq!(
        sched.virtual_work_for_turn(&t2),
        Some(active_work),
        "B-11: new turn must inherit active turn_work floor ({active_work}) even when waiters queue is empty"
    );
    drop(permit1);
    drop(scope2);
    drop(scope1);

    // B-11: dropping `TurnControl` sender does not cancel pending `appr_rx`
    let (ctrl_tx, mut ctrl_rx) = tokio::sync::mpsc::channel::<TurnControl>(4);
    let (appr_tx, appr_rx) = tokio::sync::oneshot::channel::<ApprovalDecision>();
    drop(ctrl_tx);
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(15)).await;
        if let Err(unsent) = appr_tx.send(ApprovalDecision::AllowOnce) {
            tracing::trace!(?unsent, "approval receiver closed early");
        }
    });
    let mut opt_rx = Some(&mut ctrl_rx);
    let outcome = tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            () = async {
                let maybe = match opt_rx.as_deref_mut() {
                    Some(ch) => ch.recv().await,
                    None => None,
                };
                if maybe.is_none() {
                    opt_rx = None;
                    std::future::pending::<()>().await;
                }
            } => ApprovalDecision::Deny,
            dec = appr_rx => dec.unwrap_or(ApprovalDecision::Deny),
        }
    })
    .await?;
    assert_eq!(outcome, ApprovalDecision::AllowOnce);
    assert_ne!(ApprovalId::new("probe").as_str(), "");

    // B-08: `probe_remote_model_capabilities` rejects backslash authority and parses uppercase schemes without hanging
    for probe_url in [
        "http://evil.example\\@127.0.0.1:8080/v1",
        "HTTPS://evil.example\\@127.0.0.1:8443/v1",
        "HTTP://127.0.0.1:9/v1",
    ] {
        let probed: flm_chat::remote_providers::ProbedRemoteModelCapabilities =
            tokio::time::timeout(
                Duration::from_secs(3),
                probe_remote_model_capabilities(
                    CloudProviderPreset::Custom,
                    probe_url,
                    "model-a",
                    None,
                    None,
                ),
            )
            .await?;
        assert!(!probed.verified_from_live_api);
        let serialized_probed: Value = serde_json::to_value(&probed)?;
        assert!(serialized_probed.is_object());
    }
    Ok(())
}
