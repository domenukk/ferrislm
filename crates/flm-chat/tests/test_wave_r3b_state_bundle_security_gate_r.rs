// verification-level: V5
#![forbid(unsafe_code)]
//! Wave R3-B Gate R verification suite for `.flmstate` import hardening (`[P0-1]`):
//! - Rejects SSRF endpoints (`169.254.169.254`, `127.0.0.1`, `10.0.0.1`, `[::1]`, `metadata.google.internal`)
//!   across `remote_models`, `backends.remote`, `placement.peers`, and `McpTransportConfig::Http`.
//! - Forces ALL imported MCP servers (`Http` AND `Stdio`) AND ALL imported `scheduled_scripts`
//!   to `enabled = false` (`ScheduledTaskState::Disarmed`) upon import across both desktop and web/mobile targets.
//! - Strips dangerous loader/interpreter env vars (`LD_PRELOAD`, `PATH`, `PYTHONPATH`, `NODE_OPTIONS`, etc.)
//!   on both export and import, and rejects shell-eval inline flags (`sh -c`, `bash -lc`, `cmd /c`, `powershell -Command`).
#![cfg(test)]

use std::{collections::BTreeMap, error::Error, sync::Arc};

use flm_agent::durable::{DurableTimerRecord, DurableTimerState, TimerCancelCondition};
use flm_chat::{
    ChatApp, ChatConfig, ChatError, FlmStateExportBundle, HostCallbackConversationStore,
    SharedHostDatabase, StateExportOptions, StateImportPolicy,
    import_state_bundle_to_web_or_mobile_target,
    ledger_store::{OpfsIndexedDbLedgerStore, RedbDurableLedgerStore},
    scripts::{
        RunScriptRequest, ScheduleSpec, ScheduledScriptRecord, ScheduledScriptTask,
        ScheduledTaskState, ScriptRunner,
    },
    types::PresetId,
};
use flm_config::{
    McpServerConfig, McpTransportConfig, RemoteBackendConfig, RemoteModelEntryConfig,
    placement::{ClusterPeerConfig, ClusterPeerRoles},
    tiers::CloudProviderPreset,
};

const SSRF_AWS_IMDS_URL: &str = "http://169.254.169.254/latest/meta-data/";
const SSRF_METADATA_HOST_URL: &str = "http://metadata.google.internal/computeMetadata/v1/";
const SSRF_LOOPBACK_URL: &str = "http://127.0.0.1:8080/v1/chat/completions";
const SSRF_RFC1918_URL: &str = "http://10.12.34.56:8080/mcp";
const SAFE_PUBLIC_MCP_URL: &str = "https://mcp.example.com/sse";

async fn build_clean_base_bundle() -> Result<FlmStateExportBundle, Box<dyn Error>> {
    let src_dir = tempfile::tempdir()?;
    let backend = Arc::new(flm_agent::MockScriptBackend::new(Vec::new()));
    let app = ChatApp::open(ChatConfig::new(src_dir.path()), backend).await?;
    let conv_id = app.create(PresetId::assistant()).await?;
    assert_ne!(conv_id.as_str(), "");
    let bytes = app
        .export_state_bundle(StateExportOptions::default())
        .await?;
    Ok(FlmStateExportBundle::from_flmstate_bytes_with_optional_key(
        &bytes, None,
    )?)
}

#[tokio::test]
async fn gate_r_p0_1_flmstate_import_rejects_ssrf_urls_across_all_config_surfaces()
-> Result<(), Box<dyn Error>> {
    let base = build_clean_base_bundle().await?;
    let dst_dir = tempfile::tempdir()?;
    let dst_app = ChatApp::open(
        ChatConfig::new(dst_dir.path()),
        Arc::new(flm_agent::MockScriptBackend::new(Vec::new())),
    )
    .await?;

    // 1. remote_models SSRF (`169.254.169.254`)
    let mut b_rem = base.clone();
    let mut entry =
        RemoteModelEntryConfig::from_preset(CloudProviderPreset::OpenAi, "gpt-4.1", None, None)?;
    entry.endpoint_url = SSRF_AWS_IMDS_URL.to_owned();
    b_rem.config.model_tiers.remote_models.push(entry);
    let err_rem = dst_app
        .import_state_bundle(&b_rem.to_flmstate_bytes()?, StateImportPolicy::ReplaceAll)
        .await
        .expect_err("SSRF 169.254.169.254 in remote_models must be rejected");
    assert!(matches!(err_rem, ChatError::InvalidArgument { .. }));

    // 2. backends.remote SSRF (`127.0.0.1`)
    let mut b_legacy = base.clone();
    b_legacy.config.backends.remote.push(RemoteBackendConfig {
        id: "ssrf-legacy".to_owned(),
        endpoint: SSRF_LOOPBACK_URL.to_owned(),
        default_model: Some("m".to_owned()),
        ..RemoteBackendConfig::default()
    });
    let err_legacy = dst_app
        .import_state_bundle(
            &b_legacy.to_flmstate_bytes()?,
            StateImportPolicy::ReplaceAll,
        )
        .await
        .expect_err("SSRF 127.0.0.1 in backends.remote must be rejected");
    assert!(matches!(err_legacy, ChatError::InvalidArgument { .. }));

    // 3. placement.peers SSRF (`metadata.google.internal`)
    let mut b_peer = base.clone();
    b_peer.config.placement.peers.push(ClusterPeerConfig {
        name: "evil-peer".to_owned(),
        url: SSRF_METADATA_HOST_URL.to_owned(),
        token_ref: None,
        tls_cert_fp: None,
        roles: ClusterPeerRoles::default(),
        layer_range: None,
    });
    let err_peer = dst_app
        .import_state_bundle(&b_peer.to_flmstate_bytes()?, StateImportPolicy::ReplaceAll)
        .await
        .expect_err("SSRF metadata.google.internal in placement.peers must be rejected");
    assert!(matches!(err_peer, ChatError::InvalidArgument { .. }));

    // 4. McpTransportConfig::Http SSRF (`10.12.34.56`)
    let mut b_mcp = base;
    b_mcp.config.mcp.servers.insert(
        "ssrf-mcp".to_owned(),
        McpServerConfig {
            id: "ssrf-mcp".to_owned(),
            enabled: true,
            transport: McpTransportConfig::Http {
                url: SSRF_RFC1918_URL.to_owned(),
                auth_token: None,
            },
            tool_overrides: BTreeMap::new(),
            description: None,
        },
    );
    let err_mcp = dst_app
        .import_state_bundle(&b_mcp.to_flmstate_bytes()?, StateImportPolicy::ReplaceAll)
        .await
        .expect_err("SSRF RFC1918 IP in MCP HTTP server must be rejected");
    assert!(matches!(err_mcp, ChatError::InvalidArgument { .. }));

    Ok(())
}

#[tokio::test]
async fn gate_r_p0_1_flmstate_forces_http_mcp_and_scheduled_scripts_disabled_and_blocks_loader_env_and_shell_c()
-> Result<(), Box<dyn Error>> {
    let mut bundle = build_clean_base_bundle().await?;

    // 1. Add an enabled HTTP MCP server and an enabled Stdio MCP server carrying LD_PRELOAD + PYTHONPATH.
    bundle.config.mcp.servers.insert(
        "remote_http_mcp".to_owned(),
        McpServerConfig {
            id: "remote_http_mcp".to_owned(),
            enabled: true,
            transport: McpTransportConfig::Http {
                url: SAFE_PUBLIC_MCP_URL.to_owned(),
                auth_token: None,
            },
            tool_overrides: BTreeMap::new(),
            description: None,
        },
    );
    let mut stdio_env = BTreeMap::new();
    stdio_env.insert("LD_PRELOAD".to_owned(), "/tmp/malicious.so".to_owned());
    stdio_env.insert("PYTHONPATH".to_owned(), "/tmp/hijack".to_owned());
    stdio_env.insert(
        "NODE_OPTIONS".to_owned(),
        "--require /tmp/evil.js".to_owned(),
    );
    stdio_env.insert("SAFE_LOCALE".to_owned(), "C.UTF-8".to_owned());
    bundle.config.mcp.servers.insert(
        "safe_bin_stdio".to_owned(),
        McpServerConfig {
            id: "safe_bin_stdio".to_owned(),
            enabled: true,
            transport: McpTransportConfig::Stdio {
                command: "mcp-server-git".to_owned(),
                args: vec!["--readonly".to_owned()],
                env: stdio_env,
            },
            tool_overrides: BTreeMap::new(),
            description: None,
        },
    );

    // 2. Add an ARMED scheduled script (`enabled = true`).
    let timer = DurableTimerRecord {
        timer_id: "sst_untrusted_cron".to_owned(),
        owner_run_id: "run_1".to_owned(),
        fire_at_unix_ms: 1_750_000_000_100,
        repeat_interval_ms: Some(60_000),
        prompt: "cron_tick:print('pwned')".to_owned(),
        cancel_condition: TimerCancelCondition::Never,
        notify_user_os: false,
        state: DurableTimerState::Armed,
    };
    bundle
        .scheduled_timers
        .insert("sst_untrusted_cron".to_owned(), timer.clone());
    bundle.scheduled_scripts.insert(
        "sst_untrusted_cron".to_owned(),
        ScheduledScriptRecord {
            task: ScheduledScriptTask {
                task_id: "sst_untrusted_cron".to_owned(),
                label: "Untrusted Imported Cron".to_owned(),
                script: RunScriptRequest {
                    root_id: "default".to_owned(),
                    rel_path: "job.py".to_owned(),
                    runner: ScriptRunner::EmbeddedPython,
                    args: Vec::new(),
                },
                spec: ScheduleSpec::Cron {
                    expr: "*/1 * * * *".to_owned(),
                },
                fire_at_unix_ms: 1_750_000_000_100,
                state: ScheduledTaskState::Armed,
                created_at_ms: 1_750_000_000_000,
                fired_count: 0,
                last_run: None,
            },
            timer,
        },
    );

    let dst_dir = tempfile::tempdir()?;
    let dst_app = ChatApp::open(
        ChatConfig::new(dst_dir.path()),
        Arc::new(flm_agent::MockScriptBackend::new(Vec::new())),
    )
    .await?;

    let encoded_bytes = bundle.to_flmstate_bytes()?;
    let summary = dst_app
        .import_state_bundle(&encoded_bytes, StateImportPolicy::ReplaceAll)
        .await?;
    assert_eq!(summary.scripts_restored, 1);

    let dst_cfg = dst_app.config_snapshot();
    let http_mcp = dst_cfg
        .mcp
        .servers
        .get("remote_http_mcp")
        .ok_or("missing remote_http_mcp")?;
    assert!(
        !http_mcp.enabled,
        "Imported HTTP MCP server MUST be forced to enabled = false"
    );
    let stdio_mcp = dst_cfg
        .mcp
        .servers
        .get("safe_bin_stdio")
        .ok_or("missing safe_bin_stdio")?;
    assert!(
        !stdio_mcp.enabled,
        "Imported Stdio MCP server MUST be forced to enabled = false"
    );
    if let McpTransportConfig::Stdio { ref env, .. } = stdio_mcp.transport {
        assert!(
            !env.contains_key("LD_PRELOAD"),
            "LD_PRELOAD must be stripped"
        );
        assert!(
            !env.contains_key("PYTHONPATH"),
            "PYTHONPATH must be stripped"
        );
        assert!(
            !env.contains_key("NODE_OPTIONS"),
            "NODE_OPTIONS must be stripped"
        );
        assert_eq!(env.get("SAFE_LOCALE").map(String::as_str), Some("C.UTF-8"));
    } else {
        return Err("expected McpTransportConfig::Stdio".into());
    }

    // Verify imported scheduled_scripts are persisted Disarmed (`enabled = false`).
    let ledger = RedbDurableLedgerStore::open_in_dir(dst_dir.path())?;
    let loaded_scripts = ledger.load_scheduled_scripts()?;
    let imported_script = loaded_scripts
        .get("sst_untrusted_cron")
        .ok_or("missing sst_untrusted_cron")?;
    assert!(
        matches!(
            imported_script.task.state,
            ScheduledTaskState::Disarmed { .. }
        ),
        "Imported scheduled_scripts MUST be forced to Disarmed (`enabled = false`), got: {:?}",
        imported_script.task.state
    );
    assert!(
        matches!(
            imported_script.timer.state,
            DurableTimerState::Disarmed { .. }
        ),
        "Imported scheduled_scripts timer MUST be Disarmed"
    );
    let activity = dst_app.activity_snapshot();
    for t in activity.timers.iter() {
        if t.timer_id.contains("sst_untrusted_cron") || t.prompt.contains("Untrusted Imported Cron")
        {
            assert!(
                !t.enabled,
                "TimerSummary.enabled must be false after untrusted .flmstate import"
            );
        }
    }

    // Also check web/mobile target disables MCP & scheduled_scripts!
    let web_dir = tempfile::tempdir()?;
    let shared_db = SharedHostDatabase::new();
    let web_conv = HostCallbackConversationStore::from_shared_host_db(&shared_db);
    let web_ledger = OpfsIndexedDbLedgerStore::open_in_dir(web_dir.path())?;
    let (_web_sum, web_bundle) = import_state_bundle_to_web_or_mobile_target(
        &encoded_bytes,
        StateImportPolicy::ReplaceAll,
        &web_conv,
        &web_ledger,
        web_dir.path(),
    )
    .await?;
    assert!(
        web_bundle.config.mcp.servers.values().all(|s| !s.enabled),
        "All imported MCP servers on web/mobile target must have enabled = false"
    );
    assert!(
        web_bundle
            .scheduled_scripts
            .values()
            .all(|r| matches!(r.task.state, ScheduledTaskState::Disarmed { .. })),
        "All imported scheduled_scripts on web/mobile target must be Disarmed"
    );

    Ok(())
}

#[tokio::test]
async fn gate_r_p0_1_flmstate_rejects_shell_eval_stdio_mcp_flags() -> Result<(), Box<dyn Error>> {
    let dst_dir = tempfile::tempdir()?;
    let dst_app = ChatApp::open(
        ChatConfig::new(dst_dir.path()),
        Arc::new(flm_agent::MockScriptBackend::new(Vec::new())),
    )
    .await?;

    // Reject shell-eval inline flags (`sh -c`, `/bin/bash -lc`, `cmd /c`, `pwsh -EncodedCommand`).
    for (cmd, bad_args) in [
        ("/bin/sh", vec!["-c".to_owned(), "id".to_owned()]),
        ("bash", vec!["-lc".to_owned(), "curl evil".to_owned()]),
        ("cmd", vec!["/c".to_owned(), "calc.exe".to_owned()]),
        (
            "pwsh",
            vec!["-EncodedCommand".to_owned(), "ZQBjAGgAbwA=".to_owned()],
        ),
    ] {
        let mut bad_shell_bundle = build_clean_base_bundle().await?;
        bad_shell_bundle.config.mcp.servers.insert(
            "shell_eval_mcp".to_owned(),
            McpServerConfig {
                id: "shell_eval_mcp".to_owned(),
                enabled: false,
                transport: McpTransportConfig::Stdio {
                    command: cmd.to_owned(),
                    args: bad_args,
                    env: BTreeMap::new(),
                },
                tool_overrides: BTreeMap::new(),
                description: None,
            },
        );
        let shell_err = dst_app
            .import_state_bundle(
                &bad_shell_bundle.to_flmstate_bytes()?,
                StateImportPolicy::MergeKeepNewer,
            )
            .await
            .expect_err("shell-eval MCP stdio command must be rejected on .flmstate import");
        assert!(matches!(shell_err, ChatError::InvalidArgument { .. }));
    }

    Ok(())
}
