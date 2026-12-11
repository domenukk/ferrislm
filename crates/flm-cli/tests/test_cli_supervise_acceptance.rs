// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `flm supervise` subcommands (`steer`, `grant`, `cancel`, `list`, `attach`).
#![cfg(test)]

use std::{error::Error, path::PathBuf, process::Command, sync::Arc, time::Duration};

fn flm_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flm"))
}

#[tokio::test]
async fn test_supervise_steer_cancel_grant_persists_state() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let shared_store_dir = dir.path().join(flm_config::SHARED_STORE_DIR_NAME);
    let mut cfg = flm_chat::ChatConfig::new(shared_store_dir.clone());
    cfg.auto_title = false;
    let conv_id = {
        let app =
            flm_chat::ChatApp::open(cfg.clone(), Arc::new(flm_chat::HeadlessNoopBackend::new()))
                .await?;
        let cid = app.create(flm_chat::PresetId::assistant()).await?;
        let mut tree = app.get_conversation(&cid).await?;
        let _user_id =
            tree.append_user_message("Initial task instructions".to_owned(), Vec::new())?;
        let asst_msg_id = tree.append_assistant_placeholder(None)?;
        if let Some(node) = tree.nodes.get_mut(&asst_msg_id) {
            node.message.content = vec![flm_agent::ContentPart::Text(
                "Working on task...".to_owned(),
            )];
        }
        app.save_conversation(&cid, tree).await?;
        app.shutdown().await?;
        cid
    };
    tokio::time::sleep(Duration::from_millis(50)).await;

    // 1. flm supervise steer <conv_id> "Pivot: focus on safety"
    let steer_out = Command::new(flm_bin())
        .args([
            "supervise",
            "steer",
            conv_id.as_str(),
            "Pivot: focus on safety",
        ])
        .env("XDG_DATA_HOME", dir.path())
        .output()?;
    assert!(
        steer_out.status.success(),
        "flm supervise steer: {}",
        String::from_utf8_lossy(&steer_out.stderr)
    );

    // 2. flm supervise grant <conv_id> --tokens 4096
    let grant_out = Command::new(flm_bin())
        .args(["supervise", "grant", conv_id.as_str(), "--tokens", "4096"])
        .env("XDG_DATA_HOME", dir.path())
        .output()?;
    assert!(
        grant_out.status.success(),
        "flm supervise grant: {}",
        String::from_utf8_lossy(&grant_out.stderr)
    );

    // 3. flm supervise cancel <conv_id>
    let cancel_out = Command::new(flm_bin())
        .args(["supervise", "cancel", conv_id.as_str()])
        .env("XDG_DATA_HOME", dir.path())
        .output()?;
    assert!(
        cancel_out.status.success(),
        "flm supervise cancel: {}",
        String::from_utf8_lossy(&cancel_out.stderr)
    );

    // 4. Verify flm supervise list (via both XDG_DATA_HOME and global --store-dir) & attach output
    let list_out = Command::new(flm_bin())
        .args(["supervise", "list"])
        .env("XDG_DATA_HOME", dir.path())
        .output()?;
    assert!(list_out.status.success());
    let list_str = String::from_utf8_lossy(&list_out.stdout);
    assert!(list_str.contains(conv_id.as_str()));

    let list_global_flag_out = Command::new(flm_bin())
        .args([
            "--store-dir",
            shared_store_dir.to_str().expect("utf8 store_dir"),
            "supervise",
            "list",
        ])
        .output()?;
    assert!(list_global_flag_out.status.success());
    assert!(String::from_utf8_lossy(&list_global_flag_out.stdout).contains(conv_id.as_str()));

    let attach_out = Command::new(flm_bin())
        .args(["supervise", "attach", conv_id.as_str()])
        .env("XDG_DATA_HOME", dir.path())
        .output()?;
    assert!(attach_out.status.success());
    let attach_str = String::from_utf8_lossy(&attach_out.stdout);
    assert!(attach_str.contains("Pivot: focus on safety"));

    // 5. Verify persisted state in ConversationTree and RunRegistry through ChatApp
    let app = flm_chat::ChatApp::open(cfg, Arc::new(flm_chat::HeadlessNoopBackend::new())).await?;
    let tree = app.get_conversation(&conv_id).await?;
    let msgs = tree.active_messages();
    let has_steer = msgs.iter().any(|m| {
        m.content.iter().any(|part| match part {
            flm_agent::ContentPart::Text(t) => t.contains("Pivot: focus on safety"),
            _ => false,
        })
    });
    assert!(
        has_steer,
        "steered message must be present in conversation tree"
    );

    let run_id = flm_chat::run::RunId::new(conv_id.as_str());
    let snap = app.get_run(&run_id).await.expect("snapshot in registry");
    let budget = snap.budget.expect("run budget must exist");
    assert_eq!(budget.max_tokens, 4096, "granted token budget must match");

    let asst_msg_id = tree.cursor.expect("cursor node");
    let cursor_node = tree.nodes.get(&asst_msg_id).expect("node");
    assert_eq!(
        cursor_node.execution_status,
        Some(flm_chat::types::TurnExecutionStatus::StoppedByUser)
    );
    assert_eq!(snap.status, flm_chat::run::RunStatus::Stopped);
    app.shutdown().await?;

    Ok(())
}

#[tokio::test]
async fn test_supervise_utf8_truncation_and_json_output() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let mut cfg = flm_chat::ChatConfig::new(dir.path().join(flm_config::SHARED_STORE_DIR_NAME));
    cfg.auto_title = false;

    // Construct a message where byte 117 falls inside a 4-byte UTF-8 codepoint ('🦀' at bytes 116..120)
    // and total byte length > 120 so truncation triggers.
    let multibyte_msg = format!("{}🦀 tail_exceeding_120_bytes", "a".repeat(116));
    assert!(multibyte_msg.len() > 120);
    assert!(!multibyte_msg.is_char_boundary(117));

    let conv_id = {
        let app =
            flm_chat::ChatApp::open(cfg.clone(), Arc::new(flm_chat::HeadlessNoopBackend::new()))
                .await?;
        let cid = app.create(flm_chat::PresetId::assistant()).await?;
        let mut tree = app.get_conversation(&cid).await?;
        let _user_id = tree.append_user_message(multibyte_msg, Vec::new())?;
        let asst_msg_id = tree.append_assistant_placeholder(None)?;
        if let Some(node) = tree.nodes.get_mut(&asst_msg_id) {
            node.message.content = vec![flm_agent::ContentPart::Text(
                "Working on task...".to_owned(),
            )];
        }
        app.save_conversation(&cid, tree).await?;
        app.shutdown().await?;
        cid
    };
    tokio::time::sleep(Duration::from_millis(50)).await;

    // 1. Human-mode `flm supervise attach <conv_id>` must not panic on multi-byte UTF-8 boundary
    let attach_human = Command::new(flm_bin())
        .args(["supervise", "attach", conv_id.as_str()])
        .env("XDG_DATA_HOME", dir.path())
        .output()?;
    assert!(
        attach_human.status.success(),
        "flm supervise attach panicked or failed on multi-byte UTF-8:\n{}",
        String::from_utf8_lossy(&attach_human.stderr)
    );
    let attach_stdout = String::from_utf8_lossy(&attach_human.stdout);
    assert!(attach_stdout.contains("Turn #1"));

    // 2. `--json` output for `steer`, `grant`, `cancel`, and `attach`
    let steer_out = Command::new(flm_bin())
        .args([
            "--json",
            "supervise",
            "steer",
            conv_id.as_str(),
            "Verify JSON steer",
        ])
        .env("XDG_DATA_HOME", dir.path())
        .output()?;
    assert!(steer_out.status.success());
    let steer_json: serde_json::Value = serde_json::from_slice(&steer_out.stdout)?;
    assert_eq!(steer_json["run_id"], conv_id.as_str());
    assert_eq!(steer_json["note"], "Verify JSON steer");

    let grant_out = Command::new(flm_bin())
        .args([
            "--json",
            "supervise",
            "grant",
            conv_id.as_str(),
            "--tokens",
            "8192",
        ])
        .env("XDG_DATA_HOME", dir.path())
        .output()?;
    assert!(grant_out.status.success());
    let grant_json: serde_json::Value = serde_json::from_slice(&grant_out.stdout)?;
    assert_eq!(grant_json["run_id"], conv_id.as_str());
    assert_eq!(grant_json["granted_tokens"], 8192);

    let cancel_out = Command::new(flm_bin())
        .args(["--json", "supervise", "cancel", conv_id.as_str()])
        .env("XDG_DATA_HOME", dir.path())
        .output()?;
    assert!(cancel_out.status.success());
    let cancel_json: serde_json::Value = serde_json::from_slice(&cancel_out.stdout)?;
    assert_eq!(cancel_json["run_id"], conv_id.as_str());
    assert_eq!(cancel_json["status"], "cancelled");

    let attach_json_out = Command::new(flm_bin())
        .args(["--json", "supervise", "attach", conv_id.as_str()])
        .env("XDG_DATA_HOME", dir.path())
        .output()?;
    assert!(attach_json_out.status.success());
    let attach_json: serde_json::Value = serde_json::from_slice(&attach_json_out.stdout)?;
    assert_eq!(attach_json["run_id"], conv_id.as_str());
    assert!(
        attach_json["messages"]
            .as_array()
            .is_some_and(|m| m.len() >= 2)
    );

    Ok(())
}
