// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L73.E.1`: Durable OS-Agnostic `PermissionGrantStore`
//! (`TABLE_PERMISSION_GRANTS` in `RedbTrajectoryStore` & Web OPFS/IndexedDB Store).
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    Decision, Permission, PermissionGrantDecision, PermissionGrantRecord, PermissionGrantScope,
    Policy, types::ToolName,
};
use flm_chat::{
    ChatApp, HeadlessNoopBackend, PermissionGrantStore, app_mount::ChatConfig,
    ledger_store::OpfsIndexedDbLedgerStore,
};

#[tokio::test]
async fn redb_permission_grants_survive_cold_restart_and_auto_load_into_policy() {
    let dir = tempfile::tempdir().expect("tempdir");
    let conv_id = flm_agent::types::ConversationId::new("conv-perm-1");

    {
        let cfg = ChatConfig::new(dir.path());
        let app = ChatApp::open(cfg, Arc::new(HeadlessNoopBackend::new()))
            .await
            .expect("open ChatApp");

        let folder_grant = PermissionGrantRecord {
            grant_id: "grant-folder-write".to_owned(),
            scope: PermissionGrantScope::Workspace(dir.path().to_path_buf()),
            tool_name: "write_file".to_owned(),
            resource_pattern: format!("{}/**", dir.path().display()),
            decision: PermissionGrantDecision::Allow,
            created_at_unix_ms: 1_710_000_100_000,
        };
        let conv_grant = PermissionGrantRecord {
            grant_id: "grant-conv-webfetch".to_owned(),
            scope: PermissionGrantScope::Conversation(conv_id.clone()),
            tool_name: "web_fetch".to_owned(),
            resource_pattern: "https://docs.rs/*".to_owned(),
            decision: PermissionGrantDecision::Allow,
            created_at_unix_ms: 1_710_000_200_000,
        };
        let dangerous_allow = PermissionGrantRecord {
            grant_id: "grant-conv-bash".to_owned(),
            scope: PermissionGrantScope::Conversation(conv_id.clone()),
            tool_name: "bash".to_owned(),
            resource_pattern: "cargo test*".to_owned(),
            decision: PermissionGrantDecision::Allow,
            created_at_unix_ms: 1_710_000_250_000,
        };
        let global_deny = PermissionGrantRecord {
            grant_id: "grant-global-deny-rm".to_owned(),
            scope: PermissionGrantScope::Global,
            tool_name: "bash".to_owned(),
            resource_pattern: "rm -rf*".to_owned(),
            decision: PermissionGrantDecision::Deny,
            created_at_unix_ms: 1_710_000_300_000,
        };

        app.grant_permission_durable(folder_grant)
            .await
            .expect("persist folder grant");
        app.grant_permission_durable(conv_grant)
            .await
            .expect("persist conversation grant");
        app.grant_permission_durable(dangerous_allow)
            .await
            .expect("persist dangerous allow grant");
        app.grant_permission_durable(global_deny)
            .await
            .expect("persist global deny grant");
    }

    // Reopen ChatApp from cold storage and verify Policy auto-loaded TABLE_PERMISSION_GRANTS.
    let reopened = ChatApp::open(
        ChatConfig::new(dir.path()),
        Arc::new(HeadlessNoopBackend::new()),
    )
    .await
    .expect("reopen ChatApp from cold storage");

    let persisted = reopened
        .list_permission_grants()
        .expect("list persisted grants");
    assert_eq!(persisted.len(), 4);

    let policy = reopened.policy().read().await;
    let target_file = dir.path().join("src/lib.rs");

    // 1. Workspace folder grant approves write_file without re-prompting.
    assert_eq!(
        policy.decide_resource(
            &ToolName::new("write_file"),
            Permission::WriteLocal,
            Some(&target_file.to_string_lossy()),
            Some(dir.path()),
            Some(&conv_id),
        ),
        Decision::Approve
    );

    // 2. Non-dangerous conversation grant approves `web_fetch` in conv_id, asks in other conversations,
    //    and SEC-08 keeps `Permission::Dangerous` at `AskUser` even when a persisted Allow grant exists.
    assert_eq!(
        policy.decide_resource(
            &ToolName::new("web_fetch"),
            Permission::Network,
            Some("https://docs.rs/tokio"),
            Some(dir.path()),
            Some(&conv_id),
        ),
        Decision::Approve
    );
    assert_eq!(
        policy.decide_resource(
            &ToolName::new("bash"),
            Permission::Dangerous,
            Some("cargo test -p flm-chat"),
            Some(dir.path()),
            Some(&conv_id),
        ),
        Decision::AskUser
    );
    let other_conv = flm_agent::types::ConversationId::new("conv-other");
    assert_eq!(
        policy.decide_resource(
            &ToolName::new("web_fetch"),
            Permission::Network,
            Some("https://docs.rs/tokio"),
            Some(dir.path()),
            Some(&other_conv),
        ),
        Decision::AskUser
    );

    // 3. Global deny grant strictly overrides allow grants.
    assert_eq!(
        policy.decide_resource(
            &ToolName::new("bash"),
            Permission::Dangerous,
            Some("rm -rf /tmp/foo"),
            Some(dir.path()),
            Some(&conv_id),
        ),
        Decision::Deny
    );
    drop(policy);
}

#[test]
fn opfs_indexeddb_permission_grant_store_roundtrip() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = OpfsIndexedDbLedgerStore::open_in_dir(dir.path()).expect("open OPFS store");
    let grant = PermissionGrantRecord {
        grant_id: "grant-web-opfs-1".to_owned(),
        scope: PermissionGrantScope::Global,
        tool_name: "http_request".to_owned(),
        resource_pattern: "https://api.example.org/*".to_owned(),
        decision: PermissionGrantDecision::Allow,
        created_at_unix_ms: 1_710_000_500_000,
    };
    store
        .upsert_grant(&grant)
        .expect("save grant to OPFS store");

    let exported_bytes = store.export_opfs_bytes().expect("export OPFS bytes");
    let restored =
        OpfsIndexedDbLedgerStore::from_opfs_bytes(&exported_bytes).expect("restore OPFS store");

    let mut policy = Policy::default_desktop();
    let count = restored
        .load_into_policy(&mut policy)
        .expect("load grants into policy");
    assert_eq!(count, 1);
    assert_eq!(
        policy.decide_resource(
            &ToolName::new("http_request"),
            Permission::Network,
            Some("https://api.example.org/v1/models"),
            None,
            None,
        ),
        Decision::Approve
    );
}
