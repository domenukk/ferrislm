// verification-level: V5
#![forbid(unsafe_code)]
//! Gate R integration tests verifying workspace export/import round-trips across
//! `ChatApp::workdir()` (`<store_dir>/flm_workspace`), `WorkspaceService`, nested/empty
//! directories, arbitrary binary files, secret scrubbing, edit precedence, `ReplaceAll` vs
//! `MergeKeepNewer`, external-workdir safety, and traversal/symlink rejection.
#![cfg(test)]

use std::sync::Arc;

use flm_chat::{
    ChatApp, ChatError, FlmStateExportBundle, HeadlessNoopBackend, StateExportOptions,
    StateImportPolicy, app_mount::ChatConfig, workspace::WorkspaceService,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[tokio::test]
async fn test_workdir_workspace_roundtrip_binary_empty_dirs_secrets_and_policies() -> TestResult {
    let src_store = tempfile::tempdir()?;
    let dst_store = tempfile::tempdir()?;
    let external_secret_dir = tempfile::tempdir()?;
    let external_secret_file = external_secret_dir.path().join("outside.txt");
    std::fs::write(&external_secret_file, b"OUTSIDE_HOST_DATA")?;

    let backend: Arc<dyn flm_agent::InferenceBackend> = Arc::new(HeadlessNoopBackend::new());
    let src_app = ChatApp::open(ChatConfig::new(src_store.path()), Arc::clone(&backend)).await?;
    let src_ws = WorkspaceService::for_store_dir(src_store.path())?;
    let src_workdir = src_app.workdir();
    assert_eq!(src_ws.sandbox_root(), std::fs::canonicalize(&src_workdir)?);

    // Populate workspace via WorkspaceService (same path as the native File Browser).
    src_ws.write_file("sandbox", "README.md", "# Project Alpha\n")?;
    src_ws.mkdir("sandbox", "src")?;
    src_ws.mkdir("sandbox", "src/tools")?;
    src_ws.write_file(
        "sandbox",
        "src/tools/analyze.py",
        "#!/usr/bin/env python3\nprint('ok')\n",
    )?;
    src_ws.mkdir("sandbox", "drafts")?;
    src_ws.mkdir("sandbox", "archive")?;
    src_ws.mkdir("sandbox", "archive/2026")?;
    src_ws.mkdir("sandbox", "archive/2026/empty")?;

    // Binary file with NUL bytes and non-UTF-8 bytes.
    let binary_payload: Vec<u8> = vec![
        0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0xFF, 0xFE, 0x01, 0x42,
    ];
    std::fs::create_dir_all(src_workdir.join("assets"))?;
    std::fs::write(src_workdir.join("assets/logo.bin"), &binary_payload)?;

    // Secret files that MUST be excluded when include_secrets = false.
    std::fs::write(src_workdir.join(".env"), b"API_KEY=super-secret-env\n")?;
    std::fs::write(src_workdir.join("secrets.toml"), b"token = 'top-secret'\n")?;
    std::fs::create_dir_all(src_workdir.join("keys"))?;
    std::fs::write(
        src_workdir.join("keys/private.pem"),
        b"-----BEGIN PRIVATE KEY-----\n",
    )?;
    std::fs::write(src_workdir.join("id_ed25519"), b"PRIVATE-SSH-KEY\n")?;

    // Skipped VCS/build internals.
    std::fs::create_dir_all(src_workdir.join(".git"))?;
    std::fs::write(src_workdir.join(".git/config"), b"[core]\n")?;
    std::fs::create_dir_all(src_workdir.join("target/debug"))?;
    std::fs::write(src_workdir.join("target/debug/out"), b"artifact")?;

    // Symlink pointing outside workdir MUST NOT be exported.
    #[cfg(unix)]
    std::os::unix::fs::symlink(&external_secret_file, src_workdir.join("escape_link.txt"))?;

    let archive_bytes = src_app
        .export_state_bundle(StateExportOptions {
            trajectory_days: None,
            include_attachments: true,
            include_box_vfs_workspace: true,
            include_secrets: false,
        })
        .await?;

    let decoded = FlmStateExportBundle::from_flmstate_bytes(&archive_bytes)?;
    assert_eq!(
        decoded.box_vfs_files.get("README.md").map(Vec::as_slice),
        Some(b"# Project Alpha\n".as_slice())
    );
    assert_eq!(
        decoded
            .box_vfs_files
            .get("src/tools/analyze.py")
            .map(Vec::as_slice),
        Some(b"#!/usr/bin/env python3\nprint('ok')\n".as_slice())
    );
    assert_eq!(
        decoded
            .box_vfs_files
            .get("assets/logo.bin")
            .map(Vec::as_slice),
        Some(binary_payload.as_slice())
    );
    assert!(decoded.box_vfs_dirs.contains(&"drafts".to_owned()));
    assert!(
        decoded
            .box_vfs_dirs
            .contains(&"archive/2026/empty".to_owned())
    );
    for forbidden in [
        ".env",
        "secrets.toml",
        "keys/private.pem",
        "id_ed25519",
        ".git/config",
        "target/debug/out",
        "escape_link.txt",
    ] {
        assert!(
            !decoded.box_vfs_files.contains_key(forbidden),
            "forbidden/secret/skipped entry `{forbidden}` leaked into export"
        );
    }

    // Seed destination with a stale file that ReplaceAll must clear.
    let dst_app = ChatApp::open(ChatConfig::new(dst_store.path()), Arc::clone(&backend)).await?;
    let dst_ws = WorkspaceService::for_store_dir(dst_store.path())?;
    dst_ws.write_file("sandbox", "stale_before_replace.txt", "stale")?;

    dst_app
        .import_state_bundle(&archive_bytes, StateImportPolicy::ReplaceAll)
        .await?;

    // Verify restored state via WorkspaceService (the native File Browser API).
    assert!(
        !dst_app.workdir().join("stale_before_replace.txt").exists(),
        "ReplaceAll must remove stale files in app-local flm_workspace"
    );
    assert_eq!(
        dst_ws.read_file("sandbox", "README.md", Some(4096))?.text,
        Some("# Project Alpha\n".to_owned())
    );
    assert_eq!(
        dst_ws
            .read_file("sandbox", "src/tools/analyze.py", Some(4096))?
            .text,
        Some("#!/usr/bin/env python3\nprint('ok')\n".to_owned())
    );
    assert_eq!(
        std::fs::read(dst_app.workdir().join("assets/logo.bin"))?,
        binary_payload
    );
    assert!(dst_app.workdir().join("drafts").is_dir());
    assert!(dst_app.workdir().join("archive/2026/empty").is_dir());
    // Legacy workspace_files mirror also remains populated.
    assert_eq!(
        std::fs::read(dst_store.path().join("workspace_files/assets/logo.bin"))?,
        binary_payload
    );

    // Live edit in app.workdir() MUST win over stale box_vfs / workspace_files on re-export.
    dst_ws.write_file("sandbox", "README.md", "# Project Alpha (Edited)\n")?;
    let reexported = dst_app
        .export_state_bundle(StateExportOptions::default())
        .await?;
    let redecoded = FlmStateExportBundle::from_flmstate_bytes(&reexported)?;
    assert_eq!(
        redecoded.box_vfs_files.get("README.md").map(Vec::as_slice),
        Some(b"# Project Alpha (Edited)\n".as_slice())
    );

    // MergeKeepNewer retains local-only files while importing archive entries.
    dst_ws.write_file("sandbox", "local_only.md", "keep me")?;
    dst_app
        .import_state_bundle(&archive_bytes, StateImportPolicy::MergeKeepNewer)
        .await?;
    assert_eq!(
        dst_ws
            .read_file("sandbox", "local_only.md", Some(4096))?
            .text,
        Some("keep me".to_owned())
    );

    // include_box_vfs_workspace = false exports empty workspace and MergeKeepNewer preserves local files.
    let no_ws_bytes = src_app
        .export_state_bundle(StateExportOptions {
            include_box_vfs_workspace: false,
            ..StateExportOptions::default()
        })
        .await?;
    let no_ws_decoded = FlmStateExportBundle::from_flmstate_bytes(&no_ws_bytes)?;
    assert!(no_ws_decoded.box_vfs_files.is_empty());
    assert_eq!(no_ws_decoded.box_vfs_dirs, Vec::<String>::new());
    dst_app
        .import_state_bundle(&no_ws_bytes, StateImportPolicy::MergeKeepNewer)
        .await?;
    assert!(dst_app.workdir().join("local_only.md").is_file());

    Ok(())
}

#[tokio::test]
async fn test_workspace_import_rejects_dir_traversal_symlink_and_preserves_external_workdir()
-> TestResult {
    let src_store = tempfile::tempdir()?;
    let dst_store = tempfile::tempdir()?;
    let ext_workdir = tempfile::tempdir()?;

    let backend: Arc<dyn flm_agent::InferenceBackend> = Arc::new(HeadlessNoopBackend::new());
    let src_app = ChatApp::open(ChatConfig::new(src_store.path()), Arc::clone(&backend)).await?;
    let src_ws = WorkspaceService::for_store_dir(src_store.path())?;
    src_ws.write_file("sandbox", "hello.txt", "hello")?;

    let mut bundle = src_app
        .build_state_export_bundle(&StateExportOptions::default())
        .await?;
    bundle.box_vfs_dirs.push("../escape_dir".to_owned());
    let traversal_bytes = bundle.to_flmstate_bytes()?;

    let dst_app = ChatApp::open(ChatConfig::new(dst_store.path()), Arc::clone(&backend)).await?;
    let err = dst_app
        .import_state_bundle(&traversal_bytes, StateImportPolicy::MergeKeepNewer)
        .await
        .expect_err("traversal in box_vfs_dirs must fail closed");
    assert!(matches!(err, ChatError::InvalidArgument { .. }));
    assert!(!dst_store.path().join("escape_dir").exists());

    // Symlink target inside destination workdir must fail closed without touching outside file.
    #[cfg(unix)]
    {
        let outside_dir = tempfile::tempdir()?;
        let victim = outside_dir.path().join("victim.txt");
        std::fs::write(&victim, b"UNTOUCHED")?;
        std::fs::create_dir_all(dst_app.workdir())?;
        std::os::unix::fs::symlink(&victim, dst_app.workdir().join("hello.txt"))?;
        let clean_bytes = src_app
            .export_state_bundle(StateExportOptions::default())
            .await?;
        let sym_err = dst_app
            .import_state_bundle(&clean_bytes, StateImportPolicy::MergeKeepNewer)
            .await
            .expect_err("symlink overwrite in workdir must fail closed");
        assert!(matches!(sym_err, ChatError::InvalidArgument { .. }));
        assert_eq!(std::fs::read(&victim)?, b"UNTOUCHED");
    }

    // External workdir outside store_dir must NOT be destructively wiped on ReplaceAll.
    let unrelated = ext_workdir.path().join("do_not_delete.txt");
    std::fs::write(&unrelated, b"IMPORTANT_USER_FILE")?;
    let ext_store = tempfile::tempdir()?;
    let ext_cfg = ChatConfig::new(ext_store.path()).with_workdir(ext_workdir.path().to_path_buf());
    let ext_app = ChatApp::open(ext_cfg, backend).await?;
    let clean_bytes = src_app
        .export_state_bundle(StateExportOptions::default())
        .await?;
    ext_app
        .import_state_bundle(&clean_bytes, StateImportPolicy::ReplaceAll)
        .await?;
    assert_eq!(std::fs::read(&unrelated)?, b"IMPORTANT_USER_FILE");
    assert_eq!(
        std::fs::read(ext_workdir.path().join("hello.txt"))?,
        b"hello"
    );

    Ok(())
}

#[tokio::test]
async fn test_cross_format_web_json_bundle_imports_into_native_chat_app_and_enforces_guards()
-> TestResult {
    let dst_store = tempfile::tempdir()?;
    let backend: Arc<dyn flm_agent::InferenceBackend> = Arc::new(HeadlessNoopBackend::new());
    let dst_app = ChatApp::open(ChatConfig::new(dst_store.path()), Arc::clone(&backend)).await?;
    let dst_ws = WorkspaceService::for_store_dir(dst_store.path())?;
    dst_ws.write_file("sandbox", "stale_before_web_import.txt", "old")?;

    let web_json = r##"{
  "format": "flmstate-web-v1",
  "format_version": 1,
  "exported_at_ms": 1765000000000,
  "options": {
    "trajectory_days": 14,
    "include_attachments": true,
    "include_workspace": true,
    "include_secrets": false
  },
  "config": {
    "toml_text": "[sampling]\ntemperature = 0.35\n",
    "mcp_json_text": "{\"mcpServers\": {}}"
  },
  "conversation_store": {
    "conversations": [
      {
        "id": "conv_from_web_01",
        "title": "Imported Web Session",
        "created_at": 1765000000,
        "updated_at": 1765000060,
        "active_branch": "main"
      }
    ],
    "trajectories": {
      "conv_from_web_01": [
        {
          "id": "msg_u1",
          "role": "User",
          "content": [{ "Text": "Build a recurring monitor" }],
          "created_at_secs": 1765000010
        },
        {
          "id": "msg_a1",
          "role": "Assistant",
          "content": [{ "Text": "Scheduled scripts/monitor.py every 5m." }],
          "created_at_secs": 1765000020,
          "model": "gemma-4-e4b"
        }
      ]
    }
  },
  "workspace_files": {
    "files": {
      "README.md": "# Exported From Browser\n",
      "scripts/monitor.py": "import json\nprint(json.dumps({'action': 'ok'}))\n",
      "site/index.html": "<!doctype html><h1>Web Studio</h1>\n"
    },
    "dirs": [
      "drafts",
      "reports/2026/empty"
    ]
  }
}"##;

    let decoded = FlmStateExportBundle::from_flmstate_bytes(web_json.as_bytes())?;
    assert!(
        (decoded.config.sampling.temperature.get() - 0.35).abs() < 1e-5,
        "expected temperature 0.35 from config.toml_text"
    );
    assert_eq!(decoded.conversations.len(), 1);
    assert_eq!(decoded.box_vfs_files.len(), 3);
    assert_eq!(
        decoded.box_vfs_dirs,
        vec!["drafts".to_owned(), "reports/2026/empty".to_owned()]
    );

    let summary = dst_app
        .import_state_bundle(web_json.as_bytes(), StateImportPolicy::ReplaceAll)
        .await?;
    assert_eq!(summary.conversations_imported, 1);
    assert!(
        !dst_app
            .workdir()
            .join("stale_before_web_import.txt")
            .exists()
    );
    assert_eq!(
        dst_ws
            .read_file("sandbox", "scripts/monitor.py", Some(4096))?
            .text,
        Some("import json\nprint(json.dumps({'action': 'ok'}))\n".to_owned())
    );
    assert_eq!(
        dst_ws
            .read_file("sandbox", "site/index.html", Some(4096))?
            .text,
        Some("<!doctype html><h1>Web Studio</h1>\n".to_owned())
    );
    assert!(dst_app.workdir().join("drafts").is_dir());
    assert!(dst_app.workdir().join("reports/2026/empty").is_dir());

    let tree = dst_app
        .get_conversation(&flm_chat::ConversationId::new("conv_from_web_01"))
        .await?;
    assert_eq!(tree.title, "Imported Web Session");
    assert_eq!(tree.nodes.len(), 2);

    // Path traversal in Web JSON archive must fail closed.
    let traversal_web_json = r#"{
      "format": "flmstate-web-v1",
      "workspace_files": {
        "files": { "../escape.py": "pwn" },
        "dirs": []
      }
    }"#;
    let trav_err = dst_app
        .import_state_bundle(
            traversal_web_json.as_bytes(),
            StateImportPolicy::MergeKeepNewer,
        )
        .await
        .expect_err("traversal path in flmstate-web-v1 must fail closed");
    assert!(matches!(trav_err, ChatError::InvalidArgument { .. }));
    assert!(!dst_store.path().join("escape.py").exists());

    // Unencrypted Web JSON bundle claiming include_secrets = true must fail closed.
    let secret_web_json = r#"{
      "format": "flmstate-web-v1",
      "options": { "include_secrets": true },
      "workspace_files": { "files": {}, "dirs": [] }
    }"#;
    let secret_err = FlmStateExportBundle::from_flmstate_bytes(secret_web_json.as_bytes())
        .expect_err("unencrypted include_secrets=true web bundle must fail closed");
    assert!(matches!(secret_err, ChatError::InvalidArgument { .. }));

    Ok(())
}
