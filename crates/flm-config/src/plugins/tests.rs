use std::{fs, path::Path};

use super::{
    CLAUDE_PLUGIN_MANIFEST_DIR, CODE_ABSOLUTE_PATH, CODE_ASSET_INVALID_JSON,
    CODE_EMPTY_DESCRIPTION, CODE_INVALID_NAME, CODE_INVALID_VERSION, CODE_MANIFEST_MISSING,
    CODE_PATH_TRAVERSAL, FLM_PLUGIN_MANIFEST_DIR, MarketplacePluginSource, MarketplaceRemoteKind,
    PLUGIN_MANIFEST_FILENAME, PluginError, PluginRegistryStore, SKILL_MANIFEST_FILENAME,
    parse_marketplace_manifest, validate_plugin_dir,
};

fn write_text(path: &Path, body: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    fs::write(path, body).expect("write fixture file");
}

fn create_valid_plugin(root: &Path, manifest_dir: &str, name: &str) {
    let manifest_json = format!(
        r#"{{
            "name": "{name}",
            "version": "1.2.3",
            "description": "Test plugin {name}",
            "author": {{ "name": "ferrisLM Team", "email": "dev@example.com" }},
            "keywords": ["audit", "tools"]
        }}"#
    );
    write_text(
        &root.join(manifest_dir).join(PLUGIN_MANIFEST_FILENAME),
        &manifest_json,
    );
    write_text(
        &root
            .join("skills")
            .join("code-review")
            .join(SKILL_MANIFEST_FILENAME),
        r"---
name: code-review
description: Review diffs
---
Check edge cases.",
    );
    write_text(
        &root.join("commands").join("ship.md"),
        r"---
description: Ship release
---
Run checks.",
    );
    write_text(
        &root.join("agents").join("auditor.md"),
        r"---
description: Security auditor
---
Audit everything.",
    );
    write_text(
        &root.join("hooks").join("hooks.json"),
        r#"{ "hooks": { "PreToolUse": [] } }"#,
    );
    write_text(
        &root.join(".mcp.json"),
        r#"{ "mcpServers": { "demo": { "command": "demo-mcp" } } }"#,
    );
}

#[test]
fn validate_claude_and_flm_manifests_count_assets_and_json() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let claude_root = tmp.path().join("claude-plug");
    create_valid_plugin(&claude_root, CLAUDE_PLUGIN_MANIFEST_DIR, "claude-helper");

    let claude_report = validate_plugin_dir(&claude_root);
    assert!(claude_report.valid, "issues: {:?}", claude_report.issues);
    assert_eq!(claude_report.plugin_name.as_deref(), Some("claude-helper"));
    assert_eq!(claude_report.discovered_skills, 1);
    assert_eq!(claude_report.discovered_commands, 1);
    assert_eq!(claude_report.discovered_agents, 1);
    assert!(claude_report.has_hooks);
    assert!(claude_report.has_mcp);
    assert_eq!(claude_report.issues.len(), 0);

    let flm_root = tmp.path().join("flm-plug");
    create_valid_plugin(&flm_root, FLM_PLUGIN_MANIFEST_DIR, "flm-native");
    let flm_report = validate_plugin_dir(&flm_root);
    assert!(flm_report.valid, "issues: {:?}", flm_report.issues);
    assert_eq!(flm_report.plugin_name.as_deref(), Some("flm-native"));
    assert_eq!(flm_report.discovered_skills, 1);
    assert_eq!(flm_report.discovered_commands, 1);
    assert_eq!(flm_report.discovered_agents, 1);
    assert!(flm_report.has_hooks);
    assert!(flm_report.has_mcp);
}

#[test]
fn validate_rejects_path_traversal_and_absolute_escapes() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let bad_root = tmp.path().join("evil-plugin");
    let manifest_json = r#"{
        "name": "evil-plugin",
        "version": "1.0.0",
        "description": "Attempts path escapes",
        "skills": ["../escape-skills"],
        "commands": ["nested/../../escape-cmd"],
        "agents": ["/etc/passwd"],
        "hooks": "..\\win-escape\\hooks.json",
        "mcpServers": "/tmp/evil-mcp.json"
    }"#;
    write_text(
        &bad_root
            .join(CLAUDE_PLUGIN_MANIFEST_DIR)
            .join(PLUGIN_MANIFEST_FILENAME),
        manifest_json,
    );

    let report = validate_plugin_dir(&bad_root);
    assert!(!report.valid);
    let codes: Vec<&str> = report.issues.iter().map(|i| i.code.as_str()).collect();
    assert!(
        codes.contains(&CODE_PATH_TRAVERSAL),
        "expected path traversal error, got: {codes:?}"
    );
    assert!(
        codes.contains(&CODE_ABSOLUTE_PATH),
        "expected absolute path error, got: {codes:?}"
    );
    assert_eq!(
        codes.iter().filter(|&&c| c == CODE_PATH_TRAVERSAL).count(),
        3
    );
    assert_eq!(
        codes.iter().filter(|&&c| c == CODE_ABSOLUTE_PATH).count(),
        2
    );
}

#[test]
fn validate_rejects_invalid_metadata_and_malformed_json_assets() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let missing_report = validate_plugin_dir(tmp.path());
    assert!(!missing_report.valid);
    assert!(
        missing_report
            .issues
            .iter()
            .any(|i| i.code == CODE_MANIFEST_MISSING)
    );

    let bad_root = tmp.path().join("bad-meta");
    write_text(
        &bad_root
            .join(FLM_PLUGIN_MANIFEST_DIR)
            .join(PLUGIN_MANIFEST_FILENAME),
        r#"{
            "name": "Bad_Name",
            "version": "not-semver",
            "description": ""
        }"#,
    );
    write_text(&bad_root.join("hooks").join("hooks.json"), "{ invalid json");
    write_text(&bad_root.join(".mcp.json"), "[1, 2, 3]");

    let report = validate_plugin_dir(&bad_root);
    assert!(!report.valid);
    let codes: Vec<&str> = report.issues.iter().map(|i| i.code.as_str()).collect();
    assert!(codes.contains(&CODE_INVALID_NAME));
    assert!(codes.contains(&CODE_INVALID_VERSION));
    assert!(codes.contains(&CODE_EMPTY_DESCRIPTION));
    assert_eq!(
        codes
            .iter()
            .filter(|&&c| c == CODE_ASSET_INVALID_JSON)
            .count(),
        2
    );
    assert!(!report.has_hooks);
    assert!(!report.has_mcp);
}

#[test]
fn registry_local_install_toggle_collect_and_remove_lifecycle() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let store_dir = tmp.path().join("store");
    let src_dir = tmp.path().join("src-plugin");
    create_valid_plugin(&src_dir, CLAUDE_PLUGIN_MANIFEST_DIR, "review-kit");

    let mut store = PluginRegistryStore::load(&store_dir).expect("load empty store");
    assert_eq!(store.list().len(), 0);

    let invalid_dir = tmp.path().join("empty-invalid");
    fs::create_dir_all(&invalid_dir).expect("mkdir invalid");
    let err = store
        .install_local(&invalid_dir)
        .expect_err("invalid plugin must be rejected");
    assert!(matches!(err, PluginError::ValidationFailed(_, _)));
    assert_eq!(store.list().len(), 0);

    let installed = store.install_local(&src_dir).expect("install valid plugin");
    assert_eq!(installed.id, "review-kit");
    assert!(installed.enabled);
    assert_eq!(installed.sha256_digest.len(), 64);
    assert!(
        installed
            .sha256_digest
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    );
    assert!(installed.install_dir.is_dir());

    let reloaded = PluginRegistryStore::load(&store_dir).expect("reload persisted registry");
    assert_eq!(reloaded.list().len(), 1);
    assert_eq!(reloaded.list()[0].sha256_digest, installed.sha256_digest);

    let bundle = reloaded.collect_enabled_assets();
    assert_eq!(bundle.skill_dirs.len(), 1);
    assert_eq!(bundle.command_files.len(), 1);
    assert_eq!(bundle.agent_files.len(), 1);
    assert_eq!(bundle.hook_files.len(), 1);
    assert_eq!(bundle.mcp_files.len(), 1);

    assert!(
        store
            .set_enabled("review-kit", false)
            .expect("disable plugin")
    );
    assert!(
        !store
            .set_enabled("missing-plugin", true)
            .expect("missing toggle returns false")
    );
    let disabled_bundle = PluginRegistryStore::load(&store_dir)
        .expect("reload disabled")
        .collect_enabled_assets();
    assert_eq!(disabled_bundle.skill_dirs.len(), 0);
    assert_eq!(disabled_bundle.command_files.len(), 0);
    assert_eq!(disabled_bundle.agent_files.len(), 0);
    assert_eq!(disabled_bundle.hook_files.len(), 0);
    assert_eq!(disabled_bundle.mcp_files.len(), 0);

    assert!(
        store
            .set_enabled("review-kit", true)
            .expect("re-enable plugin")
    );
    assert_eq!(store.collect_enabled_assets().skill_dirs.len(), 1);

    assert!(store.remove("review-kit").expect("remove plugin"));
    assert!(
        !store
            .remove("review-kit")
            .expect("second remove returns false")
    );
    assert!(!installed.install_dir.exists());
    assert_eq!(
        PluginRegistryStore::load(&store_dir)
            .expect("reload empty after remove")
            .list()
            .len(),
        0
    );
}

#[test]
fn install_git_rejects_option_injection_and_ext_protocol() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut store = PluginRegistryStore::load(tmp.path()).expect("load store");

    let dash_err = store
        .install_git("--upload-pack=sh -c id", None)
        .expect_err("leading dash URL must fail");
    assert!(matches!(dash_err, PluginError::InvalidGitInput(_, _)));

    let ext_err = store
        .install_git("ext::sh -c id", None)
        .expect_err("ext:: protocol must fail");
    assert!(matches!(ext_err, PluginError::InvalidGitInput(_, _)));

    let rev_err = store
        .install_git("https://example.com/plugin.git", Some("--evil"))
        .expect_err("leading dash rev must fail");
    assert!(matches!(rev_err, PluginError::InvalidGitInput(_, _)));

    for ssrf_url in [
        "https://169.254.169.254?foo",
        "https://127.0.0.1#bar",
        "http://example.com/cleartext.git",
        concat!("file:", "///etc/passwd"),
        "git@-oProxyCommand=id:repo",
    ] {
        let err = store
            .install_git(ssrf_url, None)
            .expect_err("unsafe or SSRF git URL must fail");
        assert!(matches!(err, PluginError::InvalidGitInput(_, _)));
    }
}

#[test]
fn parse_claude_marketplace_manifest_supports_relative_and_remote_sources() {
    let raw = r#"{
        "name": "ferris-tools",
        "owner": {
            "name": "DevTools Team",
            "email": "devtools@example.com"
        },
        "plugins": [
            {
                "name": "local-lint",
                "source": "./plugins/local-lint",
                "description": "Local plugin entry",
                "version": "0.4.0"
            },
            {
                "name": "gh-audit",
                "source": {
                    "source": "github",
                    "repo": "example-org/gh-audit",
                    "ref": "v2.0.0"
                },
                "description": "GitHub remote plugin"
            },
            {
                "name": "git-sub",
                "source": {
                    "source": "git-subdir",
                    "url": "https://git.example.com/monorepo.git",
                    "path": "plugins/sec"
                }
            }
        ]
    }"#;

    let manifest = parse_marketplace_manifest(raw).expect("parse marketplace.json");
    assert_eq!(manifest.name, "ferris-tools");
    assert_eq!(manifest.owner.name, "DevTools Team");
    assert_eq!(
        manifest.owner.email.as_deref(),
        Some("devtools@example.com")
    );
    assert_eq!(manifest.plugins.len(), 3);
    assert_eq!(
        manifest.plugins[0].source,
        MarketplacePluginSource::RelativePath("./plugins/local-lint".to_owned())
    );
    assert_eq!(
        manifest.plugins[1].source,
        MarketplacePluginSource::Structured {
            source: MarketplaceRemoteKind::Github,
            repo: Some("example-org/gh-audit".to_owned()),
            url: None,
            path: None,
            git_ref: Some("v2.0.0".to_owned()),
        }
    );
    assert_eq!(
        manifest.plugins[2].source,
        MarketplacePluginSource::Structured {
            source: MarketplaceRemoteKind::GitSubdir,
            repo: None,
            url: Some("https://git.example.com/monorepo.git".to_owned()),
            path: Some("plugins/sec".to_owned()),
            git_ref: None,
        }
    );
}
