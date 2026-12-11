// verification-level: V5
#![forbid(unsafe_code)]
//! Integration test for `L147.A.2`: typed `[policy]`, `[filesystem.allowlist]`, `[network]`, and
//! `[shell]` [`ConfigPatch`] mutations in `flm-config` without raw TOML regex splicing, plus
//! legacy synonym canonicalization (`file_read` -> `read_file`, `file_write` -> `write_file`,
//! `http_fetch` -> `web_fetch`) and comment preservation.
#![cfg(test)]

use std::{error::Error, sync::Arc};

use flm_config::{
    ConfigLayer, ConfigLoader, ConfigPatch, ConfigStore, Decision, FlmConfig, MemoryConfigStore,
};

const INITIAL_USER_TOML: &str = "\
# Preserved user header comment
[routing]
default = \"local\"

# Preserved policy section comment
[policy]
read_local = \"approve\"
";

#[test]
fn policy_and_sandbox_patches_round_trip_and_preserve_comments() -> Result<(), Box<dyn Error>> {
    let patches = vec![
        // 1. Patch class decision (`write_local = "approve"`)
        ConfigPatch::PolicyClassDecision {
            class_name: "write_local".to_owned(),
            decision: Decision::Approve,
        },
        // 2. Patch tool overrides using legacy aliases (`file_read`, `file_write`, `http_fetch`)
        // and verify they canonicalize to `read_file`, `write_file`, `web_fetch`.
        ConfigPatch::PolicyToolOverride {
            tool: "file_read".to_owned(),
            decision: Decision::Deny,
        },
        ConfigPatch::PolicyToolOverride {
            tool: "file_write".to_owned(),
            decision: Decision::AskUser,
        },
        ConfigPatch::PolicyToolOverride {
            tool: "http_fetch".to_owned(),
            decision: Decision::Approve,
        },
        // 3. Patch allowlist files & directories
        ConfigPatch::PolicyAllowlistFiles(vec![
            "/etc/hosts".to_owned(),
            "/tmp/notes.txt".to_owned(),
        ]),
        ConfigPatch::PolicyAllowlistDirectories(vec!["/workspace/project".to_owned()]),
        // 4. Patch sandbox LAN access and resource ceilings
        ConfigPatch::SandboxAllowLan(true),
        ConfigPatch::SandboxLimits {
            max_tool_memory_mb: 256,
            max_python_suspensions: 128,
            max_traversal_entries: 12_000,
        },
        // 5. Patch shell command patterns
        ConfigPatch::ShellCommandPatterns(vec!["git status*".to_owned(), "cargo test*".to_owned()]),
    ];

    let mut merged_cfg = FlmConfig::default();
    for patch in &patches {
        patch.apply_to(&mut merged_cfg)?;
    }

    let serialized =
        ConfigPatch::apply_patches_to_user_toml(Some(INITIAL_USER_TOML), &patches, &merged_cfg)?;

    assert!(
        serialized.contains("# Preserved user header comment"),
        "user header comment must be preserved by toml_edit patch: {serialized}"
    );
    assert!(
        serialized.contains("# Preserved policy section comment"),
        "policy section comment must be preserved by toml_edit patch: {serialized}"
    );

    let mem_store = Arc::new(MemoryConfigStore::new());
    mem_store.insert(ConfigLayer::User, &serialized)?;
    let store_trait: Arc<dyn ConfigStore> = mem_store;
    let loader = ConfigLoader::with_store(store_trait);
    let resolved = loader.load()?;
    let cfg = resolved.config;

    assert_eq!(cfg.policy.read_local, Decision::Approve);
    assert_eq!(cfg.policy.write_local, Decision::Approve);
    assert_eq!(
        cfg.policy.tool_overrides.get("read_file"),
        Some(&Decision::Deny)
    );
    assert_eq!(
        cfg.policy.tool_overrides.get("write_file"),
        Some(&Decision::AskUser)
    );
    assert_eq!(
        cfg.policy.tool_overrides.get("web_fetch"),
        Some(&Decision::Approve)
    );
    assert!(!cfg.policy.tool_overrides.contains_key("file_read"));
    assert!(!cfg.policy.tool_overrides.contains_key("file_write"));
    assert!(!cfg.policy.tool_overrides.contains_key("http_fetch"));
    assert_eq!(
        cfg.filesystem.allowlist.files,
        vec!["/etc/hosts".to_owned(), "/tmp/notes.txt".to_owned()]
    );
    assert_eq!(
        cfg.filesystem.allowlist.directories,
        vec!["/workspace/project".to_owned()]
    );
    assert!(cfg.network.allow_lan_access);
    assert_eq!(cfg.policy.max_tool_memory_mb, 256);
    assert_eq!(cfg.policy.max_python_suspensions, 128);
    assert_eq!(cfg.policy.max_traversal_entries, 12_000);
    assert_eq!(
        cfg.shell.command_patterns,
        vec!["git status*".to_owned(), "cargo test*".to_owned()]
    );

    // 6. Unknown permission class must return a descriptive error
    let mut bad_cfg = FlmConfig::default();
    let bad_patch = ConfigPatch::PolicyClassDecision {
        class_name: "unknown_class".to_owned(),
        decision: Decision::Approve,
    };
    let err = bad_patch
        .apply_to(&mut bad_cfg)
        .expect_err("unknown permission class must fail");
    assert!(
        err.to_string().contains("expected permission class in"),
        "unexpected error message: {err}"
    );

    Ok(())
}
