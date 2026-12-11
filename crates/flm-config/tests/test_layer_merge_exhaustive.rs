// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L84.A.1`: every section of a parsed `agent.toml` layer is merged into
//! the accumulated `FlmConfig` (with provenance), and the merged configuration survives the
//! `apply_patches` / `save_user_config` round trip unchanged.
#![cfg(test)]

use std::{fs, path::PathBuf};

use flm_config::{
    ConfigLayer, ConfigLoader, FlmConfig, LayerPaths, McpConfig, MemoryConfig,
    PolicySettingsConfig, ServerConfig, ToolsConfig, hooks::HookConfig, hub::HubConfig,
};

/// Every section of `FlmConfig` with at least one non-default leaf. `schema_version` keeps its
/// only defined value (`1`); its merge is asserted through provenance instead.
const FULL_AGENT_TOML: &str = r#"
schema_version = 1

[execution]
default_mode = "yolo"
confirm_yolo_activation = false
background_service_ram_limit_mb = 512
background_python_heap_limit_mb = 64

[backends.local]
enabled = false
default_model = "edge0-35b"
model_path = "/models/edge0-35b"
models_dir = "/models"
max_context = 32768

[[backends.remote]]
id = "gemini"
provider = "gemini"
endpoint = "https://generativelanguage.googleapis.com/v1beta"
api_key_ref = "env:GEMINI_API_KEY"
default_model = "gemini-3.8-flash"
models = ["gemini-3.8-flash"]
max_concurrent_runs = 2

[routing]
default = "gemini"
title_generation = "gemini"
long_context_threshold_tokens = 12000
on_local_unavailable = "queue"
allowed_models = ["edge0-8b", "gemini-3.8-flash"]

[scheduling]
quantum_tokens = 128
interactive_weight = 8
background_weight = 3
bulk_weight = 2
max_concurrent_runs = 4

[filesystem.allowlist]
files = ["/workspace/notes.md"]
directories = ["/workspace/src"]

[filesystem.denylist]
paths = ["/secret"]

[shell]
enabled_on_desktop = false
command_patterns = ["cargo *"]
deny_patterns = ["rm -rf *"]

[network]
allow_lan_access = true
allowed_domains = ["example.com"]
blocked_domains = ["blocked.example"]

[sandbox]
app_local_root = "/tmp/flm-sandbox"
allow_app_local_writes_in_standard = false
strict_ram_only_in_anonymous = false
allowed_origins = ["https://app.example"]

[storage]
store_dir = "/var/lib/flm"
encrypted = true
retention_days = 30
snapshot_interval_turns = 5

[server]
host = "0.0.0.0"
port = 9090
api_key = "env:FLM_API_KEY"
api_key_ref = "env:FLM_API_KEY"
require_auth = true
rate_limit_rpm = 120
rate_limit_burst = 20
default_max_tokens = 2048
max_tokens_cap = 8192
cors_origins = ["https://ui.example"]
enable_unix_socket = true
unix_socket_path = "/tmp/flm.sock"

[[server.tokens]]
name = "claude-code"
token = "env:FLM_TOKEN_CLAUDE"
rpm = 60
allow_mcp = false

[server.tools]
expose_web = true
search_endpoint = "https://search.ferrislm.invalid/v1/query#default"

[voice]
tts_response_mode = "always_enabled"
stt_inject_system_phonetic_tag = false
barge_in_interrupt_tts = false

[mcp]
enabled = false

[mcp.servers.filesystem]
id = "filesystem"
enabled = false
description = "workspace filesystem bridge"
transport = { type = "stdio", command = "npx", args = ["-y", "server-filesystem"], env = { NODE_ENV = "production" } }
tool_overrides = { read_file = false }

[tools]
allow_agent_config_edit = false
enabled_tools = { shell = false }

[policy]
pure = "ask_user"
read_local = "ask_user"
write_local = "deny"
network = "deny"
dangerous = "deny"
tool_overrides = { calculator = "approve" }
max_tool_memory_mb = 128
max_python_suspensions = 8
max_python_duration_secs = 20
max_python_recursion_depth = 64
max_traversal_entries = 100

[[hooks]]
event = "PreToolUse"
matcher = { tool = "shell" }
kind = { command = { command = "echo pre-tool" } }
timeout = "5s"
on_error = "Skip"

[session]
autoresume = "restore_view"
resume_max_age_secs = 3600
checkpoint_stride = 32
session_state_debounce_ms = 500
compress_after_days = 14
compression_mode = "aggressive"
retention_days = 90
max_retained_conversations = 200
artifact_cleanup_policy = "keep_all"
artifact_retention_days = 30
max_artifact_versions = 5
prune_unreferenced_attachments = false
preserve_bookmarked_conversations = false
maintenance_batch_size = 16
default_adapter = "lora-sql-v1"

[agent]
tool_timeout_secs = 45
max_turn_steps = 10
checkpoint_stride = 8
session_state_debounce_ms = 100
async_upgrade_threshold_ms = 1000
max_post_cancel_steps = 2

[sampling]
temperature = 0.2
top_p = 0.5
max_output_tokens = 512
seed = 42

[memory]
expert_cache_max_bytes = "2 GiB"
expert_cache_fraction = 0.5
kv_cache_max_bytes = "512 MiB"
host_reserve_bytes = "1 GiB"
io_staging_bytes = "64 MiB"
sessions = 2

[hub]
token_ref = "env:HF_TOKEN"
endpoint = "https://hf-mirror.example"
max_parallel_files = 8

[ext]
"ui.theme_mode" = "dark"
"#;

/// The `[[hooks]]` block of [`FULL_AGENT_TOML`], byte for byte (asserted by the test that
/// removes it).
const HOOKS_TOML: &str = r#"[[hooks]]
event = "PreToolUse"
matcher = { tool = "shell" }
kind = { command = { command = "echo pre-tool" } }
timeout = "5s"
on_error = "Skip"
"#;

/// Header of the hooks array of tables as `FlmConfig::to_toml` renders it.
const HOOKS_HEADER: &str = "[[hooks]]";

/// User layer without any setting (the persisted-file round trips start from it).
const EMPTY_USER_TOML: &str = "";

/// Table headers that must survive in the persisted user file after a round trip; one per
/// section that the pre-`L84.A.1` merge dropped or that consists only of sub-tables.
const PERSISTED_TABLE_HEADERS: &[&str] = &[
    "[filesystem.allowlist]",
    "[filesystem.denylist]",
    "[server]",
    "[[server.tokens]]",
    "[mcp.servers.filesystem]",
    "[policy]",
    HOOKS_HEADER,
    "[memory]",
    "[hub]",
];

/// System layer for the leaf-precedence test: sets two `[server]` leaves and one hook.
const SYSTEM_PARTIAL_TOML: &str = r#"
[server]
host = "0.0.0.0"
port = 9090

[policy]
network = "deny"
max_traversal_entries = 250

[[hooks]]
event = "SessionStart"
kind = { builtin = { name = "banner" } }
"#;

/// User layer for the leaf-precedence test: overrides only `server.port`, `policy.network`
/// and adds a second hook; every other leaf must keep the system value.
const USER_PARTIAL_TOML: &str = r#"
[server]
port = 7777

[policy]
network = "approve"

[[hooks]]
event = "PreToolUse"
kind = { command = { command = "echo pre-tool" } }
"#;

/// Provenance keys that only an exhaustive merge records for the user layer.
const USER_LAYER_PROVENANCE_KEYS: &[&str] = &[
    "schema_version",
    "execution.background_service_ram_limit_mb",
    "execution.background_python_heap_limit_mb",
    "backends.local.default_model",
    "scheduling.max_concurrent_runs",
    "server.host",
    "server.port",
    "server.tokens",
    "policy.write_local",
    "policy.tool_overrides.calculator",
    "policy.max_tool_memory_mb",
    "hooks",
    "mcp.enabled",
    "mcp.servers.filesystem",
    "memory.sessions",
    "memory.expert_cache_max_bytes",
    "hub.token_ref",
    "hub.endpoint",
    "hub.max_parallel_files",
];

/// Temporary layer files plus a workspace directory that contains no discoverable config.
struct LayerFixture {
    _temp: tempfile::TempDir,
    system: PathBuf,
    user: PathBuf,
    workdir: PathBuf,
}

impl LayerFixture {
    fn new(system_toml: Option<&str>, user_toml: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let temp = tempfile::tempdir()?;
        let system = temp.path().join("system_agent.toml");
        let user = temp.path().join("user_agent.toml");
        let workdir = temp.path().join("empty-workspace");
        fs::create_dir_all(&workdir)?;
        if let Some(text) = system_toml {
            fs::write(&system, text)?;
        }
        fs::write(&user, user_toml)?;
        Ok(Self {
            _temp: temp,
            system,
            user,
            workdir,
        })
    }

    fn loader(&self, with_system: bool) -> ConfigLoader {
        ConfigLoader::from_layer_paths(LayerPaths {
            system: with_system.then(|| self.system.clone()),
            user: Some(self.user.clone()),
            workspace: None,
        })
        .with_env_prefix(None)
        .with_workdir(self.workdir.clone())
    }
}

/// Guards the fixture itself: every section must differ from the built-in default, otherwise
/// the equality assertions below could pass for a section that was never merged.
fn assert_every_section_is_non_default(expected: &FlmConfig) {
    let defaults = FlmConfig::default();
    assert_ne!(expected.execution, defaults.execution);
    assert_ne!(expected.backends, defaults.backends);
    assert_ne!(expected.routing, defaults.routing);
    assert_ne!(expected.scheduling, defaults.scheduling);
    assert_ne!(expected.filesystem, defaults.filesystem);
    assert_ne!(expected.shell, defaults.shell);
    assert_ne!(expected.network, defaults.network);
    assert_ne!(expected.sandbox, defaults.sandbox);
    assert_ne!(expected.storage, defaults.storage);
    assert_ne!(expected.server, ServerConfig::default());
    assert_ne!(expected.voice, defaults.voice);
    assert_ne!(expected.mcp, McpConfig::default());
    assert_ne!(expected.tools, ToolsConfig::default());
    assert_ne!(expected.policy, PolicySettingsConfig::default());
    assert_ne!(expected.hooks, Vec::<HookConfig>::new());
    assert_ne!(expected.session, defaults.session);
    assert_ne!(expected.agent, defaults.agent);
    assert_ne!(expected.sampling, defaults.sampling);
    assert_ne!(expected.memory, MemoryConfig::default());
    assert_ne!(expected.hub, HubConfig::default());
    assert_ne!(expected.ext, defaults.ext);
}

#[test]
fn test_user_layer_merges_every_section_with_provenance() -> Result<(), Box<dyn std::error::Error>>
{
    let expected = FlmConfig::from_toml(FULL_AGENT_TOML)?;
    assert_every_section_is_non_default(&expected);

    let fixture = LayerFixture::new(None, FULL_AGENT_TOML)?;
    let resolved = fixture.loader(false).load()?;

    assert_eq!(
        resolved.config, expected,
        "defaults + one full user layer must equal the directly parsed document"
    );
    for key in USER_LAYER_PROVENANCE_KEYS {
        assert_eq!(
            resolved.provenance.layer_for(key),
            ConfigLayer::User,
            "provenance of `{key}` must point at the user layer"
        );
    }
    Ok(())
}

#[test]
fn test_higher_layer_overrides_only_the_leaves_it_sets() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = LayerFixture::new(Some(SYSTEM_PARTIAL_TOML), USER_PARTIAL_TOML)?;
    let resolved = fixture.loader(true).load()?;
    let config = &resolved.config;

    assert_eq!(config.server.host.as_deref(), Some("0.0.0.0"));
    assert_eq!(config.server.port, Some(7777));
    assert_eq!(
        resolved.provenance.layer_for("server.host"),
        ConfigLayer::System
    );
    assert_eq!(
        resolved.provenance.layer_for("server.port"),
        ConfigLayer::User
    );

    assert_eq!(config.policy.network, flm_config::Decision::Approve);
    assert_eq!(config.policy.max_traversal_entries, 250);
    assert_eq!(
        resolved
            .provenance
            .layer_for("policy.max_traversal_entries"),
        ConfigLayer::System
    );
    assert_eq!(
        resolved.provenance.layer_for("policy.network"),
        ConfigLayer::User
    );

    let hook_events: Vec<_> = config.hooks.iter().map(|hook| hook.event).collect();
    assert_eq!(
        hook_events,
        vec![
            flm_config::hooks::HookEventName::SessionStart,
            flm_config::hooks::HookEventName::PreToolUse
        ],
        "hooks from lower and higher layers must both be present"
    );
    assert_eq!(resolved.provenance.layer_for("hooks"), ConfigLayer::User);
    Ok(())
}

/// `save_user_config` writes the canonical dump of the whole configuration; the exhaustive
/// merge must read every section back unchanged.
#[test]
fn test_full_config_round_trips_through_save_user_config() -> Result<(), Box<dyn std::error::Error>>
{
    let expected = FlmConfig::from_toml(FULL_AGENT_TOML)?;
    let fixture = LayerFixture::new(None, EMPTY_USER_TOML)?;
    let loader = fixture.loader(false);
    assert_ne!(
        loader.load()?.config,
        expected,
        "fixture must start unconfigured"
    );

    let persisted_path = loader.save_user_config(&expected)?;
    assert_eq!(PathBuf::from(&persisted_path), fixture.user);
    let persisted = fs::read_to_string(&fixture.user)?;
    for table in PERSISTED_TABLE_HEADERS {
        assert!(
            persisted.contains(table),
            "saved user file must contain `{table}`, got:\n{persisted}"
        );
    }
    let reloaded = loader.load()?;
    assert_eq!(reloaded.config, expected, "reload after save_user_config");
    Ok(())
}

/// A no-op `apply_patches` must leave the effective configuration unchanged and keep every
/// table of the user file. `[[hooks]]` is removed from the fixture here because, together with
/// `[policy]` and `[server]`, it triggers `patch.rs::prune_legacy_full_dump_defaults`, whose
/// sub-table comparison is defective (see the ignored test below).
#[test]
fn test_apply_patches_no_op_round_trips_every_section_without_hooks()
-> Result<(), Box<dyn std::error::Error>> {
    assert!(
        FULL_AGENT_TOML.contains(HOOKS_TOML),
        "fixture drift: HOOKS_TOML must be the literal hooks block of FULL_AGENT_TOML"
    );
    let user_toml = FULL_AGENT_TOML.replace(HOOKS_TOML, "");
    let expected = FlmConfig::from_toml(&user_toml)?;
    assert_eq!(expected.hooks.len(), 0);
    let fixture = LayerFixture::new(None, &user_toml)?;
    let loader = fixture.loader(false);

    let snapshot = loader.apply_patches(&[])?;
    assert_eq!(
        snapshot.config, expected,
        "a no-op patch must not change the effective configuration"
    );
    let persisted = fs::read_to_string(&fixture.user)?;
    for table in PERSISTED_TABLE_HEADERS
        .iter()
        .filter(|t| **t != HOOKS_HEADER)
    {
        assert!(
            persisted.contains(table),
            "user file must keep `{table}` after a no-op patch, got:\n{persisted}"
        );
    }
    assert_eq!(loader.load()?.config, expected, "reload after no-op patch");
    Ok(())
}

/// The full fixture (including `[[hooks]]`) round-trips through a no-op `apply_patches`
/// with every section and sub-table preserved.
#[test]
fn test_apply_patches_no_op_round_trips_full_fixture_including_hooks()
-> Result<(), Box<dyn std::error::Error>> {
    let expected = FlmConfig::from_toml(FULL_AGENT_TOML)?;
    let fixture = LayerFixture::new(None, FULL_AGENT_TOML)?;
    let loader = fixture.loader(false);

    let snapshot = loader.apply_patches(&[])?;
    assert_eq!(
        snapshot.config, expected,
        "a no-op patch must not change the effective configuration"
    );
    let persisted = fs::read_to_string(&fixture.user)?;
    for table in PERSISTED_TABLE_HEADERS {
        assert!(
            persisted.contains(table),
            "user file must keep `{table}` after a no-op patch, got:\n{persisted}"
        );
    }
    Ok(())
}
