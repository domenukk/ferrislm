// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end integration tests for `L138.H.1`: first-class personal-assistant CLI subcommands
//! (`flm memory`, `flm node`, `flm heartbeat` / `flm tasks heartbeat`, `flm channels`).
#![cfg(test)]

use std::process::Command;

use flm_agent::delivery_guard::{AsyncExecutionContext, DEFAULT_EXECUTION_CONTEXT_RUN_ID};
use flm_cli::cmd::{
    ChannelsCliArgs, ChannelsCommandReport, ChannelsSubcommand, DEFAULT_HEARTBEAT_TICK_HOUR_UTC,
    DEFAULT_HEARTBEAT_TICK_MINUTE_UTC, DEFAULT_MEMORY_SEARCH_CLI_LIMIT, HeartbeatCliArgs,
    HeartbeatCommandReport, HeartbeatStageAction, HeartbeatSubcommand, MemoryCliArgs,
    MemoryCommandReport, MemorySubcommand, NodeCliArgs, NodeCommandReport, NodeSubcommand,
    TasksSubcommand, execute_channels_command, execute_heartbeat_command, execute_memory_command,
    execute_node_command, execute_tasks_command_with_store,
};
use flm_config::FlmConfig;

#[test]
fn test_l138_flm_memory_put_get_search_persona_list_delete_roundtrip() {
    let temp = tempfile::tempdir().expect("tempdir");
    let workdir = temp.path();

    // 1. Put first topic with YAML frontmatter metadata
    let put_args = MemoryCliArgs {
        workdir: Some(workdir.to_path_buf()),
        global: false,
        command: Some(MemorySubcommand::Put {
            key: "coding_style".to_owned(),
            value: "Always enforce strict clippy lints, strong newtypes, and zero unwrap in library code."
                .to_owned(),
            description: Some("Rust coding style rules".to_owned()),
            tags: vec!["rust".to_owned(), "lints".to_owned()],
        }),
    };
    let put_report = execute_memory_command(&put_args, workdir).expect("memory put coding_style");
    assert_eq!(put_report.action, "put");
    assert_eq!(put_report.key.as_deref(), Some("coding_style"));
    let md_path = put_report.topic_path.expect("topic_path");
    assert!(
        md_path.is_file(),
        "expected .flm/memory/coding_style.md on disk"
    );
    let raw_md = std::fs::read_to_string(&md_path).expect("read coding_style.md");
    assert!(
        raw_md.starts_with("---\n"),
        "expected YAML frontmatter in {raw_md}"
    );
    assert!(raw_md.contains("description: Rust coding style rules"));

    // Put a second distractor topic so hybrid BM25 + RRF ranks multiple documents
    let put_other = MemoryCliArgs {
        workdir: Some(workdir.to_path_buf()),
        global: false,
        command: Some(MemorySubcommand::Put {
            key: "grocery_list".to_owned(),
            value: "Buy espresso beans, oat milk, and sourdough bread.".to_owned(),
            description: Some("Weekly kitchen shopping".to_owned()),
            tags: vec!["personal".to_owned()],
        }),
    };
    let other_report =
        execute_memory_command(&put_other, workdir).expect("memory put grocery_list");
    assert_eq!(other_report.topics.len(), 2);

    // 2. Get coding_style
    let get_args = MemoryCliArgs {
        workdir: Some(workdir.to_path_buf()),
        global: false,
        command: Some(MemorySubcommand::Get {
            key: "coding_style".to_owned(),
        }),
    };
    let get_report = execute_memory_command(&get_args, workdir).expect("memory get coding_style");
    assert_eq!(
        get_report.value.as_deref(),
        Some(
            "Always enforce strict clippy lints, strong newtypes, and zero unwrap in library code."
        )
    );
    let fm = get_report.frontmatter.expect("frontmatter");
    assert_eq!(fm.description, "Rust coding style rules");
    assert_eq!(fm.tags, vec!["rust".to_owned(), "lints".to_owned()]);

    // 3. Search using hybrid BM25 + dense embedding RRF_{k=60}
    let search_args = MemoryCliArgs {
        workdir: Some(workdir.to_path_buf()),
        global: false,
        command: Some(MemorySubcommand::Search {
            query: "strict clippy newtypes".to_owned(),
            limit: DEFAULT_MEMORY_SEARCH_CLI_LIMIT,
        }),
    };
    let search_report = execute_memory_command(&search_args, workdir).expect("memory search");
    assert!(
        !search_report.search_hits.is_empty(),
        "expected hybrid search hits"
    );
    let top_hit = &search_report.search_hits[0];
    assert_eq!(top_hit.key, "coding_style");
    assert!(top_hit.rrf_score > 0.0, "expected positive RRF score");
    assert!(top_hit.bm25_score > 0.0, "expected positive BM25 score");
    assert!(
        top_hit.cosine_score.is_some(),
        "expected dense cosine score from embedding provider"
    );

    // 4. Persona read/write with sanitization of NUL / delimiter characters
    let persona_set_args = MemoryCliArgs {
        workdir: Some(workdir.to_path_buf()),
        global: false,
        command: Some(MemorySubcommand::Persona {
            file: "soul".to_owned(),
            set: Some("You are Ferris, a concise systems assistant.\0".to_owned()),
        }),
    };
    let persona_report = execute_memory_command(&persona_set_args, workdir).expect("persona set");
    assert_eq!(
        persona_report.persona_content.as_deref(),
        Some("You are Ferris, a concise systems assistant.")
    );
    assert!(persona_report.soul_md_present);

    // 5. List topics & persona presence
    let list_args = MemoryCliArgs {
        workdir: Some(workdir.to_path_buf()),
        global: false,
        command: Some(MemorySubcommand::List),
    };
    let list_report = execute_memory_command(&list_args, workdir).expect("memory list");
    assert_eq!(list_report.topics.len(), 2);
    assert!(list_report.soul_md_present);
    assert!(!list_report.user_md_present);

    // 6. Delete coding_style and verify removal from disk and subsequent list
    let del_args = MemoryCliArgs {
        workdir: Some(workdir.to_path_buf()),
        global: false,
        command: Some(MemorySubcommand::Delete {
            key: "coding_style".to_owned(),
        }),
    };
    let del_report = execute_memory_command(&del_args, workdir).expect("memory delete");
    assert!(del_report.deleted);
    assert!(
        !md_path.exists(),
        "expected coding_style.md removed from disk"
    );
    let list_after = execute_memory_command(&list_args, workdir).expect("memory list after delete");
    assert_eq!(list_after.topics.len(), 1);
    assert_eq!(list_after.topics[0].slug, "grocery_list");
}

#[test]
fn test_l138_flm_node_uri_pair_list_remove_roundtrip() {
    let temp = tempfile::tempdir().expect("tempdir");
    let workdir = temp.path();

    // 1. Generate compact flm-node://pair?... URI
    let uri_args = NodeCliArgs {
        workdir: Some(workdir.to_path_buf()),
        command: Some(NodeSubcommand::Uri {
            endpoint: "http://127.0.0.1:18080/mcp".to_owned(),
            token: "secret_pixel9_tok".to_owned(),
            name: "pixel9".to_owned(),
            fingerprint: Some(
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_owned(),
            ),
        }),
    };
    let uri_report = execute_node_command(&uri_args, workdir).expect("node uri");
    let uri = uri_report.generated_uri.expect("generated_uri");
    assert!(uri.starts_with("flm-node://pair?"), "unexpected URI: {uri}");

    // 2. Pair the generated URI and persist to <workdir>/mcp.json
    let pair_args = NodeCliArgs {
        workdir: Some(workdir.to_path_buf()),
        command: Some(NodeSubcommand::Pair { uri }),
    };
    let pair_report = execute_node_command(&pair_args, workdir).expect("node pair");
    assert_eq!(pair_report.nodes.len(), 1);
    let paired = pair_report.paired_node.expect("paired_node");
    assert_eq!(paired.node_slug, "pixel9");
    assert_eq!(paired.server_id, "node_pixel9");
    assert_eq!(paired.endpoint, "http://127.0.0.1:18080/mcp");
    assert!(
        pair_report.mcp_json_path.is_file(),
        "expected mcp.json persisted on disk"
    );

    // 3. List paired nodes in a fresh invocation reading mcp.json from disk
    let list_args = NodeCliArgs {
        workdir: Some(workdir.to_path_buf()),
        command: Some(NodeSubcommand::List),
    };
    let list_report = execute_node_command(&list_args, workdir).expect("node list");
    assert_eq!(list_report.nodes.len(), 1);
    assert_eq!(list_report.nodes[0].node_slug, "pixel9");

    // 4. Remove paired node and verify mcp.json no longer has it
    let rm_args = NodeCliArgs {
        workdir: Some(workdir.to_path_buf()),
        command: Some(NodeSubcommand::Remove {
            slug_or_id: "pixel9".to_owned(),
        }),
    };
    let rm_report = execute_node_command(&rm_args, workdir).expect("node remove");
    assert_eq!(rm_report.nodes.len(), 0);
    assert_eq!(rm_report.removed_node_id.as_deref(), Some("pixel9"));
}

#[tokio::test]
async fn test_l138_flm_heartbeat_status_tick_and_tasks_heartbeat_alias() {
    let temp = tempfile::tempdir().expect("tempdir");
    let workdir = temp.path();
    let flm_dir = workdir.join(".flm");
    std::fs::create_dir_all(&flm_dir).expect("create .flm");

    std::fs::write(
        flm_dir.join("agent.toml"),
        r#"[heartbeat]
enabled = true
interval_secs = 900
quiet_hours_utc = [22, 7]
target_conversation_id = "assistant_inbox"
"#,
    )
    .expect("write agent.toml");

    std::fs::write(
        flm_dir.join("HEARTBEAT.md"),
        "# Proactive Check-in\n- Verify CI status\n",
    )
    .expect("write HEARTBEAT.md");

    std::fs::write(
        flm_dir.join("heartbeat.py"),
        r#"{"action": "wake", "reason": "CI pipeline failed on main"}"#,
    )
    .expect("write heartbeat.py");

    // 1. `flm heartbeat status`
    let status_args = HeartbeatCliArgs {
        workdir: Some(workdir.to_path_buf()),
        command: Some(HeartbeatSubcommand::Status),
    };
    let status_report = execute_heartbeat_command(&status_args, workdir).expect("heartbeat status");
    assert_eq!(status_report.action, "status");
    assert!(status_report.config.enabled);
    assert_eq!(status_report.config.interval_secs, 900);
    assert_eq!(status_report.config.quiet_hours_utc, Some((22, 7)));
    assert!(status_report.checklist_exists);
    assert!(status_report.gatekeeper_exists);

    // 2. `flm heartbeat tick` during active hours (12:00 UTC) -> Wake escalation
    let tick_wake_args = HeartbeatCliArgs {
        workdir: Some(workdir.to_path_buf()),
        command: Some(HeartbeatSubcommand::Tick {
            hour_utc: DEFAULT_HEARTBEAT_TICK_HOUR_UTC,
            minute_utc: DEFAULT_HEARTBEAT_TICK_MINUTE_UTC,
        }),
    };
    let tick_wake_report =
        execute_heartbeat_command(&tick_wake_args, workdir).expect("heartbeat tick active");
    assert_eq!(
        tick_wake_report.stage_action,
        Some(HeartbeatStageAction::Wake)
    );
    assert_eq!(
        tick_wake_report.wake_reason.as_deref(),
        Some("CI pipeline failed on main")
    );

    // 3. `flm heartbeat tick` during quiet hours (23:00 UTC) -> QuietHoursSuppressed
    let tick_quiet_args = HeartbeatCliArgs {
        workdir: Some(workdir.to_path_buf()),
        command: Some(HeartbeatSubcommand::Tick {
            hour_utc: 23,
            minute_utc: 0,
        }),
    };
    let tick_quiet_report =
        execute_heartbeat_command(&tick_quiet_args, workdir).expect("heartbeat tick quiet");
    assert_eq!(
        tick_quiet_report.stage_action,
        Some(HeartbeatStageAction::QuietHoursSuppressed)
    );

    // 4. `flm tasks heartbeat` alias via `execute_tasks_command_with_store`
    let ctx = AsyncExecutionContext::new(DEFAULT_EXECUTION_CONTEXT_RUN_ID);
    let tasks_out = execute_tasks_command_with_store(
        &ctx,
        Some(workdir),
        &TasksSubcommand::Heartbeat {
            workdir: Some(workdir.to_path_buf()),
        },
        true,
    )
    .await
    .expect("flm tasks heartbeat");
    let parsed_tasks_hb: HeartbeatCommandReport =
        serde_json::from_str(&tasks_out).expect("parse HeartbeatCommandReport JSON");
    assert_eq!(parsed_tasks_hb.action, "tick");
    assert_eq!(
        parsed_tasks_hb.stage_action,
        Some(HeartbeatStageAction::Wake)
    );
}

#[test]
fn test_l138_flm_channels_webhook_add_status_remove_roundtrip() {
    let temp = tempfile::tempdir().expect("tempdir");
    let workdir = temp.path();

    // 1. Add webhook endpoint
    let add_args = ChannelsCliArgs {
        workdir: Some(workdir.to_path_buf()),
        command: Some(ChannelsSubcommand::WebhookAdd {
            hook_id: "github_push".to_owned(),
            secret_key_name: "GITHUB_WEBHOOK_SECRET".to_owned(),
            signature_header: "x-hub-signature-256".to_owned(),
            target_conversation_id: "ops_alerts".to_owned(),
            allowed_tools: vec!["read_file".to_owned(), "grep_search".to_owned()],
        }),
    };
    let add_report = execute_channels_command(&add_args, workdir).expect("channels webhook-add");
    assert_eq!(add_report.action, "webhook-add");
    assert_eq!(add_report.modified_hook_id.as_deref(), Some("github_push"));
    assert!(add_report.webhooks.contains_key("github_push"));
    assert!(add_report.agent_toml_path.is_file());

    // Verify round-trip FlmConfig::from_toml on disk
    let raw_toml = std::fs::read_to_string(&add_report.agent_toml_path).expect("read agent.toml");
    let reloaded = FlmConfig::from_toml(&raw_toml).expect("parse saved agent.toml");
    let ep = reloaded
        .webhooks
        .get("github_push")
        .expect("github_push webhook");
    assert_eq!(ep.secret_key_name, "GITHUB_WEBHOOK_SECRET");
    assert_eq!(ep.signature_header, "x-hub-signature-256");
    assert_eq!(ep.target_conversation_id, "ops_alerts");

    // 2. Status check
    let status_args = ChannelsCliArgs {
        workdir: Some(workdir.to_path_buf()),
        command: Some(ChannelsSubcommand::Status),
    };
    let status_report = execute_channels_command(&status_args, workdir).expect("channels status");
    assert_eq!(status_report.gateway_summaries.len(), 4);
    assert_eq!(status_report.webhooks.len(), 1);

    // 3. Remove webhook endpoint
    let rm_args = ChannelsCliArgs {
        workdir: Some(workdir.to_path_buf()),
        command: Some(ChannelsSubcommand::WebhookRemove {
            hook_id: "github_push".to_owned(),
        }),
    };
    let rm_report = execute_channels_command(&rm_args, workdir).expect("channels webhook-remove");
    assert!(rm_report.webhooks.is_empty());
    assert_eq!(rm_report.modified_hook_id.as_deref(), Some("github_push"));
}

#[test]
fn test_l138_cli_binary_json_subcommands_end_to_end() {
    let temp = tempfile::tempdir().expect("tempdir");
    let workdir = temp.path();
    let bin = env!("CARGO_BIN_EXE_flm");

    // 1. `flm --json memory put` via CLI binary
    let mem_out = Command::new(bin)
        .args([
            "--json",
            "memory",
            "--workdir",
            workdir.to_str().expect("utf8 path"),
            "put",
            "arch_notes",
            "Stage 0 Monty gatekeeper runs with zero LLM tokens.",
            "--description",
            "Heartbeat architecture",
            "--tag",
            "heartbeat",
        ])
        .output()
        .expect("spawn flm memory put");
    assert!(
        mem_out.status.success(),
        "flm memory put failed: {}",
        String::from_utf8_lossy(&mem_out.stderr)
    );
    let mem_report: MemoryCommandReport =
        serde_json::from_slice(&mem_out.stdout).expect("decode MemoryCommandReport");
    assert_eq!(mem_report.action, "put");
    assert_eq!(mem_report.topics.len(), 1);

    // 2. `flm --json node uri` via CLI binary
    let node_out = Command::new(bin)
        .args([
            "--json",
            "node",
            "--workdir",
            workdir.to_str().expect("utf8 path"),
            "uri",
            "--name",
            "raspi5",
            "--endpoint",
            "http://127.0.0.1:19090/mcp",
            "--token",
            "tok_raspi5",
        ])
        .output()
        .expect("spawn flm node uri");
    assert!(
        node_out.status.success(),
        "flm node uri failed: {}",
        String::from_utf8_lossy(&node_out.stderr)
    );
    let node_report: NodeCommandReport =
        serde_json::from_slice(&node_out.stdout).expect("decode NodeCommandReport");
    assert_eq!(node_report.action, "uri");
    assert!(node_report.generated_uri.is_some());

    // 3. `flm --json channels status` via CLI binary
    let ch_out = Command::new(bin)
        .args([
            "--json",
            "channels",
            "--workdir",
            workdir.to_str().expect("utf8 path"),
            "status",
        ])
        .output()
        .expect("spawn flm channels status");
    assert!(
        ch_out.status.success(),
        "flm channels status failed: {}",
        String::from_utf8_lossy(&ch_out.stderr)
    );
    let ch_report: ChannelsCommandReport =
        serde_json::from_slice(&ch_out.stdout).expect("decode ChannelsCommandReport");
    assert_eq!(ch_report.action, "status");
    assert_eq!(ch_report.gateway_summaries.len(), 4);
}

#[test]
fn test_config_json_provenance_skills_audit_permissions_and_tasks_json() {
    let temp = tempfile::tempdir().expect("tempdir");
    let workdir = temp.path();
    let store_dir = workdir.join("store");
    let bin = env!("CARGO_BIN_EXE_flm");

    // 1. `flm --json config set` & `flm --json config get` & `flm --json config provenance`
    let set_out = Command::new(bin)
        .current_dir(workdir)
        .env("HOME", workdir)
        .env("XDG_CONFIG_HOME", workdir)
        .args(["--json", "config", "set", "model.provider", "local"])
        .output()
        .expect("spawn flm --json config set");
    assert!(
        set_out.status.success(),
        "flm config set failed: {}",
        String::from_utf8_lossy(&set_out.stderr)
    );
    let set_json: serde_json::Value =
        serde_json::from_slice(&set_out.stdout).expect("parse config set JSON");
    assert_eq!(set_json["status"], "ok");
    assert_eq!(set_json["key"], "model.provider");

    let get_out = Command::new(bin)
        .current_dir(workdir)
        .env("HOME", workdir)
        .env("XDG_CONFIG_HOME", workdir)
        .args(["--json", "config", "get", "model.provider"])
        .output()
        .expect("spawn flm --json config get");
    assert!(
        get_out.status.success(),
        "flm config get failed: {}",
        String::from_utf8_lossy(&get_out.stderr)
    );
    let get_json: serde_json::Value =
        serde_json::from_slice(&get_out.stdout).expect("parse config get JSON");
    assert_eq!(get_json["key"], "model.provider");
    assert_eq!(get_json["value"], "local");

    let prov_out = Command::new(bin)
        .current_dir(workdir)
        .env("HOME", workdir)
        .env("XDG_CONFIG_HOME", workdir)
        .args(["--json", "config", "provenance"])
        .output()
        .expect("spawn flm --json config provenance");
    assert!(
        prov_out.status.success(),
        "flm config provenance failed: {}",
        String::from_utf8_lossy(&prov_out.stderr)
    );
    let prov_json: serde_json::Value =
        serde_json::from_slice(&prov_out.stdout).expect("parse config provenance JSON");
    assert!(prov_json["provenance"].is_array());
    assert!(prov_json["provenance_count"].as_u64().unwrap_or(0) > 0);

    // 2. `flm skills list` aligned table & `flm skills audit` flagged diagnostics
    let skill_dir = workdir.join(".flm").join("skills").join("heavy-skill");
    std::fs::create_dir_all(&skill_dir).expect("create skill_dir");
    let big_desc = "Heavy zero-invocation test skill description with verbose metadata. ".repeat(6);
    std::fs::write(
        skill_dir.join("SKILL.md"),
        format!("---\nname: heavy-skill\ndescription: {big_desc}\n---\nDetailed body.\n"),
    )
    .expect("write SKILL.md");

    let skills_list_out = Command::new(bin)
        .current_dir(workdir)
        .args([
            "skills",
            "--workdir",
            workdir.to_str().expect("utf8 path"),
            "list",
        ])
        .output()
        .expect("spawn flm skills list");
    assert!(skills_list_out.status.success());
    let skills_table = String::from_utf8_lossy(&skills_list_out.stdout);
    assert!(skills_table.contains("Skill"));
    assert!(skills_table.contains(&"-".repeat(79)));
    assert!(skills_table.contains("heavy-skill"));

    let skills_audit_out = Command::new(bin)
        .current_dir(workdir)
        .args([
            "skills",
            "--workdir",
            workdir.to_str().expect("utf8 path"),
            "audit",
        ])
        .output()
        .expect("spawn flm skills audit");
    assert!(skills_audit_out.status.success());
    let audit_text = String::from_utf8_lossy(&skills_audit_out.stdout);
    assert!(
        audit_text.contains("- Flagged: Skill 'heavy-skill' consumed"),
        "expected detailed flagged skill recommendation in `flm skills audit`, got:\n{audit_text}"
    );

    let skills_audit_json_out = Command::new(bin)
        .current_dir(workdir)
        .args([
            "--json",
            "skills",
            "--workdir",
            workdir.to_str().expect("utf8 path"),
            "audit",
        ])
        .output()
        .expect("spawn flm --json skills audit");
    assert!(skills_audit_json_out.status.success());
    let audit_json: serde_json::Value =
        serde_json::from_slice(&skills_audit_json_out.stdout).expect("parse skills audit JSON");
    assert!(
        audit_json["diagnostics"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty()),
        "expected non-empty diagnostics array in `flm --json skills audit`"
    );

    // 3. `flm permissions grant` & `flm permissions list` table divider
    let perm_grant = Command::new(bin)
        .args([
            "permissions",
            "--store-dir",
            store_dir.to_str().expect("utf8 path"),
            "grant",
            "fs_write",
            "/workspace",
        ])
        .output()
        .expect("spawn flm permissions grant");
    assert!(perm_grant.status.success());

    let perm_list = Command::new(bin)
        .args([
            "permissions",
            "--store-dir",
            store_dir.to_str().expect("utf8 path"),
            "list",
        ])
        .output()
        .expect("spawn flm permissions list");
    assert!(perm_list.status.success());
    let perm_table = String::from_utf8_lossy(&perm_list.stdout);
    assert!(perm_table.contains("GRANT_ID"));
    assert!(perm_table.contains(&"-".repeat(80)));
    assert!(perm_table.contains("grant_fs_write_/workspace"));

    // 4. `flm tasks schedule-py` -> `flm --json tasks list` -> `flm --json tasks cancel`
    let sched_py = Command::new(bin)
        .args([
            "tasks",
            "--store-dir",
            store_dir.to_str().expect("utf8 path"),
            "schedule-py",
            "--delay-seconds",
            "120",
            "--label",
            "nightly_sync",
            "1 + 1",
        ])
        .output()
        .expect("spawn flm tasks schedule-py");
    assert!(sched_py.status.success());

    let tasks_json_out = Command::new(bin)
        .args([
            "--json",
            "tasks",
            "--store-dir",
            store_dir.to_str().expect("utf8 path"),
            "list",
        ])
        .output()
        .expect("spawn flm --json tasks list");
    assert!(tasks_json_out.status.success());
    let tasks_json: serde_json::Value =
        serde_json::from_slice(&tasks_json_out.stdout).expect("parse tasks list JSON");
    let scripts = tasks_json["scheduled_scripts"]
        .as_array()
        .expect("scheduled_scripts array in tasks list JSON");
    assert_eq!(scripts.len(), 1);
    let script_id = scripts[0]["task_id"].as_str().expect("script task_id");

    let cancel_json_out = Command::new(bin)
        .args([
            "--json",
            "tasks",
            "--store-dir",
            store_dir.to_str().expect("utf8 path"),
            "cancel",
            script_id,
        ])
        .output()
        .expect("spawn flm --json tasks cancel");
    assert!(cancel_json_out.status.success());
    let cancel_json: serde_json::Value =
        serde_json::from_slice(&cancel_json_out.stdout).expect("parse tasks cancel JSON");
    assert_eq!(cancel_json["cancelled"], true);
    assert_eq!(cancel_json["id"], script_id);
    assert_eq!(cancel_json["kind"], "scheduled_script");
}

#[test]
fn test_pass11_node_uri_query_encoding_memory_tags_state_export_create_and_completions() {
    let temp = tempfile::tempdir().expect("tempdir");
    let workdir = temp.path();
    let store_dir = workdir.join("store");
    let bin = env!("CARGO_BIN_EXE_flm");

    // 1. `flm node uri` & `flm node pair` preserve `&` and `=` inside endpoint and token
    let complex_endpoint = "http://127.0.0.1:8080/mcp?tenant=alpha&mode=strict";
    let complex_token = "tok=1&b=2";
    let uri_out = Command::new(bin)
        .args([
            "node",
            "--workdir",
            workdir.to_str().expect("utf8 path"),
            "uri",
            "--name",
            "pixel-fold",
            "--endpoint",
            complex_endpoint,
            "--token",
            complex_token,
        ])
        .output()
        .expect("spawn flm node uri");
    assert!(uri_out.status.success());
    let generated_uri = String::from_utf8_lossy(&uri_out.stdout).trim().to_owned();
    assert!(
        generated_uri.contains("%26") && generated_uri.contains("%3D"),
        "expected query delimiters percent-encoded in URI: {generated_uri}"
    );

    let pair_out = Command::new(bin)
        .args([
            "--json",
            "node",
            "--workdir",
            workdir.to_str().expect("utf8 path"),
            "pair",
            &generated_uri,
        ])
        .output()
        .expect("spawn flm node pair");
    assert!(pair_out.status.success());
    let pair_report: NodeCommandReport =
        serde_json::from_slice(&pair_out.stdout).expect("parse NodeCommandReport");
    let paired = pair_report.paired_node.expect("paired_node");
    assert_eq!(paired.endpoint, complex_endpoint);
    let mcp_raw = std::fs::read_to_string(&pair_report.mcp_json_path).expect("read mcp.json");
    assert!(
        mcp_raw.contains("env:FLM_PEER_TOKEN_PIXEL_FOLD") && !mcp_raw.contains(complex_token),
        "expected SEC-04 env-indirection reference in mcp.json without raw token leak, got:\n{mcp_raw}"
    );

    // Also accept `flm://node?...` shorthand URI scheme
    let shorthand_pair_out = Command::new(bin)
        .args([
            "--json",
            "node",
            "--workdir",
            workdir.to_str().expect("utf8 path"),
            "pair",
            "flm://node?name=watch-ultra&endpoint=http://127.0.0.1:8081/mcp&token=watch_tok",
        ])
        .output()
        .expect("spawn flm node pair shorthand");
    assert!(shorthand_pair_out.status.success());

    // 2. `flm memory persona` when unset prints informative status; `--tags` and `--value` aliases work
    let unset_persona = Command::new(bin)
        .args([
            "memory",
            "--workdir",
            workdir.to_str().expect("utf8 path"),
            "persona",
            "--file",
            "USER.md",
        ])
        .output()
        .expect("spawn flm memory persona unset");
    assert!(unset_persona.status.success());
    let unset_stdout = String::from_utf8_lossy(&unset_persona.stdout);
    assert!(
        unset_stdout.contains("Persona file `USER.md` is not set"),
        "expected informative unset persona message, got: {unset_stdout:?}"
    );

    let set_persona_val = Command::new(bin)
        .args([
            "memory",
            "--workdir",
            workdir.to_str().expect("utf8 path"),
            "persona",
            "--file",
            "USER.md",
            "--value",
            "Prefers pure Rust and strong types.",
        ])
        .output()
        .expect("spawn flm memory persona --value");
    assert!(set_persona_val.status.success());

    let put_tags_out = Command::new(bin)
        .args([
            "--json",
            "memory",
            "--workdir",
            workdir.to_str().expect("utf8 path"),
            "put",
            "gpu_arch",
            "Zero-copy Vulkan compute pipeline",
            "--tags",
            "gpu,vulkan",
        ])
        .output()
        .expect("spawn flm memory put --tags");
    assert!(put_tags_out.status.success());
    let put_rep: MemoryCommandReport =
        serde_json::from_slice(&put_tags_out.stdout).expect("parse MemoryCommandReport");
    let fm = put_rep.frontmatter.expect("frontmatter");
    assert_eq!(fm.tags, vec!["gpu".to_owned(), "vulkan".to_owned()]);

    // 3. `flm state export <positional_path>` without `-o` / `--output`
    let bundle_path = workdir.join("positional.flmstate");
    let state_export_out = Command::new(bin)
        .args([
            "--json",
            "state",
            "--store-dir",
            store_dir.to_str().expect("utf8 path"),
            "export",
            bundle_path.to_str().expect("utf8 path"),
        ])
        .output()
        .expect("spawn flm state export positional");
    assert!(
        state_export_out.status.success(),
        "positional flm state export failed: {}",
        String::from_utf8_lossy(&state_export_out.stderr)
    );
    assert!(bundle_path.is_file());

    // 4. `flm create` prints TEMPLATE and ADAPTER in human output and rejects invalid names
    let modelfile_path = workdir.join("Modelfile");
    std::fs::write(
        &modelfile_path,
        "FROM qwen2.5-coder:7b\nSYSTEM Be concise.\nTEMPLATE {{ .Prompt }}\nADAPTER ./lora.safetensors\nPARAMETER temperature 0.2\n",
    )
    .expect("write Modelfile");
    let create_out = Command::new(bin)
        .args([
            "create",
            "my-coder",
            "-f",
            modelfile_path.to_str().expect("utf8 path"),
        ])
        .output()
        .expect("spawn flm create");
    assert!(create_out.status.success());
    let create_stdout = String::from_utf8_lossy(&create_out.stdout);
    assert!(create_stdout.contains("TEMPLATE: {{ .Prompt }}"));
    assert!(create_stdout.contains("ADAPTER: ./lora.safetensors"));

    let bad_create_out = Command::new(bin)
        .args([
            "create",
            "../bad-name",
            "-f",
            modelfile_path.to_str().expect("utf8 path"),
        ])
        .output()
        .expect("spawn flm create invalid name");
    assert!(!bad_create_out.status.success());

    // 5. `flm --json completions bash` outputs structured JSON with all subcommands
    let comp_out = Command::new(bin)
        .args(["--json", "completions", "bash"])
        .output()
        .expect("spawn flm --json completions bash");
    assert!(comp_out.status.success());
    let comp_json: serde_json::Value =
        serde_json::from_slice(&comp_out.stdout).expect("parse completions JSON");
    assert_eq!(comp_json["shell"], "bash");
    let subcmds = comp_json["subcommands"]
        .as_array()
        .expect("subcommands array");
    for expected in [
        "status", "export", "stats", "box", "acp", "pr", "github", "ngram",
    ] {
        assert!(
            subcmds.iter().any(|v| v.as_str() == Some(expected)),
            "missing '{expected}' in completions subcommands: {subcmds:?}"
        );
    }
}
