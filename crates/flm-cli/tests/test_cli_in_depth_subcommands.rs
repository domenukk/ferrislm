// verification-level: V5
//! In-depth end-to-end CLI subcommand audit and integration test (`Lane 1`):
//! Discovery, Catalogue (`flm models list`, `add-remote`, `set-tier`), Search (`flm search`),
//! Inspection (`flm inspect`), Modelfile (`flm create`), Diagnostics (`flm doctor [--deep]`),
//! Config (`flm config list|path`), Onboarding (`flm init`), Completions (`bash|zsh|fish`),
//! Device (`flm device`), Adapter (`flm adapter list`), Tasks (`flm tasks`),
//! Permissions (`flm permissions`), Workspace (`flm workspace`), Runs (`flm runs`),
//! and Changes (`flm changes`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    process::{Command, Output},
};

const REQUIRED_CORE_ALIASES: [&str; 2] = ["edge0-8b", "edge0-35b"];

const EXPECTED_SIZE_TAGS: [&str; 6] = [
    "<1B · Tiny (<1.2 GB)",
    "1B–3B · Small (1–2 GB)",
    "4B · Small (2–4 GB)",
    "8B · Medium (4–7 GB)",
    "10B–20B · Large (7–12 GB)",
    "20B+ · XLarge (12+ GB)",
];

fn workspace_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    match manifest_dir.parent().and_then(Path::parent) {
        Some(root) => root.to_path_buf(),
        None => panic!("failed to resolve workspace root from CARGO_MANIFEST_DIR"),
    }
}

fn run_flm(args: &[&str], store_dir: &Path) -> Output {
    let bin = env!("CARGO_BIN_EXE_flm");
    match Command::new(bin)
        .current_dir(workspace_root())
        .env("FLM_STORE_DIR", store_dir)
        .args(args)
        .output()
    {
        Ok(out) => out,
        Err(e) => panic!("failed to execute flm binary with args {args:?}: {e}"),
    }
}

fn assert_ok_stdout(args: &[&str], store_dir: &Path) -> String {
    let out = run_flm(args, store_dir);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "`flm {}` failed (status={:?})\nstdout:\n{stdout}\nstderr:\n{stderr}",
        args.join(" "),
        out.status.code()
    );
    stdout
}

#[test]
fn test_cli_help_version_and_models_catalogue_20_aliases_and_weight_size_tags() {
    let tmp = match tempfile::tempdir() {
        Ok(t) => t,
        Err(e) => panic!("tempdir failed: {e}"),
    };
    let store_dir = tmp.path().join("store");

    // 1. flm --help & flm --version
    let help_out = assert_ok_stdout(&["--help"], &store_dir);
    for expected_subcmd in [
        "download",
        "search",
        "inspect",
        "models",
        "create",
        "doctor",
        "config",
        "init",
        "completions",
        "tasks",
        "permissions",
        "workspace",
        "device",
        "runs",
        "changes",
    ] {
        assert!(
            help_out.contains(expected_subcmd),
            "`flm --help` missing top-level subcommand `{expected_subcmd}`"
        );
    }

    let version_out = assert_ok_stdout(&["--version"], &store_dir);
    assert!(
        version_out.contains("flm"),
        "`flm --version` must print binary name and version, got: {version_out}"
    );

    // 2. flm models --help, flm models list, and flm --json models list
    let models_help = assert_ok_stdout(&["models", "--help"], &store_dir);
    for tag in [
        "<1B (<1.2 GB)",
        "1B–3B (1–2 GB)",
        "4B (2–4 GB)",
        "8B (4–7 GB)",
        "10B–20B (7–12 GB)",
        "20B+ (12+ GB)",
    ] {
        assert!(
            models_help.contains(tag),
            "`flm models --help` missing size_tag `{tag}`"
        );
    }

    let expected_aliases: Vec<&'static str> = flm_chat::models::KNOWN_HUB_ALIASES
        .iter()
        .map(|entry| entry.alias)
        .collect();
    for core_alias in REQUIRED_CORE_ALIASES {
        assert!(
            expected_aliases.contains(&core_alias),
            "KNOWN_HUB_ALIASES missing required core alias `{core_alias}`"
        );
    }

    let models_table = assert_ok_stdout(&["models", "list"], &store_dir);
    for alias in &expected_aliases {
        assert!(
            models_table.contains(alias),
            "`flm models list` human table missing alias `{alias}`"
        );
    }
    for tag in ["<1B · Tiny (<1.2 GB)", "8B · Medium (4–7 GB)"] {
        assert!(
            models_table.contains(tag),
            "`flm models list` human table missing size_tag `{tag}`"
        );
    }
    for tier in ["Tiny", "Small"] {
        assert!(
            models_table.contains(tier),
            "`flm models list` human table missing candidate_tier `{tier}`"
        );
    }

    let models_json_raw = assert_ok_stdout(&["--json", "models", "list"], &store_dir);
    let models_json: serde_json::Value = match serde_json::from_str(&models_json_raw) {
        Ok(v) => v,
        Err(e) => panic!("invalid JSON from `flm --json models list`: {e}\n{models_json_raw}"),
    };
    assert_eq!(models_json["count"], expected_aliases.len());
    let Some(arr) = models_json["models"].as_array() else {
        panic!("expected `models` array in JSON output");
    };
    assert_eq!(arr.len(), expected_aliases.len());
    for alias in &expected_aliases {
        let entry = arr
            .iter()
            .find(|m| m["alias"].as_str() == Some(*alias))
            .unwrap_or_else(|| panic!("JSON models list missing `{alias}`"));
        let weight_bytes = entry["weight_bytes"].as_u64().unwrap_or(0);
        if *alias == "edge0-8b" {
            assert!(
                weight_bytes >= 400_000_000,
                "alias `{alias}` must have realistic weight_bytes, got {weight_bytes}"
            );
        }
        let size_tag = entry["size_tag"].as_str().unwrap_or("");
        assert!(
            EXPECTED_SIZE_TAGS.contains(&size_tag),
            "alias `{alias}` has unexpected size_tag `{size_tag}`"
        );
        let candidate_tiers = entry["candidate_tiers"]
            .as_array()
            .unwrap_or_else(|| panic!("missing candidate_tiers array for `{alias}`"));
        assert!(
            !candidate_tiers.is_empty(),
            "candidate_tiers for `{alias}` must not be empty"
        );
    }

    // 3. flm models add-remote & flm models set-tier
    let config_path = tmp.path().join("agent.toml");
    let config_str = config_path.to_string_lossy().into_owned();
    let add_out = assert_ok_stdout(
        &[
            "models",
            "--config",
            &config_str,
            "add-remote",
            "--preset",
            "google",
            "--model",
            "gemini-2.5-flash",
        ],
        &store_dir,
    );
    assert!(
        add_out.contains("google/gemini-2.5-flash"),
        "expected registered model ID in output: {add_out}"
    );

    let set_tier_json_raw = assert_ok_stdout(
        &[
            "--json",
            "models",
            "--config",
            &config_str,
            "set-tier",
            "--tier",
            "small_cloud",
            "--model",
            "google/gemini-2.5-flash",
        ],
        &store_dir,
    );
    let set_tier_json: serde_json::Value = match serde_json::from_str(&set_tier_json_raw) {
        Ok(v) => v,
        Err(e) => panic!("invalid JSON from `flm --json models set-tier`: {e}"),
    };
    assert_eq!(
        set_tier_json["small_cloud"].as_str(),
        Some("google/gemini-2.5-flash")
    );
}

#[test]
fn test_cli_search_inspect_create_doctor_device_config_init_completions_and_workspace_subcommands()
{
    let tmp = match tempfile::tempdir() {
        Ok(t) => t,
        Err(e) => panic!("tempdir failed: {e}"),
    };
    let store_dir = tmp.path().join("store");

    // 4. flm search (human & --json)
    let search_human = assert_ok_stdout(
        &[
            "search",
            "--sort",
            "novelty",
            "--modality",
            "multimodal",
            "--size",
            "4b",
            "--limit",
            "5",
        ],
        &store_dir,
    );
    assert_ne!(search_human.trim(), "");

    let search_json_raw = assert_ok_stdout(
        &[
            "--json",
            "search",
            "--sort",
            "novelty",
            "--modality",
            "multimodal",
            "--size",
            "4b",
            "--limit",
            "5",
        ],
        &store_dir,
    );
    let search_json: serde_json::Value = match serde_json::from_str(&search_json_raw) {
        Ok(v) => v,
        Err(e) => panic!("invalid JSON from `flm --json search`: {e}\n{search_json_raw}"),
    };
    assert!(search_json["results"].is_array() || search_json.is_array());

    // 5. flm inspect across all 4 model directories + --json
    let synthetic_configs = [
        ("models/edge0-8b", ""),
        (
            "models/edge0-35b",
            r#"{"architectures":["Qwen3_5MoeForConditionalGeneration"],"model_type":"qwen3_5_moe","text_config":{"hidden_size":2048,"intermediate_size":5632,"moe_intermediate_size":1024,"num_experts":128,"num_experts_per_tok":8,"num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"rms_norm_eps":1e-6,"rope_theta":1000000.0,"vocab_size":248320,"max_position_embeddings":131072}}"#,
        ),
        (
            "models/gemma-4-e4b",
            r#"{"architectures":["Gemma4UnifiedForConditionalGeneration"],"model_type":"gemma4_unified","text_config":{"hidden_size":2560,"num_hidden_layers":34,"vocab_size":262144,"max_position_embeddings":131072,"intermediate_size":10240,"num_attention_heads":8,"num_key_value_heads":4,"head_dim":256,"rms_norm_eps":1e-6,"rope_theta":1000000.0}}"#,
        ),
        (
            "models/minicpm5-2b",
            r#"{"architectures":["MiniCPMForCausalLM"],"model_type":"minicpm5","hidden_size":2304,"intermediate_size":5760,"num_hidden_layers":40,"num_attention_heads":36,"num_key_value_heads":36,"rms_norm_eps":1e-5,"rope_theta":10000.0,"vocab_size":122753,"max_position_embeddings":32768}"#,
        ),
    ];
    for (model_dir, fallback_cfg) in synthetic_configs {
        let inspect_target = if workspace_root()
            .join(model_dir)
            .join("config.json")
            .is_file()
        {
            model_dir.to_owned()
        } else {
            let synth_dir = tmp.path().join(model_dir);
            if let Err(e) = std::fs::create_dir_all(&synth_dir) {
                panic!("failed creating {synth_dir:?}: {e}");
            }
            if let Err(e) = std::fs::write(synth_dir.join("config.json"), fallback_cfg) {
                panic!("failed writing synthetic config.json for {model_dir}: {e}");
            }
            synth_dir.to_string_lossy().into_owned()
        };
        let inspect_out = assert_ok_stdout(
            &[
                "inspect",
                &inspect_target,
                "--explain-arch",
                "--plan",
                "--allow-synthetic-zeros",
            ],
            &store_dir,
        );
        assert!(
            inspect_out.contains("Architecture Detection Explanation")
                && inspect_out.contains("Execution Policy Plan"),
            "`flm inspect {model_dir} --explain-arch --plan` missing expected sections:\n{inspect_out}"
        );
    }
    let inspect_json_raw = assert_ok_stdout(
        &[
            "--json",
            "inspect",
            "models/edge0-8b",
            "--explain-arch",
            "--plan",
            "--allow-synthetic-zeros",
        ],
        &store_dir,
    );
    let inspect_json: serde_json::Value = match serde_json::from_str(&inspect_json_raw) {
        Ok(v) => v,
        Err(e) => panic!("invalid JSON from `flm --json inspect`: {e}\n{inspect_json_raw}"),
    };
    assert!(inspect_json["architecture"].is_string() || inspect_json["hidden_size"].is_number());

    // 6. flm create custom-tiny -f <Modelfile> (human & --json)
    let modelfile_path = tmp.path().join("TestModelfile");
    if let Err(e) = std::fs::write(
        &modelfile_path,
        "FROM models/flm-tiny\nSYSTEM \"You are a helpful assistant.\"\nPARAMETER temperature 0.2\n",
    ) {
        panic!("failed writing TestModelfile: {e}");
    }
    let modelfile_str = modelfile_path.to_string_lossy().into_owned();
    let create_human =
        assert_ok_stdout(&["create", "custom-tiny", "-f", &modelfile_str], &store_dir);
    assert!(
        create_human.contains("custom-tiny") && create_human.contains("models/flm-tiny"),
        "unexpected `flm create` output: {create_human}"
    );

    let create_json_raw = assert_ok_stdout(
        &["--json", "create", "custom-tiny", "-f", &modelfile_str],
        &store_dir,
    );
    let create_json: serde_json::Value = match serde_json::from_str(&create_json_raw) {
        Ok(v) => v,
        Err(e) => panic!("invalid JSON from `flm --json create`: {e}\n{create_json_raw}"),
    };
    assert_eq!(create_json["status"], "success");
    assert_eq!(create_json["name"], "custom-tiny");
    assert_eq!(create_json["from"], "models/flm-tiny");
    assert_eq!(create_json["system"], "You are a helpful assistant.");
    assert_eq!(create_json["parameters"]["temperature"], "0.2");

    // 7. flm doctor, flm doctor --deep, and flm --json doctor (must be read-only and not create zombie conversations)
    let doctor_human = assert_ok_stdout(&["doctor", "--deep"], &store_dir);
    assert!(
        doctor_human.contains("Diagnostic Report") && doctor_human.contains("Deep Diagnostics"),
        "expected Diagnostic Report and Deep Diagnostics in `flm doctor --deep`, got:\n{doctor_human}"
    );
    let doctor_json_raw = assert_ok_stdout(&["--json", "doctor", "--deep"], &store_dir);
    let doctor_json: serde_json::Value = match serde_json::from_str(&doctor_json_raw) {
        Ok(v) => v,
        Err(e) => panic!("invalid JSON from `flm --json doctor`: {e}\n{doctor_json_raw}"),
    };
    assert_eq!(doctor_json["status"], "ok");
    assert_eq!(doctor_json["deep"], true);
    assert_eq!(doctor_json["fits"], true);
    assert!(doctor_json["deep_diagnostics"]["config_precedence_chain"].is_array());
    assert_eq!(
        doctor_json["deep_diagnostics"]["shadowed_config_keys"]
            .as_object()
            .map(serde_json::Map::len),
        Some(0),
        "single-layer store must not falsely report all keys as shadowed in `flm --json doctor`"
    );

    assert_json_stats_export_and_mcp(&store_dir);

    // 8. flm device & flm --json device
    let device_human = assert_ok_stdout(&["device"], &store_dir);
    assert!(device_human.contains("CPU Cores:") && device_human.contains("Total RAM:"));
    let device_json_raw = assert_ok_stdout(&["--json", "device"], &store_dir);
    let device_json: serde_json::Value = match serde_json::from_str(&device_json_raw) {
        Ok(v) => v,
        Err(e) => panic!("invalid JSON from `flm --json device`: {e}\n{device_json_raw}"),
    };
    assert!(device_json["cpu_cores"].as_u64().unwrap_or(0) >= 1);

    // 9. flm config list & flm config path
    let cfg_list = assert_ok_stdout(&["config", "list"], &store_dir);
    assert!(cfg_list.contains("agent.toml"));
    let cfg_path = assert_ok_stdout(&["config", "path"], &store_dir);
    assert!(cfg_path.contains("agent.toml"));

    // 10. flm init --pathway 1 --model edge0-8b --config-out <path>
    let init_cfg = tmp.path().join("test_init_agent.toml");
    let init_cfg_str = init_cfg.to_string_lossy().into_owned();
    let init_out = assert_ok_stdout(
        &[
            "init",
            "--pathway",
            "1",
            "--model",
            "edge0-8b",
            "--config-out",
            &init_cfg_str,
        ],
        &store_dir,
    );
    assert!(init_out.contains("edge0-8b") && init_cfg.exists());

    // 11. flm completions bash | zsh | fish
    for shell in ["bash", "zsh", "fish"] {
        let comp = assert_ok_stdout(&["completions", shell], &store_dir);
        assert!(
            comp.contains("create") && comp.contains("doctor") && comp.contains("models"),
            "`flm completions {shell}` must include `create`, `doctor`, and `models`"
        );
    }

    // 12. flm adapter list, tasks, permissions, workspace, runs, changes
    let adapter_out = assert_ok_stdout(&["adapter", "list"], &store_dir);
    assert!(adapter_out.contains("adapter") || adapter_out.contains("No adapters"));
    let tasks_out = assert_ok_stdout(&["tasks"], &store_dir);
    assert!(tasks_out.contains("ID") && tasks_out.contains("STATE"));
    let perms_out = assert_ok_stdout(&["permissions"], &store_dir);
    assert!(perms_out.contains("permission") || perms_out.contains("GRANT_ID"));
    let ws_out = assert_ok_stdout(&["workspace"], &store_dir);
    assert!(ws_out.contains("Workspace"));
    let runs_out = assert_ok_stdout(&["runs"], &store_dir);
    assert!(runs_out.contains("runs") || runs_out.contains("RUN ID"));
    let changes_out = assert_ok_stdout(&["changes"], &store_dir);
    assert!(changes_out.contains("listing changes"));
}

fn assert_json_stats_export_and_mcp(store_dir: &Path) {
    // 7b. Verify `flm --json stats` and `flm --json export` emit valid JSON and that `flm doctor` created 0 zombie conversations
    let stats_json_raw = assert_ok_stdout(&["--json", "stats"], store_dir);
    let stats_json: serde_json::Value = match serde_json::from_str(&stats_json_raw) {
        Ok(v) => v,
        Err(e) => panic!("invalid JSON from `flm --json stats`: {e}\n{stats_json_raw}"),
    };
    assert_eq!(
        stats_json["conversations_count"], 0,
        "`flm doctor` must not pollute the conversation store with empty conversations"
    );
    let export_json_raw = assert_ok_stdout(&["--json", "export"], store_dir);
    let export_json: serde_json::Value = match serde_json::from_str(&export_json_raw) {
        Ok(v) => v,
        Err(e) => panic!("invalid JSON from `flm --json export`: {e}\n{export_json_raw}"),
    };
    assert_eq!(export_json.as_array().map(Vec::len), Some(0));

    // 7c. Verify `flm --json mcp list`, `flm --json mcp logs`, and `flm --json mcp exposure` emit valid JSON
    let mcp_list_raw = assert_ok_stdout(&["--json", "mcp", "list"], store_dir);
    let mcp_list_json: serde_json::Value = match serde_json::from_str(&mcp_list_raw) {
        Ok(v) => v,
        Err(e) => panic!("invalid JSON from `flm --json mcp list`: {e}\n{mcp_list_raw}"),
    };
    assert!(mcp_list_json["count"].as_u64().unwrap_or(0) > 0);
    let mcp_logs_raw = assert_ok_stdout(&["--json", "mcp", "logs"], store_dir);
    let mcp_logs_json: serde_json::Value = match serde_json::from_str(&mcp_logs_raw) {
        Ok(v) => v,
        Err(e) => panic!("invalid JSON from `flm --json mcp logs`: {e}\n{mcp_logs_raw}"),
    };
    assert!(mcp_logs_json["logs"].is_array());
    let mcp_exp_raw = assert_ok_stdout(&["--json", "mcp", "exposure"], store_dir);
    let mcp_exp_json: serde_json::Value = match serde_json::from_str(&mcp_exp_raw) {
        Ok(v) => v,
        Err(e) => panic!("invalid JSON from `flm --json mcp exposure`: {e}\n{mcp_exp_raw}"),
    };
    assert!(mcp_exp_json["exposure_scope"].is_string());
}
