// verification-level: V5
#![forbid(unsafe_code)]
//! Comprehensive integration and `LibAFL` mutational fuzz tests verifying configuration
//! corruption recovery on copy/disk (`agent.toml`, `agent.toml.bak.{1..3}`, and `mcp.json`).
#![cfg(test)]

use std::{fs, sync::Arc};

use flm_config::{
    ConfigLayer, ConfigLoader, ConfigPatch, ConfigStore, ExtKeyName, FlmConfig, FsConfigStore,
    HotReloadConfigEngine, LayerPaths, ProvenanceTracker, SessionExecutionMode,
    USER_CONFIG_BACKUP_COUNT, parse_or_salvage_toml_table, salvage_mcp_json_content,
    salvage_toml_into_config,
};
use libafl::{
    corpus::{Corpus, InMemoryCorpus},
    events::SimpleEventManager,
    executors::{ExitKind, inprocess::InProcessExecutor},
    feedbacks::CrashFeedback,
    fuzzer::{Fuzzer, StdFuzzer},
    inputs::BytesInput,
    mutators::{HavocScheduledMutator, havoc_mutations},
    schedulers::QueueScheduler,
    stages::StdMutationalStage,
    state::{HasCorpus, StdState},
};
use libafl_bolts::{rands::StdRand, tuples::tuple_list};

#[test]
fn test_corrupted_user_agent_toml_recovers_backup_and_salvages_valid_keys() {
    let temp = tempfile::tempdir().expect("tempdir");
    let user_path = temp.path().join("agent.toml");
    let ws_dir = temp.path().join("workspace");
    fs::create_dir_all(&ws_dir).expect("create ws_dir");

    let store = FsConfigStore::new(LayerPaths {
        system: None,
        user: Some(user_path.clone()),
        workspace: Some(ws_dir.join("agent.toml")),
    });

    // 1. Write a valid initial config so `.bak.1` is created on the next write.
    let initial_toml = r#"
schema_version = 1

[routing]
default = "edge0-35b"

[sampling]
temperature = 0.7
"#;
    store
        .write_atomic(ConfigLayer::User, initial_toml)
        .expect("write initial");
    store
        .write_atomic(ConfigLayer::User, initial_toml)
        .expect("write second to populate .bak.1");
    assert!(
        temp.path().join("agent.toml.bak.1").is_file(),
        ".bak.1 should exist"
    );
    const {
        assert!(USER_CONFIG_BACKUP_COUNT >= 1);
    };

    // 2. Simulate a severely corrupted `agent.toml` on copy:
    //    - git merge conflict markers `<<<<<<<`
    //    - valid `[sampling]` override (`temperature = 0.25`)
    //    - partially invalid `[session]` table (valid `checkpoint_stride = 8` + invalid `unknown_field = 999`)
    //    - valid `[ext]` key (`"ui.theme_mode" = "lights_out"`)
    //    - truncated trailing line at EOF
    let corrupted_toml = r#"
\x3c<<<<<< HEAD
schema_version = 1

[sampling]
temperature = 0.25

[session]
checkpoint_stride = 8
unknown_broken_field = "corrupted_on_copy"

[ext]
"ui.theme_mode" = "lights_out"

[broken_section
truncated_eof_key = 
"#;
    fs::write(&user_path, corrupted_toml).expect("write corrupted agent.toml");

    // Also write a partially corrupted `mcp.json` in `ws_dir` (one valid server, one invalid server with empty command).
    let mcp_path = ws_dir.join("mcp.json");
    let partially_broken_mcp = r#"{
  "mcpServers": {
    "valid_fs_server": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem"]
    },
    "broken_empty_command": {
      "command": "",
      "args": []
    }
  }
}"#;
    fs::write(&mcp_path, partially_broken_mcp).expect("write mcp.json");

    // 3. Initialize `HotReloadConfigEngine` (used by `ConfigService::new` and `ChatApp::open`).
    let loader = ConfigLoader::with_store(Arc::new(store))
        .with_workdir(&ws_dir)
        .with_workspace_trusted(true);
    let engine =
        HotReloadConfigEngine::new(loader).expect("engine must recover instead of failing");
    let snap = engine.current_snapshot();

    // Baseline from `.bak.1` (`routing.default = "edge0-35b"`) was preserved!
    assert_eq!(snap.config.routing.default, "edge0-35b");
    // Valid `[sampling].temperature = 0.25` from the corrupted file overlaid `.bak.1`!
    assert!((snap.config.sampling.temperature.get() - 0.25).abs() < 1e-6);
    // Valid `checkpoint_stride = 8` inside `[session]` was salvaged even though `[session]` had `unknown_broken_field`!
    assert_eq!(snap.config.session.checkpoint_stride, 8);
    // Valid `[ext]` entry was salvaged!
    let theme_key = ExtKeyName::parse("ui.theme_mode").expect("ext key");
    assert_eq!(
        snap.config
            .ext
            .get_raw(&theme_key)
            .and_then(toml::Value::as_str),
        Some("lights_out")
    );
    // Valid MCP server (`valid_fs_server`) was salvaged from `mcp.json` while `broken_empty_command` was skipped!
    assert!(snap.config.mcp.servers.contains_key("valid_fs_server"));
    assert!(!snap.config.mcp.servers.contains_key("broken_empty_command"));

    // Quarantined `.corrupt` files exist on disk with exact original corrupted text!
    let quarantined_toml = temp.path().join("agent.toml.corrupt");
    assert!(
        quarantined_toml.is_file(),
        "corrupted agent.toml must be quarantined"
    );
    assert_eq!(
        fs::read_to_string(&quarantined_toml).expect("read quarantined"),
        corrupted_toml
    );

    let reports = engine.recovery_reports();
    assert!(
        !reports.is_empty(),
        "recovery reports must be recorded for UI/CLI/Agent inspection"
    );
}

#[test]
fn test_cascade_across_corrupted_bak1_to_valid_bak2_and_nested_subtables() {
    let temp = tempfile::tempdir().expect("tempdir");
    let user_path = temp.path().join("agent.toml");
    let bak1_path = temp.path().join("agent.toml.bak.1");
    let bak2_path = temp.path().join("agent.toml.bak.2");

    // `.bak.2` is valid and sets `routing.title_generation = "ferrislm-4b-title"` and `scheduling.quantum_tokens = 32`.
    fs::write(
        &bak2_path,
        r#"
schema_version = 1

[routing]
default = "edge0-8b"
title_generation = "ferrislm-4b-title"

[scheduling]
quantum_tokens = 32
"#,
    )
    .expect("write bak.2");

    // `.bak.1` was ALSO corrupted on copy!
    fs::write(&bak1_path, "<<<<<<< BROKEN BAK1\n[invalid_section = 123\n").expect("write bak.1");

    // `agent.toml` has 2nd-level nested subtables (`[backends.local]` with 1 valid key + 1 invalid key,
    // `[tools.enabled_tools]`, and `[voice]`), plus syntax garbage.
    fs::write(
        &user_path,
        r#"
[backends.local]
models_dir = "/custom/models/path"
non_existent_local_flag = true

[tools.enabled_tools]
calculator = false
clock = true

[voice]
tts_response_mode = "always_enabled"
broken_voice_field = "bad"

\x3d======
\x3e>>>>>> branch-conflict
"#,
    )
    .expect("write user agent.toml");

    let store = FsConfigStore::new(LayerPaths::user_only(user_path));
    let loader = ConfigLoader::with_store(Arc::new(store));
    let (resolved, reports) = loader
        .load_with_recovery()
        .expect("load_with_recovery must cascade to .bak.2 and salvage nested subtables");

    assert_eq!(reports.len(), 1);
    let rep = &reports[0];
    assert!(
        rep.restored_from_backup
            .as_deref()
            .is_some_and(|p| p.ends_with("agent.toml.bak.2")),
        "must skip corrupted .bak.1 and restore baseline from .bak.2: {rep:?}"
    );
    // Baseline from `.bak.2` preserved:
    assert_eq!(
        resolved.config.routing.title_generation,
        "ferrislm-4b-title"
    );
    assert_eq!(resolved.config.scheduling.quantum_tokens, 32);
    // 2nd-level nested subtable keys salvaged from corrupted `agent.toml`:
    assert_eq!(
        resolved.config.backends.local.models_dir.as_deref(),
        Some("/custom/models/path")
    );
    assert_eq!(
        resolved.config.tools.enabled_tools.get("calculator"),
        Some(&false)
    );
    assert_eq!(
        resolved.config.tools.enabled_tools.get("clock"),
        Some(&true)
    );
    assert_eq!(
        resolved.config.voice.tts_response_mode.as_str(),
        "always_enabled"
    );
    // And the user `agent.toml` on disk was self-healed so strict `loader.load` now succeeds!
    let strict_reload = loader
        .load()
        .expect("healed agent.toml on disk must pass strict loader.load()");
    assert_eq!(
        strict_reload.config.backends.local.models_dir.as_deref(),
        Some("/custom/models/path")
    );
}

#[test]
fn test_binary_nul_and_apply_patches_in_place_self_healing() {
    let temp = tempfile::tempdir().expect("tempdir");
    let user_path = temp.path().join("agent.toml");

    // Write binary NUL corruption mixed with a valid `[session]` setting.
    let raw_corrupted =
        b"binary\x00corruption\x00line\n[session]\nretention_days = 14\n[truncated_eof";
    fs::write(&user_path, raw_corrupted).expect("write binary-corrupted agent.toml");

    let store = FsConfigStore::new(LayerPaths::user_only(user_path));
    let loader = ConfigLoader::with_store(Arc::new(store));

    // Applying a ConfigPatch directly onto a corrupted on-disk `agent.toml` must salvage `retention_days = 14`
    // AND apply the new patch (`DefaultSessionMode(Anonymous)`) without failing!
    let snapshot = loader
        .apply_patch(&ConfigPatch::DefaultSessionMode(
            SessionExecutionMode::Anonymous,
        ))
        .expect("apply_patch must heal corrupted agent.toml and preserve valid settings");

    assert_eq!(snapshot.config.session.retention_days, 14);
    assert_eq!(
        snapshot.config.execution.default_mode,
        SessionExecutionMode::Anonymous
    );
}

#[test]
fn test_libafl_mutational_fuzz_toml_and_mcp_salvage_invariants() {
    let mut harness = |input: &BytesInput| {
        let raw_bytes = input.as_ref();
        let noisy_str = String::from_utf8_lossy(raw_bytes).replace('\r', "\n");

        // Spliced TOML containing fuzzed corruption lines followed by a clean anchor `[sampling]` & `[session]` block.
        let candidate_toml = format!(
            "{noisy_str}\n[sampling]\ntemperature = 0.42\n[session]\ncheckpoint_stride = 12\n"
        );
        let mut dropped = Vec::new();
        let _tbl = parse_or_salvage_toml_table(&candidate_toml, &mut dropped);

        let mut cfg = FlmConfig::default();
        let mut prov = ProvenanceTracker::new();
        let mut salvaged = Vec::new();
        salvage_toml_into_config(
            &candidate_toml,
            "fuzz://agent.toml",
            ConfigLayer::User,
            &mut cfg,
            &mut prov,
            &mut salvaged,
            &mut dropped,
        );

        // Invariant 1: Any salvaged FlmConfig must ALWAYS satisfy `cfg.validate`!
        assert!(
            cfg.validate().is_ok(),
            "salvage_toml_into_config produced a config that failed validate()"
        );
        // Invariant 2: Clean lines (`temperature = 0.42`, `checkpoint_stride = 12`) must be salvaged
        // whenever they sit on their own lines!
        assert!((cfg.sampling.temperature.get() - 0.42).abs() < 1e-6);
        assert_eq!(cfg.session.checkpoint_stride, 12);

        // Also fuzz `salvage_mcp_json_content`:
        let dummy_err = flm_config::ConfigError::TomlParse {
            file: None,
            message: "fuzz".to_owned(),
        };
        let _mcp_rep = salvage_mcp_json_content(
            &noisy_str,
            "fuzz://mcp.json",
            &dummy_err,
            &mut cfg,
            &mut prov,
        );
        ExitKind::Ok
    };

    let mut feedback = CrashFeedback::new();
    let mut objective = CrashFeedback::new();
    let mut state = StdState::new(
        StdRand::with_seed(0xC0_46_16_01),
        InMemoryCorpus::new(),
        InMemoryCorpus::new(),
        &mut feedback,
        &mut objective,
    )
    .expect("init LibAFL state");

    let scheduler = QueueScheduler::new();
    let mut fuzzer = StdFuzzer::new(scheduler, feedback, objective);
    let mut executor = InProcessExecutor::builder()
        .harness(&mut harness)
        .observers(tuple_list!())
        .fuzzer(&mut fuzzer)
        .state(&mut state)
        .event_mgr(&mut SimpleEventManager::printing())
        .build()
        .expect("init LibAFL executor");

    state
        .corpus_mut()
        .add(
            BytesInput::new(
                b"\x3c<<<<<< HEAD\n[execution]\ndefault_mode = \"invalid\"\n\x00\xff\n[ext]\n\"ui.theme_mode\" = \"dark\"\n"
                    .to_vec(),
            )
            .into(),
        )
        .expect("seed corpus");

    let mutator = HavocScheduledMutator::new(havoc_mutations());
    let mut stages = tuple_list!(StdMutationalStage::new(mutator));

    for _ in 0..64 {
        fuzzer
            .fuzz_one(
                &mut stages,
                &mut executor,
                &mut state,
                &mut SimpleEventManager::printing(),
            )
            .expect("fuzz_one must succeed");
    }
}
