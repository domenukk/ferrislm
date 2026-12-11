// verification-level: V5
#![forbid(unsafe_code)]
//! `L181.A` V5 integration verification for `flm-cli`:
//! 1. Single-canonical `fit_planner` config keys, CLI flags, and env-var constants (`flm_config::schema::fit_settings`),
//!    rejecting retired synonym flags (`--context-len`, `--memory-ceiling`, `--draft`, etc.) across CLI entrypoints.
//! 2. Shared `session_bootstrap` helpers across `cmd/{chat,agent,run}`.
//! 3. Aligned `flm init` checkpoint validation (`.safetensors`, `.gguf` files/dirs, `model_spec.json`)
//!    and Flutter-aligned `Class R` (`8 GiB` VRAM / `12 GiB` RAM) + `evaluate_model_fitness` tier selection.

use std::{fs, path::Path};

use flm_agent::{MODEL_ID_EDGE0_8B, MODEL_ID_EDGE0_35B};
use flm_cli::{
    HardwareCompatibilityBadge, InitArgs, OnboardingPathway,
    backend::{BackendKind, CliFitOverrides, apply_cli_fit_args_onto, compute_fit_plan_for_model},
    cmd::{
        chat::{resolve_cli_workdir_and_config, saturate_cli_max_tokens_u32},
        init::{
            CHECKPOINT_CONFIG_JSON, CHECKPOINT_MODEL_SPEC_JSON, CHECKPOINT_SINGLE_SAFETENSORS,
            GGUF_MAGIC_BYTES, InitHardwareCapabilities,
            evaluate_official_model_compatibility_for_hardware, validate_local_checkpoint_dir,
        },
        run::parse_speculative_draft_flags_from_slice,
    },
    run_init,
};
use flm_common::{ByteSize, constants::GIB};
use flm_config::{
    FlmConfig, MemoryCoexistenceMode,
    schema::{
        CanonicalFitSettings, ENV_FIT_BATCH_SIZE, ENV_FIT_LEAVE_FREE_RAM, ENV_FIT_MAX_CONTEXT,
        ENV_FIT_MAX_RAM, ENV_FIT_MEMORY_MODE, ENV_FIT_MODEL_DRAFT, FLAG_FIT_BATCH_SIZE,
        FLAG_FIT_CTX_SIZE, FLAG_FIT_LEAVE_FREE_RAM, FLAG_FIT_MAX_RAM, FLAG_FIT_MEMORY_MODE,
        FLAG_FIT_MODEL_DRAFT,
    },
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn write_valid_gguf_stub(path: &Path) -> Result<(), std::io::Error> {
    let mut bytes = Vec::with_capacity(32);
    bytes.extend_from_slice(GGUF_MAGIC_BYTES);
    bytes.extend_from_slice(&3_u32.to_le_bytes());
    bytes.resize(32, 0_u8);
    fs::write(path, bytes)
}

#[test]
fn fit_planner_enforces_single_canonical_env_and_cli_keys_and_reconciles_flm_config() -> TestResult
{
    // Verify canonical env-var names are exact single-SSOT constants.
    assert_eq!(ENV_FIT_MAX_CONTEXT, "FLM_MAX_CONTEXT");
    assert_eq!(ENV_FIT_BATCH_SIZE, "FLM_BATCH_SIZE");
    assert_eq!(ENV_FIT_MAX_RAM, "FLM_MAX_RAM");
    assert_eq!(ENV_FIT_LEAVE_FREE_RAM, "FLM_LEAVE_FREE_RAM");
    assert_eq!(ENV_FIT_MEMORY_MODE, "FLM_MEMORY_MODE");
    assert_eq!(ENV_FIT_MODEL_DRAFT, "FLM_MODEL_DRAFT");

    // Retired synonym CLI flags MUST be ignored by apply_cli_fit_args_onto and parse_speculative_draft_flags_from_slice!
    let retired_synonym_args: Vec<String> = [
        "flm",
        "--context-len",
        "8192",
        "--max-context=16384",
        "-c",
        "4096",
        "-b",
        "512",
        "--memory-ceiling",
        "12G",
        "--ram-limit=10G",
        "--host-reserve",
        "2G",
        "--coexistence=shared",
        "--draft",
        "/tmp/retired_draft",
        "-md",
        "/tmp/retired_md",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    let mut overrides_from_synonyms = CliFitOverrides::default();
    apply_cli_fit_args_onto(&mut overrides_from_synonyms, &retired_synonym_args);
    assert_eq!(overrides_from_synonyms, CliFitOverrides::default());

    let draft_from_synonyms = parse_speculative_draft_flags_from_slice(&retired_synonym_args);
    assert_eq!(draft_from_synonyms.draft_model, None);

    // Canonical CLI flags MUST populate every override cleanly!
    let canonical_args: Vec<String> = [
        "flm",
        FLAG_FIT_CTX_SIZE,
        "16384",
        FLAG_FIT_BATCH_SIZE,
        "1024",
        FLAG_FIT_MAX_RAM,
        "12GiB",
        FLAG_FIT_LEAVE_FREE_RAM,
        "3GiB",
        FLAG_FIT_MEMORY_MODE,
        "coexist_friendly",
        FLAG_FIT_MODEL_DRAFT,
        "models/qwen3.5-0.8b",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    let mut canonical_overrides = CliFitOverrides::default();
    apply_cli_fit_args_onto(&mut canonical_overrides, &canonical_args);
    assert_eq!(canonical_overrides.explicit_context, Some(16_384));
    assert_eq!(canonical_overrides.explicit_batch, Some(1_024));
    assert_eq!(canonical_overrides.memory_ceiling.as_deref(), Some("12GiB"));
    assert_eq!(canonical_overrides.leave_free_ram.as_deref(), Some("3GiB"));
    assert_eq!(
        canonical_overrides.memory_mode,
        Some(MemoryCoexistenceMode::CoexistFriendly)
    );
    assert_eq!(
        canonical_overrides
            .draft_model
            .as_deref()
            .and_then(|p| p.to_str()),
        Some("models/qwen3.5-0.8b")
    );
    let parsed_draft = parse_speculative_draft_flags_from_slice(&canonical_args);
    assert_eq!(
        parsed_draft.draft_model.as_deref().and_then(Path::to_str),
        Some("models/qwen3.5-0.8b")
    );

    // CanonicalFitSettings::resolve reconciles FlmConfig + CLI overrides and rejects malformed sizes!
    let mut cfg = FlmConfig::default();
    cfg.backends.local.max_context = Some(8_192);
    cfg.memory.max_total_bytes = Some(ByteSize::gib(16));
    cfg.memory.host_reserve_bytes = Some(ByteSize::gib(2));
    cfg.memory.mode = Some(MemoryCoexistenceMode::MaxPerformance);
    cfg.speculative.draft_model = Some("models/default-draft".to_owned());

    let from_cfg = CanonicalFitSettings::resolve(&cfg, None, None, None, None, None, None)?;
    assert_eq!(from_cfg.max_context, Some(8_192));
    assert_eq!(from_cfg.max_total_bytes, Some(ByteSize::gib(16)));
    assert_eq!(from_cfg.host_reserve_bytes, Some(ByteSize::gib(2)));
    assert_eq!(from_cfg.mode, MemoryCoexistenceMode::MaxPerformance);
    assert_eq!(
        from_cfg.draft_model.as_deref().and_then(|p| p.to_str()),
        Some("models/default-draft")
    );

    let overridden = canonical_overrides.resolve_canonical(&cfg)?;
    assert_eq!(overridden.max_context, Some(16_384));
    assert_eq!(overridden.batch_size, Some(1_024));
    assert_eq!(overridden.max_total_bytes, Some(ByteSize::gib(12)));
    assert_eq!(overridden.host_reserve_bytes, Some(ByteSize::gib(3)));
    assert_eq!(overridden.mode, MemoryCoexistenceMode::CoexistFriendly);

    assert!(
        CanonicalFitSettings::resolve(&cfg, None, None, Some("not_a_size"), None, None, None)
            .is_err(),
        "malformed max_ram must fail loudly"
    );

    // Subprocess CLI gate: main.rs must reject retired synonym flags on `flm {run,chat,agent}`
    // AND under `--fit-print` with a non-zero exit status and stderr naming the canonical flag.
    let flm_bin = env!("CARGO_BIN_EXE_flm");
    let model_fixture = flm_testkit::tiny::TinyBailingSpec {
        vocab_size: 256,
        hidden_size: 64,
        intermediate_size: 128,
        num_layers: 2,
        num_experts: 8,
        ..Default::default()
    };
    let tmp_cli = tempfile::tempdir()?;
    model_fixture.create_in_dir(tmp_cli.path())?;
    let cfg_path = tmp_cli.path().join("config.json");
    let mut cfg_val: serde_json::Value = serde_json::from_slice(&fs::read(&cfg_path)?)?;
    cfg_val["max_position_embeddings"] = serde_json::Value::from(4096_u64);
    fs::write(&cfg_path, serde_json::to_string_pretty(&cfg_val)?)?;

    let retired_cases: &[(&[&str], &str)] = &[
        (&["--context-len=512"], FLAG_FIT_CTX_SIZE),
        (&["--context-len", "512"], FLAG_FIT_CTX_SIZE),
        (&["--max-context", "1024"], FLAG_FIT_CTX_SIZE),
        (&["--max-context=1024"], FLAG_FIT_CTX_SIZE),
        (&["--memory-ceiling", "1B"], FLAG_FIT_MAX_RAM),
        (&["--memory-ceiling=1B"], FLAG_FIT_MAX_RAM),
        (&["--prefill-chunk", "256"], FLAG_FIT_BATCH_SIZE),
        (&["--prefill-chunk=256"], FLAG_FIT_BATCH_SIZE),
        (&["--draft", "path"], FLAG_FIT_MODEL_DRAFT),
        (&["--draft=path"], FLAG_FIT_MODEL_DRAFT),
    ];

    for subcmd in ["run", "chat", "agent"] {
        for &(bad_args, expected_canonical) in retired_cases {
            let out = std::process::Command::new(flm_bin)
                .arg(subcmd)
                .arg(tmp_cli.path())
                .args(bad_args)
                .output()?;
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                !out.status.success(),
                "retired synonym {bad_args:?} on `flm {subcmd}` must fail, got status {:?}",
                out.status
            );
            assert!(
                stderr.contains(expected_canonical),
                "stderr for `flm {subcmd}` {bad_args:?} must name canonical `{expected_canonical}`, got: {stderr}"
            );
        }
    }

    for &(bad_args, expected_canonical) in retired_cases {
        let fit_synonym_out = std::process::Command::new(flm_bin)
            .arg("run")
            .arg(tmp_cli.path())
            .args(["--backend", "cpu", "--fit-print"])
            .args(bad_args)
            .output()?;
        let stderr = String::from_utf8_lossy(&fit_synonym_out.stderr);
        assert!(
            !fit_synonym_out.status.success(),
            "`--fit-print` with retired synonym {bad_args:?} must fail, got status {:?} (stdout: {})",
            fit_synonym_out.status,
            String::from_utf8_lossy(&fit_synonym_out.stdout)
        );
        assert!(
            !stderr.trim().is_empty() && stderr.contains(expected_canonical),
            "`--fit-print` stderr for {bad_args:?} must name canonical `{expected_canonical}`, got: {stderr}"
        );
    }

    let fit_canonical_out = std::process::Command::new(flm_bin)
        .arg("run")
        .arg(tmp_cli.path())
        .args([
            "--backend",
            "cpu",
            "--fit-print",
            "--json",
            "--ctx-size=512",
        ])
        .output()?;
    assert!(fit_canonical_out.status.success());
    let fit_canonical_json: serde_json::Value = serde_json::from_slice(&fit_canonical_out.stdout)?;
    assert_eq!(
        fit_canonical_json
            .get("context_len")
            .and_then(serde_json::Value::as_u64),
        Some(512),
        "canonical --ctx-size=512 must set context_len=512"
    );

    Ok(())
}

#[test]
fn fit_print_preserves_model_dir_after_boolean_flags() -> TestResult {
    let flm_bin = env!("CARGO_BIN_EXE_flm");
    let model_fixture = flm_testkit::tiny::TinyBailingSpec {
        vocab_size: 256,
        hidden_size: 64,
        intermediate_size: 128,
        num_layers: 2,
        num_experts: 8,
        ..Default::default()
    };
    let tiny_model_dir = tempfile::tempdir()?;
    model_fixture.create_in_dir(tiny_model_dir.path())?;
    let cfg_path = tiny_model_dir.path().join("config.json");
    let mut cfg_val: serde_json::Value = serde_json::from_slice(&fs::read(&cfg_path)?)?;
    cfg_val["max_position_embeddings"] = serde_json::Value::from(4096_u64);
    fs::write(&cfg_path, serde_json::to_string_pretty(&cfg_val)?)?;

    let (expected_plan, _) = compute_fit_plan_for_model(
        tiny_model_dir.path(),
        None,
        BackendKind::Cpu,
        None,
        None,
        None,
        None,
    )?;
    assert_eq!(expected_plan.context_len, 4096);

    // Run from an empty working directory with an isolated empty store-dir so swallowing
    // `<tiny_model_dir>` after `-q` onto default `.` cannot accidentally resolve another model.
    let empty_cwd = tempfile::tempdir()?;
    let empty_store = tempfile::tempdir()?;

    let quiet_text_out = std::process::Command::new(flm_bin)
        .current_dir(empty_cwd.path())
        .arg("run")
        .arg("-q")
        .arg(tiny_model_dir.path())
        .arg("--store-dir")
        .arg(empty_store.path())
        .args(["--backend", "cpu", "--fit-print"])
        .output()?;
    assert!(
        quiet_text_out.status.success(),
        "`flm run -q <tiny_model_dir> --backend cpu --fit-print` must exit 0, stderr: {}",
        String::from_utf8_lossy(&quiet_text_out.stderr)
    );
    let quiet_stdout = String::from_utf8(quiet_text_out.stdout)?;
    assert!(
        quiet_stdout.contains("FitPlan:") && quiet_stdout.contains("ctx=4096"),
        "expected FitPlan summary with ctx=4096 for <tiny_model_dir>, got: {quiet_stdout}"
    );

    let quiet_json_out = std::process::Command::new(flm_bin)
        .current_dir(empty_cwd.path())
        .arg("run")
        .arg("-q")
        .arg(tiny_model_dir.path())
        .arg("--store-dir")
        .arg(empty_store.path())
        .args(["--backend", "cpu", "--fit-print", "--json"])
        .output()?;
    assert!(
        quiet_json_out.status.success(),
        "`flm run -q <tiny_model_dir> --backend cpu --fit-print --json` must exit 0, stderr: {}",
        String::from_utf8_lossy(&quiet_json_out.stderr)
    );
    let quiet_plan_json: serde_json::Value = serde_json::from_slice(&quiet_json_out.stdout)?;
    assert_eq!(
        quiet_plan_json
            .get("context_len")
            .and_then(serde_json::Value::as_u64),
        Some(4096)
    );
    assert_eq!(
        quiet_plan_json
            .get("total_planned_bytes")
            .and_then(serde_json::Value::as_u64),
        Some(expected_plan.total_planned_bytes),
        "`-q <tiny_model_dir>` must plan <tiny_model_dir> exact byte budget"
    );

    Ok(())
}

#[test]
fn init_validates_safetensors_gguf_and_model_spec_and_aligns_hardware_tiers() -> TestResult {
    let tmp = tempfile::tempdir()?;

    // 0. Shared session_bootstrap workdir + config loader helper
    let workdir = tmp.path().join("workspace_boot");
    fs::create_dir_all(&workdir)?;
    let (resolved_wd, _loaded_cfg) = resolve_cli_workdir_and_config(Some(&workdir), None)?;
    assert_eq!(resolved_wd, workdir);
    assert_eq!(saturate_cli_max_tokens_u32(4096), 4096);

    // 1. Pathway 3 checkpoint formats: standalone .gguf, dir with .gguf, dir with model_spec.json + sharded safetensors
    let standalone_gguf = tmp.path().join("qwen3-4b-q4_k_m.gguf");
    write_valid_gguf_stub(&standalone_gguf)?;
    validate_local_checkpoint_dir(&standalone_gguf)?;
    let cfg_gguf_file = tmp.path().join("agent_gguf_file.toml");
    let rep_gguf_file = run_init(&InitArgs {
        pathway: OnboardingPathway::LocalCheckpoint {
            checkpoint_dir: standalone_gguf.clone(),
        },
        config_path: cfg_gguf_file,
        json_output: false,
    })?;
    assert_eq!(
        rep_gguf_file.configured_model,
        standalone_gguf.display().to_string()
    );

    let gguf_dir = tmp.path().join("gguf_model_dir");
    fs::create_dir_all(&gguf_dir)?;
    write_valid_gguf_stub(&gguf_dir.join("weights.gguf"))?;
    validate_local_checkpoint_dir(&gguf_dir)?;

    let spec_sharded_dir = tmp.path().join("spec_sharded_dir");
    fs::create_dir_all(&spec_sharded_dir)?;
    fs::write(
        spec_sharded_dir.join(CHECKPOINT_MODEL_SPEC_JSON),
        r#"{"arch":"qwen3","hidden_size":2048}"#,
    )?;
    fs::write(
        spec_sharded_dir.join("model-00001-of-00002.safetensors"),
        b"safetensors_shard_1",
    )?;
    validate_local_checkpoint_dir(&spec_sharded_dir)?;

    // Reject corrupted GGUF magic and empty safetensors!
    let bad_gguf = tmp.path().join("corrupt.gguf");
    fs::write(&bad_gguf, b"NOPE_NOT_GGUF")?;
    assert!(validate_local_checkpoint_dir(&bad_gguf).is_err());

    let empty_st_dir = tmp.path().join("empty_st_dir");
    fs::create_dir_all(&empty_st_dir)?;
    fs::write(empty_st_dir.join(CHECKPOINT_CONFIG_JSON), "{}")?;
    fs::write(empty_st_dir.join(CHECKPOINT_SINGLE_SAFETENSORS), b"")?;
    assert!(validate_local_checkpoint_dir(&empty_st_dir).is_err());

    // 2. Pathway 1 hardware tier alignment with Flutter Class R / Class S model fitness:
    // Discrete 8 GiB VRAM GPU with only 4 GiB free system RAM -> Class R resident fits edge0-8b!
    let discrete_8gib_vram = InitHardwareCapabilities {
        available_ram_bytes: 4 * GIB,
        available_vram_bytes: 8 * GIB,
        has_gpu_compute: true,
        unified_memory: false,
    };
    let (badge_vram, model_vram) =
        evaluate_official_model_compatibility_for_hardware(&discrete_8gib_vram, None);
    assert_eq!(badge_vram, HardwareCompatibilityBadge::RecommendedEdge08B);
    assert_eq!(model_vram, MODEL_ID_EDGE0_8B);

    // 16 GiB RAM -> ReadyForEdge035BAnd8B + edge0-35b
    let high_ram = InitHardwareCapabilities::from_ram_bytes(16 * GIB);
    let (badge_high, model_high) =
        evaluate_official_model_compatibility_for_hardware(&high_ram, None);
    assert_eq!(
        badge_high,
        HardwareCompatibilityBadge::ReadyForEdge035BAnd8B
    );
    assert_eq!(model_high, MODEL_ID_EDGE0_35B);

    // 3.5 GiB RAM (0 VRAM) -> edge0-8b is OOM, qwen3.5-4b or smaller selected under LowMemoryConstrained
    let mid_constrained = InitHardwareCapabilities::from_ram_bytes(4 * GIB);
    let (badge_mid, model_mid) =
        evaluate_official_model_compatibility_for_hardware(&mid_constrained, None);
    assert_eq!(badge_mid, HardwareCompatibilityBadge::LowMemoryConstrained);
    assert_eq!(model_mid, flm_get::constants::SHORT_ALIAS_QWEN35_4B);

    // 1.5 GiB ultra-constrained RAM -> qwen3.5-4b and 2b are OOM, selects qwen3.5-0.8b!
    let ultra_constrained = InitHardwareCapabilities::from_ram_bytes((3 * GIB).div_euclid(2));
    let (badge_ultra, model_ultra) = evaluate_official_model_compatibility_for_hardware(
        &ultra_constrained,
        Some(MODEL_ID_EDGE0_35B),
    );
    assert_eq!(
        badge_ultra,
        HardwareCompatibilityBadge::LowMemoryConstrained
    );
    assert_eq!(model_ultra, flm_get::constants::SHORT_ALIAS_QWEN35_0_8B);

    // Pathway 1 with explicit RAM override routes through `evaluate_official_model_compatibility`
    let cfg_ram_override = tmp.path().join("agent_ram_override.toml");
    let rep_ram_override = run_init(&InitArgs {
        pathway: OnboardingPathway::OfficialFlm {
            preferred_model: None,
            override_available_ram_bytes: Some(16 * GIB),
        },
        config_path: cfg_ram_override,
        json_output: false,
    })?;
    assert_eq!(
        rep_ram_override.hardware_badge,
        Some(HardwareCompatibilityBadge::ReadyForEdge035BAnd8B)
    );
    assert_eq!(rep_ram_override.configured_model, MODEL_ID_EDGE0_35B);

    Ok(())
}
