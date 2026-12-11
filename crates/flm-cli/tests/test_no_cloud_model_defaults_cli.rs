// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests verifying that CLI remote provider resolution and `flm init --pathway 4`
//! fail loudly when no model identifier is supplied, and succeed when an explicit model is configured.

use std::{path::Path, process::Command};

use flm_cli::cmd::{
    InitArgs, OnboardingPathway, RemoteProviderPreset, chat::resolve_remote_backend_from_params,
    run_init,
};
use flm_config::FlmConfig;

#[test]
fn test_cli_remote_provider_without_model_fails_loudly_and_explicit_model_succeeds() {
    let empty_cfg = FlmConfig::default();

    for provider in [
        "gemini",
        "openai",
        "anthropic",
        "openrouter",
        "deepseek",
        "groq",
    ] {
        let res = resolve_remote_backend_from_params(
            Path::new("."),
            Some(provider),
            Some("test-key"),
            None,
            None,
            &empty_cfg,
        );
        let err = match res {
            Ok(_) => panic!("--provider {provider} without --remote-model must fail loudly"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("--remote-model") && err.contains("default_model"),
            "error for `{provider}` must guide user to `--remote-model` or `default_model`: {err}"
        );
    }

    // Configured `[[backends.remote]]` in `agent.toml` without `default_model` / `models` also fails loudly at parse AND resolution time.
    let incomplete_toml_err = FlmConfig::from_toml(
        r#"
schema_version = 1
[routing]
default = "gemini"

[[backends.remote]]
id = "gemini"
provider = "gemini"
api_key = "AQ.test"
"#,
    )
    .expect_err("incomplete remote toml without default_model must fail loudly");
    assert!(
        incomplete_toml_err.to_string().contains("default_model"),
        "expected default_model validation error, got: {incomplete_toml_err}"
    );

    let mut incomplete_cfg = FlmConfig::default();
    incomplete_cfg.routing.default = "gemini".to_owned();
    incomplete_cfg
        .backends
        .remote
        .push(flm_config::RemoteBackendConfig {
            id: "gemini".to_owned(),
            provider: Some("gemini".to_owned()),
            endpoint: String::new(),
            api_key_ref: None,
            api_key: Some("AQ.test".to_owned()),
            default_model: None,
            models: Vec::new(),
            max_concurrent_runs: None,
        });
    let toml_missing_err = match resolve_remote_backend_from_params(
        Path::new("./models/nonexistent"),
        None,
        None,
        None,
        None,
        &incomplete_cfg,
    ) {
        Ok(_) => panic!("remote backend without default_model must fail loudly"),
        Err(e) => e.to_string(),
    };
    assert!(
        !toml_missing_err.is_empty(),
        "remote backend in agent.toml without default_model must fail loudly"
    );

    // Explicit `--remote-model` on CLI succeeds.
    let (_, cli_summary) = resolve_remote_backend_from_params(
        Path::new("."),
        Some("gemini"),
        Some("AQ.test"),
        None,
        Some("explicit-cli-model"),
        &empty_cfg,
    )
    .expect("explicit --remote-model must succeed")
    .expect("must resolve Some remote backend");
    assert!(
        cli_summary.contains("model: explicit-cli-model"),
        "{cli_summary}"
    );

    // Explicit `default_model` in `agent.toml` succeeds without `--remote-model`.
    let explicit_toml_cfg = FlmConfig::from_toml(
        r#"
schema_version = 1
[routing]
default = "gemini"

[[backends.remote]]
id = "gemini"
provider = "gemini"
api_key = "AQ.test"
default_model = "explicit-toml-model"
"#,
    )
    .expect("parse explicit remote toml");
    let (_, toml_summary) = resolve_remote_backend_from_params(
        Path::new("./models/nonexistent"),
        None,
        None,
        None,
        None,
        &explicit_toml_cfg,
    )
    .expect("explicit default_model in agent.toml must succeed")
    .expect("must resolve Some remote backend");
    assert!(
        toml_summary.contains("model: explicit-toml-model"),
        "{toml_summary}"
    );
}

#[test]
fn test_cli_init_pathway_4_requires_explicit_model() {
    let temp = tempfile::tempdir().expect("tempdir");
    let out_path = temp.path().join("agent.toml");

    let empty_err = run_init(&InitArgs {
        pathway: OnboardingPathway::RemoteServer {
            provider: RemoteProviderPreset::Openai,
            endpoint_url: None,
            api_key_env: None,
            remote_model: String::new(),
        },
        config_path: out_path.clone(),
        json_output: false,
    })
    .expect_err("Pathway 4 with empty remote_model must fail loudly");
    assert!(empty_err.to_string().contains("remote_model"));

    let flm_bin = env!("CARGO_BIN_EXE_flm");
    let missing_out = Command::new(flm_bin)
        .args([
            "init",
            "--pathway",
            "4",
            "--provider",
            "openai",
            "--config-out",
            out_path.to_str().expect("utf-8 path"),
        ])
        .output()
        .expect("spawn flm init --pathway 4 without --model");
    assert!(
        !missing_out.status.success(),
        "`flm init --pathway 4` without `--model` must fail loudly"
    );
    let stderr = String::from_utf8_lossy(&missing_out.stderr);
    assert!(
        stderr.contains("--model"),
        "expected `--model` guidance on stderr, got: {stderr}"
    );

    let explicit_out = Command::new(flm_bin)
        .args([
            "init",
            "--pathway",
            "4",
            "--provider",
            "openai",
            "--model",
            "explicit-user-model",
            "--config-out",
            out_path.to_str().expect("utf-8 path"),
        ])
        .output()
        .expect("spawn flm init --pathway 4 with explicit --model");
    assert!(
        explicit_out.status.success(),
        "`flm init --pathway 4 --model explicit-user-model` must succeed: {}",
        String::from_utf8_lossy(&explicit_out.stderr)
    );
}
