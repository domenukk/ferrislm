// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L84.A.3`: every `flm init` pathway writes an `agent.toml` that
//! [`ConfigLoader`] loads, both as the user layer and through workspace discovery (the default
//! `flm init` writes `./agent.toml`, which the next `flm` run in that directory picks up).
#![cfg(test)]

use std::{
    fs,
    path::{Path, PathBuf},
};

use flm_cli::{
    HardwareCompatibilityBadge, InitArgs, InitOnboardingReport, OnboardingPathway,
    RemoteProviderPreset, run_init,
};
use flm_config::{
    ConfigError, ConfigLayer, ConfigLoader, LayerPaths, RemoteProviderKind, ResolvedConfig,
    RoutingConfig, SecretRef,
};

/// 16 GiB of host RAM: enough for `edge0-35b` in Pathway 1.
const SIXTEEN_GIB: u64 = 16 * 1024 * 1024 * 1024;
/// User-layer file name; deliberately not `agent.toml` so workspace discovery cannot re-merge it.
const USER_LAYER_FILE_NAME: &str = "init_user_agent.toml";
/// Workspace directory without any discoverable configuration.
const EMPTY_WORKDIR_NAME: &str = "empty-workspace";
/// Project directory for the workspace-discovery scenario (`flm init` default output).
const PROJECT_DIR_NAME: &str = "project";
/// Default output file name of `flm init`.
const AGENT_TOML_FILE_NAME: &str = "agent.toml";
/// Table that `FlmConfig` (`deny_unknown_fields`) rejects; must never be emitted again.
const LEGACY_ONBOARDING_TABLE: &str = "[onboarding]";
/// Every remote preset of Pathway 4.
const ALL_REMOTE_PRESETS: [RemoteProviderPreset; 5] = [
    RemoteProviderPreset::FlmServe,
    RemoteProviderPreset::Openai,
    RemoteProviderPreset::Anthropic,
    RemoteProviderPreset::Gemini,
    RemoteProviderPreset::Ollama,
];
#[cfg(unix)]
const WEIRD_CHECKPOINT_DIR_NAME: &str = r#"we"ird\model"#;
#[cfg(not(unix))]
const WEIRD_CHECKPOINT_DIR_NAME: &str = "weird'model path with spaces";

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Temporary layout: the generated file plus an empty workspace directory.
struct InitFixture {
    _temp: tempfile::TempDir,
    config_path: PathBuf,
    workdir: PathBuf,
}

impl InitFixture {
    fn new() -> Result<Self, std::io::Error> {
        let temp = tempfile::tempdir()?;
        let config_path = temp.path().join(USER_LAYER_FILE_NAME);
        let workdir = temp.path().join(EMPTY_WORKDIR_NAME);
        fs::create_dir_all(&workdir)?;
        Ok(Self {
            _temp: temp,
            config_path,
            workdir,
        })
    }

    fn run(&self, pathway: OnboardingPathway) -> flm_common::Result<InitOnboardingReport> {
        run_init(&InitArgs {
            pathway,
            config_path: self.config_path.clone(),
            json_output: false,
        })
    }

    fn written(&self) -> Result<String, std::io::Error> {
        fs::read_to_string(&self.config_path)
    }

    /// Loads the generated file as the user layer through the full precedence chain.
    fn load(&self) -> Result<ResolvedConfig, ConfigError> {
        ConfigLoader::from_layer_paths(LayerPaths::user_only(self.config_path.clone()))
            .with_env_prefix(None)
            .with_workdir(self.workdir.clone())
            .load()
    }

    /// Runs `pathway`, asserts the legacy table is gone and returns the loaded configuration.
    fn run_and_load(
        &self,
        pathway: OnboardingPathway,
    ) -> Result<ResolvedConfig, Box<dyn std::error::Error>> {
        self.run(pathway)?;
        let written = self.written()?;
        assert!(
            !written.contains(LEGACY_ONBOARDING_TABLE),
            "generated file must not contain `{LEGACY_ONBOARDING_TABLE}`:\n{written}"
        );
        Ok(self.load()?)
    }
}

/// Writes a minimal valid checkpoint directory (`config.json` + `model.safetensors`).
fn write_checkpoint_dir(dir: &Path) -> Result<(), std::io::Error> {
    fs::create_dir_all(dir)?;
    fs::write(dir.join(flm_cli::cmd::init::CHECKPOINT_CONFIG_JSON), "{}")?;
    fs::write(
        dir.join(flm_cli::cmd::init::CHECKPOINT_SINGLE_SAFETENSORS),
        b"header",
    )?;
    Ok(())
}

fn local_routing_target() -> String {
    RoutingConfig::default().default
}

#[test]
fn test_pathway_1_official_model_output_loads() -> TestResult {
    let fixture = InitFixture::new()?;
    let resolved = fixture.run_and_load(OnboardingPathway::OfficialFlm {
        preferred_model: Some(flm_agent::MODEL_ID_EDGE0_35B.to_owned()),
        override_available_ram_bytes: Some(SIXTEEN_GIB),
    })?;

    assert_eq!(
        resolved.config.backends.local.default_model.as_deref(),
        Some(flm_agent::MODEL_ID_EDGE0_35B)
    );
    assert!(resolved.config.backends.local.enabled);
    assert_eq!(resolved.config.routing.default, local_routing_target());
    assert_eq!(
        resolved
            .provenance
            .layer_for("backends.local.default_model"),
        ConfigLayer::User
    );
    let written = fixture.written()?;
    assert!(
        written.contains(HardwareCompatibilityBadge::ReadyForEdge035BAnd8B.as_str()),
        "hardware badge must be kept as a comment:\n{written}"
    );
    Ok(())
}

#[test]
fn test_pathway_1_default_output_is_discovered_as_workspace_layer() -> TestResult {
    let temp = tempfile::tempdir()?;
    let project = temp.path().join(PROJECT_DIR_NAME);
    fs::create_dir_all(&project)?;
    let config_path = project.join(AGENT_TOML_FILE_NAME);
    let report = run_init(&InitArgs {
        pathway: OnboardingPathway::OfficialFlm {
            preferred_model: None,
            override_available_ram_bytes: Some(SIXTEEN_GIB),
        },
        config_path: config_path.clone(),
        json_output: true,
    })?;
    assert_eq!(report.config_path, config_path);

    let resolved = ConfigLoader::from_layer_paths(LayerPaths {
        system: None,
        user: None,
        workspace: None,
    })
    .with_env_prefix(None)
    .with_workdir(project)
    .with_workspace_trusted(true)
    .load()?;
    assert_eq!(
        resolved.config.backends.local.default_model.as_deref(),
        Some(flm_agent::MODEL_ID_EDGE0_35B)
    );
    assert_eq!(
        resolved
            .provenance
            .layer_for("backends.local.default_model"),
        ConfigLayer::Workspace
    );
    Ok(())
}

#[test]
fn test_pathway_2_huggingface_output_loads_with_and_without_revision() -> TestResult {
    let fixture = InitFixture::new()?;
    let resolved = fixture.run_and_load(OnboardingPathway::CustomHuggingFace {
        repo_or_url: "https://huggingface.co/custom-org/custom-moe/tree/main".to_owned(),
        revision: Some("v1.2".to_owned()),
    })?;
    assert_eq!(
        resolved.config.backends.local.default_model.as_deref(),
        Some("custom-org/custom-moe@v1.2")
    );
    assert_eq!(resolved.config.routing.default, local_routing_target());

    let resolved = fixture.run_and_load(OnboardingPathway::CustomHuggingFace {
        repo_or_url: "custom-org/custom-moe".to_owned(),
        revision: None,
    })?;
    assert_eq!(
        resolved.config.backends.local.default_model.as_deref(),
        Some("custom-org/custom-moe")
    );
    Ok(())
}

#[test]
fn test_pathway_3_local_checkpoint_output_loads() -> TestResult {
    let fixture = InitFixture::new()?;
    let checkpoint_dir = fixture.workdir.join("my_local_model");
    write_checkpoint_dir(&checkpoint_dir)?;

    let resolved = fixture.run_and_load(OnboardingPathway::LocalCheckpoint {
        checkpoint_dir: checkpoint_dir.clone(),
    })?;
    assert_eq!(
        resolved.config.backends.local.model_path.as_deref(),
        Some(checkpoint_dir.display().to_string().as_str())
    );
    assert_eq!(resolved.config.backends.local.default_model, None);
    assert_eq!(resolved.config.routing.default, local_routing_target());
    Ok(())
}

#[test]
fn test_pathway_3_escapes_toml_special_characters_in_checkpoint_path() -> TestResult {
    let fixture = InitFixture::new()?;
    let checkpoint_dir = fixture.workdir.join(WEIRD_CHECKPOINT_DIR_NAME);
    write_checkpoint_dir(&checkpoint_dir)?;

    let resolved = fixture.run_and_load(OnboardingPathway::LocalCheckpoint {
        checkpoint_dir: checkpoint_dir.clone(),
    })?;
    assert_eq!(
        resolved.config.backends.local.model_path.as_deref(),
        Some(checkpoint_dir.display().to_string().as_str())
    );
    Ok(())
}

#[test]
fn test_pathway_4_remote_server_output_loads() -> TestResult {
    let fixture = InitFixture::new()?;
    let resolved = fixture.run_and_load(OnboardingPathway::RemoteServer {
        provider: RemoteProviderPreset::FlmServe,
        endpoint_url: Some("http://192.168.1.50:8080/v1".to_owned()),
        api_key_env: Some("FLM_CLUSTER_TOKEN".to_owned()),
        remote_model: flm_agent::MODEL_ID_EDGE0_35B.to_owned(),
    })?;

    let remote = &resolved.config.backends.remote;
    assert_eq!(remote.len(), 1, "exactly one remote backend: {remote:?}");
    let backend = remote.first().ok_or("remote backend missing")?;
    assert_eq!(backend.id, RemoteProviderPreset::FlmServe.as_str());
    assert_eq!(
        backend.provider.as_deref(),
        Some(RemoteProviderKind::FlmServe.as_str())
    );
    assert_eq!(
        backend.resolved_provider_kind(),
        RemoteProviderKind::FlmServe
    );
    assert_eq!(backend.endpoint, "http://192.168.1.50:8080/v1");
    assert_eq!(
        backend.api_key_ref,
        Some(SecretRef::env("FLM_CLUSTER_TOKEN"))
    );
    assert_eq!(backend.api_key, None, "raw secrets must never be written");
    assert_eq!(
        backend.default_model.as_deref(),
        Some(flm_agent::MODEL_ID_EDGE0_35B)
    );
    assert_eq!(
        resolved.config.routing.default,
        RemoteProviderPreset::FlmServe.as_str()
    );
    assert_eq!(
        resolved.provenance.layer_for("backends.remote"),
        ConfigLayer::User
    );
    Ok(())
}

#[test]
fn test_pathway_4_every_preset_default_endpoint_loads() -> TestResult {
    let fixture = InitFixture::new()?;
    for preset in ALL_REMOTE_PRESETS {
        let resolved = fixture.run_and_load(OnboardingPathway::RemoteServer {
            provider: preset,
            endpoint_url: None,
            api_key_env: None,
            remote_model: "remote-model".to_owned(),
        })?;
        let backend = resolved
            .config
            .backends
            .remote
            .first()
            .ok_or_else(|| format!("remote backend missing for {preset:?}"))?;
        assert_eq!(backend.id, preset.as_str());
        assert_eq!(backend.endpoint, preset.default_endpoint_url());
        assert_eq!(
            backend.api_key_ref,
            Some(SecretRef::env(preset.default_api_key_env()))
        );
        assert_eq!(resolved.config.routing.default, preset.as_str());
    }
    Ok(())
}
