// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `flm config set session.autoresume` and CLI `flm chat --resume` (`L69.E.4`).
#![cfg(test)]

use std::path::PathBuf;

use flm_cli::{
    backend::BackendKind,
    cmd::{ChatArgs, ConfigSubcommand, run_chat, run_config_command_with_loader},
};
use flm_config::{AutoresumePolicy, ConfigLoader, store::LayerPaths};

#[test]
fn test_cli_config_set_autoresume_policies() {
    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let config_path = temp_dir.path().join("agent.toml");

    let policies = &[
        ("continue_output", AutoresumePolicy::ContinueOutput),
        ("restore_view", AutoresumePolicy::RestoreView),
        ("resume_prompt", AutoresumePolicy::ResumePrompt),
        ("off", AutoresumePolicy::Off),
    ];

    for (policy_str, expected_policy) in policies {
        // Run: flm config set session.autoresume <policy>
        let cmd = ConfigSubcommand::Set {
            key: "session.autoresume".to_owned(),
            value: (*policy_str).to_owned(),
        };
        let loader = ConfigLoader::from_layer_paths(LayerPaths::user_only(config_path.clone()));
        let res = run_config_command_with_loader(&cmd, loader);
        assert!(
            res.is_ok(),
            "Setting session.autoresume={policy_str} must succeed: {res:?}"
        );

        // Verify with ConfigLoader
        let verify_loader =
            ConfigLoader::from_layer_paths(LayerPaths::user_only(config_path.clone()));
        let loaded_snapshot = verify_loader.load().expect("load persisted config");
        assert_eq!(
            loaded_snapshot.config.session.autoresume, *expected_policy,
            "Persisted policy must match expected {policy_str}"
        );

        // Verify with: flm config get session.autoresume
        let get_cmd = ConfigSubcommand::Get {
            key: Some("session.autoresume".to_owned()),
        };
        let get_loader = ConfigLoader::from_layer_paths(LayerPaths::user_only(config_path.clone()));
        let get_res = run_config_command_with_loader(&get_cmd, get_loader);
        assert!(
            get_res.is_ok(),
            "Getting session.autoresume must succeed for {policy_str}"
        );
    }

    // Test invalid policy returns Error
    let invalid_cmd = ConfigSubcommand::Set {
        key: "session.autoresume".to_owned(),
        value: "non_existent_policy".to_owned(),
    };
    let loader = ConfigLoader::from_layer_paths(LayerPaths::user_only(config_path));
    let invalid_res = run_config_command_with_loader(&invalid_cmd, loader);
    assert!(
        invalid_res.is_err(),
        "Setting an invalid autoresume policy must fail"
    );
}

#[test]
fn test_cli_chat_args_with_resume_flag() {
    let non_existent = PathBuf::from("target/non_existent_model_dir_resume_test");
    let res = run_chat(&ChatArgs {
        model_dir: &non_existent,
        arch: None,
        system_prompt: None,
        temp: Some(0.7),
        max_tokens: Some(32),
        greedy: true,
        ephemeral: true,
        thinking: false,
        no_thinking: false,
        reasoning_budget: None,
        backend: BackendKind::default(),
        no_prerouter: false,
        slots: None,
        resume: true,
        provider: None,
        api_key: None,
        remote_url: None,
        remote_model: None,
        agent_profile: None,
        initial_slash_command: None,
    });
    assert!(
        res.is_err(),
        "run_chat with --resume must execute and fail cleanly on non-existent model dir"
    );
}
