// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for CLI agent and chat execution modes, argument parsing, and store resolution.
//!
//! Verifies milestones **L28.18**, **L28.19**, **L28.24**:
//! - Ephemeral anonymous vs persistent store directory resolution.
//! - Agent arguments validation and execution mode wiring.
//! - Canonical prompt template re-exports and XML markup stability.
//! - Approval provider prompt rendering and response parsing.
#![cfg(test)]

use std::path::PathBuf;

use flm_agent::agent_loop::AgentLoopEvent;
use flm_cli::{
    BackendKind,
    cmd::{
        agent::{
            APPROVAL_HEADER, APPROVAL_PROMPT_SUFFIX, AgentArgs, BOOL_FALSE_STR, BOOL_TRUE_STR,
            format_agent_event, parse_approval_response, render_approval_prompt, run_agent,
        },
        chat::{ChatArgs, resolve_store_dir, run_chat},
    },
};

#[test]
fn test_resolve_store_dir_ephemeral_vs_persistent() {
    // Ephemeral mode creates a temporary directory with a guard
    let (eph_path, eph_guard) = resolve_store_dir(true);
    assert!(
        eph_guard.is_some(),
        "ephemeral mode must return a tempdir guard"
    );
    assert!(eph_path.exists(), "ephemeral store path must exist on disk");
    assert!(
        eph_path.to_string_lossy().contains("flm_ephemeral"),
        "ephemeral path should have prefix 'flm_ephemeral'"
    );

    // Persistent mode does not allocate a tempdir guard
    let (pers_path, pers_guard) = resolve_store_dir(false);
    assert!(
        pers_guard.is_none(),
        "persistent mode must not return a tempdir guard"
    );
    let pers_lossy = pers_path.to_string_lossy();
    assert!(
        pers_lossy.contains("flm") || pers_lossy.contains("ferrislm"),
        "persistent path should be inside flm/ferrislm store directory, got {pers_lossy}"
    );
}

#[test]
fn test_cli_agent_prompt_reexports_and_syntax_stability() {
    assert_eq!(BOOL_TRUE_STR, "true");
    assert_eq!(BOOL_FALSE_STR, "false");
}

#[test]
fn test_cli_agent_registry_and_prompt_assembly() {
    let workdir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut cfg = flm_config::FlmConfig::default();
    cfg.sandbox.app_local_root = workdir.to_string_lossy().to_string();

    let model_caps = flm_agent::ModelCapabilities::default();
    let assembled = flm_agent::AgentProfile::assemble(
        &cfg,
        flm_agent::HostCapabilities::current(),
        &model_caps,
    )
    .unwrap();

    let prompt = flm_cli::cmd::agent::render_agent_prompt(
        &assembled.registry,
        None,
        model_caps.tool_calling,
    );
    assert!(prompt.full_rendered.contains(&format!(
        "You are {}",
        flm_agent::prompts::DEFAULT_AGENT_NAME
    )));
    assert!(prompt.full_rendered.contains("<tool_call>"));
    assert!(prompt.full_rendered.contains("Available tools:"));

    let custom_sys = "Custom instructions for agent.";
    let prompt_custom = flm_cli::cmd::agent::render_agent_prompt(
        &assembled.registry,
        Some(custom_sys),
        model_caps.tool_calling,
    );
    assert!(prompt_custom.full_rendered.starts_with(custom_sys));
}

#[test]
fn test_cli_agent_event_formatting_helper() {
    let token_chunk = AgentLoopEvent::TokenChunk("answer chunk".to_owned());
    assert_eq!(
        format_agent_event(&token_chunk).as_deref(),
        Some("answer chunk")
    );

    let reason_chunk = AgentLoopEvent::ReasoningChunk("thought trace".to_owned());
    let formatted_reason = format_agent_event(&reason_chunk);
    assert!(formatted_reason.is_some());
    assert!(formatted_reason.unwrap().contains("thought trace"));
}

#[test]
fn test_cli_agent_approval_roundtrip() {
    let perm = flm_agent::Permission::Dangerous;
    let prompt = render_approval_prompt("shell", &perm, "{\"cmd\":\"ls\"}");
    assert!(prompt.contains(APPROVAL_HEADER));
    assert!(prompt.contains("shell"));
    assert!(prompt.contains(APPROVAL_PROMPT_SUFFIX));

    assert!(parse_approval_response("y"));
    assert!(parse_approval_response("Y"));
    assert!(parse_approval_response("yes"));
    assert!(parse_approval_response("YES"));
    assert!(parse_approval_response("  y\n"));
    assert!(!parse_approval_response("n"));
    assert!(!parse_approval_response("no"));
    assert!(!parse_approval_response(""));
}

#[test]
fn test_cli_chat_args_invalid_model_dir() {
    let non_existent = PathBuf::from("target/non_existent_model_dir_12345");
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
        resume: false,
        provider: None,
        api_key: None,
        remote_url: None,
        remote_model: None,
        agent_profile: None,
        initial_slash_command: None,
    });
    assert!(
        res.is_err(),
        "run_chat must fail with non-existent model dir"
    );
}

#[test]
fn test_cli_agent_args_invalid_model_dir() {
    let non_existent = PathBuf::from("target/non_existent_model_dir_67890");
    let workdir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let res = run_agent(&AgentArgs {
        model_dir: &non_existent,
        arch: None,
        workdir: Some(&workdir),
        system_prompt: Some("Custom system"),
        prompt: None,
        max_turns: None,
        jsonl: false,
        temp: Some(0.5),
        max_tokens: Some(32),
        greedy: true,
        ephemeral: true,
        thinking: false,
        no_thinking: false,
        reasoning_budget: None,
        timeout_secs: None,
        backend: BackendKind::default(),
        no_prerouter: false,
        yolo: false,
        slots: None,
        resume: false,
        agent_profile: None,
    });
    assert!(
        res.is_err(),
        "run_agent must fail with non-existent model dir"
    );
}
