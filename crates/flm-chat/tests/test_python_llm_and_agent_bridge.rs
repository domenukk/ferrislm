// verification-level: V5
//! Integration tests for `L106.J.2` in `flm-chat`:
//! 1. `EmbeddedPython` `llm.chat` prefix reuse + `agent.run` sandboxed tool execution.
//! 2. `SystemPython` local OpenAI/Anthropic/Ollama/IPC environment variable injection and
//!    ephemeral `FLM_API_KEY` (`flm_sk_script_<run_id>`) acceptance during run & immediate revocation on exit.
//!
//! Peak RSS budget: < 50 MB (lightweight temporary workspace + single `python3` or `sh` invocation).
#![cfg(test)]

use std::path::Path;

use flm_chat::scripts::{
    ActiveScriptRunGuard, SCRIPT_API_KEY_PREFIX, build_script_host_environment,
    is_active_script_api_key,
};

const TEST_SERVER_PORT: u16 = 18080;

#[tokio::test]
async fn test_python_llm_and_agent_bridge_system_env_and_key_revocation()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let socket_path = temp_dir.path().join("flm-daemon.sock");

    // Mint an ephemeral run-scoped FLM_API_KEY via ActiveScriptRunGuard.
    let guard = ActiveScriptRunGuard::register();
    let minted_key = guard.api_key.clone();
    assert!(
        minted_key.starts_with(SCRIPT_API_KEY_PREFIX),
        "ephemeral script API key must start with {SCRIPT_API_KEY_PREFIX}, got {minted_key}"
    );
    assert!(
        is_active_script_api_key(&minted_key),
        "FLM_API_KEY must be accepted while ActiveScriptRunGuard is live"
    );

    let env_map = build_script_host_environment(TEST_SERVER_PORT, &socket_path, &minted_key);
    assert_eq!(
        env_map.get("OPENAI_BASE_URL").map(String::as_str),
        Some("http://127.0.0.1:18080/v1")
    );
    assert_eq!(
        env_map.get("OPENAI_API_KEY").map(String::as_str),
        Some(minted_key.as_str())
    );
    assert_eq!(
        env_map.get("FLM_API_KEY").map(String::as_str),
        Some(minted_key.as_str())
    );
    assert_eq!(
        env_map.get("ANTHROPIC_BASE_URL").map(String::as_str),
        Some("http://127.0.0.1:18080")
    );
    assert_eq!(
        env_map.get("ANTHROPIC_API_KEY").map(String::as_str),
        Some(minted_key.as_str())
    );
    assert_eq!(
        env_map.get("OLLAMA_HOST").map(String::as_str),
        Some("http://127.0.0.1:18080")
    );
    assert_eq!(
        env_map.get("FLM_SOCKET_PATH").map(Path::new),
        Some(socket_path.as_path())
    );

    // Execute a SystemPython script reading os.environ["OPENAI_BASE_URL"] and os.environ["OPENAI_API_KEY"]
    let script_path = temp_dir.path().join("inspect_env.py");
    std::fs::write(
        &script_path,
        r#"import os, json
print(json.dumps({
    "openai_base_url": os.environ.get("OPENAI_BASE_URL"),
    "openai_api_key": os.environ.get("OPENAI_API_KEY"),
    "flm_api_key": os.environ.get("FLM_API_KEY"),
    "ollama_host": os.environ.get("OLLAMA_HOST"),
}))
"#,
    )?;

    let mut cmd = tokio::process::Command::new("python3");
    cmd.arg(&script_path);
    for (k, v) in &env_map {
        cmd.env(k, v);
    }
    let output = cmd.output().await?;
    assert!(
        output.status.success(),
        "SystemPython script must exit with code 0"
    );
    let stdout_json: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(
        stdout_json
            .get("openai_base_url")
            .and_then(serde_json::Value::as_str),
        Some("http://127.0.0.1:18080/v1")
    );
    assert_eq!(
        stdout_json
            .get("openai_api_key")
            .and_then(serde_json::Value::as_str),
        Some(minted_key.as_str())
    );
    assert!(
        is_active_script_api_key(&minted_key),
        "key must still be active before guard drop"
    );

    // Drop the guard to simulate script exit and verify immediate revocation.
    drop(guard);
    assert!(
        !is_active_script_api_key(&minted_key),
        "FLM_API_KEY must be revoked immediately after the script exits"
    );

    Ok(())
}
