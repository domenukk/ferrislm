// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L84.A.2`: `[mcp]` validation inside `FlmConfig::validate`.
//!
//! One failing case per rule (stdio command, http url, server id grammar, `id` / key
//! agreement, `tool_overrides` keys) plus a passing configuration, and proof that the rules
//! are enforced on the `ConfigLoader::load` path.
#![cfg(test)]

use std::fs;

use flm_config::{ConfigError, ConfigLoader, FlmConfig, LayerPaths};

/// Server id used by every single-server fixture.
const SERVER_ID: &str = "sqlite";

/// Builds a `[mcp.servers.<key>]` document with the given body lines.
fn mcp_toml(key: &str, body: &str) -> String {
    format!("[mcp.servers.{key}]\n{body}\n")
}

/// Asserts that `toml_text` is rejected by [`ConfigError::InvalidValue`] whose key names
/// `expected_key_fragment` (so the message points at the offending server / field).
fn assert_rejected(toml_text: &str, expected_key_fragment: &str) {
    let outcome = FlmConfig::from_toml(toml_text);
    assert!(
        matches!(
            &outcome,
            Err(ConfigError::InvalidValue { key, .. }) if key.contains(expected_key_fragment)
        ),
        "expected InvalidValue naming `{expected_key_fragment}` for:\n{toml_text}\ngot: {outcome:?}"
    );
}

#[test]
fn test_stdio_server_requires_non_empty_command() {
    let toml_text = mcp_toml(
        SERVER_ID,
        r#"id = "sqlite"
transport = { type = "stdio", command = "   " }"#,
    );
    assert_rejected(&toml_text, "mcp.servers.sqlite.transport.command");

    let missing_transport = mcp_toml(SERVER_ID, r#"id = "sqlite""#);
    assert_rejected(&missing_transport, "mcp.servers.sqlite.transport.command");
}

#[test]
fn test_http_server_requires_parseable_http_or_https_url() {
    for bad_url in [
        "ftp://mcp.example.com/sse",
        "mcp.example.com/sse",
        "http://",
        "https:///sse",
        "https://mcp example.com/sse",
        "https://mcp.example.com:notaport/sse",
    ] {
        let toml_text = mcp_toml(
            SERVER_ID,
            &format!(
                r#"id = "sqlite"
transport = {{ type = "http", url = "{bad_url}" }}"#
            ),
        );
        assert_rejected(&toml_text, "mcp.servers.sqlite.transport.url");
    }
}

#[test]
fn test_server_id_must_be_non_empty_without_whitespace_or_double_underscore() {
    for (key, body) in [
        ("\"\"", r#"id = """#),
        ("\"my server\"", r#"id = "my server""#),
        ("my__server", r#"id = "my__server""#),
    ] {
        let toml_text = mcp_toml(
            key,
            &format!("{body}\ntransport = {{ type = \"stdio\", command = \"npx\" }}"),
        );
        assert_rejected(&toml_text, "mcp.servers.");
    }
}

#[test]
fn test_server_id_field_must_match_its_table_key() {
    let toml_text = mcp_toml(
        "fs",
        r#"id = "filesystem"
transport = { type = "stdio", command = "npx" }"#,
    );
    assert_rejected(&toml_text, "mcp.servers.fs.id");
}

#[test]
fn test_tool_override_keys_must_be_non_empty() {
    let toml_text = mcp_toml(
        SERVER_ID,
        r#"id = "sqlite"
transport = { type = "stdio", command = "npx" }
tool_overrides = { "" = false }"#,
    );
    assert_rejected(&toml_text, "mcp.servers.sqlite.tool_overrides");
}

#[test]
fn test_valid_stdio_and_http_servers_pass_validation() -> Result<(), ConfigError> {
    let toml_text = r#"
[mcp]
enabled = true

[mcp.servers.sqlite]
id = "sqlite"
transport = { type = "stdio", command = "uvx", args = ["mcp-server-sqlite", "--db", "app.db"] }
tool_overrides = { write_record = false }

[mcp.servers.remote_search]
id = "remote_search"
enabled = false
transport = { type = "http", url = "https://mcp.example.com:8443/sse", auth_token = "env:MCP_TOKEN" }

[mcp.servers.lan_bridge]
id = "lan_bridge"
transport = { type = "http", url = "http://[::1]:8080/mcp" }
"#;
    let config = FlmConfig::from_toml(toml_text)?;
    config.mcp.validate()?;
    assert_eq!(config.mcp.servers.len(), 3);
    assert!(
        !config
            .mcp
            .is_server_tool_enabled("sqlite", Some("write_record"))
    );
    Ok(())
}

#[test]
fn test_loader_rejects_invalid_mcp_server_in_user_layer() -> Result<(), Box<dyn std::error::Error>>
{
    let temp = tempfile::tempdir()?;
    let user_path = temp.path().join("user_agent.toml");
    let workdir = temp.path().join("empty-workspace");
    fs::create_dir_all(&workdir)?;
    fs::write(
        &user_path,
        mcp_toml(
            SERVER_ID,
            r#"id = "sqlite"
transport = { type = "http", url = "not-a-url" }"#,
        ),
    )?;

    let loader = ConfigLoader::from_layer_paths(LayerPaths::user_only(user_path))
        .with_env_prefix(None)
        .with_workdir(workdir);
    match loader.load() {
        Err(ConfigError::InvalidValue { key, .. }) => {
            assert!(
                key.contains("mcp.servers.sqlite.transport.url"),
                "got key {key}"
            );
        }
        Err(other) => panic!("expected InvalidValue, got {other}"),
        Ok(resolved) => panic!("expected load to fail, got {:?}", resolved.config.mcp),
    }
    Ok(())
}
