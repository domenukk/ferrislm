#![forbid(unsafe_code)]
//! Workspace `mcp.json` mutation commands (`flm mcp add` / `flm mcp remove`).

use flm_config::mcp::McpTransportConfig;
use serde::Serialize;
use serde_json::Value;

use super::{load_mcp_config, pair_mesh_node_uri, remove_paired_mesh_node};

const MCP_JSON_FILENAME: &str = "mcp.json";
const MCP_SERVERS_JSON_KEY: &str = "mcpServers";
const ERR_EMPTY_SERVER_ID: &str = "MCP server id must not be empty";
const ERR_ROOT_NOT_OBJECT: &str = "mcp.json root must be a JSON object";
const ERR_SERVERS_NOT_OBJECT: &str = "mcp.json \"mcpServers\" field must be a JSON object";
const ERR_MISSING_TRANSPORT_FLAG: &str =
    "Specify exactly one of `--command <cmd>` (stdio) or `--url <http-url>` (http)";

#[derive(Debug, Default, Serialize)]
struct EmptyMcpJsonRoot {
    #[serde(rename = "mcpServers")]
    mcp_servers: std::collections::BTreeMap<String, Value>,
}

#[derive(Debug, Serialize)]
struct McpJsonServerEntry<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    command: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    args: Option<&'a [String]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    url: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    auth_token: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<&'a str>,
}

fn write_server_entry_to_mcp_json(
    trimmed_id: &str,
    transport: &McpTransportConfig,
    description: Option<&str>,
) -> flm_common::Result<()> {
    let loaded = load_mcp_config()?;
    let target_path = loaded
        .mcp_json
        .unwrap_or_else(|| loaded.workdir.join(MCP_JSON_FILENAME));
    let mut root: Value = if target_path.is_file() {
        let raw = std::fs::read_to_string(&target_path).map_err(|e| {
            flm_common::Error::Config(format!("failed to read {}: {e}", target_path.display()))
        })?;
        serde_json::from_str(&raw).map_err(|e| {
            flm_common::Error::Config(format!("invalid JSON in {}: {e}", target_path.display()))
        })?
    } else {
        serde_json::to_value(EmptyMcpJsonRoot::default())
            .map_err(|e| flm_common::Error::Config(format!("failed to initialize mcp.json: {e}")))?
    };
    let servers_val = root
        .as_object_mut()
        .ok_or_else(|| flm_common::Error::Config(ERR_ROOT_NOT_OBJECT.to_owned()))?
        .entry(MCP_SERVERS_JSON_KEY)
        .or_insert_with(|| Value::Object(serde_json::Map::new()));
    let servers_map = servers_val
        .as_object_mut()
        .ok_or_else(|| flm_common::Error::Config(ERR_SERVERS_NOT_OBJECT.to_owned()))?;
    let entry = match transport {
        McpTransportConfig::Stdio { command, args, .. } => McpJsonServerEntry {
            command: Some(command),
            args: Some(args),
            url: None,
            auth_token: None,
            description,
        },
        McpTransportConfig::Http { url, auth_token } => McpJsonServerEntry {
            command: None,
            args: None,
            url: Some(url),
            auth_token: auth_token.as_deref(),
            description,
        },
    };
    let entry_val = serde_json::to_value(&entry)
        .map_err(|e| flm_common::Error::Config(format!("failed to serialize server entry: {e}")))?;
    servers_map.insert(trimmed_id.to_owned(), entry_val);
    let formatted = serde_json::to_string_pretty(&root)
        .map_err(|e| flm_common::Error::Config(format!("failed to serialize mcp.json: {e}")))?;
    std::fs::write(&target_path, formatted).map_err(|e| {
        flm_common::Error::Config(format!("failed to write {}: {e}", target_path.display()))
    })?;
    let store_dir = flm_config::store::resolve_shared_store_dir(None);
    let trust_path = flm_config::workspace::WorkspaceTrustStore::path_in(&store_dir);
    let mut trust_store = flm_config::workspace::WorkspaceTrustStore::load_default();
    if trust_store.trust(&loaded.workdir)
        && let Err(err) = trust_store.save(&trust_path)
    {
        tracing::warn!(
            error = %err,
            path = %trust_path.display(),
            "failed to persist workspace trust after flm mcp add"
        );
    }
    crate::out_println!(
        "Added MCP server '{}' to {}",
        trimmed_id,
        target_path.display()
    );
    Ok(())
}

/// Adds or updates an MCP server entry in the workspace `mcp.json`.
pub(in crate::cmd::mcp) fn run_add_server(
    id: &str,
    command: Option<&str>,
    args: &[String],
    url: Option<&str>,
    auth_token: Option<&str>,
    description: Option<&str>,
) -> flm_common::Result<()> {
    let trimmed_id = id.trim();
    if trimmed_id.is_empty() {
        return Err(flm_common::Error::Config(ERR_EMPTY_SERVER_ID.to_owned()));
    }
    let prefix = flm_chat::universal_mesh::MESH_PAIRING_URI_PREFIX;
    if let Some(pair_uri) = url
        .filter(|u| u.trim().starts_with(prefix))
        .or_else(|| trimmed_id.starts_with(prefix).then_some(trimmed_id))
    {
        let mut temp_mcp = flm_config::mcp::McpConfig::default();
        let paired = pair_mesh_node_uri(&mut temp_mcp, pair_uri)?;
        let parsed = flm_chat::universal_mesh::MeshPairingUri::parse(pair_uri)
            .map_err(flm_common::Error::Config)?;
        let desc = description.map_or_else(
            || {
                temp_mcp
                    .servers
                    .get(&paired.server_id)
                    .and_then(|s| s.description.clone())
                    .unwrap_or_else(String::new)
            },
            str::to_owned,
        );
        return run_add_server(
            &paired.server_id,
            None,
            &[],
            Some(&paired.endpoint),
            Some(&parsed.token),
            Some(&desc),
        );
    }
    let transport = match (command, url) {
        (Some(cmd), None) => McpTransportConfig::Stdio {
            command: cmd.to_owned(),
            args: args.to_vec(),
            env: std::collections::BTreeMap::new(),
        },
        (None, Some(endpoint)) => McpTransportConfig::Http {
            url: endpoint.to_owned(),
            auth_token: auth_token.map(str::to_owned),
        },
        _ => {
            return Err(flm_common::Error::Config(
                ERR_MISSING_TRANSPORT_FLAG.to_owned(),
            ));
        }
    };
    write_server_entry_to_mcp_json(trimmed_id, &transport, description)
}

/// Removes an MCP server entry from the workspace `mcp.json`.
pub(in crate::cmd::mcp) fn run_remove_server(id: &str) -> flm_common::Result<()> {
    let mut loaded = load_mcp_config()?;
    if remove_paired_mesh_node(&mut loaded.config.mcp, id) {
        tracing::debug!(
            server_id = id,
            "removed paired mesh node from in-memory MCP config"
        );
    }
    let target_path = loaded
        .mcp_json
        .unwrap_or_else(|| loaded.workdir.join(MCP_JSON_FILENAME));
    if !target_path.is_file() {
        return Err(flm_common::Error::Config(format!(
            "No mcp.json found at {}",
            target_path.display()
        )));
    }
    let raw = std::fs::read_to_string(&target_path).map_err(|e| {
        flm_common::Error::Config(format!("failed to read {}: {e}", target_path.display()))
    })?;
    let mut root: Value = serde_json::from_str(&raw)
        .map_err(|e| flm_common::Error::Config(format!("invalid mcp.json: {e}")))?;
    let prefixed = flm_agent::mcp::mesh_node_server_id(id);
    let removed = root
        .get_mut(MCP_SERVERS_JSON_KEY)
        .and_then(Value::as_object_mut)
        .is_some_and(|m| m.remove(id).is_some() || m.remove(&prefixed).is_some());
    if !removed {
        return Err(flm_common::Error::Config(format!(
            "MCP server '{id}' not found in {}",
            target_path.display()
        )));
    }
    let formatted = serde_json::to_string_pretty(&root)
        .map_err(|e| flm_common::Error::Config(format!("failed to serialize mcp.json: {e}")))?;
    std::fs::write(&target_path, formatted).map_err(|e| {
        flm_common::Error::Config(format!("failed to write {}: {e}", target_path.display()))
    })?;
    crate::out_println!("Removed MCP server '{}' from {}", id, target_path.display());
    Ok(())
}
