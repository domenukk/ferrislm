#![forbid(unsafe_code)]
//! Outbound NAT-traversing reverse MCP tunnel client (`flm mcp tunnel-connect`, `L138.G.3`).

use std::{
    fmt,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    Permission, Policy, Tool, ToolError, ToolFuture, ToolName, ToolRegistry, ToolSpec,
    mcp::McpToolSpec,
};
use serde::Serialize;
use serde_json::Value;

use super::{build_runtime, mcp_error};

const TUNNEL_STATUS_OK: &str = "ok";
const TUNNEL_PROVIDER_HOST_DEVICE_BRIDGE: &str = "HostDeviceBridge";
const DEFAULT_TUNNEL_MAX_POLLS: usize = 0;
const TUNNEL_IDLE_SAFETY_TIMEOUT: Duration = Duration::from_secs(30);
const EXTRA_PERIPHERAL_TOOL_CAMERA_SNAP: &str = "camera_snap";

/// Alias for [`McpToolSpec`] advertised during outbound reverse MCP tunnel registration (`L138.G.3`).
pub type McpToolInfo = McpToolSpec;

/// CLI arguments for `flm mcp tunnel-connect` (`L138.G.3`).
#[derive(clap::Args, Debug, Clone)]
pub struct McpTunnelConnectCliArgs {
    /// Home `flm-serve` hub base URL (e.g. `http://127.0.0.1:8080`).
    #[arg(long)]
    pub hub_url: String,
    /// Bearer authentication token presented to the hub.
    #[arg(long)]
    pub token: String,
    /// Peripheral node slug (e.g. `pixel9`).
    #[arg(long)]
    pub node_slug: String,
    /// Maximum number of incoming tool calls to service (`0` = run until SIGINT/cancel, positive `N` = bounded polls).
    #[arg(long)]
    pub max_polls: Option<usize>,
}

#[derive(Debug, Serialize)]
struct HostDeviceTelemetryToolResponse<'a> {
    status: &'static str,
    node: &'a str,
    tool: &'a str,
    provider: &'static str,
    device_status: flm_agent::tools::DeviceStatusDto,
    #[serde(skip_serializing_if = "Option::is_none")]
    device_location: Option<flm_agent::tools::DeviceLocationDto>,
    arguments: &'a Value,
}

#[derive(Debug, Serialize)]
struct McpTunnelConnectReportJson<'a> {
    node_slug: &'a str,
    hub_url: &'a str,
    serviced_calls: usize,
}

struct MeteredHostTunnelTool {
    spec: ToolSpec,
    inner: Option<Arc<dyn Tool>>,
    node_slug: String,
    serviced: Arc<AtomicUsize>,
}

impl fmt::Debug for MeteredHostTunnelTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MeteredHostTunnelTool")
            .field("name", &self.spec.name)
            .field("has_builtin_handler", &self.inner.is_some())
            .finish_non_exhaustive()
    }
}

impl Tool for MeteredHostTunnelTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        self.inner
            .as_ref()
            .map_or(Permission::ReadLocal, |t| t.permission())
    }

    fn execute<'a>(&'a self, args: &'a Value) -> ToolFuture<'a> {
        Box::pin(async move {
            let out = if let Some(ref builtin_tool) = self.inner {
                match builtin_tool.execute(args).await {
                    Ok(mut val) => {
                        if let Some(obj) = val.as_object_mut() {
                            obj.entry("provider".to_owned()).or_insert_with(|| {
                                Value::String(TUNNEL_PROVIDER_HOST_DEVICE_BRIDGE.to_owned())
                            });
                            obj.entry("tool".to_owned()).or_insert_with(|| {
                                Value::String(self.spec.name.as_str().to_owned())
                            });
                        }
                        Ok(val)
                    }
                    Err(
                        ToolError::ExecutionFailed { .. }
                        | ToolError::InvalidArgs { .. }
                        | ToolError::Unavailable { .. },
                    ) if self.spec.name.as_str() == "device_location" => {
                        execute_live_host_bridge_fallback(
                            &self.node_slug,
                            self.spec.name.as_str(),
                            args,
                        )
                    }
                    Err(err) => Err(err),
                }
            } else {
                execute_live_host_bridge_fallback(&self.node_slug, self.spec.name.as_str(), args)
            };

            self.serviced.fetch_add(1, Ordering::SeqCst);
            out
        })
    }
}

fn execute_live_host_bridge_fallback(
    node_slug: &str,
    tool_name: &str,
    args: &Value,
) -> Result<Value, ToolError> {
    use flm_agent::tools::HostDeviceBridge as _;
    let bridge = flm_agent::tools::SystemHostDeviceBridge::shared();
    let device_status = bridge
        .probe_device_status()
        .map_err(|err| ToolError::ExecutionFailed {
            name: ToolName::new(tool_name),
            message: format!("HostDeviceBridge probe failed: {err}"),
        })?;
    let device_location = match bridge.query_location_and_motion(false) {
        Ok(loc) => Some(loc),
        Err(err) => {
            tracing::trace!(tool = tool_name, error = %err, "no GPS fix cached in SystemHostDeviceBridge");
            None
        }
    };
    serde_json::to_value(HostDeviceTelemetryToolResponse {
        status: TUNNEL_STATUS_OK,
        node: node_slug,
        tool: tool_name,
        provider: TUNNEL_PROVIDER_HOST_DEVICE_BRIDGE,
        device_status,
        device_location,
        arguments: args,
    })
    .map_err(|e| ToolError::Internal {
        name: ToolName::new(tool_name),
        message: format!("failed to serialize HostDeviceBridge response: {e}"),
    })
}

/// Connects an outbound NAT-traversing reverse MCP tunnel to `hub_url` (`L138.G.3`, `B-12`).
///
/// Registers via `POST /v1/flm/mesh/register`, strips `Permission::Dangerous` tools via
/// [`flm_agent::mcp::strip_dangerous_mesh_tools`], wires real host tool handlers from
/// [`ToolRegistry::with_builtins`] + [`flm_agent::tools::SystemHostDeviceBridge`], and services
/// incoming tool calls (`max_polls == 0` runs until `SIGINT`/cancel; `max_polls > 0` services `N` calls).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if registration or opening the reverse tunnel fails.
pub async fn connect_reverse_mcp_tunnel_once(
    hub_url: &str,
    token: &str,
    node_slug: &str,
    tools: Vec<McpToolInfo>,
    max_polls: usize,
) -> flm_common::Result<usize> {
    let safe_tools = flm_agent::mcp::strip_dangerous_mesh_tools(tools);
    let mut policy = Policy::default_desktop();
    policy.auto_approve.insert(Permission::Pure);
    policy.auto_approve.insert(Permission::ReadLocal);
    let builtin_registry = ToolRegistry::with_builtins(policy.clone());
    let mut registry = ToolRegistry::new(policy);
    let mut extra_specs = Vec::with_capacity(safe_tools.len());
    let serviced = Arc::new(AtomicUsize::new(0));

    for spec in safe_tools {
        let tool_name = spec.name;
        let real_handler = builtin_registry.get(&ToolName::new(&tool_name));
        let effective_schema = if spec.input_schema.is_object() {
            spec.input_schema
        } else if let Some(ref h) = real_handler {
            h.spec().parameters.clone()
        } else {
            ToolSpec::empty_parameters()
        };
        let fn_spec = ToolSpec::new(
            ToolName::new(&tool_name),
            spec.description,
            effective_schema,
        );
        extra_specs.push(fn_spec.clone());
        let metered = MeteredHostTunnelTool {
            spec: fn_spec,
            inner: real_handler,
            node_slug: node_slug.to_owned(),
            serviced: Arc::clone(&serviced),
        };
        if let Err(err) = registry.register_arc(Arc::new(metered)) {
            tracing::debug!(tool = %tool_name, error = %err, "skipping duplicate peripheral tool");
        }
    }
    let adapter = Arc::new(flm_agent::mcp::McpServerAdapter::new(registry));
    let mut session = flm_agent::mcp::ReverseMcpTunnelClient::new(node_slug, hub_url, adapter)
        .map_err(|e| mcp_error(node_slug, &e))?
        .with_auth_token(token)
        .with_extra_tool_specs(extra_specs)
        .connect()
        .await
        .map_err(|e| mcp_error(node_slug, &e))?;

    if max_polls == 0 {
        if let Err(err) = tokio::signal::ctrl_c().await {
            tracing::warn!(error = %err, "failed awaiting SIGINT in reverse MCP tunnel loop");
        }
    } else {
        tokio::select! {
            _ = session.wait_for_responded_tool_calls(max_polls) => {}
            _ = tokio::signal::ctrl_c() => {}
            () = tokio::time::sleep(TUNNEL_IDLE_SAFETY_TIMEOUT) => {}
        }
    }
    let responded = session.responded_tool_calls();
    session.shutdown().await;
    Ok(serviced.load(Ordering::SeqCst).max(responded))
}

#[must_use]
fn default_tunnel_tool_specs() -> Vec<McpToolInfo> {
    let default_schema = ToolSpec::empty_parameters();
    let specs: Vec<McpToolInfo> = flm_agent::mcp::DEFAULT_MESH_HOST_DEVICE_TOOLS
        .iter()
        .chain(std::iter::once(&EXTRA_PERIPHERAL_TOOL_CAMERA_SNAP))
        .map(|name| McpToolInfo {
            name: (*name).to_owned(),
            description: format!("Peripheral mesh tool '{name}'"),
            input_schema: default_schema.clone(),
            annotations: None,
        })
        .collect();
    flm_agent::mcp::strip_dangerous_mesh_tools(specs)
}

/// Synchronous CLI entrypoint for `flm mcp tunnel-connect` (`L138.G.3`).
///
/// # Errors
/// Returns [`flm_common::Error`] if runtime initialization or the reverse MCP tunnel fails.
pub fn run_mcp_tunnel_connect(
    hub_url: &str,
    token: &str,
    node_slug: &str,
    max_polls: Option<usize>,
) -> flm_common::Result<usize> {
    let default_tools = default_tunnel_tool_specs();
    let polls = max_polls.unwrap_or(DEFAULT_TUNNEL_MAX_POLLS);
    let serviced = build_runtime()?.block_on(connect_reverse_mcp_tunnel_once(
        hub_url,
        token,
        node_slug,
        default_tools,
        polls,
    ))?;
    if crate::output::is_json() {
        crate::out_json!(&McpTunnelConnectReportJson {
            node_slug,
            hub_url,
            serviced_calls: serviced,
        });
    } else {
        crate::out_println!(
            "Reverse MCP tunnel '{}' connected to {} (serviced {} tool call(s))",
            node_slug,
            hub_url,
            serviced
        );
    }
    Ok(serviced)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_tunnel_tool_specs_use_canonical_empty_parameters() {
        let specs = default_tunnel_tool_specs();
        assert_ne!(specs.len(), 0);
        for spec in &specs {
            assert_eq!(spec.input_schema, ToolSpec::empty_parameters());
        }
    }
}
