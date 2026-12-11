use std::{collections::HashMap, sync::Arc};

use crate::tools::python_bridge::PythonToolBridgeState;

/// Synchronize [`PythonToolBridgeState`] from a [`crate::ToolRegistry`] and return `(exposed_names, live_max_mem_mb, live_max_suspensions)`.
pub(crate) fn sync_bridge_state_from_registry(
    bridge_state: &std::sync::RwLock<PythonToolBridgeState>,
    registry: &crate::ToolRegistry,
) -> (Vec<String>, usize, usize) {
    let mut exposed_map = HashMap::new();
    let mut http_tools_map = HashMap::new();
    let mut exposed_names = Vec::new();
    let host_caps = registry.platform_capabilities();
    for tool in registry.tools() {
        let t_name = tool.name().as_str();
        if (t_name == crate::tools::TOOL_NAME_HTTP_REQUEST
            || t_name == crate::tools::TOOL_NAME_WEB_FETCH)
            && tool.required_capabilities().is_supported_by(host_caps)
        {
            http_tools_map.insert(tool.name().clone(), Arc::clone(tool));
        }
        if t_name != crate::tools::TOOL_NAME_PYTHON
            && registry.is_tool_enabled_for_scope(t_name, flm_config::ToolExecutionScope::Python)
            && tool.required_capabilities().is_supported_by(host_caps)
            && crate::ios_appstore_policy::is_python_bridge_tool_allowed(
                host_caps.target_family,
                t_name,
                crate::ios_appstore_policy::IOS_RESTRICTED_FEATURES_ENABLED,
            )
        {
            exposed_map.insert(tool.name().clone(), Arc::clone(tool));
            exposed_names.push(t_name.to_owned());
        }
    }
    exposed_names.sort();

    let live_policy = registry.effective_policy();
    let live_max_mem_mb = (live_policy.max_tool_memory_bytes >> 20).max(1);
    let mut live_max_suspensions = live_policy.max_python_suspensions;

    match bridge_state.write() {
        Ok(mut guard) => {
            guard.target_family = Some(host_caps.target_family);
            guard.tools = exposed_map;
            guard.http_tools = http_tools_map;
            guard.enable_requests = registry.tools_config().python_enable_requests;
            guard.enable_vfs = registry.tools_config().python_enable_vfs;
            guard.policy = live_policy;
            if live_max_suspensions > 0
                && (live_max_suspensions != flm_config::DEFAULT_MAX_PYTHON_SUSPENSIONS
                    || guard.max_suspensions == flm_config::DEFAULT_MAX_PYTHON_SUSPENSIONS)
            {
                guard.max_suspensions = live_max_suspensions;
            } else {
                live_max_suspensions = guard.max_suspensions;
            }
            guard.broker = registry.permission_broker().cloned();
            guard.subagent_supervisor = registry.execution_context().subagent_supervisor.clone();
            if let Some(backend) = registry.execution_context().subagent_supervisor.backend() {
                guard.inference_backend = Some(backend);
            }
            if let Some(ws) = registry.workspace_context() {
                guard.workspace_context = Some(ws.clone());
            } else if guard.workspace_context.is_none() {
                for tool in guard.tools.values() {
                    if let Some(fw) = tool
                        .as_any()
                        .and_then(|a| a.downcast_ref::<crate::tools::FileWriteTool>())
                    {
                        guard.workspace_context = Some(fw.sandbox().workspace_context().clone());
                        break;
                    }
                }
            }
        }
        Err(err) => {
            tracing::error!(%err, "failed to acquire python bridge state write lock in sync_from_registry");
        }
    }
    (exposed_names, live_max_mem_mb, live_max_suspensions)
}
