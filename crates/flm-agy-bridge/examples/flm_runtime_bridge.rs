#![forbid(unsafe_code)]
//! Self-contained example of running `agy_bridge::AgyBridge<FlmRuntime>` backed by `flm-agent`.
//!
//! Run with:
//! ```bash
//! cargo run -p flm-agy-bridge --example flm_runtime_bridge
//! ```

use std::{
    collections::VecDeque,
    error::Error,
    io::Write,
    sync::{Arc, Mutex},
};

use agy_bridge::{
    AgentConfig, CapabilitiesConfig, Hooks, PolicyRule, ResponseEvent, ToolError, ToolRegistry,
    llm_tool,
};
use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent,
};
use flm_agy_bridge::flm_bridge_with_backend;
use serde::{Deserialize, Serialize};

const MOCK_MODEL_ID: &str = "mock-flm-runtime";
const MOCK_CONTEXT_WINDOW: u32 = 32_768;
const STATE_AUDIT_COUNT_KEY: &str = "audit_count";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct ModuleReport {
    module: String,
    audit_count: i64,
    healthy: bool,
}

/// Inspect a subsystem module and increment the session audit counter in `SharedState`.
#[llm_tool(effect = "read_only", provenance = "workspace_local", sanitize)]
async fn inspect_module(
    /// Module name to inspect.
    module: String,
    ctx: &llm_tool::ToolContext,
) -> Result<ModuleReport, ToolError> {
    let previous = match ctx
        .get_state(STATE_AUDIT_COUNT_KEY, serde_json::Value::from(0_i64))
        .as_i64()
        .as_ref()
    {
        Some(&val) => val,
        None => 0,
    };
    let next_count = previous + 1;
    ctx.set_state(STATE_AUDIT_COUNT_KEY, serde_json::Value::from(next_count))?;
    Ok(ModuleReport {
        module,
        audit_count: next_count,
        healthy: true,
    })
}

#[derive(Debug)]
struct ScriptedGeneration {
    events: VecDeque<TokenEvent>,
}

impl GenerationHandle for ScriptedGeneration {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.pop_front() })
    }

    fn abort(&mut self) {}
}

#[derive(Debug, Clone)]
struct ScriptedBackend {
    caps: BackendCaps,
    steps: Arc<Mutex<VecDeque<Vec<TokenEvent>>>>,
}

impl ScriptedBackend {
    fn new(steps: Vec<Vec<TokenEvent>>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(MOCK_CONTEXT_WINDOW),
                execution_path: ExecutionPath::Mock,
            },
            steps: Arc::new(Mutex::new(steps.into_iter().collect())),
        }
    }
}

impl InferenceBackend for ScriptedBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        MOCK_MODEL_ID
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let events = self
            .steps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front()
            .unwrap_or_else(|| vec![TokenEvent::Finish]);
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(ScriptedGeneration {
                events: events.into_iter().collect(),
            });
            Ok(handle)
        })
    }
}

async fn run_flm_runtime_bridge_demo() -> Result<String, Box<dyn Error>> {
    let backend = Arc::new(ScriptedBackend::new(vec![
        vec![
            TokenEvent::Reasoning("Checking tls_handshake module.".to_owned()),
            TokenEvent::Content(
                "<tool_call>{\"name\": \"inspect_module\", \"arguments\": {\"module\": \"tls_handshake\"}}</tool_call>"
                    .to_owned(),
            ),
            TokenEvent::Finish,
        ],
        vec![
            TokenEvent::Content("Module tls_handshake is healthy (audit #1).".to_owned()),
            TokenEvent::Finish,
        ],
    ]));

    let bridge = flm_bridge_with_backend(backend);
    let mut tools = ToolRegistry::new();
    tools.register(InspectModule);

    let hook_events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let hook_events_clone = Arc::clone(&hook_events);
    let hooks = Hooks::new().with_post_tool_call("record_audit", move |ctx| {
        hook_events_clone
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(ctx.tool_name.clone());
    });

    let config = AgentConfig::builder()
        .system_instructions("Audit requested modules.")
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .policies([PolicyRule::AllowAll])
        .build();

    let agent = bridge.agent(config).tools(tools).hooks(hooks).await?;
    assert_eq!(bridge.runtime().active_agent_count(), 1);

    let timeline = agent.chat("Audit tls_handshake").await?.resolve().await?;
    let saw_typed_report = timeline.iter().any(|ev| match ev {
        ResponseEvent::ToolResult(tr) if tr.name == "inspect_module" => {
            matches!(
                serde_json::from_value::<ModuleReport>(tr.result.clone()),
                Ok(report)
                    if report
                        == ModuleReport {
                            module: "tls_handshake".to_owned(),
                            audit_count: 1,
                            healthy: true,
                        }
            )
        }
        _ => false,
    });
    assert!(saw_typed_report, "expected typed ModuleReport in timeline");

    let final_reply = agent
        .last_response()
        .await?
        .ok_or("expected last_response")?;
    agent.shutdown().await?;
    assert_eq!(bridge.runtime().active_agent_count(), 0);

    let recorded = hook_events
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(recorded, vec!["inspect_module".to_owned()]);
    Ok(final_reply)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let reply = run_flm_runtime_bridge_demo().await?;
    writeln!(std::io::stdout(), "{reply}")?;
    assert_eq!(reply, "Module tls_handshake is healthy (audit #1).");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_flm_runtime_bridge_example_runs() -> Result<(), Box<dyn Error>> {
        let reply = run_flm_runtime_bridge_demo().await?;
        assert_eq!(reply, "Module tls_handshake is healthy (audit #1).");
        Ok(())
    }
}
