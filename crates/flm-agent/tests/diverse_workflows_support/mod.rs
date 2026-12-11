//! Shared scripted backend and workspace profile builder for diverse agentic workflow tests.

use std::{collections::VecDeque, sync::Mutex};

use flm_agent::{
    ExecutionPath, GenerateRequest, InferenceBackend, TokenCount, TokenEvent,
    backend::{BackendCaps, GenerateFuture, GenerationHandle, NextEventFuture},
    capabilities::ModelCapabilities,
    host_capabilities::HostCapabilities,
    profile::{AgentProfile, AssembledAgent},
};

#[derive(Debug)]
pub(crate) struct ScriptedBackend {
    caps: BackendCaps,
    responses: Mutex<VecDeque<String>>,
}

impl ScriptedBackend {
    pub(crate) fn new(responses: Vec<String>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(32_768),
                execution_path: ExecutionPath::Remote,
            },
            responses: Mutex::new(responses.into()),
        }
    }
}

#[derive(Debug)]
struct StaticStreamHandle {
    events: VecDeque<TokenEvent>,
}

impl GenerationHandle for StaticStreamHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let ev = self.events.pop_front();
        Box::pin(async move { ev })
    }
    fn abort(&mut self) {
        self.events.clear();
    }
}

impl InferenceBackend for ScriptedBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }
    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let text = self
            .responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front()
            .unwrap_or_else(|| "DONE".to_owned());
        let mut events = VecDeque::new();
        events.push_back(TokenEvent::Content(text));
        events.push_back(TokenEvent::Finish);
        let handle: Box<dyn GenerationHandle> = Box::new(StaticStreamHandle { events });
        Box::pin(async move { Ok(handle) })
    }
}

pub(crate) fn assemble_workspace_profile(
    root: &std::path::Path,
) -> Result<AssembledAgent, Box<dyn std::error::Error>> {
    let mut cfg = flm_config::FlmConfig::default();
    cfg.sandbox.app_local_root = root.to_string_lossy().into_owned();
    let profile = AgentProfile::assemble(
        &cfg,
        HostCapabilities::current(),
        &ModelCapabilities::default(),
    )?;
    Ok(profile)
}
