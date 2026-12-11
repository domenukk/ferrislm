//! Shared deterministic mock backend and `#[llm_tool]` fixtures for `flm-agy-bridge` integration tests.

use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use agy_bridge::{ToolError, ToolOutput, llm_tool};
use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Role, TokenCount, TokenEvent,
};
use serde::{Deserialize, Serialize};

pub(crate) const MOCK_CONTEXT_TOKENS: u32 = 65_536;
pub(crate) const STATE_COUNTER_KEY: &str = "persisted_counter";
pub(crate) const STATE_NOTES_KEY: &str = "persisted_notes";
pub(crate) const META_ORIGIN_VAL: &str = "flm_agy_test";
pub(crate) const ERR_CODE_VAL: &str = "E_BAD_TARGET";

pub(crate) type ScriptedStep = Result<Vec<TokenEvent>, String>;

#[derive(Debug, Clone)]
pub(crate) struct ScriptedBackend {
    model_id: String,
    caps: BackendCaps,
    steps: Arc<Mutex<VecDeque<ScriptedStep>>>,
    generate_calls: Arc<AtomicUsize>,
    user_prompts: Arc<Mutex<Vec<String>>>,
}

impl ScriptedBackend {
    pub(crate) fn new(
        model_id: impl Into<String>,
        steps: impl IntoIterator<Item = ScriptedStep>,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(MOCK_CONTEXT_TOKENS),
                execution_path: ExecutionPath::Mock,
            },
            steps: Arc::new(Mutex::new(steps.into_iter().collect())),
            generate_calls: Arc::new(AtomicUsize::new(0)),
            user_prompts: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub(crate) fn generate_count(&self) -> usize {
        self.generate_calls.load(Ordering::SeqCst)
    }

    pub(crate) fn captured_user_prompts(&self) -> Vec<String> {
        self.user_prompts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

#[derive(Debug)]
struct ScriptedGenerationHandle {
    events: VecDeque<TokenEvent>,
}

impl GenerationHandle for ScriptedGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.pop_front() })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for ScriptedBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.generate_calls.fetch_add(1, Ordering::SeqCst);
        if let Some(last_user) = req.messages.iter().rev().find(|m| m.role == Role::User) {
            let mut joined = String::new();
            for part in &last_user.content {
                if let ContentPart::Text(text) = part {
                    if !joined.is_empty() {
                        joined.push('\n');
                    }
                    joined.push_str(text);
                }
            }
            self.user_prompts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(joined);
        }

        let next_step = {
            let mut guard = self
                .steps
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.pop_front().unwrap_or_else(|| {
                Ok(vec![
                    TokenEvent::Content("Fallback scripted response.".to_owned()),
                    TokenEvent::Finish,
                ])
            })
        };
        Box::pin(async move {
            let events = next_step?;
            let handle: Box<dyn GenerationHandle> = Box::new(ScriptedGenerationHandle {
                events: events.into_iter().collect(),
            });
            Ok(handle)
        })
    }
}

#[derive(Debug, Serialize)]
struct OriginMetadata<'a> {
    origin: &'a str,
}

#[derive(Debug, Serialize)]
struct ProbeErrorMetadata<'a> {
    code: &'a str,
}

/// Increment a named counter in per-agent `SharedState` and append a note.
#[llm_tool(effect = "mutating", sanitize)]
pub(crate) async fn bump_shared_counter(
    /// Delta to add to the persisted counter.
    delta: i64,
    /// Tag recorded alongside the increment.
    note: String,
    ctx: &llm_tool::ToolContext,
) -> Result<ToolOutput, ToolError> {
    let current = match ctx
        .get_state(STATE_COUNTER_KEY, serde_json::Value::from(0_i64))
        .as_i64()
        .as_ref()
    {
        Some(&val) => val,
        None => 0,
    };
    let updated = current + delta;
    ctx.set_state(STATE_COUNTER_KEY, serde_json::Value::from(updated))?;

    let raw_notes = ctx.get_state(STATE_NOTES_KEY, serde_json::Value::Array(Vec::new()));
    let mut notes: Vec<String> = match serde_json::from_value(raw_notes) {
        Ok(existing) => existing,
        Err(err) => return Err(ToolError::new(format!("failed decoding notes: {err}"))),
    };
    notes.push(note.clone());
    let notes_json = serde_json::to_value(&notes)
        .map_err(|err| ToolError::new(format!("failed encoding notes: {err}")))?;
    ctx.set_state(STATE_NOTES_KEY, notes_json)?;

    let conv = ctx
        .conversation_id()
        .map_or_else(String::new, str::to_owned);
    ToolOutput::new(format!("counter={updated};note={note};conv={conv}")).with_metadata(
        &OriginMetadata {
            origin: META_ORIGIN_VAL,
        },
    )
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct SharedCounterSnapshot {
    pub(crate) read_counter: i64,
    pub(crate) notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DeployReceipt {
    pub(crate) deployed_env: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct BlockedProbeReceipt {
    pub(crate) executed: bool,
}

/// Read the current counter and notes from `SharedState`.
#[llm_tool(effect = "read_only", sanitize)]
pub(crate) async fn read_shared_counter(
    ctx: &llm_tool::ToolContext,
) -> Result<SharedCounterSnapshot, ToolError> {
    let current = match ctx
        .get_state(STATE_COUNTER_KEY, serde_json::Value::from(0_i64))
        .as_i64()
        .as_ref()
    {
        Some(&val) => val,
        None => 0,
    };
    let raw_notes = ctx.get_state(STATE_NOTES_KEY, serde_json::Value::Array(Vec::new()));
    let notes: Vec<String> = match serde_json::from_value(raw_notes) {
        Ok(existing) => existing,
        Err(err) => return Err(ToolError::new(format!("failed decoding notes: {err}"))),
    };
    Ok(SharedCounterSnapshot {
        read_counter: current,
        notes,
    })
}

/// Probe a target subsystem; fails with structured metadata when `target` is `"broken"`.
#[llm_tool(effect = "read_only", sanitize)]
pub(crate) async fn inspect_subsystem(
    /// Subsystem identifier to inspect.
    target: String,
) -> Result<ToolOutput, ToolError> {
    if target == "broken" {
        let err = ToolError::new("subsystem broken during probe")
            .with_metadata(&ProbeErrorMetadata { code: ERR_CODE_VAL })?;
        return Err(err);
    }
    ToolOutput::new(format!("inspected:{target}")).with_metadata(&OriginMetadata {
        origin: META_ORIGIN_VAL,
    })
}

/// Sensitive action gated behind `PolicyRule::AskUser`.
#[llm_tool(effect = "destructive", sanitize)]
pub(crate) async fn gated_deploy(
    /// Environment name to deploy to.
    env_name: String,
    ctx: &llm_tool::ToolContext,
) -> Result<DeployReceipt, ToolError> {
    ctx.set_state("deployed_env", serde_json::Value::String(env_name.clone()))?;
    Ok(DeployReceipt {
        deployed_env: env_name,
    })
}

/// Read-only probe used to verify `PolicyRule::DenyAll` blocks even `read_only` tools unless allowed.
#[llm_tool(effect = "read_only", sanitize)]
pub(crate) async fn blocked_readonly_probe(
    ctx: &llm_tool::ToolContext,
) -> Result<BlockedProbeReceipt, ToolError> {
    ctx.set_state("blocked_probe_ran", serde_json::Value::Bool(true))?;
    Ok(BlockedProbeReceipt { executed: true })
}
