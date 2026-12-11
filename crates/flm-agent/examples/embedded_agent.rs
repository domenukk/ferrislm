#![forbid(unsafe_code)]
//! Self-contained example of embedding `flm-agent` in Rust code with a strongly-typed
//! `#[llm_tool]` tool, `Hooks`, `PolicyRule`, and streaming responses.
//!
//! Run with:
//! ```bash
//! cargo run -p flm-agent --example embedded_agent
//! ```

use std::{
    collections::VecDeque,
    error::Error,
    io::Write,
    sync::{Arc, Mutex},
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent, prelude::*,
};
use serde::{Deserialize, Serialize};

const MOCK_MODEL_ID: &str = "mock-embedded-agent";
const MOCK_CONTEXT_WINDOW: u32 = 32_768;
const SYMBOL_MAIN_ADDR: &str = "0x004011a0";
const SYMBOL_ROUTER_ADDR: &str = "0x00402400";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct SymbolLocation {
    symbol: String,
    address: String,
    section: String,
}

/// Look up a symbol in the binary symbol table.
#[llm_tool(effect = "read_only", provenance = "workspace_local", sanitize)]
async fn lookup_symbol(
    /// Symbol name to search for.
    symbol: String,
) -> Result<SymbolLocation, ToolError> {
    let address = match symbol.as_str() {
        "main" => SYMBOL_MAIN_ADDR,
        _ => SYMBOL_ROUTER_ADDR,
    };
    Ok(SymbolLocation {
        symbol,
        address: address.to_owned(),
        section: ".text".to_owned(),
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

async fn run_embedded_agent_demo() -> Result<String, Box<dyn Error>> {
    let backend = Arc::new(ScriptedBackend::new(vec![
        vec![
            TokenEvent::Reasoning("Resolving symbol main.".to_owned()),
            TokenEvent::Content(
                "<tool_call>{\"name\": \"lookup_symbol\", \"arguments\": {\"symbol\": \"main\"}}</tool_call>"
                    .to_owned(),
            ),
            TokenEvent::Finish,
        ],
        vec![
            TokenEvent::Content(format!("Symbol main is located at {SYMBOL_MAIN_ADDR}.")),
            TokenEvent::Finish,
        ],
    ]));

    let observed_tools: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let observed_clone = Arc::clone(&observed_tools);
    let hooks = Hooks::new().with_post_tool_call("record_tool", move |ctx| {
        observed_clone
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(format!("{}:{}", ctx.tool_name, ctx.result));
    });

    let agent = Agent::builder()
        .backend(backend)
        .system_instructions("Resolve requested binary symbols.")
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .policies([PolicyRule::AllowAll])
        .hooks(hooks)
        .tool(LookupSymbol)
        .await?;

    let mut stream = agent.chat("Where is main?").await?;
    let mut saw_tool_call = false;
    let mut saw_tool_result = false;
    while let Some(chunk) = stream.next_chunk().await {
        match chunk? {
            StreamChunk::ToolCall { name, .. } if name == "lookup_symbol" => {
                saw_tool_call = true;
            }
            StreamChunk::ToolResult {
                name,
                output,
                is_error,
                ..
            } if name == "lookup_symbol" && !is_error => {
                let loc: SymbolLocation = serde_json::from_str(&output)?;
                assert_eq!(loc.address, SYMBOL_MAIN_ADDR);
                saw_tool_result = true;
            }
            _ => {}
        }
    }
    assert!(saw_tool_call, "expected lookup_symbol ToolCall chunk");
    assert!(saw_tool_result, "expected lookup_symbol ToolResult chunk");

    let final_text = agent
        .last_response()
        .await?
        .ok_or("expected last_response")?;
    assert_eq!(agent.turn_count().await?, 1);
    agent.shutdown().await?;

    let recorded = observed_tools
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(recorded.len(), 1);
    Ok(final_text)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let reply = run_embedded_agent_demo().await?;
    writeln!(std::io::stdout(), "{reply}")?;
    assert!(reply.contains(SYMBOL_MAIN_ADDR));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_embedded_agent_example_runs() -> Result<(), Box<dyn Error>> {
        let reply = run_embedded_agent_demo().await?;
        assert_eq!(
            reply,
            format!("Symbol main is located at {SYMBOL_MAIN_ADDR}.")
        );
        Ok(())
    }
}
