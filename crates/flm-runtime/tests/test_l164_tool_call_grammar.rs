// verification-level: V5
//! Gate R for `L164.F.1`:
//! - `ToolArgGrammarAutomaton::compile` extracts `allowed_actions`, `compact_id_fields`, and
//!   `required_fields` generically from JSON Schema with zero hardcoded `"manage_tasks"` special case.
//! - `ToolArgGrammarAutomaton::mask_vocab_logits` masks vocabulary logits in-place over a real
//!   [`flm_tokenizer::Tokenizer`].
//! - `build_tool_call_json_schema` synthesizes grammar-compiler-ready JSON Schemas for
//!   `ToolChoice::Named` and `ToolChoice::Required` that compile cleanly under
//!   [`flm_engine::SchemaConstraint::from_str`].
//! - `AgentLoop::with_tool_choice` and `LocalBackend` wire `grammar_schema` end-to-end through the
//!   runtime decode worker.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{collections::HashMap, sync::Arc};

use flm_agent::{
    AgentBudgets, AgentLoop, InferenceBackend, Message, Policy, ToolChoice, ToolName, ToolRegistry,
    ToolSpec,
    grammar_automaton::{
        GrammarDecodeField, ToolArgGrammarAutomaton, build_tool_call_json_schema,
        build_tools_envelope_json_schema,
    },
};
use flm_common::GenerationConfig;
use flm_engine::{DevicePreference, Engine, SchemaConstraint, select_compute_device};
use flm_model::ModelConfig;
use flm_runtime::{LocalBackend, RuntimeOptions};
use flm_testkit::TinyModelSpec;
use flm_tokenizer::{BpeTokenizer, Tokenizer};

const MODEL_SEED: u64 = 0x1164_F100_5EED;

fn build_vocab_tokenizer() -> Arc<BpeTokenizer> {
    let mut vocab = HashMap::new();
    let pieces = [
        "<unk>",
        "<s>",
        "</s>",
        "inspect\"",
        "rotate_key\"",
        "drop_table\"",
        "task_01af\"",
        "sub_deadbeef\"",
        "job_9999\"",
        "task_UPPER\"",
        "{\"user\": \"",
        "alice\"",
        ", \"limit\": ",
        "5}",
        "NOT_JSON_GARBAGE",
    ];
    for (idx, &piece) in pieces.iter().enumerate() {
        let id = u32::try_from(idx).expect("vocab index fits u32");
        vocab.insert(piece.to_owned(), id);
    }
    Arc::new(BpeTokenizer::from_vocab(vocab, Some(2), Some(1)))
}

#[test]
fn test_l164_f1_generic_schema_compile_and_vocab_logit_masking() {
    // 1. Custom tool schema (not named "manage_tasks") with oneOf actions and a compact-ID pattern field
    let custom_schema = serde_json::json!({
        "type": "object",
        "required": ["action", "target_ref"],
        "oneOf": [
            {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "const": "inspect" },
                    "target_ref": { "type": "string", "pattern": "^(task|sub|tmr|qst|int|evt)_[0-9a-f]{1,16}$" }
                }
            },
            {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["rotate_key"] },
                    "target_ref": { "type": "string", "pattern": "^task_[0-9a-f]{1,16}$" }
                }
            }
        ]
    });

    let automaton = ToolArgGrammarAutomaton::compile("custom_ops_tool", &custom_schema);
    assert_eq!(
        automaton.allowed_actions(),
        &["inspect".to_owned(), "rotate_key".to_owned()],
        "ToolArgGrammarAutomaton must extract action variants generically for any tool name"
    );
    assert!(
        automaton.compact_id_fields().contains("target_ref"),
        "ToolArgGrammarAutomaton must detect CompactId pattern fields generically"
    );
    assert!(
        automaton.required_fields().contains("action")
            && automaton.required_fields().contains("target_ref"),
        "ToolArgGrammarAutomaton must extract required fields from schema"
    );

    // 2. Verify vocab-level logit masking over a real Tokenizer
    let tokenizer = build_vocab_tokenizer();
    let tok_inspect = tokenizer.token_to_id("inspect\"").expect("inspect token") as usize;
    let tok_rotate = tokenizer
        .token_to_id("rotate_key\"")
        .expect("rotate_key token") as usize;
    let tok_drop = tokenizer
        .token_to_id("drop_table\"")
        .expect("drop_table token") as usize;

    let mut action_logits = vec![1.0f32; tokenizer.vocab_size()];
    let allowed_actions = automaton.mask_vocab_logits(
        &GrammarDecodeField::ActionTag { current_prefix: "" },
        tokenizer.as_ref(),
        &mut action_logits,
    );
    assert!(allowed_actions >= 2);
    assert!(
        action_logits[tok_inspect].is_finite() && action_logits[tok_rotate].is_finite(),
        "valid action tokens must remain unmasked"
    );
    assert!(
        action_logits[tok_drop].is_infinite() && action_logits[tok_drop].is_sign_negative(),
        "invalid action token must be masked to -infinity"
    );

    let tok_valid_task = tokenizer
        .token_to_id("task_01af\"")
        .expect("task_01af token") as usize;
    let tok_valid_sub = tokenizer
        .token_to_id("sub_deadbeef\"")
        .expect("sub_deadbeef token") as usize;
    let tok_invalid_job = tokenizer.token_to_id("job_9999\"").expect("job_9999 token") as usize;
    let tok_invalid_upper = tokenizer
        .token_to_id("task_UPPER\"")
        .expect("task_UPPER token") as usize;

    let mut handle_logits = vec![1.0f32; tokenizer.vocab_size()];
    let allowed_handles = automaton.mask_vocab_logits(
        &GrammarDecodeField::CompactHandleId { current_prefix: "" },
        tokenizer.as_ref(),
        &mut handle_logits,
    );
    assert!(allowed_handles >= 2);
    assert!(
        handle_logits[tok_valid_task].is_finite() && handle_logits[tok_valid_sub].is_finite(),
        "valid CompactId handle tokens must remain unmasked"
    );
    assert!(
        handle_logits[tok_invalid_job].is_infinite()
            && handle_logits[tok_invalid_job].is_sign_negative(),
        "handle with invalid prefix must be masked to -infinity"
    );
    assert!(
        handle_logits[tok_invalid_upper].is_infinite()
            && handle_logits[tok_invalid_upper].is_sign_negative(),
        "handle with uppercase hex must be masked to -infinity"
    );
}

#[test]
fn test_l164_f1_tool_schemas_compile_under_engine_schema_constraint() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let specs = registry.tool_specs();
    let tokenizer = BpeTokenizer::dummy();

    // Named tool choice for manage_tasks (which has schemars $defs, descriptions, titles, oneOf, etc.)
    let named_choice = ToolChoice::Named("manage_tasks".to_owned());
    let manage_schema = build_tool_call_json_schema(&specs, Some(&named_choice))
        .expect("Named(manage_tasks) must produce a grammar JSON schema");
    let manage_schema_str = manage_schema.to_string();
    SchemaConstraint::from_str(&manage_schema_str, &tokenizer).expect(
        "sanitized manage_tasks grammar schema must compile cleanly in flm_engine::SchemaConstraint",
    );

    // Multi-tool envelope schema for ToolChoice::Required
    let subset: Vec<ToolSpec> = specs.into_iter().take(3).collect();
    let required_schema = build_tool_call_json_schema(&subset, Some(&ToolChoice::Required))
        .expect("ToolChoice::Required must produce an envelope union grammar schema");
    SchemaConstraint::from_str(&required_schema.to_string(), &tokenizer).expect(
        "ToolChoice::Required union envelope schema must compile cleanly in flm_engine::SchemaConstraint",
    );

    let envelope = build_tools_envelope_json_schema(&subset).expect("envelope schema");
    assert!(envelope.get("oneOf").is_some());
}

#[derive(Debug)]
struct ImmediateFinishHandle(bool);
impl flm_agent::GenerationHandle for ImmediateFinishHandle {
    fn next_event(
        &mut self,
    ) -> std::pin::Pin<Box<dyn Future<Output = Option<flm_agent::TokenEvent>> + Send + '_>> {
        let done = self.0;
        self.0 = true;
        Box::pin(async move {
            if done {
                None
            } else {
                Some(flm_agent::TokenEvent::Finish)
            }
        })
    }
    fn abort(&mut self) {}
}

#[derive(Debug)]
struct CapturingBackend {
    caps: flm_agent::BackendCaps,
    captured_grammar_schema: std::sync::Mutex<Option<String>>,
}
impl InferenceBackend for CapturingBackend {
    fn caps(&self) -> &flm_agent::BackendCaps {
        &self.caps
    }
    fn generate(
        &self,
        req: flm_agent::GenerateRequest,
    ) -> std::pin::Pin<
        Box<dyn Future<Output = Result<Box<dyn flm_agent::GenerationHandle>, String>> + Send + '_>,
    > {
        *self.captured_grammar_schema.lock().expect("capture mutex") = req.grammar_schema;
        Box::pin(async move {
            let handle: Box<dyn flm_agent::GenerationHandle> =
                Box::new(ImmediateFinishHandle(false));
            Ok(handle)
        })
    }
    fn count_tokens(&self, text: &str) -> Option<flm_agent::TokenCount> {
        Some(flm_agent::TokenCount::new(
            u32::try_from(text.len().div_euclid(4)).unwrap_or(1),
        ))
    }
}

#[tokio::test]
async fn test_l164_f1_local_backend_and_agent_loop_constrained_tool_decoding() {
    let tokenizer_bpe = build_vocab_tokenizer();
    let tokenizer: Arc<dyn Tokenizer> = tokenizer_bpe;
    let spec = TinyModelSpec {
        num_layers: 1,
        num_experts: 0,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: tokenizer.vocab_size(),
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string()).expect("valid tiny config");
    let device = select_compute_device(DevicePreference::Cpu).expect("CPU device");
    let model = Arc::new(
        flm_engine::state_machine::drivers::build_seeded_random_model(device, &config, MODEL_SEED),
    );
    let engine = Arc::new(
        Engine::new(model, Arc::clone(&tokenizer), GenerationConfig::default())
            .expect("Engine::new")
            .with_force_cpu(true),
    );
    let backend =
        LocalBackend::from_engine(engine, RuntimeOptions::default()).expect("LocalBackend");

    // Define a tool whose raw parameter schema includes schemars-like `title` and `description`
    // fields that previously caused `SchemaConstraint::from_str` to fail on `ToolChoice::Named`.
    let lookup_tool = ToolSpec::new(
        ToolName::new("lookup_user"),
        "Look up user record",
        serde_json::json!({
            "title": "LookupUserParams",
            "description": "Parameters for lookup_user",
            "type": "object",
            "properties": {
                "user": {
                    "description": "Username to look up",
                    "type": "string",
                    "enum": ["alice"]
                },
                "limit": {
                    "description": "Max rows",
                    "type": "integer",
                    "enum": [5]
                }
            },
            "required": ["user", "limit"],
            "additionalProperties": false
        }),
    );

    let agent_req = flm_agent::GenerateRequest {
        messages: Vec::new(),
        partial_token_ids: Some(vec![1]),
        temperature: 0.0,
        max_tokens: Some(flm_agent::TokenCount::new(8)),
        tools: vec![lookup_tool.clone()],
        tool_choice: Some(ToolChoice::Named("lookup_user".to_owned())),
        ..flm_agent::GenerateRequest::default()
    };

    let mut handle = backend
        .generate(agent_req)
        .await
        .expect("LocalBackend::generate with ToolChoice::Named");
    let mut output = String::new();
    while let Some(ev) = handle.next_event().await {
        match ev {
            flm_agent::TokenEvent::Content(chunk) => output.push_str(&chunk),
            flm_agent::TokenEvent::Finish => break,
            flm_agent::TokenEvent::Error(err) => {
                panic!("constrained tool generation failed: {err}")
            }
            flm_agent::TokenEvent::Queued { .. }
            | flm_agent::TokenEvent::Prefill { .. }
            | flm_agent::TokenEvent::Reasoning(_) => {}
        }
    }
    let parsed: serde_json::Value =
        serde_json::from_str(&output).expect("constrained decoding must emit valid JSON");
    assert_eq!(parsed["user"], serde_json::json!("alice"));
    assert_eq!(parsed["limit"], serde_json::json!(5));

    // Verify AgentLoop::with_tool_choice(ToolChoice::Required) populates grammar_schema on GenerateRequest
    let capturing = CapturingBackend {
        caps: backend.caps().clone(),
        captured_grammar_schema: std::sync::Mutex::new(None),
    };
    let registry = ToolRegistry::new(Policy::default_desktop());
    let loop_runner = AgentLoop::new(registry)
        .with_budgets(AgentBudgets {
            max_steps: 1,
            ..AgentBudgets::default()
        })
        .with_max_tokens(flm_agent::TokenCount::new(4))
        .with_zone0_prefix("System", vec![lookup_tool])
        .with_tool_choice(ToolChoice::Required);
    let outcome = loop_runner
        .run(&capturing, vec![Message::user("Look up alice")])
        .await;
    assert_eq!(outcome.finish_reason, flm_agent::FinishReason::Stop);
    let captured_schema = capturing
        .captured_grammar_schema
        .lock()
        .expect("capture mutex")
        .clone()
        .expect(
            "AgentLoop::with_tool_choice(Required) must populate GenerateRequest.grammar_schema",
        );
    SchemaConstraint::from_str(&captured_schema, tokenizer.as_ref())
        .expect("captured AgentLoop grammar_schema must compile in SchemaConstraint");
}
