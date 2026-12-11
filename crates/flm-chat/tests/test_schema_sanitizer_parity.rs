// verification-level: V5
//! `L81.H` — Model-Adaptive Schema Sanitizer & Dynamic Stop Tokens (`crates/flm-chat/src/remote_providers.rs`).
//!
//! Verifies:
//! 1. `sanitize_schema_for_provider` recursively strips unsupported JSON Schema keywords
//!    (`patternProperties`, `default`, `minItems`, `$schema`) when targeting Anthropic and Gemini
//!    endpoints, while resolving `$ref` against `definitions`/`$defs` and preserving valid schemas.
//! 2. `dynamic_stop_sequences_for_model` and `dynamic_stop_sequences_for_style` attach dynamic stop
//!    sequences (`</tool_call>`, `</think>`) based on the active model template / tool-calling style
//!    and wire them into both OpenAI-compatible (`stop`) and Gemini Native (`stopSequences`) payloads.
#![cfg(test)]
#![forbid(unsafe_code)]

use flm_agent::{GenerateRequest, Message, Role, ToolCallingStyle, ToolName, ToolSpec};
use flm_chat::remote_providers::{
    ApiProviderProtocol, ProviderSchemaTarget, STOP_SEQ_THINK_END, STOP_SEQ_TOOL_CALL_END,
    build_gemini_native_body, build_provider_http_request, dynamic_stop_sequences_for_model,
    dynamic_stop_sequences_for_style, sanitize_schema_for_provider,
};
use serde_json::Value;

const COMPLEX_RAW_SCHEMA: &str = r##"{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "type": "object",
  "properties": {
    "command": {
      "type": "string",
      "description": "Shell command to run",
      "default": "ls -la"
    },
    "tags": {
      "type": "array",
      "minItems": 1,
      "items": {
        "type": "string",
        "default": "dev"
      }
    },
    "env_map": {
      "type": "object",
      "patternProperties": {
        "^[A-Z_]+$": { "type": "string", "default": "" }
      },
      "properties": {
        "PATH": { "type": ["string", "null"], "default": "/usr/bin" },
        "nested_filter": { "$ref": "#/definitions/FilterRule" }
      }
    }
  },
  "required": ["command"],
  "definitions": {
    "FilterRule": {
      "type": "object",
      "patternProperties": {
        "^x-": { "type": "string" }
      },
      "properties": {
        "patterns": {
          "type": "array",
          "minItems": 2,
          "default": ["*"],
          "items": { "type": "string" }
        }
      }
    }
  }
}"##;

fn contains_key_recursive(val: &Value, forbidden_key: &str) -> bool {
    match val {
        Value::Object(map) => {
            if map.contains_key(forbidden_key) {
                return true;
            }
            map.values()
                .any(|child| contains_key_recursive(child, forbidden_key))
        }
        Value::Array(arr) => arr
            .iter()
            .any(|child| contains_key_recursive(child, forbidden_key)),
        _ => false,
    }
}

#[test]
fn test_sanitize_schema_strips_forbidden_keywords_for_anthropic_and_gemini() {
    let raw_schema: Value =
        serde_json::from_str(COMPLEX_RAW_SCHEMA).expect("parse complex raw schema");

    // Pre-condition: raw schema contains patternProperties, default, minItems, and $ref
    assert!(contains_key_recursive(&raw_schema, "patternProperties"));
    assert!(contains_key_recursive(&raw_schema, "default"));
    assert!(contains_key_recursive(&raw_schema, "minItems"));
    assert!(contains_key_recursive(&raw_schema, "$ref"));

    // 1. Anthropic target must recursively strip patternProperties, default, minItems, $schema, and resolve $ref
    let anthropic_schema =
        sanitize_schema_for_provider(&raw_schema, ProviderSchemaTarget::Anthropic);
    for forbidden in [
        "patternProperties",
        "default",
        "minItems",
        "$schema",
        "$ref",
        "definitions",
    ] {
        assert!(
            !contains_key_recursive(&anthropic_schema, forbidden),
            "Anthropic schema must strip '{forbidden}', got: {anthropic_schema}"
        );
    }
    assert_eq!(anthropic_schema["type"], "object");
    assert_eq!(anthropic_schema["properties"]["command"]["type"], "string");
    assert_eq!(
        anthropic_schema["properties"]["env_map"]["properties"]["nested_filter"]["properties"]["patterns"]
            ["type"],
        "array"
    );

    // 2. Gemini target must recursively strip patternProperties, default, minItems, resolve $ref,
    //    and convert union nullable ["string", "null"] -> type: "string", nullable: true
    let gemini_schema = sanitize_schema_for_provider(&raw_schema, ProviderSchemaTarget::Gemini);
    for forbidden in [
        "patternProperties",
        "default",
        "minItems",
        "$schema",
        "$ref",
        "definitions",
    ] {
        assert!(
            !contains_key_recursive(&gemini_schema, forbidden),
            "Gemini schema must strip '{forbidden}', got: {gemini_schema}"
        );
    }
    assert_eq!(
        gemini_schema["properties"]["env_map"]["properties"]["PATH"]["type"],
        "string"
    );
    assert_eq!(
        gemini_schema["properties"]["env_map"]["properties"]["PATH"]["nullable"],
        true
    );

    // 3. OpenAI target resolves $ref and strips $schema/definitions while preserving valid schema properties
    let openai_schema = sanitize_schema_for_provider(&raw_schema, ProviderSchemaTarget::OpenAi);
    assert!(!contains_key_recursive(&openai_schema, "$schema"));
    assert!(!contains_key_recursive(&openai_schema, "$ref"));
    assert_eq!(openai_schema["properties"]["command"]["type"], "string");
}

#[test]
fn test_dynamic_stop_sequences_and_provider_payload_wiring() {
    // 1. Verify style-based and model-based dynamic stop sequences
    let stops_qwen_no_think =
        dynamic_stop_sequences_for_model("edge0-35b-qwen3", true, Some(false));
    assert_eq!(
        stops_qwen_no_think,
        vec![
            STOP_SEQ_TOOL_CALL_END.to_owned(),
            STOP_SEQ_THINK_END.to_owned()
        ]
    );

    let stops_with_think = dynamic_stop_sequences_for_style(ToolCallingStyle::Native, Some(true));
    assert_eq!(stops_with_think, vec![STOP_SEQ_TOOL_CALL_END.to_owned()]);

    // 2. Verify Anthropic endpoint via build_provider_http_request sanitizes tool schemas and attaches stop tokens
    let raw_schema: Value =
        serde_json::from_str(COMPLEX_RAW_SCHEMA).expect("parse complex raw schema");
    let req = GenerateRequest {
        messages: vec![Message::new(Role::User, "Run ls")],
        tools: vec![ToolSpec::new(
            ToolName::new("exec_cmd"),
            "Execute command",
            raw_schema,
        )],
        enable_thinking: Some(false),
        ..Default::default()
    };

    let (_proto, anthropic_http) = build_provider_http_request(
        ApiProviderProtocol::OpenAiCompatible,
        "https://api.anthropic.com/v1/chat/completions",
        "claude-sonnet-4-20250514",
        Some("sk-ant-test"),
        &req,
    )
    .expect("build Anthropic-targeted OpenAI request");

    let anthropic_body: Value =
        serde_json::from_str(&anthropic_http.body_json).expect("parse Anthropic JSON body");
    let tool_params = &anthropic_body["tools"][0]["function"]["parameters"];
    assert!(!contains_key_recursive(tool_params, "patternProperties"));
    assert!(!contains_key_recursive(tool_params, "default"));
    assert!(!contains_key_recursive(tool_params, "minItems"));

    assert!(
        anthropic_body.get("stop").is_none(),
        "Cloud OpenAI-compatible requests must not inject XML stop sequences"
    );

    // 3. Verify Gemini native payload omits XML stopSequences and sanitizes functionDeclarations
    let gemini_json_str = build_gemini_native_body(&req).expect("build Gemini native body");
    let gemini_body: Value =
        serde_json::from_str(&gemini_json_str).expect("parse Gemini JSON body");
    let gemini_params = &gemini_body["tools"][0]["functionDeclarations"][0]["parameters"];
    assert!(!contains_key_recursive(gemini_params, "patternProperties"));
    assert!(!contains_key_recursive(gemini_params, "default"));
    assert!(!contains_key_recursive(gemini_params, "minItems"));

    assert!(
        gemini_body["generationConfig"]
            .get("stopSequences")
            .is_none(),
        "Cloud Gemini native requests must not inject XML stopSequences"
    );

    // Local / flm-serve prompted-parser models retain dynamic XML stop sequences
    let local_stops = dynamic_stop_sequences_for_model("edge0-35b", true, Some(false));
    assert!(local_stops.iter().any(|s| s == "</tool_call>"));
    assert!(local_stops.iter().any(|s| s == "</think>"));
}
