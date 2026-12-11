// verification-level: V5
#![forbid(unsafe_code)]
//! Integration and validation tests for the normative JSON Schema keyword table (`Track L143.C.2`).
//!
//! Enforces `docs/design/llama_cpp_parity_ecosystem.md` §3.3 item 3:
//! - Exact supported keyword table acceptance and rejection of outside keywords.
//! - Ported test schemas from `llama.cpp/tests/test-json-schema-to-grammar.cpp`.
//! - `test_l143_constrained_output_always_parses`: 1,000 generations with random logits under random grammars.
//! - Gate R: ignore `required` in schema compilation -> sampled outputs violate the schema and the test fails.
#![cfg(test)]

use std::sync::Arc;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_engine::{
    SamplingParams, SchemaConstraint, SchemaNode,
    grammar::json_schema::{
        FORMAT_DATE, FORMAT_DATE_TIME, FORMAT_TIME, FORMAT_UUID, KEY_ADDITIONAL_PROPERTIES,
        KEY_ALL_OF, KEY_ANY_OF, KEY_CONST, KEY_DEFS, KEY_ENUM, KEY_FORMAT, KEY_ITEMS,
        KEY_MAX_ITEMS, KEY_MAX_LENGTH, KEY_MAXIMUM, KEY_MIN_ITEMS, KEY_MIN_LENGTH, KEY_MINIMUM,
        KEY_ONE_OF, KEY_PATTERN, KEY_PREFIX_ITEMS, KEY_PROPERTIES, KEY_REF, KEY_REQUIRED, KEY_TYPE,
        SUPPORTED_KEYWORDS, compile_json_schema, compile_json_schema_with_options,
        is_supported_format, is_supported_keyword, is_supported_type, validate_json_schema,
    },
    sample_token,
};
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use serde_json::Value;

const SEED_PROPERTY_FUZZING: u64 = 20_260_929;
const MAX_GENERATION_STEPS: usize = 96;
const GENERATION_ITERATIONS_1000: usize = 1_000;

const TEST_KEYS: &[&str] = &["id", "name", "age", "active", "score", "tag"];
const TEST_STRINGS: &[&str] = &["alpha", "beta", "gamma", "open", "closed"];

fn build_property_test_words() -> Vec<String> {
    let mut words: Vec<String> = ["{", "}", "[", "]", ":", ": ", ",", " ", "\n", "\""]
        .into_iter()
        .map(str::to_owned)
        .collect();
    words.extend(TEST_KEYS.iter().map(|k| format!("\"{k}\"")));
    words.extend(TEST_KEYS.iter().map(|k| format!("\"{k}\": ")));
    words.extend(TEST_KEYS.iter().map(|k| format!("{k}\"")));
    words.extend(TEST_KEYS.iter().map(|&k| k.to_owned()));
    words.extend(TEST_STRINGS.iter().map(|s| format!("\"{s}\"")));
    words.extend(TEST_STRINGS.iter().map(|s| format!("\"{s}")));
    words.extend(TEST_STRINGS.iter().map(|s| format!("{s}\"")));
    words.extend(TEST_STRINGS.iter().map(|&s| s.to_owned()));
    words.extend(
        "0 1 2 3 4 5 6 7 8 9 10 20 25 42 50 100 0. 0.5 1.5 2.5 42.0 true false null <|role_end|>"
            .split_whitespace()
            .map(str::to_owned),
    );
    words
}

fn build_test_tokenizer() -> (Arc<dyn Tokenizer>, Arc<flm_engine::VocabTokens>) {
    let words = build_property_test_words();
    let mut vocab = std::collections::HashMap::new();
    let eos_id = match u32::try_from(words.len() - 1) {
        Ok(val) => val,
        Err(err) => panic!("EOS id conversion failed: {err}"),
    };
    for (idx, word) in words.into_iter().enumerate() {
        let token_id = match u32::try_from(idx) {
            Ok(id) => id,
            Err(err) => panic!("Token id conversion failed: {err}"),
        };
        vocab.insert(word, token_id);
    }
    let tok: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::from_vocab(vocab, Some(eos_id), Some(0)));
    let vocab_tokens = Arc::new(flm_engine::VocabTokens::from_tokenizer(tok.as_ref()));
    (tok, vocab_tokens)
}

#[test]
fn test_l143_every_supported_keyword_is_covered_and_accepted() {
    assert_eq!(SUPPORTED_KEYWORDS.len(), 21);

    let schemas: &[(&str, Value)] = &[
        ("type", serde_json::json!({ KEY_TYPE: "string" })),
        (
            "properties",
            serde_json::json!({ KEY_TYPE: "object", KEY_PROPERTIES: { "a": { KEY_TYPE: "string" } } }),
        ),
        (
            "required",
            serde_json::json!({ KEY_TYPE: "object", KEY_PROPERTIES: { "b": { KEY_TYPE: "integer" } }, KEY_REQUIRED: ["b"] }),
        ),
        (
            "additionalProperties_bool",
            serde_json::json!({ KEY_TYPE: "object", KEY_ADDITIONAL_PROPERTIES: false }),
        ),
        (
            "additionalProperties_schema",
            serde_json::json!({ KEY_TYPE: "object", KEY_ADDITIONAL_PROPERTIES: { KEY_TYPE: "number" } }),
        ),
        (
            "items",
            serde_json::json!({ KEY_TYPE: "array", KEY_ITEMS: { KEY_TYPE: "boolean" } }),
        ),
        (
            "prefixItems",
            serde_json::json!({ KEY_TYPE: "array", KEY_PREFIX_ITEMS: [{ KEY_TYPE: "string" }, { KEY_TYPE: "integer" }] }),
        ),
        (
            "minItems",
            serde_json::json!({ KEY_TYPE: "array", KEY_MIN_ITEMS: 1 }),
        ),
        (
            "maxItems",
            serde_json::json!({ KEY_TYPE: "array", KEY_MAX_ITEMS: 5 }),
        ),
        ("enum", serde_json::json!({ KEY_ENUM: ["foo", "bar", 42] })),
        ("const", serde_json::json!({ KEY_CONST: "exact_value" })),
        (
            "anyOf",
            serde_json::json!({ KEY_ANY_OF: [{ KEY_TYPE: "string" }, { KEY_TYPE: "null" }] }),
        ),
        (
            "oneOf",
            serde_json::json!({ KEY_ONE_OF: [{ KEY_TYPE: "integer" }, { KEY_TYPE: "boolean" }] }),
        ),
        (
            "allOf",
            serde_json::json!({
                KEY_ALL_OF: [
                    { KEY_PROPERTIES: { "x": { KEY_TYPE: "number" } } },
                    { KEY_PROPERTIES: { "y": { KEY_TYPE: "number" } } }
                ]
            }),
        ),
        (
            "ref_and_defs",
            serde_json::json!({
                KEY_DEFS: {
                    "Item": {
                        KEY_TYPE: "object",
                        KEY_PROPERTIES: { "val": { KEY_TYPE: "string" } },
                        KEY_REQUIRED: ["val"]
                    }
                },
                KEY_REF: "#/$defs/Item"
            }),
        ),
        (
            "minLength",
            serde_json::json!({ KEY_TYPE: "string", KEY_MIN_LENGTH: 2 }),
        ),
        (
            "maxLength",
            serde_json::json!({ KEY_TYPE: "string", KEY_MAX_LENGTH: 10 }),
        ),
        (
            "minimum",
            serde_json::json!({ KEY_TYPE: "integer", KEY_MINIMUM: 0 }),
        ),
        (
            "maximum",
            serde_json::json!({ KEY_TYPE: "integer", KEY_MAXIMUM: 100 }),
        ),
        (
            "pattern",
            serde_json::json!({ KEY_TYPE: "string", KEY_PATTERN: "^[a-zA-Z0-9_-]+$" }),
        ),
        (
            "format_date",
            serde_json::json!({ KEY_TYPE: "string", KEY_FORMAT: FORMAT_DATE }),
        ),
        (
            "format_time",
            serde_json::json!({ KEY_TYPE: "string", KEY_FORMAT: FORMAT_TIME }),
        ),
        (
            "format_date_time",
            serde_json::json!({ KEY_TYPE: "string", KEY_FORMAT: FORMAT_DATE_TIME }),
        ),
        (
            "format_uuid",
            serde_json::json!({ KEY_TYPE: "string", KEY_FORMAT: FORMAT_UUID }),
        ),
    ];

    for (name, schema) in schemas {
        match validate_json_schema(schema) {
            Ok(()) => {}
            Err(err) => panic!("Schema '{name}' failed validation unexpectedly: {err}"),
        }
        match compile_json_schema(schema) {
            Ok(_) => {}
            Err(err) => panic!("Schema '{name}' failed compilation unexpectedly: {err}"),
        }
    }

    for kw in SUPPORTED_KEYWORDS {
        assert!(
            is_supported_keyword(kw),
            "Keyword '{kw}' must be recognized as supported"
        );
    }
    for fmt in &[FORMAT_DATE, FORMAT_TIME, FORMAT_DATE_TIME, FORMAT_UUID] {
        assert!(
            is_supported_format(fmt),
            "Format '{fmt}' must be recognized as supported"
        );
    }
    for typ in &[
        "object",
        "array",
        "string",
        "integer",
        "number",
        "boolean",
        "null",
        "json_object",
    ] {
        assert!(
            is_supported_type(typ),
            "Type '{typ}' must be recognized as supported"
        );
    }
}

#[test]
fn test_l143_unsupported_keywords_fail_with_name() {
    let unsupported_keywords = &[
        "description",
        "title",
        "$schema",
        "default",
        "not",
        "multipleOf",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "patternProperties",
        "dependentRequired",
        "dependentSchemas",
        "if",
        "then",
        "else",
        "contains",
        "uniqueItems",
        "readOnly",
        "writeOnly",
        "examples",
        "$id",
        "$comment",
        "definitions",
        "customExtension",
    ];

    for kw in unsupported_keywords {
        assert!(
            !is_supported_keyword(kw),
            "Keyword '{kw}' must NOT be in supported table"
        );

        let root_schema = serde_json::json!({
            *kw: "forbidden_value"
        });
        match validate_json_schema(&root_schema) {
            Ok(()) => panic!("Unsupported keyword '{kw}' at root must fail validation"),
            Err(err) => {
                let err_msg = err.to_string();
                assert!(
                    err_msg.contains(kw),
                    "Error message must name the unsupported keyword '{kw}', got: '{err_msg}'"
                );
            }
        }

        let nested_prop_schema = serde_json::json!({
            KEY_TYPE: "object",
            KEY_PROPERTIES: {
                "field": {
                    KEY_TYPE: "string",
                    *kw: "forbidden_in_property"
                }
            }
        });
        match validate_json_schema(&nested_prop_schema) {
            Ok(()) => {
                panic!("Unsupported keyword '{kw}' nested in properties must fail validation")
            }
            Err(err) => {
                let err_msg = err.to_string();
                assert!(
                    err_msg.contains(kw),
                    "Error message must name the unsupported keyword '{kw}', got: '{err_msg}'"
                );
            }
        }

        let nested_items_schema = serde_json::json!({
            KEY_TYPE: "array",
            KEY_ITEMS: {
                KEY_TYPE: "integer",
                *kw: 42
            }
        });
        match validate_json_schema(&nested_items_schema) {
            Ok(()) => panic!("Unsupported keyword '{kw}' nested in items must fail validation"),
            Err(err) => {
                let err_msg = err.to_string();
                assert!(
                    err_msg.contains(kw),
                    "Error message must name the unsupported keyword '{kw}', got: '{err_msg}'"
                );
            }
        }

        let nested_defs_schema = serde_json::json!({
            KEY_DEFS: {
                "MyTypeDef": {
                    *kw: true
                }
            },
            KEY_TYPE: "string"
        });
        match validate_json_schema(&nested_defs_schema) {
            Ok(()) => panic!("Unsupported keyword '{kw}' nested in $defs must fail validation"),
            Err(err) => {
                let err_msg = err.to_string();
                assert!(
                    err_msg.contains(kw),
                    "Error message must name the unsupported keyword '{kw}', got: '{err_msg}'"
                );
            }
        }
    }
}

#[test]
fn test_l143_unsupported_formats_and_types_fail() {
    let unsupported_formats = &["email", "hostname", "ipv4", "ipv6", "uri", "iri"];
    for fmt in unsupported_formats {
        assert!(
            !is_supported_format(fmt),
            "Format '{fmt}' must NOT be in supported table"
        );
        let schema = serde_json::json!({
            KEY_TYPE: "string",
            KEY_FORMAT: fmt
        });
        match validate_json_schema(&schema) {
            Ok(()) => panic!("Unsupported format '{fmt}' must fail validation"),
            Err(err) => {
                let msg = err.to_string();
                assert!(
                    msg.contains(fmt),
                    "Error must name unsupported format '{fmt}', got: '{msg}'"
                );
            }
        }
    }

    let unsupported_types = &["function", "symbol", "undefined", "custom_type"];
    for typ in unsupported_types {
        assert!(
            !is_supported_type(typ),
            "Type '{typ}' must NOT be in supported table"
        );
        let schema = serde_json::json!({
            KEY_TYPE: typ
        });
        match validate_json_schema(&schema) {
            Ok(()) => panic!("Unsupported type '{typ}' must fail validation"),
            Err(err) => {
                let msg = err.to_string();
                assert!(
                    msg.contains(typ),
                    "Error must name unsupported type '{typ}', got: '{msg}'"
                );
            }
        }
    }

    let invalid_regex = serde_json::json!({
        KEY_TYPE: "string",
        KEY_PATTERN: "("
    });
    match validate_json_schema(&invalid_regex) {
        Ok(()) => panic!("Invalid regex pattern '(' must fail validation"),
        Err(err) => {
            let msg = err.to_string();
            assert!(
                msg.contains("regex"),
                "Error must indicate regex failure, got: '{msg}'"
            );
        }
    }

    let nonlocal_ref = serde_json::json!({
        KEY_REF: "https://example.com/schema.json"
    });
    match validate_json_schema(&nonlocal_ref) {
        Ok(()) => panic!("Non-local $ref must fail validation"),
        Err(err) => {
            let msg = err.to_string();
            assert!(
                msg.contains("non-local"),
                "Error must indicate non-local ref, got: '{msg}'"
            );
        }
    }
}

fn verify_schema_cases(test_cases: &[(&str, bool, Value)]) {
    for (name, expected_ok, schema) in test_cases {
        let val_res = validate_json_schema(schema);
        if *expected_ok {
            match val_res {
                Ok(()) => {}
                Err(err) => panic!("Ported test '{name}' failed validation unexpectedly: {err}"),
            }
            match compile_json_schema(schema) {
                Ok(_) => {}
                Err(err) => panic!("Ported test '{name}' failed compilation unexpectedly: {err}"),
            }
        } else {
            match val_res {
                Ok(()) => {
                    panic!("Ported test '{name}' was expected to fail validation but succeeded")
                }
                Err(err) => {
                    tracing::debug!(error = %err, "expected validation failure in ported test");
                }
            }
        }
    }
}

#[test]
fn test_l143_ported_upstream_llama_cpp_schemas_numeric() {
    let test_cases: &[(&str, bool, Value)] = &[
        (
            "min 0",
            true,
            serde_json::json!({ "type": "integer", "minimum": 0 }),
        ),
        (
            "min 1",
            true,
            serde_json::json!({ "type": "integer", "minimum": 1 }),
        ),
        (
            "min 3",
            true,
            serde_json::json!({ "type": "integer", "minimum": 3 }),
        ),
        (
            "min 9",
            true,
            serde_json::json!({ "type": "integer", "minimum": 9 }),
        ),
        (
            "min 10",
            true,
            serde_json::json!({ "type": "integer", "minimum": 10 }),
        ),
        (
            "min 25",
            true,
            serde_json::json!({ "type": "integer", "minimum": 25 }),
        ),
        (
            "max 30",
            true,
            serde_json::json!({ "type": "integer", "maximum": 30 }),
        ),
        (
            "min -5",
            true,
            serde_json::json!({ "type": "integer", "minimum": -5 }),
        ),
        (
            "min -123",
            true,
            serde_json::json!({ "type": "integer", "minimum": -123 }),
        ),
        (
            "max -5",
            true,
            serde_json::json!({ "type": "integer", "maximum": -5 }),
        ),
        (
            "max 1",
            true,
            serde_json::json!({ "type": "integer", "maximum": 1 }),
        ),
        (
            "max 100",
            true,
            serde_json::json!({ "type": "integer", "maximum": 100 }),
        ),
        (
            "min 0 max 23",
            true,
            serde_json::json!({ "type": "integer", "minimum": 0, "maximum": 23 }),
        ),
        (
            "min 15 max 300",
            true,
            serde_json::json!({ "type": "integer", "minimum": 15, "maximum": 300 }),
        ),
        (
            "min 5 max 30",
            true,
            serde_json::json!({ "type": "integer", "minimum": 5, "maximum": 30 }),
        ),
        (
            "min -123 max 42",
            true,
            serde_json::json!({ "type": "integer", "minimum": -123, "maximum": 42 }),
        ),
        (
            "min -10 max 10",
            true,
            serde_json::json!({ "type": "integer", "minimum": -10, "maximum": 10 }),
        ),
        (
            "unknown type",
            false,
            serde_json::json!({ "type": "unknown_type" }),
        ),
        ("invalid type", false, serde_json::json!({ "type": 123 })),
        ("empty schema (any value)", true, serde_json::json!({})),
        (
            "exotic formats",
            true,
            serde_json::json!({
                "items": [
                    { "format": "date" },
                    { "format": "uuid" },
                    { "format": "time" },
                    { "format": "date-time" }
                ]
            }),
        ),
        ("string", true, serde_json::json!({ "type": "string" })),
        (
            "string w/ min length 1",
            true,
            serde_json::json!({ "type": "string", "minLength": 1 }),
        ),
        (
            "string w/ min length 3",
            true,
            serde_json::json!({ "type": "string", "minLength": 3 }),
        ),
        (
            "string w/ max length",
            true,
            serde_json::json!({ "type": "string", "maxLength": 5 }),
        ),
        (
            "string w/ min & max length",
            true,
            serde_json::json!({ "type": "string", "minLength": 1, "maxLength": 5 }),
        ),
    ];
    verify_schema_cases(test_cases);
}

#[test]
fn test_l143_ported_upstream_llama_cpp_schemas_structural() {
    let test_cases: &[(&str, bool, Value)] = &[
        ("boolean", true, serde_json::json!({ "type": "boolean" })),
        ("integer", true, serde_json::json!({ "type": "integer" })),
        ("string const", true, serde_json::json!({ "const": "foo" })),
        ("non-string const", true, serde_json::json!({ "const": 42 })),
        (
            "non-string enum",
            true,
            serde_json::json!({ "enum": [1, 2, 3] }),
        ),
        (
            "string array",
            true,
            serde_json::json!({ "type": "array", "items": { "type": "string" } }),
        ),
        (
            "nullable string array",
            true,
            serde_json::json!({
                "type": "array",
                "items": { "anyOf": [{ "type": "string" }, { "type": "null" }] }
            }),
        ),
        (
            "tuple1",
            true,
            serde_json::json!({
                "type": "array",
                "prefixItems": [{ "type": "string" }, { "type": "number" }]
            }),
        ),
        (
            "tuple2",
            true,
            serde_json::json!({
                "type": "array",
                "prefixItems": [{ "type": "boolean" }]
            }),
        ),
        (
            "array with empty items",
            true,
            serde_json::json!({ "type": "array", "items": {} }),
        ),
        ("number", true, serde_json::json!({ "type": "number" })),
        (
            "minItems",
            true,
            serde_json::json!({ "type": "array", "items": { "type": "string" }, "minItems": 2 }),
        ),
        (
            "maxItems 0",
            true,
            serde_json::json!({ "type": "array", "items": { "type": "string" }, "maxItems": 0 }),
        ),
        (
            "maxItems 1",
            true,
            serde_json::json!({ "type": "array", "items": { "type": "string" }, "maxItems": 1 }),
        ),
        (
            "maxItems 2",
            true,
            serde_json::json!({ "type": "array", "items": { "type": "string" }, "maxItems": 2 }),
        ),
        (
            "min + maxItems",
            true,
            serde_json::json!({ "type": "array", "items": { "type": "string" }, "minItems": 1, "maxItems": 3 }),
        ),
        (
            "simple regexp",
            true,
            serde_json::json!({ "type": "string", "pattern": "^[0-9]+$" }),
        ),
        (
            "regexp escapes",
            true,
            serde_json::json!({ "type": "string", "pattern": "^\\[[0-9]+\\]$" }),
        ),
        (
            "required props in original order",
            true,
            serde_json::json!({
                "type": "object",
                "properties": { "b": { "type": "string" }, "a": { "type": "string" } },
                "required": ["b", "a"]
            }),
        ),
        (
            "1 optional prop",
            true,
            serde_json::json!({
                "type": "object",
                "properties": { "a": { "type": "string" } }
            }),
        ),
        (
            "additional props",
            true,
            serde_json::json!({
                "type": "object",
                "properties": { "a": { "type": "string" } },
                "additionalProperties": true
            }),
        ),
        (
            "additional props (false)",
            true,
            serde_json::json!({
                "type": "object",
                "properties": { "a": { "type": "string" } },
                "additionalProperties": false
            }),
        ),
        (
            "additional props (schema)",
            true,
            serde_json::json!({
                "type": "object",
                "properties": { "a": { "type": "string" } },
                "additionalProperties": { "type": "number" }
            }),
        ),
        (
            "top-level $ref",
            true,
            serde_json::json!({
                "$defs": { "foo": { "type": "string" } },
                "$ref": "#/$defs/foo"
            }),
        ),
        (
            "anyOf",
            true,
            serde_json::json!({
                "anyOf": [{ "type": "string" }, { "type": "number" }]
            }),
        ),
        (
            "oneOf",
            true,
            serde_json::json!({
                "oneOf": [{ "type": "string" }, { "type": "boolean" }]
            }),
        ),
        (
            "allOf with enum schema",
            true,
            serde_json::json!({
                "$defs": {
                    "foo": { "type": "string", "enum": ["a", "b"] }
                },
                "allOf": [{ "$ref": "#/$defs/foo" }]
            }),
        ),
        (
            "allOf with multiple enum schemas",
            true,
            serde_json::json!({
                "$defs": {
                    "foo": { "type": "string", "enum": ["a", "b", "c"] },
                    "bar": { "type": "string", "enum": ["b", "c", "d"] }
                },
                "allOf": [
                    { "$ref": "#/$defs/foo" },
                    { "$ref": "#/$defs/bar" }
                ]
            }),
        ),
        (
            "regexp with unbalanced parentheses",
            false,
            serde_json::json!({
                "type": "string",
                "pattern": "("
            }),
        ),
    ];

    verify_schema_cases(test_cases);
}

mod l143_json_schema_generative;
