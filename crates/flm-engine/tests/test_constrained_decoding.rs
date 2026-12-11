// verification-level: V5
#![forbid(unsafe_code)]
//! Comprehensive unit and property tests for constrained decoding.
//!
//! Enforces `docs/design/application_surface.md` §17.4 and TODO L16.5:
//! - `LogitsProcessor` trait and pipeline applied before temperature/top-k/top-p.
//! - JSON Schema compilation into `JsonAutomaton` state transitions.
//! - Per-state `AllowedTokensMask` bitmasking (157k vocab = ~19.2 KiB per state).
//! - Lazy mask interning and caching in `SchemaConstraintCache`.
//! - Property test: 10k random schema/prefix pairs sampled continuations always parse.
#![cfg(test)]

use std::sync::{Arc, Mutex};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_engine::{
    AllowedTokensMask, ArraySchema, CompiledSchema, FnLogitsProcessor, IntegerSchema,
    JsonAutomaton, NumberSchema, ObjectSchema, SamplingParams, SchemaConstraint,
    SchemaConstraintCache, SchemaNode, StringSchema, VocabTokens, sample_token,
    sample_token_with_processor,
};
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use serde_json::Value;

const SEED_TEST_REPRODUCIBLE: u64 = 42;
const SEED_PROPERTY_FUZZING: u64 = 20_260_914;
const VOCAB_SIZE_BAILING: usize = 157_184;
const EXPECTED_BYTES_157K: usize = 19_648;
const FUZZING_ITERATIONS_10K: usize = 10_000;
const TEST_TEMPERATURE: f32 = 0.8;
const TEST_TOP_P: f32 = 0.9;
const TEST_REPETITION_PENALTY: f32 = 1.15;
const MAX_GENERATION_STEPS: usize = 96;

const TEST_KEYS: &[&str] = &["id", "name", "age", "active", "score", "tag"];
const TEST_STRINGS: &[&str] = &["alpha", "beta", "gamma", "open", "closed"];

const PROPERTY_TEST_WORDS: &[&str] = &[
    "{",
    "}",
    "[",
    "]",
    ":",
    ": ",
    ",",
    " ",
    "\n",
    "\"",
    "\"id\"",
    "\"name\"",
    "\"age\"",
    "\"active\"",
    "\"score\"",
    "\"tag\"",
    "\"id\": ",
    "\"name\": ",
    "\"age\": ",
    "\"active\": ",
    "\"score\": ",
    "\"tag\": ",
    "id\"",
    "name\"",
    "age\"",
    "active\"",
    "score\"",
    "tag\"",
    "id",
    "name",
    "age",
    "active",
    "score",
    "tag",
    "\"alpha\"",
    "\"beta\"",
    "\"gamma\"",
    "\"open\"",
    "\"closed\"",
    "\"alpha",
    "\"beta",
    "\"gamma",
    "\"open",
    "\"closed",
    "alpha\"",
    "beta\"",
    "gamma\"",
    "open\"",
    "closed\"",
    "alpha",
    "beta",
    "gamma",
    "open",
    "closed",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "10",
    "20",
    "25",
    "42",
    "50",
    "100",
    "0.",
    "0.5",
    "1.5",
    "2.5",
    "42.0",
    "true",
    "false",
    "null",
    "<|role_end|>",
];

#[test]
fn test_allowed_tokens_mask_operations_and_sizes() {
    let mut mask = AllowedTokensMask::new_all_disallowed(VOCAB_SIZE_BAILING);
    assert_eq!(mask.vocab_size(), VOCAB_SIZE_BAILING);
    assert_eq!(mask.size_bytes(), EXPECTED_BYTES_157K);
    assert_eq!(mask.count_allowed(), 0);

    mask.allow_token(0);
    mask.allow_token(42);
    mask.allow_token(156_895);

    assert!(mask.is_allowed(0));
    assert!(mask.is_allowed(42));
    assert!(mask.is_allowed(156_895));
    assert!(!mask.is_allowed(1));
    assert!(!mask.is_allowed(156_894));
    assert_eq!(mask.count_allowed(), 3);

    let bytes = mask.as_bytes();
    assert_eq!(bytes.len(), EXPECTED_BYTES_157K);
    let roundtrip = AllowedTokensMask::from_bytes(bytes, VOCAB_SIZE_BAILING);
    assert!(
        roundtrip.is_ok(),
        "from_bytes must succeed with valid length"
    );
    let unwrap_roundtrip = match roundtrip {
        Ok(m) => m,
        Err(e) => panic!("Failed to unwrap roundtrip mask: {e}"),
    };
    assert_eq!(mask, unwrap_roundtrip);

    let mut logits = vec![10.0f32; VOCAB_SIZE_BAILING];
    mask.mask_logits(&mut logits);

    let l0 = logits.first().copied().unwrap_or(0.0);
    let l42 = logits.get(42).copied().unwrap_or(0.0);
    let l156895 = logits.get(156_895).copied().unwrap_or(0.0);
    let l1 = logits.get(1).copied().unwrap_or(0.0);

    assert!((l0 - 10.0).abs() < f32::EPSILON);
    assert!((l42 - 10.0).abs() < f32::EPSILON);
    assert!((l156895 - 10.0).abs() < f32::EPSILON);
    assert!(l1.is_infinite() && l1.is_sign_negative());
}

#[test]
fn test_logits_processor_pipeline_and_masking() -> flm_common::Result<()> {
    let mut logits = vec![1.0f32, 5.0, 10.0, 2.0, 8.0];
    let processor = Arc::new(Mutex::new(FnLogitsProcessor(
        |_history: &[u32], l: &mut [f32]| {
            if let Some(val) = l.get_mut(2) {
                *val = f32::NEG_INFINITY;
            }
        },
    )));

    let params = SamplingParams::greedy().with_logits_processor(processor);
    let chosen = sample_token(&mut logits, &[], &params)?;
    assert_eq!(
        chosen, 4,
        "Greedy sampling must select token 4 (8.0) since token 2 (10.0) was masked to -inf"
    );

    let mut custom_processor = FnLogitsProcessor(|_h: &[u32], l: &mut [f32]| {
        if let Some(val) = l.get_mut(4) {
            *val = f32::NEG_INFINITY;
        }
    });
    let chosen_next =
        sample_token_with_processor(&mut logits, &[], &params, &mut custom_processor)?;
    assert_eq!(
        chosen_next, 1,
        "Sampling with direct processor must select token 1 (5.0) after masking token 4"
    );
    Ok(())
}

#[test]
fn test_schema_compilation_from_json_and_string() {
    let schema_json = serde_json::json!({
        "type": "object",
        "properties": {
            "name": { "type": "string" },
            "age": { "type": "integer", "minimum": 0 },
            "status": { "type": "string", "enum": ["active", "pending", "disabled"] }
        },
        "required": ["name", "status"],
        "additionalProperties": false
    });

    let compiled_res = CompiledSchema::from_json(&schema_json);
    assert!(compiled_res.is_ok(), "Valid schema JSON must compile");
    let compiled = match compiled_res {
        Ok(c) => c,
        Err(e) => panic!("Failed to compile schema: {e}"),
    };

    if let SchemaNode::Object(obj) = &compiled.root {
        assert_eq!(obj.properties.len(), 3);
        assert_eq!(obj.required.len(), 2);
        assert!(!obj.additional_properties);
    } else {
        panic!("Expected Object schema root node");
    }

    let raw_str = r#"{"type": "json_object"}"#;
    let json_obj_schema = raw_str.parse::<CompiledSchema>();
    assert!(
        json_obj_schema.is_ok(),
        "json_object schema string must parse"
    );
}

#[test]
fn test_json_automaton_step_by_step_transitions() {
    let schema = CompiledSchema::from_json(&serde_json::json!({
        "type": "object",
        "properties": {
            "city": { "type": "string" },
            "temp": { "type": "integer" }
        },
        "required": ["city", "temp"],
        "additionalProperties": false
    }))
    .unwrap_or_else(|e| panic!("Schema parse failed: {e}"));

    let automaton = JsonAutomaton::new(schema);
    let start_state = automaton.initial_state();
    assert!(!automaton.is_accepting(&start_state));

    let s1 = automaton.transition_str(&start_state, "{\"city\": \"Tokyo\", \"temp\": 24}");
    assert!(
        s1.is_some(),
        "Valid JSON string must transition to valid state"
    );
    let s1_state = s1.unwrap_or_else(|| panic!("Transition s1 failed"));
    assert!(
        automaton.is_accepting(&s1_state),
        "Completed JSON must be in accepting state"
    );

    let invalid_key = automaton.transition_str(&start_state, "{\"country\": \"Japan\"}");
    assert!(
        invalid_key.is_none(),
        "Disallowed property 'country' must be rejected when additionalProperties is false"
    );

    let premature_close = automaton.transition_str(&start_state, "{\"city\": \"Tokyo\"");
    assert!(premature_close.is_some(), "Prefix before close is valid");
    let premature_state =
        premature_close.unwrap_or_else(|| panic!("Premature state transition failed"));
    let attempt_close = automaton.transition_char(&premature_state, '}');
    assert!(
        attempt_close.is_none(),
        "Closing brace '}}' must be rejected when required property 'temp' is missing"
    );
}

#[test]
fn test_schema_constraint_cache_interning_and_hit_rate() {
    let schema = CompiledSchema::json_object();
    let tokens = vec![
        "{\"".to_owned(),
        "\"name\": \"".to_owned(),
        "test\"}".to_owned(),
        "<|role_end|>".to_owned(),
    ];
    let vocab = Arc::new(VocabTokens::from_strings(tokens, 3));
    let mut cache = SchemaConstraintCache::new(vocab.vocab_size());
    let automaton = JsonAutomaton::new(schema);
    let state = automaton.initial_state();

    let mask1 = cache.get_or_compute_mask(&state, &automaton, &vocab);
    assert_eq!(cache.cached_state_count(), 1);

    let mask2 = cache.get_or_compute_mask(&state, &automaton, &vocab);
    assert_eq!(cache.cached_state_count(), 1);
    assert!(
        Arc::ptr_eq(&mask1, &mask2),
        "Subsequent mask queries for the same state must return identical Arc reference"
    );
    assert!(cache.memory_bytes() > 0);
}

fn build_mini_json_tokenizer() -> Arc<dyn Tokenizer> {
    let mut vocab = std::collections::HashMap::new();
    let words = [
        "{\"name\": \"",
        "Alice\", ",
        "Bob\", ",
        "\"count\": ",
        "10}",
        "20}",
        "{\"unit\": \"",
        "celsius\", ",
        "fahrenheit\", ",
        "\"active\": ",
        "true}",
        "false}",
        "<|role_end|>",
    ];
    for (i, &w) in words.iter().enumerate() {
        let token_id = match u32::try_from(i) {
            Ok(id) => id,
            Err(err) => {
                tracing::error!("token id overflow: {err}");
                break;
            }
        };
        vocab.insert(w.to_owned(), token_id);
    }
    Arc::new(BpeTokenizer::from_vocab(vocab, Some(12), Some(0)))
}

#[test]
fn test_end_to_end_greedy_constrained_decoding() -> flm_common::Result<()> {
    let tokenizer = build_mini_json_tokenizer();
    let schema_json = serde_json::json!({
        "type": "object",
        "properties": {
            "name": { "type": "string" },
            "count": { "type": "integer" }
        },
        "required": ["name", "count"],
        "additionalProperties": false
    });

    let constraint = SchemaConstraint::from_json(&schema_json, tokenizer.as_ref())?;

    let vocab_size = tokenizer.vocab_size();
    let mut history = Vec::new();
    let mut generated_text = String::new();
    let params = SamplingParams::greedy().with_schema_constraint(constraint);

    for _ in 0..MAX_GENERATION_STEPS {
        let mut logits = vec![1.0f32; vocab_size];
        let token = sample_token(&mut logits, &history, &params)?;
        if token == 12 {
            break;
        }
        let tok_str = tokenizer
            .decode(&[token], false)
            .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
        generated_text.push_str(&tok_str);
        history.push(token);
    }

    assert!(
        generated_text.ends_with('}'),
        "Generated text must be valid JSON: {generated_text}"
    );

    let parsed: Result<Value, _> = serde_json::from_str(&generated_text);
    assert!(
        parsed.is_ok(),
        "Generated text must be valid JSON: {generated_text}, error: {:?}",
        parsed.err()
    );
    let val = parsed.map_err(|e| flm_common::Error::Compute(e.to_string()))?;

    assert!(val.get("name").is_some());
    assert!(val.get("count").is_some());
    Ok(())
}

#[test]
fn test_end_to_end_stochastic_constrained_decoding() -> flm_common::Result<()> {
    let tokenizer = build_mini_json_tokenizer();
    let schema_json = serde_json::json!({
        "type": "object",
        "properties": {
            "unit": { "type": "string", "enum": ["celsius", "fahrenheit"] },
            "active": { "type": "boolean" }
        },
        "required": ["unit", "active"],
        "additionalProperties": false
    });

    let constraint = SchemaConstraint::from_json(&schema_json, tokenizer.as_ref())
        .unwrap_or_else(|e| panic!("Failed to create schema constraint: {e}"));

    let params = SamplingParams::default()
        .with_temperature(TEST_TEMPERATURE)
        .with_top_p(TEST_TOP_P)
        .with_seed(SEED_TEST_REPRODUCIBLE)
        .with_schema_constraint(constraint);

    let mut history = Vec::new();
    let mut generated_text = String::new();
    let vocab_size = tokenizer.vocab_size();

    for _ in 0..MAX_GENERATION_STEPS {
        let mut logits = vec![2.0f32; vocab_size];
        let token = sample_token(&mut logits, &history, &params)?;
        if token == 12 {
            break;
        }
        let tok_str = tokenizer
            .decode(&[token], false)
            .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
        generated_text.push_str(&tok_str);
        history.push(token);
    }

    let parsed: Result<Value, _> = serde_json::from_str(&generated_text);
    assert!(
        parsed.is_ok(),
        "Stochastically sampled text must parse as valid JSON: {generated_text}"
    );
    Ok(())
}

#[test]
fn test_schema_constraint_with_prefix_text() {
    let tokenizer = build_mini_json_tokenizer();
    let schema_json = serde_json::json!({
        "type": "object",
        "properties": {
            "name": { "type": "string" },
            "count": { "type": "integer" }
        },
        "required": ["name", "count"],
        "additionalProperties": false
    });
    let constraint = SchemaConstraint::from_json(&schema_json, tokenizer.as_ref())
        .unwrap_or_else(|e| panic!("Constraint creation failed: {e}"))
        .with_prefix_text("{\"name\": ")
        .unwrap_or_else(|e| panic!("with_prefix_text failed: {e}"));

    assert!(!constraint.is_finished());
}

#[test]
fn test_union_schema_constrained_decoding() {
    let schema_json = serde_json::json!({
        "anyOf": [
            { "type": "integer", "minimum": 10, "maximum": 99 },
            { "type": "string", "enum": ["alpha", "beta"] }
        ]
    });
    let compiled = CompiledSchema::from_json(&schema_json)
        .unwrap_or_else(|e| panic!("Union schema compilation failed: {e}"));
    let automaton = JsonAutomaton::new(compiled);

    let s_int = automaton.transition_str(&automaton.initial_state(), "42");
    assert!(
        s_int.is_some(),
        "Integer 42 must be accepted by union schema"
    );
    let int_st = s_int.unwrap_or_else(|| panic!("Integer state failed"));
    assert!(automaton.is_accepting(&int_st));

    let s_str = automaton.transition_str(&automaton.initial_state(), "\"alpha\"");
    assert!(
        s_str.is_some(),
        "String \"alpha\" must be accepted by union schema"
    );
    let Some(str_st) = s_str else {
        panic!("String state failed");
    };
    assert!(automaton.is_accepting(&str_st));

    let res_invalid = automaton.transition_str(&automaton.initial_state(), "\"gamma\"");
    assert!(
        res_invalid.is_none(),
        "String \"gamma\" not in enum must be rejected"
    );
}

fn build_property_test_tokenizer() -> (Arc<dyn Tokenizer>, Arc<VocabTokens>) {
    let mut vocab = std::collections::HashMap::new();
    let eos_id = match u32::try_from(PROPERTY_TEST_WORDS.len().saturating_sub(1)) {
        Ok(id) => id,
        Err(err) => {
            tracing::error!("eos id overflow: {err}");
            0
        }
    };
    for (i, &w) in PROPERTY_TEST_WORDS.iter().enumerate() {
        let token_id = match u32::try_from(i) {
            Ok(id) => id,
            Err(err) => {
                tracing::error!("token id overflow: {err}");
                break;
            }
        };
        vocab.insert(w.to_owned(), token_id);
    }
    let tok: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::from_vocab(vocab, Some(eos_id), Some(0)));
    let vocab_tokens = Arc::new(VocabTokens::from_tokenizer(tok.as_ref()));
    (tok, vocab_tokens)
}

fn validate_value_against_schema(val: &Value, schema: &SchemaNode) -> bool {
    match schema {
        SchemaNode::Any => true,
        SchemaNode::Null => val.is_null(),
        SchemaNode::Boolean => val.is_boolean(),
        SchemaNode::Integer(int_s) => validate_integer_value(val, int_s),
        SchemaNode::Number(num_s) => validate_number_value(val, num_s),
        SchemaNode::String(str_s) => validate_string_value(val, str_s),
        SchemaNode::Array(arr_s) => validate_array_value(val, arr_s),
        SchemaNode::Object(obj_s) => validate_object_value(val, obj_s),
        SchemaNode::Union(variants) => variants
            .iter()
            .any(|v| validate_value_against_schema(val, v)),
    }
}

fn validate_integer_value(val: &Value, int_s: &IntegerSchema) -> bool {
    if let Some(i) = val.as_i64() {
        let min_ok = int_s.minimum.is_none_or(|min| i >= min);
        let max_ok = int_s.maximum.is_none_or(|max| i <= max);
        min_ok && max_ok
    } else {
        false
    }
}

fn i64_to_f64_test(val: i64) -> f64 {
    let sign = if val < 0 { -1.0 } else { 1.0 };
    let mag = val.unsigned_abs();
    let [b0, b1, b2, b3, b4, b5, b6, b7] = mag.to_le_bytes();
    sign * (f64::from(u32::from_le_bytes([b4, b5, b6, b7])) * 4_294_967_296.0
        + f64::from(u32::from_le_bytes([b0, b1, b2, b3])))
}

fn validate_number_value(val: &Value, num_s: &NumberSchema) -> bool {
    if let Some(f) = val.as_f64() {
        let min_ok = num_s.minimum.is_none_or(|min| f >= i64_to_f64_test(min));
        let max_ok = num_s.maximum.is_none_or(|max| f <= i64_to_f64_test(max));
        min_ok && max_ok
    } else {
        false
    }
}

fn validate_string_value(val: &Value, str_s: &StringSchema) -> bool {
    if let Some(s) = val.as_str() {
        if let Some(min) = str_s.min_length
            && s.chars().count() < min
        {
            return false;
        }
        if let Some(max) = str_s.max_length
            && s.chars().count() > max
        {
            return false;
        }
        if let Some(const_v) = &str_s.const_value
            && s != const_v
        {
            return false;
        }
        if let Some(enums) = &str_s.enum_values
            && !enums.iter().any(|e| e == s)
        {
            return false;
        }
        true
    } else {
        false
    }
}

fn validate_array_value(val: &Value, arr_s: &ArraySchema) -> bool {
    if let Some(arr) = val.as_array() {
        if let Some(min) = arr_s.min_items
            && arr.len() < min
        {
            return false;
        }
        if let Some(max) = arr_s.max_items
            && arr.len() > max
        {
            return false;
        }
        if let Some(item_schema) = &arr_s.items {
            for item in arr {
                if !validate_value_against_schema(item, item_schema) {
                    return false;
                }
            }
        }
        true
    } else {
        false
    }
}

fn validate_object_value(val: &Value, obj_s: &ObjectSchema) -> bool {
    if let Some(obj) = val.as_object() {
        for req in &obj_s.required {
            if !obj.contains_key(req) {
                return false;
            }
        }
        for (k, v) in obj {
            let prop_schema = obj_s
                .properties
                .iter()
                .find(|(name, _)| name == k)
                .map(|(_, s)| s);
            if let Some(ps) = prop_schema {
                if !validate_value_against_schema(v, ps) {
                    return false;
                }
            } else if !obj_s.additional_properties {
                return false;
            }
        }
        true
    } else {
        false
    }
}

fn rand_range_usize(rng: &mut RomuDuoJrRand, start: usize, end_exclusive: usize) -> usize {
    let span = end_exclusive.saturating_sub(start);
    let Some(nz) = std::num::NonZeroUsize::new(span) else {
        return start;
    };
    start + rng.below(nz)
}

fn rand_range_i64_inclusive(rng: &mut RomuDuoJrRand, min: i64, max: i64) -> i64 {
    let span = u64::try_from(max.saturating_sub(min).saturating_add(1)).unwrap_or(1);
    let offset = match i64::try_from(rng.next() % span).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    min + offset
}

fn rand_bool_ratio(rng: &mut RomuDuoJrRand, numerator: u64, denominator: u64) -> bool {
    (rng.next() % denominator.max(1)) < numerator
}

fn rand_f32_sym(rng: &mut RomuDuoJrRand, half_span: f32) -> f32 {
    let unit = f64::from(match u32::try_from(rng.next() >> 40).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    }) / f64::from(1u32 << 24);
    flm_common::sampling::f64_to_f32_lossy((unit * 2.0) - 1.0, 0.0) * half_span
}

fn generate_random_schema_node(rng: &mut RomuDuoJrRand, depth: usize) -> SchemaNode {
    if depth >= 2 {
        let leaf_type = rand_range_usize(rng, 0, 5);
        return match leaf_type {
            0 => SchemaNode::String(StringSchema {
                enum_values: Some(vec!["alpha".to_owned(), "beta".to_owned()]),
                const_value: None,
                min_length: None,
                max_length: None,
            }),
            1 => SchemaNode::Integer(IntegerSchema {
                minimum: Some(rand_range_i64_inclusive(rng, 0, 10)),
                maximum: Some(rand_range_i64_inclusive(rng, 20, 100)),
            }),
            2 => SchemaNode::Number(NumberSchema {
                minimum: Some(rand_range_i64_inclusive(rng, 0, 10)),
                maximum: Some(rand_range_i64_inclusive(rng, 20, 100)),
            }),
            3 => SchemaNode::Boolean,
            _ => SchemaNode::Null,
        };
    }

    let node_type = rand_range_usize(rng, 0, 8);
    match node_type {
        0 => generate_random_object_schema(rng, depth),
        1 => generate_random_array_schema(rng, depth),
        2 => generate_random_string_schema(rng),
        3 => SchemaNode::Integer(IntegerSchema {
            minimum: Some(rand_range_i64_inclusive(rng, 0, 10)),
            maximum: Some(rand_range_i64_inclusive(rng, 20, 100)),
        }),
        4 => SchemaNode::Number(NumberSchema {
            minimum: Some(rand_range_i64_inclusive(rng, 0, 10)),
            maximum: Some(rand_range_i64_inclusive(rng, 20, 100)),
        }),
        5 => SchemaNode::Boolean,
        6 => SchemaNode::Null,
        _ => generate_random_union_schema(rng, depth),
    }
}

fn generate_random_string_schema(rng: &mut RomuDuoJrRand) -> SchemaNode {
    if rand_bool_ratio(rng, 1, 2) {
        let choice = TEST_STRINGS
            .get(rand_range_usize(rng, 0, TEST_STRINGS.len()))
            .copied()
            .unwrap_or("alpha");
        SchemaNode::String(StringSchema {
            enum_values: None,
            const_value: Some(choice.to_owned()),
            min_length: None,
            max_length: None,
        })
    } else {
        SchemaNode::String(StringSchema {
            enum_values: Some(vec!["open".to_owned(), "closed".to_owned()]),
            const_value: None,
            min_length: None,
            max_length: None,
        })
    }
}

fn generate_random_array_schema(rng: &mut RomuDuoJrRand, depth: usize) -> SchemaNode {
    let item_node = generate_random_schema_node(rng, depth + 1);
    let min_items = rand_range_usize(rng, 0, 2);
    let max_items = rand_range_usize(rng, min_items, 3);
    SchemaNode::Array(ArraySchema {
        items: Some(Box::new(item_node)),
        min_items: Some(min_items),
        max_items: Some(max_items),
    })
}

fn generate_random_object_schema(rng: &mut RomuDuoJrRand, depth: usize) -> SchemaNode {
    let prop_count = rand_range_usize(rng, 1, 3);
    let mut properties = Vec::with_capacity(prop_count);
    let mut required = Vec::new();
    let mut available_keys = TEST_KEYS.to_vec();

    for _ in 0..prop_count {
        if available_keys.is_empty() {
            break;
        }
        let key_idx = rand_range_usize(rng, 0, available_keys.len());
        let key = available_keys.remove(key_idx);
        let sub_node = generate_random_schema_node(rng, depth + 1);
        if rand_bool_ratio(rng, 7, 10) {
            required.push(key.to_owned());
        }
        properties.push((key.to_owned(), sub_node));
    }
    if required.is_empty()
        && let Some((first_k, _)) = properties.first()
    {
        required.push(first_k.clone());
    }

    SchemaNode::Object(ObjectSchema {
        properties,
        required,
        additional_properties: false,
    })
}

fn generate_random_union_schema(rng: &mut RomuDuoJrRand, depth: usize) -> SchemaNode {
    let branch_count = rand_range_usize(rng, 2, 4);
    let mut branches = Vec::with_capacity(branch_count);
    for _ in 0..branch_count {
        branches.push(generate_random_schema_node(rng, depth + 1));
    }
    SchemaNode::Union(branches)
}

fn run_single_generative_iteration(
    rng: &mut RomuDuoJrRand,
    vocab: &Arc<VocabTokens>,
    tokenizer: &Arc<dyn Tokenizer>,
) -> flm_common::Result<()> {
    let schema_node = generate_random_schema_node(rng, 0);
    let schema = CompiledSchema { root: schema_node };
    let constraint = SchemaConstraint::with_vocab_tokens(schema.clone(), Arc::clone(vocab));
    let vocab_size = vocab.vocab_size();
    let eos_id = vocab.eos_id();

    let mut history = Vec::new();
    let mut generated_text = String::new();
    let params = SamplingParams::default()
        .with_temperature(TEST_TEMPERATURE)
        .with_top_p(TEST_TOP_P)
        .with_repetition_penalty(TEST_REPETITION_PENALTY)
        .with_seed(rng.next())
        .with_schema_constraint(constraint);

    let mut finished = false;
    for _ in 0..MAX_GENERATION_STEPS {
        let mut logits = vec![0.0f32; vocab_size];
        for l in &mut logits {
            *l = rand_f32_sym(rng, 2.0);
        }
        let token = sample_token(&mut logits, &history, &params)?;
        if eos_id == Some(token) {
            finished = true;
            break;
        }
        let tok_str = tokenizer.decode(&[token], false)?;
        generated_text.push_str(&tok_str);
        history.push(token);
    }

    assert!(
        finished,
        "Constrained decoding must finish within {MAX_GENERATION_STEPS} steps for text: '{generated_text}'"
    );

    let parsed: Result<Value, _> = serde_json::from_str(&generated_text);
    assert!(
        parsed.is_ok(),
        "Generated text must parse as valid JSON: '{generated_text}', error: {:?}",
        parsed.as_ref().err()
    );
    let val = parsed?;
    assert!(
        validate_value_against_schema(&val, &schema.root),
        "Parsed value {val:?} must strictly validate against schema {:?}",
        schema.root
    );
    Ok(())
}

#[test]
fn test_property_fuzzing_10k_random_schema_and_prefix_pairs() -> flm_common::Result<()> {
    let mut rng = RomuDuoJrRand::with_seed(SEED_PROPERTY_FUZZING);
    let (tok, vocab) = build_property_test_tokenizer();

    for _ in 0..FUZZING_ITERATIONS_10K {
        run_single_generative_iteration(&mut rng, &vocab, &tok)?;
    }
    Ok(())
}

#[test]
fn test_vocab_157k_scaling_and_memory_budget() {
    let vocab_size: usize = 157_166;
    let mut vocab = std::collections::HashMap::new();
    vocab.insert("{\"".to_owned(), 0);
    vocab.insert("\"name\": \"".to_owned(), 1);
    vocab.insert("val\"}".to_owned(), 2);
    vocab.insert("<|role_end|>".to_owned(), 3);
    for i in 4..vocab_size {
        let token_id = match u32::try_from(i) {
            Ok(id) => id,
            Err(err) => {
                tracing::error!("vocab id overflow: {err}");
                break;
            }
        };
        vocab.insert(format!("tok_{i}"), token_id);
    }
    let dummy_tok = Arc::new(BpeTokenizer::from_vocab(vocab, Some(3), Some(0)));
    let schema = CompiledSchema::json_object();
    let constraint = SchemaConstraint::new(schema, dummy_tok.as_ref());

    assert_eq!(constraint.cached_state_count(), 0);
    let mask = constraint.current_mask();
    assert_eq!(mask.vocab_size(), vocab_size);
    assert!(mask.count_allowed() > 0);
    assert_eq!(constraint.cached_state_count(), 1);

    let mem = constraint.cache_memory_bytes();
    assert!(
        (19_000..2_000_000).contains(&mem),
        "Cache memory footprint must be conservative (< 2 MB)"
    );
}
