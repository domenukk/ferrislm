use super::*;

fn validate_value_against_schema(val: &Value, schema: &SchemaNode) -> bool {
    match schema {
        SchemaNode::Any => true,
        SchemaNode::Null => val.is_null(),
        SchemaNode::Boolean => val.is_boolean(),
        SchemaNode::Integer(int_s) => {
            if let Some(i) = val.as_i64() {
                let min_ok = int_s.minimum.is_none_or(|min| i >= min);
                let max_ok = int_s.maximum.is_none_or(|max| i <= max);
                min_ok && max_ok
            } else {
                false
            }
        }
        SchemaNode::Number(num_s) => {
            if let Some(f) = val.as_f64() {
                let min_ok = num_s.minimum.is_none_or(|min| {
                    let min_f = i32::try_from(min).map_or(f64::MIN, f64::from);
                    f >= min_f
                });
                let max_ok = num_s.maximum.is_none_or(|max| {
                    let max_f = i32::try_from(max).map_or(f64::MAX, f64::from);
                    f <= max_f
                });
                min_ok && max_ok
            } else {
                false
            }
        }
        SchemaNode::String(str_s) => {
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
        SchemaNode::Array(arr_s) => {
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
        SchemaNode::Object(obj_s) => {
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
        SchemaNode::Union(variants) => variants
            .iter()
            .any(|v| validate_value_against_schema(val, v)),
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
    let span = match u64::try_from(max.saturating_sub(min).saturating_add(1)) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, "u64 conversion fallback");
            1
        }
    };
    let offset = match i64::try_from(rng.next() % span) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, "i64 conversion fallback");
            0
        }
    };
    min + offset
}

fn rand_bool_ratio(rng: &mut RomuDuoJrRand, numerator: u64, denominator: u64) -> bool {
    (rng.next() % denominator.max(1)) < numerator
}

fn rand_f32_sym(rng: &mut RomuDuoJrRand, half_span: f32) -> f32 {
    let raw_val = match u16::try_from((rng.next() >> 48) & 0xFFFF) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, "u16 conversion fallback");
            0
        }
    };
    let unit = f32::from(raw_val) / 65535.0_f32;
    ((unit * 2.0) - 1.0) * half_span
}

fn generate_random_schema_value(rng: &mut RomuDuoJrRand, depth: usize) -> Value {
    if depth >= 2 {
        let leaf_type = rand_range_usize(rng, 0, 5);
        return match leaf_type {
            0 => {
                let choice = TEST_STRINGS
                    .get(rand_range_usize(rng, 0, TEST_STRINGS.len()))
                    .copied()
                    .unwrap_or("alpha");
                serde_json::json!({ "type": "string", "const": choice })
            }
            1 => {
                let min = rand_range_i64_inclusive(rng, 0, 5);
                let max = rand_range_i64_inclusive(rng, 10, 50);
                serde_json::json!({ "type": "integer", "minimum": min, "maximum": max })
            }
            2 => {
                let min = rand_range_i64_inclusive(rng, 0, 5);
                let max = rand_range_i64_inclusive(rng, 10, 50);
                serde_json::json!({ "type": "number", "minimum": min, "maximum": max })
            }
            3 => serde_json::json!({ "type": "boolean" }),
            _ => serde_json::json!({ "type": "null" }),
        };
    }

    let node_type = rand_range_usize(rng, 0, 6);
    match node_type {
        0 => generate_random_object_schema_value(rng, depth),
        1 => generate_random_array_schema_value(rng, depth),
        2 => {
            let choice = TEST_STRINGS
                .get(rand_range_usize(rng, 0, TEST_STRINGS.len()))
                .copied()
                .unwrap_or("open");
            serde_json::json!({ "type": "string", "enum": [choice, "closed"] })
        }
        3 => {
            let min = rand_range_i64_inclusive(rng, 0, 5);
            let max = rand_range_i64_inclusive(rng, 10, 50);
            serde_json::json!({ "type": "integer", "minimum": min, "maximum": max })
        }
        4 => serde_json::json!({ "type": "boolean" }),
        _ => {
            let b1 = generate_random_schema_value(rng, depth + 1);
            let b2 = generate_random_schema_value(rng, depth + 1);
            serde_json::json!({ "anyOf": [b1, b2] })
        }
    }
}

fn generate_random_object_schema_value(rng: &mut RomuDuoJrRand, depth: usize) -> Value {
    let prop_count = rand_range_usize(rng, 1, 3);
    let mut props_map = serde_json::Map::new();
    let mut required = Vec::new();
    let mut available_keys = TEST_KEYS.to_vec();

    for _ in 0..prop_count {
        if available_keys.is_empty() {
            break;
        }
        let key_idx = rand_range_usize(rng, 0, available_keys.len());
        let key = available_keys.remove(key_idx);
        let sub_val = generate_random_schema_value(rng, depth + 1);
        if rand_bool_ratio(rng, 7, 10) {
            required.push(Value::String(key.to_owned()));
        }
        props_map.insert(key.to_owned(), sub_val);
    }
    if required.is_empty()
        && let Some((first_k, _)) = props_map.iter().next()
    {
        required.push(Value::String(first_k.clone()));
    }

    serde_json::json!({
        "type": "object",
        "properties": props_map,
        "required": required,
        "additionalProperties": false
    })
}

fn generate_random_array_schema_value(rng: &mut RomuDuoJrRand, depth: usize) -> Value {
    let item_val = generate_random_schema_value(rng, depth + 1);
    let min_items = rand_range_usize(rng, 0, 2);
    let max_items = rand_range_usize(rng, min_items, 3);
    serde_json::json!({
        "type": "array",
        "items": item_val,
        "minItems": min_items,
        "maxItems": max_items
    })
}

fn run_single_generative_iteration(
    rng: &mut RomuDuoJrRand,
    vocab: &Arc<flm_engine::VocabTokens>,
    tokenizer: &Arc<dyn Tokenizer>,
) -> flm_common::Result<()> {
    let schema_json = generate_random_schema_value(rng, 0);
    let schema = compile_json_schema(&schema_json)?;
    let constraint = SchemaConstraint::with_vocab_tokens(schema.clone(), Arc::clone(vocab));
    let vocab_size = vocab.vocab_size();
    let eos_id = vocab.eos_id();

    let mut history = Vec::new();
    let mut generated_text = String::new();
    let params = SamplingParams::default()
        .with_temperature(0.8)
        .with_top_p(0.9)
        .with_repetition_penalty(1.15)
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

    let parsed_res: Result<Value, _> = serde_json::from_str(&generated_text);
    let val = match parsed_res {
        Ok(v) => v,
        Err(err) => {
            panic!("Generated text must parse as valid JSON: '{generated_text}', error: {err}")
        }
    };

    assert!(
        validate_value_against_schema(&val, &schema.root),
        "Parsed value {val:?} must strictly validate against schema {:?}",
        schema.root
    );
    Ok(())
}

#[test]
fn test_l143_constrained_output_always_parses() -> flm_common::Result<()> {
    let mut rng = RomuDuoJrRand::with_seed(SEED_PROPERTY_FUZZING);
    let (tok, vocab) = build_test_tokenizer();

    for _ in 0..GENERATION_ITERATIONS_1000 {
        run_single_generative_iteration(&mut rng, &vocab, &tok)?;
    }
    Ok(())
}

#[test]
fn test_l143_gate_r_ignore_required_violates_schema() -> flm_common::Result<()> {
    let (tok, vocab) = build_test_tokenizer();
    let vocab_size = vocab.vocab_size();
    let eos_id = vocab.eos_id();

    let strict_schema_json = serde_json::json!({
        "type": "object",
        "properties": {
            "id": { "type": "integer" },
            "name": { "type": "string", "const": "alpha" }
        },
        "required": ["id", "name"],
        "additionalProperties": false
    });

    // 1. Normal compilation preserves required constraints:
    let normal_schema = compile_json_schema_with_options(&strict_schema_json, false)?;
    let normal_constraint =
        SchemaConstraint::with_vocab_tokens(normal_schema.clone(), Arc::clone(&vocab));
    let mut rng = RomuDuoJrRand::with_seed(42);

    let mut normal_history = Vec::new();
    let mut normal_text = String::new();
    let normal_params = SamplingParams::default()
        .with_temperature(0.7)
        .with_seed(12345)
        .with_schema_constraint(normal_constraint);

    for _ in 0..MAX_GENERATION_STEPS {
        let mut logits = vec![0.0f32; vocab_size];
        for l in &mut logits {
            *l = rand_f32_sym(&mut rng, 2.0);
        }
        let token = sample_token(&mut logits, &normal_history, &normal_params)?;
        if eos_id == Some(token) {
            break;
        }
        let tok_str = tok.decode(&[token], false)?;
        normal_text.push_str(&tok_str);
        normal_history.push(token);
    }

    let normal_val: Value = match serde_json::from_str(&normal_text) {
        Ok(v) => v,
        Err(err) => {
            panic!("Normal generated text must parse as valid JSON: '{normal_text}', error: {err}")
        }
    };
    assert!(
        validate_value_against_schema(&normal_val, &normal_schema.root),
        "Normal output {normal_val:?} must strictly satisfy required constraints"
    );
    assert!(
        normal_val.get("id").is_some(),
        "Normal output must contain 'id'"
    );
    assert!(
        normal_val.get("name").is_some(),
        "Normal output must contain 'name'"
    );

    // 2. Gate R mutation: ignore_required in schema compilation treats required properties as optional.
    let relaxed_schema = compile_json_schema_with_options(&strict_schema_json, true)?;
    assert!(
        match &relaxed_schema.root {
            SchemaNode::Object(obj) => obj.required.is_empty(),
            _ => false,
        },
        "Gate R mutation must omit required properties during compilation"
    );

    let relaxed_constraint =
        SchemaConstraint::with_vocab_tokens(relaxed_schema, Arc::clone(&vocab));
    let mut relaxed_history = Vec::new();
    let mut relaxed_text = String::new();
    let relaxed_params = SamplingParams::default()
        .with_temperature(0.1)
        .with_seed(999)
        .with_schema_constraint(relaxed_constraint);

    // Bias logits toward empty object "{}" completion
    for _ in 0..MAX_GENERATION_STEPS {
        let mut logits = vec![-10.0f32; vocab_size];
        // Give high logit to "{" and "}" to close object without required fields
        logits[0] = 10.0; // "{"
        logits[1] = 10.0; // "}"
        if let Some(eos) = eos_id {
            logits[eos as usize] = 8.0;
        }
        let token = sample_token(&mut logits, &relaxed_history, &relaxed_params)?;
        if eos_id == Some(token) {
            break;
        }
        let tok_str = tok.decode(&[token], false)?;
        relaxed_text.push_str(&tok_str);
        relaxed_history.push(token);
    }

    let relaxed_val: Value = match serde_json::from_str(&relaxed_text) {
        Ok(v) => v,
        Err(err) => panic!(
            "Relaxed generated text must parse as valid JSON: '{relaxed_text}', error: {err}"
        ),
    };

    // The output produced under ignored required properties is "{}" which VIOLATES the original strict schema!
    let satisfies_original = validate_value_against_schema(&relaxed_val, &normal_schema.root);
    assert!(
        !satisfies_original,
        "Gate R: output {relaxed_val:?} generated under ignored required MUST violate original schema"
    );
    assert!(
        relaxed_val.get("id").is_none(),
        "Relaxed output must omit 'id'"
    );
    assert!(
        relaxed_val.get("name").is_none(),
        "Relaxed output must omit 'name'"
    );

    Ok(())
}
