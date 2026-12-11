// verification-level: V5
//! Unit and integration tests for built-in agent tools.
#![cfg(test)]

use std::error::Error;

use flm_agent::{
    Permission, Policy, Tool, ToolCallRequest, ToolRegistry,
    tools::{
        BatteryTool, CalculatorTool, ClockTool, ConversationHistoryIndex, ConversationSearchTool,
        DeviceInfoTool, MemoryGetTool, MemoryPutTool, MemoryStore, RandomTool, civil_from_days,
        evaluate_expression, format_iso8601_utc,
    },
    types::ToolName,
};
use serde_json::json;

#[test]
fn test_clock_tool_and_calendar_math() -> Result<(), Box<dyn Error>> {
    // 1. Calendar math verification
    // 1970-01-01 is epoch day 0
    assert_eq!(civil_from_days(0), (1970, 1, 1));
    assert_eq!(format_iso8601_utc(0), "1970-01-01T00:00:00Z");

    // 2000-01-01 (leap year era boundary)
    // Days from 1970-01-01 to 2000-01-01 = 10957 days
    assert_eq!(civil_from_days(10957), (2000, 1, 1));

    // 2024-02-29 (leap day)
    // Days to 2024-02-29 = 19782 days
    assert_eq!(civil_from_days(19782), (2024, 2, 29));

    // Known timestamp: 2026-09-14 12:00:00 UTC = 1789387200
    let iso = format_iso8601_utc(1_789_387_200);
    assert_eq!(iso, "2026-09-14T12:00:00Z");

    // 2. Tool execution
    let clock = ClockTool::new();
    assert_eq!(clock.name().as_str(), "clock");
    assert_eq!(clock.permission(), Permission::Pure);

    // Default / all format
    let res_all = clock.execute_sync(&json!({}))?;
    assert!(res_all.get("iso8601").is_some());
    assert!(res_all.get("utc").is_some());
    assert!(res_all.get("epoch_seconds").is_some());
    assert!(res_all.get("epoch_millis").is_some());

    // Epoch format
    let res_epoch = clock.execute_sync(&json!({ "format": "epoch" }))?;
    assert!(res_epoch.get("epoch_seconds").is_some());
    assert!(res_epoch.get("iso8601").is_none());

    // UTC format
    let res_utc = clock.execute_sync(&json!({ "format": "utc" }))?;
    assert!(res_utc.get("utc").is_some());
    assert!(res_utc.get("epoch_seconds").is_none());

    // Invalid format argument
    let err_invalid = clock.execute_sync(&json!({ "format": "unsupported" }));
    assert!(err_invalid.is_err());
    Ok(())
}

#[test]
fn test_calculator_tool_arithmetic_and_precedence() -> Result<(), Box<dyn Error>> {
    let calc = CalculatorTool::new();
    assert_eq!(calc.name().as_str(), "calculator");
    assert_eq!(calc.permission(), Permission::Pure);

    // Basic arithmetic and precedence
    assert!((evaluate_expression("2 + 3 * 4")? - 14.0).abs() < 1e-6);
    assert!((evaluate_expression("(2 + 3) * 4")? - 20.0).abs() < 1e-6);
    assert!((evaluate_expression("100 - 50 / 2")? - 75.0).abs() < 1e-6);
    assert!((evaluate_expression("10 % 3")? - 1.0).abs() < 1e-6);
    assert!((evaluate_expression("2 ^ 3")? - 8.0).abs() < 1e-6);
    assert!((evaluate_expression("2 ^ 3 ^ 2")? - 512.0).abs() < 1e-6);

    // Unary plus and minus
    assert!((evaluate_expression("-5 + 10")? - 5.0).abs() < 1e-6);
    assert!((evaluate_expression("+3 * -4")? - -12.0).abs() < 1e-6);
    assert!((evaluate_expression("-(3 + 4)")? - -7.0).abs() < 1e-6);

    // Tool execution output format
    let res = calc.execute_sync(&json!({ "expression": "3 * (4 + 5)" }))?;
    let val = res
        .get("result")
        .and_then(serde_json::Value::as_f64)
        .ok_or("result missing")?;
    assert!((val - 27.0).abs() < 1e-6);
    assert_eq!(res.get("formatted"), Some(&json!("27")));
    Ok(())
}

#[test]
fn test_calculator_tool_constants_and_functions() -> Result<(), Box<dyn Error>> {
    // Constants
    let pi_val = evaluate_expression("pi")?;
    assert!((pi_val - std::f64::consts::PI).abs() < 1e-10);

    let e_val = evaluate_expression("e")?;
    assert!((e_val - std::f64::consts::E).abs() < 1e-10);

    // Functions
    assert!((evaluate_expression("sqrt(144)")? - 12.0).abs() < 1e-6);
    assert!((evaluate_expression("abs(-42.5)")? - 42.5).abs() < 1e-6);
    assert!((evaluate_expression("ceil(4.1)")? - 5.0).abs() < 1e-6);
    assert!((evaluate_expression("floor(4.9)")? - 4.0).abs() < 1e-6);
    assert!((evaluate_expression("round(3.7)")? - 4.0).abs() < 1e-6);
    assert!((evaluate_expression("round(3.2)")? - 3.0).abs() < 1e-6);

    // Trigonometry
    let sin_val = evaluate_expression("sin(pi / 2)")?;
    assert!((sin_val - 1.0).abs() < 1e-10);
    let cos_val = evaluate_expression("cos(0)")?;
    assert!((cos_val - 1.0).abs() < 1e-10);
    let tan_val = evaluate_expression("tan(0)")?;
    assert!(tan_val.abs() < 1e-10);

    // Logarithms and exponential
    let ln_val = evaluate_expression("ln(e)")?;
    assert!((ln_val - 1.0).abs() < 1e-10);
    assert!((evaluate_expression("log10(1000)")? - 3.0).abs() < 1e-6);
    assert!((evaluate_expression("log2(256)")? - 8.0).abs() < 1e-6);
    let exp_val = evaluate_expression("exp(1)")?;
    assert!((exp_val - std::f64::consts::E).abs() < 1e-10);

    // Multi-arg functions
    assert!((evaluate_expression("pow(2, 10)")? - 1024.0).abs() < 1e-6);
    assert!((evaluate_expression("min(10, 5, 20)")? - 5.0).abs() < 1e-6);
    assert!((evaluate_expression("max(10, 5, 20)")? - 20.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn test_calculator_tool_errors_and_safety() {
    let calc = CalculatorTool::new();

    // Division by zero
    let err_div = evaluate_expression("10 / 0");
    let Err(msg_div) = err_div else {
        panic!("expected division by zero error");
    };
    assert!(msg_div.contains("division by zero"));

    // Modulo by zero
    let err_mod = evaluate_expression("10 % 0");
    let Err(msg_mod) = err_mod else {
        panic!("expected modulo by zero error");
    };
    assert!(msg_mod.contains("modulo by zero"));

    // Square root of negative number
    let err_sqrt = evaluate_expression("sqrt(-4)");
    let Err(msg_sqrt) = err_sqrt else {
        panic!("expected negative sqrt error");
    };
    assert!(msg_sqrt.contains("negative number"));

    // Logarithm of non-positive
    let err_ln = evaluate_expression("ln(0)");
    assert!(err_ln.is_err());
    let err_log = evaluate_expression("log10(-10)");
    assert!(err_log.is_err());

    // Syntax errors
    assert!(evaluate_expression("3 + * 4").is_err());
    assert!(evaluate_expression("(3 + 4").is_err());
    assert!(evaluate_expression("unknown_func(5)").is_err());

    // Missing argument
    let err_no_arg = calc.execute_sync(&json!({}));
    assert!(err_no_arg.is_err());
}

#[test]
fn test_random_tool_seeded_replay() -> Result<(), Box<dyn Error>> {
    let rand_tool = RandomTool::new();
    assert_eq!(rand_tool.name().as_str(), "random");
    assert_eq!(rand_tool.permission(), Permission::Pure);

    let seed: u64 = 987_654_321;
    let res1 = rand_tool.execute_sync(&json!({
        "type": "integer",
        "min": 10,
        "max": 100,
        "seed": seed
    }))?;

    let res2 = rand_tool.execute_sync(&json!({
        "type": "integer",
        "min": 10,
        "max": 100,
        "seed": seed
    }))?;

    assert_eq!(res1.get("result"), res2.get("result"));
    let val = res1
        .get("result")
        .and_then(serde_json::Value::as_i64)
        .ok_or("integer result missing")?;
    assert!((10..=100).contains(&val));
    Ok(())
}

#[test]
fn test_random_tool_types() -> Result<(), Box<dyn Error>> {
    let rand_tool = RandomTool::new();

    let res_float = rand_tool.execute_sync(&json!({
        "type": "float",
        "min": 0.5,
        "max": 1.5,
        "seed": 42
    }))?;
    let float_val = res_float
        .get("result")
        .and_then(serde_json::Value::as_f64)
        .ok_or("float result missing")?;
    assert!((0.5..1.5).contains(&float_val));

    let res_bool = rand_tool.execute_sync(&json!({
        "type": "boolean",
        "seed": 42
    }))?;
    assert!(
        res_bool
            .get("result")
            .is_some_and(serde_json::Value::is_boolean)
    );

    let choices = json!(["apple", "banana", "cherry"]);
    let res_choice = rand_tool.execute_sync(&json!({
        "type": "choice",
        "choices": choices,
        "seed": 42
    }))?;
    let chosen = res_choice
        .get("result")
        .and_then(serde_json::Value::as_str)
        .ok_or("choice result missing")?;
    assert!(["apple", "banana", "cherry"].contains(&chosen));
    Ok(())
}

#[test]
fn test_random_tool_error_handling() {
    let rand_tool = RandomTool::new();

    let err_range = rand_tool.execute_sync(&json!({
        "type": "integer",
        "min": 100,
        "max": 10
    }));
    assert!(err_range.is_err());

    let err_empty_choices = rand_tool.execute_sync(&json!({
        "type": "choice",
        "choices": []
    }));
    assert!(err_empty_choices.is_err());
}

#[test]
fn test_memory_store_and_tools() -> Result<(), Box<dyn Error>> {
    let store = MemoryStore::new();
    assert!(store.is_empty());

    let put_tool = MemoryPutTool::new(store.clone());
    let get_tool = MemoryGetTool::new(store.clone());

    assert_eq!(put_tool.name().as_str(), "memory_put");
    assert_eq!(put_tool.permission(), Permission::WriteLocal);
    assert_eq!(get_tool.name().as_str(), "memory_get");
    assert_eq!(get_tool.permission(), Permission::ReadLocal);

    // 1. Get on missing key is not an error: `found: false` with a null `value`
    //    (contract documented in prompts/tools/memory_get.tmpl.md).
    let missing_res = get_tool.execute_sync(&json!({ "key": "user_name" }))?;
    assert_eq!(missing_res.get("found"), Some(&json!(false)));
    assert_eq!(missing_res.get("value"), Some(&serde_json::Value::Null));
    assert_eq!(missing_res.get("key"), Some(&json!("user_name")));

    // 2. Put simple value
    let put_res1 = put_tool.execute_sync(&json!({ "key": "user_name", "value": "Alice" }))?;
    assert_eq!(put_res1.get("status"), Some(&json!("stored")));
    assert_eq!(
        put_res1.get("previous_value"),
        Some(&serde_json::Value::Null)
    );

    // 3. Get newly stored value
    let get_res1 = get_tool.execute_sync(&json!({ "key": "user_name" }))?;
    assert_eq!(get_res1.get("value"), Some(&json!("Alice")));

    // 4. Overwrite value
    let put_res2 = put_tool.execute_sync(&json!({ "key": "user_name", "value": "Bob" }))?;
    assert_eq!(put_res2.get("previous_value"), Some(&json!("Alice")));

    let get_res2 = get_tool.execute_sync(&json!({ "key": "user_name" }))?;
    assert_eq!(get_res2.get("value"), Some(&json!("Bob")));

    // 5. Store complex JSON object
    let complex_obj = json!({
        "preferences": { "theme": "dark", "language": "rust" },
        "tags": ["agent", "flm"]
    });
    put_tool.execute_sync(&json!({ "key": "settings", "value": complex_obj }))?;

    assert_eq!(store.len(), 2);
    let keys = store.keys();
    assert!(keys.contains(&"user_name".to_owned()));
    assert!(keys.contains(&"settings".to_owned()));

    // 6. Direct store manipulation
    let removed = store.remove("user_name");
    assert_eq!(removed, Some(json!("Bob").into()));
    assert_eq!(store.len(), 1);

    store.clear();
    assert!(store.is_empty());
    Ok(())
}

#[test]
fn test_device_info_and_battery_tools() -> Result<(), Box<dyn Error>> {
    let device_tool = DeviceInfoTool::new();
    assert_eq!(device_tool.name().as_str(), "device_info");
    assert_eq!(device_tool.permission(), Permission::Pure);

    let dev_res = device_tool.execute_sync(&json!({}))?;
    assert_eq!(dev_res.get("os"), Some(&json!(std::env::consts::OS)));
    assert_eq!(dev_res.get("arch"), Some(&json!(std::env::consts::ARCH)));
    assert_eq!(
        dev_res.get("family"),
        Some(&json!(std::env::consts::FAMILY))
    );
    let cpus = dev_res
        .get("num_cpus")
        .and_then(serde_json::Value::as_u64)
        .ok_or("missing num_cpus")?;
    assert!(cpus >= 1);
    assert_eq!(dev_res.get("engine"), Some(&json!("flm")));

    let battery_tool = BatteryTool::new();
    assert_eq!(battery_tool.name().as_str(), "battery");
    assert_eq!(battery_tool.permission(), Permission::ReadLocal);

    let bat_res = battery_tool.execute_sync(&json!({}))?;
    assert!(bat_res.get("available").is_some());
    assert!(bat_res.get("power_source").is_some());
    Ok(())
}

#[test]
fn test_conversation_search_tool() -> Result<(), Box<dyn Error>> {
    let index = ConversationHistoryIndex::new();
    index.add_turn("user", "What is the status of the Flm tokenizer project?");
    index.add_turn(
        "assistant",
        "The tokenizer supports BPE with 157k vocabulary.",
    );
    index.add_turn("user", "Please calculate 42 * 100 for me.");

    let search_tool = ConversationSearchTool::new(index);
    assert_eq!(search_tool.name().as_str(), "conversation_search");
    assert_eq!(search_tool.permission(), Permission::ReadLocal);

    // Search for "tokenizer"
    let res = search_tool.execute_sync(&json!({ "query": "tokenizer" }))?;
    assert_eq!(res.get("count"), Some(&json!(2)));

    // Search with limit
    let res_limit = search_tool.execute_sync(&json!({ "query": "tokenizer", "limit": 1 }))?;
    assert_eq!(res_limit.get("count"), Some(&json!(1)));

    // Search for non-existent term
    let res_none = search_tool.execute_sync(&json!({ "query": "quantum computing" }))?;
    assert_eq!(res_none.get("count"), Some(&json!(0)));
    Ok(())
}

#[tokio::test]
async fn test_registry_with_builtins_dispatch() -> Result<(), Box<dyn Error>> {
    let policy = Policy::default_desktop();
    let registry = ToolRegistry::with_builtins(policy);

    assert!(registry.contains(&ToolName::new("clock")));
    assert!(registry.contains(&ToolName::new("calculator")));
    assert!(registry.contains(&ToolName::new("random")));
    assert!(registry.contains(&ToolName::new("device_info")));
    assert!(registry.contains(&ToolName::new("battery")));
    assert!(registry.contains(&ToolName::new("memory_get")));
    assert!(registry.contains(&ToolName::new("memory_put")));
    assert!(registry.contains(&ToolName::new("conversation_search")));
    assert!(registry.contains(&ToolName::new("hub_search_models")));
    assert!(registry.contains(&ToolName::new("propose_model_download")));

    // Dispatch calculator (Pure -> auto-approved)
    let req = ToolCallRequest::new(
        ToolName::new("calculator"),
        json!({ "expression": "100 + 250" }),
    );
    let res = registry.dispatch_request(&req).await?;
    let val = res
        .get("result")
        .and_then(serde_json::Value::as_f64)
        .ok_or("result missing")?;
    assert!((val - 350.0).abs() < 1e-6);

    // memory_put is WriteLocal -> requires user authorization on default desktop policy
    let req_put = ToolCallRequest::new(
        ToolName::new("memory_put"),
        json!({ "key": "model", "value": "flm-ling" }),
    );
    let decision = registry.check_request(&req_put)?;
    assert!(decision.requires_user());

    let put_output = registry
        .dispatch_authorized(&req_put.name, &req_put.arguments)
        .await?;
    assert_eq!(put_output.get("status"), Some(&json!("stored")));

    // memory_get is ReadLocal -> auto-approved on default desktop policy
    let req_get = ToolCallRequest::new(ToolName::new("memory_get"), json!({ "key": "model" }));
    let get_output = registry.dispatch_request(&req_get).await?;
    assert_eq!(get_output.get("value"), Some(&json!("flm-ling")));
    Ok(())
}
