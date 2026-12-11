// verification-level: V5
#![forbid(unsafe_code)]
//! Integration and verification tests for L158.D.1: Stateful Monty Python Sessions (`PythonSessionStore`).
//!
//! Tests:
//! 1. Cross-call variable persistence within a session (`x = [1, 2, 3]; total = sum(x)` -> `total * 2` returns 12).
//! 2. Namespace clearing when `reset_session: true` is passed.
//! 3. Isolation between distinct session names and distinct conversation IDs.
//! 4. Gate R proof: reading an unassigned variable without session state returns an error.
//! 5. LRU eviction when total session memory exceeds capacity.
//! 6. Bi-directional state bridging between `PythonSessionStore` and `MontyReplEngine`.

use std::collections::BTreeMap;

use flm_agent::{
    Tool,
    terminal::{MontyReplEngine, TerminalEngine},
    tools::{
        MemoryValue, PythonTool, PythonToolArgs, PythonToolResult, python::PythonSessionStore,
    },
    types::ConversationId,
};

const TEST_SESSION_A: &str = "session_alpha";
const TEST_SESSION_B: &str = "session_beta";
const TEST_CONV_1: &str = "conv_test_001";
const TEST_CONV_2: &str = "conv_test_002";
const LRU_TEST_CAPACITY_BYTES: usize = 120;

#[tokio::test]
async fn test_cross_call_variable_persistence_in_default_session() {
    let tool = PythonTool::new();

    // Call 1: Define list and compute its sum
    let script_1 = "x = [1, 2, 3]\ntotal = sum(x)";
    let args_1 = serde_json::to_value(PythonToolArgs::new(script_1).with_session(TEST_SESSION_A))
        .expect("serialize args_1");

    let res_val_1 = tool.execute(&args_1).await.expect("call 1 should succeed");
    let res_1: PythonToolResult = serde_json::from_value(res_val_1).expect("deserialize res_1");
    assert_eq!(res_1.result, MemoryValue::Null);

    // Call 2: Read `total * 2` from the same session
    let script_2 = "total * 2";
    let args_2 = serde_json::to_value(PythonToolArgs::new(script_2).with_session(TEST_SESSION_A))
        .expect("serialize args_2");

    let res_val_2 = tool.execute(&args_2).await.expect("call 2 should succeed");
    let res_2: PythonToolResult = serde_json::from_value(res_val_2).expect("deserialize res_2");
    assert_eq!(res_2.result, MemoryValue::Integer(12));

    // Call 3: Mutate existing global list `x` and return length
    let script_3 = "x.append(4)\nlen(x)";
    let args_3 = serde_json::to_value(PythonToolArgs::new(script_3).with_session(TEST_SESSION_A))
        .expect("serialize args_3");

    let res_val_3 = tool.execute(&args_3).await.expect("call 3 should succeed");
    let res_3: PythonToolResult = serde_json::from_value(res_val_3).expect("deserialize res_3");
    assert_eq!(res_3.result, MemoryValue::Integer(4));

    // Call 4: Verify mutation persisted
    let script_4 = "sum(x)";
    let args_4 = serde_json::to_value(PythonToolArgs::new(script_4).with_session(TEST_SESSION_A))
        .expect("serialize args_4");

    let res_val_4 = tool.execute(&args_4).await.expect("call 4 should succeed");
    let res_4: PythonToolResult = serde_json::from_value(res_val_4).expect("deserialize res_4");
    assert_eq!(res_4.result, MemoryValue::Integer(10));
}

#[tokio::test]
async fn test_reset_session_clears_namespace() {
    let tool = PythonTool::new();

    // Call 1: Define variable in session
    let script_1 = "persisted_value = 999";
    let args_1 = serde_json::to_value(PythonToolArgs::new(script_1).with_session(TEST_SESSION_B))
        .expect("serialize args_1");
    drop(tool.execute(&args_1).await.expect("call 1 should succeed"));

    // Call 2: Verify variable exists
    let script_2 = "persisted_value + 1";
    let args_2 = serde_json::to_value(PythonToolArgs::new(script_2).with_session(TEST_SESSION_B))
        .expect("serialize args_2");
    let res_val_2 = tool.execute(&args_2).await.expect("call 2 should succeed");
    let res_2: PythonToolResult = serde_json::from_value(res_val_2).expect("deserialize res_2");
    assert_eq!(res_2.result, MemoryValue::Integer(1000));

    // Call 3: Execute with reset_session: true, referencing the cleared variable
    let script_3 = "persisted_value";
    let args_3 = serde_json::to_value(
        PythonToolArgs::new(script_3)
            .with_session(TEST_SESSION_B)
            .with_reset_session(true),
    )
    .expect("serialize args_3");

    let err_res = tool.execute(&args_3).await;
    assert!(
        err_res.is_err(),
        "referencing variable after reset_session: true must fail with NameError"
    );
}

#[tokio::test]
async fn test_isolation_between_distinct_session_names() {
    let tool = PythonTool::new();

    // Session 1: Define secret_num = 42
    let args_s1 =
        serde_json::to_value(PythonToolArgs::new("secret_num = 42").with_session("isolated_1"))
            .expect("serialize args_s1");
    drop(
        tool.execute(&args_s1)
            .await
            .expect("session 1 call should succeed"),
    );

    // Session 2: Define secret_num = 100
    let args_s2 =
        serde_json::to_value(PythonToolArgs::new("secret_num = 100").with_session("isolated_2"))
            .expect("serialize args_s2");
    drop(
        tool.execute(&args_s2)
            .await
            .expect("session 2 call should succeed"),
    );

    // Read from Session 1
    let args_read_1 =
        serde_json::to_value(PythonToolArgs::new("secret_num").with_session("isolated_1"))
            .expect("serialize read 1");
    let res_val_1 = tool
        .execute(&args_read_1)
        .await
        .expect("read 1 should succeed");
    let res_1: PythonToolResult = serde_json::from_value(res_val_1).expect("deserialize res_1");
    assert_eq!(res_1.result, MemoryValue::Integer(42));

    // Read from Session 2
    let args_read_2 =
        serde_json::to_value(PythonToolArgs::new("secret_num").with_session("isolated_2"))
            .expect("serialize read 2");
    let res_val_2 = tool
        .execute(&args_read_2)
        .await
        .expect("read 2 should succeed");
    let res_2: PythonToolResult = serde_json::from_value(res_val_2).expect("deserialize res_2");
    assert_eq!(res_2.result, MemoryValue::Integer(100));
}

#[tokio::test]
async fn test_isolation_between_distinct_conversation_ids() {
    let store = PythonSessionStore::new_isolated();
    let tool_1 = PythonTool::new().with_session_store(store.clone());
    let tool_2 = PythonTool::new().with_session_store(store.clone());

    tool_1.update_bridge_state(
        std::collections::HashMap::new(),
        flm_agent::policy::Policy::default_desktop(),
        Some(ConversationId::new(TEST_CONV_1)),
        None,
        false,
    );
    tool_2.update_bridge_state(
        std::collections::HashMap::new(),
        flm_agent::policy::Policy::default_desktop(),
        Some(ConversationId::new(TEST_CONV_2)),
        None,
        false,
    );

    // In Conversation 1: set common_var = "conv_1_data"
    let args_c1 = serde_json::to_value(PythonToolArgs::new("common_var = 'conv_1_data'"))
        .expect("serialize args_c1");
    drop(
        tool_1
            .execute(&args_c1)
            .await
            .expect("tool_1 execute should succeed"),
    );

    // In Conversation 2: common_var must not be visible
    let args_c2_read =
        serde_json::to_value(PythonToolArgs::new("common_var")).expect("serialize args_c2_read");
    let err_res = tool_2.execute(&args_c2_read).await;
    assert!(
        err_res.is_err(),
        "cross-conversation access to session globals must fail"
    );

    // In Conversation 1: common_var is visible
    let args_c1_read =
        serde_json::to_value(PythonToolArgs::new("common_var")).expect("serialize args_c1_read");
    let res_val_1 = tool_1
        .execute(&args_c1_read)
        .await
        .expect("c1 read should succeed");
    let res_1: PythonToolResult = serde_json::from_value(res_val_1).expect("deserialize res_1");
    assert_eq!(res_1.result, MemoryValue::Text("conv_1_data".to_owned()));
}

#[tokio::test]
async fn test_gate_r_undefined_variable_fails_without_session_binding() {
    let tool = PythonTool::new();

    // Call referencing an unassigned variable without any prior session binding
    let script = "undefined_total * 2";
    let args =
        serde_json::to_value(PythonToolArgs::new(script).with_session("fresh_unbound_session"))
            .expect("serialize args");

    let outcome = tool.execute(&args).await;
    assert!(
        outcome.is_err(),
        "Gate R requirement: accessing unbound variable without prior state must fail"
    );
}

#[test]
fn test_lru_eviction_under_capacity_pressure() {
    let store = PythonSessionStore::with_capacity(LRU_TEST_CAPACITY_BYTES);

    let mut g1 = BTreeMap::new();
    g1.insert("val1".to_owned(), MemoryValue::Text("a".repeat(40)));
    store.save_session_globals(None, "sess_1", g1);

    let mut g2 = BTreeMap::new();
    g2.insert("val2".to_owned(), MemoryValue::Text("b".repeat(40)));
    store.save_session_globals(None, "sess_2", g2);

    assert_eq!(store.session_count(), 2);

    // Access sess_1 to make it more recently used than sess_2
    drop(store.get_session_globals(None, "sess_1"));

    // Insert sess_3 which causes total bytes to exceed LRU_TEST_CAPACITY_BYTES
    let mut g3 = BTreeMap::new();
    g3.insert("val3".to_owned(), MemoryValue::Text("c".repeat(40)));
    store.save_session_globals(None, "sess_3", g3);

    // sess_2 should have been evicted first because sess_1 was accessed more recently
    assert!(
        store.get_session_globals(None, "sess_2").is_none(),
        "least recently used session (sess_2) must be evicted"
    );
    assert!(
        store.get_session_globals(None, "sess_1").is_some(),
        "more recently accessed session (sess_1) must remain"
    );
    assert!(
        store.get_session_globals(None, "sess_3").is_some(),
        "newly inserted session (sess_3) must remain"
    );
}

#[tokio::test]
async fn test_monty_repl_bridge_import_export() {
    let store = PythonSessionStore::new_isolated();
    let tool = PythonTool::new().with_session_store(store.clone());

    // Step 1: Run PythonTool script to produce structured table in session "shared"
    let py_script = "table = {'alpha': 100, 'beta': 200}\nitems = [1, 2, 3]";
    let args = serde_json::to_value(PythonToolArgs::new(py_script).with_session("shared"))
        .expect("serialize args");
    drop(tool.execute(&args).await.expect("execute python script"));

    // Step 2: Create a MontyReplEngine and import the session globals
    let mut repl_engine = MontyReplEngine::new();
    let imported_count = repl_engine
        .import_globals(&store, None, "shared")
        .expect("import globals into REPL");
    assert_eq!(imported_count, 2);

    // Step 3: Execute interactive REPL commands against imported variables
    let block_1 = repl_engine
        .exec("table['alpha'] + items[2]")
        .expect("exec REPL expression");
    let stdout_1 = String::from_utf8_lossy(&block_1.stdout_bytes);
    assert!(
        stdout_1.contains("103"),
        "REPL must read imported table and items, expected 103, got: {stdout_1}"
    );

    // Step 4: Define a new variable in REPL and export back to session store
    let block_2 = repl_engine
        .exec("computed_in_repl = table['beta'] * 3")
        .expect("exec assignment in REPL");
    assert_eq!(block_2.exit_code, Some(0));

    let exported_count = repl_engine
        .export_globals(&store, None, "shared")
        .expect("export globals from REPL");
    assert!(exported_count >= 3);

    // Step 5: Execute PythonTool script verifying computed_in_repl is visible
    let verify_script = "computed_in_repl + 1";
    let verify_args =
        serde_json::to_value(PythonToolArgs::new(verify_script).with_session("shared"))
            .expect("serialize verify_args");
    let verify_res_val = tool.execute(&verify_args).await.expect("verify script");
    let verify_res: PythonToolResult =
        serde_json::from_value(verify_res_val).expect("deserialize verify_res");
    assert_eq!(verify_res.result, MemoryValue::Integer(601));
}

#[tokio::test]
async fn test_non_serializable_globals_are_skipped() {
    let tool = PythonTool::new();

    // Script defines a function and a serializable integer
    let script = "def helper_func(a):\n    return a + 1\nserializable_num = 777";
    let args =
        serde_json::to_value(PythonToolArgs::new(script).with_session("non_serializable_test"))
            .expect("serialize args");
    drop(tool.execute(&args).await.expect("execute script"));

    // Next call: serializable_num persists
    let next_script = "serializable_num * 2";
    let next_args = serde_json::to_value(
        PythonToolArgs::new(next_script).with_session("non_serializable_test"),
    )
    .expect("serialize next_args");
    let res_val = tool.execute(&next_args).await.expect("execute next_script");
    let res: PythonToolResult = serde_json::from_value(res_val).expect("deserialize res");
    assert_eq!(res.result, MemoryValue::Integer(1554));
}
