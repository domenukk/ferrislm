// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L98.D.2`: Make write ordering explicit in the executor (§10.10).
//!
//! Asserts that:
//! 1. `ToolExecutor::partition_waves` never places two `WriteLocal` calls in the same wave.
//! 2. Write-classified tools always execute in single-call serial barrier waves in model-emitted order.
//! 3. Two same-path edits in one turn execute sequentially, with the second evaluating its
//!    precondition (`expected_sha256`) against the first's result.
#![cfg(test)]

use std::{error::Error, fs};

use flm_agent::{
    Policy, ToolCallId, ToolRegistry,
    inbox::{SideEffectClass, ToolExecutor},
    parser::ParsedToolCall,
    tool::Tool,
    tools::{EditFileTool, EditReceipt, FileReadTool, FileWriteTool, FsSandbox},
};
use serde_json::json;

const FILE_ORDER_TXT: &str = "order.txt";
const INITIAL_CONTENT: &str = "line initial\n";
const MID_CONTENT: &str = "line initial\nline second\n";
const FINAL_CONTENT: &str = "line initial\nline second\nline third\n";

#[test]
fn test_partition_waves_never_parallelises_write_local_tools() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let sandbox = FsSandbox::new(dir.path())?;

    let mut registry = ToolRegistry::new(Policy::default_desktop());
    let read_tool = FileReadTool::new(sandbox.clone());
    let write_tool = FileWriteTool::new(sandbox.clone());
    let edit_tool = EditFileTool::new(sandbox);

    registry.register(read_tool)?;
    registry.register(write_tool)?;
    registry.register(edit_tool)?;

    let calls = vec![
        ParsedToolCall {
            id: ToolCallId("call_1".to_owned()),
            index: 0,
            name: "file_read".to_owned(),
            arguments_raw: r#"{"path": "file1.txt"}"#.to_owned(),
            arguments: json!({ "path": "file1.txt" }),
            was_repaired: false,
        },
        ParsedToolCall {
            id: ToolCallId("call_2".to_owned()),
            index: 1,
            name: "file_read".to_owned(),
            arguments_raw: r#"{"path": "file2.txt"}"#.to_owned(),
            arguments: json!({ "path": "file2.txt" }),
            was_repaired: false,
        },
        ParsedToolCall {
            id: ToolCallId("call_3".to_owned()),
            index: 2,
            name: "file_write".to_owned(),
            arguments_raw: r#"{"path": "file1.txt", "content": "updated"}"#.to_owned(),
            arguments: json!({ "path": "file1.txt", "content": "updated" }),
            was_repaired: false,
        },
        ParsedToolCall {
            id: ToolCallId("call_4".to_owned()),
            index: 3,
            name: "edit_file".to_owned(),
            arguments_raw: r#"{"path": "file2.txt", "old_str": "a", "new_str": "b"}"#.to_owned(),
            arguments: json!({ "path": "file2.txt", "old_str": "a", "new_str": "b" }),
            was_repaired: false,
        },
        ParsedToolCall {
            id: ToolCallId("call_5".to_owned()),
            index: 4,
            name: "file_read".to_owned(),
            arguments_raw: r#"{"path": "file3.txt"}"#.to_owned(),
            arguments: json!({ "path": "file3.txt" }),
            was_repaired: false,
        },
    ];

    let waves = ToolExecutor::partition_waves(&registry, &calls);

    // Wave 0: Parallel read-only wave with 2 calls (call_1, call_2)
    assert_eq!(waves.len(), 4);
    assert!(waves[0].is_parallel_read_only);
    assert_eq!(waves[0].calls.len(), 2);
    assert_eq!(waves[0].calls[0].1, SideEffectClass::ReadOnly);
    assert_eq!(waves[0].calls[1].1, SideEffectClass::ReadOnly);

    // Wave 1: Serial barrier wave with single write call (call_3)
    assert!(!waves[1].is_parallel_read_only);
    assert_eq!(waves[1].calls.len(), 1);
    assert_eq!(waves[1].calls[0].1, SideEffectClass::Mutating);
    assert_eq!(waves[1].calls[0].2.id.0, "call_3");

    // Wave 2: Serial barrier wave with single write call (call_4)
    assert!(!waves[2].is_parallel_read_only);
    assert_eq!(waves[2].calls.len(), 1);
    assert_eq!(waves[2].calls[0].1, SideEffectClass::Mutating);
    assert_eq!(waves[2].calls[0].2.id.0, "call_4");

    // Wave 3: Parallel read-only wave with 1 call (call_5)
    assert!(waves[3].is_parallel_read_only);
    assert_eq!(waves[3].calls.len(), 1);
    assert_eq!(waves[3].calls[0].1, SideEffectClass::ReadOnly);
    assert_eq!(waves[3].calls[0].2.id.0, "call_5");

    // Invariant check: No wave may ever have two WriteLocal / Mutating calls
    for wave in &waves {
        let mutating_count = wave
            .calls
            .iter()
            .filter(|(_, class, _)| *class == SideEffectClass::Mutating)
            .count();
        assert!(
            mutating_count <= 1,
            "no wave may contain more than one mutating write call"
        );
        if mutating_count > 0 {
            assert!(
                !wave.is_parallel_read_only,
                "mutating wave must not be flagged as parallel read-only"
            );
        }
    }

    Ok(())
}

#[test]
fn test_sequential_writes_evaluate_precondition_against_previous_write_result()
-> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join(FILE_ORDER_TXT);
    fs::write(&path, INITIAL_CONTENT)?;

    let sandbox = FsSandbox::new(dir.path())?;
    let read_tool = FileReadTool::new(sandbox.clone());
    let write_tool = FileWriteTool::new(sandbox);

    // 1. Initial read
    let read_val = read_tool.execute_sync(&json!({ "path": FILE_ORDER_TXT }))?;
    let initial_sha = read_val["sha256"].as_str().expect("initial sha");

    // 2. First write in turn: append second line with expected_sha256 = initial_sha
    let first_write_val = write_tool.execute_sync(&json!({
        "path": FILE_ORDER_TXT,
        "content": "line second\n",
        "append": true,
        "expected_sha256": initial_sha
    }))?;
    let first_receipt: EditReceipt = serde_json::from_value(first_write_val)?;
    let first_write_sha = first_receipt.sha256;
    assert_ne!(first_write_sha, initial_sha);
    assert_eq!(fs::read_to_string(&path)?, MID_CONTENT);

    // 3. Second write attempting to use the old initial_sha must fail with precondition failure
    let stale_err = write_tool
        .execute_sync(&json!({
            "path": FILE_ORDER_TXT,
            "content": "line third\n",
            "append": true,
            "expected_sha256": initial_sha
        }))
        .expect_err("second write with stale pre-first-write sha must fail");
    assert!(
        stale_err.to_string().contains("precondition failed")
            || stale_err.to_string().contains("conflict")
    );

    // 4. Second write using the first write's output sha succeeds sequentially
    let second_write_val = write_tool.execute_sync(&json!({
        "path": FILE_ORDER_TXT,
        "content": "line third\n",
        "append": true,
        "expected_sha256": first_write_sha
    }))?;
    let second_receipt: EditReceipt = serde_json::from_value(second_write_val)?;
    assert_eq!(second_receipt.status, "written");

    // Verify final on-disk state matches both sequential writes
    let on_disk = fs::read_to_string(&path)?;
    assert_eq!(on_disk, FINAL_CONTENT);

    Ok(())
}
