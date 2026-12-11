// verification-level: V5
//! Integration tests for `L91.A.2` — Line-Numbered Range Slicing in `file_read`:
//! `start_line`, `end_line`, `numbered`, and graceful out-of-range clamping.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{error::Error, fs};

use flm_agent::{
    tool::Tool,
    tools::{FileReadTool, FsSandbox},
};
use serde_json::json;

#[test]
fn test_file_read_line_range_slicing_and_1_indexed_numbering() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let file_path = dir.path().join("sample.rs");
    let mut lines = Vec::new();
    for i in 1..=20 {
        if i == 14 {
            lines.push("let x = 42;".to_owned());
        } else {
            lines.push(format!("// line {i}"));
        }
    }
    fs::write(&file_path, lines.join("\n") + "\n")?;

    let sandbox = FsSandbox::new(dir.path())?;
    let read_tool = FileReadTool::new(sandbox);

    // Slice lines 13..=15; line bounds automatically enable 1-indexed numbering unless numbered: false.
    let out = read_tool.execute_sync(&json!({
        "path": "sample.rs",
        "start_line": 13,
        "end_line": 15
    }))?;
    let content = out["content"].as_str().ok_or("missing content string")?;
    assert_eq!(content, "13: // line 13\n14: let x = 42;\n15: // line 15");
    assert_eq!(out["truncated"].as_bool(), Some(false));

    // Request `numbered: true` for the entire file without start_line/end_line.
    let full_numbered = read_tool.execute_sync(&json!({
        "path": "sample.rs",
        "numbered": true
    }))?;
    let full_text = full_numbered["content"]
        .as_str()
        .ok_or("missing content string")?;
    let numbered_lines: Vec<&str> = full_text.lines().collect();
    assert_eq!(numbered_lines.len(), 20);
    assert_eq!(numbered_lines[0], "1: // line 1");
    assert_eq!(numbered_lines[13], "14: let x = 42;");
    assert_eq!(numbered_lines[19], "20: // line 20");

    // Explicit `numbered: false` with `start_line` / `end_line` slices without prefixes.
    let unnumbered_slice = read_tool.execute_sync(&json!({
        "path": "sample.rs",
        "start_line": 14,
        "end_line": 14,
        "numbered": false
    }))?;
    assert_eq!(unnumbered_slice["content"].as_str(), Some("let x = 42;"));

    Ok(())
}

#[test]
fn test_file_read_graceful_out_of_range_clamping() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let file_path = dir.path().join("short.txt");
    fs::write(&file_path, "alpha\nbeta\ngamma\n")?;

    let sandbox = FsSandbox::new(dir.path())?;
    let read_tool = FileReadTool::new(sandbox);

    // `start_line: 0` and `end_line: 999` clamp gracefully to `1..=3`.
    let clamped = read_tool.execute_sync(&json!({
        "path": "short.txt",
        "start_line": 0,
        "end_line": 999,
        "numbered": true
    }))?;
    assert_eq!(
        clamped["content"].as_str(),
        Some("1: alpha\n2: beta\n3: gamma")
    );

    // `start_line` beyond EOF returns empty content cleanly without error.
    let past_eof = read_tool.execute_sync(&json!({
        "path": "short.txt",
        "start_line": 50,
        "end_line": 60,
        "numbered": true
    }))?;
    assert_eq!(past_eof["content"].as_str(), Some(""));
    assert_eq!(past_eof["bytes_read"].as_u64(), Some(0));

    Ok(())
}
