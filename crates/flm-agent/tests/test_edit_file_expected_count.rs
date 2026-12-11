// verification-level: V5
//! Integration tests for `L98.A.1`/`L98.A.2`/`L98.B.2` — the `edit_file` occurrence contract:
//! `expected_count` verification, enumerated ambiguity diagnostics, permission preservation,
//! and whitespace-tolerant fallback matching.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{error::Error, fs};

use flm_agent::{
    tool::{Tool, ToolError},
    tools::{EditFileResult, EditFileTool, FsSandbox},
};
use serde_json::json;

/// Three identical `return Ok();` statements, one per function.
const TRIPLICATE_SOURCE: &str = concat!(
    "fn a() -> Result<(), ()> {\n",
    "    return Ok(());\n",
    "}\n",
    "fn b() -> Result<(), ()> {\n",
    "    return Ok(());\n",
    "}\n",
    "fn c() -> Result<(), ()> {\n",
    "    return Ok(());\n",
    "}\n",
);

/// The lines on which `TRIPLICATE_SOURCE` repeats its target statement.
const TRIPLICATE_MATCH_LINES: &str = "2, 5, 8";

fn triplicate_fixture(name: &str) -> Result<(tempfile::TempDir, EditFileTool), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join(name), TRIPLICATE_SOURCE)?;
    let sandbox = FsSandbox::new(dir.path())?;
    Ok((dir, EditFileTool::new(sandbox)))
}

fn invalid_args_reason(err: ToolError) -> String {
    match err {
        ToolError::InvalidArgs { reason, .. } => reason,
        other => other.to_string(),
    }
}

#[test]
fn test_edit_file_expected_count_replaces_exactly_the_declared_occurrences()
-> Result<(), Box<dyn Error>> {
    let (dir, edit_tool) = triplicate_fixture("duplicates.rs")?;
    let file_path = dir.path().join("duplicates.rs");

    let out = edit_tool.execute_sync(&json!({
        "path": "duplicates.rs",
        "old_str": "return Ok(());",
        "new_str": "Ok(())",
        "expected_count": 3
    }))?;
    let parsed: EditFileResult = serde_json::from_value(out)?;
    assert_eq!(parsed.lines_added, 3);
    assert_eq!(parsed.lines_removed, 3);

    let updated = fs::read_to_string(&file_path)?;
    assert_eq!(updated.matches("Ok(())").count(), 3);
    assert_eq!(updated.matches("return Ok(());").count(), 0);
    Ok(())
}

#[test]
fn test_edit_file_understated_expected_count_writes_nothing() -> Result<(), Box<dyn Error>> {
    let (dir, edit_tool) = triplicate_fixture("understated.rs")?;
    let file_path = dir.path().join("understated.rs");

    let err = edit_tool
        .execute_sync(&json!({
            "path": "understated.rs",
            "old_str": "return Ok(());",
            "new_str": "Ok(())",
            "expected_count": 2
        }))
        .expect_err("a declared count of 2 against 3 occurrences must fail");

    let reason = invalid_args_reason(err);
    assert!(
        reason.contains("expected_count 2") && reason.contains("3 occurrence(s)"),
        "diagnostic must name both the declared and the actual count, got: {reason}"
    );
    assert!(
        reason.contains(TRIPLICATE_MATCH_LINES),
        "diagnostic must enumerate the match lines, got: {reason}"
    );

    assert_eq!(
        fs::read_to_string(&file_path)?,
        TRIPLICATE_SOURCE,
        "a rejected edit must leave the file byte-identical"
    );
    Ok(())
}

#[test]
fn test_edit_file_ambiguous_match_is_rejected_with_enumerated_sites() -> Result<(), Box<dyn Error>>
{
    let (dir, edit_tool) = triplicate_fixture("ambiguous.rs")?;
    let file_path = dir.path().join("ambiguous.rs");

    let err = edit_tool
        .execute_sync(&json!({
            "path": "ambiguous.rs",
            "old_str": "return Ok(());",
            "new_str": "Ok(())"
        }))
        .expect_err("duplicate occurrences must be rejected when expected_count is omitted");

    let reason = invalid_args_reason(err);
    assert!(
        reason.contains("occurs 3 times"),
        "diagnostic must report the occurrence count, got: {reason}"
    );
    assert!(
        reason.contains(TRIPLICATE_MATCH_LINES),
        "diagnostic must enumerate the match lines, got: {reason}"
    );
    assert!(
        reason.contains("expected_count"),
        "diagnostic must point at the remedy, got: {reason}"
    );

    assert_eq!(fs::read_to_string(&file_path)?, TRIPLICATE_SOURCE);
    Ok(())
}

#[test]
fn test_edit_file_zero_expected_count_is_rejected() -> Result<(), Box<dyn Error>> {
    let (_dir, edit_tool) = triplicate_fixture("zero.rs")?;

    let err = edit_tool
        .execute_sync(&json!({
            "path": "zero.rs",
            "old_str": "return Ok(());",
            "new_str": "Ok(())",
            "expected_count": 0
        }))
        .expect_err("an edit that replaces nothing must be rejected");

    let reason = invalid_args_reason(err);
    assert!(
        reason.contains("expected_count must be at least 1"),
        "unexpected reason: {reason}"
    );
    Ok(())
}

#[test]
fn test_edit_file_line_window_disambiguates_repeated_target() -> Result<(), Box<dyn Error>> {
    let (dir, edit_tool) = triplicate_fixture("windowed.rs")?;
    let file_path = dir.path().join("windowed.rs");

    // The second `return Ok();` lives on line 5; the window selects it alone.
    let out = edit_tool.execute_sync(&json!({
        "path": "windowed.rs",
        "old_str": "return Ok(());",
        "new_str": "Ok(())",
        "start_line": 4,
        "end_line": 6
    }))?;
    let parsed: EditFileResult = serde_json::from_value(out)?;
    assert_eq!(parsed.lines_added, 1);
    assert_eq!(parsed.lines_removed, 1);

    let updated = fs::read_to_string(&file_path)?;
    let lines: Vec<&str> = updated.lines().collect();
    assert_eq!(lines[1], "    return Ok(());");
    assert_eq!(lines[4], "    Ok(())");
    assert_eq!(lines[7], "    return Ok(());");
    Ok(())
}

#[cfg(unix)]
#[test]
fn test_edit_file_preserves_executable_mode() -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::PermissionsExt;

    /// Mode of a checked-in executable script: owner-writable, world-executable.
    const EXECUTABLE_MODE: u32 = 0o755;
    /// The permission bits that `stat` reports beyond the file type.
    const PERMISSION_BITS_MASK: u32 = 0o777;

    let dir = tempfile::tempdir()?;
    let file_path = dir.path().join("hook.sh");
    fs::write(&file_path, "#!/bin/sh\necho before\n")?;
    fs::set_permissions(&file_path, fs::Permissions::from_mode(EXECUTABLE_MODE))?;

    let sandbox = FsSandbox::new(dir.path())?;
    let edit_tool = EditFileTool::new(sandbox);

    let out = edit_tool.execute_sync(&json!({
        "path": "hook.sh",
        "old_str": "echo before",
        "new_str": "echo after"
    }))?;
    let parsed: EditFileResult = serde_json::from_value(out)?;
    assert_eq!(parsed.status, "edited");

    let mode = fs::metadata(&file_path)?.permissions().mode() & PERMISSION_BITS_MASK;
    assert_eq!(
        mode, EXECUTABLE_MODE,
        "atomic replacement must not drop the executable bit"
    );
    assert!(fs::read_to_string(&file_path)?.contains("echo after"));
    Ok(())
}

#[test]
fn test_edit_file_whitespace_tolerant_fallback_matching() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let file_path = dir.path().join("whitespace.rs");
    let initial = concat!(
        "pub fn compute() -> i32 {\n",
        "        let   alpha   =   10;\n",
        "        let   beta    =   20;\n",
        "        alpha + beta\n",
        "}\n",
    );
    fs::write(&file_path, initial)?;

    let sandbox = FsSandbox::new(dir.path())?;
    let edit_tool = EditFileTool::new(sandbox);

    // Supply `old_str` with 2-space indentation and single spaces instead of 8-space indentation and multiple spaces.
    let out = edit_tool.execute_sync(&json!({
        "path": "whitespace.rs",
        "old_str": "  let alpha = 10;\n  let beta = 20;",
        "new_str": "        let alpha = 100;\n        let beta = 200;"
    }))?;
    let parsed: EditFileResult = serde_json::from_value(out)?;
    assert_eq!(parsed.status, "edited");

    let updated = fs::read_to_string(&file_path)?;
    assert!(updated.contains("let alpha = 100;"));
    assert!(updated.contains("let beta = 200;"));
    assert!(!updated.contains("let   alpha   =   10;"));
    Ok(())
}
