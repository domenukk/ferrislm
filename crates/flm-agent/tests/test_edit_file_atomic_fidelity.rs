// verification-level: V5
//! Integration tests for `L98.B.2` — atomic-replacement fidelity in `edit_file`.
//!
//! An edit must change *only* the bytes the caller asked for. Everything else the
//! filesystem records about the file — its permission bits, its line terminators, its
//! trailing newline, and the absence of stray temporaries beside it — must survive the
//! temp-file-plus-rename dance unchanged.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{error::Error, fs, path::Path};

use flm_agent::{
    tool::Tool,
    tools::{EditFileResult, EditFileTool, FsSandbox},
};
use serde_json::json;

/// Prefix the atomic writer gives its in-flight temporaries.
const TEMP_FILE_MARKER: &str = ".tmp.";

fn sandboxed_tool(dir: &Path) -> Result<EditFileTool, Box<dyn Error>> {
    Ok(EditFileTool::new(FsSandbox::new(dir)?))
}

fn edit(tool: &EditFileTool, path: &str, old: &str, new: &str) -> Result<(), Box<dyn Error>> {
    let out = tool.execute_sync(&json!({
        "path": path,
        "old_str": old,
        "new_str": new
    }))?;
    let parsed: EditFileResult = serde_json::from_value(out)?;
    assert_eq!(parsed.status, "edited");
    Ok(())
}

const VCS_DIR_GIT: &str = ".git";
const VCS_DIR_JJ: &str = ".jj";

/// Names of every entry directly inside `dir`, sorted for stable assertions.
fn dir_entry_names(dir: &Path) -> Result<Vec<String>, Box<dyn Error>> {
    let mut names: Vec<String> = fs::read_dir(dir)?
        .map(|entry| Ok(entry?.file_name().to_string_lossy().into_owned()))
        .collect::<Result<Vec<String>, Box<dyn Error>>>()?;
    names.retain(|n| n != VCS_DIR_GIT && n != VCS_DIR_JJ);
    names.sort();
    Ok(names)
}

#[cfg(unix)]
#[test]
fn test_edit_preserves_every_permission_mode_it_is_given() -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::PermissionsExt;

    /// Modes worth defending: an executable hook, a private key-like file, and a
    /// group-readable config. Each has a bit that a umask-born temporary would lose.
    const MODES_UNDER_TEST: [u32; 3] = [0o755, 0o600, 0o640];
    /// Permission bits reported by `stat` beyond the file type.
    const PERMISSION_BITS_MASK: u32 = 0o777;

    let dir = tempfile::tempdir()?;
    let tool = sandboxed_tool(dir.path())?;

    for mode in MODES_UNDER_TEST {
        let name = format!("file_{mode:o}.sh");
        let path = dir.path().join(&name);
        fs::write(&path, "echo before\n")?;
        fs::set_permissions(&path, fs::Permissions::from_mode(mode))?;

        edit(&tool, &name, "echo before", "echo after")?;

        let observed = fs::metadata(&path)?.permissions().mode() & PERMISSION_BITS_MASK;
        assert_eq!(
            observed, mode,
            "mode {mode:o} must survive the atomic replacement of '{name}'"
        );
        assert_eq!(fs::read_to_string(&path)?, "echo after\n");
    }
    Ok(())
}

#[test]
fn test_edit_leaves_no_temporary_files_behind() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("subject.txt"), "alpha\n")?;
    let tool = sandboxed_tool(dir.path())?;

    edit(&tool, "subject.txt", "alpha", "beta")?;

    let names = dir_entry_names(dir.path())?;
    assert_eq!(
        names,
        vec!["subject.txt".to_owned()],
        "the atomic writer must not leave temporaries beside the edited file"
    );
    assert!(
        !names.iter().any(|n| n.contains(TEMP_FILE_MARKER)),
        "found a leaked temporary in {names:?}"
    );
    Ok(())
}

#[test]
fn test_rejected_edit_leaves_directory_untouched() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let original = "alpha\nalpha\n";
    fs::write(dir.path().join("ambiguous.txt"), original)?;
    let tool = sandboxed_tool(dir.path())?;

    tool.execute_sync(&json!({
        "path": "ambiguous.txt",
        "old_str": "alpha",
        "new_str": "beta"
    }))
    .expect_err("an ambiguous target must be rejected");

    assert_eq!(
        dir_entry_names(dir.path())?,
        vec!["ambiguous.txt".to_owned()],
        "a rejected edit must not create a temporary file"
    );
    assert_eq!(
        fs::read_to_string(dir.path().join("ambiguous.txt"))?,
        original
    );
    Ok(())
}

#[test]
fn test_edit_preserves_crlf_line_terminators() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("windows.txt");
    fs::write(&path, "first\r\nsecond\r\nthird\r\n")?;
    let tool = sandboxed_tool(dir.path())?;

    edit(&tool, "windows.txt", "second", "SECOND")?;

    let updated = fs::read_to_string(&path)?;
    assert_eq!(
        updated, "first\r\nSECOND\r\nthird\r\n",
        "editing one line must not rewrite the file's line terminators"
    );
    assert_eq!(updated.matches("\r\n").count(), 3);
    Ok(())
}

#[test]
fn test_edit_preserves_absent_trailing_newline() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("no_trailing_newline.txt");
    fs::write(&path, "alpha\nomega")?;
    let tool = sandboxed_tool(dir.path())?;

    edit(&tool, "no_trailing_newline.txt", "omega", "zulu")?;

    let updated = fs::read_to_string(&path)?;
    assert_eq!(updated, "alpha\nzulu");
    assert!(
        !updated.ends_with('\n'),
        "an edit must not invent a trailing newline"
    );
    Ok(())
}

#[test]
fn test_edit_of_multibyte_content_reports_correct_line_numbers() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    // Multibyte characters make byte offsets diverge from character offsets; the
    // ambiguity diagnostic counts newlines over bytes and must still be right.
    let original = "// naïve — αλφα\nTARGET\n// 日本語のコメント\nTARGET\n";
    fs::write(dir.path().join("unicode.rs"), original)?;
    let tool = sandboxed_tool(dir.path())?;

    let err = tool
        .execute_sync(&json!({
            "path": "unicode.rs",
            "old_str": "TARGET",
            "new_str": "REPLACED"
        }))
        .expect_err("two occurrences must be rejected as ambiguous");

    let rendered = format!("{err}");
    assert!(
        rendered.contains("line(s) 2, 4"),
        "line numbers must be newline-counted, not byte-derived; got: {rendered}"
    );

    // With the count declared, both multibyte-neighbouring sites are replaced cleanly.
    let out = tool.execute_sync(&json!({
        "path": "unicode.rs",
        "old_str": "TARGET",
        "new_str": "REPLACED",
        "expected_count": 2
    }))?;
    let parsed: EditFileResult = serde_json::from_value(out)?;
    assert_eq!(parsed.lines_added, 2);

    let updated = fs::read_to_string(dir.path().join("unicode.rs"))?;
    assert_eq!(
        updated,
        "// naïve — αλφα\nREPLACED\n// 日本語のコメント\nREPLACED\n"
    );
    Ok(())
}
