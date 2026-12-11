// verification-level: V5
//! Integration tests for the REPL editor and log level resolution.
#![cfg(test)]

use flm_cli::{
    output::{LogLevel, resolve_repl_log_level_with_env},
    repl_editor::ReplEditor,
};
use tracing_subscriber::filter::LevelFilter;

#[test]
fn test_resolve_repl_log_level() {
    // Should default to ERROR unless explicitly set
    assert_eq!(
        resolve_repl_log_level_with_env(None, None, false, false),
        LevelFilter::ERROR
    );

    // Explicit log level respects
    assert_eq!(
        resolve_repl_log_level_with_env(Some(LogLevel::Info), None, false, false),
        LevelFilter::INFO
    );

    // Verbose respects
    assert_eq!(
        resolve_repl_log_level_with_env(None, None, true, false),
        LevelFilter::DEBUG
    );
}

#[test]
fn test_tab_auto_completion() {
    let editor = ReplEditor::new(true, std::path::PathBuf::from("/tmp/history"));

    // Commands
    let th = editor.complete_input("/th", &[]);
    assert_eq!(th, vec!["/think"]);

    let a = editor.complete_input("/a", &[]);
    assert_eq!(
        a,
        vec!["/advisor", "/agent", "/agents", "/approve", "/attach"]
    );

    // Subcommands
    let th_on = editor.complete_input("/think o", &[]);
    assert_eq!(th_on, vec!["/think off", "/think on"]);

    // Active IDs
    let run = editor.complete_input("/attach run_", &["run_abc", "run_def"]);
    assert_eq!(run, vec!["/attach run_abc", "/attach run_def"]);
}

#[test]
fn test_history_persistent_and_ephemeral() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let history_file = dir.path().join("history.txt");

    // Since it's ephemeral, history shouldn't exist because we didn't write to it, but let's test it by writing externally
    std::fs::write(&history_file, "fake_history\n")?;
    let ed_ephemeral = ReplEditor::new(true, history_file.clone());
    assert_eq!(ed_ephemeral.search_history("fake_history"), None); // because ephemeral bypassed load

    let mut ed_persistent = ReplEditor::new(false, history_file.clone());
    assert_eq!(
        ed_persistent.search_history("fake_history"),
        Some("fake_history".to_owned())
    );

    // Test that persistent writes back on read_from
    let mut input = std::io::Cursor::new(b"new_cmd\n");
    let res = ed_persistent.read_from(&mut input, "> ")?;
    assert_eq!(res.as_deref(), Some("new_cmd"));

    let written = std::fs::read_to_string(&history_file)?;
    assert!(written.contains("new_cmd"));
    Ok(())
}

#[test]
fn test_multi_line_continuation() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let mut editor = ReplEditor::new(true, dir.path().join("history.txt"));

    let mut input = std::io::Cursor::new(b"hello \\\nworld\n");
    let opt_res = editor.read_from(&mut input, "> ")?;
    let Some(res) = opt_res else {
        return Err("expected submission".into());
    };

    // Note: read_from preserves exactly the input with the single newline between hello space and world.
    assert_eq!(res, "hello \nworld");
    Ok(())
}

#[test]
fn test_repl_editor_draft_preservation() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let mut editor = ReplEditor::new(true, dir.path().join("history.txt"));

    let mut input1 = std::io::Cursor::new(b"first prompt\n");
    let r1 = editor.read_from(&mut input1, "> ")?;
    assert_eq!(r1.as_deref(), Some("first prompt"));
    let mut input2 = std::io::Cursor::new(b"second prompt\n");
    let r2 = editor.read_from(&mut input2, "> ")?;
    assert_eq!(r2.as_deref(), Some("second prompt"));

    // User types a new draft without submitting
    assert_eq!(
        editor.get_history_prev("unsubmitted draft work in progress"),
        Some("second prompt".to_owned())
    );
    assert_eq!(
        editor.get_history_prev("second prompt"),
        Some("first prompt".to_owned())
    );
    assert_eq!(
        editor.get_history_next("first prompt"),
        Some("second prompt".to_owned())
    );
    // Arrow down at the bottom MUST restore the unsubmitted draft!
    assert_eq!(
        editor.get_history_next("second prompt"),
        Some("unsubmitted draft work in progress".to_owned())
    );
    Ok(())
}
