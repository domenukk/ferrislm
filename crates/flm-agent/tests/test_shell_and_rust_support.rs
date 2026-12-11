// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for POSIX shell control flow / expansions (`flm-box`) and first-class
//! Rust & Cargo support (`rust_diagnostics`, `PostEditPipeline`, `LspDiagnosticsTool`,
//! `RustBoxCommandHandler`, `FlmBoxEngine`, `SandboxedShellEngine`, and `TerminalTracebackSlicer`).

use flm_agent::{
    hardening::{DiagnosticSeverity, LspDiagnosticsTool, PostEditPipeline},
    rust_diagnostics::{
        CODE_EMPTY_ASSIGN_EXPR, CODE_MISMATCHED_DELIMITER, CODE_MISMATCHED_TYPES,
        CODE_UNCLOSED_DELIMITER, CODE_UNTERMINATED_BLOCK_COMMENT, CODE_UNTERMINATED_RAW_STRING,
        CODE_UNTERMINATED_STRING, analyze_rust_source_diagnostics, parse_cargo_json_diagnostics,
    },
    terminal::{FlmBoxEngine, SandboxedShellEngine, TerminalEngine, TerminalTracebackSlicer},
    tools::FsSandbox,
};

#[test]
fn test_rust_lexer_handles_lifetimes_raw_strings_and_nested_comments_without_false_positives() {
    let valid_rust = r##"
/// Processes a borrowed slice with explicit `'a` and `'static` lifetimes.
pub fn process<'a>(input: &'a str) -> &'static str {
    /* Outer comment /* nested comment with unbalanced { ( [ */ still in comment */
    let raw_json = r#"{"unbalanced_brace": "{[(", "quote": "\"}"#;
    let ch = '{';
    let escaped_quote = '\'';
    if input.is_empty() && ch == '{' && escaped_quote == '\'' {
        return raw_json;
    }
    "ok"
}
"##;
    let diags = analyze_rust_source_diagnostics("src/lib.rs", valid_rust);
    assert!(
        diags.is_empty(),
        "expected 0 diagnostics on valid Rust with lifetimes/raw strings/nested comments, got: {diags:?}"
    );
}

#[test]
fn test_rust_lexer_detects_syntax_and_structural_errors_accurately() {
    // 1. Unterminated block comment -> E0758
    let d_comment = analyze_rust_source_diagnostics("src/a.rs", "fn a() { /* open /* nested */ }");
    assert_eq!(d_comment.len(), 1);
    assert_eq!(
        d_comment[0].code.as_deref(),
        Some(CODE_UNTERMINATED_BLOCK_COMMENT)
    );

    // 2. Unterminated raw string -> E0748
    let d_raw = analyze_rust_source_diagnostics("src/b.rs", "fn b() { let s = r##\"hello\"#; }");
    assert_eq!(d_raw.len(), 1);
    assert_eq!(d_raw[0].code.as_deref(), Some(CODE_UNTERMINATED_RAW_STRING));

    // 3. Unterminated string -> E0765
    let d_str = analyze_rust_source_diagnostics("src/c.rs", "fn c() { let s = \"hello; }");
    assert_eq!(d_str.len(), 1);
    assert_eq!(d_str[0].code.as_deref(), Some(CODE_UNTERMINATED_STRING));

    // 4. Mismatched closing delimiter -> syntax-delimiter
    let d_mismatch = analyze_rust_source_diagnostics("src/d.rs", "fn d() { let v = vec![1, 2); }");
    assert_eq!(d_mismatch.len(), 1);
    assert_eq!(
        d_mismatch[0].code.as_deref(),
        Some(CODE_MISMATCHED_DELIMITER)
    );

    // 5. Unclosed delimiter -> syntax-unclosed
    let d_unclosed = analyze_rust_source_diagnostics("src/e.rs", "fn e() {\n    let x = 1;\n");
    assert_eq!(d_unclosed.len(), 1);
    assert_eq!(d_unclosed[0].code.as_deref(), Some(CODE_UNCLOSED_DELIMITER));

    // 6. Empty assignment RHS (`= ;`) -> E0067 and primitive type mismatch (`let n: usize = "42";`) -> E0308
    let d_tokens = analyze_rust_source_diagnostics(
        "src/f.rs",
        "fn f() {\n    let x = ;\n    let count: usize = \"42\";\n}\n",
    );
    assert_eq!(d_tokens.len(), 2);
    assert_eq!(d_tokens[0].code.as_deref(), Some(CODE_EMPTY_ASSIGN_EXPR));
    assert_eq!(d_tokens[0].line, 2);
    assert_eq!(d_tokens[1].code.as_deref(), Some(CODE_MISMATCHED_TYPES));
    assert_eq!(d_tokens[1].line, 3);
}

#[test]
fn test_cargo_json_diagnostic_parser_and_lsp_ingestion() -> Result<(), Box<dyn std::error::Error>> {
    let sample_cargo_json = r#"{"reason":"compiler-artifact","package_id":"demo 0.1.0","target":{"name":"demo"}}
{"reason":"compiler-message","message":{"rendered":"error[E0308]: mismatched types\n --> src/lib.rs:14:21\n  |\n14|     let count: u32 = \"hello\";\n  |                ---   ^^^^^^^ expected `u32`, found `&str`\n","children":[{"children":[],"code":null,"level":"help","message":"try parsing the string","rendered":null,"spans":[{"byte_end":120,"byte_start":113,"column_end":28,"column_start":21,"expansion":null,"file_name":"src/lib.rs","is_primary":true,"label":null,"line_end":14,"line_start":14,"suggested_replacement":"\"hello\".parse::<u32>()?","suggestion_applicability":"MaybeIncorrect","text":[]}]}],"code":{"code":"E0308","explanation":null},"level":"error","message":"mismatched types","spans":[{"byte_end":120,"byte_start":113,"column_end":28,"column_start":21,"expansion":null,"file_name":"src/lib.rs","is_primary":true,"label":"expected `u32`, found `&str`","line_end":14,"line_start":14,"suggested_replacement":null,"suggestion_applicability":null,"text":[]}]}}
{"reason":"build-finished","success":false}"#;

    let parsed = parse_cargo_json_diagnostics(sample_cargo_json);
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].file, "src/lib.rs");
    assert_eq!(parsed[0].line, 14);
    assert_eq!(parsed[0].column, 21);
    assert_eq!(parsed[0].severity, DiagnosticSeverity::Error);
    assert_eq!(parsed[0].code.as_deref(), Some("E0308"));
    assert!(parsed[0].message.contains("expected `u32`, found `&str`"));
    assert!(parsed[0].message.contains("\"hello\".parse::<u32>()?"));

    // Verify TerminalTracebackSlicer also slices cargo JSON messages
    let slices = TerminalTracebackSlicer::slice(sample_cargo_json);
    assert_ne!(slices.len(), 0);
    assert_eq!(slices[0].file_path.as_deref(), Some("src/lib.rs"));
    assert_eq!(slices[0].line, Some(14));
    assert_eq!(slices[0].error_code.as_deref(), Some("E0308"));

    // Verify LspDiagnosticsTool ingests cargo JSON diagnostics and surfaces them in PostEditPipeline
    let tmp = tempfile::tempdir()?;
    let src_dir = tmp.path().join("src");
    std::fs::create_dir_all(&src_dir)?;
    let lib_rs = src_dir.join("lib.rs");
    std::fs::write(&lib_rs, "pub fn demo() -> u32 {\n    42\n}\n")?;

    let sandbox = FsSandbox::new(tmp.path())?;
    let lsp_tool = std::sync::Arc::new(LspDiagnosticsTool::new(sandbox.clone()));
    let ingested = lsp_tool.ingest_cargo_json_diagnostics(sample_cargo_json);
    assert_eq!(ingested, 1);

    let pipeline = PostEditPipeline::new(sandbox)
        .with_lsp_tool(lsp_tool)
        .with_auto_format(false);
    let outcome = pipeline.execute_post_edit("src/lib.rs", &lib_rs, "edit_file")?;
    assert_eq!(outcome.diagnostics.len(), 1);
    assert_eq!(outcome.diagnostics[0].code.as_deref(), Some("E0308"));
    assert!(
        outcome
            .diagnostics_xml
            .as_deref()
            .is_some_and(|xml| xml.contains("<diagnostics file=\"src/lib.rs\">"))
    );
    Ok(())
}

#[test]
fn test_flm_box_engine_cargo_workflow_and_shell_control_flow()
-> Result<(), Box<dyn std::error::Error>> {
    let mut engine = FlmBoxEngine::new();
    engine.init()?;

    // 1. Create a new Rust crate with `cargo new`, check, test, and run it inside FlmBoxEngine
    let block_new = engine.exec("cargo new hello_ferris && cd hello_ferris && cargo check")?;
    assert_eq!(
        block_new.exit_code,
        Some(0),
        "stderr: {}",
        block_new.stderr_text()
    );
    assert!(block_new.stderr_text().contains("Finished `dev` profile"));

    let block_run = engine.exec("cargo run")?;
    assert_eq!(
        block_run.exit_code,
        Some(0),
        "stderr: {}, stdout: {}",
        block_run.stderr_text(),
        block_run.stdout_text()
    );
    assert_eq!(block_run.stdout_text(), "Hello, world!\n");

    // 2. Write a broken Rust file via heredoc and verify `cargo check` fails with structured diagnostic slice
    let block_broken = engine
        .exec("cat << 'EOF' > src/main.rs\nfn main() {\n    let broken = ;\n}\nEOF\ncargo check")?;
    assert_eq!(block_broken.exit_code, Some(101));
    assert!(block_broken.stderr_text().contains("error[E0067]"));
    assert_ne!(block_broken.diagnostics.len(), 0);
    assert_eq!(
        block_broken.diagnostics[0].error_code.as_deref(),
        Some("E0067")
    );

    // 3. Fix the file, add a unit test, format with `cargo fmt`, and run `cargo test`
    let block_fixed = engine.exec(
        "cat << 'EOF' > src/main.rs\nfn main() {\nprintln!(\"fixed!\");\n}\n#[cfg(test)]\nmod tests {\n#[test]\nfn test_math() {\nassert_eq!(2 + 2, 4);\n}\n}\nEOF\ncargo fmt && cargo check && cargo test",
    )?;
    assert_eq!(
        block_fixed.exit_code,
        Some(0),
        "stderr: {}",
        block_fixed.stderr_text()
    );
    assert!(
        block_fixed
            .stdout_text()
            .contains("test tests::test_math ... ok")
    );

    // 4. Verify that a failing unit test assertion (`assert_eq!(2 + 2, 5)`) actually fails `cargo test`
    let block_fail_test = engine.exec(
        "cat << 'EOF' > src/main.rs\nfn main() {}\n#[cfg(test)]\nmod tests {\n#[test]\nfn test_broken_assertion() {\nassert_eq!(2 + 2, 5);\n}\n}\nEOF\ncargo test",
    )?;
    assert_ne!(
        block_fail_test.exit_code,
        Some(0),
        "expected failing #[test] assertion to fail cargo test, stdout: {}",
        block_fail_test.stdout_text()
    );
    assert!(
        block_fail_test
            .stdout_text()
            .contains("test tests::test_broken_assertion ... FAILED"),
        "stdout: {}",
        block_fail_test.stdout_text()
    );

    // 5. Verify `man cargo`, `man rustc`, `man rustfmt`, and `man sh` work inside FlmBoxEngine
    for topic in ["cargo", "rustc", "rustfmt", "sh"] {
        let man_block = engine.exec(&format!("man {topic}"))?;
        assert_eq!(man_block.exit_code, Some(0), "man {topic} failed");
        assert!(man_block.stdout_text().contains("SYNOPSIS"));
    }

    // 6. Verify terminal completion offers cargo subcommands and highlights POSIX shell keywords
    let comp = engine.complete_input("cargo ch", 8);
    assert!(
        comp.candidates.iter().any(|c| c.insert_text == "check"),
        "expected `check` in cargo subcommand completions, got: {:?}",
        comp.candidates
    );
    let spans = engine.highlight_input("until false; do local x=1; break; done");
    assert!(
        spans
            .iter()
            .any(|s| s.kind == flm_agent::terminal::TerminalHighlightKind::Keyword),
        "expected Keyword spans in POSIX shell loop"
    );

    Ok(())
}

#[test]
fn test_sandboxed_shell_engine_persists_exported_env_and_cargo_defaults()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let sub = tmp.path().join("sub_crate");
    std::fs::create_dir_all(&sub)?;

    let mut shell = SandboxedShellEngine::new(tmp.path());
    shell.init()?;

    let b1 = shell.exec("export FLM_CUSTOM_FLAG=rust_2024 && cd sub_crate")?;
    assert_eq!(b1.exit_code, Some(0));

    let b2 = shell.exec("printf '%s|%s' \"$FLM_CUSTOM_FLAG\" \"$CARGO_BUILD_JOBS\"")?;
    assert_eq!(b2.exit_code, Some(0));
    assert_eq!(b2.stdout_text(), "rust_2024|4");
    assert_eq!(shell.cwd(), flm_config::security::canonicalize_clean(&sub)?);

    Ok(())
}
