// verification-level: V5
//! Acceptance tests for typed `ContextAttachment` resolution in `prepare_turn_request` (`L75.E.2`).
#![cfg(test)]

use std::collections::HashMap;

use flm_chat::{
    AttachmentResolutionContext, ContextAttachment, LineRange, MAX_ATTACHMENT_BYTES,
    SharedWorkspaceCwd, TerminalId, TerminalKind, UserTerminalSession,
    context_attachment::UserInput, parse_cli_attach_spec, prepare_turn_request,
};

#[test]
fn test_terminal_output_range_attachment_appears_verbatim_in_rendered_prompt() {
    let temp = tempfile::tempdir().expect("tempdir must be created");
    let workspace_root = temp.path().join("workspace");
    let store_dir = temp.path().join("store");
    std::fs::create_dir_all(&workspace_root).expect("workspace_root must be created");
    std::fs::create_dir_all(&store_dir).expect("store_dir must be created");

    let shared_cwd = SharedWorkspaceCwd::new(&workspace_root);
    let term_id = TerminalId::new("term_ctx_1");
    let mut term = UserTerminalSession::open(
        term_id.clone(),
        TerminalKind::Bash,
        shared_cwd,
        Some(store_dir.clone()),
    );

    term.write_line("printf 'alpha_line_1\\nbeta_exact_match_line_2\\ngamma_line_3\\n'")
        .expect("terminal write must succeed");

    let mut terminals = HashMap::new();
    terminals.insert(term_id.clone(), term);

    // Attach lines 2..=3 of the terminal scrollback (`$ printf ...`, `alpha_line_1`, `beta_exact_match_line_2`)
    let attachment = ContextAttachment::TerminalOutput {
        session: term_id,
        range: LineRange::new(2, 3),
    };
    let user_input = UserInput::new("Inspect the attached terminal output:", vec![attachment]);
    let ctx = AttachmentResolutionContext {
        workspace_root: &workspace_root,
        store_dir: Some(&store_dir),
        tree: None,
        terminals: &terminals,
    };

    let rendered_prompt =
        prepare_turn_request(&user_input, &ctx).expect("prepare_turn_request must succeed");

    assert!(
        rendered_prompt.contains("alpha_line_1\nbeta_exact_match_line_2"),
        "attached TerminalOutput range must appear verbatim in the rendered prompt, got:\n{rendered_prompt}"
    );
    assert!(
        !rendered_prompt.contains("gamma_line_3"),
        "lines outside the requested LineRange (2..=3) must not be included"
    );
}

#[test]
fn test_file_attachment_sandbox_enforcement_and_store_and_pointer_cap() {
    let temp = tempfile::tempdir().expect("tempdir must be created");
    let workspace_root = temp.path().join("workspace");
    let store_dir = temp.path().join("store");
    std::fs::create_dir_all(&workspace_root).expect("workspace_root must be created");
    std::fs::create_dir_all(&store_dir).expect("store_dir must be created");

    // 1. Verify sandbox blocks path traversal (`../secret.txt`).
    let escape_input = UserInput::new(
        "Read secret",
        vec![ContextAttachment::File {
            root: "workspace".to_owned(),
            path: std::path::PathBuf::from("../secret.txt"),
            range: None,
            hash: None,
        }],
    );
    let terminals = HashMap::new();
    let ctx = AttachmentResolutionContext {
        workspace_root: &workspace_root,
        store_dir: Some(&store_dir),
        tree: None,
        terminals: &terminals,
    };
    assert!(
        prepare_turn_request(&escape_input, &ctx).is_err(),
        "FsSandbox must reject path traversal outside workspace_root"
    );

    // 2. Verify store-and-pointer rule above `MAX_ATTACHMENT_BYTES`.
    let oversized_path = workspace_root.join("large_log.txt");
    let oversized_content = "X".repeat(MAX_ATTACHMENT_BYTES + 4096);
    std::fs::write(&oversized_path, &oversized_content).expect("write oversized file");

    let parsed_attach =
        parse_cli_attach_spec("file:large_log.txt").expect("parse file attach spec");
    let large_input = UserInput::new("Check large log", vec![parsed_attach]);
    let rendered = prepare_turn_request(&large_input, &ctx).expect("prepare_turn_request");
    assert!(
        rendered.contains("truncated at") && rendered.contains("stored at"),
        "attachments exceeding MAX_ATTACHMENT_BYTES must apply the store-and-pointer rule"
    );
}
