// verification-level: V5
//! Acceptance tests for `UserTerminalSession` (`Bash | Python`), shared `WorkspaceContext.cwd`,
//! and `TABLE_TERMINAL_SESSIONS` restart recovery (`L75.E.1`).
#![cfg(test)]

use flm_chat::{
    RESTARTED_SCROLLBACK_MARKER, SharedWorkspaceCwd, TerminalId, TerminalKind, UserTerminalSession,
    execute_agent_shell_in_shared_cwd,
};

#[test]
fn test_terminal_session_shared_cwd_with_agent_and_restart_persistence() {
    let temp = tempfile::tempdir().expect("tempdir must be created");
    let workspace_root = temp.path().join("workspace");
    let sub_dir = workspace_root.join("sub");
    let store_dir = temp.path().join("store");
    std::fs::create_dir_all(&sub_dir).expect("sub_dir must be created");
    std::fs::create_dir_all(&store_dir).expect("store_dir must be created");

    let shared_cwd = SharedWorkspaceCwd::new(&workspace_root);
    let term_id = TerminalId::new("term_acceptance_1");

    // 1. Open UserTerminalSession (Bash) sharing `WorkspaceContext.cwd`.
    let mut session = UserTerminalSession::open(
        term_id.clone(),
        TerminalKind::Bash,
        shared_cwd.clone(),
        Some(store_dir.clone()),
    );

    // 2. Run `cd sub && pwd` in the user terminal.
    let term_chunk = session
        .write_line("cd sub && pwd")
        .expect("cd sub && pwd in terminal must succeed");
    let term_pwd = term_chunk.text.trim();

    // 3. Follow immediately with an agent `shell` call `pwd` sharing `WorkspaceContext.cwd`.
    let agent_pwd_out = execute_agent_shell_in_shared_cwd(&shared_cwd, "pwd")
        .expect("agent shell pwd must succeed");
    let agent_pwd = agent_pwd_out.trim();

    assert_eq!(
        term_pwd, agent_pwd,
        "cd in the user terminal must update the agent's next cwd (`{term_pwd}` == `{agent_pwd}`)"
    );
    assert!(
        agent_pwd.ends_with("sub"),
        "shared cwd must point to the `sub` directory (`{agent_pwd}`)"
    );

    // 4. Close the app/session mid-session and reopen from `TABLE_TERMINAL_SESSIONS`.
    let closed_snapshot = session.close().expect("close must persist session");
    assert_eq!(closed_snapshot.history, vec!["cd sub && pwd".to_owned()]);

    let fresh_shared_cwd = SharedWorkspaceCwd::new(&workspace_root);
    let reopened = UserTerminalSession::reopen(&term_id, fresh_shared_cwd, &store_dir)
        .expect("reopen from TABLE_TERMINAL_SESSIONS must succeed");

    assert_eq!(
        reopened.cwd(),
        closed_snapshot.cwd,
        "reopened session must restore `cwd`"
    );
    assert_eq!(
        reopened.history(),
        vec!["cd sub && pwd".to_owned()],
        "reopened session must restore command history"
    );
    let restored_scrollback = reopened.scrollback_text();
    assert!(
        restored_scrollback.contains("cd sub && pwd")
            && restored_scrollback.contains(term_pwd)
            && restored_scrollback.contains(RESTARTED_SCROLLBACK_MARKER),
        "reopened scrollback must preserve prior output and append `{RESTARTED_SCROLLBACK_MARKER}`"
    );
}
