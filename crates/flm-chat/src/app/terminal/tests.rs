use super::{SharedWorkspaceCwd, run_shell_tracking_cwd};

#[test]
fn test_run_shell_tracking_cwd_propagates_nonzero_exit_code() {
    let tmp = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir failed: {e}"));
    let sub = tmp.path().join("sub");
    std::fs::create_dir_all(&sub).unwrap_or_else(|e| panic!("create_dir_all failed: {e}"));
    let shared_cwd = SharedWorkspaceCwd::new(tmp.path());

    let (out_ok, is_err_ok) = run_shell_tracking_cwd(&shared_cwd, "cd sub && echo ok")
        .unwrap_or_else(|e| panic!("run_shell_tracking_cwd ok failed: {e}"));
    assert!(!is_err_ok);
    assert_eq!(out_ok.trim(), "ok");
    assert!(shared_cwd.get().ends_with("sub"));

    let (out_fail_stderr, is_err_stderr) =
        run_shell_tracking_cwd(&shared_cwd, "echo boom >&2; exit 42")
            .unwrap_or_else(|e| panic!("run_shell_tracking_cwd stderr fail failed: {e}"));
    assert!(
        is_err_stderr,
        "non-zero exit code with stderr must report is_stderr=true"
    );
    assert!(out_fail_stderr.contains("boom"));

    let (_out_fail_silent, is_err_silent) = run_shell_tracking_cwd(&shared_cwd, "exit 7")
        .unwrap_or_else(|e| panic!("run_shell_tracking_cwd silent fail failed: {e}"));
    assert!(
        is_err_silent,
        "non-zero exit code must propagate across trailing pwd sentinel printf"
    );
}
