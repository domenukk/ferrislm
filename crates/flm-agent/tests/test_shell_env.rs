// verification-level: V5
#![cfg(not(any(target_os = "android", target_os = "ios")))]
//! Tests for milestone L70.A.3: deny-by-default shell environment policy (`ShellEnvPolicy`).
//!
//! The pure `filter` / `child_env` tests drive the policy with synthetic parent environments;
//! the `#[cfg(unix)]` process tests spawn real children through `ShellTool` and check that the
//! user's `PATH`/`HOME` reach the child while secret-shaped variables never do.
#![cfg(test)]

use std::ffi::OsString;

use flm_agent::{
    AgentConfig, ExecutionControlHandle, Tool, ToolError,
    names::{ARG_COMMAND, FIELD_EXIT_CODE, FIELD_STDOUT},
    tools::{
        ShellTool,
        shell_env::{
            DEFAULT_PATH_FALLBACK, ENV_PATH, ENV_VIRTUAL_ENV, EnvNameMatching,
            PASSTHROUGH_ENV_VARS, SECRET_ENV_PREFIXES, SECRET_ENV_SUFFIXES, ShellEnvPolicy,
            WINDOWS_PASSTHROUGH_ENV_VARS, apply_workspace_venv_env, is_secret_env_name,
        },
    },
};
use serde_json::{Value, json};

/// Environment variable name used by the process-level secret isolation test.
const TEST_SECRET_VAR: &str = "FLM_TEST_SECRET_TOKEN";
/// Non-secret companion variable proving that a custom passthrough entry does reach the child.
const TEST_PLAIN_VAR: &str = "FLM_TEST_PLAIN_VALUE";
/// Value printed by the child when a variable is absent (`${VAR:-unset}`).
#[cfg(unix)]
const UNSET_MARKER: &str = "unset";
/// Virtual-memory cap for the `cargo --version` probe: the tool wraps every command in
/// `ulimit -v`, and the rustup proxy needs roughly 1 GiB of address space to start, so the
/// 64 MiB tool default cannot be used for this probe.
const CARGO_PROBE_MEMORY_LIMIT_BYTES: usize = 2 << 30;

fn synthetic_parent(entries: &[(&str, &str)]) -> Vec<(String, String)> {
    entries
        .iter()
        .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
        .collect()
}

fn os_parent(entries: &[(&str, &str)]) -> Vec<(OsString, OsString)> {
    entries
        .iter()
        .map(|(name, value)| (OsString::from(name), OsString::from(value)))
        .collect()
}

fn names(env: &[(String, String)]) -> Vec<&str> {
    env.iter().map(|(name, _)| name.as_str()).collect()
}

fn lookup<'a>(env: &'a [(OsString, OsString)], name: &str) -> Option<&'a str> {
    env.iter()
        .find(|(candidate, _)| candidate == name)
        .and_then(|(_, value)| value.to_str())
}

fn count(env: &[(OsString, OsString)], name: &str) -> usize {
    env.iter()
        .filter(|(candidate, _)| candidate == name)
        .count()
}

#[test]
fn test_filter_keeps_passthrough_and_drops_secrets_and_unknowns() {
    let policy = ShellEnvPolicy::default();
    let parent = synthetic_parent(&[
        ("PATH", "/usr/bin:/bin"),
        ("HOME", "/var/empty/tester"),
        ("CARGO_HOME", "/var/empty/tester/.cargo"),
        ("MY_API_KEY", "k"),
        ("GITHUB_TOKEN", "t"),
        ("AWS_SECRET_ACCESS_KEY", "s"),
        ("hf_token", "h"),
        ("RANDOM_THING", "r"),
    ]);

    let kept = policy.filter(parent);

    assert_eq!(names(&kept), ["PATH", "HOME", "CARGO_HOME"]);
    assert_eq!(
        kept.first().map(|(_, value)| value.as_str()),
        Some("/usr/bin:/bin"),
        "values must be forwarded untouched"
    );
}

#[test]
fn test_secret_detection_is_case_insensitive_for_suffixes_and_prefixes() {
    for name in [
        "MY_API_KEY",
        "my_api_key",
        "GITHUB_TOKEN",
        "hf_token",
        "Hf_Token",
        "AWS_SECRET_ACCESS_KEY",
        "aws_region",
        "KUBECONFIG",
        "kubeconfig",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "DB_PASSWORD",
        "db_passwd",
        "SSH_PRIVATE_KEY",
        "S3_SESSION_KEY",
        "X_CREDENTIALS",
        "APP_SECRET",
        "VAULT_ADDR",
        "docker_host",
        "npm_config_registry",
        "gh_pat",
        "azure_client_id",
        "OPENAI_ORG",
        "anthropic_base_url",
        "gemini_model",
        "HUGGING_FACE_HUB_CACHE",
    ] {
        assert!(
            is_secret_env_name(name),
            "{name} must be classified as secret"
        );
    }
    for name in [
        "PATH",
        "HOME",
        "CARGO_HOME",
        "TOKENIZER",
        "TOKEN_COUNT",
        "SECRETARY",
        "KUB",
        "AWS",
        "PASSWORD_HINT",
        "",
        "_",
    ] {
        assert!(
            !is_secret_env_name(name),
            "{name:?} must not be classified as secret"
        );
    }
}

#[test]
fn test_secret_shape_always_wins_over_passthrough_list() {
    let policy =
        ShellEnvPolicy::default().with_passthrough_vars(["GITHUB_TOKEN", "OPENAI_API_KEY"]);

    assert!(policy.is_passthrough_name("GITHUB_TOKEN"));
    assert!(!policy.allows_name("GITHUB_TOKEN"));
    assert!(!policy.allows_name("github_token"));

    let kept = policy.filter(synthetic_parent(&[
        ("GITHUB_TOKEN", "t"),
        ("OPENAI_API_KEY", "k"),
        ("HOME", "/h"),
    ]));
    assert_eq!(names(&kept), ["HOME"]);
}

#[test]
fn test_default_policy_matches_constants_and_has_no_secret_shaped_entries() {
    let policy = ShellEnvPolicy::default();

    assert_eq!(policy.name_matching(), EnvNameMatching::HOST);
    assert!(PASSTHROUGH_ENV_VARS.contains(&ENV_PATH));
    assert!(PASSTHROUGH_ENV_VARS.contains(&"HOME"));
    assert!(PASSTHROUGH_ENV_VARS.contains(&"CARGO_HOME"));
    assert!(SECRET_ENV_SUFFIXES.contains(&"_TOKEN"));
    assert!(SECRET_ENV_PREFIXES.contains(&"AWS_"));

    for name in PASSTHROUGH_ENV_VARS {
        assert!(!is_secret_env_name(name), "{name} is secret-shaped");
        assert!(policy.allows_name(name), "{name} must be forwarded");
    }
    for name in WINDOWS_PASSTHROUGH_ENV_VARS {
        assert!(!is_secret_env_name(name), "{name} is secret-shaped");
        assert_eq!(
            policy.is_passthrough_name(name),
            cfg!(windows),
            "{name} is Windows-only"
        );
    }
    assert!(!policy.allows_name("RANDOM_THING"));
    assert!(!policy.allows_name("LD_PRELOAD"));
}

#[test]
fn test_with_passthrough_vars_extends_without_duplicates() {
    let policy = ShellEnvPolicy::default().with_passthrough_vars(["HOME", "FLM_EXTRA_DIR"]);

    let home_entries = policy
        .passthrough_vars()
        .iter()
        .filter(|name| *name == "HOME")
        .count();
    assert_eq!(home_entries, 1);
    assert!(policy.allows_name("FLM_EXTRA_DIR"));

    let kept = policy.filter(synthetic_parent(&[("FLM_EXTRA_DIR", "/x"), ("OTHER", "y")]));
    assert_eq!(names(&kept), ["FLM_EXTRA_DIR"]);
}

#[test]
fn test_name_matching_exact_versus_ascii_case_insensitive() {
    assert!(EnvNameMatching::Exact.matches("PATH", "PATH"));
    assert!(!EnvNameMatching::Exact.matches("Path", "PATH"));
    assert!(EnvNameMatching::AsciiCaseInsensitive.matches("Path", "PATH"));
    assert!(EnvNameMatching::AsciiCaseInsensitive.matches("path", "PATH"));
    assert!(!EnvNameMatching::AsciiCaseInsensitive.matches("PATHEXT", "PATH"));

    let exact = ShellEnvPolicy::new([ENV_PATH], EnvNameMatching::Exact);
    assert!(exact.allows_name("PATH"));
    assert!(!exact.allows_name("Path"));

    let windows_like = ShellEnvPolicy::new(
        [ENV_PATH, "SystemRoot"],
        EnvNameMatching::AsciiCaseInsensitive,
    )
    .with_passthrough_vars(["SYSTEMROOT"]);
    assert!(windows_like.allows_name("Path"));
    assert!(windows_like.allows_name("systemroot"));
    assert_eq!(
        windows_like.passthrough_vars().len(),
        2,
        "SYSTEMROOT duplicates SystemRoot under case-insensitive matching"
    );

    let child = windows_like.child_env(os_parent(&[("Path", "C:\\Windows"), ("HOME", "x")]));
    assert_eq!(lookup(&child, "Path"), Some("C:\\Windows"));
    assert_eq!(
        count(&child, ENV_PATH),
        0,
        "existing Path spelling is kept, no duplicate PATH"
    );
}

#[test]
fn test_child_env_applies_path_fallback_only_when_path_is_missing_or_empty() {
    let policy = ShellEnvPolicy::new([ENV_PATH, "HOME"], EnvNameMatching::Exact)
        .with_path_fallback(Some(DEFAULT_PATH_FALLBACK.to_owned()));
    assert_eq!(policy.path_fallback(), Some(DEFAULT_PATH_FALLBACK));

    let forwarded = policy.child_env(os_parent(&[("PATH", "/opt/tools/bin"), ("HOME", "/h")]));
    assert_eq!(lookup(&forwarded, ENV_PATH), Some("/opt/tools/bin"));
    assert_eq!(lookup(&forwarded, "HOME"), Some("/h"));

    let missing = policy.child_env(os_parent(&[("HOME", "/h")]));
    assert_eq!(lookup(&missing, ENV_PATH), Some(DEFAULT_PATH_FALLBACK));
    assert_eq!(count(&missing, ENV_PATH), 1);

    let empty = policy.child_env(os_parent(&[("PATH", ""), ("HOME", "/h")]));
    assert_eq!(lookup(&empty, ENV_PATH), Some(DEFAULT_PATH_FALLBACK));
    assert_eq!(count(&empty, ENV_PATH), 1);

    let disabled = policy.with_path_fallback(None);
    assert_eq!(disabled.path_fallback(), None);
    let none = disabled.child_env(os_parent(&[("HOME", "/h")]));
    assert_eq!(lookup(&none, ENV_PATH), None);
    assert_eq!(lookup(&none, "HOME"), Some("/h"));
}

#[test]
fn test_default_policy_uses_host_path_fallback() {
    let expected = if cfg!(windows) {
        None
    } else {
        Some(DEFAULT_PATH_FALLBACK)
    };
    assert_eq!(ShellEnvPolicy::default().path_fallback(), expected);
}

#[cfg(unix)]
#[test]
fn test_filter_drops_names_that_are_not_utf8() {
    use std::os::unix::ffi::OsStringExt;

    let policy = ShellEnvPolicy::default();
    let parent = vec![
        (
            OsString::from_vec(vec![0xff, b'P', b'A', b'T', b'H']),
            OsString::from("x"),
        ),
        (OsString::from("PATH"), OsString::from("/bin")),
    ];
    let kept = policy.filter(parent);
    assert_eq!(lookup(&kept, ENV_PATH), Some("/bin"));
    assert_eq!(kept.len(), 1);
}

#[test]
fn test_shell_tool_exposes_and_replaces_env_policy() {
    assert_eq!(
        ShellTool::new(AgentConfig::default()).env_policy(),
        &ShellEnvPolicy::default()
    );
    assert_eq!(
        ShellTool::default().env_policy(),
        &ShellEnvPolicy::default()
    );

    let custom = ShellEnvPolicy::new([ENV_PATH], EnvNameMatching::HOST);
    let tool = ShellTool::new(AgentConfig::default()).with_env_policy(custom.clone());
    assert_eq!(tool.env_policy(), &custom);
}

/// Failure modes of the process probes, typed so the helper never panics or defaults silently.
#[derive(Debug)]
enum ProbeError {
    /// The tool itself returned an error.
    Tool(Box<ToolError>),
    /// The command ran but did not exit with code zero.
    UnexpectedExitCode(Option<i64>),
    /// The result payload has no string `stdout` field.
    MissingStdout,
}

impl std::fmt::Display for ProbeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tool(err) => write!(f, "tool error: {err}"),
            Self::UnexpectedExitCode(code) => write!(f, "unexpected exit code {code:?}"),
            Self::MissingStdout => f.write_str("result payload has no string stdout field"),
        }
    }
}

impl From<ToolError> for ProbeError {
    fn from(err: ToolError) -> Self {
        Self::Tool(Box::new(err))
    }
}

async fn run_stdout(tool: &ShellTool, command: &str) -> Result<String, ProbeError> {
    let res = tool.execute(&json!({ ARG_COMMAND: command })).await?;
    let exit_code = res.get(FIELD_EXIT_CODE).and_then(Value::as_i64);
    if exit_code != Some(0) {
        return Err(ProbeError::UnexpectedExitCode(exit_code));
    }
    res.get(FIELD_STDOUT)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or(ProbeError::MissingStdout)
}

fn stdout_mentions_cargo_version(stdout: &str) -> bool {
    stdout.lines().any(|line| line.starts_with("cargo "))
}

#[tokio::test]
async fn test_shell_runs_cargo_through_inherited_path() {
    let tool = ShellTool::new(AgentConfig::default()).with_execution_control(
        ExecutionControlHandle::with_memory_limit(CARGO_PROBE_MEMORY_LIMIT_BYTES),
    );

    match run_stdout(&tool, "cargo --version").await {
        Ok(stdout) => assert!(
            stdout_mentions_cargo_version(&stdout),
            "unexpected `cargo --version` output: {stdout:?}"
        ),
        Err(err) => {
            println!(
                "`cargo --version` failed through the inherited PATH ({err}); parent PATH={:?}; retrying with $CARGO",
                std::env::var_os(ENV_PATH)
            );
            let Ok(cargo_bin) = std::env::var("CARGO") else {
                panic!(
                    "cargo is not runnable via PATH ({err}) and CARGO is not set in the test process"
                );
            };
            let cmd = if cfg!(windows) {
                format!("\"{cargo_bin}\" --version")
            } else {
                format!("'{cargo_bin}' --version")
            };
            let stdout = match run_stdout(&tool, &cmd).await {
                Ok(stdout) => stdout,
                Err(abs_err) => panic!("cargo via absolute path {cargo_bin} failed: {abs_err}"),
            };
            assert!(
                stdout_mentions_cargo_version(&stdout),
                "unexpected output from {cargo_bin} --version: {stdout:?}"
            );
        }
    }
}

#[cfg(unix)]
#[tokio::test]
async fn test_shell_child_sees_parent_home_and_path() {
    let Ok(parent_home) = std::env::var("HOME") else {
        panic!("HOME is not set in the test process; passthrough cannot be verified");
    };
    assert!(!parent_home.is_empty(), "parent HOME must be non-empty");
    let tool = ShellTool::new(AgentConfig::default());

    let Ok(home) = run_stdout(&tool, "sh -c 'printenv HOME'").await else {
        panic!("printenv HOME must succeed");
    };
    assert_eq!(home.trim(), parent_home);

    let Ok(path) = run_stdout(&tool, "sh -c 'echo $PATH'").await else {
        panic!("echo $PATH must succeed");
    };
    assert!(!path.trim().is_empty(), "child PATH must be non-empty");
}

#[cfg(unix)]
#[tokio::test]
async fn test_shell_tool_honours_custom_env_policy_at_process_level() {
    let path_only = ShellEnvPolicy::new([ENV_PATH], EnvNameMatching::HOST);
    let tool = ShellTool::new(AgentConfig::default()).with_env_policy(path_only);

    let cmd = concat!(
        "sh -c 'h=\"$",
        "HOME\"; [ -z \"$h\" ] && h=unset; p=\"$PATH\"; [ -z \"$p\" ] && p=unset; echo \"$h:$p\"'"
    );
    let Ok(stdout) = run_stdout(&tool, cmd).await else {
        panic!("echo must succeed under the PATH-only policy");
    };
    let Some((home, path)) = stdout.trim().split_once(':') else {
        panic!("unexpected output {stdout:?}");
    };
    assert_eq!(home, UNSET_MARKER, "HOME must not reach the child");
    assert_ne!(path, UNSET_MARKER, "PATH must reach the child");
}

#[cfg(unix)]
#[tokio::test]
async fn test_shell_child_never_sees_secret_shaped_parent_variables() {
    // SAFETY: the variable names are unique to this test and every other reader of the process
    // environment in this binary goes through `std::env`, which serialises access internally.
    unsafe {
        std::env::set_var(TEST_SECRET_VAR, "leaked-secret");
    }
    // SAFETY: same reasoning as above; distinct names avoid interference with other tests.
    unsafe {
        std::env::set_var(TEST_PLAIN_VAR, "visible");
    }

    let command =
        format!("sh -c 'echo ${{{TEST_SECRET_VAR}:-unset}} ${{{TEST_PLAIN_VAR}:-unset}}'");

    let default_tool = ShellTool::new(AgentConfig::default());
    let default_stdout = run_stdout(&default_tool, &command).await;

    let extended =
        ShellEnvPolicy::default().with_passthrough_vars([TEST_SECRET_VAR, TEST_PLAIN_VAR]);
    let extended_tool = ShellTool::new(AgentConfig::default()).with_env_policy(extended);
    let extended_stdout = run_stdout(&extended_tool, &command).await;

    // SAFETY: cleanup of the variables set above; see the safety comment there.
    unsafe {
        std::env::remove_var(TEST_SECRET_VAR);
    }
    // SAFETY: cleanup of the variables set above; see the safety comment there.
    unsafe {
        std::env::remove_var(TEST_PLAIN_VAR);
    }

    let Ok(default_stdout) = default_stdout else {
        panic!("echo must succeed under the default policy");
    };
    assert_eq!(
        default_stdout.trim(),
        format!("{UNSET_MARKER} {UNSET_MARKER}"),
        "default policy forwards neither variable"
    );

    let Ok(extended_stdout) = extended_stdout else {
        panic!("echo must succeed under the extended policy");
    };
    assert_eq!(
        extended_stdout.trim(),
        format!("{UNSET_MARKER} visible"),
        "secret-shaped name stays hidden even when explicitly passthrough-listed"
    );
}

#[cfg(windows)]
#[tokio::test]
async fn test_shell_child_never_sees_secret_shaped_parent_variables_windows() {
    // SAFETY: unique variable names within this test binary.
    unsafe {
        std::env::set_var(TEST_SECRET_VAR, "leaked-secret");
    }
    // SAFETY: unique variable names within this test binary.
    unsafe {
        std::env::set_var(TEST_PLAIN_VAR, "visible");
    }

    let command = format!("echo %{TEST_SECRET_VAR}%:%{TEST_PLAIN_VAR}%");
    let extended =
        ShellEnvPolicy::default().with_passthrough_vars([TEST_SECRET_VAR, TEST_PLAIN_VAR]);
    let extended_tool = ShellTool::new(AgentConfig::default()).with_env_policy(extended);
    let extended_stdout = run_stdout(&extended_tool, &command).await;

    // SAFETY: cleanup of the variable set above.
    unsafe {
        std::env::remove_var(TEST_SECRET_VAR);
    }
    // SAFETY: cleanup of the variable set above.
    unsafe {
        std::env::remove_var(TEST_PLAIN_VAR);
    }

    let Ok(extended_stdout) = extended_stdout else {
        panic!("echo must succeed on Windows under extended policy");
    };
    assert!(
        !extended_stdout.contains("leaked-secret"),
        "secret-shaped variable must not leak to Windows child process: {extended_stdout:?}"
    );
    assert!(
        extended_stdout.contains(":visible"),
        "custom non-secret passthrough variable must reach Windows child process: {extended_stdout:?}"
    );
}

#[test]
fn test_apply_workspace_venv_env_activates_dot_venv_and_node_modules_bin() {
    let ws = tempfile::tempdir().expect("create temp workspace");
    let venv_root = ws.path().join(".venv");
    let venv_bin = if cfg!(windows) {
        venv_root.join("Scripts")
    } else {
        venv_root.join("bin")
    };
    let node_bin = ws.path().join("node_modules").join(".bin");
    std::fs::create_dir_all(&venv_bin).expect("create .venv bin dir");
    std::fs::create_dir_all(&node_bin).expect("create node_modules/.bin dir");

    let mut env = os_parent(&[(ENV_PATH, "/usr/local/bin:/usr/bin")]);
    apply_workspace_venv_env(&mut env, ws.path());

    assert_eq!(
        lookup(&env, ENV_VIRTUAL_ENV),
        Some(venv_root.to_str().expect("utf8 venv_root"))
    );
    let path_val = env
        .iter()
        .find(|(k, _)| k == ENV_PATH)
        .map(|(_, v)| v.as_os_str())
        .expect("PATH present");
    let entries: Vec<std::path::PathBuf> = std::env::split_paths(path_val).collect();
    assert_eq!(
        entries.first(),
        Some(&venv_bin),
        ".venv/bin must be first on PATH: {entries:?}"
    );
    assert_eq!(
        entries.get(1),
        Some(&node_bin),
        "node_modules/.bin must follow .venv/bin: {entries:?}"
    );

    // Preserves an explicitly pre-set VIRTUAL_ENV pointing to a different path while still adding node_modules/.bin.
    let other_venv = tempfile::tempdir().expect("other venv");
    let mut env_other = os_parent(&[
        (ENV_PATH, "/usr/bin"),
        (
            ENV_VIRTUAL_ENV,
            other_venv.path().to_str().expect("utf8 other_venv"),
        ),
    ]);
    apply_workspace_venv_env(&mut env_other, ws.path());
    assert_eq!(
        lookup(&env_other, ENV_VIRTUAL_ENV),
        other_venv.path().to_str()
    );
    let other_path_entries: Vec<std::path::PathBuf> = env_other
        .iter()
        .find(|(k, _)| k == ENV_PATH)
        .map(|(_, v)| std::env::split_paths(v).collect())
        .expect("PATH present");
    assert_eq!(other_path_entries.first(), Some(&node_bin));
    assert!(!other_path_entries.contains(&venv_bin));
}

#[test]
fn test_apply_workspace_venv_env_supports_plain_venv_dir() {
    let ws = tempfile::tempdir().expect("create temp workspace");
    let venv_root = ws.path().join("venv");
    let venv_bin = if cfg!(windows) {
        venv_root.join("Scripts")
    } else {
        venv_root.join("bin")
    };
    std::fs::create_dir_all(&venv_bin).expect("create venv bin dir");

    let mut env = os_parent(&[(ENV_PATH, "/usr/bin")]);
    apply_workspace_venv_env(&mut env, ws.path());
    assert_eq!(lookup(&env, ENV_VIRTUAL_ENV), venv_root.to_str());
    let entries: Vec<std::path::PathBuf> = env
        .iter()
        .find(|(k, _)| k == ENV_PATH)
        .map(|(_, v)| std::env::split_paths(v).collect())
        .expect("PATH present");
    assert_eq!(entries.first(), Some(&venv_bin));
}

#[cfg(unix)]
#[tokio::test]
async fn test_shell_tool_and_terminal_engines_auto_activate_workspace_venv() {
    use flm_agent::terminal::{PtyHostEngine, SandboxedShellEngine, TerminalEngine};

    let ws = tempfile::tempdir().expect("create temp workspace");
    let canonical_ws = match flm_config::security::canonicalize_clean(ws.path()) {
        Ok(p) => p,
        Err(err) => {
            tracing::debug!(error = %err, "canonicalize_clean fallback to raw tempdir path");
            ws.path().to_path_buf()
        }
    };
    let venv_root = canonical_ws.join(".venv");
    let venv_bin = venv_root.join("bin");
    std::fs::create_dir_all(&venv_bin).expect("create .venv/bin");

    // 1. ShellTool with PATH-only policy (so host VIRTUAL_ENV cannot interfere) auto-activates .venv.
    let mut cfg = AgentConfig::default();
    cfg.policy.dangerous = flm_config::Decision::Approve;
    let tool = ShellTool::new(cfg)
        .with_workspace_root(&canonical_ws)
        .with_env_policy(ShellEnvPolicy::new([ENV_PATH], EnvNameMatching::HOST));
    let out = run_stdout(&tool, "printf '%s|%s' \"$VIRTUAL_ENV\" \"$PATH\"")
        .await
        .expect("run shell venv probe");
    let (actual_venv, actual_path) = out
        .trim()
        .split_once('|')
        .expect("expected VIRTUAL_ENV|PATH output");
    assert_eq!(actual_venv, venv_root.to_string_lossy());
    assert_eq!(
        actual_path.split(':').next(),
        Some(venv_bin.to_string_lossy().as_ref()),
        "ShellTool must prepend .venv/bin first on PATH: {actual_path}"
    );

    // 2. SandboxedShellEngine & PtyHostEngine also auto-activate .venv when host VIRTUAL_ENV is unset.
    if std::env::var_os(ENV_VIRTUAL_ENV).is_none() {
        let mut sandboxed = SandboxedShellEngine::new(&canonical_ws);
        let blk = sandboxed
            .exec("printf '%s|%s' \"$VIRTUAL_ENV\" \"$PATH\"")
            .expect("SandboxedShellEngine venv probe");
        let text = blk.stdout_lossy();
        let (sb_venv, sb_path) = text.trim().split_once('|').expect("sb VIRTUAL_ENV|PATH");
        assert_eq!(sb_venv, venv_root.to_string_lossy());
        assert_eq!(
            sb_path.split(':').next(),
            Some(venv_bin.to_string_lossy().as_ref())
        );

        let mut pty = PtyHostEngine::new(&canonical_ws);
        let pty_blk = pty
            .exec("printf '%s|%s' \"$VIRTUAL_ENV\" \"$PATH\"")
            .expect("PtyHostEngine venv probe");
        let pty_text = pty_blk.stdout_lossy();
        let (pty_venv, pty_path) = pty_text
            .trim()
            .split_once('|')
            .expect("pty VIRTUAL_ENV|PATH");
        assert_eq!(pty_venv, venv_root.to_string_lossy());
        assert_eq!(
            pty_path.split(':').next(),
            Some(venv_bin.to_string_lossy().as_ref())
        );
    }
}

#[test]
fn test_ensure_workspace_venv_creates_reuses_and_falls_back_to_python3_venv() {
    use flm_agent::tools::shell_env::{WorkspaceVenvProvisioner, ensure_workspace_venv};

    // 1. Fresh workspace provisioning creates a real, executable `.venv` and reuses it on repeat calls.
    let ws = tempfile::tempdir().expect("create workspace");
    let created = ensure_workspace_venv(ws.path()).expect("bootstrap workspace .venv");
    assert!(created.was_created());
    assert!(matches!(
        created.provisioner,
        WorkspaceVenvProvisioner::Uv | WorkspaceVenvProvisioner::PythonVenv
    ));
    assert_eq!(created.venv_root, ws.path().join(".venv"));
    assert!(created.bin_dir.is_dir());
    assert!(created.python_executable.is_file());

    let probe = std::process::Command::new(&created.python_executable)
        .args(["-c", "import sys; print(sys.prefix)"])
        .output()
        .expect("run bootstrapped venv python");
    assert!(probe.status.success());
    let reported_prefix = String::from_utf8_lossy(&probe.stdout).trim().to_owned();
    assert_ne!(reported_prefix, "");

    let reused = ensure_workspace_venv(ws.path()).expect("reuse existing workspace .venv");
    assert!(!reused.was_created());
    assert_eq!(reused.provisioner, WorkspaceVenvProvisioner::Existing);
    assert_eq!(reused.venv_root, created.venv_root);
    assert_eq!(reused.python_executable, created.python_executable);

    // 2. Explicitly test `python3 -m venv .venv` fallback when `uv` is absent on PATH.
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        use flm_agent::tools::shell_env::ensure_workspace_venv_with_path;
        let py_only_bin = tempfile::tempdir().expect("create py-only bin dir");
        let host_path = std::env::var_os(ENV_PATH).expect("PATH must be set to locate python3");
        let host_py3 = std::env::split_paths(&host_path)
            .map(|d| d.join("python3"))
            .find(|p| p.is_file());
        if let Some(py3_path) = host_py3 {
            symlink(&py3_path, py_only_bin.path().join("python3")).expect("symlink python3");
            let ws_fallback = tempfile::tempdir().expect("create fallback workspace");
            let fb_status = ensure_workspace_venv_with_path(
                ws_fallback.path(),
                Some(py_only_bin.path().as_os_str()),
            )
            .expect("fallback python3 -m venv must succeed");
            assert_eq!(fb_status.provisioner, WorkspaceVenvProvisioner::PythonVenv);
            assert!(fb_status.was_created());
            assert!(fb_status.python_executable.is_file());
        }

        // 3. Empty PATH with no uv and no python3 returns a clean NotFound io::Error.
        let empty_bin = tempfile::tempdir().expect("create empty bin dir");
        let ws_missing = tempfile::tempdir().expect("create missing-toolchain workspace");
        let err =
            ensure_workspace_venv_with_path(ws_missing.path(), Some(empty_bin.path().as_os_str()))
                .expect_err("empty PATH must return NotFound");
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
    }
}
