// verification-level: V2
//! Gate R tests for `L164.A.2`: Landlock containment is prepared in the parent, fails closed
//! by policy, rejects unopenable required rule paths, and restricts TCP on Landlock ABI ≥ 4.
#![cfg(all(feature = "tool-shell", target_os = "linux"))]

use std::{error::Error, net::TcpListener, path::Path};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_agent::{
    AgentConfig,
    config::SessionExecutionMode,
    names::ARG_COMMAND,
    tool::Tool,
    tools::{
        ContainmentUnavailable, ContainmentWarning, NetworkContainment, PreparedContainment,
        ProcessSandboxConfig, SandboxPolicy, SandboxSetupError, ShellTool,
    },
};
use serde_json::{Value, json};

const FIXTURE_SEED: u64 = 0x1640_A002_1A2D_10C4;
const LOOPBACK: &str = "127.0.0.1";
const EPHEMERAL_PORT: u16 = 0;
const CONNECTED_MARKER: &str = "l164-connected";
const FIELD_STDOUT: &str = "stdout";
const FIELD_EXIT_CODE: &str = "exit_code";
const FIELD_CONTAINMENT_WARNING: &str = "containment_warning";
const MISSING_ROOT_PARENT: &str = "/nonexistent-l164-root";

fn restricted_config() -> AgentConfig {
    let mut config = AgentConfig::default();
    config.shell.full_shell = false;
    config.shell.use_internal_shell = false;
    config.shell.termux_bridge_enabled = false;
    config
}

fn connect_command(port: u16) -> String {
    format!("exec 3<>/dev/tcp/{LOOPBACK}/{port} && echo {CONNECTED_MARKER}")
}

/// Outcome of a contained TCP connect attempt, read from the real shell result.
#[derive(Debug, PartialEq, Eq)]
enum ConnectOutcome {
    Connected,
    Denied,
    /// The kernel lacks Landlock TCP support and the shell surfaced that warning.
    UnrestrictedWithWarning,
}

fn classify(value: &Value) -> Result<ConnectOutcome, serde_json::Error> {
    let connected = value
        .get(FIELD_STDOUT)
        .and_then(Value::as_str)
        .is_some_and(|out| out.contains(CONNECTED_MARKER))
        && value.get(FIELD_EXIT_CODE).and_then(Value::as_i64) == Some(0);
    let warning = match value.get(FIELD_CONTAINMENT_WARNING) {
        Some(raw) => Some(serde_json::from_value::<ContainmentWarning>(raw.clone())?),
        None => None,
    };
    let warned = matches!(
        warning,
        Some(ContainmentWarning::NetworkUnrestricted { .. })
    );
    Ok(match (connected, warned) {
        (true, true) => ConnectOutcome::UnrestrictedWithWarning,
        (true, false) => ConnectOutcome::Connected,
        (false, _) => ConnectOutcome::Denied,
    })
}

async fn run_connect(shell: &ShellTool, port: u16) -> Result<ConnectOutcome, Box<dyn Error>> {
    let value = shell
        .execute(&json!({ ARG_COMMAND: connect_command(port) }))
        .await?;
    Ok(classify(&value)?)
}

#[test]
fn test_unavailable_containment_fails_closed_unless_policy_warns() {
    let reason = ContainmentUnavailable::LandlockUnsupported {
        detail: format!(
            "probe errno fixture {}",
            RomuDuoJrRand::with_seed(FIXTURE_SEED).next()
        ),
    };
    match PreparedContainment::from_unavailable(SandboxPolicy::FailClosed, reason.clone()) {
        Err(SandboxSetupError::Unavailable(got)) => assert_eq!(got, reason),
        other => panic!("FailClosed must refuse, got {other:?}"),
    }
    match PreparedContainment::from_unavailable(SandboxPolicy::WarnUnconfined, reason.clone()) {
        Ok(PreparedContainment::Unconfined {
            warning: ContainmentWarning::Unconfined { reason: text },
        }) => assert_eq!(text, reason.to_string()),
        other => panic!("WarnUnconfined must degrade with a warning, got {other:?}"),
    }
    assert_eq!(SandboxPolicy::default(), SandboxPolicy::FailClosed);
}

#[test]
fn test_missing_required_workspace_rule_path_is_a_typed_error() {
    let missing_root = Path::new(MISSING_ROOT_PARENT)
        .join(RomuDuoJrRand::with_seed(FIXTURE_SEED).next().to_string());
    let config = ProcessSandboxConfig::from_workspace_root(&missing_root);
    match config.prepare(SandboxPolicy::FailClosed) {
        Err(SandboxSetupError::RulePath { path, .. }) => assert_eq!(path, missing_root),
        other => panic!("an unopenable workspace root must not be skipped, got {other:?}"),
    }
}

#[test]
fn test_execution_mode_selects_network_containment() {
    assert_eq!(
        NetworkContainment::for_execution_mode(SessionExecutionMode::PlanReadOnly),
        NetworkContainment::DenyTcp
    );
    assert_eq!(
        NetworkContainment::for_execution_mode(SessionExecutionMode::Anonymous),
        NetworkContainment::DenyTcp
    );
    assert_eq!(
        NetworkContainment::for_execution_mode(SessionExecutionMode::Standard),
        NetworkContainment::Unrestricted
    );
    let shell =
        ShellTool::new(restricted_config()).with_execution_mode(SessionExecutionMode::PlanReadOnly);
    assert_eq!(shell.network_containment(), NetworkContainment::DenyTcp);
}

#[tokio::test]
async fn test_deny_tcp_blocks_contained_connect_and_unrestricted_allows_it()
-> Result<(), Box<dyn Error>> {
    let listener = TcpListener::bind((LOOPBACK, EPHEMERAL_PORT))?;
    let port = listener.local_addr()?.port();
    let temp = tempfile::tempdir()?;
    let ws = temp.path().canonicalize()?;

    let open_shell = ShellTool::new(restricted_config())
        .with_execution_mode(SessionExecutionMode::Yolo)
        .with_workspace_root(&ws);
    assert!(open_shell.is_workspace_containment_enabled());
    assert_eq!(
        run_connect(&open_shell, port).await?,
        ConnectOutcome::Connected,
        "control: unrestricted contained shell must reach the loopback listener"
    );

    let denied_shell = ShellTool::new(restricted_config())
        .with_execution_mode(SessionExecutionMode::Yolo)
        .with_workspace_root(&ws)
        .with_network_containment(NetworkContainment::DenyTcp);
    let outcome = run_connect(&denied_shell, port).await?;
    assert!(
        matches!(
            outcome,
            ConnectOutcome::Denied | ConnectOutcome::UnrestrictedWithWarning
        ),
        "DenyTcp must block connect, or surface NetworkUnrestricted on ABI < 4; got {outcome:?}"
    );
    assert_eq!(
        listener.local_addr()?.port(),
        port,
        "listener stays bound for both probes"
    );
    Ok(())
}
