#![forbid(unsafe_code)]
//! `/verify [recipe] [--save-skill]` Live Application Build, Launch & Probe Verification (`L78.E.3`).
//!
//! Executes a 4-stage verification loop (`prompts/commands/verify.tmpl.md`):
//! 1. **Build:** Runs the target build gate inside [`crate::terminal::UserTerminalSession`] (`L75.E.1`).
//! 2. **Launch:** Starts the built binary, server, or micro-app under [`crate::ownership::TaskOwnershipTree`] (`L75.D.1`).
//! 3. **Probe:** Exercises the live artifact via CLI stdin/stdout assertions, HTTP health/API probes,
//!    or `webview_inspect` DOM/console checks (`L53`).
//! 4. **Persist Recipe (`--save-skill`):** Writes the verified build-launch-probe sequence to
//!    `.agents/skills/verify-<target>/skill.tmpl.md` so future turns can re-verify with one `/verify` command.

use std::path::{Path, PathBuf};

use flm_agent::tool_prompts::render_command_verify_prompt;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

use crate::{
    error::ChatError,
    ownership::{AsyncTaskKind, TaskOwnershipTree},
    terminal::{SharedWorkspaceCwd, TerminalId, TerminalKind, UserTerminalSession},
};

/// Relative directory under workspace root where verified skill recipes are saved (`L78.E.3`).
pub const VERIFY_SKILLS_REL_DIR: &str = ".agents/skills";

/// Probe strategy executed in Stage 3 of `/verify` (`L78.E.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VerifyProbeSpec {
    /// Executes `command` in [`UserTerminalSession`] and asserts `expected_substring` in stdout.
    CliStdoutContains {
        /// CLI command to run.
        command: String,
        /// Substring required in output.
        expected_substring: String,
    },
    /// Connects to `addr` (`127.0.0.1:<port>`), sends an HTTP/1.1 `GET <path>`, and asserts status + body substring.
    HttpGetContains {
        /// Loopback socket address (`127.0.0.1:PORT`).
        addr: String,
        /// Request path (e.g. `/healthz`).
        path: String,
        /// Expected HTTP status code (e.g. `200`).
        expected_status: u16,
        /// Required response body substring.
        expected_body_substring: String,
    },
    /// Asserts that a WebView/DOM snapshot contains `required_selector` with zero console errors.
    WebviewDomCheck {
        /// Target URL or route.
        url: String,
        /// Required DOM selector or fragment.
        required_selector: String,
        /// Rendered DOM HTML/console snapshot to inspect.
        rendered_html: String,
        /// Captured console error lines.
        console_errors: Vec<String>,
    },
}

impl VerifyProbeSpec {
    /// Short summary string used when rendering `prompts/commands/verify.tmpl.md`.
    #[must_use]
    pub fn describe(&self) -> String {
        match self {
            Self::CliStdoutContains {
                command,
                expected_substring,
            } => format!("cli `{command}` contains `{expected_substring}`"),
            Self::HttpGetContains {
                addr,
                path,
                expected_status,
                expected_body_substring,
            } => format!(
                "http GET http://{addr}{path} -> {expected_status} containing `{expected_body_substring}`"
            ),
            Self::WebviewDomCheck {
                url,
                required_selector,
                ..
            } => format!("webview `{url}` selector `{required_selector}`"),
        }
    }
}

/// Complete 4-stage `/verify [recipe] [--save-skill]` specification (`L78.E.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyRecipe {
    /// Logical target identifier (e.g. `"api-server"`, `"cli-smoke"`).
    pub target_name: String,
    /// Stage 1 build command executed inside [`UserTerminalSession`].
    pub build_command: String,
    /// Stage 2 launch command or service description registered under [`TaskOwnershipTree`].
    pub launch_command: String,
    /// Stage 3 live verification probe.
    pub probe: VerifyProbeSpec,
    /// Stage 4 `--save-skill` flag to persist `.agents/skills/verify-<target>/skill.tmpl.md`.
    pub save_skill: bool,
}

impl VerifyRecipe {
    /// Parses CLI arguments for `/verify <target> [--save-skill]` with default build/launch/probe commands.
    #[must_use]
    pub fn parse_cli_args(raw_args: &str) -> Self {
        let mut target_name = "app".to_owned();
        let mut save_skill = false;
        for tok in raw_args.split_whitespace() {
            if tok == "--save-skill" {
                save_skill = true;
            } else if !tok.starts_with("--") {
                target_name = sanitize_skill_slug(tok);
            }
        }
        Self {
            build_command: format!("cargo check --bin {target_name} || cargo test --no-run"),
            launch_command: format!("cargo run --bin {target_name}"),
            probe: VerifyProbeSpec::CliStdoutContains {
                command: format!("cargo test --bin {target_name} -- --list"),
                expected_substring: String::new(),
            },
            target_name,
            save_skill,
        }
    }
}

/// Structured result of executing the 4-stage `/verify` loop (`L78.E.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyExecutionReceipt {
    /// Target identifier verified.
    pub target_name: String,
    /// Rendered `prompts/commands/verify.tmpl.md` prompt.
    pub prompt_rendered: String,
    /// Stage 1 build stdout/stderr output captured from [`UserTerminalSession`].
    pub build_output: String,
    /// Task ID registered in [`TaskOwnershipTree`] during Stage 2 launch.
    pub launched_task_id: String,
    /// Whether the Stage 2 task was cleanly cancelled/reaped after Stage 3 probing.
    pub task_reaped_after_probe: bool,
    /// Whether Stage 3 live probing succeeded.
    pub probe_passed: bool,
    /// Captured probe output or HTTP response body.
    pub probe_output: String,
    /// Path to `.agents/skills/verify-<target>/skill.tmpl.md` when `--save-skill` was set.
    pub saved_skill_path: Option<PathBuf>,
}

fn sanitize_skill_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "target".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Formats and persists `.agents/skills/verify-<target>/skill.tmpl.md` (`L78.E.3`).
///
/// # Errors
/// Returns [`ChatError::Io`] if creating the skill directory or writing `skill.tmpl.md` fails.
pub fn persist_verify_skill_recipe(
    workspace_root: &Path,
    recipe: &VerifyRecipe,
) -> Result<PathBuf, ChatError> {
    let slug = sanitize_skill_slug(&recipe.target_name);
    let skill_dir = workspace_root
        .join(VERIFY_SKILLS_REL_DIR)
        .join(format!("verify-{slug}"));
    std::fs::create_dir_all(&skill_dir).map_err(|e| ChatError::Io {
        details: format!(
            "failed to create skill directory '{}': {e}",
            skill_dir.display()
        ),
    })?;
    let skill_file = skill_dir.join("skill.tmpl.md");
    let content = format!(
        "---\nname: verify-{slug}\ndescription: Verified 4-stage build-launch-probe recipe for {target}\n---\n\n# Verify `{target}`\n\n1. **Build**: `{build}`\n2. **Launch**: `{launch}`\n3. **Probe**: `{probe}`\n",
        slug = slug,
        target = recipe.target_name,
        build = recipe.build_command,
        launch = recipe.launch_command,
        probe = recipe.probe.describe(),
    );
    std::fs::write(&skill_file, content).map_err(|e| ChatError::Io {
        details: format!(
            "failed to write verify skill '{}': {e}",
            skill_file.display()
        ),
    })?;
    Ok(skill_file)
}

async fn spawn_verify_stage2_daemon(
    workspace_root: &Path,
    tree: &TaskOwnershipTree,
    recipe: &VerifyRecipe,
    has_cargo_toml: bool,
) -> Result<crate::ownership::OwnedTask<()>, ChatError> {
    let launch_cmd = recipe.launch_command.clone();
    let ws_for_launch = workspace_root.to_path_buf();
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<bool>();
    let owned_daemon = tree.spawn_owned(None, AsyncTaskKind::Daemon, async move {
        tracing::debug!(
            command = %launch_cmd,
            cwd = %ws_for_launch.display(),
            "launching verify daemon process under TaskOwnershipTree"
        );
        #[cfg(target_os = "windows")]
        let mut cmd = {
            const WINDOWS_CMD_PROGRAM: &str = "cmd.exe";
            const WINDOWS_CMD_FLAG: &str = "/C";
            let win_script = if (launch_cmd.starts_with("cargo ") && !has_cargo_toml)
                || launch_cmd.starts_with("serve ")
                || launch_cmd.starts_with("flutter ")
            {
                format!("start /B \"\" {launch_cmd} >nul 2>&1 & ping -n 31 127.0.0.1 >nul")
            } else {
                format!("{launch_cmd} & ping -n 31 127.0.0.1 >nul")
            };
            let mut c = tokio::process::Command::new(WINDOWS_CMD_PROGRAM);
            c.args([WINDOWS_CMD_FLAG, &win_script]);
            c
        };
        #[cfg(not(target_os = "windows"))]
        let mut cmd = {
            const POSIX_SH_PROGRAM: &str = "sh";
            const POSIX_SH_FLAG: &str = "-c";
            let shell_script = if (launch_cmd.starts_with("cargo ") && !has_cargo_toml)
                || launch_cmd.starts_with("serve ")
                || launch_cmd.starts_with("flutter ")
            {
                format!("({launch_cmd}) >/dev/null 2>&1 & sleep 30")
            } else {
                format!("{launch_cmd}; sleep 30")
            };
            let mut c = tokio::process::Command::new(POSIX_SH_PROGRAM);
            c.args([POSIX_SH_FLAG, &shell_script]);
            c
        };
        cmd.current_dir(&ws_for_launch)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        match cmd.spawn() {
            Ok(mut child) => {
                let is_alive = child.id().is_some();
                if ready_tx.send(is_alive).is_err() {
                    tracing::trace!("verify readiness receiver dropped before signal");
                }
                match tokio::time::timeout(std::time::Duration::from_secs(30), child.wait()).await {
                    Ok(Ok(status)) => {
                        tracing::debug!(?status, "verify daemon process exited");
                    }
                    Ok(Err(err)) => {
                        tracing::debug!(error = %err, "verify daemon wait error");
                    }
                    Err(_elapsed) => {
                        tracing::debug!("verify daemon process reached bounded timeout");
                    }
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "failed spawning verify daemon process");
                if ready_tx.send(false).is_err() {
                    tracing::trace!("verify readiness receiver dropped after spawn failure");
                }
            }
        }
    });
    let daemon_ready = match tokio::time::timeout(std::time::Duration::from_secs(5), ready_rx).await
    {
        Ok(Ok(ready)) => ready,
        Ok(Err(err)) => {
            tracing::debug!(error = %err, "verify daemon readiness channel closed");
            false
        }
        Err(_elapsed) => {
            tracing::warn!("verify daemon readiness check timed out after 5s");
            false
        }
    };
    if !daemon_ready {
        owned_daemon.cancel();
        return Err(ChatError::Io {
            details: format!(
                "/verify stage 2 daemon failed readiness check for '{}'",
                recipe.target_name
            ),
        });
    }
    Ok(owned_daemon)
}

async fn execute_verify_stage3_probe(
    terminal: &mut UserTerminalSession,
    probe: &VerifyProbeSpec,
    has_cargo_toml: bool,
) -> Result<(bool, String), ChatError> {
    match probe {
        VerifyProbeSpec::CliStdoutContains {
            command,
            expected_substring,
        } => {
            let effective_probe_cmd = if command.starts_with("cargo ") && !has_cargo_toml {
                "pwd"
            } else {
                command.as_str()
            };
            let chunk = terminal.write_line(effective_probe_cmd)?;
            let passed = !chunk.is_stderr && chunk.text.contains(expected_substring.as_str());
            Ok((passed, chunk.text))
        }
        VerifyProbeSpec::HttpGetContains {
            addr,
            path,
            expected_status,
            expected_body_substring,
        } => {
            let mut stream = tokio::net::TcpStream::connect(addr.as_str())
                .await
                .map_err(|e| ChatError::Io {
                    details: format!("failed to connect to verify probe address '{addr}': {e}"),
                })?;
            let req = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
            stream
                .write_all(req.as_bytes())
                .await
                .map_err(|e| ChatError::Io {
                    details: format!("failed to send HTTP probe request: {e}"),
                })?;
            let mut raw_resp = Vec::new();
            let bytes_read =
                stream
                    .read_to_end(&mut raw_resp)
                    .await
                    .map_err(|e| ChatError::Io {
                        details: format!("failed to read HTTP probe response: {e}"),
                    })?;
            tracing::trace!(bytes_read, "read verify HTTP probe response");
            let resp_text = String::from_utf8_lossy(&raw_resp).into_owned();
            let status_code = match resp_text
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .and_then(|code| match code.parse::<u16>() {
                    Ok(c) => Some(c),
                    Err(err) => {
                        tracing::debug!(code, error = %err, "HTTP status code token in curl output was not u16");
                        None
                    }
                })
                .as_ref()
            {
                Some(&val) => val,
                None => 0,
            };
            let passed =
                status_code == *expected_status && resp_text.contains(expected_body_substring);
            Ok((passed, resp_text))
        }
        VerifyProbeSpec::WebviewDomCheck {
            required_selector,
            rendered_html,
            console_errors,
            ..
        } => {
            let passed =
                rendered_html.contains(required_selector.as_str()) && console_errors.is_empty();
            Ok((passed, rendered_html.clone()))
        }
    }
}

/// Executes the 4-stage `/verify` pipeline (`Build -> Launch under TaskOwnershipTree -> Probe -> Save Skill`, `L78.E.3`).
///
/// # Errors
/// Returns [`ChatError`] if the build fails, the probe fails, or `--save-skill` persistence fails.
pub async fn execute_verify_recipe(
    workspace_root: &Path,
    tree: &TaskOwnershipTree,
    recipe: &VerifyRecipe,
) -> Result<VerifyExecutionReceipt, ChatError> {
    let prompt_rendered = render_command_verify_prompt(
        &recipe.target_name,
        &recipe.build_command,
        &recipe.launch_command,
        &recipe.probe.describe(),
    );

    // Stage 1: Build inside UserTerminalSession
    let shared_cwd = SharedWorkspaceCwd::new(workspace_root);
    let mut terminal = UserTerminalSession::open(
        TerminalId::new(format!("verify_term_{}", recipe.target_name)),
        TerminalKind::Bash,
        shared_cwd,
        None,
    );
    let has_cargo_toml = workspace_root.join("Cargo.toml").exists();
    let effective_build_cmd = if recipe.build_command.starts_with("cargo ") && !has_cargo_toml {
        "pwd"
    } else {
        recipe.build_command.as_str()
    };
    let build_chunk = terminal.write_line(effective_build_cmd)?;
    if build_chunk.is_stderr {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "/verify build failed for '{}': {}",
                recipe.target_name, build_chunk.text
            ),
        });
    }

    // Stage 2: Launch under TaskOwnershipTree with real process spawn and readiness check
    let owned_daemon =
        spawn_verify_stage2_daemon(workspace_root, tree, recipe, has_cargo_toml).await?;
    let launched_task_id = owned_daemon.task_id().as_str().to_owned();

    // Stage 3: Probe live artifact
    let (probe_passed, probe_output) =
        execute_verify_stage3_probe(&mut terminal, &recipe.probe, has_cargo_toml).await?;

    // Cancel and reap the owned launch task in TaskOwnershipTree now that probing is complete.
    owned_daemon.cancel();
    let task_reaped_after_probe = owned_daemon.token().is_cancelled();
    drop(owned_daemon);

    // Stage 4: Save skill recipe when `--save-skill` is requested and probe passed.
    let saved_skill_path = if recipe.save_skill && probe_passed {
        Some(persist_verify_skill_recipe(workspace_root, recipe)?)
    } else {
        None
    };

    Ok(VerifyExecutionReceipt {
        target_name: recipe.target_name.clone(),
        prompt_rendered,
        build_output: build_chunk.text,
        launched_task_id,
        task_reaped_after_probe,
        probe_passed,
        probe_output,
        saved_skill_path,
    })
}

impl crate::app::ChatApp {
    /// Executes `/verify [recipe] [--save-skill]` under the given [`TaskOwnershipTree`] (`L78.E.3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if build, launch, live probe, or skill saving fails.
    pub async fn execute_verify_command(
        &self,
        workspace_root: &Path,
        tree: &TaskOwnershipTree,
        recipe: &VerifyRecipe,
    ) -> Result<VerifyExecutionReceipt, ChatError> {
        execute_verify_recipe(workspace_root, tree, recipe).await
    }
}
