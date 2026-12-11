#![forbid(unsafe_code)]
//! `flm skills {list, install, remove, doctor}` CLI surface backed by pure-Rust `flm-vcs`.
//!
//! Integrates `gix` / `jj-lib`, upfront `sanitize_project_instructions`, SHA-256 `ConsentRecord` tracking,
//! Apple App Store Review Guideline 2.5.2 enforcement (`HostCapabilities::allows_jit_or_child_exec()`),
//! and declarative `SKILL.md` `requires: { bins, env, os }` environment gating (`L138.E.1`).

use std::path::{Path, PathBuf};

use clap::{Args, Subcommand};
use flm_agent::{
    HostCapabilities,
    skills::{
        SkillEligibilityAudit, SkillInstallOptions, SkillInstallReceipt, SkillLoader,
        install_skill_from_git_or_path, remove_installed_skill, resolve_skills_root_dir,
    },
};
use flm_common::{Error, Result};
use serde::{Deserialize, Serialize};

/// CLI arguments for `flm skills` (`L138.E.1`).
#[derive(Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct SkillsCliArgs {
    /// Optional workspace root directory (defaults to current working directory).
    #[arg(long, global = true)]
    pub workdir: Option<PathBuf>,
    /// Operate on user-global skills (`~/.config/flm/skills/<name>`) instead of workspace `.flm/skills/<name>`.
    #[arg(long, global = true)]
    pub global: bool,
    /// Subcommand (`list`, `install`, `remove`, `doctor`; defaults to `list`).
    #[command(subcommand)]
    pub command: Option<SkillsSubcommand>,
}

/// Subcommands for `flm skills` (`L138.E.1`).
#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub enum SkillsSubcommand {
    /// List discovered skills, their token budgets, and `requires` eligibility status.
    #[command(visible_alias = "ls")]
    List,
    /// Install a skill from a Git repository URL, GitHub shorthand (`owner/repo`), or local path via `flm-vcs`.
    #[command(visible_alias = "add")]
    Install {
        /// Repository URL (`https://...`, `git@...`, `file://...`), GitHub shorthand (`owner/repo`), or local repo path.
        repo_url_or_shorthand: String,
        /// Optional subdirectory inside the repository containing `SKILL.md` (e.g. `skills/rust-perf`).
        #[arg(long)]
        path: Option<String>,
        /// Optional branch name to check out when cloning.
        #[arg(long)]
        branch: Option<String>,
        /// Approve generating a SHA-256 `ConsentRecord` for the installed skill.
        #[arg(long, default_value_t = true)]
        yes: bool,
        /// Simulate iOS App Store Guideline 2.5.2 host capabilities during installation audit.
        #[arg(long)]
        ios_sandbox: bool,
    },
    /// Remove an installed skill directory from `.flm/skills/<name>` (or `~/.config/flm/skills/<name>` with `--global`).
    #[command(visible_alias = "rm", visible_alias = "uninstall")]
    Remove {
        /// Installed skill name to remove.
        name: String,
    },
    /// Audit skill environment eligibility (`requires: { bins, env, os }`) and token efficiency (`/skill-doctor`).
    #[command(visible_alias = "audit")]
    Doctor,
}

/// Structured report returned by [`execute_skills_command`] (`L138.E.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillsCommandReport {
    /// Subcommand action executed (`"list"`, `"install"`, `"remove"`, or `"doctor"`).
    pub action: String,
    /// Human-readable formatted output.
    pub formatted_output: String,
    /// Eligibility audits for discovered skills (`list` and `doctor`).
    pub audits: Vec<SkillEligibilityAudit>,
    /// Token efficiency diagnostics when `action == "doctor"`.
    #[serde(default)]
    pub diagnostics: Vec<flm_agent::SkillDoctorDiagnostic>,
    /// Installation receipt when `action == "install"`.
    pub install_receipt: Option<SkillInstallReceipt>,
    /// Removed skill directory when `action == "remove"`.
    pub removed_path: Option<PathBuf>,
}

fn skill_err_to_core(err: &impl std::fmt::Display) -> Error {
    Error::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        err.to_string(),
    ))
}

fn resolve_effective_workdir(args: &SkillsCliArgs) -> PathBuf {
    if let Some(ref dir) = args.workdir {
        return dir.clone();
    }
    match std::env::current_dir() {
        Ok(dir) => dir,
        Err(err) => {
            tracing::warn!(error = %err, "Failed resolving current_dir for flm skills; defaulting to '.'");
            PathBuf::from(".")
        }
    }
}

fn resolve_skills_target_dir(workdir: &Path, global: bool) -> PathBuf {
    if global {
        resolve_skills_root_dir(workdir, true, None)
    } else {
        workdir.to_path_buf()
    }
}

fn execute_skills_list(workdir: &Path, global: bool) -> SkillsCommandReport {
    let root_dir = resolve_skills_target_dir(workdir, global);
    let mut loader = SkillLoader::new(root_dir.to_string_lossy().into_owned());
    let skills = loader.discover_workspace_skills(&root_dir);
    let audits = loader.audit_skill_eligibility(&skills);
    let mut formatted = loader.format_skills_table(&skills);
    let ineligible = loader.ineligible_skills();
    if !ineligible.is_empty() {
        formatted.push_str("\nGated skills (0 tokens in Zone 0c):\n");
        for (entry, reasons) in &ineligible {
            let joined: Vec<String> = reasons.iter().map(ToString::to_string).collect();
            if let Err(err) = std::fmt::Write::write_fmt(
                &mut formatted,
                format_args!("- {} ({})\n", entry.metadata.name, joined.join(", ")),
            ) {
                tracing::trace!(error = %err, "skills table String fmt write");
            }
        }
    }
    SkillsCommandReport {
        action: "list".to_owned(),
        formatted_output: formatted.trim_end().to_owned(),
        audits,
        diagnostics: Vec::new(),
        install_receipt: None,
        removed_path: None,
    }
}

fn execute_skills_doctor(workdir: &Path, global: bool) -> SkillsCommandReport {
    let root_dir = resolve_skills_target_dir(workdir, global);
    let mut loader = SkillLoader::new(root_dir.to_string_lossy().into_owned());
    let skills = loader.discover_workspace_skills(&root_dir);
    let audits = loader.audit_skill_eligibility(&skills);
    let diagnostics = loader.run_skill_doctor(&skills);
    let formatted = loader.format_skill_doctor_summary(&skills);
    SkillsCommandReport {
        action: "doctor".to_owned(),
        formatted_output: formatted,
        audits,
        diagnostics,
        install_receipt: None,
        removed_path: None,
    }
}

/// Executes a `flm skills` subcommand against `workdir` (`L138.E.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if repository cloning, sanitization, Guideline 2.5.2 checks, or removal fails.
pub fn execute_skills_command(args: &SkillsCliArgs, workdir: &Path) -> Result<SkillsCommandReport> {
    let subcmd = args.command.clone().unwrap_or(SkillsSubcommand::List);
    match subcmd {
        SkillsSubcommand::List => Ok(execute_skills_list(workdir, args.global)),
        SkillsSubcommand::Install {
            repo_url_or_shorthand,
            path,
            branch,
            yes,
            ios_sandbox,
        } => {
            let host_capabilities = if ios_sandbox {
                HostCapabilities::ios()
            } else {
                HostCapabilities::for_current_platform()
            };
            let opts = SkillInstallOptions {
                workspace_root: workdir.to_path_buf(),
                global_skills_dir: None,
                subpath: path,
                branch,
                global: args.global,
                approve_consent: yes,
                host_capabilities,
            };
            let receipt = install_skill_from_git_or_path(&repo_url_or_shorthand, &opts)
                .map_err(|e| skill_err_to_core(&e))?;
            let audit_note = if receipt.had_injection_payloads {
                "sanitized-injection-payloads"
            } else {
                "clean"
            };
            let formatted = format!(
                "Installed skill `{}` to `{}` (commit={}, audit={audit_note}, sha256={}).",
                receipt.skill_name,
                receipt.installed_dir.display(),
                receipt.vcs_summary.head_commit_id,
                receipt.sha256_hex
            );
            Ok(SkillsCommandReport {
                action: "install".to_owned(),
                formatted_output: formatted,
                audits: Vec::new(),
                diagnostics: Vec::new(),
                install_receipt: Some(receipt),
                removed_path: None,
            })
        }
        SkillsSubcommand::Remove { name } => {
            let removed = remove_installed_skill(workdir, &name, args.global, None)
                .map_err(|e| skill_err_to_core(&e))?;
            let formatted = format!("Removed skill `{name}` from `{}`.", removed.display());
            Ok(SkillsCommandReport {
                action: "remove".to_owned(),
                formatted_output: formatted,
                audits: Vec::new(),
                diagnostics: Vec::new(),
                install_receipt: None,
                removed_path: Some(removed),
            })
        }
        SkillsSubcommand::Doctor => Ok(execute_skills_doctor(workdir, args.global)),
    }
}

/// Runs `flm skills` and prints human or JSON output (`L138.E.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if the underlying skills command fails.
pub fn run_skills_cmd(args: &SkillsCliArgs, json_output: bool) -> Result<SkillsCommandReport> {
    let workdir = resolve_effective_workdir(args);
    let report = execute_skills_command(args, &workdir)?;
    if json_output {
        crate::out_json!(&report);
    } else {
        crate::out_println!("{}", report.formatted_output);
    }
    Ok(report)
}
