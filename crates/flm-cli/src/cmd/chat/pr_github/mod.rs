//! GitHub PR checkout (`flm pr checkout <num>`) and Actions workflow runner (`flm github run`) (`L131.B.1`).
//!
//! - `flm pr checkout <num>` (or `flm pr <num>`) fetches pull request metadata, review comments,
//!   and failing CI check-run logs, prepares an isolated worktree directory, and writes a
//!   structured `.flm/pr_context_<num>.json` + `.flm/pr_context_<num>.md` session prompt.
//! - `flm github run` parses GitHub Actions webhook payloads (`GITHUB_EVENT_PATH`) when `/flm`
//!   is mentioned in an issue or PR review comment, generates the autonomous response report,
//!   and optionally posts a comment back to the GitHub REST API.

#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use clap::{Args, Subcommand};
use serde::{Deserialize, Serialize};
use serde_json::Value;

mod http_client;
pub use http_client::should_attach_github_token;
use http_client::{http_get_json, http_post_json};

/// Default slash command trigger detected by `flm github run` inside issue/PR comments.
pub const DEFAULT_GITHUB_COMMENT_TRIGGER: &str = "/flm";

/// CLI arguments for `flm pr`.
#[derive(Args, Debug, Clone, Default)]
pub struct PrCliArgs {
    /// Optional subcommand (`checkout <num>`).
    #[command(subcommand)]
    pub subcommand: Option<PrSubcommand>,
    /// Shorthand pull request number (`flm pr 42`).
    pub number: Option<u64>,
    /// GitHub repository (`owner/repo`).
    #[arg(long, default_value = "ferrislm/ferrislm")]
    pub repo: String,
    /// GitHub REST API base URL override (e.g. `http://127.0.0.1:9090` for local/mock server).
    #[arg(long)]
    pub api_base: Option<String>,
    /// Target directory where the PR worktree and `.flm/` context files are created.
    #[arg(long)]
    pub worktree_dir: Option<PathBuf>,
    /// Source Git/Jujutsu repository root from which the PR worktree is created (defaults to current directory).
    #[arg(long)]
    pub source_repo: Option<PathBuf>,
    /// Explicitly permit forwarding `GITHUB_TOKEN`/`GH_TOKEN` to a custom HTTPS `--api-base` host other than `api.github.com` (`B-12`).
    #[arg(long)]
    pub allow_custom_api_token: bool,
}

/// Subcommands for `flm pr`.
#[derive(Subcommand, Debug, Clone)]
pub enum PrSubcommand {
    /// Check out pull request `<number>`, fetch review comments and failing CI logs, and prepare session context.
    Checkout {
        /// Pull request number.
        number: u64,
        /// GitHub repository (`owner/repo`).
        #[arg(long, default_value = "ferrislm/ferrislm")]
        repo: String,
        /// GitHub REST API base URL override.
        #[arg(long)]
        api_base: Option<String>,
        /// Target directory where the PR worktree and `.flm/` context files are created.
        #[arg(long)]
        worktree_dir: Option<PathBuf>,
        /// Source Git/Jujutsu repository root from which the PR worktree is created.
        #[arg(long)]
        source_repo: Option<PathBuf>,
        /// Explicitly permit forwarding `GITHUB_TOKEN`/`GH_TOKEN` to a custom HTTPS `--api-base` host other than `api.github.com`.
        #[arg(long)]
        allow_custom_api_token: bool,
    },
}

/// Single review comment attached to a GitHub Pull Request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrReviewComment {
    /// Reviewer username.
    pub author: String,
    /// File path commented on (if inline diff review comment).
    pub path: Option<String>,
    /// Line number in the diff (if inline).
    pub line: Option<u32>,
    /// Review comment Markdown text.
    pub body: String,
}

/// Failing CI check run log summary attached to a Pull Request head commit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrCiFailureLog {
    /// Check run / workflow job name.
    pub check_name: String,
    /// Conclusion (`"failure"`, `"timed_out"`, etc.).
    pub conclusion: String,
    /// Extracted failure log summary.
    pub summary: String,
}

/// Receipt produced by `flm pr checkout <num>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrCheckoutReport {
    /// Pull request number.
    pub pr_number: u64,
    /// Repository (`owner/repo`).
    pub repo: String,
    /// Pull request title.
    pub title: String,
    /// Head branch ref name (e.g. `"fix/parser-crash"`).
    pub head_ref: String,
    /// Head commit SHA.
    pub head_sha: String,
    /// Base branch ref name (e.g. `"main"`).
    pub base_ref: String,
    /// Checked-out worktree directory path.
    pub worktree_path: PathBuf,
    /// Path to generated `.flm/pr_context_<num>.md` prompt file.
    pub context_markdown_path: PathBuf,
    /// Path to generated `.flm/pr_context_<num>.json` metadata file.
    pub context_json_path: PathBuf,
    /// Review comments collected from the PR.
    pub review_comments: Vec<PrReviewComment>,
    /// Failing CI check logs collected from the PR.
    pub failing_ci_checks: Vec<PrCiFailureLog>,
    /// Pre-populated agent session prompt block.
    pub pre_populated_prompt: String,
}

/// CLI arguments for `flm github`.
#[derive(Args, Debug, Clone)]
pub struct GithubCliArgs {
    /// Subcommand (`run`).
    #[command(subcommand)]
    pub subcommand: GithubSubcommand,
}

/// Subcommands for `flm github`.
#[derive(Subcommand, Debug, Clone)]
pub enum GithubSubcommand {
    /// Run the autonomous GitHub Actions handler when `/flm` is mentioned in an issue or PR comment.
    Run {
        /// Path to the GitHub Actions webhook event JSON payload (defaults to `GITHUB_EVENT_PATH`).
        #[arg(long)]
        event_path: Option<PathBuf>,
        /// GitHub event name override (`issue_comment`, `pull_request_review_comment`, `issues`).
        #[arg(long)]
        event_name: Option<String>,
        /// Repository (`owner/repo`).
        #[arg(long)]
        repo: Option<String>,
        /// GitHub REST API base URL override for posting comments back.
        #[arg(long)]
        api_base: Option<String>,
        /// Comment trigger prefix (`"/flm"` default).
        #[arg(long, default_value = DEFAULT_GITHUB_COMMENT_TRIGGER)]
        trigger: String,
        /// Workspace root directory for `ChatApp` execution (defaults to current directory).
        #[arg(long)]
        workdir: Option<PathBuf>,
        /// Explicitly permit forwarding `GITHUB_TOKEN`/`GH_TOKEN` to a custom HTTPS `--api-base` host other than `api.github.com`.
        #[arg(long)]
        allow_custom_api_token: bool,
    },
}

/// Receipt produced by `flm github run`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GithubActionRunReport {
    /// Whether a `/flm` directive was detected in the event payload.
    pub triggered: bool,
    /// Event kind (`"issue_comment"`, `"pull_request_review_comment"`, `"issues"`).
    pub event_name: String,
    /// Repository (`owner/repo`).
    pub repo: String,
    /// Issue or PR number.
    pub issue_or_pr_number: u64,
    /// Comment author login.
    pub actor: String,
    /// Extracted instruction after `/flm`.
    pub extracted_instruction: String,
    /// Synthesized agent response body posted or prepared for the issue/PR.
    pub agent_response_markdown: String,
    /// Whether the response comment was posted back to the REST API.
    pub posted_comment: bool,
}

fn escape_xml_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Format the pre-populated agent prompt Markdown for a checked-out Pull Request (`B-12`, `B-13`).
#[must_use]
pub fn build_pr_agent_prompt(
    pr_number: u64,
    repo: &str,
    title: &str,
    head_ref: &str,
    base_ref: &str,
    comments: &[PrReviewComment],
    ci_failures: &[PrCiFailureLog],
) -> String {
    let safe_repo = escape_xml_text(repo);
    let safe_head = escape_xml_text(head_ref);
    let safe_base = escape_xml_text(base_ref);
    let safe_title = escape_xml_text(title);

    let mut out = format!(
        "<github_pull_request repo=\"{safe_repo}\" number=\"{pr_number}\" head=\"{safe_head}\" base=\"{safe_base}\">\n# PR #{pr_number}: {safe_title}\n\n"
    );
    if !comments.is_empty() {
        out.push_str("## Review Comments\n");
        for c in comments {
            let safe_author = escape_xml_text(&c.author);
            let safe_body = escape_xml_text(&c.body);
            let loc = match (&c.path, c.line) {
                (Some(p), Some(l)) => format!(" ({}:{l})", escape_xml_text(p)),
                (Some(p), None) => format!(" ({})", escape_xml_text(p)),
                _ => String::new(),
            };
            if let Err(err) = std::fmt::Write::write_fmt(
                &mut out,
                format_args!("- **@{safe_author}**{loc}: {safe_body}\n"),
            ) {
                tracing::trace!(error = %err, "pr comment String fmt write");
            }
        }
        out.push('\n');
    }
    if !ci_failures.is_empty() {
        out.push_str("## Failing CI Checks\n");
        for f in ci_failures {
            let safe_name = escape_xml_text(&f.check_name);
            let safe_conc = escape_xml_text(&f.conclusion);
            let safe_sum = escape_xml_text(&f.summary);
            if let Err(err) = std::fmt::Write::write_fmt(
                &mut out,
                format_args!("- **{safe_name}** (`{safe_conc}`): {safe_sum}\n"),
            ) {
                tracing::trace!(error = %err, "pr ci String fmt write");
            }
        }
        out.push('\n');
    }
    out.push_str("</github_pull_request>");
    out
}

#[derive(Debug)]
struct PrRemoteMetadata {
    title: String,
    head_ref: String,
    head_sha: String,
    base_ref: String,
    review_comments: Vec<PrReviewComment>,
    failing_ci_checks: Vec<PrCiFailureLog>,
}

fn resolve_github_api_base(api_base: Option<&str>) -> Option<String> {
    match api_base {
        Some(b) => Some(b.to_owned()),
        None => match std::env::var("FLM_GITHUB_API_BASE") {
            Ok(v) if !v.trim().is_empty() => Some(v),
            Ok(empty) => {
                tracing::debug!(val = %empty, "FLM_GITHUB_API_BASE is empty");
                None
            }
            Err(err) => {
                tracing::debug!(error = %err, "FLM_GITHUB_API_BASE not set");
                None
            }
        },
    }
}

async fn fetch_pr_comments(
    trimmed: &str,
    repo: &str,
    number: u64,
    allow_custom_api_token: bool,
) -> Vec<PrReviewComment> {
    let mut review_comments = Vec::new();
    let comments_url = format!("{trimmed}/repos/{repo}/pulls/{number}/comments");
    match http_get_json(&comments_url, allow_custom_api_token).await {
        Ok(Value::Array(items)) => {
            for item in items {
                let author = item
                    .get("user")
                    .and_then(|u| u.get("login"))
                    .or_else(|| item.get("author"))
                    .and_then(Value::as_str)
                    .unwrap_or("reviewer")
                    .to_owned();
                let path = item.get("path").and_then(Value::as_str).map(str::to_owned);
                let line =
                    item.get("line")
                        .and_then(Value::as_u64)
                        .and_then(|n| match u32::try_from(n) {
                            Ok(v) => Some(v),
                            Err(err) => {
                                tracing::debug!(error = %err, val = n, "comment line exceeds u32");
                                None
                            }
                        });
                let body = item
                    .get("body")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                review_comments.push(PrReviewComment {
                    author,
                    path,
                    line,
                    body,
                });
            }
        }
        Ok(other) => {
            tracing::warn!(value = ?other, "unexpected non-array response for PR comments");
        }
        Err(err) => {
            tracing::warn!(error = %err, url = %comments_url, "failed fetching PR comments");
        }
    }
    review_comments
}

async fn fetch_pr_ci_checks(
    trimmed: &str,
    repo: &str,
    head_sha: &str,
    allow_custom_api_token: bool,
) -> Vec<PrCiFailureLog> {
    let mut failing_ci_checks = Vec::new();
    let checks_url = format!("{trimmed}/repos/{repo}/commits/{head_sha}/check-runs");
    match http_get_json(&checks_url, allow_custom_api_token).await {
        Ok(checks_val) => {
            let arr = checks_val
                .get("check_runs")
                .and_then(Value::as_array)
                .or_else(|| checks_val.as_array());
            if let Some(runs) = arr {
                for run in runs {
                    let conclusion = run
                        .get("conclusion")
                        .and_then(Value::as_str)
                        .unwrap_or("failure");
                    if conclusion != "success" && conclusion != "neutral" {
                        let check_name = run
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("ci-check")
                            .to_owned();
                        let summary = run
                            .get("output")
                            .and_then(|o| o.get("summary").or_else(|| o.get("title")))
                            .or_else(|| run.get("summary"))
                            .and_then(Value::as_str)
                            .unwrap_or("CI step failed")
                            .to_owned();
                        failing_ci_checks.push(PrCiFailureLog {
                            check_name,
                            conclusion: conclusion.to_owned(),
                            summary,
                        });
                    }
                }
            }
        }
        Err(err) => {
            tracing::warn!(error = %err, url = %checks_url, "failed fetching PR CI checks");
        }
    }
    failing_ci_checks
}

async fn fetch_pr_remote_metadata(
    base: &str,
    repo: &str,
    number: u64,
    allow_custom_api_token: bool,
) -> flm_common::Result<PrRemoteMetadata> {
    let trimmed = base.trim_end_matches('/');
    let pr_url = format!("{trimmed}/repos/{repo}/pulls/{number}");
    let pr_json = http_get_json(&pr_url, allow_custom_api_token)
        .await
        .map_err(|err| {
            flm_common::Error::Config(format!(
                "Failed fetching PR #{number} metadata from '{pr_url}': {err}"
            ))
        })?;

    let title = pr_json
        .get("title")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map_or_else(|| format!("PR #{number} in {repo}"), str::to_owned);
    let head_ref = pr_json
        .get("head")
        .and_then(|h| h.get("ref"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            flm_common::Error::Config(format!(
                "GitHub API response for PR #{number} in '{repo}' is missing `head.ref`"
            ))
        })?
        .to_owned();
    let head_sha = pr_json
        .get("head")
        .and_then(|h| h.get("sha"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            flm_common::Error::Config(format!(
                "GitHub API response for PR #{number} in '{repo}' is missing `head.sha`"
            ))
        })?
        .to_owned();
    let base_ref = pr_json
        .get("base")
        .and_then(|b| b.get("ref"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("main")
        .to_owned();

    let review_comments = fetch_pr_comments(trimmed, repo, number, allow_custom_api_token).await;
    let failing_ci_checks =
        fetch_pr_ci_checks(trimmed, repo, &head_sha, allow_custom_api_token).await;

    Ok(PrRemoteMetadata {
        title,
        head_ref,
        head_sha,
        base_ref,
        review_comments,
        failing_ci_checks,
    })
}

fn write_pr_context_files(
    flm_dir: &Path,
    number: u64,
    pre_populated_prompt: &str,
    report: &PrCheckoutReport,
) -> flm_common::Result<(PathBuf, PathBuf)> {
    let context_markdown_path = flm_dir.join(format!("pr_context_{number}.md"));
    let context_json_path = flm_dir.join(format!("pr_context_{number}.json"));
    std::fs::write(&context_markdown_path, pre_populated_prompt).map_err(|err| {
        flm_common::Error::Io(std::io::Error::new(
            err.kind(),
            format!(
                "failed writing PR markdown context '{}': {err}",
                context_markdown_path.display()
            ),
        ))
    })?;

    let report_json = serde_json::to_string_pretty(report)
        .map_err(|e| flm_common::Error::Config(format!("Failed serializing PR report: {e}")))?;
    std::fs::write(&context_json_path, report_json).map_err(|err| {
        flm_common::Error::Io(std::io::Error::new(
            err.kind(),
            format!(
                "failed writing PR JSON context '{}': {err}",
                context_json_path.display()
            ),
        ))
    })?;

    Ok((context_markdown_path, context_json_path))
}

fn validate_git_sha_or_ref(head_sha: &str, head_ref: &str, number: u64) -> flm_common::Result<()> {
    let sha_trimmed = head_sha.trim();
    if sha_trimmed.len() < 7
        || sha_trimmed.len() > 64
        || !sha_trimmed.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(flm_common::Error::Config(format!(
            "PR #{number} returned invalid non-hex head SHA '{head_sha}'"
        )));
    }
    let ref_trimmed = head_ref.trim();
    if ref_trimmed.is_empty()
        || ref_trimmed.starts_with('-')
        || ref_trimmed.contains("..")
        || ref_trimmed.contains('\0')
        || ref_trimmed.chars().any(char::is_control)
    {
        return Err(flm_common::Error::Config(format!(
            "PR #{number} returned unsafe git branch ref '{head_ref}'"
        )));
    }
    Ok(())
}

fn materialize_pr_worktree_from_repo(
    repo_root: &Path,
    worktree_target: &Path,
    number: u64,
    head_sha: &str,
) -> flm_common::Result<()> {
    use std::process::Command;

    let is_jj = repo_root.join(".jj").is_dir();
    let git_probe = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-parse", "--git-dir"])
        .output();
    let is_git = match git_probe {
        Ok(out) => out.status.success(),
        Err(err) => {
            tracing::debug!(error = %err, "git binary probe failed");
            false
        }
    };
    if !is_git && !is_jj {
        return Err(flm_common::Error::Config(format!(
            "Cannot check out PR #{number}: '{}' is not a Git or Jujutsu repository",
            repo_root.display()
        )));
    }

    if is_git {
        let verify_commit = Command::new("git")
            .arg("-C")
            .arg(repo_root)
            .args(["rev-parse", "--verify", &format!("{head_sha}^{{commit}}")])
            .output()
            .map_err(flm_common::Error::Io)?;
        if !verify_commit.status.success() {
            let fetch_refspec = format!("pull/{number}/head");
            let fetch_out = Command::new("git")
                .arg("-C")
                .arg(repo_root)
                .args(["fetch", "--quiet", "origin", &fetch_refspec])
                .output()
                .map_err(flm_common::Error::Io)?;
            if !fetch_out.status.success() {
                let stderr = String::from_utf8_lossy(&fetch_out.stderr);
                return Err(flm_common::Error::Config(format!(
                    "Failed fetching PR #{number} commit '{head_sha}' from origin in '{}': {}",
                    repo_root.display(),
                    stderr.trim()
                )));
            }
        }
        let wt_out = Command::new("git")
            .arg("-C")
            .arg(repo_root)
            .arg("worktree")
            .arg("add")
            .arg("--force")
            .arg("--detach")
            .arg(worktree_target)
            .arg(head_sha)
            .output()
            .map_err(flm_common::Error::Io)?;
        if !wt_out.status.success() {
            let stderr = String::from_utf8_lossy(&wt_out.stderr);
            return Err(flm_common::Error::Config(format!(
                "Failed creating git worktree at '{}' for PR #{number} ('{head_sha}'): {}",
                worktree_target.display(),
                stderr.trim()
            )));
        }
        return Ok(());
    }

    let jj_out = Command::new("jj")
        .arg("-R")
        .arg(repo_root)
        .arg("workspace")
        .arg("add")
        .arg("--revision")
        .arg(head_sha)
        .arg(worktree_target)
        .output()
        .map_err(flm_common::Error::Io)?;
    if !jj_out.status.success() {
        let stderr = String::from_utf8_lossy(&jj_out.stderr);
        return Err(flm_common::Error::Config(format!(
            "Failed creating jj workspace at '{}' for PR #{number} ('{head_sha}'): {}",
            worktree_target.display(),
            stderr.trim()
        )));
    }
    Ok(())
}

/// Execute `flm pr checkout <num>` (or `flm pr <num>`).
///
/// # Errors
/// Returns [`flm_common::Error`] if PR arguments are missing, repository/worktree checkout fails, or context files cannot be written.
pub async fn execute_pr_checkout(args: &PrCliArgs) -> flm_common::Result<PrCheckoutReport> {
    let (number, repo, api_base, worktree_dir, source_repo, allow_custom_tok) =
        match &args.subcommand {
            Some(PrSubcommand::Checkout {
                number,
                repo,
                api_base,
                worktree_dir,
                source_repo,
                allow_custom_api_token,
            }) => (
                *number,
                repo.clone(),
                api_base.clone(),
                worktree_dir.clone(),
                source_repo.clone().or_else(|| args.source_repo.clone()),
                *allow_custom_api_token || args.allow_custom_api_token,
            ),
            None => {
                let num = args.number.ok_or_else(|| {
                    flm_common::Error::Config(
                        "Usage: `flm pr checkout <number>` or `flm pr <number>`".to_owned(),
                    )
                })?;
                (
                    num,
                    args.repo.clone(),
                    args.api_base.clone(),
                    args.worktree_dir.clone(),
                    args.source_repo.clone(),
                    args.allow_custom_api_token,
                )
            }
        };

    let base = resolve_github_api_base(api_base.as_deref()).ok_or_else(|| {
        flm_common::Error::Config(
            "GitHub REST API base URL is not configured; pass `--api-base <url>` or set `FLM_GITHUB_API_BASE` (e.g. `https://api.github.com`)".to_owned(),
        )
    })?;
    let meta = fetch_pr_remote_metadata(&base, &repo, number, allow_custom_tok).await?;
    let (title, head_ref, head_sha, base_ref, review_comments, failing_ci_checks) = (
        meta.title,
        meta.head_ref,
        meta.head_sha,
        meta.base_ref,
        meta.review_comments,
        meta.failing_ci_checks,
    );
    validate_git_sha_or_ref(&head_sha, &head_ref, number)?;

    let repo_root = match source_repo {
        Some(p) => p,
        None => std::env::current_dir().map_err(flm_common::Error::Io)?,
    };
    let base_worktree = worktree_dir.unwrap_or_else(|| {
        std::env::temp_dir().join(format!("flm-pr-{number}-{}", head_ref.replace('/', "_")))
    });
    materialize_pr_worktree_from_repo(&repo_root, &base_worktree, number, &head_sha)?;

    let flm_dir = base_worktree.join(".flm");
    std::fs::create_dir_all(&flm_dir).map_err(|err| {
        flm_common::Error::Io(std::io::Error::new(
            err.kind(),
            format!(
                "failed creating PR context directory '{}': {err}",
                flm_dir.display()
            ),
        ))
    })?;

    let pre_populated_prompt = build_pr_agent_prompt(
        number,
        &repo,
        &title,
        &head_ref,
        &base_ref,
        &review_comments,
        &failing_ci_checks,
    );

    let dummy_md = flm_dir.join(format!("pr_context_{number}.md"));
    let dummy_json = flm_dir.join(format!("pr_context_{number}.json"));
    let mut report = PrCheckoutReport {
        pr_number: number,
        repo,
        title,
        head_ref,
        head_sha,
        base_ref,
        worktree_path: base_worktree,
        context_markdown_path: dummy_md,
        context_json_path: dummy_json,
        review_comments,
        failing_ci_checks,
        pre_populated_prompt: pre_populated_prompt.clone(),
    };

    let (context_markdown_path, context_json_path) =
        write_pr_context_files(&flm_dir, number, &pre_populated_prompt, &report)?;
    report.context_markdown_path = context_markdown_path;
    report.context_json_path = context_json_path;

    Ok(report)
}

/// Synchronous CLI wrapper for `flm pr`.
///
/// # Errors
/// Returns [`flm_common::Error`] on failure.
pub fn run_pr_cli(args: &PrCliArgs, json_output: bool) -> flm_common::Result<PrCheckoutReport> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(flm_common::Error::Io)?;
    let report = rt.block_on(execute_pr_checkout(args))?;
    if json_output {
        crate::out_json!(&report);
    } else {
        crate::out_println!(
            "Checked out PR #{} ({}) into {} ({} review comments, {} failing checks)",
            report.pr_number,
            report.title,
            report.worktree_path.display(),
            report.review_comments.len(),
            report.failing_ci_checks.len()
        );
    }
    Ok(report)
}

/// Extract the instruction following `/flm` (or custom trigger) in a GitHub comment body.
#[must_use]
pub fn extract_flm_github_directive(body: &str, trigger: &str) -> Option<String> {
    for line in body.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(trigger) {
            let instruction = rest.trim();
            return Some(if instruction.is_empty() {
                "review and assist with this thread".to_owned()
            } else {
                instruction.to_owned()
            });
        }
    }
    None
}

fn resolve_github_event_and_repo(
    payload: &Value,
    event_name_override: Option<&str>,
    repo_override: Option<&str>,
) -> (String, String) {
    let event_name = match event_name_override {
        Some(ev) => ev.to_owned(),
        None => match std::env::var("GITHUB_EVENT_NAME") {
            Ok(v) if !v.trim().is_empty() => v,
            Ok(empty) => {
                tracing::debug!(val = %empty, "GITHUB_EVENT_NAME is empty");
                "issue_comment".to_owned()
            }
            Err(err) => {
                tracing::debug!(error = %err, "GITHUB_EVENT_NAME not set");
                "issue_comment".to_owned()
            }
        },
    };

    let repo = match repo_override {
        Some(r) => r.to_owned(),
        None => payload
            .get("repository")
            .and_then(|r| r.get("full_name"))
            .and_then(Value::as_str)
            .map_or_else(
                || match std::env::var("GITHUB_REPOSITORY") {
                    Ok(v) if !v.trim().is_empty() => v,
                    Ok(empty) => {
                        tracing::debug!(val = %empty, "GITHUB_REPOSITORY is empty");
                        "ferrislm/ferrislm".to_owned()
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, "GITHUB_REPOSITORY not set");
                        "ferrislm/ferrislm".to_owned()
                    }
                },
                str::to_owned,
            ),
    };
    (event_name, repo)
}

fn load_github_event_payload(event_path: Option<&Path>) -> flm_common::Result<Value> {
    let resolved_path = if let Some(p) = event_path {
        p.to_path_buf()
    } else {
        let env_p = std::env::var("GITHUB_EVENT_PATH").map_err(|_| {
            flm_common::Error::Config(
                "Missing --event-path or GITHUB_EVENT_PATH environment variable".to_owned(),
            )
        })?;
        PathBuf::from(env_p)
    };
    let raw = std::fs::read_to_string(&resolved_path).map_err(|err| {
        flm_common::Error::Io(std::io::Error::new(
            err.kind(),
            format!(
                "failed reading GitHub event payload '{}': {err}",
                resolved_path.display()
            ),
        ))
    })?;
    serde_json::from_str(&raw).map_err(|e| {
        flm_common::Error::Config(format!(
            "Invalid GitHub event JSON at {}: {e}",
            resolved_path.display()
        ))
    })
}

/// Options controlling a [`execute_github_action_run_with_options`] invocation (`B-12`).
#[derive(Debug, Clone, Default)]
pub struct GithubActionRunOptions<'a> {
    /// Optional explicit path to the GitHub Actions webhook event JSON payload.
    pub event_path: Option<&'a Path>,
    /// Optional event name override (`"issue_comment"`, `"pull_request_review_comment"`, `"issues"`).
    pub event_name_override: Option<&'a str>,
    /// Optional repository override (`"owner/repo"`).
    pub repo_override: Option<&'a str>,
    /// Optional GitHub REST API base URL override.
    pub api_base_override: Option<&'a str>,
    /// Slash command trigger prefix (`"/flm"`).
    pub trigger: &'a str,
    /// Explicitly permit forwarding `GITHUB_TOKEN`/`GH_TOKEN` to a custom HTTPS host.
    pub allow_custom_api_token: bool,
    /// Optional workspace root directory override.
    pub workdir_override: Option<&'a Path>,
}

/// Execute `flm github run` from a GitHub Actions webhook event JSON payload (`B-12`).
///
/// # Errors
/// Returns [`flm_common::Error`] if the event payload cannot be read/parsed or `ChatApp` turn execution fails.
pub async fn execute_github_action_run(
    event_path: Option<&Path>,
    event_name_override: Option<&str>,
    repo_override: Option<&str>,
    api_base_override: Option<&str>,
    trigger: &str,
) -> flm_common::Result<GithubActionRunReport> {
    let opts = GithubActionRunOptions {
        event_path,
        event_name_override,
        repo_override,
        api_base_override,
        trigger,
        allow_custom_api_token: false,
        workdir_override: None,
    };
    Box::pin(execute_github_action_run_with_options(&opts, None)).await
}

/// Execute `flm github run` using a real [`flm_chat::ChatApp`] turn (failing loudly if unconfigured, `B-12`).
///
/// # Errors
/// Returns [`flm_common::Error`] if the event payload is invalid or no inference backend is configured.
pub async fn execute_github_action_run_with_options(
    opts: &GithubActionRunOptions<'_>,
    explicit_backend: Option<Arc<dyn flm_chat::InferenceBackend>>,
) -> flm_common::Result<GithubActionRunReport> {
    let payload = load_github_event_payload(opts.event_path)?;
    let (event_name, repo) =
        resolve_github_event_and_repo(&payload, opts.event_name_override, opts.repo_override);
    let api_base_override = opts.api_base_override;
    let trigger = opts.trigger;
    let allow_custom_api_token = opts.allow_custom_api_token;
    let workdir_override = opts.workdir_override;

    let issue_or_pr_number = payload
        .get("issue")
        .and_then(|i| i.get("number"))
        .or_else(|| payload.get("pull_request").and_then(|p| p.get("number")))
        .or_else(|| payload.get("number"))
        .and_then(Value::as_u64)
        .unwrap_or(1);

    let comment_body = payload
        .get("comment")
        .and_then(|c| c.get("body"))
        .or_else(|| payload.get("issue").and_then(|i| i.get("body")))
        .or_else(|| payload.get("pull_request").and_then(|p| p.get("body")))
        .and_then(Value::as_str)
        .unwrap_or("");

    let actor = payload
        .get("comment")
        .and_then(|c| c.get("user"))
        .and_then(|u| u.get("login"))
        .or_else(|| payload.get("sender").and_then(|s| s.get("login")))
        .and_then(Value::as_str)
        .unwrap_or("github-actions")
        .to_owned();

    let Some(extracted_instruction) = extract_flm_github_directive(comment_body, trigger) else {
        return Ok(GithubActionRunReport {
            triggered: false,
            event_name,
            repo,
            issue_or_pr_number,
            actor,
            extracted_instruction: String::new(),
            agent_response_markdown: String::new(),
            posted_comment: false,
        });
    };

    let workdir = match workdir_override {
        Some(w) => w.to_path_buf(),
        None => std::env::current_dir().map_err(flm_common::Error::Io)?,
    };
    if explicit_backend.is_none() {
        ensure_github_action_backend_configured(&workdir)?;
    }
    let safe_repo = escape_xml_text(&repo);
    let safe_actor = escape_xml_text(&actor);
    let safe_instr = escape_xml_text(&extracted_instruction);
    let turn_prompt = format!(
        "<github_action_event repo=\"{safe_repo}\" number=\"{issue_or_pr_number}\" actor=\"{safe_actor}\">\n{safe_instr}\n</github_action_event>"
    );
    let (agent_response_markdown, _chunks) =
        Box::pin(crate::cmd::mcp::runtime::execute_chat_app_turn_in_workdir(
            explicit_backend,
            ".",
            "build",
            &workdir,
            &turn_prompt,
        ))
        .await?;

    let resolved_api = resolve_github_api_base(api_base_override);
    let mut posted_comment = false;
    if let Some(base) = resolved_api {
        let trimmed = base.trim_end_matches('/');
        let post_url = format!("{trimmed}/repos/{repo}/issues/{issue_or_pr_number}/comments");
        let body_json = GithubIssueCommentRequest {
            body: &agent_response_markdown,
        };
        match http_post_json(&post_url, &body_json, allow_custom_api_token).await {
            Ok(_) => {
                posted_comment = true;
            }
            Err(err) => {
                tracing::warn!(error = %err, url = %post_url, "failed posting GitHub comment");
            }
        }
    }

    Ok(GithubActionRunReport {
        triggered: true,
        event_name,
        repo,
        issue_or_pr_number,
        actor,
        extracted_instruction,
        agent_response_markdown,
        posted_comment,
    })
}

const WORKSPACE_DOT_FLM_SUBDIR: &str = ".flm";
const WORKSPACE_AGENT_LOCAL_TOML: &str = "agent.local.toml";

fn ensure_github_action_backend_configured(workdir: &Path) -> flm_common::Result<()> {
    if workdir.join(crate::backend::FILE_CONFIG_JSON).is_file() {
        return Ok(());
    }
    let candidate_files = [
        workdir.join(flm_config::CONFIG_FILE_NAME),
        workdir
            .join(WORKSPACE_DOT_FLM_SUBDIR)
            .join(flm_config::CONFIG_FILE_NAME),
        workdir.join(WORKSPACE_AGENT_LOCAL_TOML),
        workdir
            .join(WORKSPACE_DOT_FLM_SUBDIR)
            .join(WORKSPACE_AGENT_LOCAL_TOML),
    ];
    let has_workspace_config = candidate_files.iter().any(|p| p.is_file());
    if !has_workspace_config {
        return Err(flm_common::Error::Config(format!(
            "flm github run requires an explicit workspace inference configuration (`{}` or `.flm/{}`) in '{}'",
            flm_config::CONFIG_FILE_NAME,
            flm_config::CONFIG_FILE_NAME,
            workdir.display()
        )));
    }
    let loaded = flm_config::ConfigLoader::new()
        .with_workdir(workdir)
        .load()
        .map_err(|err| flm_common::Error::Config(err.to_string()))?;
    let cfg = &loaded.config;
    let has_local_model = cfg.backends.local.enabled
        && (cfg.backends.local.model_path.is_some() || cfg.backends.local.default_model.is_some());
    let has_remote_backend =
        !cfg.backends.remote.is_empty() || !cfg.model_tiers.remote_models.is_empty();
    if !has_local_model && !has_remote_backend {
        return Err(flm_common::Error::Config(format!(
            "flm github run workspace configuration in '{}' does not configure a local model or remote inference backend",
            workdir.display()
        )));
    }
    Ok(())
}

#[derive(Debug, Serialize)]
struct GithubIssueCommentRequest<'a> {
    body: &'a str,
}

/// Synchronous CLI wrapper for `flm github`.
///
/// # Errors
/// Returns [`flm_common::Error`] on failure.
pub fn run_github_cli(
    args: &GithubCliArgs,
    json_output: bool,
) -> flm_common::Result<GithubActionRunReport> {
    let GithubSubcommand::Run {
        event_path,
        event_name,
        repo,
        api_base,
        trigger,
        workdir,
        allow_custom_api_token,
    } = &args.subcommand;

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(flm_common::Error::Io)?;
    let opts = GithubActionRunOptions {
        event_path: event_path.as_deref(),
        event_name_override: event_name.as_deref(),
        repo_override: repo.as_deref(),
        api_base_override: api_base.as_deref(),
        trigger,
        allow_custom_api_token: *allow_custom_api_token,
        workdir_override: workdir.as_deref(),
    };
    let report = rt.block_on(execute_github_action_run_with_options(&opts, None))?;

    if json_output {
        crate::out_json!(&report);
    } else {
        crate::out_println!(
            "GitHub Action run (triggered={}, repo={}#{}, instruction='{}', posted_comment={})",
            report.triggered,
            report.repo,
            report.issue_or_pr_number,
            report.extracted_instruction,
            report.posted_comment
        );
    }
    Ok(report)
}
