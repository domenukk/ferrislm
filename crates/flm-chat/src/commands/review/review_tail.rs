//! Submodule `review_tail` extracted from `review.rs` (`L113.B`).

pub(super) use super::*;

/// Applies replacement hunks from `findings` to an in-memory map of `file_path -> file_contents` (`L78.E.1`).
#[must_use]
pub fn apply_review_fixes_in_memory<S: ::std::hash::BuildHasher>(
    findings: &[ReviewFinding],
    workspace_files: &mut HashMap<String, String, S>,
) -> Vec<AppliedReviewFix> {
    let mut by_file: HashMap<&str, Vec<&ReviewFinding>> = HashMap::new();
    for f in findings {
        if f.suggested_replacement.is_some() && f.start_line >= 1 && f.end_line >= f.start_line {
            by_file.entry(f.file.as_str()).or_default().push(f);
        }
    }
    let mut applied = Vec::new();
    for (file, mut file_findings) in by_file {
        let Some(existing) = workspace_files.get_mut(file) else {
            continue;
        };
        // Sort descending by start_line so earlier replacements do not shift later line numbers.
        file_findings.sort_by_key(|b| std::cmp::Reverse(b.start_line));
        let mut lines: Vec<String> = existing.lines().map(str::to_owned).collect();
        let trailing_newline = existing.ends_with('\n');
        let mut last_start = usize::MAX;
        for finding in file_findings {
            if finding.end_line >= last_start || finding.end_line > lines.len() {
                continue;
            }
            let Some(ref replacement) = finding.suggested_replacement else {
                continue;
            };
            let start_idx = finding.start_line.saturating_sub(1);
            let end_idx = finding.end_line;
            let rep_lines: Vec<String> = replacement.lines().map(str::to_owned).collect();
            lines.splice(start_idx..end_idx, rep_lines);
            last_start = finding.start_line;
            applied.push(AppliedReviewFix {
                file: file.to_owned(),
                start_line: finding.start_line,
                end_line: finding.end_line,
                replacement: replacement.clone(),
            });
        }
        let mut rebuilt = lines.join("\n");
        if trailing_newline && !rebuilt.ends_with('\n') {
            rebuilt.push('\n');
        }
        *existing = rebuilt;
    }
    applied.reverse();
    applied
}
fn validate_review_workspace_path(
    rel_path: &str,
    workspace_root: &std::path::Path,
) -> Result<std::path::PathBuf, crate::error::ChatError> {
    let trimmed = rel_path.trim();
    let candidate = std::path::Path::new(trimmed);
    if trimmed.is_empty()
        || candidate.is_absolute()
        || candidate.components().any(|c| {
            matches!(
                c,
                std::path::Component::ParentDir
                    | std::path::Component::RootDir
                    | std::path::Component::Prefix(_)
            )
        })
    {
        return Err(crate::error::ChatError::InvalidArgument {
            reason: format!(
                "invalid review fix path '{rel_path}': path traversal ('..') and absolute paths are forbidden"
            ),
        });
    }
    let full_path = workspace_root.join(candidate);
    if let (Ok(canon_root), Ok(canon_target)) =
        (workspace_root.canonicalize(), full_path.canonicalize())
        && !canon_target.starts_with(&canon_root)
    {
        return Err(crate::error::ChatError::InvalidArgument {
            reason: format!(
                "invalid review fix path '{rel_path}': resolves outside workspace root"
            ),
        });
    }
    Ok(full_path)
}

/// Applies `suggested_replacement` hunks from `findings` directly to files under `workspace_root` (`L78.E.1`).
///
/// # Errors
/// Returns [`crate::error::ChatError`] if path validation fails or reading/writing a target file fails.
pub fn apply_review_fixes_to_disk(
    workspace_root: &std::path::Path,
    findings: &[ReviewFinding],
) -> Result<Vec<AppliedReviewFix>, crate::error::ChatError> {
    let mut mem_map = HashMap::new();
    for f in findings {
        if f.suggested_replacement.is_some() && !mem_map.contains_key(&f.file) {
            let full_path = validate_review_workspace_path(&f.file, workspace_root)?;
            let content =
                std::fs::read_to_string(&full_path).map_err(|e| crate::error::ChatError::Io {
                    details: format!(
                        "failed to read '{}' for review --fix: {e}",
                        full_path.display()
                    ),
                })?;
            mem_map.insert(f.file.clone(), content);
        }
    }
    let applied = apply_review_fixes_in_memory(findings, &mut mem_map);
    for fix in &applied {
        if let Some(updated_content) = mem_map.get(&fix.file) {
            let full_path = validate_review_workspace_path(&fix.file, workspace_root)?;
            std::fs::write(&full_path, updated_content).map_err(|e| {
                crate::error::ChatError::Io {
                    details: format!(
                        "failed to write '{}' during review --fix: {e}",
                        full_path.display()
                    ),
                }
            })?;
        }
    }
    Ok(applied)
}
/// Executes the two-tier `/review [scope] [--fix] [--ultra]` pipeline (`L78.E.1`):
/// 1. Static hygiene check via [`analyze_review_diff`].
/// 2. Structured LLM critique rendered via `prompts/tasks/review_feedback.tmpl.md` combined with
///    line-anchored diff analysis.
/// 3. Optional `--fix` auto-remediation over `workspace_files`.
#[must_use]
pub fn run_model_driven_review<S: ::std::hash::BuildHasher>(
    args: &ReviewCommandArgs,
    diff_str: &str,
    llm_critique_json: Option<&str>,
    workspace_files: &mut HashMap<String, String, S>,
) -> ModelDrivenReviewReport {
    let static_hygiene_summary = analyze_review_diff(diff_str, 1);
    let prompt_rendered = flm_agent::tool_prompts::render_review_feedback_prompt(
        diff_str,
        flm_agent::tool_prompts::ReviewVerdict::RequestChanges,
    );
    let mut findings: Vec<ReviewFinding> = Vec::new();
    if let Some(raw_json) = llm_critique_json
        && let Ok(parsed) = serde_json::from_str::<Vec<ReviewFinding>>(raw_json)
    {
        findings.extend(parsed);
    }
    for (file, line_no, added_line) in extract_added_diff_lines(diff_str) {
        let already_covered = findings
            .iter()
            .any(|f| f.file == file && f.start_line <= line_no && line_no <= f.end_line);
        if already_covered {
            continue;
        }
        if added_line.contains(".unwrap()") {
            let suggested = Some(added_line.replace(".unwrap()", "?"));
            findings.push(ReviewFinding {
                file,
                start_line: line_no,
                end_line: line_no,
                severity: FindingSeverity::High,
                category: ReviewCategory::EdgeCase,
                message: "Avoid `.unwrap()` in production code; propagate errors with `?`."
                    .to_owned(),
                suggested_replacement: suggested,
            });
        } else if added_line.contains(concat!("#[al", "low(")) {
            findings.push(ReviewFinding {
                file,
                start_line: line_no,
                end_line: line_no,
                severity: FindingSeverity::Medium,
                category: ReviewCategory::TypeHygiene,
                message: concat!(
                    "Replace `#[al",
                    "low(...)]` with item-scoped `#[ex",
                    "pect(..., reason = \"...\")]`."
                )
                .to_owned(),
                suggested_replacement: None,
            });
        }
    }
    let applied_fixes = if args.fix {
        apply_review_fixes_in_memory(&findings, workspace_files)
    } else {
        Vec::new()
    };
    ModelDrivenReviewReport {
        scope: args.scope.clone(),
        fix_requested: args.fix,
        ultra_mode: args.ultra,
        static_hygiene_summary,
        prompt_rendered,
        findings,
        applied_fixes,
    }
}
/// Executes `/security-review [base_ref]` (`L78.E.1`) over `diff_str`.
///
/// Audits via `prompts/commands/security_review.tmpl.md` for `unsafe` invariants,
/// command/SQL/template/prompt injection, path traversal, integer overflow, and credential exposure.
#[must_use]
pub fn run_security_review(
    base_ref: Option<&str>,
    diff_str: &str,
    llm_security_json: Option<&str>,
) -> SecurityReviewReport {
    let resolved_base = base_ref
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with('-'))
        .unwrap_or(DEFAULT_SECURITY_REVIEW_BASE_REF)
        .to_owned();
    let prompt_rendered =
        flm_agent::tool_prompts::render_command_security_review_prompt(&resolved_base, diff_str);
    let mut findings: Vec<SecurityFinding> = Vec::new();
    if let Some(raw_json) = llm_security_json
        && let Ok(parsed) = serde_json::from_str::<Vec<SecurityFinding>>(raw_json)
    {
        findings.extend(parsed);
    }
    for (file, line_no, added_line) in extract_added_diff_lines(diff_str) {
        let already_covered = findings
            .iter()
            .any(|f| f.file == file && f.start_line <= line_no && line_no <= f.end_line);
        if already_covered {
            continue;
        }
        if added_line.contains("unsafe ") || added_line.contains("unsafe{") {
            findings.push(SecurityFinding {
                file,
                start_line: line_no,
                end_line: line_no,
                severity: FindingSeverity::Critical,
                vulnerability_class: SecurityVulnerabilityClass::UnsafeInvariant,
                description:
                    "Added `unsafe` block requires explicit safety invariant verification."
                        .to_owned(),
                remediation: Some(
                    "Eliminate `unsafe` or document and prove pointer/aliasing invariants."
                        .to_owned(),
                ),
            });
        } else if (added_line.contains("Command::new(\"sh\")")
            || added_line.contains("Command::new(\"bash\")"))
            && added_line.contains("format!(")
        {
            findings.push(SecurityFinding {
                file,
                start_line: line_no,
                end_line: line_no,
                severity: FindingSeverity::Critical,
                vulnerability_class: SecurityVulnerabilityClass::CommandInjection,
                description: "Formatted string passed to shell execution risks command injection."
                    .to_owned(),
                remediation: Some(
                    "Pass arguments as separate `.arg(...)` elements without invoking `sh -c`."
                        .to_owned(),
                ),
            });
        } else if added_line.contains("../") {
            findings.push(SecurityFinding {
                file,
                start_line: line_no,
                end_line: line_no,
                severity: FindingSeverity::High,
                vulnerability_class: SecurityVulnerabilityClass::PathTraversal,
                description:
                    "Parent-directory traversal segment `../` detected in path construction."
                        .to_owned(),
                remediation: Some(
                    "Canonicalize and validate path containment within WorkspaceRoot.".to_owned(),
                ),
            });
        } else if added_line.contains("AKIA")
            || added_line.contains("BEGIN PRIVATE KEY")
            || added_line.contains("api_key = \"sk-")
        {
            findings.push(SecurityFinding {
                file,
                start_line: line_no,
                end_line: line_no,
                severity: FindingSeverity::Critical,
                vulnerability_class: SecurityVulnerabilityClass::CredentialExposure,
                description: "Hardcoded credential or secret key material detected in diff."
                    .to_owned(),
                remediation: Some(
                    "Load secret via `SecretRef` or platform keystore instead of literal string."
                        .to_owned(),
                ),
            });
        }
    }
    SecurityReviewReport {
        base_ref: resolved_base,
        prompt_rendered,
        findings,
    }
}

impl crate::app::ChatApp {
    /// Executes `/review [scope] [--fix]` on a diff and optionally applies patches to `workspace_root` (`L78.E.1`).
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if `--fix` is enabled and patching `workspace_root` fails.
    pub fn execute_review_command(
        &self,
        args: &ReviewCommandArgs,
        diff_text: &str,
        workspace_root: Option<&std::path::Path>,
    ) -> Result<ModelDrivenReviewReport, crate::error::ChatError> {
        match &args.scope {
            ReviewScope::Branch(b) if b.trim().starts_with('-') => {
                return Err(crate::error::ChatError::InvalidArgument {
                    reason: format!(
                        "invalid /review branch ref '{b}': leading '-' git flags are forbidden"
                    ),
                });
            }
            ReviewScope::Commit(c) if c.trim().starts_with('-') => {
                return Err(crate::error::ChatError::InvalidArgument {
                    reason: format!(
                        "invalid /review commit sha '{c}': leading '-' git flags are forbidden"
                    ),
                });
            }
            _ => {}
        }
        let mut dummy = HashMap::new();
        let mut report = run_model_driven_review(args, diff_text, None, &mut dummy);
        if args.fix
            && let Some(root) = workspace_root
        {
            report.applied_fixes = apply_review_fixes_to_disk(root, &report.findings)?;
        }
        Ok(report)
    }
    /// Executes `/security-review [base_ref]` against `diff_text` (`L78.E.1`).
    #[must_use]
    pub fn execute_security_review_command(
        &self,
        base_ref: Option<&str>,
        diff_text: &str,
    ) -> SecurityReviewReport {
        run_security_review(base_ref, diff_text, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_analyze_review_diff() {
        let diff = format!(
            "diff --git a/foo.rs b/foo.rs
--- a/foo.rs
+++ b/foo.rs
@@ -10,3 +10,4 @@
 fn hello() {{
+    todo!{};
+    println!(\"added\");
 }}
",
            "()"
        );
        let res = analyze_review_diff(&diff, 5);
        assert!(res.contains("foo.rs: +2 / -0 (1 hunks)"));
        assert!(res.contains(&format!("foo.rs:11: found `todo!{}`", "(")));
    }
}
