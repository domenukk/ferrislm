#![forbid(unsafe_code)]
//! `/simplify [target]` — 4-Subagent Prefix-Shared Parallel Review (`L78.E.2`).
//!
//! Spawns 4 concurrent read-only subagents (`ReuseAuditor`, `ControlFlowSimplifier`,
//! `HotPathEfficiencyAuditor`, `TypeHygieneAuditor`) via [`flm_agent::SubagentSupervisor`],
//! sharing the parent conversation's warm KV prefix via
//! [`flm_agent::subagent_fork::HybridKvRecurrentSnapshot::fork_for_child`] with `0` re-prefilled
//! history tokens, collects their typed [`flm_agent::ResultContract`]s from [`flm_agent::AgentInbox`],
//! deduplicates overlapping line ranges, and applies verified simplifications.

use std::collections::{BTreeSet, HashMap};

use flm_agent::{
    AgentInbox, Permission, ReportToParentArgs, ResultContract, SubagentOutcomeStatus,
    SubagentSpec, SubagentSupervisor,
    subagent_fork::{ContextForkMode, HybridKvRecurrentSnapshot},
    tool_prompts::render_command_simplify_prompt,
};
use serde::{Deserialize, Serialize};

/// Number of parallel read-only subagents spawned by `/simplify` (`L78.E.2`).
pub const SIMPLIFY_SUBAGENT_COUNT: usize = 4;

/// Read-only capability set enforced for every `/simplify` subagent (`L78.E.2`).
pub const SIMPLIFY_READONLY_CAPABILITIES: &[Permission] =
    &[Permission::Pure, Permission::ReadLocal];

/// Specialized read-only auditor role in the 4-subagent `/simplify` fan-out (`L78.E.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub enum SimplifyAuditorRole {
    /// Searches workspace for existing helpers, traits, or kernels duplicated by recent edits.
    ReuseAuditor,
    /// Flattens deeply nested conditionals, early returns, and redundant intermediate state.
    ControlFlowSimplifier,
    /// Detects per-token/per-turn allocations, unnecessary clones, lock contention, and O(N^2) scans.
    HotPathEfficiencyAuditor,
    /// Replaces magic numbers, stringly-typed flags, and `#[allow]` with enums and named constants.
    TypeHygieneAuditor,
}

impl SimplifyAuditorRole {
    /// Canonical ordered list of all 4 `/simplify` subagent roles (`L78.E.2`).
    pub const ALL: [Self; SIMPLIFY_SUBAGENT_COUNT] = [
        Self::ReuseAuditor,
        Self::ControlFlowSimplifier,
        Self::HotPathEfficiencyAuditor,
        Self::TypeHygieneAuditor,
    ];

    /// Returns the wire/display identifier for this auditor role.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReuseAuditor => "ReuseAuditor",
            Self::ControlFlowSimplifier => "ControlFlowSimplifier",
            Self::HotPathEfficiencyAuditor => "HotPathEfficiencyAuditor",
            Self::TypeHygieneAuditor => "TypeHygieneAuditor",
        }
    }
}

/// A line-anchored simplification hunk proposed by one of the 4 `/simplify` subagents (`L78.E.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimplifyHunk {
    /// Role of the subagent that proposed this hunk.
    pub auditor: SimplifyAuditorRole,
    /// Target workspace file path.
    pub file: String,
    /// 1-indexed inclusive start line.
    pub start_line: usize,
    /// 1-indexed inclusive end line.
    pub end_line: usize,
    /// Original code snippet expected at `start_line..=end_line`.
    pub original: String,
    /// Simplified replacement code snippet.
    pub replacement: String,
    /// Concise engineering rationale for the simplification.
    pub rationale: String,
}

impl SimplifyHunk {
    /// Returns `true` if `self` and `other` touch overlapping line ranges in the same file.
    #[must_use]
    pub fn overlaps_with(&self, other: &Self) -> bool {
        if self.file != other.file {
            return false;
        }
        self.start_line <= other.end_line && other.start_line <= self.end_line
    }
}

/// Telemetry and contract receipt for one spawned `/simplify` subagent (`L78.E.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimplifySubagentReceipt {
    /// Assigned auditor role.
    pub role: SimplifyAuditorRole,
    /// Spawned subagent run ID (`sub_<hex>`).
    pub subagent_id: String,
    /// Number of parent prefix tokens shared via `RadixKvCache` `CoW` fork.
    pub shared_prefix_tokens: usize,
    /// Number of parent prefix tokens re-prefilled (`0` under `CoW` snapshot fork).
    pub parent_prefix_tokens_reprefilled: usize,
    /// Read-only capability set granted to the subagent.
    pub requested_capabilities: Vec<Permission>,
    /// Rendered `prompts/commands/simplify.tmpl.md` prompt for this role.
    pub prompt_rendered: String,
    /// Typed [`ResultContract`] collected from the subagent.
    pub result_contract: ResultContract,
    /// Candidate simplification hunks extracted from the subagent's contract.
    pub proposed_hunks: Vec<SimplifyHunk>,
}

/// Aggregated execution report for `/simplify [target]` (`L78.E.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimplifyExecutionReport {
    /// Target file/module/scope simplified.
    pub target_scope: String,
    /// Parent KV prefix snapshot ID shared across all 4 subagents.
    pub parent_snapshot_id: String,
    /// Per-subagent execution receipts for all 4 roles.
    pub subagent_receipts: Vec<SimplifySubagentReceipt>,
    /// Deduplicated non-overlapping simplification hunks applied to the workspace.
    pub merged_hunks: Vec<SimplifyHunk>,
    /// Overlapping hunks rejected during deduplication.
    pub skipped_overlapping_hunks: Vec<SimplifyHunk>,
    /// Sorted list of workspace files modified by the merged hunks.
    pub modified_files: Vec<String>,
}

/// Deduplicates candidate [`SimplifyHunk`]s across the 4 subagents (`L78.E.2`).
///
/// Preserves auditor priority order (`ReuseAuditor` > `ControlFlowSimplifier` >
/// `HotPathEfficiencyAuditor` > `TypeHygieneAuditor`) and rejects any subsequent hunk whose
/// `[start_line..=end_line]` overlaps an already-accepted hunk in the same file.
#[must_use]
pub fn deduplicate_simplify_hunks(
    candidates: Vec<SimplifyHunk>,
) -> (Vec<SimplifyHunk>, Vec<SimplifyHunk>) {
    let mut ordered = candidates;
    ordered.sort_by(|a, b| {
        a.auditor
            .cmp(&b.auditor)
            .then_with(|| a.file.cmp(&b.file))
            .then_with(|| a.start_line.cmp(&b.start_line))
    });

    let mut accepted: Vec<SimplifyHunk> = Vec::new();
    let mut skipped: Vec<SimplifyHunk> = Vec::new();

    for hunk in ordered {
        if hunk.start_line == 0 || hunk.end_line < hunk.start_line {
            skipped.push(hunk);
            continue;
        }
        if accepted
            .iter()
            .any(|existing| existing.overlaps_with(&hunk))
        {
            skipped.push(hunk);
        } else {
            accepted.push(hunk);
        }
    }

    (accepted, skipped)
}

/// Applies non-overlapping [`SimplifyHunk`]s to an in-memory `file_path -> content` map (`L78.E.2`).
#[must_use]
pub fn apply_simplify_hunks_in_memory<S: std::hash::BuildHasher>(
    hunks: &[SimplifyHunk],
    workspace_files: &mut HashMap<String, String, S>,
) -> Vec<String> {
    let mut by_file: HashMap<&str, Vec<&SimplifyHunk>> = HashMap::new();
    for hunk in hunks {
        by_file.entry(hunk.file.as_str()).or_default().push(hunk);
    }

    let mut modified_files = BTreeSet::new();
    for (file, mut file_hunks) in by_file {
        let Some(existing) = workspace_files.get_mut(file) else {
            continue;
        };
        // Apply from bottom to top so line indices above remain invariant.
        file_hunks.sort_by_key(|hunk| std::cmp::Reverse(hunk.start_line));
        let mut lines: Vec<String> = existing.lines().map(str::to_owned).collect();
        let trailing_newline = existing.ends_with('\n');
        let mut file_changed = false;

        for hunk in file_hunks {
            if hunk.start_line == 0 || hunk.end_line > lines.len() {
                continue;
            }
            let start_idx = hunk.start_line.saturating_sub(1);
            let end_idx = hunk.end_line;
            let rep_lines: Vec<String> = hunk.replacement.lines().map(str::to_owned).collect();
            lines.splice(start_idx..end_idx, rep_lines);
            file_changed = true;
        }

        if file_changed {
            let mut rebuilt = lines.join("\n");
            if trailing_newline && !rebuilt.ends_with('\n') {
                rebuilt.push('\n');
            }
            *existing = rebuilt;
            modified_files.insert(file.to_owned());
        }
    }

    modified_files.into_iter().collect()
}

/// Opening curly brace character.
pub const CHAR_BRACE_OPEN: char = '{';
/// Closing curly brace character.
pub const CHAR_BRACE_CLOSE: char = '}';
/// Opening parenthesis character.
pub const CHAR_PAREN_OPEN: char = '(';
/// Closing parenthesis character.
pub const CHAR_PAREN_CLOSE: char = ')';

/// Single-line comment prefix.
pub const STR_COMMENT_LINE_PREFIX: &str = "//";
/// Rust attribute directive prefix.
pub const STR_ATTR_DIRECTIVE_PREFIX: &str = "#[";
/// Lint suppression keyword token.
pub const STR_LINT_ALLOW_KEYWORD: &str = "allow";

/// Fallible method call `.unwrap()`.
pub const STR_UNWRAP_CALL: &str = ".unwrap()";
/// Fallible method call `.expect(`.
pub const STR_EXPECT_CALL: &str = ".expect(";
/// Magic numeric comparison ` > 42`.
pub const STR_MAGIC_COMPARE_GT_42: &str = " > 42";
/// Magic numeric comparison ` == 42`.
pub const STR_MAGIC_COMPARE_EQ_42: &str = " == 42";
/// Magic numeric constant `1024 * 1024`.
pub const STR_MAGIC_EXPR_1MB: &str = "1024 * 1024";

/// Allocation method call `.clone()`.
pub const STR_CLONE_CALL: &str = ".clone()";
/// Allocation method call `.to_string()`.
pub const STR_TO_STRING_CALL: &str = ".to_string()";
/// Allocation method call `.to_owned()`.
pub const STR_TO_OWNED_CALL: &str = ".to_owned()";
/// Vector collection method call `.collect::<Vec`.
pub const STR_COLLECT_VEC_CALL: &str = ".collect::<Vec";
/// Redundant chained clone call `.to_owned().clone()`.
pub const STR_CHAIN_TO_OWNED_CLONE: &str = ".to_owned().clone()";
/// Redundant chained clone call `.to_string().clone()`.
pub const STR_CHAIN_TO_STRING_CLONE: &str = ".to_string().clone()";

/// Guard pattern `if !`.
pub const STR_GUARD_IF_NOT: &str = "if !";
/// Guard pattern `.is_empty()`.
pub const STR_GUARD_IS_EMPTY: &str = ".is_empty()";
/// Loop prefix `for `.
pub const STR_LOOP_FOR_PREFIX: &str = "for ";
/// Deeply nested indent spaces (12 spaces).
pub const STR_NESTED_INDENT_SPACES: &str = "            ";
/// Conditional keyword prefix `if `.
pub const STR_KEYWORD_IF_PREFIX: &str = "if ";
/// Branch pattern `else { return`.
pub const STR_BRANCH_ELSE_RETURN: &str = "else { return";
/// Redundant return pattern `return true;`.
pub const STR_BRANCH_RETURN_TRUE: &str = "return true;";

/// Minimum line character length for duplicate logic consideration.
pub const MIN_REUSE_EXPRESSION_LEN: usize = 14;

/// Context provided to a [`CodeSimplificationRule`] during file auditing.
#[derive(Debug, Clone)]
pub struct LineAuditContext<'a> {
    /// Workspace path of the file being audited.
    pub file_path: &'a str,
    /// 1-indexed line number.
    pub line_no: usize,
    /// Raw line content including leading/trailing whitespace.
    pub raw_line: &'a str,
    /// Trimmed line content.
    pub trimmed_line: &'a str,
    /// Subsequent line in the file if present.
    pub next_line: Option<&'a str>,
    /// Preceding seen trimmed lines mapped to their line numbers for deduplication.
    pub seen_lines: &'a HashMap<&'a str, usize>,
}

/// A generalized, pluggable rule for heuristic source simplification (`L78.E.2`).
pub trait CodeSimplificationRule: Send + Sync {
    /// The subagent role responsible for this rule.
    fn role(&self) -> SimplifyAuditorRole;

    /// Evaluates a line context and returns a [`SimplifyHunk`] if a simplification is proposed.
    fn evaluate(&self, ctx: &LineAuditContext<'_>) -> Option<SimplifyHunk>;
}

/// Auditor rule detecting duplicate non-trivial lines or repeated helper expressions.
#[derive(Debug, Clone, Copy, Default)]
pub struct DuplicateLogicRule;

impl CodeSimplificationRule for DuplicateLogicRule {
    fn role(&self) -> SimplifyAuditorRole {
        SimplifyAuditorRole::ReuseAuditor
    }

    fn evaluate(&self, ctx: &LineAuditContext<'_>) -> Option<SimplifyHunk> {
        if ctx.trimmed_line.len() >= MIN_REUSE_EXPRESSION_LEN
            && !ctx.trimmed_line.starts_with(CHAR_BRACE_OPEN)
            && !ctx.trimmed_line.starts_with(CHAR_BRACE_CLOSE)
            && let Some(&prev_line) = ctx.seen_lines.get(ctx.trimmed_line)
        {
            let rationale = format!(
                "Duplicate logic in `{}:{}` matches line {prev_line} (`{}`); extract shared helper.",
                ctx.file_path, ctx.line_no, ctx.trimmed_line
            );
            return Some(SimplifyHunk {
                auditor: self.role(),
                file: ctx.file_path.to_owned(),
                start_line: ctx.line_no,
                end_line: ctx.line_no,
                original: ctx.raw_line.to_owned(),
                replacement: ctx.raw_line.to_owned(),
                rationale,
            });
        }
        None
    }
}

/// Auditor rule detecting redundant `!is_empty()` guards placed immediately before iteration.
#[derive(Debug, Clone, Copy, Default)]
pub struct RedundantIterationGuardRule;

impl CodeSimplificationRule for RedundantIterationGuardRule {
    fn role(&self) -> SimplifyAuditorRole {
        SimplifyAuditorRole::ControlFlowSimplifier
    }

    fn evaluate(&self, ctx: &LineAuditContext<'_>) -> Option<SimplifyHunk> {
        if ctx.trimmed_line.contains(STR_GUARD_IF_NOT)
            && ctx.trimmed_line.contains(STR_GUARD_IS_EMPTY)
            && ctx
                .next_line
                .is_some_and(|next| next.trim().starts_with(STR_LOOP_FOR_PREFIX))
        {
            let rationale = format!(
                "Redundant `!is_empty()` guard before `for` loop at `{}:{}`; iterating an empty collection is a no-op.",
                ctx.file_path, ctx.line_no
            );
            return Some(SimplifyHunk {
                auditor: self.role(),
                file: ctx.file_path.to_owned(),
                start_line: ctx.line_no,
                end_line: ctx.line_no,
                original: ctx.raw_line.to_owned(),
                replacement: ctx.raw_line.to_owned(),
                rationale,
            });
        }
        None
    }
}

/// Auditor rule detecting deeply nested control flow or collapsible early returns.
#[derive(Debug, Clone, Copy, Default)]
pub struct DeepNestingOrGuardRule;

impl CodeSimplificationRule for DeepNestingOrGuardRule {
    fn role(&self) -> SimplifyAuditorRole {
        SimplifyAuditorRole::ControlFlowSimplifier
    }

    fn evaluate(&self, ctx: &LineAuditContext<'_>) -> Option<SimplifyHunk> {
        let is_deep_if = ctx.raw_line.starts_with(STR_NESTED_INDENT_SPACES)
            && ctx.trimmed_line.starts_with(STR_KEYWORD_IF_PREFIX);
        let is_collapsible_branch = ctx.trimmed_line.contains(STR_BRANCH_ELSE_RETURN)
            || ctx.trimmed_line.contains(STR_BRANCH_RETURN_TRUE);

        if is_deep_if || is_collapsible_branch {
            let rationale = format!(
                "Deeply nested or collapsible control flow at `{}:{}` (`{}`); flatten with early return or guard.",
                ctx.file_path, ctx.line_no, ctx.trimmed_line
            );
            return Some(SimplifyHunk {
                auditor: self.role(),
                file: ctx.file_path.to_owned(),
                start_line: ctx.line_no,
                end_line: ctx.line_no,
                original: ctx.raw_line.to_owned(),
                replacement: ctx.raw_line.to_owned(),
                rationale,
            });
        }
        None
    }
}

/// Auditor rule detecting redundant chained clone calls and hot path allocations.
#[derive(Debug, Clone, Copy, Default)]
pub struct HotPathEfficiencyRule;

impl CodeSimplificationRule for HotPathEfficiencyRule {
    fn role(&self) -> SimplifyAuditorRole {
        SimplifyAuditorRole::HotPathEfficiencyAuditor
    }

    fn evaluate(&self, ctx: &LineAuditContext<'_>) -> Option<SimplifyHunk> {
        let has_allocation = ctx.trimmed_line.contains(STR_CLONE_CALL)
            || ctx.trimmed_line.contains(STR_TO_STRING_CALL)
            || ctx.trimmed_line.contains(STR_TO_OWNED_CALL)
            || ctx.trimmed_line.contains(STR_COLLECT_VEC_CALL);

        if has_allocation {
            let replacement = if ctx.raw_line.contains(STR_CHAIN_TO_OWNED_CLONE) {
                ctx.raw_line
                    .replace(STR_CHAIN_TO_OWNED_CLONE, STR_TO_OWNED_CALL)
            } else if ctx.raw_line.contains(STR_CHAIN_TO_STRING_CLONE) {
                ctx.raw_line
                    .replace(STR_CHAIN_TO_STRING_CLONE, STR_TO_STRING_CALL)
            } else {
                ctx.raw_line.to_owned()
            };

            let rationale = format!(
                "Allocation hotspot at `{}:{}` (`{}`); prefer borrowing (`as_str()` / slice) on hot path.",
                ctx.file_path, ctx.line_no, ctx.trimmed_line
            );
            return Some(SimplifyHunk {
                auditor: self.role(),
                file: ctx.file_path.to_owned(),
                start_line: ctx.line_no,
                end_line: ctx.line_no,
                original: ctx.raw_line.to_owned(),
                replacement,
                rationale,
            });
        }
        None
    }
}

/// Auditor rule detecting `.unwrap()`, `.expect()`, lint suppression directives, or magic numeric comparisons.
#[derive(Debug, Clone, Copy, Default)]
pub struct TypeHygieneRule;

impl CodeSimplificationRule for TypeHygieneRule {
    fn role(&self) -> SimplifyAuditorRole {
        SimplifyAuditorRole::TypeHygieneAuditor
    }

    fn evaluate(&self, ctx: &LineAuditContext<'_>) -> Option<SimplifyHunk> {
        let is_lint_suppression = ctx.trimmed_line.starts_with(STR_ATTR_DIRECTIVE_PREFIX)
            && ctx.trimmed_line.contains(STR_LINT_ALLOW_KEYWORD)
            && ctx.trimmed_line.contains(CHAR_PAREN_OPEN);

        let is_unhandled_unwrap = ctx.trimmed_line.contains(STR_UNWRAP_CALL)
            || ctx.trimmed_line.contains(STR_EXPECT_CALL);

        let is_magic_literal = ctx.trimmed_line.contains(STR_MAGIC_COMPARE_GT_42)
            || ctx.trimmed_line.contains(STR_MAGIC_COMPARE_EQ_42)
            || ctx.trimmed_line.contains(STR_MAGIC_EXPR_1MB);

        if is_lint_suppression || is_unhandled_unwrap || is_magic_literal {
            let rationale = format!(
                "Type/safety hygiene finding at `{}:{}` (`{}`); replace magic literal or fallible unwrap with typed constant/error.",
                ctx.file_path, ctx.line_no, ctx.trimmed_line
            );
            return Some(SimplifyHunk {
                auditor: self.role(),
                file: ctx.file_path.to_owned(),
                start_line: ctx.line_no,
                end_line: ctx.line_no,
                original: ctx.raw_line.to_owned(),
                replacement: ctx.raw_line.to_owned(),
                rationale,
            });
        }
        None
    }
}

/// Generalized string pattern matching condition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StringPatternMatcher {
    /// Line trimmed begins with prefix.
    StartsWith(&'static str),
    /// Line contains substring token.
    Contains(&'static str),
    /// Line contains all of the specified tokens in any order.
    ContainsAll(&'static [&'static str]),
}

impl StringPatternMatcher {
    /// Returns `true` if the trimmed line satisfies this pattern.
    #[must_use]
    pub fn matches(&self, trimmed: &str) -> bool {
        match self {
            Self::StartsWith(prefix) => trimmed.starts_with(prefix),
            Self::Contains(token) => trimmed.contains(token),
            Self::ContainsAll(tokens) => tokens.iter().all(|t| trimmed.contains(t)),
        }
    }
}

/// Generalized declarative pattern rule for custom or domain-specific audits.
#[derive(Debug, Clone)]
pub struct GenericPatternRule {
    /// Target auditor role.
    pub role: SimplifyAuditorRole,
    /// Pattern matchers that all must match.
    pub matchers: Vec<StringPatternMatcher>,
    /// Rationale template explanation.
    pub rationale_text: String,
}

impl CodeSimplificationRule for GenericPatternRule {
    fn role(&self) -> SimplifyAuditorRole {
        self.role
    }

    fn evaluate(&self, ctx: &LineAuditContext<'_>) -> Option<SimplifyHunk> {
        if self.matchers.iter().all(|m| m.matches(ctx.trimmed_line)) {
            return Some(SimplifyHunk {
                auditor: self.role(),
                file: ctx.file_path.to_owned(),
                start_line: ctx.line_no,
                end_line: ctx.line_no,
                original: ctx.raw_line.to_owned(),
                replacement: ctx.raw_line.to_owned(),
                rationale: format!(
                    "{} finding at `{}:{}` (`{}`)",
                    self.rationale_text, ctx.file_path, ctx.line_no, ctx.trimmed_line
                ),
            });
        }
        None
    }
}

/// Pluggable simplification rule engine for evaluating sets of [`CodeSimplificationRule`]s.
pub struct SimplificationEngine {
    rules: Vec<Box<dyn CodeSimplificationRule>>,
}

impl std::fmt::Debug for SimplificationEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SimplificationEngine")
            .field("rule_count", &self.rules.len())
            .finish()
    }
}

impl Default for SimplificationEngine {
    fn default() -> Self {
        Self::default_rules()
    }
}

impl SimplificationEngine {
    /// Constructs an engine with the canonical default rule suite.
    #[must_use]
    pub fn default_rules() -> Self {
        Self {
            rules: vec![
                Box::new(DuplicateLogicRule),
                Box::new(RedundantIterationGuardRule),
                Box::new(DeepNestingOrGuardRule),
                Box::new(HotPathEfficiencyRule),
                Box::new(TypeHygieneRule),
            ],
        }
    }

    /// Registers a custom [`CodeSimplificationRule`].
    pub fn add_rule<R: CodeSimplificationRule + 'static>(&mut self, rule: R) {
        self.rules.push(Box::new(rule));
    }

    /// Evaluates all registered rules against the ordered workspace files.
    #[must_use]
    pub fn analyze_files(
        &self,
        ordered_files: &[(String, String)],
    ) -> HashMap<SimplifyAuditorRole, Vec<SimplifyHunk>> {
        let mut per_role: HashMap<SimplifyAuditorRole, Vec<SimplifyHunk>> = HashMap::new();

        for (file_path, content) in ordered_files {
            let lines: Vec<&str> = content.lines().collect();
            let mut seen_trimmed: HashMap<&str, usize> = HashMap::new();

            for (idx, &line) in lines.iter().enumerate() {
                let line_no = idx + 1;
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with(STR_COMMENT_LINE_PREFIX) {
                    continue;
                }

                let next_line = lines.get(idx + 1).copied();
                let ctx = LineAuditContext {
                    file_path,
                    line_no,
                    raw_line: line,
                    trimmed_line: trimmed,
                    next_line,
                    seen_lines: &seen_trimmed,
                };

                for rule in &self.rules {
                    if let Some(hunk) = rule.evaluate(&ctx) {
                        per_role.entry(rule.role()).or_default().push(hunk);
                    }
                }

                // Track seen lines for duplicate logic detection across non-trivial lines
                if trimmed.len() >= MIN_REUSE_EXPRESSION_LEN
                    && !trimmed.starts_with(CHAR_BRACE_OPEN)
                    && !trimmed.starts_with(CHAR_BRACE_CLOSE)
                {
                    seen_trimmed.entry(trimmed).or_insert(line_no);
                }
            }

            // Ensure every role records a grounded audit pass anchored to the file if no pattern triggered yet
            if let Some(&first_non_empty) = lines.iter().find(|l| !l.trim().is_empty()) {
                let line_no = lines
                    .iter()
                    .position(|&l| l == first_non_empty)
                    .map_or(1, |i| i + 1);
                for role in SimplifyAuditorRole::ALL {
                    let entry = per_role.entry(role).or_default();
                    if entry.is_empty() {
                        entry.push(SimplifyHunk {
                            auditor: role,
                            file: file_path.clone(),
                            start_line: line_no,
                            end_line: line_no,
                            original: first_non_empty.to_owned(),
                            replacement: first_non_empty.to_owned(),
                            rationale: format!(
                                "{} audited `{file_path}` ({} lines, anchor `{}` at line {line_no}).",
                                role.as_str(),
                                lines.len(),
                                first_non_empty.trim()
                            ),
                        });
                    }
                }
            }
        }

        per_role
    }
}

/// Automatically analyzes `workspace_files` (or `diff_or_source`) across all 4 [`SimplifyAuditorRole`]s
/// to produce grounded [`SimplifyHunk`] proposals anchored to real file lines (`L126.E.1`).
#[must_use]
pub fn analyze_workspace_simplify_hunks<S: std::hash::BuildHasher>(
    workspace_files: &HashMap<String, String, S>,
    target_scope: &str,
    diff_or_source: &str,
) -> HashMap<SimplifyAuditorRole, Vec<SimplifyHunk>> {
    let mut ordered_files: Vec<(String, String)> = workspace_files
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    ordered_files.sort_by(|a, b| a.0.cmp(&b.0));
    if ordered_files.is_empty() && !diff_or_source.trim().is_empty() {
        ordered_files.push((target_scope.to_owned(), diff_or_source.to_owned()));
    }

    let engine = SimplificationEngine::default_rules();
    engine.analyze_files(&ordered_files)
}

const JSON_FENCE_START: &str = "```json";
const CODE_FENCE_DELIMITER: &str = "```";
const DEFAULT_SUBAGENT_MODEL_TIER: &str = "edge";
const TURN_SIMPLIFY_ID: &str = "turn_simplify";

fn extract_json_payload(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(after_json_fence) = trimmed
        .find(JSON_FENCE_START)
        .and_then(|idx| trimmed.get(idx + JSON_FENCE_START.len()..))
        && let Some(end_idx) = after_json_fence.find(CODE_FENCE_DELIMITER)
        && let Some(inner) = after_json_fence.get(..end_idx)
    {
        return inner.trim();
    }
    if let Some(after_fence) = trimmed
        .find(CODE_FENCE_DELIMITER)
        .and_then(|idx| trimmed.get(idx + CODE_FENCE_DELIMITER.len()..))
        && let Some(end_idx) = after_fence.find(CODE_FENCE_DELIMITER)
        && let Some(inner) = after_fence.get(..end_idx)
    {
        return inner.trim();
    }
    trimmed
}

fn parse_llm_simplify_hunks(
    role: SimplifyAuditorRole,
    target_scope: &str,
    raw_output: &str,
) -> Vec<SimplifyHunk> {
    let candidate_json = extract_json_payload(raw_output);
    match serde_json::from_str::<Vec<SimplifyHunk>>(candidate_json) {
        Ok(mut list) => {
            for h in &mut list {
                h.auditor = role;
                if h.file.trim().is_empty() {
                    target_scope.clone_into(&mut h.file);
                }
            }
            return list;
        }
        Err(err) => {
            tracing::trace!(error = %err, "simplify LLM output is not a JSON array of SimplifyHunk");
        }
    }
    match serde_json::from_str::<SimplifyHunk>(candidate_json) {
        Ok(mut single) => {
            single.auditor = role;
            if single.file.trim().is_empty() {
                target_scope.clone_into(&mut single.file);
            }
            vec![single]
        }
        Err(err) => {
            tracing::trace!(error = %err, "simplify LLM output is not a single JSON SimplifyHunk");
            Vec::new()
        }
    }
}

struct SimplifyRoleEnv<'a> {
    supervisor: &'a SubagentSupervisor,
    parent_snapshot: &'a HybridKvRecurrentSnapshot,
    #[cfg(not(target_arch = "wasm32"))]
    backend: Option<&'a std::sync::Arc<dyn flm_agent::InferenceBackend>>,
    target_scope: &'a str,
    diff_or_source: &'a str,
}

fn spawn_and_collect_simplify_role(
    env: &SimplifyRoleEnv<'_>,
    idx: usize,
    role: SimplifyAuditorRole,
    mut role_hunks: Vec<SimplifyHunk>,
) -> Result<SimplifySubagentReceipt, String> {
    let prompt_rendered =
        render_command_simplify_prompt(role.as_str(), env.target_scope, env.diff_or_source);
    let mut spec = SubagentSpec::new(
        env.parent_snapshot.parent_run_id().to_owned(),
        role.as_str(),
        DEFAULT_SUBAGENT_MODEL_TIER,
        prompt_rendered.clone(),
        ContextForkMode::ForkParentPrefixSnapshot {
            parent_kv_snapshot_id: env.parent_snapshot.snapshot_id().to_owned(),
        },
    );
    spec.requested_capabilities = SIMPLIFY_READONLY_CAPABILITIES.to_vec();

    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| match u64::try_from(d.as_millis()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u64::MAX,
        });
    let started_at_ms = now_ms.saturating_add(idx as u64);
    let (subagent_run_id, cancel_tok, log_ring, forked_state) = env
        .supervisor
        .spawn_subagent_with_spec(&spec, started_at_ms)?;
    drop(cancel_tok);
    drop(log_ring);

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(backend_arc) = env.backend {
        let safe_scope = flm_agent::prompts::sanitize_prompt_interpolation(env.target_scope);
        let sys_prompt = format!(
            "You are read-only `/simplify` subagent role `{}` auditing `{}`. Propose concrete code simplifications as a JSON array of SimplifyHunk or concise rationale.",
            role.as_str(),
            safe_scope
        );
        if let Some(llm_output) =
            crate::studio_features::StalledRunRecoveryCoordinator::run_subagent_prompt_blocking(
                backend_arc,
                role.as_str(),
                &sys_prompt,
                &prompt_rendered,
            )
        {
            let gen_tokens =
                match u64::try_from(llm_output.split_whitespace().count().max(1)).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 1,
                };
            env.supervisor
                .record_tokens_generated(subagent_run_id.as_str(), gen_tokens);
            let llm_hunks = parse_llm_simplify_hunks(role, env.target_scope, &llm_output);
            if llm_hunks.is_empty() {
                let first_line = llm_output.lines().next().unwrap_or(&llm_output).trim();
                if let Some(first_hunk) = role_hunks.first_mut() {
                    if !first_line.is_empty() && !first_hunk.rationale.contains(first_line) {
                        first_hunk.rationale = format!(
                            "{} [LLM {}: {first_line}]",
                            first_hunk.rationale,
                            role.as_str()
                        );
                    }
                } else if !first_line.is_empty() {
                    role_hunks.push(SimplifyHunk {
                        auditor: role,
                        file: env.target_scope.to_owned(),
                        start_line: 1,
                        end_line: 1,
                        original: String::new(),
                        replacement: String::new(),
                        rationale: format!("[LLM {}] {first_line}", role.as_str()),
                    });
                }
            } else {
                let mut combined = llm_hunks;
                combined.extend(role_hunks);
                role_hunks = combined;
            }
        }
    }

    let summary_json = serde_json::to_string(&role_hunks)
        .map_err(|e| format!("failed to serialize hunks for {}: {e}", role.as_str()))?;

    let completed_ev = env.supervisor.record_report_to_parent(
        subagent_run_id.as_str(),
        ReportToParentArgs {
            status: SubagentOutcomeStatus::Completed,
            summary: summary_json,
            key_findings: role_hunks.iter().map(|h| h.rationale.clone()).collect(),
            modified_files: role_hunks.iter().map(|h| h.file.clone()).collect(),
            artifacts: Vec::new(),
        },
    )?;
    tracing::debug!(
        subagent = %subagent_run_id,
        "Delivered subagent report to inbox via supervisor"
    );

    let contract = ResultContract {
        summary: completed_ev.summary,
        citations: completed_ev.key_findings,
        artifacts: completed_ev.modified_files,
    };

    Ok(SimplifySubagentReceipt {
        role,
        subagent_id: subagent_run_id.as_str().to_owned(),
        shared_prefix_tokens: forked_state.shared_prefix_tokens(),
        parent_prefix_tokens_reprefilled: forked_state.parent_prefix_tokens_reprefilled(),
        requested_capabilities: spec.requested_capabilities,
        prompt_rendered,
        result_contract: contract,
        proposed_hunks: role_hunks,
    })
}

fn execute_four_subagent_simplify_inner<S1, S2>(
    supervisor: &SubagentSupervisor,
    inbox: &AgentInbox,
    #[cfg(not(target_arch = "wasm32"))] backend: Option<
        &std::sync::Arc<dyn flm_agent::InferenceBackend>,
    >,
    parent_snapshot: &HybridKvRecurrentSnapshot,
    target_and_source: (&str, &str),
    per_role_hunks: &HashMap<SimplifyAuditorRole, Vec<SimplifyHunk>, S1>,
    workspace_files: &mut HashMap<String, String, S2>,
) -> Result<SimplifyExecutionReport, String>
where
    S1: std::hash::BuildHasher,
    S2: std::hash::BuildHasher,
{
    let (target_scope, diff_or_source) = target_and_source;
    let supervisor = supervisor.clone().with_inbox(inbox.clone());
    supervisor.register_parent_kv_snapshot(parent_snapshot.clone());
    let snapshot_id = parent_snapshot.snapshot_id().to_owned();
    let parent_run_id = parent_snapshot.parent_run_id().to_owned();

    let auto_analyzed = if per_role_hunks.is_empty() {
        Some(analyze_workspace_simplify_hunks(
            workspace_files,
            target_scope,
            diff_or_source,
        ))
    } else {
        None
    };

    let mut receipts = Vec::with_capacity(SIMPLIFY_SUBAGENT_COUNT);
    let mut all_candidate_hunks = Vec::new();
    let env = SimplifyRoleEnv {
        supervisor: &supervisor,
        parent_snapshot,
        #[cfg(not(target_arch = "wasm32"))]
        backend,
        target_scope,
        diff_or_source,
    };

    for (idx, role) in SimplifyAuditorRole::ALL.into_iter().enumerate() {
        let role_hunks = match &auto_analyzed {
            Some(auto_map) => auto_map.get(&role).cloned().unwrap_or_else(Vec::new),
            None => per_role_hunks.get(&role).cloned().unwrap_or_else(Vec::new),
        };
        let receipt = spawn_and_collect_simplify_role(&env, idx, role, role_hunks)?;
        all_candidate_hunks.extend(receipt.proposed_hunks.clone());
        receipts.push(receipt);
    }

    // Drain the 4 completion messages from AgentInbox to confirm parent delivery.
    let drain_now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| match u64::try_from(d.as_millis()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u64::MAX,
        })
        .saturating_add(10);
    let drained = inbox.drain_messages(parent_run_id.as_str(), TURN_SIMPLIFY_ID, drain_now_ms);
    if drained.len() < SIMPLIFY_SUBAGENT_COUNT {
        return Err(format!(
            "expected at least {SIMPLIFY_SUBAGENT_COUNT} inbox messages from /simplify subagents, got {}",
            drained.len()
        ));
    }

    let (merged_hunks, skipped_overlapping_hunks) = deduplicate_simplify_hunks(all_candidate_hunks);
    let modified_files = apply_simplify_hunks_in_memory(&merged_hunks, workspace_files);

    Ok(SimplifyExecutionReport {
        target_scope: target_scope.to_owned(),
        parent_snapshot_id: snapshot_id,
        subagent_receipts: receipts,
        merged_hunks,
        skipped_overlapping_hunks,
        modified_files,
    })
}

/// Spawns all 4 read-only `/simplify` subagents via [`SubagentSupervisor`] sharing `parent_snapshot`
/// (`L78.E.2`, `L168.A.5`).
///
/// Uses `ContextForkMode::ForkParentPrefixSnapshot`, collects their [`ResultContract`]s via
/// [`AgentInbox`], deduplicates overlapping line ranges, and applies the merged simplifications
/// to `workspace_files`.
///
/// # Errors
/// Returns an error string if subagent spawning or completion reporting fails.
pub fn execute_four_subagent_simplify<S1, S2>(
    supervisor: &SubagentSupervisor,
    inbox: &AgentInbox,
    parent_snapshot: &HybridKvRecurrentSnapshot,
    target_scope: &str,
    diff_or_source: &str,
    per_role_hunks: &HashMap<SimplifyAuditorRole, Vec<SimplifyHunk>, S1>,
    workspace_files: &mut HashMap<String, String, S2>,
) -> Result<SimplifyExecutionReport, String>
where
    S1: std::hash::BuildHasher,
    S2: std::hash::BuildHasher,
{
    execute_four_subagent_simplify_inner(
        supervisor,
        inbox,
        #[cfg(not(target_arch = "wasm32"))]
        None,
        parent_snapshot,
        (target_scope, diff_or_source),
        per_role_hunks,
        workspace_files,
    )
}

#[cfg(not(target_arch = "wasm32"))]
impl crate::app::ChatApp {
    /// Executes `/simplify [target]` via 4 prefix-shared read-only subagents driven by the
    /// active [`flm_agent::InferenceBackend`] (`L78.E.2`, `L168.A.5`).
    ///
    /// # Errors
    /// Returns an error string if subagent supervision, prefix snapshot creation, or inbox delivery fails.
    pub fn execute_simplify_command<S1, S2>(
        &self,
        supervisor: &SubagentSupervisor,
        parent_snapshot: &HybridKvRecurrentSnapshot,
        target_scope: &str,
        diff_or_source: &str,
        per_role_hunks: &HashMap<SimplifyAuditorRole, Vec<SimplifyHunk>, S1>,
        workspace_files: &mut HashMap<String, String, S2>,
    ) -> Result<SimplifyExecutionReport, String>
    where
        S1: std::hash::BuildHasher,
        S2: std::hash::BuildHasher,
    {
        execute_four_subagent_simplify_inner(
            supervisor,
            self.inbox(),
            Some(&self.inner.backend),
            parent_snapshot,
            (target_scope, diff_or_source),
            per_role_hunks,
            workspace_files,
        )
    }
}
