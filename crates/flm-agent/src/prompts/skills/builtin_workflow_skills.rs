#![forbid(unsafe_code)]
//! Extended built-in engineering workflow skills inspired by Claude Code bundled skills,
//! Superpowers discipline workflows, and Compound Engineering institutional memory.

/// Built-in skill enforcing strict Red-Before-Green TDD workflow.
pub const BUILTIN_SKILL_TDD_RED_GREEN: &str = "tdd_red_green";
/// Built-in skill enforcing fresh command evidence before claiming completion.
pub const BUILTIN_SKILL_VERIFICATION_GATE: &str = "verification_gate";
/// Built-in meta-skill for scaffolding, validating, and trigger-tuning new `SKILL.md` skills.
pub const BUILTIN_SKILL_SKILL_CREATOR: &str = "skill_creator";
/// Built-in skill for commit drafting, PR creation, review comment triage, and CI autofix loops.
pub const BUILTIN_SKILL_PR_LIFECYCLE: &str = "pr_lifecycle";
/// Built-in Compound Engineering retrospective skill harvesting session lessons into persistent rules/memory.
pub const BUILTIN_SKILL_SESSION_RETRO: &str = "session_retro";
/// Built-in interactive specification alignment skill using structured `ask_question` interviews.
pub const BUILTIN_SKILL_SPEC_INTERVIEW: &str = "spec_interview";
/// Built-in skill for authoring and transforming structured documents (PDF, DOCX, XLSX, PPTX, Markdown).
pub const BUILTIN_SKILL_DOCUMENT_AUTHORING: &str = "document_authoring";

/// Extended built-in `(skill_name, skill_markdown)` specifications merged into [`super::SkillLoader`].
pub const EXTENDED_BUILTIN_WORKFLOW_SKILLS: &[(&str, &str)] = &[
    (
        BUILTIN_SKILL_TDD_RED_GREEN,
        r"---
name: tdd_red_green
description: Enforce Red-Before-Green TDD: write failing test first, implement minimal fix, verify green
triggers: [tdd, red-green, failing test, test-first, regression test]
allowed_tools: [file_read, file_write, edit_file, apply_patch, search_files, grep, shell, lsp]
effort: high
---
# Red-Before-Green TDD Skill
1. Inspect target contract with `file_read` / `lsp` (`go_to_definition`, `find_references`).
2. Write the smallest deterministic test asserting the missing behavior or bug.
3. Run the targeted test via `shell` and confirm RED (exact expected failure, never compile error alone).
4. Implement the minimal strongly-typed production fix; avoid touching unrelated code.
5. Re-run targeted + sibling tests and confirm GREEN with zero skipped assertions.",
    ),
    (
        BUILTIN_SKILL_VERIFICATION_GATE,
        r"---
name: verification_gate
description: Verify claims with fresh build, test, lint, and runtime command evidence before finishing
triggers: [verify, done, ready, check, prove, evidence]
allowed_tools: [file_read, search_files, grep, vcs_status, vcs_diff, shell, lsp]
context: fork
agent: verify
effort: high
---
# Verification Before Completion Gate
1. Run `vcs_status` and `vcs_diff` to inspect every modified file.
2. Execute the exact project build, lint, and targeted test commands fresh after the final edit.
3. Check for stubs, swallowed errors, dead code, or unmeasured placeholder metrics.
4. Report only observed command exit codes, test counts, and exact file:line citations.",
    ),
    (
        BUILTIN_SKILL_SKILL_CREATOR,
        r"---
name: skill_creator
description: Scaffold, validate, and trigger-tune reusable SKILL.md packs in .flm/skills/ or .claude/skills/
triggers: [create-skill, new skill, skill.md, scaffold skill, trigger tuning]
allowed_tools: [file_read, file_write, edit_file, list_dir, search_files]
user-invocable: true
---
# Skill Creator
1. Ask or infer target domain, explicit positive triggers, negative non-triggers, and minimal `allowed_tools`.
2. Create `<workspace>/.flm/skills/<kebab-name>/SKILL.md` with valid frontmatter (`name`, `description`, `triggers`, `allowed_tools`, optional `paths`, `context`, `effort`, `requires`).
3. Keep instructions concise, imperative, and actionable under 200 lines; place helper scripts in `scripts/`.
4. Remind user to run `/reload-skills` and `/skill-doctor` to verify token footprint and eligibility.",
    ),
    (
        BUILTIN_SKILL_PR_LIFECYCLE,
        r"---
name: pr_lifecycle
description: Draft clean commits, PR summaries, triage review comments, and run CI autofix loops
triggers: [commit, create-pr, pr-comments, autofix-pr, pull request, release-notes]
allowed_tools: [file_read, edit_file, apply_patch, vcs_status, vcs_diff, vcs_log, shell, lsp]
disable-model-invocation: true
user-invocable: true
---
# PR & Git Lifecycle Skill
1. Run `vcs_status`, `vcs_diff`, and `vcs_log` to inspect branch scope and commit style.
2. Never run destructive git commands (`reset --hard`, `push --force`) or push without explicit user confirmation.
3. For PR review comments or CI failures, reproduce locally, fix root cause, add a regression test, and verify green before summarizing changes.",
    ),
    (
        BUILTIN_SKILL_SESSION_RETRO,
        r"---
name: session_retro
description: Harvest durable session gotchas, build commands, and invariants into CLAUDE.md or .flm/memory/
triggers: [retro, learn, compound, lessons learned, session summary]
allowed_tools: [file_read, file_write, edit_file, memory_put, memory_search, vcs_diff]
user-invocable: true
---
# Session Retrospective (Compound Engineering)
1. Review errors encountered, non-obvious fixes, and user corrections from this session.
2. Deduplicate against existing `CLAUDE.md`, `AGENTS.md`, and `.flm/memory/` via `memory_search` and `file_read`.
3. Persist only durable, concrete rules (exact commands, traps, invariants) into `.flm/memory/<topic>.md` or propose minimal 1-line additions to `CLAUDE.md` / path-scoped `.flm/rules/*.md`.",
    ),
    (
        BUILTIN_SKILL_SPEC_INTERVIEW,
        r"---
name: spec_interview
description: Resolve design ambiguities via focused ask_question rounds before planning or coding
triggers: [grill-me, brainstorm, clarify spec, design interview, requirements]
allowed_tools: [file_read, search_files, grep, list_dir, ask_question, lsp]
user-invocable: true
---
# Interactive Spec Alignment Interview
1. Read relevant codebase files first so you never ask questions answerable from disk.
2. Walk decision branches one concise round at a time using `ask_question` with a recommended default option first.
3. Stop interviewing once architecture, failure modes, and acceptance criteria are unambiguous; output a crisp spec ready for `/plan`.",
    ),
    (
        BUILTIN_SKILL_DOCUMENT_AUTHORING,
        r"---
name: document_authoring
description: Create, inspect, and convert PDF, DOCX, XLSX, PPTX, CSV, and structured Markdown reports via Python
triggers: [pdf, docx, xlsx, pptx, spreadsheet, slides, report, document]
allowed_tools: [file_read, file_write, python, shell, webview_inspect]
---
# Structured Document Authoring Skill
1. Inspect input files or schemas with `file_read` / `python` before writing output.
2. Generate clean, valid structured outputs (CSV/XLSX/Markdown/HTML-to-PDF) with explicit headers, deterministic formatting, and verified non-empty byte output.
3. Re-read or parse the generated file to verify integrity before reporting paths.",
    ),
];
