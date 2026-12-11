#![forbid(unsafe_code)]
//! Claude Code compatibility imports: `@path` Markdown expansion, `.claude/rules/*.md`
//! path-scoped rules, global/nested monorepo skill discovery, and `.claude/settings.json`
//! `hooks` + `env` parsing.

use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::{Path, PathBuf},
};

use serde::Deserialize;

use crate::{
    agent_profiles::{EcosystemSourceKind, InstructionDocument, glob_match},
    hooks::{HookConfig, HookErrorPolicy, HookEventName, HookKindConfig, HookMatcherConfig},
    loader_memory::split_frontmatter,
    security::{canonicalize_clean, normalize_path, try_resolve_home_dir},
};

/// Maximum recursion depth allowed when expanding `@path` instruction imports.
pub const MAX_INSTRUCTION_IMPORT_DEPTH: usize = 5;
/// Maximum byte size allowed for any single imported instruction file (262,144 bytes).
pub const MAX_IMPORTED_FILE_BYTES: usize = 256 * 1024;
/// Claude Code workspace/home directory name.
pub const CLAUDE_DIR_NAME: &str = ".claude";
/// Native ferrisLM workspace/home directory name.
pub const FLM_DIR_NAME: &str = ".flm";
/// Cross-tool agents home directory name.
pub const AGENTS_DIR_NAME: &str = ".agents";
/// Subdirectory holding path-scoped Markdown rules.
pub const RULES_SUBDIR_NAME: &str = "rules";
/// Subdirectory holding discoverable `SKILL.md` skills.
pub const SKILLS_SUBDIR_NAME: &str = "skills";

const MAX_IMPORTED_FILE_BYTES_U64: u64 = 256 * 1024;
const MAX_RULE_SCAN_DEPTH: usize = 4;
const MARKDOWN_EXT: &str = "md";
const IMPORT_PREFIX: char = '@';
const KEY_PATHS: &str = "paths";
const KEY_GLOBS: &str = "globs";
const KEY_DESCRIPTION: &str = "description";
const KEY_ALWAYS_APPLY_CAMEL: &str = "alwaysApply";
const KEY_ALWAYS_APPLY_SNAKE: &str = "always_apply";
const HOOK_TYPE_COMMAND: &str = "command";
const HOOK_TYPE_HTTP: &str = "http";
const HOOK_TYPE_PROMPT: &str = "prompt";
const HOOK_TYPE_AGENT: &str = "agent";
const HOOK_TYPE_BUILTIN: &str = "builtin";

/// Result of expanding `@path` instruction imports inside a Markdown file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResolvedInstructionImports {
    /// Expanded Markdown content with valid `@path` directives replaced inline.
    pub content: String,
    /// Canonical paths of all files successfully imported, in expansion order.
    pub imported_paths: Vec<PathBuf>,
    /// Non-fatal diagnostics for skipped, cyclic, oversized, missing, or escaping imports.
    pub skipped_warnings: Vec<String>,
}

fn canon_or_norm(path: &Path) -> PathBuf {
    match canonicalize_clean(path) {
        Ok(canon) => canon,
        Err(err) => {
            tracing::debug!(error = %err, path = %path.display(), "canonicalize fallback");
            normalize_path(path)
        }
    }
}

const MAX_TOTAL_IMPORT_BYTES: usize = 512 * 1024;
const MAX_IMPORT_FILE_COUNT: usize = 32;
const ALLOWED_IMPORT_EXTS: &[&str] = &["md", "markdown", "txt"];

fn is_allowed_import_path(cand: &Path, canon: &Path) -> Result<(), String> {
    let ext_ok = canon.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        ALLOWED_IMPORT_EXTS
            .iter()
            .any(|a| e.eq_ignore_ascii_case(a))
    });
    if !ext_ok {
        return Err(format!(
            "'{}' disallowed extension (only .md/.markdown/.txt allowed)",
            cand.display()
        ));
    }
    let default_cfg = crate::schema::FlmConfig::default();
    if default_cfg.is_path_hard_denied(cand) || default_cfg.is_path_hard_denied(canon) {
        return Err(format!("'{}' blocked by hard denylist", cand.display()));
    }
    let fname_lower = canon
        .file_name()
        .and_then(|n| n.to_str())
        .map_or_else(String::new, str::to_ascii_lowercase);
    let is_secret_ext = canon
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("pem") || e.eq_ignore_ascii_case("key"));
    if fname_lower.starts_with(".env")
        || fname_lower.contains("secret")
        || is_secret_ext
        || fname_lower == "agent.local.toml"
    {
        return Err(format!(
            "'{}' blocked as sensitive secret file",
            cand.display()
        ));
    }
    Ok(())
}

/// Recursively expands standalone `@path/to/file.md` directives inside `raw_markdown`.
///
/// Fenced code blocks (` ``` ` / `~~~`) and inline code spans (`` `@foo` ``) are ignored.
/// Enforces [`MAX_INSTRUCTION_IMPORT_DEPTH`], [`MAX_IMPORTED_FILE_BYTES`], canonical cycle
/// detection, strict safe-extension + denylist checks, total size/count caps, and containment within `workspace_root`.
#[must_use]
pub fn resolve_instruction_imports(
    raw_markdown: &str,
    base_file: &Path,
    workspace_root: &Path,
) -> ResolvedInstructionImports {
    let canon_root = canon_or_norm(workspace_root);
    let mut visited = HashSet::from([canon_or_norm(base_file)]);
    let mut out = ResolvedInstructionImports::default();
    let mut ctx = ImportCtx {
        canon_root: &canon_root,
        visited: &mut visited,
        out: &mut out,
        total_bytes: 0,
    };
    let content = expand_markdown(raw_markdown, base_file, 0, &mut ctx);
    out.content = content;
    out
}

struct ImportCtx<'a> {
    canon_root: &'a Path,
    visited: &'a mut HashSet<PathBuf>,
    out: &'a mut ResolvedInstructionImports,
    total_bytes: usize,
}

fn detect_fence(line: &str) -> Option<(char, usize, &str)> {
    let spaces = line.bytes().take_while(|&b| b == b' ').count();
    let rest = (spaces <= 3).then(|| line.get(spaces..))??;
    let ch = rest.chars().next().filter(|&c| c == '`' || c == '~')?;
    let count = rest.chars().take_while(|&c| c == ch).count();
    (count >= 3).then(|| rest.get(count..).map(|info| (ch, count, info)))?
}

fn advance_inline_code(line: &str, mut state: Option<usize>) -> Option<usize> {
    if line.trim().is_empty() {
        return None;
    }
    let (bytes, mut i) = (line.as_bytes(), 0usize);
    while let Some(&b) = bytes.get(i) {
        if b != b'`' {
            i += 1;
            continue;
        }
        let start = i;
        while bytes.get(i) == Some(&b'`') {
            i += 1;
        }
        let run = i - start;
        state = if state == Some(run) {
            None
        } else {
            state.or(Some(run))
        };
    }
    state
}

fn parse_import_directive(line: &str) -> Option<&str> {
    let t = line.trim().strip_prefix(IMPORT_PREFIX)?;
    let ok = !t.is_empty()
        && !t.contains('\0')
        && !t
            .chars()
            .any(|c| c.is_whitespace() || matches!(c, '`' | '"' | '\''));
    (ok && (t.contains('/') || t.contains('\\') || t.contains('.'))).then_some(t)
}

fn read_import_checked(
    target: &str,
    base_file: &Path,
    depth: usize,
    ctx: &mut ImportCtx<'_>,
) -> Result<(PathBuf, String), String> {
    if depth >= MAX_INSTRUCTION_IMPORT_DEPTH {
        return Err(format!(
            "depth limit ({MAX_INSTRUCTION_IMPORT_DEPTH}): '@{target}'"
        ));
    }
    if ctx.out.imported_paths.len() >= MAX_IMPORT_FILE_COUNT {
        return Err(format!(
            "file count limit ({MAX_IMPORT_FILE_COUNT}): '@{target}'"
        ));
    }
    let base_dir = canon_or_norm(base_file.parent().unwrap_or(ctx.canon_root));
    let cand = if Path::new(target).is_absolute() {
        PathBuf::from(target)
    } else {
        base_dir.join(target)
    };
    if !normalize_path(&cand).starts_with(ctx.canon_root) {
        return Err(format!("'@{target}' escapes workspace root"));
    }
    let canon = canonicalize_clean(&cand).map_err(|e| format!("'@{target}' unreadable: {e}"))?;
    if !canon.starts_with(ctx.canon_root) {
        return Err(format!("'@{target}' symlink escapes workspace root"));
    }
    is_allowed_import_path(&cand, &canon)?;
    if ctx.visited.contains(&canon) {
        return Err(format!("'@{target}' cycle or duplicate skipped"));
    }
    let meta = fs::metadata(&canon).map_err(|e| format!("'@{target}' metadata: {e}"))?;
    if !meta.is_file() || meta.len() > MAX_IMPORTED_FILE_BYTES_U64 {
        return Err(format!("'@{target}' oversized or non-file"));
    }
    let raw = fs::read_to_string(&canon).map_err(|e| format!("'@{target}' read: {e}"))?;
    if raw.len() > MAX_IMPORTED_FILE_BYTES
        || ctx.total_bytes.saturating_add(raw.len()) > MAX_TOTAL_IMPORT_BYTES
    {
        return Err(format!("'@{target}' exceeds import byte budget"));
    }
    ctx.total_bytes = ctx.total_bytes.saturating_add(raw.len());
    ctx.visited.insert(canon.clone());
    ctx.out.imported_paths.push(canon.clone());
    Ok((canon, raw))
}

fn expand_markdown(raw: &str, base_file: &Path, depth: usize, ctx: &mut ImportCtx<'_>) -> String {
    let (mut out, mut fence, mut ticks) = (Vec::new(), None, None);
    for line in raw.lines() {
        if let Some((f_ch, f_len)) = fence {
            out.push(line.to_owned());
            if let Some((ch, n, info)) = detect_fence(line)
                && ch == f_ch
                && n >= f_len
                && info.trim().is_empty()
            {
                fence = None;
            }
            continue;
        }
        if ticks.is_none()
            && let Some((ch, n, info)) = detect_fence(line)
            && (ch == '~' || !info.contains('`'))
        {
            fence = Some((ch, n));
            out.push(line.to_owned());
            continue;
        }
        if ticks.is_none()
            && let Some(target) = parse_import_directive(line)
        {
            match read_import_checked(target, base_file, depth, ctx) {
                Ok((canon, imported)) => {
                    let expanded = expand_markdown(&imported, &canon, depth + 1, ctx);
                    out.push(expanded.trim_end_matches(['\r', '\n']).to_owned());
                }
                Err(warn) => {
                    tracing::debug!(warning = %warn, "skipping instruction import");
                    ctx.out.skipped_warnings.push(warn);
                    out.push(line.to_owned());
                }
            }
            continue;
        }
        ticks = advance_inline_code(line, ticks);
        out.push(line.to_owned());
    }
    let mut joined = out.join("\n");
    if raw.ends_with('\n') && !joined.ends_with('\n') {
        joined.push('\n');
    }
    joined
}

/// Discovers path-scoped Markdown rules from `~/.claude/rules`, `~/.flm/rules`,
/// `<workspace>/.claude/rules`, and `<workspace>/.flm/rules`.
#[must_use]
pub fn discover_path_scoped_rules(workspace_root: &Path) -> Vec<InstructionDocument> {
    let globals: Vec<PathBuf> = try_resolve_home_dir().into_iter().collect();
    discover_path_scoped_rules_with_globals(workspace_root, &globals)
}

/// Hermetic variant of [`discover_path_scoped_rules`] accepting explicit global home directories.
#[must_use]
pub fn discover_path_scoped_rules_with_globals(
    workspace_root: &Path,
    global_home_dirs: &[PathBuf],
) -> Vec<InstructionDocument> {
    let mut docs = Vec::new();
    for root in global_home_dirs
        .iter()
        .map(PathBuf::as_path)
        .chain([workspace_root])
    {
        for (dir_name, kind) in [
            (CLAUDE_DIR_NAME, EcosystemSourceKind::Claude),
            (FLM_DIR_NAME, EcosystemSourceKind::Flm),
        ] {
            let canon_root = canon_or_norm(root);
            let rules_dir = root.join(dir_name).join(RULES_SUBDIR_NAME);
            if !rules_dir.is_dir() || !canon_or_norm(&rules_dir).starts_with(&canon_root) {
                continue;
            }
            let mut md_paths = Vec::new();
            collect_md_recursive(&rules_dir, 0, &mut md_paths);
            md_paths.sort();
            for path in md_paths {
                let canon_file = canon_or_norm(&path);
                if !canon_file.starts_with(&canon_root) {
                    continue;
                }
                match fs::metadata(&canon_file) {
                    Ok(meta) if meta.len() > MAX_IMPORTED_FILE_BYTES_U64 => {
                        tracing::debug!(path = %path.display(), "skipping oversized rule file");
                        continue;
                    }
                    Ok(_) => {}
                    Err(err) => {
                        tracing::debug!(error = %err, path = %path.display(), "skipping unreadable rule metadata");
                        continue;
                    }
                }
                match fs::read_to_string(&canon_file) {
                    Ok(raw) => {
                        docs.push(parse_path_scoped_rule(&raw, &path.to_string_lossy(), kind));
                    }
                    Err(e) => {
                        tracing::debug!(error = %e, path = %path.display(), "unreadable rule");
                    }
                }
            }
        }
    }
    docs
}

fn collect_md_recursive(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > MAX_RULE_SCAN_DEPTH || !dir.is_dir() {
        return;
    }
    let rd = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) => {
            tracing::debug!(error = %e, dir = %dir.display(), "unreadable rules dir");
            return;
        }
    };
    let mut paths = Vec::new();
    for res in rd {
        match res {
            Ok(e) => match e.file_type() {
                Ok(ft) if !ft.is_symlink() => paths.push(e.path()),
                Ok(_) => {}
                Err(err) => tracing::debug!(error = %err, "file_type failed"),
            },
            Err(err) => tracing::debug!(error = %err, "read_dir entry failed"),
        }
    }
    paths.sort();
    for p in paths {
        if p.is_dir() {
            collect_md_recursive(&p, depth + 1, out);
        } else if p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case(MARKDOWN_EXT))
        {
            out.push(p);
        }
    }
}

/// Parses a `.claude/rules/*.md` or `.flm/rules/*.md` file into an [`InstructionDocument`].
#[must_use]
pub fn parse_path_scoped_rule(
    markdown: &str,
    source_path: &str,
    kind: EcosystemSourceKind,
) -> InstructionDocument {
    let (meta, body) = split_frontmatter(markdown);
    let description = meta
        .get(KEY_DESCRIPTION)
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    let mut globs = Vec::new();
    for item in [KEY_PATHS, KEY_GLOBS]
        .into_iter()
        .filter_map(|k| meta.get(k))
        .flat_map(|raw| split_glob_csv(raw))
    {
        if !globs.contains(&item) {
            globs.push(item);
        }
    }
    let always_apply = meta
        .get(KEY_ALWAYS_APPLY_CAMEL)
        .or_else(|| meta.get(KEY_ALWAYS_APPLY_SNAKE))
        .map_or_else(
            || globs.is_empty(),
            |v| !matches!(v.trim().to_ascii_lowercase().as_str(), "false" | "no" | "0"),
        );
    InstructionDocument {
        source_path: source_path.to_owned(),
        kind,
        description,
        globs,
        always_apply,
        content: body.trim().to_owned(),
    }
}

fn split_glob_csv(raw: &str) -> Vec<String> {
    let inner = raw.trim().trim_start_matches('[').trim_end_matches(']');
    let (mut out, mut cur, mut depth) = (Vec::new(), String::new(), 0usize);
    for ch in inner.chars() {
        if ch == ',' && depth == 0 {
            let clean = cur.trim().trim_matches(['"', '\'']).trim().to_owned();
            if !clean.is_empty() {
                out.push(clean);
            }
            cur.clear();
            continue;
        }
        if ch == '{' {
            depth = depth.saturating_add(1);
        } else if ch == '}' {
            depth = depth.saturating_sub(1);
        }
        cur.push(ch);
    }
    let clean = cur.trim().trim_matches(['"', '\'']).trim().to_owned();
    if !clean.is_empty() {
        out.push(clean);
    }
    out
}

fn norm_glob_str(s: &str) -> String {
    s.trim()
        .replace('\\', "/")
        .trim_start_matches("./")
        .trim_start_matches('/')
        .to_owned()
}

fn rule_glob_matches(pattern: &str, rel_path: &str) -> bool {
    let (target_path, glob_pattern) = (norm_glob_str(rel_path), norm_glob_str(pattern));
    let expanded: Vec<String> = match glob_pattern
        .split_once('{')
        .and_then(|(pre, r)| r.split_once('}').map(|(b, suf)| (pre, b, suf)))
    {
        Some((pre, body, suf)) => body
            .split(',')
            .map(|a| format!("{pre}{}{suf}", a.trim()))
            .collect(),
        None => vec![glob_pattern],
    };
    expanded.iter().any(|cand| {
        glob_match(cand, &target_path)
            || (cand.contains("**/") && glob_match(&cand.replace("**/", ""), &target_path))
    })
}

/// Filters discovered instruction rules so path-scoped rules activate only when at least one
/// path in `touched_rel_paths` matches their `globs`, while unconditional rules remain active.
#[must_use]
pub fn filter_rules_for_touched_paths<'a>(
    rules: &'a [InstructionDocument],
    touched_rel_paths: &[&str],
) -> Vec<&'a InstructionDocument> {
    rules
        .iter()
        .filter(|r| {
            r.always_apply
                || r.globs.is_empty()
                || touched_rel_paths
                    .iter()
                    .any(|p| r.globs.iter().any(|g| rule_glob_matches(g, p)))
        })
        .collect()
}

/// Discovers existing global and nested monorepo skill directories.
///
/// Scans `<home>/{.flm,.claude,.agents}/skills` and ancestor directories of every active
/// relative path inside `workspace_root`.
#[must_use]
pub fn discover_nested_and_global_skill_dirs(
    workspace_root: &Path,
    active_rel_paths: &[&str],
    global_home_dirs: &[PathBuf],
) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut push_dir = |candidate: PathBuf| {
        if candidate.is_dir() && !found.contains(&candidate) {
            found.push(candidate);
        }
    };
    for home in global_home_dirs {
        for sub in [FLM_DIR_NAME, CLAUDE_DIR_NAME, AGENTS_DIR_NAME] {
            push_dir(home.join(sub).join(SKILLS_SUBDIR_NAME));
        }
    }
    let canon_root = canon_or_norm(workspace_root);
    for sub in [CLAUDE_DIR_NAME, FLM_DIR_NAME] {
        push_dir(workspace_root.join(sub).join(SKILLS_SUBDIR_NAME));
    }
    for raw_rel in active_rel_paths {
        let Some(clean) = sanitize_rel_path(raw_rel) else {
            tracing::warn!(path = %raw_rel, "ignoring invalid active path in skill discovery");
            continue;
        };
        let full = workspace_root.join(clean);
        let start = if full.is_dir() {
            full.as_path()
        } else {
            full.parent().unwrap_or(workspace_root)
        };
        let mut ancs = Vec::new();
        for anc in start
            .ancestors()
            .take_while(|p| p.starts_with(workspace_root))
        {
            ancs.push(anc);
        }
        ancs.reverse();
        for anc in ancs {
            if !anc.exists() || canon_or_norm(anc).starts_with(&canon_root) {
                push_dir(anc.join(CLAUDE_DIR_NAME).join(SKILLS_SUBDIR_NAME));
                push_dir(anc.join(FLM_DIR_NAME).join(SKILLS_SUBDIR_NAME));
            }
        }
    }
    found
}

fn sanitize_rel_path(raw: &str) -> Option<PathBuf> {
    let t = raw.trim();
    let drive = t.as_bytes().get(1) == Some(&b':')
        && t.as_bytes().first().is_some_and(u8::is_ascii_alphabetic);
    if t.is_empty()
        || t.contains('\0')
        || Path::new(t).is_absolute()
        || t.starts_with(['/', '\\'])
        || drive
    {
        return None;
    }
    let mut clean = PathBuf::new();
    for seg in t.split(['/', '\\']).filter(|s| !s.is_empty() && *s != ".") {
        if seg == ".." {
            return None;
        }
        clean.push(seg);
    }
    Some(clean)
}

/// Parsed lifecycle `hooks` and `env` extracted from `.claude/settings.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClaudeSettingsHooksAndEnv {
    /// Converted strongly-typed lifecycle hooks.
    pub hooks: Vec<HookConfig>,
    /// Environment variable key-value overrides declared under `"env"`.
    pub env: BTreeMap<String, String>,
    /// Non-fatal warnings recorded for unknown events, unsupported hook types, or malformed JSON.
    pub warnings: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct RawClaudeSettings {
    hooks: BTreeMap<String, Vec<RawClaudeMatcherGroup>>,
    env: BTreeMap<String, String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct RawClaudeMatcherGroup {
    matcher: Option<String>,
    hooks: Vec<RawClaudeHookAction>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawClaudeTimeout {
    Seconds(u64),
    Text(String),
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct RawClaudeHookAction {
    #[serde(rename = "type")]
    kind: String,
    command: Option<String>,
    url: Option<String>,
    headers: BTreeMap<String, String>,
    #[serde(alias = "allowedEnvVars")]
    allowed_env_vars: Vec<String>,
    prompt: Option<String>,
    model: Option<String>,
    #[serde(alias = "maxSteps")]
    max_steps: Option<u32>,
    name: Option<String>,
    timeout: Option<RawClaudeTimeout>,
    #[serde(alias = "onError")]
    on_error: Option<HookErrorPolicy>,
}

fn parse_hook_event_name(raw: &str) -> Option<HookEventName> {
    use HookEventName as E;
    match raw.trim() {
        "SessionStart" | "session_start" => Some(E::SessionStart),
        "UserPromptSubmit" | "user_prompt_submit" => Some(E::UserPromptSubmit),
        "PreModelRequest" | "pre_model_request" => Some(E::PreModelRequest),
        "PostModelResponse" | "post_model_response" => Some(E::PostModelResponse),
        "PreToolUse" | "pre_tool_use" => Some(E::PreToolUse),
        "PostToolUse" | "post_tool_use" => Some(E::PostToolUse),
        "PostToolUseFailure" | "post_tool_use_failure" => Some(E::PostToolUseFailure),
        "PermissionRequest" | "permission_request" => Some(E::PermissionRequest),
        "InstructionsLoaded" | "instructions_loaded" => Some(E::InstructionsLoaded),
        "SubagentStart" | "subagent_start" => Some(E::SubagentStart),
        "SubagentStop" | "subagent_stop" => Some(E::SubagentStop),
        "WorktreeCreate" | "worktree_create" => Some(E::WorktreeCreate),
        "WorktreeRemove" | "worktree_remove" => Some(E::WorktreeRemove),
        "ConfigChange" | "config_change" => Some(E::ConfigChange),
        "TurnEnd" | "turn_end" => Some(E::TurnEnd),
        "PreCompact" | "pre_compact" => Some(E::PreCompact),
        "Notification" | "notification" => Some(E::Notification),
        "Stop" | "stop" => Some(E::Stop),
        "SessionEnd" | "session_end" => Some(E::SessionEnd),
        _ => None,
    }
}

fn build_hook_matcher(event: HookEventName, raw: Option<&str>) -> HookMatcherConfig {
    let mut cfg = HookMatcherConfig::default();
    if let Some(m) = raw.map(str::trim).filter(|s| !s.is_empty()) {
        if matches!(
            event,
            HookEventName::SubagentStart | HookEventName::SubagentStop
        ) {
            cfg.subagent_role = Some(m.to_owned());
        } else {
            cfg.tool = Some(m.to_owned());
        }
    }
    cfg
}

fn req_str(opt: Option<String>, ev: &str, field: &str) -> Result<String, String> {
    opt.filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("hook '{ev}' missing '{field}'"))
}

fn convert_hook_action(
    ev: &str,
    a: RawClaudeHookAction,
) -> Result<(HookKindConfig, Option<String>, HookErrorPolicy), String> {
    let timeout = match a.timeout {
        Some(RawClaudeTimeout::Seconds(n)) => Some(format!("{n}s")),
        Some(RawClaudeTimeout::Text(s)) => (!s.trim().is_empty()).then(|| s.trim().to_owned()),
        None => None,
    };
    let on_error = a.on_error.unwrap_or(HookErrorPolicy::FailTurn);
    let model = a.model.filter(|m| !m.trim().is_empty());
    let kind = match a.kind.trim().to_ascii_lowercase().as_str() {
        HOOK_TYPE_COMMAND => HookKindConfig::Command {
            command: req_str(a.command, ev, "command")?,
        },
        HOOK_TYPE_HTTP => HookKindConfig::Http {
            url: req_str(a.url, ev, "url")?,
            headers: a.headers.into_iter().collect(),
            allowed_env_vars: a.allowed_env_vars,
        },
        HOOK_TYPE_PROMPT => HookKindConfig::Prompt {
            prompt: req_str(a.prompt, ev, "prompt")?,
            model,
        },
        HOOK_TYPE_AGENT => HookKindConfig::Agent {
            prompt: req_str(a.prompt, ev, "prompt")?,
            model,
            max_steps: a.max_steps,
        },
        HOOK_TYPE_BUILTIN => HookKindConfig::Builtin {
            name: req_str(a.name, ev, "name")?,
        },
        other => return Err(format!("hook '{ev}' unsupported type '{other}'")),
    };
    Ok((kind, timeout, on_error))
}

/// Parses `.claude/settings.json` `hooks` and `env` sections using strongly-typed `serde` structs.
#[must_use]
pub fn parse_claude_settings_hooks_and_env(raw_json: &str) -> ClaudeSettingsHooksAndEnv {
    let mut out = ClaudeSettingsHooksAndEnv::default();
    let doc: RawClaudeSettings = match serde_json::from_str(raw_json) {
        Ok(parsed) => parsed,
        Err(err) => {
            tracing::warn!(error = %err, "failed to parse .claude/settings.json");
            out.warnings.push(format!("invalid settings.json: {err}"));
            return out;
        }
    };
    for (event_key, groups) in doc.hooks {
        let Some(event) = parse_hook_event_name(&event_key) else {
            out.warnings
                .push(format!("unknown hook event '{event_key}'"));
            continue;
        };
        for group in groups {
            let matcher = build_hook_matcher(event, group.matcher.as_deref());
            for action in group.hooks {
                match convert_hook_action(&event_key, action) {
                    Ok((kind, timeout, on_error)) => out.hooks.push(HookConfig {
                        event,
                        matcher: matcher.clone(),
                        kind,
                        timeout,
                        on_error,
                    }),
                    Err(warn) => out.warnings.push(warn),
                }
            }
        }
    }
    for (k, v) in doc.env {
        let t = k.trim();
        if t.is_empty() {
            out.warnings.push("empty env key".to_owned());
        } else {
            out.env.insert(t.to_owned(), v);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::{fs, path::Path};

    use super::{
        HookEventName, HookKindConfig, MAX_INSTRUCTION_IMPORT_DEPTH,
        discover_nested_and_global_skill_dirs, discover_path_scoped_rules_with_globals,
        filter_rules_for_touched_paths, parse_claude_settings_hooks_and_env,
        resolve_instruction_imports,
    };

    fn write_file(path: &Path, body: &str) {
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).expect("mkdir");
        }
        fs::write(path, body).expect("write");
    }

    #[test]
    fn instruction_imports_recursion_cycle_depth_escape_and_code_blocks() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let ws = tmp.path().join("workspace");
        write_file(&tmp.path().join("secret.md"), "OUTSIDE_SECRET");
        write_file(
            &ws.join("docs/a.md"),
            r"Alpha
@sub/b.md
",
        );
        write_file(
            &ws.join("docs/sub/b.md"),
            r"Beta
@../a.md
",
        );
        for lvl in 1..=MAX_INSTRUCTION_IMPORT_DEPTH {
            let next = lvl + 1;
            let body = format!(
                r"LEVEL_{lvl}
@d{next}.md
"
            );
            write_file(&ws.join(format!("chain/d{lvl}.md")), &body);
        }
        write_file(
            &ws.join(format!("chain/d{}.md", MAX_INSTRUCTION_IMPORT_DEPTH + 1)),
            "TOO_DEEP",
        );
        let raw = r"# Root
@./docs/a.md
@chain/d1.md
@../secret.md
```md
@./docs/a.md
```
Use `@../secret.md` inline.
";
        let claude_md = ws.join("CLAUDE.md");
        write_file(&claude_md, raw);

        let res = resolve_instruction_imports(raw, &claude_md, &ws);
        assert!(res.content.contains("Alpha") && res.content.contains("Beta"));
        assert!(res.content.contains("LEVEL_5") && !res.content.contains("TOO_DEEP"));
        assert!(!res.content.contains("OUTSIDE_SECRET"));
        assert!(res.content.contains(
            r"```md
@./docs/a.md
```"
        ));
        assert!(res.content.contains("Use `@../secret.md` inline."));
        assert!(res.skipped_warnings.iter().any(|w| w.contains("escapes")));
        assert!(res.skipped_warnings.iter().any(|w| w.contains("cycle")));
        assert!(res.skipped_warnings.iter().any(|w| w.contains("depth")));
    }

    #[test]
    fn path_scoped_rules_discover_and_filter_by_globs() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let (ws, home) = (tmp.path().join("repo"), tmp.path().join("home"));
        write_file(&home.join(".claude/rules/global.md"), "Global baseline.");
        write_file(
            &ws.join(".claude/rules/rust.md"),
            r#"---
description: Rust
paths:
  - "crates/**/*.rs"
---
Forbid unsafe."#,
        );
        write_file(
            &ws.join(".flm/rules/web.md"),
            r#"---
globs: "app/**/*.{ts,tsx}"
---
Use strict TS."#,
        );

        let rules = discover_path_scoped_rules_with_globals(&ws, &[home]);
        assert_eq!(rules.len(), 3);
        assert_eq!(filter_rules_for_touched_paths(&rules, &[]).len(), 1);
        let rust = filter_rules_for_touched_paths(&rules, &["crates/flm-config/src/lib.rs"]);
        assert_eq!(rust.len(), 2);
        assert!(rust.iter().any(|r| r.content.contains("Forbid unsafe")));
        assert!(!rust.iter().any(|r| r.content.contains("strict TS")));
        let ts = filter_rules_for_touched_paths(&rules, &["app/src/main.tsx"]);
        assert_eq!(ts.len(), 2);
        assert!(ts.iter().any(|r| r.content.contains("strict TS")));
    }

    #[test]
    fn discover_nested_and_global_skill_dirs_walks_ancestors_only() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let (home, ws) = (tmp.path().join("home"), tmp.path().join("mono"));
        let expected = [
            home.join(".flm/skills"),
            home.join(".claude/skills"),
            home.join(".agents/skills"),
            ws.join(".claude/skills"),
            ws.join("packages/.flm/skills"),
            ws.join("packages/web/.claude/skills"),
        ];
        let sibling_api = ws.join("packages/api/.claude/skills");
        for d in expected.iter().chain([&sibling_api]) {
            fs::create_dir_all(d).expect("mkdir");
        }
        write_file(&ws.join("packages/web/src/app.ts"), "export const x = 1;");

        let dirs = discover_nested_and_global_skill_dirs(
            &ws,
            &["packages/web/src/app.ts", "../escape/x.ts"],
            &[home],
        );
        for dir in &expected {
            assert!(dirs.contains(dir), "missing {}", dir.display());
        }
        assert!(!dirs.contains(&sibling_api));
    }

    #[test]
    fn parse_claude_settings_extracts_hooks_and_env() {
        let raw = r#"{
            "env": { "FLM_LOG": "debug", "API_MODE": "strict" },
            "hooks": {
                "PreToolUse": [{ "matcher": "Bash|Write", "hooks": [
                    { "type": "command", "command": "scripts/guard.sh", "timeout": 30 },
                    { "type": "http", "url": "https://hooks.example.com/a", "headers": { "X-Team": "sec" }, "allowedEnvVars": ["TOK"], "timeout": "15s" }
                ]}],
                "PostToolUseFailure": [{ "hooks": [{ "type": "prompt", "prompt": "Eval", "model": "fast" }] }],
                "SubagentStart": [{ "matcher": "Explore", "hooks": [{ "type": "agent", "prompt": "Check", "model": "v", "maxSteps": 6 }] }],
                "UnknownFutureEvent": []
            }
        }"#;
        let p = parse_claude_settings_hooks_and_env(raw);
        assert_eq!(p.env.get("FLM_LOG").map(String::as_str), Some("debug"));
        assert_eq!(p.env.get("API_MODE").map(String::as_str), Some("strict"));
        assert_eq!((p.hooks.len(), p.warnings.len()), (4, 1));
        assert_eq!(p.hooks[0].event, HookEventName::PostToolUseFailure);
        assert_eq!(
            p.hooks[0].kind,
            HookKindConfig::Prompt {
                prompt: "Eval".to_owned(),
                model: Some("fast".to_owned()),
            }
        );
        assert_eq!(p.hooks[1].event, HookEventName::PreToolUse);
        assert_eq!(p.hooks[1].matcher.tool.as_deref(), Some("Bash|Write"));
        assert_eq!(p.hooks[1].timeout.as_deref(), Some("30s"));
        assert_eq!(
            p.hooks[1].kind,
            HookKindConfig::Command {
                command: "scripts/guard.sh".to_owned(),
            }
        );
        assert_eq!(p.hooks[2].event, HookEventName::PreToolUse);
        assert_eq!(
            p.hooks[2].kind,
            HookKindConfig::Http {
                url: "https://hooks.example.com/a".to_owned(),
                headers: vec![("X-Team".to_owned(), "sec".to_owned())],
                allowed_env_vars: vec!["TOK".to_owned()],
            }
        );
        assert_eq!(p.hooks[3].event, HookEventName::SubagentStart);
        assert_eq!(p.hooks[3].matcher.subagent_role.as_deref(), Some("Explore"));
        assert_eq!(
            p.hooks[3].kind,
            HookKindConfig::Agent {
                prompt: "Check".to_owned(),
                model: Some("v".to_owned()),
                max_steps: Some(6),
            }
        );
    }
}
