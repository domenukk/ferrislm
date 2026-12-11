//! Ripgrep (`rg`), recursive regex `grep`, fast file discovery (`fd`), walk budgets,
//! and middle-elided output capping (`<N bytes omitted>`) for `flm-box`.

use std::fmt::Write as _;

use regex::{Regex, RegexBuilder};

use crate::{
    applets_fs::{glob_matches_public, parse_decimal_usize},
    vfs::{
        BoxEnv, BoxError, BoxVfs, CommandOutput, EXIT_CODE_ERROR, EXIT_CODE_SUCCESS, VfsNodeKind,
        current_unix_timestamp_ms,
    },
};

/// Heavy build, vendor, and VCS directories skipped by default during recursive walks.
pub const IGNORED_WALK_DIRS: &[&str] = &[
    ".git",
    ".jj",
    ".hg",
    ".svn",
    ".ferrislm",
    "target",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".next",
    "dist",
    "build",
    "bazel-out",
    "bazel-bin",
    "bazel-testlogs",
];

/// Maximum file size (10 MiB) scanned by `rg` / `grep -r`.
pub const MAX_SEARCHABLE_FILE_BYTES: u64 = 10 * 1024 * 1024;

/// Number of leading bytes inspected to classify a file as binary.
const BINARY_PROBE_LEN: usize = 4096;

/// Elides the middle of `text` when `text.len > max_bytes`, preserving both the head
/// and the tail of the output along with an explicit `<N bytes (M lines) omitted>` marker.
#[must_use]
pub fn elide_middle_output(text: &str, max_bytes: usize) -> (String, bool, usize) {
    if max_bytes == 0 || text.len() <= max_bytes {
        return (text.to_owned(), false, 0);
    }

    let half = max_bytes >> 1;
    let quarter = half >> 1;
    let mut head_end = half;
    while head_end > 0 && !text.is_char_boundary(head_end) {
        head_end = head_end.saturating_sub(1);
    }
    if let Some(prefix) = text.get(..head_end)
        && let Some(nl_pos) = prefix.rfind('\n')
        && nl_pos > quarter
    {
        head_end = nl_pos;
    }

    let mut tail_start = text.len().saturating_sub(half);
    while tail_start < text.len() && !text.is_char_boundary(tail_start) {
        tail_start = tail_start.saturating_add(1);
    }
    if let Some(suffix) = text.get(tail_start..)
        && let Some(nl_offset) = suffix.find('\n')
        && nl_offset < quarter
    {
        tail_start = tail_start.saturating_add(nl_offset).saturating_add(1);
    }

    if head_end >= tail_start {
        return (text.to_owned(), false, 0);
    }

    let omitted_slice = text.get(head_end..tail_start).unwrap_or("");
    let omitted_bytes = omitted_slice.len();
    let omitted_lines = omitted_slice.lines().count();
    let head_part = text.get(..head_end).unwrap_or("");
    let tail_part = text.get(tail_start..).unwrap_or("");

    let mut out = String::with_capacity(max_bytes.saturating_add(160));
    out.push_str(head_part);
    if !head_part.ends_with('\n') {
        out.push('\n');
    }
    let _fmt = writeln!(
        out,
        "... <{omitted_bytes} bytes ({omitted_lines} lines) omitted from middle — narrow query, pipe to head/tail/rg, or use read_observation(ref=..., pattern=...)> ..."
    );
    out.push_str(tail_part);

    (out, true, omitted_bytes)
}

/// Enforces file-count and wall-clock runtime ceilings on recursive directory walks,
/// and skips symlinked directories/subrepos unless `follow_symlinks` is enabled.
#[derive(Debug, Clone)]
pub struct WalkBudget {
    /// Number of files visited so far.
    pub files_visited: usize,
    /// Maximum files allowed before stopping early.
    pub max_files: usize,
    /// Start timestamp in Unix milliseconds.
    pub started_ms: u64,
    /// Maximum duration in milliseconds before stopping early.
    pub max_duration_ms: u64,
    /// Whether to follow directory symlinks (`-L` / `--follow`).
    pub follow_symlinks: bool,
    /// Whether to include hidden dotfiles and dot-directories (`--hidden` / `-H`).
    pub include_hidden: bool,
    /// Populated when the walk stopped early due to hitting `max_files` or `max_duration_ms`.
    pub stopped_reason: Option<String>,
}

impl WalkBudget {
    /// Creates a new `WalkBudget` initialized from `env`.
    #[must_use]
    pub fn from_env(env: &BoxEnv, follow_symlinks: bool, include_hidden: bool) -> Self {
        Self {
            files_visited: 0,
            max_files: env.max_walk_files,
            started_ms: current_unix_timestamp_ms(),
            max_duration_ms: env.max_walk_duration_ms,
            follow_symlinks,
            include_hidden,
            stopped_reason: None,
        }
    }

    /// Returns `true` if the budget has already been exhausted.
    #[must_use]
    pub const fn is_exhausted(&self) -> bool {
        self.stopped_reason.is_some()
    }

    /// Checks whether `dir_path` (`basename`) should be skipped during recursive traversal.
    #[must_use]
    pub fn should_skip_dir(&self, vfs: &dyn BoxVfs, dir_path: &str, basename: &str) -> bool {
        if !self.include_hidden && basename.starts_with('.') && basename != "." && basename != ".."
        {
            return true;
        }
        if IGNORED_WALK_DIRS.contains(&basename) {
            return true;
        }
        if !self.follow_symlinks && vfs.is_symlink(dir_path) {
            return true;
        }
        false
    }

    /// Records one visited entry and returns `false` if the file-count or runtime ceiling is reached.
    pub fn tick_entry(&mut self) -> bool {
        if self.stopped_reason.is_some() {
            return false;
        }
        self.files_visited = self.files_visited.saturating_add(1);
        if self.files_visited > self.max_files {
            self.stopped_reason = Some(format!(
                "[walk stopped after reaching max file ceiling ({} files); narrow search path or file globs]",
                self.max_files
            ));
            return false;
        }
        let elapsed_ms = current_unix_timestamp_ms().saturating_sub(self.started_ms);
        if elapsed_ms >= self.max_duration_ms {
            self.stopped_reason = Some(format!(
                "[walk stopped after reaching max runtime ({elapsed_ms} ms >= {} ms); narrow search path or file globs]",
                self.max_duration_ms
            ));
            return false;
        }
        true
    }
}

fn is_binary_bytes(bytes: &[u8]) -> bool {
    let limit = bytes.len().min(BINARY_PROBE_LEN);
    bytes.get(..limit).is_some_and(|slice| slice.contains(&0))
}

fn matches_type_extension(file_name: &str, type_name: &str) -> bool {
    let exts: &[&str] = match type_name {
        "rust" | "rs" => &[".rs"],
        "py" | "python" => &[".py", ".pyi"],
        "ts" | "typescript" => &[".ts", ".tsx"],
        "js" | "javascript" => &[".js", ".jsx", ".mjs", ".cjs"],
        "json" => &[".json", ".jsonl"],
        "toml" => &[".toml"],
        "md" | "markdown" => &[".md", ".markdown"],
        "yaml" | "yml" => &[".yaml", ".yml"],
        "c" => &[".c", ".h"],
        "cpp" | "cxx" | "cc" => &[".cpp", ".cc", ".cxx", ".hpp", ".hh", ".h"],
        "go" => &[".go"],
        "dart" => &[".dart"],
        "sh" | "bash" | "zsh" => &[".sh", ".bash", ".zsh"],
        "html" => &[".html", ".htm"],
        "css" => &[".css", ".scss"],
        "sql" => &[".sql"],
        "xml" => &[".xml"],
        other => {
            let dot_ext = format!(".{other}");
            return file_name.ends_with(&dot_ext);
        }
    };
    exts.iter().any(|ext| file_name.ends_with(ext))
}

fn passes_globs_and_types(
    rel_path: &str,
    file_name: &str,
    include_globs: &[String],
    exclude_globs: &[String],
    include_types: &[String],
    exclude_types: &[String],
) -> bool {
    let matches_any_glob = |globs: &[String]| {
        globs
            .iter()
            .any(|g| glob_matches_public(g, file_name) || glob_matches_public(g, rel_path))
    };
    let matches_any_type =
        |types: &[String]| types.iter().any(|t| matches_type_extension(file_name, t));
    !matches_any_glob(exclude_globs)
        && !matches_any_type(exclude_types)
        && (include_globs.is_empty() || matches_any_glob(include_globs))
        && (include_types.is_empty() || matches_any_type(include_types))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CaseMode {
    Sensitive,
    Ignore,
    Smart,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FilenameMode {
    Auto,
    Always,
    Never,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputMode {
    Lines,
    FilesWithMatches,
    CountOnly,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct MatchFlags {
    fixed_strings: bool,
    word_regexp: bool,
    invert_match: bool,
}

#[derive(Debug, Clone)]
struct SearchConfig {
    applet_name: &'static str,
    patterns: Vec<String>,
    paths: Vec<String>,
    case_mode: CaseMode,
    match_flags: MatchFlags,
    line_number: Option<bool>,
    output_mode: OutputMode,
    filename_mode: FilenameMode,
    before_context: usize,
    after_context: usize,
    max_count: Option<usize>,
    include_globs: Vec<String>,
    exclude_globs: Vec<String>,
    include_types: Vec<String>,
    exclude_types: Vec<String>,
    recursive: bool,
    include_hidden: bool,
    follow_symlinks: bool,
    respect_ignore: bool,
}

impl SearchConfig {
    const fn new_rg() -> Self {
        Self {
            applet_name: "rg",
            patterns: Vec::new(),
            paths: Vec::new(),
            case_mode: CaseMode::Sensitive,
            match_flags: MatchFlags {
                fixed_strings: false,
                word_regexp: false,
                invert_match: false,
            },
            line_number: None,
            output_mode: OutputMode::Lines,
            filename_mode: FilenameMode::Auto,
            before_context: 0,
            after_context: 0,
            max_count: None,
            include_globs: Vec::new(),
            exclude_globs: Vec::new(),
            include_types: Vec::new(),
            exclude_types: Vec::new(),
            recursive: true,
            include_hidden: false,
            follow_symlinks: false,
            respect_ignore: true,
        }
    }

    fn new_grep() -> Self {
        Self {
            applet_name: "grep",
            recursive: false,
            respect_ignore: false,
            ..Self::new_rg()
        }
    }

    fn compile_matcher(&self) -> Result<Regex, BoxError> {
        if self.patterns.is_empty() {
            return Err(BoxError::InvalidArgument {
                applet: self.applet_name.to_owned(),
                detail: "missing search pattern".to_owned(),
            });
        }
        let combined = if self.match_flags.fixed_strings {
            let escaped: Vec<String> = self.patterns.iter().map(|p| regex::escape(p)).collect();
            escaped.join("|")
        } else {
            self.patterns.join("|")
        };
        let full_pattern = if self.match_flags.word_regexp {
            format!(r"\b(?:{combined})\b")
        } else {
            combined
        };
        let has_uppercase = self
            .patterns
            .iter()
            .any(|p| p.chars().any(char::is_uppercase));
        let case_insensitive = matches!(self.case_mode, CaseMode::Ignore)
            || (matches!(self.case_mode, CaseMode::Smart) && !has_uppercase);

        RegexBuilder::new(&full_pattern)
            .case_insensitive(case_insensitive)
            .build()
            .map_err(|err| BoxError::InvalidArgument {
                applet: self.applet_name.to_owned(),
                detail: format!("invalid regex '{full_pattern}': {err}"),
            })
    }
}

fn apply_search_flag(arg: &str, cfg: &mut SearchConfig) -> bool {
    if let Some(glob_str) = arg.strip_prefix("--include=") {
        cfg.include_globs.push(glob_str.to_owned());
        return true;
    }
    if let Some(glob_str) = arg.strip_prefix("--exclude=") {
        cfg.exclude_globs.push(glob_str.to_owned());
        return true;
    }
    if let Some(dir_str) = arg.strip_prefix("--exclude-dir=") {
        cfg.exclude_globs.push(format!("*{dir_str}*"));
        return true;
    }
    if arg.starts_with("--") {
        match arg {
            "--ignore-case" => cfg.case_mode = CaseMode::Ignore,
            "--case-sensitive" => cfg.case_mode = CaseMode::Sensitive,
            "--smart-case" => cfg.case_mode = CaseMode::Smart,
            "--fixed-strings" => cfg.match_flags.fixed_strings = true,
            "--word-regexp" => cfg.match_flags.word_regexp = true,
            "--invert-match" => cfg.match_flags.invert_match = true,
            "--line-number" => cfg.line_number = Some(true),
            "--no-line-number" => cfg.line_number = Some(false),
            "--files-with-matches" => cfg.output_mode = OutputMode::FilesWithMatches,
            "--count" => cfg.output_mode = OutputMode::CountOnly,
            "--no-filename" => cfg.filename_mode = FilenameMode::Never,
            "--with-filename" => cfg.filename_mode = FilenameMode::Always,
            "--recursive" => cfg.recursive = true,
            "--hidden" => cfg.include_hidden = true,
            "--follow" => cfg.follow_symlinks = true,
            "--no-ignore" | "--unrestricted" => cfg.respect_ignore = false,
            "--ignore" => cfg.respect_ignore = true,
            _ => {}
        }
        return true;
    }
    if arg.starts_with('-') && arg.len() > 1 {
        let mut u_count = 0usize;
        for ch in arg.chars().skip(1) {
            match ch {
                'i' => cfg.case_mode = CaseMode::Ignore,
                's' if cfg.applet_name == "rg" => cfg.case_mode = CaseMode::Sensitive,
                'S' => cfg.case_mode = CaseMode::Smart,
                'F' => cfg.match_flags.fixed_strings = true,
                'w' => cfg.match_flags.word_regexp = true,
                'v' => cfg.match_flags.invert_match = true,
                'n' => cfg.line_number = Some(true),
                'N' => cfg.line_number = Some(false),
                'l' => cfg.output_mode = OutputMode::FilesWithMatches,
                'c' => cfg.output_mode = OutputMode::CountOnly,
                'h' => cfg.filename_mode = FilenameMode::Never,
                'H' => cfg.filename_mode = FilenameMode::Always,
                'r' | 'R' => cfg.recursive = true,
                '.' => cfg.include_hidden = true,
                'L' => cfg.follow_symlinks = true,
                'u' if cfg.applet_name == "rg" => {
                    u_count += 1;
                    cfg.respect_ignore = false;
                    if u_count >= 2 {
                        cfg.include_hidden = true;
                    }
                }
                _ => {}
            }
        }
        return true;
    }
    false
}

fn require_flag_value<'a>(
    args: &'a [String],
    idx: usize,
    applet: &str,
    detail: &str,
) -> Result<&'a String, BoxError> {
    args.get(idx + 1).ok_or_else(|| BoxError::InvalidArgument {
        applet: applet.to_owned(),
        detail: detail.to_owned(),
    })
}

fn parse_search_args(args: &[String], mut cfg: SearchConfig) -> Result<SearchConfig, BoxError> {
    let mut idx = 0usize;
    let mut positional = Vec::new();
    let mut double_dash = false;

    while let Some(arg) = args.get(idx) {
        if double_dash {
            positional.push(arg.clone());
            idx += 1;
            continue;
        }
        if arg == "--" {
            double_dash = true;
            idx += 1;
            continue;
        }
        if arg == "-e" || arg == "--regexp" {
            let pat = require_flag_value(args, idx, cfg.applet_name, "missing pattern after -e")?;
            cfg.patterns.push(pat.clone());
            idx += 2;
            continue;
        }
        if arg == "-g" || arg == "--glob" {
            let glob_str =
                require_flag_value(args, idx, cfg.applet_name, "missing glob after -g/--glob")?;
            if let Some(neg) = glob_str.strip_prefix('!') {
                cfg.exclude_globs.push(neg.to_owned());
            } else {
                cfg.include_globs.push(glob_str.clone());
            }
            idx += 2;
            continue;
        }
        if arg == "-t" || arg == "--type" {
            let t = require_flag_value(args, idx, cfg.applet_name, "missing type after -t/--type")?;
            cfg.include_types.push(t.clone());
            idx += 2;
            continue;
        }
        if arg == "-T" || arg == "--type-not" {
            let t = require_flag_value(
                args,
                idx,
                cfg.applet_name,
                "missing type after -T/--type-not",
            )?;
            cfg.exclude_types.push(t.clone());
            idx += 2;
            continue;
        }
        if let Some(val) = args.get(idx + 1).and_then(|s| parse_decimal_usize(s)) {
            match arg.as_str() {
                "-A" | "--after-context" => cfg.after_context = val,
                "-B" | "--before-context" => cfg.before_context = val,
                "-C" | "--context" => {
                    cfg.before_context = val;
                    cfg.after_context = val;
                }
                "-m" | "--max-count" => cfg.max_count = Some(val),
                _ => {
                    if !apply_search_flag(arg, &mut cfg) {
                        positional.push(arg.clone());
                    }
                    idx += 1;
                    continue;
                }
            }
            idx += 2;
            continue;
        }
        if !apply_search_flag(arg, &mut cfg) {
            positional.push(arg.clone());
        }
        idx += 1;
    }

    if cfg.patterns.is_empty() {
        if let Some(first) = positional.first() {
            cfg.patterns.push(first.clone());
            cfg.paths.extend(positional.into_iter().skip(1));
        }
    } else {
        cfg.paths = positional;
    }

    Ok(cfg)
}

fn collect_target_files(
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    cfg: &SearchConfig,
    budget: &mut WalkBudget,
) -> Result<(Vec<(String, String)>, bool), BoxError> {
    let mut files = Vec::new();
    let search_paths = if cfg.paths.is_empty() {
        vec![".".to_owned()]
    } else {
        cfg.paths.clone()
    };

    let multiple_roots = search_paths.len() > 1;
    let mut searched_directory = false;

    for raw_target in &search_paths {
        if budget.is_exhausted() {
            break;
        }
        let resolved = env.resolve_path(raw_target)?;
        let meta = vfs.metadata(&resolved)?;
        if meta.kind == VfsNodeKind::Directory {
            searched_directory = true;
            if cfg.recursive {
                let root_ignore = cfg
                    .respect_ignore
                    .then(|| crate::vfs_ignore::load_root_vfs_ignore_matcher(vfs, &resolved));
                walk_collect_files(
                    vfs,
                    (&env.cwd, &resolved, &resolved),
                    root_ignore.as_ref(),
                    cfg,
                    budget,
                    &mut files,
                )?;
            }
        } else {
            let display_path = relative_display_path(&env.cwd, &resolved);
            files.push((resolved, display_path));
        }
    }

    let show_filename = match cfg.filename_mode {
        FilenameMode::Never => false,
        FilenameMode::Always => true,
        FilenameMode::Auto => searched_directory || multiple_roots || files.len() > 1,
    };

    Ok((files, show_filename))
}

fn relative_display_path(cwd: &str, canonical: &str) -> String {
    let prefix = if cwd == "/" {
        "/".to_owned()
    } else {
        format!("{cwd}/")
    };
    canonical
        .strip_prefix(&prefix)
        .unwrap_or(canonical)
        .to_owned()
}

fn walk_collect_files(
    vfs: &dyn BoxVfs,
    (cwd, root_dir, current_dir): (&str, &str, &str),
    parent_ignore: Option<&agent_vcs_core::IgnoreMatcher>,
    cfg: &SearchConfig,
    budget: &mut WalkBudget,
    out: &mut Vec<(String, String)>,
) -> Result<(), BoxError> {
    if budget.is_exhausted() {
        return Ok(());
    }
    let local_ignore = parent_ignore.map(|parent| {
        crate::vfs_ignore::extend_vfs_ignore_for_dir(parent, vfs, root_dir, current_dir)
    });
    let entries = match vfs.list_dir(current_dir) {
        Ok(list) => list,
        Err(err) => {
            tracing::debug!("flm-box rg: failed to list directory '{current_dir}': {err}");
            return Ok(());
        }
    };

    for entry in entries {
        if !budget.tick_entry() {
            break;
        }
        if entry.kind == VfsNodeKind::Directory {
            if budget.should_skip_dir(vfs, &entry.path, &entry.name) {
                continue;
            }
            if local_ignore.as_ref().is_some_and(|ig| {
                crate::vfs_ignore::is_ignored_in_vfs(ig, root_dir, &entry.path, true)
            }) {
                continue;
            }
            walk_collect_files(
                vfs,
                (cwd, root_dir, &entry.path),
                local_ignore.as_ref(),
                cfg,
                budget,
                out,
            )?;
        } else if entry.kind == VfsNodeKind::File {
            if !cfg.include_hidden && entry.name.starts_with('.') {
                continue;
            }
            if entry.size_bytes > MAX_SEARCHABLE_FILE_BYTES {
                continue;
            }
            if local_ignore.as_ref().is_some_and(|ig| {
                crate::vfs_ignore::is_ignored_in_vfs(ig, root_dir, &entry.path, false)
            }) {
                continue;
            }
            let display = relative_display_path(cwd, &entry.path);
            if passes_globs_and_types(
                &display,
                &entry.name,
                &cfg.include_globs,
                &cfg.exclude_globs,
                &cfg.include_types,
                &cfg.exclude_types,
            ) {
                out.push((entry.path, display));
            }
        }
    }
    Ok(())
}

fn execute_search(
    cfg: &SearchConfig,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let regex = cfg.compile_matcher()?;

    // Stdin search mode when paths are empty and either stdin is non-empty or recursive is false
    if cfg.paths.is_empty() && (!env.stdin.is_empty() || !cfg.recursive) {
        let show_ln = matches!(cfg.line_number, Some(true));
        return Ok(search_single_buffer(
            &env.stdin,
            None,
            &regex,
            cfg,
            show_ln,
            env.max_output_bytes,
        ));
    }

    let mut budget = WalkBudget::from_env(env, cfg.follow_symlinks, cfg.include_hidden);
    let (target_files, show_filename) = collect_target_files(vfs, env, cfg, &mut budget)?;
    let show_ln = cfg.line_number.unwrap_or(cfg.applet_name == "rg");

    let mut out_lines: Vec<String> = Vec::new();
    let mut total_matched_files = 0usize;

    for (canonical_path, display_path) in target_files {
        if search_file_matches(
            (&canonical_path, display_path),
            vfs,
            &regex,
            cfg,
            (show_filename, show_ln),
            &mut out_lines,
        ) {
            total_matched_files += 1;
        }
    }

    if let Some(reason) = budget.stopped_reason {
        out_lines.push(reason);
    }

    if total_matched_files == 0 && out_lines.is_empty() {
        return Ok(CommandOutput {
            stdout: String::new(),
            stderr: String::new(),
            exit_code: EXIT_CODE_ERROR,
        });
    }

    let joined = format!("{}\n", out_lines.join("\n"));
    let (capped, _, _) = elide_middle_output(&joined, env.max_output_bytes);
    Ok(CommandOutput {
        stdout: capped,
        stderr: String::new(),
        exit_code: if total_matched_files > 0 {
            EXIT_CODE_SUCCESS
        } else {
            EXIT_CODE_ERROR
        },
    })
}

fn search_file_matches(
    (canonical_path, display_path): (&str, String),
    vfs: &dyn BoxVfs,
    regex: &Regex,
    cfg: &SearchConfig,
    (show_filename, show_ln): (bool, bool),
    out_lines: &mut Vec<String>,
) -> bool {
    let raw_bytes = match vfs.read_file(canonical_path) {
        Ok(b) => b,
        Err(err) => {
            tracing::debug!("flm-box rg: skipping unreadable file '{canonical_path}': {err}");
            return false;
        }
    };
    if is_binary_bytes(&raw_bytes) {
        return false;
    }
    let Ok(text) = String::from_utf8(raw_bytes) else {
        return false;
    };

    let all_lines: Vec<&str> = text.lines().collect();
    let mut matched_indices: Vec<usize> = Vec::new();

    for (line_idx, &line_str) in all_lines.iter().enumerate() {
        let is_match = regex.is_match(line_str) != cfg.match_flags.invert_match;
        if is_match {
            matched_indices.push(line_idx);
            if let Some(max_c) = cfg.max_count
                && matched_indices.len() >= max_c
            {
                break;
            }
        }
    }

    if matched_indices.is_empty() {
        return false;
    }

    match cfg.output_mode {
        OutputMode::FilesWithMatches => {
            out_lines.push(display_path);
            return true;
        }
        OutputMode::CountOnly => {
            if show_filename {
                out_lines.push(format!("{display_path}:{}", matched_indices.len()));
            } else {
                out_lines.push(matched_indices.len().to_string());
            }
            return true;
        }
        OutputMode::Lines => {}
    }

    emit_lines_with_context(
        &all_lines,
        &matched_indices,
        show_filename.then_some(display_path.as_str()),
        show_ln,
        cfg.before_context,
        cfg.after_context,
        out_lines,
    );
    true
}

fn search_single_buffer(
    text: &str,
    file_label: Option<&str>,
    regex: &Regex,
    cfg: &SearchConfig,
    show_ln: bool,
    max_output_bytes: usize,
) -> CommandOutput {
    let all_lines: Vec<&str> = text.lines().collect();
    let mut matched_indices = Vec::new();
    for (idx, &line_str) in all_lines.iter().enumerate() {
        let is_match = regex.is_match(line_str) != cfg.match_flags.invert_match;
        if is_match {
            matched_indices.push(idx);
            if let Some(max_c) = cfg.max_count
                && matched_indices.len() >= max_c
            {
                break;
            }
        }
    }

    if matches!(cfg.output_mode, OutputMode::CountOnly) {
        let count = matched_indices.len();
        return CommandOutput {
            stdout: format!("{count}\n"),
            stderr: String::new(),
            exit_code: if count > 0 {
                EXIT_CODE_SUCCESS
            } else {
                EXIT_CODE_ERROR
            },
        };
    }

    if matched_indices.is_empty() {
        return CommandOutput {
            stdout: String::new(),
            stderr: String::new(),
            exit_code: EXIT_CODE_ERROR,
        };
    }

    let mut out_lines = Vec::new();
    emit_lines_with_context(
        &all_lines,
        &matched_indices,
        file_label,
        show_ln,
        cfg.before_context,
        cfg.after_context,
        &mut out_lines,
    );
    let joined = format!("{}\n", out_lines.join("\n"));
    let (capped, _, _) = elide_middle_output(&joined, max_output_bytes);
    CommandOutput::success(capped)
}

fn emit_lines_with_context(
    all_lines: &[&str],
    matched_indices: &[usize],
    file_label: Option<&str>,
    show_ln: bool,
    before_ctx: usize,
    after_ctx: usize,
    out_lines: &mut Vec<String>,
) {
    if before_ctx == 0 && after_ctx == 0 {
        for &idx in matched_indices {
            if let Some(&line_str) = all_lines.get(idx) {
                out_lines.push(format_match_line(
                    file_label,
                    show_ln,
                    idx + 1,
                    ':',
                    line_str,
                ));
            }
        }
        return;
    }

    let mut last_emitted: Option<usize> = None;
    for &match_idx in matched_indices {
        let start = match_idx.saturating_sub(before_ctx);
        let end = (match_idx + after_ctx + 1).min(all_lines.len());
        if let Some(prev) = last_emitted
            && start > prev + 1
        {
            out_lines.push("--".to_owned());
        }
        let from = last_emitted.map_or(start, |prev| start.max(prev + 1));
        for idx in from..end {
            if let Some(&line_str) = all_lines.get(idx) {
                let is_exact = matched_indices.contains(&idx);
                let sep = if is_exact { ':' } else { '-' };
                out_lines.push(format_match_line(
                    file_label,
                    show_ln,
                    idx + 1,
                    sep,
                    line_str,
                ));
            }
        }
        last_emitted = Some(end.saturating_sub(1));
    }
}

fn format_match_line(
    file_label: Option<&str>,
    show_ln: bool,
    line_num: usize,
    sep: char,
    content: &str,
) -> String {
    match (file_label, show_ln) {
        (Some(f), true) => format!("{f}{sep}{line_num}{sep}{content}"),
        (Some(f), false) => format!("{f}{sep}{content}"),
        (None, true) => format!("{line_num}{sep}{content}"),
        (None, false) => content.to_owned(),
    }
}

/// Executes the `rg` (ripgrep) applet over [`BoxVfs`].
///
/// # Errors
///
/// Returns [`BoxError`] if the regex pattern is invalid or VFS traversal fails.
pub fn applet_rg(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let cfg = parse_search_args(args, SearchConfig::new_rg())?;
    execute_search(&cfg, vfs, env)
}

/// Executes the enhanced `grep` applet (with `-r`/`-R`, `-E`, `-F`, `-w`, `-A`/`-B`/`-C`) over [`BoxVfs`].
///
/// # Errors
///
/// Returns [`BoxError`] if the regex pattern is invalid or VFS traversal fails.
pub fn applet_grep_enhanced(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let cfg = parse_search_args(args, SearchConfig::new_grep())?;
    execute_search(&cfg, vfs, env)
}

/// Executes the `fd` (`fdfind`) fast file discovery applet over [`BoxVfs`].
///
/// # Errors
///
/// Returns [`BoxError`] if the pattern is malformed or directory traversal fails.
pub fn applet_fd(
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let mut pattern: Option<String> = None;
    let mut search_paths: Vec<String> = Vec::new();
    let mut extensions: Vec<String> = Vec::new();
    let mut filter_kind: Option<VfsNodeKind> = None;
    let mut max_depth: Option<usize> = None;
    let mut include_hidden = false;
    let mut follow_symlinks = false;
    let mut respect_ignore = true;
    let mut use_glob = false;
    let mut fixed_strings = false;
    let mut ignore_case = true;
    let mut idx = 0usize;

    while let Some(arg) = args.get(idx) {
        if let Some(next_val) = args.get(idx + 1) {
            match arg.as_str() {
                "-e" | "--extension" => {
                    extensions.push(next_val.trim_start_matches('.').to_owned());
                    idx += 2;
                    continue;
                }
                "-t" | "--type" => {
                    filter_kind = match next_val.as_str() {
                        "f" | "file" => Some(VfsNodeKind::File),
                        "d" | "dir" | "directory" => Some(VfsNodeKind::Directory),
                        _ => None,
                    };
                    idx += 2;
                    continue;
                }
                "-d" | "--max-depth" => {
                    max_depth = parse_decimal_usize(next_val);
                    idx += 2;
                    continue;
                }
                _ => {}
            }
        }
        match arg.as_str() {
            "-H" | "--hidden" => include_hidden = true,
            "-L" | "--follow" => follow_symlinks = true,
            "-I" | "--no-ignore" | "-u" | "--unrestricted" => respect_ignore = false,
            "-g" | "--glob" => use_glob = true,
            "-F" | "--fixed-strings" => fixed_strings = true,
            "-s" | "--case-sensitive" => ignore_case = false,
            _ if !arg.starts_with('-') => {
                if pattern.is_none() {
                    pattern = Some(arg.clone());
                } else {
                    search_paths.push(arg.clone());
                }
            }
            _ => {}
        }
        idx += 1;
    }

    let compiled_regex =
        compile_fd_regex(pattern.as_deref(), use_glob, fixed_strings, ignore_case)?;
    if search_paths.is_empty() {
        search_paths.push(".".to_owned());
    }

    let mut budget = WalkBudget::from_env(env, follow_symlinks, include_hidden);
    let mut results = Vec::new();
    for sp in &search_paths {
        let root_canon = env.resolve_path(sp)?;
        let root_ignore = respect_ignore
            .then(|| crate::vfs_ignore::load_root_vfs_ignore_matcher(vfs, &root_canon));
        walk_fd_recursive(
            vfs,
            (&env.cwd, &root_canon, &root_canon, root_ignore.as_ref()),
            (0, max_depth),
            (pattern.as_deref(), use_glob, compiled_regex.as_ref()),
            (&extensions, filter_kind),
            &mut budget,
            &mut results,
        )?;
    }
    if let Some(reason) = budget.stopped_reason {
        results.push(reason);
    }

    let joined = if results.is_empty() {
        String::new()
    } else {
        format!("{}\n", results.join("\n"))
    };
    let (capped, _, _) = elide_middle_output(&joined, env.max_output_bytes);
    Ok(CommandOutput::success(capped))
}

fn compile_fd_regex(
    pattern: Option<&str>,
    use_glob: bool,
    fixed_strings: bool,
    ignore_case: bool,
) -> Result<Option<Regex>, BoxError> {
    let Some(pat) = pattern else {
        return Ok(None);
    };
    if use_glob {
        return Ok(None);
    }
    let raw = if fixed_strings {
        regex::escape(pat)
    } else {
        pat.to_owned()
    };
    RegexBuilder::new(&raw)
        .case_insensitive(ignore_case)
        .build()
        .map(Some)
        .map_err(|err| BoxError::InvalidArgument {
            applet: "fd".to_owned(),
            detail: format!("invalid regex '{pat}': {err}"),
        })
}

fn walk_fd_recursive(
    vfs: &dyn BoxVfs,
    (cwd, root_dir, current_dir, parent_ignore): (
        &str,
        &str,
        &str,
        Option<&agent_vcs_core::IgnoreMatcher>,
    ),
    (depth, max_depth): (usize, Option<usize>),
    (pattern, use_glob, compiled_regex): (Option<&str>, bool, Option<&Regex>),
    (extensions, filter_kind): (&[String], Option<VfsNodeKind>),
    budget: &mut WalkBudget,
    out: &mut Vec<String>,
) -> Result<(), BoxError> {
    if budget.is_exhausted() || max_depth.is_some_and(|max_d| depth >= max_d) {
        return Ok(());
    }
    let local_ignore = parent_ignore.map(|parent| {
        crate::vfs_ignore::extend_vfs_ignore_for_dir(parent, vfs, root_dir, current_dir)
    });
    let entries = match vfs.list_dir(current_dir) {
        Ok(list) => list,
        Err(err) => {
            tracing::debug!("flm-box fd: failed to list directory '{current_dir}': {err}");
            return Ok(());
        }
    };

    for entry in entries {
        if !budget.tick_entry() {
            break;
        }
        if !budget.include_hidden && entry.name.starts_with('.') {
            continue;
        }
        let is_dir = entry.kind == VfsNodeKind::Directory;
        if is_dir && budget.should_skip_dir(vfs, &entry.path, &entry.name) {
            continue;
        }
        if local_ignore.as_ref().is_some_and(|ig| {
            crate::vfs_ignore::is_ignored_in_vfs(ig, root_dir, &entry.path, is_dir)
        }) {
            continue;
        }

        let kind_ok = filter_kind.is_none_or(|k| k == entry.kind);
        let ext_ok = extensions.is_empty()
            || extensions
                .iter()
                .any(|ext| entry.name.ends_with(&format!(".{ext}")));
        let pat_ok = match (pattern, use_glob, compiled_regex) {
            (None, _, _) => true,
            (Some(pat), true, _) => glob_matches_public(pat, &entry.name),
            (_, false, Some(re)) => re.is_match(&entry.name),
            (Some(pat), false, None) => entry.name.contains(pat),
        };

        if kind_ok && ext_ok && pat_ok {
            out.push(relative_display_path(cwd, &entry.path));
        }

        if is_dir {
            walk_fd_recursive(
                vfs,
                (cwd, root_dir, &entry.path, local_ignore.as_ref()),
                (depth + 1, max_depth),
                (pattern, use_glob, compiled_regex),
                (extensions, filter_kind),
                budget,
                out,
            )?;
        }
    }
    Ok(())
}
