//! General-purpose rich artifacts taxonomy, versioned store, diffing, and envelope parsing.

use std::{
    collections::BTreeMap,
    fmt::{self, Display},
    str::FromStr,
};

use serde::{Deserialize, Serialize};

use crate::error::ChatError;

/// Exhaustive taxonomy of general-purpose and technical artifact kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    /// Long-form formatted text documents, essays, study guides, reports, recipes, and itineraries.
    Document,
    /// Interactive sortable/filterable spreadsheets, tabular data, and chart visualizations.
    DataSheet,
    /// Mindmaps, flowcharts, timelines, architecture diagrams rendered via Mermaid or SVG.
    VisualDiagram,
    /// Interactive study flashcard decks and self-test quizzes with score tracking.
    StudyDeck,
    /// Sandboxed interactive single-file HTML/CSS/JavaScript web applications and mini-apps.
    InteractiveWebApp,
    /// Syntax-highlighted code snippets, scripts, configurations, and multi-file modules.
    CodeSnippet,
}

impl ArtifactKind {
    /// Returns the canonical static wire/string identifier for this artifact kind.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Document => "document",
            Self::DataSheet => "data_sheet",
            Self::VisualDiagram => "visual_diagram",
            Self::StudyDeck => "study_deck",
            Self::InteractiveWebApp => "interactive_web_app",
            Self::CodeSnippet => "code_snippet",
        }
    }

    /// Human-readable display label.
    #[must_use]
    pub const fn display_name(&self) -> &'static str {
        match self {
            Self::Document => "Document",
            Self::DataSheet => "Data Sheet",
            Self::VisualDiagram => "Visual Diagram",
            Self::StudyDeck => "Study Deck",
            Self::InteractiveWebApp => "Web App",
            Self::CodeSnippet => "Code Snippet",
        }
    }

    /// Default file extension for export.
    #[must_use]
    pub const fn file_extension(&self) -> &'static str {
        match self {
            Self::Document => "md",
            Self::DataSheet => "csv",
            Self::VisualDiagram => "svg",
            Self::StudyDeck => "json",
            Self::InteractiveWebApp => "html",
            Self::CodeSnippet => "txt",
        }
    }

    /// Default MIME type for asset serving and export.
    #[must_use]
    pub const fn mime_type(&self) -> &'static str {
        match self {
            Self::Document => "text/markdown",
            Self::DataSheet => "text/csv",
            Self::VisualDiagram => "image/svg+xml",
            Self::StudyDeck => "application/json",
            Self::InteractiveWebApp => "text/html",
            Self::CodeSnippet => "text/plain",
        }
    }

    /// Icon identifier name for UI mapping.
    #[must_use]
    pub const fn icon_name(&self) -> &'static str {
        match self {
            Self::Document => "description",
            Self::DataSheet => "table_chart",
            Self::VisualDiagram => "schema",
            Self::StudyDeck => "quiz",
            Self::InteractiveWebApp => "widgets",
            Self::CodeSnippet => "code",
        }
    }

    /// Flexible parser accepting `snake_case`, kebab-case, `PascalCase`, or common aliases.
    #[must_use]
    pub fn parse_flexible(s: &str) -> Option<Self> {
        let normalized = s.trim().to_ascii_lowercase().replace(['-', '_', ' '], "");
        match normalized.as_str() {
            "document" | "doc" | "text" | "article" | "essay" => Some(Self::Document),
            "datasheet" | "sheet" | "table" | "spreadsheet" | "csv" | "grid" => {
                Some(Self::DataSheet)
            }
            "visualdiagram" | "diagram" | "mermaid" | "svg" | "chart" | "graph" | "mindmap" => {
                Some(Self::VisualDiagram)
            }
            "studydeck" | "deck" | "flashcards" | "flashcard" | "quiz" | "cards" => {
                Some(Self::StudyDeck)
            }
            "interactivewebapp" | "webapp" | "web" | "app" | "html" | "miniapp" => {
                Some(Self::InteractiveWebApp)
            }
            "codesnippet" | "code" | "snippet" | "script" => Some(Self::CodeSnippet),
            _ => None,
        }
    }
}

impl Display for ArtifactKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ArtifactKind {
    type Err = ChatError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_flexible(s).ok_or_else(|| ChatError::MalformedId {
            details: format!("unknown artifact kind '{s}'"),
        })
    }
}

/// An immutable version entry of an artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactVersion {
    /// 1-based version number (`1`, `2`, ...).
    pub version: u32,
    /// Complete snapshot content for this version.
    pub content: String,
    /// UTC timestamp in milliseconds when this version was created.
    pub created_at_ms: i64,
}

/// A versioned artifact document container holding full iteration history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactRecord {
    /// Unique identifier for this artifact within the conversation/project.
    pub id: String,
    /// Strongly-typed artifact kind discriminator.
    pub kind: ArtifactKind,
    /// User-visible title.
    pub title: String,
    /// Active version number selected for viewing / scrubbing.
    pub current_version: u32,
    /// Chronological list of all immutable versions (index 0 = v1).
    pub versions: Vec<ArtifactVersion>,
}

impl ArtifactRecord {
    /// Constructs a new artifact record initialized with version 1.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        kind: ArtifactKind,
        title: impl Into<String>,
        initial_content: impl Into<String>,
        timestamp_ms: i64,
    ) -> Self {
        let v1 = ArtifactVersion {
            version: 1,
            content: initial_content.into(),
            created_at_ms: timestamp_ms,
        };
        Self {
            id: id.into(),
            kind,
            title: title.into(),
            current_version: 1,
            versions: vec![v1],
        }
    }

    /// Appends a new immutable version and updates `current_version` to the new version.
    pub fn add_version(&mut self, content: impl Into<String>, timestamp_ms: i64) -> u32 {
        let len_u32 = u32::try_from(self.versions.len()).unwrap_or(u32::MAX.saturating_sub(1));
        let next_ver = len_u32.saturating_add(1);
        self.versions.push(ArtifactVersion {
            version: next_ver,
            content: content.into(),
            created_at_ms: timestamp_ms,
        });
        self.current_version = next_ver;
        next_ver
    }

    /// Retrieves an immutable reference to a specific 1-based version.
    #[must_use]
    pub fn get_version(&self, version: u32) -> Option<&ArtifactVersion> {
        let raw_idx = match usize::try_from(version) {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!("version index conversion error: {e}");
                return None;
            }
        };
        let idx = raw_idx.checked_sub(1)?;
        self.versions.get(idx)
    }

    /// Retrieves the latest chronological version.
    #[must_use]
    pub fn latest_version(&self) -> Option<&ArtifactVersion> {
        self.versions.last()
    }

    /// Retrieves the currently selected version entry.
    #[must_use]
    pub fn current_version_entry(&self) -> Option<&ArtifactVersion> {
        self.get_version(self.current_version)
    }

    /// Retrieves the content string of the currently active version.
    #[must_use]
    pub fn current_content(&self) -> &str {
        self.current_version_entry()
            .map_or("", |v| v.content.as_str())
    }

    /// Retrieves the content string of the latest version.
    #[must_use]
    pub fn latest_content(&self) -> &str {
        self.latest_version().map_or("", |v| v.content.as_str())
    }

    /// Sets the active scrubbed version pointer to `version`.
    ///
    /// # Errors
    /// Returns [`ChatError::MalformedId`] if `version` does not exist in history.
    pub fn scrub_to_version(&mut self, version: u32) -> Result<(), ChatError> {
        if self.get_version(version).is_none() {
            return Err(ChatError::MalformedId {
                details: format!(
                    "artifact '{}' has {} versions; version {} does not exist",
                    self.id,
                    self.versions.len(),
                    version
                ),
            });
        }
        self.current_version = version;
        Ok(())
    }

    /// Returns the total number of versions recorded.
    #[must_use]
    pub const fn version_count(&self) -> usize {
        self.versions.len()
    }

    /// Computes line-by-line diff between two recorded versions.
    ///
    /// # Errors
    /// Returns [`ChatError::MalformedId`] if either version is not found.
    pub fn diff_versions(&self, old_ver: u32, new_ver: u32) -> Result<ArtifactDiff, ChatError> {
        let old_v = self
            .get_version(old_ver)
            .ok_or_else(|| ChatError::MalformedId {
                details: format!("old version {old_ver} not found in artifact '{}'", self.id),
            })?;
        let new_v = self
            .get_version(new_ver)
            .ok_or_else(|| ChatError::MalformedId {
                details: format!("new version {new_ver} not found in artifact '{}'", self.id),
            })?;
        Ok(ArtifactDiff::compute(
            &old_v.content,
            &new_v.content,
            old_ver,
            new_ver,
        ))
    }

    /// Returns the sum of UTF-8 byte lengths across all recorded versions of this artifact.
    #[must_use]
    pub fn total_content_bytes(&self) -> u64 {
        self.versions
            .iter()
            .map(|v| match u64::try_from(v.content.len()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u64::MAX,
            })
            .fold(0u64, u64::saturating_add)
    }

    /// Prunes older intermediate versions so at most `max_versions` (`>= 1`) remain,
    /// always preserving the active `current_version` and the newest versions.
    ///
    /// Renumbers retained versions `1..=retained.len` and updates `current_version`
    /// accordingly. Returns `(removed_versions_count, freed_bytes)`.
    pub fn prune_old_versions(&mut self, max_versions: usize) -> (usize, u64) {
        let keep_cap = max_versions.max(1);
        if self.versions.len() <= keep_cap {
            return (0, 0);
        }

        let total = self.versions.len();
        let current_ver = self.current_version;
        let tail_start = total.saturating_sub(keep_cap);
        let current_in_tail = self
            .versions
            .get(tail_start..)
            .is_some_and(|tail| tail.iter().any(|v| v.version == current_ver));

        let mut retained = Vec::with_capacity(keep_cap);
        let mut removed_count = 0usize;
        let mut freed_bytes = 0u64;

        for (idx, ver) in self.versions.drain(..).enumerate() {
            let keep = if current_in_tail {
                idx >= tail_start
            } else {
                ver.version == current_ver || idx >= tail_start.saturating_add(1)
            };
            if keep {
                retained.push(ver);
            } else {
                removed_count = removed_count.saturating_add(1);
                let ver_bytes = match u64::try_from(ver.content.len()).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => u64::MAX,
                };
                freed_bytes = freed_bytes.saturating_add(ver_bytes);
            }
        }

        let max_u32 = match usize::try_from(u32::MAX).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => usize::MAX,
        };
        let mut new_current = 1u32;
        for (new_idx, ver) in retained.iter_mut().enumerate() {
            let new_ver = match u32::try_from(new_idx.saturating_add(1).min(max_u32)).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u32::MAX,
            };
            if ver.version == current_ver {
                new_current = new_ver;
            }
            ver.version = new_ver;
        }
        let retained_u32 = match u32::try_from(retained.len().min(max_u32)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        };
        if retained.is_empty() {
            new_current = 1;
        } else if new_current > retained_u32 {
            new_current = retained_u32.max(1);
        }

        self.versions = retained;
        self.current_version = new_current;
        (removed_count, freed_bytes)
    }
}

/// Classification of a single diff line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffKind {
    /// Line exists unchanged in both old and new versions.
    Unchanged,
    /// Line was inserted in the new version.
    Addition,
    /// Line was deleted from the old version.
    Deletion,
}

/// A line in a computed diff with source line coordinates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffLine {
    /// Whether this line was added, deleted, or unchanged.
    pub kind: DiffKind,
    /// Line text content.
    pub content: String,
    /// 1-based line number in the old version (if applicable).
    pub old_line_number: Option<u32>,
    /// 1-based line number in the new version (if applicable).
    pub new_line_number: Option<u32>,
}

/// A hunk containing contiguous changes surrounded by context lines.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffHunk {
    /// Starting line index in the old version.
    pub old_start: u32,
    /// Total lines spanned in old version.
    pub old_lines: u32,
    /// Starting line index in the new version.
    pub new_start: u32,
    /// Total lines spanned in new version.
    pub new_lines: u32,
    /// Individual diff lines within this hunk.
    pub lines: Vec<DiffLine>,
}

/// Complete diff representation comparing two versions of an artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactDiff {
    /// Baseline comparison version.
    pub old_version: u32,
    /// Target comparison version.
    pub new_version: u32,
    /// Linear sequence of all diff lines.
    pub lines: Vec<DiffLine>,
    /// Contextual hunks for unified view.
    pub hunks: Vec<DiffHunk>,
    /// Total lines added.
    pub additions_count: u32,
    /// Total lines deleted.
    pub deletions_count: u32,
}

impl ArtifactDiff {
    /// Computes a full line diff and hunk list comparing `old_content` to `new_content`.
    #[must_use]
    pub fn compute(
        old_content: &str,
        new_content: &str,
        old_version: u32,
        new_version: u32,
    ) -> Self {
        let old_lines: Vec<&str> = old_content.lines().collect();
        let new_lines: Vec<&str> = new_content.lines().collect();

        let diff_lines = compute_lcs_diff(&old_lines, &new_lines);
        let additions_count = to_u32_safe(
            diff_lines
                .iter()
                .filter(|l| l.kind == DiffKind::Addition)
                .count(),
        );
        let deletions_count = to_u32_safe(
            diff_lines
                .iter()
                .filter(|l| l.kind == DiffKind::Deletion)
                .count(),
        );
        let hunks = build_diff_hunks(&diff_lines, 3);

        Self {
            old_version,
            new_version,
            lines: diff_lines,
            hunks,
            additions_count,
            deletions_count,
        }
    }

    /// Formats this diff into standard unified diff string format.
    #[must_use]
    pub fn to_unified_diff(&self) -> String {
        use std::fmt::Write;
        let mut out = format!("--- v{}\n+++ v{}\n", self.old_version, self.new_version);
        for hunk in &self.hunks {
            if writeln!(
                out,
                "@@ -{},{} +{},{} @@",
                hunk.old_start, hunk.old_lines, hunk.new_start, hunk.new_lines
            )
            .is_err()
            {
                tracing::trace!("diff hunk write failed");
            }
            for line in &hunk.lines {
                match line.kind {
                    DiffKind::Unchanged => {
                        out.push(' ');
                        out.push_str(&line.content);
                        out.push('\n');
                    }
                    DiffKind::Addition => {
                        out.push('+');
                        out.push_str(&line.content);
                        out.push('\n');
                    }
                    DiffKind::Deletion => {
                        out.push('-');
                        out.push_str(&line.content);
                        out.push('\n');
                    }
                }
            }
        }
        out
    }
}

fn to_u32_safe(val: usize) -> u32 {
    match u32::try_from(val) {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!("index {val} exceeds u32 limit: {e}");
            0
        }
    }
}

fn compute_lcs_diff(old_lines: &[&str], new_lines: &[&str]) -> Vec<DiffLine> {
    let old_len = old_lines.len();
    let new_len = new_lines.len();
    let stride = new_len + 1;
    let mut dp = vec![0u32; (old_len + 1) * (new_len + 1)];

    let get_dp = |matrix: &[u32], row: usize, col: usize| -> u32 {
        match matrix.get(row * stride + col) {
            Some(&val) => val,
            None => 0,
        }
    };

    for row_idx in 0..old_len {
        for col_idx in 0..new_len {
            let old_item = match old_lines.get(row_idx) {
                Some(&line_str) => line_str,
                None => "",
            };
            let new_item = match new_lines.get(col_idx) {
                Some(&line_str) => line_str,
                None => "",
            };
            let cell_val = if old_item == new_item {
                get_dp(&dp, row_idx, col_idx).saturating_add(1)
            } else {
                get_dp(&dp, row_idx, col_idx + 1).max(get_dp(&dp, row_idx + 1, col_idx))
            };
            let next_idx = (row_idx + 1) * stride + (col_idx + 1);
            if let Some(cell) = dp.get_mut(next_idx) {
                *cell = cell_val;
            }
        }
    }

    let mut curr_row = old_len;
    let mut curr_col = new_len;
    let mut rev = Vec::with_capacity(old_len.saturating_add(new_len));

    while curr_row > 0 || curr_col > 0 {
        let old_item = if curr_row > 0 {
            old_lines.get(curr_row.saturating_sub(1)).copied()
        } else {
            None
        };
        let new_item = if curr_col > 0 {
            new_lines.get(curr_col.saturating_sub(1)).copied()
        } else {
            None
        };

        if let (Some(old_str), Some(new_str)) = (old_item, new_item)
            && old_str == new_str
        {
            rev.push(DiffLine {
                kind: DiffKind::Unchanged,
                content: (*old_str).to_owned(),
                old_line_number: Some(to_u32_safe(curr_row)),
                new_line_number: Some(to_u32_safe(curr_col)),
            });
            curr_row = curr_row.saturating_sub(1);
            curr_col = curr_col.saturating_sub(1);
        } else if curr_col > 0
            && (curr_row == 0
                || get_dp(&dp, curr_row, curr_col.saturating_sub(1))
                    >= get_dp(&dp, curr_row.saturating_sub(1), curr_col))
        {
            let content = match new_item {
                Some(line_str) => (*line_str).to_owned(),
                None => String::new(),
            };
            rev.push(DiffLine {
                kind: DiffKind::Addition,
                content,
                old_line_number: None,
                new_line_number: Some(to_u32_safe(curr_col)),
            });
            curr_col = curr_col.saturating_sub(1);
        } else if curr_row > 0 {
            let content = match old_item {
                Some(line_str) => (*line_str).to_owned(),
                None => String::new(),
            };
            rev.push(DiffLine {
                kind: DiffKind::Deletion,
                content,
                old_line_number: Some(to_u32_safe(curr_row)),
                new_line_number: None,
            });
            curr_row = curr_row.saturating_sub(1);
        } else {
            break;
        }
    }

    rev.reverse();
    rev
}

fn build_diff_hunks(lines: &[DiffLine], context: usize) -> Vec<DiffHunk> {
    if lines.is_empty() || lines.iter().all(|l| l.kind == DiffKind::Unchanged) {
        return Vec::new();
    }

    let mut change_indices = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        if line.kind != DiffKind::Unchanged {
            change_indices.push(idx);
        }
    }

    let mut groups: Vec<(usize, usize)> = Vec::new();
    for &idx in &change_indices {
        let start = idx.saturating_sub(context);
        let end = (idx + context + 1).min(lines.len());
        if let Some(last) = groups.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
            continue;
        }
        groups.push((start, end));
    }

    let mut hunks = Vec::with_capacity(groups.len());
    for (start, end) in groups {
        let Some(chunk) = lines.get(start..end) else {
            continue;
        };
        let old_start = chunk.iter().find_map(|l| l.old_line_number).unwrap_or(1);
        let new_start = chunk.iter().find_map(|l| l.new_line_number).unwrap_or(1);
        let old_lines = match u32::try_from(
            chunk
                .iter()
                .filter(|l| l.kind != DiffKind::Addition)
                .count(),
        ) {
            Ok(count) => count,
            Err(e) => {
                tracing::warn!("count exceeds u32: {e}");
                u32::MAX
            }
        };
        let new_lines = match u32::try_from(
            chunk
                .iter()
                .filter(|l| l.kind != DiffKind::Deletion)
                .count(),
        ) {
            Ok(count) => count,
            Err(e) => {
                tracing::warn!("count exceeds u32: {e}");
                u32::MAX
            }
        };

        hunks.push(DiffHunk {
            old_start,
            old_lines,
            new_start,
            new_lines,
            lines: chunk.to_vec(),
        });
    }
    hunks
}

/// Parsed metadata and content of an `<flm-artifact>` envelope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedArtifactEnvelope {
    /// Extracted artifact identifier.
    pub id: String,
    /// Parsed artifact kind.
    pub kind: ArtifactKind,
    /// Extracted title.
    pub title: String,
    /// Inner envelope payload content.
    pub content: String,
}

/// Scans text for `<flm-artifact ...>...</flm-artifact>` envelopes.
#[must_use]
pub fn parse_artifact_envelopes(text: &str) -> Vec<ParsedArtifactEnvelope> {
    const TAG_OPEN_PREFIX: &str = "<flm-artifact";
    const TAG_CLOSE: &str = "</flm-artifact>";

    let mut results = Vec::new();
    let mut search_idx = 0;

    while let Some(open_rel) = text[search_idx..].find(TAG_OPEN_PREFIX) {
        let open_idx = search_idx + open_rel;
        let rest = &text[open_idx..];
        let Some(tag_header_end) = rest.find('>') else {
            break;
        };

        let tag_header = &rest[..tag_header_end];
        let body_start = open_idx + tag_header_end + 1;

        let (body_end, next_search) = match text[body_start..].find(TAG_CLOSE) {
            Some(close_rel) => {
                let close_abs = body_start + close_rel;
                (close_abs, close_abs + TAG_CLOSE.len())
            }
            None => (text.len(), text.len()),
        };

        let body_content = text[body_start..body_end].trim().to_owned();
        let id = extract_xml_attr(tag_header, "id")
            .or_else(|| extract_xml_attr(tag_header, "identifier"))
            .unwrap_or_else(|| format!("art_{}", results.len() + 1));
        let kind_str = extract_xml_attr(tag_header, "kind")
            .or_else(|| extract_xml_attr(tag_header, "type"))
            .unwrap_or_else(|| "document".to_owned());
        let kind = ArtifactKind::parse_flexible(&kind_str).unwrap_or(ArtifactKind::Document);
        let title =
            extract_xml_attr(tag_header, "title").unwrap_or_else(|| kind.display_name().to_owned());

        results.push(ParsedArtifactEnvelope {
            id,
            kind,
            title,
            content: body_content,
        });

        search_idx = next_search;
    }

    results
}

fn extract_xml_attr(tag: &str, attr_name: &str) -> Option<String> {
    let pattern_double = format!("{attr_name}=\"");
    if let Some(pos) = tag.find(&pattern_double) {
        let val_start = pos + pattern_double.len();
        if let Some(end_rel) = tag[val_start..].find('"') {
            return Some(tag[val_start..val_start + end_rel].to_owned());
        }
    }

    let pattern_single = format!("{attr_name}='");
    if let Some(pos) = tag.find(&pattern_single) {
        let val_start = pos + pattern_single.len();
        if let Some(end_rel) = tag[val_start..].find('\'') {
            return Some(tag[val_start..val_start + end_rel].to_owned());
        }
    }
    None
}

/// An in-memory versioned artifact store container.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactStore {
    artifacts: BTreeMap<String, ArtifactRecord>,
}

impl ArtifactStore {
    /// Creates a new empty artifact store.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            artifacts: BTreeMap::new(),
        }
    }

    /// Inserts or replaces an artifact record.
    pub fn insert(&mut self, record: ArtifactRecord) -> Option<ArtifactRecord> {
        self.artifacts.insert(record.id.clone(), record)
    }

    /// Retrieves an artifact by identifier.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&ArtifactRecord> {
        self.artifacts.get(id)
    }

    /// Retrieves a mutable reference to an artifact by identifier.
    pub fn get_mut(&mut self, id: &str) -> Option<&mut ArtifactRecord> {
        self.artifacts.get_mut(id)
    }

    /// Upserts an artifact version: creates v1 if not present, otherwise appends version.
    pub fn upsert_version(
        &mut self,
        id: &str,
        kind: ArtifactKind,
        title: &str,
        content: &str,
        timestamp_ms: i64,
    ) -> &ArtifactRecord {
        let entry = self
            .artifacts
            .entry(id.to_owned())
            .or_insert_with(|| ArtifactRecord::new(id, kind, title, content, timestamp_ms));
        entry.kind = kind;
        if !title.is_empty() {
            title.clone_into(&mut entry.title);
        }
        let is_initial = entry.versions.len() == 1
            && entry.versions.first().is_some_and(|v| v.content == content);
        if !is_initial {
            entry.add_version(content, timestamp_ms);
        }
        entry
    }

    /// Scrubs the current version pointer for `id` to `version`.
    ///
    /// # Errors
    /// Returns [`ChatError::MalformedId`] if artifact or version does not exist.
    pub fn scrub_version(&mut self, id: &str, version: u32) -> Result<(), ChatError> {
        let record = self
            .artifacts
            .get_mut(id)
            .ok_or_else(|| ChatError::MalformedId {
                details: format!("artifact '{id}' not found in store"),
            })?;
        record.scrub_to_version(version)
    }

    /// Computes diff between two versions of an artifact in store.
    ///
    /// # Errors
    /// Returns [`ChatError::MalformedId`] if artifact or versions do not exist.
    pub fn diff(
        &self,
        id: &str,
        old_version: u32,
        new_version: u32,
    ) -> Result<ArtifactDiff, ChatError> {
        let record = self
            .artifacts
            .get(id)
            .ok_or_else(|| ChatError::MalformedId {
                details: format!("artifact '{id}' not found in store"),
            })?;
        record.diff_versions(old_version, new_version)
    }

    /// Returns a list of all artifact records in sorted key order.
    #[must_use]
    pub fn list(&self) -> Vec<&ArtifactRecord> {
        self.artifacts.values().collect()
    }

    /// Total number of distinct artifacts in the store.
    #[must_use]
    pub fn len(&self) -> usize {
        self.artifacts.len()
    }

    /// Returns true if no artifacts are recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.artifacts.is_empty()
    }

    /// Removes an artifact record by ID.
    pub fn remove(&mut self, id: &str) -> Option<ArtifactRecord> {
        self.artifacts.remove(id)
    }

    /// Clears all artifacts.
    pub fn clear(&mut self) {
        self.artifacts.clear();
    }

    /// Returns the total UTF-8 byte size across all artifacts and all versions in this store.
    #[must_use]
    pub fn total_content_bytes(&self) -> u64 {
        self.artifacts
            .values()
            .map(ArtifactRecord::total_content_bytes)
            .fold(0u64, u64::saturating_add)
    }

    /// Prunes older intermediate versions across every artifact in the store so at most
    /// `max_versions` (`>= 1`) remain per artifact.
    ///
    /// Returns `(total_removed_versions, total_freed_bytes)`.
    pub fn prune_old_versions(&mut self, max_versions: usize) -> (usize, u64) {
        let mut removed_total = 0usize;
        let mut freed_total = 0u64;
        for record in self.artifacts.values_mut() {
            let (removed, freed) = record.prune_old_versions(max_versions);
            removed_total = removed_total.saturating_add(removed);
            freed_total = freed_total.saturating_add(freed);
        }
        (removed_total, freed_total)
    }
}
