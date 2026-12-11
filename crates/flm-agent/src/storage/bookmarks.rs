#![forbid(unsafe_code)]
//! Agent and user bookmarking system for preserving high-salience items across context compaction.
//!
//! Provides [`BookmarkStore`](crate::storage::bookmarks::BookmarkStore), [`BookmarkEntry`](crate::storage::bookmarks::BookmarkEntry), [`BookmarkKind`](crate::storage::bookmarks::BookmarkKind), and the built-in tools
//! `bookmark_add`, `bookmark_remove`, and `bookmark_list`.

use std::sync::{Arc, RwLock};

use serde::{Deserialize, Serialize};

use crate::{
    hardening::{TAG_PRESERVED_BOOKMARKS_CLOSE, TAG_PRESERVED_BOOKMARKS_OPEN},
    names::{TOOL_NAME_BOOKMARK_ADD, TOOL_NAME_BOOKMARK_LIST},
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
};

const DISPLAY_PREFIX_FILE: &str = "file:";
const DISPLAY_PREFIX_FINDING: &str = "finding:";
const DISPLAY_PREFIX_CONSTRAINT: &str = "constraint:";
const DISPLAY_PREFIX_TOOL: &str = "tool:";
const COLON_SEP: &str = ":";
const DASH_SEP: &str = "-";
const NEWLINE_STR: &str = "\n";
const BOOKMARK_ID_PREFIX: &str = "bm_";
const INITIAL_BOOKMARK_ID: u32 = 1;
const DEFAULT_TOOL_CREATED_TURN: u32 = 0;

const XML_ATTR_BOOKMARK_ID_OPEN: &str = "  <bookmark id=\"";
const XML_ATTR_KIND_OPEN: &str = "\" kind=\"";
const XML_ATTR_TITLE_OPEN: &str = "\" title=\"";
const XML_TAG_OPEN_END: &str = "\">";
const XML_CLOSE_BOOKMARK_LINE: &str = "</bookmark>\n";

const STATUS_BOOKMARKED_PRESERVATION: &str = "bookmarked_for_compaction_preservation";
const TOOL_SUMMARY_BOOKMARK_ADD: &str =
    "Bookmark important files, findings, or constraints to survive context compaction.";
const TOOL_NAME_BOOKMARK_REMOVE: &str = "bookmark_remove";
const TOOL_SUMMARY_BOOKMARK_REMOVE: &str = "Remove an obsolete bookmark by ID.";
const TOOL_SUMMARY_BOOKMARK_LIST: &str =
    "List all active bookmarks preserved across context compaction.";

/// Category of a bookmarked item in an agent or chat trajectory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BookmarkKind {
    /// A critical source file and optional 1-indexed line range.
    FileRange {
        /// File path relative to workspace root or absolute path.
        path: String,
        /// Optional starting line number (1-indexed).
        start_line: Option<u32>,
        /// Optional ending line number (1-indexed).
        end_line: Option<u32>,
    },
    /// A verified root cause, benchmark measurement, or key discovery.
    Finding {
        /// Category tag (e.g. "`root_cause`", "benchmark", "architecture").
        category: String,
    },
    /// A user-mandated constraint or architectural rule.
    Constraint {
        /// Origin of the constraint (e.g. "`user_prompt`", "spec").
        source: String,
    },
    /// A specific tool call output that must remain accessible.
    ToolOutput {
        /// Identifier of the tool call.
        tool_call_id: String,
        /// Name of the tool executed.
        tool_name: String,
    },
}

impl std::fmt::Display for BookmarkKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::FileRange {
                path,
                start_line: Some(s),
                end_line: Some(e),
            } => {
                f.write_str(DISPLAY_PREFIX_FILE)?;
                f.write_str(path)?;
                f.write_str(COLON_SEP)?;
                std::fmt::Display::fmt(s, f)?;
                f.write_str(DASH_SEP)?;
                std::fmt::Display::fmt(e, f)
            }
            Self::FileRange {
                path,
                start_line: Some(s),
                end_line: None,
            } => {
                f.write_str(DISPLAY_PREFIX_FILE)?;
                f.write_str(path)?;
                f.write_str(COLON_SEP)?;
                std::fmt::Display::fmt(s, f)
            }
            Self::FileRange { path, .. } => {
                f.write_str(DISPLAY_PREFIX_FILE)?;
                f.write_str(path)
            }
            Self::Finding { category } => {
                f.write_str(DISPLAY_PREFIX_FINDING)?;
                f.write_str(category)
            }
            Self::Constraint { source } => {
                f.write_str(DISPLAY_PREFIX_CONSTRAINT)?;
                f.write_str(source)
            }
            Self::ToolOutput { tool_name, .. } => {
                f.write_str(DISPLAY_PREFIX_TOOL)?;
                f.write_str(tool_name)
            }
        }
    }
}

/// A single bookmarked item preserved across context window compactions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BookmarkEntry {
    /// Stable bookmark identifier (e.g. `bm_1`).
    pub id: String,
    /// Kind of bookmark.
    pub kind: BookmarkKind,
    /// Concise human-readable title.
    pub title: String,
    /// Salient excerpt, code snippet, invariant, or summary note.
    pub content: String,
    /// Turn number when the bookmark was created.
    pub created_at_turn: u32,
}

/// Thread-safe store of active bookmarks for an agent or conversation session.
#[derive(Debug, Clone, Default)]
pub struct BookmarkStore {
    entries: Arc<RwLock<Vec<BookmarkEntry>>>,
    next_id: Arc<RwLock<u32>>,
}

impl BookmarkStore {
    /// Creates a new empty `BookmarkStore`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Arc::new(RwLock::new(Vec::new())),
            next_id: Arc::new(RwLock::new(INITIAL_BOOKMARK_ID)),
        }
    }

    /// Adds a new bookmark entry and returns its assigned ID.
    pub fn add(
        &self,
        kind: BookmarkKind,
        title: impl Into<String>,
        content: impl Into<String>,
        created_at_turn: u32,
    ) -> BookmarkEntry {
        let mut id_guard = match self.next_id.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let id = format!("{BOOKMARK_ID_PREFIX}{}", *id_guard);
        *id_guard = id_guard.saturating_add(1);
        drop(id_guard);

        let raw_title = title.into();
        let raw_content = content.into();
        let entry = BookmarkEntry {
            id,
            kind,
            title: md_tmpl::strip_invisible_str(&raw_title).into_owned(),
            content: md_tmpl::strip_invisible_str(&raw_content).into_owned(),
            created_at_turn,
        };

        let mut guard = match self.entries.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.push(entry.clone());
        entry
    }

    /// Removes a bookmark by ID, returning `true` if found and removed.
    #[must_use]
    pub fn remove(&self, id: &str) -> bool {
        let mut guard = match self.entries.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let before = guard.len();
        guard.retain(|e| e.id != id);
        guard.len() < before
    }

    /// Returns a snapshot list of all active bookmarks.
    #[must_use]
    pub fn list(&self) -> Vec<BookmarkEntry> {
        let guard = match self.entries.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clone()
    }

    /// Returns the number of active bookmarks.
    #[must_use]
    pub fn len(&self) -> usize {
        let guard = match self.entries.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.len()
    }

    /// Returns `true` if there are no active bookmarks.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clears all bookmarks.
    pub fn clear(&self) {
        let mut guard = match self.entries.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clear();
    }

    /// Returns `true` if the given tool call ID is referenced by an active `ToolOutput` bookmark.
    #[must_use]
    pub fn is_tool_call_bookmarked(&self, tool_call_id: &str) -> bool {
        let guard = match self.entries.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.iter().any(|entry| {
            matches!(
                &entry.kind,
                BookmarkKind::ToolOutput {
                    tool_call_id: id,
                    ..
                } if id == tool_call_id
            )
        })
    }

    /// Formats all active bookmarks into a `<preserved_bookmarks>\n  <bookmark id="..." kind="..." title="...">...</bookmark>\n</preserved_bookmarks>` XML string (returns empty string if empty).
    #[must_use]
    pub fn format_xml_block(&self) -> String {
        let items = self.list();
        if items.is_empty() {
            return String::new();
        }

        let mut out = String::from(TAG_PRESERVED_BOOKMARKS_OPEN);
        out.push_str(NEWLINE_STR);
        for item in &items {
            let kind_label = match &item.kind {
                BookmarkKind::FileRange {
                    path,
                    start_line: Some(s),
                    end_line: Some(e),
                } => format!("{DISPLAY_PREFIX_FILE}{path}#L{s}-L{e}"),
                BookmarkKind::FileRange {
                    path,
                    start_line: Some(s),
                    end_line: None,
                } => format!("{DISPLAY_PREFIX_FILE}{path}#L{s}"),
                BookmarkKind::FileRange { path, .. } => format!("{DISPLAY_PREFIX_FILE}{path}"),
                BookmarkKind::Finding { category } => format!("{DISPLAY_PREFIX_FINDING}{category}"),
                BookmarkKind::Constraint { source } => {
                    format!("{DISPLAY_PREFIX_CONSTRAINT}{source}")
                }
                BookmarkKind::ToolOutput {
                    tool_name,
                    tool_call_id,
                } => format!("{DISPLAY_PREFIX_TOOL}{tool_name}({tool_call_id})"),
            };
            let safe_id = crate::hardening::escape_xml_attr(&item.id);
            let safe_kind = crate::hardening::escape_xml_attr(&kind_label);
            let safe_title = crate::hardening::escape_xml_attr(&item.title);
            let safe_content = crate::hardening::escape_xml_body(&item.content);
            out.push_str(XML_ATTR_BOOKMARK_ID_OPEN);
            out.push_str(&safe_id);
            out.push_str(XML_ATTR_KIND_OPEN);
            out.push_str(&safe_kind);
            out.push_str(XML_ATTR_TITLE_OPEN);
            out.push_str(&safe_title);
            out.push_str(XML_TAG_OPEN_END);
            out.push_str(&safe_content);
            out.push_str(XML_CLOSE_BOOKMARK_LINE);
        }
        out.push_str(TAG_PRESERVED_BOOKMARKS_CLOSE);
        out
    }

    /// Formats all active bookmarks into a structured XML block for context compaction preservation.
    #[must_use]
    pub fn format_for_compaction_summary(&self) -> String {
        let block = self.format_xml_block();
        if block.is_empty() {
            String::new()
        } else {
            format!("\n{block}\n")
        }
    }
}

/// Strongly typed arguments for the `bookmark_add` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BookmarkAddArgs {
    /// Kind of bookmark (`file_range`, `finding`, `constraint`, or `tool_output`).
    pub kind: BookmarkKind,
    /// Short human-readable title summarizing the bookmark.
    pub title: String,
    /// Detailed content, code snippet, line numbers, or finding to preserve across compaction.
    pub content: String,
}

/// Strongly typed result for `bookmark_add`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BookmarkAddResult {
    /// Assigned bookmark ID.
    pub id: String,
    /// Total active bookmarks count.
    pub total_bookmarks: usize,
    /// Status string.
    pub status: String,
}

/// Tool allowing the agent to bookmark important files, findings, or constraints so they survive compaction.
#[derive(Debug, Clone)]
pub struct BookmarkAddTool {
    spec: ToolSpec,
    store: BookmarkStore,
}

impl BookmarkAddTool {
    /// Creates a new `BookmarkAddTool` backed by the given [`BookmarkStore`].
    #[must_use]
    pub fn new(store: BookmarkStore) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_bookmark_add_description());
        Self { spec, store }
    }
}

crate::impl_rust_tool_for!(
    BookmarkAddTool,
    BookmarkAddArgs,
    TOOL_NAME_BOOKMARK_ADD,
    TOOL_SUMMARY_BOOKMARK_ADD,
    crate::prompts::render_tool_bookmark_add_description
);

impl Tool for BookmarkAddTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn tool_provenance(&self) -> llm_tool::ToolProvenance {
        llm_tool::ToolProvenance::WorkspaceLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed = BookmarkAddArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
            name: self.name().clone(),
            reason: format!("invalid arguments for {TOOL_NAME_BOOKMARK_ADD}: {err}"),
        })?;

        let entry = self.store.add(
            parsed.kind,
            parsed.title,
            parsed.content,
            DEFAULT_TOOL_CREATED_TURN,
        );
        let res = BookmarkAddResult {
            id: entry.id,
            total_bookmarks: self.store.len(),
            status: STATUS_BOOKMARKED_PRESERVATION.to_owned(),
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing {TOOL_NAME_BOOKMARK_ADD} result: {err}"),
        })
    }
}

/// Strongly typed arguments for `bookmark_remove`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BookmarkRemoveArgs {
    /// Bookmark identifier to remove (e.g. `bm_1`).
    pub id: String,
}

/// Strongly typed result for `bookmark_remove`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BookmarkRemoveResult {
    /// Bookmark identifier.
    pub id: String,
    /// Whether the bookmark was found and removed.
    pub removed: bool,
    /// Remaining active bookmarks count.
    pub remaining_bookmarks: usize,
}

/// Tool allowing the agent to remove an obsolete bookmark.
#[derive(Debug, Clone)]
pub struct BookmarkRemoveTool {
    spec: ToolSpec,
    store: BookmarkStore,
}

impl BookmarkRemoveTool {
    /// Creates a new `BookmarkRemoveTool` backed by the given [`BookmarkStore`].
    #[must_use]
    pub fn new(store: BookmarkStore) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_bookmark_remove_description(),
        );
        Self { spec, store }
    }
}

crate::impl_rust_tool_for!(
    BookmarkRemoveTool,
    BookmarkRemoveArgs,
    TOOL_NAME_BOOKMARK_REMOVE,
    TOOL_SUMMARY_BOOKMARK_REMOVE,
    crate::prompts::render_tool_bookmark_remove_description
);

impl Tool for BookmarkRemoveTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn tool_provenance(&self) -> llm_tool::ToolProvenance {
        llm_tool::ToolProvenance::WorkspaceLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed =
            BookmarkRemoveArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid arguments for {TOOL_NAME_BOOKMARK_REMOVE}: {err}"),
            })?;

        let removed = self.store.remove(&parsed.id);
        let res = BookmarkRemoveResult {
            id: parsed.id,
            removed,
            remaining_bookmarks: self.store.len(),
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing {TOOL_NAME_BOOKMARK_REMOVE} result: {err}"),
        })
    }
}

/// Strongly typed arguments for `bookmark_list`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BookmarkListArgs {}

/// Strongly typed result for `bookmark_list`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BookmarkListResult {
    /// Total active bookmarks count.
    pub count: usize,
    /// Active bookmark entries.
    pub bookmarks: Vec<BookmarkEntry>,
}

/// Tool allowing the agent to list all active bookmarks.
#[derive(Debug, Clone)]
pub struct BookmarkListTool {
    spec: ToolSpec,
    store: BookmarkStore,
}

impl BookmarkListTool {
    /// Creates a new `BookmarkListTool` backed by the given [`BookmarkStore`].
    #[must_use]
    pub fn new(store: BookmarkStore) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_bookmark_list_description(),
        );
        Self { spec, store }
    }
}

crate::impl_rust_tool_for!(
    BookmarkListTool,
    BookmarkListArgs,
    TOOL_NAME_BOOKMARK_LIST,
    TOOL_SUMMARY_BOOKMARK_LIST,
    crate::prompts::render_tool_bookmark_list_description
);

impl Tool for BookmarkListTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn tool_provenance(&self) -> llm_tool::ToolProvenance {
        llm_tool::ToolProvenance::WorkspaceLocal
    }

    fn execute_sync(&self, _args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        let bookmarks = self.store.list();
        let res = BookmarkListResult {
            count: bookmarks.len(),
            bookmarks,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing {TOOL_NAME_BOOKMARK_LIST} result: {err}"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bookmark_store_crud_and_xml_formatting() {
        let store = BookmarkStore::new();
        assert!(store.is_empty());
        assert_eq!(store.format_xml_block(), "");

        let bm1 = store.add(
            BookmarkKind::FileRange {
                path: "src/main.rs".to_owned(),
                start_line: Some(10),
                end_line: Some(25),
            },
            "Entry point",
            "fn main() { ... }",
            1,
        );
        assert_eq!(bm1.id, "bm_1");

        let bm2 = store.add(
            BookmarkKind::ToolOutput {
                tool_call_id: "call_42".to_owned(),
                tool_name: "shell".to_owned(),
            },
            "Benchmark baseline",
            "throughput: 142 tok/s",
            2,
        );
        assert_eq!(bm2.id, "bm_2");
        assert!(store.is_tool_call_bookmarked("call_42"));
        assert!(!store.is_tool_call_bookmarked("call_99"));

        let xml = store.format_xml_block();
        assert!(xml.starts_with("<preserved_bookmarks>\n"));
        assert!(xml.ends_with("</preserved_bookmarks>"));
        assert!(xml.contains(
            "  <bookmark id=\"bm_1\" kind=\"file:src/main.rs#L10-L25\" title=\"Entry point\">fn main() { ... }</bookmark>"
        ));
        assert!(xml.contains(
            "  <bookmark id=\"bm_2\" kind=\"tool:shell(call_42)\" title=\"Benchmark baseline\">throughput: 142 tok/s</bookmark>"
        ));

        assert!(store.remove("bm_1"));
        assert!(!store.remove("bm_999"));
        assert_eq!(store.len(), 1);
    }

    #[test]
    fn test_bookmark_tools_execution() {
        let store = BookmarkStore::new();
        let add_tool = BookmarkAddTool::new(store.clone());
        let list_tool = BookmarkListTool::new(store.clone());
        let remove_tool = BookmarkRemoveTool::new(store.clone());

        let add_args = serde_json::json!({
            "kind": {
                "kind": "finding",
                "category": "root_cause"
            },
            "title": "Memory leak in buffer pool",
            "content": "Arena was not reset on early return"
        });
        let add_res_val = add_tool
            .execute_sync(&add_args)
            .expect("bookmark_add should succeed");
        let add_res: BookmarkAddResult =
            serde_json::from_value(add_res_val).expect("deserialize BookmarkAddResult");
        assert_eq!(add_res.id, "bm_1");
        assert_eq!(add_res.total_bookmarks, 1);

        let list_res_val = list_tool
            .execute_sync(&serde_json::json!({}))
            .expect("bookmark_list should succeed");
        let list_res: BookmarkListResult =
            serde_json::from_value(list_res_val).expect("deserialize BookmarkListResult");
        assert_eq!(list_res.count, 1);
        assert_eq!(
            list_res.bookmarks.first().map(|b| b.title.as_str()),
            Some("Memory leak in buffer pool")
        );

        let rm_res_val = remove_tool
            .execute_sync(&serde_json::json!({ "id": "bm_1" }))
            .expect("bookmark_remove should succeed");
        let rm_res: BookmarkRemoveResult =
            serde_json::from_value(rm_res_val).expect("deserialize BookmarkRemoveResult");
        assert!(rm_res.removed);
        assert_eq!(rm_res.remaining_bookmarks, 0);
        assert!(store.is_empty());
    }
}
