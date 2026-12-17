// verification-level: V5
//! Stable conversation tool set management for prefix cache reuse (`Track L153.A.2`).

use std::sync::atomic::AtomicBool;

use flm_agent::{
    ContentPart, Message, MessageId, MessageMeta, Role, ToolSpec,
    names::{
        TOOL_NAME_CALCULATOR, TOOL_NAME_EDIT_FILE, TOOL_NAME_FILE_READ, TOOL_NAME_FILE_WRITE,
        TOOL_NAME_LIST_DIR, TOOL_NAME_MULTIEDIT, TOOL_NAME_READ_FILE, TOOL_NAME_SHELL,
        TOOL_NAME_WEBVIEW_INSPECT, TOOL_NAME_WRITE_FILE,
    },
};

use crate::types::ConversationId;

/// Global flag for Gate R adversarial verification of stable conversation tool set (`L153.A.2`).
pub static FORCE_KEYWORD_RESELECTION_GATE_R: AtomicBool = AtomicBool::new(false);

/// Message ID prefix for dynamically appended tool definitions at message boundaries (`L153.A.2`).
pub const APPENDED_TOOL_MESSAGE_ID_PREFIX: &str = "appended_tool_turn_";

/// Appended tool specification added mid-conversation via explicit event (`L153.A.2`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AppendedToolSpec {
    /// Tool definition.
    pub spec: ToolSpec,
    /// Turn index at which the tool was explicitly enabled.
    pub turn_index: usize,
}

/// Stable tool set per conversation (`Track L153.A.2`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ConversationToolSet {
    /// Base tools resolved once on turn 1 from the agent profile and preset.
    pub base_tools: Vec<ToolSpec>,
    /// Tools dynamically added mid-conversation, appended at message boundaries.
    pub appended_tools: Vec<AppendedToolSpec>,
    /// Turn at which the base tool set was resolved.
    pub resolved_at_turn: usize,
}

impl ConversationToolSet {
    /// Creates a new stable conversation tool set from base tools.
    #[must_use]
    pub const fn new(base_tools: Vec<ToolSpec>, turn: usize) -> Self {
        Self {
            base_tools,
            appended_tools: Vec::new(),
            resolved_at_turn: turn,
        }
    }

    /// All active tools currently available (base tools plus dynamic additions).
    #[must_use]
    pub fn all_tools(&self) -> Vec<ToolSpec> {
        let mut out = self.base_tools.clone();
        for app in &self.appended_tools {
            if !out.iter().any(|t| t.name == app.spec.name) {
                out.push(app.spec.clone());
            }
        }
        out
    }

    /// Tools a local chat template renders in the `tools` block at the top of the prompt.
    ///
    /// Once the base set is resolved this is the base set alone: tools a later turn gains are
    /// announced at that turn's message boundary ([`inject_appended_tools_at_boundaries`]), so
    /// the rendered system block and the KV prefix of earlier turns stay reusable (`L173`).
    /// Until then (tools enabled before the base set was resolved) it is every active tool.
    #[must_use]
    pub fn rendered_local_tools(&self) -> Vec<ToolSpec> {
        if self.base_tools.is_empty() {
            self.all_tools()
        } else {
            self.base_tools.clone()
        }
    }

    /// Appends an explicitly enabled tool at a given turn index.
    pub fn append_tool(&mut self, spec: ToolSpec, turn: usize) {
        if !self.base_tools.iter().any(|t| t.name == spec.name)
            && !self.appended_tools.iter().any(|t| t.spec.name == spec.name)
        {
            self.appended_tools.push(AppendedToolSpec {
                spec,
                turn_index: turn,
            });
        }
    }

    /// Populates `base_tools` when no base tools have been frozen yet (either before turn 1
    /// resolved after pre-turn tool enablement, or on the first tool-bearing turn after a
    /// tool-less greeting/overview turn where `appended_tools` is also still empty).
    pub fn populate_unresolved_base_tools(
        &mut self,
        base_tools: Vec<ToolSpec>,
        resolved_at_turn: usize,
    ) {
        if self.base_tools.is_empty()
            && (self.resolved_at_turn == 0 || self.appended_tools.is_empty())
        {
            if !base_tools.is_empty() {
                self.appended_tools
                    .retain(|app| !base_tools.iter().any(|b| b.name == app.spec.name));
                self.base_tools = base_tools;
                self.resolved_at_turn = resolved_at_turn.max(1);
            } else if self.resolved_at_turn == 0 {
                self.resolved_at_turn = resolved_at_turn.max(1);
            }
        }
    }

    /// Canonicalizes and compacts every appended tool specification in place for a local backend
    /// without reordering `appended_tools` (`L178.C.1`).
    pub(crate) fn compact_appended_tools_for_local(&mut self) {
        for appended in &mut self.appended_tools {
            let slice = std::slice::from_mut(&mut appended.spec);
            canonicalize_tool_specs_for_prefix_cache(slice);
            super::local_schema::compact_tool_specs_for_local(slice);
        }
    }
}

/// Explicitly enable a tool for a conversation mid-stream at a given turn index (`L153.A.2`).
pub fn enable_conversation_tool(
    app: &crate::ChatApp,
    conversation_id: &ConversationId,
    tool: ToolSpec,
    turn: usize,
) {
    tracing::info!(%conversation_id, tool_name = %tool.name, turn, "explicit tool enablement");
    let mut guard = app
        .inner
        .runtime_persistence
        .conversation_tool_sets
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(set) = guard.get_mut(conversation_id) {
        set.append_tool(tool, turn);
    } else {
        let mut set = ConversationToolSet::new(Vec::new(), 0);
        set.append_tool(tool, turn);
        guard.insert(conversation_id.clone(), set);
    }
}

/// Formats compact tool directory block for an appended tool specification.
///
/// Carries the parameter schema too: a local chat template renders only the base tools in its
/// `tools` block, so this announcement is all the model sees of an appended tool (`L173`).
#[must_use]
pub fn format_appended_tool_announcement(tool: &ToolSpec) -> String {
    let safe_name = flm_agent::prompts::sanitize_prompt_interpolation(tool.name.as_str());
    let safe_desc = flm_agent::prompts::sanitize_prompt_interpolation(&tool.description);
    let params = tool.parameters.to_string();
    let safe_params = flm_agent::prompts::sanitize_prompt_interpolation(&params);
    format!("Additional tool available:\n- {safe_name}: {safe_desc}\n  parameters: {safe_params}\n")
}

/// Injects dynamically appended tools at turn message boundaries without rewriting the system block (`L153.A.2`).
pub fn inject_appended_tools_at_boundaries(
    messages: &mut Vec<Message>,
    appended_tools: &[AppendedToolSpec],
) {
    if appended_tools.is_empty() {
        return;
    }

    // Find the positions of user messages (boundaries)
    let mut user_indices: Vec<usize> = Vec::new();
    for (idx, msg) in messages.iter().enumerate() {
        if msg.role == Role::User {
            user_indices.push(idx);
        }
    }

    // For each appended tool, insert a notification message right before the user turn where it was enabled
    // Process in reverse turn order to keep earlier indices stable
    let mut sorted_tools = appended_tools.to_vec();
    sorted_tools.sort_by_key(|t| std::cmp::Reverse(t.turn_index));

    for tool in sorted_tools {
        let announcement = format_appended_tool_announcement(&tool.spec);
        let msg_id = format!(
            "{}{}{}{}",
            APPENDED_TOOL_MESSAGE_ID_PREFIX,
            tool.turn_index,
            crate::names::CHAR_UNDERSCORE,
            tool.spec.name.as_str()
        );

        // Check if already injected
        if messages.iter().any(|m| m.id.as_str() == msg_id) {
            continue;
        }

        // Determine target insertion index: before the turn_index-th user message, or at the end
        let target_idx = tool
            .turn_index
            .checked_sub(1)
            .and_then(|idx| user_indices.get(idx).copied())
            .unwrap_or(messages.len());

        messages.insert(
            target_idx,
            Message {
                id: MessageId::new(msg_id),
                role: Role::System,
                content: vec![ContentPart::Text(announcement)],
                meta: MessageMeta::default(),
            },
        );

        // Update user_indices after insertion
        for pos in &mut user_indices {
            if *pos >= target_idx {
                *pos = pos.saturating_add(1);
            }
        }
    }
}

const WEB_SURFACE_KEYWORDS: &[&str] = &[
    "webpage",
    "web page",
    "website",
    "html",
    "css",
    "typescript",
    "scss",
    "webview",
    "browser",
    "webserver",
    "web server",
    "http.server",
    "localhost",
    "127.0.0.1",
];

const SCHEDULE_INTENT_KEYWORDS: &[&str] = &["cron", "timer", "recurring", "remind me in "];

const SERVER_INTENT_KEYWORDS: &[&str] = &[
    "python",
    "server",
    "serve",
    "serving",
    "webserver",
    "web server",
    "http.server",
    "host",
    "port",
];

const VIEW_INTENT_KEYWORDS: &[&str] = &[
    "view",
    "inspect",
    "webview",
    "browser",
    "verify",
    "check",
    "test",
    "testing",
    "click",
    "clicking",
    "interact",
    "preview",
    "render",
    "rendered",
    "rendering",
    "screenshot",
];

const EDIT_INTENT_KEYWORDS: &[&str] = &["edit", "iterate", "update", "modify"];

const CODING_BUILD_INTENT_KEYWORDS: &[&str] = &[
    "build",
    "create",
    "make",
    "game",
    "app",
    "refactor",
    "fix",
    "implement",
    "script",
    "webpage",
    "site",
    "snake",
    "tetris",
    "component",
    "function",
    "test",
];

fn contains_ascii_word(haystack: &str, word: &str) -> bool {
    if word.is_empty() {
        return false;
    }
    let bytes = haystack.as_bytes();
    let wlen = word.len();
    for (idx, _) in haystack.match_indices(word) {
        let prev_ok = idx
            .checked_sub(1)
            .and_then(|p| bytes.get(p))
            .is_none_or(|b| !b.is_ascii_alphanumeric());
        let next_ok = bytes
            .get(idx + wlen)
            .is_none_or(|b| !b.is_ascii_alphanumeric());
        if prev_ok && next_ok {
            return true;
        }
    }
    false
}

/// Verbs that, together with the word `file` or a path-like token, ask for a file to be written
/// ("create a file named x.txt containing ...", "write site/index.html: ..."). Without them a
/// create-then-read request keeps only `file_read` in the two-tool local budget, and the model
/// cannot write at all.
const FILE_WRITE_INTENT_VERBS: [&str; 5] = ["write", "create", "make", "save", "build"];

/// Words that, in a web request, ask to look at a rendered page rather than write one. Only
/// these select `webview_inspect`: its schema is about 600 tokens, so on a two-tool local budget
/// it would displace a file tool and add about 25 s of prefill on a streamed 8B model without
/// helping a request that only writes files.
const WEBVIEW_INSPECTION_WORDS: &[&str] = &[
    "inspect",
    "dom",
    "console",
    "preview",
    "render",
    "rendered",
    "rendering",
    "accessibility",
    "webview",
    "browser",
    "browse",
    "test",
    "testing",
    "click",
    "clicking",
    "interact",
    "verify",
    "check",
    "screenshot",
];

/// `(canonical, alias)` pairs of file tools registered under two wire names.
const FILE_TOOL_ALIASES: [(&str, &str); 3] = [
    (TOOL_NAME_FILE_WRITE, TOOL_NAME_WRITE_FILE),
    (TOOL_NAME_FILE_READ, TOOL_NAME_READ_FILE),
    (TOOL_NAME_EDIT_FILE, TOOL_NAME_MULTIEDIT),
];

/// Longest extension (after the last `.`) a token may carry to count as a file name.
const MAX_PATH_EXTENSION_CHARS: usize = 5;

/// Characters stripped from both ends of a token before it is checked for a path shape.
const PATH_TOKEN_TRIM_CHARS: &[char] = &[
    '.', ',', ':', ';', '!', '?', '"', '\'', '`', '(', ')', '[', ']',
];

/// `true` when `query` names a file: a token with a `/`, or `stem.ext` with a 2-5 character
/// alphanumeric extension (`notes.txt`, `style.css`), so prose such as "e.g." does not count.
fn contains_path_like_token(query: &str) -> bool {
    query.split_whitespace().any(|raw| {
        let token = raw.trim_matches(PATH_TOKEN_TRIM_CHARS);
        if token.contains('/') {
            return true;
        }
        token.rsplit_once('.').is_some_and(|(stem, ext)| {
            !stem.is_empty()
                && (2..=MAX_PATH_EXTENSION_CHARS).contains(&ext.len())
                && ext.bytes().all(|b| b.is_ascii_alphanumeric())
        })
    })
}

fn extract_last_user_query_lower(messages: &[Message]) -> String {
    let Some(last_user) = messages.iter().rev().find(|m| m.role == Role::User) else {
        return String::new();
    };
    let mut query = String::new();
    for part in &last_user.content {
        if let ContentPart::Text(t) = part {
            query.push_str(&t.to_ascii_lowercase());
            query.push(crate::names::CHAR_SPACE);
        }
    }
    query.trim().to_owned()
}

fn is_multi_step_web_query(q: &str) -> bool {
    if q.is_empty() {
        return false;
    }
    let has_web_surface = WEB_SURFACE_KEYWORDS.iter().any(|kw| q.contains(kw));
    let has_server = SERVER_INTENT_KEYWORDS
        .iter()
        .any(|kw| contains_ascii_word(q, kw));
    let has_view = VIEW_INTENT_KEYWORDS
        .iter()
        .any(|kw| contains_ascii_word(q, kw));
    let has_edit = EDIT_INTENT_KEYWORDS
        .iter()
        .any(|kw| contains_ascii_word(q, kw));
    has_web_surface && (has_server || has_view || has_edit)
}

/// Returns `true` if the last user message expresses a multi-step webpage, web server, or localhost inspection workflow.
#[must_use]
pub fn is_web_or_server_intent(messages: &[Message]) -> bool {
    let q = extract_last_user_query_lower(messages);
    is_multi_step_web_query(&q)
}

const TOOL_NAME_PYTHON: &str = "python";

/// Returns `true` if `tool_name` appears as an identifier-bounded token in `query_lower`.
#[must_use]
pub fn contains_tool_name_token(query_lower: &str, tool_name: &str) -> bool {
    if tool_name.is_empty() {
        return false;
    }
    for (idx, _) in query_lower.match_indices(tool_name) {
        let before_ok = query_lower
            .get(..idx)
            .and_then(|s| s.chars().next_back())
            .is_none_or(|c| !c.is_ascii_alphanumeric() && c != crate::names::CHAR_UNDERSCORE);
        let after_idx = idx.saturating_add(tool_name.len());
        let after_ok = query_lower
            .get(after_idx..)
            .and_then(|s| s.chars().next())
            .is_none_or(|c| !c.is_ascii_alphanumeric() && c != crate::names::CHAR_UNDERSCORE);
        if before_ok && after_ok {
            return true;
        }
    }
    false
}

/// Selects the tools whose keywords match the last user message.
///
/// Narrows the Turn-1 tool set for local backends (and `flm agent`); the selection is then frozen
/// for the conversation so the system prompt and its KV prefix stay stable. Under
/// [`FORCE_KEYWORD_RESELECTION_GATE_R`] it instead runs on every turn, simulating the former bug
/// where re-selection rewrote the system prompt.
#[must_use]
pub fn keyword_select_tools(messages: &[Message], all_tools: &[ToolSpec]) -> Vec<ToolSpec> {
    let q_owned = extract_last_user_query_lower(messages);
    let q = q_owned.as_str();
    if q.is_empty() {
        return Vec::new();
    }

    let has_web_surface = WEB_SURFACE_KEYWORDS.iter().any(|kw| q.contains(kw));
    let has_view_intent = VIEW_INTENT_KEYWORDS
        .iter()
        .any(|kw| contains_ascii_word(q, kw));
    let is_webview_inspection = has_web_surface
        && (has_view_intent
            || WEBVIEW_INSPECTION_WORDS
                .iter()
                .any(|word| contains_ascii_word(q, word)));
    let is_server_intent = SERVER_INTENT_KEYWORDS
        .iter()
        .any(|kw| contains_ascii_word(q, kw));
    let is_edit_intent = EDIT_INTENT_KEYWORDS
        .iter()
        .any(|kw| contains_ascii_word(q, kw))
        && (contains_ascii_word(q, "file") || contains_path_like_token(q) || has_web_surface);

    let mut selected: Vec<&ToolSpec> = all_tools
        .iter()
        .filter(|spec| {
            let name = spec.name.as_str();
            contains_tool_name_token(q, name)
                || (has_web_surface && matches!(name, TOOL_NAME_FILE_WRITE | TOOL_NAME_WRITE_FILE))
                || (is_webview_inspection && name == TOOL_NAME_WEBVIEW_INSPECT)
                || matches!(name, TOOL_NAME_FILE_READ | TOOL_NAME_READ_FILE)
                    && (is_edit_intent
                        || q.contains("read file")
                        || q.contains("read the file")
                        || q.contains("open file")
                        || q.contains("open the file")
                        || contains_ascii_word(q, "cat")
                        || (contains_ascii_word(q, "read")
                            && (contains_ascii_word(q, "file") || contains_path_like_token(q))))
                || matches!(name, TOOL_NAME_FILE_WRITE | TOOL_NAME_WRITE_FILE)
                    && (q.contains("write file")
                        || q.contains("write to ")
                        || q.contains("create file")
                        || q.contains("save file")
                        || q.contains("save to ")
                        || (FILE_WRITE_INTENT_VERBS
                            .iter()
                            .any(|verb| contains_ascii_word(q, verb))
                            && (contains_ascii_word(q, "file") || contains_path_like_token(q))))
                || matches!(name, TOOL_NAME_EDIT_FILE | TOOL_NAME_MULTIEDIT) && is_edit_intent
                || name == TOOL_NAME_LIST_DIR
                    && (q.contains("list dir")
                        || q.contains("list files")
                        || q.contains("list folder")
                        || q.contains("directory")
                        || contains_ascii_word(q, "ls")
                        || (contains_ascii_word(q, "list") && contains_ascii_word(q, "files")))
                || matches!(name, TOOL_NAME_SHELL | TOOL_NAME_PYTHON) && is_server_intent
                || name == TOOL_NAME_SHELL
                    && (contains_ascii_word(q, "shell")
                        || contains_ascii_word(q, "bash")
                        || contains_ascii_word(q, "command"))
                || name == TOOL_NAME_CALCULATOR
                    && (q.contains("calculat") || q.contains("evaluate") || q.contains("math"))
                || name == "device_status"
                    && (q.contains("battery")
                        || q.contains("thermal")
                        || q.contains("charging")
                        || q.contains("device"))
                || name == "device_location"
                    && (q.contains("location")
                        || q.contains("where am i")
                        || q.contains("coordinates")
                        || q.contains("gps"))
                || name == "calendar_query"
                    && (q.contains("calendar")
                        || q.contains("schedule")
                        || q.contains("events")
                        || q.contains("agenda"))
                || name == "calendar_create"
                    && (q.contains("calendar")
                        || q.contains("reminder")
                        || q.contains("remind me to ")
                        || q.contains("remind me at ")
                        || q.contains("remind me on ")
                        || q.contains("meeting")
                        || q.contains("appointment"))
                || name == "contacts_search"
                    && (q.contains("contact")
                        || q.contains("phone number")
                        || q.contains("address book"))
                || name == "health_summary"
                    && (q.contains("health")
                        || q.contains("steps")
                        || q.contains("heart rate")
                        || q.contains("sleep")
                        || q.contains("workout"))
                || name == "media_ocr" && (q.contains("ocr") || q.contains("extract text"))
                || name == flm_agent::tools::schedule::TOOL_NAME_SCHEDULE
                    && SCHEDULE_INTENT_KEYWORDS.iter().any(|kw| q.contains(kw))
                || name == flm_agent::tools::spawn_subagent::TOOL_NAME_SPAWN_SUBAGENT
                    && (contains_ascii_word(q, "subagent") || contains_ascii_word(q, "subagents"))
                || matches_all_underscore_words(name, q)
        })
        .collect();
    if selected.is_empty()
        && CODING_BUILD_INTENT_KEYWORDS
            .iter()
            .any(|kw| contains_ascii_word(q, kw))
    {
        selected = all_tools
            .iter()
            .filter(|spec| {
                matches!(
                    spec.name.as_str(),
                    TOOL_NAME_FILE_WRITE
                        | TOOL_NAME_WRITE_FILE
                        | TOOL_NAME_FILE_READ
                        | TOOL_NAME_READ_FILE
                        | TOOL_NAME_EDIT_FILE
                        | TOOL_NAME_LIST_DIR
                )
            })
            .collect();
    }
    // An alias duplicates its canonical tool; on a two-tool local budget it would take the slot
    // a second, different tool needs (e.g. `file_read` for a write-then-read request). Keep the
    // canonical tool unless the user explicitly named the alias token in the prompt.
    let selected_names: Vec<&str> = selected.iter().map(|s| s.name.as_str()).collect();
    let mut redundant: Vec<&str> = Vec::with_capacity(FILE_TOOL_ALIASES.len());
    for &(canonical, alias) in &FILE_TOOL_ALIASES {
        if selected_names.contains(&canonical) && selected_names.contains(&alias) {
            if contains_tool_name_token(q, alias) && !contains_tool_name_token(q, canonical) {
                redundant.push(canonical);
            } else {
                redundant.push(alias);
            }
        }
    }
    selected
        .into_iter()
        .filter(|spec| !redundant.contains(&spec.name.as_str()))
        .cloned()
        .collect()
}

/// Truncates `tools` to `max_local_tools`, keeping tools explicitly named in the user prompt ahead
/// of heuristic keyword matches, then restores alphabetical order for prefix-cache stability.
pub(crate) fn truncate_local_tools(
    messages: &[Message],
    tools: &mut Vec<ToolSpec>,
    max_local_tools: usize,
) {
    if tools.len() <= max_local_tools {
        return;
    }
    let q = extract_last_user_query_lower(messages);
    tools.sort_by(|a, b| {
        let a_explicit = contains_tool_name_token(&q, a.name.as_str());
        let b_explicit = contains_tool_name_token(&q, b.name.as_str());
        b_explicit
            .cmp(&a_explicit)
            .then_with(|| a.name.as_str().cmp(b.name.as_str()))
    });
    tools.truncate(max_local_tools);
    tools.sort_by(|a, b| a.name.as_str().cmp(b.name.as_str()));
}

fn matches_all_underscore_words(name: &str, q: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    name.split(crate::names::CHAR_UNDERSCORE)
        .all(|word| word.len() >= 3 && contains_ascii_word(q, word))
}

const MAX_COMPACT_TOOL_DESC_CHARS: usize = 120;
const MARKDOWN_HEADING_PREFIX: char = '#';
const MARKDOWN_RULE_PREFIX: &str = "---";
const MARKDOWN_QUOTE_PREFIX: char = '>';
const SENTENCE_SEPARATOR: &str = ". ";
const SCHEMA_ROOT_ONLY_METADATA_KEYS: [&str; 3] = ["$schema", "title", "description"];
const SCHEMA_DIALECT_KEY: &str = "$schema";
const SCHEMA_PROPERTIES_KEY: &str = "properties";
const SCHEMA_REQUIRED_KEY: &str = "required";

pub(super) fn trim_unbalanced_description_tail(raw: &str) -> String {
    let mut s = raw;
    let (mut paren_stack, mut bracket_stack, mut quote_open) = (Vec::new(), Vec::new(), None);
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => paren_stack.push(idx),
            ')' => paren_stack.truncate(paren_stack.len().saturating_sub(1)),
            '[' => bracket_stack.push(idx),
            ']' => bracket_stack.truncate(bracket_stack.len().saturating_sub(1)),
            '"' => {
                quote_open = if quote_open.is_some() {
                    None
                } else {
                    Some(idx)
                }
            }
            _ => {}
        }
    }
    let earliest_unclosed = [
        paren_stack.first().copied(),
        bracket_stack.first().copied(),
        quote_open,
    ]
    .into_iter()
    .flatten()
    .min();
    if let Some(cut) = earliest_unclosed
        && cut > 0
    {
        s = s.get(..cut).unwrap_or(s);
    }
    s.trim_end_matches(|c: char| {
        c.is_whitespace() || matches!(c, '(' | '[' | '"' | ',' | ';' | ':')
    })
    .to_owned()
}

pub(crate) fn compact_tool_description(raw: &str) -> String {
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with(MARKDOWN_HEADING_PREFIX)
            || trimmed.starts_with(MARKDOWN_RULE_PREFIX)
            || trimmed.starts_with(MARKDOWN_QUOTE_PREFIX)
        {
            continue;
        }
        let mut search_from = 0;
        let mut first_sentence = trimmed;
        while let Some(rel) = trimmed
            .get(search_from..)
            .and_then(|tail| tail.find(SENTENCE_SEPARATOR))
        {
            let idx = search_from.saturating_add(rel);
            let pre = trimmed.get(..idx).unwrap_or(trimmed);
            if ["e.g", "i.e", "E.g", "I.e"]
                .iter()
                .any(|ab| pre.ends_with(ab))
            {
                search_from = idx.saturating_add(SENTENCE_SEPARATOR.len());
                continue;
            }
            first_sentence = pre.trim();
            break;
        }
        if first_sentence.len() <= MAX_COMPACT_TOOL_DESC_CHARS {
            return first_sentence.to_owned();
        }
        let mut end = MAX_COMPACT_TOOL_DESC_CHARS;
        while end > 0 && !first_sentence.is_char_boundary(end) {
            end = end.saturating_sub(1);
        }
        if !first_sentence
            .get(end..)
            .is_some_and(|tail| tail.starts_with(char::is_whitespace))
            && let Some(ws) = first_sentence
                .get(..end)
                .and_then(|head| head.rfind(char::is_whitespace))
            && ws > 0
        {
            end = ws;
        }
        return trim_unbalanced_description_tail(
            first_sentence.get(..end).unwrap_or(first_sentence),
        );
    }
    String::new()
}

fn canonicalize_properties_map(
    props_map: &serde_json::Map<String, serde_json::Value>,
    required_order: &[&str],
) -> serde_json::Value {
    let mut ordered_keys: Vec<&String> = Vec::with_capacity(props_map.len());
    for &req_name in required_order {
        if let Some((k, _)) = props_map.get_key_value(req_name)
            && !ordered_keys.contains(&k)
        {
            ordered_keys.push(k);
        }
    }
    let mut remaining: Vec<&String> = props_map
        .keys()
        .filter(|k| !ordered_keys.contains(k))
        .collect();
    remaining.sort();
    ordered_keys.extend(remaining);

    let mut out = serde_json::Map::with_capacity(props_map.len());
    for k in ordered_keys {
        if let Some(v) = props_map.get(k) {
            out.insert(k.clone(), canonicalize_json_value(v, false));
        }
    }
    serde_json::Value::Object(out)
}

pub(super) fn canonicalize_json_value(val: &serde_json::Value, is_root: bool) -> serde_json::Value {
    match val {
        serde_json::Value::Object(map) => {
            let required_order: Vec<&str> = match map
                .get(SCHEMA_REQUIRED_KEY)
                .and_then(serde_json::Value::as_array)
            {
                Some(arr) => arr.iter().filter_map(serde_json::Value::as_str).collect(),
                None => Vec::new(),
            };
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = serde_json::Map::with_capacity(map.len());
            for k in keys {
                let drop_key = if is_root {
                    SCHEMA_ROOT_ONLY_METADATA_KEYS.contains(&k.as_str())
                } else {
                    k.as_str() == SCHEMA_DIALECT_KEY
                };
                if !drop_key && let Some(v) = map.get(k) {
                    let canonical_child = if k.as_str() == SCHEMA_PROPERTIES_KEY
                        && let serde_json::Value::Object(props_map) = v
                    {
                        canonicalize_properties_map(props_map, &required_order)
                    } else {
                        canonicalize_json_value(v, false)
                    };
                    out.insert(k.clone(), canonical_child);
                }
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(arr) => serde_json::Value::Array(
            arr.iter()
                .map(|i| canonicalize_json_value(i, false))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// Canonicalizes tool definitions for deterministic prefix-cache reuse (`L81.I`).
///
/// Sorts tools by name, compacts multi-paragraph markdown descriptions to a single summary
/// sentence, and recursively canonicalizes schema keys while preserving every parameter's
/// `"description"`, `"title"`, and required-first ordering.
pub fn canonicalize_tool_specs_for_prefix_cache(tools: &mut [ToolSpec]) {
    tools.sort_by(|a, b| a.name.as_str().cmp(b.name.as_str()));
    for tool in tools.iter_mut() {
        let desc = compact_tool_description(&tool.description);
        let params = canonicalize_json_value(&tool.parameters, true);
        *tool = ToolSpec::new(tool.name.clone(), desc, params).with_idempotent(tool.idempotent);
    }
}

#[cfg(test)]
mod tests {
    use flm_agent::ToolName;

    use super::*;

    fn stub_spec(name: &str, desc: &str) -> ToolSpec {
        ToolSpec::new(
            ToolName::new(name),
            desc,
            serde_json::Value::Object(serde_json::Map::new()),
        )
    }

    #[test]
    fn test_keyword_select_tools_matches_spaced_web_page_intent() {
        let tools = vec![
            stub_spec("apply_patch", "Apply patch"),
            stub_spec("ask_question", "Ask question"),
            stub_spec("file_write", "Write file"),
            stub_spec("webview_inspect", "Inspect webview"),
        ];
        let msgs = vec![Message {
            id: MessageId::new("u1"),
            role: Role::User,
            content: vec![ContentPart::Text(
                "build a web page that looks good".to_owned(),
            )],
            meta: MessageMeta::default(),
        }];
        let selected = keyword_select_tools(&msgs, &tools);
        let names: Vec<&str> = selected.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, vec!["file_write"]);

        let multi_tools: Vec<ToolSpec> = [
            "apply_patch",
            "calculator",
            "edit_file",
            "file_read",
            "file_write",
            "multiedit",
            "python",
            "read_file",
            "shell",
            "webview_inspect",
            "write_file",
        ]
        .into_iter()
        .map(|n| ToolSpec::new(ToolName::new(n), n, serde_json::json!({})))
        .collect();
        let multi_msgs = vec![Message {
            id: MessageId::new("u2"),
            role: Role::User,
            content: vec![ContentPart::Text(
                "build a full webpage from scratch, view it, iterate on it, host a python webserver"
                    .to_owned(),
            )],
            meta: MessageMeta::default(),
        }];
        assert!(is_web_or_server_intent(&multi_msgs));
        let multi_selected = keyword_select_tools(&multi_msgs, &multi_tools);
        let multi_names: Vec<&str> = multi_selected.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            multi_names,
            vec![
                "edit_file",
                "file_read",
                "file_write",
                "python",
                "shell",
                "webview_inspect"
            ]
        );
    }

    #[test]
    fn test_keyword_select_tools_keeps_webview_inspect_for_inspection_only() {
        let tools = vec![
            ToolSpec::new(
                ToolName::new("file_write"),
                "Write file",
                serde_json::json!({}),
            ),
            ToolSpec::new(
                ToolName::new("webview_inspect"),
                "Inspect webview",
                serde_json::json!({}),
            ),
        ];
        let select = |query: &str| -> Vec<String> {
            let msgs = vec![Message {
                id: MessageId::new("u_web"),
                role: Role::User,
                content: vec![ContentPart::Text(query.to_owned())],
                meta: MessageMeta::default(),
            }];
            keyword_select_tools(&msgs, &tools)
                .into_iter()
                .map(|s| s.name.as_str().to_owned())
                .collect()
        };
        assert_eq!(
            select(
                "Build a tiny website with your tools. Write l172_site/index.html: a complete \
                 HTML5 page linking the stylesheet style.css. Then write l172_site/style.css."
            ),
            vec!["file_write"],
            "writing a site needs file_write, not the large webview_inspect schema"
        );
        assert_eq!(
            select("Inspect the console logs of my web page."),
            vec!["file_write", "webview_inspect"],
            "inspecting a rendered page keeps webview_inspect"
        );
        assert_eq!(
            select("Write an interactive counter webpage in index.html and test clicking it."),
            vec!["file_write", "webview_inspect"],
            "testing and clicking a webpage must select webview_inspect alongside file_write"
        );
        let sub_tools = vec![
            ToolSpec::new(
                ToolName::new("file_write"),
                "Write file",
                serde_json::json!({}),
            ),
            ToolSpec::new(
                ToolName::new("spawn_subagent"),
                "Delegate tasks",
                serde_json::json!({}),
            ),
        ];
        let sub_msgs = vec![Message::new(
            Role::User,
            "Use two subagents in parallel to implement the header and footer modules.",
        )];
        assert_eq!(
            keyword_select_tools(&sub_msgs, &sub_tools)
                .into_iter()
                .map(|s| s.name.as_str().to_owned())
                .collect::<Vec<_>>(),
            vec!["spawn_subagent"],
            "natural plural 'subagents' without 'spawn' must select spawn_subagent"
        );
    }

    #[test]
    fn test_keyword_select_tools_avoids_alias_starvation_and_compact_description() {
        let tools: Vec<ToolSpec> = [
            "file_read",
            "read_file",
            "file_write",
            "write_file",
            "shell",
        ]
        .into_iter()
        .map(|n| ToolSpec::new(ToolName::new(n), n, serde_json::json!({})))
        .collect();
        let msgs = vec![Message {
            id: MessageId::new("u_read_shell"),
            role: Role::User,
            content: vec![ContentPart::Text(
                "Read config.toml and run cargo test in shell".to_owned(),
            )],
            meta: MessageMeta::default(),
        }];
        let selected = keyword_select_tools(&msgs, &tools);
        let names: Vec<&str> = selected.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, vec!["file_read", "shell"]);

        let desc_eg = compact_tool_description(
            "Run a command (e.g. cargo test) in the workspace. Returns stdout and stderr.",
        );
        assert_eq!(desc_eg, "Run a command (e.g. cargo test) in the workspace");

        let long_desc = "Execute a sandboxed command in the workspace and capture stdout, stderr, and exit status (supports background execution, timeouts, and environment variables).";
        let compacted = compact_tool_description(long_desc);
        assert!(compacted.len() <= 120);
        assert!(!compacted.ends_with('('));
        assert!(!compacted.ends_with(','));
        assert!(!compacted.ends_with("envi"));

        assert!(contains_tool_name_token(
            "use shell to run command python3 -m http.server",
            "shell"
        ));
        assert!(!contains_tool_name_token(
            "use shell to run command python3 -m http.server",
            "python"
        ));

        let mut edit_specs = vec![ToolSpec::new(
            ToolName::new("edit_file"),
            "Edit file",
            serde_json::json!({
                "type": "object",
                "required": ["path", "old_str", "new_str"],
                "properties": {
                    "path": { "type": "string" },
                    "old_str": { "type": "string" },
                    "new_str": { "type": "string" },
                    "start_line": { "type": ["integer", "null"], "default": null, "minimum": 0 },
                    "end_line": { "type": ["integer", "null"], "default": null, "minimum": 0 }
                }
            }),
        )];
        canonicalize_tool_specs_for_prefix_cache(&mut edit_specs);
        let serialized = edit_specs[0].parameters.to_string();
        assert!(serialized.contains("\"start_line\":"));
        assert!(serialized.contains("\"end_line\":"));
    }

    #[test]
    fn test_keyword_select_tools_drops_aliases_of_selected_file_tools() {
        let tools: Vec<ToolSpec> = ["file_read", "file_write", "read_file", "write_file"]
            .into_iter()
            .map(|name| ToolSpec::new(ToolName::new(name), name, serde_json::json!({})))
            .collect();
        let msgs = vec![Message {
            id: MessageId::new("u_alias"),
            role: Role::User,
            content: vec![ContentPart::Text(
                "Write site/index.html for a tiny website, then read the file back.".to_owned(),
            )],
            meta: MessageMeta::default(),
        }];
        let names: Vec<String> = keyword_select_tools(&msgs, &tools)
            .into_iter()
            .map(|s| s.name.as_str().to_owned())
            .collect();
        assert_eq!(
            names,
            vec!["file_read", "file_write"],
            "aliases must not take the two-tool budget from a distinct tool"
        );

        let explicit_alias_msgs = vec![Message {
            id: MessageId::new("u_explicit_alias"),
            role: Role::User,
            content: vec![ContentPart::Text("Use read_file on Cargo.toml".to_owned())],
            meta: MessageMeta::default(),
        }];
        let explicit_names: Vec<String> = keyword_select_tools(&explicit_alias_msgs, &tools)
            .into_iter()
            .map(|s| s.name.as_str().to_owned())
            .collect();
        assert_eq!(explicit_names, vec!["read_file"]);
    }

    #[test]
    fn test_keyword_select_tools_avoids_prose_false_positives() {
        let tools = vec![
            stub_spec("list_dir", "List directory"),
            stub_spec("file_read", "Read file"),
            stub_spec("file_write", "Write file"),
            stub_spec("edit_file", "Edit file"),
            stub_spec("python", "Python"),
            stub_spec("shell", "Shell"),
            stub_spec("spawn_subagent", "Spawn subagent"),
        ];
        let prose_msgs = vec![Message {
            id: MessageId::new("u_prose"),
            role: Role::User,
            content: vec![ContentPart::Text(
                "Below is a list of warehouse items with direct access codes; I already want to write a poem about this profile and report why credit support is important to ghost writers."
                    .to_owned(),
            )],
            meta: MessageMeta::default(),
        }];
        assert!(
            keyword_select_tools(&prose_msgs, &tools).is_empty(),
            "Prose mentioning 'list', 'direct', 'already', 'write a poem', 'profile', 'report', 'support', 'important', 'credit', 'ghost' must select zero tools"
        );
        let subagent_report_msgs = vec![Message {
            id: MessageId::new("u_sub"),
            role: Role::User,
            content: vec![ContentPart::Text(
                "Use spawn_subagent to compute 6 * 7 and report the result back.".to_owned(),
            )],
            meta: MessageMeta::default(),
        }];
        let sub_selected = keyword_select_tools(&subagent_report_msgs, &tools);
        let sub_names: Vec<&str> = sub_selected.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            sub_names,
            vec!["spawn_subagent"],
            "'report' must not match 'port' and displace spawn_subagent with python/shell"
        );

        for (query, expected) in [
            ("ls /tmp", "list_dir"),
            ("list files in src", "list_dir"),
            ("read file foo.txt", "file_read"),
            ("cat Cargo.toml", "file_read"),
            ("write file bar.txt", "file_write"),
            ("create a file named notes.txt", "file_write"),
            ("save the file as out.md", "file_write"),
            (
                "Write l172_site/style.css that makes the h1 orange.",
                "file_write",
            ),
        ] {
            let msgs = vec![Message {
                id: MessageId::new("u_intent"),
                role: Role::User,
                content: vec![ContentPart::Text(query.to_owned())],
                meta: MessageMeta::default(),
            }];
            let selected = keyword_select_tools(&msgs, &tools);
            let names: Vec<&str> = selected.iter().map(|s| s.name.as_str()).collect();
            assert_eq!(names, vec![expected], "Failed intent match for {query:?}");
        }
    }

    #[test]
    fn test_keyword_select_tools_keeps_write_and_read_for_create_then_read() {
        let tools = vec![
            ToolSpec::new(
                ToolName::new("file_read"),
                "Read file",
                serde_json::json!({}),
            ),
            ToolSpec::new(
                ToolName::new("file_write"),
                "Write file",
                serde_json::json!({}),
            ),
        ];
        let select = |query: &str| -> Vec<String> {
            let msgs = vec![Message {
                id: MessageId::new("u_create_read"),
                role: Role::User,
                content: vec![ContentPart::Text(query.to_owned())],
                meta: MessageMeta::default(),
            }];
            keyword_select_tools(&msgs, &tools)
                .into_iter()
                .map(|s| s.name.as_str().to_owned())
                .collect()
        };
        assert_eq!(
            select(
                "Use your tools: create a file named l172_probe.txt containing exactly the text \
                 ferris-ok-42, then read the file back and tell me its exact contents."
            ),
            vec!["file_read", "file_write"],
            "a create-then-read request needs both file tools in the two-tool local budget"
        );
        assert!(
            select("For example, e.g. write a poem about autumn.").is_empty(),
            "abbreviations such as e.g. are not file names"
        );

        let all_tools: Vec<ToolSpec> = ["edit_file", "read_file", "write_file"]
            .into_iter()
            .map(|n| ToolSpec::new(ToolName::new(n), n, serde_json::json!({})))
            .collect();
        let explicit_msgs = vec![Message {
            id: MessageId::new("u_explicit"),
            role: Role::User,
            content: vec![ContentPart::Text(
                "Use write_file and read_file to update foo.txt.".to_owned(),
            )],
            meta: MessageMeta::default(),
        }];
        let mut selected = keyword_select_tools(&explicit_msgs, &all_tools);
        truncate_local_tools(&explicit_msgs, &mut selected, 2);
        let kept: Vec<&str> = selected.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            kept,
            vec!["read_file", "write_file"],
            "explicitly named tools must survive two-tool truncation ahead of heuristic edit_file"
        );
    }
}
