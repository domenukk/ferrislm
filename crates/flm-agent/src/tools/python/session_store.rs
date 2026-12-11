#![forbid(unsafe_code)]
//! Stateful Monty Python session store for cross-call global variable persistence (`L158.D.1`).

use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, OnceLock, RwLock},
};

use crate::{tools::MemoryValue, types::ConversationId};

/// Maximum total serialized state bytes retained across all Python sessions (4 MiB).
pub const MAX_PYTHON_SESSION_STATE_BYTES: usize = 4 * 1024 * 1024;

/// Default session identifier used when the `session` parameter is omitted.
pub const DEFAULT_PYTHON_SESSION_ID: &str = "default";

/// Internal Python function name called to snapshot top-level variables.
pub const PYTHON_SNAPSHOT_FUNCTION_NAME: &str = "__flm_session_snapshot__";

/// Temporary Python variable name holding the script's last expression result.
pub const FLM_RES_VAR_NAME: &str = "_flm_res";

/// Temporary Python variable name holding the snapshot dictionary.
pub const FLM_SNAP_VAR_NAME: &str = "_flm_snap";

/// Python keywords and tool runtime namespaces that must never be snapshotted as user globals.
const RESERVED_SESSION_NAMES: &[&str] = &[
    "False",
    "None",
    "True",
    "and",
    "as",
    "assert",
    "async",
    "await",
    "break",
    "class",
    "continue",
    "def",
    "del",
    "elif",
    "else",
    "except",
    "finally",
    "for",
    "from",
    "global",
    "if",
    "import",
    "in",
    "is",
    "lambda",
    "nonlocal",
    "not",
    "or",
    "pass",
    "raise",
    "return",
    "try",
    "while",
    "with",
    "yield",
    "tools",
    "inputs",
    "self",
    "len",
    "callable",
    "globals",
    "os",
    "posixpath",
    "functools",
    "socket",
    "socketserver",
    "http",
    "http_server",
    "http_client",
    "threading",
    "urllib",
    "requests",
    "mobile",
    "io",
    "sys",
    "csv",
    "hashlib",
    "random",
    "statistics",
    "datetime",
    "subprocess",
    "PIPE",
    "STDOUT",
    "DEVNULL",
    "CompletedProcess",
    "timezone",
    "timedelta",
    "llm",
    "agent",
    "agents",
];

/// Python compound and simple statement keywords that cannot be evaluated as expressions.
const STATEMENT_KEYWORDS: &[&str] = &[
    "def", "class", "if", "elif", "else", "while", "for", "try", "except", "finally", "with",
    "import", "from", "return", "yield", "pass", "break", "continue", "raise", "del", "assert",
    "global", "nonlocal", "async", "match", "case",
];

/// Unique composite key identifying a stateful Python session.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PythonSessionKey {
    /// Associated conversation, if any.
    pub conversation_id: Option<ConversationId>,
    /// Session name (defaults to [`DEFAULT_PYTHON_SESSION_ID`]).
    pub session_id: String,
}

impl PythonSessionKey {
    /// Creates a new composite session key.
    #[must_use]
    pub fn new(conversation_id: Option<ConversationId>, session_id: impl Into<String>) -> Self {
        Self {
            conversation_id,
            session_id: session_id.into(),
        }
    }
}

#[derive(Debug, Clone)]
struct SessionEntry {
    globals: BTreeMap<String, MemoryValue>,
    estimated_bytes: usize,
    last_accessed: u64,
}

#[derive(Debug)]
struct SessionStoreInner {
    max_bytes: usize,
    current_bytes: usize,
    access_counter: u64,
    sessions: HashMap<PythonSessionKey, SessionEntry>,
}

impl SessionStoreInner {
    fn evict_if_needed(&mut self, current_key: &PythonSessionKey) {
        while self.current_bytes > self.max_bytes && self.sessions.len() > 1 {
            let lru_key = self
                .sessions
                .iter()
                .filter(|(k, _)| *k != current_key)
                .min_by_key(|(_, entry)| entry.last_accessed)
                .map(|(k, _)| k.clone());

            if let Some(key_to_evict) = lru_key {
                if let Some(removed) = self.sessions.remove(&key_to_evict) {
                    self.current_bytes = self.current_bytes.saturating_sub(removed.estimated_bytes);
                }
            } else {
                break;
            }
        }
    }
}

static GLOBAL_STORE: OnceLock<PythonSessionStore> = OnceLock::new();

/// Thread-safe in-memory store for stateful Python execution sessions (`L158.D.1`).
///
/// Bounded by [`MAX_PYTHON_SESSION_STATE_BYTES`] (4 MiB) with LRU eviction across sessions.
#[derive(Debug, Clone)]
pub struct PythonSessionStore {
    inner: Arc<RwLock<SessionStoreInner>>,
}

impl Default for PythonSessionStore {
    fn default() -> Self {
        Self::new()
    }
}

impl PythonSessionStore {
    /// Returns the process-wide shared [`PythonSessionStore`].
    #[must_use]
    pub fn global() -> &'static Self {
        GLOBAL_STORE.get_or_init(Self::new_isolated)
    }

    /// Creates a handle referencing the shared process-wide store.
    #[must_use]
    pub fn new() -> Self {
        Self::global().clone()
    }

    /// Creates an independent, isolated [`PythonSessionStore`] with default 4 MiB capacity.
    #[must_use]
    pub fn new_isolated() -> Self {
        Self::with_capacity(MAX_PYTHON_SESSION_STATE_BYTES)
    }

    /// Creates an independent [`PythonSessionStore`] with a custom capacity limit in bytes.
    #[must_use]
    pub fn with_capacity(max_bytes: usize) -> Self {
        Self {
            inner: Arc::new(RwLock::new(SessionStoreInner {
                max_bytes,
                current_bytes: 0,
                access_counter: 0,
                sessions: HashMap::new(),
            })),
        }
    }

    /// Retrieves stored global variables for the specified session, updating LRU access time.
    #[must_use]
    pub fn get_session_globals(
        &self,
        conv_id: Option<&ConversationId>,
        session_id: &str,
    ) -> Option<BTreeMap<String, MemoryValue>> {
        let key = PythonSessionKey::new(conv_id.cloned(), session_id);
        let mut inner = match self.inner.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        inner.access_counter = inner.access_counter.saturating_add(1);
        let counter = inner.access_counter;
        if let Some(entry) = inner.sessions.get_mut(&key) {
            entry.last_accessed = counter;
            Some(entry.globals.clone())
        } else {
            None
        }
    }

    /// Saves or updates the global variable bindings for the specified session.
    pub fn save_session_globals(
        &self,
        conv_id: Option<&ConversationId>,
        session_id: &str,
        globals: BTreeMap<String, MemoryValue>,
    ) {
        let key = PythonSessionKey::new(conv_id.cloned(), session_id);
        let mut inner = match self.inner.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        inner.access_counter = inner.access_counter.saturating_add(1);
        let counter = inner.access_counter;

        let estimated_bytes = estimate_globals_bytes(&globals);
        if let Some(existing) = inner.sessions.remove(&key) {
            inner.current_bytes = inner.current_bytes.saturating_sub(existing.estimated_bytes);
        }

        inner.current_bytes = inner.current_bytes.saturating_add(estimated_bytes);
        inner.sessions.insert(
            key.clone(),
            SessionEntry {
                globals,
                estimated_bytes,
                last_accessed: counter,
            },
        );

        inner.evict_if_needed(&key);
    }

    /// Clears all global variable bindings for the specified session.
    pub fn clear_session(&self, conv_id: Option<&ConversationId>, session_id: &str) {
        let key = PythonSessionKey::new(conv_id.cloned(), session_id);
        let mut inner = match self.inner.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(removed) = inner.sessions.remove(&key) {
            inner.current_bytes = inner.current_bytes.saturating_sub(removed.estimated_bytes);
        }
    }

    /// Clears all stored sessions.
    pub fn clear_all(&self) {
        let mut inner = match self.inner.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        inner.sessions.clear();
        inner.current_bytes = 0;
    }

    /// Returns the number of distinct sessions currently stored.
    #[must_use]
    pub fn session_count(&self) -> usize {
        self.inner.read().map_or(0, |inner| inner.sessions.len())
    }

    /// Returns the total serialized bytes currently consumed across all stored sessions.
    #[must_use]
    pub fn current_bytes(&self) -> usize {
        self.inner.read().map_or(0, |inner| inner.current_bytes)
    }

    /// Returns the maximum byte capacity configured for this store.
    #[must_use]
    pub fn max_bytes(&self) -> usize {
        self.inner.read().map_or(0, |inner| inner.max_bytes)
    }
}

/// Calculates the exact serialized JSON byte size of a globals map.
#[must_use]
pub fn estimate_globals_bytes(globals: &BTreeMap<String, MemoryValue>) -> usize {
    serde_json::to_vec(globals).map_or(0, |v| v.len())
}

const MAX_SERIALIZABLE_SESSION_NODES: usize = 8_192;

fn check_serializable_child_id(
    parent: monty_types::ObjectRef<'_>,
    id: monty_types::unstable::NodeId,
    memo: &mut HashMap<monty_types::unstable::NodeId, bool>,
) -> bool {
    if let Some(&cached) = memo.get(&id) {
        return cached;
    }
    if memo.len() >= MAX_SERIALIZABLE_SESSION_NODES {
        return false;
    }
    let ok = is_serializable_monty_ref_memo(monty_types::unstable::child(parent, id), memo);
    memo.insert(id, ok);
    ok
}

fn is_serializable_monty_ref_memo(
    val: monty_types::ObjectRef<'_>,
    memo: &mut HashMap<monty_types::unstable::NodeId, bool>,
) -> bool {
    use monty_types::unstable::{MontyNode, node};
    match node(val) {
        MontyNode::None
        | MontyNode::Bool(_)
        | MontyNode::Int(_)
        | MontyNode::BigInt(_)
        | MontyNode::Float(_)
        | MontyNode::Complex(_)
        | MontyNode::String(_)
        | MontyNode::Path(_)
        | MontyNode::Decimal(_)
        | MontyNode::Bytes(_)
        | MontyNode::Date(_)
        | MontyNode::DateTime(_)
        | MontyNode::Time(_)
        | MontyNode::TimeDelta(_)
        | MontyNode::TimeZone(_) => true,
        MontyNode::List(ids)
        | MontyNode::Tuple(ids)
        | MontyNode::Set(ids)
        | MontyNode::FrozenSet(ids)
        | MontyNode::NamedTuple { values: ids, .. } => ids
            .iter()
            .all(|&id| check_serializable_child_id(val, id, memo)),
        MontyNode::Dict(pairs) => pairs.iter().all(|&(k_id, v_id)| {
            check_serializable_child_id(val, k_id, memo)
                && check_serializable_child_id(val, v_id, memo)
        }),
        MontyNode::FileHandle(_)
        | MontyNode::Repr(_)
        | MontyNode::Function { .. }
        | MontyNode::BuiltinFunction(_)
        | MontyNode::Type(_)
        | MontyNode::ClassType(_)
        | MontyNode::ClassInstance { .. }
        | MontyNode::Module { .. }
        | MontyNode::Exception { .. }
        | MontyNode::Ellipsis
        | MontyNode::Cycle(_)
        | MontyNode::NotImplemented => false,
    }
}

/// Returns `true` if a borrowed [`monty_types::ObjectRef`] can be serialized into a Python session (`O(|V|)` DAG-memoized).
#[must_use]
pub fn is_serializable_monty_ref(val: monty_types::ObjectRef<'_>) -> bool {
    let mut memo = HashMap::new();
    is_serializable_monty_ref_memo(val, &mut memo)
}

/// Returns `true` if a [`monty_types::MontyObject`] can be serialized and restored into a Python session.
#[must_use]
pub fn is_serializable_monty_object(obj: &monty_types::MontyObject) -> bool {
    is_serializable_monty_ref(obj.as_ref())
}

/// Returns `true` if the identifier is a reserved keyword or internal runtime binding.
#[must_use]
pub fn is_reserved_session_name(name: &str) -> bool {
    if name.starts_with("_flm_") || name.starts_with("__flm_") {
        return true;
    }
    RESERVED_SESSION_NAMES.contains(&name)
}

/// Returns `true` if `name` is a syntactically valid Python identifier.
#[must_use]
pub fn is_valid_python_identifier(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn starts_with_non_assignment_keyword(stmt: &str) -> bool {
    const NON_ASSIGN_KEYWORDS: &[&str] = &[
        "assert", "if", "elif", "else", "while", "return", "raise", "yield", "def", "class",
        "import", "from", "try", "except", "finally", "pass", "break", "continue", "del", "global",
        "nonlocal", "async", "match", "case",
    ];
    NON_ASSIGN_KEYWORDS.iter().any(|&kw| {
        stmt == kw
            || stmt.strip_prefix(kw).is_some_and(|rest| {
                matches!(
                    rest.chars().next(),
                    Some(' ' | '\t' | ':' | '(' | '[' | '"' | '\'' | '\n' | '\r')
                )
            })
    })
}

fn collect_target_identifiers(target: &str, out: &mut std::collections::BTreeSet<String>) {
    let head = split_depth_zero_colon(target);
    for part in head.split([',', '(', ')', '[', ']', '*', ' ', '\t', '\n', '\r']) {
        let clean = part.trim();
        if is_valid_python_identifier(clean) && !is_reserved_session_name(clean) {
            out.insert(clean.to_owned());
        }
    }
}

fn split_depth_zero_colon(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    for (idx, &b) in bytes.iter().enumerate() {
        match b {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b':' if depth == 0 => return s.get(..idx).unwrap_or(s),
            _ => {}
        }
    }
    s
}

fn scan_unquoted_python_bytes<F: FnMut(usize, u8, usize) -> bool>(s: &str, mut on_byte: F) {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut in_triple_single = false;
    let mut in_triple_double = false;
    let mut in_comment = false;

    while i < len {
        let Some(&b) = bytes.get(i) else {
            break;
        };
        if in_comment {
            if b == b'\n' {
                in_comment = false;
                if !on_byte(i, b, depth) {
                    break;
                }
            }
            i += 1;
            continue;
        }
        if in_triple_single {
            if b == b'\'' && bytes.get(i + 1) == Some(&b'\'') && bytes.get(i + 2) == Some(&b'\'') {
                in_triple_single = false;
                i += 3;
            } else if b == b'\\' && i + 1 < len {
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if in_triple_double {
            if b == b'"' && bytes.get(i + 1) == Some(&b'"') && bytes.get(i + 2) == Some(&b'"') {
                in_triple_double = false;
                i += 3;
            } else if b == b'\\' && i + 1 < len {
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if in_single {
            if b == b'\'' || b == b'\n' {
                in_single = false;
            } else if b == b'\\' && i + 1 < len {
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if in_double {
            if b == b'"' || b == b'\n' {
                in_double = false;
            } else if b == b'\\' && i + 1 < len {
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if b == b'#' {
            in_comment = true;
            i += 1;
            continue;
        }
        if b == b'\'' {
            if bytes.get(i + 1) == Some(&b'\'') && bytes.get(i + 2) == Some(&b'\'') {
                in_triple_single = true;
                i += 3;
            } else {
                in_single = true;
                i += 1;
            }
            continue;
        }
        if b == b'"' {
            if bytes.get(i + 1) == Some(&b'"') && bytes.get(i + 2) == Some(&b'"') {
                in_triple_double = true;
                i += 3;
            } else {
                in_double = true;
                i += 1;
            }
            continue;
        }
        if b == b'(' || b == b'[' || b == b'{' {
            if !on_byte(i, b, depth) {
                break;
            }
            depth += 1;
            i += 1;
            continue;
        }
        if b == b')' || b == b']' || b == b'}' {
            depth = depth.saturating_sub(1);
            if !on_byte(i, b, depth) {
                break;
            }
            i += 1;
            continue;
        }
        if !on_byte(i, b, depth) {
            break;
        }
        i += 1;
    }
}

fn extract_from_top_level_stmt(stmt: &str, out: &mut std::collections::BTreeSet<String>) {
    let trimmed = stmt.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return;
    }

    // Extract walrus `:=` bindings at any parenthesis depth within top-level statements.
    let bytes = trimmed.as_bytes();
    scan_unquoted_python_bytes(trimmed, |idx, b, _depth| {
        if b == b':' && bytes.get(idx + 1) == Some(&b'=') {
            let before = trimmed.get(..idx).unwrap_or("").trim_end();
            let ident_start = before
                .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .map_or(0, |pos| pos + 1);
            let candidate = &before[ident_start..];
            if is_valid_python_identifier(candidate) && !is_reserved_session_name(candidate) {
                out.insert(candidate.to_owned());
            }
        }
        true
    });

    if let Some(after_for) = trimmed.strip_prefix("for ")
        && let Some((target, _)) = after_for.split_once(" in ")
    {
        collect_target_identifiers(target, out);
        return;
    }

    if let Some(after_with) = trimmed.strip_prefix("with ") {
        let header = after_with.lines().next().unwrap_or(after_with);
        if let Some((_, as_part)) = header.split_once(" as ") {
            let target = as_part.trim_end_matches(':').trim();
            collect_target_identifiers(target, out);
        }
        return;
    }

    if starts_with_non_assignment_keyword(trimmed) {
        return;
    }

    let mut plain_eq_positions = Vec::new();
    let mut aug_lhs_end: Option<usize> = None;
    scan_unquoted_python_bytes(trimmed, |idx, b, depth| {
        if depth != 0 || b != b'=' {
            return true;
        }
        let prev = idx
            .checked_sub(1)
            .and_then(|p| bytes.get(p))
            .copied()
            .unwrap_or(b' ');
        let prev2 = idx
            .checked_sub(2)
            .and_then(|p| bytes.get(p))
            .copied()
            .unwrap_or(b' ');
        let next = bytes.get(idx + 1).copied().unwrap_or(b' ');
        if next == b'=' || matches!(prev, b'=' | b'!' | b'<' | b'>' | b':') {
            if matches!(prev, b'<' | b'>') && prev2 == prev && idx >= 2 {
                aug_lhs_end = Some(idx - 2);
                return false;
            }
            return true;
        }
        if matches!(
            prev,
            b'+' | b'-' | b'*' | b'/' | b'%' | b'&' | b'|' | b'^' | b'@'
        ) {
            let op_len = if matches!(prev, b'*' | b'/') && prev2 == prev {
                2
            } else {
                1
            };
            aug_lhs_end = idx.checked_sub(op_len);
            return false;
        }
        plain_eq_positions.push(idx);
        true
    });

    if let Some(end_idx) = aug_lhs_end {
        let lhs = trimmed.get(..end_idx).unwrap_or("").trim();
        if is_valid_python_identifier(lhs) && !is_reserved_session_name(lhs) {
            out.insert(lhs.to_owned());
        }
        return;
    }

    let mut seg_start = 0usize;
    for eq_idx in plain_eq_positions {
        if let Some(lhs_seg) = trimmed.get(seg_start..eq_idx) {
            collect_target_identifiers(lhs_seg, out);
        }
        seg_start = eq_idx + 1;
    }
}

/// Extracts candidate global variable identifiers assigned in the given Python source code.
#[must_use]
pub fn extract_assigned_identifiers(code: &str) -> Vec<String> {
    let mut results = std::collections::BTreeSet::new();
    let bytes = code.as_bytes();
    let mut stmt_start: Option<usize> = None;
    let mut at_line_start = true;
    let mut line_indented = false;

    scan_unquoted_python_bytes(code, |idx, b, depth| {
        if b == b'\n' {
            if depth == 0
                && !line_indented
                && let Some(start) = stmt_start.take()
                && let Some(seg) = code.get(start..idx)
            {
                extract_from_top_level_stmt(seg, &mut results);
            }
            at_line_start = true;
            line_indented = false;
            return true;
        }
        if at_line_start {
            if b == b' ' || b == b'\t' {
                if depth == 0 {
                    line_indented = true;
                }
                at_line_start = false;
                return true;
            }
            if !b.is_ascii_whitespace() {
                at_line_start = false;
                if !line_indented && stmt_start.is_none() {
                    stmt_start = Some(idx);
                }
            }
        }
        if b == b';' && depth == 0 && !line_indented {
            if let Some(start) = stmt_start.take()
                && let Some(seg) = code.get(start..idx)
            {
                extract_from_top_level_stmt(seg, &mut results);
            }
            let next = idx + 1;
            if next < bytes.len() {
                stmt_start = Some(next);
            }
        }
        true
    });

    if !line_indented
        && let Some(start) = stmt_start
        && let Some(seg) = code.get(start..)
    {
        extract_from_top_level_stmt(seg, &mut results);
    }

    results.into_iter().collect()
}

/// Returns `true` if `s` begins with a Python compound statement keyword (`def`, `if`, `else`, etc.).
fn starts_with_compound_keyword(s: &str) -> bool {
    const COMPOUND_KEYWORDS: &[&str] = &[
        "def", "class", "if", "elif", "else", "for", "while", "try", "except", "finally", "with",
        "async",
    ];
    COMPOUND_KEYWORDS.iter().any(|kw| {
        s.strip_prefix(kw).is_some_and(|rest| {
            matches!(
                rest.chars().next(),
                Some(' ' | '\t' | ':' | '(' | '\n' | '\r')
            )
        })
    })
}

/// Splits the source code into the prefix before the last top-level statement and the last statement.
#[must_use]
pub fn split_last_top_level_statement(code: &str) -> (&str, &str) {
    let bytes = code.as_bytes();
    let len = bytes.len();
    let mut in_single = false;
    let mut in_double = false;
    let mut in_triple_single = false;
    let mut in_triple_double = false;
    let mut in_comment = false;
    let mut paren_depth: usize = 0;
    let mut i = 0;
    let mut at_line_start = true;
    let mut line_indented = false;
    let mut line_starts_compound = false;
    let mut last_stmt_start = 0;

    while i < len {
        let Some(&b) = bytes.get(i) else {
            break;
        };
        if in_comment {
            if b == b'\n' {
                in_comment = false;
                at_line_start = true;
                line_indented = false;
                line_starts_compound = false;
            }
            i += 1;
            continue;
        }

        if in_triple_single {
            if b == b'\'' && bytes.get(i + 1) == Some(&b'\'') && bytes.get(i + 2) == Some(&b'\'') {
                in_triple_single = false;
                i += 3;
                continue;
            }
            if b == b'\\' && bytes.get(i + 1).is_some() {
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }

        if in_triple_double {
            if b == b'"' && bytes.get(i + 1) == Some(&b'"') && bytes.get(i + 2) == Some(&b'"') {
                in_triple_double = false;
                i += 3;
                continue;
            }
            if b == b'\\' && bytes.get(i + 1).is_some() {
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }

        if in_single {
            if b == b'\'' {
                in_single = false;
            } else if b == b'\\' && bytes.get(i + 1).is_some() {
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }

        if in_double {
            if b == b'"' {
                in_double = false;
            } else if b == b'\\' && bytes.get(i + 1).is_some() {
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }

        if b == b'#' {
            in_comment = true;
            i += 1;
            continue;
        }

        if b == b'\n' {
            at_line_start = true;
            line_indented = false;
            line_starts_compound = false;
            i += 1;
            continue;
        }

        if at_line_start && (b == b' ' || b == b'\t') {
            // Indented lines belong to an enclosing block (e.g. `if`/`else`/`with`/`def`), so
            // they are never top-level statement boundaries. Wrapping an indented expression in
            // `_flm_res = (...)` skips initialization when another branch runs (`NameError`).
            line_indented = true;
            at_line_start = false;
            i += 1;
            continue;
        }

        if paren_depth == 0 {
            if b == b';' {
                if !line_indented && !line_starts_compound {
                    let next_idx = i + 1;
                    let remainder = code.get(next_idx..).unwrap_or("").trim_start();
                    if !remainder.is_empty() && !remainder.starts_with('#') {
                        last_stmt_start = next_idx;
                    }
                }
                at_line_start = false;
                i += 1;
                continue;
            }

            if at_line_start && !b.is_ascii_whitespace() {
                let remainder = code.get(i..).unwrap_or("");
                if !remainder.trim().is_empty() {
                    last_stmt_start = i;
                    line_starts_compound = starts_with_compound_keyword(remainder);
                }
                at_line_start = false;
            }
        }

        if b == b'\'' {
            if bytes.get(i + 1) == Some(&b'\'') && bytes.get(i + 2) == Some(&b'\'') {
                in_triple_single = true;
                i += 3;
            } else {
                in_single = true;
                i += 1;
            }
            at_line_start = false;
            continue;
        }

        if b == b'"' {
            if bytes.get(i + 1) == Some(&b'"') && bytes.get(i + 2) == Some(&b'"') {
                in_triple_double = true;
                i += 3;
            } else {
                in_double = true;
                i += 1;
            }
            at_line_start = false;
            continue;
        }

        if b == b'(' || b == b'[' || b == b'{' {
            paren_depth += 1;
            at_line_start = false;
            i += 1;
            continue;
        }

        if b == b')' || b == b']' || b == b'}' {
            paren_depth = paren_depth.saturating_sub(1);
            at_line_start = false;
            i += 1;
            continue;
        }

        if !b.is_ascii_whitespace() {
            at_line_start = false;
        }
        i += 1;
    }

    let prefix = code.get(..last_stmt_start).unwrap_or("");
    let last_stmt = code.get(last_stmt_start..).unwrap_or("");
    (prefix, last_stmt)
}

/// Returns `true` if the statement is an expression statement rather than a compound/assignment statement.
#[must_use]
pub fn is_expression_statement(stmt: &str) -> bool {
    let s = stmt.trim();
    if s.is_empty() || s.starts_with('#') {
        return false;
    }

    for &kw in STATEMENT_KEYWORDS {
        if s == kw {
            return false;
        }
        if let Some(stripped) = s.strip_prefix(kw) {
            let next_ch = stripped.chars().next();
            if matches!(
                next_ch,
                Some(' ' | '\t' | ':' | '(' | '[' | '"' | '\'' | '\n' | '\r')
            ) {
                return false;
            }
        }
    }

    let bytes = s.as_bytes();
    let mut is_expr = true;
    // `scan_unquoted_python_bytes` skips quoted string bytes including opening/closing quotes,
    // so a standalone string literal (`"done"`, `'ok'`, `"""hi"""`) must still count as a token.
    let mut has_non_comment_token = s.starts_with('"') || s.starts_with('\'');
    let mut seen_lambda_depth_zero = false;

    scan_unquoted_python_bytes(s, |idx, b, depth| {
        if !b.is_ascii_whitespace() {
            has_non_comment_token = true;
        }
        if depth != 0 {
            return true;
        }
        if b == b'l'
            && s.get(idx..).is_some_and(|rest| {
                rest.strip_prefix("lambda")
                    .is_some_and(|after| matches!(after.chars().next(), Some(' ' | '\t' | ':')))
            })
            && !idx
                .checked_sub(1)
                .and_then(|p| bytes.get(p))
                .is_some_and(|p| p.is_ascii_alphanumeric() || *p == b'_')
        {
            seen_lambda_depth_zero = true;
        }
        let prev_b = idx
            .checked_sub(1)
            .and_then(|p| bytes.get(p))
            .copied()
            .unwrap_or(b' ');
        let next_b = bytes.get(idx + 1).copied().unwrap_or(b' ');
        if b == b':' && next_b != b'=' && prev_b != b':' && !seen_lambda_depth_zero {
            is_expr = false;
            return false;
        }
        if b == b'=' {
            if !matches!(prev_b, b'=' | b'!' | b'<' | b'>' | b':') && next_b != b'=' {
                is_expr = false;
                return false;
            }
            if matches!(prev_b, b'<' | b'>')
                && idx.checked_sub(2).and_then(|p| bytes.get(p)) == Some(&prev_b)
            {
                is_expr = false;
                return false;
            }
        }
        if matches!(
            b,
            b'+' | b'-' | b'*' | b'/' | b'%' | b'&' | b'|' | b'^' | b'@'
        ) && next_b == b'='
        {
            is_expr = false;
            return false;
        }
        true
    });

    is_expr && has_non_comment_token
}

const SESSION_SNAP_GUARD_FN_DEF: &str = r"def _flm_is_snap(v, d=0):
    if v is None or isinstance(v, (bool, int, float, complex, str, bytes)):
        return True
    if d >= 8:
        return False
    if isinstance(v, (list, tuple, set, frozenset)):
        if len(v) > 512:
            return False
        for x in v:
            if not _flm_is_snap(x, d + 1):
                return False
        return True
    if isinstance(v, dict):
        if len(v) > 512:
            return False
        for k, val in v.items():
            if not isinstance(k, (str, int, float, bool)) or not _flm_is_snap(val, d + 1):
                return False
        return True
    return False
";

/// Instruments user Python code to snapshot top-level candidate globals while preserving the final result.
#[must_use]
pub fn instrument_code_for_session(rewritten_code: &str, candidates: &[String]) -> String {
    let trimmed_code = rewritten_code.trim_end();
    if trimmed_code.is_empty() {
        return rewritten_code.to_owned();
    }

    let (prefix, last_stmt) = split_last_top_level_statement(trimmed_code);
    let trimmed_last = last_stmt.trim();
    let is_expr = is_expression_statement(trimmed_last);

    let mut out = String::with_capacity(rewritten_code.len() + 1536);
    out.push_str(prefix);

    if is_expr {
        out.push_str(FLM_RES_VAR_NAME);
        out.push_str(" = (");
        out.push_str(trimmed_last);
        if trimmed_last.contains('#') || trimmed_last.contains('\n') {
            out.push('\n');
        }
        out.push_str(")\n");
    } else {
        out.push_str(trimmed_last);
        out.push('\n');
        out.push_str(FLM_RES_VAR_NAME);
        out.push_str(" = None\n");
    }

    out.push_str(SESSION_SNAP_GUARD_FN_DEF);
    out.push_str(FLM_SNAP_VAR_NAME);
    out.push_str(" = {}\n");
    for ident in candidates {
        if is_valid_python_identifier(ident) && !is_reserved_session_name(ident) {
            out.push_str("try:\n    if _flm_is_snap(");
            out.push_str(ident);
            out.push_str("):\n        ");
            out.push_str(FLM_SNAP_VAR_NAME);
            out.push_str("['");
            out.push_str(ident);
            out.push_str("'] = ");
            out.push_str(ident);
            out.push_str("\nexcept Exception:\n    pass\nexcept BaseException:\n    pass\n");
        }
    }
    out.push_str(PYTHON_SNAPSHOT_FUNCTION_NAME);
    out.push('(');
    out.push_str(FLM_SNAP_VAR_NAME);
    out.push_str(")\n");
    out.push_str(FLM_RES_VAR_NAME);
    out.push('\n');

    out
}
