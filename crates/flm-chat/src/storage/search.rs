//! In-memory token, trigram, and substring search index for conversations and message trees.

use std::{
    collections::{HashMap, HashSet},
    fmt,
};

use flm_agent::Role;
use serde::{Deserialize, Serialize};

use crate::{
    tree::ConversationTree,
    types::{ConversationId, MessageId},
};

/// Default context radius in characters on either side of a matching term in a snippet.
pub const DEFAULT_SEARCH_SNIPPET_RADIUS: usize = 50;

/// Maximum allowable character length for a generated snippet.
pub const MAX_SNIPPET_CHARS: usize = 160;

/// Default limit of results returned by search if not specified.
pub const DEFAULT_SEARCH_LIMIT: usize = 20;

/// Ellipsis marker appended when context snippet is truncated.
pub const SNIPPET_ELLIPSIS: &str = "...";

/// Minimum term character length to extract and index trigrams.
pub const MIN_TRIGRAM_LEN_CHARS: usize = 3;

/// Single highlight span marking a matched search term within a result snippet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct HighlightOffset {
    /// 0-based byte start offset (inclusive) within the snippet string.
    pub start: usize,
    /// 0-based byte end offset (exclusive) within the snippet string.
    pub end: usize,
}

impl HighlightOffset {
    /// Creates a new highlight byte span.
    #[must_use]
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }
}

impl fmt::Display for HighlightOffset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}..{}]", self.start, self.end)
    }
}

/// A search match result across conversations and message nodes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversationSearchResult {
    /// Conversation identifier containing the match.
    pub conversation_id: ConversationId,
    /// Specific message node identifier if the match occurred in a message.
    pub message_id: Option<MessageId>,
    /// Title of the conversation.
    pub conversation_title: String,
    /// Role of the matched message if applicable.
    pub role: Option<Role>,
    /// Relevance ranking score (higher values denote stronger relevance).
    pub score: f32,
    /// Contextual snippet around the matched terms with character boundary safety.
    pub snippet: String,
    /// Byte offsets of matching terms within the snippet.
    pub highlight_offsets: Vec<HighlightOffset>,
    /// Creation timestamp of the matched message or conversation (UTC seconds).
    pub timestamp: u64,
}

/// Strongly typed key identifying an indexed document in the search index.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DocumentKey {
    /// Conversation identifier.
    pub conversation_id: ConversationId,
    /// Message identifier (`None` for conversation metadata documents).
    pub message_id: Option<MessageId>,
}

impl DocumentKey {
    /// Creates a key for a specific message node in a conversation.
    #[must_use]
    pub const fn message(conv_id: ConversationId, msg_id: MessageId) -> Self {
        Self {
            conversation_id: conv_id,
            message_id: Some(msg_id),
        }
    }

    /// Creates a key for conversation metadata.
    #[must_use]
    pub const fn conversation(conv_id: ConversationId) -> Self {
        Self {
            conversation_id: conv_id,
            message_id: None,
        }
    }
}

/// An indexed document containing normalized searchable text, metadata, and tags.
#[derive(Debug, Clone)]
pub struct SearchDocument {
    /// Unique document key.
    pub key: DocumentKey,
    /// Role if this document represents a message.
    pub role: Option<Role>,
    /// Human-readable conversation title.
    pub conversation_title: String,
    /// Raw un-normalized content text.
    pub text: String,
    /// Lowercase normalized text for case-insensitive matching.
    pub text_lower: String,
    /// Lowercase normalized title.
    pub title_lower: String,
    /// Associated metadata tags (e.g. preset identifier).
    pub tags: Vec<String>,
    /// Lowercase tags.
    pub tags_lower: Vec<String>,
    /// Creation timestamp (UTC seconds).
    pub timestamp: u64,
}

const ROLE_STR_SYSTEM: &str = "system";
const ROLE_STR_USER: &str = "user";
const ROLE_STR_ASSISTANT: &str = "assistant";
const ROLE_STR_TOOL: &str = "tool";

const ROLE_SLOT_COUNT: usize = 4;

const fn role_slot(role: Role) -> usize {
    match role {
        Role::System => 0,
        Role::User => 1,
        Role::Assistant => 2,
        Role::Tool => 3,
    }
}

/// Fast in-memory token, trigram, and substring search index across conversation trees.
#[derive(Debug, Clone, Default)]
pub struct ConversationSearchIndex {
    documents: HashMap<DocumentKey, SearchDocument>,
    conversation_docs: HashMap<ConversationId, HashSet<DocumentKey>>,
    indexed_node_counts: HashMap<ConversationId, (usize, Option<crate::events::EventId>)>,
    token_postings: HashMap<String, HashSet<DocumentKey>>,
    trigram_postings: HashMap<[char; 3], HashSet<DocumentKey>>,
    role_postings: [HashSet<DocumentKey>; ROLE_SLOT_COUNT],
}

impl ConversationSearchIndex {
    /// Creates a new empty conversation search index.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the total number of indexed documents (messages + conversations).
    #[must_use]
    pub fn len(&self) -> usize {
        self.documents.len()
    }

    /// Returns `true` if the index contains no documents.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.documents.is_empty()
    }

    /// Fully indexes or re-indexes a conversation tree, updating all message nodes and title.
    pub fn index_tree(&mut self, tree: &ConversationTree) {
        let state_key = (tree.nodes.len(), tree.last_applied_event_id.clone());
        if self.indexed_node_counts.get(&tree.conversation_id) == Some(&state_key) {
            let title_changed = self
                .conversation_docs
                .get(&tree.conversation_id)
                .and_then(|keys| keys.iter().next())
                .and_then(|k| self.documents.get(k))
                .is_some_and(|doc| doc.conversation_title != tree.title);
            if title_changed {
                self.update_title(&tree.conversation_id, &tree.title);
            }
            return;
        }
        self.remove_conversation(&tree.conversation_id);
        self.indexed_node_counts
            .insert(tree.conversation_id.clone(), state_key);

        let conv_id = tree.conversation_id.clone();
        let title = tree.title.clone();
        let preset_tag = tree.preset.as_str().to_owned();

        if tree.nodes.is_empty() {
            let key = DocumentKey::conversation(conv_id);
            let doc = SearchDocument {
                key,
                role: None,
                conversation_title: title.clone(),
                text: title.clone(),
                text_lower: title.to_lowercase(),
                title_lower: title.to_lowercase(),
                tags: vec![preset_tag.clone()],
                tags_lower: vec![preset_tag.to_lowercase()],
                timestamp: tree.created_at,
            };
            self.insert_document(doc);
            return;
        }

        let mut ordered_nodes: Vec<(&MessageId, &crate::tree::MessageNode)> =
            tree.nodes.iter().collect();
        let slice_start = if ordered_nodes.len() > MAX_INDEXED_NODES_PER_TREE {
            let skip_count = ordered_nodes
                .len()
                .saturating_sub(MAX_INDEXED_NODES_PER_TREE);
            ordered_nodes.select_nth_unstable_by_key(skip_count, |(_, n)| n.created_at);
            skip_count
        } else {
            0
        };

        for &(msg_id, node) in ordered_nodes.get(slice_start..).unwrap_or(&[]) {
            let key = DocumentKey::message(conv_id.clone(), msg_id.clone());
            let text = extract_searchable_node_text(node);
            let doc = SearchDocument {
                key,
                role: Some(node.message.role),
                conversation_title: title.clone(),
                text_lower: text.to_lowercase(),
                text,
                title_lower: title.to_lowercase(),
                tags: vec![preset_tag.clone()],
                tags_lower: vec![preset_tag.to_lowercase()],
                timestamp: node.created_at,
            };
            self.insert_document(doc);
        }
    }

    /// Updates the conversation title across all indexed documents belonging to a conversation.
    pub fn update_title(&mut self, id: &ConversationId, new_title: &str) {
        let Some(keys) = self.conversation_docs.get(id).cloned() else {
            return;
        };

        for key in keys {
            if let Some(mut doc) = self.documents.remove(&key) {
                self.remove_doc_postings(&key, &doc);
                new_title.clone_into(&mut doc.conversation_title);
                doc.title_lower = new_title.to_lowercase();
                if key.message_id.is_none() {
                    new_title.clone_into(&mut doc.text);
                    doc.text_lower = new_title.to_lowercase();
                }
                self.index_doc_postings(&key, &doc);
                self.documents.insert(key, doc);
            }
        }
    }

    /// Removes all indexed documents and postings associated with a conversation.
    pub fn remove_conversation(&mut self, id: &ConversationId) {
        self.indexed_node_counts.remove(id);
        let Some(keys) = self.conversation_docs.remove(id) else {
            return;
        };

        for key in &keys {
            if let Some(doc) = self.documents.remove(key) {
                self.remove_doc_postings(key, &doc);
            }
        }
    }

    fn insert_document(&mut self, doc: SearchDocument) {
        let key = doc.key.clone();
        let conv_id = key.conversation_id.clone();

        self.index_doc_postings(&key, &doc);
        self.documents.insert(key.clone(), doc);
        self.conversation_docs
            .entry(conv_id)
            .or_default()
            .insert(key);
    }

    fn index_doc_postings(&mut self, key: &DocumentKey, doc: &SearchDocument) {
        if let Some(role) = doc.role
            && let Some(slot) = self.role_postings.get_mut(role_slot(role))
        {
            slot.insert(key.clone());
        }
        let combined = format!(
            "{} {} {}",
            doc.text_lower,
            doc.title_lower,
            doc.tags_lower.join(" ")
        );
        for word in combined.split_whitespace() {
            let sanitized: String = word.chars().filter(|c| c.is_alphanumeric()).collect();
            if !sanitized.is_empty() {
                self.token_postings
                    .entry(sanitized)
                    .or_default()
                    .insert(key.clone());
            }
        }

        let chars: Vec<char> = combined.chars().collect();
        if chars.len() >= MIN_TRIGRAM_LEN_CHARS {
            for window in chars.windows(MIN_TRIGRAM_LEN_CHARS) {
                if let [a, b, c] = window {
                    self.trigram_postings
                        .entry([*a, *b, *c])
                        .or_default()
                        .insert(key.clone());
                }
            }
        }
    }

    fn remove_doc_postings(&mut self, key: &DocumentKey, doc: &SearchDocument) {
        if let Some(role) = doc.role
            && let Some(slot) = self.role_postings.get_mut(role_slot(role))
        {
            slot.remove(key);
        }
        let combined = format!(
            "{} {} {}",
            doc.text_lower,
            doc.title_lower,
            doc.tags_lower.join(" ")
        );
        for word in combined.split_whitespace() {
            let sanitized: String = word.chars().filter(|c| c.is_alphanumeric()).collect();
            if let std::collections::hash_map::Entry::Occupied(mut entry) =
                self.token_postings.entry(sanitized)
            {
                entry.get_mut().remove(key);
                if entry.get().is_empty() {
                    entry.remove();
                }
            }
        }

        let chars: Vec<char> = combined.chars().collect();
        if chars.len() >= MIN_TRIGRAM_LEN_CHARS {
            for window in chars.windows(MIN_TRIGRAM_LEN_CHARS) {
                if let [a, b, c] = window {
                    let tri = [*a, *b, *c];
                    if let std::collections::hash_map::Entry::Occupied(mut entry) =
                        self.trigram_postings.entry(tri)
                    {
                        entry.get_mut().remove(key);
                        if entry.get().is_empty() {
                            entry.remove();
                        }
                    }
                }
            }
        }
    }

    /// Returns the number of candidate documents evaluated for `query` prior to ranking.
    #[must_use]
    pub fn candidate_count_for_query(&self, query: &str) -> usize {
        let Some((query_lower, query_terms)) = parse_normalized_query(query) else {
            return 0;
        };
        self.gather_candidate_keys(&query_lower, &query_terms).len()
    }

    /// Performs full-text search against the index, returning ranked results with highlights.
    #[must_use]
    pub fn search(&self, query: &str, limit: usize) -> Vec<ConversationSearchResult> {
        let Some((query_lower, query_terms)) = parse_normalized_query(query) else {
            return Vec::new();
        };

        let candidate_keys = self.gather_candidate_keys(&query_lower, &query_terms);
        let mut results = Vec::new();

        for key in &candidate_keys {
            if let Some(doc) = self.documents.get(key)
                && let Some(score) = calculate_relevance_score(doc, &query_lower, &query_terms)
            {
                let (snippet, highlights) =
                    create_bounded_snippet(&doc.text, &doc.conversation_title, &query_terms);
                results.push(ConversationSearchResult {
                    conversation_id: doc.key.conversation_id.clone(),
                    message_id: doc.key.message_id.clone(),
                    conversation_title: doc.conversation_title.clone(),
                    role: doc.role,
                    score,
                    snippet,
                    highlight_offsets: highlights,
                    timestamp: doc.timestamp,
                });
            }
        }

        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.timestamp.cmp(&a.timestamp))
                .then_with(|| a.conversation_id.cmp(&b.conversation_id))
                .then_with(|| a.message_id.cmp(&b.message_id))
        });

        let capped_limit = if limit == 0 {
            DEFAULT_SEARCH_LIMIT
        } else {
            limit
        };
        if results.len() > capped_limit {
            results.truncate(capped_limit);
        }
        results
    }

    fn intersect_trigram_postings(&self, chars: &[char], out: &mut HashSet<DocumentKey>) {
        if chars.len() < MIN_TRIGRAM_LEN_CHARS {
            return;
        }
        let mut posting_sets: Vec<&HashSet<DocumentKey>> =
            Vec::with_capacity(chars.len().saturating_sub(MIN_TRIGRAM_LEN_CHARS - 1));
        for window in chars.windows(MIN_TRIGRAM_LEN_CHARS) {
            if let [a, b, c] = window {
                let Some(postings) = self.trigram_postings.get(&[*a, *b, *c]) else {
                    return;
                };
                posting_sets.push(postings);
            }
        }
        posting_sets.sort_by_key(|set| set.len());
        let Some((&smallest, rest)) = posting_sets.split_first() else {
            return;
        };
        for key in smallest {
            if rest.iter().all(|other| other.contains(key)) {
                out.insert(key.clone());
            }
        }
    }

    fn gather_candidate_keys(
        &self,
        full_query_lower: &str,
        query_terms: &[String],
    ) -> HashSet<DocumentKey> {
        let mut candidates = HashSet::new();
        let mut has_short_term = false;

        for term in query_terms {
            if let Some(postings) = self.token_postings.get(term) {
                candidates.extend(postings.iter().cloned());
            }
            if let Some(role) = parse_role_term(term)
                && let Some(slot) = self.role_postings.get(role_slot(role))
            {
                candidates.extend(slot.iter().cloned());
            }

            let term_chars: Vec<char> = term.chars().collect();
            if term_chars.len() >= MIN_TRIGRAM_LEN_CHARS {
                self.intersect_trigram_postings(&term_chars, &mut candidates);
            } else {
                has_short_term = true;
                for (token, postings) in &self.token_postings {
                    if token.contains(term) {
                        candidates.extend(postings.iter().cloned());
                    }
                }
            }
        }

        let single_identical_term = query_terms.len() == 1
            && query_terms.first().map(String::as_str) == Some(full_query_lower);
        if !single_identical_term {
            let full_chars: Vec<char> = full_query_lower.chars().collect();
            if full_chars.len() >= MIN_TRIGRAM_LEN_CHARS {
                self.intersect_trigram_postings(&full_chars, &mut candidates);
            } else {
                has_short_term = true;
            }
        }

        if has_short_term && candidates.is_empty() {
            candidates.extend(self.documents.keys().cloned());
        }

        candidates
    }
}

fn parse_normalized_query(query: &str) -> Option<(String, Vec<String>)> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return None;
    }
    let query_lower = trimmed.to_lowercase();
    let query_terms: Vec<String> = query_lower
        .split_whitespace()
        .map(|s| s.chars().filter(|c| c.is_alphanumeric()).collect())
        .filter(|s: &String| !s.is_empty())
        .collect();
    if query_terms.is_empty() {
        return None;
    }
    Some((query_lower, query_terms))
}

const fn parse_role_term(term: &str) -> Option<Role> {
    if term.eq_ignore_ascii_case(ROLE_STR_SYSTEM) {
        Some(Role::System)
    } else if term.eq_ignore_ascii_case(ROLE_STR_USER) {
        Some(Role::User)
    } else if term.eq_ignore_ascii_case(ROLE_STR_ASSISTANT) {
        Some(Role::Assistant)
    } else if term.eq_ignore_ascii_case(ROLE_STR_TOOL) {
        Some(Role::Tool)
    } else {
        None
    }
}

fn calculate_relevance_score(
    doc: &SearchDocument,
    full_query_lower: &str,
    terms: &[String],
) -> Option<f32> {
    let mut score = 0.0f32;
    let mut matched_terms_count = 0usize;

    if doc.text_lower.contains(full_query_lower) {
        score += 15.0;
    }
    if doc.title_lower.contains(full_query_lower) {
        score += 18.0;
    }

    for term in terms {
        let title_matched = doc.title_lower.contains(term);
        if title_matched {
            score += 10.0;
        }

        let text_matched = doc.text_lower.contains(term);
        if text_matched {
            score += 4.0;
            let count = count_occurrences(&doc.text_lower, term);
            let bounded_count = u8::try_from(count.min(5)).unwrap_or(0);
            score += f32::from(bounded_count) * 1.5;
        }

        let role_matched = doc
            .role
            .is_some_and(|role| role_as_str(role).eq_ignore_ascii_case(term));
        if role_matched {
            score += 3.0;
        }

        let tag_matched = doc.tags_lower.iter().any(|t| t.contains(term));
        if tag_matched {
            score += 3.0;
        }

        if title_matched || text_matched || role_matched || tag_matched {
            matched_terms_count = matched_terms_count.saturating_add(1);
        }
    }

    if matched_terms_count == 0 && score == 0.0 {
        return None;
    }

    if matched_terms_count == terms.len() && terms.len() > 1 {
        score += 12.0;
    }

    let timestamp_mod: u16 = (doc.timestamp % 60_000) as u16;
    score += f32::from(timestamp_mod) * 0.000_01;

    Some(score)
}

const fn role_as_str(role: Role) -> &'static str {
    match role {
        Role::System => ROLE_STR_SYSTEM,
        Role::User => ROLE_STR_USER,
        Role::Assistant => ROLE_STR_ASSISTANT,
        Role::Tool => ROLE_STR_TOOL,
    }
}

fn count_occurrences(haystack: &str, needle: &str) -> usize {
    if needle.is_empty() {
        return 0;
    }
    haystack.match_indices(needle).count()
}

struct CharCaseFoldEntry {
    orig_char_idx: usize,
    orig_byte_start: usize,
    orig_byte_end: usize,
    lower_byte_end: usize,
}

struct LowercaseMappedText {
    lower: String,
    entries: Vec<CharCaseFoldEntry>,
}

impl LowercaseMappedText {
    fn from_source(source: &str) -> Self {
        let mut lower = String::with_capacity(source.len());
        let mut entries = Vec::with_capacity(source.chars().count());
        for (orig_char_idx, (orig_byte_start, ch)) in source.char_indices().enumerate() {
            let orig_byte_end = orig_byte_start.saturating_add(ch.len_utf8());
            for lc in ch.to_lowercase() {
                lower.push(lc);
            }
            let lower_byte_end = lower.len();
            entries.push(CharCaseFoldEntry {
                orig_char_idx,
                orig_byte_start,
                orig_byte_end,
                lower_byte_end,
            });
        }
        Self { lower, entries }
    }

    fn map_lower_byte_to_orig_char_idx(&self, lower_byte: usize) -> Option<usize> {
        let idx = self
            .entries
            .partition_point(|e| e.lower_byte_end <= lower_byte);
        self.entries.get(idx).map(|e| e.orig_char_idx)
    }

    fn map_lower_span_to_orig_bytes(
        &self,
        lower_start: usize,
        lower_end: usize,
    ) -> Option<(usize, usize)> {
        if lower_start >= lower_end || lower_end > self.lower.len() {
            return None;
        }
        let start_idx = self
            .entries
            .partition_point(|e| e.lower_byte_end <= lower_start);
        let last_match_byte = lower_end - 1;
        let end_idx = self
            .entries
            .partition_point(|e| e.lower_byte_end <= last_match_byte);
        let start_entry = self.entries.get(start_idx)?;
        let end_entry = self.entries.get(end_idx)?;
        Some((start_entry.orig_byte_start, end_entry.orig_byte_end))
    }
}

/// Constructs a character-boundary safe bounded snippet and calculates highlight byte offsets.
#[must_use]
pub fn create_bounded_snippet(
    text: &str,
    title: &str,
    query_terms: &[String],
) -> (String, Vec<HighlightOffset>) {
    let source = if text.trim().is_empty() { title } else { text };
    let chars: Vec<char> = source.chars().collect();
    if chars.is_empty() {
        return (String::new(), Vec::new());
    }

    let source_mapped = LowercaseMappedText::from_source(source);
    let first_match_char_idx = find_first_match_char_idx(&source_mapped, query_terms);

    let (start_char, end_char, add_leading_ellipsis, add_trailing_ellipsis) =
        calculate_snippet_char_bounds(chars.len(), first_match_char_idx);

    let mut snippet = String::with_capacity(MAX_SNIPPET_CHARS);
    if add_leading_ellipsis {
        snippet.push_str(SNIPPET_ELLIPSIS);
    }
    for &c in chars.get(start_char..end_char).unwrap_or(&[]) {
        snippet.push(c);
    }
    if add_trailing_ellipsis {
        snippet.push_str(SNIPPET_ELLIPSIS);
    }

    let highlights = find_highlights_in_snippet(&snippet, query_terms);
    (snippet, highlights)
}

fn find_first_match_char_idx(
    source_mapped: &LowercaseMappedText,
    query_terms: &[String],
) -> Option<usize> {
    let mut earliest_byte = None;

    for term in query_terms {
        if term.is_empty() {
            continue;
        }
        if let Some((byte_idx, matched_str)) = source_mapped.lower.match_indices(term).next()
            && !matched_str.is_empty()
        {
            earliest_byte = match earliest_byte {
                Some(prev) if byte_idx < prev => Some(byte_idx),
                None => Some(byte_idx),
                Some(_) => earliest_byte,
            };
        }
    }

    earliest_byte.and_then(|b| source_mapped.map_lower_byte_to_orig_char_idx(b))
}

fn calculate_snippet_char_bounds(
    total_chars: usize,
    first_match_char: Option<usize>,
) -> (usize, usize, bool, bool) {
    let radius = DEFAULT_SEARCH_SNIPPET_RADIUS;
    let max_len = MAX_SNIPPET_CHARS;

    let (start, end) = match first_match_char {
        Some(idx) => {
            let s = idx.saturating_sub(radius);
            let e = (s.saturating_add(max_len)).min(total_chars);
            let adjusted_s = if e == total_chars {
                total_chars.saturating_sub(max_len)
            } else {
                s
            };
            (adjusted_s, e)
        }
        None => (0, max_len.min(total_chars)),
    };

    let leading_ellipsis = start > 0;
    let trailing_ellipsis = end < total_chars;
    (start, end, leading_ellipsis, trailing_ellipsis)
}

fn find_highlights_in_snippet(snippet: &str, query_terms: &[String]) -> Vec<HighlightOffset> {
    let mapped = LowercaseMappedText::from_source(snippet);
    let mut spans = Vec::new();

    for term in query_terms {
        if term.is_empty() {
            continue;
        }
        let term_len_bytes = term.len();
        for (lower_start, matched_str) in mapped.lower.match_indices(term) {
            if matched_str.is_empty() {
                continue;
            }
            let lower_end = lower_start.saturating_add(term_len_bytes);
            if let Some((orig_start, orig_end)) =
                mapped.map_lower_span_to_orig_bytes(lower_start, lower_end)
                && snippet.is_char_boundary(orig_start)
                && snippet.is_char_boundary(orig_end)
            {
                spans.push(HighlightOffset::new(orig_start, orig_end));
            }
        }
    }

    spans.sort_by(|a, b| a.start.cmp(&b.start).then_with(|| a.end.cmp(&b.end)));
    merge_overlapping_spans(spans)
}

fn merge_overlapping_spans(spans: Vec<HighlightOffset>) -> Vec<HighlightOffset> {
    let mut merged = Vec::with_capacity(spans.len());
    for span in spans {
        if let Some(last) = merged.last_mut() {
            let last_ref: &mut HighlightOffset = last;
            if span.start <= last_ref.end {
                last_ref.end = last_ref.end.max(span.end);
                continue;
            }
        }
        merged.push(span);
    }
    merged
}

/// Maximum number of message nodes indexed in RAM per [`ConversationTree`].
pub const MAX_INDEXED_NODES_PER_TREE: usize = 256;

/// Maximum bytes of text indexed per message node in [`ConversationSearchIndex`].
pub const MAX_INDEXED_NODE_TEXT_BYTES: usize = 4 * 1024;

fn extract_searchable_node_text(node: &crate::tree::MessageNode) -> String {
    node.message
        .extract_bounded_searchable_text(MAX_INDEXED_NODE_TEXT_BYTES)
}

/// Builds an initial search index by loading and indexing all conversation trees from storage.
pub async fn build_initial_search_index(
    store: &std::sync::Arc<dyn crate::store::ConversationStore>,
) -> ConversationSearchIndex {
    let mut initial_search_index = ConversationSearchIndex::new();
    match store.load_index().await {
        Ok(summaries) => {
            for summary in summaries {
                match store.load_conversation(&summary.id).await {
                    Ok(tree) => {
                        initial_search_index.index_tree(&tree);
                    }
                    Err(err) => {
                        tracing::warn!("Failed loading conversation {}: {err:?}", summary.id);
                    }
                }
            }
        }
        Err(err) => {
            tracing::warn!("Failed loading conversation index: {err:?}");
        }
    }
    initial_search_index
}

#[cfg(test)]
mod trajectory_search_tests {
    use flm_agent::{ContentPart, Message, MessageId, MessageMeta, Role, ToolCallId};

    use super::*;
    use crate::{
        tree::{ConversationTree, MessageNode},
        types::{BranchId, ConversationId, PresetId},
    };

    #[test]
    fn conversation_search_index_matches_reasoning_tool_calls_and_outputs() {
        let mut tree =
            ConversationTree::new(ConversationId::new("conv_audit"), PresetId::default());
        let msg_id = MessageId::new("step_1");
        let msg = Message {
            id: msg_id.clone(),
            role: Role::Assistant,
            content: vec![
                ContentPart::Reasoning(
                    "Inspecting kernel slab allocator for use-after-free".to_owned(),
                ),
                ContentPart::ToolCall {
                    id: ToolCallId::new("call_1"),
                    name: "grep_trajectories".to_owned(),
                    arguments: r#"{"query":"kfree_rcu_mightsleep"}"#.to_owned(),
                },
                ContentPart::ToolResult {
                    id: ToolCallId::new("call_1"),
                    output: "matched 3 frames in mm/slab_common.c".to_owned(),
                    is_error: false,
                },
            ],
            meta: MessageMeta::default(),
        };
        tree.nodes.insert(
            msg_id.clone(),
            MessageNode {
                id: msg_id,
                parent: None,
                children: Vec::new(),
                message: msg,
                branch_id: BranchId::new("b_1"),
                created_at: 1_700_000_000,
                attachments: Vec::new(),
                checkpoint_id: None,
                execution_status: None,
                model_binding: None,
                resolved_content_parts: Vec::new(),
                tool_timings: Vec::new(),
            },
        );

        let mut index = ConversationSearchIndex::new();
        index.index_tree(&tree);

        let reasoning_hits = index.search("use-after-free", 5);
        assert_eq!(reasoning_hits.len(), 1);
        assert!(reasoning_hits[0].snippet.contains("use-after-free"));

        let tool_call_hits = index.search("kfree_rcu_mightsleep", 5);
        assert_eq!(tool_call_hits.len(), 1);

        let tool_result_hits = index.search("slab_common.c", 5);
        assert_eq!(tool_result_hits.len(), 1);
    }
}
