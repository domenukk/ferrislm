#![forbid(unsafe_code)]
//! Strongly-typed pure-Rust HTML DOM tree with strict node & text-byte budgets for the headless
//! `boa_engine` (`dom-js`) fallback (`L188.G(4)`).

use std::collections::BTreeMap;

use super::dom_parser::{
    RAW_TEXT_TAGS, VOID_HTML_TAGS, camel_to_kebab, collapse_whitespace, collect_matching_elements,
    is_element_hidden, parse_fragment_into, parse_inline_style_into,
};
use crate::tools::{
    webview::{DomBoundingBox, DomElementSnapshot, DomSnapshot, ViewportSize},
    webview_runtime::{build_aria_ref_summary, sanitize_dom_snapshot},
};

/// Default hard cap on DOM nodes per session to prevent allocation `DoS`.
pub const DEFAULT_MAX_DOM_NODES: usize = 4_096;
/// Default hard cap on cumulative text bytes stored in DOM nodes (1 MiB).
pub const DEFAULT_MAX_DOM_TEXT_BYTES: usize = 1_048_576;
/// Stable node identifier of the document root container.
pub(crate) const DOCUMENT_ROOT_NODE_ID: usize = 0;

const INTERACTIVE_TAGS: &[&str] = &["a", "button", "input", "select", "textarea", "summary"];

/// Kind of node inside [`DomTree`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DomNodeKind {
    /// Document root container.
    Document,
    /// Element node with lowercase tag name, attribute map, and inline CSS styles.
    Element {
        /// Lowercase HTML tag name.
        tag: String,
        /// Lowercase attribute name -> value map.
        attrs: BTreeMap<String, String>,
        /// Lowercase kebab-case CSS property -> value map.
        styles: BTreeMap<String, String>,
    },
    /// Raw text node.
    Text(String),
}

/// One node stored in [`DomTree`].
#[derive(Debug, Clone)]
pub struct DomNode {
    /// Stable numeric node identifier (`0` is always the Document root).
    pub id: usize,
    /// Node variant and data.
    pub kind: DomNodeKind,
    /// Parent node ID (`None` for Document root or detached nodes).
    pub parent: Option<usize>,
    /// Ordered child node IDs.
    pub children: Vec<usize>,
}

impl DomNode {
    /// Returns the lowercase tag name if this node is an element.
    #[must_use]
    pub const fn tag_name(&self) -> Option<&str> {
        match &self.kind {
            DomNodeKind::Element { tag, .. } => Some(tag.as_str()),
            DomNodeKind::Document | DomNodeKind::Text(_) => None,
        }
    }

    /// Reads an attribute case-insensitively if this node is an element.
    #[must_use]
    pub fn attr(&self, name: &str) -> Option<&str> {
        let lower = name.to_ascii_lowercase();
        match &self.kind {
            DomNodeKind::Element { attrs, .. } => attrs.get(&lower).map(String::as_str),
            DomNodeKind::Document | DomNodeKind::Text(_) => None,
        }
    }

    /// Returns `true` if this node is an HTML element.
    #[must_use]
    pub const fn is_element(&self) -> bool {
        matches!(self.kind, DomNodeKind::Element { .. })
    }
}

/// Bounded pure-Rust HTML DOM tree supporting queries, mutations, and [`DomSnapshot`] synthesis.
#[derive(Debug, Clone)]
pub struct DomTree {
    nodes: Vec<DomNode>,
    max_nodes: usize,
    max_text_bytes: usize,
    total_text_bytes: usize,
    title_override: Option<String>,
    body_id: Option<usize>,
    html_id: Option<usize>,
}

impl DomTree {
    /// Creates an empty document tree with explicit memory budgets.
    #[must_use]
    pub fn new(max_nodes: usize, max_text_bytes: usize) -> Self {
        let root = DomNode {
            id: 0,
            kind: DomNodeKind::Document,
            parent: None,
            children: Vec::new(),
        };
        Self {
            nodes: vec![root],
            max_nodes: max_nodes.max(16),
            max_text_bytes: max_text_bytes.max(1024),
            total_text_bytes: 0,
            title_override: None,
            body_id: None,
            html_id: None,
        }
    }

    /// Parses an HTML document into a bounded [`DomTree`].
    #[must_use]
    pub fn from_html(html: &str, max_nodes: usize, max_text_bytes: usize) -> Self {
        let mut tree = Self::new(max_nodes, max_text_bytes);
        parse_fragment_into(&mut tree, 0, html);
        tree.refresh_landmark_ids();
        if tree.body_id.is_none() {
            match tree.create_element("body") {
                Ok(body_id) => {
                    let existing_root_children = tree
                        .nodes
                        .first()
                        .map_or_else(Vec::new, |r| r.children.clone());
                    match tree.append_child(0, body_id) {
                        Ok(()) => {
                            for child_id in existing_root_children {
                                if child_id != body_id
                                    && tree.nodes.get(child_id).and_then(DomNode::tag_name)
                                        != Some("html")
                                    && tree.nodes.get(child_id).and_then(DomNode::tag_name)
                                        != Some("head")
                                    && let Err(err) = tree.append_child(body_id, child_id)
                                {
                                    tracing::trace!(error = %err, child_id, "failed reparenting node into synthetic body");
                                }
                            }
                            tree.body_id = Some(body_id);
                        }
                        Err(err) => {
                            tracing::trace!(error = %err, "failed attaching synthetic body to document");
                        }
                    }
                }
                Err(err) => {
                    tracing::trace!(error = %err, "failed creating synthetic body element");
                }
            }
        }
        tree.assign_deterministic_refs();
        tree
    }

    /// Returns the `<body>` element node ID, if present.
    #[must_use]
    pub const fn body_id(&self) -> Option<usize> {
        self.body_id
    }

    /// Returns the `<html>` (or document root) element node ID.
    #[must_use]
    pub const fn document_element_id(&self) -> usize {
        match self.html_id {
            Some(id) => id,
            None => 0,
        }
    }

    /// Returns the number of allocated nodes in the tree.
    #[must_use]
    pub const fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Applies updated node and text-byte memory ceilings for subsequent mutations.
    pub fn set_limits(&mut self, max_nodes: usize, max_text_bytes: usize) {
        self.max_nodes = max_nodes.max(16);
        self.max_text_bytes = max_text_bytes.max(1024);
    }

    /// Looks up a node by ID.
    #[must_use]
    pub fn node(&self, id: usize) -> Option<&DomNode> {
        self.nodes.get(id)
    }

    /// Returns the current `document.title`.
    #[must_use]
    pub fn title(&self) -> String {
        if let Some(ref explicit) = self.title_override {
            return explicit.clone();
        }
        for node in &self.nodes {
            if node.tag_name() == Some("title") {
                return self.text_content(node.id).trim().to_owned();
            }
        }
        String::new()
    }

    /// Updates `document.title` cleanly within the text budget.
    ///
    /// # Errors
    /// Returns an error string if the new title exceeds the text budget.
    pub fn set_title(&mut self, new_title: &str) -> Result<(), String> {
        self.check_text_budget(new_title.len())?;
        self.title_override = Some(new_title.to_owned());
        Ok(())
    }

    fn check_text_budget(&self, incoming_bytes: usize) -> Result<(), String> {
        if self.total_text_bytes.saturating_add(incoming_bytes) > self.max_text_bytes {
            return Err(format!(
                "MemoryLimitExceeded: DOM text budget ({} bytes) exceeded",
                self.max_text_bytes
            ));
        }
        Ok(())
    }

    /// Creates a detached element node with lowercase `tag`.
    ///
    /// # Errors
    /// Returns an error if the node budget (`max_nodes`) would be exceeded.
    pub fn create_element(&mut self, tag: &str) -> Result<usize, String> {
        if self.nodes.len() >= self.max_nodes {
            return Err(format!(
                "MemoryLimitExceeded: DOM node limit ({}) exceeded",
                self.max_nodes
            ));
        }
        let id = self.nodes.len();
        self.nodes.push(DomNode {
            id,
            kind: DomNodeKind::Element {
                tag: tag.trim().to_ascii_lowercase(),
                attrs: BTreeMap::new(),
                styles: BTreeMap::new(),
            },
            parent: None,
            children: Vec::new(),
        });
        Ok(id)
    }

    /// Creates a detached text node.
    ///
    /// # Errors
    /// Returns an error if the node or text-byte budget would be exceeded.
    pub fn create_text_node(&mut self, text: &str) -> Result<usize, String> {
        if self.nodes.len() >= self.max_nodes {
            return Err(format!(
                "MemoryLimitExceeded: DOM node limit ({}) exceeded",
                self.max_nodes
            ));
        }
        self.check_text_budget(text.len())?;
        self.total_text_bytes = self.total_text_bytes.saturating_add(text.len());
        let id = self.nodes.len();
        self.nodes.push(DomNode {
            id,
            kind: DomNodeKind::Text(text.to_owned()),
            parent: None,
            children: Vec::new(),
        });
        Ok(id)
    }

    /// Appends `child_id` as the last child of `parent_id` (detaching from any previous parent).
    ///
    /// # Errors
    /// Returns an error if either node ID is invalid or would form a cycle.
    pub fn append_child(&mut self, parent_id: usize, child_id: usize) -> Result<(), String> {
        if parent_id >= self.nodes.len() || child_id >= self.nodes.len() || child_id == 0 {
            return Err(format!("invalid DOM node id ({parent_id}, {child_id})"));
        }
        if parent_id == child_id || self.is_ancestor(child_id, parent_id) {
            return Err("HierarchyRequestError: cannot append ancestor node as child".to_owned());
        }
        if let Some(prev_parent) = self.nodes.get(child_id).and_then(|n| n.parent)
            && let Some(prev_node) = self.nodes.get_mut(prev_parent)
        {
            prev_node.children.retain(|&c| c != child_id);
        }
        if let Some(child_node) = self.nodes.get_mut(child_id) {
            child_node.parent = Some(parent_id);
        }
        if let Some(parent_node) = self.nodes.get_mut(parent_id) {
            parent_node.children.push(child_id);
        }
        self.refresh_landmark_ids();
        Ok(())
    }

    /// Removes `child_id` from `parent_id`.
    ///
    /// # Errors
    /// Returns an error if `child_id` is not a child of `parent_id`.
    pub fn remove_child(&mut self, parent_id: usize, child_id: usize) -> Result<(), String> {
        let Some(parent) = self.nodes.get_mut(parent_id) else {
            return Err(format!("invalid parent node id {parent_id}"));
        };
        let before = parent.children.len();
        parent.children.retain(|&c| c != child_id);
        if parent.children.len() == before {
            return Err(format!("node {child_id} is not a child of {parent_id}"));
        }
        if let Some(child) = self.nodes.get_mut(child_id) {
            child.parent = None;
        }
        Ok(())
    }

    /// Detaches `node_id` from its current parent, if any.
    pub fn remove_node(&mut self, node_id: usize) {
        if let Some(parent_id) = self.nodes.get(node_id).and_then(|n| n.parent)
            && let Err(err) = self.remove_child(parent_id, node_id)
        {
            tracing::trace!(error = %err, parent_id, node_id, "remove_node child detach failed");
        }
    }

    fn is_ancestor(&self, possible_ancestor: usize, mut cursor: usize) -> bool {
        let mut hops = 0usize;
        while let Some(parent) = self.nodes.get(cursor).and_then(|n| n.parent) {
            if parent == possible_ancestor {
                return true;
            }
            cursor = parent;
            hops = hops.saturating_add(1);
            if hops > self.max_nodes {
                break;
            }
        }
        false
    }

    /// Sets an attribute on an element node.
    ///
    /// # Errors
    /// Returns an error if the node is not an element or text budget is exceeded.
    pub fn set_attribute(&mut self, node_id: usize, name: &str, value: &str) -> Result<(), String> {
        self.check_text_budget(name.len().saturating_add(value.len()))?;
        let key = name.trim().to_ascii_lowercase();
        let Some(node) = self.nodes.get_mut(node_id) else {
            return Err(format!("invalid node id {node_id}"));
        };
        match &mut node.kind {
            DomNodeKind::Element { attrs, styles, .. } => {
                let prev_len = attrs.get(&key).map_or(0, String::len);
                self.total_text_bytes = self
                    .total_text_bytes
                    .saturating_sub(prev_len)
                    .saturating_add(value.len());
                attrs.insert(key.clone(), value.to_owned());
                if key == "style" {
                    parse_inline_style_into(value, styles);
                }
                Ok(())
            }
            DomNodeKind::Document | DomNodeKind::Text(_) => {
                Err("setAttribute requires an Element node".to_owned())
            }
        }
    }

    /// Reads an attribute from an element node.
    #[must_use]
    pub fn get_attribute(&self, node_id: usize, name: &str) -> Option<String> {
        self.nodes
            .get(node_id)
            .and_then(|n| n.attr(name))
            .map(str::to_owned)
    }

    /// Removes an attribute from an element node.
    pub fn remove_attribute(&mut self, node_id: usize, name: &str) {
        let key = name.trim().to_ascii_lowercase();
        if let Some(DomNode {
            kind: DomNodeKind::Element { attrs, .. },
            ..
        }) = self.nodes.get_mut(node_id)
            && let Some(removed) = attrs.remove(&key)
        {
            self.total_text_bytes = self.total_text_bytes.saturating_sub(removed.len());
        }
    }

    /// Updates a single inline CSS style property (`element.style[prop] = val`).
    ///
    /// # Errors
    /// Returns an error if the node is not an element or text budget is exceeded.
    pub fn set_style_prop(
        &mut self,
        node_id: usize,
        prop: &str,
        value: &str,
    ) -> Result<(), String> {
        self.check_text_budget(prop.len().saturating_add(value.len()))?;
        let key = camel_to_kebab(prop.trim());
        let Some(DomNode {
            kind: DomNodeKind::Element { styles, .. },
            ..
        }) = self.nodes.get_mut(node_id)
        else {
            return Err("style requires an Element node".to_owned());
        };
        let prev = styles.insert(key, value.trim().to_owned());
        self.total_text_bytes = self
            .total_text_bytes
            .saturating_sub(prev.as_ref().map_or(0, String::len))
            .saturating_add(value.len());
        Ok(())
    }

    /// Reads a single inline CSS style property (`element.style[prop]`).
    #[must_use]
    pub fn get_style_prop(&self, node_id: usize, prop: &str) -> String {
        let key = camel_to_kebab(prop.trim());
        match self.nodes.get(node_id) {
            Some(DomNode {
                kind: DomNodeKind::Element { styles, .. },
                ..
            }) => styles.get(&key).map_or_else(String::new, Clone::clone),
            _ => String::new(),
        }
    }

    /// Reads concatenated text content of `node_id` and its descendants.
    #[must_use]
    pub fn text_content(&self, node_id: usize) -> String {
        let mut out = String::new();
        self.collect_text(node_id, false, &mut out);
        out
    }

    /// Reads visible text content skipping `<script>`/`<style>`/hidden elements.
    #[must_use]
    pub fn visible_text(&self, node_id: usize) -> String {
        let mut out = String::new();
        self.collect_text(node_id, true, &mut out);
        collapse_whitespace(&out)
    }

    fn collect_text(&self, node_id: usize, skip_hidden: bool, out: &mut String) {
        let Some(node) = self.nodes.get(node_id) else {
            return;
        };
        match &node.kind {
            DomNodeKind::Text(t) => {
                if !t.is_empty() {
                    if !out.is_empty() && !out.ends_with(' ') && !t.starts_with(' ') {
                        out.push(' ');
                    }
                    out.push_str(t);
                }
            }
            DomNodeKind::Element { tag, attrs, styles } => {
                if skip_hidden
                    && (RAW_TEXT_TAGS.contains(&tag.as_str()) || is_element_hidden(attrs, styles))
                {
                    return;
                }
                for &child_id in &node.children {
                    self.collect_text(child_id, skip_hidden, out);
                }
            }
            DomNodeKind::Document => {
                for &child_id in &node.children {
                    self.collect_text(child_id, skip_hidden, out);
                }
            }
        }
    }

    /// Replaces all children of `node_id` with a single text node containing `text`.
    ///
    /// # Errors
    /// Returns an error if the node ID is invalid or budgets are exceeded.
    pub fn set_text_content(&mut self, node_id: usize, text: &str) -> Result<(), String> {
        let is_text = matches!(
            self.nodes.get(node_id).map(|n| &n.kind),
            Some(DomNodeKind::Text(_))
        );
        if is_text {
            self.check_text_budget(text.len())?;
            if let Some(DomNode {
                kind: DomNodeKind::Text(existing),
                ..
            }) = self.nodes.get_mut(node_id)
            {
                self.total_text_bytes = self
                    .total_text_bytes
                    .saturating_sub(existing.len())
                    .saturating_add(text.len());
                text.clone_into(existing);
            }
            return Ok(());
        }
        let Some(node) = self.nodes.get_mut(node_id) else {
            return Err(format!("invalid node id {node_id}"));
        };
        let old_children = std::mem::take(&mut node.children);
        for c in old_children {
            if let Some(child) = self.nodes.get_mut(c) {
                child.parent = None;
            }
        }
        if !text.is_empty() {
            let txt_id = self.create_text_node(text)?;
            self.append_child(node_id, txt_id)?;
        }
        Ok(())
    }

    /// Serializes child nodes of `node_id` into HTML.
    #[must_use]
    pub fn inner_html(&self, node_id: usize) -> String {
        let mut out = String::new();
        if let Some(node) = self.nodes.get(node_id) {
            for &child_id in &node.children {
                self.serialize_node(child_id, &mut out);
            }
        }
        out
    }

    /// Replaces children of `node_id` by parsing an HTML fragment.
    ///
    /// # Errors
    /// Returns an error if the node ID is invalid or budgets are exceeded.
    pub fn set_inner_html(&mut self, node_id: usize, html: &str) -> Result<(), String> {
        self.check_text_budget(html.len())?;
        let Some(node) = self.nodes.get_mut(node_id) else {
            return Err(format!("invalid node id {node_id}"));
        };
        let old_children = std::mem::take(&mut node.children);
        for c in old_children {
            if let Some(child) = self.nodes.get_mut(c) {
                child.parent = None;
            }
        }
        parse_fragment_into(self, node_id, html);
        self.refresh_landmark_ids();
        self.assign_deterministic_refs();
        Ok(())
    }

    /// Reads the `value` property for `<input>`/`<textarea>`/`<select>` or attribute fallback.
    #[must_use]
    pub fn get_value(&self, node_id: usize) -> String {
        let Some(node) = self.nodes.get(node_id) else {
            return String::new();
        };
        if let Some(v) = node.attr("value") {
            return v.to_owned();
        }
        if node.tag_name() == Some("textarea") {
            return self.text_content(node_id);
        }
        String::new()
    }

    /// Updates the `value` property of a form control element.
    ///
    /// # Errors
    /// Returns an error if the node is not an element or budget is exceeded.
    pub fn set_value(&mut self, node_id: usize, val: &str) -> Result<(), String> {
        self.set_attribute(node_id, "value", val)?;
        if self.nodes.get(node_id).and_then(DomNode::tag_name) == Some("textarea") {
            self.set_text_content(node_id, val)?;
        }
        Ok(())
    }

    /// Mutates or queries `classList` (`add`, `remove`, `toggle`, `contains`).
    ///
    /// # Errors
    /// Returns an error if updating the `class` attribute fails.
    pub fn class_list_op(&mut self, node_id: usize, op: &str, token: &str) -> Result<bool, String> {
        let clean = token.trim();
        if clean.is_empty() {
            return Ok(false);
        }
        let current = self.get_attribute(node_id, "class");
        let mut classes: Vec<String> = current.as_deref().map_or_else(Vec::new, |raw| {
            raw.split_whitespace().map(str::to_owned).collect()
        });
        let present = classes.iter().any(|c| c == clean);
        match op {
            "contains" => Ok(present),
            "add" => {
                if !present {
                    classes.push(clean.to_owned());
                    self.set_attribute(node_id, "class", &classes.join(" "))?;
                }
                Ok(true)
            }
            "remove" => {
                if present {
                    classes.retain(|c| c != clean);
                    self.set_attribute(node_id, "class", &classes.join(" "))?;
                }
                Ok(false)
            }
            "toggle" => {
                let next_present = if present {
                    classes.retain(|c| c != clean);
                    false
                } else {
                    classes.push(clean.to_owned());
                    true
                };
                self.set_attribute(node_id, "class", &classes.join(" "))?;
                Ok(next_present)
            }
            other => Err(format!("unsupported classList op '{other}'")),
        }
    }

    /// Finds the first connected element with matching `id` attribute.
    #[must_use]
    pub fn get_element_by_id(&self, id_val: &str) -> Option<usize> {
        let mut out = Vec::new();
        collect_matching_elements(self, 0, &format!("#{id_val}"), true, &mut out);
        out.first().copied()
    }

    /// Returns the first descendant of `root_id` matching CSS selector `selector`.
    #[must_use]
    pub fn query_selector(&self, root_id: usize, selector: &str) -> Option<usize> {
        let mut out = Vec::new();
        collect_matching_elements(self, root_id, selector, true, &mut out);
        out.first().copied()
    }

    /// Returns all descendants of `root_id` matching CSS selector `selector`.
    #[must_use]
    pub fn query_selector_all(&self, root_id: usize, selector: &str) -> Vec<usize> {
        let mut out = Vec::new();
        collect_matching_elements(self, root_id, selector, false, &mut out);
        out
    }

    /// Returns child element IDs of `node_id`.
    #[must_use]
    pub fn element_children(&self, node_id: usize) -> Vec<usize> {
        let Some(node) = self.nodes.get(node_id) else {
            return Vec::new();
        };
        node.children
            .iter()
            .copied()
            .filter(|&cid| self.nodes.get(cid).is_some_and(DomNode::is_element))
            .collect()
    }

    fn refresh_landmark_ids(&mut self) {
        self.html_id = None;
        self.body_id = None;
        for node in &self.nodes {
            match node.tag_name() {
                Some("html") if self.html_id.is_none() => self.html_id = Some(node.id),
                Some("body") if self.body_id.is_none() => self.body_id = Some(node.id),
                _ => {}
            }
        }
    }

    fn assign_deterministic_refs(&mut self) {
        let mut interactive_ids = Vec::new();
        self.collect_interactive_node_ids(0, &mut interactive_ids);
        let mut next_free_ref = interactive_ids
            .iter()
            .filter_map(|&nid| {
                self.nodes
                    .get(nid)
                    .and_then(|n| n.attr("data-flm-ref"))
                    .and_then(|r| r.strip_prefix('e'))
                    .and_then(|d| match d.parse::<usize>() {
                        Ok(n) => Some(n),
                        Err(err) => {
                            tracing::trace!(error = %err, raw = d, "non-numeric data-flm-ref suffix");
                            None
                        }
                    })
            })
            .max()
            .map_or(1, |m| m.saturating_add(1));
        for nid in interactive_ids {
            let has_ref = self
                .nodes
                .get(nid)
                .and_then(|n| n.attr("data-flm-ref"))
                .is_some();
            if !has_ref {
                let ref_id = format!("e{next_free_ref}");
                next_free_ref = next_free_ref.saturating_add(1);
                if let Err(err) = self.set_attribute(nid, "data-flm-ref", &ref_id) {
                    tracing::trace!(error = %err, nid, "stopped assigning deterministic refs at budget");
                    break;
                }
            }
        }
    }

    fn collect_interactive_node_ids(&self, scope_id: usize, out: &mut Vec<usize>) {
        let Some(node) = self.nodes.get(scope_id) else {
            return;
        };
        if let DomNodeKind::Element { tag, attrs, styles } = &node.kind {
            if RAW_TEXT_TAGS.contains(&tag.as_str()) {
                return;
            }
            let is_interactive = INTERACTIVE_TAGS.contains(&tag.as_str())
                || attrs.contains_key("onclick")
                || attrs.contains_key("contenteditable")
                || attrs.get("tabindex").is_some_and(|t| t.trim() != "-1")
                || attrs
                    .get("role")
                    .is_some_and(|r| matches!(r.as_str(), "button" | "link" | "tab" | "menuitem"));
            if is_interactive && !is_element_hidden(attrs, styles) {
                out.push(node.id);
            }
        }
        for &cid in &node.children {
            self.collect_interactive_node_ids(cid, out);
        }
    }

    /// Synthesizes a sanitized [`DomSnapshot`] from the live DOM tree.
    #[must_use]
    pub fn to_dom_snapshot(&mut self) -> DomSnapshot {
        self.assign_deterministic_refs();
        let title = {
            let t = self.title();
            if t.is_empty() {
                "Web Application".to_owned()
            } else {
                t
            }
        };
        let text_root = if let Some(id) = self.body_id {
            id
        } else {
            DOCUMENT_ROOT_NODE_ID
        };
        let full_text = self.visible_text(text_root);
        let visible_text_summary = if full_text.len() > 2048 {
            full_text.chars().take(2048).collect()
        } else {
            full_text
        };

        let mut interactive_ids = Vec::new();
        self.collect_interactive_node_ids(0, &mut interactive_ids);
        let mut elements = Vec::with_capacity(interactive_ids.len());
        for (idx, nid) in interactive_ids.into_iter().enumerate() {
            let Some(DomNode {
                kind: DomNodeKind::Element { tag, attrs, styles },
                ..
            }) = self.nodes.get(nid)
            else {
                continue;
            };
            let ref_id = attrs
                .get("data-flm-ref")
                .cloned()
                .unwrap_or_else(|| format!("e{}", idx + 1));
            let id_attr = attrs.get("id").cloned();
            let classes: Vec<String> = attrs.get("class").map_or_else(Vec::new, |c| {
                c.split_whitespace().map(str::to_owned).collect()
            });
            let selector = id_attr.as_ref().map_or_else(
                || {
                    classes
                        .first()
                        .map_or_else(|| tag.clone(), |first_cls| format!("{tag}.{first_cls}"))
                },
                |id_val| format!("#{id_val}"),
            );
            let label = if matches!(tag.as_str(), "input" | "textarea") {
                attrs
                    .get("value")
                    .or_else(|| attrs.get("placeholder"))
                    .or_else(|| attrs.get("aria-label"))
                    .cloned()
                    .unwrap_or_else(|| self.visible_text(nid))
            } else {
                let inner = self.visible_text(nid);
                if inner.is_empty() {
                    attrs
                        .get("value")
                        .or_else(|| attrs.get("aria-label"))
                        .map_or_else(String::new, Clone::clone)
                } else {
                    inner
                }
            };
            let idx_u32 = match u32::try_from(idx) {
                Ok(n) => n,
                Err(err) => {
                    tracing::trace!(error = %err, idx, "interactive element index overflowed u32");
                    u32::MAX
                }
            };
            let y_pos = f64::from(idx_u32) * 44.0 + 16.0;
            elements.push(DomElementSnapshot {
                ref_id,
                tag: tag.clone(),
                id: id_attr,
                classes,
                selector,
                text: label,
                bounding_box: DomBoundingBox {
                    x: 16.0,
                    y: y_pos,
                    width: 240.0,
                    height: 36.0,
                },
                is_interactive: true,
                is_visible: !is_element_hidden(attrs, styles),
            });
        }

        elements.sort_by_key(|el| {
            let parsed = el.ref_id.strip_prefix('e').and_then(|d| match d.parse::<usize>() {
                Ok(n) => Some(n),
                Err(err) => {
                    tracing::trace!(error = %err, ref_id = %el.ref_id, "non-numeric ref_id during sort");
                    None
                }
            });
            match parsed {
                Some(n) => (0_u8, n),
                None => (1_u8, 0),
            }
        });
        let aria_ref_summary = build_aria_ref_summary(&elements);
        sanitize_dom_snapshot(DomSnapshot {
            title,
            visible_text_summary,
            computed_viewport: ViewportSize::default(),
            overflow_detected: false,
            interactive_elements: elements,
            aria_ref_summary,
            console_errors: Vec::new(),
            network_errors: Vec::new(),
            timestamp_ms: 0,
        })
    }

    fn serialize_node(&self, node_id: usize, out: &mut String) {
        let Some(node) = self.nodes.get(node_id) else {
            return;
        };
        match &node.kind {
            DomNodeKind::Text(t) => out.push_str(t),
            DomNodeKind::Element { tag, attrs, .. } => {
                out.push('<');
                out.push_str(tag);
                for (k, v) in attrs {
                    out.push(' ');
                    out.push_str(k);
                    out.push_str("=\"");
                    out.push_str(&v.replace('"', "&quot;"));
                    out.push('"');
                }
                out.push('>');
                if !VOID_HTML_TAGS.contains(&tag.as_str()) {
                    for &cid in &node.children {
                        self.serialize_node(cid, out);
                    }
                    out.push_str("</");
                    out.push_str(tag);
                    out.push('>');
                }
            }
            DomNodeKind::Document => {
                for &cid in &node.children {
                    self.serialize_node(cid, out);
                }
            }
        }
    }
}
