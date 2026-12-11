#![forbid(unsafe_code)]
//! HTML fragment parser and CSS selector matcher for [`super::dom_tree::DomTree`].

use std::collections::BTreeMap;

use super::dom_tree::{DomNode, DomNodeKind, DomTree};
use crate::tools::webview_runtime::normalize_ref_selector;

pub(super) const VOID_HTML_TAGS: &[&str] = &[
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source",
    "track", "wbr",
];

pub(super) const RAW_TEXT_TAGS: &[&str] = &["script", "style", "noscript", "template"];

pub(super) fn parse_fragment_into(tree: &mut DomTree, root_parent: usize, html: &str) {
    let mut rest = html;
    let mut open_stack: Vec<usize> = vec![root_parent];

    while !rest.is_empty() {
        let current_parent = open_stack.last().copied().unwrap_or(root_parent);
        if let Some(after_comment_open) = rest.strip_prefix("<!--") {
            rest = after_comment_open
                .split_once("-->")
                .map_or("", |(_, tail)| tail);
            continue;
        }
        if rest.starts_with("<!") || rest.starts_with("<?") {
            rest = rest.split_once('>').map_or("", |(_, tail)| tail);
            continue;
        }
        if let Some(after_lt) = rest.strip_prefix('<') {
            let Some(gt_rel) = find_tag_close(after_lt) else {
                break;
            };
            let Some((tag_body_raw, after_tag_inclusive)) = after_lt.split_at_checked(gt_rel)
            else {
                break;
            };
            rest = after_tag_inclusive.strip_prefix('>').unwrap_or("");
            let tag_body = tag_body_raw.trim();

            if let Some(close_raw) = tag_body.strip_prefix('/') {
                let close_tag = close_raw
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if let Some(match_idx) = open_stack.iter().rposition(|&nid| {
                    nid != root_parent
                        && tree.node(nid).and_then(DomNode::tag_name) == Some(close_tag.as_str())
                }) {
                    open_stack.truncate(match_idx);
                }
                continue;
            }

            let self_closing = tag_body.ends_with('/');
            let clean_body = tag_body.strip_suffix('/').unwrap_or(tag_body).trim();
            let (raw_tag, raw_attrs) = split_tag_and_attrs(clean_body);
            let tag_lower = raw_tag.to_ascii_lowercase();
            if tag_lower.is_empty() {
                continue;
            }

            let Ok(elem_id) = tree.create_element(&tag_lower) else {
                break;
            };
            for (k, v) in parse_html_attributes(raw_attrs) {
                if let Err(err) = tree.set_attribute(elem_id, &k, &v) {
                    tracing::trace!(error = %err, attr = %k, "stopped adding attributes at budget");
                    break;
                }
            }
            if let Err(err) = tree.append_child(current_parent, elem_id) {
                tracing::trace!(error = %err, "failed attaching parsed element");
                break;
            }

            if RAW_TEXT_TAGS.contains(&tag_lower.as_str()) && !self_closing {
                let end_pat = format!("</{tag_lower}>");
                let lower_tail = rest.to_ascii_lowercase();
                if let Some(close_rel) = lower_tail.find(&end_pat)
                    && let Some((raw_inner, after_raw)) = rest.split_at_checked(close_rel)
                {
                    if !raw_inner.is_empty()
                        && let Ok(txt_id) = tree.create_text_node(raw_inner)
                        && let Err(err) = tree.append_child(elem_id, txt_id)
                    {
                        tracing::trace!(error = %err, "failed attaching raw text node");
                    }
                    rest = after_raw.get(end_pat.len()..).unwrap_or("");
                } else {
                    rest = "";
                }
                continue;
            }

            if !self_closing && !VOID_HTML_TAGS.contains(&tag_lower.as_str()) {
                open_stack.push(elem_id);
            }
        } else {
            let (text_slice, next_rest) = match rest.find('<') {
                Some(idx) => rest.split_at_checked(idx).unwrap_or((rest, "")),
                None => (rest, ""),
            };
            let text = decode_basic_html_entities(text_slice);
            if !text.is_empty()
                && let Ok(txt_id) = tree.create_text_node(&text)
                && let Err(err) = tree.append_child(current_parent, txt_id)
            {
                tracing::trace!(error = %err, "failed attaching parsed text node");
            }
            rest = next_rest;
        }
    }
}

pub(super) fn collect_matching_elements(
    tree: &DomTree,
    scope_id: usize,
    raw_selector: &str,
    first_only: bool,
    out: &mut Vec<usize>,
) {
    let trimmed = raw_selector.trim();
    if trimmed.is_empty() {
        return;
    }
    let normalized_ref = normalize_ref_selector(trimmed).map(str::to_ascii_lowercase);
    let selector_branches: Vec<Vec<&str>> = trimmed
        .split(',')
        .map(|branch| branch.split_whitespace().collect::<Vec<_>>())
        .filter(|parts| !parts.is_empty())
        .collect();

    let mut stack: Vec<usize> = tree
        .node(scope_id)
        .map_or_else(Vec::new, |n| n.children.iter().rev().copied().collect());

    while let Some(nid) = stack.pop() {
        if let Some(node) = tree.node(nid) {
            if node.is_element() {
                let matched = if let Some(ref rid) = normalized_ref {
                    node.attr("data-flm-ref")
                        .is_some_and(|v| v.eq_ignore_ascii_case(rid))
                } else {
                    selector_branches
                        .iter()
                        .any(|chain| matches_descendant_chain(tree, nid, chain))
                };
                if matched {
                    out.push(nid);
                    if first_only {
                        return;
                    }
                }
            }
            for &child_id in node.children.iter().rev() {
                stack.push(child_id);
            }
        }
    }
}

fn matches_descendant_chain(tree: &DomTree, node_id: usize, chain: &[&str]) -> bool {
    let Some((&last, rest)) = chain.split_last() else {
        return false;
    };
    if !matches_compound_selector(tree, node_id, last) {
        return false;
    }
    if rest.is_empty() {
        return true;
    }
    let mut cursor = tree.node(node_id).and_then(|n| n.parent);
    let mut remaining = rest;
    while let Some(pid) = cursor {
        if let Some((&want, prev)) = remaining.split_last()
            && matches_compound_selector(tree, pid, want)
        {
            if prev.is_empty() {
                return true;
            }
            remaining = prev;
        }
        cursor = tree.node(pid).and_then(|n| n.parent);
    }
    false
}

fn matches_compound_selector(tree: &DomTree, node_id: usize, compound: &str) -> bool {
    let Some(DomNode {
        kind: DomNodeKind::Element { tag, attrs, .. },
        ..
    }) = tree.node(node_id)
    else {
        return false;
    };
    let clean = compound.trim();
    if clean == "*" {
        return true;
    }
    let mut rest = clean;
    let tag_end = rest.find(['#', '.', '[']).unwrap_or(rest.len());
    if tag_end > 0 {
        let Some((want_tag, after_tag)) = rest.split_at_checked(tag_end) else {
            return false;
        };
        if !tag.eq_ignore_ascii_case(want_tag) {
            return false;
        }
        rest = after_tag;
    }
    while !rest.is_empty() {
        if let Some(after_hash) = rest.strip_prefix('#') {
            let end = after_hash.find(['#', '.', '[']).unwrap_or(after_hash.len());
            let Some((want_id, tail)) = after_hash.split_at_checked(end) else {
                return false;
            };
            if attrs.get("id").map(String::as_str) != Some(want_id) {
                return false;
            }
            rest = tail;
        } else if let Some(after_dot) = rest.strip_prefix('.') {
            let end = after_dot.find(['#', '.', '[']).unwrap_or(after_dot.len());
            let Some((want_cls, tail)) = after_dot.split_at_checked(end) else {
                return false;
            };
            let has_cls = attrs
                .get("class")
                .is_some_and(|c| c.split_whitespace().any(|tok| tok == want_cls));
            if !has_cls {
                return false;
            }
            rest = tail;
        } else if let Some(after_br) = rest.strip_prefix('[') {
            let Some((expr_raw, after_close)) = after_br.split_once(']') else {
                return false;
            };
            let expr = expr_raw.trim();
            if let Some((attr_k, attr_v)) = expr.split_once('=') {
                let key = attr_k.trim().to_ascii_lowercase();
                let val = strip_quotes(attr_v.trim());
                if attrs.get(&key).map(String::as_str) != Some(val) {
                    return false;
                }
            } else if !attrs.contains_key(&expr.to_ascii_lowercase()) {
                return false;
            }
            rest = after_close;
        } else {
            return false;
        }
    }
    true
}

fn find_tag_close(slice: &str) -> Option<usize> {
    let mut quote: Option<u8> = None;
    for (idx, &b) in slice.as_bytes().iter().enumerate() {
        if let Some(q) = quote {
            if b == q {
                quote = None;
            }
        } else if b == b'"' || b == b'\'' {
            quote = Some(b);
        } else if b == b'>' {
            return Some(idx);
        }
    }
    None
}

fn split_tag_and_attrs(raw: &str) -> (&str, &str) {
    let end = raw
        .find(|c: char| c.is_whitespace() || c == '/')
        .unwrap_or(raw.len());
    raw.split_at_checked(end)
        .map_or((raw, ""), |(tag, attrs)| (tag, attrs.trim()))
}

fn parse_html_attributes(raw: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut rest = raw.trim_start();
    while !rest.is_empty() {
        let name_end = rest
            .find(|c: char| c.is_whitespace() || c == '=')
            .unwrap_or(rest.len());
        let Some((name_slice, after_name)) = rest.split_at_checked(name_end) else {
            break;
        };
        let name = name_slice.to_ascii_lowercase();
        let after_ws = after_name.trim_start();
        let (val, next_rest) = if let Some(after_eq) = after_ws.strip_prefix('=') {
            let v_start = after_eq.trim_start();
            if let Some(after_dq) = v_start.strip_prefix('"') {
                after_dq.split_once('"').map_or_else(
                    || (decode_basic_html_entities(after_dq), ""),
                    |(v, tail)| (decode_basic_html_entities(v), tail),
                )
            } else if let Some(after_sq) = v_start.strip_prefix('\'') {
                after_sq.split_once('\'').map_or_else(
                    || (decode_basic_html_entities(after_sq), ""),
                    |(v, tail)| (decode_basic_html_entities(v), tail),
                )
            } else {
                let v_end = v_start.find(char::is_whitespace).unwrap_or(v_start.len());
                v_start.split_at_checked(v_end).map_or_else(
                    || (decode_basic_html_entities(v_start), ""),
                    |(v, tail)| (decode_basic_html_entities(v), tail),
                )
            }
        } else {
            (String::new(), after_ws)
        };
        if !name.is_empty() {
            out.push((name, val));
        }
        rest = next_rest.trim_start();
    }
    out
}

pub(super) fn parse_inline_style_into(raw_style: &str, styles: &mut BTreeMap<String, String>) {
    for decl in raw_style.split(';') {
        if let Some((k, v)) = decl.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_owned();
            if !key.is_empty() {
                styles.insert(key, val);
            }
        }
    }
}

pub(super) fn is_element_hidden(
    attrs: &BTreeMap<String, String>,
    styles: &BTreeMap<String, String>,
) -> bool {
    if attrs.contains_key("hidden") {
        return true;
    }
    if styles
        .get("display")
        .is_some_and(|v| v.eq_ignore_ascii_case("none"))
    {
        return true;
    }
    if styles
        .get("visibility")
        .is_some_and(|v| v.eq_ignore_ascii_case("hidden"))
    {
        return true;
    }
    false
}

pub(super) fn camel_to_kebab(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii_uppercase() {
            out.push('-');
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

pub(super) fn collapse_whitespace(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn strip_quotes(s: &str) -> &str {
    s.strip_prefix('"')
        .and_then(|x| x.strip_suffix('"'))
        .or_else(|| s.strip_prefix('\'').and_then(|x| x.strip_suffix('\'')))
        .unwrap_or(s)
}

fn decode_basic_html_entities(raw: &str) -> String {
    if !raw.contains('&') {
        return raw.to_owned();
    }
    raw.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ")
}
