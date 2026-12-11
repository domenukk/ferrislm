//! DOM and HTML structural processing, tag sanitization, and interactive element extraction
//! for the local workspace webview tool (`L158.A`).
//!
//! Normative Reference: `docs/design/web_sandbox_and_browser.md` §3.4.

pub(crate) const NOISE_TAGS: &[&str] = &[
    "script", "style", "iframe", "object", "embed", "template", "svg", "noscript", "canvas", "head",
];
pub(crate) const STANDARD_INTERACTIVE_TAGS: &[&str] =
    &["button", "input", "textarea", "select", "a"];

pub(crate) fn strip_hidden_and_noise_elements(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let mut out = String::with_capacity(html.len());
    let mut idx = 0;
    while idx < html.len() {
        if html[idx..].starts_with("<!--") {
            let Some(comment_end) = html[idx..].find("-->") else {
                break;
            };
            idx += comment_end + 3;
            continue;
        }
        let mut skipped = false;
        for &tag in NOISE_TAGS {
            if lower[idx..].starts_with(&format!("<{tag}"))
                && is_tag_name_boundary(&lower[idx + 1 + tag.len()..])
            {
                if let Some(end) = find_matching_close_tag_end(html, &lower, idx, tag) {
                    idx = end;
                    skipped = true;
                    break;
                } else if let Some(self_close) = html[idx..].find('>') {
                    idx += self_close + 1;
                    skipped = true;
                    break;
                }
            }
        }
        if skipped {
            continue;
        }
        if lower[idx..].starts_with('<')
            && let Some(tag_end) = html[idx..].find('>')
            && is_hidden_tag_str(&lower[idx..=idx + tag_end])
        {
            let tag_name = lower[idx + 1..=idx + tag_end]
                .split([' ', '>', '/', '\t', '\n', '\r'])
                .next()
                .unwrap_or("")
                .trim();
            if !tag_name.is_empty()
                && let Some(end) = find_matching_close_tag_end(html, &lower, idx, tag_name)
            {
                idx = end;
                continue;
            }
        }
        let Some(ch) = html[idx..].chars().next() else {
            break;
        };
        out.push(ch);
        idx += ch.len_utf8();
    }
    out
}

fn is_tag_name_boundary(after_name: &str) -> bool {
    after_name
        .chars()
        .next()
        .is_none_or(|c| matches!(c, ' ' | '>' | '/' | '\t' | '\n' | '\r'))
}

fn find_matching_close_tag_end(
    html: &str,
    lower: &str,
    open_tag_start: usize,
    tag_name: &str,
) -> Option<usize> {
    let open_end_rel = html[open_tag_start..].find('>')?;
    let open_end = open_tag_start + open_end_rel;
    if html[open_tag_start..=open_end].trim_end().ends_with("/>") {
        return Some(open_end + 1);
    }
    let open_pat = format!("<{tag_name}");
    let close_pat = format!("</{tag_name}");
    let mut depth = 1usize;
    let mut cursor = open_end + 1;
    while let Some(lt_rel) = lower[cursor..].find('<') {
        let pos = cursor + lt_rel;
        if html[pos..].starts_with("<!--") {
            let comment_end = html[pos..].find("-->")?;
            cursor = pos + comment_end + 3;
            continue;
        }
        let gt_rel = html[pos..].find('>')?;
        let tag_end = pos + gt_rel;
        let tag_slice = &lower[pos..=tag_end];
        if let Some(after_close) = tag_slice.strip_prefix(&close_pat)
            && is_tag_name_boundary(after_close)
        {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(tag_end + 1);
            }
        } else if let Some(after_open) = tag_slice.strip_prefix(&open_pat)
            && is_tag_name_boundary(after_open)
            && !tag_slice.trim_end().ends_with("/>")
        {
            depth = depth.saturating_add(1);
        }
        cursor = tag_end + 1;
    }
    None
}

pub(crate) fn is_hidden_tag_str(lower_tag_str: &str) -> bool {
    const HIDDEN_PATS: &[&str] = &[
        "display:none",
        "display: none",
        "visibility:hidden",
        "visibility: hidden",
        "font-size:0",
        "font-size: 0",
        "clip:rect(0,0,0,0)",
        "clip: rect(0, 0, 0, 0)",
        "clip-path:inset(100%)",
        "clip-path: inset(100%)",
        " hidden",
        "aria-hidden=\"true\"",
        "aria-hidden='true'",
    ];
    if HIDDEN_PATS.iter().any(|pat| lower_tag_str.contains(pat)) {
        return true;
    }
    has_zero_opacity_style(lower_tag_str)
}

fn has_zero_opacity_style(lower_tag_str: &str) -> bool {
    for pat in ["opacity:0", "opacity: 0"] {
        let mut search_from = 0;
        while let Some(rel) = lower_tag_str[search_from..].find(pat) {
            let after_zero = search_from + rel + pat.len();
            let rest = &lower_tag_str[after_zero..];
            let is_nonzero_decimal = rest.strip_prefix('.').is_some_and(|dec| {
                dec.chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_digit() && c != '0')
            });
            let is_multi_digit = rest.chars().next().is_some_and(|c| c.is_ascii_digit());
            if !is_nonzero_decimal && !is_multi_digit {
                return true;
            }
            search_from = after_zero;
        }
    }
    false
}

fn collect_hidden_and_comment_ranges(html: &str, lower: &str) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut idx = 0;
    while idx < html.len() {
        if html[idx..].starts_with("<!--") {
            let end = html[idx..]
                .find("-->")
                .map_or(html.len(), |rel| idx + rel + 3);
            ranges.push((idx, end));
            idx = end;
            continue;
        }
        let mut skipped = false;
        for &tag in NOISE_TAGS {
            if lower[idx..].starts_with(&format!("<{tag}"))
                && is_tag_name_boundary(&lower[idx + 1 + tag.len()..])
            {
                if let Some(end) = find_matching_close_tag_end(html, lower, idx, tag) {
                    ranges.push((idx, end));
                    idx = end;
                    skipped = true;
                    break;
                } else if let Some(self_close) = html[idx..].find('>') {
                    let end = idx + self_close + 1;
                    ranges.push((idx, end));
                    idx = end;
                    skipped = true;
                    break;
                }
            }
        }
        if skipped {
            continue;
        }
        if lower[idx..].starts_with('<')
            && let Some(tag_end) = html[idx..].find('>')
            && is_hidden_tag_str(&lower[idx..=idx + tag_end])
        {
            let tag_name = lower[idx + 1..=idx + tag_end]
                .split([' ', '>', '/', '\t', '\n', '\r'])
                .next()
                .unwrap_or("")
                .trim();
            if !tag_name.is_empty()
                && let Some(end) = find_matching_close_tag_end(html, lower, idx, tag_name)
            {
                ranges.push((idx, end));
                idx = end;
                continue;
            }
        }
        let Some(ch) = html[idx..].chars().next() else {
            break;
        };
        idx += ch.len_utf8();
    }
    ranges
}

fn is_pos_in_ranges(pos: usize, ranges: &[(usize, usize)]) -> bool {
    ranges.iter().any(|&(start, end)| pos >= start && pos < end)
}

pub(crate) fn extract_tag_content(html: &str, tag: &str) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    let open_pos = lower.find(&format!("<{tag}"))?;
    let after_open = html[open_pos..].find('>')? + open_pos + 1;
    let close_pos = lower[after_open..].find(&format!("</{tag}>"))? + after_open;
    (after_open <= close_pos).then(|| html[after_open..close_pos].trim().to_owned())
}

pub(crate) fn strip_tags(html: &str) -> String {
    let clean = strip_hidden_and_noise_elements(html);
    let mut out = String::with_capacity(clean.len());
    let mut in_tag = false;
    for ch in clean.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    crate::tools::webview_runtime::neutralize_page_text(&out)
        .split_whitespace()
        .collect::<Vec<&str>>()
        .join(" ")
}

pub(crate) fn collect_interactive_tag_spans(html: &str) -> Vec<(usize, usize, Option<String>)> {
    let mut spans = Vec::new();
    let lower = html.to_ascii_lowercase();
    let hidden_ranges = collect_hidden_and_comment_ranges(html, &lower);
    for &tag in STANDARD_INTERACTIVE_TAGS {
        let pat = format!("<{tag}");
        let mut offset = 0;
        while let Some(rel) = lower[offset..].find(&pat) {
            let abs_start = offset + rel;
            let after_name = abs_start + pat.len();
            if let Some(next_ch) = lower[after_name..].chars().next()
                && !matches!(next_ch, ' ' | '>' | '/' | '\t' | '\n' | '\r')
            {
                offset = after_name;
                continue;
            }
            let Some(tag_end_rel) = html[abs_start..].find('>') else {
                break;
            };
            let abs_end = abs_start + tag_end_rel;
            if !is_pos_in_ranges(abs_start, &hidden_ranges)
                && !is_hidden_tag_str(&lower[abs_start..=abs_end])
            {
                spans.push((
                    abs_start,
                    abs_end,
                    extract_attr_value(&html[abs_start..=abs_end], "data-flm-ref"),
                ));
            }
            offset = abs_end + 1;
        }
    }
    let mut offset = 0;
    while let Some(lt_rel) = lower[offset..].find('<') {
        let abs_start = offset + lt_rel;
        let Some(tag_end_rel) = html[abs_start..].find('>') else {
            break;
        };
        let abs_end = abs_start + tag_end_rel;
        offset = abs_end + 1;
        if is_pos_in_ranges(abs_start, &hidden_ranges) {
            continue;
        }
        let lower_tag = &lower[abs_start..=abs_end];
        if lower_tag.starts_with("</")
            || lower_tag.starts_with("<!")
            || is_hidden_tag_str(lower_tag)
        {
            continue;
        }
        let tag_name = lower_tag[1..]
            .split([' ', '>', '/', '\t', '\n', '\r'])
            .next()
            .unwrap_or("");
        if tag_name.is_empty()
            || STANDARD_INTERACTIVE_TAGS.contains(&tag_name)
            || NOISE_TAGS.contains(&tag_name)
        {
            continue;
        }
        let has_aria_role = matches!(
            extract_attr_value(lower_tag, "role").as_deref(),
            Some("button" | "link" | "tab")
        );
        let has_contenteditable = lower_tag.contains("contenteditable")
            && extract_attr_value(lower_tag, "contenteditable").as_deref() != Some("false");
        if has_aria_role || has_contenteditable {
            spans.push((
                abs_start,
                abs_end,
                extract_attr_value(&html[abs_start..=abs_end], "data-flm-ref"),
            ));
        }
    }
    spans
}

pub(crate) fn find_interactive_elements(
    html: &str,
) -> Vec<crate::tools::webview::DomElementSnapshot> {
    let mut elements = Vec::new();
    let lower = html.to_ascii_lowercase();
    for (idx, (abs_start, abs_end, existing_ref)) in
        collect_interactive_tag_spans(html).into_iter().enumerate()
    {
        let tag_str = &html[abs_start..=abs_end];
        let tag = lower[abs_start + 1..=abs_end]
            .split([' ', '>', '/', '\t', '\n', '\r'])
            .next()
            .unwrap_or("div")
            .to_owned();
        let ref_id = existing_ref.unwrap_or_else(|| format!("e{}", idx + 1));
        let id = extract_attr_value(tag_str, "id");
        let classes = extract_attr_value(tag_str, "class").map_or_else(Vec::new, |c| {
            c.split_whitespace().map(str::to_owned).collect()
        });
        let sel = id.as_ref().map_or_else(|| tag.clone(), |v| format!("#{v}"));
        let close_pat = format!("</{tag}>");
        let text = if let Some(val_attr) =
            extract_attr_value(tag_str, "value").filter(|v| !v.is_empty())
        {
            val_attr
        } else if let Some(close) = lower[abs_end + 1..].find(&close_pat) {
            strip_tags(&html[abs_end + 1..abs_end + 1 + close])
        } else {
            extract_attr_value(tag_str, "placeholder").unwrap_or_else(|| tag.clone())
        };
        let count_u32 = u32::try_from(elements.len()).unwrap_or(0);
        elements.push(crate::tools::webview::DomElementSnapshot {
            ref_id,
            tag,
            id,
            classes,
            selector: sel,
            text,
            bounding_box: crate::tools::webview::DomBoundingBox {
                x: 16.0,
                y: f64::from(count_u32) * 56.0 + 40.0,
                width: 160.0,
                height: 48.0,
            },
            is_interactive: true,
            is_visible: true,
        });
    }
    elements
}

pub(crate) fn extract_attr_value(tag_str: &str, attr: &str) -> Option<String> {
    let lower = tag_str.to_ascii_lowercase();
    for quote in ['"', '\''] {
        let prefix = format!("{attr}={quote}");
        if let Some(pos) = lower.find(&prefix)
            && let val_start = pos + prefix.len()
            && let Some(end) = tag_str[val_start..].find(quote)
        {
            return Some(tag_str[val_start..val_start + end].to_owned());
        }
    }
    None
}
