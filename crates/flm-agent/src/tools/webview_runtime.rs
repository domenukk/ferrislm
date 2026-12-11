#![forbid(unsafe_code)]
//! Embedded DOM parser, deterministic `[e1]`..`[eN]` accessibility ref stamper,
//! interactive event simulator, and JavaScript snippet evaluator for `WebViewSession`.

use crate::tools::webview::{
    DomBoundingBox, DomElementSnapshot, DomSnapshot, RuntimeErrorRecord, ViewportSize,
    WebViewSession,
};
pub use crate::tools::webview_backend::{
    find_tag_attr_for_selector, render_session_screenshot_svg, trigger_hover_on_session,
    trigger_press_key_on_session, trigger_scroll_on_session, trigger_select_on_session,
};
pub(crate) use crate::tools::webview_server::{
    collect_interactive_tag_spans, extract_attr_value, extract_tag_content,
    find_interactive_elements, is_hidden_tag_str, strip_tags,
};

/// Neutralizes LLM control delimiters in a single field of attacker-controlled page text.
#[must_use]
pub fn neutralize_page_text(raw: &str) -> String {
    crate::hardening::neutralize_chatml_delimiters(raw)
}

/// Formats compact accessibility-tree reference lines (`[e1] button "Sign in" (x=120,y=45)`) (`Track L138.D.1`).
#[must_use]
pub fn build_aria_ref_summary(elements: &[DomElementSnapshot]) -> Vec<String> {
    elements
        .iter()
        .filter(|el| el.is_visible)
        .map(|el| {
            format!(
                "[{}] {} \"{}\" (x={:.0},y={:.0})",
                el.ref_id, el.tag, el.text, el.bounding_box.x, el.bounding_box.y
            )
        })
        .collect()
}

/// Neutralizes LLM control delimiters in every attacker-controlled text field of a DOM snapshot
/// and ensures deterministic `ref_id` (`e1`..`eN`) and `aria_ref_summary` population.
#[must_use]
pub fn sanitize_dom_snapshot(mut snapshot: DomSnapshot) -> DomSnapshot {
    snapshot.title = neutralize_page_text(&snapshot.title);
    snapshot.visible_text_summary = neutralize_page_text(&snapshot.visible_text_summary);
    let before_len = snapshot.interactive_elements.len();
    snapshot.interactive_elements.retain(|el| el.is_visible);
    let stripped_invisible = snapshot.interactive_elements.len() != before_len;
    for (idx, element) in snapshot.interactive_elements.iter_mut().enumerate() {
        element.ref_id = if element.ref_id.trim().is_empty() || stripped_invisible {
            format!("e{}", idx + 1)
        } else {
            neutralize_page_text(&element.ref_id)
        };
        element.tag = neutralize_page_text(&element.tag);
        element.selector = neutralize_page_text(&element.selector);
        element.text = neutralize_page_text(&element.text);
        element.id = element.id.as_deref().map(neutralize_page_text);
        for class in &mut element.classes {
            *class = neutralize_page_text(class);
        }
    }
    if snapshot.aria_ref_summary.is_empty() || stripped_invisible {
        snapshot.aria_ref_summary = build_aria_ref_summary(&snapshot.interactive_elements);
    } else {
        for line in &mut snapshot.aria_ref_summary {
            *line = neutralize_page_text(line);
        }
    }
    for err_msg in &mut snapshot.console_errors {
        *err_msg = neutralize_page_text(err_msg);
    }
    for net_err in &mut snapshot.network_errors {
        net_err.url = neutralize_page_text(&net_err.url);
        net_err.method = neutralize_page_text(&net_err.method).to_ascii_uppercase();
        net_err.error = net_err.error.as_deref().map(neutralize_page_text);
    }
    snapshot
}

/// Normalizes an `"@e1"`, `"e1"`, or `"[data-flm-ref=\"e1\"]"` selector into its canonical ref ID (`"e1"`).
#[must_use]
pub fn normalize_ref_selector(selector: &str) -> Option<&str> {
    let trimmed = selector.trim();
    if let Some(after_at) = trimmed.strip_prefix('@') {
        let candidate = after_at.trim();
        if is_valid_ref_id(candidate) {
            return Some(candidate);
        }
    }
    if let Some(inner) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let candidate = inner.trim();
        if is_valid_ref_id(candidate) {
            return Some(candidate);
        }
    }
    if is_valid_ref_id(trimmed) {
        return Some(trimmed);
    }
    for prefix in ["[data-flm-ref=\"", "[data-flm-ref='"] {
        if let Some(rest) = trimmed.strip_prefix(prefix)
            && let Some(end_idx) = rest.find(['"', '\'', ']'])
            && is_valid_ref_id(&rest[..end_idx])
        {
            return Some(&rest[..end_idx]);
        }
    }
    None
}

fn is_valid_ref_id(s: &str) -> bool {
    s.strip_prefix('e')
        .is_some_and(|d| !d.is_empty() && d.chars().all(|c| c.is_ascii_digit()))
}

/// Stamps visible interactive elements in `html` with deterministic `data-flm-ref="e1"`, `"e2"`, ... attributes (`Track L138.D.1`).
#[must_use]
pub fn stamp_flm_refs_in_html(html: &str) -> String {
    let spans = collect_interactive_tag_spans(html);
    if spans.is_empty() {
        return html.to_owned();
    }
    let mut indexed: Vec<(usize, usize, String)> = spans
        .into_iter()
        .enumerate()
        .map(|(idx, (s, e, r))| (s, e, r.unwrap_or_else(|| format!("e{}", idx + 1))))
        .collect();
    indexed.sort_by_key(|b| std::cmp::Reverse(b.0));
    let mut out = html.to_owned();
    for (start, end, rid) in indexed {
        let tag_str = &out[start..=end];
        if extract_attr_value(tag_str, "data-flm-ref").is_none() {
            let insert_pos = if tag_str.ends_with("/>") {
                end - 1
            } else {
                end
            };
            out.insert_str(insert_pos, &format!(" data-flm-ref=\"{rid}\""));
        }
    }
    out
}

/// Parses an HTML document into a structured [`DomSnapshot`].
#[must_use]
pub fn parse_simulated_dom(html: &str) -> DomSnapshot {
    let stamped = stamp_flm_refs_in_html(html);
    let title =
        extract_tag_content(&stamped, "title").unwrap_or_else(|| "Web Application".to_owned());
    let body_content = extract_tag_content(&stamped, "body").unwrap_or_else(|| stamped.clone());
    let clean_text = strip_tags(&body_content);
    let summary = if clean_text.len() > 500 {
        clean_text[..500].to_owned()
    } else {
        clean_text
    };
    let has_viewport = stamped.contains("name=\"viewport\"") || stamped.contains("name='viewport'");
    let has_overflow_class = stamped.contains("overflow")
        || stamped.contains("width: 1200px")
        || stamped.contains("width:1200px");
    let elements = find_interactive_elements(&stamped);
    let aria_ref_summary = build_aria_ref_summary(&elements);
    sanitize_dom_snapshot(DomSnapshot {
        title,
        visible_text_summary: summary,
        computed_viewport: ViewportSize::default(),
        overflow_detected: !has_viewport && has_overflow_class,
        interactive_elements: elements,
        aria_ref_summary,
        console_errors: Vec::new(),
        network_errors: Vec::new(),
        timestamp_ms: 0,
    })
}

/// Extracts and executes inline `<script>...</script>` blocks from `html` against `session`.
pub fn execute_inline_scripts(session: &mut WebViewSession, html: &str) {
    execute_page_scripts(session, html, None, "index.html");
}

/// Executes inline `<script>` blocks and (when `workspace_root` is provided) relative `<script src="...">`
/// files from the workspace without mutating or inlining the HTML document.
pub fn execute_page_scripts(
    session: &mut WebViewSession,
    html: &str,
    workspace_root: Option<&std::path::Path>,
    base_rel_path: &str,
) {
    let lower = html.to_ascii_lowercase();
    let mut offset = 0;
    while let Some(open_rel) = lower[offset..].find("<script") {
        let open_pos = offset + open_rel;
        let Some(tag_end_rel) = html[open_pos..].find('>') else {
            break;
        };
        let open_end = open_pos + tag_end_rel;
        let tag_header_orig = &html[open_pos..=open_end];
        let tag_header = &lower[open_pos..=open_end];
        let body_start = open_end + 1;
        let (body_end, next_offset) = if let Some(close_rel) = lower[body_start..].find("</script>")
        {
            let b_end = body_start + close_rel;
            (b_end, b_end + "</script>".len())
        } else {
            let tail = html[body_start..].trim_end();
            let trimmed_tail = tail
                .rfind("</")
                .filter(|&idx| !tail[idx..].contains('>'))
                .map_or(tail, |idx| &tail[..idx]);
            (body_start + trimmed_tail.len(), html.len())
        };
        offset = next_offset;
        if tag_header.contains("flm-observer-shim")
            || tag_header.contains("flm-custom-js-hooks")
            || tag_header.contains("tower-livereload")
        {
            continue;
        }
        if let Some(src) = extract_attr_value(tag_header_orig, "src")
            && !src.starts_with("data:")
        {
            if let Some(root) = workspace_root
                && !src.starts_with("http://")
                && !src.starts_with("https://")
            {
                match crate::tools::webview_server::resolve_and_load_workspace_script(
                    root,
                    base_rel_path,
                    &src,
                ) {
                    Ok(js_content) => {
                        let trimmed_ext = js_content.trim();
                        if !trimmed_ext.is_empty() {
                            let eval_out = evaluate_script_on_session(session, trimmed_ext);
                            tracing::trace!(
                                src = %src,
                                output_len = eval_out.len(),
                                "evaluated workspace script"
                            );
                        }
                        continue;
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, src = %src, "workspace script load failed");
                        push_script_runtime_error(
                            session,
                            format!("Failed loading workspace script '{src}': {err}"),
                            src.clone(),
                        );
                    }
                }
            }
            match try_fetch_loopback_script(session, base_rel_path, &src) {
                Ok(Some(loopback_js)) => {
                    let trimmed_ext = loopback_js.trim();
                    if !trimmed_ext.is_empty() {
                        let eval_out = evaluate_script_on_session(session, trimmed_ext);
                        tracing::trace!(
                            src = %src,
                            output_len = eval_out.len(),
                            "evaluated loopback script"
                        );
                    }
                    continue;
                }
                Ok(None) => {}
                Err(err) => {
                    tracing::warn!(error = %err, src = %src, "loopback script fetch rejected or failed");
                    push_script_runtime_error(
                        session,
                        format!("Failed fetching loopback script '{src}': {err}"),
                        src.clone(),
                    );
                    continue;
                }
            }
        }
        let script_body = html[body_start..body_end].trim();
        if script_body.contains("tower-livereload") || script_body.contains("___tower_livereload") {
            continue;
        }
        if !script_body.is_empty() {
            let is_ts = tag_header.contains("lang=\"ts\"")
                || tag_header.contains("lang='ts'")
                || tag_header.contains("typescript");
            if is_ts {
                match crate::tools::webview_server::transpile_typescript_source(
                    script_body,
                    std::path::Path::new("inline.ts"),
                ) {
                    Ok(compiled) => {
                        let eval_out = evaluate_script_on_session(session, &compiled);
                        tracing::trace!(
                            output_len = eval_out.len(),
                            "evaluated transpiled inline TypeScript block"
                        );
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "inline TypeScript transpile failed");
                        push_script_runtime_error(
                            session,
                            format!("Inline TypeScript transpilation failed: {err}"),
                            "inline.ts".to_owned(),
                        );
                    }
                }
            } else {
                let eval_out = evaluate_script_on_session(session, script_body);
                tracing::trace!(
                    output_len = eval_out.len(),
                    "evaluated inline JavaScript block"
                );
            }
        }
    }
}

fn push_script_runtime_error(session: &mut WebViewSession, message: String, source_url: String) {
    session.runtime_errors.push(RuntimeErrorRecord {
        message,
        source_url,
        source_line: 0,
        source_column: 0,
        stack_trace: String::new(),
        timestamp_ms: 0,
    });
}

#[cfg(target_arch = "wasm32")]
fn try_fetch_loopback_script(
    _session: &WebViewSession,
    _base_rel_path: &str,
    src: &str,
) -> Result<Option<String>, String> {
    use crate::tools::webview_server_security::{
        LoopbackUrlClassification, classify_strict_loopback_http_url,
    };
    let trimmed = src.trim();
    match classify_strict_loopback_http_url(trimmed)? {
        LoopbackUrlClassification::External => Err(format!(
            "PermissionDenied: external script URL '{trimmed}' is blocked"
        )),
        LoopbackUrlClassification::Loopback(p) => Err(format!(
            "PermissionDenied: loopback script '{trimmed}' (port {}) unavailable on wasm32",
            p.port
        )),
        LoopbackUrlClassification::NotHttp => Ok(None),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn try_fetch_loopback_script(
    session: &WebViewSession,
    base_rel_path: &str,
    src: &str,
) -> Result<Option<String>, String> {
    use crate::tools::webview_server_security::{
        LoopbackUrlClassification, MAX_LOOPBACK_RESPONSE_BYTES, classify_strict_loopback_http_url,
        fetch_active_loopback_http_text,
    };

    let trimmed_src = src.trim();
    let (parsed, full_url) = match classify_strict_loopback_http_url(trimmed_src)? {
        LoopbackUrlClassification::Loopback(p) => (p, trimmed_src.to_owned()),
        LoopbackUrlClassification::External => {
            return Err(format!(
                "PermissionDenied: external script URL '{trimmed_src}' is blocked by webview loopback policy"
            ));
        }
        LoopbackUrlClassification::NotHttp => {
            let base_candidate = match classify_strict_loopback_http_url(base_rel_path) {
                Ok(LoopbackUrlClassification::Loopback(base_parsed)) => Some(base_parsed),
                _ => session.tabs.iter().find(|t| t.active).and_then(|t| {
                    match classify_strict_loopback_http_url(&t.url) {
                        Ok(LoopbackUrlClassification::Loopback(p)) => Some(p),
                        _ => None,
                    }
                }),
            };
            let Some(base_parsed) = base_candidate else {
                return Ok(None);
            };
            let clean_src = trimmed_src.trim_start_matches("./").trim_start_matches('/');
            let combined = format!("http://{}/{clean_src}", base_parsed.host_header);
            match classify_strict_loopback_http_url(&combined)? {
                LoopbackUrlClassification::Loopback(p) => (p, combined),
                LoopbackUrlClassification::External | LoopbackUrlClassification::NotHttp => {
                    return Err(format!(
                        "PermissionDenied: resolved script URL '{combined}' failed strict loopback validation"
                    ));
                }
            }
        }
    };

    let (_status, body) =
        fetch_active_loopback_http_text(&parsed, &full_url, MAX_LOOPBACK_RESPONSE_BYTES)?;
    if body.trim().is_empty() {
        return Ok(None);
    }
    Ok(Some(body))
}

/// Evaluates a JavaScript or TypeScript snippet against `session` and returns the evaluated result string.
///
/// When the `dom-js` feature is enabled, executes inside the real `boa_engine` ECMAScript VM
/// with bounded fuel, recursion, stack, host-op, and DOM memory limits (`L188.G(4)`).
pub fn evaluate_script_on_session(session: &mut WebViewSession, script: &str) -> String {
    ensure_session_dom(session);
    let effective_script = if script.contains(": ")
        || script.contains("interface ")
        || script.contains("enum ")
        || script.contains("type ")
    {
        match crate::tools::webview_server::transpile_typescript_source(
            script,
            std::path::Path::new("eval.ts"),
        ) {
            Ok(transpiled) => transpiled,
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "TypeScript transpilation failed in evaluate_script_on_session; evaluating raw JS"
                );
                script.to_owned()
            }
        }
    } else {
        script.to_owned()
    };

    #[cfg(feature = "dom-js")]
    {
        match crate::tools::webview_dom_js::evaluate_dom_js_with_limits(
            session,
            &effective_script,
            crate::tools::webview_dom_js::DomJsLimits::default(),
        ) {
            Ok(val) => val,
            Err(err) => format!("Error: {err}"),
        }
    }
    #[cfg(not(feature = "dom-js"))]
    {
        let mut last_result = String::from("undefined");
        for raw_stmt in split_js_statements(&effective_script) {
            let stmt = raw_stmt.trim();
            if !stmt.is_empty() && !stmt.starts_with("//") {
                last_result =
                    crate::tools::webview_runtime_fallback::eval_single_statement(session, stmt);
            }
        }
        rebuild_visible_summary(session);
        last_result
    }
}

/// Splits a JavaScript script into top-level statements delimited by `;` or `\n`.
#[must_use]
pub fn split_js_statements(script: &str) -> Vec<&str> {
    let mut stmts = Vec::new();
    let mut start = 0;
    let (mut brace_depth, mut paren_depth) = (0usize, 0usize);
    let mut in_quote: Option<char> = None;
    let mut prev_backslash = false;
    for (idx, ch) in script.char_indices() {
        if let Some(q) = in_quote {
            if ch == q && !prev_backslash {
                in_quote = None;
            }
            prev_backslash = ch == '\\' && !prev_backslash;
            continue;
        }
        match ch {
            '"' | '\'' | '`' => {
                in_quote = Some(ch);
                prev_backslash = false;
            }
            '{' => brace_depth = brace_depth.saturating_add(1),
            '}' => brace_depth = brace_depth.saturating_sub(1),
            '(' => paren_depth = paren_depth.saturating_add(1),
            ')' => paren_depth = paren_depth.saturating_sub(1),
            ';' | '\n' if brace_depth == 0 && paren_depth == 0 => {
                let slice = script[start..idx].trim();
                if !slice.is_empty() {
                    stmts.push(slice);
                }
                start = idx + ch.len_utf8();
            }
            _ => {}
        }
    }
    let tail = script[start..].trim();
    if !tail.is_empty() {
        stmts.push(tail);
    }
    stmts
}

/// Checks whether `el` matches `selector` (supporting `"@e1"`, `"e1"`, `[data-flm-ref="e1"]`,
/// `#id`, `.class`, or tag/CSS selector strings) (`Track L138.D.1`).
#[must_use]
pub fn selector_matches(el: &DomElementSnapshot, selector: &str) -> bool {
    let sel = selector.trim();
    if let Some(ref_id) = normalize_ref_selector(sel) {
        return el.ref_id.eq_ignore_ascii_case(ref_id);
    }
    if el.selector == sel || el.tag.eq_ignore_ascii_case(sel) {
        return true;
    }
    if let Some(id_query) = sel.strip_prefix('#')
        && el.id.as_deref() == Some(id_query)
    {
        return true;
    }
    if let Some(class_query) = sel.strip_prefix('.')
        && el.classes.iter().any(|c| c == class_query)
    {
        return true;
    }
    false
}

pub(crate) fn set_element_text_or_create(
    session: &mut WebViewSession,
    selector: &str,
    new_text: &str,
) {
    let sanitized = neutralize_page_text(new_text);
    if let Some(snap) = &mut session.dom_snapshot {
        if let Some(el) = snap
            .interactive_elements
            .iter_mut()
            .find(|e| selector_matches(e, selector))
        {
            el.text = sanitized;
            return;
        }
        let next_ref = format!("e{}", snap.interactive_elements.len() + 1);
        snap.interactive_elements.push(DomElementSnapshot {
            ref_id: next_ref,
            tag: "div".to_owned(),
            id: selector.strip_prefix('#').map(str::to_owned),
            classes: Vec::new(),
            selector: neutralize_page_text(selector),
            text: sanitized,
            bounding_box: DomBoundingBox {
                x: 16.0,
                y: 120.0,
                width: 240.0,
                height: 32.0,
            },
            is_interactive: false,
            is_visible: true,
        });
    }
}

pub(crate) fn rebuild_visible_summary(session: &mut WebViewSession) {
    if let Some(snap) = &mut session.dom_snapshot {
        let mut parts: Vec<String> = Vec::new();
        if !snap.visible_text_summary.is_empty() {
            parts.push(snap.visible_text_summary.clone());
        }
        for el in &snap.interactive_elements {
            if !el.text.is_empty() && !parts.iter().any(|p| p.contains(&el.text)) {
                parts.push(el.text.clone());
            }
        }
        snap.visible_text_summary = neutralize_page_text(&parts.join(" "));
        snap.aria_ref_summary = build_aria_ref_summary(&snap.interactive_elements);
    }
}

pub(crate) fn ensure_session_dom(session: &mut WebViewSession) {
    if session.dom_snapshot.is_none() {
        let html = session.html_source.as_deref().unwrap_or("");
        let stamped = stamp_flm_refs_in_html(html);
        session.dom_snapshot = Some(parse_simulated_dom(&stamped));
        if !html.is_empty() {
            session.html_source = Some(stamped);
        }
    } else if let Some(raw_html) = session.html_source.clone()
        && !raw_html.contains("data-flm-ref=")
    {
        session.html_source = Some(stamp_flm_refs_in_html(&raw_html));
    }
}

/// Dispatches a click on `selector` (including `"@eN"` / `"eN"`) or `(x, y)` coordinates in `session`.
pub fn trigger_click_on_session(
    session: &mut WebViewSession,
    selector: Option<&str>,
    x: Option<f64>,
    y: Option<f64>,
) -> (bool, String) {
    ensure_session_dom(session);
    let (element_found, matched_selector, matched_ref_id) = if let Some(sel) = selector {
        if let Some(el) = session.dom_snapshot.as_ref().and_then(|snap| {
            snap.interactive_elements
                .iter()
                .find(|e| selector_matches(e, sel))
        }) {
            (true, el.selector.clone(), Some(el.ref_id.clone()))
        } else {
            (
                false,
                sel.to_owned(),
                normalize_ref_selector(sel).map(str::to_owned),
            )
        }
    } else if let (Some(px), Some(py)) = (x, y) {
        if let Some(el) = session.dom_snapshot.as_ref().and_then(|snap| {
            snap.interactive_elements.iter().find(|el| {
                let b = &el.bounding_box;
                px >= b.x && px <= b.x + b.width && py >= b.y && py <= b.y + b.height
            })
        }) {
            (true, el.selector.clone(), Some(el.ref_id.clone()))
        } else {
            (false, "coordinates".to_owned(), None)
        }
    } else {
        (false, "body".to_owned(), None)
    };
    #[cfg(feature = "dom-js")]
    {
        let dispatch_sel = if element_found {
            matched_ref_id
                .as_deref()
                .map_or(matched_selector.as_str(), |r| r)
        } else {
            selector.unwrap_or(matched_selector.as_str())
        };
        match crate::tools::webview_dom_js::dispatch_dom_js_click(
            session,
            Some(dispatch_sel),
            crate::tools::webview_dom_js::DomJsLimits::default(),
        ) {
            Ok(boa_found) => (element_found || boa_found, matched_selector),
            Err(err) => {
                tracing::debug!(error = %err, selector = %matched_selector, "dom-js click dispatch failed");
                (element_found, matched_selector)
            }
        }
    }
    #[cfg(not(feature = "dom-js"))]
    {
        if let Some(html) = session.html_source.clone()
            && let Some(onclick_js) = find_tag_attr_for_selector(
                &html,
                &matched_selector,
                matched_ref_id.as_deref(),
                "onclick",
            )
        {
            let eval_out = evaluate_script_on_session(session, &onclick_js);
            tracing::trace!(
                selector = %matched_selector,
                output_len = eval_out.len(),
                "evaluated onclick handler"
            );
        }
        (element_found, matched_selector)
    }
}

/// Updates an `<input>` or `<textarea>` value in `session` (resolving `"@eN"` / `"eN"`) and executes `oninput`/`onchange`.
pub fn trigger_input_on_session(session: &mut WebViewSession, selector: &str, text: &str) -> bool {
    ensure_session_dom(session);
    #[cfg(feature = "dom-js")]
    {
        match crate::tools::webview_dom_js::dispatch_dom_js_input(
            session,
            selector,
            text,
            crate::tools::webview_dom_js::DomJsLimits::default(),
        ) {
            Ok(found) => found,
            Err(err) => {
                tracing::debug!(error = %err, selector, "dom-js input dispatch failed");
                false
            }
        }
    }
    #[cfg(not(feature = "dom-js"))]
    {
        let matched = session.dom_snapshot.as_ref().and_then(|snap| {
            snap.interactive_elements
                .iter()
                .find(|el| selector_matches(el, selector))
                .map(|el| (el.selector.clone(), el.ref_id.clone()))
        });
        let found = matched.is_some();
        set_element_text_or_create(session, selector, text);
        if let Some(html) = session.html_source.clone() {
            let (sel_ref, rid_ref) = match &matched {
                Some((s, r)) => (s.as_str(), Some(r.as_str())),
                None => (selector, normalize_ref_selector(selector)),
            };
            for attr in ["oninput", "onchange"] {
                if let Some(js) = find_tag_attr_for_selector(&html, sel_ref, rid_ref, attr) {
                    let bound_js =
                        js.replace("this.value", &format!("'{}'", text.replace('\'', "\\'")));
                    let eval_out = evaluate_script_on_session(session, &bound_js);
                    tracing::trace!(
                        attr,
                        output_len = eval_out.len(),
                        "evaluated input event handler"
                    );
                }
            }
        }
        rebuild_visible_summary(session);
        found
    }
}
