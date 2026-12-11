#![forbid(unsafe_code)]
//! Submodule `webview_backend_tail` for [`PlaywrightBrowserBackend`] (`Track L138.D.1`).
//!
//! Provides session interaction helpers (`Select`, `Scroll`, `PressKey`, `Hover`,
//! SVG screenshot rendering) and `WebSandboxBackend` / `WebViewDriver` implementations.

use std::path::Path;

use super::{
    PlaywrightBrowserBackend, WebSandboxBackend, WebSandboxBackendKind, WebSandboxSecurityPolicy,
};
use crate::tools::{
    webview::{DomSnapshot, WebViewDriver, WebViewSession, WebViewTabState},
    webview_runtime::{
        ensure_session_dom, evaluate_script_on_session, extract_attr_value, is_hidden_tag_str,
        neutralize_page_text, normalize_ref_selector, rebuild_visible_summary, selector_matches,
        set_element_text_or_create, strip_tags, trigger_click_on_session,
    },
};

fn empty_dom_snapshot() -> DomSnapshot {
    DomSnapshot::default()
}

pub(crate) fn snapshot_or_empty(session: &WebViewSession) -> DomSnapshot {
    session
        .dom_snapshot
        .clone()
        .unwrap_or_else(empty_dom_snapshot)
}

pub(crate) fn find_anchor_href_for_selector(html: &str, selector: &str) -> Option<String> {
    let target_id = selector.strip_prefix('#');
    let target_ref = normalize_ref_selector(selector);
    let mut pos = 0;
    let lower = html.to_ascii_lowercase();
    while let Some(rel) = lower[pos..].find("<a") {
        let start = pos + rel;
        let Some(end_rel) = html[start..].find('>') else {
            break;
        };
        let end = start + end_rel + 1;
        let tag = &html[start..end];
        let id_match = extract_attr_value(tag, "id");
        let ref_match = extract_attr_value(tag, "data-flm-ref");
        let matches = if let Some(r) = target_ref {
            ref_match.as_deref() == Some(r)
        } else if let Some(tid) = target_id {
            id_match.as_deref() == Some(tid)
        } else {
            selector == "a" || tag.contains(selector)
        };
        if matches && let Some(href) = extract_attr_value(tag, "href") {
            return Some(href);
        }
        pos = end;
    }
    None
}

/// Selects an `<option>` in `<select>` matching `selector` (or `"@eN"` / `"eN"`) by value or label (`Track L138.D.1`).
pub fn trigger_select_on_session(
    session: &mut WebViewSession,
    selector: &str,
    value_or_label: &str,
) -> (bool, String, String, Option<String>) {
    ensure_session_dom(session);
    let matched = session.dom_snapshot.as_ref().and_then(|snap| {
        snap.interactive_elements
            .iter()
            .find(|el| selector_matches(el, selector))
            .map(|el| (el.selector.clone(), el.ref_id.clone()))
    });
    let (resolved_sel, ref_id_opt) = match &matched {
        Some((s, r)) => (s.clone(), Some(r.clone())),
        None => (
            selector.to_owned(),
            normalize_ref_selector(selector).map(str::to_owned),
        ),
    };
    let chosen = session
        .html_source
        .as_deref()
        .and_then(|html| {
            resolve_select_option_in_html(
                html,
                &resolved_sel,
                ref_id_opt.as_deref(),
                value_or_label,
            )
        })
        .unwrap_or_else(|| value_or_label.to_owned());
    set_element_text_or_create(session, selector, &chosen);
    session.window_state.insert(
        format!("select:{resolved_sel}"),
        serde_json::Value::String(chosen.clone()),
    );
    if let Some(html) = session.html_source.clone() {
        for attr in ["oninput", "onchange"] {
            if let Some(js) =
                find_tag_attr_for_selector(&html, &resolved_sel, ref_id_opt.as_deref(), attr)
            {
                let bound_js =
                    js.replace("this.value", &format!("'{}'", chosen.replace('\'', "\\'")));
                let _res = evaluate_script_on_session(session, &bound_js);
            }
        }
    }
    rebuild_visible_summary(session);
    (matched.is_some(), resolved_sel, chosen, ref_id_opt)
}

fn resolve_select_option_in_html(
    html: &str,
    selector: &str,
    ref_id: Option<&str>,
    value_or_label: &str,
) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    let target_id = selector.strip_prefix('#');
    let mut offset = 0;
    while let Some(rel) = lower[offset..].find("<select") {
        let start = offset + rel;
        let open_end = start + html[start..].find('>')?;
        let tag_str = &html[start..=open_end];
        let close_pos = open_end + 1 + lower[open_end + 1..].find("</select>")?;
        offset = close_pos + "</select>".len();
        let matches = ref_id
            .is_some_and(|r| extract_attr_value(tag_str, "data-flm-ref").as_deref() == Some(r))
            || target_id
                .is_some_and(|tid| extract_attr_value(tag_str, "id").as_deref() == Some(tid))
            || selector.eq_ignore_ascii_case("select");
        if !matches {
            continue;
        }
        let inner = &html[open_end + 1..close_pos];
        let inner_lower = inner.to_ascii_lowercase();
        let mut opt_off = 0;
        while let Some(opt_rel) = inner_lower[opt_off..].find("<option") {
            let os = opt_off + opt_rel;
            let Some(open_tag_rel) = inner[os..].find('>') else {
                break;
            };
            let oe = os + open_tag_rel;
            let opt_tag = &inner[os..=oe];
            let Some(close_tag_rel) = inner_lower[oe + 1..].find("</option>") else {
                break;
            };
            let oc = oe + 1 + close_tag_rel;
            opt_off = oc + "</option>".len();
            let opt_label = strip_tags(&inner[oe + 1..oc]);
            let opt_val = extract_attr_value(opt_tag, "value").unwrap_or_else(|| opt_label.clone());
            if opt_val.eq_ignore_ascii_case(value_or_label.trim())
                || opt_label.eq_ignore_ascii_case(value_or_label.trim())
            {
                return Some(opt_val);
            }
        }
    }
    None
}

/// Scrolls the window or scrollable container matching `selector` by `(delta_x, delta_y)` (`Track L138.D.1`).
pub fn trigger_scroll_on_session(
    session: &mut WebViewSession,
    selector: Option<&str>,
    delta_x: f64,
    delta_y: f64,
) -> String {
    ensure_session_dom(session);
    session.scroll_x += delta_x;
    session.scroll_y += delta_y;
    session.window_state.insert(
        "scrollX".to_owned(),
        serde_json::Value::from(session.scroll_x),
    );
    session.window_state.insert(
        "scrollY".to_owned(),
        serde_json::Value::from(session.scroll_y),
    );
    if let Some(sel) = selector {
        let resolved = session
            .dom_snapshot
            .as_ref()
            .and_then(|s| {
                s.interactive_elements
                    .iter()
                    .find(|e| selector_matches(e, sel))
            })
            .map_or_else(|| sel.to_owned(), |el| el.selector.clone());
        session.window_state.insert(
            format!("scrollTop:{resolved}"),
            serde_json::Value::from(session.scroll_y),
        );
        resolved
    } else {
        "window".to_owned()
    }
}

/// Dispatches `keydown`/`keyup` for `key` (e.g. `"Enter"`, `"Escape"`, `"Tab"`, `"ArrowDown"`) (`Track L138.D.1`).
pub fn trigger_press_key_on_session(
    session: &mut WebViewSession,
    key: &str,
    selector: Option<&str>,
) -> (bool, String) {
    ensure_session_dom(session);
    let clean_key = key.trim();
    session.window_state.insert(
        "lastKeyPressed".to_owned(),
        serde_json::Value::String(clean_key.to_owned()),
    );
    let matched = selector.and_then(|sel| {
        session.dom_snapshot.as_ref().and_then(|s| {
            s.interactive_elements
                .iter()
                .find(|el| selector_matches(el, sel))
                .map(|el| (el.selector.clone(), el.ref_id.clone()))
        })
    });
    let target_sel = matched
        .as_ref()
        .map(|(s, _)| s.clone())
        .or_else(|| selector.map(str::to_owned))
        .unwrap_or_else(|| "body".to_owned());
    let ref_id = matched
        .as_ref()
        .map(|(_, r)| r.as_str())
        .or_else(|| selector.and_then(normalize_ref_selector));
    if let Some(html) = session.html_source.clone() {
        for attr in ["onkeydown", "onkeyup"] {
            if let Some(js) = find_tag_attr_for_selector(&html, &target_sel, ref_id, attr) {
                let bound_js = js.replace(
                    "event.key",
                    &format!("'{}'", clean_key.replace('\'', "\\'")),
                );
                let _res = evaluate_script_on_session(session, &bound_js);
            }
        }
    }
    let mut submitted = false;
    if clean_key.eq_ignore_ascii_case("Enter") {
        if let Some(html) = session.html_source.clone()
            && let Some(onsubmit_js) = find_tag_attr_for_selector(&html, "form", None, "onsubmit")
        {
            let _res = evaluate_script_on_session(session, &onsubmit_js);
            submitted = true;
        }
        if !submitted {
            let submit_sel = session.dom_snapshot.as_ref().and_then(|s| {
                s.interactive_elements
                    .iter()
                    .find(|el| el.tag == "button")
                    .map(|el| el.selector.clone())
            });
            if let Some(btn_sel) = submit_sel {
                let (clicked, _) = trigger_click_on_session(session, Some(&btn_sel), None, None);
                submitted = clicked;
            }
        }
    }
    rebuild_visible_summary(session);
    (submitted, target_sel)
}

/// Dispatches `mouseenter`/`mouseover` on `selector` (including `"@eN"` / `"eN"`) (`Track L138.D.1`).
pub fn trigger_hover_on_session(
    session: &mut WebViewSession,
    selector: &str,
) -> (bool, String, Option<String>) {
    ensure_session_dom(session);
    let matched = session.dom_snapshot.as_ref().and_then(|snap| {
        snap.interactive_elements
            .iter()
            .find(|el| selector_matches(el, selector))
            .map(|el| (el.selector.clone(), el.ref_id.clone()))
    });
    let (resolved_sel, ref_id_opt) = match &matched {
        Some((s, r)) => (s.clone(), Some(r.clone())),
        None => (
            selector.to_owned(),
            normalize_ref_selector(selector).map(str::to_owned),
        ),
    };
    session.hovered_selector = Some(resolved_sel.clone());
    session.window_state.insert(
        "hoveredSelector".to_owned(),
        serde_json::Value::String(resolved_sel.clone()),
    );
    if let Some(html) = session.html_source.clone() {
        for attr in ["onmouseenter", "onmouseover"] {
            if let Some(js) =
                find_tag_attr_for_selector(&html, &resolved_sel, ref_id_opt.as_deref(), attr)
            {
                let _res = evaluate_script_on_session(session, &js);
            }
        }
    }
    rebuild_visible_summary(session);
    (matched.is_some(), resolved_sel, ref_id_opt)
}

/// Finds an attribute (`onclick`, `oninput`, `onchange`, `onkeydown`, `onmouseenter`) on the tag matching `selector` or `ref_id`.
#[must_use]
pub fn find_tag_attr_for_selector(
    html: &str,
    selector: &str,
    ref_id: Option<&str>,
    attr_name: &str,
) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    let (target_id, target_class, target_ref) = (
        selector.strip_prefix('#'),
        selector.strip_prefix('.'),
        ref_id.or_else(|| normalize_ref_selector(selector)),
    );
    let mut offset = 0;
    while let Some(lt_rel) = lower[offset..].find('<') {
        let start = offset + lt_rel;
        let Some(gt_rel) = html[start..].find('>') else {
            break;
        };
        let end = start + gt_rel;
        offset = end + 1;
        let (tag_str, lower_tag) = (&html[start..=end], &lower[start..=end]);
        if lower_tag.starts_with("</")
            || lower_tag.starts_with("<!")
            || is_hidden_tag_str(lower_tag)
        {
            continue;
        }
        let Some(attr_val) = extract_attr_value(tag_str, attr_name) else {
            continue;
        };
        if let Some(rid) = target_ref
            && extract_attr_value(tag_str, "data-flm-ref").as_deref() == Some(rid)
        {
            return Some(attr_val);
        }
        if let Some(id_q) = target_id {
            if extract_attr_value(tag_str, "id").as_deref() == Some(id_q) {
                return Some(attr_val);
            }
        } else if let Some(class_q) = target_class {
            if extract_attr_value(tag_str, "class")
                .is_some_and(|c| c.split_whitespace().any(|w| w == class_q))
            {
                return Some(attr_val);
            }
        } else if lower_tag.starts_with(&format!("<{}", selector.to_ascii_lowercase())) {
            return Some(attr_val);
        }
    }
    None
}

/// Resolves `(element_found, matched_selector, matched_ref_id)` for a click target without mutating the DOM.
#[must_use]
pub fn resolve_click_target(
    sess: &WebViewSession,
    selector: Option<&str>,
    x: Option<f64>,
    y: Option<f64>,
) -> (bool, String, Option<String>) {
    if let Some(sel) = selector {
        if let Some(el) = sess.dom_snapshot.as_ref().and_then(|snap| {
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
        if let Some(el) = sess.dom_snapshot.as_ref().and_then(|snap| {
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
    }
}

/// Renders a deterministic SVG visual representation and `data:image/svg+xml;base64,...` URI for `session`.
#[must_use]
pub fn render_session_screenshot_svg(session: &WebViewSession) -> (String, String, f64, f64) {
    let snap = snapshot_or_empty(session);
    let (width, height) = (
        snap.computed_viewport.width.max(320.0),
        snap.computed_viewport.height.max(240.0),
    );
    let (title, summary) = (
        xml_escape(&neutralize_page_text(&snap.title)),
        xml_escape(&neutralize_page_text(&snap.visible_text_summary)),
    );
    let mut elements_svg = String::new();
    for el in &snap.interactive_elements {
        let (box_x, box_y, box_width, box_height) = (
            el.bounding_box.x,
            el.bounding_box.y,
            el.bounding_box.width.max(40.0),
            el.bounding_box.height.max(24.0),
        );
        let label = xml_escape(&neutralize_page_text(&format!(
            "[{}] {}",
            el.ref_id, el.text
        )));
        let text_x = (box_x + 10.0).to_string();
        let text_y = (box_y + 20.0).to_string();
        let svg_rect_left = box_x.to_string();
        let svg_rect_top = box_y.to_string();
        let svg_dim_w = box_width.to_string();
        let svg_dim_h = box_height.to_string();
        for part in [
            "<rect x=\"",
            &svg_rect_left,
            "\" y=\"",
            &svg_rect_top,
            "\" width=\"",
            &svg_dim_w,
            "\" height=\"",
            &svg_dim_h,
            "\" rx=\"6\" fill=\"#2563eb\" stroke=\"#1d4ed8\"/><text x=\"",
            &text_x,
            "\" y=\"",
            &text_y,
            "\" fill=\"#ffffff\" font-family=\"sans-serif\" font-size=\"13\">",
            &label,
            "</text>",
        ] {
            elements_svg.push_str(part);
        }
    }
    let svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\"><rect width=\"100%\" height=\"100%\" fill=\"#0f172a\"/><text x=\"16\" y=\"28\" fill=\"#f8fafc\" font-family=\"sans-serif\" font-size=\"18\" font-weight=\"bold\">{title}</text><text x=\"16\" y=\"54\" fill=\"#cbd5e1\" font-family=\"sans-serif\" font-size=\"13\">{summary}</text>{elements_svg}</svg>"
    );
    let data_url = format!(
        "data:image/svg+xml;base64,{}",
        base64_encode(svg.as_bytes())
    );
    (svg, data_url, width, height)
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let encode_idx =
        |idx: usize| -> char { TABLE.get(idx & 0x3f).copied().map_or('A', char::from) };
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk.first().copied().map_or(0, usize::from);
        let b1 = chunk.get(1).copied().map_or(0, usize::from);
        let b2 = chunk.get(2).copied().map_or(0, usize::from);
        out.push(encode_idx(b0 >> 2));
        out.push(encode_idx(((b0 & 0x03) << 4) | (b1 >> 4)));
        out.push(if chunk.len() > 1 {
            encode_idx(((b1 & 0x0f) << 2) | (b2 >> 6))
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            encode_idx(b2 & 0x3f)
        } else {
            '='
        });
    }
    out
}

impl WebSandboxBackend for PlaywrightBrowserBackend {
    fn kind(&self) -> WebSandboxBackendKind {
        WebSandboxBackendKind::PlaywrightHeadless
    }

    fn load_html(
        &self,
        session: &mut WebViewSession,
        html: &str,
        workspace_root: Option<&Path>,
        entry_rel_path: Option<&str>,
    ) -> Result<DomSnapshot, String> {
        self.hydrate_from_profile(session);
        let snap = self
            .embedded
            .load_html(session, html, workspace_root, entry_rel_path)?;
        self.persist_to_profile(session);
        Ok(snap)
    }

    fn navigate(
        &self,
        session: &mut WebViewSession,
        target: &str,
        workspace_root: Option<&Path>,
        policy: &WebSandboxSecurityPolicy,
    ) -> Result<DomSnapshot, String> {
        self.hydrate_from_profile(session);
        let url = target.trim();
        let classification =
            crate::tools::webview_server_security::classify_strict_loopback_http_url(url)?;
        let is_external_http = match &classification {
            crate::tools::webview_server_security::LoopbackUrlClassification::External => {
                if !policy.allow_external_navigation {
                    return Err(format!(
                        "PermissionDenied: external URL navigation to '{url}' is disabled by WebSandboxSecurityPolicy"
                    ));
                }
                true
            }
            crate::tools::webview_server_security::LoopbackUrlClassification::Loopback(parsed) => {
                let matches_cdp_authority = self
                    .cdp_endpoint
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .is_some_and(|ep| {
                        match crate::tools::webview_server_security::classify_strict_loopback_http_url(ep) {
                            Ok(
                                crate::tools::webview_server_security::LoopbackUrlClassification::Loopback(
                                    cdp_parsed,
                                ),
                            ) => cdp_parsed.registry_authority == parsed.registry_authority,
                            Ok(
                                crate::tools::webview_server_security::LoopbackUrlClassification::External
                                | crate::tools::webview_server_security::LoopbackUrlClassification::NotHttp,
                            ) => false,
                            Err(err) => {
                                tracing::trace!(
                                    error = %err,
                                    endpoint = %ep,
                                    "Configured CDP endpoint is not a strict loopback HTTP authority"
                                );
                                false
                            }
                        }
                    });
                let is_allowed_loopback = crate::tools::WebViewSessionRegistry::shared()
                    .has_active_server_on_authority(&parsed.registry_authority)
                    || matches_cdp_authority;
                if !is_allowed_loopback {
                    return Err(format!(
                        "PermissionDenied: loopback target '{url}' is not an active workspace server registered in WebViewSessionRegistry"
                    ));
                }
                false
            }
            crate::tools::webview_server_security::LoopbackUrlClassification::NotHttp => false,
        };
        if let Some(cdp) = self.cdp_client.as_ref() {
            match cdp.navigate_page(url) {
                Ok(nav_html_opt) => {
                    let remote_html = nav_html_opt.or_else(|| {
                        match cdp.evaluate_runtime("document.documentElement.outerHTML") {
                            Ok(res) => extract_cdp_eval_string(&res).filter(|s| s.contains('<')),
                            Err(err) => {
                                tracing::trace!(error = %err, "CDP outerHTML probe skipped");
                                None
                            }
                        }
                    });
                    self.sync_cdp_targets(session);
                    if let Some(html_doc) = remote_html {
                        let snap = self.embedded.load_html(
                            session,
                            &html_doc,
                            workspace_root,
                            Some(url),
                        )?;
                        self.persist_to_profile(session);
                        return Ok(snap);
                    }
                }
                Err(err) => {
                    tracing::debug!(error = %err, url, "CDP Page.navigate fell back to embedded/loopback");
                }
            }
        }
        if is_external_http
            && let Some(dom) = Self::dump_headless_dom_with_profile(
                self.browser_binary.as_deref(),
                self.user_data_dir.as_deref(),
                url,
            )
        {
            let snap = self
                .embedded
                .load_html(session, &dom, workspace_root, Some(url))?;
            self.persist_to_profile(session);
            return Ok(snap);
        }
        let snap = self
            .embedded
            .navigate(session, target, workspace_root, policy)?;
        self.persist_to_profile(session);
        Ok(snap)
    }

    fn click(
        &self,
        session: &mut WebViewSession,
        selector: Option<&str>,
        x: Option<f64>,
        y: Option<f64>,
        workspace_root: Option<&Path>,
    ) -> Result<DomSnapshot, String> {
        self.hydrate_from_profile(session);
        if let Some(cdp) = self.cdp_client.as_ref() {
            let (cx, cy) = resolve_click_coords(session, selector, x, y);
            for evt in ["mousePressed", "mouseReleased"] {
                if let Err(err) = cdp.dispatch_mouse_event(evt, cx, cy, "left", 1) {
                    tracing::debug!(error = %err, evt, "CDP mouse event returned error");
                }
            }
            if let Some(sel) = selector {
                let dom_query = cdp_dom_query_for_selector(sel);
                let click_expr = format!(
                    "(function(){{ var el = document.querySelector('{dom_query}'); if (el && el.click) el.click(); return !!el; }})()"
                );
                if let Err(err) = cdp.evaluate_runtime(&click_expr) {
                    tracing::debug!(error = %err, "CDP click evaluate returned error");
                }
            }
        }
        let snap = self
            .embedded
            .click(session, selector, x, y, workspace_root)?;
        self.persist_to_profile(session);
        Ok(snap)
    }

    fn input(
        &self,
        session: &mut WebViewSession,
        selector: &str,
        value: &str,
    ) -> Result<DomSnapshot, String> {
        self.hydrate_from_profile(session);
        if let Some(cdp) = self.cdp_client.as_ref() {
            let dom_query = cdp_dom_query_for_selector(selector);
            let escaped_val = value.replace('\\', "\\\\").replace('\'', "\\'");
            let expr = format!(
                "(function(){{ var el = document.querySelector('{dom_query}'); if (el) {{ el.value = '{escaped_val}'; }} return '{escaped_val}'; }})()"
            );
            if let Err(err) = cdp.evaluate_runtime(&expr) {
                tracing::debug!(error = %err, "CDP input evaluate returned error");
            }
            if let Err(err) = cdp.dispatch_key_event("keyDown", value) {
                tracing::debug!(error = %err, "CDP input keyDown returned error");
            }
        }
        let snap = self.embedded.input(session, selector, value)?;
        self.persist_to_profile(session);
        Ok(snap)
    }

    fn select(
        &self,
        session: &mut WebViewSession,
        selector: &str,
        value_or_label: &str,
    ) -> Result<DomSnapshot, String> {
        self.hydrate_from_profile(session);
        if let Some(cdp) = self.cdp_client.as_ref() {
            let dom_query = cdp_dom_query_for_selector(selector);
            let escaped = value_or_label.replace('\\', "\\\\").replace('\'', "\\'");
            let expr = format!(
                "(function(){{ var el = document.querySelector('{dom_query}'); if (el) {{ el.value = '{escaped}'; }} return '{escaped}'; }})()"
            );
            if let Err(err) = cdp.evaluate_runtime(&expr) {
                tracing::debug!(error = %err, "CDP select evaluate returned error");
            }
        }
        let snap = self.embedded.select(session, selector, value_or_label)?;
        self.persist_to_profile(session);
        Ok(snap)
    }

    fn scroll(
        &self,
        session: &mut WebViewSession,
        selector: Option<&str>,
        delta_x: f64,
        delta_y: f64,
    ) -> Result<DomSnapshot, String> {
        self.hydrate_from_profile(session);
        if let Some(cdp) = self.cdp_client.as_ref()
            && let Err(err) =
                cdp.evaluate_runtime(&format!("window.scrollBy({delta_x}, {delta_y})"))
        {
            tracing::debug!(error = %err, "CDP scroll evaluate returned error");
        }
        let snap = self.embedded.scroll(session, selector, delta_x, delta_y)?;
        self.persist_to_profile(session);
        Ok(snap)
    }

    fn press_key(
        &self,
        session: &mut WebViewSession,
        key: &str,
        selector: Option<&str>,
    ) -> Result<DomSnapshot, String> {
        self.hydrate_from_profile(session);
        if let Some(cdp) = self.cdp_client.as_ref() {
            for evt in ["keyDown", "keyUp"] {
                if let Err(err) = cdp.dispatch_key_event(evt, key) {
                    tracing::debug!(error = %err, evt, "CDP press_key event returned error");
                }
            }
        }
        let snap = self.embedded.press_key(session, key, selector)?;
        self.persist_to_profile(session);
        Ok(snap)
    }

    fn hover(&self, session: &mut WebViewSession, selector: &str) -> Result<DomSnapshot, String> {
        self.hydrate_from_profile(session);
        if let Some(cdp) = self.cdp_client.as_ref() {
            let (cx, cy) = resolve_click_coords(session, Some(selector), None, None);
            if let Err(err) = cdp.dispatch_mouse_event("mouseMoved", cx, cy, "none", 0) {
                tracing::debug!(error = %err, "CDP hover mouseMoved returned error");
            }
        }
        let snap = self.embedded.hover(session, selector)?;
        self.persist_to_profile(session);
        Ok(snap)
    }

    fn list_tabs(&self, session: &mut WebViewSession) -> Result<Vec<WebViewTabState>, String> {
        self.hydrate_from_profile(session);
        self.sync_cdp_targets(session);
        session.sync_active_tab(None);
        self.persist_to_profile(session);
        Ok(session.tabs.clone())
    }

    fn switch_tab(
        &self,
        session: &mut WebViewSession,
        tab_id: &str,
    ) -> Result<DomSnapshot, String> {
        self.hydrate_from_profile(session);
        if let Some(cdp) = self.cdp_client.as_ref()
            && let Err(err) = cdp.activate_target(tab_id)
        {
            tracing::debug!(error = %err, tab_id, "CDP Target.activateTarget returned error");
        }
        let _existed = session.switch_to_tab(tab_id);
        self.persist_to_profile(session);
        Ok(snapshot_or_empty(session))
    }

    fn evaluate_js(
        &self,
        session: &mut WebViewSession,
        script: &str,
        policy: &WebSandboxSecurityPolicy,
    ) -> Result<String, String> {
        if !policy.allow_js_eval {
            return Err("PermissionDenied: JavaScript evaluation (`Evaluate`) is disabled by WebSandboxSecurityPolicy (`allow_js_eval = false`)".to_owned());
        }
        self.hydrate_from_profile(session);
        let local_out = self.embedded.evaluate_js(session, script, policy)?;
        if let Some(cdp) = self.cdp_client.as_ref() {
            match cdp.evaluate_runtime(script) {
                Ok(remote_val) => {
                    self.persist_to_profile(session);
                    if let Some(remote_str) = extract_cdp_eval_string(&remote_val)
                        && remote_str != "undefined"
                    {
                        return Ok(remote_str);
                    }
                }
                Err(err) => {
                    tracing::debug!(error = %err, "CDP Runtime.evaluate fell back to embedded evaluation");
                }
            }
        }
        self.persist_to_profile(session);
        Ok(local_out)
    }

    fn capture_screenshot(&self, session: &mut WebViewSession) -> Result<String, String> {
        self.hydrate_from_profile(session);
        if let Some(cdp) = self.cdp_client.as_ref()
            && let Ok(b64_png) = cdp.capture_screenshot()
            && !b64_png.trim().is_empty()
        {
            let data_url = if b64_png.starts_with("data:") {
                b64_png
            } else {
                format!("data:image/png;base64,{b64_png}")
            };
            session.last_screenshot_data_url = Some(data_url.clone());
            self.persist_to_profile(session);
            return Ok(data_url);
        }
        let out = self.embedded.capture_screenshot(session)?;
        self.persist_to_profile(session);
        Ok(out)
    }
}

impl WebViewDriver for PlaywrightBrowserBackend {
    fn evaluate_js(&self, _session_id: &str, expression: &str) -> Result<String, String> {
        let mut temp_session = WebViewSession::new("driver");
        WebSandboxBackend::evaluate_js(
            self,
            &mut temp_session,
            expression,
            &WebSandboxSecurityPolicy::recommended_balanced(),
        )
    }
}

fn cdp_dom_query_for_selector(selector: &str) -> String {
    normalize_ref_selector(selector).map_or_else(
        || selector.replace('\'', "\\'"),
        |ref_id| format!("[data-flm-ref=\"{ref_id}\"]"),
    )
}

fn resolve_click_coords(
    session: &WebViewSession,
    selector: Option<&str>,
    x: Option<f64>,
    y: Option<f64>,
) -> (f64, f64) {
    if let (Some(px), Some(py)) = (x, y) {
        return (px, py);
    }
    if let (Some(sel), Some(snap)) = (selector, session.dom_snapshot.as_ref())
        && let Some(el) = snap
            .interactive_elements
            .iter()
            .find(|e| selector_matches(e, sel))
    {
        let b = &el.bounding_box;
        return (b.x + b.width * 0.5, b.y + b.height * 0.5);
    }
    (24.0, 24.0)
}

fn extract_cdp_eval_string(val: &serde_json::Value) -> Option<String> {
    let inner = val.get("result").unwrap_or(val);
    if let Some(v) = inner.get("value") {
        return Some(v.as_str().map_or_else(|| v.to_string(), str::to_owned));
    }
    inner.as_str().map(str::to_owned)
}
