#![forbid(unsafe_code)]
//! Lightweight non-`dom-js` fallback statement evaluator compiled only when the `dom-js`
//! (`boa_engine`) feature flag is disabled (e.g. minimal mobile/wasm builds where OS `WebView` or
//! iframe handles JS execution).

use crate::tools::{
    webview::{ConsoleLogRecord, RuntimeErrorRecord, WebViewSession, WebViewTabState},
    webview_runtime::{
        evaluate_script_on_session, neutralize_page_text, selector_matches,
        set_element_text_or_create, split_js_statements, trigger_click_on_session,
    },
};

pub(crate) fn eval_single_statement(session: &mut WebViewSession, raw_stmt: &str) -> String {
    let stmt = strip_js_var_decl(raw_stmt.trim());
    if let Some(after_fn) = stmt.strip_prefix("function ")
        && let Some((sig, rest_block)) = after_fn.split_once('(')
        && let (Some(open_brace), Some(close_brace)) = (rest_block.find('{'), rest_block.rfind('}'))
        && open_brace < close_brace
    {
        let fn_name = sig.trim();
        if !fn_name.is_empty()
            && fn_name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
            && let Some(fn_body_slice) = rest_block.get(open_brace + 1..close_brace)
        {
            let fn_body = fn_body_slice.trim().to_owned();
            session.window_state.insert(
                format!("__fn_{fn_name}"),
                serde_json::Value::String(fn_body),
            );
            return fn_name.to_owned();
        }
    }
    if let Some(fn_call_name) = stmt.strip_suffix("()").map(str::trim).filter(|name| {
        !name.is_empty()
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
    }) && let Some(fn_body) = session
        .window_state
        .get(&format!("__fn_{fn_call_name}"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
    {
        return evaluate_script_on_session(session, &fn_body);
    }
    for (prefix, level) in [
        ("console.log(", "log"),
        ("console.info(", "info"),
        ("console.warn(", "warn"),
        ("console.error(", "error"),
    ] {
        if let Some(inner) = stmt.strip_prefix(prefix).and_then(|s| s.strip_suffix(')')) {
            let msg = eval_js_expr(session, inner.trim());
            let ts = i64::try_from(session.console_logs.len())
                .unwrap_or(0)
                .saturating_add(1);
            session.console_logs.push(ConsoleLogRecord {
                level: level.to_owned(),
                message: neutralize_page_text(&msg),
                timestamp_ms: ts,
            });
            return msg;
        }
    }
    if let Some(rest) = stmt.strip_prefix("throw ") {
        let msg = rest
            .trim()
            .strip_prefix("new Error(")
            .and_then(|s| s.strip_suffix(')'))
            .map_or_else(
                || unquote_js_literal(rest.trim()),
                |s| unquote_js_literal(s.trim()),
            );
        record_runtime_error(session, &msg);
        return format!("Error: {msg}");
    }
    if let Some(rest) = stmt
        .strip_prefix("window.localStorage.")
        .or_else(|| stmt.strip_prefix("localStorage."))
    {
        if let Some(inner) = rest
            .strip_prefix("setItem(")
            .and_then(|s| s.strip_suffix(')'))
            && let Some((k_raw, v_raw)) = inner.split_once(',')
        {
            let (k, v) = (
                eval_js_expr(session, k_raw.trim()),
                eval_js_expr(session, v_raw.trim()),
            );
            session.local_storage.insert(k, v.clone());
            return v;
        }
        if let Some(inner) = rest
            .strip_prefix("removeItem(")
            .and_then(|s| s.strip_suffix(')'))
        {
            let key = eval_js_expr(session, inner.trim());
            session.local_storage.remove(&key);
            return "undefined".to_owned();
        }
        if rest == "clear()" {
            session.local_storage.clear();
            return "undefined".to_owned();
        }
    }
    if let Some(rhs) = stmt.strip_prefix("document.cookie")
        && let Some(val_expr) = rhs.trim().strip_prefix('=')
        && !val_expr.starts_with('=')
    {
        let cookie_str = eval_js_expr(session, val_expr.trim());
        let first_pair = cookie_str.split(';').next().unwrap_or("").trim();
        if let Some((ck, cv)) = first_pair.split_once('=') {
            session
                .cookies
                .insert(ck.trim().to_owned(), cv.trim().to_owned());
        }
        return cookie_str;
    }
    for (scroll_fn, is_rel) in [
        ("window.scrollBy(", true),
        ("scrollBy(", true),
        ("window.scrollTo(", false),
        ("scrollTo(", false),
    ] {
        if let Some(inner) = stmt
            .strip_prefix(scroll_fn)
            .and_then(|s| s.strip_suffix(')'))
            && let Some((x_str, y_str)) = inner.split_once(',')
        {
            let vx = x_str.trim().parse::<f64>().unwrap_or(0.0);
            let vy = y_str.trim().parse::<f64>().unwrap_or(0.0);
            session.scroll_x = if is_rel { session.scroll_x + vx } else { vx };
            session.scroll_y = if is_rel { session.scroll_y + vy } else { vy };
            session.window_state.insert(
                "scrollX".to_owned(),
                serde_json::Value::from(session.scroll_x),
            );
            session.window_state.insert(
                "scrollY".to_owned(),
                serde_json::Value::from(session.scroll_y),
            );
            return "undefined".to_owned();
        }
    }
    if let Some(inner) = stmt
        .strip_prefix("window.open(")
        .and_then(|s| s.strip_suffix(')'))
    {
        let url = eval_js_expr(session, inner.split(',').next().unwrap_or("").trim());
        let new_tab_id = format!("tab-{}", session.tabs.len() + 1);
        session.tabs.push(WebViewTabState {
            tab_id: new_tab_id.clone(),
            url,
            title: String::new(),
            active: false,
            html_source: None,
            dom_snapshot: None,
        });
        return new_tab_id;
    }
    if let Some(rhs) = stmt.strip_prefix("document.title")
        && let Some(val_expr) = rhs.trim().strip_prefix('=')
        && !val_expr.starts_with('=')
    {
        let new_title = eval_js_expr(session, val_expr.trim());
        if let Some(snap) = &mut session.dom_snapshot {
            snap.title = neutralize_page_text(&new_title);
        }
        return new_title;
    }
    if let Some((selector, tail)) = parse_dom_selector_call(stmt) {
        let tail = tail.trim();
        if tail == ".click()" {
            let (clicked, matched_selector) =
                trigger_click_on_session(session, Some(&selector), None, None);
            tracing::trace!(clicked, %matched_selector, "evaluated DOM selector .click()");
            return clicked.to_string();
        }
        for prop in [".textContent", ".innerText", ".innerHTML", ".value"] {
            if let Some(after_prop) = tail.strip_prefix(prop)
                && let Some(rhs) = after_prop.trim().strip_prefix('=')
                && !rhs.starts_with('=')
            {
                let val = eval_js_expr(session, rhs.trim());
                set_element_text_or_create(session, &selector, &val);
                return val;
            }
        }
    }
    if let Some(val) = try_eval_window_assignment(session, stmt) {
        return val;
    }
    eval_js_expr(session, stmt)
}

fn try_eval_window_assignment(session: &mut WebViewSession, stmt: &str) -> Option<String> {
    let (target, rhs) = stmt.split_once('=')?;
    if rhs.starts_with('=') || target.ends_with(['!', '<', '>', '=']) {
        return None;
    }
    let target = target.trim();
    let raw_var = target.strip_prefix("window.").unwrap_or(target);
    let normalized_var = normalize_bracket_member_access(raw_var);
    let var_name = normalized_var.as_str();
    let is_valid = var_name.starts_with("__")
        || var_name.contains('.')
        || var_name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_');
    if !is_valid {
        return None;
    }
    let rhs_trimmed = rhs.trim();
    if (rhs_trimmed.contains("=>") || rhs_trimmed.contains("function"))
        && let (Some(open_brace), Some(close_brace)) =
            (rhs_trimmed.find('{'), rhs_trimmed.rfind('}'))
        && open_brace < close_brace
        && let Some(iife_body) = rhs_trimmed.get(open_brace + 1..=close_brace)
    {
        let inner_brace = iife_body
            .find('}')
            .unwrap_or_else(|| iife_body.len().saturating_sub(1));
        if let Some(slice) = iife_body.get(..inner_brace) {
            for inner_stmt in split_js_statements(slice) {
                let clean_inner = inner_stmt.trim();
                if !clean_inner.is_empty()
                    && !clean_inner.starts_with("//")
                    && !clean_inner.starts_with("return ")
                {
                    let inner_out = eval_single_statement(session, clean_inner);
                    tracing::trace!(
                        output_len = inner_out.len(),
                        "evaluated inline window function statement"
                    );
                }
            }
        }
        return Some(var_name.to_owned());
    }
    let val = eval_js_expr(session, rhs_trimmed);
    let json_val = match val.parse::<i64>() {
        Ok(n) => serde_json::Value::Number(n.into()),
        Err(parse_err) => {
            tracing::trace!(error = %parse_err, "js assignment stored as string");
            serde_json::Value::String(val.clone())
        }
    };
    session.window_state.insert(var_name.to_owned(), json_val);
    Some(val)
}

fn normalize_bracket_member_access(expr: &str) -> String {
    if let Some((obj, rest)) = expr.split_once('[')
        && let Some(key_raw) = rest.strip_suffix(']')
    {
        let key = unquote_js_literal(key_raw.trim());
        let obj_clean = obj.trim();
        if !obj_clean.is_empty() && !key.is_empty() {
            return format!("{obj_clean}.{key}");
        }
    }
    expr.to_owned()
}

fn strip_js_var_decl(stmt: &str) -> &str {
    for kw in ["const ", "let ", "var "] {
        if let Some(rest) = stmt.strip_prefix(kw)
            && let Some((ident, rhs)) = rest.split_once('=')
            && !rhs.starts_with('=')
            && ident
                .trim()
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
        {
            return rest.trim();
        }
    }
    stmt
}

fn record_runtime_error(session: &mut WebViewSession, msg: &str) {
    let base = match i64::try_from(session.runtime_errors.len()) {
        Ok(v) => v,
        Err(err) => {
            tracing::trace!(error = %err, "runtime_errors len overflowed i64");
            i64::MAX
        }
    };
    let ts = base.saturating_add(1);
    session.runtime_errors.push(RuntimeErrorRecord {
        message: neutralize_page_text(msg),
        source_line: 1,
        source_column: 1,
        source_url: "eval".to_owned(),
        stack_trace: format!("Error: {msg}\n    at eval:1:1"),
        timestamp_ms: ts,
    });
}

fn eval_js_expr(session: &mut WebViewSession, expr: &str) -> String {
    let trimmed = expr.trim();
    if let Some(inner) = trimmed
        .strip_prefix("String(")
        .and_then(|s| s.strip_suffix(')'))
    {
        return eval_js_expr(session, inner);
    }
    if trimmed.contains('+')
        && (trimmed.contains('\'') || trimmed.contains('"'))
        && !trimmed.contains("flmHost.invoke")
    {
        return trimmed
            .split('+')
            .map(|p| eval_js_atom(session, p.trim()))
            .collect();
    }
    eval_js_atom(session, trimmed)
}

fn eval_js_atom(session: &mut WebViewSession, raw_atom: &str) -> String {
    let atom = raw_atom
        .trim()
        .strip_prefix("await ")
        .unwrap_or_else(|| raw_atom.trim())
        .trim();
    if (atom.starts_with('"') && atom.ends_with('"'))
        || (atom.starts_with('\'') && atom.ends_with('\''))
        || (atom.starts_with('`') && atom.ends_with('`'))
    {
        return unquote_js_literal(atom);
    }
    if atom == "document.title" {
        return session
            .dom_snapshot
            .as_ref()
            .map_or_else(String::new, |s| s.title.clone());
    }
    if atom == "document.cookie" {
        let mut pairs: Vec<String> = session
            .cookies
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        pairs.sort();
        return pairs.join("; ");
    }
    if let Some(inner) = atom
        .strip_prefix("window.localStorage.getItem(")
        .or_else(|| atom.strip_prefix("localStorage.getItem("))
        .and_then(|s| s.strip_suffix(')'))
    {
        let key = unquote_js_literal(inner.trim());
        return session
            .local_storage
            .get(&key)
            .cloned()
            .unwrap_or_else(|| "null".to_owned());
    }
    if atom == "window.scrollX" || atom == "scrollX" {
        return session.scroll_x.to_string();
    }
    if atom == "window.scrollY" || atom == "scrollY" {
        return session.scroll_y.to_string();
    }
    if atom == "document.body.innerText" || atom == "document.body.textContent" {
        return session
            .dom_snapshot
            .as_ref()
            .map_or_else(String::new, |s| s.visible_text_summary.clone());
    }
    if let Some(last_prop) = atom
        .strip_prefix("window.flmHost.lastResult")
        .or_else(|| atom.strip_prefix("flmHost.lastResult"))
    {
        return format_rpc_value_with_prop(session.last_host_rpc_result.as_ref(), last_prop.trim());
    }
    if let Some(rpc_out) = try_eval_host_rpc_call(session, atom) {
        return rpc_out;
    }
    if let Some((selector, tail)) = parse_dom_selector_call(atom)
        && matches!(
            tail.trim(),
            ".textContent" | ".innerText" | ".innerHTML" | ".value"
        )
    {
        return session
            .dom_snapshot
            .as_ref()
            .and_then(|snap| {
                snap.interactive_elements
                    .iter()
                    .find(|e| selector_matches(e, &selector))
            })
            .map_or_else(String::new, |el| el.text.clone());
    }
    let raw_lookup = atom.strip_prefix("window.").unwrap_or(atom);
    let lookup_key = normalize_bracket_member_access(raw_lookup);
    if let Some(val) = session.window_state.get(lookup_key.as_str()) {
        return val.as_str().map_or_else(|| val.to_string(), str::to_owned);
    }
    atom.to_owned()
}

fn try_eval_host_rpc_call(session: &mut WebViewSession, atom: &str) -> Option<String> {
    let (core_call, trailing_prop) = split_call_and_trailing_prop(atom);
    let hooks = session
        .js_hooks
        .clone()
        .unwrap_or_else(crate::tools::webview_backend::WebSandboxJsHookRegistry::shared);
    let (api_name, args_val) = if let Some(rest) = core_call
        .strip_prefix("window.flmHost.invoke(")
        .or_else(|| core_call.strip_prefix("flmHost.invoke("))
    {
        parse_flm_host_invoke_args(rest.strip_suffix(')')?)?
    } else {
        hooks.resolve_wrapper_call(core_call)?
    };
    match hooks.invoke_with_policy(
        &session.session_id,
        &api_name,
        &args_val,
        session.allow_custom_host_apis,
        true,
    ) {
        Ok(val) => {
            session.last_host_rpc_result = Some(val.clone());
            Some(format_rpc_value_with_prop(Some(&val), trailing_prop))
        }
        Err(err) => {
            record_runtime_error(session, &err);
            Some(format!("Error: {err}"))
        }
    }
}

fn split_call_and_trailing_prop(atom: &str) -> (&str, &str) {
    let trimmed = atom.trim();
    if let Some(inner_paren) = trimmed.strip_prefix('(')
        && let Some((inside, after_close)) = inner_paren.rsplit_once(')')
        && after_close.trim().starts_with('.')
    {
        let clean = inside
            .trim()
            .strip_prefix("await ")
            .unwrap_or_else(|| inside.trim());
        return (clean.trim(), after_close.trim());
    }
    if let Some(last_paren) = trimmed.rfind(')')
        && let Some((head, after)) = trimmed.split_at_checked(last_paren + 1)
        && after.trim().starts_with('.')
    {
        return (head, after.trim());
    }
    (trimmed, "")
}

fn format_rpc_value_with_prop(val: Option<&serde_json::Value>, prop_suffix: &str) -> String {
    let Some(mut current) = val else {
        return "null".to_owned();
    };
    let clean_prop = prop_suffix.trim().trim_start_matches('.');
    if !clean_prop.is_empty() {
        for seg in clean_prop.split('.') {
            let Some(next_val) = current.get(seg.trim()) else {
                return "undefined".to_owned();
            };
            current = next_val;
        }
    }
    current
        .as_str()
        .map_or_else(|| current.to_string(), str::to_owned)
}

fn parse_flm_host_invoke_args(inner: &str) -> Option<(String, serde_json::Value)> {
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut in_quote: Option<char> = None;
    let mut split_comma = None;
    for (idx, ch) in trimmed.char_indices() {
        if let Some(q) = in_quote {
            if ch == q {
                in_quote = None;
            }
        } else if matches!(ch, '"' | '\'' | '`') {
            in_quote = Some(ch);
        } else if ch == ',' {
            split_comma = Some(idx);
            break;
        }
    }
    match split_comma {
        Some(c) => {
            let (left, right_with_comma) = trimmed.split_at_checked(c)?;
            let right = right_with_comma.strip_prefix(',')?;
            Some((
                unquote_js_literal(left.trim()),
                parse_js_object_or_json(right.trim()),
            ))
        }
        None => Some((
            unquote_js_literal(trimmed),
            serde_json::Value::Object(serde_json::Map::new()),
        )),
    }
}

fn parse_js_object_or_json(raw: &str) -> serde_json::Value {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "null" || trimmed == "undefined" {
        return serde_json::Value::Object(serde_json::Map::new());
    }
    match serde_json::from_str::<serde_json::Value>(trimmed) {
        Ok(val) => return val,
        Err(err) => {
            tracing::trace!(error = %err, "JS argument is not strict JSON; parsing object literal");
        }
    }
    if let Some(inner) = trimmed.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
        let mut map = serde_json::Map::new();
        for pair in inner.split(',') {
            if let Some((k_raw, v_raw)) = pair.trim().split_once(':') {
                let (k, v_trim) = (unquote_js_literal(k_raw.trim()), v_raw.trim());
                let v = match v_trim {
                    "true" => serde_json::Value::Bool(true),
                    "false" => serde_json::Value::Bool(false),
                    _ => match v_trim.parse::<i64>() {
                        Ok(parsed_int) => serde_json::Value::from(parsed_int),
                        Err(err) => {
                            tracing::trace!(
                                error = %err,
                                raw = v_trim,
                                "JS literal field is non-integer; treating as string"
                            );
                            serde_json::Value::String(unquote_js_literal(v_trim))
                        }
                    },
                };
                map.insert(k, v);
            }
        }
        return serde_json::Value::Object(map);
    }
    serde_json::Value::String(unquote_js_literal(trimmed))
}

fn parse_dom_selector_call(stmt: &str) -> Option<(String, &str)> {
    if let Some(rest) = stmt.strip_prefix("document.getElementById(") {
        let (inside, after) = rest.split_once(')')?;
        return Some((format!("#{}", unquote_js_literal(inside.trim())), after));
    }
    if let Some(rest) = stmt.strip_prefix("document.querySelector(") {
        let (inside, after) = rest.split_once(')')?;
        return Some((unquote_js_literal(inside.trim()), after));
    }
    None
}

fn unquote_js_literal(s: &str) -> String {
    let t = s.trim();
    t.strip_prefix('"')
        .and_then(|x| x.strip_suffix('"'))
        .or_else(|| t.strip_prefix('\'').and_then(|x| x.strip_suffix('\'')))
        .or_else(|| t.strip_prefix('`').and_then(|x| x.strip_suffix('`')))
        .unwrap_or(t)
        .to_owned()
}
