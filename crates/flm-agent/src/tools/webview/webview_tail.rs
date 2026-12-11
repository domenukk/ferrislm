//! Submodule `webview_tail` extracted from `webview.rs` (`L113.B` & `Track L138.D.1`).

pub(super) use super::*;
use crate::tools::webview_output::{
    WebViewActionPayload, WebViewCallHostApiOutput, WebViewClickCoordinates, WebViewClickOutput,
    WebViewEvaluateOutput, WebViewHoverOutput, WebViewInputOutput, WebViewInspectOutput,
    WebViewListTabsOutput, WebViewPressKeyOutput, WebViewRegisterJsHookOutput, WebViewScrollOutput,
    WebViewSelectOutput, WebViewSwitchTabOutput,
};

fn matches_configured_cdp_authority(cdp_endpoint: Option<&str>, registry_authority: &str) -> bool {
    let Some(ep) = cdp_endpoint.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    match crate::tools::webview_server_security::classify_strict_loopback_http_url(ep) {
        Ok(crate::tools::webview_server_security::LoopbackUrlClassification::Loopback(parsed)) => {
            parsed.registry_authority == registry_authority
        }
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
}

impl Tool for WebViewInspectTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    /// Declares [`Permission::Network`] because every read path returns text captured from a
    /// live, attacker-controlled page.
    fn permission(&self) -> Permission {
        Permission::Network
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> crate::tool::ToolFuture<'a> {
        Box::pin(async move {
            self.spec.validate_args(args)?;
            let mut parsed: WebViewArgs =
                serde_json::from_value(args.clone()).map_err(|e| ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!("failed to parse args: {e}"),
                })?;

            let mut fetched_url: Option<String> = None;
            let has_cdp = self
                .sandbox_config
                .cdp_endpoint
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty());
            let is_non_nav_control_action = matches!(
                parsed.action,
                WebViewAction::Serve
                    | WebViewAction::StopServer
                    | WebViewAction::RegisterJsHook
                    | WebViewAction::CallHostApi
            );
            if !is_non_nav_control_action
                && parsed.html.is_none()
                && let Some(target_url) = parsed.url.as_deref()
                && !target_url.trim().is_empty()
            {
                let trimmed = target_url.trim();
                let is_external = self.validate_http_navigation_target(trimmed)?;
                if is_external && !has_cdp {
                    let req_tool = crate::tools::HttpRequestTool::new();
                    let req_args = serde_json::to_value(crate::tools::HttpRequestArgs {
                        url: trimmed.to_owned(),
                        method: crate::tools::HttpMethod::Get,
                        headers: std::collections::BTreeMap::new(),
                        query_params: std::collections::BTreeMap::new(),
                        body: None,
                        response_format: crate::tools::ResponseFormat::RawText,
                        save_path: None,
                    })
                    .map_err(|err| ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!("failed serializing HttpRequestArgs: {err}"),
                    })?;
                    let resp_val = req_tool.execute(&req_args).await?;
                    let resp: crate::tools::HttpRequestResult = serde_json::from_value(resp_val)
                        .map_err(|err| ToolError::ExecutionFailed {
                            name: self.name().clone(),
                            message: format!("failed deserializing HttpRequestResult: {err}"),
                        })?;
                    let body = resp.text_body.ok_or_else(|| ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!("HTTP response for '{trimmed}' contained no text_body"),
                    })?;
                    parsed.html = Some(body);
                }
                fetched_url = Some(trimmed.to_owned());
            }

            let mut out = self.execute_parsed_typed(parsed)?;
            if fetched_url.is_some() {
                out.loaded_url = fetched_url;
            }
            serde_json::to_value(out).map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed serializing WebViewInspectOutput: {err}"),
            })
        })
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: WebViewArgs =
            serde_json::from_value(args.clone()).map_err(|e| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("failed to parse args: {e}"),
            })?;
        self.execute_parsed(parsed)
    }
}

impl WebViewInspectTool {
    fn validate_http_navigation_target(&self, trimmed: &str) -> Result<bool, ToolError> {
        let classification =
            crate::tools::webview_server_security::classify_strict_loopback_http_url(trimmed)
                .map_err(|reason| ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!("invalid HTTP(S) URL '{trimmed}': {reason}"),
                })?;
        match classification {
            crate::tools::webview_server_security::LoopbackUrlClassification::External => {
                if !self.security_policy.allow_external_navigation {
                    return Err(ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!(
                            "PermissionDenied: external URL navigation to '{trimmed}' is disabled by WebSandboxSecurityPolicy"
                        ),
                    });
                }
                crate::tools::webview_native_bridge::validate_external_webview_url_ssrf(trimmed)
                    .map_err(|message| ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message,
                    })?;
                Ok(true)
            }
            crate::tools::webview_server_security::LoopbackUrlClassification::Loopback(
                ref parsed_loopback,
            ) => {
                let is_allowed_loopback = self
                    .registry
                    .has_active_server_on_authority(&parsed_loopback.registry_authority)
                    || matches_configured_cdp_authority(
                        self.sandbox_config.cdp_endpoint.as_deref(),
                        &parsed_loopback.registry_authority,
                    );
                if !is_allowed_loopback {
                    return Err(ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!(
                            "PermissionDenied: loopback target '{trimmed}' is not an active workspace server registered in WebViewSessionRegistry"
                        ),
                    });
                }
                Ok(false)
            }
            crate::tools::webview_server_security::LoopbackUrlClassification::NotHttp => Ok(false),
        }
    }

    fn resolve_backend(
        &self,
        override_mode: Option<crate::tools::webview_backend::WebSandboxBackendPreference>,
    ) -> Arc<dyn crate::tools::webview_backend::WebSandboxBackend> {
        if let Some(mode) = override_mode {
            let mut cfg = self.sandbox_config.clone();
            cfg.backend_mode = mode;
            crate::tools::webview_backend::WebSandboxBackendRegistry::select_with_config_and_hooks(
                &cfg,
                self.js_hooks.clone(),
            )
        } else {
            Arc::clone(&self.backend)
        }
    }

    fn lookup_ref_id(session: &WebViewSession, selector: Option<&str>) -> Option<String> {
        let sel = selector?;
        session
            .dom_snapshot
            .as_ref()?
            .interactive_elements
            .iter()
            .find(|el| crate::tools::webview_runtime::selector_matches(el, sel))
            .map(|el| el.ref_id.clone())
    }

    fn session_summary_and_title(sess: &WebViewSession) -> (String, String) {
        let Some(snap) = sess.dom_snapshot.as_ref() else {
            return (String::new(), String::new());
        };
        (snap.visible_text_summary.clone(), snap.title.clone())
    }

    fn require_selector<'a>(
        &self,
        selector: Option<&'a str>,
        action: &str,
    ) -> Result<&'a str, ToolError> {
        selector.ok_or_else(|| ToolError::InvalidArgs {
            name: self.name().clone(),
            reason: format!("missing required argument 'selector' for '{action}' action"),
        })
    }

    fn execute_click(
        &self,
        session_id: &str,
        selector: Option<&str>,
        x: Option<f64>,
        y: Option<f64>,
        active_backend: &Arc<dyn crate::tools::webview_backend::WebSandboxBackend>,
    ) -> WebViewActionPayload {
        let (workspace_root, backend) =
            (self.workspace_root.as_deref(), Arc::clone(active_backend));
        let (
            element_found,
            target,
            matched_ref_id,
            visible_summary,
            title,
            log_count,
            console_errors,
            network_errors,
        ) = self.registry.update_session(session_id, |sess| {
            crate::tools::webview_runtime::ensure_session_dom(sess);
            let (found, matched, ref_id) =
                crate::tools::webview_backend::webview_backend_tail::resolve_click_target(
                    sess, selector, x, y,
                );
            if let Err(err) = backend.click(sess, selector, x, y, workspace_root) {
                tracing::debug!(error = %err, "webview backend click returned error");
                let _fallback =
                    crate::tools::webview_runtime::trigger_click_on_session(sess, selector, x, y);
            }
            sess.sync_telemetry_into_snapshot();
            sess.sync_active_tab(None);
            let (summary, page_title) = Self::session_summary_and_title(sess);
            (
                found,
                matched,
                ref_id,
                summary,
                page_title,
                sess.console_logs.len(),
                sess.collected_console_errors(),
                sess.collected_network_errors(),
            )
        });
        let coordinates = match (x, y) {
            (Some(x_pos), Some(y_pos)) => Some(WebViewClickCoordinates { x: x_pos, y: y_pos }),
            _ => None,
        };
        WebViewActionPayload::Click(WebViewClickOutput {
            session_id: session_id.to_owned(),
            action: "click".to_owned(),
            target,
            title,
            element_found,
            success: true,
            synthetic_event_dispatched: true,
            visible_text_summary: visible_summary,
            log_count,
            ref_id: matched_ref_id,
            coordinates,
            console_errors,
            network_errors,
        })
    }

    fn execute_input(
        &self,
        session_id: &str,
        selector: Option<&str>,
        text: Option<&str>,
        active_backend: &Arc<dyn crate::tools::webview_backend::WebSandboxBackend>,
    ) -> Result<WebViewActionPayload, ToolError> {
        let sel = self.require_selector(selector, "input")?;
        let (input_text, backend) = (text.unwrap_or(""), Arc::clone(active_backend));
        let (element_found, matched_ref_id, visible_summary) =
            self.registry.update_session(session_id, |sess| {
                crate::tools::webview_runtime::ensure_session_dom(sess);
                let ref_id = Self::lookup_ref_id(sess, Some(sel));
                let found = ref_id.is_some();
                if let Err(err) = backend.input(sess, sel, input_text) {
                    tracing::debug!(error = %err, "webview backend input returned error");
                    let _fallback = crate::tools::webview_runtime::trigger_input_on_session(
                        sess, sel, input_text,
                    );
                }
                sess.sync_active_tab(None);
                let (summary, _) = Self::session_summary_and_title(sess);
                (found, ref_id, summary)
            });
        Ok(WebViewActionPayload::Input(WebViewInputOutput {
            session_id: session_id.to_owned(),
            action: "input".to_owned(),
            target_selector: sel.to_owned(),
            value_set: input_text.to_owned(),
            element_found,
            visible_text_summary: visible_summary,
            success: true,
            ref_id: matched_ref_id,
        }))
    }

    fn execute_select(
        &self,
        session_id: &str,
        selector: Option<&str>,
        value_or_label: Option<&str>,
        active_backend: &Arc<dyn crate::tools::webview_backend::WebSandboxBackend>,
    ) -> Result<WebViewActionPayload, ToolError> {
        let sel = self.require_selector(selector, "select")?;
        let (target_val, backend) = (value_or_label.unwrap_or(""), Arc::clone(active_backend));
        let (element_found, resolved_sel, selected_val, matched_ref_id, visible_summary) =
            self.registry.update_session(session_id, |sess| {
                crate::tools::webview_runtime::ensure_session_dom(sess);
                let matched = sess.dom_snapshot.as_ref().and_then(|snap| {
                    snap.interactive_elements
                        .iter()
                        .find(|el| crate::tools::webview_runtime::selector_matches(el, sel))
                        .map(|el| (el.selector.clone(), el.ref_id.clone()))
                });
                let found = matched.is_some();
                let (res_sel, ref_id) = match matched {
                    Some((s, r)) => (s, Some(r)),
                    None => (
                        sel.to_owned(),
                        crate::tools::webview_runtime::normalize_ref_selector(sel)
                            .map(str::to_owned),
                    ),
                };
                if let Err(err) = backend.select(sess, sel, target_val) {
                    tracing::debug!(error = %err, "webview backend select returned error");
                    let _fallback = crate::tools::webview_runtime::trigger_select_on_session(
                        sess, sel, target_val,
                    );
                }
                let chosen_val = sess
                    .window_state
                    .get(&format!("select:{res_sel}"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or(target_val)
                    .to_owned();
                sess.sync_active_tab(None);
                let (summary, _) = Self::session_summary_and_title(sess);
                (found, res_sel, chosen_val, ref_id, summary)
            });
        Ok(WebViewActionPayload::Select(WebViewSelectOutput {
            session_id: session_id.to_owned(),
            action: "select".to_owned(),
            target_selector: resolved_sel,
            selected_value: selected_val,
            element_found,
            visible_text_summary: visible_summary,
            success: true,
            ref_id: matched_ref_id,
        }))
    }

    fn execute_scroll(
        &self,
        session_id: &str,
        selector: Option<&str>,
        delta_x: f64,
        delta_y: f64,
        active_backend: &Arc<dyn crate::tools::webview_backend::WebSandboxBackend>,
    ) -> WebViewActionPayload {
        let backend = Arc::clone(active_backend);
        let (target_sel, scroll_x, scroll_y) = self.registry.update_session(session_id, |sess| {
            let target = selector.unwrap_or("window").to_owned();
            if let Err(err) = backend.scroll(sess, selector, delta_x, delta_y) {
                tracing::debug!(error = %err, "webview backend scroll returned error");
                let _fallback = crate::tools::webview_runtime::trigger_scroll_on_session(
                    sess, selector, delta_x, delta_y,
                );
            }
            (target, sess.scroll_x, sess.scroll_y)
        });
        WebViewActionPayload::Scroll(WebViewScrollOutput {
            session_id: session_id.to_owned(),
            action: "scroll".to_owned(),
            target_selector: target_sel,
            delta_x,
            delta_y,
            scroll_x,
            scroll_y,
            success: true,
        })
    }

    fn execute_press_key(
        &self,
        session_id: &str,
        key: Option<&str>,
        selector: Option<&str>,
        active_backend: &Arc<dyn crate::tools::webview_backend::WebSandboxBackend>,
    ) -> Result<WebViewActionPayload, ToolError> {
        let Some(k) = key.map(str::trim).filter(|s| !s.is_empty()) else {
            return Err(ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: "missing required argument 'key' (or 'text') for 'press_key' action"
                    .to_owned(),
            });
        };
        let backend = Arc::clone(active_backend);
        let (form_submitted, target_sel, matched_ref_id, visible_summary) =
            self.registry.update_session(session_id, |sess| {
                crate::tools::webview_runtime::ensure_session_dom(sess);
                let ref_id = Self::lookup_ref_id(sess, selector);
                if let Err(err) = backend.press_key(sess, k, selector) {
                    tracing::debug!(error = %err, "webview backend press_key returned error");
                    let _fallback = crate::tools::webview_runtime::trigger_press_key_on_session(
                        sess, k, selector,
                    );
                }
                let target = selector
                    .and_then(|sel| {
                        sess.dom_snapshot.as_ref().and_then(|s| {
                            s.interactive_elements
                                .iter()
                                .find(|el| crate::tools::webview_runtime::selector_matches(el, sel))
                                .map(|el| el.selector.clone())
                        })
                    })
                    .or_else(|| selector.map(str::to_owned))
                    .unwrap_or_else(|| "body".to_owned());
                let submitted = k.eq_ignore_ascii_case("Enter");
                sess.sync_active_tab(None);
                let (summary, _) = Self::session_summary_and_title(sess);
                (submitted, target, ref_id, summary)
            });
        Ok(WebViewActionPayload::PressKey(WebViewPressKeyOutput {
            session_id: session_id.to_owned(),
            action: "press_key".to_owned(),
            key: k.to_owned(),
            target_selector: target_sel,
            ref_id: matched_ref_id,
            form_submitted,
            visible_text_summary: visible_summary,
            success: true,
        }))
    }

    fn execute_hover(
        &self,
        session_id: &str,
        selector: Option<&str>,
        active_backend: &Arc<dyn crate::tools::webview_backend::WebSandboxBackend>,
    ) -> Result<WebViewActionPayload, ToolError> {
        let sel = self.require_selector(selector, "hover")?;
        let backend = Arc::clone(active_backend);
        let (element_found, resolved_sel, matched_ref_id, hovered, visible_summary) =
            self.registry.update_session(session_id, |sess| {
                crate::tools::webview_runtime::ensure_session_dom(sess);
                let ref_id = Self::lookup_ref_id(sess, Some(sel));
                let found = ref_id.is_some();
                if let Err(err) = backend.hover(sess, sel) {
                    tracing::debug!(error = %err, "webview backend hover returned error");
                    let _fallback =
                        crate::tools::webview_runtime::trigger_hover_on_session(sess, sel);
                }
                let res_sel = sess
                    .hovered_selector
                    .clone()
                    .unwrap_or_else(|| sel.to_owned());
                sess.sync_active_tab(None);
                let (summary, _) = Self::session_summary_and_title(sess);
                (
                    found,
                    res_sel,
                    ref_id,
                    sess.hovered_selector.clone(),
                    summary,
                )
            });
        Ok(WebViewActionPayload::Hover(WebViewHoverOutput {
            session_id: session_id.to_owned(),
            action: "hover".to_owned(),
            target_selector: resolved_sel,
            ref_id: matched_ref_id,
            hovered_selector: hovered,
            element_found,
            visible_text_summary: visible_summary,
            success: true,
        }))
    }

    fn execute_list_tabs(
        &self,
        session_id: &str,
        active_backend: &Arc<dyn crate::tools::webview_backend::WebSandboxBackend>,
    ) -> WebViewActionPayload {
        let backend = Arc::clone(active_backend);
        let (active_tab_id, tabs) = self.registry.update_session(session_id, |sess| {
            sess.sync_active_tab(None);
            match backend.list_tabs(sess) {
                Ok(backend_tabs) if !backend_tabs.is_empty() => {
                    sess.tabs = backend_tabs;
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::debug!(error = %err, "webview backend list_tabs returned error");
                }
            }
            (sess.active_tab_id.clone(), sess.tabs.clone())
        });
        let tab_count = tabs.len();
        WebViewActionPayload::ListTabs(WebViewListTabsOutput {
            session_id: session_id.to_owned(),
            action: "list_tabs".to_owned(),
            active_tab_id,
            tab_count,
            tabs,
            success: true,
        })
    }

    fn execute_switch_tab(
        &self,
        session_id: &str,
        parsed: &WebViewArgs,
        active_backend: &Arc<dyn crate::tools::webview_backend::WebSandboxBackend>,
    ) -> Result<WebViewActionPayload, ToolError> {
        let target_tab = parsed
            .tab_id
            .as_deref()
            .or(parsed.value.as_deref())
            .or(parsed.text.as_deref())
            .or(parsed.selector.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let Some(tab_id) = target_tab else {
            return Err(ToolError::InvalidArgs {
                name: self.name().clone(),
                reason:
                    "missing required argument 'tab_id' (or 'text'/'value') for 'switch_tab' action"
                        .to_owned(),
            });
        };
        let backend = Arc::clone(active_backend);
        let (active_id, title, visible_summary, tabs) =
            self.registry.update_session(session_id, |sess| {
                let _existed = sess.switch_to_tab(tab_id);
                if let Err(err) = backend.switch_tab(sess, tab_id) {
                    tracing::debug!(error = %err, "webview backend switch_tab returned error");
                }
                let (summary, page_title) = Self::session_summary_and_title(sess);
                (
                    sess.active_tab_id.clone(),
                    page_title,
                    summary,
                    sess.tabs.clone(),
                )
            });
        let tab_count = tabs.len();
        Ok(WebViewActionPayload::SwitchTab(WebViewSwitchTabOutput {
            session_id: session_id.to_owned(),
            action: "switch_tab".to_owned(),
            active_tab_id: active_id,
            title,
            visible_text_summary: visible_summary,
            tab_count,
            tabs,
            success: true,
        }))
    }

    fn execute_evaluate(
        &self,
        session_id: &str,
        script: Option<&str>,
        active_backend: &Arc<dyn crate::tools::webview_backend::WebSandboxBackend>,
    ) -> Result<WebViewActionPayload, ToolError> {
        if !self.security_policy.allow_js_eval {
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: "PermissionDenied: JavaScript evaluation (`Evaluate`) is disabled by WebSandboxSecurityPolicy (`allow_js_eval = false`)".to_owned(),
            });
        }
        let js = script.unwrap_or("");
        let backend = Arc::clone(active_backend);
        let policy = self.security_policy.clone();
        let hooks = self.js_hooks.clone();
        let allow_custom_host_apis = self.sandbox_config.allow_custom_host_apis;
        let (eval_outcome, log_count, error_count, console_errors, network_errors) =
            self.registry.update_session(session_id, |sess| {
                sess.js_hooks = Some(hooks);
                sess.allow_custom_host_apis = allow_custom_host_apis;
                let out = if js.is_empty() {
                    Ok(RESULT_OK.to_owned())
                } else {
                    backend.evaluate_js(sess, js, &policy)
                };
                sess.sync_telemetry_into_snapshot();
                (
                    out,
                    sess.console_logs.len(),
                    sess.runtime_errors.len(),
                    sess.collected_console_errors(),
                    sess.collected_network_errors(),
                )
            });
        let eval_result = match eval_outcome {
            Ok(val) => val,
            Err(err) if err.contains("PermissionDenied") => {
                return Err(ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: err,
                });
            }
            Err(err) => format!("Error: {err}"),
        };
        Ok(WebViewActionPayload::Evaluate(WebViewEvaluateOutput {
            session_id: session_id.to_owned(),
            status: STATUS_EVALUATED.to_owned(),
            result: eval_result,
            log_count,
            error_count,
            console_errors,
            network_errors,
        }))
    }

    fn execute_register_js_hook(
        &self,
        session_id: &str,
        parsed: &WebViewArgs,
    ) -> Result<WebViewActionPayload, ToolError> {
        let Some(api_name) = parsed
            .api_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Err(ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: "missing required argument 'api_name' for 'register_js_hook' action"
                    .to_owned(),
            });
        };
        let wrapper = parsed
            .js_wrapper_script
            .clone()
            .or_else(|| parsed.script.clone());
        let spec = crate::tools::webview_backend::WebSandboxJsHookSpec {
            api_name: api_name.to_owned(),
            description: parsed.text.as_deref().unwrap_or("").to_owned(),
            js_wrapper_script: wrapper.clone(),
            requires_exec_permission: false,
        };
        self.js_hooks
            .register_declarative(spec, parsed.api_args.clone());
        let (hooks, allow_custom) = (
            self.js_hooks.clone(),
            self.sandbox_config.allow_custom_host_apis,
        );
        self.registry.update_session(session_id, |sess| {
            sess.js_hooks = Some(hooks);
            sess.allow_custom_host_apis = allow_custom;
        });
        Ok(WebViewActionPayload::RegisterJsHook(
            WebViewRegisterJsHookOutput {
                session_id: session_id.to_owned(),
                action: "register_js_hook".to_owned(),
                status: "registered".to_owned(),
                api_name: api_name.to_owned(),
                js_wrapper_script: wrapper,
                hook_count: self.js_hooks.list_specs().len(),
            },
        ))
    }

    fn execute_call_host_api(
        &self,
        session_id: &str,
        parsed: &WebViewArgs,
    ) -> Result<WebViewActionPayload, ToolError> {
        let Some(api_name) = parsed
            .api_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Err(ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: "missing required argument 'api_name' for 'call_host_api' action"
                    .to_owned(),
            });
        };
        let args_val = parsed
            .api_args
            .clone()
            .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new()));
        let result_val = self
            .js_hooks
            .invoke_with_policy(
                session_id,
                api_name,
                &args_val,
                self.sandbox_config.allow_custom_host_apis,
                self.security_policy.allow_js_eval,
            )
            .map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: err,
            })?;
        let (hooks, allow_custom, stored) = (
            self.js_hooks.clone(),
            self.sandbox_config.allow_custom_host_apis,
            result_val.clone(),
        );
        self.registry.update_session(session_id, |sess| {
            sess.js_hooks = Some(hooks);
            sess.allow_custom_host_apis = allow_custom;
            sess.last_host_rpc_result = Some(stored);
        });
        Ok(WebViewActionPayload::CallHostApi(
            WebViewCallHostApiOutput {
                session_id: session_id.to_owned(),
                action: "call_host_api".to_owned(),
                status: "ok".to_owned(),
                api_name: api_name.to_owned(),
                result: result_val,
            },
        ))
    }

    fn refresh_native_snapshot_if_needed(
        &self,
        session_id: &str,
        action: WebViewAction,
        loaded_in_this_call: bool,
        active_backend: &Arc<dyn crate::tools::webview_backend::WebSandboxBackend>,
    ) {
        if loaded_in_this_call
            || !matches!(
                action,
                WebViewAction::GetDomState
                    | WebViewAction::Snapshot
                    | WebViewAction::GetConsoleLogs
                    | WebViewAction::GetRuntimeErrors
            )
            || active_backend.kind()
                != crate::tools::webview_backend::WebSandboxBackendKind::NativePlatformWebView
        {
            return;
        }
        let Some(bridge) = crate::tools::webview_native_bridge::active_native_webview_bridge()
        else {
            return;
        };
        self.registry.update_session(session_id, |sess| {
            if sess.dom_snapshot.is_some()
                && let Err(err) =
                    crate::tools::webview_native_bridge::native_snapshot(&bridge, sess)
            {
                tracing::debug!(error = %err, "native WebView snapshot refresh failed");
            }
        });
    }

    fn execute_parsed(&self, parsed: WebViewArgs) -> Result<serde_json::Value, ToolError> {
        let out = self.execute_parsed_typed(parsed)?;
        serde_json::to_value(out).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing WebViewInspectOutput: {err}"),
        })
    }

    fn resolve_effective_session_id(explicit: Option<&str>) -> String {
        if let Some(sid) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
            return sid.to_owned();
        }
        crate::registry::current_dispatch_conversation_id()
            .and_then(|cid| {
                let sanitized: String = cid
                    .chars()
                    .map(|c| {
                        if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                            c
                        } else {
                            '_'
                        }
                    })
                    .collect();
                let trimmed = sanitized.trim_matches('_');
                (!trimmed.is_empty()).then(|| format!("conv_{trimmed}"))
            })
            .unwrap_or_else(|| DEFAULT_WEBVIEW_SESSION_ID.to_owned())
    }

    fn execute_parsed_typed(&self, parsed: WebViewArgs) -> Result<WebViewInspectOutput, ToolError> {
        let action = parsed.action;
        let active_backend = self.resolve_backend(parsed.backend_mode);
        let active_backend_kind = active_backend.kind().as_str().to_owned();
        let session_id_owned = Self::resolve_effective_session_id(parsed.session_id.as_deref());
        let session_id = session_id_owned.as_str();

        match action {
            WebViewAction::RegisterJsHook => {
                let payload = self.execute_register_js_hook(session_id, &parsed)?;
                return Ok(WebViewInspectOutput {
                    payload,
                    backend_kind: None,
                    loaded_url: None,
                });
            }
            WebViewAction::CallHostApi => {
                let payload = self.execute_call_host_api(session_id, &parsed)?;
                return Ok(WebViewInspectOutput {
                    payload,
                    backend_kind: None,
                    loaded_url: None,
                });
            }
            WebViewAction::Serve => {
                let payload = self.execute_serve(session_id, &parsed, &active_backend)?;
                return Ok(WebViewInspectOutput {
                    payload,
                    backend_kind: Some(active_backend_kind),
                    loaded_url: None,
                });
            }
            WebViewAction::StopServer => {
                let payload = self.execute_stop_server(session_id);
                return Ok(WebViewInspectOutput {
                    payload,
                    backend_kind: None,
                    loaded_url: None,
                });
            }
            WebViewAction::ListTabs => {
                let payload = self.execute_list_tabs(session_id, &active_backend);
                return Ok(WebViewInspectOutput {
                    payload,
                    backend_kind: Some(active_backend_kind),
                    loaded_url: None,
                });
            }
            WebViewAction::SwitchTab => {
                let payload = self.execute_switch_tab(session_id, &parsed, &active_backend)?;
                return Ok(WebViewInspectOutput {
                    payload,
                    backend_kind: Some(active_backend_kind),
                    loaded_url: None,
                });
            }
            _ => {}
        }

        if let Some(tab_override) = parsed
            .tab_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            self.registry.update_session(session_id, |sess| {
                let _existed = sess.switch_to_tab(tab_override);
            });
        }

        if let Some(html_payload) = parsed.html.as_deref() {
            let entry_rel = parsed
                .url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            if let Some(ref raw_url) = entry_rel {
                let is_external = self.validate_http_navigation_target(raw_url)?;
                tracing::trace!(is_external, url = %raw_url, "validated webview load_html base URL");
            }
            let (backend, ws_root, hooks, allow_custom) = (
                Arc::clone(&active_backend),
                self.workspace_root.clone(),
                self.js_hooks.clone(),
                self.sandbox_config.allow_custom_host_apis,
            );
            self.registry.update_session(session_id, |sess| {
                sess.js_hooks = Some(hooks);
                sess.allow_custom_host_apis = allow_custom;
                if let Err(err) =
                    backend.load_html(sess, html_payload, ws_root.as_deref(), entry_rel.as_deref())
                {
                    tracing::debug!(error = %err, "webview backend load_html returned error");
                }
                sess.sync_active_tab(entry_rel.as_deref());
            });
        } else if let Some(target_url) = parsed.url.as_deref()
            && !target_url.trim().is_empty()
        {
            let trimmed_url = target_url.trim();
            let is_external = self.validate_http_navigation_target(trimmed_url)?;
            tracing::trace!(is_external, url = %trimmed_url, "validated webview navigation target");
            let (backend, ws_root, policy, hooks, allow_custom) = (
                Arc::clone(&active_backend),
                self.workspace_root.clone(),
                self.security_policy.clone(),
                self.js_hooks.clone(),
                self.sandbox_config.allow_custom_host_apis,
            );
            let nav_res = self.registry.update_session(session_id, |sess| {
                sess.js_hooks = Some(hooks);
                sess.allow_custom_host_apis = allow_custom;
                let res = backend.navigate(sess, trimmed_url, ws_root.as_deref(), &policy);
                sess.sync_active_tab(Some(trimmed_url));
                res
            });
            if let Err(err) = nav_res {
                return Err(ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: err,
                });
            }
        }

        let loaded_in_this_call =
            parsed.html.is_some() || parsed.url.as_deref().is_some_and(|u| !u.trim().is_empty());
        let WebViewArgs {
            selector,
            text,
            value,
            script,
            key,
            x,
            y,
            delta_x,
            delta_y,
            limit,
            html,
            log_level,
            ..
        } = parsed;

        self.refresh_native_snapshot_if_needed(
            session_id,
            action,
            loaded_in_this_call,
            &active_backend,
        );

        let session = self.registry.get_or_create(session_id);
        let selector_ref = selector.as_deref();
        let text_or_val = text.as_deref().or(value.as_deref());
        let val_or_text = value.as_deref().or(text.as_deref());
        let script_ref = script.as_deref().or(text.as_deref());
        let key_arg = key.as_deref().or(text.as_deref());
        let (dx, dy) = (delta_x.or(x).unwrap_or(0.0), delta_y.or(y).unwrap_or(0.0));
        let max_logs = match limit {
            Some(v) => usize::try_from(v).unwrap_or(DEFAULT_MAX_LOGS_LIMIT),
            None => DEFAULT_MAX_LOGS_LIMIT,
        };
        let html_arg = html.as_deref();

        let payload = match action {
            WebViewAction::GetDomState
            | WebViewAction::Snapshot
            | WebViewAction::WriteHtml
            | WebViewAction::LoadHtml
            | WebViewAction::Navigate
            | WebViewAction::Serve
            | WebViewAction::StopServer
            | WebViewAction::ListTabs
            | WebViewAction::SwitchTab
            | WebViewAction::RegisterJsHook
            | WebViewAction::CallHostApi => Ok(Self::execute_get_dom_state(&session, html_arg)),
            WebViewAction::Screenshot => {
                Ok(self.execute_screenshot(session_id, html_arg, &active_backend))
            }
            WebViewAction::GetConsoleLogs => Ok(Self::execute_get_console_logs(
                &session, log_level, max_logs,
            )),
            WebViewAction::GetRuntimeErrors => Ok(Self::execute_get_runtime_errors(&session)),
            WebViewAction::Click => {
                Ok(self.execute_click(session_id, selector_ref, x, y, &active_backend))
            }
            WebViewAction::Input | WebViewAction::TypeText => {
                self.execute_input(session_id, selector_ref, text_or_val, &active_backend)
            }
            WebViewAction::Select => {
                self.execute_select(session_id, selector_ref, val_or_text, &active_backend)
            }
            WebViewAction::Scroll => {
                Ok(self.execute_scroll(session_id, selector_ref, dx, dy, &active_backend))
            }
            WebViewAction::PressKey => {
                self.execute_press_key(session_id, key_arg, selector_ref, &active_backend)
            }
            WebViewAction::Hover => self.execute_hover(session_id, selector_ref, &active_backend),
            WebViewAction::Evaluate => {
                self.execute_evaluate(session_id, script_ref, &active_backend)
            }
        }?;
        Ok(WebViewInspectOutput {
            payload,
            backend_kind: Some(active_backend_kind),
            loaded_url: None,
        })
    }
}

/// Supported console log severity filters for `webview_inspect`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum WebViewLogLevel {
    /// Return all console logs regardless of severity.
    All,
    /// Return standard debug/log messages.
    Log,
    /// Return info messages.
    Info,
    /// Return warning messages.
    Warn,
    /// Return error messages.
    Error,
}

impl WebViewLogLevel {
    /// Returns the canonical lowercase string slice for this log level filter.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Log => "log",
            Self::Info => "info",
            Self::Warn => "warn",
            Self::Error => "error",
        }
    }
}

/// Inspection action accepted by the `webview_inspect` tool.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum WebViewAction {
    /// Return the rendered DOM snapshot for the session.
    GetDomState,
    /// Backwards-compatible alias of [`Self::GetDomState`].
    Snapshot,
    /// Mount and render an HTML/CSS/JavaScript document into the `WebView` session.
    WriteHtml,
    /// Alias of [`Self::WriteHtml`] for loading an HTML document into the `WebView` session.
    LoadHtml,
    /// Navigate to a live HTTP/loopback URL (`http://127.0.0.1:<port>/...`), mount its HTML/JS into the session, and return the DOM snapshot.
    #[serde(alias = "open_url")]
    Navigate,
    /// Return captured console log records, filtered by `log_level`.
    GetConsoleLogs,
    /// Return captured runtime exceptions.
    GetRuntimeErrors,
    /// Dispatch a synthetic click at a selector (including `"@eN"` aria-ref) or viewport coordinate.
    Click,
    /// Type text into the element matched by a selector (including `"@eN"` aria-ref).
    Input,
    /// Alias of [`Self::Input`] for typing text into an element.
    TypeText,
    /// Select an `<option>` in a `<select>` element by `value` or label and dispatch `input`/`change` (`Track L138.D.1`).
    Select,
    /// Scroll the window or target scrollable container by `delta_x`/`delta_y` (`Track L138.D.1`).
    Scroll,
    /// Dispatch `keydown`/`keyup` for keys like `"Enter"`, `"Escape"`, `"Tab"`, `"ArrowDown"` (`Track L138.D.1`).
    PressKey,
    /// Dispatch `mouseenter`/`mouseover` on the target element and record hover state (`Track L138.D.1`).
    Hover,
    /// Enumerate open tabs/pages in the `WebViewSession` and attached CDP browser (`Track L138.D.1`).
    ListTabs,
    /// Switch the active tab/page in the `WebViewSession` and attached CDP browser (`Track L138.D.1`).
    SwitchTab,
    /// Capture a rendered visual screenshot (`screenshot_data_url`, `screenshot_svg`, `multimodal_media`) and DOM state snapshot.
    Screenshot,
    /// Evaluate JavaScript against the session and return the evaluated result and updated telemetry counts.
    Evaluate,
    /// Register a platform-independent custom JavaScript host API hook (`window.flmHost.invoke`) (`L136.B.1`).
    RegisterJsHook,
    /// Invoke a registered custom JavaScript host API hook directly (`L136.B.1`).
    CallHostApi,
    /// Start a live local HTTP server (`axum` + `web_modules::Dev` on Desktop & Android) serving the workspace with on-the-fly TypeScript/SCSS compilation and live-reload.
    #[serde(alias = "start_server")]
    Serve,
    /// Stop the running workspace HTTP server for this session.
    StopServer,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
/// Arguments for webview inspection
pub struct WebViewArgs {
    /// Inspection action to execute (required).
    pub action: WebViewAction,
    /// Target `WebView` session or project identifier.
    #[serde(default)]
    pub session_id: Option<String>,
    /// Optional TCP port for `serve` action (`0` or omitted for an OS-assigned available port).
    #[serde(default)]
    pub port: Option<u16>,
    /// Optional HTTP/HTTPS or loopback URL (`http://127.0.0.1:<port>/...`) to fetch and load into the `WebView` session.
    #[serde(default, alias = "target", alias = "path", alias = "file")]
    pub url: Option<String>,
    /// CSS selector or `"@eN"` / `"eN"` accessibility ref for targeted element inspection, click, input, select, or hover.
    #[serde(default)]
    pub selector: Option<String>,
    /// Text value to type for `input` action, option label/value for `select`, or script fallback for `evaluate`.
    #[serde(default)]
    pub text: Option<String>,
    /// Option value for `select` action (or input text alias) (`Track L138.D.1`).
    #[serde(default)]
    pub value: Option<String>,
    /// Keyboard key name for `press_key` action (e.g. `"Enter"`, `"Escape"`, `"Tab"`, `"ArrowDown"`) (`Track L138.D.1`).
    #[serde(default)]
    pub key: Option<String>,
    /// Horizontal scroll delta in pixels for `scroll` action (`Track L138.D.1`).
    #[serde(default)]
    pub delta_x: Option<f64>,
    /// Vertical scroll delta in pixels for `scroll` action (`Track L138.D.1`).
    #[serde(default)]
    pub delta_y: Option<f64>,
    /// Target tab identifier for `switch_tab` or tab-scoped navigation (`Track L138.D.1`).
    #[serde(default)]
    pub tab_id: Option<String>,
    /// JavaScript code snippet to execute for `evaluate` action.
    #[serde(default)]
    pub script: Option<String>,
    /// Optional X viewport coordinate for synthetic click or scroll fallback.
    #[serde(default)]
    pub x: Option<f64>,
    /// Optional Y viewport coordinate for synthetic click or scroll fallback.
    #[serde(default)]
    pub y: Option<f64>,
    /// Log level filter for `get_console_logs`.
    #[serde(default)]
    pub log_level: Option<WebViewLogLevel>,
    /// Maximum number of console log records to return.
    #[serde(default)]
    pub limit: Option<u64>,
    /// Optional HTML/CSS/JS payload to mount and inspect in the session.
    #[serde(default)]
    pub html: Option<String>,
    /// Optional backend preference override for this invocation (`auto`, `playwright_headless`,
    /// `native_platform_webview`, `web_iframe_srcdoc`, `embedded_dom_engine`) (`L136.A.1`).
    #[serde(default)]
    pub backend_mode: Option<crate::tools::webview_backend::WebSandboxBackendPreference>,
    /// Optional custom host API name for `register_js_hook` or `call_host_api` (`L136.B.1`).
    #[serde(default)]
    pub api_name: Option<String>,
    /// Optional JSON arguments for `call_host_api` or response template for `register_js_hook` (`L136.B.1`).
    #[serde(default)]
    pub api_args: Option<serde_json::Value>,
    /// Optional JavaScript wrapper snippet injected into sandboxed pages for `register_js_hook` (`L136.B.1`).
    #[serde(default)]
    pub js_wrapper_script: Option<String>,
}

crate::impl_rust_tool_for!(
    WebViewInspectTool,
    crate::names::TOOL_NAME_WEBVIEW_INSPECT,
    WebViewArgs,
    crate::prompts::render_tool_webview_inspect_description()
);
