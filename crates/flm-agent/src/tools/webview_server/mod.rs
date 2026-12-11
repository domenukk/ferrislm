//! Ephemeral loopback HTTP server (`LocalWorkspaceWebServer`) and HTTP request handling
//! for local workspace multi-page webview testing and custom JS hook RPC (`POST /__flm_rpc`).
//!
//! Normative Reference: `docs/design/web_sandbox_and_browser.md` §3, §7.2.

#[cfg(any(target_arch = "wasm32", target_os = "ios"))]
use core::time::Duration;
use std::{
    io::{Read as _, Write as _},
    net::TcpListener,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
};

use crate::tools::{
    webview_backend::{
        inject_custom_js_bootstrap, inject_observer_shim, resolve_contained_workspace_path,
    },
    webview_js_hooks::WebSandboxJsHookRegistry,
};

/// Common MIME types served by [`LocalWorkspaceWebServer`].
pub(crate) const MIME_CSS: &str = "text/css; charset=utf-8";
pub(crate) const MIME_JS: &str = "application/javascript; charset=utf-8";
pub(crate) const MIME_JSON: &str = "application/json; charset=utf-8";
pub(crate) const MIME_HTML: &str = "text/html; charset=utf-8";
pub(crate) const MIME_TXT: &str = "text/plain; charset=utf-8";
pub(crate) const MIME_SVG: &str = "image/svg+xml";
pub(crate) const MIME_PNG: &str = "image/png";
pub(crate) const MIME_JPEG: &str = "image/jpeg";
pub(crate) const MIME_GIF: &str = "image/gif";
pub(crate) const MIME_WEBP: &str = "image/webp";
pub(crate) const MIME_ICO: &str = "image/x-icon";
pub(crate) const MIME_WASM: &str = "application/wasm";
pub(crate) const MIME_WOFF2: &str = "font/woff2";
pub(crate) const MIME_WOFF: &str = "font/woff";
pub(crate) const MIME_TTF: &str = "font/ttf";
pub(crate) const MIME_OCTET_STREAM: &str = "application/octet-stream";

/// Optional request header explicitly forcing observer-shim injection (`"1"`/`"true"`) or
/// skipping it (`"0"`/`"false"`).
pub(crate) const HEADER_X_FLM_OBSERVER_SHIM: &str = "x-flm-observer-shim";
/// Standard Fetch Metadata destination header sent by real browsers and OS `WebViews`.
pub(crate) const HEADER_SEC_FETCH_DEST: &str = "sec-fetch-dest";
/// Standard HTTP `User-Agent` header name.
pub(crate) const HEADER_USER_AGENT: &str = "user-agent";

/// Lowercase `User-Agent` substrings identifying raw non-browser HTTP clients (`http_fetch`,
/// `web_fetch`, `curl`, Python `urllib`/`requests`, etc.) that should receive clean HTML without
/// the `~4.8 KB` `<script id="flm-observer-shim">` or custom JS hook bootstrap.
const RAW_HTTP_CLIENT_USER_AGENT_MARKERS: &[&str] = &[
    "ferrislm-agent/",
    "curl/",
    "wget/",
    "python-urllib/",
    "python-requests/",
    "python-httpx/",
    "httpie/",
    "go-http-client/",
    "reqwest/",
    "node-fetch/",
    "undici",
    "axios/",
    "libwww-perl",
];

/// Decides whether an HTML response served by [`LocalWorkspaceWebServer`] should have
/// `<script id="flm-observer-shim">` and custom host-API bootstrap scripts injected.
///
/// Raw programmatic HTTP clients (such as `http_fetch`/`web_fetch` sending `ferrislm-agent/*`
/// or `curl`/`python-urllib` without `Sec-Fetch-Dest: document`) receive the clean HTML page
/// (~200 B instead of ~5 KB), while real browsers, OS `WebViews` (`WKWebView` / `android.webkit.WebView`),
/// Playwright, and explicit `X-Flm-Observer-Shim: 1` callers receive the observer shim.
#[must_use]
pub fn should_inject_observer_shim(
    user_agent: Option<&str>,
    sec_fetch_dest: Option<&str>,
    explicit_shim_header: Option<&str>,
) -> bool {
    if let Some(raw_flag) = explicit_shim_header.map(str::trim) {
        if raw_flag.eq_ignore_ascii_case("1") || raw_flag.eq_ignore_ascii_case("true") {
            return true;
        }
        if raw_flag.eq_ignore_ascii_case("0") || raw_flag.eq_ignore_ascii_case("false") {
            return false;
        }
    }
    if let Some(dest) = sec_fetch_dest.map(str::trim)
        && (dest.eq_ignore_ascii_case("document") || dest.eq_ignore_ascii_case("iframe"))
    {
        return true;
    }
    if let Some(ua) = user_agent.map(str::trim) {
        let lower = ua.to_ascii_lowercase();
        if RAW_HTTP_CLIENT_USER_AGENT_MARKERS
            .iter()
            .any(|marker| lower.contains(marker))
        {
            return false;
        }
    }
    true
}

fn parse_header_value<'a>(headers: &'a str, target_name: &str) -> Option<&'a str> {
    for line in headers.lines().skip(1) {
        if let Some((name, val)) = line.split_once(':')
            && name.trim().eq_ignore_ascii_case(target_name)
        {
            return Some(val.trim());
        }
    }
    None
}

/// Handles a single HTTP connection on [`LocalWorkspaceWebServer`].
///
/// Supports both `POST /__flm_rpc` (dispatching `window.flmHost.invoke` requests to
/// [`WebSandboxJsHookRegistry`]) and workspace asset serving (`GET /...`).
pub fn handle_workspace_http_connection(
    stream: &mut std::net::TcpStream,
    root: &Path,
    js_hooks: &WebSandboxJsHookRegistry,
    allow_custom_host_apis: bool,
) {
    handle_workspace_http_connection_with_handler(
        stream,
        root,
        js_hooks,
        allow_custom_host_apis,
        None,
    );
}

/// Handles a single HTTP connection with an optional [`DynamicHttpHandler`].
///
/// Dispatches dynamic routes (`GET`/`POST`/`PUT`/`DELETE`/`PATCH`) before falling through to
/// static workspace asset serving.
pub fn handle_workspace_http_connection_with_handler(
    stream: &mut std::net::TcpStream,
    root: &Path,
    js_hooks: &WebSandboxJsHookRegistry,
    allow_custom_host_apis: bool,
    dynamic_handler: Option<&dyn DynamicHttpHandler>,
) {
    const MAX_STATIC_RPC_READ_BYTES: usize = 65_536;
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0_u8; 4096];
    while find_header_end(&buf).is_none() && buf.len() < MAX_STATIC_RPC_READ_BYTES {
        let remaining = MAX_STATIC_RPC_READ_BYTES
            .saturating_sub(buf.len())
            .min(chunk.len());
        let Some(read_slice) = chunk.get_mut(..remaining) else {
            break;
        };
        match stream.read(read_slice) {
            Ok(0) => break,
            Ok(n) => {
                if let Some(received) = read_slice.get(..n) {
                    buf.extend_from_slice(received);
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) => {
                tracing::trace!(error = %err, "stream.read in loopback webview header loop failed");
                if buf.is_empty() {
                    return;
                }
                break;
            }
        }
    }
    if buf.is_empty() {
        return;
    }

    let max_read_cap = if dynamic_handler.is_some() {
        MAX_DYNAMIC_HTTP_BODY_BYTES.saturating_add(MAX_STATIC_RPC_READ_BYTES)
    } else {
        MAX_STATIC_RPC_READ_BYTES
    };
    // Ensure complete headers and Content-Length body are read for POST/PUT/PATCH/DELETE requests
    if let Some(header_end) = find_header_end(&buf) {
        let header_bytes = buf.get(..header_end).unwrap_or(&[]);
        let header_str = String::from_utf8_lossy(header_bytes);
        let content_len = parse_content_length(&header_str);
        let total_expected = header_end.saturating_add(4).saturating_add(content_len);
        while buf.len() < total_expected && buf.len() < max_read_cap {
            let remaining = max_read_cap.saturating_sub(buf.len()).min(chunk.len());
            let Some(read_slice) = chunk.get_mut(..remaining) else {
                break;
            };
            match stream.read(read_slice) {
                Ok(0) => break,
                Ok(n) => {
                    if let Some(slice) = read_slice.get(..n) {
                        buf.extend_from_slice(slice);
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
                Err(err) => {
                    tracing::debug!(error = %err, "read error reading POST body in loopback webview");
                    break;
                }
            }
        }
    }

    let req = String::from_utf8_lossy(&buf);
    let mut first_line_parts = req.lines().next().unwrap_or("").split_whitespace();
    let method = first_line_parts.next().unwrap_or("GET");
    let req_path = first_line_parts.next().unwrap_or("/index.html");

    if method.eq_ignore_ascii_case("POST") && req_path.starts_with("/__flm_rpc") {
        let header_end = find_header_end(&buf).unwrap_or(buf.len());
        let raw_header_bytes = buf.get(..header_end).unwrap_or(&buf);
        let headers_ascii_ok = std::str::from_utf8(raw_header_bytes).is_ok_and(str::is_ascii);
        let headers_section = req
            .split_once("\r\n\r\n")
            .map_or_else(|| req.as_ref(), |(h, _b)| h);
        let (code, resp_json) = if headers_ascii_ok
            && verify_raw_http_rpc_csrf_and_host(headers_section, js_hooks.csrf_token())
        {
            let body_str = req.split_once("\r\n\r\n").map_or("", |(_h, b)| b.trim());
            eval_flm_rpc_json(body_str, js_hooks, allow_custom_host_apis)
        } else {
            (
                403_u16,
                eval_flm_rpc_forbidden_json(
                    "cross-origin, missing CSRF token, or invalid Host/Content-Type request to /__flm_rpc blocked",
                ),
            )
        };
        let status_line = match code {
            200 => "HTTP/1.1 200 OK",
            403 => "HTTP/1.1 403 Forbidden",
            _ => "HTTP/1.1 400 Bad Request",
        };
        let body_bytes = resp_json.to_string().into_bytes();
        let header = format!(
            "{status_line}\r\nContent-Type: {MIME_JSON}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
            body_bytes.len()
        );
        if let Err(err) = stream
            .write_all(header.as_bytes())
            .and_then(|()| stream.write_all(&body_bytes))
        {
            tracing::debug!(error = %err, "failed writing /__flm_rpc response");
        }
        return;
    }

    if let Some(handler) = dynamic_handler {
        let (headers_section, raw_body) = match find_header_end(&buf) {
            Some(h_end) => {
                let h_str = String::from_utf8_lossy(buf.get(..h_end).unwrap_or(&[]));
                let c_len = parse_content_length(&h_str);
                let b_start = h_end.saturating_add(4);
                let b_end = b_start.saturating_add(c_len).min(buf.len());
                let body_slice = buf.get(b_start..b_end).unwrap_or(&[]);
                (h_str, body_slice)
            }
            None => (req.clone(), &[][..]),
        };
        let raw_dyn_req = dynamic_handler::RawTcpDynamicRequest {
            method,
            req_path,
            headers_section: &headers_section,
            body: raw_body,
        };
        if dynamic_handler::try_handle_raw_tcp_dynamic_request(
            stream,
            handler,
            &raw_dyn_req,
            Some(root),
            js_hooks,
        ) {
            return;
        }
    }

    let rel_owned =
        match crate::tools::webview_server_security::percent_decode_and_sanitize_req_path(req_path)
        {
            Ok(decoded) => decoded,
            Err(reason) => {
                let msg = format!("403 Forbidden: {reason}");
                let header = format!(
                    "HTTP/1.1 403 Forbidden\r\nContent-Type: {MIME_TXT}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    msg.len()
                );
                if let Err(err) = stream
                    .write_all(header.as_bytes())
                    .and_then(|()| stream.write_all(msg.as_bytes()))
                {
                    tracing::debug!(error = %err, "failed writing 403 response to loopback webview stream");
                }
                return;
            }
        };
    let rel = rel_owned.as_str();
    if is_forbidden_webview_asset_path(root, rel) {
        let msg = "403 Forbidden";
        let header = format!(
            "HTTP/1.1 403 Forbidden\r\nContent-Type: {MIME_TXT}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            msg.len()
        );
        if let Err(err) = stream
            .write_all(header.as_bytes())
            .and_then(|()| stream.write_all(msg.as_bytes()))
        {
            tracing::debug!(error = %err, "failed writing 403 forbidden asset response");
        }
        return;
    }

    let headers_section = req
        .split_once("\r\n\r\n")
        .map_or_else(|| req.as_ref(), |(h, _b)| h);
    let inject_shim = should_inject_observer_shim(
        parse_header_value(headers_section, HEADER_USER_AGENT),
        parse_header_value(headers_section, HEADER_SEC_FETCH_DEST),
        parse_header_value(headers_section, HEADER_X_FLM_OBSERVER_SHIM),
    );

    match resolve_and_compile_workspace_http_asset(root, rel, js_hooks, inject_shim) {
        Ok((content_type, body)) => {
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
                body.len()
            );
            if let Err(err) = stream
                .write_all(header.as_bytes())
                .and_then(|()| stream.write_all(&body))
            {
                tracing::debug!(error = %err, "failed writing 200 response to loopback webview stream");
            }
        }
        Err(err) => {
            let msg = format!("404 Not Found: {err}");
            let header = format!(
                "HTTP/1.1 404 Not Found\r\nContent-Type: {MIME_TXT}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                msg.len()
            );
            if let Err(write_err) = stream
                .write_all(header.as_bytes())
                .and_then(|()| stream.write_all(msg.as_bytes()))
            {
                tracing::debug!(error = %write_err, "failed writing 404 response to loopback webview stream");
            }
        }
    }
}

/// Transpiles a TypeScript (`.ts`, `.tsx`, `.mts`) source string to browser ES-module JavaScript
/// using `web_modules::typescript` (`oxc`), rewriting relative `.ts` import extensions to `.js`.
///
/// # Errors
///
/// Returns an error description if TypeScript parsing, semantic analysis, or transformation fails.
pub fn transpile_typescript_source(source: &str, filename_hint: &Path) -> Result<String, String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut opts = web_modules::typescript::TranspileOptions::default();
        opts.rewrite_import_extensions = true;
        web_modules::typescript::compile_str_with(source, filename_hint, &opts)
            .map_err(|e| e.to_string())
    }
    #[cfg(target_arch = "wasm32")]
    {
        let allocator = oxc_allocator::Allocator::default();
        let source_type = oxc_span::SourceType::from_path(filename_hint).map_err(|e| {
            format!(
                "Unsupported TypeScript source path {}: {e}",
                filename_hint.display()
            )
        })?;
        let parsed = oxc_parser::Parser::new(&allocator, source, source_type).parse();
        if !parsed.diagnostics.is_empty() {
            let msg = parsed
                .diagnostics
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; ");
            return Err(format!(
                "TypeScript parse error in {}: {msg}",
                filename_hint.display()
            ));
        }
        let mut program = parsed.program;
        let semantic = oxc_semantic::SemanticBuilder::new()
            .with_enum_eval(true)
            .build(&program);
        if !semantic.diagnostics.is_empty() {
            let msg = semantic
                .diagnostics
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; ");
            return Err(format!(
                "TypeScript semantic error in {}: {msg}",
                filename_hint.display()
            ));
        }
        let scoping = semantic.semantic.into_scoping();
        let mut oxc_options = oxc_transformer::TransformOptions::default();
        oxc_options.decorator.legacy = true;
        oxc_options
            .typescript
            .remove_class_fields_without_initializer = true;
        oxc_options.assumptions.set_public_class_fields = true;
        oxc_options.typescript.rewrite_import_extensions =
            Some(oxc_transformer::RewriteExtensionsMode::Rewrite);
        let transformed =
            oxc_transformer::Transformer::new(&allocator, filename_hint, &oxc_options)
                .build_with_scoping(scoping, &mut program);
        if !transformed.diagnostics.is_empty() {
            let msg = transformed
                .diagnostics
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; ");
            return Err(format!(
                "TypeScript transform error in {}: {msg}",
                filename_hint.display()
            ));
        }
        Ok(oxc_codegen::Codegen::new().build(&program).code)
    }
}

/// Compiles an SCSS stylesheet string to compressed CSS using `web_modules::scss` (`grass`),
/// confining `@use`/`@import` probes to `load_paths`.
///
/// # Errors
///
/// Returns an error description if SCSS compilation fails or an import escapes `load_paths`.
pub fn compile_scss_source(source: &str, load_paths: &[&Path]) -> Result<String, String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        web_modules::scss::compile_str(source, load_paths).map_err(|e| e.to_string())
    }
    #[cfg(target_arch = "wasm32")]
    {
        let mut opts = grass::Options::default().style(grass::OutputStyle::Compressed);
        for path in load_paths {
            opts = opts.load_path(path);
        }
        grass::from_string(source.to_owned(), &opts).map_err(|e| format!("scss: {e}"))
    }
}

const MAX_WEBVIEW_SOURCE_BYTES: u64 = 8 * 1024 * 1024;

fn read_webview_text_bounded(path: &Path) -> Result<String, String> {
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    if meta.len() > MAX_WEBVIEW_SOURCE_BYTES {
        return Err(format!(
            "workspace asset '{}' ({} bytes) exceeds maximum allowed size ({MAX_WEBVIEW_SOURCE_BYTES} bytes)",
            path.display(),
            meta.len()
        ));
    }
    std::fs::read_to_string(path).map_err(|e| e.to_string())
}

/// Compiles a `.scss` file on disk to compressed CSS using `web_modules::scss::compile_file`,
/// sandboxing `@use`/`@import` probes to `workspace_root` and the file's directory.
///
/// # Errors
///
/// Returns an error description if SCSS compilation fails, exceeds size limits, or an import escapes the sandbox.
pub fn compile_scss_file_sandboxed(path: &Path, workspace_root: &Path) -> Result<String, String> {
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    if meta.len() > MAX_WEBVIEW_SOURCE_BYTES {
        return Err(format!(
            "SCSS file '{}' ({} bytes) exceeds maximum allowed size ({MAX_WEBVIEW_SOURCE_BYTES} bytes)",
            path.display(),
            meta.len()
        ));
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        web_modules::scss::compile_file(path, &[workspace_root]).map_err(|e| e.to_string())
    }
    #[cfg(target_arch = "wasm32")]
    {
        let raw = read_webview_text_bounded(path)?;
        compile_scss_source(&raw, &[workspace_root])
    }
}

fn strip_markdown_html_fence(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(after_open) = trimmed.strip_prefix("```") {
        let body = after_open
            .find('\n')
            .map_or(after_open, |nl| &after_open[nl + 1..]);
        return body.trim_end().strip_suffix("```").unwrap_or(body).trim();
    }
    raw
}

/// Transpiles inline `<script lang="ts">` / `<script type="text/typescript">` and
/// `<style lang="scss">` / `<style type="text/scss">` blocks inside `html` using `web_modules`.
#[must_use]
pub fn transpile_inline_ts_and_scss_in_html(html: &str, workspace_root: Option<&Path>) -> String {
    let clean_html = strip_markdown_html_fence(html);
    let after_scss = transform_inline_blocks(
        clean_html,
        "style",
        |header_lower| {
            header_lower.contains("lang=\"scss\"")
                || header_lower.contains("lang='scss'")
                || header_lower.contains("type=\"text/scss\"")
                || header_lower.contains("type='text/scss'")
        },
        |_header_orig, body| {
            let paths: Vec<&Path> = workspace_root.into_iter().collect();
            let compiled = compile_scss_source(body, &paths).unwrap_or_else(|err| {
                tracing::warn!(error = %err, "inline SCSS compilation failed; keeping raw style");
                body.to_owned()
            });
            format!("<style>{compiled}</style>")
        },
    );
    transform_inline_blocks(
        &after_scss,
        "script",
        |header_lower| {
            header_lower.contains("lang=\"ts\"")
                || header_lower.contains("lang='ts'")
                || header_lower.contains("type=\"text/typescript\"")
                || header_lower.contains("type='text/typescript'")
                || header_lower.contains("type=\"application/typescript\"")
                || header_lower.contains("type='application/typescript'")
        },
        |header_orig, body| {
            let compiled = transpile_typescript_source(body, Path::new("inline.ts"))
                .unwrap_or_else(|err| {
                    tracing::warn!(error = %err, "inline TypeScript compilation failed; keeping raw script");
                    body.to_owned()
                });
            let is_module = header_orig.to_ascii_lowercase().contains("module")
                || compiled.contains("import ")
                || compiled.contains("export ");
            if is_module {
                format!("<script type=\"module\">\n{compiled}</script>")
            } else {
                format!("<script>\n{compiled}</script>")
            }
        },
    )
}

fn transform_inline_blocks<P, F>(html: &str, tag_name: &str, predicate: P, replacer: F) -> String
where
    P: Fn(&str) -> bool,
    F: Fn(&str, &str) -> String,
{
    let lower = html.to_ascii_lowercase();
    let open_pat = format!("<{tag_name}");
    let close_pat = format!("</{tag_name}>");
    let mut out = String::with_capacity(html.len());
    let mut cursor = 0usize;

    while let Some(open_rel) = lower[cursor..].find(&open_pat) {
        let open_start = cursor + open_rel;
        let Some(gt_rel) = html[open_start..].find('>') else {
            break;
        };
        let open_end = open_start + gt_rel;
        let header_orig = &html[open_start..=open_end];
        let header_lower = &lower[open_start..=open_end];
        let body_start = open_end + 1;
        let (body_end, close_end) = if let Some(close_rel) = lower[body_start..].find(&close_pat) {
            let b_end = body_start + close_rel;
            (b_end, b_end + close_pat.len())
        } else {
            let tail = html[body_start..].trim_end();
            let trimmed_tail = tail
                .rfind("</")
                .filter(|&idx| !tail[idx..].contains('>'))
                .map_or(tail, |idx| &tail[..idx]);
            (body_start + trimmed_tail.len(), html.len())
        };

        out.push_str(&html[cursor..open_start]);
        if predicate(header_lower) {
            let body = &html[body_start..body_end];
            out.push_str(&replacer(header_orig, body));
        } else {
            out.push_str(&html[open_start..close_end]);
        }
        cursor = close_end;
    }
    out.push_str(&html[cursor..]);
    out
}

/// Resolves and loads a workspace script (`<script src="...">`), compiling `.ts` files via `web_modules`.
///
/// # Errors
///
/// Returns an error if the path escapes `root`, cannot be found, or fails TypeScript compilation.
pub fn resolve_and_load_workspace_script(
    root: &Path,
    base_rel_path: &str,
    src: &str,
) -> Result<String, String> {
    let target = resolve_contained_workspace_path(root, base_rel_path, src)?;
    let rel_str = target
        .strip_prefix(root)
        .map_err(|prefix_err| format!("script escaped workspace root: {prefix_err}"))?
        .to_str()
        .ok_or_else(|| "non-UTF-8 workspace script path".to_owned())?;
    if is_forbidden_webview_asset_path(root, rel_str)
        || is_forbidden_resolved_candidate(root, &target)
    {
        return Err("forbidden sensitive, protected, or symlinked workspace script".to_owned());
    }
    let ext = target
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if matches!(ext.as_str(), "ts" | "tsx" | "mts") && target.is_file() {
        let raw = read_webview_text_bounded(&target)?;
        return transpile_typescript_source(&raw, &target);
    }

    if target.is_file() {
        return read_webview_text_bounded(&target);
    }

    if matches!(ext.as_str(), "js" | "mjs") {
        for ts_ext in ["ts", "tsx", "mts"] {
            let candidate = target.with_extension(ts_ext);
            if candidate.is_file() {
                if is_forbidden_resolved_candidate(root, &candidate) {
                    return Err("forbidden or symlinked TypeScript workspace script".to_owned());
                }
                let raw = read_webview_text_bounded(&candidate)?;
                return transpile_typescript_source(&raw, &candidate);
            }
        }
    }

    Err(format!("workspace script not found: {}", target.display()))
}

pub(super) fn is_loopback_host_header(raw_host: &str) -> bool {
    let trimmed = raw_host.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        return false;
    }
    let host_only = if let Some(bracket_end) = trimmed.find(']') {
        trimmed.get(..=bracket_end).unwrap_or("")
    } else {
        trimmed.split(':').next().unwrap_or("")
    };
    matches!(host_only, "127.0.0.1" | "localhost" | "[::1]")
}

pub(super) fn is_allowed_loopback_origin(raw_origin: &str) -> bool {
    let trimmed = raw_origin.trim().to_ascii_lowercase();
    for prefix in ["http://127.0.0.1", "http://localhost", "http://[::1]"] {
        if let Some(rest) = trimmed.strip_prefix(prefix)
            && (rest.is_empty() || rest.starts_with(':'))
        {
            return true;
        }
    }
    false
}

fn verify_raw_http_rpc_csrf_and_host(headers_section: &str, expected_csrf: &str) -> bool {
    crate::tools::webview_server_security::verify_raw_http_rpc_headers(
        headers_section,
        expected_csrf,
        is_loopback_host_header,
        is_allowed_loopback_origin,
    )
}

pub(super) fn eval_flm_rpc_forbidden_json(message: &str) -> serde_json::Value {
    #[derive(serde::Serialize)]
    struct RpcForbiddenBody<'a> {
        ok: bool,
        error: &'a str,
    }
    match serde_json::to_value(RpcForbiddenBody {
        ok: false,
        error: message,
    }) {
        Ok(val) => val,
        Err(err) => {
            tracing::warn!(error = %err, "failed to serialize RpcForbiddenBody");
            serde_json::Value::String(message.to_owned())
        }
    }
}

use crate::tools::webview_server_security::{
    is_forbidden_resolved_candidate, is_forbidden_webview_asset_path,
};

pub(super) fn resolve_and_compile_workspace_http_asset(
    root: &Path,
    rel: &str,
    js_hooks: &WebSandboxJsHookRegistry,
    inject_shim: bool,
) -> Result<(&'static str, Vec<u8>), String> {
    if is_forbidden_webview_asset_path(root, rel) {
        return Err("forbidden sensitive or protected workspace file".to_owned());
    }
    let full_path = resolve_contained_workspace_path(root, "", rel)?;
    let ext = full_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if !full_path.is_file() {
        if matches!(ext.as_str(), "js" | "mjs") {
            for ts_ext in ["ts", "tsx", "mts"] {
                let ts_candidate = full_path.with_extension(ts_ext);
                if ts_candidate.is_file() {
                    if is_forbidden_resolved_candidate(root, &ts_candidate) {
                        return Err("forbidden or symlinked TypeScript asset".to_owned());
                    }
                    let raw_ts =
                        std::fs::read_to_string(&ts_candidate).map_err(|e| e.to_string())?;
                    let js = transpile_typescript_source(&raw_ts, &ts_candidate)?;
                    return Ok((MIME_JS, js.into_bytes()));
                }
            }
        } else if ext == "css" {
            let scss_candidate = full_path.with_extension("scss");
            if scss_candidate.is_file() {
                if is_forbidden_resolved_candidate(root, &scss_candidate) {
                    return Err("forbidden or symlinked SCSS asset".to_owned());
                }
                let css = compile_scss_file_sandboxed(&scss_candidate, root)?;
                return Ok((MIME_CSS, css.into_bytes()));
            }
        }
    }

    match ext.as_str() {
        "ts" | "tsx" | "mts" => {
            let raw_ts = std::fs::read_to_string(&full_path).map_err(|e| e.to_string())?;
            let js = transpile_typescript_source(&raw_ts, &full_path)?;
            Ok((MIME_JS, js.into_bytes()))
        }
        "scss" => {
            let css = compile_scss_file_sandboxed(&full_path, root)?;
            Ok((MIME_CSS, css.into_bytes()))
        }
        "html" | "htm" => {
            let bytes = std::fs::read(&full_path).map_err(|e| e.to_string())?;
            let raw = String::from_utf8_lossy(&bytes);
            let transpiled = transpile_inline_ts_and_scss_in_html(&raw, Some(root));
            let body = if inject_shim {
                let with_shim = inject_observer_shim(&transpiled);
                inject_custom_js_bootstrap(&with_shim, &js_hooks.render_bootstrap_js(), &[])
                    .into_bytes()
            } else {
                transpiled.into_bytes()
            };
            Ok((MIME_HTML, body))
        }
        _ => {
            let bytes = std::fs::read(&full_path).map_err(|e| e.to_string())?;
            let content_type = match ext.as_str() {
                "css" => MIME_CSS,
                "js" | "mjs" => MIME_JS,
                "json" => MIME_JSON,
                "svg" => MIME_SVG,
                "png" => MIME_PNG,
                "jpg" | "jpeg" => MIME_JPEG,
                "gif" => MIME_GIF,
                "webp" => MIME_WEBP,
                "ico" => MIME_ICO,
                "wasm" => MIME_WASM,
                "woff2" => MIME_WOFF2,
                "woff" => MIME_WOFF,
                "ttf" => MIME_TTF,
                "txt" => MIME_TXT,
                _ => MIME_OCTET_STREAM,
            };
            Ok((content_type, bytes))
        }
    }
}

pub(crate) fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

pub(crate) fn parse_content_length(headers: &str) -> usize {
    for line in headers.lines() {
        if let Some((name, val)) = line.split_once(':')
            && name.trim().eq_ignore_ascii_case("content-length")
            && let Ok(n) = val.trim().parse::<usize>()
        {
            return n;
        }
    }
    0
}

mod dynamic_handler;
mod rpc_router;
pub use dynamic_handler::{
    DynamicHttpHandler, DynamicHttpOutcome, DynamicHttpRequest, DynamicHttpResponse,
    MAX_DYNAMIC_HTTP_BODY_BYTES,
};
pub use rpc_router::*;
