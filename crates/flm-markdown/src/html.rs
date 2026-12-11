//! HTML renderer for [`MdDocument`] with `data-resource-kind` attributes on [`MdInline::ResourceLink`].
//!
//! Renders [`MdInline::ResourceLink`] nodes as interactive resource pills:
//! `<a class="flm-resource-pill" data-resource-kind="..." data-path="..." data-line="..." href="...">label</a>`.
//! All raw HTML blocks and inline HTML strings in the AST are HTML-escaped so arbitrary markup is
//! never interpreted as live DOM elements.

use crate::ast::{
    ColumnAlignment, ListKind, MdBlock, MdDocument, MdInline, ResourceLinkKind, TaskState,
};

const DEFAULT_RESOURCE_PILL_CLASS: &str = "flm-resource-pill";
const DEFAULT_RAW_HTML_CLASS: &str = "flm-raw-html";
const BLOCKED_URL_FALLBACK: &str = "#";
const SCHEME_DELIMITER_CHARS: &[char] = &[':', '/', '?', '#'];

/// Allowlisted external URI schemes permitted in untrusted Markdown `[label](url)` (`MdInline::Link`).
pub(crate) const SAFE_LINK_SCHEMES: &[&str] = &["http", "https", "mailto", "tel"];

/// Allowlisted URI schemes permitted exclusively on typed [`MdInline::ResourceLink`] pills and OSC-8 resource links.
pub(crate) const SAFE_RESOURCE_LINK_SCHEMES: &[&str] = &[
    "http",
    "https",
    "mailto",
    "tel",
    "file",
    "tool",
    "terminal",
    "python",
    "artifact",
    "symbol",
    "trajectory",
    "conversation",
];

/// Allowlisted network URI schemes permitted on `<img src="...">` alongside relative paths and raster `data:image/*`.
const SAFE_IMAGE_SCHEMES: &[&str] = &["http", "https"];

/// Allowlisted non-executable raster `data:image/*` prefixes permitted on `<img src="...">` only.
const SAFE_RASTER_DATA_IMAGE_PREFIXES: &[&str] = &[
    "data:image/png;",
    "data:image/jpeg;",
    "data:image/jpg;",
    "data:image/gif;",
    "data:image/webp;",
    "data:image/bmp;",
];

fn matches_scheme_allowlist(url: &str, allowed_schemes: &[&str]) -> bool {
    let trimmed = url.trim();
    if trimmed.is_empty()
        || trimmed.starts_with("//")
        || trimmed.contains('\\')
        || trimmed.chars().any(char::is_control)
    {
        return false;
    }
    match trimmed.find(SCHEME_DELIMITER_CHARS) {
        Some(idx) if trimmed.as_bytes().get(idx) == Some(&b':') => {
            let scheme = trimmed.get(..idx).unwrap_or("");
            allowed_schemes
                .iter()
                .any(|allowed| scheme.eq_ignore_ascii_case(allowed))
        }
        _ => true,
    }
}

pub(crate) fn is_safe_link_url(url: &str) -> bool {
    matches_scheme_allowlist(url, SAFE_LINK_SCHEMES)
}

pub(crate) fn is_safe_resource_link_url(url: &str) -> bool {
    matches_scheme_allowlist(url, SAFE_RESOURCE_LINK_SCHEMES)
}

fn is_safe_image_url(url: &str) -> bool {
    let trimmed = url.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_control) {
        return false;
    }
    if matches_scheme_allowlist(trimmed, SAFE_IMAGE_SCHEMES) {
        return true;
    }
    let lower_prefix: String = trimmed
        .chars()
        .take(24)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    SAFE_RASTER_DATA_IMAGE_PREFIXES
        .iter()
        .any(|prefix| lower_prefix.starts_with(prefix))
}

fn sanitize_link_url(url: &str) -> &str {
    let trimmed = url.trim();
    if is_safe_link_url(trimmed) {
        trimmed
    } else {
        BLOCKED_URL_FALLBACK
    }
}

fn sanitize_resource_link_url(url: &str) -> &str {
    let trimmed = url.trim();
    if is_safe_resource_link_url(trimmed) {
        trimmed
    } else {
        BLOCKED_URL_FALLBACK
    }
}

fn sanitize_image_url(url: &str) -> &str {
    let trimmed = url.trim();
    if is_safe_image_url(trimmed) {
        trimmed
    } else {
        BLOCKED_URL_FALLBACK
    }
}

/// Customizable CSS classes and rendering options for [`render_html_with_options`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HtmlRenderOptions {
    /// CSS class applied to `<a class="...">` resource link pills.
    pub resource_pill_class: String,
    /// CSS class applied to `<pre class="...">` raw HTML blocks.
    pub raw_html_class: String,
}

impl Default for HtmlRenderOptions {
    fn default() -> Self {
        Self {
            resource_pill_class: DEFAULT_RESOURCE_PILL_CLASS.to_owned(),
            raw_html_class: DEFAULT_RAW_HTML_CLASS.to_owned(),
        }
    }
}

impl HtmlRenderOptions {
    /// Creates default HTML rendering options.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Overrides the CSS class applied to resource link pills.
    #[must_use]
    pub fn with_resource_pill_class(mut self, class_name: impl Into<String>) -> Self {
        self.resource_pill_class = class_name.into();
        self
    }

    /// Overrides the CSS class applied to escaped raw HTML blocks.
    #[must_use]
    pub fn with_raw_html_class(mut self, class_name: impl Into<String>) -> Self {
        self.raw_html_class = class_name.into();
        self
    }
}

/// Renders an entire [`MdDocument`] into an HTML fragment string using default [`HtmlRenderOptions`].
#[must_use]
pub fn render_html(doc: &MdDocument) -> String {
    render_blocks_html(&doc.blocks)
}

/// Renders an entire [`MdDocument`] into an HTML fragment string using custom [`HtmlRenderOptions`].
#[must_use]
pub fn render_html_with_options(doc: &MdDocument, options: &HtmlRenderOptions) -> String {
    render_blocks_html_with_options(&doc.blocks, options)
}

/// Renders a slice of [`MdBlock`] nodes into an HTML fragment string.
#[must_use]
pub fn render_blocks_html(blocks: &[MdBlock]) -> String {
    render_blocks_html_with_options(blocks, &HtmlRenderOptions::default())
}

/// Renders a slice of [`MdBlock`] nodes into an HTML fragment string using custom [`HtmlRenderOptions`].
#[must_use]
pub fn render_blocks_html_with_options(blocks: &[MdBlock], options: &HtmlRenderOptions) -> String {
    let mut out = String::new();
    for block in blocks {
        append_block_html(&mut out, block, options);
    }
    out
}

/// Renders a slice of [`MdInline`] nodes into an HTML fragment string.
#[must_use]
pub fn render_inlines_html(inlines: &[MdInline]) -> String {
    render_inlines_html_with_options(inlines, &HtmlRenderOptions::default())
}

/// Renders a slice of [`MdInline`] nodes into an HTML fragment string using custom [`HtmlRenderOptions`].
#[must_use]
pub fn render_inlines_html_with_options(
    inlines: &[MdInline],
    options: &HtmlRenderOptions,
) -> String {
    let mut out = String::new();
    append_inlines_html(&mut out, inlines, options);
    out
}

/// Renders a single [`ResourceLinkKind`] and `label` as a `<a class="flm-resource-pill" ...>` anchor.
#[must_use]
pub fn render_resource_link_html(kind: &ResourceLinkKind, label: &str) -> String {
    render_resource_link_html_with_options(kind, label, &HtmlRenderOptions::default())
}

/// Renders a single [`ResourceLinkKind`] and `label` using custom [`HtmlRenderOptions`].
#[must_use]
pub fn render_resource_link_html_with_options(
    kind: &ResourceLinkKind,
    label: &str,
    options: &HtmlRenderOptions,
) -> String {
    let mut out = String::new();
    append_resource_link_html(&mut out, kind, label, options);
    out
}

fn append_block_html(out: &mut String, block: &MdBlock, options: &HtmlRenderOptions) {
    match block {
        MdBlock::Paragraph { inlines } => {
            out.push_str("<p>");
            append_inlines_html(out, inlines, options);
            out.push_str("</p>\n");
        }
        MdBlock::Heading { level, inlines } => {
            let depth_str = level.depth().to_string();
            out.push_str("<h");
            out.push_str(&depth_str);
            out.push('>');
            append_inlines_html(out, inlines, options);
            out.push_str("</h");
            out.push_str(&depth_str);
            out.push_str(">\n");
        }
        MdBlock::Math { latex, ast } => {
            append_display_math_html(out, latex, ast);
        }
        MdBlock::CodeBlock { language, lines } => {
            if let Some(lang) = language.label()
                && matches!(
                    lang.trim().to_ascii_lowercase().as_str(),
                    "latex" | "math" | "tex"
                )
            {
                let raw_latex = lines
                    .iter()
                    .map(crate::ast::HighlightedLine::text)
                    .collect::<Vec<_>>()
                    .join("\n");
                let trimmed = raw_latex.trim();
                let ast = crate::math::parse_latex(trimmed);
                append_display_math_html(out, trimmed, &ast);
                return;
            }
            match language.label() {
                Some(lang) => {
                    out.push_str("<pre><code class=\"language-");
                    append_escaped_html(out, lang);
                    out.push_str("\">");
                }
                None => out.push_str("<pre><code>"),
            }
            for (idx, line) in lines.iter().enumerate() {
                if idx > 0 {
                    out.push('\n');
                }
                for span in &line.spans {
                    append_escaped_html(out, &span.text);
                }
            }
            out.push_str("</code></pre>\n");
        }
        MdBlock::BlockQuote { blocks } => {
            out.push_str("<blockquote>\n");
            for nested in blocks {
                append_block_html(out, nested, options);
            }
            out.push_str("</blockquote>\n");
        }
        MdBlock::List { kind, items } => {
            match kind {
                ListKind::Bulleted => out.push_str("<ul>\n"),
                ListKind::Numbered { start: 1 } => out.push_str("<ol>\n"),
                ListKind::Numbered { start } => {
                    out.push_str("<ol start=\"");
                    out.push_str(&start.to_string());
                    out.push_str("\">\n");
                }
            }
            for item in items {
                out.push_str("<li>");
                if let Some(task) = item.task {
                    match task {
                        TaskState::Done => {
                            out.push_str("<input type=\"checkbox\" disabled checked /> ");
                        }
                        TaskState::Todo => {
                            out.push_str("<input type=\"checkbox\" disabled /> ");
                        }
                    }
                }
                for child in &item.blocks {
                    append_block_html(out, child, options);
                }
                out.push_str("</li>\n");
            }
            match kind {
                ListKind::Bulleted => out.push_str("</ul>\n"),
                ListKind::Numbered { .. } => out.push_str("</ol>\n"),
            }
        }
        MdBlock::Table {
            alignments,
            header,
            rows,
        } => {
            append_table_html(out, alignments, header, rows, options);
        }
        MdBlock::ThematicBreak => {
            out.push_str("<hr />\n");
        }
        MdBlock::Html { raw } => {
            out.push_str("<pre class=\"");
            append_escaped_html(out, &options.raw_html_class);
            out.push_str("\">");
            append_escaped_html(out, raw);
            out.push_str("</pre>\n");
        }
    }
}

fn append_table_html(
    out: &mut String,
    alignments: &[ColumnAlignment],
    header: &[Vec<MdInline>],
    rows: &[Vec<Vec<MdInline>>],
    options: &HtmlRenderOptions,
) {
    out.push_str("<table>\n<thead>\n<tr>");
    for (col_idx, cell) in header.iter().enumerate() {
        let align = alignments
            .get(col_idx)
            .copied()
            .unwrap_or(ColumnAlignment::None);
        append_table_cell_open(out, "th", align);
        append_inlines_html(out, cell, options);
        out.push_str("</th>");
    }
    out.push_str("</tr>\n</thead>\n<tbody>\n");
    for row in rows {
        out.push_str("<tr>");
        for (col_idx, cell) in row.iter().enumerate() {
            let align = alignments
                .get(col_idx)
                .copied()
                .unwrap_or(ColumnAlignment::None);
            append_table_cell_open(out, "td", align);
            append_inlines_html(out, cell, options);
            out.push_str("</td>");
        }
        out.push_str("</tr>\n");
    }
    out.push_str("</tbody>\n</table>\n");
}

fn append_table_cell_open(out: &mut String, tag: &str, align: ColumnAlignment) {
    out.push('<');
    out.push_str(tag);
    match align {
        ColumnAlignment::Left => out.push_str(" style=\"text-align:left\">"),
        ColumnAlignment::Center => out.push_str(" style=\"text-align:center\">"),
        ColumnAlignment::Right => out.push_str(" style=\"text-align:right\">"),
        ColumnAlignment::None => out.push('>'),
    }
}

fn append_display_math_html(out: &mut String, latex: &str, ast: &crate::math::MathNode) {
    let unicode = crate::math::render_math_unicode(ast);
    out.push_str("<div class=\"flm-math-display\" data-latex=\"");
    append_escaped_html(out, latex);
    out.push_str("\">");
    append_escaped_html(out, &unicode);
    out.push_str("</div>\n");
}

fn append_inlines_html(out: &mut String, inlines: &[MdInline], options: &HtmlRenderOptions) {
    for inline in inlines {
        match inline {
            MdInline::Text(text) => append_escaped_html(out, text),
            MdInline::Math { latex, ast, .. } => {
                let unicode = crate::math::render_math_unicode(ast);
                out.push_str("<span class=\"flm-math-inline\" data-latex=\"");
                append_escaped_html(out, latex);
                out.push_str("\">");
                append_escaped_html(out, &unicode);
                out.push_str("</span>");
            }
            MdInline::Emphasis(children) => {
                out.push_str("<em>");
                append_inlines_html(out, children, options);
                out.push_str("</em>");
            }
            MdInline::Strong(children) => {
                out.push_str("<strong>");
                append_inlines_html(out, children, options);
                out.push_str("</strong>");
            }
            MdInline::Strikethrough(children) => {
                out.push_str("<del>");
                append_inlines_html(out, children, options);
                out.push_str("</del>");
            }
            MdInline::Code(code) => {
                out.push_str("<code>");
                append_escaped_html(out, code);
                out.push_str("</code>");
            }
            MdInline::Link {
                url,
                title,
                children,
            } => {
                out.push_str("<a href=\"");
                append_escaped_html(out, sanitize_link_url(url));
                out.push('"');
                if let Some(title) = title {
                    out.push_str(" title=\"");
                    append_escaped_html(out, title);
                    out.push('"');
                }
                out.push('>');
                append_inlines_html(out, children, options);
                out.push_str("</a>");
            }
            MdInline::ResourceLink { kind, label, .. } => {
                append_resource_link_html(out, kind, label, options);
            }
            MdInline::Image { url, alt } => {
                out.push_str("<img src=\"");
                append_escaped_html(out, sanitize_image_url(url));
                out.push_str("\" alt=\"");
                append_escaped_html(out, alt);
                out.push_str("\" />");
            }
            MdInline::SoftBreak => out.push('\n'),
            MdInline::HardBreak => out.push_str("<br />\n"),
            MdInline::TaskMarker(state) => match state {
                TaskState::Done => out.push_str("[x]"),
                TaskState::Todo => out.push_str("[ ]"),
            },
        }
    }
}

fn append_data_attr(out: &mut String, attr: &str, value: &str) {
    out.push_str(" data-");
    out.push_str(attr);
    out.push_str("=\"");
    append_escaped_html(out, value);
    out.push('"');
}

fn append_opt_data_attr(out: &mut String, attr: &str, value: Option<&str>) {
    if let Some(val) = value {
        append_data_attr(out, attr, val);
    }
}

fn append_opt_display_data_attr(
    out: &mut String,
    attr: &str,
    value: Option<impl core::fmt::Display>,
) {
    if let Some(val) = value {
        append_data_attr(out, attr, &val.to_string());
    }
}

fn append_resource_link_html(
    out: &mut String,
    kind: &ResourceLinkKind,
    label: &str,
    options: &HtmlRenderOptions,
) {
    out.push_str("<a class=\"");
    append_escaped_html(out, &options.resource_pill_class);
    out.push_str("\" data-resource-kind=\"");
    out.push_str(kind.kind_slug());
    out.push('"');

    match kind {
        ResourceLinkKind::File {
            raw_path,
            resolved_path,
            line,
            column,
            end_line,
        } => {
            let effective_path = resolved_path.as_deref().unwrap_or(raw_path.as_str());
            append_data_attr(out, "path", effective_path);
            append_data_attr(out, "raw-path", raw_path);
            append_opt_display_data_attr(out, "line", line.as_ref());
            append_opt_display_data_attr(out, "column", column.as_ref());
            append_opt_display_data_attr(out, "end-line", end_line.as_ref());
        }
        ResourceLinkKind::Web { url, domain } => {
            append_data_attr(out, "url", sanitize_link_url(url));
            append_data_attr(out, "domain", domain);
        }
        ResourceLinkKind::ToolCall { tool_name, call_id } => {
            append_data_attr(out, "tool-name", tool_name);
            append_opt_data_attr(out, "call-id", call_id.as_deref());
        }
        ResourceLinkKind::TerminalBlock {
            session_id,
            block_id,
            line_range,
        } => {
            append_data_attr(out, "block-id", block_id);
            append_opt_data_attr(out, "session-id", session_id.as_deref());
            if let Some(range) = line_range {
                append_data_attr(out, "line", &range.start_line.to_string());
                append_data_attr(out, "end-line", &range.end_line.to_string());
            }
        }
        ResourceLinkKind::PythonExecution { exec_id } => {
            append_data_attr(out, "exec-id", exec_id);
        }
        ResourceLinkKind::Artifact { artifact_id, title } => {
            append_data_attr(out, "artifact-id", artifact_id);
            append_opt_data_attr(out, "title", title.as_deref());
        }
        ResourceLinkKind::Symbol {
            symbol,
            resolved_path,
            line,
        } => {
            append_data_attr(out, "symbol", symbol);
            append_opt_data_attr(out, "path", resolved_path.as_deref());
            append_opt_display_data_attr(out, "line", line.as_ref());
        }
    }

    let target_uri = kind.target_uri();
    let safe_href = match kind {
        ResourceLinkKind::Web { .. } => sanitize_link_url(&target_uri),
        _ => sanitize_resource_link_url(&target_uri),
    };
    out.push_str(" href=\"");
    append_escaped_html(out, safe_href);
    out.push_str("\">");
    append_escaped_html(out, label);
    out.push_str("</a>");
}

fn append_escaped_html(out: &mut String, text: &str) {
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            other => out.push(other),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LinkifierConfig, WorkspaceFileSet, parse_with_linkifier};

    #[test]
    fn test_render_html_with_custom_options_and_module_prefixes() {
        let cfg = LinkifierConfig::new().with_module_prefixes(["artist_", "custom_mod"]);
        let doc = parse_with_linkifier("See `artist_core::run_task` in `src/lib.rs:10`.\n", &cfg);
        let opts = HtmlRenderOptions::new()
            .with_resource_pill_class("custom-pill")
            .with_raw_html_class("custom-raw");
        let html = render_html_with_options(&doc, &opts);
        assert!(html.contains("class=\"custom-pill\""));
        assert!(html.contains("data-symbol=\"artist_core::run_task\""));
        assert!(html.contains("data-raw-path=\"src/lib.rs\""));
    }

    #[test]
    fn test_dangerous_url_schemes_blocked_in_links_and_images() {
        let doc = crate::parse(
            "[xss](javascript:alert(1)) [vb](  \tVbScRiPt:msgbox(1)) [data](data:text/html,<script>alert(1)</script>) ![img](javascript:evil()) [safe](https://example.com)\n",
        );
        let html = render_html(&doc);
        assert!(html.contains("<a href=\"#\">xss</a>"));
        assert!(html.contains("<a href=\"#\">vb</a>"));
        assert!(html.contains("<a href=\"#\">data</a>"));
        assert!(html.contains("<img src=\"#\" alt=\"img\" />"));
        assert!(html.contains("<a href=\"https://example.com\">safe</a>"));
    }

    #[test]
    fn test_workspace_file_set_resolve_boundary_and_root_slash() {
        let ws = WorkspaceFileSet::from_paths(["src/lib.rs"]).with_workspace_root("/workspace/app");
        assert_eq!(
            ws.resolve("/workspace/app/src/lib.rs").as_deref(),
            Some("/workspace/app/src/lib.rs")
        );
        assert_eq!(ws.resolve("/workspace/appsrc/lib.rs"), None);

        let root_ws = WorkspaceFileSet::from_paths(["src/lib.rs"]).with_workspace_root("/");
        assert_eq!(root_ws.workspace_root(), Some("/"));
        assert_eq!(
            root_ws.resolve("/src/lib.rs").as_deref(),
            Some("/src/lib.rs")
        );
    }

    #[test]
    fn test_linkifier_token_boundary_and_url_authority_parsing() {
        let cfg = LinkifierConfig::new();
        let doc = parse_with_linkifier(
            "Check https://user:pass@example.com:8443/path and File \"a.py\", line 7src/lib.rs:10 and https://... and src/lib.rs:20.\n",
            &cfg,
        );
        let html = render_html(&doc);
        assert!(html.contains("data-domain=\"example.com\""));
        // `src/lib.rs:10` immediately follows `File "a.py", line 7` without whitespace, so it must remain plain text:
        assert!(html.contains(">src/lib.rs:10 and"));
        assert!(!html.contains("data-line=\"10\""));
        // `https://...` has no alphanumeric characters in domain, so it must not linkify:
        assert!(!html.contains("data-url=\"https://...\""));
        // `src/lib.rs:20` has a proper whitespace boundary and must linkify:
        assert!(html.contains("data-line=\"20\""));
    }

    #[test]
    fn test_render_html_math_and_unfenced_ascii_art() {
        let md = "Energy $E = mc^2$ and $x_1 + x_2 = y_1 * y_2$ in prose.\n\n\
                  $$\\frac{a_1}{b_2}$$\n\n\
                  +---+   +---+\n\
                  | A |-->| B |\n\
                  +---+   +---+\n";
        let doc = crate::parse(md);
        let html = render_html(&doc);
        assert!(html.contains("class=\"flm-math-inline\""));
        assert!(html.contains("data-latex=\"E = mc^2\""));
        assert!(html.contains("data-latex=\"x_1 + x_2 = y_1 * y_2\""));
        assert!(html.contains("x₁ + x₂ = y₁ · y₂"));
        assert!(html.contains("E = mc²"));
        assert!(html.contains("class=\"flm-math-display\""));
        assert!(html.contains("class=\"language-ascii\""));
    }
}
