//! Markdown code-fence and inline-backtick aware `<tool_call>` XML scanner (`[P1-6]`).

fn find_fenced_code_end(text: &str, cursor: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    if cursor > 0 && bytes.get(cursor - 1).copied() != Some(b'\n') {
        return None;
    }
    let mut indent = 0usize;
    while indent < 3 && bytes.get(cursor + indent).copied() == Some(b' ') {
        indent += 1;
    }
    let fence_start = cursor + indent;
    let fence_ch = bytes.get(fence_start).copied()?;
    if fence_ch != b'`' && fence_ch != b'~' {
        return None;
    }
    let mut fence_len = 0usize;
    while bytes.get(fence_start + fence_len).copied() == Some(fence_ch) {
        fence_len += 1;
    }
    if fence_len < 3 {
        return None;
    }
    let after_open_ticks = fence_start + fence_len;
    let open_line_end = text
        .get(after_open_ticks..)?
        .find('\n')
        .map_or(bytes.len(), |r| after_open_ticks + r);
    if fence_ch == b'`' && text.get(after_open_ticks..open_line_end)?.contains('`') {
        return None;
    }
    let mut line_pos = (open_line_end + 1).min(bytes.len());
    while line_pos < bytes.len() {
        let next_nl = text
            .get(line_pos..)
            .and_then(|s| s.find('\n'))
            .map_or(bytes.len(), |r| line_pos + r);
        let mut c_indent = 0usize;
        while c_indent < 3 && bytes.get(line_pos + c_indent).copied() == Some(b' ') {
            c_indent += 1;
        }
        let c_start = line_pos + c_indent;
        let mut c_len = 0usize;
        while bytes.get(c_start + c_len).copied() == Some(fence_ch) {
            c_len += 1;
        }
        if c_len >= fence_len
            && text
                .get((c_start + c_len)..next_nl)
                .is_some_and(|rest| rest.trim_matches([' ', '\t', '\r']).is_empty())
        {
            return Some((next_nl + 1).min(bytes.len()));
        }
        line_pos = (next_nl + 1).min(bytes.len());
    }
    Some(bytes.len())
}

fn find_inline_backtick_end(text: &str, cursor: usize) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    if bytes.get(cursor).copied() != Some(b'`') {
        return None;
    }
    let mut tick_len = 0usize;
    while bytes.get(cursor + tick_len).copied() == Some(b'`') {
        tick_len += 1;
    }
    let mut scan = cursor + tick_len;
    while scan < bytes.len() {
        let Some(rel) = text.get(scan..).and_then(|s| s.find('`')) else {
            break;
        };
        let pos = scan + rel;
        let mut run = 0usize;
        while bytes.get(pos + run).copied() == Some(b'`') {
            run += 1;
        }
        if run == tick_len {
            return Some((tick_len, pos + run));
        }
        scan = pos + run;
    }
    Some((tick_len, cursor + tick_len))
}

/// Strips closed `<tool_call>{...}</tool_call>` XML blocks outside Markdown code spans.
///
/// Preserves fenced code blocks (` ``` ` / `~~~`), inline backtick spans, and unclosed prose.
#[must_use]
pub fn scan_markdown_safe_xml_tool_calls(
    text: &str,
    skip_think_blocks: bool,
    mut on_tool_call_body: Option<&mut dyn FnMut(&str)>,
) -> String {
    const OPEN_TAG: &str = "<tool_call>";
    const CLOSE_TAG: &str = "</tool_call>";
    const THINK_OPEN: &str = "<think>";
    const THINK_CLOSE: &str = "</think>";

    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    while cursor < text.len() {
        if let Some(fence_end) = find_fenced_code_end(text, cursor) {
            if let Some(span) = text.get(cursor..fence_end) {
                out.push_str(span);
            }
            cursor = fence_end;
            continue;
        }
        if let Some((_ticks, span_end)) = find_inline_backtick_end(text, cursor) {
            if let Some(span) = text.get(cursor..span_end) {
                out.push_str(span);
            }
            cursor = span_end;
            continue;
        }
        let Some(rem) = text.get(cursor..) else {
            break;
        };
        if skip_think_blocks && rem.starts_with(THINK_OPEN) {
            let after_think = cursor + THINK_OPEN.len();
            if let Some(rel_close) = text.get(after_think..).and_then(|s| s.find(THINK_CLOSE)) {
                cursor = after_think + rel_close + THINK_CLOSE.len();
                continue;
            }
            break;
        }
        if rem.starts_with(OPEN_TAG) {
            let body_start = cursor + OPEN_TAG.len();
            if let Some(after_open) = text.get(body_start..)
                && after_open.trim_start().starts_with('{')
            {
                if let Some(rel_close) = after_open.find(CLOSE_TAG) {
                    if let Some(ref mut cb) = on_tool_call_body
                        && let Some(raw_body) = after_open.get(..rel_close)
                    {
                        cb(raw_body);
                    }
                    cursor = body_start + rel_close + CLOSE_TAG.len();
                    continue;
                }
                out.push_str(rem);
                break;
            }
            out.push_str(OPEN_TAG);
            cursor = body_start;
            continue;
        }
        let first_len = rem.chars().next().map_or(1, char::len_utf8);
        let step = rem
            .get(first_len..)
            .and_then(|s| s.find(['\n', '`', '<']))
            .map_or(rem.len(), |r| first_len + r);
        if let Some(plain) = text.get(cursor..cursor + step) {
            out.push_str(plain);
        }
        cursor += step;
    }
    out
}
