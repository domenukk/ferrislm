#![forbid(unsafe_code)]
//! Zero-key HTML web search extraction (`DuckDuckGo` / `Bing`) and anti-bot challenge detection.

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
pub use flm_get::decode_html_entities;

use crate::{
    names::TOOL_NAME_WEB_SEARCH,
    tools::{
        http::{ParsedUrl, truncate_to_utf8},
        search::provider::SearchResult,
    },
    types::ToolName,
};

/// Default zero-key `DuckDuckGo` HTML web search endpoint.
pub const DEFAULT_DDG_HTML_SEARCH_ENDPOINT: &str = "https://html.duckduckgo.com/html/";
/// Default zero-key `Bing` HTML web search fallback endpoint.
pub const DEFAULT_BING_HTML_SEARCH_ENDPOINT: &str = "https://www.bing.com/search";
/// HTTP status code returned by `DuckDuckGo` HTML when serving an anti-bot challenge.
pub const HTTP_STATUS_DDG_BOT_CHALLENGE: u16 = 202;

pub(crate) const MAX_HTML_SCAN_BYTES: usize = 1024 * 1024;
const EMPTY_STR: &str = "";
const COMMENT_OPEN: &str = "<!--";
const COMMENT_CLOSE: &str = "-->";
const DECLARATION_PREFIX: &str = "<!";
const TAG_ANCHOR: &str = "a";
const TAG_LIST_ITEM: &str = "li";
const TAG_HEADING_2: &str = "h2";
const TAG_PARAGRAPH: &str = "p";
const TAG_LINE_BREAK: &str = "br";
const ATTR_HREF: &str = "href";
const ATTR_CLASS: &str = "class";
const DDG_LINK_CLASS: &str = "result__a";
const DDG_SNIPPET_CLASS: &str = "result__snippet";
const DDG_REDIRECT_PARAM: &str = "uddg=";
const DDG_AD_REDIRECT: &str = "duckduckgo.com/y.js";
const DDG_AD_PROVIDER: &str = "ad_provider=";
const DDG_ROOT_HOST: &str = "duckduckgo.com";
const DDG_REL_REDIRECT_SLASH: &str = "/l/";
const DDG_REL_REDIRECT_QUERY: &str = "/l?";
const DDG_REL_REDIRECT_EXACT: &str = "/l";
const SEARCH_WIKI_HOST: &str = "wikipedia.org";
const SEARCH_WIKI_API_PATH: &str = "/w/api.php";
const SEARCH_DDG_API_HOST: &str = "api.duckduckgo.com";
const SEARCH_DDG_HTML_HOST: &str = "html.duckduckgo.com";
const SEARCH_BING_HOST: &str = "bing.com";
const SEARCH_BING_PATH: &str = "/search";
const SEARCH_SCHEME_HTTP: &str = "http";
const SEARCH_LOOPBACK_IPV4: &str = "127.0.0.1";
const SEARCH_LOOPBACK_LOCALHOST: &str = "localhost";
const SEARCH_LOOPBACK_IPV6: &str = "::1";
const BING_ALGO_CLASS: &str = "b_algo";
const BING_CLICK_TRACKER: &str = "bing.com/ck/a";
const BING_REDIRECT_PARAM: &str = "u=";
const BING_B64_PREFIX: &str = "a1";
const SCHEME_HTTP: &str = "http://";
const SCHEME_HTTPS: &str = "https://";
const HTTPS_PREFIX: &str = "https:";
const PROTO_REL: &str = "//";
const CHALLENGE_202_REASON: &str = "HTTP 202 bot-check challenge";
const CHALLENGE_NEEDLE_DDG_ANOMALY: &str = "anomaly-modal";
const CHALLENGE_REASON_DDG_ANOMALY: &str = "DuckDuckGo anomaly bot-check";
const CHALLENGE_NEEDLE_CAPTCHA: &str = "cc-captcha";
const CHALLENGE_REASON_CAPTCHA: &str = "search engine CAPTCHA challenge";
const CHALLENGE_NEEDLE_RECAPTCHA: &str = "g-recaptcha";
const CHALLENGE_REASON_RECAPTCHA: &str = "reCAPTCHA bot challenge";
const CHALLENGE_NEEDLE_TURNSTILE: &str = "cf-turnstile";
const CHALLENGE_REASON_TURNSTILE: &str = "Cloudflare Turnstile challenge";
const CHALLENGE_NEEDLE_HUMAN_VERIFY: &str = "please verify you are a human";
const CHALLENGE_REASON_HUMAN_VERIFY: &str = "human verification";

struct ChallengeMarker {
    needle: &'static str,
    reason: &'static str,
}

const fn marker(needle: &'static str, reason: &'static str) -> ChallengeMarker {
    ChallengeMarker { needle, reason }
}

const CHALLENGE_MARKERS: &[ChallengeMarker] = &[
    marker(CHALLENGE_NEEDLE_DDG_ANOMALY, CHALLENGE_REASON_DDG_ANOMALY),
    marker(CHALLENGE_NEEDLE_CAPTCHA, CHALLENGE_REASON_CAPTCHA),
    marker(CHALLENGE_NEEDLE_RECAPTCHA, CHALLENGE_REASON_RECAPTCHA),
    marker(CHALLENGE_NEEDLE_TURNSTILE, CHALLENGE_REASON_TURNSTILE),
    marker(CHALLENGE_NEEDLE_HUMAN_VERIFY, CHALLENGE_REASON_HUMAN_VERIFY),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum TagKind {
    Open,
    SelfClosing,
    Close,
}

struct Tag<'a> {
    start: usize,
    end: usize,
    kind: TagKind,
    name: &'a str,
    attrs: &'a str,
}

struct Elem<'a> {
    start: usize,
    attrs: &'a str,
    inner: &'a str,
    after: usize,
}

/// Detects anti-bot or CAPTCHA challenges (HTTP `202` or known challenge markers).
///
/// Uses zero-allocation ASCII case-insensitive scanning over at most `MAX_HTML_SCAN_BYTES`.
#[must_use]
pub fn detect_search_challenge(status_code: u16, body: &str) -> Option<&'static str> {
    let scan = truncate_to_utf8(body.as_bytes(), MAX_HTML_SCAN_BYTES).as_bytes();
    for m in CHALLENGE_MARKERS {
        if contains_ascii_case_insensitive(scan, m.needle.as_bytes()) {
            return Some(m.reason);
        }
    }
    (status_code == HTTP_STATUS_DDG_BOT_CHALLENGE).then_some(CHALLENGE_202_REASON)
}

fn contains_ascii_case_insensitive(haystack: &[u8], needle: &[u8]) -> bool {
    let Some((&first_raw, tail)) = needle.split_first() else {
        return true;
    };
    if haystack.len() < needle.len() {
        return false;
    }
    let first = first_raw.to_ascii_lowercase();
    haystack.windows(needle.len()).any(|w| {
        w.split_first().is_some_and(|(&h, rest)| {
            h.to_ascii_lowercase() == first && rest.eq_ignore_ascii_case(tail)
        })
    })
}

/// Extracts organic web search results from `DuckDuckGo` HTML output.
#[must_use]
pub fn parse_ddg_html_results(html: &str, limit: usize) -> Vec<SearchResult> {
    let scan = truncate_to_utf8(html.as_bytes(), MAX_HTML_SCAN_BYTES);
    let mut out = Vec::with_capacity(limit);
    let mut cur = find_el(scan, 0, Some(TAG_ANCHOR), Some(DDG_LINK_CLASS));
    while out.len() < limit
        && let Some(a) = cur
    {
        let next = find_el(scan, a.after, Some(TAG_ANCHOR), Some(DDG_LINK_CLASS));
        let end = next.as_ref().map_or(scan.len(), |n| n.start);
        if let Some(url) = extract_attr(a.attrs, ATTR_HREF).and_then(decode_ddg_redirect_url) {
            let title = clean_html_text(a.inner);
            if !title.is_empty() {
                let w = scan.get(a.after..end).unwrap_or(EMPTY_STR);
                let snip = find_el(w, 0, None, Some(DDG_SNIPPET_CLASS))
                    .map_or_else(String::new, |el| clean_html_text(el.inner));
                out.push(SearchResult::new(title, url, snip));
            }
        }
        cur = next;
    }
    out
}

/// Extracts organic web search results from `Bing` HTML output (`<li class="b_algo">`).
#[must_use]
pub fn parse_bing_html_results(html: &str, limit: usize) -> Vec<SearchResult> {
    let scan = truncate_to_utf8(html.as_bytes(), MAX_HTML_SCAN_BYTES);
    let (mut out, mut pos) = (Vec::with_capacity(limit), 0);
    while out.len() < limit
        && let Some(li) = find_el(scan, pos, Some(TAG_LIST_ITEM), Some(BING_ALGO_CLASS))
    {
        if let Some(h2) = find_el(li.inner, 0, Some(TAG_HEADING_2), None)
            && let Some(a) = find_el(h2.inner, 0, Some(TAG_ANCHOR), None)
            && let Some(url) = extract_attr(a.attrs, ATTR_HREF).and_then(decode_bing_url)
        {
            let title = clean_html_text(a.inner);
            if !title.is_empty() {
                let snip = find_el(
                    li.inner.get(h2.after..).unwrap_or(EMPTY_STR),
                    0,
                    Some(TAG_PARAGRAPH),
                    None,
                )
                .map_or_else(String::new, |p| clean_html_text(p.inner));
                out.push(SearchResult::new(title, url, snip));
            }
        }
        pos = li.after;
    }
    out
}

/// Decodes a `DuckDuckGo` result `href` (unwrapping `uddg=` redirects and filtering ad links)
/// into a canonical `http://` or `https://` URL.
#[must_use]
pub fn decode_ddg_redirect_url(raw_href: &str) -> Option<String> {
    let norm = normalize_href(raw_href)?;
    let nb = norm.as_bytes();
    if contains_ascii_case_insensitive(nb, DDG_AD_REDIRECT.as_bytes())
        || contains_ascii_case_insensitive(nb, DDG_AD_PROVIDER.as_bytes())
    {
        return None;
    }
    if is_ddg_redirect_href(&norm) {
        qparam(&norm, DDG_REDIRECT_PARAM)
            .and_then(|enc| validate_http_url(percent_decode(enc).trim()))
    } else {
        validate_http_url(&norm)
    }
}

pub(super) fn parse_search_url(raw_url: &str) -> Option<ParsedUrl> {
    match ParsedUrl::parse_for_tool(raw_url, &ToolName::new(TOOL_NAME_WEB_SEARCH)) {
        Ok(parsed) => Some(parsed),
        Err(err) => {
            tracing::debug!(error = %err, "failed parsing search URL for host/path check");
            None
        }
    }
}

pub(super) fn is_domain_or_subdomain(host: &str, root_domain: &str) -> bool {
    host == root_domain
        || host
            .strip_suffix(root_domain)
            .is_some_and(|prefix| prefix.ends_with('.'))
}

pub(super) fn url_path_only(path_and_query: &str) -> &str {
    let no_query = path_and_query
        .split_once('?')
        .map_or(path_and_query, |(p, _q)| p);
    no_query.split_once('#').map_or(no_query, |(p, _frag)| p)
}

pub(super) fn is_loopback_http_url(raw_url: &str) -> bool {
    parse_search_url(raw_url).is_some_and(|p| {
        p.scheme.eq_ignore_ascii_case(SEARCH_SCHEME_HTTP)
            && matches!(
                p.host.to_ascii_lowercase().as_str(),
                SEARCH_LOOPBACK_IPV4 | SEARCH_LOOPBACK_LOCALHOST | SEARCH_LOOPBACK_IPV6
            )
    })
}

pub(super) fn is_wikipedia_api_url(raw_url: &str) -> bool {
    parse_search_url(raw_url).is_some_and(|p| {
        is_domain_or_subdomain(&p.host.to_ascii_lowercase(), SEARCH_WIKI_HOST)
            && url_path_only(&p.path_and_query).eq_ignore_ascii_case(SEARCH_WIKI_API_PATH)
    })
}

pub(super) fn is_ddg_api_url(raw_url: &str) -> bool {
    parse_search_url(raw_url).is_some_and(|p| p.host.eq_ignore_ascii_case(SEARCH_DDG_API_HOST))
}

pub(super) fn is_ddg_html_url(raw_url: &str) -> bool {
    parse_search_url(raw_url).is_some_and(|p| p.host.eq_ignore_ascii_case(SEARCH_DDG_HTML_HOST))
}

pub(super) fn is_bing_search_url(raw_url: &str) -> bool {
    parse_search_url(raw_url).is_some_and(|p| {
        let path = url_path_only(&p.path_and_query);
        is_domain_or_subdomain(&p.host.to_ascii_lowercase(), SEARCH_BING_HOST)
            && path
                .get(..SEARCH_BING_PATH.len())
                .is_some_and(|s| s.eq_ignore_ascii_case(SEARCH_BING_PATH))
            && matches!(
                path.as_bytes().get(SEARCH_BING_PATH.len()),
                None | Some(b'/')
            )
    })
}

fn is_ddg_redirect_href(norm: &str) -> bool {
    let is_relative = norm.get(..DDG_REL_REDIRECT_SLASH.len()).is_some_and(|p| {
        p.eq_ignore_ascii_case(DDG_REL_REDIRECT_SLASH)
            || p.eq_ignore_ascii_case(DDG_REL_REDIRECT_QUERY)
    });
    if is_relative {
        return true;
    }
    parse_search_url(norm).is_some_and(|parsed| {
        let host = parsed.host.to_ascii_lowercase();
        let path = url_path_only(&parsed.path_and_query);
        is_domain_or_subdomain(&host, DDG_ROOT_HOST)
            && (path.eq_ignore_ascii_case(DDG_REL_REDIRECT_SLASH)
                || path.eq_ignore_ascii_case(DDG_REL_REDIRECT_EXACT))
    })
}

/// Strips HTML tags, decodes HTML entities, and collapses whitespace to single spaces.
#[must_use]
pub fn clean_html_text(input: &str) -> String {
    let (mut stripped, mut rest) = (String::with_capacity(input.len()), input);
    while let Some((before, from_lt)) = rest.find('<').and_then(|i| rest.split_at_checked(i)) {
        let Some(len) = find_tag_end(from_lt) else {
            break;
        };
        stripped.push_str(before);
        let tag2 = from_lt.get(1..3);
        if tag2.is_some_and(|s| s.eq_ignore_ascii_case(TAG_LINE_BREAK)) {
            stripped.push(' ');
        }
        rest = from_lt.get(len..).unwrap_or(EMPTY_STR);
    }
    stripped.push_str(rest);
    let dec = decode_html_entities(&stripped);
    let mut collapsed = String::with_capacity(dec.len());
    for word in dec.split_whitespace() {
        if !collapsed.is_empty() {
            collapsed.push(' ');
        }
        collapsed.push_str(word);
    }
    collapsed
}

fn normalize_href(raw_href: &str) -> Option<String> {
    let dec = decode_html_entities(raw_href);
    match dec.trim() {
        EMPTY_STR => None,
        t if t.starts_with(PROTO_REL) => Some(format!("{HTTPS_PREFIX}{t}")),
        t => Some(t.to_owned()),
    }
}

fn decode_bing_url(raw_href: &str) -> Option<String> {
    let norm = normalize_href(raw_href)?;
    if !contains_ascii_case_insensitive(norm.as_bytes(), BING_CLICK_TRACKER.as_bytes()) {
        return validate_http_url(&norm);
    }
    let b64 = qparam(&norm, BING_REDIRECT_PARAM)?.strip_prefix(BING_B64_PREFIX)?;
    let decoded = URL_SAFE_NO_PAD
        .decode(b64.trim_end_matches('='))
        .map_err(|err| format!("{err}"))
        .and_then(|bytes| String::from_utf8(bytes).map_err(|err| format!("{err}")));
    match decoded {
        Ok(url) => validate_http_url(url.trim()),
        Err(err) => {
            tracing::debug!(error = %err, "failed decoding Bing click-tracker URL");
            None
        }
    }
}

fn qparam<'a>(u: &'a str, k: &str) -> Option<&'a str> {
    let (_, q) = u.split_once('?')?;
    let q = q.split_once('#').map_or(q, |(head, _frag)| head);
    q.split('&').find_map(|p| p.strip_prefix(k))
}

fn validate_http_url(s: &str) -> Option<String> {
    let b = s.as_bytes();
    let has_http_scheme = b
        .get(..SCHEME_HTTPS.len())
        .is_some_and(|p| p.eq_ignore_ascii_case(SCHEME_HTTPS.as_bytes()))
        || b.get(..SCHEME_HTTP.len())
            .is_some_and(|p| p.eq_ignore_ascii_case(SCHEME_HTTP.as_bytes()));
    let ok = has_http_scheme && !s.chars().any(|c| c.is_control() || c.is_whitespace());
    ok.then(|| s.to_owned())
}

fn find_el<'a>(h: &'a str, mut p: usize, tag: Option<&str>, cls: Option<&str>) -> Option<Elem<'a>> {
    while let Some(tok) = next_tag(h, p) {
        p = tok.end;
        let ok = tok.kind == TagKind::Open
            && tag.is_none_or(|t| tok.name.eq_ignore_ascii_case(t))
            && cls.is_none_or(|c| {
                extract_attr(tok.attrs, ATTR_CLASS)
                    .is_some_and(|v| v.split_ascii_whitespace().any(|t| t == c))
            });
        if !ok {
            continue;
        }
        let (mut scan, mut depth) = (tok.end, 1usize);
        while let Some(t) = next_tag(h, scan) {
            scan = t.end;
            if t.name.eq_ignore_ascii_case(tok.name) {
                match t.kind {
                    TagKind::Close => depth = depth.saturating_sub(1),
                    TagKind::Open => depth = depth.saturating_add(1),
                    TagKind::SelfClosing => {}
                }
                if depth == 0 {
                    return Some(Elem {
                        start: tok.start,
                        attrs: tok.attrs,
                        inner: h.get(tok.end..t.start)?,
                        after: t.end,
                    });
                }
            }
        }
        // Scanned to EOF without finding a matching closing tag for this open element;
        // stop rather than restarting and re-scanning to EOF for every subsequent open tag (O(N^2)).
        break;
    }
    None
}

fn next_tag(html: &str, mut pos: usize) -> Option<Tag<'_>> {
    while let Some(rest) = html.get(pos..) {
        let start = pos + rest.find('<')?;
        let end = start + find_tag_end(html.get(start..)?)?;
        pos = end;
        let slice = html.get(start..end)?;
        if slice.starts_with(DECLARATION_PREFIX) {
            continue;
        }
        let inner = slice.strip_prefix('<')?.strip_suffix('>')?.trim();
        let (kind, body) = match inner.strip_prefix('/') {
            Some(t) => (TagKind::Close, t.trim_start()),
            None if inner.ends_with('/') => (TagKind::SelfClosing, inner),
            None => (TagKind::Open, inner),
        };
        let (name, attrs) = body.split_at_checked(body.find(is_tag_delim).unwrap_or(body.len()))?;
        if !name.is_empty() {
            return Some(Tag {
                start,
                end,
                kind,
                name,
                attrs,
            });
        }
    }
    None
}

fn find_tag_end(from_lt: &str) -> Option<usize> {
    if let Some(after) = from_lt.strip_prefix(COMMENT_OPEN) {
        return Some(COMMENT_OPEN.len() + after.find(COMMENT_CLOSE)? + COMMENT_CLOSE.len());
    }
    let mut quote: Option<u8> = None;
    for (idx, &b) in from_lt.as_bytes().iter().enumerate().skip(1) {
        match quote {
            Some(q) if b == q => quote = None,
            None if b == b'"' || b == b'\'' => quote = Some(b),
            None if b == b'>' => return Some(idx + 1),
            _ => {}
        }
    }
    None
}

const fn is_tag_delim(c: char) -> bool {
    c.is_ascii_whitespace() || c == '/'
}

fn extract_attr<'a>(mut rest: &'a str, target: &str) -> Option<&'a str> {
    while let Some((left, right)) = rest.split_once('=') {
        let name = left
            .trim_end()
            .rsplit(is_tag_delim)
            .next()
            .unwrap_or(EMPTY_STR);
        let vs = right.trim_start();
        let (val, next) = match vs.as_bytes().first() {
            Some(&q @ (b'"' | b'\'')) => {
                let inner = vs.get(1..)?;
                inner
                    .split_once(char::from(q))
                    .unwrap_or((inner, EMPTY_STR))
            }
            _ => vs.split_at_checked(vs.find(char::is_whitespace).unwrap_or(vs.len()))?,
        };
        if name.eq_ignore_ascii_case(target) {
            return Some(val);
        }
        rest = next;
    }
    None
}

fn percent_decode(input: &str) -> String {
    let (bytes, mut out, mut idx) = (input.as_bytes(), Vec::with_capacity(input.len()), 0);
    while let Some(&b) = bytes.get(idx) {
        if b == b'%'
            && let (Some(&h), Some(&l)) = (bytes.get(idx + 1), bytes.get(idx + 2))
            && let (Some(hi), Some(lo)) = (hex_nibble(h), hex_nibble(l))
        {
            out.push((hi << 4) | lo);
            idx += 3;
            continue;
        }
        out.push(b);
        idx += 1;
    }
    match String::from_utf8(out) {
        Ok(text) => text,
        Err(err) => {
            tracing::debug!(error = %err, "percent-decoded URL contained non-UTF-8 bytes");
            String::from_utf8_lossy(err.as_bytes()).into_owned()
        }
    }
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unclosed_candidate_tags_terminate_in_linear_time() {
        let repeated_unclosed = "<a class=\"result__a\" href=\"https://example.com\">".repeat(2000);
        assert!(find_el(&repeated_unclosed, 0, Some("a"), Some(DDG_LINK_CLASS)).is_none());
        assert_eq!(parse_ddg_html_results(&repeated_unclosed, 5).len(), 0);
    }
}
