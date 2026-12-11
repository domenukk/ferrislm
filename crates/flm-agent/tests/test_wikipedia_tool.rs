// verification-level: V5
#![forbid(unsafe_code)]
//! In-depth integration tests for the `wikipedia` tool (`WikipediaTool`).
//!
//! Coverage:
//! - `MediaWiki` Action API URL construction per [`WikipediaAction`] (including the
//!   `exintro=1` delta between `summary` and `full_article`)
//! - `srlimit` clamping, language-code validation/normalization, and guard ordering
//! - RFC-3986 percent-encoding of the query component
//! - Hand-rolled NFC composition (supported pairs, pass-through, single-pass greediness)
//! - `formatversion=2` response parsing for every action, including malformed payloads
//! - End-to-end [`Tool::execute`] behaviour against a deterministic mock transport
//!
//! Every test installs a mock [`WikipediaHttpTransport`]; no test performs real network I/O.
#![cfg(test)]

use std::{
    error::Error,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_agent::{
    DEFAULT_WIKIPEDIA_LANG, Permission, TOOL_NAME_WIKIPEDIA, Tool, ToolError,
    WIKIPEDIA_API_USER_AGENT, WikipediaAction, WikipediaArgs, WikipediaHttpTransport,
    WikipediaResult, WikipediaTool, types::ToolName,
};
use serde_json::{Value, json};

// --- Query fixtures -------------------------------------------------------------------------

const QUERY_VULKAN: &str = "Vulkan";
const QUERY_RUST_PARENS: &str = "Rust (programming language)";
const QUERY_RUST_PARENS_ENCODED: &str = "Rust%20%28programming%20language%29";
const QUERY_CAFE_NFC: &str = "Café";
const QUERY_CAFE_NFD: &str = "Cafe\u{0301}";
const QUERY_CAFE_ENCODED: &str = "Caf%C3%A9";
const QUERY_C_PLUS_PLUS: &str = "C++";
const QUERY_C_PLUS_PLUS_ENCODED: &str = "C%2B%2B";
const QUERY_PADDED_VULKAN: &str = "   Vulkan   ";
const QUERY_WHITESPACE_ONLY: &str = "   \t  ";

// --- Language fixtures ----------------------------------------------------------------------

const LANG_GERMAN_UPPER_PADDED: &str = "  DE  ";
const LANG_GERMAN: &str = "de";
const LANG_CHINESE_HANS: &str = "zh-hans";
const LANG_INVALID_UNDERSCORE: &str = "en_US";
const LANG_INVALID_INNER_SPACE: &str = "e n";
const LANG_INVALID_EMPTY: &str = "   ";

// --- URL fragments --------------------------------------------------------------------------

const URL_PREFIX_EN: &str = "https://en.wikipedia.org/w/api.php?";
const URL_PREFIX_DE: &str = "https://de.wikipedia.org/w/api.php?";
const URL_PREFIX_ZH_HANS: &str = "https://zh-hans.wikipedia.org/w/api.php?";
const URL_CANONICAL_PREAMBLE: &str = "format=json&formatversion=2&errorformat=plaintext&origin=*";
const URL_FRAGMENT_ACTION_QUERY: &str = "&action=query";
const URL_FRAGMENT_ACTION_PARSE: &str = "&action=parse";
const URL_FRAGMENT_LIST_SEARCH: &str = "&list=search";
const URL_FRAGMENT_PROP_EXTRACTS: &str = "&prop=extracts";
const URL_FRAGMENT_PROP_SECTIONS: &str = "&prop=sections";
const URL_FRAGMENT_PROP_WIKITEXT: &str = "&prop=wikitext";
const URL_FRAGMENT_EXINTRO: &str = "&exintro=1";
const URL_FRAGMENT_EXPLAINTEXT: &str = "&explaintext=1";
const URL_FRAGMENT_REDIRECTS: &str = "&redirects=1";
const URL_FRAGMENT_SRLIMIT_MIN: &str = "&srlimit=1";
const URL_FRAGMENT_SRLIMIT_DEFAULT: &str = "&srlimit=5";
const URL_FRAGMENT_SRLIMIT_MAX: &str = "&srlimit=20";
const URL_FRAGMENT_SECTION_INDEX: &str = "&section=7";

// --- Error message fragments ------------------------------------------------------------------

const ERR_FRAGMENT_INVALID_LANG_UNDERSCORE: &str = "invalid Wikipedia language code 'en_us'";
const ERR_FRAGMENT_EMPTY_QUERY: &str = "query cannot be empty";
const ERR_FRAGMENT_SECTION_INDEX_REQUIRED: &str =
    "section_index is required when action is 'section'";
const ERR_FRAGMENT_INVALID_ARGUMENTS: &str = "invalid wikipedia arguments";
const ERR_TRANSPORT_OFFLINE: &str = "mock transport is deliberately offline";

// --- Section / search fixtures ----------------------------------------------------------------

const SECTION_INDEX_SEVEN: u32 = 7;
const SEARCH_LIMIT_ZERO: u32 = 0;
const SEARCH_LIMIT_OVERSIZED: u32 = 999;
const SEARCH_HIT_TITLE: &str = "Rust (programming language)";
const SEARCH_HIT_PAGEID: u64 = 29_414_674;
const SEARCH_HIT_WORDCOUNT: u64 = 9182;
const SEARCH_SNIPPET_HTML: &str =
    "<span class=\"searchmatch\">Rust</span> is &quot;memory safe&quot;";
const SEARCH_SNIPPET_STRIPPED: &str = "Rust is &quot;memory safe&quot;";
const SUMMARY_EXTRACT: &str = "Vulkan is a low-overhead, cross-platform API for 3D graphics.";
const FULL_ARTICLE_EXTRACT: &str =
    "Vulkan is a low-overhead API.\n\n== History ==\nAnnounced 2015.";
const CANONICAL_URL_VULKAN_EN: &str = "https://en.wikipedia.org/wiki/Vulkan";
const PAGE_TITLE_WITH_SPACES: &str = "Rust (programming language)";
const CANONICAL_URL_RUST_EN: &str = "https://en.wikipedia.org/wiki/Rust_%28programming_language%29";
const OUTLINE_SECTION_LINE: &str = "History";
const OUTLINE_SECTION_INDEX: &str = "1";
const OUTLINE_SECTION_NUMBER: &str = "1";
const OUTLINE_SECTION_LEVEL: &str = "2";
const WIKITEXT_BODY: &str = "== History ==\nVulkan was announced at GDC 2015.";
const EMPTY_STRING: &str = "";

// --- NFC fixtures -------------------------------------------------------------------------------

const NFD_N_TILDE: &str = "Man\u{0303}ana";
const NFC_N_TILDE: &str = "Mañana";
const NFD_C_CEDILLA: &str = "Franc\u{0327}ois";
const NFC_C_CEDILLA: &str = "François";
const NFD_A_DIAERESIS_UPPER: &str = "A\u{0308}pfel";
const NFC_A_DIAERESIS_UPPER: &str = "Äpfel";
const NFD_UNSUPPORTED_PAIR: &str = "z\u{0301}";
const NFD_DOUBLE_MARK: &str = "e\u{0301}\u{0308}";
const NFC_DOUBLE_MARK_PARTIAL: &str = "é\u{0308}";

/// Builds a transport that records the URL/user-agent it saw and replies with `payload`.
fn recording_transport(payload: Value) -> (WikipediaHttpTransport, Arc<AtomicUsize>) {
    let call_count = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&call_count);
    let transport: WikipediaHttpTransport = Arc::new(move |url, user_agent| {
        let url_owned = url.to_owned();
        let user_agent_owned = user_agent.to_owned();
        let payload_owned = payload.clone();
        let counter = Arc::clone(&counter);
        Box::pin(async move {
            assert!(
                url_owned.contains(URL_CANONICAL_PREAMBLE),
                "api url must always carry the canonical preamble: {url_owned}"
            );
            assert_eq!(user_agent_owned, WIKIPEDIA_API_USER_AGENT);
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(payload_owned)
        })
    });
    (transport, call_count)
}

/// Builds a transport that always fails, proving transport errors propagate verbatim.
fn failing_transport() -> WikipediaHttpTransport {
    Arc::new(|_url, _user_agent| {
        Box::pin(async {
            Err(ToolError::Unavailable {
                name: ToolName::new(TOOL_NAME_WIKIPEDIA),
                detail: ERR_TRANSPORT_OFFLINE.to_owned(),
            })
        })
    })
}

fn args_for(action: WikipediaAction, query: &str) -> WikipediaArgs {
    WikipediaArgs {
        action,
        query: query.to_owned(),
        lang: None,
        section_index: None,
        limit: None,
    }
}

fn expect_invalid_args(err: ToolError) -> String {
    match err {
        ToolError::InvalidArgs { name, reason } => {
            assert_eq!(name.as_str(), TOOL_NAME_WIKIPEDIA);
            reason
        }
        other => {
            assert!(
                matches!(other, ToolError::InvalidArgs { .. }),
                "expected ToolError::InvalidArgs, got {other:?}"
            );
            String::new()
        }
    }
}

// ================================================================================================
// build_api_url: per-action shape
// ================================================================================================

#[test]
fn test_build_api_url_search_shape_and_default_limit() -> Result<(), Box<dyn Error>> {
    let (url, nfc_query, lang) =
        WikipediaTool::build_api_url(&args_for(WikipediaAction::Search, QUERY_VULKAN))?;

    assert!(url.starts_with(URL_PREFIX_EN), "unexpected host: {url}");
    assert!(url.contains(URL_CANONICAL_PREAMBLE));
    assert!(url.contains(URL_FRAGMENT_ACTION_QUERY));
    assert!(url.contains(URL_FRAGMENT_LIST_SEARCH));
    assert!(url.contains(URL_FRAGMENT_SRLIMIT_DEFAULT));
    assert_eq!(nfc_query, QUERY_VULKAN);
    assert_eq!(lang, DEFAULT_WIKIPEDIA_LANG);
    Ok(())
}

#[test]
fn test_build_api_url_search_clamps_limit_to_inclusive_bounds() -> Result<(), Box<dyn Error>> {
    let mut lower = args_for(WikipediaAction::Search, QUERY_VULKAN);
    lower.limit = Some(SEARCH_LIMIT_ZERO);
    let (lower_url, _, _) = WikipediaTool::build_api_url(&lower)?;
    assert!(
        lower_url.contains(URL_FRAGMENT_SRLIMIT_MIN),
        "limit 0 must clamp up to 1: {lower_url}"
    );

    let mut upper = args_for(WikipediaAction::Search, QUERY_VULKAN);
    upper.limit = Some(SEARCH_LIMIT_OVERSIZED);
    let (upper_url, _, _) = WikipediaTool::build_api_url(&upper)?;
    assert!(
        upper_url.contains(URL_FRAGMENT_SRLIMIT_MAX),
        "limit 999 must clamp down to 20: {upper_url}"
    );
    Ok(())
}

#[test]
fn test_build_api_url_summary_and_full_article_differ_only_by_exintro() -> Result<(), Box<dyn Error>>
{
    let (summary_url, _, _) =
        WikipediaTool::build_api_url(&args_for(WikipediaAction::Summary, QUERY_VULKAN))?;
    let (full_url, _, _) =
        WikipediaTool::build_api_url(&args_for(WikipediaAction::FullArticle, QUERY_VULKAN))?;

    for url in [&summary_url, &full_url] {
        assert!(url.contains(URL_FRAGMENT_ACTION_QUERY));
        assert!(url.contains(URL_FRAGMENT_PROP_EXTRACTS));
        assert!(url.contains(URL_FRAGMENT_EXPLAINTEXT));
        assert!(url.contains(URL_FRAGMENT_REDIRECTS));
    }

    assert!(summary_url.contains(URL_FRAGMENT_EXINTRO));
    assert!(
        !full_url.contains(URL_FRAGMENT_EXINTRO),
        "full_article must fetch the whole extract: {full_url}"
    );
    assert_eq!(
        summary_url.replace(URL_FRAGMENT_EXINTRO, EMPTY_STRING),
        full_url,
        "summary and full_article must be identical modulo exintro"
    );
    Ok(())
}

#[test]
fn test_build_api_url_outline_and_section_use_parse_endpoint() -> Result<(), Box<dyn Error>> {
    let (outline_url, _, _) =
        WikipediaTool::build_api_url(&args_for(WikipediaAction::Outline, QUERY_VULKAN))?;
    assert!(outline_url.contains(URL_FRAGMENT_ACTION_PARSE));
    assert!(outline_url.contains(URL_FRAGMENT_PROP_SECTIONS));
    assert!(!outline_url.contains(URL_FRAGMENT_SECTION_INDEX));

    let mut section_args = args_for(WikipediaAction::Section, QUERY_VULKAN);
    section_args.section_index = Some(SECTION_INDEX_SEVEN);
    let (section_url, _, _) = WikipediaTool::build_api_url(&section_args)?;
    assert!(section_url.contains(URL_FRAGMENT_ACTION_PARSE));
    assert!(section_url.contains(URL_FRAGMENT_PROP_WIKITEXT));
    assert!(section_url.ends_with(URL_FRAGMENT_SECTION_INDEX));
    Ok(())
}

// ================================================================================================
// build_api_url: validation and guard ordering
// ================================================================================================

#[test]
fn test_build_api_url_normalizes_language_case_and_whitespace() -> Result<(), Box<dyn Error>> {
    let mut german = args_for(WikipediaAction::Summary, QUERY_VULKAN);
    german.lang = Some(LANG_GERMAN_UPPER_PADDED.to_owned());
    let (german_url, _, german_lang) = WikipediaTool::build_api_url(&german)?;
    assert_eq!(german_lang, LANG_GERMAN);
    assert!(german_url.starts_with(URL_PREFIX_DE), "{german_url}");

    let mut hans = args_for(WikipediaAction::Summary, QUERY_VULKAN);
    hans.lang = Some(LANG_CHINESE_HANS.to_owned());
    let (hans_url, _, hans_lang) = WikipediaTool::build_api_url(&hans)?;
    assert_eq!(hans_lang, LANG_CHINESE_HANS);
    assert!(hans_url.starts_with(URL_PREFIX_ZH_HANS), "{hans_url}");
    Ok(())
}

#[test]
fn test_build_api_url_rejects_non_alphanumeric_language_codes() {
    for bad_lang in [
        LANG_INVALID_UNDERSCORE,
        LANG_INVALID_INNER_SPACE,
        LANG_INVALID_EMPTY,
    ] {
        let mut args = args_for(WikipediaAction::Summary, QUERY_VULKAN);
        args.lang = Some(bad_lang.to_owned());
        let err = WikipediaTool::build_api_url(&args)
            .expect_err("invalid language codes must be rejected");
        let reason = expect_invalid_args(err);
        assert!(
            reason.starts_with("invalid Wikipedia language code"),
            "unexpected reason for '{bad_lang}': {reason}"
        );
    }
}

#[test]
fn test_build_api_url_language_error_reports_lowercased_value() {
    let mut args = args_for(WikipediaAction::Summary, QUERY_VULKAN);
    args.lang = Some(LANG_INVALID_UNDERSCORE.to_owned());
    let reason = expect_invalid_args(
        WikipediaTool::build_api_url(&args).expect_err("en_US must be rejected"),
    );
    assert_eq!(reason, ERR_FRAGMENT_INVALID_LANG_UNDERSCORE);
}

#[test]
fn test_build_api_url_rejects_blank_query_after_trim() {
    let reason = expect_invalid_args(
        WikipediaTool::build_api_url(&args_for(WikipediaAction::Search, QUERY_WHITESPACE_ONLY))
            .expect_err("whitespace-only query must be rejected"),
    );
    assert_eq!(reason, ERR_FRAGMENT_EMPTY_QUERY);
}

#[test]
fn test_build_api_url_requires_section_index_for_section_action() {
    let reason = expect_invalid_args(
        WikipediaTool::build_api_url(&args_for(WikipediaAction::Section, QUERY_VULKAN))
            .expect_err("section without section_index must be rejected"),
    );
    assert_eq!(reason, ERR_FRAGMENT_SECTION_INDEX_REQUIRED);
}

#[test]
fn test_build_api_url_validates_language_before_query_and_section_index() {
    // All three guards would fail; language must win, then query, then section_index.
    let mut all_bad = args_for(WikipediaAction::Section, QUERY_WHITESPACE_ONLY);
    all_bad.lang = Some(LANG_INVALID_UNDERSCORE.to_owned());
    let lang_first = expect_invalid_args(
        WikipediaTool::build_api_url(&all_bad).expect_err("language guard must fire first"),
    );
    assert_eq!(lang_first, ERR_FRAGMENT_INVALID_LANG_UNDERSCORE);

    let query_second = expect_invalid_args(
        WikipediaTool::build_api_url(&args_for(WikipediaAction::Section, QUERY_WHITESPACE_ONLY))
            .expect_err("query guard must fire before section_index"),
    );
    assert_eq!(query_second, ERR_FRAGMENT_EMPTY_QUERY);
}

#[test]
fn test_build_api_url_trims_and_nfc_normalizes_query() -> Result<(), Box<dyn Error>> {
    let (_, trimmed, _) =
        WikipediaTool::build_api_url(&args_for(WikipediaAction::Summary, QUERY_PADDED_VULKAN))?;
    assert_eq!(trimmed, QUERY_VULKAN);

    let (url, nfc_query, _) =
        WikipediaTool::build_api_url(&args_for(WikipediaAction::Summary, QUERY_CAFE_NFD))?;
    assert_eq!(nfc_query, QUERY_CAFE_NFC);
    assert!(
        url.ends_with(QUERY_CAFE_ENCODED),
        "query must be percent-encoded post-NFC: {url}"
    );
    Ok(())
}

#[test]
fn test_build_api_url_percent_encodes_reserved_query_characters() -> Result<(), Box<dyn Error>> {
    let (parens_url, _, _) =
        WikipediaTool::build_api_url(&args_for(WikipediaAction::Outline, QUERY_RUST_PARENS))?;
    assert!(
        parens_url.ends_with(QUERY_RUST_PARENS_ENCODED),
        "spaces and parentheses must be escaped: {parens_url}"
    );

    let (plus_url, _, _) =
        WikipediaTool::build_api_url(&args_for(WikipediaAction::Outline, QUERY_C_PLUS_PLUS))?;
    assert!(
        plus_url.ends_with(QUERY_C_PLUS_PLUS_ENCODED),
        "'+' must not survive unescaped: {plus_url}"
    );
    Ok(())
}

// ================================================================================================
// NFC normalization
// ================================================================================================

#[test]
fn test_normalize_nfc_composes_supported_canonical_pairs() {
    assert_eq!(
        WikipediaTool::normalize_nfc_utf8(QUERY_CAFE_NFD),
        QUERY_CAFE_NFC
    );
    assert_eq!(WikipediaTool::normalize_nfc_utf8(NFD_N_TILDE), NFC_N_TILDE);
    assert_eq!(
        WikipediaTool::normalize_nfc_utf8(NFD_C_CEDILLA),
        NFC_C_CEDILLA
    );
    assert_eq!(
        WikipediaTool::normalize_nfc_utf8(NFD_A_DIAERESIS_UPPER),
        NFC_A_DIAERESIS_UPPER
    );
}

#[test]
fn test_normalize_nfc_passes_through_unsupported_and_already_composed_input() {
    // Already-composed input is idempotent.
    assert_eq!(
        WikipediaTool::normalize_nfc_utf8(QUERY_CAFE_NFC),
        QUERY_CAFE_NFC
    );
    // Unsupported base+mark pairs are preserved byte-for-byte rather than dropped.
    assert_eq!(
        WikipediaTool::normalize_nfc_utf8(NFD_UNSUPPORTED_PAIR),
        NFD_UNSUPPORTED_PAIR
    );
    assert_eq!(
        WikipediaTool::normalize_nfc_utf8(EMPTY_STRING),
        EMPTY_STRING
    );
}

#[test]
fn test_normalize_nfc_consumes_at_most_one_combining_mark_per_base() {
    assert_eq!(
        WikipediaTool::normalize_nfc_utf8(NFD_DOUBLE_MARK),
        NFC_DOUBLE_MARK_PARTIAL,
        "composition is single-pass: the second mark stays decomposed"
    );
}

// ================================================================================================
// parse_mediawiki_v2_response
// ================================================================================================

fn parse(action: WikipediaAction, payload: &Value) -> WikipediaResult {
    WikipediaTool::parse_mediawiki_v2_response(
        action,
        QUERY_VULKAN.to_owned(),
        DEFAULT_WIKIPEDIA_LANG.to_owned(),
        format!("{URL_PREFIX_EN}{URL_CANONICAL_PREAMBLE}"),
        payload,
    )
}

#[test]
fn test_parse_search_strips_html_tags_without_decoding_entities() {
    let payload = json!({
        "query": { "search": [{
            "title": SEARCH_HIT_TITLE,
            "pageid": SEARCH_HIT_PAGEID,
            "wordcount": SEARCH_HIT_WORDCOUNT,
            "snippet": SEARCH_SNIPPET_HTML,
        }]}
    });
    let result = parse(WikipediaAction::Search, &payload);

    assert_eq!(result.search_hits.len(), 1);
    let hit = &result.search_hits[0];
    assert_eq!(hit.title, SEARCH_HIT_TITLE);
    assert_eq!(hit.pageid, SEARCH_HIT_PAGEID);
    assert_eq!(hit.wordcount, SEARCH_HIT_WORDCOUNT);
    assert_eq!(
        hit.snippet, SEARCH_SNIPPET_STRIPPED,
        "tags are stripped but HTML entities are intentionally left encoded"
    );
    assert_eq!(result.sections.len(), 0);
    assert!(result.content.is_none());
    assert!(result.canonical_url.is_none());
}

#[test]
fn test_parse_search_defaults_missing_hit_fields() {
    let payload = json!({ "query": { "search": [{}] } });
    let result = parse(WikipediaAction::Search, &payload);

    assert_eq!(result.search_hits.len(), 1);
    let hit = &result.search_hits[0];
    assert_eq!(hit.title, EMPTY_STRING);
    assert_eq!(hit.pageid, 0);
    assert_eq!(hit.wordcount, 0);
    assert_eq!(hit.snippet, EMPTY_STRING);
}

#[test]
fn test_parse_search_tolerates_missing_and_misshapen_containers() {
    for payload in [
        json!({}),
        json!({ "query": {} }),
        json!({ "query": { "search": {} } }),
        json!({ "batchcomplete": true }),
    ] {
        let result = parse(WikipediaAction::Search, &payload);
        assert!(
            result.search_hits.is_empty(),
            "malformed payload must yield zero hits, not a panic: {payload}"
        );
    }
}

#[test]
fn test_parse_summary_builds_canonical_url_with_underscores_and_escapes() {
    let payload = json!({
        "query": { "pages": [{
            "title": PAGE_TITLE_WITH_SPACES,
            "extract": SUMMARY_EXTRACT,
        }]}
    });
    let result = parse(WikipediaAction::Summary, &payload);

    assert_eq!(result.canonical_url.as_deref(), Some(CANONICAL_URL_RUST_EN));
    assert_eq!(result.content.as_deref(), Some(SUMMARY_EXTRACT));
}

#[test]
fn test_parse_summary_falls_back_to_nfc_query_when_title_missing() {
    let payload = json!({ "query": { "pages": [{ "extract": SUMMARY_EXTRACT }] } });
    let result = parse(WikipediaAction::Summary, &payload);

    assert_eq!(
        result.canonical_url.as_deref(),
        Some(CANONICAL_URL_VULKAN_EN)
    );
    assert_eq!(result.query, QUERY_VULKAN);
}

#[test]
fn test_parse_summary_uses_only_the_first_page_and_tolerates_empty_arrays() {
    let payload = json!({ "query": { "pages": [] } });
    let result = parse(WikipediaAction::Summary, &payload);
    assert!(result.canonical_url.is_none());
    assert!(result.content.is_none());

    // `pages` as an object (formatversion=1 shape) must not be parsed.
    let legacy = json!({ "query": { "pages": { "12345": { "extract": SUMMARY_EXTRACT } } } });
    let legacy_result = parse(WikipediaAction::Summary, &legacy);
    assert!(
        legacy_result.content.is_none(),
        "only formatversion=2 array pages are supported"
    );
}

#[test]
fn test_parse_full_article_shares_the_summary_page_extraction_path() {
    let payload = json!({
        "query": { "pages": [{ "title": QUERY_VULKAN, "extract": FULL_ARTICLE_EXTRACT }] }
    });
    let result = parse(WikipediaAction::FullArticle, &payload);

    assert_eq!(result.action, WikipediaAction::FullArticle);
    assert_eq!(
        result.canonical_url.as_deref(),
        Some(CANONICAL_URL_VULKAN_EN)
    );
    assert_eq!(result.content.as_deref(), Some(FULL_ARTICLE_EXTRACT));
}

#[test]
fn test_parse_outline_requires_string_typed_section_fields() {
    let payload = json!({
           "parse": { "sections": [
               {
                   "index": OUTLINE_SECTION_INDEX,
                   "number": OUTLINE_SECTION_NUMBER,
                   "line": OUTLINE_SECTION_LINE,
                   "level": OUTLINE_SECTION_LEVEL,
               },
    // Numeric index/level (a real MediaWiki variant) degrade to empty strings.
               { "index": 2, "number": 2, "line": OUTLINE_SECTION_LINE, "level": 2 },
           ]}
       });
    let result = parse(WikipediaAction::Outline, &payload);

    assert_eq!(result.sections.len(), 2);
    assert_eq!(result.sections[0].index, OUTLINE_SECTION_INDEX);
    assert_eq!(result.sections[0].number, OUTLINE_SECTION_NUMBER);
    assert_eq!(result.sections[0].line, OUTLINE_SECTION_LINE);
    assert_eq!(result.sections[0].level, OUTLINE_SECTION_LEVEL);
    assert_eq!(result.sections[1].index, EMPTY_STRING);
    assert_eq!(result.sections[1].level, EMPTY_STRING);
    assert_eq!(result.sections[1].line, OUTLINE_SECTION_LINE);
}

#[test]
fn test_parse_section_accepts_plain_string_and_star_object_wikitext() {
    let plain = json!({ "parse": { "wikitext": WIKITEXT_BODY } });
    assert_eq!(
        parse(WikipediaAction::Section, &plain).content.as_deref(),
        Some(WIKITEXT_BODY)
    );

    let starred = json!({ "parse": { "wikitext": { "*": WIKITEXT_BODY } } });
    assert_eq!(
        parse(WikipediaAction::Section, &starred).content.as_deref(),
        Some(WIKITEXT_BODY)
    );

    let absent = json!({ "parse": {} });
    assert!(parse(WikipediaAction::Section, &absent).content.is_none());
}

#[test]
fn test_parse_result_round_trips_through_json() -> Result<(), Box<dyn Error>> {
    let payload = json!({
        "query": { "pages": [{ "title": QUERY_VULKAN, "extract": SUMMARY_EXTRACT }] }
    });
    let original = parse(WikipediaAction::Summary, &payload);
    let encoded = serde_json::to_value(&original)?;
    let decoded: WikipediaResult = serde_json::from_value(encoded)?;
    assert_eq!(decoded, original);
    Ok(())
}

// ================================================================================================
// Tool surface + end-to-end execution
// ================================================================================================

#[test]
fn test_tool_metadata_reports_network_permission_and_transport_state() {
    let plain = WikipediaTool::default();
    assert_eq!(plain.name().as_str(), TOOL_NAME_WIKIPEDIA);
    assert_eq!(plain.permission(), Permission::Network);
    assert!(
        format!("{plain:?}").contains("has_custom_transport: false"),
        "default tool must report no custom transport"
    );

    let (transport, _) = recording_transport(json!({}));
    let wired = WikipediaTool::new().with_transport(transport);
    assert!(
        format!("{wired:?}").contains("has_custom_transport: true"),
        "with_transport must be reflected in Debug output"
    );
}

#[tokio::test]
async fn test_execute_search_end_to_end_against_mock_transport() -> Result<(), Box<dyn Error>> {
    let payload = json!({
        "query": { "search": [{
            "title": SEARCH_HIT_TITLE,
            "pageid": SEARCH_HIT_PAGEID,
            "wordcount": SEARCH_HIT_WORDCOUNT,
            "snippet": SEARCH_SNIPPET_HTML,
        }]}
    });
    let (transport, calls) = recording_transport(payload);
    let tool = WikipediaTool::new().with_transport(transport);

    let raw = tool
        .execute(&json!({
            "action": "search",
            "query": QUERY_RUST_PARENS,
            "limit": SEARCH_LIMIT_OVERSIZED,
        }))
        .await?;
    let result: WikipediaResult = serde_json::from_value(raw)?;

    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(result.action, WikipediaAction::Search);
    assert_eq!(result.lang, DEFAULT_WIKIPEDIA_LANG);
    assert!(result.api_url.contains(URL_FRAGMENT_SRLIMIT_MAX));
    assert_eq!(result.search_hits.len(), 1);
    assert_eq!(result.search_hits[0].snippet, SEARCH_SNIPPET_STRIPPED);
    Ok(())
}

#[tokio::test]
async fn test_execute_full_article_omits_exintro_and_uses_requested_language()
-> Result<(), Box<dyn Error>> {
    let payload = json!({
        "query": { "pages": [{ "title": QUERY_VULKAN, "extract": FULL_ARTICLE_EXTRACT }] }
    });
    let (transport, calls) = recording_transport(payload);
    let tool = WikipediaTool::new().with_transport(transport);

    let raw = tool
        .execute(&json!({
            "action": "full_article",
            "query": QUERY_VULKAN,
            "lang": LANG_GERMAN,
        }))
        .await?;
    let result: WikipediaResult = serde_json::from_value(raw)?;

    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(result.lang, LANG_GERMAN);
    assert!(result.api_url.starts_with(URL_PREFIX_DE));
    assert!(!result.api_url.contains(URL_FRAGMENT_EXINTRO));
    assert_eq!(
        result.canonical_url.as_deref(),
        Some("https://de.wikipedia.org/wiki/Vulkan")
    );
    assert_eq!(result.content.as_deref(), Some(FULL_ARTICLE_EXTRACT));
    Ok(())
}

#[tokio::test]
async fn test_execute_section_requires_section_index_before_touching_transport() {
    let (transport, calls) = recording_transport(json!({}));
    let tool = WikipediaTool::new().with_transport(transport);

    let err = tool
        .execute(&json!({ "action": "section", "query": QUERY_VULKAN }))
        .await
        .expect_err("section without section_index must fail");

    assert_eq!(
        expect_invalid_args(err),
        ERR_FRAGMENT_SECTION_INDEX_REQUIRED
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "argument validation must short-circuit before any network call"
    );
}

#[tokio::test]
async fn test_execute_rejects_unknown_action_via_schema_validation() {
    let (transport, calls) = recording_transport(json!({}));
    let tool = WikipediaTool::new().with_transport(transport);

    let err = tool
        .execute(&json!({ "action": "teleport", "query": QUERY_VULKAN }))
        .await
        .expect_err("unknown action must be rejected");

    let reason = expect_invalid_args(err);
    assert!(
        reason.contains("action"),
        "schema rejection must name the offending argument: {reason}"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn test_execute_rejects_wrongly_typed_query_argument() {
    let (transport, calls) = recording_transport(json!({}));
    let tool = WikipediaTool::new().with_transport(transport);

    let err = tool
        .execute(&json!({ "action": "summary", "query": SEARCH_HIT_PAGEID }))
        .await
        .expect_err("numeric query must be rejected");

    let reason = expect_invalid_args(err);
    assert!(
        reason.contains("query") || reason.contains(ERR_FRAGMENT_INVALID_ARGUMENTS),
        "unexpected reason: {reason}"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn test_execute_propagates_transport_errors_verbatim() {
    let tool = WikipediaTool::new().with_transport(failing_transport());

    let err = tool
        .execute(&json!({ "action": "summary", "query": QUERY_VULKAN }))
        .await
        .expect_err("transport failure must surface");

    let (err_name, err_detail) = match err {
        ToolError::Unavailable { name, detail } => (name, detail),
        other => {
            assert!(
                matches!(other, ToolError::Unavailable { .. }),
                "expected ToolError::Unavailable, got {other:?}"
            );
            (ToolName::new(TOOL_NAME_WIKIPEDIA), String::new())
        }
    };
    assert_eq!(err_name.as_str(), TOOL_NAME_WIKIPEDIA);
    assert_eq!(err_detail, ERR_TRANSPORT_OFFLINE);
}

#[tokio::test]
async fn test_execute_outline_returns_sections_and_no_canonical_url() -> Result<(), Box<dyn Error>>
{
    let payload = json!({
        "parse": { "sections": [{
            "index": OUTLINE_SECTION_INDEX,
            "number": OUTLINE_SECTION_NUMBER,
            "line": OUTLINE_SECTION_LINE,
            "level": OUTLINE_SECTION_LEVEL,
        }]}
    });
    let (transport, calls) = recording_transport(payload);
    let tool = WikipediaTool::new().with_transport(transport);

    let raw = tool
        .execute(&json!({ "action": "outline", "query": QUERY_VULKAN }))
        .await?;
    let result: WikipediaResult = serde_json::from_value(raw)?;

    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(result.action, WikipediaAction::Outline);
    assert_eq!(result.sections.len(), 1);
    assert_eq!(result.sections[0].line, OUTLINE_SECTION_LINE);
    assert!(result.canonical_url.is_none());
    assert!(result.content.is_none());
    Ok(())
}

#[tokio::test]
async fn test_execute_section_forwards_index_and_returns_wikitext() -> Result<(), Box<dyn Error>> {
    let payload = json!({ "parse": { "wikitext": { "*": WIKITEXT_BODY } } });
    let (transport, calls) = recording_transport(payload);
    let tool = WikipediaTool::new().with_transport(transport);

    let raw = tool
        .execute(&json!({
            "action": "section",
            "query": QUERY_VULKAN,
            "section_index": SECTION_INDEX_SEVEN,
        }))
        .await?;
    let result: WikipediaResult = serde_json::from_value(raw)?;

    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(result.api_url.ends_with(URL_FRAGMENT_SECTION_INDEX));
    assert_eq!(result.content.as_deref(), Some(WIKITEXT_BODY));
    Ok(())
}
