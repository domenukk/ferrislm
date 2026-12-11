#![forbid(unsafe_code)]
//! First-class Wikipedia tool (`#[llm_tool] wikipedia`) querying the `MediaWiki` Action API (`TODO L54.1`).
//!
//! Uses `https://{lang}.wikipedia.org/w/api.php` with `format=json&formatversion=2&errorformat=plaintext&origin=*`,
//! NFC UTF-8 normalization, and `Api-User-Agent` header so both native (`ReqwestTransport`) and
//! browser JavaScript `fetch` (`BrowserFetchTransport`) execute without CORS errors.

use std::{fmt, sync::Arc};

use serde::{Deserialize, Serialize};

use crate::{
    permission::Permission,
    prompts::render_tool_wikipedia_description,
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
    types::ToolName,
};

/// Canonical tool name for Wikipedia queries.
pub const TOOL_NAME_WIKIPEDIA: &str = "wikipedia";

/// Default language subdomain (`en`).
pub const DEFAULT_WIKIPEDIA_LANG: &str = "en";

/// Canonical `Api-User-Agent` header sent on `MediaWiki` Action API requests.
pub const WIKIPEDIA_API_USER_AGENT: &str =
    "ferrisLM-Agent/1.0 (https://ferrislm.dev; bot@ferrislm.dev)";

/// Request header name carrying the `MediaWiki`-specific user agent (CORS-safe on browsers).
const HEADER_API_USER_AGENT: &str = "Api-User-Agent";

/// Standard HTTP request header name carrying the user agent.
const HEADER_USER_AGENT: &str = "User-Agent";

/// Supported operations on the `wikipedia` tool (`L54.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WikipediaAction {
    /// Search articles matching `query` (`action=query&list=search`).
    Search,
    /// Fetch clean introductory lead summary (`action=query&prop=extracts&exintro=1&explaintext=1&redirects=1`).
    Summary,
    /// Fetch structured Table of Contents (`action=parse&prop=sections`).
    Outline,
    /// Fetch specific section by `section_index` (`action=parse&prop=wikitext&section=N`).
    Section,
    /// Fetch complete plain-text article extract (`action=query&prop=extracts&explaintext=1&redirects=1`).
    FullArticle,
}

/// Strongly typed arguments for the `wikipedia` tool (`L54.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WikipediaArgs {
    /// Action to perform (`search`, `summary`, `outline`, `section`, `full_article`).
    pub action: WikipediaAction,
    /// Search query or article title (normalized to NFC UTF-8).
    pub query: String,
    /// Optional Wikipedia language code (defaults to `"en"`).
    #[serde(default)]
    pub lang: Option<String>,
    /// Optional section index (required when `action == "section"`).
    #[serde(default)]
    pub section_index: Option<u32>,
    /// Optional maximum number of search results (`default: 5`, `max: 20`).
    #[serde(default)]
    pub limit: Option<u32>,
}

fn deserialize_string_or_empty<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = Option::<serde_json::Value>::deserialize(deserializer)?;
    Ok(match val {
        Some(serde_json::Value::String(s)) => s,
        _ => String::new(),
    })
}

/// A single search hit from `MediaWiki` `list=search`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WikipediaSearchHit {
    /// Canonical article title.
    #[serde(default, deserialize_with = "deserialize_string_or_empty")]
    pub title: String,
    /// `MediaWiki` page ID.
    #[serde(default)]
    pub pageid: u64,
    /// Word count of the article.
    #[serde(default)]
    pub wordcount: u64,
    /// Plain-text snippet preview.
    #[serde(default, deserialize_with = "deserialize_string_or_empty")]
    pub snippet: String,
}

/// A single Table of Contents section entry from `MediaWiki` `action=parse&prop=sections`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WikipediaSectionItem {
    /// Section index string (pass to `wikipedia(action="section", section_index=...)`).
    #[serde(default, deserialize_with = "deserialize_string_or_empty")]
    pub index: String,
    /// Heading number (e.g. `"1.2"`).
    #[serde(default, deserialize_with = "deserialize_string_or_empty")]
    pub number: String,
    /// Section heading text.
    #[serde(default, deserialize_with = "deserialize_string_or_empty")]
    pub line: String,
    /// Heading depth level.
    #[serde(default, deserialize_with = "deserialize_string_or_empty")]
    pub level: String,
}

/// Structured result returned by [`WikipediaTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WikipediaResult {
    /// Action executed.
    pub action: WikipediaAction,
    /// NFC-normalized query or title.
    pub query: String,
    /// Language edition (`"en"`, `"de"`, etc.).
    pub lang: String,
    /// Full `MediaWiki` Action API URL queried (includes `format=json&formatversion=2&errorformat=plaintext&origin=*`).
    pub api_url: String,
    /// Canonical article URL, if applicable.
    pub canonical_url: Option<String>,
    /// Search hits (when `action == Search`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub search_hits: Vec<WikipediaSearchHit>,
    /// Table of contents sections (when `action == Outline`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sections: Vec<WikipediaSectionItem>,
    /// Article summary, section text, or full article text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

/// Pluggable HTTP GET transport for [`WikipediaTool`] (enables deterministic unit tests and browser/native transport switching).
pub type WikipediaHttpTransport =
    Arc<dyn Fn(&str, &str) -> ToolFuture<'static> + Send + Sync + 'static>;

/// First-class `MediaWiki` Action API tool (`#[llm_tool] wikipedia`).
#[derive(Clone)]
pub struct WikipediaTool {
    spec: ToolSpec,
    transport: Option<WikipediaHttpTransport>,
}

impl fmt::Debug for WikipediaTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WikipediaTool")
            .field("spec", &self.spec)
            .field("has_custom_transport", &self.transport.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for WikipediaTool {
    fn default() -> Self {
        Self::new()
    }
}

/// Strongly-typed `MediaWiki` `action=parse` `wikitext` payload (`formatversion=2` string or `formatversion=1` `{"*": "..."}` object).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MediaWikiWikitextValue {
    /// Direct string (`formatversion=2`).
    Plain(String),
    /// Legacy object wrapper (`{"*": "..."}`).
    LegacyObject {
        /// Wikitext body under key `"*"`.
        #[serde(rename = "*")]
        text: String,
    },
}

impl MediaWikiWikitextValue {
    /// Extracts the inner wikitext string.
    #[must_use]
    pub fn into_string(self) -> String {
        match self {
            Self::Plain(s) => s,
            Self::LegacyObject { text } => text,
        }
    }
}

/// Strongly-typed page entry inside a `MediaWiki` `query.pages` array.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaWikiPageEntry {
    /// Page identifier.
    #[serde(default)]
    pub pageid: Option<u64>,
    /// Namespace index.
    #[serde(default)]
    pub ns: Option<i32>,
    /// Canonical page title.
    #[serde(default)]
    pub title: Option<String>,
    /// Plain-text article extract (`prop=extracts`).
    #[serde(default)]
    pub extract: Option<String>,
}

/// Strongly-typed `query` block inside a `MediaWiki` Action API v2 response.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaWikiQueryBlock {
    /// Search hits (`list=search`).
    #[serde(default)]
    pub search: Vec<WikipediaSearchHit>,
    /// Queried pages (`prop=extracts`).
    #[serde(default)]
    pub pages: Vec<MediaWikiPageEntry>,
}

/// Strongly-typed `parse` block inside a `MediaWiki` Action API v2 response.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaWikiParseBlock {
    /// Table of contents sections (`prop=sections`).
    #[serde(default)]
    pub sections: Vec<WikipediaSectionItem>,
    /// Section or page wikitext (`prop=wikitext`).
    #[serde(default)]
    pub wikitext: Option<MediaWikiWikitextValue>,
}

/// Strongly-typed top-level `MediaWiki` Action API v2 JSON response envelope.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaWikiApiV2Envelope {
    /// Whether the batch query completed.
    #[serde(default)]
    pub batchcomplete: Option<bool>,
    /// Optional `action=query` result block.
    #[serde(default)]
    pub query: Option<MediaWikiQueryBlock>,
    /// Optional `action=parse` result block.
    #[serde(default)]
    pub parse: Option<MediaWikiParseBlock>,
}

impl WikipediaTool {
    /// Creates a new [`WikipediaTool`] with the canonical `prompts/tools/wikipedia.tmpl.md` description.
    #[must_use]
    pub fn new() -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(render_tool_wikipedia_description());
        Self {
            spec,
            transport: None,
        }
    }

    /// Configures a custom HTTP GET transport function `(url, api_user_agent) -> JSON Value`.
    #[must_use]
    pub fn with_transport(mut self, transport: WikipediaHttpTransport) -> Self {
        self.transport = Some(transport);
        self
    }

    /// Normalizes a string into Unicode Normalization Form C (NFC) by composing canonical
    /// combining character sequences (`NFD -> NFC`).
    #[must_use]
    pub fn normalize_nfc_utf8(input: &str) -> String {
        let mut out = String::with_capacity(input.len());
        let mut chars = input.chars().peekable();
        while let Some(base) = chars.next() {
            if let Some(&combining) = chars.peek()
                && let Some(composed) = compose_canonical_pair(base, combining)
            {
                chars.next();
                out.push(composed);
                continue;
            }
            out.push(base);
        }
        out
    }

    /// Builds the `MediaWiki` Action API URL with `format=json&formatversion=2&errorformat=plaintext&origin=*`.
    ///
    /// # Errors
    /// Returns [`ToolError::InvalidArgs`] if `lang` is not alphanumeric/hyphen or `section_index` is missing for `Section`.
    pub fn build_api_url(args: &WikipediaArgs) -> Result<(String, String, String), ToolError> {
        let lang = args
            .lang
            .as_deref()
            .unwrap_or(DEFAULT_WIKIPEDIA_LANG)
            .trim()
            .to_ascii_lowercase();
        if lang.is_empty() || !lang.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
            return Err(ToolError::InvalidArgs {
                name: ToolName::new(TOOL_NAME_WIKIPEDIA),
                reason: format!("invalid Wikipedia language code '{lang}'"),
            });
        }

        let nfc_query = Self::normalize_nfc_utf8(args.query.trim());
        if nfc_query.is_empty() {
            return Err(ToolError::InvalidArgs {
                name: ToolName::new(TOOL_NAME_WIKIPEDIA),
                reason: "query cannot be empty".to_owned(),
            });
        }

        let encoded_query = url_encode_component(&nfc_query);
        let base = format!(
            "https://{lang}.wikipedia.org/w/api.php?format=json&formatversion=2&errorformat=plaintext&origin=*"
        );

        let url = match args.action {
            WikipediaAction::Search => {
                let limit = args.limit.unwrap_or(5).clamp(1, 20);
                format!("{base}&action=query&list=search&srsearch={encoded_query}&srlimit={limit}")
            }
            WikipediaAction::Summary => {
                format!(
                    "{base}&action=query&prop=extracts&exintro=1&explaintext=1&redirects=1&titles={encoded_query}"
                )
            }
            WikipediaAction::Outline => {
                format!("{base}&action=parse&prop=sections&redirects=1&page={encoded_query}")
            }
            WikipediaAction::Section => {
                let Some(sec_idx) = args.section_index else {
                    return Err(ToolError::InvalidArgs {
                        name: ToolName::new(TOOL_NAME_WIKIPEDIA),
                        reason: "section_index is required when action is 'section'".to_owned(),
                    });
                };
                format!(
                    "{base}&action=parse&prop=wikitext&redirects=1&page={encoded_query}&section={sec_idx}"
                )
            }
            WikipediaAction::FullArticle => {
                format!(
                    "{base}&action=query&prop=extracts&explaintext=1&redirects=1&titles={encoded_query}"
                )
            }
        };

        Ok((url, nfc_query, lang))
    }

    /// Parses a `MediaWiki` JSON `formatversion=2` response into [`WikipediaResult`].
    pub fn parse_mediawiki_v2_response(
        action: WikipediaAction,
        nfc_query: String,
        lang: String,
        api_url: String,
        payload: &serde_json::Value,
    ) -> WikipediaResult {
        let envelope: MediaWikiApiV2Envelope = match serde_json::from_value(payload.clone()) {
            Ok(env) => env,
            Err(err) => {
                tracing::debug!(error = %err, "Failed deserializing MediaWikiApiV2Envelope");
                MediaWikiApiV2Envelope::default()
            }
        };
        let mut search_hits = Vec::new();
        let mut sections = Vec::new();
        let mut content = None;
        let mut canonical_url = None;

        match action {
            WikipediaAction::Search => {
                if let Some(query_block) = envelope.query {
                    for mut hit in query_block.search {
                        hit.snippet = strip_html_tags(&hit.snippet);
                        search_hits.push(hit);
                    }
                }
            }
            WikipediaAction::Summary | WikipediaAction::FullArticle => {
                if let Some(page) = envelope.query.and_then(|q| q.pages.into_iter().next()) {
                    let title = page.title.as_deref().unwrap_or(&nfc_query);
                    let slug = url_encode_component(&title.replace(' ', "_"));
                    canonical_url = Some(format!("https://{lang}.wikipedia.org/wiki/{slug}"));
                    content = page.extract;
                }
            }
            WikipediaAction::Outline => {
                if let Some(parse_block) = envelope.parse {
                    sections = parse_block.sections;
                }
            }
            WikipediaAction::Section => {
                content = envelope
                    .parse
                    .and_then(|p| p.wikitext)
                    .map(MediaWikiWikitextValue::into_string);
            }
        }

        WikipediaResult {
            action,
            query: nfc_query,
            lang,
            api_url,
            canonical_url,
            search_hits,
            sections,
            content,
        }
    }

    /// Fetches the `MediaWiki` Action API v2 JSON payload for `api_url` (`L126.A.1`).
    ///
    /// # Errors
    /// Returns [`ToolError`] if the network transport fails or returns non-JSON content.
    pub async fn fetch_json(&self, api_url: &str) -> Result<serde_json::Value, ToolError> {
        if let Some(transport) = &self.transport {
            return transport(api_url, WIKIPEDIA_API_USER_AGENT).await;
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let fetcher = super::http::HttpFetchTool::new();
            let mut headers = std::collections::BTreeMap::new();
            headers.insert(
                HEADER_API_USER_AGENT.to_owned(),
                super::MemoryValue::Text(WIKIPEDIA_API_USER_AGENT.to_owned()),
            );
            headers.insert(
                HEADER_USER_AGENT.to_owned(),
                super::MemoryValue::Text(WIKIPEDIA_API_USER_AGENT.to_owned()),
            );
            let typed_fetch_args = super::http::HttpFetchArgs {
                url: api_url.to_owned(),
                headers: Some(headers),
                max_bytes: Some(1024 * 1024 * 10),
            };
            let fetch_args =
                serde_json::to_value(&typed_fetch_args).map_err(|err| ToolError::Internal {
                    name: self.name().clone(),
                    message: format!("failed serializing HttpFetchArgs: {err}"),
                })?;
            let fetch_res = fetcher.execute(&fetch_args).await?;
            let parsed_fetch = {
                #[derive(serde::Deserialize)]
                struct HttpFetchContentEnvelope {
                    content: String,
                }
                serde_json::from_value::<HttpFetchContentEnvelope>(fetch_res).map_err(|err| {
                    ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!(
                            "missing content field in MediaWiki HttpFetchResult: {err}"
                        ),
                    }
                })?
            };
            serde_json::from_str::<serde_json::Value>(&parsed_fetch.content).map_err(|err| {
                ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("invalid MediaWiki JSON v2 response: {err}"),
                }
            })
        }
        #[cfg(target_arch = "wasm32")]
        {
            let req_tool = super::http::HttpRequestTool::new();
            let mut headers = std::collections::BTreeMap::new();
            headers.insert(
                HEADER_API_USER_AGENT.to_owned(),
                WIKIPEDIA_API_USER_AGENT.to_owned(),
            );
            headers.insert(
                HEADER_USER_AGENT.to_owned(),
                WIKIPEDIA_API_USER_AGENT.to_owned(),
            );
            let typed_req = super::http::HttpRequestArgs {
                url: api_url.to_owned(),
                method: super::http::HttpMethod::Get,
                headers,
                query_params: std::collections::BTreeMap::new(),
                body: None,
                response_format: super::http::ResponseFormat::Json,
                save_path: None,
            };
            let req_args = serde_json::to_value(&typed_req).map_err(|err| ToolError::Internal {
                name: self.name().clone(),
                message: format!("failed serializing HttpRequestArgs: {err}"),
            })?;
            let resp_val = req_tool.execute(&req_args).await?;
            let resp: super::http::HttpRequestResult =
                serde_json::from_value(resp_val).map_err(|err| ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("invalid wasm32 HttpRequestResult: {err}"),
                })?;
            if let Some(json_body) = resp.json_body {
                let json_val: serde_json::Value = json_body.into();
                if json_val.as_object().is_some_and(|m| !m.is_empty()) {
                    return Ok(json_val);
                }
            }
            if let Some(text_body) = resp.text_body.as_deref()
                && !text_body.trim().is_empty()
            {
                return serde_json::from_str::<serde_json::Value>(text_body).map_err(|err| {
                    ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!("invalid wasm32 MediaWiki JSON v2 response: {err}"),
                    }
                });
            }
            Err(ToolError::Unavailable {
                name: self.name().clone(),
                detail: format!(
                    "wasm32 Wikipedia fetch for '{api_url}' requires an attached WikipediaHttpTransport or browser HTTP transport"
                ),
            })
        }
    }
}

crate::impl_rust_tool_for!(
    WikipediaTool,
    WikipediaArgs,
    TOOL_NAME_WIKIPEDIA,
    "Query Wikipedia articles, summaries, outlines, and sections.",
    render_tool_wikipedia_description
);

impl Tool for WikipediaTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Network
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move {
            self.spec.validate_args(args)?;
            let parsed_args =
                WikipediaArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!("invalid wikipedia arguments: {err}"),
                })?;

            let (api_url, nfc_query, lang) = Self::build_api_url(&parsed_args)?;
            let raw_json = self.fetch_json(&api_url).await?;

            let result = Self::parse_mediawiki_v2_response(
                parsed_args.action,
                nfc_query,
                lang,
                api_url,
                &raw_json,
            );

            serde_json::to_value(result).map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed serializing WikipediaResult: {err}"),
            })
        })
    }
}

const fn compose_canonical_pair(base: char, combining: char) -> Option<char> {
    match (base, combining) {
        ('a', '\u{0300}') => Some('à'),
        ('a', '\u{0301}') => Some('á'),
        ('a', '\u{0302}') => Some('â'),
        ('a', '\u{0303}') => Some('ã'),
        ('a', '\u{0308}') => Some('ä'),
        ('a', '\u{030A}') => Some('å'),
        ('e', '\u{0300}') => Some('è'),
        ('e', '\u{0301}') => Some('é'),
        ('e', '\u{0302}') => Some('ê'),
        ('e', '\u{0308}') => Some('ë'),
        ('i', '\u{0301}') => Some('í'),
        ('i', '\u{0302}') => Some('î'),
        ('i', '\u{0308}') => Some('ï'),
        ('o', '\u{0301}') => Some('ó'),
        ('o', '\u{0302}') => Some('ô'),
        ('o', '\u{0308}') => Some('ö'),
        ('u', '\u{0301}') => Some('ú'),
        ('u', '\u{0302}') => Some('û'),
        ('u', '\u{0308}') => Some('ü'),
        ('n', '\u{0303}') => Some('ñ'),
        ('c', '\u{0327}') => Some('ç'),
        ('A', '\u{0308}') => Some('Ä'),
        ('E', '\u{0301}') => Some('É'),
        ('O', '\u{0308}') => Some('Ö'),
        ('U', '\u{0308}') => Some('Ü'),
        _ => None,
    }
}

pub(crate) fn url_encode_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(char::from(byte));
            }
            b' ' => out.push_str("%20"),
            _ => {
                out.push('%');
                out.push(hex_upper(byte >> 4));
                out.push(hex_upper(byte & 0x0F));
            }
        }
    }
    out
}

const fn hex_upper(nibble: u8) -> char {
    match nibble & 0x0F {
        0..=9 => (b'0' + (nibble & 0x0F)) as char,
        10..=15 => (b'A' + ((nibble & 0x0F) - 10)) as char,
        _ => '0',
    }
}

fn strip_html_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for ch in input.chars() {
        if ch == '<' {
            in_tag = true;
        } else if ch == '>' {
            in_tag = false;
        } else if !in_tag {
            out.push(ch);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_wikipedia_tool_mediawiki_api_url_nfc_and_v2_parsing() {
        // Verify NFC UTF-8 normalization ('e' + combining acute accent -> 'é')
        let decomposed = "Cafe\u{0301}";
        assert_eq!(WikipediaTool::normalize_nfc_utf8(decomposed), "Café");

        let transport: WikipediaHttpTransport = Arc::new(|url, ua| {
            let url_str = url.to_owned();
            let ua_str = ua.to_owned();
            Box::pin(async move {
                assert!(
                    url_str.contains("format=json&formatversion=2&errorformat=plaintext&origin=*")
                );
                assert_eq!(ua_str, WIKIPEDIA_API_USER_AGENT);
                serde_json::to_value(MediaWikiApiV2Envelope {
                    batchcomplete: Some(true),
                    query: Some(MediaWikiQueryBlock {
                        search: Vec::new(),
                        pages: vec![MediaWikiPageEntry {
                            pageid: Some(12345),
                            ns: Some(0),
                            title: Some("Vulkan".to_owned()),
                            extract: Some(
                                "Vulkan is a low-overhead, cross-platform API for 3D graphics and computing."
                                    .to_owned(),
                            ),
                        }],
                    }),
                    parse: None,
                })
                .map_err(|err| ToolError::Internal {
                    name: ToolName::new(TOOL_NAME_WIKIPEDIA),
                    message: format!("failed serializing MediaWikiApiV2Envelope: {err}"),
                })
            })
        });

        let tool = WikipediaTool::new().with_transport(transport);
        let req_val = serde_json::to_value(WikipediaArgs {
            action: WikipediaAction::Summary,
            query: "Vulkan".to_owned(),
            lang: Some("en".to_owned()),
            section_index: None,
            limit: None,
        })
        .expect("serialize WikipediaArgs");
        let output_val = tool
            .execute(&req_val)
            .await
            .expect("wikipedia summary should succeed");

        let res: WikipediaResult =
            serde_json::from_value(output_val).expect("valid WikipediaResult");
        assert_eq!(res.action, WikipediaAction::Summary);
        assert!(res.api_url.contains("origin=*"));
        assert!(res.api_url.contains("formatversion=2"));
        assert_eq!(
            res.canonical_url.as_deref(),
            Some("https://en.wikipedia.org/wiki/Vulkan")
        );
        assert!(
            res.content
                .as_deref()
                .expect("content should be present")
                .contains("cross-platform API")
        );
    }
}
