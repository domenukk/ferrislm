//! One-line model descriptions extracted from Hugging Face model cards (`README.md`).
//!
//! Model cards are free-form Markdown: YAML front matter, badges, banner images, HTML, tables
//! and headings usually precede the first sentence that actually describes the model. This
//! module skips all of that and returns the first real prose paragraph as plain text, truncated
//! at a sentence (or word) boundary so it fits on a model card.

use crate::{
    client::HubClient,
    enrich_cache::{
        EnrichmentAuthScope, EnrichmentCacheKey, EnrichmentCacheUpdate, FetchedEnrichmentResource,
        PlannedEnrichmentResource, is_cacheable_negative_error, lookup_enrichment,
        record_enrichment,
    },
    error::{HubError, Result},
    types::HubSource,
};

/// Repository-relative path of a Hugging Face model card.
pub const MODEL_CARD_FILE: &str = "README.md";

/// Repository-relative path of a Hugging Face model architecture configuration.
pub(crate) const MODEL_CONFIG_FILE: &str = "config.json";

/// Default cap on discovery rows enriched with `config.json` and `README.md` fetches.
pub const DEFAULT_SUMMARY_ENRICH_LIMIT: usize = 12;

/// Maximum characters of a model card summary.
pub const MODEL_CARD_SUMMARY_MAX_CHARS: usize = 220;

/// Minimum words for a paragraph to count as a description (rejects captions and labels).
pub const MIN_SUMMARY_WORDS: usize = 6;

/// HTTP status returned when a repository has no model card.
const HTTP_NOT_FOUND: u16 = crate::constants::HTTP_STATUS_NOT_FOUND;

/// Ellipsis appended when a summary is truncated mid-sentence.
const ELLIPSIS: char = '\u{2026}';

/// Sentence boundary preferred when truncating.
const SENTENCE_END: &str = ". ";

/// Word boundary used when no sentence boundary fits.
const WORD_SEPARATOR: char = ' ';

/// Leading characters characteristic of CSS selectors rather than prose sentences.
const CSS_SELECTOR_LEADING_CHARS: &[char] = &['.', '#', '@', ':', '*'];

/// CSS pseudo-selector tokens that never open a natural-language model description.
const CSS_PSEUDO_TOKENS: &[&str] = &[
    ":where(", ":is(", ":not(", ":has(", "::", ":hover", ":focus", ":root",
];

/// Minimum ASCII alphabetic length for a token to count as a natural-language prose word.
const MIN_PROSE_WORD_LEN: usize = 2;

/// Opening prefix for HTML `<img>` void tags (stripped completely, including multi-line tags).
const HTML_IMG_OPEN_PREFIX: &str = "<img";

/// HTML tag name for paragraph wrappers whose inner prose is preserved while acting as paragraph boundaries.
const HTML_TAG_PARAGRAPH: &str = "p";

/// HTML tag name for inline images stripped completely without preserving attributes.
const HTML_TAG_IMG: &str = "img";

/// Inline prose HTML tag names whose opening/closing tags are stripped while preserving inner prose.
const INLINE_PROSE_HTML_TAGS: &[&str] = &["p", "b", "strong", "em", "a"];

/// Separator characters characteristic of header navigation link bars (e.g., `"Paper · Code · Blog"`).
const NAV_BAR_SEPARATORS: &[char] = &['·', '•', '|', '│', '｜', '›', '»'];

/// Minimum separator count for a sentence-less line to be rejected as a navigation link bar.
const MIN_NAV_BAR_SEPARATORS: usize = 2;

/// Sentence-terminating punctuation characters distinguishing prose descriptions from link bars.
const SENTENCE_TERMINATORS: &[char] = &['.', '!', '?'];

/// Strongly-typed mapping from a case-insensitive named HTML entity to its decoded character.
struct NamedHtmlEntity {
    entity: &'static str,
    decoded: char,
}

const fn named_entity(entity: &'static str, decoded: char) -> NamedHtmlEntity {
    NamedHtmlEntity { entity, decoded }
}

const MAX_HTML_ENTITY_SCAN_BYTES: usize = 12;
const HTML_NUMERIC_ENTITY_PREFIX: &str = "&#";
const HTML_ENTITY_SUFFIX: char = ';';
const HTML_ENTITY_HEX_PREFIXES: [char; 2] = ['x', 'X'];
const HTML_ENTITY_DECIMAL_RADIX: u32 = 10;
const HTML_ENTITY_HEX_RADIX: u32 = 16;
const EMPTY_STR: &str = "";
const CODE_FENCE_BACKTICK: &str = "```";
const CODE_FENCE_TILDE: &str = "~~~";
const HTML_COMMENT_OPEN: &str = "<!--";
const HTML_COMMENT_CLOSE: &str = "-->";
const HORIZONTAL_RULE_DASH: &str = "---";
const FRONT_MATTER_CLOSE: &str = "\n---";
const HORIZONTAL_RULE_STAR: &str = "***";

/// Common named HTML character entities decoded in a single non-recursive pass.
const NAMED_HTML_ENTITIES: &[NamedHtmlEntity] = &[
    named_entity("&nbsp;", ' '),
    named_entity("&amp;", '&'),
    named_entity("&lt;", '<'),
    named_entity("&gt;", '>'),
    named_entity("&quot;", '"'),
    named_entity("&apos;", '\''),
    named_entity("&middot;", '·'),
    named_entity("&bull;", '•'),
    named_entity("&mdash;", '—'),
    named_entity("&ndash;", '–'),
];

/// Multi-line raw HTML container blocks skipped verbatim during model card summary extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawHtmlBlockKind {
    Style,
    Script,
    Svg,
    Picture,
}

impl RawHtmlBlockKind {
    const ALL: [Self; 4] = [Self::Style, Self::Script, Self::Svg, Self::Picture];

    const fn open_prefix(self) -> &'static str {
        match self {
            Self::Style => "<style",
            Self::Script => "<script",
            Self::Svg => "<svg",
            Self::Picture => "<picture",
        }
    }

    const fn close_tag(self) -> &'static str {
        match self {
            Self::Style => "</style>",
            Self::Script => "</script>",
            Self::Svg => "</svg>",
            Self::Picture => "</picture>",
        }
    }
}

/// Outcome of scanning a single line for `<style>`, `<script>`, `<svg>`, or `<picture>` blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawHtmlLineOutcome {
    None,
    SingleLineBlock,
    EntersBlock(RawHtmlBlockKind),
}

struct ParsedHtmlTag<'a> {
    name: &'a str,
    is_closing: bool,
    byte_len: usize,
}

enum HtmlLineAction {
    Structural,
    Prose {
        text: String,
        opens_paragraph: bool,
        closes_paragraph: bool,
        had_img: bool,
    },
}

fn has_html_tag_name_boundary(lower_line: &str, after_idx: usize) -> bool {
    match lower_line.as_bytes().get(after_idx) {
        None => true,
        Some(&b) => b == b'>' || b == b'/' || b.is_ascii_whitespace(),
    }
}

fn detect_raw_html_block_transition(lower_line: &str) -> RawHtmlLineOutcome {
    for kind in RawHtmlBlockKind::ALL {
        let prefix = kind.open_prefix();
        let mut search_from = 0;
        while let Some(tail) = lower_line.get(search_from..) {
            let Some(offset) = tail.find(prefix) else {
                break;
            };
            let open_pos = search_from + offset;
            let after_idx = open_pos + prefix.len();
            if has_html_tag_name_boundary(lower_line, after_idx) {
                let after_open = lower_line.get(after_idx..).unwrap_or("");
                if after_open.contains(kind.close_tag()) {
                    return RawHtmlLineOutcome::SingleLineBlock;
                }
                if let Some(gt_idx) = after_open.find('>')
                    && after_open
                        .get(..gt_idx)
                        .is_some_and(|attrs| attrs.trim_end().ends_with('/'))
                {
                    return RawHtmlLineOutcome::SingleLineBlock;
                }
                return RawHtmlLineOutcome::EntersBlock(kind);
            }
            search_from = after_idx;
        }
    }
    RawHtmlLineOutcome::None
}

fn starts_unclosed_img_tag(lower_line: &str) -> bool {
    let mut search_from = 0;
    while let Some(tail) = lower_line.get(search_from..) {
        let Some(offset) = tail.find(HTML_IMG_OPEN_PREFIX) else {
            break;
        };
        let open_pos = search_from + offset;
        let after_idx = open_pos + HTML_IMG_OPEN_PREFIX.len();
        if has_html_tag_name_boundary(lower_line, after_idx) {
            let after_open = lower_line.get(after_idx..).unwrap_or("");
            if !after_open.contains('>') {
                return true;
            }
        }
        search_from = after_idx;
    }
    false
}

fn parse_html_tag_at(s: &str) -> Option<ParsedHtmlTag<'_>> {
    let rest = s.strip_prefix('<')?;
    let close_rel = rest.find('>')?;
    let inner = rest.get(..close_rel)?.trim_start();
    let (is_closing, after_slash) = match inner.strip_prefix('/') {
        Some(tail) => (true, tail.trim_start()),
        None => (false, inner),
    };
    let name_len = after_slash
        .bytes()
        .take_while(u8::is_ascii_alphanumeric)
        .count();
    if name_len == 0 {
        return None;
    }
    let boundary_ok = match after_slash.as_bytes().get(name_len) {
        None => true,
        Some(&b) => b == b'/' || b.is_ascii_whitespace(),
    };
    if !boundary_ok {
        return None;
    }
    let name = after_slash.get(..name_len)?;
    Some(ParsedHtmlTag {
        name,
        is_closing,
        byte_len: close_rel + 2,
    })
}

fn clean_inline_html_line(line: &str) -> HtmlLineAction {
    if line.starts_with('<') {
        let Some(tag) = parse_html_tag_at(line) else {
            return HtmlLineAction::Structural;
        };
        let lower_name = tag.name.to_ascii_lowercase();
        if !INLINE_PROSE_HTML_TAGS.contains(&lower_name.as_str()) && lower_name != HTML_TAG_IMG {
            return HtmlLineAction::Structural;
        }
    } else if is_structural_line(line) {
        return HtmlLineAction::Structural;
    }

    let mut out = String::with_capacity(line.len());
    let mut opens_paragraph = false;
    let mut closes_paragraph = false;
    let mut had_img = false;
    let mut seen_non_ws_text = false;
    let mut pos = 0;

    while let Some(tail) = line.get(pos..) {
        if tail.is_empty() {
            break;
        }
        if tail.starts_with('<')
            && let Some(tag) = parse_html_tag_at(tail)
        {
            let lower_name = tag.name.to_ascii_lowercase();
            if lower_name == HTML_TAG_PARAGRAPH {
                if tag.is_closing {
                    closes_paragraph = true;
                } else if !seen_non_ws_text {
                    opens_paragraph = true;
                }
                out.push(' ');
                pos += tag.byte_len;
                continue;
            }
            if lower_name == HTML_TAG_IMG {
                had_img = true;
                out.push(' ');
                pos += tag.byte_len;
                continue;
            }
            if INLINE_PROSE_HTML_TAGS.contains(&lower_name.as_str()) {
                pos += tag.byte_len;
                continue;
            }
            if !seen_non_ws_text {
                return HtmlLineAction::Structural;
            }
        }
        let Some(ch) = tail.chars().next() else {
            break;
        };
        if !ch.is_whitespace() {
            seen_non_ws_text = true;
        }
        out.push(ch);
        pos += ch.len_utf8();
    }

    let trimmed = out.trim();
    if !trimmed.is_empty() && is_structural_line(trimmed) {
        return HtmlLineAction::Structural;
    }
    HtmlLineAction::Prose {
        text: trimmed.to_owned(),
        opens_paragraph,
        closes_paragraph,
        had_img,
    }
}

fn flush_paragraph(paragraph: &mut Vec<String>) -> Option<String> {
    let summary = summarize_paragraph(paragraph);
    paragraph.clear();
    summary
}

/// Returns the first prose paragraph of a model card as plain text, or `None` if the card has no
/// paragraph of at least [`MIN_SUMMARY_WORDS`] words.
#[must_use]
pub fn extract_model_card_summary(readme: &str) -> Option<String> {
    let mut paragraph: Vec<String> = Vec::new();
    let mut in_fence = false;
    let mut in_html_comment = false;
    let mut in_unclosed_img_tag = false;
    let mut active_raw_block: Option<RawHtmlBlockKind> = None;

    for raw in strip_front_matter(readme).lines() {
        let line = raw.trim();
        if line.starts_with(CODE_FENCE_BACKTICK) || line.starts_with(CODE_FENCE_TILDE) {
            in_fence = !in_fence;
            paragraph.clear();
            continue;
        }
        if in_fence {
            continue;
        }
        if in_html_comment {
            in_html_comment = !line.contains(HTML_COMMENT_CLOSE);
            continue;
        }
        if line.starts_with(HTML_COMMENT_OPEN) {
            in_html_comment = !line.contains(HTML_COMMENT_CLOSE);
            continue;
        }
        if in_unclosed_img_tag {
            if line.contains('>') {
                in_unclosed_img_tag = false;
            }
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if let Some(block_kind) = active_raw_block {
            if lower.contains(block_kind.close_tag()) {
                active_raw_block = None;
            }
            continue;
        }
        match detect_raw_html_block_transition(&lower) {
            RawHtmlLineOutcome::SingleLineBlock => {
                if let Some(summary) = flush_paragraph(&mut paragraph) {
                    return Some(summary);
                }
                continue;
            }
            RawHtmlLineOutcome::EntersBlock(kind) => {
                if let Some(summary) = flush_paragraph(&mut paragraph) {
                    return Some(summary);
                }
                active_raw_block = Some(kind);
                continue;
            }
            RawHtmlLineOutcome::None => {}
        }
        if starts_unclosed_img_tag(&lower) {
            if let Some(summary) = flush_paragraph(&mut paragraph) {
                return Some(summary);
            }
            in_unclosed_img_tag = true;
            continue;
        }
        if line.is_empty() {
            if let Some(summary) = flush_paragraph(&mut paragraph) {
                return Some(summary);
            }
            continue;
        }
        match clean_inline_html_line(line) {
            HtmlLineAction::Structural => {
                if let Some(summary) = flush_paragraph(&mut paragraph) {
                    return Some(summary);
                }
            }
            HtmlLineAction::Prose {
                text,
                opens_paragraph,
                closes_paragraph,
                had_img,
            } => {
                if opens_paragraph && let Some(summary) = flush_paragraph(&mut paragraph) {
                    return Some(summary);
                }
                if !text.is_empty() {
                    paragraph.push(text);
                } else if had_img && let Some(summary) = flush_paragraph(&mut paragraph) {
                    return Some(summary);
                }
                if closes_paragraph && let Some(summary) = flush_paragraph(&mut paragraph) {
                    return Some(summary);
                }
            }
        }
    }
    summarize_paragraph(&paragraph)
}

struct RepoEnrichmentPlan {
    idx: usize,
    cache_key: EnrichmentCacheKey,
    source: HubSource,
    config_json: PlannedEnrichmentResource<Vec<u8>>,
    card_summary: PlannedEnrichmentResource<String>,
    repo_tree: PlannedEnrichmentResource<Vec<crate::types::RepoTreeEntry>>,
}

struct SummaryEnrichmentOutcome {
    idx: usize,
    cfg_bytes: Option<Vec<u8>>,
    card_desc: Option<String>,
    tree_entries: Option<Vec<crate::types::RepoTreeEntry>>,
}

fn plan_summary_enrichment(
    idx: usize,
    summary: &crate::search::HubModelSummary,
    provider: &crate::types::HubProvider,
    auth_scope: EnrichmentAuthScope,
) -> Option<RepoEnrichmentPlan> {
    let skip_gated = summary.is_gated() && auth_scope == EnrichmentAuthScope::Anonymous;
    let skip_cfg_by_repo = skip_gated
        || crate::ranking::is_strata_pack_summary(summary)
        || crate::search_wire::is_gguf_only_summary(summary)
        || summary.repo_access.config_json.is_known_absent();
    let want_cfg = !skip_cfg_by_repo
        && (summary.context_length().is_none() || summary.quantization_hint.is_none());
    let want_card = !skip_gated
        && !summary.repo_access.readme_md.is_known_absent()
        && summary.card_summary().is_none();
    let want_tree = !skip_gated && crate::search_wire::summary_needs_gguf_tree_sizing(summary);
    if !want_cfg && !want_card && !want_tree {
        return None;
    }

    let repo_id = match crate::types::RepoId::parse(&summary.repo_id) {
        Ok(id) => id,
        Err(err) => {
            tracing::debug!(
                repo = %summary.repo_id,
                error = %err,
                "skipping invalid repo_id in summary enrichment"
            );
            return None;
        }
    };
    let cache_key = EnrichmentCacheKey::new(provider.base_url(), &summary.repo_id, auth_scope);
    let cached = lookup_enrichment(&cache_key);
    let config_json = PlannedEnrichmentResource::from_cache_slot(
        want_cfg,
        cached.as_ref().map(|entry| &entry.config_json),
    );
    let card_summary = PlannedEnrichmentResource::from_cache_slot(
        want_card,
        cached.as_ref().map(|entry| &entry.card_summary),
    );
    let repo_tree = PlannedEnrichmentResource::from_cache_slot(
        want_tree,
        cached.as_ref().map(|entry| &entry.repo_tree),
    );
    if config_json.is_skip() && card_summary.is_skip() && repo_tree.is_skip() {
        return None;
    }

    Some(RepoEnrichmentPlan {
        idx,
        cache_key,
        source: HubSource::new(provider.clone(), repo_id, crate::types::Revision::default()),
        config_json,
        card_summary,
        repo_tree,
    })
}

impl HubClient {
    /// Downloads `README.md` for `source` and returns its [`extract_model_card_summary`].
    ///
    /// Repositories without a model card yield `Ok(None)`.
    ///
    /// # Errors
    /// Returns [`HubError`] on offline mode, authentication, network or non-404 HTTP failures.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "HubTransport BoxFuture is !Send on single-threaded wasm32"
        )
    )]
    pub async fn fetch_model_card_summary(&self, source: &HubSource) -> Result<Option<String>> {
        match self.resolve(source, MODEL_CARD_FILE).await {
            Ok(bytes) => Ok(extract_model_card_summary(&String::from_utf8_lossy(&bytes))),
            Err(HubError::Http {
                status: HTTP_NOT_FOUND,
                ..
            }) => Ok(None),
            Err(err) => Err(err),
        }
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "HubTransport BoxFuture is !Send on single-threaded wasm32"
        )
    )]
    async fn execute_repo_enrichment(&self, plan: RepoEnrichmentPlan) -> SummaryEnrichmentOutcome {
        let cfg_fut = async {
            match plan.config_json {
                PlannedEnrichmentResource::Skip => FetchedEnrichmentResource::None,
                PlannedEnrichmentResource::Cached(bytes) => {
                    FetchedEnrichmentResource::Cached(bytes)
                }
                PlannedEnrichmentResource::Fetch => {
                    match self.resolve(&plan.source, MODEL_CONFIG_FILE).await {
                        Ok(bytes) => FetchedEnrichmentResource::Fetched(bytes),
                        Err(err) => {
                            tracing::debug!(
                                repo = %plan.source.repo_id,
                                error = %err,
                                "optional config.json enrichment skipped"
                            );
                            if is_cacheable_negative_error(&err) {
                                FetchedEnrichmentResource::Negative
                            } else {
                                FetchedEnrichmentResource::None
                            }
                        }
                    }
                }
            }
        };
        let card_fut = async {
            match plan.card_summary {
                PlannedEnrichmentResource::Skip => FetchedEnrichmentResource::None,
                PlannedEnrichmentResource::Cached(desc) => FetchedEnrichmentResource::Cached(desc),
                PlannedEnrichmentResource::Fetch => {
                    match self.fetch_model_card_summary(&plan.source).await {
                        Ok(Some(summary)) => FetchedEnrichmentResource::Fetched(summary),
                        Ok(None) => FetchedEnrichmentResource::Negative,
                        Err(err) => {
                            tracing::debug!(
                                repo = %plan.source.repo_id,
                                error = %err,
                                "optional README.md summary enrichment skipped"
                            );
                            if is_cacheable_negative_error(&err) {
                                FetchedEnrichmentResource::Negative
                            } else {
                                FetchedEnrichmentResource::None
                            }
                        }
                    }
                }
            }
        };
        let tree_fut = async {
            match plan.repo_tree {
                PlannedEnrichmentResource::Skip => FetchedEnrichmentResource::None,
                PlannedEnrichmentResource::Cached(entries) => {
                    FetchedEnrichmentResource::Cached(entries)
                }
                PlannedEnrichmentResource::Fetch => {
                    match self.list_repo_files(&plan.source).await {
                        Ok(entries) => FetchedEnrichmentResource::Fetched(entries),
                        Err(err) => {
                            tracing::debug!(
                                repo = %plan.source.repo_id,
                                error = %err,
                                "optional GGUF tree sizing enrichment skipped"
                            );
                            if is_cacheable_negative_error(&err) {
                                FetchedEnrichmentResource::Negative
                            } else {
                                FetchedEnrichmentResource::None
                            }
                        }
                    }
                }
            }
        };

        let (cfg_res, card_res, tree_res) =
            futures::future::join3(cfg_fut, card_fut, tree_fut).await;
        let cache_update = EnrichmentCacheUpdate {
            config_json: cfg_res.cache_update(),
            card_summary: card_res.cache_update(),
            repo_tree: tree_res.cache_update(),
        };
        record_enrichment(plan.cache_key, cache_update);
        SummaryEnrichmentOutcome {
            idx: plan.idx,
            cfg_bytes: cfg_res.into_value(),
            card_desc: card_res.into_value(),
            tree_entries: tree_res.into_value(),
        }
    }

    /// Best-effort concurrent metadata enrichment for up to `max_items` discovery summaries,
    /// populating context length / architecture / quantization from `config.json`, exact selected
    /// GGUF shard sizing from `/tree/main?recursive=true`, and a concise one-line model description
    /// from `README.md` whenever omitted by `/api/models`.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "HubTransport BoxFuture is !Send on single-threaded wasm32"
        )
    )]
    pub async fn enrich_summaries(
        &self,
        summaries: &mut [crate::search::HubModelSummary],
        max_items: usize,
    ) {
        if self.config().offline || max_items == 0 || summaries.is_empty() {
            return;
        }
        let provider = crate::types::HubProvider::from_endpoint_override(
            self.config().endpoint_override.as_deref(),
        );
        let auth_scope = EnrichmentAuthScope::from_has_token(self.config().hub_token().is_some());
        let jobs = summaries
            .iter()
            .take(max_items)
            .enumerate()
            .filter_map(|(idx, s)| plan_summary_enrichment(idx, s, &provider, auth_scope))
            .map(|plan| self.execute_repo_enrichment(plan));
        let outcomes = futures::future::join_all(jobs).await;
        for outcome in outcomes {
            let Some(summary) = summaries.get_mut(outcome.idx) else {
                continue;
            };
            if let Some(bytes) = outcome.cfg_bytes {
                crate::search_wire::enrich_summary_from_config_json(summary, &bytes);
            }
            if let Some(entries) = outcome.tree_entries {
                crate::search_wire::enrich_summary_from_repo_tree(summary, &entries);
            }
            if let Some(desc) = outcome.card_desc {
                let clean = desc.split_whitespace().collect::<Vec<_>>().join(" ");
                if !clean.is_empty() {
                    crate::model_meta::push_unique_prefixed_tag(
                        &mut summary.tags,
                        crate::model_meta::TAG_PREFIX_CARD_SUMMARY,
                        &clean,
                    );
                }
            }
        }
    }
}

/// Removes a leading `---` YAML front matter block.
fn strip_front_matter(readme: &str) -> &str {
    let trimmed = readme.trim_start_matches('\u{feff}').trim_start();
    let Some(rest) = trimmed.strip_prefix(HORIZONTAL_RULE_DASH) else {
        return trimmed;
    };
    rest.find(FRONT_MATTER_CLOSE)
        .and_then(|end| rest.get(end + FRONT_MATTER_CLOSE.len()..))
        .unwrap_or(trimmed)
}

/// Lines that never belong to a descriptive paragraph: headings, tables, block HTML, images,
/// list items, block quotes, horizontal rules, and CSS declaration rules.
fn is_structural_line(line: &str) -> bool {
    const PREFIXES: [&str; 11] = [
        "#",
        "|",
        "<",
        ">",
        "![",
        "- ",
        "* ",
        "+ ",
        "===",
        HORIZONTAL_RULE_DASH,
        HORIZONTAL_RULE_STAR,
    ];
    PREFIXES.iter().any(|prefix| line.starts_with(prefix))
        || is_ordered_list_item(line)
        || is_css_rule_line(line)
}

fn is_prose_word_token(token: &str) -> bool {
    let trimmed = token.trim_matches(|c: char| matches!(c, '.' | '!' | '?'));
    trimmed.len() >= MIN_PROSE_WORD_LEN
        && trimmed
            .chars()
            .all(|c| c.is_ascii_alphabetic() || c == '-' || c == '\'')
        && trimmed.chars().any(|c| c.is_ascii_alphabetic())
}

/// Rejects CSS-rule-like lines containing `{` + `:` + `}` without natural sentence prose.
fn is_css_rule_line(line: &str) -> bool {
    let Some(open) = line.find('{') else {
        return false;
    };
    let Some(close) = line.rfind('}') else {
        return false;
    };
    if close <= open {
        return false;
    }
    let inside = line.get(open + 1..close).unwrap_or("");
    if !inside.contains(':') {
        return false;
    }
    let before = line.get(..open).unwrap_or("").trim();
    if before
        .chars()
        .next()
        .is_some_and(|ch| CSS_SELECTOR_LEADING_CHARS.contains(&ch))
    {
        return true;
    }
    let lower_before = before.to_ascii_lowercase();
    if CSS_PSEUDO_TOKENS
        .iter()
        .any(|tok| lower_before.contains(tok))
    {
        return true;
    }
    let after = line.get(close + 1..).unwrap_or("").trim();
    let prose_words = before
        .split_whitespace()
        .chain(after.split_whitespace())
        .filter(|tok| is_prose_word_token(tok))
        .count();
    prose_words < MIN_SUMMARY_WORDS
}

fn is_ordered_list_item(line: &str) -> bool {
    let digits = line.bytes().take_while(u8::is_ascii_digit).count();
    digits > 0 && matches!(line.as_bytes().get(digits), Some(b'.' | b')'))
}

/// Decodes common named and numeric (`&#NNN;` / `&#xHHH;`) HTML entities in a single
/// zero-lowercase-allocation pass.
#[must_use]
pub fn decode_html_entities(text: &str) -> String {
    if !text.contains('&') {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some((plain, from_amp)) = rest.find('&').and_then(|i| rest.split_at_checked(i)) {
        out.push_str(plain);
        let scan_end = truncate_entity_window(from_amp, MAX_HTML_ENTITY_SCAN_BYTES);
        let (decoded, advance) = scan_end
            .find(HTML_ENTITY_SUFFIX)
            .and_then(|semi| {
                from_amp
                    .get(..semi + 1)
                    .and_then(decode_single_html_entity)
                    .map(|ch| (ch, semi + 1))
            })
            .unwrap_or(('&', 1));
        out.push(decoded);
        rest = match from_amp.get(advance..) {
            Some(tail) => tail,
            None => EMPTY_STR,
        };
    }
    out.push_str(rest);
    out
}

fn truncate_entity_window(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    match s.get(..end) {
        Some(prefix) => prefix,
        None => EMPTY_STR,
    }
}

fn decode_single_html_entity(entity: &str) -> Option<char> {
    if let Some(entry) = NAMED_HTML_ENTITIES
        .iter()
        .find(|entry| entity.eq_ignore_ascii_case(entry.entity))
    {
        return Some(entry.decoded);
    }
    let num = entity
        .strip_prefix(HTML_NUMERIC_ENTITY_PREFIX)?
        .strip_suffix(HTML_ENTITY_SUFFIX)?;
    let (digits, radix) = num
        .strip_prefix(HTML_ENTITY_HEX_PREFIXES)
        .map_or((num, HTML_ENTITY_DECIMAL_RADIX), |hex_digits| {
            (hex_digits, HTML_ENTITY_HEX_RADIX)
        });
    match u32::from_str_radix(digits, radix) {
        Ok(cp) => (cp != 0).then(|| char::from_u32(cp)).flatten(),
        Err(err) => {
            tracing::trace!(entity, error = %err, "ignoring invalid numeric HTML entity");
            None
        }
    }
}

/// Returns `true` when `text` looks like a header navigation bar (`"Quality · Speed · Blog"` or
/// `"Website | Whitepaper | GitHub"`) rather than a descriptive sentence.
fn is_navigation_link_bar(text: &str) -> bool {
    let sep_count = text
        .chars()
        .filter(|ch| NAV_BAR_SEPARATORS.contains(ch))
        .count();
    if sep_count < MIN_NAV_BAR_SEPARATORS {
        return false;
    }
    let has_sentence_end = text.contains(SENTENCE_END)
        || text
            .chars()
            .last()
            .is_some_and(|ch| SENTENCE_TERMINATORS.contains(&ch));
    !has_sentence_end
}

fn summarize_paragraph(lines: &[String]) -> Option<String> {
    if lines.is_empty() {
        return None;
    }
    let plain = decode_html_entities(&strip_inline_markdown(&lines.join(" ")));
    let text = plain.split_whitespace().collect::<Vec<_>>().join(" ");
    if is_navigation_link_bar(&text) {
        return None;
    }
    (text.split(' ').count() >= MIN_SUMMARY_WORDS).then(|| truncate_summary(&text))
}

/// Converts inline Markdown to plain text: drops images and HTML tags, keeps link labels, and
/// removes emphasis / code markers (single `_` is kept so identifiers like `bailing_moe` survive).
fn strip_inline_markdown(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while let Some(&c) = chars.get(i) {
        match c {
            '!' if chars.get(i + 1) == Some(&'[') => {
                if let Some(link) = parse_link(&chars, i + 1) {
                    i = link.end;
                    continue;
                }
            }
            '[' => {
                if let Some(link) = parse_link(&chars, i) {
                    // `parse_link` guarantees `i < label_end <= chars.len()`.
                    if let Some(label_chars) = chars.get(i + 1..link.label_end) {
                        let label: String = label_chars.iter().collect();
                        out.push_str(&strip_inline_markdown(&label));
                    }
                    i = link.end;
                    continue;
                }
            }
            '<' => {
                if let Some(close) = chars
                    .get(i..)
                    .and_then(|rest| rest.iter().position(|&ch| ch == '>'))
                {
                    i += close + 1;
                    continue;
                }
            }
            '*' | '`' => {
                i += 1;
                continue;
            }
            '_' if chars.get(i + 1) == Some(&'_') => {
                i += 2;
                continue;
            }
            _ => {}
        }
        out.push(c);
        i += 1;
    }
    let trimmed = out.trim();
    if trimmed.len() > 2 && trimmed.starts_with('_') && trimmed.ends_with('_') {
        trimmed.trim_matches('_').trim().to_owned()
    } else {
        out
    }
}

/// Character offsets of an inline `[label](target)` link starting at `open`.
struct InlineLink {
    /// Index of the `]` closing the label.
    label_end: usize,
    /// Index just past the `)` closing the target.
    end: usize,
}

fn parse_link(chars: &[char], open: usize) -> Option<InlineLink> {
    let label_end = matching_close(chars, open, '[', ']')?;
    if chars.get(label_end + 1) != Some(&'(') {
        return None;
    }
    let target_end = matching_close(chars, label_end + 1, '(', ')')?;
    Some(InlineLink {
        label_end,
        end: target_end + 1,
    })
}

fn matching_close(chars: &[char], open: usize, open_ch: char, close_ch: char) -> Option<usize> {
    let mut depth = 0_usize;
    for (offset, &ch) in chars.get(open..)?.iter().enumerate() {
        if ch == open_ch {
            depth += 1;
        } else if ch == close_ch {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(open + offset);
            }
        }
    }
    None
}

/// Truncates to [`MODEL_CARD_SUMMARY_MAX_CHARS`], preferring the last full sentence, then the
/// last whole word followed by an ellipsis.
fn truncate_summary(text: &str) -> String {
    if text.chars().count() <= MODEL_CARD_SUMMARY_MAX_CHARS {
        return text.to_owned();
    }
    let head: String = text.chars().take(MODEL_CARD_SUMMARY_MAX_CHARS).collect();
    if let Some(sentence) = head.rfind(SENTENCE_END).and_then(|end| head.get(..=end)) {
        return sentence.to_owned();
    }
    let cut = head.rfind(WORD_SEPARATOR).unwrap_or(head.len());
    let mut truncated = head
        .get(..cut)
        .unwrap_or(&head)
        .trim_end_matches(|c: char| c.is_ascii_punctuation())
        .to_owned();
    truncated.push(ELLIPSIS);
    truncated
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skips_front_matter_badges_headings_and_html() {
        let readme = "---\nlicense: apache-2.0\ntags:\n- text-generation\n---\n\n\
            # Qwen3.5\n\n\
            [![Badge](https://img.shields.io/x.svg)](https://hf.co)\n\
            <p align=\"center\"><img src=\"banner.png\"/></p>\n\n\
            ![banner](banner.png)\n\n\
            ## Model Summary\n\n\
            Qwen3.5 is a family of **compact** language models available in\n\
            three sizes: 0.8B, 2B, and 4B parameters.\n\n\
            More text later.";
        assert_eq!(
            extract_model_card_summary(readme).as_deref(),
            Some(
                "Qwen3.5 is a family of compact language models available in three sizes: 0.8B, \
                 2B, and 4B parameters."
            )
        );
    }

    #[test]
    fn keeps_link_labels_and_identifiers() {
        let readme = "Lumen is a [Mixture-of-Experts](https://arxiv.org/x) `bailing_moe` model \
                      tuned for __on-device__ inference.";
        assert_eq!(
            extract_model_card_summary(readme).as_deref(),
            Some("Lumen is a Mixture-of-Experts bailing_moe model tuned for on-device inference.")
        );
    }

    #[test]
    fn ignores_code_fences_lists_tables_and_short_captions() {
        let readme = "```python\nprint('this is not a description at all')\n```\n\n\
                      - bullet point that is long enough to count as words\n\n\
                      | a | b |\n|---|---|\n\n\
                      Short caption here.\n\n\
                      1. ordered item that is also long enough to count\n\n\
                      <!-- hidden\nmulti-line comment with plenty of words -->\n\n\
                      This is the real description of the model checkpoint.";
        assert_eq!(
            extract_model_card_summary(readme).as_deref(),
            Some("This is the real description of the model checkpoint.")
        );
    }

    #[test]
    fn returns_none_without_prose() {
        assert_eq!(extract_model_card_summary(""), None);
        assert_eq!(
            extract_model_card_summary("---\nlicense: mit\n---\n# Title\n![img](x.png)"),
            None
        );
    }

    #[test]
    fn truncates_at_sentence_then_word_boundary() {
        let sentence = "This model is great. ";
        let long_sentences = sentence.repeat(20);
        let summary = extract_model_card_summary(&long_sentences)
            .expect("repeated sentences form a prose paragraph");
        assert!(summary.ends_with("great."));
        assert!(summary.chars().count() <= MODEL_CARD_SUMMARY_MAX_CHARS);

        let long_words = "word ".repeat(100);
        let summary =
            extract_model_card_summary(&long_words).expect("repeated words form a prose paragraph");
        assert!(summary.ends_with(ELLIPSIS));
        assert!(summary.chars().count() <= MODEL_CARD_SUMMARY_MAX_CHARS + 1);
    }

    #[test]
    fn skips_style_script_svg_blocks_and_css_rule_lines() {
        let edge0_readme = "<style>\n.edge0-card :where(p,span,small,strong,b,summary,div,nav,li,td,th) {font-family:inherit; color:#111; margin: 0; padding: 0; line-height: 1.5;}\n</style>\n\nEdge0-145B is a sparse latent Mixture-of-Experts model.";
        assert_eq!(
            extract_model_card_summary(edge0_readme).as_deref(),
            Some("Edge0-145B is a sparse latent Mixture-of-Experts model.")
        );

        let bare_css = ".model-card :where(p, span, small, strong, b, summary, div) { font-family: inherit; color: #111; }\n\n\
            Edge0-145B is a sparse latent Mixture-of-Experts model.";
        assert_eq!(
            extract_model_card_summary(bare_css).as_deref(),
            Some("Edge0-145B is a sparse latent Mixture-of-Experts model.")
        );

        let mixed_blocks = "<STYLE type=\"text/css\">.x { color: red; }</STYLE>\n\
            <script>\nconst cardTitle = 'not model card prose at all here';\n</script>\n\
            <svg viewBox=\"0 0 100 100\">\n<text>Some SVG banner text with enough words</text>\n</svg>\n\
            <svg width=\"16\" height=\"16\" />\n\
            .unwrapped-selector :where(p, div) { font-family: inherit; margin: 0; }\n\n\
            This model supports structured JSON tool calls like {\"role\": \"assistant\"} out of the box.";
        assert_eq!(
            extract_model_card_summary(mixed_blocks).as_deref(),
            Some(
                "This model supports structured JSON tool calls like {\"role\": \"assistant\"} out of the box."
            )
        );
    }

    #[test]
    fn preserves_inline_prose_html_tags_and_multiline_p_while_stripping_picture_and_img() {
        let edge0_multiline_p = "<style>.edge0 { color: #111; }</style>\n\
            <picture>\n\
              <source media=\"(prefers-color-scheme: dark)\" srcset=\"dark.svg\">\n\
              <img alt=\"Banner logo with plenty of words that must be stripped\" src=\"light.svg\">\n\
            </picture>\n\
            <img\n\
              src=\"hero.png\"\n\
              alt=\"Multi-line hero image description that must never become summary\"\n\
            />\n\
            <p align=\"center\"><a href=\"https://hf.co\"><img src=\"badge.svg\"/></a></p>\n\
            <p align=\"left\"><b>Edge0-145B</b> is a <em>sparse latent</em> <a href=\"https://edge0.ai\"><strong>Mixture-of-Experts</strong></a> model\n\
            built for fast local inference on everyday phones and workstations.</p>";
        assert_eq!(
            extract_model_card_summary(edge0_multiline_p).as_deref(),
            Some(
                "Edge0-145B is a sparse latent Mixture-of-Experts model built for fast local inference on everyday phones and workstations."
            )
        );

        let block_tags_stay_structural = "<pre>print('this code block line has plenty of words inside pre')</pre>\n\
            <aside>Sidebar disclaimer text with plenty of words inside aside</aside>\n\
            <h1>Model Title With Many Words Inside Heading</h1>\n\
            <strong>Inkling-2-Mini</strong> is a looped transformer checkpoint for long-context reasoning.";
        assert_eq!(
            extract_model_card_summary(block_tags_stay_structural).as_deref(),
            Some("Inkling-2-Mini is a looped transformer checkpoint for long-context reasoning.")
        );
    }

    #[test]
    fn skips_navigation_link_bars_and_decodes_html_entities() {
        let nav_bar_readme = "<p align=\"center\"><a href=\"#q\">Quality</a> &middot; \
            <a href=\"#s\">Speed</a> &middot; <a href=\"#a\">Architecture</a> &middot; \
            <a href=\"#qs\">Quick start</a></p>\n\n\
            Prism ML Website &nbsp;|&nbsp; Whitepaper &nbsp;|&nbsp; GitHub &nbsp;|&nbsp; Discord\n\n\
            Model Garden | Hugging Face | GitHub | Technical Report\n\n\
            Try gpt-oss · Guides · Model card · OpenAI blog\n\n\
            Edge0-145B &amp; Edge0-35B deliver fast &quot;on-device&quot; inference with low&nbsp;memory.";
        assert_eq!(
            extract_model_card_summary(nav_bar_readme).as_deref(),
            Some("Edge0-145B & Edge0-35B deliver fast \"on-device\" inference with low memory.")
        );

        let sentence_with_pipes =
            "Qwen3.5 is an open model family available in 0.8B | 2B | 4B sizes.";
        assert_eq!(
            extract_model_card_summary(sentence_with_pipes).as_deref(),
            Some(sentence_with_pipes)
        );
    }
}
