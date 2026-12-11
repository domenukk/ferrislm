//! Composer `@mcp:<server>:<uri>` resource attachment and active IDE selection injection (`L131.C.1`).
//!
//! Parses `@mcp:<server>:<uri>` resource mentions in user prompts, resolves their payloads
//! via [`McpResourceResolver`] (or the global [`InMemoryMcpResourceCatalog`]), and formats
//! structured `<mcp_resource>` and `<active_ide_context>` blocks for turn submission.

use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock, RwLock},
};

use serde::{Deserialize, Serialize};

/// Prefix identifying an MCP resource mention inside composer text.
pub const MCP_RESOURCE_MENTION_PREFIX: &str = "@mcp:";

/// Parsed `@mcp:<server>:<uri>` mention from composer input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpResourceMention {
    /// Exact raw token matched (e.g. `"@mcp:docs:mcp://docs/README.md"`).
    pub raw_token: String,
    /// Target MCP server name (e.g. `"docs"`).
    pub server: String,
    /// Target MCP resource URI (e.g. `"mcp://docs/README.md"`).
    pub uri: String,
    /// Start byte offset in the input string.
    pub start_byte: usize,
    /// End byte offset in the input string.
    pub end_byte: usize,
}

/// Resolved MCP resource payload attached to a composer prompt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpResourceAttachment {
    /// MCP server identifier.
    pub server: String,
    /// Resource URI on the MCP server.
    pub uri: String,
    /// MIME type of the resource content (`text/plain`, `text/markdown`, `application/json`, etc.).
    pub mime_type: String,
    /// Text payload of the resource.
    pub content: String,
}

/// Trait implemented by MCP resource catalogs capable of reading `@mcp:<server>:<uri>` URIs.
pub trait McpResourceResolver: Send + Sync {
    /// Read a resource URI from the specified MCP server.
    ///
    /// # Errors
    /// Returns a descriptive error string if the server or resource URI cannot be resolved.
    fn resolve_resource(&self, server: &str, uri: &str) -> Result<McpResourceAttachment, String>;
}

/// Thread-safe in-memory MCP resource catalog for runtime and test registration.
#[derive(Debug, Default)]
pub struct InMemoryMcpResourceCatalog {
    entries: RwLock<BTreeMap<(String, String), McpResourceAttachment>>,
}

impl InMemoryMcpResourceCatalog {
    /// Create an empty resource catalog.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: RwLock::new(BTreeMap::new()),
        }
    }

    /// Register or overwrite an MCP resource payload for `(server, uri)`.
    pub fn upsert_resource(&self, attachment: McpResourceAttachment) {
        match self.entries.write() {
            Ok(mut guard) => {
                guard.insert(
                    (attachment.server.clone(), attachment.uri.clone()),
                    attachment,
                );
            }
            Err(poisoned) => {
                tracing::warn!("InMemoryMcpResourceCatalog write lock poisoned: {poisoned}");
                let mut guard = poisoned.into_inner();
                guard.insert(
                    (attachment.server.clone(), attachment.uri.clone()),
                    attachment,
                );
            }
        }
    }

    /// Return all registered `(server, uri)` pairs for `@mcp:` autocomplete popovers.
    #[must_use]
    pub fn list_mentions(&self) -> Vec<String> {
        let guard = match self.entries.read() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!("InMemoryMcpResourceCatalog read lock poisoned: {poisoned}");
                poisoned.into_inner()
            }
        };
        guard
            .keys()
            .map(|(srv, uri)| format!("{MCP_RESOURCE_MENTION_PREFIX}{srv}:{uri}"))
            .collect()
    }
}

impl McpResourceResolver for InMemoryMcpResourceCatalog {
    fn resolve_resource(&self, server: &str, uri: &str) -> Result<McpResourceAttachment, String> {
        let guard = match self.entries.read() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!("InMemoryMcpResourceCatalog read lock poisoned: {poisoned}");
                poisoned.into_inner()
            }
        };
        guard
            .get(&(server.to_owned(), uri.to_owned()))
            .cloned()
            .ok_or_else(|| format!("MCP resource '{uri}' not found on server '{server}'"))
    }
}

/// Global shared [`InMemoryMcpResourceCatalog`] used by composer `@mcp:` resolution.
#[must_use]
pub fn global_mcp_resource_catalog() -> &'static Arc<InMemoryMcpResourceCatalog> {
    static CATALOG: OnceLock<Arc<InMemoryMcpResourceCatalog>> = OnceLock::new();
    CATALOG.get_or_init(|| Arc::new(InMemoryMcpResourceCatalog::new()))
}

/// Outcome of resolving `@mcp:<server>:<uri>` mentions and optional active IDE context in composer input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComposerResolvedSubmission {
    /// Original raw composer text.
    pub original_text: String,
    /// Expanded prompt containing `<mcp_resource>` and `<active_ide_context>` blocks.
    pub expanded_prompt: String,
    /// Parsed `@mcp:<server>:<uri>` mentions in order of appearance.
    pub mcp_mentions: Vec<McpResourceMention>,
    /// Resolved MCP resource attachments.
    pub mcp_attachments: Vec<McpResourceAttachment>,
    /// Optional `[Active IDE Selection]` chip label attached to the submission.
    pub ide_chip: Option<String>,
}

const fn is_mention_terminator(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, ',' | ';' | ')' | ']' | '}' | '"' | '\'' | '`')
}

/// Parse all `@mcp:<server>:<uri>` mentions from a composer string.
#[must_use]
pub fn parse_mcp_resource_mentions(input: &str) -> Vec<McpResourceMention> {
    let mut mentions = Vec::new();
    let mut search_from = 0usize;

    while search_from < input.len() {
        let slice = &input[search_from..];
        let Some(rel_idx) = slice.find(MCP_RESOURCE_MENTION_PREFIX) else {
            break;
        };
        let start_byte = search_from + rel_idx;
        if start_byte > 0 {
            let prev = input[..start_byte].chars().next_back().unwrap_or(' ');
            if prev.is_alphanumeric() || prev == '_' || prev == '/' {
                search_from = start_byte + MCP_RESOURCE_MENTION_PREFIX.len();
                continue;
            }
        }
        let after_prefix = start_byte + MCP_RESOURCE_MENTION_PREFIX.len();
        let rest = &input[after_prefix..];
        let token_len = rest.find(is_mention_terminator).unwrap_or(rest.len());
        let end_byte = after_prefix + token_len;
        let payload = rest[..token_len].trim_end_matches('.');
        let actual_end = after_prefix + payload.len();

        if let Some(colon_idx) = payload.find(':') {
            let server = payload[..colon_idx].trim();
            let uri = payload[colon_idx + 1..].trim();
            if !server.is_empty() && !uri.is_empty() {
                mentions.push(McpResourceMention {
                    raw_token: input[start_byte..actual_end].to_owned(),
                    server: server.to_owned(),
                    uri: uri.to_owned(),
                    start_byte,
                    end_byte: actual_end,
                });
            }
        }
        search_from = end_byte.max(after_prefix + 1);
    }

    mentions
}

/// Resolve all `@mcp:<server>:<uri>` mentions in `input` using `resolver` and attach them as
/// `<mcp_resource>` XML blocks ahead of the user prompt.
///
/// # Errors
/// Returns an error if any `@mcp:<server>:<uri>` mention fails resolution.
pub fn attach_mcp_resources_to_prompt(
    input: &str,
    resolver: &dyn McpResourceResolver,
) -> Result<ComposerResolvedSubmission, String> {
    attach_mcp_resources_and_ide_context(input, resolver, None)
}

/// Resolve `@mcp:<server>:<uri>` mentions and optionally prepend an active IDE context block.
///
/// # Errors
/// Returns an error if any `@mcp:<server>:<uri>` mention fails resolution.
pub fn attach_mcp_resources_and_ide_context(
    input: &str,
    resolver: &dyn McpResourceResolver,
    ide_chip_and_block: Option<(&str, &str)>,
) -> Result<ComposerResolvedSubmission, String> {
    let mentions = parse_mcp_resource_mentions(input);
    let mut attachments = Vec::with_capacity(mentions.len());
    let mut blocks = Vec::new();

    if let Some((chip, ide_block)) = ide_chip_and_block
        && !ide_block.trim().is_empty()
    {
        blocks.push(format!("<!-- {chip} -->\n{}", ide_block.trim()));
    }

    for mention in &mentions {
        let attachment = resolver.resolve_resource(&mention.server, &mention.uri)?;
        blocks.push(format!(
            "<mcp_resource server=\"{}\" uri=\"{}\" mime_type=\"{}\">\n{}\n</mcp_resource>",
            attachment.server,
            attachment.uri,
            attachment.mime_type,
            attachment.content.trim()
        ));
        attachments.push(attachment);
    }

    let expanded_prompt = if blocks.is_empty() {
        input.to_owned()
    } else {
        format!("{}\n\n{input}", blocks.join("\n\n"))
    };

    Ok(ComposerResolvedSubmission {
        original_text: input.to_owned(),
        expanded_prompt,
        mcp_mentions: mentions,
        mcp_attachments: attachments,
        ide_chip: ide_chip_and_block.map(|(chip, _)| chip.to_owned()),
    })
}

/// Resolve composer input against [`global_mcp_resource_catalog`] and optional IDE selection context.
///
/// # Errors
/// Returns an error if any referenced `@mcp:<server>:<uri>` resource is missing.
pub fn resolve_composer_submission_with_global_mcp(
    input: &str,
    ide_chip_and_block: Option<(&str, &str)>,
) -> Result<ComposerResolvedSubmission, String> {
    attach_mcp_resources_and_ide_context(
        input,
        global_mcp_resource_catalog().as_ref(),
        ide_chip_and_block,
    )
}
