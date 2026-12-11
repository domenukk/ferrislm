//! Path layout and strongly-typed document parsing for the sharded [`super::OpfsChatStore`].

use serde::Deserialize;

use super::types::{
    CHAT_STORE_SHARD_EXTENSION, CHAT_STORE_TEMP_SUFFIX, ValidatedConversationId,
    WEB_CHAT_STORE_SCHEMA_VERSION, WEB_CHAT_STORE_SHARDED_SCHEMA_VERSION, WebChatConversationShard,
    WebChatStoreIndex, WebChatStoreSnapshot, WebPersistedConversation,
};
use crate::error::{Result, WebError};

const OPFS_URI_PREFIX: &str = "opfs://";
const OPFS_PATH_SEPARATOR: char = '/';
const INDEX_FILENAME: &str = "index.json";
const LEGACY_FILENAME: &str = "conversations_state.json";
const CONVS_SUBDIR_NAME: &str = "convs";
const ISOLATED_CONVS_SUFFIX: &str = "_convs";

/// Resolved OPFS paths for a sharded [`super::OpfsChatStore`] instance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ChatStorePaths {
    pub(super) index_path: String,
    pub(super) convs_dir: String,
    pub(super) convs_prefix: String,
    pub(super) legacy_path: Option<String>,
    pub(super) location: String,
}

impl ChatStorePaths {
    /// Derives the index path, per-conversation shards directory, optional legacy migration
    /// path, and `opfs://` URI location from `index_path`.
    #[must_use]
    pub(super) fn for_index_path(index_path: &str) -> Self {
        let (parent_dir, leaf_name) = match index_path.rsplit_once(OPFS_PATH_SEPARATOR) {
            Some((parent, leaf)) => (parent, leaf),
            None => ("", index_path),
        };
        let (convs_dir, legacy_path) = if leaf_name == INDEX_FILENAME {
            let convs = if parent_dir.is_empty() {
                CONVS_SUBDIR_NAME.to_owned()
            } else {
                format!("{parent_dir}{OPFS_PATH_SEPARATOR}{CONVS_SUBDIR_NAME}")
            };
            let legacy = if parent_dir.is_empty() {
                LEGACY_FILENAME.to_owned()
            } else {
                format!("{parent_dir}{OPFS_PATH_SEPARATOR}{LEGACY_FILENAME}")
            };
            (convs, Some(legacy))
        } else {
            let stem = match index_path.strip_suffix(CHAT_STORE_SHARD_EXTENSION) {
                Some(stripped) => stripped,
                None => index_path,
            };
            (format!("{stem}{ISOLATED_CONVS_SUFFIX}"), None)
        };
        let convs_prefix = format!("{convs_dir}{OPFS_PATH_SEPARATOR}");
        let location = format!("{OPFS_URI_PREFIX}{index_path}");
        Self {
            index_path: index_path.to_owned(),
            convs_dir,
            convs_prefix,
            legacy_path,
            location,
        }
    }

    /// Returns the OPFS path for a validated conversation shard (`chat/convs/<id>.json`).
    #[must_use]
    pub(super) fn shard_path(&self, id: &ValidatedConversationId) -> String {
        format!("{}{}", self.convs_prefix, id.shard_filename())
    }

    /// Returns the atomic staging `.tmp` path corresponding to `target_path`.
    #[must_use]
    pub(super) fn temp_path(target_path: &str) -> String {
        format!("{target_path}{CHAT_STORE_TEMP_SUFFIX}")
    }
}

/// Strongly-typed schema version probe for distinguishing sharded v2 indexes from legacy v1
/// monolithic snapshots without untyped `serde_json::Value` manipulation.
#[derive(Debug, Deserialize)]
struct SchemaVersionProbe {
    schema_version: u32,
}

/// Parsed representation of the root index file opened by [`super::OpfsChatStore`].
#[derive(Debug)]
pub(super) enum ParsedIndexDocument {
    /// File is empty or contains only ASCII whitespace.
    Empty,
    /// Current sharded v2 index document (`WebChatStoreIndex`).
    Sharded(WebChatStoreIndex),
    /// Legacy v1 monolithic snapshot (`WebChatStoreSnapshot`) requiring migration.
    LegacySnapshot(WebChatStoreSnapshot),
}

/// Validates every conversation ID and key/ID pairing inside `snapshot`.
pub(super) fn validate_snapshot_conversations(
    path: &str,
    snapshot: &WebChatStoreSnapshot,
) -> Result<()> {
    for (key, conv) in &snapshot.conversations {
        let validated = ValidatedConversationId::parse(key)?;
        if validated.as_str() != conv.id {
            return Err(WebError::Opfs(format!(
                "OPFS chat store '{path}' conversation key '{key}' does not match conversation.id '{}'",
                conv.id
            )));
        }
    }
    Ok(())
}

/// Parses an index file that may be empty, a v2 [`WebChatStoreIndex`], or an unmigrated v1
/// [`WebChatStoreSnapshot`].
pub(super) fn parse_index_document(path: &str, raw_bytes: &[u8]) -> Result<ParsedIndexDocument> {
    if raw_bytes.iter().all(u8::is_ascii_whitespace) {
        return Ok(ParsedIndexDocument::Empty);
    }
    let probe = serde_json::from_slice::<SchemaVersionProbe>(raw_bytes).map_err(|err| {
        WebError::Opfs(format!("Malformed JSON in OPFS chat store '{path}': {err}"))
    })?;
    match probe.schema_version {
        WEB_CHAT_STORE_SHARDED_SCHEMA_VERSION => {
            let index = serde_json::from_slice::<WebChatStoreIndex>(raw_bytes).map_err(|err| {
                WebError::Opfs(format!("Malformed JSON in OPFS chat store '{path}': {err}"))
            })?;
            index.validate(path)?;
            Ok(ParsedIndexDocument::Sharded(index))
        }
        WEB_CHAT_STORE_SCHEMA_VERSION => {
            let snapshot =
                serde_json::from_slice::<WebChatStoreSnapshot>(raw_bytes).map_err(|err| {
                    WebError::Opfs(format!("Malformed JSON in OPFS chat store '{path}': {err}"))
                })?;
            validate_snapshot_conversations(path, &snapshot)?;
            Ok(ParsedIndexDocument::LegacySnapshot(snapshot))
        }
        other => Err(WebError::Opfs(format!(
            "Unsupported OPFS chat store schema version {other} in '{path}'"
        ))),
    }
}

/// Parses a legacy v1 `chat/conversations_state.json` snapshot document and validates all
/// conversation identifiers before migration.
pub(super) fn parse_legacy_snapshot_bytes(
    path: &str,
    raw_bytes: &[u8],
) -> Result<WebChatStoreSnapshot> {
    if raw_bytes.iter().all(u8::is_ascii_whitespace) {
        return Ok(WebChatStoreSnapshot::default());
    }
    let snapshot = serde_json::from_slice::<WebChatStoreSnapshot>(raw_bytes).map_err(|err| {
        WebError::Opfs(format!("Malformed JSON in OPFS chat store '{path}': {err}"))
    })?;
    if snapshot.schema_version != WEB_CHAT_STORE_SCHEMA_VERSION {
        return Err(WebError::Opfs(format!(
            "Unsupported legacy OPFS chat store schema version {} in '{path}' (expected {WEB_CHAT_STORE_SCHEMA_VERSION})",
            snapshot.schema_version
        )));
    }
    validate_snapshot_conversations(path, &snapshot)?;
    Ok(snapshot)
}

/// Parses and validates a single per-conversation shard file (`chat/convs/<id>.json`).
pub(super) fn parse_shard_bytes(
    path: &str,
    expected_id: &ValidatedConversationId,
    raw_bytes: &[u8],
) -> Result<WebPersistedConversation> {
    let shard = serde_json::from_slice::<WebChatConversationShard>(raw_bytes).map_err(|err| {
        WebError::Opfs(format!("Malformed JSON in OPFS chat shard '{path}': {err}"))
    })?;
    shard.validate_for(expected_id, path)?;
    Ok(shard.conversation)
}
