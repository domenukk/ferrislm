#![forbid(unsafe_code)]
//! Cross-format importer translating Web `flmstate-web-v1` JSON archives into [`FlmStateExportBundle`].

use std::collections::{BTreeMap, HashMap};

use flm_agent::{ContentPart, Message, MessageMeta, Role};
use flm_config::FlmConfig;
use serde::Deserialize;

use super::{
    FLMSTATE_FORMAT_VERSION, FlmStateExportBundle, MAX_DECOMPRESSED_BUNDLE_BYTES,
    StateBundleManifest, compute_section_digests,
    portable_handoff::{
        MAX_EXPORTED_BOX_VFS_FILE_BYTES, MAX_EXPORTED_BOX_VFS_FILES,
        MAX_EXPORTED_BOX_VFS_TOTAL_BYTES, validate_clean_box_vfs_relative_path,
    },
};
use crate::{
    error::ChatError,
    session_state::SessionState,
    tree::{ConversationTree, DEFAULT_CONVERSATION_TITLE, MessageNode},
    types::{
        AttachmentRef, BranchId, ConversationId, MessageId, PresetId, ToolCallTiming,
        TurnExecutionStatus,
    },
};

/// Format tag written by `WebStateBundleCodec.exportBrowserState`.
pub(super) const WEB_FLMSTATE_BUNDLE_FORMAT: &str = "flmstate-web-v1";

#[derive(Debug, Deserialize)]
struct WebBundleEnvelope {
    format: String,
    #[serde(default)]
    options: WebBundleOptions,
    #[serde(default)]
    config: WebBundleConfig,
    #[serde(default)]
    conversation_store: WebBundleConversationStore,
    #[serde(default)]
    workspace_files: WebBundleWorkspaceSection,
    #[serde(default)]
    native_domains: WebBundleNativeDomains,
}

#[derive(Debug, Default, Deserialize)]
struct WebBundleOptions {
    #[serde(default)]
    include_secrets: bool,
}

#[derive(Debug, Default, Deserialize)]
struct WebBundleConfig {
    #[serde(default)]
    toml_text: Option<String>,
    #[serde(default)]
    mcp_json_text: Option<String>,
    #[serde(default)]
    portable_flm_config: Option<FlmConfig>,
}

#[derive(Debug, Default, Deserialize)]
struct WebBundleNativeDomains {
    #[serde(default)]
    scheduled_timers: BTreeMap<String, flm_agent::DurableTimerRecord>,
    #[serde(default)]
    scheduled_scripts: BTreeMap<String, crate::scripts::ScheduledScriptRecord>,
    #[serde(default)]
    permission_grants: Vec<flm_agent::PermissionGrantRecord>,
    #[serde(default)]
    generation_checkpoints: Vec<flm_agent::DurableGenerationCheckpoint>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum WebBundleWorkspaceSection {
    Structured {
        files: BTreeMap<String, String>,
        #[serde(default)]
        dirs: Vec<String>,
    },
    DirsOnly {
        dirs: Vec<String>,
    },
    Flat(BTreeMap<String, String>),
}

impl Default for WebBundleWorkspaceSection {
    fn default() -> Self {
        Self::Flat(BTreeMap::new())
    }
}

#[derive(Debug, Default, Deserialize)]
struct WebBundleConversationStore {
    #[serde(default)]
    conversations: Vec<WebConversationSummaryRow>,
    #[serde(default)]
    trajectories: BTreeMap<String, Vec<WebTrajectoryNodeRow>>,
    #[serde(default)]
    session_state: SessionState,
}

#[derive(Debug, Deserialize)]
struct WebConversationSummaryRow {
    id: String,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    created_at: u64,
    #[serde(default)]
    updated_at: u64,
    #[serde(default)]
    active_branch: Option<String>,
    #[serde(default)]
    preset: Option<String>,
}

#[derive(Debug, Deserialize)]
struct WebTrajectoryNodeRow {
    id: String,
    role: Role,
    #[serde(default)]
    content: Vec<ContentPart>,
    #[serde(default)]
    created_at_secs: Option<u64>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    execution_status: Option<TurnExecutionStatus>,
    #[serde(default)]
    attachments: Vec<AttachmentRef>,
    #[serde(default)]
    tool_timings: Vec<ToolCallTiming>,
}

/// Returns `true` when `bytes` looks like a UTF-8 JSON object rather than a binary `FLMSTATE` frame.
#[must_use]
pub(super) fn looks_like_web_json_bundle(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .copied()
        .find(|b| !b.is_ascii_whitespace())
        .is_some_and(|first| first == b'{')
}

fn decode_web_config(raw: &WebBundleConfig) -> Result<FlmConfig, ChatError> {
    let mut cfg = match raw.toml_text.as_deref() {
        Some(toml_str) if !toml_str.trim().is_empty() => {
            FlmConfig::from_toml(toml_str).map_err(|err| ChatError::InvalidArgument {
                reason: format!("invalid config.toml_text in flmstate-web-v1 archive: {err}"),
            })?
        }
        _ => raw.portable_flm_config.clone().unwrap_or_else(|| {
            tracing::trace!("flmstate-web-v1 omitted portable_flm_config; using default FlmConfig");
            FlmConfig::default()
        }),
    };
    if let Some(ref mcp_raw) = raw.mcp_json_text
        && !mcp_raw.trim().is_empty()
    {
        let imported =
            cfg.mcp
                .import_mcp_json(mcp_raw)
                .map_err(|err| ChatError::InvalidArgument {
                    reason: format!(
                        "invalid config.mcp_json_text in flmstate-web-v1 archive: {err}"
                    ),
                })?;
        tracing::trace!(imported, "imported MCP servers from flmstate-web-v1 bundle");
    }
    Ok(cfg)
}

struct DecodedWebWorkspace {
    files: BTreeMap<String, Vec<u8>>,
    dirs: Vec<String>,
}

fn decode_web_workspace(
    section: WebBundleWorkspaceSection,
) -> Result<DecodedWebWorkspace, ChatError> {
    let (raw_files, raw_dirs) = match section {
        WebBundleWorkspaceSection::Structured { files, dirs } => (files, dirs),
        WebBundleWorkspaceSection::DirsOnly { dirs } => (BTreeMap::new(), dirs),
        WebBundleWorkspaceSection::Flat(files) => (files, Vec::new()),
    };
    if raw_files.len() > MAX_EXPORTED_BOX_VFS_FILES {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "workspace_files entry count {} exceeds maximum {MAX_EXPORTED_BOX_VFS_FILES}",
                raw_files.len()
            ),
        });
    }
    if raw_dirs.len() > MAX_EXPORTED_BOX_VFS_FILES {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "workspace_files.dirs entry count {} exceeds maximum {MAX_EXPORTED_BOX_VFS_FILES}",
                raw_dirs.len()
            ),
        });
    }

    let mut out_files = BTreeMap::new();
    let mut total_bytes = 0usize;
    for (raw_path, content) in raw_files {
        let clean = validate_clean_box_vfs_relative_path(&raw_path)?;
        let raw_bytes = decode_web_file_payload(&content);
        if raw_bytes.len() > MAX_EXPORTED_BOX_VFS_FILE_BYTES {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "workspace_files `{clean}` exceeds maximum {MAX_EXPORTED_BOX_VFS_FILE_BYTES} bytes"
                ),
            });
        }
        total_bytes = total_bytes.saturating_add(raw_bytes.len());
        if total_bytes > MAX_EXPORTED_BOX_VFS_TOTAL_BYTES {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "cumulative workspace_files size {total_bytes} exceeds maximum {MAX_EXPORTED_BOX_VFS_TOTAL_BYTES} bytes"
                ),
            });
        }
        out_files.insert(clean, raw_bytes);
    }

    let mut out_dirs = Vec::with_capacity(raw_dirs.len());
    for raw_dir in raw_dirs {
        let clean_dir = validate_clean_box_vfs_relative_path(&raw_dir)?;
        if !out_dirs.contains(&clean_dir) {
            out_dirs.push(clean_dir);
        }
    }
    out_dirs.sort();
    Ok(DecodedWebWorkspace {
        files: out_files,
        dirs: out_dirs,
    })
}

fn decode_web_file_payload(content: &str) -> Vec<u8> {
    use base64::Engine as _;
    if let Some(rest) = content.strip_prefix("data:")
        && let Some((_mime, b64)) = rest.split_once(";base64,")
    {
        match base64::engine::general_purpose::STANDARD.decode(b64.trim()) {
            Ok(decoded) => return decoded,
            Err(err) => {
                tracing::trace!(error = %err, "flmstate-web-v1 data URL base64 decode failed; preserving raw bytes");
            }
        }
    }
    content.as_bytes().to_vec()
}

fn decode_web_conversations(
    store: WebBundleConversationStore,
) -> (Vec<ConversationTree>, SessionState) {
    let mut trees = Vec::with_capacity(store.conversations.len());
    for row in store.conversations {
        if row.id.trim().is_empty() {
            continue;
        }
        let conv_id = ConversationId::new(&row.id);
        let preset = match row.preset.as_deref() {
            Some(p) if !p.trim().is_empty() => PresetId::new(p),
            _ => PresetId::assistant(),
        };
        let branch_id = match row.active_branch.as_deref() {
            Some(b) if !b.trim().is_empty() => BranchId::new(b),
            _ => BranchId::new("main"),
        };
        let mut tree = ConversationTree::new(conv_id, preset);
        tree.title = row
            .title
            .filter(|t| !t.is_empty())
            .unwrap_or_else(|| DEFAULT_CONVERSATION_TITLE.to_owned());
        tree.created_at = row.created_at;
        tree.updated_at = row.updated_at.max(row.created_at);

        if let Some(raw_nodes) = store.trajectories.get(&row.id) {
            let mut nodes_map: HashMap<MessageId, MessageNode> =
                HashMap::with_capacity(raw_nodes.len());
            let mut prev_id: Option<MessageId> = None;
            for node_row in raw_nodes {
                if node_row.id.trim().is_empty() {
                    continue;
                }
                let msg_id = MessageId::new(&node_row.id);
                if let Some(ref parent_id) = prev_id
                    && let Some(parent_node) = nodes_map.get_mut(parent_id)
                {
                    parent_node.children.push(msg_id.clone());
                } else {
                    tree.root = Some(msg_id.clone());
                }
                let created_secs = node_row.created_at_secs.unwrap_or(tree.created_at);
                let msg = Message {
                    id: msg_id.clone(),
                    role: node_row.role,
                    content: node_row.content.clone(),
                    meta: MessageMeta {
                        created_at: Some(created_secs),
                        model: node_row.model.clone(),
                        parent: prev_id.clone(),
                        ..MessageMeta::default()
                    },
                };
                nodes_map.insert(
                    msg_id.clone(),
                    MessageNode {
                        id: msg_id.clone(),
                        parent: prev_id.clone(),
                        children: Vec::new(),
                        message: msg,
                        branch_id: branch_id.clone(),
                        created_at: created_secs,
                        attachments: node_row.attachments.clone(),
                        execution_status: node_row.execution_status,
                        checkpoint_id: None,
                        model_binding: None,
                        resolved_content_parts: Vec::new(),
                        tool_timings: node_row.tool_timings.clone(),
                    },
                );
                prev_id = Some(msg_id);
            }
            tree.cursor = prev_id;
            tree.nodes = nodes_map;
        }
        trees.push(tree);
    }
    (trees, store.session_state)
}

/// Decodes a Web `flmstate-web-v1` UTF-8 JSON archive into a verified [`FlmStateExportBundle`].
pub(super) fn decode_web_json_state_bundle(
    bytes: &[u8],
    allow_unencrypted_secrets: bool,
) -> Result<FlmStateExportBundle, ChatError> {
    if bytes.len() > MAX_DECOMPRESSED_BUNDLE_BYTES {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "flmstate-web-v1 archive exceeds maximum {MAX_DECOMPRESSED_BUNDLE_BYTES} bytes"
            ),
        });
    }
    let envelope: WebBundleEnvelope =
        serde_json::from_slice(bytes).map_err(|err| ChatError::InvalidArgument {
            reason: format!("invalid .flmstate archive (neither binary FLMSTATE nor flmstate-web-v1 JSON): {err}"),
        })?;
    if envelope.format != WEB_FLMSTATE_BUNDLE_FORMAT {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "unsupported web .flmstate format `{}` (expected `{WEB_FLMSTATE_BUNDLE_FORMAT}`)",
                envelope.format
            ),
        });
    }
    if !allow_unencrypted_secrets && envelope.options.include_secrets {
        return Err(ChatError::InvalidArgument {
            reason: "refusing unencrypted flmstate-web-v1 archive claiming include_secrets=true"
                .to_owned(),
        });
    }

    let config = decode_web_config(&envelope.config)?;
    let DecodedWebWorkspace {
        files: box_vfs_files,
        dirs: box_vfs_dirs,
    } = decode_web_workspace(envelope.workspace_files)?;
    let (conversations, session_state) = decode_web_conversations(envelope.conversation_store);
    let exported_at_unix_ms = crate::scripts::now_unix_ms();

    let mut bundle = FlmStateExportBundle {
        manifest: StateBundleManifest {
            format_version: FLMSTATE_FORMAT_VERSION,
            exported_at_unix_ms,
            source_workspace_root: String::new(),
            section_digests: BTreeMap::new(),
            includes_secrets: envelope.options.include_secrets,
        },
        config,
        conversations,
        events: BTreeMap::new(),
        attachments: BTreeMap::new(),
        scheduled_timers: envelope.native_domains.scheduled_timers,
        scheduled_scripts: envelope.native_domains.scheduled_scripts,
        async_tasks: BTreeMap::new(),
        goal_summaries: BTreeMap::new(),
        permission_grants: envelope.native_domains.permission_grants,
        session_state,
        app_state_snapshot: None,
        workspace_cwd: String::new(),
        box_vfs_files,
        box_vfs_dirs,
        generation_checkpoints: envelope.native_domains.generation_checkpoints,
        pending_approvals: Vec::new(),
        turn_queue: Vec::new(),
        radix_kv_snapshots: BTreeMap::new(),
        pending_tool_handles: BTreeMap::new(),
    };
    bundle.manifest.section_digests = compute_section_digests(&bundle)?;
    Ok(bundle)
}
