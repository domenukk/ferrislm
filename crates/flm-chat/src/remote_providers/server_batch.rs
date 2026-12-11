#![forbid(unsafe_code)]
//! Remote / Cloud Server Batch Coalescer & Prefix-Warming Coordinator (`RemoteServerBatchCoalescer`).

use std::collections::BTreeMap;

use flm_agent::Message;
use serde::{Deserialize, Serialize};

/// Header carrying the 64-bit hex hash of the shared message prefix across a coalesced batch.
pub const HEADER_FLM_PREFIX_GROUP: &str = "x-flm-prefix-group";

/// Header indicating whether a request is the `leader` (warming the prefix cache) or `follower`.
pub const HEADER_FLM_PREFIX_ROLE: &str = "x-flm-prefix-role";

/// Header carrying the number of leading messages shared across all requests in the coalesced batch.
pub const HEADER_FLM_SHARED_PREFIX_MESSAGES: &str = "x-flm-shared-prefix-messages";

/// Header carrying the total number of requests coalesced into this server batch wave.
pub const HEADER_FLM_COALESCED_BATCH_SIZE: &str = "x-flm-coalesced-batch-size";

/// Role of a request within a same-server coalesced prefill group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServerPrefillRole {
    /// Standalone single request (`batch_size == 1`).
    Standalone,
    /// First request in a multi-agent batch that warms the shared prefix up to `shared_prefix_messages`.
    PrefixWarmingLeader,
    /// Subsequent request in the same batch that forks from the warmed prefix cache on the server.
    PrefixCacheFollower,
}

impl ServerPrefillRole {
    /// Canonical header token (`"standalone"`, `"leader"`, or `"follower"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standalone => "standalone",
            Self::PrefixWarmingLeader => "leader",
            Self::PrefixCacheFollower => "follower",
        }
    }
}

/// Canonical grouping key `(endpoint_origin, remote_model_id)` for batching same-server requests.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ServerEndpointGroupKey {
    /// Normalized scheme + host + port origin.
    pub endpoint_origin: String,
    /// Canonical target model slug on that server.
    pub remote_model_id: String,
}

impl ServerEndpointGroupKey {
    /// Constructs a normalized [`ServerEndpointGroupKey`] from a raw endpoint URL and model ID.
    #[must_use]
    pub fn from_endpoint_and_model(endpoint_url: &str, remote_model_id: &str) -> Self {
        let trimmed = endpoint_url.trim().trim_end_matches('/');
        let origin = if let Some(scheme_idx) = trimmed.find("://") {
            let after_scheme = &trimmed[scheme_idx + 3..];
            let host_end = after_scheme.find('/').unwrap_or(after_scheme.len());
            trimmed[..scheme_idx + 3 + host_end].to_ascii_lowercase()
        } else {
            trimmed.to_ascii_lowercase()
        };
        Self {
            endpoint_origin: origin,
            remote_model_id: remote_model_id.trim().to_owned(),
        }
    }
}

/// Input descriptor for one outbound request entering the `RemoteServerBatchCoalescer`.
#[derive(Debug, Clone)]
pub struct OutboundServerRequestItem {
    /// Caller request identifier.
    pub request_id: String,
    /// Target endpoint URL.
    pub endpoint_url: String,
    /// Target model identifier.
    pub remote_model_id: String,
    /// Prompt messages for this request.
    pub messages: Vec<Message>,
}

/// Coalesced dispatch assignment produced for one outbound server request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoalescedServerDispatchPlan {
    /// Caller request identifier.
    pub request_id: String,
    /// Normalized server + model group key.
    pub group_key: ServerEndpointGroupKey,
    /// Role assigned to this request (`Standalone`, `PrefixWarmingLeader`, or `PrefixCacheFollower`).
    pub role: ServerPrefillRole,
    /// Number of leading messages shared across all requests in this server group.
    pub shared_prefix_messages: usize,
    /// 16-char hex FNV-1a hash of the shared message prefix (`0..shared_prefix_messages`).
    pub shared_prefix_hash: String,
    /// Total number of concurrent requests batched onto this same `(endpoint_origin, remote_model_id)`.
    pub batch_size: usize,
    /// Index of the message (`shared_prefix_messages - 1`) where an explicit prompt-cache breakpoint should be attached.
    pub cache_breakpoint_message_index: Option<usize>,
    /// HTTP headers to attach so `flm-serve` and caching proxies coalesce the prefill.
    pub coalescing_headers: BTreeMap<String, String>,
}

fn fnv1a_update(hash: &mut u64, bytes: &[u8]) {
    for &byte in bytes {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
}

fn hash_message_slice(messages: &[Message]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for msg in messages {
        fnv1a_update(&mut hash, msg.role.as_str().as_bytes());
        fnv1a_update(&mut hash, &[0x1f]);
        for part in &msg.content {
            match part {
                flm_agent::ContentPart::Text(text) => {
                    fnv1a_update(&mut hash, b"T:");
                    fnv1a_update(&mut hash, text.as_bytes());
                }
                flm_agent::ContentPart::Reasoning(reasoning) => {
                    fnv1a_update(&mut hash, b"R:");
                    fnv1a_update(&mut hash, reasoning.as_bytes());
                }
                flm_agent::ContentPart::ToolCall {
                    id,
                    name,
                    arguments,
                } => {
                    fnv1a_update(&mut hash, b"C:");
                    fnv1a_update(&mut hash, id.as_str().as_bytes());
                    fnv1a_update(&mut hash, &[0x1d]);
                    fnv1a_update(&mut hash, name.as_str().as_bytes());
                    fnv1a_update(&mut hash, &[0x1d]);
                    fnv1a_update(&mut hash, arguments.as_bytes());
                }
                flm_agent::ContentPart::ToolResult {
                    id,
                    output,
                    is_error,
                } => {
                    fnv1a_update(&mut hash, b"O:");
                    fnv1a_update(&mut hash, id.as_str().as_bytes());
                    fnv1a_update(&mut hash, &[0x1d, u8::from(*is_error), 0x1d]);
                    fnv1a_update(&mut hash, output.as_bytes());
                }
            }
            fnv1a_update(&mut hash, &[0x1e]);
        }
        fnv1a_update(&mut hash, &[0x00]);
    }
    format!("{hash:016x}")
}

fn messages_equal(a: &Message, b: &Message) -> bool {
    a.role == b.role && a.content == b.content
}

/// Coalesces a wave of outbound requests by `(endpoint_origin, remote_model_id)`, computing shared
/// prefix boundaries and assigning `PrefixWarmingLeader` / `PrefixCacheFollower` roles + headers.
#[must_use]
pub fn plan_server_batch_coalescing(
    items: &[OutboundServerRequestItem],
) -> Vec<CoalescedServerDispatchPlan> {
    let mut grouped_indices: BTreeMap<ServerEndpointGroupKey, Vec<usize>> = BTreeMap::new();
    for (idx, item) in items.iter().enumerate() {
        let key = ServerEndpointGroupKey::from_endpoint_and_model(
            &item.endpoint_url,
            &item.remote_model_id,
        );
        grouped_indices.entry(key).or_default().push(idx);
    }

    let mut results: Vec<Option<CoalescedServerDispatchPlan>> = vec![None; items.len()];

    for (group_key, indices) in grouped_indices {
        let batch_size = indices.len();
        let Some((&first_idx, rest_indices)) = indices.split_first() else {
            continue;
        };
        let Some(first_item) = items.get(first_idx) else {
            continue;
        };
        if batch_size == 1 {
            let shared_len = first_item.messages.len();
            let prefix_hash = hash_message_slice(&first_item.messages);
            if let Some(slot) = results.get_mut(first_idx) {
                *slot = Some(CoalescedServerDispatchPlan {
                    request_id: first_item.request_id.clone(),
                    group_key,
                    role: ServerPrefillRole::Standalone,
                    shared_prefix_messages: shared_len,
                    shared_prefix_hash: prefix_hash,
                    batch_size: 1,
                    cache_breakpoint_message_index: None,
                    coalescing_headers: BTreeMap::new(),
                });
            }
            continue;
        }

        let first_msgs = &first_item.messages;
        let mut lcp_msgs = first_msgs.len();
        for &idx in rest_indices {
            let Some(other_item) = items.get(idx) else {
                continue;
            };
            let other_msgs = &other_item.messages;
            let common = first_msgs
                .iter()
                .zip(other_msgs.iter())
                .take_while(|(a, b)| messages_equal(a, b))
                .count();
            lcp_msgs = lcp_msgs.min(common);
        }

        let shared_hash = hash_message_slice(first_msgs.get(..lcp_msgs).unwrap_or(&[]));
        let breakpoint_idx = lcp_msgs.checked_sub(1);

        for (pos_in_group, &item_idx) in indices.iter().enumerate() {
            let Some(item) = items.get(item_idx) else {
                continue;
            };
            let role = if lcp_msgs == 0 {
                ServerPrefillRole::Standalone
            } else if pos_in_group == 0 {
                ServerPrefillRole::PrefixWarmingLeader
            } else {
                ServerPrefillRole::PrefixCacheFollower
            };
            let mut headers = BTreeMap::new();
            headers.insert(HEADER_FLM_PREFIX_GROUP.to_owned(), shared_hash.clone());
            headers.insert(HEADER_FLM_PREFIX_ROLE.to_owned(), role.as_str().to_owned());
            headers.insert(
                HEADER_FLM_SHARED_PREFIX_MESSAGES.to_owned(),
                lcp_msgs.to_string(),
            );
            headers.insert(
                HEADER_FLM_COALESCED_BATCH_SIZE.to_owned(),
                batch_size.to_string(),
            );

            if let Some(slot) = results.get_mut(item_idx) {
                *slot = Some(CoalescedServerDispatchPlan {
                    request_id: item.request_id.clone(),
                    group_key: group_key.clone(),
                    role,
                    shared_prefix_messages: lcp_msgs,
                    shared_prefix_hash: shared_hash.clone(),
                    batch_size,
                    cache_breakpoint_message_index: breakpoint_idx,
                    coalescing_headers: headers,
                });
            }
        }
    }

    results.into_iter().flatten().collect()
}
