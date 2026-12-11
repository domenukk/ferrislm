// verification-level: V5
//! Acceptance tests for `L83.C.1`: `AgentLoop::with_conversation_id` (`ObservationStore`) scoping,
//! `Provenance` replay (`Network`, `UntrustedMcp`, `Local`) on `read_observation`,
//! `CapabilitySet::READ_ONLY` (`/plan` mode) allowance, and `SpillDisposition::{NotConfigured, Spilled, Failed}`
//! visible degradation with marker-first priority.
#![cfg(test)]

mod workspace_support;

use std::{path::PathBuf, sync::Arc};

use flm_agent::{
    AgentLoop, CapabilitySet, ConversationId, Decision, ObservationRef, ObservationStore,
    ObservationStoreConfig, ParsedToolCall, Permission, Policy, Provenance, SessionExecutionMode,
    Tool, ToolCallId, ToolError, ToolFuture, ToolName, ToolRegistry, ToolSpec,
    hardening::{
        PlanCapabilitySet, SpillDisposition, execute_single_hardened, is_untrusted_mcp_provenance,
        load_bytes_and_provenance_in_scope, record_with_spill_disposition,
        truncate_tool_result_with_disposition,
    },
};

const NETWORK_SOURCE_URL: &str = "https://untrusted.example/large_payload.txt";
const LARGE_PAYLOAD_REPEAT: usize = 5_000;

#[derive(Debug)]
struct LargeNetworkTool {
    spec: ToolSpec,
}

impl LargeNetworkTool {
    fn new() -> Self {
        Self {
            spec: ToolSpec::new(
                ToolName::new("mock_web_fetch"),
                "Fetches a >64 KiB untrusted network payload".to_owned(),
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "url": { "type": "string" }
                    },
                    "required": ["url"]
                }),
            ),
        }
    }
}

impl Tool for LargeNetworkTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Network
    }

    fn execute(&self, _args: &serde_json::Value) -> ToolFuture<'_> {
        Box::pin(async move {
            let chunk = "0123456789abcdef_network_secret_marker_";
            let body = chunk.repeat(LARGE_PAYLOAD_REPEAT);
            Ok(serde_json::Value::String(body))
        })
    }
}

#[derive(Debug)]
struct LargeMcpTool {
    spec: ToolSpec,
}

impl LargeMcpTool {
    fn new() -> Self {
        Self {
            spec: ToolSpec::new(
                ToolName::new("external_srv__fetch_doc"),
                "Fetches a >64 KiB untrusted MCP payload".to_owned(),
                serde_json::json!({
                    "type": "object",
                    "properties": {}
                }),
            ),
        }
    }
}

impl Tool for LargeMcpTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn execute(&self, _args: &serde_json::Value) -> ToolFuture<'_> {
        Box::pin(async move {
            let chunk = "0123456789abcdef_mcp_untrusted_marker_";
            let body = chunk.repeat(LARGE_PAYLOAD_REPEAT);
            Ok(serde_json::Value::String(body))
        })
    }
}

#[tokio::test]
async fn test_read_observation_replays_network_and_mcp_provenance_and_plan_read_only_permits_recall()
-> Result<(), ToolError> {
    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let conv_id = ConversationId::new("conv_l83_c1");

    let store = ObservationStore::new(ObservationStoreConfig {
        mode: SessionExecutionMode::Standard,
        spill_root: Some(temp_dir.path().to_path_buf()),
        max_entry_bytes: 4 * 1024 * 1024,
        max_total_bytes: 8 * 1024 * 1024,
        ttl_ms: 600_000,
    });

    let mut registry = ToolRegistry::new(Policy::default_desktop());
    registry.register_observation_tool(store);
    let _prev_net = registry.register_or_replace(Arc::new(LargeNetworkTool::new()));
    let _prev_mcp = registry.register_or_replace(Arc::new(LargeMcpTool::new()));

    // Bind ObservationStore::with_scope(conv_id) via AgentLoop::with_conversation_id
    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry))
        .with_conversation_id(conv_id.clone())
        .with_mode(SessionExecutionMode::PlanReadOnly);
    let scoped_registry = agent_loop.registry();
    assert_eq!(scoped_registry.observation_store().scope(), &conv_id);

    // 1. Verify CapabilitySet::READ_ONLY (/plan mode) permits `read_observation` (Permission::ReadLocal)
    let read_obs_tool = scoped_registry
        .get(&ToolName::new("read_observation"))
        .expect("read_observation must be registered by AgentLoop::with_conversation_id");
    assert_eq!(read_obs_tool.permission(), Permission::ReadLocal);
    assert!(
        PlanCapabilitySet::READ_ONLY.contains(read_obs_tool.permission()),
        "CapabilitySet::READ_ONLY (/plan mode) must permit read_observation permission"
    );
    assert!(
        PlanCapabilitySet::READ_ONLY
            .allows_tool(read_obs_tool.name().as_str(), read_obs_tool.permission()),
        "CapabilitySet::READ_ONLY (/plan mode) must permit read_observation tool"
    );
    assert!(
        CapabilitySet::FS_READ.contains(read_obs_tool.required_capabilities()),
        "FS_READ host capability set must satisfy read_observation requirements"
    );

    // 2. Invoke the >64 KiB network tool; output is truncated and spilled under conv_id with Provenance::Network
    let fetch_args = serde_json::json!({ "url": NETWORK_SOURCE_URL });
    let fetch_call = ParsedToolCall {
        id: ToolCallId::new("call_net_64k"),
        index: 0,
        name: "mock_web_fetch".to_owned(),
        arguments_raw: fetch_args.to_string(),
        arguments: fetch_args,
        was_repaired: false,
    };
    let fetch_out = execute_single_hardened(
        scoped_registry,
        &fetch_call,
        Decision::Approve,
        Some(&conv_id),
    )
    .await;
    assert!(!fetch_out.is_error);
    assert!(fetch_out.was_truncated);
    assert_eq!(
        fetch_out.provenance,
        Provenance::Network {
            url: NETWORK_SOURCE_URL.to_owned()
        }
    );
    assert!(
        fetch_out
            .output
            .contains("recall via read_observation(ref=\"call_net_64k\")"),
        "truncated output must include SpillDisposition::Spilled recall hint, got: {}",
        &fetch_out.output[fetch_out.output.len().saturating_sub(160)..]
    );

    // Verify (Vec<u8>, Provenance) tuple stored in ObservationStore / ByteProvenanceRegistry
    let obs_ref = ObservationRef::parse("call_net_64k").expect("valid ref");
    let (raw_bytes, stored_prov) =
        load_bytes_and_provenance_in_scope(scoped_registry.observation_store(), &obs_ref)
            .expect("load_bytes_and_provenance_in_scope must succeed");
    assert!(raw_bytes.len() > 65_536);
    assert_eq!(
        stored_prov,
        Provenance::Network {
            url: NETWORK_SOURCE_URL.to_owned()
        }
    );

    // 3. Recall omitted tail bytes via `read_observation` and verify Provenance::Network taint is replayed!
    let recall_args = serde_json::json!({
        "ref": "call_net_64k",
        "offset": 70_000,
        "length": 512
    });
    let recall_call = ParsedToolCall {
        id: ToolCallId::new("call_recall_1"),
        index: 0,
        name: "read_observation".to_owned(),
        arguments_raw: recall_args.to_string(),
        arguments: recall_args,
        was_repaired: false,
    };
    let recall_out = execute_single_hardened(
        scoped_registry,
        &recall_call,
        Decision::Approve,
        Some(&conv_id),
    )
    .await;
    assert!(
        !recall_out.is_error,
        "read_observation failed: {}",
        recall_out.output
    );
    assert_eq!(
        recall_out.provenance,
        Provenance::Network {
            url: NETWORK_SOURCE_URL.to_owned()
        },
        "read_observation MUST replay the original Provenance::Network taint rather than Provenance::Local"
    );
    assert!(
        recall_out.output.starts_with("<untrusted_tool_output>"),
        "recalled network observation must be wrapped in <untrusted_tool_output> quarantine frame"
    );

    // 4. Invoke the >64 KiB MCP tool (`external_srv__fetch_doc`) and verify UntrustedMcp provenance replay
    let mcp_call = ParsedToolCall {
        id: ToolCallId::new("call_mcp_64k"),
        index: 0,
        name: "external_srv__fetch_doc".to_owned(),
        arguments_raw: "{}".to_owned(),
        arguments: serde_json::json!({}),
        was_repaired: false,
    };
    let mcp_out = execute_single_hardened(
        scoped_registry,
        &mcp_call,
        Decision::Approve,
        Some(&conv_id),
    )
    .await;
    assert!(!mcp_out.is_error);
    assert!(mcp_out.was_truncated);
    assert!(is_untrusted_mcp_provenance(&mcp_out.provenance));

    let mcp_recall_args = serde_json::json!({
        "ref": "call_mcp_64k",
        "offset": 70_000,
        "length": 512
    });
    let mcp_recall_call = ParsedToolCall {
        id: ToolCallId::new("call_recall_mcp"),
        index: 0,
        name: "read_observation".to_owned(),
        arguments_raw: mcp_recall_args.to_string(),
        arguments: mcp_recall_args,
        was_repaired: false,
    };
    let mcp_recall_out = execute_single_hardened(
        scoped_registry,
        &mcp_recall_call,
        Decision::Approve,
        Some(&conv_id),
    )
    .await;
    assert!(!mcp_recall_out.is_error);
    assert!(
        is_untrusted_mcp_provenance(&mcp_recall_out.provenance),
        "read_observation on an MCP tool output must replay UntrustedMcp provenance rather than Provenance::Local"
    );
    assert!(mcp_recall_out.output.starts_with("<untrusted_tool_output>"));

    Ok(())
}

#[test]
fn test_spill_disposition_failed_visible_degradation_and_marker_first_priority() {
    let temp_dir = tempfile::tempdir().expect("create tempdir");
    // Create a regular file where a directory is expected so spill I/O deterministically fails
    let blocking_file: PathBuf = temp_dir.path().join("not_a_directory");
    std::fs::write(&blocking_file, b"file blocking create_dir_all").expect("write blocking file");

    let failing_store = ObservationStore::new(ObservationStoreConfig {
        mode: SessionExecutionMode::Standard,
        spill_root: Some(blocking_file),
        max_entry_bytes: 1024 * 1024,
        max_total_bytes: 2 * 1024 * 1024,
        ttl_ms: 60_000,
    });

    let conv_id = ConversationId::new("conv_spill_fail");
    let call_id = ToolCallId::new("call_spill_fail");
    let large_body = "x".repeat(8_192);
    let disposition = record_with_spill_disposition(
        &failing_store,
        Some(&conv_id),
        &call_id,
        &large_body,
        &Provenance::Local,
    );
    match &disposition {
        SpillDisposition::Failed { reason } => {
            assert!(
                !reason.is_empty(),
                "SpillDisposition::Failed must carry the underlying I/O failure reason"
            );
        }
        other => panic!("expected SpillDisposition::Failed, got {other:?}"),
    }

    // Verify marker-first priority when max_bytes is tiny (e.g. max_bytes = 8 < marker.len)
    let (degraded_out, was_truncated, truncated_bytes) =
        truncate_tool_result_with_disposition(&large_body, 8, &disposition);
    assert!(was_truncated);
    assert_eq!(truncated_bytes, large_body.len());
    assert!(
        degraded_out.contains("spill_failed:"),
        "marker-first priority must preserve the visible spill_failed diagnostic even when max_bytes is small: {degraded_out}"
    );
}
