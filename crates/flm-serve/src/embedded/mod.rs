#![forbid(unsafe_code)]
//! Shared embedded on-device compute-sharing server domain logic (`L106.I`, `L114.D`, `L162.D`, `L181.A`).

pub mod adapter;
pub mod cluster_peers;
pub mod diagnostics;
pub mod mobile_policy;
pub mod routes;

pub use adapter::{AppServeBackendAdapter, MountedModelMetadata, resolve_mounted_model_metadata};
pub use cluster_peers::{
    CONFIGURED_CLUSTER_PEER_STATUS, ClusterPeerSummaryDto, cluster_peer_to_summary,
    extract_optional_layers_query, pair_cluster_node_into_config,
    remove_cluster_peer_from_full_config,
};
pub use diagnostics::{
    BOUNDED_COMPLETION_TOKENS, CONNECTION_SNIPPET_CLI_INSTRUCTION,
    CONNECTION_SNIPPET_CREATE_KEY_ACTION, ConnectionSnippet, UnknownChatTemplate, count_tokens,
    extract_tools_and_thinking_from_prompt, measure_conversation_context_ledger,
    render_context_hud_label, validate_known_chat_template_model_type,
};
pub use mobile_policy::{
    DEFAULT_MIN_BATTERY_PERCENT, DEFAULT_MOBILE_RETRY_AFTER_SECS, EmbeddedServerMobilePolicyDto,
    MobileAdmissionDecision, MobileDeviceTelemetryDto, THERMAL_STATUS_CRITICAL,
    THERMAL_STATUS_MODERATE, THERMAL_STATUS_SEVERE, embedded_gpu_prewake_opt_in,
    embedded_paired_peer_count, evaluate_gpu_prewake_permission, evaluate_mobile_admission_policy,
    get_embedded_server_mobile_admission_decision, is_gpu_prewake_permitted,
    mobile_admission_and_header_middleware, set_embedded_gpu_prewake_opt_in,
    set_embedded_paired_peer_count, set_embedded_server_mobile_policy,
};
pub use routes::{
    DEFAULT_EMBEDDED_MAX_CONCURRENT, DEFAULT_EMBEDDED_MAX_QUEUE,
    ERR_EMBEDDED_SERVER_REQUIRES_NAMED_KEY, IFACE_PRIORITY_CELLULAR_OR_TUNNEL,
    IFACE_PRIORITY_ETHERNET, IFACE_PRIORITY_OTHER, IFACE_PRIORITY_SKIP, IFACE_PRIORITY_USB_LAN,
    IFACE_PRIORITY_WIFI, TRANSPORT_KIND_ETHERNET, TRANSPORT_KIND_USB, TRANSPORT_KIND_WIFI,
    build_advertised_urls_for_interfaces, build_connection_env_snippets, build_embedded_router,
    build_embedded_serve_config_for_peers, classify_interface_transport,
    discover_host_network_interfaces, embedded_device_power_handle,
    mobile_telemetry_to_device_power, network_interface_priority, parse_named_api_key_specs,
    parse_proc_net_ipv4_interfaces, run_embedded_listeners, set_embedded_preferred_transport,
    update_embedded_device_power, update_embedded_server_mobile_telemetry,
    validate_loopback_mcp_bearer_token, wrap_embedded_router_with_mcp_auth,
};
