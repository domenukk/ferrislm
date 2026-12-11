//! Tier 3 synchronous inline Vulkan compute shader graph execution.

#![forbid(unsafe_code)]

use graph_device::{BackendId, GraphCaps, OracleTier};

impl_gpu_graph_wrapper! {
    graph_doc: "Tier 3 inline Vulkan compute prepared graph.",
    graph_ty: InlineGraph,
    prefer_transfer_queue: false,
    device_doc: "Tier 3 inline Vulkan graph device.",
    device_ty: InlineGraphDevice,
    caps_expr: GraphCaps::inline_vulkan(),
    tier_expr: OracleTier::Tier3InlineVulkan,
    backend_id_expr: BackendId::VulkanInline,
}
