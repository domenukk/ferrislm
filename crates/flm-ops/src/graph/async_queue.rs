//! Tier 2 asynchronous secondary Vulkan compute queue graph execution.

#![forbid(unsafe_code)]

use graph_device::{BackendId, GraphCaps, OracleTier};

impl_gpu_graph_wrapper! {
    graph_doc: "Tier 2 asynchronous Vulkan queue prepared graph.",
    graph_ty: AsyncQueueGraph,
    prefer_transfer_queue: true,
    device_doc: "Tier 2 asynchronous secondary Vulkan queue graph device.",
    device_ty: AsyncQueueGraphDevice,
    caps_expr: GraphCaps::async_vulkan(),
    tier_expr: OracleTier::Tier2AsyncVulkanQueue,
    backend_id_expr: BackendId::VulkanAsync,
}
