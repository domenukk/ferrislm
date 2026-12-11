//! In-tree speculative coprocessor graph implementations across Tiers 2–4.
//!
//! Provides:
//! - [`CpuGraph`] / [`CpuGraphDevice`]: Tier 4 single-threaded CPU scalar reference.
//! - [`InlineGraph`] / [`InlineGraphDevice`]: Tier 3 synchronous inline compute.
//! - [`AsyncQueueGraph`] / [`AsyncQueueGraphDevice`]: Tier 2 asynchronous secondary compute queue.
//! - [`PrerouterWeights`]: Serialized and in-memory parameter storage for the prerouter.
//! - [`create_graph_device`]: Factory function for constructing graph devices by [`OracleTier`].

#![forbid(unsafe_code)]

/// Shared macro generating the [`graph_device::PreparedGraph`] and [`graph_device::GraphDevice`]
/// wrappers around [`crate::graph::gpu::GpuGraphCore`] for Tier 2 (`AsyncQueueGraph`) and Tier 3 (`InlineGraph`).
macro_rules! impl_gpu_graph_wrapper {
    (
        graph_doc:
        $graph_doc:literal,graph_ty:
        $graph_ty:ident,prefer_transfer_queue:
        $prefer_transfer_queue:expr,device_doc:
        $device_doc:literal,device_ty:
        $device_ty:ident,caps_expr:
        $caps_expr:expr,tier_expr:
        $tier_expr:expr,backend_id_expr:
        $backend_id_expr:expr $(,)?
    ) => {
        #[doc = $graph_doc]
        pub struct $graph_ty {
            core: $crate::graph::gpu::GpuGraphCore,
        }

        impl core::fmt::Debug for $graph_ty {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                write!(
                    f,
                    concat!(
                        stringify!($graph_ty),
                        " {{ feat_dim: {}, hidden_dim: {}, num_experts: {} }}"
                    ),
                    self.core.weights().feat_dim,
                    self.core.weights().hidden_dim,
                    self.core.weights().num_experts
                )
            }
        }

        impl $graph_ty {
            /// Creates a new graph instance for the given compute context and weights.
            ///
            /// # Errors
            ///
            /// Returns [`graph_device::GraphError::Backend`] on shader compilation, buffer allocation, or timeline semaphore failure.
            pub fn new(
                ctx: std::sync::Arc<dyn gpu_compute::ComputeDevice>,
                weights: std::sync::Arc<$crate::graph::weights::PrerouterWeights>,
            ) -> Result<Self, graph_device::GraphError> {
                let core = $crate::graph::gpu::GpuGraphCore::with_queue_preference(
                    ctx,
                    weights,
                    $prefer_transfer_queue,
                )?;
                Ok(Self { core })
            }

            /// Creates a graph configured with conformance test weights.
            ///
            /// # Errors
            ///
            /// Returns [`graph_device::GraphError`] on device initialization failure.
            pub fn conformance(
                ctx: std::sync::Arc<dyn gpu_compute::ComputeDevice>,
            ) -> Result<Self, graph_device::GraphError> {
                Self::new(
                    ctx,
                    std::sync::Arc::new($crate::graph::weights::PrerouterWeights::conformance()),
                )
            }

            /// Creates a graph configured with default 8B model weights.
            ///
            /// # Errors
            ///
            /// Returns [`graph_device::GraphError`] on device initialization failure.
            pub fn default_8b(
                ctx: std::sync::Arc<dyn gpu_compute::ComputeDevice>,
            ) -> Result<Self, graph_device::GraphError> {
                Self::new(
                    ctx,
                    std::sync::Arc::new($crate::graph::weights::PrerouterWeights::default_8b()),
                )
            }

            /// Returns a reference to the prerouter weights.
            #[must_use]
            pub fn weights(&self) -> &$crate::graph::weights::PrerouterWeights {
                self.core.weights()
            }

            /// Returns a reference to the compute context.
            #[must_use]
            pub const fn context(&self) -> &std::sync::Arc<dyn gpu_compute::ComputeDevice> {
                self.core.context()
            }
        }

        impl graph_device::PreparedGraph for $graph_ty {
            fn submit(
                &self,
                inputs: &[f32],
                deadline: Option<graph_device::Deadline>,
            ) -> Result<graph_device::Ticket, graph_device::GraphError> {
                self.core.submit(inputs, deadline)
            }

            fn try_take(
                &self,
                ticket: graph_device::Ticket,
            ) -> Result<Option<Vec<f32>>, graph_device::GraphError> {
                self.core.try_take(ticket)
            }

            fn is_ready(
                &self,
                ticket: graph_device::Ticket,
            ) -> Result<bool, graph_device::GraphError> {
                self.core.is_ready(ticket)
            }

            fn abort(&self, ticket: graph_device::Ticket) -> Result<(), graph_device::GraphError> {
                self.core.abort(ticket)
            }
        }

        #[doc = $device_doc]
        #[derive(Debug)]
        pub struct $device_ty {
            ctx: std::sync::Arc<dyn gpu_compute::ComputeDevice>,
            weights: std::sync::Arc<$crate::graph::weights::PrerouterWeights>,
            caps: graph_device::GraphCaps,
        }

        impl $device_ty {
            /// Creates a new graph device.
            #[must_use]
            pub fn new(
                ctx: std::sync::Arc<dyn gpu_compute::ComputeDevice>,
                weights: std::sync::Arc<$crate::graph::weights::PrerouterWeights>,
            ) -> Self {
                Self {
                    ctx,
                    weights,
                    caps: $caps_expr,
                }
            }

            /// Creates a graph device configured with conformance test weights.
            #[must_use]
            pub fn conformance(ctx: std::sync::Arc<dyn gpu_compute::ComputeDevice>) -> Self {
                Self::new(
                    ctx,
                    std::sync::Arc::new($crate::graph::weights::PrerouterWeights::conformance()),
                )
            }

            /// Creates a graph device configured with default 8B model weights.
            #[must_use]
            pub fn default_8b(ctx: std::sync::Arc<dyn gpu_compute::ComputeDevice>) -> Self {
                Self::new(
                    ctx,
                    std::sync::Arc::new($crate::graph::weights::PrerouterWeights::default_8b()),
                )
            }

            /// Returns a reference to the compute context.
            #[must_use]
            pub const fn context(&self) -> &std::sync::Arc<dyn gpu_compute::ComputeDevice> {
                &self.ctx
            }

            /// Returns a reference to the prerouter weights.
            #[must_use]
            pub fn weights(&self) -> &$crate::graph::weights::PrerouterWeights {
                &self.weights
            }
        }

        impl graph_device::GraphDevice for $device_ty {
            fn caps(&self) -> &graph_device::GraphCaps {
                &self.caps
            }

            fn prepare(
                &self,
                source: &graph_device::GraphSource,
            ) -> Result<std::sync::Arc<dyn graph_device::PreparedGraph>, graph_device::GraphError>
            {
                let weights = match source {
                    graph_device::GraphSource::Native => std::sync::Arc::clone(&self.weights),
                    graph_device::GraphSource::Bytes(bytes) => std::sync::Arc::new(
                        $crate::graph::weights::PrerouterWeights::from_bytes(bytes)?,
                    ),
                    graph_device::GraphSource::File(path) => {
                        let bytes = std::fs::read(path)?;
                        std::sync::Arc::new($crate::graph::weights::PrerouterWeights::from_bytes(
                            &bytes,
                        )?)
                    }
                };
                let graph = $graph_ty::new(std::sync::Arc::clone(&self.ctx), weights)?;
                Ok(std::sync::Arc::new(graph))
            }

            fn tier(&self) -> graph_device::OracleTier {
                $tier_expr
            }

            fn backend_id(&self) -> graph_device::BackendId {
                $backend_id_expr
            }
        }
    };
}

pub mod async_queue;
pub mod cpu;
pub mod gpu;
pub mod inline;
pub mod weights;

use std::sync::Arc;

pub use async_queue::{AsyncQueueGraph, AsyncQueueGraphDevice};
pub use cpu::{CpuGraph, CpuGraphDevice};
use gpu_compute::ComputeDevice;
use graph_device::{GraphDevice, GraphError, OracleTier};
pub use inline::{InlineGraph, InlineGraphDevice};
pub use weights::{PrerouterWeights, PrerouterWeightsWireHeader};

/// Message used when a GPU oracle tier is requested without any device.
const ERR_DEVICE_REQUIRED: &str = "a compute device is required for this oracle tier";

/// Factory function to construct a [`GraphDevice`] for the requested [`OracleTier`].
///
/// # Errors
///
/// Returns [`GraphError::UnsupportedTier`] if the requested tier is unsupported (e.g. Tier 1 NPU in-tree),
/// or [`GraphError::Backend`] if a compute device is missing when required.
pub fn create_graph_device(
    tier: OracleTier,
    ctx: Option<Arc<dyn ComputeDevice>>,
    weights: Option<Arc<PrerouterWeights>>,
) -> Result<Box<dyn GraphDevice>, GraphError> {
    let weights = weights.unwrap_or_else(|| Arc::new(PrerouterWeights::default_8b()));

    match tier {
        OracleTier::Tier4CpuScalarReference => Ok(Box::new(CpuGraphDevice::new(weights))),
        OracleTier::Tier3InlineVulkan => {
            let device = ctx.ok_or_else(|| GraphError::Backend {
                message: format!("{ERR_DEVICE_REQUIRED} ({tier:?})"),
            })?;
            Ok(Box::new(InlineGraphDevice::new(device, weights)))
        }
        OracleTier::Tier2AsyncVulkanQueue => {
            let device = ctx.ok_or_else(|| GraphError::Backend {
                message: format!("{ERR_DEVICE_REQUIRED} ({tier:?})"),
            })?;
            Ok(Box::new(AsyncQueueGraphDevice::new(device, weights)))
        }
        OracleTier::Tier1VendorNpu => Err(GraphError::UnsupportedTier(tier)),
    }
}
