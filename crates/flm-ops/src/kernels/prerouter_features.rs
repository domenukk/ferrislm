//! On-device assembly of the prerouter feature vectors (`L100.B.1`).
//!
//! Pairs `crates/flm-ops/shaders/prerouter_features.tmpl.wgsl` with an exact CPU reference. For
//! every prediction head the kernel writes
//! `[h ‖ one-hot(current top-k of the owner layer) ‖ one-hot(previous-token top-k of the owner
//! layer)]`, the layout [`super::prerouter`] consumes as `in_feats`, so the whole prerouter
//! evaluation can be recorded inside the token's own command stream instead of on the host.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{DType, Error, Result};
use gpu_compute::{
    ComputeDevice,
    buffer::Binding,
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId, KernelSpec},
    layout::ShaderType,
    stream::CommandStream,
};

use crate::{shader, tensor::GpuTensor};

/// Kernel identifier for the prerouter feature assembly kernel.
pub const ID_PREROUTER_FEATURES: KernelId = KernelId::new("prerouter_features");

/// Entry point of `prerouter_features.tmpl.wgsl`.
pub const PREROUTER_FEATURES_ENTRY: &str = "prerouter_features_kernel";

/// `@workgroup_size` of `prerouter_features_kernel`: lanes stride over the feature dimension,
/// workgroup rows (`y`) index heads.
pub const PREROUTER_FEATURES_WORKGROUP_SIZE: u32 = 256;

/// Expert-id history entry meaning "no routed expert": it matches no expert, so the one-hot
/// block stays all-zero exactly like the host path's `None` routed set.
pub const EXPERT_HISTORY_EMPTY: u32 = u32::MAX;

const ERR_HIDDEN_LEN: &str = "prerouter_features: hidden buffer length mismatch";
const ERR_HISTORY_LEN: &str = "prerouter_features: expert history buffer length mismatch";
const ERR_OWNER_LEN: &str = "prerouter_features: owner layer buffer length mismatch";
const ERR_OWNER_RANGE: &str = "prerouter_features: owner layer index out of range";
const ERR_FEATS_LEN: &str = "prerouter_features: output feature buffer length mismatch";
const ERR_DIM_OVERFLOW: &str = "prerouter_features: dimension overflows u32";
const ERR_DTYPE_UNSUPPORTED: &str = "prerouter_features supports only F32 and F16";

/// Which token a slot of the expert-id history describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertHistorySlot {
    /// The token whose final hidden state feeds the heads.
    Current,
    /// The token decoded immediately before it.
    Previous,
}

impl ExpertHistorySlot {
    /// Number of history slots the kernel reads.
    pub const COUNT: usize = 2;

    /// Index of the slot inside the `[slot][layer][top_k]` history buffer.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Current => 0,
            Self::Previous => 1,
        }
    }
}

/// Push constants of `prerouter_features_kernel`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct PrerouterFeaturesParams {
    /// Length of the hidden state prefix of every feature vector.
    pub hidden_dim: u32,
    /// Width of each one-hot block.
    pub num_experts: u32,
    /// Routed experts recorded per layer and token.
    pub top_k: u32,
    /// Layer stride of one history slot.
    pub num_layers: u32,
}

/// Problem geometry shared by the CPU reference, the dispatch and the buffer sizing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrerouterFeaturesGeometry {
    /// Length of the hidden state prefix of every feature vector.
    pub hidden_dim: usize,
    /// Width of each one-hot block.
    pub num_experts: usize,
    /// Routed experts recorded per layer and token.
    pub top_k: usize,
    /// Layer stride of one history slot.
    pub num_layers: usize,
    /// Heads whose features are assembled (one workgroup row each).
    pub num_heads: usize,
}

impl PrerouterFeaturesGeometry {
    /// Length of one assembled feature vector.
    #[must_use]
    pub const fn feat_dim(&self) -> usize {
        self.hidden_dim + ExpertHistorySlot::COUNT * self.num_experts
    }

    /// Elements of the `[slot][layer][top_k]` expert-id history.
    #[must_use]
    pub const fn history_len(&self) -> usize {
        ExpertHistorySlot::COUNT * self.num_layers * self.top_k
    }

    /// Elements of the `[num_heads][feat_dim]` output.
    #[must_use]
    pub const fn feats_len(&self) -> usize {
        self.num_heads * self.feat_dim()
    }

    /// Element offset of `layer`'s routed set inside `slot` of the history buffer.
    #[must_use]
    pub const fn history_offset(&self, slot: ExpertHistorySlot, layer: usize) -> usize {
        (slot.index() * self.num_layers + layer) * self.top_k
    }

    /// Push constants for this geometry.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if any dimension overflows `u32`.
    pub fn params(&self) -> Result<PrerouterFeaturesParams> {
        Ok(PrerouterFeaturesParams {
            hidden_dim: dim_u32(self.hidden_dim)?,
            num_experts: dim_u32(self.num_experts)?,
            top_k: dim_u32(self.top_k)?,
            num_layers: dim_u32(self.num_layers)?,
        })
    }

    /// Workgroup grid: `x` tiles the feature dimension, `y` indexes heads.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if the feature dimension or head count overflows `u32`.
    pub fn dispatch(&self) -> Result<Dispatch> {
        let feat_dim = dim_u32(self.feat_dim())?;
        let num_heads = dim_u32(self.num_heads)?;
        Ok(Dispatch::xy(
            feat_dim.div_ceil(PREROUTER_FEATURES_WORKGROUP_SIZE),
            num_heads,
        ))
    }
}

fn dim_u32(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|err| Error::InvalidShape(format!("{ERR_DIM_OVERFLOW}: {err}")))
}

/// Exact CPU reference of `prerouter_features_kernel`.
///
/// `expert_history` is `[slot][num_layers][top_k]` (see [`ExpertHistorySlot`]); entries that are
/// not below `num_experts` (including [`EXPERT_HISTORY_EMPTY`]) select nothing.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if a buffer length does not match `geometry` or an owner layer
/// is not below `num_layers`.
pub fn prerouter_features_cpu(
    geometry: &PrerouterFeaturesGeometry,
    hidden: &[f32],
    expert_history: &[u32],
    owner_layers: &[u32],
    out_feats: &mut [f32],
) -> Result<()> {
    if hidden.len() != geometry.hidden_dim {
        return Err(Error::InvalidShape(format!(
            "{ERR_HIDDEN_LEN}: got {}, expected {}",
            hidden.len(),
            geometry.hidden_dim
        )));
    }
    if expert_history.len() != geometry.history_len() {
        return Err(Error::InvalidShape(format!(
            "{ERR_HISTORY_LEN}: got {}, expected {}",
            expert_history.len(),
            geometry.history_len()
        )));
    }
    if owner_layers.len() != geometry.num_heads {
        return Err(Error::InvalidShape(format!(
            "{ERR_OWNER_LEN}: got {}, expected {}",
            owner_layers.len(),
            geometry.num_heads
        )));
    }
    if out_feats.len() != geometry.feats_len() {
        return Err(Error::InvalidShape(format!(
            "{ERR_FEATS_LEN}: got {}, expected {}",
            out_feats.len(),
            geometry.feats_len()
        )));
    }
    let feat_dim = geometry.feat_dim();
    for (&owner, head_feats) in owner_layers
        .iter()
        .zip(out_feats.chunks_exact_mut(feat_dim))
    {
        let owner = usize::try_from(owner)
            .map_err(|e| Error::InvalidShape(format!("{ERR_OWNER_RANGE}: {owner}: {e}")))
            .and_then(|layer| {
                if layer < geometry.num_layers {
                    Ok(layer)
                } else {
                    Err(Error::InvalidShape(format!("{ERR_OWNER_RANGE}: {owner}")))
                }
            })?;
        let (hidden_block, one_hot_blocks) = head_feats.split_at_mut(geometry.hidden_dim);
        hidden_block.copy_from_slice(hidden);
        for (slot, one_hot) in [ExpertHistorySlot::Current, ExpertHistorySlot::Previous]
            .into_iter()
            .zip(one_hot_blocks.chunks_exact_mut(geometry.num_experts))
        {
            one_hot.fill(0.0);
            let offset = geometry.history_offset(slot, owner);
            let routed = expert_history
                .get(offset..offset + geometry.top_k)
                .ok_or_else(|| Error::InvalidShape(ERR_HISTORY_LEN.to_owned()))?;
            for &expert in routed {
                match usize::try_from(expert) {
                    Ok(expert_idx) => {
                        if let Some(hit) = one_hot.get_mut(expert_idx) {
                            *hit = 1.0;
                        }
                    }
                    Err(err) => {
                        tracing::debug!(expert, error = %err, "expert index out of usize range; skipping one-hot entry");
                    }
                }
            }
        }
    }
    Ok(())
}

/// Compiles `prerouter_features_kernel` for `dtype` activations.
///
/// # Errors
/// Returns [`Error::InvalidDType`] for dtypes other than `F32`/`F16` and [`Error::Compute`] /
/// [`Error::DeviceLost`] if the device rejects the pipeline.
pub fn compile_prerouter_features_kernel(
    device: &dyn ComputeDevice,
    dtype: DType,
) -> Result<Arc<dyn ComputeKernel>> {
    let scalar = match dtype {
        DType::F32 => shader::Scalar::F32,
        DType::F16 => shader::Scalar::F16,
        other => {
            return Err(Error::InvalidDType(format!(
                "{ERR_DTYPE_UNSUPPORTED}: {other}"
            )));
        }
    };
    let tpl = shader::prerouter_features::Params::builder()
        .scalar(scalar)
        .workgroup_size(PREROUTER_FEATURES_WORKGROUP_SIZE)
        .build()
        .template();
    let spec = KernelSpec::new(ID_PREROUTER_FEATURES, "")
        .with_entry_point(PREROUTER_FEATURES_ENTRY)
        .with_template(&tpl);
    device.compile(&spec).map_err(|e| super::device_error(&e))
}

/// Bindings of one `prerouter_features_kernel` dispatch.
#[derive(Debug, Clone, Copy)]
pub struct PrerouterFeaturesBindings<'a> {
    /// Final hidden state of the token, `[hidden_dim]`.
    pub hidden: &'a dyn Binding,
    /// Expert-id history, `[slot][num_layers][top_k]` `u32`.
    pub expert_history: &'a dyn Binding,
    /// Owner layer of every head, `[num_heads]` `u32`.
    pub owner_layers: &'a dyn Binding,
    /// Assembled features, `[num_heads][feat_dim]`.
    pub out_feats: &'a dyn Binding,
}

/// Records the feature assembly dispatch (followed by a compute barrier) into `cmd`, so it can
/// run inside the token's own submission ahead of the batched head kernel.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if the geometry overflows `u32` and [`Error::Compute`] /
/// [`Error::DeviceLost`] if the stream rejects the dispatch.
pub fn record_prerouter_features(
    cmd: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    bindings: &PrerouterFeaturesBindings<'_>,
    geometry: &PrerouterFeaturesGeometry,
) -> Result<()> {
    let params = geometry.params()?;
    cmd.dispatch_with(
        kernel,
        geometry.dispatch()?,
        &[
            bindings.hidden,
            bindings.expert_history,
            bindings.owner_layers,
            bindings.out_feats,
        ],
        bytemuck::bytes_of(&params),
    )
    .map_err(|e| super::device_error(&e))?;
    cmd.barrier_compute().map_err(|e| super::device_error(&e))
}

/// Tensors of one synchronous `prerouter_features_kernel` dispatch.
#[derive(Debug, Clone, Copy)]
pub struct PrerouterFeaturesTensors<'a> {
    /// Final hidden state of the token, `[hidden_dim]`.
    pub hidden: &'a GpuTensor,
    /// Expert-id history, `[slot][num_layers][top_k]` `u32`.
    pub expert_history: &'a GpuTensor,
    /// Owner layer of every head, `[num_heads]` `u32`.
    pub owner_layers: &'a GpuTensor,
    /// Assembled features, `[num_heads][feat_dim]`.
    pub out_feats: &'a GpuTensor,
}

/// Dispatches `prerouter_features_kernel` on its own submission and waits for completion.
///
/// # Errors
/// As [`record_prerouter_features`], plus the submission/wait failures of
/// [`super::dispatch_kernel_sync`].
pub fn prerouter_features_gpu(
    kernel: &dyn ComputeKernel,
    tensors: &PrerouterFeaturesTensors<'_>,
    geometry: &PrerouterFeaturesGeometry,
) -> Result<()> {
    let params = geometry.params()?;
    super::dispatch_kernel_sync(
        tensors.hidden.device().as_ref(),
        kernel,
        geometry.dispatch()?,
        &[
            tensors.hidden,
            tensors.expert_history,
            tensors.owner_layers,
            tensors.out_feats,
        ],
        &params,
    )
}

#[cfg(test)]
mod tests {
    use core::mem::{align_of, size_of};

    use super::*;

    const PUSH_CONSTANT_BYTES: usize = 16;

    fn geometry() -> PrerouterFeaturesGeometry {
        PrerouterFeaturesGeometry {
            hidden_dim: 4,
            num_experts: 6,
            top_k: 2,
            num_layers: 3,
            num_heads: 2,
        }
    }

    #[test]
    fn test_prerouter_features_params_layout() {
        assert_eq!(size_of::<PrerouterFeaturesParams>(), PUSH_CONSTANT_BYTES);
        assert_eq!(align_of::<PrerouterFeaturesParams>(), 4);
    }

    #[test]
    fn test_prerouter_features_cpu_layout() {
        let geometry = geometry();
        let hidden = [0.5f32, -1.0, 2.0, 3.5];
        let mut history = vec![EXPERT_HISTORY_EMPTY; geometry.history_len()];
        // Current token: layer 1 routed {0, 5}, layer 2 routed {3, 3}.
        let cur_l1 = geometry.history_offset(ExpertHistorySlot::Current, 1);
        history[cur_l1..cur_l1 + 2].copy_from_slice(&[0, 5]);
        let cur_l2 = geometry.history_offset(ExpertHistorySlot::Current, 2);
        history[cur_l2..cur_l2 + 2].copy_from_slice(&[3, 3]);
        // Previous token: layer 1 routed {4, EMPTY}; layer 2 never routed.
        let prev_l1 = geometry.history_offset(ExpertHistorySlot::Previous, 1);
        history[prev_l1] = 4;
        let owner_layers = [1u32, 2u32];
        let mut feats = vec![f32::NAN; geometry.feats_len()];

        prerouter_features_cpu(&geometry, &hidden, &history, &owner_layers, &mut feats).unwrap();

        let feat_dim = geometry.feat_dim();
        assert_eq!(feat_dim, 16);
        let head0 = &feats[..feat_dim];
        assert_eq!(&head0[..4], &hidden);
        assert_eq!(&head0[4..10], &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(&head0[10..16], &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let head1 = &feats[feat_dim..];
        assert_eq!(&head1[..4], &hidden);
        assert_eq!(&head1[4..10], &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        assert_eq!(&head1[10..16], &[0.0; 6]);
    }

    #[test]
    fn test_prerouter_features_cpu_rejects_bad_lengths_and_owners() {
        let geometry = geometry();
        let hidden = [0.0f32; 4];
        let history = vec![EXPERT_HISTORY_EMPTY; geometry.history_len()];
        let mut feats = vec![0.0f32; geometry.feats_len()];

        let short_hidden =
            prerouter_features_cpu(&geometry, &hidden[..3], &history, &[0, 1], &mut feats);
        assert!(matches!(short_hidden, Err(Error::InvalidShape(_))));
        let bad_owner = prerouter_features_cpu(&geometry, &hidden, &history, &[0, 3], &mut feats);
        assert!(matches!(bad_owner, Err(Error::InvalidShape(_))));
        let short_history =
            prerouter_features_cpu(&geometry, &hidden, &history[1..], &[0, 1], &mut feats);
        assert!(matches!(short_history, Err(Error::InvalidShape(_))));
    }

    #[test]
    fn test_prerouter_features_dispatch_geometry() {
        let geometry = PrerouterFeaturesGeometry {
            hidden_dim: 1536,
            num_experts: 128,
            top_k: 8,
            num_layers: 23,
            num_heads: 16,
        };
        assert_eq!(geometry.feat_dim(), 1792);
        assert_eq!(geometry.history_len(), 2 * 23 * 8);
        let grid = geometry.dispatch().unwrap();
        assert_eq!(grid, Dispatch::xy(7, 16));
    }
}
