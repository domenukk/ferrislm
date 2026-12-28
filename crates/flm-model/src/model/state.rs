//! Execution states (`LayerState`, `ModelState`) for the Flm causal language model.

use std::sync::Arc;

use flm_common::{AttentionKind, AttentionSpec, KvPrecision, LayerPlan, ModelSpec};
use gpu_compute::ComputeDevice;

use crate::{
    ModelConfig,
    model::{AttentionModule, DecoderLayer, Model},
    modules::{
        gqa::GqaKvCache,
        kda::{KdaConvState, KdaRecurrentState},
        mla::{MlaKvCache, MlaTokenDims},
        recurrent::{
            DEFAULT_MAMBA2_CONV_KERNEL, DEFAULT_MAMBA2_D_STATE, Mamba2SsdState,
            RecurrentLayerState, Rwkv7State,
        },
    },
};

/// Execution state per layer for generation and recurrence.
#[derive(Debug, Clone)]
pub enum LayerState {
    /// Standard KV cache for GQA layers.
    Gqa(GqaKvCache),
    /// Latent KV cache for MLA layers.
    Mla(MlaKvCache),
    /// Recurrent and short conv states for KDA layers.
    Kda {
        /// Short conv state for Q.
        conv_q: KdaConvState,
        /// Short conv state for K.
        conv_k: KdaConvState,
        /// Short conv state for V.
        conv_v: KdaConvState,
        /// Recurrent $S$ state: $[16, 128, 128]$.
        ssm: KdaRecurrentState,
    },
    /// State Space Duality (`SSD`) recurrent state for `Mamba-2` layers (`L179.C`).
    Mamba2(Box<Mamba2SsdState>),
    /// Generalized delta-rule WKV + token-shift recurrent state for `RWKV-7` layers (`L179.C`).
    Rwkv7(Box<Rwkv7State>),
}

impl LayerState {
    /// Initialize state appropriate for the given layer plan.
    #[must_use]
    pub fn for_plan(plan: &LayerPlan) -> Self {
        match plan.attention {
            AttentionKind::Gqa => Self::Gqa(GqaKvCache::default()),
            AttentionKind::Mla => Self::Mla(MlaKvCache::new()),
            AttentionKind::Kda => Self::Kda {
                conv_q: KdaConvState::new(),
                conv_k: KdaConvState::new(),
                conv_v: KdaConvState::new(),
                ssm: KdaRecurrentState::new(),
            },
            AttentionKind::Mamba2 => Self::Mamba2(Box::new(Mamba2SsdState::with_conv_kernel(
                1,
                1,
                DEFAULT_MAMBA2_D_STATE,
                DEFAULT_MAMBA2_CONV_KERNEL,
            ))),
            AttentionKind::Rwkv7 => Self::Rwkv7(Box::new(Rwkv7State::new(1, 1))),
        }
    }

    /// Initialize state appropriate for the given decoder layer.
    #[must_use]
    pub fn for_layer(layer: &DecoderLayer) -> Self {
        if !layer.is_active() {
            return match layer.plan.attention {
                AttentionKind::Gqa => Self::Gqa(GqaKvCache::new(0, 0)),
                AttentionKind::Mla => Self::Mla(MlaKvCache::new()),
                AttentionKind::Kda => Self::Kda {
                    conv_q: KdaConvState::with_dim(0),
                    conv_k: KdaConvState::with_dim(0),
                    conv_v: KdaConvState::with_dim(0),
                    ssm: KdaRecurrentState::with_dim(0, 0),
                },
                AttentionKind::Mamba2 => Self::Mamba2(Box::new(Mamba2SsdState::with_conv_kernel(
                    1,
                    1,
                    1,
                    DEFAULT_MAMBA2_CONV_KERNEL,
                ))),
                AttentionKind::Rwkv7 => Self::Rwkv7(Box::new(Rwkv7State::new(1, 1))),
            };
        }
        match &layer.attention {
            AttentionModule::Gqa(gqa) => Self::Gqa(GqaKvCache::new(gqa.num_kv_heads, gqa.head_dim)),
            AttentionModule::Mla(mla) => Self::Mla(MlaKvCache::for_dims(mla.token_dims())),
            AttentionModule::Kda(kda) => Self::Kda {
                conv_q: KdaConvState::with_dim(kda.proj_dim),
                conv_k: KdaConvState::with_dim(kda.proj_dim),
                conv_v: KdaConvState::with_dim(kda.proj_dim),
                ssm: KdaRecurrentState::with_dim(kda.num_heads, kda.head_dim),
            },
            AttentionModule::Mamba2(weights) => Self::Mamba2(Box::new(
                Mamba2SsdState::from_layer_weights((**weights).clone()),
            )),
            AttentionModule::Rwkv7(weights) => Self::Rwkv7(Box::new(
                Rwkv7State::from_layer_weights((**weights).clone()),
            )),
        }
    }

    /// Set the KV cache precision format (`KvPrecision::{F32, Bf16, Fp8E4m3}`) for this layer state.
    pub const fn set_kv_precision(&mut self, precision: KvPrecision) {
        match self {
            Self::Gqa(cache) => cache.set_precision(precision),
            Self::Mla(cache) => cache.set_precision(precision),
            Self::Kda { .. } | Self::Mamba2(_) | Self::Rwkv7(_) => {}
        }
    }

    /// Query the active KV cache precision format (`KvPrecision::F32` for recurrent states).
    #[must_use]
    pub const fn kv_precision(&self) -> KvPrecision {
        match self {
            Self::Gqa(cache) => cache.precision,
            Self::Mla(cache) => cache.precision,
            Self::Kda { .. } | Self::Mamba2(_) | Self::Rwkv7(_) => KvPrecision::F32,
        }
    }

    /// Reset internal state buffers.
    pub fn reset(&mut self) {
        match self {
            Self::Gqa(cache) => cache.reset(),
            Self::Mla(cache) => cache.reset(),
            Self::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } => {
                conv_q.reset();
                conv_k.reset();
                conv_v.reset();
                ssm.reset();
            }
            Self::Mamba2(mamba) => RecurrentLayerState::reset(mamba.as_mut()),
            Self::Rwkv7(rwkv) => RecurrentLayerState::reset(rwkv.as_mut()),
        }
    }

    /// Truncate cached KV tokens in place to `new_len` (`L162.C.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidArgument`] if `new_len` exceeds the current cached length
    /// or if called with `new_len > 0` on a recurrent layer.
    pub fn truncate_to(&mut self, new_len: usize) -> flm_common::Result<()> {
        match self {
            Self::Gqa(cache) => cache.truncate_to(new_len),
            Self::Mla(cache) => cache.truncate_to(new_len),
            Self::Kda { .. } | Self::Mamba2(_) | Self::Rwkv7(_) => {
                if new_len == 0 {
                    self.reset();
                    Ok(())
                } else {
                    Err(flm_common::Error::InvalidArgument(format!(
                        "Recurrent layer state cannot truncate_to non-zero position {new_len} without a snapshot"
                    )))
                }
            }
        }
    }

    /// Allocate device memory for this layer's attention state (KV cache for MLA/GQA, conv/SSM for KDA).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation fails.
    pub fn allocate_device(
        &mut self,
        context: &dyn ComputeDevice,
        max_seq_len: usize,
    ) -> flm_common::Result<()> {
        match self {
            Self::Gqa(cache) => cache.allocate_device(context, max_seq_len),
            Self::Mla(cache) => cache.allocate_device(context, max_seq_len),
            Self::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } => {
                conv_q.allocate_device(context)?;
                conv_k.allocate_device(context)?;
                conv_v.allocate_device(context)?;
                ssm.allocate_device(context)?;
                Ok(())
            }
            Self::Mamba2(mamba) => {
                mamba.gpu_slot.mark_requested();
                Ok(())
            }
            Self::Rwkv7(rwkv) => {
                rwkv.gpu_slot.mark_requested();
                Ok(())
            }
        }
    }

    /// Ensure device memory for this layer's attention state can hold at least `required_seq_len`
    /// tokens (up to `max_context_len`), growing KV caches geometrically while preserving `active_seq_len`
    /// cached tokens and preserving any already-allocated recurrent states.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer allocation or synchronization fails.
    pub fn ensure_device_capacity(
        &mut self,
        context: &dyn ComputeDevice,
        required_seq_len: usize,
        active_seq_len: usize,
        max_context_len: usize,
    ) -> flm_common::Result<()> {
        match self {
            Self::Gqa(cache) => cache.ensure_device_capacity(
                context,
                required_seq_len,
                active_seq_len,
                max_context_len,
            ),
            Self::Mla(cache) => cache.ensure_device_capacity(
                context,
                required_seq_len,
                active_seq_len,
                max_context_len,
            ),
            Self::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } => {
                if conv_q.device_buffer.is_none() {
                    conv_q.allocate_device(context)?;
                }
                if conv_k.device_buffer.is_none() {
                    conv_k.allocate_device(context)?;
                }
                if conv_v.device_buffer.is_none() {
                    conv_v.allocate_device(context)?;
                }
                if ssm.device_state.is_none() {
                    ssm.allocate_device(context)?;
                }
                Ok(())
            }
            Self::Mamba2(mamba) => {
                mamba.gpu_slot.mark_requested();
                Ok(())
            }
            Self::Rwkv7(rwkv) => {
                rwkv.gpu_slot.mark_requested();
                Ok(())
            }
        }
    }

    /// Return the allocated GPU KV cache capacity (`max_seq_len`) for GQA/MLA layers, or `None` for recurrent layers.
    #[must_use]
    pub const fn device_kv_capacity(&self) -> Option<usize> {
        match self {
            Self::Gqa(cache) => Some(cache.max_seq_len),
            Self::Mla(cache) => Some(cache.max_seq_len),
            Self::Kda { .. } | Self::Mamba2(_) | Self::Rwkv7(_) => None,
        }
    }

    /// Allocate device tensors for this layer's attention state (KV cache for MLA/GQA, conv/SSM for KDA).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if GPU tensor allocation fails.
    pub fn allocate_device_tensor(
        &mut self,
        context: &Arc<dyn ComputeDevice>,
        max_seq_len: usize,
    ) -> flm_common::Result<()> {
        match self {
            Self::Gqa(cache) => cache.allocate_device_tensor(Arc::clone(context), max_seq_len),
            Self::Mla(cache) => cache.allocate_device_tensor(Arc::clone(context), max_seq_len),
            Self::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } => {
                conv_q.allocate_device_tensor(Arc::clone(context))?;
                conv_k.allocate_device_tensor(Arc::clone(context))?;
                conv_v.allocate_device_tensor(Arc::clone(context))?;
                ssm.allocate_device_tensor(Arc::clone(context))?;
                Ok(())
            }
            Self::Mamba2(mamba) => {
                mamba.gpu_slot.mark_requested();
                Ok(())
            }
            Self::Rwkv7(rwkv) => {
                rwkv.gpu_slot.mark_requested();
                Ok(())
            }
        }
    }

    /// Synchronize host state to device memory buffers.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer writes fail.
    pub fn sync_to_device(&self) -> flm_common::Result<()> {
        match self {
            Self::Gqa(cache) => cache.sync_to_device(),
            Self::Mla(cache) => cache.sync_to_device(),
            Self::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } => {
                conv_q.sync_to_device()?;
                conv_k.sync_to_device()?;
                conv_v.sync_to_device()?;
                ssm.sync_to_device()?;
                Ok(())
            }
            Self::Mamba2(mamba) => {
                mamba.gpu_slot.invalidate();
                Ok(())
            }
            Self::Rwkv7(rwkv) => {
                rwkv.gpu_slot.invalidate();
                Ok(())
            }
        }
    }

    /// Synchronize device memory buffers back to host state.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer reads fail.
    pub fn sync_from_device(&mut self, seq_len: usize) -> flm_common::Result<()> {
        match self {
            Self::Gqa(cache) => cache.sync_from_device(seq_len),
            Self::Mla(cache) => cache.sync_from_device(seq_len),
            Self::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } => {
                conv_q.sync_from_device()?;
                conv_k.sync_from_device()?;
                conv_v.sync_from_device()?;
                ssm.sync_from_device()?;
                Ok(())
            }
            Self::Mamba2(mamba) => mamba.sync_from_device(),
            Self::Rwkv7(rwkv) => rwkv.sync_from_device(),
        }
    }

    /// Release device-allocated buffers and tensors while preserving host state.
    pub fn detach_device(&mut self) {
        match self {
            Self::Gqa(cache) => {
                cache.device_buffer = None;
                cache.device_tensor = None;
                cache.max_seq_len = 0;
            }
            Self::Mla(cache) => {
                cache.device_buffer = None;
                cache.device_tensor = None;
                cache.max_seq_len = 0;
            }
            Self::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } => {
                conv_q.device_buffer = None;
                conv_q.device_tensor = None;
                conv_k.device_buffer = None;
                conv_k.device_tensor = None;
                conv_v.device_buffer = None;
                conv_v.device_tensor = None;
                ssm.device_state = None;
                ssm.device_tensor = None;
            }
            Self::Mamba2(mamba) => mamba.detach_device(),
            Self::Rwkv7(rwkv) => rwkv.detach_device(),
        }
    }

    /// Free duplicate host-side `Vec<f32>` shadow buffers (`AnonPages`) once state is resident
    /// in GPU `device_buffer`s (`sync_from_device` reconstructs host vectors on demand).
    pub fn release_host_shadow(&mut self) {
        match self {
            Self::Gqa(cache) => {
                cache.release_host_shadow();
            }
            Self::Mla(cache) => {
                cache.release_host_shadow();
            }
            Self::Kda { .. } | Self::Mamba2(_) | Self::Rwkv7(_) => {}
        }
    }

    /// Return whether this layer state contains any NaN values.
    #[must_use]
    pub fn has_nan(&self) -> bool {
        match self {
            Self::Gqa(cache) => cache.has_nan(),
            Self::Mla(cache) => cache.has_nan(),
            Self::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } => conv_q.has_nan() || conv_k.has_nan() || conv_v.has_nan() || ssm.has_nan(),
            Self::Mamba2(mamba) => mamba.has_nan(),
            Self::Rwkv7(rwkv) => rwkv.has_nan(),
        }
    }

    /// Like [`Self::has_nan`], but a GQA cache only checks the rows of its last `tokens` tokens
    /// (see [`GqaKvCache::recent_rows_have_nan`]); other states are fixed-size or scanned whole.
    #[must_use]
    pub fn has_nan_in_last(&self, tokens: usize) -> bool {
        match self {
            Self::Gqa(cache) => cache.recent_rows_have_nan(tokens),
            Self::Mla(_) | Self::Kda { .. } | Self::Mamba2(_) | Self::Rwkv7(_) => self.has_nan(),
        }
    }

    /// Return the configured KV head count for GQA caches (`0` for shared-KV follower or non-GQA layers).
    #[must_use]
    pub const fn num_kv_heads(&self) -> usize {
        match self {
            Self::Gqa(cache) => cache.num_kv_heads(),
            Self::Mla(_) | Self::Kda { .. } | Self::Mamba2(_) | Self::Rwkv7(_) => 0,
        }
    }

    /// Return whether this layer currently holds any allocated device buffers or tensors.
    #[must_use]
    pub fn has_device_allocation(&self) -> bool {
        match self {
            Self::Gqa(cache) => cache.device_buffer.is_some() || cache.device_tensor.is_some(),
            Self::Mla(cache) => cache.device_buffer.is_some() || cache.device_tensor.is_some(),
            Self::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } => {
                conv_q.device_buffer.is_some()
                    || conv_q.device_tensor.is_some()
                    || conv_k.device_buffer.is_some()
                    || conv_k.device_tensor.is_some()
                    || conv_v.device_buffer.is_some()
                    || conv_v.device_tensor.is_some()
                    || ssm.device_state.is_some()
                    || ssm.device_tensor.is_some()
            }
            Self::Mamba2(mamba) => mamba.has_device_allocation(),
            Self::Rwkv7(rwkv) => rwkv.has_device_allocation(),
        }
    }

    /// Copy host-side state buffers from `snapshot` into `self` while preserving any
    /// device buffer allocations currently held by `self`.
    pub fn restore_host_from(&mut self, snapshot: &Self) {
        match (self, snapshot) {
            (Self::Gqa(dst), Self::Gqa(src)) => {
                dst.restore_host_from(src);
            }
            (Self::Mla(dst), Self::Mla(src)) => {
                dst.restore_host_from(src);
            }
            (
                Self::Kda {
                    conv_q: dst_q,
                    conv_k: dst_k,
                    conv_v: dst_v,
                    ssm: dst_ssm,
                },
                Self::Kda {
                    conv_q: src_q,
                    conv_k: src_k,
                    conv_v: src_v,
                    ssm: src_ssm,
                },
            ) => {
                dst_q.buffer.clone_from(&src_q.buffer);
                dst_k.buffer.clone_from(&src_k.buffer);
                dst_v.buffer.clone_from(&src_v.buffer);
                dst_ssm.state.clone_from(&src_ssm.state);
            }
            (Self::Mamba2(dst), Self::Mamba2(src)) => {
                let mut cloned = src.clone();
                cloned.detach_device();
                *dst = cloned;
            }
            (Self::Rwkv7(dst), Self::Rwkv7(src)) => {
                let mut cloned = src.clone();
                cloned.detach_device();
                *dst = cloned;
            }
            (dst, src) => {
                let mut cloned = src.clone();
                cloned.detach_device();
                *dst = cloned;
            }
        }
    }

    /// Zero-copy `CoW` fork (`Rule CoW-1` & `Rule CoW-2`, `L83.B.7`):
    ///
    /// shares sealed `Arc<MlaKvPage>` prefix blocks via `Arc::clone` while deep-cloning
    /// the irreversible recurrent accumulators (`!std::ptr::eq`).
    #[must_use]
    pub fn fork_cow(&self) -> Self {
        match self {
            Self::Gqa(cache) => Self::Gqa(cache.fork_cow()),
            Self::Mla(cache) => Self::Mla(cache.fork_cow()),
            Self::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } => Self::Kda {
                conv_q: KdaConvState {
                    buffer: conv_q.buffer.clone(),
                    device_buffer: None,
                    device_tensor: None,
                },
                conv_k: KdaConvState {
                    buffer: conv_k.buffer.clone(),
                    device_buffer: None,
                    device_tensor: None,
                },
                conv_v: KdaConvState {
                    buffer: conv_v.buffer.clone(),
                    device_buffer: None,
                    device_tensor: None,
                },
                ssm: KdaRecurrentState {
                    state: ssm.state.clone(),
                    device_state: None,
                    device_tensor: None,
                },
            },
            Self::Mamba2(mamba) => {
                let mut cloned = mamba.clone();
                cloned.detach_device();
                Self::Mamba2(cloned)
            }
            Self::Rwkv7(rwkv) => {
                let mut cloned = rwkv.clone();
                cloned.detach_device();
                Self::Rwkv7(cloned)
            }
        }
    }
}

/// Multi-layer execution state for full model forward.
#[derive(Debug, Clone)]
pub struct ModelState {
    /// Per-layer states.
    pub layers: Vec<LayerState>,
    /// Configured KV cache precision across layers (`KvPrecision::F32` by default).
    pub kv_precision: KvPrecision,
    /// Current/most-recent step top-k indices per layer for prerouter features (`cur_oh`).
    pub prev_topk: Vec<Option<Vec<usize>>>,
    /// Previous step ($t - 1$) top-k indices per layer for cross-token prerouter features (`prev_oh`).
    pub prev_prev_topk: Vec<Option<Vec<usize>>>,
    /// Pre-allocated pool of `Vec<usize>` buffers recycled across `None <-> Some(Vec)` transitions.
    pub topk_recycle_pool: Vec<Vec<usize>>,
    /// Per-layer post-attention `RMSNorm` output ($m_{\text{in}}$) captured for owner layers during decode.
    pub layer_m_in: Vec<Vec<f32>>,
    /// Reusable scratch buffer for current hidden state $h$.
    pub h: Vec<f32>,
    /// Reusable scratch buffer for normalized hidden state $h_{norm}$.
    pub h_norm: Vec<f32>,
    /// Reusable scratch buffer for attention output $h_{attn}$.
    pub h_attn: Vec<f32>,
    /// Reusable scratch buffer for MLP input $m_{in}$.
    pub m_in: Vec<f32>,
    /// Reusable scratch buffer for MLP output $h_{mlp}$.
    pub h_mlp: Vec<f32>,
    /// Reusable scratch buffer for last hidden state before final norm.
    pub last_hidden: Vec<f32>,
    /// Reusable scratch buffer for final normed state before `lm_head`.
    pub final_normed: Vec<f32>,
    /// Reusable scratch buffer for Gemma 4 per-layer input token embeddings.
    pub ple_tok: Vec<f32>,
    /// Reusable scratch buffer for Gemma 4 per-layer model projection.
    pub ple_proj: Vec<f32>,
    /// Reusable scratch buffer for Gemma 4 per-layer input gate.
    pub ple_gate: Vec<f32>,
    /// Per-layer causal depthwise conv histories for multi-layer `Qwen4` `PLE` (`ple_layer_ids`, `L207.B`).
    pub qwen4_ple_conv_histories: std::collections::BTreeMap<usize, Vec<f32>>,
    /// Token fed to this session's current single-token decode forward, read by Gemma-4
    /// per-layer-embedding recording (`L164.E.2`). `None` until the first decode step.
    pub decode_input_token: Option<u32>,
}

impl ModelState {
    fn with_layers(layers: Vec<LayerState>) -> Self {
        let num_layers = layers.len();
        Self {
            layers,
            kv_precision: KvPrecision::F32,
            prev_topk: vec![None; num_layers],
            prev_prev_topk: vec![None; num_layers],
            topk_recycle_pool: (0..num_layers.saturating_mul(4))
                .map(|_slot| Vec::with_capacity(8))
                .collect(),
            layer_m_in: vec![Vec::new(); num_layers],
            h: Vec::new(),
            h_norm: Vec::new(),
            h_attn: Vec::new(),
            m_in: Vec::new(),
            h_mlp: Vec::new(),
            last_hidden: Vec::new(),
            final_normed: Vec::new(),
            ple_tok: Vec::new(),
            ple_proj: Vec::new(),
            ple_gate: Vec::new(),
            qwen4_ple_conv_histories: std::collections::BTreeMap::new(),
            decode_input_token: None,
        }
    }

    /// Create state matching a loaded [`Model`].
    #[must_use]
    pub fn for_model(model: &Model) -> Self {
        let mut layers = model
            .layers
            .iter()
            .enumerate()
            .map(|(idx, layer)| {
                let is_shared_kv_follower = model
                    .gemma4_ext
                    .as_ref()
                    .and_then(|ext| ext.layers.get(idx))
                    .is_some_and(|le| le.kv_shared_from.is_some());
                if is_shared_kv_follower {
                    LayerState::Gqa(GqaKvCache::new(0, 0))
                } else {
                    LayerState::for_layer(layer)
                }
            })
            .collect::<Vec<_>>();
        if let Some(ref stack) = model.mixer_stack {
            stack.init_states(&mut layers);
        }
        Self::with_layers(layers)
    }

    /// Release any residual device or host KV state on Gemma-4 `kv_shared_from` follower layers (`L172.B.1`).
    pub fn release_shared_kv_follower_buffers(&mut self, model: &Model) {
        if let Some(ref gemma4_ext) = model.gemma4_ext {
            for (idx, ls) in self.layers.iter_mut().enumerate() {
                if gemma4_ext
                    .layers
                    .get(idx)
                    .is_some_and(|le| le.kv_shared_from.is_some())
                {
                    ls.detach_device();
                    ls.reset();
                }
            }
        }
    }

    /// Create a zero-copy `CoW` fork (`Rule CoW-1` & `Rule CoW-2`, `L83.B.7`):
    ///
    /// shares every sealed `Arc<MlaKvPage>` in `MlaKvCache` via `Arc::clone` (`0` host float copies)
    /// while deep-cloning the irreversible `KdaRecurrentState` and `KdaConvState` accumulators.
    #[must_use]
    pub fn fork_cow(&self) -> Self {
        let num_layers = self.layers.len();
        Self {
            layers: self.layers.iter().map(LayerState::fork_cow).collect(),
            kv_precision: self.kv_precision,
            prev_topk: self.prev_topk.clone(),
            prev_prev_topk: self.prev_prev_topk.clone(),
            topk_recycle_pool: (0..num_layers.saturating_mul(4))
                .map(|_slot| Vec::with_capacity(8))
                .collect(),
            layer_m_in: self.layer_m_in.clone(),
            h: self.h.clone(),
            h_norm: Vec::new(),
            h_attn: Vec::new(),
            m_in: Vec::new(),
            h_mlp: Vec::new(),
            last_hidden: self.last_hidden.clone(),
            final_normed: Vec::new(),
            ple_tok: self.ple_tok.clone(),
            ple_proj: self.ple_proj.clone(),
            ple_gate: self.ple_gate.clone(),
            qwen4_ple_conv_histories: self.qwen4_ple_conv_histories.clone(),
            decode_input_token: self.decode_input_token,
        }
    }

    /// Create state matching the layer plans of a specific model.
    #[must_use]
    pub fn from_plans(plans: &[LayerPlan]) -> Self {
        Self::with_layers(plans.iter().map(LayerState::for_plan).collect())
    }

    /// Record executed router `top_k` indices for `layer_idx`, rolling the prior step's `prev_topk`
    /// into `prev_prev_topk` without heap allocation (`L76.E.6`).
    pub fn record_layer_topk(&mut self, layer_idx: usize, valid_indices: &[u32]) {
        let pool = &mut self.topk_recycle_pool;
        if let (Some(cur_slot), Some(prev_slot)) = (
            self.prev_topk.get_mut(layer_idx),
            self.prev_prev_topk.get_mut(layer_idx),
        ) {
            std::mem::swap(prev_slot, cur_slot);
            let vec = cur_slot.get_or_insert_with(|| {
                pool.pop()
                    .unwrap_or_else(|| Vec::with_capacity(valid_indices.len()))
            });
            vec.clear();
            vec.extend(valid_indices.iter().map(|&idx| idx as usize));
        }
    }

    /// Preallocate or resize scratch buffers to match `hidden_dim`.
    pub fn ensure_scratch_capacity(&mut self, hidden_dim: usize) {
        for buf in [
            &mut self.h,
            &mut self.h_norm,
            &mut self.h_attn,
            &mut self.m_in,
            &mut self.h_mlp,
            &mut self.last_hidden,
            &mut self.final_normed,
        ] {
            if buf.len() < hidden_dim {
                buf.resize(hidden_dim, 0.0);
            }
        }
    }

    /// Return the active hidden state slice of length `hidden_size`, preferring `last_hidden` over `h`.
    #[must_use]
    pub fn current_hidden_slice(&self, hidden_size: usize) -> Option<&[f32]> {
        self.last_hidden
            .get(..hidden_size)
            .or_else(|| self.h.get(..hidden_size))
    }

    /// Return the active hidden state slice and a mutable borrow to `prev_topk`.
    #[must_use]
    pub fn prerouter_views_mut(
        &mut self,
        hidden_size: usize,
    ) -> (&[f32], &mut [Option<Vec<usize>>]) {
        let slice = self
            .last_hidden
            .get(..hidden_size)
            .or_else(|| self.h.get(..hidden_size))
            .unwrap_or(&[]);
        (slice, &mut self.prev_topk)
    }

    /// Create state matching a model specification.
    #[must_use]
    pub fn from_spec(spec: &ModelSpec) -> Self {
        let layers = spec
            .layers
            .iter()
            .map(|plan| match plan.attention {
                AttentionKind::Gqa => {
                    if let Some(AttentionSpec::Gqa(gqa)) = spec.attn_cfgs.get(plan.attn_cfg.get()) {
                        LayerState::Gqa(GqaKvCache::new(gqa.kv_heads.get(), gqa.head_dim))
                    } else {
                        LayerState::Gqa(GqaKvCache::default())
                    }
                }
                AttentionKind::Mla => {
                    if let Some(AttentionSpec::Mla(mla)) = spec.attn_cfgs.get(plan.attn_cfg.get()) {
                        LayerState::Mla(MlaKvCache::for_dims(MlaTokenDims {
                            latent: mla.kv_lora_rank,
                            rope: mla.qk_rope_head_dim,
                        }))
                    } else {
                        LayerState::Mla(MlaKvCache::new())
                    }
                }
                AttentionKind::Kda => {
                    if let Some(AttentionSpec::Kda(kda)) = spec.attn_cfgs.get(plan.attn_cfg.get())
                        && kda.num_heads.get() > 0
                        && kda.head_dim > 0
                    {
                        let proj_dim = kda.num_heads.get().saturating_mul(kda.head_dim);
                        LayerState::Kda {
                            conv_q: KdaConvState::with_dim(proj_dim),
                            conv_k: KdaConvState::with_dim(proj_dim),
                            conv_v: KdaConvState::with_dim(proj_dim),
                            ssm: KdaRecurrentState::with_dim(kda.num_heads.get(), kda.head_dim),
                        }
                    } else {
                        LayerState::Kda {
                            conv_q: KdaConvState::new(),
                            conv_k: KdaConvState::new(),
                            conv_v: KdaConvState::new(),
                            ssm: KdaRecurrentState::new(),
                        }
                    }
                }
                AttentionKind::Mamba2 => {
                    if let Some(AttentionSpec::Mamba2(m)) = spec.attn_cfgs.get(plan.attn_cfg.get())
                        && m.num_heads.get() > 0
                        && m.head_dim > 0
                    {
                        LayerState::Mamba2(Box::new(Mamba2SsdState::with_conv_kernel(
                            m.num_heads.get(),
                            m.head_dim,
                            m.d_state,
                            m.conv_kernel_size,
                        )))
                    } else {
                        LayerState::Mamba2(Box::new(Mamba2SsdState::with_conv_kernel(
                            1,
                            1,
                            DEFAULT_MAMBA2_D_STATE,
                            DEFAULT_MAMBA2_CONV_KERNEL,
                        )))
                    }
                }
                AttentionKind::Rwkv7 => {
                    if let Some(AttentionSpec::Rwkv7(r)) = spec.attn_cfgs.get(plan.attn_cfg.get())
                        && r.num_heads.get() > 0
                        && r.head_dim > 0
                    {
                        LayerState::Rwkv7(Box::new(Rwkv7State::new(r.num_heads.get(), r.head_dim)))
                    } else {
                        LayerState::Rwkv7(Box::new(Rwkv7State::new(1, 1)))
                    }
                }
            })
            .collect();
        let mut state = Self::with_layers(layers);
        state.ensure_scratch_capacity(spec.dims.hidden_size);
        state
    }

    /// Create state for all model layers from config.
    #[must_use]
    pub fn from_config(config: &ModelConfig) -> Self {
        Self::from_spec(&config.to_spec())
    }

    /// Set the KV cache precision format (`KvPrecision::{F32, Bf16, Fp8E4m3}`) across all layers (`docs/design/training_and_quant.md` §3.2).
    pub fn set_kv_precision(&mut self, precision: KvPrecision) {
        self.kv_precision = precision;
        for layer in &mut self.layers {
            layer.set_kv_precision(precision);
        }
    }

    /// Builder helper to set [`KvPrecision`] across all layers.
    #[must_use]
    pub fn with_kv_precision(mut self, precision: KvPrecision) -> Self {
        self.set_kv_precision(precision);
        self
    }

    /// Return the active [`KvPrecision`] of the first GQA/MLA layer (falling back to `self.kv_precision`).
    #[must_use]
    pub fn kv_precision(&self) -> KvPrecision {
        self.layers
            .iter()
            .find_map(|l| match l {
                LayerState::Gqa(c) => Some(c.precision),
                LayerState::Mla(c) => Some(c.precision),
                LayerState::Kda { .. } | LayerState::Mamba2(_) | LayerState::Rwkv7(_) => None,
            })
            .unwrap_or(self.kv_precision)
    }

    /// Reset all per-layer states back to initial zero values.
    pub fn reset(&mut self) {
        for l in &mut self.layers {
            l.reset();
        }
        for v in self.prev_topk.iter_mut().flatten() {
            v.clear();
        }
        for v in self.prev_prev_topk.iter_mut().flatten() {
            v.clear();
        }
        for m in &mut self.layer_m_in {
            m.fill(0.0);
        }
        self.h.fill(0.0);
        self.h_norm.fill(0.0);
        self.h_attn.fill(0.0);
        self.m_in.fill(0.0);
        self.h_mlp.fill(0.0);
        self.last_hidden.fill(0.0);
        self.final_normed.fill(0.0);
        self.ple_tok.clear();
        self.ple_proj.clear();
        self.ple_gate.clear();
        self.qwen4_ple_conv_histories.clear();
        self.decode_input_token = None;
    }

    /// Return whether any layer state or scratch buffer contains NaN values.
    #[must_use]
    pub fn has_nan(&self) -> bool {
        self.layers.iter().any(LayerState::has_nan)
            || self.h.iter().any(|&v| v.is_nan())
            || self.last_hidden.iter().any(|&v| v.is_nan())
    }

    /// NaN check after a step that appended `tokens` tokens: like [`Self::has_nan`], but GQA
    /// caches only check the rows that step wrote ([`LayerState::has_nan_in_last`]).
    #[must_use]
    pub fn has_nan_after_step(&self, tokens: usize) -> bool {
        self.layers
            .iter()
            .any(|layer| layer.has_nan_in_last(tokens))
            || self.h.iter().any(|&v| v.is_nan())
            || self.last_hidden.iter().any(|&v| v.is_nan())
    }
}

pub use super::state_ops::record_cpu_layer_moe_routing;
