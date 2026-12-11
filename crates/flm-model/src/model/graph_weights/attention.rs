//! Attention layer weights on device.

use std::sync::{Arc, OnceLock};

use flm_common::LayerIdx;
use gpu_compute::{ComputeDevice, TypedBuffer};

use super::{
    quant::{
        DeviceLoraWeights, DevicePackedQ4Weights, DeviceQuantWeights, upload_f32, upload_norm,
    },
    types::{QuantExtent, TensorRole, WeightRef, length_mismatch},
};
use crate::modules::{
    gqa::GqaAttention, kda::KdaAttention, linear::QuantLinear, mla::MlaAttention,
    norm::GpuLowRankNormGate,
};

const ERR_KV_B_DENSE_INIT_MISSING: &str = "LazyMlaKvBDense OnceLock empty after initialization";

/// Device-resident or lazily-materialized dense `f32` `kv_b_proj` weights (`L180.A`).
///
/// When compact 4-bit `kv_b` ([`DevicePackedQ4Weights`]) is present, `kv_b_dense` (`8 MiB/layer`
/// on 8B MLA) is NOT uploaded during model load, decode, or `< 170`-token absorbed prefill
/// (`device_bytes() == 0`), and materializes on demand via [`OnceLock`] only if expanded
/// multi-token MLA prefill (`T >= 170`) or dense fallback executes on that layer.
#[derive(Debug, Clone)]
pub struct LazyMlaKvBDense {
    cell: Arc<OnceLock<Arc<TypedBuffer<f32>>>>,
    what: WeightRef,
}

impl LazyMlaKvBDense {
    /// Construct an already-materialized `kv_b_dense` buffer.
    #[must_use]
    pub fn eager(buf: TypedBuffer<f32>, what: WeightRef) -> Self {
        Self {
            cell: Arc::new(OnceLock::from(Arc::new(buf))),
            what,
        }
    }

    /// Construct an unmaterialized lazy `kv_b_dense` slot (`0` device bytes until requested).
    #[must_use]
    pub fn lazy(what: WeightRef) -> Self {
        Self {
            cell: Arc::new(OnceLock::new()),
            what,
        }
    }

    /// Returns `true` if the dense `f32` buffer has been materialized on the device.
    #[must_use]
    pub fn is_materialized(&self) -> bool {
        self.cell.get().is_some()
    }

    /// Returns `Some(&TypedBuffer<f32>)` if already materialized, without triggering upload.
    #[must_use]
    pub fn get(&self) -> Option<&TypedBuffer<f32>> {
        self.cell.get().map(Arc::as_ref)
    }

    /// Materializes (on first call) and returns the dense `f32` `kv_b_proj` device buffer.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dequantization or device upload fails.
    pub fn get_or_upload(
        &self,
        ctx: &dyn ComputeDevice,
        mla: &MlaAttention,
    ) -> flm_common::Result<&TypedBuffer<f32>> {
        if let Some(existing) = self.cell.get() {
            return Ok(existing.as_ref());
        }
        let uploaded = upload_dequantised(ctx, &mla.kv_b_proj, mla.kv_b_lora.as_ref(), self.what)?;
        let uploaded_bytes = uploaded.size_bytes();
        match self.cell.set(Arc::new(uploaded)) {
            Ok(()) => {
                flm_ops::registry::record_gpu_weight_upload_bytes(uploaded_bytes);
                mla.kv_b_proj.advise_archive_dontneed();
            }
            Err(concurrent) => {
                tracing::debug!(
                    bytes = concurrent.size_bytes(),
                    "LazyMlaKvBDense populated concurrently by another thread"
                );
            }
        }
        self.cell
            .get()
            .map(Arc::as_ref)
            .ok_or_else(|| flm_common::Error::Compute(ERR_KV_B_DENSE_INIT_MISSING.to_owned()))
    }

    /// Total device bytes currently held (`0` when unmaterialized).
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        self.cell.get().map_or(0, |buf| buf.size_bytes())
    }
}

/// Device-resident projection and norm weights for a layer's `DSA` Lightning Indexer (`L201`).
///
/// Owned directly by [`MlaWeights`] so lifetime matches the layer (zero eviction UAF during
/// `CommandStream` recording or `DecodeReplayCache` replay) and VRAM accounting includes every byte.
#[derive(Debug)]
pub struct UploadedDsaProj {
    /// Query indexer projection (`wq_b`: `q_lora_rank -> H_I * d_I`).
    pub wq_b: DeviceQuantWeights,
    /// Key indexer projection (`wk`: `hidden_size -> d_I`).
    pub wk: DeviceQuantWeights,
    /// Key indexer `RMSNorm` gamma weights (`k_norm`: `d_I`).
    pub k_norm: TypedBuffer<f32>,
    /// Per-head indexer weight projection (`weights_proj`: `hidden_size -> H_I`).
    pub weights_proj: DeviceQuantWeights,
}

impl UploadedDsaProj {
    /// Total device memory held by these `DSA` Lightning Indexer weights.
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        self.wq_b
            .device_bytes()
            .saturating_add(self.wk.device_bytes())
            .saturating_add(self.k_norm.size_bytes())
            .saturating_add(self.weights_proj.device_bytes())
    }
}

/// Device-resident weights of one MLA attention block.
#[derive(Debug)]
pub struct MlaWeights {
    /// Query down-projection.
    pub q_a: DeviceQuantWeights,
    /// Query `LoRA` norm scale.
    pub q_a_norm: TypedBuffer<f32>,
    /// Optional low-rank `GatedNorm` weights attached to `q_a_norm`.
    pub q_a_norm_gate: Option<GpuLowRankNormGate>,
    /// Query up-projection.
    pub q_b: DeviceQuantWeights,
    /// Key/value down-projection.
    pub kv_a: DeviceQuantWeights,
    /// Key/value latent norm scale.
    pub kv_a_norm: TypedBuffer<f32>,
    /// Optional low-rank `GatedNorm` weights attached to `kv_a_norm`.
    pub kv_a_norm_gate: Option<GpuLowRankNormGate>,
    /// Lazily-materialized dequantised key/value up-projection, `[num_heads * (nope + v), kv_lora_rank]`.
    pub kv_b_dense: LazyMlaKvBDense,
    /// Compact 4-bit `(w_q, packed_sb)` weights for `kv_b_proj` used by `mla_decode_q4` and `mla_prefill_absorbed_q4`.
    pub kv_b: Option<DevicePackedQ4Weights>,
    /// Concatenated `[q_a; kv_a]` or `[q_a; kv_a; g]` view sharing underlying storage via `sub_view`.
    pub q_kv_a: Option<DeviceQuantWeights>,
    /// True when `q_kv_a` includes `g_proj` as its trailing slice (`[q_a; kv_a; g]`).
    pub q_kv_includes_g: bool,
    /// Optional head gate projection (absent in `DeepSeek`).
    pub g: Option<DeviceQuantWeights>,
    /// Output dense projection.
    pub dense: DeviceQuantWeights,
    /// Optional device-resident `DSA` Lightning Indexer projection weights.
    pub dsa: Option<Arc<UploadedDsaProj>>,
    /// Optional `LoRA` adapter for query up-projection.
    pub q_b_lora: Option<DeviceLoraWeights>,
    /// Optional `LoRA` adapter for head gate projection.
    pub g_lora: Option<DeviceLoraWeights>,
    /// Optional `LoRA` adapter for output dense projection.
    pub dense_lora: Option<DeviceLoraWeights>,
    /// Optional specialized decode and prefill kernels when module dimensions differ from standard 8B registry.
    pub custom_kernels: Option<flm_ops::kernels::mla::MlaCustomKernels>,
}

impl MlaWeights {
    /// Total device memory held by these weights.
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        let g_bytes = match &self.g {
            Some(g) => g.device_bytes(),
            None => 0,
        };
        let kv_b_bytes = self
            .kv_b
            .as_ref()
            .map_or(0, DevicePackedQ4Weights::device_bytes);
        let norm_gate_bytes = self
            .q_a_norm_gate
            .as_ref()
            .map_or(0, GpuLowRankNormGate::device_bytes)
            .saturating_add(
                self.kv_a_norm_gate
                    .as_ref()
                    .map_or(0, GpuLowRankNormGate::device_bytes),
            );
        let mut total = self
            .q_a
            .device_bytes()
            .saturating_add(self.q_a_norm.size_bytes())
            .saturating_add(norm_gate_bytes)
            .saturating_add(self.q_b.device_bytes())
            .saturating_add(self.kv_a.device_bytes())
            .saturating_add(self.kv_a_norm.size_bytes())
            .saturating_add(self.kv_b_dense.device_bytes())
            .saturating_add(kv_b_bytes)
            .saturating_add(g_bytes)
            .saturating_add(self.dense.device_bytes());
        if let Some(ref dsa) = self.dsa {
            total = total.saturating_add(dsa.device_bytes());
        }
        if let Some(ref lora) = self.q_b_lora {
            total = total.saturating_add(lora.device_bytes());
        }
        if let Some(ref lora) = self.g_lora {
            total = total.saturating_add(lora.device_bytes());
        }
        if let Some(ref lora) = self.dense_lora {
            total = total.saturating_add(lora.device_bytes());
        }
        total
    }
}

/// Device-resident weights of one KDA attention block.
#[derive(Debug)]
pub struct KdaWeights {
    /// Query projection.
    pub q: DeviceQuantWeights,
    /// Key projection.
    pub k: DeviceQuantWeights,
    /// Value projection.
    pub v: DeviceQuantWeights,
    /// Forget-gate projection.
    pub f: DeviceQuantWeights,
    /// Write-strength projection.
    pub b: DeviceQuantWeights,
    /// Output-gate projection.
    pub g: DeviceQuantWeights,
    /// Concatenated `[q; k; v; f; g; b]` (or compact `[q; k; v; g; f_head; b]`) view sharing underlying storage.
    pub in_proj: Option<DeviceQuantWeights>,
    /// True when `in_proj` packs `[q(proj); k(proj); v(proj); g(proj); f_head(heads); b(heads)]`.
    pub in_proj_compact_f: bool,
    /// Output projection.
    pub o: DeviceQuantWeights,
    /// Depthwise convolution weights for Q, `[channels, kernel_size]`.
    pub q_conv: TypedBuffer<f32>,
    /// Depthwise convolution weights for K, `[channels, kernel_size]`.
    pub k_conv: TypedBuffer<f32>,
    /// Depthwise convolution weights for V, `[channels, kernel_size]`.
    pub v_conv: TypedBuffer<f32>,
    /// Per-head log decay rates.
    pub a_log: TypedBuffer<f32>,
    /// Per-channel delta-t bias.
    pub dt_bias: TypedBuffer<f32>,
    /// Per-head output norm scale.
    pub o_norm: TypedBuffer<f32>,
    /// Optional `LoRA` adapter on `q_proj`.
    pub q_lora: Option<DeviceLoraWeights>,
    /// Optional `LoRA` adapter on `k_proj`.
    pub k_lora: Option<DeviceLoraWeights>,
    /// Optional `LoRA` adapter on `v_proj`.
    pub v_lora: Option<DeviceLoraWeights>,
    /// Optional `LoRA` adapter on `f_proj`.
    pub f_lora: Option<DeviceLoraWeights>,
    /// Optional `LoRA` adapter on `b_proj`.
    pub b_lora: Option<DeviceLoraWeights>,
    /// Optional `LoRA` adapter on `g_proj`.
    pub g_lora: Option<DeviceLoraWeights>,
    /// Optional `LoRA` adapter on `o_proj`.
    pub o_lora: Option<DeviceLoraWeights>,
}

impl KdaWeights {
    /// Total device memory held by these weights.
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        let in_proj_bytes = match (&self.in_proj, self.in_proj_compact_f) {
            (Some(cat), true) => {
                let f_shares_cat = Arc::ptr_eq(cat.w_q.device_buffer(), self.f.w_q.device_buffer());
                if f_shares_cat {
                    cat.device_bytes()
                } else {
                    cat.device_bytes().saturating_add(self.f.device_bytes())
                }
            }
            _ => [
                self.q.device_bytes(),
                self.k.device_bytes(),
                self.v.device_bytes(),
                self.f.device_bytes(),
                self.b.device_bytes(),
                self.g.device_bytes(),
            ]
            .into_iter()
            .fold(0, u64::saturating_add),
        };
        let base = [
            in_proj_bytes,
            self.o.device_bytes(),
            self.q_conv.size_bytes(),
            self.k_conv.size_bytes(),
            self.v_conv.size_bytes(),
            self.a_log.size_bytes(),
            self.dt_bias.size_bytes(),
            self.o_norm.size_bytes(),
        ]
        .into_iter()
        .fold(0, u64::saturating_add);

        let lora_bytes = [
            &self.q_lora,
            &self.k_lora,
            &self.v_lora,
            &self.f_lora,
            &self.b_lora,
            &self.g_lora,
            &self.o_lora,
        ]
        .into_iter()
        .flatten()
        .map(DeviceLoraWeights::device_bytes)
        .fold(0, u64::saturating_add);

        base.saturating_add(lora_bytes)
    }
}

/// Device-resident weights of one GQA attention block.
#[derive(Debug)]
pub struct GqaWeights {
    /// Query projection.
    pub q: DeviceQuantWeights,
    /// Key projection.
    pub k: DeviceQuantWeights,
    /// Value projection.
    pub v: DeviceQuantWeights,
    /// Concatenated `[q; k; v]` view sharing underlying storage with `q`, `k`, and `v` when aligned.
    pub qkv: Option<DeviceQuantWeights>,
    /// Output projection.
    pub o: DeviceQuantWeights,
    /// Optional Q-norm scale.
    pub q_norm: Option<TypedBuffer<f32>>,
    /// Optional K-norm scale.
    pub k_norm: Option<TypedBuffer<f32>>,
    /// Optional additive output projection bias (`[hidden_size]`, `gpt-oss` `attn_output.bias`).
    pub o_bias: Option<TypedBuffer<f32>>,
    /// Optional per-head learned attention sink logits (`[num_heads]`, `gpt-oss` `attn_sinks.weight`).
    pub attn_sinks: Option<TypedBuffer<f32>>,
    /// Optional `LoRA` adapter on `q_proj`.
    pub q_lora: Option<DeviceLoraWeights>,
    /// Optional `LoRA` adapter on `k_proj`.
    pub k_lora: Option<DeviceLoraWeights>,
    /// Optional `LoRA` adapter on `v_proj`.
    pub v_lora: Option<DeviceLoraWeights>,
    /// Optional `LoRA` adapter on `o_proj`.
    pub o_lora: Option<DeviceLoraWeights>,
}

impl GqaWeights {
    /// Total device memory held by these weights.
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        let extra_f32_bytes = [&self.q_norm, &self.k_norm, &self.o_bias, &self.attn_sinks]
            .into_iter()
            .flatten()
            .map(TypedBuffer::size_bytes)
            .fold(0, u64::saturating_add);
        let base = self
            .q
            .device_bytes()
            .saturating_add(self.k.device_bytes())
            .saturating_add(self.v.device_bytes())
            .saturating_add(self.o.device_bytes())
            .saturating_add(extra_f32_bytes);

        let lora_bytes = [&self.q_lora, &self.k_lora, &self.v_lora, &self.o_lora]
            .into_iter()
            .flatten()
            .map(DeviceLoraWeights::device_bytes)
            .fold(0, u64::saturating_add);

        base.saturating_add(lora_bytes)
    }
}

/// Device-resident attention weights, matching the layer's [`crate::model::AttentionModule`].
#[derive(Debug)]
pub enum AttentionWeights {
    /// Multi-head latent attention.
    Mla(Box<MlaWeights>),
    /// Kimi delta attention.
    Kda(Box<KdaWeights>),
    /// Grouped-query attention.
    Gqa(Box<GqaWeights>),
}

impl AttentionWeights {
    /// Total device memory held by attention weights.
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        match self {
            Self::Mla(mla) => mla.device_bytes(),
            Self::Kda(kda) => kda.device_bytes(),
            Self::Gqa(gqa) => gqa.device_bytes(),
        }
    }
}

/// Upload MLA weights for one layer.
pub(super) fn upload_mla(
    ctx: &dyn ComputeDevice,
    mla: &MlaAttention,
    idx: LayerIdx,
) -> flm_common::Result<MlaWeights> {
    let q_down_ref = WeightRef::layer(idx, TensorRole::MlaQaProj);
    let kv_down_ref = WeightRef::layer(idx, TensorRole::MlaKvAProj);
    let kv_up_ref = WeightRef::layer(idx, TensorRole::MlaKvBProj);
    let q_up_ref = WeightRef::layer(idx, TensorRole::MlaQbProj);
    let g_ref = WeightRef::layer(idx, TensorRole::MlaGProj);
    let dense_ref = WeightRef::layer(idx, TensorRole::MlaDense);

    let (q_kv_a, q_kv_includes_g, q_a, kv_a, g) = if !mla.has_active_lora() && mla.g_lora.is_none()
    {
        if let Some(ref g_proj) = mla.g_proj
            && g_proj.out_features == mla.num_heads
        {
            let (cat, views) = DeviceQuantWeights::upload_concat_with_views(
                ctx,
                &[
                    (&mla.q_a_proj, q_down_ref),
                    (&mla.kv_a_proj_with_mqa, kv_down_ref),
                    (g_proj, g_ref),
                ],
            )?;
            let [q_down_v, kv_down_v, g_v]: [DeviceQuantWeights; 3] =
                views.try_into().map_err(|rem: Vec<DeviceQuantWeights>| {
                    flm_common::Error::Compute(format!(
                        "upload_concat_with_views returned {} views, expected 3",
                        rem.len()
                    ))
                })?;
            let includes_g = cat.is_some();
            (cat, includes_g, q_down_v, kv_down_v, Some(g_v))
        } else {
            let (cat, views) = DeviceQuantWeights::upload_concat_with_views(
                ctx,
                &[
                    (&mla.q_a_proj, q_down_ref),
                    (&mla.kv_a_proj_with_mqa, kv_down_ref),
                ],
            )?;
            let [q_down_v, kv_down_v]: [DeviceQuantWeights; 2] =
                views.try_into().map_err(|rem: Vec<DeviceQuantWeights>| {
                    flm_common::Error::Compute(format!(
                        "upload_concat_with_views returned {} views, expected 2",
                        rem.len()
                    ))
                })?;
            let g_v = mla
                .g_proj
                .as_ref()
                .map(|gp| DeviceQuantWeights::upload(ctx, gp, g_ref))
                .transpose()?;
            (cat, false, q_down_v, kv_down_v, g_v)
        }
    } else {
        let q_down_v = DeviceQuantWeights::upload(ctx, &mla.q_a_proj, q_down_ref)?;
        let kv_down_v = DeviceQuantWeights::upload(ctx, &mla.kv_a_proj_with_mqa, kv_down_ref)?;
        let g_v = mla
            .g_proj
            .as_ref()
            .map(|gp| DeviceQuantWeights::upload(ctx, gp, g_ref))
            .transpose()?;
        (None, false, q_down_v, kv_down_v, g_v)
    };

    let q_b_lora = match mla.q_b_lora.as_ref() {
        Some(l) => Some(DeviceLoraWeights::upload(ctx, l, q_up_ref)?),
        None => None,
    };
    let g_lora = match mla.g_lora.as_ref() {
        Some(l) => Some(DeviceLoraWeights::upload(ctx, l, g_ref)?),
        None => None,
    };
    let dense_lora = match mla.dense_lora.as_ref() {
        Some(l) => Some(DeviceLoraWeights::upload(ctx, l, dense_ref)?),
        None => None,
    };

    let is_standard_dims = mla.is_standard_dims();

    let custom_kernels = if is_standard_dims {
        None
    } else {
        let num_heads = u32::try_from(mla.num_heads)
            .map_err(|e| flm_common::Error::Config(format!("num_heads overflow: {e}")))?;
        let qk_head_dim = u32::try_from(mla.qk_head_dim)
            .map_err(|e| flm_common::Error::Config(format!("qk_head_dim overflow: {e}")))?;
        let nope_dim = u32::try_from(mla.qk_nope_head_dim)
            .map_err(|e| flm_common::Error::Config(format!("qk_nope_dim overflow: {e}")))?;
        let rope_dim = u32::try_from(mla.qk_rope_head_dim)
            .map_err(|e| flm_common::Error::Config(format!("qk_rope_dim overflow: {e}")))?;
        let v_head_dim = u32::try_from(mla.v_head_dim)
            .map_err(|e| flm_common::Error::Config(format!("v_head_dim overflow: {e}")))?;
        let kv_lora_rank = u32::try_from(mla.kv_a_layernorm.dim)
            .map_err(|e| flm_common::Error::Config(format!("kv_lora_rank overflow: {e}")))?;
        Some(flm_ops::kernels::mla::compile_mla_kernels_for_dims(
            ctx,
            num_heads,
            qk_head_dim,
            nope_dim,
            rope_dim,
            v_head_dim,
            kv_lora_rank,
        )?)
    };

    let kv_b = if is_standard_dims
        && !mla.kv_b_proj.is_non_affine4()
        && mla.kv_b_proj.group_size == crate::constants::QUANT_GROUP_SIZE
        && mla
            .kv_a_layernorm
            .dim
            .is_multiple_of(mla.kv_b_proj.group_size)
        && flm_ops::kernels::mla::device_supports_mla_q4(ctx.caps())
    {
        DevicePackedQ4Weights::try_upload(ctx, &mla.kv_b_proj, kv_up_ref)?
    } else {
        None
    };
    let kv_b_dense = if kv_b.is_some() {
        LazyMlaKvBDense::lazy(kv_up_ref)
    } else {
        let dense = upload_dequantised(ctx, &mla.kv_b_proj, mla.kv_b_lora.as_ref(), kv_up_ref)?;
        flm_ops::registry::record_gpu_weight_upload_bytes(dense.size_bytes());
        LazyMlaKvBDense::eager(dense, kv_up_ref)
    };

    let q_a_norm_gate = mla
        .q_a_layernorm
        .lowrank_gate
        .as_ref()
        .map(|gate| GpuLowRankNormGate::upload(ctx, gate))
        .transpose()?;
    let kv_a_norm_gate = mla
        .kv_a_layernorm
        .lowrank_gate
        .as_ref()
        .map(|gate| GpuLowRankNormGate::upload(ctx, gate))
        .transpose()?;

    let dsa = if let Some(ref indexer) = mla.dsa_indexer
        && (indexer.wq_b.is_non_affine4()
            || indexer.wq_b.group_size == crate::constants::QUANT_GROUP_SIZE)
        && (indexer.wk.is_non_affine4()
            || indexer.wk.group_size == crate::constants::QUANT_GROUP_SIZE)
        && (indexer.weights_proj.is_non_affine4()
            || indexer.weights_proj.group_size == crate::constants::QUANT_GROUP_SIZE)
    {
        let wq_b = DeviceQuantWeights::upload(ctx, &indexer.wq_b, q_up_ref)?;
        let wk = DeviceQuantWeights::upload(ctx, &indexer.wk, q_up_ref)?;
        let weights_proj = DeviceQuantWeights::upload(ctx, &indexer.weights_proj, q_up_ref)?;
        let k_norm = upload_norm(
            ctx,
            &indexer.k_norm,
            WeightRef::layer(idx, TensorRole::MlaKvALayernorm),
        )?;
        Some(Arc::new(UploadedDsaProj {
            wq_b,
            wk,
            k_norm,
            weights_proj,
        }))
    } else {
        None
    };

    Ok(MlaWeights {
        q_a,
        q_a_norm: upload_norm(
            ctx,
            &mla.q_a_layernorm,
            WeightRef::layer(idx, TensorRole::MlaQaLayernorm),
        )?,
        q_a_norm_gate,
        q_b: DeviceQuantWeights::upload(ctx, &mla.q_b_proj, q_up_ref)?,
        kv_a,
        kv_a_norm: upload_norm(
            ctx,
            &mla.kv_a_layernorm,
            WeightRef::layer(idx, TensorRole::MlaKvALayernorm),
        )?,
        kv_a_norm_gate,
        kv_b_dense,
        kv_b,
        q_kv_a,
        q_kv_includes_g,
        g,
        dense: DeviceQuantWeights::upload(ctx, &mla.dense, dense_ref)?,
        dsa,
        q_b_lora,
        g_lora,
        dense_lora,
        custom_kernels,
    })
}

/// Dequantise a 4-bit matrix into the dense `f32` layout `mla.wgsl` reads, baking in `LoRA` delta if present.
pub(super) fn upload_dequantised(
    ctx: &dyn ComputeDevice,
    linear: &QuantLinear,
    lora: Option<&crate::modules::lora::LoraDelta>,
    what: WeightRef,
) -> flm_common::Result<TypedBuffer<f32>> {
    let extent = QuantExtent::of(linear, what)?;
    if !linear.is_non_affine4() && linear.w_q.len() != extent.words {
        return Err(length_mismatch(what, extent.words, linear.w_q.len()));
    }
    let elements = linear.out_features.saturating_mul(linear.in_features);
    let mut dense = vec![0.0f32; elements];
    for (row, chunk) in dense.chunks_exact_mut(linear.in_features).enumerate() {
        linear.dequant_row(row, chunk);
    }
    if let Some(lora) = lora {
        for (i, out_row) in dense.chunks_exact_mut(linear.in_features).enumerate() {
            let b_start = i.saturating_mul(lora.rank);
            let b_end = b_start.saturating_add(lora.rank);
            if let Some(row_b) = lora.lora_b.get(b_start..b_end) {
                for (r, &b_val) in row_b.iter().enumerate() {
                    let scaled_b = lora.scale * b_val;
                    let a_start = r.saturating_mul(lora.in_features);
                    let a_end = a_start.saturating_add(lora.in_features);
                    if let Some(row_a) = lora.lora_a.get(a_start..a_end) {
                        for (j, &a_val) in row_a.iter().enumerate() {
                            if let Some(out_val) = out_row.get_mut(j) {
                                *out_val += scaled_b * a_val;
                            }
                        }
                    }
                }
            }
        }
    }
    upload_f32(ctx, &dense, what)
}

#[derive(Debug)]
pub(super) struct KdaLoraWeights(
    pub(super) Option<DeviceLoraWeights>,
    pub(super) Option<DeviceLoraWeights>,
    pub(super) Option<DeviceLoraWeights>,
    pub(super) Option<DeviceLoraWeights>,
    pub(super) Option<DeviceLoraWeights>,
    pub(super) Option<DeviceLoraWeights>,
    pub(super) Option<DeviceLoraWeights>,
);

pub(super) fn upload_kda_lora(
    ctx: &dyn ComputeDevice,
    kda: &KdaAttention,
    idx: LayerIdx,
) -> flm_common::Result<KdaLoraWeights> {
    let q_lora = kda
        .q_lora
        .as_ref()
        .map(|lora| {
            DeviceLoraWeights::upload(ctx, lora, WeightRef::layer(idx, TensorRole::KdaQProj))
        })
        .transpose()?;
    let k_lora = kda
        .k_lora
        .as_ref()
        .map(|lora| {
            DeviceLoraWeights::upload(ctx, lora, WeightRef::layer(idx, TensorRole::KdaKProj))
        })
        .transpose()?;
    let v_lora = kda
        .v_lora
        .as_ref()
        .map(|lora| {
            DeviceLoraWeights::upload(ctx, lora, WeightRef::layer(idx, TensorRole::KdaVProj))
        })
        .transpose()?;
    let f_lora = kda
        .f_lora
        .as_ref()
        .map(|lora| {
            DeviceLoraWeights::upload(ctx, lora, WeightRef::layer(idx, TensorRole::KdaFProj))
        })
        .transpose()?;
    let b_lora = kda
        .b_lora
        .as_ref()
        .map(|lora| {
            DeviceLoraWeights::upload(ctx, lora, WeightRef::layer(idx, TensorRole::KdaBProj))
        })
        .transpose()?;
    let g_lora = kda
        .g_lora
        .as_ref()
        .map(|lora| {
            DeviceLoraWeights::upload(ctx, lora, WeightRef::layer(idx, TensorRole::KdaGProj))
        })
        .transpose()?;
    let o_lora = kda
        .o_lora
        .as_ref()
        .map(|lora| {
            DeviceLoraWeights::upload(ctx, lora, WeightRef::layer(idx, TensorRole::KdaOProj))
        })
        .transpose()?;

    Ok(KdaLoraWeights(
        q_lora, k_lora, v_lora, f_lora, b_lora, g_lora, o_lora,
    ))
}

/// Compacts Qwen linear-attention replicated `f_proj` down to one row per head (`L188.E`).
///
/// Shrinks `[num_heads * head_dim, hidden]` to `[num_heads, hidden]` (`128x` smaller on `Qwen3.5`:
/// `21.2 MB -> 0.16 MB/tok`), decoupled from `supports_aliased_storage_bindings` so `wgpu` and
/// `MoltenVK` also compact.
#[must_use]
pub fn try_compact_qwen_f_proj(kda: &KdaAttention) -> Option<QuantLinear> {
    const BYTES_PER_U32_U64: u64 = 4;
    if !kda.is_qwen
        || kda.num_heads == 0
        || kda.head_dim <= 1
        || kda.proj_dim != kda.num_heads.saturating_mul(kda.head_dim)
        || kda.f_proj.out_features != kda.proj_dim
        || kda.f_proj.group_size == 0
    {
        return None;
    }
    if let Some(crate::modules::linear::RepackedTiles::Affine8(mat)) =
        kda.f_proj.repacked_tile_4x8()
    {
        let words_per_row = mat.in_features.div_euclid(flm_quant::BYTES_PER_U32);
        let groups_per_row = mat.in_features.div_euclid(mat.group_size);
        if words_per_row == 0 || groups_per_row == 0 {
            return None;
        }
        let mut w_q = Vec::with_capacity(kda.num_heads.saturating_mul(words_per_row));
        let mut scales = Vec::with_capacity(kda.num_heads.saturating_mul(groups_per_row));
        let mut biases = Vec::with_capacity(kda.num_heads.saturating_mul(groups_per_row));
        for h in 0..kda.num_heads {
            let row = h.saturating_mul(kda.head_dim);
            let w_start = row.saturating_mul(words_per_row);
            let g_start = row.saturating_mul(groups_per_row);
            w_q.extend_from_slice(mat.w_q.get(w_start..w_start + words_per_row)?);
            scales.extend_from_slice(mat.scales.get(g_start..g_start + groups_per_row)?);
            biases.extend_from_slice(mat.biases.get(g_start..g_start + groups_per_row)?);
        }
        return Some(QuantLinear::from_repacked_tiles(
            crate::modules::linear::RepackedTiles::Affine8(flm_quant::Affine8QuantizedMat {
                w_q,
                scales,
                biases,
                scales_f16: Vec::new(),
                biases_f16: Vec::new(),
                out_features: kda.num_heads,
                in_features: mat.in_features,
                group_size: mat.group_size,
            }),
        ));
    }
    if let Some(crate::modules::linear::RepackedTiles::AffineBits(mat)) =
        kda.f_proj.repacked_tile_4x8()
    {
        let words_per_row = flm_quant::packed_affine_bits_row_words(mat.in_features, mat.bits)?;
        let groups_per_row = match flm_quant::num_groups(mat.in_features, mat.group_size) {
            Ok(groups) => groups,
            Err(err) => {
                tracing::debug!(error = %err, "skipping compact AffineBits KDA f_proj upload");
                return None;
            }
        };
        let mut w_q = Vec::with_capacity(kda.num_heads.saturating_mul(words_per_row));
        let mut scales_f16 = Vec::with_capacity(kda.num_heads.saturating_mul(groups_per_row));
        let mut biases_f16 = Vec::with_capacity(kda.num_heads.saturating_mul(groups_per_row));
        for h in 0..kda.num_heads {
            let row = h.saturating_mul(kda.head_dim);
            let w_start = row.saturating_mul(words_per_row);
            let g_start = row.saturating_mul(groups_per_row);
            w_q.extend_from_slice(mat.w_q.get(w_start..w_start + words_per_row)?);
            scales_f16.extend_from_slice(mat.scales_f16.get(g_start..g_start + groups_per_row)?);
            biases_f16.extend_from_slice(mat.biases_f16.get(g_start..g_start + groups_per_row)?);
        }
        return Some(QuantLinear::from_repacked_tiles(
            crate::modules::linear::RepackedTiles::AffineBits(flm_quant::AffineBitsQuantizedMat {
                bits: mat.bits,
                out_features: kda.num_heads,
                in_features: mat.in_features,
                group_size: mat.group_size,
                w_q,
                scales_f16,
                biases_f16,
                scales_are_bf16: mat.scales_are_bf16,
            }),
        ));
    }
    if kda.f_proj.is_non_affine4() {
        return None;
    }
    let words_per_row = kda
        .f_proj
        .in_features
        .div_euclid(crate::constants::NIBBLES_PER_U32);
    let groups_per_row = kda.f_proj.in_features.div_euclid(kda.f_proj.group_size);
    if words_per_row == 0 || groups_per_row == 0 {
        return None;
    }
    let mut w_q = Vec::with_capacity(kda.num_heads.saturating_mul(words_per_row));
    let mut scales = Vec::with_capacity(kda.num_heads.saturating_mul(groups_per_row));
    let mut biases = Vec::with_capacity(kda.num_heads.saturating_mul(groups_per_row));
    let mut row_wq = vec![0u32; words_per_row];
    let mut row_s = vec![half::bf16::ZERO; groups_per_row];
    let mut row_b = vec![half::bf16::ZERO; groups_per_row];
    let is_dev_uploaded = matches!(
        kda.f_proj.w_q,
        crate::modules::linear::QuantBuffer::DeviceUploaded { .. }
    );
    let dev_buf = if is_dev_uploaded {
        Some(kda.f_proj.device_weights.as_ref()?)
    } else {
        None
    };
    for h in 0..kda.num_heads {
        let row = h.saturating_mul(kda.head_dim);
        let w_start = row.saturating_mul(words_per_row);
        let w_end = w_start.saturating_add(words_per_row);
        if let Some(buf) = dev_buf {
            let w_start_u64 = match u64::try_from(w_start) {
                Ok(val) => val,
                Err(err) => {
                    tracing::warn!(
                        head = h,
                        w_start,
                        error = %err,
                        "compact Qwen f_proj weight word offset overflow; skipping compaction"
                    );
                    return None;
                }
            };
            let Some(byte_off) = w_start_u64.checked_mul(BYTES_PER_U32_U64) else {
                tracing::warn!(
                    head = h,
                    w_start_u64,
                    "compact Qwen f_proj byte offset overflow; skipping compaction"
                );
                return None;
            };
            if let Err(err) = buf
                .device_buffer()
                .read_bytes(byte_off, bytemuck::cast_slice_mut(&mut row_wq))
            {
                tracing::warn!(
                    head = h,
                    byte_off,
                    error = %err,
                    "compact Qwen f_proj device read_bytes failed; skipping compaction"
                );
                return None;
            }
        } else if let Err(err) = kda.f_proj.w_q.copy_elem_range(w_start..w_end, &mut row_wq) {
            tracing::warn!(
                head = h,
                w_start,
                w_end,
                error = %err,
                "compact Qwen f_proj w_q slice read failed; skipping compaction"
            );
            return None;
        }
        let g_start = row.saturating_mul(groups_per_row);
        let g_end = g_start.saturating_add(groups_per_row);
        if let Err(err) = kda
            .f_proj
            .scales
            .copy_elem_range(g_start..g_end, &mut row_s)
        {
            tracing::warn!(
                head = h,
                g_start,
                g_end,
                error = %err,
                "compact Qwen f_proj scales slice read failed; skipping compaction"
            );
            return None;
        }
        if let Err(err) = kda
            .f_proj
            .biases
            .copy_elem_range(g_start..g_end, &mut row_b)
        {
            tracing::warn!(
                head = h,
                g_start,
                g_end,
                error = %err,
                "compact Qwen f_proj biases slice read failed; skipping compaction"
            );
            return None;
        }
        w_q.extend_from_slice(&row_wq);
        scales.extend_from_slice(&row_s);
        biases.extend_from_slice(&row_b);
    }
    Some(QuantLinear {
        in_features: kda.f_proj.in_features,
        out_features: kda.num_heads,
        group_size: kda.f_proj.group_size,
        w_q: w_q.into(),
        scales: scales.into(),
        biases: biases.into(),
        device_weights: None,
    })
}

/// Upload KDA weights for one layer.
pub(super) fn upload_kda(
    ctx: &dyn ComputeDevice,
    kda: &KdaAttention,
    idx: LayerIdx,
) -> flm_common::Result<KdaWeights> {
    const KDA_COMPACT_MIN_BINDINGS: u32 = 12;
    let loras = upload_kda_lora(ctx, kda, idx)?;
    let loras_none = !kda.has_active_lora()
        && loras.0.is_none()
        && loras.1.is_none()
        && loras.2.is_none()
        && loras.3.is_none()
        && loras.4.is_none()
        && loras.5.is_none();
    let native_compact_f = kda.is_qwen && kda.f_proj.out_features == kda.num_heads;
    let derived_compact_f = if !native_compact_f
        && loras_none
        && !matches!(ctx.caps().kind_hint, gpu_compute::DeviceKindHint::Cpu)
        && ctx.caps().max_bindings_per_dispatch >= KDA_COMPACT_MIN_BINDINGS
        && kda.head_dim == flm_ops::kernels::kda::KDA_WORKGROUP_SIZE as usize
    {
        try_compact_qwen_f_proj(kda)
    } else {
        None
    };

    let (in_proj, in_proj_compact_f, q_view, k_view, v_view, f_view, g_view, b_view) =
        if native_compact_f {
            let (cat, views) = DeviceQuantWeights::upload_concat_with_views(
                ctx,
                &[
                    (&kda.q_proj, WeightRef::layer(idx, TensorRole::KdaQProj)),
                    (&kda.k_proj, WeightRef::layer(idx, TensorRole::KdaKProj)),
                    (&kda.v_proj, WeightRef::layer(idx, TensorRole::KdaVProj)),
                    (&kda.g_proj, WeightRef::layer(idx, TensorRole::KdaGProj)),
                    (&kda.f_proj, WeightRef::layer(idx, TensorRole::KdaFProj)),
                    (&kda.b_proj, WeightRef::layer(idx, TensorRole::KdaBProj)),
                ],
            )?;
            let [qv, kv, vv, gv, fv_compact, bv]: [DeviceQuantWeights; 6] = views
                .try_into()
                .map_err(|unfit_views: Vec<DeviceQuantWeights>| {
                    flm_common::Error::Compute(format!(
                        "upload_concat_with_views returned {} views, expected 6",
                        unfit_views.len()
                    ))
                })?;
            let has_compact = cat.is_some() && loras_none;
            let eff_cat = if has_compact { cat } else { None };
            // Zero duplicate `[proj_dim, hidden]` upload: `fv_compact` holds exact `[num_heads, hidden]`.
            (eff_cat, has_compact, qv, kv, vv, fv_compact, gv, bv)
        } else if let Some(ref f_small) = derived_compact_f {
            let (cat, views) = DeviceQuantWeights::upload_concat_with_views(
                ctx,
                &[
                    (&kda.q_proj, WeightRef::layer(idx, TensorRole::KdaQProj)),
                    (&kda.k_proj, WeightRef::layer(idx, TensorRole::KdaKProj)),
                    (&kda.v_proj, WeightRef::layer(idx, TensorRole::KdaVProj)),
                    (&kda.g_proj, WeightRef::layer(idx, TensorRole::KdaGProj)),
                    (f_small, WeightRef::layer(idx, TensorRole::KdaFProj)),
                    (&kda.b_proj, WeightRef::layer(idx, TensorRole::KdaBProj)),
                ],
            )?;
            let [qv, kv, vv, gv, _fv_small, bv]: [DeviceQuantWeights; 6] = views
                .try_into()
                .map_err(|unfit_views: Vec<DeviceQuantWeights>| {
                    flm_common::Error::Compute(format!(
                        "upload_concat_with_views returned {} views, expected 6",
                        unfit_views.len()
                    ))
                })?;
            let fv = DeviceQuantWeights::upload(
                ctx,
                &kda.f_proj,
                WeightRef::layer(idx, TensorRole::KdaFProj),
            )?;
            let has_compact = cat.is_some();
            (cat, has_compact, qv, kv, vv, fv, gv, bv)
        } else {
            let (cat, views) = DeviceQuantWeights::upload_concat_with_views(
                ctx,
                &[
                    (&kda.q_proj, WeightRef::layer(idx, TensorRole::KdaQProj)),
                    (&kda.k_proj, WeightRef::layer(idx, TensorRole::KdaKProj)),
                    (&kda.v_proj, WeightRef::layer(idx, TensorRole::KdaVProj)),
                    (&kda.f_proj, WeightRef::layer(idx, TensorRole::KdaFProj)),
                    (&kda.g_proj, WeightRef::layer(idx, TensorRole::KdaGProj)),
                    (&kda.b_proj, WeightRef::layer(idx, TensorRole::KdaBProj)),
                ],
            )?;
            let [qv, kv, vv, fv, gv, bv]: [DeviceQuantWeights; 6] =
                views
                    .try_into()
                    .map_err(|unfit_views: Vec<DeviceQuantWeights>| {
                        flm_common::Error::Compute(format!(
                            "upload_concat_with_views returned {} views, expected 6",
                            unfit_views.len()
                        ))
                    })?;
            (cat, false, qv, kv, vv, fv, gv, bv)
        };

    Ok(KdaWeights {
        q: q_view,
        k: k_view,
        v: v_view,
        f: f_view,
        b: b_view,
        g: g_view,
        in_proj,
        in_proj_compact_f,
        o: DeviceQuantWeights::upload(
            ctx,
            &kda.o_proj,
            WeightRef::layer(idx, TensorRole::KdaOProj),
        )?,
        q_conv: upload_f32(
            ctx,
            &kda.q_conv_weight,
            WeightRef::layer(idx, TensorRole::KdaQConvWeight),
        )?,
        k_conv: upload_f32(
            ctx,
            &kda.k_conv_weight,
            WeightRef::layer(idx, TensorRole::KdaKConvWeight),
        )?,
        v_conv: upload_f32(
            ctx,
            &kda.v_conv_weight,
            WeightRef::layer(idx, TensorRole::KdaVConvWeight),
        )?,
        a_log: upload_f32(ctx, &kda.a_log, WeightRef::layer(idx, TensorRole::KdaALog))?,
        dt_bias: upload_f32(
            ctx,
            &kda.dt_bias,
            WeightRef::layer(idx, TensorRole::KdaDtBias),
        )?,
        o_norm: upload_norm(
            ctx,
            &kda.o_norm,
            WeightRef::layer(idx, TensorRole::KdaONorm),
        )?,
        q_lora: loras.0,
        k_lora: loras.1,
        v_lora: loras.2,
        f_lora: loras.3,
        b_lora: loras.4,
        g_lora: loras.5,
        o_lora: loras.6,
    })
}

/// Upload GQA weights for one layer.
pub(super) fn upload_gqa(
    ctx: &dyn ComputeDevice,
    gqa: &GqaAttention,
    idx: LayerIdx,
) -> flm_common::Result<GqaWeights> {
    let q_ref = WeightRef::layer(idx, TensorRole::GqaQProj);
    let k_ref = WeightRef::layer(idx, TensorRole::GqaKProj);
    let v_ref = WeightRef::layer(idx, TensorRole::GqaVProj);
    let o_ref = WeightRef::layer(idx, TensorRole::GqaOProj);

    let (qkv, qkv_views) = DeviceQuantWeights::upload_concat_with_views(
        ctx,
        &[
            (&gqa.q_proj, q_ref),
            (&gqa.k_proj, k_ref),
            (&gqa.v_proj, v_ref),
        ],
    )?;
    let [q_proj, k_proj, v_proj]: [DeviceQuantWeights; 3] =
        qkv_views
            .try_into()
            .map_err(|unfit_views: Vec<DeviceQuantWeights>| {
                flm_common::Error::Compute(format!(
                    "upload_concat_with_views returned {} views, expected 3",
                    unfit_views.len()
                ))
            })?;
    let o_proj = DeviceQuantWeights::upload(ctx, &gqa.o_proj, o_ref)?;

    let q_norm = if let Some(ref norm) = gqa.q_norm {
        Some(upload_norm(
            ctx,
            norm,
            WeightRef::layer(idx, TensorRole::GqaQNorm),
        )?)
    } else {
        None
    };
    let k_norm = if let Some(ref norm) = gqa.k_norm {
        Some(upload_norm(
            ctx,
            norm,
            WeightRef::layer(idx, TensorRole::GqaKNorm),
        )?)
    } else {
        None
    };

    let q_lora = gqa
        .q_lora
        .as_ref()
        .map(|lora| DeviceLoraWeights::upload(ctx, lora, q_ref))
        .transpose()?;
    let k_lora = gqa
        .k_lora
        .as_ref()
        .map(|lora| DeviceLoraWeights::upload(ctx, lora, k_ref))
        .transpose()?;
    let v_lora = gqa
        .v_lora
        .as_ref()
        .map(|lora| DeviceLoraWeights::upload(ctx, lora, v_ref))
        .transpose()?;
    let o_lora = gqa
        .o_lora
        .as_ref()
        .map(|lora| DeviceLoraWeights::upload(ctx, lora, o_ref))
        .transpose()?;

    let o_bias = match gqa.o_bias.as_deref() {
        Some(bias) => {
            let what = WeightRef::layer(idx, TensorRole::GqaOBias);
            if bias.len() != gqa.o_proj.out_features {
                return Err(length_mismatch(what, gqa.o_proj.out_features, bias.len()));
            }
            Some(upload_f32(ctx, bias, what)?)
        }
        None => None,
    };
    let attn_sinks = match gqa.attn_sinks.as_deref() {
        Some(sinks) => {
            let what = WeightRef::layer(idx, TensorRole::GqaAttnSinks);
            if sinks.len() != gqa.num_heads {
                return Err(length_mismatch(what, gqa.num_heads, sinks.len()));
            }
            Some(upload_f32(ctx, sinks, what)?)
        }
        None => None,
    };

    Ok(GqaWeights {
        q: q_proj,
        k: k_proj,
        v: v_proj,
        qkv,
        o: o_proj,
        q_norm,
        k_norm,
        o_bias,
        attn_sinks,
        q_lora,
        k_lora,
        v_lora,
        o_lora,
    })
}
