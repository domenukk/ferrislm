//! High-occupancy MLA Split-K scratch cache (`64` tok/split up to `64` splits) and additive
//! low-rank `kv_b_lora` Q4 absorption helpers (`L188.E`).
//!
//! When `kv_b_lora.is_some()` on standard-dimension MLA, applying the low-rank delta
//! `scale * B @ A` additively on top of the compact 4-bit `kv_b` weights (`DevicePackedQ4Weights`)
//! eliminates the `8 MiB/layer` (`48 MiB` on 6 MLA layers) dense `f32` `kv_b_dense` fallback while
//! remaining mathematically exact across both eager and indirect replay decode.

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_ops::kernels::{
    gemv_lora::{GemvLoraParams, LORA_WORKGROUP_SIZE},
    mla::{
        MLA_HEAD_PROJ_STRIDE, MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_NUM_HEADS,
        MLA_QK_HEAD_DIM, MLA_QK_NOPE_DIM, MLA_SPLITK_MAX_SPLITS, MLA_V_HEAD_DIM, MLA_V_PROJ_OFFSET,
    },
};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, ComputeKernel, DeviceBuffer, Dispatch, TypedBuffer,
    layout::{BindingType, TypeLayout},
};

use crate::modules::{
    ComputeResultExt,
    gpu_weight_cache::{FNV_OFFSET_BASIS, fnv_mix_f32_slice},
    lora::LoraDelta,
};

const F32_BYTES_U64: u64 = 4;
const LSE_PAIR_LEN: usize = 2;
const MIN_ALIGN_BYTES: u64 = 256;
const Q_ABSORBED_ELEMS: usize = MLA_NUM_HEADS * MLA_LATENT_CACHE_DIM;
const C_WEIGHTED_ELEMS: usize = MLA_NUM_HEADS * MLA_KV_LORA_RANK;
const LSE_SLOT_BYTES: u64 = (MLA_NUM_HEADS * LSE_PAIR_LEN) as u64 * F32_BYTES_U64;
const LATENT_SLOT_BYTES: u64 = (MLA_NUM_HEADS * MLA_KV_LORA_RANK) as u64 * F32_BYTES_U64;
const ERR_SPAN_BOUNDS: &str = "MLA LoRA sub-span exceeds backing binding bounds";

/// Zero-copy sub-range view over an existing [`Binding`]'s backing device buffer.
pub(super) struct BindingSubSpan<'a> {
    template: &'a dyn Binding,
    offset_bytes: u64,
    size_bytes: u64,
    element_count: usize,
}

impl<'a> BindingSubSpan<'a> {
    fn from_elems(
        template: &'a dyn Binding,
        rel_elem_offset: usize,
        elem_count: usize,
    ) -> flm_common::Result<Self> {
        let rel_bytes = u64::try_from(rel_elem_offset)
            .map_err(|err| flm_common::Error::Config(format!("MLA span offset overflow: {err}")))?
            .checked_mul(F32_BYTES_U64)
            .ok_or_else(|| flm_common::Error::Config(ERR_SPAN_BOUNDS.to_owned()))?;
        let size_bytes = u64::try_from(elem_count)
            .map_err(|err| flm_common::Error::Config(format!("MLA span length overflow: {err}")))?
            .checked_mul(F32_BYTES_U64)
            .ok_or_else(|| flm_common::Error::Config(ERR_SPAN_BOUNDS.to_owned()))?;
        let rel_end = rel_bytes
            .checked_add(size_bytes)
            .ok_or_else(|| flm_common::Error::Config(ERR_SPAN_BOUNDS.to_owned()))?;
        let offset_bytes = template
            .offset_bytes()
            .checked_add(rel_bytes)
            .ok_or_else(|| flm_common::Error::Config(ERR_SPAN_BOUNDS.to_owned()))?;
        let abs_end = offset_bytes
            .checked_add(size_bytes)
            .ok_or_else(|| flm_common::Error::Config(ERR_SPAN_BOUNDS.to_owned()))?;
        if rel_end > template.size_bytes() || abs_end > template.buffer().size_bytes() {
            return Err(flm_common::Error::InvalidShape(format!(
                "{ERR_SPAN_BOUNDS}: rel=[{rel_bytes}..{rel_end}] vs template_len={}",
                template.size_bytes()
            )));
        }
        Ok(Self {
            template,
            offset_bytes,
            size_bytes,
            element_count: elem_count,
        })
    }
}

impl Binding for BindingSubSpan<'_> {
    fn binding_type(&self) -> BindingType {
        self.template.binding_type()
    }

    fn buffer(&self) -> &dyn DeviceBuffer {
        self.template.buffer()
    }

    fn offset_bytes(&self) -> u64 {
        self.offset_bytes
    }

    fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    fn element_layout(&self) -> &'static TypeLayout {
        self.template.element_layout()
    }

    fn element_count(&self) -> usize {
        self.element_count
    }

    fn element_type_name(&self) -> &'static str {
        self.template.element_type_name()
    }
}

/// Stable device-resident Split-K partial buffers sized for up to `MLA_SPLITK_MAX_SPLITS` (`64`).
#[derive(Debug, Clone)]
pub(super) struct SplitKDeviceBuffers {
    pub(super) q_absorbed: TypedBuffer<f32>,
    pub(super) partial_lse: TypedBuffer<f32>,
    pub(super) partial_latent: TypedBuffer<f32>,
}

#[derive(Debug)]
struct CachedMlaSplitKEntry {
    dev_ptr: usize,
    device: Weak<dyn ComputeDevice>,
    buffers: SplitKDeviceBuffers,
}

/// Per-layer, per-device stable scratch cache for high-occupancy (`64` tok/split up to `64` splits)
/// MLA Split-K partials (`L188.E`).
///
/// Keyed by [`Weak`] device reference and owned by [`super::super::MlaAttention`], so dropping the
/// layer immediately frees device memory with zero reference cycles.
#[derive(Debug, Clone, Default)]
pub(crate) struct DeviceMlaSplitKScratch {
    fast: Arc<OnceLock<CachedMlaSplitKEntry>>,
    slow: Arc<Mutex<Vec<CachedMlaSplitKEntry>>>,
}

impl DeviceMlaSplitKScratch {
    /// Returns true when the caller's `partial_lse` and `partial_latent` bindings already hold at
    /// least `required_splits` splits.
    #[must_use]
    pub(super) fn bindings_fit_splits(
        partial_lse: &dyn Binding,
        partial_latent: &dyn Binding,
        required_splits: usize,
    ) -> bool {
        let req = match u64::try_from(required_splits) {
            Ok(val) => val,
            Err(err) => {
                tracing::warn!(required_splits, error = %err, "MLA split count overflow");
                return false;
            }
        };
        partial_lse.size_bytes().div_euclid(LSE_SLOT_BYTES) >= req
            && partial_latent.size_bytes().div_euclid(LATENT_SLOT_BYTES) >= req
    }

    /// Returns stable device-resident Split-K scratch buffers sized for `MLA_SPLITK_MAX_SPLITS`.
    pub(super) fn buffers_for(
        &self,
        device: &Arc<dyn ComputeDevice>,
    ) -> flm_common::Result<SplitKDeviceBuffers> {
        let dev_ptr = Arc::as_ptr(device).cast::<()>() as usize;
        if let Some(fast) = self.fast.get()
            && fast.dev_ptr == dev_ptr
            && fast.device.strong_count() > 0
        {
            return Ok(fast.buffers.clone());
        }
        let key = Arc::downgrade(device);
        let buffers = {
            let mut entries = self.slow.lock().map_err(|err| {
                flm_common::Error::Compute(format!("MLA split-K scratch lock poisoned: {err}"))
            })?;
            entries.retain(|entry| entry.device.strong_count() > 0);
            if let Some(existing) = entries
                .iter()
                .find(|entry| Weak::ptr_eq(&entry.device, &key))
                .map(|entry| entry.buffers.clone())
            {
                if let Err(rejected) = self.fast.set(CachedMlaSplitKEntry {
                    dev_ptr,
                    device: key,
                    buffers: existing.clone(),
                }) {
                    tracing::debug!(
                        dev_ptr = rejected.dev_ptr,
                        "MLA split-K fast scratch slot already initialized for another device"
                    );
                }
                existing
            } else {
                let lse_len = MLA_SPLITK_MAX_SPLITS
                    .saturating_mul(MLA_NUM_HEADS)
                    .saturating_mul(LSE_PAIR_LEN);
                let lat_len = MLA_SPLITK_MAX_SPLITS
                    .saturating_mul(MLA_NUM_HEADS)
                    .saturating_mul(MLA_KV_LORA_RANK);
                let fresh = SplitKDeviceBuffers {
                    q_absorbed: TypedBuffer::<f32>::storage(device.as_ref(), Q_ABSORBED_ELEMS)
                        .compute()?,
                    partial_lse: TypedBuffer::<f32>::storage(device.as_ref(), lse_len).compute()?,
                    partial_latent: TypedBuffer::<f32>::storage(device.as_ref(), lat_len)
                        .compute()?,
                };
                if let Err(rejected) = self.fast.set(CachedMlaSplitKEntry {
                    dev_ptr,
                    device: key.clone(),
                    buffers: fresh.clone(),
                }) {
                    tracing::debug!(
                        dev_ptr = rejected.dev_ptr,
                        "MLA split-K fast scratch slot already initialized; caching in slow list"
                    );
                }
                entries.push(CachedMlaSplitKEntry {
                    dev_ptr,
                    device: key,
                    buffers: fresh.clone(),
                });
                fresh
            }
        };
        Ok(buffers)
    }
}

/// Pre-transposed, alignment-padded device buffers for additive low-rank `kv_b_lora` absorption.
#[derive(Debug, Clone)]
pub(super) struct UploadedKvBLora {
    pub(super) rank: usize,
    pub(super) scale: f32,
    b_k_t_buf: TypedBuffer<f32>,
    b_k_stride: usize,
    a_t_buf: TypedBuffer<f32>,
    a_buf: TypedBuffer<f32>,
    b_v_buf: TypedBuffer<f32>,
    b_v_stride: usize,
    z_buf: TypedBuffer<f32>,
    z_stride: usize,
    pub(super) c_weighted_buf: TypedBuffer<f32>,
}

#[derive(Debug)]
struct CachedKvBLoraEntry {
    device: Weak<dyn ComputeDevice>,
    digest: u64,
    uploaded: UploadedKvBLora,
}

/// Per-layer cache of compact device-resident low-rank `kv_b_lora` factors (`L188.E`).
#[derive(Debug, Clone, Default)]
pub(crate) struct DeviceMlaKvBLoraCache {
    entries: Arc<Mutex<Vec<CachedKvBLoraEntry>>>,
}

const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;

fn kv_b_lora_digest(lora: &LoraDelta) -> u64 {
    let rank_u64 = match u64::try_from(lora.rank) {
        Ok(val) => val,
        Err(err) => {
            tracing::warn!(rank = lora.rank, error = %err, "kv_b_lora rank overflowed u64");
            u64::MAX
        }
    };
    let mut h = FNV_OFFSET_BASIS;
    h ^= rank_u64;
    h = h.wrapping_mul(FNV_PRIME);
    h ^= u64::from(lora.scale.to_bits());
    h = h.wrapping_mul(FNV_PRIME);
    h = fnv_mix_f32_slice(h, &lora.lora_a);
    fnv_mix_f32_slice(h, &lora.lora_b)
}

impl DeviceMlaKvBLoraCache {
    /// Upload (or fetch cached) compact low-rank `kv_b_lora` buffers on `device` (`~144 KiB` vs `8 MiB`).
    pub(super) fn get_or_upload(
        &self,
        device: &Arc<dyn ComputeDevice>,
        lora: &LoraDelta,
    ) -> flm_common::Result<UploadedKvBLora> {
        let expected_out = MLA_NUM_HEADS * MLA_HEAD_PROJ_STRIDE;
        if lora.in_features != MLA_KV_LORA_RANK || lora.out_features != expected_out {
            return Err(flm_common::Error::InvalidShape(format!(
                "kv_b_lora shape mismatch: got [{} -> {}], expected [{MLA_KV_LORA_RANK} -> {expected_out}]",
                lora.in_features, lora.out_features
            )));
        }
        let digest = kv_b_lora_digest(lora);
        let key = Arc::downgrade(device);
        {
            let mut entries = self.entries.lock().map_err(|err| {
                flm_common::Error::Compute(format!("MLA kv_b_lora cache lock poisoned: {err}"))
            })?;
            entries.retain(|entry| entry.device.strong_count() > 0);
            if let Some(existing) = entries
                .iter()
                .find(|entry| Weak::ptr_eq(&entry.device, &key) && entry.digest == digest)
                .map(|entry| entry.uploaded.clone())
            {
                return Ok(existing);
            }
        }

        let align_bytes = device
            .caps()
            .min_storage_buffer_offset_alignment
            .max(MIN_ALIGN_BYTES);
        let align_words = usize::try_from(align_bytes.div_euclid(F32_BYTES_U64))
            .map_err(|err| flm_common::Error::Config(format!("MLA alignment overflow: {err}")))?
            .max(1);
        let rank = lora.rank;
        let key_b_elems = rank.saturating_mul(MLA_QK_NOPE_DIM);
        let key_b_stride = key_b_elems.max(1).next_multiple_of(align_words);
        let mut b_k_t = vec![0.0_f32; MLA_NUM_HEADS.saturating_mul(key_b_stride)];

        let val_b_elems = MLA_V_HEAD_DIM.saturating_mul(rank);
        let val_b_stride = val_b_elems.max(1).next_multiple_of(align_words);
        let mut b_v = vec![0.0_f32; MLA_NUM_HEADS.saturating_mul(val_b_stride)];

        for h in 0..MLA_NUM_HEADS {
            let k_row_base = h.saturating_mul(MLA_HEAD_PROJ_STRIDE);
            let key_dst_base = h.saturating_mul(key_b_stride);
            for i in 0..MLA_QK_NOPE_DIM {
                let src_row = (k_row_base + i).saturating_mul(rank);
                for r in 0..rank {
                    if let (Some(&val), Some(dst)) = (
                        lora.lora_b.get(src_row + r),
                        b_k_t.get_mut(key_dst_base + r * MLA_QK_NOPE_DIM + i),
                    ) {
                        *dst = val;
                    }
                }
            }

            let v_row_base = k_row_base.saturating_add(MLA_V_PROJ_OFFSET);
            let val_dst_base = h.saturating_mul(val_b_stride);
            for i in 0..MLA_V_HEAD_DIM {
                let src_row = (v_row_base + i).saturating_mul(rank);
                let dst_row = val_dst_base + i.saturating_mul(rank);
                if let (Some(src), Some(dst)) = (
                    lora.lora_b.get(src_row..src_row + rank),
                    b_v.get_mut(dst_row..dst_row + rank),
                ) {
                    dst.copy_from_slice(src);
                }
            }
        }

        let mut a_t = vec![0.0_f32; MLA_KV_LORA_RANK.saturating_mul(rank)];
        for r in 0..rank {
            let src_base = r.saturating_mul(MLA_KV_LORA_RANK);
            for k in 0..MLA_KV_LORA_RANK {
                if let (Some(&val), Some(dst)) = (
                    lora.lora_a.get(src_base + k),
                    a_t.get_mut(k.saturating_mul(rank) + r),
                ) {
                    *dst = val;
                }
            }
        }

        let z_stride = rank.max(align_words).next_multiple_of(align_words);
        let uploaded = UploadedKvBLora {
            rank,
            scale: lora.scale,
            b_k_t_buf: TypedBuffer::<f32>::storage_from(device.as_ref(), &b_k_t).compute()?,
            b_k_stride: key_b_stride,
            a_t_buf: TypedBuffer::<f32>::storage_from(device.as_ref(), &a_t).compute()?,
            a_buf: TypedBuffer::<f32>::storage_from(device.as_ref(), &lora.lora_a).compute()?,
            b_v_buf: TypedBuffer::<f32>::storage_from(device.as_ref(), &b_v).compute()?,
            b_v_stride: val_b_stride,
            z_buf: TypedBuffer::<f32>::storage(
                device.as_ref(),
                MLA_NUM_HEADS.saturating_mul(z_stride),
            )
            .compute()?,
            z_stride,
            c_weighted_buf: TypedBuffer::<f32>::storage(device.as_ref(), C_WEIGHTED_ELEMS)
                .compute()?,
        };

        {
            let mut entries = self.entries.lock().map_err(|err| {
                flm_common::Error::Compute(format!("MLA kv_b_lora cache lock poisoned: {err}"))
            })?;
            entries.retain(|entry| {
                entry.device.strong_count() > 0 && !Weak::ptr_eq(&entry.device, &key)
            });
            entries.push(CachedKvBLoraEntry {
                device: key,
                digest,
                uploaded: uploaded.clone(),
            });
        }
        Ok(uploaded)
    }
}

impl UploadedKvBLora {
    /// Adds `scale * (q_nope[h] @ B_K[h]) @ A` into `q_absorbed[h, 0..KV_LORA_RANK]` for all 16 heads.
    pub(super) fn record_absorb_q_delta(
        &self,
        cmd: &mut CommandStream,
        (lora_a_kernel, lora_b_add_kernel): (&dyn ComputeKernel, &dyn ComputeKernel),
        q_full: &dyn Binding,
        q_absorbed: &dyn Binding,
    ) -> flm_common::Result<()> {
        let rank_u32 = u32::try_from(self.rank)
            .map_err(|err| flm_common::Error::Config(format!("kv_b_lora rank overflow: {err}")))?;
        let nope_u32 = u32::try_from(MLA_QK_NOPE_DIM)
            .map_err(|err| flm_common::Error::Config(format!("nope_dim overflow: {err}")))?;
        let kv_rank_u32 = u32::try_from(MLA_KV_LORA_RANK)
            .map_err(|err| flm_common::Error::Config(format!("kv_lora_rank overflow: {err}")))?;

        if !lora_a_kernel
            .as_any()
            .is::<flm_ops::device::cpu::CpuKernel>()
            && flm_ops::metal_decode::supports_metal_decode_msl(cmd.device().as_ref())
            && rank_u32 > 0
            && rank_u32 <= flm_ops::metal_decode::METAL_MLA_KV_B_LORA_MAX_RANK
            && rank_u32.is_multiple_of(4)
            && self.b_k_stride.is_multiple_of(4)
            && q_full.element_layout().size() == Some(4)
            && q_absorbed.element_layout().size() == Some(4)
            && let Ok(num_heads) = u32::try_from(MLA_NUM_HEADS)
            && let Ok(qk_head_dim) = u32::try_from(MLA_QK_HEAD_DIM)
            && let Ok(latent_cache_dim) = u32::try_from(MLA_LATENT_CACHE_DIM)
            && let Ok(b_stride_elems) = u32::try_from(self.b_k_stride)
        {
            let metal_k = flm_ops::metal_decode::get_or_compile_metal_mla_kv_b_lora_kernel(
                cmd.device(),
                flm_ops::metal_decode::MetalMlaKvBLoraKind::AbsorbQ,
            )?;
            let params = flm_ops::metal_decode::MetalMlaKvBLoraParams {
                num_heads,
                qk_head_dim,
                inner_dim: nope_u32,
                kv_lora_rank: kv_rank_u32,
                latent_cache_dim,
                rank: rank_u32,
                b_stride_elems,
                scale: self.scale,
            };
            cmd.dispatch_with(
                metal_k.as_ref(),
                Dispatch::linear(num_heads),
                &[q_full, &self.b_k_t_buf, &self.a_t_buf, q_absorbed],
                bytemuck::bytes_of(&params),
            )
            .compute()?;
            return cmd.barrier_compute().compute();
        }

        let down_params = GemvLoraParams {
            in_features: nope_u32,
            out_features: rank_u32,
            rank: rank_u32,
            scale: 1.0,
        };
        let b_k_elems = self.rank.saturating_mul(MLA_QK_NOPE_DIM);
        for h in 0..MLA_NUM_HEADS {
            let q_nope_h = BindingSubSpan::from_elems(
                q_full,
                h.saturating_mul(MLA_QK_HEAD_DIM),
                MLA_QK_NOPE_DIM,
            )?;
            let b_k_start = h.saturating_mul(self.b_k_stride);
            let b_k_h = self
                .b_k_t_buf
                .sub_view(b_k_start..b_k_start + b_k_elems)
                .compute()?;
            let z_start = h.saturating_mul(self.z_stride);
            let z_h = self
                .z_buf
                .sub_view(z_start..z_start + self.rank)
                .compute()?;
            cmd.dispatch_with(
                lora_a_kernel,
                Dispatch::linear(rank_u32),
                &[&q_nope_h, &b_k_h, &z_h],
                bytemuck::bytes_of(&down_params),
            )
            .compute()?;
        }
        cmd.barrier_compute().compute()?;

        let up_params = GemvLoraParams {
            in_features: nope_u32,
            out_features: kv_rank_u32,
            rank: rank_u32,
            scale: self.scale,
        };
        let b_grid = Dispatch::linear(kv_rank_u32.div_ceil(LORA_WORKGROUP_SIZE));
        for h in 0..MLA_NUM_HEADS {
            let z_start = h.saturating_mul(self.z_stride);
            let z_h = self
                .z_buf
                .sub_view(z_start..z_start + self.rank)
                .compute()?;
            let q_c_h = BindingSubSpan::from_elems(
                q_absorbed,
                h.saturating_mul(MLA_LATENT_CACHE_DIM),
                MLA_KV_LORA_RANK,
            )?;
            cmd.dispatch_with(
                lora_b_add_kernel,
                b_grid,
                &[&z_h, &self.a_t_buf, &q_c_h],
                bytemuck::bytes_of(&up_params),
            )
            .compute()?;
        }
        cmd.barrier_compute().compute()
    }

    /// Adds `scale * B_V[h] @ (A @ c_weighted[h])` into `attn_out[h, 0..V_HEAD_DIM]` for all 16 heads.
    pub(super) fn record_value_out_delta(
        &self,
        cmd: &mut CommandStream,
        (lora_a_kernel, lora_b_add_kernel): (&dyn ComputeKernel, &dyn ComputeKernel),
        attn_out: &dyn Binding,
    ) -> flm_common::Result<()> {
        let rank_u32 = u32::try_from(self.rank)
            .map_err(|err| flm_common::Error::Config(format!("kv_b_lora rank overflow: {err}")))?;
        let kv_rank_u32 = u32::try_from(MLA_KV_LORA_RANK)
            .map_err(|err| flm_common::Error::Config(format!("kv_lora_rank overflow: {err}")))?;
        let v_dim_u32 = u32::try_from(MLA_V_HEAD_DIM)
            .map_err(|err| flm_common::Error::Config(format!("v_head_dim overflow: {err}")))?;

        if !lora_a_kernel
            .as_any()
            .is::<flm_ops::device::cpu::CpuKernel>()
            && flm_ops::metal_decode::supports_metal_decode_msl(cmd.device().as_ref())
            && rank_u32 > 0
            && rank_u32 <= flm_ops::metal_decode::METAL_MLA_KV_B_LORA_MAX_RANK
            && rank_u32.is_multiple_of(4)
            && self.b_v_stride.is_multiple_of(4)
            && attn_out.element_layout().size() == Some(4)
            && let Ok(num_heads) = u32::try_from(MLA_NUM_HEADS)
            && let Ok(b_stride_elems) = u32::try_from(self.b_v_stride)
        {
            let metal_k = flm_ops::metal_decode::get_or_compile_metal_mla_kv_b_lora_kernel(
                cmd.device(),
                flm_ops::metal_decode::MetalMlaKvBLoraKind::ValueOut,
            )?;
            let params = flm_ops::metal_decode::MetalMlaKvBLoraParams {
                num_heads,
                qk_head_dim: 0,
                inner_dim: v_dim_u32,
                kv_lora_rank: kv_rank_u32,
                latent_cache_dim: 0,
                rank: rank_u32,
                b_stride_elems,
                scale: self.scale,
            };
            cmd.dispatch_with(
                metal_k.as_ref(),
                Dispatch::linear(num_heads),
                &[&self.c_weighted_buf, &self.a_buf, &self.b_v_buf, attn_out],
                bytemuck::bytes_of(&params),
            )
            .compute()?;
            return cmd.barrier_compute().compute();
        }

        let down_params = GemvLoraParams {
            in_features: kv_rank_u32,
            out_features: rank_u32,
            rank: rank_u32,
            scale: 1.0,
        };
        for h in 0..MLA_NUM_HEADS {
            let c_start = h.saturating_mul(MLA_KV_LORA_RANK);
            let c_h = self
                .c_weighted_buf
                .sub_view(c_start..c_start + MLA_KV_LORA_RANK)
                .compute()?;
            let z_start = h.saturating_mul(self.z_stride);
            let z_h = self
                .z_buf
                .sub_view(z_start..z_start + self.rank)
                .compute()?;
            cmd.dispatch_with(
                lora_a_kernel,
                Dispatch::linear(rank_u32),
                &[&c_h, &self.a_buf, &z_h],
                bytemuck::bytes_of(&down_params),
            )
            .compute()?;
        }
        cmd.barrier_compute().compute()?;

        let up_params = GemvLoraParams {
            in_features: kv_rank_u32,
            out_features: v_dim_u32,
            rank: rank_u32,
            scale: self.scale,
        };
        let b_grid = Dispatch::linear(v_dim_u32.div_ceil(LORA_WORKGROUP_SIZE));
        let b_v_elems = MLA_V_HEAD_DIM.saturating_mul(self.rank);
        for h in 0..MLA_NUM_HEADS {
            let z_start = h.saturating_mul(self.z_stride);
            let z_h = self
                .z_buf
                .sub_view(z_start..z_start + self.rank)
                .compute()?;
            let b_v_start = h.saturating_mul(self.b_v_stride);
            let b_v_h = self
                .b_v_buf
                .sub_view(b_v_start..b_v_start + b_v_elems)
                .compute()?;
            let out_h = BindingSubSpan::from_elems(
                attn_out,
                h.saturating_mul(MLA_V_HEAD_DIM),
                MLA_V_HEAD_DIM,
            )?;
            cmd.dispatch_with(
                lora_b_add_kernel,
                b_grid,
                &[&z_h, &b_v_h, &out_h],
                bytemuck::bytes_of(&up_params),
            )
            .compute()?;
        }
        cmd.barrier_compute().compute()
    }
}
