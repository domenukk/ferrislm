//! Two-stage sequence Split-K + LSE reduction for small-KV-head GQA/MQA decode (`L188.E`).
//!
//! When `num_kv_heads <= 4` and `seq_len >= SPLITK_DECODE_SEQ_THRESHOLD`, a single-stage grouped
//! dispatch launches only `num_kv_heads` workgroups (`2` WGs on `Qwen3.5` = `12.5%` CU occupancy
//! on a 12-CU GPU). This module partitions the KV history across `split_k in {16, 32}` workgroups
//! per KV head (`32–64` WGs total) using `GQA_HEAD_GROUP_FLAG | ((split_k - 1) << 24)` in stage 1
//! and reduces the per-split `(v_acc, m, l)` partials with zero workgroup barriers in stage 2
//! (`GQA_SPLITK_REDUCE_FLAG`), keeping full compatibility with `DecodeReplayCache` (`INDIRECT_POS`).

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_common::DType;
/// Bit 29 of `GqaParams::sliding_window`: select stage-2 Split-K LSE reduction in `gqa_core.tmpl.wgsl`.
pub(crate) use flm_ops::kernels::attention_gqa::GQA_SPLITK_REDUCE_FLAG;
use flm_ops::kernels::{
    ELEMENTWISE_WORKGROUP_SIZE,
    attention_gqa::{GQA_HEAD_GROUP_FLAG, GQA_OUTPUT_GATE_FLAG, GqaParams},
    elementwise::ElementwiseParams,
    gqa_sinks::{GqaSinkKernelVariant, get_or_compile_gqa_sink_kernel},
    kv_precision::GqaKvQuantParams,
};
use gpu_compute::{Binding, CommandStream, ComputeDevice, ComputeKernel, Dispatch, TypedBuffer};

use super::{
    GqaAttention, GqaRecordBindings, GqaRecordKernels, cache::GqaKvPrecision,
    record::SPLITK_DECODE_SEQ_THRESHOLD, rope_cache::splitk_proxy_for,
};
use crate::modules::ComputeResultExt;
/// Bit shift of `(split_k - 1)` (5 bits, `1..=32` splits) or prefill row tail (3 bits) in `sliding_window`.
pub(crate) const GQA_SPLITK_SHIFT: u32 = 24;
/// Maximum sliding-window value that does not collide with bits `24..31` flags (`16,777,215`).
pub(crate) const GQA_SPLITK_MAX_WINDOW: usize = 0x00FF_FFFF;
/// Maximum `num_kv_heads` that triggers 2-stage sequence Split-K decode (`num_kv_heads in 1..=4`).
pub const GQA_SPLITK_SMALL_KV_HEADS_MAX: usize = 4;
/// Maximum sequence splits supported by the 5-bit `sliding_window` field (`1..=32`).
pub const GQA_SPLITK_MAX_SPLITS: usize = 32;
/// Sequence splits selected for `256 <= seq_len < 1024`.
const GQA_SPLITK_MID_SPLITS: usize = 16;
/// Sequence length at or above which `GQA_SPLITK_MAX_SPLITS` (`32`) splits are used.
const GQA_SPLITK_HIGH_SEQ_THRESHOLD: usize = 1024;
/// Extra elements appended per `(split, q_head)` partial row for `(m_s, l_s)`.
const GQA_SPLITK_PARTIAL_LSE_ELEMS: usize = 2;

/// Number of sequence splits for small-KV-head GQA decode (`1` when single-stage suffices).
#[must_use]
pub const fn gqa_decode_splitk_splits(num_kv_heads: usize, seq_len: usize) -> usize {
    if num_kv_heads == 0
        || num_kv_heads > GQA_SPLITK_SMALL_KV_HEADS_MAX
        || seq_len < SPLITK_DECODE_SEQ_THRESHOLD
    {
        return 1;
    }
    if seq_len >= GQA_SPLITK_HIGH_SEQ_THRESHOLD {
        GQA_SPLITK_MAX_SPLITS
    } else {
        GQA_SPLITK_MID_SPLITS
    }
}

#[derive(Debug)]
struct CachedSplitKBuffer {
    dev_ptr: usize,
    device: Weak<dyn ComputeDevice>,
    buffer: TypedBuffer<f32>,
}

/// Per-layer, per-device stable scratch buffer for 2-stage GQA Split-K partials.
///
/// Allocates once at maximum split capacity (`GQA_SPLITK_MAX_SPLITS * num_heads * (head_dim + 2)`)
/// so the underlying buffer handle never changes across decode steps, preserving
/// `DecodeReplayCache` secondary command-buffer stability. Keyed by [`Weak`] device reference
/// so dropping the layer or device immediately frees device memory with zero reference cycles.
#[derive(Debug, Clone, Default)]
pub(crate) struct DeviceSplitKScratch {
    fast: Arc<OnceLock<CachedSplitKBuffer>>,
    slow: Arc<Mutex<Vec<CachedSplitKBuffer>>>,
}

impl DeviceSplitKScratch {
    /// Returns a device-resident partial buffer with at least `min_elems` `f32` elements.
    pub(super) fn buffer_for(
        &self,
        device: &Arc<dyn ComputeDevice>,
        min_elems: usize,
    ) -> flm_common::Result<TypedBuffer<f32>> {
        let dev_ptr = Arc::as_ptr(device).cast::<()>() as usize;
        if let Some(fast) = self.fast.get()
            && fast.dev_ptr == dev_ptr
            && fast.device.strong_count() > 0
            && fast.buffer.len() >= min_elems
        {
            return Ok(fast.buffer.clone());
        }
        let key = Arc::downgrade(device);
        let buffer = {
            let mut entries = self.slow.lock().map_err(|err| {
                flm_common::Error::Compute(format!("GQA split-K scratch lock poisoned: {err}"))
            })?;
            entries.retain(|entry| entry.device.strong_count() > 0);
            if let Some(existing) = entries
                .iter()
                .find(|entry| Weak::ptr_eq(&entry.device, &key) && entry.buffer.len() >= min_elems)
                .map(|entry| entry.buffer.clone())
            {
                if let Err(rejected) = self.fast.set(CachedSplitKBuffer {
                    dev_ptr,
                    device: key,
                    buffer: existing.clone(),
                }) {
                    tracing::debug!(
                        dev_ptr = rejected.dev_ptr,
                        min_elems,
                        "GQA split-K fast scratch slot already initialized for another device"
                    );
                }
                existing
            } else {
                let fresh =
                    TypedBuffer::<f32>::storage(device.as_ref(), min_elems.max(1)).compute()?;
                if let Err(rejected) = self.fast.set(CachedSplitKBuffer {
                    dev_ptr,
                    device: key.clone(),
                    buffer: fresh.clone(),
                }) {
                    tracing::debug!(
                        dev_ptr = rejected.dev_ptr,
                        min_elems,
                        "GQA split-K fast scratch slot already initialized; caching in slow list"
                    );
                }
                entries.push(CachedSplitKBuffer {
                    dev_ptr,
                    device: key,
                    buffer: fresh.clone(),
                });
                fresh
            }
        };
        Ok(buffer)
    }
}

/// Geometry and flags forwarded from `GqaAttention::record_attn_and_out`.
#[derive(Debug, Clone, Copy)]
pub(super) struct GqaSplitKDispatchMeta {
    pub(super) seq_len: usize,
    pub(super) seq_len_u32: u32,
    pub(super) num_heads_u32: u32,
    pub(super) num_kv_heads_u32: u32,
    pub(super) head_dim_u32: u32,
    pub(super) sliding_window_u32: u32,
    pub(super) precision: GqaKvPrecision,
    pub(super) is_cpu: bool,
}

impl GqaAttention {
    /// Attempts to record true 2-stage sequence Split-K + LSE reduction for small-KV-head GQA
    /// decode (`num_kv_heads <= 4`, `seq_len >= 256`, `head_dim <= 256`, `F32` activations).
    ///
    /// Returns `Ok(true)` when both stage 1, the inter-stage compute barrier, and stage 2
    /// (including fused sigmoid output gating when `self.attn_output_gate` is set) were recorded.
    pub(super) fn try_record_gqa_splitk_two_stage(
        &self,
        cmd: &mut CommandStream,
        kernels: &GqaRecordKernels<'_>,
        bindings: &GqaRecordBindings<'_>,
        meta: GqaSplitKDispatchMeta,
        preuploaded_sinks: Option<&dyn Binding>,
    ) -> flm_common::Result<bool> {
        let split_k = gqa_decode_splitk_splits(self.num_kv_heads, meta.seq_len);
        if meta.is_cpu
            || meta.precision == GqaKvPrecision::WhtKv4
            || kernels.dtype != DType::F32
            || split_k < 2
            || self.sliding_window > GQA_SPLITK_MAX_WINDOW
            || !self.uses_grouped_decode(kernels.gqa_decode.workgroup_size()[0])
        {
            return Ok(false);
        }
        let split_k_u32 = u32::try_from(split_k)
            .map_err(|e| flm_common::Error::Config(format!("GQA split_k overflow: {e}")))?;
        let partial_elems = GQA_SPLITK_MAX_SPLITS
            .checked_mul(self.num_heads)
            .and_then(|v| v.checked_mul(self.head_dim.saturating_add(GQA_SPLITK_PARTIAL_LSE_ELEMS)))
            .ok_or_else(|| {
                flm_common::Error::Config("GQA split-K scratch size overflow".to_owned())
            })?;
        let partial_buf = self
            .device_splitk_scratch
            .buffer_for(cmd.device(), partial_elems)?;

        let split_bits = (split_k_u32 - 1) << GQA_SPLITK_SHIFT;
        let stage1_window = meta.sliding_window_u32 | GQA_HEAD_GROUP_FLAG | split_bits;
        let stage1_grid = Dispatch::x(meta.num_kv_heads_u32.saturating_mul(split_k_u32));

        if meta.precision == GqaKvPrecision::F32 {
            let stage1_params = GqaParams {
                seq_len: meta.seq_len_u32,
                num_heads: meta.num_heads_u32,
                num_kv_heads: meta.num_kv_heads_u32,
                head_dim: meta.head_dim_u32,
                scale: self.scale,
                softcap: self.softcap,
                sliding_window: stage1_window,
            };
            let proxy = splitk_proxy_for(kernels.gqa_decode_registry);
            cmd.dispatch_with(
                &proxy,
                stage1_grid,
                &[
                    bindings.scratch.q,
                    bindings.cache.k_slice,
                    bindings.cache.v_slice,
                    &partial_buf,
                ],
                bytemuck::bytes_of(&stage1_params),
            )
            .compute()?;
        } else {
            let splitk_bf16 = matches!(meta.precision, GqaKvPrecision::Bf16)
                .then(|| splitk_proxy_for(kernels.gqa_decode_bf16_registry));
            let splitk_fp8 =
                (!matches!(meta.precision, GqaKvPrecision::Bf16 | GqaKvPrecision::F32))
                    .then(|| splitk_proxy_for(kernels.gqa_decode_fp8_registry));
            let (kv_mode, sub_mode, kernel): (u32, u32, &dyn ComputeKernel) = match meta.precision {
                GqaKvPrecision::Bf16 => (
                    0,
                    0,
                    splitk_bf16
                        .as_ref()
                        .map_or(kernels.gqa_decode_bf16, |proxy| proxy),
                ),
                GqaKvPrecision::Fp8E4m3 => (
                    0,
                    1,
                    splitk_fp8
                        .as_ref()
                        .map_or(kernels.gqa_decode_fp8_e4m3, |proxy| proxy),
                ),
                GqaKvPrecision::Q8_0 => (
                    1,
                    0,
                    splitk_fp8
                        .as_ref()
                        .map_or(kernels.gqa_decode_fp8_e4m3, |proxy| proxy),
                ),
                GqaKvPrecision::Q4_0 => (
                    2,
                    0,
                    splitk_fp8
                        .as_ref()
                        .map_or(kernels.gqa_decode_fp8_e4m3, |proxy| proxy),
                ),
                GqaKvPrecision::Iq4Nl => (
                    2,
                    1,
                    splitk_fp8
                        .as_ref()
                        .map_or(kernels.gqa_decode_fp8_e4m3, |proxy| proxy),
                ),
                GqaKvPrecision::F32 => (0, 0, kernels.gqa_decode),
                GqaKvPrecision::WhtKv4 => return Ok(false),
            };
            let kv_params = GqaKvQuantParams {
                seq_len: meta.seq_len_u32,
                num_heads: meta.num_heads_u32,
                num_kv_heads: meta.num_kv_heads_u32,
                head_dim: meta.head_dim_u32,
                scale: self.scale,
                softcap: self.softcap,
                sliding_window: stage1_window,
                k_scale: 1.0,
                v_scale: 1.0,
                pad0: kv_mode,
                pad1: sub_mode,
                pad2: 0,
            };
            cmd.dispatch_with(
                kernel,
                stage1_grid,
                &[
                    bindings.scratch.q,
                    bindings.cache.k_slice,
                    bindings.cache.v_slice,
                    &partial_buf,
                ],
                bytemuck::bytes_of(&kv_params),
            )
            .compute()?;
        }

        cmd.barrier_compute().compute()?;

        let gate_flag = if self.attn_output_gate {
            GQA_OUTPUT_GATE_FLAG
        } else {
            0
        };
        let stage2_params = GqaParams {
            seq_len: split_k_u32,
            num_heads: meta.num_heads_u32,
            num_kv_heads: meta.num_kv_heads_u32,
            head_dim: meta.head_dim_u32,
            scale: self.scale,
            softcap: self.softcap,
            sliding_window: meta.sliding_window_u32
                | GQA_SPLITK_REDUCE_FLAG
                | split_bits
                | gate_flag,
        };
        if let Some(ref sinks) = self.attn_sinks {
            let device = Arc::clone(cmd.device());
            let cached_sinks = match preuploaded_sinks {
                Some(_) => None,
                None => Some(self.device_qkv_biases.sinks.buffer_for(&device, sinks)?),
            };
            let sinks_bind: &dyn Binding = match (preuploaded_sinks, cached_sinks.as_ref()) {
                (Some(b), _) => b,
                (None, Some(b)) => b,
                (None, None) => {
                    return Err(flm_common::Error::Compute(
                        "GQA Split-K stage2 missing attn_sinks binding".to_owned(),
                    ));
                }
            };
            let sink_kernel = get_or_compile_gqa_sink_kernel(
                &device,
                GqaSinkKernelVariant::DenseDecode {
                    indirect_pos: false,
                },
            )?;
            cmd.dispatch_with(
                sink_kernel.as_ref(),
                Dispatch::x(meta.num_heads_u32),
                &[
                    bindings.scratch.q,
                    &partial_buf,
                    &partial_buf,
                    bindings.scratch.attn_out,
                    sinks_bind,
                ],
                bytemuck::bytes_of(&stage2_params),
            )
            .compute()?;
        } else {
            cmd.dispatch_with(
                kernels.gqa_decode,
                Dispatch::x(meta.num_heads_u32),
                &[
                    bindings.scratch.q,
                    &partial_buf,
                    &partial_buf,
                    bindings.scratch.attn_out,
                ],
                bytemuck::bytes_of(&stage2_params),
            )
            .compute()?;
        }
        cmd.barrier_compute().compute()?;

        Ok(true)
    }

    /// Single-stage GQA decode attention across F32, packed KV, and WHT-KV4 caches (with optional
    /// per-head learned attention sinks).
    pub(super) fn record_attn_single_stage(
        &self,
        cmd: &mut CommandStream,
        kernels: &GqaRecordKernels<'_>,
        bindings: &GqaRecordBindings<'_>,
        meta: GqaSplitKDispatchMeta,
        (use_splitk, fuse_output_gate): (bool, bool),
        preuploaded_sinks: Option<&dyn Binding>,
    ) -> flm_common::Result<()> {
        let gate_flag = if fuse_output_gate {
            GQA_OUTPUT_GATE_FLAG
        } else {
            0
        };
        let (grid, window) = if meta.is_cpu {
            (Dispatch::x(meta.num_kv_heads_u32), meta.sliding_window_u32)
        } else if (use_splitk || self.num_kv_heads >= 8)
            && self.uses_grouped_decode(kernels.gqa_decode.workgroup_size()[0])
        {
            (
                Dispatch::x(meta.num_kv_heads_u32),
                meta.sliding_window_u32 | GQA_HEAD_GROUP_FLAG | gate_flag,
            )
        } else {
            (
                Dispatch::x(meta.num_heads_u32),
                meta.sliding_window_u32 | gate_flag,
            )
        };

        if meta.precision == GqaKvPrecision::WhtKv4 {
            let cached_sinks = match (preuploaded_sinks, self.attn_sinks.as_deref()) {
                (Some(_), _) | (None, None) => None,
                (None, Some(s)) => Some(
                    self.device_qkv_biases
                        .sinks
                        .buffer_for(&Arc::clone(cmd.device()), s)?,
                ),
            };
            let sinks_bind =
                preuploaded_sinks.or_else(|| cached_sinks.as_ref().map(|b| -> &dyn Binding { b }));
            super::wht_cache::record_gqa_wht_kv4_decode(
                cmd,
                bindings.scratch.q,
                bindings.cache.k_slice,
                bindings.cache.v_slice,
                bindings.scratch.attn_out,
                sinks_bind,
                super::wht_cache::GqaWhtDecodeConfig {
                    seq_len: meta.seq_len_u32,
                    num_heads: meta.num_heads_u32,
                    num_kv_heads: meta.num_kv_heads_u32,
                    head_dim: meta.head_dim_u32,
                    scale: self.scale,
                    softcap: self.softcap,
                    sliding_window: meta.sliding_window_u32,
                    cap_tokens: 0,
                },
            )?;
            return cmd.barrier_compute().compute();
        }
        if self.attn_sinks.is_some() {
            return self.record_attn_single_stage_sinks(
                cmd,
                bindings,
                meta,
                grid,
                window,
                preuploaded_sinks,
            );
        }
        if meta.precision == GqaKvPrecision::F32 {
            let gqa_params = GqaParams {
                seq_len: meta.seq_len_u32,
                num_heads: meta.num_heads_u32,
                num_kv_heads: meta.num_kv_heads_u32,
                head_dim: meta.head_dim_u32,
                scale: self.scale,
                softcap: self.softcap,
                sliding_window: window,
            };
            let splitk_holder = use_splitk.then(|| splitk_proxy_for(kernels.gqa_decode_registry));
            let kernel: &dyn ComputeKernel = match splitk_holder.as_ref() {
                Some(proxy) => proxy,
                None => kernels.gqa_decode,
            };
            cmd.dispatch_with(
                kernel,
                grid,
                &[
                    bindings.scratch.q,
                    bindings.cache.k_slice,
                    bindings.cache.v_slice,
                    bindings.scratch.attn_out,
                ],
                bytemuck::bytes_of(&gqa_params),
            )
            .compute()?;
        } else {
            let splitk_bf16 = use_splitk
                .then(|| {
                    matches!(meta.precision, GqaKvPrecision::Bf16)
                        .then(|| splitk_proxy_for(kernels.gqa_decode_bf16_registry))
                })
                .flatten();
            let splitk_fp8 = use_splitk
                .then(|| {
                    (!matches!(meta.precision, GqaKvPrecision::Bf16 | GqaKvPrecision::F32))
                        .then(|| splitk_proxy_for(kernels.gqa_decode_fp8_registry))
                })
                .flatten();
            let (kv_mode, sub_mode, kernel): (u32, u32, &dyn ComputeKernel) = match meta.precision {
                GqaKvPrecision::Bf16 => (
                    0u32,
                    0u32,
                    splitk_bf16
                        .as_ref()
                        .map_or(kernels.gqa_decode_bf16, |proxy| proxy),
                ),
                GqaKvPrecision::Fp8E4m3 => (
                    0u32,
                    1u32,
                    splitk_fp8
                        .as_ref()
                        .map_or(kernels.gqa_decode_fp8_e4m3, |proxy| proxy),
                ),
                GqaKvPrecision::Q8_0 => (
                    1u32,
                    0u32,
                    splitk_fp8
                        .as_ref()
                        .map_or(kernels.gqa_decode_fp8_e4m3, |proxy| proxy),
                ),
                GqaKvPrecision::Q4_0 => (
                    2u32,
                    0u32,
                    splitk_fp8
                        .as_ref()
                        .map_or(kernels.gqa_decode_fp8_e4m3, |proxy| proxy),
                ),
                GqaKvPrecision::Iq4Nl => (
                    2u32,
                    1u32,
                    splitk_fp8
                        .as_ref()
                        .map_or(kernels.gqa_decode_fp8_e4m3, |proxy| proxy),
                ),
                GqaKvPrecision::F32 | GqaKvPrecision::WhtKv4 => (0u32, 0u32, kernels.gqa_decode),
            };
            let kv_params = GqaKvQuantParams {
                seq_len: meta.seq_len_u32,
                num_heads: meta.num_heads_u32,
                num_kv_heads: meta.num_kv_heads_u32,
                head_dim: meta.head_dim_u32,
                scale: self.scale,
                softcap: self.softcap,
                sliding_window: window,
                k_scale: 1.0,
                v_scale: 1.0,
                pad0: kv_mode,
                pad1: sub_mode,
                pad2: 0,
            };
            cmd.dispatch_with(
                kernel,
                grid,
                &[
                    bindings.scratch.q,
                    bindings.cache.k_slice,
                    bindings.cache.v_slice,
                    bindings.scratch.attn_out,
                ],
                bytemuck::bytes_of(&kv_params),
            )
            .compute()?;
        }

        cmd.barrier_compute().compute()
    }

    /// Single-stage GQA decode attention when per-head learned attention sinks (`attn_sinks`)
    /// are attached (binding 4 = `attn_sinks`).
    pub(super) fn record_attn_single_stage_sinks(
        &self,
        cmd: &mut CommandStream,
        bindings: &GqaRecordBindings<'_>,
        meta: GqaSplitKDispatchMeta,
        grid: Dispatch,
        window: u32,
        preuploaded_sinks: Option<&dyn Binding>,
    ) -> flm_common::Result<()> {
        let Some(ref sinks) = self.attn_sinks else {
            return Err(flm_common::Error::Config(
                "record_attn_single_stage_sinks called without attn_sinks".to_owned(),
            ));
        };
        let device = Arc::clone(cmd.device());
        let cached_sinks = match preuploaded_sinks {
            Some(_) => None,
            None => Some(self.device_qkv_biases.sinks.buffer_for(&device, sinks)?),
        };
        let sinks_bind: &dyn Binding = match (preuploaded_sinks, cached_sinks.as_ref()) {
            (Some(b), _) => b,
            (None, Some(b)) => b,
            (None, None) => {
                return Err(flm_common::Error::Compute(
                    "GQA single-stage decode missing attn_sinks binding".to_owned(),
                ));
            }
        };
        if meta.precision == GqaKvPrecision::F32 {
            let gqa_params = GqaParams {
                seq_len: meta.seq_len_u32,
                num_heads: meta.num_heads_u32,
                num_kv_heads: meta.num_kv_heads_u32,
                head_dim: meta.head_dim_u32,
                scale: self.scale,
                softcap: self.softcap,
                sliding_window: window,
            };
            let kernel = get_or_compile_gqa_sink_kernel(
                &device,
                GqaSinkKernelVariant::DenseDecode {
                    indirect_pos: false,
                },
            )?;
            cmd.dispatch_with(
                kernel.as_ref(),
                grid,
                &[
                    bindings.scratch.q,
                    bindings.cache.k_slice,
                    bindings.cache.v_slice,
                    bindings.scratch.attn_out,
                    sinks_bind,
                ],
                bytemuck::bytes_of(&gqa_params),
            )
            .compute()?;
        } else {
            let (kv_mode, sub_mode, is_fp8) = match meta.precision {
                GqaKvPrecision::Fp8E4m3 => (0u32, 1u32, true),
                GqaKvPrecision::Q8_0 => (1u32, 0u32, true),
                GqaKvPrecision::Q4_0 => (2u32, 0u32, true),
                GqaKvPrecision::Iq4Nl => (2u32, 1u32, true),
                GqaKvPrecision::Bf16 | GqaKvPrecision::F32 | GqaKvPrecision::WhtKv4 => {
                    (0u32, 0u32, false)
                }
            };
            let kernel = get_or_compile_gqa_sink_kernel(
                &device,
                GqaSinkKernelVariant::PackedDecode {
                    is_fp8,
                    indirect_pos: false,
                },
            )?;
            let kv_params = GqaKvQuantParams {
                seq_len: meta.seq_len_u32,
                num_heads: meta.num_heads_u32,
                num_kv_heads: meta.num_kv_heads_u32,
                head_dim: meta.head_dim_u32,
                scale: self.scale,
                softcap: self.softcap,
                sliding_window: window,
                k_scale: 1.0,
                v_scale: 1.0,
                pad0: kv_mode,
                pad1: sub_mode,
                pad2: 0,
            };
            cmd.dispatch_with(
                kernel.as_ref(),
                grid,
                &[
                    bindings.scratch.q,
                    bindings.cache.k_slice,
                    bindings.cache.v_slice,
                    bindings.scratch.attn_out,
                    sinks_bind,
                ],
                bytemuck::bytes_of(&kv_params),
            )
            .compute()?;
        }
        cmd.barrier_compute().compute()
    }

    /// Adds optional `o_bias` onto `out_y` after `o_proj` completes.
    pub(super) fn record_o_bias_if_present(
        &self,
        cmd: &mut CommandStream,
        add_kernel: &dyn ComputeKernel,
        out_y: &dyn Binding,
        hidden_u32: u32,
        preuploaded_o_bias: Option<&dyn Binding>,
    ) -> flm_common::Result<()> {
        let Some(ref o_bias) = self.o_bias else {
            return Ok(());
        };
        let bias_len = u32::try_from(o_bias.len())
            .map_err(|e| flm_common::Error::Config(format!("GQA o_bias len overflow: {e}")))?;
        if bias_len < hidden_u32 {
            return Err(flm_common::Error::InvalidShape(format!(
                "GQA o_bias length {bias_len} smaller than hidden_size {hidden_u32}"
            )));
        }
        let cached_bias = match preuploaded_o_bias {
            Some(_) => None,
            None => Some(
                self.device_qkv_biases
                    .o
                    .buffer_for(&Arc::clone(cmd.device()), o_bias)?,
            ),
        };
        let bias_bind: &dyn Binding = match (preuploaded_o_bias, cached_bias.as_ref()) {
            (Some(b), _) => b,
            (None, Some(b)) => b,
            (None, None) => {
                return Err(flm_common::Error::Compute(
                    "GQA o_bias dispatch missing buffer binding".to_owned(),
                ));
            }
        };
        let add_params = ElementwiseParams {
            num_elements: hidden_u32,
            alpha: 0.0,
        };
        cmd.barrier_compute().compute()?;
        cmd.dispatch_with(
            add_kernel,
            Dispatch::x(hidden_u32.div_ceil(ELEMENTWISE_WORKGROUP_SIZE)),
            &[bias_bind, out_y],
            bytemuck::bytes_of(&add_params),
        )
        .compute()?;
        cmd.barrier_compute().compute()
    }
}
