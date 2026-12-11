//! GPU command recording of a [`GqaAttention`] core over a whole prefill block of tokens.
//!
//! The per-token recorder ([`GqaAttention::record_decode`]) projects, normalises, rotates, caches
//! and attends one token per call, attending with a decode kernel that walks the history serially.
//! Prefill instead records each stage once for a block of `rows` consecutive tokens: the Q/K head
//! norms and `RoPE` over all rows, one KV-cache write for the block (`f32`, or packed to `Bf16` /
//! `Fp8E4m3`), the causal attention of every `(head, row)` pair in a single dispatch
//! (`gqa_prefill_chunk*`), and the output gate. Projections are batched GEMMs owned by the
//! caller; this module records everything between them.

use flm_common::DType;
use flm_ops::{
    kernels::{
        ELEMENTWISE_WORKGROUP_SIZE,
        attention_gqa::{GqaParams, get_or_compile_gqa_prefill_chunk_kernel},
        elementwise::ElementwiseParams,
        gqa_sinks::{GqaSinkKernelVariant, get_or_compile_gqa_sink_kernel},
        kv_precision::{
            GqaKvQuantParams, KV_CACHE_WRITE_WORKGROUP_SIZE, KvCacheWriteF32Params,
            get_or_compile_gqa_prefill_chunk_packed_kernel,
            get_or_compile_kv_cache_write_f32_kernel,
        },
    },
    registry::KernelRegistry,
};
use gpu_compute::{Binding, CommandStream, Dispatch};

use super::{
    GqaAttention, GqaCacheBindings, GqaNormBindings, GqaRecordKernels,
    cache::GqaKvPrecision,
    record::{PACK_KV_WORKGROUP_SIZE, PackKvParams, get_or_compile_pack_kernel},
};
use crate::modules::ComputeResultExt;

/// Output-gate logits of a block: element `offset + i` of `logits` gates attention output
/// element `i` (`out[i] *= sigmoid(logits[offset + i])`).
#[derive(Debug, Clone, Copy)]
pub struct GqaBatchGate<'a> {
    /// Buffer holding the gate logits.
    pub logits: &'a dyn Binding,
    /// Element offset of the block's first gate logit in `logits`; positive and exact in `f32`.
    pub offset: usize,
}

/// Buffers of one block of `rows` tokens, all token-major.
#[derive(Debug, Clone, Copy)]
pub struct GqaBatchBindings<'a> {
    /// Query heads `[rows, num_heads, head_dim]`, normalised and rotated in place.
    pub q: &'a dyn Binding,
    /// Key heads `[rows, num_kv_heads, head_dim]`, normalised and rotated in place.
    pub k: &'a dyn Binding,
    /// Value heads `[rows, num_kv_heads, head_dim]`.
    pub v: &'a dyn Binding,
    /// Output-gate logits when the layer gates its attention output.
    pub gate: Option<GqaBatchGate<'a>>,
    /// Q/K head-norm weights.
    pub norm: GqaNormBindings<'a>,
    /// The layer's KV cache and its key/value halves.
    pub cache: GqaCacheBindings<'a>,
    /// Storage format of `cache`: `F32`, `Bf16` or `Fp8E4m3`
    /// (see [`GqaAttention::supports_batched_cache`]).
    pub precision: GqaKvPrecision,
    /// Word offset of the value half inside `cache.kv_cache`.
    pub value_offset: usize,
    /// Attention output `[rows, num_heads, head_dim]`.
    pub attn_out: &'a dyn Binding,
}

fn to_u32(value: usize, what: &str) -> flm_common::Result<u32> {
    u32::try_from(value).map_err(|e| flm_common::Error::Config(format!("GQA batch {what}: {e}")))
}

/// `value` as `f32`, exact for every integer below `2^24` (the `f32` significand); `None` above.
fn exact_f32(value: usize) -> Option<f32> {
    if value >= 1 << f32::MANTISSA_DIGITS {
        return None;
    }
    let high = match u16::try_from(value >> 16) {
        Ok(v) => v,
        Err(_overflow) => return None,
    };
    let low = match u16::try_from(value & usize::from(u16::MAX)) {
        Ok(v) => v,
        Err(_overflow) => return None,
    };
    Some(f32::from(high).mul_add(65_536.0, f32::from(low)))
}

impl GqaAttention {
    /// Record the GQA core (Q/K head norms, `RoPE`, KV-cache write, causal attention and output
    /// gate) for the `rows` consecutive tokens at positions `start ..`, attending each over the
    /// cached history `0 ..= position`.
    ///
    /// The caller records the Q/K/V (and gate) projections into `bindings` before this call and
    /// the output projection of `bindings.attn_out` after it. The cache must have room for
    /// `start + rows` tokens without wrapping; a compute barrier separates each dependent stage,
    /// and one is recorded at the end.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if the cache format is not supported, a dimension does not fit
    /// the kernels' push constants, a head norm and its binding disagree, kernel compilation
    /// fails, or recording fails.
    pub fn record_batch(
        &self,
        cmd: &mut CommandStream,
        registry: &KernelRegistry,
        bindings: &GqaBatchBindings<'_>,
        (start, rows): (usize, usize),
    ) -> flm_common::Result<()> {
        let kernels = GqaRecordKernels::from_registry(registry, self.rope_style);
        self.record_qk_norm_and_rope_rows(
            cmd,
            &kernels,
            (bindings.q, bindings.k),
            bindings.norm,
            (start, rows),
        )?;
        self.record_batch_cache_write(cmd, bindings, (start, rows))?;
        self.record_batch_attention_and_gate(cmd, registry, bindings, (start, rows))
    }

    /// Record multi-row GQA attention and optional output gate once Q and KV cache slots
    /// `start .. start + rows` are already prepared.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if a dimension overflows `u32`, kernel compilation fails, or
    /// dispatch recording fails.
    pub fn record_batch_attention_and_gate(
        &self,
        cmd: &mut CommandStream,
        registry: &KernelRegistry,
        bindings: &GqaBatchBindings<'_>,
        (start, rows): (usize, usize),
    ) -> flm_common::Result<()> {
        self.record_batch_attention(cmd, registry, bindings, (start, rows))?;
        if let Some(gate) = bindings.gate {
            let elements = to_u32(
                rows.saturating_mul(self.num_heads)
                    .saturating_mul(self.head_dim),
                "gated element count",
            )?;
            let offset = (if gate.offset > 0 {
                exact_f32(gate.offset)
            } else {
                None
            })
            .ok_or_else(|| {
                flm_common::Error::Config(format!(
                    "GQA batch gate offset {} must be positive and below 2^24",
                    gate.offset
                ))
            })?;
            let gate_params = ElementwiseParams {
                num_elements: elements,
                alpha: -offset,
            };
            cmd.dispatch_with(
                registry.gate_head.as_ref(),
                Dispatch::x(elements.div_ceil(ELEMENTWISE_WORKGROUP_SIZE)),
                &[gate.logits, bindings.attn_out],
                bytemuck::bytes_of(&gate_params),
            )
            .compute()?;
            cmd.barrier_compute().compute()?;
        }
        Ok(())
    }

    /// Write the block's keys and values into cache slots `start .. start + rows`: copied for an
    /// `f32` cache, packed for `Bf16` / `Fp8E4m3`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if the cache precision is unsupported for batched prefill, an
    /// offset overflows `u32`, kernel compilation fails, or dispatch recording fails.
    pub fn record_batch_cache_write(
        &self,
        cmd: &mut CommandStream,
        bindings: &GqaBatchBindings<'_>,
        (start, rows): (usize, usize),
    ) -> flm_common::Result<()> {
        let kv_dim = self.num_kv_heads.saturating_mul(self.head_dim);
        let device = std::sync::Arc::clone(cmd.device());
        let elements = to_u32(rows.saturating_mul(kv_dim), "cache write length")?;
        let words_per_token = bindings.precision.words_for_elements(kv_dim);
        let key_offset = start.saturating_mul(words_per_token);
        let value_offset = bindings.value_offset.saturating_add(key_offset);
        match bindings.precision {
            GqaKvPrecision::F32 => {
                let cache_write = KvCacheWriteF32Params {
                    num_elements: elements,
                    dst_offset_a: to_u32(key_offset, "key cache offset")?,
                    dst_offset_b: to_u32(value_offset, "value cache offset")?,
                    write_second: 1,
                };
                cmd.dispatch_with(
                    get_or_compile_kv_cache_write_f32_kernel(&device)?.as_ref(),
                    Dispatch::x(elements.div_ceil(KV_CACHE_WRITE_WORKGROUP_SIZE)),
                    &[bindings.k, bindings.v, bindings.cache.kv_cache],
                    bytemuck::bytes_of(&cache_write),
                )
                .compute()?;
            }
            GqaKvPrecision::Bf16 | GqaKvPrecision::Fp8E4m3 => {
                let pack = get_or_compile_pack_kernel(&device, bindings.precision)?;
                let words = to_u32(
                    bindings
                        .precision
                        .words_for_elements(rows.saturating_mul(kv_dim)),
                    "packed cache write length",
                )?;
                let expected_v_offset_bytes = u64::try_from(
                    bindings.value_offset.saturating_mul(size_of::<u32>()),
                )
                .map_err(|err| {
                    flm_common::Error::Config(format!(
                        "packed cache value_offset byte conversion overflow: {err}"
                    ))
                })?;
                let use_split_slices = bindings.cache.k_slice.offset_bytes() == 0
                    && bindings.cache.v_slice.offset_bytes() == expected_v_offset_bytes;
                let (k_dst, v_dst, v_off) = if use_split_slices {
                    (bindings.cache.k_slice, bindings.cache.v_slice, key_offset)
                } else {
                    (
                        bindings.cache.kv_cache,
                        bindings.cache.kv_cache,
                        value_offset,
                    )
                };
                for (src, dst, word_offset) in
                    [(bindings.k, k_dst, key_offset), (bindings.v, v_dst, v_off)]
                {
                    let params = PackKvParams {
                        num_elements: elements,
                        out_word_offset: to_u32(word_offset, "packed cache offset")?,
                    };
                    cmd.dispatch_with(
                        pack.as_ref(),
                        Dispatch::x(words.div_ceil(PACK_KV_WORKGROUP_SIZE)),
                        &[src, dst],
                        bytemuck::bytes_of(&params),
                    )
                    .compute()?;
                }
            }
            GqaKvPrecision::WhtKv4 => {
                return super::wht_cache::record_gqa_wht_kv4_pack_rows(
                    cmd,
                    bindings.k,
                    bindings.v,
                    &bindings.cache,
                    super::wht_cache::GqaWhtPackGeometry {
                        head_dim: self.head_dim,
                        kv_dim,
                        value_offset_words: bindings.value_offset,
                        start_slot: start,
                        num_tokens: rows,
                    },
                );
            }
            other @ (GqaKvPrecision::Q8_0 | GqaKvPrecision::Q4_0 | GqaKvPrecision::Iq4Nl) => {
                return Err(flm_common::Error::Config(format!(
                    "batched GQA prefill does not cover {other:?} KV caches"
                )));
            }
        }
        cmd.barrier_compute().compute()
    }

    /// Attend every `(head, row)` pair of the block over the cached history in one dispatch,
    /// using `Br x Bc` KV-shared tiling when `head_dim <= 256` and grid occupancy >= 8 WGs (`L188.E`).
    fn record_batch_attention(
        &self,
        cmd: &mut CommandStream,
        registry: &KernelRegistry,
        bindings: &GqaBatchBindings<'_>,
        (start, rows): (usize, usize),
    ) -> flm_common::Result<()> {
        const PREFILL_TILED_MAX_HEAD_DIM: usize = 256;
        const PREFILL_TILED_Q_SLOTS: usize = 16;
        const PREFILL_TILED_MAX_BR: usize = 8;
        const PREFILL_TILED_MIN_WGS: usize = 8;

        let device = std::sync::Arc::clone(cmd.device());
        let is_cpu = registry
            .gqa_decode
            .as_any()
            .is::<flm_ops::device::cpu::CpuKernel>();
        let raw_window = to_u32(self.sliding_window, "sliding window")?;
        let num_heads_u32 = to_u32(self.num_heads, "head count")?;
        let num_kv_heads_u32 = to_u32(self.num_kv_heads, "KV head count")?;
        let gqa_ratio = if self.num_kv_heads > 0 {
            self.num_heads.div_euclid(self.num_kv_heads)
        } else {
            0
        };
        let tiled_br = if !is_cpu
            && registry.dtype == DType::F32
            && self.head_dim <= PREFILL_TILED_MAX_HEAD_DIM
            && self.sliding_window <= super::splitk_decode::GQA_SPLITK_MAX_WINDOW
            && gqa_ratio > 0
            && gqa_ratio <= PREFILL_TILED_Q_SLOTS
            && PREFILL_TILED_Q_SLOTS.is_multiple_of(gqa_ratio)
        {
            let br = PREFILL_TILED_Q_SLOTS
                .div_euclid(gqa_ratio)
                .min(PREFILL_TILED_MAX_BR);
            let y_tiles = rows.div_ceil(br);
            (self.num_kv_heads.saturating_mul(y_tiles) >= PREFILL_TILED_MIN_WGS)
                .then_some((br, y_tiles))
        } else {
            None
        };
        let (grid, sliding_window) = if let Some((br, y_tiles)) = tiled_br {
            let tail = to_u32(rows.rem_euclid(br), "prefill row tail")?;
            let flags = flm_ops::kernels::attention_gqa::GQA_HEAD_GROUP_FLAG
                | (tail << super::splitk_decode::GQA_SPLITK_SHIFT);
            (
                Dispatch::new(num_kv_heads_u32, to_u32(y_tiles, "prefill tile rows")?, 1),
                raw_window | flags,
            )
        } else {
            (
                Dispatch::new(num_heads_u32, to_u32(rows, "row count")?, 1),
                raw_window,
            )
        };
        let attention = GqaParams {
            seq_len: to_u32(start.saturating_add(rows), "history length")?,
            num_heads: num_heads_u32,
            num_kv_heads: num_kv_heads_u32,
            head_dim: to_u32(self.head_dim, "head dim")?,
            scale: self.scale,
            softcap: self.softcap,
            sliding_window,
        };
        let sinks_buf = match self.attn_sinks.as_deref() {
            Some(s) => Some(self.device_qkv_biases.sinks.buffer_for(&device, s)?),
            None => None,
        };
        let is_fp8 = match bindings.precision {
            GqaKvPrecision::F32 => {
                if let Some(ref sb) = sinks_buf {
                    let kernel = get_or_compile_gqa_sink_kernel(
                        &device,
                        GqaSinkKernelVariant::DensePrefillChunk,
                    )?;
                    cmd.dispatch_with(
                        kernel.as_ref(),
                        grid,
                        &[
                            bindings.q,
                            bindings.cache.k_slice,
                            bindings.cache.v_slice,
                            bindings.attn_out,
                            sb,
                        ],
                        bytemuck::bytes_of(&attention),
                    )
                    .compute()?;
                } else {
                    cmd.dispatch_with(
                        get_or_compile_gqa_prefill_chunk_kernel(&device, registry.dtype)?.as_ref(),
                        grid,
                        &[
                            bindings.q,
                            bindings.cache.k_slice,
                            bindings.cache.v_slice,
                            bindings.attn_out,
                        ],
                        bytemuck::bytes_of(&attention),
                    )
                    .compute()?;
                }
                return cmd.barrier_compute().compute();
            }
            GqaKvPrecision::Bf16 => false,
            GqaKvPrecision::Fp8E4m3 => true,
            other @ (GqaKvPrecision::Q8_0
            | GqaKvPrecision::Q4_0
            | GqaKvPrecision::Iq4Nl
            | GqaKvPrecision::WhtKv4) => {
                return Err(flm_common::Error::Config(format!(
                    "batched GQA prefill does not cover {other:?} KV caches"
                )));
            }
        };
        let packed = GqaKvQuantParams {
            seq_len: attention.seq_len,
            num_heads: attention.num_heads,
            num_kv_heads: attention.num_kv_heads,
            head_dim: attention.head_dim,
            scale: attention.scale,
            softcap: attention.softcap,
            sliding_window: attention.sliding_window,
            k_scale: 1.0,
            v_scale: 1.0,
            pad0: 0,
            pad1: u32::from(is_fp8),
            pad2: 0,
        };
        if let Some(ref sb) = sinks_buf {
            let kernel = get_or_compile_gqa_sink_kernel(
                &device,
                GqaSinkKernelVariant::PackedPrefillChunk { is_fp8 },
            )?;
            cmd.dispatch_with(
                kernel.as_ref(),
                grid,
                &[
                    bindings.q,
                    bindings.cache.k_slice,
                    bindings.cache.v_slice,
                    bindings.attn_out,
                    sb,
                ],
                bytemuck::bytes_of(&packed),
            )
            .compute()?;
        } else {
            cmd.dispatch_with(
                get_or_compile_gqa_prefill_chunk_packed_kernel(&device, is_fp8)?.as_ref(),
                grid,
                &[
                    bindings.q,
                    bindings.cache.k_slice,
                    bindings.cache.v_slice,
                    bindings.attn_out,
                ],
                bytemuck::bytes_of(&packed),
            )
            .compute()?;
        }
        cmd.barrier_compute().compute()
    }

    /// `true` when [`GqaAttention::record_batch`] covers this layer on a device whose registry
    /// compiles `dtype` activations: no `LoRA` deltas, no Q/K/V/O biases or value norm, and a head
    /// dimension within the attention kernels' staging limit.
    #[must_use]
    pub const fn supports_batched_prefill(&self, dtype: DType) -> bool {
        matches!(dtype, DType::F32)
            && !self.has_active_lora()
            && self.q_bias.is_none()
            && self.k_bias.is_none()
            && self.v_bias.is_none()
            && self.o_bias.is_none()
            && self.v_norm_eps.is_none()
            && self.num_kv_heads > 0
            && self.num_heads.is_multiple_of(self.num_kv_heads)
            && self.head_dim <= flm_ops::kernels::attention_gqa::MAX_GQA_HEAD_DIM
    }

    /// `true` when [`GqaAttention::record_batch`] can write and attend a cache in `precision`:
    /// `f32`, or `Bf16` / `Fp8E4m3` with whole packed words per token.
    #[must_use]
    pub const fn supports_batched_cache(&self, precision: GqaKvPrecision) -> bool {
        match precision {
            GqaKvPrecision::F32 => true,
            GqaKvPrecision::Bf16 | GqaKvPrecision::Fp8E4m3 => self
                .num_kv_heads
                .saturating_mul(self.head_dim)
                .is_multiple_of(4),
            GqaKvPrecision::Q8_0
            | GqaKvPrecision::Q4_0
            | GqaKvPrecision::Iq4Nl
            | GqaKvPrecision::WhtKv4 => false,
        }
    }

    /// Pre-compile the GQA batched prefill shaders (`f32` and `Bf16` cache variants) into their
    /// per-device caches so multi-token (`M >= 2`) prefill incurs zero pipeline compiles on first use.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if compiling any supported batch kernel fails.
    pub fn prewarm_batch(
        &self,
        device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
        registry: &KernelRegistry,
    ) -> flm_common::Result<()> {
        if !self.supports_batched_prefill(registry.dtype) {
            return Ok(());
        }
        drop(get_or_compile_kv_cache_write_f32_kernel(device)?);
        drop(get_or_compile_gqa_prefill_chunk_kernel(
            device,
            registry.dtype,
        )?);
        if self.supports_batched_cache(GqaKvPrecision::Bf16) {
            drop(get_or_compile_pack_kernel(device, GqaKvPrecision::Bf16)?);
            drop(get_or_compile_gqa_prefill_chunk_packed_kernel(
                device, false,
            )?);
        }
        Ok(())
    }
}
