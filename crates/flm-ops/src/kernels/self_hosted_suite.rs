//! Self-hosted throughput & memory kernel suite (`Track L120.F.1`).
//!
//! Covers `Fp8E4m3`/`Q8_0`/`Q4_0` KV cache quantization, `gqa_ratio` shared-memory KV tile
//! broadcast, fused `gather_qmm_swiglu`, and `W4A8` `dot4I8Packed`/`SDOT`.
//!
//! Implements the four self-hosted kernel optimizations specified in
//! `docs/design/ollama_comparison.md §10.5` and `docs/design/memory_budget_and_hot_path.md §3.15`:
//! 1. Per-head-group dynamic `Fp8E4m3` / `Q8_0` / `Q4_0` KV cache quantization and in-register
//!    tile dequantization.
//! 2. `gqa_ratio` shared-memory KV tile broadcast across query head subgroups (`num_kv_heads * seq_len`
//!    tile loads instead of `num_q_heads * seq_len`).
//! 3. Fused `gather_qmm_swiglu` (`w_gate` + `w_up` + `silu(gate) * up` in registers before `w_down`
//!    accumulation with `0` bytes of intermediate VRAM write traffic).
//! 4. `W4A8` integer dot product (`dot4_i8_packed_u32` / `SDOT`) pairing 4-bit weights with
//!    `BlockQ8_1` (`QuantizedActivationQ8_1`) activations.

use flm_quant::{FP8_E4M3_MAX_FINITE, f32_to_fp8_e4m3, fp8_e4m3_to_f32};

/// Number of elements per quantization group in KV cache tiles and `Q8_1` activation blocks.
pub const KV_QUANT_GROUP_SIZE: usize = 32;

/// Bytes per 32-element block in baseline `Fp16` KV cache (`32 * 2 = 64` bytes).
pub const FP16_BLOCK_BYTES_F32: f32 = 64.0;

/// Bytes per 32-element block in `Fp8E4m3` KV cache (`32` bytes -> `2.0x` compression vs `Fp16`).
pub const FP8_E4M3_BLOCK_BYTES_F32: f32 = 32.0;

/// Bytes per 32-element block in `Q8_0` KV cache (`32` `i8` bytes + `2`-byte `f16` scale = `34` bytes -> `~1.88x` compression).
pub const Q8_0_BLOCK_BYTES_F32: f32 = 34.0;

/// Bytes per 32-element block in `Q4_0` KV cache (`16` packed nibble bytes + `2`-byte `f16` scale = `18` bytes -> `~3.56x` compression).
pub const Q4_0_BLOCK_BYTES_F32: f32 = 18.0;

/// Maximum symmetric integer magnitude for `Q8_0` and `Q8_1` (`127.0`).
pub const Q8_MAX_MAGNITUDE: f32 = 127.0;

/// Minimum symmetric signed nibble value for `Q4_0` (`-8.0`).
pub const Q4_0_MIN_SIGNED: f32 = -8.0;

/// Maximum symmetric signed nibble value for `Q4_0` (`7.0`).
pub const Q4_0_MAX_SIGNED: f32 = 7.0;

/// Unsigned offset bias added to signed `Q4_0` nibbles (`+8` maps `[-8, 7]` into `[0, 15]`).
pub const Q4_0_ZERO_BIAS: i8 = 8;

/// Bitmask for a single 4-bit nibble (`0x0F`).
pub const NIBBLE_MASK_U8: u8 = 0x0F;

/// Bitmask for a 4-bit nibble in a `u32` word (`0x0F`).
pub const NIBBLE_MASK_U32: u32 = 0x0F;

/// Kernel identifier string for the fused `gather_qmm_swiglu` WGSL shader (`Track L120.G.2`).
pub const ID_GATHER_QMM_SWIGLU: &str = "gather_qmm_swiglu";

/// Entry point function name for `gather_qmm_swiglu.tmpl.wgsl` (`Track L120.G.2`).
pub const GATHER_QMM_SWIGLU_MAIN_ENTRY: &str = "gather_qmm_swiglu_main";

/// Default workgroup size for `gather_qmm_swiglu_main` (`64`).
pub const GATHER_QMM_SWIGLU_WORKGROUP_SIZE_U32: u32 = 64;

/// Default quantization group size for `gather_qmm_swiglu_main` (`64`).
pub const GATHER_QMM_SWIGLU_QUANT_GROUP_U32: u32 = 64;

/// Default maximum token bucket chunk size (`8`) for `gather_qmm_swiglu_main`.
pub const GATHER_QMM_SWIGLU_MAX_M_U32: u32 = 8;

/// Raw WGSL template source for `gather_qmm_swiglu.tmpl.wgsl` (`Track L120.G.2`).
pub const GATHER_QMM_SWIGLU_WGSL_SOURCE: &str =
    include_str!("../../shaders/gather_qmm_swiglu.tmpl.wgsl");

/// Compute context trait object alias bridging [`gpu_compute::ComputeDevice`] (`Track L120.G.2`).
pub type ComputeContext = dyn gpu_compute::ComputeDevice;

#[derive(Debug)]
struct GatherQmmSwigluCompiledKernel {
    inner: std::sync::Arc<dyn gpu_compute::ComputeKernel>,
}

impl gpu_compute::ComputeKernel for GatherQmmSwigluCompiledKernel {
    fn as_any(&self) -> &dyn core::any::Any {
        self.inner.as_any()
    }

    fn id(&self) -> gpu_compute::KernelId {
        self.inner.id()
    }

    fn workgroup_size(&self) -> [u32; 3] {
        [GATHER_QMM_SWIGLU_WORKGROUP_SIZE_U32, 1, 1]
    }
}

/// Compiles the fused `gather_qmm_swiglu` (`gather_qmm_swiglu_main`) WGSL compute kernel (`Track L120.G.2`).
///
/// # Errors
/// Returns [`gpu_compute::DeviceError::CompilationFailed`] if shader template expansion,
/// host WGSL validation, or pipeline compilation fails on `ctx`.
pub fn compile_gather_qmm_swiglu_kernel(
    ctx: &ComputeContext,
) -> gpu_compute::Result<Box<dyn gpu_compute::ComputeKernel>> {
    let wgsl = crate::shader::gather_qmm_swiglu::Params::builder()
        .scalar(crate::shader::gather_qmm_swiglu::Scalar::F32)
        .workgroup_size(GATHER_QMM_SWIGLU_WORKGROUP_SIZE_U32)
        .quant_group_size(GATHER_QMM_SWIGLU_QUANT_GROUP_U32)
        .max_m(GATHER_QMM_SWIGLU_MAX_M_U32)
        .build()
        .expand()
        .map_err(|err| gpu_compute::DeviceError::CompilationFailed {
            id: gpu_compute::KernelId::new(ID_GATHER_QMM_SWIGLU),
            reason: err.to_string(),
        })?;
    #[cfg(any(feature = "vulkan", feature = "wgpu", feature = "spirv"))]
    {
        let reflection = gpu_compute::validate_wgsl_host(&wgsl)?;
        if !reflection
            .entry_points
            .iter()
            .any(|ep| ep == GATHER_QMM_SWIGLU_MAIN_ENTRY)
        {
            return Err(gpu_compute::DeviceError::CompilationFailed {
                id: gpu_compute::KernelId::new(ID_GATHER_QMM_SWIGLU),
                reason: format!("missing entry point {GATHER_QMM_SWIGLU_MAIN_ENTRY}"),
            });
        }
    }
    let spec = gpu_compute::KernelSpec {
        id: gpu_compute::KernelId::new(ID_GATHER_QMM_SWIGLU),
        entry_point: GATHER_QMM_SWIGLU_MAIN_ENTRY,
        source: gpu_compute::KernelSource::Wgsl {
            source: &wgsl,
            template: None,
        },
    };
    let compiled = ctx.compile(&spec)?;
    Ok(Box::new(GatherQmmSwigluCompiledKernel { inner: compiled }))
}

/// Quantization format for per-head-group KV cache tiles (`Track L120.F.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCacheQuantFormat {
    /// Baseline 16-bit floating-point (`1.0x` reference).
    Fp16,
    /// 8-bit `E4M3` floating-point with per-group scale (`2.0x` compression vs `Fp16`).
    Fp8E4m3,
    /// 8-bit symmetric integer `Q8_0` (`64 / 34 ~= 1.882x` compression vs `Fp16`).
    Q8_0,
    /// 4-bit symmetric integer `Q4_0` (`64 / 18 ~= 3.556x` compression vs `Fp16`).
    Q4_0,
}

impl KvCacheQuantFormat {
    /// Memory compression ratio relative to an `Fp16` (`2` bytes/element) KV cache.
    #[must_use]
    pub const fn memory_compression_ratio(self) -> f32 {
        match self {
            Self::Fp16 => 1.0,
            Self::Fp8E4m3 => FP16_BLOCK_BYTES_F32 / FP8_E4M3_BLOCK_BYTES_F32,
            Self::Q8_0 => FP16_BLOCK_BYTES_F32 / Q8_0_BLOCK_BYTES_F32,
            Self::Q4_0 => FP16_BLOCK_BYTES_F32 / Q4_0_BLOCK_BYTES_F32,
        }
    }
}

/// Quantized KV cache tile block supporting `Fp16`, `Fp8E4m3`, `Q8_0`, and `Q4_0` (`Track L120.F.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedKvTileBlock {
    /// Active quantization format for this KV cache tile.
    pub format: KvCacheQuantFormat,
    /// Number of KV heads stored (`H_kv`).
    pub num_kv_heads: usize,
    /// Dimension per KV head (`D`).
    pub head_dim: usize,
    /// Number of sequence positions stored (`S`).
    pub seq_len: usize,
    /// Per-group (`32` elements) dynamic scaling factors.
    pub scales: Vec<f32>,
    /// Packed quantized representation bytes.
    pub packed_bytes: Vec<u8>,
}

impl QuantizedKvTileBlock {
    /// Memory compression ratio of this KV cache block relative to baseline `Fp16`.
    #[must_use]
    pub const fn memory_compression_ratio(&self) -> f32 {
        self.format.memory_compression_ratio()
    }

    /// Dequantizes a single `(kv_head, seq_pos)` vector of length `head_dim` into `out_tile`
    /// (`in-register` tile dequantization for shared-memory GQA broadcast).
    pub fn dequantize_head_token_tile(&self, kv_head: usize, seq_pos: usize, out_tile: &mut [f32]) {
        const ZERO_U8: u8 = 0;
        let base_elem = (kv_head * self.seq_len + seq_pos) * self.head_dim;
        for (d, dst) in out_tile.iter_mut().enumerate().take(self.head_dim) {
            let elem_idx = base_elem + d;
            let group_idx = elem_idx.div_euclid(KV_QUANT_GROUP_SIZE);
            let scale = self.scales.get(group_idx).copied().unwrap_or(1.0);
            *dst = match self.format {
                KvCacheQuantFormat::Fp16 => {
                    let byte_idx = elem_idx * 2;
                    let lo = self.packed_bytes.get(byte_idx).map_or(ZERO_U8, |&b| b);
                    let hi = self.packed_bytes.get(byte_idx + 1).map_or(ZERO_U8, |&b| b);
                    bf16_le_bytes_to_f32(lo, hi)
                }
                KvCacheQuantFormat::Fp8E4m3 => {
                    let code = self.packed_bytes.get(elem_idx).map_or(ZERO_U8, |&b| b);
                    fp8_e4m3_to_f32(code) * scale
                }
                KvCacheQuantFormat::Q8_0 => {
                    let raw = self.packed_bytes.get(elem_idx).map_or(ZERO_U8, |&b| b);
                    let signed = raw.cast_signed();
                    f32::from(signed) * scale
                }
                KvCacheQuantFormat::Q4_0 => {
                    let byte_idx = elem_idx.div_euclid(2);
                    let packed = self.packed_bytes.get(byte_idx).map_or(ZERO_U8, |&b| b);
                    let nibble = if elem_idx.is_multiple_of(2) {
                        packed & NIBBLE_MASK_U8
                    } else {
                        (packed >> 4) & NIBBLE_MASK_U8
                    };
                    let signed_q = i16::from(nibble) - i16::from(Q4_0_ZERO_BIAS);
                    f32::from(signed_q) * scale
                }
            };
        }
    }
}

#[inline]
#[must_use]
const fn f32_to_bf16_le_bytes(val: f32) -> [u8; 2] {
    let bits = val.to_bits();
    let round_bias = 0x0000_7FFF_u32.wrapping_add((bits >> 16) & 1);
    let bf16 = ((bits.wrapping_add(round_bias)) >> 16) as u16;
    bf16.to_le_bytes()
}

#[inline]
#[must_use]
fn bf16_le_bytes_to_f32(lo: u8, hi: u8) -> f32 {
    let bf16 = u16::from_le_bytes([lo, hi]);
    f32::from_bits(u32::from(bf16) << 16)
}

#[inline]
fn clamped_f32_to_i8(val: f32, min_val: f32, max_val: f32) -> i8 {
    let v = val.round().clamp(min_val, max_val);
    let bits = v.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp < 127 {
        return 0;
    }
    let mant = (bits & 0x7F_FFFF) | 0x80_0000;
    let mag = match i8::try_from((mant >> (150 - exp)).min(127)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 127,
    };
    if (bits >> 31) != 0 { -mag } else { mag }
}

/// Quantizes a `[num_kv_heads, seq_len, head_dim]` KV tensor slice into a [`QuantizedKvTileBlock`] (`Track L120.F.1`).
#[must_use]
pub fn quantize_kv_cache_tile(
    k_or_v: &[f32],
    num_kv_heads: usize,
    seq_len: usize,
    head_dim: usize,
    format: KvCacheQuantFormat,
) -> QuantizedKvTileBlock {
    let total_elems = num_kv_heads
        .saturating_mul(seq_len)
        .saturating_mul(head_dim);
    let num_groups = total_elems.div_ceil(KV_QUANT_GROUP_SIZE);
    let mut scales = Vec::with_capacity(num_groups);

    let packed_capacity = match format {
        KvCacheQuantFormat::Fp16 => total_elems * 2,
        KvCacheQuantFormat::Fp8E4m3 | KvCacheQuantFormat::Q8_0 => total_elems,
        KvCacheQuantFormat::Q4_0 => total_elems.div_ceil(2),
    };
    let mut packed_bytes = Vec::with_capacity(packed_capacity);

    for group_idx in 0..num_groups {
        let start = group_idx * KV_QUANT_GROUP_SIZE;
        let end = (start + KV_QUANT_GROUP_SIZE).min(total_elems);
        let slice = k_or_v.get(start..end).unwrap_or(&[]);
        let abs_max = slice.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));

        match format {
            KvCacheQuantFormat::Fp16 => {
                scales.push(1.0);
                for idx in start..end {
                    let val = k_or_v.get(idx).copied().unwrap_or(0.0);
                    let [lo, hi] = f32_to_bf16_le_bytes(val);
                    packed_bytes.push(lo);
                    packed_bytes.push(hi);
                }
            }
            KvCacheQuantFormat::Fp8E4m3 => {
                let scale = if abs_max > 0.0 {
                    abs_max / FP8_E4M3_MAX_FINITE
                } else {
                    1.0
                };
                let inv_scale = 1.0 / scale;
                scales.push(scale);
                for idx in start..end {
                    let val = k_or_v.get(idx).copied().unwrap_or(0.0);
                    packed_bytes.push(f32_to_fp8_e4m3(val * inv_scale));
                }
            }
            KvCacheQuantFormat::Q8_0 => {
                let q8_0_divisor = Q8_MAX_MAGNITUDE - 1.0;
                let scale = if abs_max > 0.0 {
                    abs_max / q8_0_divisor
                } else {
                    1.0
                };
                let inv_scale = 1.0 / scale;
                scales.push(scale);
                for idx in start..end {
                    let val = k_or_v.get(idx).copied().unwrap_or(0.0);
                    let q_i8 =
                        clamped_f32_to_i8(val * inv_scale, -Q8_MAX_MAGNITUDE, Q8_MAX_MAGNITUDE);
                    packed_bytes.push(q_i8.cast_unsigned());
                }
            }
            KvCacheQuantFormat::Q4_0 => {
                let scale = if abs_max > 0.0 {
                    abs_max / Q4_0_MAX_SIGNED
                } else {
                    1.0
                };
                let inv_scale = 1.0 / scale;
                scales.push(scale);
                let mut idx = start;
                while idx < end {
                    let v0 = k_or_v.get(idx).copied().unwrap_or(0.0);
                    let v1 = if idx + 1 < end {
                        k_or_v.get(idx + 1).copied().unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    let q0_i8 = clamped_f32_to_i8(v0 * inv_scale, Q4_0_MIN_SIGNED, Q4_0_MAX_SIGNED);
                    let q1_i8 = clamped_f32_to_i8(v1 * inv_scale, Q4_0_MIN_SIGNED, Q4_0_MAX_SIGNED);
                    let n0 = (q0_i8 + Q4_0_ZERO_BIAS).cast_unsigned() & NIBBLE_MASK_U8;
                    let n1 = (q1_i8 + Q4_0_ZERO_BIAS).cast_unsigned() & NIBBLE_MASK_U8;
                    packed_bytes.push(n0 | (n1 << 4));
                    idx += 2;
                }
            }
        }
    }

    QuantizedKvTileBlock {
        format,
        num_kv_heads,
        head_dim,
        seq_len,
        scales,
        packed_bytes,
    }
}

/// Dequantizes an entire [`QuantizedKvTileBlock`] back to `[num_kv_heads * seq_len * head_dim]` `f32` values (`Track L120.F.1`).
#[must_use]
pub fn dequantize_kv_cache_tile(block: &QuantizedKvTileBlock) -> Vec<f32> {
    let total_elems = block
        .num_kv_heads
        .saturating_mul(block.seq_len)
        .saturating_mul(block.head_dim);
    let mut out = vec![0.0_f32; total_elems];
    for kv_h in 0..block.num_kv_heads {
        for seq_pos in 0..block.seq_len {
            let offset = (kv_h * block.seq_len + seq_pos) * block.head_dim;
            if let Some(tile_slice) = out.get_mut(offset..offset + block.head_dim) {
                block.dequantize_head_token_tile(kv_h, seq_pos, tile_slice);
            }
        }
    }
    out
}

/// Computes Grouped-Query Attention (`GQA`) decode with shared-memory KV tile broadcast (`Track L120.F.1`).
///
/// Each KV head tile (`(kv_h, seq_pos)`) is loaded and dequantized **once** into a shared tile
/// buffer (`kv_tile_reads == num_kv_heads * seq_len`) and broadcast across all
/// `gqa_ratio = num_q_heads / num_kv_heads` query heads in that subgroup, eliminating `gqa_ratio`-fold
/// redundant global KV memory traffic.
#[must_use]
pub fn gqa_broadcast_attention_decode(
    q_heads: &[f32],
    k_cache: &QuantizedKvTileBlock,
    v_cache: &QuantizedKvTileBlock,
    num_q_heads: usize,
    scale: f32,
) -> (Vec<f32>, usize) {
    let num_kv_heads = k_cache.num_kv_heads.max(1);
    let head_dim = k_cache.head_dim;
    let seq_len = k_cache.seq_len;
    let gqa_ratio = num_q_heads.div_euclid(num_kv_heads).max(1);

    let mut out = vec![0.0_f32; num_q_heads * head_dim];
    let mut running_max = vec![f32::NEG_INFINITY; num_q_heads];
    let mut running_sum = vec![0.0_f32; num_q_heads];
    let mut k_shared_tile = vec![0.0_f32; head_dim];
    let mut v_shared_tile = vec![0.0_f32; head_dim];
    let mut kv_tile_reads = 0_usize;

    for kv_h in 0..num_kv_heads {
        let q_start = kv_h * gqa_ratio;
        let q_end = (q_start + gqa_ratio).min(num_q_heads);

        for seq_pos in 0..seq_len {
            // Load and dequantize K and V tiles ONCE into shared registers/SMEM for the entire Q subgroup.
            k_cache.dequantize_head_token_tile(kv_h, seq_pos, &mut k_shared_tile);
            v_cache.dequantize_head_token_tile(kv_h, seq_pos, &mut v_shared_tile);
            kv_tile_reads += 1;

            // Broadcast the dequantized KV tile across all query heads in this KV group using online softmax.
            for q_h in q_start..q_end {
                let q_slice = q_heads
                    .get(q_h * head_dim..(q_h + 1) * head_dim)
                    .unwrap_or(&[]);
                let mut dot = 0.0_f32;
                for (&qv, &kv) in q_slice.iter().zip(k_shared_tile.iter()) {
                    dot = qv.mul_add(kv, dot);
                }
                let score = dot * scale;
                let prev_max = running_max.get(q_h).copied().unwrap_or(f32::NEG_INFINITY);
                let new_max = prev_max.max(score);
                let exp_prev = if prev_max == f32::NEG_INFINITY {
                    0.0
                } else {
                    (prev_max - new_max).exp()
                };
                let exp_score = (score - new_max).exp();
                if let Some(m_slot) = running_max.get_mut(q_h) {
                    *m_slot = new_max;
                }
                if let Some(s_slot) = running_sum.get_mut(q_h) {
                    *s_slot = s_slot.mul_add(exp_prev, exp_score);
                }

                if let Some(out_slice) = out.get_mut(q_h * head_dim..(q_h + 1) * head_dim) {
                    for (dst, &vv) in out_slice.iter_mut().zip(v_shared_tile.iter()) {
                        *dst = dst.mul_add(exp_prev, exp_score * vv);
                    }
                }
            }
        }
    }

    for (q_h, &denom) in running_sum.iter().enumerate().take(num_q_heads) {
        if denom > 0.0 {
            let inv_denom = 1.0 / denom;
            if let Some(out_slice) = out.get_mut(q_h * head_dim..(q_h + 1) * head_dim) {
                for val in out_slice.iter_mut() {
                    *val *= inv_denom;
                }
            }
        }
    }

    (out, kv_tile_reads)
}

/// Telemetry emitted by [`gather_qmm_swiglu_fused`] (`Track L120.F.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FusedGatherQmmSwigluTelemetry {
    /// Global VRAM bytes written for the intermediate `[num_tokens, top_k, inter_size]` buffer (`0` when fused).
    pub intermediate_vram_bytes_written: usize,
    /// Number of unique active experts evaluated across the batch (`|E_union|`).
    pub active_expert_union_count: usize,
}

#[inline]
fn simd_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc_v = wide::f32x8::ZERO;
    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (b_chunks, b_rem) = b.as_chunks::<8>();
    for (&ac, &bc) in a_chunks.iter().zip(b_chunks) {
        let av = wide::f32x8::new(ac);
        let bv = wide::f32x8::new(bc);
        acc_v = av.mul_add(bv, acc_v);
    }
    let mut acc = acc_v.reduce_add();
    for (&av, &bv) in a_rem.iter().zip(b_rem.iter()) {
        acc = av.mul_add(bv, acc);
    }
    acc
}

#[inline]
fn simd_dot_pair_f32(row: &[f32], x0: &[f32], x1: &[f32]) -> (f32, f32) {
    let mut acc0_v = wide::f32x8::ZERO;
    let mut acc1_v = wide::f32x8::ZERO;
    let (r_chunks, r_rem) = row.as_chunks::<8>();
    let (x0_chunks, x0_rem) = x0.as_chunks::<8>();
    let (x1_chunks, x1_rem) = x1.as_chunks::<8>();
    for ((&rc, &c0), &c1) in r_chunks.iter().zip(x0_chunks).zip(x1_chunks) {
        let rv = wide::f32x8::new(rc);
        let v0 = wide::f32x8::new(c0);
        let v1 = wide::f32x8::new(c1);
        acc0_v = rv.mul_add(v0, acc0_v);
        acc1_v = rv.mul_add(v1, acc1_v);
    }
    let mut acc0 = acc0_v.reduce_add();
    let mut acc1 = acc1_v.reduce_add();
    for ((&rv, &v0), &v1) in r_rem.iter().zip(x0_rem.iter()).zip(x1_rem.iter()) {
        acc0 = rv.mul_add(v0, acc0);
        acc1 = rv.mul_add(v1, acc1);
    }
    (acc0, acc1)
}

/// Per-expert `(w_gate, w_up, w_down)` weight slice tuple for [`gather_qmm_swiglu_fused`].
pub type ExpertFfnWeights<'a> = (&'a [Vec<f32>], &'a [Vec<f32>], &'a [Vec<f32>]);

/// Fused MoE `gather_qmm_swiglu` + `w_down` kernel (`Track L120.F.1`).
///
/// Computes `gate = w_gate[e] * x` and `up = w_up[e] * x` per intermediate lane `j` in registers,
/// applies `silu(gate) * up` directly in registers without materializing intermediate buffers in
/// global VRAM (`intermediate_vram_bytes_written == 0`), and accumulates `weight * swiglu * w_down[e]`
/// into the output `[num_tokens * hidden_size]` buffer.
#[must_use]
pub fn gather_qmm_swiglu_fused(
    tokens_hidden: &[f32],
    (num_tokens, hidden_size, inter_size): (usize, usize, usize),
    expert_ids: &[usize],
    expert_weights: &[f32],
    (w_gate_per_expert, w_up_per_expert, w_down_per_expert): ExpertFfnWeights<'_>,
) -> (Vec<f32>, FusedGatherQmmSwigluTelemetry) {
    const MAX_INTER_STACK: usize = 512;
    const MAX_BUCKET_M: usize = 16;

    let mut out = vec![0.0_f32; num_tokens * hidden_size];
    if num_tokens == 0 || hidden_size == 0 || inter_size == 0 || expert_ids.is_empty() {
        return (
            out,
            FusedGatherQmmSwigluTelemetry {
                intermediate_vram_bytes_written: 0,
                active_expert_union_count: 0,
            },
        );
    }

    let top_k = expert_ids.len().div_euclid(num_tokens);
    let mut unique_experts = Vec::with_capacity(expert_ids.len());
    for &eid in expert_ids {
        if !unique_experts.contains(&eid) {
            unique_experts.push(eid);
        }
    }

    let mut swiglu_reg0 = [0.0_f32; MAX_INTER_STACK];
    let mut swiglu_reg1 = [0.0_f32; MAX_INTER_STACK];

    let mut bucket_tokens = [0usize; MAX_BUCKET_M];
    let mut bucket_weights = [0.0_f32; MAX_BUCKET_M];

    for &expert_id in &unique_experts {
        let mut bucket_len = 0usize;
        for t in 0..num_tokens {
            for slot in 0..top_k {
                let route_idx = t * top_k + slot;
                if expert_ids.get(route_idx) == Some(&expert_id) && bucket_len < MAX_BUCKET_M {
                    if let Some(t_slot) = bucket_tokens.get_mut(bucket_len) {
                        *t_slot = t;
                    }
                    if let Some(w_slot) = bucket_weights.get_mut(bucket_len) {
                        *w_slot = expert_weights.get(route_idx).copied().unwrap_or(0.0);
                    }
                    bucket_len += 1;
                }
            }
        }
        if bucket_len == 0 {
            continue;
        }

        let Some(w_gate) = w_gate_per_expert.get(expert_id) else {
            continue;
        };
        let Some(w_up) = w_up_per_expert.get(expert_id) else {
            continue;
        };
        let Some(w_down) = w_down_per_expert.get(expert_id) else {
            continue;
        };
        let eff_inter = inter_size.min(MAX_INTER_STACK);

        // Process pairs of routed tokens (b, b+1) together using 8-lane `wide::f32x8` SIMD FMA
        // accumulators so `gate_row`, `up_row`, and `down_row` are streamed from L1/L2 cache ONCE
        // per token pair with full 8-wide SIMD throughput.
        let mut b = 0usize;
        while b + 2 <= bucket_len {
            let t0 = match bucket_tokens.get(b) {
                Some(&t) => t,
                None => 0,
            };
            let t1 = match bucket_tokens.get(b + 1) {
                Some(&t) => t,
                None => 0,
            };
            let rw0 = bucket_weights.get(b).copied().unwrap_or(0.0);
            let rw1 = bucket_weights.get(b + 1).copied().unwrap_or(0.0);
            let x0 = tokens_hidden
                .get(t0 * hidden_size..(t0 + 1) * hidden_size)
                .unwrap_or(&[]);
            let x1 = tokens_hidden
                .get(t1 * hidden_size..(t1 + 1) * hidden_size)
                .unwrap_or(&[]);

            for j in 0..eff_inter {
                let row_offset = j * hidden_size;
                let gate_row = w_gate
                    .get(row_offset..row_offset + hidden_size)
                    .unwrap_or(&[]);
                let up_row = w_up
                    .get(row_offset..row_offset + hidden_size)
                    .unwrap_or(&[]);
                let (g0, g1) = simd_dot_pair_f32(gate_row, x0, x1);
                let (u0, u1) = simd_dot_pair_f32(up_row, x0, x1);
                if let Some(slot0) = swiglu_reg0.get_mut(j) {
                    *slot0 = rw0 * (g0 / (1.0 + (-g0).exp())) * u0;
                }
                if let Some(slot1) = swiglu_reg1.get_mut(j) {
                    *slot1 = rw1 * (g1 / (1.0 + (-g1).exp())) * u1;
                }
            }
            let s0 = swiglu_reg0.get(..eff_inter).unwrap_or(&[]);
            let s1 = swiglu_reg1.get(..eff_inter).unwrap_or(&[]);
            for o in 0..hidden_size {
                let down_row = w_down
                    .get(o * inter_size..o * inter_size + eff_inter)
                    .unwrap_or(&[]);
                let (d0, d1) = simd_dot_pair_f32(down_row, s0, s1);
                if let Some(slot0) = out.get_mut(t0 * hidden_size + o) {
                    *slot0 += d0;
                }
                if let Some(slot1) = out.get_mut(t1 * hidden_size + o) {
                    *slot1 += d1;
                }
            }
            b += 2;
        }

        while b < bucket_len {
            let t0 = match bucket_tokens.get(b) {
                Some(&t) => t,
                None => 0,
            };
            let rw0 = bucket_weights.get(b).copied().unwrap_or(0.0);
            let x0 = tokens_hidden
                .get(t0 * hidden_size..(t0 + 1) * hidden_size)
                .unwrap_or(&[]);
            for (j, reg_slot) in swiglu_reg0.iter_mut().enumerate().take(eff_inter) {
                let row_offset = j * hidden_size;
                let gate_row = w_gate
                    .get(row_offset..row_offset + hidden_size)
                    .unwrap_or(&[]);
                let up_row = w_up
                    .get(row_offset..row_offset + hidden_size)
                    .unwrap_or(&[]);
                let g0 = simd_dot_f32(gate_row, x0);
                let u0 = simd_dot_f32(up_row, x0);
                *reg_slot = rw0 * (g0 / (1.0 + (-g0).exp())) * u0;
            }
            let s0 = swiglu_reg0.get(..eff_inter).unwrap_or(&[]);
            if let Some(out_t0) = out.get_mut(t0 * hidden_size..(t0 + 1) * hidden_size) {
                for (o, out_elem) in out_t0.iter_mut().enumerate().take(hidden_size) {
                    let down_row = w_down
                        .get(o * inter_size..o * inter_size + eff_inter)
                        .unwrap_or(&[]);
                    *out_elem += simd_dot_f32(down_row, s0);
                }
            }
            b += 1;
        }
    }

    (
        out,
        FusedGatherQmmSwigluTelemetry {
            intermediate_vram_bytes_written: 0,
            active_expert_union_count: unique_experts.len(),
        },
    )
}

/// `BlockQ8_1` dynamically quantized activation vector for `W4A8` `dot4I8Packed`/`SDOT` GEMV (`Track L120.F.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedActivationQ8_1 {
    /// Per-32-element block scale `d = max(|x|) / 127.0`.
    pub scales: Vec<f32>,
    /// Per-32-element precomputed dequantized block sum `s = d * sum(qs[b])` for zero-point compensation.
    pub sums: Vec<f32>,
    /// Signed 8-bit quantized activation elements (`len == scales.len() * 32`).
    pub qs: Vec<i8>,
}

/// Quantizes an `f32` activation slice into 32-element `BlockQ8_1` records (`QuantizedActivationQ8_1`, `Track L120.F.1`).
#[must_use]
pub fn quantize_activations_q8_1(x: &[f32]) -> QuantizedActivationQ8_1 {
    let num_blocks = x.len().div_ceil(KV_QUANT_GROUP_SIZE);
    let mut scales = Vec::with_capacity(num_blocks);
    let mut sums = Vec::with_capacity(num_blocks);
    let mut qs = Vec::with_capacity(num_blocks * KV_QUANT_GROUP_SIZE);

    for b in 0..num_blocks {
        let start = b * KV_QUANT_GROUP_SIZE;
        let end = (start + KV_QUANT_GROUP_SIZE).min(x.len());
        let slice = x.get(start..end).unwrap_or(&[]);
        let abs_max = slice.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
        let d = if abs_max > 0.0 {
            abs_max / Q8_MAX_MAGNITUDE
        } else {
            0.0
        };
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };

        let mut q_sum_i16 = 0_i16;
        for i in 0..KV_QUANT_GROUP_SIZE {
            let val = if start + i < end {
                x.get(start + i).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            let q = if d > 0.0 {
                clamped_f32_to_i8(val * inv_d, -Q8_MAX_MAGNITUDE, Q8_MAX_MAGNITUDE)
            } else {
                0
            };
            q_sum_i16 += i16::from(q);
            qs.push(q);
        }
        scales.push(d);
        let sum_f32 = d * f32::from(q_sum_i16);
        sums.push(sum_f32);
    }

    QuantizedActivationQ8_1 { scales, sums, qs }
}

/// Computes the 4-lane signed 8-bit integer dot product of two packed `u32` words
/// (`WGSL dot4I8Packed` / `ARM SDOT` / `CUDA __dp4a`, `Track L120.F.1`).
#[inline]
#[must_use]
pub const fn dot4_i8_packed_u32(a_packed: u32, b_packed: u32) -> i32 {
    let a_bytes = a_packed.to_le_bytes();
    let b_bytes = b_packed.to_le_bytes();
    let a0 = a_bytes[0].cast_signed() as i32;
    let a1 = a_bytes[1].cast_signed() as i32;
    let a2 = a_bytes[2].cast_signed() as i32;
    let a3 = a_bytes[3].cast_signed() as i32;

    let b0 = b_bytes[0].cast_signed() as i32;
    let b1 = b_bytes[1].cast_signed() as i32;
    let b2 = b_bytes[2].cast_signed() as i32;
    let b3 = b_bytes[3].cast_signed() as i32;

    a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3
}

/// Executes a `W4A8` matrix-vector multiply (`GEMV`) using `dot4_i8_packed_u32` (`dot4I8Packed` / `SDOT`)
/// over packed 4-bit weights and `BlockQ8_1` activations (`Track L120.F.1`).
///
/// Each 32-element block (`4` `u32` words of 8 nibbles in `w_nibbles_packed`) is unpacked into
/// `i8x4` words and multiplied with `x_q8.qs` via `dot4_i8_packed_u32`, then scaled once per
/// 32-element block via `w_scales[row, block] * x_q8.scales[block] * int_dot + w_mins[row, block] * x_q8.sums[block]`.
#[must_use]
pub fn gemv_w4a8_dot4_packed(
    w_nibbles_packed: &[u32],
    w_scales: &[f32],
    w_mins: &[f32],
    x_q8: &QuantizedActivationQ8_1,
    out_features: usize,
    in_features: usize,
) -> Vec<f32> {
    const ZERO_U32: u32 = 0;
    const ZERO_U8: u8 = 0;
    let blocks_per_row = in_features.div_ceil(KV_QUANT_GROUP_SIZE);
    let words_per_block = KV_QUANT_GROUP_SIZE.div_euclid(8);
    let words_per_row = blocks_per_row * words_per_block;
    let mut out = vec![0.0_f32; out_features];

    for (row, out_val) in out.iter_mut().enumerate().take(out_features) {
        let mut row_acc = 0.0_f32;
        for blk in 0..blocks_per_row {
            let group_idx = row * blocks_per_row + blk;
            let w_scale = w_scales.get(group_idx).copied().unwrap_or(0.0);
            let w_min = w_mins.get(group_idx).copied().unwrap_or(0.0);
            let x_scale = x_q8.scales.get(blk).copied().unwrap_or(0.0);
            let x_sum = x_q8.sums.get(blk).copied().unwrap_or(0.0);

            let mut block_int_dot_f32 = 0.0_f32;
            let word_base = row * words_per_row + blk * words_per_block;
            let q_base = blk * KV_QUANT_GROUP_SIZE;

            for w_idx in 0..words_per_block {
                let packed_w = w_nibbles_packed
                    .get(word_base + w_idx)
                    .map_or(ZERO_U32, |&w| w);
                let w_lo_i8x4 = (packed_w & NIBBLE_MASK_U32)
                    | (((packed_w >> 4) & NIBBLE_MASK_U32) << 8)
                    | (((packed_w >> 8) & NIBBLE_MASK_U32) << 16)
                    | (((packed_w >> 12) & NIBBLE_MASK_U32) << 24);
                let w_hi_i8x4 = ((packed_w >> 16) & NIBBLE_MASK_U32)
                    | (((packed_w >> 20) & NIBBLE_MASK_U32) << 8)
                    | (((packed_w >> 24) & NIBBLE_MASK_U32) << 16)
                    | (((packed_w >> 28) & NIBBLE_MASK_U32) << 24);

                let elem_offset = q_base + w_idx * 8;
                let x_lo_i8x4 = u32::from_le_bytes([
                    x_q8.qs
                        .get(elem_offset)
                        .map_or(ZERO_U8, |&q| q.cast_unsigned()),
                    x_q8.qs
                        .get(elem_offset + 1)
                        .map_or(ZERO_U8, |&q| q.cast_unsigned()),
                    x_q8.qs
                        .get(elem_offset + 2)
                        .map_or(ZERO_U8, |&q| q.cast_unsigned()),
                    x_q8.qs
                        .get(elem_offset + 3)
                        .map_or(ZERO_U8, |&q| q.cast_unsigned()),
                ]);
                let x_hi_i8x4 = u32::from_le_bytes([
                    x_q8.qs
                        .get(elem_offset + 4)
                        .map_or(ZERO_U8, |&q| q.cast_unsigned()),
                    x_q8.qs
                        .get(elem_offset + 5)
                        .map_or(ZERO_U8, |&q| q.cast_unsigned()),
                    x_q8.qs
                        .get(elem_offset + 6)
                        .map_or(ZERO_U8, |&q| q.cast_unsigned()),
                    x_q8.qs
                        .get(elem_offset + 7)
                        .map_or(ZERO_U8, |&q| q.cast_unsigned()),
                ]);

                let word_dot = dot4_i8_packed_u32(w_lo_i8x4, x_lo_i8x4)
                    + dot4_i8_packed_u32(w_hi_i8x4, x_hi_i8x4);
                block_int_dot_f32 += match i16::try_from(word_dot) {
                    Ok(v) => f32::from(v),
                    Err(_overflow) => 0.0,
                };
            }

            row_acc = (w_scale * x_scale).mul_add(block_int_dot_f32, w_min.mul_add(x_sum, row_acc));
        }
        *out_val = row_acc;
    }

    out
}

/// Lazily compiled self-hosted throughput & memory kernel suite (`L120.F.1` / `L139.D.2`).
///
/// Wraps the self-hosted compute pipelines (`gather_qmm_swiglu`, `quantize_q8_1`, `mmq_4bit`,
/// `mmq_4bit_bias`, `gqa_decode_fp8_e4m3`, `gqa_decode_bf16`) in [`crate::registry::LazyComputeKernel`]
/// handles so [`SelfHostedKernelSuite::new`] and [`SelfHostedKernelSuite::from_registry`] perform zero
/// eager shader compilations on startup while sharing `OnceLock` state with [`crate::KernelRegistry`].
#[derive(Debug, Clone)]
pub struct SelfHostedKernelSuite {
    pipelines: [std::sync::Arc<crate::registry::LazyComputeKernel>; Self::TOTAL_LAZY_PIPELINES],
}

impl SelfHostedKernelSuite {
    /// Total number of lazy [`std::sync::OnceLock`] pipelines managed by [`SelfHostedKernelSuite`].
    pub const TOTAL_LAZY_PIPELINES: usize = 6;
    const IDX_GATHER_QMM_SWIGLU: usize = 0;
    const IDX_QUANTIZE_Q8_1: usize = 1;
    const IDX_MMQ_4BIT: usize = 2;
    const IDX_MMQ_4BIT_BIAS: usize = 3;
    const IDX_GQA_FP8: usize = 4;
    const IDX_GQA_BF16: usize = 5;

    /// Creates a new [`SelfHostedKernelSuite`] with default [`flm_common::DType::F32`] precision
    /// without eagerly compiling any shaders (`L139.D.2`).
    #[must_use]
    pub fn new(device: std::sync::Arc<dyn gpu_compute::ComputeDevice>) -> Self {
        Self::new_with_dtype(device, flm_common::DType::F32)
    }

    /// Creates a new [`SelfHostedKernelSuite`] for `dtype` without eagerly compiling any shaders (`L139.D.2`).
    #[must_use]
    pub fn new_with_dtype(
        device: std::sync::Arc<dyn gpu_compute::ComputeDevice>,
        dtype: flm_common::DType,
    ) -> Self {
        Self::build_lazy_suite(device, dtype, None)
    }

    /// Creates a [`SelfHostedKernelSuite`] sharing existing [`crate::registry::LazyComputeKernel`] handles
    /// from `registry` (`L139.D.2`).
    #[must_use]
    pub fn from_registry(registry: &crate::KernelRegistry) -> Self {
        Self::build_lazy_suite(
            std::sync::Arc::clone(&registry.device),
            registry.dtype,
            Some(registry),
        )
    }

    fn build_lazy_suite(
        device: std::sync::Arc<dyn gpu_compute::ComputeDevice>,
        dtype: flm_common::DType,
        registry: Option<&crate::KernelRegistry>,
    ) -> Self {
        let dev_gather = std::sync::Arc::clone(&device);
        let norm_dev: std::sync::Arc<dyn gpu_compute::ComputeDevice> =
            std::sync::Arc::new(crate::registry::lazy::ShaderNormalizingDevice(device));
        let gather_qmm_swiglu = crate::KernelRegistry::new_lazy_kernel(
            gpu_compute::KernelId::new(ID_GATHER_QMM_SWIGLU),
            [GATHER_QMM_SWIGLU_WORKGROUP_SIZE_U32, 1, 1],
            move || {
                let boxed = compile_gather_qmm_swiglu_kernel(dev_gather.as_ref())
                    .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
                Ok(std::sync::Arc::from(boxed))
            },
        );
        let dev_q8 = std::sync::Arc::clone(&norm_dev);
        let quantize_q8_1 = Self::from_reg_or_new(
            registry,
            crate::kernels::q8_1::ID_QUANTIZE_Q8_1,
            [crate::kernels::q8_1::QUANTIZE_Q8_1_WORKGROUP_SIZE, 1, 1],
            move || crate::kernels::q8_1::compile_quantize_q8_1_kernel(dev_q8.as_ref()),
        );
        let dev_mmq = std::sync::Arc::clone(&norm_dev);
        let mmq_4bit = Self::from_reg_or_new(
            registry,
            crate::kernels::qgemm::ID_MMQ,
            [256, 1, 1],
            move || crate::kernels::qgemm::compile_mmq_kernel(dev_mmq.as_ref(), dtype, false),
        );
        let dev_mmq_bias = std::sync::Arc::clone(&norm_dev);
        let mmq_4bit_bias = Self::from_reg_or_new(
            registry,
            crate::kernels::qgemm::ID_MMQ_BIAS,
            [256, 1, 1],
            move || crate::kernels::qgemm::compile_mmq_kernel(dev_mmq_bias.as_ref(), dtype, true),
        );
        let dev_fp8 = std::sync::Arc::clone(&norm_dev);
        let gqa_decode_fp8_e4m3 = crate::KernelRegistry::new_lazy_kernel(
            crate::kernels::kv_precision::ID_GQA_DECODE_FP8_E4M3,
            [
                crate::kernels::kv_precision::KV_PRECISION_WORKGROUP_SIZE,
                1,
                1,
            ],
            move || {
                crate::registry::lazy::compile_gqa_kv_precision_kernel(
                    dev_fp8.as_ref(),
                    dtype,
                    true,
                )
            },
        );
        let dev_bf16 = std::sync::Arc::clone(&norm_dev);
        let gqa_decode_bf16 = crate::KernelRegistry::new_lazy_kernel(
            crate::kernels::kv_precision::ID_GQA_DECODE_BF16,
            [
                crate::kernels::kv_precision::KV_PRECISION_WORKGROUP_SIZE,
                1,
                1,
            ],
            move || {
                crate::registry::lazy::compile_gqa_kv_precision_kernel(
                    dev_bf16.as_ref(),
                    dtype,
                    false,
                )
            },
        );
        Self {
            pipelines: [
                gather_qmm_swiglu,
                quantize_q8_1,
                mmq_4bit,
                mmq_4bit_bias,
                gqa_decode_fp8_e4m3,
                gqa_decode_bf16,
            ],
        }
    }

    fn from_reg_or_new<F>(
        registry: Option<&crate::KernelRegistry>,
        id: gpu_compute::KernelId,
        workgroup_size: [u32; 3],
        compile_fn: F,
    ) -> std::sync::Arc<crate::registry::LazyComputeKernel>
    where
        F: Fn() -> flm_common::Result<std::sync::Arc<dyn gpu_compute::ComputeKernel>>
            + Send
            + Sync
            + 'static,
    {
        registry
            .and_then(|r| r.lazy_pipeline_arc(id))
            .unwrap_or_else(|| {
                crate::KernelRegistry::new_lazy_kernel(id, workgroup_size, compile_fn)
            })
    }

    /// Returns the number of [`std::sync::OnceLock`] pipelines initialized so far.
    #[must_use]
    pub fn initialized_pipeline_count(&self) -> usize {
        self.pipelines.iter().filter(|p| p.is_initialized()).count()
    }

    /// Returns `true` if `gather_qmm_swiglu` has been compiled.
    #[must_use]
    pub fn is_gather_qmm_swiglu_initialized(&self) -> bool {
        self.pipelines[Self::IDX_GATHER_QMM_SWIGLU].is_initialized()
    }

    /// Returns `true` if `quantize_q8_1` has been compiled.
    #[must_use]
    pub fn is_quantize_q8_1_initialized(&self) -> bool {
        self.pipelines[Self::IDX_QUANTIZE_Q8_1].is_initialized()
    }

    /// Returns `true` if `mmq_4bit` has been compiled.
    #[must_use]
    pub fn is_mmq_4bit_initialized(&self) -> bool {
        self.pipelines[Self::IDX_MMQ_4BIT].is_initialized()
    }

    /// Returns `true` if `mmq_4bit_bias` has been compiled.
    #[must_use]
    pub fn is_mmq_4bit_bias_initialized(&self) -> bool {
        self.pipelines[Self::IDX_MMQ_4BIT_BIAS].is_initialized()
    }

    /// Returns `true` if `gqa_decode_fp8_e4m3` has been compiled.
    #[must_use]
    pub fn is_gqa_decode_fp8_e4m3_initialized(&self) -> bool {
        self.pipelines[Self::IDX_GQA_FP8].is_initialized()
    }

    /// Returns `true` if `gqa_decode_bf16` has been compiled.
    #[must_use]
    pub fn is_gqa_decode_bf16_initialized(&self) -> bool {
        self.pipelines[Self::IDX_GQA_BF16].is_initialized()
    }

    /// Lazily compiles and returns the `gather_qmm_swiglu` kernel (`L139.D.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if compilation fails on the device.
    pub fn gather_qmm_swiglu_kernel(&self) -> flm_common::Result<KernelArc> {
        self.pipelines[Self::IDX_GATHER_QMM_SWIGLU].try_compile()
    }

    /// Lazily compiles and returns the `quantize_q8_1` kernel (`L139.D.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if compilation fails on the device.
    pub fn quantize_q8_1_kernel(&self) -> flm_common::Result<KernelArc> {
        self.pipelines[Self::IDX_QUANTIZE_Q8_1].try_compile()
    }

    /// Lazily compiles and returns the `mmq_4bit` kernel (`L139.D.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if compilation fails on the device.
    pub fn mmq_4bit_kernel(&self) -> flm_common::Result<KernelArc> {
        self.pipelines[Self::IDX_MMQ_4BIT].try_compile()
    }

    /// Lazily compiles and returns the `mmq_4bit_bias` kernel (`L139.D.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if compilation fails on the device.
    pub fn mmq_4bit_bias_kernel(&self) -> flm_common::Result<KernelArc> {
        self.pipelines[Self::IDX_MMQ_4BIT_BIAS].try_compile()
    }

    /// Lazily compiles and returns the `gqa_decode_fp8_e4m3` kernel (`L139.D.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if compilation fails on the device.
    pub fn gqa_decode_fp8_e4m3_kernel(&self) -> flm_common::Result<KernelArc> {
        self.pipelines[Self::IDX_GQA_FP8].try_compile()
    }

    /// Lazily compiles and returns the `gqa_decode_bf16` kernel (`L139.D.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if compilation fails on the device.
    pub fn gqa_decode_bf16_kernel(&self) -> flm_common::Result<KernelArc> {
        self.pipelines[Self::IDX_GQA_BF16].try_compile()
    }
}

type KernelArc = std::sync::Arc<dyn gpu_compute::ComputeKernel>;
