//! Native GGUF block GPU (`qmv_kquant` / `mmq_kquant`) and zero-heap CPU matmul kernels (`L148.A.1`, `L180.B`).
//!
//! Covers 256-weight super-blocks (`Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, `Q2_K`, `IQ4_XS`) and 32-weight
//! native GGUF blocks (`Q4_0`, `IQ4_NL`, `Q8_0`).

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{
    DType, Error, Result, WeightScheme,
    parallel_scoped::{ColumnSplit, scoped_chunks_mut, scoped_column_blocks_mut},
};
use flm_quant::{BLOCK_IQ4_NL_BYTES, BLOCK_Q4_0_BYTES, BLOCK_Q8_0_BYTES, Q8_BLOCK_ELEMS};
use gpu_compute::{
    device::ComputeDevice,
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId, KernelSpec},
    layout::ShaderType,
};

use super::kquant_blocks::dequantize_raw_gguf_block_into;
use crate::{shader, tensor::GpuTensor};

/// Shader entry point of `qmv_kquant.tmpl.wgsl`.
pub const QMV_KQUANT_ENTRY: &str = "qmv_kquant_kernel";
/// Shader entry point of `mmq_kquant.tmpl.wgsl`.
pub const MMQ_KQUANT_ENTRY: &str = "mmq_kquant_kernel";
/// Workgroup size of `qmv_kquant_kernel` (multi-row workgroup sharing activations across `ROWS_PER_WG` rows).
pub const QMV_KQUANT_WORKGROUP_SIZE: u32 = 64;
/// Default output rows evaluated per workgroup in `qmv_kquant_kernel` (`L190.C`).
pub const QMV_KQUANT_ROWS_PER_WG: u32 = 4;
/// Workgroup tile height (`M`) of `mmq_kquant_kernel`.
pub const MMQ_KQUANT_TILE_M: u32 = 32;
/// Workgroup tile width (`N`) of `mmq_kquant_kernel`.
pub const MMQ_KQUANT_TILE_N: u32 = 32;
/// Weights per K-quant super-block (`QK_K`).
pub const KQUANT_SUPER_BLOCK_ELEMS: usize = flm_quant::QK_K;
/// Bytes per `u32` word of the raw block view.
pub(crate) const BYTES_PER_WORD: usize = 4;
/// Bytes per `f16` scalar element in activation / output / bias bindings.
const BYTES_PER_F16: usize = 2;
/// Bytes per `f32` scalar element in activation / output / bias bindings.
const BYTES_PER_F32: usize = 4;
/// Reflected array stride (`2` bytes) for `f16` shader bindings.
const F16_REFLECTED_STRIDE: usize = 2;
/// Maximum `x` extent of a dispatch grid (`qmv_kquant` wraps rows into `y` beyond it).
const MAX_GRID_DIM_X: u32 = 65_535;
/// Minimum total FLOP elements (`m * out_features * in_features`) before fanning out across CPU workers.
const MIN_PARALLEL_KQUANT_ELEMS: usize = 64 * 1024;
/// Minimum output rows per parallel worker chunk.
const MIN_PARALLEL_ROW_CHUNK: usize = 16;
/// Token tile height keeping `x[tok0..tok1, sb]` hot in L1D while streaming decoded stack super-blocks.
const KQUANT_CPU_TOKEN_TILE: usize = 32;
const ERR_KQUANT_MATMUL_WEIGHT_OVERFLOW: &str =
    "kquant_matmul_cpu weight byte count overflows usize";
const ERR_KQUANT_MATMUL_ACT_OVERFLOW: &str =
    "kquant_matmul_cpu activation element count overflows usize";
const ERR_KQUANT_MATMUL_OUT_OVERFLOW: &str =
    "kquant_matmul_cpu output element count overflows usize";

/// Kernel identifiers of the K-quant MMV family, one per [`WeightScheme`] (`required_kernel_id`).
pub const ID_QMV_Q6_K: KernelId = KernelId::new("qmv_q6_k");
/// `Q5_K` MMV kernel identifier.
pub const ID_QMV_Q5_K: KernelId = KernelId::new("qmv_q5_k");
/// `Q4_K` MMV kernel identifier.
pub const ID_QMV_Q4_K: KernelId = KernelId::new("qmv_q4_k");
/// `Q3_K` MMV kernel identifier.
pub const ID_QMV_Q3_K: KernelId = KernelId::new("qmv_q3_k");
/// `Q2_K` MMV kernel identifier.
pub const ID_QMV_Q2_K: KernelId = KernelId::new("qmv_q2_k");
/// `IQ4_XS` MMV kernel identifier.
pub const ID_QMV_IQ4_XS: KernelId = KernelId::new("qmv_iq4_xs");
/// `IQ4_NL` native GGUF block MMV kernel identifier (`L180.B`).
pub const ID_QMV_IQ4_NL: KernelId = KernelId::new("qmv_iq4_nl");
/// `Q4_0` native GGUF block MMV kernel identifier (`L180.B`).
pub const ID_QMV_Q4_0: KernelId = KernelId::new("qmv_q4_0");
/// `Q8_0` native GGUF block MMV kernel identifier (`L180.B`).
pub const ID_QMV_Q8_0: KernelId = KernelId::new("qmv_q8_0");
/// `Q6_K` integer MMQ kernel identifier.
pub const ID_MMQ_Q6_K: KernelId = KernelId::new("mmq_q6_k");
/// `Q5_K` integer MMQ kernel identifier.
pub const ID_MMQ_Q5_K: KernelId = KernelId::new("mmq_q5_k");
/// `Q4_K` integer MMQ kernel identifier.
pub const ID_MMQ_Q4_K: KernelId = KernelId::new("mmq_q4_k");
/// `Q3_K` integer MMQ kernel identifier.
pub const ID_MMQ_Q3_K: KernelId = KernelId::new("mmq_q3_k");
/// `Q2_K` integer MMQ kernel identifier.
pub const ID_MMQ_Q2_K: KernelId = KernelId::new("mmq_q2_k");
/// `IQ4_XS` integer MMQ kernel identifier.
pub const ID_MMQ_IQ4_XS: KernelId = KernelId::new("mmq_iq4_xs");
/// `IQ4_NL` native GGUF block integer MMQ kernel identifier (`L180.B`).
pub const ID_MMQ_IQ4_NL: KernelId = KernelId::new("mmq_iq4_nl");
/// `Q4_0` native GGUF block integer MMQ kernel identifier (`L180.B`).
pub const ID_MMQ_Q4_0: KernelId = KernelId::new("mmq_q4_0");
/// `Q8_0` native GGUF block integer MMQ kernel identifier (`L180.B`).
pub const ID_MMQ_Q8_0: KernelId = KernelId::new("mmq_q8_0");

/// Every 256-weight [`WeightScheme`] served by the K-quant super-block family, in descending bpw order.
pub const KQUANT_SCHEMES: [WeightScheme; 6] = [
    WeightScheme::Q6K,
    WeightScheme::Q5K,
    WeightScheme::Q4K,
    WeightScheme::Iq4Xs,
    WeightScheme::Q3K,
    WeightScheme::Q2K,
];

/// Compile-time byte-layout selector of `kquant_block.tmpl.wgsl`
/// (`SUB_BITS`, `HIGH_BITS`, `SCALE_BITS`, `HAS_MIN`, `LUT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KquantLayout {
    /// Bits of the low code plane (`ql` / `qs`).
    pub sub_bits: u32,
    /// Bits of the high code plane (`qh` / `hmask`), `0` if absent.
    pub high_bits: u32,
    /// Bits per packed sub-block scale (`8` = `i8`, `6` = packed, `4` = nibble, `0` = single block `d`).
    pub scale_bits: u32,
    /// `true` for affine `w = scale * code - min` layouts carrying a `dmin`.
    pub has_min: bool,
    /// `true` when codes index the `kvalues_iq4nl` codebook.
    pub lut: bool,
}

impl KquantLayout {
    /// `Q6_K`: 4 + 2 bit codes, `i8` scales, 16 sub-blocks of 16 (`210` B).
    pub const Q6_K: Self = Self {
        sub_bits: 4,
        high_bits: 2,
        scale_bits: 8,
        has_min: false,
        lut: false,
    };
    /// `Q5_K`: 4 + 1 bit codes, 6-bit packed scales and mins, 8 sub-blocks of 32 (`176` B).
    pub const Q5_K: Self = Self {
        sub_bits: 4,
        high_bits: 1,
        scale_bits: 6,
        has_min: true,
        lut: false,
    };
    /// `Q4_K`: 4-bit codes, 6-bit packed scales and mins, 8 sub-blocks of 32 (`144` B).
    pub const Q4_K: Self = Self {
        sub_bits: 4,
        high_bits: 0,
        scale_bits: 6,
        has_min: true,
        lut: false,
    };
    /// `Q3_K`: 2 + 1 bit codes, 6-bit packed signed scales, 16 sub-blocks of 16 (`110` B).
    pub const Q3_K: Self = Self {
        sub_bits: 2,
        high_bits: 1,
        scale_bits: 6,
        has_min: false,
        lut: false,
    };
    /// `Q2_K`: 2-bit codes, 4-bit scales and mins, 16 sub-blocks of 16 (`84` B).
    pub const Q2_K: Self = Self {
        sub_bits: 2,
        high_bits: 0,
        scale_bits: 4,
        has_min: true,
        lut: false,
    };
    /// `IQ4_XS`: 4-bit codebook indices, 6-bit signed sub-block scales, 8 sub-blocks of 32 (`136` B).
    pub const IQ4_XS: Self = Self {
        sub_bits: 4,
        high_bits: 0,
        scale_bits: 6,
        has_min: false,
        lut: true,
    };
    /// `Q4_0`: 4-bit symmetric codes (`code - 8`), single `f16` block scale, 32 weights (`18` B, `L180.B`).
    pub const Q4_0: Self = Self {
        sub_bits: 4,
        high_bits: 0,
        scale_bits: 0,
        has_min: false,
        lut: false,
    };
    /// `IQ4_NL`: 4-bit codebook indices, single `f16` block scale, 32 weights (`18` B, `L180.B`).
    pub const IQ4_NL: Self = Self {
        sub_bits: 4,
        high_bits: 0,
        scale_bits: 0,
        has_min: false,
        lut: true,
    };
    /// `Q8_0`: 8-bit signed `i8` codes, single `f16` block scale, 32 weights (`34` B, `L180.B`).
    pub const Q8_0: Self = Self {
        sub_bits: 8,
        high_bits: 0,
        scale_bits: 0,
        has_min: false,
        lut: false,
    };

    /// Layout of a 256-weight K-quant / I-quant super-block `scheme`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidDType`] if `scheme` is not a 256-weight super-block format.
    pub fn for_scheme(scheme: WeightScheme) -> Result<Self> {
        match scheme {
            WeightScheme::Q6K => Ok(Self::Q6_K),
            WeightScheme::Q5K => Ok(Self::Q5_K),
            WeightScheme::Q4K => Ok(Self::Q4_K),
            WeightScheme::Q3K => Ok(Self::Q3_K),
            WeightScheme::Q2K => Ok(Self::Q2_K),
            WeightScheme::Iq4Xs => Ok(Self::IQ4_XS),
            WeightScheme::Plain
            | WeightScheme::Affine4 { .. }
            | WeightScheme::Affine8 { .. }
            | WeightScheme::Gptq4 { .. }
            | WeightScheme::Awq4 { .. }
            | WeightScheme::Mxfp4
            | WeightScheme::Fp8E4m3 { .. }
            | WeightScheme::Iq4Nl => Err(not_kquant(scheme)),
        }
    }

    /// Resolve `(layout, block_elems, bytes_per_block)` for any native GGUF block format served by
    /// `qmv_kquant` / `mmq_kquant` (both 256-weight super-blocks and 32-weight `Q4_0`/`IQ4_NL`/`Q8_0`, `L180.B`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidDType`] if `scheme` is not a supported native GGUF block format.
    pub fn for_gguf_block_scheme(scheme: WeightScheme) -> Result<(Self, usize, usize)> {
        match scheme {
            WeightScheme::Q6K
            | WeightScheme::Q5K
            | WeightScheme::Q4K
            | WeightScheme::Q3K
            | WeightScheme::Q2K
            | WeightScheme::Iq4Xs => Ok((
                Self::for_scheme(scheme)?,
                KQUANT_SUPER_BLOCK_ELEMS,
                scheme.bytes_per_block(),
            )),
            WeightScheme::Iq4Nl => Ok((Self::IQ4_NL, Q8_BLOCK_ELEMS, BLOCK_IQ4_NL_BYTES)),
            WeightScheme::Affine4 {
                group: Q8_BLOCK_ELEMS,
            } => Ok((Self::Q4_0, Q8_BLOCK_ELEMS, BLOCK_Q4_0_BYTES)),
            WeightScheme::Affine8 {
                group: Q8_BLOCK_ELEMS,
            } => Ok((Self::Q8_0, Q8_BLOCK_ELEMS, BLOCK_Q8_0_BYTES)),
            other => Err(not_kquant(other)),
        }
    }
}

/// Kernel identifiers `(mmv, mmq)` of `scheme`.
///
/// # Errors
/// Returns [`Error::InvalidDType`] if `scheme` is not a supported native GGUF block format.
pub fn kquant_kernel_ids(scheme: WeightScheme) -> Result<(KernelId, KernelId)> {
    match scheme {
        WeightScheme::Q6K => Ok((ID_QMV_Q6_K, ID_MMQ_Q6_K)),
        WeightScheme::Q5K => Ok((ID_QMV_Q5_K, ID_MMQ_Q5_K)),
        WeightScheme::Q4K => Ok((ID_QMV_Q4_K, ID_MMQ_Q4_K)),
        WeightScheme::Q3K => Ok((ID_QMV_Q3_K, ID_MMQ_Q3_K)),
        WeightScheme::Q2K => Ok((ID_QMV_Q2_K, ID_MMQ_Q2_K)),
        WeightScheme::Iq4Xs => Ok((ID_QMV_IQ4_XS, ID_MMQ_IQ4_XS)),
        WeightScheme::Iq4Nl => Ok((ID_QMV_IQ4_NL, ID_MMQ_IQ4_NL)),
        WeightScheme::Affine4 {
            group: Q8_BLOCK_ELEMS,
        } => Ok((ID_QMV_Q4_0, ID_MMQ_Q4_0)),
        WeightScheme::Affine8 {
            group: Q8_BLOCK_ELEMS,
        } => Ok((ID_QMV_Q8_0, ID_MMQ_Q8_0)),
        other => Err(not_kquant(other)),
    }
}

fn not_kquant(scheme: WeightScheme) -> Error {
    Error::InvalidDType(format!(
        "{scheme:?} is not a native GGUF K-quant / block-quant scheme"
    ))
}

fn scalar_for_dtype(dtype: DType) -> Result<shader::Scalar> {
    match dtype {
        DType::F32 => Ok(shader::Scalar::F32),
        DType::F16 => Ok(shader::Scalar::F16),
        other => Err(Error::InvalidDType(format!(
            "K-quant kernels support only F32 and F16 scalar dtypes, got {other}"
        ))),
    }
}

/// Push constants of `qmv_kquant_kernel`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct QmvKquantParams {
    /// Number of output rows (`N`).
    pub out_features: u32,
    /// Reduction dimension (`K`, multiple of `block_elems`).
    pub in_features: u32,
}

/// Push constants of `mmq_kquant_kernel`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct MmqKquantParams {
    /// Number of token rows (`M`).
    pub m: u32,
    /// Number of output columns (`N`).
    pub n: u32,
    /// Reduction dimension (`K`, multiple of `block_elems`).
    pub k: u32,
}

/// Bytes of one row of `in_features` weights in `scheme` (`in_features / block_elems * bytes_per_block`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `in_features` is not a positive multiple of the scheme's block size.
pub fn kquant_row_bytes(scheme: WeightScheme, in_features: usize) -> Result<usize> {
    let (_layout, block_elems, bytes_per_block) = KquantLayout::for_gguf_block_scheme(scheme)?;
    if in_features == 0 || !in_features.is_multiple_of(block_elems) {
        return Err(Error::InvalidShape(format!(
            "{scheme:?} in_features ({in_features}) must be a positive multiple of {block_elems}"
        )));
    }
    Ok(in_features.div_euclid(block_elems) * bytes_per_block)
}

/// Packs raw block bytes into the little-endian `u32` view bound as `w_q` on GPU.
///
/// Zero-pads the tail so odd-word formats (`Q6_K`, `Q3_K`, `Q4_0`, `IQ4_NL`, `Q8_0`) stay `u32`-addressable.
#[must_use]
pub fn kquant_bytes_to_words(bytes: &[u8]) -> Vec<u32> {
    let (chunks, rem) = bytes.as_chunks::<BYTES_PER_WORD>();
    let mut out = Vec::with_capacity(chunks.len() + usize::from(!rem.is_empty()));
    out.extend(chunks.iter().map(|c| u32::from_le_bytes(*c)));
    if !rem.is_empty() {
        let mut tail = [0u8; BYTES_PER_WORD];
        for (dst, &src) in tail.iter_mut().zip(rem) {
            *dst = src;
        }
        out.push(u32::from_le_bytes(tail));
    }
    out
}

/// Number of `u32` words the `w_q` binding must hold for `out_features × in_features` weights.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if the shape is not block-aligned.
pub fn kquant_weight_words(
    scheme: WeightScheme,
    out_features: usize,
    in_features: usize,
) -> Result<usize> {
    let total = out_features
        .checked_mul(kquant_row_bytes(scheme, in_features)?)
        .ok_or_else(|| {
            Error::InvalidShape("K-quant weight byte count overflows usize".to_owned())
        })?;
    Ok(total.div_ceil(BYTES_PER_WORD))
}

/// Computes the 2D dispatch grid for `qmv_kquant_kernel` given `out_features` and `rows_per_wg` (`L190.C`).
#[must_use]
pub const fn qmv_kquant_dispatch_grid_for_rows(out_features: u32, rows_per_wg: u32) -> Dispatch {
    let eff_rows = if rows_per_wg == 0 { 1 } else { rows_per_wg };
    let num_wgs = out_features.div_ceil(eff_rows);
    if num_wgs <= MAX_GRID_DIM_X {
        Dispatch::xy(num_wgs, 1)
    } else {
        Dispatch::xy(MAX_GRID_DIM_X, num_wgs.div_ceil(MAX_GRID_DIM_X))
    }
}

/// Computes the 2D dispatch grid for the default multi-row `qmv_kquant_kernel` (`L190.C`).
#[must_use]
pub const fn qmv_kquant_dispatch_grid(out_features: u32) -> Dispatch {
    qmv_kquant_dispatch_grid_for_rows(out_features, QMV_KQUANT_ROWS_PER_WG)
}

/// Compiles `qmv_kquant_kernel` for `scheme` with an explicit `rows_per_wg` tile height (`L190.C`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] for an unsupported `scheme` / `dtype`, [`Error::InvalidShape`]
/// if `rows_per_wg == 0`, or [`Error::Compute`] on shader compilation failure.
pub fn compile_qmv_kquant_kernel_with_rows(
    device: &dyn ComputeDevice,
    scheme: WeightScheme,
    dtype: DType,
    with_bias: bool,
    rows_per_wg: u32,
) -> Result<Arc<dyn ComputeKernel>> {
    if rows_per_wg == 0 {
        return Err(Error::InvalidShape(
            "qmv_kquant rows_per_wg must be >= 1".to_owned(),
        ));
    }
    let (layout, _block_elems, _bytes_per_block) = KquantLayout::for_gguf_block_scheme(scheme)?;
    let (id, _mmq_id) = kquant_kernel_ids(scheme)?;
    let scalar = scalar_for_dtype(dtype)?;
    let subgroup =
        device.caps().subgroup.supports_basic && device.caps().subgroup.supports_arithmetic;
    let tpl = shader::qmv_kquant::Params::builder()
        .scalar(scalar)
        .workgroup_size(QMV_KQUANT_WORKGROUP_SIZE)
        .rows_per_wg(rows_per_wg)
        .subgroup(subgroup)
        .with_bias(with_bias)
        .sub_bits(layout.sub_bits)
        .high_bits(layout.high_bits)
        .scale_bits(layout.scale_bits)
        .has_min(layout.has_min)
        .lut(layout.lut)
        .build()
        .template();
    let spec = KernelSpec::new(id, "")
        .with_entry_point(QMV_KQUANT_ENTRY)
        .with_template(&tpl);
    device.compile(&spec).map_err(|e| super::device_error(&e))
}

/// Compiles multi-row `qmv_kquant_kernel` for `scheme` (`M == 1` MMV over native GGUF blocks / super-blocks).
///
/// # Errors
/// Returns [`Error::InvalidDType`] for an unsupported `scheme` / `dtype` or [`Error::Compute`] on
/// shader compilation failure.
pub fn compile_qmv_kquant_kernel(
    device: &dyn ComputeDevice,
    scheme: WeightScheme,
    dtype: DType,
    with_bias: bool,
) -> Result<Arc<dyn ComputeKernel>> {
    compile_qmv_kquant_kernel_with_rows(device, scheme, dtype, with_bias, QMV_KQUANT_ROWS_PER_WG)
}

/// Compiles `mmq_kquant_kernel` for `scheme` (`M > 8` integer MMQ over `BlockQ8_1` activations).
///
/// # Errors
/// Returns [`Error::InvalidDType`] for an unsupported `scheme` / `dtype` or [`Error::Compute`] on
/// shader compilation failure.
pub fn compile_mmq_kquant_kernel(
    device: &dyn ComputeDevice,
    scheme: WeightScheme,
    dtype: DType,
    with_bias: bool,
) -> Result<Arc<dyn ComputeKernel>> {
    let (layout, _block_elems, _bytes_per_block) = KquantLayout::for_gguf_block_scheme(scheme)?;
    let (_mmv_id, id) = kquant_kernel_ids(scheme)?;
    let scalar = scalar_for_dtype(dtype)?;
    let tpl = shader::mmq_kquant::Params::builder()
        .scalar(scalar)
        .tile_m(MMQ_KQUANT_TILE_M)
        .tile_n(MMQ_KQUANT_TILE_N)
        .has_packed_dot4(device.caps().has_integer_dot_product)
        .with_bias(with_bias)
        .sub_bits(layout.sub_bits)
        .high_bits(layout.high_bits)
        .scale_bits(layout.scale_bits)
        .has_min(layout.has_min)
        .lut(layout.lut)
        .build()
        .template();
    let spec = KernelSpec::new(id, "")
        .with_entry_point(MMQ_KQUANT_ENTRY)
        .with_template(&tpl);
    device.compile(&spec).map_err(|e| super::device_error(&e))
}

/// Device buffers of one native K-quant / GGUF block projection `y = x @ W^T`.
#[derive(Debug, Clone, Copy)]
pub struct KquantMatmulTensors<'a> {
    /// Activations: `[in_features]` for MMV, `[m, in_features]` for MMQ.
    pub x: &'a GpuTensor,
    /// Little-endian `u32` view of the raw row-major block bytes ([`kquant_bytes_to_words`]).
    pub w_q: &'a GpuTensor,
    /// Output: `[out_features]` for MMV, `[m, out_features]` for MMQ.
    pub out: &'a GpuTensor,
    /// Optional per-output-column projection bias `[out_features]`.
    pub proj_bias: Option<&'a GpuTensor>,
}

fn check_kquant_shapes(
    tensors: &KquantMatmulTensors<'_>,
    scheme: WeightScheme,
    (m, out_features, in_features): (usize, usize, usize),
) -> Result<(u32, u32, u32)> {
    let need_words = kquant_weight_words(scheme, out_features, in_features)?;
    if tensors.w_q.numel() < need_words {
        return Err(Error::InvalidShape(format!(
            "{scheme:?} w_q holds {} words, need {need_words} for ({out_features}, {in_features})",
            tensors.w_q.numel()
        )));
    }
    let need_x = m.saturating_mul(in_features);
    let need_out = m.saturating_mul(out_features);
    if tensors.x.numel() < need_x || tensors.out.numel() < need_out {
        return Err(Error::InvalidShape(format!(
            "K-quant activation / output too small: x={} (need {need_x}), out={} (need {need_out})",
            tensors.x.numel(),
            tensors.out.numel()
        )));
    }
    if let Some(bias) = tensors.proj_bias
        && bias.numel() < out_features
    {
        return Err(Error::InvalidShape(format!(
            "K-quant proj_bias holds {} values, need {out_features}",
            bias.numel()
        )));
    }
    let to_u32 = |v: usize, what: &str| {
        u32::try_from(v).map_err(|e| Error::InvalidShape(format!("{what} overflows u32: {e}")))
    };
    Ok((
        to_u32(m, "m")?,
        to_u32(out_features, "out_features")?,
        to_u32(in_features, "in_features")?,
    ))
}

/// Returns the required `u32` word count for the `BlockQ8_1` activation scratch buffer passed to
/// [`record_mmq_kquant`] for `(m, in_features)` (`L180.C`).
#[must_use]
pub const fn mmq_kquant_scratch_words(m: usize, in_features: usize) -> usize {
    let total_elems = m.saturating_mul(in_features);
    let num_blocks = total_elems.div_ceil(super::q8_1::Q8_1_BLOCK_ELEMS);
    let words = num_blocks.saturating_mul(super::q8_1::Q8_1_WORDS_PER_BLOCK);
    if words < super::q8_1::Q8_1_WORDS_PER_BLOCK {
        super::q8_1::Q8_1_WORDS_PER_BLOCK
    } else {
        words
    }
}

/// Infers the activation/output scalar byte size (`2` for `F16`, `4` for `F32`) from binding 0.
#[must_use]
pub(crate) fn kquant_scalar_bytes(kernel: &dyn ComputeKernel) -> usize {
    match kernel.bindings().first().and_then(|b| b.ty.as_ref()) {
        Some(gpu_compute::reflect::ReflectedType::Array {
            stride: F16_REFLECTED_STRIDE,
            ..
        }) => BYTES_PER_F16,
        _ => BYTES_PER_F32,
    }
}

fn checked_binding_bytes(count: usize, elem_bytes: usize, label: &str) -> Result<u64> {
    let bytes = count.checked_mul(elem_bytes).ok_or_else(|| {
        Error::InvalidShape(format!("K-quant {label} byte count overflows usize"))
    })?;
    u64::try_from(bytes)
        .map_err(|e| Error::InvalidShape(format!("K-quant {label} byte count overflows u64: {e}")))
}

/// Records multi-row `qmv_kquant_kernel` onto `stream` over raw [`gpu_compute::Binding`] views
/// with strict byte-length validation on `x`, `w_q`, `out`, and optional `proj_bias` (`L190.C`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on shape / binding size mismatch or [`Error::Compute`] on recording failure.
pub fn record_qmv_kquant_bindings(
    stream: &mut gpu_compute::CommandStream,
    kernel: &dyn ComputeKernel,
    (x, w_q, out, proj_bias): (
        &dyn gpu_compute::Binding,
        &dyn gpu_compute::Binding,
        &dyn gpu_compute::Binding,
        Option<&dyn gpu_compute::Binding>,
    ),
    scheme: WeightScheme,
    (out_features, in_features): (usize, usize),
) -> Result<()> {
    let need_words = kquant_weight_words(scheme, out_features, in_features)?;
    let need_w_bytes = checked_binding_bytes(need_words, BYTES_PER_WORD, "w_q")?;
    if w_q.size_bytes() < need_w_bytes {
        return Err(Error::InvalidShape(format!(
            "{scheme:?} w_q binding holds {} bytes, need {need_w_bytes} for ({out_features}, {in_features})",
            w_q.size_bytes()
        )));
    }
    let elem_bytes = kquant_scalar_bytes(kernel);
    let required_act_bytes = checked_binding_bytes(in_features, elem_bytes, "x")?;
    if x.size_bytes() < required_act_bytes {
        return Err(Error::InvalidShape(format!(
            "{scheme:?} x binding holds {} bytes, need {required_act_bytes} for in_features={in_features}",
            x.size_bytes()
        )));
    }
    let need_out_bytes = checked_binding_bytes(out_features, elem_bytes, "out")?;
    if out.size_bytes() < need_out_bytes {
        return Err(Error::InvalidShape(format!(
            "{scheme:?} out binding holds {} bytes, need {need_out_bytes} for out_features={out_features}",
            out.size_bytes()
        )));
    }
    if let Some(bias) = proj_bias
        && bias.size_bytes() < need_out_bytes
    {
        return Err(Error::InvalidShape(format!(
            "{scheme:?} proj_bias binding holds {} bytes, need {need_out_bytes} for out_features={out_features}",
            bias.size_bytes()
        )));
    }
    let out_u32 = u32::try_from(out_features)
        .map_err(|e| Error::InvalidShape(format!("out_features overflows u32: {e}")))?;
    let in_u32 = u32::try_from(in_features)
        .map_err(|e| Error::InvalidShape(format!("in_features overflows u32: {e}")))?;
    if out_u32 == 0 {
        return Ok(());
    }
    let params = QmvKquantParams {
        out_features: out_u32,
        in_features: in_u32,
    };
    let grid = qmv_kquant_dispatch_grid(out_u32);
    if let Some(bias) = proj_bias {
        stream.dispatch_pushed(kernel, grid, &[x, w_q, out, bias], &params)
    } else {
        stream.dispatch_pushed(kernel, grid, &[x, w_q, out], &params)
    }
    .map_err(|e| super::device_error(&e))
}

/// Records `qmv_kquant_kernel` onto `stream` (`out[n] = Σ_k x[k] · W[n, k]`, `M == 1`) with zero
/// temporary command buffer allocation and zero host `submit_and_wait` stalls (`L180.C`, `L190.C`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on shape / buffer mismatch or [`Error::Compute`] on recording failure.
pub fn record_qmv_kquant(
    stream: &mut gpu_compute::CommandStream,
    kernel: &dyn ComputeKernel,
    tensors: &KquantMatmulTensors<'_>,
    scheme: WeightScheme,
    (out_features, in_features): (usize, usize),
) -> Result<()> {
    let (_m, out_u32, in_u32) =
        check_kquant_shapes(tensors, scheme, (1, out_features, in_features))?;
    if out_u32 == 0 {
        return Ok(());
    }
    let params = QmvKquantParams {
        out_features: out_u32,
        in_features: in_u32,
    };
    let grid = qmv_kquant_dispatch_grid(out_u32);
    if let Some(bias) = tensors.proj_bias {
        stream.dispatch_pushed(
            kernel,
            grid,
            &[tensors.x, tensors.w_q, tensors.out, bias],
            &params,
        )
    } else {
        stream.dispatch_pushed(
            kernel,
            grid,
            &[tensors.x, tensors.w_q, tensors.out],
            &params,
        )
    }
    .map_err(|e| super::device_error(&e))
}

/// Dispatches `qmv_kquant_kernel` synchronously: `out[n] = Σ_k x[k] · W[n, k]` (`M == 1`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on shape / buffer mismatch or [`Error::Compute`] on dispatch failure.
pub fn qmv_kquant_gpu(
    kernel: &dyn ComputeKernel,
    tensors: &KquantMatmulTensors<'_>,
    scheme: WeightScheme,
    (out_features, in_features): (usize, usize),
) -> Result<()> {
    let mut stream = gpu_compute::CommandStream::recording(Arc::clone(tensors.x.device()))
        .map_err(|e| super::device_error(&e))?;
    record_qmv_kquant(
        &mut stream,
        kernel,
        tensors,
        scheme,
        (out_features, in_features),
    )?;
    stream
        .submit_and_wait()
        .map_err(|e| super::device_error(&e))
}

/// Records `quantize_q8_1_kernel` and `mmq_kquant_kernel` onto `stream` without host stalls (`L180.C`).
///
/// Uses caller-supplied `x_q8_scratch` (at least [`mmq_kquant_scratch_words`] `u32`s) and inserts a
/// single compute barrier between activation quantization and the integer MMQ dispatch.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on shape / scratch mismatch or [`Error::Compute`] on recording failure.
pub fn record_mmq_kquant(
    stream: &mut gpu_compute::CommandStream,
    (mmq_kernel, quantize_q8_1_kernel): (&dyn ComputeKernel, &dyn ComputeKernel),
    x_q8_scratch: &dyn gpu_compute::Binding,
    tensors: &KquantMatmulTensors<'_>,
    scheme: WeightScheme,
    (m, out_features, in_features): (usize, usize, usize),
) -> Result<()> {
    let (m_u32, n_u32, k_u32) =
        check_kquant_shapes(tensors, scheme, (m, out_features, in_features))?;
    if m_u32 == 0 || n_u32 == 0 {
        return Ok(());
    }
    let need_words = mmq_kquant_scratch_words(m, in_features);
    let need_bytes = u64::try_from(need_words.saturating_mul(size_of::<u32>()))
        .map_err(|e| Error::InvalidShape(format!("x_q8_scratch bytes overflow u64: {e}")))?;
    if x_q8_scratch.size_bytes() < need_bytes {
        return Err(Error::InvalidShape(format!(
            "mmq_kquant x_q8_scratch holds {} bytes, need {need_bytes}",
            x_q8_scratch.size_bytes()
        )));
    }
    let total_elems = m.saturating_mul(in_features);
    let num_blocks = total_elems.div_ceil(super::q8_1::Q8_1_BLOCK_ELEMS);
    let q8_params = super::q8_1::QuantizeQ8_1Params {
        num_elements: u32::try_from(total_elems)
            .map_err(|e| Error::InvalidShape(format!("num_elements overflows u32: {e}")))?,
        num_blocks: u32::try_from(num_blocks)
            .map_err(|e| Error::InvalidShape(format!("num_blocks overflows u32: {e}")))?,
    };
    let q8_grid = Dispatch::x(
        q8_params
            .num_blocks
            .div_ceil(super::q8_1::QUANTIZE_Q8_1_WORKGROUP_SIZE)
            .max(1),
    );
    stream
        .dispatch_pushed(
            quantize_q8_1_kernel,
            q8_grid,
            &[tensors.x, x_q8_scratch],
            &q8_params,
        )
        .map_err(|e| super::device_error(&e))?;
    stream
        .barrier_compute()
        .map_err(|e| super::device_error(&e))?;
    let params = MmqKquantParams {
        m: m_u32,
        n: n_u32,
        k: k_u32,
    };
    let grid = Dispatch::xy(
        n_u32.div_ceil(MMQ_KQUANT_TILE_N),
        m_u32.div_ceil(MMQ_KQUANT_TILE_M),
    );
    if let Some(bias) = tensors.proj_bias {
        stream.dispatch_pushed(
            mmq_kernel,
            grid,
            &[x_q8_scratch, tensors.w_q, tensors.out, bias],
            &params,
        )
    } else {
        stream.dispatch_pushed(
            mmq_kernel,
            grid,
            &[x_q8_scratch, tensors.w_q, tensors.out],
            &params,
        )
    }
    .map_err(|e| super::device_error(&e))
}

/// Quantizes `x` to `BlockQ8_1` on device and dispatches `mmq_kquant_kernel` in a single command
/// submission: `out[m, n] = Σ_k x[m, k] · W[n, k]` (`M > 8`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on shape / buffer mismatch or [`Error::Compute`] on dispatch failure.
pub fn mmq_kquant_gpu(
    mmq_kernel: &dyn ComputeKernel,
    quantize_q8_1_kernel: &dyn ComputeKernel,
    tensors: &KquantMatmulTensors<'_>,
    scheme: WeightScheme,
    (m, out_features, in_features): (usize, usize, usize),
) -> Result<()> {
    let _dims = check_kquant_shapes(tensors, scheme, (m, out_features, in_features))?;
    let device = tensors.x.device();
    let q8_words = mmq_kquant_scratch_words(m, in_features);
    let x_q8_buf = gpu_compute::TypedBuffer::<u32>::storage(device.as_ref(), q8_words)
        .map_err(|e| super::device_error(&e))?;
    let mut stream = gpu_compute::CommandStream::recording(Arc::clone(device))
        .map_err(|e| super::device_error(&e))?;
    record_mmq_kquant(
        &mut stream,
        (mmq_kernel, quantize_q8_1_kernel),
        &x_q8_buf,
        tensors,
        scheme,
        (m, out_features, in_features),
    )?;
    stream
        .submit_and_wait()
        .map_err(|e| super::device_error(&e))
}

/// Zero-heap parallel streaming CPU matmul over native GGUF blocks (`L180.B`).
///
/// Decodes one raw block at a time into a `[f32; 256]` stack buffer across [`flm_common::Parallelism`].
///
/// # Errors
/// Returns [`Error::InvalidShape`] on shape / buffer mismatch or [`Error::Quant`] on a malformed payload.
pub fn kquant_matmul_cpu(
    scheme: WeightScheme,
    w_bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    (m, out_features, in_features): (usize, usize, usize),
) -> Result<()> {
    let (_layout, block_elems, bytes_per_block) = KquantLayout::for_gguf_block_scheme(scheme)?;
    let row_bytes = kquant_row_bytes(scheme, in_features)?;
    let need_bytes = out_features
        .checked_mul(row_bytes)
        .ok_or_else(|| Error::InvalidShape(ERR_KQUANT_MATMUL_WEIGHT_OVERFLOW.to_owned()))?;
    let need_x = m
        .checked_mul(in_features)
        .ok_or_else(|| Error::InvalidShape(ERR_KQUANT_MATMUL_ACT_OVERFLOW.to_owned()))?;
    let need_out = m
        .checked_mul(out_features)
        .ok_or_else(|| Error::InvalidShape(ERR_KQUANT_MATMUL_OUT_OVERFLOW.to_owned()))?;
    let (Some(payload), Some(x_active), Some(out_active)) = (
        w_bytes.get(..need_bytes),
        x.get(..need_x),
        out.get_mut(..need_out),
    ) else {
        return Err(Error::InvalidShape(format!(
            "kquant_matmul_cpu buffers too small: w={} (need {need_bytes}), x={} (need {need_x}), out={} (need {need_out})",
            w_bytes.len(),
            x.len(),
            out.len()
        )));
    };
    if m == 0 || out_features == 0 {
        return Ok(());
    }

    let total_work = m.saturating_mul(out_features).saturating_mul(in_features);
    if m == 1 {
        let workers = if total_work >= MIN_PARALLEL_KQUANT_ELEMS {
            flm_common::Parallelism::host_gemv_worker_count()
        } else {
            1
        };
        let eval_rows = |start_row: usize, out_chunk: &mut [f32]| {
            let mut stack_blk = [0.0_f32; KQUANT_SUPER_BLOCK_ELEMS];
            for (local_r, dst) in out_chunk.iter_mut().enumerate() {
                let row = start_row + local_r;
                let Some(w_row) = payload.get(row * row_bytes..(row + 1) * row_bytes) else {
                    break;
                };
                let mut sum = 0.0_f32;
                for (b_idx, raw_blk) in w_row.chunks_exact(bytes_per_block).enumerate() {
                    let col0 = b_idx * block_elems;
                    if let Some(w_dec) = stack_blk.get_mut(..block_elems)
                        && let Some(x_sub) = x_active.get(col0..col0 + block_elems)
                        && dequantize_raw_gguf_block_into(scheme, raw_blk, w_dec).is_ok()
                    {
                        sum += flm_simd::dot_f32(w_dec, x_sub);
                    }
                }
                *dst = sum;
            }
        };
        if workers <= 1 {
            eval_rows(0, out_active);
            return Ok(());
        }
        let chunk_rows = out_features
            .div_ceil(workers * 4)
            .max(MIN_PARALLEL_ROW_CHUNK);
        scoped_chunks_mut(out_active, chunk_rows, |chunk_idx, out_chunk| {
            eval_rows(chunk_idx * chunk_rows, out_chunk);
        });
        return Ok(());
    }

    let workers = if total_work >= MIN_PARALLEL_KQUANT_ELEMS {
        flm_common::Parallelism::host().worker_count()
    } else {
        1
    };
    if workers <= 1 {
        let mut stack_blk = [0.0_f32; KQUANT_SUPER_BLOCK_ELEMS];
        let mut tile_acc = [0.0_f32; KQUANT_CPU_TOKEN_TILE];
        for out_col in 0..out_features {
            let Some(w_row) = payload.get(out_col * row_bytes..(out_col + 1) * row_bytes) else {
                break;
            };
            for tok_base in (0..m).step_by(KQUANT_CPU_TOKEN_TILE) {
                let tok_cnt = (m - tok_base).min(KQUANT_CPU_TOKEN_TILE);
                if let Some(acc_slice) = tile_acc.get_mut(..tok_cnt) {
                    acc_slice.fill(0.0);
                }
                for (b_idx, raw_blk) in w_row.chunks_exact(bytes_per_block).enumerate() {
                    let k0 = b_idx * block_elems;
                    let Some(w_dec) = stack_blk.get_mut(..block_elems) else {
                        break;
                    };
                    if dequantize_raw_gguf_block_into(scheme, raw_blk, w_dec).is_err() {
                        break;
                    }
                    for t in 0..tok_cnt {
                        let x_off = (tok_base + t) * in_features + k0;
                        if let (Some(x_sub), Some(acc_slot)) = (
                            x_active.get(x_off..x_off + block_elems),
                            tile_acc.get_mut(t),
                        ) {
                            *acc_slot += flm_simd::dot_f32(w_dec, x_sub);
                        }
                    }
                }
                for t in 0..tok_cnt {
                    if let (Some(val), Some(dst)) = (
                        tile_acc.get(t).copied(),
                        out_active.get_mut((tok_base + t) * out_features + out_col),
                    ) {
                        *dst = val;
                    }
                }
            }
        }
        return Ok(());
    }
    let col_chunk = out_features
        .div_ceil(workers * 4)
        .max(MIN_PARALLEL_ROW_CHUNK);
    let split = ColumnSplit {
        data: out_active,
        row_len: out_features,
        block_cols: col_chunk,
        block_rows: ColumnSplit::<f32>::ALL_ROWS,
    };
    scoped_column_blocks_mut(split, |block_idx, mut view| {
        let col_start = block_idx * col_chunk;
        let cols = view.cols();
        let tokens = view.rows();
        let mut stack_blk = [0.0_f32; KQUANT_SUPER_BLOCK_ELEMS];
        let mut tile_acc = [0.0_f32; KQUANT_CPU_TOKEN_TILE];
        for local_c in 0..cols {
            let out_col = col_start + local_c;
            let Some(w_row) = payload.get(out_col * row_bytes..(out_col + 1) * row_bytes) else {
                break;
            };
            for tok_base in (0..tokens).step_by(KQUANT_CPU_TOKEN_TILE) {
                let tok_cnt = (tokens - tok_base).min(KQUANT_CPU_TOKEN_TILE);
                if let Some(acc_slice) = tile_acc.get_mut(..tok_cnt) {
                    acc_slice.fill(0.0);
                }
                for (b_idx, raw_blk) in w_row.chunks_exact(bytes_per_block).enumerate() {
                    let k0 = b_idx * block_elems;
                    let Some(w_dec) = stack_blk.get_mut(..block_elems) else {
                        break;
                    };
                    if dequantize_raw_gguf_block_into(scheme, raw_blk, w_dec).is_err() {
                        break;
                    }
                    for t in 0..tok_cnt {
                        let x_off = (tok_base + t) * in_features + k0;
                        if let (Some(x_sub), Some(acc_slot)) = (
                            x_active.get(x_off..x_off + block_elems),
                            tile_acc.get_mut(t),
                        ) {
                            *acc_slot += flm_simd::dot_f32(w_dec, x_sub);
                        }
                    }
                }
                for t in 0..tok_cnt {
                    if let (Some(out_row), Some(&val)) =
                        (view.row_mut(tok_base + t), tile_acc.get(t))
                        && let Some(dst) = out_row.get_mut(local_c)
                    {
                        *dst = val;
                    }
                }
            }
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use gpu_compute::{CommandStream, ComputeDevice, TypedBuffer};

    use super::*;

    #[derive(Debug)]
    struct DummyQmvKernel;

    impl ComputeKernel for DummyQmvKernel {
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }

        fn id(&self) -> KernelId {
            ID_QMV_Q4_K
        }

        fn workgroup_size(&self) -> [u32; 3] {
            [QMV_KQUANT_WORKGROUP_SIZE, 1, 1]
        }

        fn bindings(&self) -> &[gpu_compute::reflect::BindingInfo] {
            &[]
        }

        fn binding_count(&self) -> usize {
            3
        }

        fn push_constant_size(&self) -> u32 {
            8
        }
    }

    #[test]
    fn test_qmv_kquant_dispatch_grid_divides_by_rows_per_wg() {
        assert_eq!(qmv_kquant_dispatch_grid(1), Dispatch::xy(1, 1));
        assert_eq!(qmv_kquant_dispatch_grid(4), Dispatch::xy(1, 1));
        assert_eq!(qmv_kquant_dispatch_grid(5), Dispatch::xy(2, 1));
        assert_eq!(qmv_kquant_dispatch_grid(1024), Dispatch::xy(256, 1));
        let wrapped = qmv_kquant_dispatch_grid(MAX_GRID_DIM_X * QMV_KQUANT_ROWS_PER_WG + 1);
        assert_eq!(wrapped, Dispatch::xy(MAX_GRID_DIM_X, 2));
    }

    #[test]
    fn test_record_qmv_kquant_bindings_rejects_undersized_x_out_and_bias() -> Result<()> {
        const OUT_F: usize = 8;
        const IN_F: usize = 256;
        let dev: Arc<dyn ComputeDevice> = Arc::new(crate::CpuDevice::new());
        let w_words = kquant_weight_words(WeightScheme::Q4K, OUT_F, IN_F)?;
        let w_ok = TypedBuffer::<u32>::storage(dev.as_ref(), w_words)
            .map_err(|e| super::super::device_error(&e))?;
        let w_small = TypedBuffer::<u32>::storage(dev.as_ref(), w_words - 1)
            .map_err(|e| super::super::device_error(&e))?;
        let x_ok = TypedBuffer::<f32>::storage(dev.as_ref(), IN_F)
            .map_err(|e| super::super::device_error(&e))?;
        let x_small = TypedBuffer::<f32>::storage(dev.as_ref(), IN_F - 1)
            .map_err(|e| super::super::device_error(&e))?;
        let out_ok = TypedBuffer::<f32>::storage(dev.as_ref(), OUT_F)
            .map_err(|e| super::super::device_error(&e))?;
        let out_small = TypedBuffer::<f32>::storage(dev.as_ref(), OUT_F - 1)
            .map_err(|e| super::super::device_error(&e))?;
        let bias_small = TypedBuffer::<f32>::storage(dev.as_ref(), OUT_F - 1)
            .map_err(|e| super::super::device_error(&e))?;
        let kernel = DummyQmvKernel;

        let mut stream = CommandStream::recording(Arc::clone(&dev))
            .map_err(|e| super::super::device_error(&e))?;
        let err_w = record_qmv_kquant_bindings(
            &mut stream,
            &kernel,
            (&x_ok, &w_small, &out_ok, None),
            WeightScheme::Q4K,
            (OUT_F, IN_F),
        )
        .expect_err("undersized w_q must fail");
        assert!(matches!(err_w, Error::InvalidShape(_)));

        let err_x = record_qmv_kquant_bindings(
            &mut stream,
            &kernel,
            (&x_small, &w_ok, &out_ok, None),
            WeightScheme::Q4K,
            (OUT_F, IN_F),
        )
        .expect_err("undersized x must fail");
        assert!(matches!(err_x, Error::InvalidShape(_)));
        assert!(err_x.to_string().contains("x binding"));

        let err_out = record_qmv_kquant_bindings(
            &mut stream,
            &kernel,
            (&x_ok, &w_ok, &out_small, None),
            WeightScheme::Q4K,
            (OUT_F, IN_F),
        )
        .expect_err("undersized out must fail");
        assert!(matches!(err_out, Error::InvalidShape(_)));
        assert!(err_out.to_string().contains("out binding"));

        let err_bias = record_qmv_kquant_bindings(
            &mut stream,
            &kernel,
            (&x_ok, &w_ok, &out_ok, Some(&bias_small)),
            WeightScheme::Q4K,
            (OUT_F, IN_F),
        )
        .expect_err("undersized proj_bias must fail");
        assert!(matches!(err_bias, Error::InvalidShape(_)));
        assert!(err_bias.to_string().contains("proj_bias binding"));
        Ok(())
    }
}
