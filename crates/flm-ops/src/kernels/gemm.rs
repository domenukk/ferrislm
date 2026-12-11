//! 2D workgroup-tiled 4-bit affine GEMM kernel and CPU reference (`gemm_4bit`).
//!
//! Evaluates matrix-matrix multiplication $C = A \cdot W^T$ (with optional projection bias)
//! for vision tower encoding and batched decode prefill, using 4-bit affine dequantization.

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use flm_quant::{QuantizedMatrix, matmul::qmv as quant_qmv};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

use crate::{kernels::qgemm::QUANT_GROUP_SIZE, tensor::GpuTensor};

/// Kernel identifier for 2D tiled 4-bit GEMM (`gemm_4bit`).
pub const ID_GEMM: KernelId = KernelId::new("gemm_4bit");
/// Kernel identifier for 2D tiled 4-bit GEMM reading `bf16x2` `packed_sb` (`gemm_4bit_packed`).
pub const ID_GEMM_PACKED: KernelId = KernelId::new("gemm_4bit_packed");
/// Kernel identifier for 2D tiled 4-bit GEMM with additive projection bias (`gemm_4bit_bias`).
pub const ID_GEMM_BIAS: KernelId = KernelId::new("gemm_4bit_bias");
const GEMM_4BIT_ENTRY: &str = "gemm_4bit_kernel";

/// Tile dimension along M (rows of A, batch / token dimension).
pub const GEMM_TILE_M: u32 = 16;
/// Tile dimension along N (rows of W, output feature dimension).
pub const GEMM_TILE_N: u32 = 16;
/// Tile dimension along K (columns of A and W, reduction dimension).
pub const GEMM_TILE_K: u32 = 64;

/// Workgroup invocation count for GEMM (`GEMM_TILE_M * GEMM_TILE_N` = 256 invocations).
pub const GEMM_WORKGROUP_SIZE: u32 = 256;

/// Kernel identifier for the register-blocked 4-bit GEMM (`gemm_4bit_tiled_kernel`, `L170.B.2`).
pub const ID_GEMM_TILED: KernelId = KernelId::new("gemm_4bit_tiled");
/// Entry point of the register-blocked 4-bit GEMM in `gemm.tmpl.wgsl`.
const GEMM_TILED_ENTRY: &str = "gemm_4bit_tiled_kernel";
/// Output rows (tokens) per register-blocked GEMM workgroup (`RB_M`).
pub const GEMM_TILED_M: u32 = 32;
/// Output features per register-blocked GEMM workgroup (`RB_N`).
pub const GEMM_TILED_N: u32 = 64;

/// Kernel identifier for the compact `16 x 64` register-blocked 4-bit GEMM (`gemm_4bit_tiled_m16_kernel`).
pub const ID_GEMM_TILED_M16: KernelId = KernelId::new("gemm_4bit_tiled_m16");
/// Entry point of the `16 x 64` register-blocked 4-bit GEMM in `gemm.tmpl.wgsl`.
const GEMM_TILED_M16_ENTRY: &str = "gemm_4bit_tiled_m16_kernel";
/// Output rows (tokens) per compact `16 x 64` GEMM workgroup (`RBM16_M`).
pub const GEMM_TILED_M16_M: u32 = 16;
/// Output features per compact `16 x 64` GEMM workgroup (`RBM16_N`).
pub const GEMM_TILED_M16_N: u32 = 64;

/// Kernel identifier for the `24 x 64` register-blocked 4-bit GEMM (`gemm_4bit_tiled_m24_kernel`).
pub const ID_GEMM_TILED_M24: KernelId = KernelId::new("gemm_4bit_tiled_m24");
/// Entry point of the `24 x 64` register-blocked 4-bit GEMM in `gemm.tmpl.wgsl`.
const GEMM_TILED_M24_ENTRY: &str = "gemm_4bit_tiled_m24_kernel";
/// Output rows (tokens) per `24 x 64` GEMM workgroup (`RBM24_M`).
pub const GEMM_TILED_M24_M: u32 = 24;
/// Output features per `24 x 64` GEMM workgroup (`RBM24_N`).
pub const GEMM_TILED_M24_N: u32 = 64;

/// Kernel identifier for the `48 x 32` register-blocked 4-bit GEMM (`gemm_4bit_tiled_m48_kernel`).
pub const ID_GEMM_TILED_M48: KernelId = KernelId::new("gemm_4bit_tiled_m48");
/// Entry point of the `48 x 32` register-blocked 4-bit GEMM in `gemm.tmpl.wgsl`.
const GEMM_TILED_M48_ENTRY: &str = "gemm_4bit_tiled_m48_kernel";
/// Output rows (tokens) per `48 x 32` GEMM workgroup (`RBM48_M`).
pub const GEMM_TILED_M48_M: u32 = 48;
/// Output features per `48 x 32` GEMM workgroup (`RBM48_N`).
pub const GEMM_TILED_M48_N: u32 = 32;

/// Maximum single-tile batch row count `M` where `gemm_4bit_tiled_m16` runs with 1 `M`-tile (`M <= 16`).
pub const GEMM_TILED_M16_MAX_ROWS: usize = 16;
/// Maximum single-tile batch row count `M` where `gemm_4bit_tiled_m24` runs with 1 `M`-tile (`M <= 24`).
pub const GEMM_TILED_M24_MAX_ROWS: usize = 24;
/// Maximum single-tile batch row count `M` where `gemm_4bit_tiled` (`32 x 64`) runs with 1 `M`-tile (`M <= 32`).
pub const GEMM_TILED_M32_MAX_ROWS: usize = 32;
/// Maximum single-tile batch row count `M` where `gemm_4bit_tiled_m48` runs with 1 `M`-tile (`M <= 48`).
pub const GEMM_TILED_M48_MAX_ROWS: usize = 48;

const GEMM_VARIANT_M32: u8 = 0;
const GEMM_VARIANT_M16: u8 = 1;
const GEMM_VARIANT_M48: u8 = 2;
const GEMM_VARIANT_M24: u8 = 3;
const GEMM_VARIANT_UNTILED_PACKED: u8 = 4;

/// One compiled register-blocked GEMM kernel, keyed by its device, activation dtype, and variant.
struct CachedGemmTiledKernel {
    device: std::sync::Weak<dyn gpu_compute::ComputeDevice>,
    dtype: flm_common::DType,
    variant: u8,
    kernel: std::sync::Weak<dyn ComputeKernel>,
}

struct TlGemmSlot {
    dev_key: usize,
    dtype_tag: u8,
    variant: u8,
    kernel: std::sync::Weak<dyn ComputeKernel>,
}

impl TlGemmSlot {
    const fn empty() -> Self {
        Self {
            dev_key: 0,
            dtype_tag: 0,
            variant: 0,
            kernel: std::sync::Weak::<crate::device::cpu::CpuKernel>::new(),
        }
    }
}

fn get_or_compile_gemm_tiled_variant(
    device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
    dtype: flm_common::DType,
    variant: u8,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<Vec<CachedGemmTiledKernel>>> =
        std::sync::OnceLock::new();
    thread_local! {
        #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
        static TL_GEMM: std::cell::RefCell<[TlGemmSlot; 4]> = const {
            std::cell::RefCell::new([
                TlGemmSlot::empty(),
                TlGemmSlot::empty(),
                TlGemmSlot::empty(),
                TlGemmSlot::empty(),
            ])
        };
    }
    let (scalar, dtype_tag) = match dtype {
        flm_common::DType::F32 => (crate::shader::Scalar::F32, 1u8),
        flm_common::DType::F16 => (crate::shader::Scalar::F16, 2u8),
        other => {
            return Err(Error::InvalidDType(format!(
                "gemm_4bit_tiled supports f32/f16 activations, got {other}"
            )));
        }
    };
    let dev_key = std::sync::Arc::as_ptr(device).cast::<()>() as usize;
    let tl_hit = TL_GEMM.with(|cell| {
        let slots = cell.borrow();
        for slot in slots.iter() {
            if slot.dev_key == dev_key
                && slot.dtype_tag == dtype_tag
                && slot.variant == variant
                && let Some(k) = slot.kernel.upgrade()
            {
                return Some(k);
            }
        }
        None
    });
    if let Some(k) = tl_hit {
        return Ok(k);
    }

    let mut entries = CACHE
        .get_or_init(|| std::sync::Mutex::new(Vec::new()))
        .lock()
        .map_err(|err| Error::Compute(format!("gemm_4bit_tiled cache lock: {err}")))?;
    entries.retain(|entry| entry.device.strong_count() > 0 && entry.kernel.strong_count() > 0);
    let key = std::sync::Arc::downgrade(device);
    let kernel = if let Some(existing) = entries
        .iter()
        .find(|entry| {
            std::sync::Weak::ptr_eq(&entry.device, &key)
                && entry.dtype == dtype
                && entry.variant == variant
        })
        .and_then(|entry| entry.kernel.upgrade())
    {
        existing
    } else {
        let tmpl = crate::shader::gemm::Params::builder()
            .scalar(scalar)
            .tile_m(GEMM_TILE_M)
            .tile_n(GEMM_TILE_N)
            .tile_k(GEMM_TILE_K)
            .quant_group_size(GEMM_TEMPLATE_QUANT_GROUP_SIZE)
            .nibbles_per_word(GEMM_TEMPLATE_NIBBLES_PER_WORD)
            .with_bias(false)
            .packed_sb(true)
            .build()
            .template();
        let (kid, entry_name) = match variant {
            GEMM_VARIANT_M16 => (ID_GEMM_TILED_M16, GEMM_TILED_M16_ENTRY),
            GEMM_VARIANT_M24 => (ID_GEMM_TILED_M24, GEMM_TILED_M24_ENTRY),
            GEMM_VARIANT_M48 => (ID_GEMM_TILED_M48, GEMM_TILED_M48_ENTRY),
            GEMM_VARIANT_UNTILED_PACKED => (ID_GEMM_PACKED, GEMM_4BIT_ENTRY),
            _ => (ID_GEMM_TILED, GEMM_TILED_ENTRY),
        };
        let spec = crate::embedded_spirv::resolve_kernel_spec(
            device.as_ref(),
            kid,
            entry_name,
            Some(&tmpl),
            None,
        );
        let compiled = device
            .compile(&spec)
            .map_err(|e| Error::Compute(format!("compile {} kernel: {e}", kid.as_str())))?;
        entries.push(CachedGemmTiledKernel {
            device: key,
            dtype,
            variant,
            kernel: std::sync::Arc::downgrade(&compiled),
        });
        compiled
    };
    drop(entries);
    TL_GEMM.with(|cell| {
        let mut slots = cell.borrow_mut();
        slots.rotate_right(1);
        if let Some(first) = slots.first_mut() {
            *first = TlGemmSlot {
                dev_key,
                dtype_tag,
                variant,
                kernel: std::sync::Arc::downgrade(&kernel),
            };
        }
    });
    Ok(kernel)
}

/// Compile (or fetch from the per-device cache) the register-blocked 4-bit GEMM
/// ([`ID_GEMM_TILED`]) for `dtype` activations.
///
/// # Errors
/// Returns [`Error::InvalidDType`] for activations other than `f32`/`f16`, or [`Error::Compute`]
/// if the cache lock is poisoned or compilation fails.
pub fn get_or_compile_gemm_4bit_tiled_kernel(
    device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
    dtype: flm_common::DType,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    get_or_compile_gemm_tiled_variant(device, dtype, GEMM_VARIANT_M32)
}

/// Compile (or fetch from the per-device cache) the compact `16 x 64` register-blocked 4-bit GEMM
/// ([`ID_GEMM_TILED_M16`]) for `dtype` activations (`M <= 16`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] for activations other than `f32`/`f16`, or [`Error::Compute`]
/// if the cache lock is poisoned or compilation fails.
pub fn get_or_compile_gemm_4bit_tiled_m16_kernel(
    device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
    dtype: flm_common::DType,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    get_or_compile_gemm_tiled_variant(device, dtype, GEMM_VARIANT_M16)
}

/// Compile (or fetch from the per-device cache) the `24 x 64` register-blocked 4-bit GEMM
/// ([`ID_GEMM_TILED_M24`]) for `dtype` activations (`16 < M <= 24`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] for activations other than `f32`/`f16`, or [`Error::Compute`]
/// if the cache lock is poisoned or compilation fails.
pub fn get_or_compile_gemm_4bit_tiled_m24_kernel(
    device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
    dtype: flm_common::DType,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    get_or_compile_gemm_tiled_variant(device, dtype, GEMM_VARIANT_M24)
}

/// Compile (or fetch from the per-device cache) the `48 x 32` register-blocked 4-bit GEMM
/// ([`ID_GEMM_TILED_M48`]) for `dtype` activations (`32 < M <= 48`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] for activations other than `f32`/`f16`, or [`Error::Compute`]
/// if the cache lock is poisoned or compilation fails.
pub fn get_or_compile_gemm_4bit_tiled_m48_kernel(
    device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
    dtype: flm_common::DType,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    get_or_compile_gemm_tiled_variant(device, dtype, GEMM_VARIANT_M48)
}

/// Compile (or fetch from the per-device cache) the `16 x 16` 4-bit GEMM reading `bf16x2`
/// `packed_sb` ([`ID_GEMM_PACKED`]) for `dtype` activations (`L180.A`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] for activations other than `f32`/`f16`, or [`Error::Compute`]
/// if the cache lock is poisoned or compilation fails.
pub fn get_or_compile_gemm_4bit_packed_kernel(
    device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
    dtype: flm_common::DType,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    get_or_compile_gemm_tiled_variant(device, dtype, GEMM_VARIANT_UNTILED_PACKED)
}

impl crate::KernelRegistry {
    fn gemm_tiled_variant_pinned(
        &self,
        device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
        variant: u8,
    ) -> Result<std::sync::Arc<dyn ComputeKernel>> {
        if std::sync::Arc::ptr_eq(&self.device, device)
            && let Some(slot) = self.gemm_tiled_slots.get(usize::from(variant))
        {
            if let Some(existing) = slot.get() {
                return Ok(std::sync::Arc::clone(existing));
            }
            let compiled = get_or_compile_gemm_tiled_variant(device, self.dtype, variant)?;
            return Ok(match slot.set(std::sync::Arc::clone(&compiled)) {
                Ok(()) => compiled,
                Err(_raced) => slot.get().map_or(compiled, std::sync::Arc::clone),
            });
        }
        get_or_compile_gemm_tiled_variant(device, self.dtype, variant)
    }

    /// Fetch or compile the `32 x 64` register-blocked 4-bit GEMM kernel pinned to this registry.
    ///
    /// # Errors
    /// Returns [`Error::InvalidDType`] or [`Error::Compute`] on unsupported dtype or compile error.
    pub fn gemm_4bit_tiled_pinned(
        &self,
        device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
    ) -> Result<std::sync::Arc<dyn ComputeKernel>> {
        self.gemm_tiled_variant_pinned(device, GEMM_VARIANT_M32)
    }

    /// Fetch or compile the `16 x 64` register-blocked 4-bit GEMM kernel pinned to this registry.
    ///
    /// # Errors
    /// Returns [`Error::InvalidDType`] or [`Error::Compute`] on unsupported dtype or compile error.
    pub fn gemm_4bit_tiled_m16_pinned(
        &self,
        device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
    ) -> Result<std::sync::Arc<dyn ComputeKernel>> {
        self.gemm_tiled_variant_pinned(device, GEMM_VARIANT_M16)
    }

    /// Fetch or compile the `24 x 64` register-blocked 4-bit GEMM kernel pinned to this registry.
    ///
    /// # Errors
    /// Returns [`Error::InvalidDType`] or [`Error::Compute`] on unsupported dtype or compile error.
    pub fn gemm_4bit_tiled_m24_pinned(
        &self,
        device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
    ) -> Result<std::sync::Arc<dyn ComputeKernel>> {
        self.gemm_tiled_variant_pinned(device, GEMM_VARIANT_M24)
    }

    /// Fetch or compile the `48 x 32` register-blocked 4-bit GEMM kernel pinned to this registry.
    ///
    /// # Errors
    /// Returns [`Error::InvalidDType`] or [`Error::Compute`] on unsupported dtype or compile error.
    pub fn gemm_4bit_tiled_m48_pinned(
        &self,
        device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
    ) -> Result<std::sync::Arc<dyn ComputeKernel>> {
        self.gemm_tiled_variant_pinned(device, GEMM_VARIANT_M48)
    }
}

/// `QUANT_GROUP_SIZE` / `NIBBLES_PER_WORD` template parameters of `gemm.tmpl.wgsl`
/// ([`QUANT_GROUP_SIZE`] and [`NIBBLES_PER_WORD`] as `u32`).
const GEMM_TEMPLATE_QUANT_GROUP_SIZE: u32 = 64;
const GEMM_TEMPLATE_NIBBLES_PER_WORD: u32 = 8;
const _: () = assert!(
    GEMM_TEMPLATE_QUANT_GROUP_SIZE as usize == QUANT_GROUP_SIZE
        && GEMM_TEMPLATE_NIBBLES_PER_WORD as usize == NIBBLES_PER_WORD
);

/// Number of 4-bit nibbles packed per 32-bit unsigned integer.
pub const NIBBLES_PER_WORD: usize = 8;

const ERR_M_OVERFLOW: &str = "M dimension exceeds u32 capacity";
const ERR_N_OVERFLOW: &str = "N dimension exceeds u32 capacity";
const ERR_K_OVERFLOW: &str = "K dimension exceeds u32 capacity";
const ERR_A_LEN_MISMATCH: &str = "activation matrix A length does not match m * k";
const ERR_WQ_LEN_MISMATCH: &str = "quantized weights w_q length does not match n * (k / 8)";
const ERR_SCALES_LEN_MISMATCH: &str = "scales length does not match n * (k / 64)";
const ERR_BIASES_LEN_MISMATCH: &str = "biases length does not match n * (k / 64)";
const ERR_OUT_LEN_MISMATCH: &str = "output matrix C length does not match m * n";
const ERR_PROJ_BIAS_LEN_MISMATCH: &str = "proj_bias length does not match n";
const ERR_K_NOT_ALIGNED: &str = "K dimension must be a multiple of QUANT_GROUP_SIZE (64)";
const ERR_K_NOT_NIBBLE_ALIGNED: &str = "K dimension must be a multiple of NIBBLES_PER_WORD (8)";

/// Push constant parameters for 2D tiled 4-bit GEMM (`gemm_4bit`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct GemmParams {
    /// Number of rows in A and C (batch / token count).
    pub m: u32,
    /// Number of rows in W and columns in C (output features).
    pub n: u32,
    /// Number of columns in A and W (input features / reduction dimension).
    pub k: u32,
}

/// GPU tensor bundle for 4-bit GEMM dispatch.
#[derive(Debug)]
pub struct GemmTensors<'a> {
    /// Input activation matrix `A` ($M \times K$).
    pub a: &'a GpuTensor,
    /// Packed 4-bit weight matrix `W_q` ($N \times (K / 8)$).
    pub w_q: &'a GpuTensor,
    /// Affine scales ($N \times (K / 64)$).
    pub scales: &'a GpuTensor,
    /// Affine biases ($N \times (K / 64)$).
    pub biases: &'a GpuTensor,
    /// Output matrix `C` ($M \times N$).
    pub out_c: &'a GpuTensor,
    /// Optional additive projection bias ($N$).
    pub proj_bias: Option<&'a GpuTensor>,
}

/// CPU reference inputs for 4-bit GEMM.
#[derive(Debug)]
pub struct GemmCpuInputs<'a> {
    /// Input activation matrix `A` (row-major $M \times K$).
    pub a: &'a [f32],
    /// Packed 4-bit weights `W_q` (row-major $N \times (K / 8)$).
    pub w_q: &'a [u32],
    /// Scales ($N \times (K / 64)$).
    pub scales: &'a [f32],
    /// Biases ($N \times (K / 64)$).
    pub biases: &'a [f32],
    /// Optional additive projection bias ($N$).
    pub proj_bias: Option<&'a [f32]>,
    /// Number of rows in A and C.
    pub m: usize,
    /// Number of rows in W and columns in C.
    pub n: usize,
    /// Number of columns in A and W.
    pub k: usize,
    /// Output buffer (row-major $M \times N$).
    pub out_c: &'a mut [f32],
}

/// Exact CPU reference implementation for 4-bit GEMM ($C = A \cdot W^T$).
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if dimensions or slice lengths mismatch.
pub fn gemm_cpu(inputs: &mut GemmCpuInputs<'_>) -> Result<()> {
    if !inputs.k.is_multiple_of(QUANT_GROUP_SIZE) {
        return Err(Error::InvalidShape(format!(
            "{ERR_K_NOT_ALIGNED}: k={}",
            inputs.k
        )));
    }
    let expected_a_len = inputs.m.saturating_mul(inputs.k);
    if inputs.a.len() != expected_a_len {
        return Err(Error::InvalidShape(format!(
            "{ERR_A_LEN_MISMATCH}: got {}, expected {expected_a_len}",
            inputs.a.len()
        )));
    }
    let words_per_row = inputs.k.div_euclid(NIBBLES_PER_WORD);
    let expected_wq_len = inputs.n.saturating_mul(words_per_row);
    if inputs.w_q.len() != expected_wq_len {
        return Err(Error::InvalidShape(format!(
            "{ERR_WQ_LEN_MISMATCH}: got {}, expected {expected_wq_len}",
            inputs.w_q.len()
        )));
    }
    let groups_per_row = inputs.k.div_euclid(QUANT_GROUP_SIZE);
    let expected_sb_len = inputs.n.saturating_mul(groups_per_row);
    if inputs.scales.len() != expected_sb_len {
        return Err(Error::InvalidShape(format!(
            "{ERR_SCALES_LEN_MISMATCH}: got {}, expected {expected_sb_len}",
            inputs.scales.len()
        )));
    }
    if inputs.biases.len() != expected_sb_len {
        return Err(Error::InvalidShape(format!(
            "{ERR_BIASES_LEN_MISMATCH}: got {}, expected {expected_sb_len}",
            inputs.biases.len()
        )));
    }
    let expected_out_len = inputs.m.saturating_mul(inputs.n);
    if inputs.out_c.len() != expected_out_len {
        return Err(Error::InvalidShape(format!(
            "{ERR_OUT_LEN_MISMATCH}: got {}, expected {expected_out_len}",
            inputs.out_c.len()
        )));
    }
    if let Some(bias) = inputs.proj_bias
        && bias.len() != inputs.n
    {
        return Err(Error::InvalidShape(format!(
            "{ERR_PROJ_BIAS_LEN_MISMATCH}: got {}, expected {}",
            bias.len(),
            inputs.n
        )));
    }

    let matrix = QuantizedMatrix::from_dims(
        inputs.w_q,
        inputs.scales,
        inputs.biases,
        inputs.n,
        inputs.k,
        QUANT_GROUP_SIZE,
    );

    for (row_idx, out_row) in inputs.out_c.chunks_exact_mut(inputs.n).enumerate() {
        let a_start = row_idx.saturating_mul(inputs.k);
        let a_end = a_start.saturating_add(inputs.k);
        let Some(a_row) = inputs.a.get(a_start..a_end) else {
            return Err(Error::InvalidShape(
                "activation row index out of bounds".to_owned(),
            ));
        };
        quant_qmv(a_row, &matrix, out_row)?;
        if let Some(bias) = inputs.proj_bias {
            for (val, &b) in out_row.iter_mut().zip(bias.iter()) {
                *val += b;
            }
        }
    }

    Ok(())
}

/// Reject a `K` the `gemm_4bit` shader cannot address correctly.
///
/// The shader derives `u32_per_row = k / NIBBLES_PER_WORD` and
/// `num_groups_per_row = k / QUANT_GROUP_SIZE` by truncating division, and walks `K` in
/// `TILE_K`-wide steps unrolled eight nibbles at a time. A `K` that is not a multiple of both
/// widths therefore addresses the wrong scale group and drops the tail of every row without any
/// diagnostic. [`gemm_cpu`] already rejects it; the GPU path must reject the same inputs rather
/// than return plausible-looking wrong numbers.
fn validate_gemm_k(k: usize) -> Result<()> {
    if !k.is_multiple_of(QUANT_GROUP_SIZE) {
        return Err(Error::InvalidShape(format!("{ERR_K_NOT_ALIGNED}: k={k}")));
    }
    if !k.is_multiple_of(NIBBLES_PER_WORD) {
        return Err(Error::InvalidShape(format!(
            "{ERR_K_NOT_NIBBLE_ALIGNED}: k={k}"
        )));
    }
    Ok(())
}

/// Reject a binding that is shorter than the dispatch will read or write.
fn validate_binding_len(tensor: &GpuTensor, expected: usize, what: &str) -> Result<()> {
    let actual = tensor.numel();
    if actual < expected {
        return Err(Error::InvalidShape(format!(
            "{what}: binding holds {actual} elements, dispatch needs {expected}"
        )));
    }
    Ok(())
}

/// Dispatch 2D tiled 4-bit GEMM on GPU.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if `k` is not a multiple of both [`QUANT_GROUP_SIZE`] and
/// [`NIBBLES_PER_WORD`], or if any binding is shorter than the dispatch reads, and
fn prepare_gemm_dispatch(
    tensors: &GemmTensors<'_>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(Dispatch, GemmParams)> {
    validate_gemm_k(k)?;
    let m_u32 = u32::try_from(m).map_err(|e| Error::Compute(format!("{ERR_M_OVERFLOW}: {e}")))?;
    let n_u32 = u32::try_from(n).map_err(|e| Error::Compute(format!("{ERR_N_OVERFLOW}: {e}")))?;
    let k_u32 = u32::try_from(k).map_err(|e| Error::Compute(format!("{ERR_K_OVERFLOW}: {e}")))?;

    validate_binding_len(tensors.a, m.saturating_mul(k), ERR_A_LEN_MISMATCH)?;
    validate_binding_len(
        tensors.w_q,
        n.saturating_mul(k.div_euclid(NIBBLES_PER_WORD)),
        ERR_WQ_LEN_MISMATCH,
    )?;
    let groups = n.saturating_mul(k.div_euclid(QUANT_GROUP_SIZE));
    validate_binding_len(tensors.scales, groups, ERR_SCALES_LEN_MISMATCH)?;
    validate_binding_len(tensors.biases, groups, ERR_BIASES_LEN_MISMATCH)?;
    validate_binding_len(tensors.out_c, m.saturating_mul(n), ERR_OUT_LEN_MISMATCH)?;
    if let Some(proj_bias) = tensors.proj_bias {
        validate_binding_len(proj_bias, n, ERR_PROJ_BIAS_LEN_MISMATCH)?;
    }
    let params = GemmParams {
        m: m_u32,
        n: n_u32,
        k: k_u32,
    };
    let grid = Dispatch::xy(n_u32.div_ceil(GEMM_TILE_N), m_u32.div_ceil(GEMM_TILE_M));
    Ok((grid, params))
}

/// Records `gemm_4bit` onto `stream` without creating a temporary command buffer or stalling (`L180.C`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on dimension/buffer mismatch or [`Error::Compute`] if recording fails.
pub fn record_gemm_gpu(
    stream: &mut gpu_compute::CommandStream,
    kernel: &dyn ComputeKernel,
    tensors: &GemmTensors<'_>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let (grid, params) = prepare_gemm_dispatch(tensors, m, n, k)?;
    if m == 0 || n == 0 {
        return Ok(());
    }
    if let Some(proj_bias) = tensors.proj_bias {
        stream.dispatch_pushed(
            kernel,
            grid,
            &[
                tensors.a,
                tensors.w_q,
                tensors.scales,
                tensors.biases,
                tensors.out_c,
                proj_bias,
            ],
            &params,
        )
    } else {
        stream.dispatch_pushed(
            kernel,
            grid,
            &[
                tensors.a,
                tensors.w_q,
                tensors.scales,
                tensors.biases,
                tensors.out_c,
            ],
            &params,
        )
    }
    .map_err(|e| crate::kernels::device_error(&e))
}

/// Dispatches `gemm_4bit_kernel` synchronously on the tensor's device.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on dimension mismatch or [`Error::Compute`] if dispatch fails.
pub fn gemm_gpu(
    kernel: &dyn ComputeKernel,
    tensors: &GemmTensors<'_>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let (grid, params) = prepare_gemm_dispatch(tensors, m, n, k)?;

    if let Some(proj_bias) = tensors.proj_bias {
        crate::kernels::dispatch_kernel_sync(
            tensors.a.device().as_ref(),
            kernel,
            grid,
            &[
                tensors.a,
                tensors.w_q,
                tensors.scales,
                tensors.biases,
                tensors.out_c,
                proj_bias,
            ],
            &params,
        )
    } else {
        crate::kernels::dispatch_kernel_sync(
            tensors.a.device().as_ref(),
            kernel,
            grid,
            &[
                tensors.a,
                tensors.w_q,
                tensors.scales,
                tensors.biases,
                tensors.out_c,
            ],
            &params,
        )
    }
}
