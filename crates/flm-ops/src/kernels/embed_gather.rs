//! Batched token embedding gather and 4-bit affine dequantization (`embed_gather_4bit`).
//!
//! Evaluates token embeddings for prefill batches on GPU in a single dispatch,
//! replacing per-row sequential host dequantization and staging writes.

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use flm_quant::dequant::{dequant_affine_row as quant_dequant_row, dequant_row_bf16};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

use crate::{kernels::qgemm::QUANT_GROUP_SIZE, tensor::GpuTensor};

/// Kernel identifier for batched 4-bit embedding gather (`embed_gather_4bit`).
pub const ID_EMBED_GATHER_4BIT: KernelId = KernelId::new("embed_gather_4bit");
/// Kernel identifier for batched 4-bit embedding gather reading `bf16x2` `packed_sb` (`embed_gather_4bit_packed`, `L180.A`).
pub const ID_EMBED_GATHER_4BIT_PACKED: KernelId = KernelId::new("embed_gather_4bit_packed");
const EMBED_GATHER_4BIT_ENTRY: &str = "embed_gather_4bit_kernel";

/// `@workgroup_size` of `embed_gather.wgsl` (`embed_gather_4bit_kernel`): 256 threads along the column dimension.
pub const EMBED_GATHER_WORKGROUP_SIZE: u32 = 256;

/// Number of 4-bit nibbles packed in one 32-bit unsigned integer.
const NIBBLES_PER_U32: usize = 8;

/// Error text returned when token index conversion to u32 overflows.
const ERR_NUM_TOKENS_OVERFLOW: &str = "num_tokens exceeds u32 capacity";
/// Error text returned when hidden dimension conversion to u32 overflows.
const ERR_HIDDEN_DIM_OVERFLOW: &str = "hidden_dim exceeds u32 capacity";
/// Error text returned when vocabulary size conversion to u32 overflows.
const ERR_VOCAB_SIZE_OVERFLOW: &str = "vocab_size exceeds u32 capacity";
/// Error text returned when packed weight buffer index is out of bounds.
const ERR_WQ_INDEX_OUT_OF_BOUNDS: &str = "w_q buffer index out of bounds";
/// Error text returned when scale buffer index is out of bounds.
const ERR_SCALES_INDEX_OUT_OF_BOUNDS: &str = "scales buffer index out of bounds";
/// Error text returned when bias buffer index is out of bounds.
const ERR_BIASES_INDEX_OUT_OF_BOUNDS: &str = "biases buffer index out of bounds";
/// Error text returned when output buffer capacity is insufficient.
const ERR_OUT_CAPACITY_TOO_SMALL: &str =
    "output buffer capacity is too small for gathered embedding rows";
/// Error text returned when a token id exceeds vocabulary table bounds.
const ERR_TOKEN_EXCEEDS_VOCAB: &str = "token id exceeds vocabulary table bounds";

/// Push constant parameters for batched 4-bit embedding gather (`embed_gather_4bit`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct EmbedGatherParams {
    /// Number of tokens to gather.
    pub num_tokens: u32,
    /// Hidden dimension size.
    pub hidden_dim: u32,
    /// Non-zero if target output row is read from `positions` buffer.
    pub has_positions: u32,
    /// Model vocabulary size (for bounds validation; 0 skips bounds check).
    pub vocab_size: u32,
}

/// Inputs for batched 4-bit embedding gather CPU reference with f32 scales/biases.
#[derive(Debug)]
pub struct EmbedGatherCpuInputs<'a> {
    /// Token IDs to gather.
    pub tokens: &'a [u32],
    /// Optional target row indices for each token.
    pub positions: Option<&'a [u32]>,
    /// Packed 4-bit weights `W_q`.
    pub w_q: &'a [u32],
    /// Scales.
    pub scales: &'a [f32],
    /// Biases.
    pub biases: &'a [f32],
    /// Hidden dimension size.
    pub hidden_dim: usize,
    /// Vocabulary size (rows in embedding table).
    pub vocab_size: usize,
    /// Output residual buffer.
    pub out: &'a mut [f32],
}

/// Inputs for batched 4-bit embedding gather with raw bf16 scales/biases.
#[derive(Debug)]
pub struct EmbedGatherBf16CpuInputs<'a> {
    /// Token IDs to gather.
    pub tokens: &'a [u32],
    /// Optional target row indices for each token.
    pub positions: Option<&'a [u32]>,
    /// Packed 4-bit weights `W_q`.
    pub w_q: &'a [u32],
    /// Raw bf16 scale bits.
    pub scales_bf16: &'a [u16],
    /// Raw bf16 bias bits.
    pub biases_bf16: &'a [u16],
    /// Hidden dimension size.
    pub hidden_dim: usize,
    /// Vocabulary size (rows in embedding table).
    pub vocab_size: usize,
    /// Output residual buffer.
    pub out: &'a mut [f32],
}

fn embed_gather_4bit_generic<S: Copy, F>(
    tokens: &[u32],
    positions: Option<&[u32]>,
    (w_q, scales, biases): (&[u32], &[S], &[S]),
    (hidden_dim, vocab_size): (usize, usize),
    out: &mut [f32],
    dequant_fn: F,
) -> Result<()>
where
    F: Fn(&[u32], &[S], &[S], usize, usize, &mut [f32]),
{
    let num_tokens = tokens.len();
    if num_tokens == 0 || hidden_dim == 0 {
        return Ok(());
    }

    let words_per_row = hidden_dim.div_ceil(NIBBLES_PER_U32);
    let groups_per_row = hidden_dim.div_ceil(QUANT_GROUP_SIZE);

    for (i, &token_u32) in tokens.iter().enumerate() {
        let token_id = token_u32 as usize;
        if vocab_size > 0 && token_id >= vocab_size {
            return Err(Error::Tensor(format!(
                "{ERR_TOKEN_EXCEEDS_VOCAB}: token={token_id} vocab_size={vocab_size}"
            )));
        }

        let out_row = match positions {
            Some(pos_slice) => {
                let pos_val = pos_slice.get(i).copied().ok_or_else(|| {
                    Error::InvalidShape(format!(
                        "positions slice length {} shorter than tokens length {num_tokens}",
                        pos_slice.len()
                    ))
                })?;
                pos_val as usize
            }
            None => i,
        };

        let out_start = out_row.saturating_mul(hidden_dim);
        let out_end = out_start.saturating_add(hidden_dim);
        let out_slice = out
            .get_mut(out_start..out_end)
            .ok_or_else(|| Error::InvalidShape(ERR_OUT_CAPACITY_TOO_SMALL.to_owned()))?;

        let w_start = token_id.saturating_mul(words_per_row);
        let w_end = w_start.saturating_add(words_per_row);
        let w_row = w_q
            .get(w_start..w_end)
            .ok_or_else(|| Error::InvalidShape(ERR_WQ_INDEX_OUT_OF_BOUNDS.to_owned()))?;

        let s_start = token_id.saturating_mul(groups_per_row);
        let s_end = s_start.saturating_add(groups_per_row);
        let s_row = scales
            .get(s_start..s_end)
            .ok_or_else(|| Error::InvalidShape(ERR_SCALES_INDEX_OUT_OF_BOUNDS.to_owned()))?;

        let b_start = token_id.saturating_mul(groups_per_row);
        let b_end = b_start.saturating_add(groups_per_row);
        let b_row = biases
            .get(b_start..b_end)
            .ok_or_else(|| Error::InvalidShape(ERR_BIASES_INDEX_OUT_OF_BOUNDS.to_owned()))?;

        dequant_fn(w_row, s_row, b_row, hidden_dim, QUANT_GROUP_SIZE, out_slice);
    }

    Ok(())
}

/// Batched CPU reference for 4-bit affine embedding gather and dequantization (f32 scales).
///
/// # Errors
/// Returns [`Error::Tensor`] if any token index exceeds `vocab_size` or output capacity is too small.
/// Returns [`Error::InvalidShape`] if weight/scale/bias dimensions do not match `hidden_dim`.
pub fn embed_gather_4bit_cpu(inputs: &mut EmbedGatherCpuInputs<'_>) -> Result<()> {
    embed_gather_4bit_generic(
        inputs.tokens,
        inputs.positions,
        (inputs.w_q, inputs.scales, inputs.biases),
        (inputs.hidden_dim, inputs.vocab_size),
        inputs.out,
        quant_dequant_row,
    )
}

/// Batched CPU reference for 4-bit affine embedding gather and dequantization (raw bf16 scales).
///
/// # Errors
/// Returns [`Error::Tensor`] if any token index exceeds `vocab_size` or output capacity is too small.
/// Returns [`Error::InvalidShape`] if weight/scale/bias dimensions do not match `hidden_dim`.
pub fn embed_gather_4bit_bf16_cpu(inputs: &mut EmbedGatherBf16CpuInputs<'_>) -> Result<()> {
    embed_gather_4bit_generic(
        inputs.tokens,
        inputs.positions,
        (inputs.w_q, inputs.scales_bf16, inputs.biases_bf16),
        (inputs.hidden_dim, inputs.vocab_size),
        inputs.out,
        dequant_row_bf16,
    )
}

/// GPU tensor and dimension arguments for [`embed_gather_4bit_gpu_with_inputs`].
#[derive(Debug, Clone, Copy)]
pub struct EmbedGatherGpuInputs<'a> {
    /// Input token IDs buffer (`[num_tokens]`).
    pub tokens: &'a GpuTensor,
    /// Optional explicit destination row indices (`[num_tokens]`).
    pub positions: Option<&'a GpuTensor>,
    /// Packed 4-bit quantized embedding table (`[vocab_size, hidden_dim / 8]`).
    pub w_q: &'a GpuTensor,
    /// Per-group scales buffer.
    pub scales: &'a GpuTensor,
    /// Per-group zero-point biases buffer.
    pub biases: &'a GpuTensor,
    /// Output hidden states buffer (`[num_tokens, hidden_dim]`).
    pub out_h: &'a GpuTensor,
    /// Number of tokens to gather.
    pub num_tokens: usize,
    /// Embedding hidden dimension.
    pub hidden_dim: usize,
    /// Vocabulary row count.
    pub vocab_size: usize,
}

/// Dispatch batched token embedding gather and dequantization on GPU using [`EmbedGatherGpuInputs`].
///
/// # Errors
/// Returns [`Error::Compute`] if dimension conversions overflow `u32` or kernel dispatch fails.
pub fn embed_gather_4bit_gpu_with_inputs(
    kernel: &dyn ComputeKernel,
    inputs: &EmbedGatherGpuInputs<'_>,
) -> Result<()> {
    let has_positions = match inputs.positions {
        Some(_) => 1_u32,
        None => 0_u32,
    };
    let pos_tensor = match inputs.positions {
        Some(pos) => pos,
        None => inputs.tokens,
    };

    let params = EmbedGatherParams {
        num_tokens: u32::try_from(inputs.num_tokens)
            .map_err(|err| Error::Compute(format!("{ERR_NUM_TOKENS_OVERFLOW}: {err}")))?,
        hidden_dim: u32::try_from(inputs.hidden_dim)
            .map_err(|err| Error::Compute(format!("{ERR_HIDDEN_DIM_OVERFLOW}: {err}")))?,
        has_positions,
        vocab_size: u32::try_from(inputs.vocab_size)
            .map_err(|err| Error::Compute(format!("{ERR_VOCAB_SIZE_OVERFLOW}: {err}")))?,
    };

    let grid_x = params.hidden_dim.div_ceil(EMBED_GATHER_WORKGROUP_SIZE);
    let grid_y = params.num_tokens;
    let grid = Dispatch::xy(grid_x, grid_y);

    crate::kernels::dispatch_kernel_sync(
        inputs.tokens.device().as_ref(),
        kernel,
        grid,
        &[
            inputs.tokens,
            pos_tensor,
            inputs.w_q,
            inputs.scales,
            inputs.biases,
            inputs.out_h,
        ],
        &params,
    )
}

/// Dispatch batched token embedding gather and dequantization on GPU.
///
/// # Errors
/// Returns [`Error::Compute`] if dimension conversions overflow `u32` or kernel dispatch fails.
pub fn embed_gather_4bit_gpu(
    kernel: &dyn ComputeKernel,
    tokens: &GpuTensor,
    positions: Option<&GpuTensor>,
    weights: (&GpuTensor, &GpuTensor, &GpuTensor),
    out_h: &GpuTensor,
    dims: (usize, usize, usize),
) -> Result<()> {
    let (w_q, scales, biases) = weights;
    let (num_tokens, hidden_dim, vocab_size) = dims;
    embed_gather_4bit_gpu_with_inputs(
        kernel,
        &EmbedGatherGpuInputs {
            tokens,
            positions,
            w_q,
            scales,
            biases,
            out_h,
            num_tokens,
            hidden_dim,
            vocab_size,
        },
    )
}

/// GPU embedding gather kernel for autonomous multi-step decode chaining (`L89.C.1`).
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuEmbeddingGatherKernel;

impl GpuEmbeddingGatherKernel {
    /// Dispatches embedding gather for an autonomous decode step at `pos_offset`.
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if dimension conversions overflow `u32` or kernel dispatch fails.
    pub fn dispatch_step(
        kernel: &dyn ComputeKernel,
        token_buf: &GpuTensor,
        pos_offset: u32,
        weights: (&GpuTensor, &GpuTensor, &GpuTensor),
        out_h: &GpuTensor,
        dims: (usize, usize, usize),
    ) -> Result<()> {
        let (w_q, scales, biases) = weights;
        let (num_tokens, hidden_dim, vocab_size) = dims;
        let params = EmbedGatherParams {
            num_tokens: u32::try_from(num_tokens)
                .map_err(|err| Error::Compute(format!("{ERR_NUM_TOKENS_OVERFLOW}: {err}")))?,
            hidden_dim: u32::try_from(hidden_dim)
                .map_err(|err| Error::Compute(format!("{ERR_HIDDEN_DIM_OVERFLOW}: {err}")))?,
            has_positions: u32::from(pos_offset > 0),
            vocab_size: u32::try_from(vocab_size)
                .map_err(|err| Error::Compute(format!("{ERR_VOCAB_SIZE_OVERFLOW}: {err}")))?,
        };
        let grid_x = params.hidden_dim.div_ceil(EMBED_GATHER_WORKGROUP_SIZE);
        let grid = Dispatch::xy(grid_x, params.num_tokens);

        crate::kernels::dispatch_kernel_sync(
            token_buf.device().as_ref(),
            kernel,
            grid,
            &[token_buf, token_buf, w_q, scales, biases, out_h],
            &params,
        )
    }
}

struct CachedEmbedGatherPacked {
    device: std::sync::Weak<dyn gpu_compute::ComputeDevice>,
    dtype: flm_common::DType,
    kernel: std::sync::Arc<dyn ComputeKernel>,
}

/// Compile (or fetch from the per-device cache) the `embed_gather_4bit` kernel specialized with
/// `PACKED_SB = true` (`[tokens, positions, w_q, packed_sb, out_h]`, `L180.A`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] if `dtype` is not `F32`/`F16`, or [`Error::Compute`] if compilation fails.
pub fn get_or_compile_embed_gather_4bit_packed_kernel(
    device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
    dtype: flm_common::DType,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<Vec<CachedEmbedGatherPacked>>> =
        std::sync::OnceLock::new();
    let scalar = match dtype {
        flm_common::DType::F32 => crate::shader::Scalar::F32,
        flm_common::DType::F16 => crate::shader::Scalar::F16,
        other => {
            return Err(Error::InvalidDType(format!(
                "embed_gather_4bit_packed supports f32/f16 outputs, got {other}"
            )));
        }
    };
    let mut guard = CACHE
        .get_or_init(|| std::sync::Mutex::new(Vec::new()))
        .lock()
        .map_err(|e| Error::Compute(format!("embed_gather_4bit_packed cache lock: {e}")))?;
    guard.retain(|entry| entry.device.strong_count() > 0);
    let key = std::sync::Arc::downgrade(device);
    if let Some(existing) = guard
        .iter()
        .find(|entry| std::sync::Weak::ptr_eq(&entry.device, &key) && entry.dtype == dtype)
    {
        return Ok(std::sync::Arc::clone(&existing.kernel));
    }
    let group_u32 = u32::try_from(QUANT_GROUP_SIZE)
        .map_err(|e| Error::Compute(format!("QUANT_GROUP_SIZE overflow: {e}")))?;
    let nibbles_u32 = u32::try_from(NIBBLES_PER_U32)
        .map_err(|e| Error::Compute(format!("NIBBLES_PER_U32 overflow: {e}")))?;
    let tmpl = crate::shader::embed_gather::Params::builder()
        .scalar(scalar)
        .workgroup_size(EMBED_GATHER_WORKGROUP_SIZE)
        .nibbles_per_word(nibbles_u32)
        .quant_group_size(group_u32)
        .packed_sb(true)
        .build()
        .template();
    let spec = crate::embedded_spirv::resolve_kernel_spec(
        device.as_ref(),
        ID_EMBED_GATHER_4BIT,
        EMBED_GATHER_4BIT_ENTRY,
        Some(&tmpl),
        None,
    );
    let compiled = device
        .compile(&spec)
        .map_err(|e| Error::Compute(format!("compile embed_gather_4bit_packed: {e}")))?;
    guard.push(CachedEmbedGatherPacked {
        device: key,
        dtype,
        kernel: std::sync::Arc::clone(&compiled),
    });
    drop(guard);
    Ok(compiled)
}

/// Dispatch batched token embedding gather reading `bf16x2` `packed_sb` on GPU (`L180.A`).
///
/// # Errors
/// Returns [`Error::Compute`] if dimension conversions overflow `u32` or kernel dispatch fails.
pub fn embed_gather_4bit_packed_gpu(
    kernel: &dyn ComputeKernel,
    tokens: &GpuTensor,
    positions: Option<&GpuTensor>,
    weights: (&GpuTensor, &GpuTensor),
    out_h: &GpuTensor,
    dims: (usize, usize, usize),
) -> Result<()> {
    let (w_q, packed_sb) = weights;
    let (num_tokens, hidden_dim, vocab_size) = dims;
    let has_positions = u32::from(positions.is_some());
    let pos_tensor = positions.unwrap_or(tokens);
    let params = EmbedGatherParams {
        num_tokens: u32::try_from(num_tokens)
            .map_err(|err| Error::Compute(format!("{ERR_NUM_TOKENS_OVERFLOW}: {err}")))?,
        hidden_dim: u32::try_from(hidden_dim)
            .map_err(|err| Error::Compute(format!("{ERR_HIDDEN_DIM_OVERFLOW}: {err}")))?,
        has_positions,
        vocab_size: u32::try_from(vocab_size)
            .map_err(|err| Error::Compute(format!("{ERR_VOCAB_SIZE_OVERFLOW}: {err}")))?,
    };
    let grid_x = params.hidden_dim.div_ceil(EMBED_GATHER_WORKGROUP_SIZE);
    crate::kernels::dispatch_kernel_sync(
        tokens.device().as_ref(),
        kernel,
        Dispatch::xy(grid_x, params.num_tokens),
        &[tokens, pos_tensor, w_q, packed_sb, out_h],
        &params,
    )
}
