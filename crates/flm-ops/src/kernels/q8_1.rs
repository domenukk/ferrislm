//! GPU `BlockQ8_1` activation quantization (`quantize_q8_1`) and `dot4I8Packed` quantized GEMV/GEMM (`L110.A.2`).
//!
//! Eliminates redundant activation quantization across shared projections (`q_proj`/`k_proj`/`v_proj`
//! and `gate_proj`/`up_proj`) by quantizing the activation vector `x` into packed `BlockQ8_1` records
//! (`8 * u32` of `i8x4` + `f32 d` + `f32 sum` = `10 * u32` words per 32 elements) in [`DecodeScratch`]
//! or [`PrefillScratch`] **once** per projection group (`< 3 µs` dispatch: 1 workgroup of 64 threads
//! per 2048 elements).

use std::sync::Arc;

use bytemuck::{Pod, Zeroable, bytes_of};
use flm_common::{Error, Result};
use flm_quant::{BlockQ8_1, QuantizedMatrix, quantize_vec_q8_1};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, ComputeKernel, Dispatch, KernelId, KernelSpec,
    ShaderType, TypedBuffer,
};

use crate::shader;

/// Kernel identifier for the `quantize_q8_1` compute kernel (`L110.A.2`).
pub const ID_QUANTIZE_Q8_1: KernelId = KernelId::new("quantize_q8_1");

/// Kernel identifier for the `qmv` (`USE_Q8_1_ACTIVATION = true`) compute kernel (`L110.A.2`).
pub const ID_QGEMV_Q8_1: KernelId = KernelId::new("qgemv_q8_1");

/// Kernel identifier for the `gather_qmm_small_m` (`USE_Q8_1_ACTIVATION = true`) compute kernel (`L110.A.2`).
pub const ID_GATHER_QMM_Q8_1: KernelId = KernelId::new("gather_qmm_q8_1");

/// Entry point name for `quantize_q8_1.tmpl.wgsl`.
pub const QUANTIZE_Q8_1_ENTRY: &str = "quantize_q8_1_kernel";

/// Entry point name for `qmv.tmpl.wgsl`.
pub const QGEMV_Q8_1_ENTRY: &str = "qmv_4bit_kernel";

/// Entry point name for `gather_qmm_small_m.tmpl.wgsl`.
pub const GATHER_QMM_Q8_1_ENTRY: &str = "gather_qmm_small_m_4bit_kernel";

/// Workgroup size (`64` threads = 1 workgroup per `2048` activation elements) for `quantize_q8_1`.
pub const QUANTIZE_Q8_1_WORKGROUP_SIZE: u32 = 64;

/// Number of elements per `BlockQ8_1` block (`32`).
pub const Q8_1_BLOCK_ELEMS: usize = 32;

/// Number of `u32` words per GPU `BlockQ8_1` record (`8` words of `i8x4` + `d: f32` + `sum: f32`).
pub const Q8_1_WORDS_PER_BLOCK: usize = 10;

/// Maximum small-batch token count (`M <= 16`) supported by `gather_qmm_small_m` (`L110.A.2`).
pub const GATHER_QMM_Q8_1_MAX_M: u32 = 16;

/// Push constants for `quantize_q8_1.tmpl.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Zeroable, Pod, ShaderType)]
pub struct QuantizeQ8_1Params {
    /// Total number of `f32` elements to quantize.
    pub num_elements: u32,
    /// Number of 32-element `BlockQ8_1` blocks (`num_elements.div_ceil(32)`).
    pub num_blocks: u32,
}

/// Push constants for `qmv.tmpl.wgsl` (`USE_Q8_1_ACTIVATION = true`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Zeroable, Pod, ShaderType)]
pub struct QgemvQ8_1Params {
    /// Number of output rows (`N`).
    pub out_features: u32,
    /// Number of input columns (`K`).
    pub in_features: u32,
}

/// Push constants for `gather_qmm_small_m.tmpl.wgsl` (`USE_Q8_1_ACTIVATION = true`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Zeroable, Pod, ShaderType)]
pub struct GatherQmmQ8_1Params {
    /// Batch token count (`M in 1..=16`).
    pub m_tokens: u32,
    /// Output rows per expert (`N`).
    pub out_features: u32,
    /// Input columns (`K`).
    pub in_features: u32,
    /// Number of unique active experts in this batch.
    pub num_unique_experts: u32,
    /// Overflow slot index guard.
    pub overflow_slot_idx: u32,
}

/// Paired compute kernel handles (`quantize_q8_1` + `qgemv_q8_1`) for [`DecodeScratch`] recording.
#[derive(Clone, Copy)]
pub struct QgemvQ8_1Kernels<'a> {
    /// Compiled `quantize_q8_1` kernel.
    pub quantize: &'a dyn ComputeKernel,
    /// Compiled `qgemv_q8_1` kernel.
    pub qgemv: &'a dyn ComputeKernel,
}

impl std::fmt::Debug for QgemvQ8_1Kernels<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QgemvQ8_1Kernels").finish_non_exhaustive()
    }
}

/// Device-resident quantized weight buffers for a single 4-bit linear projection.
#[derive(Debug)]
pub struct QgemvProjectionBuffers {
    /// Packed 4-bit weights (`[out_features, in_features / 8]`).
    pub w_q: TypedBuffer<u32>,
    /// Per-group scales (`[out_features, in_features / group_size]`).
    pub scales: TypedBuffer<f32>,
    /// Per-group biases (`[out_features, in_features / group_size]`).
    pub biases: TypedBuffer<f32>,
    /// Output buffer (`[out_features]`).
    pub out_y: TypedBuffer<f32>,
    /// Output `i32` block-accumulator buffer (`[out_features]`).
    pub out_i32: TypedBuffer<i32>,
    /// Output feature dimension (`N`).
    pub out_features: u32,
    /// Input feature dimension (`K`).
    pub in_features: u32,
}

/// Device-resident buffers for `gather_qmm_q8_1` (`USE_Q8_1_ACTIVATION = true`).
#[derive(Debug)]
pub struct GatherQmmProjectionBuffers {
    /// Unique expert slot indices (`[num_unique_experts]`).
    pub unique_expert_slots: TypedBuffer<u32>,
    /// Per-expert active token bitmask (`[num_unique_experts]`).
    pub token_expert_mask: TypedBuffer<u32>,
    /// Packed 4-bit weights (`[num_experts * out_features, in_features / 8]`).
    pub w_q: TypedBuffer<u32>,
    /// Per-group scales (`[num_experts * out_features, in_features / group_size]`).
    pub scales: TypedBuffer<f32>,
    /// Per-group biases (`[num_experts * out_features, in_features / group_size]`).
    pub biases: TypedBuffer<f32>,
    /// Output `f32` buffer (`[m_tokens, num_unique_experts, out_features]`).
    pub out_y: TypedBuffer<f32>,
    /// Output `i32` block-accumulator buffer (`[m_tokens, num_unique_experts, out_features]`).
    pub out_i32: TypedBuffer<i32>,
    /// Push constant parameters.
    pub params: GatherQmmQ8_1Params,
}

/// Persistent GPU scratch workspace for `M = 1` decode steps (`L110.A.2`).
///
/// Caches the `BlockQ8_1` quantized activation buffer across shared projections:
/// - `q_proj`, `k_proj`, and `v_proj` share `qkv_q8_buf` (1 `quantize_q8_1` dispatch for all 3).
/// - `gate_proj` and `up_proj` share `gate_up_q8_buf` (1 `quantize_q8_1` dispatch for both).
#[derive(Debug)]
pub struct DecodeScratch {
    /// Packed `BlockQ8_1` buffer shared across `q_proj`, `k_proj`, and `v_proj`.
    pub qkv_q8_buf: TypedBuffer<u32>,
    /// Packed `BlockQ8_1` buffer shared across `gate_proj` and `up_proj`.
    pub gate_up_q8_buf: TypedBuffer<u32>,
    /// Input feature count (`K`) for `qkv_q8_buf`.
    pub qkv_in_features: usize,
    /// Input feature count (`K`) for `gate_up_q8_buf`.
    pub gate_up_in_features: usize,
    qkv_quantized_step: Option<u64>,
    gate_up_quantized_step: Option<u64>,
}

impl DecodeScratch {
    /// Allocates persistent `BlockQ8_1` decode scratch buffers for `qkv_in_features` and `gate_up_in_features`.
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if device buffer allocation fails.
    pub fn allocate(
        device: &dyn ComputeDevice,
        qkv_in_features: usize,
        gate_up_in_features: usize,
    ) -> Result<Self> {
        let qkv_words = qkv_in_features.div_ceil(Q8_1_BLOCK_ELEMS) * Q8_1_WORDS_PER_BLOCK;
        let gate_up_words = gate_up_in_features.div_ceil(Q8_1_BLOCK_ELEMS) * Q8_1_WORDS_PER_BLOCK;
        let qkv_q8_buf = TypedBuffer::<u32>::storage(device, qkv_words.max(Q8_1_WORDS_PER_BLOCK))
            .map_err(|e| super::device_error(&e))?;
        let gate_up_q8_buf =
            TypedBuffer::<u32>::storage(device, gate_up_words.max(Q8_1_WORDS_PER_BLOCK))
                .map_err(|e| super::device_error(&e))?;
        Ok(Self {
            qkv_q8_buf,
            gate_up_q8_buf,
            qkv_in_features,
            gate_up_in_features,
            qkv_quantized_step: None,
            gate_up_quantized_step: None,
        })
    }

    /// Resets the step cache so the next QKV and Gate/Up groups quantize fresh activations.
    pub const fn begin_token_step(&mut self) {
        self.qkv_quantized_step = None;
        self.gate_up_quantized_step = None;
    }

    /// Records `quantize_q8_1` **once** for `x_norm` (if not already quantized for `step_id`),
    /// followed by `qgemv_q8_1` dispatches for `q_proj`, `k_proj`, and `v_proj` sharing `self.qkv_q8_buf`.
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if recording any dispatch or barrier fails.
    pub fn record_qkv_projections_q8_1(
        &mut self,
        stream: &mut CommandStream,
        step_id: u64,
        kernels: QgemvQ8_1Kernels<'_>,
        x_norm: &TypedBuffer<f32>,
        qkv: [&QgemvProjectionBuffers; 3],
    ) -> Result<()> {
        if self.qkv_quantized_step != Some(step_id) {
            record_quantize_q8_1(
                stream,
                kernels.quantize,
                x_norm,
                &self.qkv_q8_buf,
                self.qkv_in_features,
            )?;
            stream
                .barrier_compute()
                .map_err(|e| super::device_error(&e))?;
            self.qkv_quantized_step = Some(step_id);
        }

        for proj in qkv {
            record_qgemv_q8_1(stream, kernels.qgemv, &self.qkv_q8_buf, proj)?;
        }
        Ok(())
    }

    /// Records `quantize_q8_1` **once** for `ffn_norm` (if not already quantized for `step_id`),
    /// followed by `qgemv_q8_1` dispatches for `gate_proj` and `up_proj` sharing `self.gate_up_q8_buf`.
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if recording any dispatch or barrier fails.
    pub fn record_gate_up_projections_q8_1(
        &mut self,
        stream: &mut CommandStream,
        step_id: u64,
        kernels: QgemvQ8_1Kernels<'_>,
        ffn_norm: &TypedBuffer<f32>,
        gate_up: [&QgemvProjectionBuffers; 2],
    ) -> Result<()> {
        if self.gate_up_quantized_step != Some(step_id) {
            record_quantize_q8_1(
                stream,
                kernels.quantize,
                ffn_norm,
                &self.gate_up_q8_buf,
                self.gate_up_in_features,
            )?;
            stream
                .barrier_compute()
                .map_err(|e| super::device_error(&e))?;
            self.gate_up_quantized_step = Some(step_id);
        }

        for proj in gate_up {
            record_qgemv_q8_1(stream, kernels.qgemv, &self.gate_up_q8_buf, proj)?;
        }
        Ok(())
    }
}

/// Persistent GPU scratch workspace for `M >= 2` prefill / small-batch steps (`L110.A.2`).
#[derive(Debug)]
pub struct PrefillScratch {
    /// Packed `BlockQ8_1` buffer (`[M, K / 32 * 10]`) shared across `q_proj`, `k_proj`, and `v_proj`.
    pub qkv_q8_buf: TypedBuffer<u32>,
    /// Packed `BlockQ8_1` buffer (`[M, K / 32 * 10]`) shared across `gate_proj` and `up_proj`.
    pub gate_up_q8_buf: TypedBuffer<u32>,
    /// Maximum batch token count (`M`) supported by this workspace.
    pub max_tokens: usize,
    /// Input feature count (`K`) for `qkv_q8_buf`.
    pub qkv_in_features: usize,
    /// Input feature count (`K`) for `gate_up_q8_buf`.
    pub gate_up_in_features: usize,
}

impl PrefillScratch {
    /// Allocates persistent `BlockQ8_1` prefill scratch buffers for up to `max_tokens` tokens.
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if device buffer allocation fails.
    pub fn allocate(
        device: &dyn ComputeDevice,
        max_tokens: usize,
        qkv_in_features: usize,
        gate_up_in_features: usize,
    ) -> Result<Self> {
        let qkv_words =
            max_tokens.max(1) * qkv_in_features.div_ceil(Q8_1_BLOCK_ELEMS) * Q8_1_WORDS_PER_BLOCK;
        let gate_up_words = max_tokens.max(1)
            * gate_up_in_features.div_ceil(Q8_1_BLOCK_ELEMS)
            * Q8_1_WORDS_PER_BLOCK;
        let qkv_q8_buf = TypedBuffer::<u32>::storage(device, qkv_words.max(Q8_1_WORDS_PER_BLOCK))
            .map_err(|e| super::device_error(&e))?;
        let gate_up_q8_buf =
            TypedBuffer::<u32>::storage(device, gate_up_words.max(Q8_1_WORDS_PER_BLOCK))
                .map_err(|e| super::device_error(&e))?;
        Ok(Self {
            qkv_q8_buf,
            gate_up_q8_buf,
            max_tokens,
            qkv_in_features,
            gate_up_in_features,
        })
    }
}

/// Compiles the `quantize_q8_1` compute kernel (`1 workgroup of 64 threads per 2048 elements`).
///
/// # Errors
/// Returns [`Error::Compute`] if shader rendering or compilation fails.
pub fn compile_quantize_q8_1_kernel(device: &dyn ComputeDevice) -> Result<Arc<dyn ComputeKernel>> {
    let tpl = shader::quantize_q8_1::Params::builder()
        .workgroup_size(QUANTIZE_Q8_1_WORKGROUP_SIZE)
        .block_size(u32::try_from(Q8_1_BLOCK_ELEMS).unwrap_or(32))
        .build()
        .template();

    let spec = KernelSpec::new(ID_QUANTIZE_Q8_1, "")
        .with_entry_point(QUANTIZE_Q8_1_ENTRY)
        .with_template(&tpl);

    device.compile(&spec).map_err(|e| super::device_error(&e))
}

/// Compiles the `qmv` (`USE_Q8_1_ACTIVATION = true`) compute kernel (`L110.A.2`).
///
/// When `use_packed_dot4` is `None`, queries `device.caps().has_integer_dot_product()`.
///
/// # Errors
/// Returns [`Error::Compute`] if shader rendering or compilation fails.
pub fn compile_qgemv_q8_1_kernel(
    device: &dyn ComputeDevice,
    group_size: u32,
    use_packed_dot4: Option<bool>,
) -> Result<Arc<dyn ComputeKernel>> {
    let has_dot4 = use_packed_dot4.unwrap_or_else(|| device.caps().has_integer_dot_product());
    let words_per_group = group_size.div_euclid(8);
    let tpl = shader::qmv::Params::builder()
        .scalar(shader::Scalar::F32)
        .workgroup_size(QUANTIZE_Q8_1_WORKGROUP_SIZE)
        .nibbles_per_word(8)
        .quant_group_size(group_size)
        .words_per_group(words_per_group)
        .subgroup(false)
        .with_bias(false)
        .enable_lora_epilogue(false)
        .lora_rank(16)
        .use_q8_1_activation(true)
        .has_packed_dot4(has_dot4)
        .use_texel_buffer(false)
        .build()
        .template();

    let spec = KernelSpec::new(ID_QGEMV_Q8_1, "")
        .with_entry_point(QGEMV_Q8_1_ENTRY)
        .with_template(&tpl);

    device.compile(&spec).map_err(|e| super::device_error(&e))
}

/// Compiles the `gather_qmm_small_m` (`USE_Q8_1_ACTIVATION = true`) compute kernel (`L110.A.2`).
///
/// # Errors
/// Returns [`Error::Compute`] if shader rendering or compilation fails.
pub fn compile_gather_qmm_q8_1_kernel(
    device: &dyn ComputeDevice,
    group_size: u32,
    use_packed_dot4: Option<bool>,
) -> Result<Arc<dyn ComputeKernel>> {
    let has_dot4 = use_packed_dot4.unwrap_or_else(|| device.caps().has_integer_dot_product());
    let tpl = shader::gather_qmm_small_m::Params::builder()
        .scalar(shader::Scalar::F32)
        .workgroup_size(QUANTIZE_Q8_1_WORKGROUP_SIZE)
        .quant_group_size(group_size)
        .max_m(GATHER_QMM_Q8_1_MAX_M)
        .use_q8_1_activation(true)
        .has_packed_dot4(has_dot4)
        .with_slot_pool(false)
        .build()
        .template();

    let spec = KernelSpec::new(ID_GATHER_QMM_Q8_1, "")
        .with_entry_point(GATHER_QMM_Q8_1_ENTRY)
        .with_template(&tpl);

    device.compile(&spec).map_err(|e| super::device_error(&e))
}

/// Records a `quantize_q8_1` dispatch into `stream`.
///
/// Dispatches `1` workgroup of `64` threads per `2048` elements (`num_blocks.div_ceil(64)`).
///
/// # Errors
/// Returns [`Error::Compute`] if recording fails.
pub fn record_quantize_q8_1(
    stream: &mut CommandStream,
    quantize_kernel: &dyn ComputeKernel,
    in_x: &TypedBuffer<f32>,
    out_q8: &TypedBuffer<u32>,
    num_elements: usize,
) -> Result<()> {
    let num_blocks = match u32::try_from(num_elements.div_ceil(Q8_1_BLOCK_ELEMS)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let workgroups = num_blocks.div_ceil(QUANTIZE_Q8_1_WORKGROUP_SIZE).max(1);
    let params = QuantizeQ8_1Params {
        num_elements: match u32::try_from(num_elements).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        num_blocks,
    };
    let bindings: [&dyn Binding; 2] = [in_x, out_q8];
    stream
        .dispatch_with(
            quantize_kernel,
            Dispatch::linear(workgroups),
            &bindings,
            bytes_of(&params),
        )
        .map_err(|e| super::device_error(&e))
}

/// Records a `qgemv_q8_1` (`USE_Q8_1_ACTIVATION = true`) dispatch into `stream`.
///
/// # Errors
/// Returns [`Error::Compute`] if recording fails.
pub fn record_qgemv_q8_1(
    stream: &mut CommandStream,
    qgemv_kernel: &dyn ComputeKernel,
    in_q8: &TypedBuffer<u32>,
    proj: &QgemvProjectionBuffers,
) -> Result<()> {
    let params = QgemvQ8_1Params {
        out_features: proj.out_features,
        in_features: proj.in_features,
    };
    let bindings: [&dyn Binding; 6] = [
        in_q8,
        &proj.w_q,
        &proj.scales,
        &proj.biases,
        &proj.out_y,
        &proj.out_i32,
    ];
    stream
        .dispatch_with(
            qgemv_kernel,
            Dispatch::linear(proj.out_features),
            &bindings,
            bytes_of(&params),
        )
        .map_err(|e| super::device_error(&e))
}

/// Records a `gather_qmm_q8_1` (`USE_Q8_1_ACTIVATION = true`) dispatch into `stream`.
///
/// # Errors
/// Returns [`Error::Compute`] if recording fails.
pub fn record_gather_qmm_q8_1(
    stream: &mut CommandStream,
    gather_qmm_kernel: &dyn ComputeKernel,
    in_q8: &TypedBuffer<u32>,
    proj: &GatherQmmProjectionBuffers,
) -> Result<()> {
    let bindings: [&dyn Binding; 8] = [
        in_q8,
        &proj.unique_expert_slots,
        &proj.token_expert_mask,
        &proj.w_q,
        &proj.scales,
        &proj.biases,
        &proj.out_y,
        &proj.out_i32,
    ];
    let dispatch = Dispatch::xy(
        proj.params.out_features.max(1),
        proj.params.num_unique_experts.max(1),
    );
    stream
        .dispatch_with(
            gather_qmm_kernel,
            dispatch,
            &bindings,
            bytes_of(&proj.params),
        )
        .map_err(|e| super::device_error(&e))
}

/// Unpacks raw GPU `u32` `BlockQ8_1` words (`10 * u32` per block) into host [`BlockQ8_1`] structs.
#[must_use]
pub fn unpack_gpu_q8_1_words(raw_words: &[u32]) -> Vec<BlockQ8_1> {
    let num_blocks = raw_words.len().div_euclid(Q8_1_WORDS_PER_BLOCK);
    let mut blocks = Vec::with_capacity(num_blocks);
    for blk in raw_words.as_chunks::<Q8_1_WORDS_PER_BLOCK>().0 {
        let mut qs = [0i8; Q8_1_BLOCK_ELEMS];
        if let Some(word_slice) = blk.get(..8) {
            for (w, &word) in word_slice.iter().enumerate() {
                let bytes = word.to_le_bytes();
                for (k, &b) in bytes.iter().enumerate() {
                    if let Some(slot) = qs.get_mut(w * 4 + k) {
                        *slot = i8::from_ne_bytes([b]);
                    }
                }
            }
        }
        let d = blk.get(8).copied().map_or(0.0, f32::from_bits);
        let sum = blk.get(9).copied().map_or(0.0, f32::from_bits);
        blocks.push(BlockQ8_1 { d, sum, qs });
    }
    blocks
}

/// Evaluates `quantize_q8_1` on `device` and returns `(raw_u32_words, unpacked_blocks)`.
///
/// # Errors
/// Returns [`Error::Compute`] if GPU buffer allocation, compilation, dispatch, or readback fails.
pub fn run_quantize_q8_1_gpu(
    device: &Arc<dyn ComputeDevice>,
    x: &[f32],
) -> Result<(Vec<u32>, Vec<BlockQ8_1>)> {
    let quantize_kernel = compile_quantize_q8_1_kernel(device.as_ref())?;
    let num_blocks = x.len().div_ceil(Q8_1_BLOCK_ELEMS).max(1);
    let q8_words_len = num_blocks * Q8_1_WORDS_PER_BLOCK;

    let x_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), x)
        .map_err(|e| super::device_error(&e))?;
    let q8_buf = TypedBuffer::<u32>::storage(device.as_ref(), q8_words_len)
        .map_err(|e| super::device_error(&e))?;

    let mut stream =
        CommandStream::recording(Arc::clone(device)).map_err(|e| super::device_error(&e))?;
    record_quantize_q8_1(
        &mut stream,
        quantize_kernel.as_ref(),
        &x_buf,
        &q8_buf,
        x.len(),
    )?;
    stream
        .submit_and_wait()
        .map_err(|e| super::device_error(&e))?;

    let raw_words = q8_buf.read().map_err(|e| super::device_error(&e))?;
    let unpacked = unpack_gpu_q8_1_words(&raw_words);
    Ok((raw_words, unpacked))
}

/// Execution parameters for [`run_qgemv_q8_1_gpu`] and [`cpu_qgemv_q8_1_reference`].
#[derive(Clone, Copy, Debug)]
pub struct QgemvGpuArgs<'a> {
    /// Quantized 4-bit weights packed into `u32` words.
    pub w_q: &'a [u32],
    /// Per-group scale factors.
    pub scales: &'a [f32],
    /// Per-group bias terms.
    pub biases: &'a [f32],
    /// Activation input vector `x`.
    pub x: &'a [f32],
    /// Number of output features.
    pub out_features: usize,
    /// Number of input features.
    pub in_features: usize,
    /// Quantization group size.
    pub group_size: usize,
    /// Whether to enforce `dot4I8Packed` intrinsic.
    pub use_packed_dot4: bool,
}

/// Execution parameters for [`run_gather_qmm_q8_1_gpu`] and [`cpu_gather_qmm_q8_1_reference`].
#[derive(Clone, Copy, Debug)]
pub struct GatherQmmGpuArgs<'a> {
    /// Quantized 4-bit weights (`[num_experts * out_features, in_features / 8]`).
    pub w_q: &'a [u32],
    /// Per-group scale factors (`[num_experts * out_features, in_features / group_size]`).
    pub scales: &'a [f32],
    /// Per-group bias terms (`[num_experts * out_features, in_features / group_size]`).
    pub biases: &'a [f32],
    /// Batch activation matrix `x` (`[m_tokens, in_features]`).
    pub x: &'a [f32],
    /// Unique active expert slot indices (`[num_unique_experts]`).
    pub unique_expert_slots: &'a [u32],
    /// Bitmask of tokens routed to each unique expert (`[num_unique_experts]`).
    pub token_expert_mask: &'a [u32],
    /// Number of tokens in batch (`M`).
    pub m_tokens: usize,
    /// Output rows per expert (`N`).
    pub out_features: usize,
    /// Input columns (`K`).
    pub in_features: usize,
    /// Quantization group size (`32`, `64`, or `128`).
    pub group_size: usize,
    /// Whether to use hardware `dot4I8Packed`.
    pub use_packed_dot4: bool,
}

/// Evaluates `quantize_q8_1` + `qgemv_q8_1` on `device` and reads back `(blocks, out_y, out_i32)`.
///
/// # Errors
/// Returns [`Error::Compute`] if any GPU allocation, compilation, dispatch, or readback fails.
pub fn run_qgemv_q8_1_gpu(
    device: &Arc<dyn ComputeDevice>,
    args: &QgemvGpuArgs<'_>,
) -> Result<(Vec<BlockQ8_1>, Vec<f32>, Vec<i32>)> {
    let quantize_kernel = compile_quantize_q8_1_kernel(device.as_ref())?;
    let group_size_u32 = u32::try_from(args.group_size).unwrap_or(32);
    let qgemv_kernel =
        compile_qgemv_q8_1_kernel(device.as_ref(), group_size_u32, Some(args.use_packed_dot4))?;

    let num_blocks = args.in_features.div_ceil(Q8_1_BLOCK_ELEMS);
    let q8_words_len = num_blocks * Q8_1_WORDS_PER_BLOCK;

    let x_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), args.x)
        .map_err(|e| super::device_error(&e))?;
    let q8_buf = TypedBuffer::<u32>::storage(device.as_ref(), q8_words_len)
        .map_err(|e| super::device_error(&e))?;
    let out_features_u32 = match u32::try_from(args.out_features).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let in_features_u32 = match u32::try_from(args.in_features).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let proj = QgemvProjectionBuffers {
        w_q: TypedBuffer::<u32>::storage_from(device.as_ref(), args.w_q)
            .map_err(|e| super::device_error(&e))?,
        scales: TypedBuffer::<f32>::storage_from(device.as_ref(), args.scales)
            .map_err(|e| super::device_error(&e))?,
        biases: TypedBuffer::<f32>::storage_from(device.as_ref(), args.biases)
            .map_err(|e| super::device_error(&e))?,
        out_y: TypedBuffer::<f32>::storage(device.as_ref(), args.out_features)
            .map_err(|e| super::device_error(&e))?,
        out_i32: TypedBuffer::<i32>::storage(device.as_ref(), args.out_features)
            .map_err(|e| super::device_error(&e))?,
        out_features: out_features_u32,
        in_features: in_features_u32,
    };

    let mut stream =
        CommandStream::recording(Arc::clone(device)).map_err(|e| super::device_error(&e))?;
    record_quantize_q8_1(
        &mut stream,
        quantize_kernel.as_ref(),
        &x_buf,
        &q8_buf,
        args.in_features,
    )?;
    stream
        .barrier_compute()
        .map_err(|e| super::device_error(&e))?;
    record_qgemv_q8_1(&mut stream, qgemv_kernel.as_ref(), &q8_buf, &proj)?;
    stream
        .submit_and_wait()
        .map_err(|e| super::device_error(&e))?;

    let raw_q8 = q8_buf.read().map_err(|e| super::device_error(&e))?;
    let out_y = proj.out_y.read().map_err(|e| super::device_error(&e))?;
    let out_i32 = proj.out_i32.read().map_err(|e| super::device_error(&e))?;

    Ok((unpack_gpu_q8_1_words(&raw_q8), out_y, out_i32))
}

/// Evaluates `quantize_q8_1` (`1` dispatch for the `[M, K]` activation batch) followed by
/// `gather_qmm_q8_1` on `device`, returning `(quantize_dispatches, out_y, out_i32)`.
///
/// # Errors
/// Returns [`Error::Compute`] if any GPU allocation, compilation, dispatch, or readback fails.
pub fn run_gather_qmm_q8_1_gpu(
    device: &Arc<dyn ComputeDevice>,
    args: &GatherQmmGpuArgs<'_>,
) -> Result<(usize, Vec<f32>, Vec<i32>)> {
    let quantize_kernel = compile_quantize_q8_1_kernel(device.as_ref())?;
    let group_size_u32 = u32::try_from(args.group_size).unwrap_or(32);
    let gather_kernel = compile_gather_qmm_q8_1_kernel(
        device.as_ref(),
        group_size_u32,
        Some(args.use_packed_dot4),
    )?;

    let total_x_elems = args.m_tokens * args.in_features;
    let total_blocks = total_x_elems.div_ceil(Q8_1_BLOCK_ELEMS).max(1);
    let q8_words_len = total_blocks * Q8_1_WORDS_PER_BLOCK;
    let num_unique = args.unique_expert_slots.len();
    let total_out_elems = args.m_tokens * num_unique * args.out_features;

    let x_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), args.x)
        .map_err(|e| super::device_error(&e))?;
    let q8_buf = TypedBuffer::<u32>::storage(device.as_ref(), q8_words_len)
        .map_err(|e| super::device_error(&e))?;

    let proj = GatherQmmProjectionBuffers {
        unique_expert_slots: TypedBuffer::<u32>::storage_from(
            device.as_ref(),
            args.unique_expert_slots,
        )
        .map_err(|e| super::device_error(&e))?,
        token_expert_mask: TypedBuffer::<u32>::storage_from(
            device.as_ref(),
            args.token_expert_mask,
        )
        .map_err(|e| super::device_error(&e))?,
        w_q: TypedBuffer::<u32>::storage_from(device.as_ref(), args.w_q)
            .map_err(|e| super::device_error(&e))?,
        scales: TypedBuffer::<f32>::storage_from(device.as_ref(), args.scales)
            .map_err(|e| super::device_error(&e))?,
        biases: TypedBuffer::<f32>::storage_from(device.as_ref(), args.biases)
            .map_err(|e| super::device_error(&e))?,
        out_y: TypedBuffer::<f32>::storage_from(device.as_ref(), &vec![0.0f32; total_out_elems])
            .map_err(|e| super::device_error(&e))?,
        out_i32: TypedBuffer::<i32>::storage_from(device.as_ref(), &vec![0i32; total_out_elems])
            .map_err(|e| super::device_error(&e))?,
        params: GatherQmmQ8_1Params {
            m_tokens: match u32::try_from(args.m_tokens).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            },
            out_features: match u32::try_from(args.out_features).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            },
            in_features: match u32::try_from(args.in_features).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            },
            num_unique_experts: match u32::try_from(num_unique).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            },
            overflow_slot_idx: 0,
        },
    };

    let mut stream =
        CommandStream::recording(Arc::clone(device)).map_err(|e| super::device_error(&e))?;
    record_quantize_q8_1(
        &mut stream,
        quantize_kernel.as_ref(),
        &x_buf,
        &q8_buf,
        total_x_elems,
    )?;
    stream
        .barrier_compute()
        .map_err(|e| super::device_error(&e))?;
    record_gather_qmm_q8_1(&mut stream, gather_kernel.as_ref(), &q8_buf, &proj)?;
    let quantize_dispatches = stream.dispatch_count_for(ID_QUANTIZE_Q8_1.as_str());
    stream
        .submit_and_wait()
        .map_err(|e| super::device_error(&e))?;

    let out_y = proj.out_y.read().map_err(|e| super::device_error(&e))?;
    let out_i32 = proj.out_i32.read().map_err(|e| super::device_error(&e))?;
    Ok((quantize_dispatches, out_y, out_i32))
}

fn exact_i32_to_f32(val: i32) -> f32 {
    let hi = match i16::try_from(val.div_euclid(1024)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let lo = match i16::try_from(val.rem_euclid(1024)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    f32::from(hi) * 1024.0 + f32::from(lo)
}

/// Evaluates the CPU `L110.A.1` `BlockQ8_1` reference (`(blocks, out_y, out_i32)`) using
/// [`flm_quant::quantize_vec_q8_1`] and [`flm_simd::Int8DotIsa::group_dot_q4_q8_x4`].
///
/// # Errors
/// Returns [`Error::InvalidShape`] if matrix dimensions are inconsistent.
pub fn cpu_qgemv_q8_1_reference(
    args: &QgemvGpuArgs<'_>,
) -> Result<(Vec<BlockQ8_1>, Vec<f32>, Vec<i32>)> {
    let mat = QuantizedMatrix::from_dims(
        args.w_q,
        args.scales,
        args.biases,
        args.out_features,
        args.in_features,
        args.group_size,
    );
    mat.validate()?;
    let blocks = quantize_vec_q8_1(args.x);
    let isa = flm_simd::Int8DotIsa::detect();

    let words_per_row = args.in_features.div_ceil(8);
    let groups_per_row = args.in_features.div_ceil(args.group_size);
    let blocks_per_group = args.group_size.div_euclid(Q8_1_BLOCK_ELEMS).max(1);
    let mut out_y = vec![0.0f32; args.out_features];
    let mut out_i32 = vec![0i32; args.out_features];
    for row_idx in 0..args.out_features {
        let row_weights = args
            .w_q
            .get(row_idx * words_per_row..(row_idx + 1) * words_per_row)
            .ok_or_else(|| Error::InvalidShape("row_weights out of bounds".to_owned()))?;
        let row_scales = args
            .scales
            .get(row_idx * groups_per_row..(row_idx + 1) * groups_per_row)
            .ok_or_else(|| Error::InvalidShape("row_scales out of bounds".to_owned()))?;
        let row_biases = args
            .biases
            .get(row_idx * groups_per_row..(row_idx + 1) * groups_per_row)
            .ok_or_else(|| Error::InvalidShape("row_biases out of bounds".to_owned()))?;
        let mut dot_accumulator: i32 = 0;
        let mut row_output: f32 = 0.0;
        for (blk_idx, blk) in blocks.iter().enumerate() {
            let blk_weights = row_weights
                .get(blk_idx * 4..blk_idx * 4 + 4)
                .ok_or_else(|| Error::InvalidShape("blk_weights out of bounds".to_owned()))?;
            let dots =
                isa.group_dot_q4_q8_x4(&blk.qs, blk_weights, blk_weights, blk_weights, blk_weights);
            let dot = dots[0];
            dot_accumulator += dot;
            let grp = blk_idx.div_euclid(blocks_per_group);
            let scale_factor = row_scales.get(grp).copied().unwrap_or(0.0);
            let bias_offset = row_biases.get(grp).copied().unwrap_or(0.0);
            row_output += (scale_factor * blk.d) * exact_i32_to_f32(dot) + bias_offset * blk.sum;
        }
        if let Some(slot) = out_i32.get_mut(row_idx) {
            *slot = dot_accumulator;
        }
        if let Some(slot) = out_y.get_mut(row_idx) {
            *slot = row_output;
        }
    }

    Ok((blocks, out_y, out_i32))
}

/// Evaluates the CPU `L110.A.1` `gather_qmm` reference using [`flm_quant::quantize_vec_q8_1`]
/// and [`flm_simd::Int8DotIsa::group_dot_q4_q8_x4`], plus the exact `f32` dequantized GEMM reference.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if any row slice is out of bounds.
pub fn cpu_gather_qmm_q8_1_reference(
    args: &GatherQmmGpuArgs<'_>,
) -> Result<(Vec<f32>, Vec<i32>, Vec<f32>)> {
    let num_unique = args.unique_expert_slots.len();
    let total_out = args.m_tokens * num_unique * args.out_features;
    let mut cpu_q8_y = vec![0.0f32; total_out];
    let mut cpu_q8_i32 = vec![0i32; total_out];
    let mut cpu_f32_y = vec![0.0f32; total_out];

    let words_per_row = args.in_features.div_ceil(8);
    let groups_per_row = args.in_features.div_ceil(args.group_size);
    let blocks_per_group = args.group_size.div_euclid(Q8_1_BLOCK_ELEMS).max(1);
    let isa = flm_simd::Int8DotIsa::detect();
    let out_stride = num_unique * args.out_features;

    for m in 0..args.m_tokens {
        let x_token = args
            .x
            .get(m * args.in_features..(m + 1) * args.in_features)
            .ok_or_else(|| Error::InvalidShape("x_token out of bounds".to_owned()))?;
        let token_blocks = quantize_vec_q8_1(x_token);
        let m_shift = match u32::try_from(m).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };

        for (u_idx, (&slot_idx, &active_mask)) in args
            .unique_expert_slots
            .iter()
            .zip(args.token_expert_mask.iter())
            .enumerate()
        {
            if (active_mask & (1u32 << m_shift)) == 0 {
                continue;
            }
            let expert_base = (match usize::try_from(slot_idx).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * args.out_features;
            for out_row in 0..args.out_features {
                let weight_row = expert_base + out_row;
                let row_weights = args
                    .w_q
                    .get(weight_row * words_per_row..(weight_row + 1) * words_per_row)
                    .ok_or_else(|| Error::InvalidShape("row_weights out of bounds".to_owned()))?;
                let row_scales = args
                    .scales
                    .get(weight_row * groups_per_row..(weight_row + 1) * groups_per_row)
                    .ok_or_else(|| Error::InvalidShape("row_scales out of bounds".to_owned()))?;
                let row_biases = args
                    .biases
                    .get(weight_row * groups_per_row..(weight_row + 1) * groups_per_row)
                    .ok_or_else(|| Error::InvalidShape("row_biases out of bounds".to_owned()))?;

                let mut dot_acc: i32 = 0;
                let mut q8_acc: f32 = 0.0;
                let mut f32_acc: f32 = 0.0;

                for (blk_idx, blk) in token_blocks.iter().enumerate() {
                    let blk_weights =
                        row_weights
                            .get(blk_idx * 4..blk_idx * 4 + 4)
                            .ok_or_else(|| {
                                Error::InvalidShape("blk_weights out of bounds".to_owned())
                            })?;
                    let dots = isa.group_dot_q4_q8_x4(
                        &blk.qs,
                        blk_weights,
                        blk_weights,
                        blk_weights,
                        blk_weights,
                    );
                    let dot = dots[0];
                    dot_acc += dot;
                    let grp = blk_idx.div_euclid(blocks_per_group);
                    let scale_factor = row_scales.get(grp).copied().unwrap_or(0.0);
                    let bias_offset = row_biases.get(grp).copied().unwrap_or(0.0);
                    q8_acc +=
                        (scale_factor * blk.d) * exact_i32_to_f32(dot) + bias_offset * blk.sum;

                    for (sub_w, &packed_w) in blk_weights.iter().enumerate() {
                        let col_base = blk_idx * Q8_1_BLOCK_ELEMS + sub_w * 8;
                        for nib in 0..8usize {
                            let nib_shift = match u32::try_from(nib * 4).as_ref() {
                                Ok(&val) => val,
                                Err(_overflow) => 0,
                            };
                            let q_u8 = match u8::try_from((packed_w >> nib_shift) & 0x0F).as_ref() {
                                Ok(&val) => val,
                                Err(_overflow) => 0,
                            };
                            let w_dequant = f32::from(q_u8) * scale_factor + bias_offset;
                            let x_val = x_token.get(col_base + nib).copied().unwrap_or(0.0);
                            f32_acc += x_val * w_dequant;
                        }
                    }
                }

                let dst_idx = m * out_stride + u_idx * args.out_features + out_row;
                if let Some(slot) = cpu_q8_y.get_mut(dst_idx) {
                    *slot = q8_acc;
                }
                if let Some(slot) = cpu_q8_i32.get_mut(dst_idx) {
                    *slot = dot_acc;
                }
                if let Some(slot) = cpu_f32_y.get_mut(dst_idx) {
                    *slot = f32_acc;
                }
            }
        }
    }

    Ok((cpu_q8_y, cpu_q8_i32, cpu_f32_y))
}
