//! Kimi Delta Attention (KDA) recurrent and prefill chunked scan kernels.
//!
//! State is `[16, 128, 128]` f32 (`heads`, `d_v`, `d_k`).
//! Single-token gated delta recurrence and chunked prefill matching MLX `BailingKDA`.

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

/// Kernel identifier for KDA recurrent scan.
pub const ID_KDA_RECURRENT: KernelId = KernelId::new("kda_recurrent");
/// Kernel identifier for KDA prefill chunked scan.
pub const ID_KDA_CHUNK: KernelId = KernelId::new("kda_chunk");
/// Kernel identifier for KDA query/key L2 normalization.
pub const ID_KDA_NORM_QK: KernelId = KernelId::new("kda_norm_qk");
/// Kernel identifier for KDA safe gating.
pub const ID_KDA_GATING: KernelId = KernelId::new("kda_gating");
/// Kernel identifier for head output gating.
pub const ID_GATE_HEAD: KernelId = KernelId::new("gate_head");
/// Kernel identifier for the compressed-state KDA recurrence (`Bf16WithF32Accum` /
/// `Fp8E4m3Anchor`, `L103.G.1`).
pub const ID_KDA_COMPRESSED_STATE: KernelId = KernelId::new("kda_compressed_state");
/// Entry point of `kda_compressed_state.tmpl.wgsl`.
pub const KDA_COMPRESSED_STATE_ENTRY: &str = "kda_bf16_f32_accum_main";

use crate::tensor::GpuTensor;

/// Number of attention heads in KDA.
pub const KDA_NUM_HEADS: usize = 16;
/// Head dimension for keys, queries, and values in KDA.
pub const KDA_HEAD_DIM: usize = 128;

/// `@workgroup_size` of the KDA templates: one workgroup per head, one lane per `head_dim`.
pub const KDA_WORKGROUP_SIZE: u32 = 128;

/// Kernel identifier for the register-resident KDA prefill scan (`kda_chunk_rows_kernel`,
/// `L170.B.2`).
pub const ID_KDA_CHUNK_ROWS: KernelId = KernelId::new("kda_chunk_rows");
/// Entry point of the register-resident KDA prefill scan in `kda.tmpl.wgsl`.
const KDA_CHUNK_ROWS_ENTRY: &str = "kda_chunk_rows_kernel";
/// Lanes sharing one state row in `kda_chunk_rows_kernel` (`CHUNK_LANES`).
pub const KDA_CHUNK_ROWS_LANES: usize = 32;
/// Largest head dimension `kda_chunk_rows_kernel` keeps in registers
/// (`CHUNK_LANES * CHUNK_MAX_COLS`).
pub const KDA_CHUNK_ROWS_MAX_HEAD_DIM: usize = 256;
/// State rows each `kda_chunk_rows_kernel` workgroup owns (`CHUNK_ROWS`): dispatch
/// `(num_heads, head_dim / KDA_CHUNK_ROWS_PER_WORKGROUP)` workgroups.
pub const KDA_CHUNK_ROWS_PER_WORKGROUP: u32 = 4;

/// `true` when `kda_chunk_rows_kernel` covers heads of `head_dim` elements.
#[must_use]
pub const fn kda_chunk_rows_supports(head_dim: usize) -> bool {
    head_dim > 0
        && head_dim.is_multiple_of(KDA_CHUNK_ROWS_LANES)
        && head_dim <= KDA_CHUNK_ROWS_MAX_HEAD_DIM
}

/// Returns `true` when `caps` unlocks the subgroup-accelerated `kda_chunk_rows` scan (`L196.A`).
///
/// Safe on both fixed-width Vulkan drivers and variable-width `wgpu` adapters (`Wave32`/`Wave64`
/// and `SG16`/`SG32`): `kda_chunk_rows_kernel` branches on runtime `@builtin(subgroup_size)` and
/// isolates each 32-lane row via `kda_reduce_32_lanes` (`subgroupShuffleXor`) on `Wave64`.
#[must_use]
pub const fn device_supports_kda_chunk_rows_subgroup(caps: &gpu_compute::DeviceCaps) -> bool {
    const SUBGROUP_SIZE_16: u32 = 16;
    const SUBGROUP_SIZE_32: u32 = 32;
    const SUBGROUP_SIZE_64: u32 = 64;

    let eff_sg = caps.effective_subgroup_size();
    caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && (eff_sg == SUBGROUP_SIZE_16 || eff_sg == SUBGROUP_SIZE_32 || eff_sg == SUBGROUP_SIZE_64)
}

/// One compiled register-resident scan kernel, keyed by its device and activation dtype.
struct CachedKdaChunkRowsKernel {
    device: std::sync::Weak<dyn gpu_compute::ComputeDevice>,
    dtype: flm_common::DType,
    kernel: std::sync::Weak<dyn ComputeKernel>,
}

/// Compile (or fetch from the per-device cache) the register-resident KDA prefill scan
/// ([`ID_KDA_CHUNK_ROWS`]) for `dtype` activations.
///
/// It takes the [`ID_KDA_CHUNK`] bindings and [`KdaParams`], but keeps each head's state in
/// registers across the token loop and spreads the independent state rows over
/// `(num_heads, head_dim / KDA_CHUNK_ROWS_PER_WORKGROUP)` workgroups; heads must satisfy
/// [`kda_chunk_rows_supports`].
///
/// # Errors
/// Returns [`Error::InvalidDType`] for activations other than `f32`/`f16`, or [`Error::Compute`]
/// if the cache lock is poisoned or compilation fails.
pub fn get_or_compile_kda_chunk_rows_kernel(
    device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
    dtype: flm_common::DType,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<Vec<CachedKdaChunkRowsKernel>>> =
        std::sync::OnceLock::new();
    let scalar = match dtype {
        flm_common::DType::F32 => crate::shader::Scalar::F32,
        flm_common::DType::F16 => crate::shader::Scalar::F16,
        other => {
            return Err(Error::InvalidDType(format!(
                "kda_chunk_rows supports f32/f16 activations, got {other}"
            )));
        }
    };
    let mut entries = CACHE
        .get_or_init(|| std::sync::Mutex::new(Vec::new()))
        .lock()
        .map_err(|err| Error::Compute(format!("kda_chunk_rows cache lock: {err}")))?;
    entries.retain(|entry| entry.device.strong_count() > 0 && entry.kernel.strong_count() > 0);
    let key = std::sync::Arc::downgrade(device);
    if let Some(existing) = entries
        .iter()
        .find(|entry| std::sync::Weak::ptr_eq(&entry.device, &key) && entry.dtype == dtype)
        .and_then(|entry| entry.kernel.upgrade())
    {
        return Ok(existing);
    }
    let subgroup = device_supports_kda_chunk_rows_subgroup(device.caps());
    let tmpl = crate::shader::kda::Params::builder()
        .scalar(scalar)
        .workgroup_size(KDA_WORKGROUP_SIZE)
        .subgroup(subgroup)
        .build()
        .template();
    let spec = crate::embedded_spirv::resolve_kernel_spec(
        device.as_ref(),
        ID_KDA_CHUNK_ROWS,
        KDA_CHUNK_ROWS_ENTRY,
        Some(&tmpl),
        None,
    );
    let kernel = device
        .compile(&spec)
        .map_err(|e| Error::Compute(format!("compile kda_chunk_rows kernel: {e}")))?;
    entries.push(CachedKdaChunkRowsKernel {
        device: key,
        dtype,
        kernel: std::sync::Arc::downgrade(&kernel),
    });
    drop(entries);
    Ok(kernel)
}

/// Push constant parameters for KDA recurrent and prefill chunked kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct KdaParams {
    /// Number of attention heads (16).
    pub num_heads: u32,
    /// Head dimension (128).
    pub head_dim: u32,
    /// Number of tokens in sequence (1 for recurrent, T for chunked prefill).
    pub seq_len: u32,
}

/// Generic exact CPU reference for single-token KDA gated delta recurrence across arbitrary dimensions.
///
/// # Panics
/// Panics if slice dimensions do not match the expected `[num_heads, head_dim]` sizes.
pub fn kda_recurrent_cpu_generic(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: &[f32],
    beta: &[f32],
    state: &mut [f32],
    out: &mut [f32],
) {
    let num_heads = beta.len();
    let head_dim = match q.len().checked_div(num_heads).as_ref() {
        Some(&val) => val,
        None => 0,
    };
    let total = num_heads * head_dim;
    assert_eq!(q.len(), total);
    assert_eq!(k.len(), total);
    assert_eq!(v.len(), total);
    assert_eq!(decay.len(), total);
    assert_eq!(beta.len(), num_heads);
    assert_eq!(state.len(), total * head_dim);
    assert_eq!(out.len(), total);
    if head_dim == 0 {
        return;
    }

    let state_head_stride = head_dim * head_dim;
    for ((((((&b, q_head), k_head), v_head), decay_head), out_head), state_head) in beta
        .iter()
        .zip(q.chunks_exact(head_dim))
        .zip(k.chunks_exact(head_dim))
        .zip(v.chunks_exact(head_dim))
        .zip(decay.chunks_exact(head_dim))
        .zip(out.chunks_exact_mut(head_dim))
        .zip(state.chunks_exact_mut(state_head_stride))
    {
        for (out_slot, (state_row, &v_val)) in out_head
            .iter_mut()
            .zip(state_head.chunks_exact_mut(head_dim).zip(v_head.iter()))
        {
            let mut kv_mem = 0.0f32;
            for (st, (&dec, &k_val)) in state_row
                .iter_mut()
                .zip(decay_head.iter().zip(k_head.iter()))
            {
                *st *= dec;
                kv_mem += *st * k_val;
            }
            let delta = (v_val - kv_mem) * b;
            let mut out_acc = 0.0f32;
            for (st, (&k_val, &q_val)) in state_row.iter_mut().zip(k_head.iter().zip(q_head.iter()))
            {
                *st += delta * k_val;
                out_acc += *st * q_val;
            }
            *out_slot = out_acc;
        }
    }
}

/// Exact CPU reference for single-token KDA gated delta recurrence.
///
/// # Panics
/// Panics if slice dimensions do not match the expected sizes.
pub fn kda_recurrent_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: &[f32],
    beta: &[f32],
    state: &mut [f32],
    out: &mut [f32],
) {
    let num_heads = beta.len();
    let head_dim = match q.len().checked_div(num_heads).as_ref() {
        Some(&val) => val,
        None => 0,
    };
    if num_heads == KDA_NUM_HEADS && head_dim == KDA_HEAD_DIM {
        let total = KDA_NUM_HEADS * KDA_HEAD_DIM;
        assert_eq!(q.len(), total);
        assert_eq!(k.len(), total);
        assert_eq!(v.len(), total);
        assert_eq!(decay.len(), total);
        assert_eq!(beta.len(), KDA_NUM_HEADS);
        assert_eq!(state.len(), total * KDA_HEAD_DIM);
        assert_eq!(out.len(), total);
        for ((((((&b, q_head), k_head), v_head), decay_head), out_head), state_head) in beta
            .iter()
            .zip(q.as_chunks::<KDA_HEAD_DIM>().0)
            .zip(k.as_chunks::<KDA_HEAD_DIM>().0)
            .zip(v.as_chunks::<KDA_HEAD_DIM>().0)
            .zip(decay.as_chunks::<KDA_HEAD_DIM>().0)
            .zip(out.as_chunks_mut::<KDA_HEAD_DIM>().0)
            .zip(state.as_chunks_mut::<{ KDA_HEAD_DIM * KDA_HEAD_DIM }>().0)
        {
            for (out_slot, (state_row, &v_val)) in out_head.iter_mut().zip(
                state_head
                    .as_chunks_mut::<KDA_HEAD_DIM>()
                    .0
                    .iter_mut()
                    .zip(v_head.iter()),
            ) {
                let mut kv_mem = 0.0f32;
                for (st, (&dec, &k_val)) in state_row
                    .iter_mut()
                    .zip(decay_head.iter().zip(k_head.iter()))
                {
                    *st *= dec;
                    kv_mem += *st * k_val;
                }
                let delta = (v_val - kv_mem) * b;
                let mut out_acc = 0.0f32;
                for (st, (&k_val, &q_val)) in
                    state_row.iter_mut().zip(k_head.iter().zip(q_head.iter()))
                {
                    *st += delta * k_val;
                    out_acc += *st * q_val;
                }
                *out_slot = out_acc;
            }
        }
    } else {
        kda_recurrent_cpu_generic(q, k, v, decay, beta, state, out);
    }
}

/// KDA input slices for chunked CPU evaluation.
#[derive(Debug)]
pub struct KdaChunkInputs<'a> {
    /// Query slice `[seq_len, 16, 128]`.
    pub q: &'a [f32],
    /// Key slice `[seq_len, 16, 128]`.
    pub k: &'a [f32],
    /// Value slice `[seq_len, 16, 128]`.
    pub v: &'a [f32],
    /// Decay slice `[seq_len, 16, 128]`.
    pub decay: &'a [f32],
    /// Beta gate slice `[seq_len, 16]`.
    pub beta: &'a [f32],
    /// State matrix slice `[16, 128, 128]`.
    pub state: &'a mut [f32],
    /// Sequence length in tokens.
    pub seq_len: usize,
    /// Output slice `[seq_len, 16, 128]`.
    pub out: &'a mut [f32],
}

/// Exact CPU reference for KDA prefill chunked scan over T tokens.
///
/// # Panics
/// Panics if input slice dimensions do not match the expected sizes.
pub fn kda_chunk_cpu(inputs: &mut KdaChunkInputs<'_>) {
    let seq_len = inputs.seq_len.max(1);
    let num_heads = inputs.beta.len().div_euclid(seq_len);
    let head_stride = inputs.q.len().div_euclid(seq_len);
    let head_dim = match head_stride.checked_div(num_heads).as_ref() {
        Some(&val) => val,
        None => 0,
    };

    if num_heads == KDA_NUM_HEADS && head_dim == KDA_HEAD_DIM {
        let expected_stride = KDA_NUM_HEADS * KDA_HEAD_DIM;
        assert_eq!(inputs.q.len(), inputs.seq_len * expected_stride);
        assert_eq!(inputs.k.len(), inputs.seq_len * expected_stride);
        assert_eq!(inputs.v.len(), inputs.seq_len * expected_stride);
        assert_eq!(inputs.decay.len(), inputs.seq_len * expected_stride);
        assert_eq!(inputs.beta.len(), inputs.seq_len * KDA_NUM_HEADS);
        assert_eq!(
            inputs.state.len(),
            KDA_NUM_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM
        );
        assert_eq!(inputs.out.len(), inputs.seq_len * expected_stride);
        for (((((q_t, k_t), v_t), decay_t), beta_t), out_t) in inputs
            .q
            .chunks_exact(expected_stride)
            .zip(inputs.k.chunks_exact(expected_stride))
            .zip(inputs.v.chunks_exact(expected_stride))
            .zip(inputs.decay.chunks_exact(expected_stride))
            .zip(inputs.beta.as_chunks::<KDA_NUM_HEADS>().0)
            .zip(inputs.out.chunks_exact_mut(expected_stride))
        {
            kda_recurrent_cpu(q_t, k_t, v_t, decay_t, beta_t, inputs.state, out_t);
        }
    } else {
        assert_eq!(inputs.q.len(), inputs.seq_len * head_stride);
        assert_eq!(inputs.k.len(), inputs.seq_len * head_stride);
        assert_eq!(inputs.v.len(), inputs.seq_len * head_stride);
        assert_eq!(inputs.decay.len(), inputs.seq_len * head_stride);
        assert_eq!(inputs.beta.len(), inputs.seq_len * num_heads);
        assert_eq!(inputs.state.len(), num_heads * head_dim * head_dim);
        assert_eq!(inputs.out.len(), inputs.seq_len * head_stride);
        for (((((q_t, k_t), v_t), decay_t), beta_t), out_t) in inputs
            .q
            .chunks_exact(head_stride)
            .zip(inputs.k.chunks_exact(head_stride))
            .zip(inputs.v.chunks_exact(head_stride))
            .zip(inputs.decay.chunks_exact(head_stride))
            .zip(inputs.beta.chunks_exact(num_heads))
            .zip(inputs.out.chunks_exact_mut(head_stride))
        {
            kda_recurrent_cpu_generic(q_t, k_t, v_t, decay_t, beta_t, inputs.state, out_t);
        }
    }
}

/// KDA input and output tensors for GPU dispatch.
#[derive(Debug)]
pub struct KdaTensors<'a> {
    /// Query tensor.
    pub q: &'a GpuTensor,
    /// Key tensor.
    pub k: &'a GpuTensor,
    /// Value tensor.
    pub v: &'a GpuTensor,
    /// Decay tensor.
    pub decay: &'a GpuTensor,
    /// Beta gate tensor.
    pub beta: &'a GpuTensor,
    /// Recurrent state tensor.
    pub state: &'a GpuTensor,
    /// Output destination tensor.
    pub out: &'a GpuTensor,
}

/// Dispatch KDA single-token recurrent kernel on GPU.
///
/// # Errors
/// Returns an error if dispatching the GPU kernel fails.
pub fn kda_recurrent_gpu(kernel: &dyn ComputeKernel, tensors: &KdaTensors<'_>) -> Result<()> {
    kda_chunk_gpu(kernel, tensors, 1)
}

/// Dispatch KDA chunked prefill scan kernel on GPU.
///
/// # Errors
/// Returns an error if dispatching the GPU kernel fails or sequence length overflows `u32`.
pub fn kda_chunk_gpu(
    kernel: &dyn ComputeKernel,
    tensors: &KdaTensors<'_>,
    seq_len: usize,
) -> Result<()> {
    let params = KdaParams {
        num_heads: u32::try_from(KDA_NUM_HEADS)
            .map_err(|e| Error::Compute(format!("head count overflow: {e}")))?,
        head_dim: u32::try_from(KDA_HEAD_DIM)
            .map_err(|e| Error::Compute(format!("head dim overflow: {e}")))?,
        seq_len: u32::try_from(seq_len)
            .map_err(|e| Error::Compute(format!("seq_len overflow: {e}")))?,
    };
    crate::kernels::dispatch_kernel_sync(
        tensors.q.device().as_ref(),
        kernel,
        Dispatch::linear(params.num_heads),
        &[
            tensors.q,
            tensors.k,
            tensors.v,
            tensors.decay,
            tensors.beta,
            tensors.state,
            tensors.out,
        ],
        &params,
    )
}

/// Push constant parameters for KDA query/key L2 normalization kernel.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct KdaNormQkParams {
    /// Number of attention heads.
    pub num_heads: u32,
    /// Head dimension.
    pub head_dim: u32,
    /// Attention scaling factor (e.g. `1.0 / sqrt(head_dim)`).
    pub scale: f32,
    /// Numerical stability epsilon for L2 norm.
    pub eps: f32,
    /// Non-zero to use Qwen `RMSNorm` scaling (`scale^2 / rms(q)` and `scale / rms(k)`).
    pub use_rms_norm: u32,
}

/// Push constant parameters for KDA safe gating kernel.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct KdaGatingParams {
    /// Number of attention heads.
    pub num_heads: u32,
    /// Head dimension.
    pub head_dim: u32,
    /// Lower bound on log-decay (e.g. -64.0).
    pub lower_bound: f32,
    /// Non-zero to use Qwen softplus decay (`-exp(a_log) * softplus(f + dt_bias)`).
    pub use_softplus: u32,
}

/// Exact CPU reference for KDA per-head normalization on Q and K with mode selection.
///
/// # Panics
/// Panics if slice lengths do not equal `num_heads * head_dim`.
pub fn kda_norm_qk_cpu_mode(
    q: &mut [f32],
    k: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    scale: f32,
    eps: f32,
    use_rms_norm: bool,
) {
    assert_eq!(q.len(), num_heads * head_dim);
    assert_eq!(k.len(), num_heads * head_dim);
    let hi = match u16::try_from(head_dim.div_euclid(65_536)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let lo = match u16::try_from(head_dim.rem_euclid(65_536)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let dim_f32 = f32::from(hi) * 65_536.0 + f32::from(lo);
    for (q_head, k_head) in q
        .chunks_exact_mut(head_dim)
        .zip(k.chunks_exact_mut(head_dim))
    {
        let q_sum_sq: f32 = q_head.iter().map(|&x| x * x).sum();
        let k_sum_sq: f32 = k_head.iter().map(|&x| x * x).sum();
        let (q_scale, k_scale) = if use_rms_norm {
            let q_rms = (q_sum_sq / dim_f32 + eps).sqrt();
            let k_rms = (k_sum_sq / dim_f32 + eps).sqrt();
            ((scale * scale) / q_rms, scale / k_rms)
        } else {
            (
                scale / (q_sum_sq.sqrt() + eps),
                1.0 / (k_sum_sq.sqrt() + eps),
            )
        };
        for x in q_head.iter_mut() {
            *x *= q_scale;
        }
        for x in k_head.iter_mut() {
            *x *= k_scale;
        }
    }
}

/// Exact CPU reference for KDA per-head L2 normalization on Q and K.
///
/// # Panics
/// Panics if slice lengths do not equal `num_heads * head_dim`.
pub fn kda_norm_qk_cpu(
    q: &mut [f32],
    k: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    scale: f32,
    eps: f32,
) {
    kda_norm_qk_cpu_mode(q, k, num_heads, head_dim, scale, eps, false);
}

/// Inputs for KDA safe gating CPU evaluation.
#[derive(Debug)]
pub struct KdaGatingCpuInputs<'a> {
    /// Raw gate activations `[num_heads * head_dim]`.
    pub f_raw: &'a [f32],
    /// Raw beta activations `[num_heads]`.
    pub b_raw: &'a [f32],
    /// Log-alpha decay scaling `[num_heads]`.
    pub a_log: &'a [f32],
    /// Bias added to `f_raw` `[num_heads * head_dim]`.
    pub dt_bias: &'a [f32],
    /// Output decay tensor `[num_heads * head_dim]`.
    pub decay: &'a mut [f32],
    /// Output beta tensor `[num_heads]`.
    pub beta: &'a mut [f32],
    /// Number of attention heads.
    pub num_heads: usize,
    /// Head dimension.
    pub head_dim: usize,
    /// Lower bound on log-decay.
    pub lower_bound: f32,
    /// Whether to use softplus decay (Qwen mode).
    pub use_softplus: bool,
}

/// Exact CPU reference for KDA safe gating kernel.
///
/// # Panics
/// Panics if slice lengths do not match `num_heads` or `num_heads * head_dim`.
pub fn kda_gating_cpu(inputs: &mut KdaGatingCpuInputs<'_>) {
    let total_elements = inputs.num_heads * inputs.head_dim;
    assert_eq!(inputs.f_raw.len(), total_elements);
    assert_eq!(inputs.b_raw.len(), inputs.num_heads);
    assert_eq!(inputs.a_log.len(), inputs.num_heads);
    assert_eq!(inputs.dt_bias.len(), total_elements);
    assert_eq!(inputs.decay.len(), total_elements);
    assert_eq!(inputs.beta.len(), inputs.num_heads);

    for h in 0..inputs.num_heads {
        let a = (match inputs.a_log.get(h) {
            Some(&val) => val,
            None => 0.0,
        })
        .exp();
        let head_offset = h * inputs.head_dim;
        for d in 0..inputs.head_dim {
            let idx = head_offset + d;
            let f_val = match inputs.f_raw.get(idx) {
                Some(&val) => val,
                None => 0.0,
            };
            let dt_val = match inputs.dt_bias.get(idx) {
                Some(&val) => val,
                None => 0.0,
            };
            let g_pre = f_val + dt_val;
            let g_log = if inputs.use_softplus {
                let sp = if g_pre > 20.0 {
                    g_pre
                } else {
                    g_pre.exp().ln_1p()
                };
                -a * sp
            } else {
                inputs.lower_bound / (1.0 + (-a * g_pre).exp())
            };
            if let Some(dec_slot) = inputs.decay.get_mut(idx) {
                *dec_slot = g_log.exp();
            }
        }
        if let (Some(&b_val), Some(beta_slot)) = (inputs.b_raw.get(h), inputs.beta.get_mut(h)) {
            *beta_slot = 1.0 / (1.0 + (-b_val).exp());
        }
    }
}

/// Exact CPU reference for head output gating: `out[idx] *= sigmoid(gate[idx / head_dim])`.
///
/// # Panics
/// Panics if `head_dim == 0`.
pub fn gate_head_cpu(gate: &[f32], out: &mut [f32], head_dim: usize) {
    assert!(head_dim > 0);
    for (idx, slot) in out.iter_mut().enumerate() {
        if let Some(&g_val) = gate.get(idx.div_euclid(head_dim)) {
            *slot *= 1.0 / (1.0 + (-g_val).exp());
        }
    }
}

/// Compile the compressed-state KDA recurrence kernel (`ID_KDA_COMPRESSED_STATE`).
///
/// # Errors
/// Returns [`Error::Compute`] if shader template expansion or pipeline compilation fails.
pub fn compile_kda_compressed_state_kernel(
    device: &dyn gpu_compute::ComputeDevice,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    crate::kernels::compile_single_variant_kernel(
        device,
        ID_KDA_COMPRESSED_STATE,
        KDA_COMPRESSED_STATE_ENTRY,
        crate::shader::kda_compressed_state::TEST_MATRIX
            .first()
            .copied()
            .map(crate::shader::kda_compressed_state::Params::expand),
    )
}

/// Kernel identifier for KDA chunkwise parallel WY transform (`L110.C.1`).
pub const ID_KDA_CHUNKWISE_WY: KernelId = KernelId::new("kda_chunkwise_wy");
/// Kernel identifier for single-token KDA recurrent tail step in batched prefill (`L110.C.1`).
pub const ID_KDA_RECURRENT_STEP_KERNEL: KernelId = KernelId::new("kda_recurrent_step_kernel");
/// Default chunk size (`C = 64`) for KDA chunkwise parallel WY prefill (`L110.C.1`).
pub const KDA_CHUNKWISE_WY_DEFAULT_CHUNK: usize = 64;
/// Fallback chunk size (`C = 32`) for tight workgroup storage budgets (`L110.C.1`).
pub const KDA_CHUNKWISE_WY_FALLBACK_CHUNK: usize = 32;
/// Crossover sequence length below which sequential recurrence is used (`L110.C.1`).
pub const KDA_CHUNKWISE_WY_MIN_TOKENS: usize = 16;

const KDA_CHUNKWISE_WY_ENTRY: &str = "kda_chunkwise_wy_kernel";
const KDA_DECAY_FLOOR: f32 = 1.0e-30;

/// Push constants for `kda_chunkwise_wy.tmpl.wgsl` (`L110.C.1`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct KdaChunkwiseWyParams {
    /// Number of attention heads (`16`).
    pub num_heads: u32,
    /// Head dimension (`128`).
    pub head_dim: u32,
    /// Starting token index of the current chunk.
    pub chunk_start: u32,
    /// Number of active tokens in the current chunk (`<= CHUNK_SIZE`).
    pub chunk_len: u32,
}

/// Compile `kda_chunkwise_wy.tmpl.wgsl` for an explicit `chunk_size` (`64` or `32`, `L110.C.1`).
///
/// # Errors
/// Returns [`Error::Compute`] if template expansion or GPU pipeline compilation fails.
pub fn compile_kda_chunkwise_wy_kernel_with_chunk_size(
    device: &dyn gpu_compute::ComputeDevice,
    chunk_size: u32,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let chunk_len = usize::try_from(chunk_size)
        .map_err(|e| Error::Compute(format!("kda_chunkwise_wy chunk_size overflow: {e}")))?;
    let strategy = crate::coop_matrix_qmm::select_kda_chunk_fast_strategy(
        device.caps(),
        chunk_len,
        KDA_HEAD_DIM,
    );
    let use_subgroup = !device.as_any().is::<crate::CpuDevice>() && strategy.use_subgroup_wy;
    let wgsl = crate::shader::kda_chunkwise_wy::Params::builder()
        .scalar(crate::shader::kda_chunkwise_wy::Scalar::F32)
        .workgroup_size(KDA_WORKGROUP_SIZE)
        .num_heads(match u32::try_from(KDA_NUM_HEADS).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 16,
        })
        .head_dim(match u32::try_from(KDA_HEAD_DIM).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 128,
        })
        .chunk_size(chunk_size)
        .subgroup(use_subgroup)
        .build()
        .expand()
        .map_err(|e| Error::Compute(format!("expand kda_chunkwise_wy failed: {e}")))?;

    device
        .compile(&gpu_compute::KernelSpec {
            id: ID_KDA_CHUNKWISE_WY,
            entry_point: KDA_CHUNKWISE_WY_ENTRY,
            source: gpu_compute::KernelSource::Wgsl {
                source: &wgsl,
                template: None,
            },
        })
        .map_err(|e| Error::Compute(format!("compile kda_chunkwise_wy failed: {e}")))
}

/// Compile the single-token recurrent tail step kernel (`ID_KDA_RECURRENT_STEP_KERNEL`, `L110.C.1`).
///
/// # Errors
/// Returns [`Error::Compute`] if template expansion or GPU pipeline compilation fails.
pub fn compile_kda_recurrent_step_batch_kernel(
    device: &dyn gpu_compute::ComputeDevice,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let strategy = crate::coop_matrix_qmm::select_kda_chunk_fast_strategy(
        device.caps(),
        KDA_CHUNKWISE_WY_FALLBACK_CHUNK,
        KDA_HEAD_DIM,
    );
    let use_subgroup = !device.as_any().is::<crate::CpuDevice>() && strategy.use_subgroup_wy;
    let wgsl = crate::shader::kda_chunkwise_wy::Params::builder()
        .scalar(crate::shader::kda_chunkwise_wy::Scalar::F32)
        .workgroup_size(KDA_WORKGROUP_SIZE)
        .num_heads(match u32::try_from(KDA_NUM_HEADS).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 16,
        })
        .head_dim(match u32::try_from(KDA_HEAD_DIM).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 128,
        })
        .chunk_size(32)
        .subgroup(use_subgroup)
        .build()
        .expand()
        .map_err(|e| Error::Compute(format!("expand kda_recurrent_step_kernel failed: {e}")))?;

    device
        .compile(&gpu_compute::KernelSpec {
            id: ID_KDA_RECURRENT_STEP_KERNEL,
            entry_point: KDA_CHUNKWISE_WY_ENTRY,
            source: gpu_compute::KernelSource::Wgsl {
                source: &wgsl,
                template: None,
            },
        })
        .map_err(|e| Error::Compute(format!("compile kda_recurrent_step_kernel failed: {e}")))
}

/// Compile `kda_chunkwise_wy.tmpl.wgsl` selecting `chunk_size = 64` (or `32` if workgroup shared
/// memory is constrained below `16 KiB`, `L110.C.1`).
///
/// # Errors
/// Returns [`Error::Compute`] if template expansion or GPU pipeline compilation fails.
pub fn compile_kda_chunkwise_wy_kernel(
    device: &dyn gpu_compute::ComputeDevice,
) -> Result<(std::sync::Arc<dyn ComputeKernel>, usize)> {
    let chunk_size = if device.caps().max_workgroup_invocations >= KDA_WORKGROUP_SIZE {
        KDA_CHUNKWISE_WY_DEFAULT_CHUNK
    } else {
        KDA_CHUNKWISE_WY_FALLBACK_CHUNK
    };
    let chunk_u32 = match u32::try_from(chunk_size).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 64,
    };
    let kernel = compile_kda_chunkwise_wy_kernel_with_chunk_size(device, chunk_u32)?;
    Ok((kernel, chunk_size))
}

/// Record KDA chunkwise parallel WY prefill and single-token recurrent tail dispatches (`L110.C.1`).
///
/// # Errors
/// Returns [`Error::Compute`] if recording a dispatch or barrier fails.
pub fn record_kda_chunkwise_wy(
    rec: &mut dyn gpu_compute::CommandRecorder,
    wy_kernel: &dyn ComputeKernel,
    rec_kernel: &dyn ComputeKernel,
    tensors: &KdaTensors<'_>,
    seq_len: usize,
    chunk_size: usize,
) -> Result<()> {
    let eff_chunk = chunk_size.max(1);
    let num_heads = u32::try_from(KDA_NUM_HEADS)
        .map_err(|e| Error::Compute(format!("head count overflow: {e}")))?;
    let head_dim = u32::try_from(KDA_HEAD_DIM)
        .map_err(|e| Error::Compute(format!("head dim overflow: {e}")))?;
    let grid = Dispatch::linear(num_heads);
    let bindings: [&dyn gpu_compute::Binding; 7] = [
        tensors.q,
        tensors.k,
        tensors.v,
        tensors.decay,
        tensors.beta,
        tensors.state,
        tensors.out,
    ];
    let (full_chunks, bulk_tokens) = if seq_len >= KDA_CHUNKWISE_WY_MIN_TOKENS {
        let fc = seq_len.div_euclid(eff_chunk);
        (fc, fc * eff_chunk)
    } else {
        (0usize, 0usize)
    };
    for chunk_idx in 0..full_chunks {
        let params = KdaChunkwiseWyParams {
            num_heads,
            head_dim,
            chunk_start: u32::try_from(chunk_idx * eff_chunk)
                .map_err(|e| Error::Compute(format!("chunk_start overflow: {e}")))?,
            chunk_len: u32::try_from(eff_chunk)
                .map_err(|e| Error::Compute(format!("chunk_len overflow: {e}")))?,
        };
        rec.dispatch_pushed(wy_kernel, grid, &bindings, &params)
            .map_err(|e| Error::Compute(format!("kda_chunkwise_wy dispatch: {e}")))?;
        rec.barrier(
            gpu_compute::recorder::Stage::Compute,
            gpu_compute::recorder::Stage::Compute,
        )
        .map_err(|e| Error::Compute(format!("kda_chunkwise_wy barrier: {e}")))?;
    }
    for tok in bulk_tokens..seq_len {
        let params = KdaChunkwiseWyParams {
            num_heads,
            head_dim,
            chunk_start: u32::try_from(tok)
                .map_err(|e| Error::Compute(format!("tok overflow: {e}")))?,
            chunk_len: 1,
        };
        rec.dispatch_pushed(rec_kernel, grid, &bindings, &params)
            .map_err(|e| Error::Compute(format!("kda_recurrent_step_batch dispatch: {e}")))?;
        rec.barrier(
            gpu_compute::recorder::Stage::Compute,
            gpu_compute::recorder::Stage::Compute,
        )
        .map_err(|e| Error::Compute(format!("kda_recurrent_step_batch barrier: {e}")))?;
    }
    Ok(())
}

/// Dispatch KDA chunkwise parallel WY prefill and single-token recurrent tail synchronously on GPU (`L110.C.1`).
///
/// # Errors
/// Returns [`Error::Compute`] if command recorder creation, recording, or submission fails.
pub fn kda_chunkwise_wy_gpu(
    wy_kernel: &dyn ComputeKernel,
    rec_kernel: &dyn ComputeKernel,
    tensors: &KdaTensors<'_>,
    seq_len: usize,
    chunk_size: usize,
) -> Result<()> {
    let mut rec = tensors
        .q
        .device()
        .recorder()
        .map_err(|e| Error::Compute(format!("kda_chunkwise_wy_gpu recorder: {e}")))?;
    record_kda_chunkwise_wy(
        &mut *rec, wy_kernel, rec_kernel, tensors, seq_len, chunk_size,
    )?;
    let mut sub = rec
        .submit()
        .map_err(|e| Error::Compute(format!("kda_chunkwise_wy_gpu submit: {e}")))?;
    sub.wait()
        .map_err(|e| Error::Compute(format!("kda_chunkwise_wy_gpu wait: {e}")))
}

/// Dispatch a single token step of batched KDA prefill (`ID_KDA_RECURRENT_STEP_KERNEL`) synchronously on GPU (`L110.C.1`).
///
/// # Errors
/// Returns [`Error::Compute`] if dispatch fails.
pub fn kda_recurrent_step_batch_gpu(
    rec_kernel: &dyn ComputeKernel,
    tensors: &KdaTensors<'_>,
    token_idx: usize,
) -> Result<()> {
    let params = KdaChunkwiseWyParams {
        num_heads: u32::try_from(KDA_NUM_HEADS)
            .map_err(|e| Error::Compute(format!("head count overflow: {e}")))?,
        head_dim: u32::try_from(KDA_HEAD_DIM)
            .map_err(|e| Error::Compute(format!("head dim overflow: {e}")))?,
        chunk_start: u32::try_from(token_idx)
            .map_err(|e| Error::Compute(format!("token_idx overflow: {e}")))?,
        chunk_len: 1,
    };
    crate::kernels::dispatch_kernel_sync(
        tensors.q.device().as_ref(),
        rec_kernel,
        Dispatch::linear(params.num_heads),
        &[
            tensors.q,
            tensors.k,
            tensors.v,
            tensors.decay,
            tensors.beta,
            tensors.state,
            tensors.out,
        ],
        &params,
    )
}

fn compute_kda_head_wy_matrices(
    inputs: &KdaChunkInputs<'_>,
    c_start: usize,
    head_idx: usize,
    eff_chunk: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut g_mat = vec![0.0f32; eff_chunk * KDA_HEAD_DIM];
    for j in 0..KDA_HEAD_DIM {
        let mut acc_log = 0.0f32;
        for t in 0..eff_chunk {
            let tok = c_start + t;
            let d_val = inputs
                .decay
                .get((tok * KDA_NUM_HEADS + head_idx) * KDA_HEAD_DIM + j)
                .copied()
                .unwrap_or(1.0)
                .max(KDA_DECAY_FLOOR);
            acc_log += d_val.ln();
            if let Some(slot) = g_mat.get_mut(t * KDA_HEAD_DIM + j) {
                *slot = acc_log;
            }
        }
    }
    let mut l_mat = vec![0.0f32; eff_chunk * eff_chunk];
    for t in 0..eff_chunk {
        let k_t_base = ((c_start + t) * KDA_NUM_HEADS + head_idx) * KDA_HEAD_DIM;
        for tau in 0..t {
            let k_tau_base = ((c_start + tau) * KDA_NUM_HEADS + head_idx) * KDA_HEAD_DIM;
            let mut dot = 0.0f32;
            for j in 0..KDA_HEAD_DIM {
                let k_tj = inputs.k.get(k_t_base + j).copied().unwrap_or(0.0);
                let k_tauj = inputs.k.get(k_tau_base + j).copied().unwrap_or(0.0);
                let g_tj = g_mat.get(t * KDA_HEAD_DIM + j).copied().unwrap_or(0.0);
                let g_tauj = g_mat.get(tau * KDA_HEAD_DIM + j).copied().unwrap_or(0.0);
                dot += k_tj * (g_tj - g_tauj).exp() * k_tauj;
            }
            if let Some(slot) = l_mat.get_mut(t * eff_chunk + tau) {
                *slot = dot;
            }
        }
    }
    let mut twy = vec![0.0f32; eff_chunk * eff_chunk];
    for t in 0..eff_chunk {
        let beta_t = inputs
            .beta
            .get((c_start + t) * KDA_NUM_HEADS + head_idx)
            .copied()
            .unwrap_or(0.0);
        if let Some(diag) = twy.get_mut(t * eff_chunk + t) {
            *diag = beta_t;
        }
        for tau in 0..t {
            let mut sum_wy = 0.0f32;
            for m in tau..t {
                let l_tm = l_mat.get(t * eff_chunk + m).copied().unwrap_or(0.0);
                let twy_mtau = twy.get(m * eff_chunk + tau).copied().unwrap_or(0.0);
                sum_wy += l_tm * twy_mtau;
            }
            if let Some(slot) = twy.get_mut(t * eff_chunk + tau) {
                *slot = -beta_t * sum_wy;
            }
        }
    }
    (g_mat, twy)
}

/// CPU chunkwise parallel WY / UT transform evaluation for KDA prefill (`L110.C.1`).
///
/// # Panics
/// Panics if slice lengths do not match `inputs.seq_len`.
pub fn kda_chunkwise_wy_cpu(inputs: &mut KdaChunkInputs<'_>, chunk_size: usize) {
    let seq_len = inputs.seq_len.max(1);
    let num_heads = inputs.beta.len().div_euclid(seq_len);
    let head_stride = inputs.q.len().div_euclid(seq_len);
    let head_dim = match head_stride.checked_div(num_heads).as_ref() {
        Some(&val) => val,
        None => 0,
    };

    if num_heads != KDA_NUM_HEADS || head_dim != KDA_HEAD_DIM {
        kda_chunk_cpu(inputs);
        return;
    }

    let head_stride = KDA_NUM_HEADS * KDA_HEAD_DIM;
    assert_eq!(inputs.q.len(), inputs.seq_len * head_stride);
    assert_eq!(inputs.k.len(), inputs.seq_len * head_stride);
    assert_eq!(inputs.v.len(), inputs.seq_len * head_stride);
    assert_eq!(inputs.decay.len(), inputs.seq_len * head_stride);
    assert_eq!(inputs.beta.len(), inputs.seq_len * KDA_NUM_HEADS);
    assert_eq!(
        inputs.state.len(),
        KDA_NUM_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM
    );
    assert_eq!(inputs.out.len(), inputs.seq_len * head_stride);
    let eff_chunk = chunk_size.max(1);
    if inputs.seq_len < KDA_CHUNKWISE_WY_MIN_TOKENS {
        kda_chunk_cpu(inputs);
        return;
    }
    let full_chunks = inputs.seq_len.div_euclid(eff_chunk);
    let bulk_tokens = full_chunks * eff_chunk;
    for chunk_idx in 0..full_chunks {
        let c_start = chunk_idx * eff_chunk;
        for h in 0..KDA_NUM_HEADS {
            let (g_mat, twy) = compute_kda_head_wy_matrices(inputs, c_start, h, eff_chunk);
            let state_head_base = h * KDA_HEAD_DIM * KDA_HEAD_DIM;
            let Some(state_head) = inputs
                .state
                .get_mut(state_head_base..state_head_base + KDA_HEAD_DIM * KDA_HEAD_DIM)
            else {
                continue;
            };
            let (mut v_minus_p, mut delta_r) = (vec![0.0f32; eff_chunk], vec![0.0f32; eff_chunk]);
            for r in 0..KDA_HEAD_DIM {
                let Some(s_row) = state_head.get_mut(r * KDA_HEAD_DIM..(r + 1) * KDA_HEAD_DIM)
                else {
                    continue;
                };
                for t in 0..eff_chunk {
                    let h_base = ((c_start + t) * KDA_NUM_HEADS + h) * KDA_HEAD_DIM;
                    let mut p_tr = 0.0f32;
                    for j in 0..KDA_HEAD_DIM {
                        let s_val = s_row.get(j).copied().unwrap_or(0.0);
                        let g_tj = g_mat.get(t * KDA_HEAD_DIM + j).copied().unwrap_or(0.0);
                        let k_tj = inputs.k.get(h_base + j).copied().unwrap_or(0.0);
                        p_tr += s_val * g_tj.exp() * k_tj;
                    }
                    let v_tr = inputs.v.get(h_base + r).copied().unwrap_or(0.0);
                    if let Some(slot) = v_minus_p.get_mut(t) {
                        *slot = v_tr - p_tr;
                    }
                }
                for t in 0..eff_chunk {
                    let mut d_acc = 0.0f32;
                    for tau in 0..=t {
                        let twy_val = twy.get(t * eff_chunk + tau).copied().unwrap_or(0.0);
                        let vp_val = v_minus_p.get(tau).copied().unwrap_or(0.0);
                        d_acc += twy_val * vp_val;
                    }
                    if let Some(slot) = delta_r.get_mut(t) {
                        *slot = d_acc;
                    }
                }
                for t in 0..eff_chunk {
                    let h_base = ((c_start + t) * KDA_NUM_HEADS + h) * KDA_HEAD_DIM;
                    let del_t = delta_r.get(t).copied().unwrap_or(0.0);
                    let mut y_acc = 0.0f32;
                    for j in 0..KDA_HEAD_DIM {
                        let d_tj = inputs.decay.get(h_base + j).copied().unwrap_or(1.0);
                        let k_tj = inputs.k.get(h_base + j).copied().unwrap_or(0.0);
                        let q_tj = inputs.q.get(h_base + j).copied().unwrap_or(0.0);
                        if let Some(s_slot) = s_row.get_mut(j) {
                            *s_slot = *s_slot * d_tj + del_t * k_tj;
                            y_acc += *s_slot * q_tj;
                        }
                    }
                    if let Some(out_slot) = inputs.out.get_mut(h_base + r) {
                        *out_slot = y_acc;
                    }
                }
            }
        }
    }
    for tok in bulk_tokens..inputs.seq_len {
        let p_range = tok * head_stride..(tok + 1) * head_stride;
        let h_range = tok * KDA_NUM_HEADS..(tok + 1) * KDA_NUM_HEADS;
        if let (Some(q_t), Some(k_t), Some(v_t), Some(d_t), Some(b_t), Some(out_t)) = (
            inputs.q.get(p_range.clone()),
            inputs.k.get(p_range.clone()),
            inputs.v.get(p_range.clone()),
            inputs.decay.get(p_range.clone()),
            inputs.beta.get(h_range),
            inputs.out.get_mut(p_range),
        ) {
            kda_recurrent_cpu(q_t, k_t, v_t, d_t, b_t, inputs.state, out_t);
        }
    }
}

pub use super::kda_fused::{
    ID_KDA_PROLOGUE_FUSED, ID_KDA_RECURRENT_RMSNORM_GATED, KDA_PROLOGUE_FUSED_ENTRY,
    KDA_RECURRENT_RMSNORM_GATED_ENTRY, KdaPrologueFusedCpuInputs, KdaPrologueFusedParams,
    KdaPrologueFusedTensors, KdaRecurrentRmsnormGatedCpuInputs, KdaRecurrentRmsnormGatedParams,
    KdaRecurrentRmsnormGatedTensors, kda_prologue_fused_cpu, kda_prologue_fused_gpu,
    kda_recurrent_rmsnorm_gated_cpu, kda_recurrent_rmsnorm_gated_gpu,
};

/// Compile `kda_recurrent_rmsnorm_gated.tmpl.wgsl` (`L169.C.3`).
///
/// # Errors
/// Returns [`Error::Compute`] if template expansion or GPU pipeline compilation fails.
pub fn compile_kda_recurrent_rmsnorm_gated_kernel(
    device: &dyn gpu_compute::ComputeDevice,
    subgroup: bool,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let wgsl = crate::shader::kda_recurrent_rmsnorm_gated::Params::builder()
        .scalar(crate::shader::kda_recurrent_rmsnorm_gated::Scalar::F32)
        .workgroup_size(KDA_WORKGROUP_SIZE)
        .subgroup(subgroup)
        .build()
        .expand()
        .map_err(|e| Error::Compute(format!("expand kda_recurrent_rmsnorm_gated failed: {e}")))?;

    device
        .compile(&gpu_compute::KernelSpec {
            id: ID_KDA_RECURRENT_RMSNORM_GATED,
            entry_point: KDA_RECURRENT_RMSNORM_GATED_ENTRY,
            source: gpu_compute::KernelSource::Wgsl {
                source: &wgsl,
                template: None,
            },
        })
        .map_err(|e| Error::Compute(format!("compile kda_recurrent_rmsnorm_gated failed: {e}")))
}

/// Dispatch the vectorized `kda_recurrent_rmsnorm_gated` kernel synchronously on GPU (`L169.C.3`).
///
/// # Errors
/// Returns [`Error::Compute`] if GPU dispatch fails.
pub fn dispatch_kda_recurrent_rmsnorm_gated(
    kernel: &dyn ComputeKernel,
    tensors: &KdaRecurrentRmsnormGatedTensors<'_>,
    params: &KdaRecurrentRmsnormGatedParams,
) -> Result<()> {
    kda_recurrent_rmsnorm_gated_gpu(kernel, tensors, params)
}
