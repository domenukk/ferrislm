//! Zero-allocation `CommandStream` recorders with strict bounds validation for `inkling2_loop`
//! WGSL kernels (`Track L200`).

use flm_common::{Error, Result, WHT_KV4_SUPERBLOCK_ELEMS, WHT_KV4_WORDS_PER_SUPERBLOCK};
use gpu_compute::{Binding, CommandStream, ComputeKernel, Dispatch};

use super::{
    BYTES_PER_F32, BYTES_PER_U32, INKLING_ARGMAX_STAGE1_CHUNKS, INKLING_F32_GEMV_ROWS_PER_WG,
    INKLING_MAX_D_REL, INKLING_MAX_HEAD_DIM, INKLING_MAX_MIX_STATES, INKLING_MAX_ROUTER_EXPERTS,
    INKLING_MOE_NVFP4_ROWS_PER_WG, INKLING_WORKGROUP_SIZE, InklingArgmaxKernels,
    InklingArgmaxStage1Params, InklingArgmaxStage2Params, InklingMoeNvfp4Params,
    InklingNopeAttnParams, InklingNopeAttnWhtParams, InklingOpParams, MAX_GRID_DIM_X,
    nvfp4_expert_words,
};
use crate::kernels::{
    device_error,
    sampling::ArgmaxParams,
    wht_kv::{WhtKvPackBindings, WhtKvPackParams},
};

/// Geometry for a single `inkling_moe_nvfp4_kernel` dispatch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InklingMoeNvfp4Dims {
    /// Output rows per expert (`N`).
    pub out_features: usize,
    /// Input columns per expert (`K`, multiple of `64`).
    pub in_features: usize,
    /// Active routed slots (`top_k`).
    pub top_k: usize,
    /// Total logical experts across all banks (`>= 1`).
    pub num_experts: usize,
    /// `u32` word stride between consecutive experts inside a bank.
    pub expert_stride_words: usize,
    /// Optional bank window `(bank_base, bank_count)` when expert tensor is split across buffers.
    pub bank: Option<(usize, usize)>,
    /// True when recording the fused `SiTU` down-projection variant (`IS_SITU_DOWN = true`).
    pub is_situ_down: bool,
    /// When `is_situ_down == false`, index `in_x[k * in_features..]` per routed slot (`pad0 = 1`).
    pub per_slot_input: bool,
    /// `SiTU` gate softcap (`<= 0` disables).
    pub gate_softcap: f32,
    /// `SiTU` up softcap (`<= 0` disables).
    pub up_softcap: f32,
}

/// Bindings for [`record_inkling_moe_nvfp4`].
#[derive(Debug)]
pub struct InklingMoeNvfp4Bindings<'a> {
    /// Input activations (`[in_features]` for gather, `[top_k, 2 * in_features]` for fused `SiTU`).
    pub in_x: &'a dyn Binding,
    /// Routed expert indices `[top_k]` (`u32`).
    pub expert_indices: &'a dyn Binding,
    /// Packed `NVFP4` weights for this bank (`u32` words).
    pub w_nvfp4: &'a dyn Binding,
    /// Per-expert global float scales `[num_experts]` (`f32`).
    pub expert_scales: &'a dyn Binding,
    /// Output buffer `[top_k, out_features]` (`f32`).
    pub out_y: &'a dyn Binding,
}

/// Bindings for [`record_inkling_ctrl_apply`].
#[derive(Debug)]
pub struct InklingCtrlApplyBindings<'a> {
    /// State vector `x` (`f32`).
    pub x: &'a dyn Binding,
    /// Cross-pass message vector `msg` (`f32`).
    pub msg: &'a dyn Binding,
    /// Gate gain projection `[hidden_size]` (`f32`).
    pub gain: &'a dyn Binding,
    /// Gate forget projection `[hidden_size]` (`f32`).
    pub forget: &'a dyn Binding,
    /// Output buffer (`f32`).
    pub out: &'a dyn Binding,
}

/// Bindings for [`record_inkling_sconv_step`].
#[derive(Debug)]
pub struct InklingSconvBindings<'a> {
    /// Current token channels `[channels]` (`f32`).
    pub cur: &'a dyn Binding,
    /// Static convolution weights `[channels, n_conv]` (`f32`).
    pub static_weight: &'a dyn Binding,
    /// Dynamic per-head taps `[kv_heads, n_conv]` (dummy `>= 4 B` when static-only).
    pub dyn_taps: &'a dyn Binding,
    /// Optional residual `[channels]` (dummy `>= 4 B` when `has_residual == false`).
    pub residual: &'a dyn Binding,
    /// Output vector `[channels]` (`f32`).
    pub out: &'a dyn Binding,
    /// Persistent history ring `[(n_conv - 1) * channels]` (`f32`, updated in place).
    pub ring: &'a dyn Binding,
}

/// Bindings for [`record_inkling_nope_attn_f32`].
#[derive(Debug)]
pub struct InklingNopeAttnF32Bindings<'a> {
    /// Query `[q_heads, head_dim]`.
    pub q: &'a dyn Binding,
    /// Relative query `[q_heads, d_rel]` (dummy `>= 4 B` when `d_rel == 0`).
    pub r: &'a dyn Binding,
    /// Shared relative bias table `[rel_extent, d_rel]` (dummy `>= 4 B` when empty).
    pub rel_bias: &'a dyn Binding,
    /// Per-head attention sink logits `[q_heads]`.
    pub sinks: &'a dyn Binding,
    /// `F32` key cache.
    pub k_cache: &'a dyn Binding,
    /// `F32` value cache.
    pub v_cache: &'a dyn Binding,
    /// Output context `[q_heads, head_dim]`.
    pub out_ctx: &'a dyn Binding,
}

/// Bindings for [`record_inkling_nope_attn_wht_kv4`].
#[derive(Debug)]
pub struct InklingNopeAttnWhtBindings<'a> {
    /// Unrotated query `[q_heads, head_dim]`.
    pub q: &'a dyn Binding,
    /// Relative query `[q_heads, d_rel]`.
    pub r: &'a dyn Binding,
    /// Shared relative bias table `[rel_extent, d_rel]`.
    pub rel_bias: &'a dyn Binding,
    /// Per-head attention sink logits `[q_heads]`.
    pub sinks: &'a dyn Binding,
    /// Per-KV-head frozen key DC mean `[kv_heads, head_dim]` (dummy `>= 4 B` when unused).
    pub dc_mean: &'a dyn Binding,
    /// Packed `WHT-KV4` key cache words (`u32`).
    pub k_kv4_words: &'a dyn Binding,
    /// Packed `WHT-KV4` value cache words (`u32`).
    pub v_kv4_words: &'a dyn Binding,
    /// Output context `[q_heads, head_dim]`.
    pub out_ctx: &'a dyn Binding,
}

fn to_u32(v: usize, label: &str) -> Result<u32> {
    u32::try_from(v).map_err(|err| Error::InvalidShape(format!("{label} overflows u32: {err}")))
}

fn check_min_bytes(b: &dyn Binding, elems: usize, elem_bytes: usize, label: &str) -> Result<()> {
    let bytes = elems
        .checked_mul(elem_bytes)
        .ok_or_else(|| Error::InvalidShape(format!("{label} byte size overflows usize")))?;
    let need = u64::try_from(bytes)
        .map_err(|err| Error::InvalidShape(format!("{label} byte size overflows u64: {err}")))?;
    if b.size_bytes() < need {
        return Err(Error::InvalidShape(format!(
            "{label} binding holds {} bytes, need {need}",
            b.size_bytes()
        )));
    }
    Ok(())
}

fn checked_mul(a: usize, b: usize, label: &str) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| Error::InvalidShape(format!("{label} overflows usize")))
}

fn linear_wg(count: u32) -> Result<Dispatch> {
    let wgs = count.div_ceil(INKLING_WORKGROUP_SIZE);
    if wgs > MAX_GRID_DIM_X {
        return Err(Error::InvalidShape(format!(
            "linear workgroups ({wgs}) exceed MAX_GRID_DIM_X ({MAX_GRID_DIM_X})"
        )));
    }
    Ok(Dispatch::linear(wgs))
}

/// Records `inkling_moe_nvfp4_kernel` (gather or fused `SiTU` down-projection) onto `stream`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on dimension/binding mismatch or [`Error::Compute`] on failure.
pub fn record_inkling_moe_nvfp4(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    b: &InklingMoeNvfp4Bindings<'_>,
    dims: &InklingMoeNvfp4Dims,
) -> Result<()> {
    if dims.num_experts == 0 || dims.top_k == 0 || dims.out_features == 0 {
        return Err(Error::InvalidShape(
            "inkling_moe_nvfp4 requires positive out_features, top_k, and num_experts".to_owned(),
        ));
    }
    let (bank_base, bank_count, stored) = match dims.bank {
        Some((base, count)) => {
            let end = base
                .checked_add(count)
                .ok_or_else(|| Error::InvalidShape("nvfp4 bank range overflow".to_owned()))?;
            if count == 0 || end > dims.num_experts {
                return Err(Error::InvalidShape(format!(
                    "nvfp4 bank ({base}..{end}) outside 0..{}",
                    dims.num_experts
                )));
            }
            (base, count, count)
        }
        None => (0, 0, dims.num_experts),
    };
    let expert_words = nvfp4_expert_words(dims.out_features, dims.in_features)?;
    if stored > 1 && dims.expert_stride_words < expert_words {
        return Err(Error::InvalidShape(format!(
            "nvfp4 expert_stride_words ({}) < expert_words ({expert_words})",
            dims.expert_stride_words
        )));
    }
    let need_words = if stored == 1 {
        expert_words
    } else {
        checked_mul(stored - 1, dims.expert_stride_words, "nvfp4 bank stride")?
            .checked_add(expert_words)
            .ok_or_else(|| Error::InvalidShape("nvfp4 total words overflow".to_owned()))?
    };
    let need_x = if dims.is_situ_down {
        checked_mul(
            dims.top_k,
            checked_mul(dims.in_features, 2, "situ gate_up")?,
            "situ in_x",
        )?
    } else if dims.per_slot_input {
        checked_mul(dims.top_k, dims.in_features, "per-slot in_x")?
    } else {
        dims.in_features
    };
    let need_out = checked_mul(dims.top_k, dims.out_features, "nvfp4 out_y")?;
    check_min_bytes(b.in_x, need_x, BYTES_PER_F32, "nvfp4 in_x")?;
    check_min_bytes(
        b.expert_indices,
        dims.top_k,
        BYTES_PER_U32,
        "nvfp4 expert_indices",
    )?;
    check_min_bytes(b.w_nvfp4, need_words, BYTES_PER_U32, "nvfp4 w_nvfp4")?;
    check_min_bytes(
        b.expert_scales,
        dims.num_experts,
        BYTES_PER_F32,
        "nvfp4 expert_scales",
    )?;
    check_min_bytes(b.out_y, need_out, BYTES_PER_F32, "nvfp4 out_y")?;

    let out_u32 = to_u32(dims.out_features, "out_features")?;
    let top_k_u32 = to_u32(dims.top_k, "top_k")?;
    let wgs_x = out_u32.div_ceil(INKLING_MOE_NVFP4_ROWS_PER_WG);
    if wgs_x > MAX_GRID_DIM_X {
        return Err(Error::InvalidShape(format!(
            "inkling_moe_nvfp4 wgs_x ({wgs_x}) > {MAX_GRID_DIM_X}"
        )));
    }
    let params = InklingMoeNvfp4Params {
        out_features: out_u32,
        in_features: to_u32(dims.in_features, "in_features")?,
        top_k: top_k_u32,
        num_experts: to_u32(dims.num_experts, "num_experts")?,
        expert_stride_words: to_u32(dims.expert_stride_words, "expert_stride_words")?,
        bank_base: to_u32(bank_base, "bank_base")?,
        bank_count: to_u32(bank_count, "bank_count")?,
        pad0: u32::from(!dims.is_situ_down && dims.per_slot_input),
        gate_softcap: dims.gate_softcap,
        up_softcap: dims.up_softcap,
        pad1: 0.0,
        pad2: 0.0,
    };
    stream
        .dispatch_pushed(
            kernel,
            Dispatch::new(wgs_x, top_k_u32, 1),
            &[
                b.in_x,
                b.expert_indices,
                b.w_nvfp4,
                b.expert_scales,
                b.out_y,
            ],
            &params,
        )
        .map_err(|err| device_error(&err))
}

/// Records `inkling_f32_gemv_kernel` (`out[out_offset..] = scale * W @ in[in_offset..]`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on mismatch or [`Error::Compute`] on recording failure.
pub fn record_inkling_f32_gemv(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    (in_x, weight, out_y): (&dyn Binding, &dyn Binding, &dyn Binding),
    (out_features, in_features): (usize, usize),
    (in_offset, out_offset): (usize, usize),
    scale: f32,
) -> Result<()> {
    if out_features == 0 || in_features == 0 {
        return Err(Error::InvalidShape(
            "inkling_f32_gemv requires positive dimensions".to_owned(),
        ));
    }
    let in_end = in_offset
        .checked_add(in_features)
        .ok_or_else(|| Error::InvalidShape("f32_gemv in_offset overflow".to_owned()))?;
    let out_end = out_offset
        .checked_add(out_features)
        .ok_or_else(|| Error::InvalidShape("f32_gemv out_offset overflow".to_owned()))?;
    check_min_bytes(in_x, in_end, BYTES_PER_F32, "f32_gemv in_x")?;
    check_min_bytes(
        weight,
        checked_mul(out_features, in_features, "f32_gemv weight")?,
        BYTES_PER_F32,
        "f32_gemv weight",
    )?;
    check_min_bytes(out_y, out_end, BYTES_PER_F32, "f32_gemv out_y")?;
    let out_u32 = to_u32(out_features, "out_features")?;
    let wgs_x = out_u32.div_ceil(INKLING_F32_GEMV_ROWS_PER_WG);
    if wgs_x > MAX_GRID_DIM_X {
        return Err(Error::InvalidShape(format!(
            "inkling_f32_gemv wgs_x ({wgs_x}) > {MAX_GRID_DIM_X}"
        )));
    }
    let params = InklingOpParams {
        u0: out_u32,
        u1: to_u32(in_features, "in_features")?,
        u2: to_u32(in_offset, "in_offset")?,
        u3: to_u32(out_offset, "out_offset")?,
        u4: 0,
        f0: scale,
        f1: 0.0,
        f2: 0.0,
    };
    stream
        .dispatch_pushed(
            kernel,
            Dispatch::linear(wgs_x),
            &[in_x, weight, out_y],
            &params,
        )
        .map_err(|err| device_error(&err))
}

/// Records `inkling_rmsnorm_rows_kernel` across `n_rows` vectors of width `dim`.
///
/// When `weight` is `None`, pass a dummy `>= 4 B` readable `f32` buffer as `gamma_or_dummy` with
/// `use_weight = false`. `in_x` and `out_y` must be distinct buffers (no `read`/`read_write` aliasing
/// under strict WebGPU validation).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on mismatch or [`Error::Compute`] on recording failure.
pub fn record_inkling_rmsnorm_rows(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    (in_x, gamma_or_dummy, out_y): (&dyn Binding, &dyn Binding, &dyn Binding),
    (n_rows, dim): (usize, usize),
    use_weight: bool,
    (in_offset, out_offset): (usize, usize),
    eps: f32,
) -> Result<()> {
    if n_rows == 0 || dim == 0 {
        return Err(Error::InvalidShape(
            "inkling_rmsnorm_rows requires positive n_rows and dim".to_owned(),
        ));
    }
    let total = checked_mul(n_rows, dim, "rmsnorm total")?;
    check_min_bytes(
        in_x,
        in_offset
            .checked_add(total)
            .ok_or_else(|| Error::InvalidShape("rmsnorm in_offset overflow".to_owned()))?,
        BYTES_PER_F32,
        "rmsnorm in_x",
    )?;
    check_min_bytes(
        gamma_or_dummy,
        if use_weight { dim } else { 1 },
        BYTES_PER_F32,
        "rmsnorm gamma",
    )?;
    check_min_bytes(
        out_y,
        out_offset
            .checked_add(total)
            .ok_or_else(|| Error::InvalidShape("rmsnorm out_offset overflow".to_owned()))?,
        BYTES_PER_F32,
        "rmsnorm out_y",
    )?;
    let n_rows_u32 = to_u32(n_rows, "n_rows")?;
    let params = InklingOpParams {
        u0: n_rows_u32,
        u1: to_u32(dim, "dim")?,
        u2: u32::from(use_weight),
        u3: to_u32(in_offset, "in_offset")?,
        u4: to_u32(out_offset, "out_offset")?,
        f0: eps,
        f1: 0.0,
        f2: 0.0,
    };
    stream
        .dispatch_pushed(
            kernel,
            Dispatch::linear(n_rows_u32),
            &[in_x, gamma_or_dummy, out_y],
            &params,
        )
        .map_err(|err| device_error(&err))
}

/// Records `inkling_mix_states_kernel` over pre-normalized `states_norm[n_states, hidden_size]`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `n_states == 0`, `> 64`, or buffers are undersized.
pub fn record_inkling_mix_states(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    (states_norm, queries, out): (&dyn Binding, &dyn Binding, &dyn Binding),
    (n_queries, n_states, hidden_size): (usize, usize, usize),
    inv_sqrt_h: f32,
) -> Result<()> {
    if n_queries == 0 || n_states == 0 || n_states > INKLING_MAX_MIX_STATES || hidden_size == 0 {
        return Err(Error::InvalidShape(format!(
            "inkling_mix_states invalid dims: q={n_queries}, states={n_states} (max {INKLING_MAX_MIX_STATES}), h={hidden_size}"
        )));
    }
    check_min_bytes(
        states_norm,
        checked_mul(n_states, hidden_size, "mix states")?,
        BYTES_PER_F32,
        "mix states_norm",
    )?;
    let q_elems = checked_mul(n_queries, hidden_size, "mix queries")?;
    check_min_bytes(queries, q_elems, BYTES_PER_F32, "mix queries")?;
    check_min_bytes(out, q_elems, BYTES_PER_F32, "mix out")?;
    let n_q_u32 = to_u32(n_queries, "n_queries")?;
    let params = InklingOpParams {
        u0: n_q_u32,
        u1: to_u32(n_states, "n_states")?,
        u2: to_u32(hidden_size, "hidden_size")?,
        u3: 0,
        u4: 0,
        f0: inv_sqrt_h,
        f1: 0.0,
        f2: 0.0,
    };
    stream
        .dispatch_pushed(
            kernel,
            Dispatch::linear(n_q_u32),
            &[states_norm, queries, out],
            &params,
        )
        .map_err(|err| device_error(&err))
}

/// Records `inkling_ctrl_apply_kernel`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on mismatch or [`Error::Compute`] on failure.
pub fn record_inkling_ctrl_apply(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    b: &InklingCtrlApplyBindings<'_>,
    hidden_size: usize,
    (x_offset, msg_offset, out_offset): (usize, usize, usize),
) -> Result<()> {
    if hidden_size == 0 {
        return Err(Error::InvalidShape(
            "inkling_ctrl_apply requires hidden_size > 0".to_owned(),
        ));
    }
    check_min_bytes(
        b.x,
        x_offset
            .checked_add(hidden_size)
            .ok_or_else(|| Error::InvalidShape("ctrl x_offset overflow".to_owned()))?,
        BYTES_PER_F32,
        "ctrl x",
    )?;
    check_min_bytes(
        b.msg,
        msg_offset
            .checked_add(hidden_size)
            .ok_or_else(|| Error::InvalidShape("ctrl msg_offset overflow".to_owned()))?,
        BYTES_PER_F32,
        "ctrl msg",
    )?;
    check_min_bytes(b.gain, hidden_size, BYTES_PER_F32, "ctrl gain")?;
    check_min_bytes(b.forget, hidden_size, BYTES_PER_F32, "ctrl forget")?;
    check_min_bytes(
        b.out,
        out_offset
            .checked_add(hidden_size)
            .ok_or_else(|| Error::InvalidShape("ctrl out_offset overflow".to_owned()))?,
        BYTES_PER_F32,
        "ctrl out",
    )?;
    let h_u32 = to_u32(hidden_size, "hidden_size")?;
    let params = InklingOpParams {
        u0: h_u32,
        u1: to_u32(x_offset, "x_offset")?,
        u2: to_u32(msg_offset, "msg_offset")?,
        u3: to_u32(out_offset, "out_offset")?,
        u4: 0,
        f0: 0.0,
        f1: 0.0,
        f2: 0.0,
    };
    stream
        .dispatch_pushed(
            kernel,
            linear_wg(h_u32)?,
            &[b.x, b.msg, b.gain, b.forget, b.out],
            &params,
        )
        .map_err(|err| device_error(&err))
}

/// Records `inkling_sconv_step_kernel` (static or static + dynamic per-head causal ring conv).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on mismatch or [`Error::Compute`] on failure.
pub fn record_inkling_sconv_step(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    b: &InklingSconvBindings<'_>,
    (channels, n_conv, write_slot): (usize, usize, usize),
    dyn_head_dim: usize,
    has_residual: bool,
    inv_scale: f32,
) -> Result<()> {
    if channels == 0 || n_conv < 2 {
        return Err(Error::InvalidShape(format!(
            "inkling_sconv_step invalid dims: channels={channels}, n_conv={n_conv}"
        )));
    }
    let history_len = n_conv - 1;
    check_min_bytes(b.cur, channels, BYTES_PER_F32, "sconv cur")?;
    check_min_bytes(
        b.static_weight,
        checked_mul(channels, n_conv, "sconv static_weight")?,
        BYTES_PER_F32,
        "sconv static_weight",
    )?;
    let dyn_elems = if dyn_head_dim > 0 {
        if !channels.is_multiple_of(dyn_head_dim) {
            return Err(Error::InvalidShape(format!(
                "sconv channels ({channels}) not divisible by head_dim ({dyn_head_dim})"
            )));
        }
        checked_mul(channels.div_euclid(dyn_head_dim), n_conv, "sconv dyn_taps")?
    } else {
        1
    };
    check_min_bytes(b.dyn_taps, dyn_elems, BYTES_PER_F32, "sconv dyn_taps")?;
    check_min_bytes(
        b.residual,
        if has_residual { channels } else { 1 },
        BYTES_PER_F32,
        "sconv residual",
    )?;
    check_min_bytes(b.out, channels, BYTES_PER_F32, "sconv out")?;
    check_min_bytes(
        b.ring,
        checked_mul(history_len, channels, "sconv ring")?,
        BYTES_PER_F32,
        "sconv ring",
    )?;
    let ch_u32 = to_u32(channels, "channels")?;
    let params = InklingOpParams {
        u0: ch_u32,
        u1: to_u32(n_conv, "n_conv")?,
        u2: to_u32(write_slot, "write_slot")?,
        u3: to_u32(dyn_head_dim, "dyn_head_dim")?,
        u4: u32::from(has_residual),
        f0: inv_scale,
        f1: 0.0,
        f2: 0.0,
    };
    stream
        .dispatch_pushed(
            kernel,
            linear_wg(ch_u32)?,
            &[
                b.cur,
                b.static_weight,
                b.dyn_taps,
                b.residual,
                b.out,
                b.ring,
            ],
            &params,
        )
        .map_err(|err| device_error(&err))
}

/// Records in-place `inkling_qk_clip_scale_kernel`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on mismatch or [`Error::Compute`] on failure.
pub fn record_inkling_qk_clip_scale(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    (scale_or_dummy, inout): (&dyn Binding, &dyn Binding),
    (n_heads, head_dim): (usize, usize),
    has_scale: bool,
    threshold: f32,
    tau: f32,
) -> Result<()> {
    if n_heads == 0 || head_dim == 0 {
        return Err(Error::InvalidShape(
            "inkling_qk_clip_scale requires positive n_heads and head_dim".to_owned(),
        ));
    }
    let total = checked_mul(n_heads, head_dim, "qk_clip total")?;
    check_min_bytes(
        scale_or_dummy,
        if has_scale { total } else { 1 },
        BYTES_PER_F32,
        "qk_clip scale",
    )?;
    check_min_bytes(inout, total, BYTES_PER_F32, "qk_clip inout")?;
    let h_u32 = to_u32(n_heads, "n_heads")?;
    let params = InklingOpParams {
        u0: h_u32,
        u1: to_u32(head_dim, "head_dim")?,
        u2: u32::from(has_scale),
        u3: 0,
        u4: 0,
        f0: threshold,
        f1: tau,
        f2: 0.0,
    };
    stream
        .dispatch_pushed(
            kernel,
            Dispatch::linear(h_u32),
            &[scale_or_dummy, inout],
            &params,
        )
        .map_err(|err| device_error(&err))
}

/// Records `inkling_router_sigmoid_topk_kernel` (`n_experts <= 512`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on mismatch or [`Error::Compute`] on failure.
pub fn record_inkling_router_sigmoid_topk(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    (logits, exp_probs_b, out_weights, out_indices): (
        &dyn Binding,
        &dyn Binding,
        &dyn Binding,
        &dyn Binding,
    ),
    (n_experts, top_k): (usize, usize),
    route_scale: f32,
) -> Result<()> {
    if n_experts == 0 || n_experts > INKLING_MAX_ROUTER_EXPERTS || top_k == 0 || top_k > n_experts {
        return Err(Error::InvalidShape(format!(
            "inkling_router_sigmoid_topk invalid (n_experts={n_experts}, top_k={top_k}, max={INKLING_MAX_ROUTER_EXPERTS})"
        )));
    }
    check_min_bytes(logits, n_experts, BYTES_PER_F32, "router logits")?;
    check_min_bytes(exp_probs_b, n_experts, BYTES_PER_F32, "router exp_probs_b")?;
    check_min_bytes(out_weights, top_k, BYTES_PER_F32, "router out_weights")?;
    check_min_bytes(out_indices, top_k, BYTES_PER_U32, "router out_indices")?;
    let params = InklingOpParams {
        u0: to_u32(n_experts, "n_experts")?,
        u1: to_u32(top_k, "top_k")?,
        u2: 0,
        u3: 0,
        u4: 0,
        f0: route_scale,
        f1: 0.0,
        f2: 0.0,
    };
    stream
        .dispatch_pushed(
            kernel,
            Dispatch::linear(1),
            &[logits, exp_probs_b, out_weights, out_indices],
            &params,
        )
        .map_err(|err| device_error(&err))
}

/// Records standalone `inkling_situ_act_kernel` (`[top_k, 2 * inter] -> [top_k, inter]`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on mismatch or [`Error::Compute`] on failure.
pub fn record_inkling_situ_act(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    (gate_up, out_act): (&dyn Binding, &dyn Binding),
    (top_k, inter): (usize, usize),
    (gate_softcap, up_softcap): (f32, f32),
) -> Result<()> {
    if top_k == 0 || inter == 0 {
        return Err(Error::InvalidShape(
            "inkling_situ_act requires positive top_k and inter".to_owned(),
        ));
    }
    let out_elems = checked_mul(top_k, inter, "situ out")?;
    let in_elems = checked_mul(out_elems, 2, "situ gate_up")?;
    check_min_bytes(gate_up, in_elems, BYTES_PER_F32, "situ gate_up")?;
    check_min_bytes(out_act, out_elems, BYTES_PER_F32, "situ out_act")?;
    let params = InklingOpParams {
        u0: to_u32(top_k, "top_k")?,
        u1: to_u32(inter, "inter")?,
        u2: 0,
        u3: 0,
        u4: 0,
        f0: gate_softcap,
        f1: up_softcap,
        f2: 0.0,
    };
    stream
        .dispatch_pushed(
            kernel,
            linear_wg(to_u32(out_elems, "situ out_elems")?)?,
            &[gate_up, out_act],
            &params,
        )
        .map_err(|err| device_error(&err))
}

/// Records deterministic weighted `inkling_moe_combine_kernel`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on mismatch or [`Error::Compute`] on failure.
pub fn record_inkling_moe_combine(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    (expert_outs, weights, out_y): (&dyn Binding, &dyn Binding, &dyn Binding),
    (hidden_size, top_k): (usize, usize),
) -> Result<()> {
    if hidden_size == 0 || top_k == 0 {
        return Err(Error::InvalidShape(
            "inkling_moe_combine requires positive hidden_size and top_k".to_owned(),
        ));
    }
    check_min_bytes(
        expert_outs,
        checked_mul(top_k, hidden_size, "moe_combine expert_outs")?,
        BYTES_PER_F32,
        "moe_combine expert_outs",
    )?;
    check_min_bytes(weights, top_k, BYTES_PER_F32, "moe_combine weights")?;
    check_min_bytes(out_y, hidden_size, BYTES_PER_F32, "moe_combine out_y")?;
    let h_u32 = to_u32(hidden_size, "hidden_size")?;
    let params = InklingOpParams {
        u0: h_u32,
        u1: to_u32(top_k, "top_k")?,
        u2: 0,
        u3: 0,
        u4: 0,
        f0: 0.0,
        f1: 0.0,
        f2: 0.0,
    };
    stream
        .dispatch_pushed(
            kernel,
            linear_wg(h_u32)?,
            &[expert_outs, weights, out_y],
            &params,
        )
        .map_err(|err| device_error(&err))
}

/// Records in-place `inkling_sigmoid_gate_mul_kernel` (`ctx *= sigmoid(gate)`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on mismatch or [`Error::Compute`] on failure.
pub fn record_inkling_sigmoid_gate_mul(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    (gate_logits, inout_ctx): (&dyn Binding, &dyn Binding),
    len: usize,
) -> Result<()> {
    if len == 0 {
        return Err(Error::InvalidShape(
            "inkling_sigmoid_gate_mul requires len > 0".to_owned(),
        ));
    }
    check_min_bytes(gate_logits, len, BYTES_PER_F32, "sigmoid_gate gate")?;
    check_min_bytes(inout_ctx, len, BYTES_PER_F32, "sigmoid_gate ctx")?;
    let len_u32 = to_u32(len, "len")?;
    let params = InklingOpParams {
        u0: len_u32,
        u1: 0,
        u2: 0,
        u3: 0,
        u4: 0,
        f0: 0.0,
        f1: 0.0,
        f2: 0.0,
    };
    stream
        .dispatch_pushed(
            kernel,
            linear_wg(len_u32)?,
            &[gate_logits, inout_ctx],
            &params,
        )
        .map_err(|err| device_error(&err))
}

/// Records in-place `inkling_logit_softcap_kernel`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on mismatch or [`Error::Compute`] on failure.
pub fn record_inkling_logit_softcap(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    logits: &dyn Binding,
    len: usize,
    cap: f32,
) -> Result<()> {
    if len == 0 {
        return Err(Error::InvalidShape(
            "inkling_logit_softcap requires len > 0".to_owned(),
        ));
    }
    check_min_bytes(logits, len, BYTES_PER_F32, "logit_softcap logits")?;
    let len_u32 = to_u32(len, "len")?;
    let params = InklingOpParams {
        u0: len_u32,
        u1: 0,
        u2: 0,
        u3: 0,
        u4: 0,
        f0: cap,
        f1: 0.0,
        f2: 0.0,
    };
    stream
        .dispatch_pushed(kernel, linear_wg(len_u32)?, &[logits], &params)
        .map_err(|err| device_error(&err))
}

/// Records `inkling_kv_append_f32_kernel` for one token into a logical layer's `F32` KV ring.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on mismatch or [`Error::Compute`] on failure.
pub fn record_inkling_kv_append_f32(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    (k_in, v_in, k_cache, v_cache): (&dyn Binding, &dyn Binding, &dyn Binding, &dyn Binding),
    params: &InklingNopeAttnParams,
) -> Result<()> {
    let kv_dim = checked_mul(params.kv_heads as usize, params.head_dim as usize, "kv_dim")?;
    if kv_dim == 0 || params.kv_capacity == 0 {
        return Err(Error::InvalidShape(
            "inkling_kv_append_f32 requires positive kv_dim and kv_capacity".to_owned(),
        ));
    }
    let slot = (params.query_pos % params.kv_capacity) as usize;
    let end = (params.kv_base_elems as usize)
        .checked_add(checked_mul(slot + 1, kv_dim, "kv slot end")?)
        .ok_or_else(|| Error::InvalidShape("kv_append end overflow".to_owned()))?;
    check_min_bytes(k_in, kv_dim, BYTES_PER_F32, "kv_append k_in")?;
    check_min_bytes(v_in, kv_dim, BYTES_PER_F32, "kv_append v_in")?;
    check_min_bytes(k_cache, end, BYTES_PER_F32, "kv_append k_cache")?;
    check_min_bytes(v_cache, end, BYTES_PER_F32, "kv_append v_cache")?;
    stream
        .dispatch_pushed(
            kernel,
            linear_wg(to_u32(kv_dim, "kv_dim")?)?,
            &[k_in, v_in, k_cache, v_cache],
            params,
        )
        .map_err(|err| device_error(&err))
}

/// Records `inkling_nope_attn_f32_kernel`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on invalid dims/bindings or [`Error::Compute`] on failure.
pub fn record_inkling_nope_attn_f32(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    b: &InklingNopeAttnF32Bindings<'_>,
    params: &InklingNopeAttnParams,
) -> Result<()> {
    let q_heads = params.q_heads as usize;
    let kv_heads = params.kv_heads as usize;
    let head_dim = params.head_dim as usize;
    let d_rel = params.d_rel as usize;
    let end_exclusive = params.query_pos.checked_add(1).ok_or_else(|| {
        Error::InvalidShape(
            "inkling_nope_attn_f32 query_pos == u32::MAX would overflow query_pos + 1".to_owned(),
        )
    })?;
    if q_heads == 0
        || kv_heads == 0
        || !q_heads.is_multiple_of(kv_heads)
        || head_dim == 0
        || head_dim > INKLING_MAX_HEAD_DIM
        || d_rel > INKLING_MAX_D_REL
        || params.kv_capacity == 0
        || params.start_pos > params.query_pos
    {
        return Err(Error::InvalidShape(format!(
            "inkling_nope_attn_f32 invalid params: {params:?}"
        )));
    }
    let q_dim = checked_mul(q_heads, head_dim, "attn q_dim")?;
    let rel_q_elems = checked_mul(q_heads, d_rel, "attn rel_q")?.max(1);
    let bias_table_elems = checked_mul(params.rel_extent as usize, d_rel, "attn rel_bias")?.max(1);
    let kv_dim = checked_mul(kv_heads, head_dim, "attn kv_dim")?;
    let used_slots = (end_exclusive as usize).min(params.kv_capacity as usize);
    let kv_end = (params.kv_base_elems as usize)
        .checked_add(checked_mul(used_slots, kv_dim, "attn kv_end")?)
        .ok_or_else(|| Error::InvalidShape("attn kv_end overflow".to_owned()))?;
    check_min_bytes(b.q, q_dim, BYTES_PER_F32, "attn q")?;
    check_min_bytes(b.r, rel_q_elems, BYTES_PER_F32, "attn r")?;
    check_min_bytes(b.rel_bias, bias_table_elems, BYTES_PER_F32, "attn rel_bias")?;
    check_min_bytes(b.sinks, q_heads, BYTES_PER_F32, "attn sinks")?;
    check_min_bytes(b.k_cache, kv_end, BYTES_PER_F32, "attn k_cache")?;
    check_min_bytes(b.v_cache, kv_end, BYTES_PER_F32, "attn v_cache")?;
    check_min_bytes(b.out_ctx, q_dim, BYTES_PER_F32, "attn out_ctx")?;
    stream
        .dispatch_pushed(
            kernel,
            Dispatch::linear(params.q_heads),
            &[
                b.q, b.r, b.rel_bias, b.sinks, b.k_cache, b.v_cache, b.out_ctx,
            ],
            params,
        )
        .map_err(|err| device_error(&err))
}

/// Records `inkling_nope_attn_wht_kv4_kernel`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on invalid dims/bindings or [`Error::Compute`] on failure.
pub fn record_inkling_nope_attn_wht_kv4(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    b: &InklingNopeAttnWhtBindings<'_>,
    params: &InklingNopeAttnWhtParams,
) -> Result<()> {
    let q_heads = params.q_heads as usize;
    let kv_heads = params.kv_heads as usize;
    let head_dim = params.head_dim as usize;
    let d_rel = params.d_rel as usize;
    let end_exclusive = params.query_pos.checked_add(1).ok_or_else(|| {
        Error::InvalidShape(
            "inkling_nope_attn_wht_kv4 query_pos == u32::MAX would overflow query_pos + 1"
                .to_owned(),
        )
    })?;
    let [wg_x, ..] = kernel.workgroup_size();
    if params.head_dim != wg_x {
        return Err(Error::InvalidShape(format!(
            "inkling_nope_attn_wht_kv4 head_dim ({}) != kernel workgroup_size[0] ({wg_x})",
            params.head_dim
        )));
    }
    if head_dim == 0 || !head_dim.is_multiple_of(WHT_KV4_SUPERBLOCK_ELEMS) {
        return Err(Error::InvalidShape(format!(
            "inkling_nope_attn_wht_kv4 head_dim ({head_dim}) must be a positive multiple of {WHT_KV4_SUPERBLOCK_ELEMS}"
        )));
    }
    let expected_words = checked_mul(
        head_dim.div_euclid(WHT_KV4_SUPERBLOCK_ELEMS),
        WHT_KV4_WORDS_PER_SUPERBLOCK,
        "wht_attn expected_words",
    )?;
    if (params.words_per_head as usize) < expected_words {
        return Err(Error::InvalidShape(format!(
            "inkling_nope_attn_wht_kv4 words_per_head ({}) < expected_words ({expected_words}) for head_dim ({head_dim})",
            params.words_per_head
        )));
    }
    if q_heads == 0
        || kv_heads == 0
        || !q_heads.is_multiple_of(kv_heads)
        || d_rel > head_dim
        || params.kv_capacity == 0
        || params.start_pos > params.query_pos
    {
        return Err(Error::InvalidShape(format!(
            "inkling_nope_attn_wht_kv4 invalid params: {params:?}"
        )));
    }
    let q_dim = checked_mul(q_heads, head_dim, "wht_attn q_dim")?;
    let rel_q_elems = checked_mul(q_heads, d_rel, "wht_attn rel_q")?.max(1);
    let bias_table_elems =
        checked_mul(params.rel_extent as usize, d_rel, "wht_attn rel_bias")?.max(1);
    let dc_dim = if params.use_dc_mean != 0 {
        checked_mul(kv_heads, head_dim, "wht_attn dc_mean")?
    } else {
        1
    };
    let words_per_tok = checked_mul(kv_heads, params.words_per_head as usize, "words_per_tok")?;
    let used_slots = (end_exclusive as usize).min(params.kv_capacity as usize);
    let kv_end = (params.kv_base_words as usize)
        .checked_add(checked_mul(used_slots, words_per_tok, "wht_attn kv_end")?)
        .ok_or_else(|| Error::InvalidShape("wht_attn kv_end overflow".to_owned()))?;
    check_min_bytes(b.q, q_dim, BYTES_PER_F32, "wht_attn q")?;
    check_min_bytes(b.r, rel_q_elems, BYTES_PER_F32, "wht_attn r")?;
    check_min_bytes(
        b.rel_bias,
        bias_table_elems,
        BYTES_PER_F32,
        "wht_attn rel_bias",
    )?;
    check_min_bytes(b.sinks, q_heads, BYTES_PER_F32, "wht_attn sinks")?;
    check_min_bytes(b.dc_mean, dc_dim, BYTES_PER_F32, "wht_attn dc_mean")?;
    check_min_bytes(b.k_kv4_words, kv_end, BYTES_PER_U32, "wht_attn k_kv4")?;
    check_min_bytes(b.v_kv4_words, kv_end, BYTES_PER_U32, "wht_attn v_kv4")?;
    check_min_bytes(b.out_ctx, q_dim, BYTES_PER_F32, "wht_attn out_ctx")?;
    stream
        .dispatch_pushed(
            kernel,
            Dispatch::linear(params.q_heads),
            &[
                b.q,
                b.r,
                b.rel_bias,
                b.sinks,
                b.dc_mean,
                b.k_kv4_words,
                b.v_kv4_words,
                b.out_ctx,
            ],
            params,
        )
        .map_err(|err| device_error(&err))
}

/// Records [`crate::kernels::wht_kv::ID_WHT_KV_PACK`] onto a hazard-tracked [`CommandStream`].
///
/// # Errors
/// Returns [`Error::InvalidShape`] on invalid `row_dim`/`wht_block` or [`Error::Compute`] on failure.
pub fn record_inkling_wht_kv_pack(
    stream: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    wht_block: u32,
    bindings: &WhtKvPackBindings<'_>,
    params: &WhtKvPackParams,
) -> Result<()> {
    if params.num_tokens == 0 {
        return Ok(());
    }
    if wht_block == 0 || params.row_dim == 0 || !params.row_dim.is_multiple_of(wht_block) {
        return Err(Error::InvalidShape(format!(
            "record_inkling_wht_kv_pack: row_dim {} not divisible by wht_block {wht_block}",
            params.row_dim
        )));
    }
    let mut list: Vec<&dyn Binding> = Vec::with_capacity(5);
    list.push(bindings.in_f32);
    list.push(bindings.out_kv4_words);
    if let Some(dc) = bindings.dc_mean {
        list.push(dc);
    }
    if let Some(sk) = bindings.out_sketch_words {
        list.push(sk);
    }
    if let Some(sw) = bindings.step_words {
        list.push(sw);
    }
    let blocks_x = params.row_dim.div_euclid(wht_block);
    stream
        .dispatch_pushed(
            kernel,
            Dispatch::xy(blocks_x, params.num_tokens),
            &list,
            params,
        )
        .map_err(|err| device_error(&err))
}

/// Records greedy GPU argmax over `logits[..vocab_len]` into `out_token[0]`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on invalid dimensions/bindings or [`Error::Compute`] on failure.
pub fn record_inkling_argmax_f32(
    stream: &mut CommandStream,
    kernels: &InklingArgmaxKernels,
    (logits, stage1_vals, stage1_idxs, out_token): (
        &dyn Binding,
        &dyn Binding,
        &dyn Binding,
        &dyn Binding,
    ),
    vocab_len: usize,
) -> Result<()> {
    if vocab_len == 0 {
        return Err(Error::InvalidShape(
            "inkling_argmax requires vocab_len > 0".to_owned(),
        ));
    }
    check_min_bytes(logits, vocab_len, BYTES_PER_F32, "argmax logits")?;
    check_min_bytes(out_token, 1, BYTES_PER_U32, "argmax out_token")?;
    let size = to_u32(vocab_len, "vocab_len")?;
    match kernels {
        InklingArgmaxKernels::TwoStage { stage1, stage2 } => {
            check_min_bytes(
                stage1_vals,
                INKLING_ARGMAX_STAGE1_CHUNKS,
                BYTES_PER_F32,
                "argmax stage1_vals",
            )?;
            check_min_bytes(
                stage1_idxs,
                INKLING_ARGMAX_STAGE1_CHUNKS,
                BYTES_PER_U32,
                "argmax stage1_idxs",
            )?;
            let chunks_u32 = to_u32(INKLING_ARGMAX_STAGE1_CHUNKS, "stage1_chunks")?;
            let chunk_size = size.div_ceil(chunks_u32).max(1);
            let active_chunks = size.div_ceil(chunk_size);
            let p1 = InklingArgmaxStage1Params { size, chunk_size };
            let p2 = InklingArgmaxStage2Params {
                count: active_chunks,
            };
            stream
                .dispatch_pushed(
                    stage1.as_ref(),
                    Dispatch::linear(active_chunks),
                    &[logits, stage1_vals, stage1_idxs],
                    &p1,
                )
                .map_err(|err| device_error(&err))?;
            stream
                .dispatch_pushed(
                    stage2.as_ref(),
                    Dispatch::linear(1),
                    &[stage1_vals, stage1_idxs, out_token],
                    &p2,
                )
                .map_err(|err| device_error(&err))
        }
        InklingArgmaxKernels::SingleStage(kernel) => {
            let p = ArgmaxParams { size };
            stream
                .dispatch_pushed(
                    kernel.as_ref(),
                    Dispatch::linear(1),
                    &[logits, out_token],
                    &p,
                )
                .map_err(|err| device_error(&err))
        }
    }
}
