//! Wave 2 (`L74.C.4`) recurrent KDA chunk, causal `ShortConv1d`, and `MoE` top-$k$ router backward kernels (`docs/design/training_and_quant.md` §4.3).

use std::sync::Arc;

use flm_common::{Error, Result};
use gpu_compute::{device::ComputeDevice, dispatch::Dispatch};

use super::{
    wave1::{
        checked_prefix, dsilu_f32, gpu_from_f32, gpu_from_u32, gpu_zeros_f32, gpu_zeros_u32,
        sigmoid_f32, silu_f32,
    },
    wave2::{
        BACKWARD_WAVE2_WORKGROUP_SIZE, ENTRY_KDA_CHUNK_BACKWARD_REDUCE,
        ENTRY_KDA_CHUNK_BACKWARD_ROW, ENTRY_ROUTER_TOPK_BACKWARD, ENTRY_SHORT_CONV1D_BACKWARD,
        ID_KDA_CHUNK_BACKWARD_REDUCE, ID_KDA_CHUNK_BACKWARD_ROW, ID_ROUTER_TOPK_BACKWARD,
        ID_SHORT_CONV1D_BACKWARD, Wave2BackwardParams, compile_wave2_kernel, dim_u32, dot,
        softmax_in_place,
    },
};
use crate::kernels::{
    conv::{SHORT_CONV_KERNEL_SIZE, SHORT_CONV_STATE_LEN},
    dispatch_kernel_sync,
};

/// Number of `[seq_len, num_heads, head_dim, head_dim]` partial-state buffers written by
/// `kda_chunk_backward_row_kernel` ahead of the `[seq_len, num_heads, head_dim]` row partials.
const KDA_ROW_PARTIAL_STATES: usize = 3;

/// Split a packed GPU read-back into its first `first_len` and following `second_len` elements.
///
/// # Errors
///
/// Returns [`Error::Compute`] if the read-back is shorter than `first_len + second_len`.
fn split_readback(
    buf: &[f32],
    first_len: usize,
    second_len: usize,
    kernel: &str,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let (first, rest) = buf.split_at_checked(first_len).ok_or_else(|| {
        Error::Compute(format!(
            "{kernel}: read-back holds {} elements, expected at least {first_len}",
            buf.len()
        ))
    })?;
    Ok((
        first.to_vec(),
        checked_prefix(rest, second_len, kernel)?.to_vec(),
    ))
}

// ============================================================================
// 3. KDA Recurrent Chunk Backward (`kda_chunk_backward`)
// ============================================================================

/// Shape specification for `kda_chunk_backward`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KdaChunkBackwardSpec {
    /// Sequence length ($L$).
    pub seq_len: usize,
    /// Number of recurrent heads ($H$).
    pub num_heads: usize,
    /// Head dimension ($D$, `<= 128`).
    pub head_dim: usize,
}

impl KdaChunkBackwardSpec {
    /// Elements of one `[seq_len, num_heads, head_dim]` tensor.
    const fn tokens_len(self) -> usize {
        self.seq_len * self.num_heads * self.head_dim
    }

    /// Elements of one `[seq_len, num_heads]` gate tensor.
    const fn gates_len(self) -> usize {
        self.seq_len * self.num_heads
    }

    /// Elements of one `[num_heads, head_dim, head_dim]` recurrent state.
    const fn state_len(self) -> usize {
        self.num_heads * self.head_dim * self.head_dim
    }
}

/// Input tensor views of `kda_chunk_backward` (`[seq_len, num_heads, head_dim]` unless noted).
#[derive(Debug, Clone, Copy)]
pub struct KdaChunkBackwardInputs<'a> {
    /// Queries `q`.
    pub q: &'a [f32],
    /// Keys `k`.
    pub k: &'a [f32],
    /// Values `v`.
    pub v: &'a [f32],
    /// Multiplicative decay gates `alpha`.
    pub alpha: &'a [f32],
    /// Delta-rule step gates `beta` (`[seq_len, num_heads]`).
    pub beta: &'a [f32],
    /// Initial recurrent state `S_0` (`[num_heads, head_dim, head_dim]`).
    pub init_state: &'a [f32],
    /// Upstream gradient of the recurrence output `d_out`.
    pub d_out: &'a [f32],
}

impl<'a> KdaChunkBackwardInputs<'a> {
    /// Borrow exactly the elements `spec` describes from every operand.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidShape`] if any operand is shorter than `spec` requires.
    fn checked(self, spec: KdaChunkBackwardSpec, kernel: &str) -> Result<Self> {
        let tokens_len = spec.tokens_len();
        Ok(Self {
            q: checked_prefix(self.q, tokens_len, kernel)?,
            k: checked_prefix(self.k, tokens_len, kernel)?,
            v: checked_prefix(self.v, tokens_len, kernel)?,
            alpha: checked_prefix(self.alpha, tokens_len, kernel)?,
            beta: checked_prefix(self.beta, spec.gates_len(), kernel)?,
            init_state: checked_prefix(self.init_state, spec.state_len(), kernel)?,
            d_out: checked_prefix(self.d_out, tokens_len, kernel)?,
        })
    }

    /// Per-token views in token order (requires operands checked against `spec`).
    fn tokens(
        self,
        spec: KdaChunkBackwardSpec,
    ) -> impl DoubleEndedIterator<Item = KdaTokenInputs<'a>> + ExactSizeIterator {
        let token_len = spec.num_heads * spec.head_dim;
        self.q
            .chunks_exact(token_len)
            .zip(self.k.chunks_exact(token_len))
            .zip(self.v.chunks_exact(token_len))
            .zip(self.alpha.chunks_exact(token_len))
            .zip(self.beta.chunks_exact(spec.num_heads))
            .zip(self.d_out.chunks_exact(token_len))
            .map(|(((((q, k), v), alpha), beta), d_out)| KdaTokenInputs {
                q,
                k,
                v,
                alpha,
                beta,
                d_out,
            })
    }
}

/// Input views of one token (`[num_heads, head_dim]` unless noted).
#[derive(Debug, Clone, Copy)]
struct KdaTokenInputs<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    alpha: &'a [f32],
    /// `[num_heads]`.
    beta: &'a [f32],
    d_out: &'a [f32],
}

impl<'a> KdaTokenInputs<'a> {
    /// Per-head views in head order.
    fn heads(self, head_dim: usize) -> impl Iterator<Item = KdaHeadInputs<'a>> {
        self.q
            .chunks_exact(head_dim)
            .zip(self.k.chunks_exact(head_dim))
            .zip(self.v.chunks_exact(head_dim))
            .zip(self.alpha.chunks_exact(head_dim))
            .zip(self.beta)
            .zip(self.d_out.chunks_exact(head_dim))
            .map(|(((((q, k), v), alpha), &beta), d_out)| KdaHeadInputs {
                q,
                k,
                v,
                alpha,
                beta,
                d_out,
            })
    }
}

/// Input views of one `(token, head)` pair (`[head_dim]` unless noted).
#[derive(Debug, Clone, Copy)]
struct KdaHeadInputs<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    alpha: &'a [f32],
    /// Scalar step gate of this head.
    beta: f32,
    d_out: &'a [f32],
}

/// Gradient views of one token (`[num_heads, head_dim]` unless noted).
#[derive(Debug)]
struct KdaTokenGrads<'a> {
    dq: &'a mut [f32],
    dk: &'a mut [f32],
    dv: &'a mut [f32],
    d_alpha: &'a mut [f32],
    /// `[num_heads]`.
    d_beta: &'a mut [f32],
}

impl<'a> KdaTokenGrads<'a> {
    /// Per-token gradient views in token order.
    fn tokens(
        grads: &'a mut KdaChunkBackwardGrads,
        spec: KdaChunkBackwardSpec,
    ) -> impl DoubleEndedIterator<Item = Self> + ExactSizeIterator {
        let token_len = spec.num_heads * spec.head_dim;
        grads
            .dq
            .chunks_exact_mut(token_len)
            .zip(grads.dk.chunks_exact_mut(token_len))
            .zip(grads.dv.chunks_exact_mut(token_len))
            .zip(grads.d_alpha.chunks_exact_mut(token_len))
            .zip(grads.d_beta.chunks_exact_mut(spec.num_heads))
            .map(|((((dq, dk), dv), d_alpha), d_beta)| Self {
                dq,
                dk,
                dv,
                d_alpha,
                d_beta,
            })
    }

    /// Per-head gradient views in head order.
    fn heads(self, head_dim: usize) -> impl Iterator<Item = KdaHeadGrads<'a>> {
        let Self {
            dq,
            dk,
            dv,
            d_alpha,
            d_beta,
        } = self;
        dq.chunks_exact_mut(head_dim)
            .zip(dk.chunks_exact_mut(head_dim))
            .zip(dv.chunks_exact_mut(head_dim))
            .zip(d_alpha.chunks_exact_mut(head_dim))
            .zip(d_beta.iter_mut())
            .map(|((((dq, dk), dv), d_alpha), d_beta)| KdaHeadGrads {
                dq,
                dk,
                dv,
                d_alpha,
                d_beta,
            })
    }
}

/// Gradient views of one `(token, head)` pair (`[head_dim]` unless noted).
#[derive(Debug)]
struct KdaHeadGrads<'a> {
    dq: &'a mut [f32],
    dk: &'a mut [f32],
    dv: &'a mut [f32],
    d_alpha: &'a mut [f32],
    /// Scalar step-gate gradient of this head.
    d_beta: &'a mut f32,
}

/// Output gradients `(dq, dk, dv, d_alpha, d_beta, d_init_state)` produced by `kda_chunk_backward`.
#[derive(Debug, Clone)]
pub struct KdaChunkBackwardGrads {
    /// Query gradient `dq` (`[seq_len, num_heads, head_dim]`).
    pub dq: Vec<f32>,
    /// Key gradient `dk` (`[seq_len, num_heads, head_dim]`).
    pub dk: Vec<f32>,
    /// Value gradient `dv` (`[seq_len, num_heads, head_dim]`).
    pub dv: Vec<f32>,
    /// Decay gate gradient `d_alpha` (`[seq_len, num_heads, head_dim]`).
    pub d_alpha: Vec<f32>,
    /// Step gate gradient `d_beta` (`[seq_len, num_heads]`).
    pub d_beta: Vec<f32>,
    /// Initial recurrent state gradient `d_init_state` (`[num_heads, head_dim, head_dim]`).
    pub d_init_state: Vec<f32>,
}

impl KdaChunkBackwardGrads {
    /// All-zero gradients for `spec`.
    fn zeros(spec: KdaChunkBackwardSpec) -> Self {
        let tokens_len = spec.tokens_len();
        Self {
            dq: vec![0.0_f32; tokens_len],
            dk: vec![0.0_f32; tokens_len],
            dv: vec![0.0_f32; tokens_len],
            d_alpha: vec![0.0_f32; tokens_len],
            d_beta: vec![0.0_f32; spec.gates_len()],
            d_init_state: vec![0.0_f32; spec.state_len()],
        }
    }
}

/// One forward step of the gated delta recurrence for every head of a token:
/// `S_{t+1} = (S_t ⊙ alpha) + beta * (v - (S_t ⊙ alpha) k) k^T`, row by row.
fn kda_forward_step(
    prev_state: &[f32],
    next_state: &mut [f32],
    token: KdaTokenInputs<'_>,
    head_dim: usize,
) {
    let state_stride = head_dim * head_dim;
    let heads = prev_state
        .chunks_exact(state_stride)
        .zip(next_state.chunks_exact_mut(state_stride))
        .zip(token.heads(head_dim));
    for ((prev_head, next_head), head) in heads {
        let rows = prev_head
            .chunks_exact(head_dim)
            .zip(next_head.chunks_exact_mut(head_dim))
            .zip(head.v);
        for ((prev_row, next_row), &value) in rows {
            let mut kv_mem = 0.0_f32;
            let decayed = next_row
                .iter_mut()
                .zip(prev_row)
                .zip(head.alpha.iter().zip(head.k));
            for ((next, &prev), (&decay, &key)) in decayed {
                *next = prev * decay;
                kv_mem += *next * key;
            }
            let delta = head.beta * (value - kv_mem);
            for (next, &key) in next_row.iter_mut().zip(head.k) {
                *next += delta * key;
            }
        }
    }
}

/// Reverse-time adjoint step of one `(token, head)` pair.
///
/// `prev_head` / `curr_head` are `S_t` / `S_{t+1}` (`[head_dim, head_dim]`) and `ds_head` carries
/// the running state adjoint `dS` (`[head_dim, head_dim]`) backwards through time.
fn kda_head_backward(
    inputs: KdaHeadInputs<'_>,
    grads: KdaHeadGrads<'_>,
    prev_head: &[f32],
    curr_head: &[f32],
    ds_head: &mut [f32],
) {
    let KdaHeadGrads {
        dq,
        dk,
        dv,
        d_alpha,
        d_beta,
    } = grads;
    let head_dim = inputs.k.len();
    let mut s_tilde = vec![0.0_f32; head_dim];
    let rows = prev_head
        .chunks_exact(head_dim)
        .zip(curr_head.chunks_exact(head_dim))
        .zip(ds_head.chunks_exact_mut(head_dim))
        .zip(inputs.v.iter().zip(inputs.d_out))
        .zip(dv.iter_mut());
    for ((((prev_row, curr_row), ds_row), (&value, &upstream)), dv_slot) in rows {
        let mut kv_mem = 0.0_f32;
        let decayed = s_tilde
            .iter_mut()
            .zip(prev_row)
            .zip(inputs.alpha.iter().zip(inputs.k));
        for ((tilde, &prev), (&decay, &key)) in decayed {
            *tilde = prev * decay;
            kv_mem += *tilde * key;
        }
        let diff_v = value - kv_mem;
        let delta = inputs.beta * diff_v;

        let mut d_delta = 0.0_f32;
        let query_terms = dq
            .iter_mut()
            .zip(curr_row)
            .zip(ds_row.iter_mut().zip(inputs.q))
            .zip(inputs.k);
        for (((dq_slot, &curr), (ds_slot, &query)), &key) in query_terms {
            *dq_slot += upstream * curr;
            *ds_slot += upstream * query;
            d_delta += *ds_slot * key;
        }

        *dv_slot = d_delta * inputs.beta;
        *d_beta += d_delta * diff_v;
        let d_kv_mem = -d_delta * inputs.beta;

        let key_terms = dk
            .iter_mut()
            .zip(d_alpha.iter_mut())
            .zip(ds_row.iter_mut())
            .zip(inputs.k.iter().zip(&s_tilde))
            .zip(prev_row.iter().zip(inputs.alpha));
        for ((((dk_slot, da_slot), ds_slot), (&key, &tilde)), (&prev, &decay)) in key_terms {
            let ds_tilde = *ds_slot + d_kv_mem * key;
            *dk_slot += *ds_slot * delta + d_kv_mem * tilde;
            *da_slot += ds_tilde * prev;
            *ds_slot = ds_tilde * decay;
        }
    }
}

/// CPU reference for `kda_chunk_backward`: reverse-time adjoint scan over recurrent state `S_t`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if any buffer length mismatches `spec`.
pub fn kda_chunk_backward_cpu(
    inputs: KdaChunkBackwardInputs<'_>,
    spec: KdaChunkBackwardSpec,
) -> Result<KdaChunkBackwardGrads> {
    const KERNEL: &str = "kda_chunk_backward_cpu";
    let inputs = inputs.checked(spec, KERNEL)?;
    let mut grads = KdaChunkBackwardGrads::zeros(spec);
    let state_len = spec.state_len();
    if spec.seq_len == 0 || state_len == 0 {
        return Ok(grads);
    }

    // Forward replay: `state_hist` holds `S_0 ..= S_L`, one `[num_heads, head_dim, head_dim]`
    // block per boundary.
    let mut state_hist = vec![0.0_f32; (spec.seq_len + 1) * state_len];
    let (first_state, later_states) = state_hist.split_at_mut(state_len);
    first_state.copy_from_slice(inputs.init_state);
    let mut prev_state: &[f32] = first_state;
    for (token, next_state) in inputs
        .tokens(spec)
        .zip(later_states.chunks_exact_mut(state_len))
    {
        kda_forward_step(prev_state, next_state, token, spec.head_dim);
        prev_state = next_state;
    }

    // Reverse adjoint scan; `ds` ends as the gradient w.r.t. `S_0`.
    let state_stride = spec.head_dim * spec.head_dim;
    let state_pairs = state_hist
        .chunks_exact(state_len)
        .zip(state_hist.chunks_exact(state_len).skip(1));
    let mut ds = vec![0.0_f32; state_len];
    let steps = inputs
        .tokens(spec)
        .zip(state_pairs)
        .zip(KdaTokenGrads::tokens(&mut grads, spec));
    for ((token, (prev_state, curr_state)), token_grads) in steps.rev() {
        let heads = token
            .heads(spec.head_dim)
            .zip(token_grads.heads(spec.head_dim))
            .zip(
                prev_state
                    .chunks_exact(state_stride)
                    .zip(curr_state.chunks_exact(state_stride)),
            )
            .zip(ds.chunks_exact_mut(state_stride));
        for (((head, head_grads), (prev_head, curr_head)), ds_head) in heads {
            kda_head_backward(head, head_grads, prev_head, curr_head, ds_head);
        }
    }
    grads.d_init_state = ds;
    Ok(grads)
}

/// GPU implementation of `kda_chunk_backward`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if any buffer is shorter than `spec` requires and
/// [`Error::Compute`] if GPU execution fails.
pub fn kda_chunk_backward_gpu(
    device: &Arc<dyn ComputeDevice>,
    inputs: KdaChunkBackwardInputs<'_>,
    spec: KdaChunkBackwardSpec,
) -> Result<KdaChunkBackwardGrads> {
    const KERNEL: &str = "kda_chunk_backward_gpu";
    let row_kernel = compile_wave2_kernel(
        device.as_ref(),
        ID_KDA_CHUNK_BACKWARD_ROW,
        ENTRY_KDA_CHUNK_BACKWARD_ROW,
    )?;
    let reduce_kernel = compile_wave2_kernel(
        device.as_ref(),
        ID_KDA_CHUNK_BACKWARD_REDUCE,
        ENTRY_KDA_CHUNK_BACKWARD_REDUCE,
    )?;

    let inputs = inputs.checked(spec, KERNEL)?;
    let tokens_len = spec.tokens_len();
    let gates_len = spec.gates_len();
    let state_len = spec.state_len();

    // `alpha ‖ beta ‖ init_state` share one binding slot.
    let mut packed_gates = Vec::with_capacity(tokens_len + gates_len + state_len);
    packed_gates.extend_from_slice(inputs.alpha);
    packed_gates.extend_from_slice(inputs.beta);
    packed_gates.extend_from_slice(inputs.init_state);

    let q_gpu = gpu_from_f32(device, inputs.q)?;
    let k_gpu = gpu_from_f32(device, inputs.k)?;
    let v_gpu = gpu_from_f32(device, inputs.v)?;
    let gates_gpu = gpu_from_f32(device, &packed_gates)?;
    // The row kernel reads `d_out` from this buffer and overwrites it with `dv`.
    let value_grad_gpu = gpu_from_f32(device, inputs.d_out)?;
    let init_state_grad_gpu = gpu_zeros_f32(device, state_len)?;
    let partials_gpu = gpu_zeros_f32(
        device,
        KDA_ROW_PARTIAL_STATES * spec.seq_len * state_len + tokens_len,
    )?;
    let q_grad_gpu = gpu_zeros_f32(device, tokens_len)?;
    let k_grad_gpu = gpu_zeros_f32(device, tokens_len)?;
    // `d_alpha ‖ d_beta` share one binding slot.
    let gate_grads_gpu = gpu_zeros_f32(device, tokens_len + gates_len)?;
    let dummy_words = gpu_zeros_u32(device, 1)?;
    let dummy_floats = gpu_zeros_f32(device, 1)?;

    let seq_u32 = dim_u32(spec.seq_len, KERNEL)?;
    let heads_u32 = dim_u32(spec.num_heads, KERNEL)?;
    let head_dim_u32 = dim_u32(spec.head_dim, KERNEL)?;

    let params = Wave2BackwardParams {
        seq_len: seq_u32,
        num_heads: heads_u32,
        aux_dim0: head_dim_u32,
        aux_dim1: 0,
        scale: 1.0,
        softcap: 0.0,
        flags: 0,
        sliding_window: 0,
    };

    dispatch_kernel_sync(
        device.as_ref(),
        row_kernel.as_ref(),
        Dispatch::linear((heads_u32 * head_dim_u32).div_ceil(BACKWARD_WAVE2_WORKGROUP_SIZE)),
        &[
            &q_gpu,
            &k_gpu,
            &v_gpu,
            &gates_gpu,
            &dummy_words,
            &value_grad_gpu,
            &init_state_grad_gpu,
            &partials_gpu,
        ],
        &params,
    )?;

    dispatch_kernel_sync(
        device.as_ref(),
        reduce_kernel.as_ref(),
        Dispatch::linear((seq_u32 * heads_u32).div_ceil(BACKWARD_WAVE2_WORKGROUP_SIZE)),
        &[
            &partials_gpu,
            &dummy_floats,
            &dummy_floats,
            &dummy_floats,
            &dummy_words,
            &q_grad_gpu,
            &k_grad_gpu,
            &gate_grads_gpu,
        ],
        &params,
    )?;

    let gate_grads = gate_grads_gpu.read_f32()?;
    let (d_alpha, d_beta) = split_readback(&gate_grads, tokens_len, gates_len, KERNEL)?;

    Ok(KdaChunkBackwardGrads {
        dq: q_grad_gpu.read_f32()?,
        dk: k_grad_gpu.read_f32()?,
        dv: value_grad_gpu.read_f32()?,
        d_alpha,
        d_beta,
        d_init_state: init_state_grad_gpu.read_f32()?,
    })
}

// ============================================================================
// 4. Causal Depthwise ShortConv1d Backward (`short_conv1d_backward`)
// ============================================================================

/// Shape specification for `short_conv1d_backward`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShortConv1dBackwardSpec {
    /// Sequence length ($L$).
    pub seq_len: usize,
    /// Number of channels ($C$).
    pub channels: usize,
}

/// Output gradients `(dx, dw, db, d_init_state)` produced by `short_conv1d_backward`.
#[derive(Debug, Clone)]
pub struct ShortConv1dBackwardGrads {
    /// Input gradient `dx` (`[seq_len, channels]`).
    pub dx: Vec<f32>,
    /// Depthwise kernel weight gradient `dw` (`[channels, 4]`).
    pub dw: Vec<f32>,
    /// Bias gradient `db` (`[channels]`).
    pub db: Vec<f32>,
    /// Initial state gradient `d_init_state` (`[channels, 3]`).
    pub d_init_state: Vec<f32>,
}

/// Per-channel parameters of the depthwise causal convolution.
#[derive(Debug, Clone, Copy)]
struct ShortConvChannel {
    /// Carried-in inputs `x[-3], x[-2], x[-1]`.
    state: [f32; SHORT_CONV_STATE_LEN],
    /// Taps applied to `x[t-3], x[t-2], x[t-1], x[t]`.
    weight: [f32; SHORT_CONV_KERNEL_SIZE],
    /// Bias added before the `SiLU` activation.
    bias: f32,
}

/// Per-channel parameter views of `init_state` (`[channels, 3]`), `weight` (`[channels, 4]`), and
/// `bias` (`[channels]`), in channel order.
fn short_conv_channels<'a>(
    init_state: &'a [f32],
    weight: &'a [f32],
    bias: &'a [f32],
) -> impl Iterator<Item = ShortConvChannel> + 'a {
    let (states, _) = init_state.as_chunks::<SHORT_CONV_STATE_LEN>();
    let (weights, _) = weight.as_chunks::<SHORT_CONV_KERNEL_SIZE>();
    states
        .iter()
        .zip(weights)
        .zip(bias)
        .map(|((&state, &weight), &bias)| ShortConvChannel {
            state,
            weight,
            bias,
        })
}

/// CPU forward helper for causal depthwise `ShortConv1d` with bias and `SiLU` activation.
///
/// Channels or rows missing from undersized inputs are left at zero.
#[must_use]
pub fn short_conv1d_with_bias_forward_cpu(
    x: &[f32],
    init_state: &[f32],
    weight: &[f32],
    bias: &[f32],
    spec: ShortConv1dBackwardSpec,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; spec.seq_len * spec.channels];
    let channels = short_conv_channels(init_state, weight, bias).take(spec.channels);
    for (channel, params) in channels.enumerate() {
        let [w0, w1, w2, w3] = params.weight;
        let mut history = params.state;
        let inputs = x.iter().skip(channel).step_by(spec.channels);
        let outputs = out.iter_mut().skip(channel).step_by(spec.channels);
        for (&current, slot) in inputs.zip(outputs) {
            let [xm3, xm2, xm1] = history;
            let pre_activation = params.bias + xm3 * w0 + xm2 * w1 + xm1 * w2 + current * w3;
            *slot = silu_f32(pre_activation);
            history = [xm2, xm1, current];
        }
    }
    out
}

/// Gradients of one channel accumulated by `short_conv1d_backward_cpu`.
#[derive(Debug)]
struct ShortConvChannelGrads<'a> {
    /// Input gradient of this channel, strided by `channels` inside `dx`.
    dx: std::iter::StepBy<std::iter::Skip<std::slice::IterMut<'a, f32>>>,
    dw: &'a mut [f32; SHORT_CONV_KERNEL_SIZE],
    db: &'a mut f32,
    d_init_state: &'a mut [f32; SHORT_CONV_STATE_LEN],
}

/// Backward of one channel: pre-activation gradients first, then the causal transposed convolution.
fn short_conv_channel_backward(
    params: ShortConvChannel,
    inputs: impl Iterator<Item = (f32, f32)>,
    grads: ShortConvChannelGrads<'_>,
) {
    let [w0, w1, w2, w3] = params.weight;
    let mut history = params.state;
    let mut du = Vec::new();
    for (t, (current, upstream)) in inputs.enumerate() {
        let [xm3, xm2, xm1] = history;
        let pre_activation = params.bias + w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * current;
        let du_t = upstream * dsilu_f32(pre_activation);
        du.push(du_t);
        *grads.db += du_t;
        for (dw_tap, x_tap) in grads.dw.iter_mut().zip([xm3, xm2, xm1, current]) {
            *dw_tap += du_t * x_tap;
        }
        // `x[t - 3 + j]` for `j < 3 - t` is the carried-in state `state[t + j]`.
        for (ds_slot, &w_tap) in grads.d_init_state.iter_mut().skip(t).zip(&params.weight) {
            *ds_slot += du_t * w_tap;
        }
        history = [xm2, xm1, current];
    }
    // `dx[t] = sum_{i < 4} du[t + i] * w[3 - i]`; zero padding drops the terms past the end.
    du.extend_from_slice(&[0.0_f32; SHORT_CONV_STATE_LEN]);
    let reversed_taps = [w3, w2, w1, w0];
    for (dx_slot, window) in grads.dx.zip(du.windows(SHORT_CONV_KERNEL_SIZE)) {
        *dx_slot = dot(window, &reversed_taps);
    }
}

/// CPU reference for `short_conv1d_backward`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if any buffer length mismatches `spec`.
pub fn short_conv1d_backward_cpu(
    x: &[f32],
    init_state: &[f32],
    weight: &[f32],
    bias: &[f32],
    dy: &[f32],
    spec: ShortConv1dBackwardSpec,
) -> Result<ShortConv1dBackwardGrads> {
    const KERNEL: &str = "short_conv1d_backward_cpu";
    let channels = spec.channels;
    let tokens_len = spec.seq_len * channels;
    let x = checked_prefix(x, tokens_len, KERNEL)?;
    let dy = checked_prefix(dy, tokens_len, KERNEL)?;
    let init_state = checked_prefix(init_state, channels * SHORT_CONV_STATE_LEN, KERNEL)?;
    let weight = checked_prefix(weight, channels * SHORT_CONV_KERNEL_SIZE, KERNEL)?;
    let bias = checked_prefix(bias, channels, KERNEL)?;

    let mut dx = vec![0.0_f32; tokens_len];
    let mut dw = vec![0.0_f32; channels * SHORT_CONV_KERNEL_SIZE];
    let mut db = vec![0.0_f32; channels];
    let mut d_init_state = vec![0.0_f32; channels * SHORT_CONV_STATE_LEN];

    let (weight_tap_grads, _) = dw.as_chunks_mut::<SHORT_CONV_KERNEL_SIZE>();
    let (state_tap_grads, _) = d_init_state.as_chunks_mut::<SHORT_CONV_STATE_LEN>();
    let channel_grads = weight_tap_grads
        .iter_mut()
        .zip(state_tap_grads)
        .zip(&mut db);
    let channel_params = short_conv_channels(init_state, weight, bias);
    for (channel, (params, ((weight_taps, state_taps), bias_slot))) in
        channel_params.zip(channel_grads).enumerate()
    {
        let inputs = x
            .iter()
            .skip(channel)
            .step_by(channels)
            .zip(dy.iter().skip(channel).step_by(channels))
            .map(|(&current, &upstream)| (current, upstream));
        let grads = ShortConvChannelGrads {
            dx: dx.iter_mut().skip(channel).step_by(channels),
            dw: weight_taps,
            db: bias_slot,
            d_init_state: state_taps,
        };
        short_conv_channel_backward(params, inputs, grads);
    }

    Ok(ShortConv1dBackwardGrads {
        dx,
        dw,
        db,
        d_init_state,
    })
}

/// GPU implementation of `short_conv1d_backward`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if any buffer is shorter than `spec` requires and
/// [`Error::Compute`] if GPU execution fails.
pub fn short_conv1d_backward_gpu(
    device: &Arc<dyn ComputeDevice>,
    x: &[f32],
    init_state: &[f32],
    weight: &[f32],
    bias: &[f32],
    dy: &[f32],
    spec: ShortConv1dBackwardSpec,
) -> Result<ShortConv1dBackwardGrads> {
    const KERNEL: &str = "short_conv1d_backward_gpu";
    let kernel = compile_wave2_kernel(
        device.as_ref(),
        ID_SHORT_CONV1D_BACKWARD,
        ENTRY_SHORT_CONV1D_BACKWARD,
    )?;
    let channels = spec.channels;
    let tokens_len = spec.seq_len * channels;
    let state_len = channels * SHORT_CONV_STATE_LEN;

    let x_gpu = gpu_from_f32(device, checked_prefix(x, tokens_len, KERNEL)?)?;
    let state_gpu = gpu_from_f32(device, checked_prefix(init_state, state_len, KERNEL)?)?;
    let weight_gpu = gpu_from_f32(
        device,
        checked_prefix(weight, channels * SHORT_CONV_KERNEL_SIZE, KERNEL)?,
    )?;
    let bias_gpu = gpu_from_f32(device, checked_prefix(bias, channels, KERNEL)?)?;
    // The kernel reads `dy` from this buffer and overwrites it with `dx`.
    let input_grad_gpu = gpu_from_f32(device, checked_prefix(dy, tokens_len, KERNEL)?)?;
    let weight_grad_gpu = gpu_zeros_f32(device, channels * SHORT_CONV_KERNEL_SIZE)?;
    // `db ‖ d_init_state ‖ du scratch` share one binding slot.
    let bias_state_grad_gpu = gpu_zeros_f32(device, channels + state_len + tokens_len)?;
    let dummy_words = gpu_zeros_u32(device, 1)?;

    let seq_u32 = dim_u32(spec.seq_len, KERNEL)?;
    let channels_u32 = dim_u32(channels, KERNEL)?;

    let params = Wave2BackwardParams {
        seq_len: seq_u32,
        num_heads: channels_u32,
        aux_dim0: 0,
        aux_dim1: 0,
        scale: 1.0,
        softcap: 0.0,
        flags: 0,
        sliding_window: 0,
    };

    dispatch_kernel_sync(
        device.as_ref(),
        kernel.as_ref(),
        Dispatch::linear(channels_u32.div_ceil(BACKWARD_WAVE2_WORKGROUP_SIZE)),
        &[
            &x_gpu,
            &state_gpu,
            &weight_gpu,
            &bias_gpu,
            &dummy_words,
            &input_grad_gpu,
            &weight_grad_gpu,
            &bias_state_grad_gpu,
        ],
        &params,
    )?;

    let bias_state_grads = bias_state_grad_gpu.read_f32()?;
    let (db, d_init_state) = split_readback(&bias_state_grads, channels, state_len, KERNEL)?;

    Ok(ShortConv1dBackwardGrads {
        dx: input_grad_gpu.read_f32()?,
        dw: weight_grad_gpu.read_f32()?,
        db,
        d_init_state,
    })
}

// ============================================================================
// 5. MoE Top-K Router Backward (`router_topk_backward`, straight-through, experts frozen)
// ============================================================================

/// Routing gate normalization mode for `router_topk_backward`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouterTopkMode {
    /// Normalized softmax over the selected top-$k$ expert logits (`Qwen3` / `Mixtral`).
    NormalizedSoftmax,
    /// Scaled sigmoid over the selected top-$k$ expert logits (`Bailing` / `DeepSeek-V3`).
    ScaledSigmoid,
}

/// Specification for `router_topk_backward`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RouterTopkBackwardSpec {
    /// Sequence length ($L$).
    pub seq_len: usize,
    /// Total number of routed experts ($E$).
    pub num_experts: usize,
    /// Number of active selected experts per token ($k$).
    pub top_k: usize,
    /// Hidden dimension of expert outputs ($D$).
    pub hidden_dim: usize,
    /// Routing scale factor (`routed_scaling`).
    pub routed_scaling: f32,
    /// Gate mode (`NormalizedSoftmax` or `ScaledSigmoid`).
    pub mode: RouterTopkMode,
}

impl RouterTopkBackwardSpec {
    /// Combine weights `w_m` of the selected experts given their logits `z_m`.
    fn gate_weights(self, selected_logits: &[f32]) -> Vec<f32> {
        match self.mode {
            RouterTopkMode::ScaledSigmoid => selected_logits
                .iter()
                .map(|&logit| self.routed_scaling * sigmoid_f32(logit))
                .collect(),
            RouterTopkMode::NormalizedSoftmax => {
                let mut probs = selected_logits.to_vec();
                softmax_in_place(&mut probs);
                for prob in &mut probs {
                    *prob *= self.routed_scaling;
                }
                probs
            }
        }
    }
}

/// Position of the selected expert inside one logits row.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if `expert` is not below `num_experts`.
fn expert_index(expert: u32, num_experts: usize, kernel: &str) -> Result<usize> {
    let index = usize::try_from(expert).map_err(|err| {
        Error::InvalidShape(format!(
            "{kernel}: selected expert {expert} does not fit in usize: {err}"
        ))
    })?;
    if index < num_experts {
        Ok(index)
    } else {
        Err(Error::InvalidShape(format!(
            "{kernel}: selected expert {expert} is out of range for {num_experts} experts"
        )))
    }
}

/// CPU forward helper for MoE top-$k$ combine with frozen expert outputs:
/// `y_t = sum_{m=0..k-1} w_{t, m}(z_t) * E_{t, m}`.
///
/// Selected indices outside `0..num_experts` are logged and contribute nothing; rows missing from
/// undersized inputs are left at zero.
#[must_use]
pub fn router_topk_forward_cpu(
    router_logits: &[f32],
    selected_indices: &[u32],
    expert_outputs: &[f32],
    spec: RouterTopkBackwardSpec,
) -> Vec<f32> {
    const KERNEL: &str = "router_topk_forward_cpu";
    let mut out = vec![0.0_f32; spec.seq_len * spec.hidden_dim];
    let combine_len = spec.top_k * spec.hidden_dim;
    if spec.num_experts == 0 || spec.top_k == 0 || spec.hidden_dim == 0 {
        return out;
    }
    let tokens = router_logits
        .chunks_exact(spec.num_experts)
        .zip(selected_indices.chunks_exact(spec.top_k))
        .zip(expert_outputs.chunks_exact(combine_len))
        .zip(out.chunks_exact_mut(spec.hidden_dim));
    for (((logits_row, selected), expert_row), out_row) in tokens {
        let (selected_logits, selected_outputs): (Vec<f32>, Vec<&[f32]>) = selected
            .iter()
            .zip(expert_row.chunks_exact(spec.hidden_dim))
            .filter_map(|(&expert, expert_out)| {
                match expert_index(expert, spec.num_experts, KERNEL) {
                    Ok(index) => logits_row.get(index).map(|&logit| (logit, expert_out)),
                    Err(err) => {
                        tracing::warn!(error = %err, "skipping invalid router selection");
                        None
                    }
                }
            })
            .unzip();
        let weights = spec.gate_weights(&selected_logits);
        for (&weight, expert_out) in weights.iter().zip(selected_outputs) {
            for (dst, &value) in out_row.iter_mut().zip(expert_out) {
                *dst += weight * value;
            }
        }
    }
    out
}

/// CPU reference for `router_topk_backward`: computes `d_router_logits` (`[seq_len, num_experts]`)
/// with straight-through / active gate differentiation while keeping experts frozen.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if any buffer length mismatches `spec` or a selected expert
/// index is out of range.
pub fn router_topk_backward_cpu(
    router_logits: &[f32],
    selected_indices: &[u32],
    expert_outputs: &[f32],
    dy: &[f32],
    spec: RouterTopkBackwardSpec,
) -> Result<Vec<f32>> {
    const KERNEL: &str = "router_topk_backward_cpu";
    let logits_len = spec.seq_len * spec.num_experts;
    let combine_len = spec.top_k * spec.hidden_dim;
    let router_logits = checked_prefix(router_logits, logits_len, KERNEL)?;
    let selected_indices = checked_prefix(selected_indices, spec.seq_len * spec.top_k, KERNEL)?;
    let expert_outputs = checked_prefix(expert_outputs, spec.seq_len * combine_len, KERNEL)?;
    let dy = checked_prefix(dy, spec.seq_len * spec.hidden_dim, KERNEL)?;

    let mut d_logits = vec![0.0_f32; logits_len];
    if spec.num_experts == 0 || spec.top_k == 0 || spec.hidden_dim == 0 {
        return Ok(d_logits);
    }
    let tokens = router_logits
        .chunks_exact(spec.num_experts)
        .zip(selected_indices.chunks_exact(spec.top_k))
        .zip(expert_outputs.chunks_exact(combine_len))
        .zip(dy.chunks_exact(spec.hidden_dim))
        .zip(d_logits.chunks_exact_mut(spec.num_experts));
    for ((((logits_row, selected), expert_row), dy_row), d_logits_row) in tokens {
        let indices = selected
            .iter()
            .map(|&expert| expert_index(expert, spec.num_experts, KERNEL))
            .collect::<Result<Vec<usize>>>()?;
        let selected_logits = indices
            .iter()
            .map(|&index| {
                logits_row
                    .get(index)
                    .copied()
                    .ok_or_else(|| lookup_error(KERNEL))
            })
            .collect::<Result<Vec<f32>>>()?;
        let d_weights: Vec<f32> = expert_row
            .chunks_exact(spec.hidden_dim)
            .map(|expert_out| dot(dy_row, expert_out))
            .collect();

        let d_selected: Vec<f32> = match spec.mode {
            RouterTopkMode::ScaledSigmoid => selected_logits
                .iter()
                .zip(&d_weights)
                .map(|(&logit, &d_weight)| {
                    let sig = sigmoid_f32(logit);
                    d_weight * spec.routed_scaling * sig * (1.0 - sig)
                })
                .collect(),
            RouterTopkMode::NormalizedSoftmax => {
                let mut probs = selected_logits;
                softmax_in_place(&mut probs);
                let sum_w_dw = dot(&probs, &d_weights);
                probs
                    .iter()
                    .zip(&d_weights)
                    .map(|(&prob, &d_weight)| spec.routed_scaling * prob * (d_weight - sum_w_dw))
                    .collect()
            }
        };
        for (&index, &d_logit) in indices.iter().zip(&d_selected) {
            *d_logits_row
                .get_mut(index)
                .ok_or_else(|| lookup_error(KERNEL))? = d_logit;
        }
    }
    Ok(d_logits)
}

/// Error for a validated expert index that still misses its row (cannot happen for equal-length rows).
fn lookup_error(kernel: &str) -> Error {
    Error::InvalidShape(format!(
        "{kernel}: expert index exceeds the logits row length"
    ))
}

/// GPU implementation of `router_topk_backward`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if any buffer is shorter than `spec` requires and
/// [`Error::Compute`] if GPU execution fails.
pub fn router_topk_backward_gpu(
    device: &Arc<dyn ComputeDevice>,
    router_logits: &[f32],
    selected_indices: &[u32],
    expert_outputs: &[f32],
    dy: &[f32],
    spec: RouterTopkBackwardSpec,
) -> Result<Vec<f32>> {
    const KERNEL: &str = "router_topk_backward_gpu";
    let kernel = compile_wave2_kernel(
        device.as_ref(),
        ID_ROUTER_TOPK_BACKWARD,
        ENTRY_ROUTER_TOPK_BACKWARD,
    )?;
    let logits_len = spec.seq_len * spec.num_experts;
    let logits_gpu = gpu_from_f32(device, checked_prefix(router_logits, logits_len, KERNEL)?)?;
    let expert_out_gpu = gpu_from_f32(
        device,
        checked_prefix(
            expert_outputs,
            spec.seq_len * spec.top_k * spec.hidden_dim,
            KERNEL,
        )?,
    )?;
    let upstream_gpu = gpu_from_f32(
        device,
        checked_prefix(dy, spec.seq_len * spec.hidden_dim, KERNEL)?,
    )?;
    let selected_gpu = gpu_from_u32(
        device,
        checked_prefix(selected_indices, spec.seq_len * spec.top_k, KERNEL)?,
    )?;
    let logits_grad_gpu = gpu_zeros_f32(device, logits_len)?;
    let dummy_floats = gpu_zeros_f32(device, 1)?;

    let seq_u32 = dim_u32(spec.seq_len, KERNEL)?;
    let experts_u32 = dim_u32(spec.num_experts, KERNEL)?;
    let top_k_u32 = dim_u32(spec.top_k, KERNEL)?;
    let hidden_u32 = dim_u32(spec.hidden_dim, KERNEL)?;

    let params = Wave2BackwardParams {
        seq_len: seq_u32,
        num_heads: experts_u32,
        aux_dim0: top_k_u32,
        aux_dim1: hidden_u32,
        scale: spec.routed_scaling,
        softcap: 0.0,
        flags: u32::from(matches!(spec.mode, RouterTopkMode::ScaledSigmoid)),
        sliding_window: 0,
    };

    dispatch_kernel_sync(
        device.as_ref(),
        kernel.as_ref(),
        Dispatch::linear(seq_u32.div_ceil(BACKWARD_WAVE2_WORKGROUP_SIZE)),
        &[
            &logits_gpu,
            &expert_out_gpu,
            &upstream_gpu,
            &dummy_floats,
            &selected_gpu,
            &logits_grad_gpu,
            &dummy_floats,
            &dummy_floats,
        ],
        &params,
    )?;

    logits_grad_gpu.read_f32()
}
