//! Low-level math, causal short-convolution rings, `F32` shared relative-bias attention,
//! cross-pass depth `mix` / gated `control`, and zero-allocation quantized dot-product kernels for
//! [`super::InklingGgufRunner`].

use std::thread::{self, ScopedJoinHandle};

use flm_common::{Error, Result, sampling::f64_to_f32_lossy};
use flm_quant::{bf16_bits_to_f32, dot_nvfp4_f32, f16_bits_to_f32, gguf_blocks::vec_dot_gguf};
use flm_safetensors::GgufTensorType;
use flm_simd::dot_f32;

use super::{
    InklingConvSlotSnapshot,
    spine::{AttnInputNorms, LoopController, LoopControllerLayer, PhysicalSpineLayer},
};
use crate::{
    arch::inkling::InklingLoopConfig,
    modules::looped_core::{
        attn_rel::{apply_l2_clip_inplace, rms_norm_no_gamma_inplace},
        cartridge_bridge::LoopedF32KvLayer,
        kv_f32::{
            ONE_F32, ONE_F64, ONE_USIZE, ZERO_F32, ZERO_F64, ZERO_USIZE, arg_err, checked_mul,
            head_slice, head_slice_mut, normalize_softmax_logits, shape_err, sink_for_head,
        },
        moe::rms_norm_weighted,
    },
};

pub(super) const MIX_CTRL_RMS_NORM_EPS: f64 = 1.0e-6;
pub(super) const MIN_CONV_KERNEL_SIZE: usize = 2;
pub(super) const SINGLE_QUERY_COUNT: usize = 1;
pub(super) const GLOBAL_ATTN_RES_QUERIES: usize = 3;
pub(super) const ATTN_STREAM_COUNT: usize = 3;
pub(super) const LOOP_CTRL_COUNT: usize = 4;
pub(super) const LOOP_CTRL_Q: usize = 0;
pub(super) const LOOP_CTRL_K: usize = 1;
pub(super) const LOOP_CTRL_V: usize = 2;
pub(super) const LOOP_CTRL_FFN: usize = 3;
pub(super) const TWO_USIZE: usize = 2;

const MATVEC_MIN_PARALLEL_ROWS: usize = 512;
const STATIC_CONV_BRANCH_MULT: usize = 1;
const DYNAMIC_CONV_BRANCH_MULT: usize = 2;
const HALF_BYTES: usize = 2;
const F32_BYTES: usize = size_of::<f32>();
const Q8_0_BLOCK_ELEMS: usize = 32;
const Q8_0_SCALE_BYTES: usize = 2;
const Q8_0_BLOCK_BYTES: usize = 34;

pub(super) const ERR_INVALID_CONV_KERNEL: &str = "Inkling shortconv kernel size must be >= 2";
pub(super) const ERR_QUANT_ROW_BOUNDS: &str = "quantized row byte length or alignment mismatch";
pub(super) const ERR_WORKER_PANIC: &str = "InklingGgufRunner scoped worker thread panicked";
const ERR_UNSUPPORTED_QUANT_DTYPE: &str = "unsupported GGUF dtype for quantized dot product";

#[derive(Clone, Copy)]
pub(super) struct CrossPassInput<'a> {
    pub(super) messages: &'a [f32],
    pub(super) loop_w: &'a LoopControllerLayer,
}

#[derive(Clone, Copy)]
pub(super) struct DynamicConvTaps<'a> {
    pub(super) taps: &'a [f32],
    pub(super) n_head_kv: usize,
    pub(super) head_dim: usize,
}

#[derive(Clone, Copy)]
pub(super) struct F32AttentionInputs<'a> {
    pub(super) query_pos: usize,
    pub(super) q: &'a [f32],
    pub(super) r: &'a [f32],
    pub(super) sinks: &'a [f32],
}

#[derive(Debug, Clone)]
pub(super) struct ConvRing {
    channels: usize,
    history_len: usize,
    ring: Vec<f32>,
    write_slot: usize,
}

impl ConvRing {
    fn new(channels: usize, kernel_size: usize) -> Result<Self> {
        if channels == ZERO_USIZE || kernel_size < MIN_CONV_KERNEL_SIZE {
            return Err(shape_err(format!(
                "{ERR_INVALID_CONV_KERNEL}: channels={channels}, kernel_size={kernel_size}"
            )));
        }
        let history_len = kernel_size - ONE_USIZE;
        let len = checked_mul(history_len, channels, "conv ring len")?;
        Ok(Self {
            channels,
            history_len,
            ring: vec![ZERO_F32; len],
            write_slot: ZERO_USIZE,
        })
    }

    fn reset(&mut self) {
        self.ring.fill(ZERO_F32);
        self.write_slot = ZERO_USIZE;
    }

    fn frame_at_age(&self, age: usize) -> Result<&[f32]> {
        let slot = (self.write_slot + age).rem_euclid(self.history_len);
        let start = checked_mul(slot, self.channels, "conv ring age offset")?;
        self.ring
            .get(start..start + self.channels)
            .ok_or_else(|| shape_err("conv ring age slice OOB".to_owned()))
    }

    fn push_raw(&mut self, cur: &[f32]) -> Result<()> {
        let start = checked_mul(self.write_slot, self.channels, "conv ring write offset")?;
        let dst = self
            .ring
            .get_mut(start..start + self.channels)
            .ok_or_else(|| shape_err("conv ring write slice OOB".to_owned()))?;
        dst.copy_from_slice(cur);
        self.write_slot = (self.write_slot + ONE_USIZE).rem_euclid(self.history_len);
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(self.ring.len());
        for age in ZERO_USIZE..self.history_len {
            out.extend_from_slice(self.frame_at_age(age)?);
        }
        Ok(out)
    }

    fn restore(&mut self, chronological: &[f32]) -> Result<()> {
        if chronological.len() != self.ring.len() {
            return Err(shape_err(format!(
                "conv ring restore len {} != expected {}",
                chronological.len(),
                self.ring.len()
            )));
        }
        self.ring.copy_from_slice(chronological);
        self.write_slot = ZERO_USIZE;
        Ok(())
    }

    pub(super) fn step_convolve(
        &mut self,
        cur: &[f32],
        static_weight: &[f32],
        dynamic: Option<DynamicConvTaps<'_>>,
        out: &mut [f32],
    ) -> Result<()> {
        let n_conv = self.history_len + ONE_USIZE;
        let expected_w = checked_mul(self.channels, n_conv, "conv static_weight")?;
        if cur.len() != self.channels
            || out.len() != self.channels
            || static_weight.len() != expected_w
        {
            return Err(shape_err(format!(
                "conv step shape mismatch: channels={}, n_conv={n_conv}, cur={}, out={}, w={}",
                self.channels,
                cur.len(),
                out.len(),
                static_weight.len()
            )));
        }
        let curr_tap = self.history_len;
        for ((dst, &cv), w_row) in out
            .iter_mut()
            .zip(cur.iter())
            .zip(static_weight.chunks_exact(n_conv))
        {
            let wc = *w_row
                .get(curr_tap)
                .ok_or_else(|| shape_err("conv static current tap OOB".to_owned()))?;
            *dst = cv * wc;
        }
        for age in ZERO_USIZE..self.history_len {
            let past = self.frame_at_age(age)?;
            for ((dst, &pv), w_row) in out
                .iter_mut()
                .zip(past.iter())
                .zip(static_weight.chunks_exact(n_conv))
            {
                let wp = *w_row
                    .get(age)
                    .ok_or_else(|| shape_err("conv static past tap OOB".to_owned()))?;
                *dst += pv * wp;
            }
        }
        if let Some(dyn_cfg) = dynamic {
            let expected_dyn = checked_mul(dyn_cfg.n_head_kv, n_conv, "conv dynamic taps")?;
            let expected_ch = checked_mul(dyn_cfg.n_head_kv, dyn_cfg.head_dim, "conv dyn ch")?;
            if dyn_cfg.taps.len() != expected_dyn || self.channels != expected_ch {
                return Err(shape_err("conv dynamic tap shape mismatch".to_owned()));
            }
            for lag in ZERO_USIZE..n_conv {
                let x_idx = self.history_len - lag;
                let frame = if x_idx == self.history_len {
                    cur
                } else {
                    self.frame_at_age(x_idx)?
                };
                for h in ZERO_USIZE..dyn_cfg.n_head_kv {
                    let tap = *dyn_cfg
                        .taps
                        .get(h * n_conv + lag)
                        .ok_or_else(|| shape_err("conv dynamic tap OOB".to_owned()))?;
                    let h_start = h * dyn_cfg.head_dim;
                    let h_end = h_start + dyn_cfg.head_dim;
                    let src_h = frame
                        .get(h_start..h_end)
                        .ok_or_else(|| shape_err("conv dynamic frame head OOB".to_owned()))?;
                    let dst_h = out
                        .get_mut(h_start..h_end)
                        .ok_or_else(|| shape_err("conv dynamic out head OOB".to_owned()))?;
                    for (dst, &fv) in dst_h.iter_mut().zip(src_h.iter()) {
                        *dst += fv * tap;
                    }
                }
            }
        }
        let branch_mult = if dynamic.is_some() {
            DYNAMIC_CONV_BRANCH_MULT
        } else {
            STATIC_CONV_BRANCH_MULT
        };
        let denom_u32 = u32::try_from(branch_mult * n_conv + ONE_USIZE)
            .map_err(|err| shape_err(format!("conv scale denom exceeds u32: {err}")))?;
        let inv_scale = f64_to_f32_lossy(ONE_F64 / f64::from(denom_u32).sqrt(), ONE_F32);
        for (dst, &cv) in out.iter_mut().zip(cur.iter()) {
            *dst = (cv + *dst) * inv_scale;
        }
        self.push_raw(cur)
    }
}

#[derive(Debug, Clone)]
pub(super) struct ConvSlotHistory {
    pub(super) key: ConvRing,
    pub(super) value: ConvRing,
    pub(super) attn_post: ConvRing,
    pub(super) ffn_post: ConvRing,
}

impl ConvSlotHistory {
    pub(super) fn new(kv_dim: usize, hidden_size: usize, kernel_size: usize) -> Result<Self> {
        Ok(Self {
            key: ConvRing::new(kv_dim, kernel_size)?,
            value: ConvRing::new(kv_dim, kernel_size)?,
            attn_post: ConvRing::new(hidden_size, kernel_size)?,
            ffn_post: ConvRing::new(hidden_size, kernel_size)?,
        })
    }

    pub(super) fn reset(&mut self) {
        self.key.reset();
        self.value.reset();
        self.attn_post.reset();
        self.ffn_post.reset();
    }

    pub(super) fn snapshot(&self) -> Result<InklingConvSlotSnapshot> {
        Ok(InklingConvSlotSnapshot {
            k_conv: self.key.snapshot()?,
            v_conv: self.value.snapshot()?,
            attn_post_conv: self.attn_post.snapshot()?,
            ffn_post_conv: self.ffn_post.snapshot()?,
        })
    }

    pub(super) fn restore(&mut self, snap: &InklingConvSlotSnapshot) -> Result<()> {
        self.key.restore(&snap.k_conv)?;
        self.value.restore(&snap.v_conv)?;
        self.attn_post.restore(&snap.attn_post_conv)?;
        self.ffn_post.restore(&snap.ffn_post_conv)
    }
}

pub(super) fn prepare_attn_inputs(
    layer: &PhysicalSpineLayer,
    blocks: &[Vec<f32>],
    cur: &[f32],
    cross: Option<CrossPassInput<'_>>,
    hidden_size: usize,
    eps: f64,
) -> Result<[Vec<f32>; ATTN_STREAM_COUNT]> {
    let mut inputs = match &layer.attn_res_query {
        None => [cur.to_vec(), cur.to_vec(), cur.to_vec()],
        Some(query) if layer.is_swa => {
            let mixed = mix_states(blocks, cur, query, SINGLE_QUERY_COUNT, hidden_size)?;
            [mixed.clone(), mixed.clone(), mixed]
        }
        Some(query) => {
            let mixed = mix_states(blocks, cur, query, GLOBAL_ATTN_RES_QUERIES, hidden_size)?;
            [
                query_row(&mixed, LOOP_CTRL_Q, hidden_size)?.to_vec(),
                query_row(&mixed, LOOP_CTRL_K, hidden_size)?.to_vec(),
                query_row(&mixed, LOOP_CTRL_V, hidden_size)?.to_vec(),
            ]
        }
    };

    if let Some(cp) = cross {
        for (j, slot) in inputs.iter_mut().enumerate() {
            let msg = query_row(cp.messages, j, hidden_size)?;
            let ctrl = cp
                .loop_w
                .ctrls
                .get(j)
                .ok_or_else(|| shape_err("attention loop controller OOB".to_owned()))?;
            *slot = apply_control(slot, msg, ctrl, hidden_size)?;
        }
    }

    match &layer.attn_input_norms {
        AttnInputNorms::Swa { attn_norm } => {
            if cross.is_some() {
                for slot in &mut inputs {
                    let mut normed = vec![ZERO_F32; hidden_size];
                    rms_norm_weighted(slot, attn_norm, eps, &mut normed)?;
                    *slot = normed;
                }
            } else {
                let mut normed = vec![ZERO_F32; hidden_size];
                let [q_in, k_in, v_in] = &mut inputs;
                rms_norm_weighted(q_in, attn_norm, eps, &mut normed)?;
                k_in.clone_from(&normed);
                v_in.clone_from(&normed);
                *q_in = normed;
            }
        }
        AttnInputNorms::Global {
            q_inp_norm,
            k_inp_norm,
            v_inp_norm,
            ..
        } => {
            let [q_in, k_in, v_in] = &mut inputs;
            let mut qn = vec![ZERO_F32; hidden_size];
            let mut kn = vec![ZERO_F32; hidden_size];
            let mut vn = vec![ZERO_F32; hidden_size];
            rms_norm_weighted(q_in, q_inp_norm, eps, &mut qn)?;
            rms_norm_weighted(k_in, k_inp_norm, eps, &mut kn)?;
            rms_norm_weighted(v_in, v_inp_norm, eps, &mut vn)?;
            *q_in = qn;
            *k_in = kn;
            *v_in = vn;
        }
    }

    Ok(inputs)
}

pub(super) fn attend_f32_shared_rel_bias(
    kv_layer: &LoopedF32KvLayer,
    layer: &PhysicalSpineLayer,
    cfg: &InklingLoopConfig,
    inputs: F32AttentionInputs<'_>,
    out: &mut [f32],
) -> Result<()> {
    let F32AttentionInputs {
        query_pos,
        q,
        r,
        sinks,
    } = inputs;
    let end_exclusive = query_pos + ONE_USIZE;
    let start_pos = if layer.is_swa {
        match cfg.sliding_window_size {
            Some(win) => end_exclusive.saturating_sub(win),
            None => ZERO_USIZE,
        }
    } else {
        ZERO_USIZE
    };
    let hd_u32 = u32::try_from(layer.head_dim)
        .map_err(|err| shape_err(format!("head_dim exceeds u32: {err}")))?;
    let inv_sqrt_d = f64_to_f32_lossy(ONE_F64 / f64::from(hd_u32).sqrt(), ONE_F32);
    let group_size = layer.q_heads.div_euclid(layer.kv_heads);
    let row_dim = checked_mul(layer.kv_heads, layer.head_dim, "f32 kv row_dim")?;
    let keys = kv_layer.keys();
    let values = kv_layer.values();
    let d_rel = cfg.d_rel;
    let rel_extent = cfg.rel_extent;
    let mut logits = Vec::with_capacity(end_exclusive - start_pos);

    for qh in ZERO_USIZE..layer.q_heads {
        let kvh = qh.div_euclid(group_size);
        let q_head = head_slice(q, qh, layer.head_dim, "q")?;
        let r_head = head_slice(r, qh, d_rel, "r")?;
        let out_head = head_slice_mut(out, qh, layer.head_dim, "attn_ctx")?;
        logits.clear();
        let mut max_logit = sink_for_head(Some(sinks), qh)?;
        for key_pos in start_pos..end_exclusive {
            let k_base = key_pos * row_dim + kvh * layer.head_dim;
            let k_head = keys
                .get(k_base..k_base + layer.head_dim)
                .ok_or_else(|| shape_err("f32 key slice OOB".to_owned()))?;
            let qk = dot_f32(q_head, k_head);
            let dist = query_pos - key_pos;
            let rb = if dist < rel_extent {
                let rb_start = dist * d_rel;
                let rb_row = layer
                    .attn_rel_bias
                    .get(rb_start..rb_start + d_rel)
                    .ok_or_else(|| shape_err("attn_rel_bias row OOB".to_owned()))?;
                dot_f32(r_head, rb_row)
            } else {
                ZERO_F32
            };
            let score = qk * inv_sqrt_d + rb;
            if score > max_logit {
                max_logit = score;
            }
            logits.push(score);
        }
        let inv_denom = normalize_softmax_logits(&mut logits, Some(sinks), qh, max_logit)?;
        out_head.fill(ZERO_F32);
        for (offset, &unnorm) in logits.iter().enumerate() {
            let prob = unnorm * inv_denom;
            let v_base = (start_pos + offset) * row_dim + kvh * layer.head_dim;
            let v_head = values
                .get(v_base..v_base + layer.head_dim)
                .ok_or_else(|| shape_err("f32 value slice OOB".to_owned()))?;
            for (dst, &vv) in out_head.iter_mut().zip(v_head.iter()) {
                *dst += prob * vv;
            }
        }
    }
    Ok(())
}

pub(super) fn mix_states(
    blocks: &[Vec<f32>],
    cur: &[f32],
    query: &[f32],
    n_queries: usize,
    hidden_size: usize,
) -> Result<Vec<f32>> {
    let expected_q = checked_mul(n_queries, hidden_size, "mix query")?;
    if cur.len() != hidden_size || query.len() != expected_q {
        return Err(shape_err(format!(
            "mix shape mismatch: cur={}, query={}, expected ({hidden_size}, {expected_q})",
            cur.len(),
            query.len()
        )));
    }
    let mut states = Vec::with_capacity(blocks.len() + ONE_USIZE);
    for blk in blocks.iter().rev() {
        let mut normed = blk.clone();
        rms_norm_no_gamma_inplace(&mut normed, MIX_CTRL_RMS_NORM_EPS)?;
        states.push(normed);
    }
    let mut cur_normed = cur.to_vec();
    rms_norm_no_gamma_inplace(&mut cur_normed, MIX_CTRL_RMS_NORM_EPS)?;
    states.push(cur_normed);

    let h_u32 = u32::try_from(hidden_size)
        .map_err(|err| shape_err(format!("hidden_size exceeds u32: {err}")))?;
    let inv_sqrt_d = f64_to_f32_lossy(ONE_F64 / f64::from(h_u32).sqrt(), ONE_F32);
    let mut out = vec![ZERO_F32; expected_q];
    let mut scores = vec![ZERO_F32; states.len()];
    let mut weights = vec![ZERO_F64; states.len()];

    for (q_row, out_row) in query
        .chunks_exact(hidden_size)
        .zip(out.chunks_exact_mut(hidden_size))
    {
        let mut max_s = f32::NEG_INFINITY;
        for (state_vec, score_slot) in states.iter().zip(scores.iter_mut()) {
            let s = dot_f32(q_row, state_vec) * inv_sqrt_d;
            if s > max_s {
                max_s = s;
            }
            *score_slot = s;
        }
        let mut denom = ZERO_F64;
        for (&s, w_slot) in scores.iter().zip(weights.iter_mut()) {
            let ew = f64::from(s - max_s).exp();
            denom += ew;
            *w_slot = ew;
        }
        let inv_denom = ONE_F64 / denom.max(f64::MIN_POSITIVE);
        for (state_vec, &ew) in states.iter().zip(weights.iter()) {
            let wf = f64_to_f32_lossy(ew * inv_denom, ZERO_F32);
            for (dst, &sv) in out_row.iter_mut().zip(state_vec.iter()) {
                *dst += wf * sv;
            }
        }
    }
    Ok(out)
}

pub(super) fn apply_control(
    x: &[f32],
    msg: &[f32],
    ctrl: &LoopController,
    hidden_size: usize,
) -> Result<Vec<f32>> {
    let two_h = checked_mul(TWO_USIZE, hidden_size, "control gate_in")?;
    let mut gate_in = vec![ZERO_F32; two_h];
    let (left, right) = gate_in.split_at_mut(hidden_size);
    left.copy_from_slice(x);
    right.copy_from_slice(msg);
    rms_norm_no_gamma_inplace(left, MIX_CTRL_RMS_NORM_EPS)?;
    rms_norm_no_gamma_inplace(right, MIX_CTRL_RMS_NORM_EPS)?;

    let gate_rank = ctrl.down.len().div_euclid(two_h);
    let mut g = vec![ZERO_F32; gate_rank];
    matvec_simd(&ctrl.down, &gate_in, two_h, &mut g);

    let mut gain = vec![ZERO_F32; hidden_size];
    let mut forget = vec![ZERO_F32; hidden_size];
    matvec_simd(&ctrl.gain, &g, gate_rank, &mut gain);
    matvec_simd(&ctrl.forget, &g, gate_rank, &mut forget);

    let mut out = vec![ZERO_F32; hidden_size];
    for ((((dst, &xv), &mv), &gv), &fv) in out
        .iter_mut()
        .zip(x.iter())
        .zip(msg.iter())
        .zip(gain.iter())
        .zip(forget.iter())
    {
        *dst = (xv - fv.tanh() * xv) + gv.tanh() * mv;
    }
    Ok(out)
}

pub(super) fn apply_scaled_l2_clip(
    x: &mut [f32],
    scale_opt: Option<&[f32]>,
    head_width: usize,
    threshold_opt: Option<f32>,
) -> Result<()> {
    if let Some(scale) = scale_opt {
        if scale.len() != x.len() {
            return Err(shape_err(format!(
                "clip scale len {} != tensor len {}",
                scale.len(),
                x.len()
            )));
        }
        for (dst, &sv) in x.iter_mut().zip(scale.iter()) {
            *dst *= sv;
        }
    }
    if let Some(threshold) = threshold_opt {
        for head in x.chunks_exact_mut(head_width) {
            apply_l2_clip_inplace(head, threshold)?;
        }
    }
    Ok(())
}

pub(in crate::modules::looped_core) fn compute_global_tau(
    pos: usize,
    floor: usize,
    alpha: f32,
) -> Result<f32> {
    if floor == ZERO_USIZE {
        return Err(arg_err("log_scaling_n_floor must be > 0".to_owned()));
    }
    let pos_plus_one = pos
        .checked_add(ONE_USIZE)
        .ok_or_else(|| shape_err("position + 1 overflow".to_owned()))?;
    let p_u32 = u32::try_from(pos_plus_one)
        .map_err(|err| arg_err(format!("position exceeds u32: {err}")))?;
    let f_u32 =
        u32::try_from(floor).map_err(|err| arg_err(format!("log floor exceeds u32: {err}")))?;
    let ratio = (f64::from(p_u32) / f64::from(f_u32)).max(ONE_F64);
    Ok(f64_to_f32_lossy(
        ONE_F64 + f64::from(alpha) * ratio.ln(),
        ONE_F32,
    ))
}

pub(super) fn query_row(buf: &[f32], row_idx: usize, width: usize) -> Result<&[f32]> {
    let start = checked_mul(row_idx, width, "query_row")?;
    buf.get(start..start + width)
        .ok_or_else(|| shape_err(format!("query row {row_idx} OOB")))
}

pub(super) fn matvec_simd(weight: &[f32], input: &[f32], in_dim: usize, out: &mut [f32]) {
    for (row, dst) in weight.chunks_exact(in_dim).zip(out.iter_mut()) {
        *dst = dot_f32(row, input);
    }
}

pub(super) fn parallel_matvec_f32(
    weight: &[f32],
    input: &[f32],
    in_dim: usize,
    out: &mut [f32],
    worker_threads: usize,
) -> Result<()> {
    if out.len() < MATVEC_MIN_PARALLEL_ROWS || worker_threads <= ONE_USIZE {
        matvec_simd(weight, input, in_dim, out);
        return Ok(());
    }
    let chunk_rows = out.len().div_ceil(worker_threads);
    let chunk_elems = checked_mul(chunk_rows, in_dim, "parallel_matvec chunk")?;
    thread::scope(|scope| -> Result<()> {
        let mut handles: Vec<ScopedJoinHandle<'_, ()>> = Vec::with_capacity(worker_threads);
        for (w_chunk, o_chunk) in weight.chunks(chunk_elems).zip(out.chunks_mut(chunk_rows)) {
            handles.push(scope.spawn(move || matvec_simd(w_chunk, input, in_dim, o_chunk)));
        }
        for handle in handles {
            handle.join().map_err(|panic_payload| {
                Error::Tensor(format!("{ERR_WORKER_PANIC}: {panic_payload:?}"))
            })?;
        }
        Ok(())
    })
}

pub(super) fn dot_quantized_row(
    dtype: GgufTensorType,
    raw_row: &[u8],
    x: &[f32],
    nvfp4_scale: f32,
) -> Result<f32> {
    match dtype {
        GgufTensorType::Nvfp4 => Ok(dot_nvfp4_f32(raw_row, x)? * nvfp4_scale),
        GgufTensorType::Q8_0 => dot_q8_0_f32(raw_row, x),
        GgufTensorType::F32 => dot_f32_bytes(raw_row, x),
        GgufTensorType::BF16 => dot_bf16_bytes(raw_row, x),
        GgufTensorType::F16 => dot_f16_bytes(raw_row, x),
        GgufTensorType::Q5K | GgufTensorType::Q4K | GgufTensorType::Q6K => {
            vec_dot_gguf(dtype, raw_row, x)
        }
        other => Err(Error::Tensor(format!(
            "{ERR_UNSUPPORTED_QUANT_DTYPE}: {other:?}"
        ))),
    }
}

fn dot_q8_0_f32(raw_row: &[u8], x: &[f32]) -> Result<f32> {
    let (blocks, rem) = raw_row.as_chunks::<Q8_0_BLOCK_BYTES>();
    let (x_chunks, x_rem) = x.as_chunks::<Q8_0_BLOCK_ELEMS>();
    if !rem.is_empty() || !x_rem.is_empty() || blocks.len() != x_chunks.len() {
        return Err(shape_err(ERR_QUANT_ROW_BOUNDS.to_owned()));
    }
    let mut total = ZERO_F32;
    for (blk, x_blk) in blocks.iter().zip(x_chunks.iter()) {
        let (scale_bytes, qs_bytes) = blk.split_at(Q8_0_SCALE_BYTES);
        let [b0, b1] = *scale_bytes
            .first_chunk::<Q8_0_SCALE_BYTES>()
            .ok_or_else(|| shape_err(ERR_QUANT_ROW_BOUNDS.to_owned()))?;
        let scale = f16_bits_to_f32(u16::from_le_bytes([b0, b1]));
        let mut acc = ZERO_F32;
        for (&qb, &xv) in qs_bytes.iter().zip(x_blk.iter()) {
            acc += f32::from(qb.cast_signed()) * xv;
        }
        total += scale * acc;
    }
    Ok(total)
}

fn dot_f32_bytes(raw_row: &[u8], x: &[f32]) -> Result<f32> {
    let (chunks, rem) = raw_row.as_chunks::<F32_BYTES>();
    if !rem.is_empty() || chunks.len() != x.len() {
        return Err(shape_err(ERR_QUANT_ROW_BOUNDS.to_owned()));
    }
    let mut acc = ZERO_F32;
    for (&bytes, &xv) in chunks.iter().zip(x.iter()) {
        acc += f32::from_le_bytes(bytes) * xv;
    }
    Ok(acc)
}

fn dot_bf16_bytes(raw_row: &[u8], x: &[f32]) -> Result<f32> {
    let (chunks, rem) = raw_row.as_chunks::<HALF_BYTES>();
    if !rem.is_empty() || chunks.len() != x.len() {
        return Err(shape_err(ERR_QUANT_ROW_BOUNDS.to_owned()));
    }
    let mut acc = ZERO_F32;
    for (&bytes, &xv) in chunks.iter().zip(x.iter()) {
        acc += bf16_bits_to_f32(u16::from_le_bytes(bytes)) * xv;
    }
    Ok(acc)
}

fn dot_f16_bytes(raw_row: &[u8], x: &[f32]) -> Result<f32> {
    let (chunks, rem) = raw_row.as_chunks::<HALF_BYTES>();
    if !rem.is_empty() || chunks.len() != x.len() {
        return Err(shape_err(ERR_QUANT_ROW_BOUNDS.to_owned()));
    }
    let mut acc = ZERO_F32;
    for (&bytes, &xv) in chunks.iter().zip(x.iter()) {
        acc += f16_bits_to_f32(u16::from_le_bytes(bytes)) * xv;
    }
    Ok(acc)
}
