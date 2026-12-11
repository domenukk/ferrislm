//! Multi-layer dynamic-vocab two-phase Teacher $\to$ Student distillation playground
//! (`flm distil`, `L119.B.4`, `L179.D`).

mod model_io;

use std::path::{Path, PathBuf};

use flm_common::{
    LayerIdx,
    policy::DeviceProfile,
    resource_plan::{Admission, DEFAULT_JOB_HEADROOM_BYTES, DistilJobParams, DistilPhase},
};
use flm_model::ArenaPolicy;
use flm_ops::kernels::{
    backward::{
        GqaBackwardSpec, RopeBackwardSpec, attention_gqa_backward_cpu,
        attention_gqa_forward_causal_cpu, rmsnorm_backward_cpu, rope_backward_cpu,
        swiglu_backward_cpu,
    },
    elementwise::{add_cpu, swiglu_cpu},
    norm::rmsnorm_cpu,
    rope::{ROTARY_DIM, RopeLayout, compute_inv_freq_standard, rope_cpu_with_freqs},
};
use model_io::{
    DEFAULT_SCRATCH_STUDENT_LAYERS, DISTIL_RMS_EPS, probe_checkpoint_dims,
    student_total_param_count, synthetic_plan_summary,
};
pub use model_io::{DistilStudentLayer, DistilStudentModel};
use serde::{Deserialize, Serialize};

use crate::{
    distil::{TeacherPositionRecord, TrainableLinear, embedding_backward},
    finetune::JobError,
    ops::Op,
    saved::SavedTensors,
    student::STUDENT_SAFETENSORS_FILENAME,
    tape::{BackwardExecutionReport, Tape},
    trainer::usize_to_f32_bounded,
};

const DISTIL_ROPE_THETA: f32 = 10_000.0;
const DISTIL_KL_TEMPERATURE: f32 = 1.0;
const MIN_RETAINED_ARENA_BYTES: u64 = 65_536;
const BYTES_PER_F32_U64: u64 = 4;
const ARENA_HEADROOM_FACTOR: u64 = 4;
const TEACHER_DATASET_FILENAME: &str = "teacher_topk_logits.distil.safetensors";

/// Canonical teacher top-$K$ truncation presets (`K in {64, 128, 256}`, `L119.B.4`, `docs/design/training_and_quant.md` §8.4, §9.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TeacherTopKPreset {
    /// $K = 64$ (`388 B` per position).
    K64,
    /// $K = 128$ (`772 B` per position, default).
    K128,
    /// $K = 256$ (`1540 B` per position).
    K256,
}

impl TeacherTopKPreset {
    /// Return the integer $K$ value for this preset.
    #[must_use]
    pub const fn top_k(self) -> usize {
        match self {
            Self::K64 => 64,
            Self::K128 => 128,
            Self::K256 => 256,
        }
    }

    /// Return the exact scratch storage footprint $6K + 4$ bytes per position (`388`, `772`, or `1540`).
    #[must_use]
    pub const fn bytes_per_position(self) -> u64 {
        crate::distil::teacher_scratch_disk_bytes(1, self.top_k())
    }

    /// Parse $K \in \{64, 128, 256\}$ into a [`TeacherTopKPreset`].
    #[must_use]
    pub const fn from_k(k: usize) -> Option<Self> {
        match k {
            64 => Some(Self::K64),
            128 => Some(Self::K128),
            256 => Some(Self::K256),
            _ => None,
        }
    }
}

/// Request descriptor for the two-phase Teacher $\to$ Student distillation playground (`flm distil`, `L119.B.4`).
#[derive(Debug, Clone, PartialEq)]
pub struct DistilPlaygroundRequest {
    #[doc = "Teacher checkpoint path."]
    pub teacher_checkpoint_path: PathBuf,
    #[doc = "Optional student checkpoint path."]
    pub student_checkpoint_path: Option<PathBuf>,
    #[doc = "Output path for distilled student model or directory."]
    pub output_path: PathBuf,
    #[doc = "Tokenized distillation corpus."]
    pub corpus_tokens: Vec<u32>,
    #[doc = "Teacher top-K truncation count (64, 128, or 256)."]
    pub top_k: usize,
    #[doc = "Interpolation weight between sparse teacher KL and ground-truth CE."]
    pub kl_alpha: f32,
    #[doc = "Minimum required mean retained teacher probability mass."]
    pub coverage_floor: f32,
    #[doc = "Student hidden dimension."]
    pub student_hidden_size: usize,
    #[doc = "Number of student optimization steps."]
    pub steps: usize,
    #[doc = "Student `AdamW` learning rate."]
    pub learning_rate: f32,
    #[doc = "Deterministic RNG seed."]
    pub seed: u64,
    #[doc = "Whether to return pre-flight `ResourcePlan` admission without running training."]
    pub plan_only: bool,
    #[doc = "Hardware device memory profile."]
    pub device_profile: DeviceProfile,
    #[doc = "Available scratch disk space in bytes."]
    pub available_scratch_disk_bytes: u64,
}

/// Receipt returned by [`run_two_phase_teacher_student_distil`] (`L119.B.4`).
#[derive(Debug, Clone, PartialEq)]
pub struct DistilPlaygroundReceipt {
    #[doc = "Phase 1 teacher logit dump admission verdict."]
    pub teacher_admission: Admission,
    #[doc = "Phase 2 student alignment admission verdict."]
    pub student_admission: Admission,
    #[doc = "Teacher top-`K` retained probability mass coverage audit."]
    pub coverage_audit: crate::distil::TeacherCoverageAudit,
    #[doc = "Scratch storage bytes per token position (6K + 4)."]
    pub bytes_per_position: u64,
    #[doc = "Maximum simultaneously resident models during two-phase distillation."]
    pub max_concurrent_models: usize,
    #[doc = "Initial sparse KL divergence at step 0."]
    pub initial_kl: f32,
    #[doc = "Final sparse KL divergence after training."]
    pub final_kl: f32,
    #[doc = "Per-step sparse KL divergence trajectory."]
    pub kl_history: Vec<f32>,
    #[doc = "Initial total loss (alpha * KL + (1 - alpha) * CE) at step 0."]
    pub initial_total_loss: f32,
    #[doc = "Final total loss after training."]
    pub final_total_loss: f32,
    #[doc = "Per-step total loss trajectory."]
    pub total_loss_history: Vec<f32>,
    #[doc = "Path to dumped teacher top-K safetensors dataset."]
    pub teacher_dataset_path: PathBuf,
    #[doc = "Path to exported distilled student safetensors model."]
    pub student_safetensors_path: PathBuf,
}

/// Plan both phases of the Teacher $\to$ Student distillation playground using dynamic checkpoint geometry (`L119.B.4`, `L179.D`).
#[must_use]
pub fn plan_distil_playground(req: &DistilPlaygroundRequest) -> (Admission, Admission) {
    let effective_k = if req.top_k == 0 {
        crate::distil::DEFAULT_TEACHER_TOP_K
    } else {
        req.top_k
    };
    let (teacher_summary, vocab_size, teacher_h, teacher_layers) = match probe_checkpoint_dims(
        &req.teacher_checkpoint_path,
    ) {
        Ok(p) => (p.summary, p.vocab_size, p.hidden_size, p.num_layers),
        Err(err) => {
            tracing::debug!(
                path = %req.teacher_checkpoint_path.display(),
                error = %err,
                "teacher checkpoint unavailable during plan_distil_playground; deriving summary from corpus"
            );
            synthetic_plan_summary(&req.corpus_tokens, req.student_hidden_size)
        }
    };
    let default_student_dims = || {
        let h = if req.student_hidden_size == 0 {
            teacher_h
        } else {
            req.student_hidden_size
        };
        (h, h, teacher_layers.max(DEFAULT_SCRATCH_STUDENT_LAYERS))
    };
    let (student_h, student_inter, student_layers) =
        if let Some(sp) = req.student_checkpoint_path.as_deref() {
            match probe_checkpoint_dims(sp) {
                Ok(p) => (p.hidden_size, p.intermediate_size, p.num_layers),
                Err(err) => {
                    tracing::debug!(
                        path = %sp.display(),
                        error = %err,
                        "student checkpoint unavailable during plan_distil_playground"
                    );
                    default_student_dims()
                }
            }
        } else {
            default_student_dims()
        };
    let student_param_count =
        student_total_param_count(vocab_size, student_h, student_inter, student_layers);
    let make_params = |phase| DistilJobParams {
        phase,
        student_param_count,
        student_layers,
        student_hidden_size: student_h,
        max_seq_len: req.corpus_tokens.len().max(2),
        top_k: effective_k,
        corpus_tokens: req.corpus_tokens.len() as u64,
    };
    let t_adm = crate::distil::plan_distil_job_with_scratch_term(
        &teacher_summary,
        &make_params(DistilPhase::TeacherLogitDump),
        &req.device_profile,
        req.available_scratch_disk_bytes,
        DEFAULT_JOB_HEADROOM_BYTES,
    );
    let s_adm = crate::distil::plan_distil_job_with_scratch_term(
        &teacher_summary,
        &make_params(DistilPhase::StudentTrain),
        &req.device_profile,
        req.available_scratch_disk_bytes,
        DEFAULT_JOB_HEADROOM_BYTES,
    );
    (t_adm, s_adm)
}

fn add_assign(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

fn rmsnorm_rows(x: &[f32], w: &[f32], h: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; x.len()];
    for (xt, nt) in x.chunks_exact(h).zip(out.chunks_exact_mut(h)) {
        rmsnorm_cpu(xt, w, DISTIL_RMS_EPS, nt);
    }
    out
}

fn forward_linear_rows(lin: &TrainableLinear, x: &[f32], seq_len: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; seq_len * lin.out_features];
    for (xr, yr) in x
        .chunks_exact(lin.in_features)
        .zip(out.chunks_exact_mut(lin.out_features))
    {
        lin.forward(xr, yr);
    }
    out
}

fn backward_linear_rows(
    lin: &mut TrainableLinear,
    x: &[f32],
    dy: &[f32],
    seq_len: usize,
) -> Vec<f32> {
    let mut dx = vec![0.0_f32; seq_len * lin.in_features];
    let mut dx_row = vec![0.0_f32; lin.in_features];
    for ((xr, dyr), dxr) in x
        .chunks_exact(lin.in_features)
        .zip(dy.chunks_exact(lin.out_features))
        .zip(dx.chunks_exact_mut(lin.in_features))
    {
        lin.backward(xr, dyr, &mut dx_row);
        dxr.copy_from_slice(&dx_row);
    }
    dx
}

fn apply_causal_rope(buf: &mut [f32], seq_len: usize, num_heads: usize, head_dim: usize) {
    let rdim = ROTARY_DIM.min(head_dim) & !1;
    if rdim == 0 {
        return;
    }
    let freqs = compute_inv_freq_standard(rdim, f64::from(DISTIL_ROPE_THETA));
    let row_len = num_heads * head_dim;
    for (pos, row) in buf.chunks_exact_mut(row_len).enumerate().take(seq_len) {
        rope_cpu_with_freqs(
            row,
            1,
            num_heads,
            head_dim,
            pos,
            RopeLayout::Interleaved,
            Some(&freqs),
        );
    }
}

struct DistilLayerActs {
    xn1: Vec<f32>,
    qr: Vec<f32>,
    kr: Vec<f32>,
    v_val: Vec<f32>,
    ao: Vec<f32>,
    hm: Vec<f32>,
    xn2: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    sw: Vec<f32>,
    x_out: Vec<f32>,
}

fn forward_distil_layer(
    layer: &DistilStudentLayer,
    x_in: &[f32],
    (seq_len, h, inter, num_heads): (usize, usize, usize, usize),
) -> DistilLayerActs {
    let head_dim = h.div_euclid(num_heads);
    let xn1 = rmsnorm_rows(x_in, &layer.input_layernorm, h);
    let mut qr = forward_linear_rows(&layer.q_proj, &xn1, seq_len);
    let mut kr = forward_linear_rows(&layer.k_proj, &xn1, seq_len);
    let v_val = forward_linear_rows(&layer.v_proj, &xn1, seq_len);
    apply_causal_rope(&mut qr, seq_len, num_heads, head_dim);
    apply_causal_rope(&mut kr, seq_len, num_heads, head_dim);
    let gqa_spec = GqaBackwardSpec {
        seq_len,
        num_q_heads: num_heads,
        num_kv_heads: num_heads,
        head_dim,
        scale: 1.0_f32 / usize_to_f32_bounded(head_dim).max(1.0).sqrt(),
        softcap: 0.0,
        sliding_window: 0,
    };
    let ao = attention_gqa_forward_causal_cpu(&qr, &kr, &v_val, gqa_spec);
    let o_out = forward_linear_rows(&layer.o_proj, &ao, seq_len);
    let mut hm = vec![0.0_f32; seq_len * h];
    add_cpu(x_in, &o_out, &mut hm);

    let xn2 = rmsnorm_rows(&hm, &layer.post_attention_layernorm, h);
    let gate = forward_linear_rows(&layer.gate_proj, &xn2, seq_len);
    let up = forward_linear_rows(&layer.up_proj, &xn2, seq_len);
    let mut sw = vec![0.0_f32; seq_len * inter];
    swiglu_cpu(&gate, &up, &mut sw);
    let mlp_out = forward_linear_rows(&layer.down_proj, &sw, seq_len);
    let mut x_out = vec![0.0_f32; seq_len * h];
    add_cpu(&hm, &mlp_out, &mut x_out);
    DistilLayerActs {
        xn1,
        qr,
        kr,
        v_val,
        ao,
        hm,
        xn2,
        gate,
        up,
        sw,
        x_out,
    }
}

fn backward_distil_layer(
    layer: &mut DistilStudentLayer,
    x_in: &[f32],
    dh_out: &[f32],
    (seq_len, h, inter, num_heads): (usize, usize, usize, usize),
) -> Result<Vec<f32>, JobError> {
    let head_dim = h.div_euclid(num_heads);
    let rdim = ROTARY_DIM.min(head_dim) & !1;
    let acts = forward_distil_layer(layer, x_in, (seq_len, h, inter, num_heads));

    let d_sw = backward_linear_rows(&mut layer.down_proj, &acts.sw, dh_out, seq_len);
    let (dg, du) = swiglu_backward_cpu(&acts.gate, &acts.up, &d_sw)
        .map_err(|e| JobError::Checkpoint(e.to_string()))?;
    let mut dx2 = backward_linear_rows(&mut layer.gate_proj, &acts.xn2, &dg, seq_len);
    add_assign(
        &mut dx2,
        &backward_linear_rows(&mut layer.up_proj, &acts.xn2, &du, seq_len),
    );
    let (grad_post_norm_in, grad_post_norm_w) = rmsnorm_backward_cpu(
        &acts.hm,
        &layer.post_attention_layernorm,
        &dx2,
        seq_len,
        h,
        DISTIL_RMS_EPS,
    )
    .map_err(|e| JobError::Checkpoint(e.to_string()))?;
    add_assign(&mut layer.grad_post_attention_layernorm, &grad_post_norm_w);
    let mut d_hm = dh_out.to_vec();
    add_assign(&mut d_hm, &grad_post_norm_in);

    let d_ao = backward_linear_rows(&mut layer.o_proj, &acts.ao, &d_hm, seq_len);
    let gqa_spec = GqaBackwardSpec {
        seq_len,
        num_q_heads: num_heads,
        num_kv_heads: num_heads,
        head_dim,
        scale: 1.0_f32 / usize_to_f32_bounded(head_dim).max(1.0).sqrt(),
        softcap: 0.0,
        sliding_window: 0,
    };
    let gqa = attention_gqa_backward_cpu(&acts.qr, &acts.kr, &acts.v_val, &d_ao, gqa_spec)
        .map_err(|e| JobError::Checkpoint(e.to_string()))?;
    let rope_spec = RopeBackwardSpec {
        total_tokens: seq_len,
        num_heads,
        head_dim,
        rotary_dim: rdim,
        theta: DISTIL_ROPE_THETA,
        layout: RopeLayout::Interleaved,
    };
    let dq = if rdim > 0 {
        rope_backward_cpu(&gqa.dq, 0, rope_spec).map_err(|e| JobError::Checkpoint(e.to_string()))?
    } else {
        gqa.dq
    };
    let dk = if rdim > 0 {
        rope_backward_cpu(&gqa.dk, 0, rope_spec).map_err(|e| JobError::Checkpoint(e.to_string()))?
    } else {
        gqa.dk
    };
    let mut dx1 = backward_linear_rows(&mut layer.q_proj, &acts.xn1, &dq, seq_len);
    add_assign(
        &mut dx1,
        &backward_linear_rows(&mut layer.k_proj, &acts.xn1, &dk, seq_len),
    );
    add_assign(
        &mut dx1,
        &backward_linear_rows(&mut layer.v_proj, &acts.xn1, &gqa.dv, seq_len),
    );
    let (mut dx_in, grad_in_norm_w) = rmsnorm_backward_cpu(
        x_in,
        &layer.input_layernorm,
        &dx1,
        seq_len,
        h,
        DISTIL_RMS_EPS,
    )
    .map_err(|e| JobError::Checkpoint(e.to_string()))?;
    add_assign(&mut layer.grad_input_layernorm, &grad_in_norm_w);
    add_assign(&mut dx_in, &d_hm);
    Ok(dx_in)
}

fn validate_distil_inputs(
    input_tokens: &[u32],
    records: &[TeacherPositionRecord],
    vocab_size: usize,
) -> Result<(), JobError> {
    if input_tokens.is_empty() || input_tokens.len() != records.len() {
        return Err(JobError::Dataset(format!(
            "distil requires non-empty matching input_tokens ({}) and teacher records ({})",
            input_tokens.len(),
            records.len()
        )));
    }
    for (pos, (&tok, rec)) in input_tokens.iter().zip(records).enumerate() {
        if (tok as usize) >= vocab_size {
            return Err(JobError::Dataset(format!(
                "distil input token {tok} at pos {pos} >= vocab_size {vocab_size}"
            )));
        }
        if (rec.target_token_id as usize) >= vocab_size {
            return Err(JobError::Dataset(format!(
                "distil target_token_id {} at pos {pos} >= vocab_size {vocab_size}",
                rec.target_token_id
            )));
        }
        for &idx in &rec.topk_indices {
            if (idx as usize) >= vocab_size {
                return Err(JobError::Dataset(format!(
                    "distil teacher topk index {idx} at pos {pos} >= vocab_size {vocab_size}"
                )));
            }
        }
    }
    Ok(())
}

impl DistilStudentModel {
    /// Evaluate multi-layer causal student logits (`[input_tokens.len(), vocab_size]`), failing loudly on OOB tokens.
    ///
    /// # Errors
    /// Returns [`JobError::Dataset`] if `input_tokens` is empty or contains any token `>= vocab_size`.
    pub fn forward_causal_logits(&self, input_tokens: &[u32]) -> Result<Vec<f32>, JobError> {
        if input_tokens.is_empty() {
            return Err(JobError::Dataset(
                "distil forward_causal_logits requires non-empty input_tokens".to_owned(),
            ));
        }
        for (pos, &tok) in input_tokens.iter().enumerate() {
            if (tok as usize) >= self.vocab_size {
                return Err(JobError::Dataset(format!(
                    "distil input token {tok} at pos {pos} >= vocab_size {}",
                    self.vocab_size
                )));
            }
        }
        let (seq_len, h, inter) = (input_tokens.len(), self.hidden_size, self.intermediate_size);
        let mut cur_h = vec![0.0_f32; seq_len * h];
        for (dst, &tok) in cur_h.chunks_exact_mut(h).zip(input_tokens) {
            let idx = tok as usize;
            if let Some(emb) = self.embed_tokens.get(idx * h..(idx + 1) * h) {
                dst.copy_from_slice(emb);
            }
        }
        let geom = (seq_len, h, inter, self.num_heads);
        for layer in &self.layers {
            cur_h = forward_distil_layer(layer, &cur_h, geom).x_out;
        }
        let h_norm = rmsnorm_rows(&cur_h, &self.final_norm, h);
        Ok(forward_linear_rows(&self.lm_head, &h_norm, seq_len))
    }

    /// Execute causal multi-layer forward + [`Tape`] backward for `(alpha * KL + (1 - alpha) * CE)`
    /// across `records`, returning `(mean_kl, mean_total_loss, backward_report)`.
    ///
    /// # Errors
    /// Returns [`JobError`] if token/record indices are out of bounds or backward execution fails.
    pub fn forward_and_backward_distil(
        &mut self,
        input_tokens: &[u32],
        records: &[TeacherPositionRecord],
        kl_alpha: f32,
    ) -> Result<(f32, f32, BackwardExecutionReport), JobError> {
        validate_distil_inputs(input_tokens, records, self.vocab_size)?;
        let (seq_len, v, h, inter, nl) = (
            input_tokens.len(),
            self.vocab_size,
            self.hidden_size,
            self.intermediate_size,
            self.layers.len(),
        );
        let head_dim = h.div_euclid(self.num_heads);
        let rotary_dim = ROTARY_DIM.min(head_dim) & !1;
        let retained_cap = ((nl + 2) as u64)
            .saturating_mul(seq_len as u64)
            .saturating_mul(h as u64)
            .saturating_mul(BYTES_PER_F32_U64)
            .saturating_mul(ARENA_HEADROOM_FACTOR)
            .max(MIN_RETAINED_ARENA_BYTES);
        let saved = SavedTensors::from_policy(ArenaPolicy::TrainingRetained {
            num_layers: nl.max(1),
            seq_len,
            micro_batch_size: 1,
            hidden_size: h,
            retained_bytes_cap: retained_cap,
        })
        .map_err(|e| JobError::Checkpoint(e.to_owned()))?;
        let mut tape = Tape::new(saved, LayerIdx::new(0));

        let mut cur_h = vec![0.0_f32; seq_len * h];
        for (dst, &tok) in cur_h.chunks_exact_mut(h).zip(input_tokens) {
            let idx = tok as usize;
            if let Some(emb) = self.embed_tokens.get(idx * h..(idx + 1) * h) {
                dst.copy_from_slice(emb);
            }
        }
        tape.record_op(
            Op::Embedding {
                vocab_size: v,
                hidden_size: h,
            },
            Vec::new(),
        );
        let geom = (seq_len, h, inter, self.num_heads);
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let layer_idx = LayerIdx::new(l_idx);
            tape.begin_layer_segment(layer_idx, &cur_h)
                .map_err(|e| JobError::Checkpoint(e.to_owned()))?;
            tape.record_op(
                Op::RmsNorm {
                    layer_idx,
                    eps: DISTIL_RMS_EPS,
                },
                Vec::new(),
            );
            tape.record_op(
                Op::Rope {
                    rotary_dim,
                    theta: DISTIL_ROPE_THETA,
                },
                Vec::new(),
            );
            tape.record_op(
                Op::AttentionGqa {
                    layer_idx,
                    num_q_heads: self.num_heads,
                    num_kv_heads: self.num_heads,
                    head_dim,
                },
                Vec::new(),
            );
            tape.record_op(Op::ResidualAdd { layer_idx }, Vec::new());
            tape.record_op(
                Op::RmsNorm {
                    layer_idx,
                    eps: DISTIL_RMS_EPS,
                },
                Vec::new(),
            );
            tape.record_op(
                Op::SwiGlu {
                    intermediate_size: inter,
                },
                Vec::new(),
            );
            tape.record_op(Op::ResidualAdd { layer_idx }, Vec::new());
            cur_h = forward_distil_layer(layer, &cur_h, geom).x_out;
            tape.end_layer_segment();
        }
        let fin_id = tape.saved_mut().save_auxiliary(cur_h.clone());
        tape.record_op(
            Op::RmsNorm {
                layer_idx: LayerIdx::new(nl),
                eps: DISTIL_RMS_EPS,
            },
            vec![fin_id],
        );
        let top_k = records.first().map_or(0, |r| r.topk_indices.len());
        tape.record_op(
            Op::KlToTeacher {
                top_k,
                temperature: DISTIL_KL_TEMPERATURE,
            },
            Vec::new(),
        );
        tape.record_op(
            Op::ChunkedCrossEntropy {
                vocab_size: v,
                ignore_index: None,
            },
            Vec::new(),
        );

        let h_norm = rmsnorm_rows(&cur_h, &self.final_norm, h);
        let logits = forward_linear_rows(&self.lm_head, &h_norm, seq_len);
        let inv_pos = 1.0_f32 / usize_to_f32_bounded(seq_len);
        let mut d_logits = vec![0.0_f32; seq_len * v];
        let (mut kl_sum, mut total_sum) = (0.0_f32, 0.0_f32);
        for ((lrow, rec), dl_row) in logits
            .chunks_exact(v)
            .zip(records)
            .zip(d_logits.chunks_exact_mut(v))
        {
            let (kl, total_loss, pos_dl) =
                crate::distil::kl_to_teacher_and_ce_loss_grad(lrow, rec, kl_alpha);
            kl_sum += kl;
            total_sum += total_loss;
            for (dst, &g) in dl_row.iter_mut().zip(&pos_dl) {
                *dst = g * inv_pos;
            }
        }

        let d_h_norm = backward_linear_rows(&mut self.lm_head, &h_norm, &d_logits, seq_len);
        let (mut dh, dw_final) = rmsnorm_backward_cpu(
            &cur_h,
            &self.final_norm,
            &d_h_norm,
            seq_len,
            h,
            DISTIL_RMS_EPS,
        )
        .map_err(|e| JobError::Checkpoint(e.to_string()))?;
        add_assign(&mut self.grad_final_norm, &dw_final);

        let report = tape.plan_backward_traversal();
        for &lidx in &report.recomputed_layers {
            let xb = tape
                .saved()
                .layer_boundary(lidx)
                .map_err(|e| JobError::Checkpoint(e.to_owned()))?
                .to_vec();
            tape.saved_mut()
                .recompute_scratch_mut()
                .copy_from_slice(&xb);
            let Some(layer) = self.layers.get_mut(lidx.get()) else {
                continue;
            };
            dh = backward_distil_layer(layer, &xb, &dh, geom)?;
        }
        let d_emb = embedding_backward(input_tokens, &dh, v, h);
        add_assign(&mut self.grad_embed_tokens, &d_emb);
        Ok((kl_sum * inv_pos, total_sum * inv_pos, report))
    }
}

fn build_distil_plan_only_receipt(
    req: &DistilPlaygroundRequest,
    teacher_admission: Admission,
    student_admission: Admission,
    effective_k: usize,
    bytes_per_position: u64,
    teacher_dataset_path: PathBuf,
    student_safetensors_path: PathBuf,
) -> DistilPlaygroundReceipt {
    DistilPlaygroundReceipt {
        teacher_admission,
        student_admission,
        bytes_per_position,
        max_concurrent_models: 1,
        coverage_audit: crate::distil::TeacherCoverageAudit {
            top_k: effective_k,
            coverage_floor: req.coverage_floor,
            required_k_for_floor: effective_k,
            ..Default::default()
        },
        initial_kl: 0.0,
        final_kl: 0.0,
        kl_history: Vec::new(),
        initial_total_loss: 0.0,
        final_total_loss: 0.0,
        total_loss_history: Vec::new(),
        teacher_dataset_path,
        student_safetensors_path,
    }
}

/// Run the two-phase Teacher $\to$ Student distillation playground (`flm distil`, `L119.B.4`, `L179.D`).
///
/// # Errors
/// Returns [`JobError`] if admission is refused, coverage falls below `coverage_floor`, checkpoint shapes mismatch, or I/O fails.
pub fn run_two_phase_teacher_student_distil(
    req: &DistilPlaygroundRequest,
) -> Result<DistilPlaygroundReceipt, JobError> {
    let (teacher_admission, student_admission) = plan_distil_playground(req);
    for adm in [&teacher_admission, &student_admission] {
        if let Admission::Refused {
            plan,
            shortfall,
            reason,
            ..
        } = adm
        {
            return Err(JobError::AdmissionRefused {
                reason: *reason,
                shortfall: *shortfall,
                plan: Box::new(*plan),
            });
        }
    }
    let effective_k = if req.top_k == 0 {
        crate::distil::DEFAULT_TEACHER_TOP_K
    } else {
        req.top_k
    };
    let bytes_per_position = crate::distil::teacher_scratch_disk_bytes(1, effective_k);
    let out_dir = if req.output_path.extension().is_some() {
        req.output_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    } else {
        req.output_path.clone()
    };
    std::fs::create_dir_all(&out_dir).map_err(|e| JobError::Io(e.to_string()))?;
    let teacher_dataset_path = out_dir.join(TEACHER_DATASET_FILENAME);
    let student_safetensors_path = if req.output_path.extension().is_some() {
        req.output_path.clone()
    } else {
        out_dir.join(STUDENT_SAFETENSORS_FILENAME)
    };
    if req.plan_only {
        return Ok(build_distil_plan_only_receipt(
            req,
            teacher_admission,
            student_admission,
            effective_k,
            bytes_per_position,
            teacher_dataset_path,
            student_safetensors_path,
        ));
    }

    let teacher_probed = probe_checkpoint_dims(&req.teacher_checkpoint_path)?;
    let (_dumped_ds, _t_rec, coverage_audit) =
        crate::distil::run_teacher_logit_dump_with_coverage_floor(
            &req.teacher_checkpoint_path,
            &req.corpus_tokens,
            effective_k,
            req.coverage_floor,
            &teacher_dataset_path,
        )?;
    let loaded_ds =
        crate::distil::TeacherLogitDataset::load_from_safetensors(&teacher_dataset_path)?;
    let expected_k = effective_k.min(loaded_ds.vocab_size).max(1);
    let ds = crate::distil::TeacherLogitDataset::merge_compatible(&[loaded_ds], Some(expected_k))?;
    let (vocab_size, num_pos) = (ds.vocab_size, ds.records.len());
    let input_tokens = req.corpus_tokens.get(..num_pos).ok_or_else(|| {
        JobError::Dataset("corpus_tokens shorter than teacher records".to_owned())
    })?;
    let kl_alpha = req.kl_alpha.clamp(0.0, 1.0);

    let mut student = if let Some(ref ckpt_path) = req.student_checkpoint_path {
        DistilStudentModel::from_safetensors_strict(
            ckpt_path,
            vocab_size,
            req.student_hidden_size,
            req.seed,
        )?
    } else {
        let h = if req.student_hidden_size == 0 {
            teacher_probed.hidden_size
        } else {
            req.student_hidden_size
        };
        let layers = teacher_probed
            .num_layers
            .max(DEFAULT_SCRATCH_STUDENT_LAYERS);
        DistilStudentModel::init_seeded((vocab_size, h, h, layers), req.seed)?
    };

    let step_count = req.steps.max(1);
    let mut kl_history = Vec::with_capacity(step_count);
    let mut total_loss_history = Vec::with_capacity(step_count);
    for _step in 0..step_count {
        student.zero_grad();
        let (mean_kl, mean_total, _rep) =
            student.forward_and_backward_distil(input_tokens, &ds.records, kl_alpha)?;
        student.step_adamw(req.learning_rate)?;
        kl_history.push(mean_kl);
        total_loss_history.push(mean_total);
    }
    student.export_checkpoint(&out_dir, &student_safetensors_path, req.seed)?;
    Ok(DistilPlaygroundReceipt {
        teacher_admission,
        student_admission,
        coverage_audit,
        bytes_per_position,
        max_concurrent_models: 1,
        initial_kl: kl_history.first().copied().unwrap_or(0.0),
        final_kl: kl_history.last().copied().unwrap_or(0.0),
        kl_history,
        initial_total_loss: total_loss_history.first().copied().unwrap_or(0.0),
        final_total_loss: total_loss_history.last().copied().unwrap_or(0.0),
        total_loss_history,
        teacher_dataset_path,
        student_safetensors_path,
    })
}
