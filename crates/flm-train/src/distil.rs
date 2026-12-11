//! Two-phase teacher-to-student distillation (`flm distil`, `L74.E.2`,
//! `docs/design/training_and_quant.md` §5.2).
//!
//! - **Phase 1 (`DistilPhase::TeacherLogitDump`)**: Streams a corpus through the teacher checkpoint,
//!   extracting per-position top-$k$ logits, indices, and tail probability mass, and writes them to
//!   a `TeacherLogitDataset` archive via [`AtomicFileSafeTensorsWriter`]. The teacher model is dropped
//!   before Phase 2 begins (`max_concurrent_models == 1`).
//! - **Phase 2 (`DistilPhase::StudentTrain`)**: Trains a dense student (`ExecutionClass::Dense`)
//!   using [`TrainableLinear`] (`f32` master weights + gradient buffer), [`embedding_backward`]
//!   (sort-by-token-id followed by segmented reduction — zero float atomics), and combined
//!   `KlToTeacher + ChunkedCrossEntropy` loss.

use std::{collections::BTreeMap, path::Path};

use flm_common::{
    DType, Shape,
    policy::DeviceProfile,
    resource_plan::{
        Admission, ArchiveHeaderSummary, DistilJobParams, JobSpec, plan_and_admit_job,
    },
};
use flm_quant::TinyCheckpointModel;
use flm_safetensors::{
    AtomicFileSafeTensorsWriter, DeclaredTensor, SafeTensors, WriterProvenance, WriterReceipt,
};
use serde::{Deserialize, Serialize};

use crate::{
    eval::StreamingLogitModel, finetune::JobError, optim::JobSeededRng,
    trainer::usize_to_f32_bounded,
};

/// Numerical floor for probability values in KL divergence to prevent `log(0)`.
const PROB_EPS: f32 = 1.0e-7;

/// Trainable dense linear projection (`f32` master weights + `f32` gradient buffer, `L74.E.2`, §5.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainableLinear {
    /// Input dimension (`in_features`).
    pub in_features: usize,
    /// Output dimension (`out_features`).
    pub out_features: usize,
    /// Row-major `f32` master weight buffer `[out_features, in_features]`.
    pub master_weights: Vec<f32>,
    /// Row-major `f32` gradient accumulator `[out_features, in_features]`.
    pub grad_weights: Vec<f32>,
}

impl TrainableLinear {
    /// Construct a new [`TrainableLinear`] seeded deterministically from `rng`.
    #[must_use]
    pub fn new_seeded(in_features: usize, out_features: usize, rng: &mut JobSeededRng) -> Self {
        let bound = (1.0_f32 / usize_to_f32_bounded(in_features.max(1))).sqrt() * 0.5;
        let mut master_weights = vec![0.0_f32; out_features * in_features];
        for w in &mut master_weights {
            *w = rng.uniform_signed_f32(bound);
        }
        Self {
            in_features,
            out_features,
            master_weights,
            grad_weights: vec![0.0_f32; out_features * in_features],
        }
    }

    /// Zero the accumulated gradient buffer.
    pub fn zero_grad(&mut self) {
        self.grad_weights.fill(0.0);
    }

    /// Forward pass: `y = W * x` (`[out_features]`).
    pub fn forward(&self, x: &[f32], y: &mut [f32]) {
        if self.in_features == 0 {
            return;
        }
        for (yo, row) in y
            .iter_mut()
            .take(self.out_features)
            .zip(self.master_weights.chunks_exact(self.in_features))
        {
            *yo = row.iter().zip(x.iter()).map(|(&w, &xi)| w * xi).sum();
        }
    }

    /// Backward pass: accumulates `dW += dy * x^T` into `self.grad_weights` and writes `dx = W^T * dy`.
    pub fn backward(&mut self, x: &[f32], dy: &[f32], dx: &mut [f32]) {
        dx.fill(0.0);
        if self.in_features == 0 {
            return;
        }
        for ((&dyo, w_row), gw_row) in dy
            .iter()
            .take(self.out_features)
            .zip(self.master_weights.chunks_exact(self.in_features))
            .zip(self.grad_weights.chunks_exact_mut(self.in_features))
        {
            for (((gw_i, dx_i), &x_i), &w_i) in gw_row
                .iter_mut()
                .zip(dx.iter_mut())
                .zip(x.iter())
                .zip(w_row.iter())
            {
                *gw_i += dyo * x_i;
                *dx_i += w_i * dyo;
            }
        }
    }
}

/// Deterministic embedding backward pass implemented as **sort-by-token-id followed by a segmented
/// reduction** (`L74.E.2`, `docs/design/training_and_quant.md` §4.3, §5.2).
///
/// Never uses floating-point atomics; produces bit-identical gradients regardless of token order.
#[must_use]
pub fn embedding_backward(
    token_ids: &[u32],
    d_hidden: &[f32],
    vocab_size: usize,
    hidden_size: usize,
) -> Vec<f32> {
    let mut sorted_positions: Vec<(u32, usize)> = token_ids
        .iter()
        .copied()
        .enumerate()
        .map(|(pos, tok)| (tok, pos))
        .collect();
    // 1. Sort by (token_id, position) so identical tokens form contiguous segments.
    sorted_positions.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut d_embed = vec![0.0_f32; vocab_size * hidden_size];
    // 2. Segmented reduction: accumulate each contiguous token segment in deterministic ascending position order.
    let mut i = 0_usize;
    while let Some(&(tok_u32, _)) = sorted_positions.get(i) {
        let tok = tok_u32 as usize;
        let mut j = i;
        if let Some(dst_row) = d_embed.get_mut(
            tok.saturating_mul(hidden_size)..tok.saturating_add(1).saturating_mul(hidden_size),
        ) && tok < vocab_size
        {
            while let Some(&(cur_u32, pos)) = sorted_positions.get(j) {
                if cur_u32 != tok_u32 {
                    break;
                }
                if let Some(src_row) = d_hidden.get(pos * hidden_size..(pos + 1) * hidden_size) {
                    for (dst, &src) in dst_row.iter_mut().zip(src_row.iter()) {
                        *dst += src;
                    }
                }
                j += 1;
            }
        } else {
            while let Some(&(cur_u32, _)) = sorted_positions.get(j) {
                if cur_u32 != tok_u32 {
                    break;
                }
                j += 1;
            }
        }
        i = j;
    }
    d_embed
}

/// Per-position sparse top-$k$ teacher logits + renormalised tail mass (`TeacherLogitDataset`, §5.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TeacherPositionRecord {
    /// Target next-token ID at this position.
    pub target_token_id: u32,
    /// Top-$k$ vocabulary token indices (`len == top_k`).
    pub topk_indices: Vec<u32>,
    /// Top-$k$ raw teacher logits (`len == top_k`).
    pub topk_logits: Vec<f32>,
    /// Probability mass outside the top-$k$ set (`1.0 - sum_{i in top_k} P_teacher(i)`).
    pub tail_mass: f32,
}

/// Default top-$k$ teacher logits stored per position (`128`, chosen on the storage term $6k + 4$ bytes per position, `L82.C`, design §8.4).
pub const DEFAULT_TEACHER_TOP_K: usize = 128;

/// Default minimum teacher retained probability mass floor (`0.85`, `L82.C`, design §8.4).
pub const DEFAULT_TEACHER_COVERAGE_FLOOR: f32 = 0.85;

/// Low quantile (`p10`, 10th percentile) accumulated during the teacher pass (`L82.C`, design §8.4).
pub const COVERAGE_LOW_QUANTILE_P10: f32 = 0.10;

/// Compute the scratch disk footprint $\text{positions} \times (6k + 4)$ bytes for a `TeacherLogitDataset` (`L82.C`, design §8.4).
#[must_use]
pub const fn teacher_scratch_disk_bytes(positions: u64, top_k: usize) -> u64 {
    let per_position_bytes = 6_u64.saturating_mul(top_k as u64).saturating_add(4);
    positions.saturating_mul(per_position_bytes)
}

/// Audited teacher coverage statistics accumulated during Phase 1 (`L82.C`, design §8.4).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TeacherCoverageAudit {
    /// Number of top-$k$ logits stored per position.
    pub top_k: usize,
    /// Mean retained probability mass $1 - \texttt{tail\_mass}$ across all positions.
    pub mean_retained_mass: f32,
    /// 10th-percentile (`p10`) retained probability mass $1 - \texttt{tail\_mass}$ across all positions.
    pub p10_retained_mass: f32,
    /// Minimum retained probability mass across all positions.
    pub min_retained_mass: f32,
    /// Configured minimum coverage floor enforced at job completion.
    pub coverage_floor: f32,
    /// Smallest $k \in [1, V]$ whose mean and `p10` retained mass both meet `coverage_floor`.
    pub required_k_for_floor: usize,
}

impl Default for TeacherCoverageAudit {
    fn default() -> Self {
        Self {
            top_k: DEFAULT_TEACHER_TOP_K,
            mean_retained_mass: 1.0,
            p10_retained_mass: 1.0,
            min_retained_mass: 1.0,
            coverage_floor: DEFAULT_TEACHER_COVERAGE_FLOOR,
            required_k_for_floor: 1,
        }
    }
}

/// Compute the 10th-percentile (`p10`) and arithmetic mean of a slice of retained probability masses.
#[must_use]
pub fn compute_retained_mass_stats(retained_masses: &[f32]) -> (f32, f32, f32) {
    let Some(&first) = retained_masses.first() else {
        return (1.0, 1.0, 1.0);
    };
    if retained_masses.len() == 1 {
        return (first, first, first);
    }
    let sum: f32 = retained_masses.iter().copied().sum();
    let mean = sum / usize_to_f32_bounded(retained_masses.len());
    let mut sorted = retained_masses.to_vec();
    sorted.sort_by(f32::total_cmp);
    let min_val = sorted.first().copied().unwrap_or(first);
    let last_idx = sorted.len() - 1;
    let lo = last_idx.div_euclid(10);
    let hi = (lo + usize::from(!last_idx.is_multiple_of(10))).min(last_idx);
    let pos = COVERAGE_LOW_QUANTILE_P10 * usize_to_f32_bounded(last_idx);
    let frac = (pos - usize_to_f32_bounded(lo)).clamp(0.0, 1.0);
    let lo_val = sorted.get(lo).copied().unwrap_or(min_val);
    let hi_val = sorted.get(hi).copied().unwrap_or(lo_val);
    let p10 = lo_val + frac * (hi_val - lo_val);
    (mean, p10, min_val)
}

/// On-disk dataset of streamed teacher top-$k$ logits (`L74.E.2`, `L82.C`, `docs/design/training_and_quant.md` §5.2, §8.4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TeacherLogitDataset {
    /// Vocabulary size of the teacher model.
    pub vocab_size: usize,
    /// Number of top-$k$ logits stored per position.
    pub top_k: usize,
    /// Sequence of per-position teacher logit records.
    pub records: Vec<TeacherPositionRecord>,
    /// Mean retained probability mass $(1 - \texttt{tail\_mass})$ accumulated during the teacher pass (`L82.C`).
    #[serde(default)]
    pub mean_retained_mass: f32,
    /// Low quantile (`p10`) of retained probability mass $(1 - \texttt{tail\_mass})$ (`L82.C`).
    #[serde(default)]
    pub p10_retained_mass: f32,
}

impl TeacherLogitDataset {
    /// Return the canonical $(6k + 4) \times \text{positions}$ scratch byte footprint of the sparse top-$k$ records (`L82.C`).
    #[must_use]
    pub const fn scratch_disk_bytes(&self) -> u64 {
        teacher_scratch_disk_bytes(self.records.len() as u64, self.top_k)
    }

    /// Merge or validate multiple [`TeacherLogitDataset`] shards for a student run, refusing any dataset whose header `top_k` differs (`L82.C`).
    ///
    /// # Errors
    /// Returns [`JobError::Checkpoint`] if `datasets` is empty, if any shard's `top_k` differs from `expected_top_k`, or if two shards have different `top_k` values.
    pub fn merge_compatible(
        datasets: &[Self],
        expected_top_k: Option<usize>,
    ) -> Result<Self, JobError> {
        let Some(first) = datasets.first() else {
            return Err(JobError::Checkpoint(
                "TeacherLogitDataset list is empty".to_owned(),
            ));
        };
        let canonical_k = expected_top_k.unwrap_or(first.top_k);
        if first.top_k != canonical_k {
            return Err(JobError::MixedTopKDatasets {
                expected_k: canonical_k,
                actual_k: first.top_k,
                dataset_path: "shard_0".to_owned(),
            });
        }
        let mut combined_records = Vec::new();
        for (idx, ds) in datasets.iter().enumerate() {
            if ds.top_k != canonical_k {
                return Err(JobError::MixedTopKDatasets {
                    expected_k: canonical_k,
                    actual_k: ds.top_k,
                    dataset_path: format!("shard_{idx}"),
                });
            }
            if ds.vocab_size != first.vocab_size {
                return Err(JobError::Checkpoint(format!(
                    "student refused TeacherLogitDataset with mismatched vocab_size at shard {idx}: expected {}, found {}",
                    first.vocab_size, ds.vocab_size
                )));
            }
            combined_records.extend_from_slice(&ds.records);
        }
        let retained: Vec<f32> = combined_records
            .iter()
            .map(|r| (1.0_f32 - r.tail_mass).clamp(0.0, 1.0))
            .collect();
        let (mean_retained_mass, p10_retained_mass, _) = compute_retained_mass_stats(&retained);
        Ok(Self {
            vocab_size: first.vocab_size,
            top_k: canonical_k,
            records: combined_records,
            mean_retained_mass,
            p10_retained_mass,
        })
    }

    /// Write `self` to `path` via [`AtomicFileSafeTensorsWriter`] (`L74.A.1`, `L82.C`, §5.2, §8.4).
    ///
    /// # Errors
    /// Returns [`JobError`] if safetensors declaration or writing fails.
    pub fn write_to_safetensors(&self, path: &Path) -> Result<WriterReceipt, JobError> {
        let num_pos = self.records.len();
        let top_k = self.top_k;
        let declared = vec![
            DeclaredTensor::new("target_token_ids", DType::U32, Shape::from([num_pos]))
                .map_err(|e| JobError::Checkpoint(e.to_string()))?,
            DeclaredTensor::new("topk_indices", DType::U32, Shape::from([num_pos, top_k]))
                .map_err(|e| JobError::Checkpoint(e.to_string()))?,
            DeclaredTensor::new("topk_logits", DType::BF16, Shape::from([num_pos, top_k]))
                .map_err(|e| JobError::Checkpoint(e.to_string()))?,
            DeclaredTensor::new("tail_mass", DType::BF16, Shape::from([num_pos]))
                .map_err(|e| JobError::Checkpoint(e.to_string()))?,
        ];

        let mut target_bytes = Vec::with_capacity(num_pos * 4);
        let mut idx_bytes = Vec::with_capacity(num_pos * top_k * 4);
        let mut logit_bytes = Vec::with_capacity(num_pos * top_k * 2);
        let mut tail_bytes = Vec::with_capacity(num_pos * 2);

        let mut retained_masses = Vec::with_capacity(num_pos);
        for rec in &self.records {
            target_bytes.extend_from_slice(&rec.target_token_id.to_le_bytes());
            for &idx in &rec.topk_indices {
                idx_bytes.extend_from_slice(&idx.to_le_bytes());
            }
            for &l in &rec.topk_logits {
                logit_bytes.extend_from_slice(&half::bf16::from_f32(l).to_le_bytes());
            }
            tail_bytes.extend_from_slice(&half::bf16::from_f32(rec.tail_mass).to_le_bytes());
            retained_masses.push((1.0_f32 - rec.tail_mass).clamp(0.0, 1.0));
        }

        let (computed_mean, computed_p10, _) = compute_retained_mass_stats(&retained_masses);
        let mean_val = if self.mean_retained_mass > 0.0 {
            self.mean_retained_mass
        } else {
            computed_mean
        };
        let p10_val = if self.p10_retained_mass > 0.0 {
            self.p10_retained_mass
        } else {
            computed_p10
        };
        let scratch_bytes =
            (target_bytes.len() + idx_bytes.len() + logit_bytes.len() + tail_bytes.len()) as u64;

        let provenance = WriterProvenance {
            source_digests: vec!["streamed_teacher_pass".to_owned()],
            source_scheme: "Plain(F32)".to_owned(),
            target_scheme: "TeacherTopK(BF16)".to_owned(),
            group_size: u32::try_from(top_k).map_err(|e| JobError::Checkpoint(e.to_string()))?,
            estimator: "ExactSoftmaxTopK".to_owned(),
            calibration_digest: None,
            writer_version: env!("CARGO_PKG_VERSION").to_owned(),
            command_line: "flm distil --phase teacher".to_owned(),
        };
        let mut metadata = BTreeMap::new();
        provenance.insert_into(&mut metadata);
        metadata.insert("vocab_size".to_owned(), self.vocab_size.to_string());
        metadata.insert("top_k".to_owned(), self.top_k.to_string());
        metadata.insert("mean_retained_mass".to_owned(), format!("{mean_val:.8}"));
        metadata.insert("p10_retained_mass".to_owned(), format!("{p10_val:.8}"));
        metadata.insert("scratch_disk_bytes".to_owned(), scratch_bytes.to_string());

        let mut writer = AtomicFileSafeTensorsWriter::create(path, declared, metadata)
            .map_err(|e| JobError::Io(e.to_string()))?;
        writer
            .write_tensor("target_token_ids", &target_bytes)
            .map_err(|e| JobError::Io(e.to_string()))?;
        writer
            .write_tensor("topk_indices", &idx_bytes)
            .map_err(|e| JobError::Io(e.to_string()))?;
        writer
            .write_tensor("topk_logits", &logit_bytes)
            .map_err(|e| JobError::Io(e.to_string()))?;
        writer
            .write_tensor("tail_mass", &tail_bytes)
            .map_err(|e| JobError::Io(e.to_string()))?;
        writer.finish().map_err(|e| JobError::Io(e.to_string()))
    }

    /// Load a [`TeacherLogitDataset`] from a `.safetensors` file produced by Phase 1.
    ///
    /// # Errors
    /// Returns [`JobError`] if opening or decoding tensors fails.
    pub fn load_from_safetensors(path: &Path) -> Result<Self, JobError> {
        let st = SafeTensors::open(path).map_err(|e| {
            JobError::Io(format!(
                "open TeacherLogitDataset '{}': {e}",
                path.display()
            ))
        })?;
        let vocab_size = match st.metadata().get("vocab_size") {
            Some(s) => match s.parse::<usize>() {
                Ok(v) => v,
                Err(err) => {
                    tracing::warn!(error = %err, "invalid vocab_size in TeacherLogitDataset metadata; defaulting to 32");
                    32
                }
            },
            None => 32,
        };
        let header_top_k = st
            .metadata()
            .get("top_k")
            .and_then(|s| match s.parse::<usize>() {
                Ok(v) => Some(v),
                Err(err) => {
                    tracing::warn!(error = %err, "invalid top_k in TeacherLogitDataset metadata");
                    None
                }
            })
            .filter(|&v| v > 0);
        let idx_desc = st
            .desc("topk_indices")
            .ok_or_else(|| JobError::Checkpoint("missing topk_indices".to_owned()))?;
        let &[num_pos, top_k] = idx_desc.shape.as_slice() else {
            return Err(JobError::Checkpoint(format!(
                "invalid topk_indices shape {:?}",
                idx_desc.shape.as_slice()
            )));
        };
        if let Some(hk) = header_top_k
            && hk != top_k
        {
            return Err(JobError::Checkpoint(format!(
                "TeacherLogitDataset header top_k ({hk}) disagrees with tensor shape top_k ({top_k})"
            )));
        }

        let target_bytes = st
            .tensor_bytes("target_token_ids")
            .map_err(|e| JobError::Checkpoint(e.to_string()))?;
        let idx_bytes = st
            .tensor_bytes("topk_indices")
            .map_err(|e| JobError::Checkpoint(e.to_string()))?;
        let logit_bytes = st
            .tensor_bytes("topk_logits")
            .map_err(|e| JobError::Checkpoint(e.to_string()))?;
        let tail_bytes = st
            .tensor_bytes("tail_mass")
            .map_err(|e| JobError::Checkpoint(e.to_string()))?;

        let total_elems = num_pos.saturating_mul(top_k);
        if target_bytes.len() < num_pos.saturating_mul(4)
            || idx_bytes.len() < total_elems.saturating_mul(4)
            || logit_bytes.len() < total_elems.saturating_mul(2)
            || tail_bytes.len() < num_pos.saturating_mul(2)
        {
            return Err(JobError::Checkpoint(format!(
                "TeacherLogitDataset tensor byte lengths too short for num_pos={num_pos}, top_k={top_k}"
            )));
        }

        let mut records = Vec::with_capacity(num_pos);
        let mut retained_masses = Vec::with_capacity(num_pos);
        for pos in 0..num_pos {
            let Some(&[t0, t1, t2, t3]) = target_bytes.get(pos * 4..(pos + 1) * 4) else {
                break;
            };
            let target_token_id = u32::from_le_bytes([t0, t1, t2, t3]);
            let (mut topk_indices, mut topk_logits) =
                (Vec::with_capacity(top_k), Vec::with_capacity(top_k));
            for k in 0..top_k {
                let elem_idx = pos * top_k + k;
                if let Some(&[u0, u1, u2, u3]) = idx_bytes.get(elem_idx * 4..(elem_idx + 1) * 4) {
                    topk_indices.push(u32::from_le_bytes([u0, u1, u2, u3]));
                }
                if let Some(&[f0, f1]) = logit_bytes.get(elem_idx * 2..(elem_idx + 1) * 2) {
                    topk_logits.push(f32::from(half::bf16::from_le_bytes([f0, f1])));
                }
            }
            let tail_mass = match tail_bytes.get(pos * 2..(pos + 1) * 2) {
                Some(&[b0, b1]) => f32::from(half::bf16::from_le_bytes([b0, b1])),
                _ => 0.0,
            };
            retained_masses.push((1.0_f32 - tail_mass).clamp(0.0, 1.0));
            records.push(TeacherPositionRecord {
                target_token_id,
                topk_indices,
                topk_logits,
                tail_mass,
            });
        }
        let (calc_mean, calc_p10, _) = compute_retained_mass_stats(&retained_masses);
        let mean_retained_mass = match st.metadata().get("mean_retained_mass") {
            Some(s) => match s.parse::<f32>() {
                Ok(v) => v,
                Err(err) => {
                    tracing::warn!(error = %err, "invalid mean_retained_mass in metadata");
                    calc_mean
                }
            },
            None => calc_mean,
        };
        let p10_retained_mass = match st.metadata().get("p10_retained_mass") {
            Some(s) => match s.parse::<f32>() {
                Ok(v) => v,
                Err(err) => {
                    tracing::warn!(error = %err, "invalid p10_retained_mass in metadata");
                    calc_p10
                }
            },
            None => calc_p10,
        };
        Ok(Self {
            vocab_size,
            top_k,
            records,
            mean_retained_mass,
            p10_retained_mass,
        })
    }
}

/// Plan and admit a distillation phase while explicitly accounting for $\text{positions} \times (6k + 4)$ in `scratch_disk_bytes` (`L82.C`, design §8.4).
#[must_use]
pub fn plan_distil_job_with_scratch_term(
    header: &ArchiveHeaderSummary,
    params: &DistilJobParams,
    device_profile: &DeviceProfile,
    available_scratch_disk_bytes: u64,
    headroom_bytes: u64,
) -> Admission {
    let positions = params.corpus_tokens.saturating_sub(1).max(1);
    let required_scratch = teacher_scratch_disk_bytes(positions, params.top_k);
    let spec = JobSpec::Distil(*params);
    let mut admission = plan_and_admit_job(
        header,
        None,
        false,
        &spec,
        device_profile,
        available_scratch_disk_bytes,
        headroom_bytes,
    );
    match &mut admission {
        Admission::Admitted(plan) => {
            plan.scratch_disk_bytes = required_scratch;
            plan.breakdown.scratch_disk_bytes = required_scratch;
            if required_scratch > available_scratch_disk_bytes {
                let shortfall = flm_common::resource_plan::ByteShortfall {
                    host_shortfall_bytes: 0,
                    device_shortfall_bytes: 0,
                    scratch_disk_shortfall_bytes: required_scratch
                        .saturating_sub(available_scratch_disk_bytes),
                    effective_host_cap_bytes: 0,
                    effective_device_cap_bytes: 0,
                    available_scratch_disk_bytes,
                };
                return Admission::Refused {
                    plan: *plan,
                    shortfall,
                    reason: flm_common::resource_plan::RefusalReason::ScratchDiskExceeded,
                    breakdown: plan.breakdown,
                };
            }
        }
        Admission::Refused {
            plan, shortfall, ..
        } => {
            plan.scratch_disk_bytes = required_scratch;
            plan.breakdown.scratch_disk_bytes = required_scratch;
            if required_scratch > available_scratch_disk_bytes {
                shortfall.scratch_disk_shortfall_bytes =
                    required_scratch.saturating_sub(available_scratch_disk_bytes);
            }
        }
    }
    admission
}

fn extract_topk_position_record(
    logits_buf: &[f32],
    next_tok: u32,
    effective_k: usize,
) -> (TeacherPositionRecord, f32, Vec<f32>) {
    let vocab_size = logits_buf.len();
    let max_l = logits_buf.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(u32, f32, f32)> = (0_u32..)
        .zip(logits_buf.iter())
        .map(|(i, &l)| (i, l, (l - max_l).exp()))
        .collect();
    let sum_exp: f32 = probs.iter().map(|(_, _, e)| *e).sum::<f32>().max(PROB_EPS);
    for item in &mut probs {
        item.2 /= sum_exp;
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut prefix_sum = Vec::with_capacity(vocab_size);
    let mut running = 0.0_f32;
    for &(_, _, p) in &probs {
        running = (running + p).clamp(0.0, 1.0);
        prefix_sum.push(running);
    }

    let mut topk_indices = Vec::with_capacity(effective_k);
    let mut topk_logits = Vec::with_capacity(effective_k);
    let mut topk_prob_sum = 0.0_f32;
    for &(idx, logit, prob) in probs.iter().take(effective_k) {
        topk_indices.push(idx);
        topk_logits.push(logit);
        topk_prob_sum += prob;
    }
    let retained = topk_prob_sum.clamp(0.0, 1.0);
    let tail_mass = (1.0_f32 - retained).clamp(0.0, 1.0);
    let rec = TeacherPositionRecord {
        target_token_id: next_tok,
        topk_indices,
        topk_logits,
        tail_mass,
    };
    (rec, retained, prefix_sum)
}

/// Execute Phase 1 (`DistilPhase::TeacherLogitDump`) with an explicit `coverage_floor` audit (`L82.C`, design §8.4).
///
/// Accumulates the mean and `p10` retained probability mass $(1 - \texttt{tail\_mass})$, writes both into
/// the [`TeacherLogitDataset`] `.safetensors` metadata, and fails when achieved coverage falls below
/// `coverage_floor`, naming the exact larger $k$ that would have met `coverage_floor`.
///
/// # Errors
/// Returns [`JobError::Checkpoint`] if achieved coverage (`mean_retained_mass` or `p10_retained_mass`) is below `coverage_floor`.
pub fn run_teacher_logit_dump_with_coverage_floor(
    teacher_checkpoint_path: &Path,
    corpus_tokens: &[u32],
    top_k: usize,
    coverage_floor: f32,
    out_dataset_path: &Path,
) -> Result<(TeacherLogitDataset, WriterReceipt, TeacherCoverageAudit), JobError> {
    if corpus_tokens.len() < 2 {
        return Err(JobError::Checkpoint(
            "corpus_tokens must contain at least 2 tokens".to_owned(),
        ));
    }
    let teacher =
        TinyCheckpointModel::load_from_safetensors(teacher_checkpoint_path).map_err(|e| {
            JobError::Io(format!(
                "load teacher '{}': {e}",
                teacher_checkpoint_path.display()
            ))
        })?;
    let vocab_size = teacher.vocab_size();
    let requested_k = if top_k == 0 {
        DEFAULT_TEACHER_TOP_K
    } else {
        top_k
    };
    let effective_k = requested_k.min(vocab_size).max(1);
    let num_pos = corpus_tokens.len() - 1;

    let mut records = Vec::with_capacity(num_pos);
    let mut logits_buf = vec![0.0_f32; vocab_size];
    let mut retained_at_k = Vec::with_capacity(num_pos);
    let mut prefix_masses_per_pos: Vec<Vec<f32>> = Vec::with_capacity(num_pos);

    for (&tok, &next_tok) in corpus_tokens.iter().zip(corpus_tokens.iter().skip(1)) {
        teacher
            .forward_token_logits(tok, &mut logits_buf)
            .map_err(|e| JobError::Checkpoint(e.to_string()))?;
        let (rec, retained, prefix_sum) =
            extract_topk_position_record(&logits_buf, next_tok, effective_k);
        prefix_masses_per_pos.push(prefix_sum);
        retained_at_k.push(retained);
        records.push(rec);
    }

    drop(teacher);

    let (mean_retained_mass, p10_retained_mass, min_retained_mass) =
        compute_retained_mass_stats(&retained_at_k);

    let mut required_k_for_floor = vocab_size;
    for cand_k in 1..=vocab_size {
        let cand_masses: Vec<f32> = prefix_masses_per_pos
            .iter()
            .filter_map(|p| p.get(cand_k - 1).copied())
            .collect();
        let (cand_mean, cand_p10, _) = compute_retained_mass_stats(&cand_masses);
        if cand_mean >= coverage_floor && cand_p10 >= coverage_floor {
            required_k_for_floor = cand_k;
            break;
        }
    }

    let audit = TeacherCoverageAudit {
        top_k: effective_k,
        mean_retained_mass,
        p10_retained_mass,
        min_retained_mass,
        coverage_floor,
        required_k_for_floor,
    };

    if mean_retained_mass < coverage_floor || p10_retained_mass < coverage_floor {
        let achieved_coverage = mean_retained_mass.min(p10_retained_mass);
        return Err(JobError::CoverageFloorViolated {
            achieved_coverage,
            min_coverage_floor: coverage_floor,
            current_k: effective_k,
            suggested_k: required_k_for_floor,
        });
    }

    let ds = TeacherLogitDataset {
        vocab_size,
        top_k: effective_k,
        records,
        mean_retained_mass,
        p10_retained_mass,
    };
    let receipt = ds.write_to_safetensors(out_dataset_path)?;
    Ok((ds, receipt, audit))
}

/// Execute Phase 1 (`DistilPhase::TeacherLogitDump`).
///
/// Streams `corpus_tokens` through the teacher model at `teacher_checkpoint_path`,
/// writes `TeacherLogitDataset` to `out_dataset_path`, and drops the teacher.
///
/// # Errors
/// Returns [`JobError`] if loading the teacher or writing the dataset fails.
pub fn run_teacher_logit_dump(
    teacher_checkpoint_path: &Path,
    corpus_tokens: &[u32],
    top_k: usize,
    out_dataset_path: &Path,
) -> Result<(TeacherLogitDataset, WriterReceipt), JobError> {
    let (ds, receipt, _audit) = run_teacher_logit_dump_with_coverage_floor(
        teacher_checkpoint_path,
        corpus_tokens,
        top_k,
        0.0,
        out_dataset_path,
    )?;
    Ok((ds, receipt))
}

/// Evaluate `Op::KlToTeacher` + `Op::ChunkedCrossEntropy` (`alpha_kl * KL(P_T || P_S) + (1 - alpha_kl) * CE(y, P_S)`)
/// for a single token position and return `(kl_loss, total_loss, dlogits)`.
#[must_use]
pub fn kl_to_teacher_and_ce_loss_grad(
    student_logits: &[f32],
    rec: &TeacherPositionRecord,
    alpha_kl: f32,
) -> (f32, f32, Vec<f32>) {
    let vocab_size = student_logits.len().max(1);
    let max_s = student_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut s_probs: Vec<f32> = student_logits.iter().map(|&l| (l - max_s).exp()).collect();
    let sum_s = s_probs.iter().sum::<f32>().max(PROB_EPS);
    for p in &mut s_probs {
        *p = (*p / sum_s).max(PROB_EPS);
    }

    let max_t = rec
        .topk_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let t_topk_exp: Vec<f32> = rec.topk_logits.iter().map(|&l| (l - max_t).exp()).collect();
    let sum_t_topk = t_topk_exp.iter().sum::<f32>().max(PROB_EPS);
    let topk_mass = (1.0_f32 - rec.tail_mass).clamp(PROB_EPS, 1.0);
    let tail_count = vocab_size.saturating_sub(rec.topk_indices.len()).max(1);
    let tail_prob_each = (rec.tail_mass / usize_to_f32_bounded(tail_count)).max(PROB_EPS);

    let mut t_probs = vec![tail_prob_each; vocab_size];
    for (&idx_u32, &e) in rec.topk_indices.iter().zip(t_topk_exp.iter()) {
        let idx = idx_u32 as usize;
        if let Some(tp) = t_probs.get_mut(idx) {
            *tp = ((e / sum_t_topk) * topk_mass).max(PROB_EPS);
        }
    }
    let t_norm: f32 = t_probs.iter().sum::<f32>().max(PROB_EPS);
    for p in &mut t_probs {
        *p /= t_norm;
    }

    let mut kl_loss = 0.0_f32;
    for (&pt, &ps) in t_probs.iter().zip(s_probs.iter()) {
        if pt > PROB_EPS {
            kl_loss += pt * (pt / ps.max(PROB_EPS)).ln();
        }
    }
    kl_loss = kl_loss.max(0.0);

    let target_idx = (rec.target_token_id as usize).min(vocab_size - 1);
    let target_sp = s_probs.get(target_idx).copied().unwrap_or(PROB_EPS);
    let ce_loss = -target_sp.max(PROB_EPS).ln();
    let total_loss = alpha_kl * kl_loss + (1.0 - alpha_kl) * ce_loss;

    let mut dlogits = vec![0.0_f32; vocab_size];
    for (i, ((dl, &sp), &tp)) in dlogits
        .iter_mut()
        .zip(s_probs.iter())
        .zip(t_probs.iter())
        .enumerate()
    {
        let ce_target = if i == target_idx { 1.0_f32 } else { 0.0_f32 };
        let d_kl = sp - tp;
        let d_ce = sp - ce_target;
        *dl = alpha_kl * d_kl + (1.0 - alpha_kl) * d_ce;
    }
    (kl_loss, total_loss, dlogits)
}
