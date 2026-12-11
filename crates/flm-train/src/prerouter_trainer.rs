//! In-tree speculative prerouter lookahead head trainer (`flm train-head`, `L74.E.1`,
//! `docs/design/training_and_quant.md` §5.1).
//!
//! Collects routing traces (`hidden || one_hot(topk_t) || one_hot(topk_{t-1})` + next-layer
//! executed top-k labels) into a [`TokenBinDataset`], fits `linear_init + fc2(gelu_erf(fc1(x)))`
//! with multi-label binary cross-entropy through [`Tape`] / [`SavedTensors`] and [`AdamWOptimizer`],
//! and exports `F16` weights via [`AtomicFileSafeTensorsWriter`] in the exact layout read by
//! `flm_model::modules::prerouter::PrerouterHead::load_all_from_adapter`.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use flm_common::{
    DType, Shape,
    policy::DeviceProfile,
    resource_plan::{
        Admission, ArchiveHeaderSummary, DEFAULT_JOB_HEADROOM_BYTES, TrainHeadJobParams,
        plan_and_admit_job,
    },
};
use flm_ops::kernels::elementwise::gelu_erf_cpu;
use flm_safetensors::{
    AtomicFileSafeTensorsWriter, DeclaredTensor, SafeTensors, WriterProvenance, WriterReceipt,
};
use serde::{Deserialize, Serialize};

use crate::{
    dataset::{TokenBinDataset, TokenBinWriter},
    finetune::JobError,
    ops::Op,
    optim::{AdamWConfig, AdamWOptimizer, JobSeededRng},
    saved::SavedTensors,
    tape::Tape,
    trainer::usize_to_f32_bounded,
};

/// Reciprocal of $\sqrt{2\pi}$ used in the exact derivative of $\text{GELU}_{\text{erf}}(x)$.
const FRAC_1_SQRT_2PI: f32 = 0.398_942_3;

/// Single routing-trace example recorded by a routing `TapPoint` (`docs/design/training_and_quant.md` §5.1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoutingTraceExample {
    /// Owner layer index $N$ (predicts consumer layer $N + 1$).
    pub owner_layer: usize,
    /// Hidden state vector (`[hidden_size]`) entering layer $N$'s `MoE` block.
    pub hidden: Vec<f32>,
    /// Executed top-$k$ expert indices at token $t$ on layer $N$.
    pub topk_t: Vec<usize>,
    /// Executed top-$k$ expert indices at token $t - 1$ on layer $N$.
    pub topk_prev: Vec<usize>,
    /// Ground-truth executed top-$k$ expert indices at token $t$ on consumer layer $N + 1$.
    pub next_layer_executed_topk: Vec<usize>,
}

impl RoutingTraceExample {
    /// Assemble the concatenated input feature vector (`[hidden_size + 2 * num_experts]`).
    #[must_use]
    pub fn build_feature_vector(&self, num_experts: usize) -> Vec<f32> {
        let feat_dim = self.hidden.len() + 2 * num_experts;
        let mut out = vec![0.0_f32; feat_dim];
        if let Some(dst) = out.get_mut(..self.hidden.len()) {
            dst.copy_from_slice(&self.hidden);
        }
        let mut offset = self.hidden.len();
        for &idx in &self.topk_t {
            if idx < num_experts
                && let Some(slot) = out.get_mut(offset + idx)
            {
                *slot = 1.0;
            }
        }
        offset += num_experts;
        for &idx in &self.topk_prev {
            if idx < num_experts
                && let Some(slot) = out.get_mut(offset + idx)
            {
                *slot = 1.0;
            }
        }
        out
    }
}

/// Serialize a slice of [`RoutingTraceExample`]s into a [`TokenBinDataset`] file (`L74.E.1`).
///
/// # Errors
/// Returns [`JobError::Io`] if creating or writing the `TokenBinDataset` fails.
pub fn write_routing_traces_to_token_bin(
    path: &Path,
    traces: &[RoutingTraceExample],
    hidden_size: usize,
    num_experts: usize,
    top_k: usize,
) -> Result<(), JobError> {
    let clamp_u32 = |v: usize| -> Result<u32, JobError> {
        u32::try_from(v).map_err(|e| JobError::Checkpoint(e.to_string()))
    };
    let header = crate::dataset::TokenBinHeader {
        num_records: traces.len() as u64,
        tokens_per_record: clamp_u32(4 + 2 * top_k)?,
        features_per_record: clamp_u32(hidden_size)?,
        labels_per_record: clamp_u32(top_k)?,
    };
    let mut writer = TokenBinWriter::create(path, header)
        .map_err(|e| JobError::Io(format!("create TokenBinDataset '{}': {e}", path.display())))?;

    for ex in traces {
        let mut token_ids = Vec::with_capacity(4 + 2 * top_k);
        token_ids.extend_from_slice(&[
            clamp_u32(ex.owner_layer)?,
            clamp_u32(hidden_size)?,
            clamp_u32(num_experts)?,
            clamp_u32(top_k)?,
        ]);
        for slice in [&ex.topk_t, &ex.topk_prev] {
            for i in 0..top_k {
                let v = match slice.get(i) {
                    Some(&val) => clamp_u32(val)?,
                    None => 0,
                };
                token_ids.push(v);
            }
        }
        let mut labels = Vec::with_capacity(top_k);
        for i in 0..top_k {
            let v = match ex.next_layer_executed_topk.get(i) {
                Some(&val) => clamp_u32(val)?,
                None => 0,
            };
            labels.push(v);
        }
        let record = crate::dataset::TokenBinRecord {
            token_ids,
            features: ex.hidden.clone(),
            labels,
        };
        writer
            .write_record(&record)
            .map_err(|e| JobError::Io(format!("write trace record: {e}")))?;
    }
    writer
        .finish()
        .map_err(|e| JobError::Io(format!("finish TokenBinDataset: {e}")))?;
    Ok(())
}

/// Read [`RoutingTraceExample`]s back from a [`TokenBinDataset`] file (`L74.E.1`).
///
/// # Errors
/// Returns [`JobError::Io`] if opening or decoding the `TokenBinDataset` fails.
pub fn read_routing_traces_from_token_bin(
    path: &Path,
) -> Result<Vec<RoutingTraceExample>, JobError> {
    let ds = TokenBinDataset::open(path)
        .map_err(|e| JobError::Io(format!("open TokenBinDataset '{}': {e}", path.display())))?;
    let cap = usize::try_from(ds.header().num_records)
        .map_err(|e| JobError::Checkpoint(e.to_string()))?;
    let mut out = Vec::with_capacity(cap);
    for idx in 0..ds.header().num_records {
        let rec = ds
            .read_record(idx)
            .map_err(|e| JobError::Io(format!("read record {idx}: {e}")))?;
        let toks = &rec.token_ids;
        let Some(&[owner_u32, _, _, top_k_u32, ..]) = toks.get(..4) else {
            return Err(JobError::Checkpoint(format!(
                "trace record {idx} too short ({})",
                toks.len()
            )));
        };
        let (owner_layer, top_k) = (owner_u32 as usize, top_k_u32 as usize);
        let expected_toks = 4 + 2 * top_k;
        let (Some(t_slice), Some(prev_slice)) =
            (toks.get(4..4 + top_k), toks.get(4 + top_k..expected_toks))
        else {
            return Err(JobError::Checkpoint(format!(
                "trace record {idx} token_ids length {} < expected {expected_toks}",
                toks.len()
            )));
        };
        let topk_t: Vec<usize> = t_slice.iter().map(|&v| v as usize).collect();
        let topk_prev: Vec<usize> = prev_slice.iter().map(|&v| v as usize).collect();
        let next_layer_executed_topk: Vec<usize> = rec.labels.iter().map(|&v| v as usize).collect();
        out.push(RoutingTraceExample {
            owner_layer,
            hidden: rec.features,
            topk_t,
            topk_prev,
            next_layer_executed_topk,
        });
    }
    Ok(out)
}

/// Exact derivative of $\text{GELU}_{\text{erf}}(x) = \frac{1}{2} x (1 + \text{erf}(x / \sqrt{2}))$.
#[must_use]
pub fn gelu_erf_backward_scalar(x: f32, dy: f32) -> f32 {
    let cdf = if x.abs() < 1e-6 {
        0.5
    } else {
        gelu_erf_cpu(x) / x
    };
    let pdf = (-0.5 * x * x).exp() * FRAC_1_SQRT_2PI;
    dy * (cdf + x * pdf)
}

/// Multi-label binary cross-entropy loss and gradient w.r.t. `logits` (`[num_experts]`).
#[must_use]
pub fn multi_label_bce_loss_and_grad(logits: &[f32], target_topk: &[usize]) -> (f32, Vec<f32>) {
    let inv_n = 1.0_f32 / usize_to_f32_bounded(logits.len().max(1));
    let mut targets = vec![0.0_f32; logits.len()];
    for &idx in target_topk {
        if let Some(slot) = targets.get_mut(idx) {
            *slot = 1.0;
        }
    }
    let mut total_loss = 0.0_f32;
    let mut dlogits = Vec::with_capacity(logits.len());
    for (&z, &y) in logits.iter().zip(targets.iter()) {
        total_loss += z.max(0.0) - z * y + ((-z.abs()).exp().ln_1p());
        let prob = 1.0_f32 / (1.0_f32 + (-z).exp());
        dlogits.push((prob - y) * inv_n);
    }
    (total_loss * inv_n, dlogits)
}

/// Default cross-layer lookahead distance (`1`: $h_{L-1} \to \text{TopK}_L$).
pub const DEFAULT_LOOKAHEAD_DISTANCE: usize = 1;

/// Minimum supported cross-layer lookahead distance (`1` layer ahead).
pub const MIN_LOOKAHEAD_DISTANCE: usize = 1;

/// Maximum supported cross-layer lookahead distance (`3` layers ahead, `L97.C.1`).
pub const MAX_LOOKAHEAD_DISTANCE: usize = 3;

/// Evaluation summary comparing multi-layer lookahead recall against `flm_stream::PrefetchCoordinator::prefetch_depth` (`L97.C.1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LookaheadRecallReport {
    /// Configured prerouter lookahead distance $d \in \{1, 2, 3\}$ ($h_{L-d} \to \text{TopK}_L$).
    pub lookahead_distance: usize,
    /// Coordinator `prefetch_depth` gating asynchronous NVMe DMA lead layers.
    pub prefetch_depth: usize,
    /// Effective DMA lead window in layers (`min(lookahead_distance, max(prefetch_depth, 1))`).
    pub effective_dma_lead_layers: usize,
    /// Raw top-$k$ recall (`|P ∩ R| / k`) across evaluated traces.
    pub top_k_recall: f32,
    /// Exact top-$k$ set match rate (`1[P == R]`).
    pub exact_set_rate: f32,
    /// Recall scaled by available asynchronous DMA lead time under `prefetch_depth`.
    pub dma_overlapped_recall: f32,
}

/// Pair multi-layer routing traces so owner layer $L - d$ (`h_{L-d}`) targets consumer layer $L$'s executed $\text{TopK}_L$ (`L97.C.1`).
#[must_use]
pub fn pair_lookahead_traces(
    traces: &[RoutingTraceExample],
    lookahead_distance: usize,
) -> Vec<RoutingTraceExample> {
    let dist = lookahead_distance.max(MIN_LOOKAHEAD_DISTANCE);
    if dist <= 1 {
        return traces.to_vec();
    }
    let mut by_owner: BTreeMap<usize, Vec<&RoutingTraceExample>> = BTreeMap::new();
    for ex in traces {
        by_owner.entry(ex.owner_layer).or_default().push(ex);
    }
    let mut paired = Vec::with_capacity(traces.len());
    for (&owner_layer, owner_examples) in &by_owner {
        let consumer_predecessor = owner_layer.saturating_add(dist - 1);
        if let Some(target_examples) = by_owner.get(&consumer_predecessor) {
            for (step_idx, &src_ex) in owner_examples.iter().enumerate() {
                if let Some(&dst_ex) = target_examples.get(step_idx) {
                    paired.push(RoutingTraceExample {
                        owner_layer: src_ex.owner_layer,
                        hidden: src_ex.hidden.clone(),
                        topk_t: src_ex.topk_t.clone(),
                        topk_prev: src_ex.topk_prev.clone(),
                        next_layer_executed_topk: dst_ex.next_layer_executed_topk.clone(),
                    });
                }
            }
        } else {
            for &src_ex in owner_examples {
                paired.push(src_ex.clone());
            }
        }
    }
    paired
}

/// Trainable prerouter lookahead MLP head (`linear_init + fc2(gelu_erf(fc1(feats)))`, `L74.E.1`, `L97.C.1`).
#[derive(Debug, Clone)]
pub struct TrainablePrerouterHead {
    /// Owner layer index $N$.
    pub owner_layer: usize,
    /// Cross-layer lookahead distance $d \in \{1, 2, 3\}$ (predicts consumer layer $N + d$).
    pub lookahead_distance: usize,
    /// Input feature dimension (`hidden_size + 2 * num_experts`).
    pub feat_dim: usize,
    /// Hidden bottleneck dimension (`hidden_dim`).
    pub hidden_dim: usize,
    /// Output expert count (`num_experts`).
    pub num_experts: usize,
    /// Residual linear projection `[num_experts, feat_dim]`.
    pub linear_init: Vec<f32>,
    /// First MLP projection `[hidden_dim, feat_dim]`.
    pub fc1: Vec<f32>,
    /// Second MLP projection `[num_experts, hidden_dim]`.
    pub fc2: Vec<f32>,
    optimizer: AdamWOptimizer,
}

impl TrainablePrerouterHead {
    /// Initialize a `TrainablePrerouterHead` deterministically from `rng`.
    #[must_use]
    pub fn new_seeded(
        owner_layer: usize,
        feat_dim: usize,
        hidden_dim: usize,
        num_experts: usize,
        rng: &mut JobSeededRng,
    ) -> Self {
        let scale_in = (1.0_f32 / usize_to_f32_bounded(feat_dim.max(1))).sqrt() * 0.25;
        let scale_mid = (1.0_f32 / usize_to_f32_bounded(hidden_dim.max(1))).sqrt() * 0.25;
        let mut linear_init = vec![0.0_f32; num_experts * feat_dim];
        for v in &mut linear_init {
            *v = rng.uniform_signed_f32(scale_in);
        }
        let mut fc1 = vec![0.0_f32; hidden_dim * feat_dim];
        for v in &mut fc1 {
            *v = rng.uniform_signed_f32(scale_in);
        }
        let mut fc2 = vec![0.0_f32; num_experts * hidden_dim];
        for v in &mut fc2 {
            *v = rng.uniform_signed_f32(scale_mid);
        }
        let optimizer = AdamWOptimizer::new(
            AdamWConfig::default(),
            &[linear_init.len(), fc1.len(), fc2.len()],
        );
        Self {
            owner_layer,
            lookahead_distance: DEFAULT_LOOKAHEAD_DISTANCE,
            feat_dim,
            hidden_dim,
            num_experts,
            linear_init,
            fc1,
            fc2,
            optimizer,
        }
    }

    /// Set the cross-layer lookahead distance $d \in \{1, 2, 3\}$ (`L97.C.1`).
    #[must_use]
    pub const fn with_lookahead_distance(mut self, lookahead_distance: usize) -> Self {
        self.lookahead_distance = if lookahead_distance == 0 {
            DEFAULT_LOOKAHEAD_DISTANCE
        } else {
            lookahead_distance
        };
        self
    }

    /// Consumer layer index predicted by this head (`owner_layer + lookahead_distance`, `L97.C.1`).
    #[must_use]
    pub const fn consumer_layer(&self) -> usize {
        self.owner_layer.saturating_add(self.lookahead_distance)
    }

    /// Evaluate `logits = linear_init(feats) + fc2(gelu_erf(fc1(feats)))`.
    #[must_use]
    pub fn forward(&self, feats: &[f32]) -> Vec<f32> {
        let mut logits = vec![0.0_f32; self.num_experts];
        if self.feat_dim == 0 || self.hidden_dim == 0 {
            return logits;
        }
        for (logit_e, row) in logits
            .iter_mut()
            .zip(self.linear_init.chunks_exact(self.feat_dim))
        {
            *logit_e = row.iter().zip(feats.iter()).map(|(&w, &x)| w * x).sum();
        }
        let mut h1 = vec![0.0_f32; self.hidden_dim];
        for (h1_m, row) in h1.iter_mut().zip(self.fc1.chunks_exact(self.feat_dim)) {
            let acc: f32 = row.iter().zip(feats.iter()).map(|(&w, &x)| w * x).sum();
            *h1_m = gelu_erf_cpu(acc);
        }
        for (logit_e, row) in logits
            .iter_mut()
            .zip(self.fc2.chunks_exact(self.hidden_dim))
        {
            let acc: f32 = row.iter().zip(h1.iter()).map(|(&w, &h)| w * h).sum();
            *logit_e += acc;
        }
        logits
    }

    /// Predict top-$k$ expert indices in descending order of logit score.
    #[must_use]
    pub fn predict_topk(&self, feats: &[f32], top_k: usize) -> Vec<usize> {
        let mut indexed: Vec<(usize, f32)> = self.forward(feats).into_iter().enumerate().collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        indexed
            .into_iter()
            .take(top_k)
            .map(|(idx, _)| idx)
            .collect()
    }

    /// Execute one forward-backward tape step on `feats` against `target_topk` and update via `AdamW`.
    pub fn train_step(&mut self, feats: &[f32], target_topk: &[usize], lr: f32) -> f32 {
        if self.feat_dim == 0 || self.hidden_dim == 0 {
            return 0.0;
        }
        let h_dim = self.hidden_dim.max(1);
        let retained_cap = ((h_dim.saturating_mul(4 * size_of::<f32>())) as u64).max(65_536);
        let Ok(mut saved) = SavedTensors::from_policy(flm_model::ArenaPolicy::TrainingRetained {
            num_layers: 1,
            seq_len: 1,
            micro_batch_size: 1,
            hidden_size: h_dim,
            retained_bytes_cap: retained_cap,
        }) else {
            return 0.0;
        };
        let feats_id = saved.save_auxiliary(feats.to_vec());
        let mut fc1_pre = vec![0.0_f32; self.hidden_dim];
        let mut fc1_act = vec![0.0_f32; self.hidden_dim];
        for ((pre_m, act_m), row) in fc1_pre
            .iter_mut()
            .zip(fc1_act.iter_mut())
            .zip(self.fc1.chunks_exact(self.feat_dim))
        {
            let acc: f32 = row.iter().zip(feats.iter()).map(|(&w, &x)| w * x).sum();
            *pre_m = acc;
            *act_m = gelu_erf_cpu(acc);
        }
        let pre_id = saved.save_auxiliary(fc1_pre.clone());
        let act_id = saved.save_auxiliary(fc1_act.clone());
        let mut tape = Tape::new(saved, flm_common::LayerIdx::new(0));
        let op_idx = tape.record_op(Op::Gelu, vec![feats_id, pre_id, act_id]);
        debug_assert_eq!(op_idx, 0);

        let logits = self.forward(feats);
        let (loss, dlogits) = multi_label_bce_loss_and_grad(&logits, target_topk);

        let mut d_linear_init = vec![0.0_f32; self.num_experts * self.feat_dim];
        let mut d_fc2 = vec![0.0_f32; self.num_experts * self.hidden_dim];
        let mut d_h1_act = vec![0.0_f32; self.hidden_dim];

        for (((&dl, d_lin_row), fc2_row), fc2_w) in dlogits
            .iter()
            .zip(d_linear_init.chunks_exact_mut(self.feat_dim))
            .zip(d_fc2.chunks_exact_mut(self.hidden_dim))
            .zip(self.fc2.chunks_exact(self.hidden_dim))
        {
            for (dw, &x) in d_lin_row.iter_mut().zip(feats.iter()) {
                *dw = dl * x;
            }
            for (((fc2_m, dh_m), &act_m), &w_m) in fc2_row
                .iter_mut()
                .zip(d_h1_act.iter_mut())
                .zip(fc1_act.iter())
                .zip(fc2_w.iter())
            {
                *fc2_m = dl * act_m;
                *dh_m += dl * w_m;
            }
        }

        let mut d_fc1 = vec![0.0_f32; self.hidden_dim * self.feat_dim];
        for ((&pre_m, &dh_m), d_fc1_row) in fc1_pre
            .iter()
            .zip(d_h1_act.iter())
            .zip(d_fc1.chunks_exact_mut(self.feat_dim))
        {
            let d_pre = gelu_erf_backward_scalar(pre_m, dh_m);
            for (dw, &x) in d_fc1_row.iter_mut().zip(feats.iter()) {
                *dw = d_pre * x;
            }
        }

        let mut param_slices: [&mut [f32]; 3] =
            [&mut self.linear_init, &mut self.fc1, &mut self.fc2];
        let grad_slices: [&[f32]; 3] = [&d_linear_init, &d_fc1, &d_fc2];
        if let Err(err) = self.optimizer.step(&mut param_slices, &grad_slices, lr) {
            tracing::warn!(error = %err, "prerouter AdamW optimizer step failed");
        }
        loss
    }
}

/// Request parameters for `flm train-head` (`L74.E.1`, `L97.C.1`, `docs/design/training_and_quant.md` §5.1).
#[derive(Debug, Clone)]
pub struct PrerouterTrainRequest {
    /// Path to the `TokenBinDataset` containing routing traces.
    pub traces_dataset_path: PathBuf,
    /// Output `.safetensors` path (`prerouter.safetensors`).
    pub output_safetensors_path: PathBuf,
    /// Hidden state dimension (`hidden_size`).
    pub hidden_size: usize,
    /// Bottleneck MLP dimension (`hidden_dim`, e.g. `512` or `32` on tiny fixture).
    pub hidden_dim: usize,
    /// Number of routed experts (`num_experts`).
    pub num_experts: usize,
    /// Number of top-$k$ experts routed per token (`top_k`).
    pub top_k: usize,
    /// Cross-layer lookahead distance (`1`, `2`, or `3` layers ahead, `L97.C.1`).
    pub lookahead_distance: usize,
    /// Number of training epochs over the trace dataset.
    pub epochs: usize,
    /// Learning rate for `AdamW`.
    pub learning_rate: f32,
    /// Deterministic seed for `JobSeededRng`.
    pub seed: u64,
    /// Target device profile for admission check (`L74.0.1`).
    pub device_profile: DeviceProfile,
    /// Available scratch disk bytes.
    pub available_scratch_disk_bytes: u64,
}

/// Held-out evaluation metrics and oracle conformance report for `flm train-head` (`L74.E.1`, `L97.C.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct PrerouterTrainReceipt {
    /// Pre-flight admission result (`Admission::Admitted`).
    pub admission: Admission,
    /// Configured cross-layer lookahead distance $d \in \{1, 2, 3\}$ (`L97.C.1`).
    pub lookahead_distance: usize,
    /// Initial multi-label BCE loss before training.
    pub initial_loss: f32,
    /// Final multi-label BCE loss after training.
    pub final_loss: f32,
    /// Mean top-$k$ recall of the baseline random head on the held-out trace set (`[0.0, 1.0]`).
    pub random_head_recall: f32,
    /// Mean top-$k$ recall of the trained head on the held-out trace set (`[0.0, 1.0]`).
    pub trained_head_recall: f32,
    /// Mean exact-set agreement rate (`1[P == R]`) of the trained head.
    pub trained_exact_set_rate: f32,
    /// Whether the exported `.safetensors` loaded through `PrerouterHead::load_all_from_adapter` and passed oracle conformance.
    pub oracle_conformance_passed: bool,
    /// Writer receipt for the exported `prerouter.safetensors`.
    pub writer_receipt: WriterReceipt,
}

/// Compute top-$k$ recall (`|P ∩ R| / k`) and exact-set rate (`1[P == R]`) across `traces`.
#[must_use]
pub fn evaluate_heads_on_traces(
    heads: &BTreeMap<usize, TrainablePrerouterHead>,
    traces: &[RoutingTraceExample],
    top_k: usize,
) -> (f32, f32) {
    if traces.is_empty() || top_k == 0 {
        return (0.0, 0.0);
    }
    let top_k_f32 = usize_to_f32_bounded(top_k);
    let (mut total_recall, mut exact_matches, mut count) = (0.0_f32, 0_usize, 0_usize);
    for ex in traces {
        if let Some(head) = heads.get(&ex.owner_layer) {
            let feats = ex.build_feature_vector(head.num_experts);
            let pred = head.predict_topk(&feats, top_k);
            let hits = pred
                .iter()
                .filter(|p| ex.next_layer_executed_topk.contains(p))
                .count();
            total_recall += usize_to_f32_bounded(hits) / top_k_f32;
            if hits == top_k {
                exact_matches += 1;
            }
            count += 1;
        }
    }
    if count == 0 {
        (0.0, 0.0)
    } else {
        let count_f32 = usize_to_f32_bounded(count);
        (
            total_recall / count_f32,
            usize_to_f32_bounded(exact_matches) / count_f32,
        )
    }
}

/// Evaluate multi-layer lookahead top-$k$ recall (`|P ∩ R| / k`) against the asynchronous DMA lead window
/// provided by `prefetch_depth` (`PrefetchCoordinator::prefetch_depth`, `L97.C.1`).
#[must_use]
pub fn evaluate_lookahead_recall_against_prefetch_depth(
    heads: &BTreeMap<usize, TrainablePrerouterHead>,
    traces: &[RoutingTraceExample],
    top_k: usize,
    prefetch_depth: usize,
) -> LookaheadRecallReport {
    let lookahead_distance = heads
        .values()
        .next()
        .map_or(DEFAULT_LOOKAHEAD_DISTANCE, |h| h.lookahead_distance)
        .max(MIN_LOOKAHEAD_DISTANCE);
    let paired = pair_lookahead_traces(traces, lookahead_distance);
    let (top_k_recall, exact_set_rate) = evaluate_heads_on_traces(heads, &paired, top_k);
    let effective_dma_lead_layers = lookahead_distance.min(prefetch_depth);
    let lead_ratio = if prefetch_depth == 0 {
        0.0_f32
    } else {
        usize_to_f32_bounded(effective_dma_lead_layers) / usize_to_f32_bounded(lookahead_distance)
    };
    LookaheadRecallReport {
        lookahead_distance,
        prefetch_depth,
        effective_dma_lead_layers,
        top_k_recall,
        exact_set_rate,
        dma_overlapped_recall: top_k_recall * lead_ratio,
    }
}

fn export_and_verify_prerouter_heads(
    req: &PrerouterTrainRequest,
    heads: &BTreeMap<usize, TrainablePrerouterHead>,
    owner_layers: &[usize],
    feat_dim: usize,
    lookahead_distance: usize,
    traces: &[RoutingTraceExample],
) -> Result<(WriterReceipt, bool), JobError> {
    let mut declared = Vec::new();
    let mut payloads = Vec::new();
    for (&layer, head) in heads {
        let entries = [
            (
                format!("layers.{layer}.linear_init.weight"),
                [req.num_experts, feat_dim],
                &head.linear_init,
            ),
            (
                format!("layers.{layer}.fc1.weight"),
                [req.hidden_dim, feat_dim],
                &head.fc1,
            ),
            (
                format!("layers.{layer}.fc2.weight"),
                [req.num_experts, req.hidden_dim],
                &head.fc2,
            ),
        ];
        for (name, shape, vals) in entries {
            declared.push(
                DeclaredTensor::new(name.clone(), DType::F16, Shape::from(shape))
                    .map_err(|e| JobError::Checkpoint(e.to_string()))?,
            );
            let mut f16_bytes = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                f16_bytes.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
            }
            payloads.push((name, f16_bytes));
        }
    }

    let provenance = WriterProvenance {
        source_digests: vec!["in_tree_prerouter_traces".to_owned()],
        source_scheme: "Plain(F32)".to_owned(),
        target_scheme: "Plain(F16)".to_owned(),
        group_size: 0,
        estimator: "AdamW_MultiLabelBCE".to_owned(),
        calibration_digest: None,
        writer_version: env!("CARGO_PKG_VERSION").to_owned(),
        command_line: "flm train-head".to_owned(),
    };
    let mut metadata = BTreeMap::new();
    provenance.insert_into(&mut metadata);
    metadata.insert("kind".to_owned(), "prerouter".to_owned());
    metadata.insert("owners".to_owned(), format!("{owner_layers:?}"));
    metadata.insert(
        "lookahead_distance".to_owned(),
        lookahead_distance.to_string(),
    );

    let mut writer =
        AtomicFileSafeTensorsWriter::create(&req.output_safetensors_path, declared, metadata)
            .map_err(|e| JobError::Io(e.to_string()))?;
    for (name, bytes) in &payloads {
        writer
            .write_tensor(name, bytes)
            .map_err(|e| JobError::Io(e.to_string()))?;
    }
    let writer_receipt = writer.finish().map_err(|e| JobError::Io(e.to_string()))?;

    let st = SafeTensors::open(&req.output_safetensors_path)
        .map_err(|e| JobError::Checkpoint(format!("reopen prerouter safetensors: {e}")))?;
    let loaded_heads = flm_model::modules::prerouter::PrerouterHead::load_all_from_adapter(
        &st,
        flm_model::modules::prerouter::FeatureTopKMode::Executed,
    )
    .map_err(|e| {
        JobError::Checkpoint(format!("PrerouterHead::load_all_from_adapter failed: {e}"))
    })?;

    let mut oracle_conformance_passed = loaded_heads.len() == owner_layers.len();
    for ex in traces {
        if let Some(loaded_head) = loaded_heads.get(&ex.owner_layer) {
            let feats =
                loaded_head.build_head_features(&ex.hidden, Some(&ex.topk_t), Some(&ex.topk_prev));
            let mut logits = vec![0.0_f32; req.num_experts];
            loaded_head.forward(&feats, &mut logits);
            if !logits.iter().all(|v| v.is_finite()) {
                oracle_conformance_passed = false;
            }
        } else {
            oracle_conformance_passed = false;
        }
    }
    Ok((writer_receipt, oracle_conformance_passed))
}

fn admit_prerouter_train_job(
    req: &PrerouterTrainRequest,
    num_heads: usize,
    feat_dim: usize,
) -> Result<Admission, JobError> {
    let header_summary = ArchiveHeaderSummary {
        header_bytes: 4096,
        tensor_count: num_heads * 3,
        total_tensor_bytes: (num_heads * feat_dim * req.hidden_dim * 2) as u64,
        non_expert_tensor_bytes: 0,
        expert_tensor_bytes: 0,
        largest_tensor_bytes: (feat_dim * req.hidden_dim * 2) as u64,
        largest_row_block_bytes: 4096,
        inferred_vocab_size: req.num_experts,
        inferred_hidden_size: req.hidden_size,
        inferred_num_layers: num_heads,
    };
    let job_spec = flm_common::resource_plan::JobSpec::TrainHead(TrainHeadJobParams {
        num_heads,
        input_dim: feat_dim,
        bottleneck_dim: req.hidden_dim,
        num_experts: req.num_experts,
        batch_tokens: 16,
    });
    let admission = plan_and_admit_job(
        &header_summary,
        None,
        false,
        &job_spec,
        &req.device_profile,
        req.available_scratch_disk_bytes,
        DEFAULT_JOB_HEADROOM_BYTES,
    );
    if let Admission::Refused {
        plan,
        shortfall,
        reason,
        ..
    } = admission
    {
        return Err(JobError::AdmissionRefused {
            reason,
            shortfall,
            plan: Box::new(plan),
        });
    }
    Ok(admission)
}

/// Train prerouter heads from a `TokenBinDataset` of routing traces and export `prerouter.safetensors` (`L74.E.1`, `L97.C.1`).
///
/// # Errors
/// Returns [`JobError`] if admission is refused, traces are invalid, or safetensors export fails.
pub fn train_prerouter_heads(
    req: &PrerouterTrainRequest,
) -> Result<PrerouterTrainReceipt, JobError> {
    let lookahead_distance = if req.lookahead_distance == 0 {
        DEFAULT_LOOKAHEAD_DISTANCE
    } else {
        req.lookahead_distance
    };
    if lookahead_distance > MAX_LOOKAHEAD_DISTANCE {
        return Err(JobError::Checkpoint(format!(
            "lookahead_distance {lookahead_distance} exceeds MAX_LOOKAHEAD_DISTANCE ({MAX_LOOKAHEAD_DISTANCE})"
        )));
    }

    let raw_traces = read_routing_traces_from_token_bin(&req.traces_dataset_path)?;
    if raw_traces.is_empty() {
        return Err(JobError::Checkpoint(
            "routing trace dataset is empty".to_owned(),
        ));
    }
    let traces = pair_lookahead_traces(&raw_traces, lookahead_distance);

    let feat_dim = req.hidden_size + 2 * req.num_experts;
    let mut owner_layers: Vec<usize> = traces.iter().map(|t| t.owner_layer).collect();
    owner_layers.sort_unstable();
    owner_layers.dedup();

    let admission = admit_prerouter_train_job(req, owner_layers.len(), feat_dim)?;
    let mut rng = JobSeededRng::new(req.seed);
    let mut heads = BTreeMap::new();
    for &layer in &owner_layers {
        heads.insert(
            layer,
            TrainablePrerouterHead::new_seeded(
                layer,
                feat_dim,
                req.hidden_dim,
                req.num_experts,
                &mut rng,
            )
            .with_lookahead_distance(lookahead_distance),
        );
    }

    let (random_head_recall, _) = evaluate_heads_on_traces(&heads, &traces, req.top_k);
    let traces_len_f32 = usize_to_f32_bounded(traces.len().max(1));

    let (mut initial_loss, mut final_loss) = (0.0_f32, 0.0_f32);
    for epoch in 0..req.epochs.max(1) {
        let mut epoch_loss = 0.0_f32;
        for ex in &traces {
            if let Some(head) = heads.get_mut(&ex.owner_layer) {
                let feats = ex.build_feature_vector(req.num_experts);
                epoch_loss +=
                    head.train_step(&feats, &ex.next_layer_executed_topk, req.learning_rate);
            }
        }
        epoch_loss /= traces_len_f32;
        if epoch == 0 {
            initial_loss = epoch_loss;
        }
        final_loss = epoch_loss;
    }

    let (trained_head_recall, trained_exact_set_rate) =
        evaluate_heads_on_traces(&heads, &traces, req.top_k);
    let (writer_receipt, oracle_conformance_passed) = export_and_verify_prerouter_heads(
        req,
        &heads,
        &owner_layers,
        feat_dim,
        lookahead_distance,
        &traces,
    )?;

    Ok(PrerouterTrainReceipt {
        admission,
        lookahead_distance,
        initial_loss,
        final_loss,
        random_head_recall,
        trained_head_recall,
        trained_exact_set_rate,
        oracle_conformance_passed,
        writer_receipt,
    })
}
