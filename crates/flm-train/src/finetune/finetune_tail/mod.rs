//! Submodule `finetune_tail` extracted from `finetune.rs` (`L74.D.4`, `L172.D.2`, `Wave 3D`).

use std::sync::Arc;

use super::{
    Admission, BTreeMap, CONVERSATION_ADAPTERS_FILENAME, DType, DURABLE_LEDGER_FILENAME,
    DURABLE_LEDGER_TMP_FILENAME, Deserialize, DevicePauseReason, DeviceStatusPolicy,
    DeviceStatusSnapshot, Digest, ExecutionClass, ExecutionControlHandle, FinetuneJobReceipt,
    FinetuneJobRequest, FinetuneJobStatus, FinetuneMomentBuffers, FinetuneStepCheckpoint, JobError,
    JobResourceLimits, JobSeededRng, LoadedAdapterBundle, PEFT_ADAPTER_WEIGHTS_FILENAME, Path,
    PathBuf, PeftAdapterBundleSpec, PeftExportDescriptor, STEP_ADAPTER_DIR_NAME,
    STEP_CHECKPOINT_FILENAME, STEP_CKPT_TMP_FILENAME, SafeTensors, Serialize, Sha256,
    StepBoundaryDecision, TinyCpuTrainer, TinyTrainConfig, build_paused_receipt,
    persist_step_checkpoint_and_ledger, plan_finetune_job, write_peft_adapter_bundle,
};
#[cfg(test)]
use super::{AtomicFileSafeTensorsWriter, DeclaredTensor, Shape};
use crate::{
    backward::{BackwardBackend, LoraModelDimensions},
    optim::{AdamWConfig, LrSchedule, MicroBatchAccumulator},
    student::{HF_CONFIG_JSON_FILENAME, STUDENT_SAFETENSORS_FILENAME},
    tape::Tape,
    trainer::{
        ALL_LORA_PROJECTION_TARGETS, FrozenLinear4Bit, GpuLoraTrainer, LoraAdapterGradients,
        LoraOptimizerMoments, LoraProjectionTarget, LoraStepParams, MultiTargetLoraConfig,
        usize_to_f32_bounded,
    },
};

const TENSOR_EMBED_TOKENS: &str = "model.embed_tokens.weight";
const TENSOR_FINAL_NORM: &str = "model.norm.weight";
const TENSOR_LM_HEAD: &str = "lm_head.weight";
const SHARDED_SAFETENSORS_INDEX_FILENAME: &str = "model.safetensors.index.json";
const HASH_READ_CHUNK_BYTES: usize = 16_384;
const SHA256_HEX_LEN: usize = 64;
const LAYER_PREFIX: &str = "model.layers.";
const SFX_WEIGHT: &str = ".weight";
const SFX_QWEIGHT: &str = ".qweight";
const SFX_SCALES: &str = ".scales";
const SFX_BIASES: &str = ".biases";
const NORM_INPUT: &str = "input_layernorm";
const NORM_POST_ATTN: &str = "post_attention_layernorm";
const LEGACY_ATTN_PROJ: &str = "attn_proj";
const EXT_SAFETENSORS: &str = "safetensors";
const DEFAULT_ADAPTER_NAME: &str = "adapter";
const ERR_MISSING_DATASET_PATH: &str = "dataset_jsonl_path is required (None provided)";
const ERR_EMPTY_RECORDS: &str = "dataset_records is empty";
const MIN_RETAINED_ARENA_BYTES: u64 = 65_536;
const DEFAULT_CATALOG_RANK: usize = 16;
const SAFETENSORS_HEADER_SLOP_BYTES: u64 = 2048;
const MAX_SCRATCH_WALK_DEPTH: usize = 64;

pub(super) fn resolve_in_dir(path: &Path, filename: &str) -> PathBuf {
    if path.is_dir() {
        path.join(filename)
    } else {
        path.to_path_buf()
    }
}

pub(super) fn parent_or_dir(path: &Path) -> Option<&Path> {
    path.is_dir().then_some(path).or_else(|| path.parent())
}

pub(super) fn done_receipt(
    req: &FinetuneJobRequest,
    admission: Admission,
    loss_history: Vec<f32>,
    (completed_steps, resumed_from_step): (usize, Option<usize>),
    (step_checkpoint_path, durable_ledger_path): (PathBuf, PathBuf),
) -> FinetuneJobReceipt {
    let initial_loss = loss_history.first().copied().unwrap_or(0.0);
    FinetuneJobReceipt {
        execution_class: ExecutionClass::TrainLora,
        admission,
        status: FinetuneJobStatus::Completed,
        initial_loss,
        final_loss: loss_history.last().copied().unwrap_or(initial_loss),
        loss_history,
        completed_steps,
        resumed_from_step,
        step_checkpoint_path,
        durable_ledger_path,
        output_adapter_dir: req.output_adapter_dir.clone(),
        pause_reason: None,
    }
}

use checkpoint_io::{
    BaseCheckpointTopology, FinetuneDatasetBatch, hash_referenced_safetensors_shards,
    load_dataset_records, load_st_into_gpu, load_st_into_tiny, probe_base_checkpoint_topology,
    resolve_checkpoint_layer_archs, resolve_gqa_heads,
};

mod catalog;
mod checkpoint_io;
pub use catalog::{AdapterCatalogEntry, ConversationAdapterStore, list_adapters_in_dir};

pub(super) fn open_base_safetensors(
    base_checkpoint_path: &Path,
) -> Result<Option<SafeTensors>, JobError> {
    if base_checkpoint_path.is_dir() {
        if !SafeTensors::has_weights_in_dir(base_checkpoint_path) {
            return Err(JobError::Checkpoint(format!(
                "base checkpoint directory '{}' contains neither '{STUDENT_SAFETENSORS_FILENAME}' nor '{SHARDED_SAFETENSORS_INDEX_FILENAME}'",
                base_checkpoint_path.display()
            )));
        }
        return SafeTensors::open(base_checkpoint_path)
            .map(Some)
            .map_err(|e| JobError::Checkpoint(e.to_string()));
    }
    if base_checkpoint_path.exists() {
        return SafeTensors::open(base_checkpoint_path)
            .map(Some)
            .map_err(|e| JobError::Checkpoint(e.to_string()));
    }
    Ok(None)
}

pub(super) fn hash_file_into(path: &Path, hasher: &mut Sha256) -> Result<bool, JobError> {
    if !path.is_file() {
        return Ok(false);
    }
    let io_err =
        |op: &str, e: std::io::Error| JobError::Io(format!("{op} '{}': {e}", path.display()));
    let mut f = std::fs::File::open(path).map_err(|e| io_err("open", e))?;
    let mut buf = [0_u8; HASH_READ_CHUNK_BYTES];
    loop {
        let n = std::io::Read::read(&mut f, &mut buf).map_err(|e| io_err("read", e))?;
        if n == 0 {
            return Ok(true);
        }
        if let Some(slice) = buf.get(..n) {
            hasher.update(slice);
        }
    }
}

pub(super) fn hash_frozen_lin(lin: &FrozenLinear4Bit, h: &mut Sha256) {
    h.update(bytemuck::cast_slice::<u32, u8>(&lin.quantized.w_q));
    h.update(bytemuck::cast_slice::<f32, u8>(&lin.quantized.scales));
    h.update(bytemuck::cast_slice::<f32, u8>(&lin.quantized.biases));
}

pub(super) fn hash_runner_weights(runner: &ActiveFinetuneRunner, h: &mut Sha256) {
    let hf = |v: &[f32], h: &mut Sha256| h.update(bytemuck::cast_slice::<f32, u8>(v));
    match runner {
        ActiveFinetuneRunner::Mt(r) => {
            hf(&r.0.embeddings, h);
            hf(&r.0.final_norm, h);
            hash_frozen_lin(&r.0.lm_head, h);
            for l in &r.0.layers {
                hf(&l.input_layernorm, h);
                hf(&l.post_attention_layernorm, h);
                l.projections.iter().for_each(|p| hash_frozen_lin(p, h));
            }
        }
        ActiveFinetuneRunner::Tiny(r) => {
            hf(&r.0.embeddings, h);
            hf(&r.0.final_norm, h);
            hash_frozen_lin(&r.0.lm_head, h);
            for l in &r.0.layers {
                hf(&l.input_layernorm, h);
                hf(&l.post_attention_layernorm, h);
                for p in [&l.attn_proj, &l.gate_proj, &l.up_proj, &l.down_proj] {
                    hash_frozen_lin(p, h);
                }
            }
        }
    }
}

pub(super) fn compute_base_checkpoint_sha256(
    base_path: &Path,
    runner: &ActiveFinetuneRunner,
) -> Result<String, JobError> {
    let (mut hasher, mut hashed_any) = (Sha256::new(), false);
    if base_path.is_file() {
        hashed_any |= hash_file_into(base_path, &mut hasher)?;
        if base_path
            .file_name()
            .is_some_and(|n| n == SHARDED_SAFETENSORS_INDEX_FILENAME)
            && let Some(parent) = base_path.parent()
        {
            hashed_any |= hash_referenced_safetensors_shards(parent, base_path, &mut hasher)?;
        }
    } else if base_path.is_dir() {
        let index_path = base_path.join(SHARDED_SAFETENSORS_INDEX_FILENAME);
        for name in [
            STUDENT_SAFETENSORS_FILENAME,
            SHARDED_SAFETENSORS_INDEX_FILENAME,
            HF_CONFIG_JSON_FILENAME,
        ] {
            hashed_any |= hash_file_into(&base_path.join(name), &mut hasher)?;
        }
        hashed_any |= hash_referenced_safetensors_shards(base_path, &index_path, &mut hasher)?;
    }
    if !hashed_any {
        hash_runner_weights(runner, &mut hasher);
    }
    let hex_str = hex::encode(hasher.finalize());
    debug_assert_eq!(hex_str.len(), SHA256_HEX_LEN);
    Ok(hex_str)
}

pub(super) fn new_step_tape(
    num_layers: usize,
    seq_len: usize,
    hidden_size: usize,
) -> Result<Tape, JobError> {
    let need = (num_layers as u64)
        .saturating_add(4)
        .saturating_mul(seq_len.max(1) as u64)
        .saturating_mul(hidden_size as u64)
        .saturating_mul(size_of::<f32>() as u64);
    let policy = flm_model::ArenaPolicy::TrainingRetained {
        num_layers,
        seq_len: seq_len.max(1),
        micro_batch_size: 1,
        hidden_size,
        retained_bytes_cap: need.max(MIN_RETAINED_ARENA_BYTES),
    };
    let saved = crate::saved::SavedTensors::from_policy(policy)
        .map_err(|e| JobError::Checkpoint(e.to_owned()))?;
    Ok(Tape::new(saved, flm_common::LayerIdx::new(0)))
}

pub(super) fn measure_non_checkpoint_scratch_bytes(dir: &Path) -> Result<u64, JobError> {
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(JobError::Io(format!("read_dir '{}': {e}", dir.display()))),
    };
    let mut total = 0_u64;
    for entry_res in entries {
        let entry = match entry_res {
            Ok(ent) => ent,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                tracing::debug!(dir = %dir.display(), error = %e, "transient scratch entry disappeared");
                continue;
            }
            Err(e) => return Err(JobError::Io(format!("dir entry '{}': {e}", dir.display()))),
        };
        let name = entry.file_name();
        let name_s = name.to_string_lossy();
        if matches!(
            name_s.as_ref(),
            STEP_CHECKPOINT_FILENAME
                | STEP_CKPT_TMP_FILENAME
                | DURABLE_LEDGER_FILENAME
                | DURABLE_LEDGER_TMP_FILENAME
                | STEP_ADAPTER_DIR_NAME
        ) {
            continue;
        }
        total = total.saturating_add(measure_path_bytes_recursive(&entry.path(), 0)?);
    }
    Ok(total)
}

pub(super) fn measure_path_bytes_recursive(path: &Path, depth: usize) -> Result<u64, JobError> {
    if depth >= MAX_SCRATCH_WALK_DEPTH {
        tracing::debug!(
            path = %path.display(),
            max_depth = MAX_SCRATCH_WALK_DEPTH,
            "skipping scratch directory deeper than MAX_SCRATCH_WALK_DEPTH"
        );
        return Ok(0);
    }
    let meta = match std::fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            tracing::debug!(path = %path.display(), error = %e, "transient scratch file disappeared");
            return Ok(0);
        }
        Err(e) => return Err(JobError::Io(format!("stat '{}': {e}", path.display()))),
    };
    if meta.is_file() {
        return Ok(meta.len());
    }
    if !meta.is_dir() {
        return Ok(0);
    }
    let rd = match std::fs::read_dir(path) {
        Ok(r) => r,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            tracing::debug!(path = %path.display(), error = %e, "transient scratch subdir disappeared");
            return Ok(0);
        }
        Err(e) => return Err(JobError::Io(format!("read_dir '{}': {e}", path.display()))),
    };
    let mut sum = 0_u64;
    for entry_res in rd {
        let entry = match entry_res {
            Ok(ent) => ent,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                tracing::debug!(path = %path.display(), error = %e, "transient scratch entry disappeared");
                continue;
            }
            Err(e) => return Err(JobError::Io(format!("dir entry '{}': {e}", path.display()))),
        };
        sum = sum.saturating_add(measure_path_bytes_recursive(&entry.path(), depth + 1)?);
    }
    Ok(sum)
}

pub(super) fn estimate_step_checkpoint_disk_bytes(ckpt: &FinetuneStepCheckpoint) -> u64 {
    let json_bytes = match serde_json::to_vec(ckpt) {
        Ok(v) => v.len() as u64,
        Err(err) => {
            tracing::debug!(%err, "failed estimating step checkpoint JSON bytes");
            0_u64
        }
    };
    let rank_u64 = ckpt.rank.max(1) as u64;
    let f32_bytes = size_of::<f32>() as u64;
    let st_payload_bytes: u64 = ckpt.peft_export_entries.iter().fold(0_u64, |acc, e| {
        let a_elems = rank_u64.saturating_mul(e.exp_in as u64);
        let b_elems = (e.exp_out as u64).saturating_mul(rank_u64);
        acc.saturating_add(a_elems.saturating_add(b_elems).saturating_mul(f32_bytes))
    });
    json_bytes
        .saturating_add(st_payload_bytes)
        .saturating_add(SAFETENSORS_HEADER_SLOP_BYTES)
}

pub(super) fn moments_live_bytes(moments: &LoraOptimizerMoments) -> u64 {
    let f32_bytes = size_of::<f32>() as u64;
    let vb = |vv: &[Vec<f32>]| -> u64 {
        vv.iter().fold(0_u64, |acc, v| {
            acc.saturating_add((v.capacity() as u64).saturating_mul(f32_bytes))
        })
    };
    vb(&moments.m_a)
        .saturating_add(vb(&moments.v_a))
        .saturating_add(vb(&moments.m_b))
        .saturating_add(vb(&moments.v_b))
        .saturating_add(
            (moments.adam_steps.capacity() as u64).saturating_mul(size_of::<usize>() as u64),
        )
}

pub(super) type OptDevice = Option<Arc<dyn gpu_compute::ComputeDevice>>;
pub(super) type ExportDims = (usize, usize, usize);
pub(super) struct MtRunner(
    GpuLoraTrainer,
    LoraOptimizerMoments,
    OptDevice,
    Vec<String>,
    ExportDims,
    Vec<PeftExportDescriptor>,
);
pub(super) struct TinyRunner(
    TinyCpuTrainer,
    FinetuneMomentBuffers,
    usize,
    Vec<String>,
    Vec<PeftExportDescriptor>,
);

pub(super) enum ActiveFinetuneRunner {
    Mt(Box<MtRunner>),
    Tiny(Box<TinyRunner>),
}

#[derive(Clone, Copy)]
pub(super) struct StepCheckpointMeta {
    pub(super) step_num: usize,
    pub(super) rank: usize,
    pub(super) loss: f32,
    pub(super) rng_state: (u64, u64),
    pub(super) memory_vs_cap: (u64, u64),
}

pub(super) fn unflatten_averaged_grads(
    template: &[LoraAdapterGradients],
    averaged: &[Vec<f32>],
) -> Vec<LoraAdapterGradients> {
    template
        .iter()
        .enumerate()
        .map(|(idx, tmpl)| LoraAdapterGradients {
            lora_ref: tmpl.lora_ref,
            d_lora_a: match averaged.get(idx * 2) {
                Some(v) => v.clone(),
                None => Vec::new(),
            },
            d_lora_b: match averaged.get(idx * 2 + 1) {
                Some(v) => v.clone(),
                None => Vec::new(),
            },
        })
        .collect()
}

pub(super) fn tiny_runner_forward_backward(
    trainer: &TinyCpuTrainer,
    tp: &mut Tape,
    batch: &FinetuneDatasetBatch,
) -> Result<(f32, Vec<LoraAdapterGradients>), JobError> {
    let mp = &batch.mask_plan;
    let is_legacy_single_unmasked = mp.is_valid_for_seq_len(batch.input_ids.len())
        && mp.valid_tokens == batch.input_ids.len()
        && mp.segment_ids.iter().all(|&s| s == 0)
        && mp
            .position_ids
            .iter()
            .enumerate()
            .all(|(i, &p)| p as usize == i)
        && batch.labels.iter().all(|&l| l >= 0);
    let res = if is_legacy_single_unmasked {
        let mut u32_targets = Vec::with_capacity(batch.labels.len());
        for &lbl in &batch.labels {
            let t = u32::try_from(lbl).map_err(|_err| {
                JobError::Checkpoint("negative non-ignore target label".to_owned())
            })?;
            u32_targets.push(t);
        }
        trainer.forward_and_backward(tp, &batch.input_ids, &u32_targets)
    } else {
        trainer.forward_and_backward_masked(tp, &batch.input_ids, &batch.labels, &batch.mask_plan)
    };
    let (loss, grads, _) = res.map_err(|e| JobError::Checkpoint(e.to_owned()))?;
    Ok((loss, grads))
}

impl ActiveFinetuneRunner {
    pub(super) fn adapter_param_lengths(&self) -> Vec<usize> {
        let ads = match self {
            Self::Mt(r) => &r.0.adapters,
            Self::Tiny(r) => &r.0.adapters,
        };
        ads.iter()
            .flat_map(|a| [a.lora_a.len(), a.lora_b.len()])
            .collect()
    }

    pub(super) fn live_host_bytes(&self) -> u64 {
        match self {
            Self::Mt(r) => {
                r.0.live_host_bytes()
                    .saturating_add(moments_live_bytes(&r.1))
            }
            Self::Tiny(r) => r.0.live_host_bytes().saturating_add(r.1.live_bytes()),
        }
    }

    pub(super) fn live_device_bytes(&self) -> u64 {
        match self {
            Self::Mt(r) => r.0.live_device_bytes(),
            Self::Tiny(_) => 0,
        }
    }

    pub(super) fn warm_device_if_needed(&self) -> Result<(), JobError> {
        if let Self::Mt(r) = self
            && let Some(ref d) = r.2
        {
            r.0.warm_resident_device(d, Some(&r.1))
                .map_err(JobError::Checkpoint)?;
        }
        Ok(())
    }

    pub(super) fn restore_ckpt(&mut self, ck: &FinetuneStepCheckpoint) {
        match self {
            Self::Mt(r) => {
                r.1.restore_slices(
                    &mut r.0.adapters,
                    [
                        &ck.lora_a_per_layer,
                        &ck.lora_b_per_layer,
                        &ck.m_a_per_layer,
                        &ck.v_a_per_layer,
                        &ck.m_b_per_layer,
                        &ck.v_b_per_layer,
                    ],
                    &ck.adam_steps,
                );
                r.0.invalidate_device_state();
            }
            Self::Tiny(r) => r.1.restore_from_checkpoint(&mut r.0, ck),
        }
    }

    pub(super) fn step_single(
        &mut self,
        tp: &mut Tape,
        batch: &FinetuneDatasetBatch,
        lr: f32,
    ) -> Result<f32, JobError> {
        let triple = (&batch.input_ids[..], &batch.labels[..], &batch.mask_plan);
        match self {
            Self::Mt(r) => {
                let sp = LoraStepParams::with_lr(lr);
                let rep = match r.2.as_ref() {
                    Some(d) => r.0.step_masked_gpu(d, tp, triple, &mut r.1, sp),
                    None => r.0.step_masked_cpu(tp, triple, &mut r.1, sp),
                };
                Ok(rep.map_err(JobError::Checkpoint)?.loss)
            }
            Self::Tiny(r) => {
                let (loss, grads) = tiny_runner_forward_backward(&r.0, tp, batch)?;
                r.1.step_adamw(&mut r.0, &grads, lr, AdamWConfig::default())?;
                Ok(loss)
            }
        }
    }

    pub(super) fn forward_backward_only(
        &self,
        tp: &mut Tape,
        batch: &FinetuneDatasetBatch,
    ) -> Result<(f32, Vec<LoraAdapterGradients>), JobError> {
        match self {
            Self::Mt(r) => {
                let res = match r.2.as_ref() {
                    Some(d) => r.0.forward_and_backward_masked_gpu(
                        d,
                        tp,
                        &batch.input_ids,
                        &batch.labels,
                        &batch.mask_plan,
                    ),
                    None => r.0.forward_and_backward_masked_cpu(
                        tp,
                        &batch.input_ids,
                        &batch.labels,
                        &batch.mask_plan,
                    ),
                };
                let (loss, grads, _) = res.map_err(JobError::Checkpoint)?;
                Ok((loss, grads))
            }
            Self::Tiny(r) => tiny_runner_forward_backward(&r.0, tp, batch),
        }
    }

    pub(super) fn apply_averaged_grads(
        &mut self,
        grads: &[LoraAdapterGradients],
        lr: f32,
    ) -> Result<(), JobError> {
        match self {
            Self::Mt(r) => {
                let sp = LoraStepParams::with_lr(lr);
                if let Some(d) = r.2.as_ref() {
                    let grad_norm =
                        r.0.apply_adamw_gpu_resident(d, &mut r.1, grads, sp)
                            .map_err(JobError::Checkpoint)?;
                    tracing::trace!(grad_norm, lr, "applied GPU-resident averaged AdamW step");
                } else {
                    let grad_norm =
                        r.1.step_adamw(BackwardBackend::Cpu, &mut r.0.adapters, grads, sp)
                            .map_err(JobError::Checkpoint)?;
                    tracing::trace!(grad_norm, lr, "applied CPU averaged AdamW step");
                }
                Ok(())
            }
            Self::Tiny(r) => r.1.step_adamw(&mut r.0, grads, lr, AdamWConfig::default()),
        }
    }

    pub(super) fn ckpt(
        &self,
        req: &FinetuneJobRequest,
        lh: &[f32],
        meta: StepCheckpointMeta,
    ) -> FinetuneStepCheckpoint {
        let (ads, steps, names, entries, [ma, va, mb, vb]) = match self {
            Self::Mt(r) => (
                &r.0.adapters,
                &r.1.adam_steps,
                r.3.as_slice(),
                r.5.as_slice(),
                [&r.1.m_a, &r.1.v_a, &r.1.m_b, &r.1.v_b],
            ),
            Self::Tiny(r) => {
                let m = &r.1;
                (
                    &r.0.adapters,
                    &m.adam_steps,
                    r.3.as_slice(),
                    r.4.as_slice(),
                    [
                        &m.m_a_per_layer,
                        &m.v_a_per_layer,
                        &m.m_b_per_layer,
                        &m.v_b_per_layer,
                    ],
                )
            }
        };
        FinetuneStepCheckpoint {
            completed_step: meta.step_num,
            total_steps: req.steps,
            last_loss: meta.loss,
            loss_history: lh.to_vec(),
            rng_state: meta.rng_state,
            adam_steps: steps.clone(),
            rank: meta.rank,
            alpha: req.alpha,
            target_modules: names.to_vec(),
            lora_a_per_layer: ads.iter().map(|a| a.lora_a.clone()).collect(),
            lora_b_per_layer: ads.iter().map(|a| a.lora_b.clone()).collect(),
            m_a_per_layer: ma.clone(),
            v_a_per_layer: va.clone(),
            m_b_per_layer: mb.clone(),
            v_b_per_layer: vb.clone(),
            memory_vs_cap: meta.memory_vs_cap,
            peft_export_entries: entries.to_vec(),
        }
    }

    pub(super) fn export_final(
        &self,
        req: &FinetuneJobRequest,
        rank: usize,
    ) -> Result<(), JobError> {
        let out_dir = &req.output_adapter_dir;
        let base_model_path = req.base_checkpoint_path.display().to_string();
        let base_sha256 = compute_base_checkpoint_sha256(&req.base_checkpoint_path, self)?;
        let (ads, names, entries, hidden_size) = match self {
            Self::Mt(r) => (&r.0.adapters, r.3.as_slice(), r.5.as_slice(), (r.4).0),
            Self::Tiny(r) => (&r.0.adapters, r.3.as_slice(), r.4.as_slice(), r.2),
        };
        let lora_a: Vec<Vec<f32>> = ads.iter().map(|a| a.lora_a.clone()).collect();
        let lora_b: Vec<Vec<f32>> = ads.iter().map(|a| a.lora_b.clone()).collect();
        let path = write_peft_adapter_bundle(&PeftAdapterBundleSpec {
            out_dir,
            rank,
            alpha: req.alpha,
            target_modules: names,
            down_proj_per_layer: &lora_a,
            up_proj_per_layer: &lora_b,
            entries,
            hidden_size,
            base_model_path: &base_model_path,
            base_digest: &base_sha256,
        })?;
        tracing::trace!(path = %path.display(), "exported PEFT adapter bundle");
        Ok(())
    }
}

#[cfg(test)]
mod runner_exec {
    pub(super) use super::build_active_runner;
}

/// Returns `true` when `(arch, target, is_moe_router)` maps to a concrete inference projection
/// supported by `flm-model`'s PEFT loader (`AttentionModule` / `MlpModule`).
///
/// `GpuLoraTrainer` trains absorbed-latent surrogate attention weights on `LoraAttentionVariant::Mla`
/// layers under `QProj`/`KProj`/`VProj`/`OProj` slots, and may allocate dense FFN slots on
/// `LoraFfnVariant::SparseMoe` layers; exporting those non-existent surrogate keys causes
/// `flm-runtime` / `flm serve` strict `LoRA` shape validation to reject the resulting PEFT bundle.
const fn is_exportable_inference_peft_target(
    arch: crate::trainer::LoraLayerArch,
    target: LoraProjectionTarget,
    is_moe_router: bool,
) -> bool {
    if is_moe_router {
        return true;
    }
    let is_attn = matches!(
        target,
        LoraProjectionTarget::QProj
            | LoraProjectionTarget::KProj
            | LoraProjectionTarget::VProj
            | LoraProjectionTarget::OProj
    );
    if is_attn
        && matches!(
            arch.attention,
            crate::trainer::LoraAttentionVariant::Mla { .. }
        )
    {
        return false;
    }
    if !is_attn && matches!(arch.ffn, crate::trainer::LoraFfnVariant::SparseMoe { .. }) {
        return false;
    }
    true
}

fn build_active_runner(
    req: &FinetuneJobRequest,
    topo: &BaseCheckpointTopology,
    base_st: Option<&SafeTensors>,
    parsed_targets: Vec<LoraProjectionTarget>,
    compute_device: Option<&Arc<dyn gpu_compute::ComputeDevice>>,
) -> Result<(ActiveFinetuneRunner, usize), JobError> {
    let rank = req.rank.max(1);
    let scale = req.alpha / usize_to_f32_bounded(rank).max(1.0);
    let (nl, v) = (topo.num_layers, topo.vocab_size);
    let real_kv = topo.kv_dim.unwrap_or(topo.hidden_size).max(1);
    let th = topo.hidden_size.max(real_kv).max(64).next_multiple_of(64);
    let (qh, kvh) = resolve_gqa_heads(topo, th, real_kv);
    let layer_archs =
        resolve_checkpoint_layer_archs(&topo.raw_cfg, base_st, (nl, topo.hidden_size, th, qh));
    let has_non_default_arch = layer_archs
        .iter()
        .any(|&a| a != crate::trainer::LoraLayerArch::default());
    let normalized_names: Vec<String> = parsed_targets
        .iter()
        .map(|t| t.as_str().to_owned())
        .collect();
    let use_mt = compute_device.is_some()
        || topo.has_nonzero_weights
        || has_non_default_arch
        || req.device_profile.memory.device_local_budget_bytes > 0
        || parsed_targets.as_slice() != [LoraProjectionTarget::QProj]
        || topo.kv_dim.is_some_and(|kv| kv != topo.hidden_size);
    let real_dims = [topo.hidden_size, real_kv, topo.intermediate_size, v, nl];
    let runner = if use_mt {
        let dev = compute_device.cloned();
        let ti = topo.intermediate_size.max(64).next_multiple_of(64);
        let cfg = MultiTargetLoraConfig::new(LoraModelDimensions::new(nl, th, ti, v), rank, scale)
            .with_heads(qh, kvh)
            .with_targets(parsed_targets)
            .with_layer_archs(layer_archs);
        let mut tr = GpuLoraTrainer::new_seeded(cfg, req.seed).map_err(JobError::Checkpoint)?;
        if let Some(st) = base_st {
            load_st_into_gpu(st, real_dims, topo.tie_word_embeddings, &mut tr)?;
        }
        let dims = (topo.hidden_size, real_kv, topo.intermediate_size);
        let all_entries: Vec<(PeftExportDescriptor, bool)> = tr
            .adapters
            .iter()
            .enumerate()
            .zip(&tr.adapter_targets)
            .map(|((adapter_idx, ad), &target)| {
                let layer_idx = ad.lora_ref.layer_idx.get();
                let is_moe_router = tr
                    .layers
                    .get(layer_idx)
                    .and_then(|l| l.moe_params.as_ref())
                    .is_some_and(|mp| mp.router_lora_slot == Some(adapter_idx));
                let arch = tr.config.arch_for_layer(layer_idx);
                let (exp_in, exp_out) = if is_moe_router {
                    (dims.0, ad.out_features)
                } else {
                    arch.projection_io_dims(target, dims.0, dims.1, dims.2, qh)
                };
                let exportable = is_exportable_inference_peft_target(arch, target, is_moe_router);
                (
                    PeftExportDescriptor {
                        adapter_idx,
                        layer_idx,
                        target,
                        stride_a: ad.in_features,
                        exp_in,
                        exp_out,
                        is_moe_router,
                    },
                    exportable,
                )
            })
            .collect();
        let filtered_entries: Vec<PeftExportDescriptor> = all_entries
            .iter()
            .filter_map(|&(desc, exportable)| exportable.then_some(desc))
            .collect();
        let entries: Vec<PeftExportDescriptor> = if filtered_entries.is_empty() {
            all_entries.into_iter().map(|(desc, _)| desc).collect()
        } else {
            filtered_entries
        };
        let mom = LoraOptimizerMoments::new(&tr.adapters);
        ActiveFinetuneRunner::Mt(Box::new(MtRunner(
            tr,
            mom,
            dev,
            normalized_names,
            dims,
            entries,
        )))
    } else {
        let ti = topo.intermediate_size.max(th).next_multiple_of(64);
        let mut tr =
            TinyCpuTrainer::new_seeded(TinyTrainConfig::new(nl, th, ti, v, rank, scale), req.seed);
        if let Some(st) = base_st {
            load_st_into_tiny(st, real_dims, topo.tie_word_embeddings, &mut tr)?;
        }
        let mut entries = Vec::with_capacity(tr.layers.len());
        for layer in &tr.layers {
            let adapter_idx = layer.attn_lora_idx;
            let stride_a = tr
                .adapters
                .get(adapter_idx)
                .map_or(topo.hidden_size, |a| a.in_features);
            entries.push(PeftExportDescriptor {
                adapter_idx,
                layer_idx: layer.layer_idx.get(),
                target: LoraProjectionTarget::QProj,
                stride_a,
                exp_in: topo.hidden_size,
                exp_out: topo.hidden_size,
                is_moe_router: false,
            });
        }
        let mom = FinetuneMomentBuffers::new(&tr);
        ActiveFinetuneRunner::Tiny(Box::new(TinyRunner(
            tr,
            mom,
            topo.hidden_size,
            normalized_names,
            entries,
        )))
    };
    Ok((runner, th))
}

struct PauseHit(Option<DevicePauseReason>);

fn evaluate_pause_trigger(
    req: &FinetuneJobRequest,
    step_idx: usize,
    device_policy: Option<&DeviceStatusPolicy>,
    device_status_per_step: Option<&[DeviceStatusSnapshot]>,
) -> Option<PauseHit> {
    if let Some(policy) = device_policy {
        let snap = match device_status_per_step.and_then(|s| s.get(step_idx).or_else(|| s.last())) {
            Some(&s) => s,
            None => DeviceStatusSnapshot::default(),
        };
        if let StepBoundaryDecision::Pause(reason) = policy.evaluate_step_boundary(&snap) {
            return Some(PauseHit(Some(reason)));
        }
    }
    (req.stop_after_step == Some(step_idx + 1)).then_some(PauseHit(None))
}

fn execute_step_with_optional_accumulation(
    runner: &mut ActiveFinetuneRunner,
    tape_slot: &mut (usize, Tape),
    (num_layers, trainer_h): (usize, usize),
    records: &[FinetuneDatasetBatch],
    (step_idx, mbs): (usize, usize),
    accum: &mut Option<MicroBatchAccumulator>,
    step_lr: f32,
) -> Result<f32, JobError> {
    let ensure_tape = |slot: &mut (usize, Tape), seq_len: usize| -> Result<(), JobError> {
        if slot.0 != seq_len {
            slot.1 = new_step_tape(num_layers, seq_len, trainer_h)?;
            slot.0 = seq_len;
        }
        Ok(())
    };
    if mbs <= 1 {
        let batch = records
            .get(step_idx % records.len())
            .ok_or_else(|| JobError::Dataset(ERR_EMPTY_RECORDS.to_owned()))?;
        ensure_tape(tape_slot, batch.input_ids.len())?;
        return runner.step_single(&mut tape_slot.1, batch, step_lr);
    }
    let acc = accum
        .as_mut()
        .ok_or_else(|| JobError::Checkpoint("missing MicroBatchAccumulator".to_owned()))?;
    let mut loss_sum = 0.0_f32;
    let mut last_grads = Vec::new();
    for mb_idx in 0..mbs {
        let rec_idx = (step_idx * mbs + mb_idx) % records.len();
        let batch = records
            .get(rec_idx)
            .ok_or_else(|| JobError::Dataset(ERR_EMPTY_RECORDS.to_owned()))?;
        ensure_tape(tape_slot, batch.input_ids.len())?;
        let (mb_loss, grads) = runner.forward_backward_only(&mut tape_slot.1, batch)?;
        loss_sum += mb_loss;
        let refs: Vec<&[f32]> = grads
            .iter()
            .flat_map(|g| [g.d_lora_a.as_slice(), g.d_lora_b.as_slice()])
            .collect();
        acc.accumulate(&refs)
            .map_err(|e| JobError::Checkpoint(e.to_owned()))?;
        last_grads = grads;
    }
    let avg_flat = acc
        .take_averaged_gradients()
        .map_err(|e| JobError::Checkpoint(e.to_owned()))?;
    let avg_grads = unflatten_averaged_grads(&last_grads, &avg_flat);
    runner.apply_averaged_grads(&avg_grads, step_lr)?;
    Ok(loss_sum / usize_to_f32_bounded(mbs).max(1.0))
}

/// Run an `ExecutionClass::TrainLora` `QLoRA` fine-tuning job with an explicit [`LrSchedule`],
/// [`ExecutionControlHandle`], [`DeviceStatusPolicy`], and optional [`gpu_compute::ComputeDevice`].
///
/// # Errors
/// Returns [`JobError`] on admission refusal, dataset/checkpoint errors, or live resource cap violations.
pub fn run_finetune_job_with_schedule_and_device(
    req: &FinetuneJobRequest,
    lr_schedule: LrSchedule,
    control_handle: Option<&ExecutionControlHandle>,
    device_policy: Option<&DeviceStatusPolicy>,
    device_status_per_step: Option<&[DeviceStatusSnapshot]>,
    compute_device: Option<&Arc<dyn gpu_compute::ComputeDevice>>,
) -> Result<FinetuneJobReceipt, JobError> {
    let adm = plan_finetune_job(req)?;
    let plan = match &adm {
        Admission::Admitted(p) => *p,
        Admission::Refused {
            plan,
            shortfall,
            reason,
            ..
        } => {
            return Err(JobError::AdmissionRefused {
                reason: *reason,
                shortfall: *shortfall,
                plan: Box::new(*plan),
            });
        }
    };
    let jd = &req.job_dir;
    let p0 = jd.join(STEP_CHECKPOINT_FILENAME);
    let mut paths = (p0, jd.join(DURABLE_LEDGER_FILENAME));
    if req.plan_only {
        return Ok(done_receipt(req, adm, Vec::new(), (0, None), paths));
    }

    let base_st = open_base_safetensors(&req.base_checkpoint_path)?;
    let topo = probe_base_checkpoint_topology(&req.base_checkpoint_path, base_st.as_ref())?;
    let records = load_dataset_records(req, topo.vocab_size)?;
    let dataset_bytes: u64 = records
        .iter()
        .map(FinetuneDatasetBatch::byte_footprint)
        .sum();
    let tgts = if req.target_modules.is_empty() {
        vec![LoraProjectionTarget::QProj, LoraProjectionTarget::VProj]
    } else {
        LoraProjectionTarget::parse_targets(&req.target_modules).map_err(JobError::Checkpoint)?
    };
    let (mut runner, trainer_h) =
        build_active_runner(req, &topo, base_st.as_ref(), tgts, compute_device)?;
    drop(base_st);

    let limits = req
        .resource_limits
        .unwrap_or_else(|| JobResourceLimits::from_plan(&plan));

    let (rank, mbs, mut rng) = (
        req.rank.max(1),
        req.micro_batch_size.max(1),
        JobSeededRng::new(req.seed),
    );
    let mut accum =
        (mbs > 1).then(|| MicroBatchAccumulator::new(&runner.adapter_param_lengths(), mbs));
    let first_seq = records.first().map_or(1, |b| b.input_ids.len());
    let mut tape_slot = (
        first_seq,
        new_step_tape(topo.num_layers, first_seq, trainer_h)?,
    );

    let (start_step, rf, mut lh) = if let Some(rp) = req.resume_from.as_deref() {
        let f = resolve_in_dir(rp, STEP_CHECKPOINT_FILENAME);
        let raw = std::fs::read_to_string(&f)
            .map_err(|e| JobError::Io(format!("read '{}': {e}", f.display())))?;
        let ck: FinetuneStepCheckpoint =
            serde_json::from_str(&raw).map_err(|e| JobError::Checkpoint(e.to_string()))?;
        rng = JobSeededRng::from_raw_state(ck.rng_state.0, ck.rng_state.1);
        runner.restore_ckpt(&ck);
        (ck.completed_step, Some(ck.completed_step), ck.loss_history)
    } else {
        (0, None, Vec::with_capacity(req.steps))
    };
    runner.warm_device_if_needed()?;
    let handle = control_handle
        .cloned()
        .unwrap_or_else(|| ExecutionControlHandle::from_job_limits(limits));
    handle.set_job_limits(limits);

    let h_orig = topo.hidden_size;
    for step_idx in start_step..req.steps {
        let (step_num, nonce) = (step_idx + 1, rng.next_u64());
        let step_lr = lr_schedule.lr_at_step(step_idx as u64);
        tracing::trace!(step_idx, nonce, step_lr, "finetune step");
        let loss = execute_step_with_optional_accumulation(
            &mut runner,
            &mut tape_slot,
            (topo.num_layers, trainer_h),
            &records,
            (step_idx, mbs),
            &mut accum,
            step_lr,
        )?;
        lh.push(loss);

        let tape_bytes = tape_slot
            .1
            .saved()
            .total_backing_bytes()
            .saturating_add(tape_slot.1.saved().auxiliary_bytes());
        let accum_bytes = accum.as_ref().map_or(0, MicroBatchAccumulator::live_bytes);
        let observed_host = runner
            .live_host_bytes()
            .saturating_add(tape_bytes)
            .saturating_add(dataset_bytes)
            .saturating_add(accum_bytes);
        let observed_device = runner.live_device_bytes();

        let ck = runner.ckpt(
            req,
            &lh,
            StepCheckpointMeta {
                step_num,
                rank,
                loss,
                rng_state: rng.raw_state(),
                memory_vs_cap: (observed_host, limits.max_host_bytes),
            },
        );
        let observed_disk = measure_non_checkpoint_scratch_bytes(jd)?
            .saturating_add(estimate_step_checkpoint_disk_bytes(&ck));

        handle.watchdog_check_job_resources(
            observed_host,
            observed_device,
            observed_disk,
            |v| {
                let cp = if v.kind == super::JobResourceKind::ScratchDisk {
                    jd.join(STEP_CHECKPOINT_FILENAME)
                } else {
                    let (written_cp, _) = persist_step_checkpoint_and_ledger(
                        jd,
                        &ck,
                        FinetuneJobStatus::ResourceCapExceeded,
                        h_orig,
                    )?;
                    written_cp
                };
                Ok(JobError::ResourceCapExceeded {
                    observed: v.observed,
                    cap: v.cap,
                    checkpoint_path: cp,
                })
            },
        )?;
        if let Some(PauseHit(pr)) =
            evaluate_pause_trigger(req, step_idx, device_policy, device_status_per_step)
        {
            handle.pause();
            return build_paused_receipt(req, adm, &ck, h_orig, lh, rf, pr);
        }
        let st = if step_num == req.steps {
            FinetuneJobStatus::Completed
        } else {
            FinetuneJobStatus::Running
        };
        paths = persist_step_checkpoint_and_ledger(jd, &ck, st, h_orig)?;
    }
    runner.export_final(req, rank)?;
    Ok(done_receipt(req, adm, lh, (req.steps, rf), paths))
}

/// Run an `ExecutionClass::TrainLora` `QLoRA` fine-tuning job under [`ExecutionControlHandle`],
/// [`DeviceStatusPolicy`], and an optional explicit [`gpu_compute::ComputeDevice`] (`L172.D.2`).
///
/// # Errors
/// Returns [`JobError`] on admission refusal, dataset/checkpoint errors, or resource cap violations.
pub fn run_finetune_job_controlled_with_device(
    req: &FinetuneJobRequest,
    control_handle: Option<&ExecutionControlHandle>,
    device_policy: Option<&DeviceStatusPolicy>,
    device_status_per_step: Option<&[DeviceStatusSnapshot]>,
    compute_device: Option<&Arc<dyn gpu_compute::ComputeDevice>>,
) -> Result<FinetuneJobReceipt, JobError> {
    run_finetune_job_with_schedule_and_device(
        req,
        LrSchedule::Constant {
            lr: req.learning_rate,
        },
        control_handle,
        device_policy,
        device_status_per_step,
        compute_device,
    )
}

/// Run an `ExecutionClass::TrainLora` `QLoRA` fine-tuning job under [`ExecutionControlHandle`] and [`DeviceStatusPolicy`].
///
/// # Errors
/// Returns [`JobError`] on admission refusal, dataset/checkpoint errors, or resource cap violations.
pub fn run_finetune_job_controlled(
    req: &FinetuneJobRequest,
    control_handle: Option<&ExecutionControlHandle>,
    device_policy: Option<&DeviceStatusPolicy>,
    device_status_per_step: Option<&[DeviceStatusSnapshot]>,
) -> Result<FinetuneJobReceipt, JobError> {
    let (ch, dp, ds) = (control_handle, device_policy, device_status_per_step);
    run_finetune_job_controlled_with_device(req, ch, dp, ds, None)
}

#[cfg(test)]
mod tests;
