#![forbid(unsafe_code)]
//! Controlled fine-tuning step loop, micro-batch accumulation, and pause/resume orchestration.

use std::sync::Arc;

use flm_safetensors::SafeTensors;

use super::{
    ActiveFinetuneRunner, BaseCheckpointTopology, ERR_EMPTY_RECORDS, MtRunner, StepCheckpointMeta,
    TinyRunner,
    checkpoint_io::{
        FinetuneDatasetBatch, load_dataset_records, load_st_into_gpu, load_st_into_tiny,
    },
    done_receipt, estimate_step_checkpoint_disk_bytes, measure_non_checkpoint_scratch_bytes,
    new_step_tape, open_base_safetensors, probe_base_checkpoint_topology, resolve_gqa_heads,
    resolve_in_dir, unflatten_averaged_grads,
};
use crate::{
    backward::LoraModelDimensions,
    finetune::{
        Admission, DURABLE_LEDGER_FILENAME, DevicePauseReason, DeviceStatusPolicy,
        DeviceStatusSnapshot, ExecutionControlHandle, FinetuneJobReceipt, FinetuneJobRequest,
        FinetuneJobStatus, FinetuneMomentBuffers, FinetuneStepCheckpoint, JobError,
        JobResourceLimits, JobSeededRng, PeftExportDescriptor, STEP_CHECKPOINT_FILENAME,
        StepBoundaryDecision, TinyCpuTrainer, TinyTrainConfig, build_paused_receipt,
        persist_step_checkpoint_and_ledger, plan_finetune_job,
    },
    optim::{LrSchedule, MicroBatchAccumulator},
    tape::Tape,
    trainer::{
        GpuLoraTrainer, LoraOptimizerMoments, LoraProjectionTarget, MultiTargetLoraConfig,
        usize_to_f32_bounded,
    },
};

pub(super) fn build_active_runner(
    req: &FinetuneJobRequest,
    topo: BaseCheckpointTopology,
    base_st: Option<&SafeTensors>,
    parsed_targets: Vec<LoraProjectionTarget>,
    compute_device: Option<&Arc<dyn gpu_compute::ComputeDevice>>,
) -> Result<(ActiveFinetuneRunner, usize), JobError> {
    let rank = req.rank.max(1);
    let scale = req.alpha / usize_to_f32_bounded(rank).max(1.0);
    let (nl, v) = (topo.num_layers, topo.vocab_size);
    let real_kv = topo.kv_dim.unwrap_or(topo.hidden_size).max(1);
    let th = topo.hidden_size.max(real_kv).max(64).next_multiple_of(64);
    let normalized_names: Vec<String> = parsed_targets
        .iter()
        .map(|t| t.as_str().to_owned())
        .collect();
    let use_mt = compute_device.is_some()
        || topo.has_nonzero_weights
        || req.device_profile.memory.device_local_budget_bytes > 0
        || parsed_targets.as_slice() != [LoraProjectionTarget::QProj]
        || topo.kv_dim.is_some_and(|kv| kv != topo.hidden_size);
    let real_dims = [topo.hidden_size, real_kv, topo.intermediate_size, v, nl];
    let runner = if use_mt {
        let dev = compute_device.cloned();
        let ti = topo.intermediate_size.max(64).next_multiple_of(64);
        let (qh, kvh) = resolve_gqa_heads(topo, th, real_kv);
        let cfg = MultiTargetLoraConfig::new(LoraModelDimensions::new(nl, th, ti, v), rank, scale)
            .with_heads(qh, kvh)
            .with_targets(parsed_targets);
        let mut tr = GpuLoraTrainer::new_seeded(cfg, req.seed).map_err(JobError::Checkpoint)?;
        if let Some(st) = base_st {
            load_st_into_gpu(st, real_dims, &mut tr)?;
        }
        let dims = (topo.hidden_size, real_kv, topo.intermediate_size);
        let entries: Vec<PeftExportDescriptor> = tr
            .adapters
            .iter()
            .enumerate()
            .zip(&tr.adapter_targets)
            .map(|((adapter_idx, ad), &target)| {
                let (exp_in, exp_out) = target.io_dims(dims.0, dims.1, dims.2);
                PeftExportDescriptor {
                    adapter_idx,
                    layer_idx: ad.lora_ref.layer_idx.get(),
                    target,
                    stride_a: ad.in_features,
                    exp_in,
                    exp_out,
                }
            })
            .collect();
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
            load_st_into_tiny(st, real_dims, &mut tr)?;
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
        build_active_runner(req, topo, base_st.as_ref(), tgts, compute_device)?;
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
                let (cp, _) = persist_step_checkpoint_and_ledger(
                    jd,
                    &ck,
                    FinetuneJobStatus::ResourceCapExceeded,
                    h_orig,
                )?;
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
