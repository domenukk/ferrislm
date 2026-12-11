// verification-level: V5
//! Table-driven pre-flight resource planner tests (`L74.0.1`, `docs/design/training_and_quant.md` §2.1).
//!
//! Verifies:
//! 1. Table-driven admitted and refused configurations across `quantize`, `finetune`, `train-head`,
//!    and `distil` jobs with exact `ByteShortfall`, `PlanBreakdown`, and `RefusalReason` assertions.
//! 2. Resident inference `FeasibilityFloor` subtraction when an inference session is active.
//! 3. A counting `ByteSource` (`CountingByteSource`) over a tiny safetensors archive proving that
//!    pre-flight planning touches **zero** (`0`) tensor payload bytes (`offset >= payload_base`).
#![cfg(test)]

use std::{
    collections::BTreeMap,
    sync::atomic::{AtomicU64, Ordering},
};

use flm_common::{
    Admission, ArchiveHeaderSummary, ComputeProfile, DEFAULT_JOB_HEADROOM_BYTES,
    DEFAULT_QUANTIZE_ROW_BLOCK, DeviceLimits, DeviceProfile, DistilJobParams, DistilPhase, Error,
    FinetuneJobParams, HEADER_PREFIX_LEN, HeaderByteReader, JobSpec, MIB, MemoryArchitecture,
    MemoryPressure, MemoryProfile, QuantizeJobParams, RefusalReason, Result, SessionShape,
    StorageProfile, ThermalProfile, ThermalState, TrainHeadJobParams, WRITER_STREAM_BUFFER_BYTES,
    compute_feasibility_floor, plan_and_admit_job,
};

/// Counting `ByteSource` / `HeaderByteReader` that separately tallies bytes read from the header
/// region (`0..payload_base`) versus the tensor payload region (`payload_base..archive_len`).
#[derive(Debug)]
struct CountingByteSource {
    bytes: Vec<u8>,
    payload_base: u64,
    header_bytes_read: AtomicU64,
    tensor_payload_bytes_read: AtomicU64,
}

impl CountingByteSource {
    const fn new(bytes: Vec<u8>, payload_base: u64) -> Self {
        Self {
            bytes,
            payload_base,
            header_bytes_read: AtomicU64::new(0),
            tensor_payload_bytes_read: AtomicU64::new(0),
        }
    }

    fn header_bytes_read(&self) -> u64 {
        self.header_bytes_read.load(Ordering::SeqCst)
    }

    fn tensor_payload_bytes_read(&self) -> u64 {
        self.tensor_payload_bytes_read.load(Ordering::SeqCst)
    }
}

impl HeaderByteReader for CountingByteSource {
    fn archive_len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_header_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let len_u64 = buf.len() as u64;
        let end = offset.saturating_add(len_u64);
        if end <= self.payload_base {
            self.header_bytes_read.fetch_add(len_u64, Ordering::SeqCst);
        } else if offset >= self.payload_base {
            self.tensor_payload_bytes_read
                .fetch_add(len_u64, Ordering::SeqCst);
        } else {
            let hdr_part = self.payload_base.saturating_sub(offset);
            let tensor_part = end.saturating_sub(self.payload_base);
            self.header_bytes_read.fetch_add(hdr_part, Ordering::SeqCst);
            self.tensor_payload_bytes_read
                .fetch_add(tensor_part, Ordering::SeqCst);
        }
        self.bytes.as_slice().read_header_at(offset, buf)
    }
}

/// Build a synthetic tiny safetensors archive (`2` layers, `hidden=64`, `vocab=256`, `128` experts)
/// and return `(archive_bytes, payload_base)`.
fn build_tiny_safetensors_fixture() -> Result<(Vec<u8>, u64)> {
    let mut header_map = BTreeMap::new();
    let tensors: [(&str, &str, &[usize], u64); 6] = [
        (
            "model.embed_tokens.weight",
            "BF16",
            &[256, 64],
            256 * 64 * 2,
        ),
        (
            "model.layers.0.input_layernorm.weight",
            "BF16",
            &[64],
            64 * 2,
        ),
        (
            "model.layers.0.mlp.gate_proj.weight",
            "BF16",
            &[128, 64],
            128 * 64 * 2,
        ),
        (
            "model.layers.1.mlp.gate.weight",
            "BF16",
            &[128, 64],
            128 * 64 * 2,
        ),
        (
            "model.layers.1.mlp.experts.down_proj.weight",
            "U32",
            &[128, 64, 16],
            128 * 64 * 16 * 4,
        ),
        ("lm_head.weight", "BF16", &[256, 64], 256 * 64 * 2),
    ];

    let mut offset = 0u64;
    for (name, dtype, shape, byte_len) in tensors {
        let end = offset + byte_len;
        let mut entry = serde_json::Map::new();
        entry.insert(
            "dtype".to_owned(),
            serde_json::Value::String(dtype.to_owned()),
        );
        entry.insert(
            "shape".to_owned(),
            serde_json::Value::Array(
                shape
                    .iter()
                    .map(|&d| serde_json::Value::Number(serde_json::Number::from(d)))
                    .collect(),
            ),
        );
        entry.insert(
            "data_offsets".to_owned(),
            serde_json::Value::Array(vec![
                serde_json::Value::Number(serde_json::Number::from(offset)),
                serde_json::Value::Number(serde_json::Number::from(end)),
            ]),
        );
        header_map.insert(name.to_owned(), serde_json::Value::Object(entry));
        offset = end;
    }

    let header_json = serde_json::to_vec(&header_map)
        .map_err(|err| Error::Header(format!("Failed to serialize fixture header: {err}")))?;
    let header_len = header_json.len() as u64;
    let payload_base = (HEADER_PREFIX_LEN as u64) + header_len;
    let total_len = usize::try_from(payload_base + offset)
        .map_err(|err| Error::Header(format!("Total fixture size overflow: {err}")))?;

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&header_json);
    out.resize(total_len, 0xABu8);
    Ok((out, payload_base))
}

fn make_device_profile(
    available_budget_bytes: u64,
    architecture: MemoryArchitecture,
    pressure: MemoryPressure,
    thermal: ThermalState,
) -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: available_budget_bytes.saturating_mul(2),
            available_budget_bytes,
            device_local_budget_bytes: 0,
            pressure,
            architecture,
            reclaimable_breakdown: None,
        },
        storage: StorageProfile::default(),
        compute: ComputeProfile::default(),
        limits: DeviceLimits {
            max_storage_buffer_range: available_budget_bytes,
            ..DeviceLimits::default()
        },
        thermal: ThermalProfile {
            state: thermal,
            ..ThermalProfile::default()
        },
    }
}

fn make_tiny_model_spec() -> flm_common::ModelSpec {
    let num_layers = 2usize;
    let mut layers = Vec::with_capacity(num_layers);
    for idx in 0..num_layers {
        layers.push(flm_common::LayerPlan::new(
            flm_common::LayerIdx::new(idx),
            flm_common::AttentionKind::Gqa,
            flm_common::CfgIdx::new(0),
            flm_common::MlpKind::Dense,
            flm_common::CfgIdx::new(0),
        ));
    }

    let attn_cfgs = vec![flm_common::AttentionSpec::Gqa(flm_common::GqaSpec {
        q_heads: flm_common::HeadCount::new(2),
        kv_heads: flm_common::HeadCount::new(2),
        head_dim: 32,
        qkv_bias: false,
        qk_norm: None,
        sliding_window: None,
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    })];

    let mlp_cfgs = vec![flm_common::MlpSpec::Dense(flm_common::DenseMlpSpec {
        intermediate: 128,
        act: flm_common::ActKind::Swiglu,
    })];

    flm_common::ModelSpec {
        arch: flm_common::ArchId::BAILING,
        dims: flm_common::Dims {
            vocab_size: 256,
            hidden_size: 64,
            num_hidden_layers: num_layers,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        norm: flm_common::NormSpec {
            kind: flm_common::NormKind::RmsNorm,
            eps: 1e-5,
        },
        attn_cfgs,
        mlp_cfgs,
        layers,
        rope: flm_common::RopeSpec {
            theta: 10_000.0,
            style: flm_common::RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: flm_common::RopeScaling::None,
        },
        quant: flm_common::QuantScheme::Affine4Bit { group_size: 64 },
        residency: flm_common::ResidencyPolicy::Resident,
        quirks: flm_common::ArchQuirks::for_arch(flm_common::ArchId::BAILING),
    }
}

#[test]
fn test_counting_byte_source_proves_zero_tensor_bytes_touched() -> Result<()> {
    let (archive_bytes, payload_base) = build_tiny_safetensors_fixture()?;
    let counting_source = CountingByteSource::new(archive_bytes, payload_base);

    let summary =
        ArchiveHeaderSummary::parse_header_only(&counting_source, DEFAULT_QUANTIZE_ROW_BLOCK)?;

    // Proof: pre-flight planning reads ONLY the header bytes and touches ZERO tensor payload bytes!
    assert_eq!(counting_source.header_bytes_read(), payload_base);
    assert_eq!(
        counting_source.tensor_payload_bytes_read(),
        0,
        "Pre-flight planner must touch 0 tensor payload bytes"
    );
    assert_eq!(summary.header_bytes, payload_base);
    assert_eq!(summary.tensor_count, 6);
    assert!(summary.expert_tensor_bytes > 0);
    assert!(summary.non_expert_tensor_bytes > 0);

    let device = make_device_profile(
        256 * MIB,
        MemoryArchitecture::Unified,
        MemoryPressure::Normal,
        ThermalState::Nominal,
    );
    let admission = device.admit_job(
        &summary,
        None,
        false,
        &JobSpec::Quantize(QuantizeJobParams::default()),
        512 * MIB,
    );
    assert!(admission.is_admitted());
    assert_eq!(counting_source.tensor_payload_bytes_read(), 0);
    Ok(())
}

#[derive(Debug)]
struct TableCase {
    name: &'static str,
    job: JobSpec,
    session_resident: bool,
    available_ram_bytes: u64,
    available_disk_bytes: u64,
    pressure: MemoryPressure,
    thermal: ThermalState,
    expected_admitted: bool,
    expected_reason: Option<RefusalReason>,
}

fn build_table_cases(total_floor_bytes: u64) -> [TableCase; 9] {
    [
        TableCase {
            name: "quantize_admitted_on_modest_budget",
            job: JobSpec::Quantize(QuantizeJobParams::default()),
            session_resident: false,
            available_ram_bytes: 128 * MIB,
            available_disk_bytes: 64 * MIB,
            pressure: MemoryPressure::Normal,
            thermal: ThermalState::Nominal,
            expected_admitted: true,
            expected_reason: None,
        },
        TableCase {
            name: "quantize_refused_when_scratch_disk_too_small",
            job: JobSpec::Quantize(QuantizeJobParams::default()),
            session_resident: false,
            available_ram_bytes: 128 * MIB,
            available_disk_bytes: 1024, // 1 KiB disk -> guaranteed shortfall
            pressure: MemoryPressure::Normal,
            thermal: ThermalState::Nominal,
            expected_admitted: false,
            expected_reason: Some(RefusalReason::ScratchDiskExceeded),
        },
        TableCase {
            name: "finetune_admitted_standalone_desktop",
            job: JobSpec::Finetune(FinetuneJobParams::default()),
            session_resident: false,
            available_ram_bytes: 256 * MIB,
            available_disk_bytes: 128 * MIB,
            pressure: MemoryPressure::Normal,
            thermal: ThermalState::Nominal,
            expected_admitted: true,
            expected_reason: None,
        },
        TableCase {
            name: "finetune_refused_with_resident_session_floor_and_headroom",
            job: JobSpec::Finetune(FinetuneJobParams {
                max_seq_len: 2048,
                rank: 32,
                ..FinetuneJobParams::default()
            }),
            session_resident: true,
            // Budget equals safety headroom + resident floor + 1 KiB -> insufficient for finetune working set
            available_ram_bytes: DEFAULT_JOB_HEADROOM_BYTES + total_floor_bytes + 1024,
            available_disk_bytes: 128 * MIB,
            pressure: MemoryPressure::Normal,
            thermal: ThermalState::Nominal,
            expected_admitted: false,
            expected_reason: Some(RefusalReason::MultipleCapsExceeded),
        },
        TableCase {
            name: "finetune_refused_on_background_service_class",
            job: JobSpec::Finetune(FinetuneJobParams {
                is_background_service: true,
                ..FinetuneJobParams::default()
            }),
            session_resident: false,
            available_ram_bytes: 1024 * MIB,
            available_disk_bytes: 1024 * MIB,
            pressure: MemoryPressure::Normal,
            thermal: ThermalState::Nominal,
            expected_admitted: false,
            expected_reason: Some(RefusalReason::BackgroundServiceForbidden),
        },
        TableCase {
            name: "train_head_admitted_on_normal_budget",
            job: JobSpec::TrainHead(TrainHeadJobParams::default()),
            session_resident: false,
            available_ram_bytes: 256 * MIB,
            available_disk_bytes: 128 * MIB,
            pressure: MemoryPressure::Normal,
            thermal: ThermalState::Nominal,
            expected_admitted: true,
            expected_reason: None,
        },
        TableCase {
            name: "train_head_refused_on_critical_thermal_state",
            job: JobSpec::TrainHead(TrainHeadJobParams::default()),
            session_resident: false,
            available_ram_bytes: 512 * MIB,
            available_disk_bytes: 512 * MIB,
            pressure: MemoryPressure::Normal,
            thermal: ThermalState::Critical,
            expected_admitted: false,
            expected_reason: Some(RefusalReason::DevicePressureCritical),
        },
        TableCase {
            name: "distil_student_train_admitted_and_teacher_not_resident",
            job: JobSpec::Distil(DistilJobParams {
                phase: DistilPhase::StudentTrain,
                student_param_count: 100_000,
                student_layers: 2,
                student_hidden_size: 64,
                max_seq_len: 128,
                top_k: 8,
                corpus_tokens: 4096,
            }),
            session_resident: false,
            available_ram_bytes: 256 * MIB,
            available_disk_bytes: 128 * MIB,
            pressure: MemoryPressure::Normal,
            thermal: ThermalState::Nominal,
            expected_admitted: true,
            expected_reason: None,
        },
        TableCase {
            name: "cpu_quantize_refused_on_host_memory_only",
            job: JobSpec::Quantize(QuantizeJobParams {
                use_device_kernel: false,
                ..QuantizeJobParams::default()
            }),
            session_resident: false,
            // Budget leaves only 1 KiB above safety headroom, so host_shortfall > 0 while device_bytes_peak == 0
            available_ram_bytes: DEFAULT_JOB_HEADROOM_BYTES + 1024,
            available_disk_bytes: 128 * MIB,
            pressure: MemoryPressure::Normal,
            thermal: ThermalState::Nominal,
            expected_admitted: false,
            expected_reason: Some(RefusalReason::HostMemoryExceeded),
        },
    ]
}

#[test]
fn test_table_driven_admitted_and_refused_resource_plans() -> Result<()> {
    let (archive_bytes, _payload_base) = build_tiny_safetensors_fixture()?;
    let header = ArchiveHeaderSummary::parse_header_only(
        archive_bytes.as_slice(),
        DEFAULT_QUANTIZE_ROW_BLOCK,
    )?;
    let model_spec = make_tiny_model_spec();
    let floor = compute_feasibility_floor(&model_spec, &SessionShape::default(), 4);

    let cases = build_table_cases(floor.total_floor_bytes);

    for case in &cases {
        let device = make_device_profile(
            case.available_ram_bytes,
            MemoryArchitecture::Unified,
            case.pressure,
            case.thermal,
        );
        let admission = plan_and_admit_job(
            &header,
            Some(&model_spec),
            case.session_resident,
            &case.job,
            &device,
            case.available_disk_bytes,
            DEFAULT_JOB_HEADROOM_BYTES,
        );

        assert_eq!(
            admission.is_admitted(),
            case.expected_admitted,
            "Case '{}' admission mismatch: got {admission:?}",
            case.name
        );

        let plan = admission.plan();
        assert_eq!(plan.breakdown.header_bytes, header.header_bytes);
        assert_eq!(plan.breakdown.io_staging_bytes, WRITER_STREAM_BUFFER_BYTES);
        assert_eq!(
            plan.breakdown.safety_headroom_bytes,
            DEFAULT_JOB_HEADROOM_BYTES
        );
        if case.session_resident {
            assert_eq!(plan.inference_floor_bytes, floor.total_floor_bytes);
        } else {
            assert_eq!(plan.inference_floor_bytes, 0);
        }

        // Verify exact closed-form summation
        let expected_host_peak = plan.breakdown.header_bytes
            + plan.breakdown.weight_working_set_bytes
            + plan.breakdown.trainable_param_and_grad_bytes
            + plan.breakdown.optimizer_state_bytes
            + plan.breakdown.activation_working_set_bytes
            + plan.breakdown.chunked_logits_bytes
            + plan.breakdown.io_staging_bytes;
        assert_eq!(
            plan.host_bytes_peak, expected_host_peak,
            "Case '{}' host_bytes_peak does not equal sum of breakdown terms",
            case.name
        );

        if let Admission::Refused {
            plan: ref_plan,
            shortfall,
            reason,
            breakdown,
        } = admission
        {
            assert_eq!(Some(reason), case.expected_reason, "Case '{}'", case.name);
            assert_eq!(ref_plan.breakdown, breakdown);

            let expected_eff_cap = case
                .available_ram_bytes
                .saturating_sub(DEFAULT_JOB_HEADROOM_BYTES)
                .saturating_sub(ref_plan.inference_floor_bytes);
            assert_eq!(shortfall.effective_host_cap_bytes, expected_eff_cap);
            assert_eq!(
                shortfall.host_shortfall_bytes,
                ref_plan.host_bytes_peak.saturating_sub(expected_eff_cap),
                "Case '{}' exact host_shortfall_bytes mismatch",
                case.name
            );
            assert_eq!(
                shortfall.scratch_disk_shortfall_bytes,
                ref_plan
                    .scratch_disk_bytes
                    .saturating_sub(case.available_disk_bytes),
                "Case '{}' exact scratch_disk_shortfall_bytes mismatch",
                case.name
            );
        }
    }

    Ok(())
}
