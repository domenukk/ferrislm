// verification-level: V5
//! Acceptance and parity tests for `L137.C.2`:
//! True Multi-Sequence Batched Decode (`n_parallel <= 8`, `DecodeBatch`, `KvViewTable`,
//! `BatchCoalescingWindow::step_decode_batch`, `execute_multi_session_decode_batch`, and
//! `step_coalesced_decode_batch`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    mem::size_of,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use flm_common::{GenerationConfig, TokenId};
use flm_engine::{Engine, decode::decode_step, prefill::prefill};
use flm_model::{
    ModelConfig,
    model::{AttentionModule, MlpModule, Model},
    modules::linear::{QuantBuffer, QuantLinear},
};
use flm_runtime::{
    ContinuousBatchScheduler, DecodeBatch, KvSlotView, KvViewTable, MAX_DECODE_BATCH,
    MultiSessionDecodeSlot, SessionId, execute_multi_session_decode_batch,
    step_coalesced_decode_batch,
};
use flm_testkit::tiny_model::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use gpu_compute::{
    BufferDesc, BufferHandle, CommandRecorder, ComputeDevice, ComputeKernel, DeviceBuffer,
    DeviceCaps, DeviceError, DeviceKindHint, KernelSpec, MailboxSupport, MemoryUsage,
    ReadbackTicket, SubgroupSupport, UploadStrategy,
};

#[derive(Debug)]
struct HostOnlyBuffer {
    handle: BufferHandle,
    size_bytes: u64,
}

impl DeviceBuffer for HostOnlyBuffer {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn handle(&self) -> BufferHandle {
        self.handle
    }

    fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    fn write_bytes(&self, _offset: u64, _data: &[u8]) -> Result<(), DeviceError> {
        Ok(())
    }

    fn read_bytes(&self, _offset: u64, out: &mut [u8]) -> Result<(), DeviceError> {
        out.fill(0);
        Ok(())
    }
}

#[derive(Debug)]
struct HostCpuTestDevice {
    caps: DeviceCaps,
    next_handle: AtomicU64,
}

impl HostCpuTestDevice {
    const fn new() -> Self {
        Self {
            caps: DeviceCaps {
                subgroup: SubgroupSupport {
                    subgroup_size: 32,
                    supports_basic: true,
                    supports_arithmetic: true,
                },
                max_storage_buffer_range: 64 * 1024 * 1024,
                max_buffer_size: 64 * 1024 * 1024,
                min_storage_buffer_offset_alignment: 256,
                max_bindings_per_dispatch: 16,
                max_push_constant_size: 128,
                supports_f16: true,
                supports_timestamps: false,
                supports_cooperative_matrix: false,
                supports_cooperative_matrix2: false,
                supports_shader_bfloat16: false,
                supports_metal_objects: false,
                has_integer_dot_product: false,
                max_workgroup_invocations: 256,
                supports_aliased_storage_bindings: true,
                mailbox_support: MailboxSupport::FenceFallback,
                upload_strategy: UploadStrategy::DirectUnified,
                kind_hint: DeviceKindHint::Cpu,
                vendor_id: 0,
                device_id: 0,
                driver_version: 0,
                architecture: gpu_compute::caps::GpuArchitecture::Generic,
                kernel_tuning: gpu_compute::caps::TUNING_GENERIC,
            },
            next_handle: AtomicU64::new(1),
        }
    }
}

impl ComputeDevice for HostCpuTestDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn name(&self) -> &'static str {
        "cpu"
    }

    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    fn memory_usage(&self) -> Option<MemoryUsage> {
        None
    }

    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let id = self.next_handle.fetch_add(1, Ordering::Relaxed);
        Ok(Arc::new(HostOnlyBuffer {
            handle: BufferHandle(id),
            size_bytes: desc.size_bytes,
        }))
    }

    fn compile(&self, _spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        Err(DeviceError::Backend {
            message: "CPU test device does not compile shaders".to_owned(),
        })
    }

    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        Err(DeviceError::Backend {
            message: "CPU test device does not record command streams".to_owned(),
        })
    }

    fn enqueue_read(
        &self,
        _buffer: &dyn DeviceBuffer,
        _offset: usize,
        _len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        Err(DeviceError::Backend {
            message: "CPU test device does not enqueue async reads".to_owned(),
        })
    }

    fn poll_read(&self, _ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        Err(DeviceError::Backend {
            message: "CPU test device does not poll async reads".to_owned(),
        })
    }
}

fn populate_deterministic_quant_linear(ql: &mut QuantLinear, seed: u64) {
    let w_len = ql.w_q.len();
    let mut w_vec = Vec::with_capacity(w_len);
    for i in 0..w_len {
        let mut word = 0_u32;
        for nibble_idx in 0..8_u32 {
            let mix = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add((i as u64).wrapping_mul(1_442_695_040_888_963_407))
                .wrapping_add(u64::from(nibble_idx).wrapping_mul(22_695_477));
            let nib = match u32::try_from((mix >> 24) & 0x0F).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            word |= nib << (nibble_idx * 4);
        }
        w_vec.push(word);
    }
    ql.w_q = QuantBuffer::Owned(w_vec.into());

    let s_len = ql.scales.len();
    let mut s_vec = Vec::with_capacity(s_len);
    let mut b_vec = Vec::with_capacity(s_len);
    for i in 0..s_len {
        let step_rem = ((i as u64).wrapping_add(seed) % 17) as u16;
        let scale = 0.015_f32 + f32::from(step_rem) * 0.002_f32;
        let signed_rem = i16::from(((i as u64).wrapping_add(seed.wrapping_mul(3)) % 11) as u8) - 5;
        let bias = -0.08_f32 + f32::from(signed_rem) * 0.004_f32;
        s_vec.push(half::bf16::from_f32(scale));
        b_vec.push(half::bf16::from_f32(bias));
    }
    ql.scales = QuantBuffer::Owned(s_vec.into());
    ql.biases = QuantBuffer::Owned(b_vec.into());
}

fn build_deterministic_test_engine() -> flm_common::Result<Arc<Engine>> {
    let spec = TinyModelSpec {
        num_layers: 2,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 128,
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())?;
    let context: Arc<dyn ComputeDevice> = Arc::new(HostCpuTestDevice::new());
    let mut model = Model::zeros(context, &config);

    populate_deterministic_quant_linear(&mut model.word_embeddings, 101);
    populate_deterministic_quant_linear(&mut model.lm_head, 202);

    for (layer_idx, layer) in model.layers.iter_mut().enumerate() {
        let base_seed = ((layer_idx + 1) as u64) * 1_000;
        match &mut layer.attention {
            AttentionModule::Mla(mla) => {
                populate_deterministic_quant_linear(&mut mla.q_a_proj, base_seed + 1);
                populate_deterministic_quant_linear(&mut mla.q_b_proj, base_seed + 2);
                populate_deterministic_quant_linear(&mut mla.kv_a_proj_with_mqa, base_seed + 3);
                populate_deterministic_quant_linear(&mut mla.kv_b_proj, base_seed + 4);
                if let Some(g_proj) = &mut mla.g_proj {
                    populate_deterministic_quant_linear(g_proj, base_seed + 5);
                }
                populate_deterministic_quant_linear(&mut mla.dense, base_seed + 6);
            }
            AttentionModule::Gqa(gqa) => {
                populate_deterministic_quant_linear(&mut gqa.q_proj, base_seed + 1);
                populate_deterministic_quant_linear(&mut gqa.k_proj, base_seed + 2);
                populate_deterministic_quant_linear(&mut gqa.v_proj, base_seed + 3);
                populate_deterministic_quant_linear(&mut gqa.o_proj, base_seed + 4);
            }
            AttentionModule::Kda(kda) => {
                populate_deterministic_quant_linear(&mut kda.q_proj, base_seed + 1);
                populate_deterministic_quant_linear(&mut kda.k_proj, base_seed + 2);
                populate_deterministic_quant_linear(&mut kda.v_proj, base_seed + 3);
                populate_deterministic_quant_linear(&mut kda.f_proj, base_seed + 4);
                populate_deterministic_quant_linear(&mut kda.b_proj, base_seed + 5);
                populate_deterministic_quant_linear(&mut kda.g_proj, base_seed + 6);
                populate_deterministic_quant_linear(&mut kda.o_proj, base_seed + 7);
            }
            AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => {}
        }

        match &mut layer.mlp {
            MlpModule::Dense(dense) => {
                populate_deterministic_quant_linear(&mut dense.gate_proj, base_seed + 10);
                populate_deterministic_quant_linear(&mut dense.up_proj, base_seed + 11);
                populate_deterministic_quant_linear(&mut dense.down_proj, base_seed + 12);
            }
            MlpModule::Moe(moe) => {
                populate_deterministic_quant_linear(&mut moe.shared_gate_proj, base_seed + 20);
                populate_deterministic_quant_linear(&mut moe.shared_up_proj, base_seed + 21);
                populate_deterministic_quant_linear(&mut moe.shared_down_proj, base_seed + 22);
                for (exp_idx, exp) in moe.experts.iter_mut().enumerate() {
                    let exp_seed = base_seed + 100 + (exp_idx as u64) * 10;
                    populate_deterministic_quant_linear(&mut exp.gate_proj, exp_seed + 1);
                    populate_deterministic_quant_linear(&mut exp.up_proj, exp_seed + 2);
                    populate_deterministic_quant_linear(&mut exp.down_proj, exp_seed + 3);
                }
            }
        }
    }

    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let engine =
        Engine::new(Arc::new(model), tokenizer, GenerationConfig::default())?.with_force_cpu(true);
    Ok(Arc::new(engine))
}

#[test]
fn test_multi_session_decode_batch_parity() -> flm_runtime::Result<()> {
    assert_eq!(MAX_DECODE_BATCH, 8);
    assert_eq!(size_of::<KvViewTable>(), 128);

    let engine = build_deterministic_test_engine()?;
    let vocab_size = engine.model.config.vocab_size;
    let scheduler = ContinuousBatchScheduler::new();

    // Heterogeneous prompt lengths, KV ring capacities, and distinct prompts per session slot.
    let prompt_lens: [usize; MAX_DECODE_BATCH] = [3, 7, 11, 5, 9, 4, 13, 6];
    let ring_capacities: [u32; MAX_DECODE_BATCH] = [32, 24, 32, 20, 28, 18, 32, 24];

    for &batch_b in &[1_usize, 2, 4, 8] {
        let mut batched_states = Vec::with_capacity(batch_b);
        let mut serial_states = Vec::with_capacity(batch_b);
        let mut current_tokens = Vec::with_capacity(batch_b);

        for (b, &p_len) in prompt_lens.iter().enumerate().take(batch_b) {
            let prompt: Vec<u32> = (0..p_len)
                .map(|idx| {
                    u32::try_from(((b * 13 + idx * 7 + 3) % (vocab_size - 4)) + 1).unwrap_or(1)
                })
                .collect();

            let mut state_batched = engine.create_session()?;
            let mut state_serial = engine.create_session()?;
            let mut logits_batched = vec![0.0_f32; vocab_size];
            let mut logits_serial = vec![0.0_f32; vocab_size];

            prefill(
                &engine.model,
                &prompt,
                &mut state_batched,
                None,
                &mut logits_batched,
            )?;
            prefill(
                &engine.model,
                &prompt,
                &mut state_serial,
                None,
                &mut logits_serial,
            )?;

            for (v_idx, (&lb, &ls)) in logits_batched.iter().zip(logits_serial.iter()).enumerate() {
                assert_eq!(
                    lb.to_bits(),
                    ls.to_bits(),
                    "Post-prefill logit mismatch at B={batch_b}, session={b}, vocab={v_idx}"
                );
            }

            let next_tok =
                u32::try_from(((b * 19 + p_len * 5 + 11) % (vocab_size - 4)) + 1).unwrap_or(2);
            batched_states.push(state_batched);
            serial_states.push(state_serial);
            current_tokens.push(next_tok);
        }

        // Execute 3 multi-sequence decode steps and verify 0 ULP bit-exact parity against B sequential M=1 decode steps.
        for step_idx in 0..3_usize {
            let mut batch_logits_per_slot: Vec<Vec<f32>> = vec![vec![0.0_f32; vocab_size]; batch_b];
            let report = {
                let mut slots = Vec::with_capacity(batch_b);
                let mut base_offset = 0_u32;
                for ((b, state), out_logits) in batched_states
                    .iter_mut()
                    .enumerate()
                    .zip(batch_logits_per_slot.iter_mut())
                {
                    let rope_pos = u32::try_from(state.step.min(65_534)).unwrap_or(1);
                    let ring_capacity = ring_capacities[b];
                    slots.push(MultiSessionDecodeSlot {
                        session_id: SessionId::new(format!("session-b{batch_b}-s{b}")),
                        token: TokenId::new(current_tokens[b]),
                        pos: rope_pos,
                        ring_capacity,
                        base_offset,
                        state,
                        out_logits,
                    });
                    base_offset = base_offset.saturating_add(64);
                }
                if step_idx % 2 == 0 {
                    scheduler.step_decode_batch(&engine, &mut slots)?
                } else {
                    execute_multi_session_decode_batch(&engine, &mut slots)?
                }
            };

            assert_eq!(report.batch.len(), batch_b);
            assert_eq!(report.batch_size_b, batch_b);
            assert_eq!(report.waves_executed, 1);
            assert_eq!(report.dense_weight_reads_per_layer, batch_b);
            assert_eq!(report.max_decode_batch, MAX_DECODE_BATCH);

            let words = report.kv_view_table.to_u32_words();
            assert_eq!(words.len(), 32);
            let le_bytes = report.kv_view_table.to_le_bytes();
            assert_eq!(le_bytes.len(), 128);
            let mut expected_base_offset = 0_u32;
            for b in 0..batch_b {
                let expected_seq_len =
                    u32::try_from((prompt_lens[b] + step_idx).min(65_534)).unwrap_or(1);
                assert_eq!(report.kv_view_table.base_offset[b], expected_base_offset);
                assert_eq!(report.kv_view_table.seq_len[b], expected_seq_len);
                assert_eq!(report.kv_view_table.ring_capacity[b], ring_capacities[b]);
                assert_eq!(report.kv_view_table.rope_pos[b], expected_seq_len);
                expected_base_offset = expected_base_offset.saturating_add(64);
            }

            // Compare against B sequential M=1 decode steps.
            for (b, batched_row) in batch_logits_per_slot.iter().enumerate() {
                let mut serial_logits = vec![0.0_f32; vocab_size];
                decode_step(
                    &engine.model,
                    current_tokens[b],
                    &mut serial_states[b],
                    &mut serial_logits,
                )?;

                let mut has_nonzero = false;
                for (v_idx, (&actual, &expected)) in
                    batched_row.iter().zip(serial_logits.iter()).enumerate()
                {
                    if actual.abs() > 1.0e-6 {
                        has_nonzero = true;
                    }
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "Bit-exact parity failure at B={batch_b}, step={step_idx}, session={b}, vocab={v_idx}: batched={actual} ({:#010x}) != serial={expected} ({:#010x})",
                        actual.to_bits(),
                        expected.to_bits()
                    );
                }
                assert!(
                    has_nonzero,
                    "Expected non-zero logits at B={batch_b}, step={step_idx}, session={b}"
                );
                assert_eq!(batched_states[b].step, serial_states[b].step);

                // Pick next token deterministically from argmax of logits to feed into the next decode step.
                let mut best_tok = 1_u32;
                let mut best_val = f32::NEG_INFINITY;
                for (idx, &val) in serial_logits.iter().enumerate().skip(1) {
                    if val > best_val {
                        best_val = val;
                        best_tok = u32::try_from(idx).unwrap_or(1);
                    }
                }
                current_tokens[b] = best_tok;
            }
        }
    }

    Ok(())
}

#[test]
fn test_decode_batch_capacity_and_multi_wave_partitioning() -> flm_runtime::Result<()> {
    // 1. Verify DecodeBatch enforces MAX_DECODE_BATCH = 8 and builds KvViewTable accurately.
    let mut batch = DecodeBatch::new();
    assert!(batch.is_empty());
    let mut idx = 0_u32;
    for i in 0..MAX_DECODE_BATCH {
        batch.push_sequence(
            SessionId::new(format!("s-{i}")),
            TokenId::new(10 + idx),
            100 + idx,
            KvSlotView::new(idx * 128, 50 + idx, 256, 100 + idx),
        )?;
        idx = idx.saturating_add(1);
    }
    assert_eq!(batch.len(), MAX_DECODE_BATCH);
    let overflow_res = batch.push_sequence(
        SessionId::new("overflow"),
        TokenId::new(99),
        99,
        KvSlotView::new(0, 1, 16, 1),
    );
    match overflow_res {
        Ok(()) => panic!("Pushing a 9th sequence into DecodeBatch must return an error"),
        Err(err) => assert!(
            err.to_string().contains("DecodeBatch"),
            "Expected DecodeBatch capacity error, got {err}"
        ),
    }

    // 2. Verify step_coalesced_decode_batch partitions 10 concurrent sessions into 2 waves (8 + 2).
    let engine = build_deterministic_test_engine()?;
    let vocab_size = engine.model.config.vocab_size;
    let total_sessions = 10_usize;
    let mut sessions = Vec::with_capacity(total_sessions);
    let mut out_logits_per_session: Vec<Vec<f32>> = vec![vec![0.0_f32; vocab_size]; total_sessions];

    for i in 0..total_sessions {
        let mut s = engine.create_session()?;
        let prompt = [
            u32::try_from(i + 1).unwrap_or(1),
            u32::try_from(i + 5).unwrap_or(5),
        ];
        let mut logits = vec![0.0_f32; vocab_size];
        prefill(&engine.model, &prompt, &mut s, None, &mut logits)?;
        sessions.push(s);
    }

    let wave_reports = {
        let mut slots = Vec::with_capacity(total_sessions);
        let mut slot_u32 = 0_u32;
        for ((i, state), out_logits) in sessions
            .iter_mut()
            .enumerate()
            .zip(out_logits_per_session.iter_mut())
        {
            slots.push(MultiSessionDecodeSlot {
                session_id: SessionId::new(format!("wave-slot-{i}")),
                token: TokenId::new(3 + slot_u32),
                pos: 2,
                ring_capacity: 16,
                base_offset: slot_u32 * 32,
                state,
                out_logits,
            });
            slot_u32 = slot_u32.saturating_add(1);
        }
        step_coalesced_decode_batch(&engine, &mut slots)?
    };

    assert_eq!(wave_reports.len(), 2);
    assert_eq!(wave_reports[0].batch_size_b, 8);
    assert_eq!(wave_reports[1].batch_size_b, 2);

    Ok(())
}
