// verification-level: V5
//! Acceptance and `Gate R` verification tests for `L149.C.2`:
//! Coalesced-batch telemetry (`unique_routed_experts_per_layer` and `total_weight_bytes_read`)
//! populated strictly from real MoE routing recorded during `decode_step`, never from
//! pseudo-routed `route_token_bucket_experts`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::BTreeSet,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use flm_common::{GenerationConfig, TokenId};
use flm_engine::{Engine, SessionState, decode::routed_experts_for_session_layer};
use flm_model::{
    ModelConfig,
    model::{AttentionModule, MlpModule, Model},
    modules::linear::{QuantBuffer, QuantLinear},
};
use flm_runtime::{
    MultiSessionDecodeSlot, SessionId, execute_multi_session_decode_batch,
    worker::slice::BatchCoalescingWindow,
};
use flm_testkit::tiny_model::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use gpu_compute::{
    BufferDesc, BufferHandle, CommandRecorder, ComputeDevice, ComputeKernel, DeviceBuffer,
    DeviceCaps, DeviceError, DeviceKindHint, KernelSpec, MailboxSupport, MemoryUsage,
    ReadbackTicket, SubgroupSupport, UploadStrategy,
    caps::{GpuArchitecture, TUNING_GENERIC},
};

const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_GROUP_SIZE: usize = 64;
const TEST_VOCAB_SIZE: usize = 128;
const TEST_NUM_LAYERS: usize = 3;
const TEST_NUM_EXPERTS: usize = 32;
const TEST_BATCH_B: usize = 4;

fn pseudo_route_token_bucket_experts(
    layer_idx: usize,
    num_experts: usize,
    token: u32,
    pos: u32,
) -> Vec<u32> {
    let n = u32::try_from(num_experts.max(1)).expect("num_experts fits in u32");
    let l = u32::try_from(layer_idx).expect("layer_idx fits in u32");
    let seed = token
        .wrapping_mul(2_654_435_761)
        .wrapping_add(pos.wrapping_mul(224_682_251))
        .wrapping_add(l.wrapping_mul(3_266_489_917));
    (0..8_u32)
        .map(|k| (seed.wrapping_add(k.wrapping_mul(7))) % n)
        .collect()
}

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
                architecture: GpuArchitecture::Generic,
                kernel_tuning: TUNING_GENERIC,
                vendor_id: 0,
                device_id: 0,
                driver_version: 0,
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
        let i_u64 = u64::try_from(i).expect("index fits u64");
        let mut word = 0_u32;
        for nibble_idx in 0..8_u32 {
            let mix = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(i_u64.wrapping_mul(1_442_695_040_888_963_407))
                .wrapping_add(u64::from(nibble_idx).wrapping_mul(22_695_477));
            let nib = u32::try_from((mix >> 24) & 0x0F).expect("masked nibble fits u32");
            word |= nib << (nibble_idx * 4);
        }
        w_vec.push(word);
    }
    ql.w_q = QuantBuffer::Owned(w_vec.into());

    let s_len = ql.scales.len();
    let mut s_vec = Vec::with_capacity(s_len);
    let mut b_vec = Vec::with_capacity(s_len);
    for i in 0..s_len {
        let i_u64 = u64::try_from(i).expect("index fits u64");
        let step_rem = u16::try_from(i_u64.wrapping_add(seed) % 17).expect("mod 17 fits u16");
        let scale = 0.015_f32 + f32::from(step_rem) * 0.002_f32;
        let rem_u8 =
            u8::try_from(i_u64.wrapping_add(seed.wrapping_mul(3)) % 11).expect("mod 11 fits u8");
        let signed_rem = i16::from(rem_u8) - 5;
        let bias = -0.08_f32 + f32::from(signed_rem) * 0.004_f32;
        s_vec.push(half::bf16::from_f32(scale));
        b_vec.push(half::bf16::from_f32(bias));
    }
    ql.scales = QuantBuffer::Owned(s_vec.into());
    ql.biases = QuantBuffer::Owned(b_vec.into());
}

fn build_moe_test_engine(num_layers: usize, num_experts: usize) -> flm_common::Result<Arc<Engine>> {
    let spec = TinyModelSpec {
        num_layers,
        num_experts,
        hidden_size: TEST_HIDDEN_SIZE,
        intermediate_size: TEST_INTERMEDIATE_SIZE,
        group_size: TEST_GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())?;
    let context: Arc<dyn ComputeDevice> = Arc::new(HostCpuTestDevice::new());
    let mut model = Model::zeros(context, &config);

    populate_deterministic_quant_linear(&mut model.word_embeddings, 101);
    populate_deterministic_quant_linear(&mut model.lm_head, 202);

    for (layer_idx, layer) in model.layers.iter_mut().enumerate() {
        let base_seed = u64::try_from(layer_idx + 1).expect("layer_idx fits u64") * 1_000;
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
                // Populate real router gate weights and biases so MoeBlock::route_expert_ids
                // routes tokens according to the actual hidden state m_in.
                let mut gate_w = vec![0.0_f32; moe.num_experts * moe.hidden_size];
                for e in 0..moe.num_experts {
                    for d in 0..moe.hidden_size {
                        let mix = u16::try_from((layer_idx * 31 + e * 17 + d * 13 + 7) % 41)
                            .expect("mod 41 fits u16");
                        if let Some(slot) = gate_w.get_mut(e * moe.hidden_size + d) {
                            *slot = (f32::from(mix) - 20.0_f32) * 0.09_f32;
                        }
                    }
                }
                moe.gate_weight = gate_w;

                let mut bias_w = vec![0.0_f32; moe.num_experts];
                for (e, slot) in bias_w.iter_mut().enumerate() {
                    let preferred_base = (layer_idx * 5 + 2) % moe.num_experts;
                    let dist = e.abs_diff(preferred_base);
                    *slot = if dist < 6 {
                        2.5_f32
                            - f32::from(u8::try_from(dist).expect("dist < 6 fits u8")) * 0.15_f32
                    } else {
                        -1.2_f32
                            + f32::from(
                                u8::try_from((e * 7 + layer_idx) % 11).expect("mod 11 fits u8"),
                            ) * 0.05_f32
                    };
                }
                moe.expert_bias = bias_w;

                for (exp_idx, exp) in moe.experts.iter_mut().enumerate() {
                    let exp_seed =
                        base_seed + 100 + u64::try_from(exp_idx).expect("exp_idx fits u64") * 10;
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
fn test_l149_coalesced_batch_telemetry_matches_real_moe_routing_and_not_pseudo_bucket()
-> flm_common::Result<()> {
    let engine = build_moe_test_engine(TEST_NUM_LAYERS, TEST_NUM_EXPERTS)?;
    let vocab_size = engine.model.config.vocab_size;

    // Layer 0 in TinyModelSpec is Dense (`first_k_dense_replace = 1`); Layers 1 and 2 are MoE.
    assert!(matches!(engine.model.layers[0].mlp, MlpModule::Dense(_)));
    assert!(matches!(engine.model.layers[1].mlp, MlpModule::Moe(_)));
    assert!(matches!(engine.model.layers[2].mlp, MlpModule::Moe(_)));

    let prefixes: [Vec<u32>; TEST_BATCH_B] = [
        vec![2, 5, 9, 14],
        vec![3, 8, 12, 19, 25, 31],
        vec![4, 11, 17, 23, 29, 35, 41, 47],
        vec![6, 15, 24, 33, 42],
    ];
    let step_tokens: [u32; TEST_BATCH_B] = [7, 21, 38, 55];
    let [tok0, tok1, tok2, tok3] = step_tokens;

    let mut positions = [0_u32; TEST_BATCH_B];
    let mut s0 = SessionState::for_model(&engine.model);
    let mut s1 = SessionState::for_model(&engine.model);
    let mut s2 = SessionState::for_model(&engine.model);
    let mut s3 = SessionState::for_model(&engine.model);

    for ((prefix, pos_out), state) in prefixes
        .iter()
        .zip(positions.iter_mut())
        .zip([&mut s0, &mut s1, &mut s2, &mut s3])
    {
        state.force_cpu = true;
        let mut scratch_logits = vec![0.0_f32; vocab_size];
        for &tok in prefix {
            flm_engine::decode::decode_step(&engine.model, tok, state, &mut scratch_logits)?;
        }
        *pos_out = u32::try_from(prefix.len()).map_err(|e| {
            flm_common::Error::InvalidShape(format!("prefix length overflowed u32: {e}"))
        })?;
    }

    let [pos0, pos1, pos2, pos3] = positions;
    let mut l0 = vec![0.0_f32; vocab_size];
    let mut l1 = vec![0.0_f32; vocab_size];
    let mut l2 = vec![0.0_f32; vocab_size];
    let mut l3 = vec![0.0_f32; vocab_size];

    let mut slots = [
        MultiSessionDecodeSlot {
            session_id: SessionId::new("l149-sess-0"),
            token: TokenId::new(tok0),
            pos: pos0,
            ring_capacity: 0,
            base_offset: 0,
            state: &mut s0,
            out_logits: &mut l0,
        },
        MultiSessionDecodeSlot {
            session_id: SessionId::new("l149-sess-1"),
            token: TokenId::new(tok1),
            pos: pos1,
            ring_capacity: 0,
            base_offset: 64,
            state: &mut s1,
            out_logits: &mut l1,
        },
        MultiSessionDecodeSlot {
            session_id: SessionId::new("l149-sess-2"),
            token: TokenId::new(tok2),
            pos: pos2,
            ring_capacity: 0,
            base_offset: 128,
            state: &mut s2,
            out_logits: &mut l2,
        },
        MultiSessionDecodeSlot {
            session_id: SessionId::new("l149-sess-3"),
            token: TokenId::new(tok3),
            pos: pos3,
            ring_capacity: 0,
            base_offset: 192,
            state: &mut s3,
            out_logits: &mut l3,
        },
    ];

    let report = BatchCoalescingWindow::default()
        .step_decode_batch(&engine, &mut slots)
        .map_err(|e| flm_common::Error::Compute(format!("step_decode_batch failed: {e}")))?;

    assert_eq!(
        report.unique_routed_experts_per_layer.len(),
        TEST_NUM_LAYERS
    );
    assert_eq!(
        report.unique_routed_experts_per_layer.first().copied(),
        Some(0)
    );
    for slot in &slots {
        assert_eq!(
            routed_experts_for_session_layer(&engine.model, slot.state, 0).len(),
            0
        );
    }

    // 2. MoE Layers 1 and 2 MUST match the exact union of experts routed by MoeBlock::route_expert_ids
    // on each session's actual layer_m_in during decode_step, and MUST differ from pseudo_route_token_bucket_experts.
    let mut expected_unique_per_layer = vec![0_usize; TEST_NUM_LAYERS];
    let mut expected_naive_slots_per_layer = vec![0_usize; TEST_NUM_LAYERS];
    let mut pseudo_unique_per_layer = vec![0_usize; TEST_NUM_LAYERS];

    for layer_idx in 0..TEST_NUM_LAYERS {
        let mut pseudo_bucket = BTreeSet::new();
        for (&step_tok, &pos) in step_tokens.iter().zip(positions.iter()) {
            for eid in pseudo_route_token_bucket_experts(layer_idx, TEST_NUM_EXPERTS, step_tok, pos)
            {
                pseudo_bucket.insert(eid);
            }
        }
        if let Some(slot_out) = pseudo_unique_per_layer.get_mut(layer_idx) {
            *slot_out = pseudo_bucket.len();
        }

        if let Some(MlpModule::Moe(moe)) = engine.model.layers.get(layer_idx).map(|l| &l.mlp) {
            let mut real_bucket = BTreeSet::new();
            let mut real_naive = 0_usize;
            for (b, slot) in slots.iter().enumerate() {
                let recorded =
                    routed_experts_for_session_layer(&engine.model, slot.state, layer_idx);
                assert_eq!(
                    recorded.len(),
                    moe.top_k,
                    "MoE layer {layer_idx} session {b} must record top_k={} experts",
                    moe.top_k
                );
                real_naive = real_naive.saturating_add(recorded.len());

                let m_in = slot
                    .state
                    .model_state
                    .layer_m_in
                    .get(layer_idx)
                    .map_or(&[][..], Vec::as_slice);
                let direct_gate_ids: Vec<u32> = moe
                    .route_expert_ids(m_in)
                    .into_iter()
                    .map(|eid| u32::try_from(eid.get()).expect("expert id fits u32"))
                    .collect();
                assert_eq!(
                    recorded, direct_gate_ids,
                    "Session {b} recorded experts on layer {layer_idx} must equal MoeBlock::route_expert_ids(m_in)"
                );

                let step_tok = step_tokens.get(b).copied().expect("step_tok for slot");
                let pos = positions.get(b).copied().expect("pos for slot");
                let pseudo_ids =
                    pseudo_route_token_bucket_experts(layer_idx, TEST_NUM_EXPERTS, step_tok, pos);
                assert_ne!(
                    recorded, pseudo_ids,
                    "Real MoE gate routing on layer {layer_idx} session {b} must differ from pseudo-routing formula"
                );

                for eid in recorded {
                    real_bucket.insert(eid);
                }
            }
            if let Some(slot_out) = expected_unique_per_layer.get_mut(layer_idx) {
                *slot_out = real_bucket.len();
            }
            if let Some(slot_out) = expected_naive_slots_per_layer.get_mut(layer_idx) {
                *slot_out = real_naive;
            }
            assert_ne!(
                real_bucket, pseudo_bucket,
                "Union of real routed experts on MoE layer {layer_idx} must differ from pseudo-routing bucket"
            );
        }
    }

    assert_eq!(
        report.unique_routed_experts_per_layer, expected_unique_per_layer,
        "Coalesced batch report unique_routed_experts_per_layer must match exact recorded MoE routing"
    );
    assert_ne!(
        report.unique_routed_experts_per_layer, pseudo_unique_per_layer,
        "Coalesced batch report unique_routed_experts_per_layer must differ from pseudo-routing formula"
    );

    let layers_non_routed: u64 = engine
        .model
        .layers
        .iter()
        .map(|l| u64::try_from(l.non_routed_weight_bytes()).expect("layer bytes fit u64"))
        .sum();
    let lm_head_bytes =
        u64::try_from(engine.model.lm_head.resident_weight_bytes()).expect("lm_head bytes fit u64");
    let expert_bundle_bytes =
        u64::try_from(engine.model.expert_bundle_bytes()).expect("expert bundle bytes fit u64");
    let batch_m = u64::try_from(TEST_BATCH_B).expect("batch fits u64");
    let dense_bytes = batch_m
        .saturating_mul(layers_non_routed)
        .saturating_add(lm_head_bytes);
    let expected_expert_bytes: u64 = expected_naive_slots_per_layer
        .iter()
        .map(|&count| (count as u64).saturating_mul(expert_bundle_bytes))
        .sum();
    let pseudo_expert_bytes: u64 = pseudo_unique_per_layer
        .iter()
        .map(|&count| (count as u64).saturating_mul(expert_bundle_bytes))
        .sum();
    let expected_total_bytes = dense_bytes.saturating_add(expected_expert_bytes);
    let pseudo_total_bytes = dense_bytes.saturating_add(pseudo_expert_bytes);

    assert_eq!(
        report.total_weight_bytes_read, expected_total_bytes,
        "total_weight_bytes_read must equal model non-routed + shared lm_head + real MoE expert bytes"
    );
    assert_ne!(
        report.total_weight_bytes_read, pseudo_total_bytes,
        "total_weight_bytes_read must differ from pseudo-routed total weight bytes"
    );

    Ok(())
}

#[test]
fn test_l149_dense_only_model_reports_zero_routed_experts() -> flm_common::Result<()> {
    // 1-layer TinyModelSpec has only Layer 0 (`first_k_dense_replace = 1`), which is MlpModule::Dense.
    let engine = build_moe_test_engine(1, TEST_NUM_EXPERTS)?;
    assert_eq!(engine.model.layers.len(), 1);
    assert!(matches!(
        engine.model.layers.first().map(|l| &l.mlp),
        Some(MlpModule::Dense(_))
    ));

    let vocab_size = engine.model.config.vocab_size;
    let mut s0 = SessionState::for_model(&engine.model);
    let mut s1 = SessionState::for_model(&engine.model);
    s0.force_cpu = true;
    s1.force_cpu = true;
    let mut l0 = vec![0.0_f32; vocab_size];
    let mut l1 = vec![0.0_f32; vocab_size];

    let mut slots = [
        MultiSessionDecodeSlot {
            session_id: SessionId::new("dense-0"),
            token: TokenId::new(4),
            pos: 0,
            ring_capacity: 0,
            base_offset: 0,
            state: &mut s0,
            out_logits: &mut l0,
        },
        MultiSessionDecodeSlot {
            session_id: SessionId::new("dense-1"),
            token: TokenId::new(11),
            pos: 0,
            ring_capacity: 0,
            base_offset: 32,
            state: &mut s1,
            out_logits: &mut l1,
        },
    ];

    let report = execute_multi_session_decode_batch(&engine, &mut slots)
        .map_err(|e| flm_common::Error::Compute(format!("dense batch failed: {e}")))?;

    assert_eq!(
        report.unique_routed_experts_per_layer,
        vec![0],
        "Dense-only model must report 0 routed experts per layer"
    );
    let layer0_bytes = u64::try_from(engine.model.layers[0].non_routed_weight_bytes())
        .expect("layer0 bytes fit u64");
    let lm_head_bytes =
        u64::try_from(engine.model.lm_head.resident_weight_bytes()).expect("lm_head bytes fit u64");
    let expected_dense_only_bytes = 2_u64
        .saturating_mul(layer0_bytes)
        .saturating_add(lm_head_bytes);
    assert_eq!(
        report.total_weight_bytes_read, expected_dense_only_bytes,
        "Dense-only model must read 0 MoE expert bundle bytes"
    );

    Ok(())
}
