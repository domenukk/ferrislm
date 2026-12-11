// verification-level: V5
//! Synthetic tiny model test for streaming equivalence and thrashing.
#![cfg(test)]

//! Tests:
//! 1. 2 layers, 8 experts, hidden 64.
//! 2. Streaming equivalence: --resident vs streaming matches with `rel_l2` < 1e-6.
//! 3. Thrashing: slots = 3 with 8 experts.
//! 4. Prerouter lookahead prefetch: issue token t requests during token t-1.

use std::{
    fs::File,
    io::Write,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_common::{ExpertId, LayerIdx, SlotId};
use flm_quant::{QuantizedMatrix, bf16_bytes_to_f32_vec, qmv};
use flm_safetensors::SafeTensors;
use flm_stream::{
    io::IoPool,
    options::StreamOptions,
    prefetch::PrefetchCoordinator,
    residency::ResidencyManager,
    slots::{SlotPool, VulkanSlotPool},
    store::{ExpertBundleRef, ExpertStore},
};
use flm_testkit::tolerance::{TOL_STREAMING_EQUIVALENCE, rel_l2};

static MODEL_COUNTER: AtomicUsize = AtomicUsize::new(200);

struct TempFile {
    path: PathBuf,
}

impl Drop for TempFile {
    fn drop(&mut self) {
        drop(std::fs::remove_file(&self.path));
    }
}

const NUM_LAYERS: usize = 2;
const NUM_EXPERTS: usize = 8;
const HIDDEN_DIM: usize = 64;
const INTERMEDIATE_DIM: usize = 64;
const GROUP_SIZE: usize = 32;

const GATE_W_BYTES: usize = INTERMEDIATE_DIM * (HIDDEN_DIM.div_ceil(8)) * 4; // 64 * 8 * 4 = 2048
const GATE_S_BYTES: usize = INTERMEDIATE_DIM * (HIDDEN_DIM.div_ceil(GROUP_SIZE)) * 2; // 64 * 2 * 2 = 256
const GATE_B_BYTES: usize = INTERMEDIATE_DIM * (HIDDEN_DIM.div_ceil(GROUP_SIZE)) * 2; // 256

const UP_W_BYTES: usize = GATE_W_BYTES;
const UP_S_BYTES: usize = GATE_S_BYTES;
const UP_B_BYTES: usize = GATE_B_BYTES;

const DOWN_W_BYTES: usize = HIDDEN_DIM * (INTERMEDIATE_DIM.div_ceil(8)) * 4; // 2048
const DOWN_S_BYTES: usize = HIDDEN_DIM * (INTERMEDIATE_DIM.div_ceil(GROUP_SIZE)) * 2; // 256
const DOWN_B_BYTES: usize = HIDDEN_DIM * (INTERMEDIATE_DIM.div_ceil(GROUP_SIZE)) * 2; // 256

const TINY_BUNDLE_BYTES: usize = (GATE_W_BYTES + GATE_S_BYTES + GATE_B_BYTES)
    + (UP_W_BYTES + UP_S_BYTES + UP_B_BYTES)
    + (DOWN_W_BYTES + DOWN_S_BYTES + DOWN_B_BYTES); // 7680 bytes

fn create_tensor_payload(suffix: &str, total_bytes: usize) -> Vec<u8> {
    let mut data = Vec::with_capacity(total_bytes);
    if suffix.ends_with(".weight") {
        for i in 0..total_bytes.div_ceil(4) {
            let i_u32 = match u32::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let w = 0x1234_5678u32.wrapping_add(i_u32.wrapping_mul(17));
            data.extend_from_slice(&w.to_le_bytes());
        }
    } else if suffix.ends_with(".scales") {
        for i in 0..total_bytes.div_ceil(2) {
            let rem = match u8::try_from(i % 7).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let s_val = 0.05 + f32::from(rem) * 0.002;
            let s = flm_quant::f32_to_bf16_bits(s_val);
            data.extend_from_slice(&s.to_le_bytes());
        }
    } else {
        for i in 0..total_bytes.div_ceil(2) {
            let rem = match u8::try_from(i % 5).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let b_val = 0.01 + f32::from(rem) * 0.001;
            let b = flm_quant::f32_to_bf16_bits(b_val);
            data.extend_from_slice(&b.to_le_bytes());
        }
    }
    data
}

type ExpertSpec = (&'static str, &'static str, Vec<usize>, usize);

fn expert_tensor_specs() -> [ExpertSpec; 9] {
    [
        (
            "gate_proj.weight",
            "U32",
            vec![NUM_EXPERTS, INTERMEDIATE_DIM, HIDDEN_DIM.div_ceil(8)],
            GATE_W_BYTES,
        ),
        (
            "gate_proj.scales",
            "BF16",
            vec![
                NUM_EXPERTS,
                INTERMEDIATE_DIM,
                HIDDEN_DIM.div_ceil(GROUP_SIZE),
            ],
            GATE_S_BYTES,
        ),
        (
            "gate_proj.biases",
            "BF16",
            vec![
                NUM_EXPERTS,
                INTERMEDIATE_DIM,
                HIDDEN_DIM.div_ceil(GROUP_SIZE),
            ],
            GATE_B_BYTES,
        ),
        (
            "up_proj.weight",
            "U32",
            vec![NUM_EXPERTS, INTERMEDIATE_DIM, HIDDEN_DIM.div_ceil(8)],
            UP_W_BYTES,
        ),
        (
            "up_proj.scales",
            "BF16",
            vec![
                NUM_EXPERTS,
                INTERMEDIATE_DIM,
                HIDDEN_DIM.div_ceil(GROUP_SIZE),
            ],
            UP_S_BYTES,
        ),
        (
            "up_proj.biases",
            "BF16",
            vec![
                NUM_EXPERTS,
                INTERMEDIATE_DIM,
                HIDDEN_DIM.div_ceil(GROUP_SIZE),
            ],
            UP_B_BYTES,
        ),
        (
            "down_proj.weight",
            "U32",
            vec![NUM_EXPERTS, HIDDEN_DIM, INTERMEDIATE_DIM.div_ceil(8)],
            DOWN_W_BYTES,
        ),
        (
            "down_proj.scales",
            "BF16",
            vec![
                NUM_EXPERTS,
                HIDDEN_DIM,
                INTERMEDIATE_DIM.div_ceil(GROUP_SIZE),
            ],
            DOWN_S_BYTES,
        ),
        (
            "down_proj.biases",
            "BF16",
            vec![
                NUM_EXPERTS,
                HIDDEN_DIM,
                INTERMEDIATE_DIM.div_ceil(GROUP_SIZE),
            ],
            DOWN_B_BYTES,
        ),
    ]
}

/// Generate a synthetic safetensors checkpoint for the tiny model (2 layers, 8 experts, hidden 64).
fn generate_tiny_safetensors() -> TempFile {
    let id = MODEL_COUNTER.fetch_add(1, Ordering::SeqCst);
    let path = std::env::temp_dir().join(format!(
        "flm_tiny_model_{}_{}.safetensors",
        std::process::id(),
        id
    ));
    let mut file = File::create(&path).expect("Failed to create tiny model temp file");

    let mut header_map = serde_json::Map::new();
    let mut metadata = serde_json::Map::new();
    metadata.insert(
        "model_type".to_owned(),
        serde_json::Value::String("flm-tiny".to_owned()),
    );
    header_map.insert(
        "__metadata__".to_owned(),
        serde_json::Value::Object(metadata),
    );

    let per_expert_specs = expert_tensor_specs();

    let mut current_offset = 0usize;
    let mut tensor_payloads = Vec::new();

    for l in 0..NUM_LAYERS {
        for (suffix, dtype, shape, per_exp_len) in &per_expert_specs {
            let tensor_name = format!("model.layers.{l}.mlp.experts.{suffix}");
            let total_bytes = per_exp_len * NUM_EXPERTS;

            let mut tensor_meta = serde_json::Map::new();
            tensor_meta.insert(
                "dtype".to_owned(),
                serde_json::Value::String((*dtype).to_owned()),
            );
            tensor_meta.insert(
                "shape".to_owned(),
                serde_json::Value::Array(
                    shape
                        .iter()
                        .map(|&d| serde_json::Value::Number(serde_json::Number::from(d)))
                        .collect(),
                ),
            );
            tensor_meta.insert(
                "data_offsets".to_owned(),
                serde_json::Value::Array(vec![
                    serde_json::Value::Number(serde_json::Number::from(current_offset)),
                    serde_json::Value::Number(serde_json::Number::from(
                        current_offset + total_bytes,
                    )),
                ]),
            );

            header_map.insert(tensor_name, serde_json::Value::Object(tensor_meta));
            current_offset += total_bytes;

            tensor_payloads.push(create_tensor_payload(suffix, total_bytes));
        }
    }

    let header_json = serde_json::to_string(&header_map).unwrap();
    let header_bytes = header_json.as_bytes();
    let header_len = u64::try_from(header_bytes.len()).unwrap();

    file.write_all(&header_len.to_le_bytes()).unwrap();
    file.write_all(header_bytes).unwrap();
    for payload in &tensor_payloads {
        file.write_all(payload).unwrap();
    }
    file.flush().unwrap();

    TempFile { path }
}

struct TinyExpertWeights<'a> {
    gate_w: &'a [u8],
    gate_s: &'a [u8],
    gate_b: &'a [u8],
    up_w: &'a [u8],
    up_s: &'a [u8],
    up_b: &'a [u8],
    down_w: &'a [u8],
    down_s: &'a [u8],
    down_b: &'a [u8],
}

/// Helper to compute `SwiGLU` forward pass for a single expert using decoded slices.
fn compute_expert(x: &[f32], weights: &TinyExpertWeights<'_>) -> Vec<f32> {
    let to_u32 = |bytes: &[u8]| -> Vec<u32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect()
    };

    let gate_weight = to_u32(weights.gate_w);
    let gate_scale = bf16_bytes_to_f32_vec(weights.gate_s).unwrap();
    let gate_bias = bf16_bytes_to_f32_vec(weights.gate_b).unwrap();

    let up_weight = to_u32(weights.up_w);
    let up_scale = bf16_bytes_to_f32_vec(weights.up_s).unwrap();
    let up_bias = bf16_bytes_to_f32_vec(weights.up_b).unwrap();

    let down_weight = to_u32(weights.down_w);
    let down_scale = bf16_bytes_to_f32_vec(weights.down_s).unwrap();
    let down_bias = bf16_bytes_to_f32_vec(weights.down_b).unwrap();

    let mut gate_out = vec![0.0f32; INTERMEDIATE_DIM];
    let mut up_out = vec![0.0f32; INTERMEDIATE_DIM];

    let gate_mat = QuantizedMatrix::from_dims(
        &gate_weight,
        &gate_scale,
        &gate_bias,
        INTERMEDIATE_DIM,
        HIDDEN_DIM,
        GROUP_SIZE,
    );
    qmv(x, &gate_mat, &mut gate_out).unwrap();

    let up_mat = QuantizedMatrix::from_dims(
        &up_weight,
        &up_scale,
        &up_bias,
        INTERMEDIATE_DIM,
        HIDDEN_DIM,
        GROUP_SIZE,
    );
    qmv(x, &up_mat, &mut up_out).unwrap();

    // SwiGLU: silu(gate) * up
    let mut swiglu = vec![0.0f32; INTERMEDIATE_DIM];
    for ((item, &g), &u) in swiglu.iter_mut().zip(&gate_out).zip(&up_out) {
        let silu = g / (1.0 + (-g).exp());
        *item = silu * u;
    }

    let mut down_out = vec![0.0f32; HIDDEN_DIM];
    let down_mat = QuantizedMatrix::from_dims(
        &down_weight,
        &down_scale,
        &down_bias,
        HIDDEN_DIM,
        INTERMEDIATE_DIM,
        GROUP_SIZE,
    );
    qmv(&swiglu, &down_mat, &mut down_out).unwrap();

    down_out
}

/// Compute expert from an `ExpertBundleRef`.
fn compute_expert_bundle(x: &[f32], b: &ExpertBundleRef<'_>) -> Vec<f32> {
    let weights = TinyExpertWeights {
        gate_w: b.gate_w,
        gate_s: b.gate_s,
        gate_b: b.gate_b,
        up_w: b.up_w,
        up_s: b.up_s,
        up_b: b.up_b,
        down_w: b.down_w,
        down_s: b.down_s,
        down_b: b.down_b,
    };
    compute_expert(x, &weights)
}

/// Compute expert by reading from an up-first packed slot in the slot pool.
fn compute_expert_from_slot(x: &[f32], slot_pool: &dyn SlotPool, slot: SlotId) -> Vec<f32> {
    let mut data = vec![0u8; TINY_BUNDLE_BYTES];
    slot_pool
        .read_slot(slot, &mut data)
        .expect("Failed to read slot");

    // In up-first ordering (Trap T4):
    // [up_w, up_s, up_b, gate_w, gate_s, gate_b, down_w, down_s, down_b]
    let (up_w, rest) = data.split_at(UP_W_BYTES);
    let (up_s, rest) = rest.split_at(UP_S_BYTES);
    let (up_b, rest) = rest.split_at(UP_B_BYTES);

    let (gate_w, rest) = rest.split_at(GATE_W_BYTES);
    let (gate_s, rest) = rest.split_at(GATE_S_BYTES);
    let (gate_b, rest) = rest.split_at(GATE_B_BYTES);

    let (down_w, rest) = rest.split_at(DOWN_W_BYTES);
    let (down_s, down_b) = rest.split_at(DOWN_S_BYTES);

    let weights = TinyExpertWeights {
        gate_w,
        gate_s,
        gate_b,
        up_w,
        up_s,
        up_b,
        down_w,
        down_s,
        down_b,
    };
    compute_expert(x, &weights)
}

type TokenRoute = Vec<(LayerIdx, Vec<ExpertId>)>;
type LookaheadBatch = Vec<(LayerIdx, ExpertId)>;

fn define_simulation_routes() -> ([TokenRoute; 4], [LookaheadBatch; 4]) {
    let token_routes = [
        // Token 0: Layer 0 uses experts [1, 3], Layer 1 uses experts [2, 5]
        vec![
            (LayerIdx::new(0), vec![ExpertId::new(1), ExpertId::new(3)]),
            (LayerIdx::new(1), vec![ExpertId::new(2), ExpertId::new(5)]),
        ],
        // Token 1: Layer 0 uses experts [0, 7], Layer 1 uses experts [1, 6]
        vec![
            (LayerIdx::new(0), vec![ExpertId::new(0), ExpertId::new(7)]),
            (LayerIdx::new(1), vec![ExpertId::new(1), ExpertId::new(6)]),
        ],
        // Token 2: Layer 0 uses experts [2, 4], Layer 1 uses experts [0, 3]
        vec![
            (LayerIdx::new(0), vec![ExpertId::new(2), ExpertId::new(4)]),
            (LayerIdx::new(1), vec![ExpertId::new(0), ExpertId::new(3)]),
        ],
        // Token 3: Layer 0 uses experts [5, 6], Layer 1 uses experts [4, 7]
        vec![
            (LayerIdx::new(0), vec![ExpertId::new(5), ExpertId::new(6)]),
            (LayerIdx::new(1), vec![ExpertId::new(4), ExpertId::new(7)]),
        ],
    ];

    let predictions = [
        // Issued during pre-token / start for Token 0
        vec![
            (LayerIdx::new(0), ExpertId::new(1)),
            (LayerIdx::new(0), ExpertId::new(3)),
            (LayerIdx::new(1), ExpertId::new(2)),
            (LayerIdx::new(1), ExpertId::new(5)),
        ],
        // Issued during Token 0 for Token 1 (contains a deliberate misprediction: predicts 4
        // instead of 7)
        vec![
            (LayerIdx::new(0), ExpertId::new(0)),
            (LayerIdx::new(0), ExpertId::new(4)), // misprediction! actual is 7
            (LayerIdx::new(1), ExpertId::new(1)),
            (LayerIdx::new(1), ExpertId::new(6)),
        ],
        // Issued during Token 1 for Token 2
        vec![
            (LayerIdx::new(0), ExpertId::new(2)),
            (LayerIdx::new(0), ExpertId::new(4)),
            (LayerIdx::new(1), ExpertId::new(0)),
            (LayerIdx::new(1), ExpertId::new(3)),
        ],
        // Issued during Token 2 for Token 3
        vec![
            (LayerIdx::new(0), ExpertId::new(5)),
            (LayerIdx::new(0), ExpertId::new(6)),
            (LayerIdx::new(1), ExpertId::new(4)),
            (LayerIdx::new(1), ExpertId::new(7)),
        ],
    ];

    (token_routes, predictions)
}

#[test]
fn test_tiny_model_streaming_equivalence_and_thrashing() {
    let temp = generate_tiny_safetensors();
    let st = SafeTensors::open(&temp.path).expect("Failed to open safetensors");
    let store = Arc::new(ExpertStore::new(Arc::new(st)));

    // Setup streaming system with severe thrashing:
    // Only 3 slots in the pool, but 8 experts per layer and 2 layers!
    let num_slots = 3;
    let slot_pool: Arc<dyn SlotPool> = Arc::new(
        VulkanSlotPool::new_host(num_slots, TINY_BUNDLE_BYTES).expect("Failed to create slot pool"),
    );

    let residency = ResidencyManager::new(num_slots);
    let io_pool = Arc::new(IoPool::new(Arc::clone(&store), Arc::clone(&slot_pool), 4));

    let options = StreamOptions {
        slots: num_slots,
        io_threads: 4,
        prefetch_depth: 1,
        prefill_whole_layer: false,
        prefill_layers: None,
        warm_on_start: false,
        pin_predicted: false,
        history_slots: false,
        ..Default::default()
    };

    let mut coordinator =
        PrefetchCoordinator::new(residency, io_pool, Arc::clone(&slot_pool), &options);

    let (token_routes, predictions) = define_simulation_routes();

    for (t, routes) in token_routes.iter().enumerate() {
        // 1. Issue lookahead prefetch for token t (as if predicted at t-1)
        coordinator
            .issue_lookahead_prefetch(&predictions[t])
            .expect("Failed to issue lookahead prefetch");

        // Input activation vector for token t
        let mut x_resident = vec![0.0f32; HIDDEN_DIM];
        for (i, val) in x_resident.iter_mut().enumerate() {
            let arg = f32::from(u16::try_from(i + t * 17).expect("i + t*17 fits in u16"));
            *val = arg.sin() * 0.5;
        }
        let mut x_streaming = x_resident.clone();

        // 2. Forward through 2 layers
        for (layer, experts) in routes {
            let weights = [0.6f32, 0.4f32]; // MoE top-2 routing coefficients

            // --- Resident Computation ---
            let mut layer_out_resident = vec![0.0f32; HIDDEN_DIM];
            for (idx, &expert) in experts.iter().enumerate() {
                let bundle = store
                    .bundle(*layer, expert)
                    .expect("Resident bundle not found");
                let exp_out = compute_expert_bundle(&x_resident, &bundle);
                let w = weights[idx];
                for d in 0..HIDDEN_DIM {
                    layer_out_resident[d] += w * exp_out[d];
                }
            }
            for d in 0..HIDDEN_DIM {
                x_resident[d] += layer_out_resident[d];
            }

            // --- Streaming Computation ---
            let slots = coordinator
                .resolve_layer_experts(*layer, experts)
                .expect("Failed to resolve streaming slots");
            assert_eq!(slots.len(), experts.len());

            let mut layer_out_streaming = vec![0.0f32; HIDDEN_DIM];
            for (idx, &slot) in slots.iter().enumerate() {
                let exp_out = compute_expert_from_slot(&x_streaming, slot_pool.as_ref(), slot);
                let w = weights[idx];
                for d in 0..HIDDEN_DIM {
                    layer_out_streaming[d] += w * exp_out[d];
                }
            }
            for d in 0..HIDDEN_DIM {
                x_streaming[d] += layer_out_streaming[d];
            }
            coordinator.unpin_layer(*layer, experts);
        }

        // End of token step
        coordinator.end_token();

        // 3. Assert Streaming Equivalence: rel_l2 < 1e-6
        let diff = rel_l2(&x_streaming, &x_resident);
        assert!(
            diff < 1e-6,
            "Streaming equivalence violated on token {t}: rel_l2 = {diff} >= 1e-6"
        );
    }

    let metrics = coordinator.residency().metrics();

    // Verify that thrashing occurred: with slots=3 and 8 experts across 4 tokens,
    // evictions MUST have occurred!
    assert!(
        metrics.evictions > 0,
        "Expected evictions > 0 under thrashing (slots=3, experts=8), got {}",
        metrics.evictions
    );

    // Verify that synchronous repair happened on token 1 (due to the deliberate misprediction)
    assert!(
        metrics.sync_repairs > 0,
        "Expected sync_repairs > 0 for mispredicted expert, got {}",
        metrics.sync_repairs
    );

    // Verify prefetch hits occurred
    assert!(
        metrics.prefetch_hits > 0,
        "Expected prefetch_hits > 0, got {}",
        metrics.prefetch_hits
    );
}

fn compute_reference_router(x: &[f32]) -> (Vec<usize>, Vec<f32>) {
    let mut router_gate = vec![0.0f32; NUM_EXPERTS * HIDDEN_DIM];
    for (i, val) in router_gate.iter_mut().enumerate() {
        let i_u16 = match u16::try_from(i).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u16::MAX,
        };
        let arg = f32::from(i_u16) * 0.23;
        *val = arg.cos() * 0.5;
    }

    let mut logits = [0.0f32; NUM_EXPERTS];
    for (e, logit) in logits.iter_mut().enumerate() {
        let mut dot = 0.0f32;
        for (d, &xd) in x.iter().enumerate() {
            if let Some(&gw) = router_gate.get(e * HIDDEN_DIM + d) {
                dot += xd * gw;
            }
        }
        *logit = dot;
    }

    // Sigmoid scoring with top-k selection
    let mut raw_scores = [0.0f32; NUM_EXPERTS];
    for (e, score) in raw_scores.iter_mut().enumerate() {
        let logit = logits.get(e).copied().unwrap_or(0.0);
        *score = 1.0 / (1.0 + (-logit).exp());
    }

    let mut sorted_experts: Vec<usize> = (0..NUM_EXPERTS).collect();
    sorted_experts.sort_by(|&a, &b| {
        let sa = raw_scores.get(a).copied().unwrap_or(0.0);
        let sb = raw_scores.get(b).copied().unwrap_or(0.0);
        sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
    });

    let top_k = 2;
    let selected_indices: Vec<usize> = sorted_experts.iter().copied().take(top_k).collect();
    let sum_w: f32 = selected_indices
        .iter()
        .map(|&i| raw_scores.get(i).copied().unwrap_or(0.0))
        .sum();
    let norm_factor = 2.5f32 / (sum_w + 1e-20f32);
    let selected_weights: Vec<f32> = selected_indices
        .iter()
        .map(|&i| raw_scores.get(i).copied().unwrap_or(0.0) * norm_factor)
        .collect();

    (selected_indices, selected_weights)
}

/// End-to-end test for one `MoE` layer matching reference execution (L5.16 / M4).
/// Verifies router -> top-k selection -> slot-based streaming execution -> weighted combine + ungated shared expert.
#[test]
fn test_one_moe_layer_e2e_streamed_matching_reference_l5_16() {
    let temp = generate_tiny_safetensors();
    let st = SafeTensors::open(&temp.path).expect("Failed to open safetensors");
    let store = Arc::new(ExpertStore::new(Arc::new(st)));

    let num_slots = 4;
    let slot_pool: Arc<dyn SlotPool> = Arc::new(
        VulkanSlotPool::new_host(num_slots, TINY_BUNDLE_BYTES).expect("Failed to create slot pool"),
    );

    let residency = ResidencyManager::new(num_slots);
    let io_pool = Arc::new(IoPool::new(Arc::clone(&store), Arc::clone(&slot_pool), 2));

    let options = StreamOptions {
        slots: num_slots,
        io_threads: 2,
        prefetch_depth: 1,
        prefill_whole_layer: false,
        prefill_layers: None,
        warm_on_start: false,
        pin_predicted: false,
        history_slots: false,
        ..Default::default()
    };

    let mut coordinator =
        PrefetchCoordinator::new(residency, io_pool, Arc::clone(&slot_pool), &options);

    // Layer 1 is MoE
    let layer_idx = LayerIdx::new(1);
    assert_eq!(layer_idx.get(), 1);

    // Deterministic router weights and input activation
    let mut x = vec![0.0f32; HIDDEN_DIM];
    for (d, val) in x.iter_mut().enumerate() {
        let arg = f32::from(u16::try_from(d).expect("d fits in u16")) * 0.17;
        *val = arg.sin() * 0.8;
    }

    let (selected_indices, selected_weights) = compute_reference_router(&x);
    let top_k = selected_indices.len();

    let routed_experts: Vec<ExpertId> =
        selected_indices.iter().map(|&i| ExpertId::new(i)).collect();

    // Shared expert evaluation (Trap T3: ungated additive path `out += shared_expert(x)`)
    // Shared expert is resident in model weights (here expert 0 is evaluated as shared expert)
    let shared_bundle = store
        .bundle(layer_idx, ExpertId::new(0))
        .expect("Shared expert bundle not found");
    let shared_out = compute_expert_bundle(&x, &shared_bundle);

    // 1. Reference computation using direct resident ExpertBundleRef
    let mut out_resident = vec![0.0f32; HIDDEN_DIM];
    for (i, &exp_id) in routed_experts.iter().enumerate() {
        let bundle = store.bundle(layer_idx, exp_id).expect("Bundle not found");
        let exp_out = compute_expert_bundle(&x, &bundle);
        let w = selected_weights[i];
        for d in 0..HIDDEN_DIM {
            out_resident[d] += w * exp_out[d];
        }
    }
    // Accumulate ungated shared expert output (Trap T3)
    for d in 0..HIDDEN_DIM {
        out_resident[d] += shared_out[d];
    }

    // 2. Streamed computation using SlotPool and PrefetchCoordinator
    let slots = coordinator
        .resolve_layer_experts(layer_idx, &routed_experts)
        .expect("Failed to resolve streaming slots");
    assert_eq!(slots.len(), top_k);

    let mut out_streamed = vec![0.0f32; HIDDEN_DIM];
    for (i, &slot) in slots.iter().enumerate() {
        let exp_out = compute_expert_from_slot(&x, slot_pool.as_ref(), slot);
        let w = selected_weights[i];
        for d in 0..HIDDEN_DIM {
            out_streamed[d] += w * exp_out[d];
        }
    }
    coordinator.unpin_layer(layer_idx, &routed_experts);
    coordinator.end_token();

    // Accumulate ungated shared expert output (Trap T3)
    for d in 0..HIDDEN_DIM {
        out_streamed[d] += shared_out[d];
    }

    // 3. Assert End-to-End Parity: rel_l2 <= TOL_STREAMING_EQUIVALENCE
    let diff = rel_l2(&out_streamed, &out_resident);
    assert!(
        diff <= TOL_STREAMING_EQUIVALENCE,
        "L5.16 one MoE layer streamed parity mismatch: rel_l2 {diff} > {TOL_STREAMING_EQUIVALENCE}"
    );
}
