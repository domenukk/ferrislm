//! Memory planning and output of a mixture of experts whose experts are transcoded at load.

use flm_common::QuantScheme;
use flm_quant::{GgufTranscode, dequant_gguf_tensor};
use flm_safetensors::{GGUF_DEFAULT_ALIGNMENT, build_gguf_v3_bytes};

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
use super::tests::run_single_token_gpu_forward;
use super::{
    admission::{LoadBudget, TranscodePlan, plan_gguf_load},
    transcode_tests::{noise_blocks_for, unit_f32},
    *,
};

const ARCH: &str = "qwen3moe";
const HIDDEN: usize = 256;
const INTERMEDIATE: usize = 256;
const VOCAB: usize = 32;
const EXPERTS: usize = 4;
const TOP_K: usize = 2;
const HEADS: usize = 4;
const HEAD_DIM: usize = 64;
const EPS: f32 = 1e-6;
const EXPERT_TENSORS: [&str; 3] = [
    "blk.0.ffn_gate_exps.weight",
    "blk.0.ffn_up_exps.weight",
    "blk.0.ffn_down_exps.weight",
];
/// Weights of all experts.
const EXPERT_WEIGHTS: usize = 3 * EXPERTS * HIDDEN * INTERMEDIATE;
/// Largest logit error from `f32` rounding in a different order of operations.
const LOGIT_TOLERANCE: f32 = 1e-3;

fn as_u64(value: usize) -> u64 {
    u64::try_from(value).expect("fits u64")
}

fn noise(seed: u64, len: usize, amplitude: f32) -> Vec<f32> {
    let mut rng = fast_rands::RomuDuoJrRand::with_seed(seed);
    std::iter::repeat_with(|| (unit_f32(&mut rng) - 0.5) * 2.0 * amplitude)
        .take(len)
        .collect()
}

/// One layer whose attention output is zero, so the logits depend on nothing but the embedding, the
/// experts and the head.
fn moe_store(expert_type: GT) -> Result<Arc<Store>> {
    let mut tensors: Vec<(&str, Vec<usize>, GT, Vec<u8>)> = Vec::new();
    let floats =
        |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let q8_0 = |values: &[f32]| {
        let mut raw = Vec::new();
        for block in values.as_chunks::<{ flm_quant::Q8_BLOCK_ELEMS }>().0 {
            let peak = block.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
            let scale = flm_quant::f32_to_f16_bits(peak / 127.0);
            let step = flm_quant::f16_bits_to_f32(scale);
            raw.extend_from_slice(&scale.to_le_bytes());
            for value in block {
                let code = if step > 0.0 { value / step } else { 0.0 };
                let code: i8 = format!("{:.0}", code.clamp(-127.0, 127.0))
                    .parse()
                    .expect("a rounded code fits i8");
                raw.extend_from_slice(&code.to_le_bytes());
            }
        }
        raw
    };
    let ones = floats(&[1.0; HIDDEN]);
    tensors.push((
        "token_embd.weight",
        vec![HIDDEN, VOCAB],
        GT::Q8_0,
        q8_0(&noise(1, HIDDEN * VOCAB, 1.0)),
    ));
    tensors.push((
        "output.weight",
        vec![HIDDEN, VOCAB],
        GT::Q8_0,
        q8_0(&noise(2, HIDDEN * VOCAB, 0.1)),
    ));
    for name in [
        "output_norm.weight",
        "blk.0.attn_norm.weight",
        "blk.0.ffn_norm.weight",
    ] {
        tensors.push((name, vec![HIDDEN], GT::F32, ones.clone()));
    }
    for name in [
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
    ] {
        tensors.push((
            name,
            vec![HIDDEN, HIDDEN],
            GT::Q8_0,
            q8_0(&vec![0.0; HIDDEN * HIDDEN]),
        ));
    }
    tensors.push((
        "blk.0.ffn_gate_inp.weight",
        vec![HIDDEN, EXPERTS],
        GT::F32,
        floats(&noise(3, HIDDEN * EXPERTS, 0.2)),
    ));
    for name in EXPERT_TENSORS {
        tensors.push((
            name,
            vec![HIDDEN, INTERMEDIATE, EXPERTS],
            expert_type,
            noise_blocks_for(
                expert_type,
                as_u64(name.len()),
                HIDDEN * INTERMEDIATE * EXPERTS,
            ),
        ));
    }
    let meta = [
        ("block_count", 1),
        ("embedding_length", HIDDEN),
        ("context_length", 128),
        ("vocab_size", VOCAB),
        ("feed_forward_length", INTERMEDIATE),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", HEADS),
        ("attention.key_length", HEAD_DIM),
        ("attention.value_length", HEAD_DIM),
        ("expert_count", EXPERTS),
        ("expert_used_count", TOP_K),
        ("expert_feed_forward_length", INTERMEDIATE),
    ]
    .map(|(key, value)| {
        let value = u32::try_from(value).expect("fits u32");
        (format!("{ARCH}.{key}"), MV::U32(value))
    });
    let mut metadata = vec![(META_ARCH, MV::String(ARCH.to_owned()))];
    metadata.extend(
        meta.iter()
            .map(|(key, value)| (key.as_str(), value.clone())),
    );
    let dims: Vec<Vec<u64>> = tensors
        .iter()
        .map(|(_, dims, ..)| dims.iter().copied().map(as_u64).collect())
        .collect();
    let descs: Vec<_> = tensors
        .iter()
        .zip(&dims)
        .map(|((name, _, ggml_type, raw), dims)| {
            (*name, dims.as_slice(), *ggml_type, raw.as_slice())
        })
        .collect();
    let raw = build_gguf_v3_bytes(&metadata, &descs, GGUF_DEFAULT_ALIGNMENT)?;
    Ok(Arc::new(Store::from_vec(raw)?))
}

fn dequantized(store: &Store, name: &str) -> Result<Vec<f32>> {
    let desc = req_desc(store, name)?;
    let len = desc.dimensions.iter().product::<u64>();
    let mut values = vec![0.0; usize::try_from(len).map_err(terr)?];
    dequant_gguf_tensor(desc.ggml_type, store.tensor_bytes(name)?, &mut values)?;
    Ok(values)
}

fn product(weights: &[f32], x: &[f32]) -> Vec<f32> {
    weights
        .chunks_exact(x.len())
        .map(|row| row.iter().zip(x).map(|(w, v)| w * v).sum())
        .collect()
}

fn rms_norm(x: &[f32]) -> Vec<f32> {
    let width = f32::from(u16::try_from(x.len()).expect("small width"));
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / width + EPS).sqrt();
    x.iter().map(|v| v / rms).collect()
}

/// Input of the head in plain `f32`, from the weights that `store` decodes to.
///
/// `with_experts = false` leaves the experts out, to show how much of the result they are.
fn f32_head_input(store: &Store, token: usize, with_experts: bool) -> Result<Vec<f32>> {
    let embedding = dequantized(store, "token_embd.weight")?;
    let mut hidden = embedding[token * HIDDEN..(token + 1) * HIDDEN].to_vec();
    if with_experts {
        let x = rms_norm(&hidden);
        let scores = product(&dequantized(store, "blk.0.ffn_gate_inp.weight")?, &x);
        let mut ranked: Vec<usize> = (0..EXPERTS).collect();
        ranked.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        let chosen = &ranked[..TOP_K];
        // Softmax over all experts, renormalized over the chosen ones, is softmax over those.
        let total: f32 = chosen.iter().map(|&e| scores[e].exp()).sum();
        let [gate, up, down] = EXPERT_TENSORS.map(|name| dequantized(store, name));
        let (gate, up, down) = (gate?, up?, down?);
        let len = HIDDEN * INTERMEDIATE;
        for &expert in chosen {
            let span = expert * len..(expert + 1) * len;
            let activated: Vec<f32> = product(&gate[span.clone()], &x)
                .iter()
                .zip(product(&up[span.clone()], &x))
                .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            let weight = scores[expert].exp() / total;
            for (h, out) in hidden.iter_mut().zip(product(&down[span], &activated)) {
                *h += weight * out;
            }
        }
    }
    Ok(rms_norm(&hidden))
}

fn max_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn transcoded_experts_give_the_f32_logits_on_cpu_and_vulkan() -> Result<()> {
    const TOKEN: usize = 7;
    let token = u32::try_from(TOKEN).map_err(terr)?;
    for expert_type in [GT::Iq3Xxs, GT::Iq2S] {
        let store = moe_store(expert_type)?;
        let head = dequantized(&store, "output.weight")?;
        let head_input = f32_head_input(&store, TOKEN, true)?;
        let expected = product(&head, &head_input);
        let without = product(&head, &f32_head_input(&store, TOKEN, false)?);
        assert!(
            max_difference(&expected, &without) > 100.0 * LOGIT_TOLERANCE,
            "{expert_type:?}: the experts barely change the logits, so this test proves nothing"
        );

        let cpu: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
        let model = load_model_from_gguf_store(cpu, &store, None, None)?;
        let mut logits = vec![0.0; VOCAB];
        model.forward(&[token], &mut model.create_state(), &mut logits)?;
        // The Q8_0 head rounds its input to 8 bits on the CPU. Going through the same head keeps that
        // out of the comparison.
        let mut expected_cpu = vec![0.0; VOCAB];
        model.lm_head.forward(&head_input, &mut expected_cpu);
        let error = max_difference(&logits, &expected_cpu);
        assert!(
            error < LOGIT_TOLERANCE,
            "{expert_type:?}: CPU logits off by {error}"
        );

        #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
        match gpu_compute::vulkan::Context::new() {
            Ok(context) => {
                let vulkan: Arc<dyn ComputeDevice> = Arc::new(context);
                let model = load_model_from_gguf_store(vulkan, &store, None, None)?;
                let logits = run_single_token_gpu_forward(&model, token)?;
                let error = max_difference(&logits, &expected);
                assert!(
                    error < LOGIT_TOLERANCE,
                    "{expert_type:?}: Vulkan logits off by {error}"
                );
            }
            Err(err) => tracing::warn!(error = %err, "skipping: no Vulkan device"),
        }
    }
    Ok(())
}

#[test]
fn plan_charges_expanded_experts_to_slots_and_heap() -> Result<()> {
    const ROOMY: u64 = 64 << 30;
    let store = moe_store(GT::Iq3Xxs)?;
    let (_, spec) = resolve_spec(&store, None)?;
    // One expert slot holds three projections of 8-bit codes with a scale and bias per 32 weights.
    assert_eq!(spec.quant, QuantScheme::Affine8Bit { group_size: 32 });
    let slot_bytes = 3 * (HIDDEN * INTERMEDIATE + (HIDDEN * INTERMEDIATE).div_euclid(32) * 4);
    assert_eq!(spec.expert_bundle_bytes(), slot_bytes);

    let transcodes = TranscodePlan::for_store(&store, ActiveLayerMask::All)?;
    let expert_heap = GgufTranscode::Affine8 { group: 32 }.resident_bytes(EXPERT_WEIGHTS)?;
    let file_bytes = EXPERT_TENSORS
        .iter()
        .map(|name| Ok(req_desc(&store, name)?.byte_len))
        .sum::<Result<usize>>()?;
    assert!(expert_heap > 3 * file_bytes, "IQ3_XXS must expand a lot");

    let resident = |shares_host_memory, plan: &TranscodePlan| {
        let budget = LoadBudget {
            available_bytes: ROOMY,
            shares_host_memory,
        };
        plan_gguf_load(budget, &spec, ActiveLayerMask::All, plan).resident_weight_bytes
    };
    let not_transcoded = TranscodePlan::default();
    assert_eq!(
        resident(true, &transcodes) - resident(true, &not_transcoded),
        as_u64(expert_heap),
        "shared memory holds the expanded experts next to the slots"
    );
    let expected_discrete_f32_extra = (as_u64(slot_bytes) * as_u64(EXPERTS))
        .saturating_mul(4)
        .div_ceil(32 + 4);
    assert_eq!(
        resident(false, &transcodes) - resident(false, &not_transcoded),
        expected_discrete_f32_extra,
        "a discrete device holds only the slots plus F32 scale/bias overhead over BF16 row_bytes"
    );
    Ok(())
}

/// Smallest shared memory, in bytes, that admits the load.
fn smallest_admitted(spec: &ModelSpec, transcodes: &TranscodePlan) -> u64 {
    let admits = |available_bytes| {
        let budget = LoadBudget {
            available_bytes,
            shares_host_memory: true,
        };
        !matches!(
            plan_gguf_load(budget, spec, ActiveLayerMask::All, transcodes).status,
            flm_common::memory_budget::FitStatus::DoesNotFit { .. }
        )
    };
    let (mut refused, mut admitted) = (0_u64, 64 << 30);
    assert!(admits(admitted));
    while admitted - refused > 1 {
        let middle = u64::midpoint(refused, admitted);
        if admits(middle) {
            admitted = middle;
        } else {
            refused = middle;
        }
    }
    admitted
}

#[test]
fn admission_limit_rises_by_the_expansion() -> Result<()> {
    let store = moe_store(GT::Iq3Xxs)?;
    let (_, spec) = resolve_spec(&store, None)?;
    let transcodes = TranscodePlan::for_store(&store, ActiveLayerMask::All)?;
    let expert_heap = GgufTranscode::Affine8 { group: 32 }.resident_bytes(EXPERT_WEIGHTS)?;
    let limit = smallest_admitted(&spec, &transcodes);
    let limit_without = smallest_admitted(&spec, &TranscodePlan::default());
    assert!(
        limit >= limit_without + as_u64(expert_heap),
        "limit {limit} ignores part of the {expert_heap} expanded bytes (without: {limit_without})"
    );
    Ok(())
}
