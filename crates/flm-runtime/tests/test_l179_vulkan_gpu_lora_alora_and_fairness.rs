// verification-level: V5
//! Physical Vulkan GPU (`AMD Radeon Pro W6400`) parity, `ModelLoraCache` `Weak` ABA & zero-alloc
//! `model_for_decode_step`, and empty `lora: []` batch fairness tests for `L179.A`.

#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use flm_agent::ExecutionPath;
use flm_runtime::{
    AdapterHotSwapManager, GenerateRequest, LoraActivation, PrefixCacheOptions, PrefixLookup,
    PrefixReuse, RequestLoraAdapter, Runtime, RuntimeOptions, Scheduling, SessionId, TokenEvent,
    backend::resolve_engine_execution_path,
    lora::AdapterSubsetScope,
    worker::{decode_batch_size_snapshot, reset_decode_batch_size_histogram},
};
use flm_testkit::CountingAllocator;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

static SERIAL_LOCK: Mutex<()> = Mutex::new(());

const TINY_HIDDEN: usize = 64;
const TINY_INTERMEDIATE: usize = 128;
const TINY_VOCAB: usize = 256;
const F32_BYTES: usize = 4;

struct RawTensor<'a> {
    name: &'a str,
    shape: [usize; 2],
    values: &'a [f32],
}

fn write_safetensors(path: &Path, rank: usize, alpha: f32, tensors: &[RawTensor<'_>]) {
    let mut entries = Vec::with_capacity(tensors.len() + 1);
    entries.push(format!(
        "\"__metadata__\":{{\"r\":\"{rank}\",\"lora_alpha\":\"{alpha}\"}}"
    ));
    let mut offset = 0_usize;
    let mut payload = Vec::new();
    for t in tensors {
        let len = t.values.len() * F32_BYTES;
        let end = offset + len;
        entries.push(format!(
            "\"{}\":{{\"dtype\":\"F32\",\"shape\":[{},{}],\"data_offsets\":[{offset},{end}]}}",
            t.name, t.shape[0], t.shape[1]
        ));
        offset = end;
        for &v in t.values {
            payload.extend_from_slice(&v.to_le_bytes());
        }
    }
    let hdr = format!("{{{}}}", entries.join(","));
    let hdr_b = hdr.as_bytes();
    let mut out = Vec::with_capacity(8 + hdr_b.len() + payload.len());
    out.extend_from_slice(&(hdr_b.len() as u64).to_le_bytes());
    out.extend_from_slice(hdr_b);
    out.extend_from_slice(&payload);
    std::fs::write(path, out).expect("write adapter safetensors");
}

fn write_tiny_adapter(
    path: &Path,
    rank: usize,
    alpha: f32,
    layer_gain: f32,
    primary_pair: (usize, usize),
    runner_up_pair: (usize, usize),
) {
    let make_a = |in_dim: usize, salt: usize| -> Vec<f32> {
        (0..(rank * in_dim))
            .map(|i| {
                let sign = if (i + salt).is_multiple_of(2) {
                    1.0_f32
                } else {
                    -1.0_f32
                };
                sign * (0.25_f32 + 0.04_f32 * f32::from(u8::try_from(i % 5).expect("mod 5")))
            })
            .collect()
    };
    let make_b = |out_dim: usize, salt: usize| -> Vec<f32> {
        (0..(out_dim * rank))
            .map(|i| {
                if (i * 3 + salt).is_multiple_of(2) {
                    layer_gain
                } else {
                    -layer_gain
                }
            })
            .collect()
    };

    let q_a = make_a(TINY_HIDDEN, 1);
    let q_b = make_b(TINY_HIDDEN, 2);
    let k_a = make_a(TINY_HIDDEN, 3);
    let k_b = make_b(TINY_HIDDEN, 4);
    let v_a = make_a(TINY_HIDDEN, 5);
    let v_b = make_b(TINY_HIDDEN, 6);
    let o_a = make_a(TINY_HIDDEN, 7);
    let o_b = make_b(TINY_HIDDEN, 8);
    let d_a = make_a(TINY_INTERMEDIATE, 9);
    let d_b = make_b(TINY_HIDDEN, 10);
    let mut h_a = vec![0.0_f32; rank * TINY_HIDDEN];
    for c in 0..TINY_HIDDEN {
        let base_mag = 0.4_f32 + 0.01_f32 * f32::from(u8::try_from(c).expect("c < 64"));
        h_a[c] = base_mag;
        if rank > 1 {
            h_a[TINY_HIDDEN + c] = if c.is_multiple_of(2) {
                base_mag
            } else {
                -base_mag
            };
        }
    }
    let mut h_b = vec![0.0_f32; TINY_VOCAB * rank];
    h_b[primary_pair.0 * rank] = 60.0;
    h_b[primary_pair.1 * rank] = -60.0;
    h_b[runner_up_pair.0 * rank] = 35.0;
    h_b[runner_up_pair.1 * rank] = -35.0;
    if rank > 1 {
        h_b[primary_pair.0 * rank + 1] = 45.0;
        h_b[primary_pair.1 * rank + 1] = -45.0;
        h_b[runner_up_pair.0 * rank + 1] = 25.0;
        h_b[runner_up_pair.1 * rank + 1] = -25.0;
    }

    write_safetensors(
        path,
        rank,
        alpha,
        &[
            RawTensor {
                name: "model.layers.0.self_attn.q_proj.lora_A.weight",
                shape: [rank, TINY_HIDDEN],
                values: &q_a,
            },
            RawTensor {
                name: "model.layers.0.self_attn.q_proj.lora_B.weight",
                shape: [TINY_HIDDEN, rank],
                values: &q_b,
            },
            RawTensor {
                name: "model.layers.0.self_attn.k_proj.lora_A.weight",
                shape: [rank, TINY_HIDDEN],
                values: &k_a,
            },
            RawTensor {
                name: "model.layers.0.self_attn.k_proj.lora_B.weight",
                shape: [TINY_HIDDEN, rank],
                values: &k_b,
            },
            RawTensor {
                name: "model.layers.0.self_attn.v_proj.lora_A.weight",
                shape: [rank, TINY_HIDDEN],
                values: &v_a,
            },
            RawTensor {
                name: "model.layers.0.self_attn.v_proj.lora_B.weight",
                shape: [TINY_HIDDEN, rank],
                values: &v_b,
            },
            RawTensor {
                name: "model.layers.0.self_attn.o_proj.lora_A.weight",
                shape: [rank, TINY_HIDDEN],
                values: &o_a,
            },
            RawTensor {
                name: "model.layers.0.self_attn.o_proj.lora_B.weight",
                shape: [TINY_HIDDEN, rank],
                values: &o_b,
            },
            RawTensor {
                name: "model.layers.0.mlp.down_proj.lora_A.weight",
                shape: [rank, TINY_INTERMEDIATE],
                values: &d_a,
            },
            RawTensor {
                name: "model.layers.0.mlp.down_proj.lora_B.weight",
                shape: [TINY_HIDDEN, rank],
                values: &d_b,
            },
            RawTensor {
                name: "lm_head.lora_A.weight",
                shape: [rank, TINY_HIDDEN],
                values: &h_a,
            },
            RawTensor {
                name: "lm_head.lora_B.weight",
                shape: [TINY_VOCAB, rank],
                values: &h_b,
            },
        ],
    );
}

fn tiny_model_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("models")
        .join("flm-tiny")
}

fn preferred_vulkan_test_device() -> flm_engine::device::DevicePreference {
    let vk_dev = flm_engine::device::select_compute_device(
        flm_engine::device::DevicePreference::Vulkan,
    )
    .expect(
        "Vulkan ICD (hardware, SwiftShader, or Mesa Lavapipe) required for L179 GPU LoRA tests",
    );
    if flm_engine::device::is_software_rasterizer(vk_dev.as_ref()) {
        flm_engine::device::DevicePreference::Vulkan
    } else {
        flm_engine::device::DevicePreference::Auto
    }
}

fn build_runtime(
    pref: flm_engine::device::DevicePreference,
    spill_dir: PathBuf,
    scheduling: Scheduling,
) -> Arc<Runtime> {
    let dev = flm_engine::device::select_compute_device(pref).expect("select device");
    let engine = Arc::new(flm_engine::Engine::load(dev, tiny_model_dir()).expect("load flm-tiny"));
    if matches!(
        pref,
        flm_engine::device::DevicePreference::Auto | flm_engine::device::DevicePreference::Vulkan
    ) {
        assert!(!engine.force_cpu);
        assert_eq!(
            resolve_engine_execution_path(&engine),
            ExecutionPath::GpuVulkan,
            "{pref:?} device must resolve to GpuVulkan"
        );
    }
    let opts = RuntimeOptions {
        scheduling,
        max_sessions: Some(8),
        max_active_prefill_slots: 4,
        prefix_cache: PrefixCacheOptions {
            reuse: PrefixReuse::Enabled,
            lookup: PrefixLookup::ExactAndInferred,
            max_anchors_per_session: 4,
            min_reused_tokens: flm_agent::TokenCount::new(1),
            ..PrefixCacheOptions::default()
        },
        state_tiering: flm_runtime::StateTieringConfig {
            spill_dir: Some(spill_dir),
            ..flm_runtime::StateTieringConfig::default()
        },
        ..RuntimeOptions::default()
    };
    Arc::new(Runtime::new(engine, opts).expect("start runtime"))
}

fn collect_turn(
    rt: &Runtime,
    prompt_tokens: Vec<u32>,
    session_id: Option<&str>,
    lora_adapters: Option<Vec<RequestLoraAdapter>>,
    repetition_penalty: Option<f32>,
    max_tokens: usize,
) -> Vec<u32> {
    let mut handle = rt
        .submit(GenerateRequest {
            prompt_tokens: Some(prompt_tokens),
            session_id: session_id.map(SessionId::new),
            lora_adapters,
            temperature: 0.0,
            greedy: true,
            repetition_penalty,
            seed: Some(19),
            max_tokens: Some(max_tokens),
            stop_tokens: rt.engine().tokenizer.eos_token_ids().to_vec(),
            ..GenerateRequest::default()
        })
        .expect("submit turn");
    let mut out = Vec::new();
    while let Some(ev) = handle.blocking_recv() {
        match ev {
            TokenEvent::Delta { token, .. } => out.push(token.get()),
            TokenEvent::Done { .. } => break,
            TokenEvent::Failed(err) => panic!("turn failed: {err}"),
            _ => {}
        }
    }
    out
}

#[test]
fn test_vulkan_gpu_runtime_lora_lm_head_rep_penalty_and_mid_decode_alora_parity() {
    let _lock = SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = tempfile::tempdir().expect("tempdir");
    let adapter_path = dir.path().join("gpu_lora.safetensors");
    write_tiny_adapter(&adapter_path, 4, 8.0, 0.35, (65, 66), (77, 78));

    let gpu_rt = build_runtime(
        preferred_vulkan_test_device(),
        dir.path().join("gpu_spill"),
        Scheduling::Exclusive,
    );
    let cpu_rt = build_runtime(
        flm_engine::device::DevicePreference::Cpu,
        dir.path().join("cpu_spill"),
        Scheduling::Exclusive,
    );

    for rt in [&gpu_rt, &cpu_rt] {
        rt.lora_manager()
            .load_adapter("gpu_lora".to_owned(), adapter_path.clone(), vec![0])
            .expect("load gpu_lora");
    }

    let prompt = vec![72_u32, 101, 108, 108, 111, 32, 87, 111, 114, 108, 100];
    let req_lora = Some(vec![RequestLoraAdapter::by_name("gpu_lora", 1.0)]);

    // 1. Multi-step greedy + inline GPU repetition_penalty=4.0 with layer + lm_head LoRA:
    //    Step 0 picks primary boosted token (65 or 66); steady-state steps run 100% on GPU
    //    (`DeviceLoraWeights` -> inline `repetition_penalty` -> `FAST_GPU_ARGMAX`), penalizing the
    //    just-emitted token so step 1 transitions to the runner-up boosted token, matching CPU!
    let gpu_unpenalized = collect_turn(&gpu_rt, prompt.clone(), None, req_lora.clone(), None, 4);
    let cpu_unpenalized = collect_turn(&cpu_rt, prompt.clone(), None, req_lora.clone(), None, 4);
    assert_eq!(gpu_unpenalized, cpu_unpenalized);

    let gpu_penalized = collect_turn(
        &gpu_rt,
        prompt.clone(),
        None,
        req_lora.clone(),
        Some(4.0),
        4,
    );
    let cpu_penalized = collect_turn(&cpu_rt, prompt.clone(), None, req_lora, Some(4.0), 4);
    assert_eq!(
        gpu_penalized, cpu_penalized,
        "GPU inline lm_head DeviceLoraWeights + repetition_penalty + FAST_GPU_ARGMAX must match CPU"
    );
    assert_ne!(
        gpu_penalized, gpu_unpenalized,
        "repetition_penalty=4.0 must alter generated LoRA token trajectory"
    );

    // 2. Mid-decode conditional aLoRA activation on physical Vulkan GPU vs CPU:
    //    Discover base model's first generated token `first_base_tok` on `prompt`, then configure
    //    `AfterInvocation { invocation_tokens: [last_prompt_tok, first_base_tok] }` so step 0 runs
    //    base weights (producing `first_base_tok`) and step 1 crosses the invocation boundary live
    //    inside `model_for_decode_step`, rebinding `session.gpu_state` to the LoRA overlay!
    let base_tokens = collect_turn(&gpu_rt, prompt.clone(), None, Some(vec![]), None, 4);
    let first_base_tok = base_tokens[0];
    let last_prompt_tok = *prompt.last().expect("non-empty prompt");
    let inv_seq = vec![last_prompt_tok, first_base_tok];

    for rt in [&gpu_rt, &cpu_rt] {
        rt.lora_manager()
            .load_adapter_with_activation(
                "mid_decode_alora".to_owned(),
                adapter_path.clone(),
                vec![0],
                LoraActivation::AfterInvocation {
                    invocation_tokens: inv_seq.clone(),
                },
            )
            .expect("load mid_decode_alora");
    }

    let alora_req = Some(vec![RequestLoraAdapter::by_name("mid_decode_alora", 1.0)]);
    let gpu_mid = collect_turn(&gpu_rt, prompt.clone(), None, alora_req.clone(), None, 4);
    let cpu_mid = collect_turn(&cpu_rt, prompt, None, alora_req, None, 4);
    assert_eq!(
        gpu_mid[0], first_base_tok,
        "step 0 precedes invocation completion and must emit base token"
    );
    assert_eq!(
        gpu_mid, cpu_mid,
        "mid-decode conditional aLoRA transition on Vulkan GPU must match CPU token-for-token"
    );
    assert_ne!(
        gpu_mid[1..],
        base_tokens[1..],
        "post-invocation decode steps must apply the newly activated aLoRA overlay on Vulkan GPU"
    );
}

#[test]
fn test_model_lora_cache_weak_aba_guard_and_zero_alloc_model_for_decode_step() {
    let _lock = SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = tempfile::tempdir().expect("tempdir");
    let adapter_path = dir.path().join("cache_guard.safetensors");
    write_tiny_adapter(&adapter_path, 4, 8.0, 0.3, (65, 66), (77, 78));

    let mgr = AdapterHotSwapManager::new();
    mgr.load_adapter("steady".to_owned(), adapter_path.clone(), vec![0])
        .expect("load steady");
    mgr.load_adapter_with_activation(
        "cond_alora".to_owned(),
        adapter_path,
        vec![0],
        LoraActivation::AfterInvocation {
            invocation_tokens: vec![20, 30],
        },
    )
    .expect("load cond_alora");

    let cpu_dev =
        flm_engine::device::select_compute_device(flm_engine::device::DevicePreference::Cpu)
            .expect("cpu dev");
    let base_1 = flm_model::Model::from_dir_base(Arc::clone(&cpu_dev), tiny_model_dir())
        .expect("load base_1");
    let base_1_weights_weak = Arc::downgrade(&base_1.cached_graph_weights);

    let steady_binding = mgr
        .bind_for_request(&base_1, Some(&[RequestLoraAdapter::by_name("steady", 1.0)]))
        .expect("bind steady");
    assert_eq!(mgr.cached_bound_model_count(), 1);
    assert_ne!(
        steady_binding.subset_identity(None, AdapterSubsetScope::AllActive),
        flm_runtime::AdapterIdentity::none()
    );
    assert_eq!(
        steady_binding.subset_identity(None, AdapterSubsetScope::LayerProjectionsOnly),
        steady_binding.subset_identity(None, AdapterSubsetScope::AllActive)
    );

    let cond_binding = mgr
        .bind_for_request(
            &base_1,
            Some(&[RequestLoraAdapter::by_name("cond_alora", 1.0)]),
        )
        .expect("bind cond_alora");
    // Prime conditional cache entry once before zero-alloc measurement:
    let primed = cond_binding
        .model_for_decode_step(&base_1, &[10, 20], 30)
        .expect("prime conditional bound model");
    assert!(primed.has_active_lora());
    drop(primed);

    // Measure steady-state `model_for_decode_step` across 32 unconditional + 32 conditional steps:
    let history_pre = [10_u32, 15, 20];
    let history_post = [10_u32, 20, 30, 40];
    CountingAllocator::reset_and_enable_tracking();
    for step in 0..32_u32 {
        let m_steady = steady_binding
            .model_for_decode_step(&base_1, &history_pre, step)
            .expect("steady decode step");
        std::hint::black_box(&*m_steady);

        let m_pre = cond_binding
            .model_for_decode_step(&base_1, &history_pre, 99)
            .expect("pre-invocation decode step");
        assert!(!m_pre.has_active_lora());

        let m_cross = cond_binding
            .model_for_decode_step(&base_1, &history_pre, 30)
            .expect("boundary-crossing decode step");
        assert!(m_cross.has_active_lora());

        let m_post = cond_binding
            .model_for_decode_step(&base_1, &history_post, step)
            .expect("post-invocation decode step");
        assert!(m_post.has_active_lora());
    }
    let allocs = CountingAllocator::disable_and_take_allocs();
    assert_eq!(
        allocs, 0,
        "model_for_decode_step must perform strictly 0 heap allocations in steady state, got {allocs}"
    );

    // Drop `steady_binding` (`unconditional_model`) and `base_1`: `Weak` guard in `ModelLoraCache`
    // and `Model::lora_base_graph_weights` must NOT keep `base_1.cached_graph_weights` alive, and
    // `cached_bound_model_count()` must immediately prune dead entries to 0!
    drop(steady_binding);
    drop(cond_binding);
    drop(base_1);
    assert!(
        base_1_weights_weak.upgrade().is_none(),
        "dropping base Model must immediately release its cached_graph_weights Arc (zero VRAM leak)"
    );
    assert_eq!(
        mgr.cached_bound_model_count(),
        0,
        "ModelLoraCache Weak guard must prune entries whose parent base Model was dropped"
    );

    // Binding a newly loaded `base_2` builds a fresh entry linked strictly to `base_2`:
    let base_2 = flm_model::Model::from_dir_base(cpu_dev, tiny_model_dir()).expect("load base_2");
    let rebound = mgr
        .bind_for_request(&base_2, Some(&[RequestLoraAdapter::by_name("steady", 1.0)]))
        .expect("bind base_2");
    let m2 = rebound
        .model_for_decode_step(&base_2, &[1, 2], 3)
        .expect("resolve base_2 bound");
    assert!(
        m2.lora_base_graph_weights
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
            .is_some_and(|arc| Arc::ptr_eq(&arc, &base_2.cached_graph_weights))
    );
}

#[test]
fn test_empty_lora_coalesced_batch_and_head_of_line_lora_round_robin_fairness() {
    let _lock = SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = tempfile::tempdir().expect("tempdir");
    let adapter_path = dir.path().join("fairness.safetensors");
    write_tiny_adapter(&adapter_path, 4, 8.0, 0.35, (65, 66), (77, 78));

    let rt = build_runtime(
        preferred_vulkan_test_device(),
        dir.path().join("fairness_spill"),
        Scheduling::RoundRobin { quantum_tokens: 2 },
    );
    rt.lora_manager()
        .load_adapter("fair_lora".to_owned(), adapter_path, vec![0])
        .expect("load fair_lora");
    assert!(rt.lora_manager().active_count() > 0);

    // 1. Two concurrent `lora: []` requests MUST coalesce into `batch_size > 1` even when a global
    //    adapter is loaded in `lora_manager`:
    reset_decode_batch_size_histogram();
    let p_a = vec![70_u32, 71, 72, 73, 74, 75];
    let p_b = vec![80_u32, 81, 82, 83, 84, 85];
    let stop_ids = rt.engine().tokenizer.eos_token_ids().to_vec();
    let mut h_empty_1 = rt
        .submit(GenerateRequest {
            prompt_tokens: Some(p_a.clone()),
            lora_adapters: Some(vec![]),
            greedy: true,
            max_tokens: Some(6),
            stop_tokens: stop_ids.clone(),
            ..GenerateRequest::default()
        })
        .expect("submit empty 1");
    let mut h_empty_2 = rt
        .submit(GenerateRequest {
            prompt_tokens: Some(p_b.clone()),
            lora_adapters: Some(vec![]),
            greedy: true,
            max_tokens: Some(6),
            stop_tokens: stop_ids.clone(),
            ..GenerateRequest::default()
        })
        .expect("submit empty 2");
    while let Some(ev) = h_empty_1.blocking_recv() {
        if matches!(ev, TokenEvent::Done { .. }) {
            break;
        }
    }
    while let Some(ev) = h_empty_2.blocking_recv() {
        if matches!(ev, TokenEvent::Done { .. }) {
            break;
        }
    }
    assert!(
        decode_batch_size_snapshot().batches_greater_than_one() > 0,
        "concurrent empty `lora: []` requests must coalesce into multi-session decode batches"
    );

    // 2. Head-of-line LoRA request queued ahead of `lora: []` requests MUST receive its round-robin
    //    quantum fairly without being starved behind coalesced `lora: []` waves:
    let expected_base = collect_turn(&rt, p_b.clone(), None, Some(vec![]), None, 6);
    assert!(
        expected_base.len() >= 4,
        "trailing base prompt must decode at least 2 round-robin quanta (got {})",
        expected_base.len()
    );
    let mut h_lora = rt
        .submit(GenerateRequest {
            prompt_tokens: Some(p_a),
            lora_adapters: Some(vec![RequestLoraAdapter::by_name("fair_lora", 1.0)]),
            greedy: true,
            max_tokens: Some(6),
            stop_tokens: stop_ids.clone(),
            ..GenerateRequest::default()
        })
        .expect("submit head lora");
    let mut h_base_1 = rt
        .submit(GenerateRequest {
            prompt_tokens: Some(p_b),
            lora_adapters: Some(vec![]),
            greedy: true,
            max_tokens: Some(6),
            stop_tokens: stop_ids,
            ..GenerateRequest::default()
        })
        .expect("submit trailing base");

    let mut lora_deltas = 0_usize;
    while let Some(ev) = h_lora.blocking_recv() {
        match ev {
            TokenEvent::Delta { .. } => lora_deltas += 1,
            TokenEvent::Done { .. } => break,
            TokenEvent::Failed(err) => panic!("head LoRA turn failed: {err}"),
            _ => {}
        }
    }
    let mut base_tokens = Vec::new();
    while let Some(ev) = h_base_1.blocking_recv() {
        match ev {
            TokenEvent::Delta { token, .. } => base_tokens.push(token.get()),
            TokenEvent::Done { .. } => break,
            TokenEvent::Failed(err) => panic!("trailing base turn failed: {err}"),
            _ => {}
        }
    }
    assert_eq!(lora_deltas, 6);
    assert_eq!(base_tokens, expected_base);
}
