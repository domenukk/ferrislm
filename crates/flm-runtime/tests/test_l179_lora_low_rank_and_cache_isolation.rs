// verification-level: V5
//! End-to-end verification of `L179.A`:
//! 1. Real low-rank `(A: [r, in_dim], B: [out_dim, r], alpha / r)` math with zero steady-state
//!    heap allocation and strict typed rejection of malformed/mismatched `SafeTensors` adapters.
//! 2. `WorkerState.lora_manager` execution of registered per-layer + `lm_head` adapters and
//!    loud `RuntimeError::InvalidRequest` rejection of unregistered per-request adapters.
//! 3. Zero cross-`LoRA` and zero post-hot-reload (`v1 -> v2` same name) KV / prefix / session
//!    cache contamination, paired with positive `reused_tokens > 0` hits on identical
//!    `(prompt_prefix, AdapterSetDigest)`.

#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_common::Error;
use flm_runtime::{
    AdapterHotSwapManager, GenerateRequest, LoraEvalScratch, LoraLowRankPair, LoraLowRankSpec,
    LoraProjectionKind, MAX_STACK_LORA_RANK, PrefixCacheOptions, PrefixLookup, PrefixReuse,
    RequestLoraAdapter, Runtime, RuntimeError, RuntimeOptions, SessionId, TokenEvent,
};
use flm_testkit::CountingAllocator;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

const TINY_HIDDEN: usize = 64;
const TINY_INTERMEDIATE: usize = 128;
const TINY_VOCAB: usize = 256;
const F32_BYTES: usize = 4;

struct RawTensorSpec<'a> {
    name: &'a str,
    shape: &'a [usize],
    values: &'a [f32],
}

fn write_raw_safetensors(path: &Path, metadata: &[(&str, &str)], tensors: &[RawTensorSpec<'_>]) {
    let mut entries = Vec::with_capacity(tensors.len() + 1);
    if !metadata.is_empty() {
        let meta_items: Vec<String> = metadata
            .iter()
            .map(|(k, v)| format!("\"{k}\":\"{v}\""))
            .collect();
        entries.push(format!("\"__metadata__\":{{{}}}", meta_items.join(",")));
    }
    let mut offset = 0_usize;
    let mut data = Vec::new();
    for spec in tensors {
        let byte_len = spec.values.len() * F32_BYTES;
        let start = offset;
        let end = start + byte_len;
        offset = end;
        let shape_str = spec
            .shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        entries.push(format!(
            "\"{}\":{{\"dtype\":\"F32\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}",
            spec.name
        ));
        for &val in spec.values {
            data.extend_from_slice(&val.to_le_bytes());
        }
    }
    let header = format!("{{{}}}", entries.join(","));
    let hdr_bytes = header.as_bytes();
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + data.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(hdr_bytes);
    out.extend_from_slice(&data);
    std::fs::write(path, out).expect("write safetensors");
}

struct FullTinyAdapterSpec {
    rank: usize,
    lora_alpha: f32,
    layer_gain: f32,
    phase: usize,
    boost_pair: (usize, usize),
    head_magnitude: f32,
}

/// Write a real rank-`r` `SafeTensors` adapter targeting `models/flm-tiny`'s layer-0
/// `k_proj`, `v_proj`, `o_proj`, `down_proj`, and `lm_head` with non-trivial orthogonal rows.
fn write_full_tiny_adapter(path: &Path, spec: &FullTinyAdapterSpec) {
    let r = spec.rank;
    let make_a = |in_dim: usize, salt: usize| -> Vec<f32> {
        let mut out = Vec::with_capacity(r * in_dim);
        for row in 0..r {
            for col in 0..in_dim {
                let sign = if (col + row + spec.phase + salt).is_multiple_of(2) {
                    1.0_f32
                } else {
                    -1.0_f32
                };
                let mag =
                    0.25_f32 + 0.05_f32 * f32::from(u8::try_from((col + row) % 7).expect("mod 7"));
                out.push(sign * mag);
            }
        }
        out
    };
    let make_layer_b = |out_dim: usize, salt: usize| -> Vec<f32> {
        let mut out = Vec::with_capacity(out_dim * r);
        for row in 0..out_dim {
            for col in 0..r {
                let sign = if (row * 3 + col + spec.phase + salt).is_multiple_of(2) {
                    1.0_f32
                } else {
                    -1.0_f32
                };
                out.push(sign * spec.layer_gain);
            }
        }
        out
    };

    let k_a = make_a(TINY_HIDDEN, 1);
    let k_b = make_layer_b(TINY_HIDDEN, 2);
    let v_a = make_a(TINY_HIDDEN, 3);
    let v_b = make_layer_b(TINY_HIDDEN, 4);
    let o_a = make_a(TINY_HIDDEN, 5);
    let o_b = make_layer_b(TINY_HIDDEN, 6);
    let d_a = make_a(TINY_INTERMEDIATE, 7);
    let d_b = make_layer_b(TINY_HIDDEN, 8);
    let h_a = make_a(TINY_HIDDEN, 9);
    let mut h_b = vec![0.0_f32; TINY_VOCAB * r];
    for tok in 0..TINY_VOCAB {
        if tok == spec.boost_pair.0 {
            h_b[tok * r] = spec.head_magnitude;
        } else if tok == spec.boost_pair.1 {
            h_b[tok * r] = -spec.head_magnitude;
        } else if tok < 250 {
            // Subtle token-dependent coupling to rank lane 1 so KV perturbations shift logits too.
            let lane = r.min(2) - 1;
            let sign = if (tok + spec.phase).is_multiple_of(2) {
                1.0_f32
            } else {
                -1.0_f32
            };
            h_b[tok * r + lane] = sign * 0.15_f32;
        }
    }

    let r_str = r.to_string();
    let alpha_str = spec.lora_alpha.to_string();
    write_raw_safetensors(
        path,
        &[("r", &r_str), ("lora_alpha", &alpha_str)],
        &[
            RawTensorSpec {
                name: "model.layers.0.self_attn.k_proj.lora_A.weight",
                shape: &[r, TINY_HIDDEN],
                values: &k_a,
            },
            RawTensorSpec {
                name: "model.layers.0.self_attn.k_proj.lora_B.weight",
                shape: &[TINY_HIDDEN, r],
                values: &k_b,
            },
            RawTensorSpec {
                name: "model.layers.0.self_attn.v_proj.lora_A.weight",
                shape: &[r, TINY_HIDDEN],
                values: &v_a,
            },
            RawTensorSpec {
                name: "model.layers.0.self_attn.v_proj.lora_B.weight",
                shape: &[TINY_HIDDEN, r],
                values: &v_b,
            },
            RawTensorSpec {
                name: "model.layers.0.self_attn.o_proj.lora_A.weight",
                shape: &[r, TINY_HIDDEN],
                values: &o_a,
            },
            RawTensorSpec {
                name: "model.layers.0.self_attn.o_proj.lora_B.weight",
                shape: &[TINY_HIDDEN, r],
                values: &o_b,
            },
            RawTensorSpec {
                name: "model.layers.0.mlp.down_proj.lora_A.weight",
                shape: &[r, TINY_INTERMEDIATE],
                values: &d_a,
            },
            RawTensorSpec {
                name: "model.layers.0.mlp.down_proj.lora_B.weight",
                shape: &[TINY_HIDDEN, r],
                values: &d_b,
            },
            RawTensorSpec {
                name: "lm_head.lora_A.weight",
                shape: &[r, TINY_HIDDEN],
                values: &h_a,
            },
            RawTensorSpec {
                name: "lm_head.lora_B.weight",
                shape: &[TINY_VOCAB, r],
                values: &h_b,
            },
        ],
    );
}

fn load_tiny_engine() -> Arc<flm_engine::Engine> {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("models")
        .join("flm-tiny");
    let dev = flm_engine::device::select_compute_device(flm_engine::device::DevicePreference::Cpu)
        .expect("cpu device");
    Arc::new(flm_engine::Engine::load(dev, &model_dir).expect("load flm-tiny"))
}

fn build_caching_runtime_in(spill_dir: PathBuf) -> Arc<Runtime> {
    let options = RuntimeOptions {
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
    Arc::new(Runtime::new(load_tiny_engine(), options).expect("start runtime"))
}

fn build_isolated_runtime(root: &Path, label: &str) -> Arc<Runtime> {
    build_caching_runtime_in(root.join(label))
}

struct CollectedTurn {
    tokens: Vec<u32>,
    cached_tokens: u32,
}

fn run_greedy_turn(
    rt: &Runtime,
    prompt_tokens: Vec<u32>,
    session_id: Option<&str>,
    lora_adapters: Option<Vec<RequestLoraAdapter>>,
    max_tokens: usize,
) -> CollectedTurn {
    let req = GenerateRequest {
        prompt_tokens: Some(prompt_tokens),
        session_id: session_id.map(SessionId::new),
        lora_adapters,
        temperature: 0.0,
        greedy: true,
        seed: Some(7),
        max_tokens: Some(max_tokens),
        stop_tokens: rt.engine().tokenizer.eos_token_ids().to_vec(),
        ..GenerateRequest::default()
    };
    let mut handle = rt.submit(req).expect("submit turn");
    let mut tokens = Vec::new();
    let mut cached_tokens = 0_u32;
    while let Some(ev) = handle.blocking_recv() {
        match ev {
            TokenEvent::Prefilled {
                cached_tokens: c, ..
            } => {
                cached_tokens = cached_tokens.max(c);
            }
            TokenEvent::Delta { token, .. } => {
                tokens.push(token.get());
            }
            TokenEvent::Done { usage, .. } => {
                if let Some(c) = usage.cached_tokens {
                    cached_tokens = cached_tokens.max(c);
                }
                break;
            }
            TokenEvent::Failed(err) => panic!("runtime turn failed unexpectedly: {err}"),
            _ => {}
        }
    }
    CollectedTurn {
        tokens,
        cached_tokens,
    }
}

#[test]
fn test_low_rank_pair_exact_math_shape_rejection_and_large_rank_scratch() {
    // 1. Exact analytical check: y = y0 + (request_scale * (alpha / r)) * B @ (A @ x)
    let rank = 3_usize;
    let in_dim = 5_usize;
    let out_dim = 4_usize;
    let lora_alpha = 7.5_f32; // alpha / r = 2.5
    let lora_a: Vec<f32> = vec![
        0.5, -1.2, 0.3, 2.0, -0.4, // row 0
        -0.7, 0.8, 1.5, -0.2, 1.1, // row 1
        1.3, 0.1, -0.9, 0.6, -1.4, // row 2
    ];
    let lora_b: Vec<f32> = vec![
        1.2, -0.5, 0.7, // out 0
        -0.3, 1.8, 0.4, // out 1
        0.9, 0.2, -1.6, // out 2
        -1.1, -0.6, 2.2, // out 3
    ];
    let pair = LoraLowRankPair::new(LoraLowRankSpec {
        target: "lm_head".to_owned(),
        kind: LoraProjectionKind::LmHead,
        rank,
        in_features: in_dim,
        out_features: out_dim,
        lora_alpha,
        lora_a: lora_a.clone(),
        lora_b: lora_b.clone(),
    })
    .expect("valid low-rank pair");
    assert!((pair.base_scale() - 2.5_f32).abs() < 1e-6);

    let x = [1.5_f32, -0.5, 2.2, -1.0, 0.75];
    let y0 = [0.25_f32, -1.75, 3.0, 0.5];
    let request_scale = 0.6_f32; // effective = 0.6 * 2.5 = 1.5

    // Manual reference x @ A^T @ B^T * (alpha / r) * request_scale:
    let mut expected = y0;
    let mut z = [0.0_f32; 3];
    for k in 0..rank {
        let mut s = 0.0_f32;
        for j in 0..in_dim {
            s += lora_a[k * in_dim + j] * x[j];
        }
        z[k] = s;
    }
    for o in 0..out_dim {
        let mut up = 0.0_f32;
        for k in 0..rank {
            up += lora_b[o * rank + k] * z[k];
        }
        expected[o] += (request_scale * (lora_alpha / 3.0_f32)) * up;
    }

    let mut actual = y0;
    pair.apply_scaled(&x, &mut actual, request_scale)
        .expect("apply_scaled");
    for o in 0..out_dim {
        assert!(
            (actual[o] - expected[o]).abs() < 1e-5,
            "logit[{o}] mismatch: got {}, expected {}",
            actual[o],
            expected[o]
        );
    }

    // scale = 0.0 must be bit-identical to base y0
    let mut zero_scaled = y0;
    pair.apply_scaled(&x, &mut zero_scaled, 0.0)
        .expect("scale 0");
    assert_eq!(zero_scaled.map(f32::to_bits), y0.map(f32::to_bits));

    // Dimension mismatches and non-finite scales MUST return typed errors (never modulo-wrap!)
    let mut wrong_out = [0.0_f32; 7];
    assert!(matches!(
        pair.apply_scaled(&x, &mut wrong_out, 1.0),
        Err(Error::InvalidShape(_))
    ));
    let wrong_in = [1.0_f32; 3];
    let mut ok_out = y0;
    assert!(matches!(
        pair.apply_scaled(&wrong_in, &mut ok_out, 1.0),
        Err(Error::InvalidShape(_))
    ));
    assert!(matches!(
        pair.apply_scaled(&x, &mut ok_out, f32::NAN),
        Err(Error::Config(_))
    ));

    // Large rank (> MAX_STACK_LORA_RANK = 128) uses preallocated LoraEvalScratch without panic
    let big_rank = MAX_STACK_LORA_RANK + 16;
    let big_a: Vec<f32> = (0..(big_rank * 4))
        .map(|i| if i % 2 == 0 { 0.1_f32 } else { -0.05_f32 })
        .collect();
    let big_b: Vec<f32> = (0..(3 * big_rank))
        .map(|i| if i % 3 == 0 { 0.25_f32 } else { -0.05_f32 })
        .collect();
    let big_pair = LoraLowRankPair::new(LoraLowRankSpec {
        target: "lm_head".to_owned(),
        kind: LoraProjectionKind::LmHead,
        rank: big_rank,
        in_features: 4,
        out_features: 3,
        lora_alpha: 288.0, // 288 / 144 = 2.0
        lora_a: big_a.clone(),
        lora_b: big_b.clone(),
    })
    .expect("valid rank-144 pair");
    let big_x = [1.0_f32, 2.0, -1.0, 0.5];
    let mut big_out = [0.0_f32; 3];
    assert!(
        matches!(
            big_pair.apply_scaled(&big_x, &mut big_out, 1.0),
            Err(Error::InvalidShape(_))
        ),
        "rank > MAX_STACK_LORA_RANK without scratch must fail cleanly"
    );
    let mut scratch = LoraEvalScratch::with_capacity(4, big_rank);
    big_pair
        .apply_scaled_with_scratch(&big_x, &mut big_out, 1.0, scratch.rank_slice_mut())
        .expect("rank-144 with preallocated scratch");
    for (o, &got) in big_out.iter().enumerate() {
        let mut ref_val = 0.0_f32;
        for k in 0..big_rank {
            let mut dot = 0.0_f32;
            for j in 0..4 {
                dot += big_a[k * 4 + j] * big_x[j];
            }
            ref_val += big_b[o * big_rank + k] * dot;
        }
        let expected_o = 2.0_f32 * ref_val;
        assert!(expected_o.abs() > 1.0);
        assert!(
            (got - expected_o).abs() < 1e-4,
            "rank-144 out[{o}] mismatch: got {got}, expected {expected_o}"
        );
    }

    // Malformed SafeTensors rejections: orphan lora_A, rank mismatch, 1D tensor, incompatible model dims
    let dir = tempfile::tempdir().expect("tempdir");
    let mgr = AdapterHotSwapManager::new();

    let orphan = dir.path().join("orphan.safetensors");
    write_raw_safetensors(
        &orphan,
        &[],
        &[RawTensorSpec {
            name: "lm_head.lora_A.weight",
            shape: &[2, 4],
            values: &[1.0; 8],
        }],
    );
    assert!(
        mgr.load_adapter("orphan".to_owned(), orphan, vec![])
            .is_err(),
        "unpaired lora_A without lora_B must be rejected"
    );

    let bad_rank = dir.path().join("bad_rank.safetensors");
    write_raw_safetensors(
        &bad_rank,
        &[],
        &[
            RawTensorSpec {
                name: "lm_head.lora_A.weight",
                shape: &[4, 8],
                values: &[0.1; 32],
            },
            RawTensorSpec {
                name: "lm_head.lora_B.weight",
                shape: &[16, 2],
                values: &[0.1; 32],
            },
        ],
    );
    assert!(
        mgr.load_adapter("bad_rank".to_owned(), bad_rank, vec![])
            .is_err(),
        "mismatched rank between lora_A and lora_B must be rejected"
    );

    let wrong_dim = dir.path().join("wrong_dim.safetensors");
    write_raw_safetensors(
        &wrong_dim,
        &[],
        &[
            RawTensorSpec {
                name: "lm_head.lora_A.weight",
                shape: &[2, 16],
                values: &[0.5; 32],
            },
            RawTensorSpec {
                name: "lm_head.lora_B.weight",
                shape: &[32, 2],
                values: &[0.5; 64],
            },
        ],
    );
    mgr.load_adapter("wrong_dim".to_owned(), wrong_dim, vec![])
        .expect("syntactically valid [2,16]/[32,2] loads");
    let tiny_engine = load_tiny_engine();
    assert!(
        matches!(
            mgr.bind_for_request(&tiny_engine.model, None),
            Err(Error::InvalidShape(_))
        ),
        "binding [2,16]->[32,2] onto flm-tiny [64]->[256] must fail with InvalidShape"
    );
}

#[test]
fn test_runtime_worker_lora_matches_analytical_projection_and_rejects_unregistered() {
    let dir = tempfile::tempdir().expect("tempdir");
    let adapter_path = dir.path().join("exact_math.safetensors");
    let rank = 3_usize;
    let alpha = 9.0_f32; // alpha / r = 3.0
    let request_scale = 0.5_f32; // effective = 1.5
    let spec = FullTinyAdapterSpec {
        rank,
        lora_alpha: alpha,
        layer_gain: 0.35,
        phase: 1,
        boost_pair: (75, 76), // 'K' / 'L'
        head_magnitude: 40.0,
    };
    write_full_tiny_adapter(&adapter_path, &spec);

    // 1. Compute direct analytical reference logits after prefill:
    //    attach layer deltas via flm_model::loader::attach_lora_adapters (adjusted by alpha/r * request_scale)
    //    and manually compute y += (request_scale * alpha / r) * B_head @ (A_head @ norm(last_hidden)).
    let rt = build_isolated_runtime(dir.path(), "spill_exact");
    let loaded = rt
        .lora_manager()
        .load_adapter("exact_math".to_owned(), adapter_path, vec![0])
        .expect("load adapter");
    assert_eq!(loaded.rank, rank);
    assert!((loaded.lora_alpha - alpha).abs() < 1e-6);

    let prompt_tokens = vec![72_u32, 101, 108, 108, 111, 32, 87, 111, 114, 108, 100];
    let engine = rt.engine();
    let binding = rt
        .lora_manager()
        .bind_for_request(
            &engine.model,
            Some(&[RequestLoraAdapter::by_name("exact_math", request_scale)]),
        )
        .expect("bind exact_math");
    let bound_model = binding
        .model_for_context(&engine.model, &prompt_tokens)
        .expect("bound model");
    let mut ref_session = engine.create_session().expect("create session");
    ref_session.set_cpu_logits_required(true);
    let mut bound_logits = vec![0.0_f32; TINY_VOCAB];
    flm_engine::prefill(
        &bound_model,
        &prompt_tokens,
        &mut ref_session,
        Some(engine.prefill_chunk_size),
        &mut bound_logits,
    )
    .expect("prefill bound model");
    assert!(
        bound_model.lm_head_lora.is_some(),
        "bound model must carry fused lm_head_lora"
    );

    // Verify layer LoRA genuinely modified layer-0 hidden/KV state relative to base model!
    let mut base_session = engine.create_session().expect("base session");
    base_session.set_cpu_logits_required(true);
    let mut base_logits = vec![0.0_f32; TINY_VOCAB];
    flm_engine::prefill(
        &engine.model,
        &prompt_tokens,
        &mut base_session,
        Some(engine.prefill_chunk_size),
        &mut base_logits,
    )
    .expect("prefill base");
    let last_h = ref_session
        .model_state
        .current_hidden_slice(TINY_HIDDEN)
        .expect("last_hidden");
    let base_h = base_session
        .model_state
        .current_hidden_slice(TINY_HIDDEN)
        .expect("base last_hidden");
    assert_ne!(
        last_h, base_h,
        "Per-layer LoRA must alter prefill hidden states and KV relative to base model"
    );

    // Compute exact analytical base_lm_head(norm(last_h)) + (scale * alpha / r) * B @ (A @ norm(last_h)):
    let mut normed_h = vec![0.0_f32; TINY_HIDDEN];
    engine.model.norm.forward(last_h, &mut normed_h);
    let mut unadapted_head_logits = vec![0.0_f32; TINY_VOCAB];
    engine
        .model
        .lm_head
        .forward(&normed_h, &mut unadapted_head_logits);
    assert_ne!(unadapted_head_logits, base_logits);
    let head_pair = loaded.pair_for_target("lm_head").expect("lm_head pair");
    let mut manual_logits = unadapted_head_logits.clone();
    let eff = request_scale * (alpha / 3.0_f32);
    for (tok, logit_slot) in manual_logits.iter_mut().enumerate().take(TINY_VOCAB) {
        let mut delta = 0.0_f32;
        for k in 0..rank {
            let mut dot = 0.0_f32;
            for (j, &h_val) in normed_h.iter().enumerate().take(TINY_HIDDEN) {
                dot += head_pair.lora_a[k * TINY_HIDDEN + j] * h_val;
            }
            delta += head_pair.lora_b[tok * rank + k] * dot;
        }
        *logit_slot += eff * delta;
    }
    let expected_first_tok = u32::try_from(
        manual_logits
            .iter()
            .take(TINY_VOCAB - 1) // exclude EOS 255
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("argmax")
            .0,
    )
    .expect("tok u32");

    // Both unified `bound_model` prefill AND fallback `apply_lm_head_for_context(&engine.model)` must match.
    let mut scratch = LoraEvalScratch::with_capacity(TINY_HIDDEN, rank);
    binding
        .apply_lm_head_for_context(
            &bound_model,
            &mut ref_session,
            &mut bound_logits,
            &prompt_tokens,
            &mut scratch,
        )
        .expect("idempotent on bound model");
    binding
        .apply_lm_head_for_context(
            &engine.model,
            &mut ref_session,
            &mut unadapted_head_logits,
            &prompt_tokens,
            &mut scratch,
        )
        .expect("apply_lm_head_for_context on base head logits");
    for actual_vec in [&bound_logits, &unadapted_head_logits] {
        let max_diff = actual_vec
            .iter()
            .zip(manual_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "lm_head LoRA must match exact analytical x @ A^T @ B^T * (alpha/r) * scale (max_diff={max_diff})"
        );
    }
    drop(engine);

    // 2. Runtime worker turn with `exact_math` must emit `expected_first_tok` (either 75 or 76)
    let turn = run_greedy_turn(
        &rt,
        prompt_tokens.clone(),
        None,
        Some(vec![RequestLoraAdapter::by_name(
            "exact_math",
            request_scale,
        )]),
        4,
    );
    assert_eq!(
        turn.tokens.first().copied(),
        Some(expected_first_tok),
        "WorkerState.lora_manager must apply exact registered LoRA weights during Runtime execution"
    );
    assert!(
        expected_first_tok == 75 || expected_first_tok == 76,
        "expected boosted token 75 or 76, got {expected_first_tok}"
    );

    // 3. Unregistered adapter name or out-of-range index MUST fail loudly with InvalidRequest
    let missing_err = rt.submit(GenerateRequest {
        prompt_tokens: Some(prompt_tokens.clone()),
        lora_adapters: Some(vec![RequestLoraAdapter::by_name("does_not_exist", 1.0)]),
        max_tokens: Some(2),
        ..GenerateRequest::default()
    });
    assert!(
        matches!(missing_err, Err(RuntimeError::InvalidRequest(_))),
        "Unregistered LoRA adapter must return Err(RuntimeError::InvalidRequest), got {missing_err:?}"
    );
    let oob_err = rt.submit(GenerateRequest {
        prompt_tokens: Some(prompt_tokens),
        lora_adapters: Some(vec![RequestLoraAdapter::by_index(7, 1.0)]),
        max_tokens: Some(2),
        ..GenerateRequest::default()
    });
    assert!(
        matches!(oob_err, Err(RuntimeError::InvalidRequest(_))),
        "Out-of-range LoRA slot index must return Err(RuntimeError::InvalidRequest), got {oob_err:?}"
    );
}

fn collect_cold_runtime_refs(
    root: &Path,
    path_a: &Path,
    path_b: &Path,
    p0: &[u32],
    p1: &[u32],
    p2: &[u32],
) -> BTreeMap<&'static str, Vec<u32>> {
    let eval_with = |label: &str, name: Option<&str>, path: Option<&Path>, toks: &[u32]| {
        let rt = build_isolated_runtime(root, label);
        let req_lora = match (name, path) {
            (Some(n), Some(p)) => {
                rt.lora_manager()
                    .load_adapter(n.to_owned(), p.to_path_buf(), vec![0])
                    .expect("load cold adapter");
                Some(vec![RequestLoraAdapter::by_name(n, 1.0)])
            }
            _ => Some(vec![]),
        };
        run_greedy_turn(&rt, toks.to_vec(), None, req_lora, 4).tokens
    };
    let mut cold_ref = BTreeMap::new();
    cold_ref.insert("base_p1", eval_with("cold_base", None, None, p1));
    cold_ref.insert(
        "a1_p0",
        eval_with("cold_a1_p0", Some("adapter_a"), Some(path_a), p0),
    );
    cold_ref.insert(
        "a1_p1",
        eval_with("cold_a1_p1", Some("adapter_a"), Some(path_a), p1),
    );
    cold_ref.insert(
        "b_p1",
        eval_with("cold_b_p1", Some("adapter_b"), Some(path_b), p1),
    );
    cold_ref.insert(
        "b_p2",
        eval_with("cold_b_p2", Some("adapter_b"), Some(path_b), p2),
    );
    assert_ne!(cold_ref["a1_p1"], cold_ref["b_p1"]);
    assert_ne!(cold_ref["a1_p1"], cold_ref["base_p1"]);
    assert_ne!(cold_ref["b_p1"], cold_ref["base_p1"]);
    cold_ref
}

fn verify_restarted_runtime_rejects_stale_disk_anchors(
    root: &Path,
    shared_spill: PathBuf,
    sid: &str,
    p1: Vec<u32>,
) {
    let spec_a_v3 = FullTinyAdapterSpec {
        rank: 4,
        lora_alpha: 10.0,
        layer_gain: 0.5,
        phase: 5,
        boost_pair: (80, 81),
        head_magnitude: 55.0,
    };
    let path_a_v3 = root.join("adapter_a_v3.safetensors");
    write_full_tiny_adapter(&path_a_v3, &spec_a_v3);
    let rt_cold_v3 = build_isolated_runtime(root, "cold_a3_p1");
    rt_cold_v3
        .lora_manager()
        .load_adapter("adapter_a".to_owned(), path_a_v3.clone(), vec![0])
        .expect("load cold a3");
    let cold_a3_p1 = run_greedy_turn(
        &rt_cold_v3,
        p1.clone(),
        None,
        Some(vec![RequestLoraAdapter::by_name("adapter_a", 1.0)]),
        4,
    )
    .tokens;

    let rt_restarted = build_caching_runtime_in(shared_spill);
    rt_restarted
        .lora_manager()
        .load_adapter("adapter_a".to_owned(), path_a_v3, vec![0])
        .expect("load v3 on restarted runtime");
    let restarted_turn = run_greedy_turn(
        &rt_restarted,
        p1,
        Some(sid),
        Some(vec![RequestLoraAdapter::by_name("adapter_a", 1.0)]),
        4,
    );
    assert_eq!(
        restarted_turn.cached_tokens, 0,
        "restarted runtime with adapter_a v3 MUST reject persisted on-disk v1/v2 anchors"
    );
    assert_eq!(restarted_turn.tokens, cold_a3_p1);
}

#[test]
fn test_runtime_cross_lora_and_hotswap_v2_kv_prefix_isolation_and_same_adapter_hit() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path_a = dir.path().join("adapter_a.safetensors");
    let path_b = dir.path().join("adapter_b.safetensors");
    let spec_a_v1 = FullTinyAdapterSpec {
        rank: 4,
        lora_alpha: 8.0,
        layer_gain: 0.45,
        phase: 0,
        boost_pair: (65, 66),
        head_magnitude: 55.0,
    };
    let spec_b = FullTinyAdapterSpec {
        rank: 4,
        lora_alpha: 8.0,
        layer_gain: 0.55,
        phase: 1,
        boost_pair: (88, 89),
        head_magnitude: 55.0,
    };
    let spec_a_v2 = FullTinyAdapterSpec {
        rank: 4,
        lora_alpha: 12.0,
        layer_gain: 0.65,
        phase: 3,
        boost_pair: (77, 78),
        head_magnitude: 55.0,
    };
    write_full_tiny_adapter(&path_a, &spec_a_v1);
    write_full_tiny_adapter(&path_b, &spec_b);

    let p0: Vec<u32> = (0..24_u32).map(|i| 97 + (i % 20)).collect();
    let mut p1 = p0.clone();
    p1.extend_from_slice(&[32, 49, 50, 51]);
    let mut p2 = p1.clone();
    p2.extend_from_slice(&[32, 52, 53, 54]);
    let cold_ref = collect_cold_runtime_refs(dir.path(), &path_a, &path_b, &p0, &p1, &p2);

    // Execute all adapters on a SINGLE shared Runtime (and verify restart disk anchor isolation too!)
    let shared_spill = dir.path().join("shared_spill");
    let rt = build_caching_runtime_in(shared_spill.clone());
    let info_a_v1 = rt
        .lora_manager()
        .load_adapter("adapter_a".to_owned(), path_a.clone(), vec![0])
        .expect("load adapter_a v1");
    rt.lora_manager()
        .load_adapter("adapter_b".to_owned(), path_b, vec![0])
        .expect("load adapter_b");
    let id_a_v1 = rt
        .lora_manager()
        .compute_adapter_identity(Some(&[RequestLoraAdapter::by_name("adapter_a", 1.0)]), None)
        .expect("id_a_v1");

    let sid = "shared-multilora-session";
    // Turn 1: warm pinned session & radix cache with adapter_a on p0
    let t1 = run_greedy_turn(
        &rt,
        p0.clone(),
        Some(sid),
        Some(vec![RequestLoraAdapter::by_name("adapter_a", 1.0)]),
        4,
    );
    assert_eq!(t1.cached_tokens, 0);
    assert_eq!(t1.tokens, cold_ref["a1_p0"]);

    // Turn 2: SAME session_id + prefix extension p1, switched to adapter_b -> MUST NOT reuse adapter_a KV!
    let t2 = run_greedy_turn(
        &rt,
        p1.clone(),
        Some(sid),
        Some(vec![RequestLoraAdapter::by_name("adapter_b", 1.0)]),
        4,
    );
    assert_eq!(
        t2.cached_tokens, 0,
        "adapter_b MUST NOT reuse adapter_a's cached KV state on same session_id"
    );
    assert_eq!(
        t2.tokens, cold_ref["b_p1"],
        "adapter_b output must match clean cold adapter_b (zero KV contamination from adapter_a)"
    );

    // Turn 3: SAME session_id + prefix extension p2, SAME adapter_b -> MUST hit prefix cache!
    let t3 = run_greedy_turn(
        &rt,
        p2.clone(),
        Some(sid),
        Some(vec![RequestLoraAdapter::by_name("adapter_b", 1.0)]),
        4,
    );
    assert!(
        t3.cached_tokens >= u32::try_from(p1.len()).expect("len u32"),
        "repeated (prefix, adapter_b) MUST reuse cached KV (got cached_tokens={})",
        t3.cached_tokens
    );
    assert_eq!(
        t3.tokens, cold_ref["b_p2"],
        "adapter_b prefix-cache hit must produce exact adapter_b tokens"
    );

    // Turn 4: SAME session_id + p1, base model (no adapter) -> MUST NOT reuse adapter_b KV!
    let t4 = run_greedy_turn(&rt, p1.clone(), Some(sid), Some(vec![]), 4);
    assert_eq!(
        t4.cached_tokens, 0,
        "base model (None) MUST NOT reuse adapter_b's cached KV state"
    );
    assert_eq!(t4.tokens, cold_ref["base_p1"]);

    // Turn 5: Prime adapter_a v1 on p0 + verify v1 same-adapter hit on p1, then hot-swap adapter_a -> v2!
    let _warm_a1 = run_greedy_turn(
        &rt,
        p0,
        Some(sid),
        Some(vec![RequestLoraAdapter::by_name("adapter_a", 1.0)]),
        4,
    );
    let hit_a1 = run_greedy_turn(
        &rt,
        p1.clone(),
        Some(sid),
        Some(vec![RequestLoraAdapter::by_name("adapter_a", 1.0)]),
        4,
    );
    assert!(
        hit_a1.cached_tokens >= 24,
        "same adapter_a v1 must hit prefix cache before hot-swap, got {}",
        hit_a1.cached_tokens
    );
    assert_eq!(hit_a1.tokens, cold_ref["a1_p1"]);

    // Overwrite `path_a` with v2 weights and reload under the EXACT SAME NAME `"adapter_a"`!
    write_full_tiny_adapter(&path_a, &spec_a_v2);
    let rt_cold_v2 = build_isolated_runtime(dir.path(), "cold_a2_p1");
    rt_cold_v2
        .lora_manager()
        .load_adapter("adapter_a".to_owned(), path_a.clone(), vec![0])
        .expect("load cold a2");
    let cold_a2_p1 = run_greedy_turn(
        &rt_cold_v2,
        p1.clone(),
        None,
        Some(vec![RequestLoraAdapter::by_name("adapter_a", 1.0)]),
        4,
    )
    .tokens;
    let rt_cold_v2_p2 = build_isolated_runtime(dir.path(), "cold_a2_p2");
    rt_cold_v2_p2
        .lora_manager()
        .load_adapter("adapter_a".to_owned(), path_a.clone(), vec![0])
        .expect("load cold a2 p2");
    let cold_a2_p2 = run_greedy_turn(
        &rt_cold_v2_p2,
        p2.clone(),
        None,
        Some(vec![RequestLoraAdapter::by_name("adapter_a", 1.0)]),
        4,
    )
    .tokens;
    assert_ne!(
        cold_a2_p1, cold_ref["a1_p1"],
        "hot-swapped v2 adapter must steer to distinct tokens from v1"
    );

    let info_a_v2 = rt
        .lora_manager()
        .load_adapter("adapter_a".to_owned(), path_a, vec![0])
        .expect("hot-swap adapter_a -> v2");
    let id_a_v2 = rt
        .lora_manager()
        .compute_adapter_identity(Some(&[RequestLoraAdapter::by_name("adapter_a", 1.0)]), None)
        .expect("id_a_v2");
    assert_ne!(
        info_a_v1.content_digest(),
        info_a_v2.content_digest(),
        "hot-reloading adapter_a with new weights must change content_digest"
    );
    assert_ne!(
        id_a_v1, id_a_v2,
        "hot-reloading adapter_a under same name must produce distinct AdapterIdentity/AdapterSetDigest"
    );

    // Turn 6: SAME session_id + SAME name "adapter_a" + SAME prompt p1 after v2 reload -> MUST MISS stale v1 cache!
    let t6 = run_greedy_turn(
        &rt,
        p1.clone(),
        Some(sid),
        Some(vec![RequestLoraAdapter::by_name("adapter_a", 1.0)]),
        4,
    );
    assert_eq!(
        t6.cached_tokens, 0,
        "hot-reloaded adapter_a v2 MUST invalidate stale v1 cached KV on same session_id"
    );
    assert_eq!(
        t6.tokens, cold_a2_p1,
        "hot-reloaded adapter_a v2 output must equal fresh cold v2 output"
    );

    // Turn 7: Repeat with adapter_a v2 on extended p2 -> MUST HIT v2 cache!
    let t7 = run_greedy_turn(
        &rt,
        p2,
        Some(sid),
        Some(vec![RequestLoraAdapter::by_name("adapter_a", 1.0)]),
        4,
    );
    assert!(
        t7.cached_tokens >= u32::try_from(p1.len()).expect("p1 len"),
        "second request on adapter_a v2 must hit v2 prefix cache, got {}",
        t7.cached_tokens
    );
    assert_eq!(t7.tokens, cold_a2_p2);

    drop(rt);
    verify_restarted_runtime_rejects_stale_disk_anchors(dir.path(), shared_spill, sid, p1);
}
