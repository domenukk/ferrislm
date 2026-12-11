// verification-level: V5
#![forbid(unsafe_code)]
//! Context shift re-rotates retained keys with each layer's forward `RoPE` geometry (`L110.L.1`).
//!
//! Independent reference: keys are re-rotated from their raw (unrotated) values with the forward
//! `rope_cpu_with_freqs` at the new positions. The pre-fix shift always rotated the trailing 64
//! lanes as interleaved pairs with theta `6e6`, rotated packed words as if they were `f32`, and
//! ignored device-authoritative KV; each test below fails on that behaviour.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{AttentionKind, AttentionSpec, CfgIdx, GqaSpec, HeadCount, KdaSpec};
use flm_engine::{
    ContextShiftError, SessionState,
    context_shift::{GqaShiftLayer, MlaShiftLayer},
    decode_step, detect_best_device, prefill, shift_context_window, shift_session_context_window,
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    AttentionModule, LayerState, ModelConfig,
    modules::{
        gqa::{
            GqaKvCache,
            cache::{GqaKvPrecision, KeyRope},
        },
        mla::{MlaKvCache, MlaKvEntry, MlaTokenDims},
    },
};
use flm_ops::kernels::rope::{RopeLayout, compute_inv_freq_standard, rope_cpu_with_freqs};

const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const PREFILL_TOKENS: usize = 96;
const N_KEEP: usize = 8;
const N_DISCARD: usize = 40;
const THETA_10K: f64 = 10_000.0;
const THETA_1M: f64 = 1_000_000.0;
const PARTIAL_ROTARY_DIM: usize = HEAD_DIM.div_euclid(4);
const F32_TOLERANCE: f32 = 1e-4;
/// `bf16` keeps 7 explicit mantissa bits (`1 ULP = 2^-7` in `[1, 2)`): two roundings (initial pack + post-shift repack) stay within `2^-6`.
const BF16_TOLERANCE: f32 = 2.0 / 128.0;
const MLA_LATENT: usize = 32;
const MLA_ROPE: usize = 16;
const TEST_LAYERS: usize = 2;
const TEST_GQA_HEADS: usize = 2;
const TEST_GQA_HEAD_DIM: usize = 32;
const TEST_KDA_HEADS: usize = 2;
const TEST_KDA_HEAD_DIM: usize = 32;
const TEST_KDA_CONV_KERNEL: usize = 4;
const TEST_KDA_CONV_DIM: usize = 2048;
const TEST_SEED: u64 = 0x5348_4946_5421;
const SESSION_PROMPT_TOKENS: usize = 24;
const SESSION_DECODE_TOKENS: usize = 4;
const SESSION_KEEP: usize = 4;
const SESSION_DISCARD: usize = 10;

fn raw_value(token: usize, lane: usize, salt: usize) -> f32 {
    let term = match u16::try_from((token * 31 + lane * 7 + salt) % 65535).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let angle = f32::from(term) * 0.013;
    angle.sin()
}

fn raw_key(token: usize, width: usize) -> Vec<f32> {
    (0..width).map(|lane| raw_value(token, lane, 0)).collect()
}

fn raw_val(token: usize, width: usize) -> Vec<f32> {
    (0..width).map(|lane| raw_value(token, lane, 1)).collect()
}

fn rotated_key(token: usize, pos: usize, freqs: &[f32], layout: RopeLayout) -> Vec<f32> {
    let mut k = raw_key(token, KV_HEADS * HEAD_DIM);
    rope_cpu_with_freqs(&mut k, 1, KV_HEADS, HEAD_DIM, pos, layout, Some(freqs));
    k
}

fn retained_tokens() -> Vec<usize> {
    (0..N_KEEP)
        .chain((N_KEEP + N_DISCARD)..PREFILL_TOKENS)
        .collect()
}

fn filled_gqa(precision: GqaKvPrecision, freqs: &[f32], layout: RopeLayout) -> GqaKvCache {
    let mut cache = GqaKvCache::with_precision(KV_HEADS, HEAD_DIM, precision);
    for pos in 0..PREFILL_TOKENS {
        cache.push(
            &rotated_key(pos, pos, freqs, layout),
            &raw_val(pos, KV_HEADS * HEAD_DIM),
        );
    }
    cache
}

fn reference_gqa(precision: GqaKvPrecision, freqs: &[f32], layout: RopeLayout) -> GqaKvCache {
    let mut cache = GqaKvCache::with_precision(KV_HEADS, HEAD_DIM, precision);
    for (new_pos, &token) in retained_tokens().iter().enumerate() {
        cache.push(
            &rotated_key(token, new_pos, freqs, layout),
            &raw_val(token, KV_HEADS * HEAD_DIM),
        );
    }
    cache
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "compared buffers differ in length");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn shift_gqa_only(cache: &mut GqaKvCache, rope: KeyRope<'_>) {
    let report = shift_context_window(
        None,
        &mut [GqaShiftLayer { cache, rope }],
        &mut [],
        N_KEEP,
        N_DISCARD,
        &[],
    )
    .expect("GQA context shift");
    assert_eq!(report.actual_discard, N_DISCARD);
    assert_eq!(report.new_seq_len, PREFILL_TOKENS - N_DISCARD);
}

fn assert_gqa_shift_matches(
    precision: GqaKvPrecision,
    freqs: &[f32],
    layout: RopeLayout,
    tol: f32,
) {
    let mut shifted = filled_gqa(precision, freqs, layout);
    shift_gqa_only(
        &mut shifted,
        KeyRope {
            inv_freqs: freqs,
            layout,
        },
    );
    let reference = reference_gqa(precision, freqs, layout);
    assert_eq!(shifted.len(), reference.len());
    let k_diff = max_abs_diff(&shifted.unpack_k_f32(), &reference.unpack_k_f32());
    let v_diff = max_abs_diff(&shifted.unpack_v_f32(), &reference.unpack_v_f32());
    assert!(
        k_diff < tol,
        "{precision:?} {layout:?}: key diff {k_diff} >= {tol}"
    );
    assert!(
        v_diff < tol,
        "{precision:?} {layout:?}: value diff {v_diff} >= {tol}"
    );
}

#[test]
fn gqa_neox_full_rotary_theta_10k_matches_forward_rope() {
    let freqs = compute_inv_freq_standard(HEAD_DIM, THETA_10K);
    assert_gqa_shift_matches(GqaKvPrecision::F32, &freqs, RopeLayout::NeoX, F32_TOLERANCE);
}

#[test]
fn gqa_neox_partial_rotary_matches_forward_rope() {
    let freqs = compute_inv_freq_standard(PARTIAL_ROTARY_DIM, THETA_1M);
    assert_gqa_shift_matches(GqaKvPrecision::F32, &freqs, RopeLayout::NeoX, F32_TOLERANCE);
}

#[test]
fn gqa_interleaved_partial_rotary_matches_forward_rope() {
    let freqs = compute_inv_freq_standard(PARTIAL_ROTARY_DIM, THETA_10K);
    assert_gqa_shift_matches(
        GqaKvPrecision::F32,
        &freqs,
        RopeLayout::Interleaved,
        F32_TOLERANCE,
    );
}

#[test]
fn gqa_bf16_packed_keys_are_unpacked_rotated_and_repacked() {
    let freqs = compute_inv_freq_standard(HEAD_DIM, THETA_10K);
    assert_gqa_shift_matches(
        GqaKvPrecision::Bf16,
        &freqs,
        RopeLayout::NeoX,
        BF16_TOLERANCE,
    );
}

#[test]
fn gqa_neox_gpu_shift_matches_forward_rope() {
    let device = detect_best_device().expect("compute device");
    let freqs = compute_inv_freq_standard(HEAD_DIM, THETA_10K);
    let layout = RopeLayout::NeoX;
    let mut shifted = filled_gqa(GqaKvPrecision::F32, &freqs, layout);
    shifted
        .allocate_device(device.as_ref(), PREFILL_TOKENS)
        .expect("allocate GQA device buffer");
    shift_context_window(
        Some(device.as_ref()),
        &mut [GqaShiftLayer {
            cache: &mut shifted,
            rope: KeyRope {
                inv_freqs: &freqs,
                layout,
            },
        }],
        &mut [],
        N_KEEP,
        N_DISCARD,
        &[],
    )
    .expect("GPU GQA context shift");
    let host_after_shift = shifted.unpack_k_f32();
    shifted
        .sync_from_device(shifted.len())
        .expect("read shifted keys back from the device");
    let reference = reference_gqa(GqaKvPrecision::F32, &freqs, layout);
    let host_diff = max_abs_diff(&host_after_shift, &reference.unpack_k_f32());
    let device_diff = max_abs_diff(&shifted.unpack_k_f32(), &reference.unpack_k_f32());
    assert!(
        host_diff < F32_TOLERANCE,
        "GPU shift host key diff {host_diff}"
    );
    assert!(
        device_diff < F32_TOLERANCE,
        "GPU shift device key diff {device_diff}"
    );
}

fn mla_entry(token: usize, pos: usize, freqs: &[f32]) -> MlaKvEntry {
    let latent = raw_key(token, MLA_LATENT);
    let mut k_pe = raw_val(token, MLA_ROPE);
    rope_cpu_with_freqs(
        &mut k_pe,
        1,
        1,
        MLA_ROPE,
        pos,
        RopeLayout::Interleaved,
        Some(freqs),
    );
    MlaKvEntry { latent, k_pe }
}

fn run_mla_shift(device: Option<&dyn gpu_compute::ComputeDevice>) {
    let freqs = compute_inv_freq_standard(MLA_ROPE, THETA_10K);
    let dims = MlaTokenDims {
        latent: MLA_LATENT,
        rope: MLA_ROPE,
    };
    let mut cache = MlaKvCache::for_dims(dims);
    for pos in 0..PREFILL_TOKENS {
        cache.entries.push(mla_entry(pos, pos, &freqs));
    }
    cache.ensure_cow_pages_synced();
    if let Some(dev) = device {
        cache
            .allocate_device(dev, PREFILL_TOKENS)
            .expect("allocate MLA device buffer");
    }
    shift_context_window(
        device,
        &mut [],
        &mut [MlaShiftLayer {
            cache: &mut cache,
            dims,
            rope: KeyRope {
                inv_freqs: &freqs,
                layout: RopeLayout::Interleaved,
            },
        }],
        N_KEEP,
        N_DISCARD,
        &[],
    )
    .expect("MLA context shift");
    let mut scratch = Vec::new();
    let views = cache
        .token_views(dims, &mut scratch)
        .expect("MLA host views");
    let retained = retained_tokens();
    assert_eq!(views.len(), retained.len());
    for (new_pos, (view, &token)) in views.iter().zip(&retained).enumerate() {
        let expected = mla_entry(token, new_pos, &freqs);
        assert_eq!(
            view.latent,
            expected.latent.as_slice(),
            "latent must be untouched"
        );
        let diff = max_abs_diff(view.k_pe, &expected.k_pe);
        assert!(
            diff < F32_TOLERANCE,
            "MLA k_pe diff {diff} at new position {new_pos}"
        );
    }
}

#[test]
fn mla_non_default_theta_cpu_shift_matches_forward_rope() {
    run_mla_shift(None);
}

#[test]
fn mla_non_default_theta_gpu_shift_matches_forward_rope() {
    let device = detect_best_device().expect("compute device");
    run_mla_shift(Some(device.as_ref()));
}

#[test]
fn validation_failure_leaves_every_cache_untouched() {
    let freqs = compute_inv_freq_standard(HEAD_DIM, THETA_10K);
    let layout = RopeLayout::NeoX;
    let mut gqa = filled_gqa(GqaKvPrecision::F32, &freqs, layout);
    let before = gqa.unpack_k_f32();
    let mut mla = MlaKvCache::new();
    let mla_freqs = compute_inv_freq_standard(MLA_ROPE, THETA_10K);
    for pos in 0..PREFILL_TOKENS {
        mla.entries.push(mla_entry(pos, pos, &mla_freqs));
    }
    // The rotary lanes (HEAD_DIM) do not match the cached k_pe width (MLA_ROPE): invalid layer.
    let result = shift_context_window(
        None,
        &mut [GqaShiftLayer {
            cache: &mut gqa,
            rope: KeyRope {
                inv_freqs: &freqs,
                layout,
            },
        }],
        &mut [MlaShiftLayer {
            cache: &mut mla,
            dims: MlaTokenDims {
                latent: MLA_LATENT,
                rope: MLA_ROPE,
            },
            rope: KeyRope {
                inv_freqs: &freqs,
                layout,
            },
        }],
        N_KEEP,
        N_DISCARD,
        &[],
    );
    assert!(
        result.is_err(),
        "mismatched MLA rotary width must be rejected"
    );
    assert_eq!(gqa.len(), PREFILL_TOKENS, "GQA cache must not be shifted");
    assert_eq!(gqa.unpack_k_f32(), before, "GQA keys must not be touched");
    assert_eq!(mla.entries.len(), PREFILL_TOKENS);
}

fn tiny_config(kinds: [AttentionKind; TEST_LAYERS]) -> ModelConfig {
    let raw = flm_testkit::TinyModelSpec::default().config_json_string();
    let mut val: serde_json::Value = serde_json::from_str(&raw).expect("tiny config json");
    val["num_hidden_layers"] = serde_json::json!(TEST_LAYERS);
    val["num_experts"] = serde_json::json!(0);
    val["num_experts_per_tok"] = serde_json::json!(0);
    val["first_k_dense_replace"] = serde_json::json!(TEST_LAYERS);
    val["layer_group_size"] = serde_json::json!(1);
    let base = ModelConfig::from_json_str(&serde_json::to_string(&val).expect("serialize config"))
        .expect("parse tiny config");
    let mut spec = base.to_spec();
    spec.attn_cfgs = vec![
        AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(TEST_GQA_HEADS),
            kv_heads: HeadCount::new(TEST_GQA_HEADS),
            head_dim: TEST_GQA_HEAD_DIM,
            qkv_bias: false,
            qk_norm: None,
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: flm_common::GqaRopeMode::Rotary,
        }),
        AttentionSpec::Kda(KdaSpec {
            num_heads: HeadCount::new(TEST_KDA_HEADS),
            head_dim: TEST_KDA_HEAD_DIM,
            conv_kernel_size: TEST_KDA_CONV_KERNEL,
            conv_dim: TEST_KDA_CONV_DIM,
        }),
    ];
    for (layer, kind) in spec.layers.iter_mut().zip(kinds) {
        layer.attention = kind;
        layer.attn_cfg = CfgIdx::new(u16::from(kind == AttentionKind::Kda));
    }
    ModelConfig::from_spec(&spec)
}

fn prompt() -> Vec<u32> {
    (1..=SESSION_PROMPT_TOKENS)
        .map(|t| u32::try_from(t).expect("small token id"))
        .collect()
}

#[test]
fn session_shift_rejects_recurrent_layers_with_typed_error() {
    let device: Arc<dyn gpu_compute::ComputeDevice> =
        Arc::new(flm_ops::device::cpu::CpuDevice::new());
    let config = tiny_config([AttentionKind::Kda, AttentionKind::Gqa]);
    let model = build_seeded_random_model(device, &config, TEST_SEED);
    let mut state = SessionState::for_model(&model);
    state.force_cpu = true;
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    prefill(&model, &prompt(), &mut state, None, &mut logits).expect("CPU prefill");
    let before_history = state.token_history.clone();
    let result =
        shift_session_context_window(&mut state, &model, None, SESSION_KEEP, SESSION_DISCARD, &[]);
    assert_eq!(
        result,
        Err(ContextShiftError::RecurrentStateNotShiftable {
            n_keep: SESSION_KEEP
        })
    );
    assert_eq!(state.step, SESSION_PROMPT_TOKENS);
    assert_eq!(state.token_history, before_history);
}

#[test]
fn session_shift_rejects_history_that_disagrees_with_the_cache() {
    let device: Arc<dyn gpu_compute::ComputeDevice> =
        Arc::new(flm_ops::device::cpu::CpuDevice::new());
    let config = tiny_config([AttentionKind::Gqa, AttentionKind::Gqa]);
    let model = build_seeded_random_model(device, &config, TEST_SEED);
    let mut state = SessionState::for_model(&model);
    state.force_cpu = true;
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    prefill(&model, &prompt(), &mut state, None, &mut logits).expect("CPU prefill");
    state.token_history.truncate(SESSION_KEEP);
    let result =
        shift_session_context_window(&mut state, &model, None, SESSION_KEEP, SESSION_DISCARD, &[]);
    assert_eq!(
        result,
        Err(ContextShiftError::InconsistentLengths {
            step: SESSION_PROMPT_TOKENS,
            history_len: SESSION_KEEP,
            cache_len: SESSION_PROMPT_TOKENS,
        })
    );
}

/// After GPU decode the device holds KV the host shadow lacks. The session shift must read it
/// back first; the reference shifts an explicit device read-back on the CPU.
#[test]
fn session_shift_after_gpu_decode_uses_device_kv() {
    let device = detect_best_device().expect("compute device");
    let config = tiny_config([AttentionKind::Gqa, AttentionKind::Gqa]);
    let model = build_seeded_random_model(Arc::clone(&device), &config, TEST_SEED);
    let mut state = SessionState::for_model(&model);
    state.force_cpu = false;
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    prefill(&model, &prompt(), &mut state, None, &mut logits).expect("GPU prefill");
    for token in 0..SESSION_DECODE_TOKENS {
        let token = u32::try_from(token + 1).expect("small token id");
        decode_step(&model, token, &mut state, &mut logits).expect("GPU decode");
    }
    let cache_len = SESSION_PROMPT_TOKENS + SESSION_DECODE_TOKENS;
    assert_eq!(state.step, cache_len);

    let mut reference = state.model_state.clone();
    reference
        .sync_from_device_by_cache_len()
        .expect("read device KV for the reference");
    reference.detach_device();
    let mut gqa_refs = Vec::new();
    for (layer, cache) in model.layers.iter().zip(reference.layers.iter_mut()) {
        let (AttentionModule::Gqa(attn), LayerState::Gqa(cache)) = (&layer.attention, cache) else {
            panic!("test model must be GQA-only");
        };
        gqa_refs.push(GqaShiftLayer {
            cache,
            rope: KeyRope::for_style(attn.inv_freqs(), attn.rope_style),
        });
    }
    shift_context_window(
        None,
        &mut gqa_refs,
        &mut [],
        SESSION_KEEP,
        SESSION_DISCARD,
        &[],
    )
    .expect("reference CPU shift");
    drop(gqa_refs);

    let report = shift_session_context_window(
        &mut state,
        &model,
        Some(device.as_ref()),
        SESSION_KEEP,
        SESSION_DISCARD,
        &[],
    )
    .expect("session shift after GPU decode");
    assert_eq!(report.new_seq_len, cache_len - SESSION_DISCARD);
    assert_eq!(state.step, report.new_seq_len);
    assert_eq!(state.token_history.len(), report.new_seq_len);
    for (shifted, expected) in state.model_state.layers.iter().zip(&reference.layers) {
        let (LayerState::Gqa(shifted), LayerState::Gqa(expected)) = (shifted, expected) else {
            panic!("test model must be GQA-only");
        };
        assert_eq!(shifted.len(), expected.len());
        let diff = max_abs_diff(&shifted.unpack_k_f32(), &expected.unpack_k_f32());
        assert!(
            diff < F32_TOLERANCE,
            "session shift key diff {diff} vs device reference"
        );
    }
}
