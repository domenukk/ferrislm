// verification-level: V5
//! `GqaAttention` `RoPE` numerics against independent Hugging Face reference formulas.
//!
//! Every expected value is computed here from the `transformers` definitions
//! (`_compute_default_rope_parameters`, `_compute_proportional_rope_parameters`,
//! `apply_rotary_pos_emb` / `rotate_half`), never from the code under test:
//! - partial rotary (`head_dim = 256`, `partial_rotary_factor = 0.25`, `edge0-35b` geometry)
//!   rotates pairs `(i, i + 32)` of dims `[0, 64)`;
//! - Gemma 4 proportional `RoPE` rotates pairs `(i, i + 128)` with zero frequencies from pair 32;
//! - `YaRN` multiplies `cos` / `sin` by its attention factor;
//! - the record path (`record_qk_norm_and_rope`) matches the CPU forward pass on every device.
#![cfg(test)]

use std::{path::Path, sync::Arc};

use flm_common::{RopeScaling, RopeSpec, spec::RopeStyle};
use flm_model::{
    arch::ArchRegistry,
    modules::{
        ProjBindings, QuantProjBindings,
        gqa::{
            GqaAttention, GqaCacheBindings, GqaConfig, GqaKvCache, GqaNormBindings,
            GqaProjBindings, GqaProjections, GqaRecordBindings, GqaRecordKernels,
            GqaScratchBindings,
        },
        linear::QuantLinear,
    },
};
use flm_ops::{
    kernels::rope::{
        RopeLayout, RopeTable, compute_rope_inv_freq, rope_attention_scaling, rope_cpu_table,
    },
    registry::KernelRegistry,
};
use flm_testkit::gpu::{DEVICE_NAME_CPU, DEVICE_NAME_VULKAN, devices_under_test};
use gpu_compute::{CommandStream, ComputeDevice, TypedBuffer};

const HIDDEN: usize = 64;
const QUANT_GROUP: usize = 32;
const NIBBLES_PER_WORD: usize = 8;
const NUM_HEADS: usize = 2;
const NUM_KV_HEADS: usize = 2;
const HEAD_DIM_256: usize = 256;
const HEAD_DIM_128: usize = 128;
/// `int(256 * 0.25)`.
const EDGE0_35B_ROTARY_DIM: usize = 64;
const EDGE0_35B_THETA: f64 = 10_000_000.0;
const EDGE0_35B_PARTIAL_ROTARY_FACTOR: f64 = 0.25;
const GEMMA4_GLOBAL_THETA: f64 = 1_000_000.0;
const GEMMA4_PROPORTIONAL_FACTOR: f64 = 0.25;
const GEMMA4_V_NORM_EPS: f32 = 1e-6;
const THETA_10K: f64 = 10_000.0;
const HALF_ROTARY_FACTOR: f64 = 0.5;
/// `int(128 * 0.5)`.
const HALF_ROTARY_DIM_128: usize = 64;
const FULL_ROTARY_FACTOR: f64 = 1.0;
const UNIT_SCALING: f64 = 1.0;
const CPU_POS: usize = 37;
const GPU_POS: usize = 7;
const TABLE_TOLERANCE: f64 = 1e-7;
const CPU_TOLERANCE: f64 = 1e-5;
const GPU_TOLERANCE: f64 = 1e-4;
/// A wrong pairing moves some rotated value by at least this much.
const LAYOUT_BUG_MIN_ERROR: f64 = 0.1;
const DUMMY_BUFFER_LEN: usize = 16;
const YARN_PARAMS: RopeScaling = RopeScaling::Yarn {
    factor: 4.0,
    original_max_position_embeddings: 4096,
    beta_fast: 32.0,
    beta_slow: 1.0,
    truncate: true,
    attention_factor: 1.138_629_436_111_989,
};

/// Reference formulas and fixtures. Clippy's test relaxations apply to `#[cfg(test)]` modules,
/// not to free functions of an integration-test crate.
#[cfg(test)]
mod support {
    use super::*;

    pub(super) fn to_f64(value: usize) -> f64 {
        f64::from(u32::try_from(value).expect("test dimension fits u32"))
    }

    /// HF `_compute_default_rope_parameters`: `1 / base^(arange(0, dim, 2) / dim)`.
    pub(super) fn hf_default_inv_freq(dim: usize, base: f64) -> Vec<f64> {
        (0..dim)
            .step_by(2)
            .map(|i| 1.0 / base.powf(to_f64(i) / to_f64(dim)))
            .collect()
    }

    /// HF `_compute_proportional_rope_parameters`: `rope_angles = int(factor * head_dim // 2)`
    /// frequencies `base^(-2k / head_dim)`, zero-padded to `head_dim / 2`.
    pub(super) fn hf_proportional_inv_freq(head_dim: usize, factor: f64, base: f64) -> Vec<f64> {
        let rope_angles = (factor * to_f64(head_dim) / 2.0).floor();
        (0..head_dim.div_euclid(2))
            .map(|k| {
                let k = to_f64(k);
                if k < rope_angles {
                    1.0 / base.powf(2.0 * k / to_f64(head_dim))
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// HF `apply_rotary_pos_emb` for one token of `[heads, head_dim]`: `emb = cat(freqs, freqs)`,
    /// `x_rot * cos + rotate_half(x_rot) * sin` on the first `2 * inv_freq.len()` dims (the rest
    /// passes through), with `cos` / `sin` scaled by `attention_scaling`.
    pub(super) fn hf_rope_neox(
        x: &[f32],
        head_dim: usize,
        inv_freq: &[f64],
        pos: usize,
        attention_scaling: f64,
    ) -> Vec<f64> {
        let half = inv_freq.len();
        let mut out: Vec<f64> = x.iter().copied().map(f64::from).collect();
        for head in out.chunks_exact_mut(head_dim) {
            let x_rot = head[..2 * half].to_vec();
            for (j, value) in head.iter_mut().take(2 * half).enumerate() {
                let (freq, rotate_half) = if j < half {
                    (inv_freq[j], -x_rot[j + half])
                } else {
                    (inv_freq[j - half], x_rot[j - half])
                };
                let (sin, cos) = (to_f64(pos) * freq).sin_cos();
                *value = (x_rot[j] * cos + rotate_half * sin) * attention_scaling;
            }
        }
        out
    }

    pub(super) fn widen(values: &[f32]) -> Vec<f64> {
        values.iter().copied().map(f64::from).collect()
    }

    pub(super) fn max_abs_diff(actual: &[f32], expected: &[f64]) -> f64 {
        assert_eq!(actual.len(), expected.len());
        actual
            .iter()
            .zip(expected)
            .map(|(&a, &e)| (f64::from(a) - e).abs())
            .fold(0.0, f64::max)
    }

    pub(super) fn test_vector(len: usize, freq: f32, phase: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                f32::from(u16::try_from(i).expect("u16"))
                    .mul_add(freq, phase)
                    .sin()
            })
            .collect()
    }

    pub(super) fn zero_proj(in_features: usize, out_features: usize) -> QuantLinear {
        let groups = (out_features * in_features).div_euclid(QUANT_GROUP);
        QuantLinear::new(
            in_features,
            out_features,
            QUANT_GROUP,
            vec![0; (out_features * in_features).div_euclid(NIBBLES_PER_WORD)],
            vec![half::bf16::ONE; groups],
            vec![half::bf16::ZERO; groups],
        )
    }

    pub(super) const fn gqa_config(
        head_dim: usize,
        style: RopeStyle,
        theta: f64,
        factor: f64,
    ) -> GqaConfig {
        GqaConfig {
            num_heads: NUM_HEADS,
            num_kv_heads: NUM_KV_HEADS,
            head_dim,
            softcap: 0.0,
            sliding_window: 0,
            rope_theta: theta,
            rope_style: style,
            attn_output_gate: false,
            partial_rotary_factor: factor,
        }
    }

    pub(super) const fn rope_spec(
        style: RopeStyle,
        theta: f64,
        factor: f64,
        scaling: RopeScaling,
    ) -> RopeSpec {
        RopeSpec {
            theta,
            style,
            partial_rotary_factor: factor,
            scaling,
        }
    }

    /// A layer whose projections are zero, so `k = k_bias` exactly before `RoPE`.
    pub(super) fn gqa_with_k_bias(cfg: GqaConfig, k_bias: &[f32]) -> GqaAttention {
        let projections = GqaProjections {
            q_proj: zero_proj(HIDDEN, cfg.num_heads * cfg.head_dim),
            k_proj: zero_proj(HIDDEN, cfg.num_kv_heads * cfg.head_dim),
            v_proj: zero_proj(HIDDEN, cfg.num_kv_heads * cfg.head_dim),
            o_proj: zero_proj(cfg.num_heads * cfg.head_dim, HIDDEN),
            q_norm: None,
            k_norm: None,
        };
        GqaAttention::new(cfg, projections).with_qkv_biases(None, Some(k_bias.to_vec()), None)
    }

    /// Run the CPU decode forward pass at `pos` and return the rotated key it cached.
    pub(super) fn cpu_rotated_key(gqa: &GqaAttention, pos: usize) -> Vec<f32> {
        let mut cache = GqaKvCache::new(gqa.num_kv_heads, gqa.head_dim);
        let mut out = vec![0.0; HIDDEN];
        gqa.try_forward(&[0.0; HIDDEN], pos, &mut cache, &mut out)
            .expect("forward");
        cache.unpack_k_f32()
    }

    pub(super) fn key_bias(head_dim: usize) -> Vec<f32> {
        test_vector(NUM_KV_HEADS * head_dim, 0.37, 0.1)
    }

    /// Record `RoPE` for `gqa` on `device` and return the rotated `(q, k)`.
    pub(super) fn record_rope(
        device: &Arc<dyn ComputeDevice>,
        gqa: &GqaAttention,
        q: &[f32],
        k: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let registry = KernelRegistry::new(Arc::clone(device)).expect("registry");
        let q_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), q).expect("q");
        let k_buf = TypedBuffer::<f32>::storage_from(device.as_ref(), k).expect("k");
        let dummy_float =
            TypedBuffer::<f32>::storage(device.as_ref(), DUMMY_BUFFER_LEN).expect("f32");
        let dummy_indices =
            TypedBuffer::<u32>::storage(device.as_ref(), DUMMY_BUFFER_LEN).expect("u32");
        let dummy_proj = ProjBindings::base(QuantProjBindings::separate_f32(
            &dummy_indices,
            &dummy_float,
            &dummy_float,
        ));
        let bindings = GqaRecordBindings {
            in_x: &dummy_float,
            out_y: &dummy_float,
            proj: GqaProjBindings {
                q: dummy_proj,
                k: dummy_proj,
                v: dummy_proj,
                o: dummy_proj,
            },
            scratch: GqaScratchBindings {
                q: &q_buf,
                k: &k_buf,
                v: &dummy_float,
                attn_out: &dummy_float,
            },
            cache: GqaCacheBindings {
                kv_cache: &dummy_float,
                k_slice: &dummy_float,
                v_slice: &dummy_float,
            },
            norm: GqaNormBindings::default(),
            lora_scratch: None,
        };
        let kernels = GqaRecordKernels::from_registry(&registry, gqa.rope_style);
        let mut cmd = CommandStream::new(Arc::clone(device));
        cmd.begin().expect("begin");
        gqa.record_qk_norm_and_rope(&mut cmd, &kernels, &bindings, GPU_POS)
            .expect("record rope");
        cmd.submit_async().expect("submit");
        cmd.wait().expect("wait");
        (q_buf.read().expect("read q"), k_buf.read().expect("read k"))
    }
}

use support::{
    cpu_rotated_key, gqa_config, gqa_with_k_bias, hf_default_inv_freq, hf_proportional_inv_freq,
    hf_rope_neox, key_bias, max_abs_diff, record_rope, rope_spec, test_vector, widen,
};

#[test]
fn test_partial_rotary_head_dim_256_matches_hf_rotate_half() {
    let k_bias = key_bias(HEAD_DIM_256);
    let cfg = gqa_config(
        HEAD_DIM_256,
        RopeStyle::Neox,
        EDGE0_35B_THETA,
        EDGE0_35B_PARTIAL_ROTARY_FACTOR,
    );
    let rope = rope_spec(
        RopeStyle::Neox,
        EDGE0_35B_THETA,
        EDGE0_35B_PARTIAL_ROTARY_FACTOR,
        RopeScaling::None,
    );
    let hf_inv_freq = hf_default_inv_freq(EDGE0_35B_ROTARY_DIM, EDGE0_35B_THETA);
    let expected = hf_rope_neox(&k_bias, HEAD_DIM_256, &hf_inv_freq, CPU_POS, UNIT_SCALING);

    for gqa in [
        gqa_with_k_bias(cfg, &k_bias),
        gqa_with_k_bias(cfg, &k_bias).with_rope_spec(&rope),
    ] {
        assert_eq!(gqa.rotary_dim(), EDGE0_35B_ROTARY_DIM);
        let table_err = max_abs_diff(gqa.inv_freqs(), &hf_inv_freq);
        assert!(
            table_err < TABLE_TOLERANCE,
            "inv_freq max error {table_err}"
        );
        let err = max_abs_diff(&cpu_rotated_key(&gqa, CPU_POS), &expected);
        assert!(err < CPU_TOLERANCE, "partial rotary max error {err}");
    }

    // The previous `with_rope_spec` padded the table to head_dim / 2, which pairs (i, i + 128):
    // that layout must be far from HF, proving this test discriminates.
    let mut padded = gqa_with_k_bias(cfg, &k_bias).inv_freqs().to_vec();
    padded.resize(HEAD_DIM_256.div_euclid(2), 0.0);
    let mut old_layout = k_bias;
    rope_cpu_table(
        &mut old_layout,
        (1, NUM_KV_HEADS, HEAD_DIM_256),
        CPU_POS,
        RopeLayout::NeoX,
        RopeTable {
            inv_freq: &padded,
            attention_scaling: 1.0,
        },
    );
    let old_err = max_abs_diff(&old_layout, &expected);
    assert!(
        old_err > LAYOUT_BUG_MIN_ERROR,
        "padded layout error {old_err}"
    );
}

#[test]
fn test_full_rotary_head_dim_128_matches_hf() {
    let k_bias = key_bias(HEAD_DIM_128);
    let gqa = gqa_with_k_bias(
        gqa_config(HEAD_DIM_128, RopeStyle::Neox, THETA_10K, FULL_ROTARY_FACTOR),
        &k_bias,
    );
    let expected = hf_rope_neox(
        &k_bias,
        HEAD_DIM_128,
        &hf_default_inv_freq(HEAD_DIM_128, THETA_10K),
        CPU_POS,
        UNIT_SCALING,
    );
    let err = max_abs_diff(&cpu_rotated_key(&gqa, CPU_POS), &expected);
    assert!(err < CPU_TOLERANCE, "full rotary max error {err}");
}

#[test]
fn test_new_and_with_rope_spec_agree_on_interleaved_partial_rotary() {
    let cfg = gqa_config(
        HEAD_DIM_128,
        RopeStyle::Interleaved,
        THETA_10K,
        HALF_ROTARY_FACTOR,
    );
    let rope = rope_spec(
        RopeStyle::Interleaved,
        THETA_10K,
        HALF_ROTARY_FACTOR,
        RopeScaling::None,
    );
    let k_bias = key_bias(HEAD_DIM_128);
    let from_new = gqa_with_k_bias(cfg, &k_bias);
    let from_spec = gqa_with_k_bias(cfg, &k_bias).with_rope_spec(&rope);
    assert_eq!(from_new.rotary_dim(), HALF_ROTARY_DIM_128);
    assert_eq!(from_new.inv_freqs(), from_spec.inv_freqs());
    let table_err = max_abs_diff(
        from_spec.inv_freqs(),
        &hf_default_inv_freq(HALF_ROTARY_DIM_128, THETA_10K),
    );
    assert!(
        table_err < TABLE_TOLERANCE,
        "inv_freq max error {table_err}"
    );
    let diff = max_abs_diff(
        &cpu_rotated_key(&from_spec, CPU_POS),
        &widen(&cpu_rotated_key(&from_new, CPU_POS)),
    );
    assert!(
        diff < f64::from(f32::EPSILON),
        "new vs with_rope_spec {diff}"
    );
}

#[test]
fn test_gemma4_proportional_rope_matches_hf() {
    let k_bias = key_bias(HEAD_DIM_256);
    let gqa = gqa_with_k_bias(
        gqa_config(
            HEAD_DIM_256,
            RopeStyle::Neox,
            GEMMA4_GLOBAL_THETA,
            FULL_ROTARY_FACTOR,
        ),
        &k_bias,
    )
    .with_gemma4_options(GEMMA4_V_NORM_EPS, Some(GEMMA4_PROPORTIONAL_FACTOR));
    let hf_inv_freq = hf_proportional_inv_freq(
        HEAD_DIM_256,
        GEMMA4_PROPORTIONAL_FACTOR,
        GEMMA4_GLOBAL_THETA,
    );
    let table_err = max_abs_diff(gqa.inv_freqs(), &hf_inv_freq);
    assert!(
        table_err < TABLE_TOLERANCE,
        "proportional inv_freq max error {table_err}"
    );
    let expected = hf_rope_neox(&k_bias, HEAD_DIM_256, &hf_inv_freq, CPU_POS, UNIT_SCALING);
    let err = max_abs_diff(&cpu_rotated_key(&gqa, CPU_POS), &expected);
    assert!(err < CPU_TOLERANCE, "proportional rotary max error {err}");
}

#[test]
fn test_yarn_attention_scaling_is_applied_to_cos_and_sin() {
    let k_bias = key_bias(HEAD_DIM_128);
    let gqa = gqa_with_k_bias(
        gqa_config(HEAD_DIM_128, RopeStyle::Neox, THETA_10K, FULL_ROTARY_FACTOR),
        &k_bias,
    )
    .with_rope_spec(&rope_spec(
        RopeStyle::Neox,
        THETA_10K,
        FULL_ROTARY_FACTOR,
        YARN_PARAMS,
    ));
    let scaling = YARN_PARAMS.attention_scaling();
    assert!((f64::from(gqa.rope_attention_scaling()) - scaling).abs() < TABLE_TOLERANCE);
    // The YaRN table itself is checked against the HF formula in flm-ops
    // (`test_rope_hf_reference.rs`); here the layer must rotate with it and scale cos / sin.
    let table = widen(&compute_rope_inv_freq(
        HEAD_DIM_128,
        THETA_10K,
        &YARN_PARAMS,
    ));
    let expected = hf_rope_neox(&k_bias, HEAD_DIM_128, &table, CPU_POS, scaling);
    let err = max_abs_diff(&cpu_rotated_key(&gqa, CPU_POS), &expected);
    assert!(err < CPU_TOLERANCE, "yarn max error {err}");
}

const EDGE0_35B_FALLBACK_CONFIG_JSON: &str = r#"{
    "architectures": ["Qwen3_5MoeForConditionalGeneration"],
    "model_type": "qwen3_5_moe",
    "text_config": {
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "vocab_size": 248320,
        "max_position_embeddings": 262144,
        "intermediate_size": 6144,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "full_attention_interval": 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25
        }
    }
}"#;

#[test]
fn test_edge0_35b_config_resolves_theta_1e7_and_partial_factor_0_25() {
    let config_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-35b/config.json");
    let raw_json = if config_path.exists() {
        std::fs::read_to_string(&config_path).expect("edge0-35b config")
    } else {
        EDGE0_35B_FALLBACK_CONFIG_JSON.to_owned()
    };
    let config: serde_json::Value = serde_json::from_str(&raw_json).expect("config json");
    let spec = ArchRegistry::resolve(None, &config)
        .expect("resolve edge0-35b")
        .spec(&config)
        .expect("edge0-35b spec");
    assert!((spec.rope.theta - EDGE0_35B_THETA).abs() < f64::EPSILON);
    assert!(
        (spec.rope.partial_rotary_factor - EDGE0_35B_PARTIAL_ROTARY_FACTOR).abs() < f64::EPSILON
    );
    assert_eq!(spec.rope.scaling, RopeScaling::None);
}

/// One `record_qk_norm_and_rope` scenario.
struct RecordCase {
    name: &'static str,
    head_dim: usize,
    factor: f64,
    scaling: RopeScaling,
    /// HF reference table; `None` reuses the layer's (flm-ops-verified) scaled table.
    hf_rotary_dim: Option<usize>,
}

#[test]
fn test_record_rope_matches_cpu_forward_and_hf_partial_full_and_yarn() {
    let cases = [
        RecordCase {
            name: "partial 0.25 head_dim 256",
            head_dim: HEAD_DIM_256,
            factor: EDGE0_35B_PARTIAL_ROTARY_FACTOR,
            scaling: RopeScaling::None,
            hf_rotary_dim: Some(EDGE0_35B_ROTARY_DIM),
        },
        RecordCase {
            name: "full head_dim 256 (128 pairs)",
            head_dim: HEAD_DIM_256,
            factor: FULL_ROTARY_FACTOR,
            scaling: RopeScaling::None,
            hf_rotary_dim: Some(HEAD_DIM_256),
        },
        RecordCase {
            name: "yarn full head_dim 128",
            head_dim: HEAD_DIM_128,
            factor: FULL_ROTARY_FACTOR,
            scaling: YARN_PARAMS,
            hf_rotary_dim: None,
        },
    ];
    let devices = devices_under_test();
    if !devices.iter().any(|d| d.name == DEVICE_NAME_VULKAN) {
        eprintln!("no Vulkan device: record-path RoPE checked on the CPU reference device only");
    }
    for case in &cases {
        let k_init = key_bias(case.head_dim);
        let gqa = gqa_with_k_bias(
            gqa_config(case.head_dim, RopeStyle::Neox, EDGE0_35B_THETA, case.factor),
            &k_init,
        )
        .with_rope_spec(&rope_spec(
            RopeStyle::Neox,
            EDGE0_35B_THETA,
            case.factor,
            case.scaling.clone(),
        ));
        let q_init = test_vector(NUM_HEADS * case.head_dim, 0.037, 0.2);
        let table = case.hf_rotary_dim.map_or_else(
            || widen(gqa.inv_freqs()),
            |dim| hf_default_inv_freq(dim, EDGE0_35B_THETA),
        );
        let scaling = f64::from(rope_attention_scaling(&case.scaling));
        let q_hf = hf_rope_neox(&q_init, case.head_dim, &table, GPU_POS, scaling);
        let k_hf = hf_rope_neox(&k_init, case.head_dim, &table, GPU_POS, scaling);
        let k_cpu_forward = widen(&cpu_rotated_key(&gqa, GPU_POS));

        for device in &devices {
            // The CPU reference device cannot read the table binding and recomputes an unscaled
            // standard table from theta, so scaled tables are checked on GPU backends only.
            if device.name == DEVICE_NAME_CPU && case.scaling != RopeScaling::None {
                continue;
            }
            let (q_dev, k_dev) = record_rope(&device.device, &gqa, &q_init, &k_init);
            let q_err = max_abs_diff(&q_dev, &q_hf);
            let k_err = max_abs_diff(&k_dev, &k_hf);
            let parity = max_abs_diff(&k_dev, &k_cpu_forward);
            let label = format!("{} / {}", device.name, case.name);
            assert!(q_err < GPU_TOLERANCE, "{label}: q vs HF max error {q_err}");
            assert!(k_err < GPU_TOLERANCE, "{label}: k vs HF max error {k_err}");
            assert!(
                parity < GPU_TOLERANCE,
                "{label}: k vs CPU forward max error {parity}"
            );
        }
    }
}
