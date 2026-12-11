// verification-level: V5
//! `RoPE` inverse-frequency tables and table-driven rotation against independent Hugging Face
//! reference formulas (`transformers/modeling_rope_utils.py`), plus GPU / CPU parity of the
//! table-driven kernel for spans wider than one workgroup.
#![cfg(test)]

use std::sync::Arc;

use flm_common::Shape;
use flm_ops::{
    kernels::rope::{
        Llama3Params, RopeLayout, RopeTable, YarnParams, compile_rope_table_kernel,
        compute_inv_freq_linear, compute_inv_freq_llama3, compute_inv_freq_standard,
        compute_inv_freq_yarn, rope_cpu_table, rope_table_gpu,
    },
    tensor::GpuTensor,
};
use gpu_compute::ComputeDevice;

const THETA_10K: f64 = 10_000.0;
const THETA_500K: f64 = 500_000.0;
const THETA_1M: f64 = 1_000_000.0;
const THETA_10M: f64 = 10_000_000.0;
const ROTARY_DIMS: [usize; 3] = [32, 64, 128];
/// Tables are rounded to `f32` once; compare relative to the value.
const TABLE_REL_TOLERANCE: f64 = 1e-6;
const ROTATION_TOLERANCE: f64 = 1e-5;
const GPU_TOLERANCE: f64 = 1e-4;
const LINEAR_FACTOR: f64 = 2.0;
const LLAMA3_PARAMS: Llama3Params = Llama3Params {
    factor: 8.0,
    low_freq_factor: 1.0,
    high_freq_factor: 4.0,
    original_max_position_embeddings: 8192,
};
const YARN_TRUNCATED: YarnParams = YarnParams {
    factor: 4.0,
    original_max_position_embeddings: 4096,
    beta_fast: 32.0,
    beta_slow: 1.0,
    truncate: true,
};
const YARN_UNTRUNCATED: YarnParams = YarnParams {
    factor: 40.0,
    original_max_position_embeddings: 4096,
    beta_fast: 32.0,
    beta_slow: 1.0,
    truncate: false,
};
const YARN_ATTENTION_FACTOR: f32 = 1.138_629_4;
const NUM_HEADS: usize = 3;
const POS: usize = 11;
const HEAD_DIM_256: usize = 256;
const HEAD_DIM_512: usize = 512;
const PARTIAL_ROTARY_DIM: usize = 64;
const MLA_ROPE_DIM: usize = 64;
const MLA_HEAD_STRIDE: usize = 192;

/// HF reference formulas. Clippy's test relaxations apply to `#[cfg(test)]` modules, not to
/// free functions of an integration-test crate.
#[cfg(test)]
mod hf {
    use std::f64::consts::PI;

    use super::{Llama3Params, YarnParams};

    /// HF `singularity` guard of `linear_ramp_factor`.
    const RAMP_SINGULARITY: f64 = 0.001;

    pub(super) fn to_f64(value: usize) -> f64 {
        f64::from(u32::try_from(value).expect("test dimension fits u32"))
    }

    /// `pos_freqs = base ** (arange(0, dim, 2) / dim)`.
    fn pos_freqs(dim: usize, base: f64) -> Vec<f64> {
        (0..dim)
            .step_by(2)
            .map(|i| base.powf(to_f64(i) / to_f64(dim)))
            .collect()
    }

    /// `_compute_default_rope_parameters`.
    pub(super) fn default_inv_freq(dim: usize, base: f64) -> Vec<f64> {
        pos_freqs(dim, base).into_iter().map(|p| 1.0 / p).collect()
    }

    /// `_compute_linear_scaling_rope_parameters`: `inv_freq /= factor`.
    pub(super) fn linear_inv_freq(dim: usize, base: f64, factor: f64) -> Vec<f64> {
        default_inv_freq(dim, base)
            .into_iter()
            .map(|f| f / factor)
            .collect()
    }

    /// `_compute_llama3_parameters`, transcribed with its `torch.where` masks.
    pub(super) fn llama3_inv_freq(dim: usize, base: f64, p: &Llama3Params) -> Vec<f64> {
        let old_context_len = to_f64(p.original_max_position_embeddings);
        let low_freq_wavelen = old_context_len / p.low_freq_factor;
        let high_freq_wavelen = old_context_len / p.high_freq_factor;
        default_inv_freq(dim, base)
            .into_iter()
            .map(|inv_freq| {
                let wavelen = 2.0 * PI / inv_freq;
                let inv_freq_llama = if wavelen > low_freq_wavelen {
                    inv_freq / p.factor
                } else {
                    inv_freq
                };
                let smooth_factor = (old_context_len / wavelen - p.low_freq_factor)
                    / (p.high_freq_factor - p.low_freq_factor);
                let smoothed = (1.0 - smooth_factor) * inv_freq_llama / p.factor
                    + smooth_factor * inv_freq_llama;
                let is_medium = wavelen >= high_freq_wavelen && wavelen <= low_freq_wavelen;
                if is_medium { smoothed } else { inv_freq_llama }
            })
            .collect()
    }

    fn find_correction_dim(num_rotations: f64, dim: usize, base: f64, max_pos: usize) -> f64 {
        (to_f64(dim) * (to_f64(max_pos) / (num_rotations * 2.0 * PI)).ln()) / (2.0 * base.ln())
    }

    /// `_compute_yarn_parameters` inverse frequencies.
    pub(super) fn yarn_inv_freq(dim: usize, base: f64, p: &YarnParams) -> Vec<f64> {
        let max_pos = p.original_max_position_embeddings;
        let mut low = find_correction_dim(p.beta_fast, dim, base, max_pos);
        let mut high = find_correction_dim(p.beta_slow, dim, base, max_pos);
        if p.truncate {
            low = low.floor();
            high = high.ceil();
        }
        let low = low.max(0.0);
        let mut high = high.min(to_f64(dim) - 1.0);
        if (low - high).abs() < f64::MIN_POSITIVE {
            high += RAMP_SINGULARITY;
        }
        pos_freqs(dim, base)
            .into_iter()
            .enumerate()
            .map(|(i, pos_freq)| {
                let extrapolation = 1.0 / pos_freq;
                let interpolation = 1.0 / (p.factor * pos_freq);
                let ramp = ((to_f64(i) - low) / (high - low)).clamp(0.0, 1.0);
                let extrapolation_factor = 1.0 - ramp;
                interpolation * (1.0 - extrapolation_factor) + extrapolation * extrapolation_factor
            })
            .collect()
    }

    /// `apply_rotary_pos_emb` with `rotate_half` on the first `2 * inv_freq.len()` dims of every
    /// head, `cos` / `sin` scaled by `attention_scaling`.
    pub(super) fn rope_neox(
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

    pub(super) fn assert_table_close(actual: &[f32], expected: &[f64], what: &str) {
        assert_eq!(actual.len(), expected.len(), "{what}: table length");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            let rel = (f64::from(a) - e).abs() / e.abs().max(f64::MIN_POSITIVE);
            assert!(
                rel < super::TABLE_REL_TOLERANCE,
                "{what}[{i}]: {a} vs HF {e} (rel {rel})"
            );
        }
    }

    pub(super) fn max_abs_diff(actual: &[f32], expected: &[f64]) -> f64 {
        assert_eq!(actual.len(), expected.len());
        actual
            .iter()
            .zip(expected)
            .map(|(&a, &e)| (f64::from(a) - e).abs())
            .fold(0.0, f64::max)
    }

    pub(super) fn test_vector(len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                f32::from(u16::try_from(i).expect("u16"))
                    .mul_add(0.29, 0.4)
                    .sin()
            })
            .collect()
    }
}

#[test]
fn test_standard_and_linear_tables_match_hf() {
    for dim in ROTARY_DIMS {
        for theta in [THETA_10K, THETA_500K, THETA_10M] {
            hf::assert_table_close(
                &compute_inv_freq_standard(dim, theta),
                &hf::default_inv_freq(dim, theta),
                "default",
            );
            hf::assert_table_close(
                &compute_inv_freq_linear(dim, theta, LINEAR_FACTOR),
                &hf::linear_inv_freq(dim, theta, LINEAR_FACTOR),
                "linear",
            );
        }
    }
}

#[test]
fn test_llama3_table_matches_hf() {
    for dim in ROTARY_DIMS {
        hf::assert_table_close(
            &compute_inv_freq_llama3(dim, THETA_500K, &LLAMA3_PARAMS),
            &hf::llama3_inv_freq(dim, THETA_500K, &LLAMA3_PARAMS),
            "llama3",
        );
    }
}

#[test]
fn test_yarn_table_matches_hf_with_and_without_truncation() {
    for dim in ROTARY_DIMS {
        for (params, theta) in [(YARN_TRUNCATED, THETA_10K), (YARN_UNTRUNCATED, THETA_1M)] {
            hf::assert_table_close(
                &compute_inv_freq_yarn(dim, theta, &params),
                &hf::yarn_inv_freq(dim, theta, &params),
                "yarn",
            );
        }
    }
}

#[test]
fn test_partial_table_rotation_matches_hf_rotate_half_with_attention_scaling() {
    let table = compute_inv_freq_standard(PARTIAL_ROTARY_DIM, THETA_10M);
    let mut x = hf::test_vector(NUM_HEADS * HEAD_DIM_256);
    let expected = hf::rope_neox(
        &x,
        HEAD_DIM_256,
        &hf::default_inv_freq(PARTIAL_ROTARY_DIM, THETA_10M),
        POS,
        f64::from(YARN_ATTENTION_FACTOR),
    );
    rope_cpu_table(
        &mut x,
        (1, NUM_HEADS, HEAD_DIM_256),
        POS,
        RopeLayout::NeoX,
        RopeTable {
            inv_freq: &table,
            attention_scaling: YARN_ATTENTION_FACTOR,
        },
    );
    let err = hf::max_abs_diff(&x, &expected);
    assert!(err < ROTATION_TOLERANCE, "partial rotation max error {err}");
}

/// `(name, head_dim, layout, table, attention_scaling)` of one GPU parity scenario.
type GpuCase = (&'static str, usize, RopeLayout, Vec<f32>, f32);

#[test]
fn test_table_kernel_matches_cpu_reference_beyond_one_workgroup() {
    let Ok(ctx) = gpu_compute::vulkan::Context::new() else {
        eprintln!("no Vulkan device: table-driven RoPE kernel parity skipped");
        return;
    };
    let device: Arc<dyn ComputeDevice> = Arc::new(ctx);
    let cases: [GpuCase; 4] = [
        (
            "neox full head_dim 512 (256 pairs)",
            HEAD_DIM_512,
            RopeLayout::NeoX,
            compute_inv_freq_standard(HEAD_DIM_512, THETA_1M),
            1.0,
        ),
        (
            "neox partial 64 of head_dim 256",
            HEAD_DIM_256,
            RopeLayout::NeoX,
            compute_inv_freq_standard(PARTIAL_ROTARY_DIM, THETA_10M),
            1.0,
        ),
        (
            "neox yarn head_dim 256 (128 pairs)",
            HEAD_DIM_256,
            RopeLayout::NeoX,
            compute_inv_freq_yarn(HEAD_DIM_256, THETA_10K, &YARN_TRUNCATED),
            YARN_ATTENTION_FACTOR,
        ),
        (
            "interleaved MLA tail 64 of 192",
            MLA_HEAD_STRIDE,
            RopeLayout::Interleaved,
            compute_inv_freq_standard(MLA_ROPE_DIM, THETA_10K),
            1.0,
        ),
    ];
    for (name, head_dim, layout, table, scaling) in cases {
        let x = hf::test_vector(NUM_HEADS * head_dim);
        let mut expected = x.clone();
        rope_cpu_table(
            &mut expected,
            (1, NUM_HEADS, head_dim),
            POS,
            layout,
            RopeTable {
                inv_freq: &table,
                attention_scaling: scaling,
            },
        );
        let kernel = compile_rope_table_kernel(device.as_ref(), flm_common::DType::F32, layout)
            .expect("compile table kernel");
        let x_gpu =
            GpuTensor::from_f32(Arc::clone(&device), Shape::from([x.len()]), &x).expect("upload x");
        let table_gpu =
            GpuTensor::from_f32(Arc::clone(&device), Shape::from([table.len()]), &table)
                .expect("upload table");
        rope_table_gpu(
            kernel.as_ref(),
            &x_gpu,
            &table_gpu,
            (1, NUM_HEADS, head_dim),
            POS,
            (0.0, scaling),
        )
        .expect("dispatch table kernel");
        let actual = x_gpu.read_f32().expect("read x");
        let expected_f64: Vec<f64> = expected.iter().copied().map(f64::from).collect();
        let err = hf::max_abs_diff(&actual, &expected_f64);
        assert!(err < GPU_TOLERANCE, "{name}: GPU vs CPU max error {err}");
    }
}
