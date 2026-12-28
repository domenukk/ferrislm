//! Tests of the fused and grouped `KDA` tensor layouts written by `llama.cpp`.

use std::sync::Arc;

use fast_rands::RomuDuoJrRand;
use flm_common::Result;
use flm_quant::hadamard_prism::{
    META_PRISM_HADAMARD_AXIS, META_PRISM_HADAMARD_BLOCK_SIZE, META_PRISM_HADAMARD_GDN_V_GROUPED,
    META_PRISM_HADAMARD_SIGN_MODE, META_PRISM_HADAMARD_SIGN_VALUES,
    META_PRISM_HADAMARD_SIGN_WIDTHS, META_PRISM_HADAMARD_TRANSFORM, META_PRISM_HADAMARD_VERSION,
    META_PRISM_HADAMARD_WEIGHT_NAMES, PRISM_AXIS_INPUT_LAST_DIM, PRISM_SIGN_MODE_EXPLICIT_POST,
    PRISM_TRANSFORM_NORMALIZED_SYLVESTER, PrismHadamardMetadata,
};
use flm_safetensors::GGUF_DEFAULT_ALIGNMENT;
use gpu_compute::ComputeDevice;

use super::{
    config::build_gguf_model_spec,
    kda::{
        SplitQkv, ValueHeadOrder, convert_gguf_kda_a_log, group_tiled_heads, load_gguf_kda,
        repeat_blocks, split_qkv,
    },
    transcode_tests::unit_f32,
    *,
};
use crate::{
    KdaAttention,
    modules::kda::{KdaConvState, KdaRecurrentState},
};

const ARCH: &str = "qwen35";
const KEY_HEADS: usize = 2;
const HEAD_DIM: usize = 32;
const CONV_KERNEL: usize = 4;

#[test]
fn test_convert_gguf_kda_a_log_inverts_neg_exp_and_rejects_non_negative() -> Result<()> {
    let raw_neg_exp = vec![-(-3.203_125_f32).exp(), -4.5_f32.exp()];
    let converted = convert_gguf_kda_a_log("blk.0.ssm_a", raw_neg_exp)?;
    let expected = [-3.203_125_f32, 4.5_f32];
    for (&got, &want) in converted.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-5_f32, "got={got} want={want}");
    }

    let passthrough = convert_gguf_kda_a_log("blk.1.kda_a_log", vec![-2.0_f32, 1.5_f32])?;
    assert_eq!(passthrough, vec![-2.0_f32, 1.5_f32]);

    for bad in [0.0_f32, 0.25_f32, f32::NAN, f32::NEG_INFINITY] {
        let res = convert_gguf_kda_a_log("blk.0.ssm_a", vec![-0.5_f32, bad]);
        assert!(
            matches!(res, Err(Error::Tensor(_))),
            "expected Error::Tensor for non-negative/non-finite ssm_a element {bad}"
        );
    }
    Ok(())
}

#[test]
fn split_qkv_tiles_query_and_key_heads_for_tiled_value_heads() -> Result<()> {
    // Two key heads, six value heads, two rows per head: `q0 q1 k0 k1 v0..v5`.
    let rows: Vec<u16> = vec![
        10, 11, 20, 21, 30, 31, 40, 41, 100, 101, 110, 111, 120, 121, 130, 131, 140, 141, 150, 151,
    ];
    let split = split_qkv(
        "blk.0.attn_qkv.weight",
        &rows,
        rows.len(),
        (6, 2),
        ValueHeadOrder::Tiled,
    )?;
    assert_eq!(
        split,
        SplitQkv {
            q: vec![10, 11, 20, 21, 10, 11, 20, 21, 10, 11, 20, 21],
            k: vec![30, 31, 40, 41, 30, 31, 40, 41, 30, 31, 40, 41],
            v: vec![100, 101, 110, 111, 120, 121, 130, 131, 140, 141, 150, 151],
        }
    );
    Ok(())
}

#[test]
fn split_qkv_groups_value_heads_with_their_key_head() -> Result<()> {
    let rows: Vec<u16> = vec![
        10, 11, 20, 21, 30, 31, 40, 41, 100, 101, 110, 111, 120, 121, 130, 131, 140, 141, 150, 151,
    ];
    let split = split_qkv(
        "blk.0.attn_qkv.weight",
        &rows,
        rows.len(),
        (6, 2),
        ValueHeadOrder::Grouped,
    )?;
    // Tiled value heads 0, 2, 4 belong to key head 0 and 1, 3, 5 to key head 1.
    assert_eq!(
        split,
        SplitQkv {
            q: vec![10, 11, 10, 11, 10, 11, 20, 21, 20, 21, 20, 21],
            k: vec![30, 31, 30, 31, 30, 31, 40, 41, 40, 41, 40, 41],
            v: vec![100, 101, 120, 121, 140, 141, 110, 111, 130, 131, 150, 151],
        }
    );
    Ok(())
}

#[test]
fn per_head_scalars_are_repeated_in_place() {
    assert_eq!(repeat_blocks(&[1_u16, 2, 3], 1, 2), vec![1, 1, 2, 2, 3, 3]);
}

/// Weights of one synthetic layer, in the tiled order `llama.cpp` writes.
struct LayerWeights {
    hidden: usize,
    value_heads: usize,
    qkv: Vec<f32>,
    gate: Vec<f32>,
    beta: Vec<f32>,
    alpha: Vec<f32>,
    out: Vec<f32>,
    conv: Vec<f32>,
    ssm_a: Vec<f32>,
    dt_bias: Vec<f32>,
}

fn noise(seed: usize, len: usize, amplitude: f32) -> Vec<f32> {
    let seed = u64::try_from(seed).expect("seed fits u64");
    let mut rng = RomuDuoJrRand::with_seed(seed);
    std::iter::repeat_with(|| (unit_f32(&mut rng) - 0.5) * 2.0 * amplitude)
        .take(len)
        .collect()
}

impl LayerWeights {
    fn new(value_heads: usize) -> Self {
        let hidden = 64;
        let value_dim = value_heads * HEAD_DIM;
        let fused = 2 * KEY_HEADS * HEAD_DIM + value_dim;
        Self {
            hidden,
            value_heads,
            qkv: noise(1, fused * hidden, 0.2),
            gate: noise(2, value_dim * hidden, 0.2),
            beta: noise(3, value_heads * hidden, 0.2),
            alpha: noise(4, value_heads * hidden, 0.2),
            out: noise(5, value_dim * hidden, 0.2),
            conv: noise(6, fused * CONV_KERNEL, 0.3),
            ssm_a: noise(7, value_heads, 0.4)
                .into_iter()
                .map(|v| -1.5 - v)
                .collect(),
            dt_bias: noise(8, value_heads, 0.3),
        }
    }

    const fn value_dim(&self) -> usize {
        self.value_heads * HEAD_DIM
    }

    /// Tensors in the upstream layout: fused into two weights, or one weight per projection group.
    fn store(&self, fused: bool, extra_kv: &[(&str, MV)], out: &[f32]) -> Result<Arc<Store>> {
        let mut tensors: Vec<(&str, Vec<u64>, Vec<u8>)> = Vec::new();
        let mut push = |name, inner: usize, values: &[f32]| {
            let outer = values.len().div_euclid(inner);
            let dims = [inner, outer, 1, 1].map(|d| u64::try_from(d).expect("dim fits u64"));
            let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            tensors.push((name, dims.to_vec(), bytes));
        };
        if fused {
            push(
                "blk.0.attn_qkv_gate.weight",
                self.hidden,
                &[self.qkv.as_slice(), &self.gate].concat(),
            );
            push(
                "blk.0.ssm_beta_alpha.weight",
                self.hidden,
                &[self.beta.as_slice(), &self.alpha].concat(),
            );
        } else {
            push("blk.0.attn_qkv.weight", self.hidden, &self.qkv);
            push("blk.0.attn_gate.weight", self.hidden, &self.gate);
            push("blk.0.ssm_beta.weight", self.hidden, &self.beta);
            push("blk.0.ssm_alpha.weight", self.hidden, &self.alpha);
        }
        push("blk.0.ssm_out.weight", self.value_dim(), out);
        push("blk.0.ssm_conv1d.weight", CONV_KERNEL, &self.conv);
        push("blk.0.ssm_a", self.value_heads, &self.ssm_a);
        push("blk.0.ssm_dt.bias", self.value_heads, &self.dt_bias);
        push("blk.0.ssm_norm.weight", HEAD_DIM, &[1.0; HEAD_DIM]);
        let descs: Vec<_> = tensors
            .iter()
            .map(|(name, dims, bytes)| (*name, dims.as_slice(), GT::F32, bytes.as_slice()))
            .collect();
        Ok(Arc::new(Store::from_vec(
            flm_safetensors::build_gguf_v3_bytes(extra_kv, &descs, GGUF_DEFAULT_ALIGNMENT)?,
        )?))
    }

    fn load(&self, store: &Arc<Store>) -> Result<KdaAttention> {
        let device: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
        let adapter = ArchRegistry::resolve_gguf(ARCH).map_err(cerr)?;
        let dims = flm_common::Dims {
            hidden_size: self.hidden,
            vocab_size: 128,
            num_hidden_layers: 4,
            max_position_embeddings: 128,
            tie_word_embeddings: true,
        };
        let as_u32 = |v: usize| MV::U32(u32::try_from(v).expect("fits u32"));
        let meta: std::collections::BTreeMap<String, MV> = [
            ("attention.head_count", as_u32(2)),
            ("attention.head_count_kv", as_u32(1)),
            ("attention.key_length", as_u32(HEAD_DIM)),
            ("feed_forward_length", as_u32(128)),
            ("ssm.state_size", as_u32(HEAD_DIM)),
            ("ssm.group_count", as_u32(KEY_HEADS)),
            ("ssm.time_step_rank", as_u32(self.value_heads)),
            ("ssm.inner_size", as_u32(self.value_dim())),
            ("full_attention_interval", as_u32(4)),
        ]
        .into_iter()
        .map(|(key, value)| (format!("{ARCH}.{key}"), value))
        .collect();
        let spec = build_gguf_model_spec(adapter, ARCH, &dims, &meta)?;
        let kda = spec
            .attn_cfgs
            .iter()
            .find_map(|cfg| match cfg {
                AttentionSpec::Kda(kda) => Some(kda.clone()),
                _ => None,
            })
            .ok_or_else(|| Error::Config("spec has no KDA layer".to_owned()))?;
        let hadamard = PrismHadamardMetadata::from_gguf_store(store)?.map(Arc::new);
        let ctx = GgufLayerLoadCtx {
            store,
            context: &device,
            namer: adapter.namer(),
            spec: &spec,
            layer_idx: 0,
            eps: 1e-6,
            hadamard: hadamard.as_ref(),
        };
        load_gguf_kda(&ctx, &kda)
    }
}

/// Output of `layer` for a short sequence fed token by token.
fn run_layer(layer: &KdaAttention, hidden: usize) -> Vec<f32> {
    const TOKENS: usize = 5;
    let mut convs: [KdaConvState; 3] =
        std::array::from_fn(|_index| KdaConvState::with_dim(layer.proj_dim));
    let mut state = KdaRecurrentState::with_dim(layer.num_heads, layer.head_dim);
    let inputs = noise(9, TOKENS * hidden, 1.0);
    let mut outputs = vec![0.0; inputs.len()];
    let [conv_q, conv_k, conv_v] = &mut convs;
    for (x, out) in inputs
        .chunks_exact(hidden)
        .zip(outputs.chunks_exact_mut(hidden))
    {
        layer.forward(x, conv_q, conv_k, conv_v, &mut state, out);
    }
    outputs
}

fn max_abs(values: impl IntoIterator<Item = f32>) -> f32 {
    values.into_iter().map(f32::abs).fold(0.0, f32::max)
}

fn max_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    max_abs(a.iter().zip(b).map(|(x, y)| x - y))
}

#[test]
fn fused_qkv_gate_and_beta_alpha_match_separate_tensors() -> Result<()> {
    let weights = LayerWeights::new(6);
    let separate = weights.load(&weights.store(false, &[], &weights.out)?)?;
    let fused = weights.load(&weights.store(true, &[], &weights.out)?)?;
    let expected = run_layer(&separate, weights.hidden);
    assert!(max_abs(expected.iter().copied()) > 1e-3, "layer is inert");
    assert_eq!(run_layer(&fused, weights.hidden), expected);
    Ok(())
}

/// Folds the columns of `out` the way an `explicit-post` converter does.
fn fold_rows(out: &[f32], width: usize, block: usize, signs: &[f32]) -> Result<Vec<f32>> {
    let mut folded = out.to_vec();
    for row in folded.chunks_exact_mut(width) {
        flm_quant::hadamard_prism::prism_unrotate_inverse_row_inplace(row, block, Some(signs))?;
    }
    Ok(folded)
}

#[test]
fn grouped_hadamard_output_projection_matches_tiled_one() -> Result<()> {
    const BLOCK: usize = 64;
    let weights = LayerWeights::new(6);
    let width = weights.value_dim();
    let sign_values: Vec<i32> = (0..width).map(|i| if i % 7 < 3 { -1 } else { 1 }).collect();
    let signs: Vec<f32> = sign_values
        .iter()
        .map(|&sign| if sign < 0 { -1.0 } else { 1.0 })
        .collect();
    let as_i32 = |v: usize| i32::try_from(v).expect("fits i32");
    let text = |v: &str| MV::String(v.to_owned());
    let mut metadata = vec![
        (META_PRISM_HADAMARD_VERSION, MV::U32(1)),
        (META_PRISM_HADAMARD_BLOCK_SIZE, MV::I32(as_i32(BLOCK))),
        (
            META_PRISM_HADAMARD_TRANSFORM,
            text(PRISM_TRANSFORM_NORMALIZED_SYLVESTER),
        ),
        (META_PRISM_HADAMARD_AXIS, text(PRISM_AXIS_INPUT_LAST_DIM)),
        (
            META_PRISM_HADAMARD_SIGN_MODE,
            text(PRISM_SIGN_MODE_EXPLICIT_POST),
        ),
        (
            META_PRISM_HADAMARD_WEIGHT_NAMES,
            MV::StringArray(vec!["blk.0.ssm_out.weight".to_owned()]),
        ),
        (
            META_PRISM_HADAMARD_SIGN_WIDTHS,
            MV::I32Array(vec![as_i32(width)]),
        ),
        (META_PRISM_HADAMARD_SIGN_VALUES, MV::I32Array(sign_values)),
    ];
    let tiled_out = fold_rows(&weights.out, width, BLOCK, &signs)?;
    let tiled = weights.load(&weights.store(false, &metadata, &tiled_out)?)?;

    // The same primal weight with its columns left in the checkpoint's grouped head order.
    let mut grouped_primal = Vec::with_capacity(weights.out.len());
    for row in weights.out.chunks_exact(width) {
        grouped_primal.extend(group_tiled_heads(row, HEAD_DIM, KEY_HEADS)?);
    }
    let grouped_out = fold_rows(&grouped_primal, width, BLOCK, &signs)?;
    let ungrouped = weights.load(&weights.store(false, &metadata, &grouped_out)?)?;
    metadata.push((META_PRISM_HADAMARD_GDN_V_GROUPED, MV::Bool(true)));
    let grouped = weights.load(&weights.store(true, &metadata, &grouped_out)?)?;

    let expected = run_layer(&tiled, weights.hidden);
    let error = max_difference(&run_layer(&grouped, weights.hidden), &expected);
    let error_without_flag = max_difference(&run_layer(&ungrouped, weights.hidden), &expected);
    let scale = max_abs(expected);
    assert!(
        error < 1e-3 * scale,
        "grouped layer differs by {error} at output scale {scale}"
    );
    assert!(
        error_without_flag > 0.1 * scale,
        "head order has no effect here ({error_without_flag} at scale {scale}), so the test is vacuous"
    );
    Ok(())
}
