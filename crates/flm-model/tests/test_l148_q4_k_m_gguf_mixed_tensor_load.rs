// verification-level: V5
//! `L148.A.1` acceptance: a `Q4_K_M`-shaped GGUF (`Q4_K` body, `Q6_K` `output.weight` / alternating
//! `attn_v` / `ffn_down`) loads every tensor losslessly into its native block scheme through
//! `load_gguf_quant_projection`, and the native CPU matvec of each mapped projection is
//! bit-identical to `flm_quant::qmv_*` on the original blocks and within the `Q8_K` activation
//! rounding bound of an independent `f32` reference (`docs/design/llama_cpp_parity.md` §3.2, §3.3).
#![cfg(test)]

use flm_common::WeightScheme;
use flm_model::loader::layers::{
    GgufQuantProjection, load_gguf_quant_projection, map_gguf_tensor_scheme,
};
use flm_quant::{BlockQ4_K, BlockQ6_K, QK_K};
use flm_safetensors::{GgufMappedStore, GgufTensorType, build_gguf_v3_bytes};

/// Model hidden size (`K` of `output.weight` / `attn_v`, `N` of `ffn_down`).
const HIDDEN: usize = 256;
/// Vocabulary size (`N` of `output.weight`).
const VOCAB: usize = 64;
/// Feed-forward width (`K` of `ffn_down`).
const FFN: usize = 512;
/// Number of transformer blocks in the fixture (even ↔ odd layers alternate `Q6_K` / `Q4_K`).
const LAYERS: usize = 4;
/// GGUF payload alignment used by the fixture.
const GGUF_ALIGNMENT: usize = 32;
/// Relative `f32` accumulation slack on top of the `Q8_K` activation rounding bound.
const F32_REL_SLACK: f32 = 1e-4;
/// `Q8_K` activation scale divisor (`d = amax / 127`); rounding error is `≤ d / 2` per element.
const Q8_K_LEVELS: f32 = 127.0;
/// Deterministic LCG constants (Numerical Recipes) for fixture data.
const LCG_MUL: u64 = 1_664_525;
const LCG_INC: u64 = 1_013_904_223;
const LCG_MOD: u64 = 1 << 32;

/// GGUF tensor of the fixture with its expected native scheme.
struct FixtureTensor {
    name: String,
    /// GGUF dims `[in_features, out_features]` (ggml `ne` order).
    in_features: usize,
    out_features: usize,
    ggml_type: GgufTensorType,
    expected_scheme: WeightScheme,
}

/// `Q4_K_M` tensor-type assignment: `output.weight` is `Q6_K`, `attn_v`/`ffn_down` alternate.
fn q4_k_m_layout() -> Vec<FixtureTensor> {
    let mut tensors = vec![FixtureTensor {
        name: "output.weight".to_owned(),
        in_features: HIDDEN,
        out_features: VOCAB,
        ggml_type: GgufTensorType::Q6K,
        expected_scheme: WeightScheme::Q6K,
    }];
    for layer in 0..LAYERS {
        let (ggml_type, expected_scheme) = if layer % 2 == 0 {
            (GgufTensorType::Q6K, WeightScheme::Q6K)
        } else {
            (GgufTensorType::Q4K, WeightScheme::Q4K)
        };
        tensors.push(FixtureTensor {
            name: format!("blk.{layer}.attn_v.weight"),
            in_features: HIDDEN,
            out_features: HIDDEN,
            ggml_type,
            expected_scheme,
        });
        tensors.push(FixtureTensor {
            name: format!("blk.{layer}.ffn_down.weight"),
            in_features: FFN,
            out_features: HIDDEN,
            ggml_type,
            expected_scheme,
        });
        tensors.push(FixtureTensor {
            name: format!("blk.{layer}.attn_q.weight"),
            in_features: HIDDEN,
            out_features: HIDDEN,
            ggml_type: GgufTensorType::Q4K,
            expected_scheme: WeightScheme::Q4K,
        });
    }
    tensors
}

fn lcg_f32(state: &mut u64) -> f32 {
    *state = (*state * LCG_MUL + LCG_INC) % LCG_MOD;
    let high = match u16::try_from(*state >> 16).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    (f32::from(high) / 32_768.0) - 1.0
}

fn fixture_row(seed: u64, len: usize) -> Vec<f32> {
    let mut state = seed;
    std::iter::repeat_with(|| lcg_f32(&mut state))
        .take(len)
        .collect()
}

/// Native blocks of one fixture tensor, quantized from deterministic `f32` data.
enum NativeBlocks {
    Q4K(Vec<BlockQ4_K>),
    Q6K(Vec<BlockQ6_K>),
}

impl NativeBlocks {
    fn quantize(ggml_type: GgufTensorType, weights: &[f32]) -> Self {
        let (chunks, remainder) = weights.as_chunks::<QK_K>();
        assert!(remainder.is_empty(), "weights must be whole 256-blocks");
        match ggml_type {
            GgufTensorType::Q4K => {
                Self::Q4K(chunks.iter().map(BlockQ4_K::quantize_superblock).collect())
            }
            GgufTensorType::Q6K => {
                Self::Q6K(chunks.iter().map(BlockQ6_K::quantize_superblock).collect())
            }
            other => panic!("fixture does not use {other:?}"),
        }
    }

    fn encode(&self) -> Vec<u8> {
        match self {
            Self::Q4K(blocks) => flm_quant::encode_q4_k_blocks_to_bytes(blocks),
            Self::Q6K(blocks) => flm_ops::kernels::encode_q6_k_blocks(blocks),
        }
    }

    fn qmv_reference(&self, out_features: usize, in_features: usize, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0_f32; out_features];
        match self {
            Self::Q4K(blocks) => flm_quant::qmv_q4_k(blocks, out_features, in_features, x, &mut y),
            Self::Q6K(blocks) => flm_quant::qmv_q6_k(blocks, out_features, in_features, x, &mut y),
        }
        .expect("native qmv reference");
        y
    }

    fn assert_lossless(&self, proj: &GgufQuantProjection, name: &str) {
        match (self, proj) {
            (Self::Q4K(expected), GgufQuantProjection::Q4K { blocks, .. }) => {
                assert_eq!(
                    blocks, expected,
                    "{name}: Q4_K blocks must round-trip losslessly"
                );
            }
            (Self::Q6K(expected), GgufQuantProjection::Q6K { blocks, .. }) => {
                assert_eq!(
                    blocks, expected,
                    "{name}: Q6_K blocks must round-trip losslessly"
                );
            }
            (_, other) => panic!(
                "{name}: unexpected projection variant {:?}",
                other.weight_scheme()
            ),
        }
    }
}

/// Upper bound on `|qmv_native - dot_f32|` from `Q8_K` activation rounding plus `f32` slack.
fn q8_k_tolerance(w_row: &[f32], x: &[f32]) -> f32 {
    let mut tol = 0.0_f32;
    for (w_blk, x_blk) in w_row
        .as_chunks::<QK_K>()
        .0
        .iter()
        .zip(x.as_chunks::<QK_K>().0.iter())
    {
        let amax = x_blk.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        let sum_abs_w: f32 = w_blk.iter().map(|w| w.abs()).sum();
        tol += amax / Q8_K_LEVELS / 2.0 * sum_abs_w;
    }
    let dot_abs: f32 = w_row.iter().zip(x).map(|(w, x)| (w * x).abs()).sum();
    tol + F32_REL_SLACK * dot_abs
}

#[test]
fn test_l148_q4_k_m_gguf_mixed_tensor_load() {
    let layout = q4_k_m_layout();
    let mut native: Vec<NativeBlocks> = Vec::with_capacity(layout.len());
    let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(layout.len());
    let mut dims: Vec<[u64; 2]> = Vec::with_capacity(layout.len());
    for (idx, t) in layout.iter().enumerate() {
        let weights = fixture_row(idx as u64 + 1, t.out_features * t.in_features);
        let blocks = NativeBlocks::quantize(t.ggml_type, &weights);
        payloads.push(blocks.encode());
        native.push(blocks);
        dims.push([t.in_features as u64, t.out_features as u64]);
    }
    let descs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = layout
        .iter()
        .zip(&dims)
        .zip(&payloads)
        .map(|((t, d), p)| (t.name.as_str(), d.as_slice(), t.ggml_type, p.as_slice()))
        .collect();
    let gguf_bytes = build_gguf_v3_bytes(&[], &descs, GGUF_ALIGNMENT).expect("build GGUF v3");
    let store = GgufMappedStore::from_vec(gguf_bytes).expect("open GGUF store");

    let mut q6_k_count = 0_usize;
    let mut q4_k_count = 0_usize;
    for (t, blocks) in layout.iter().zip(&native) {
        assert_eq!(
            map_gguf_tensor_scheme(t.ggml_type).expect("scheme"),
            t.expected_scheme,
            "{}",
            t.name
        );
        let proj = load_gguf_quant_projection(&store, &t.name, t.in_features, t.out_features)
            .unwrap_or_else(|e| panic!("{}: load failed: {e}", t.name));
        assert_eq!(proj.weight_scheme(), t.expected_scheme, "{}", t.name);
        assert_eq!(proj.out_features(), t.out_features, "{}", t.name);
        assert_eq!(proj.in_features(), t.in_features, "{}", t.name);
        assert_eq!(
            proj.block_count(),
            (t.out_features * t.in_features).div_euclid(QK_K),
            "{}",
            t.name
        );
        blocks.assert_lossless(&proj, &t.name);
        match proj.weight_scheme() {
            WeightScheme::Q6K => q6_k_count += 1,
            WeightScheme::Q4K => q4_k_count += 1,
            other => panic!("{}: unexpected scheme {other:?}", t.name),
        }

        // Native forward is bit-identical to the flm-quant matvec on the original blocks.
        let x = fixture_row(0xC0FF_EE00 + t.in_features as u64, t.in_features);
        let mut y = vec![0.0_f32; t.out_features];
        proj.forward_cpu(&x, &mut y)
            .unwrap_or_else(|e| panic!("{}: forward_cpu: {e}", t.name));
        let y_ref = blocks.qmv_reference(t.out_features, t.in_features, &x);
        assert_eq!(y, y_ref, "{}: forward_cpu must equal native qmv", t.name);

        // And within the Q8_K rounding bound of an independent f32 dequantized reference.
        let raw = store.tensor_bytes(&t.name).expect("tensor bytes");
        let mut w_f32 = vec![0.0_f32; t.out_features * t.in_features];
        flm_quant::dequant_gguf_tensor(t.ggml_type, raw, &mut w_f32).expect("dequant");
        for (row, (w_row, y_row)) in w_f32.chunks_exact(t.in_features).zip(&y).enumerate() {
            let dot: f32 = w_row.iter().zip(&x).map(|(w, x)| w * x).sum();
            let tol = q8_k_tolerance(w_row, &x);
            assert!(
                (dot - y_row).abs() <= tol,
                "{} row {row}: native {y_row} vs f32 {dot} (tol {tol})",
                t.name
            );
        }
    }
    // 1 output.weight + LAYERS/2 attn_v + LAYERS/2 ffn_down are Q6_K; the rest Q4_K.
    assert_eq!(q6_k_count, 1 + LAYERS);
    assert_eq!(q4_k_count, LAYERS + LAYERS);
}

#[test]
fn test_l148_gguf_tensor_scheme_map_covers_kquant_family() {
    const EXPECTED: [(GgufTensorType, WeightScheme); 7] = [
        (GgufTensorType::Q4K, WeightScheme::Q4K),
        (GgufTensorType::Q6K, WeightScheme::Q6K),
        (GgufTensorType::Q5K, WeightScheme::Q5K),
        (GgufTensorType::Q3K, WeightScheme::Q3K),
        (GgufTensorType::Q2K, WeightScheme::Q2K),
        (GgufTensorType::Iq4Xs, WeightScheme::Iq4Xs),
        (GgufTensorType::Iq4Nl, WeightScheme::Iq4Nl),
    ];
    for (ggml_type, scheme) in EXPECTED {
        assert_eq!(map_gguf_tensor_scheme(ggml_type).expect("scheme"), scheme);
        let (block_elems, _shift, block_bytes) = ggml_type.block_traits();
        assert_eq!(
            scheme.block_elems(),
            block_elems,
            "{ggml_type:?} block elems"
        );
        assert_eq!(
            scheme.bytes_per_block(),
            block_bytes,
            "{ggml_type:?} block bytes must agree between flm-common and flm-safetensors"
        );
    }
    assert!(
        map_gguf_tensor_scheme(GgufTensorType::F32).is_err(),
        "F32 is not a quantized WeightScheme"
    );
}

#[test]
fn test_l148_gguf_projection_rejects_dimension_mismatch() {
    let weights = fixture_row(7, HIDDEN * VOCAB);
    let blocks = NativeBlocks::quantize(GgufTensorType::Q6K, &weights);
    let payload = blocks.encode();
    let dims = [HIDDEN as u64, VOCAB as u64];
    let gguf_bytes = build_gguf_v3_bytes(
        &[],
        &[("output.weight", &dims, GgufTensorType::Q6K, &payload)],
        GGUF_ALIGNMENT,
    )
    .expect("build GGUF v3");
    let store = GgufMappedStore::from_vec(gguf_bytes).expect("open GGUF store");
    assert!(
        load_gguf_quant_projection(&store, "output.weight", HIDDEN, VOCAB + QK_K).is_err(),
        "byte length mismatch must be a typed error"
    );
    assert!(
        load_gguf_quant_projection(&store, "missing.weight", HIDDEN, VOCAB).is_err(),
        "missing tensor must be a typed error"
    );
}
