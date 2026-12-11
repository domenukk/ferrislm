// verification-level: V5
#![forbid(unsafe_code)]
#![cfg(test)]
//! Behavioral V5 tests for Track `L177.B.2`:
//! 1. $O(1)$ pre-indexed `packed_layer_tensors` in [`ExpertStore`] across all constructors.
//! 2. Mandatory `WeightPart::Scales` validation in [`ExpertStore::bundle`] for quantized schemes,
//!    with optional biases for bias-free schemes (`Mxfp4`, `Fp8E4m3`) and optional scales/biases
//!    for `QuantScheme::Plain`.

use std::{
    fs::File,
    io::Write,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_common::{DType, ExpertId, ExpertLayout, LayerIdx, QuantScheme};
use flm_safetensors::{
    METADATA_LAYOUT_EXPERT_BUNDLE_PACKED, METADATA_LAYOUT_KEY, PACKED_EXPERT_TENSOR_SUFFIX,
    SafeTensors,
};
use flm_stream::{
    StreamError,
    store::{ExpertStore, NamingScheme},
};

static FILE_SEQ: AtomicUsize = AtomicUsize::new(1);

const NUM_EXPERTS: usize = 2;
const WEIGHT_ROW_WORDS: usize = 16;
const WEIGHT_ROW_BYTES: usize = WEIGHT_ROW_WORDS * 4;
const SCALE_ROW_ELEMS: usize = 8;
const SCALE_ROW_BYTES: usize = SCALE_ROW_ELEMS * 2;
const BIAS_ROW_ELEMS: usize = 8;
const BIAS_ROW_BYTES: usize = BIAS_ROW_ELEMS * 2;
const PACKED_ROW_BYTES: usize = 192;
const DISTRACTOR_TENSOR_COUNT: usize = 128;

struct ScopedTempFile {
    path: PathBuf,
}

impl Drop for ScopedTempFile {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_file(&self.path) {
            tracing::debug!(path = %self.path.display(), error = %err, "temp safetensors cleanup note");
        }
    }
}

fn next_temp_safetensors_path(tag: &str) -> PathBuf {
    let seq = FILE_SEQ.fetch_add(1, Ordering::SeqCst);
    std::env::temp_dir().join(format!(
        "flm_l177_b2_{tag}_{}_{seq}.safetensors",
        std::process::id()
    ))
}

fn insert_tensor_entry(
    header: &mut serde_json::Map<String, serde_json::Value>,
    payload: &mut Vec<u8>,
    name: String,
    dtype: &str,
    shape: &[usize],
    row_bytes: usize,
    fill_seed: u8,
) {
    let rows = shape.first().copied().unwrap_or(1);
    let len = rows * row_bytes;
    let start = payload.len();
    for idx in 0..len {
        let byte = fill_seed.wrapping_add(u8::try_from(idx % 251).expect("mod 251 fits in u8"));
        payload.push(byte);
    }
    let end = payload.len();

    let mut meta = serde_json::Map::new();
    meta.insert(
        "dtype".to_owned(),
        serde_json::Value::String(dtype.to_owned()),
    );
    meta.insert(
        "shape".to_owned(),
        serde_json::Value::Array(
            shape
                .iter()
                .copied()
                .map(|d| serde_json::Value::Number(serde_json::Number::from(d)))
                .collect(),
        ),
    );
    meta.insert(
        "data_offsets".to_owned(),
        serde_json::Value::Array(vec![
            serde_json::Value::Number(serde_json::Number::from(start)),
            serde_json::Value::Number(serde_json::Number::from(end)),
        ]),
    );
    header.insert(name, serde_json::Value::Object(meta));
}

fn encode_safetensors_image(
    header: &serde_json::Map<String, serde_json::Value>,
    payload: &[u8],
) -> Vec<u8> {
    let header_bytes = serde_json::to_vec(header).expect("serialize safetensors header");
    let header_len = u64::try_from(header_bytes.len()).expect("header length fits u64");
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(payload);
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScalesPresence {
    Present,
    MissingUpScales,
    Absent,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BiasesPresence {
    Present,
    Absent,
}

fn build_stacked_layer_safetensors(
    scales: ScalesPresence,
    biases: BiasesPresence,
) -> Arc<SafeTensors> {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (proj_idx, proj) in ["gate_proj", "up_proj", "down_proj"]
        .into_iter()
        .enumerate()
    {
        let seed_base = u8::try_from(proj_idx * 30 + 10).expect("seed fits u8");
        insert_tensor_entry(
            &mut header,
            &mut payload,
            format!("model.layers.0.mlp.experts.{proj}.weight"),
            "U32",
            &[NUM_EXPERTS, WEIGHT_ROW_WORDS],
            WEIGHT_ROW_BYTES,
            seed_base,
        );
        let include_scale = match scales {
            ScalesPresence::Present => true,
            ScalesPresence::MissingUpScales => proj != "up_proj",
            ScalesPresence::Absent => false,
        };
        if include_scale {
            insert_tensor_entry(
                &mut header,
                &mut payload,
                format!("model.layers.0.mlp.experts.{proj}.scales"),
                "BF16",
                &[NUM_EXPERTS, SCALE_ROW_ELEMS],
                SCALE_ROW_BYTES,
                seed_base + 5,
            );
        }
        if biases == BiasesPresence::Present {
            insert_tensor_entry(
                &mut header,
                &mut payload,
                format!("model.layers.0.mlp.experts.{proj}.biases"),
                "BF16",
                &[NUM_EXPERTS, BIAS_ROW_ELEMS],
                BIAS_ROW_BYTES,
                seed_base + 9,
            );
        }
    }
    let bytes = encode_safetensors_image(&header, &payload);
    Arc::new(SafeTensors::from_bytes(&bytes).expect("parse synthetic safetensors"))
}

#[test]
fn quantized_schemes_reject_missing_scales_loudly_while_plain_and_bias_free_succeed() {
    let missing_up_scales =
        build_stacked_layer_safetensors(ScalesPresence::MissingUpScales, BiasesPresence::Present);

    let default_store = ExpertStore::new(Arc::clone(&missing_up_scales));
    let err = default_store
        .bundle(LayerIdx::new(0), ExpertId::new(1))
        .expect_err("Affine4Bit default store must reject missing up_proj.scales");
    assert!(
        matches!(
            err,
            StreamError::ExpertNotFound {
                layer,
                expert,
            } if layer == LayerIdx::new(0) && expert == ExpertId::new(1)
        ),
        "expected ExpertNotFound for missing up_proj.scales, got {err:?}"
    );

    let mut dst = vec![0u8; 3 * (WEIGHT_ROW_BYTES + SCALE_ROW_BYTES + BIAS_ROW_BYTES)];
    let dyn_err = default_store
        .read_bundle_dynamic(LayerIdx::new(0), ExpertId::new(0), &mut dst)
        .expect_err("read_bundle_dynamic must fail when scales are missing");
    assert!(matches!(dyn_err, StreamError::ExpertNotFound { .. }));

    let quantized_schemes = [
        QuantScheme::Affine4Bit { group_size: 64 },
        QuantScheme::Affine8Bit { group_size: 64 },
        QuantScheme::Mxfp4,
        QuantScheme::Fp8E4m3 { block_size: 128 },
        QuantScheme::Gptq4 {
            group_size: 128,
            act_order: false,
        },
        QuantScheme::Awq4 { group_size: 128 },
    ];
    let no_scales = build_stacked_layer_safetensors(ScalesPresence::Absent, BiasesPresence::Absent);
    for scheme in quantized_schemes {
        let store = ExpertStore::with_config(
            Arc::clone(&no_scales),
            NamingScheme::ModelLayers,
            ExpertLayout::Stacked,
            scheme,
        );
        let res = store.bundle(LayerIdx::new(0), ExpertId::new(0));
        assert!(
            matches!(res, Err(StreamError::ExpertNotFound { .. })),
            "quantized scheme {scheme:?} must fail loudly when scale tensors are missing, got {res:?}"
        );
    }

    // Bias-free quantized checkpoints (MXFP4 / FP8) WITH scales must succeed with empty biases.
    let scales_no_biases =
        build_stacked_layer_safetensors(ScalesPresence::Present, BiasesPresence::Absent);
    for scheme in [QuantScheme::Mxfp4, QuantScheme::Fp8E4m3 { block_size: 128 }] {
        let store = ExpertStore::with_config(
            Arc::clone(&scales_no_biases),
            NamingScheme::ModelLayers,
            ExpertLayout::Stacked,
            scheme,
        );
        let bundle = store
            .bundle(LayerIdx::new(0), ExpertId::new(1))
            .expect("bias-free quantized scheme with scales present must succeed");
        assert_eq!(bundle.gate_s.len(), SCALE_ROW_BYTES);
        assert_eq!(bundle.up_s.len(), SCALE_ROW_BYTES);
        assert_eq!(bundle.down_s.len(), SCALE_ROW_BYTES);
        assert_eq!(bundle.gate_b.len(), 0);
        assert_eq!(bundle.up_b.len(), 0);
        assert_eq!(bundle.down_b.len(), 0);
    }

    // Unquantized Plain checkpoints without scales or biases must continue to succeed.
    let plain_store = ExpertStore::with_config(
        no_scales,
        NamingScheme::ModelLayers,
        ExpertLayout::Stacked,
        QuantScheme::Plain { dtype: DType::BF16 },
    );
    let plain_bundle = plain_store
        .bundle(LayerIdx::new(0), ExpertId::new(0))
        .expect("QuantScheme::Plain must allow absent scales and biases");
    assert_eq!(plain_bundle.total_bytes(), 3 * WEIGHT_ROW_BYTES);
    assert_eq!(plain_bundle.gate_s.len(), 0);
    assert_eq!(plain_bundle.up_s.len(), 0);
    assert_eq!(plain_bundle.down_s.len(), 0);
}

#[test]
fn packed_layer_tensors_are_pre_indexed_across_all_expert_store_constructors() {
    let mut header = serde_json::Map::new();
    let mut metadata = serde_json::Map::new();
    metadata.insert(
        METADATA_LAYOUT_KEY.to_owned(),
        serde_json::Value::String(METADATA_LAYOUT_EXPERT_BUNDLE_PACKED.to_owned()),
    );
    header.insert(
        "__metadata__".to_owned(),
        serde_json::Value::Object(metadata),
    );

    let mut payload = Vec::new();
    for idx in 0..DISTRACTOR_TENSOR_COUNT {
        insert_tensor_entry(
            &mut header,
            &mut payload,
            format!("model.norm.distractor_{idx}.weight"),
            "U8",
            &[1, 16],
            16,
            1,
        );
    }

    let packed_layers = [
        (
            0usize,
            format!("layers.0.{PACKED_EXPERT_TENSOR_SUFFIX}"),
            0x21u8,
        ),
        (
            7usize,
            format!("model.layers.7.mlp.experts.{PACKED_EXPERT_TENSOR_SUFFIX}"),
            0x53u8,
        ),
        (
            19usize,
            format!("language_model.model.layers.19.switch_mlp.{PACKED_EXPERT_TENSOR_SUFFIX}"),
            0x87u8,
        ),
    ];
    for &(layer_idx, ref tensor_name, seed) in &packed_layers {
        assert!(tensor_name.contains(&format!("layers.{layer_idx}.")));
        insert_tensor_entry(
            &mut header,
            &mut payload,
            tensor_name.clone(),
            "U8",
            &[NUM_EXPERTS, PACKED_ROW_BYTES],
            PACKED_ROW_BYTES,
            seed,
        );
    }

    let image = encode_safetensors_image(&header, &payload);
    let temp = ScopedTempFile {
        path: next_temp_safetensors_path("packed_index"),
    };
    {
        let mut f = File::create(&temp.path).expect("create temp packed safetensors");
        f.write_all(&image).expect("write temp packed safetensors");
        f.flush().expect("flush temp packed safetensors");
    }

    let st = Arc::new(SafeTensors::from_bytes(&image).expect("parse packed safetensors"));
    let stores = [
        ExpertStore::new(Arc::clone(&st)),
        ExpertStore::with_naming(Arc::clone(&st), NamingScheme::ModelLayers),
        ExpertStore::with_config(
            Arc::clone(&st),
            NamingScheme::ModelLayers,
            ExpertLayout::ContiguousBundle,
            QuantScheme::Affine4Bit { group_size: 64 },
        ),
        ExpertStore::open(&temp.path).expect("open packed safetensors from disk"),
    ];

    for store in &stores {
        assert_eq!(store.layout(), ExpertLayout::ContiguousBundle);
        assert_eq!(store.packed_layer_tensor_name(LayerIdx::new(1)), None);
        assert_eq!(store.packed_layer_tensor_name(LayerIdx::new(999)), None);

        for &(layer_idx, ref expected_name, seed) in &packed_layers {
            let layer = LayerIdx::new(layer_idx);
            assert_eq!(
                store.packed_layer_tensor_name(layer),
                Some(expected_name.as_str())
            );
            let bundle = store
                .bundle(layer, ExpertId::new(1))
                .expect("bundle lookup via pre-indexed packed tensor");
            assert_eq!(bundle.up_w.len(), PACKED_ROW_BYTES);
            let expected_first = seed
                .wrapping_add(u8::try_from(PACKED_ROW_BYTES % 251).expect("mod 251 fits in u8"));
            assert_eq!(bundle.up_w.first().copied(), Some(expected_first));

            let mut dst = vec![0u8; PACKED_ROW_BYTES];
            let written = store
                .read_bundle_into(layer, ExpertId::new(1), &mut dst)
                .expect("read_bundle_into on packed store");
            assert_eq!(written, PACKED_ROW_BYTES);
            assert_eq!(dst, bundle.up_w);
        }
    }
}
