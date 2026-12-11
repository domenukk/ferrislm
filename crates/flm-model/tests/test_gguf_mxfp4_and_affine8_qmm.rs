// verification-level: V5
//! Gate R tests for `RepackedTiles::{Affine8, Mxfp4}` `qmv`/`qmv_row_range`/`qmm`,
//! GGUF `GGML_TYPE_MXFP4 = 39` (`gpt-oss`) CPU+GPU loading, and sparse GGUF zero-copy/trim hygiene.

#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{AttentionSpec, Error, LayerIdx, Result, RopeScaling, WindowSize};
use flm_model::{
    loader::{
        ActiveLayerMask, is_supported_gguf_block_type, load_model_from_gguf_file,
        load_model_from_gguf_file_with_mask, load_model_from_gguf_store,
        load_model_from_gguf_store_with_mask, validate_gguf_tensor_types,
    },
    model::{
        AttentionModule, MlpModule,
        graph_weights::{MlpWeights, QuantSchemeTag},
    },
    modules::{
        linear::{
            Mxfp4Tile, QuantLinear, RepackedTiles, lossy_affine4_requant_call_count,
            reset_lossy_affine4_requant_call_count,
        },
        moe::ExpertBundle,
    },
    strata::parse_gguf_v3_header,
};
use flm_ops::CpuDevice;
use flm_quant::{
    Estimator, GGUF_MXFP4_BLOCK_BYTES, MXFP4_GROUP_SIZE, dequant_gguf_mxfp4, dequant_mxfp4,
    gguf_mxfp4_to_quantized_mat, quantize_affine8, quantize_gguf_mxfp4_block, quantize_mxfp4,
    strata::quantize_q8_0_row_raw,
};
use flm_safetensors::{
    GGUF_DEFAULT_ALIGNMENT, GgufMappedStore, GgufMetadataValue as MV, GgufTensorType as GT,
    build_gguf_v3_bytes,
};
use gpu_compute::ComputeDevice;

const PARITY_TOL: f32 = 1e-4;
const RAND_SCALE_U16_DIV: f32 = 32_768.0;
const REAL_GPT_OSS_GGUF_REL: &str = "models/gpt-oss-20b-q4km/gpt-oss-20b-Q4_K_M.gguf";
const EXPECTED_GPT_OSS_MXFP4_TENSORS: usize = 72;
const EXPECTED_GPT_OSS_TOTAL_TENSORS: usize = 459;

fn gen_seeded_f32(rng: &mut RomuDuoJrRand, len: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let [lo, hi, ..] = rng.next().to_le_bytes();
        let bits = u16::from_le_bytes([lo, hi]);
        let centered = (f32::from(bits) / RAND_SCALE_U16_DIV) - 1.0_f32;
        out.push(centered * scale);
    }
    out
}

fn encode_f32(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn encode_mxfp4(vals: &[f32]) -> Vec<u8> {
    let mut out =
        Vec::with_capacity(vals.len().div_euclid(MXFP4_GROUP_SIZE) * GGUF_MXFP4_BLOCK_BYTES);
    for chunk in vals.as_chunks::<MXFP4_GROUP_SIZE>().0 {
        out.extend_from_slice(&quantize_gguf_mxfp4_block(chunk));
    }
    out
}

fn encode_q8_0(vals: &[f32]) -> Vec<u8> {
    quantize_q8_0_row_raw(vals)
}

fn build_synthetic_gpt_oss_mxfp4_gguf_bytes() -> Result<Vec<u8>> {
    const HIDDEN_U64: u64 = 256;
    const HIDDEN_U32: u32 = 256;
    const INTER_U64: u64 = 256;
    const INTER_U32: u32 = 256;
    const VOCAB_U64: u64 = 32;
    const VOCAB_U32: u32 = 32;
    const NUM_EXPERTS_U64: u64 = 4;
    const NUM_EXPERTS_U32: u32 = 4;
    const TOP_K_U32: u32 = 2;
    const NUM_LAYERS: usize = 2;
    const NUM_LAYERS_U32: u32 = 2;
    const HEADS_U32: u32 = 4;
    const KV_HEADS_U32: u32 = 2;
    const HEAD_DIM_U32: u32 = 64;
    const Q_DIM_U64: u64 = 256;
    const KV_DIM_U64: u64 = 128;

    let mut rng = RomuDuoJrRand::with_seed(0x6974_0550_2026);
    let mut entries: Vec<(String, Vec<u64>, GT, Vec<u8>)> = Vec::new();
    let mut push_t = |name: String, dims: Vec<u64>, gt: GT, scale: f32| -> Result<()> {
        let numel = usize::try_from(dims.iter().product::<u64>())
            .map_err(|e| Error::InvalidShape(e.to_string()))?;
        let vals = if gt == GT::F32 && dims.len() == 1 && name.contains("norm") {
            vec![1.0_f32; numel]
        } else {
            gen_seeded_f32(&mut rng, numel, scale)
        };
        let bytes = match gt {
            GT::F32 => encode_f32(&vals),
            GT::Q8_0 => encode_q8_0(&vals),
            GT::Mxfp4 => encode_mxfp4(&vals),
            other => {
                return Err(Error::InvalidDType(format!(
                    "unexpected test tensor type {other:?}"
                )));
            }
        };
        entries.push((name, dims, gt, bytes));
        Ok(())
    };

    push_t(
        "token_embd.weight".to_owned(),
        vec![HIDDEN_U64, VOCAB_U64],
        GT::Q8_0,
        0.15,
    )?;
    push_t(
        "output_norm.weight".to_owned(),
        vec![HIDDEN_U64],
        GT::F32,
        1.0,
    )?;
    push_t(
        "output.weight".to_owned(),
        vec![HIDDEN_U64, VOCAB_U64],
        GT::Q8_0,
        0.15,
    )?;

    for l in 0..NUM_LAYERS {
        push_t(
            format!("blk.{l}.attn_norm.weight"),
            vec![HIDDEN_U64],
            GT::F32,
            1.0,
        )?;
        push_t(
            format!("blk.{l}.post_attention_norm.weight"),
            vec![HIDDEN_U64],
            GT::F32,
            1.0,
        )?;
        push_t(
            format!("blk.{l}.attn_q.weight"),
            vec![HIDDEN_U64, Q_DIM_U64],
            GT::Q8_0,
            0.08,
        )?;
        push_t(
            format!("blk.{l}.attn_q.bias"),
            vec![Q_DIM_U64],
            GT::F32,
            0.02,
        )?;
        push_t(
            format!("blk.{l}.attn_k.weight"),
            vec![HIDDEN_U64, KV_DIM_U64],
            GT::Q8_0,
            0.08,
        )?;
        push_t(
            format!("blk.{l}.attn_k.bias"),
            vec![KV_DIM_U64],
            GT::F32,
            0.02,
        )?;
        push_t(
            format!("blk.{l}.attn_v.weight"),
            vec![HIDDEN_U64, KV_DIM_U64],
            GT::Q8_0,
            0.08,
        )?;
        push_t(
            format!("blk.{l}.attn_v.bias"),
            vec![KV_DIM_U64],
            GT::F32,
            0.02,
        )?;
        push_t(
            format!("blk.{l}.attn_output.weight"),
            vec![Q_DIM_U64, HIDDEN_U64],
            GT::Q8_0,
            0.08,
        )?;
        push_t(
            format!("blk.{l}.ffn_gate_inp.weight"),
            vec![HIDDEN_U64, NUM_EXPERTS_U64],
            GT::F32,
            0.1,
        )?;
        push_t(
            format!("blk.{l}.ffn_gate_exps.weight"),
            vec![HIDDEN_U64, INTER_U64, NUM_EXPERTS_U64],
            GT::Mxfp4,
            0.08,
        )?;
        push_t(
            format!("blk.{l}.ffn_up_exps.weight"),
            vec![HIDDEN_U64, INTER_U64, NUM_EXPERTS_U64],
            GT::Mxfp4,
            0.08,
        )?;
        push_t(
            format!("blk.{l}.ffn_down_exps.weight"),
            vec![INTER_U64, HIDDEN_U64, NUM_EXPERTS_U64],
            GT::Mxfp4,
            0.08,
        )?;
    }

    let meta = vec![
        ("general.architecture", MV::String("gpt-oss".to_owned())),
        ("gpt-oss.block_count", MV::U32(NUM_LAYERS_U32)),
        ("gpt-oss.embedding_length", MV::U32(HIDDEN_U32)),
        ("gpt-oss.context_length", MV::U32(131_072)),
        ("gpt-oss.vocab_size", MV::U32(VOCAB_U32)),
        ("gpt-oss.feed_forward_length", MV::U32(INTER_U32)),
        ("gpt-oss.attention.head_count", MV::U32(HEADS_U32)),
        ("gpt-oss.attention.head_count_kv", MV::U32(KV_HEADS_U32)),
        ("gpt-oss.attention.key_length", MV::U32(HEAD_DIM_U32)),
        ("gpt-oss.attention.value_length", MV::U32(HEAD_DIM_U32)),
        ("gpt-oss.attention.sliding_window", MV::U32(128)),
        ("gpt-oss.rope.freq_base", MV::F32(150_000.0)),
        ("gpt-oss.rope.scaling.type", MV::String("yarn".to_owned())),
        ("gpt-oss.rope.scaling.factor", MV::F32(32.0)),
        (
            "gpt-oss.rope.scaling.original_context_length",
            MV::U32(4096),
        ),
        ("gpt-oss.expert_count", MV::U32(NUM_EXPERTS_U32)),
        ("gpt-oss.expert_used_count", MV::U32(TOP_K_U32)),
        ("gpt-oss.expert_feed_forward_length", MV::U32(INTER_U32)),
    ];

    let refs: Vec<_> = entries
        .iter()
        .map(|(n, d, g, b)| (n.as_str(), d.as_slice(), *g, b.as_slice()))
        .collect();
    let bytes = build_gguf_v3_bytes(&meta, &refs, GGUF_DEFAULT_ALIGNMENT)?;
    Ok(bytes)
}

fn build_synthetic_gpt_oss_mxfp4_gguf() -> Result<Arc<GgufMappedStore>> {
    Ok(Arc::new(GgufMappedStore::from_vec(
        build_synthetic_gpt_oss_mxfp4_gguf_bytes()?,
    )?))
}

#[test]
fn test_repacked_tiles_affine8_and_mxfp4_qmv_row_range_and_qmm() -> Result<()> {
    let mut rng = RomuDuoJrRand::with_seed(0x711E_5EED);
    let out_f = 256;
    let in_f = 512;
    let num_tokens = 7;
    let weights = gen_seeded_f32(&mut rng, out_f * in_f, 0.5);
    let x_batch = gen_seeded_f32(&mut rng, num_tokens * in_f, 1.0);
    let x_first = x_batch
        .get(..in_f)
        .ok_or_else(|| Error::InvalidShape("x_batch first token slice".to_owned()))?;

    let tiles = [
        (
            "Affine8",
            RepackedTiles::Affine8(quantize_affine8(
                &weights,
                out_f,
                in_f,
                64,
                Estimator::RoundToNearest,
            )?),
        ),
        (
            "Mxfp4",
            RepackedTiles::Mxfp4(Mxfp4Tile::Owned(quantize_mxfp4(&weights, out_f, in_f)?)),
        ),
    ];

    for (label, tile) in &tiles {
        let mut ref_batch = vec![0.0_f32; num_tokens * out_f];
        tile.qmm_exact_f32(&x_batch, num_tokens, &mut ref_batch)?;

        let mut qmm_out = vec![0.0_f32; num_tokens * out_f];
        tile.qmm(&x_batch, num_tokens, &mut qmm_out)?;
        for (idx, (&a, &e)) in qmm_out.iter().zip(ref_batch.iter()).enumerate() {
            assert!(
                (a - e).abs() <= PARITY_TOL,
                "{label} qmm mismatch at {idx}: {a} vs {e}"
            );
        }

        let start = 37;
        let rows = 91;
        let mut range_out = vec![0.0_f32; rows];
        tile.qmv_row_range(start, rows, x_first, &mut range_out)?;
        let ref_range = ref_batch
            .get(start..start + rows)
            .ok_or_else(|| Error::InvalidShape("ref_batch range slice".to_owned()))?;
        for (r, (&got, &exp)) in range_out.iter().zip(ref_range.iter()).enumerate() {
            let diff = (got - exp).abs();
            assert!(
                diff <= PARITY_TOL,
                "{label} qmv_row_range mismatch at {r}: diff={diff}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_gguf_mxfp4_type39_gpt_oss_synthetic_cpu_and_gpu() -> Result<()> {
    assert!(is_supported_gguf_block_type(GT::Mxfp4));
    let store = build_synthetic_gpt_oss_mxfp4_gguf()?;
    validate_gguf_tensor_types(&store)?;

    reset_lossy_affine4_requant_call_count();
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let cpu_model = load_model_from_gguf_store(Arc::clone(&cpu_dev), &store, None, None)?;
    assert_eq!(lossy_affine4_requant_call_count(), 0);

    // Verify gpt-oss spec synthesis: alternating sliding_window(128)/full + YaRN RoPE scaling.
    let spec = cpu_model.spec();
    assert_eq!(spec.attn_cfgs.len(), 2);
    let [cfg0, cfg1] = spec.attn_cfgs.as_slice() else {
        return Err(Error::Config("expected 2 attn_cfgs for gpt-oss".to_owned()));
    };
    assert!(matches!(
        cfg0,
        AttentionSpec::Gqa(g) if g.sliding_window == Some(WindowSize::new(128)) && g.qkv_bias
    ));
    assert!(matches!(
        cfg1,
        AttentionSpec::Gqa(g) if g.sliding_window.is_none() && g.qkv_bias
    ));
    let [p0, p1] = spec.layers.as_slice() else {
        return Err(Error::Config("expected 2 layer plans".to_owned()));
    };
    assert_eq!(p0.attn_cfg.get(), 0);
    assert_eq!(p1.attn_cfg.get(), 1);
    assert!(matches!(
        spec.rope.scaling,
        RopeScaling::Yarn {
            factor,
            original_max_position_embeddings: 4096,
            ..
        } if (factor - 32.0).abs() < 1e-6
    ));

    // Verify untied word_embeddings is zero-copy mapped Kquant (0 B heap copy).
    assert!(matches!(
        cpu_model.word_embeddings.repacked_tile_4x8(),
        Some(RepackedTiles::Kquant(k)) if k.is_zero_copy_mapped()
    ));
    assert!(cpu_model.word_embeddings.device_weights.is_none());

    // Verify CPU routed experts use zero-copy GGUF-mapped native RepackedTiles::Mxfp4 (0 B heap copy).
    let layer0 = cpu_model
        .layers
        .first()
        .ok_or_else(|| Error::Config("missing layer 0".to_owned()))?;
    let MlpModule::Moe(moe0) = &layer0.mlp else {
        return Err(Error::Config("expected Moe layer 0".to_owned()));
    };
    let exp0 = moe0
        .experts
        .first()
        .ok_or_else(|| Error::Config("missing expert 0".to_owned()))?;
    assert!(matches!(
        exp0.gate_proj.repacked_tile_4x8(),
        Some(RepackedTiles::Mxfp4(m)) if m.is_zero_copy_mapped() && m.host_heap_bytes() == 0
    ));
    assert!(matches!(
        exp0.down_proj.repacked_tile_4x8(),
        Some(RepackedTiles::Mxfp4(m)) if m.is_zero_copy_mapped() && m.host_heap_bytes() == 0
    ));

    // Run CPU prefill + decode forward pass.
    let mut cpu_state = cpu_model.create_state();
    let mut cpu_logits = vec![0.0_f32; cpu_model.config.vocab_size];
    cpu_model.forward(&[1, 3, 5], &mut cpu_state, &mut cpu_logits)?;
    assert!(cpu_logits.iter().all(|v| v.is_finite()));
    assert!(cpu_logits.iter().any(|&v| v.abs() > 1e-5));

    // Verify sparse embed+layer0 mask (no head) skips inactive layers and lm_head cleanly.
    let embed_layer0_mask = ActiveLayerMask::Range {
        start: 0,
        end: 1,
        include_embed: true,
        include_head: false,
        include_mtp: false,
    };
    let head_model = load_model_from_gguf_store_with_mask(
        Arc::clone(&cpu_dev),
        &store,
        None,
        None,
        embed_layer0_mask,
    )?;
    let [hl0, hl1] = head_model.layers.as_slice() else {
        return Err(Error::Config(
            "expected 2 layers in sparse model".to_owned(),
        ));
    };
    assert!(hl0.is_active());
    assert!(!hl1.is_active());
    assert_eq!(head_model.lm_head.out_features, 0);
    assert!(matches!(
        head_model.word_embeddings.repacked_tile_4x8(),
        Some(RepackedTiles::Kquant(k)) if k.is_zero_copy_mapped()
    ));

    // When Vulkan is available, verify GPU GraphWeights upload + host trim for Kquant & native 4.25 bpw MXFP4.
    match gpu_compute::vulkan::Context::new() {
        Ok(vk_ctx) => {
            let vk: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
            let mut gpu_model = load_model_from_gguf_store(Arc::clone(&vk), &store, None, None)?;
            let gw = gpu_model.ensure_graph_weights()?;
            let MlpWeights::Moe(gw_moe0) = &gw.layer(LayerIdx::new(0))?.mlp else {
                return Err(Error::Config(
                    "expected GPU MoeWeights on layer 0".to_owned(),
                ));
            };
            assert_eq!(gw_moe0.experts_gate.scheme, QuantSchemeTag::Mxfp4);
            assert_eq!(gw_moe0.experts_up.scheme, QuantSchemeTag::Mxfp4);
            assert_eq!(gw_moe0.experts_down.scheme, QuantSchemeTag::Mxfp4);
            // Native 4.25 bpw: 4 experts * 256 * 256 * (0.5 + 1/32) = 139_264 bytes (vs >262 KiB for Affine8).
            assert_eq!(gw_moe0.experts_gate.device_bytes(), 139_264);
            let freed = gpu_model.trim_gpu_uploaded_repacked_host_copies();
            assert!(
                freed > 0,
                "trim_gpu_uploaded_repacked_host_copies must reclaim uploaded Kquant and MXFP4 host buffers"
            );
        }
        Err(err) => {
            tracing::warn!(%err, "Vulkan unavailable; skipping GPU GraphWeights assertion");
        }
    }
    Ok(())
}

#[test]
fn test_gguf_mxfp4_type39_real_gpt_oss_20b_if_present() -> Result<()> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = match manifest_dir.parent().and_then(Path::parent) {
        Some(root) => root,
        None => manifest_dir,
    };
    let gguf_path = workspace_root.join(REAL_GPT_OSS_GGUF_REL);
    if !gguf_path.is_file() {
        return Ok(());
    }

    // 1. Zero-mmap Strata header parser must accept all 459 tensors including type-39 MXFP4.
    let file = std::fs::File::open(&gguf_path)?;
    let file_size = file.metadata()?.len();
    let strata_hdr = parse_gguf_v3_header(file, file_size, "gpt-oss-20b-Q4_K_M.gguf")?;
    assert_eq!(strata_hdr.tensors.len(), EXPECTED_GPT_OSS_TOTAL_TENSORS);

    // 2. GgufMappedStore zero-copy open + full tensor-type validation.
    let store = GgufMappedStore::open(&gguf_path)?;
    assert_eq!(store.architecture(), Some("gpt-oss"));
    assert_eq!(store.tensors().len(), EXPECTED_GPT_OSS_TOTAL_TENSORS);
    validate_gguf_tensor_types(&store)?;
    let mxfp4_count = store
        .tensors()
        .values()
        .filter(|d| d.ggml_type == GT::Mxfp4)
        .count();
    assert_eq!(mxfp4_count, EXPECTED_GPT_OSS_MXFP4_TENSORS);

    // 3. Verify expert 0 of blk.0.ffn_down_exps.weight decodes cleanly & bit-exact to Mxfp4QuantizedMat.
    let raw_all = store.tensor_bytes("blk.0.ffn_down_exps.weight")?;
    let expert_bytes = raw_all.len().div_euclid(32);
    let expert0_raw = raw_all
        .get(..expert_bytes)
        .ok_or_else(|| Error::Tensor("expert0 slice out of bounds".to_owned()))?;
    let mat = gguf_mxfp4_to_quantized_mat(expert0_raw, 2880, 2880)?;
    let mut deq_gguf = vec![0.0_f32; 2880 * 2880];
    dequant_gguf_mxfp4(expert0_raw, &mut deq_gguf)?;
    let mut deq_mat = vec![0.0_f32; 2880 * 2880];
    dequant_mxfp4(&mat.w_q, &mat.scales_e8m0, 2880, 2880, &mut deq_mat)?;
    assert!(deq_gguf.iter().all(|v| v.is_finite()));
    assert!(deq_gguf.iter().any(|&v| v.abs() > 1e-4));
    assert_eq!(deq_gguf, deq_mat);
    store.advise_tensor_dontneed("blk.0.ffn_down_exps.weight")?;

    // 4. Sparse embed-only load (0 decoder layers, low RSS) verifies full GGUF loader metadata/spec path.
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let embed_only_mask = ActiveLayerMask::Range {
        start: 0,
        end: 0,
        include_embed: true,
        include_head: false,
        include_mtp: false,
    };
    let model = load_model_from_gguf_file_with_mask(cpu_dev, &gguf_path, None, embed_only_mask)?;
    assert_eq!(model.layers.len(), 24);
    assert!(model.layers.iter().all(|l| !l.is_active()));
    assert_eq!(model.config.hidden_size, 2880);
    assert_eq!(model.config.vocab_size, 201_088);
    Ok(())
}

fn materialize_owned_mxfp4_linear(lin: &QuantLinear) -> Result<QuantLinear> {
    let Some(RepackedTiles::Mxfp4(tile)) = lin.repacked_tile_4x8() else {
        return Err(Error::Tensor(
            "expected RepackedTiles::Mxfp4 for materialization".to_owned(),
        ));
    };
    let owned = tile.to_owned_mat()?;
    Ok(QuantLinear::from_repacked_tiles(RepackedTiles::Mxfp4(
        Mxfp4Tile::Owned(owned),
    )))
}

fn verify_mxfp4_experts_bit_exact_parity(
    mapped_experts: &[ExpertBundle],
    owned_experts: &[ExpertBundle],
    num_tokens: usize,
) -> Result<()> {
    let mut rng = RomuDuoJrRand::with_seed(0x0020_3F01_CAFE);
    let in_f = 256usize;
    let out_f = 256usize;
    let x_batch = gen_seeded_f32(&mut rng, num_tokens * in_f, 1.0);
    let x_one = x_batch
        .get(..in_f)
        .ok_or_else(|| Error::InvalidShape("x_one slice".to_owned()))?;
    for (m_exp, o_exp) in mapped_experts.iter().zip(owned_experts.iter()) {
        for (m_proj, o_proj) in [
            (&m_exp.up_proj, &o_exp.up_proj),
            (&m_exp.gate_proj, &o_exp.gate_proj),
            (&m_exp.down_proj, &o_exp.down_proj),
        ] {
            let (Some(m_tile), Some(o_tile)) =
                (m_proj.repacked_tile_4x8(), o_proj.repacked_tile_4x8())
            else {
                return Err(Error::Tensor("missing tiles".to_owned()));
            };
            let mut row_mapped = vec![0.0_f32; in_f];
            let mut row_owned = vec![0.0_f32; in_f];
            for row in [0usize, 13, 127, 255] {
                m_tile.dequant_row(row, &mut row_mapped)?;
                o_tile.dequant_row(row, &mut row_owned)?;
                assert_eq!(row_mapped, row_owned, "dequant_row {row} must be bit-exact");
            }
            let mut qmv_mapped = vec![0.0_f32; out_f];
            let mut qmv_owned = vec![0.0_f32; out_f];
            m_tile.qmv(x_one, &mut qmv_mapped)?;
            o_tile.qmv(x_one, &mut qmv_owned)?;
            assert_eq!(qmv_mapped, qmv_owned, "qmv must be bit-exact");

            let mut range_mapped = vec![0.0_f32; 91];
            let mut range_owned = vec![0.0_f32; 91];
            m_tile.qmv_row_range(37, 91, x_one, &mut range_mapped)?;
            o_tile.qmv_row_range(37, 91, x_one, &mut range_owned)?;
            assert_eq!(range_mapped, range_owned, "qmv_row_range must be bit-exact");

            let mut batch_mapped = vec![0.0_f32; num_tokens * out_f];
            let mut batch_owned = vec![0.0_f32; num_tokens * out_f];
            m_tile.qmm(&x_batch, num_tokens, &mut batch_mapped)?;
            o_tile.qmm(&x_batch, num_tokens, &mut batch_owned)?;
            assert_eq!(batch_mapped, batch_owned, "qmm must be bit-exact");
        }
    }
    Ok(())
}

fn verify_mxfp4_gpu_upload_and_trim(
    gguf_path: &Path,
    expected_expert_proj_count: usize,
) -> Result<()> {
    match gpu_compute::vulkan::Context::new() {
        Ok(vk_ctx) => {
            let vk: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
            let mut gpu_model = load_model_from_gguf_file(Arc::clone(&vk), gguf_path, None)?;
            flm_safetensors::advise::reset_advise_syscall_count();
            let gw = gpu_model.ensure_graph_weights()?;
            let upload_advise_calls = flm_safetensors::advise::advise_syscall_count();
            assert!(
                upload_advise_calls
                    >= u64::try_from(expected_expert_proj_count)
                        .map_err(|e| Error::Tensor(e.to_string()))?,
                "GPU GraphWeights upload must advise MADV_DONTNEED per mapped MXFP4 expert projection (got {upload_advise_calls})"
            );
            let MlpWeights::Moe(gw_moe0) = &gw.layer(LayerIdx::new(0))?.mlp else {
                return Err(Error::Config(
                    "expected GPU MoeWeights on layer 0".to_owned(),
                ));
            };
            assert_eq!(gw_moe0.experts_gate.scheme, QuantSchemeTag::Mxfp4);
            let freed = gpu_model.trim_gpu_uploaded_repacked_host_copies();
            assert!(freed > 0);
            let MlpModule::Moe(trimmed_moe0) = &gpu_model
                .layers
                .first()
                .ok_or_else(|| Error::Config("missing trimmed layer 0".to_owned()))?
                .mlp
            else {
                return Err(Error::Config("expected trimmed MoE layer 0".to_owned()));
            };
            let trimmed_exp0 = trimmed_moe0
                .experts
                .first()
                .ok_or_else(|| Error::Config("missing trimmed expert 0".to_owned()))?;
            assert!(matches!(
                trimmed_exp0.gate_proj.repacked_tile_4x8(),
                Some(RepackedTiles::Mxfp4(m)) if m.is_empty() && !m.is_zero_copy_mapped()
            ));
        }
        Err(err) => {
            tracing::warn!(%err, "Vulkan unavailable; skipping GPU upload MADV_DONTNEED assertion");
        }
    }
    Ok(())
}

#[test]
fn test_l203f1_zero_copy_mxfp4_gguf_mmap_no_heap_dup_and_bit_exact_parity() -> Result<()> {
    const EXPECTED_EXPERT_PROJ_BYTES: usize =
        256 * 256_usize.div_euclid(32) * GGUF_MXFP4_BLOCK_BYTES;
    const EXPECTED_EXPERT_PROJ_COUNT: usize = 2 * 4 * 3;
    const NUM_TOKENS: usize = 7;

    let tmp_dir = tempfile::tempdir()?;
    let gguf_path = tmp_dir.path().join("synthetic-gpt-oss-mxfp4.gguf");
    let raw_gguf = build_synthetic_gpt_oss_mxfp4_gguf_bytes()?;
    std::fs::write(&gguf_path, &raw_gguf)?;

    // 1. Load directly via disk mmap (MmapSource) and assert 0 B heap duplication across all MXFP4 experts.
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let mapped_model = load_model_from_gguf_file(Arc::clone(&cpu_dev), &gguf_path, None)?;

    let mut total_expert_heap_bytes = 0usize;
    let mut total_expert_logical_bytes = 0usize;
    let mut checked_projs = 0usize;
    let mut owned_model = load_model_from_gguf_file(Arc::clone(&cpu_dev), &gguf_path, None)?;

    for (layer, owned_layer) in mapped_model
        .layers
        .iter()
        .zip(owned_model.layers.iter_mut())
    {
        let (MlpModule::Moe(moe), MlpModule::Moe(owned_moe)) = (&layer.mlp, &mut owned_layer.mlp)
        else {
            return Err(Error::Config(
                "expected MoE layers in synthetic gpt-oss".to_owned(),
            ));
        };
        for (exp, owned_exp) in moe.experts.iter().zip(owned_moe.experts.iter_mut()) {
            for (proj, owned_proj) in [
                (&exp.up_proj, &mut owned_exp.up_proj),
                (&exp.gate_proj, &mut owned_exp.gate_proj),
                (&exp.down_proj, &mut owned_exp.down_proj),
            ] {
                let Some(tile) = proj.repacked_tile_4x8() else {
                    return Err(Error::Tensor(
                        "missing RepackedTiles on MXFP4 expert".to_owned(),
                    ));
                };
                let RepackedTiles::Mxfp4(mxfp4_tile) = tile else {
                    return Err(Error::Tensor(
                        "expected RepackedTiles::Mxfp4 on expert".to_owned(),
                    ));
                };
                assert!(
                    mxfp4_tile.is_zero_copy_mapped(),
                    "MXFP4 GGUF expert projection must be zero-copy MappedGguf, not eager heap copy"
                );
                assert_eq!(
                    mxfp4_tile.host_heap_bytes(),
                    0,
                    "zero-copy MappedGguf MXFP4 projection must allocate 0 B of RssAnon heap"
                );
                assert_eq!(tile.host_heap_bytes(), 0);
                assert_eq!(
                    mxfp4_tile.resident_weight_bytes(),
                    EXPECTED_EXPERT_PROJ_BYTES
                );
                total_expert_heap_bytes =
                    total_expert_heap_bytes.saturating_add(tile.host_heap_bytes());
                total_expert_logical_bytes =
                    total_expert_logical_bytes.saturating_add(tile.resident_weight_bytes());
                checked_projs += 1;

                *owned_proj = materialize_owned_mxfp4_linear(proj)?;
                let Some(RepackedTiles::Mxfp4(owned_mxfp4)) = owned_proj.repacked_tile_4x8() else {
                    return Err(Error::Tensor(
                        "expected materialized Owned Mxfp4Tile".to_owned(),
                    ));
                };
                assert!(!owned_mxfp4.is_zero_copy_mapped());
                assert_eq!(owned_mxfp4.host_heap_bytes(), EXPECTED_EXPERT_PROJ_BYTES);
            }
        }
    }
    assert_eq!(checked_projs, EXPECTED_EXPERT_PROJ_COUNT);
    assert_eq!(
        total_expert_heap_bytes, 0,
        "all 24 MXFP4 expert projections combined must hold 0 B of duplicate RssAnon heap"
    );
    assert_eq!(
        total_expert_logical_bytes,
        EXPECTED_EXPERT_PROJ_COUNT * EXPECTED_EXPERT_PROJ_BYTES
    );

    // 2. Bit-exact parity between zero-copy MappedGguf and eager Owned across dequant_row/qmv/qmv_row_range/qmm.
    let (MlpModule::Moe(moe0), MlpModule::Moe(owned_moe0)) = (
        &mapped_model
            .layers
            .first()
            .ok_or_else(|| Error::Config("missing layer 0".to_owned()))?
            .mlp,
        &owned_model
            .layers
            .first()
            .ok_or_else(|| Error::Config("missing owned layer 0".to_owned()))?
            .mlp,
    ) else {
        return Err(Error::Config("expected layer 0 MoE".to_owned()));
    };
    verify_mxfp4_experts_bit_exact_parity(&moe0.experts, &owned_moe0.experts, NUM_TOKENS)?;

    // 3. Streamed SlotPool copy_bundle_bytes_into: byte-exact parity + real OS MADV_DONTNEED syscalls.
    let mapped_exp0: &ExpertBundle = moe0
        .experts
        .first()
        .ok_or_else(|| Error::Config("missing mapped expert 0".to_owned()))?;
    let owned_exp0: &ExpertBundle = owned_moe0
        .experts
        .first()
        .ok_or_else(|| Error::Config("missing owned expert 0".to_owned()))?;
    assert_eq!(mapped_exp0.bundle_bytes(), owned_exp0.bundle_bytes());
    let mut mapped_slot = vec![0_u8; mapped_exp0.bundle_bytes()];
    let mut owned_slot = vec![0_u8; owned_exp0.bundle_bytes()];
    flm_safetensors::advise::reset_advise_syscall_count();
    let written_m = mapped_exp0.copy_bundle_bytes_into(&mut mapped_slot)?;
    let slot_advise_calls = flm_safetensors::advise::advise_syscall_count();
    let written_o = owned_exp0.copy_bundle_bytes_into(&mut owned_slot)?;
    assert_eq!(written_m, written_o);
    assert_eq!(
        mapped_slot, owned_slot,
        "streamed MappedGguf slot bundle bytes must match Owned repacked bundle byte-for-byte"
    );
    assert!(
        slot_advise_calls >= 3,
        "copy_bundle_bytes_into must issue OS MADV_DONTNEED on all 3 mapped MXFP4 projections (got {slot_advise_calls})"
    );

    // 4. Full Model::forward prefill + 2-step decode bit-exact parity vs Owned model.
    let mut mapped_state = mapped_model.create_state();
    let mut owned_state = owned_model.create_state();
    let vocab = mapped_model.config.vocab_size;
    let (mut m_logits, mut o_logits) = (vec![0.0_f32; vocab], vec![0.0_f32; vocab]);
    mapped_model.forward(&[1, 3, 5, 7], &mut mapped_state, &mut m_logits)?;
    owned_model.forward(&[1, 3, 5, 7], &mut owned_state, &mut o_logits)?;
    assert_eq!(m_logits, o_logits, "prefill logits must be bit-exact");
    for tok in [2_u32, 9_u32] {
        mapped_model.forward(&[tok], &mut mapped_state, &mut m_logits)?;
        owned_model.forward(&[tok], &mut owned_state, &mut o_logits)?;
        assert_eq!(
            m_logits, o_logits,
            "decode token {tok} logits must be bit-exact"
        );
    }

    // 5. GPU AllResident streaming bank upload + MADV_DONTNEED + host trim (when Vulkan is present).
    verify_mxfp4_gpu_upload_and_trim(&gguf_path, EXPECTED_EXPERT_PROJ_COUNT)
}

const QWEN35_TEST_HIDDEN: usize = 64;
const QWEN35_TEST_VOCAB: usize = 16;
const QWEN35_TEST_INTER: usize = 64;
const QWEN35_TEST_CONV_K: usize = 4;

struct SyntheticQwen35Gguf {
    bytes: Vec<u8>,
    dt_vals: Vec<f32>,
}

fn build_qwen35_split_qkv_gguf(kh: usize, nh: usize, hd: usize) -> Result<SyntheticQwen35Gguf> {
    let pd = nh * hd;
    let qkv_rows = (2 * kh + nh) * hd;
    let hidden_dim_u64 =
        u64::try_from(QWEN35_TEST_HIDDEN).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let vocab_dim_u64 =
        u64::try_from(QWEN35_TEST_VOCAB).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let inter_dim_u64 =
        u64::try_from(QWEN35_TEST_INTER).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let num_heads_u64 = u64::try_from(nh).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let head_dim_u64 = u64::try_from(hd).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let proj_dim_u64 = u64::try_from(pd).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let qkv_rows_u64 = u64::try_from(qkv_rows).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let conv_kernel_u64 =
        u64::try_from(QWEN35_TEST_CONV_K).map_err(|e| Error::InvalidShape(e.to_string()))?;

    // Distinct per-row values in attn_qkv.weight (Q8_0 exact integers) and ssm_conv1d.weight (F32).
    let mut qkv_weights_f32 = Vec::with_capacity(qkv_rows * QWEN35_TEST_HIDDEN);
    let mut conv_weights_f32 = Vec::with_capacity(qkv_rows * QWEN35_TEST_CONV_K);
    for row in 0..qkv_rows {
        let marker =
            f32::from(u16::try_from(row + 1).map_err(|e| Error::InvalidShape(e.to_string()))?);
        qkv_weights_f32.extend(std::iter::repeat_n(marker, QWEN35_TEST_HIDDEN));
        conv_weights_f32.extend(std::iter::repeat_n(marker, QWEN35_TEST_CONV_K));
    }
    let mut dt_vals = Vec::with_capacity(nh);
    for h_idx in 0..nh {
        let v = u16::try_from((h_idx + 1) * 10).map_err(|e| Error::InvalidShape(e.to_string()))?;
        dt_vals.push(f32::from(v));
    }
    let ones_h = vec![1.0_f32; QWEN35_TEST_HIDDEN];
    let zeros_h_v = vec![0.1_f32; QWEN35_TEST_HIDDEN * QWEN35_TEST_VOCAB];
    let zeros_h_pd = vec![0.1_f32; QWEN35_TEST_HIDDEN * pd];
    let zeros_h_nh = vec![0.1_f32; QWEN35_TEST_HIDDEN * nh];
    let zeros_h_i = vec![0.1_f32; QWEN35_TEST_HIDDEN * QWEN35_TEST_INTER];
    let neg_a = vec![-1.0_f32; nh];
    let ones_hd = vec![1.0_f32; hd];

    let entries: Vec<(String, Vec<u64>, GT, Vec<u8>)> = vec![
        (
            "token_embd.weight".to_owned(),
            vec![hidden_dim_u64, vocab_dim_u64],
            GT::F32,
            encode_f32(&zeros_h_v),
        ),
        (
            "output_norm.weight".to_owned(),
            vec![hidden_dim_u64],
            GT::F32,
            encode_f32(&ones_h),
        ),
        (
            "output.weight".to_owned(),
            vec![hidden_dim_u64, vocab_dim_u64],
            GT::F32,
            encode_f32(&zeros_h_v),
        ),
        (
            "blk.0.attn_norm.weight".to_owned(),
            vec![hidden_dim_u64],
            GT::F32,
            encode_f32(&ones_h),
        ),
        (
            "blk.0.post_attention_norm.weight".to_owned(),
            vec![hidden_dim_u64],
            GT::F32,
            encode_f32(&ones_h),
        ),
        (
            "blk.0.attn_qkv.weight".to_owned(),
            vec![hidden_dim_u64, qkv_rows_u64],
            GT::Q8_0,
            encode_q8_0(&qkv_weights_f32),
        ),
        (
            "blk.0.attn_gate.weight".to_owned(),
            vec![hidden_dim_u64, proj_dim_u64],
            GT::F32,
            encode_f32(&zeros_h_pd),
        ),
        (
            "blk.0.ssm_alpha.weight".to_owned(),
            vec![hidden_dim_u64, num_heads_u64],
            GT::F32,
            encode_f32(&zeros_h_nh),
        ),
        (
            "blk.0.ssm_beta.weight".to_owned(),
            vec![hidden_dim_u64, num_heads_u64],
            GT::F32,
            encode_f32(&zeros_h_nh),
        ),
        (
            "blk.0.ssm_out.weight".to_owned(),
            vec![proj_dim_u64, hidden_dim_u64],
            GT::F32,
            encode_f32(&zeros_h_pd),
        ),
        (
            "blk.0.ssm_conv1d.weight".to_owned(),
            vec![conv_kernel_u64, qkv_rows_u64],
            GT::F32,
            encode_f32(&conv_weights_f32),
        ),
        (
            "blk.0.ssm_a".to_owned(),
            vec![num_heads_u64],
            GT::F32,
            encode_f32(&neg_a),
        ),
        (
            "blk.0.ssm_dt.bias".to_owned(),
            vec![num_heads_u64],
            GT::F32,
            encode_f32(&dt_vals),
        ),
        (
            "blk.0.ssm_norm.weight".to_owned(),
            vec![head_dim_u64],
            GT::F32,
            encode_f32(&ones_hd),
        ),
        (
            "blk.0.ffn_gate.weight".to_owned(),
            vec![hidden_dim_u64, inter_dim_u64],
            GT::F32,
            encode_f32(&zeros_h_i),
        ),
        (
            "blk.0.ffn_up.weight".to_owned(),
            vec![hidden_dim_u64, inter_dim_u64],
            GT::F32,
            encode_f32(&zeros_h_i),
        ),
        (
            "blk.0.ffn_down.weight".to_owned(),
            vec![inter_dim_u64, hidden_dim_u64],
            GT::F32,
            encode_f32(&zeros_h_i),
        ),
    ];

    let meta_heads = u32::try_from(nh).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let meta_head_dim = u32::try_from(hd).map_err(|e| Error::InvalidShape(e.to_string()))?;
    let meta = vec![
        ("general.architecture", MV::String("qwen35".to_owned())),
        ("qwen35.block_count", MV::U32(1)),
        ("qwen35.embedding_length", MV::U32(64)),
        ("qwen35.context_length", MV::U32(128)),
        ("qwen35.vocab_size", MV::U32(16)),
        ("qwen35.feed_forward_length", MV::U32(64)),
        ("qwen35.attention.head_count", MV::U32(4)),
        ("qwen35.attention.head_count_kv", MV::U32(2)),
        ("qwen35.attention.key_length", MV::U32(16)),
        ("qwen35.attention.value_length", MV::U32(16)),
        ("qwen35.full_attention_interval", MV::U32(4)),
        ("qwen35.ssm.conv_kernel", MV::U32(4)),
        ("qwen35.ssm.state_size", MV::U32(meta_head_dim)),
        (
            "qwen35.ssm.group_count",
            MV::U32(u32::try_from(kh).map_err(|e| Error::InvalidShape(e.to_string()))?),
        ),
        ("qwen35.ssm.time_step_rank", MV::U32(meta_heads)),
        ("qwen35.ssm.inner_size", MV::U32(meta_heads * meta_head_dim)),
    ];
    let refs: Vec<_> = entries
        .iter()
        .map(|(n, d, g, b)| (n.as_str(), d.as_slice(), *g, b.as_slice()))
        .collect();
    let bytes = build_gguf_v3_bytes(&meta, &refs, GGUF_DEFAULT_ALIGNMENT)?;
    Ok(SyntheticQwen35Gguf { bytes, dt_vals })
}

fn verify_qwen35_split_qkv_tiled_case(kh: usize, nh: usize, hd: usize) -> Result<()> {
    let rep = nh.div_euclid(kh);
    let pd = nh * hd;
    let synthetic = build_qwen35_split_qkv_gguf(kh, nh, hd)?;
    let store = Arc::new(GgufMappedStore::from_vec(synthetic.bytes)?);
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let model = load_model_from_gguf_store(cpu_dev, &store, None, None)?;
    let layer0 = model
        .layers
        .first()
        .ok_or_else(|| Error::Config("missing layer 0".to_owned()))?;
    let AttentionModule::Kda(kda) = &layer0.attention else {
        return Err(Error::Config("expected KDA layer 0".to_owned()));
    };

    // Expected tiled Q rows: [q0..q_{kh-1}] repeated `rep` times.
    let mut expected_query_markers = Vec::with_capacity(pd);
    let mut expected_key_markers = Vec::with_capacity(pd);
    for _ in 0..rep {
        for r in 0..(kh * hd) {
            let qm = u16::try_from(r + 1).map_err(|e| Error::InvalidShape(e.to_string()))?;
            let km =
                u16::try_from(kh * hd + r + 1).map_err(|e| Error::InvalidShape(e.to_string()))?;
            expected_query_markers.push(f32::from(qm));
            expected_key_markers.push(f32::from(km));
        }
    }
    let mut expected_value_markers = Vec::with_capacity(nh * hd);
    for r in 0..(nh * hd) {
        let vm =
            u16::try_from(2 * kh * hd + r + 1).map_err(|e| Error::InvalidShape(e.to_string()))?;
        expected_value_markers.push(f32::from(vm));
    }

    // 1. Verify ssm_conv1d Q/K are tiled [q0, q1, q0, q1, ...], never interleaved [q0, q0, q1, q1].
    for (row_idx, (&eq, (&ek, &ev))) in expected_query_markers
        .iter()
        .zip(
            expected_key_markers
                .iter()
                .zip(expected_value_markers.iter()),
        )
        .enumerate()
    {
        let q_conv = kda
            .q_conv_weight
            .get(row_idx * QWEN35_TEST_CONV_K)
            .copied()
            .ok_or_else(|| Error::InvalidShape("q_conv_weight OOB".to_owned()))?;
        let k_conv = kda
            .k_conv_weight
            .get(row_idx * QWEN35_TEST_CONV_K)
            .copied()
            .ok_or_else(|| Error::InvalidShape("k_conv_weight OOB".to_owned()))?;
        let v_conv = kda
            .v_conv_weight
            .get(row_idx * QWEN35_TEST_CONV_K)
            .copied()
            .ok_or_else(|| Error::InvalidShape("v_conv_weight OOB".to_owned()))?;
        assert_eq!(
            q_conv, eq,
            "kh={kh} nh={nh} rep={rep}: q_conv row {row_idx} mismatch"
        );
        assert_eq!(
            k_conv, ek,
            "kh={kh} nh={nh} rep={rep}: k_conv row {row_idx} mismatch"
        );
        assert_eq!(
            v_conv, ev,
            "kh={kh} nh={nh} rep={rep}: v_conv row {row_idx} mismatch"
        );
    }

    // 2. Verify attn_qkv.weight Q/K projection rows are tiled identically.
    let (Some(q_tile), Some(k_tile)) = (
        kda.q_proj.repacked_tile_4x8(),
        kda.k_proj.repacked_tile_4x8(),
    ) else {
        return Err(Error::Tensor(
            "expected repacked tiles on KDA q_proj/k_proj".to_owned(),
        ));
    };
    let mut q_row = vec![0.0_f32; QWEN35_TEST_HIDDEN];
    let mut k_row = vec![0.0_f32; QWEN35_TEST_HIDDEN];
    for (row_idx, (&eq, &ek)) in expected_query_markers
        .iter()
        .zip(expected_key_markers.iter())
        .enumerate()
    {
        q_tile.dequant_row(row_idx, &mut q_row)?;
        k_tile.dequant_row(row_idx, &mut k_row)?;
        let query_first = q_row
            .first()
            .copied()
            .ok_or_else(|| Error::InvalidShape("q_row empty".to_owned()))?;
        let key_first = k_row
            .first()
            .copied()
            .ok_or_else(|| Error::InvalidShape("k_row empty".to_owned()))?;
        assert!(
            (query_first - eq).abs() < 0.25,
            "kh={kh} nh={nh} rep={rep}: q_proj row {row_idx} got {query_first} expected {eq}"
        );
        assert!(
            (key_first - ek).abs() < 0.25,
            "kh={kh} nh={nh} rep={rep}: k_proj row {row_idx} got {key_first} expected {ek}"
        );
    }

    // 3. Verify ssm_dt.bias keeps interleaved per-head scalar broadcast [h0, h0, h1, h1, ...].
    let mut expected_dt = Vec::with_capacity(pd);
    for &d in &synthetic.dt_vals {
        expected_dt.extend(std::iter::repeat_n(d, hd));
    }
    assert_eq!(kda.dt_bias, expected_dt);
    Ok(())
}

#[test]
fn test_l203f3_gguf_qwen35_kda_split_qkv_tiled_heads_rep2_and_rep3() -> Result<()> {
    verify_qwen35_split_qkv_tiled_case(2, 4, 2)?;
    verify_qwen35_split_qkv_tiled_case(2, 6, 4)?;
    Ok(())
}
