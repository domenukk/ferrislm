// verification-level: V5
//! Gate R tests for lazy on-demand `mmproj-*.gguf` registration and materialization (`L203`).
//!
//! Verifies:
//! 1. Text-only `load_model_from_gguf_file` with a sibling `mmproj-*.gguf` registers vision
//!    capability (`has_vision()`) while keeping `vision_projector.is_none()` and
//!    `!is_mmproj_materialized()`, even across text-only forward passes.
//! 2. First multimodal request materializes once under concurrent access (`Arc::ptr_eq` across
//!    threads) and produces bit-identical embeddings to eager `attach_mmproj_gguf_to_model`.
//! 3. Corrupt, truncated, projection-dim-mismatched, or tensor-missing sibling `mmproj-*.gguf`
//!    files fail loudly at load time without silent fallback.
//! 4. Transient materialization failures (e.g. file moved aside before first multimodal call) are
//!    never cached in `OnceLock`, so restoring the file allows retry to succeed.
//! 5. `Model::rebind_context` preserves the deferred `mmproj` descriptor without premature decode.

#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc};

use flm_common::{Error, Result};
use flm_model::{
    ArchRegistry, TensorRole, WeightPart, loader::load_model_from_gguf_file,
    vision::attach_mmproj_gguf_to_model,
};
use flm_ops::CpuDevice;
use flm_safetensors::{
    GGUF_DEFAULT_ALIGNMENT, GgufMetadataValue, GgufTensorType, SafeTensors, build_gguf_v3_bytes,
};
use flm_testkit::tiny::llama::{LlamaVariant, TinyLlamaSpec};
use gpu_compute::ComputeDevice;

const LLAMA_HIDDEN_U64: u64 = 64;
const LLAMA_INTER_U64: u64 = 128;
const LLAMA_VOCAB_U64: u64 = 256;
const LLAMA_LAYERS: usize = 2;
const VISION_PATCH_SIZE: usize = 4;
const VISION_TEMPORAL_PATCH: usize = 1;
const VISION_HIDDEN: usize = 16;
const VISION_INTER: usize = 32;
const VISION_LAYERS: usize = 2;
const VISION_HEADS: usize = 4;
const VISION_POS_SLOTS: usize = 16;
const CONCURRENT_CALLERS: usize = 4;
const VALID_PPM_2X2: &[u8] = b"P6\n2 2\n255\n\xff\x00\x00\x00\xff\x00\x00\x00\xff\xff\xff\xff";

type TensorSpec = (String, Vec<u64>, GgufTensorType, Vec<u8>);

fn u32_from_usize(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|err| Error::InvalidShape(format!("usize->u32 overflow ({v}): {err}")))
}

fn u64_from_usize(v: usize) -> Result<u64> {
    u64::try_from(v).map_err(|err| Error::InvalidShape(format!("usize->u64 overflow ({v}): {err}")))
}

fn f32_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(size_of::<f32>()));
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn deterministic_weights(len: usize, seed: usize) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(len);
    for idx in 0..len {
        let bucket = u8::try_from((idx * 7 + seed * 13) % 29)
            .map_err(|err| Error::InvalidShape(format!("u8 bucket overflow: {err}")))?;
        out.push((f32::from(bucket) - 14.0_f32) * 0.02_f32);
    }
    Ok(out)
}

fn push_f32(specs: &mut Vec<TensorSpec>, name: String, dims: Vec<u64>, vals: &[f32]) {
    specs.push((name, dims, GgufTensorType::F32, f32_le_bytes(vals)));
}

fn write_tiny_llama_gguf(checkpoint_dir: &Path, gguf_path: &Path) -> Result<()> {
    let spec = TinyLlamaSpec::new(LlamaVariant::Llama);
    spec.create_in_dir(checkpoint_dir)?;
    let st = SafeTensors::open(checkpoint_dir.join("model.safetensors"))?;
    let namer = ArchRegistry::resolve_gguf("llama")
        .map_err(|err| Error::Config(err.to_string()))?
        .namer();
    let vocab_tokens: Vec<String> = (0..LLAMA_VOCAB_U64).map(|i| format!("<tok_{i}>")).collect();

    let metadata: Vec<(&str, GgufMetadataValue)> =
        vec![
            (
                "general.architecture",
                GgufMetadataValue::String("llama".to_owned()),
            ),
            (
                "llama.block_count",
                GgufMetadataValue::U32(u32_from_usize(LLAMA_LAYERS)?),
            ),
            ("llama.context_length", GgufMetadataValue::U32(512)),
            (
                "llama.embedding_length",
                GgufMetadataValue::U32(u32::try_from(LLAMA_HIDDEN_U64).map_err(|err| {
                    Error::InvalidShape(format!("hidden_size u32 overflow: {err}"))
                })?),
            ),
            (
                "llama.feed_forward_length",
                GgufMetadataValue::U32(u32::try_from(LLAMA_INTER_U64).map_err(|err| {
                    Error::InvalidShape(format!("inter_size u32 overflow: {err}"))
                })?),
            ),
            ("llama.attention.head_count", GgufMetadataValue::U32(2)),
            ("llama.attention.head_count_kv", GgufMetadataValue::U32(2)),
            (
                "llama.attention.layer_norm_rms_epsilon",
                GgufMetadataValue::F32(1e-5),
            ),
            ("llama.rope.freq_base", GgufMetadataValue::F32(10_000.0)),
            (
                "general.vocab_size",
                GgufMetadataValue::U32(u32::try_from(LLAMA_VOCAB_U64).map_err(|err| {
                    Error::InvalidShape(format!("vocab_size u32 overflow: {err}"))
                })?),
            ),
            (
                "tokenizer.ggml.model",
                GgufMetadataValue::String("llama".to_owned()),
            ),
            (
                "tokenizer.ggml.tokens",
                GgufMetadataValue::StringArray(vocab_tokens),
            ),
        ];

    let mut roles = vec![
        (
            TensorRole::TokenEmbedding,
            vec![LLAMA_HIDDEN_U64, LLAMA_VOCAB_U64],
        ),
        (TensorRole::FinalNorm, vec![LLAMA_HIDDEN_U64]),
        (TensorRole::LmHead, vec![LLAMA_HIDDEN_U64, LLAMA_VOCAB_U64]),
    ];
    for l in 0..LLAMA_LAYERS {
        roles.push((TensorRole::LayerInputNorm(l), vec![LLAMA_HIDDEN_U64]));
        roles.push((
            TensorRole::LayerPostAttentionNorm(l),
            vec![LLAMA_HIDDEN_U64],
        ));
        roles.push((
            TensorRole::GqaQProj(l),
            vec![LLAMA_HIDDEN_U64, LLAMA_HIDDEN_U64],
        ));
        roles.push((
            TensorRole::GqaKProj(l),
            vec![LLAMA_HIDDEN_U64, LLAMA_HIDDEN_U64],
        ));
        roles.push((
            TensorRole::GqaVProj(l),
            vec![LLAMA_HIDDEN_U64, LLAMA_HIDDEN_U64],
        ));
        roles.push((
            TensorRole::GqaOProj(l),
            vec![LLAMA_HIDDEN_U64, LLAMA_HIDDEN_U64],
        ));
        roles.push((
            TensorRole::DenseGateProj(l),
            vec![LLAMA_HIDDEN_U64, LLAMA_INTER_U64],
        ));
        roles.push((
            TensorRole::DenseUpProj(l),
            vec![LLAMA_HIDDEN_U64, LLAMA_INTER_U64],
        ));
        roles.push((
            TensorRole::DenseDownProj(l),
            vec![LLAMA_INTER_U64, LLAMA_HIDDEN_U64],
        ));
    }

    let mut specs = Vec::with_capacity(roles.len());
    for (role, dims) in roles {
        let st_name = namer
            .name(role, WeightPart::Weight)
            .ok_or_else(|| Error::Config("missing safetensors name".to_owned()))?;
        let gguf_name = namer
            .gguf_name(role, WeightPart::Weight)
            .ok_or_else(|| Error::Config("missing gguf name".to_owned()))?;
        let raw = st.tensor_bytes(&st_name.0)?.to_vec();
        specs.push((gguf_name.0, dims, GgufTensorType::BF16, raw));
    }
    let refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = specs
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.as_slice()))
        .collect();
    let gguf_bytes = build_gguf_v3_bytes(&metadata, &refs, GGUF_DEFAULT_ALIGNMENT)?;
    std::fs::write(gguf_path, gguf_bytes)?;
    Ok(())
}

fn write_synthetic_mlp_mmproj(
    path: &Path,
    projection_dim: usize,
    include_patch_embed: bool,
) -> Result<()> {
    let patch_dim = 3 * VISION_TEMPORAL_PATCH * VISION_PATCH_SIZE * VISION_PATCH_SIZE;
    let d_u64 = u64_from_usize(VISION_HIDDEN)?;
    let inter_u64 = u64_from_usize(VISION_INTER)?;
    let proj_u64 = u64_from_usize(projection_dim)?;
    let patch_dim_u64 = u64_from_usize(patch_dim)?;

    let mut specs: Vec<TensorSpec> = Vec::new();
    if include_patch_embed {
        push_f32(
            &mut specs,
            "v.patch_embd.weight".to_owned(),
            vec![patch_dim_u64, d_u64],
            &deterministic_weights(VISION_HIDDEN * patch_dim, 1)?,
        );
        push_f32(
            &mut specs,
            "v.patch_embd.bias".to_owned(),
            vec![d_u64],
            &deterministic_weights(VISION_HIDDEN, 2)?,
        );
    }
    push_f32(
        &mut specs,
        "v.position_embd.weight".to_owned(),
        vec![d_u64, u64_from_usize(VISION_POS_SLOTS)?],
        &deterministic_weights(VISION_POS_SLOTS * VISION_HIDDEN, 3)?,
    );
    push_f32(
        &mut specs,
        "v.post_ln.weight".to_owned(),
        vec![d_u64],
        &[1.0_f32; VISION_HIDDEN],
    );
    push_f32(
        &mut specs,
        "v.post_ln.bias".to_owned(),
        vec![d_u64],
        &[0.0_f32; VISION_HIDDEN],
    );

    for l in 0..VISION_LAYERS {
        push_f32(
            &mut specs,
            format!("v.blk.{l}.ln1.weight"),
            vec![d_u64],
            &[1.0_f32; VISION_HIDDEN],
        );
        push_f32(
            &mut specs,
            format!("v.blk.{l}.ln1.bias"),
            vec![d_u64],
            &[0.0_f32; VISION_HIDDEN],
        );
        for (suffix, seed_off) in [
            ("attn_q", 10),
            ("attn_k", 15),
            ("attn_v", 20),
            ("attn_out", 25),
        ] {
            push_f32(
                &mut specs,
                format!("v.blk.{l}.{suffix}.weight"),
                vec![d_u64, d_u64],
                &deterministic_weights(VISION_HIDDEN * VISION_HIDDEN, seed_off + l)?,
            );
            push_f32(
                &mut specs,
                format!("v.blk.{l}.{suffix}.bias"),
                vec![d_u64],
                &deterministic_weights(VISION_HIDDEN, seed_off + 30 + l)?,
            );
        }
        push_f32(
            &mut specs,
            format!("v.blk.{l}.ln2.weight"),
            vec![d_u64],
            &[1.0_f32; VISION_HIDDEN],
        );
        push_f32(
            &mut specs,
            format!("v.blk.{l}.ln2.bias"),
            vec![d_u64],
            &[0.0_f32; VISION_HIDDEN],
        );
        push_f32(
            &mut specs,
            format!("v.blk.{l}.ffn_up.weight"),
            vec![d_u64, inter_u64],
            &deterministic_weights(VISION_INTER * VISION_HIDDEN, 40 + l)?,
        );
        push_f32(
            &mut specs,
            format!("v.blk.{l}.ffn_up.bias"),
            vec![inter_u64],
            &deterministic_weights(VISION_INTER, 45 + l)?,
        );
        push_f32(
            &mut specs,
            format!("v.blk.{l}.ffn_down.weight"),
            vec![inter_u64, d_u64],
            &deterministic_weights(VISION_HIDDEN * VISION_INTER, 50 + l)?,
        );
        push_f32(
            &mut specs,
            format!("v.blk.{l}.ffn_down.bias"),
            vec![d_u64],
            &deterministic_weights(VISION_HIDDEN, 55 + l)?,
        );
    }

    push_f32(
        &mut specs,
        "mm.model.mlp.0.weight".to_owned(),
        vec![d_u64, proj_u64],
        &deterministic_weights(projection_dim * VISION_HIDDEN, 80)?,
    );
    push_f32(
        &mut specs,
        "mm.model.mlp.0.bias".to_owned(),
        vec![proj_u64],
        &deterministic_weights(projection_dim, 81)?,
    );
    push_f32(
        &mut specs,
        "mm.model.mlp.2.weight".to_owned(),
        vec![proj_u64, proj_u64],
        &deterministic_weights(projection_dim * projection_dim, 82)?,
    );
    push_f32(
        &mut specs,
        "mm.model.mlp.2.bias".to_owned(),
        vec![proj_u64],
        &deterministic_weights(projection_dim, 83)?,
    );

    let metadata: Vec<(&str, GgufMetadataValue)> = vec![
        (
            "general.architecture",
            GgufMetadataValue::String("clip".to_owned()),
        ),
        ("clip.has_vision_encoder", GgufMetadataValue::U32(1)),
        (
            "clip.projector_type",
            GgufMetadataValue::String("mlp".to_owned()),
        ),
        ("clip.vision.image_size", GgufMetadataValue::U32(28)),
        (
            "clip.vision.patch_size",
            GgufMetadataValue::U32(u32_from_usize(VISION_PATCH_SIZE)?),
        ),
        (
            "clip.vision.temporal_patch_size",
            GgufMetadataValue::U32(u32_from_usize(VISION_TEMPORAL_PATCH)?),
        ),
        (
            "clip.vision.embedding_length",
            GgufMetadataValue::U32(u32_from_usize(VISION_HIDDEN)?),
        ),
        (
            "clip.vision.feed_forward_length",
            GgufMetadataValue::U32(u32_from_usize(VISION_INTER)?),
        ),
        (
            "clip.vision.block_count",
            GgufMetadataValue::U32(u32_from_usize(VISION_LAYERS)?),
        ),
        (
            "clip.vision.attention.head_count",
            GgufMetadataValue::U32(u32_from_usize(VISION_HEADS)?),
        ),
        (
            "clip.vision.projection_dim",
            GgufMetadataValue::U32(u32_from_usize(projection_dim)?),
        ),
        ("clip.vision.spatial_merge_size", GgufMetadataValue::U32(1)),
        (
            "clip.vision.attention.layer_norm_epsilon",
            GgufMetadataValue::F32(1e-6),
        ),
    ];

    let refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = specs
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.as_slice()))
        .collect();
    let bytes = build_gguf_v3_bytes(&metadata, &refs, GGUF_DEFAULT_ALIGNMENT)?;
    std::fs::write(path, bytes)?;
    Ok(())
}

#[test]
fn test_lazy_mmproj_defers_text_load_materializes_once_and_matches_eager_bit_for_bit() -> Result<()>
{
    let temp = tempfile::tempdir()?;
    let st_dir = temp.path().join("st");
    let lazy_dir = temp.path().join("lazy_bundle");
    let eager_dir = temp.path().join("eager_bundle");
    std::fs::create_dir_all(&lazy_dir)?;
    std::fs::create_dir_all(&eager_dir)?;

    let lazy_model_path = lazy_dir.join("model.gguf");
    write_tiny_llama_gguf(&st_dir, &lazy_model_path)?;
    let lazy_mmproj_path = lazy_dir.join("mmproj-model-f16.gguf");
    write_synthetic_mlp_mmproj(&lazy_mmproj_path, 64, true)?;

    let eager_model_path = eager_dir.join("model.gguf");
    std::fs::copy(&lazy_model_path, &eager_model_path)?;

    let dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let lazy_model = Arc::new(load_model_from_gguf_file(
        Arc::clone(&dev),
        &lazy_model_path,
        None,
    )?);

    assert!(lazy_model.has_vision());
    assert!(lazy_model.vision_projector.is_none());
    assert!(!lazy_model.is_mmproj_materialized());
    let meta = lazy_model
        .deferred_mmproj_metadata()
        .ok_or_else(|| Error::Config("expected deferred mmproj metadata".to_owned()))?;
    assert_eq!(meta.projector_kind.canonical_name(), "llava_clip");
    assert_eq!(meta.vision_config.out_hidden_size, 64);

    // Text-only forward must NOT materialize the vision tower.
    let mut state = lazy_model.create_state();
    let mut logits = vec![0.0_f32; lazy_model.config.vocab_size];
    lazy_model.forward(&[1, 2], &mut state, &mut logits)?;
    assert!(logits.iter().all(|v| v.is_finite()));
    assert!(
        !lazy_model.is_mmproj_materialized(),
        "text-only forward must keep mmproj unmaterialized"
    );

    // Concurrent first multimodal calls must materialize once and return the exact same Arc tower.
    let mut handles = Vec::with_capacity(CONCURRENT_CALLERS);
    for _ in 0..CONCURRENT_CALLERS {
        let model_ref = Arc::clone(&lazy_model);
        handles.push(std::thread::spawn(move || -> Result<(usize, Vec<f32>)> {
            let tower = model_ref.ensure_vision_tower()?;
            let ptr_addr = Arc::as_ptr(&tower) as usize;
            let emb = model_ref.encode_image_bytes(VALID_PPM_2X2, 2, 2)?;
            Ok((ptr_addr, emb))
        }));
    }
    let mut first_ptr: Option<usize> = None;
    let mut first_emb: Option<Vec<f32>> = None;
    for handle in handles {
        let (ptr_addr, emb) = handle.join().map_err(|panic_payload| {
            Error::Compute(format!(
                "lazy mmproj worker thread panicked: {panic_payload:?}"
            ))
        })??;
        if let Some(expected_ptr) = first_ptr {
            assert_eq!(
                ptr_addr, expected_ptr,
                "single-flight OnceLock must share one Arc<GenericVisionTower>"
            );
        } else {
            first_ptr = Some(ptr_addr);
        }
        if let Some(ref expected_emb) = first_emb {
            assert_eq!(&emb, expected_emb);
        } else {
            first_emb = Some(emb);
        }
    }
    assert!(lazy_model.is_mmproj_materialized());
    let lazy_emb =
        first_emb.ok_or_else(|| Error::Compute("missing lazy embedding result".to_owned()))?;

    // Compare bit-for-bit against eager attach_mmproj_gguf_to_model.
    let mut eager_model = load_model_from_gguf_file(dev, &eager_model_path, None)?;
    assert!(!eager_model.has_vision());
    attach_mmproj_gguf_to_model(&mut eager_model, &lazy_mmproj_path)?;
    assert!(eager_model.has_vision());
    assert!(eager_model.is_mmproj_materialized());
    let eager_emb = eager_model.encode_image_bytes(VALID_PPM_2X2, 2, 2)?;
    assert_eq!(lazy_emb, eager_emb);
    Ok(())
}

#[test]
fn test_lazy_mmproj_fails_loudly_at_load_on_corrupt_mismatched_or_incomplete_files() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let st_dir = temp.path().join("st");
    let dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());

    // 1. Corrupt/truncated sibling mmproj-*.gguf
    let corrupt_dir = temp.path().join("corrupt");
    std::fs::create_dir_all(&corrupt_dir)?;
    let corrupt_model = corrupt_dir.join("model.gguf");
    write_tiny_llama_gguf(&st_dir, &corrupt_model)?;
    std::fs::write(corrupt_dir.join("mmproj-bad.gguf"), b"GGUF\x03\x00\x00\x00")?;
    let corrupt_err = load_model_from_gguf_file(Arc::clone(&dev), &corrupt_model, None)
        .expect_err("corrupt sibling mmproj must fail loudly at load time");
    assert_ne!(corrupt_err.to_string(), "");

    // 2. Mismatched projection_dim (32 != 64)
    let mismatch_dir = temp.path().join("mismatch");
    std::fs::create_dir_all(&mismatch_dir)?;
    let mismatch_model = mismatch_dir.join("model.gguf");
    std::fs::copy(&corrupt_model, &mismatch_model)?;
    write_synthetic_mlp_mmproj(&mismatch_dir.join("mmproj-dim32.gguf"), 32, true)?;
    let mismatch_err = load_model_from_gguf_file(Arc::clone(&dev), &mismatch_model, None)
        .expect_err("mismatched projection_dim must fail loudly at load time");
    assert!(matches!(mismatch_err, Error::Config(_)));

    // 3. Missing required v.patch_embd.weight tensor
    let missing_dir = temp.path().join("missing_patch");
    std::fs::create_dir_all(&missing_dir)?;
    let missing_model = missing_dir.join("model.gguf");
    std::fs::copy(&corrupt_model, &missing_model)?;
    write_synthetic_mlp_mmproj(&missing_dir.join("mmproj-nopatch.gguf"), 64, false)?;
    let missing_err = load_model_from_gguf_file(dev, &missing_model, None)
        .expect_err("mmproj missing v.patch_embd.weight must fail loudly at load time");
    assert!(matches!(missing_err, Error::Tensor(_)));
    Ok(())
}

#[test]
fn test_lazy_mmproj_transient_error_is_retryable_and_rebind_context_preserves_deferred()
-> Result<()> {
    let temp = tempfile::tempdir()?;
    let st_dir = temp.path().join("st");
    let bundle_dir = temp.path().join("bundle");
    std::fs::create_dir_all(&bundle_dir)?;

    let model_path = bundle_dir.join("model.gguf");
    write_tiny_llama_gguf(&st_dir, &model_path)?;
    let mmproj_path = bundle_dir.join("mmproj-model-f16.gguf");
    write_synthetic_mlp_mmproj(&mmproj_path, 64, true)?;

    let dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let model = load_model_from_gguf_file(Arc::clone(&dev), &model_path, None)?;
    assert!(model.has_vision() && !model.is_mmproj_materialized());

    // Rebinding context must preserve deferred_mmproj without triggering premature decode.
    let rebound = model.rebind_context(Arc::new(CpuDevice::new()));
    assert!(rebound.has_vision());
    assert!(!rebound.is_mmproj_materialized());

    // Move mmproj file aside to simulate transient I/O error on first multimodal request.
    let backup_path = temp.path().join("mmproj-backup.gguf");
    std::fs::rename(&mmproj_path, &backup_path)?;
    let transient_err = rebound
        .ensure_vision_projector()
        .expect_err("missing mmproj on disk must fail loudly");
    assert_ne!(transient_err.to_string(), "");
    assert!(
        !rebound.is_mmproj_materialized(),
        "failed materialization must never poison OnceLock"
    );

    // Restore mmproj file and verify retry succeeds cleanly.
    std::fs::rename(&backup_path, &mmproj_path)?;
    let emb = rebound.encode_image_bytes(VALID_PPM_2X2, 2, 2)?;
    assert!(rebound.is_mmproj_materialized());
    assert!(!emb.is_empty() && emb.iter().all(|v| v.is_finite()));
    Ok(())
}
