// verification-level: V5
//! Acceptance tests for `L145.C.1`: GGUF multimodal projector (`mmproj-*.gguf`) loading (`docs/design/llama_cpp_parity_ecosystem.md` §5.2–§5.3).
//!
//! Verifies:
//! 1. `MmprojTensorRole` and `MmprojTensorNamer` resolve canonical `v.*` / `mm.*` and alias
//!    `clip.vision.*` / `mm.model.*` tensor names in `GgufMappedStore`.
//! 2. `load_mmproj_from_gguf_file` and `load_mmproj_from_gguf_store` load `mmproj-*.gguf` files
//!    across projector families (`qwen2.5vl_merger`, `mlp`, `gemma3`, `llama4`) and run
//!    `GenericVisionTower::forward_cpu` with the documented post-merger token counts.
//! 3. `load_model_from_gguf_file` automatically discovers, validates, and attaches a sibling
//!    `mmproj-*.gguf` projector to `Model`.
//! 4. Unknown `clip.projector_type` or mismatched `clip.vision.projection_dim` fails loudly with `Error::Config`.
#![cfg(test)]

use std::{path::Path, sync::Arc};

use flm_common::Error;
use flm_model::{
    ArchRegistry, TensorRole, WeightPart,
    loader::load_model_from_gguf_file,
    vision::{
        MmprojTensorNamer, MmprojTensorRole, ProjectorKind, attach_mmproj_gguf_to_model,
        load_mmproj_from_gguf_file,
    },
};
use flm_safetensors::{
    GGUF_DEFAULT_ALIGNMENT, GgufMappedStore, GgufMetadataValue, GgufTensorType, SafeTensors,
    build_gguf_v3_bytes,
};
use flm_testkit::tiny::llama::{LlamaVariant, TinyLlamaSpec};

fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn to_u32(v: usize) -> u32 {
    match u32::try_from(v).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u32::MAX,
    }
}

fn to_u64(v: usize) -> u64 {
    match u64::try_from(v).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    }
}

struct SyntheticMmprojParams<'a> {
    path: &'a Path,
    projector_type: &'a str,
    patch_size: usize,
    temporal_patch_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_layers: usize,
    num_heads: usize,
    projection_dim: usize,
    spatial_merge_size: usize,
    use_clip_vision_alias_and_fused_qkv: bool,
}

fn deterministic_f32_vec(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let rem_u8 = match u8::try_from((i * 7 + seed * 13) % 29).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (f32::from(rem_u8) - 14.0_f32) * 0.02_f32
        })
        .collect()
}

type TensorSpec = (String, Vec<u64>, GgufTensorType, Vec<u8>);

fn push_spec_f32(specs: &mut Vec<TensorSpec>, name: String, dims: Vec<u64>, vals: &[f32]) {
    specs.push((name, dims, GgufTensorType::F32, f32_slice_to_le_bytes(vals)));
}

fn build_encoder_specs(p: &SyntheticMmprojParams<'_>, specs: &mut Vec<TensorSpec>) {
    let patch_dim = 3 * p.temporal_patch_size * p.patch_size * p.patch_size;
    let prefix = if p.use_clip_vision_alias_and_fused_qkv {
        "clip.vision"
    } else {
        "v"
    };

    push_spec_f32(
        specs,
        format!("{prefix}.patch_embd.weight"),
        vec![to_u64(patch_dim), to_u64(p.hidden_size)],
        &deterministic_f32_vec(p.hidden_size * patch_dim, 1),
    );
    push_spec_f32(
        specs,
        format!("{prefix}.patch_embd.bias"),
        vec![to_u64(p.hidden_size)],
        &deterministic_f32_vec(p.hidden_size, 2),
    );
    push_spec_f32(
        specs,
        format!("{prefix}.position_embd.weight"),
        vec![to_u64(p.hidden_size), 16],
        &deterministic_f32_vec(16 * p.hidden_size, 3),
    );
    push_spec_f32(
        specs,
        format!("{prefix}.post_ln.weight"),
        vec![to_u64(p.hidden_size)],
        &vec![1.0_f32; p.hidden_size],
    );
    push_spec_f32(
        specs,
        format!("{prefix}.post_ln.bias"),
        vec![to_u64(p.hidden_size)],
        &vec![0.0_f32; p.hidden_size],
    );

    for l in 0..p.num_layers {
        push_spec_f32(
            specs,
            format!("{prefix}.blk.{l}.ln1.weight"),
            vec![to_u64(p.hidden_size)],
            &vec![1.0_f32; p.hidden_size],
        );
        push_spec_f32(
            specs,
            format!("{prefix}.blk.{l}.ln1.bias"),
            vec![to_u64(p.hidden_size)],
            &vec![0.0_f32; p.hidden_size],
        );
        if p.use_clip_vision_alias_and_fused_qkv {
            push_spec_f32(
                specs,
                format!("{prefix}.blk.{l}.attn_qkv.weight"),
                vec![to_u64(p.hidden_size), to_u64(3 * p.hidden_size)],
                &deterministic_f32_vec(3 * p.hidden_size * p.hidden_size, 10 + l),
            );
            push_spec_f32(
                specs,
                format!("{prefix}.blk.{l}.attn_qkv.bias"),
                vec![to_u64(3 * p.hidden_size)],
                &deterministic_f32_vec(3 * p.hidden_size, 20 + l),
            );
        } else {
            push_spec_f32(
                specs,
                format!("{prefix}.blk.{l}.attn_q.weight"),
                vec![to_u64(p.hidden_size), to_u64(p.hidden_size)],
                &deterministic_f32_vec(p.hidden_size * p.hidden_size, 10 + l),
            );
            push_spec_f32(
                specs,
                format!("{prefix}.blk.{l}.attn_k.weight"),
                vec![to_u64(p.hidden_size), to_u64(p.hidden_size)],
                &deterministic_f32_vec(p.hidden_size * p.hidden_size, 11 + l),
            );
            push_spec_f32(
                specs,
                format!("{prefix}.blk.{l}.attn_v.weight"),
                vec![to_u64(p.hidden_size), to_u64(p.hidden_size)],
                &deterministic_f32_vec(p.hidden_size * p.hidden_size, 12 + l),
            );
        }
        push_spec_f32(
            specs,
            format!("{prefix}.blk.{l}.attn_out.weight"),
            vec![to_u64(p.hidden_size), to_u64(p.hidden_size)],
            &deterministic_f32_vec(p.hidden_size * p.hidden_size, 30 + l),
        );
        push_spec_f32(
            specs,
            format!("{prefix}.blk.{l}.ln2.weight"),
            vec![to_u64(p.hidden_size)],
            &vec![1.0_f32; p.hidden_size],
        );
        push_spec_f32(
            specs,
            format!("{prefix}.blk.{l}.ln2.bias"),
            vec![to_u64(p.hidden_size)],
            &vec![0.0_f32; p.hidden_size],
        );
        push_spec_f32(
            specs,
            format!("{prefix}.blk.{l}.ffn_up.weight"),
            vec![to_u64(p.hidden_size), to_u64(p.intermediate_size)],
            &deterministic_f32_vec(p.intermediate_size * p.hidden_size, 40 + l),
        );
        push_spec_f32(
            specs,
            format!("{prefix}.blk.{l}.ffn_down.weight"),
            vec![to_u64(p.intermediate_size), to_u64(p.hidden_size)],
            &deterministic_f32_vec(p.hidden_size * p.intermediate_size, 50 + l),
        );
    }
}

fn build_merger_specs(p: &SyntheticMmprojParams<'_>, specs: &mut Vec<TensorSpec>) {
    match p.projector_type {
        "qwen2.5vl_merger" | "llama4" | "internvl" => {
            let merged_dim = p.hidden_size * p.spatial_merge_size * p.spatial_merge_size;
            push_spec_f32(
                specs,
                "mm.0.norm.weight".to_owned(),
                vec![to_u64(merged_dim)],
                &vec![1.0_f32; merged_dim],
            );
            push_spec_f32(
                specs,
                "mm.0.norm.bias".to_owned(),
                vec![to_u64(merged_dim)],
                &vec![0.0_f32; merged_dim],
            );
            push_spec_f32(
                specs,
                "mm.0.weight".to_owned(),
                vec![to_u64(merged_dim), to_u64(merged_dim)],
                &deterministic_f32_vec(merged_dim * merged_dim, 60),
            );
            push_spec_f32(
                specs,
                "mm.0.bias".to_owned(),
                vec![to_u64(merged_dim)],
                &deterministic_f32_vec(merged_dim, 61),
            );
            push_spec_f32(
                specs,
                "mm.2.weight".to_owned(),
                vec![to_u64(merged_dim), to_u64(p.projection_dim)],
                &deterministic_f32_vec(p.projection_dim * merged_dim, 62),
            );
            push_spec_f32(
                specs,
                "mm.2.bias".to_owned(),
                vec![to_u64(p.projection_dim)],
                &deterministic_f32_vec(p.projection_dim, 63),
            );
        }
        "gemma3" | "siglip" => {
            push_spec_f32(
                specs,
                "mm.0.norm.weight".to_owned(),
                vec![to_u64(p.hidden_size)],
                &vec![1.0_f32; p.hidden_size],
            );
            push_spec_f32(
                specs,
                "mm.linear.weight".to_owned(),
                vec![to_u64(p.hidden_size), to_u64(p.projection_dim)],
                &deterministic_f32_vec(p.projection_dim * p.hidden_size, 70),
            );
        }
        _ => {
            // 2-layer MLP without spatial merge (`mlp`, `pixtral`)
            push_spec_f32(
                specs,
                "mm.model.mlp.0.weight".to_owned(),
                vec![to_u64(p.hidden_size), to_u64(p.projection_dim)],
                &deterministic_f32_vec(p.projection_dim * p.hidden_size, 80),
            );
            push_spec_f32(
                specs,
                "mm.model.mlp.0.bias".to_owned(),
                vec![to_u64(p.projection_dim)],
                &deterministic_f32_vec(p.projection_dim, 81),
            );
            push_spec_f32(
                specs,
                "mm.model.mlp.2.weight".to_owned(),
                vec![to_u64(p.projection_dim), to_u64(p.projection_dim)],
                &deterministic_f32_vec(p.projection_dim * p.projection_dim, 82),
            );
            push_spec_f32(
                specs,
                "mm.model.mlp.2.bias".to_owned(),
                vec![to_u64(p.projection_dim)],
                &deterministic_f32_vec(p.projection_dim, 83),
            );
        }
    }
}

/// Write a synthetic `mmproj-*.gguf` file with configurable `clip.projector_type`,
/// vision dimensions, and either fused `attn_qkv` (`clip.vision.*` alias) or split `attn_q/k/v` (`v.*` canonical) names.
fn write_synthetic_mmproj_gguf(p: &SyntheticMmprojParams<'_>) {
    let metadata: Vec<(&str, GgufMetadataValue)> = vec![
        (
            "general.architecture",
            GgufMetadataValue::String("clip".to_owned()),
        ),
        ("clip.has_vision_encoder", GgufMetadataValue::U32(1)),
        (
            "clip.projector_type",
            GgufMetadataValue::String(p.projector_type.to_owned()),
        ),
        ("clip.vision.image_size", GgufMetadataValue::U32(28)),
        (
            "clip.vision.patch_size",
            GgufMetadataValue::U32(to_u32(p.patch_size)),
        ),
        (
            "clip.vision.temporal_patch_size",
            GgufMetadataValue::U32(to_u32(p.temporal_patch_size)),
        ),
        (
            "clip.vision.embedding_length",
            GgufMetadataValue::U32(to_u32(p.hidden_size)),
        ),
        (
            "clip.vision.feed_forward_length",
            GgufMetadataValue::U32(to_u32(p.intermediate_size)),
        ),
        (
            "clip.vision.block_count",
            GgufMetadataValue::U32(to_u32(p.num_layers)),
        ),
        (
            "clip.vision.attention.head_count",
            GgufMetadataValue::U32(to_u32(p.num_heads)),
        ),
        (
            "clip.vision.projection_dim",
            GgufMetadataValue::U32(to_u32(p.projection_dim)),
        ),
        (
            "clip.vision.spatial_merge_size",
            GgufMetadataValue::U32(to_u32(p.spatial_merge_size)),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon",
            GgufMetadataValue::F32(1e-6),
        ),
    ];

    let mut specs: Vec<TensorSpec> = Vec::new();
    build_encoder_specs(p, &mut specs);
    build_merger_specs(p, &mut specs);

    let refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = specs
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.as_slice()))
        .collect();
    let bytes =
        build_gguf_v3_bytes(&metadata, &refs, GGUF_DEFAULT_ALIGNMENT).expect("build mmproj gguf");
    std::fs::write(p.path, bytes).expect("write mmproj gguf");
}

#[test]
fn test_mmproj_tensor_namer_and_load_across_projector_families() {
    let temp_dir = tempfile::tempdir().expect("tempdir");

    // 1. Qwen2.5-VL mmproj (`v.*` canonical names + split Q/K/V + 2x2 spatial merge)
    let qwen_mmproj = temp_dir.path().join("mmproj-qwen25vl-f32.gguf");
    write_synthetic_mmproj_gguf(&SyntheticMmprojParams {
        path: &qwen_mmproj,
        projector_type: "qwen2.5vl_merger",
        patch_size: 4,
        temporal_patch_size: 2,
        hidden_size: 16,
        intermediate_size: 32,
        num_layers: 2,
        num_heads: 4,
        projection_dim: 64,
        spatial_merge_size: 2,
        use_clip_vision_alias_and_fused_qkv: false,
    });

    let store = GgufMappedStore::open(&qwen_mmproj).expect("open qwen mmproj store");
    assert_eq!(
        MmprojTensorNamer::resolve_in_store(&store, MmprojTensorRole::PatchEmbedWeight).as_deref(),
        Some("v.patch_embd.weight")
    );
    assert_eq!(
        MmprojTensorNamer::resolve_in_store(&store, MmprojTensorRole::BlockAttnQWeight(0))
            .as_deref(),
        Some("v.blk.0.attn_q.weight")
    );
    assert_eq!(
        MmprojTensorNamer::resolve_in_store(&store, MmprojTensorRole::Mm0Weight).as_deref(),
        Some("mm.0.weight")
    );

    let qwen_pkg = load_mmproj_from_gguf_file(&qwen_mmproj).expect("load qwen mmproj");
    assert_eq!(qwen_pkg.metadata.projector_kind, ProjectorKind::Qwen2_5Vl);
    assert_eq!(qwen_pkg.metadata.vision_config.out_hidden_size, 64);

    let grid_h = 4usize;
    let grid_w = 4usize;
    let qwen_patch_dim = qwen_pkg.spec.patch_embedding.patch_dim();
    let qwen_patches = deterministic_f32_vec(grid_h * grid_w * qwen_patch_dim, 99);
    let qwen_out = qwen_pkg
        .forward_cpu(&qwen_patches, grid_h, grid_w)
        .expect("qwen mmproj forward_cpu");
    // 4x4 patches with 2x2 SpatialMerge2x2 -> 4 visual tokens of dim 64
    assert_eq!(qwen_out.len(), 4 * 64);
    assert!(qwen_out.iter().all(|v| v.is_finite()));

    // Gate R: encoder-only output has 16 tokens != 4 post-merger tokens
    let qwen_unmerged = qwen_pkg
        .tower
        .forward_encoder_only_cpu(&qwen_patches, grid_h, grid_w)
        .expect("qwen encoder only");
    assert_eq!(
        qwen_unmerged
            .len()
            .div_euclid(qwen_pkg.metadata.vision_config.hidden_size),
        16
    );
    assert_ne!(
        qwen_unmerged
            .len()
            .div_euclid(qwen_pkg.metadata.vision_config.hidden_size),
        qwen_out.len().div_euclid(64),
        "Gate R: skipping merger stage must change token count from 4 to 16"
    );

    // 2. LLaVA CLIP mmproj (`clip.vision.*` alias names + fused `attn_qkv` + `mm.model.mlp.*`)
    let llava_mmproj = temp_dir.path().join("mmproj-llava-f32.gguf");
    write_synthetic_mmproj_gguf(&SyntheticMmprojParams {
        path: &llava_mmproj,
        projector_type: "mlp",
        patch_size: 4,
        temporal_patch_size: 1,
        hidden_size: 16,
        intermediate_size: 32,
        num_layers: 2,
        num_heads: 4,
        projection_dim: 64,
        spatial_merge_size: 1,
        use_clip_vision_alias_and_fused_qkv: true,
    });
    let llava_pkg = load_mmproj_from_gguf_file(&llava_mmproj).expect("load llava mmproj");
    assert_eq!(llava_pkg.metadata.projector_kind, ProjectorKind::LlavaClip);
    let llava_patch_dim = llava_pkg.spec.patch_embedding.patch_dim();
    let llava_patches = deterministic_f32_vec(grid_h * grid_w * llava_patch_dim, 101);
    let llava_out = llava_pkg
        .forward_cpu(&llava_patches, grid_h, grid_w)
        .expect("llava mmproj forward_cpu");
    // 4x4 patches with Mlp2xGelu (merge_factor = 1) -> 16 visual tokens of dim 64
    assert_eq!(llava_out.len(), 16 * 64);

    // 3. Gemma 3 mmproj (`gemma3` + 2x2 AvgPool2d + `mm.linear.weight`)
    let gemma3_mmproj = temp_dir.path().join("mmproj-gemma3-f32.gguf");
    write_synthetic_mmproj_gguf(&SyntheticMmprojParams {
        path: &gemma3_mmproj,
        projector_type: "gemma3",
        patch_size: 4,
        temporal_patch_size: 1,
        hidden_size: 16,
        intermediate_size: 32,
        num_layers: 2,
        num_heads: 4,
        projection_dim: 64,
        spatial_merge_size: 2,
        use_clip_vision_alias_and_fused_qkv: false,
    });
    let gemma3_pkg = load_mmproj_from_gguf_file(&gemma3_mmproj).expect("load gemma3 mmproj");
    assert_eq!(gemma3_pkg.metadata.projector_kind, ProjectorKind::Gemma3);
    let gemma3_out = gemma3_pkg
        .forward_cpu(&llava_patches, grid_h, grid_w)
        .expect("gemma3 mmproj forward_cpu");
    assert_eq!(gemma3_out.len(), 4 * 64);
}

fn write_tiny_llama_gguf(checkpoint_dir: &Path, gguf_path: &Path) {
    let spec = TinyLlamaSpec::new(LlamaVariant::Llama);
    spec.create_in_dir(checkpoint_dir)
        .expect("create tiny llama checkpoint");
    let st = SafeTensors::open(checkpoint_dir.join("model.safetensors")).expect("open safetensors");
    let namer = ArchRegistry::resolve_gguf("llama")
        .expect("resolve llama")
        .namer();

    let hidden_size = 64u64;
    let intermediate_size = 128u64;
    let vocab_size = 256u64;
    let num_layers = 2usize;
    let vocab_tokens: Vec<String> = (0..vocab_size).map(|i| format!("<tok_{i}>")).collect();

    let metadata: Vec<(&str, GgufMetadataValue)> = vec![
        (
            "general.architecture",
            GgufMetadataValue::String("llama".to_owned()),
        ),
        (
            "llama.block_count",
            GgufMetadataValue::U32(to_u32(num_layers)),
        ),
        ("llama.context_length", GgufMetadataValue::U32(512)),
        (
            "llama.embedding_length",
            GgufMetadataValue::U32(to_u32(match usize::try_from(hidden_size).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => usize::MAX,
            })),
        ),
        (
            "llama.feed_forward_length",
            GgufMetadataValue::U32(to_u32(match usize::try_from(intermediate_size).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => usize::MAX,
            })),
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
            GgufMetadataValue::U32(to_u32(match usize::try_from(vocab_size).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => usize::MAX,
            })),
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
        (TensorRole::TokenEmbedding, vec![hidden_size, vocab_size]),
        (TensorRole::FinalNorm, vec![hidden_size]),
        (TensorRole::LmHead, vec![hidden_size, vocab_size]),
    ];
    for l in 0..num_layers {
        roles.push((TensorRole::LayerInputNorm(l), vec![hidden_size]));
        roles.push((TensorRole::LayerPostAttentionNorm(l), vec![hidden_size]));
        roles.push((TensorRole::GqaQProj(l), vec![hidden_size, hidden_size]));
        roles.push((TensorRole::GqaKProj(l), vec![hidden_size, hidden_size]));
        roles.push((TensorRole::GqaVProj(l), vec![hidden_size, hidden_size]));
        roles.push((TensorRole::GqaOProj(l), vec![hidden_size, hidden_size]));
        roles.push((
            TensorRole::DenseGateProj(l),
            vec![hidden_size, intermediate_size],
        ));
        roles.push((
            TensorRole::DenseUpProj(l),
            vec![hidden_size, intermediate_size],
        ));
        roles.push((
            TensorRole::DenseDownProj(l),
            vec![intermediate_size, hidden_size],
        ));
    }

    let mut specs = Vec::with_capacity(roles.len());
    for (role, dims) in roles {
        let st_name = namer
            .name(role, WeightPart::Weight)
            .expect("safetensors name");
        let gguf_name = namer
            .gguf_name(role, WeightPart::Weight)
            .expect("gguf name");
        let raw = st.tensor_bytes(&st_name.0).expect("tensor bytes").to_vec();
        specs.push((gguf_name.0, dims, GgufTensorType::BF16, raw));
    }
    let refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = specs
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.as_slice()))
        .collect();
    let gguf_bytes =
        build_gguf_v3_bytes(&metadata, &refs, GGUF_DEFAULT_ALIGNMENT).expect("build model gguf");
    std::fs::write(gguf_path, gguf_bytes).expect("write model gguf");
}

#[test]
fn test_sibling_mmproj_attached_by_load_model_from_gguf_file_and_error_cases() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let st_dir = temp_dir.path().join("st");
    let gguf_dir = temp_dir.path().join("gguf_bundle");
    std::fs::create_dir_all(&gguf_dir).expect("create gguf_bundle");

    let model_path = gguf_dir.join("model.gguf");
    write_tiny_llama_gguf(&st_dir, &model_path);

    let mmproj_path = gguf_dir.join("mmproj-model-f16.gguf");
    write_synthetic_mmproj_gguf(&SyntheticMmprojParams {
        path: &mmproj_path,
        projector_type: "qwen2.5vl_merger",
        patch_size: 4,
        temporal_patch_size: 2,
        hidden_size: 16,
        intermediate_size: 32,
        num_layers: 2,
        num_heads: 4,
        projection_dim: 64,
        spatial_merge_size: 2,
        use_clip_vision_alias_and_fused_qkv: false,
    });

    let device: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let mut model = load_model_from_gguf_file(Arc::clone(&device), &model_path, None)
        .expect("load_model_from_gguf_file must load and attach sibling mmproj-*.gguf");

    assert!(
        model.has_vision(),
        "Sibling mmproj-*.gguf must be lazily registered on Model with vision capability"
    );
    assert!(
        model.vision_projector.is_none() && !model.is_mmproj_materialized(),
        "Text-only load must defer mmproj tensor decoding until first multimodal input"
    );
    let valid_ppm_2x2 = b"P6\n2 2\n255\n\xff\x00\x00\x00\xff\x00\x00\x00\xff\xff\xff\xff";
    let encoded = model
        .encode_image_bytes(valid_ppm_2x2, 2, 2)
        .expect("encode_image_bytes with lazy mmproj must materialize and succeed");
    assert!(
        model.is_mmproj_materialized(),
        "First multimodal call must materialize deferred mmproj"
    );
    assert_eq!(encoded.len(), 4 * 64);
    assert!(encoded.iter().all(|v| v.is_finite()));

    // Mismatched projection_dim (32 != model.config.hidden_size 64) must fail with Error::Config
    let bad_dim_mmproj = temp_dir.path().join("mmproj-bad-dim.gguf");
    write_synthetic_mmproj_gguf(&SyntheticMmprojParams {
        path: &bad_dim_mmproj,
        projector_type: "mlp",
        patch_size: 4,
        temporal_patch_size: 1,
        hidden_size: 16,
        intermediate_size: 32,
        num_layers: 2,
        num_heads: 4,
        projection_dim: 32,
        spatial_merge_size: 1,
        use_clip_vision_alias_and_fused_qkv: true,
    });
    let err = attach_mmproj_gguf_to_model(&mut model, &bad_dim_mmproj)
        .expect_err("Mismatched projection_dim must fail");
    assert!(matches!(err, Error::Config(_)));

    // Unknown clip.projector_type in mmproj must fail with Error::Config
    let bad_kind_mmproj = temp_dir.path().join("mmproj-bad-kind.gguf");
    write_synthetic_mmproj_gguf(&SyntheticMmprojParams {
        path: &bad_kind_mmproj,
        projector_type: "unknown_projector_kind",
        patch_size: 4,
        temporal_patch_size: 1,
        hidden_size: 16,
        intermediate_size: 32,
        num_layers: 2,
        num_heads: 4,
        projection_dim: 64,
        spatial_merge_size: 1,
        use_clip_vision_alias_and_fused_qkv: true,
    });
    let err_kind = load_mmproj_from_gguf_file(&bad_kind_mmproj)
        .expect_err("Unknown clip.projector_type must fail");
    assert!(matches!(err_kind, Error::Config(_)));

    // Verify attach_mmproj_gguf_to_model executes the full GenericVisionTower (not just folded patch_w):
    // changing num_layers (1 vs 2) with identical patch_size/projection_dim must change encode_image_bytes output!
    let mmproj_1layer = temp_dir.path().join("mmproj-1layer.gguf");
    write_synthetic_mmproj_gguf(&SyntheticMmprojParams {
        path: &mmproj_1layer,
        projector_type: "qwen2.5vl_merger",
        patch_size: 4,
        temporal_patch_size: 2,
        hidden_size: 16,
        intermediate_size: 32,
        num_layers: 1,
        num_heads: 4,
        projection_dim: 64,
        spatial_merge_size: 2,
        use_clip_vision_alias_and_fused_qkv: false,
    });
    attach_mmproj_gguf_to_model(&mut model, &mmproj_1layer).expect("attach 1-layer mmproj");
    let encoded_1layer = model
        .encode_image_bytes(valid_ppm_2x2, 2, 2)
        .expect("encode with 1-layer GenericVisionTower");
    assert_eq!(encoded_1layer.len(), 4 * 64);
    assert_ne!(
        encoded, encoded_1layer,
        "Model::encode_image_bytes must execute full GenericVisionTower transformer blocks + merger from mmproj-*.gguf"
    );
}
