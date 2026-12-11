//! Unit tests for multimodal checkpoint loading.

use super::*;

fn build_f32_safetensors(entries: &[(&str, &[usize], &[f32])]) -> SafeTensors {
    let mut data = Vec::new();
    let mut header_entries = Vec::new();
    for &(name, shape, values) in entries {
        let start = data.len();
        for &v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        let shape_str = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        header_entries.push(format!(
            r#""{name}":{{"dtype":"F32","shape":[{shape_str}],"data_offsets":[{start},{end}]}}"#
        ));
    }
    let header_json = format!("{{{}}}", header_entries.join(","));
    let header_len = u64::try_from(header_json.len()).expect("header len fits u64");
    let mut bytes = Vec::with_capacity(8 + header_json.len() + data.len());
    bytes.extend_from_slice(&header_len.to_le_bytes());
    bytes.extend_from_slice(header_json.as_bytes());
    bytes.extend_from_slice(&data);
    SafeTensors::from_bytes(&bytes).expect("valid synthetic safetensors")
}

#[test]
fn test_vit_loader_supports_more_than_four_layers_and_rejects_missing_audio_tensors() {
    let d_vit = 4usize;
    let sq = vec![0.1_f32; d_vit * d_vit];
    let norm = vec![1.0_f32; d_vit];
    let mut owned_names = Vec::new();
    for l in 0..6usize {
        let p = format!("vision_tower.encoder.layers.{l}");
        owned_names.push((
            format!("{p}.self_attn.q_proj.weight"),
            vec![d_vit, d_vit],
            sq.clone(),
        ));
        owned_names.push((
            format!("{p}.self_attn.k_proj.weight"),
            vec![d_vit, d_vit],
            sq.clone(),
        ));
        owned_names.push((
            format!("{p}.self_attn.v_proj.weight"),
            vec![d_vit, d_vit],
            sq.clone(),
        ));
        owned_names.push((
            format!("{p}.self_attn.o_proj.weight"),
            vec![d_vit, d_vit],
            sq.clone(),
        ));
        owned_names.push((
            format!("{p}.input_layernorm.weight"),
            vec![d_vit],
            norm.clone(),
        ));
        owned_names.push((
            format!("{p}.post_attention_layernorm.weight"),
            vec![d_vit],
            norm.clone(),
        ));
        owned_names.push((
            format!("{p}.mlp.fc1.weight"),
            vec![d_vit, d_vit],
            sq.clone(),
        ));
        owned_names.push((
            format!("{p}.mlp.fc2.weight"),
            vec![d_vit, d_vit],
            sq.clone(),
        ));
    }
    let refs: Vec<(&str, &[usize], &[f32])> = owned_names
        .iter()
        .map(|(n, s, v)| (n.as_str(), s.as_slice(), v.as_slice()))
        .collect();
    let st = build_f32_safetensors(&refs);
    let blocks = load_vit_blocks_from_safetensors(&st, d_vit)
        .expect("6-layer ViT must load without 4-layer cap");
    assert_eq!(blocks.len(), 6);

    // Partial audio tower missing embed_audio.embedding_projection.weight must fail with MissingTensor
    let partial_audio_st = build_f32_safetensors(&[(
        "audio_tower.output_proj.weight",
        &[8, 4],
        &vec![0.1_f32; 32],
    )]);
    let err = load_checkpoint_audio_tower_if_present(&partial_audio_st, 16, 64).expect_err(
        "missing embed_audio.embedding_projection.weight must return Error::MissingTensor",
    );
    assert!(matches!(err, Error::MissingTensor(_)));

    // Non-2D audio_tower.output_proj.weight must fail with InvalidShape instead of defaulting to 1536x1024
    let bad_shape_st = build_f32_safetensors(&[
        ("audio_tower.output_proj.weight", &[8], &[0.1_f32; 8]),
        (
            "embed_audio.embedding_projection.weight",
            &[4, 8],
            &[0.1_f32; 32],
        ),
    ]);
    let shape_err = load_checkpoint_audio_tower_if_present(&bad_shape_st, 4, 64)
        .expect_err("1D audio_tower.output_proj.weight must return Error::InvalidShape");
    assert!(matches!(shape_err, Error::InvalidShape(_)));
}
