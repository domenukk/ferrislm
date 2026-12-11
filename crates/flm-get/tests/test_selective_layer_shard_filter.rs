// verification-level: V0
//! Integration tests for selective per-phone safetensors shard filtering in `flm-get`.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};

use axum::{
    Router,
    body::Body,
    extract::{Path as AxumPath, State},
    http::{HeaderMap, Response, StatusCode, header},
    routing::get,
};
use flm_common::{DType, Shape};
use flm_get::{
    HubClient, HubClientConfig, HubError, HubSource, PullOptions, ShardLayerFilter, ShardRole,
    compute_git_blob_sha1_hex, compute_sha256_hex, filter_repo_files_for_shard,
};
use flm_safetensors::{DeclaredTensor, FILE_SAFETENSORS_INDEX, SafeTensors, SafeTensorsWriter};

const PHONE_COUNT: usize = 20;
const DEEPSEEK_V3_TRANSFORMER_LAYERS: usize = 60;
const DEEPSEEK_V3_TOTAL_LAYERS_WITH_MTP: usize = 61;
const DEEPSEEK_V3_SHARD_COUNT: usize = 163;
const QWEN_FLASH_LAYERS: usize = 48;
const QWEN_FLASH_SHARD_COUNT: usize = 96;

#[derive(serde::Serialize)]
struct IndexManifest {
    metadata: IndexMeta,
    weight_map: BTreeMap<String, String>,
}

#[derive(serde::Serialize)]
struct IndexMeta {
    total_size: u64,
}

fn shard_name(one_based: usize, total: usize) -> String {
    format!("model-{one_based:05}-of-{total:05}.safetensors")
}

/// Build a realistic 61-layer DeepSeek-V3 (685B FP8, 163 shards) repo tree + index:
/// - shard 1: `model.embed_tokens.weight` + dense layer 0 MLA (`q_a_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, `indexer`)
/// - shards 2..=161: layers `0..60` MLA + 256 routed experts + `shared_experts` + `e_score_correction_bias`
/// - shard 162: `model.norm.weight` + `lm_head.weight`
/// - shard 163: MTP layer `60` (`model.layers.60.embed_tokens.weight`, `shared_head.head.weight`, MLA + MoE)
#[cfg(test)]
fn build_deepseek_v3_163_shard_fixture() -> (Vec<String>, String) {
    let mut weight_map = BTreeMap::new();
    let mut tensor_entries: Vec<String> = Vec::new();

    for l in 0..DEEPSEEK_V3_TRANSFORMER_LAYERS {
        tensor_entries.push(format!("model.layers.{l}.input_layernorm.weight"));
        for proj in [
            "q_a_proj.weight",
            "q_a_proj.weight_scale_inv",
            "q_a_layernorm.weight",
            "q_b_proj.weight",
            "kv_a_proj_with_mqa.weight",
            "kv_a_layernorm.weight",
            "kv_b_proj.weight",
            "indexer.wq_b.weight",
            "indexer.wk.weight",
            "o_proj.weight",
        ] {
            tensor_entries.push(format!("model.layers.{l}.self_attn.{proj}"));
        }
        tensor_entries.push(format!("model.layers.{l}.post_attention_layernorm.weight"));
        if l < 3 {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                tensor_entries.push(format!("model.layers.{l}.mlp.{proj}.weight"));
                tensor_entries.push(format!("model.layers.{l}.mlp.{proj}.weight_scale_inv"));
            }
        } else {
            tensor_entries.push(format!("model.layers.{l}.mlp.gate.weight"));
            tensor_entries.push(format!("model.layers.{l}.mlp.gate.e_score_correction_bias"));
            tensor_entries.push(format!(
                "model.layers.{l}.mlp.shared_experts.gate_proj.weight"
            ));
            tensor_entries.push(format!(
                "model.layers.{l}.mlp.shared_experts.down_proj.weight"
            ));
            for expert_group in 0..8 {
                let exp_id = expert_group * 32;
                tensor_entries.push(format!(
                    "model.layers.{l}.mlp.experts.{exp_id}.gate_proj.weight"
                ));
                tensor_entries.push(format!(
                    "model.layers.{l}.mlp.experts.{exp_id}.up_proj.weight_scale_inv"
                ));
            }
        }
    }

    // Shard 1 holds only token embeddings so worker 0 and coordinator stay cleanly testable,
    // shards 2..=161 spread the 60 transformer layers monotonically across 160 shards,
    // shard 162 holds final norm + lm_head, and shard 163 holds MTP layer 60.
    weight_map.insert(
        "model.embed_tokens.weight".to_owned(),
        shard_name(1, DEEPSEEK_V3_SHARD_COUNT),
    );
    let body_shards = 160usize;
    let total_body_tensors = tensor_entries.len();
    for (idx, tensor) in tensor_entries.into_iter().enumerate() {
        let shard_offset = (idx * body_shards).div_euclid(total_body_tensors);
        let s_idx = 2 + shard_offset;
        weight_map.insert(tensor, shard_name(s_idx, DEEPSEEK_V3_SHARD_COUNT));
    }
    weight_map.insert(
        "model.norm.weight".to_owned(),
        shard_name(162, DEEPSEEK_V3_SHARD_COUNT),
    );
    weight_map.insert(
        "lm_head.weight".to_owned(),
        shard_name(162, DEEPSEEK_V3_SHARD_COUNT),
    );
    let mtp_layer = DEEPSEEK_V3_TOTAL_LAYERS_WITH_MTP - 1;
    for mtp_suffix in [
        "enorm.weight",
        "hnorm.weight",
        "eh_proj.weight",
        "embed_tokens.weight",
        "shared_head.norm.weight",
        "shared_head.head.weight",
        "self_attn.q_a_proj.weight",
        "mlp.experts.0.gate_proj.weight",
    ] {
        weight_map.insert(
            format!("model.layers.{mtp_layer}.{mtp_suffix}"),
            shard_name(163, DEEPSEEK_V3_SHARD_COUNT),
        );
    }

    let mut repo_files = vec![
        "README.md".to_owned(),
        "LICENSE".to_owned(),
        "config.json".to_owned(),
        "generation_config.json".to_owned(),
        "tokenizer.json".to_owned(),
        "tokenizer_config.json".to_owned(),
        "special_tokens_map.json".to_owned(),
        "chat_template.jinja".to_owned(),
        "preprocessor_config.json".to_owned(),
        "figures/benchmark.png".to_owned(),
        "pytorch_model.bin".to_owned(),
        FILE_SAFETENSORS_INDEX.to_owned(),
    ];
    for s in 1..=DEEPSEEK_V3_SHARD_COUNT {
        repo_files.push(shard_name(s, DEEPSEEK_V3_SHARD_COUNT));
    }

    let index_json = serde_json::to_string(&IndexManifest {
        metadata: IndexMeta {
            total_size: 688_901_234_567,
        },
        weight_map,
    })
    .expect("serialize DeepSeek-V3 index");
    (repo_files, index_json)
}

/// Build a realistic 48-layer Qwen3.5 / Qwen Flash multimodal hybrid MoE 96-shard index:
/// - shards 1..=3: vision encoder (`visual.blocks.0..24.*`, `multi_modal_projector.*`) + audio (`audio_tower.*`)
/// - shard 4: `language_model.model.embed_tokens.weight`
/// - shards 5..=94: 48 hybrid layers (`linear_attn.*` 3:1 + `self_attn.*` + `mlp.experts.*` + `mlp.shared_expert*` + `mlp.switch_mlp.*`)
/// - shard 95: `language_model.model.norm.weight` + `language_model.lm_head.weight`
/// - shard 96: `mtp.layers.0.self_attn.q_proj.weight` + `mtp.fc.weight`
#[cfg(test)]
fn build_qwen_flash_96_shard_fixture() -> (Vec<String>, String) {
    let mut weight_map = BTreeMap::new();

    for vblk in 0..24usize {
        let s_idx = 1 + vblk.div_euclid(12);
        weight_map.insert(
            format!("visual.blocks.{vblk}.attn.qkv.weight"),
            shard_name(s_idx, QWEN_FLASH_SHARD_COUNT),
        );
    }
    weight_map.insert(
        "multi_modal_projector.linear_1.weight".to_owned(),
        shard_name(3, QWEN_FLASH_SHARD_COUNT),
    );
    weight_map.insert(
        "audio_tower.encoder.layers.5.self_attn.q_proj.weight".to_owned(),
        shard_name(3, QWEN_FLASH_SHARD_COUNT),
    );
    weight_map.insert(
        "language_model.model.embed_tokens.weight".to_owned(),
        shard_name(4, QWEN_FLASH_SHARD_COUNT),
    );

    let mut layer_tensors = Vec::new();
    for l in 0..QWEN_FLASH_LAYERS {
        layer_tensors.push(format!(
            "language_model.model.layers.{l}.input_layernorm.weight"
        ));
        if l % 4 == 3 {
            for name in [
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
            ] {
                layer_tensors.push(format!("language_model.model.layers.{l}.{name}"));
            }
        } else {
            for name in [
                "linear_attn.in_proj_qkvz.weight",
                "linear_attn.in_proj_ba.weight",
                "linear_attn.conv1d.weight",
                "linear_attn.A_log",
                "linear_attn.dt_bias",
                "linear_attn.norm.weight",
                "linear_attn.out_proj.weight",
            ] {
                layer_tensors.push(format!("language_model.model.layers.{l}.{name}"));
            }
        }
        for name in [
            "mlp.gate.weight",
            "mlp.shared_expert.gate_proj.weight",
            "mlp.shared_expert_gate.weight",
            "mlp.switch_mlp.gate_proj.weight",
            "mlp.switch_mlp.gate_proj.scales",
            "mlp.experts.0.up_proj.weight",
            "mlp.experts.255.down_proj.weight",
            "mlp.experts.511.gate_proj.weight",
        ] {
            layer_tensors.push(format!("language_model.model.layers.{l}.{name}"));
        }
    }

    let body_shards = 90usize; // shards 5..=94
    let total = layer_tensors.len();
    for (idx, tensor) in layer_tensors.into_iter().enumerate() {
        let s_idx = 5 + (idx * body_shards).div_euclid(total);
        weight_map.insert(tensor, shard_name(s_idx, QWEN_FLASH_SHARD_COUNT));
    }

    weight_map.insert(
        "language_model.model.norm.weight".to_owned(),
        shard_name(95, QWEN_FLASH_SHARD_COUNT),
    );
    weight_map.insert(
        "language_model.lm_head.weight".to_owned(),
        shard_name(95, QWEN_FLASH_SHARD_COUNT),
    );
    weight_map.insert(
        "mtp.layers.0.self_attn.q_proj.weight".to_owned(),
        shard_name(96, QWEN_FLASH_SHARD_COUNT),
    );
    weight_map.insert(
        "mtp.fc.weight".to_owned(),
        shard_name(96, QWEN_FLASH_SHARD_COUNT),
    );

    let mut repo_files = vec![
        "config.json".to_owned(),
        "generation_config.json".to_owned(),
        "tokenizer.json".to_owned(),
        "tokenizer_config.json".to_owned(),
        "vocab.json".to_owned(),
        "merges.txt".to_owned(),
        "tokenizer.model".to_owned(),
        "special_tokens_map.json".to_owned(),
        "chat_template.jinja".to_owned(),
        "preprocessor_config.json".to_owned(),
        "README.md".to_owned(),
        "consolidated.safetensors".to_owned(),
        FILE_SAFETENSORS_INDEX.to_owned(),
    ];
    for s in 1..=QWEN_FLASH_SHARD_COUNT {
        repo_files.push(shard_name(s, QWEN_FLASH_SHARD_COUNT));
    }

    let index_json = serde_json::to_string(&IndexManifest {
        metadata: IndexMeta {
            total_size: 210_000_000_000,
        },
        weight_map,
    })
    .expect("serialize Qwen Flash index");
    (repo_files, index_json)
}

#[test]
fn test_deepseek_v3_61_layer_163_shard_across_20_workers_and_coordinator() {
    let (repo_files, index_json) = build_deepseek_v3_163_shard_fixture();

    // Thin coordinator pulls ONLY companion files (+ preprocessor_config.json) + shard 1, shard 162,
    // and the head-owned MTP shard 163.
    let coord = ShardLayerFilter::parse_spec("0..0", ShardRole::CoordinatorOnly)
        .expect("parse coordinator 0..0");
    assert!(coord.includes_embed());
    assert!(coord.includes_head());
    assert_eq!(
        coord.active_layer_count(DEEPSEEK_V3_TOTAL_LAYERS_WITH_MTP),
        0
    );

    let coord_files =
        filter_repo_files_for_shard(&repo_files, &index_json, coord).expect("filter coordinator");
    let coord_shards: Vec<&str> = coord_files
        .iter()
        .map(String::as_str)
        .filter(|p| p.ends_with(".safetensors"))
        .collect();
    assert_eq!(
        coord_shards,
        vec![
            shard_name(1, DEEPSEEK_V3_SHARD_COUNT),
            shard_name(162, DEEPSEEK_V3_SHARD_COUNT),
            shard_name(163, DEEPSEEK_V3_SHARD_COUNT),
        ],
        "coordinator must skip all 160 layer shards and keep the head-owned MTP layer-60 shard"
    );
    assert!(coord_files.iter().any(|p| p == "config.json"));
    assert!(coord_files.iter().any(|p| p == "tokenizer.json"));
    assert!(coord_files.iter().any(|p| p == "chat_template.jinja"));
    assert!(coord_files.iter().any(|p| p == "preprocessor_config.json"));
    assert!(coord_files.iter().any(|p| p == FILE_SAFETENSORS_INDEX));
    assert!(!coord_files.iter().any(|p| p == "README.md"));
    assert!(!coord_files.iter().any(|p| p == "pytorch_model.bin"));

    // 20 worker phones partition the 60 transformer layers (3 layers per phone).
    let embed_shard = shard_name(1, DEEPSEEK_V3_SHARD_COUNT);
    let head_shard = shard_name(162, DEEPSEEK_V3_SHARD_COUNT);
    let mtp_shard = shard_name(163, DEEPSEEK_V3_SHARD_COUNT);
    let mut union_worker_shards = BTreeSet::new();

    for phone_idx in 0..PHONE_COUNT {
        let start = phone_idx * 3;
        let end = start + 3;
        let filter = ShardLayerFilter::parse_spec(&format!("{start}..{end}"), ShardRole::Worker)
            .expect("parse worker range");
        assert!(!filter.includes_embed());
        assert!(!filter.includes_head());
        assert_eq!(filter.active_layer_count(DEEPSEEK_V3_TRANSFORMER_LAYERS), 3);

        let kept =
            filter_repo_files_for_shard(&repo_files, &index_json, filter).expect("filter worker");
        assert!(!kept.iter().any(|p| p == "preprocessor_config.json"));
        assert!(kept.iter().any(|p| p == "config.json"));
        assert!(kept.iter().any(|p| p == "tokenizer.json"));
        assert!(kept.iter().any(|p| p == FILE_SAFETENSORS_INDEX));

        let worker_shards: Vec<String> = kept
            .into_iter()
            .filter(|p| p.ends_with(".safetensors"))
            .collect();
        let expected_range = if phone_idx == 0 {
            // DeepSeek-V3 layers 0..3 are dense (first_k_dense_replace=3), spanning fewer shards.
            4..=7
        } else {
            7..=10
        };
        assert!(
            expected_range.contains(&worker_shards.len()),
            "worker {phone_idx} ({start}..{end}) expected {expected_range:?} shards (~1/20th of 163), got {}",
            worker_shards.len()
        );
        assert!(!worker_shards.contains(&embed_shard));
        assert!(!worker_shards.contains(&head_shard));
        assert!(!worker_shards.contains(&mtp_shard));
        union_worker_shards.extend(worker_shards);
    }

    assert_eq!(
        union_worker_shards.len(),
        160,
        "20 workers must collectively cover all 160 transformer layer shards (2..=161)"
    );
}

#[test]
fn test_qwen_flash_48_layer_96_shard_across_20_phones_skips_vision_audio_and_mtp_on_workers() {
    let (repo_files, index_json) = build_qwen_flash_96_shard_fixture();

    let mut cursor = 0usize;
    let mut all_layer_shards = BTreeSet::new();

    for phone_idx in 0..PHONE_COUNT {
        // First 8 phones hold 3 layers (24), remaining 12 phones hold 2 layers (24) -> 48 layers total.
        let span = if phone_idx < 8 { 3 } else { 2 };
        let start = cursor;
        let end = cursor + span;
        cursor = end;

        let role = if phone_idx == 0 {
            ShardRole::Head
        } else {
            ShardRole::Worker
        };
        let filter = ShardLayerFilter::parse_spec(&format!("{start}..{end}"), role)
            .expect("valid Qwen Flash shard filter");
        let kept =
            filter_repo_files_for_shard(&repo_files, &index_json, filter).expect("filter qwen");
        assert!(
            !kept.iter().any(|p| p == "consolidated.safetensors"),
            "unindexed consolidated.safetensors must never be pulled"
        );
        assert!(kept.iter().any(|p| p == "vocab.json"));
        assert!(kept.iter().any(|p| p == "merges.txt"));
        assert!(kept.iter().any(|p| p == "tokenizer.model"));

        let shards: BTreeSet<String> = kept
            .iter()
            .filter(|p| p.ends_with(".safetensors"))
            .cloned()
            .collect();

        if role == ShardRole::Head {
            assert!(kept.iter().any(|p| p == "preprocessor_config.json"));
            assert!(shards.contains(&shard_name(1, QWEN_FLASH_SHARD_COUNT)));
            assert!(shards.contains(&shard_name(3, QWEN_FLASH_SHARD_COUNT)));
            assert!(shards.contains(&shard_name(4, QWEN_FLASH_SHARD_COUNT)));
            assert!(shards.contains(&shard_name(95, QWEN_FLASH_SHARD_COUNT)));
            assert!(shards.contains(&shard_name(96, QWEN_FLASH_SHARD_COUNT)));
        } else {
            assert!(!kept.iter().any(|p| p == "preprocessor_config.json"));
            for non_worker_shard in [1usize, 2, 3, 4, 95, 96] {
                assert!(
                    !shards.contains(&shard_name(non_worker_shard, QWEN_FLASH_SHARD_COUNT)),
                    "worker {phone_idx} ({start}..{end}) must not pull vision/audio/embed/head/mtp shard {non_worker_shard}"
                );
            }
            assert!(
                shards.len() <= 7,
                "worker {phone_idx} ({start}..{end}) pulled too many shards: {}",
                shards.len()
            );
        }

        for s in shards {
            if s != shard_name(1, QWEN_FLASH_SHARD_COUNT)
                && s != shard_name(2, QWEN_FLASH_SHARD_COUNT)
                && s != shard_name(3, QWEN_FLASH_SHARD_COUNT)
                && s != shard_name(4, QWEN_FLASH_SHARD_COUNT)
                && s != shard_name(95, QWEN_FLASH_SHARD_COUNT)
                && s != shard_name(96, QWEN_FLASH_SHARD_COUNT)
            {
                all_layer_shards.insert(s);
            }
        }
    }

    assert_eq!(cursor, QWEN_FLASH_LAYERS);
    assert_eq!(
        all_layer_shards.len(),
        90,
        "all 90 decoder-layer shards (5..=94) covered across 20 phones"
    );
}

#[test]
fn test_parse_spec_validation_and_pull_options_default_roundtrip() {
    let default_opts = PullOptions::default();
    assert_eq!(default_opts.shard_filter, None);
    assert_eq!(default_opts.requested_quant, None);

    let json = serde_json::to_string(&default_opts).expect("serialize default PullOptions");
    let decoded: PullOptions = serde_json::from_str("{}").expect("empty object defaults cleanly");
    assert_eq!(decoded, default_opts);
    assert_eq!(json, "{}");

    let with_filter =
        PullOptions::new().with_shard_filter(ShardLayerFilter::worker(12, 15).expect("12..15"));
    let roundtrip: PullOptions = serde_json::from_str(
        &serde_json::to_string(&with_filter).expect("serialize PullOptions with filter"),
    )
    .expect("deserialize PullOptions with filter");
    assert_eq!(roundtrip, with_filter);

    for (bad_spec, role) in [
        ("0..0", ShardRole::Worker),
        ("0..0", ShardRole::Head),
        ("0..3", ShardRole::CoordinatorOnly),
        ("2..2", ShardRole::CoordinatorOnly),
        ("4..4", ShardRole::Worker),
        ("8..3", ShardRole::Head),
        ("0..=3", ShardRole::Worker),
        ("-1..3", ShardRole::Worker),
        ("3", ShardRole::Worker),
        ("", ShardRole::Worker),
    ] {
        let err = ShardLayerFilter::parse_spec(bad_spec, role)
            .expect_err("invalid spec must return InvalidManifest");
        assert!(
            matches!(err, HubError::InvalidManifest { .. }),
            "spec={bad_spec} role={role}: got {err:?}"
        );
    }
}

#[derive(Clone)]
struct MockHubState {
    tree_json: String,
    blobs: Arc<BTreeMap<String, Vec<u8>>>,
    requested_files: Arc<Mutex<Vec<String>>>,
}

#[cfg(test)]
async fn handle_tree(State(state): State<MockHubState>) -> Response<Body> {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(state.tree_json))
        .expect("build tree response")
}

#[cfg(test)]
async fn handle_resolve(
    State(state): State<MockHubState>,
    AxumPath((_owner, _repo, _rev, file)): AxumPath<(String, String, String, String)>,
) -> Response<Body> {
    state
        .requested_files
        .lock()
        .expect("lock requested_files")
        .push(file.clone());
    let Some(bytes) = state.blobs.get(&file) else {
        return Response::builder()
            .status(StatusCode::NOT_FOUND)
            .body(Body::from("not found"))
            .expect("build 404");
    };
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_LENGTH, bytes.len().to_string())
        .header(header::ACCEPT_RANGES, "bytes")
        .body(Body::from(bytes.clone()))
        .expect("build file response")
}

#[cfg(test)]
fn make_safetensors_blob(tensor_name: &str, fill: u8) -> Vec<u8> {
    let decl = DeclaredTensor::new(tensor_name, DType::F32, Shape::from([2, 2])).expect("decl");
    let mut out = Vec::new();
    let mut writer = SafeTensorsWriter::new(&mut out, vec![decl], BTreeMap::new()).expect("writer");
    writer
        .write_tensor(tensor_name, &[fill; 16])
        .expect("write");
    let _receipt = writer.finish().expect("finish");
    out
}

#[derive(serde::Serialize)]
struct MockTreeEntry {
    #[serde(rename = "type")]
    entry_type: &'static str,
    oid: String,
    size: usize,
    path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    lfs: Option<MockLfs>,
}

#[derive(serde::Serialize)]
struct MockLfs {
    oid: String,
    size: usize,
}

#[tokio::test]
async fn test_hub_client_pull_with_shard_filter_downloads_index_first_and_single_worker_shard() {
    let mut blobs = BTreeMap::new();
    let mut weight_map = BTreeMap::new();

    let embed_shard = shard_name(1, PHONE_COUNT);
    blobs.insert(
        embed_shard.clone(),
        make_safetensors_blob("model.embed_tokens.weight", 0x11),
    );
    weight_map.insert("model.embed_tokens.weight".to_owned(), embed_shard);

    for layer in 0..18usize {
        let s = shard_name(layer + 2, PHONE_COUNT);
        let tname = format!("model.layers.{layer}.self_attn.q_proj.weight");
        let fill = u8::try_from(0x20 + layer).expect("fill u8");
        blobs.insert(s.clone(), make_safetensors_blob(&tname, fill));
        weight_map.insert(tname, s);
    }

    let head_shard = shard_name(PHONE_COUNT, PHONE_COUNT);
    blobs.insert(
        head_shard.clone(),
        make_safetensors_blob("lm_head.weight", 0xEE),
    );
    weight_map.insert("lm_head.weight".to_owned(), head_shard);

    blobs.insert(
        "config.json".to_owned(),
        br#"{"model_type":"qwen3"}"#.to_vec(),
    );
    blobs.insert(
        "tokenizer.json".to_owned(),
        br#"{"version":"1.0"}"#.to_vec(),
    );
    blobs.insert(
        "preprocessor_config.json".to_owned(),
        br#"{"size":224}"#.to_vec(),
    );
    let index_bytes = serde_json::to_vec(&IndexManifest {
        metadata: IndexMeta { total_size: 320 },
        weight_map,
    })
    .expect("serialize mock index");
    blobs.insert(FILE_SAFETENSORS_INDEX.to_owned(), index_bytes);

    let tree_entries: Vec<MockTreeEntry> = blobs
        .iter()
        .map(|(path, data)| {
            let git_oid = compute_git_blob_sha1_hex(data);
            let lfs = path.ends_with(".safetensors").then(|| MockLfs {
                oid: compute_sha256_hex(data),
                size: data.len(),
            });
            MockTreeEntry {
                entry_type: "file",
                oid: git_oid,
                size: data.len(),
                path: path.clone(),
                lfs,
            }
        })
        .collect();
    let tree_json = serde_json::to_string(&tree_entries).expect("serialize tree");

    let requested_files = Arc::new(Mutex::new(Vec::new()));
    let app = Router::new()
        .route("/api/models/{owner}/{repo}/tree/{rev}", get(handle_tree))
        .route("/{owner}/{repo}/resolve/{rev}/{file}", get(handle_resolve))
        .with_state(MockHubState {
            tree_json,
            blobs: Arc::new(blobs),
            requested_files: Arc::clone(&requested_files),
        });

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock hub");
    let addr = listener.local_addr().expect("local addr");
    let server_task = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve mock hub");
    });

    let cfg = HubClientConfig {
        endpoint_override: Some(format!("http://{addr}")),
        max_parallel_files: 2,
        ..HubClientConfig::default()
    };
    let client = HubClient::with_config(cfg);
    let source = HubSource::parse("test-org/mock-deepseek-20shard").expect("parse source");
    let tmp = tempfile::tempdir().expect("tempdir");

    let filter = ShardLayerFilter::parse_spec("5..6", ShardRole::Worker).expect("worker 5..6");
    let opts = PullOptions::new().with_shard_filter(filter);
    let (local_dir, selected_gguf) = client
        .pull(&source, &opts, tmp.path(), |_progress| {})
        .await
        .expect("selective pull must succeed");
    assert!(selected_gguf.is_none());

    let reqs = requested_files.lock().expect("lock").clone();
    assert_eq!(
        reqs.first().map(String::as_str),
        Some(FILE_SAFETENSORS_INDEX),
        "pull must fetch model.safetensors.index.json first to compute shard subset"
    );

    let expected_worker_shard = shard_name(7, PHONE_COUNT);
    let pulled_safetensors: Vec<String> = reqs
        .iter()
        .filter(|name| name.ends_with(".safetensors"))
        .cloned()
        .collect();
    assert_eq!(
        pulled_safetensors,
        vec![expected_worker_shard.clone()],
        "must never fetch any of the other 19 safetensors shards"
    );
    assert!(!reqs.iter().any(|name| name == "preprocessor_config.json"));
    assert!(local_dir.join("config.json").is_file());
    assert!(local_dir.join("tokenizer.json").is_file());
    assert!(local_dir.join(FILE_SAFETENSORS_INDEX).is_file());
    assert!(local_dir.join(&expected_worker_shard).is_file());

    // Open the selectively pulled partial-disk directory directly via SafeTensors::open_filtered!
    let opened = SafeTensors::open_filtered(&local_dir, |t| filter.is_tensor_required(t))
        .expect("open selectively pulled worker dir");
    assert_eq!(
        opened
            .bytes("model.layers.5.self_attn.q_proj.weight")
            .expect("read worker layer 5"),
        &[0x25; 16]
    );

    server_task.abort();
}

const GGUF_REPO_SHARDS: usize = 6;
const GGUF_REPO_PREFIX: &str = "DeepSeek-V3-Q4_K_M";
const GGUF_EXTENSION: &str = "gguf";
const GGUF_PAD_PAYLOAD_ELEMS: usize = 256 * 2_400; // 2400 Q4_K blocks = 345,600 B (> 256 KiB probe!)

#[derive(Debug, Clone, PartialEq, Eq)]
struct RecordedRangeHit {
    file: String,
    range_header: Option<String>,
    status: u16,
    bytes_sent: usize,
}

#[derive(Clone)]
struct RangedGgufHubState {
    tree_json: String,
    blobs: Arc<BTreeMap<String, Vec<u8>>>,
    hits: Arc<Mutex<Vec<RecordedRangeHit>>>,
}

fn gguf_shard_name(one_based: usize, total: usize) -> String {
    format!("{GGUF_REPO_PREFIX}-{one_based:05}-of-{total:05}.gguf")
}

fn has_gguf_extension(path: &str) -> bool {
    std::path::Path::new(path)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case(GGUF_EXTENSION))
}

#[cfg(test)]
fn parse_http_byte_range(raw: &str, total_len: usize) -> Option<(usize, usize)> {
    let spec = raw.trim().strip_prefix("bytes=")?;
    let (start_s, end_s) = spec.split_once('-')?;
    let start: usize = start_s.parse().expect("range start usize");
    if start >= total_len {
        return None;
    }
    let end_inclusive = if end_s.is_empty() {
        total_len - 1
    } else {
        end_s
            .parse::<usize>()
            .expect("range end usize")
            .min(total_len - 1)
    };
    (start <= end_inclusive).then_some((start, end_inclusive))
}

#[cfg(test)]
async fn handle_ranged_tree(State(state): State<RangedGgufHubState>) -> Response<Body> {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(state.tree_json))
        .expect("build gguf tree response")
}

#[cfg(test)]
async fn handle_ranged_resolve(
    State(state): State<RangedGgufHubState>,
    headers: HeaderMap,
    AxumPath((_owner, _repo, _rev, file)): AxumPath<(String, String, String, String)>,
) -> Response<Body> {
    let Some(bytes) = state.blobs.get(&file) else {
        return Response::builder()
            .status(StatusCode::NOT_FOUND)
            .body(Body::from("not found"))
            .expect("404 response");
    };
    let range_hdr = headers
        .get(header::RANGE)
        .map(|val| val.to_str().expect("valid ASCII Range header").to_owned());
    if let Some(ref raw_range) = range_hdr {
        let Some((start, end_inc)) = parse_http_byte_range(raw_range, bytes.len()) else {
            state
                .hits
                .lock()
                .expect("lock hits")
                .push(RecordedRangeHit {
                    file,
                    range_header: range_hdr,
                    status: StatusCode::RANGE_NOT_SATISFIABLE.as_u16(),
                    bytes_sent: 0,
                });
            return Response::builder()
                .status(StatusCode::RANGE_NOT_SATISFIABLE)
                .header(header::CONTENT_RANGE, format!("bytes */{}", bytes.len()))
                .body(Body::empty())
                .expect("416 response");
        };
        let slice = bytes[start..=end_inc].to_vec();
        let sent = slice.len();
        state
            .hits
            .lock()
            .expect("lock hits")
            .push(RecordedRangeHit {
                file,
                range_header: range_hdr,
                status: StatusCode::PARTIAL_CONTENT.as_u16(),
                bytes_sent: sent,
            });
        return Response::builder()
            .status(StatusCode::PARTIAL_CONTENT)
            .header(header::ACCEPT_RANGES, "bytes")
            .header(header::CONTENT_LENGTH, sent.to_string())
            .header(
                header::CONTENT_RANGE,
                format!("bytes {start}-{end_inc}/{}", bytes.len()),
            )
            .body(Body::from(slice))
            .expect("206 response");
    }

    state
        .hits
        .lock()
        .expect("lock hits")
        .push(RecordedRangeHit {
            file,
            range_header: None,
            status: StatusCode::OK.as_u16(),
            bytes_sent: bytes.len(),
        });
    Response::builder()
        .status(StatusCode::OK)
        .header(header::ACCEPT_RANGES, "bytes")
        .header(header::CONTENT_LENGTH, bytes.len().to_string())
        .body(Body::from(bytes.clone()))
        .expect("200 response")
}

/// Build a 6-shard split `.gguf` repository (no `model.safetensors.index.json`):
/// - `00001`: >300 KiB tokenizer vocabulary (forces `256 KiB -> 512 KiB` Range doubling!) +
///   `token_embd.weight` + `blk.0..1`
/// - `00002`: `blk.2..3` (>345 KiB payload, <2 KiB header)
/// - `00003`: `blk.4..5` (>345 KiB payload, <2 KiB header)
/// - `00004`: `blk.6..7` (>345 KiB payload, <2 KiB header)
/// - `00005`: `blk.8..9` (>345 KiB payload, <2 KiB header)
/// - `00006`: `blk.10..11` + `output_norm.weight` + `output.weight` (>345 KiB payload, <2 KiB header)
/// - `mmproj-F16.gguf`, `tokenizer_config.json`, `preprocessor_config.json`, `README.md`
#[cfg(test)]
fn build_six_shard_split_gguf_blobs() -> BTreeMap<String, Vec<u8>> {
    use flm_safetensors::{
        GGUF_DEFAULT_ALIGNMENT, GgufMetadataValue as MV, GgufTensorType as GT, build_gguf_v3_bytes,
    };

    let q4k_bytes = GT::Q4K
        .byte_len_for_numel(GGUF_PAD_PAYLOAD_ELEMS)
        .expect("Q4_K byte len");
    let big_dims = [GGUF_PAD_PAYLOAD_ELEMS as u64];
    let small_dims = [256_u64];
    let norm_dims = [32_u64];
    let mut blobs = BTreeMap::new();

    // Shard 00001: 12,000-token vocabulary (~360 KiB header, forcing 256 KiB -> 512 KiB probe).
    let vocab: Vec<String> = (0..12_000)
        .map(|idx| format!("deepseek_vocab_tok_{idx:05}"))
        .collect();
    let s1_meta = [
        ("general.architecture", MV::String("deepseek2".to_owned())),
        ("deepseek2.block_count", MV::U32(12)),
        ("tokenizer.ggml.tokens", MV::StringArray(vocab)),
        ("split.no", MV::U16(0)),
        ("split.count", MV::U16(6)),
    ];
    let s1_bytes = build_gguf_v3_bytes(
        &s1_meta,
        &[
            ("token_embd.weight", &small_dims, GT::Q4K, &[0x10; 144]),
            (
                "blk.0.attn_q.weight",
                &big_dims,
                GT::Q4K,
                &vec![0x11; q4k_bytes],
            ),
            ("blk.1.attn_q.weight", &small_dims, GT::Q4K, &[0x12; 144]),
        ],
        GGUF_DEFAULT_ALIGNMENT,
    )
    .expect("build shard 00001");
    blobs.insert(gguf_shard_name(1, GGUF_REPO_SHARDS), s1_bytes);

    for shard_one_based in 2..=GGUF_REPO_SHARDS {
        let l0 = (shard_one_based - 1) * 2;
        let l1 = l0 + 1;
        let split_no = u16::try_from(shard_one_based - 1).expect("split_no u16");
        let fill_a = u8::try_from(0x20 + l0).expect("fill a");
        let fill_b = u8::try_from(0x20 + l1).expect("fill b");
        let t0 = format!("blk.{l0}.attn_q.weight");
        let t1 = format!("blk.{l1}.ffn_gate_exps.weight");
        let big_payload = vec![fill_a; q4k_bytes];
        let small_payload = [fill_b; 144];
        let norm_payload = [0xAA_u8; 128];
        let head_payload = [0xBB_u8; 144];
        let meta = [("split.no", MV::U16(split_no)), ("split.count", MV::U16(6))];
        let shard_bytes = if shard_one_based == GGUF_REPO_SHARDS {
            build_gguf_v3_bytes(
                &meta,
                &[
                    (&t0, &big_dims, GT::Q4K, &big_payload),
                    (&t1, &small_dims, GT::Q4K, &small_payload),
                    ("output_norm.weight", &norm_dims, GT::F32, &norm_payload),
                    ("output.weight", &small_dims, GT::Q4K, &head_payload),
                ],
                GGUF_DEFAULT_ALIGNMENT,
            )
            .expect("build final shard 00006")
        } else {
            build_gguf_v3_bytes(
                &meta,
                &[
                    (&t0, &big_dims, GT::Q4K, &big_payload),
                    (&t1, &small_dims, GT::Q4K, &small_payload),
                ],
                GGUF_DEFAULT_ALIGNMENT,
            )
            .expect("build middle shard")
        };
        blobs.insert(
            gguf_shard_name(shard_one_based, GGUF_REPO_SHARDS),
            shard_bytes,
        );
    }

    let mmproj = build_gguf_v3_bytes(
        &[("general.architecture", MV::String("clip".to_owned()))],
        &[("v.blk.0.attn_q.weight", &small_dims, GT::Q4K, &[0xCC; 144])],
        GGUF_DEFAULT_ALIGNMENT,
    )
    .expect("build mmproj");
    blobs.insert("mmproj-F16.gguf".to_owned(), mmproj);
    blobs.insert(
        "tokenizer_config.json".to_owned(),
        br#"{"model_max_length":163840}"#.to_vec(),
    );
    blobs.insert(
        "preprocessor_config.json".to_owned(),
        br#"{"image_size":448}"#.to_vec(),
    );
    blobs.insert("README.md".to_owned(), b"# Split GGUF test repo\n".to_vec());
    blobs
}

#[tokio::test]
async fn test_hub_client_pull_split_gguf_worker_probes_headers_via_range_and_downloads_only_00001_and_00003()
 {
    let blobs = build_six_shard_split_gguf_blobs();
    assert!(!blobs.contains_key(FILE_SAFETENSORS_INDEX));

    let tree_entries: Vec<MockTreeEntry> = blobs
        .iter()
        .map(|(path, data)| MockTreeEntry {
            entry_type: "file",
            oid: compute_git_blob_sha1_hex(data),
            size: data.len(),
            path: path.clone(),
            lfs: has_gguf_extension(path).then(|| MockLfs {
                oid: compute_sha256_hex(data),
                size: data.len(),
            }),
        })
        .collect();
    let tree_json = serde_json::to_string(&tree_entries).expect("serialize gguf tree");

    let hits = Arc::new(Mutex::new(Vec::new()));
    let app = Router::new()
        .route(
            "/api/models/{owner}/{repo}/tree/{rev}",
            get(handle_ranged_tree),
        )
        .route(
            "/{owner}/{repo}/resolve/{rev}/{file}",
            get(handle_ranged_resolve),
        )
        .with_state(RangedGgufHubState {
            tree_json,
            blobs: Arc::new(blobs.clone()),
            hits: Arc::clone(&hits),
        });

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ranged gguf server");
    let addr = listener.local_addr().expect("local addr");
    let server_task = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve ranged gguf");
    });

    let client = HubClient::with_config(HubClientConfig {
        endpoint_override: Some(format!("http://{addr}")),
        max_parallel_files: 2,
        ..HubClientConfig::default()
    });
    let source = HubSource::parse("test-org/deepseek-split-gguf").expect("parse source");
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Worker assigned layers 4..6 (living solely in shard 00003).
    let worker_filter = ShardLayerFilter::worker(4, 6).expect("worker 4..6");
    let opts = PullOptions::new().with_shard_filter(worker_filter);
    let (worker_dir, selected_opt) = client
        .pull_with_cancel(
            &source,
            &opts,
            tmp.path(),
            flm_get::DownloadCancel::never(),
            |_ev| {},
        )
        .await
        .expect("selective split-GGUF worker pull must succeed");

    let s1 = gguf_shard_name(1, GGUF_REPO_SHARDS);
    let s3 = gguf_shard_name(3, GGUF_REPO_SHARDS);
    let selected = selected_opt.expect("SelectedGguf returned");
    assert_eq!(selected.file_paths(), vec![s1.as_str(), s3.as_str()]);
    assert!(
        selected.mmproj_file.is_none(),
        "worker must skip sibling mmproj-F16.gguf"
    );

    // Verify ONLY 00001 and 00003 exist on disk; 00002, 00004, 00005, 00006, and mmproj are absent!
    assert!(worker_dir.join(&s1).is_file());
    assert!(worker_dir.join(&s3).is_file());
    assert_eq!(
        std::fs::metadata(worker_dir.join(&s1))
            .expect("s1 meta")
            .len(),
        blobs[&s1].len() as u64
    );
    assert_eq!(
        std::fs::metadata(worker_dir.join(&s3))
            .expect("s3 meta")
            .len(),
        blobs[&s3].len() as u64
    );
    for skipped_idx in [2usize, 4, 5, 6] {
        let skipped = gguf_shard_name(skipped_idx, GGUF_REPO_SHARDS);
        assert!(
            !worker_dir.join(&skipped).exists(),
            "unselected shard {skipped} must NEVER be saved to disk"
        );
    }
    assert!(!worker_dir.join("mmproj-F16.gguf").exists());
    assert!(!worker_dir.join("preprocessor_config.json").exists());

    // Inspect exact HTTP wire hits!
    let recorded = hits.lock().expect("lock hits").clone();
    let probe_end = flm_get::INITIAL_GGUF_HEADER_PROBE_BYTES - 1;
    let expected_first_range = format!("bytes=0-{probe_end}");
    let expected_doubled_range = format!(
        "bytes=0-{}",
        flm_get::INITIAL_GGUF_HEADER_PROBE_BYTES * 2 - 1
    );

    // Shard 00001 had a >300 KiB vocab -> probed at 256 KiB, doubled to 512 KiB, then full download.
    let s1_ranges: Vec<Option<String>> = recorded
        .iter()
        .filter(|h| h.file == s1)
        .map(|h| h.range_header.clone())
        .collect();
    assert_eq!(
        s1_ranges,
        vec![
            Some(expected_first_range.clone()),
            Some(expected_doubled_range),
            None,
        ],
        "shard 00001 must execute 256 KiB -> 512 KiB Range doubling before full download"
    );

    // Each of the 4 skipped shards (00002, 00004, 00005, 00006) received ONLY 1 tiny 206 Range probe!
    for skipped_idx in [2usize, 4, 5, 6] {
        let skipped = gguf_shard_name(skipped_idx, GGUF_REPO_SHARDS);
        let shard_hits: Vec<&RecordedRangeHit> =
            recorded.iter().filter(|h| h.file == skipped).collect();
        assert_eq!(
            shard_hits.len(),
            1,
            "skipped shard {skipped} must receive strictly 1 Range header probe, got {shard_hits:?}"
        );
        assert_eq!(shard_hits[0].status, StatusCode::PARTIAL_CONTENT.as_u16());
        assert_eq!(
            shard_hits[0].range_header.as_deref(),
            Some(expected_first_range.as_str())
        );
        assert!(
            shard_hits[0].bytes_sent < blobs[&skipped].len(),
            "probe must fetch strictly fewer bytes than full shard {skipped}"
        );
    }
    assert!(
        !recorded.iter().any(|h| h.file == "mmproj-F16.gguf"),
        "worker pull must send 0 requests for mmproj-F16.gguf"
    );

    // Open the selectively pulled partial-disk split GGUF directly via GgufMappedStore::open_filtered!
    let store = flm_safetensors::GgufMappedStore::open_filtered(worker_dir.join(&s1), |name| {
        worker_filter.is_tensor_required(name)
    })
    .expect("open selectively pulled split GGUF");
    assert_eq!(store.shard_count(), 1);
    assert_eq!(store.architecture(), Some("deepseek2"));
    assert_eq!(store.vocabulary_tokens().map(<[String]>::len), Some(12_000));
    assert_eq!(
        store
            .tensor_bytes("blk.5.ffn_gate_exps.weight")
            .expect("read blk.5"),
        &[0x25; 144]
    );

    // 2. Thin coordinator (0..0) downloads ONLY 00001 + 00006 + mmproj + preprocessor_config.json!
    hits.lock().expect("lock").clear();
    let coord_opts = PullOptions::new()
        .with_shard_filter(ShardLayerFilter::coordinator_only())
        .with_folder_override("coord-node");
    let (coord_dir, coord_sel) = client
        .pull(&source, &coord_opts, tmp.path(), |_ev| {})
        .await
        .expect("coordinator split-GGUF pull");
    let s6 = gguf_shard_name(6, GGUF_REPO_SHARDS);
    let csel = coord_sel.expect("coord SelectedGguf");
    assert_eq!(csel.file_paths(), vec![s1.as_str(), s6.as_str()]);
    assert!(csel.mmproj_file.is_some());
    assert!(coord_dir.join(&s1).is_file() && coord_dir.join(&s6).is_file());
    assert!(coord_dir.join("mmproj-F16.gguf").is_file());
    assert!(coord_dir.join("preprocessor_config.json").is_file());
    for mid in 2..=5usize {
        assert!(
            !coord_dir
                .join(gguf_shard_name(mid, GGUF_REPO_SHARDS))
                .exists()
        );
    }

    // 3. Out-of-range worker filter (90..93) fails loudly without downloading any full shard!
    let bad_opts = PullOptions::new()
        .with_shard_filter(ShardLayerFilter::worker(90, 93).expect("90..93"))
        .with_folder_override("bad-worker");
    let bad_err = client
        .pull(&source, &bad_opts, tmp.path(), |_ev| {})
        .await
        .expect_err("out-of-range layer filter must fail loudly");
    assert!(
        matches!(bad_err, HubError::InvalidManifest { .. }),
        "got: {bad_err:?}"
    );

    server_task.abort();
}
