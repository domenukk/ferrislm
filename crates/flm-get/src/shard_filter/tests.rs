use std::collections::BTreeMap;

use super::*;

#[derive(Serialize)]
struct TestIndex {
    weight_map: BTreeMap<String, String>,
}

fn encode_index(entries: &[(&str, &str)]) -> String {
    let weight_map = entries
        .iter()
        .map(|&(k, v)| (k.to_owned(), v.to_owned()))
        .collect();
    serde_json::to_string(&TestIndex { weight_map }).expect("serialize safetensors index")
}

fn owned(items: &[&str]) -> Vec<String> {
    items.iter().map(|&s| s.to_owned()).collect()
}

#[test]
fn shard_filter_classifies_deepseek_layer61_mtp_for_head_coord_and_workers() -> Result<()> {
    let [
        s_emb,
        s_first_layer,
        s_last_layer,
        s_head,
        s_mtp_exp,
        s_mtp_fus,
    ] = [
        "model-00001-of-00163.safetensors",
        "model-00002-of-00163.safetensors",
        "model-00160-of-00163.safetensors",
        "model-00161-of-00163.safetensors",
        "model-00162-of-00163.safetensors",
        "model-00163-of-00163.safetensors",
    ];
    let index_json = encode_index(&[
        ("model.embed_tokens.weight", s_emb),
        ("model.layers.0.self_attn.q_a_proj.weight", s_first_layer),
        (
            "model.layers.60.mlp.experts.0.gate_proj.weight",
            s_last_layer,
        ),
        ("model.norm.weight", s_head),
        ("lm_head.weight", s_head),
        ("model.layers.61.self_attn.q_a_proj.weight", s_mtp_exp),
        ("model.layers.61.mlp.experts.0.gate_proj.weight", s_mtp_exp),
        ("model.layers.61.enorm.weight", s_mtp_fus),
        ("model.layers.61.hnorm.weight", s_mtp_fus),
        ("model.layers.61.eh_proj.weight", s_mtp_fus),
        ("model.layers.61.shared_head.norm.weight", s_mtp_fus),
        ("model.layers.61.shared_head.head.weight", s_mtp_fus),
    ]);
    let repo = owned(&[
        "config.json",
        FILE_SAFETENSORS_INDEX,
        s_emb,
        s_first_layer,
        s_last_layer,
        s_head,
        s_mtp_exp,
        s_mtp_fus,
    ]);
    let head = filter_repo_files_for_shard(&repo, &index_json, ShardLayerFilter::head(0, 3)?)?;
    let coord =
        filter_repo_files_for_shard(&repo, &index_json, ShardLayerFilter::coordinator_only())?;
    assert!(head.iter().any(|f| f == s_mtp_exp) && head.iter().any(|f| f == s_mtp_fus));
    assert!(coord.iter().any(|f| f == s_mtp_exp) && coord.iter().any(|f| f == s_mtp_fus));
    assert!(!head.iter().any(|f| f == s_last_layer) && !coord.iter().any(|f| f == s_first_layer));
    for end in [61usize, 64] {
        let w =
            filter_repo_files_for_shard(&repo, &index_json, ShardLayerFilter::worker(58, end)?)?;
        assert!(w.iter().any(|f| f == s_last_layer));
        for forbidden in [s_mtp_exp, s_mtp_fus, s_emb, s_head] {
            assert!(!w.iter().any(|f| f == forbidden));
        }
    }
    Ok(())
}

#[test]
fn shard_filter_classifies_qwen_mtp_and_split_gguf_nextn_shards() -> Result<()> {
    let [q1, q2, q3, q4] = [
        "model-00001-of-00004.safetensors",
        "model-00002-of-00004.safetensors",
        "model-00003-of-00004.safetensors",
        "model-00004-of-00004.safetensors",
    ];
    let repo = owned(&["config.json", FILE_SAFETENSORS_INDEX, q1, q2, q3, q4]);
    for pfx in ["mtp", "model.mtp", "language_model.mtp"] {
        let idx = encode_index(&[
            ("model.embed_tokens.weight", q1),
            ("model.layers.0.self_attn.q_proj.weight", q2),
            ("model.norm.weight", q3),
            ("lm_head.weight", q3),
            (&format!("{pfx}.pre_fc_norm_embedding.weight"), q4),
            (&format!("{pfx}.pre_fc_norm_hidden.weight"), q4),
            (&format!("{pfx}.fc.weight"), q4),
            (&format!("{pfx}.layers.0.self_attn.q_proj.weight"), q4),
            (&format!("{pfx}.norm.weight"), q4),
        ]);
        let worker = filter_repo_files_for_shard(&repo, &idx, ShardLayerFilter::worker(0, 1)?)?;
        let head = filter_repo_files_for_shard(&repo, &idx, ShardLayerFilter::head(0, 1)?)?;
        let coord = filter_repo_files_for_shard(&repo, &idx, ShardLayerFilter::coordinator_only())?;
        assert!(!worker.iter().any(|f| f == q4));
        assert!(head.iter().any(|f| f == q4) && coord.iter().any(|f| f == q4));
        assert!(!coord.iter().any(|f| f == q2));
    }

    let [g1, g2, g3, g4, g5] = [
        "ds-00001-of-00005.gguf",
        "ds-00002-of-00005.gguf",
        "ds-00003-of-00005.gguf",
        "ds-00004-of-00005.gguf",
        "ds-00005-of-00005.gguf",
    ];
    let shards = vec![
        (
            g1.to_owned(),
            owned(&["token_embd.weight", "blk.0.attn_q_a.weight"]),
        ),
        (
            g2.to_owned(),
            owned(&["blk.60.attn_q_a.weight", "blk.60.ffn_gate_exps.weight"]),
        ),
        (
            g3.to_owned(),
            owned(&["output_norm.weight", "output.weight"]),
        ),
        (
            g4.to_owned(),
            owned(&["blk.61.attn_q_a.weight", "blk.61.ffn_gate_exps.weight"]),
        ),
        (
            g5.to_owned(),
            owned(&[
                "blk.61.nextn.enorm.weight",
                "blk.61.nextn.hnorm.weight",
                "blk.61.nextn.eh_proj.weight",
                "blk.61.nextn.shared_head_norm.weight",
            ]),
        ),
    ];
    assert_eq!(
        select_split_gguf_shards(&shards, ShardLayerFilter::worker(58, 62)?)?,
        vec![g1, g2]
    );
    let head = select_split_gguf_shards(&shards, ShardLayerFilter::head(0, 3)?)?;
    assert_eq!(head, vec![g1, g3, g4, g5]);
    assert_eq!(
        select_split_gguf_shards(&shards, ShardLayerFilter::coordinator_only())?,
        head
    );
    Ok(())
}

#[test]
fn qwen4exp_per_layer_token_embd_only_downloaded_for_ple_layer_holder_and_full() -> Result<()> {
    let [s_emb, s_ple, s_first_layer, s_l1, s_l4, s_head] = [
        "qwen4exp-00001-of-00006.safetensors",
        "qwen4exp-00002-of-00006.safetensors",
        "qwen4exp-00003-of-00006.safetensors",
        "qwen4exp-00004-of-00006.safetensors",
        "qwen4exp-00005-of-00006.safetensors",
        "qwen4exp-00006-of-00006.safetensors",
    ];
    let idx = encode_index(&[
        ("token_embd.weight", s_emb),
        ("per_layer_token_embd.weight", s_ple),
        ("blk.0.attn_norm.weight", s_first_layer),
        ("blk.1.attn_norm.weight", s_l1),
        ("blk.4.attn_norm.weight", s_l4),
        ("output_norm.weight", s_head),
        ("output.weight", s_head),
    ]);
    let repo = owned(&[
        "config.json",
        FILE_SAFETENSORS_INDEX,
        s_emb,
        s_ple,
        s_first_layer,
        s_l1,
        s_l4,
        s_head,
    ]);

    // Default `ple_layers == [1]`:
    // 1. Full role always retains the 28.8 GiB `per_layer_token_embd` shard.
    let full = filter_repo_files_for_shard(&repo, &idx, ShardLayerFilter::full())?;
    assert!(full.iter().any(|f| f == s_ple));

    // 2. Coordinator `0..0`, `0..1`-only head, and `4..48` worker all skip `per_layer_token_embd`!
    let coord = filter_repo_files_for_shard(&repo, &idx, ShardLayerFilter::coordinator_only())?;
    assert!(!coord.iter().any(|f| f == s_ple));

    let head_0_1 = filter_repo_files_for_shard(&repo, &idx, ShardLayerFilter::head(0, 1)?)?;
    assert!(head_0_1.iter().any(|f| f == s_first_layer));
    assert!(
        !head_0_1.iter().any(|f| f == s_ple),
        "0..1 head does not run blk.1 and must save 28.8 GiB"
    );

    let worker_4_48 = filter_repo_files_for_shard(&repo, &idx, ShardLayerFilter::worker(4, 48)?)?;
    assert!(worker_4_48.iter().any(|f| f == s_l4));
    assert!(
        !worker_4_48.iter().any(|f| f == s_ple),
        "worker 4..48 must skip per_layer_token_embd"
    );

    // 3. Worker `1..4` AND hybrid head `0..3` contain `blk.1` and pull `per_layer_token_embd`!
    let worker_1_4 = filter_repo_files_for_shard(&repo, &idx, ShardLayerFilter::worker(1, 4)?)?;
    assert_eq!(
        worker_1_4,
        owned(&["config.json", FILE_SAFETENSORS_INDEX, s_ple, s_l1])
    );

    let head_0_3 = filter_repo_files_for_shard(&repo, &idx, ShardLayerFilter::head(0, 3)?)?;
    assert!(head_0_3.iter().any(|f| f == s_ple));

    // 4. Explicit `with_ple_layers(vec![4])` routes `per_layer_token_embd` to worker `4..48` only.
    let custom_ple = ShardLayerFilter::parse_ple_layers_csv("4, 12")?;
    assert_eq!(custom_ple, vec![4, 12]);
    let w_1_4_custom = filter_repo_files_for_shard(
        &repo,
        &idx,
        ShardLayerFilter::worker(1, 4)?.with_ple_layers(custom_ple.clone()),
    )?;
    assert!(!w_1_4_custom.iter().any(|f| f == s_ple));
    let w_4_8_custom = filter_repo_files_for_shard(
        &repo,
        &idx,
        ShardLayerFilter::worker(4, 8)?.with_ple_layers(custom_ple),
    )?;
    assert!(w_4_8_custom.iter().any(|f| f == s_ple));

    // 5. Split-GGUF parity: `per_layer_token_embd.weight` shard only kept on blk.1 holder.
    let gguf_shards = vec![
        (
            "q4-00001-of-00004.gguf".to_owned(),
            owned(&["token_embd.weight", "blk.0.attn_q.weight"]),
        ),
        (
            "q4-00002-of-00004.gguf".to_owned(),
            owned(&["per_layer_token_embd.weight"]),
        ),
        (
            "q4-00003-of-00004.gguf".to_owned(),
            owned(&["blk.1.attn_q.weight"]),
        ),
        (
            "q4-00004-of-00004.gguf".to_owned(),
            owned(&["blk.4.attn_q.weight", "output.weight"]),
        ),
    ];
    assert_eq!(
        select_split_gguf_shards(&gguf_shards, ShardLayerFilter::head(0, 1)?)?,
        owned(&["q4-00001-of-00004.gguf", "q4-00004-of-00004.gguf"])
    );
    assert_eq!(
        select_split_gguf_shards(&gguf_shards, ShardLayerFilter::worker(1, 4)?)?,
        owned(&[
            "q4-00001-of-00004.gguf",
            "q4-00002-of-00004.gguf",
            "q4-00003-of-00004.gguf"
        ])
    );
    assert_eq!(
        select_split_gguf_shards(&gguf_shards, ShardLayerFilter::worker(4, 48)?)?,
        owned(&["q4-00001-of-00004.gguf", "q4-00004-of-00004.gguf"])
    );
    Ok(())
}

#[test]
fn gemma4_embed_tokens_per_layer_remains_included_for_all_layer_holding_roles() -> Result<()> {
    let gemma_ple = "model.language_model.embed_tokens_per_layer.weight";
    assert!(ShardLayerFilter::full().is_tensor_required(gemma_ple));
    assert!(ShardLayerFilter::head(0, 1)?.is_tensor_required(gemma_ple));
    assert!(ShardLayerFilter::worker(1, 4)?.is_tensor_required(gemma_ple));
    assert!(ShardLayerFilter::worker(12, 24)?.is_tensor_required(gemma_ple));
    assert!(!ShardLayerFilter::coordinator_only().is_tensor_required(gemma_ple));
    Ok(())
}
