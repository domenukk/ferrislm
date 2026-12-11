//! Unit tests for native in-model `MTP` / `nextn` sizing, head-RAM budgeting, graceful tight-RAM
//! fallback, safetensors/GGUF scanning, and analytical `2.1x` / `2.6x` speedup estimation.

use std::collections::BTreeMap;

use flm_safetensors::{
    FILE_SAFETENSORS_INDEX, GGUF_DEFAULT_ALIGNMENT, GgufMetadataValue, GgufTensorType,
    build_gguf_v3_bytes,
};

use super::*;

#[derive(serde::Serialize)]
struct ShardIndexFixture {
    weight_map: BTreeMap<String, String>,
}

#[test]
fn cluster_planner_presets_populate_accurate_native_mtp_layers_and_bytes() {
    let ds = ClusterModelProfile::deepseek_v3_671b(BITS_PER_WEIGHT_Q4_K);
    assert_eq!(ds.mtp_layers, 1);
    assert!(
        ds.mtp_bytes > 5 * BYTES_PER_GIB && ds.mtp_bytes < 8 * BYTES_PER_GIB,
        "DeepSeek-V3 Q4_K layer-61 MTP should be ~6 GiB, got {} B",
        ds.mtp_bytes
    );

    let qwen_next = ClusterModelProfile::qwen3_next_80b_a3b(BITS_PER_WEIGHT_Q4_K);
    assert_eq!(qwen_next.mtp_layers, 1);
    assert!(
        qwen_next.mtp_bytes > 512 * BYTES_PER_MIB_U64 && qwen_next.mtp_bytes < 2 * BYTES_PER_GIB,
        "Qwen3-Next-80B Q4_K mtp.* should be ~0.9 GiB, got {} B",
        qwen_next.mtp_bytes
    );

    let qwen35 = ClusterModelProfile::qwen3_5_397b_a17b(BITS_PER_WEIGHT_Q4_K);
    assert_eq!(qwen35.mtp_layers, 1);
    assert!(
        qwen35.mtp_bytes > 3 * BYTES_PER_GIB && qwen35.mtp_bytes < 5 * BYTES_PER_GIB,
        "Qwen3.5-397B Q4_K mtp.* should be ~3.7 GiB, got {} B",
        qwen35.mtp_bytes
    );
}

#[test]
fn cluster_planner_enables_mtp_with_headroom_and_gracefully_disables_when_head_tight()
-> flm_common::Result<()> {
    let ds_q4 = ClusterModelProfile::deepseek_v3_671b(BITS_PER_WEIGHT_Q4_K);
    let fleet_24g = parse_phone_fleet_spec("20x24G")?;
    let opts = ClusterPlanOptions {
        speculative_draft_k: 0,
        ..ClusterPlanOptions::default()
    };
    let plan_1l = solve_multi_phone_cluster_plan(&ds_q4, &fleet_24g, &opts)?;
    assert!(plan_1l.mtp_enabled_on_head);
    assert!((plan_1l.perf.native_mtp_speedup_x - NATIVE_MTP_SINGLE_LAYER_SPEEDUP_X).abs() < 1e-9);
    assert!(
        (plan_1l.perf.estimated_native_mtp_tok_per_s
            - plan_1l.perf.estimated_decode_tok_per_s * NATIVE_MTP_SINGLE_LAYER_SPEEDUP_X)
            .abs()
            < 1e-6
    );
    assert!(
        (plan_1l.perf.estimated_speculative_tok_per_s
            - plan_1l.perf.estimated_native_mtp_tok_per_s)
            .abs()
            < 1e-6
    );
    let head_1l = plan_1l.assignments.first().expect("head assignment");
    assert!(
        head_1l.resident_weight_bytes
            > ds_q4.embed_weight_bytes + ds_q4.head_weight_bytes + ds_q4.mtp_bytes
    );

    // Multi-layer MTP (2 layers) reports ~2.6x speedup when head has headroom.
    let mut qwen_multi = ClusterModelProfile::qwen3_next_80b_a3b(BITS_PER_WEIGHT_Q4_K);
    qwen_multi.mtp_layers = 2;
    qwen_multi.mtp_bytes = qwen_multi.mtp_bytes.saturating_mul(2);
    let fleet_qwen = parse_phone_fleet_spec("20x12G")?;
    let plan_2l = solve_multi_phone_cluster_plan(&qwen_multi, &fleet_qwen, &opts)?;
    assert!(plan_2l.mtp_enabled_on_head);
    assert!((plan_2l.perf.native_mtp_speedup_x - NATIVE_MTP_MULTI_LAYER_SPEEDUP_X).abs() < 1e-9);
    assert!(
        plan_2l.perf.estimated_native_mtp_tok_per_s > plan_2l.perf.estimated_decode_tok_per_s * 2.5
    );

    // Tight head RAM on Qwen3.5-397B Q4_K (20 x 12.5 GiB Hybrid AND 1 x 3 GiB CoordinatorOnly):
    // must remain feasible by setting `mtp_enabled_on_head = false` instead of failing!
    let qwen35 = ClusterModelProfile::qwen3_5_397b_a17b(BITS_PER_WEIGHT_Q4_K);
    let tight_hybrid_fleet = parse_phone_fleet_spec("20x12.5G")?;
    let tight_hybrid = solve_multi_phone_cluster_plan(&qwen35, &tight_hybrid_fleet, &opts)?;
    assert!(!tight_hybrid.mtp_enabled_on_head);
    assert!((tight_hybrid.perf.native_mtp_speedup_x - 1.0).abs() < 1e-9);
    assert!(
        tight_hybrid
            .advisories
            .iter()
            .any(|msg| msg.contains("native MTP head"))
    );

    let tight_coord_fleet = parse_phone_fleet_spec("1x3G,20x16G")?;
    let coord_opts = ClusterPlanOptions {
        head_mode: HeadRoleMode::CoordinatorOnly,
        speculative_draft_k: 0,
        ..ClusterPlanOptions::default()
    };
    let tight_coord = solve_multi_phone_cluster_plan(&qwen35, &tight_coord_fleet, &coord_opts)?;
    assert_eq!(tight_coord.head_node_name, "phone-00");
    assert!(!tight_coord.mtp_enabled_on_head);
    Ok(())
}

#[test]
fn cluster_planner_scans_qwen_mtp_deepseek_eh_proj_and_gguf_nextn_files() -> flm_common::Result<()>
{
    // 1. Qwen safetensors index with `mtp.*` shard
    let qwen_dir = tempfile::tempdir()?;
    let qwen_cfg = r#"{
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": 256,
        "max_position_embeddings": 2048,
        "rope_theta": 10000.0,
        "mtp_num_hidden_layers": 1
    }"#;
    std::fs::write(qwen_dir.path().join("config.json"), qwen_cfg)?;
    let mut wm = BTreeMap::new();
    wm.insert(
        "model.embed_tokens.weight".to_owned(),
        "s1.safetensors".to_owned(),
    );
    for l in 0..4 {
        wm.insert(
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            "s2.safetensors".to_owned(),
        );
    }
    wm.insert("model.norm.weight".to_owned(), "s3.safetensors".to_owned());
    wm.insert("lm_head.weight".to_owned(), "s3.safetensors".to_owned());
    wm.insert("mtp.fc.weight".to_owned(), "s4-mtp.safetensors".to_owned());
    wm.insert(
        "mtp.layers.0.self_attn.q_proj.weight".to_owned(),
        "s4-mtp.safetensors".to_owned(),
    );
    std::fs::write(
        qwen_dir.path().join(FILE_SAFETENSORS_INDEX),
        serde_json::to_vec(&ShardIndexFixture { weight_map: wm })?,
    )?;
    let qwen_prof = ClusterModelProfile::from_model_dir(qwen_dir.path(), None, None)?;
    assert_eq!(qwen_prof.mtp_layers, 1);
    assert!(qwen_prof.mtp_bytes > 0);
    assert_eq!(qwen_prof.mtp_shard_files, vec!["s4-mtp.safetensors"]);

    let plan = solve_multi_phone_cluster_plan(
        &qwen_prof,
        &parse_phone_fleet_spec("2x4G")?,
        &ClusterPlanOptions::default(),
    )?;
    assert!(plan.mtp_enabled_on_head);
    assert!(
        plan.assignments
            .first()
            .is_some_and(|h| h.shard_files.iter().any(|s| s == "s4-mtp.safetensors"))
    );
    assert!(
        plan.assignments
            .get(1)
            .is_some_and(|w| !w.shard_files.iter().any(|s| s == "s4-mtp.safetensors"))
    );

    // 2. GGUF checkpoint with `blk.2.nextn.{enorm,hnorm,eh_proj,shared_head_norm}.weight`
    let gguf_dir = tempfile::tempdir()?;
    let gguf_path = gguf_dir.path().join("tiny-nextn.gguf");
    let meta = [
        (
            "general.architecture",
            GgufMetadataValue::String("qwen3".to_owned()),
        ),
        ("qwen3.block_count", GgufMetadataValue::U32(2)),
        ("qwen3.embedding_length", GgufMetadataValue::U32(32)),
        ("qwen3.feed_forward_length", GgufMetadataValue::U32(64)),
        ("qwen3.attention.head_count", GgufMetadataValue::U32(2)),
        ("qwen3.attention.head_count_kv", GgufMetadataValue::U32(2)),
        ("qwen3.attention.key_length", GgufMetadataValue::U32(16)),
        ("qwen3.context_length", GgufMetadataValue::U32(128)),
        ("qwen3.vocab_size", GgufMetadataValue::U32(32)),
    ];
    let z32 = vec![0_u8; 32 * 4];
    let z32x32 = vec![0_u8; 32 * 32 * 4];
    let z64x32 = vec![0_u8; 64 * 32 * 4];
    let d32 = [32_u64];
    let d32x32 = [32_u64, 32];
    let d64x32 = [64_u64, 32];
    let tensors: &[(&str, &[u64], GgufTensorType, &[u8])] = &[
        ("token_embd.weight", &d32x32, GgufTensorType::F32, &z32x32),
        ("blk.0.attn_q.weight", &d32x32, GgufTensorType::F32, &z32x32),
        ("blk.1.attn_q.weight", &d32x32, GgufTensorType::F32, &z32x32),
        ("output_norm.weight", &d32, GgufTensorType::F32, &z32),
        ("output.weight", &d32x32, GgufTensorType::F32, &z32x32),
        ("blk.2.nextn.enorm.weight", &d32, GgufTensorType::F32, &z32),
        ("blk.2.nextn.hnorm.weight", &d32, GgufTensorType::F32, &z32),
        (
            "blk.2.nextn.eh_proj.weight",
            &d64x32,
            GgufTensorType::F32,
            &z64x32,
        ),
        (
            "blk.2.nextn.shared_head_norm.weight",
            &d32,
            GgufTensorType::F32,
            &z32,
        ),
    ];
    let gguf_bytes = build_gguf_v3_bytes(&meta, tensors, GGUF_DEFAULT_ALIGNMENT)?;
    std::fs::write(&gguf_path, gguf_bytes)?;

    let gguf_prof = ClusterModelProfile::from_model_dir(&gguf_path, None, None)?;
    assert_eq!(gguf_prof.mtp_layers, 1);
    let expected_mtp_bytes = (32 * 3 + 64 * 32) * 4;
    assert_eq!(gguf_prof.mtp_bytes, expected_mtp_bytes);
    Ok(())
}

#[test]
fn qwen4exp_preset_gguf_scanner_and_ple_storage_nudging() -> flm_common::Result<()> {
    let q4 = ClusterModelProfile::from_preset("qwen3.8-flash-next", BITS_PER_WEIGHT_Q4_K)?;
    assert_eq!(q4.architecture, ARCH_QWEN4EXP);
    assert_eq!(q4.num_layers(), 48);
    assert_eq!(q4.hidden_size, 2560);
    assert_eq!(q4.hc_count, 4);
    assert_eq!(q4.wire_residual_dim(), 10_240);
    assert_eq!(q4.ple_layers, vec![1]);
    assert_eq!(q4.ple_table_bytes, QWEN4EXP_PLE_TABLE_Q4_0_BYTES);
    assert_eq!(q4.mtp_layers, 1);
    assert_eq!(q4.mtp_bytes, QWEN4EXP_MTP_Q4_0_BYTES);
    let gdn = q4
        .layers
        .iter()
        .filter(|l| matches!(l.attention_kind, LayerStateKind::LinearRecurrent { .. }))
        .count();
    let qsa = q4
        .layers
        .iter()
        .filter(|l| matches!(l.attention_kind, LayerStateKind::KvAttention { .. }))
        .count();
    assert_eq!((gdn, qsa), (36, 12));

    let q8 = ClusterModelProfile::from_preset("qwen4exp", BITS_PER_WEIGHT_Q8_0)?;
    assert_eq!(q8.ple_table_bytes, QWEN4EXP_PLE_TABLE_Q8_0_BYTES);

    // GGUF scanner reads `qwen4exp.ple.layers`, `qwen4exp.hyper_connection.count`, and PLE bytes.
    let tmp = tempfile::tempdir()?;
    let gguf_path = tmp.path().join("qwen4exp-mini.gguf");
    let ple_blob = vec![0_u8; 4096];
    let small = vec![0_u8; 256];
    let d_ple = [1024_u64];
    let d_sm = [64_u64];
    let meta = [
        (
            "general.architecture",
            GgufMetadataValue::String("qwen4exp".to_owned()),
        ),
        ("qwen4exp.block_count", GgufMetadataValue::U32(4)),
        ("qwen4exp.embedding_length", GgufMetadataValue::U32(2560)),
        ("qwen4exp.hyper_connection.count", GgufMetadataValue::U32(4)),
        (
            "qwen4exp.ple.layers",
            GgufMetadataValue::U32Array(vec![1, 3]),
        ),
        ("qwen4exp.context_length", GgufMetadataValue::U32(65_536)),
    ];
    let tensors: &[(&str, &[u64], GgufTensorType, &[u8])] = &[
        ("token_embd.weight", &d_sm, GgufTensorType::F32, &small),
        (
            "per_layer_token_embd.weight",
            &d_ple,
            GgufTensorType::F32,
            &ple_blob,
        ),
        ("blk.0.attn_norm.weight", &d_sm, GgufTensorType::F32, &small),
        ("blk.1.attn_norm.weight", &d_sm, GgufTensorType::F32, &small),
        ("output.weight", &d_sm, GgufTensorType::F32, &small),
    ];
    std::fs::write(
        &gguf_path,
        build_gguf_v3_bytes(&meta, tensors, GGUF_DEFAULT_ALIGNMENT)?,
    )?;
    let scanned = ClusterModelProfile::from_model_dir(&gguf_path, None, None)?;
    assert_eq!(scanned.hc_count, 4);
    assert_eq!(scanned.wire_residual_dim(), 10_240);
    assert_eq!(scanned.ple_layers, vec![1, 3]);
    assert_eq!(scanned.ple_table_bytes, 4096);

    // Phone 0 lacks 30+ GiB free disk while Phone 1 has 64 GiB -> nudges 0/1 boundary to `0..1` + `1..k`!
    let mut fleet = parse_phone_fleet_spec("8x16G")?;
    fleet[0].free_disk_bytes = Some(16 * BYTES_PER_GIB);
    for worker in fleet.iter_mut().skip(1) {
        worker.free_disk_bytes = Some(64 * BYTES_PER_GIB);
    }
    let mut q4_with_ple_shard = q4.clone();
    q4_with_ple_shard.ple_shard_files = vec!["ple-table.safetensors".to_owned()];
    let nudged =
        solve_multi_phone_cluster_plan(&q4_with_ple_shard, &fleet, &ClusterPlanOptions::default())?;
    assert_eq!(
        nudged.assignments[0].layers,
        Some(flm_config::placement::LayerRangeSpec { start: 0, end: 1 }),
        "head with 16 GiB free flash must be nudged to 0..1 so blk.1 lands on phone-01"
    );
    assert_eq!(nudged.assignments[0].ple_disk_bytes, 0);
    assert!(
        !nudged.assignments[0]
            .shard_files
            .iter()
            .any(|f| f == "ple-table.safetensors")
    );
    let p1_layers = nudged.assignments[1].layers.expect("phone-01 layers");
    assert!(p1_layers.start <= 1 && p1_layers.end > 1);
    assert_eq!(
        nudged.assignments[1].ple_disk_bytes,
        QWEN4EXP_PLE_TABLE_Q4_0_BYTES
    );
    assert!(
        nudged.assignments[1]
            .shard_files
            .iter()
            .any(|f| f == "ple-table.safetensors")
    );

    // If EVERY phone has only 20 GiB free disk, fail with clear `per_layer_token_embd` byte count.
    for node in &mut fleet {
        node.free_disk_bytes = Some(20 * BYTES_PER_GIB);
    }
    let err = solve_multi_phone_cluster_plan(&q4, &fleet, &ClusterPlanOptions::default())
        .expect_err("20 GiB free disk cannot fit 28.8 GiB per_layer_token_embd");
    let msg = err.to_string();
    assert!(msg.contains("per_layer_token_embd"), "got: {msg}");
    assert!(
        msg.contains(&QWEN4EXP_PLE_TABLE_Q4_0_BYTES.to_string()),
        "got: {msg}"
    );
    Ok(())
}

#[test]
fn load_crash_breadcrumb_browser_caps_and_context_ladder() -> flm_common::Result<()> {
    let layer_b = BYTES_PER_GIB;
    assert_eq!(
        compute_post_crash_pledge_cap(4, layer_b, 4 * layer_b, 0),
        PostCrashShareDecision::Unchanged
    );
    assert_eq!(
        compute_post_crash_pledge_cap(4, layer_b, 4 * layer_b, 1),
        PostCrashShareDecision::ReducedBytes(2 * layer_b)
    );
    assert_eq!(
        compute_post_crash_pledge_cap(2, layer_b, 1536 * BYTES_PER_MIB_U64, 1),
        PostCrashShareDecision::ReducedBytes(layer_b)
    );
    assert_eq!(
        compute_post_crash_pledge_cap(1, layer_b, layer_b, 1),
        PostCrashShareDecision::ExcludeWorker
    );
    assert_eq!(
        compute_post_crash_pledge_cap(6, layer_b, 6 * layer_b, 2),
        PostCrashShareDecision::ExcludeWorker
    );

    // Mobile browser ceilings (`pooled#207`).
    assert_eq!(
        MobileBrowserKind::IosSafari.tab_memory_ceiling_bytes(),
        BYTES_PER_GIB
    );
    assert_eq!(
        MobileBrowserKind::AndroidBrowser {
            device_memory_gb: 2
        }
        .tab_memory_ceiling_bytes(),
        BYTES_PER_GIB.div_euclid(2)
    );
    assert_eq!(
        MobileBrowserKind::AndroidBrowser {
            device_memory_gb: 6
        }
        .tab_memory_ceiling_bytes(),
        BYTES_PER_GIB
    );
    assert_eq!(
        MobileBrowserKind::AndroidBrowser {
            device_memory_gb: 12
        }
        .tab_memory_ceiling_bytes(),
        2 * BYTES_PER_GIB
    );

    // Crash breadcrumb lifecycle: simulated SIGKILL (dropped guard) -> repeat death -> clean disarm.
    let tmp = tempfile::tempdir()?;
    let range = flm_config::placement::LayerRangeSpec { start: 4, end: 8 };
    let g1 = LoadCrashGuard::begin(tmp.path(), "qwen4exp", range, 4 * BYTES_PER_GIB)?;
    assert_eq!(g1.prior_consecutive_deaths(), 0);
    drop(g1); // Simulate silent OS Jetsam kill before load finishes.
    let g2 = LoadCrashGuard::begin(tmp.path(), "qwen4exp", range, 2 * BYTES_PER_GIB)?;
    assert_eq!(g2.prior_consecutive_deaths(), 1);
    assert_eq!(g2.active_breadcrumb().consecutive_deaths, 2);
    let clean = g2.disarm_on_load_complete()?;
    assert_eq!(clean, 2 * BYTES_PER_GIB);
    assert_eq!(inspect_load_crash_breadcrumb(tmp.path(), "qwen4exp")?, None);
    assert_eq!(
        read_last_clean_pledge_bytes(tmp.path(), "qwen4exp")?,
        Some(2 * BYTES_PER_GIB)
    );

    // Context ladder: Qwen Flash (`kv_heads=2, head_dim=256, elem=2` -> 1 KiB/token single K/V buffer)
    // Under 64 MiB binding limit -> max_ctx == 65,536, so requesting 131,072 steps down to 65,536!
    let qwen = ClusterModelProfile::qwen3_next_80b_a3b(BITS_PER_WEIGHT_Q4_K);
    assert_eq!(
        max_ctx_for_binding_limit(&qwen, 64 * BYTES_PER_MIB_U64, 2),
        65_536
    );
    assert_eq!(
        max_ctx_for_binding_limit(&qwen, WEBGPU_DEFAULT_MAX_STORAGE_BINDING_BYTES, 2),
        131_072
    );
    let mut fleet = parse_phone_fleet_spec("12x12G")?;
    for node in &mut fleet {
        node.max_storage_binding_bytes = Some(64 * BYTES_PER_MIB_U64);
    }
    let ladder = plan_context_ladder(
        &qwen,
        &fleet,
        &ClusterPlanOptions {
            context_len: 131_072,
            ..ClusterPlanOptions::default()
        },
    )?;
    assert!(ladder.stepped_down);
    assert_eq!(ladder.selected_context_len, 65_536);
    assert!(ladder.plan.advisories.iter().any(|a| a.contains("65536")));

    // Requesting 8,192 promotes to the longest ladder step that adds ZERO extra active ring hops
    // (32,768 on 12x12G where 65,536 would add +1 hop; 65,536 on 12x16G up to the 64 MiB binding cap)!
    let base_8k = solve_multi_phone_cluster_plan(
        &qwen,
        &fleet,
        &ClusterPlanOptions {
            context_len: 8_192,
            ..ClusterPlanOptions::default()
        },
    )?;
    let promoted = plan_context_ladder(
        &qwen,
        &fleet,
        &ClusterPlanOptions {
            context_len: 8_192,
            ..ClusterPlanOptions::default()
        },
    )?;
    assert!(promoted.promoted_without_extra_hops);
    assert_eq!(promoted.selected_context_len, 65_536);
    assert_eq!(
        promoted.plan.perf.active_pipeline_stages,
        base_8k.perf.active_pipeline_stages
    );

    let mut fleet_16g = parse_phone_fleet_spec("12x16G")?;
    for node in &mut fleet_16g {
        node.max_storage_binding_bytes = Some(64 * BYTES_PER_MIB_U64);
    }
    let promoted_cap = plan_context_ladder(
        &qwen,
        &fleet_16g,
        &ClusterPlanOptions {
            context_len: 8_192,
            ..ClusterPlanOptions::default()
        },
    )?;
    assert!(promoted_cap.promoted_without_extra_hops);
    assert_eq!(promoted_cap.selected_context_len, 65_536);
    Ok(())
}

#[test]
fn ple_boundary_nudge_does_not_double_halve_prior_crash_node_ram()
-> Result<(), Box<dyn std::error::Error>> {
    // 4 uniform 1 GiB layers with a 4 GiB PLE table on blk.1.
    // - node-0 (head): 16 GiB RAM, only 2 GiB free disk (cannot hold the 4 GiB PLE table).
    // - node-1 (worker): 10 GiB raw RAM, `prior_load_deaths = 1` (single-halved by
    //   `apply_crash_and_browser_caps` to ~5.0 GiB; double-halving would crush it to ~2.5 GiB!).
    // After nudging blk.1..4 (3 GiB weights + 256 MiB overhead = 3.25 GiB) onto node-1,
    // 3.25 GiB fits cleanly inside ~5.0 GiB (1/2) while strictly exceeding ~2.5 GiB (1/4).
    let layers = (0..4)
        .map(|layer_index| LayerCostProfile {
            layer_index,
            attention_kind: LayerStateKind::LinearRecurrent {
                fixed_state_bytes: 0,
            },
            is_moe: false,
            total_experts: 0,
            active_experts: 0,
            resident_weight_bytes: BYTES_PER_GIB,
            active_weight_bytes_per_token: BYTES_PER_GIB,
            shard_files: vec![format!("layer-{layer_index}.safetensors")],
        })
        .collect();
    let profile = ClusterModelProfile {
        model_name: "ple-crash-nudge-test".to_owned(),
        architecture: "qwen4exp".to_owned(),
        bits_per_weight: BITS_PER_WEIGHT_Q4_K,
        hidden_size: 2048,
        hc_count: 1,
        vocab_size: 32_000,
        max_position_embeddings: 8_192,
        tie_word_embeddings: false,
        embed_weight_bytes: 256 * BYTES_PER_MIB_U64,
        head_weight_bytes: 256 * BYTES_PER_MIB_U64,
        mtp_layers: 0,
        mtp_bytes: 0,
        ple_layers: vec![1],
        ple_table_bytes: 4 * BYTES_PER_GIB,
        embed_shard_files: vec!["embed.safetensors".to_owned()],
        head_shard_files: vec!["head.safetensors".to_owned()],
        mtp_shard_files: Vec::new(),
        ple_shard_files: vec!["ple.safetensors".to_owned()],
        layers,
    };
    let mut head = PhoneNodeSpec::new("phone-head", "http://127.0.0.1:8080", 16 * BYTES_PER_GIB);
    head.free_disk_bytes = Some(2 * BYTES_PER_GIB);
    let mut worker =
        PhoneNodeSpec::new("phone-worker", "http://127.0.0.1:8081", 10 * BYTES_PER_GIB);
    worker.is_head_candidate = false;
    worker.free_disk_bytes = Some(16 * BYTES_PER_GIB);
    worker.prior_load_deaths = 1;

    let opts = ClusterPlanOptions {
        context_len: 4_096,
        minimize_hops: false,
        ..ClusterPlanOptions::default()
    };
    let plan = solve_multi_phone_cluster_plan(&profile, &[head, worker], &opts)?;
    let w = plan
        .assignments
        .iter()
        .find(|a| a.name == "phone-worker")
        .ok_or("missing phone-worker assignment")?;
    assert_eq!(w.ple_disk_bytes, 4 * BYTES_PER_GIB);
    assert!(
        w.total_used_bytes > (10 * BYTES_PER_GIB).div_euclid(4),
        "test must prove usage ({}) exceeds double-halved 1/4 RAM",
        w.total_used_bytes
    );
    assert!(w.total_used_bytes <= w.usable_ram_bytes);
    Ok(())
}

#[test]
fn cluster_plan_preserves_auto_activation_dtype_in_emitted_configs()
-> Result<(), Box<dyn std::error::Error>> {
    let profile = ClusterModelProfile::deepseek_v3_671b(3.4);
    let fleet = parse_phone_fleet_spec("20x16G")?;
    let plan = solve_multi_phone_cluster_plan(&profile, &fleet, &ClusterPlanOptions::default())?;
    assert_eq!(
        plan.perf.resolved_activation_dtype,
        flm_config::placement::WireActivationDType::Q8_0
    );
    let head_cfg = plan.to_head_placement_config()?;
    assert_eq!(
        head_cfg.activation_dtype,
        flm_config::placement::WireActivationDType::Auto
    );
    let worker_name = plan
        .assignments
        .iter()
        .find(|a| matches!(a.role, PlannedNodeRole::PrimaryWorker { .. }))
        .map(|a| a.name.clone())
        .ok_or("expected primary worker")?;
    let worker_cfg = plan.to_worker_placement_config(&worker_name)?;
    assert_eq!(
        worker_cfg.activation_dtype,
        flm_config::placement::WireActivationDType::Auto
    );
    assert!(
        worker_cfg.peers.iter().any(|p| p.roles.request_routing
            && !p.roles.layer_range_worker
            && p.layer_range.is_none()),
        "worker placement must authorize head direct_return peer via request_routing role"
    );
    assert!(worker_cfg.effective_layer_range_replica_groups().len() <= 1);
    Ok(())
}

#[test]
fn load_crash_guard_disarms_non_oom_errors_and_uses_unique_temp_files()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let range = flm_config::placement::LayerRangeSpec { start: 0, end: 4 };

    // Clean start + non-OOM error removes breadcrumb without recording a clean receipt.
    let g1 = LoadCrashGuard::begin(tmp.path(), "model-a", range, 4 * BYTES_PER_GIB)?;
    g1.disarm_on_non_oom_error()?;
    assert_eq!(inspect_load_crash_breadcrumb(tmp.path(), "model-a")?, None);
    assert_eq!(read_last_clean_pledge_bytes(tmp.path(), "model-a")?, None);

    // Prior 1-death crash + non-OOM error restores prior breadcrumb without escalating to 2 deaths.
    let killed = LoadCrashGuard::begin(tmp.path(), "model-a", range, 4 * BYTES_PER_GIB)?;
    drop(killed);
    let g2 = LoadCrashGuard::begin(tmp.path(), "model-a", range, 2 * BYTES_PER_GIB)?;
    assert_eq!(g2.active_breadcrumb().consecutive_deaths, 2);
    g2.disarm_on_non_oom_error()?;
    let restored = inspect_load_crash_breadcrumb(tmp.path(), "model-a")?
        .ok_or("prior crash breadcrumb must be preserved on non-OOM error")?;
    assert_eq!(restored.consecutive_deaths, 1);
    assert_eq!(restored.pledged_bytes, 4 * BYTES_PER_GIB);

    // Concurrent same-process breadcrumb writes must never collide on temp filename.
    let conc_dir = tmp.path().join("concurrent");
    std::fs::create_dir_all(&conc_dir)?;
    let mut handles = Vec::new();
    for idx in 0..4u64 {
        let dir = conc_dir.clone();
        handles.push(std::thread::spawn(move || {
            for iter in 0..8u64 {
                let g = LoadCrashGuard::begin(
                    &dir,
                    "conc-model",
                    range,
                    (idx + iter + 1) * BYTES_PER_MIB_U64,
                )?;
                drop(g);
            }
            std::io::Result::Ok(())
        }));
    }
    for h in handles {
        h.join().map_err(|_panic| "worker thread panicked")??;
    }
    Ok(())
}

#[test]
fn select_head_node_does_not_double_halve_prior_crash_head_ram()
-> Result<(), Box<dyn std::error::Error>> {
    // Head has 10 GiB raw RAM and `prior_load_deaths == 1` -> single-halved to 4.25 GiB (fits
    // 2.5 GiB embed+head + 0.25 GiB overhead + 1 GiB layer = 3.75 GiB), whereas double-halving
    // would collapse it to 2.125 GiB and falsely reject the 2.75 GiB head base in `select_head_node`.
    let layers = (0..4)
        .map(|layer_index| LayerCostProfile {
            layer_index,
            attention_kind: LayerStateKind::LinearRecurrent {
                fixed_state_bytes: 0,
            },
            is_moe: false,
            total_experts: 0,
            active_experts: 0,
            resident_weight_bytes: BYTES_PER_GIB,
            active_weight_bytes_per_token: BYTES_PER_GIB,
            shard_files: vec![format!("layer-{layer_index}.safetensors")],
        })
        .collect();
    let profile = ClusterModelProfile {
        model_name: "head-crash-single-halve-test".to_owned(),
        architecture: "qwen3_next".to_owned(),
        bits_per_weight: BITS_PER_WEIGHT_Q4_K,
        hidden_size: 2048,
        hc_count: 1,
        vocab_size: 32_000,
        max_position_embeddings: 8_192,
        tie_word_embeddings: false,
        embed_weight_bytes: 1_280 * BYTES_PER_MIB_U64,
        head_weight_bytes: 1_280 * BYTES_PER_MIB_U64,
        mtp_layers: 0,
        mtp_bytes: 0,
        ple_layers: Vec::new(),
        ple_table_bytes: 0,
        embed_shard_files: vec!["embed.safetensors".to_owned()],
        head_shard_files: vec!["head.safetensors".to_owned()],
        mtp_shard_files: Vec::new(),
        ple_shard_files: Vec::new(),
        layers,
    };
    let mut head = PhoneNodeSpec::new("phone-head", "http://127.0.0.1:8080", 10 * BYTES_PER_GIB);
    head.prior_load_deaths = 1;
    let mut worker =
        PhoneNodeSpec::new("phone-worker", "http://127.0.0.1:8081", 16 * BYTES_PER_GIB);
    worker.is_head_candidate = false;
    let opts = ClusterPlanOptions {
        context_len: 4_096,
        runtime_overhead_bytes_per_node: 256 * BYTES_PER_MIB_U64,
        ..ClusterPlanOptions::default()
    };
    let plan = solve_multi_phone_cluster_plan(&profile, &[head, worker], &opts)?;
    assert_eq!(plan.head_node_name, "phone-head");
    Ok(())
}

#[test]
fn mixed_ssbo_six_phone_gigachat4_places_wider_shards_on_sdk37_and_classifies_norm_gate_as_head()
-> Result<(), Box<dyn std::error::Error>> {
    use super::checkpoint_scan::{TensorOwner, classify_tensor_name};

    assert_eq!(
        classify_tensor_name("model.norm.gate_down_projection.weight", 32, None),
        TensorOwner::Head
    );
    assert_eq!(
        classify_tensor_name("model.norm.gate_up_projection.scales", 32, None),
        TensorOwner::Head
    );
    assert_eq!(
        classify_tensor_name("language_model.norm.gate_up_projection.weight", 32, None),
        TensorOwner::Head
    );

    let layers = (0..32)
        .map(|layer_index| LayerCostProfile {
            layer_index,
            attention_kind: LayerStateKind::Mla { latent_dim: 576 },
            is_moe: true,
            total_experts: 64,
            active_experts: 6,
            resident_weight_bytes: 580 * BYTES_PER_MIB_U64,
            active_weight_bytes_per_token: 110 * BYTES_PER_MIB_U64,
            shard_files: vec![format!("layer-{layer_index}.safetensors")],
        })
        .collect();
    let profile = ClusterModelProfile {
        model_name: "gigachat4-37b-a4b".to_owned(),
        architecture: "gigachat4".to_owned(),
        bits_per_weight: BITS_PER_WEIGHT_Q4_K,
        hidden_size: 2048,
        hc_count: 1,
        vocab_size: 131_072,
        max_position_embeddings: 131_072,
        tie_word_embeddings: false,
        embed_weight_bytes: 268 * BYTES_PER_MIB_U64,
        head_weight_bytes: 100 * BYTES_PER_MIB_U64,
        mtp_layers: 0,
        mtp_bytes: 0,
        ple_layers: Vec::new(),
        ple_table_bytes: 0,
        embed_shard_files: vec!["embed.safetensors".to_owned()],
        head_shard_files: vec!["head.safetensors".to_owned()],
        mtp_shard_files: Vec::new(),
        ple_shard_files: Vec::new(),
        layers,
    };

    // Intentionally place SDK 33 (256 MiB SSBO) nodes BEFORE SDK 37 (2 GiB SSBO) nodes in input.
    let sdk33_ssbo = 256 * BYTES_PER_MIB_U64;
    let sdk37_ssbo = 2 * BYTES_PER_GIB;
    let mut nodes = Vec::with_capacity(6);
    for idx in 0..3 {
        let mut n = PhoneNodeSpec::new(
            format!("sdk33-{idx}"),
            format!("http://127.0.0.1:{}", 8100 + idx),
            9 * BYTES_PER_GIB,
        );
        n.max_storage_binding_bytes = Some(sdk33_ssbo);
        nodes.push(n);
    }
    for idx in 0..3 {
        let mut n = PhoneNodeSpec::new(
            format!("sdk37-{idx}"),
            format!("http://127.0.0.1:{}", 8200 + idx),
            9 * BYTES_PER_GIB,
        );
        n.max_storage_binding_bytes = Some(sdk37_ssbo);
        nodes.push(n);
    }

    let opts = ClusterPlanOptions {
        context_len: 8_192,
        runtime_overhead_bytes_per_node: 256 * BYTES_PER_MIB_U64,
        assign_spare_nodes_as_standbys: false,
        ..ClusterPlanOptions::default()
    };
    let plan = solve_multi_phone_cluster_plan(&profile, &nodes, &opts)?;
    assert!(
        plan.head_node_name.starts_with("sdk37-"),
        "hybrid head should prefer wider-SSBO SDK 37 phone, got {}",
        plan.head_node_name
    );
    let mut staged: Vec<(usize, String, usize)> = plan
        .assignments
        .iter()
        .filter_map(|a| a.layers.map(|r| (r.start, a.name.clone(), r.end - r.start)))
        .collect();
    staged.sort_by_key(|(start, _, _)| *start);
    assert_eq!(staged.len(), 6);
    assert_eq!(staged[0].2, 5);
    assert_eq!(
        staged.iter().filter(|(_, _, c)| *c == 6).count(),
        2,
        "expected exactly two 6-layer shards across 6 phones, got {staged:?}"
    );
    for (_, name, layer_count) in &staged {
        if *layer_count == 6 {
            assert!(
                name.starts_with("sdk37-"),
                "6-layer shard landed on narrow-SSBO node {name}: {staged:?}"
            );
        }
    }

    // With sort_nodes_by_ram=true, SDK 37 workers sort first and yield exact [5, 6, 6, 5, 5, 5].
    let sorted_plan = solve_multi_phone_cluster_plan(
        &profile,
        &nodes,
        &ClusterPlanOptions {
            sort_nodes_by_ram: true,
            ..opts
        },
    )?;
    let mut sorted_staged: Vec<(usize, String, usize)> = sorted_plan
        .assignments
        .iter()
        .filter_map(|a| a.layers.map(|r| (r.start, a.name.clone(), r.end - r.start)))
        .collect();
    sorted_staged.sort_by_key(|(start, _, _)| *start);
    assert_eq!(
        sorted_staged.iter().map(|(_, _, c)| *c).collect::<Vec<_>>(),
        vec![5, 6, 6, 5, 5, 5]
    );

    // Heavy lm_head active read (332 MiB ~= 3 layers) shifts head from 5 -> 2 layers (2+6+6+6+6+6).
    let mut heavy_head = profile;
    heavy_head.head_weight_bytes = 332 * BYTES_PER_MIB_U64;
    let heavy_plan = solve_multi_phone_cluster_plan(&heavy_head, &nodes, &opts)?;
    let head_layers = heavy_plan
        .assignments
        .iter()
        .find_map(|a| a.layers.filter(|r| r.start == 0).map(|r| r.end - r.start));
    assert_eq!(head_layers, Some(2));
    Ok(())
}
