// verification-level: V5
//! End-to-end verification of the architecture-exact 1..=64 phone cluster planner
//! (`flm_runtime::cluster_planner`) across **DeepSeek-V3/R1 671B-A37B**, **Qwen3-Next 80B-A3B
//! (Qwen Flash)**, **Qwen3.5 397B-A17B**, heterogeneous RAM/bandwidth phone fleets, hot-standby
//! failover replica allocation, `CoordinatorOnly` thin-head placement, actionable OOM diagnostics,
//! and header-only sharded `config.json` + `model.safetensors.index.json` directory profiling.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use flm_common::{DType, QuantScheme};
use flm_config::{
    FlmConfig,
    placement::{ClusterRoutingMode, PipelineTopology, WireActivationDType},
};
use flm_runtime::cluster_planner::{
    BITS_PER_WEIGHT_Q3_K, BITS_PER_WEIGHT_Q4_K, BYTES_PER_GIB, BYTES_PER_MIB_U64, ClusterPlanError,
    ClusterPlanOptions, HeadRoleMode, LayerStateKind, MAX_CLUSTER_PLAN_NODES, ModelShardingProfile,
    MultiPhoneClusterPlan, PRESET_QWEN3_NEXT_80B_A3B, PlannedNodeRole, parse_phone_fleet_spec,
    solve_multi_phone_cluster_plan,
};
use flm_safetensors::{DeclaredTensor, FILE_SAFETENSORS_INDEX, ShardedSafeTensorsWriter};
use flm_testkit::tiny::TinyDeepSeekSpec;
use serde_json::json;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

const CTX_32K: usize = 32_768;
const CTX_128K: usize = 131_072;
const CTX_1K: usize = 1024;
const DEEPSEEK_NUM_LAYERS: usize = 61;
const DEEPSEEK_DENSE_PREFIX: usize = 3;
const QWEN_FLASH_NUM_LAYERS: usize = 48;
const QWEN35_NUM_LAYERS: usize = 60;

/// Asserts universal placement invariants on every solved [`MultiPhoneClusterPlan`]:
/// 1. Primary stages tile `0..plan.num_layers` strictly contiguously with zero gaps or overlaps.
/// 2. Every phone obeys `total_used_bytes <= usable_ram_bytes` (`headroom_bytes` non-negative).
/// 3. Every `StandbyReplica` mirrors an existing `PrimaryWorker`'s exact `LayerRangeSpec`.
/// 4. `to_head_placement_config()` and `to_head_placement_toml()` validate and round-trip cleanly.
/// 5. Every worker's `to_worker_placement_config()` contains strictly `O(1)` next-stage peer(s).
fn assert_valid_cluster_plan_invariants(plan: &MultiPhoneClusterPlan) -> TestResult {
    let mut cursor = 0usize;
    let mut primary_by_name = BTreeMap::new();
    for node in &plan.assignments {
        assert_eq!(
            node.total_used_bytes,
            node.resident_weight_bytes
                .saturating_add(node.state_bytes)
                .saturating_add(node.overhead_bytes),
            "node {} accounting mismatch",
            node.name
        );
        assert!(
            node.total_used_bytes <= node.usable_ram_bytes,
            "node {} OOM: used {} > usable {}",
            node.name,
            node.total_used_bytes,
            node.usable_ram_bytes
        );
        if matches!(
            node.role,
            PlannedNodeRole::HeadAndPrimary { .. } | PlannedNodeRole::PrimaryWorker { .. }
        ) {
            let range = node.layers.ok_or("primary stage must have layer range")?;
            assert_eq!(
                range.start, cursor,
                "stage {} breaks contiguity at {cursor}",
                node.name
            );
            assert!(range.end > range.start, "stage {} empty range", node.name);
            cursor = range.end;
            if matches!(node.role, PlannedNodeRole::PrimaryWorker { .. }) {
                primary_by_name.insert(node.name.clone(), range);
            }
        }
    }
    assert_eq!(
        cursor, plan.num_layers,
        "primary stages must cover all 0..{} layers",
        plan.num_layers
    );

    let standby_count = plan
        .assignments
        .iter()
        .filter(|n| matches!(n.role, PlannedNodeRole::StandbyReplica { .. }))
        .count();
    assert_eq!(standby_count, plan.perf.standby_replica_count);

    for node in &plan.assignments {
        if let PlannedNodeRole::StandbyReplica { ref primary_name } = node.role {
            let expected_range = primary_by_name
                .get(primary_name)
                .copied()
                .ok_or("standby references unknown primary")?;
            assert_eq!(node.layers, Some(expected_range));
        }
    }

    // Head config & TOML round-trip
    let head_cfg = plan.to_head_placement_config()?;
    head_cfg.validate()?;
    let toml_text = plan.to_head_placement_toml()?;
    let reparsed = FlmConfig::from_toml(&toml_text)?;
    reparsed.placement.validate()?;
    assert_eq!(reparsed.placement, head_cfg);

    let groups = head_cfg.effective_layer_range_replica_groups();
    assert_eq!(groups.len(), primary_by_name.len());
    let total_grouped_standbys: usize = groups.iter().map(|g| g.standbys.len()).sum();
    assert_eq!(total_grouped_standbys, standby_count);

    // Every worker phone only carries its immediate next-stage ring neighbor (+ standbys of that 1 stage)
    for primary_name in primary_by_name.keys() {
        let worker_cfg = plan.to_worker_placement_config(primary_name)?;
        worker_cfg.validate()?;
        let next_groups = worker_cfg.effective_layer_range_replica_groups();
        assert!(
            next_groups.len() <= 1,
            "worker {primary_name} must have O(1) (at most 1) downstream stage group, got {}",
            next_groups.len()
        );
    }

    // Full plan JSON serde round-trip (ready for CLI `--json` and FFI/UI)
    let encoded_json = serde_json::to_string(plan)?;
    let decoded_plan: MultiPhoneClusterPlan = serde_json::from_str(&encoded_json)?;
    assert_eq!(decoded_plan.model_name, plan.model_name);
    assert_eq!(decoded_plan.assignments.len(), plan.assignments.len());
    Ok(())
}

#[test]
fn test_deepseek_v3_671b_twenty_phone_q4k_and_q3k_plans() -> TestResult {
    // 1. DeepSeek-V3 671B at Q4_K (4.5 bpw) across 20 x 24 GiB flagship phones
    let profile_q4 = ModelShardingProfile::deepseek_v3_671b(BITS_PER_WEIGHT_Q4_K);
    assert_eq!(profile_q4.num_layers(), DEEPSEEK_NUM_LAYERS);
    for (l, layer) in profile_q4
        .layers
        .iter()
        .enumerate()
        .take(DEEPSEEK_DENSE_PREFIX)
    {
        assert!(!layer.is_moe, "layer {l} must be dense");
        assert_eq!(
            layer.resident_weight_bytes,
            layer.active_weight_bytes_per_token
        );
    }
    for (l, layer) in profile_q4
        .layers
        .iter()
        .enumerate()
        .take(DEEPSEEK_NUM_LAYERS)
        .skip(DEEPSEEK_DENSE_PREFIX)
    {
        assert!(layer.is_moe, "layer {l} must be MoE");
        assert_eq!(layer.total_experts, 256);
        assert_eq!(layer.active_experts, 8);
        // Active weight bytes must be ~5.1% of resident weight bytes (8/256 routed + shared + MLA)
        assert!(
            layer.active_weight_bytes_per_token * 15 < layer.resident_weight_bytes,
            "MoE layer active bytes must reflect sparse top-8 activation"
        );
        // MLA KV cache at 32K ctx in bf16 = (512 + 64) * 2 * 32768 = exactly 36 MiB/layer!
        let mla_kv = layer.state_bytes_for_context(CTX_32K, 2, 1);
        assert_eq!(mla_kv, 36 * BYTES_PER_MIB_U64);
    }

    let fleet_24g = parse_phone_fleet_spec("20x24G")?;
    assert_eq!(fleet_24g.len(), 20);
    let opts = ClusterPlanOptions {
        context_len: CTX_32K,
        prompt_tokens_estimate: 4096,
        ..ClusterPlanOptions::default()
    };
    let plan_q4 = solve_multi_phone_cluster_plan(&profile_q4, &fleet_24g, &opts)?;
    assert_valid_cluster_plan_invariants(&plan_q4)?;
    assert_eq!(plan_q4.perf.active_pipeline_stages, 20);
    assert_eq!(plan_q4.perf.remote_stage_count, 19);
    assert_eq!(
        plan_q4.perf.resolved_activation_dtype,
        WireActivationDType::Q8_0,
        "20-phone ring must auto-select q8_0 activation framing"
    );
    // Q8_0 wire bytes for hidden=7168: (7168 / 32) * 34 = 224 * 34 = 7,616 bytes/hop!
    assert_eq!(plan_q4.perf.decode_wire_bytes_per_hop, 7_616);

    // Phone 0 holds embed + lm_head + all 3 dense layers + layer 3 (MoE) so remaining 57 MoE
    // layers split cleanly 3-per-phone across phones 1..19 without a single phone OOMing!
    let head = &plan_q4.assignments[0];
    let head_layers = head.layers.ok_or("head must hold opening layers")?;
    assert_eq!(head_layers.start, 0);
    assert!(
        head_layers.end > DEEPSEEK_DENSE_PREFIX,
        "head must absorb dense prefix 0..3 plus at least 1 MoE layer, got {head_layers}"
    );
    // MLA KV stays tiny (< 200 MiB) on every single phone at 32K context!
    for node in &plan_q4.assignments {
        assert!(
            node.state_bytes < 200 * BYTES_PER_MIB_U64,
            "MLA KV state on {} should stay < 200 MiB at 32K ctx, got {} B",
            node.name,
            node.state_bytes
        );
    }
    assert!(plan_q4.perf.estimated_decode_tok_per_s > 1.5);
    assert!(
        plan_q4.perf.estimated_speculative_tok_per_s
            > plan_q4.perf.estimated_decode_tok_per_s * 1.5
    );
    assert!(
        plan_q4.perf.prefill_pipeline_speedup_x > 5.0,
        "20-phone wavefront prefill must achieve >5x TTFT speedup, got {:.2}x",
        plan_q4.perf.prefill_pipeline_speedup_x
    );

    // 2. DeepSeek-V3 671B at Q3_K (3.4375 bpw) across 20 x 16 GiB phones @ 68 GB/s
    let profile_q3 = ModelShardingProfile::deepseek_v3_671b(BITS_PER_WEIGHT_Q3_K);
    let fleet_16g = parse_phone_fleet_spec("20x16G@68gbps")?;
    let plan_q3 = solve_multi_phone_cluster_plan(&profile_q3, &fleet_16g, &opts)?;
    assert_valid_cluster_plan_invariants(&plan_q3)?;
    assert_eq!(plan_q3.perf.active_pipeline_stages, 20);
    assert!(
        plan_q3.perf.estimated_decode_tok_per_s > plan_q4.perf.estimated_decode_tok_per_s,
        "Q3_K @ 68 GB/s must decode faster than Q4_K @ 55 GB/s"
    );
    Ok(())
}

#[test]
fn test_deepseek_v3_heterogeneous_22_phones_and_64_phone_ring_with_standbys() -> TestResult {
    // 1. Heterogeneous 22-phone fleet: 6x24G + 10x16G + 6x12G on DeepSeek-V3 671B (Q3_K)
    //    - Fewest-hops packs all 61 layers onto the 16 largest phones (6x24G + 10x16G) and leaves
    //      the 6 smaller 12 GiB phones as idle spares (zero wasted ring hops!).
    //    - Spread mode (`minimize_hops: false`) uses 24G + 16G + 12G workers + 12G hot-standbys.
    let profile = ModelShardingProfile::deepseek_v3_671b(BITS_PER_WEIGHT_Q3_K);
    let fleet_hetero = parse_phone_fleet_spec("6x24G,10x16G,6x12G")?;
    assert_eq!(fleet_hetero.len(), 22);
    let fewest_opts = ClusterPlanOptions {
        context_len: CTX_32K,
        assign_spare_nodes_as_standbys: true,
        ..ClusterPlanOptions::default()
    };
    let fewest_plan = solve_multi_phone_cluster_plan(&profile, &fleet_hetero, &fewest_opts)?;
    assert_valid_cluster_plan_invariants(&fewest_plan)?;
    assert!(fewest_plan.perf.active_pipeline_stages < fleet_hetero.len());
    let total_spares = fewest_plan
        .assignments
        .iter()
        .filter(|a| a.role.is_hot_standby_spare() || a.role.is_idle_spare())
        .count();
    assert_eq!(
        fewest_plan.perf.active_pipeline_stages + total_spares,
        fleet_hetero.len()
    );

    let opts = ClusterPlanOptions {
        minimize_hops: false,
        ..fewest_opts
    };
    let plan = solve_multi_phone_cluster_plan(&profile, &fleet_hetero, &opts)?;
    assert_valid_cluster_plan_invariants(&plan)?;

    // Head phone is a 24 GiB phone absorbing dense prefix 0..3 + embed + lm_head
    let head = &plan.assignments[0];
    assert_eq!(head.usable_ram_bytes, 24 * BYTES_PER_GIB);
    let head_range = head.layers.ok_or("hybrid head layers")?;
    assert_eq!(head_range.start, 0);
    assert!(
        head_range.end >= DEEPSEEK_DENSE_PREFIX,
        "head must pack all 3 dense layers, got {head_range}"
    );
    // Phone 1 never OOMs and 24 GiB workers take more layers than 12 GiB workers
    let max_24g_layers = plan
        .assignments
        .iter()
        .filter(|a| {
            matches!(a.role, PlannedNodeRole::PrimaryWorker { .. })
                && a.usable_ram_bytes == 24 * BYTES_PER_GIB
        })
        .filter_map(|a| a.layers.map(|r| r.len()))
        .max()
        .unwrap_or(0);
    let max_12g_layers = plan
        .assignments
        .iter()
        .filter(|a| {
            matches!(a.role, PlannedNodeRole::PrimaryWorker { .. })
                && a.usable_ram_bytes == 12 * BYTES_PER_GIB
        })
        .filter_map(|a| a.layers.map(|r| r.len()))
        .max()
        .unwrap_or(0);
    assert!(
        max_24g_layers > max_12g_layers,
        "24 GiB workers ({max_24g_layers} layers) must host more MoE layers than 12 GiB workers ({max_12g_layers} layers)"
    );
    // Surplus phones become valid hot-standby failover replicas in `to_head_placement_config()`!
    assert!(
        plan.perf.standby_replica_count >= 1,
        "surplus phones in 22-phone heterogeneous fleet must be assigned as hot-standby failover replicas"
    );
    let head_cfg = plan.to_head_placement_config()?;
    assert_eq!(
        head_cfg.routing_mode,
        ClusterRoutingMode::LayerRangePipeline
    );
    assert!(
        head_cfg
            .effective_layer_range_replica_groups()
            .iter()
            .any(|g| !g.standbys.is_empty()),
        "head PlacementConfig must expose grouped standby failover replicas"
    );

    // 2. Maximum 64-phone cluster (> 61 layers!):
    //    - Default fewest-hops mode packs active stages into K=20 phones and promotes 44 hot-standby spares!
    //    - Explicit `minimize_hops: false` (`--use-all-nodes`) assigns 61 single-layer primaries + 3 standbys!
    let fleet_64 = parse_phone_fleet_spec("64x16G")?;
    assert_eq!(fleet_64.len(), MAX_CLUSTER_PLAN_NODES);
    let plan_64_min_hops = solve_multi_phone_cluster_plan(&profile, &fleet_64, &fewest_opts)?;
    assert_valid_cluster_plan_invariants(&plan_64_min_hops)?;
    assert!(
        plan_64_min_hops.perf.active_pipeline_stages <= 31,
        "fewest-hops with 85% comfort headroom slashes 61-stage ring in half, got {}",
        plan_64_min_hops.perf.active_pipeline_stages
    );
    assert_eq!(
        plan_64_min_hops.perf.active_pipeline_stages + plan_64_min_hops.perf.standby_replica_count,
        MAX_CLUSTER_PLAN_NODES
    );

    let plan_64 = solve_multi_phone_cluster_plan(&profile, &fleet_64, &opts)?;
    assert_valid_cluster_plan_invariants(&plan_64)?;
    assert_eq!(plan_64.perf.active_pipeline_stages, DEEPSEEK_NUM_LAYERS);
    assert_eq!(plan_64.perf.standby_replica_count, 3);
    Ok(())
}

#[test]
fn test_deepseek_v3_insufficient_ram_diagnostic_is_actionable() -> TestResult {
    let profile_q4 = ModelShardingProfile::deepseek_v3_671b(BITS_PER_WEIGHT_Q4_K);
    let opts = ClusterPlanOptions::default();

    // 1. 20 x 8 GiB (160 GiB) vs ~352 GiB Q4_K model: clear GiB gap + 12G/16G phone counts
    let fleet_8g = parse_phone_fleet_spec("20x8G")?;
    let err_8g = solve_multi_phone_cluster_plan(&profile_q4, &fleet_8g, &opts)
        .expect_err("20x8G cannot fit DeepSeek-V3 671B Q4_K");
    match err_8g {
        ClusterPlanError::InsufficientClusterMemory {
            required_bytes,
            available_bytes,
            min_phones_12gb,
            min_phones_16gb,
            ref message,
            ..
        } => {
            assert!(required_bytes > 340 * BYTES_PER_GIB);
            assert_eq!(available_bytes, 160 * BYTES_PER_GIB);
            assert!(
                min_phones_16gb >= 29,
                "got min_phones_16gb={min_phones_16gb}"
            );
            assert!(min_phones_12gb >= min_phones_16gb);
            assert!(message.contains("GiB"), "diagnostic: {message}");
            assert!(message.contains("16 GiB phones"), "diagnostic: {message}");
        }
        other => panic!("expected InsufficientClusterMemory, got {other:?}"),
    }

    // 2. 20 x 16 GiB at Q4_K: specifically recommends re-quantizing to Q3_K!
    let fleet_16g = parse_phone_fleet_spec("20x16G")?;
    let err_16g = solve_multi_phone_cluster_plan(&profile_q4, &fleet_16g, &opts)
        .expect_err("20x16G cannot fit Q4_K but fits Q3_K");
    match err_16g {
        ClusterPlanError::InsufficientClusterMemory {
            recommended_quant,
            message,
            ..
        } => {
            let rec = recommended_quant.expect("must recommend Q3_K");
            assert!(
                rec.contains("Q3_K"),
                "expected Q3_K recommendation, got {rec}"
            );
            assert!(
                message.contains("Q3_K"),
                "message must cite Q3_K: {message}"
            );
        }
        other => panic!("expected InsufficientClusterMemory, got {other:?}"),
    }
    Ok(())
}

#[test]
fn test_qwen3_next_80b_a3b_qwen_flash_128k_context_across_8_and_20_phones() -> TestResult {
    let profile = ModelShardingProfile::from_preset("qwen-flash", BITS_PER_WEIGHT_Q4_K)?;
    assert_eq!(profile.model_name, PRESET_QWEN3_NEXT_80B_A3B);
    assert_eq!(profile.num_layers(), QWEN_FLASH_NUM_LAYERS);

    let mut gdn_count = 0usize;
    let mut gqa_count = 0usize;
    for layer in &profile.layers {
        assert!(layer.is_moe);
        assert_eq!(layer.total_experts, 512);
        assert_eq!(layer.active_experts, 10);
        let s_1k = layer.state_bytes_for_context(CTX_1K, 2, 1);
        let s_32k = layer.state_bytes_for_context(CTX_32K, 2, 1);
        let s_128k = layer.state_bytes_for_context(CTX_128K, 2, 1);
        match layer.attention_kind {
            LayerStateKind::LinearRecurrent { fixed_state_bytes } => {
                gdn_count += 1;
                assert!(fixed_state_bytes > 0);
                assert_eq!(s_1k, fixed_state_bytes, "GDN state must be O(1)");
                assert_eq!(s_32k, fixed_state_bytes, "GDN state must be O(1) at 32K");
                assert_eq!(s_128k, fixed_state_bytes, "GDN state must be O(1) at 128K");
            }
            LayerStateKind::KvAttention { .. } => {
                gqa_count += 1;
                assert_eq!(
                    s_128k,
                    s_1k * 128,
                    "Full-Attn KV must scale linearly with 128K ctx"
                );
                assert_eq!(s_128k, 256 * BYTES_PER_MIB_U64);
            }
            other @ LayerStateKind::Mla { .. } => {
                panic!("unexpected layer state kind in Qwen3-Next: {other:?}")
            }
        }
    }
    assert_eq!(gdn_count, 36, "3:1 hybrid schedule must have 36 GDN layers");
    assert_eq!(
        gqa_count, 12,
        "3:1 hybrid schedule must have 12 Full-Attn layers"
    );

    // 1. Solve across 8 x 12 GiB phones at full 128K context
    let opts_128k = ClusterPlanOptions {
        context_len: CTX_128K,
        prompt_tokens_estimate: 8192,
        ..ClusterPlanOptions::default()
    };
    let fleet_8x12 = parse_phone_fleet_spec("8x12G")?;
    let plan_8_fewest = solve_multi_phone_cluster_plan(&profile, &fleet_8x12, &opts_128k)?;
    assert_valid_cluster_plan_invariants(&plan_8_fewest)?;
    assert!(plan_8_fewest.perf.active_pipeline_stages < 8);
    assert_eq!(
        plan_8_fewest.perf.active_pipeline_stages + plan_8_fewest.perf.standby_replica_count,
        8,
        "surplus phones in 8x12G must be auto-promoted to hot-standby spares"
    );
    let plan_8 = solve_multi_phone_cluster_plan(
        &profile,
        &fleet_8x12,
        &ClusterPlanOptions {
            minimize_hops: false,
            ..opts_128k
        },
    )?;
    assert_valid_cluster_plan_invariants(&plan_8)?;
    assert_eq!(plan_8.perf.active_pipeline_stages, 8);
    // 7 remote hops (< 9) auto-selects bf16 wire format
    assert_eq!(
        plan_8.perf.resolved_activation_dtype,
        WireActivationDType::Bf16
    );
    // Fewest-hops decode beats all-node spread due to fewer sequential hop RTTs!
    assert!(plan_8_fewest.perf.estimated_decode_tok_per_s > plan_8.perf.estimated_decode_tok_per_s);
    // Only ~3B active params -> brisk multi-phone decode rate (> 12 tok/s, > 25 tok/s speculative)!
    assert!(
        plan_8.perf.estimated_decode_tok_per_s > 12.0,
        "Qwen Flash 80B-A3B decode rate: {}",
        plan_8.perf.estimated_decode_tok_per_s
    );
    assert!(plan_8.perf.estimated_speculative_tok_per_s > 25.0);

    // 2. Solve across 20 x 8 GiB phones at full 128K context (fewest-hops, spread+HA, and full 20-way)
    let fleet_20x8 = parse_phone_fleet_spec("20x8G")?;
    let plan_20_fewest = solve_multi_phone_cluster_plan(&profile, &fleet_20x8, &opts_128k)?;
    assert_valid_cluster_plan_invariants(&plan_20_fewest)?;
    assert!(plan_20_fewest.perf.active_pipeline_stages <= 10);
    assert!(plan_20_fewest.perf.standby_replica_count >= 10);

    let plan_20_ha = solve_multi_phone_cluster_plan(
        &profile,
        &fleet_20x8,
        &ClusterPlanOptions {
            minimize_hops: false,
            ..opts_128k
        },
    )?;
    assert_valid_cluster_plan_invariants(&plan_20_ha)?;
    assert_eq!(
        plan_20_ha.perf.resolved_activation_dtype,
        WireActivationDType::Q8_0
    );
    assert!(
        plan_20_ha.perf.standby_replica_count >= 1,
        "20x8G on 48-layer Qwen Flash gives 16x3-layer primaries + 4 standby replicas"
    );

    let opts_all_primary = ClusterPlanOptions {
        assign_spare_nodes_as_standbys: false,
        ..opts_128k
    };
    let plan_20_full = solve_multi_phone_cluster_plan(&profile, &fleet_20x8, &opts_all_primary)?;
    assert_valid_cluster_plan_invariants(&plan_20_full)?;
    assert_eq!(plan_20_full.perf.active_pipeline_stages, 20);
    assert_eq!(plan_20_full.perf.standby_replica_count, 0);
    Ok(())
}

/// `from_model_dir` on sharded `config.json` + `model.safetensors.index.json` (zero weights
/// downloaded): every worker must pull strictly disjoint shard files.
fn assert_from_model_dir_index_only_shard_assignment() -> TestResult {
    let tmp_index_only = tempfile::tempdir()?;
    let cfg_json = json!({
        "architectures": ["Qwen3_5_MoeForCausalLM"],
        "model_type": "qwen3_5_moe",
        "hidden_size": 2048,
        "num_hidden_layers": 12,
        "vocab_size": 32768,
        "max_position_embeddings": 131_072,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "num_experts": 64,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "full_attention_interval": 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 8,
        "linear_num_value_heads": 16,
        "linear_value_head_dim": 128,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": false
    });
    std::fs::write(
        tmp_index_only.path().join("config.json"),
        serde_json::to_vec_pretty(&cfg_json)?,
    )?;

    let mut weight_map = BTreeMap::new();
    weight_map.insert(
        "model.embed_tokens.weight".to_owned(),
        "model-00001-of-00006.safetensors".to_owned(),
    );
    for l in 0..12usize {
        let shard_idx = l.div_euclid(3) + 2; // layers 0..3 -> 2, 3..6 -> 3, 6..9 -> 4, 9..12 -> 5
        let shard_name = format!("model-{shard_idx:05}-of-00006.safetensors");
        weight_map.insert(
            format!("model.layers.{l}.input_layernorm.weight"),
            shard_name.clone(),
        );
        weight_map.insert(
            format!("model.layers.{l}.mlp.experts.gate_proj.weight"),
            shard_name,
        );
    }
    weight_map.insert(
        "model.norm.weight".to_owned(),
        "model-00006-of-00006.safetensors".to_owned(),
    );
    weight_map.insert(
        "lm_head.weight".to_owned(),
        "model-00006-of-00006.safetensors".to_owned(),
    );
    std::fs::write(
        tmp_index_only.path().join(FILE_SAFETENSORS_INDEX),
        serde_json::to_vec_pretty(&json!({ "weight_map": weight_map }))?,
    )?;

    let dir_profile = ModelShardingProfile::from_model_dir(
        tmp_index_only.path(),
        None,
        Some(BITS_PER_WEIGHT_Q4_K),
    )?;
    assert_eq!(dir_profile.num_layers(), 12);
    assert_eq!(
        dir_profile.embed_shard_files,
        vec!["model-00001-of-00006.safetensors".to_owned()]
    );
    assert_eq!(
        dir_profile.head_shard_files,
        vec!["model-00006-of-00006.safetensors".to_owned()]
    );

    let shard_fleet = parse_phone_fleet_spec("5x8G")?;
    let shard_plan = solve_multi_phone_cluster_plan(
        &dir_profile,
        &shard_fleet,
        &ClusterPlanOptions {
            context_len: 8192,
            head_mode: HeadRoleMode::CoordinatorOnly,
            assign_spare_nodes_as_standbys: false,
            ..ClusterPlanOptions::default()
        },
    )?;
    assert_valid_cluster_plan_invariants(&shard_plan)?;
    assert_eq!(
        shard_plan.assignments[0].shard_files,
        vec![
            "model-00001-of-00006.safetensors".to_owned(),
            "model-00006-of-00006.safetensors".to_owned(),
        ]
    );
    let mut seen_worker_shards = BTreeSet::new();
    for worker in shard_plan.assignments.iter().skip(1) {
        assert_eq!(
            worker.shard_files.len(),
            1,
            "each 3-layer worker needs strictly 1 disjoint shard file, got {:?}",
            worker.shard_files
        );
        assert!(
            !worker
                .shard_files
                .contains(&"model-00001-of-00006.safetensors".to_owned())
                && !worker
                    .shard_files
                    .contains(&"model-00006-of-00006.safetensors".to_owned()),
            "worker must never pull embed/lm_head shards"
        );
        assert!(
            seen_worker_shards.insert(worker.shard_files[0].clone()),
            "worker shard assignments must be completely disjoint"
        );
    }
    Ok(())
}

/// `from_model_dir` reading exact on-disk multi-shard `.safetensors` headers (without override).
fn assert_from_model_dir_exact_multi_shard_headers() -> TestResult {
    let tmp_real_shards = tempfile::tempdir()?;
    let tiny_ds = TinyDeepSeekSpec {
        num_layers: 4,
        num_experts: 4,
        hidden_size: 64,
        intermediate_size: 64,
        vocab_size: 128,
        quant: QuantScheme::Plain { dtype: DType::BF16 },
    };
    std::fs::write(
        tmp_real_shards.path().join("config.json"),
        tiny_ds.config_json_string(),
    )?;
    let synth_tensors = tiny_ds.build_tensors();
    let mut decls = Vec::with_capacity(synth_tensors.len());
    for t in &synth_tensors {
        let shape = match t.shape.as_slice() {
            &[d0] => flm_common::Shape::from([d0]),
            &[d0, d1] => flm_common::Shape::from([d0, d1]),
            &[d0, d1, d2] => flm_common::Shape::from([d0, d1, d2]),
            &[d0, d1, d2, d3] => flm_common::Shape::from([d0, d1, d2, d3]),
            other => return Err(format!("unexpected test tensor rank: {other:?}").into()),
        };
        decls.push(DeclaredTensor::new(&t.name, t.dtype, shape)?);
    }
    let mut writer = ShardedSafeTensorsWriter::create(
        tmp_real_shards.path(),
        64 * 1024,
        decls,
        BTreeMap::new(),
    )?;
    let mut expected_total_bytes = 0_u64;
    for t in &synth_tensors {
        let numel: usize = t.shape.iter().product();
        let bytes = vec![0_u8; numel * t.dtype.size_bytes()];
        expected_total_bytes += bytes.len() as u64;
        writer.write_tensor(&t.name, &bytes)?;
    }
    let _receipt = writer.finish()?;
    let mut all_shards = BTreeSet::new();
    let exact_profile = ModelShardingProfile::from_model_dir(tmp_real_shards.path(), None, None)?;
    for layer in &exact_profile.layers {
        all_shards.extend(layer.shard_files.iter().cloned());
    }
    all_shards.extend(exact_profile.embed_shard_files.iter().cloned());
    all_shards.extend(exact_profile.head_shard_files.iter().cloned());
    assert!(
        all_shards.len() >= 2,
        "checkpoint must span multiple real shards, got {all_shards:?}"
    );
    assert_eq!(exact_profile.num_layers(), 4);
    assert_eq!(
        exact_profile.total_resident_weight_bytes(),
        expected_total_bytes,
        "header-only safetensors scan must match exact on-disk tensor bytes to the last byte"
    );
    Ok(())
}

#[test]
fn test_qwen3_5_397b_a17b_hybrid_and_coordinator_only_plus_from_model_dir() -> TestResult {
    let profile = ModelShardingProfile::qwen3_5_397b_a17b(BITS_PER_WEIGHT_Q4_K);
    assert_eq!(profile.num_layers(), QWEN35_NUM_LAYERS);

    // 1. Hybrid mode: 20 x 16 GiB phones (fewest-hops K=16 + 4 standbys; spread mode = 20 stages)
    let fleet_20 = parse_phone_fleet_spec("20x16G")?;
    let hybrid_fewest = solve_multi_phone_cluster_plan(
        &profile,
        &fleet_20,
        &ClusterPlanOptions {
            context_len: CTX_32K,
            head_mode: HeadRoleMode::Hybrid,
            topology: PipelineTopology::Ring,
            prompt_tokens_estimate: 8192,
            ..ClusterPlanOptions::default()
        },
    )?;
    assert_valid_cluster_plan_invariants(&hybrid_fewest)?;
    assert!(hybrid_fewest.perf.active_pipeline_stages < 20);
    assert!(hybrid_fewest.perf.standby_replica_count >= 1);

    let hybrid_opts = ClusterPlanOptions {
        context_len: CTX_32K,
        head_mode: HeadRoleMode::Hybrid,
        topology: PipelineTopology::Ring,
        prompt_tokens_estimate: 8192,
        minimize_hops: false,
        ..ClusterPlanOptions::default()
    };
    let hybrid_plan = solve_multi_phone_cluster_plan(&profile, &fleet_20, &hybrid_opts)?;
    assert_valid_cluster_plan_invariants(&hybrid_plan)?;
    assert_eq!(hybrid_plan.perf.active_pipeline_stages, 20);
    assert_eq!(hybrid_plan.perf.remote_stage_count, 19);
    assert_eq!(
        hybrid_plan.perf.resolved_activation_dtype,
        WireActivationDType::Q8_0
    );
    assert!(hybrid_plan.perf.prefill_pipeline_speedup_x > 8.0);

    // 2. CoordinatorOnly mode: 1 x 8 GiB thin head + 20 x 16 GiB workers = 21 nodes
    let fleet_21 = parse_phone_fleet_spec("1x8G,20x16G")?;
    assert_eq!(fleet_21.len(), 21);
    let coord_opts = ClusterPlanOptions {
        context_len: CTX_32K,
        head_mode: HeadRoleMode::CoordinatorOnly,
        topology: PipelineTopology::Ring,
        minimize_hops: false,
        ..ClusterPlanOptions::default()
    };
    let coord_plan = solve_multi_phone_cluster_plan(&profile, &fleet_21, &coord_opts)?;
    assert_valid_cluster_plan_invariants(&coord_plan)?;
    assert_eq!(coord_plan.head_node_name, "phone-00");
    assert_eq!(
        coord_plan.assignments[0].role,
        PlannedNodeRole::HeadCoordinator
    );
    assert_eq!(coord_plan.assignments[0].layers, None);
    assert_eq!(coord_plan.perf.active_pipeline_stages, 20);
    assert_eq!(coord_plan.perf.remote_stage_count, 20);
    let coord_head_cfg = coord_plan.to_head_placement_config()?;
    assert_eq!(coord_head_cfg.peers.len(), 20);
    assert_eq!(
        flm_runtime::layer_range_placement::remote_layer_count(&coord_head_cfg),
        QWEN35_NUM_LAYERS
    );

    // 3. `from_model_dir` on sharded `config.json` + `model.safetensors.index.json` (zero weights downloaded!)
    assert_from_model_dir_index_only_shard_assignment()?;

    // 4. `from_model_dir` reading exact on-disk multi-shard `.safetensors` headers (without override)
    assert_from_model_dir_exact_multi_shard_headers()?;
    Ok(())
}
