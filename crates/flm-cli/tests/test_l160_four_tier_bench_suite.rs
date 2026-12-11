// verification-level: V5
//! Track `L160.B.2` (`B.57`–`B.60`) 4-Tier Benchmark Suite Integration & MPR Provenance Tests.
#![cfg(test)]
#![forbid(unsafe_code)]

use flm_cli::{
    backend::BackendKind,
    cmd::{
        BenchSchedulerArgs, BenchStreamMoeArgs, BenchTiersArgs, BenchVisionArgs,
        run_bench_scheduler, run_bench_stream_moe, run_bench_tiers, run_bench_vision,
    },
};

const TEMP_MPR_PREFIX: &str = "flm_test_l160_mpr_";
const MPR_SUBDIR: &str = "benches/mpr";

fn find_unsanitized_host_provenance(host_machine: &str, os_kernel: &str) -> Option<String> {
    let is_ipv4 = host_machine.split('.').count() == 4
        && host_machine
            .split('.')
            .all(|octet| !octet.is_empty() && octet.chars().all(|c| c.is_ascii_digit()));
    if !is_ipv4 && host_machine.contains('.') {
        return Some(format!("host_machine leaked FQDN: {host_machine}"));
    }
    let kernel_rel = os_kernel
        .split_once(' ')
        .map_or(os_kernel, |(_os, rel)| rel);
    let segments: Vec<&str> = kernel_rel.split('-').collect();
    let interior_count = segments.len().saturating_sub(2);
    for seg in segments.iter().skip(1).take(interior_count) {
        let is_vendor_abi = seg.chars().next().is_some_and(|c| c.is_ascii_digit())
            && seg.chars().any(|c| c.is_ascii_alphabetic());
        if is_vendor_abi {
            return Some(format!("os_kernel leaked vendor ABI segment: {os_kernel}"));
        }
    }
    None
}

#[test]
fn test_l160_b2_four_tier_bench_suite_generates_complete_mpr_artifacts() {
    let temp_root = tempfile::Builder::new()
        .prefix(TEMP_MPR_PREFIX)
        .tempdir()
        .expect("create temporary MPR root");
    let mpr_dir = temp_root.path().join(MPR_SUBDIR);
    std::fs::create_dir_all(&mpr_dir).expect("create isolated benches/mpr");

    // 1. B.57: flm bench tiers --models qwen3.5-0.8b,qwen3.5-4b,edge0-8b,edge0-35b
    let tiers_out = mpr_dir.join("four_tier_perf_matrix_mpr.json");
    let tiers_report = run_bench_tiers(
        &BenchTiersArgs {
            models: "qwen3.5-0.8b,qwen3.5-4b,edge0-8b,edge0-35b".to_owned(),
            out_json: Some(tiers_out.clone()),
            pp: 16,
            tg: 4,
            allow_synthetic: true,
        },
        BackendKind::Vulkan,
        false,
    )
    .expect("run_bench_tiers must succeed");
    assert!(
        tiers_report.mpr.is_complete(),
        "tiers MPR incomplete: {:?}",
        tiers_report.mpr.missing_fields()
    );
    assert_eq!(tiers_report.tiers.len(), 4);
    for row in &tiers_report.tiers {
        assert_eq!(
            row.warm_pipeline_compiles, 0,
            "{} warm compiles != 0",
            row.tier_alias
        );
        assert!(
            row.decode_replay_hit,
            "{} decode replay missed",
            row.tier_alias
        );
        assert_eq!(row.host_blocking_waits_per_step, 1);
        assert!(row.prefill_tok_per_s > 0.0 && row.decode_tok_per_s > 0.0);
        assert!(row.peak_rss_mib > 0.0);
    }
    assert!(
        tiers_out.is_file(),
        "four_tier_perf_matrix_mpr.json must be written"
    );

    // 2. B.58: flm bench vision --models qwen3.5-0.8b,qwen3.5-4b --resolutions 512x512,1024x1024
    let vision_out = mpr_dir.join("qwen35_vision_tiers_mpr.json");
    let vision_report = run_bench_vision(
        &BenchVisionArgs {
            models: "qwen3.5-0.8b,qwen3.5-4b".to_owned(),
            resolutions: "512x512,1024x1024".to_owned(),
            out_json: Some(vision_out.clone()),
            allow_synthetic: true,
        },
        BackendKind::Cpu,
        false,
    )
    .expect("run_bench_vision must succeed");
    assert!(
        vision_report.mpr.is_complete(),
        "vision MPR incomplete: {:?}",
        vision_report.mpr.missing_fields()
    );
    assert_eq!(vision_report.entries.len(), 4);
    for entry in &vision_report.entries {
        assert!(entry.merged_visual_tokens > 0);
        assert!(entry.patchify_ms > 0.0 && entry.vit_forward_ms > 0.0);
        assert!(
            entry.dedup_cache_hit,
            "turn-2 duplicate frame must hit VisionFrameCache"
        );
        assert_eq!(
            entry.dedup_vit_dispatches, 0,
            "turn-2 duplicate frame must execute 0 extra ViT dispatches"
        );
    }
    assert!(
        vision_out.is_file(),
        "qwen35_vision_tiers_mpr.json must be written"
    );

    // 3. B.59: flm bench stream-moe --model edge0-35b --slot-budgets-mb 512,1024,2048,4096
    let stream_out = mpr_dir.join("edge0_35b_class_s_budgets_mpr.json");
    let stream_report = run_bench_stream_moe(
        &BenchStreamMoeArgs {
            model: "edge0-35b".to_owned(),
            slot_budgets_mb: "512,1024,2048,4096".to_owned(),
            out_json: Some(stream_out.clone()),
            allow_synthetic: true,
        },
        BackendKind::Cpu,
        false,
    )
    .expect("run_bench_stream_moe must succeed");
    assert!(
        stream_report.mpr.is_complete(),
        "stream-moe MPR incomplete: {:?}",
        stream_report.mpr.missing_fields()
    );
    assert_eq!(stream_report.budgets.len(), 4);
    assert!(
        stream_report.budgets[0].evictions > 0,
        "tight 512 MiB slot budget must exercise LRU slot eviction"
    );
    for b in &stream_report.budgets {
        assert!(
            b.rel_l2_vs_resident < 1e-6,
            "Class S vs Class R rel_l2 ({}) exceeded 1e-6 at budget {} MiB",
            b.rel_l2_vs_resident,
            b.slot_budget_mb
        );
        assert!(b.uma_within_budget);
    }
    assert!(
        stream_out.is_file(),
        "edge0_35b_class_s_budgets_mpr.json must be written"
    );

    // 4. B.60: flm bench scheduler --roster qwen3.5-0.8b,qwen3.5-4b,edge0-8b,edge0-35b
    let sched_out = mpr_dir.join("smart_tier_scheduler_e2e_mpr.json");
    let sched_report = run_bench_scheduler(
        &BenchSchedulerArgs {
            roster: "qwen3.5-0.8b,qwen3.5-4b,edge0-8b,edge0-35b".to_owned(),
            out_json: Some(sched_out.clone()),
            allow_synthetic: true,
        },
        BackendKind::Cpu,
        false,
    )
    .expect("run_bench_scheduler must succeed");
    assert!(
        sched_report.mpr.is_complete(),
        "scheduler MPR incomplete: {:?}",
        sched_report.mpr.missing_fields()
    );
    assert_eq!(sched_report.roster.len(), 4);
    assert!(sched_report.dynamic_free_prefill_upgrades > 0);
    assert_eq!(sched_report.saved_prefix_tokens, 256);
    assert!(sched_report.zero_weight_swap_coalesced_turns > 0);
    assert!(
        sched_out.is_file(),
        "smart_tier_scheduler_e2e_mpr.json must be written"
    );

    for mpr in [
        &tiers_report.mpr,
        &vision_report.mpr,
        &stream_report.mpr,
        &sched_report.mpr,
    ] {
        let violation =
            find_unsanitized_host_provenance(&mpr.host.host_machine, &mpr.host.os_kernel);
        assert!(
            violation.is_none(),
            "unsanitized MPR provenance: {violation:?}"
        );
    }
}

#[test]
fn test_l160_b2_gate_r_rejects_invalid_tier_alias_and_resolution() {
    let missing_ckpt_err = run_bench_tiers(
        &BenchTiersArgs {
            models: "models/missing-l160-tier-checkpoint".to_owned(),
            out_json: None,
            pp: 8,
            tg: 2,
            allow_synthetic: false,
        },
        BackendKind::Cpu,
        false,
    )
    .expect_err("Gate R: missing checkpoint dir with allow_synthetic=false must fail loudly");
    assert_ne!(missing_ckpt_err.to_string(), "");

    let bad_tier_err = run_bench_tiers(
        &BenchTiersArgs {
            models: "unknown-999b".to_owned(),
            out_json: None,
            pp: 8,
            tg: 2,
            allow_synthetic: true,
        },
        BackendKind::Cpu,
        false,
    )
    .expect_err("Gate R: unsupported tier alias must fail loudly");
    assert_ne!(bad_tier_err.to_string(), "");

    let bad_res_err = run_bench_vision(
        &BenchVisionArgs {
            models: "qwen3.5-0.8b".to_owned(),
            resolutions: "not_a_res".to_owned(),
            out_json: None,
            allow_synthetic: true,
        },
        BackendKind::Cpu,
        false,
    )
    .expect_err("Gate R: malformed vision resolution must fail loudly");
    assert_ne!(bad_res_err.to_string(), "");
}
